"""FFC generator, discriminator and shared profile input/output for 128 x 128 masks."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from skimage.metrics import structural_similarity as ssim_skimage
from torch.utils.data import Dataset


class FFC(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        ratio_gin: float,
        ratio_gout: float,
        stride: int = 1,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = False,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.ratio_gin = ratio_gin
        self.ratio_gout = ratio_gout
        self.padding = (kernel_size - 1) // 2

        in_cg = int(in_channels * ratio_gin)
        in_cl = in_channels - in_cg
        out_cg = int(out_channels * ratio_gout)
        out_cl = out_channels - out_cg

        self.conv_l2l = (
            nn.Conv2d(in_cl, out_cl, kernel_size, stride, self.padding, dilation, groups, bias)
            if in_cl > 0 and out_cl > 0
            else None
        )
        self.conv_l2g = (
            nn.Conv2d(in_cl, out_cg, kernel_size, stride, self.padding, dilation, groups, bias)
            if in_cl > 0 and out_cg > 0
            else None
        )
        self.conv_g2l = (
            nn.Conv2d(in_cg, out_cl, kernel_size, stride, self.padding, dilation, groups, bias)
            if in_cg > 0 and out_cl > 0
            else None
        )
        self.conv_g2g = (
            nn.Conv2d(in_cg * 2, out_cg * 2, 1, 1, 0, bias=bias)
            if in_cg > 0 and out_cg > 0
            else None
        )

    def split(self, x: torch.Tensor):
        in_cg = int(self.in_channels * self.ratio_gin)
        return x[:, : self.in_channels - in_cg, ...], x[:, self.in_channels - in_cg :, ...]

    @staticmethod
    def cat(x_l, x_g):
        if x_l is None:
            return x_g
        if x_g is None:
            return x_l
        return torch.cat((x_l, x_g), dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_l, x_g = self.split(x)
        out_xl, out_xg = None, None

        if self.conv_l2l is not None:
            out_xl = self.conv_l2l(x_l)
        if self.conv_l2g is not None:
            out_xg = self.conv_l2g(x_l)
        if self.conv_g2l is not None:
            out_xl = self.conv_g2l(x_g) if out_xl is None else out_xl + self.conv_g2l(x_g)

        if self.conv_g2g is not None:
            g_ffted = torch.fft.rfft2(x_g, norm="ortho")
            g_real = torch.view_as_real(g_ffted)
            b, c, h, w, _ = g_real.shape
            g_real = g_real.permute(0, 4, 1, 2, 3).reshape(b, 2 * c, h, w)
            g_conv = self.conv_g2g(g_real)
            b, c2, h, w = g_conv.shape
            g_conv = g_conv.reshape(b, 2, c2 // 2, h, w).permute(0, 2, 3, 4, 1).contiguous()
            g_complex = torch.view_as_complex(g_conv)
            out_g = torch.fft.irfft2(g_complex, s=x_g.size()[2:], norm="ortho")
            out_xg = out_g if out_xg is None else out_xg + out_g

        return self.cat(out_xl, out_xg)


class FFCBNAct(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        ratio_gin: float = 0.75,
        ratio_gout: float = 0.75,
        stride: int = 1,
        dilation: int = 1,
        bias: bool = False,
        norm_layer=nn.BatchNorm2d,
        activation_layer=nn.ReLU,
    ):
        super().__init__()
        self.ffc = FFC(
            in_channels,
            out_channels,
            kernel_size,
            ratio_gin,
            ratio_gout,
            stride,
            dilation,
            bias=bias,
        )
        self.bn = norm_layer(out_channels)
        self.act = activation_layer(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.ffc(x)))


class FFCResnetBlock(nn.Module):
    def __init__(self, dim: int, norm_layer=nn.BatchNorm2d, activation_layer=nn.ReLU):
        super().__init__()
        self.conv_block = nn.Sequential(
            FFCBNAct(
                dim,
                dim,
                kernel_size=3,
                norm_layer=norm_layer,
                activation_layer=activation_layer,
                ratio_gin=0.75,
                ratio_gout=0.75,
                bias=False,
            ),
            nn.Conv2d(dim, dim, kernel_size=3, padding=1),
            norm_layer(dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv_block(x)


class UpsampleConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.main = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.main(x)


class GeneratorFFC(nn.Module):
    """Generator for single-channel profiles.

    Default architecture:
    input_nc=1, output_nc=1, latent_dim=100, ngf=32, n_downsampling=2,
    and six FFC residual blocks.
    """

    def __init__(
        self,
        input_nc: int = 1,
        output_nc: int = 1,
        latent_dim: int = 100,
        ngf: int = 32,
        n_downsampling: int = 2,
        n_blocks: int = 6,
        norm_layer=nn.BatchNorm2d,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        encoder_layers = [
            nn.ReflectionPad2d(3),
            nn.Conv2d(input_nc, ngf, kernel_size=7, padding=0),
            norm_layer(ngf),
            nn.ReLU(True),
        ]
        for i in range(n_downsampling):
            mult = 2**i
            encoder_layers += [
                nn.Conv2d(ngf * mult, ngf * mult * 2, kernel_size=3, stride=2, padding=1),
                norm_layer(ngf * mult * 2),
                nn.ReLU(True),
            ]
        self.encoder = nn.Sequential(*encoder_layers)

        mult = 2**n_downsampling
        bottleneck_channels = ngf * mult
        self.latent_proj = nn.Linear(latent_dim, bottleneck_channels)
        self.bottleneck = nn.Sequential(
            *[FFCResnetBlock(bottleneck_channels, norm_layer=norm_layer) for _ in range(n_blocks)]
        )

        decoder_layers = []
        for i in range(n_downsampling):
            mult = 2 ** (n_downsampling - i)
            decoder_layers.append(UpsampleConvBlock(ngf * mult, int(ngf * mult / 2)))
        decoder_layers += [
            nn.ReflectionPad2d(3),
            nn.Conv2d(ngf, output_nc, kernel_size=7, padding=0),
            nn.Sigmoid(),
        ]
        self.decoder = nn.Sequential(*decoder_layers)

    def forward(self, x: torch.Tensor, z: torch.Tensor):
        enc = self.encoder(x)
        bs, _, h, w = enc.shape
        z_proj = self.latent_proj(z).view(bs, -1, 1, 1).expand(bs, -1, h, w)
        out = self.decoder(self.bottleneck(enc + z_proj))
        return out, z


class Discriminator(nn.Module):
    """Convolutional binary discriminator with a single scalar logit."""

    def __init__(self, input_nc: int = 1):
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv2d(input_nc, 64, 3, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, 3, 2, 1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 256, 3, 2, 1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(256, 512, 3, 2, 1),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Flatten(),
            nn.Linear(512 * 8 * 8, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.main(x)


def compose_prediction(raw_pred: torch.Tensor, known_frag: torch.Tensor) -> torch.Tensor:
    """Preserve observed foreground fragment pixels exactly."""
    return known_frag + (1.0 - known_frag) * raw_pred


def compute_mse(pred: np.ndarray, gt: np.ndarray) -> float:
    return float(np.mean((pred - gt) ** 2))


def compute_dice(pred: np.ndarray, gt: np.ndarray, threshold: float = 0.5) -> float:
    p = (pred > threshold).astype(np.float32)
    g = (gt > threshold).astype(np.float32)
    inter = float((p * g).sum())
    denom = float(p.sum() + g.sum())
    return 1.0 if denom < 1e-8 else 2.0 * inter / denom


def compute_ssim(pred: np.ndarray, gt: np.ndarray) -> float:
    return float(ssim_skimage(gt, pred, data_range=1.0))


def compute_all_metrics(pred: np.ndarray, gt: np.ndarray, threshold: float = 0.5) -> dict:
    return {
        "mse": compute_mse(pred, gt),
        "dice": compute_dice(pred, gt, threshold=threshold),
        "ssim": compute_ssim(pred, gt),
    }


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def list_images(path):
    files = sorted(
        p.name
        for p in Path(path).iterdir()
        if p.is_file() and p.suffix.lower() == ".png" and not p.name.startswith(".")
    )
    if not files:
        raise ValueError(f"No PNG profiles in {path}")
    return files


def read_bin(path, size=128):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None or image.shape != (size, size) or not np.isin(image, [0, 255]).all():
        raise ValueError(f"{path}: expected a binary {size} x {size} PNG (0 or 255)")
    if image.max() == 0 or image.min() == 255:
        raise ValueError(f"{path}: empty foreground or background")
    return (image > 127).astype(np.float32)


def save_bin(path, arr):
    ensure_dir(Path(path).parent)
    if not cv2.imwrite(str(path), (arr > 0.5).astype(np.uint8) * 255):
        raise OSError(f"Cannot save {path}")


def load_generator(run, device):
    model = GeneratorFFC()
    state = torch.load(
        Path(run) / "checkpoints" / "G_best.pth", map_location="cpu", weights_only=True
    )
    model.load_state_dict(state)
    return model.to(device).eval()


def canonical_rows(frame):
    """Select one section per vessel, preferring the zero-degree view."""
    preferred = frame.file.str.endswith("_profile_000deg.png")
    return (
        frame.assign(preferred=preferred)
        .sort_values(["group_id", "preferred", "file"], ascending=[True, False, True])
        .drop_duplicates("group_id")
        .drop(columns="preferred")
    )


def set_seed(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def stable_int_seed(text: str, base_seed: int = 0, modulo: int = 2**31 - 1) -> int:
    digest = hashlib.md5(f"{base_seed}:{text}".encode("utf-8")).hexdigest()
    return int(digest[:12], 16) % modulo


def write_json(path: str | Path, obj: dict) -> None:
    ensure_dir(Path(path).parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


class VesselCompletionDataset(Dataset):
    """Binary pottery profile dataset with rim-only fragment simulation.

    The dataset returns (fragment, complete_profile, file_name), where fragment
    is generated by retaining the top rim region of the foreground bounding box.

    mode='train': random rotation and random rim ratio are applied.
    mode='val'  : deterministic rotation and rim ratio are generated from the
                  file name, so validation metrics are stable across epochs.
    """

    def __init__(
        self,
        data_dir: str | Path,
        files: Optional[Sequence[str]] = None,
        image_size: int = 128,
        rim_ratio_range: Tuple[float, float] = (0.2, 0.5),
        mode: str = "train",
        seed: int = 710,
        train_rotation_deg: float = 5.0,
        val_rotation_deg: float = 0.0,
    ):
        self.data_dir = Path(data_dir)
        self.files = list(sorted(files)) if files is not None else list_images(self.data_dir)
        self.image_size = image_size
        self.rmin, self.rmax = rim_ratio_range
        self.mode = mode
        self.seed = seed
        self.train_rotation_deg = train_rotation_deg
        self.val_rotation_deg = val_rotation_deg
        if mode not in {"train", "val", "test"}:
            raise ValueError("mode must be 'train', 'val', or 'test'")

    def __len__(self) -> int:
        return len(self.files)

    def _rng_for(self, fname: str) -> np.random.Generator:
        if self.mode == "train":
            # Let DataLoader/epoch randomness drive training augmentation.
            return np.random.default_rng(np.random.randint(0, 2**31))
        return np.random.default_rng(stable_int_seed(fname, self.seed))

    def _rotate(self, full: np.ndarray, angle: float) -> np.ndarray:
        if abs(angle) < 1e-9:
            return full
        h0, w0 = full.shape
        m_aug = cv2.getRotationMatrix2D((w0 / 2, h0 / 2), float(angle), 1.0)
        out = cv2.warpAffine(full, m_aug, (w0, h0), flags=cv2.INTER_NEAREST, borderValue=0)
        return (out > 0.5).astype(np.float32)

    def _make_fragment(self, full: np.ndarray, fname: str) -> np.ndarray:
        rng = self._rng_for(fname)
        if self.mode == "train":
            angle = rng.uniform(-self.train_rotation_deg, self.train_rotation_deg)
            ratio = rng.uniform(self.rmin, self.rmax)
        else:
            angle = (
                0.0
                if self.val_rotation_deg == 0
                else rng.uniform(-self.val_rotation_deg, self.val_rotation_deg)
            )
            ratio = rng.uniform(self.rmin, self.rmax)

        full = self._rotate(full, angle)
        ys, xs = np.where(full > 0.5)
        frag = np.zeros_like(full)
        if len(xs) > 0:
            x0, x1 = xs.min(), xs.max()
            y0, y1 = ys.min(), ys.max()
            h = y1 - y0 + 1
            cut_h = max(5, int(h * ratio))
            frag[y0 : y0 + cut_h, x0 : x1 + 1] = full[y0 : y0 + cut_h, x0 : x1 + 1]
        return frag.astype(np.float32), full.astype(np.float32)

    def __getitem__(self, idx: int):
        fname = self.files[idx]
        full = read_bin(self.data_dir / fname, self.image_size)
        frag, full = self._make_fragment(full, fname)
        return (
            torch.from_numpy(frag).unsqueeze(0).float(),
            torch.from_numpy(full).unsqueeze(0).float(),
            fname,
        )
