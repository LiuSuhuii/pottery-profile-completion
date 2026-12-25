"""Train SimCLR on complete training profiles and embed independent completions."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from model import canonical_rows, read_bin
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset
from torchvision.models import resnet18


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--test-results", type=Path, help="Output of test.py")
    p.add_argument("--max-rank", type=int, default=1)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=90830)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def augment(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    size = image.shape[0]
    angle = float(rng.uniform(-9, 9))
    scale = float(rng.uniform(0.92, 1.08))
    matrix = cv2.getRotationMatrix2D(((size - 1) / 2, (size - 1) / 2), angle, scale)
    matrix[:, 2] += rng.uniform(-4, 4, 2)
    out = cv2.warpAffine(
        image.astype(np.float32), matrix, (size, size), flags=cv2.INTER_NEAREST, borderValue=0
    )
    # Mild thickness variation encourages silhouette rather than pixel-position encoding.
    if rng.random() < 0.25:
        kernel = np.ones((3, 3), np.uint8)
        operation = cv2.MORPH_DILATE if rng.random() < 0.5 else cv2.MORPH_ERODE
        out = cv2.morphologyEx((out > 0.5).astype(np.uint8), operation, kernel).astype(np.float32)
    return (out > 0.5).astype(np.float32)


class ContrastiveProfiles(Dataset):
    def __init__(self, directory: Path, files: list[str], seed: int):
        self.directory, self.files, self.seed = directory, sorted(files), seed

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        image = read_bin(self.directory / self.files[index], 128)
        rng = np.random.default_rng(self.seed + index * 1009 + np.random.randint(0, 2**30))
        return torch.from_numpy(augment(image, rng))[None], torch.from_numpy(augment(image, rng))[
            None
        ]


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        net = resnet18(weights=None)
        net.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.backbone = nn.Sequential(*list(net.children())[:-1])
        self.projector = nn.Sequential(
            nn.Linear(512, 512), nn.ReLU(inplace=True), nn.Linear(512, 128)
        )

    def features(self, x):
        return self.backbone(x).flatten(1)

    def forward(self, x):
        return self.projector(self.features(x))


def nt_xent(z1, z2, temperature):
    z = F.normalize(torch.cat([z1, z2], 0), dim=1)
    logits = z @ z.T / temperature
    logits.fill_diagonal_(-1e9)
    batch = z1.shape[0]
    positives = torch.cat(
        [torch.arange(batch, 2 * batch, device=z.device), torch.arange(0, batch, device=z.device)]
    )
    return F.cross_entropy(logits, positives)


def extract(model, paths, device):
    model.eval()
    rows = []
    with torch.no_grad():
        for start in range(0, len(paths), 128):
            images = np.stack([read_bin(path, 128) for path in paths[start : start + 128]])
            x = torch.from_numpy(images).unsqueeze(1).float().to(device)
            rows.append(model.features(x).cpu().numpy())
    return np.concatenate(rows, 0)


def main():
    args = parse_args()
    seed_all(args.seed)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    split = json.loads((args.run / "split_files.json").read_text(encoding="utf-8"))
    train_files = split["train_files"]
    dataset = ContrastiveProfiles(Path(args.data_dir), train_files, args.seed)
    if (
        args.epochs < 1
        or not 2 <= args.batch_size <= len(dataset)
        or args.temperature <= 0
        or args.max_rank < 1
    ):
        raise ValueError(
            "Use positive epochs, rank and temperature, and a batch size from 2 to the training set size."
        )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=args.workers,
        pin_memory=args.device.startswith("cuda"),
    )
    model = Encoder().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    history = []
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for v1, v2 in loader:
            v1, v2 = v1.to(device), v2.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = nt_xent(model(v1), model(v2), args.temperature)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        row = {"epoch": epoch, "train_nt_xent": float(np.mean(losses))}
        history.append(row)
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)
        if row["train_nt_xent"] < best:
            best = row["train_nt_xent"]
            torch.save(
                {"model": model.state_dict(), "epoch": epoch, "loss": best},
                out / "encoder_best.pth",
            )
        print(f"[{epoch:03d}/{args.epochs}] NT-Xent={row['train_nt_xent']:.5f}", flush=True)

    checkpoint = torch.load(out / "encoder_best.pth", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    model.requires_grad_(False)
    references = []
    for subset in ("train", "validation"):
        rows = canonical_rows(
            pd.read_csv(args.run / f"{subset}_manifest.csv", dtype=str, keep_default_na=False)
        )
        for name in rows.file:
            references.append({"file": name, "kind": subset})
    frame = pd.DataFrame(references)
    paths = [Path(args.data_dir) / name for name in frame.file]
    if args.test_results:
        candidates = pd.read_csv(args.test_results / "candidates.csv", keep_default_na=False)
        candidates = candidates[candidates["rank"] <= args.max_rank]
        frame = pd.concat(
            [frame, pd.DataFrame({"file": candidates.prediction, "kind": "generated"})],
            ignore_index=True,
        )
        paths.extend(args.test_results / "candidates" / name for name in candidates.prediction)
    features = extract(model, paths, device)
    training = frame.kind.eq("train").to_numpy()
    if training.sum() < 2:
        raise ValueError("At least two training vessels are needed for PCA.")
    scaled = StandardScaler().fit(features[training]).transform(features)
    pc = PCA(n_components=2, svd_solver="full").fit(scaled[training]).transform(scaled)
    frame["PC1"], frame["PC2"] = pc.T
    # Explicit PCA initialization avoids the randomized SVD on small inputs.
    initial = PCA(n_components=2, svd_solver="full").fit_transform(scaled).astype(np.float32)
    spread = initial[:, 0].std()
    if not np.isfinite(spread) or spread == 0:
        raise ValueError("No usable variation for t-SNE. Check the training profiles.")
    tsne = TSNE(
        n_components=2,
        perplexity=min(30, len(frame) - 1),
        init=initial * (1e-4 / spread),
        learning_rate="auto",
        random_state=args.seed,
    )
    frame["tSNE1"], frame["tSNE2"] = tsne.fit_transform(scaled).T
    if not np.isfinite(frame[["PC1", "PC2", "tSNE1", "tSNE2"]].to_numpy()).all():
        raise FloatingPointError("Non-finite coordinates in projection.")
    frame.to_csv(out / "embedding.csv", index=False)
    np.save(out / "features.npy", features)
    print(f"Saved {len(frame)} rows of 512-dimensional features and projections to {out}")


if __name__ == "__main__":
    main()
