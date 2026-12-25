"""Train the completion GAN with vessel-disjoint validation and seven generator losses."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from model import (
    Discriminator,
    GeneratorFFC,
    VesselCompletionDataset,
    compose_prediction,
    compute_all_metrics,
    ensure_dir,
    list_images,
    set_seed,
    write_json,
)
from torch.utils.data import DataLoader
from tqdm import tqdm


def soft_dice_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    p = pred.flatten(1)
    t = target.flatten(1)
    inter = (p * t).sum(dim=1)
    denom = p.sum(dim=1) + t.sum(dim=1)
    return (1.0 - (2.0 * inter + eps) / (denom + eps)).mean()


def sobel_edges(x: torch.Tensor) -> torch.Tensor:
    kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=x.dtype, device=x.device).view(
        1, 1, 3, 3
    )
    ky = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=x.dtype, device=x.device).view(
        1, 1, 3, 3
    )
    gx = F.conv2d(x, kx, padding=1)
    gy = F.conv2d(x, ky, padding=1)
    return torch.sqrt(gx * gx + gy * gy + 1e-6)


def gap_loss(pred: torch.Tensor, k: int = 5) -> torch.Tensor:
    """Differentiable proxy for small internal gaps in thin foreground profiles."""
    dil = F.max_pool2d(pred, kernel_size=k, stride=1, padding=k // 2)
    closed = -F.max_pool2d(-dil, kernel_size=k, stride=1, padding=k // 2)
    return (closed - pred).clamp(min=0).mean()


def total_variation_loss(x: torch.Tensor) -> torch.Tensor:
    return torch.mean(torch.abs(x[:, :, :, :-1] - x[:, :, :, 1:])) + torch.mean(
        torch.abs(x[:, :, :-1, :] - x[:, :, 1:, :])
    )


def latent_consistency_loss(
    pred1: torch.Tensor, pred2: torch.Tensor, z1: torch.Tensor, z2: torch.Tensor
) -> torch.Tensor:
    """Penalize sensitivity to changes in the latent vector.

    Minimizing img_dist / z_dist encourages stable deterministic outputs under
    different latent z values. This is not a diversity-promoting loss.
    """
    img_dist = F.l1_loss(pred1, pred2)
    z_dist = F.l1_loss(z1, z2)
    return img_dist / (z_dist + 1e-6)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--train-ratio", type=float, default=0.9)
    p.add_argument("--seed", type=int, default=90830)
    p.add_argument("--rim-min", type=float, default=0.2)
    p.add_argument("--rim-max", type=float, default=0.5)
    p.add_argument("--train-rotation-deg", type=float, default=5.0)
    p.add_argument("--val-rotation-deg", type=float, default=0.0)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--lr-g", type=float, default=2e-4)
    p.add_argument("--lr-d", type=float, default=2e-4)
    p.add_argument("--beta1", type=float, default=0.5)
    p.add_argument("--adv-w", type=float, default=0.05)
    p.add_argument("--l1-w", type=float, default=10.0)
    p.add_argument("--dice-w", type=float, default=8.0)
    p.add_argument("--edge-w", type=float, default=1.0)
    p.add_argument("--tv-w", type=float, default=0.05)
    p.add_argument("--latent-consistency-w", type=float, default=0.2)
    p.add_argument("--gap-w", type=float, default=0.5)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def load_metadata(manifest_path: Path, image_files: list[str]) -> pd.DataFrame:
    frame = pd.read_csv(manifest_path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    needed = {"file", "group_id", "phase"}
    if not needed.issubset(frame.columns):
        raise ValueError(f"Manifest must contain {sorted(needed)}, got {list(frame.columns)}")
    for key in needed:
        frame[key] = frame[key].str.strip()
    frame = frame[frame["file"].isin(image_files)].copy()
    if len(frame) != len(image_files) or frame["file"].duplicated().any():
        raise ValueError("Manifest must contain exactly one row for every training image")
    if frame[["group_id", "phase"]].eq("").any().any():
        raise ValueError("Every image requires nonempty group_id and phase")

    if frame.groupby("group_id")["phase"].nunique().gt(1).any():
        bad = frame.groupby("group_id")["phase"].nunique()
        raise ValueError(
            f"A vessel group has conflicting phases: {bad[bad.gt(1)].index.tolist()[:10]}"
        )
    return frame.sort_values("file").reset_index(drop=True)


def phase_stratified_group_split(
    meta: pd.DataFrame, train_ratio: float, seed: int
) -> tuple[list[str], list[str], dict]:
    if not 0 < train_ratio < 1:
        raise ValueError("train_ratio must be between zero and one")
    groups = meta[["group_id", "phase"]].drop_duplicates().sort_values(["phase", "group_id"])
    phases = sorted(groups.phase.unique())
    desired = {p: int(np.floor((groups.phase == p).sum() * train_ratio)) for p in phases}
    target_total = int(round(len(groups) * train_ratio))
    if target_total < 1 or target_total >= len(groups):
        raise ValueError("Adjust --train-ratio to leave at least one vessel per split.")
    remainder = target_total - sum(desired.values())
    fractions = sorted(
        ((float((groups.phase == p).sum() * train_ratio - desired[p]), p) for p in phases),
        reverse=True,
    )
    for _, phase in fractions[:remainder]:
        desired[phase] += 1

    rng = np.random.default_rng(seed)
    train_groups: set[str] = set()
    for phase in phases:
        ids = groups.loc[groups.phase.eq(phase), "group_id"].to_numpy(copy=True)
        rng.shuffle(ids)
        train_groups.update(ids[: desired[phase]].tolist())
    train = sorted(meta.loc[meta.group_id.isin(train_groups), "file"].tolist())
    val = sorted(meta.loc[~meta.group_id.isin(train_groups), "file"].tolist())
    train_ids = set(meta.loc[meta.file.isin(train), "group_id"])
    val_ids = set(meta.loc[meta.file.isin(val), "group_id"])
    if train_ids & val_ids:
        raise RuntimeError("Vessel leakage detected after split")
    summary = {
        "strategy": "phase_stratified_group",
        "seed": seed,
        "requested_train_ratio": train_ratio,
        "n_images": {"train": len(train), "validation": len(val)},
        "n_groups": {"train": len(train_ids), "validation": len(val_ids), "overlap": 0},
        "by_phase": {},
    }
    for phase in phases:
        subset = meta.loc[meta.phase.eq(phase)]
        summary["by_phase"][phase] = {
            "images_train": int(subset.file.isin(train).sum()),
            "images_validation": int(subset.file.isin(val).sum()),
            "groups_train": int(subset.loc[subset.file.isin(train), "group_id"].nunique()),
            "groups_validation": int(subset.loc[subset.file.isin(val), "group_id"].nunique()),
        }
    return train, val, summary


def evaluate(generator, loader, device, seed) -> tuple[dict, pd.DataFrame]:
    generator.eval()
    noise = torch.Generator(device=device).manual_seed(seed)
    l1_values, rows = [], []
    with torch.no_grad():
        for fragment, full, names in loader:
            fragment, full = fragment.to(device), full.to(device)
            z = torch.randn(fragment.size(0), 100, device=device, generator=noise)
            raw, _ = generator(fragment, z)
            prediction = compose_prediction(raw, fragment).clamp(0, 1)
            l1_values.extend((prediction - full).abs().flatten(1).mean(1).cpu().tolist())
            pred_np, full_np = prediction.cpu().numpy(), full.cpu().numpy()
            for index, name in enumerate(names):
                rows.append(
                    {"file": name, **compute_all_metrics(pred_np[index, 0], full_np[index, 0])}
                )
    generator.train()
    return {
        "Val_L1": float(np.mean(l1_values)) if l1_values else 0.0,
        "Val_MSE": float(np.mean([row["mse"] for row in rows])) if rows else 0.0,
        "Val_Dice": float(np.mean([row["dice"] for row in rows])) if rows else 0.0,
        "Val_SSIM": float(np.mean([row["ssim"] for row in rows])) if rows else 0.0,
    }, pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    data_dir, manifest_path, out_dir = (
        Path(args.data_dir),
        Path(args.manifest),
        ensure_dir(args.out_dir),
    )
    image_files = list_images(data_dir)
    metadata = load_metadata(manifest_path, image_files)
    train_files, val_files, split_summary = phase_stratified_group_split(
        metadata, args.train_ratio, args.seed
    )
    if args.epochs < 1 or not 1 <= args.batch_size <= len(train_files):
        raise ValueError("Use positive epochs and a batch size no larger than the training set.")
    if not 0 < args.rim_min <= args.rim_max <= 1:
        raise ValueError("Rim fractions must satisfy 0 < min <= max <= 1")
    write_json(
        out_dir / "split_files.json",
        {"train_files": train_files, "validation_files": val_files, **split_summary},
    )
    metadata.loc[metadata.file.isin(train_files)].assign(split="train").to_csv(
        out_dir / "train_manifest.csv", index=False, encoding="utf-8-sig"
    )
    metadata.loc[metadata.file.isin(val_files)].assign(split="validation").to_csv(
        out_dir / "validation_manifest.csv", index=False, encoding="utf-8-sig"
    )
    write_json(out_dir / "config.json", vars(args) | split_summary)

    train_ds = VesselCompletionDataset(
        data_dir,
        train_files,
        128,
        (args.rim_min, args.rim_max),
        "train",
        args.seed,
        args.train_rotation_deg,
        args.val_rotation_deg,
    )
    val_ds = VesselCompletionDataset(
        data_dir,
        val_files,
        128,
        (args.rim_min, args.rim_max),
        "val",
        args.seed,
        args.train_rotation_deg,
        args.val_rotation_deg,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=args.num_workers,
        pin_memory=args.device.startswith("cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=args.num_workers,
        pin_memory=args.device.startswith("cuda"),
    )
    device = torch.device(args.device)
    generator = GeneratorFFC().to(device)
    discriminator = Discriminator(1).to(device)
    adv_loss, l1_loss = nn.BCEWithLogitsLoss(), nn.L1Loss()
    opt_g = optim.Adam(generator.parameters(), lr=args.lr_g, betas=(args.beta1, 0.999))
    opt_d = optim.Adam(discriminator.parameters(), lr=args.lr_d, betas=(args.beta1, 0.999))
    checkpoints = ensure_dir(out_dir / "checkpoints")
    history, best_l1, best_frame = [], float("inf"), None
    print(json.dumps(split_summary, ensure_ascii=False, indent=2), flush=True)

    for epoch in range(1, args.epochs + 1):
        generator.train()
        discriminator.train()
        sums = defaultdict(float)
        batches = 0
        for fragment, full, _ in tqdm(
            train_loader, desc=f"Epoch {epoch:03d}/{args.epochs}", leave=False
        ):
            fragment, full = fragment.to(device), full.to(device)
            batch = fragment.size(0)
            batches += 1
            opt_d.zero_grad(set_to_none=True)
            real_logits = discriminator(full)
            raw_fake, _ = generator(fragment, torch.randn(batch, 100, device=device))
            fake = compose_prediction(raw_fake, fragment)
            d_loss = 0.5 * (
                adv_loss(real_logits, torch.ones_like(real_logits) * 0.9)
                + adv_loss(discriminator(fake.detach()), torch.zeros_like(real_logits) + 0.1)
            )
            d_loss.backward()
            opt_d.step()

            opt_g.zero_grad(set_to_none=True)
            z1, z2 = torch.randn(batch, 100, device=device), torch.randn(batch, 100, device=device)
            raw1, _ = generator(fragment, z1)
            raw2, _ = generator(fragment, z2)
            pred1, pred2 = compose_prediction(raw1, fragment), compose_prediction(raw2, fragment)
            terms = {
                "G_adv": adv_loss(discriminator(pred1), torch.ones_like(real_logits)),
                "G_rec": l1_loss(pred1, full),
                "G_dice": soft_dice_loss(pred1, full),
                "G_edge": l1_loss(sobel_edges(pred1), sobel_edges(full)),
                "G_tv": total_variation_loss(pred1),
                "G_latent_consistency": latent_consistency_loss(pred1, pred2, z1, z2),
                "G_gap": gap_loss(pred1),
            }
            g_loss = (
                args.adv_w * terms["G_adv"]
                + args.l1_w * terms["G_rec"]
                + args.dice_w * terms["G_dice"]
                + args.edge_w * terms["G_edge"]
                + args.tv_w * terms["G_tv"]
                + args.latent_consistency_w * terms["G_latent_consistency"]
                + args.gap_w * terms["G_gap"]
            )
            g_loss.backward()
            opt_g.step()
            sums["D"] += d_loss.item()
            sums["G"] += g_loss.item()
            for key, value in terms.items():
                sums[key] += value.item()

        val_metrics, metric_frame = evaluate(generator, val_loader, device, args.seed)
        row = {
            "epoch": epoch,
            **{key: value / max(batches, 1) for key, value in sums.items()},
            **val_metrics,
        }
        history.append(row)
        pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
        print(
            f"[{epoch:03d}/{args.epochs}] D={row['D']:.4f} G={row['G']:.4f} ValL1={row['Val_L1']:.4f} ValDice={row['Val_Dice']:.4f} ValSSIM={row['Val_SSIM']:.4f}",
            flush=True,
        )
        if row["Val_L1"] < best_l1:
            best_l1, best_frame = row["Val_L1"], metric_frame.copy()
            torch.save(generator.state_dict(), checkpoints / "G_best.pth")
            torch.save(discriminator.state_dict(), checkpoints / "D_best.pth")
            write_json(checkpoints / "best.json", {"epoch": epoch, **val_metrics})

    if best_frame is None:
        raise RuntimeError("No finite validation loss")
    best_frame.to_csv(out_dir / "metrics_per_sample.csv", index=False)
    print(f"[done] best Val_L1={best_l1:.6f}; outputs={out_dir}", flush=True)


if __name__ == "__main__":
    main()
