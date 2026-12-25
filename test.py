"""Register independent rim profiles against training vessels and generate Top-k candidates."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from model import (
    canonical_rows,
    compose_prediction,
    ensure_dir,
    list_images,
    load_generator,
    read_bin,
    save_bin,
    set_seed,
    stable_int_seed,
)


def make_similarity_affine(
    cx: float, cy: float, scale: float, angle_deg: float, tx: float, ty: float
):
    M = cv2.getRotationMatrix2D((cx, cy), angle_deg, scale)
    M[0, 2] += tx
    M[1, 2] += ty
    return M


def warp_bin(img: np.ndarray, M, size: int = 128) -> np.ndarray:
    w = cv2.warpAffine(
        (img * 255).astype(np.uint8), M, (size, size), flags=cv2.INTER_NEAREST, borderValue=0
    )
    return (w > 127).astype(np.float32)


def foreground_centroid(img: np.ndarray, image_size: int = 128):
    ys, xs = np.where(img > 0.5)
    if len(xs) == 0:
        return image_size / 2, image_size / 2, 0, 0, 0
    return (
        float(xs.mean()),
        float(ys.mean()),
        float(xs.max() - xs.min() + 1),
        float(ys.max() - ys.min() + 1),
        int(len(xs)),
    )


def iou(a: np.ndarray, b: np.ndarray) -> float:
    a_bin = a > 0.5
    b_bin = b > 0.5
    inter = np.logical_and(a_bin, b_bin).sum()
    union = np.logical_or(a_bin, b_bin).sum()
    return float(inter) / float(union) if union > 0 else 0.0


def position_penalty(
    warped: np.ndarray, image_size: int = 128, prior_xy: tuple[float, float] | None = None
) -> float:
    ys, xs = np.where(warped > 0.5)
    if len(xs) == 0:
        return 1.0
    cx, cy = xs.mean(), ys.mean()
    if prior_xy is None:
        prior_xy = (image_size / 2, image_size / 2)
    dist = np.sqrt((cx - prior_xy[0]) ** 2 + (cy - prior_xy[1]) ** 2)
    return float(dist / (image_size / 2 * np.sqrt(2)))


def preprocess_sparse_real(real: np.ndarray, image_size: int = 128) -> np.ndarray:
    # Close small gaps and fill enclosed holes on sparse profiles.
    if real.mean() < 0.02 and real[0, 0] == 0:
        u8 = (real * 255).astype(np.uint8)
        u8 = cv2.morphologyEx(u8, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        ff = u8.copy()
        fm = np.zeros((image_size + 2, image_size + 2), np.uint8)
        cv2.floodFill(ff, fm, (0, 0), 255)
        real = ((cv2.bitwise_not(ff) | u8) > 0).astype(np.float32)
    return real


def template_bank(directory, manifest, ratios):
    rows = canonical_rows(pd.read_csv(manifest, dtype=str, keep_default_na=False))
    bank, names, heights = [], [], []
    for name in rows.file:
        full = read_bin(directory / name)
        ys = np.where(full > 0.5)[0]
        height = int(ys.max() - ys.min() + 1)
        for ratio in ratios:
            rim = full.copy()
            rim[ys.min() + max(5, int(height * ratio)) :] = 0
            if rim.sum() >= 10:
                bank.append(rim)
                names.append(name)
                heights.append(ratio)
    if not bank:
        raise ValueError("No valid training rim templates.")
    return np.stack(bank), names, heights


def topk_match(
    real: np.ndarray,
    bank: np.ndarray,
    names: list[str],
    ratios: list[float],
    scales: list[float],
    angles: list[int],
    penalty_w: float,
    image_size: int,
    top_k: int,
):
    cx0, cy0, _, _, area0 = foreground_centroid(real, image_size)
    if area0 < 10:
        return []
    centers = [foreground_centroid(item, image_size) for item in bank]
    best_by_template: dict[str, dict] = {}
    for scale in scales:
        for angle in angles:
            initial = make_similarity_affine(cx0, cy0, scale, angle, 0, 0)
            warped0 = warp_bin(real, initial, image_size)
            if warped0.sum() < 10:
                continue
            wcx, wcy, _, _, area = foreground_centroid(warped0, image_size)
            for index, (bcx, bcy, _, _, barea) in enumerate(centers):
                if area < 0.3 * barea or area > 3.0 * barea:
                    continue
                tx, ty = bcx - wcx, bcy - wcy
                matrix = make_similarity_affine(cx0, cy0, scale, angle, tx, ty)
                aligned = warp_bin(real, matrix, image_size)
                overlap = iou(aligned, bank[index])
                penalty = position_penalty(aligned, image_size)
                score = overlap - penalty_w * penalty
                template = names[index]
                current = best_by_template.get(template)
                if current is None or score > current["score"]:
                    best_by_template[template] = {
                        "rank": 0,
                        "template_file": template,
                        "template_idx": index,
                        "rim_ratio": ratios[index],
                        "score": score,
                        "iou": overlap,
                        "penalty": penalty,
                        "scale": scale,
                        "angle": angle,
                        "tx": tx,
                        "ty": ty,
                        "aligned": aligned,
                    }
    ranked = sorted(best_by_template.values(), key=lambda item: item["score"], reverse=True)[:top_k]
    for rank, row in enumerate(ranked, start=1):
        row["rank"] = rank
    return ranked


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--data-dir", type=Path, required=True, help="Complete profiles used for training"
    )
    p.add_argument("--test-dir", type=Path, required=True, help="Independent rim PNG files")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--seed", type=int, default=730)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    if args.top_k < 1:
        p.error("--top-k must be positive")
    set_seed(args.seed)
    model = load_generator(args.run, args.device)
    bank, names, ratios = template_bank(
        args.data_dir, args.run / "train_manifest.csv", [0.2, 0.3, 0.4, 0.5]
    )
    out = ensure_dir(args.out_dir)
    table = []
    skipped = []
    for name in list_images(args.test_dir):
        real = preprocess_sparse_real(read_bin(args.test_dir / name))
        candidates = topk_match(
            real,
            bank,
            names,
            ratios,
            [0.30, 0.40, 0.55, 0.70, 0.85, 1.00, 1.20],
            range(-15, 16, 3),
            0.5,
            128,
            args.top_k,
        )
        if not candidates:
            skipped.append(name)
            continue
        # Use one latent vector per fragment so only registration varies across ranks.
        torch.manual_seed(stable_int_seed(f"{name}|shared_topk", base_seed=args.seed))
        z = torch.randn(1, model.latent_dim, device=args.device)
        for row in candidates:
            aligned = row.pop("aligned")
            known = torch.from_numpy(aligned)[None, None].float().to(args.device)
            raw, _ = model(known, z)
            pred = compose_prediction(raw, known)[0, 0].cpu().numpy()
            filename = f"{Path(name).stem}_top{row['rank']}_pred.png"
            save_bin(out / "aligned" / filename, aligned)
            save_bin(out / "candidates" / filename, pred)
            table.append(dict(fragment=name, prediction=filename, **row))
    pd.DataFrame({"fragment": skipped}).to_csv(out / "unmatched.csv", index=False)
    if not table:
        raise ValueError("No valid match. Inspect the test masks and training template coverage.")
    pd.DataFrame(table).to_csv(out / "candidates.csv", index=False)
    print(f"{len(table)} candidates, {len(skipped)} unmatched fragments.")


if __name__ == "__main__":
    main()
