"""Complete held-out simulated rims and measure errors against their full profiles."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from model import (
    VesselCompletionDataset,
    compose_prediction,
    compute_all_metrics,
    ensure_dir,
    load_generator,
    save_bin,
    set_seed,
    write_json,
)
from torch.utils.data import DataLoader


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    config = json.loads((args.run / "config.json").read_text())
    split = json.loads((args.run / "split_files.json").read_text())
    set_seed(config["seed"])
    model = load_generator(args.run, args.device)
    dataset = VesselCompletionDataset(
        args.data_dir,
        split["validation_files"],
        128,
        (config["rim_min"], config["rim_max"]),
        "val",
        config["seed"],
        val_rotation_deg=config["val_rotation_deg"],
    )
    noise = torch.Generator(device=args.device).manual_seed(config["seed"])
    rows = []
    out = ensure_dir(args.out_dir)
    for rims, full, names in DataLoader(dataset, batch_size=config["batch_size"], shuffle=False):
        rims = rims.to(args.device)
        raw, _ = model(
            rims, torch.randn(len(names), model.latent_dim, device=args.device, generator=noise)
        )
        predictions = compose_prediction(raw, rims).clamp(0, 1).cpu().numpy()
        for k, name in enumerate(names):
            pred, ref = predictions[k, 0], full[k, 0].numpy()
            save_bin(out / "rims" / name, rims[k, 0].cpu().numpy())
            save_bin(out / "completed" / name, pred)
            rows.append(
                dict(file=name, l1=float(abs(pred - ref).mean()), **compute_all_metrics(pred, ref))
            )
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "metrics.csv", index=False)
    averages = frame.drop(columns="file").mean().to_dict()
    write_json(out / "means.json", averages)
    print(averages)


if __name__ == "__main__":
    main()
