#!/usr/bin/env python3
"""Generate 2D C-space lookup grid and/or train 2D neural CDF MLP."""

from __future__ import annotations

import argparse

import torch

from dmg.paths import model_path
from dmg.training.train_2d import generate_2d_cdf_grid, train_2d_cdf_mlp


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="2D CDF data generation & MLP training")
    p.add_argument("--stage", choices=["datagen", "train", "both"], default="train")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--grid-path", type=str, default=None, help="Path to 2D lookup grid .pt")
    p.add_argument("--output-model", type=str, default="outputs/models/cdf_2d_mlp.pt")
    p.add_argument("--nb-grid", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=20000)
    p.add_argument("--epochs", type=int, default=10000)
    p.add_argument("--log-every", type=int, default=500)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    grid_path = args.grid_path or ("outputs/models/cdf_2d_grid.pt" if args.stage != "train" else str(model_path("cdf_2d_grid.pt")))

    if args.stage in ("datagen", "both"):
        generate_2d_cdf_grid(
            output_path=grid_path,
            device=device,
            nb_grid=args.nb_grid,
            batch_size=args.batch_size,
        )
        print(f"Saved 2D CDF grid -> {grid_path}")

    if args.stage in ("train", "both"):
        train_2d_cdf_mlp(
            grid_path=grid_path,
            output_path=args.output_model,
            device=device,
            epochs=args.epochs,
            log_every=args.log_every,
        )
        print(f"Saved 2D neural CDF weights -> {args.output_model}")


if __name__ == "__main__":
    main()
