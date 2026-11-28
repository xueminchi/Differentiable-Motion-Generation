#!/usr/bin/env python3
"""Generate 7-DoF Franka Panda CDF dataset and/or train 7D neural CDF MLP."""

from __future__ import annotations

import argparse

import torch

from dmg.training.train_7d import FrankaCDFDataGenerator, FrankaCDFTrainer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="7-DoF Franka Panda CDF data generation & neural training")
    p.add_argument("--stage", choices=["datagen", "train", "both"], default="both")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--dataset-path", type=str, default="outputs/data/franka_cdf_data.pt")
    p.add_argument("--output-model", type=str, default="outputs/models/cdf_7d_franka.pt")
    p.add_argument("--n-discrete", type=int, default=20, help="Workspace grid resolution per axis (default 20 -> 8000 pts)")
    p.add_argument("--max-points", type=int, default=None, help="Optional cap on workspace points (for quick smoke tests)")
    p.add_argument("--batch-size", type=int, default=20000, help="L-BFGS random q batch size per workspace point")
    p.add_argument("--max-q-per-link", type=int, default=100)
    p.add_argument("--epochs", type=int, default=20000)
    p.add_argument("--log-every", type=int, default=200)
    p.add_argument("--no-amp", action="store_true", help="Disable CUDA mixed-precision training")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)

    if args.stage in ("datagen", "both"):
        gen = FrankaCDFDataGenerator(
            device=device,
            n_discrete=args.n_discrete,
            batch_size=args.batch_size,
        )
        gen.generate_dataset(
            output_pt_path=args.dataset_path,
            max_q_per_link=args.max_q_per_link,
            max_points=args.max_points,
        )
        print(f"Saved 7D Franka CDF dataset -> {args.dataset_path}")

    if args.stage in ("train", "both"):
        trainer = FrankaCDFTrainer(dataset_path=args.dataset_path, device=device)
        trainer.train(
            output_path=args.output_model,
            epochs=args.epochs,
            log_every=args.log_every,
            use_amp=not args.no_amp,
        )
        print(f"Saved 7D Franka neural CDF weights -> {args.output_model}")


if __name__ == "__main__":
    main()
