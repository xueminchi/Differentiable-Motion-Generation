#!/usr/bin/env python3
"""Reproduce Paper Fig. 1, Fig. 2, and Fig. 3 directly from live simulations."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from dmg.distance_fields import PlanarDistanceField
from dmg.sim.runner_2d import load_2d_config, run_2d_episode
from dmg.sim.viz_2d import plot_fig1_distance_fields, plot_fig2_velocity_sweep, plot_fig3_whole_body


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate paper figures (Fig. 1, Fig. 2, Fig. 3)")
    p.add_argument("--figures", nargs="+", choices=["fig1", "fig2", "fig3"], default=["fig1", "fig2", "fig3"])
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--output-dir", type=str, default="outputs/paper_figures")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    field = PlanarDistanceField(device=device)

    if "fig1" in args.figures:
        p1 = plot_fig1_distance_fields(field, out_dir / "fig1_distance_fields.png")
        print(f"Generated Fig. 1 -> {p1}")

    if "fig2" in args.figures:
        velocities = [0.5, 1.5, 2.5, 4.5]
        base_cfg = load_2d_config("2d_fig2_collision_avoidance.yaml")
        res_cdf, res_sdf = {}, {}
        for v in velocities:
            cfg = load_2d_config(base_cfg)
            cfg["obs_list"]["obs_vel"] = [[-v, 0.0]]
            res_cdf[v] = run_2d_episode(cfg, field, method="cdf_tvcbf_qp")
            res_sdf[v] = run_2d_episode(cfg, field, method="sdf_tvcbf_qp")
        p2 = plot_fig2_velocity_sweep(field, res_cdf, res_sdf, out_dir / "fig2_velocity_sweep.png")
        print(f"Generated Fig. 2 -> {p2}")

    if "fig3" in args.figures:
        res3 = run_2d_episode("2d_fig3_whole_body_reaching.yaml", field, method="cdf_tvcbf_tvclf_qp")
        p3 = plot_fig3_whole_body(field, res3, out_dir / "fig3_whole_body_reaching.png")
        print(f"Generated Fig. 3 -> {p3}")


if __name__ == "__main__":
    main()
