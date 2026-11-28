#!/usr/bin/env python3
"""Run 2D planar manipulator demos reproducing Paper Fig. 2 and Fig. 3."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from dmg.distance_fields import PlanarDistanceField
from dmg.sim.runner_2d import VALID_2D_METHODS, load_2d_config, run_2d_episode
from dmg.sim.viz_2d import plot_fig2_velocity_sweep, plot_fig3_whole_body, render_2d_gif


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="2D planar manipulator TVCBF/TVCLF-QP demos")
    p.add_argument(
        "--scenario",
        choices=["fig2", "fig3", "custom"],
        default="fig2",
        help="Built-in paper scenario ('fig2' velocity sweep, 'fig3' whole-body reaching) or 'custom'",
    )
    p.add_argument("--config", type=str, default=None, help="YAML config path (required for --scenario custom)")
    p.add_argument("--method", choices=VALID_2D_METHODS, default="cdf_tvcbf_qp", help="Controller method for custom/gif")
    p.add_argument("--device", type=str, default="auto", help="'auto', 'cuda', or 'cpu'")
    p.add_argument("--output-dir", type=str, default="outputs/2d_demo", help="Directory to save plots/GIFs")
    p.add_argument("--save-gif", action="store_true", help="Also render animated side-by-side GIF")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    field = PlanarDistanceField(device=device)

    if args.scenario == "fig2":
        velocities = [0.5, 1.5, 2.5, 4.5]
        base_cfg = load_2d_config(args.config or "2d_fig2_collision_avoidance.yaml")
        results_cdf = {}
        results_sdf = {}
        for v in velocities:
            cfg = load_2d_config(base_cfg)
            cfg["obs_list"]["obs_vel"] = [[-v, 0.0]]
            r_cdf = run_2d_episode(cfg, field, method="cdf_tvcbf_qp")
            r_sdf = run_2d_episode(cfg, field, method="sdf_tvcbf_qp")
            results_cdf[v] = r_cdf
            results_sdf[v] = r_sdf
            print(
                f"v={v:3.1f} m/s | CDF-TVCBF: success={r_cdf.success} steps={r_cdf.steps} L={r_cdf.path_length:.2f} "
                f"| SDF-TVCBF: success={r_sdf.success} steps={r_sdf.steps} L={r_sdf.path_length:.2f}"
            )
        fig_path = plot_fig2_velocity_sweep(field, results_cdf, results_sdf, out_dir / "fig2_velocity_sweep.png")
        print(f"Saved Fig. 2 reproduction -> {fig_path}")
        if args.save_gif:
            gif_path = render_2d_gif(field, results_cdf[1.5], out_dir / "fig2_cdf_v15.gif")
            print(f"Saved GIF -> {gif_path}")

    elif args.scenario == "fig3":
        cfg = load_2d_config(args.config or "2d_fig3_whole_body_reaching.yaml")
        res = run_2d_episode(cfg, field, method="cdf_tvcbf_tvclf_qp")
        print(
            f"[Fig. 3 Whole-Body] feasible={res.feasible} collision_free={res.collision_free} "
            f"reached={res.reached_goal} steps={res.steps} time={res.steps * res.dt:.1f}s "
            f"mean_qp_ms={res.solve_times.mean() * 1000:.2f}ms"
        )
        fig_path = plot_fig3_whole_body(field, res, out_dir / "fig3_whole_body_reaching.png")
        print(f"Saved Fig. 3 reproduction -> {fig_path}")
        if args.save_gif:
            gif_path = render_2d_gif(field, res, out_dir / "fig3_whole_body_reaching.gif")
            print(f"Saved GIF -> {gif_path}")

    else:
        if not args.config:
            raise ValueError("--config is required when --scenario custom")
        res = run_2d_episode(args.config, field, method=args.method)
        print(
            f"[2D {args.method}] success={res.success} feasible={res.feasible} "
            f"collision_free={res.collision_free} steps={res.steps} L={res.path_length:.2f} "
            f"mean_qp_ms={res.solve_times.mean() * 1000:.2f}ms"
        )
        if args.save_gif:
            gif_path = render_2d_gif(field, res, out_dir / f"custom_{args.method}.gif")
            print(f"Saved GIF -> {gif_path}")


if __name__ == "__main__":
    main()
