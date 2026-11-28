#!/usr/bin/env python3
"""Run 7-DoF Franka Emika Panda dynamic collision avoidance or whole-body reaching demo."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from dmg.distance_fields import FrankaDistanceField
from dmg.sim.pybullet_franka import plot_7d_diagnostics, render_7d_pybullet
from dmg.sim.runner_7d import VALID_7D_METHODS, run_7d_episode


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="7-DoF Franka Panda TVCBF/TVCLF-QP PyBullet demo")
    p.add_argument(
        "--task",
        choices=["collision_avoidance", "whole_body", "custom"],
        default="collision_avoidance",
        help="Built-in 7D task preset or 'custom'",
    )
    p.add_argument("--config", type=str, default=None, help="Optional YAML config path override")
    p.add_argument("--method", choices=VALID_7D_METHODS, default=None, help="Controller method")
    p.add_argument("--device", type=str, default="auto", help="'auto', 'cuda', or 'cpu'")
    p.add_argument("--gui", action="store_true", help="Open interactive PyBullet GUI window (default: headless DIRECT)")
    p.add_argument("--no-render", action="store_true", help="Skip PyBullet 3D rendering")
    p.add_argument("--save-gif", action="store_true", help="Export animated 3D GIF via PyBullet offscreen renderer")
    p.add_argument("--output-dir", type=str, default="outputs/7d_demo")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.task == "collision_avoidance":
        cfg_file = args.config or "7d_franka_collision_avoidance.yaml"
        method = args.method or "cdf_tvcbf_qp"
    elif args.task == "whole_body":
        cfg_file = args.config or "7d_franka_whole_body_reaching.yaml"
        method = args.method or "cdf_tvcbf_tvclf_qp"
    else:
        if not args.config:
            raise ValueError("--config is required when --task custom")
        cfg_file = args.config
        method = args.method or "cdf_tvcbf_qp"

    field = FrankaDistanceField(device=device)
    res = run_7d_episode(cfg_file, field, method=method)

    min_sdf = float(res.sdf_values.min()) if res.sdf_values.size > 0 else float("nan")
    mean_qp_ms = float(res.solve_times.mean() * 1000.0) if len(res.solve_times) else float("nan")
    print(
        f"[7D {args.task} | {method}] success={res.success} feasible={res.feasible} "
        f"collision_free={res.collision_free} steps={res.steps} ({res.steps * res.dt:.1f}s) "
        f"min_sdf={min_sdf:.3f}m L={res.path_length:.2f}rad mean_qp={mean_qp_ms:.2f}ms"
    )

    diag_path = plot_7d_diagnostics(res, field.theta_min, field.theta_max, out_dir / f"7d_{args.task}_{method}_diag.png")
    print(f"Saved diagnostics plot -> {diag_path}")

    if not args.no_render:
        saved = render_7d_pybullet(
            res,
            mode="GUI" if args.gui else "DIRECT",
            output_snapshot=out_dir / f"7d_{args.task}_{method}_snapshots.png",
            output_gif=(out_dir / f"7d_{args.task}_{method}.gif") if args.save_gif else None,
        )
        for s in saved:
            print(f"Saved PyBullet render -> {s}")


if __name__ == "__main__":
    main()
