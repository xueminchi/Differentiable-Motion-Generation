#!/usr/bin/env python3
"""Reproduce Paper Table II 7-DoF Franka Panda benchmarks (C1, C2, C3 — 100 random trials each)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch

from dmg.distance_fields import FrankaDistanceField
from dmg.paths import benchmark_csv_path
from dmg.sim.runner_7d import load_7d_config, run_7d_episode

# Scenario mapping matching Paper Table II:
#   C1: 2 dynamic obstacles, point-to-point reaching
#   C2: 1 fast dynamic obstacle, hold-still & return
#   C3: 6 dynamic obstacles, point-to-point reaching
SCENARIO_MAP = {
    "c1": ("7d_bench_c1.yaml", "7d_c1_obstacles.csv", 2),
    "c2": ("7d_bench_c2.yaml", "7d_c2_obstacles.csv", 1),
    "c3": ("7d_bench_c3.yaml", "7d_c3_obstacles.csv", 6),
}

BENCHMARK_METHODS = ("cdf_tvcbf_qp", "sdf_tvcbf_qp", "sdf_cbf_qp", "sdf_sh_qp", "cdf_sh_qp")

# Method-specific parameter overrides matching the paper's benchmark YAML setups
METHOD_OVERRIDES = {
    ("c2", "sdf_tvcbf_qp"): {"controller": {"cbf_gamma": 1.0, "scale": 0.2}},
    ("c1", "sdf_cbf_qp"): {"controller": {"cbf_gamma": 1.0, "scale": 0.0}, "robot": {"margin": 0.01}},
    ("c2", "sdf_cbf_qp"): {"controller": {"cbf_gamma": 1.0, "scale": 0.0}, "robot": {"margin": 0.01}},
    ("c3", "sdf_cbf_qp"): {"controller": {"cbf_gamma": 1.0, "scale": 0.0}, "robot": {"margin": 0.01}},
    ("c1", "cdf_sh_qp"): {"controller": {"cbf_gamma": 1.0, "scale": 0.0}, "robot": {"margin": 0.3}},
    ("c2", "cdf_sh_qp"): {"controller": {"cbf_gamma": 1.0, "scale": 0.0}, "robot": {"margin": 0.3}},
    ("c3", "cdf_sh_qp"): {"controller": {"cbf_gamma": 1.0, "scale": 0.0}, "robot": {"margin": 0.3}},
    ("c1", "sdf_sh_qp"): {"controller": {"cbf_gamma": 1.0, "scale": 0.0}, "robot": {"margin": 0.01}},
    ("c2", "sdf_sh_qp"): {"controller": {"cbf_gamma": 1.0, "scale": 0.0}, "robot": {"margin": 0.01}},
    ("c3", "sdf_sh_qp"): {"controller": {"cbf_gamma": 1.0, "scale": 0.0}, "robot": {"margin": 0.01}},
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run 7-DoF Franka Table II benchmarks (C1/C2/C3)")
    p.add_argument("--scenarios", nargs="+", choices=["c1", "c2", "c3"], default=["c1", "c2", "c3"])
    p.add_argument("--methods", nargs="+", choices=BENCHMARK_METHODS, default=list(BENCHMARK_METHODS))
    p.add_argument("--num-trials", type=int, default=100, help="Number of trials per scenario (max 100)")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--output-dir", type=str, default="outputs/benchmark_7d")
    return p.parse_args()


def _row_to_obstacles_3d(row: pd.Series, n_obs: int, radius: float = 0.05) -> List[Dict]:
    obs = []
    for i in range(1, n_obs + 1):
        obs.append(
            {
                "state": [float(row[f"obs{i}_x"]), float(row[f"obs{i}_y"]), float(row[f"obs{i}_z"])],
                "vel": [float(row[f"obs{i}_vx"]), float(row[f"obs{i}_vy"]), float(row[f"obs{i}_vz"])],
                "radius": radius,
                "mode": "dynamic",
            }
        )
    return obs


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    field = FrankaDistanceField(device=device)
    summary_rows = []

    for sc in args.scenarios:
        cfg_file, csv_file, n_obs = SCENARIO_MAP[sc]
        df = pd.read_csv(benchmark_csv_path(csv_file)).iloc[: args.num_trials]

        for method in args.methods:
            cfg = load_7d_config(cfg_file)
            for section, vals in METHOD_OVERRIDES.get((sc, method), {}).items():
                cfg[section].update(vals)

            trial_records = []
            for idx, row in df.iterrows():
                obs_ov = _row_to_obstacles_3d(row, n_obs)
                res = run_7d_episode(cfg, field, method=method, obstacle_overrides=obs_ov)
                trial_records.append(
                    {
                        "trial": int(idx),
                        "success": int(res.success),
                        "feasible": int(res.feasible),
                        "collision_free": int(res.collision_free),
                        "reached_goal": int(res.reached_goal),
                        "steps": res.steps,
                        "time_s": res.time_to_reach,
                        "path_length": res.path_length if res.success else np.nan,
                        "mean_qp_ms": float(res.solve_times.mean() * 1000.0) if len(res.solve_times) else np.nan,
                    }
                )
            trial_df = pd.DataFrame(trial_records)
            trial_df.to_csv(out_dir / f"7d_{sc}_{method}.csv", index=False)

            ok = trial_df[trial_df["success"] == 1]
            sr = len(ok) / len(trial_df)
            avg_t = float(trial_df["time_s"].mean())
            avg_len = float(ok["path_length"].mean()) if len(ok) > 0 else float("nan")
            avg_qp = float(trial_df["mean_qp_ms"].mean())
            summary_rows.append(
                {
                    "scenario": sc.upper(),
                    "method": method,
                    "trials": len(trial_df),
                    "success_rate": round(sr, 3),
                    "avg_time_s": round(avg_t, 2),
                    "avg_path_len": round(avg_len, 2) if not np.isnan(avg_len) else None,
                    "mean_qp_ms": round(avg_qp, 2),
                }
            )
            print(
                f"[{sc.upper()}] {method:14s} | SR={sr:.2f} ({len(ok)}/{len(trial_df)}) "
                f"| T_avg={avg_t:5.2f}s | L_ok={avg_len:5.2f} | QP={avg_qp:4.2f}ms"
            )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "summary_7d.csv", index=False)
    print(f"\nSaved 7D benchmark summary -> {out_dir / 'summary_7d.csv'}")


if __name__ == "__main__":
    main()
