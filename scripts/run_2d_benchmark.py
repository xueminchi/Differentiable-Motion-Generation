#!/usr/bin/env python3
"""Reproduce Paper Table II 2D planar arm benchmarks (S1, S2, S3 — 100 random trials each)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch

from dmg.distance_fields import PlanarDistanceField
from dmg.paths import benchmark_csv_path
from dmg.sim.runner_2d import run_2d_episode

SCENARIO_MAP = {
    "s1": ("2d_bench_s1.yaml", "2d_s1_obstacles.csv", ["obs2"]),
    "s2": ("2d_bench_s2.yaml", "2d_s2_obstacles.csv", ["obs1", "obs2"]),
    "s3": ("2d_bench_s3.yaml", "2d_s3_obstacles.csv", ["obs1", "obs2", "obs3"]),
}

BENCHMARK_METHODS = ("cdf_tvcbf_qp", "sdf_tvcbf_qp", "sdf_cbf_qp", "sdf_sh_qp", "cdf_sh_qp")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run 2D Table II benchmarks (S1/S2/S3)")
    p.add_argument("--scenarios", nargs="+", choices=["s1", "s2", "s3"], default=["s1", "s2", "s3"])
    p.add_argument("--methods", nargs="+", choices=BENCHMARK_METHODS, default=list(BENCHMARK_METHODS))
    p.add_argument("--num-trials", type=int, default=100, help="Number of trials per scenario (max 100)")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--output-dir", type=str, default="outputs/benchmark_2d")
    return p.parse_args()


def _row_to_obstacles(row: pd.Series, prefixes: List[str], radius: float = 0.3) -> List[Dict]:
    obs = []
    for pref in prefixes:
        obs.append(
            {
                "state": [float(row[f"{pref}_x"]), float(row[f"{pref}_y"])],
                "vel": [float(row[f"{pref}_vx"]), float(row[f"{pref}_vy"])],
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

    field = PlanarDistanceField(device=device)
    summary_rows = []

    for sc in args.scenarios:
        cfg_file, csv_file, prefixes = SCENARIO_MAP[sc]
        df = pd.read_csv(benchmark_csv_path(csv_file)).iloc[: args.num_trials]

        for method in args.methods:
            trial_records = []
            for idx, row in df.iterrows():
                obs_ov = _row_to_obstacles(row, prefixes)
                res = run_2d_episode(cfg_file, field, method=method, obstacle_overrides=obs_ov)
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
            trial_df.to_csv(out_dir / f"2d_{sc}_{method}.csv", index=False)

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
    summary_df.to_csv(out_dir / "summary_2d.csv", index=False)
    print(f"\nSaved 2D benchmark summary -> {out_dir / 'summary_2d.csv'}")


if __name__ == "__main__":
    main()
