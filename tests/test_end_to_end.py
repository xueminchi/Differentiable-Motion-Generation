"""End-to-end smoke tests for 2D & 7D simulations, headless PyBullet rendering, and training."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from dmg.distance_fields import FrankaDistanceField, PlanarDistanceField
from dmg.sim import run_2d_episode, run_7d_episode
from dmg.sim.pybullet_franka import render_7d_pybullet
from dmg.training.train_2d import train_2d_cdf_mlp
from dmg.paths import model_path


def _test_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def test_2d_collision_avoidance_and_whole_body():
    field = PlanarDistanceField(device=_test_device())

    res_ca = run_2d_episode("2d_fig2_collision_avoidance.yaml", field, method="cdf_tvcbf_qp")
    assert res_ca.success, f"Expected 2D Fig.2 CDF-TVCBF-QP to succeed, got {res_ca}"

    res_wb = run_2d_episode("2d_fig3_whole_body_reaching.yaml", field, method="cdf_tvcbf_tvclf_qp")
    assert res_wb.feasible and res_wb.collision_free and res_wb.reached_goal


def test_7d_franka_collision_avoidance_and_headless_pybullet(tmp_path: Path):
    field = FrankaDistanceField(device=_test_device())
    res = run_7d_episode("7d_franka_collision_avoidance.yaml", field, method="cdf_tvcbf_qp")
    assert res.feasible and res.collision_free and res.reached_goal

    saved = render_7d_pybullet(
        res,
        mode="DIRECT",
        output_snapshot=tmp_path / "franka_snap.png",
        width=320,
        height=240,
    )
    assert len(saved) == 1 and saved[0].exists() and saved[0].stat().st_size > 1000


def test_7d_franka_whole_body_reaching():
    field = FrankaDistanceField(device=_test_device())
    res = run_7d_episode("7d_franka_whole_body_reaching.yaml", field, method="cdf_tvcbf_tvclf_qp")
    assert res.feasible and res.steps > 10


def test_2d_mlp_training_smoke(tmp_path: Path):
    out_model = tmp_path / "cdf_2d_smoke.pt"
    train_2d_cdf_mlp(
        grid_path=model_path("cdf_2d_grid.pt"),
        output_path=out_model,
        device=_test_device(),
        epochs=5,
        batch_x=8,
        batch_q=16,
        log_every=5,
    )
    assert out_model.exists()
