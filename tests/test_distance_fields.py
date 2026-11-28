"""Unit tests for 2D and 7D differentiable distance fields and kinematics."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from dmg.distance_fields import (
    Circle,
    FrankaDistanceField,
    PandaKinematics,
    PlanarArm2D,
    PlanarDistanceField,
)
from dmg.training.fps import farthest_point_sample


def _test_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def test_planar_arm_fk_and_surface_sampling():
    arm = PlanarArm2D(link_lengths=(2.0, 2.0), device="cpu")
    q = torch.tensor([[0.0, 0.0], [math.pi / 2.0, 0.0]])
    eef = arm.forward_kinematics_eef(q)
    assert torch.allclose(eef[0], torch.tensor([4.0, 0.0]), atol=1e-5)
    assert torch.allclose(eef[1], torch.tensor([0.0, 4.0]), atol=1e-5)

    kpts = arm.surface_points_sampler(q, n_per_link=50)
    assert kpts.shape == (2, 100, 2)


def test_planar_distance_field_sdf_cdf_and_dt():
    device = _test_device()
    field = PlanarDistanceField(device=device, load_grid=True, load_mlp=True)
    q = torch.tensor([[2.5, 0.5]], dtype=torch.float32, device=device)
    obs = Circle(center=[2.4, 2.4], radius=0.3, device=device)

    d_sdf, g_sdf = field.sdf_and_grad_q(q, [obs], as_numpy=True)
    d_cdf, g_cdf = field.cdf_and_grad_q(q, [obs], as_numpy=True)
    assert d_sdf.shape == (1,)
    assert g_sdf.shape == (1, 2)
    assert d_cdf.shape == (1,) and d_cdf[0] > 0.0
    assert g_cdf.shape == (1, 2)
    # CDF should approximately satisfy the Eikonal property ||grad_q d_c|| ~= 1
    assert np.isclose(np.linalg.norm(g_cdf[0]), 1.0, atol=0.15)

    dh_dt_sdf = field.compute_time_derivative(q, np.array([2.4, 2.4]), np.array([-1.5, 0.0]), 0.3, "sdf", dt=0.1)
    dh_dt_cdf = field.compute_time_derivative(q, np.array([2.4, 2.4]), np.array([-1.5, 0.0]), 0.3, "cdf", dt=0.1)
    assert np.isfinite(dh_dt_sdf)
    assert np.isfinite(dh_dt_cdf)

    # Pretrained 2D neural CDF MLP inference
    d_mlp, gq_mlp, gx_mlp = field.cdf_mlp_and_grads(q, torch.tensor([[2.4, 2.4]], device=device), as_numpy=True)
    assert np.isfinite(d_mlp).all() and gq_mlp.shape == (1, 2) and gx_mlp.shape == (1, 2)


def test_franka_kinematics_and_7d_distance_field():
    device = _test_device()
    panda = PandaKinematics(device=device)
    pose = torch.eye(4, device=device).unsqueeze(0)
    q = torch.tensor([[-1.0894, 0.3445, -0.3210, -1.6949, 0.1747, 2.0466, -0.1972]], device=device)
    transforms = panda.get_transformations_each_link(pose, q)
    assert len(transforms) == 9
    assert transforms[-1].shape == (1, 4, 4)

    field = FrankaDistanceField(device=device)
    x = torch.tensor([[0.55, 0.85, 0.50]], dtype=torch.float32, device=device)

    d_cdf, gq_cdf, gx_cdf = field.cdf_and_grads(x, q)
    d_sdf, gq_sdf, gx_sdf = field.sdf_and_grads(x, q)
    assert torch.isfinite(d_cdf).all() and gq_cdf.shape == (1, 7) and gx_cdf.shape == (1, 3)
    assert torch.isfinite(d_sdf).all() and gq_sdf.shape == (1, 7) and gx_sdf.shape == (1, 1, 3)
    assert float(d_sdf.item()) > 0.0


def test_pure_pytorch_fps():
    pts = torch.randn(200, 7)
    out = farthest_point_sample(pts, 32)
    assert out.shape == (32, 7)
