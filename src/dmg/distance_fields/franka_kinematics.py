"""Differentiable 7-DoF Franka Emika Panda forward kinematics in PyTorch.

Adapted from Idiap RDF (`panda_layer.py`, MIT License):
Copyright (c) 2023 Idiap Research Institute <contact@idiap.ch>
"""

from __future__ import annotations

import math
from typing import List, Tuple, Union

import torch
import torch.nn as nn


class PandaKinematics(nn.Module):
    """Analytical PyTorch DH forward kinematics for the 7-DoF Franka Emika Panda arm.

    Computes all 9 link transforms (link0 through link8/hand frame) in a batched,
    differentiable manner without requiring external mesh files.
    """

    def __init__(self, device: Union[str, torch.device] = "cpu") -> None:
        super().__init__()
        self.device = torch.device(device)
        self.dof = 7

        # Official Franka Emika Panda soft joint limits (rad)
        self.theta_min = torch.tensor(
            [-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973],
            dtype=torch.float32,
            device=self.device,
        )
        self.theta_max = torch.tensor(
            [2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973],
            dtype=torch.float32,
            device=self.device,
        )
        self.theta_mid = 0.5 * (self.theta_min + self.theta_max)
        self.theta_min_soft = (self.theta_min - self.theta_mid) * 0.8 + self.theta_mid
        self.theta_max_soft = (self.theta_max - self.theta_mid) * 0.8 + self.theta_mid

        # Modified DH parameters (a_i, alpha_i, d_i)
        self._dh_params: List[Tuple[float, float, float]] = [
            (0.0, 0.0, 0.333),
            (0.0, -math.pi / 2.0, 0.0),
            (0.0, math.pi / 2.0, 0.316),
            (0.0825, math.pi / 2.0, 0.0),
            (-0.0825, -math.pi / 2.0, 0.384),
            (0.0, math.pi / 2.0, 0.0),
            (0.088, math.pi / 2.0, 0.0),
        ]

    @staticmethod
    def _dh_transform(a: float, alpha: float, d: float, theta: torch.Tensor) -> torch.Tensor:
        """Compute batched 4x4 modified DH transform for theta of shape (B,)."""
        theta_col = theta.reshape(-1, 1)
        ct = torch.cos(theta_col)
        st = torch.sin(theta_col)
        ca = math.cos(alpha)
        sa = math.sin(alpha)
        zeros = torch.zeros_like(theta_col)
        ones = torch.ones_like(theta_col)
        a_t = torch.full_like(theta_col, a)
        ca_t = torch.full_like(theta_col, ca)
        sa_t = torch.full_like(theta_col, sa)

        mat = torch.cat(
            [
                ct, -st, zeros, a_t,
                st * ca, ct * ca, -sa_t, -sa_t * d,
                st * sa, ct * sa, ca_t, ca_t * d,
                zeros, zeros, zeros, ones,
            ],
            dim=1,
        )
        return mat.reshape(-1, 4, 4)

    def get_transformations_each_link(
        self,
        pose: torch.Tensor,
        theta: torch.Tensor,
    ) -> List[torch.Tensor]:
        """Return world-frame SE(3) transforms for link0 .. link8 (9 tensors of shape (B, 4, 4))."""
        theta = theta.to(device=self.device, dtype=torch.float32)
        pose = pose.to(device=self.device, dtype=torch.float32)

        transforms = [pose]
        cur = pose
        for idx, (a, alpha, d) in enumerate(self._dh_params):
            t_local = self._dh_transform(a, alpha, d, theta[:, idx])
            cur = torch.matmul(cur, t_local)
            transforms.append(cur)

        # Fixed flange transform T78 (d = 0.107 m, yaw = -pi/4)
        fixed_angle = torch.full((theta.shape[0],), -math.pi / 4.0, dtype=torch.float32, device=self.device)
        t78 = self._dh_transform(0.0, 0.0, 0.107, fixed_angle)
        transforms.append(torch.matmul(cur, t78))
        return transforms

    def get_eef(self, pose: torch.Tensor, theta: torch.Tensor, link: int = -1) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return end-effector position (B, 3) and rotation matrix (B, 3, 3)."""
        transforms = self.get_transformations_each_link(pose, theta)
        return transforms[link][:, :3, 3], transforms[link][:, :3, :3]
