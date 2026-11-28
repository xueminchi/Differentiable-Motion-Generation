"""Differentiable forward kinematics and surface sampling for a 2D planar manipulator."""

from __future__ import annotations

from typing import Sequence, Union

import torch


class PlanarArm2D:
    """Differentiable N-link 2D planar robotic arm (defaults to 2-link, l1=l2=2.0 m)."""

    def __init__(
        self,
        link_lengths: Sequence[float] = (2.0, 2.0),
        base_position: Sequence[float] = (0.0, 0.0),
        device: Union[str, torch.device] = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.num_joints = len(link_lengths)
        self.link_lengths = torch.tensor(link_lengths, dtype=torch.float32, device=self.device).view(1, -1)
        self.base_position = torch.tensor(base_position, dtype=torch.float32, device=self.device).view(1, 2)
        self._tril = torch.tril(torch.ones(self.num_joints, self.num_joints, dtype=torch.float32, device=self.device))
        self._diag_len = torch.diag(self.link_lengths.squeeze(0)).unsqueeze(0)

    def forward_kinematics_all_joints(self, q: torch.Tensor) -> torch.Tensor:
        """Compute positions of base and all joint endpoints.

        Args:
            q: Joint angles of shape (B, num_joints).

        Returns:
            Joint positions of shape (B, 2, num_joints + 1).
        """
        q_f = q.to(device=self.device, dtype=torch.float32)
        batch_size = q_f.shape[0]
        cum_angles = torch.matmul(q_f, self._tril.T)  # (B, J)
        dx = torch.cos(cum_angles) * self.link_lengths  # (B, J)
        dy = torch.sin(cum_angles) * self.link_lengths  # (B, J)
        xs = torch.cumsum(dx, dim=-1)  # (B, J)
        ys = torch.cumsum(dy, dim=-1)  # (B, J)

        zeros = torch.zeros((batch_size, 1), dtype=torch.float32, device=self.device)
        all_x = torch.cat([zeros, xs], dim=-1) + self.base_position[:, 0:1]
        all_y = torch.cat([zeros, ys], dim=-1) + self.base_position[:, 1:2]
        return torch.stack([all_x, all_y], dim=1)  # (B, 2, J+1)

    def forward_kinematics_eef(self, q: torch.Tensor) -> torch.Tensor:
        """Return end-effector positions of shape (B, 2)."""
        return self.forward_kinematics_all_joints(q)[:, :, -1]

    def surface_points_sampler(self, q: torch.Tensor, n_per_link: int = 100) -> torch.Tensor:
        """Sample points uniformly along every link.

        Args:
            q: Joint angles of shape (B, num_joints).
            n_per_link: Number of sample points per link.

        Returns:
            Surface keypoints of shape (B, num_joints * n_per_link, 2).
        """
        joints = self.forward_kinematics_all_joints(q)  # (B, 2, J+1)
        t = torch.linspace(0.0, 1.0, n_per_link, dtype=torch.float32, device=self.device).view(1, 1, n_per_link)
        segments = []
        for i in range(self.num_joints):
            p0 = joints[:, :, i : i + 1]  # (B, 2, 1)
            p1 = joints[:, :, i + 1 : i + 2]  # (B, 2, 1)
            pts = p0 + (p1 - p0) * t  # (B, 2, n_per_link)
            segments.append(pts)
        return torch.cat(segments, dim=-1).transpose(1, 2)  # (B, J*n_per_link, 2)
