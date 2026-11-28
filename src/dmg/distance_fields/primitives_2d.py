"""2D geometric primitives with signed distance evaluation and boundary sampling."""

from __future__ import annotations

import math
from typing import Optional, Sequence, Union

import matplotlib.patches as patches
import torch


class Circle:
    """2D circular primitive supporting signed distance queries and surface sampling."""

    def __init__(
        self,
        center: Union[torch.Tensor, Sequence[float]],
        radius: float,
        device: Union[str, torch.device] = "cpu",
        label: Optional[str] = None,
    ) -> None:
        self.device = torch.device(device)
        if isinstance(center, torch.Tensor):
            self.center = center.to(device=self.device, dtype=torch.float32)
        else:
            self.center = torch.tensor(center, dtype=torch.float32, device=self.device)
        self.radius = float(radius)
        self.label = label

    def signed_distance(self, points: torch.Tensor) -> torch.Tensor:
        """Compute signed distance from points (N, 2) to the circle boundary -> (N, 1)."""
        diff = points - self.center.unsqueeze(0)
        return (torch.norm(diff, dim=-1) - self.radius).unsqueeze(-1)

    def sample_surface(self, num_points: int, deterministic: bool = True) -> torch.Tensor:
        """Sample points on the circle boundary -> (num_points, 2)."""
        if deterministic:
            theta = torch.linspace(0.0, 2.0 * math.pi, num_points + 1, device=self.device)[:-1].unsqueeze(-1)
        else:
            theta = torch.rand(num_points, 1, device=self.device) * (2.0 * math.pi)
        unit = torch.cat([torch.cos(theta), torch.sin(theta)], dim=-1)
        return unit * self.radius + self.center.unsqueeze(0)

    def create_patch(self, color: str = "k", hatch: str = "///", fill: bool = False) -> patches.Circle:
        center_np = self.center.detach().cpu().numpy()
        return patches.Circle(
            center_np,
            self.radius,
            linewidth=1.2,
            edgecolor=color,
            facecolor="none" if not fill else color,
            hatch=hatch,
            label=self.label,
            zorder=10,
        )


class Box:
    """2D axis-aligned box primitive supporting signed distance queries and surface sampling."""

    def __init__(
        self,
        center: Union[torch.Tensor, Sequence[float]],
        width: float,
        height: float,
        device: Union[str, torch.device] = "cpu",
        label: Optional[str] = None,
    ) -> None:
        self.device = torch.device(device)
        if isinstance(center, torch.Tensor):
            self.center = center.to(device=self.device, dtype=torch.float32)
        else:
            self.center = torch.tensor(center, dtype=torch.float32, device=self.device)
        self.width = float(width)
        self.height = float(height)
        self.label = label

    def signed_distance(self, points: torch.Tensor) -> torch.Tensor:
        """Compute signed distance from points (N, 2) to the box boundary -> (N, 1)."""
        p = points - self.center.unsqueeze(0)
        half_ext = torch.tensor([self.width / 2.0, self.height / 2.0], dtype=torch.float32, device=self.device)
        d = torch.abs(p) - half_ext.unsqueeze(0)
        outside = torch.norm(torch.relu(d), dim=-1)
        inside = torch.clamp(torch.max(d, dim=-1)[0], max=0.0)
        return (outside + inside).unsqueeze(-1)

    def sample_surface(self, num_points: int) -> torch.Tensor:
        """Sample points uniformly along the 4 edges of the box -> (num_points, 2)."""
        n_per_edge = max(1, num_points // 4)
        remainder = max(0, num_points - 4 * n_per_edge)

        xs = torch.linspace(-self.width / 2.0, self.width / 2.0, steps=n_per_edge + 1, device=self.device)[:-1]
        ys = torch.linspace(-self.height / 2.0, self.height / 2.0, steps=n_per_edge + 1, device=self.device)[:-1]

        top = torch.stack([xs, torch.full_like(xs, self.height / 2.0)], dim=1)
        bottom = torch.stack([xs, torch.full_like(xs, -self.height / 2.0)], dim=1)
        left = torch.stack([torch.full_like(ys, -self.width / 2.0), ys], dim=1)
        right = torch.stack([torch.full_like(ys, self.width / 2.0), ys], dim=1)
        pts = [top, bottom, left, right]
        if remainder > 0:
            extra_x = torch.linspace(-self.width / 2.0, self.width / 2.0, steps=remainder, device=self.device)
            pts.append(torch.stack([extra_x, torch.full_like(extra_x, self.height / 2.0)], dim=1))
        return torch.cat(pts, dim=0) + self.center.unsqueeze(0)
