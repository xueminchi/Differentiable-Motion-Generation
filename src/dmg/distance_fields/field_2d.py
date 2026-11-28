"""2D Configuration-Space Distance Field (CDF) and Task-Space Signed Distance Field (SDF)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from dmg.distance_fields.primitives_2d import Circle
from dmg.distance_fields.robot_2d import PlanarArm2D
from dmg.models.mlp import MLPRegression
from dmg.paths import model_path


class PlanarDistanceField:
    """Computes SDF, CDF, spatial gradients (dq, dx), and time derivatives (dh/dt) for a 2D arm."""

    def __init__(
        self,
        device: Union[str, torch.device] = "cpu",
        link_lengths: Sequence[float] = (2.0, 2.0),
        nb_grid: int = 100,
        workspace: Tuple[Tuple[float, float], Tuple[float, float]] = ((-3.0, -3.0), (3.0, 3.0)),
        grid_path: Optional[Union[str, Path]] = None,
        mlp_path: Optional[Union[str, Path]] = None,
        load_grid: bool = True,
        load_mlp: bool = False,
    ) -> None:
        self.device = torch.device(device)
        self.num_joints = len(link_lengths)
        self.nb_grid = int(nb_grid)
        self.workspace = workspace
        self.q_min = torch.full((self.num_joints,), -math.pi, dtype=torch.float32, device=self.device)
        self.q_max = torch.full((self.num_joints,), math.pi, dtype=torch.float32, device=self.device)

        self.robot = PlanarArm2D(link_lengths=link_lengths, device=self.device)
        self.q0, self.q1 = self._create_cspace_grid(self.nb_grid)
        self.q_sets = self._create_q_sets(self.q0, self.q1)

        self.q_template: Optional[torch.Tensor] = None
        if load_grid:
            resolved_grid = Path(grid_path) if grid_path is not None else model_path("cdf_2d_grid.pt")
            self.q_template = torch.load(resolved_grid, map_location=self.device, weights_only=False).float()

        self.mlp_model: Optional[MLPRegression] = None
        if load_mlp:
            resolved_mlp = Path(mlp_path) if mlp_path is not None else model_path("cdf_2d_mlp.pt")
            self.mlp_model = MLPRegression(
                input_dims=4,
                output_dims=1,
                mlp_layers=(256, 256, 128, 128, 128),
                skips=(),
                act_fn=torch.nn.ReLU,
                nerf=True,
            ).to(self.device)
            state = torch.load(resolved_mlp, map_location=self.device, weights_only=False)
            self.mlp_model.load_state_dict(state)
            self.mlp_model.eval()

    @staticmethod
    def _create_cspace_grid(nb_grid: int) -> Tuple[np.ndarray, np.ndarray]:
        t = np.linspace(-math.pi, math.pi, nb_grid)
        q0, q1 = np.meshgrid(t, t)
        return q0, q1

    def _create_q_sets(self, q0: np.ndarray, q1: np.ndarray) -> torch.Tensor:
        q0_t = torch.from_numpy(q0).float().to(self.device)
        q1_t = torch.from_numpy(q1).float().to(self.device)
        return torch.stack([q0_t, q1_t], dim=-1).reshape(-1, 2)

    def _make_circle(self, center: Union[np.ndarray, Sequence[float], torch.Tensor], radius: float) -> Circle:
        return Circle(center=center, radius=radius, device=self.device)

    def x_to_grid(self, points: torch.Tensor) -> torch.Tensor:
        """Map 2D task-space points (N, 2) to precomputed lookup grid indices (N, 2)."""
        x_min, y_min = self.workspace[0]
        x_max, y_max = self.workspace[1]
        x_grid = (points[:, 0] - x_min) / (x_max - x_min) * self.nb_grid
        y_grid = (points[:, 1] - y_min) / (y_max - y_min) * self.nb_grid
        x_grid = torch.clamp(x_grid, 0.0, self.nb_grid - 1)
        y_grid = torch.clamp(y_grid, 0.0, self.nb_grid - 1)
        invalid = (x_grid == 0) | (y_grid == 0) | (x_grid == self.nb_grid - 1) | (y_grid == self.nb_grid - 1)
        x_grid = torch.where(invalid, torch.zeros_like(x_grid), x_grid)
        y_grid = torch.where(invalid, torch.zeros_like(y_grid), y_grid)
        return torch.stack([x_grid, y_grid], dim=-1).long()

    # ------------------------------------------------------------------
    # Task-space Signed Distance Field (SDF)
    # ------------------------------------------------------------------

    def sdf(self, q: torch.Tensor, obstacles: Sequence[Circle]) -> torch.Tensor:
        """Evaluate exact 2D task-space signed distance for batch q (B, 2) -> (B,)."""
        kpts = self.robot.surface_points_sampler(q)
        b_size, n_pts = kpts.shape[0], kpts.shape[1]
        dist = torch.cat(
            [obs.signed_distance(kpts.reshape(-1, 2)).reshape(b_size, n_pts, -1) for obs in obstacles],
            dim=-1,
        )
        return dist.min(dim=-1)[0].min(dim=-1)[0]

    def sdf_and_grad_q(
        self,
        q: torch.Tensor,
        obstacles: Sequence[Circle],
        as_numpy: bool = False,
    ) -> Tuple[Union[torch.Tensor, np.ndarray], Union[torch.Tensor, np.ndarray]]:
        """Evaluate task-space SDF and its joint-space gradient dh/dq."""
        q_in = q.to(device=self.device, dtype=torch.float32).detach().clone().requires_grad_(True)
        d = self.sdf(q_in, obstacles)
        grad = torch.autograd.grad(d, q_in, torch.ones_like(d), create_graph=False)[0]
        if as_numpy:
            return d.detach().cpu().numpy(), grad.detach().cpu().numpy().reshape(-1, 2)
        return d, grad

    def sdf_and_grad_x(
        self,
        q: torch.Tensor,
        obstacle: Circle,
        as_numpy: bool = False,
    ) -> Tuple[Union[torch.Tensor, np.ndarray], ...]:
        """Evaluate distance and gradient dh/dp w.r.t. obstacle center p (task space)."""
        q_in = q.to(device=self.device, dtype=torch.float32).detach()
        kpts = self.robot.surface_points_sampler(q_in)  # (B, N, 2)
        b_size, n_pts = kpts.shape[0], kpts.shape[1]
        dist = obstacle.signed_distance(kpts.reshape(-1, 2)).reshape(b_size, n_pts)
        _, min_idx = torch.min(dist, dim=-1)
        closest_robot_pt = kpts[torch.arange(b_size, device=self.device), min_idx].detach()  # (B, 2)

        center = obstacle.center.detach().clone().unsqueeze(0).expand(b_size, -1).requires_grad_(True)
        dist_center = torch.norm(closest_robot_pt - center, dim=-1)
        grad_x = torch.autograd.grad(dist_center, center, torch.ones_like(dist_center), create_graph=False)[0]
        if as_numpy:
            return (
                dist_center.detach().cpu().numpy(),
                grad_x.detach().cpu().numpy().reshape(-1, 2),
                center.detach().cpu().numpy().reshape(-1, 2),
                closest_robot_pt.detach().cpu().numpy().reshape(-1, 2),
            )
        return dist_center, grad_x, center, closest_robot_pt

    # ------------------------------------------------------------------
    # Configuration-space Distance Field (CDF) via precomputed zero-level set
    # ------------------------------------------------------------------

    def _lookup_contact_configs(
        self,
        obstacles: Sequence[Circle],
        sample_size: int = 64,
        deterministic: bool = True,
    ) -> torch.Tensor:
        if self.q_template is None:
            raise RuntimeError("2D CDF lookup grid is not loaded. Initialize with load_grid=True.")
        obj_points = torch.cat(
            [obs.sample_surface(sample_size, deterministic=deterministic) for obs in obstacles],
            dim=0,
        )
        grid = self.x_to_grid(obj_points)
        q_list = self.q_template[grid[:, 0], grid[:, 1]].reshape(-1, 2)
        valid = torch.isfinite(q_list[:, 0])
        return q_list[valid]

    def cdf_and_grad_q(
        self,
        q: torch.Tensor,
        obstacles: Sequence[Circle],
        sample_size: int = 64,
        as_numpy: bool = False,
        deterministic: bool = True,
    ) -> Tuple[Union[torch.Tensor, np.ndarray], Union[torch.Tensor, np.ndarray]]:
        """Evaluate 2D C-space distance d_c(q, p) and gradient dd_c/dq."""
        q_in = q.to(device=self.device, dtype=torch.float32).detach().clone().requires_grad_(True)
        q_list = self._lookup_contact_configs(obstacles, sample_size=sample_size, deterministic=deterministic)
        if q_list.shape[0] == 0:
            d = torch.full((q_in.shape[0],), 4.5, dtype=torch.float32, device=self.device)
            grad = torch.zeros_like(q_in)
        else:
            dist = torch.norm(q_in.unsqueeze(1) - q_list.unsqueeze(0), dim=-1)
            d, _ = torch.min(dist, dim=-1)
            grad = torch.autograd.grad(d, q_in, torch.ones_like(d), create_graph=False)[0]
        if as_numpy:
            return d.detach().cpu().numpy(), grad.detach().cpu().numpy().reshape(-1, 2)
        return d, grad

    def cdf_closest_contact(
        self,
        q: torch.Tensor,
        obstacles: Sequence[Circle],
        sample_size: int = 100,
        as_numpy: bool = False,
        deterministic: bool = True,
    ) -> Tuple[Union[torch.Tensor, np.ndarray], ...]:
        """Find closest zero-level-set contact configuration q* and gradient dd_c/dq*."""
        q_in = q.to(device=self.device, dtype=torch.float32).detach()
        q_list = self._lookup_contact_configs(obstacles, sample_size=sample_size, deterministic=deterministic)
        if q_list.shape[0] == 0:
            d_obj = torch.full((q_in.shape[0],), 10.0, dtype=torch.float32, device=self.device)
            grad_obj = torch.zeros_like(q_in)
            q_obj = torch.zeros_like(q_in)
        else:
            dist = torch.norm(q_in.unsqueeze(1) - q_list.unsqueeze(0), dim=-1)
            _, min_idx = torch.min(dist, dim=-1)
            q_obj = q_list[min_idx].detach().clone().requires_grad_(True)
            d_obj = torch.norm(q_in - q_obj, dim=-1)
            grad_obj = torch.autograd.grad(d_obj, q_obj, torch.ones_like(d_obj), create_graph=False)[0]
        if as_numpy:
            return (
                d_obj.detach().cpu().numpy(),
                grad_obj.detach().cpu().numpy().reshape(-1, 2),
                q_obj.detach().cpu().numpy().reshape(-1, 2),
            )
        return d_obj, grad_obj, q_obj

    def cdf_mlp_and_grads(
        self,
        q: torch.Tensor,
        point_x: torch.Tensor,
        as_numpy: bool = False,
    ) -> Tuple[Union[torch.Tensor, np.ndarray], ...]:
        """Evaluate pretrained 2D neural CDF MLP(x, q) and gradients wrt q and x."""
        if self.mlp_model is None:
            raise RuntimeError("2D neural CDF MLP is not loaded. Initialize with load_mlp=True.")
        q_in = q.to(device=self.device, dtype=torch.float32).detach().clone().requires_grad_(True)
        x_in = point_x.to(device=self.device, dtype=torch.float32).detach().clone().requires_grad_(True)
        x_cat = x_in.unsqueeze(1).expand(-1, len(q_in), -1).reshape(-1, 2)
        q_cat = q_in.unsqueeze(0).expand(len(x_in), -1, -1).reshape(-1, 2)
        pred = self.mlp_model(torch.cat([x_cat, q_cat], dim=-1)).reshape(len(x_in), len(q_in))
        d, _ = pred.min(dim=0)
        grad_q, grad_x = torch.autograd.grad(d, [q_in, x_in], torch.ones_like(d), create_graph=False)
        if as_numpy:
            return (
                d.detach().cpu().numpy(),
                grad_q.detach().cpu().numpy().reshape(-1, 2),
                grad_x.detach().cpu().numpy().reshape(-1, 2),
            )
        return d, grad_q, grad_x

    # ------------------------------------------------------------------
    # Time derivative dh/dt for dynamic objects/obstacles
    # ------------------------------------------------------------------

    def compute_time_derivative(
        self,
        q: torch.Tensor,
        center: np.ndarray,
        vel: np.ndarray,
        radius: float,
        field_type: str,
        dt: float,
        is_static: bool = False,
    ) -> float:
        """Compute dh/dt induced by a moving 2D circular object or obstacle.

        Args:
            q: Robot configuration tensor of shape (1, 2).
            center: Obstacle/object center (2,).
            vel: Obstacle/object linear velocity (2,).
            radius: Circle radius.
            field_type: `'sdf'` or `'cdf'`.
            dt: Time step for finite-difference C-space contact velocity estimation.
            is_static: If True, immediately returns 0.0.
        """
        if is_static or np.allclose(vel, 0.0):
            return 0.0

        obs_now = self._make_circle(center, radius)
        if field_type == "sdf":
            _, grad_x, _, _ = self.sdf_and_grad_x(q, obs_now, as_numpy=True)
            return float((grad_x @ np.asarray(vel, dtype=float).reshape(2, 1)).item())

        if field_type != "cdf":
            raise ValueError(f"Unsupported field_type: {field_type!r} (expected 'sdf' or 'cdf').")

        d_now, grad_q_star, q_now = self.cdf_closest_contact(q, [obs_now], as_numpy=True)
        if float(d_now[0]) >= 9.99 and np.all(grad_q_star == 0.0) and np.all(q_now == 0.0):
            return 0.0

        # Near contact, fall back to analytical task-space SDF time derivative to avoid discrete
        # IK-branch jumps in the precomputed 2D lookup grid (matches paper's hybrid switching).
        if float(d_now[0]) < 1.5:
            _, grad_x, _, _ = self.sdf_and_grad_x(q, obs_now, as_numpy=True)
            return float((grad_x @ np.asarray(vel, dtype=float).reshape(2, 1)).item())

        next_center = np.asarray(center, dtype=float) + np.asarray(vel, dtype=float) * dt
        obs_next = self._make_circle(next_center, radius)
        d_next, grad_next, q_next = self.cdf_closest_contact(q, [obs_next], as_numpy=True)
        if float(d_next[0]) >= 9.99 and np.all(grad_next == 0.0) and np.all(q_next == 0.0):
            return 0.0

        # Wrap periodic joint angles onto [-pi, pi] and guard against discrete IK-branch jumps
        delta_q = (q_next - q_now + math.pi) % (2.0 * math.pi) - math.pi
        if float(np.linalg.norm(delta_q)) > 0.6:
            _, grad_x, _, _ = self.sdf_and_grad_x(q, obs_now, as_numpy=True)
            return float((grad_x @ np.asarray(vel, dtype=float).reshape(2, 1)).item())

        dq_star_dt = delta_q / dt
        return float((grad_q_star @ dq_star_dt.T).item())

    def evaluate_obstacle(
        self,
        q: np.ndarray,
        center: np.ndarray,
        vel: np.ndarray,
        radius: float,
        field_type: str,
        dt: float,
        is_static: bool = False,
        sdf_fallback_threshold: float = 0.1,
    ) -> dict:
        """Evaluate distance, dq gradient, dh/dt, and task-space safety distance for one obstacle."""
        q_t = torch.tensor(q[:2], dtype=torch.float32, device=self.device).reshape(1, 2)
        circle = self._make_circle(center, radius)

        dist_sdf, grad_sdf = self.sdf_and_grad_q(q_t, [circle], as_numpy=True)
        dist_sdf_val = float(dist_sdf[0])

        if field_type == "sdf":
            dh_dt = self.compute_time_derivative(q_t, center, vel, radius, "sdf", dt, is_static=is_static)
            return {
                "dist": dist_sdf_val,
                "grad_q": grad_sdf,
                "dh_dt": dh_dt,
                "dist_sdf": dist_sdf_val,
                "used_field": "sdf",
            }

        if field_type == "cdf":
            if dist_sdf_val < sdf_fallback_threshold:
                dh_dt = self.compute_time_derivative(q_t, center, vel, radius, "sdf", dt, is_static=is_static)
                return {
                    "dist": dist_sdf_val,
                    "grad_q": grad_sdf,
                    "dh_dt": dh_dt,
                    "dist_sdf": dist_sdf_val,
                    "used_field": "sdf_fallback",
                }
            dist_cdf, grad_cdf = self.cdf_and_grad_q(q_t, [circle], as_numpy=True)
            dh_dt = self.compute_time_derivative(q_t, center, vel, radius, "cdf", dt, is_static=is_static)
            return {
                "dist": float(dist_cdf[0]),
                "grad_q": grad_cdf,
                "dh_dt": dh_dt,
                "dist_sdf": dist_sdf_val,
                "used_field": "cdf",
            }

        raise ValueError(f"Unsupported field_type: {field_type!r}")
