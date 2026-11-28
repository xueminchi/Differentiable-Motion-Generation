"""Bernstein Polynomial whole-body Signed Distance Field (BP-SDF) for Franka Panda.

Adapted from Idiap RDF (`bf_sdf.py` and `utils.py`, MIT License):
Copyright (c) 2023 Idiap Research Institute <contact@idiap.ch>
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple, Union

import torch

from dmg.distance_fields.franka_kinematics import PandaKinematics


def transform_points(points: torch.Tensor, trans: torch.Tensor) -> torch.Tensor:
    """Transform points (N, 3) by batched SE(3) matrices trans (B, 4, 4) -> (B, N, 3)."""
    batch_size = trans.shape[0]
    n_pts = points.shape[0]
    ones = torch.ones((batch_size, n_pts, 1), dtype=torch.float32, device=trans.device)
    pts_h = torch.cat([points.float().unsqueeze(0).expand(batch_size, n_pts, 3), ones], dim=-1)
    pts_out = torch.matmul(trans.float(), pts_h.transpose(1, 2)).transpose(1, 2)
    return pts_out[:, :, :3]


class BernsteinPolynomialSDF:
    """Evaluates whole-body Franka Panda SDF and spatial gradients using Bernstein basis polynomials."""

    def __init__(
        self,
        n_func: int,
        domain_min: float,
        domain_max: float,
        robot: PandaKinematics,
        device: Union[str, torch.device] = "cpu",
    ) -> None:
        self.n_func = int(n_func)
        self.domain_min = float(domain_min)
        self.domain_max = float(domain_max)
        self.robot = robot
        self.device = torch.device(device)

    @staticmethod
    def _binomial_coefficient(n: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        return torch.exp(torch.lgamma(n + 1) - torch.lgamma(k + 1) - torch.lgamma(n - k + 1))

    def build_bernstein_t(
        self,
        t: torch.Tensor,
        use_derivative: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        t = torch.clamp(t, min=1e-4, max=1.0 - 1e-4)
        n = self.n_func - 1
        i = torch.arange(self.n_func, device=self.device, dtype=torch.float32)
        n_t = torch.tensor(float(n), device=self.device, dtype=torch.float32)
        comb = self._binomial_coefficient(n_t, i)

        phi = comb * (1.0 - t).unsqueeze(-1) ** (n - i) * t.unsqueeze(-1) ** i
        if not use_derivative:
            return phi.float(), None

        dphi = (
            -comb * (n - i) * (1.0 - t).unsqueeze(-1) ** (n - i - 1) * t.unsqueeze(-1) ** i
            + comb * i * (1.0 - t).unsqueeze(-1) ** (n - i) * t.unsqueeze(-1) ** (i - 1)
        )
        dphi = torch.clamp(dphi, min=-1e4, max=1e4)
        return phi.float(), dphi.float()

    def build_basis_function_from_points(
        self,
        points: torch.Tensor,
        use_derivative: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        n_pts = points.shape[0]
        p_norm = ((points - self.domain_min) / (self.domain_max - self.domain_min)).reshape(-1)
        phi, d_phi = self.build_bernstein_t(p_norm, use_derivative=use_derivative)
        phi = phi.reshape(n_pts, 3, self.n_func)
        phi_x, phi_y, phi_z = phi[:, 0, :], phi[:, 1, :], phi[:, 2, :]
        phi_xy = torch.einsum("ij,ik->ijk", phi_x, phi_y).reshape(-1, self.n_func**2)
        phi_xyz = torch.einsum("ij,ik->ijk", phi_xy, phi_z).reshape(-1, self.n_func**3)
        if not use_derivative:
            return phi_xyz, None

        assert d_phi is not None
        d_phi = d_phi.reshape(n_pts, 3, self.n_func)
        d_phi_x_1d, d_phi_y_1d, d_phi_z_1d = d_phi[:, 0, :], d_phi[:, 1, :], d_phi[:, 2, :]
        d_phi_x = torch.einsum(
            "ij,ik->ijk",
            torch.einsum("ij,ik->ijk", d_phi_x_1d, phi_y).reshape(-1, self.n_func**2),
            phi_z,
        ).reshape(-1, self.n_func**3)
        d_phi_y = torch.einsum(
            "ij,ik->ijk",
            torch.einsum("ij,ik->ijk", phi_x, d_phi_y_1d).reshape(-1, self.n_func**2),
            phi_z,
        ).reshape(-1, self.n_func**3)
        d_phi_z = torch.einsum("ij,ik->ijk", phi_xy, d_phi_z_1d).reshape(-1, self.n_func**3)
        d_phi_xyz = torch.stack([d_phi_x, d_phi_y, d_phi_z], dim=-1)
        return phi_xyz, d_phi_xyz

    def get_whole_body_sdf_batch(
        self,
        x: torch.Tensor,
        pose: torch.Tensor,
        theta: torch.Tensor,
        model: Dict[int, dict],
        use_derivative: bool = True,
        used_links: Sequence[int] = (0, 1, 2, 3, 4, 5, 6, 7, 8),
        return_index: bool = False,
    ):
        """Evaluate batched whole-body SDF (and optional spatial gradient dd/dx in base frame).

        Args:
            x: Query points in world frame of shape (N, 3).
            pose: Robot base transforms of shape (B, 4, 4).
            theta: Joint angles of shape (B, 7).
            model: Pretrained Bernstein polynomial link dictionary (`rdf_franka_bp8.pt`).
            use_derivative: If True, also return gradient dd/dx of shape (B, N, 3).
            used_links: Link indices to include (0..8).
            return_index: If True, also return closest link index (B, N).
        """
        batch_size = theta.shape[0]
        n_pts = x.shape[0]
        num_links = len(used_links)

        offset = torch.cat([model[i]["offset"].unsqueeze(0) for i in used_links], dim=0).to(self.device)
        offset = offset.unsqueeze(0).expand(batch_size, num_links, 3).reshape(batch_size * num_links, 3).float()

        scale = torch.tensor([float(model[i]["scale"]) for i in used_links], device=self.device, dtype=torch.float32)
        scale = scale.unsqueeze(0).expand(batch_size, num_links).reshape(batch_size * num_links)

        trans_list = self.robot.get_transformations_each_link(pose, theta)
        fk_trans = torch.cat([t.unsqueeze(1) for t in trans_list], dim=1)[:, list(used_links), :, :].reshape(-1, 4, 4)

        x_local = transform_points(x.to(self.device), torch.linalg.inv(fk_trans))
        x_scaled = (x_local - offset.unsqueeze(1)) / scale.unsqueeze(-1).unsqueeze(-1)

        x_bounded = torch.clamp(x_scaled, min=-1.0 + 1e-2, max=1.0 - 1e-2)
        res_x = x_scaled - x_bounded

        weights_near = torch.cat([model[i]["weights"].unsqueeze(0) for i in used_links], dim=0).to(self.device).float()

        if not use_derivative:
            phi, _ = self.build_basis_function_from_points(
                x_bounded.reshape(batch_size * num_links * n_pts, 3),
                use_derivative=False,
            )
            phi = phi.reshape(batch_size, num_links, n_pts, -1).transpose(0, 1).reshape(num_links, batch_size * n_pts, -1)
            sdf = torch.einsum("ijk,ik->ij", phi, weights_near).reshape(num_links, batch_size, n_pts)
            sdf = sdf.transpose(0, 1).reshape(batch_size * num_links, n_pts)
            sdf = (sdf + res_x.norm(dim=-1)).reshape(batch_size, num_links, n_pts)
            sdf = sdf * scale.reshape(batch_size, num_links).unsqueeze(-1)
            sdf_value, idx = sdf.min(dim=1)
            if return_index:
                return sdf_value, None, idx
            return sdf_value, None

        phi, dphi = self.build_basis_function_from_points(
            x_bounded.reshape(batch_size * num_links * n_pts, 3),
            use_derivative=True,
        )
        assert dphi is not None
        phi_cat = torch.cat([phi.unsqueeze(-1), dphi], dim=-1)
        phi_cat = phi_cat.reshape(batch_size, num_links, n_pts, -1, 4).transpose(0, 1)
        phi_cat = phi_cat.reshape(num_links, batch_size * n_pts, -1, 4)

        output = torch.einsum("ijkl,ik->ijl", phi_cat, weights_near)
        output = output.reshape(num_links, batch_size, n_pts, 4).transpose(0, 1).reshape(batch_size * num_links, n_pts, 4)
        sdf = output[:, :, 0]
        gradient = output[:, :, 1:]

        sdf = (sdf + res_x.norm(dim=-1)).reshape(batch_size, num_links, n_pts)
        sdf = sdf * scale.reshape(batch_size, num_links).unsqueeze(-1)
        sdf_value, idx = sdf.min(dim=1)

        gradient = res_x + torch.nn.functional.normalize(gradient, dim=-1)
        gradient = torch.nn.functional.normalize(gradient, dim=-1).float()
        fk_rotation = fk_trans[:, :3, :3]
        grad_base = torch.einsum("ijk,ikl->ijl", fk_rotation, gradient.transpose(1, 2)).transpose(1, 2)
        grad_base = grad_base.reshape(batch_size, num_links, n_pts, 3)

        idx_grad = idx.unsqueeze(1).unsqueeze(-1).expand(batch_size, num_links, n_pts, 3)
        gradient_value = torch.gather(grad_base, 1, idx_grad)[:, 0, :, :]

        if return_index:
            return sdf_value, gradient_value, idx
        return sdf_value, gradient_value
