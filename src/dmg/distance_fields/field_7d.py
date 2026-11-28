"""7-DoF Franka Emika Panda neural CDF + Bernstein Polynomial SDF inference wrapper."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import numpy as np
import torch

from dmg.distance_fields.franka_bpsdf import BernsteinPolynomialSDF
from dmg.distance_fields.franka_kinematics import PandaKinematics
from dmg.models.mlp import MLPRegression
from dmg.paths import model_path


def _extract_state_dict(raw_ckpt: dict) -> dict:
    """Support both plain state_dicts and epoch-keyed checkpoints (e.g. {49900: state_dict})."""
    if "state_dict" in raw_ckpt and isinstance(raw_ckpt["state_dict"], dict):
        return raw_ckpt["state_dict"]
    if all(isinstance(k, int) for k in raw_ckpt.keys()):
        best_epoch = max(raw_ckpt.keys())
        return raw_ckpt[best_epoch]
    return raw_ckpt


class FrankaDistanceField:
    """Unified 7-DoF Franka Panda distance field supporting neural CDF and BP-SDF."""

    def __init__(
        self,
        device: Union[str, torch.device] = "cpu",
        cdf_model_path: Optional[Union[str, Path]] = None,
        bp_sdf_path: Optional[Union[str, Path]] = None,
        load_cdf: bool = True,
        load_sdf: bool = True,
    ) -> None:
        self.device = torch.device(device)
        self.panda = PandaKinematics(device=self.device)
        self.theta_min = self.panda.theta_min.detach().cpu().numpy()
        self.theta_max = self.panda.theta_max.detach().cpu().numpy()

        self.bp_sdf: Optional[BernsteinPolynomialSDF] = None
        self.bp_sdf_model: Optional[Dict[int, dict]] = None
        if load_sdf:
            resolved_bp = Path(bp_sdf_path) if bp_sdf_path is not None else model_path("rdf_franka_bp8.pt")
            self.bp_sdf = BernsteinPolynomialSDF(8, -1.0, 1.0, self.panda, device=self.device)
            self.bp_sdf_model = torch.load(resolved_bp, map_location=self.device, weights_only=False)

        self.cdf_model: Optional[MLPRegression] = None
        if load_cdf:
            resolved_cdf = Path(cdf_model_path) if cdf_model_path is not None else model_path("cdf_7d_franka.pt")
            self.cdf_model = MLPRegression(
                input_dims=10,
                output_dims=1,
                mlp_layers=(1024, 512, 256, 128, 128),
                skips=(),
                act_fn=torch.nn.ReLU,
                nerf=True,
            ).to(self.device)
            raw = torch.load(resolved_cdf, map_location=self.device, weights_only=False)
            self.cdf_model.load_state_dict(_extract_state_dict(raw))
            self.cdf_model.eval()

    def cdf_forward(self, x: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        """Evaluate raw neural CDF predictions for x (Nx, 3) and q (Nq, 7) -> (Nx * Nq, 1)."""
        if self.cdf_model is None:
            raise RuntimeError("7D neural CDF model is not loaded.")
        x_cat = x.unsqueeze(1).expand(-1, len(q), -1).reshape(-1, 3)
        q_cat = q.unsqueeze(0).expand(len(x), -1, -1).reshape(-1, 7)
        return self.cdf_model(torch.cat([x_cat, q_cat], dim=-1))

    def cdf_and_grads(
        self,
        x: torch.Tensor,
        q: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute minimum neural CDF distance d(q, x), dd/dq (Nq, 7), and dd/dx (Nx, 3)."""
        x_in = x.to(device=self.device, dtype=torch.float32).detach().clone().requires_grad_(True)
        q_in = q.to(device=self.device, dtype=torch.float32).detach().clone().requires_grad_(True)
        pred = self.cdf_forward(x_in, q_in).reshape(len(x_in), len(q_in))
        d = pred.min(dim=0)[0]
        grad_q, grad_x = torch.autograd.grad(d, [q_in, x_in], torch.ones_like(d), create_graph=False)
        return d, grad_q, grad_x

    def sdf_and_grads(
        self,
        x: torch.Tensor,
        q: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute whole-body BP-SDF distance d(q, x), dd/dq (Nq, 7), and dd/dx (B, Nx, 3)."""
        if self.bp_sdf is None or self.bp_sdf_model is None:
            raise RuntimeError("7D BP-SDF model is not loaded.")
        x_in = x.to(device=self.device, dtype=torch.float32).detach()
        q_in = q.to(device=self.device, dtype=torch.float32).detach().clone().requires_grad_(True)
        pose = torch.eye(4, dtype=torch.float32, device=self.device).unsqueeze(0).expand(len(q_in), -1, -1)

        sdf_vals, _ = self.bp_sdf.get_whole_body_sdf_batch(
            x_in, pose, q_in, self.bp_sdf_model, use_derivative=False
        )
        d = sdf_vals.min()
        grad_q = torch.autograd.grad(d, q_in, torch.ones_like(d), create_graph=False)[0]
        _, grad_x = self.bp_sdf.get_whole_body_sdf_batch(
            x_in, pose, q_in.detach(), self.bp_sdf_model, use_derivative=True
        )
        return d, grad_q, grad_x

    def sdf_value(self, x: torch.Tensor, q: torch.Tensor) -> float:
        """Fast scalar whole-body SDF check without gradient computation."""
        if self.bp_sdf is None or self.bp_sdf_model is None:
            raise RuntimeError("7D BP-SDF model is not loaded.")
        with torch.no_grad():
            x_in = x.to(device=self.device, dtype=torch.float32).reshape(-1, 3)
            q_in = q.to(device=self.device, dtype=torch.float32).reshape(-1, 7)
            pose = torch.eye(4, dtype=torch.float32, device=self.device).unsqueeze(0).expand(len(q_in), -1, -1)
            sdf_vals, _ = self.bp_sdf.get_whole_body_sdf_batch(
                x_in, pose, q_in, self.bp_sdf_model, use_derivative=False
            )
            return float(sdf_vals.min().item())

    def evaluate_obstacle(
        self,
        q: np.ndarray,
        pos: np.ndarray,
        vel: np.ndarray,
        field_type: str,
        sdf_fallback_threshold: Optional[float] = None,
    ) -> dict:
        """Evaluate distance, dq gradient, dx gradient, dh/dt, and ground-truth SDF for one 3D obstacle."""
        q_t = torch.tensor(q, dtype=torch.float32, device=self.device).reshape(1, 7)
        x_t = torch.tensor(pos, dtype=torch.float32, device=self.device).reshape(1, 3)
        vel_np = np.asarray(vel, dtype=float).reshape(3,)

        sdf_check = self.sdf_value(x_t, q_t)

        if field_type == "sdf":
            d_s, gq_s, gx_s = self.sdf_and_grads(x_t, q_t)
            gq_np = gq_s.detach().cpu().numpy().reshape(1, 7)
            gx_np = gx_s.detach().cpu().numpy().reshape(1, 3)
            return {
                "dist": float(d_s.item()),
                "grad_q": gq_np,
                "grad_x": gx_np,
                "dh_dt": float(np.dot(gx_np.ravel(), vel_np)),
                "dist_sdf": sdf_check,
                "used_field": "sdf",
            }

        if field_type == "cdf":
            d_c, gq_c, gx_c = self.cdf_and_grads(x_t, q_t)
            d_c_val = float(d_c.item())
            if sdf_fallback_threshold is not None and d_c_val < sdf_fallback_threshold:
                d_s, gq_s, gx_s = self.sdf_and_grads(x_t, q_t)
                gq_np = gq_s.detach().cpu().numpy().reshape(1, 7)
                gx_np = gx_s.detach().cpu().numpy().reshape(1, 3)
                return {
                    "dist": float(d_s.item()),
                    "grad_q": gq_np,
                    "grad_x": gx_np,
                    "dh_dt": float(np.dot(gx_np.ravel(), vel_np)),
                    "dist_sdf": sdf_check,
                    "used_field": "sdf_fallback",
                }
            gq_np = gq_c.detach().cpu().numpy().reshape(1, 7)
            gx_np = gx_c.detach().cpu().numpy().reshape(1, 3)
            return {
                "dist": d_c_val,
                "grad_q": gq_np,
                "grad_x": gx_np,
                "dh_dt": float(np.dot(gx_np.ravel(), vel_np)),
                "dist_sdf": sdf_check,
                "used_field": "cdf",
            }

        raise ValueError(f"Unsupported field_type: {field_type!r} (expected 'cdf' or 'sdf').")

    @staticmethod
    def project_to_contact(q: torch.Tensor, d: torch.Tensor, grad_q: torch.Tensor) -> torch.Tensor:
        """One-step C-space gradient projection onto the zero-level contact manifold."""
        return q - grad_q * d.unsqueeze(-1)
