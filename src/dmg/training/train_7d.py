"""7-DoF Franka Panda CDF offline data generation and neural MLP training.

Removes the PyTorch3D dependency by using pure-PyTorch Farthest Point Sampling.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import numpy as np
import torch

from dmg.distance_fields.franka_bpsdf import BernsteinPolynomialSDF
from dmg.distance_fields.franka_kinematics import PandaKinematics
from dmg.models.mlp import MLPRegression
from dmg.paths import model_path
from dmg.training.fps import farthest_point_sample


class FrankaCDFDataGenerator:
    """Generates zero-level-set contact configurations (q*, link_idx) for 3D workspace points."""

    def __init__(
        self,
        device: Union[str, torch.device] = "cuda",
        bp_sdf_path: Optional[Union[str, Path]] = None,
        workspace: Tuple[Tuple[float, float, float], Tuple[float, float, float]] = (
            (-0.5, -0.5, 0.0),
            (0.5, 0.5, 1.0),
        ),
        n_discrete: int = 20,
        batch_size: int = 20000,
        epsilon: float = 1e-3,
    ) -> None:
        self.device = torch.device(device)
        self.panda = PandaKinematics(device=self.device)
        self.bp_sdf = BernsteinPolynomialSDF(8, -1.0, 1.0, self.panda, device=self.device)
        resolved_bp = Path(bp_sdf_path) if bp_sdf_path is not None else model_path("rdf_franka_bp8.pt")
        self.bp_model = torch.load(resolved_bp, map_location=self.device, weights_only=False)

        self.q_min = self.panda.theta_min
        self.q_max = self.panda.theta_max
        self.workspace = workspace
        self.n_discrete = int(n_discrete)
        self.batch_size = int(batch_size)
        self.epsilon = float(epsilon)

    def compute_sdf(self, x: torch.Tensor, q: torch.Tensor, return_index: bool = False):
        pose = torch.eye(4, dtype=torch.float32, device=self.device).unsqueeze(0).expand(len(q), -1, -1)
        if not return_index:
            d, _ = self.bp_sdf.get_whole_body_sdf_batch(x, pose, q, self.bp_model, use_derivative=False)
            return d.min(dim=1)[0]
        d, _, idx = self.bp_sdf.get_whole_body_sdf_batch(
            x, pose, q, self.bp_model, use_derivative=False, return_index=True
        )
        d_min, pts_idx = d.min(dim=1)
        link_idx = idx[torch.arange(len(idx), device=self.device), pts_idx]
        return d_min, link_idx

    def find_contact_configs(
        self,
        x: torch.Tensor,
        batch_size: Optional[int] = None,
        max_iter: int = 50,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Optimize random 7-DoF configs onto the contact manifold {q : sdf(x, q) = 0}."""
        from torchmin import minimize

        bs = self.batch_size if batch_size is None else int(batch_size)
        x_dev = x.to(device=self.device, dtype=torch.float32)

        def cost_fn(q: torch.Tensor) -> torch.Tensor:
            d = self.compute_sdf(x_dev, q, return_index=False)
            return torch.sum(d**2)

        q0 = torch.rand(bs, 7, device=self.device) * (self.q_max - self.q_min) + self.q_min
        res = minimize(
            cost_fn,
            q0,
            method="l-bfgs",
            options={"line_search": "strong-wolfe"},
            max_iter=max_iter,
            disp=0,
        )
        with torch.no_grad():
            d, link_idx = self.compute_sdf(x_dev, res.x, return_index=True)
            d, link_idx = d.squeeze(), link_idx.squeeze()
            mask = (torch.abs(d) < self.epsilon) & ((res.x > self.q_min) & (res.x < self.q_max)).all(dim=1)
            return res.x[mask], link_idx[mask]

    def generate_dataset(
        self,
        output_pt_path: Union[str, Path],
        max_q_per_link: int = 100,
        max_points: Optional[int] = None,
        lbfgs_iters: int = 50,
    ) -> Dict[str, torch.Tensor]:
        """Generate and pack offline training dataset into a single `data.pt` tensor dict."""
        xs = torch.linspace(self.workspace[0][0], self.workspace[1][0], self.n_discrete, device=self.device)
        ys = torch.linspace(self.workspace[0][1], self.workspace[1][1], self.n_discrete, device=self.device)
        zs = torch.linspace(self.workspace[0][2], self.workspace[1][2], self.n_discrete, device=self.device)
        gx, gy, gz = torch.meshgrid(xs, ys, zs, indexing="ij")
        pts = torch.stack([gx, gy, gz], dim=-1).reshape(-1, 3)
        if max_points is not None:
            pts = pts[: int(max_points)]

        x_list = []
        q_lib_list = []
        k_list = []

        for idx, pt in enumerate(pts):
            t0 = time.perf_counter()
            q_valid, link_idx = self.find_contact_configs(pt.unsqueeze(0), max_iter=lbfgs_iters)
            if len(q_valid) == 0:
                continue

            link_idx = link_idx.clone()
            link_idx[link_idx == 7] = 6
            link_idx[link_idx == 8] = 7

            q_lib = torch.full((max_q_per_link, 7, 7), float("inf"), dtype=torch.float32, device=self.device)
            for link_i in range(1, 8):
                q_link = q_valid[link_idx == link_i]
                if len(q_link) > max_q_per_link:
                    q_lib[:, :, link_i - 1] = farthest_point_sample(q_link, max_q_per_link)
                elif len(q_link) > 0:
                    q_lib[: len(q_link), :, link_i - 1] = q_link

            x_list.append(pt.detach().cpu())
            q_lib_list.append(q_lib.detach().cpu())
            k_list.append(idx)
            print(
                f"[7D DataGen] point {idx + 1}/{len(pts)} | valid_q={len(q_valid)} | {time.perf_counter() - t0:.2f}s"
            )

        if not x_list:
            raise RuntimeError("No valid contact configurations found; try increasing batch_size or epsilon.")

        dataset = {
            "x": torch.stack(x_list, dim=0),
            "q": torch.stack(q_lib_list, dim=0),
            "k": torch.tensor(k_list, dtype=torch.long),
        }
        out = Path(output_pt_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(dataset, out)
        return dataset


class FrankaCDFTrainer:
    """Trains the 7-DoF neural Configuration Space Distance Field MLP."""

    def __init__(
        self,
        dataset_path: Union[str, Path],
        device: Union[str, torch.device] = "cuda",
        batch_x: int = 10,
        batch_q: int = 100,
    ) -> None:
        self.device = torch.device(device)
        self.panda = PandaKinematics(device=self.device)
        raw = torch.load(dataset_path, map_location=self.device, weights_only=False)
        self.x_data = raw["x"].to(self.device).float()
        self.q_data = raw["q"].to(self.device).float()
        self.max_q_per_link = int(self.q_data.shape[1])
        self.batch_x = int(batch_x)
        self.batch_q = int(batch_q)

    def sample_q(self, batch_q: Optional[int] = None) -> torch.Tensor:
        bq = self.batch_q if batch_q is None else int(batch_q)
        q = self.panda.theta_min + torch.rand(bq, 7, device=self.device) * (self.panda.theta_max - self.panda.theta_min)
        return q.requires_grad_(True)

    def decode_distance(self, q_batch: torch.Tensor, q_lib: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute ground-truth C-space distance and unit gradient across active kinematic prefixes."""
        bx = q_lib.shape[0]
        bq = q_batch.shape[0]
        d_tensor = torch.full((bx, bq, 7), float("inf"), dtype=torch.float32, device=self.device)
        grad_tensor = torch.zeros((bx, bq, 7, 7), dtype=torch.float32, device=self.device)

        for i in range(7):
            q_lib_prefix = q_lib[:, :, : i + 1, i].reshape(bx * self.max_q_per_link, i + 1)
            q_lib_exp = q_lib_prefix.unsqueeze(0).expand(bq, -1, -1)
            q_batch_exp = q_batch[:, : i + 1].unsqueeze(1).expand(-1, bx * self.max_q_per_link, -1)
            d_norm = torch.norm(q_batch_exp - q_lib_exp, dim=-1).reshape(bq, bx, self.max_q_per_link)
            d_min, min_idx = d_norm.min(dim=-1)
            valid_d = torch.isfinite(d_min)
            if valid_d.any():
                safe_d = torch.where(valid_d, d_min, torch.zeros_like(d_min))
                grad = torch.autograd.grad(
                    safe_d.reshape(-1),
                    q_batch_exp,
                    torch.ones_like(safe_d.reshape(-1)),
                    retain_graph=True,
                )[0]
                grad_min_q = grad.reshape(bq, bx, self.max_q_per_link, i + 1).gather(
                    2, min_idx.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, -1, i + 1)
                )[:, :, 0, :]
                grad_tensor[:, :, : i + 1, i] = grad_min_q.transpose(0, 1)
            d_tensor[:, :, i] = d_min.transpose(0, 1)

        d, d_min_idx = d_tensor.min(dim=-1)
        grad_final = grad_tensor.gather(3, d_min_idx.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 7, 7))[:, :, :, 0]
        return d, grad_final

    def train(
        self,
        output_path: Union[str, Path],
        epochs: int = 20000,
        lr: float = 1e-3,
        log_every: int = 100,
        use_amp: bool = True,
    ) -> MLPRegression:
        """Train 7D neural CDF with MSE + Eikonal + Tension (Laplacian) + Cosine gradient losses."""
        model = MLPRegression(
            input_dims=10,
            output_dims=1,
            mlp_layers=(1024, 512, 256, 128, 128),
            skips=(),
            act_fn=torch.nn.ReLU,
            nerf=True,
        ).to(self.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=5000, threshold=0.01, threshold_mode="rel", eps=1e-4
        )
        amp_enabled = bool(use_amp and self.device.type == "cuda")
        scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
        cos_sim = torch.nn.CosineSimilarity(dim=1, eps=1e-6)

        for epoch in range(1, epochs + 1):
            model.train()
            idx = torch.randint(0, len(self.x_data), (self.batch_x,), device=self.device)
            x_batch = self.x_data[idx]
            q_lib = self.q_data[idx]
            q_batch = self.sample_q()
            d_gt, grad_gt = self.decode_distance(q_batch, q_lib)

            x_inputs = x_batch.unsqueeze(1).expand(-1, self.batch_q, -1).reshape(-1, 3).detach()
            q_inputs = q_batch.unsqueeze(0).expand(self.batch_x, -1, -1).reshape(-1, 7).detach().requires_grad_(True)
            targets = d_gt.detach().reshape(-1, 1)
            gt_grad = grad_gt.detach().reshape(-1, 7)

            finite_mask = torch.isfinite(targets[:, 0])
            if not finite_mask.any():
                continue

            with torch.amp.autocast(device_type=self.device.type, enabled=amp_enabled):
                d_pred = model(torch.cat([x_inputs, q_inputs], dim=-1))
                d_grad_pred = torch.autograd.grad(
                    d_pred, q_inputs, torch.ones_like(d_pred), retain_graph=True, create_graph=True
                )[0]
                dd_grad_pred = torch.autograd.grad(
                    d_grad_pred, q_inputs, torch.ones_like(d_grad_pred), retain_graph=True, create_graph=True
                )[0]

                d_loss = torch.mean((d_pred[finite_mask] - targets[finite_mask]) ** 2)
                eikonal_loss = torch.mean(torch.abs(d_grad_pred[finite_mask].norm(2, dim=-1) - 1.0))
                tension_loss = torch.mean(dd_grad_pred[finite_mask].square().sum(dim=-1))
                gradient_loss = torch.mean(1.0 - cos_sim(d_grad_pred[finite_mask], gt_grad[finite_mask]))
                loss = 5.0 * d_loss + 0.01 * eikonal_loss + 0.01 * tension_loss + 0.1 * gradient_loss

            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step(loss.detach())

            if epoch == 1 or epoch % log_every == 0 or epoch == epochs:
                print(
                    f"[7D CDF] epoch {epoch}/{epochs} | total={loss.item():.4f} "
                    f"mse={d_loss.item():.4f} eikonal={eikonal_loss.item():.4f} "
                    f"tension={tension_loss.item():.4f} grad={gradient_loss.item():.4f}"
                )

        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), out)
        return model
