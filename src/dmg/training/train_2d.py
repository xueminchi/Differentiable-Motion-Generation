"""2D Configuration-Space Distance Field (CDF) grid data generation and neural MLP training."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional, Tuple, Union

import torch

from dmg.distance_fields.primitives_2d import Circle
from dmg.distance_fields.robot_2d import PlanarArm2D
from dmg.models.mlp import MLPRegression


def generate_2d_cdf_grid(
    output_path: Union[str, Path],
    device: Union[str, torch.device] = "cuda",
    nb_grid: int = 100,
    workspace: Tuple[Tuple[float, float], Tuple[float, float]] = ((-3.0, -3.0), (3.0, 3.0)),
    batch_size: int = 20000,
    max_q_per_x: int = 200,
    sdf_tol: float = 1e-2,
    lbfgs_iters: int = 50,
    link_lengths: Tuple[float, float] = (2.0, 2.0),
) -> torch.Tensor:
    """Generate the 2D zero-level-set C-space lookup tensor of shape (nb_grid, nb_grid, max_q_per_x, 2)."""
    from torchmin import minimize

    dev = torch.device(device)
    arm = PlanarArm2D(link_lengths=link_lengths, device=dev)
    q_min = torch.tensor([-math.pi, -math.pi], dtype=torch.float32, device=dev)
    q_max = torch.tensor([math.pi, math.pi], dtype=torch.float32, device=dev)

    xs = torch.linspace(workspace[0][0], workspace[1][0], nb_grid, device=dev)
    ys = torch.linspace(workspace[0][1], workspace[1][1], nb_grid, device=dev)
    xx, yy = torch.meshgrid(xs, ys, indexing="ij")
    pts = torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=-1)

    grid_tensor = torch.full((nb_grid, nb_grid, max_q_per_x, 2), float("inf"), dtype=torch.float32, device=dev)

    for idx, pt in enumerate(pts):
        circle = Circle(center=pt, radius=0.001, device=dev)

        def cost_fn(q: torch.Tensor) -> torch.Tensor:
            kpts = arm.surface_points_sampler(q)
            b_size, n_pts = kpts.shape[0], kpts.shape[1]
            d = circle.signed_distance(kpts.reshape(-1, 2)).reshape(b_size, n_pts).min(dim=-1)[0]
            return torch.sum(d**2)

        q_init = torch.rand(batch_size, 2, device=dev) * (q_max - q_min) + q_min
        res = minimize(
            cost_fn,
            q_init,
            method="l-bfgs",
            options={"line_search": "strong-wolfe"},
            max_iter=lbfgs_iters,
            disp=0,
        )
        with torch.no_grad():
            kpts = arm.surface_points_sampler(res.x)
            b_size, n_pts = kpts.shape[0], kpts.shape[1]
            d_final = circle.signed_distance(kpts.reshape(-1, 2)).reshape(b_size, n_pts).min(dim=-1)[0]
            valid = (torch.abs(d_final) < sdf_tol) & ((res.x > q_min) & (res.x < q_max)).all(dim=1)
            q_valid = res.x[valid]
            if len(q_valid) > max_q_per_x:
                q_valid = q_valid[:max_q_per_x]
            i_idx, j_idx = divmod(idx, nb_grid)
            if len(q_valid) > 0:
                grid_tensor[i_idx, j_idx, : len(q_valid), :] = q_valid

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(grid_tensor.cpu(), out)
    return grid_tensor


def train_2d_cdf_mlp(
    grid_path: Union[str, Path],
    output_path: Union[str, Path],
    device: Union[str, torch.device] = "cuda",
    epochs: int = 10000,
    batch_x: int = 32,
    batch_q: int = 64,
    lr: float = 1e-3,
    workspace: Tuple[Tuple[float, float], Tuple[float, float]] = ((-3.0, -3.0), (3.0, 3.0)),
    log_every: int = 500,
) -> MLPRegression:
    """Train a 2D neural CDF MLPRegression(input_dims=4) from a precomputed 2D C-space lookup grid."""
    dev = torch.device(device)
    q_template = torch.load(grid_path, map_location=dev, weights_only=False).float()
    nb_grid = q_template.shape[0]

    xs = torch.linspace(workspace[0][0], workspace[1][0], nb_grid, device=dev)
    ys = torch.linspace(workspace[0][1], workspace[1][1], nb_grid, device=dev)
    xx, yy = torch.meshgrid(xs, ys, indexing="ij")
    pts_all = torch.stack([xx, yy], dim=-1).reshape(-1, 2)
    q_lib_all = q_template.reshape(-1, q_template.shape[2], 2)

    valid_cells = torch.isfinite(q_lib_all[:, 0, 0])
    pts_valid = pts_all[valid_cells]
    q_lib_valid = q_lib_all[valid_cells]

    model = MLPRegression(
        input_dims=4,
        output_dims=1,
        mlp_layers=(256, 256, 128, 128, 128),
        skips=(),
        act_fn=torch.nn.ReLU,
        nerf=True,
    ).to(dev)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    cos_sim = torch.nn.CosineSimilarity(dim=1, eps=1e-6)

    for epoch in range(1, epochs + 1):
        model.train()
        cell_idx = torch.randint(0, len(pts_valid), (batch_x,), device=dev)
        x_batch = pts_valid[cell_idx]  # (Bx, 2)
        q_lib = q_lib_valid[cell_idx]  # (Bx, M, 2)

        q_batch = (torch.rand(batch_q, 2, device=dev) * 2.0 - 1.0) * math.pi
        q_batch.requires_grad_(True)

        # Ground-truth C-space distance & gradient for each (x, q)
        diff = q_batch.unsqueeze(0).unsqueeze(2) - q_lib.unsqueeze(1)  # (Bx, Bq, M, 2)
        dists = torch.norm(diff, dim=-1)  # (Bx, Bq, M)
        dists = torch.where(torch.isfinite(dists), dists, torch.full_like(dists, 1e6))
        d_gt, min_idx = dists.min(dim=-1)  # (Bx, Bq)
        closest_q = q_lib.gather(1, min_idx.unsqueeze(-1).expand(-1, -1, 2))  # (Bx, Bq, 2)
        grad_gt = q_batch.unsqueeze(0) - closest_q
        grad_gt = torch.nn.functional.normalize(grad_gt, dim=-1).detach()

        x_in = x_batch.unsqueeze(1).expand(-1, batch_q, -1).reshape(-1, 2)
        q_in = q_batch.unsqueeze(0).expand(batch_x, -1, -1).reshape(-1, 2).detach().requires_grad_(True)
        d_pred = model(torch.cat([x_in, q_in], dim=-1))
        grad_pred = torch.autograd.grad(d_pred, q_in, torch.ones_like(d_pred), create_graph=True)[0]

        mse_loss = torch.mean((d_pred - d_gt.detach().reshape(-1, 1)) ** 2)
        eikonal_loss = torch.mean(torch.abs(grad_pred.norm(dim=-1) - 1.0))
        grad_loss = torch.mean(1.0 - cos_sim(grad_pred, grad_gt.reshape(-1, 2)))
        loss = 5.0 * mse_loss + 0.01 * eikonal_loss + 0.1 * grad_loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if epoch == 1 or epoch % log_every == 0 or epoch == epochs:
            print(
                f"[2D CDF] epoch {epoch}/{epochs} | total={loss.item():.4f} "
                f"mse={mse_loss.item():.4f} eikonal={eikonal_loss.item():.4f} grad={grad_loss.item():.4f}"
            )

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out)
    return model
