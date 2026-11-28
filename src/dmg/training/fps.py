"""Pure-PyTorch Farthest Point Sampling (FPS), eliminating the PyTorch3D build dependency."""

from __future__ import annotations

import torch


@torch.no_grad()
def farthest_point_sample(points: torch.Tensor, k: int) -> torch.Tensor:
    """Select `k` well-spaced points from `points` of shape (N, D) using greedy FPS.

    Args:
        points: Tensor of shape (N, D) on CPU or CUDA.
        k: Number of points to select (must satisfy 1 <= k <= N).

    Returns:
        Selected subset tensor of shape (k, D).
    """
    n_pts = points.shape[0]
    if k <= 0 or k > n_pts:
        raise ValueError(f"Expected 1 <= k <= N ({n_pts}), got k={k}.")
    if k == n_pts:
        return points.clone()

    device = points.device
    selected_idx = torch.zeros(k, dtype=torch.long, device=device)
    distances = torch.full((n_pts,), float("inf"), dtype=points.dtype, device=device)
    farthest = 0

    for i in range(k):
        selected_idx[i] = farthest
        centroid = points[farthest].unsqueeze(0)  # (1, D)
        dist = torch.sum((points - centroid) ** 2, dim=-1)
        distances = torch.minimum(distances, dist)
        farthest = int(torch.argmax(distances).item())

    return points[selected_idx]
