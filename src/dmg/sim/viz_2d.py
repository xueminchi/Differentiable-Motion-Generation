"""Headless-safe publication-quality plotting and GIF export for 2D planar arm experiments."""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import matplotlib

if not os.environ.get("DISPLAY") and matplotlib.get_backend().lower() != "agg":
    matplotlib.use("Agg")

import matplotlib.cm as cm
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from dmg.distance_fields.field_2d import PlanarDistanceField
from dmg.distance_fields.primitives_2d import Circle
from dmg.sim.runner_2d import SimulationResult2D

_PAPER_COLORS = ["#c1121f", "#023047", "#219ebc", "#e76f51"]


def _apply_paper_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "axes.facecolor": "#eaeaf2",
            "figure.dpi": 150,
        }
    )


def _fk_2d_np(q_batch: np.ndarray, l1: float = 2.0, l2: float = 2.0) -> np.ndarray:
    """Compute (N, 3, 2) joint coordinates [base, joint1, eef] for q_batch (N, 2)."""
    th1 = q_batch[:, 0]
    th2 = q_batch[:, 1]
    j1x = l1 * np.cos(th1)
    j1y = l1 * np.sin(th1)
    eex = j1x + l2 * np.cos(th1 + th2)
    eey = j1y + l2 * np.sin(th1 + th2)
    zeros = np.zeros_like(th1)
    return np.stack(
        [
            np.stack([zeros, zeros], axis=-1),
            np.stack([j1x, j1y], axis=-1),
            np.stack([eex, eey], axis=-1),
        ],
        axis=1,
    )


def _plot_cspace_background(
    ax: plt.Axes,
    field: PlanarDistanceField,
    obstacles: Sequence[Circle],
    field_type: str = "cdf",
    zero_color: str = "k",
) -> None:
    q_grid = field.q_sets
    sdf_grid, _ = field.sdf_and_grad_q(q_grid, obstacles, as_numpy=True)
    sdf_2d = sdf_grid.reshape(field.nb_grid, field.nb_grid)

    if field_type == "cdf":
        d_grid, _ = field.cdf_and_grad_q(q_grid, obstacles, as_numpy=True)
        z_2d = d_grid.reshape(field.nb_grid, field.nb_grid)
    else:
        z_2d = sdf_2d

    levels = [-0.5, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 5.0]
    ax.contourf(field.q0, field.q1, z_2d, cmap=plt.get_cmap("coolwarm"), levels=levels, extend="both")
    ax.contour(field.q0, field.q1, sdf_2d, levels=[0.0], linewidths=2.2, colors=zero_color)


def plot_fig1_distance_fields(
    field: PlanarDistanceField,
    output_path: Union[str, Path],
) -> Path:
    """Reproduce Paper Fig. 1: CDF vs SDF distance and gradient comparison in C-space and T-space."""
    _apply_paper_style()
    q_sample = torch.tensor([[math.pi / 2.0, 1.0]], dtype=torch.float32, device=field.device)
    obj_end = [2.5, 0.5]
    ys = np.arange(-1.5, 0.51, 0.15)
    traj_centers = [[2.5, float(y)] for y in ys]
    alphas = np.linspace(0.05, 0.25, len(traj_centers))

    circle_end = Circle(center=obj_end, radius=0.3, device=field.device)
    _, grad_q_star, q_star = field.cdf_closest_contact(q_sample, [circle_end], as_numpy=True)
    _, grad_sdf_q = field.sdf_and_grad_q(q_sample, [circle_end], as_numpy=True)
    _, _, p_obj, p_rob = field.sdf_and_grad_x(q_sample, circle_end, as_numpy=True)

    q_np = q_sample.detach().cpu().numpy()
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.8))

    # (a) CDF Configuration Space
    ax = axes[0]
    _plot_cspace_background(ax, field, [circle_end], field_type="cdf")
    for c, al in zip(traj_centers[:-1], alphas[:-1]):
        sdf_t, _ = field.sdf_and_grad_q(field.q_sets, [Circle(c, 0.3, device=field.device)], as_numpy=True)
        ax.contour(field.q0, field.q1, sdf_t.reshape(field.nb_grid, field.nb_grid), levels=[0.0], colors="k", alpha=al)
    ax.scatter(q_np[0, 0], q_np[0, 1], color="blue", marker="*", s=120, zorder=20, label=r"Start $q$")
    ax.scatter(q_star[0, 0], q_star[0, 1], color="red", marker="*", s=120, zorder=20, label=r"Contact $q^*$")
    ax.plot([q_np[0, 0], q_star[0, 0]], [q_np[0, 1], q_star[0, 1]], "k--", lw=1.8)
    ax.arrow(q_np[0, 0], q_np[0, 1], -grad_q_star[0, 0] * 0.5, -grad_q_star[0, 1] * 0.5, width=0.04, color="blue")
    ax.arrow(q_star[0, 0], q_star[0, 1], grad_q_star[0, 0] * 0.5, grad_q_star[0, 1] * 0.5, width=0.04, color="red")
    ax.set_title("(a) CDF: Configuration Space")
    ax.set_xlabel("$q_1$ (rad)")
    ax.set_ylabel("$q_2$ (rad)")
    ax.set_xlim(-math.pi, math.pi)
    ax.set_ylim(-math.pi, math.pi)
    ax.set_aspect("equal")
    ax.legend(loc="lower left", fontsize=8)

    # (b) CDF Task Space
    ax = axes[1]
    for c, al in zip(traj_centers[:-1], alphas[:-1]):
        ax.add_patch(plt.Circle(c, 0.3, color="k", alpha=al))
    ax.add_patch(circle_end.create_patch())
    pos_start = _fk_2d_np(q_np)[0]
    pos_star = _fk_2d_np(q_star)[0]
    ax.plot(pos_start[:, 0], pos_start[:, 1], "-o", color="blue", lw=2.2, label="Start")
    ax.plot(pos_star[:, 0], pos_star[:, 1], "-o", color="red", lw=2.2, label="Closest contact")
    ax.plot(0, 0, "o", markersize=10, markerfacecolor="#DDA15E", markeredgecolor="k")
    ax.set_title("(b) CDF: Task Space")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_xlim(-4, 4)
    ax.set_ylim(-4, 4)
    ax.set_aspect("equal")
    ax.legend(loc="lower left", fontsize=8)

    # (c) SDF Configuration Space
    ax = axes[2]
    _plot_cspace_background(ax, field, [circle_end], field_type="sdf")
    ax.scatter(q_np[0, 0], q_np[0, 1], color="blue", marker="*", s=120, zorder=20, label=r"Start $q$")
    ax.arrow(q_np[0, 0], q_np[0, 1], grad_sdf_q[0, 0] * 0.5, grad_sdf_q[0, 1] * 0.5, width=0.04, color="blue")
    ax.set_title("(c) SDF: Configuration Space")
    ax.set_xlabel("$q_1$ (rad)")
    ax.set_ylabel("$q_2$ (rad)")
    ax.set_xlim(-math.pi, math.pi)
    ax.set_ylim(-math.pi, math.pi)
    ax.set_aspect("equal")
    ax.legend(loc="lower left", fontsize=8)

    # (d) SDF Task Space
    ax = axes[3]
    for c, al in zip(traj_centers[:-1], alphas[:-1]):
        ax.add_patch(plt.Circle(c, 0.3, color="k", alpha=al))
    ax.add_patch(circle_end.create_patch())
    ax.plot(pos_start[:, 0], pos_start[:, 1], "-o", color="blue", lw=2.2, label="Start")
    ax.scatter(p_rob[0, 0], p_rob[0, 1], color="red", s=50, zorder=20, label="Closest point")
    ax.plot([p_rob[0, 0], p_obj[0, 0]], [p_rob[0, 1], p_obj[0, 1]], "k--", lw=1.6, label="$d_s(p,q)$")
    ax.plot(0, 0, "o", markersize=10, markerfacecolor="#DDA15E", markeredgecolor="k")
    ax.set_title("(d) SDF: Task Space")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_xlim(-4, 4)
    ax.set_ylim(-4, 4)
    ax.set_aspect("equal")
    ax.legend(loc="lower left", fontsize=8)

    plt.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_fig2_velocity_sweep(
    field: PlanarDistanceField,
    results_cdf: Dict[float, SimulationResult2D],
    results_sdf: Dict[float, SimulationResult2D],
    output_path: Union[str, Path],
) -> Path:
    """Reproduce Paper Fig. 2(a-d): CDF-TVCBF-QP vs SDF-TVCBF-QP across obstacle velocities."""
    _apply_paper_style()
    velocities = sorted(results_cdf.keys())
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 11.0))

    for col, (title_tag, field_type, res_map) in enumerate(
        [("CDF-TVCBF-QP", "cdf", results_cdf), ("SDF-TVCBF-QP", "sdf", results_sdf)]
    ):
        first_res = res_map[velocities[0]]
        init_obs_center = first_res.obs_traj[0, 0] if first_res.obs_traj.shape[0] > 0 else np.array([2.4, 2.4])
        obs_circle = Circle(init_obs_center, first_res.obs_radii[0], device=field.device)

        # Top row: C-space
        ax_c = axes[0, col]
        _plot_cspace_background(ax_c, field, [obs_circle], field_type=field_type)
        for idx, v in enumerate(velocities):
            r = res_map[v]
            color = _PAPER_COLORS[idx % len(_PAPER_COLORS)]
            ax_c.plot(r.q_traj[0], r.q_traj[1], "--", lw=2.0, color=color, label=f"$v={v}$ m/s")
        ax_c.plot(first_res.q_traj[0, 0], first_res.q_traj[1, 0], "bo", ms=7, label="Start")
        ax_c.plot(first_res.q_goal[0], first_res.q_goal[1], "ro", ms=7, label="Goal")
        ax_c.set_title(f"({'a' if col == 0 else 'b'}) C-Space: {title_tag}")
        ax_c.set_xlabel("$q_1$ (rad)")
        ax_c.set_ylabel("$q_2$ (rad)")
        ax_c.set_xlim(-math.pi, math.pi)
        ax_c.set_ylim(-math.pi, math.pi)
        ax_c.set_aspect("equal")
        ax_c.legend(loc="lower left", ncol=2, fontsize=8)

        # Bottom row: Task space
        ax_t = axes[1, col]
        for idx, v in enumerate(velocities):
            r = res_map[v]
            color = _PAPER_COLORS[idx % len(_PAPER_COLORS)]
            pts = _fk_2d_np(r.q_traj.T)
            ax_t.plot(pts[:, 2, 0], pts[:, 2, 1], "--", lw=1.8, color=color, label=f"$v={v}$ m/s (EEF)")
            ax_t.plot(pts[:, 1, 0], pts[:, 1, 1], ":", lw=1.2, color=color, alpha=0.65)
        p_start = _fk_2d_np(first_res.q_traj[:, :1].T)[0]
        p_goal = _fk_2d_np(first_res.q_goal.reshape(1, 2))[0]
        ax_t.plot(p_start[:, 0], p_start[:, 1], "-o", color="blue", lw=2.2, label="Start arm")
        ax_t.plot(p_goal[:, 0], p_goal[:, 1], "-o", color="red", lw=2.2, label="Goal arm")
        for k in range(0, len(first_res.obs_traj), max(1, len(first_res.obs_traj) // 12)):
            ax_t.add_patch(plt.Circle(first_res.obs_traj[k, 0], first_res.obs_radii[0], color="k", alpha=0.10))
        ax_t.add_patch(obs_circle.create_patch())
        ax_t.plot(0, 0, "o", markersize=10, markerfacecolor="#DDA15E", markeredgecolor="k", zorder=20)
        ax_t.set_title(f"({'c' if col == 0 else 'd'}) T-Space: {title_tag}")
        ax_t.set_xlabel("x (m)")
        ax_t.set_ylabel("y (m)")
        ax_t.set_xlim(-4.2, 4.2)
        ax_t.set_ylim(-4.2, 4.2)
        ax_t.set_aspect("equal")
        ax_t.legend(loc="lower left", ncol=2, fontsize=8)

    plt.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_fig3_whole_body(
    field: PlanarDistanceField,
    result: SimulationResult2D,
    output_path: Union[str, Path],
    snapshot_step: Optional[int] = None,
) -> Path:
    """Reproduce Paper Fig. 3(a-d): whole-body reaching + dynamic obstacle avoidance."""
    _apply_paper_style()
    snap = min(result.steps - 1, 22 if snapshot_step is None else snapshot_step)
    snap = max(1, snap)

    fig, axes = plt.subplots(1, 4, figsize=(20, 4.8))

    # (a) C-Space snapshot
    ax = axes[0]
    obs_circles = [Circle(result.obs_traj[snap, i], result.obs_radii[i], device=field.device) for i in range(result.obs_traj.shape[1])]
    obj_circles = [Circle(result.obj_traj[snap, i], result.obj_radii[i], device=field.device) for i in range(result.obj_traj.shape[1])]
    if obs_circles:
        _plot_cspace_background(ax, field, obs_circles, field_type="cdf", zero_color="k")
    if obj_circles:
        sdf_obj, _ = field.sdf_and_grad_q(field.q_sets, obj_circles, as_numpy=True)
        ax.contour(field.q0, field.q1, sdf_obj.reshape(field.nb_grid, field.nb_grid), levels=[0.0], linewidths=2.5, colors="#ffafcc")
    ax.plot(result.q_traj[0, : snap + 1], result.q_traj[1, : snap + 1], "--", color="#f9844a", lw=2.2)
    ax.plot(result.q_traj[0, 0], result.q_traj[1, 0], "bo", ms=7, label="Start")
    ax.plot(result.q_traj[0, snap], result.q_traj[1, snap], "ro", ms=7, label=f"Robot ($t={snap*result.dt:.1f}$s)")
    ax.set_title("(a) C-Space")
    ax.set_xlabel("$q_1$ (rad)")
    ax.set_ylabel("$q_2$ (rad)")
    ax.set_xlim(-math.pi, math.pi)
    ax.set_ylim(-math.pi, math.pi)
    ax.set_aspect("equal")
    handles = [
        Patch(edgecolor="k", facecolor="none", hatch="///", label="Obstacle"),
        Patch(edgecolor="#ffafcc", facecolor="none", label="Target object"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="b", label="Start"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="r", label="Robot"),
    ]
    ax.legend(handles=handles, loc="lower left", fontsize=8)

    # (b) T-Space snapshot
    ax = axes[1]
    pts = _fk_2d_np(result.q_traj[:, : snap + 1].T)
    alphas = np.linspace(0.08, 0.85, len(pts))
    for k in range(len(pts)):
        ax.plot(pts[k, :, 0], pts[k, :, 1], "-o", color="green", alpha=alphas[k], ms=3.5)
    ax.plot(pts[0, :, 0], pts[0, :, 1], "-", color="blue", lw=2.0, alpha=0.6, label="Start")
    ax.plot(pts[:, 2, 0], pts[:, 2, 1], "--", color="#780000", lw=1.8, label="End-effector")
    ax.plot(pts[:, 1, 0], pts[:, 1, 1], "--", color="#f77f00", lw=1.6, label="Joint 1")
    for k in range(snap + 1):
        al = 0.04 + 0.35 * (k / max(1, snap))
        for j in range(result.obs_traj.shape[1]):
            ax.add_patch(plt.Circle(result.obs_traj[k, j], result.obs_radii[j], color="k", alpha=al))
        for j in range(result.obj_traj.shape[1]):
            ax.add_patch(plt.Circle(result.obj_traj[k, j], result.obj_radii[j], color="#ffafcc", alpha=al))
    ax.plot(0, 0, "o", markersize=10, markerfacecolor="#DDA15E", markeredgecolor="k", zorder=20)
    ax.set_title("(b) T-Space")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_xlim(-4.2, 4.2)
    ax.set_ylim(-4.2, 4.2)
    ax.set_aspect("equal")
    ax.legend(loc="lower left", fontsize=8)

    # (c) TVCLF values
    ax = axes[2]
    ts = np.arange(result.steps) * result.dt
    ax.plot(ts, result.clf_values, color="#c1121f", lw=2.5)
    ax.axhline(0.0, color="k", ls="--", lw=1.5)
    ax.set_title("(c) CDF-TVCLF $V(x, t)$")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("$V(x, t)$")
    ax.grid(True, alpha=0.4)

    # (d) Control variables
    ax = axes[3]
    ax.plot(ts, result.u_traj[0], color="#c1121f", lw=2.2, label=r"$\dot{q}_1$")
    ax.plot(ts, result.u_traj[1], color="#0077b6", lw=2.2, label=r"$\dot{q}_2$")
    ax.axhline(2.0, color="k", ls="--", lw=1.4, label="Control limits")
    ax.axhline(-2.0, color="k", ls="--", lw=1.4)
    ax.set_title("(d) Control Inputs")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel(r"$\dot{q}$ (rad/s)")
    ax.grid(True, alpha=0.4)
    ax.legend(loc="upper right", fontsize=8)

    plt.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def render_2d_gif(
    field: PlanarDistanceField,
    result: SimulationResult2D,
    output_path: Union[str, Path],
    fps: int = 10,
    stride: int = 1,
) -> Path:
    """Export an animated side-by-side (C-space & Task-space) GIF for any 2D SimulationResult2D."""
    _apply_paper_style()
    frames = list(range(0, max(1, result.steps), max(1, stride)))
    pts_all = _fk_2d_np(result.q_traj.T)

    fig, (ax_c, ax_t) = plt.subplots(1, 2, figsize=(10.5, 5.0))

    def _update(frame_idx: int) -> None:
        ax_c.clear()
        ax_t.clear()
        t_cur = frame_idx * result.dt

        obs_circles = [
            Circle(result.obs_traj[frame_idx, i], result.obs_radii[i], device=field.device)
            for i in range(result.obs_traj.shape[1])
        ]
        obj_circles = [
            Circle(result.obj_traj[frame_idx, i], result.obj_radii[i], device=field.device)
            for i in range(result.obj_traj.shape[1])
        ]
        if obs_circles:
            _plot_cspace_background(ax_c, field, obs_circles, field_type=result.field_type)
        if obj_circles:
            sdf_obj, _ = field.sdf_and_grad_q(field.q_sets, obj_circles, as_numpy=True)
            ax_c.contour(field.q0, field.q1, sdf_obj.reshape(field.nb_grid, field.nb_grid), levels=[0.0], linewidths=2.2, colors="#ffafcc")

        ax_c.plot(result.q_traj[0, : frame_idx + 1], result.q_traj[1, : frame_idx + 1], "--", color="#f9844a", lw=2.0)
        ax_c.plot(result.q_traj[0, frame_idx], result.q_traj[1, frame_idx], "ro", ms=7)
        if not result.method.endswith("tvclf_qp"):
            ax_c.plot(result.q_goal[0], result.q_goal[1], "g*", ms=11)
        ax_c.set_xlim(-math.pi, math.pi)
        ax_c.set_ylim(-math.pi, math.pi)
        ax_c.set_aspect("equal")
        ax_c.set_xlabel("$q_1$ (rad)")
        ax_c.set_ylabel("$q_2$ (rad)")
        ax_c.set_title(f"C-Space ({result.method}) t={t_cur:.1f}s")

        # Task space
        ax_t.plot(pts_all[: frame_idx + 1, 2, 0], pts_all[: frame_idx + 1, 2, 1], "--", color="#c1121f", lw=1.6)
        ax_t.plot(pts_all[frame_idx, :, 0], pts_all[frame_idx, :, 1], "-o", color="#023047", lw=3.0, ms=6)
        ax_t.plot(0, 0, "o", ms=10, markerfacecolor="#DDA15E", markeredgecolor="k")
        for c in obs_circles:
            ax_t.add_patch(c.create_patch(color="k"))
        for c in obj_circles:
            ax_t.add_patch(c.create_patch(color="#ff5d8f", hatch=""))
        ax_t.set_xlim(-4.2, 4.2)
        ax_t.set_ylim(-4.2, 4.2)
        ax_t.set_aspect("equal")
        ax_t.set_xlabel("x (m)")
        ax_t.set_ylabel("y (m)")
        ax_t.set_title(f"Task Space  t={t_cur:.1f}s")

    anim = FuncAnimation(fig, _update, frames=frames, interval=1000 // max(1, fps))
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    anim.save(out, writer=PillowWriter(fps=fps))
    plt.close(fig)
    return out
