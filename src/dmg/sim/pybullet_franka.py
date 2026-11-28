"""Clean PyBullet visualization for 7-DoF Franka Panda (supports GUI & headless offscreen rendering)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

import matplotlib

if not os.environ.get("DISPLAY") and matplotlib.get_backend().lower() != "agg":
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from dmg.sim.runner_7d import SimulationResult7D


def _set_panda_joints(pb, robot_id: int, q: Sequence[float]) -> None:
    """Set the 7 actuated arm joints of the Franka Panda URDF in PyBullet."""
    arm_joints = []
    for j_idx in range(pb.getNumJoints(robot_id)):
        info = pb.getJointInfo(robot_id, j_idx)
        if info[2] == pb.JOINT_REVOLUTE:
            arm_joints.append(j_idx)
        if len(arm_joints) == 7:
            break
    for j_idx, angle in zip(arm_joints, q):
        pb.resetJointState(robot_id, j_idx, float(angle))


def render_7d_pybullet(
    result: SimulationResult7D,
    mode: str = "DIRECT",
    output_gif: Optional[Union[str, Path]] = None,
    output_snapshot: Optional[Union[str, Path]] = None,
    urdf_path: Optional[Union[str, Path]] = None,
    width: int = 640,
    height: int = 480,
    fps: int = 10,
    camera_distance: float = 1.50,
    camera_yaw: float = 48.0,
    camera_pitch: float = -30.0,
    camera_target: Tuple[float, float, float] = (0.25, 0.05, 0.38),
    obs_vis_radius: float = 0.05,
) -> List[Path]:
    """Replay a 7-DoF Franka Panda SimulationResult7D in PyBullet.

    Supports both interactive `mode="GUI"` and headless server rendering `mode="DIRECT"`
    (exporting an animated GIF and/or multi-frame keyframe snapshot PNG).
    """
    import pybullet as pb
    import pybullet_data

    conn_mode = pb.GUI if mode.upper() == "GUI" else pb.DIRECT
    client_id = pb.connect(conn_mode)
    saved: List[Path] = []
    try:
        pb.resetSimulation(physicsClientId=client_id)
        pb.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=client_id)
        pb.loadURDF("plane.urdf", physicsClientId=client_id)

        robot_urdf = str(urdf_path) if urdf_path is not None else "franka_panda/panda.urdf"
        robot_id = pb.loadURDF(robot_urdf, basePosition=[0, 0, 0], useFixedBase=True, physicsClientId=client_id)

        n_obs = result.obs_traj.shape[1] if result.obs_traj.ndim == 3 else 0
        n_obj = result.obj_traj.shape[1] if result.obj_traj.ndim == 3 else 0

        obs_ids = []
        for i in range(n_obs):
            vis = pb.createVisualShape(
                pb.GEOM_SPHERE, radius=obs_vis_radius, rgbaColor=[0.90, 0.15, 0.15, 0.95], physicsClientId=client_id
            )
            pos0 = result.obs_traj[0, i].tolist() if result.steps > 0 else [10, 10, 10]
            obs_ids.append(
                pb.createMultiBody(baseMass=0, baseVisualShapeIndex=vis, basePosition=pos0, physicsClientId=client_id)
            )

        obj_ids = []
        for i in range(n_obj):
            vis = pb.createVisualShape(
                pb.GEOM_SPHERE, radius=obs_vis_radius, rgbaColor=[0.10, 0.80, 0.30, 0.95], physicsClientId=client_id
            )
            pos0 = result.obj_traj[0, i].tolist() if result.steps > 0 else [10, 10, 10]
            obj_ids.append(
                pb.createMultiBody(baseMass=0, baseVisualShapeIndex=vis, basePosition=pos0, physicsClientId=client_id)
            )

        view_mat = pb.computeViewMatrixFromYawPitchRoll(
            cameraTargetPosition=list(camera_target),
            distance=camera_distance,
            yaw=camera_yaw,
            pitch=camera_pitch,
            roll=0.0,
            upAxisIndex=2,
        )
        proj_mat = pb.computeProjectionMatrixFOV(fov=52.0, aspect=width / float(height), nearVal=0.05, farVal=10.0)

        frames_rgb: List[np.ndarray] = []
        for step in range(max(1, result.steps)):
            _set_panda_joints(pb, robot_id, result.q_traj[:, step])
            for i, bid in enumerate(obs_ids):
                pb.resetBasePositionAndOrientation(
                    bid, result.obs_traj[step, i].tolist(), [0, 0, 0, 1], physicsClientId=client_id
                )
            for i, bid in enumerate(obj_ids):
                pb.resetBasePositionAndOrientation(
                    bid, result.obj_traj[step, i].tolist(), [0, 0, 0, 1], physicsClientId=client_id
                )
            if output_gif is not None or output_snapshot is not None:
                _, _, rgba, _, _ = pb.getCameraImage(
                    width=width,
                    height=height,
                    viewMatrix=view_mat,
                    projectionMatrix=proj_mat,
                    renderer=pb.ER_TINY_RENDERER,
                    physicsClientId=client_id,
                )
                rgb = np.asarray(rgba, dtype=np.uint8).reshape(height, width, 4)[:, :, :3]
                frames_rgb.append(rgb)

        if output_gif is not None and frames_rgb:
            gif_path = Path(output_gif)
            gif_path.parent.mkdir(parents=True, exist_ok=True)
            pil_frames = [Image.fromarray(f) for f in frames_rgb]
            pil_frames[0].save(
                gif_path,
                save_all=True,
                append_images=pil_frames[1:],
                duration=int(1000 / max(1, fps)),
                loop=0,
            )
            saved.append(gif_path)

        if output_snapshot is not None and frames_rgb:
            snap_path = Path(output_snapshot)
            snap_path.parent.mkdir(parents=True, exist_ok=True)
            idxs = np.linspace(0, len(frames_rgb) - 1, min(4, len(frames_rgb)), dtype=int)
            fig, axes = plt.subplots(1, len(idxs), figsize=(4.2 * len(idxs), 3.3))
            if len(idxs) == 1:
                axes = [axes]
            for ax, f_idx in zip(axes, idxs):
                ax.imshow(frames_rgb[f_idx])
                ax.set_title(f"$t = {f_idx * result.dt:.1f}$ s", fontsize=11, pad=4)
                ax.axis("off")
            fig.suptitle(f"7-DoF Franka Panda — {result.method} ({result.task_mode})", fontsize=13, y=0.98)
            plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
            fig.savefig(snap_path, dpi=160, bbox_inches="tight")
            plt.close(fig)
            saved.append(snap_path)
    finally:
        pb.disconnect(physicsClientId=client_id)

    return saved


def plot_7d_diagnostics(
    result: SimulationResult7D,
    theta_min: np.ndarray,
    theta_max: np.ndarray,
    output_path: Union[str, Path],
) -> Path:
    """Plot 7-DoF Franka joint trajectories, control velocities, and minimum obstacle clearance."""
    ts = np.arange(result.steps) * result.dt
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

    ax = axes[0]
    for j in range(7):
        ax.plot(ts, result.q_traj[j, : result.steps], lw=1.6, label=f"$q_{j+1}$")
    ax.set_title("Joint Positions")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Angle (rad)")
    ax.grid(True, alpha=0.35)
    ax.legend(ncol=2, fontsize=7)

    ax = axes[1]
    for j in range(7):
        ax.plot(ts, result.u_traj[j, : result.steps], lw=1.6, label=f"$\\dot{{q}}_{j+1}$")
    ax.set_title("Joint Velocity Controls")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Velocity (rad/s)")
    ax.grid(True, alpha=0.35)

    ax = axes[2]
    if result.sdf_values.size > 0:
        for i in range(result.sdf_values.shape[0]):
            ax.plot(ts, result.sdf_values[i], lw=1.8, label=f"Obs {i+1} SDF")
    ax.axhline(0.0, color="k", ls="--", lw=1.4, label="Collision boundary")
    ax.set_title("Whole-Body Clearance (BP-SDF)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Signed distance (m)")
    ax.grid(True, alpha=0.35)
    ax.legend(fontsize=8)

    plt.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out
