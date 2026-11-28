"""Closed-loop 2D planar manipulator simulation runner."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import torch
import yaml

from dmg.control.obstacles import DynamicObstacle
from dmg.control.qp_controller import SafetyCriticalQPController, compute_joint_limit_cbfs
from dmg.distance_fields.field_2d import PlanarDistanceField
from dmg.paths import config_path

VALID_2D_METHODS = (
    "cdf_tvcbf_qp",
    "sdf_tvcbf_qp",
    "sdf_cbf_qp",
    "cdf_sh_qp",
    "sdf_sh_qp",
    "cdf_tvcbf_tvclf_qp",
    "sdf_tvcbf_tvclf_qp",
)


@dataclass
class SimulationResult2D:
    """Full trajectory and metrics returned by a 2D closed-loop episode."""

    method: str
    field_type: str
    q_traj: np.ndarray  # (2, steps + 1)
    u_traj: np.ndarray  # (2, steps)
    cbf_values: np.ndarray  # (n_obs, steps)
    sdf_values: np.ndarray  # (n_obs, steps)
    clf_values: np.ndarray  # (steps,)
    slack_values: np.ndarray  # (steps,)
    obs_traj: np.ndarray  # (steps, n_obs, 2)
    obj_traj: np.ndarray  # (steps, n_obj, 2)
    obs_radii: List[float]
    obj_radii: List[float]
    solve_times: np.ndarray  # (steps,)
    steps: int
    dt: float
    reached_goal: bool
    collision_free: bool
    feasible: bool
    success: bool
    path_length: float
    time_to_reach: float
    q_goal: np.ndarray


def load_2d_config(cfg_or_path: Union[str, Path, Dict[str, Any]]) -> Dict[str, Any]:
    if isinstance(cfg_or_path, dict):
        return copy.deepcopy(cfg_or_path)
    resolved = config_path(str(cfg_or_path))
    with open(resolved, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _build_obstacles_2d(section: Optional[Dict[str, Any]], key_prefix: str) -> List[DynamicObstacle]:
    if not section:
        return []
    states = section.get(f"{key_prefix}_states", [])
    radii = section.get(f"{key_prefix}_radii", [0.3] * len(states))
    vels = section.get(f"{key_prefix}_vel", [[0.0, 0.0]] * len(states))
    modes = section.get("modes", ["dynamic"] * len(states))
    goals = section.get("goal", [None] * len(states))
    cyclings = section.get("cycling", [False] * len(states))

    out = []
    for i in range(len(states)):
        out.append(
            DynamicObstacle(
                index=i,
                center=states[i],
                radius=radii[i],
                vel=vels[i],
                mode=modes[i],
                goal=goals[i] if i < len(goals) else None,
                cycling=cyclings[i] if i < len(cyclings) else False,
            )
        )
    return out


def run_2d_episode(
    cfg_or_path: Union[str, Path, Dict[str, Any]],
    field: PlanarDistanceField,
    method: str = "cdf_tvcbf_qp",
    obstacle_overrides: Optional[Sequence[Dict[str, Any]]] = None,
    use_joint_limits: Optional[bool] = None,
) -> SimulationResult2D:
    """Run one 2D planar arm simulation episode under the requested controller method.

    Args:
        cfg_or_path: YAML config path or parsed dict.
        field: Initialized `PlanarDistanceField`.
        method: One of `VALID_2D_METHODS`.
        obstacle_overrides: Optional list of dicts `{"state": [x, y], "vel": [vx, vy], "radius": r}`
            replacing `obs_list` from the YAML config (used by benchmarks).
        use_joint_limits: Whether to enforce joint-limit CBF constraints (`[-pi, pi]`).
    """
    if method not in VALID_2D_METHODS:
        raise ValueError(f"Unknown 2D method {method!r}. Expected one of {VALID_2D_METHODS}.")

    cfg = load_2d_config(cfg_or_path)
    ctrl_cfg = cfg["controller"]
    rob_cfg = cfg["robot"]

    field_type = "cdf" if method.startswith("cdf_") else "sdf"
    is_whole_body = method.endswith("tvclf_qp")
    is_sh = method.endswith("_sh_qp")
    is_static_cbf = method == "sdf_cbf_qp"

    dt = float(ctrl_cfg["step_time"])
    t_max = float(ctrl_cfg["Tmax"])
    max_steps = int(math.ceil(t_max / dt))

    q_cur = np.asarray(rob_cfg["initial_state"], dtype=float).reshape(2)
    q_goal = np.asarray(rob_cfg["target_state"], dtype=float).reshape(2)
    q_min = np.asarray(rob_cfg.get("q_min", [-math.pi, -math.pi]), dtype=float).reshape(2)
    q_max = np.asarray(rob_cfg.get("q_max", [math.pi, math.pi]), dtype=float).reshape(2)
    dest_margin = float(rob_cfg["destination_margin"])
    cbf_margin = float(rob_cfg["margin"])

    obstacles = _build_obstacles_2d(cfg.get("obs_list"), "obs")
    if obstacle_overrides is not None:
        obstacles = [
            DynamicObstacle(
                index=i,
                center=ov["state"],
                radius=ov.get("radius", 0.3),
                vel=ov["vel"],
                mode=ov.get("mode", "dynamic"),
            )
            for i, ov in enumerate(obstacle_overrides)
        ]
    objects = _build_obstacles_2d(cfg.get("obj_list"), "obj")
    if is_whole_body and len(objects) == 0:
        raise ValueError("Whole-body reaching (`*_tvcbf_tvclf_qp`) requires at least one object in `obj_list`.")

    smooth_scale = float(ctrl_cfg.get("smooth_scale", 1.0 if is_whole_body else 0.0))
    qp = SafetyCriticalQPController(
        dof=2,
        u_min=rob_cfg["u_min"],
        u_max=rob_cfg["u_max"],
        weight_input=ctrl_cfg["weight_input"],
        smooth_input=ctrl_cfg["smooth_input"],
        weight_slack=ctrl_cfg.get("weight_slack", 10.0),
        clf_lambda=ctrl_cfg.get("clf_lambda", 1.0),
        cbf_gamma=ctrl_cfg.get("cbf_gamma", 1.0),
        dt=dt,
        smooth_scale=smooth_scale,
    )

    n_obs = len(obstacles)
    n_obj = len(objects)
    q_traj = np.zeros((2, max_steps + 1), dtype=float)
    u_traj = np.zeros((2, max_steps), dtype=float)
    cbf_values = np.zeros((max(n_obs, 1), max_steps), dtype=float)
    sdf_values = np.zeros((max(n_obs, 1), max_steps), dtype=float)
    clf_values = np.zeros(max_steps, dtype=float)
    slack_values = np.zeros(max_steps, dtype=float)
    obs_traj = np.zeros((max_steps, max(n_obs, 1), 2), dtype=float)
    obj_traj = np.zeros((max_steps, max(n_obj, 1), 2), dtype=float)
    solve_times: List[float] = []

    enforce_limits = bool(ctrl_cfg.get("use_joint_limits", True)) if use_joint_limits is None else bool(use_joint_limits)
    sdf_fallback_cbf = float(ctrl_cfg.get("sdf_fallback_threshold", -0.15 if is_whole_body else 0.1))
    sdf_fallback_clf = float(ctrl_cfg.get("clf_sdf_fallback_threshold", -0.2))
    sh_safety_buffer = float(ctrl_cfg.get("sh_safety_buffer", 0.6))
    tv_scale = 0.0 if is_static_cbf else float(ctrl_cfg.get("scale", 1.0))

    feasible = True
    u_last: Optional[np.ndarray] = None
    step = 0
    dist_to_goal = float("inf") if is_whole_body else float(np.linalg.norm(q_cur - q_goal))

    while dist_to_goal >= dest_margin and step < max_steps:
        limit_dists, limit_grads = (
            compute_joint_limit_cbfs(q_cur, q_min, q_max, power=1) if enforce_limits else (None, None)
        )

        # Evaluate obstacle distance fields
        obs_h: List[float] = []
        obs_gq: List[np.ndarray] = []
        obs_dh_dt: List[float] = []
        obs_sdf: List[float] = []

        for obs_i in obstacles:
            ev = field.evaluate_obstacle(
                q=q_cur,
                center=obs_i.state,
                vel=obs_i.vel,
                radius=obs_i.radius,
                field_type=field_type,
                dt=dt,
                is_static=obs_i.is_static or is_static_cbf or is_sh,
                sdf_fallback_threshold=sdf_fallback_cbf if not is_sh else -1e9,
            )
            obs_h.append(ev["dist"] - cbf_margin)
            obs_gq.append(ev["grad_q"])
            obs_dh_dt.append(ev["dh_dt"])
            obs_sdf.append(ev["dist_sdf"])

        if is_whole_body:
            target_obj = objects[0]
            ev_obj = field.evaluate_obstacle(
                q=q_cur,
                center=target_obj.state,
                vel=target_obj.vel,
                radius=target_obj.radius,
                field_type=field_type,
                dt=dt,
                is_static=target_obj.is_static,
                sdf_fallback_threshold=sdf_fallback_clf,
            )
            # Track C-space and task-space contact distance to target for stopping condition
            q_t = torch.tensor(q_cur, dtype=torch.float32, device=field.device).reshape(1, 2)
            circle_obj = field._make_circle(target_obj.state, target_obj.radius)
            d_cdf_obj, _ = field.cdf_and_grad_q(q_t, [circle_obj], as_numpy=True)
            clf_dist = float(d_cdf_obj[0]) - dest_margin
            dist_to_goal = min(clf_dist, float(ev_obj["dist_sdf"]))
            if dist_to_goal < dest_margin:
                break

            res = qp.solve_tvcbf_tvclf_qp(
                clf_dist=clf_dist,
                clf_grad_q=ev_obj["grad_q"],
                clf_dv_dt=ev_obj["dh_dt"],
                cbf_dists=obs_h,
                cbf_grads_q=obs_gq,
                cbf_dh_dt=obs_dh_dt,
                limit_dists=limit_dists,
                limit_grads_q=limit_grads,
                u_last=u_last,
                add_slack=True,
                time_varying_scale=tv_scale,
            )
        elif is_sh:
            res = qp.solve_sh_qp(
                q_cur=q_cur,
                q_goal=q_goal,
                dists=obs_h,
                grads_q=obs_gq,
                safety_buffer=sh_safety_buffer,
                sh_goal_weight=10.0,
                sh_input_weight=0.01,
            )
        else:
            res = qp.solve_tvcbf_qp(
                q_cur=q_cur,
                q_goal=q_goal,
                cbf_dists=obs_h,
                cbf_grads_q=obs_gq,
                cbf_dh_dt=obs_dh_dt,
                limit_dists=limit_dists,
                limit_grads_q=limit_grads,
                u_last=u_last,
                time_varying_scale=tv_scale,
            )

        solve_times.append(res.solve_time)
        if not res.feasible or res.u is None:
            feasible = False
            break

        # Log state & diagnostics before integration
        q_traj[:, step] = q_cur
        u_traj[:, step] = res.u
        clf_values[step] = res.clf_value
        slack_values[step] = 0.0 if res.slack is None else res.slack
        for i in range(n_obs):
            cbf_values[i, step] = obs_h[i]
            sdf_values[i, step] = obs_sdf[i]
            obs_traj[step, i, :] = obstacles[i].state
        for i in range(n_obj):
            obj_traj[step, i, :] = objects[i].state

        # Integrate robot and move dynamic obstacles/objects
        u_last = res.u.copy()
        q_cur = qp.integrate(q_cur, res.u, dt)
        for obs_i in obstacles:
            obs_i.step(dt)
        for obj_i in objects:
            obj_i.step(dt)

        if not is_whole_body:
            dist_to_goal = float(np.linalg.norm(q_cur - q_goal))
        step += 1

    q_traj[:, step] = q_cur
    q_hist = q_traj[:, : step + 1]
    u_hist = u_traj[:, :step]
    cbf_hist = cbf_values[:n_obs, :step] if n_obs > 0 else np.zeros((0, step))
    sdf_hist = sdf_values[:n_obs, :step] if n_obs > 0 else np.zeros((0, step))
    obs_hist = obs_traj[:step, :n_obs, :] if n_obs > 0 else np.zeros((step, 0, 2))
    obj_hist = obj_traj[:step, :n_obj, :] if n_obj > 0 else np.zeros((step, 0, 2))

    # Geometric collision check (true task-space signed distance >= 0)
    if n_obs > 0 and step > 0:
        min_sdf = float(sdf_hist.min())
        collision_free = min_sdf >= 0.0
    else:
        collision_free = True

    reached_goal = bool(dist_to_goal <= dest_margin and step < max_steps)
    success = bool(feasible and collision_free and reached_goal)

    if step > 1:
        diffs = q_hist[:, 1:step] - q_hist[:, : step - 1]
        path_length = float(np.sum(np.linalg.norm(diffs, axis=0)))
    else:
        path_length = 0.0

    return SimulationResult2D(
        method=method,
        field_type=field_type,
        q_traj=q_hist,
        u_traj=u_hist,
        cbf_values=cbf_hist,
        sdf_values=sdf_hist,
        clf_values=clf_values[:step],
        slack_values=slack_values[:step],
        obs_traj=obs_hist,
        obj_traj=obj_hist,
        obs_radii=[o.radius for o in obstacles],
        obj_radii=[o.radius for o in objects],
        solve_times=np.asarray(solve_times, dtype=float),
        steps=step,
        dt=dt,
        reached_goal=reached_goal,
        collision_free=collision_free,
        feasible=feasible,
        success=success,
        path_length=path_length,
        time_to_reach=step * dt if success else t_max,
        q_goal=q_goal,
    )
