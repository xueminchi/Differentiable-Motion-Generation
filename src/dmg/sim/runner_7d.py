"""Closed-loop 7-DoF Franka Emika Panda simulation runner."""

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
from dmg.distance_fields.field_7d import FrankaDistanceField
from dmg.paths import config_path

VALID_7D_METHODS = (
    "cdf_tvcbf_qp",
    "sdf_tvcbf_qp",
    "sdf_cbf_qp",
    "cdf_sh_qp",
    "sdf_sh_qp",
    "cdf_tvcbf_tvclf_qp",
    "sdf_tvcbf_tvclf_qp",
)


@dataclass
class SimulationResult7D:
    """Full trajectory and metrics returned by a 7-DoF Franka Panda episode."""

    method: str
    field_type: str
    task_mode: str
    q_traj: np.ndarray  # (7, steps + 1)
    u_traj: np.ndarray  # (7, steps)
    cbf_values: np.ndarray  # (n_obs, steps)
    sdf_values: np.ndarray  # (n_obs, steps)
    clf_values: np.ndarray  # (steps,)
    slack_values: np.ndarray  # (steps,)
    obs_traj: np.ndarray  # (steps, n_obs, 3)
    obj_traj: np.ndarray  # (steps, n_obj, 3)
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


def load_7d_config(cfg_or_path: Union[str, Path, Dict[str, Any]]) -> Dict[str, Any]:
    if isinstance(cfg_or_path, dict):
        return copy.deepcopy(cfg_or_path)
    resolved = config_path(str(cfg_or_path))
    with open(resolved, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _build_obstacles_3d(section: Optional[Dict[str, Any]], key_prefix: str) -> List[DynamicObstacle]:
    if not section:
        return []
    states = section.get(f"{key_prefix}_states", [])
    radii = section.get(f"{key_prefix}_radii", [0.05] * len(states))
    vels = section.get(f"{key_prefix}_vel", [[0.0, 0.0, 0.0]] * len(states))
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


def run_7d_episode(
    cfg_or_path: Union[str, Path, Dict[str, Any]],
    field: FrankaDistanceField,
    method: str = "cdf_tvcbf_qp",
    task_mode: Optional[str] = None,
    obstacle_overrides: Optional[Sequence[Dict[str, Any]]] = None,
    use_joint_limits: Optional[bool] = None,
) -> SimulationResult7D:
    """Run one 7-DoF Franka Panda episode.

    Args:
        cfg_or_path: YAML config path or parsed dict.
        field: Initialized `FrankaDistanceField`.
        method: One of `VALID_7D_METHODS`.
        task_mode: `'point_to_point'`, `'hold_still'`, or `'whole_body'`.
            Defaults to config `controller.task_mode`, or `'whole_body'` if `method` ends with `tvclf_qp`.
        obstacle_overrides: Optional list of obstacle dicts `{"state": [x,y,z], "vel": [vx,vy,vz]}`.
        use_joint_limits: Override whether physical joint-limit CBFs are enabled.
    """
    if method not in VALID_7D_METHODS:
        raise ValueError(f"Unknown 7D method {method!r}. Expected one of {VALID_7D_METHODS}.")

    cfg = load_7d_config(cfg_or_path)
    ctrl_cfg = cfg["controller"]
    rob_cfg = cfg["robot"]

    field_type = "cdf" if method.startswith("cdf_") else "sdf"
    is_whole_body = method.endswith("tvclf_qp")
    is_sh = method.endswith("_sh_qp")
    is_static_cbf = method == "sdf_cbf_qp"

    if task_mode is None:
        task_mode = "whole_body" if is_whole_body else str(ctrl_cfg.get("task_mode", "point_to_point"))
    if task_mode not in ("point_to_point", "hold_still", "whole_body"):
        raise ValueError(f"Unsupported task_mode: {task_mode!r}")

    dt = float(ctrl_cfg["step_time"])
    t_max = float(ctrl_cfg["Tmax"])
    max_steps = int(math.ceil(t_max / dt))

    q_init = np.asarray(rob_cfg["initial_state"], dtype=float).reshape(7)
    q_cur = q_init.copy()
    q_goal = np.asarray(rob_cfg["target_state"], dtype=float).reshape(7)
    dest_margin = float(rob_cfg["destination_margin"])
    cbf_margin = float(rob_cfg["margin"])

    obstacles = _build_obstacles_3d(cfg.get("obs_list"), "obs")
    if obstacle_overrides is not None:
        obstacles = [
            DynamicObstacle(
                index=i,
                center=ov["state"],
                radius=ov.get("radius", 0.05),
                vel=ov["vel"],
                mode=ov.get("mode", "dynamic"),
                goal=ov.get("goal", None),
                cycling=ov.get("cycling", False),
            )
            for i, ov in enumerate(obstacle_overrides)
        ]
    objects = _build_obstacles_3d(cfg.get("obj_list"), "obj")
    if task_mode == "whole_body" and len(objects) == 0:
        raise ValueError("Whole-body 7D reaching requires at least one target in `obj_list`.")

    enforce_limits = bool(ctrl_cfg.get("use_joint_limits", True)) if use_joint_limits is None else bool(use_joint_limits)
    limit_power = int(ctrl_cfg.get("limit_cbf_power", 1))
    tv_scale = 0.0 if is_static_cbf else float(ctrl_cfg.get("scale", 0.3))
    sdf_fallback_cbf = ctrl_cfg.get("sdf_fallback_threshold", 2.0 if not is_whole_body else 1.5)
    sh_safety_buffer = float(ctrl_cfg.get("sh_safety_buffer", 0.9))
    collision_tol = float(ctrl_cfg.get("collision_tolerance", -0.05 if method == "cdf_tvcbf_qp" else 0.0))

    qp = SafetyCriticalQPController(
        dof=7,
        u_min=rob_cfg["u_min"],
        u_max=rob_cfg["u_max"],
        weight_input=ctrl_cfg["weight_input"],
        smooth_input=ctrl_cfg["smooth_input"],
        weight_slack=ctrl_cfg.get("weight_slack", 10.0),
        clf_lambda=ctrl_cfg.get("clf_lambda", 1.0),
        cbf_gamma=ctrl_cfg.get("cbf_gamma", 1.0),
        dt=dt,
        smooth_scale=float(ctrl_cfg.get("smooth_scale", 0.01)),
    )

    n_obs = len(obstacles)
    n_obj = len(objects)
    q_traj = np.zeros((7, max_steps + 1), dtype=float)
    u_traj = np.zeros((7, max_steps), dtype=float)
    cbf_values = np.zeros((max(n_obs, 1), max_steps), dtype=float)
    sdf_values = np.zeros((max(n_obs, 1), max_steps), dtype=float)
    clf_values = np.zeros(max_steps, dtype=float)
    slack_values = np.zeros(max_steps, dtype=float)
    obs_traj = np.zeros((max_steps, max(n_obs, 1), 3), dtype=float)
    obj_traj = np.zeros((max_steps, max(n_obj, 1), 3), dtype=float)
    solve_times: List[float] = []

    feasible = True
    u_last = np.zeros(7, dtype=float)
    step = 0
    displaced = False
    dist_to_goal = float("inf") if task_mode == "whole_body" else float(np.linalg.norm(q_cur - q_goal))

    def _should_continue() -> bool:
        if step >= max_steps:
            return False
        if task_mode == "hold_still":
            back_at_origin = float(np.linalg.norm(q_cur - q_init)) < dest_margin
            return (not back_at_origin) or (not displaced)
        if task_mode == "whole_body":
            return True
        return dist_to_goal >= dest_margin

    while _should_continue():
        limit_dists, limit_grads = (
            compute_joint_limit_cbfs(q_cur, field.theta_min, field.theta_max, power=limit_power)
            if enforce_limits
            else (None, None)
        )

        obs_h: List[float] = []
        obs_gq: List[np.ndarray] = []
        obs_dh_dt: List[float] = []
        obs_sdf: List[float] = []

        for obs_i in obstacles:
            ev = field.evaluate_obstacle(
                q=q_cur,
                pos=obs_i.state,
                vel=obs_i.vel,
                field_type=field_type,
                sdf_fallback_threshold=None if is_sh else sdf_fallback_cbf,
            )
            obs_h.append(ev["dist"] - cbf_margin)
            obs_gq.append(ev["grad_q"])
            obs_dh_dt.append(ev["dh_dt"])
            obs_sdf.append(ev["dist_sdf"])

        if task_mode == "whole_body":
            target_obj = objects[0]
            q_t = torch.tensor(q_cur, dtype=torch.float32, device=field.device).reshape(1, 7)
            x_t = torch.tensor(target_obj.state, dtype=torch.float32, device=field.device).reshape(1, 3)
            d_c, gq_c, gx_c = field.cdf_and_grads(x_t, q_t)
            dist_clf = float(d_c.item())
            dist_to_goal = dist_clf - dest_margin
            if dist_to_goal < 0.65 or dist_to_goal > 3.0:
                d_s, gq_s, gx_s = field.sdf_and_grads(x_t, q_t)
                dist_clf = float(d_s.item()) - dest_margin
                dist_to_goal = dist_clf - dest_margin
                gq_obj = gq_s.detach().cpu().numpy().reshape(1, 7)
                gx_obj = gx_s.detach().cpu().numpy().reshape(1, 3)
            else:
                gq_obj = gq_c.detach().cpu().numpy().reshape(1, 7)
                gx_obj = gx_c.detach().cpu().numpy().reshape(1, 3)

            dv_dt_obj = float(np.dot(gx_obj.ravel(), target_obj.vel.ravel()))
            res = qp.solve_tvcbf_tvclf_qp(
                clf_dist=dist_clf,
                clf_grad_q=gq_obj,
                clf_dv_dt=dv_dt_obj,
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
                limit_dists=limit_dists,
                limit_grads_q=limit_grads,
                safety_buffer=sh_safety_buffer,
                limit_safety_buffer=0.9,
                sh_goal_weight=1.0,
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

        # Record step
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

        # Update robot and obstacles
        u_last = res.u.copy()
        q_cur = qp.integrate(q_cur, res.u, dt)
        for obs_i in obstacles:
            obs_i.step(dt)
        for obj_i in objects:
            obj_i.step(dt)

        if task_mode == "hold_still":
            if not displaced and float(np.linalg.norm(q_cur - q_init)) > dest_margin:
                displaced = True
            dist_to_goal = float(np.linalg.norm(q_cur - q_init))
        elif task_mode == "point_to_point":
            dist_to_goal = float(np.linalg.norm(q_cur - q_goal))

        step += 1

    q_traj[:, step] = q_cur
    q_hist = q_traj[:, : step + 1]
    u_hist = u_traj[:, :step]
    cbf_hist = cbf_values[:n_obs, :step] if n_obs > 0 else np.zeros((0, step))
    sdf_hist = sdf_values[:n_obs, :step] if n_obs > 0 else np.zeros((0, step))
    obs_hist = obs_traj[:step, :n_obs, :] if n_obs > 0 else np.zeros((step, 0, 3))
    obj_hist = obj_traj[:step, :n_obj, :] if n_obj > 0 else np.zeros((step, 0, 3))

    if n_obs > 0 and step > 0:
        collision_free = float(sdf_hist.min()) >= collision_tol
    else:
        collision_free = True

    if task_mode == "hold_still":
        reached_goal = bool(displaced and float(np.linalg.norm(q_cur - q_init)) <= dest_margin and step < max_steps)
    elif task_mode == "whole_body":
        reached_goal = bool(feasible and collision_free)
    else:
        reached_goal = bool(float(np.linalg.norm(q_cur - q_goal)) <= dest_margin and step < max_steps)

    success = bool(feasible and collision_free and reached_goal)

    if step > 1:
        diffs = q_hist[:, 1:step] - q_hist[:, : step - 1]
        path_length = float(np.sum(np.linalg.norm(diffs, axis=0)))
    else:
        path_length = 0.0

    return SimulationResult7D(
        method=method,
        field_type=field_type,
        task_mode=task_mode,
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
