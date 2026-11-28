"""Unified N-DoF safety-critical QP controllers using CasADi / qpOASES.

Implements all controllers evaluated in arXiv:2412.16456:
  - CDF-TVCBF-QP / SDF-TVCBF-QP (point-to-point dynamic obstacle avoidance)
  - SDF-CBF-QP (time-invariant CBF baseline)
  - CDF-TVCBF-TVCLF-QP / SDF-TVCBF-TVCLF-QP (dynamic whole-body reaching + avoidance)
  - CDF-SH-QP / SDF-SH-QP (separating hyperplane baseline)
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import casadi as ca
import numpy as np


@dataclass
class QPResult:
    """Container for a single-step QP solution."""

    u: Optional[np.ndarray]
    feasible: bool
    solve_time: float
    clf_value: float = 0.0
    slack: Optional[float] = None
    status: str = "ok"


def compute_joint_limit_cbfs(
    q: np.ndarray,
    q_min: np.ndarray,
    q_max: np.ndarray,
    power: int = 1,
) -> Tuple[List[float], List[np.ndarray]]:
    """Construct physical joint-limit CBF values and gradients for q_min <= q <= q_max.

    For each joint i:
        h_low_i(q)  = (q_i - q_min_i)^p
        h_high_i(q) = (q_max_i - q_i)^p
    """
    q_arr = np.asarray(q, dtype=float).reshape(-1)
    q_min_arr = np.asarray(q_min, dtype=float).reshape(-1)
    q_max_arr = np.asarray(q_max, dtype=float).reshape(-1)
    dof = q_arr.shape[0]

    dists: List[float] = []
    grads: List[np.ndarray] = []

    for i in range(dof):
        d_low = float(q_arr[i] - q_min_arr[i])
        g_low = np.zeros(dof, dtype=float)
        if power == 1:
            dists.append(d_low)
            g_low[i] = 1.0
        else:
            dists.append(d_low**power)
            g_low[i] = power * (d_low ** (power - 1))
        grads.append(g_low)

    for i in range(dof):
        d_high = float(q_max_arr[i] - q_arr[i])
        g_high = np.zeros(dof, dtype=float)
        if power == 1:
            dists.append(d_high)
            g_high[i] = -1.0
        else:
            dists.append(d_high**power)
            g_high[i] = -power * (d_high ** (power - 1))
        grads.append(g_high)

    return dists, grads


class SafetyCriticalQPController:
    """CasADi + qpOASES quadratic program controller for N-DoF single-integrator manipulators."""

    def __init__(
        self,
        dof: int,
        u_min: Sequence[float],
        u_max: Sequence[float],
        weight_input: Sequence[float],
        smooth_input: Sequence[float],
        weight_slack: float = 10.0,
        clf_lambda: float = 1.0,
        cbf_gamma: float = 1.0,
        dt: float = 0.1,
        goal_weight: Optional[Sequence[float]] = None,
        smooth_scale: float = 1.0,
        solver_name: str = "qpoases",
    ) -> None:
        self.dof = int(dof)
        self.u_min = np.asarray(u_min, dtype=float).reshape(self.dof)
        self.u_max = np.asarray(u_max, dtype=float).reshape(self.dof)
        self.H = np.diag(np.asarray(weight_input, dtype=float).reshape(self.dof))
        self.R = np.diag(np.asarray(smooth_input, dtype=float).reshape(self.dof)) * float(smooth_scale)
        if goal_weight is None:
            self.Q = np.eye(self.dof, dtype=float)
        else:
            self.Q = np.diag(np.asarray(goal_weight, dtype=float).reshape(self.dof))

        self.weight_slack = float(weight_slack)
        self.clf_lambda = float(clf_lambda)
        self.cbf_gamma = float(cbf_gamma)
        self.dt = float(dt)
        self.solver_name = str(solver_name)

        self._solver_opts = {
            "printLevel": "none",
            "error_on_fail": True,
            "expand": True,
            "print_time": 0,
        }

    def _new_opti(self) -> ca.Opti:
        opti = ca.Opti("conic")
        if self.solver_name == "qpoases":
            opti.solver("qpoases", self._solver_opts)
        elif self.solver_name == "osqp":
            opti.solver("osqp", {"print_time": 0, "osqp.verbose": False, "error_on_fail": True})
        else:
            opti.solver(self.solver_name, {"print_time": 0})
        return opti

    def integrate(self, q: np.ndarray, u: np.ndarray, dt: Optional[float] = None) -> np.ndarray:
        """Single-integrator kinematics update q_{k+1} = q_k + dt * u_k."""
        step = self.dt if dt is None else float(dt)
        return np.asarray(q, dtype=float) + step * np.asarray(u, dtype=float)

    # ------------------------------------------------------------------
    # Point-to-point TVCBF-QP (and time-invariant CBF-QP with scale=0.0)
    # ------------------------------------------------------------------

    def solve_tvcbf_qp(
        self,
        q_cur: np.ndarray,
        q_goal: np.ndarray,
        cbf_dists: Sequence[float],
        cbf_grads_q: Sequence[np.ndarray],
        cbf_dh_dt: Optional[Sequence[float]] = None,
        limit_dists: Optional[Sequence[float]] = None,
        limit_grads_q: Optional[Sequence[np.ndarray]] = None,
        u_ref: Optional[np.ndarray] = None,
        u_last: Optional[np.ndarray] = None,
        time_varying_scale: float = 1.0,
    ) -> QPResult:
        """Solve point-to-point safety-critical QP with TVCBF (or static CBF if scale=0)."""
        q_cur_arr = np.asarray(q_cur, dtype=float).reshape(self.dof)
        q_goal_arr = np.asarray(q_goal, dtype=float).reshape(self.dof)
        u_ref_arr = np.zeros(self.dof, dtype=float) if u_ref is None else np.asarray(u_ref, dtype=float).reshape(self.dof)

        opti = self._new_opti()
        u = opti.variable(self.dof)

        # Objective: input effort + one-step goal tracking + optional smoothness
        u_err = u - u_ref_arr
        q_next = q_cur_arr + u * self.dt
        q_err = q_next - q_goal_arr
        obj = ca.mtimes([u_err.T, self.H, u_err]) + ca.mtimes([q_err.T, self.Q, q_err])
        if u_last is not None and np.any(self.R != 0.0):
            u_diff = u - np.asarray(u_last, dtype=float).reshape(self.dof)
            obj = obj + ca.mtimes([u_diff.T, self.R, u_diff])
        opti.minimize(obj)

        # Joint-limit CBF constraints
        if limit_dists is not None and limit_grads_q is not None:
            for h_lim, g_lim in zip(limit_dists, limit_grads_q):
                g_row = np.asarray(g_lim, dtype=float).reshape(1, self.dof)
                if np.all(g_row == 0.0):
                    continue
                opti.subject_to(ca.mtimes(g_row, u) + self.cbf_gamma * float(h_lim) >= 0.0)

        # Obstacle TVCBF constraints: (dh/dq) * u + scale * (dh/dt) + alpha * h >= 0
        for idx, (h_i, g_i) in enumerate(zip(cbf_dists, cbf_grads_q)):
            g_row = np.asarray(g_i, dtype=float).reshape(1, self.dof)
            if np.all(g_row == 0.0):
                continue
            dh_dt_i = 0.0 if cbf_dh_dt is None else float(cbf_dh_dt[idx]) * float(time_varying_scale)
            opti.subject_to(ca.mtimes(g_row, u) + dh_dt_i + self.cbf_gamma * float(h_i) >= 0.0)

        # Control bounds
        opti.subject_to(opti.bounded(self.u_min, u, self.u_max))

        t0 = time.perf_counter()
        try:
            sol = opti.solve()
            elapsed = time.perf_counter() - t0
            u_opt = np.asarray(sol.value(u), dtype=float).reshape(self.dof)
            return QPResult(u=u_opt, feasible=True, solve_time=elapsed, clf_value=0.0, slack=0.0)
        except Exception as exc:
            return QPResult(
                u=None,
                feasible=False,
                solve_time=time.perf_counter() - t0,
                status=str(exc),
            )

    # ------------------------------------------------------------------
    # Whole-body dynamic reaching + obstacle avoidance: TVCBF-TVCLF-QP
    # ------------------------------------------------------------------

    def solve_tvcbf_tvclf_qp(
        self,
        clf_dist: float,
        clf_grad_q: np.ndarray,
        clf_dv_dt: float,
        cbf_dists: Sequence[float],
        cbf_grads_q: Sequence[np.ndarray],
        cbf_dh_dt: Sequence[float],
        limit_dists: Optional[Sequence[float]] = None,
        limit_grads_q: Optional[Sequence[np.ndarray]] = None,
        u_ref: Optional[np.ndarray] = None,
        u_last: Optional[np.ndarray] = None,
        add_slack: bool = True,
        time_varying_scale: float = 1.0,
    ) -> QPResult:
        """Solve unified TVCBF-TVCLF-QP for dynamic whole-body contact & collision avoidance."""
        u_ref_arr = np.zeros(self.dof, dtype=float) if u_ref is None else np.asarray(u_ref, dtype=float).reshape(self.dof)

        opti = self._new_opti()
        u = opti.variable(self.dof)
        slack = opti.variable() if add_slack else None

        u_err = u - u_ref_arr
        obj = ca.mtimes([u_err.T, self.H, u_err])
        if u_last is not None and np.any(self.R != 0.0):
            u_diff = u - np.asarray(u_last, dtype=float).reshape(self.dof)
            obj = obj + ca.mtimes([u_diff.T, self.R, u_diff])
        if add_slack and slack is not None:
            obj = obj + self.weight_slack * (slack**2)
        opti.minimize(obj)

        # TVCLF constraint: (dV/dq) * u + dV/dt + gamma * V <= slack
        g_clf = np.asarray(clf_grad_q, dtype=float).reshape(1, self.dof)
        lhs_clf = ca.mtimes(g_clf, u) + float(clf_dv_dt) + self.clf_lambda * float(clf_dist)
        if add_slack and slack is not None:
            opti.subject_to(lhs_clf <= slack)
        else:
            opti.subject_to(lhs_clf <= 0.0)

        # Joint-limit CBF constraints
        if limit_dists is not None and limit_grads_q is not None:
            for h_lim, g_lim in zip(limit_dists, limit_grads_q):
                g_row = np.asarray(g_lim, dtype=float).reshape(1, self.dof)
                if np.all(g_row == 0.0):
                    continue
                opti.subject_to(ca.mtimes(g_row, u) + self.cbf_gamma * float(h_lim) >= 0.0)

        # Obstacle TVCBF constraints
        for h_i, g_i, dh_dt_i in zip(cbf_dists, cbf_grads_q, cbf_dh_dt):
            g_row = np.asarray(g_i, dtype=float).reshape(1, self.dof)
            if np.all(g_row == 0.0):
                continue
            opti.subject_to(
                ca.mtimes(g_row, u) + float(dh_dt_i) * float(time_varying_scale) + self.cbf_gamma * float(h_i) >= 0.0
            )

        # Control bounds
        opti.subject_to(opti.bounded(self.u_min, u, self.u_max))

        t0 = time.perf_counter()
        try:
            sol = opti.solve()
            elapsed = time.perf_counter() - t0
            u_opt = np.asarray(sol.value(u), dtype=float).reshape(self.dof)
            slack_val = float(sol.value(slack)) if (add_slack and slack is not None) else None
            return QPResult(
                u=u_opt,
                feasible=True,
                solve_time=elapsed,
                clf_value=float(clf_dist),
                slack=slack_val,
            )
        except Exception as exc:
            return QPResult(
                u=None,
                feasible=False,
                solve_time=time.perf_counter() - t0,
                clf_value=float(clf_dist),
                status=str(exc),
            )

    # ------------------------------------------------------------------
    # Separating Hyperplane baseline: SDF-SH-QP / CDF-SH-QP
    # ------------------------------------------------------------------

    def solve_sh_qp(
        self,
        q_cur: np.ndarray,
        q_goal: np.ndarray,
        dists: Sequence[float],
        grads_q: Sequence[np.ndarray],
        limit_dists: Optional[Sequence[float]] = None,
        limit_grads_q: Optional[Sequence[np.ndarray]] = None,
        safety_buffer: float = 0.6,
        limit_safety_buffer: float = 0.9,
        sh_goal_weight: float = 10.0,
        sh_input_weight: float = 0.01,
        state_bound: float = 4.0,
    ) -> QPResult:
        """Solve one-step Separating Hyperplane QP baseline (SDF-SH-QP / CDF-SH-QP)."""
        q_cur_arr = np.asarray(q_cur, dtype=float).reshape(self.dof)
        q_goal_arr = np.asarray(q_goal, dtype=float).reshape(self.dof)

        opti = self._new_opti()
        u = opti.variable(self.dof)
        q_next = q_cur_arr + u * self.dt

        q_mat = np.eye(self.dof, dtype=float) * float(sh_goal_weight)
        r_mat = np.eye(self.dof, dtype=float) * float(sh_input_weight)
        q_err = q_next - q_goal_arr
        obj = ca.mtimes([q_err.T, q_mat, q_err]) + ca.mtimes([u.T, r_mat, u])
        opti.minimize(obj)

        # Obstacle separating hyperplane constraints: -(grad * u) * dt <= log(d + safety_buffer)
        for d_i, g_i in zip(dists, grads_q):
            val = float(d_i) + float(safety_buffer)
            if val <= 1e-6:
                return QPResult(u=None, feasible=False, solve_time=0.0, status="sh_log_domain_violation")
            g_row = np.asarray(g_i, dtype=float).reshape(1, self.dof)
            if np.all(g_row == 0.0):
                if np.log(val) < 0.0:
                    return QPResult(u=None, feasible=False, solve_time=0.0, status="sh_zero_grad_violation")
                continue
            opti.subject_to(-ca.mtimes(g_row, u) * self.dt - float(np.log(val)) <= 0.0)

        # Optional joint-limit separating hyperplane constraints
        if limit_dists is not None and limit_grads_q is not None:
            for d_lim, g_lim in zip(limit_dists, limit_grads_q):
                val = float(d_lim) + float(limit_safety_buffer)
                if val <= 1e-6:
                    return QPResult(u=None, feasible=False, solve_time=0.0, status="sh_limit_log_domain_violation")
                g_row = np.asarray(g_lim, dtype=float).reshape(1, self.dof)
                if np.all(g_row == 0.0):
                    continue
                opti.subject_to(-ca.mtimes(g_row, u) * self.dt - float(np.log(val)) <= 0.0)

        # State and control bounds
        opti.subject_to(opti.bounded(-state_bound, q_next, state_bound))
        opti.subject_to(opti.bounded(self.u_min, u, self.u_max))

        t0 = time.perf_counter()
        try:
            sol = opti.solve()
            elapsed = time.perf_counter() - t0
            u_opt = np.asarray(sol.value(u), dtype=float).reshape(self.dof)
            return QPResult(u=u_opt, feasible=True, solve_time=elapsed)
        except Exception as exc:
            return QPResult(
                u=None,
                feasible=False,
                solve_time=time.perf_counter() - t0,
                status=str(exc),
            )
