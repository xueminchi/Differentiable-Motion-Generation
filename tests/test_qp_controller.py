"""Unit tests for unified N-DoF safety-critical QP controllers."""

from __future__ import annotations

import numpy as np

from dmg.control import SafetyCriticalQPController, compute_joint_limit_cbfs


def test_tvcbf_qp_respects_barrier_and_control_bounds():
    qp = SafetyCriticalQPController(
        dof=2,
        u_min=[-2.0, -2.0],
        u_max=[2.0, 2.0],
        weight_input=[1.0, 1.0],
        smooth_input=[0.0, 0.0],
        cbf_gamma=1.0,
        dt=0.1,
    )
    q_cur = np.array([1.0, 0.0])
    q_goal = np.array([0.0, 0.0])
    # Obstacle approaching along -q1: grad_q = [1, 0], h = 0.05, dh/dt = -0.8
    # Barrier requires: 1.0 * u0 - 0.8 + 1.0 * 0.05 >= 0  =>  u0 >= 0.75
    res = qp.solve_tvcbf_qp(
        q_cur=q_cur,
        q_goal=q_goal,
        cbf_dists=[0.05],
        cbf_grads_q=[np.array([1.0, 0.0])],
        cbf_dh_dt=[-0.8],
        time_varying_scale=1.0,
    )
    assert res.feasible and res.u is not None
    assert res.u[0] >= 0.75 - 1e-4
    assert np.all(res.u <= 2.0 + 1e-5) and np.all(res.u >= -2.0 - 1e-5)


def test_tvcbf_tvclf_qp_prioritizes_safety_over_clf():
    qp = SafetyCriticalQPController(
        dof=2,
        u_min=[-2.0, -2.0],
        u_max=[2.0, 2.0],
        weight_input=[1.0, 1.0],
        smooth_input=[0.0, 0.0],
        weight_slack=10.0,
        clf_lambda=1.0,
        cbf_gamma=1.0,
        dt=0.1,
    )
    # Conflicting TVCLF (wants u0 <= -1.0) and TVCBF (requires u0 >= +0.8)
    res = qp.solve_tvcbf_tvclf_qp(
        clf_dist=1.0,
        clf_grad_q=np.array([1.0, 0.0]),
        clf_dv_dt=0.0,
        cbf_dists=[0.1],
        cbf_grads_q=[np.array([1.0, 0.0])],
        cbf_dh_dt=[-0.9],
        add_slack=True,
    )
    assert res.feasible and res.u is not None
    assert res.u[0] >= 0.8 - 1e-4  # Safety constraint strictly satisfied
    assert res.slack is not None and res.slack > 0.0  # Soft CLF relaxed via slack


def test_joint_limit_cbfs_and_sh_qp_7d():
    q = np.zeros(7)
    q_min = np.full(7, -2.0)
    q_max = np.full(7, 2.0)
    dists, grads = compute_joint_limit_cbfs(q, q_min, q_max, power=1)
    assert len(dists) == 14 and len(grads) == 14

    qp = SafetyCriticalQPController(
        dof=7,
        u_min=[-1.0] * 7,
        u_max=[1.0] * 7,
        weight_input=[0.01] * 7,
        smooth_input=[1.0] * 7,
        smooth_scale=0.01,
        dt=0.1,
    )
    res = qp.solve_sh_qp(
        q_cur=q,
        q_goal=np.ones(7) * 0.5,
        dists=[0.4],
        grads_q=[np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])],
        limit_dists=dists,
        limit_grads_q=grads,
        safety_buffer=0.9,
        sh_goal_weight=1.0,
    )
    assert res.feasible and res.u is not None and res.u.shape == (7,)
