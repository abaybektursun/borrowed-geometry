"""Unit tests & physics invariants for Experiment 7 physics/robotics tasks."""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from studies.borrowed_geometry.lib.physics_tasks import (
    DoublePendulumTask,
    HaarLorenz63Task,
    PlanarArm2LinkTask,
    _causal_rls_predict,
    _integrate_double_pendulum,
    _poly_features_deg1,
    double_pendulum_energy,
    evaluate_physics_baselines,
    planar_arm_forward_accel,
    planar_arm_inverse_torque,
    run_lorenz_closed_loop_rollout,
    run_planar_arm_closed_loop,
)
from studies.borrowed_geometry.lib.tasks import TaskBatch


# ---------------------------------------------------------------------------
# 1. Unified TaskBatch layout, determinism & zero-leakage
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "task,expected_in,expected_out",
    [
        (PlanarArm2LinkTask(), 13, 2),
        (HaarLorenz63Task(), 9, 3),
        (DoublePendulumTask(), 11, 2),
    ],
)
def test_task_layout_and_determinism(task, expected_in: int, expected_out: int):
    assert task.input_dim == expected_in
    assert task.output_dim == expected_out
    assert task.loss_kind == "mse"

    B, L = 8, 16
    batch1 = task.sample(batch_size=B, length=L, seed=42)
    batch2 = task.sample(batch_size=B, length=L, seed=42)

    assert isinstance(batch1, TaskBatch)
    assert batch1.length == L
    assert batch1.inputs.shape == (B, 2 * L + 1, expected_in)
    assert batch1.targets.shape == (B, 2 * L + 1, expected_out)
    assert batch1.mask.shape == (B, 2 * L + 1)
    assert batch1.inputs.dtype == torch.float32
    assert batch1.targets.dtype == torch.float32
    assert batch1.mask.dtype == torch.float32
    assert torch.isfinite(batch1.inputs).all()
    assert torch.isfinite(batch1.targets).all()

    # Exact determinism
    assert torch.equal(batch1.inputs, batch2.inputs)
    assert torch.equal(batch1.targets, batch2.targets)
    assert torch.equal(batch1.mask, batch2.mask)

    # Paired layout markers & mask
    d, m = task.d, task.m
    # t=0 anchor: [0_d, 0_m, 0, 0, 1]
    assert torch.all(batch1.inputs[:, 0, : d + m + 2] == 0.0)
    assert torch.all(batch1.inputs[:, 0, d + m + 2] == 1.0)
    assert torch.all(batch1.mask[:, 0] == 0.0)

    # t=2s+1 query: [x_s, 0_m, 1, 0, 0], mask=1
    q_idx = slice(1, 2 * L + 1, 2)
    assert torch.all(batch1.inputs[:, q_idx, d : d + m] == 0.0)
    assert torch.all(batch1.inputs[:, q_idx, d + m] == 1.0)
    assert torch.all(batch1.inputs[:, q_idx, d + m + 1 :] == 0.0)
    assert torch.all(batch1.mask[:, q_idx] == 1.0)

    # t=2s+2 feedback: [0_d, y_s, 0, 1, 0], mask=0, feedback y_s == target at 2s+1
    f_idx = slice(2, 2 * L + 2, 2)
    assert torch.all(batch1.inputs[:, f_idx, :d] == 0.0)
    assert torch.all(batch1.inputs[:, f_idx, d + m] == 0.0)
    assert torch.all(batch1.inputs[:, f_idx, d + m + 1] == 1.0)
    assert torch.all(batch1.inputs[:, f_idx, d + m + 2] == 0.0)
    assert torch.all(batch1.mask[:, f_idx] == 0.0)
    assert torch.equal(batch1.inputs[:, f_idx, d : d + m], batch1.targets[:, q_idx, :])

    # Position blocks
    blocks = task.position_blocks(L)
    assert blocks == [[0]] + [[2 * i + 1, 2 * i + 2] for i in range(L)]


def test_zero_future_token_leakage_normalization():
    """Prefix statistics must be identical when sampling longer sequences from the same seed."""
    for task in (HaarLorenz63Task(), DoublePendulumTask()):
        b_short, lat_short = task.sample_with_latents(batch_size=4, length=12, seed=123)
        b_long, lat_long = task.sample_with_latents(batch_size=4, length=24, seed=123)
        # Auxiliary rollout runs before main trajectory -> identical prefix inputs & clean targets
        assert torch.allclose(b_short.inputs[:, :25, : task.d], b_long.inputs[:, :25, : task.d], atol=1e-6)
        assert torch.allclose(lat_short["y_clean"], lat_long["y_clean"][:, :12, :], atol=1e-6)


# ---------------------------------------------------------------------------
# 2. Planar 2-Link Arm Mechanics & P1-CL Closed-Loop Demo
# ---------------------------------------------------------------------------

def test_planar_arm_forward_inverse_exact_roundtrip():
    rng = np.random.default_rng(7)
    params = {
        "m1": 1.3,
        "m2": 0.9,
        "l1": 0.75,
        "l2": 1.05,
        "b1": 0.12,
        "b2": 0.24,
        "phi0": 0.6,
        "m_p": 2.7,
    }
    q = rng.uniform(-math.pi, math.pi, size=(32, 2))
    dq = rng.uniform(-5.0, 5.0, size=(32, 2))
    ddq = rng.uniform(-10.0, 10.0, size=(32, 2))

    # NumPy roundtrip
    tau_np = planar_arm_inverse_torque(q, dq, ddq, params)
    ddq_rec_np = planar_arm_forward_accel(q, dq, tau_np, params)
    assert np.allclose(ddq_rec_np, ddq, atol=1e-12, rtol=1e-12)

    # PyTorch float64 roundtrip
    q_t = torch.from_numpy(q)
    dq_t = torch.from_numpy(dq)
    ddq_t = torch.from_numpy(ddq)
    tau_t = planar_arm_inverse_torque(q_t, dq_t, ddq_t, params)
    ddq_rec_t = planar_arm_forward_accel(q_t, dq_t, tau_t, params)
    assert torch.allclose(ddq_rec_t, ddq_t, atol=1e-12, rtol=1e-12)


def test_planar_arm_closed_loop_pd_vs_oracle():
    # PD-only baseline (zero feedforward)
    res_pd = run_planar_arm_closed_loop(predict_torque_fn=None)
    assert res_pd["q_true"].shape == (96, 2)
    assert res_pd["q_actual"].shape == (96, 2)
    assert res_pd["ee_err"].shape == (96,)
    assert res_pd["t_shift"] == 48
    assert res_pd["rmse_post"] > res_pd["rmse_pre"] * 1.5  # payload drop causes large droop

    # PD + Exact Analytical Oracle feedforward
    base_params = {
        "m1": 1.0,
        "m2": 1.0,
        "l1": 0.8,
        "l2": 0.8,
        "b1": 0.15,
        "b2": 0.15,
        "phi0": 0.0,
        "g": 9.81,
    }

    def oracle_ff(q, dq, ddq_des, history):
        t_last = float(history[-1]["t"]) if history else -1.0
        m_p = 3.0 if t_last >= 6.0 - 1e-9 else 0.0
        return planar_arm_inverse_torque(q, dq, ddq_des, {**base_params, "m_p": m_p})

    res_oracle = run_planar_arm_closed_loop(predict_torque_fn=oracle_ff)
    assert res_oracle["q_true"].shape == (96, 2)
    assert res_oracle["rmse_pre"] < 0.005
    assert res_oracle["rmse_post"] < 0.01
    assert res_oracle["rmse_post"] < res_pd["rmse_post"] * 0.01


# ---------------------------------------------------------------------------
# 3. Haar-Rotated Lorenz-63 & Closed-Loop Rollout
# ---------------------------------------------------------------------------

def test_haar_lorenz_orthogonality_and_box():
    task = HaarLorenz63Task()
    _, lat = task.sample_with_latents(batch_size=16, length=32, seed=99)
    q = lat["Q"]  # [B, 3, 3]
    eye = torch.eye(3, dtype=torch.float64).unsqueeze(0).expand_as(q)
    assert torch.allclose(torch.bmm(q.transpose(-1, -2), q), eye, atol=1e-12)
    assert (lat["sigma"] >= 9.5).all() and (lat["sigma"] <= 13.5).all()
    assert (lat["beta"] >= 2.0).all() and (lat["beta"] <= 3.0).all()
    assert (lat["rho"] >= 28.0).all() and (lat["rho"] <= 42.0).all()


def test_lorenz_closed_loop_rollout_oracle_vs_zero():
    res_zero = run_lorenz_closed_loop_rollout(predict_deriv_fn=None, seed=0)
    assert res_zero["xz_true"].shape == (96, 2)
    assert res_zero["xz_pred"].shape == (96, 2)
    assert res_zero["err"].shape == (96,)
    assert res_zero["diverged"] is False
    assert res_zero["vpt_lyapunov"] < 1.0

    # Oracle derivative in rotated coordinates
    q = res_zero["Q"]
    mu_x = res_zero["mu_x"]
    sigma_x = res_zero["sigma_x"]
    sigma_dx = res_zero["sigma_dx"]

    def oracle_deriv(x_norm, history):
        s = (q.T @ x_norm) * sigma_x + mu_x
        dx = np.array(
            [10.0 * (s[1] - s[0]), s[0] * (28.0 - s[2]) - s[1], s[0] * s[1] - (8.0 / 3.0) * s[2]],
            dtype=np.float64,
        )
        return q @ (dx / sigma_dx)

    res_oracle = run_lorenz_closed_loop_rollout(predict_deriv_fn=oracle_deriv, seed=0)
    assert res_oracle["diverged"] is False
    assert float(res_oracle["err"].max()) < 1e-10
    assert res_oracle["vpt_lyapunov"] > 4.0


# ---------------------------------------------------------------------------
# 4. Double Pendulum Energy Conservation
# ---------------------------------------------------------------------------

def test_double_pendulum_energy_conservation():
    gen = torch.Generator().manual_seed(2026)
    B = 32
    params = {
        "m1": 0.5 + 1.5 * torch.rand(B, generator=gen, dtype=torch.float64),
        "m2": 0.5 + 1.5 * torch.rand(B, generator=gen, dtype=torch.float64),
        "l1": 0.5 + 1.0 * torch.rand(B, generator=gen, dtype=torch.float64),
        "l2": 0.5 + 1.0 * torch.rand(B, generator=gen, dtype=torch.float64),
        "g": 6.0 + 8.0 * torch.rand(B, generator=gen, dtype=torch.float64),
    }
    th0 = 0.5 * math.pi + math.pi * torch.rand(B, 2, generator=gen, dtype=torch.float64)
    w0 = -2.0 + 4.0 * torch.rand(B, 2, generator=gen, dtype=torch.float64)

    thetas, dthetas, _ = _integrate_double_pendulum(
        th0, w0, params, n_points=64, dt_sim=0.002, t_burn=1.0, dt_obs=0.20
    )
    e0 = double_pendulum_energy(thetas[:, 0], dthetas[:, 0], params)
    e_all = torch.stack(
        [double_pendulum_energy(thetas[:, k], dthetas[:, k], params) for k in range(64)],
        dim=1,
    )
    rel_drift = ((e_all - e0.unsqueeze(1)).abs() / e0.abs().clamp_min(1.0).unsqueeze(1)).max().item()
    assert rel_drift < 1e-4, f"Energy drift too large: {rel_drift:.3e}"


# ---------------------------------------------------------------------------
# 5. Strictly Causal Baselines & Anti-Persistence Invariants
# ---------------------------------------------------------------------------

def test_causal_rls_strict_causality():
    gen = torch.Generator().manual_seed(11)
    xs = torch.randn(4, 16, 3, generator=gen, dtype=torch.float64)
    ys = torch.randn(4, 16, 2, generator=gen, dtype=torch.float64)
    ys_pert = ys.clone()
    ys_pert[:, 8:, :] += 100.0

    phi = _poly_features_deg1(xs)
    p1 = _causal_rls_predict(phi, ys, ridge_lambda=0.1, forgetting_gamma=0.9)
    p2 = _causal_rls_predict(phi, ys_pert, ridge_lambda=0.1, forgetting_gamma=0.9)

    # Steps 0..8 MUST be strictly identical (step 8 only uses 0..7)
    assert torch.allclose(p1[:, :9], p2[:, :9], atol=0.0)
    # Step 9 must differ
    assert not torch.allclose(p1[:, 9:], p2[:, 9:])


def test_baselines_and_anti_persistence_invariants():
    # P1: Planar Arm
    p1_res = evaluate_physics_baselines(PlanarArm2LinkTask(), length=64, n_episodes=64, seed=0)
    assert "forgetting_sindy" in p1_res
    assert p1_res["persistence"]["mse"] > p1_res["zero"]["mse"]
    assert abs(p1_res["analytical_oracle"]["mse"] - 0.0025) < 0.0005
    assert p1_res["forgetting_rls"]["post_jump_mse"] < p1_res["linear_rls"]["post_jump_mse"]

    # P2: Haar Lorenz-63
    p2_res = evaluate_physics_baselines(HaarLorenz63Task(), length=64, n_episodes=64, seed=0)
    assert p2_res["persistence"]["mse"] > p2_res["zero"]["mse"] * 0.9
    assert abs(p2_res["analytical_oracle"]["mse"] - 0.0025) < 0.0005
    # Haar rotation destroys cross-episode direct_quad_ridge
    assert p2_res["direct_quad_ridge"]["mse"] > p2_res["zero"]["mse"] * 0.95
    # Exact deg-2 ODE -> SINDy deg-2 crushes linear RLS
    assert p2_res["sindy_deg2_ridge"]["late_mse"] < p2_res["linear_rls"]["late_mse"] * 0.25

    # P3: Double Pendulum
    p3_res = evaluate_physics_baselines(DoublePendulumTask(), length=64, n_episodes=64, seed=0)
    assert p3_res["persistence"]["mse"] > p3_res["zero"]["mse"] * 0.9
    assert abs(p3_res["analytical_oracle"]["mse"] - 0.0025) < 0.0005
