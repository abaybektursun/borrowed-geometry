"""Experiment 9B: Closed-Loop Robotics Environments, Classical Adaptive Baselines,
and Frozen-LLM Computed-Torque DAgger Trainer.

Zero-contamination, pure-PyTorch ``float64`` batched RK4 closed-loop environments
with fixed physical normalization constants (no leaky online ``sigma_hat``):
  - ``CLArm2LinkEnv``: 2-link planar robotic arm with mid-episode tip payload
    jump (``m_p: 0 -> U[1.5, 4.0] kg``) and joint friction spike (``2.5x - 5.0x``).
  - ``CLQuad2DEnv``: 2D planar quadrotor with mid-flight lateral wind gust
    (``F_w ~ U[-5.0, 5.0] N``), 40% asymmetric left-rotor thrust loss
    (``eta1: 1.0 -> 0.6``), and slung mass jump (``m: 1.0 -> U[1.3, 1.7] kg``).

Classical baselines (all vectorized over batch ``B`` in ``float64``):
  - ``NominalPDController`` (zero adaptation)
  - ``OnlineRLSController`` (stationary RLS on nonlinear kinematic/trig basis)
  - ``ForgettingFactorRLSController`` (forgetting factor ``lam`` + innovation-triggered
    covariance reset)
  - ``OracleController`` (exact post-shock parameters, upper bound)

Frozen-LLM controller & DAgger:
  - ``FrozenControllerWrapper`` (rolling causal window ``K=32``, zero backbone grads)
  - ``train_closed_loop_dagger`` (on-policy computed-torque DAgger)
  - ``evaluate_closed_loop_controller`` & ``export_demo_trajectories``
"""
from __future__ import annotations

import json
import math
import statistics
from pathlib import Path
from typing import Any, Mapping

import torch
import torch.nn as nn
from torch import Tensor

from .physics_tasks import planar_arm_forward_accel, planar_arm_inverse_torque
from .tasks import TaskBatch


# ---------------------------------------------------------------------------
# Shared utilities
# ---------------------------------------------------------------------------

def _uniform_f64(
    shape: tuple[int, ...],
    low: float,
    high: float,
    gen: torch.Generator,
) -> Tensor:
    return low + (high - low) * torch.rand(shape, generator=gen, dtype=torch.float64)


def _round_nested(obj: Any, digits: int = 3) -> Any:
    if isinstance(obj, float):
        return round(obj, digits)
    if isinstance(obj, list):
        return [_round_nested(v, digits) for v in obj]
    if isinstance(obj, dict):
        return {k: _round_nested(v, digits) for k, v in obj.items()}
    return obj


def _round_state_seq(states: Tensor, digits_per_dim: tuple[int, ...]) -> list[list[float]]:
    arr = states.detach().cpu().tolist()
    out: list[list[float]] = []
    for row in arr:
        out.append([round(float(val), d) for val, d in zip(row, digits_per_dim)])
    return out


# ---------------------------------------------------------------------------
# Environment 1: 2-Link Planar Robotic Arm (CLArm2LinkEnv)
# ---------------------------------------------------------------------------

class CLArm2LinkEnv:
    """Zero-contamination batched ``float64`` RK4 2-link planar arm environment.

    Control rate ``25 Hz`` (``dt_ctrl = 0.04 s``), ``8`` RK4 substeps of
    ``dt_sim = 0.005 s``, episode length ``T = 160`` steps (``6.4 s``),
    shock at ``t_shock ~ U[60, 90]``.
    """

    name: str = "arm2link"
    dt_ctrl: float = 0.04
    dt_sim: float = 0.005
    n_substeps: int = 8
    T: int = 160
    t_shock_min: int = 60
    t_shock_max: int = 90
    state_dim: int = 4
    control_dim: int = 2
    input_dim: int = 18
    output_dim: int = 2

    # Fixed physical normalization constants (zero runtime leakage)
    OBS_SCALE: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0, 4.0, 4.0)
    CMD_SCALE: tuple[float, ...] = (1.0, 1.0, 4.0, 4.0, 20.0, 20.0)
    TAU_SCALE: tuple[float, ...] = (50.0, 25.0)
    ERR_SCALE: tuple[float, ...] = (1.0, 1.0, 4.0, 4.0)

    # Computed-torque acceleration gains
    KP_CMD: tuple[float, float] = (25.0, 20.0)
    KD_CMD: tuple[float, float] = (10.0, 8.0)

    # Nominal PD baseline gains (ZOH-stable at 25 Hz even for minimum-inertia m=0.5, l=0.5 arms)
    KP_PD: tuple[float, float] = (28.0, 6.5)
    KD_PD: tuple[float, float] = (4.5, 0.9)

    # Torque clamp (generous so exact oracle never saturates)
    U_MAX: float = 250.0

    # Fixed nominal-mean parameters for classical RLS prior (zero episode knowledge)
    NOMINAL_PARAMS: dict[str, float] = {
        "m1": 1.25,
        "m2": 1.25,
        "l1": 0.85,
        "l2": 0.85,
        "b1": 0.175,
        "b2": 0.175,
        "phi0": 0.0,
        "m_p": 0.0,
        "g": 9.81,
    }

    def __init__(
        self,
        *,
        T: int = 160,
        dt_ctrl: float = 0.04,
        n_substeps: int = 8,
        t_shock_min: int = 60,
        t_shock_max: int = 90,
    ):
        self.T = int(T)
        self.dt_ctrl = float(dt_ctrl)
        self.n_substeps = int(n_substeps)
        self.dt_sim = self.dt_ctrl / self.n_substeps
        self.t_shock_min = int(t_shock_min)
        self.t_shock_max = int(t_shock_max)
        self._obs_scale = torch.tensor(self.OBS_SCALE, dtype=torch.float64)
        self._cmd_scale = torch.tensor(self.CMD_SCALE, dtype=torch.float64)
        self._tau_scale = torch.tensor(self.TAU_SCALE, dtype=torch.float64)
        self._err_scale = torch.tensor(self.ERR_SCALE, dtype=torch.float64)
        self._kp_cmd = torch.tensor(self.KP_CMD, dtype=torch.float64)
        self._kd_cmd = torch.tensor(self.KD_CMD, dtype=torch.float64)
        self._kp_pd = torch.tensor(self.KP_PD, dtype=torch.float64)
        self._kd_pd = torch.tensor(self.KD_PD, dtype=torch.float64)

    def sample_episodes(self, batch_size: int, seed: int) -> dict[str, Tensor]:
        """Sample ``batch_size`` randomized episodes with pre/post shock physics
        and smooth analytical Lissajous reference trajectories.
        """
        gen = torch.Generator().manual_seed(int(seed))
        B = int(batch_size)

        m1 = _uniform_f64((B,), 0.5, 2.0, gen)
        m2 = _uniform_f64((B,), 0.5, 2.0, gen)
        l1 = _uniform_f64((B,), 0.5, 1.2, gen)
        l2 = _uniform_f64((B,), 0.5, 1.2, gen)
        b1_pre = _uniform_f64((B,), 0.05, 0.30, gen)
        b2_pre = _uniform_f64((B,), 0.05, 0.30, gen)

        m_p_post = _uniform_f64((B,), 1.5, 4.0, gen)
        fric_mult1 = _uniform_f64((B,), 2.5, 5.0, gen)
        fric_mult2 = _uniform_f64((B,), 2.5, 5.0, gen)
        b1_post = b1_pre * fric_mult1
        b2_post = b2_pre * fric_mult2

        t_shock = torch.randint(self.t_shock_min, self.t_shock_max + 1, (B,), generator=gen, dtype=torch.long)

        # Smooth Lissajous reference trajectories
        f1 = _uniform_f64((B, 1), 0.18, 0.35, gen)
        f2 = _uniform_f64((B, 1), 0.25, 0.50, gen)
        w1 = 2.0 * math.pi * f1
        w2 = 2.0 * math.pi * f2
        a1 = _uniform_f64((B, 1), 0.40, 0.80, gen)
        a2 = _uniform_f64((B, 1), 0.50, 0.90, gen)
        p1 = _uniform_f64((B, 1), -math.pi, math.pi, gen)
        p2 = _uniform_f64((B, 1), -math.pi, math.pi, gen)
        c1 = _uniform_f64((B, 1), -0.30, 0.30, gen)
        c2 = _uniform_f64((B, 1), -0.30, 0.30, gen)

        t = (torch.arange(self.T + 1, dtype=torch.float64) * self.dt_ctrl).unsqueeze(0)  # [1, T+1]
        arg1 = w1 * t + p1
        arg2 = w2 * t + p2

        q1_des = a1 * torch.sin(arg1) + c1
        q2_des = a2 * torch.sin(arg2) + c2
        dq1_des = a1 * w1 * torch.cos(arg1)
        dq2_des = a2 * w2 * torch.cos(arg2)
        ddq1_des = -a1 * (w1 ** 2) * torch.sin(arg1)
        ddq2_des = -a2 * (w2 ** 2) * torch.sin(arg2)

        q_des = torch.stack([q1_des, q2_des], dim=-1)        # [B, T+1, 2]
        dq_des = torch.stack([dq1_des, dq2_des], dim=-1)     # [B, T+1, 2]
        ddq_des = torch.stack([ddq1_des, ddq2_des], dim=-1)  # [B, T+1, 2]

        init_state = torch.cat([q_des[:, 0, :], dq_des[:, 0, :]], dim=-1)  # [B, 4]

        return {
            "m1": m1,
            "m2": m2,
            "l1": l1,
            "l2": l2,
            "b1_pre": b1_pre,
            "b2_pre": b2_pre,
            "b1_post": b1_post,
            "b2_post": b2_post,
            "m_p_pre": torch.zeros(B, dtype=torch.float64),
            "m_p_post": m_p_post,
            "phi0": torch.zeros(B, dtype=torch.float64),
            "g": torch.full((B,), 9.81, dtype=torch.float64),
            "t_shock": t_shock,
            "q_des": q_des,
            "dq_des": dq_des,
            "ddq_des": ddq_des,
            "init_state": init_state,
        }

    def params_at_step(self, ep: Mapping[str, Tensor], step: int) -> dict[str, Tensor]:
        shocked = step >= ep["t_shock"]  # [B] bool
        return {
            "m1": ep["m1"],
            "m2": ep["m2"],
            "l1": ep["l1"],
            "l2": ep["l2"],
            "b1": torch.where(shocked, ep["b1_post"], ep["b1_pre"]),
            "b2": torch.where(shocked, ep["b2_post"], ep["b2_pre"]),
            "m_p": torch.where(shocked, ep["m_p_post"], ep["m_p_pre"]),
            "phi0": ep["phi0"],
            "g": ep["g"],
        }

    def ref_at_step(self, ep: Mapping[str, Tensor], step: int) -> dict[str, Tensor]:
        return {
            "q_des": ep["q_des"][:, step, :],
            "dq_des": ep["dq_des"][:, step, :],
            "ddq_des": ep["ddq_des"][:, step, :],
        }

    def compute_ddq_cmd(self, state: Tensor, ref: Mapping[str, Tensor]) -> Tensor:
        q = state[:, :2]
        dq = state[:, 2:4]
        return ref["ddq_des"] + self._kp_cmd * (ref["q_des"] - q) + self._kd_cmd * (ref["dq_des"] - dq)

    def oracle_torque(
        self,
        state: Tensor,
        ddq_cmd: Tensor,
        params: Mapping[str, Any],
    ) -> Tensor:
        """Exact analytical inverse dynamics oracle ``tau = M(q) ddq_cmd + C + g + B dq``."""
        q = state[:, :2]
        dq = state[:, 2:4]
        tau = planar_arm_inverse_torque(q, dq, ddq_cmd, params)
        assert isinstance(tau, Tensor)
        return tau.clamp(-self.U_MAX, self.U_MAX)

    def oracle_control(
        self,
        state: Tensor,
        ref: Mapping[str, Tensor],
        params: Mapping[str, Any],
    ) -> Tensor:
        ddq_cmd = self.compute_ddq_cmd(state, ref)
        return self.oracle_torque(state, ddq_cmd, params)

    def nominal_pd_torque(self, state: Tensor, ref: Mapping[str, Tensor]) -> Tensor:
        """Parameter-free nominal PD + light nominal gravity baseline (zero adaptation)."""
        q = state[:, :2]
        dq = state[:, 2:4]
        tau_pd = self._kp_pd * (ref["q_des"] - q) + self._kd_pd * (ref["dq_des"] - dq)
        zeros = torch.zeros_like(q)
        g_nom_params = {**self.NOMINAL_PARAMS, "m1": 1.0, "m2": 1.0, "l1": 0.75, "l2": 0.75}
        tau_g = planar_arm_inverse_torque(q, zeros, zeros, g_nom_params)
        assert isinstance(tau_g, Tensor)
        return (tau_pd + tau_g).clamp(-self.U_MAX, self.U_MAX)

    def nominal_control(self, state: Tensor, ref: Mapping[str, Tensor]) -> Tensor:
        return self.nominal_pd_torque(state, ref)

    def clamp_control(self, u: Tensor, params: Mapping[str, Tensor] | None = None) -> Tensor:
        return u.clamp(-self.U_MAX, self.U_MAX)

    def step(
        self,
        state: Tensor,
        u: Tensor,
        ep: Mapping[str, Tensor],
        step_idx: int,
    ) -> Tensor:
        """Advance batched state by ``dt_ctrl`` using ``n_substeps`` ``float64`` RK4 substeps."""
        params = self.params_at_step(ep, step_idx)
        tau = self.clamp_control(u, params)
        q = state[:, :2]
        dq = state[:, 2:4]
        dt = self.dt_sim

        for _ in range(self.n_substeps):
            a1 = planar_arm_forward_accel(q, dq, tau, params)
            assert isinstance(a1, Tensor)
            q2 = q + 0.5 * dt * dq
            dq2 = dq + 0.5 * dt * a1
            a2 = planar_arm_forward_accel(q2, dq2, tau, params)
            assert isinstance(a2, Tensor)
            q3 = q + 0.5 * dt * dq2
            dq3 = dq + 0.5 * dt * a2
            a3 = planar_arm_forward_accel(q3, dq3, tau, params)
            assert isinstance(a3, Tensor)
            q4 = q + dt * dq3
            dq4 = dq + dt * a3
            a4 = planar_arm_forward_accel(q4, dq4, tau, params)
            assert isinstance(a4, Tensor)

            q = q + (dt / 6.0) * (dq + 2.0 * dq2 + 2.0 * dq3 + dq4)
            dq = dq + (dt / 6.0) * (a1 + 2.0 * a2 + 2.0 * a3 + a4)

        return torch.cat([q, dq], dim=-1)

    def end_effector(self, q: Tensor, ep: Mapping[str, Tensor]) -> Tensor:
        l1 = ep["l1"].unsqueeze(-1) if q.ndim == 3 else ep["l1"]
        l2 = ep["l2"].unsqueeze(-1) if q.ndim == 3 else ep["l2"]
        q1 = q[..., 0]
        q2 = q[..., 1]
        x = l1 * torch.cos(q1) + l2 * torch.cos(q1 + q2)
        y = l1 * torch.sin(q1) + l2 * torch.sin(q1 + q2)
        return torch.stack([x, y], dim=-1)

    def tracking_error(self, state: Tensor, ref: Mapping[str, Tensor], ep: Mapping[str, Tensor]) -> Tensor:
        ee_act = self.end_effector(state[:, :2], ep)
        ee_des = self.end_effector(ref["q_des"], ep)
        return torch.linalg.norm(ee_act - ee_des, dim=-1)

    def check_crash(self, state: Tensor, ref: Mapping[str, Tensor]) -> Tensor:
        non_finite = ~torch.isfinite(state).all(dim=-1)
        vel_blow = (state[:, 2:4].abs() > 30.0).any(dim=-1)
        pos_blow = torch.linalg.norm(state[:, :2] - ref["q_des"], dim=-1) > 6.0
        return non_finite | vel_blow | pos_blow

    def encode_token(
        self,
        state: Tensor,
        ref: Mapping[str, Tensor],
        prev_u: Tensor,
        prev_err_vec: Tensor,
    ) -> Tensor:
        """Strictly causal normalized token ``[B, 18]`` in ``float32``."""
        q = state[:, :2]
        dq = state[:, 2:4]
        ddq_cmd = self.compute_ddq_cmd(state, ref)

        obs = torch.stack(
            [torch.cos(q[:, 0]), torch.sin(q[:, 0]), torch.cos(q[:, 1]), torch.sin(q[:, 1]), dq[:, 0], dq[:, 1]],
            dim=-1,
        ) / self._obs_scale
        cmd = torch.cat([ref["q_des"] - q, ref["dq_des"] - dq, ddq_cmd], dim=-1) / self._cmd_scale
        pu = prev_u / self._tau_scale
        pe = prev_err_vec / self._err_scale
        return torch.cat([obs, cmd, pu, pe], dim=-1).to(dtype=torch.float32)

    def error_vector(self, state: Tensor, ref: Mapping[str, Tensor]) -> Tensor:
        return torch.cat([ref["q_des"] - state[:, :2], ref["dq_des"] - state[:, 2:4]], dim=-1)

    def normalize_delta_u(self, delta_u: Tensor) -> Tensor:
        return (delta_u / self._tau_scale).to(dtype=torch.float32)

    def denormalize_delta_u(self, delta_u_norm: Tensor) -> Tensor:
        return delta_u_norm.to(dtype=torch.float64) * self._tau_scale

    def rls_regressor(self, q: Tensor, dq: Tensor, ddq: Tensor) -> Tensor:
        """Exact nonlinear Lagrangian regressor basis ``[B, 8]`` for 2-link arm."""
        q1, q2 = q[:, 0], q[:, 1]
        dq1, dq2 = dq[:, 0], dq[:, 1]
        ddq1, ddq2 = ddq[:, 0], ddq[:, 1]
        c2 = torch.cos(q2)
        s2 = torch.sin(q2)
        return torch.stack(
            [
                ddq1 / 10.0,
                ddq2 / 10.0,
                (c2 * (2.0 * ddq1 + ddq2) - s2 * (2.0 * dq1 * dq2 + dq2 * dq2)) / 10.0,
                (c2 * ddq1 + s2 * dq1 * dq1) / 10.0,
                torch.cos(q1),
                torch.cos(q1 + q2),
                dq1 / 4.0,
                dq2 / 4.0,
            ],
            dim=-1,
        )

    def nominal_prior_torque(self, q: Tensor, dq: Tensor, ddq: Tensor) -> Tensor:
        tau = planar_arm_inverse_torque(q, dq, ddq, self.NOMINAL_PARAMS)
        assert isinstance(tau, Tensor)
        return tau

    def demo_state_slice(self, states: Tensor) -> list[list[float]]:
        # Pose [q1, q2] at 3-decimal precision for exact Canvas/SVG FK rendering
        return _round_state_seq(states[:, :2], (3, 3))

    def demo_target_dict(self, ep: Mapping[str, Tensor], b: int) -> dict[str, Any]:
        q_des = ep["q_des"][b, : self.T, :]
        return {"q_des": _round_nested(q_des.tolist(), 2)}

    def demo_params_summary(self, ep: Mapping[str, Tensor], b: int) -> tuple[dict[str, float], dict[str, float]]:
        pre = {
            "m1": round(float(ep["m1"][b]), 3),
            "m2": round(float(ep["m2"][b]), 3),
            "l1": round(float(ep["l1"][b]), 3),
            "l2": round(float(ep["l2"][b]), 3),
            "b1": round(float(ep["b1_pre"][b]), 3),
            "b2": round(float(ep["b2_pre"][b]), 3),
            "m_p": 0.0,
        }
        post = {
            **pre,
            "b1": round(float(ep["b1_post"][b]), 3),
            "b2": round(float(ep["b2_post"][b]), 3),
            "m_p": round(float(ep["m_p_post"][b]), 3),
        }
        return pre, post


# ---------------------------------------------------------------------------
# Environment 2: 2D Planar Quadrotor (CLQuad2DEnv)
# ---------------------------------------------------------------------------

class CLQuad2DEnv:
    """Zero-contamination batched ``float64`` RK4 2D planar quadrotor environment.

    State: ``[x, z, theta, vx, vz, omega]``
    Controls: ``u = [T1, T2] >= 0`` clamped to ``[0, 3 * m * g]``
    Mid-flight shock at ``t_shock ~ U[60, 90]``:
      - Lateral wind gust ``F_w ~ U[-5.0, 5.0] N``
      - 40% asymmetric left-rotor thrust loss (``eta1: 1.0 -> 0.6``)
      - Slung mass jump (``m: 1.0 -> U[1.3, 1.7] kg``)
    """

    name: str = "quad2d"
    dt_ctrl: float = 0.04
    dt_sim: float = 0.005
    n_substeps: int = 8
    T: int = 160
    t_shock_min: int = 60
    t_shock_max: int = 90
    state_dim: int = 6
    control_dim: int = 2
    input_dim: int = 17
    output_dim: int = 2

    # Fixed physical normalization constants (zero runtime leakage)
    OBS_SCALE: tuple[float, ...] = (1.0, 1.0, 4.0, 4.0, 4.0)
    CMD_SCALE: tuple[float, ...] = (2.0, 2.0, 4.0, 4.0, 5.0, 5.0)
    TAU_SCALE: tuple[float, ...] = (15.0, 15.0)
    ERR_SCALE: tuple[float, ...] = (2.0, 2.0, 4.0, 4.0)

    # Geometric / feedback-linearization gains (tight & rock-solid at 25 Hz)
    KP_POS: float = 12.0
    KD_POS: float = 6.5
    KP_ATT: float = 140.0
    KD_ATT: float = 22.0
    MAX_TILT_CMD: float = 0.85

    # Crash thresholds
    CRASH_THETA_RAD: float = 1.309  # 75 deg
    CRASH_POS_ERR: float = 5.0

    # Fixed nominal constants
    NOMINAL_PARAMS: dict[str, float] = {
        "m": 1.0,
        "L": 0.25,
        "I": 0.025,
        "eta1": 1.0,
        "eta2": 1.0,
        "F_w": 0.0,
        "c_d": 0.10,
        "c_omega": 0.01,
        "g": 9.81,
    }

    def __init__(
        self,
        *,
        T: int = 160,
        dt_ctrl: float = 0.04,
        n_substeps: int = 8,
        t_shock_min: int = 60,
        t_shock_max: int = 90,
    ):
        self.T = int(T)
        self.dt_ctrl = float(dt_ctrl)
        self.n_substeps = int(n_substeps)
        self.dt_sim = self.dt_ctrl / self.n_substeps
        self.t_shock_min = int(t_shock_min)
        self.t_shock_max = int(t_shock_max)
        self._obs_scale = torch.tensor(self.OBS_SCALE, dtype=torch.float64)
        self._cmd_scale = torch.tensor(self.CMD_SCALE, dtype=torch.float64)
        self._tau_scale = torch.tensor(self.TAU_SCALE, dtype=torch.float64)
        self._err_scale = torch.tensor(self.ERR_SCALE, dtype=torch.float64)

    def sample_episodes(self, batch_size: int, seed: int) -> dict[str, Tensor]:
        gen = torch.Generator().manual_seed(int(seed))
        B = int(batch_size)

        m_pre = torch.ones(B, dtype=torch.float64)
        m_post = _uniform_f64((B,), 1.3, 1.7, gen)
        L = _uniform_f64((B,), 0.22, 0.28, gen)
        I_pre = 0.02 + 0.08 * m_pre * (L ** 2)
        I_post = 0.02 + 0.08 * m_post * (L ** 2)
        eta1_pre = torch.ones(B, dtype=torch.float64)
        eta1_post = torch.full((B,), 0.6, dtype=torch.float64)
        eta2 = torch.ones(B, dtype=torch.float64)
        F_w_pre = torch.zeros(B, dtype=torch.float64)
        F_w_post = _uniform_f64((B,), -5.0, 5.0, gen)
        c_d = torch.full((B,), 0.10, dtype=torch.float64)
        c_omega = torch.full((B,), 0.01, dtype=torch.float64)
        g = torch.full((B,), 9.81, dtype=torch.float64)

        t_shock = torch.randint(self.t_shock_min, self.t_shock_max + 1, (B,), generator=gen, dtype=torch.long)

        # Smooth hover / waypoint Lissajous trajectories
        fx = _uniform_f64((B, 1), 0.12, 0.25, gen)
        fz = _uniform_f64((B, 1), 0.15, 0.30, gen)
        wx = 2.0 * math.pi * fx
        wz = 2.0 * math.pi * fz
        ax_amp = _uniform_f64((B, 1), 0.60, 1.40, gen)
        az_amp = _uniform_f64((B, 1), 0.30, 0.80, gen)
        px = _uniform_f64((B, 1), -math.pi, math.pi, gen)
        pz = _uniform_f64((B, 1), -math.pi, math.pi, gen)
        z0 = _uniform_f64((B, 1), 1.5, 2.5, gen)

        t = (torch.arange(self.T + 1, dtype=torch.float64) * self.dt_ctrl).unsqueeze(0)
        arg_x = wx * t + px
        arg_z = wz * t + pz

        x_des = ax_amp * torch.sin(arg_x)
        z_des = az_amp * torch.sin(arg_z) + z0
        vx_des = ax_amp * wx * torch.cos(arg_x)
        vz_des = az_amp * wz * torch.cos(arg_z)
        ax_des = -ax_amp * (wx ** 2) * torch.sin(arg_x)
        az_des = -az_amp * (wz ** 2) * torch.sin(arg_z)

        theta0 = torch.atan2(ax_des[:, 0], az_des[:, 0] + g).clamp(-0.6, 0.6)
        omega0 = torch.zeros(B, dtype=torch.float64)
        init_state = torch.stack(
            [x_des[:, 0], z_des[:, 0], theta0, vx_des[:, 0], vz_des[:, 0], omega0],
            dim=-1,
        )

        return {
            "m_pre": m_pre,
            "m_post": m_post,
            "L": L,
            "I_pre": I_pre,
            "I_post": I_post,
            "eta1_pre": eta1_pre,
            "eta1_post": eta1_post,
            "eta2": eta2,
            "F_w_pre": F_w_pre,
            "F_w_post": F_w_post,
            "c_d": c_d,
            "c_omega": c_omega,
            "g": g,
            "t_shock": t_shock,
            "x_des": x_des,
            "z_des": z_des,
            "vx_des": vx_des,
            "vz_des": vz_des,
            "ax_des": ax_des,
            "az_des": az_des,
            "init_state": init_state,
        }

    def params_at_step(self, ep: Mapping[str, Tensor], step: int) -> dict[str, Tensor]:
        shocked = step >= ep["t_shock"]
        return {
            "m": torch.where(shocked, ep["m_post"], ep["m_pre"]),
            "L": ep["L"],
            "I": torch.where(shocked, ep["I_post"], ep["I_pre"]),
            "eta1": torch.where(shocked, ep["eta1_post"], ep["eta1_pre"]),
            "eta2": ep["eta2"],
            "F_w": torch.where(shocked, ep["F_w_post"], ep["F_w_pre"]),
            "c_d": ep["c_d"],
            "c_omega": ep["c_omega"],
            "g": ep["g"],
        }

    def ref_at_step(self, ep: Mapping[str, Tensor], step: int) -> dict[str, Tensor]:
        return {
            "x_des": ep["x_des"][:, step],
            "z_des": ep["z_des"][:, step],
            "vx_des": ep["vx_des"][:, step],
            "vz_des": ep["vz_des"][:, step],
            "ax_des": ep["ax_des"][:, step],
            "az_des": ep["az_des"][:, step],
        }

    def _geometric_thrust(
        self,
        state: Tensor,
        ref: Mapping[str, Tensor],
        params: Mapping[str, Any],
    ) -> Tensor:
        x, z, theta, vx, vz, omega = (state[:, i] for i in range(6))
        m = params["m"]
        L = params["L"]
        I = params["I"]
        eta1 = params["eta1"]
        eta2 = params["eta2"]
        F_w = params["F_w"]
        c_d = params["c_d"]
        c_omega = params["c_omega"]
        g = params["g"]

        ax_cmd = ref["ax_des"] + self.KP_POS * (ref["x_des"] - x) + self.KD_POS * (ref["vx_des"] - vx)
        az_cmd = ref["az_des"] + self.KP_POS * (ref["z_des"] - z) + self.KD_POS * (ref["vz_des"] - vz)

        Fx_req = m * ax_cmd - F_w + c_d * vx
        Fz_req = (m * (az_cmd + g) + c_d * vz).clamp_min(0.2 * m * g)

        # Geometric projection onto body thrust axis + desired tilt
        T_des = (Fx_req * torch.sin(theta) + Fz_req * torch.cos(theta)).clamp_min(0.1 * m * g)
        theta_des = torch.atan2(Fx_req, Fz_req).clamp(-self.MAX_TILT_CMD, self.MAX_TILT_CMD)

        alpha_cmd = self.KP_ATT * (theta_des - theta) - self.KD_ATT * omega
        tau_des = I * alpha_cmd + c_omega * omega

        t1 = 0.5 * (T_des + tau_des / L) / eta1
        t2 = 0.5 * (T_des - tau_des / L) / eta2
        u = torch.stack([t1, t2], dim=-1)
        if isinstance(m, Tensor):
            u_max = (3.0 * m * g).unsqueeze(-1)
            return torch.minimum(u.clamp_min(0.0), u_max)
        return torch.clamp(u, min=0.0, max=float(3.0 * m * g))

    def oracle_quad_thrust(
        self,
        state: Tensor,
        ref: Mapping[str, Tensor],
        params: Mapping[str, Any],
    ) -> Tensor:
        """Exact analytical nonlinear geometric / feedback-linearization oracle."""
        return self._geometric_thrust(state, ref, params)

    def oracle_control(
        self,
        state: Tensor,
        ref: Mapping[str, Tensor],
        params: Mapping[str, Any],
    ) -> Tensor:
        return self.oracle_quad_thrust(state, ref, params)

    def nominal_quad_thrust(self, state: Tensor, ref: Mapping[str, Tensor]) -> Tensor:
        """Nominal PD hover/tracking controller using fixed pre-shock constants."""
        return self._geometric_thrust(state, ref, self.NOMINAL_PARAMS)

    def nominal_control(self, state: Tensor, ref: Mapping[str, Tensor]) -> Tensor:
        return self.nominal_quad_thrust(state, ref)

    def clamp_control(self, u: Tensor, params: Mapping[str, Tensor] | None = None) -> Tensor:
        if params is not None and "m" in params:
            u_max = (3.0 * params["m"] * params["g"]).unsqueeze(-1)
            return torch.minimum(u.clamp_min(0.0), u_max)
        return torch.clamp(u, min=0.0, max=3.0 * self.NOMINAL_PARAMS["m"] * self.NOMINAL_PARAMS["g"])

    def _rhs(self, state: Tensor, u: Tensor, params: Mapping[str, Tensor]) -> Tensor:
        theta = state[:, 2]
        vx = state[:, 3]
        vz = state[:, 4]
        omega = state[:, 5]

        T_eff = params["eta1"] * u[:, 0] + params["eta2"] * u[:, 1]
        tau_eff = params["L"] * (params["eta1"] * u[:, 0] - params["eta2"] * u[:, 1])

        ax = (T_eff * torch.sin(theta) + params["F_w"] - params["c_d"] * vx) / params["m"]
        az = (T_eff * torch.cos(theta) - params["c_d"] * vz) / params["m"] - params["g"]
        alpha = (tau_eff - params["c_omega"] * omega) / params["I"]
        return torch.stack([vx, vz, omega, ax, az, alpha], dim=-1)

    def step(
        self,
        state: Tensor,
        u: Tensor,
        ep: Mapping[str, Tensor],
        step_idx: int,
    ) -> Tensor:
        """Advance batched state by ``dt_ctrl`` using ``n_substeps`` ``float64`` RK4 substeps."""
        params = self.params_at_step(ep, step_idx)
        u_clamped = self.clamp_control(u, params)
        dt = self.dt_sim
        s = state
        for _ in range(self.n_substeps):
            k1 = self._rhs(s, u_clamped, params)
            k2 = self._rhs(s + 0.5 * dt * k1, u_clamped, params)
            k3 = self._rhs(s + 0.5 * dt * k2, u_clamped, params)
            k4 = self._rhs(s + dt * k3, u_clamped, params)
            s = s + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        return s

    def tracking_error(self, state: Tensor, ref: Mapping[str, Tensor], ep: Mapping[str, Tensor]) -> Tensor:
        dx = state[:, 0] - ref["x_des"]
        dz = state[:, 1] - ref["z_des"]
        return torch.sqrt(dx * dx + dz * dz)

    def check_crash(self, state: Tensor, ref: Mapping[str, Tensor]) -> Tensor:
        non_finite = ~torch.isfinite(state).all(dim=-1)
        tilt_crash = state[:, 2].abs() > self.CRASH_THETA_RAD
        x_crash = (state[:, 0] - ref["x_des"]).abs() > self.CRASH_POS_ERR
        z_crash = (state[:, 1] - ref["z_des"]).abs() > self.CRASH_POS_ERR
        return non_finite | tilt_crash | x_crash | z_crash

    def encode_token(
        self,
        state: Tensor,
        ref: Mapping[str, Tensor],
        prev_u: Tensor,
        prev_err_vec: Tensor,
    ) -> Tensor:
        """Strictly causal normalized token ``[B, 17]`` in ``float32``."""
        x, z, theta, vx, vz, omega = (state[:, i] for i in range(6))
        obs = torch.stack([torch.sin(theta), torch.cos(theta), vx, vz, omega], dim=-1) / self._obs_scale
        cmd = torch.stack(
            [
                ref["x_des"] - x,
                ref["z_des"] - z,
                ref["vx_des"] - vx,
                ref["vz_des"] - vz,
                ref["ax_des"],
                ref["az_des"],
            ],
            dim=-1,
        ) / self._cmd_scale
        pu = prev_u / self._tau_scale
        pe = prev_err_vec / self._err_scale
        return torch.cat([obs, cmd, pu, pe], dim=-1).to(dtype=torch.float32)

    def error_vector(self, state: Tensor, ref: Mapping[str, Tensor]) -> Tensor:
        return torch.stack(
            [
                ref["x_des"] - state[:, 0],
                ref["z_des"] - state[:, 1],
                ref["vx_des"] - state[:, 3],
                ref["vz_des"] - state[:, 4],
            ],
            dim=-1,
        )

    def normalize_delta_u(self, delta_u: Tensor) -> Tensor:
        return (delta_u / self._tau_scale).to(dtype=torch.float32)

    def denormalize_delta_u(self, delta_u_norm: Tensor) -> Tensor:
        return delta_u_norm.to(dtype=torch.float64) * self._tau_scale

    def rls_regressor(
        self,
        theta: Tensor,
        vx: Tensor,
        vz: Tensor,
        omega: Tensor,
        ax: Tensor,
        az: Tensor,
        alpha: Tensor,
    ) -> Tensor:
        """Nonlinear kinematic/trig regressor basis ``[B, 6]`` for quadrotor thrust/torque."""
        g = self.NOMINAL_PARAMS["g"]
        st = torch.sin(theta)
        ct = torch.cos(theta)
        a_proj = ax * st + (az + g) * ct
        v_proj = vx * st + vz * ct
        return torch.stack(
            [
                a_proj / 10.0,
                st,
                v_proj / 4.0,
                alpha / 10.0,
                omega / 4.0,
                torch.ones_like(theta),
            ],
            dim=-1,
        )

    def nominal_prior_thrust(
        self,
        theta: Tensor,
        vx: Tensor,
        vz: Tensor,
        omega: Tensor,
        ax: Tensor,
        az: Tensor,
        alpha: Tensor,
    ) -> Tensor:
        p = self.NOMINAL_PARAMS
        st = torch.sin(theta)
        ct = torch.cos(theta)
        T_nom = p["m"] * (ax * st + (az + p["g"]) * ct) + p["c_d"] * (vx * st + vz * ct)
        tau_nom = p["I"] * alpha + p["c_omega"] * omega
        t1 = 0.5 * (T_nom + tau_nom / p["L"])
        t2 = 0.5 * (T_nom - tau_nom / p["L"])
        return torch.stack([t1, t2], dim=-1)

    def demo_state_slice(self, states: Tensor) -> list[list[float]]:
        # Pose [x, z, theta] at 3-decimal precision for exact Canvas/SVG rendering
        return _round_state_seq(states[:, :3], (3, 3, 3))

    def demo_target_dict(self, ep: Mapping[str, Tensor], b: int) -> dict[str, Any]:
        pos_des = torch.stack([ep["x_des"][b, : self.T], ep["z_des"][b, : self.T]], dim=-1)
        return {"pos_des": _round_nested(pos_des.tolist(), 2)}

    def demo_params_summary(self, ep: Mapping[str, Tensor], b: int) -> tuple[dict[str, float], dict[str, float]]:
        pre = {
            "m": round(float(ep["m_pre"][b]), 3),
            "L": round(float(ep["L"][b]), 3),
            "eta1": round(float(ep["eta1_pre"][b]), 3),
            "F_w": 0.0,
        }
        post = {
            "m": round(float(ep["m_post"][b]), 3),
            "L": round(float(ep["L"][b]), 3),
            "eta1": round(float(ep["eta1_post"][b]), 3),
            "F_w": round(float(ep["F_w_post"][b]), 3),
        }
        return pre, post


# ---------------------------------------------------------------------------
# Classical Baselines & Oracle Controller
# ---------------------------------------------------------------------------

class NominalPDController:
    """Zero-adaptation nominal PD / hover baseline."""

    def reset(self, batch_size: int) -> None:
        pass

    def act(
        self,
        state: Tensor,
        ref: Mapping[str, Tensor],
        env: CLArm2LinkEnv | CLQuad2DEnv,
        *,
        step_idx: int,
        ep: Mapping[str, Tensor] | None = None,
    ) -> Tensor:
        return env.nominal_control(state, ref)


class OracleController:
    """Exact analytical upper-bound controller with true post-shock parameters."""

    def reset(self, batch_size: int) -> None:
        pass

    def act(
        self,
        state: Tensor,
        ref: Mapping[str, Tensor],
        env: CLArm2LinkEnv | CLQuad2DEnv,
        *,
        step_idx: int,
        ep: Mapping[str, Tensor] | None = None,
    ) -> Tensor:
        if ep is None:
            raise ValueError("OracleController requires episode params `ep`")
        params = env.params_at_step(ep, step_idx)
        return env.oracle_control(state, ref, params)


class _BaseRLSController:
    """Batched ``float64`` online Recursive Least Squares adaptive controller.

    Strictly causal & zero-leakage: updates parameters only from observed sensor
    state transitions ``(state_{t-1}, state_t, u_{t-1})`` and predicts the
    residual control ``delta_u = u_hat - u_pd`` at the current commanded state.
    """

    def __init__(
        self,
        *,
        lam: float = 1.0,
        init_cov: float = 20.0,
        innovation_reset: bool = False,
        reset_threshold: float = 3.5,
        reset_cov: float = 80.0,
        reset_cooldown: int = 5,
        min_err_floor: float = 0.5,
    ):
        if not (0.0 < lam <= 1.0):
            raise ValueError(f"Expected 0 < lam <= 1, got lam={lam}")
        self.lam = float(lam)
        self.init_cov = float(init_cov)
        self.innovation_reset = bool(innovation_reset)
        self.reset_threshold = float(reset_threshold)
        self.reset_cov = float(reset_cov)
        self.reset_cooldown = int(reset_cooldown)
        self.min_err_floor = float(min_err_floor)

        self._B: int = 0
        self._W: Tensor | None = None
        self._P: Tensor | None = None
        self._ema_err: Tensor | None = None
        self._cooldown: Tensor | None = None
        self._n_updates: int = 0
        self._prev_state: Tensor | None = None
        self._prev_u: Tensor | None = None

        # Auxiliary 1D lateral wind estimator for quadrotor (a_w = F_w / m)
        self._aw_hat: Tensor | None = None
        self._aw_P: Tensor | None = None

    def reset(self, batch_size: int) -> None:
        self._B = int(batch_size)
        self._W = None
        self._P = None
        self._ema_err = None
        self._cooldown = None
        self._n_updates = 0
        self._prev_state = None
        self._prev_u = None
        self._aw_hat = None
        self._aw_P = None

    def _lazy_init(self, B: int, p: int, m: int) -> None:
        self._B = B
        self._W = torch.zeros((B, p, m), dtype=torch.float64)
        eye = torch.eye(p, dtype=torch.float64).unsqueeze(0).expand(B, -1, -1).clone()
        self._P = eye * self.init_cov
        self._ema_err = torch.full((B,), self.min_err_floor, dtype=torch.float64)
        self._cooldown = torch.zeros(B, dtype=torch.long)
        self._n_updates = 0
        self._aw_hat = torch.zeros(B, dtype=torch.float64)
        self._aw_P = torch.full((B,), self.init_cov, dtype=torch.float64)

    def _rls_update(self, phi: Tensor, target: Tensor) -> Tensor:
        """One batched RLS step; returns per-episode innovation norm ``[B]``."""
        assert self._W is not None and self._P is not None
        assert self._ema_err is not None and self._cooldown is not None
        B, p = phi.shape

        pred = torch.bmm(phi.unsqueeze(1), self._W).squeeze(1)  # [B, m]
        err = target - pred
        err_norm = torch.linalg.norm(err, dim=-1)  # [B]

        if self.innovation_reset and self._n_updates >= 6:
            trig = (err_norm > self.reset_threshold * self._ema_err.clamp_min(self.min_err_floor)) & (
                self._cooldown <= 0
            )
            if trig.any():
                eye = torch.eye(p, dtype=torch.float64)
                self._P[trig] = eye * self.reset_cov
                self._cooldown[trig] = self.reset_cooldown
                if self._aw_P is not None:
                    self._aw_P[trig] = self.reset_cov

        self._cooldown = (self._cooldown - 1).clamp_min(0)
        alpha_ema = 0.25 if self._n_updates < 10 else 0.10
        self._ema_err = (1.0 - alpha_ema) * self._ema_err + alpha_ema * err_norm

        # Standard RLS update with forgetting factor
        P_phi = torch.bmm(self._P, phi.unsqueeze(-1)).squeeze(-1)  # [B, p]
        denom = (self.lam + (phi * P_phi).sum(dim=-1)).clamp_min(1e-8)  # [B]
        K = P_phi / denom.unsqueeze(-1)  # [B, p]

        self._W = self._W + torch.bmm(K.unsqueeze(-1), err.unsqueeze(1))
        self._P = (self._P - torch.bmm(K.unsqueeze(-1), P_phi.unsqueeze(1))) / self.lam
        # Symmetrize & prevent numerical drift
        self._P = 0.5 * (self._P + self._P.transpose(-1, -2))
        diag_max = self._P.diagonal(dim1=-2, dim2=-1).abs().amax(dim=-1)
        too_big = diag_max > 1e5
        if too_big.any():
            self._P[too_big] = torch.eye(p, dtype=torch.float64) * self.reset_cov
        self._n_updates += 1
        return err_norm

    def _update_wind_1d(self, cos_th: Tensor, y_lat: Tensor) -> None:
        assert self._aw_hat is not None and self._aw_P is not None
        err = y_lat - self._aw_hat * cos_th
        p_phi = self._aw_P * cos_th
        denom = (self.lam + cos_th * p_phi).clamp_min(1e-8)
        k = p_phi / denom
        self._aw_hat = (self._aw_hat + k * err).clamp(-10.0, 10.0)
        self._aw_P = ((self._aw_P - k * p_phi) / self.lam).clamp(1e-5, 1e4)

    def act(
        self,
        state: Tensor,
        ref: Mapping[str, Tensor],
        env: CLArm2LinkEnv | CLQuad2DEnv,
        *,
        step_idx: int,
        ep: Mapping[str, Tensor] | None = None,
    ) -> Tensor:
        B = state.shape[0]
        if isinstance(env, CLArm2LinkEnv):
            if self._W is None or self._B != B:
                self._lazy_init(B, p=8, m=2)
            assert self._W is not None

            if self._prev_state is not None and self._prev_u is not None:
                q_mid = 0.5 * (self._prev_state[:, :2] + state[:, :2])
                dq_mid = 0.5 * (self._prev_state[:, 2:4] + state[:, 2:4])
                ddq_avg = (state[:, 2:4] - self._prev_state[:, 2:4]) / env.dt_ctrl
                valid = torch.isfinite(ddq_avg).all(dim=-1) & (ddq_avg.abs() < 200.0).all(dim=-1)
                if valid.all():
                    phi_prev = env.rls_regressor(q_mid, dq_mid, ddq_avg)
                    u_prior_prev = env.nominal_prior_torque(q_mid, dq_mid, ddq_avg)
                    self._rls_update(phi_prev, self._prev_u - u_prior_prev)

            ddq_cmd = env.compute_ddq_cmd(state, ref)
            q_cur, dq_cur = state[:, :2], state[:, 2:4]
            phi_cur = env.rls_regressor(q_cur, dq_cur, ddq_cmd)
            u_prior_cur = env.nominal_prior_torque(q_cur, dq_cur, ddq_cmd)
            res = torch.bmm(phi_cur.unsqueeze(1), self._W).squeeze(1)
            u_hat = env.clamp_control(u_prior_cur + res)

            self._prev_state = state.detach().clone()
            self._prev_u = u_hat.detach().clone()
            return u_hat

        if isinstance(env, CLQuad2DEnv):
            if self._W is None or self._B != B:
                self._lazy_init(B, p=6, m=2)
            assert self._W is not None and self._aw_hat is not None

            p_nom = env.NOMINAL_PARAMS
            if self._prev_state is not None and self._prev_u is not None:
                s_mid = 0.5 * (self._prev_state + state)
                ax_avg = (state[:, 3] - self._prev_state[:, 3]) / env.dt_ctrl
                az_avg = (state[:, 4] - self._prev_state[:, 4]) / env.dt_ctrl
                alpha_avg = (state[:, 5] - self._prev_state[:, 5]) / env.dt_ctrl
                th_m, vx_m, vz_m, om_m = s_mid[:, 2], s_mid[:, 3], s_mid[:, 4], s_mid[:, 5]

                valid = torch.isfinite(ax_avg) & torch.isfinite(az_avg) & torch.isfinite(alpha_avg)
                if valid.all():
                    # 1. Update thrust/torque RLS (triggers covariance reset on shock)
                    phi_prev = env.rls_regressor(th_m, vx_m, vz_m, om_m, ax_avg, az_avg, alpha_avg)
                    u_prior_prev = env.nominal_prior_thrust(th_m, vx_m, vz_m, om_m, ax_avg, az_avg, alpha_avg)
                    self._rls_update(phi_prev, self._prev_u - u_prior_prev)

                    # 2. Update lateral wind acceleration estimator a_w = F_w / m
                    st, ct = torch.sin(th_m), torch.cos(th_m)
                    y_lat = (
                        ax_avg * ct
                        - (az_avg + p_nom["g"]) * st
                        + (p_nom["c_d"] / p_nom["m"]) * (vx_m * ct - vz_m * st)
                    )
                    self._update_wind_1d(ct, y_lat)

            x, z, theta, vx, vz, omega = (state[:, i] for i in range(6))
            ax_cmd = ref["ax_des"] + env.KP_POS * (ref["x_des"] - x) + env.KD_POS * (ref["vx_des"] - vx)
            az_cmd = ref["az_des"] + env.KP_POS * (ref["z_des"] - z) + env.KD_POS * (ref["vz_des"] - vz)

            theta_des = torch.atan2(ax_cmd - self._aw_hat, (az_cmd + p_nom["g"]).clamp_min(2.0)).clamp(
                -env.MAX_TILT_CMD, env.MAX_TILT_CMD
            )
            alpha_cmd = env.KP_ATT * (theta_des - theta) - env.KD_ATT * omega

            phi_cur = env.rls_regressor(theta, vx, vz, omega, ax_cmd, az_cmd, alpha_cmd)
            u_prior_cur = env.nominal_prior_thrust(theta, vx, vz, omega, ax_cmd, az_cmd, alpha_cmd)
            res = torch.bmm(phi_cur.unsqueeze(1), self._W).squeeze(1)
            # Clamp conservatively to generous physical thrust limit (50 N covers up to m=1.7kg)
            u_hat = torch.clamp(u_prior_cur + res, min=0.0, max=50.0)

            self._prev_state = state.detach().clone()
            self._prev_u = u_hat.detach().clone()
            return u_hat

        raise TypeError(f"Unsupported environment type: {type(env)}")


class OnlineRLSController(_BaseRLSController):
    """Stationary online Recursive Least Squares (``lam = 1.0``, no reset)."""

    def __init__(self, init_cov: float = 20.0):
        super().__init__(lam=1.0, init_cov=init_cov, innovation_reset=False)


class ForgettingFactorRLSController(_BaseRLSController):
    """Adaptive RLS with forgetting factor ``lam`` and innovation-triggered covariance reset."""

    def __init__(
        self,
        lam: float = 0.92,
        init_cov: float = 20.0,
        reset_threshold: float = 3.5,
        reset_cov: float = 80.0,
        reset_cooldown: int = 5,
    ):
        super().__init__(
            lam=lam,
            init_cov=init_cov,
            innovation_reset=True,
            reset_threshold=reset_threshold,
            reset_cov=reset_cov,
            reset_cooldown=reset_cooldown,
        )


# ---------------------------------------------------------------------------
# Frozen-LLM Closed-Loop Controller Wrapper & DAgger Trainer
# ---------------------------------------------------------------------------

def _predict_raw_transfer(model: nn.Module, x: Tensor) -> Tensor:
    """Run raw sequence prediction ``[B, W, out_dim]`` for ``LinearTransferModel``
    (and compatible transfer wrappers).
    """
    h = model.input_enc(x.float()).float()
    proj_in = getattr(model, "proj_in", None)
    if proj_in is not None:
        h = h @ proj_in.float()
    stats_matcher = getattr(model, "stats_matcher", None)
    if stats_matcher is not None:
        h = stats_matcher(h)
    h = model.backbone(h).float()
    proj_out = getattr(model, "proj_out", None)
    if proj_out is not None:
        h = h @ proj_out.float()
    if getattr(model, "pre_readout_rmsnorm", False):
        h = h * torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    return model.decoder(h).float()


class FrozenControllerWrapper:
    """Wraps any ``LinearTransferModel`` to step closed-loop in ``torch.no_grad()``
    with a strictly causal rolling context window of length ``K = 32``.
    """

    def __init__(
        self,
        model: nn.Module,
        env: CLArm2LinkEnv | CLQuad2DEnv,
        *,
        device: torch.device | str = "cpu",
        context_len: int = 32,
    ):
        self.model = model
        self.env = env
        self.device = torch.device(device)
        self.context_len = int(context_len)
        self._token_buf: list[Tensor] = []
        self._prev_u: Tensor | None = None
        self._prev_err: Tensor | None = None

    def reset(self, batch_size: int) -> None:
        self._token_buf = []
        self._prev_u = torch.zeros((batch_size, self.env.control_dim), dtype=torch.float64)
        err_dim = 4
        self._prev_err = torch.zeros((batch_size, err_dim), dtype=torch.float64)

    @torch.no_grad()
    def act(
        self,
        state: Tensor,
        ref: Mapping[str, Tensor],
        env: CLArm2LinkEnv | CLQuad2DEnv,
        *,
        step_idx: int,
        ep: Mapping[str, Tensor] | None = None,
    ) -> Tensor:
        B = state.shape[0]
        if self._prev_u is None or self._prev_u.shape[0] != B:
            self.reset(B)
        assert self._prev_u is not None and self._prev_err is not None

        tok = env.encode_token(state, ref, self._prev_u, self._prev_err)  # [B, D] float32
        self._token_buf.append(tok)
        if len(self._token_buf) > self.context_len:
            self._token_buf.pop(0)

        ctx = torch.stack(self._token_buf, dim=1).to(self.device)  # [B, W, D]
        was_training = self.model.training
        self.model.eval()
        try:
            preds = _predict_raw_transfer(self.model, ctx)
        finally:
            if was_training:
                self.model.train()

        delta_u_norm = preds[:, -1, :].detach().cpu()
        delta_u = env.denormalize_delta_u(delta_u_norm)
        u_pd = env.nominal_control(state, ref)
        u_applied = u_pd + delta_u
        if isinstance(env, CLQuad2DEnv):
            u_applied = torch.clamp(u_applied, min=0.0, max=50.0)
        else:
            u_applied = env.clamp_control(u_applied)

        self._prev_u = u_applied.detach().clone()
        self._prev_err = env.error_vector(state, ref).detach().clone()
        return u_applied


@torch.no_grad()
def _collect_dagger_rollout(
    model: nn.Module | None,
    env: CLArm2LinkEnv | CLQuad2DEnv,
    *,
    n_episodes: int,
    beta: float,
    noise_std: float,
    seed: int,
    device: torch.device,
    context_len: int = 32,
) -> tuple[Tensor, Tensor, Tensor, float]:
    """Roll out ``n_episodes`` with ``beta * u_oracle + (1 - beta) * u_model``
    (or noisy oracle when ``model is None``) and label every visited state with
    exact analytical ``delta_u_oracle = (u_oracle - u_pd) / TAU_SCALE``.
    """
    ep = env.sample_episodes(n_episodes, seed=seed)
    gen = torch.Generator().manual_seed(int(seed) + 10007)
    B = n_episodes
    T = env.T

    state = ep["init_state"].clone()
    crashed = torch.zeros(B, dtype=torch.bool)
    prev_u = torch.zeros((B, env.control_dim), dtype=torch.float64)
    prev_err = torch.zeros((B, 4), dtype=torch.float64)

    tokens_seq = torch.zeros((B, T, env.input_dim), dtype=torch.float32)
    targets_seq = torch.zeros((B, T, env.output_dim), dtype=torch.float32)
    valid_seq = torch.zeros((B, T), dtype=torch.float32)

    wrapper: FrozenControllerWrapper | None = None
    if model is not None and beta < 1.0:
        wrapper = FrozenControllerWrapper(model, env, device=device, context_len=context_len)
        wrapper.reset(B)

    tau_scale = env._tau_scale

    for t in range(T):
        ref = env.ref_at_step(ep, t)
        params = env.params_at_step(ep, t)

        tok = env.encode_token(state, ref, prev_u, prev_err)
        u_oracle = env.oracle_control(state, ref, params)
        u_pd = env.nominal_control(state, ref)
        target_norm = env.normalize_delta_u(u_oracle - u_pd)

        alive = ~crashed
        tokens_seq[:, t, :] = tok
        targets_seq[:, t, :] = target_norm
        valid_seq[:, t] = alive.to(dtype=torch.float32)

        if wrapper is not None:
            # Keep wrapper history synced with exact applied control
            u_model = wrapper.act(state, ref, env, step_idx=t, ep=ep)
            u_applied = beta * u_oracle + (1.0 - beta) * u_model
        else:
            u_applied = u_oracle

        if noise_std > 0.0:
            eps = torch.randn((B, env.control_dim), generator=gen, dtype=torch.float64) * (noise_std * tau_scale)
            u_applied = u_applied + eps

        u_applied = env.clamp_control(u_applied, params)
        if wrapper is not None:
            wrapper._prev_u = u_applied.detach().clone()

        next_state = env.step(state, u_applied, ep, t)
        next_ref = env.ref_at_step(ep, min(t + 1, T))
        newly_crashed = env.check_crash(next_state, next_ref)
        crashed = crashed | newly_crashed

        # Freeze crashed episodes so tensors stay finite; compute cur_err BEFORE advancing state
        # so prev_err matches FrozenControllerWrapper.act (ref_{t-1} - state_{t-1}).
        cur_err = env.error_vector(state, ref)
        state = torch.where(crashed.unsqueeze(-1), state, next_state)
        prev_u = torch.where(crashed.unsqueeze(-1), prev_u, u_applied)
        prev_err = torch.where(crashed.unsqueeze(-1), prev_err, cur_err)

    crash_rate = float(crashed.float().mean().item())
    return tokens_seq, targets_seq, valid_seq, crash_rate


def train_closed_loop_dagger(
    model: nn.Module,
    env: CLArm2LinkEnv | CLQuad2DEnv,
    *,
    device: torch.device | str,
    n_rounds: int = 4,
    init_steps: int = 1500,
    dagger_steps: int = 500,
    batch_size: int = 32,
    n_rollout_eps: int = 64,
    lr: float = 1e-3,
    seed: int = 42,
    verbose: bool = True,
    context_len: int = 32,
    init_noise_std: float = 0.08,
    grad_clip: float = 1.0,
) -> dict[str, Any]:
    """On-policy computed-torque DAgger trainer for frozen-LLM closed-loop controllers.

    - Round 0: warm-start trainable interface ``(W_in, W_out)`` on noisy
      computed-torque rollouts across randomized physics & shocks.
    - Rounds ``1..n_rounds``: roll out actual frozen-LLM controller with
      ``beta`` annealed ``0.5 -> 0.0``, label every visited on-policy state with
      exact analytical ``delta_u_oracle``, append to replay buffer, and train
      in parallel causal ``K=32`` passes.
    """
    dev = torch.device(device)
    model.to(dev)
    if hasattr(model, "backbone"):
        model.backbone.eval()

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params:
        raise RuntimeError("Model has no trainable parameters")

    total_steps = int(init_steps) + int(n_rounds) * int(dagger_steps)
    optimizer = torch.optim.AdamW(trainable_params, lr=float(lr), weight_decay=1e-4)
    gen = torch.Generator().manual_seed(int(seed))

    buf_tokens: list[Tensor] = []
    buf_targets: list[Tensor] = []
    buf_valid: list[Tensor] = []

    round_logs: list[dict[str, Any]] = []
    loss_history: list[float] = []
    global_step = 0
    K = min(int(context_len), env.T)

    def _set_lr(step: int) -> None:
        progress = min(max(step / max(1, total_steps), 0.0), 1.0)
        cur_lr = float(lr) * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress)))
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

    def _train_steps(n_steps: int) -> tuple[float, float]:
        nonlocal global_step
        all_tok = torch.cat(buf_tokens, dim=0)    # [N, T, D]
        all_tgt = torch.cat(buf_targets, dim=0)   # [N, T, M]
        all_val = torch.cat(buf_valid, dim=0)     # [N, T]
        N, T_len = all_tok.shape[0], all_tok.shape[1]
        max_start = max(0, T_len - K)

        model.train()
        if hasattr(model, "backbone"):
            model.backbone.eval()

        start_loss = float("nan")
        end_loss = float("nan")
        for s in range(n_steps):
            _set_lr(global_step)
            ep_idx = torch.randint(0, N, (batch_size,), generator=gen)
            if max_start > 0:
                starts = torch.randint(0, max_start + 1, (batch_size,), generator=gen)
                # Gather contiguous windows [B, K, ...]
                t_grid = starts.unsqueeze(1) + torch.arange(K).unsqueeze(0)
                b_grid = ep_idx.unsqueeze(1).expand(-1, K)
                x_win = all_tok[b_grid, t_grid].to(dev)
                y_win = all_tgt[b_grid, t_grid].to(dev)
                m_win = all_val[b_grid, t_grid].to(dev)
            else:
                x_win = all_tok[ep_idx].to(dev)
                y_win = all_tgt[ep_idx].to(dev)
                m_win = all_val[ep_idx].to(dev)

            batch = TaskBatch(inputs=x_win, targets=y_win, mask=m_win, length=K)
            optimizer.zero_grad(set_to_none=True)
            loss, _ = model(batch)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite DAgger loss at step {global_step}: {loss.item()}")
            loss.backward()
            if grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(trainable_params, grad_clip)
            optimizer.step()

            lv = float(loss.item())
            if s == 0:
                start_loss = lv
            end_loss = lv
            if global_step % max(1, total_steps // 100) == 0 or s == n_steps - 1:
                loss_history.append(lv)
            global_step += 1

        return start_loss, end_loss

    # Round 0: noisy computed-torque oracle warm-start
    tok0, tgt0, val0, cr0 = _collect_dagger_rollout(
        None,
        env,
        n_episodes=n_rollout_eps,
        beta=1.0,
        noise_std=init_noise_std,
        seed=seed + 1000,
        device=dev,
        context_len=K,
    )
    buf_tokens.append(tok0)
    buf_targets.append(tgt0)
    buf_valid.append(val0)
    s0, e0 = _train_steps(init_steps)
    round_logs.append(
        {
            "round": 0,
            "beta": 1.0,
            "start_loss": s0,
            "end_loss": e0,
            "n_buffer_eps": sum(t.shape[0] for t in buf_tokens),
            "rollout_crash_rate": cr0,
        }
    )
    if verbose:
        print(f"[DAgger r=0] beta=1.00 loss={s0:.4f}->{e0:.4f} crash={cr0:.3f} buf={round_logs[-1]['n_buffer_eps']}")

    # Rounds 1..n_rounds: on-policy DAgger rollouts with annealed beta (0.5 -> 0.0)
    for r in range(1, n_rounds + 1):
        if n_rounds == 1:
            beta = 0.0
        else:
            beta = 0.5 * (1.0 - (r - 1) / (n_rounds - 1))
        tok_r, tgt_r, val_r, cr_r = _collect_dagger_rollout(
            model,
            env,
            n_episodes=n_rollout_eps,
            beta=beta,
            noise_std=0.0,
            seed=seed + 1000 + r * 997,
            device=dev,
            context_len=K,
        )
        buf_tokens.append(tok_r)
        buf_targets.append(tgt_r)
        buf_valid.append(val_r)
        sr, er = _train_steps(dagger_steps)
        round_logs.append(
            {
                "round": r,
                "beta": float(beta),
                "start_loss": sr,
                "end_loss": er,
                "n_buffer_eps": sum(t.shape[0] for t in buf_tokens),
                "rollout_crash_rate": cr_r,
            }
        )
        if verbose:
            print(
                f"[DAgger r={r}] beta={beta:.2f} loss={sr:.4f}->{er:.4f} "
                f"crash={cr_r:.3f} buf={round_logs[-1]['n_buffer_eps']}"
            )

    model.eval()
    return {
        "round_losses": round_logs,
        "loss_history": loss_history,
        "initial_loss": round_logs[0]["start_loss"],
        "final_loss": round_logs[-1]["end_loss"],
        "total_steps": global_step,
        "n_buffer_episodes": round_logs[-1]["n_buffer_eps"],
    }


# ---------------------------------------------------------------------------
# Closed-Loop Evaluation & Compact Demo Export
# ---------------------------------------------------------------------------

@torch.no_grad()
def _run_closed_loop_batch(
    controller: Any,
    env: CLArm2LinkEnv | CLQuad2DEnv,
    ep: Mapping[str, Tensor],
) -> dict[str, Tensor]:
    B = ep["init_state"].shape[0]
    T = env.T
    if hasattr(controller, "reset"):
        controller.reset(B)

    state = ep["init_state"].clone()
    crashed = torch.zeros(B, dtype=torch.bool)

    states_hist = torch.zeros((B, T, env.state_dim), dtype=torch.float64)
    err_hist = torch.zeros((B, T), dtype=torch.float64)
    u_hist = torch.zeros((B, T, env.control_dim), dtype=torch.float64)
    u_oracle_hist = torch.zeros((B, T, env.control_dim), dtype=torch.float64)
    alive_hist = torch.zeros((B, T), dtype=torch.bool)

    for t in range(T):
        ref = env.ref_at_step(ep, t)
        params = env.params_at_step(ep, t)

        states_hist[:, t, :] = state
        err_hist[:, t] = env.tracking_error(state, ref, ep)
        alive_hist[:, t] = ~crashed

        u_oracle = env.oracle_control(state, ref, params)
        u_oracle_hist[:, t, :] = u_oracle

        u_act = controller.act(state, ref, env, step_idx=t, ep=ep)
        u_act = env.clamp_control(u_act, params)
        u_hist[:, t, :] = u_act

        next_state = env.step(state, u_act, ep, t)
        next_ref = env.ref_at_step(ep, min(t + 1, T))
        crashed = crashed | env.check_crash(next_state, next_ref)
        state = torch.where(crashed.unsqueeze(-1), state, next_state)

    return {
        "states": states_hist,
        "err": err_hist,
        "u": u_hist,
        "u_oracle": u_oracle_hist,
        "crashed": crashed,
        "alive": alive_hist,
    }


def _compute_metrics_from_rollout(
    rollout: Mapping[str, Tensor],
    t_shock: Tensor,
    settle_thresh: float = 0.15,
    settle_hold: int = 5,
) -> dict[str, float | int]:
    err = rollout["err"]            # [B, T]
    u = rollout["u"]                # [B, T, M]
    u_oracle = rollout["u_oracle"]  # [B, T, M]
    crashed = rollout["crashed"]    # [B]
    alive = rollout["alive"]        # [B, T]
    B, T = err.shape

    t_idx = torch.arange(T).unsqueeze(0).expand(B, -1)
    pre_mask = t_idx < t_shock.unsqueeze(1)
    post_mask = t_idx >= t_shock.unsqueeze(1)

    pre_rmse = float(torch.sqrt((err[pre_mask] ** 2).mean()).item())
    post_rmse = float(torch.sqrt((err[post_mask] ** 2).mean()).item())

    peaks: list[float] = []
    settle_list: list[float] = []
    per_ep_post_rmse: list[float] = []
    for b in range(B):
        ts = int(t_shock[b].item())
        post_e = err[b, ts:]
        per_ep_post_rmse.append(float(torch.sqrt((post_e ** 2).mean()).item()))
        peaks.append(float(post_e.max().item()))
        if bool(crashed[b].item()):
            settle_list.append(float(T - ts))
        else:
            # Standard settling time: first step k >= 0 after t_shock from which
            # tracking error stays strictly below settle_thresh through end of episode.
            above = torch.nonzero(post_e >= settle_thresh, as_tuple=False)
            if above.numel() == 0:
                settled_at = 0
            else:
                last_above = int(above[-1].item())
                settled_at = last_above + 1
            settle_list.append(float(settled_at))

    post_alive = post_mask & alive
    if post_alive.any():
        torque_mse_post = float(((u[post_alive] - u_oracle[post_alive]) ** 2).mean().item())
        post_shock_rmse_alive = float(torch.sqrt((err[post_alive] ** 2).mean()).item())
    else:
        torque_mse_post = float(((u[post_mask] - u_oracle[post_mask]) ** 2).mean().item())
        post_shock_rmse_alive = post_rmse

    median_post_rmse = float(statistics.median(per_ep_post_rmse)) if per_ep_post_rmse else post_rmse
    n_crashed = int(crashed.sum().item())

    return {
        "pre_shock_rmse": pre_rmse,
        "post_shock_rmse": post_rmse,
        "post_shock_rmse_alive": post_shock_rmse_alive,
        "median_post_rmse": median_post_rmse,
        "peak_overshoot": float(sum(peaks) / max(1, B)),
        "settling_steps": float(sum(settle_list) / max(1, B)),
        "crash_rate": float(crashed.float().mean().item()),
        "n_crashed": n_crashed,
        "torque_mse_post": torque_mse_post,
    }


def evaluate_closed_loop_controller(
    controller: Any,
    env: CLArm2LinkEnv | CLQuad2DEnv,
    n_episodes: int = 64,
    seed: int = 9901,
) -> dict[str, float | int]:
    """Evaluate a closed-loop controller over ``n_episodes`` randomized shock episodes."""
    ep = env.sample_episodes(n_episodes, seed=seed)
    rollout = _run_closed_loop_batch(controller, env, ep)
    return _compute_metrics_from_rollout(rollout, ep["t_shock"])


def export_demo_trajectories(
    controllers_dict: Mapping[str, Any],
    env: CLArm2LinkEnv | CLQuad2DEnv,
    seed: int = 9999,
    n_episodes: int = 2,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Export compact JSON of ``n_episodes`` (default 2) representative shock episodes
    for HTML5 Canvas/SVG visualization.
    """
    ep = env.sample_episodes(n_episodes, seed=seed)
    rollouts = {name: _run_closed_loop_batch(ctrl, env, ep) for name, ctrl in controllers_dict.items()}

    episodes_out: list[dict[str, Any]] = []
    for b in range(n_episodes):
        pre_p, post_p = env.demo_params_summary(ep, b)
        ctrls_out: dict[str, Any] = {}
        for name, ro in rollouts.items():
            sub_ro = {k: v[b : b + 1] for k, v in ro.items()}
            m = _compute_metrics_from_rollout(sub_ro, ep["t_shock"][b : b + 1])
            ctrls_out[name] = {
                "states": env.demo_state_slice(ro["states"][b]),
                "err": [round(float(v), 3) for v in ro["err"][b].tolist()],
                "crashed": bool(ro["crashed"][b].item()),
                "metrics": {k: round(float(v), 4) for k, v in m.items()},
            }
        episodes_out.append(
            {
                "episode_idx": b,
                "t_shock": int(ep["t_shock"][b].item()),
                "params_pre": pre_p,
                "params_post": post_p,
                "target": env.demo_target_dict(ep, b),
                "controllers": ctrls_out,
            }
        )

    payload: dict[str, Any] = {
        "env_name": env.name,
        "dt_ctrl": env.dt_ctrl,
        "T": env.T,
        "episodes": episodes_out,
    }
    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, separators=(",", ":")))
    return payload
