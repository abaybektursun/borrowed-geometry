"""Zero-leakage physics & robotics in-context dynamics tasks (Experiment 7).

All internal ODE/RK4 integration and analytical mechanics run strictly in
``float64``; tensors are cast to ``float32`` only when constructing ``TaskBatch``.
All episode normalization uses an independent 256-point auxiliary rollout drawn
from the same episode parameters so zero future-token leakage exists.

Tasks (unified paired ``T = 2*L + 1`` layout, ``loss_kind = "mse"``):
  - ``PlanarArm2LinkTask`` (``P1-ID``): 2-link planar robotic arm online inverse
    dynamics with a mid-episode payload jump at ``s_pick = L // 2``
    (``d = 8, m = 2, input_dim = 13, output_dim = 2``).
  - ``HaarLorenz63Task`` (``P2``): Haar-rotated chaotic Lorenz-63 vector field
    identification (``d = 3, m = 3, input_dim = 9, output_dim = 3``).
  - ``DoublePendulumTask`` (``P3``): Randomized chaotic double pendulum
    Euler-Lagrange acceleration identification
    (``d = 6, m = 2, input_dim = 11, output_dim = 2``).

Closed-loop simulators & baselines:
  - ``planar_arm_inverse_torque`` & ``planar_arm_forward_accel``
  - ``run_planar_arm_closed_loop`` (``P1-CL`` figure-8 tracking with payload jump)
  - ``run_lorenz_closed_loop_rollout`` (``P2`` free-running chaotic attractor rollout)
  - ``double_pendulum_accel`` & ``double_pendulum_energy``
  - ``evaluate_physics_baselines`` (strictly causal baselines + analytical oracle)
"""
from __future__ import annotations

import math
from typing import Any, Callable, Mapping

import numpy as np
import torch
from torch import Tensor

from .tasks import TaskBatch, _sample_haar_orthogonal


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _pack_paired_sequence(xs: Tensor, ys: Tensor) -> TaskBatch:
    """Pack ``xs [B, L, d]`` and ``ys [B, L, m]`` into the unified ``T = 2L + 1`` layout.

    Layout (``input_dim = d + m + 3``, ``output_dim = m``):
      - ``t = 0``      : ``[0_d, 0_m, 0, 0, 1]``  (anchor/sink token, ``mask = 0``)
      - ``t = 2s + 1`` : ``[x_s, 0_m, 1, 0, 0]``  (query token, ``mask = 1``, ``target = y_s``)
      - ``t = 2s + 2`` : ``[0_d, y_s, 0, 1, 0]``  (feedback token, ``mask = 0``)
    """
    bsz, length, d = xs.shape
    m = ys.shape[-1]
    input_dim = d + m + 3
    T = 2 * length + 1

    x = torch.zeros(bsz, T, input_dim, dtype=torch.float32)
    y = torch.zeros(bsz, T, m, dtype=torch.float32)
    mask = torch.zeros(bsz, T, dtype=torch.float32)

    xs_f32 = xs.to(dtype=torch.float32)
    ys_f32 = ys.to(dtype=torch.float32)

    x[:, 0, d + m + 2] = 1.0
    x[:, 1 : 2 * length + 1 : 2, :d] = xs_f32
    x[:, 1 : 2 * length + 1 : 2, d + m] = 1.0
    x[:, 2 : 2 * length + 2 : 2, d : d + m] = ys_f32
    x[:, 2 : 2 * length + 2 : 2, d + m + 1] = 1.0

    y[:, 1 : 2 * length + 1 : 2, :] = ys_f32
    mask[:, 1 : 2 * length + 1 : 2] = 1.0

    return TaskBatch(inputs=x, targets=y, mask=mask, length=length)


def _sample_haar_orthogonal_f64(
    batch_size: int,
    d: int,
    gen: torch.Generator,
) -> Tensor:
    """Sample ``[B, d, d]`` Mezzadri sign-corrected Haar-orthogonal matrices in ``float64``."""
    z = torch.randn(batch_size, d, d, generator=gen, dtype=torch.float64)
    q, r = torch.linalg.qr(z)
    diag = torch.diagonal(r, dim1=-2, dim2=-1)
    sign = torch.where(diag >= 0, torch.ones_like(diag), -torch.ones_like(diag))
    return q * sign.unsqueeze(-2)


def _unpack_paired_sequence(batch: TaskBatch, d: int, m: int) -> tuple[Tensor, Tensor]:
    """Extract ``(xs [B, L, d], ys [B, L, m])`` in ``float64`` from a paired ``TaskBatch``."""
    length = batch.length
    xs = batch.inputs[:, 1 : 2 * length + 1 : 2, :d].to(dtype=torch.float64)
    ys = batch.targets[:, 1 : 2 * length + 1 : 2, :m].to(dtype=torch.float64)
    return xs, ys


def _uniform_f64(
    shape: tuple[int, ...],
    low: float,
    high: float,
    gen: torch.Generator,
) -> Tensor:
    return low + (high - low) * torch.rand(shape, generator=gen, dtype=torch.float64)


def _as_f64_tensor(val: Any) -> Tensor:
    if isinstance(val, Tensor):
        return val.to(dtype=torch.float64)
    return torch.as_tensor(val, dtype=torch.float64)


# ---------------------------------------------------------------------------
# P1: 2-Link Planar Robotic Arm (Exact Lagrangian Mechanics)
# ---------------------------------------------------------------------------

def _extract_arm_params(params: Mapping[str, Any]) -> tuple[Tensor, ...]:
    m1 = _as_f64_tensor(params["m1"])
    m2 = _as_f64_tensor(params["m2"])
    l1 = _as_f64_tensor(params["l1"])
    l2 = _as_f64_tensor(params["l2"])
    b1 = _as_f64_tensor(params["b1"])
    b2 = _as_f64_tensor(params["b2"])
    phi0 = _as_f64_tensor(params.get("phi0", 0.0))
    m_p = _as_f64_tensor(params.get("m_p", 0.0))
    g = _as_f64_tensor(params.get("g", 9.81))
    return m1, m2, l1, l2, b1, b2, phi0, m_p, g


def _arm_dynamics_terms(
    q: Tensor,
    dq: Tensor,
    params: Mapping[str, Any],
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Compute M11, M12, M22, C1, C2, g1_damp1, g2_damp2 in float64."""
    m1, m2, l1, l2, b1, b2, phi0, m_p, g = _extract_arm_params(params)

    c1 = 0.5 * l1
    c2 = 0.5 * l2
    I1 = (1.0 / 12.0) * m1 * (l1 ** 2)
    I2 = (1.0 / 12.0) * m2 * (l2 ** 2)

    alpha = I1 + m1 * (c1 ** 2) + I2 + m2 * (l1 ** 2 + c2 ** 2) + m_p * (l1 ** 2 + l2 ** 2)
    beta = I2 + m2 * (c2 ** 2) + m_p * (l2 ** 2)
    delta = (m2 * c2 + m_p * l2) * l1

    q1 = q[..., 0]
    q2 = q[..., 1]
    dq1 = dq[..., 0]
    dq2 = dq[..., 1]

    cos_q2 = torch.cos(q2)
    sin_q2 = torch.sin(q2)

    M11 = alpha + 2.0 * delta * cos_q2
    M12 = beta + delta * cos_q2
    M22 = beta

    C1 = -delta * sin_q2 * (2.0 * dq1 * dq2 + dq2 ** 2)
    C2 = delta * sin_q2 * (dq1 ** 2)

    cos_q1p = torch.cos(q1 + phi0)
    cos_q12p = torch.cos(q1 + q2 + phi0)
    g2_term = g * (m2 * c2 + m_p * l2) * cos_q12p
    g1_term = g * (m1 * c1 + (m2 + m_p) * l1) * cos_q1p + g2_term

    non_inertial_1 = C1 + g1_term + b1 * dq1
    non_inertial_2 = C2 + g2_term + b2 * dq2
    return M11, M12, M22, non_inertial_1, non_inertial_2, M11 * M22 - M12 * M12, cos_q2


def planar_arm_inverse_torque(
    q: Tensor | np.ndarray,
    dq: Tensor | np.ndarray,
    ddq: Tensor | np.ndarray,
    params: Mapping[str, Any],
) -> Tensor | np.ndarray:
    """Exact inverse dynamics ``tau = M(q) ddq + C(q, dq) dq + g(q) + diag(b1, b2) dq``.

    Accepts ``torch.Tensor`` or ``np.ndarray`` of shape ``(..., 2)`` and returns the
    same container type in ``float64``.
    """
    is_np = isinstance(q, np.ndarray)
    q_t = _as_f64_tensor(q)
    dq_t = _as_f64_tensor(dq)
    ddq_t = _as_f64_tensor(ddq)

    M11, M12, M22, ni1, ni2, _, _ = _arm_dynamics_terms(q_t, dq_t, params)
    tau1 = M11 * ddq_t[..., 0] + M12 * ddq_t[..., 1] + ni1
    tau2 = M12 * ddq_t[..., 0] + M22 * ddq_t[..., 1] + ni2
    tau = torch.stack([tau1, tau2], dim=-1)
    return tau.numpy() if is_np else tau


def planar_arm_forward_accel(
    q: Tensor | np.ndarray,
    dq: Tensor | np.ndarray,
    tau: Tensor | np.ndarray,
    params: Mapping[str, Any],
) -> Tensor | np.ndarray:
    """Exact forward dynamics ``ddq = M(q)^{-1} (tau - C(q, dq) dq - g(q) - diag(b1, b2) dq)``.

    Accepts ``torch.Tensor`` or ``np.ndarray`` of shape ``(..., 2)`` and returns the
    same container type in ``float64``.
    """
    is_np = isinstance(q, np.ndarray)
    q_t = _as_f64_tensor(q)
    dq_t = _as_f64_tensor(dq)
    tau_t = _as_f64_tensor(tau)

    M11, M12, M22, ni1, ni2, det, _ = _arm_dynamics_terms(q_t, dq_t, params)
    rhs1 = tau_t[..., 0] - ni1
    rhs2 = tau_t[..., 1] - ni2
    ddq1 = (M22 * rhs1 - M12 * rhs2) / det
    ddq2 = (-M12 * rhs1 + M11 * rhs2) / det
    ddq = torch.stack([ddq1, ddq2], dim=-1)
    return ddq.numpy() if is_np else ddq


def _sample_arm_excitation_params(
    batch_size: int,
    gen: torch.Generator,
) -> tuple[Tensor, Tensor]:
    """Sample per-episode 3-sinusoid excitation spectrum ``(omegas, amps)`` in ``float64``.

    Frequencies ``f in [0.4, 1.4] Hz``, amplitudes covering ``[-pi, pi]``.
    """
    n_harm = 3
    freqs = _uniform_f64((batch_size, 1, 2, n_harm), 0.4, 1.4, gen)
    omegas = 2.0 * math.pi * freqs
    raw_amps = _uniform_f64((batch_size, 1, 2, n_harm), 0.25, 1.0, gen)
    target_sum = _uniform_f64((batch_size, 1, 2, 1), 1.6, math.pi, gen)
    amps = raw_amps * (target_sum / raw_amps.sum(dim=-1, keepdim=True))
    return omegas, amps


def _eval_arm_excitation(
    omegas: Tensor,
    amps: Tensor,
    length: int,
    dt_obs: float,
    gen: torch.Generator,
) -> tuple[Tensor, Tensor, Tensor]:
    """Evaluate 3-sinusoid excitation with fresh random phases and exact ``(q, dq, ddq)``."""
    bsz, _, _, n_harm = omegas.shape
    phases = _uniform_f64((bsz, 1, 2, n_harm), -math.pi, math.pi, gen)

    t = (torch.arange(length, dtype=torch.float64) * dt_obs).view(1, length, 1, 1)
    arg = omegas * t + phases
    sin_arg = torch.sin(arg)
    cos_arg = torch.cos(arg)

    q = (amps * sin_arg).sum(dim=-1)
    dq = (amps * omegas * cos_arg).sum(dim=-1)
    ddq = -(amps * (omegas ** 2) * sin_arg).sum(dim=-1)
    return q, dq, ddq


def _arm_features_from_kinematics(q: Tensor, dq: Tensor, ddq: Tensor) -> Tensor:
    """Map ``(q, dq, ddq)`` to 8D features ``[cos q1, sin q1, cos q2, sin q2, dq/2.5, ddq/6.0]``."""
    return torch.stack(
        [
            torch.cos(q[..., 0]),
            torch.sin(q[..., 0]),
            torch.cos(q[..., 1]),
            torch.sin(q[..., 1]),
            dq[..., 0] / 2.5,
            dq[..., 1] / 2.5,
            ddq[..., 0] / 6.0,
            ddq[..., 1] / 6.0,
        ],
        dim=-1,
    )


class PlanarArm2LinkTask:
    """``P1-ID``: 2-Link Planar Arm Online Inverse Dynamics with Mid-Episode Payload Jump.

    Per-episode randomization:
      - ``m1, m2 ~ U[0.5, 2.0]``, ``l1, l2 ~ U[0.5, 1.2]``, ``b1, b2 ~ U[0.05, 0.30]``,
        ``phi0 ~ U[-pi, pi]``.
      - Mid-episode payload jump at ``s_pick = L // 2``: ``m_p: 0.0 -> U[1.5, 4.0] kg``.

    Unified paired ``T = 2L + 1`` layout (``d = 8, m = 2, input_dim = 13, output_dim = 2``).
    """

    def __init__(
        self,
        dt_obs: float = 0.25,
        noise_std: float = 0.05,
        aux_points: int = 256,
    ):
        if dt_obs <= 0.0:
            raise ValueError(f"dt_obs must be > 0, got {dt_obs}")
        if noise_std < 0.0:
            raise ValueError(f"noise_std must be >= 0, got {noise_std}")
        self.dt_obs = float(dt_obs)
        self.noise_std = float(noise_std)
        self.aux_points = int(aux_points)
        self.d = 8
        self.m = 2
        self.input_dim = self.d + self.m + 3  # 13
        self.output_dim = self.m              # 2
        self.loss_kind = "mse"

    def position_blocks(self, length: int) -> list[list[int]]:
        return [[0]] + [[2 * i + 1, 2 * i + 2] for i in range(length)]

    def sample_with_latents(
        self,
        batch_size: int,
        length: int,
        seed: int,
    ) -> tuple[TaskBatch, dict[str, Tensor]]:
        if length < 2:
            raise ValueError(f"PlanarArm2LinkTask requires length >= 2, got {length}")
        gen = torch.Generator().manual_seed(seed)

        m1 = _uniform_f64((batch_size, 1), 0.5, 2.0, gen)
        m2 = _uniform_f64((batch_size, 1), 0.5, 2.0, gen)
        l1 = _uniform_f64((batch_size, 1), 0.5, 1.2, gen)
        l2 = _uniform_f64((batch_size, 1), 0.5, 1.2, gen)
        b1 = _uniform_f64((batch_size, 1), 0.05, 0.30, gen)
        b2 = _uniform_f64((batch_size, 1), 0.05, 0.30, gen)
        phi0 = _uniform_f64((batch_size, 1), -math.pi, math.pi, gen)
        m_p_post = _uniform_f64((batch_size, 1), 1.5, 4.0, gen)

        # Independent 256-point auxiliary rollout for zero-leakage normalization.
        omegas, amps = _sample_arm_excitation_params(batch_size, gen)
        aux_half = self.aux_points // 2
        q_aux, dq_aux, ddq_aux = _eval_arm_excitation(
            omegas, amps, self.aux_points, self.dt_obs, gen
        )
        m_p_aux = torch.zeros(batch_size, self.aux_points, dtype=torch.float64)
        m_p_aux[:, aux_half:] = m_p_post
        tau_aux = planar_arm_inverse_torque(
            q_aux,
            dq_aux,
            ddq_aux,
            {
                "m1": m1,
                "m2": m2,
                "l1": l1,
                "l2": l2,
                "b1": b1,
                "b2": b2,
                "phi0": phi0,
                "m_p": m_p_aux,
            },
        )
        assert isinstance(tau_aux, Tensor)
        sigma_ref = torch.sqrt((tau_aux ** 2).mean(dim=1, keepdim=True)).clamp_min(1e-4)

        # Observed episode trajectory (independent phases, zero leakage).
        s_pick = length // 2
        q, dq, ddq = _eval_arm_excitation(omegas, amps, length, self.dt_obs, gen)
        m_p_seq = torch.zeros(batch_size, length, dtype=torch.float64)
        m_p_seq[:, s_pick:] = m_p_post
        tau = planar_arm_inverse_torque(
            q,
            dq,
            ddq,
            {
                "m1": m1,
                "m2": m2,
                "l1": l1,
                "l2": l2,
                "b1": b1,
                "b2": b2,
                "phi0": phi0,
                "m_p": m_p_seq,
            },
        )
        assert isinstance(tau, Tensor)

        xs = _arm_features_from_kinematics(q, dq, ddq)
        y_clean = tau / sigma_ref
        eps = torch.randn(batch_size, length, self.m, generator=gen, dtype=torch.float64) * self.noise_std
        ys = y_clean + eps

        batch = _pack_paired_sequence(xs, ys)
        latents = {
            "y_clean": y_clean.to(dtype=torch.float32),
            "m1": m1.squeeze(-1),
            "m2": m2.squeeze(-1),
            "l1": l1.squeeze(-1),
            "l2": l2.squeeze(-1),
            "b1": b1.squeeze(-1),
            "b2": b2.squeeze(-1),
            "phi0": phi0.squeeze(-1),
            "m_p_post": m_p_post.squeeze(-1),
            "s_pick": torch.full((batch_size,), s_pick, dtype=torch.long),
            "sigma_ref": sigma_ref.squeeze(1),
        }
        return batch, latents

    def sample(self, batch_size: int, length: int, seed: int) -> TaskBatch:
        return self.sample_with_latents(batch_size=batch_size, length=length, seed=seed)[0]


def _planar_arm_figure8(t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Desired figure-8 joint trajectory and exact analytical derivatives."""
    q_des = np.array([0.7 * math.sin(1.2 * t), 0.9 * math.sin(2.4 * t)], dtype=np.float64)
    dq_des = np.array([0.7 * 1.2 * math.cos(1.2 * t), 0.9 * 2.4 * math.cos(2.4 * t)], dtype=np.float64)
    ddq_des = np.array(
        [-0.7 * (1.2 ** 2) * math.sin(1.2 * t), -0.9 * (2.4 ** 2) * math.sin(2.4 * t)],
        dtype=np.float64,
    )
    return q_des, dq_des, ddq_des


def _planar_arm_ee(q: np.ndarray, l1: float, l2: float, phi0: float = 0.0) -> np.ndarray:
    """Forward kinematics end-effector ``(x, y)`` position."""
    q1 = q[..., 0]
    q2 = q[..., 1]
    x = l1 * np.cos(q1 + phi0) + l2 * np.cos(q1 + q2 + phi0)
    y = l1 * np.sin(q1 + phi0) + l2 * np.sin(q1 + q2 + phi0)
    return np.stack([x, y], axis=-1)


def run_planar_arm_closed_loop(
    predict_torque_fn: Callable[
        [np.ndarray, np.ndarray, np.ndarray, list[dict[str, np.ndarray]]],
        np.ndarray,
    ]
    | None = None,
    *,
    dt_sim: float = 0.005,
    dt_ctx: float = 0.125,
    t_sim: float = 12.0,
    t_pick: float = 6.0,
    m_p_post: float = 3.0,
    kp: tuple[float, float] = (25.0, 15.0),
    kd: tuple[float, float] = (10.0, 6.0),
    ff_clip: float = 80.0,
    ff_stride: int = 1,
) -> dict[str, Any]:
    """``P1-CL``: Closed-loop ``float64`` RK4 figure-8 tracking demo with payload jump.

    Fixed physical plant:
      ``phi0 = 0, m1 = 1.0, m2 = 1.0, l1 = 0.8, l2 = 0.8, b1 = b2 = 0.15``,
      ``m_p: 0.0 -> 3.0 kg`` at ``t_pick = 6.0 s`` over ``t_sim = 12.0 s``.

    Returns exact ``T = 96`` frame arrays (``dt_ctx = 0.125 s``, ``t_shift = 48``):
      ``q_true``, ``q_actual``, ``ee_err``, ``torque_mse_post``, ``rmse_pre``, ``rmse_post``
      plus auxiliary diagnostic arrays ``t_frames``, ``t_shift``, ``ee_true``, ``ee_actual``,
      ``tau_ff``, ``tau_true``.
    """
    base_params: dict[str, float] = {
        "m1": 1.0,
        "m2": 1.0,
        "l1": 0.8,
        "l2": 0.8,
        "b1": 0.15,
        "b2": 0.15,
        "phi0": 0.0,
        "g": 9.81,
    }
    kp_arr = np.array(kp, dtype=np.float64)
    kd_arr = np.array(kd, dtype=np.float64)

    n_frames = int(round(t_sim / dt_ctx))
    steps_per_frame = int(round(dt_ctx / dt_sim))
    t_shift = int(round(t_pick / dt_ctx))
    if ff_stride < 1:
        raise ValueError(f"ff_stride must be >= 1, got {ff_stride}")

    q, dq, _ = _planar_arm_figure8(0.0)
    q = q.copy()
    dq = dq.copy()

    history: list[dict[str, np.ndarray]] = []
    q_true_frames = np.zeros((n_frames, 2), dtype=np.float64)
    q_actual_frames = np.zeros((n_frames, 2), dtype=np.float64)
    tau_ff_frames = np.zeros((n_frames, 2), dtype=np.float64)
    tau_true_frames = np.zeros((n_frames, 2), dtype=np.float64)
    t_frames = np.zeros(n_frames, dtype=np.float64)

    tau_ff_cached = np.zeros(2, dtype=np.float64)
    global_step = 0

    for frame_idx in range(n_frames):
        t_frame = frame_idx * dt_ctx
        t_frames[frame_idx] = t_frame
        q_des_f, dq_des_f, ddq_des_f = _planar_arm_figure8(t_frame)
        q_true_frames[frame_idx] = q_des_f
        q_actual_frames[frame_idx] = q

        m_p_now = m_p_post if t_frame >= t_pick - 1e-12 else 0.0
        params_f = {**base_params, "m_p": m_p_now}
        tau_true_f = planar_arm_inverse_torque(q, dq, ddq_des_f, params_f)
        assert isinstance(tau_true_f, np.ndarray)
        tau_true_frames[frame_idx] = tau_true_f

        if predict_torque_fn is not None:
            tau_ff_now = np.asarray(
                predict_torque_fn(q.copy(), dq.copy(), ddq_des_f.copy(), history),
                dtype=np.float64,
            ).reshape(2)
            tau_ff_cached = np.clip(tau_ff_now, -ff_clip, ff_clip)
        else:
            tau_ff_cached = np.zeros(2, dtype=np.float64)
        tau_ff_frames[frame_idx] = tau_ff_cached

        # Advance steps_per_frame RK4 substeps (dt_sim = 0.005 s)
        for sub in range(steps_per_frame):
            t_cur = t_frame + sub * dt_sim
            m_p_cur = m_p_post if t_cur >= t_pick - 1e-12 else 0.0
            params_cur = {**base_params, "m_p": m_p_cur}
            q_des, dq_des, ddq_des = _planar_arm_figure8(t_cur)

            if sub > 0 and predict_torque_fn is not None and (global_step % ff_stride == 0):
                tau_ff_now = np.asarray(
                    predict_torque_fn(q.copy(), dq.copy(), ddq_des.copy(), history),
                    dtype=np.float64,
                ).reshape(2)
                tau_ff_cached = np.clip(tau_ff_now, -ff_clip, ff_clip)

            tau_pd = kp_arr * (q_des - q) + kd_arr * (dq_des - dq)
            tau_applied = tau_pd + tau_ff_cached

            if sub == 0:
                ddq_obs = planar_arm_forward_accel(q, dq, tau_applied, params_cur)
                assert isinstance(ddq_obs, np.ndarray)
                history.append(
                    {
                        "t": np.array(t_cur, dtype=np.float64),
                        "q": q.copy(),
                        "dq": dq.copy(),
                        "ddq_obs": ddq_obs.copy(),
                        "tau_applied": tau_applied.copy(),
                    }
                )

            def _rhs(state_q: np.ndarray, state_dq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
                acc = planar_arm_forward_accel(state_q, state_dq, tau_applied, params_cur)
                assert isinstance(acc, np.ndarray)
                return state_dq, acc

            k1_q, k1_dq = _rhs(q, dq)
            k2_q, k2_dq = _rhs(q + 0.5 * dt_sim * k1_q, dq + 0.5 * dt_sim * k1_dq)
            k3_q, k3_dq = _rhs(q + 0.5 * dt_sim * k2_q, dq + 0.5 * dt_sim * k2_dq)
            k4_q, k4_dq = _rhs(q + dt_sim * k3_q, dq + dt_sim * k3_dq)

            q = q + (dt_sim / 6.0) * (k1_q + 2.0 * k2_q + 2.0 * k3_q + k4_q)
            dq = dq + (dt_sim / 6.0) * (k1_dq + 2.0 * k2_dq + 2.0 * k3_dq + k4_dq)
            global_step += 1

    ee_true = _planar_arm_ee(q_true_frames, base_params["l1"], base_params["l2"], base_params["phi0"])
    ee_actual = _planar_arm_ee(q_actual_frames, base_params["l1"], base_params["l2"], base_params["phi0"])
    ee_err = np.linalg.norm(ee_actual - ee_true, axis=-1)

    rmse_pre = float(np.sqrt(np.mean(ee_err[:t_shift] ** 2)))
    rmse_post = float(np.sqrt(np.mean(ee_err[t_shift:] ** 2)))
    torque_mse_post = float(np.mean((tau_ff_frames[t_shift:] - tau_true_frames[t_shift:]) ** 2))

    return {
        "q_true": q_true_frames,
        "q_actual": q_actual_frames,
        "ee_err": ee_err,
        "torque_mse_post": torque_mse_post,
        "rmse_pre": rmse_pre,
        "rmse_post": rmse_post,
        "t_frames": t_frames,
        "t_shift": t_shift,
        "ee_true": ee_true,
        "ee_actual": ee_actual,
        "tau_ff": tau_ff_frames,
        "tau_true": tau_true_frames,
    }


# ---------------------------------------------------------------------------
# P2: Haar-Rotated Chaotic Lorenz-63
# ---------------------------------------------------------------------------

def _lorenz63_rhs(state: Tensor, sigma: Tensor, beta: Tensor, rho: Tensor) -> Tensor:
    """Lorenz-63 derivative ``[dx, dy, dz]`` in ``float64``."""
    x = state[..., 0]
    y = state[..., 1]
    z = state[..., 2]
    dx = sigma * (y - x)
    dy = x * (rho - z) - y
    dz = x * y - beta * z
    return torch.stack([dx, dy, dz], dim=-1)


def _lorenz63_rk4_step(
    state: Tensor,
    dt: float,
    sigma: Tensor,
    beta: Tensor,
    rho: Tensor,
) -> Tensor:
    k1 = _lorenz63_rhs(state, sigma, beta, rho)
    k2 = _lorenz63_rhs(state + 0.5 * dt * k1, sigma, beta, rho)
    k3 = _lorenz63_rhs(state + 0.5 * dt * k2, sigma, beta, rho)
    k4 = _lorenz63_rhs(state + dt * k3, sigma, beta, rho)
    return state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def _integrate_lorenz63_trajectory(
    state0: Tensor,
    sigma: Tensor,
    beta: Tensor,
    rho: Tensor,
    n_points: int,
    dt_sim: float,
    t_burn: float,
    dt_obs: float,
) -> tuple[Tensor, Tensor]:
    """Integrate batched Lorenz-63 in ``float64`` RK4, returning ``(states, derivs)``."""
    burn_steps = int(round(t_burn / dt_sim))
    obs_substeps = int(round(dt_obs / dt_sim))
    state = state0.clone()
    for _ in range(burn_steps):
        state = _lorenz63_rk4_step(state, dt_sim, sigma, beta, rho)

    bsz = state.shape[0]
    states = torch.empty(bsz, n_points, 3, dtype=torch.float64, device=state.device)
    derivs = torch.empty(bsz, n_points, 3, dtype=torch.float64, device=state.device)
    for i in range(n_points):
        states[:, i] = state
        derivs[:, i] = _lorenz63_rhs(state, sigma, beta, rho)
        if i + 1 < n_points:
            for _ in range(obs_substeps):
                state = _lorenz63_rk4_step(state, dt_sim, sigma, beta, rho)
    return states, derivs


def _sample_lorenz_init(batch_size: int, gen: torch.Generator) -> Tensor:
    """Sample off-origin initial conditions near the Lorenz-63 attractor."""
    x0 = _uniform_f64((batch_size,), -15.0, 15.0, gen)
    y0 = _uniform_f64((batch_size,), -15.0, 15.0, gen)
    z0 = _uniform_f64((batch_size,), 10.0, 40.0, gen)
    # Keep away from the unstable z-axis invariant manifold (x=y=0)
    near_axis = (x0.abs() < 0.5) & (y0.abs() < 0.5)
    x0 = torch.where(near_axis, x0 + 2.0, x0)
    return torch.stack([x0, y0, z0], dim=-1)


class HaarLorenz63Task:
    """``P2``: Haar-Rotated Chaotic Lorenz-63 Vector Field Identification.

    Strictly chaotic parameter box:
      ``sigma ~ U[9.5, 13.5]``, ``beta ~ U[2.0, 3.0]``, ``rho ~ U[28.0, 42.0]``.
    ``float64`` RK4 at ``dt_sim = 0.005``, burn-in ``t_burn = 5.0``, observation
    stride ``dt_obs = 0.25`` (50 substeps). Independent 256-point auxiliary
    trajectory for ``(mu_x, sigma_x, sigma_dx)`` and fresh ``Q ~ Haar(O(3))``.

    Unified paired ``T = 2L + 1`` layout (``d = 3, m = 3, input_dim = 9, output_dim = 3``).
    """

    def __init__(
        self,
        dt_sim: float = 0.005,
        t_burn: float = 5.0,
        dt_obs: float = 0.25,
        noise_std: float = 0.05,
        aux_points: int = 256,
        pool_size: int = 0,
        pool_length: int = 64,
        pool_seed: int = 999991,
        pool_device: str | None = None,
    ):
        self.dt_sim = float(dt_sim)
        self.t_burn = float(t_burn)
        self.dt_obs = float(dt_obs)
        self.noise_std = float(noise_std)
        self.aux_points = int(aux_points)
        self.pool_size = int(pool_size)
        self.pool_length = int(pool_length)
        self.pool_seed = int(pool_seed)
        self.pool_device = pool_device
        self._pool: tuple[Tensor, Tensor] | None = None
        self.d = 3
        self.m = 3
        self.input_dim = self.d + self.m + 3  # 9
        self.output_dim = self.m              # 3
        self.loss_kind = "mse"

    def _ensure_pool(self) -> tuple[Tensor, Tensor]:
        if self._pool is not None:
            return self._pool
        dev = torch.device(self.pool_device if self.pool_device else ("cuda" if torch.cuda.is_available() else "cpu"))
        gen = torch.Generator().manual_seed(self.pool_seed)
        n = self.pool_size
        sigma = _uniform_f64((n,), 9.5, 13.5, gen).to(dev)
        beta = _uniform_f64((n,), 2.0, 3.0, gen).to(dev)
        rho = _uniform_f64((n,), 28.0, 42.0, gen).to(dev)
        x0_aux = _sample_lorenz_init(n, gen).to(dev)
        states_aux, derivs_aux = _integrate_lorenz63_trajectory(
            x0_aux, sigma, beta, rho, self.aux_points, self.dt_sim, self.t_burn, self.dt_obs
        )
        mu_x = states_aux.mean(dim=1, keepdim=True)
        sigma_x = torch.sqrt(((states_aux - mu_x) ** 2).mean(dim=(1, 2), keepdim=True)).clamp_min(1e-4)
        sigma_dx = torch.sqrt((derivs_aux ** 2).mean(dim=(1, 2), keepdim=True)).clamp_min(1e-4)
        x0_main = _sample_lorenz_init(n, gen).to(dev)
        states, derivs = _integrate_lorenz63_trajectory(
            x0_main, sigma, beta, rho, self.pool_length, self.dt_sim, self.t_burn, self.dt_obs
        )
        s_norm = ((states - mu_x) / sigma_x).cpu()
        d_norm = (derivs / sigma_dx).cpu()
        self._pool = (s_norm, d_norm)
        return self._pool

    def position_blocks(self, length: int) -> list[list[int]]:
        return [[0]] + [[2 * i + 1, 2 * i + 2] for i in range(length)]

    def sample_with_latents(
        self,
        batch_size: int,
        length: int,
        seed: int,
    ) -> tuple[TaskBatch, dict[str, Tensor]]:
        if length < 1:
            raise ValueError(f"HaarLorenz63Task requires length >= 1, got {length}")
        gen = torch.Generator().manual_seed(seed)

        sigma = _uniform_f64((batch_size,), 9.5, 13.5, gen)
        beta = _uniform_f64((batch_size,), 2.0, 3.0, gen)
        rho = _uniform_f64((batch_size,), 28.0, 42.0, gen)
        q_mat = _sample_haar_orthogonal_f64(batch_size, 3, gen)  # [B, 3, 3]

        # Independent 256-point auxiliary rollout for zero-leakage normalization.
        x0_aux = _sample_lorenz_init(batch_size, gen)
        states_aux, derivs_aux = _integrate_lorenz63_trajectory(
            x0_aux,
            sigma,
            beta,
            rho,
            self.aux_points,
            self.dt_sim,
            self.t_burn,
            self.dt_obs,
        )
        mu_x = states_aux.mean(dim=1, keepdim=True)  # [B, 1, 3]
        sigma_x = torch.sqrt(((states_aux - mu_x) ** 2).mean(dim=(1, 2), keepdim=True)).clamp_min(1e-4)
        sigma_dx = torch.sqrt((derivs_aux ** 2).mean(dim=(1, 2), keepdim=True)).clamp_min(1e-4)

        # Independent main trajectory.
        x0_main = _sample_lorenz_init(batch_size, gen)
        states, derivs = _integrate_lorenz63_trajectory(
            x0_main,
            sigma,
            beta,
            rho,
            length,
            self.dt_sim,
            self.t_burn,
            self.dt_obs,
        )

        # Apply Q: x_s = Q (x - mu_x) / sigma_x, y_s = Q dx / sigma_dx + eps
        q_t = q_mat.transpose(-1, -2)
        xs = torch.bmm((states - mu_x) / sigma_x, q_t)
        y_clean = torch.bmm(derivs / sigma_dx, q_t)
        eps = torch.randn(batch_size, length, 3, generator=gen, dtype=torch.float64) * self.noise_std
        ys = y_clean + eps

        batch = _pack_paired_sequence(xs, ys)
        latents = {
            "y_clean": y_clean.to(dtype=torch.float32),
            "sigma": sigma,
            "beta": beta,
            "rho": rho,
            "Q": q_mat,
            "mu_x": mu_x.squeeze(1),
            "sigma_x": sigma_x.squeeze(-1).squeeze(-1),
            "sigma_dx": sigma_dx.squeeze(-1).squeeze(-1),
        }
        return batch, latents

    def sample(self, batch_size: int, length: int, seed: int) -> TaskBatch:
        if self.pool_size > 0 and length <= self.pool_length:
            s_pool, d_pool = self._ensure_pool()
            gen = torch.Generator().manual_seed(seed)
            idx = torch.randint(0, self.pool_size, (batch_size,), generator=gen)
            max_off = self.pool_length - length
            if max_off > 0:
                offs = torch.randint(0, max_off + 1, (batch_size,), generator=gen)
                s_sel = torch.stack([s_pool[int(i), int(o) : int(o) + length] for i, o in zip(idx, offs)], dim=0)
                d_sel = torch.stack([d_pool[int(i), int(o) : int(o) + length] for i, o in zip(idx, offs)], dim=0)
            else:
                s_sel = s_pool[idx, :length]
                d_sel = d_pool[idx, :length]
            q_mat = _sample_haar_orthogonal_f64(batch_size, 3, gen)
            q_t = q_mat.transpose(-1, -2)
            xs = torch.bmm(s_sel, q_t)
            y_clean = torch.bmm(d_sel, q_t)
            eps = torch.randn(batch_size, length, 3, generator=gen, dtype=torch.float64) * self.noise_std
            return _pack_paired_sequence(xs, y_clean + eps)
        return self.sample_with_latents(batch_size=batch_size, length=length, seed=seed)[0]


def run_lorenz_closed_loop_rollout(
    predict_deriv_fn: Callable[[np.ndarray, list[tuple[np.ndarray, np.ndarray]]], np.ndarray] | None = None,
    *,
    sigma: float = 10.0,
    beta: float = 8.0 / 3.0,
    rho: float = 28.0,
    seed: int = 0,
    n_context: int = 64,
    n_frames: int = 96,
    dt_sim: float = 0.005,
    dt_obs: float = 0.25,
    dt_frame: float = 0.05,
    t_burn: float = 5.0,
    noise_std: float = 0.05,
    rotate: bool = True,
    lyapunov_exp: float = 0.9056,
    vpt_threshold: float = 0.4,
) -> dict[str, Any]:
    """Closed-loop free-running Lorenz-63 attractor rollout returning ``T = 96`` frames.

    ``predict_deriv_fn(x_norm, history)`` receives the normalized (and optionally
    Haar-rotated) state ``x_norm`` of shape ``(3,)`` and the causal context list of
    ``(x_k, y_k)`` pairs, and returns the predicted normalized derivative ``y_hat (3,)``.

    Returns:
      ``xz_true`` (``[96, 2]``), ``xz_pred`` (``[96, 2]``), ``err`` (``[96]``),
      ``vpt_lyapunov`` (``float``), ``diverged`` (``bool``), plus ``t_frames``,
      ``xyz_true``, ``xyz_pred``, ``Q``, ``mu_x``, ``sigma_x``, ``sigma_dx``.
    """
    gen = torch.Generator().manual_seed(seed)
    sigma_t = torch.tensor([sigma], dtype=torch.float64)
    beta_t = torch.tensor([beta], dtype=torch.float64)
    rho_t = torch.tensor([rho], dtype=torch.float64)

    q_mat = _sample_haar_orthogonal_f64(1, 3, gen)[0].numpy() if rotate else np.eye(3, dtype=np.float64)

    # Independent 256-point aux rollout for normalization
    x0_aux = _sample_lorenz_init(1, gen)
    states_aux, derivs_aux = _integrate_lorenz63_trajectory(
        x0_aux, sigma_t, beta_t, rho_t, 256, dt_sim, t_burn, dt_obs
    )
    mu_x = states_aux[0].mean(dim=0).numpy()
    sigma_x = float(torch.sqrt(((states_aux[0] - states_aux[0].mean(dim=0)) ** 2).mean()).clamp_min(1e-4))
    sigma_dx = float(torch.sqrt((derivs_aux[0] ** 2).mean()).clamp_min(1e-4))

    # Context trajectory
    x0_ctx = _sample_lorenz_init(1, gen)
    states_ctx, derivs_ctx = _integrate_lorenz63_trajectory(
        x0_ctx, sigma_t, beta_t, rho_t, n_context, dt_sim, t_burn, dt_obs
    )
    eps_ctx = (torch.randn(n_context, 3, generator=gen, dtype=torch.float64) * noise_std).numpy()
    history: list[tuple[np.ndarray, np.ndarray]] = []
    for k in range(n_context):
        xk = q_mat @ ((states_ctx[0, k].numpy() - mu_x) / sigma_x)
        yk = q_mat @ (derivs_ctx[0, k].numpy() / sigma_dx) + eps_ctx[k]
        history.append((xk, yk))

    # Free-running rollout from final context state
    x_true = states_ctx[0, -1].numpy().copy()
    x_pred = x_true.copy()

    substeps_per_frame = int(round(dt_frame / dt_sim))
    xyz_true = np.zeros((n_frames, 3), dtype=np.float64)
    xyz_pred = np.zeros((n_frames, 3), dtype=np.float64)
    t_frames = np.arange(n_frames, dtype=np.float64) * dt_frame

    def _true_rhs(s: np.ndarray) -> np.ndarray:
        return np.array(
            [sigma * (s[1] - s[0]), s[0] * (rho - s[2]) - s[1], s[0] * s[1] - beta * s[2]],
            dtype=np.float64,
        )

    def _pred_rhs(s: np.ndarray) -> np.ndarray:
        if predict_deriv_fn is None:
            return np.zeros(3, dtype=np.float64)
        x_norm = q_mat @ ((s - mu_x) / sigma_x)
        y_hat = np.asarray(predict_deriv_fn(x_norm, history), dtype=np.float64).reshape(3)
        return (q_mat.T @ y_hat) * sigma_dx

    diverged = False
    max_radius = 10.0 * math.sqrt(3.0) * sigma_x

    for f_idx in range(n_frames):
        xyz_true[f_idx] = x_true
        xyz_pred[f_idx] = x_pred
        if f_idx + 1 < n_frames:
            for _ in range(substeps_per_frame):
                # True RK4 step
                k1 = _true_rhs(x_true)
                k2 = _true_rhs(x_true + 0.5 * dt_sim * k1)
                k3 = _true_rhs(x_true + 0.5 * dt_sim * k2)
                k4 = _true_rhs(x_true + dt_sim * k3)
                x_true = x_true + (dt_sim / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

                # Predicted RK4 step
                if not diverged:
                    p1 = _pred_rhs(x_pred)
                    p2 = _pred_rhs(x_pred + 0.5 * dt_sim * p1)
                    p3 = _pred_rhs(x_pred + 0.5 * dt_sim * p2)
                    p4 = _pred_rhs(x_pred + dt_sim * p3)
                    x_next = x_pred + (dt_sim / 6.0) * (p1 + 2.0 * p2 + 2.0 * p3 + p4)
                    if (not np.all(np.isfinite(x_next))) or np.linalg.norm(x_next - mu_x) > max_radius:
                        diverged = True
                    else:
                        x_pred = x_next

    err = np.linalg.norm(xyz_pred - xyz_true, axis=-1) / (math.sqrt(3.0) * sigma_x)
    exceed = np.where(err > vpt_threshold)[0]
    if len(exceed) > 0:
        vpt_time = float(t_frames[int(exceed[0])])
    else:
        vpt_time = float(t_frames[-1])
    vpt_lyapunov = float(vpt_time * lyapunov_exp)

    return {
        "xz_true": xyz_true[:, [0, 2]],
        "xz_pred": xyz_pred[:, [0, 2]],
        "err": err,
        "vpt_lyapunov": vpt_lyapunov,
        "diverged": diverged,
        "t_frames": t_frames,
        "xyz_true": xyz_true,
        "xyz_pred": xyz_pred,
        "Q": q_mat,
        "mu_x": mu_x,
        "sigma_x": sigma_x,
        "sigma_dx": sigma_dx,
    }


# ---------------------------------------------------------------------------
# P3: Randomized Chaotic Double Pendulum
# ---------------------------------------------------------------------------

def double_pendulum_accel(
    theta: Tensor | np.ndarray,
    dtheta: Tensor | np.ndarray,
    params: Mapping[str, Any],
) -> Tensor | np.ndarray:
    """Exact Euler-Lagrange angular accelerations ``[ddtheta1, ddtheta2]`` in ``float64``."""
    is_np = isinstance(theta, np.ndarray)
    th = _as_f64_tensor(theta)
    dth = _as_f64_tensor(dtheta)

    m1 = _as_f64_tensor(params["m1"])
    m2 = _as_f64_tensor(params["m2"])
    l1 = _as_f64_tensor(params["l1"])
    l2 = _as_f64_tensor(params["l2"])
    g = _as_f64_tensor(params["g"])

    th1 = th[..., 0]
    th2 = th[..., 1]
    w1 = dth[..., 0]
    w2 = dth[..., 1]
    delta = th1 - th2
    sin_d = torch.sin(delta)
    cos_d = torch.cos(delta)
    sin_1 = torch.sin(th1)
    sin_2 = torch.sin(th2)

    m_sum = m1 + m2
    denom = m1 + m2 * (sin_d ** 2)

    dd1 = (
        -m2 * l1 * (w1 ** 2) * sin_d * cos_d
        - m2 * l2 * (w2 ** 2) * sin_d
        + m2 * g * sin_2 * cos_d
        - m_sum * g * sin_1
    ) / (l1 * denom)
    dd2 = (
        m2 * l2 * (w2 ** 2) * sin_d * cos_d
        + m_sum * l1 * (w1 ** 2) * sin_d
        + m_sum * g * (sin_1 * cos_d - sin_2)
    ) / (l2 * denom)
    out = torch.stack([dd1, dd2], dim=-1)
    return out.numpy() if is_np else out


def double_pendulum_energy(
    theta: Tensor | np.ndarray,
    dtheta: Tensor | np.ndarray,
    params: Mapping[str, Any],
) -> Tensor | np.ndarray:
    """Exact total mechanical energy ``E = T + V`` of the double pendulum in ``float64``."""
    is_np = isinstance(theta, np.ndarray)
    th = _as_f64_tensor(theta)
    dth = _as_f64_tensor(dtheta)

    m1 = _as_f64_tensor(params["m1"])
    m2 = _as_f64_tensor(params["m2"])
    l1 = _as_f64_tensor(params["l1"])
    l2 = _as_f64_tensor(params["l2"])
    g = _as_f64_tensor(params["g"])

    th1 = th[..., 0]
    th2 = th[..., 1]
    w1 = dth[..., 0]
    w2 = dth[..., 1]

    T_kin = (
        0.5 * (m1 + m2) * (l1 ** 2) * (w1 ** 2)
        + 0.5 * m2 * (l2 ** 2) * (w2 ** 2)
        + m2 * l1 * l2 * w1 * w2 * torch.cos(th1 - th2)
    )
    V_pot = -(m1 + m2) * g * l1 * torch.cos(th1) - m2 * g * l2 * torch.cos(th2)
    energy = T_kin + V_pot
    return energy.numpy() if is_np else energy


def _dp_rk4_step(
    theta: Tensor,
    dtheta: Tensor,
    dt: float,
    params: Mapping[str, Tensor],
) -> tuple[Tensor, Tensor]:
    k1_th = dtheta
    k1_w = double_pendulum_accel(theta, dtheta, params)
    assert isinstance(k1_w, Tensor)

    k2_th = dtheta + 0.5 * dt * k1_w
    k2_w = double_pendulum_accel(theta + 0.5 * dt * k1_th, k2_th, params)
    assert isinstance(k2_w, Tensor)

    k3_th = dtheta + 0.5 * dt * k2_w
    k3_w = double_pendulum_accel(theta + 0.5 * dt * k2_th, k3_th, params)
    assert isinstance(k3_w, Tensor)

    k4_th = dtheta + dt * k3_w
    k4_w = double_pendulum_accel(theta + dt * k3_th, k4_th, params)
    assert isinstance(k4_w, Tensor)

    theta_next = theta + (dt / 6.0) * (k1_th + 2.0 * k2_th + 2.0 * k3_th + k4_th)
    dtheta_next = dtheta + (dt / 6.0) * (k1_w + 2.0 * k2_w + 2.0 * k3_w + k4_w)
    return theta_next, dtheta_next


def _integrate_double_pendulum(
    theta0: Tensor,
    dtheta0: Tensor,
    params: Mapping[str, Tensor],
    n_points: int,
    dt_sim: float,
    t_burn: float,
    dt_obs: float,
) -> tuple[Tensor, Tensor, Tensor]:
    """Integrate batched double pendulum in ``float64`` RK4."""
    burn_steps = int(round(t_burn / dt_sim))
    obs_substeps = int(round(dt_obs / dt_sim))
    th = theta0.clone()
    w = dtheta0.clone()

    for _ in range(burn_steps):
        th, w = _dp_rk4_step(th, w, dt_sim, params)

    bsz = th.shape[0]
    thetas = torch.empty(bsz, n_points, 2, dtype=torch.float64, device=th.device)
    dthetas = torch.empty(bsz, n_points, 2, dtype=torch.float64, device=th.device)
    ddthetas = torch.empty(bsz, n_points, 2, dtype=torch.float64, device=th.device)

    for i in range(n_points):
        thetas[:, i] = th
        dthetas[:, i] = w
        acc = double_pendulum_accel(th, w, params)
        assert isinstance(acc, Tensor)
        ddthetas[:, i] = acc
        if i + 1 < n_points:
            for _ in range(obs_substeps):
                th, w = _dp_rk4_step(th, w, dt_sim, params)
    return thetas, dthetas, ddthetas


class DoublePendulumTask:
    """``P3``: Randomized Chaotic Double Pendulum Acceleration Identification.

    Per-episode randomization:
      ``m1, m2 ~ U[0.5, 2.0]``, ``l1, l2 ~ U[0.5, 1.5]``, ``g ~ U[6.0, 14.0]``,
      ``theta_i(0) ~ U[pi/2, 3*pi/2]``, ``dtheta_i(0) ~ U[-2, 2]``.
    ``float64`` RK4 at ``dt_sim = 0.002 s``, burn-in ``1.0 s``, observation
    stride ``dt_obs = 0.20 s`` (100 substeps).

    Unified paired ``T = 2L + 1`` layout (``d = 6, m = 2, input_dim = 11, output_dim = 2``).
    """

    def __init__(
        self,
        dt_sim: float = 0.002,
        t_burn: float = 1.0,
        dt_obs: float = 0.20,
        noise_std: float = 0.05,
        aux_points: int = 256,
        winsor_sigma: float = 6.0,
        pool_size: int = 0,
        pool_length: int = 64,
        pool_seed: int = 999993,
        pool_device: str | None = None,
    ):
        self.dt_sim = float(dt_sim)
        self.t_burn = float(t_burn)
        self.dt_obs = float(dt_obs)
        self.noise_std = float(noise_std)
        self.aux_points = int(aux_points)
        self.winsor_sigma = float(winsor_sigma)
        self.pool_size = int(pool_size)
        self.pool_length = int(pool_length)
        self.pool_seed = int(pool_seed)
        self.pool_device = pool_device
        self._pool: tuple[Tensor, Tensor] | None = None
        self.d = 6
        self.m = 2
        self.input_dim = self.d + self.m + 3  # 11
        self.output_dim = self.m              # 2
        self.loss_kind = "mse"

    def _ensure_pool(self) -> tuple[Tensor, Tensor]:
        if self._pool is not None:
            return self._pool
        dev = torch.device(self.pool_device if self.pool_device else ("cuda" if torch.cuda.is_available() else "cpu"))
        gen = torch.Generator().manual_seed(self.pool_seed)
        n = self.pool_size
        params = {
            "m1": _uniform_f64((n,), 0.5, 2.0, gen).to(dev),
            "m2": _uniform_f64((n,), 0.5, 2.0, gen).to(dev),
            "l1": _uniform_f64((n,), 0.5, 1.5, gen).to(dev),
            "l2": _uniform_f64((n,), 0.5, 1.5, gen).to(dev),
            "g": _uniform_f64((n,), 6.0, 14.0, gen).to(dev),
        }
        th0_aux = _uniform_f64((n, 2), 0.5 * math.pi, 1.5 * math.pi, gen).to(dev)
        w0_aux = _uniform_f64((n, 2), -2.0, 2.0, gen).to(dev)
        _, _, dd_aux = _integrate_double_pendulum(
            th0_aux, w0_aux, params, self.aux_points, self.dt_sim, self.t_burn, self.dt_obs
        )
        mu_dd = dd_aux.mean(dim=1, keepdim=True)
        std_dd = dd_aux.std(dim=1, keepdim=True, correction=0).clamp_min(1e-4)
        th0_main = _uniform_f64((n, 2), 0.5 * math.pi, 1.5 * math.pi, gen).to(dev)
        w0_main = _uniform_f64((n, 2), -2.0, 2.0, gen).to(dev)
        thetas, dthetas, ddthetas = _integrate_double_pendulum(
            th0_main, w0_main, params, self.pool_length, self.dt_sim, self.t_burn, self.dt_obs
        )
        xs = torch.stack(
            [
                torch.cos(thetas[..., 0]),
                torch.sin(thetas[..., 0]),
                torch.cos(thetas[..., 1]),
                torch.sin(thetas[..., 1]),
                dthetas[..., 0] / 4.0,
                dthetas[..., 1] / 4.0,
            ],
            dim=-1,
        ).cpu()
        y_clean = ((ddthetas - mu_dd) / std_dd).clamp(-self.winsor_sigma, self.winsor_sigma).cpu()
        self._pool = (xs, y_clean)
        return self._pool

    def position_blocks(self, length: int) -> list[list[int]]:
        return [[0]] + [[2 * i + 1, 2 * i + 2] for i in range(length)]

    def sample_with_latents(
        self,
        batch_size: int,
        length: int,
        seed: int,
    ) -> tuple[TaskBatch, dict[str, Tensor]]:
        if length < 1:
            raise ValueError(f"DoublePendulumTask requires length >= 1, got {length}")
        gen = torch.Generator().manual_seed(seed)

        m1 = _uniform_f64((batch_size,), 0.5, 2.0, gen)
        m2 = _uniform_f64((batch_size,), 0.5, 2.0, gen)
        l1 = _uniform_f64((batch_size,), 0.5, 1.5, gen)
        l2 = _uniform_f64((batch_size,), 0.5, 1.5, gen)
        g = _uniform_f64((batch_size,), 6.0, 14.0, gen)
        params = {"m1": m1, "m2": m2, "l1": l1, "l2": l2, "g": g}

        # Independent 256-point auxiliary rollout for zero-leakage standardization.
        th0_aux = _uniform_f64((batch_size, 2), 0.5 * math.pi, 1.5 * math.pi, gen)
        w0_aux = _uniform_f64((batch_size, 2), -2.0, 2.0, gen)
        _, _, dd_aux = _integrate_double_pendulum(
            th0_aux, w0_aux, params, self.aux_points, self.dt_sim, self.t_burn, self.dt_obs
        )
        mu_dd = dd_aux.mean(dim=1, keepdim=True)  # [B, 1, 2]
        std_dd = dd_aux.std(dim=1, keepdim=True, correction=0).clamp_min(1e-4)

        # Independent main trajectory.
        th0_main = _uniform_f64((batch_size, 2), 0.5 * math.pi, 1.5 * math.pi, gen)
        w0_main = _uniform_f64((batch_size, 2), -2.0, 2.0, gen)
        thetas, dthetas, ddthetas = _integrate_double_pendulum(
            th0_main, w0_main, params, length, self.dt_sim, self.t_burn, self.dt_obs
        )

        xs = torch.stack(
            [
                torch.cos(thetas[..., 0]),
                torch.sin(thetas[..., 0]),
                torch.cos(thetas[..., 1]),
                torch.sin(thetas[..., 1]),
                dthetas[..., 0] / 4.0,
                dthetas[..., 1] / 4.0,
            ],
            dim=-1,
        )
        y_clean = torch.clamp((ddthetas - mu_dd) / std_dd, -self.winsor_sigma, self.winsor_sigma)
        eps = torch.randn(batch_size, length, self.m, generator=gen, dtype=torch.float64) * self.noise_std
        ys = y_clean + eps

        batch = _pack_paired_sequence(xs, ys)
        latents = {
            "y_clean": y_clean.to(dtype=torch.float32),
            "m1": m1,
            "m2": m2,
            "l1": l1,
            "l2": l2,
            "g": g,
            "thetas": thetas,
            "dthetas": dthetas,
            "mu_dd": mu_dd.squeeze(1),
            "std_dd": std_dd.squeeze(1),
        }
        return batch, latents

    def sample(self, batch_size: int, length: int, seed: int) -> TaskBatch:
        if self.pool_size > 0 and length <= self.pool_length:
            x_pool, y_pool = self._ensure_pool()
            gen = torch.Generator().manual_seed(seed)
            idx = torch.randint(0, self.pool_size, (batch_size,), generator=gen)
            max_off = self.pool_length - length
            if max_off > 0:
                offs = torch.randint(0, max_off + 1, (batch_size,), generator=gen)
                xs = torch.stack([x_pool[int(i), int(o) : int(o) + length] for i, o in zip(idx, offs)], dim=0)
                y_clean = torch.stack([y_pool[int(i), int(o) : int(o) + length] for i, o in zip(idx, offs)], dim=0)
            else:
                xs = x_pool[idx, :length]
                y_clean = y_pool[idx, :length]
            eps = torch.randn(batch_size, length, self.m, generator=gen, dtype=torch.float64) * self.noise_std
            return _pack_paired_sequence(xs, y_clean + eps)
        return self.sample_with_latents(batch_size=batch_size, length=length, seed=seed)[0]


# ---------------------------------------------------------------------------
# Strictly Causal Physics Baselines
# ---------------------------------------------------------------------------

def _poly_features_deg1(xs: Tensor) -> Tensor:
    """Linear + bias basis ``[1, x]`` for ``xs [B, L, d]`` -> ``[B, L, d + 1]``."""
    ones = torch.ones(*xs.shape[:-1], 1, dtype=xs.dtype, device=xs.device)
    return torch.cat([ones, xs], dim=-1)


def _poly_features_deg2(xs: Tensor) -> Tensor:
    """Degree-2 polynomial basis ``[1, x_i, {x_i x_j}_{i<=j}]`` for ``xs [B, L, d]``."""
    d = xs.shape[-1]
    ones = torch.ones(*xs.shape[:-1], 1, dtype=xs.dtype, device=xs.device)
    quad_terms = [xs[..., i : i + 1] * xs[..., j : j + 1] for i in range(d) for j in range(i, d)]
    return torch.cat([ones, xs, *quad_terms], dim=-1)


def _causal_rls_predict(
    phi: Tensor,
    ys: Tensor,
    ridge_lambda: float,
    forgetting_gamma: float = 1.0,
) -> Tensor:
    """Strictly causal (forgetting) Ridge/RLS prediction at step ``s`` using ``0..s-1``.

    ``phi``: ``[B, L, p]`` (``float64``), ``ys``: ``[B, L, m]`` (``float64``).
    Returns ``preds`` of shape ``[B, L, m]`` with ``preds[:, 0] = 0``.
    """
    bsz, length, p = phi.shape
    m = ys.shape[-1]
    preds = torch.zeros(bsz, length, m, dtype=torch.float64)
    gram = torch.zeros(bsz, p, p, dtype=torch.float64)
    rhs = torch.zeros(bsz, p, m, dtype=torch.float64)
    eye = torch.eye(p, dtype=torch.float64).unsqueeze(0) * ridge_lambda

    for s in range(length):
        if s > 0:
            w = torch.linalg.solve(gram + eye, rhs)  # [B, p, m]
            preds[:, s] = torch.bmm(phi[:, s : s + 1, :], w).squeeze(1)
        phi_s = phi[:, s, :]  # [B, p]
        y_s = ys[:, s, :]     # [B, m]
        gram = forgetting_gamma * gram + torch.bmm(phi_s.unsqueeze(-1), phi_s.unsqueeze(1))
        rhs = forgetting_gamma * rhs + torch.bmm(phi_s.unsqueeze(-1), y_s.unsqueeze(1))
    return preds


def _summarize_preds(
    preds: Tensor,
    ys: Tensor,
    is_p1: bool,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    sq_err = (preds - ys) ** 2  # [B, L, m]
    per_step = sq_err.mean(dim=(0, 2))  # [L]
    length = ys.shape[1]
    half = length // 2
    out: dict[str, Any] = {
        "mse": float(sq_err.mean().item()),
        "late_mse": float(sq_err[:, half:, :].mean().item()),
        "per_step_mse": [float(v) for v in per_step.tolist()],
    }
    if is_p1:
        out["pre_jump_mse"] = float(sq_err[:, :half, :].mean().item())
        out["post_jump_mse"] = float(sq_err[:, half:, :].mean().item())
        if half + 8 < length:
            out["post_adapt_mse"] = float(sq_err[:, half + 8 :, :].mean().item())
    if extra:
        out.update(extra)
    return out


def evaluate_physics_baselines(
    task: PlanarArm2LinkTask | HaarLorenz63Task | DoublePendulumTask,
    length: int = 64,
    n_episodes: int = 256,
    seed: int = 0,
) -> dict[str, dict[str, Any]]:
    """Evaluate strictly causal physics baselines + analytical oracle on ``task``.

    Hyperparameters (``lambda in {0.01, 0.1, 1.0}``, ``gamma in {0.80, 0.90, 0.95}``)
    are selected on an independent CV split (zero test leakage).
    """
    is_p1 = isinstance(task, PlanarArm2LinkTask)

    # Test split
    batch_te, latents_te = task.sample_with_latents(batch_size=n_episodes, length=length, seed=seed)
    xs_te, ys_te = _unpack_paired_sequence(batch_te, task.d, task.m)

    # Independent CV split for hyperparameter selection
    n_cv = max(16, min(64, n_episodes))
    batch_cv = task.sample(batch_size=n_cv, length=length, seed=seed + 1_000_003)
    xs_cv, ys_cv = _unpack_paired_sequence(batch_cv, task.d, task.m)

    # Independent pooled training split for direct_quad_ridge (no in-context history)
    batch_tr = task.sample(batch_size=n_episodes, length=length, seed=seed + 2_000_003)
    xs_tr, ys_tr = _unpack_paired_sequence(batch_tr, task.d, task.m)

    results: dict[str, dict[str, Any]] = {}

    # 1. Zero baseline
    preds_zero = torch.zeros_like(ys_te)
    results["zero"] = _summarize_preds(preds_zero, ys_te, is_p1)

    # 2. Persistence baseline (y_{s-1} for s >= 1, 0 for s == 0)
    preds_pers = torch.zeros_like(ys_te)
    if length > 1:
        preds_pers[:, 1:, :] = ys_te[:, :-1, :]
    results["persistence"] = _summarize_preds(preds_pers, ys_te, is_p1)

    # 3. Linear RLS (CV over lambda in {0.01, 0.1, 1.0})
    phi1_cv = _poly_features_deg1(xs_cv)
    phi1_te = _poly_features_deg1(xs_te)
    lambdas = (0.01, 0.1, 1.0)
    best_lam_lin = min(
        lambdas,
        key=lambda lam: float(((_causal_rls_predict(phi1_cv, ys_cv, lam) - ys_cv) ** 2).mean().item()),
    )
    preds_lin = _causal_rls_predict(phi1_te, ys_te, best_lam_lin)
    results["linear_rls"] = _summarize_preds(preds_lin, ys_te, is_p1, {"best_lambda": best_lam_lin})

    # 4. Forgetting RLS (CV over gamma in {0.80, 0.90, 0.95})
    gammas = (0.80, 0.90, 0.95)
    best_gam_lin = min(
        gammas,
        key=lambda gam: float(
            ((_causal_rls_predict(phi1_cv, ys_cv, best_lam_lin, forgetting_gamma=gam) - ys_cv) ** 2).mean().item()
        ),
    )
    preds_ff = _causal_rls_predict(phi1_te, ys_te, best_lam_lin, forgetting_gamma=best_gam_lin)
    results["forgetting_rls"] = _summarize_preds(
        preds_ff, ys_te, is_p1, {"best_gamma": best_gam_lin, "lambda": best_lam_lin}
    )

    # 5. SINDy deg-2 Ridge (CV over lambda in {0.01, 0.1, 1.0})
    phi2_cv = _poly_features_deg2(xs_cv)
    phi2_te = _poly_features_deg2(xs_te)
    best_lam_sindy = min(
        lambdas,
        key=lambda lam: float(((_causal_rls_predict(phi2_cv, ys_cv, lam) - ys_cv) ** 2).mean().item()),
    )
    preds_sindy = _causal_rls_predict(phi2_te, ys_te, best_lam_sindy)
    results["sindy_deg2_ridge"] = _summarize_preds(
        preds_sindy, ys_te, is_p1, {"best_lambda": best_lam_sindy}
    )

    # 5b. Forgetting SINDy on P1 (and helpful for any non-stationary task)
    if is_p1:
        best_gam_sindy = min(
            gammas,
            key=lambda gam: float(
                ((_causal_rls_predict(phi2_cv, ys_cv, best_lam_sindy, forgetting_gamma=gam) - ys_cv) ** 2)
                .mean()
                .item()
            ),
        )
        preds_ff_sindy = _causal_rls_predict(
            phi2_te, ys_te, best_lam_sindy, forgetting_gamma=best_gam_sindy
        )
        results["forgetting_sindy"] = _summarize_preds(
            preds_ff_sindy, ys_te, is_p1, {"best_gamma": best_gam_sindy, "lambda": best_lam_sindy}
        )

    # 6. Direct quadratic Ridge (pooled across episodes, NO in-context history)
    phi2_tr_flat = _poly_features_deg2(xs_tr).reshape(-1, phi2_te.shape[-1])
    ys_tr_flat = ys_tr.reshape(-1, task.m)
    phi2_cv_flat = phi2_cv.reshape(-1, phi2_te.shape[-1])
    ys_cv_flat = ys_cv.reshape(-1, task.m)
    p2 = phi2_te.shape[-1]
    eye_p2 = torch.eye(p2, dtype=torch.float64)
    gram_tr = phi2_tr_flat.T @ phi2_tr_flat
    rhs_tr = phi2_tr_flat.T @ ys_tr_flat

    best_lam_direct = min(
        lambdas,
        key=lambda lam: float(
            ((phi2_cv_flat @ torch.linalg.solve(gram_tr + lam * eye_p2, rhs_tr) - ys_cv_flat) ** 2)
            .mean()
            .item()
        ),
    )
    w_direct = torch.linalg.solve(gram_tr + best_lam_direct * eye_p2, rhs_tr)
    preds_direct = (phi2_te.reshape(-1, p2) @ w_direct).reshape(n_episodes, length, task.m)
    results["direct_quad_ridge"] = _summarize_preds(
        preds_direct, ys_te, is_p1, {"best_lambda": best_lam_direct}
    )

    # 7. Analytical oracle (exact noiseless target -> irreducible noise floor sigma^2 = 0.0025)
    preds_oracle = latents_te["y_clean"].to(dtype=torch.float64)
    results["analytical_oracle"] = _summarize_preds(preds_oracle, ys_te, is_p1)

    return results
