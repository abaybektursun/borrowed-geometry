"""Experiment 13: Depth & Boundaries of Platonic Operators.

13A — Looped Pure-Attention Crystal (``LoopedCrystalModel``):
  - Wraps any strictly frozen ``FrozenHFSlice`` (0 trainable backbone params).
  - Runs the frozen backbone ``K = n_loops`` times with a strictly token-local
    low-rank write-back bridge (< 50K params even at H=3584, K=8) and gated
    RMSNorm residual feedback.
  - Reduces to standard ``LinearTransferModel`` when ``n_loops == 1``.
  - ``evaluate_free_running_lorenz_lobes``: autoregressive chaotic rollout on
    Haar-rotated Lorenz-63 measuring lobe switches, boundedness, and valid
    prediction horizon.

13B — Non-Smooth / Tropical Physics & Algebra Tasks (exact ``TaskBatch``
interface, ``fp64`` internal simulation -> ``fp32`` tensors, zero-leakage
independent auxiliary normalization):
  - ``ElasticBilliardsTask`` (``t1_billiards``): 1D bouncing ball in ``[0, W]``
    with exact event-driven collision detection and discontinuous impact
    ``v -> -e v`` (``d=2, m=2, input_dim=7, output_dim=2``).
  - ``StickSlipFrictionTask`` (``t2_friction``): 1D mass-spring-Coulomb-friction
    oscillator ``x'' + mu * sign(x') + k * x = F(t)`` integrated with 20-substep
    RK4 and exact stick-slip zero-crossing handling (``d=3, m=2, input_dim=8,
    output_dim=2``).
  - ``PiecewiseLinearRidgeTask`` (``t3_tropical``): exact tropical/piecewise-linear
    ridge function ``y = (1/2) sum_{j=1}^4 a_j |w_j^T x - b_j|``
    (``d=8, m=1, input_dim=12, output_dim=1``).
  - ``evaluate_discontinuity_profile``: measures overall MSE, discontinuity MSE,
    smooth-interior MSE, and ``gibbs_ratio = discontinuity_mse / smooth_interior_mse``.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor

from .backbones import ScalarRMSMatcher
from .physics_tasks import (
    HaarLorenz63Task,
    _integrate_lorenz63_trajectory,
    _lorenz63_rk4_step,
    _pack_paired_sequence,
    _sample_haar_orthogonal_f64,
    _sample_lorenz_init,
    _uniform_f64,
)
from .tasks import TaskBatch, derive_seed
from .transfer import _compute_loss_and_metric, _rms_norm_paramfree


# ---------------------------------------------------------------------------
# 13A: Looped Pure-Attention Crystal
# ---------------------------------------------------------------------------

class LoopedCrystalModel(nn.Module):
    """Strictly-frozen backbone looped ``K = n_loops`` times via a token-local
    low-rank write-back bridge.

    Pass ``k = 0``:
      ``x0 = RMSMatcher(Linear(inputs))``
      ``h = backbone(x0)``
    Pass ``k >= 1`` (``k = 1 .. n_loops - 1``):
      ``delta = (RMSNorm(h) @ U * s_k) @ V``   (strictly token-local, rank-r)
      ``x_next = RMSMatcher(x0 + alpha_k * delta)``  (or ``RMSNorm(...)``)
      ``h = backbone(x_next)``
    Readout:
      ``preds = decoder(RMSNorm(h))``

    When ``n_loops == 1``, no bridge parameters are allocated and the model
    reduces to standard ``LinearTransferModel``.
    """

    def __init__(
        self,
        backbone: nn.Module,
        input_dim: int,
        output_dim: int,
        loss_kind: str = "mse",
        n_loops: int = 1,
        bridge_rank: int = 4,
        num_classes: int | None = None,
        use_rms_matcher: bool = True,
        pre_readout_rmsnorm: bool = True,
        init_seed: int | None = None,
        rms_eps: float = 1e-6,
    ):
        super().__init__()
        if loss_kind not in ("bce", "mse", "ce_groups"):
            raise ValueError(
                f"Unknown loss_kind: {loss_kind!r}; expected 'bce', 'mse', or 'ce_groups'"
            )
        if n_loops < 1:
            raise ValueError(f"n_loops must be >= 1, got {n_loops}")
        if bridge_rank < 1:
            raise ValueError(f"bridge_rank must be >= 1, got {bridge_rank}")

        self.backbone = backbone
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.backbone.eval()

        self.hidden_dim = int(backbone.hidden_dim)
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.loss_kind = str(loss_kind)
        self.n_loops = int(n_loops)
        self.bridge_rank = int(bridge_rank)
        self.num_classes = int(num_classes) if num_classes is not None else None
        self.pre_readout_rmsnorm = bool(pre_readout_rmsnorm)
        self.rms_eps = float(rms_eps)
        self.proj_dim = None
        self.proj_seed = 12345

        if init_seed is not None:
            torch.manual_seed(int(init_seed))

        self.input_enc = nn.Linear(self.input_dim, self.hidden_dim)
        self.stats_matcher: nn.Module | None = (
            ScalarRMSMatcher(init_rms=1.0, eps=self.rms_eps) if use_rms_matcher else None
        )

        # Strictly token-local shared rank-r write-back bridge with per-step
        # rank-r diagonal modulation and scalar gate alpha_k (< 50K params even
        # at H=3584, r=4, K=8).
        n_trans = self.n_loops - 1
        if n_trans > 0:
            self.bridge_u = nn.Parameter(
                torch.randn(self.hidden_dim, self.bridge_rank, dtype=torch.float32)
                / math.sqrt(self.hidden_dim)
            )
            # Zero-init V so at step 0 delta == 0 (exact identity residual),
            # while dL/dV != 0 immediately on step 1 since alpha_k != 0.
            self.bridge_v = nn.Parameter(
                torch.zeros(self.bridge_rank, self.hidden_dim, dtype=torch.float32)
            )
            self.bridge_step_scale = nn.Parameter(
                torch.ones(n_trans, self.bridge_rank, dtype=torch.float32)
            )
            self.loop_alphas = nn.Parameter(
                torch.full((n_trans,), 0.1, dtype=torch.float32)
            )
        else:
            self.register_parameter("bridge_u", None)
            self.register_parameter("bridge_v", None)
            self.register_parameter("bridge_step_scale", None)
            self.register_parameter("loop_alphas", None)

        self.decoder = nn.Linear(self.hidden_dim, self.output_dim)

    def train(self, mode: bool = True) -> "LoopedCrystalModel":
        super().train(mode)
        self.backbone.eval()
        return self

    def bridge_param_count(self) -> int:
        if self.n_loops <= 1:
            return 0
        total = 0
        for p in (self.bridge_u, self.bridge_v, self.bridge_step_scale, self.loop_alphas):
            if p is not None:
                total += p.numel()
        return int(total)

    def trainable_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def frozen_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if not p.requires_grad)

    def trainable_state_dict(self) -> dict[str, Tensor]:
        return {k: v.detach().cpu() for k, v in self.named_parameters() if v.requires_grad}

    def load_trainable_state_dict(self, state_dict: dict[str, Tensor]) -> None:
        expected = {k for k, v in self.named_parameters() if v.requires_grad}
        missing, unexpected = self.load_state_dict(state_dict, strict=False)
        if unexpected:
            raise RuntimeError(f"Unexpected keys in trainable_state_dict: {unexpected}")
        missing_trainable = sorted(expected & set(missing))
        if missing_trainable:
            raise RuntimeError(f"Missing trainable keys in trainable_state_dict: {missing_trainable}")

    def get_diagnostics(self) -> dict[str, Any]:
        with torch.no_grad():
            diag: dict[str, Any] = {
                "n_loops": self.n_loops,
                "bridge_rank": self.bridge_rank,
                "bridge_params": self.bridge_param_count(),
            }
            if self.stats_matcher is not None and hasattr(self.stats_matcher, "gamma"):
                diag["gamma"] = float(self.stats_matcher.gamma.item())
            if self.loop_alphas is not None:
                diag["loop_alphas"] = [
                    float(v) for v in self.loop_alphas.detach().cpu().tolist()
                ]
            return diag

    def apply_bridge(self, h: Tensor, step_idx: int) -> Tensor:
        """Strictly token-local rank-r write-back bridge ``delta = (RMSNorm(h) @ U * s_k) @ V``."""
        if self.bridge_u is None or self.bridge_v is None or self.bridge_step_scale is None:
            raise RuntimeError("apply_bridge called on LoopedCrystalModel with n_loops == 1")
        h_norm = _rms_norm_paramfree(h, eps=self.rms_eps)
        z = (h_norm @ self.bridge_u.float()) * self.bridge_step_scale[step_idx].float()
        return z @ self.bridge_v.float()

    def _norm_input(self, x: Tensor) -> Tensor:
        if self.stats_matcher is not None:
            return self.stats_matcher(x)
        return _rms_norm_paramfree(x, eps=self.rms_eps)

    def predict(
        self,
        batch: TaskBatch,
        position_ids: Tensor | None = None,
    ) -> Tensor:
        """Forward pass returning raw fp32 predictions ``[B, T, output_dim]``."""
        x = batch.inputs.float()
        x0_raw = self.input_enc(x).float()
        x0 = self._norm_input(x0_raw)

        h = self.backbone(x0, position_ids=position_ids).float()
        for k in range(1, self.n_loops):
            step_idx = k - 1
            delta = self.apply_bridge(h, step_idx)
            assert self.loop_alphas is not None
            alpha_k = self.loop_alphas[step_idx].float()
            x_next = self._norm_input(x0 + alpha_k * delta)
            h = self.backbone(x_next, position_ids=position_ids).float()

        if self.pre_readout_rmsnorm:
            h = _rms_norm_paramfree(h, eps=self.rms_eps)
        return self.decoder(h).float()

    def compute_loss(
        self,
        batch: TaskBatch,
        position_ids: Tensor | None = None,
        return_per_pos: bool = False,
    ) -> tuple[Tensor, dict[str, Any]]:
        preds = self.predict(batch, position_ids=position_ids)
        return _compute_loss_and_metric(
            preds, batch, self.loss_kind, return_per_pos=return_per_pos
        )

    def forward(
        self,
        batch: TaskBatch,
        position_ids: Tensor | None = None,
        return_per_pos: bool = False,
    ) -> tuple[Tensor, dict[str, Any]]:
        return self.compute_loss(
            batch, position_ids=position_ids, return_per_pos=return_per_pos
        )


def _predict_any_model(model: nn.Module, batch: TaskBatch) -> Tensor:
    """Extract raw fp32 predictions ``[B, T, output_dim]`` from either
    ``LoopedCrystalModel`` or ``LinearTransferModel``.
    """
    if hasattr(model, "predict"):
        return model.predict(batch)
    # LinearTransferModel fallback
    x = batch.inputs.float()
    h = model.input_enc(x).float()
    if getattr(model, "proj_in", None) is not None:
        h = h @ model.proj_in.float()
    if getattr(model, "stats_matcher", None) is not None:
        h = model.stats_matcher(h)
    h = model.backbone(h).float()
    if getattr(model, "proj_out", None) is not None:
        h = h @ model.proj_out.float()
    if getattr(model, "pre_readout_rmsnorm", False):
        h = _rms_norm_paramfree(h)
    return model.decoder(h).float()


def _count_lobe_switches(x_traj: np.ndarray, threshold: float = 2.0) -> int:
    """Count sign flips of Lorenz-63 ``x`` coordinate with hysteresis ``|x| > threshold``."""
    last_lobe = 0
    switches = 0
    for val in x_traj:
        if not np.isfinite(val):
            break
        if val > threshold:
            cur = 1
        elif val < -threshold:
            cur = -1
        else:
            continue
        if last_lobe != 0 and cur != last_lobe:
            switches += 1
        last_lobe = cur
    return switches


@torch.no_grad()
def evaluate_free_running_lorenz_lobes(
    model: nn.Module,
    task: HaarLorenz63Task,
    n_episodes: int = 32,
    context_len: int = 32,
    rollout_steps: int = 120,
    device: torch.device | str = "cuda",
    seed: int = 13001,
    dt_roll: float = 0.05,
) -> dict[str, Any]:
    """Autoregressive free-running Lorenz-63 rollout evaluating lobe switching,
    boundedness, and valid prediction horizon.

    Feeds ``context_len`` true steps of a Haar-rotated Lorenz-63 trajectory as
    a fixed system-ID context (matching ``run_lorenz_closed_loop_rollout``),
    then rolls out ``rollout_steps`` steps autoregressively (RK2 midpoint using
    the model's own predicted derivatives evaluated at the predicted state).
    Un-rotates trajectories back to canonical ``(x, y, z)`` and measures:
      - ``mean_pred_lobe_switches`` vs ``mean_true_lobe_switches``
      - ``bounded_frac``: fraction of episodes with ``max |state| < 100``
      - ``valid_horizon_steps``: mean steps until normalized error exceeds ``0.5``
    """
    was_training = model.training
    model.eval()
    dev = torch.device(device)

    gen = torch.Generator().manual_seed(int(seed))
    sigma = _uniform_f64((n_episodes,), 9.5, 13.5, gen)
    beta = _uniform_f64((n_episodes,), 2.0, 3.0, gen)
    rho = _uniform_f64((n_episodes,), 28.0, 42.0, gen)
    q_mat = _sample_haar_orthogonal_f64(n_episodes, 3, gen)  # [B, 3, 3]
    q_t = q_mat.transpose(-1, -2)

    # Zero-leakage independent auxiliary rollout for normalization
    x0_aux = _sample_lorenz_init(n_episodes, gen)
    states_aux, derivs_aux = _integrate_lorenz63_trajectory(
        x0_aux, sigma, beta, rho, task.aux_points, task.dt_sim, task.t_burn, task.dt_obs
    )
    mu_x = states_aux.mean(dim=1, keepdim=True)  # [B, 1, 3]
    sigma_x = torch.sqrt(
        ((states_aux - mu_x) ** 2).mean(dim=(1, 2), keepdim=True)
    ).clamp_min(1e-4)  # [B, 1, 1]
    sigma_dx = torch.sqrt(
        (derivs_aux ** 2).mean(dim=(1, 2), keepdim=True)
    ).clamp_min(1e-4)  # [B, 1, 1]

    # True context trajectory
    x0_ctx = _sample_lorenz_init(n_episodes, gen)
    states_ctx, derivs_ctx = _integrate_lorenz63_trajectory(
        x0_ctx, sigma, beta, rho, context_len, task.dt_sim, task.t_burn, task.dt_obs
    )
    xs_ctx = torch.bmm((states_ctx - mu_x) / sigma_x, q_t)  # [B, C, 3]
    eps_ctx = (
        torch.randn(n_episodes, context_len, 3, generator=gen, dtype=torch.float64)
        * task.noise_std
    )
    ys_ctx = torch.bmm(derivs_ctx / sigma_dx, q_t) + eps_ctx  # [B, C, 3]

    # Starting canonical state for free-running rollout
    s_true = states_ctx[:, -1, :].clone()  # [B, 3]
    s_pred = s_true.clone()  # [B, 3]

    # Sliding context buffers (fp64)
    ctx_x = xs_ctx.clone()  # [B, C, 3]
    ctx_y = ys_ctx.clone()  # [B, C, 3]

    mu_x_2d = mu_x.squeeze(1)  # [B, 3]
    sigma_x_1d = sigma_x.squeeze(-1)  # [B, 1]
    sigma_dx_1d = sigma_dx.squeeze(-1)  # [B, 1]

    true_traj = torch.zeros(n_episodes, rollout_steps, 3, dtype=torch.float64)
    pred_traj = torch.zeros(n_episodes, rollout_steps, 3, dtype=torch.float64)
    alive = torch.ones(n_episodes, dtype=torch.bool)

    dt_sim = float(task.dt_sim)
    substeps = max(1, int(round(dt_roll / dt_sim)))
    sub_dt = dt_roll / substeps

    def _query_deriv(state_canon: Tensor) -> tuple[Tensor, Tensor]:
        """Query model at ``state_canon [B, 3]`` using current sliding context.

        Returns ``(x_norm [B, 3], deriv_canon [B, 3])`` in fp64.
        """
        x_norm = torch.bmm(
            ((state_canon - mu_x_2d) / sigma_x_1d).unsqueeze(1), q_t
        ).squeeze(1)  # [B, 3]
        # Build paired sequence with C context pairs + 1 query token (T = 2*C + 2)
        B = n_episodes
        C = context_len
        T = 2 * C + 2
        inp = torch.zeros(B, T, 9, dtype=torch.float32)
        inp[:, 0, 8] = 1.0
        inp[:, 1 : 2 * C + 1 : 2, :3] = ctx_x.to(dtype=torch.float32)
        inp[:, 1 : 2 * C + 1 : 2, 6] = 1.0
        inp[:, 2 : 2 * C + 2 : 2, 3:6] = ctx_y.to(dtype=torch.float32)
        inp[:, 2 : 2 * C + 2 : 2, 7] = 1.0
        inp[:, 2 * C + 1, :3] = x_norm.to(dtype=torch.float32)
        inp[:, 2 * C + 1, 6] = 1.0

        dummy_y = torch.zeros(B, T, 3, dtype=torch.float32)
        dummy_m = torch.zeros(B, T, dtype=torch.float32)
        dummy_m[:, 2 * C + 1] = 1.0
        batch = TaskBatch(
            inputs=inp.to(dev),
            targets=dummy_y.to(dev),
            mask=dummy_m.to(dev),
            length=C,
        )
        preds = _predict_any_model(model, batch)[:, -1, :].detach().cpu().to(dtype=torch.float64)
        # Un-rotate: deriv_canon = (Q^T @ y_hat) * sigma_dx
        deriv_canon = torch.bmm(preds.unsqueeze(1), q_mat).squeeze(1) * sigma_dx_1d
        return x_norm, deriv_canon, preds

    try:
        for step in range(rollout_steps):
            true_traj[:, step, :] = s_true
            pred_traj[:, step, :] = s_pred

            # Advance ground truth via RK4
            for _ in range(substeps):
                s_true = _lorenz63_rk4_step(s_true, sub_dt, sigma, beta, rho)

            # Advance prediction via RK2 midpoint (batched)
            s_safe = torch.where(alive.unsqueeze(-1), s_pred, torch.zeros_like(s_pred))
            x_norm_1, k1, y_hat_1 = _query_deriv(s_safe)
            s_mid = s_safe + 0.5 * dt_roll * k1
            s_mid_safe = torch.clamp(s_mid, -200.0, 200.0)
            _, k2, _ = _query_deriv(s_mid_safe)
            s_next = s_safe + dt_roll * k2

            finite_and_bounded = (
                torch.isfinite(s_next).all(dim=-1)
                & (s_next.abs().amax(dim=-1) < 100.0)
            )
            alive = alive & finite_and_bounded
            s_pred = torch.where(alive.unsqueeze(-1), s_next, s_pred)
    finally:
        if was_training:
            model.train()

    true_np = true_traj.numpy()
    pred_np = pred_traj.numpy()
    sigma_x_np = sigma_x_1d.squeeze(-1).numpy()

    true_switches: list[int] = []
    pred_switches: list[int] = []
    horizons: list[float] = []
    bounded_flags: list[bool] = []

    for b in range(n_episodes):
        is_bounded = bool(
            alive[b].item()
            and np.all(np.isfinite(pred_np[b]))
            and float(np.max(np.abs(pred_np[b]))) < 100.0
        )
        bounded_flags.append(is_bounded)
        true_switches.append(_count_lobe_switches(true_np[b, :, 0], threshold=2.0))
        pred_switches.append(_count_lobe_switches(pred_np[b, :, 0], threshold=2.0))

        err = np.linalg.norm(pred_np[b] - true_np[b], axis=-1) / (
            math.sqrt(3.0) * float(sigma_x_np[b])
        )
        exceed = np.where((err > 0.5) | (~np.isfinite(err)))[0]
        horizons.append(float(exceed[0]) if len(exceed) > 0 else float(rollout_steps))

    mean_true = float(np.mean(true_switches))
    mean_pred = float(np.mean(pred_switches))
    mean_horizon = float(np.mean(horizons))
    bounded_frac = float(np.mean(bounded_flags))

    return {
        "mean_pred_lobe_switches": mean_pred,
        "mean_true_lobe_switches": mean_true,
        "lobe_switch_ratio": mean_pred / max(mean_true, 1e-6),
        "bounded_frac": bounded_frac,
        "valid_horizon_steps": mean_horizon,
        "valid_horizon_lyapunov": mean_horizon * dt_roll * 0.9056,
        "n_episodes": int(n_episodes),
        "context_len": int(context_len),
        "rollout_steps": int(rollout_steps),
        "dt_roll": float(dt_roll),
    }


# ---------------------------------------------------------------------------
# 13B: Non-Smooth / Tropical Physics & Algebra Tasks
# ---------------------------------------------------------------------------

def _step_billiard_exact_f64(
    x: float,
    v: float,
    dt: float,
    W: float,
    g: float,
    e: float,
) -> tuple[float, float, bool]:
    """Exact event-driven 1D bouncing ball step in ``[0, W]`` with gravity ``-g``
    and restitution ``e``. Returns ``(x_next, v_next, had_contact)``.
    """
    rem = float(dt)
    had_contact = False
    eps_t = 1e-12

    for _ in range(32):
        if rem <= eps_t:
            break
        # Resting on floor check
        if x <= 1e-12 and v <= 1e-9:
            x = 0.0
            v = 0.0
            break

        # Earliest hit time with floor (x = 0): x + v*t - 0.5*g*t^2 = 0
        # => 0.5*g*t^2 - v*t - x = 0
        t_floor = float("inf")
        disc_f = v * v + 2.0 * g * max(x, 0.0)
        if disc_f >= 0.0:
            sqrt_df = math.sqrt(disc_f)
            t_cand = (v + sqrt_df) / g
            if t_cand > eps_t and t_cand <= rem + eps_t:
                t_floor = t_cand

        # Earliest hit time with ceiling (x = W): x + v*t - 0.5*g*t^2 = W
        # => 0.5*g*t^2 - v*t + (W - x) = 0
        t_ceil = float("inf")
        if v > 0.0:
            disc_c = v * v - 2.0 * g * max(W - x, 0.0)
            if disc_c >= 0.0:
                sqrt_dc = math.sqrt(disc_c)
                t_c1 = (v - sqrt_dc) / g
                if t_c1 > eps_t and t_c1 <= rem + eps_t:
                    t_ceil = t_c1

        t_hit = min(t_floor, t_ceil)
        if t_hit > rem:
            # Pure smooth flight for remaining time
            x = x + v * rem - 0.5 * g * rem * rem
            v = v - g * rem
            x = min(max(x, 0.0), W)
            rem = 0.0
            break

        # Advance to exact impact time
        had_contact = True
        v_impact = v - g * t_hit
        if t_floor <= t_ceil:
            x = 0.0
            v = -e * v_impact
            if abs(v) < 1e-4:
                v = 0.0
        else:
            x = W
            v = -e * v_impact
        rem -= t_hit

    return float(x), float(v), bool(had_contact)


def _simulate_billiards_batch_f64(
    x0: Tensor,
    v0: Tensor,
    W: Tensor,
    g: Tensor,
    e: Tensor,
    length: int,
    dt: float,
) -> tuple[Tensor, Tensor, Tensor]:
    """Simulate ``[B]`` 1D elastic billiard episodes for ``length`` transitions.

    Returns ``(curr_states [B, L, 2], next_states [B, L, 2], is_contact [B, L])``.
    """
    bsz = int(x0.shape[0])
    curr_s = torch.empty(bsz, length, 2, dtype=torch.float64)
    next_s = torch.empty(bsz, length, 2, dtype=torch.float64)
    contacts = torch.zeros(bsz, length, dtype=torch.bool)

    x0_l = x0.tolist()
    v0_l = v0.tolist()
    W_l = W.tolist()
    g_l = g.tolist()
    e_l = e.tolist()

    for b in range(bsz):
        cx = float(x0_l[b])
        cv = float(v0_l[b])
        wb = float(W_l[b])
        gb = float(g_l[b])
        eb = float(e_l[b])
        for t in range(length):
            curr_s[b, t, 0] = cx
            curr_s[b, t, 1] = cv
            nx, nv, hit = _step_billiard_exact_f64(cx, cv, dt, wb, gb, eb)
            next_s[b, t, 0] = nx
            next_s[b, t, 1] = nv
            contacts[b, t] = hit
            cx, cv = nx, nv

    return curr_s, next_s, contacts


class ElasticBilliardsTask:
    """``T1``: 1D Elastic Billiards with Exact Event-Driven Collisions.

    Per-episode random:
      - wall ``W ~ U[1.5, 3.5]``
      - gravity ``g ~ U[4.0, 12.0]``
      - restitution ``e ~ U[0.55, 0.98]``
      - initial ``x0 ~ U[0.25 W, 0.85 W]``, ``v0 ~ U[-3.5, 3.5]``

    Predicts next ``(x, v)`` from current ``(x, v)`` in unified paired layout
    ``T = 2L + 1`` (``d=2, m=2, input_dim=7, output_dim=2, loss_kind="mse"``).
    Returns ``is_contact_step`` mask in ``sample_with_latents``.
    """

    def __init__(
        self,
        dt: float = 0.08,
        noise_std: float = 0.02,
        aux_points: int = 128,
        pool_size: int = 0,
        pool_length: int = 32,
        pool_seed: int = 999911,
    ):
        self.dt = float(dt)
        self.noise_std = float(noise_std)
        self.aux_points = int(aux_points)
        self.pool_size = int(pool_size)
        self.pool_length = int(pool_length)
        self.pool_seed = int(pool_seed)
        self._pool: tuple[Tensor, Tensor] | None = None
        self.d = 2
        self.m = 2
        self.input_dim = self.d + self.m + 3  # 7
        self.output_dim = self.m              # 2
        self.loss_kind = "mse"
        self.name = "t1_billiards"

    def _ensure_pool(self) -> tuple[Tensor, Tensor]:
        if self._pool is not None:
            return self._pool
        gen = torch.Generator().manual_seed(self.pool_seed)
        n = self.pool_size
        W = _uniform_f64((n,), 1.5, 3.5, gen)
        g = _uniform_f64((n,), 4.0, 12.0, gen)
        e = _uniform_f64((n,), 0.55, 0.98, gen)

        x0_aux = _uniform_f64((n,), 0.25, 0.85, gen) * W
        v0_aux = _uniform_f64((n,), -3.5, 3.5, gen)
        aux_curr, _, _ = _simulate_billiards_batch_f64(
            x0_aux, v0_aux, W, g, e, self.aux_points, self.dt
        )
        mu_s = aux_curr.mean(dim=1, keepdim=True)
        sigma_s = torch.sqrt(
            ((aux_curr - mu_s) ** 2).mean(dim=1, keepdim=True)
        ).clamp_min(1e-3)

        x0 = _uniform_f64((n,), 0.25, 0.85, gen) * W
        v0 = _uniform_f64((n,), -3.5, 3.5, gen)
        curr_s, next_s, _ = _simulate_billiards_batch_f64(
            x0, v0, W, g, e, self.pool_length, self.dt
        )
        xs_pool = (curr_s - mu_s) / sigma_s
        y_clean_pool = (next_s - mu_s) / sigma_s
        self._pool = (xs_pool, y_clean_pool)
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
            raise ValueError(f"ElasticBilliardsTask requires length >= 1, got {length}")
        gen = torch.Generator().manual_seed(int(seed))

        W = _uniform_f64((batch_size,), 1.5, 3.5, gen)
        g = _uniform_f64((batch_size,), 4.0, 12.0, gen)
        e = _uniform_f64((batch_size,), 0.55, 0.98, gen)

        # Independent auxiliary rollout for zero-leakage standardization
        x0_aux = _uniform_f64((batch_size,), 0.25, 0.85, gen) * W
        v0_aux = _uniform_f64((batch_size,), -3.5, 3.5, gen)
        aux_curr, _, _ = _simulate_billiards_batch_f64(
            x0_aux, v0_aux, W, g, e, self.aux_points, self.dt
        )
        mu_s = aux_curr.mean(dim=1, keepdim=True)  # [B, 1, 2]
        sigma_s = torch.sqrt(
            ((aux_curr - mu_s) ** 2).mean(dim=1, keepdim=True)
        ).clamp_min(1e-3)  # [B, 1, 2]

        # Main episode trajectory (independent initial condition)
        x0 = _uniform_f64((batch_size,), 0.25, 0.85, gen) * W
        v0 = _uniform_f64((batch_size,), -3.5, 3.5, gen)
        curr_s, next_s, is_contact = _simulate_billiards_batch_f64(
            x0, v0, W, g, e, length, self.dt
        )

        xs = (curr_s - mu_s) / sigma_s
        y_clean = (next_s - mu_s) / sigma_s
        eps = (
            torch.randn(batch_size, length, 2, generator=gen, dtype=torch.float64)
            * self.noise_std
        )
        ys = y_clean + eps

        batch = _pack_paired_sequence(xs, ys)
        latents = {
            "is_contact_step": is_contact,
            "discontinuity_mask": is_contact,
            "y_clean": y_clean.to(dtype=torch.float32),
            "W": W,
            "g": g,
            "e": e,
            "mu_s": mu_s.squeeze(1),
            "sigma_s": sigma_s.squeeze(1),
        }
        return batch, latents

    def sample(self, batch_size: int, length: int, seed: int) -> TaskBatch:
        if self.pool_size > 0 and length <= self.pool_length:
            xs_pool, y_pool = self._ensure_pool()
            gen = torch.Generator().manual_seed(int(seed))
            idx = torch.randint(0, self.pool_size, (batch_size,), generator=gen)
            max_off = self.pool_length - length
            if max_off > 0:
                offs = torch.randint(0, max_off + 1, (batch_size,), generator=gen)
                xs = torch.stack(
                    [xs_pool[int(i), int(o) : int(o) + length] for i, o in zip(idx, offs)],
                    dim=0,
                )
                y_clean = torch.stack(
                    [y_pool[int(i), int(o) : int(o) + length] for i, o in zip(idx, offs)],
                    dim=0,
                )
            else:
                xs = xs_pool[idx, :length]
                y_clean = y_pool[idx, :length]
            eps = (
                torch.randn(batch_size, length, 2, generator=gen, dtype=torch.float64)
                * self.noise_std
            )
            return _pack_paired_sequence(xs, y_clean + eps)
        return self.sample_with_latents(batch_size=batch_size, length=length, seed=seed)[0]


def _simulate_stick_slip_batch_f64(
    x0: Tensor,
    v0: Tensor,
    mu: Tensor,
    k: Tensor,
    a1: Tensor,
    w1: Tensor,
    p1: Tensor,
    a2: Tensor,
    w2: Tensor,
    p2: Tensor,
    length: int,
    dt: float,
    substeps: int = 20,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Batched 20-substep RK4 integration of ``x'' + mu*sign(x') + k*x = F(t)``
    with exact stick-slip zero-crossing handling in ``float64``.

    Returns ``(curr_xv [B, L, 2], forcing [B, L, 1], next_xv [B, L, 2], is_sign_flip [B, L])``.
    """
    bsz = int(x0.shape[0])
    h = float(dt) / float(substeps)
    x = x0.clone()
    v = v0.clone()

    curr_xv = torch.empty(bsz, length, 2, dtype=torch.float64)
    forcing = torch.empty(bsz, length, 1, dtype=torch.float64)
    next_xv = torch.empty(bsz, length, 2, dtype=torch.float64)
    sign_flips = torch.zeros(bsz, length, dtype=torch.bool)

    def _force(t_val: float) -> Tensor:
        return a1 * torch.sin(w1 * t_val + p1) + a2 * torch.sin(w2 * t_val + p2)

    def _accel(x_s: Tensor, v_s: Tensor, f_s: Tensor) -> Tensor:
        net = f_s - k * x_s
        moving = v_s.abs() > 1e-9
        # Moving: Coulomb friction opposes velocity
        a_move = net - mu * torch.sign(v_s)
        # Resting: sticks if |net| <= mu, else slips in direction of net
        a_rest = torch.where(
            net.abs() <= mu,
            torch.zeros_like(net),
            net - mu * torch.sign(net),
        )
        return torch.where(moving, a_move, a_rest)

    t_now = 0.0
    for step in range(length):
        f_now = _force(t_now)
        curr_xv[:, step, 0] = x
        curr_xv[:, step, 1] = v
        forcing[:, step, 0] = f_now

        step_flipped = torch.zeros(bsz, dtype=torch.bool)
        for _ in range(substeps):
            v_prev = v
            f0 = _force(t_now)
            fm = _force(t_now + 0.5 * h)
            f1 = _force(t_now + h)

            k1_x = v
            k1_v = _accel(x, v, f0)

            x2 = x + 0.5 * h * k1_x
            v2 = v + 0.5 * h * k1_v
            k2_x = v2
            k2_v = _accel(x2, v2, fm)

            x3 = x + 0.5 * h * k2_x
            v3 = v + 0.5 * h * k2_v
            k3_x = v3
            k3_v = _accel(x3, v3, fm)

            x4 = x + h * k3_x
            v4 = v + h * k3_v
            k4_x = v4
            k4_v = _accel(x4, v4, f1)

            x_new = x + (h / 6.0) * (k1_x + 2.0 * k2_x + 2.0 * k3_x + k4_x)
            v_new = v + (h / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)

            # Detect zero-crossing of velocity (stick-slip discontinuity)
            crossed = (v_prev * v_new < 0.0) | ((v_prev.abs() > 1e-9) & (v_new.abs() <= 1e-9))
            sticking_at_zero = crossed & ((f1 - k * x_new).abs() <= mu)
            v_new = torch.where(sticking_at_zero, torch.zeros_like(v_new), v_new)
            # Also mark active stick-to-slip breakaway as discontinuity
            breakaway = (v_prev.abs() <= 1e-9) & (v_new.abs() > 1e-9)
            step_flipped = step_flipped | crossed | breakaway

            x = x_new
            v = v_new
            t_now += h

        next_xv[:, step, 0] = x
        next_xv[:, step, 1] = v
        sign_flips[:, step] = step_flipped

    return curr_xv, forcing, next_xv, sign_flips


class StickSlipFrictionTask:
    """``T2``: 1D Mass-Spring-Coulomb-Friction Oscillator.

    Dynamics: ``x'' + mu * sign(x') + k * x = F(t)`` with per-episode random
    ``(mu, k)`` and smooth 2-harmonic forcing ``F(t)``, integrated via 20-substep
    RK4 (``dt = 0.10``) with exact stick-slip zero-crossing handling.

    Unified paired layout ``T = 2L + 1`` predicting next ``(x, v)`` from
    ``(x, v, F)`` (``d=3, m=2, input_dim=8, output_dim=2, loss_kind="mse"``).
    Returns ``is_sign_flip`` mask in ``sample_with_latents``.
    """

    def __init__(
        self,
        dt: float = 0.10,
        substeps: int = 20,
        noise_std: float = 0.02,
        aux_points: int = 128,
        pool_size: int = 0,
        pool_length: int = 32,
        pool_seed: int = 999912,
    ):
        self.dt = float(dt)
        self.substeps = int(substeps)
        self.noise_std = float(noise_std)
        self.aux_points = int(aux_points)
        self.pool_size = int(pool_size)
        self.pool_length = int(pool_length)
        self.pool_seed = int(pool_seed)
        self._pool: tuple[Tensor, Tensor] | None = None
        self.d = 3
        self.m = 2
        self.input_dim = self.d + self.m + 3  # 8
        self.output_dim = self.m              # 2
        self.loss_kind = "mse"
        self.name = "t2_friction"

    def _ensure_pool(self) -> tuple[Tensor, Tensor]:
        if self._pool is not None:
            return self._pool
        gen = torch.Generator().manual_seed(self.pool_seed)
        n = self.pool_size
        mu = _uniform_f64((n,), 0.6, 2.4, gen)
        k = _uniform_f64((n,), 1.5, 5.0, gen)
        a1 = _uniform_f64((n,), 1.8, 3.8, gen)
        w1 = _uniform_f64((n,), 0.8, 2.2, gen)
        a2 = _uniform_f64((n,), 1.2, 3.0, gen)
        w2 = _uniform_f64((n,), 2.3, 4.0, gen)

        x0_aux = _uniform_f64((n,), -1.5, 1.5, gen)
        v0_aux = _uniform_f64((n,), -2.0, 2.0, gen)
        p1_aux = _uniform_f64((n,), -math.pi, math.pi, gen)
        p2_aux = _uniform_f64((n,), -math.pi, math.pi, gen)
        aux_xv, aux_f, _, _ = _simulate_stick_slip_batch_f64(
            x0_aux, v0_aux, mu, k, a1, w1, p1_aux, a2, w2, p2_aux,
            self.aux_points, self.dt, self.substeps,
        )
        mu_xv = aux_xv.mean(dim=1, keepdim=True)
        sigma_xv = torch.sqrt(
            ((aux_xv - mu_xv) ** 2).mean(dim=1, keepdim=True)
        ).clamp_min(1e-3)
        sigma_f = torch.sqrt((aux_f ** 2).mean(dim=1, keepdim=True)).clamp_min(1e-3)

        x0 = _uniform_f64((n,), -1.5, 1.5, gen)
        v0 = _uniform_f64((n,), -2.0, 2.0, gen)
        p1 = _uniform_f64((n,), -math.pi, math.pi, gen)
        p2 = _uniform_f64((n,), -math.pi, math.pi, gen)
        curr_xv, forcing, next_xv, _ = _simulate_stick_slip_batch_f64(
            x0, v0, mu, k, a1, w1, p1, a2, w2, p2,
            self.pool_length, self.dt, self.substeps,
        )
        xs_pool = torch.cat([(curr_xv - mu_xv) / sigma_xv, forcing / sigma_f], dim=-1)
        y_clean_pool = (next_xv - mu_xv) / sigma_xv
        self._pool = (xs_pool, y_clean_pool)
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
            raise ValueError(f"StickSlipFrictionTask requires length >= 1, got {length}")
        gen = torch.Generator().manual_seed(int(seed))

        mu = _uniform_f64((batch_size,), 0.6, 2.4, gen)
        k = _uniform_f64((batch_size,), 1.5, 5.0, gen)
        a1 = _uniform_f64((batch_size,), 1.8, 3.8, gen)
        w1 = _uniform_f64((batch_size,), 0.8, 2.2, gen)
        a2 = _uniform_f64((batch_size,), 1.2, 3.0, gen)
        w2 = _uniform_f64((batch_size,), 2.3, 4.0, gen)

        # Independent auxiliary rollout for zero-leakage standardization
        x0_aux = _uniform_f64((batch_size,), -1.5, 1.5, gen)
        v0_aux = _uniform_f64((batch_size,), -2.0, 2.0, gen)
        p1_aux = _uniform_f64((batch_size,), -math.pi, math.pi, gen)
        p2_aux = _uniform_f64((batch_size,), -math.pi, math.pi, gen)
        aux_xv, aux_f, _, _ = _simulate_stick_slip_batch_f64(
            x0_aux, v0_aux, mu, k, a1, w1, p1_aux, a2, w2, p2_aux,
            self.aux_points, self.dt, self.substeps,
        )
        mu_xv = aux_xv.mean(dim=1, keepdim=True)  # [B, 1, 2]
        sigma_xv = torch.sqrt(
            ((aux_xv - mu_xv) ** 2).mean(dim=1, keepdim=True)
        ).clamp_min(1e-3)
        sigma_f = torch.sqrt((aux_f ** 2).mean(dim=1, keepdim=True)).clamp_min(1e-3)

        # Main episode trajectory (independent phases & initial conditions)
        x0 = _uniform_f64((batch_size,), -1.5, 1.5, gen)
        v0 = _uniform_f64((batch_size,), -2.0, 2.0, gen)
        p1 = _uniform_f64((batch_size,), -math.pi, math.pi, gen)
        p2 = _uniform_f64((batch_size,), -math.pi, math.pi, gen)
        curr_xv, forcing, next_xv, is_sign_flip = _simulate_stick_slip_batch_f64(
            x0, v0, mu, k, a1, w1, p1, a2, w2, p2,
            length, self.dt, self.substeps,
        )

        xs_xv = (curr_xv - mu_xv) / sigma_xv
        xs_f = forcing / sigma_f
        xs = torch.cat([xs_xv, xs_f], dim=-1)  # [B, L, 3]
        y_clean = (next_xv - mu_xv) / sigma_xv  # [B, L, 2]
        eps = (
            torch.randn(batch_size, length, 2, generator=gen, dtype=torch.float64)
            * self.noise_std
        )
        ys = y_clean + eps

        batch = _pack_paired_sequence(xs, ys)
        latents = {
            "is_sign_flip": is_sign_flip,
            "discontinuity_mask": is_sign_flip,
            "y_clean": y_clean.to(dtype=torch.float32),
            "mu": mu,
            "k": k,
            "mu_xv": mu_xv.squeeze(1),
            "sigma_xv": sigma_xv.squeeze(1),
        }
        return batch, latents

    def sample(self, batch_size: int, length: int, seed: int) -> TaskBatch:
        if self.pool_size > 0 and length <= self.pool_length:
            xs_pool, y_pool = self._ensure_pool()
            gen = torch.Generator().manual_seed(int(seed))
            idx = torch.randint(0, self.pool_size, (batch_size,), generator=gen)
            max_off = self.pool_length - length
            if max_off > 0:
                offs = torch.randint(0, max_off + 1, (batch_size,), generator=gen)
                xs = torch.stack(
                    [xs_pool[int(i), int(o) : int(o) + length] for i, o in zip(idx, offs)],
                    dim=0,
                )
                y_clean = torch.stack(
                    [y_pool[int(i), int(o) : int(o) + length] for i, o in zip(idx, offs)],
                    dim=0,
                )
            else:
                xs = xs_pool[idx, :length]
                y_clean = y_pool[idx, :length]
            eps = (
                torch.randn(batch_size, length, 2, generator=gen, dtype=torch.float64)
                * self.noise_std
            )
            return _pack_paired_sequence(xs, y_clean + eps)
        return self.sample_with_latents(batch_size=batch_size, length=length, seed=seed)[0]


class PiecewiseLinearRidgeTask:
    """``T3``: Exact Tropical / Piecewise-Linear Ridge Function.

    ``y = (1 / sqrt(4)) * sum_{j=1}^4 a_j |w_j^T x - b_j|``, standardized to
    zero mean and unit variance per episode using an independent 256-point
    auxiliary batch (zero future-token leakage).

    Unified paired layout ``T = 2L + 1`` (``d=8, m=1, input_dim=12, output_dim=1,
    loss_kind="mse"``). Returns ``near_kink`` mask (``min_j |w_j^T x - b_j| < 0.25``)
    in ``sample_with_latents``.
    """

    def __init__(
        self,
        d: int = 8,
        n_ridges: int = 4,
        kink_thresh: float = 0.25,
        noise_std: float = 0.05,
        aux_points: int = 256,
    ):
        self.d = int(d)
        self.m = 1
        self.n_ridges = int(n_ridges)
        self.kink_thresh = float(kink_thresh)
        self.noise_std = float(noise_std)
        self.aux_points = int(aux_points)
        self.input_dim = self.d + self.m + 3  # 12
        self.output_dim = self.m              # 1
        self.loss_kind = "mse"
        self.name = "t3_tropical"

    def position_blocks(self, length: int) -> list[list[int]]:
        return [[0]] + [[2 * i + 1, 2 * i + 2] for i in range(length)]

    def _eval_ridge(
        self,
        xs: Tensor,
        W: Tensor,
        b: Tensor,
        a: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Evaluate ``y [B, L, 1]`` and ``min_dist [B, L]`` in ``float64``."""
        # xs: [B, L, d], W: [B, R, d], b: [B, 1, R], a: [B, R, 1]
        proj = torch.bmm(xs, W.transpose(-1, -2)) - b  # [B, L, R]
        abs_proj = proj.abs()
        min_dist = abs_proj.amin(dim=-1)  # [B, L]
        y = torch.bmm(abs_proj, a) / math.sqrt(float(self.n_ridges))  # [B, L, 1]
        return y, min_dist

    def sample_with_latents(
        self,
        batch_size: int,
        length: int,
        seed: int,
    ) -> tuple[TaskBatch, dict[str, Tensor]]:
        if length < 1:
            raise ValueError(f"PiecewiseLinearRidgeTask requires length >= 1, got {length}")
        gen = torch.Generator().manual_seed(int(seed))

        W = torch.randn(
            batch_size, self.n_ridges, self.d, generator=gen, dtype=torch.float64
        ) / math.sqrt(float(self.d))
        b = torch.randn(
            batch_size, 1, self.n_ridges, generator=gen, dtype=torch.float64
        ) * 0.5
        a = torch.randn(
            batch_size, self.n_ridges, 1, generator=gen, dtype=torch.float64
        )

        # Independent auxiliary reference batch for zero-leakage standardization
        x_aux = torch.randn(
            batch_size, self.aux_points, self.d, generator=gen, dtype=torch.float64
        )
        y_aux, _ = self._eval_ridge(x_aux, W, b, a)
        mu_ref = y_aux.mean(dim=1, keepdim=True)
        std_ref = y_aux.std(dim=1, keepdim=True, correction=0).clamp_min(1e-4)

        xs = torch.randn(batch_size, length, self.d, generator=gen, dtype=torch.float64)
        y_raw, min_dist = self._eval_ridge(xs, W, b, a)
        y_clean = (y_raw - mu_ref) / std_ref
        eps = (
            torch.randn(batch_size, length, 1, generator=gen, dtype=torch.float64)
            * self.noise_std
        )
        ys = y_clean + eps
        near_kink = min_dist < self.kink_thresh

        batch = _pack_paired_sequence(xs, ys)
        latents = {
            "near_kink": near_kink,
            "discontinuity_mask": near_kink,
            "y_clean": y_clean.to(dtype=torch.float32),
            "W": W,
            "b": b.squeeze(1),
            "a": a.squeeze(-1),
        }
        return batch, latents

    def sample(self, batch_size: int, length: int, seed: int) -> TaskBatch:
        return self.sample_with_latents(batch_size=batch_size, length=length, seed=seed)[0]


# ---------------------------------------------------------------------------
# 13B Evaluator: Discontinuity vs. Smooth-Interior Profile (Gibbs Ratio)
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_discontinuity_profile(
    model: nn.Module,
    task: Any,
    length: int = 64,
    n_episodes: int = 128,
    device: torch.device | str = "cuda",
    seed: int = 13002,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Evaluate overall MSE, discontinuity MSE (at contacts / sign-flips / kinks),
    smooth-interior MSE, and ``gibbs_ratio = discontinuity_mse / smooth_interior_mse``.

    Primary metrics are computed over the second half of each episode
    (``s >= length // 2``) to match ``evaluate_lengths`` in-context steady state;
    ``*_all`` metrics over all ``length`` steps are also returned.
    """
    was_training = model.training
    model.eval()
    dev = torch.device(device)

    n_batches = max(1, math.ceil(n_episodes / batch_size))
    half = length // 2

    all_sq_sum = 0.0
    all_cnt = 0
    sh_sq_sum = 0.0
    sh_cnt = 0

    disc_sh_sum = 0.0
    disc_sh_cnt = 0
    smooth_sh_sum = 0.0
    smooth_sh_cnt = 0

    disc_all_sum = 0.0
    disc_all_cnt = 0
    smooth_all_sum = 0.0
    smooth_all_cnt = 0

    has_disc_mask = False

    try:
        for bi in range(n_batches):
            cur_bs = min(batch_size, n_episodes - bi * batch_size)
            if cur_bs <= 0:
                break
            ep_seed = derive_seed(f"disc_profile::{seed}::{length}::{bi}")
            if hasattr(task, "sample_with_latents"):
                batch_cpu, latents = task.sample_with_latents(
                    batch_size=cur_bs, length=length, seed=ep_seed
                )
            else:
                batch_cpu = task.sample(batch_size=cur_bs, length=length, seed=ep_seed)
                latents = {}

            batch = TaskBatch(
                inputs=batch_cpu.inputs.to(dev),
                targets=batch_cpu.targets.to(dev),
                mask=batch_cpu.mask.to(dev),
                length=batch_cpu.length,
            )
            preds = _predict_any_model(model, batch).detach().cpu().float()
            targets = batch_cpu.targets.float()
            mask_bool = batch_cpu.mask > 0.5  # [B, T]

            sq_err = ((preds - targets) ** 2).mean(dim=-1)  # [B, T]
            # Extract exactly the L supervised positions per episode
            step_mse = sq_err[mask_bool].view(cur_bs, length)  # [B, L]
            step_mse_sh = step_mse[:, half:]

            all_sq_sum += float(step_mse.sum().item())
            all_cnt += int(step_mse.numel())
            sh_sq_sum += float(step_mse_sh.sum().item())
            sh_cnt += int(step_mse_sh.numel())

            disc_mask: Tensor | None = None
            for key in ("discontinuity_mask", "is_contact_step", "is_sign_flip", "near_kink"):
                if key in latents:
                    disc_mask = latents[key].bool()
                    break

            if disc_mask is not None:
                has_disc_mask = True
                dm_sh = disc_mask[:, half:]
                disc_sh_sum += float(step_mse_sh[dm_sh].sum().item())
                disc_sh_cnt += int(dm_sh.sum().item())
                smooth_sh_sum += float(step_mse_sh[~dm_sh].sum().item())
                smooth_sh_cnt += int((~dm_sh).sum().item())

                disc_all_sum += float(step_mse[disc_mask].sum().item())
                disc_all_cnt += int(disc_mask.sum().item())
                smooth_all_sum += float(step_mse[~disc_mask].sum().item())
                smooth_all_cnt += int((~disc_mask).sum().item())
    finally:
        if was_training:
            model.train()

    overall_mse = sh_sq_sum / max(sh_cnt, 1)
    overall_mse_all = all_sq_sum / max(all_cnt, 1)

    if has_disc_mask and disc_sh_cnt > 0 and smooth_sh_cnt > 0:
        disc_mse = disc_sh_sum / disc_sh_cnt
        smooth_mse = smooth_sh_sum / smooth_sh_cnt
        gibbs_ratio = disc_mse / max(smooth_mse, 1e-12)
        disc_frac = disc_sh_cnt / max(sh_cnt, 1)
    else:
        disc_mse = None
        smooth_mse = None
        gibbs_ratio = None
        disc_frac = 0.0

    if has_disc_mask and disc_all_cnt > 0 and smooth_all_cnt > 0:
        disc_mse_all = disc_all_sum / disc_all_cnt
        smooth_mse_all = smooth_all_sum / smooth_all_cnt
        gibbs_ratio_all = disc_mse_all / max(smooth_mse_all, 1e-12)
    else:
        disc_mse_all = None
        smooth_mse_all = None
        gibbs_ratio_all = None

    return {
        "length": int(length),
        "n_episodes": int(n_episodes),
        "overall_mse": float(overall_mse),
        "overall_mse_all": float(overall_mse_all),
        "discontinuity_mse": float(disc_mse) if disc_mse is not None else None,
        "smooth_interior_mse": float(smooth_mse) if smooth_mse is not None else None,
        "gibbs_ratio": float(gibbs_ratio) if gibbs_ratio is not None else None,
        "discontinuity_frac": float(disc_frac),
        "discontinuity_mse_all": float(disc_mse_all) if disc_mse_all is not None else None,
        "smooth_interior_mse_all": float(smooth_mse_all) if smooth_mse_all is not None else None,
        "gibbs_ratio_all": float(gibbs_ratio_all) if gibbs_ratio_all is not None else None,
    }
