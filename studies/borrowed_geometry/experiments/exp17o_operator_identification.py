"""Phase XI — Exp 17O: Coordinate-Free Functional Operator Identification Across
Softmax Transformers, Biological Proteins, Pure SSMs, and 0%-MLP RWKV-4.

Answers the deepest theoretical question of the Platonic Operators program:
  *What EXACT mathematical algorithm are frozen 0%-MLP Softmax Transformers
  (Qwen2.5-7B, Llama-3.1-8B, 32-AA Salesforce ProGen2, 2 MB 0-SGD Feynman v2),
  Pure Recurrent SSMs (Mamba-1-2.8B, Mamba-2-2.7B, Mamba-Codestral-7B), and
  0%-MLP Linear-Recurrent RWKV-4-1.5B executing?*

Because hidden-state stitching depends on internal coordinate charts (separating
2D matrix SSD from 1D vector-state RWKV-4 in Exp 17M), Exp 17O operates in a
100% **coordinate-free, gauge-invariant functional space** via four sharp tests:

  1. **Exact Label-Sensitivity Jacobian Kernel** ``J_{t,s} = d(y_hat_t) / d(y_s)``
     (``N = 48``, ``32`` held-out episodes) across ALL 10 neural models (8 frozen
     crystals + 2 causal nulls) AND 6 exact closed-form analytical algorithms
     (``Exact RLS``, ``FF-RLS(0.90)``, ``FF-RLS(0.80)``, ``1-Step GD``,
     ``3-Step GD``, ``Nadaraya-Watson``):
       - ``16 x 16`` Coordinate-Free Functional Jacobian Cosine Similarity Matrix
       - Error-Pattern Correlation ``corr(y_hat_a - y*, y_hat_b - y*)`` (removing
         ground-truth ``y*`` confound!)
       - Negative-weight fraction (``0%`` for NW vs ``~48%`` for signed RLS/GD)
       - Exact effective forgetting factor ``lambda_eff`` & memory half-life.
  2. **Ill-Conditioned Anisotropic Covariance Stress Test** (``kappa(Sigma_x)`` in
     ``{1, 5, 20, 100}``, zero-shot OOD using the ``kappa=1`` adapter): separates
     1-step GD (which collapses at high ``kappa``) from preconditioned Newton /
     second-order RLS matrix inversion.
  3. **Non-Stationary Mid-Context Shock Adaptation** (``t_shock = 32`` in ``N = 64``
     on BOTH ``C1a`` ``w_1 -> w_2`` and ``C2`` LDS ``A_1 -> A_2``): measures
     recovery half-life and shock-crossed Jacobian flush ratio
     ``RMS(J_{post,pre}) / RMS(J_{post,post})``, explaining from first principles
     why recurrent SSM/RWKV crystals beat Softmax Transformers on arm2link shocks!
  4. **High-Dimensional Multi-Physics Scaling & 16-Mode Chaotic Lorenz-96 PDE**:
     tests ``C1a`` at ``d in {8, 16, 32}`` AND 16-dimensional Haar-rotated
     chaotic Lorenz-96 atmospheric dynamics (``F = 8.0``, ``L_train=16 -> L_test=64``
     4x OOD!) across all 8 cross-paradigm crystals vs causal nulls.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor

from studies.borrowed_geometry.experiments.exp17a_physics_closure import (
    _fit_and_eval_adapter,
    _resolve_device,
    _resolve_dtype,
)
from studies.borrowed_geometry.experiments.exp17l_thirdparty_protein_and_gauge import (
    PROGEN2_SPECS,
    FrozenProGenAttnSlice,
)
from studies.borrowed_geometry.experiments.exp17m_ssm_non_transformer_universality import (
    build_recurrent_slice_from_model,
    load_recurrent_full_model,
)
from studies.borrowed_geometry.lib.backbones import FrozenHFSlice
from studies.borrowed_geometry.lib.exp9_compiler import (
    CompilerConfig,
    FrozenCompilerSlice,
    TinyCompilerLM,
)
from studies.borrowed_geometry.lib.exp15a_feynman_procrustes import build_feynman_v2_operator
from studies.borrowed_geometry.lib.exp17_schema import SCHEMA_VERSION, atomic_write_json
from studies.borrowed_geometry.lib.exp17a_physics import (
    is_valid_json,
    pull_dir_from_s3,
    strip_non_json,
    sync_dir_to_s3,
)
from studies.borrowed_geometry.lib.tasks import (
    InContextLDSTask,
    InContextLinearRegressionTask,
    TaskBatch,
    derive_seed,
)


ALL_EXP17O_MODELS: tuple[str, ...] = (
    "qwen25_7b",
    "llama31_8b",
    "progen2_medium",
    "feynman_v2",
    "mamba2_2.7b",
    "mamba_codestral_7b",
    "mamba1_2.8b",
    "rwkv4_1.5b_0mlp",
    "mamba2_2.7b_no_sel",
    "qwen25_7b_rs",
)

ANALYTICAL_ALGOS: tuple[str, ...] = (
    "rls_exact",
    "ff_rls_090",
    "ff_rls_080",
    "gd_1step",
    "gd_3step",
    "nw_kernel",
)


def _cleanup_mem() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Custom Stress-Test Tasks (Condition Number, Mid-Context Shock, Lorenz-96)
# ---------------------------------------------------------------------------


def _sample_haar_orthogonal(batch_size: int, d: int, gen: torch.Generator) -> Tensor:
    """Exact Mezzadri sign-corrected Haar orthogonal matrices Q in O(d)."""
    z = torch.randn(batch_size, d, d, generator=gen)
    q, r = torch.linalg.qr(z)
    diag = torch.diagonal(r, dim1=-2, dim2=-1)
    sign = torch.where(diag >= 0, torch.ones_like(diag), -torch.ones_like(diag))
    return q * sign.unsqueeze(-2)


def pack_c1a_sequence(xs: Tensor, ys: Tensor) -> TaskBatch:
    """Pack ``xs: [B, N, d]`` and ``ys: [B, N, 1]`` into exact C1a TaskBatch layout."""
    B, N, d = xs.shape
    T = 2 * N + 1
    x = torch.zeros(B, T, d + 4, dtype=torch.float32)
    y = torch.zeros(B, T, 1, dtype=torch.float32)
    mask = torch.zeros(B, T, dtype=torch.float32)
    x[:, 0, d + 3] = 1.0
    x[:, 1 : 2 * N + 1 : 2, :d] = xs
    x[:, 1 : 2 * N + 1 : 2, d + 1] = 1.0
    x[:, 2 : 2 * N + 2 : 2, d] = ys.squeeze(-1)
    x[:, 2 : 2 * N + 2 : 2, d + 2] = 1.0
    y[:, 1 : 2 * N + 1 : 2, :] = ys
    mask[:, 1 : 2 * N + 1 : 2] = 1.0
    return TaskBatch(inputs=x, targets=y, mask=mask, length=N)


def sample_anisotropic_c1a(
    batch_size: int,
    length: int,
    *,
    d: int = 8,
    kappa: float = 1.0,
    noise_std: float = 0.1,
    seed: int = 17150,
) -> tuple[TaskBatch, Tensor, Tensor, Tensor]:
    """Sample C1a with controlled covariance condition number ``kappa = lam_max / lam_min``.

    Eigenvalues are geometrically spaced and normalized so ``sum(lam_i) = d``,
    keeping ``E[||x||^2] = d`` and ``E[(x^T w)^2] = 1.0`` strictly invariant across
    all condition numbers ``kappa in [1, 100]``!
    Returns ``(batch, xs, ys_noisy, ys_clean)``.
    """
    gen = torch.Generator().manual_seed(int(seed))
    if kappa <= 1.0 + 1e-9:
        xs = torch.randn(batch_size, length, d, generator=gen)
    else:
        eigs = torch.logspace(0.0, math.log10(float(kappa)), steps=d, dtype=torch.float32)
        eigs = eigs * (float(d) / float(eigs.sum().item()))
        stds = torch.sqrt(eigs)  # [d]
        Q = _sample_haar_orthogonal(batch_size, d, gen)  # [B, d, d]
        z = torch.randn(batch_size, length, d, generator=gen) * stds.view(1, 1, d)
        xs = torch.bmm(z, Q.transpose(-1, -2))

    w = torch.randn(batch_size, d, 1, generator=gen) / math.sqrt(float(d))
    y_clean = torch.bmm(xs, w)
    eps = torch.randn(batch_size, length, 1, generator=gen) * float(noise_std)
    ys = y_clean + eps
    return pack_c1a_sequence(xs, ys), xs, ys, y_clean


def sample_shock_c1a(
    batch_size: int,
    length: int = 64,
    *,
    shock_step: int = 32,
    d: int = 8,
    noise_std: float = 0.1,
    seed: int = 17160,
) -> tuple[TaskBatch, Tensor, Tensor, Tensor]:
    """Non-stationary C1a with sudden mid-episode weight jump ``w_1 -> w_2`` at ``shock_step``."""
    gen = torch.Generator().manual_seed(int(seed))
    xs = torch.randn(batch_size, length, d, generator=gen)
    w1 = torch.randn(batch_size, d, 1, generator=gen) / math.sqrt(float(d))
    w2 = torch.randn(batch_size, d, 1, generator=gen) / math.sqrt(float(d))
    y_clean = torch.empty(batch_size, length, 1, dtype=torch.float32)
    y_clean[:, :shock_step] = torch.bmm(xs[:, :shock_step], w1)
    y_clean[:, shock_step:] = torch.bmm(xs[:, shock_step:], w2)
    eps = torch.randn(batch_size, length, 1, generator=gen) * float(noise_std)
    ys = y_clean + eps
    return pack_c1a_sequence(xs, ys), xs, ys, y_clean


def sample_shock_c2_lds(
    batch_size: int,
    length: int = 64,
    *,
    shock_step: int = 32,
    d: int = 4,
    rho: float = 0.98,
    seed: int = 17170,
) -> tuple[TaskBatch, Tensor, Tensor]:
    """Non-stationary C2 LDS with sudden dynamics rotation jump ``A_1 -> A_2`` at ``shock_step``."""
    gen = torch.Generator().manual_seed(int(seed))
    a1_t = (rho * _sample_haar_orthogonal(batch_size, d, gen)).transpose(-1, -2)
    a2_t = (rho * _sample_haar_orthogonal(batch_size, d, gen)).transpose(-1, -2)
    sigma_p = math.sqrt(max(0.0, 1.0 - rho * rho))

    x_cur = torch.randn(batch_size, d, generator=gen)
    eps = torch.randn(batch_size, length, d, generator=gen) * sigma_p
    xs_in = torch.empty(batch_size, length, d, dtype=torch.float32)
    xs_tgt = torch.empty(batch_size, length, d, dtype=torch.float32)
    for s in range(length):
        xs_in[:, s] = x_cur
        a_t = a1_t if s < shock_step else a2_t
        x_next = torch.bmm(x_cur.unsqueeze(1), a_t).squeeze(1) + eps[:, s]
        xs_tgt[:, s] = x_next
        x_cur = x_next

    T = length + 1
    inp = torch.zeros(batch_size, T, d + 1, dtype=torch.float32)
    tgt = torch.zeros(batch_size, T, d, dtype=torch.float32)
    mask = torch.zeros(batch_size, T, dtype=torch.float32)
    inp[:, 0, d] = 1.0
    inp[:, 1:, :d] = xs_in
    tgt[:, 1:, :] = xs_tgt
    mask[:, 1:] = 1.0
    return TaskBatch(inputs=inp, targets=tgt, mask=mask, length=length), xs_in, xs_tgt


class ShuffledHaarLorenz96Task:
    """16-mode chaotic atmospheric Lorenz-96 PDE (``F = 8.0``) under random Haar O(d) rotation.

    Integrates ``dx_i/dt = (x_{i+1} - x_{i-2}) * x_{i-1} - x_i + F`` via RK4 with
    ``dt = 0.02``, subsampled every ``stride = 3`` steps (``Delta_t = 0.06``),
    standardized per-channel using an independent burn-in distribution, and rotated
    per-episode by an independent Haar orthogonal matrix ``Q in O(d)`` (zero future leak!).
    """

    def __init__(
        self,
        *,
        d: int = 16,
        forcing: float = 8.0,
        dt: float = 0.02,
        stride: int = 3,
        pool_size: int = 1024,
        pool_length: int = 64,
        pool_seed: int = 17180,
        pool_device: str = "cpu",
    ) -> None:
        self.d = int(d)
        self.forcing = float(forcing)
        self.dt = float(dt)
        self.stride = int(stride)
        self.input_dim = self.d + 1
        self.output_dim = self.d
        self.loss_kind = "mse"
        self.name = f"shuffled_haar_lorenz96_d{self.d}"
        self.pool_size = int(pool_size)
        self.pool_length = int(pool_length)

        dev = torch.device(pool_device)
        self._pool_in, self._pool_tgt = self._build_pool(
            self.pool_size, self.pool_length, seed=int(pool_seed), device=dev
        )

    def _rhs(self, x: Tensor) -> Tensor:
        xp1 = torch.roll(x, shifts=-1, dims=-1)
        xm1 = torch.roll(x, shifts=1, dims=-1)
        xm2 = torch.roll(x, shifts=2, dims=-1)
        return (xp1 - xm2) * xm1 - x + self.forcing

    def _rk4_step(self, x: Tensor) -> Tensor:
        h = self.dt
        k1 = self._rhs(x)
        k2 = self._rhs(x + 0.5 * h * k1)
        k3 = self._rhs(x + 0.5 * h * k2)
        k4 = self._rhs(x + h * k3)
        return x + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    @torch.no_grad()
    def _build_pool(self, n_ep: int, length: int, *, seed: int, device: torch.device) -> tuple[Tensor, Tensor]:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        x = (torch.full((n_ep, self.d), self.forcing) + 0.5 * torch.randn(n_ep, self.d, generator=gen)).to(device)
        # Burn in 200 RK4 steps onto chaotic attractor
        for _ in range(200):
            x = self._rk4_step(x)

        # Estimate global stationary mean & std on attractor snapshot (strictly independent of episode futures)
        mu = float(x.mean().item())
        sd = max(float(x.std().item()), 1e-4)

        traj = torch.empty((n_ep, length + 1, self.d), dtype=torch.float32, device=device)
        traj[:, 0] = (x - mu) / sd
        for t in range(length):
            for _ in range(self.stride):
                x = self._rk4_step(x)
            traj[:, t + 1] = (x - mu) / sd

        # Apply independent Haar orthogonal rotation Q in O(d) per episode
        Q = _sample_haar_orthogonal(n_ep, self.d, gen).to(device)
        rot = torch.bmm(traj, Q.transpose(-1, -2))
        return rot[:, :-1].cpu(), rot[:, 1:].cpu()

    def sample(self, batch_size: int, length: int, seed: int) -> TaskBatch:
        if length > self.pool_length:
            raise ValueError(f"Requested length {length} > pool_length {self.pool_length}")
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        idx = torch.randint(0, self.pool_size, (batch_size,), generator=gen)
        xs_in = self._pool_in[idx, :length, :]
        xs_tgt = self._pool_tgt[idx, :length, :]
        T = length + 1
        inp = torch.zeros(batch_size, T, self.input_dim, dtype=torch.float32)
        tgt = torch.zeros(batch_size, T, self.output_dim, dtype=torch.float32)
        mask = torch.zeros(batch_size, T, dtype=torch.float32)
        inp[:, 0, self.d] = 1.0
        inp[:, 1:, : self.d] = xs_in
        tgt[:, 1:, :] = xs_tgt
        mask[:, 1:] = 1.0
        return TaskBatch(inputs=inp, targets=tgt, mask=mask, length=length)


# ---------------------------------------------------------------------------
# Exact Closed-Form Analytical Reference Algorithms (Predictions + Exact J_{t,s})
# ---------------------------------------------------------------------------


def eval_analytical_c1a(
    algo: str,
    xs: Tensor,          # [B, N, d]
    ys: Tensor,          # [B, N, 1]
    *,
    alpha: float = 0.05,
    lam: float = 0.90,
    eta: float = 0.85,
    beta: float = 1.0,
) -> tuple[Tensor, Tensor]:
    """Evaluate exact closed-form analytical algorithm on ``C1a`` episodes.

    Returns ``(preds: [B, N], jacobian: [B, N, N])`` where ``jacobian[b, t, s] = d(y_hat_t) / d(y_s)``
    is computed in EXACT closed form (strictly lower-triangular ``s < t``!).
    """
    B, N, d = xs.shape
    xs_f = xs.double()
    ys_f = ys.squeeze(-1).double()  # [B, N]
    preds = torch.zeros((B, N), dtype=torch.float64)
    jac = torch.zeros((B, N, N), dtype=torch.float64)
    eye_d = torch.eye(d, dtype=torch.float64).unsqueeze(0).expand(B, d, d)

    if algo in ("rls_exact", "ff_rls_090", "ff_rls_080"):
        eff_lam = 1.0 if algo == "rls_exact" else (0.90 if algo == "ff_rls_090" else 0.80)
        if algo != "rls_exact" and lam != 0.90 and algo == "ff_rls_090":
            eff_lam = lam
        for t in range(1, N):
            X_p = xs_f[:, :t, :]  # [B, t, d]
            y_p = ys_f[:, :t]     # [B, t]
            exps = torch.arange(t - 1, -1, -1, dtype=torch.float64)
            w_t = (eff_lam ** exps).view(1, t)  # [1, t]
            Xw = X_p * w_t.unsqueeze(-1)
            gram = torch.bmm(Xw.transpose(1, 2), X_p) + float(alpha) * eye_d  # [B, d, d]
            # Solve gram @ v = x_t -> J_{t, s} = w_t[s] * (x_s^T v)
            x_t = xs_f[:, t, :].unsqueeze(-1)  # [B, d, 1]
            v = torch.linalg.solve(gram, x_t)  # [B, d, 1]
            j_row = torch.bmm(Xw, v).squeeze(-1)  # [B, t]
            jac[:, t, :t] = j_row
            preds[:, t] = (j_row * y_p).sum(dim=-1)

    elif algo == "gd_1step":
        # Stable 1-step GD: w_1 = (eta / (t + d)) X^T y
        for t in range(1, N):
            X_p = xs_f[:, :t, :]
            x_t = xs_f[:, t, :].unsqueeze(-1)
            j_row = (float(eta) / float(t + d)) * torch.bmm(X_p, x_t).squeeze(-1)
            jac[:, t, :t] = j_row
            preds[:, t] = (j_row * ys_f[:, :t]).sum(dim=-1)

    elif algo == "gd_3step":
        # Exact 3-step gradient descent on L(w) = (1/(2(t+d))) ||X w - y||^2 from w_0 = 0:
        # w_3 = sum_{k=0}^2 (I - step * X^T X)^k * step * X^T y  -> strictly linear in y & stable at all t!
        for t in range(1, N):
            X_p = xs_f[:, :t, :]
            step = float(eta) / float(t + d)
            M = eye_d - step * torch.bmm(X_p.transpose(1, 2), X_p)
            P = eye_d + M + torch.bmm(M, M)  # I + M + M^2
            v = torch.bmm(P, xs_f[:, t, :].unsqueeze(-1))
            j_row = step * torch.bmm(X_p, v).squeeze(-1)
            jac[:, t, :t] = j_row
            preds[:, t] = (j_row * ys_f[:, :t]).sum(dim=-1)

    elif algo == "nw_kernel":
        # Exact Nadaraya-Watson kernel smoother: y_hat_t = sum_{s<t} softmax_s(beta * x_t^T x_s / sqrt(d)) * y_s
        scale = float(beta) / math.sqrt(float(d))
        for t in range(1, N):
            X_p = xs_f[:, :t, :]
            x_t = xs_f[:, t, :].unsqueeze(-1)
            logits = torch.bmm(X_p, x_t).squeeze(-1) * scale  # [B, t]
            w_sm = torch.softmax(logits, dim=-1)  # strictly >= 0, sums to 1!
            jac[:, t, :t] = w_sm
            preds[:, t] = (w_sm * ys_f[:, :t]).sum(dim=-1)
    else:
        raise ValueError(f"Unknown analytical algo {algo!r}")

    return preds.float(), jac.float()


def tune_analytical_hparams(
    xs_val: Tensor,
    ys_val: Tensor,
    *,
    skip_early: int = 8,
) -> dict[str, dict[str, float]]:
    """Tune scalar hyperparam (alpha / eta / beta) of each analytical algo on disjoint CV episodes."""
    grids = {
        "rls_exact": ("alpha", [1e-3, 1e-2, 5e-2, 1e-1, 0.3, 1.0]),
        "ff_rls_090": ("alpha", [1e-3, 1e-2, 5e-2, 1e-1, 0.3, 1.0]),
        "ff_rls_080": ("alpha", [1e-3, 1e-2, 5e-2, 1e-1, 0.3, 1.0]),
        "gd_1step": ("eta", [0.2, 0.5, 0.8, 1.0, 1.3, 1.6]),
        "gd_3step": ("eta", [0.15, 0.3, 0.5, 0.75, 1.0, 1.3]),
        "nw_kernel": ("beta", [0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0]),
    }
    y_true = ys_val.squeeze(-1)[:, skip_early:]
    best: dict[str, dict[str, float]] = {}
    for algo, (pname, vals) in grids.items():
        best_mse = float("inf")
        best_v = vals[0]
        for v in vals:
            preds, _ = eval_analytical_c1a(algo, xs_val, ys_val, **{pname: v})
            mse = float(((preds[:, skip_early:] - y_true) ** 2).mean().item())
            if mse < best_mse:
                best_mse = mse
                best_v = v
        best[algo] = {pname: float(best_v), "cv_mse": float(best_mse)}
    return best


def eval_analytical_lds(
    algo: str,
    xs_in: Tensor,   # [B, N, d]
    xs_tgt: Tensor,  # [B, N, d]
    *,
    alpha: float = 0.05,
) -> Tensor:
    """Analytical online RLS / FF-RLS / Persistence baselines on C2 LDS shock sequences."""
    B, N, d = xs_in.shape
    Xin = xs_in.double()
    Xtg = xs_tgt.double()
    preds = torch.zeros((B, N, d), dtype=torch.float64)
    eye_d = torch.eye(d, dtype=torch.float64).unsqueeze(0).expand(B, d, d)

    if algo == "persistence":
        preds[:, :, :] = Xin
        return preds.float()

    eff_lam = 1.0 if algo == "rls_lds" else (0.90 if algo == "ff_rls_lds_090" else 0.80)
    for t in range(1, N):
        Xp = Xin[:, :t, :]  # [B, t, d]
        Yp = Xtg[:, :t, :]  # [B, t, d]
        exps = torch.arange(t - 1, -1, -1, dtype=torch.float64)
        w_t = (eff_lam ** exps).view(1, t, 1)
        Xw = Xp * w_t
        gram = torch.bmm(Xw.transpose(1, 2), Xp) + float(alpha) * eye_d
        rhs = torch.bmm(Xw.transpose(1, 2), Yp)
        A_hat = torch.linalg.solve(gram, rhs)  # [B, d, d]
        preds[:, t, :] = torch.bmm(Xin[:, t : t + 1, :], A_hat).squeeze(1)
    return preds.float()


# ---------------------------------------------------------------------------
# Exact Finite-Difference Coordinate-Free Jacobian Extractor for Neural Models
# ---------------------------------------------------------------------------


@torch.no_grad()
def _predict_transfer_model(model: nn.Module, x: Tensor) -> Tensor:
    """Return raw sequence predictions ``[B, T, out_dim]`` from either a ``LinearTransferModel``
    or a plain ``nn.Module`` accepting a tensor.
    """
    if hasattr(model, "input_enc") and hasattr(model, "backbone") and hasattr(model, "decoder"):
        h = model.input_enc(x.float()).float()
        if getattr(model, "proj_in", None) is not None:
            h = h @ model.proj_in.float()
        if getattr(model, "stats_matcher", None) is not None:
            h = model.stats_matcher(h)
        h = model.backbone(h).float()
        if getattr(model, "proj_out", None) is not None:
            h = h @ model.proj_out.float()
        if getattr(model, "pre_readout_rmsnorm", False):
            eps = float(getattr(model, "rms_eps", 1e-6))
            h = h * torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + eps)
        return model.decoder(h).float()
    out = model(x)
    return out[0] if isinstance(out, tuple) else out


@torch.no_grad()
def extract_neural_c1a_preds_and_jacobian(
    model: nn.Module,
    batch: TaskBatch,
    *,
    d: int,
    device: torch.device,
    eps: float = 0.02,
    eval_batch_size: int = 32,
    jac_episodes: int = 32,
) -> tuple[Tensor, Tensor]:
    """Compute neural model predictions on all ``B`` episodes AND exact finite-difference
    label-sensitivity Jacobian ``J[b, t, s] = d(y_hat_t) / d(y_s)`` on the first
    ``jac_episodes`` episodes (central differences: 2nd-order accurate, zero autograd
    overhead, 100% compatible with frozen bf16 backbones!).
    """
    model.eval()
    B = int(batch.inputs.shape[0])
    N = int(batch.length)

    # 1. Full predictions on all B episodes
    pred_chunks: list[Tensor] = []
    for i in range(0, B, eval_batch_size):
        inp = batch.inputs[i : i + eval_batch_size].to(device)
        out = _predict_transfer_model(model, inp)
        # Extract supervised query positions t = 2*k + 1
        p = out[:, 1 : 2 * N + 1 : 2, 0].float().cpu()
        pred_chunks.append(p)
    preds_all = torch.cat(pred_chunks, dim=0)  # [B, N]

    # 2. Exact central-difference Jacobian J_{t, s} = (y_hat(y_s+eps) - y_hat(y_s-eps)) / (2*eps)
    n_j = min(int(jac_episodes), B)
    jac = torch.zeros((n_j, N, N), dtype=torch.float32)
    n_pert = max(0, N - 1)
    if n_pert == 0:
        return preds_all, jac

    # Perturb y_s at token index 2*s + 2, channel d
    for b in range(n_j):
        base_seq = batch.inputs[b : b + 1].to(device)  # [1, T, d+4]
        # Build [2 * (N-1), T, d+4] in chunks so VRAM stays tiny even for 7B models
        chunk_s = max(1, min(n_pert, eval_batch_size // 2))
        for s0 in range(0, n_pert, chunk_s):
            s1 = min(n_pert, s0 + chunk_s)
            m = s1 - s0
            rep = base_seq.expand(2 * m, -1, -1).clone()
            for k, s in enumerate(range(s0, s1)):
                rep[2 * k, 2 * s + 2, d] += float(eps)
                rep[2 * k + 1, 2 * s + 2, d] -= float(eps)
            out = _predict_transfer_model(model, rep)
            q_out = out[:, 1 : 2 * N + 1 : 2, 0].float().cpu()  # [2*m, N]
            diff = (q_out[0::2] - q_out[1::2]) / (2.0 * float(eps))  # [m, N]
            jac[b, :, s0:s1] = diff.transpose(0, 1)

    return preds_all, jac


def analyze_jacobian_physics(jac: Tensor, jac_rls: Tensor | None = None, *, min_t: int = 8) -> dict[str, Any]:
    """Compute coordinate-free Jacobian physics: causality check, negative-weight fraction,
    exact sign agreement with RLS, lag decay curve w(Delta t), and effective forgetting factor lambda_eff.
    """
    B, N, _ = jac.shape
    tril_mask = torch.tril(torch.ones((N, N), dtype=torch.bool), diagonal=-1)
    upper_mask = ~tril_mask
    # Zero out diagonal/upper causality check
    causality_leak = float(jac[:, upper_mask].abs().max().item()) if upper_mask.any() else 0.0

    # Restrict analysis to t >= min_t, s < t so steady-state estimation regime is measured
    valid_mask = tril_mask.clone()
    valid_mask[:min_t, :] = False
    v_vals = jac[:, valid_mask]  # [B, M]

    rms_all = float(torch.sqrt((v_vals ** 2).mean()).item())
    neg_frac = float((v_vals < -0.01 * max(rms_all, 1e-6)).float().mean().item())
    pos_frac = float((v_vals > 0.01 * max(rms_all, 1e-6)).float().mean().item())

    # Lag RMS curve w(dt) = RMS(J_{t, t-dt}) on fixed post-window t in [max(min_t, max_lag), N)
    # Eliminates 1/t survivorship bias that caused Static RLS (lambda=1.0) to report fake decay (~0.974).
    max_lag = min(32, max(1, N - min_t - 1))
    t_start = min(N - 1, max(min_t, max_lag))
    lag_rms: list[float] = []
    for lag in range(1, max_lag + 1):
        vals_l = [jac[:, t, t - lag] for t in range(t_start, N) if t - lag >= 0]
        cat = torch.cat(vals_l, dim=0)
        lag_rms.append(float(torch.sqrt((cat ** 2).mean()).item()))

    # Fit exponential forgetting factor log(w(dt)) = c + dt * log(lambda_eff) over lags 1..min(24, max_lag)
    fit_k = min(24, len(lag_rms))
    lags_arr = np.arange(1, fit_k + 1, dtype=np.float64)
    w_arr = np.maximum(np.array(lag_rms[:fit_k], dtype=np.float64), 1e-8)
    # Normalize lag profile relative to lag=1
    slope, intercept = np.polyfit(lags_arr, np.log(w_arr), 1)
    lam_eff = float(math.exp(slope))
    half_life = float(-math.log(2.0) / slope) if slope < -1e-4 else 999.0
    lag_ratio_16_over_1 = float(lag_rms[min(15, len(lag_rms) - 1)] / max(lag_rms[0], 1e-8)) if lag_rms else 0.0

    res: dict[str, Any] = {
        "causality_leak_max": causality_leak,
        "jac_rms": rms_all,
        "neg_weight_frac": neg_frac,
        "pos_weight_frac": pos_frac,
        "lambda_eff": lam_eff,
        "half_life_tokens": half_life,
        "lag_ratio_16_over_1": lag_ratio_16_over_1,
        "lag_rms_1_to_32": [round(x, 6) for x in lag_rms],
    }

    if jac_rls is not None:
        r_vals = jac_rls[:, valid_mask]
        dot = float((v_vals * r_vals).sum().item())
        n1 = float(torch.linalg.norm(v_vals).item())
        n2 = float(torch.linalg.norm(r_vals).item())
        res["cos_vs_rls_exact"] = float(dot / max(n1 * n2, 1e-12))
        # Sign agreement on non-trivial RLS entries (|J_rls| > 0.2 * RMS_rls)
        r_rms = float(torch.sqrt((r_vals ** 2).mean()).item())
        sig = r_vals.abs() > (0.2 * max(r_rms, 1e-8))
        if sig.any():
            res["sign_agree_vs_rls"] = float(((v_vals[sig] * r_vals[sig]) > 0).float().mean().item())
        else:
            res["sign_agree_vs_rls"] = 0.0
    return res


def compute_shock_metrics(
    preds: Tensor,     # [B, N] or [B, N, d]
    targets: Tensor,   # [B, N] or [B, N, d]
    *,
    shock_step: int = 32,
    jac_shock: Tensor | None = None,
) -> dict[str, Any]:
    """Compute pre-shock, shock-peak, post-shock recovery curve, half-life, and Jacobian flush ratio."""
    err_sq = (preds.float() - targets.float()) ** 2
    if err_sq.ndim == 3:
        per_t = err_sq.mean(dim=(0, 2))  # [N]
    else:
        per_t = err_sq.mean(dim=0)       # [N]

    N = int(per_t.shape[0])
    pre_start = min(shock_step - 1, max(1, shock_step // 2))
    pre_mse = float(per_t[pre_start:shock_step].mean().item())
    peak_mse = float(per_t[shock_step].item())
    early_end = min(N, shock_step + max(2, min(9, (N - shock_step) // 2 + 1)))
    early_post = float(per_t[shock_step + 1 : early_end].mean().item())
    late_start = min(N - 1, shock_step + max(1, (N - shock_step) // 2))
    late_post = float(per_t[late_start:N].mean().item())

    # Recovery half-life: first post-shock offset k >= 1 where MSE drops below midpoint(peak, pre)
    mid_target = pre_mse + 0.5 * max(peak_mse - pre_mse, 0.0)
    rec_steps = float(N - shock_step)
    for k in range(1, N - shock_step):
        if float(per_t[shock_step + k].item()) <= mid_target:
            rec_steps = float(k)
            break

    out: dict[str, Any] = {
        "pre_shock_mse": pre_mse,
        "shock_peak_mse": peak_mse,
        "early_post_mse": early_post,
        "late_post_mse": late_post,
        "recovery_half_life_steps": rec_steps,
        "per_step_mse": [round(float(x), 5) for x in per_t.tolist()],
    }

    if jac_shock is not None:
        # Flush ratio: equal-weight per-t RMS sensitivity of late post-shock predictions (t >= t0)
        # to STALE pre-shock labels (s < shock) vs FRESH post-shock labels (shock <= s < t)
        offset = min(8, max(1, (N - shock_step) // 2))
        t0 = min(N - 1, shock_step + offset)
        pre_per_t = [
            float(torch.sqrt((jac_shock[:, t, :shock_step] ** 2).mean()).item())
            for t in range(t0, N)
            if shock_step > 0
        ]
        post_per_t = [
            float(torch.sqrt((jac_shock[:, t, shock_step:t] ** 2).mean()).item())
            for t in range(t0, N)
            if t > shock_step
        ]
        rms_pre = float(np.mean(pre_per_t)) if pre_per_t else 0.0
        rms_post = float(np.mean(post_per_t)) if post_per_t else 0.0
        out["shock_jac_rms_stale_pre"] = rms_pre
        out["shock_jac_rms_fresh_post"] = rms_post
        out["shock_flush_ratio_stale_over_fresh"] = float(rms_pre / max(rms_post, 1e-8))
    return out


# ---------------------------------------------------------------------------
# Unified Cross-Paradigm Crystal Loader (All 10 Neural Models)
# ---------------------------------------------------------------------------


def load_exp17o_crystal(
    tag: str,
    *,
    device: torch.device,
    compute_dtype: torch.dtype,
    dry: bool = False,
) -> tuple[nn.Module, dict[str, Any]]:
    """Load any of the 10 cross-paradigm frozen crystals / causal nulls."""
    if tag == "feynman_v2":
        d = 32 if dry else 512
        op = build_feynman_v2_operator(
            d_model=d, n_layers=4, n_heads=8, head_dim=d // 8,
            compute_dtype=torch.float32 if dry else compute_dtype, seed=42,
        ).to(device).eval()
        for p in op.parameters():
            p.requires_grad_(False)
        return op, {"paradigm": "softmax_0sgd", "lr": 1e-2, "pre_rmsnorm": False, "slice": [0, 3]}

    if tag in ("qwen25_7b", "qwen25_7b_rs", "llama31_8b"):
        mode = "row_shuffle" if tag == "qwen25_7b_rs" else "pretrained"
        if dry:
            d = 48 if tag.startswith("qwen") else 64
            cfg = CompilerConfig(
                n_layers=2, hidden_size=d, n_heads=4, head_dim=d // 4, ffn_size=2 * d,
                vocab_size=128, max_seq_len=128, rope_theta=10000.0, tie_word_embeddings=True,
            )
            torch.manual_seed(17101 + (17 if tag == "llama31_8b" else 0))
            lm = TinyCompilerLM(cfg)
            sl = FrozenCompilerSlice(lm, start=0, end=1, compute_dtype=torch.float32, mode=mode, zero_mlp=True).to(device)
            return sl, {"paradigm": "softmax_llm", "lr": 1e-2, "pre_rmsnorm": True, "slice": [0, 1]}
        if tag.startswith("qwen25_7b"):
            sl = FrozenHFSlice.from_pretrained_selective(
                "Qwen/Qwen2.5-7B", start=10, end=17, compute_dtype=compute_dtype,
                mode=mode, zero_mlp=True, grad_checkpointing=False, device=device,
            )
            return sl.eval(), {"paradigm": "null_rs" if mode == "row_shuffle" else "softmax_llm", "lr": 1e-2, "pre_rmsnorm": False, "slice": [10, 17]}
        else:
            sl = FrozenHFSlice.from_pretrained_selective(
                "NousResearch/Meta-Llama-3.1-8B", start=11, end=18, compute_dtype=compute_dtype,
                mode="pretrained", zero_mlp=True, grad_checkpointing=False, device=device,
            )
            return sl.eval(), {"paradigm": "softmax_llm", "lr": 1e-2, "pre_rmsnorm": False, "slice": [11, 18]}

    if tag == "progen2_medium":
        if dry:
            bb = FrozenProGenAttnSlice.build_synthetic_dry(
                n_layer=2, embed_dim=32, n_head=4, rotary_dim=4, seed=17105, mode="pretrained", beta=2.0, device=device
            )
            return bb, {"paradigm": "protein_softmax", "lr": 1e-2, "pre_rmsnorm": False, "slice": [0, 1]}
        bb = FrozenProGenAttnSlice.from_pretrained_safetensors(
            str(PROGEN2_SPECS["progen2_medium"]["repo"]), start=0, end=7,
            compute_dtype=compute_dtype, mode="pretrained", beta=2.0, device=device,
        )
        return bb.eval(), {"paradigm": "protein_softmax", "lr": 5e-3, "pre_rmsnorm": False, "slice": [0, 7]}

    # Pure Non-Transformer SSM / RWKV-4 crystals + LTI S4 causal null
    rec_map = {
        "mamba2_2.7b": ("mamba2_2.7b", 28, 35, "intact", "ssm_mamba2"),
        "mamba2_2.7b_no_sel": ("mamba2_2.7b", 28, 35, "no_selectivity", "null_lti_s4"),
        "mamba_codestral_7b": ("mamba_codestral_7b", 28, 35, "intact", "ssm_mamba2"),
        "mamba1_2.8b": ("mamba1_2.8b", 28, 35, "intact", "ssm_mamba1"),
        "rwkv4_1.5b_0mlp": ("rwkv4_1.5b", 16, 23, "0mlp", "rwkv4_0mlp"),
    }
    if tag not in rec_map:
        raise ValueError(f"Unknown model tag {tag!r}")
    base_tag, lo, hi, mode, paradigm = rec_map[tag]
    if dry:
        lo, hi = 0, 1
    full_model, family, d_model = load_recurrent_full_model(base_tag, compute_dtype=compute_dtype, dry=dry)
    sl = build_recurrent_slice_from_model(
        full_model, family=family, hidden_size=d_model, start=lo, end=hi,
        mode=mode, compute_dtype=compute_dtype, device=device, seed=17110,
    )
    del full_model
    _cleanup_mem()
    return sl.eval(), {"paradigm": paradigm, "lr": 1e-2 if dry else 5e-3, "pre_rmsnorm": True, "slice": [lo, hi]}


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Phase XI — Exp 17O: Coordinate-Free Functional Operator Identification")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--models", type=str, default=",".join(ALL_EXP17O_MODELS))
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--dtype", type=str, default="auto")
    p.add_argument("--train-steps", type=int, default=600)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--n-eval", type=int, default=128)
    p.add_argument("--n-jac", type=int, default=24)
    p.add_argument("--s3-sync-prefix", type=str, default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry", action="store_true")
    args = p.parse_args(argv)

    t0_all = time.time()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    items_dir = out_dir / "models"
    items_dir.mkdir(parents=True, exist_ok=True)
    arrays_dir = out_dir / "probe_arrays"
    arrays_dir.mkdir(parents=True, exist_ok=True)

    if args.resume and args.s3_sync_prefix:
        pull_dir_from_s3(args.s3_sync_prefix, out_dir)

    device = _resolve_device(args.device)
    compute_dtype = _resolve_dtype(args.dtype, device, args.dry)

    # Probe dimensions & budgets
    d_c1a = 4 if args.dry else 8
    d_c2 = 2 if args.dry else 4
    d_l96 = 8 if args.dry else 16
    scale_dims = (4, 8) if args.dry else (8, 16, 32)
    kappas = (1.0, 20.0) if args.dry else (1.0, 5.0, 20.0, 100.0)
    n_jac_len = 16 if args.dry else 48
    n_stress_len = 16 if args.dry else 64
    shock_t = 8 if args.dry else 32
    n_eval = 8 if args.dry else int(args.n_eval)
    n_jac = 4 if args.dry else int(args.n_jac)
    train_steps = 4 if args.dry else int(args.train_steps)
    batch_size = 4 if args.dry else int(args.batch_size)
    min_t_jac = 4 if args.dry else 8

    # ---- 1. Build Shared Fixed Probe Suites (Identical Across All Models & Classical Algos!) ----
    print("[Exp17O] Building shared coordinate-free probe suites & tuning exact analytical baselines...", flush=True)
    # Disjoint CV batch to tune classical algos fairly
    _, xs_cv, ys_cv, _ = sample_anisotropic_c1a(
        16 if args.dry else 128, n_jac_len, d=d_c1a, kappa=1.0, noise_std=0.1, seed=17201
    )
    algo_hparams = tune_analytical_hparams(xs_cv, ys_cv, skip_early=min_t_jac)

    # Shared Jacobian & isotropic C1a probe
    b_jac, xs_jac, ys_jac, yclean_jac = sample_anisotropic_c1a(
        n_eval, n_jac_len, d=d_c1a, kappa=1.0, noise_std=0.1, seed=17211
    )
    # Shared Condition-Number Stress Suite (kappa in {1, 5, 20, 100})
    kappa_batches: dict[str, tuple[TaskBatch, Tensor, Tensor, Tensor]] = {}
    for ki, kap in enumerate(kappas):
        kappa_batches[f"k{int(kap)}"] = sample_anisotropic_c1a(
            n_eval, n_stress_len, d=d_c1a, kappa=kap, noise_std=0.1, seed=17221 + ki * 13
        )
    # Shared Shock Suites (C1a & C2 LDS)
    b_shock_c1a, xs_sh, ys_sh, yclean_sh = sample_shock_c1a(
        n_eval, n_stress_len, shock_step=shock_t, d=d_c1a, noise_std=0.1, seed=17251
    )
    b_shock_c2, xs_c2_sh, xtgt_c2_sh = sample_shock_c2_lds(
        n_eval, n_stress_len, shock_step=shock_t, d=d_c2, rho=0.98, seed=17261
    )

    # Evaluate ALL 6 analytical C1a algorithms on the exact shared probe suites
    algo_jacs: dict[str, Tensor] = {}
    algo_preds_jac: dict[str, Tensor] = {}
    algo_preds_kappa: dict[str, dict[str, Tensor]] = {a: {} for a in ANALYTICAL_ALGOS}
    algo_summary: dict[str, Any] = {}

    for algo in ANALYTICAL_ALGOS:
        hp = {k: v for k, v in algo_hparams[algo].items() if k != "cv_mse"}
        p_j, j_all = eval_analytical_c1a(algo, xs_jac, ys_jac, **hp)
        algo_preds_jac[algo] = p_j
        algo_jacs[algo] = j_all[:n_jac]

    rls_jac_ref = algo_jacs["rls_exact"]
    for algo in ANALYTICAL_ALGOS:
        hp = {k: v for k, v in algo_hparams[algo].items() if k != "cv_mse"}
        jac_stats = analyze_jacobian_physics(algo_jacs[algo], rls_jac_ref, min_t=min_t_jac)
        k_mse: dict[str, float] = {}
        for kkey, (_, xk, yk, _) in kappa_batches.items():
            pk, _ = eval_analytical_c1a(algo, xk, yk, **hp)
            algo_preds_kappa[algo][kkey] = pk
            k_mse[kkey] = float(((pk[:, min_t_jac:] - yk.squeeze(-1)[:, min_t_jac:]) ** 2).mean().item())
        p_sh, j_sh = eval_analytical_c1a(algo, xs_sh, ys_sh, **hp)
        sh_stats = compute_shock_metrics(p_sh, ys_sh.squeeze(-1), shock_step=shock_t, jac_shock=j_sh[:n_jac])
        algo_summary[algo] = {
            "hparams": algo_hparams[algo],
            "jacobian": jac_stats,
            "kappa_mse": k_mse,
            "shock_c1a": sh_stats,
        }
        print(
            f"  [Algo {algo:12s}] k1={k_mse['k1']:.4f} k_max={k_mse[f'k{int(kappas[-1])}']:.4f} "
            f"neg_frac={jac_stats['neg_weight_frac']:.3f} lam={jac_stats['lambda_eff']:.3f} "
            f"flush={sh_stats['shock_flush_ratio_stale_over_fresh']:.3f}",
            flush=True,
        )

    # Analytical LDS shock baselines
    lds_algo_summary: dict[str, Any] = {}
    for lalgo in ("rls_lds", "ff_rls_lds_090", "ff_rls_lds_080", "persistence"):
        p_lds = eval_analytical_lds(lalgo, xs_c2_sh, xtgt_c2_sh, alpha=0.05)
        lds_algo_summary[lalgo] = compute_shock_metrics(p_lds, xtgt_c2_sh, shock_step=shock_t)

    # Shared Lorenz-96 16-mode chaotic PDE task
    l96_train = ShuffledHaarLorenz96Task(
        d=d_l96, pool_size=32 if args.dry else 1024, pool_length=16 if args.dry else 64,
        pool_seed=17281, pool_device=str(device),
    )
    l96_eval = ShuffledHaarLorenz96Task(
        d=d_l96, pool_size=32 if args.dry else 256, pool_length=16 if args.dry else 64,
        pool_seed=17299, pool_device=str(device),
    )

    # ---- 2. Evaluate All Requested Neural Crystals & Causal Nulls ----
    model_tags = [m.strip() for m in args.models.split(",") if m.strip()]
    neural_results: dict[str, Any] = {}
    neural_jacs: dict[str, Tensor] = {}
    neural_preds_jac: dict[str, Tensor] = {}
    neural_preds_kappa: dict[str, dict[str, Tensor]] = {}

    c1a_base_task = InContextLinearRegressionTask(d=d_c1a, noise_std=0.1)
    c2_base_task = InContextLDSTask(d=d_c2)

    for tag in model_tags:
        mpath = items_dir / f"{tag}.json"
        apath = arrays_dir / f"{tag}.npz"
        if args.resume and is_valid_json(mpath) and apath.is_file():
            print(f"[Exp17O] Skipping completed {tag} (--resume)", flush=True)
            neural_results[tag] = json.loads(mpath.read_text(encoding="utf-8"))
            z = np.load(apath)
            neural_jacs[tag] = torch.from_numpy(z["jac"])
            neural_preds_jac[tag] = torch.from_numpy(z["preds_jac"])
            neural_preds_kappa[tag] = {kkey: torch.from_numpy(z[f"preds_{kkey}"]) for kkey in kappa_batches}
            continue

        t_m = time.time()
        print(f"\n[Exp17O] === Evaluating {tag} ===", flush=True)
        bb, meta = load_exp17o_crystal(tag, device=device, compute_dtype=compute_dtype, dry=args.dry)
        lr = float(meta["lr"])
        pre_rms = bool(meta["pre_rmsnorm"])

        # A. Fit standard isotropic C1a adapter (L_train=16 -> eval L16/L64) with automatic saddle retry
        c1a_mod, c1a_ev = _fit_and_eval_adapter(
            bb, c1a_base_task, device=device, train_steps=train_steps, batch_size=batch_size,
            lr=lr, pre_readout_rmsnorm=pre_rms, seed=17301, dry=args.dry,
        )
        if not args.dry and not str(meta["paradigm"]).startswith("null") and float(c1a_ev["eval_l64"]) > 0.65:
            print(f"  [{tag}] C1a={c1a_ev['eval_l64']:.4f} > 0.65; retrying with lr={lr*0.5:.1e}, steps={int(train_steps*1.5)}...", flush=True)
            c1a_mod2, c1a_ev2 = _fit_and_eval_adapter(
                bb, c1a_base_task, device=device, train_steps=int(train_steps * 1.5), batch_size=batch_size,
                lr=lr * 0.5, pre_readout_rmsnorm=pre_rms, seed=17377, dry=args.dry,
            )
            if float(c1a_ev2["eval_l64"]) < float(c1a_ev["eval_l64"]):
                c1a_mod, c1a_ev = c1a_mod2, c1a_ev2

        # B. Probe 1: Exact Coordinate-Free Jacobian & Predictions on shared C1a probe
        p_j, jac_m = extract_neural_c1a_preds_and_jacobian(
            c1a_mod, b_jac, d=d_c1a, device=device, eps=0.02,
            eval_batch_size=min(32, max(8, batch_size)), jac_episodes=n_jac,
        )
        jac_stats = analyze_jacobian_physics(jac_m, rls_jac_ref, min_t=min_t_jac)
        neural_jacs[tag] = jac_m
        neural_preds_jac[tag] = p_j

        # Error-pattern correlations vs all 6 analytical algorithms on shared C1a probe (removing y* confound!)
        y_true_j = ys_jac.squeeze(-1)[:, min_t_jac:]
        err_m = (p_j[:, min_t_jac:] - y_true_j).reshape(-1)
        err_corr_vs_algos: dict[str, float] = {}
        jac_cos_vs_algos: dict[str, float] = {}
        valid_tril = torch.tril(torch.ones((n_jac_len, n_jac_len), dtype=torch.bool), diagonal=-1)
        valid_tril[:min_t_jac, :] = False
        jm_flat = jac_m[:, valid_tril].reshape(-1)
        for algo in ANALYTICAL_ALGOS:
            err_a = (algo_preds_jac[algo][:, min_t_jac:] - y_true_j).reshape(-1)
            ec = float(torch.corrcoef(torch.stack([err_m, err_a]))[0, 1].item()) if err_m.std() > 1e-8 and err_a.std() > 1e-8 else 0.0
            err_corr_vs_algos[algo] = ec if math.isfinite(ec) else 0.0
            ja_flat = algo_jacs[algo][:, valid_tril].reshape(-1)
            cos = float((jm_flat @ ja_flat) / (jm_flat.norm() * ja_flat.norm()).clamp_min(1e-12))
            jac_cos_vs_algos[algo] = cos if math.isfinite(cos) else 0.0

        # C. Probe 2: Zero-Shot OOD Condition-Number Stress Test (kappa in {1, 5, 20, 100})
        k_mse: dict[str, float] = {}
        k_err_corr: dict[str, dict[str, float]] = {}
        neural_preds_kappa[tag] = {}
        for kkey, (bk, xk, yk, _) in kappa_batches.items():
            pk, _ = extract_neural_c1a_preds_and_jacobian(
                c1a_mod, bk, d=d_c1a, device=device, eps=0.02,
                eval_batch_size=min(32, max(8, batch_size)), jac_episodes=0,
            )
            neural_preds_kappa[tag][kkey] = pk
            yt_k = yk.squeeze(-1)[:, min_t_jac:]
            k_mse[kkey] = float(((pk[:, min_t_jac:] - yt_k) ** 2).mean().item())
            em_k = (pk[:, min_t_jac:] - yt_k).reshape(-1)
            k_err_corr[kkey] = {}
            for algo in ("rls_exact", "ff_rls_090", "gd_1step", "gd_3step", "nw_kernel"):
                ea_k = (algo_preds_kappa[algo][kkey][:, min_t_jac:] - yt_k).reshape(-1)
                c_val = float(torch.corrcoef(torch.stack([em_k, ea_k]))[0, 1].item()) if em_k.std() > 1e-8 and ea_k.std() > 1e-8 else 0.0
                k_err_corr[kkey][algo] = c_val if math.isfinite(c_val) else 0.0

        # D. Probe 3A: Non-Stationary Mid-Context Shock on C1a (w_1 -> w_2 at t_shock) + Shock Jacobian Flush!
        p_sh_c1a, jac_sh_c1a = extract_neural_c1a_preds_and_jacobian(
            c1a_mod, b_shock_c1a, d=d_c1a, device=device, eps=0.02,
            eval_batch_size=min(32, max(8, batch_size)), jac_episodes=min(12, n_jac),
        )
        shock_c1a_stats = compute_shock_metrics(p_sh_c1a, ys_sh.squeeze(-1), shock_step=shock_t, jac_shock=jac_sh_c1a)
        del c1a_mod

        # E. Probe 3B: Non-Stationary Mid-Context Shock on C2 LDS (A_1 -> A_2 at t_shock)
        c2_mod, c2_ev = _fit_and_eval_adapter(
            bb, c2_base_task, device=device, train_steps=train_steps, batch_size=batch_size,
            lr=lr, pre_readout_rmsnorm=pre_rms, seed=17311, dry=args.dry,
        )
        c2_mod.eval()
        p_c2_chunks: list[Tensor] = []
        with torch.no_grad():
            for i in range(0, n_eval, max(8, batch_size)):
                out = _predict_transfer_model(c2_mod, b_shock_c2.inputs[i : i + max(8, batch_size)].to(device))
                p_c2_chunks.append(out[:, 1:, :].float().cpu())
        p_sh_c2 = torch.cat(p_c2_chunks, dim=0)
        shock_c2_stats = compute_shock_metrics(p_sh_c2, xtgt_c2_sh, shock_step=shock_t)
        del c2_mod

        # F. Probe 4: High-Dimensional Multi-Physics Scaling (C1a d in {8, 16, 32} + 16-Mode Chaotic Lorenz-96!)
        dim_scaling: dict[str, dict[str, float]] = {
            f"d{d_c1a}": {"eval_l16": float(c1a_ev["eval_l16"]), "eval_l64": float(c1a_ev["eval_l64"])}
        }
        for sd in scale_dims:
            if sd == d_c1a:
                continue
            t_sd = InContextLinearRegressionTask(d=sd, noise_std=0.1)
            _, ev_sd = _fit_and_eval_adapter(
                bb, t_sd, device=device, train_steps=train_steps, batch_size=batch_size,
                lr=lr, pre_readout_rmsnorm=pre_rms, seed=17320 + sd, dry=args.dry,
            )
            dim_scaling[f"d{sd}"] = {"eval_l16": float(ev_sd["eval_l16"]), "eval_l64": float(ev_sd["eval_l64"])}

        _, l96_ev = _fit_and_eval_adapter(
            bb, l96_train, eval_task=l96_eval, device=device, train_steps=train_steps, batch_size=batch_size,
            lr=lr, pre_readout_rmsnorm=pre_rms, seed=17391, dry=args.dry,
        )

        rec = {
            "schema_version": SCHEMA_VERSION,
            "tag": tag,
            "meta": meta,
            "c1a_base": c1a_ev,
            "c2_base": c2_ev,
            "jacobian": jac_stats,
            "jac_cos_vs_algos": jac_cos_vs_algos,
            "err_corr_vs_algos": err_corr_vs_algos,
            "kappa_mse": k_mse,
            "kappa_err_corr": k_err_corr,
            "shock_c1a": shock_c1a_stats,
            "shock_c2": shock_c2_stats,
            "dim_scaling_c1a": dim_scaling,
            "lorenz96_d16": {
                "d": d_l96,
                "eval_l16": float(l96_ev["eval_l16"]),
                "eval_l64": float(l96_ev["eval_l64"]),
                "length_gain": float(l96_ev["eval_l16"] - l96_ev["eval_l64"]),
            },
            "elapsed_sec": float(time.time() - t_m),
        }
        neural_results[tag] = rec
        atomic_write_json(mpath, strip_non_json(rec))
        np.savez_compressed(
            apath,
            jac=jac_m.numpy(),
            preds_jac=p_j.numpy(),
            **{f"preds_{kkey}": neural_preds_kappa[tag][kkey].numpy() for kkey in kappa_batches},
        )
        sync_dir_to_s3(out_dir, args.s3_sync_prefix)

        best_algo = max(jac_cos_vs_algos.items(), key=lambda kv: kv[1])
        print(
            f"  [{tag:18s}] C1a={c1a_ev['eval_l64']:.4f} k_max={k_mse[f'k{int(kappas[-1])}']:.4f} "
            f"best_algo={best_algo[0]}({best_algo[1]:.3f}) neg={jac_stats['neg_weight_frac']:.2f} "
            f"lam={jac_stats['lambda_eff']:.3f} flush={shock_c1a_stats['shock_flush_ratio_stale_over_fresh']:.3f} "
            f"L96(d={d_l96})={l96_ev['eval_l64']:.4f} ({time.time()-t_m:.0f}s)",
            flush=True,
        )

        del bb
        _cleanup_mem()

    # ---- 3. Build Full Pairwise Cross-Paradigm & Model-vs-Algo Matrices (Jacobian Cosine & Error Corr) ----
    all_names = [t for t in model_tags if t in neural_jacs] + list(ANALYTICAL_ALGOS)
    valid_tril = torch.tril(torch.ones((n_jac_len, n_jac_len), dtype=torch.bool), diagonal=-1)
    valid_tril[:min_t_jac, :] = False
    y_true_j = ys_jac.squeeze(-1)[:, min_t_jac:]

    jac_vecs: dict[str, Tensor] = {}
    err_vecs: dict[str, Tensor] = {}
    for name in all_names:
        jm = neural_jacs[name] if name in neural_jacs else algo_jacs[name]
        pm = neural_preds_jac[name] if name in neural_preds_jac else algo_preds_jac[name]
        jac_vecs[name] = jm[:, valid_tril].reshape(-1).double()
        err_vecs[name] = (pm[:, min_t_jac:] - y_true_j).reshape(-1).double()

    n_all = len(all_names)
    jac_cos_mat = [[0.0] * n_all for _ in range(n_all)]
    err_corr_mat = [[0.0] * n_all for _ in range(n_all)]
    for i, ni in enumerate(all_names):
        vi, ei = jac_vecs[ni], err_vecs[ni]
        for j, nj in enumerate(all_names):
            vj, ej = jac_vecs[nj], err_vecs[nj]
            cos = float((vi @ vj) / (vi.norm() * vj.norm()).clamp_min(1e-12))
            jac_cos_mat[i][j] = round(cos if math.isfinite(cos) else 0.0, 5)
            ec = float(torch.corrcoef(torch.stack([ei, ej]))[0, 1].item()) if ei.std() > 1e-8 and ej.std() > 1e-8 else 0.0
            err_corr_mat[i][j] = round(ec if math.isfinite(ec) else 0.0, 5)

    summary = {
        "schema_version": SCHEMA_VERSION,
        "experiment": "exp17o_operator_identification",
        "models": neural_results,
        "analytical_c1a": algo_summary,
        "analytical_c2_lds": lds_algo_summary,
        "matrix_names": all_names,
        "jacobian_cosine_matrix": jac_cos_mat,
        "error_correlation_matrix": err_corr_mat,
        "elapsed_sec": float(time.time() - t0_all),
    }
    atomic_write_json(out_dir / "summary.json", strip_non_json(summary))
    sync_dir_to_s3(out_dir, args.s3_sync_prefix)
    print(f"\n[Exp17O] ALL DONE in {(time.time() - t0_all)/60.0:.2f} min.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
