#!/usr/bin/env python3
"""Phase VIII — Exp 17J: Zero-Shot Cross-Family Closed-Loop Robotics Policy Teleportation
via Zero-Text Synthetic Test-Tone Orthogonal Gauges (O(d_A, d_B) x R_+).

Tests the ultimate physical consequence of Platonic Operator universality:
  1. Construct a canonical D_bus=32 synthetic open-loop Gaussian test-tone stream
     (C1a(d=12) + C2_a(d=8) + C2_b(d=8) + AR1(3) — ZERO robotics kinematics, ZERO
     closed-loop control, ZERO language tokens!).
  2. Independently fit a linear bus adapter W_bus^M: R^32 -> R^{d_M} on each frozen
     0%-MLP Attention crystal M in {Qwen2.5-7B (3584), Llama-3.1-8B (4096),
     Qwen3-30B-A3B (2048), 0-SGD Feynman v2 (512)} plus RowShuffle controls.
  3. On paired synthetic test-tone + isotropic Gaussian trajectories (ZERO robotics data),
     fit exact fp64 Rectangular Orthogonal Procrustes gauges:
       - Output gauge R_out in O(d_B, d_A) mapping RMSNorm(F_B(W_bus^B Z)) -> RMSNorm(F_A(W_bus^A Z))
       - Input  gauge R_in  in O(d_A, d_B) mapping W_bus^A Z -> W_bus^B Z
       - Ridge linear gauge M_ridge (GL(d) diagnostic)
       - Dual-gauge negative control: real English WikiText-2 *Plato's Key* R_platos_key
       - Null geometry control: n=5 Haar random orthogonal draws R_rand
  4. Train closed-loop nonlinear adaptive robotics controllers (CLArm2LinkEnv: 2-link arm
     with mid-episode payload & friction shocks; CLQuad2DEnv: 2D quadrotor with mid-flight
     40% asymmetric rotor failure & wind gusts) via on-policy Computed-Torque DAgger ONLY
     on Source Qwen2.5-7B Attn-Only (d=3584), with sensor encoder W_in^A = W_bus^A @ M_obs
     on the canonical 32-dim Platonic bus.
  5. ZERO-SHOT TELEPORT BOTH (W_in, W_out) onto unseen target families Llama-3.1-8B (4096),
     Qwen3-30B-A3B (2048), and 0-SGD Feynman v2 (512) with ZERO target robotics episodes,
     ZERO target gradient steps, and ZERO text tokens — evaluating live closed-loop flight
     across 64 unseen shock episodes against Native Target Ceiling, R_platos_key (English),
     R_rand (Haar), RowShuffle(Target), NominalPD, FF-RLS, and exact Oracle!
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from studies.borrowed_geometry.lib.backbones import FrozenHFSlice, evict_hf_model_cache
from studies.borrowed_geometry.lib.exp15a_feynman_procrustes import build_feynman_v2_operator
from studies.borrowed_geometry.lib.exp17_schema import SCHEMA_VERSION, atomic_write_json
from studies.borrowed_geometry.lib.exp17a_physics import is_valid_json, strip_non_json, sync_dir_to_s3
from studies.borrowed_geometry.lib.exp17b_von_neumann import load_wikitext_passages
from studies.borrowed_geometry.lib.exp17c_gauge_teleport import (
    calibrate_affine_for_fixed_rotation,
    extract_midpoint_states_mode,
    fit_exact_procrustes_gauge,
)
from studies.borrowed_geometry.lib.exp9_compiler import CompilerConfig, FrozenCompilerSlice, TinyCompilerLM
from studies.borrowed_geometry.lib.exp9_robotics import (
    CLArm2LinkEnv,
    CLQuad2DEnv,
    ForgettingFactorRLSController,
    FrozenControllerWrapper,
    NominalPDController,
    OracleController,
    evaluate_closed_loop_controller,
    export_demo_trajectories,
    train_closed_loop_dagger,
)
from studies.borrowed_geometry.lib.tasks import TaskBatch

__all__ = [
    "D_BUS",
    "MODEL_SPECS",
    "SyntheticTestToneBusTask",
    "AffineGaugeLayer",
    "BusCoupledControllerModel",
    "train_bus_adapter_on_test_tone",
    "fit_zero_text_bus_gauges",
    "build_teleported_controller",
    "build_parser",
    "main",
]

D_BUS = 32
DEFAULT_CONTEXT_LEN = 32

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "qwen25_7b": {
        "repo": "Qwen/Qwen2.5-7B",
        "slice": (10, 17),
        "mid_layer": 17,
        "hidden_size": 3584,
        "kind": "hf",
    },
    "llama31_8b": {
        "repo": "NousResearch/Meta-Llama-3.1-8B",
        "slice": (11, 18),
        "mid_layer": 18,
        "hidden_size": 4096,
        "kind": "hf",
    },
    "qwen3_30b": {
        "repo": "Qwen/Qwen3-30B-A3B-Base",
        "slice": (16, 23),
        "mid_layer": 23,
        "hidden_size": 2048,
        "kind": "hf",
    },
    "feynman_v2": {
        "repo": "feynman_v2",
        "slice": (0, 1),
        "mid_layer": 1,
        "hidden_size": 512,
        "kind": "feynman_v2",
    },
}


def _cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _rms_norm(x: Tensor, eps: float = 1e-6) -> Tensor:
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)


class SyntheticTestToneBusTask:
    """Pure synthetic open-loop Gaussian multi-task test tone spanning ALL 32 bus channels.

    ZERO robotics kinematics, ZERO closed-loop feedback, ZERO text tokens:
      - Channels  0..12 (13d): In-context linear regression C1a(d=12): [x_t (12d), y_{t-1}] -> y_t
      - Channels 13..20 ( 8d): Haar-orthogonal LDS C2_a(d=8): x_{t+1} = 0.98 Q_a x_t + eps
      - Channels 21..28 ( 8d): Haar-orthogonal LDS C2_b(d=8): x_{t+1} = 0.95 Q_b x_t + eps
      - Channels 29..31 ( 3d): Pure Gaussian AR(1) shift copy: u_t -> u_{t-1}
    Total input_dim = 32, output_dim = 1 + 8 + 8 + 3 = 20.
    """

    input_dim: int = D_BUS
    output_dim: int = 20

    @staticmethod
    def _sample_haar_orth(B: int, d: int, gen: torch.Generator) -> Tensor:
        A = torch.randn((B, d, d), generator=gen, dtype=torch.float32)
        Q, R = torch.linalg.qr(A)
        diag = torch.diagonal(R, dim1=-2, dim2=-1)
        signs = torch.where(diag >= 0, torch.ones_like(diag), -torch.ones_like(diag))
        return Q * signs.unsqueeze(-2)

    def sample_batch(self, batch_size: int, length: int, *, seed: int) -> TaskBatch:
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        B, T = int(batch_size), int(length)

        # 1. C1a(d=12): x_t ~ N(0, I_12), y_t = (w^T x_t) / sqrt(12) + 0.1 eps
        x1 = torch.randn((B, T, 12), generator=gen)
        w1 = torch.randn((B, 12, 1), generator=gen) / math.sqrt(12.0)
        y1 = (x1 @ w1).squeeze(-1) + 0.1 * torch.randn((B, T), generator=gen)  # [B, T]
        y1_prev = torch.zeros((B, T, 1))
        y1_prev[:, 1:, 0] = y1[:, :-1]

        # 2. C2_a(d=8): x_{t+1} = 0.98 Q_a x_t + 0.15 eps
        Qa = self._sample_haar_orth(B, 8, gen)
        xa = torch.zeros((B, T + 1, 8))
        xa[:, 0, :] = torch.randn((B, 8), generator=gen)
        for t in range(T):
            xa[:, t + 1, :] = 0.98 * torch.bmm(Qa, xa[:, t, :].unsqueeze(-1)).squeeze(-1) + 0.15 * torch.randn((B, 8), generator=gen)
        xa_in, xa_tgt = xa[:, :T, :], xa[:, 1:, :]

        # 3. C2_b(d=8): x_{t+1} = 0.95 Q_b x_t + 0.15 eps
        Qb = self._sample_haar_orth(B, 8, gen)
        xb = torch.zeros((B, T + 1, 8))
        xb[:, 0, :] = torch.randn((B, 8), generator=gen)
        for t in range(T):
            xb[:, t + 1, :] = 0.95 * torch.bmm(Qb, xb[:, t, :].unsqueeze(-1)).squeeze(-1) + 0.15 * torch.randn((B, 8), generator=gen)
        xb_in, xb_tgt = xb[:, :T, :], xb[:, 1:, :]

        # 4. AR(1) lag-1 copy (3d)
        u = torch.randn((B, T, 3), generator=gen)
        u_prev = torch.zeros((B, T, 3))
        u_prev[:, 1:, :] = u[:, :-1, :]

        inp = torch.cat([x1, y1_prev, xa_in, xb_in, u], dim=-1)  # [B, T, 32]
        tgt = torch.cat([y1.unsqueeze(-1), xa_tgt, xb_tgt, u_prev], dim=-1)  # [B, T, 20]
        mask = torch.zeros((B, T), dtype=torch.float32)
        mask[:, T // 2 :] = 1.0  # Supervise second half (in-context prediction)
        return TaskBatch(inputs=inp, targets=tgt, mask=mask, length=T)


class AffineGaugeLayer(nn.Module):
    """Frozen affine map ``h_out = F.linear(h_in, S, b)`` (S = s * R^T for rigid O(d) x R_+)."""

    def __init__(self, S: Tensor, b: Tensor):
        super().__init__()
        self.register_buffer("S", S.detach().to(dtype=torch.float32).contiguous())
        self.register_buffer("b", b.detach().to(dtype=torch.float32).contiguous())

    def forward(self, x: Tensor) -> Tensor:
        return F.linear(x.float(), self.S, self.b)


class BusCoupledControllerModel(nn.Module):
    """Compatible with ``exp9_robotics.FrozenControllerWrapper`` and ``train_closed_loop_dagger``.

    Forward pipeline:
      ``z = obs_to_bus(x)`` (18 -> 32)
      ``h_in = W_bus(z)`` (32 -> d_model, FROZEN synthetic test-tone bus!)
      ``h_out = RMSNorm(backbone(h_in))`` (100% FROZEN 0%-MLP Attention crystal!)
      ``pred = decoder(h_out)`` (d_model -> 2)
    """

    def __init__(
        self,
        backbone: nn.Module,
        w_bus: nn.Linear,
        input_dim: int,
        output_dim: int,
        *,
        bus_rms_weight: float = 0.02,
        seed: int = 42,
    ):
        super().__init__()
        torch.manual_seed(int(seed))
        self.backbone = backbone
        self.backbone.eval()
        for p in self.backbone.parameters():
            p.requires_grad_(False)

        self.w_bus = copy.deepcopy(w_bus)
        for p in self.w_bus.parameters():
            p.requires_grad_(False)

        d_bus = int(self.w_bus.in_features)
        d_model = int(self.w_bus.out_features)
        self.obs_to_bus = nn.Linear(int(input_dim), d_bus, bias=True)
        # Expose .input_enc so _predict_raw_transfer in exp9_robotics.py works natively!
        self.input_enc = nn.Sequential(self.obs_to_bus, self.w_bus)
        self.pre_readout_rmsnorm = True
        self.decoder = nn.Linear(d_model, int(output_dim), bias=True)
        self.bus_rms_weight = float(bus_rms_weight)

    def forward(self, batch: TaskBatch) -> tuple[Tensor, Tensor]:
        x = batch.inputs.float()
        z = self.obs_to_bus(x)
        h_in = self.w_bus(z)
        h = self.backbone(h_in).float()
        h = _rms_norm(h)
        preds = self.decoder(h).float()
        sq = (preds - batch.targets.float()).pow(2).mean(dim=-1)
        m = batch.mask.float()
        mse = (sq * m).sum() / m.sum().clamp_min(1.0)
        # Keep bus excitations z on the unit-RMS sphere where test-tone gauges were calibrated!
        rms_pen = (z.pow(2).mean() - 1.0).pow(2)
        loss = mse + self.bus_rms_weight * rms_pen
        return loss, preds


class TeleportedControllerModel(nn.Module):
    """Zero-shot teleported closed-loop controller on Target Backbone B (ZERO target grad steps!).

    Compatible natively with ``exp9_robotics.FrozenControllerWrapper`` and ``_predict_raw_transfer``.
    """

    def __init__(
        self,
        target_backbone: nn.Module,
        input_enc: nn.Module,
        output_gauge: AffineGaugeLayer,
        src_decoder: nn.Linear,
    ):
        super().__init__()
        self.backbone = target_backbone
        self.backbone.eval()
        self.input_enc = input_enc
        self.pre_readout_rmsnorm = True
        self.decoder = nn.Sequential(output_gauge, copy.deepcopy(src_decoder))
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()


def train_bus_adapter_on_test_tone(
    backbone: nn.Module,
    *,
    d_model: int,
    steps: int = 1200,
    batch_size: int = 64,
    seq_len: int = DEFAULT_CONTEXT_LEN,
    lr: float = 3e-3,
    device: torch.device,
    seed: int = 17960,
    label: str = "model",
) -> tuple[nn.Linear, dict[str, float]]:
    """Train ONLY a linear bus map ``W_bus: R^32 -> R^{d_model}`` on pure synthetic test tones
    (ZERO robotics data, ZERO text tokens!).
    """
    backbone.eval()
    for p in backbone.parameters():
        p.requires_grad_(False)

    task = SyntheticTestToneBusTask()
    torch.manual_seed(int(seed))
    w_bus = nn.Linear(D_BUS, int(d_model), bias=True).to(device)
    # Orthogonal-scaled init so all 32 bus channels start cleanly conditioned
    nn.init.orthogonal_(w_bus.weight)
    with torch.no_grad():
        w_bus.weight.mul_(0.5)
        w_bus.bias.zero_()
    readout = nn.Linear(int(d_model), task.output_dim, bias=True).to(device)

    opt = torch.optim.AdamW(list(w_bus.parameters()) + list(readout.parameters()), lr=float(lr), weight_decay=1e-3)
    t0 = time.time()
    last_mse = 0.0
    for step in range(1, int(steps) + 1):
        prog = float(step - 1) / float(max(steps - 1, 1))
        cur_lr = float(lr) * (0.05 + 0.475 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        batch = task.sample_batch(batch_size, seq_len, seed=int(seed) * 10000 + step)
        x = batch.inputs.to(device)
        y = batch.targets.to(device)
        m = batch.mask.to(device)

        opt.zero_grad(set_to_none=True)
        h = backbone(w_bus(x)).float()
        pred = readout(_rms_norm(h))
        sq = (pred - y).pow(2).mean(dim=-1)
        loss = (sq * m).sum() / m.sum().clamp_min(1.0)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(w_bus.parameters()) + list(readout.parameters()), 1.0)
        opt.step()
        last_mse = float(loss.item())

    # Evaluate on held-out synthetic test tones (C1a + C2 + AR1)
    with torch.no_grad():
        eb = task.sample_batch(128, seq_len, seed=int(seed) + 999999)
        eh = _rms_norm(backbone(w_bus(eb.inputs.to(device))).float())
        ep = readout(eh)
        ey = eb.targets.to(device)
        em = eb.mask.to(device)
        eval_total = float((((ep - ey).pow(2).mean(dim=-1)) * em).sum() / em.sum().clamp_min(1.0))
        eval_c1a = float((((ep[:, :, :1] - ey[:, :, :1]).pow(2).squeeze(-1)) * em).sum() / em.sum().clamp_min(1.0))
        eval_c2a = float((((ep[:, :, 1:9] - ey[:, :, 1:9]).pow(2).mean(dim=-1)) * em).sum() / em.sum().clamp_min(1.0))

    w_bus.eval()
    for p in w_bus.parameters():
        p.requires_grad_(False)
    meta = {
        "train_final_mse": last_mse,
        "eval_total_mse": eval_total,
        "eval_c1a_mse": eval_c1a,
        "eval_c2a_mse": eval_c2a,
        "elapsed_sec": float(time.time() - t0),
    }
    print(f"[Exp17J Bus {label}] test-tone eval_total={eval_total:.4f} c1a={eval_c1a:.4f} c2a={eval_c2a:.4f} ({meta['elapsed_sec']:.1f}s)", flush=True)
    return w_bus, meta


@torch.no_grad()
def _collect_synthetic_probe_states(
    backbone: nn.Module,
    w_bus: nn.Linear,
    *,
    n_tone: int = 128,
    n_iso: int = 128,
    seq_len: int = DEFAULT_CONTEXT_LEN,
    batch_size: int = 32,
    device: torch.device,
    seed: int = 17970,
) -> tuple[Tensor, Tensor]:
    """Collect paired synthetic input embeddings X = W_bus(Z) and unit-RMS outputs H = RMSNorm(F(X))
    using ZERO robotics data and ZERO text tokens!
    """
    task = SyntheticTestToneBusTask()
    tb = task.sample_batch(n_tone, seq_len, seed=int(seed)).inputs  # [n_tone, T, 32]
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 777)
    zb = torch.randn((n_iso, seq_len, D_BUS), generator=gen)  # pure unit-RMS isotropic white noise!
    Z = torch.cat([tb, zb], dim=0)  # [N, T, 32]

    xs: list[Tensor] = []
    hs: list[Tensor] = []
    backbone.eval()
    w_bus.eval()
    for s in range(0, Z.shape[0], int(batch_size)):
        z_c = Z[s : s + int(batch_size)].to(device)
        x_c = w_bus(z_c).float()
        h_c = _rms_norm(backbone(x_c).float())
        # Use second half (t >= T//2) where in-context operator is active (matches closed-loop K=32!)
        xs.append(x_c[:, seq_len // 2 :, :].cpu())
        hs.append(h_c[:, seq_len // 2 :, :].cpu())
    return torch.cat(xs, dim=0), torch.cat(hs, dim=0)


def _fit_ridge_map(H_src: Tensor, H_tgt: Tensor, *, ridge_rel: float = 0.05) -> dict[str, Tensor | float]:
    """Closed-form fp64 Ridge linear map H_src -> H_tgt (GL(d) diagnostic upper bound)."""
    X = H_src.reshape(-1, H_src.shape[-1]).double().cpu()
    Y = H_tgt.reshape(-1, H_tgt.shape[-1]).double().cpu()
    mu_x = X.mean(dim=0)
    mu_y = Y.mean(dim=0)
    Xc = X - mu_x
    Yc = Y - mu_y
    d_x = Xc.shape[1]
    XtX = Xc.T @ Xc
    lam = float(ridge_rel) * float(torch.trace(XtX).item()) / max(d_x, 1)
    XtX.diagonal().add_(max(lam, 1e-6))
    W = torch.linalg.solve(XtX, Xc.T @ Yc)  # [d_src, d_tgt]
    b = mu_y - mu_x @ W
    pred = X @ W + b
    sst = float(Yc.pow(2).sum().item())
    sse = float((Y - pred).pow(2).sum().item())
    r2 = float(1.0 - sse / max(sst, 1e-12))
    return {
        "S": W.T.float().contiguous(),
        "b": b.float().contiguous(),
        "fit_r2": r2,
    }


def fit_zero_text_bus_gauges(
    X_src: Tensor,
    H_src: Tensor,
    X_tgt: Tensor,
    H_tgt: Tensor,
    *,
    n_rand_draws: int = 5,
    seed: int = 17980,
) -> dict[str, Any]:
    """Fit exact fp64 Rectangular Orthogonal Procrustes gauges strictly from synthetic test-tone states:
      - ``in_proc``  : X_src -> X_tgt (R_in in O(d_src, d_tgt) x R_+)
      - ``out_proc`` : H_tgt -> H_src (R_out in O(d_tgt, d_src) x R_+, BOTH ols and iso scales)
      - ``out_ridge``: H_tgt -> H_src (GL(d) Ridge upper bound)
      - ``out_rand`` : n_rand_draws Haar random orthogonal matrices in O(d_tgt, d_src)
    """
    in_proc = fit_exact_procrustes_gauge(X_src, X_tgt, scale_mode="iso")
    out_proc_ols = fit_exact_procrustes_gauge(H_tgt, H_src, scale_mode="ols")
    out_proc_iso = fit_exact_procrustes_gauge(H_tgt, H_src, scale_mode="iso")
    out_ridge = _fit_ridge_map(H_tgt, H_src, ridge_rel=0.05)

    # Haar random orthogonal null draws in O(d_tgt, d_src) calibrated to identical domain mean/RMS
    d_tgt = int(H_tgt.shape[-1])
    d_src = int(H_src.shape[-1])
    Ht_2d = H_tgt.reshape(-1, d_tgt).double()
    Hs_2d = H_src.reshape(-1, d_src).double()
    rand_draws: list[dict[str, Any]] = []
    for di in range(int(n_rand_draws)):
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + 131 * di)
        G = torch.randn((d_tgt, d_src), generator=gen, dtype=torch.float64)
        U, _, Vh = torch.linalg.svd(G, full_matrices=False)
        R_rand = U @ Vh
        g_r = calibrate_affine_for_fixed_rotation(R_rand, Ht_2d, Hs_2d, scale_mode="ols")
        rand_draws.append(g_r)

    return {
        "in_proc": in_proc,
        "out_proc_ols": out_proc_ols,
        "out_proc_iso": out_proc_iso,
        "out_ridge": out_ridge,
        "out_rand": rand_draws,
        "diagnostics": {
            "in_proc_fit_r2": float(in_proc["fit_r2"]),
            "out_proc_ols_fit_r2": float(out_proc_ols["fit_r2"]),
            "out_proc_iso_fit_r2": float(out_proc_iso["fit_r2"]),
            "out_ridge_fit_r2": float(out_ridge["fit_r2"]),
        },
    }


def build_teleported_controller(
    src_controller: BusCoupledControllerModel,
    target_backbone: nn.Module,
    target_w_bus: nn.Linear,
    out_gauge_S: Tensor,
    out_gauge_b: Tensor,
    *,
    input_mode: str = "bus",
    in_gauge_S: Tensor | None = None,
    in_gauge_b: Tensor | None = None,
    device: torch.device,
) -> TeleportedControllerModel:
    """Construct a ZERO-SHOT teleported controller on ``target_backbone`` (0 target grad steps!).

    - ``input_mode == 'bus'``: uses ``obs_to_bus^A`` directly into Target's zero-robotics ``W_bus^B``
    - ``input_mode == 'orth_in'``: teleports ``W_in^A`` via pure rigid orthogonal ``R_in``
      (``s_in * (W_in^A(x) - mu_XA) R_in + mu_XB``)
    """
    if input_mode == "orth_in":
        assert in_gauge_S is not None and in_gauge_b is not None
        inp_enc: nn.Module = nn.Sequential(
            copy.deepcopy(src_controller.input_enc),
            AffineGaugeLayer(in_gauge_S, in_gauge_b),
        )
    elif input_mode == "bus":
        inp_enc = nn.Sequential(
            copy.deepcopy(src_controller.obs_to_bus),
            copy.deepcopy(target_w_bus),
        )
    else:
        raise ValueError(f"Unknown input_mode {input_mode!r}")

    out_layer = AffineGaugeLayer(out_gauge_S, out_gauge_b)
    return TeleportedControllerModel(
        target_backbone=target_backbone,
        input_enc=inp_enc,
        output_gauge=out_layer,
        src_decoder=src_controller.decoder,
    ).to(device)


@torch.no_grad()
def _compute_english_platos_key_gauge(
    src_repo: str,
    src_mid: int,
    tgt_repo: str,
    tgt_mid: int,
    H_tgt_tone: Tensor,
    H_src_tone: Tensor,
    *,
    device: torch.device,
    compute_dtype: torch.dtype,
    n_passages: int = 96,
) -> dict[str, Any]:
    """Extract real English WikiText-2 intact midpoint *Plato's Key* rotation R_PK (H_tgt -> H_src),
    then keep R_PK strictly frozen while adapting ONLY 1 scalar + means to the synthetic test-tone
    sphere (matching Exp 17C.1 v2's zero-confound protocol).
    """
    from transformers import AutoTokenizer

    passages = load_wikitext_passages()[: int(n_passages)]
    prompts = [{"prompt": p} for p in passages]
    tok_src = AutoTokenizer.from_pretrained(src_repo)
    tok_tgt = AutoTokenizer.from_pretrained(tgt_repo)
    st_src = extract_midpoint_states_mode(
        src_repo, 0, int(src_mid), int(src_mid), prompts, tok_src,
        mlp_mode="intact", device=device, compute_dtype=compute_dtype,
        batch_size=16, max_len=128,
    )
    st_tgt = extract_midpoint_states_mode(
        tgt_repo, 0, int(tgt_mid), int(tgt_mid), prompts, tok_tgt,
        mlp_mode="intact", device=device, compute_dtype=compute_dtype,
        batch_size=16, max_len=128,
    )
    g_pk = fit_exact_procrustes_gauge(st_tgt["last_mid"].float(), st_src["last_mid"].float(), scale_mode="ols")
    # Lock R_PK strictly frozen; adapt ONLY means & 1 uniform scalar to the test-tone operating sphere
    d_tgt = int(H_tgt_tone.shape[-1])
    d_src = int(H_src_tone.shape[-1])
    g_cal = calibrate_affine_for_fixed_rotation(
        g_pk["R"],
        H_tgt_tone.reshape(-1, d_tgt).double(),
        H_src_tone.reshape(-1, d_src).double(),
        scale_mode="ols",
    )
    g_cal["raw_english_fit_r2"] = float(g_pk["fit_r2"])
    return g_cal


def _load_backbone(
    name: str,
    *,
    mode: str = "pretrained",
    device: torch.device,
    compute_dtype: torch.dtype,
    dry: bool = False,
    seed: int = 42,
) -> tuple[nn.Module, int]:
    if dry:
        dim_map = {"qwen25_7b": 48, "llama31_8b": 64, "qwen3_30b": 32, "feynman_v2": 32}
        d = dim_map.get(name, 48)
        cfg = CompilerConfig(
            n_layers=2, hidden_size=d, n_heads=4, head_dim=d // 4, ffn_size=d * 2,
            vocab_size=128, max_seq_len=128, rope_theta=10000.0, tie_word_embeddings=True,
        )
        torch.manual_seed(int(seed) + abs(hash((name, mode))) % 1000)
        lm = TinyCompilerLM(cfg)
        sl = FrozenCompilerSlice(lm, start=0, end=1, compute_dtype=torch.float32, mode=mode, zero_mlp=True)
        return sl.to(device).eval(), d

    spec = MODEL_SPECS[name]
    if spec["kind"] == "feynman_v2":
        d = int(spec["hidden_size"])
        op = build_feynman_v2_operator(
            d_model=d, n_layers=4, n_heads=8, head_dim=d // 8,
            compute_dtype=compute_dtype, seed=int(seed),
        ).to(device=device).eval()
        if mode == "row_shuffle":
            gen = torch.Generator(device="cpu").manual_seed(int(seed) + 7777)
            with torch.no_grad():
                for p in op.parameters():
                    if p.ndim >= 2:
                        perm = torch.randperm(p.shape[0], generator=gen, device=p.device)
                        p.copy_(p[perm])
        for p in op.parameters():
            p.requires_grad_(False)
        return op, d

    lo, hi = spec["slice"]
    sl = FrozenHFSlice.from_pretrained_selective(
        spec["repo"],
        start=int(lo),
        end=int(hi),
        compute_dtype=compute_dtype,
        mode=mode,
        zero_mlp=True,
        grad_checkpointing=False,
        device=device,
    )
    return sl.eval(), int(spec["hidden_size"])


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Exp 17J: Zero-Shot Cross-Family Closed-Loop Robotics Policy Teleportation."
    )
    p.add_argument("--out-dir", required=True)
    p.add_argument("--source", default="qwen25_7b", choices=list(MODEL_SPECS.keys()))
    p.add_argument("--targets", nargs="+", default=["llama31_8b", "qwen3_30b", "feynman_v2"])
    p.add_argument("--envs", nargs="+", default=["arm2link", "quad2d"], choices=["arm2link", "quad2d"])
    p.add_argument("--s3-sync-prefix", default=None)
    p.add_argument("--device", default="auto")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--bus-steps", type=int, default=1200)
    p.add_argument("--dagger-rounds", type=int, default=4)
    p.add_argument("--dagger-init-steps", type=int, default=1200)
    p.add_argument("--dagger-steps", type=int, default=400)
    p.add_argument("--n-eval-eps", type=int, default=64)
    p.add_argument("--skip-platos-key", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dry", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--no-evict", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(
        "cuda"
        if (args.device == "auto" and torch.cuda.is_available())
        else ("cpu" if args.device == "auto" else args.device)
    )
    compute_dtype = (
        torch.float32
        if (args.dry or device.type == "cpu")
        else (torch.bfloat16 if args.dtype == "bfloat16" else torch.float16)
    )

    bus_steps = 8 if args.dry else int(args.bus_steps)
    n_tone = 8 if args.dry else 128
    n_iso = 8 if args.dry else 128
    dag_rounds = 1 if args.dry else int(args.dagger_rounds)
    dag_init = 8 if args.dry else int(args.dagger_init_steps)
    dag_steps = 4 if args.dry else int(args.dagger_steps)
    n_roll = 4 if args.dry else 64
    n_eval = 4 if args.dry else int(args.n_eval_eps)

    envs: dict[str, CLArm2LinkEnv | CLQuad2DEnv] = {}
    for en in args.envs:
        envs[en] = CLArm2LinkEnv() if en == "arm2link" else CLQuad2DEnv()

    # === 1. Classical Baselines (Oracle, NominalPD, FF-RLS) ===
    cls_path = out_dir / "classical_baselines.json"
    if args.resume and is_valid_json(cls_path):
        classical = json.loads(cls_path.read_text(encoding="utf-8"))
    else:
        classical = {}
        for en, env in envs.items():
            print(f"[Exp17J] Running classical baselines on {en} (n_eval={n_eval}) ...", flush=True)
            classical[en] = {
                "oracle": evaluate_closed_loop_controller(OracleController(), env, n_episodes=n_eval, seed=17990),
                "nominal_pd": evaluate_closed_loop_controller(NominalPDController(), env, n_episodes=n_eval, seed=17990),
                "ff_rls": evaluate_closed_loop_controller(ForgettingFactorRLSController(), env, n_episodes=n_eval, seed=17990),
            }
            print(
                f"  [{en}] Oracle={classical[en]['oracle']['post_shock_rmse']:.4f} | "
                f"FF-RLS={classical[en]['ff_rls']['post_shock_rmse']:.4f} (crash={classical[en]['ff_rls']['crash_rate']:.2f}) | "
                f"NomPD={classical[en]['nominal_pd']['post_shock_rmse']:.4f}",
                flush=True,
            )
        atomic_write_json(cls_path, strip_non_json(classical))
        sync_dir_to_s3(out_dir, args.s3_sync_prefix)

    # === 2. Source Backbone: Zero-Text Bus + Source-Only Robotics DAgger ===
    src_name = str(args.source)
    print(f"[Exp17J] Loading Source 0%-MLP Attn-Only crystal: {src_name} ...", flush=True)
    src_backbone, d_src = _load_backbone(src_name, mode="pretrained", device=device, compute_dtype=compute_dtype, dry=args.dry, seed=args.seed)

    src_bus_ckpt = out_dir / f"bus_{src_name}.pt"
    src_bus_meta_path = out_dir / f"bus_{src_name}_meta.json"
    if args.resume and src_bus_ckpt.is_file() and is_valid_json(src_bus_meta_path):
        src_w_bus = nn.Linear(D_BUS, d_src, bias=True).to(device)
        src_w_bus.load_state_dict(torch.load(src_bus_ckpt, map_location=device, weights_only=True))
        src_w_bus.eval()
        src_bus_meta = json.loads(src_bus_meta_path.read_text(encoding="utf-8"))
    else:
        src_w_bus, src_bus_meta = train_bus_adapter_on_test_tone(
            src_backbone, d_model=d_src, steps=bus_steps, batch_size=8 if args.dry else 64,
            device=device, seed=args.seed + 10, label=src_name,
        )
        torch.save(src_w_bus.state_dict(), src_bus_ckpt)
        atomic_write_json(src_bus_meta_path, strip_non_json(src_bus_meta))

    X_src_tone, H_src_tone = _collect_synthetic_probe_states(
        src_backbone, src_w_bus, n_tone=n_tone, n_iso=n_iso, batch_size=8 if args.dry else 32,
        device=device, seed=17970,
    )

    src_controllers: dict[str, BusCoupledControllerModel] = {}
    src_evals: dict[str, dict[str, Any]] = {}
    for en, env in envs.items():
        sc_ckpt = out_dir / f"src_{src_name}_{en}.pt"
        sc_json = out_dir / f"src_{src_name}_{en}.json"
        ctrl = BusCoupledControllerModel(
            src_backbone, src_w_bus, env.input_dim, env.output_dim, seed=args.seed + 200
        ).to(device)
        if args.resume and sc_ckpt.is_file() and is_valid_json(sc_json):
            sd = torch.load(sc_ckpt, map_location=device, weights_only=True)
            ctrl.obs_to_bus.load_state_dict(sd["obs_to_bus"])
            ctrl.decoder.load_state_dict(sd["decoder"])
            ctrl.eval()
            src_evals[en] = json.loads(sc_json.read_text(encoding="utf-8"))
        else:
            print(f"[Exp17J] Training Source-Only DAgger on {src_name} / {en} ...", flush=True)
            dlog = train_closed_loop_dagger(
                ctrl, env, device=device, n_rounds=dag_rounds, init_steps=dag_init, dagger_steps=dag_steps,
                batch_size=4 if args.dry else 32, n_rollout_eps=n_roll, lr=2e-3, seed=args.seed + 300, verbose=True,
            )
            ev = evaluate_closed_loop_controller(
                FrozenControllerWrapper(ctrl, env, device=device, context_len=DEFAULT_CONTEXT_LEN),
                env, n_episodes=n_eval, seed=17990,
            )
            torch.save({"obs_to_bus": ctrl.obs_to_bus.state_dict(), "decoder": ctrl.decoder.state_dict()}, sc_ckpt)
            src_evals[en] = {"eval": ev, "final_loss": dlog["final_loss"]}
            atomic_write_json(sc_json, strip_non_json(src_evals[en]))
            sync_dir_to_s3(out_dir, args.s3_sync_prefix)
        print(
            f"  [Source {src_name}/{en}] post_rmse={src_evals[en]['eval']['post_shock_rmse']:.4f} "
            f"crash={src_evals[en]['eval']['crash_rate']:.3f} settle={src_evals[en]['eval']['settling_steps']:.1f}",
            flush=True,
        )
        src_controllers[en] = ctrl

    # Free source backbone from GPU before loading targets (saves VRAM!)
    del src_backbone
    _cleanup_cuda()

    # === 3. Target Families: Zero-Shot Teleportation vs Native Ceiling vs Controls ===
    targets_summary: dict[str, Any] = {}
    for tgt_name in args.targets:
        if tgt_name == src_name:
            continue
        t_json = out_dir / f"target_{src_name}_to_{tgt_name}.json"
        if args.resume and is_valid_json(t_json):
            targets_summary[tgt_name] = json.loads(t_json.read_text(encoding="utf-8"))
            print(f"[Exp17J] Resumed completed target {tgt_name}.", flush=True)
            continue

        print(f"\n[Exp17J] === Target Family: {src_name} -> {tgt_name} (ZERO Target Robotics Data!) ===", flush=True)
        tgt_backbone, d_tgt = _load_backbone(
            tgt_name, mode="pretrained", device=device, compute_dtype=compute_dtype, dry=args.dry, seed=args.seed + 50
        )
        tgt_w_bus, tgt_bus_meta = train_bus_adapter_on_test_tone(
            tgt_backbone, d_model=d_tgt, steps=bus_steps, batch_size=8 if args.dry else 64,
            device=device, seed=args.seed + 77, label=tgt_name,
        )
        X_tgt_tone, H_tgt_tone = _collect_synthetic_probe_states(
            tgt_backbone, tgt_w_bus, n_tone=n_tone, n_iso=n_iso, batch_size=8 if args.dry else 32,
            device=device, seed=17970,
        )
        gauges = fit_zero_text_bus_gauges(
            X_src_tone, H_src_tone, X_tgt_tone, H_tgt_tone,
            n_rand_draws=2 if args.dry else 5, seed=17980,
        )
        print(f"  [Gauges {src_name}->{tgt_name}] {gauges['diagnostics']}", flush=True)

        # Optional real English *Plato's Key* semantic gauge negative control (for HF LLM targets)
        pk_gauge: dict[str, Any] | None = None
        if (
            not args.dry
            and not args.skip_platos_key
            and MODEL_SPECS[src_name]["kind"] == "hf"
            and MODEL_SPECS[tgt_name]["kind"] == "hf"
        ):
            print(f"  [Plato's Key] Extracting English WikiText-2 intact midpoint gauge ({src_name} <-> {tgt_name}) ...", flush=True)
            pk_gauge = _compute_english_platos_key_gauge(
                MODEL_SPECS[src_name]["repo"], MODEL_SPECS[src_name]["mid_layer"],
                MODEL_SPECS[tgt_name]["repo"], MODEL_SPECS[tgt_name]["mid_layer"],
                H_tgt_tone, H_src_tone, device=device, compute_dtype=compute_dtype, n_passages=96,
            )
            print(f"  [Plato's Key] raw_english_fit_r2={pk_gauge['raw_english_fit_r2']:.4f}", flush=True)

        # RowShuffle(Target) causal kill-switch backbone & bus
        rs_backbone, _ = _load_backbone(
            tgt_name, mode="row_shuffle", device=device, compute_dtype=compute_dtype, dry=args.dry, seed=args.seed + 99
        )
        rs_w_bus, rs_bus_meta = train_bus_adapter_on_test_tone(
            rs_backbone, d_model=d_tgt, steps=bus_steps, batch_size=8 if args.dry else 64,
            device=device, seed=args.seed + 88, label=f"{tgt_name}_rowshuffle",
        )
        X_rs_tone, H_rs_tone = _collect_synthetic_probe_states(
            rs_backbone, rs_w_bus, n_tone=n_tone, n_iso=n_iso, batch_size=8 if args.dry else 32,
            device=device, seed=17970,
        )
        rs_gauges = fit_zero_text_bus_gauges(
            X_src_tone, H_src_tone, X_rs_tone, H_rs_tone, n_rand_draws=1, seed=17985,
        )

        env_results: dict[str, Any] = {}
        for en, env in envs.items():
            src_c = src_controllers[en]

            # 1. Native Target DAgger Ceiling
            print(f"  [Native Ceiling {tgt_name}/{en}] Training native DAgger ...", flush=True)
            nat_ctrl = BusCoupledControllerModel(
                tgt_backbone, tgt_w_bus, env.input_dim, env.output_dim, seed=args.seed + 400
            ).to(device)
            train_closed_loop_dagger(
                nat_ctrl, env, device=device, n_rounds=dag_rounds, init_steps=dag_init, dagger_steps=dag_steps,
                batch_size=4 if args.dry else 32, n_rollout_eps=n_roll, lr=2e-3, seed=args.seed + 450, verbose=False,
            )
            ev_native = evaluate_closed_loop_controller(
                FrozenControllerWrapper(nat_ctrl, env, device=device, context_len=DEFAULT_CONTEXT_LEN),
                env, n_episodes=n_eval, seed=17990,
            )

            # 2. ZERO-SHOT TELEPORT: Bus + Rigid O(d)xR_+ Procrustes (OLS & ISO)
            tp_proc_ols = build_teleported_controller(
                src_c, tgt_backbone, tgt_w_bus,
                gauges["out_proc_ols"]["S"], gauges["out_proc_ols"]["b"],
                input_mode="bus", device=device,
            )
            ev_tp_proc_ols = evaluate_closed_loop_controller(
                FrozenControllerWrapper(tp_proc_ols, env, device=device, context_len=DEFAULT_CONTEXT_LEN),
                env, n_episodes=n_eval, seed=17990,
            )

            tp_proc_iso = build_teleported_controller(
                src_c, tgt_backbone, tgt_w_bus,
                gauges["out_proc_iso"]["S"], gauges["out_proc_iso"]["b"],
                input_mode="bus", device=device,
            )
            ev_tp_proc_iso = evaluate_closed_loop_controller(
                FrozenControllerWrapper(tp_proc_iso, env, device=device, context_len=DEFAULT_CONTEXT_LEN),
                env, n_episodes=n_eval, seed=17990,
            )

            # 3. ZERO-SHOT TELEPORT: Pure Rigid O(d) on BOTH Input & Output (R_in + R_out!)
            tp_orth_both = build_teleported_controller(
                src_c, tgt_backbone, tgt_w_bus,
                gauges["out_proc_ols"]["S"], gauges["out_proc_ols"]["b"],
                input_mode="orth_in",
                in_gauge_S=gauges["in_proc"]["S"], in_gauge_b=gauges["in_proc"]["b"],
                device=device,
            )
            ev_tp_orth_both = evaluate_closed_loop_controller(
                FrozenControllerWrapper(tp_orth_both, env, device=device, context_len=DEFAULT_CONTEXT_LEN),
                env, n_episodes=n_eval, seed=17990,
            )

            # 4. ZERO-SHOT TELEPORT: Synthetic Test-Tone Ridge (GL(d) diagnostic)
            tp_ridge = build_teleported_controller(
                src_c, tgt_backbone, tgt_w_bus,
                gauges["out_ridge"]["S"], gauges["out_ridge"]["b"],
                input_mode="bus", device=device,
            )
            ev_tp_ridge = evaluate_closed_loop_controller(
                FrozenControllerWrapper(tp_ridge, env, device=device, context_len=DEFAULT_CONTEXT_LEN),
                env, n_episodes=n_eval, seed=17990,
            )

            # 5. NEGATIVE CTRL 1: Real English *Plato's Key* Semantic Gauge
            ev_tp_pk: dict[str, float] | None = None
            if pk_gauge is not None:
                tp_pk = build_teleported_controller(
                    src_c, tgt_backbone, tgt_w_bus,
                    pk_gauge["S"], pk_gauge["b"],
                    input_mode="bus", device=device,
                )
                ev_tp_pk = evaluate_closed_loop_controller(
                    FrozenControllerWrapper(tp_pk, env, device=device, context_len=DEFAULT_CONTEXT_LEN),
                    env, n_episodes=n_eval, seed=17990,
                )

            # 6. NEGATIVE CTRL 2: Haar Random Orthogonal (n=5 draws mean/std)
            rand_evs = []
            for rg in gauges["out_rand"]:
                tp_r = build_teleported_controller(
                    src_c, tgt_backbone, tgt_w_bus, rg["S"], rg["b"], input_mode="bus", device=device
                )
                rand_evs.append(
                    evaluate_closed_loop_controller(
                        FrozenControllerWrapper(tp_r, env, device=device, context_len=DEFAULT_CONTEXT_LEN),
                        env, n_episodes=n_eval, seed=17990,
                    )
                )
            ev_tp_rand = {
                k: float(statistics.mean(r[k] for r in rand_evs)) for k in rand_evs[0]
            }
            ev_tp_rand["post_shock_rmse_std"] = (
                float(statistics.stdev(r["post_shock_rmse"] for r in rand_evs)) if len(rand_evs) >= 2 else 0.0
            )

            # 7. NEGATIVE CTRL 3: Zero-Shot Teleport onto RowShuffle(Target)
            tp_rs = build_teleported_controller(
                src_c, rs_backbone, rs_w_bus,
                rs_gauges["out_proc_ols"]["S"], rs_gauges["out_proc_ols"]["b"],
                input_mode="bus", device=device,
            )
            ev_tp_rs = evaluate_closed_loop_controller(
                FrozenControllerWrapper(tp_rs, env, device=device, context_len=DEFAULT_CONTEXT_LEN),
                env, n_episodes=n_eval, seed=17990,
            )

            # Export compact trajectories for Swiss visual / figure plotting
            export_demo_trajectories(
                {
                    "oracle": OracleController(),
                    "nominal_pd": NominalPDController(),
                    "native_target": FrozenControllerWrapper(nat_ctrl, env, device=device, context_len=DEFAULT_CONTEXT_LEN),
                    "teleport_proc": FrozenControllerWrapper(tp_proc_ols, env, device=device, context_len=DEFAULT_CONTEXT_LEN),
                    "teleport_ridge": FrozenControllerWrapper(tp_ridge, env, device=device, context_len=DEFAULT_CONTEXT_LEN),
                    "teleport_rowshuffle": FrozenControllerWrapper(tp_rs, env, device=device, context_len=DEFAULT_CONTEXT_LEN),
                },
                env, seed=17999, n_episodes=2,
                output_path=out_dir / f"demo_{src_name}_to_{tgt_name}_{en}.json",
            )

            env_results[en] = {
                "native_target": ev_native,
                "teleport_proc_ols": ev_tp_proc_ols,
                "teleport_proc_iso": ev_tp_proc_iso,
                "teleport_orth_both": ev_tp_orth_both,
                "teleport_ridge": ev_tp_ridge,
                "teleport_platos_key_eng": ev_tp_pk,
                "teleport_rand_orth_mean": ev_tp_rand,
                "teleport_rowshuffle": ev_tp_rs,
            }
            pk_str = f"{ev_tp_pk['post_shock_rmse']:.4f} (cr={ev_tp_pk['crash_rate']:.2f})" if ev_tp_pk else "n/a"
            print(
                f"  >>> [{src_name}->{tgt_name} | {en}] "
                f"Native={ev_native['post_shock_rmse']:.4f} | "
                f"ZERO-SHOT Proc={ev_tp_proc_ols['post_shock_rmse']:.4f} (cr={ev_tp_proc_ols['crash_rate']:.2f}) | "
                f"OrthBoth={ev_tp_orth_both['post_shock_rmse']:.4f} (cr={ev_tp_orth_both['crash_rate']:.2f}) | "
                f"Ridge={ev_tp_ridge['post_shock_rmse']:.4f} | "
                f"PlatoKey={pk_str} | "
                f"Rand={ev_tp_rand['post_shock_rmse']:.4f} (cr={ev_tp_rand['crash_rate']:.2f}) | "
                f"RowShuf={ev_tp_rs['post_shock_rmse']:.4f} (cr={ev_tp_rs['crash_rate']:.2f})",
                flush=True,
            )

        t_payload = {
            "source": src_name,
            "target": tgt_name,
            "d_src": d_src,
            "d_tgt": d_tgt,
            "target_bus_meta": tgt_bus_meta,
            "rowshuffle_bus_meta": rs_bus_meta,
            "gauge_diagnostics": gauges["diagnostics"],
            "platos_key_raw_english_r2": float(pk_gauge["raw_english_fit_r2"]) if pk_gauge else None,
            "envs": env_results,
        }
        atomic_write_json(t_json, strip_non_json(t_payload))
        sync_dir_to_s3(out_dir, args.s3_sync_prefix)
        targets_summary[tgt_name] = t_payload

        del tgt_backbone, rs_backbone
        _cleanup_cuda()
        if not args.dry and not args.no_evict and MODEL_SPECS[tgt_name]["kind"] == "hf":
            evict_hf_model_cache(MODEL_SPECS[tgt_name]["repo"])

    summary = {
        "schema_version": SCHEMA_VERSION,
        "experiment": "exp17j_zeroshot_robotics_teleport",
        "dry": bool(args.dry),
        "source": src_name,
        "targets": list(targets_summary.keys()),
        "envs": list(args.envs),
        "elapsed_min": float((time.time() - t0) / 60.0),
        "classical_baselines": classical,
        "source_bus_meta": src_bus_meta,
        "source_evals": src_evals,
        "targets_summary": targets_summary,
    }
    atomic_write_json(out_dir / "summary.json", strip_non_json(summary))
    sync_dir_to_s3(out_dir, args.s3_sync_prefix)
    print(f"[Exp17J] ALL DONE in {(time.time() - t0)/60.0:.2f} min", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
