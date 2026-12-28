"""Phase Xb — Exp 17N: Confound-Free Non-Transformer Platonic Genesis Twin Study.

Answers the sharpest causal question left open by pretrained wild-corpus SSM/RWKV
universality (Exp 17M): holding corpus (100M FineWeb-Edu tokens, V=4096 BPE),
sequence length (512), optimizer/LR schedule (AdamW 6e-4->6e-5), depth (12L, d=512),
and step-0 embeddings/projections 100% matched to Exp 17H (RoPE / ALiBi / Abs-PE / NoPE
Transformers), WHICH architectural primitives are causally necessary from scratch
to crystallize the continuous 4x OOD Platonic Operator?

Four controlled non-Transformer Genesis twins (~24-25M params, ZERO Softmax Attention):

  1. ``mamba2_selective`` : Full Selective Mamba-2 SSD + causal Conv1d(k=4) + SiLU gate.
                            Exact Dao & Gu (2024) chunked SSD (chunk_size=64).
  2. ``mamba2_no_conv1d`` : Bit-identical step-0 weights to ``mamba2_selective`` EXCEPT
                            causal Conv1d is removed (Identity -> SiLU). Tests whether
                            SGD can compensate from scratch for missing Conv1d shift!
  3. ``mamba2_lti_s4``    : Matched causal Conv1d(k=4) + SiLU gate + RMSNorm, EXCEPT
                            input-dependent selectivity (dt(x), B(x), C(x)) is replaced
                            by input-independent learned parameters (pure LTI S4-style
                            SSM). Tests whether selectivity causally drives Platonic
                            crystallization during pretraining!
  4. ``rwkv4_linear_rec`` : Pure Linear-Recurrent RWKV-4 (token-shift TimeMix WKV +
                            squared-ReLU ChannelMix FFN), evaluated BOTH at 0%-MLP
                            (100% ChannelMix deleted!) and Intact (plus keep_L0_1_mlp).

Evaluates at {10M, 30M, 100M} tokens (exact match to Exp 17H):
  - Intact FineWeb-Edu val_loss / PPL (plus 0%-MLP PPL for RWKV-4)
  - 4x OOD continuous physics: C1a (L16, L64), C2 (L16, L64), Shuffled-P2 Lorenz-63
    (L16, L64, length gain), RowShuffle null control
  - At 100M:
      * Post-hoc white-box anatomy knockouts on ``mamba2_selective``
        (``no_conv1d``, ``conv1d_only``, ``no_selectivity``)
      * Causal MLP restoration on ``rwkv4_linear_rec`` (``0mlp``, ``keep_L0_1_mlp``,
        ``intact_all_mlp``)
      * Direct Zero-Ontology Airtight Cross-Paradigm Stitching (C2 & C1a, n_perm=50,
        Ridge + IsoProc O(d)xR_+ + Zero-Shear O(r)xD_+) vs 2 MB 0-SGD Softmax Feynman v2!
      * Direct Cross-Twin Stitching (``mamba2_selective <-> rwkv4_linear_rec (0%-MLP)``).

100% interruptible & resumable for Colab Ultra / Vast SPOT with atomic per-run JSONs,
mid-run resume checkpoints, and continuous S3 sync.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import gc
import hashlib
import json
import math
import statistics
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from studies.borrowed_geometry.experiments.exp17a_physics_closure import (
    _fit_and_eval_adapter,
    _resolve_device,
    _resolve_dtype,
)
from studies.borrowed_geometry.experiments.exp17m_ssm_non_transformer_universality import (
    _eval_zero_shear_midpoint_stitch,
)
from studies.borrowed_geometry.lib.exp9_compiler import RMSNorm
from studies.borrowed_geometry.lib.exp15a_feynman_procrustes import build_feynman_v2_operator
from studies.borrowed_geometry.lib.exp16a_genesis import (
    MemmapBatchSampler,
    prepare_english_memmap,
)
from studies.borrowed_geometry.lib.exp17_schema import SCHEMA_VERSION, atomic_write_json
from studies.borrowed_geometry.lib.exp17a_physics import (
    ShuffledHaarLorenz63Task,
    evaluate_airtight_stitch,
    is_valid_json,
    pull_dir_from_s3,
    strip_non_json,
    sync_dir_to_s3,
)
from studies.borrowed_geometry.lib.tasks import (
    InContextLDSTask,
    InContextLinearRegressionTask,
)


GENESIS_NON_TF_VARIANTS: tuple[str, ...] = (
    "mamba2_selective",
    "mamba2_no_conv1d",
    "mamba2_lti_s4",
    "rwkv4_linear_rec",
)


@dataclass
class NonTFConfig:
    vocab_size: int = 4096
    max_seq_len: int = 512
    n_layers: int = 12
    hidden_size: int = 512
    expand: int = 2
    n_heads: int = 16
    n_groups: int = 4
    d_state: int = 64
    d_conv: int = 4
    chunk_size: int = 64
    rwkv_ffn_size: int = 1536
    rwkv_chunk_size: int = 16
    rms_norm_eps: float = 1e-5
    init_std: float = 0.02
    tie_word_embeddings: bool = True

    @property
    def d_inner(self) -> int:
        return int(self.hidden_size * self.expand)

    @property
    def head_dim(self) -> int:
        assert self.d_inner % self.n_heads == 0
        return int(self.d_inner // self.n_heads)


# ---------------------------------------------------------------------------
# Exact Differentiable Chunked Mamba-2 SSD Kernel (100% Parity vs Sequential)
# ---------------------------------------------------------------------------


def ssd_chunked_scan(
    x: Tensor,          # [B, L, H, P]
    dt: Tensor,         # [B, L, H] (> 0)
    A: Tensor,          # [H] (< 0)
    B: Tensor,          # [B, L, H, N]
    C: Tensor,          # [B, L, H, N]
    *,
    chunk_size: int = 64,
) -> Tensor:
    """Exact Dao & Gu (2024) chunked State-Space Duality (SSD) scan in float32.

    Mathematically identical to the sequential recurrence:
        h_t = exp(dt_t * A) * h_{t-1} + dt_t * B_t * x_t,   y_t = <C_t, h_t>
    Uses 1 chunk for L <= chunk_size (zero overhead at eval L=16..64) and
    ceil(L / chunk_size) chunks for long training sequences (e.g. 8 chunks at L=512).
    """
    orig_dtype = x.dtype
    Bs, L, H, P = x.shape
    N = int(B.shape[-1])
    cs = min(int(chunk_size), L)
    pad = (cs - (L % cs)) % cs

    x_f = x.float()
    dt_f = dt.float()
    A_f = A.float()
    B_f = B.float()
    C_f = C.float()

    if pad > 0:
        x_f = F.pad(x_f, (0, 0, 0, 0, 0, pad))
        dt_f = F.pad(dt_f, (0, 0, 0, pad))
        B_f = F.pad(B_f, (0, 0, 0, 0, 0, pad))
        C_f = F.pad(C_f, (0, 0, 0, 0, 0, pad))

    L_pad = L + pad
    nc = L_pad // cs

    # Discretized log-decay a_{t,h} = dt_{t,h} * A_h <= 0 and scaled input x_dt = dt * x
    a_c = (dt_f * A_f.view(1, 1, H)).view(Bs, nc, cs, H)
    x_dt_c = (x_f * dt_f.unsqueeze(-1)).view(Bs, nc, cs, H, P)
    B_c = B_f.view(Bs, nc, cs, H, N)
    C_c = C_f.view(Bs, nc, cs, H, N)

    # 1. Intra-chunk (diagonal blocks)
    g = torch.cumsum(a_c, dim=2)  # [B, nc, cs, H]
    diff = g.unsqueeze(3) - g.unsqueeze(2)  # [B, nc, cs, cs, H] = g_t - g_s
    tril = torch.tril(torch.ones((cs, cs), dtype=torch.bool, device=x.device))
    L_mat = torch.where(
        tril.view(1, 1, cs, cs, 1),
        torch.exp(diff.clamp(max=0.0)),
        torch.zeros_like(diff),
    )
    CB = torch.einsum("bcthn,bcshn->bctsh", C_c, B_c)
    Y_diag = torch.einsum("bctsh,bcshp->bcthp", L_mat * CB, x_dt_c)

    if nc == 1:
        return Y_diag.reshape(Bs, L_pad, H, P)[:, :L].to(dtype=orig_dtype)

    # 2. Chunk end-states (from zero initial state per chunk)
    decay_to_end = torch.exp((g[:, :, -1:, :] - g).clamp(max=0.0))  # [B, nc, cs, H]
    H_chunk = torch.einsum("bcsh,bcshn,bcshp->bchnp", decay_to_end, B_c, x_dt_c)

    # 3. Inter-chunk state passing (only nc steps, e.g. 8 for L=512!)
    chunk_decay = torch.exp(g[:, :, -1, :].clamp(max=0.0))  # [B, nc, H]
    S_prev_list: list[Tensor] = [torch.zeros((Bs, H, N, P), dtype=torch.float32, device=x.device)]
    s_cur = S_prev_list[0]
    for c in range(nc - 1):
        s_cur = chunk_decay[:, c].unsqueeze(-1).unsqueeze(-1) * s_cur + H_chunk[:, c]
        S_prev_list.append(s_cur)
    S_prev = torch.stack(S_prev_list, dim=1)  # [B, nc, H, N, P]

    # 4. Off-diagonal output contribution
    decay_from_start = torch.exp(g.clamp(max=0.0))  # [B, nc, cs, H]
    Y_off = torch.einsum("bcth,bcthn,bchnp->bcthp", decay_from_start, C_c, S_prev)

    Y = (Y_diag + Y_off).reshape(Bs, L_pad, H, P)[:, :L]
    return Y.to(dtype=orig_dtype)


# ---------------------------------------------------------------------------
# Exact Differentiable Chunked RWKV-4 WKV Kernel (100% Parity vs Sequential)
# ---------------------------------------------------------------------------


def rwkv4_wkv_chunked(
    k: Tensor,          # [B, L, D]
    v: Tensor,          # [B, L, D]
    time_decay: Tensor, # [D] (raw param; decay rate w = -exp(time_decay) <= 0)
    time_first: Tensor, # [D] (u bonus for current token)
    *,
    chunk_size: int = 16,
) -> Tensor:
    """Exact log-space stabilized chunked RWKV-4 WKV operator in float32.

    Mathematically identical to the official sequential RWKV-4 recurrence:
        wkv_t = (sum_{s < t} exp(-(t - 1 - s) * w_pos + k_s) * v_s + exp(u + k_t) * v_t)
              / (sum_{s < t} exp(-(t - 1 - s) * w_pos + k_s)       + exp(u + k_t))
    where w_pos = exp(time_decay) > 0.
    Runs in L / chunk_size chunk iterations (32 chunks at L=512, 16 MB peak VRAM!).
    """
    orig_dtype = k.dtype
    Bs, L, D = k.shape
    cs = min(int(chunk_size), L)
    k_f = k.float()
    v_f = v.float()
    w_pos = torch.exp(time_decay.float()).clamp(min=1e-6, max=60.0)  # [D] > 0
    u = time_first.float()  # [D]

    # Precompute intra-chunk log-decay offsets for strictly causal pairs s < t: -(t - 1 - s) * w_pos
    idx = torch.arange(cs, device=k.device, dtype=torch.float32)
    dist = idx[:, None] - idx[None, :]  # t - s
    strict_lower = dist > 0
    # [cs, cs, D]: for s < t, -(t - 1 - s) * w_pos; for s >= t, -1e30
    intra_decay = torch.where(
        strict_lower.unsqueeze(-1),
        -(dist - 1.0).clamp(min=0.0).unsqueeze(-1) * w_pos.view(1, 1, D),
        torch.full((cs, cs, D), -1e30, device=k.device, dtype=torch.float32),
    )
    # Decay from chunk start (position 0 of chunk) to position t inside chunk: -t * w_pos
    from_prev_decay = -idx.unsqueeze(-1) * w_pos.view(1, D)  # [cs, D]
    # Decay from position s inside chunk to end of chunk (ready for next chunk pos 0): -(cs - 1 - s) * w_pos
    # Wait: next chunk pos 0 is at distance (cs - s), so (t_next - 1 - s) = (cs - 1 - s)!

    # Running state entering each chunk represents sum_{j < chunk_start} exp(-(chunk_start - 1 - j)*w + k_j)
    # stored in stabilized form: aa * exp(pp), bb * exp(pp)
    aa = torch.zeros((Bs, D), dtype=torch.float32, device=k.device)
    bb = torch.zeros((Bs, D), dtype=torch.float32, device=k.device)
    pp = torch.full((Bs, D), -1e30, dtype=torch.float32, device=k.device)

    outs: list[Tensor] = []
    for start in range(0, L, cs):
        end = min(start + cs, L)
        cl = end - start
        kc = k_f[:, start:end, :]  # [B, cl, D]
        vc = v_f[:, start:end, :]  # [B, cl, D]

        # 1. Intra-chunk strictly causal logits: [B, cl, cl, D] = k_s + intra_decay[t, s]
        dec_sub = intra_decay[:cl, :cl, :]
        # Broadcast: kc[:, None, :, :] is k_s at index (b, t, s, d)
        intra_log = kc.unsqueeze(1) + dec_sub.unsqueeze(0)  # [B, cl, cl, D]

        # 2. Current-token diagonal term: u + k_t, [B, cl, D]
        self_log = kc + u.view(1, 1, D)

        # 3. Carried-in prefix term at position t: pp - t * w_pos, [B, cl, D]
        prev_log = pp.unsqueeze(1) + from_prev_decay[:cl, :].unsqueeze(0)

        # Max exponent per (b, t, d) for exact log-sum-exp stability
        m_intra = intra_log.max(dim=2).values  # [B, cl, D]
        m_all = torch.maximum(torch.maximum(m_intra, self_log), prev_log)

        w_intra = torch.exp((intra_log - m_all.unsqueeze(2)).clamp(max=0.0))
        w_self = torch.exp((self_log - m_all).clamp(max=0.0))
        w_prev = torch.exp((prev_log - m_all).clamp(max=0.0))

        num = (w_intra * vc.unsqueeze(1)).sum(dim=2) + w_self * vc + w_prev * aa.unsqueeze(1)
        den = w_intra.sum(dim=2) + w_self + w_prev * bb.unsqueeze(1)
        outs.append(num / den.clamp_min(1e-12))

        # 4. Update running state (aa, bb, pp) to exit of this chunk (for start of next chunk!)
        if end < L:
            # Next chunk pos 0 has distance (cl - s) from s in [0, cl-1], so exponent is -(cl - 1 - s)*w + k_s
            # Wait: for s = cl - 1 (last token of this chunk), distance to next chunk pos 0 is 1 -> exp(0 + k_{cl-1})!
            # And old prefix (which was at exponent -(0)*w at pos 0 of this chunk) decays by -cl * w!
            to_next = -(float(cl - 1) - idx[:cl]).unsqueeze(-1) * w_pos.view(1, D)  # [cl, D]
            chunk_logs = kc + to_next.unsqueeze(0)  # [B, cl, D]
            prev_next_log = pp - float(cl) * w_pos.unsqueeze(0)  # [B, D]

            m_c = chunk_logs.max(dim=1).values
            p_new = torch.maximum(m_c, prev_next_log)
            wc = torch.exp((chunk_logs - p_new.unsqueeze(1)).clamp(max=0.0))
            wp = torch.exp((prev_next_log - p_new).clamp(max=0.0))

            aa = (wc * vc).sum(dim=1) + wp * aa
            bb = wc.sum(dim=1) + wp * bb
            pp = p_new

    return torch.cat(outs, dim=1).to(dtype=orig_dtype)


# ---------------------------------------------------------------------------
# Controlled Twin Blocks: Mamba-2 (Selective / No-Conv1d / LTI-S4) & RWKV-4
# ---------------------------------------------------------------------------


class Mamba2TwinBlock(nn.Module):
    """Unified Mamba-2 SSD block supporting Selective, No-Conv1d, and LTI-S4 Genesis arms
    plus post-hoc white-box knockouts (``no_conv1d``, ``conv1d_only``, ``no_selectivity``).
    """

    def __init__(self, cfg: NonTFConfig, *, use_conv1d: bool = True, selective: bool = True) -> None:
        super().__init__()
        self.cfg = cfg
        self.hidden_size = int(cfg.hidden_size)
        self.d_inner = int(cfg.d_inner)
        self.n_heads = int(cfg.n_heads)
        self.head_dim = int(cfg.head_dim)
        self.n_groups = int(cfg.n_groups)
        self.d_state = int(cfg.d_state)
        self.d_conv = int(cfg.d_conv)
        self.chunk_size = int(cfg.chunk_size)
        self.use_conv1d = bool(use_conv1d)
        self.selective = bool(selective)

        self.norm = RMSNorm(self.hidden_size, eps=cfg.rms_norm_eps)
        bc_dim = self.n_groups * self.d_state
        if self.selective:
            # Output order: [z (d_inner), x (d_inner), B (bc_dim), C (bc_dim), dt (n_heads)]
            in_out_dim = 2 * self.d_inner + 2 * bc_dim + self.n_heads
            self.conv_dim = self.d_inner + 2 * bc_dim
            self.dt_const = None
            self.B_const = None
            self.C_const = None
        else:
            # LTI-S4 arm: input only projects [z (d_inner), x (d_inner)]; dt, B, C are input-independent!
            in_out_dim = 2 * self.d_inner
            self.conv_dim = self.d_inner
            self.dt_const = nn.Parameter(torch.zeros(self.n_heads))
            self.B_const = nn.Parameter(torch.zeros(self.n_groups, self.d_state))
            self.C_const = nn.Parameter(torch.zeros(self.n_groups, self.d_state))

        self.in_proj = nn.Linear(self.hidden_size, in_out_dim, bias=False)
        self.conv1d: nn.Conv1d | None = (
            nn.Conv1d(
                self.conv_dim,
                self.conv_dim,
                kernel_size=self.d_conv,
                groups=self.conv_dim,
                padding=self.d_conv - 1,
                bias=True,
            )
            if self.use_conv1d
            else None
        )
        self.dt_bias = nn.Parameter(torch.zeros(self.n_heads))
        self.A_log = nn.Parameter(torch.zeros(self.n_heads))
        self.D_skip = nn.Parameter(torch.ones(self.n_heads))
        self.out_norm = RMSNorm(self.d_inner, eps=cfg.rms_norm_eps)
        self.out_proj = nn.Linear(self.d_inner, self.hidden_size, bias=False)

    def forward(self, h: Tensor, *, ablation_mode: str = "intact") -> Tensor:
        Bs, L, _ = h.shape
        x_in = self.norm(h)
        proj = self.in_proj(x_in)
        bc_dim = self.n_groups * self.d_state

        if self.selective:
            z, xbc, dt_raw = torch.split(proj, [self.d_inner, self.d_inner + 2 * bc_dim, self.n_heads], dim=-1)
        else:
            z, xbc = torch.split(proj, [self.d_inner, self.d_inner], dim=-1)
            dt_raw = None

        # Causal Conv1d + SiLU (skipped if architecture has no conv1d OR post-hoc no_conv1d ablation)
        if self.conv1d is not None and ablation_mode != "no_conv1d":
            xbc_t = xbc.transpose(1, 2)  # [B, C, L]
            xbc_conv = self.conv1d(xbc_t)[:, :, :L].transpose(1, 2)
            xbc_act = F.silu(xbc_conv)
        else:
            xbc_act = F.silu(xbc)

        if self.selective:
            x, B_g, C_g = torch.split(xbc_act, [self.d_inner, bc_dim, bc_dim], dim=-1)
            B_g = B_g.view(Bs, L, self.n_groups, self.d_state)
            C_g = C_g.view(Bs, L, self.n_groups, self.d_state)
            dt = F.softplus(dt_raw.float() + self.dt_bias.float())  # [B, L, H]
        else:
            x = xbc_act
            assert self.dt_const is not None and self.B_const is not None and self.C_const is not None
            B_g = self.B_const.view(1, 1, self.n_groups, self.d_state).expand(Bs, L, -1, -1)
            C_g = self.C_const.view(1, 1, self.n_groups, self.d_state).expand(Bs, L, -1, -1)
            dt = F.softplus(self.dt_const.float() + self.dt_bias.float()).view(1, 1, self.n_heads).expand(Bs, L, -1)

        # Post-hoc white-box knockouts (strictly causal calibrated constants!)
        if ablation_mode == "conv1d_only":
            y = x.view(Bs, L, self.n_heads, self.head_dim)
            y = (y * self.D_skip.to(dtype=y.dtype).view(1, 1, self.n_heads, 1)).reshape(Bs, L, self.d_inner)
        else:
            if ablation_mode == "no_selectivity" and self.selective:
                # Replace input-dependent dt(x), B(x), C(x) with strictly input-independent constants
                dt = F.softplus(self.dt_bias.float()).view(1, 1, self.n_heads).expand(Bs, L, -1)
                B_g = torch.ones_like(B_g) / math.sqrt(float(self.d_state))
                C_g = torch.ones_like(C_g) / math.sqrt(float(self.d_state))

            h_per_g = self.n_heads // self.n_groups
            B_h = B_g.repeat_interleave(h_per_g, dim=2)
            C_h = C_g.repeat_interleave(h_per_g, dim=2)
            A = -torch.exp(self.A_log.float()).clamp(min=1e-4, max=100.0)
            x_h = x.view(Bs, L, self.n_heads, self.head_dim)
            y_ssm = ssd_chunked_scan(x_h, dt, A, B_h, C_h, chunk_size=self.chunk_size)
            y = (y_ssm + x_h * self.D_skip.to(dtype=x_h.dtype).view(1, 1, self.n_heads, 1)).reshape(Bs, L, self.d_inner)

        y_gated = self.out_norm(y * F.silu(z))
        return h + self.out_proj(y_gated)


class RWKV4TwinBlock(nn.Module):
    """Pure Linear-Recurrent RWKV-4 block (Token-Shift TimeMix WKV + ChannelMix FFN).

    Supports exact 0%-MLP evaluation via ``use_mlp=False`` (100% ChannelMix deleted!).
    """

    def __init__(self, cfg: NonTFConfig, *, layer_idx: int) -> None:
        super().__init__()
        self.cfg = cfg
        self.layer_idx = int(layer_idx)
        self.hidden_size = int(cfg.hidden_size)
        self.rwkv_chunk_size = int(cfg.rwkv_chunk_size)

        # TimeMix (linear recurrence)
        self.ln1 = nn.LayerNorm(self.hidden_size, eps=cfg.rms_norm_eps)
        self.time_mix_k = nn.Parameter(torch.full((1, 1, self.hidden_size), 0.5))
        self.time_mix_v = nn.Parameter(torch.full((1, 1, self.hidden_size), 0.5))
        self.time_mix_r = nn.Parameter(torch.full((1, 1, self.hidden_size), 0.5))
        self.time_decay = nn.Parameter(torch.zeros(self.hidden_size))
        self.time_first = nn.Parameter(torch.zeros(self.hidden_size))
        self.key = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.value = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.receptance = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.output = nn.Linear(self.hidden_size, self.hidden_size, bias=False)

        # ChannelMix (MLP / FFN — 100% deletable at eval!)
        self.ln2 = nn.LayerNorm(self.hidden_size, eps=cfg.rms_norm_eps)
        self.ffn_mix_k = nn.Parameter(torch.full((1, 1, self.hidden_size), 0.5))
        self.ffn_mix_r = nn.Parameter(torch.full((1, 1, self.hidden_size), 0.5))
        self.ffn_key = nn.Linear(self.hidden_size, cfg.rwkv_ffn_size, bias=False)
        self.ffn_value = nn.Linear(cfg.rwkv_ffn_size, self.hidden_size, bias=False)
        self.ffn_receptance = nn.Linear(self.hidden_size, self.hidden_size, bias=False)

    @staticmethod
    def _token_shift(x: Tensor) -> Tensor:
        return F.pad(x[:, :-1, :], (0, 0, 1, 0))

    def forward(self, h: Tensor, *, use_mlp: bool = True) -> Tensor:
        # 1. TimeMix
        x1 = self.ln1(h)
        x1_prev = self._token_shift(x1)
        xk = x1 * self.time_mix_k + x1_prev * (1.0 - self.time_mix_k)
        xv = x1 * self.time_mix_v + x1_prev * (1.0 - self.time_mix_v)
        xr = x1 * self.time_mix_r + x1_prev * (1.0 - self.time_mix_r)

        k = self.key(xk)
        v = self.value(xv)
        r = torch.sigmoid(self.receptance(xr))
        wkv = rwkv4_wkv_chunked(k, v, self.time_decay, self.time_first, chunk_size=self.rwkv_chunk_size)
        h = h + self.output(r * wkv)

        # 2. ChannelMix (MLP)
        if use_mlp:
            x2 = self.ln2(h)
            x2_prev = self._token_shift(x2)
            fk = x2 * self.ffn_mix_k + x2_prev * (1.0 - self.ffn_mix_k)
            fr = x2 * self.ffn_mix_r + x2_prev * (1.0 - self.ffn_mix_r)
            kv = self.ffn_value(F.relu(self.ffn_key(fk)) ** 2)
            h = h + torch.sigmoid(self.ffn_receptance(fr)) * kv
        return h


class NonTransformerGenesisLM(nn.Module):
    """Confound-free 12L non-Transformer LM varying ONLY core recurrent paradigm/primitives.

    Shares bit-identical ``embed_tokens`` initialization across all 4 variants, and
    bit-identical step-0 projections/SSM parameters between ``mamba2_selective`` and
    ``mamba2_no_conv1d``.
    """

    def __init__(self, cfg: NonTFConfig, *, variant: str, init_seed: int = 42) -> None:
        super().__init__()
        if variant not in GENESIS_NON_TF_VARIANTS:
            raise ValueError(f"Unknown variant {variant!r}; expected {GENESIS_NON_TF_VARIANTS}")
        self.cfg = cfg
        self.variant = str(variant)
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        if self.variant == "mamba2_selective":
            self.layers = nn.ModuleList([Mamba2TwinBlock(cfg, use_conv1d=True, selective=True) for _ in range(cfg.n_layers)])
        elif self.variant == "mamba2_no_conv1d":
            self.layers = nn.ModuleList([Mamba2TwinBlock(cfg, use_conv1d=False, selective=True) for _ in range(cfg.n_layers)])
        elif self.variant == "mamba2_lti_s4":
            self.layers = nn.ModuleList([Mamba2TwinBlock(cfg, use_conv1d=True, selective=False) for _ in range(cfg.n_layers)])
        else:
            self.layers = nn.ModuleList([RWKV4TwinBlock(cfg, layer_idx=i) for i in range(cfg.n_layers)])

        self.norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

        self._init_weights(init_seed)

    def _init_weights(self, init_seed: int) -> None:
        cfg = self.cfg
        emb_gen = torch.Generator(device="cpu").manual_seed(int(init_seed))
        blk_gen = torch.Generator(device="cpu").manual_seed(int(init_seed) + 10007)
        conv_gen = torch.Generator(device="cpu").manual_seed(int(init_seed) + 20011)
        resid_scale = (2 * cfg.n_layers) ** -0.5

        with torch.no_grad():
            self.embed_tokens.weight.normal_(0.0, cfg.init_std, generator=emb_gen)
            self.norm.weight.fill_(1.0)
            if self.variant.startswith("mamba2"):
                # Standard Dao & Gu multi-scale log-uniform A in [1, 16] and dt in [0.001, 0.1]
                for lyr in self.layers:
                    assert isinstance(lyr, Mamba2TwinBlock)
                    lyr.norm.weight.fill_(1.0)
                    lyr.out_norm.weight.fill_(1.0)
                    lyr.in_proj.weight.normal_(0.0, cfg.init_std, generator=blk_gen)
                    lyr.out_proj.weight.normal_(0.0, cfg.init_std * resid_scale, generator=blk_gen)
                    # Log-spaced multi-scale A_log across heads (reproducible across twins!)
                    a_vals = torch.linspace(math.log(1.0), math.log(16.0), cfg.n_heads)
                    lyr.A_log.copy_(a_vals)
                    # Inverse softplus of log-uniform dt in [0.001, 0.1]
                    dt_init = torch.exp(torch.linspace(math.log(0.001), math.log(0.1), cfg.n_heads))
                    inv_sp = dt_init + torch.log(-torch.expm1(-dt_init))
                    lyr.dt_bias.copy_(inv_sp)
                    lyr.D_skip.fill_(1.0)
                    if lyr.conv1d is not None:
                        lyr.conv1d.weight.normal_(0.0, 0.1, generator=conv_gen)
                        lyr.conv1d.bias.zero_()
                    if not lyr.selective:
                        assert lyr.dt_const is not None and lyr.B_const is not None and lyr.C_const is not None
                        lyr.dt_const.zero_()
                        lyr.B_const.normal_(0.0, 1.0 / math.sqrt(float(cfg.d_state)), generator=blk_gen)
                        lyr.C_const.normal_(0.0, 1.0 / math.sqrt(float(cfg.d_state)), generator=blk_gen)
            else:
                # Official RWKV-4 multi-scale geometric decay init across channels & depth
                for li, lyr in enumerate(self.layers):
                    assert isinstance(lyr, RWKV4TwinBlock)
                    ratio_0_to_1 = float(li) / max(1.0, float(cfg.n_layers - 1))
                    ratio_1_to_almost0 = 1.0 - (float(li) / float(cfg.n_layers))
                    ch_frac = torch.arange(cfg.hidden_size, dtype=torch.float32) / max(1.0, float(cfg.hidden_size - 1))
                    # Official RWKV-4 decay schedule: -5 + 8 * ch^(0.7 + 1.3 * depth_ratio)
                    lyr.time_decay.copy_(-5.0 + 8.0 * (ch_frac ** (0.7 + 1.3 * ratio_0_to_1)))
                    zigzag = ((torch.arange(cfg.hidden_size) + 1) % 3 - 1).float() * 0.5
                    lyr.time_first.copy_(math.log(0.3) + zigzag)
                    lyr.time_mix_k.copy_(ch_frac.pow(ratio_1_to_almost0).view(1, 1, -1))
                    lyr.time_mix_v.copy_((ch_frac.pow(ratio_1_to_almost0) + 0.3 * ratio_0_to_1).clamp(0.0, 1.0).view(1, 1, -1))
                    lyr.time_mix_r.copy_(ch_frac.pow(0.5 * ratio_1_to_almost0).view(1, 1, -1))
                    lyr.ffn_mix_k.copy_(ch_frac.pow(ratio_1_to_almost0).view(1, 1, -1))
                    lyr.ffn_mix_r.copy_(ch_frac.pow(ratio_1_to_almost0).view(1, 1, -1))

                    for lin in (lyr.key, lyr.value, lyr.receptance, lyr.ffn_key, lyr.ffn_receptance):
                        lin.weight.normal_(0.0, cfg.init_std, generator=blk_gen)
                    for lin in (lyr.output, lyr.ffn_value):
                        lin.weight.normal_(0.0, cfg.init_std * resid_scale, generator=blk_gen)

    def forward(self, input_ids: Tensor, *, disable_mlps: bool = False) -> Tensor:
        h = self.embed_tokens(input_ids)
        use_mlp = not disable_mlps
        for lyr in self.layers:
            if isinstance(lyr, RWKV4TwinBlock):
                h = lyr(h, use_mlp=use_mlp)
            else:
                h = lyr(h)
        return self.lm_head(self.norm(h))


class FrozenNonTFSlice(nn.Module):
    """Frozen slice of a ``NonTransformerGenesisLM`` for 4x OOD physics & airtight stitching."""

    def __init__(
        self,
        layers: nn.ModuleList,
        cfg: NonTFConfig,
        layer_indices: Sequence[int],
        *,
        variant: str,
        ablation_mode: str = "intact",
        keep_mlp_layers: set[int] | None = None,
        compute_dtype: torch.dtype = torch.float32,
        shuffle_seed: int = 7,
    ) -> None:
        super().__init__()
        self.layers = layers
        self.cfg = cfg
        self.hidden_dim = int(cfg.hidden_size)
        self.variant = str(variant)
        self.layer_indices = [int(i) for i in layer_indices]
        self.ablation_mode = str(ablation_mode)
        self.keep_mlp_layers = set(int(i) for i in (keep_mlp_layers or ()))
        self.compute_dtype = compute_dtype

        if self.ablation_mode == "row_shuffle":
            with torch.no_grad():
                for qname, mod in self.layers.named_modules():
                    if not isinstance(mod, nn.Linear):
                        continue
                    dig = hashlib.sha256(f"{shuffle_seed}::{qname}".encode()).digest()
                    gen = torch.Generator(device="cpu").manual_seed(int.from_bytes(dig[:8], "little") % (2**63 - 1))
                    perm = torch.randperm(mod.weight.shape[0], generator=gen).to(mod.weight.device)
                    mod.weight.data = mod.weight.data[perm].contiguous()

        self.layers.to(dtype=compute_dtype)
        for p in self.parameters():
            p.requires_grad_(False)
        super().train(False)

    @classmethod
    def from_lm(
        cls,
        lm: NonTransformerGenesisLM,
        *,
        start: int = 0,
        end: int | None = None,
        ablation_mode: str = "intact",
        keep_mlp_layers: set[int] | None = None,
        compute_dtype: torch.dtype = torch.float32,
        shuffle_seed: int = 7,
    ) -> "FrozenNonTFSlice":
        n_lyrs = len(lm.layers)
        e = (n_lyrs - 1) if end is None else int(end)
        idxs = list(range(int(start), e + 1))
        copied = nn.ModuleList([copy.deepcopy(lm.layers[i]) for i in idxs])
        return cls(
            copied,
            lm.cfg,
            idxs,
            variant=lm.variant,
            ablation_mode=ablation_mode,
            keep_mlp_layers=keep_mlp_layers,
            compute_dtype=compute_dtype,
            shuffle_seed=shuffle_seed,
        )

    def train(self, mode: bool = True) -> "FrozenNonTFSlice":
        return super().train(False)

    def sub_slice(self, local_start: int, local_end: int) -> "FrozenNonTFSlice":
        ls, le = int(local_start), int(local_end)
        sub_layers = nn.ModuleList([self.layers[i] for i in range(ls, le + 1)])
        return FrozenNonTFSlice(
            sub_layers,
            self.cfg,
            self.layer_indices[ls : le + 1],
            variant=self.variant,
            ablation_mode="intact" if self.ablation_mode == "row_shuffle" else self.ablation_mode,
            keep_mlp_layers=self.keep_mlp_layers,
            compute_dtype=self.compute_dtype,
        )

    def forward(
        self,
        x: Tensor,
        position_ids: Tensor | None = None,
        tap_local_indices: Sequence[int] | None = None,
    ) -> Tensor | tuple[Tensor, dict[int, Tensor]]:
        del position_ids
        h = x.to(dtype=self.compute_dtype)
        tap_set = {int(i) for i in tap_local_indices} if tap_local_indices is not None else None
        taps: dict[int, Tensor] = {}
        eff_mode = "intact" if self.ablation_mode == "row_shuffle" else self.ablation_mode
        for local_i, lyr in enumerate(self.layers):
            orig_i = self.layer_indices[local_i]
            if isinstance(lyr, RWKV4TwinBlock):
                h = lyr(h, use_mlp=(orig_i in self.keep_mlp_layers))
            else:
                h = lyr(h, ablation_mode=eff_mode)
            if tap_set is not None and local_i in tap_set:
                taps[local_i] = h
        if tap_set is not None:
            return h, taps
        return h


# ---------------------------------------------------------------------------
# Training, Evaluation & Cross-Paradigm Stitching Pipeline
# ---------------------------------------------------------------------------


def _cleanup_mem() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _lr_at_step(step: int, peak_lr: float, min_lr: float, warmup_steps: int, total_steps: int) -> float:
    if step <= 0:
        return peak_lr / max(warmup_steps, 1)
    if step <= warmup_steps:
        return peak_lr * (float(step) / float(max(warmup_steps, 1)))
    if step >= total_steps:
        return min_lr
    prog = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
    return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * prog))


@torch.no_grad()
def eval_lm_ppl(
    model: NonTransformerGenesisLM,
    val_sampler: MemmapBatchSampler,
    *,
    device: torch.device,
    dtype: torch.dtype,
    batch_size: int = 16,
    n_batches: int = 16,
    seed: int = 99991,
) -> dict[str, float]:
    was_training = model.training
    model.eval()
    amp_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=dtype)
        if device.type == "cuda" and dtype in (torch.bfloat16, torch.float16)
        else contextlib.nullcontext()
    )
    modes = (("intact", False), ("0mlp", True)) if model.variant == "rwkv4_linear_rec" else (("intact", False),)
    out: dict[str, float] = {}
    try:
        for mname, d_mlp in modes:
            tot = 0.0
            for bi in range(n_batches):
                x_c, y_c = val_sampler.sample_batch(batch_size, step_idx=seed + bi)
                x, y = x_c.to(device), y_c.to(device)
                with amp_ctx:
                    logits = model(x, disable_mlps=d_mlp)
                loss = F.cross_entropy(logits.float().reshape(-1, model.cfg.vocab_size), y.reshape(-1))
                tot += float(loss.item())
            mean_loss = tot / max(n_batches, 1)
            out[f"{mname}_val_loss"] = float(mean_loss)
            out[f"{mname}_ppl"] = float(math.exp(min(mean_loss, 20.0)))
    finally:
        if was_training:
            model.train()
    return out


def _eval_slice_suite(
    sl: FrozenNonTFSlice,
    *,
    c1a_task: InContextLinearRegressionTask,
    c2_task: InContextLDSTask,
    p2_shuf: ShuffledHaarLorenz63Task,
    p2_shuf_eval: ShuffledHaarLorenz63Task,
    device: torch.device,
    train_steps: int,
    p2_steps: int,
    batch_size: int,
    seed_base: int,
    dry: bool,
) -> tuple[nn.Module, nn.Module, dict[str, float]]:
    c1a_mod, c1a_ev = _fit_and_eval_adapter(
        sl, c1a_task, device=device, train_steps=train_steps, batch_size=batch_size,
        lr=1e-2, pre_readout_rmsnorm=True, seed=seed_base, dry=dry,
    )
    c2_mod, c2_ev = _fit_and_eval_adapter(
        sl, c2_task, device=device, train_steps=train_steps, batch_size=batch_size,
        lr=1e-2, pre_readout_rmsnorm=True, seed=seed_base + 1, dry=dry,
    )
    _, p2_ev = _fit_and_eval_adapter(
        sl, p2_shuf, eval_task=p2_shuf_eval, device=device,
        train_steps=min(train_steps, p2_steps), batch_size=batch_size,
        lr=1e-2, pre_readout_rmsnorm=True, seed=seed_base + 2, dry=dry,
    )
    return c1a_mod, c2_mod, {
        "c1a_l16": float(c1a_ev["eval_l16"]),
        "c1a_l64": float(c1a_ev["eval_l64"]),
        "c2_l16": float(c2_ev["eval_l16"]),
        "c2_l64": float(c2_ev["eval_l64"]),
        "p2_shuf_l16": float(p2_ev["eval_l16"]),
        "p2_shuf_l64": float(p2_ev["eval_l64"]),
        "p2_shuf_length_gain": float(p2_ev["eval_l16"] - p2_ev["eval_l64"]),
    }


def evaluate_nontf_checkpoint(
    model: NonTransformerGenesisLM,
    val_sampler: MemmapBatchSampler,
    *,
    tag: str,
    tokens_m: int,
    is_final: bool,
    device: torch.device,
    compute_dtype: torch.dtype,
    train_steps: int,
    p2_steps: int,
    batch_size: int,
    dry: bool,
    c1a_task: InContextLinearRegressionTask,
    c2_task: InContextLDSTask,
    p2_shuf: ShuffledHaarLorenz63Task,
    p2_shuf_eval: ShuffledHaarLorenz63Task,
) -> dict[str, Any]:
    model.eval()
    lm_ppl = eval_lm_ppl(
        model, val_sampler, device=device, dtype=compute_dtype,
        batch_size=4 if dry else 16, n_batches=2 if dry else 16,
    )
    # Primary slice: for RWKV-4 primary is 0%-MLP (keep_mlp_layers=empty); for Mamba-2 it's intact (0 separate MLPs)
    sl = FrozenNonTFSlice.from_lm(
        model, ablation_mode="intact", keep_mlp_layers=set(), compute_dtype=compute_dtype
    ).to(device)
    c1a_mod, c2_mod, primary_metrics = _eval_slice_suite(
        sl,
        c1a_task=c1a_task,
        c2_task=c2_task,
        p2_shuf=p2_shuf,
        p2_shuf_eval=p2_shuf_eval,
        device=device,
        train_steps=train_steps,
        p2_steps=p2_steps,
        batch_size=batch_size,
        seed_base=17901,
        dry=dry,
    )

    rec: dict[str, Any] = {
        "tag": tag,
        "variant": model.variant,
        "primary_mode": "0mlp" if model.variant == "rwkv4_linear_rec" else "intact",
        "tokens_m": int(tokens_m),
        "lm_ppl": lm_ppl,
        **primary_metrics,
    }

    if is_final:
        # 1. RowShuffle null control
        sl_rs = FrozenNonTFSlice.from_lm(
            model, ablation_mode="row_shuffle", keep_mlp_layers=set(), compute_dtype=compute_dtype
        ).to(device)
        _, _, rs_m = _eval_slice_suite(
            sl_rs, c1a_task=c1a_task, c2_task=c2_task, p2_shuf=p2_shuf, p2_shuf_eval=p2_shuf_eval,
            device=device, train_steps=train_steps, p2_steps=p2_steps, batch_size=batch_size,
            seed_base=17911, dry=dry,
        )
        rec["rowshuffle"] = rs_m
        del sl_rs

        # 2. Variant-specific white-box causal interventions
        interventions: dict[str, Any] = {}
        if model.variant == "mamba2_selective":
            for amode in ("no_conv1d", "conv1d_only", "no_selectivity"):
                sl_a = FrozenNonTFSlice.from_lm(
                    model, ablation_mode=amode, compute_dtype=compute_dtype
                ).to(device)
                _, _, am = _eval_slice_suite(
                    sl_a, c1a_task=c1a_task, c2_task=c2_task, p2_shuf=p2_shuf, p2_shuf_eval=p2_shuf_eval,
                    device=device, train_steps=train_steps, p2_steps=p2_steps, batch_size=batch_size,
                    seed_base=17921, dry=dry,
                )
                interventions[amode] = am
                del sl_a
        elif model.variant == "rwkv4_linear_rec":
            n_lyrs = len(model.layers)
            for iname, keep_set in (("keep_L0_1_mlp", {0, 1}), ("intact_all_mlp", set(range(n_lyrs)))):
                sl_i = FrozenNonTFSlice.from_lm(
                    model, ablation_mode="intact", keep_mlp_layers=keep_set, compute_dtype=compute_dtype
                ).to(device)
                _, _, im = _eval_slice_suite(
                    sl_i, c1a_task=c1a_task, c2_task=c2_task, p2_shuf=p2_shuf, p2_shuf_eval=p2_shuf_eval,
                    device=device, train_steps=train_steps, p2_steps=p2_steps, batch_size=batch_size,
                    seed_base=17931, dry=dry,
                )
                interventions[iname] = im
                del sl_i
        rec["interventions"] = interventions

        # 3. Direct Zero-Ontology Cross-Paradigm Stitching vs 2 MB 0-SGD Softmax Feynman v2 (C2 & C1a!)
        d_fv2 = 64 if dry else 512
        fv2_op = build_feynman_v2_operator(
            d_model=d_fv2, n_heads=8, head_dim=d_fv2 // 8, n_layers=4, compute_dtype=compute_dtype
        ).to(device)
        sp_m = max(1, (len(model.layers) // 2))
        st_out: dict[str, Any] = {}
        for tname, task_obj, mod_m in (("c2", c2_task, c2_mod), ("c1a", c1a_task, c1a_mod)):
            fv2_mod, _ = _fit_and_eval_adapter(
                fv2_op, task_obj, device=device, train_steps=train_steps, batch_size=batch_size,
                lr=1e-2, pre_readout_rmsnorm=False, seed=17941, dry=dry,
            )
            st = evaluate_airtight_stitch(
                mod_m, fv2_mod, task_obj, sp_m, 1,
                cal_length=8 if dry else 16, test_length=16 if dry else 64,
                n_cal=16 if dry else 256, n_test=16 if dry else 256,
                n_perm=8 if dry else 50, device=device, batch_size=8 if dry else batch_size,
            )
            sw = _eval_zero_shear_midpoint_stitch(
                mod_m, fv2_mod, task_obj, sp_m, 1,
                device=device, cal_length=8 if dry else 16, test_length=16 if dry else 64,
                n_cal=16 if dry else 256, n_test=16 if dry else 256,
                batch_size=8 if dry else batch_size, dry=dry,
            )
            st_out[tname] = {
                "split_model": sp_m,
                "intact_model": float(st["intact_a"]),
                "intact_fv2": float(st["intact_b"]),
                "model_to_fv2_ridge": st["a_to_b"]["ridge"],
                "fv2_to_model_ridge": st["b_to_a"]["ridge"],
                "model_to_fv2_proc": st["a_to_b"]["procrustes"],
                "fv2_to_model_proc": st["b_to_a"]["procrustes"],
                "zero_shear_sw": sw,
            }
            del fv2_mod
        rec["feynman_v2_stitch"] = st_out
        del fv2_op

    del sl, c1a_mod, c2_mod
    _cleanup_mem()
    return rec


def run_cross_twin_stitch(
    seed: int,
    variants: Sequence[str],
    *,
    cfg: NonTFConfig,
    ckpt_dir: Path,
    out_dir: Path,
    s3_sync_prefix: str | None,
    c2_task: InContextLDSTask,
    device: torch.device,
    compute_dtype: torch.dtype,
    train_steps: int,
    batch_size: int,
    dry: bool,
    resume: bool,
) -> dict[str, Any]:
    mat_path = out_dir / "cross_twin_stitch" / f"seed_{seed}.json"
    if resume and is_valid_json(mat_path):
        return json.loads(mat_path.read_text(encoding="utf-8"))

    mods: dict[str, nn.Module] = {}
    for v in variants:
        cp = ckpt_dir / f"{v}_s{seed}_final.pt"
        if not cp.exists():
            continue
        lm = NonTransformerGenesisLM(cfg, variant=v, init_seed=seed)
        lm.load_state_dict(torch.load(cp, map_location="cpu", weights_only=True))
        lm.eval()
        sl = FrozenNonTFSlice.from_lm(lm, ablation_mode="intact", keep_mlp_layers=set(), compute_dtype=compute_dtype).to(device)
        m, _ = _fit_and_eval_adapter(
            sl, c2_task, device=device, train_steps=train_steps, batch_size=batch_size,
            lr=1e-2, pre_readout_rmsnorm=True, seed=17961, dry=dry,
        )
        mods[v] = m
        del lm

    sp = max(1, cfg.n_layers // 2)
    pairs_out: dict[str, Any] = {}
    vlist = [v for v in variants if v in mods]
    for i in range(len(vlist)):
        for j in range(i + 1, len(vlist)):
            va, vb = vlist[i], vlist[j]
            st = evaluate_airtight_stitch(
                mods[va], mods[vb], c2_task, sp, sp,
                cal_length=8 if dry else 16, test_length=16 if dry else 64,
                n_cal=16 if dry else 256, n_test=16 if dry else 256,
                n_perm=8 if dry else 50, device=device, batch_size=8 if dry else batch_size,
            )
            sw = _eval_zero_shear_midpoint_stitch(
                mods[va], mods[vb], c2_task, sp, sp,
                device=device, cal_length=8 if dry else 16, test_length=16 if dry else 64,
                n_cal=16 if dry else 256, n_test=16 if dry else 256,
                batch_size=8 if dry else batch_size, dry=dry,
            )
            pairs_out[f"{va}__vs__{vb}"] = {
                "split_a": sp,
                "split_b": sp,
                "intact_a": float(st["intact_a"]),
                "intact_b": float(st["intact_b"]),
                "a_to_b_ridge": st["a_to_b"]["ridge"],
                "b_to_a_ridge": st["b_to_a"]["ridge"],
                "a_to_b_proc": st["a_to_b"]["procrustes"],
                "b_to_a_proc": st["b_to_a"]["procrustes"],
                "zero_shear_sw": sw,
            }

    for m in mods.values():
        del m
    mods.clear()
    _cleanup_mem()

    payload = {"schema_version": SCHEMA_VERSION, "seed": int(seed), "pairs": pairs_out}
    atomic_write_json(mat_path, strip_non_json(payload))
    sync_dir_to_s3(out_dir, s3_sync_prefix)
    return payload


def train_and_eval_nontf_variant(
    variant: str,
    seed: int,
    *,
    cfg: NonTFConfig,
    train_sampler: MemmapBatchSampler,
    val_sampler: MemmapBatchSampler,
    out_dir: Path,
    ckpt_dir: Path,
    s3_sync_prefix: str | None,
    device: torch.device,
    compute_dtype: torch.dtype,
    batch_size: int,
    grad_accum: int,
    total_steps: int,
    ckpt_steps: dict[int, int],
    eval_train_steps: int,
    eval_p2_steps: int,
    eval_batch_size: int,
    dry: bool,
    resume: bool,
    t_start: float,
    max_minutes: float,
    c1a_task: InContextLinearRegressionTask,
    c2_task: InContextLDSTask,
    p2_shuf: ShuffledHaarLorenz63Task,
    p2_shuf_eval: ShuffledHaarLorenz63Task,
) -> dict[str, Any]:
    run_id = f"{variant}_s{seed}"
    run_json = out_dir / "runs" / f"{run_id}.json"
    final_ckpt = ckpt_dir / f"{run_id}_final.pt"
    if resume and is_valid_json(run_json) and final_ckpt.exists():
        print(f"[Exp17N] Skipping completed {run_id} (--resume)", flush=True)
        return json.loads(run_json.read_text(encoding="utf-8"))

    if max_minutes > 0 and (time.time() - t_start) / 60.0 >= max_minutes:
        raise TimeoutError(f"Watchdog {max_minutes:.1f}m reached before {run_id}")

    model = NonTransformerGenesisLM(cfg, variant=variant, init_seed=seed).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[Exp17N] === Training {run_id} (params={n_params/1e6:.2f}M, steps={total_steps}, dtype={compute_dtype}) ===", flush=True)

    decay_p = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
    nodecay_p = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
    opt = torch.optim.AdamW(
        [{"params": decay_p, "weight_decay": 0.1}, {"params": nodecay_p, "weight_decay": 0.0}],
        lr=6e-4,
        betas=(0.9, 0.95),
    )

    step_to_m = {int(st): int(tm) for tm, st in ckpt_steps.items()}
    tokens_per_step = int(batch_size) * int(grad_accum) * int(cfg.max_seq_len)
    use_amp = device.type == "cuda" and compute_dtype in (torch.bfloat16, torch.float16)
    use_scaler = device.type == "cuda" and compute_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    ckpts_out: list[dict[str, Any]] = []
    max_step = max(step_to_m.keys()) if step_to_m else total_steps
    resume_ckpt = ckpt_dir / f"{run_id}_resume.pt"
    start_step = 1
    if resume and resume_ckpt.is_file():
        st_dict = torch.load(resume_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(st_dict["model"])
        opt.load_state_dict(st_dict["opt"])
        start_step = int(st_dict["step"]) + 1
        ckpts_out = list(st_dict.get("ckpts_out", []))
        print(f"[Exp17N {run_id}] Resumed mid-run from step {start_step - 1}/{total_steps} ({len(ckpts_out)} ckpts done)", flush=True)
    t0 = time.time()

    model.train()
    for step in range(start_step, int(total_steps) + 1):
        cur_lr = _lr_at_step(step, 6e-4, 6e-5, warmup_steps=max(1, min(150, total_steps // 10)), total_steps=total_steps)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        opt.zero_grad(set_to_none=True)
        accum_loss = 0.0
        for g in range(int(grad_accum)):
            sidx = (int(seed) * 1000003) + (step - 1) * int(grad_accum) + g
            x_c, y_c = train_sampler.sample_batch(batch_size, step_idx=sidx)
            x, y = x_c.to(device, non_blocking=True), y_c.to(device, non_blocking=True)
            amp_ctx = (
                torch.amp.autocast(device_type="cuda", dtype=compute_dtype)
                if use_amp
                else contextlib.nullcontext()
            )
            with amp_ctx:
                logits = model(x)
                loss = F.cross_entropy(logits.float().reshape(-1, cfg.vocab_size), y.reshape(-1)) / float(grad_accum)
            if use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            accum_loss += float(loss.item())

        if use_scaler:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        if step == 1 or step % 250 == 0 or step == total_steps:
            el = max(time.time() - t0, 1e-3)
            tok_m = step * tokens_per_step / 1e6
            tps = (step - start_step + 1) * tokens_per_step / el
            print(f"[Exp17N {run_id}] step {step}/{total_steps} tok={tok_m:.2f}M ce={accum_loss:.4f} lr={cur_lr:.2e} ({tps/1e3:.1f}k tok/s)", flush=True)

        if step in step_to_m:
            tm = step_to_m[step]
            is_fin = (step == max_step)
            print(f"[Exp17N {run_id}] Evaluating checkpoint {tm}M (final={is_fin}) ...", flush=True)
            ev_rec = evaluate_nontf_checkpoint(
                model, val_sampler,
                tag=f"{run_id}_{tm}M",
                tokens_m=tm,
                is_final=is_fin,
                device=device,
                compute_dtype=compute_dtype,
                train_steps=eval_train_steps,
                p2_steps=eval_p2_steps,
                batch_size=eval_batch_size,
                dry=dry,
                c1a_task=c1a_task,
                c2_task=c2_task,
                p2_shuf=p2_shuf,
                p2_shuf_eval=p2_shuf_eval,
            )
            ckpts_out.append(ev_rec)
            print(
                f"  [{run_id} @ {tm}M] ppl={ev_rec['lm_ppl']['intact_ppl']:.2f} "
                f"C1a={ev_rec['c1a_l64']:.4f} C2={ev_rec['c2_l64']:.4f} Shuf-P2={ev_rec['p2_shuf_l64']:.4f}",
                flush=True,
            )
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            if not is_fin:
                torch.save({"step": step, "model": model.state_dict(), "opt": opt.state_dict(), "ckpts_out": ckpts_out}, resume_ckpt)
            model.train()
            if not is_fin and max_minutes > 0 and (time.time() - t_start) / 60.0 >= max_minutes:
                raise TimeoutError(f"Watchdog {max_minutes:.1f}m reached mid-{run_id} at step {step}")

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), final_ckpt)
    if resume_ckpt.exists():
        resume_ckpt.unlink()

    payload = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "variant": variant,
        "seed": int(seed),
        "n_params": int(n_params),
        "config": asdict(cfg),
        "total_steps": int(total_steps),
        "tokens_per_step": int(tokens_per_step),
        "elapsed_sec": float(time.time() - t0),
        "checkpoints": ckpts_out,
    }
    atomic_write_json(run_json, strip_non_json(payload))
    sync_dir_to_s3(out_dir, s3_sync_prefix)

    del model, opt
    _cleanup_mem()
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Exp 17N: Controlled Non-Transformer Platonic Genesis Twin Study")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--ckpt-dir", type=Path, default=None)
    p.add_argument("--data-dir", type=Path, default=Path("/tmp/exp17_shared_data"))
    p.add_argument("--variants", nargs="+", default=list(GENESIS_NON_TF_VARIANTS), choices=list(GENESIS_NON_TF_VARIANTS))
    p.add_argument("--seeds", nargs="+", type=int, default=[42])
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--dtype", type=str, default="auto")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--total-steps", type=int, default=1526)
    p.add_argument("--eval-train-steps", type=int, default=1000)
    p.add_argument("--eval-p2-steps", type=int, default=500)
    p.add_argument("--eval-batch-size", type=int, default=32)
    p.add_argument("--s3-sync-prefix", type=str, default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry", action="store_true")
    p.add_argument("--max-minutes", type=float, default=0.0)
    args = p.parse_args(argv)

    t_start = time.time()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir: Path = args.ckpt_dir or (out_dir / "ckpts")
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    if args.resume and args.s3_sync_prefix:
        pull_dir_from_s3(args.s3_sync_prefix, out_dir)

    device = _resolve_device(args.device)
    compute_dtype = _resolve_dtype(args.dtype, device, args.dry)

    if args.dry:
        cfg = NonTFConfig(
            vocab_size=300, max_seq_len=64, n_layers=2, hidden_size=32,
            expand=2, n_heads=4, n_groups=2, d_state=8, d_conv=4,
            chunk_size=16, rwkv_ffn_size=64, rwkv_chunk_size=8,
        )
        batch_size = 4
        grad_accum = 1
        total_steps = 4
        ckpt_steps = {1: 2, 2: 4}
        eval_train_steps = 4
        eval_p2_steps = 4
        eval_batch_size = 4
    else:
        cfg = NonTFConfig()
        batch_size = int(args.batch_size)
        grad_accum = int(args.grad_accum)
        total_steps = int(args.total_steps)
        ckpt_steps = {10: min(153, total_steps), 30: min(458, total_steps), 100: total_steps}
        eval_train_steps = int(args.eval_train_steps)
        eval_p2_steps = int(args.eval_p2_steps)
        eval_batch_size = int(args.eval_batch_size)

    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    target_train = max(batch_size * grad_accum * cfg.max_seq_len * (total_steps + 4), 20_000) if args.dry else 110_000_000
    target_val = max(cfg.max_seq_len * 32, 8_192) if args.dry else 2_000_000
    data_meta = prepare_english_memmap(
        data_dir, target_train_tokens=target_train, target_val_tokens=target_val,
        vocab_size=cfg.vocab_size, dry=args.dry, synthetic_fallback=args.dry, seed=42,
    )
    if int(data_meta.get("vocab_size", 0)) > cfg.vocab_size:
        cfg.vocab_size = int(data_meta["vocab_size"])

    c1a_task = InContextLinearRegressionTask(d=4 if args.dry else 8, noise_std=0.1)
    c2_task = InContextLDSTask(d=2 if args.dry else 4)
    p2_shuf = ShuffledHaarLorenz63Task(
        pool_size=32 if args.dry else 2048, pool_length=16 if args.dry else 64, pool_seed=17801, pool_device=str(device)
    )
    p2_shuf_eval = ShuffledHaarLorenz63Task(
        pool_size=32 if args.dry else 512, pool_length=16 if args.dry else 64, pool_seed=17899, pool_device=str(device)
    )

    all_runs: dict[str, Any] = {}
    cross_twins: dict[str, Any] = {}
    for seed in args.seeds:
        for variant in args.variants:
            train_sampler = MemmapBatchSampler(data_meta["train_path"], cfg.max_seq_len, seed=int(seed) + 101)
            val_sampler = MemmapBatchSampler(data_meta["val_path"], cfg.max_seq_len, seed=int(seed) + 202)
            try:
                rec = train_and_eval_nontf_variant(
                    variant, int(seed),
                    cfg=cfg,
                    train_sampler=train_sampler,
                    val_sampler=val_sampler,
                    out_dir=out_dir,
                    ckpt_dir=ckpt_dir,
                    s3_sync_prefix=args.s3_sync_prefix,
                    device=device,
                    compute_dtype=compute_dtype,
                    batch_size=batch_size,
                    grad_accum=grad_accum,
                    total_steps=total_steps,
                    ckpt_steps=ckpt_steps,
                    eval_train_steps=eval_train_steps,
                    eval_p2_steps=eval_p2_steps,
                    eval_batch_size=eval_batch_size,
                    dry=bool(args.dry),
                    resume=bool(args.resume),
                    t_start=t_start,
                    max_minutes=float(args.max_minutes),
                    c1a_task=c1a_task,
                    c2_task=c2_task,
                    p2_shuf=p2_shuf,
                    p2_shuf_eval=p2_shuf_eval,
                )
                all_runs[f"{variant}_s{seed}"] = rec
            except TimeoutError as exc:
                print(f"[Exp17N] Graceful watchdog exit: {exc}", flush=True)
                sync_dir_to_s3(out_dir, args.s3_sync_prefix)
                return 0

        cross_twins[f"seed_{seed}"] = run_cross_twin_stitch(
            int(seed), args.variants,
            cfg=cfg,
            ckpt_dir=ckpt_dir,
            out_dir=out_dir,
            s3_sync_prefix=args.s3_sync_prefix,
            c2_task=c2_task,
            device=device,
            compute_dtype=compute_dtype,
            train_steps=eval_train_steps,
            batch_size=eval_batch_size,
            dry=bool(args.dry),
            resume=bool(args.resume),
        )

    summary = {
        "schema_version": SCHEMA_VERSION,
        "experiment": "exp17n_non_transformer_genesis",
        "variants": list(args.variants),
        "seeds": [int(s) for s in args.seeds],
        "runs": all_runs,
        "cross_twin_stitch": cross_twins,
    }
    atomic_write_json(out_dir / "summary.json", strip_non_json(summary))
    sync_dir_to_s3(out_dir, args.s3_sync_prefix)
    print(f"[Exp17N] ALL DONE in {(time.time() - t_start)/60.0:.2f} min.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
