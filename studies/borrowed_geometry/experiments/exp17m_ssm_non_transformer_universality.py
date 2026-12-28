#!/usr/bin/env python3
"""Phase X — Exp 17M: Beyond Transformers — Non-Transformer State-Space (Mamba-1, Mamba-2 SSD,
Falcon-Mamba-7B, Mamba-Codestral-7B) & Linear-Recurrent (RWKV-4 0%-MLP) Universality Test.

Tests the deepest remaining architectural question of the Platonic Operators program:
  Do pure non-Transformer recurrent/state-space architectures (ZERO softmax attention, ZERO QK^T,
  ZERO RoPE/ALiBi, ZERO KV-cache) compile the exact same universal continuous operator as Softmax
  Attention (2 MB 0-SGD Feynman v2 & 0%-MLP Qwen2.5-7B), OR is pairwise O(L^2) softmax attention
  uniquely required for non-local associative retrieval and zero-ontology cross-paradigm isometry?

Three modular, resumable phases (all per-item atomic JSON + S3 sync):
  1. ``non_transformer_physics_and_anatomy``:
     - Depth-band scan (early / mid / late 8L + mid 16L) across 3 non-Transformer families:
       * Mamba-1 (N=16 diagonal selective SSM): mamba-370m-hf, mamba-1.4b-hf, mamba-2.8b-hf, falcon-mamba-7b
       * Mamba-2 SSD (N=128 matrix-state linear attention): mamba2-780m-hf, mamba2-2.7b-hf, Mamba-Codestral-7B-v0.1
       * RWKV-4 (WKV recurrence + explicit ChannelMix MLP): rwkv-4-430m-pile, rwkv-4-1b5-pile, rwkv-4-3b-pile
     - Full 4x OOD (L=16 -> L=64) evaluation on C2 (Markovian Haar-LDS), C1a (Associative Linear Regression),
       and GPU-pooled Shuffled-P2 (Chaotic Lorenz-63).
     - Strict White-Box Causal Anatomy:
       * On Mamba-1 / Mamba-2 / Falcon-Mamba: ``intact`` vs ``no_conv1d`` (delta-impulse conv, pure SSM),
         ``conv1d_only`` (B=0 -> h_t=0, pure 4-tap conv+gate), ``no_selectivity`` (strictly causal frozen
         LTI S4 constants calibrated on a fixed Gaussian probe!), and ``row_shuffle`` null.
       * On RWKV-4: ``0mlp`` (100% ChannelMix deleted!), ``keep_L0_1_mlp``, ``intact``, and ``row_shuffle``.
  2. ``cross_paradigm_zero_ontology_stitch``:
     - Zero-ontology bidirectional stitching (ZERO text tokens, n_perm=50 Sattolo derangements, L_cal=16 -> L_test=64,
       strict byp1/byp2 double-necessity) across ALL 3 gauge groups (Isotropic O(d) x R_+, Zero-Shear O(r) x D_+,
       and GL(d) Ridge) on BOTH C2 (fading-memory dynamics) AND C1a (associative retrieval):
       Pure Recurrent SSM / RWKV <-> Softmax Attention (2 MB 0-SGD Feynman v2 & 0%-MLP Qwen2.5-7B).
  3. ``cross_paradigm_robotics_teleport``:
     - Native closed-loop flight & zero-shot policy teleportation (0 target robotics episodes, 0 target grad steps,
       0 text tokens, n=64 held-out shock episodes on quad2d & arm2link) from Softmax Attention
       (2 MB 0-SGD Feynman v2 & 0%-MLP Qwen2.5-7B) straight into frozen zero-attention Mamba-1, Mamba-2 SSD,
       Falcon-Mamba-7B, Mamba-Codestral-7B, and 0%-MLP RWKV-4-3B!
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

from studies.borrowed_geometry.experiments.exp17d_colab_hard_science import (
    _fit_and_eval_adapter,
)
from studies.borrowed_geometry.experiments.exp17j_zeroshot_robotics_teleport import (
    DEFAULT_CONTEXT_LEN,
    BusCoupledControllerModel,
    _collect_synthetic_probe_states,
    build_teleported_controller,
    fit_zero_text_bus_gauges,
    train_bus_adapter_on_test_tone,
)
from studies.borrowed_geometry.experiments.exp17l_thirdparty_protein_and_gauge import (
    _eval_cl_env,
    fit_spectral_whitened_orth_gauge,
)
from studies.borrowed_geometry.lib.backbones import FrozenHFSlice, evict_hf_model_cache
from studies.borrowed_geometry.lib.exp15a_feynman_procrustes import build_feynman_v2_operator
from studies.borrowed_geometry.lib.exp17_schema import SCHEMA_VERSION, atomic_write_json
from studies.borrowed_geometry.lib.exp17a_physics import (
    ShuffledHaarLorenz63Task,
    evaluate_airtight_stitch,
    is_valid_json,
    strip_non_json,
    sync_dir_to_s3,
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
from studies.borrowed_geometry.lib.tasks import (
    InContextLDSTask,
    InContextLinearRegressionTask,
    TaskBatch,
)

__all__ = [
    "SSM_MODEL_SPECS",
    "FrozenRecurrentSlice",
    "load_recurrent_full_model",
    "build_recurrent_slice_from_model",
    "build_synthetic_recurrent_model",
    "build_parser",
    "main",
]

# ---------------------------------------------------------------------------
# 1. Model Registry (All Public, Ungated, Native transformers 5.x Pure-PyTorch)
# ---------------------------------------------------------------------------

SSM_MODEL_SPECS: dict[str, dict[str, Any]] = {
    # Mamba-1 scaling ladder (Diagonal Selective SSM, N=16, 0 attention, 0 separate MLPs)
    "mamba1_370m": {
        "repo": "state-spaces/mamba-370m-hf",
        "family": "mamba",
        "n_layer": 48,
        "hidden_size": 1024,
        "state_size": 16,
        "anatomy": True,
    },
    "mamba1_1.4b": {
        "repo": "state-spaces/mamba-1.4b-hf",
        "family": "mamba",
        "n_layer": 48,
        "hidden_size": 2048,
        "state_size": 16,
        "anatomy": False,
    },
    "mamba1_2.8b": {
        "repo": "state-spaces/mamba-2.8b-hf",
        "family": "mamba",
        "n_layer": 64,
        "hidden_size": 2560,
        "state_size": 16,
        "anatomy": True,
    },
    "falcon_mamba_7b": {
        "repo": "tiiuae/falcon-mamba-7b",
        "family": "falcon_mamba",
        "n_layer": 64,
        "hidden_size": 4096,
        "state_size": 16,
        "anatomy": True,
    },
    # Mamba-2 SSD scaling ladder (Matrix-State Structured State-Space Duality, N=128)
    "mamba2_780m": {
        "repo": "AntonV/mamba2-780m-hf",
        "family": "mamba2",
        "n_layer": 48,
        "hidden_size": 1536,
        "state_size": 128,
        "anatomy": False,
    },
    "mamba2_2.7b": {
        "repo": "AntonV/mamba2-2.7b-hf",
        "family": "mamba2",
        "n_layer": 64,
        "hidden_size": 2560,
        "state_size": 128,
        "anatomy": True,
    },
    "mamba_codestral_7b": {
        "repo": "mistralai/Mamba-Codestral-7B-v0.1",
        "family": "mamba2",
        "n_layer": 64,
        "hidden_size": 4096,
        "state_size": 128,
        "anatomy": True,
    },
    # RWKV-4 scaling ladder (Linear Recurrent WKV TimeMix + explicit ChannelMix MLP -> allows 0%-MLP!)
    "rwkv4_430m": {
        "repo": "RWKV/rwkv-4-430m-pile",
        "family": "rwkv",
        "n_layer": 24,
        "hidden_size": 1024,
        "state_size": None,
        "anatomy": True,
    },
    "rwkv4_1.5b": {
        "repo": "RWKV/rwkv-4-1b5-pile",
        "family": "rwkv",
        "n_layer": 24,
        "hidden_size": 2048,
        "state_size": None,
        "anatomy": True,
    },
    "rwkv4_3b": {
        "repo": "RWKV/rwkv-4-3b-pile",
        "family": "rwkv",
        "n_layer": 32,
        "hidden_size": 2560,
        "state_size": None,
        "anatomy": True,
    },
}


def _cleanup_mem() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# 2. Version-Agnostic Frozen Non-Transformer Slice & Exact Causal Ablations
# ---------------------------------------------------------------------------


class _ZeroRwkvFFN(nn.Module):
    """Exact 0%-MLP ChannelMix replacement for RwkvBlock (preserves (delta, state) tuple API)."""

    def forward(self, hidden: Tensor, state: Any = None) -> tuple[Tensor, Any]:
        return torch.zeros_like(hidden), state


def _hillis_steele_scan(dA: Tensor, dBx: Tensor) -> Tensor:
    """Exact O(log L) parallel associative scan for h_t = dA_t * h_{t-1} + dBx_t.

    dA, dBx: [B, D, L, N] float32. Matches sequential Mamba-1 / Falcon-Mamba scan
    to 3e-8 max_abs_diff while eliminating the 64-step Python loop (15x-30x faster on GPU).
    """
    L = int(dA.shape[2])
    a = dA
    b = dBx
    step = 1
    while step < L:
        b = torch.cat([b[:, :, :step], a[:, :, step:] * b[:, :, :-step] + b[:, :, step:]], dim=2)
        a = torch.cat([a[:, :, :step], a[:, :, step:] * a[:, :, :-step]], dim=2)
        step *= 2
    return b


def _fast_mamba1_block_forward(block: nn.Module, hidden_states: Tensor, *, is_falcon: bool) -> Tensor:
    """Vectorized exact parallel-scan forward for MambaBlock & FalconMambaBlock (<5e-8 vs stock)."""
    residual = hidden_states
    h = block.norm(hidden_states.to(dtype=block.norm.weight.dtype))
    if getattr(block, "residual_in_fp32", False):
        residual = residual.to(torch.float32)

    mixer = block.mixer
    dtype = h.dtype
    _, L, _ = h.shape
    proj = mixer.in_proj(h).transpose(1, 2)               # [B, 2*D, L]
    x_raw, gate = proj.chunk(2, dim=1)                    # [B, D, L]
    x_conv = F.silu(mixer.conv1d(x_raw)[..., :L])         # [B, D, L]
    xp = mixer.x_proj(x_conv.transpose(1, 2))             # [B, L, dt_rank + 2*N] (fires LTI hooks!)
    dt_raw, B_mat, C_mat = torch.split(
        xp, [int(mixer.time_step_rank), int(mixer.ssm_state_size), int(mixer.ssm_state_size)], dim=-1
    )
    if is_falcon:
        def _fnorm(attr: str, t: Tensor) -> Tensor:
            ln = getattr(mixer, attr, None)
            if ln is not None:
                return ln(t)
            eps = float(getattr(mixer, "rms_eps", 1e-6))
            return (t.float() * torch.rsqrt(t.float().pow(2).mean(-1, keepdim=True) + eps)).to(t.dtype)
        dt_raw = _fnorm("dt_layernorm", dt_raw)
        B_mat = _fnorm("b_layernorm", B_mat)
        C_mat = _fnorm("c_layernorm", C_mat)
    dt = F.softplus(F.linear(dt_raw, mixer.dt_proj.weight, mixer.dt_proj.bias)).transpose(1, 2).float()
    A = -torch.exp(mixer.A_log.float())                   # [D, N]
    dA = torch.exp(dt.unsqueeze(-1) * A[None, :, None, :])
    dBx = (dt * x_conv.float()).unsqueeze(-1) * B_mat.float().unsqueeze(1)
    H = _hillis_steele_scan(dA, dBx)
    y = (H * C_mat.float().unsqueeze(1)).sum(dim=-1)
    y = y + mixer.D.float()[None, :, None] * x_conv.float()
    y = y * F.silu(gate.float())
    out = mixer.out_proj(y.transpose(1, 2).to(dtype))
    return residual + out


def _fast_mamba2_block_forward(block: nn.Module, hidden_states: Tensor) -> Tensor:
    """Exact 1-chunk Structured State Space Duality (SSD) forward for Mamba2Block (<3e-7 vs stock).

    Replaces HF's naive 6D (b, c, l, s, h, n) intermediate tensor (128 GiB on Mamba-Codestral-7B!)
    with exact causal matmul einsum('bthn,bshn->btsh', C, B) (8.9 MB — 14,000x smaller, 100x faster!).
    Falls back to stock block for T > 192.
    """
    _, T, _ = hidden_states.shape
    if T > 192:
        out = block(hidden_states)
        return out[0] if isinstance(out, tuple) else out

    residual = hidden_states
    h = block.norm(hidden_states.to(dtype=block.norm.weight.dtype))
    if getattr(block, "residual_in_fp32", False):
        residual = residual.to(torch.float32)

    mixer = block.mixer
    dtype = h.dtype
    B_sz = int(h.shape[0])
    proj = mixer.in_proj(h)  # fires LTI hooks!
    gate, xBC, dt_raw = proj.split([int(mixer.intermediate_size), int(mixer.conv_dim), int(mixer.num_heads)], dim=-1)
    xBC = F.silu(mixer.conv1d(xBC.transpose(1, 2))[..., :T]).transpose(1, 2)
    x, B_mat, C_mat = torch.split(
        xBC,
        [int(mixer.intermediate_size), int(mixer.n_groups) * int(mixer.ssm_state_size), int(mixer.n_groups) * int(mixer.ssm_state_size)],
        dim=-1,
    )
    H = int(mixer.num_heads)
    P = int(mixer.head_dim)
    G = int(mixer.n_groups)
    N = int(mixer.ssm_state_size)

    dt = F.softplus(dt_raw.float() + mixer.dt_bias.float())
    lo_dt, hi_dt = mixer.time_step_limit
    dt = dt.clamp(min=lo_dt, max=hi_dt)  # [B, T, H]
    A = -torch.exp(mixer.A_log.float())  # [H]

    x_hp = x.float().view(B_sz, T, H, P)
    B_hn = B_mat.float().view(B_sz, T, G, N).repeat_interleave(H // G, dim=2)
    C_hn = C_mat.float().view(B_sz, T, G, N).repeat_interleave(H // G, dim=2)

    a_cs = torch.cumsum(dt * A[None, None, :], dim=1)  # [B, T, H]
    causal = torch.tril(torch.ones((T, T), dtype=torch.bool, device=h.device))
    diff = (a_cs[:, :, None, :] - a_cs[:, None, :, :]).masked_fill(~causal[None, :, :, None], -1e9)
    L_mat = torch.exp(diff) * causal[None, :, :, None].to(torch.float32)

    CB = torch.einsum("bthn,bshn->btsh", C_hn, B_hn)
    M = CB * L_mat
    y = torch.einsum("btsh,bshp->bthp", M, x_hp * dt.unsqueeze(-1))
    y = y + mixer.D.float()[None, None, :, None] * x_hp
    y = y.reshape(B_sz, T, int(mixer.intermediate_size))
    y = mixer.norm(y.to(dtype), gate)
    out = mixer.out_proj(y.to(dtype))
    return residual + out


def _fast_rwkv4_block_forward(block: nn.Module, hidden: Tensor) -> Tensor:
    """Vectorized exact log-sum-exp WKV forward for RwkvBlock (<2e-7 vs stock, 0 Python loops for T<=96)."""
    if getattr(block, "layer_id", -1) == 0:
        hidden = block.pre_ln(hidden)
    attn = block.attention
    h_ln = block.ln1(hidden)
    dtype = h_ln.dtype
    _, T, _ = h_ln.shape
    if T <= 96:
        shifted = attn.time_shift(h_ln)
        xk = h_ln * attn.time_mix_key + shifted * (1.0 - attn.time_mix_key)
        xv = h_ln * attn.time_mix_value + shifted * (1.0 - attn.time_mix_value)
        xr = h_ln * attn.time_mix_receptance + shifted * (1.0 - attn.time_mix_receptance)
        k = attn.key(xk).float()
        v = attn.value(xv).float()
        r = torch.sigmoid(attn.receptance(xr).float())
        w = -torch.exp(attn.time_decay.float())
        u = attn.time_first.float()
        idx = torch.arange(T, device=h_ln.device)
        diff = idx[:, None] - idx[None, :]
        decay = (diff - 1).clamp_min(0).to(torch.float32)[:, :, None] * w[None, None, :]
        bias = torch.where((diff == 0)[:, :, None], u[None, None, :], decay)
        bias = bias.masked_fill((diff < 0)[:, :, None], float("-inf"))
        logits = k[:, None, :, :] + bias[None, :, :, :]
        p = logits.amax(dim=2, keepdim=True)
        weights = torch.exp(logits - p)
        wkv = (weights * v[:, None, :, :]).sum(dim=2) / weights.sum(dim=2)
        attn_out = attn.output((r * wkv).to(dtype))
    else:
        attn_out, _ = attn(h_ln, state=None, use_cache=False)
    hidden = hidden + attn_out
    ff_out, _ = block.feed_forward(block.ln2(hidden), state=None)
    return hidden + ff_out


class _SingleTensorRecurrentBlock(nn.Module):
    """Thin wrapper around a native Mamba / Mamba2 / FalconMamba / RWKV layer that guarantees
    exact single-Tensor [B, T, d] input/output, dtype hygiene, vectorized exact O(log L) scan,
    and clean hook management.
    """

    def __init__(self, inner: nn.Module, *, family: str, compute_dtype: torch.dtype):
        super().__init__()
        self.inner = inner
        self.family = str(family)
        self.compute_dtype = compute_dtype
        self._hook_handles: list[Any] = []

    def clear_hooks(self) -> None:
        for h in self._hook_handles:
            h.remove()
        self._hook_handles.clear()

    def forward(self, h: Tensor, *args: Any, **kwargs: Any) -> Tensor:
        in_dtype = h.dtype
        x = h.to(self.compute_dtype)
        if self.family == "mamba":
            out = _fast_mamba1_block_forward(self.inner, x, is_falcon=False)
        elif self.family == "falcon_mamba":
            out = _fast_mamba1_block_forward(self.inner, x, is_falcon=True)
        elif self.family == "mamba2":
            out = _fast_mamba2_block_forward(self.inner, x)
        elif self.family == "rwkv":
            out = _fast_rwkv4_block_forward(self.inner, x)
        else:
            out = self.inner(x)
            if isinstance(out, tuple):
                out = out[0]
        return out.to(in_dtype) if in_dtype == torch.float32 and self.compute_dtype != torch.float32 else out


def _permute_rows_inplace(weight: Tensor, gen: torch.Generator) -> None:
    perm = torch.randperm(weight.shape[0], generator=gen, device="cpu").to(weight.device)
    weight.copy_(weight.index_select(0, perm))


def _permute_linear_rows(mod: nn.Module | None, gen: torch.Generator) -> None:
    if mod is None or not hasattr(mod, "weight") or mod.weight is None:
        return
    with torch.no_grad():
        perm = torch.randperm(mod.weight.shape[0], generator=gen, device="cpu").to(mod.weight.device)
        mod.weight.copy_(mod.weight.index_select(0, perm))
        if hasattr(mod, "bias") and mod.bias is not None:
            mod.bias.copy_(mod.bias.index_select(0, perm))


def _apply_mode_to_block_inplace(
    block: nn.Module,
    *,
    family: str,
    mode: str,
    local_idx: int,
    gen: torch.Generator,
) -> None:
    """Apply exact in-place architectural ablation to a deep-copied layer before freezing."""
    if mode in ("intact", "pretrained"):
        return

    if family == "rwkv":
        if mode == "0mlp":
            block.feed_forward = _ZeroRwkvFFN()
        elif mode == "keep_L0_1_mlp":
            if local_idx >= 2:
                block.feed_forward = _ZeroRwkvFFN()
        elif mode == "row_shuffle":
            block.feed_forward = _ZeroRwkvFFN()
            attn = block.attention
            for attr in ("key", "value", "receptance", "output"):
                _permute_linear_rows(getattr(attn, attr, None), gen)
        else:
            raise ValueError(f"Unsupported RWKV mode: {mode!r}")
        return

    # Mamba-1 / Falcon-Mamba / Mamba-2
    mixer = block.mixer
    if mode == "no_conv1d":
        with torch.no_grad():
            # Depthwise causal conv1d weight has shape [channels, 1, kernel_size];
            # setting [..., -1] = 1.0 and bias = 0 gives exact causal identity conv1d(x)[t] = x[t]!
            mixer.conv1d.weight.zero_()
            mixer.conv1d.weight[:, :, -1] = 1.0
            if mixer.conv1d.bias is not None:
                mixer.conv1d.bias.zero_()
        return

    if mode == "conv1d_only":
        with torch.no_grad():
            if family in ("mamba", "falcon_mamba"):
                # x_proj outputs [time_step_rank, ssm_state_size (B), ssm_state_size (C)]
                dt_rank = int(mixer.time_step_rank)
                n_state = int(mixer.ssm_state_size)
                mixer.x_proj.weight[dt_rank : dt_rank + n_state].zero_()
                if getattr(mixer.x_proj, "bias", None) is not None:
                    mixer.x_proj.bias[dt_rank : dt_rank + n_state].zero_()
                if hasattr(mixer, "b_layernorm") and mixer.b_layernorm is not None:
                    if hasattr(mixer.b_layernorm, "weight") and mixer.b_layernorm.weight is not None:
                        mixer.b_layernorm.weight.zero_()
                    if hasattr(mixer.b_layernorm, "bias") and mixer.b_layernorm.bias is not None:
                        mixer.b_layernorm.bias.zero_()
            elif family == "mamba2":
                # conv1d outputs [intermediate_size (x), n_groups*ssm_state_size (B), n_groups*ssm_state_size (C)]
                d_in = int(mixer.intermediate_size)
                b_dim = int(mixer.n_groups) * int(mixer.ssm_state_size)
                mixer.conv1d.weight[d_in : d_in + b_dim].zero_()
                if mixer.conv1d.bias is not None:
                    mixer.conv1d.bias[d_in : d_in + b_dim].zero_()
        return

    if mode == "row_shuffle":
        _permute_linear_rows(getattr(mixer, "in_proj", None), gen)
        _permute_linear_rows(getattr(mixer, "out_proj", None), gen)
        if family in ("mamba", "falcon_mamba"):
            _permute_linear_rows(getattr(mixer, "x_proj", None), gen)
            _permute_linear_rows(getattr(mixer, "dt_proj", None), gen)
        return

    if mode == "no_selectivity":
        # Handled via strictly causal calibrated constant hooks in FrozenRecurrentSlice.install_lti_hooks()
        return

    raise ValueError(f"Unsupported SSM mode: {mode!r} for family={family!r}")


class FrozenRecurrentSlice(nn.Module):
    """Frozen slice of a non-Transformer recurrent/SSM model (Mamba-1, Mamba-2 SSD,
    Falcon-Mamba, or RWKV-4) matching FrozenHFSlice / FrozenProGenAttnSlice API 1:1.
    """

    def __init__(
        self,
        layers: Sequence[_SingleTensorRecurrentBlock],
        *,
        hidden_dim: int,
        family: str,
        mode: str,
        compute_dtype: torch.dtype,
        layer_indices: Sequence[int],
    ):
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.hidden_dim = int(hidden_dim)
        self.d_model = int(hidden_dim)
        self.hidden_size = int(hidden_dim)
        self.n_layers = len(self.layers)
        self.family = str(family)
        self.mode = str(mode)
        self.compute_dtype = compute_dtype
        self.layer_indices = [int(i) for i in layer_indices]
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

    def sub_slice(self, start: int, end: int) -> "FrozenRecurrentSlice":
        return FrozenRecurrentSlice(
            list(self.layers[int(start) : int(end)]),
            hidden_dim=self.hidden_dim,
            family=self.family,
            mode=self.mode,
            compute_dtype=self.compute_dtype,
            layer_indices=self.layer_indices[int(start) : int(end)],
        )

    @torch.no_grad()
    def install_lti_hooks(self, *, device: torch.device | str, seed: int = 18055) -> None:
        """Convert Selective SSM (Mamba-1/2, Falcon-Mamba) into a STRICTLY CAUSAL
        input-independent LTI S4 model by calibrating fixed constant (dt_bar, B_bar, C_bar)
        once on a deterministic Gaussian probe and hooking them in place of input-dependent projections.
        """
        if self.family not in ("mamba", "falcon_mamba", "mamba2"):
            return
        dev = torch.device(device)
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        probe = torch.randn((4, 24, self.hidden_dim), generator=gen).to(device=dev, dtype=self.compute_dtype)

        h = probe
        for blk in self.layers:
            assert isinstance(blk, _SingleTensorRecurrentBlock)
            blk.clear_hooks()
            mixer = blk.inner.mixer
            captured: dict[str, Tensor] = {}

            if self.family in ("mamba", "falcon_mamba"):
                def _cap_xp(_mod: nn.Module, _inp: Any, out: Tensor) -> None:
                    captured["xp"] = out.detach().mean(dim=(0, 1), keepdim=True).clone()

                h_tmp = mixer.x_proj.register_forward_hook(_cap_xp)
                h = blk(h)
                h_tmp.remove()
                const_xp = captured["xp"].to(device=dev)

                def _make_xp_hook(c_xp: Tensor):
                    def _hook(_mod: nn.Module, _inp: Any, out: Tensor) -> Tensor:
                        return c_xp.to(device=out.device, dtype=out.dtype).expand_as(out)
                    return _hook

                blk._hook_handles.append(mixer.x_proj.register_forward_hook(_make_xp_hook(const_xp)))
            elif self.family == "mamba2":
                d_in = int(mixer.intermediate_size)
                # projected_states = [gate (d_in), x (d_in), B (G*N), C (G*N), dt (num_heads)]
                # Replacing [..., 2*d_in :] directly on mixer.in_proj makes (B, C, dt) 100%
                # input-independent (strictly causal LTI S4) regardless of conv1d kernel dispatch!
                split_sel = 2 * d_in

                def _cap_in(_mod: nn.Module, _inp: Any, out: Tensor) -> None:
                    captured["sel"] = out[..., split_sel:].detach().mean(dim=(0, 1), keepdim=True).clone()

                h1 = mixer.in_proj.register_forward_hook(_cap_in)
                h = blk(h)
                h1.remove()
                const_sel = captured["sel"].to(device=dev)

                def _make_in_hook(c_sel: Tensor, idx_sel: int):
                    def _hook(_mod: nn.Module, _inp: Any, out: Tensor) -> Tensor:
                        sel_rep = c_sel.to(device=out.device, dtype=out.dtype).expand(
                            out.shape[0], out.shape[1], out.shape[2] - idx_sel
                        )
                        return torch.cat([out[..., :idx_sel], sel_rep], dim=-1)
                    return _hook

                blk._hook_handles.append(mixer.in_proj.register_forward_hook(_make_in_hook(const_sel, split_sel)))

    def forward(self, h: Tensor, position_ids: Tensor | None = None, **kwargs: Any) -> Tensor:
        x = h.to(self.compute_dtype)
        for blk in self.layers:
            x = blk(x)
        return x


def _get_model_blocks(model: nn.Module, family: str) -> nn.ModuleList:
    if family == "rwkv":
        return model.blocks
    return model.layers


def load_recurrent_full_model(
    tag: str,
    *,
    compute_dtype: torch.dtype,
    dry: bool = False,
) -> tuple[nn.Module, str, int]:
    """Load the base non-Transformer HF model on CPU (low_cpu_mem_usage=True), or build
    a fast synthetic equivalent when ``dry=True``.
    """
    spec = SSM_MODEL_SPECS[tag]
    family = str(spec["family"])
    if dry:
        # Use mismatched dim (48 vs feynman_v2 32) so Gate-2 catches any (d_src, d_tgt) gauge shape bug!
        return build_synthetic_recurrent_model(family=family, n_layer=8, hidden_size=48, seed=18000 + abs(hash(tag)) % 97)

    from transformers import FalconMambaModel, Mamba2Model, MambaModel, RwkvModel

    repo = str(spec["repo"])
    cls_map = {
        "mamba": MambaModel,
        "mamba2": Mamba2Model,
        "falcon_mamba": FalconMambaModel,
        "rwkv": RwkvModel,
    }
    cls = cls_map[family]
    # Note: transformers 5.x accepts dtype= (preferred over deprecated torch_dtype=)
    try:
        m = cls.from_pretrained(repo, dtype=compute_dtype, low_cpu_mem_usage=True)
    except TypeError:
        m = cls.from_pretrained(repo, torch_dtype=compute_dtype, low_cpu_mem_usage=True)
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    d = int(getattr(m.config, "hidden_size", spec["hidden_size"]))
    return m, family, d


def build_synthetic_recurrent_model(
    *,
    family: str,
    n_layer: int = 8,
    hidden_size: int = 32,
    seed: int = 42,
) -> tuple[nn.Module, str, int]:
    from transformers import (
        FalconMambaConfig,
        FalconMambaModel,
        Mamba2Config,
        Mamba2Model,
        MambaConfig,
        MambaModel,
        RwkvConfig,
        RwkvModel,
    )

    torch.manual_seed(int(seed))
    if family == "mamba":
        cfg = MambaConfig(
            vocab_size=128, hidden_size=hidden_size, state_size=8,
            num_hidden_layers=n_layer, expand=2, conv_kernel=4,
        )
        m = MambaModel(cfg)
    elif family == "mamba2":
        cfg = Mamba2Config(
            vocab_size=128, hidden_size=hidden_size, state_size=16,
            num_hidden_layers=n_layer, expand=2, num_heads=4, head_dim=(hidden_size * 2) // 4,
            n_groups=1, conv_kernel=4, chunk_size=8,
        )
        m = Mamba2Model(cfg)
    elif family == "falcon_mamba":
        cfg = FalconMambaConfig(
            vocab_size=128, hidden_size=hidden_size, state_size=8,
            num_hidden_layers=n_layer, expand=2, conv_kernel=4,
        )
        m = FalconMambaModel(cfg)
    elif family == "rwkv":
        cfg = RwkvConfig(
            vocab_size=128, hidden_size=hidden_size,
            num_hidden_layers=n_layer, attention_hidden_size=hidden_size,
        )
        m = RwkvModel(cfg)
    else:
        raise ValueError(f"Unknown recurrent family: {family!r}")
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m, family, hidden_size


def build_recurrent_slice_from_model(
    full_model: nn.Module,
    *,
    family: str,
    hidden_size: int,
    start: int,
    end: int,
    mode: str,
    compute_dtype: torch.dtype,
    device: torch.device | str,
    seed: int = 18010,
) -> FrozenRecurrentSlice:
    """Deep-copy ``blocks[start : end + 1]``, apply exact ablation ``mode``, move to ``device``."""
    raw_blocks = _get_model_blocks(full_model, family)
    lo = max(0, int(start))
    hi = min(len(raw_blocks) - 1, int(end))
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 131)

    wrapped: list[_SingleTensorRecurrentBlock] = []
    for local_i, li in enumerate(range(lo, hi + 1)):
        blk = copy.deepcopy(raw_blocks[li]).to(dtype=compute_dtype)
        # In Mamba-2 SSD, chunk_size is purely an algorithmic block size (diff < 3e-7 vs 256),
        # while HF's naive torch_forward allocates (b, c, l, s, h, n) = 128 GiB at chunk_size=256!
        # Setting chunk_size=8 shrinks that 6D tensor 512x (to <= 1 GB) and eliminates padding waste.
        if family == "mamba2" and hasattr(blk, "mixer") and hasattr(blk.mixer, "chunk_size"):
            blk.mixer.chunk_size = min(int(blk.mixer.chunk_size), 8)
        _apply_mode_to_block_inplace(blk, family=family, mode=mode, local_idx=local_i, gen=gen)
        blk.eval()
        for p in blk.parameters():
            p.requires_grad_(False)
        wrapped.append(_SingleTensorRecurrentBlock(blk, family=family, compute_dtype=compute_dtype))

    sl = FrozenRecurrentSlice(
        wrapped,
        hidden_dim=hidden_size,
        family=family,
        mode=mode,
        compute_dtype=compute_dtype,
        layer_indices=list(range(lo, hi + 1)),
    ).to(device)
    if mode == "no_selectivity":
        sl.install_lti_hooks(device=device, seed=int(seed) + 77)
    return sl


# ---------------------------------------------------------------------------
# 3. Phase 1 — Non-Transformer Physics Scaling & White-Box Causal Anatomy
# ---------------------------------------------------------------------------


def _candidate_depth_bands(n_layer: int, *, dry: bool) -> list[tuple[str, int, int]]:
    if dry:
        return [
            ("early", 0, min(3, n_layer - 1)),
            ("mid", max(0, n_layer // 2 - 2), min(n_layer - 1, n_layer // 2 + 1)),
            ("late", max(0, n_layer - 4), n_layer - 1),
        ]
    # 3 clean non-overlapping 8-layer depth bands (early / mid / late)
    w8 = min(8, n_layer)
    mid_lo = max(0, (n_layer - w8) // 2)
    return [
        ("early8", 0, w8 - 1),
        ("mid8", mid_lo, mid_lo + w8 - 1),
        ("late8", max(0, n_layer - w8), n_layer - 1),
    ]


def _eval_slice_triple(
    sl: FrozenRecurrentSlice,
    *,
    c1a_task: Any,
    c2_task: Any,
    p2_train_task: Any,
    p2_eval_task: Any,
    device: torch.device,
    train_steps: int,
    p2_train_steps: int,
    batch_size: int,
    seed: int,
    dry: bool,
    pre_readout_rmsnorm: bool = True,
) -> dict[str, Any]:
    _, c1a = _fit_and_eval_adapter(
        sl, c1a_task, device=device, train_steps=train_steps, batch_size=batch_size,
        lr=5e-3, pre_readout_rmsnorm=pre_readout_rmsnorm, seed=seed, dry=dry,
    )
    _, c2 = _fit_and_eval_adapter(
        sl, c2_task, device=device, train_steps=train_steps, batch_size=batch_size,
        lr=5e-3, pre_readout_rmsnorm=pre_readout_rmsnorm, seed=seed + 10, dry=dry,
    )
    _, shuf_p2 = _fit_and_eval_adapter(
        sl, p2_train_task, eval_task=p2_eval_task, device=device,
        train_steps=p2_train_steps, batch_size=batch_size,
        lr=1e-2, pre_readout_rmsnorm=True, seed=seed + 20, dry=dry,
    )
    shuf_p2["length_gain"] = float(shuf_p2["eval_l16"] - shuf_p2["eval_l64"])
    return {"c1a": c1a, "c2": c2, "shuf_p2": shuf_p2}


def run_phase1_non_transformer_physics(
    *,
    out_dir: Path,
    s3_sync_prefix: str | None,
    models: Sequence[str],
    device: torch.device,
    compute_dtype: torch.dtype,
    train_steps: int,
    p2_train_steps: int,
    batch_size: int,
    dry: bool,
    resume: bool,
) -> dict[str, Any]:
    pdir = out_dir / "phase1_non_transformer_physics"
    pdir.mkdir(parents=True, exist_ok=True)

    c1a_task = InContextLinearRegressionTask(d=4 if dry else 8, noise_std=0.1)
    c2_task = InContextLDSTask(d=2 if dry else 6)
    p2_train = ShuffledHaarLorenz63Task(
        pool_size=32 if dry else 2048, pool_length=16 if dry else 64,
        pool_seed=18101, pool_device=str(device),
    )
    p2_eval = ShuffledHaarLorenz63Task(
        pool_size=32 if dry else 512, pool_length=16 if dry else 64,
        pool_seed=18202, pool_device=str(device),
    )

    results: dict[str, Any] = {}
    for tag in models:
        mpath = pdir / f"{tag}.json"
        if resume and is_valid_json(mpath):
            print(f"[Exp17M Phase1] Skipping completed {tag} (--resume)", flush=True)
            results[tag] = _load_json(mpath)
            continue

        spec = SSM_MODEL_SPECS[tag]
        print(f"[Exp17M Phase1] === Loading {tag} ({spec['repo']}, family={spec['family']}) ===", flush=True)
        t0 = time.time()
        full_model, family, d_model = load_recurrent_full_model(tag, compute_dtype=compute_dtype, dry=dry)
        n_layer = len(_get_model_blocks(full_model, family))
        base_mode = "0mlp" if family == "rwkv" else "intact"

        # 1. Depth-band scan on C1a and C2 (short scan steps -> find exact active band!)
        scan_steps = 8 if dry else max(250, train_steps // 2)
        bands = _candidate_depth_bands(n_layer, dry=dry)
        depth_scan: dict[str, Any] = {}
        best_band_name = bands[0][0]
        best_band_slice = [bands[0][1], bands[0][2]]
        best_score = float("inf")

        for bname, lo, hi in bands:
            sl = build_recurrent_slice_from_model(
                full_model, family=family, hidden_size=d_model, start=lo, end=hi,
                mode=base_mode, compute_dtype=compute_dtype, device=device, seed=18010,
            )
            _, c1a_s = _fit_and_eval_adapter(
                sl, c1a_task, device=device, train_steps=scan_steps, batch_size=batch_size,
                lr=3e-3, pre_readout_rmsnorm=True, seed=18020, dry=dry,
            )
            _, c2_s = _fit_and_eval_adapter(
                sl, c2_task, device=device, train_steps=scan_steps, batch_size=batch_size,
                lr=3e-3, pre_readout_rmsnorm=True, seed=18030, dry=dry,
            )
            depth_scan[bname] = {
                "slice": [lo, hi],
                "c1a_l64": float(c1a_s["eval_l64"]),
                "c2_l64": float(c2_s["eval_l64"]),
                "c1a_l16": float(c1a_s["eval_l16"]),
                "c2_l16": float(c2_s["eval_l16"]),
            }
            sc = 0.5 * (float(c1a_s["eval_l64"]) + float(c2_s["eval_l64"]))
            print(
                f"  [Scan {tag} {bname} L{lo}..{hi} ({base_mode})] "
                f"C1a={c1a_s['eval_l64']:.4f} C2={c2_s['eval_l64']:.4f}",
                flush=True,
            )
            if sc < best_score:
                best_score = sc
                best_band_name = bname
                best_band_slice = [lo, hi]
            del sl
            _cleanup_mem()

        # 2. Full evaluation + White-Box Causal Anatomy on the optimal band!
        lo, hi = best_band_slice
        if family == "rwkv":
            eval_modes = ["0mlp", "keep_L0_1_mlp", "intact", "row_shuffle"]
        elif spec.get("anatomy", False) or dry:
            eval_modes = ["intact", "no_conv1d", "conv1d_only", "no_selectivity", "row_shuffle"]
        else:
            eval_modes = ["intact", "row_shuffle"]

        conditions: dict[str, Any] = {}
        for m_idx, mode in enumerate(eval_modes):
            sl = build_recurrent_slice_from_model(
                full_model, family=family, hidden_size=d_model, start=lo, end=hi,
                mode=mode, compute_dtype=compute_dtype, device=device, seed=18040 + m_idx,
            )
            ev = _eval_slice_triple(
                sl, c1a_task=c1a_task, c2_task=c2_task, p2_train_task=p2_train, p2_eval_task=p2_eval,
                device=device, train_steps=train_steps, p2_train_steps=p2_train_steps,
                batch_size=batch_size, seed=18050 + m_idx * 100, dry=dry, pre_readout_rmsnorm=True,
            )
            conditions[mode] = ev
            print(
                f"  [Anatomy {tag} L{lo}..{hi} | {mode:14s}] "
                f"C1a={ev['c1a']['eval_l64']:.4f} C2={ev['c2']['eval_l64']:.4f} "
                f"Shuf-P2={ev['shuf_p2']['eval_l64']:.4f}",
                flush=True,
            )
            del sl
            _cleanup_mem()

        del full_model
        _cleanup_mem()
        if not dry:
            evict_hf_model_cache(str(spec["repo"]))

        prim = conditions[base_mode]
        rs = conditions["row_shuffle"]
        rec = {
            "schema_version": SCHEMA_VERSION,
            "tag": tag,
            "repo": spec["repo"],
            "family": family,
            "n_layer": n_layer,
            "hidden_size": d_model,
            "state_size": spec["state_size"],
            "base_mode": base_mode,
            "best_band": best_band_name,
            "opt_slice": best_band_slice,
            "depth_scan": depth_scan,
            "conditions": conditions,
            "c1a_l64": float(prim["c1a"]["eval_l64"]),
            "c1a_row_shuffle_l64": float(rs["c1a"]["eval_l64"]),
            "c2_l64": float(prim["c2"]["eval_l64"]),
            "c2_row_shuffle_l64": float(rs["c2"]["eval_l64"]),
            "shuf_p2_l64": float(prim["shuf_p2"]["eval_l64"]),
            "shuf_p2_row_shuffle_l64": float(rs["shuf_p2"]["eval_l64"]),
            "elapsed_sec": float(time.time() - t0),
        }
        atomic_write_json(mpath, strip_non_json(rec))
        results[tag] = rec
        if s3_sync_prefix:
            sync_dir_to_s3(out_dir, s3_sync_prefix)

    summary = {"schema_version": SCHEMA_VERSION, "models": results}
    atomic_write_json(out_dir / "phase1_summary.json", strip_non_json(summary))
    if s3_sync_prefix:
        sync_dir_to_s3(out_dir, s3_sync_prefix)
    return summary


# ---------------------------------------------------------------------------
# 4. Phase 2 — Zero-Ontology Cross-Paradigm Stitching (SSM/RWKV <-> Softmax!)
# ---------------------------------------------------------------------------


def _load_paradigm_crystal(
    tag: str,
    *,
    phase1_results: dict[str, Any],
    device: torch.device,
    compute_dtype: torch.dtype,
    mode_override: str | None = None,
    dry: bool = False,
) -> tuple[nn.Module, int, float]:
    """Return ``(backbone, split_idx, lr)`` for either a Softmax Attention reference
    (``feynman_v2``, ``qwen25_7b``) or a Non-Transformer SSM/RWKV slice.
    """
    if tag == "feynman_v2":
        d = 32 if dry else 512
        op = build_feynman_v2_operator(
            d_model=d, n_layers=4, n_heads=8, head_dim=d // 8,
            compute_dtype=torch.float32 if dry else compute_dtype, seed=42,
        ).to(device).eval()
        for p in op.parameters():
            p.requires_grad_(False)
        return op, 1, 1e-2

    if tag == "qwen25_7b":
        if dry:
            cfg = CompilerConfig(
                n_layers=4, hidden_size=48, n_heads=4, head_dim=12, ffn_size=96,
                vocab_size=128, max_seq_len=128, rope_theta=10000.0, tie_word_embeddings=True,
            )
            torch.manual_seed(18099)
            lm = TinyCompilerLM(cfg)
            return FrozenCompilerSlice(lm, start=0, end=3, compute_dtype=torch.float32, zero_mlp=True).to(device), 2, 1e-2
        sl = FrozenHFSlice.from_pretrained_selective(
            "Qwen/Qwen2.5-7B", start=10, end=17, compute_dtype=compute_dtype,
            zero_mlp=True, grad_checkpointing=False, device=device,
        )
        return sl.eval(), 4, 3e-3

    # Non-Transformer SSM / RWKV tag (supports optional suffix "_0mlp" or "_intact")
    base_tag = tag
    explicit_mode = mode_override
    if tag.endswith("_0mlp"):
        base_tag = tag[:-5]
        explicit_mode = "0mlp"
    elif tag.endswith("_intact"):
        base_tag = tag[:-7]
        explicit_mode = "intact"

    spec = SSM_MODEL_SPECS[base_tag]
    family = str(spec["family"])
    mode = explicit_mode or ("0mlp" if family == "rwkv" else "intact")
    p1 = phase1_results.get(base_tag, {})
    opt_lo, opt_hi = p1.get("opt_slice", [0, 3 if dry else 7])
    # Cap slice at 8 layers for clean 4|4 midpoint parity in stitching
    if (opt_hi - opt_lo + 1) > 8 and not dry:
        mid = (opt_lo + opt_hi) // 2
        opt_lo = max(0, mid - 3)
        opt_hi = opt_lo + 7

    full_model, family, d_model = load_recurrent_full_model(base_tag, compute_dtype=compute_dtype, dry=dry)
    sl = build_recurrent_slice_from_model(
        full_model, family=family, hidden_size=d_model, start=int(opt_lo), end=int(opt_hi),
        mode=mode, compute_dtype=compute_dtype, device=device, seed=18110,
    )
    del full_model
    _cleanup_mem()
    sp = max(1, sl.n_layers // 2)
    return sl, sp, 3e-3


@torch.no_grad()
def _eval_zero_shear_midpoint_stitch(
    model_a: nn.Module,
    model_b: nn.Module,
    task: Any,
    split_a: int,
    split_b: int,
    *,
    cal_length: int,
    test_length: int,
    n_cal: int,
    n_test: int,
    device: torch.device,
    batch_size: int,
    dry: bool,
) -> dict[str, Any]:
    """Complement ``evaluate_airtight_stitch`` (IsoProc & GL(d) Ridge) with exact
    Zero-Shear Spectral-Whitened ``O(r) x D_+`` midpoint stitching and its Matched-Spectrum
    Haar Null ``O(r)_rand x D_+`` on the identical held-out ``L_test=64`` episodes.
    """
    from studies.borrowed_geometry.lib.exp17a_physics import (
        _batch_task_error,
        _decode_from_backbone_exit,
        _model_readout_from_captured,
        _run_model_capture_layer_steps,
        _run_second_half_and_readout,
        _split_backbone_halves,
    )
    from studies.borrowed_geometry.lib.tasks import derive_seed

    task_id = getattr(task, "name", type(task).__name__)
    loss_kind = str(getattr(task, "loss_kind", "mse"))
    _, sec_a = _split_backbone_halves(model_a.backbone, split_a)
    _, sec_b = _split_backbone_halves(model_b.backbone, split_b)
    na = len(model_a.backbone.layers)
    nb = len(model_b.backbone.layers)
    sa_steps = {0, split_a, na}
    sb_steps = {0, split_b, nb}

    za_mid, zb_mid = [], []
    for bi in range(max(1, math.ceil(n_cal / batch_size))):
        bs = min(batch_size, n_cal - bi * batch_size)
        if bs <= 0:
            break
        b = task.sample(bs, cal_length, seed=derive_seed(f"exp17m_sw::{task_id}::cal::{cal_length}::{bi}"))
        b_dev = TaskBatch(b.inputs.to(device), b.targets.to(device), b.mask.to(device), b.length)
        ca = _run_model_capture_layer_steps(model_a, b_dev, sa_steps)
        cb = _run_model_capture_layer_steps(model_b, b_dev, sb_steps)
        za_mid.append(ca[split_a].cpu())
        zb_mid.append(cb[split_b].cpu())
    Za = torch.cat(za_mid, 0)
    Zb = torch.cat(zb_mid, 0)

    rank_cap = 16 if dry else 128
    sw_ab = fit_spectral_whitened_orth_gauge(Za, Zb, rank_cap=rank_cap, n_rand_draws=2 if dry else 5, seed=18130)
    sw_ba = fit_spectral_whitened_orth_gauge(Zb, Za, rank_cap=rank_cap, n_rand_draws=2 if dry else 5, seed=18131)

    def _eval_dir(sw_obj: dict[str, Any], is_ab: bool) -> dict[str, Any]:
        S_m = sw_obj["S"].to(device)
        b_v = sw_obj["b"].to(device)
        rand_S = [(rd["S"].to(device), rd["b"].to(device)) for rd in sw_obj["rand_draws"]]
        dst_sec = sec_b if is_ab else sec_a
        dst_mod = model_b if is_ab else model_a
        sp_src = split_a if is_ab else split_b
        sp_dst = split_b if is_ab else split_a
        src_mod = model_a if is_ab else model_b
        src_steps = sa_steps if is_ab else sb_steps

        acc_sw = 0.0
        acc_rands = [0.0 for _ in rand_S]
        cnt_tot = 0
        for bi in range(max(1, math.ceil(n_test / batch_size))):
            bs = min(batch_size, n_test - bi * batch_size)
            if bs <= 0:
                break
            b = task.sample(bs, test_length, seed=derive_seed(f"exp17m_sw::{task_id}::test::{test_length}::{bi}"))
            T_te = int(b.inputs.shape[1])
            b_dev = TaskBatch(b.inputs.to(device), b.targets.to(device), b.mask.to(device), b.length)
            cs = _run_model_capture_layer_steps(src_mod, b_dev, src_steps)
            hm = F.linear(cs[sp_src].float(), S_m, b_v)
            hro = _run_second_half_and_readout(dst_sec, dst_mod, sp_dst, hm, T_te)
            pred = _decode_from_backbone_exit(dst_mod, hro)
            e_sw, cnt = _batch_task_error(pred, b, loss_kind, task)
            acc_sw += e_sw
            cnt_tot += cnt
            for ri, (Sr, br) in enumerate(rand_S):
                hm_r = F.linear(cs[sp_src].float(), Sr, br)
                hro_r = _run_second_half_and_readout(dst_sec, dst_mod, sp_dst, hm_r, T_te)
                er, _ = _batch_task_error(_decode_from_backbone_exit(dst_mod, hro_r), b, loss_kind, task)
                acc_rands[ri] += er
        return {
            "sw_orth_mse": float(acc_sw / max(1, cnt_tot)),
            "sw_rand_mean_mse": float(statistics.mean(r / max(1, cnt_tot) for r in acc_rands)),
            "sw_fit_r2": float(sw_obj["fit_r2"]),
            "sw_orth_err": float(sw_obj["orth_err"]),
            "sw_rank_r": int(sw_obj["rank_r"]),
            "sw_aniso_ratio": float(sw_obj["spectral_anisotropy_ratio"]),
            "sw_kappa_x": float(sw_obj["kappa_x"]),
            "sw_kappa_y": float(sw_obj["kappa_y"]),
        }

    return {
        "a_to_b": _eval_dir(sw_ab, True),
        "b_to_a": _eval_dir(sw_ba, False),
    }


def run_phase2_cross_paradigm_stitch(
    *,
    out_dir: Path,
    s3_sync_prefix: str | None,
    phase1_results: dict[str, Any],
    stitch_pairs: Sequence[tuple[str, str]],
    stitch_tasks: Sequence[str],
    device: torch.device,
    compute_dtype: torch.dtype,
    train_steps: int,
    batch_size: int,
    n_perm: int,
    dry: bool,
    resume: bool,
) -> dict[str, Any]:
    pdir = out_dir / "phase2_cross_paradigm_stitch"
    pdir.mkdir(parents=True, exist_ok=True)

    task_map = {
        "c2": InContextLDSTask(d=2 if dry else 6),
        "c1a": InContextLinearRegressionTask(d=4 if dry else 8, noise_std=0.1),
    }

    stitch_out: dict[str, Any] = {}
    for tname in stitch_tasks:
        task = task_map[tname]
        for a_tag, b_tag in stitch_pairs:
            pkey = f"{tname}__{a_tag}__vs__{b_tag}"
            ppath = pdir / f"{pkey}.json"
            if resume and is_valid_json(ppath):
                print(f"[Exp17M Phase2] Skipping completed {pkey} (--resume)", flush=True)
                stitch_out[pkey] = _load_json(ppath)
                continue

            print(f"[Exp17M Phase2] === Stitching [{tname.upper()}] {a_tag} <-> {b_tag} ===", flush=True)
            t0 = time.time()
            bb_a, sp_a, lr_a = _load_paradigm_crystal(
                a_tag, phase1_results=phase1_results, device=device, compute_dtype=compute_dtype, dry=dry,
            )
            mod_a, ev_a = _fit_and_eval_adapter(
                bb_a, task, device=device, train_steps=train_steps, batch_size=batch_size,
                lr=lr_a, pre_readout_rmsnorm=True, seed=18200 + abs(hash((tname, a_tag))) % 97, dry=dry,
            )
            bb_b, sp_b, lr_b = _load_paradigm_crystal(
                b_tag, phase1_results=phase1_results, device=device, compute_dtype=compute_dtype, dry=dry,
            )
            mod_b, ev_b = _fit_and_eval_adapter(
                bb_b, task, device=device, train_steps=train_steps, batch_size=batch_size,
                lr=lr_b, pre_readout_rmsnorm=True, seed=18250 + abs(hash((tname, b_tag))) % 97, dry=dry,
            )
            print(
                f"  [Fit {tname}] {a_tag}(sp={sp_a}/{len(bb_a.layers)})={ev_a['eval_l64']:.4f} | "
                f"{b_tag}(sp={sp_b}/{len(bb_b.layers)})={ev_b['eval_l64']:.4f}",
                flush=True,
            )

            st = strip_non_json(
                evaluate_airtight_stitch(
                    mod_a, mod_b, task, sp_a, sp_b,
                    cal_length=8 if dry else 16,
                    test_length=16 if dry else 64,
                    n_cal=24 if dry else 256,
                    n_test=24 if dry else 256,
                    n_perm=4 if dry else int(n_perm),
                    device=device,
                    batch_size=min(batch_size, 32),
                    perm_seed=18300 + abs(hash(pkey)) % 997,
                )
            )
            sw = strip_non_json(
                _eval_zero_shear_midpoint_stitch(
                    mod_a, mod_b, task, sp_a, sp_b,
                    cal_length=8 if dry else 16,
                    test_length=16 if dry else 64,
                    n_cal=24 if dry else 256,
                    n_test=24 if dry else 256,
                    device=device,
                    batch_size=min(batch_size, 32),
                    dry=dry,
                )
            )

            rec = {
                "schema_version": SCHEMA_VERSION,
                "pair": pkey,
                "task": tname,
                "model_a": a_tag,
                "model_b": b_tag,
                "split_a": sp_a,
                "split_b": sp_b,
                "intact_a": ev_a,
                "intact_b": ev_b,
                "airtight": st,
                "zero_shear_sw": sw,
                "elapsed_sec": float(time.time() - t0),
            }
            atomic_write_json(ppath, rec)
            stitch_out[pkey] = rec

            ab_p, ab_r = st["a_to_b"]["procrustes"], st["a_to_b"]["ridge"]
            ba_p, ba_r = st["b_to_a"]["procrustes"], st["b_to_a"]["ridge"]
            print(
                f"  [Stitch {pkey}] A->B: IsoProc={ab_p['stitched_mse']:.4f}(z={ab_p['perm_z']:+.1f},pass={ab_p['airtight_pass']}) "
                f"SW={sw['a_to_b']['sw_orth_mse']:.4f}(null={sw['a_to_b']['sw_rand_mean_mse']:.4f}) "
                f"Ridge={ab_r['stitched_mse']:.4f}(pass={ab_r['airtight_pass']}) | "
                f"B->A: IsoProc={ba_p['stitched_mse']:.4f}(z={ba_p['perm_z']:+.1f},pass={ba_p['airtight_pass']}) "
                f"SW={sw['b_to_a']['sw_orth_mse']:.4f}(null={sw['b_to_a']['sw_rand_mean_mse']:.4f}) "
                f"Ridge={ba_r['stitched_mse']:.4f}(pass={ba_r['airtight_pass']})",
                flush=True,
            )

            del mod_a, mod_b, bb_a, bb_b
            _cleanup_mem()
            if s3_sync_prefix:
                sync_dir_to_s3(out_dir, s3_sync_prefix)

    summary = {"schema_version": SCHEMA_VERSION, "pairs": stitch_out}
    atomic_write_json(out_dir / "phase2_summary.json", strip_non_json(summary))
    if s3_sync_prefix:
        sync_dir_to_s3(out_dir, s3_sync_prefix)
    return summary


# ---------------------------------------------------------------------------
# 5. Phase 3 — Native Non-Transformer Flight & Cross-Paradigm Zero-Shot Teleportation
# ---------------------------------------------------------------------------


def run_phase3_cross_paradigm_robotics(
    *,
    out_dir: Path,
    s3_sync_prefix: str | None,
    phase1_results: dict[str, Any],
    teleport_pairs: Sequence[tuple[str, str]],
    env_names: Sequence[str],
    device: torch.device,
    compute_dtype: torch.dtype,
    bus_steps: int,
    dagger_rounds: int,
    dagger_eps: int,
    dagger_updates: int,
    n_eval_eps: int,
    dry: bool,
    resume: bool,
) -> dict[str, Any]:
    pdir = out_dir / "phase3_cross_paradigm_robotics"
    pdir.mkdir(parents=True, exist_ok=True)

    envs = {
        "quad2d": CLQuad2DEnv(),
        "arm2link": CLArm2LinkEnv(),
    }
    active_envs = [e for e in env_names if e in envs]

    # Classical baselines (Oracle, FF-RLS, NominalPD)
    cb_path = pdir / "classical_baselines.json"
    if resume and is_valid_json(cb_path):
        classical = _load_json(cb_path)
    else:
        classical = {}
        for ename in active_envs:
            env = envs[ename]
            classical[ename] = {
                "oracle": evaluate_closed_loop_controller(OracleController(), env, n_episodes=n_eval_eps, seed=18400),
                "ff_rls": evaluate_closed_loop_controller(ForgettingFactorRLSController(), env, n_episodes=n_eval_eps, seed=18400),
                "nominal_pd": evaluate_closed_loop_controller(NominalPDController(), env, n_episodes=n_eval_eps, seed=18400),
            }
        atomic_write_json(cb_path, strip_non_json(classical))

    by_src: dict[str, list[str]] = {}
    for src, tgt in teleport_pairs:
        by_src.setdefault(src, []).append(tgt)

    dag_init = 20 if dry else max(250, dagger_updates * 2)
    all_pairs: dict[str, Any] = {}

    for src_tag, tgt_list in by_src.items():
        pending = [t for t in tgt_list if not (resume and is_valid_json(pdir / f"teleport_{src_tag}_to_{t}.json"))]
        for t in tgt_list:
            pp = pdir / f"teleport_{src_tag}_to_{t}.json"
            if t not in pending:
                all_pairs[f"{src_tag}_to_{t}"] = _load_json(pp)
        if not pending:
            continue

        print(f"[Exp17M Phase3] === Source Softmax Crystal: {src_tag} -> {pending} ===", flush=True)
        src_bb, _, _ = _load_paradigm_crystal(
            src_tag, phase1_results=phase1_results, device=device, compute_dtype=compute_dtype, dry=dry,
        )
        d_src = int(getattr(src_bb, "hidden_dim", getattr(src_bb, "d_model", getattr(src_bb, "hidden_size", 0))))
        w_bus_src, bus_meta_src = train_bus_adapter_on_test_tone(
            src_bb, d_model=d_src, steps=bus_steps, batch_size=8 if dry else 64,
            lr=3e-3, device=device, seed=18410, label=f"src:{src_tag}",
        )
        X_bus_src, H_src = _collect_synthetic_probe_states(
            src_bb, w_bus_src, n_tone=16 if dry else 128, n_iso=16 if dry else 128,
            batch_size=8 if dry else 32, device=device, seed=18415,
        )

        # Train source robotics policies ONLY on Source Softmax Attention crystal!
        src_ctrls: dict[str, dict[str, Any]] = {}
        src_evals: dict[str, Any] = {}
        for ename in active_envs:
            env = envs[ename]
            m = BusCoupledControllerModel(
                src_bb, w_bus_src, env.input_dim, env.output_dim, seed=18420 + abs(hash((src_tag, ename))) % 97,
            ).to(device)
            train_closed_loop_dagger(
                m, env, device=device, n_rounds=dagger_rounds,
                init_steps=dag_init, dagger_steps=dagger_updates,
                batch_size=4 if dry else 32, n_rollout_eps=dagger_eps,
                lr=2e-3, seed=18425, verbose=False,
            )
            src_evals[ename] = _eval_cl_env(env, m, device=device, n_eval_eps=n_eval_eps, seed=18430)
            src_ctrls[ename] = {
                "obs_to_bus": copy.deepcopy(m.obs_to_bus).cpu(),
                "input_enc": copy.deepcopy(m.input_enc).cpu(),
                "w_bus": copy.deepcopy(w_bus_src).cpu(),
                "decoder": copy.deepcopy(m.decoder).cpu(),
            }
            print(
                f"  [Source {src_tag} | {ename}] post_shock_rmse={src_evals[ename]['post_shock_rmse']:.4f} "
                f"crash={src_evals[ename]['crash_rate']*100:.0f}%",
                flush=True,
            )

        del src_bb
        _cleanup_mem()

        for tgt_tag in pending:
            pkey = f"{src_tag}_to_{tgt_tag}"
            print(f"[Exp17M Phase3] --- Zero-Shot Teleport {pkey} (0 Target Robotics Data!) ---", flush=True)
            t0 = time.time()
            tgt_bb, _, _ = _load_paradigm_crystal(
                tgt_tag, phase1_results=phase1_results, device=device, compute_dtype=compute_dtype, dry=dry,
            )
            d_tgt = int(getattr(tgt_bb, "hidden_dim", getattr(tgt_bb, "d_model", getattr(tgt_bb, "hidden_size", 0))))
            w_bus_tgt, bus_meta_tgt = train_bus_adapter_on_test_tone(
                tgt_bb, d_model=d_tgt, steps=bus_steps, batch_size=8 if dry else 64,
                lr=3e-3, device=device, seed=18440, label=f"tgt:{tgt_tag}",
            )
            X_bus_tgt, H_tgt = _collect_synthetic_probe_states(
                tgt_bb, w_bus_tgt, n_tone=16 if dry else 128, n_iso=16 if dry else 128,
                batch_size=8 if dry else 32, device=device, seed=18415,
            )

            gauges = fit_zero_text_bus_gauges(
                X_bus_src, H_src, X_bus_tgt, H_tgt,
                n_rand_draws=2 if dry else 5, seed=18450,
            )
            rank_cap = 16 if dry else 128
            out_sw_orth = fit_spectral_whitened_orth_gauge(
                H_tgt, H_src, rank_cap=rank_cap, n_rand_draws=2 if dry else 5, seed=18455,
            )
            in_sw_orth = fit_spectral_whitened_orth_gauge(
                X_bus_src, X_bus_tgt, rank_cap=min(32, d_src, d_tgt), n_rand_draws=1, seed=18456,
            )

            env_res: dict[str, Any] = {}
            for ename in active_envs:
                env = envs[ename]
                sc = src_ctrls[ename]

                class _SrcShell:
                    obs_to_bus = sc["obs_to_bus"]
                    input_enc = sc["input_enc"]
                    w_bus = sc["w_bus"]
                    decoder = sc["decoder"]

                m_iso = build_teleported_controller(
                    _SrcShell, tgt_bb, w_bus_tgt,  # type: ignore[arg-type]
                    gauges["out_proc_ols"]["S"], gauges["out_proc_ols"]["b"], input_mode="bus", device=device,
                )
                ev_iso = _eval_cl_env(env, m_iso, device=device, n_eval_eps=n_eval_eps, seed=18430)

                m_sw = build_teleported_controller(
                    _SrcShell, tgt_bb, w_bus_tgt,  # type: ignore[arg-type]
                    out_sw_orth["S"], out_sw_orth["b"], input_mode="bus", device=device,
                )
                ev_sw = _eval_cl_env(env, m_sw, device=device, n_eval_eps=n_eval_eps, seed=18430)

                m_sw_both = build_teleported_controller(
                    _SrcShell, tgt_bb, w_bus_tgt,  # type: ignore[arg-type]
                    out_sw_orth["S"], out_sw_orth["b"],
                    input_mode="orth_in", in_gauge_S=in_sw_orth["S"], in_gauge_b=in_sw_orth["b"], device=device,
                )
                ev_sw_both = _eval_cl_env(env, m_sw_both, device=device, n_eval_eps=n_eval_eps, seed=18430)

                m_ridge = build_teleported_controller(
                    _SrcShell, tgt_bb, w_bus_tgt,  # type: ignore[arg-type]
                    gauges["out_ridge"]["S"], gauges["out_ridge"]["b"], input_mode="bus", device=device,
                )
                ev_ridge = _eval_cl_env(env, m_ridge, device=device, n_eval_eps=n_eval_eps, seed=18430)

                sw_rand_evals = []
                for rd in out_sw_orth["rand_draws"]:
                    m_sr = build_teleported_controller(
                        _SrcShell, tgt_bb, w_bus_tgt,  # type: ignore[arg-type]
                        rd["S"], rd["b"], input_mode="bus", device=device,
                    )
                    sw_rand_evals.append(_eval_cl_env(env, m_sr, device=device, n_eval_eps=n_eval_eps, seed=18430))
                sw_rand_mean = {
                    k: float(statistics.mean(e[k] for e in sw_rand_evals))
                    for k in ("post_shock_rmse", "crash_rate", "torque_mse_post")
                }

                amb_rand_evals = []
                for rd in gauges["out_rand"]:
                    m_ar = build_teleported_controller(
                        _SrcShell, tgt_bb, w_bus_tgt,  # type: ignore[arg-type]
                        rd["S"], rd["b"], input_mode="bus", device=device,
                    )
                    amb_rand_evals.append(_eval_cl_env(env, m_ar, device=device, n_eval_eps=n_eval_eps, seed=18430))
                amb_rand_mean = {
                    k: float(statistics.mean(e[k] for e in amb_rand_evals))
                    for k in ("post_shock_rmse", "crash_rate", "torque_mse_post")
                }

                # Native Target DAgger Ceiling (proves native non-Transformer flight skill!)
                nat_m = BusCoupledControllerModel(
                    tgt_bb, w_bus_tgt, env.input_dim, env.output_dim,
                    seed=18460 + abs(hash((tgt_tag, ename))) % 97,
                ).to(device)
                train_closed_loop_dagger(
                    nat_m, env, device=device, n_rounds=dagger_rounds,
                    init_steps=dag_init, dagger_steps=dagger_updates,
                    batch_size=4 if dry else 32, n_rollout_eps=dagger_eps,
                    lr=2e-3, seed=18465, verbose=False,
                )
                ev_native = _eval_cl_env(env, nat_m, device=device, n_eval_eps=n_eval_eps, seed=18430)

                if ename == "quad2d":
                    demo_path = pdir / f"demo_quad2d_{pkey}.json"
                    demo_ctrls = {
                        "zero_shot_sw_orth": FrozenControllerWrapper(m_sw, env, device=device, context_len=DEFAULT_CONTEXT_LEN),
                        "zero_shot_iso_proc": FrozenControllerWrapper(m_iso, env, device=device, context_len=DEFAULT_CONTEXT_LEN),
                        "zero_shot_ridge": FrozenControllerWrapper(m_ridge, env, device=device, context_len=DEFAULT_CONTEXT_LEN),
                        "native_target": FrozenControllerWrapper(nat_m, env, device=device, context_len=DEFAULT_CONTEXT_LEN),
                        "nominal_pd": NominalPDController(),
                        "oracle": OracleController(),
                    }
                    export_demo_trajectories(demo_ctrls, env, seed=18499, n_episodes=2, output_path=demo_path)

                env_res[ename] = {
                    "source_eval": src_evals[ename],
                    "native_target": ev_native,
                    "zeroshot_iso_proc": ev_iso,
                    "zeroshot_sw_orth": ev_sw,
                    "zeroshot_sw_both": ev_sw_both,
                    "zeroshot_ridge": ev_ridge,
                    "zeroshot_sw_rand_mean": sw_rand_mean,
                    "zeroshot_amb_rand_mean": amb_rand_mean,
                }
                print(
                    f"  [Teleport {pkey} | {ename}] Native={ev_native['post_shock_rmse']:.4f}({ev_native['crash_rate']*100:.0f}%) | "
                    f"IsoProc={ev_iso['post_shock_rmse']:.4f}({ev_iso['crash_rate']*100:.0f}%) | "
                    f"SW_O(r)xD+={ev_sw['post_shock_rmse']:.4f}({ev_sw['crash_rate']*100:.0f}%) | "
                    f"Ridge={ev_ridge['post_shock_rmse']:.4f}({ev_ridge['crash_rate']*100:.0f}%) | "
                    f"SW_Null={sw_rand_mean['post_shock_rmse']:.4f}",
                    flush=True,
                )

            del tgt_bb, w_bus_tgt
            _cleanup_mem()

            # RowShuffle(Target) causal kill-switch
            rs_bb, _, _ = _load_paradigm_crystal(
                tgt_tag, phase1_results=phase1_results, device=device, compute_dtype=compute_dtype,
                mode_override="row_shuffle", dry=dry,
            )
            w_bus_rs, _ = train_bus_adapter_on_test_tone(
                rs_bb, d_model=d_tgt, steps=bus_steps, batch_size=8 if dry else 64,
                lr=3e-3, device=device, seed=18470, label=f"rs:{tgt_tag}",
            )
            X_bus_rs, H_rs = _collect_synthetic_probe_states(
                rs_bb, w_bus_rs, n_tone=16 if dry else 128, n_iso=16 if dry else 128,
                batch_size=8 if dry else 32, device=device, seed=18415,
            )
            rs_sw = fit_spectral_whitened_orth_gauge(H_rs, H_src, rank_cap=rank_cap, n_rand_draws=1, seed=18475)
            rs_gauges = fit_zero_text_bus_gauges(X_bus_src, H_src, X_bus_rs, H_rs, n_rand_draws=1, seed=18476)
            for ename in active_envs:
                env = envs[ename]
                sc = src_ctrls[ename]

                class _SrcShellRS:
                    obs_to_bus = sc["obs_to_bus"]
                    input_enc = sc["input_enc"]
                    w_bus = sc["w_bus"]
                    decoder = sc["decoder"]

                m_rs_sw = build_teleported_controller(
                    _SrcShellRS, rs_bb, w_bus_rs,  # type: ignore[arg-type]
                    rs_sw["S"], rs_sw["b"], input_mode="bus", device=device,
                )
                m_rs_ridge = build_teleported_controller(
                    _SrcShellRS, rs_bb, w_bus_rs,  # type: ignore[arg-type]
                    rs_gauges["out_ridge"]["S"], rs_gauges["out_ridge"]["b"], input_mode="bus", device=device,
                )
                env_res[ename]["row_shuffle_sw_orth"] = _eval_cl_env(env, m_rs_sw, device=device, n_eval_eps=n_eval_eps, seed=18430)
                env_res[ename]["row_shuffle_ridge"] = _eval_cl_env(env, m_rs_ridge, device=device, n_eval_eps=n_eval_eps, seed=18430)

            del rs_bb, w_bus_rs
            _cleanup_mem()

            rec = {
                "schema_version": SCHEMA_VERSION,
                "pair": pkey,
                "source": src_tag,
                "target": tgt_tag,
                "d_src": d_src,
                "d_tgt": d_tgt,
                "bus_meta_src": bus_meta_src,
                "bus_meta_tgt": bus_meta_tgt,
                "gauge_diagnostics": {
                    "in_proc_fit_r2": float(gauges["in_proc"]["fit_r2"]),
                    "out_proc_ols_fit_r2": float(gauges["out_proc_ols"]["fit_r2"]),
                    "out_proc_iso_fit_r2": float(gauges["out_proc_iso"]["fit_r2"]),
                    "out_ridge_fit_r2": float(gauges["out_ridge"]["fit_r2"]),
                    "out_sw_orth_fit_r2": float(out_sw_orth["fit_r2"]),
                    "out_sw_orth_rank_r": int(out_sw_orth["rank_r"]),
                    "out_sw_orth_orth_err": float(out_sw_orth["orth_err"]),
                    "out_sw_orth_kappa_tgt": float(out_sw_orth["kappa_x"]),
                    "out_sw_orth_kappa_src": float(out_sw_orth["kappa_y"]),
                    "out_sw_orth_aniso_ratio": float(out_sw_orth["spectral_anisotropy_ratio"]),
                    "out_sw_rand_mean_r2": float(statistics.mean(rd["fit_r2"] for rd in out_sw_orth["rand_draws"])),
                    "in_sw_orth_fit_r2": float(in_sw_orth["fit_r2"]),
                    "row_shuffle_sw_fit_r2": float(rs_sw["fit_r2"]),
                },
                "envs": env_res,
                "elapsed_sec": float(time.time() - t0),
            }
            atomic_write_json(pdir / f"teleport_{pkey}.json", strip_non_json(rec))
            all_pairs[pkey] = rec
            if s3_sync_prefix:
                sync_dir_to_s3(out_dir, s3_sync_prefix)

    summary = {
        "schema_version": SCHEMA_VERSION,
        "classical_baselines": classical,
        "pairs": all_pairs,
    }
    atomic_write_json(out_dir / "phase3_summary.json", strip_non_json(summary))
    if s3_sync_prefix:
        sync_dir_to_s3(out_dir, s3_sync_prefix)
    return summary


# ---------------------------------------------------------------------------
# 6. CLI
# ---------------------------------------------------------------------------


def _parse_pairs(raw: str) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        a, b = item.split(":", 1)
        out.append((a.strip(), b.strip()))
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Phase X — Exp 17M: Non-Transformer SSM & RWKV Universality")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--s3-sync-prefix", type=str, default=None)
    p.add_argument("--phases", type=str, default="1,2,3")
    p.add_argument(
        "--models", type=str,
        default="mamba1_370m,mamba1_1.4b,mamba1_2.8b,mamba2_780m,mamba2_2.7b,mamba_codestral_7b,falcon_mamba_7b,rwkv4_430m,rwkv4_1.5b,rwkv4_3b",
    )
    p.add_argument(
        "--stitch-pairs", type=str,
        default="mamba2_2.7b:feynman_v2,mamba2_2.7b:qwen25_7b,mamba_codestral_7b:feynman_v2,mamba_codestral_7b:qwen25_7b,mamba1_2.8b:feynman_v2,falcon_mamba_7b:qwen25_7b,rwkv4_3b_0mlp:feynman_v2,rwkv4_3b_0mlp:qwen25_7b",
    )
    p.add_argument("--stitch-tasks", type=str, default="c2,c1a")
    p.add_argument(
        "--teleport-pairs", type=str,
        default="feynman_v2:mamba2_2.7b,feynman_v2:mamba1_2.8b,feynman_v2:rwkv4_3b_0mlp,qwen25_7b:mamba_codestral_7b,qwen25_7b:falcon_mamba_7b",
    )
    p.add_argument("--envs", type=str, default="quad2d,arm2link")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype", type=str, default="bfloat16", choices=("bfloat16", "float16", "float32"))
    p.add_argument("--train-steps", type=int, default=1000)
    p.add_argument("--p2-train-steps", type=int, default=400)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--n-perm", type=int, default=50)
    p.add_argument("--bus-steps", type=int, default=1200)
    p.add_argument("--dagger-rounds", type=int, default=4)
    p.add_argument("--dagger-eps", type=int, default=48)
    p.add_argument("--dagger-updates", type=int, default=120)
    p.add_argument("--n-eval-eps", type=int, default=64)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    compute_dtype = torch.float32 if args.dry else dtype_map[args.dtype]

    phases = {s.strip() for s in args.phases.split(",") if s.strip()}
    models = [s.strip() for s in args.models.split(",") if s.strip() and s.strip().lower() != "none"]
    stitch_pairs = _parse_pairs(args.stitch_pairs)
    stitch_tasks = [s.strip() for s in args.stitch_tasks.split(",") if s.strip()]
    teleport_pairs = _parse_pairs(args.teleport_pairs)
    envs = [s.strip() for s in args.envs.split(",") if s.strip()]

    if args.dry:
        models = ["mamba1_370m", "mamba2_780m", "falcon_mamba_7b", "rwkv4_430m"]
        stitch_pairs = [("mamba2_780m", "feynman_v2"), ("rwkv4_430m_0mlp", "qwen25_7b")]
        teleport_pairs = [("feynman_v2", "mamba2_780m")]
        args.train_steps = 8
        args.p2_train_steps = 6
        args.batch_size = 4
        args.n_perm = 4
        args.bus_steps = 12
        args.dagger_rounds = 1
        args.dagger_eps = 2
        args.dagger_updates = 6
        args.n_eval_eps = 2

    p1_sum: dict[str, Any] = {}
    p1_path = out_dir / "phase1_summary.json"
    if "1" in phases:
        p1_sum = run_phase1_non_transformer_physics(
            out_dir=out_dir, s3_sync_prefix=args.s3_sync_prefix,
            models=models, device=device, compute_dtype=compute_dtype,
            train_steps=args.train_steps, p2_train_steps=args.p2_train_steps,
            batch_size=args.batch_size, dry=args.dry, resume=args.resume,
        )
    elif p1_path.is_file():
        p1_sum = _load_json(p1_path)

    p1_models = p1_sum.get("models", {})
    p2_sum: dict[str, Any] = {}
    if "2" in phases:
        p2_sum = run_phase2_cross_paradigm_stitch(
            out_dir=out_dir, s3_sync_prefix=args.s3_sync_prefix,
            phase1_results=p1_models, stitch_pairs=stitch_pairs, stitch_tasks=stitch_tasks,
            device=device, compute_dtype=compute_dtype,
            train_steps=args.train_steps, batch_size=args.batch_size,
            n_perm=args.n_perm, dry=args.dry, resume=args.resume,
        )

    p3_sum: dict[str, Any] = {}
    if "3" in phases:
        p3_sum = run_phase3_cross_paradigm_robotics(
            out_dir=out_dir, s3_sync_prefix=args.s3_sync_prefix,
            phase1_results=p1_models, teleport_pairs=teleport_pairs, env_names=envs,
            device=device, compute_dtype=compute_dtype,
            bus_steps=args.bus_steps, dagger_rounds=args.dagger_rounds,
            dagger_eps=args.dagger_eps, dagger_updates=args.dagger_updates,
            n_eval_eps=args.n_eval_eps, dry=args.dry, resume=args.resume,
        )

    atomic_write_json(
        out_dir / "summary.json",
        strip_non_json({
            "schema_version": SCHEMA_VERSION,
            "experiment": "exp17m_ssm_non_transformer_universality",
            "phases_run": sorted(phases),
            "phase1_models": sorted(p1_models.keys()),
            "phase2_pairs": sorted(p2_sum.get("pairs", {}).keys()),
            "phase3_pairs": sorted(p3_sum.get("pairs", {}).keys()),
        }),
    )
    if args.s3_sync_prefix:
        sync_dir_to_s3(out_dir, args.s3_sync_prefix)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
