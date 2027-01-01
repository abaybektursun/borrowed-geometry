"""Phase XIV — Exp 17R: The Zero-Shot Forgetting-Factor Gauge Dial —
Continuous Pareto Navigation & Exact Analytical FF-RLS Control of Frozen 0%-MLP
Transformers, Proteins, 0-SGD Feynman v2, and Native ALiBi Inverse Surgery.

Tests the exact continuous gauge law predicted by Phases XI–XIII (Exp 17O/17P/17Q):
For ANY frozen 0%-MLP Softmax Attention crystal (0-SGD Feynman v2, 32-AA Protein
ProGen2-medium, Qwen2.5-7B, Llama-3.1-8B), adding a strictly-causal 1-parameter
analytical log-forgetting bias B_{h,i,j} to the attention logits BEFORE Softmax —
modifying ZERO pretrained weights — continuously transforms the frozen backbone
from Class I Static RLS into Class-breaking Exponentially-Weighted FF-RLS(lambda):

  Mode 1 (Uniform Scalar Forgetting):   B_{h,i,j} = ln(lambda) * (i - j)   (j <= i)
  Mode 2 (Multi-Scale Geometric ALiBi): B_{h,i,j} = -s * m_h * (i - j)     (j <= i)
  Mode 3 (Inverse Native-ALiBi Surgery): BLOOM-3B (0%-MLP) native ALiBi * scale
                                         with scale in {0.0 [DELETE], 0.5, 1.0, 2.0}.

Evaluated under BOTH:
  (A) Pure Zero-Retrain Inference-Time Dial (even the tiny linear adapters trained
      at baseline lambda=1.0 remain 100% FROZEN — 0 trainable parameters anywhere!), AND
  (B) Adapter-Refit Pareto Optimum (fresh linear adapters fitted at key dial points),
across the 100% bit-identical Exp 17O coordinate-free Jacobian + kappa=1..100 +
C1a/C2 t=32 regime shock + d=16 + 64-episode closed-loop robotics (quad2d & arm2link).
"""
from __future__ import annotations

import argparse
import copy
import gc
import inspect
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
import torch.nn.functional as F
from torch import Tensor

from studies.borrowed_geometry.experiments.exp17a_physics_closure import (
    _fit_and_eval_adapter,
    _resolve_device,
    _resolve_dtype,
)
from studies.borrowed_geometry.experiments.exp17l_thirdparty_protein_and_gauge import (
    PROGEN2_SPECS,
    FrozenProGenAttnSlice,
    _eval_cl_env,
    _progen_apply_rotary,
    _progen_fixed_pos_emb,
)
from studies.borrowed_geometry.lib.exp9_robotics import (
    CLArm2LinkEnv,
    CLQuad2DEnv,
    train_closed_loop_dagger,
)
from studies.borrowed_geometry.experiments.exp17o_operator_identification import (
    ANALYTICAL_ALGOS,
    _predict_transfer_model,
    analyze_jacobian_physics,
    compute_shock_metrics,
    eval_analytical_c1a,
    eval_analytical_lds,
    extract_neural_c1a_preds_and_jacobian,
    sample_anisotropic_c1a,
    sample_shock_c1a,
    sample_shock_c2_lds,
    tune_analytical_hparams,
)
from studies.borrowed_geometry.lib.backbones import (
    FrozenHFSlice,
    _build_rope_from_positions,
    evict_hf_model_cache,
)
from studies.borrowed_geometry.lib.exp15a_feynman_procrustes import (
    FeynmanV2Operator,
    build_feynman_v2_operator,
)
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
)
from studies.borrowed_geometry.lib.transfer import LinearTransferModel


ALL_GAUGE_UNIVERSES: tuple[str, ...] = (
    "feynman_v2",
    "progen2_medium",
    "qwen25_7b",
    "llama31_8b",
    "bloom_3b",
)


def _cleanup_mem() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# 1. Exact Mathematical Forgetting-Factor & Multi-Scale ALiBi Bias Builder
# ---------------------------------------------------------------------------


def compute_alibi_slopes(n_heads: int) -> Tensor:
    """Exact Press et al. (2022) / HuggingFace ALiBi geometric head slopes ``[H]``."""
    h = int(n_heads)
    closest_pow2 = 2 ** math.floor(math.log2(h))
    base = 2.0 ** (-8.0 / float(closest_pow2))
    powers = torch.arange(1, 1 + closest_pow2, dtype=torch.float32)
    slopes = torch.pow(base, powers)
    if closest_pow2 != h:
        extra_base = 2.0 ** (-8.0 / float(2 * closest_pow2))
        extra_powers = torch.arange(1, 1 + 2 * (h - closest_pow2), 2, dtype=torch.float32)
        slopes = torch.cat([slopes, torch.pow(extra_base, extra_powers)], dim=0)
    return slopes


def build_causal_forgetting_bias(
    seq_len: int,
    n_heads: int,
    *,
    mode: str,
    param: float,
    dtype: torch.dtype,
    device: torch.device,
) -> Tensor:
    """Build exact contiguous strictly-causal 4D additive attention bias ``[1, H, T, T]``.

    - ``mode="none"``: 0 on ``j <= i``, ``finfo(dtype).min`` on ``j > i``.
    - ``mode="uniform_lambda"``: ``ln(param) * (i - j)`` on ``j <= i``.
    - ``mode="alibi_multiscale"``: ``-param * m_h * (i - j)`` on ``j <= i``.
    """
    T = int(seq_len)
    H = int(n_heads)
    idx = torch.arange(T, device=device, dtype=torch.float32)
    # dist[i, j] = i - j (>= 0 on causal lower triangle)
    dist = (idx.unsqueeze(1) - idx.unsqueeze(0)).clamp_min(0.0)  # [T, T]
    upper = idx.unsqueeze(0) > idx.unsqueeze(1)  # [T, T], True for j > i

    if mode == "none" or (mode == "uniform_lambda" and abs(float(param) - 1.0) < 1e-12):
        bias = torch.zeros((1, H, T, T), dtype=torch.float32, device=device)
    elif mode == "uniform_lambda":
        lam = float(param)
        if not (0.0 < lam <= 1.0):
            raise ValueError(f"uniform_lambda requires param in (0, 1], got {lam}")
        bias = (math.log(lam) * dist).view(1, 1, T, T).expand(1, H, T, T).clone()
    elif mode == "alibi_multiscale":
        scale = float(param)
        slopes = compute_alibi_slopes(H).to(device=device, dtype=torch.float32)  # [H]
        bias = (-scale * slopes.view(1, H, 1, 1) * dist.view(1, 1, T, T))
    else:
        raise ValueError(f"Unknown forgetting bias mode {mode!r}")

    neg_inf = float(torch.finfo(dtype).min) if dtype.is_floating_point else -1e9
    bias = bias.to(dtype=dtype)
    bias.masked_fill_(upper.view(1, 1, T, T), neg_inf)
    return bias.contiguous()


# ---------------------------------------------------------------------------
# 2. Unified Zero-Weight-Edit ForgettingGaugeBackbone (All 5 Universes!)
# ---------------------------------------------------------------------------


class ForgettingGaugeBackbone(nn.Module):
    """Wraps any frozen 0%-MLP Softmax Attention crystal and exposes a single
    inference-time forgetting dial ``set_gauge(mode, param)`` modifying ZERO weights.

    Supported universes:
      - ``feynman_v2``     (0-SGD 2 MB analytic crystal)
      - ``progen2_medium`` (32-AA protein transformer, 0%-MLP)
      - ``qwen25_7b``      (Qwen2.5-7B 0%-MLP slice, forced eager attention)
      - ``llama31_8b``     (Llama-3.1-8B 0%-MLP slice, forced eager attention)
      - ``bloom_3b``       (Native pretrained ALiBi BLOOM-3B 0%-MLP slice, MLP bypassed)
    """

    def __init__(
        self,
        universe: str,
        *,
        compute_dtype: torch.dtype,
        feynman_op: FeynmanV2Operator | None = None,
        progen_slice: FrozenProGenAttnSlice | None = None,
        hf_slice: FrozenHFSlice | None = None,
        bloom_layers: nn.ModuleList | None = None,
        bloom_num_heads: int | None = None,
        bloom_hidden_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.universe = str(universe)
        self.compute_dtype = compute_dtype
        self.gauge_mode: str = "none" if universe != "bloom_3b" else "alibi_scale"
        self.gauge_param: float = 1.0

        self.feynman_op = feynman_op
        self.progen_slice = progen_slice
        self.hf_slice = hf_slice
        self.bloom_layers = bloom_layers

        if universe == "feynman_v2":
            assert feynman_op is not None
            self.hidden_dim = int(feynman_op.hidden_dim)
            self.n_heads = int(feynman_op.n_heads)
        elif universe == "progen2_medium":
            assert progen_slice is not None
            self.hidden_dim = int(progen_slice.hidden_dim)
            self.n_heads = int(progen_slice.n_head)
        elif universe in ("qwen25_7b", "llama31_8b"):
            assert hf_slice is not None
            self.hidden_dim = int(hf_slice.hidden_dim)
            # Force eager attention on every layer so 4D additive [1, H, T, T] bias is exact!
            self.hf_slice.attn_impl = "eager"
            n_h = None
            for lyr in self.hf_slice.layers:
                attn = getattr(lyr, "self_attn", None)
                if attn is not None:
                    cfg = getattr(attn, "config", None)
                    if cfg is not None:
                        cfg._attn_implementation = "eager"
                        if n_h is None:
                            n_h = getattr(cfg, "num_attention_heads", None)
                    if n_h is None:
                        n_h = getattr(attn, "num_heads", None)
            if n_h is None:
                raise RuntimeError(f"Could not resolve num_attention_heads for {universe}")
            self.n_heads = int(n_h)
        elif universe == "bloom_3b":
            assert bloom_layers is not None and bloom_num_heads is not None and bloom_hidden_dim is not None
            self.hidden_dim = int(bloom_hidden_dim)
            self.n_heads = int(bloom_num_heads)
        else:
            raise ValueError(f"Unsupported universe {universe!r}")

        self.hidden_size = self.hidden_dim
        for p in self.parameters():
            p.requires_grad_(False)
        super().train(False)

    def train(self, mode: bool = True) -> "ForgettingGaugeBackbone":
        return super().train(False)

    def set_gauge(self, mode: str, param: float) -> None:
        self.gauge_mode = str(mode)
        self.gauge_param = float(param)

    def _forward_feynman(self, x: Tensor, position_ids: Tensor | None) -> Tensor:
        assert self.feynman_op is not None
        op = self.feynman_op
        B, T, _ = x.shape
        h = x.to(dtype=op.compute_dtype)
        device = h.device
        pos_ids = (
            torch.arange(T, device=device).unsqueeze(0).expand(B, -1)
            if position_ids is None
            else position_ids.to(device=device)
        )
        use_bias = not (
            self.gauge_mode == "none"
            or (self.gauge_mode == "uniform_lambda" and abs(self.gauge_param - 1.0) < 1e-12)
        )
        bias = (
            build_causal_forgetting_bias(
                T, op.n_heads, mode=self.gauge_mode, param=self.gauge_param, dtype=h.dtype, device=device
            )
            if use_bias
            else None
        )
        rope_cache: dict[float, tuple[Tensor, Tensor]] = {}
        for layer, theta in zip(op.layers, op.layer_rope_thetas):
            if theta not in rope_cache:
                rope_cache[theta] = _build_rope_from_positions(pos_ids, op.head_dim, theta)
            cos, sin = rope_cache[theta]
            if bias is None:
                h = layer(h, cos, sin, attn_mask=None, is_causal=True)
            else:
                h = layer(h, cos, sin, attn_mask=bias, is_causal=False)
        return h.float()

    def _forward_progen(self, x: Tensor) -> Tensor:
        assert self.progen_slice is not None
        ps = self.progen_slice
        B, T, E = x.shape
        h = x.to(dtype=ps.compute_dtype)
        device = h.device
        sin, cos = _progen_fixed_pos_emb(T, ps.rotary_dim, device)
        causal_mask = torch.triu(torch.ones((T, T), dtype=torch.bool, device=device), diagonal=1)

        # Build additive lower-triangular bias in fp32 (added BEFORE causal -inf mask & softmax!)
        add_bias: Tensor | None = None
        if not (
            self.gauge_mode == "none"
            or (self.gauge_mode == "uniform_lambda" and abs(self.gauge_param - 1.0) < 1e-12)
        ):
            idx = torch.arange(T, device=device, dtype=torch.float32)
            dist = (idx.unsqueeze(1) - idx.unsqueeze(0)).clamp_min(0.0)
            if self.gauge_mode == "uniform_lambda":
                add_bias = (math.log(self.gauge_param) * dist).view(1, 1, T, T)
            elif self.gauge_mode == "alibi_multiscale":
                slopes = compute_alibi_slopes(ps.n_head).to(device=device, dtype=torch.float32)
                add_bias = -self.gauge_param * slopes.view(1, ps.n_head, 1, 1) * dist.view(1, 1, T, T)
            else:
                raise ValueError(f"Unsupported ProGen gauge mode {self.gauge_mode!r}")

        for blk in ps.layers:
            h_ln = blk.ln_1(h)
            q = blk.q_proj(h_ln).view(B, T, blk.n_head, blk.head_dim)
            k = blk.k_proj(h_ln).view(B, T, blk.n_head, blk.head_dim)
            v = blk.v_proj(h_ln).view(B, T, blk.n_head, blk.head_dim).permute(0, 2, 1, 3)

            if blk.rotary_dim > 0:
                q_rot = _progen_apply_rotary(q[:, :, :, : blk.rotary_dim], sin, cos)
                k_rot = _progen_apply_rotary(k[:, :, :, : blk.rotary_dim], sin, cos)
                if blk.rotary_dim < blk.head_dim:
                    q = torch.cat([q_rot, q[:, :, :, blk.rotary_dim :]], dim=-1)
                    k = torch.cat([k_rot, k[:, :, :, blk.rotary_dim :]], dim=-1)
                else:
                    q, k = q_rot, k_rot

            qf = q.permute(0, 2, 1, 3).float()
            kf = k.permute(0, 2, 1, 3).float()
            scale = float(ps.beta) / math.sqrt(float(blk.head_dim))
            logits = torch.matmul(qf, kf.transpose(-1, -2)) * scale
            if add_bias is not None:
                logits = logits + add_bias
            logits = logits.masked_fill(causal_mask.view(1, 1, T, T), float("-inf"))
            attn_w = F.softmax(logits, dim=-1)
            attn_out = torch.matmul(attn_w.to(dtype=v.dtype), v)
            attn_out = attn_out.permute(0, 2, 1, 3).contiguous().view(B, T, E)
            h = h + blk.out_proj(attn_out)
        return h.float()

    def _forward_hf_eager(self, x: Tensor, position_ids: Tensor | None) -> Tensor:
        assert self.hf_slice is not None
        sl = self.hf_slice
        B, T, _ = x.shape
        h = x.to(dtype=sl.compute_dtype)
        device = h.device
        pos_ids = (
            torch.arange(T, device=device).unsqueeze(0).expand(B, -1)
            if position_ids is None
            else position_ids.to(device=device)
        )
        cache_position = torch.arange(T, device=device)

        # Build contiguous 4D additive causal + forgetting bias [1, H, T, T]
        bias = build_causal_forgetting_bias(
            T, self.n_heads, mode=self.gauge_mode, param=self.gauge_param, dtype=h.dtype, device=device
        )

        pos_cache: dict[str | None, tuple[Tensor, Tensor]] = {}
        if sl.rotary_emb is not None:
            for lt in set(sl.layer_types):
                if sl._rotary_has_layer_type and lt is not None:
                    pos_cache[lt] = sl.rotary_emb(h, pos_ids, layer_type=lt)
                else:
                    pos_cache[lt] = sl.rotary_emb(h, pos_ids)

        for layer, lt, pset in zip(sl.layers, sl.layer_types, sl._layer_param_sets):
            kwargs: dict[str, Any] = {}
            if "attention_mask" in pset:
                kwargs["attention_mask"] = bias
            if "position_ids" in pset:
                kwargs["position_ids"] = pos_ids
            if "past_key_values" in pset:
                kwargs["past_key_values"] = None
            elif "past_key_value" in pset:
                kwargs["past_key_value"] = None
            if "use_cache" in pset:
                kwargs["use_cache"] = False
            if "cache_position" in pset:
                kwargs["cache_position"] = cache_position
            if "position_embeddings" in pset and sl.rotary_emb is not None:
                kwargs["position_embeddings"] = pos_cache[lt]
            out = layer(h, **kwargs)
            h = out[0] if isinstance(out, tuple) else out
        return h.float()

    def _forward_bloom_0mlp(self, x: Tensor) -> Tensor:
        assert self.bloom_layers is not None
        from transformers.models.bloom.modeling_bloom import build_alibi_tensor

        B, T, _ = x.shape
        h = x.to(dtype=self.compute_dtype)
        device = h.device
        # Native HF BLOOM ALiBi tensor [B * H, 1, T] scaled by gauge_param (0.0 = DELETE ALiBi!)
        # OR exact lag-clipped ALiBi [B * H, T, T]: B_{h,i,j} = -m_h * min(i - j, K_clip),
        # which preserves exact local lag-1/lag-2 positional binding while zeroing long-range
        # forgetting slope (solving the NoPE symmetry-collapse confound of scale=0.0!).
        ones_2d = torch.ones((B, T), dtype=torch.long, device=device)
        if self.gauge_mode == "alibi_clip":
            slopes = compute_alibi_slopes(self.n_heads).to(device=device, dtype=torch.float32)  # [H]
            idx = torch.arange(T, device=device, dtype=torch.float32)
            dist = (idx.unsqueeze(1) - idx.unsqueeze(0)).clamp(min=0.0, max=float(self.gauge_param))
            alibi = (
                (-slopes.view(1, self.n_heads, 1, 1) * dist.view(1, 1, T, T))
                .expand(B, self.n_heads, T, T)
                .reshape(B * self.n_heads, T, T)
                .to(dtype=h.dtype)
                .contiguous()
            )
        else:
            alibi = build_alibi_tensor(ones_2d, self.n_heads, h.dtype)
            if self.gauge_mode == "alibi_scale":
                alibi = alibi * float(self.gauge_param)
            elif self.gauge_mode == "none":
                alibi = torch.zeros_like(alibi)
            else:
                raise ValueError(f"Unsupported BLOOM gauge mode {self.gauge_mode!r}")

        causal_mask = torch.triu(
            torch.full((1, 1, T, T), float(torch.finfo(h.dtype).min), dtype=h.dtype, device=device),
            diagonal=1,
        ).contiguous()

        for blk in self.bloom_layers:
            # Exact 0%-MLP BLOOM block: preserve residual stream cleanly, skip blk.mlp!
            ln_out = blk.input_layernorm(h)
            residual = ln_out if blk.apply_residual_connection_post_layernorm else h
            h, _ = blk.self_attention(
                ln_out,
                residual,
                layer_past=None,
                attention_mask=causal_mask,
                alibi=alibi,
                use_cache=False,
                output_attentions=False,
            )
        return h.float()

    def forward(self, x: Tensor, position_ids: Tensor | None = None) -> Tensor:
        if self.universe == "feynman_v2":
            return self._forward_feynman(x, position_ids)
        if self.universe == "progen2_medium":
            return self._forward_progen(x)
        if self.universe in ("qwen25_7b", "llama31_8b"):
            return self._forward_hf_eager(x, position_ids)
        if self.universe == "bloom_3b":
            return self._forward_bloom_0mlp(x)
        raise ValueError(f"Unknown universe {self.universe!r}")


# ---------------------------------------------------------------------------
# 3. Universe Loader & Gauge Sweep Schedules
# ---------------------------------------------------------------------------


def load_gauge_universe(
    universe: str,
    *,
    device: torch.device,
    compute_dtype: torch.dtype,
    dry: bool = False,
) -> tuple[ForgettingGaugeBackbone, dict[str, Any]]:
    if universe == "feynman_v2":
        d = 32 if dry else 512
        op = build_feynman_v2_operator(
            d_model=d, n_layers=4, n_heads=8, head_dim=d // 8,
            compute_dtype=torch.float32 if dry else compute_dtype, seed=42,
        ).to(device).eval()
        bb = ForgettingGaugeBackbone("feynman_v2", compute_dtype=op.compute_dtype, feynman_op=op).to(device)
        return bb, {"repo": "analytical/feynman_v2", "slice": [0, 3], "lr": 1e-2, "pre_rmsnorm": False}

    if universe == "progen2_medium":
        if dry:
            ps = FrozenProGenAttnSlice.build_synthetic_dry(
                n_layer=2, embed_dim=32, n_head=4, rotary_dim=4, seed=17105, mode="pretrained", beta=2.0, device=device
            )
        else:
            ps = FrozenProGenAttnSlice.from_pretrained_safetensors(
                str(PROGEN2_SPECS["progen2_medium"]["repo"]), start=0, end=7,
                compute_dtype=compute_dtype, mode="pretrained", beta=2.0, device=device,
            )
        bb = ForgettingGaugeBackbone("progen2_medium", compute_dtype=ps.compute_dtype, progen_slice=ps).to(device)
        return bb, {"repo": str(PROGEN2_SPECS["progen2_medium"]["repo"]), "slice": [0, 7], "lr": 5e-3, "pre_rmsnorm": False}

    if universe in ("qwen25_7b", "llama31_8b"):
        if dry:
            if universe == "qwen25_7b":
                from transformers import Qwen2Config, Qwen2ForCausalLM
                cfg = Qwen2Config(
                    vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                    num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
                )
                cfg._attn_implementation = "eager"
                torch.manual_seed(17501)
                m = Qwen2ForCausalLM(cfg).eval()
            else:
                from transformers import LlamaConfig, LlamaForCausalLM
                cfg = LlamaConfig(
                    vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                    num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
                )
                cfg._attn_implementation = "eager"
                torch.manual_seed(17502)
                m = LlamaForCausalLM(cfg).eval()
            sl = FrozenHFSlice.from_hf_model(m, start=0, end=1, compute_dtype=torch.float32, mode="pretrained", zero_mlp=True).to(device)
            del m
            bb = ForgettingGaugeBackbone(universe, compute_dtype=torch.float32, hf_slice=sl).to(device)
            return bb, {"repo": f"dry/{universe}", "slice": [0, 1], "lr": 1e-2, "pre_rmsnorm": False}

        repo = "Qwen/Qwen2.5-7B" if universe == "qwen25_7b" else "NousResearch/Meta-Llama-3.1-8B"
        lo, hi = (10, 17) if universe == "qwen25_7b" else (11, 18)
        sl = FrozenHFSlice.from_pretrained_selective(
            repo, start=lo, end=hi, compute_dtype=compute_dtype,
            mode="pretrained", zero_mlp=True, grad_checkpointing=False, device=device,
        )
        bb = ForgettingGaugeBackbone(universe, compute_dtype=compute_dtype, hf_slice=sl).to(device)
        return bb, {"repo": repo, "slice": [lo, hi], "lr": 1e-2, "pre_rmsnorm": False}

    if universe == "bloom_3b":
        from transformers import BloomConfig, BloomModel
        if dry:
            cfg = BloomConfig(hidden_size=32, n_layer=2, n_head=4, vocab_size=64)
            torch.manual_seed(17503)
            m = BloomModel(cfg).eval()
            lo, hi = 0, 1
            dt = torch.float32
        else:
            print("[Exp17R] Loading pretrained bigscience/bloom-3b (native ALiBi)...", flush=True)
            m = BloomModel.from_pretrained("bigscience/bloom-3b", dtype=compute_dtype, low_cpu_mem_usage=True).eval()
            cfg = m.config
            lo, hi = 10, 17
            dt = compute_dtype
        lyrs = nn.ModuleList([copy.deepcopy(m.h[i]) for i in range(lo, hi + 1)])
        # Delete MLP submodules physically so VRAM stays tiny and 0%-MLP is guaranteed!
        for b in lyrs:
            b.mlp = nn.Identity()
        n_head = int(cfg.n_head)
        h_dim = int(cfg.hidden_size)
        del m
        _cleanup_mem()
        bb = ForgettingGaugeBackbone(
            "bloom_3b", compute_dtype=dt, bloom_layers=lyrs.to(device=device, dtype=dt),
            bloom_num_heads=n_head, bloom_hidden_dim=h_dim,
        ).to(device)
        return bb, {"repo": "bigscience/bloom-3b", "slice": [lo, hi], "lr": 1e-2, "pre_rmsnorm": False}

    raise ValueError(f"Unknown universe {universe!r}")


def get_gauge_schedule(universe: str, *, dry: bool) -> tuple[list[tuple[str, str, float]], set[str]]:
    """Return ``(all_dial_points, refit_tags)`` where each point is ``(dial_tag, mode, param)``.
    First point is ALWAYS the untouched baseline anchor used for zero-retrain adapters!
    """
    if universe == "bloom_3b":
        if dry:
            pts = [
                ("alibi_scale_1.00", "alibi_scale", 1.00),
                ("alibi_scale_0.00", "alibi_scale", 0.00),
                ("alibi_scale_2.00", "alibi_scale", 2.00),
            ]
            return pts, {"alibi_scale_0.00"}
        pts = [
            ("alibi_scale_1.00", "alibi_scale", 1.00),  # Native pretrained ALiBi baseline
            ("alibi_scale_0.00", "alibi_scale", 0.00),  # SURGICAL DELETION of native ALiBi!
            ("alibi_scale_0.50", "alibi_scale", 0.50),
            ("alibi_scale_2.00", "alibi_scale", 2.00),
        ]
        return pts, {"alibi_scale_0.00", "alibi_scale_2.00"}

    if dry:
        pts = [
            ("lam_1.00", "uniform_lambda", 1.00),
            ("lam_0.90", "uniform_lambda", 0.90),
            ("alibi_0.50", "alibi_multiscale", 0.50),
        ]
        return pts, {"lam_0.90"}

    pts = [
        ("lam_1.00", "uniform_lambda", 1.00),      # Untouched baseline anchor!
        ("lam_0.97", "uniform_lambda", 0.97),      # Pair lambda ~ 0.941
        ("lam_0.94", "uniform_lambda", 0.94),      # Pair lambda ~ 0.884
        ("lam_0.90", "uniform_lambda", 0.90),      # Pair lambda ~ 0.810
        ("lam_0.85", "uniform_lambda", 0.85),      # Pair lambda ~ 0.722
        ("alibi_0.25", "alibi_multiscale", 0.25),  # Gentle multi-scale ALiBi
        ("alibi_0.50", "alibi_multiscale", 0.50),  # Standard half-scale ALiBi
        ("alibi_1.00", "alibi_multiscale", 1.00),  # Full Press et al. multi-scale ALiBi
    ]
    refit_tags = {"lam_0.94", "lam_0.90", "lam_0.85", "alibi_0.50", "alibi_1.00"}
    return pts, refit_tags


# ---------------------------------------------------------------------------
# 4. Shared Evaluation Probe Function (Supports BOTH Zero-Retrain & Refit!)
# ---------------------------------------------------------------------------


@torch.no_grad()
def _eval_c1a_c2_robotics_at_current_gauge(
    bb: ForgettingGaugeBackbone,
    *,
    c1a_mod: nn.Module,
    c2_mod: nn.Module,
    rob_models: dict[str, nn.Module] | None,
    rob_envs: dict[str, Any] | None,
    probes: dict[str, Any],
    device: torch.device,
    batch_size: int,
    dry: bool,
) -> tuple[dict[str, Any], Tensor]:
    d_c1a = probes["d_c1a"]
    min_t_jac = probes["min_t_jac"]
    shock_t = probes["shock_t"]
    n_eval = probes["n_eval"]
    n_jac = probes["n_jac"]
    valid_tril = probes["valid_tril"]
    y_true_j = probes["y_true_j"]

    c1a_mod.eval()
    c2_mod.eval()

    # 1. Coordinate-free Jacobian & base C1a probe
    p_j, jac_m = extract_neural_c1a_preds_and_jacobian(
        c1a_mod, probes["b_jac"], d=d_c1a, device=device, eps=0.02,
        eval_batch_size=min(32, max(8, batch_size)), jac_episodes=n_jac,
    )
    jac_stats = analyze_jacobian_physics(jac_m, probes["rls_jac_ref"], min_t=min_t_jac)

    err_m = (p_j[:, min_t_jac:] - y_true_j).reshape(-1)
    jm_flat = jac_m[:, valid_tril].reshape(-1)
    jac_cos_vs_algos: dict[str, float] = {}
    err_corr_vs_algos: dict[str, float] = {}
    for algo in ANALYTICAL_ALGOS:
        err_a = (probes["algo_preds_jac"][algo][:, min_t_jac:] - y_true_j).reshape(-1)
        ec = float(torch.corrcoef(torch.stack([err_m, err_a]))[0, 1].item()) if err_m.std() > 1e-8 and err_a.std() > 1e-8 else 0.0
        err_corr_vs_algos[algo] = ec if math.isfinite(ec) else 0.0
        ja_flat = probes["algo_jacs"][algo][:, valid_tril].reshape(-1)
        cos = float((jm_flat @ ja_flat) / (jm_flat.norm() * ja_flat.norm()).clamp_min(1e-12))
        jac_cos_vs_algos[algo] = cos if math.isfinite(cos) else 0.0

    # 2. Zero-Shot OOD Ill-Conditioned Stress (kappa in {1, 5, 20, 100})
    k_mse: dict[str, float] = {}
    for kkey, (bk, _, yk, _) in probes["kappa_batches"].items():
        pk, _ = extract_neural_c1a_preds_and_jacobian(
            c1a_mod, bk, d=d_c1a, device=device, eps=0.02,
            eval_batch_size=min(32, max(8, batch_size)), jac_episodes=0,
        )
        yt_k = yk.squeeze(-1)[:, min_t_jac:]
        k_mse[kkey] = float(((pk[:, min_t_jac:] - yt_k) ** 2).mean().item())

    # 3. Non-Stationary C1a Regime Shock + Shock Flush Ratio
    p_sh_c1a, jac_sh_c1a = extract_neural_c1a_preds_and_jacobian(
        c1a_mod, probes["b_shock_c1a"], d=d_c1a, device=device, eps=0.02,
        eval_batch_size=min(32, max(8, batch_size)), jac_episodes=min(12, n_jac),
    )
    shock_c1a_stats = compute_shock_metrics(p_sh_c1a, probes["ys_sh"].squeeze(-1), shock_step=shock_t, jac_shock=jac_sh_c1a)

    # 4. Non-Stationary C2 LDS Dynamics Shock
    p_c2_chunks: list[Tensor] = []
    for i in range(0, n_eval, max(8, batch_size)):
        out = _predict_transfer_model(c2_mod, probes["b_shock_c2"].inputs[i : i + max(8, batch_size)].to(device))
        p_c2_chunks.append(out[:, 1:, :].float().cpu())
    p_sh_c2 = torch.cat(p_c2_chunks, dim=0)
    shock_c2_stats = compute_shock_metrics(p_sh_c2, probes["xtgt_c2_sh"], shock_step=shock_t)

    # 5. Closed-Loop Shock Robotics (quad2d & arm2link, 64 shock episodes!)
    robotics_res: dict[str, Any] = {}
    if rob_models is not None and rob_envs is not None:
        n_eval_eps = 4 if dry else 64
        for ename, env in rob_envs.items():
            robotics_res[ename] = _eval_cl_env(env, rob_models[ename], device=device, n_eval_eps=n_eval_eps, seed=18430)

    out_rec = {
        "c1a_k1_mse": float(k_mse["k1"]),
        "jacobian": jac_stats,
        "jac_cos_vs_algos": jac_cos_vs_algos,
        "err_corr_vs_algos": err_corr_vs_algos,
        "kappa_mse": k_mse,
        "shock_c1a": shock_c1a_stats,
        "shock_c2": shock_c2_stats,
        "robotics": robotics_res,
    }
    return out_rec, jac_m


def _fit_c1a_with_retry(
    bb: nn.Module,
    task: Any,
    *,
    device: torch.device,
    train_steps: int,
    batch_size: int,
    lr: float,
    pre_rmsnorm: bool,
    seed: int,
    dry: bool,
    tag: str,
) -> tuple[nn.Module, dict[str, Any]]:
    mod, ev = _fit_and_eval_adapter(
        bb, task, device=device, train_steps=train_steps, batch_size=batch_size,
        lr=lr, pre_readout_rmsnorm=pre_rmsnorm, seed=seed, dry=dry,
    )
    if not dry and float(ev["eval_l64"]) > 0.55:
        print(f"  [{tag}] C1a={ev['eval_l64']:.4f} > 0.55 (saddle); retrying lr={lr*0.3:.1e}, steps={int(train_steps*1.5)}...", flush=True)
        mod2, ev2 = _fit_and_eval_adapter(
            bb, task, device=device, train_steps=int(train_steps * 1.5), batch_size=batch_size,
            lr=lr * 0.3, pre_readout_rmsnorm=pre_rmsnorm, seed=seed + 77, dry=dry,
        )
        if float(ev2["eval_l64"]) < float(ev["eval_l64"]):
            mod, ev = mod2, ev2
    return mod, ev


def _train_robotics_adapters(
    bb: nn.Module,
    rob_envs: dict[str, Any],
    *,
    device: torch.device,
    pre_rmsnorm: bool,
    dry: bool,
    seed_offset: int,
) -> dict[str, nn.Module]:
    n_rounds = 1 if dry else 4
    init_steps = 4 if dry else 1200
    dagger_steps = 2 if dry else 400
    n_rollout = 4 if dry else 48
    bs = 4 if dry else 32
    models: dict[str, nn.Module] = {}
    for ei, (ename, env) in enumerate(rob_envs.items()):
        m = LinearTransferModel(
            bb,
            input_dim=env.input_dim,
            output_dim=env.output_dim,
            loss_kind="mse",
            pre_readout_rmsnorm=pre_rmsnorm,
            init_seed=17950 + seed_offset + ei * 13,
        ).to(device)
        train_closed_loop_dagger(
            m, env, device=device,
            n_rounds=n_rounds, init_steps=init_steps, dagger_steps=dagger_steps,
            batch_size=bs, n_rollout_eps=n_rollout, lr=2e-3,
            seed=17960, verbose=False,
        )
        m.eval()
        models[ename] = m
    return models


# ---------------------------------------------------------------------------
# 5. Main Runner
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Phase XIV — Exp 17R: Zero-Shot Forgetting-Factor Gauge Dial")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--universes", type=str, default=",".join(ALL_GAUGE_UNIVERSES))
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--dtype", type=str, default="auto")
    p.add_argument("--train-steps", type=int, default=800)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--n-eval", type=int, default=128)
    p.add_argument("--n-jac", type=int, default=24)
    p.add_argument("--skip-robotics", action="store_true")
    p.add_argument("--skip-refit", action="store_true")
    p.add_argument("--evict-cache", action="store_true")
    p.add_argument("--s3-sync-prefix", type=str, default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry", action="store_true")
    args = p.parse_args(argv)

    t0_all = time.time()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    items_dir = out_dir / "universes"
    items_dir.mkdir(parents=True, exist_ok=True)
    arrays_dir = out_dir / "probe_arrays"
    arrays_dir.mkdir(parents=True, exist_ok=True)

    if args.resume and args.s3_sync_prefix:
        pull_dir_from_s3(args.s3_sync_prefix, out_dir)

    device = _resolve_device(args.device)
    compute_dtype = _resolve_dtype(args.dtype, device, args.dry)

    # Bit-identical Exp 17O probe dimensions & budgets
    d_c1a = 4 if args.dry else 8
    d_c2 = 2 if args.dry else 4
    kappas = (1.0, 20.0) if args.dry else (1.0, 5.0, 20.0, 100.0)
    n_jac_len = 16 if args.dry else 48
    n_stress_len = 16 if args.dry else 64
    shock_t = 8 if args.dry else 32
    n_eval = 8 if args.dry else int(args.n_eval)
    n_jac = 4 if args.dry else int(args.n_jac)
    train_steps = 4 if args.dry else int(args.train_steps)
    batch_size = 4 if args.dry else int(args.batch_size)
    min_t_jac = 4 if args.dry else 8

    print("[Exp17R] Building bit-identical Exp 17O coordinate-free probe suites...", flush=True)
    _, xs_cv, ys_cv, _ = sample_anisotropic_c1a(16 if args.dry else 128, n_jac_len, d=d_c1a, kappa=1.0, noise_std=0.1, seed=17201)
    algo_hparams = tune_analytical_hparams(xs_cv, ys_cv, skip_early=min_t_jac)
    b_jac, xs_jac, ys_jac, _ = sample_anisotropic_c1a(n_eval, n_jac_len, d=d_c1a, kappa=1.0, noise_std=0.1, seed=17211)
    kappa_batches = {
        f"k{int(kap)}": sample_anisotropic_c1a(n_eval, n_stress_len, d=d_c1a, kappa=kap, noise_std=0.1, seed=17221 + ki * 13)
        for ki, kap in enumerate(kappas)
    }
    b_shock_c1a, xs_sh, ys_sh, _ = sample_shock_c1a(n_eval, n_stress_len, shock_step=shock_t, d=d_c1a, noise_std=0.1, seed=17251)
    b_shock_c2, xs_c2_sh, xtgt_c2_sh = sample_shock_c2_lds(n_eval, n_stress_len, shock_step=shock_t, d=d_c2, rho=0.98, seed=17261)

    algo_jacs, algo_preds_jac, algo_summary = {}, {}, {}
    for algo in ANALYTICAL_ALGOS:
        hp = {k: v for k, v in algo_hparams[algo].items() if k != "cv_mse"}
        p_j, j_all = eval_analytical_c1a(algo, xs_jac, ys_jac, **hp)
        algo_preds_jac[algo] = p_j
        algo_jacs[algo] = j_all[:n_jac]
    rls_jac_ref = algo_jacs["rls_exact"]
    for algo in ANALYTICAL_ALGOS:
        hp = {k: v for k, v in algo_hparams[algo].items() if k != "cv_mse"}
        j_st = analyze_jacobian_physics(algo_jacs[algo], rls_jac_ref, min_t=min_t_jac)
        k_m = {kk: float(((eval_analytical_c1a(algo, xk, yk, **hp)[0][:, min_t_jac:] - yk.squeeze(-1)[:, min_t_jac:]) ** 2).mean().item()) for kk, (_, xk, yk, _) in kappa_batches.items()}
        p_s, j_s = eval_analytical_c1a(algo, xs_sh, ys_sh, **hp)
        algo_summary[algo] = {"hparams": algo_hparams[algo], "jacobian": j_st, "kappa_mse": k_m, "shock_c1a": compute_shock_metrics(p_s, ys_sh.squeeze(-1), shock_step=shock_t, jac_shock=j_s[:n_jac])}
    lds_algo_summary = {
        la: compute_shock_metrics(eval_analytical_lds(la, xs_c2_sh, xtgt_c2_sh, alpha=0.05), xtgt_c2_sh, shock_step=shock_t)
        for la in ("rls_lds", "ff_rls_lds_090", "ff_rls_lds_080", "persistence")
    }

    valid_tril = torch.tril(torch.ones((n_jac_len, n_jac_len), dtype=torch.bool), diagonal=-1)
    valid_tril[:min_t_jac, :] = False
    probes = {
        "d_c1a": d_c1a, "d_c2": d_c2, "kappas": kappas, "min_t_jac": min_t_jac,
        "shock_t": shock_t, "n_eval": n_eval, "n_jac": n_jac, "valid_tril": valid_tril,
        "b_jac": b_jac, "y_true_j": ys_jac.squeeze(-1)[:, min_t_jac:],
        "kappa_batches": kappa_batches, "b_shock_c1a": b_shock_c1a, "ys_sh": ys_sh,
        "b_shock_c2": b_shock_c2, "xtgt_c2_sh": xtgt_c2_sh,
        "algo_jacs": algo_jacs, "algo_preds_jac": algo_preds_jac, "rls_jac_ref": rls_jac_ref,
        "c1a_task": InContextLinearRegressionTask(d=d_c1a, noise_std=0.1),
        "c2_task": InContextLDSTask(d=d_c2),
    }
    rob_envs = None if args.skip_robotics else {"quad2d": CLQuad2DEnv(), "arm2link": CLArm2LinkEnv()}

    univ_list = [u.strip() for u in args.universes.split(",") if u.strip()]
    all_univ_results: dict[str, Any] = {}

    for u_idx, univ in enumerate(univ_list):
        upath = items_dir / f"{univ}.json"
        if args.resume and is_valid_json(upath):
            print(f"[Exp17R] Skipping completed universe {univ} (--resume)", flush=True)
            all_univ_results[univ] = json.loads(upath.read_text(encoding="utf-8"))
            continue

        t_u = time.time()
        print(f"\n================ [Exp17R] UNIVERSE: {univ} ================", flush=True)
        bb, meta = load_gauge_universe(univ, device=device, compute_dtype=compute_dtype, dry=args.dry)
        lr = float(meta["lr"])
        pre_rms = bool(meta["pre_rmsnorm"])
        schedule, refit_tags = get_gauge_schedule(univ, dry=args.dry)

        # ---- PART A: Fit Baseline Adapters ONCE at Anchor Gauge Setting ----
        base_tag, base_mode, base_param = schedule[0]
        bb.set_gauge(base_mode, base_param)
        print(f"  [{univ}] Fitting baseline frozen adapters at anchor {base_tag} ({base_mode}={base_param})...", flush=True)
        c1a_base_mod, c1a_base_ev = _fit_c1a_with_retry(
            bb, probes["c1a_task"], device=device, train_steps=train_steps, batch_size=batch_size,
            lr=lr, pre_rmsnorm=pre_rms, seed=17301, dry=args.dry, tag=f"{univ}_base",
        )
        c2_base_mod, c2_base_ev = _fit_and_eval_adapter(
            bb, probes["c2_task"], device=device, train_steps=train_steps, batch_size=batch_size,
            lr=lr, pre_readout_rmsnorm=pre_rms, seed=17311, dry=args.dry,
        )
        rob_base_mods = (
            _train_robotics_adapters(bb, rob_envs, device=device, pre_rmsnorm=pre_rms, dry=args.dry, seed_offset=u_idx * 100)
            if rob_envs is not None
            else None
        )

        # ---- PART A SWEEP: PURE ZERO-RETRAIN INFERENCE-TIME GAUGE DIAL ----
        zero_retrain_res: dict[str, Any] = {}
        for d_tag, d_mode, d_param in schedule:
            bb.set_gauge(d_mode, d_param)
            ev, jac_m = _eval_c1a_c2_robotics_at_current_gauge(
                bb, c1a_mod=c1a_base_mod, c2_mod=c2_base_mod,
                rob_models=rob_base_mods, rob_envs=rob_envs,
                probes=probes, device=device, batch_size=batch_size, dry=args.dry,
            )
            ev["gauge_mode"] = d_mode
            ev["gauge_param"] = d_param
            zero_retrain_res[d_tag] = ev
            np.savez_compressed(arrays_dir / f"{univ}__zr__{d_tag}.npz", jac=jac_m.numpy())
            rob_s = ""
            if ev["robotics"]:
                rob_s = (
                    f" | quad2d={ev['robotics']['quad2d']['post_shock_rmse']:.4f} "
                    f"arm2link={ev['robotics']['arm2link']['post_shock_rmse']:.4f}"
                )
            print(
                f"  [ZR {univ:14s} | {d_tag:16s}] k1={ev['kappa_mse']['k1']:.3f} kMax={ev['kappa_mse'][f'k{int(kappas[-1])}']:.3f} "
                f"flush={ev['shock_c1a']['shock_flush_ratio_stale_over_fresh']:.3f} "
                f"shC1a={ev['shock_c1a']['late_post_mse']:.3f} shC2={ev['shock_c2']['late_post_mse']:.3f}(hl={ev['shock_c2']['recovery_half_life_steps']:.0f}) "
                f"lam_eff={ev['jacobian']['lambda_eff']:.3f} "
                f"cos(RLS/FF90/FF80)={ev['jac_cos_vs_algos']['rls_exact']:.3f}/{ev['jac_cos_vs_algos']['ff_rls_090']:.3f}/{ev['jac_cos_vs_algos']['ff_rls_080']:.3f}"
                f"{rob_s}",
                flush=True,
            )

        del c1a_base_mod, c2_base_mod
        if rob_base_mods is not None:
            del rob_base_mods
        _cleanup_mem()

        # ---- PART B SWEEP: ADAPTER-REFIT OPTIMUM AT KEY DIAL SETTINGS ----
        refit_res: dict[str, Any] = {base_tag: zero_retrain_res[base_tag]}
        if not args.skip_refit:
            for d_tag, d_mode, d_param in schedule:
                if d_tag not in refit_tags:
                    continue
                bb.set_gauge(d_mode, d_param)
                print(f"  [REFIT {univ} | {d_tag}] Fitting gauge-matched adapters...", flush=True)
                c1a_rf, _ = _fit_c1a_with_retry(
                    bb, probes["c1a_task"], device=device, train_steps=train_steps, batch_size=batch_size,
                    lr=lr, pre_rmsnorm=pre_rms, seed=17301, dry=args.dry, tag=f"{univ}_{d_tag}",
                )
                c2_rf, _ = _fit_and_eval_adapter(
                    bb, probes["c2_task"], device=device, train_steps=train_steps, batch_size=batch_size,
                    lr=lr, pre_readout_rmsnorm=pre_rms, seed=17311, dry=args.dry,
                )
                rob_rf = (
                    _train_robotics_adapters(bb, rob_envs, device=device, pre_rmsnorm=pre_rms, dry=args.dry, seed_offset=u_idx * 100 + 50)
                    if rob_envs is not None
                    else None
                )
                ev_rf, jac_rf = _eval_c1a_c2_robotics_at_current_gauge(
                    bb, c1a_mod=c1a_rf, c2_mod=c2_rf,
                    rob_models=rob_rf, rob_envs=rob_envs,
                    probes=probes, device=device, batch_size=batch_size, dry=args.dry,
                )
                ev_rf["gauge_mode"] = d_mode
                ev_rf["gauge_param"] = d_param
                refit_res[d_tag] = ev_rf
                np.savez_compressed(arrays_dir / f"{univ}__rf__{d_tag}.npz", jac=jac_rf.numpy())
                rob_s = ""
                if ev_rf["robotics"]:
                    rob_s = (
                        f" | quad2d={ev_rf['robotics']['quad2d']['post_shock_rmse']:.4f} "
                        f"arm2link={ev_rf['robotics']['arm2link']['post_shock_rmse']:.4f}"
                    )
                print(
                    f"  [RF {univ:14s} | {d_tag:16s}] k1={ev_rf['kappa_mse']['k1']:.3f} kMax={ev_rf['kappa_mse'][f'k{int(kappas[-1])}']:.3f} "
                    f"flush={ev_rf['shock_c1a']['shock_flush_ratio_stale_over_fresh']:.3f} "
                    f"shC1a={ev_rf['shock_c1a']['late_post_mse']:.3f} shC2={ev_rf['shock_c2']['late_post_mse']:.3f}(hl={ev_rf['shock_c2']['recovery_half_life_steps']:.0f}) "
                    f"lam_eff={ev_rf['jacobian']['lambda_eff']:.3f} "
                    f"cos(RLS/FF90/FF80)={ev_rf['jac_cos_vs_algos']['rls_exact']:.3f}/{ev_rf['jac_cos_vs_algos']['ff_rls_090']:.3f}/{ev_rf['jac_cos_vs_algos']['ff_rls_080']:.3f}"
                    f"{rob_s}",
                    flush=True,
                )
                del c1a_rf, c2_rf
                if rob_rf is not None:
                    del rob_rf
                _cleanup_mem()

        urec = {
            "schema_version": SCHEMA_VERSION,
            "universe": univ,
            "meta": meta,
            "baseline_anchor": base_tag,
            "baseline_c1a_eval": c1a_base_ev,
            "baseline_c2_eval": c2_base_ev,
            "zero_retrain": zero_retrain_res,
            "refit": refit_res,
            "elapsed_sec": float(time.time() - t_u),
        }
        all_univ_results[univ] = urec
        atomic_write_json(upath, strip_non_json(urec))
        sync_dir_to_s3(out_dir, args.s3_sync_prefix)

        del bb
        _cleanup_mem()
        if args.evict_cache and not args.dry and "/" in str(meta["repo"]) and not str(meta["repo"]).startswith(("analytical/", "dry/")):
            free_gb = evict_hf_model_cache(str(meta["repo"]))
            print(f"  [Cache] Evicted {meta['repo']} (free disk={free_gb:.1f} GB)", flush=True)

    summary = {
        "schema_version": SCHEMA_VERSION,
        "experiment": "exp17r_forgetting_gauge",
        "universes": all_univ_results,
        "analytical_c1a": algo_summary,
        "analytical_c2_lds": lds_algo_summary,
        "elapsed_sec": float(time.time() - t0_all),
    }
    atomic_write_json(out_dir / "summary.json", strip_non_json(summary))
    sync_dir_to_s3(out_dir, args.s3_sync_prefix)
    print(f"\n[Exp17R] DONE in {time.time() - t0_all:.1f}s -> {out_dir / 'summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
