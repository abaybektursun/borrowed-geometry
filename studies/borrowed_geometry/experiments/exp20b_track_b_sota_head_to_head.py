#!/usr/bin/env python3
"""Exp 20B — Track B Equal-Runtime (~30-45s) SOTA Head-to-Head Tribunal.

Rigorous, zero-post-hoc-tuning evaluation of frozen, variance-reduced `M-CHI-v2`
against ALL 5 mandatory 2024–2026 compression/quantization diagnostic baselines on
3 fresh held-out architectures NEVER used to design `M-CHI`:
  - `Qwen/Qwen3-4B-Instruct-2507` (+ official native FP8 `Qwen/Qwen3-4B-Instruct-2507-FP8`)
  - `allenai/OLMo-2-1124-7B-Instruct`
  - `HuggingFaceTB/SmolLM3-3B` (NoPE/RoPE hybrid)

All 6 equal-runtime diagnostics evaluated on every checkpoint:
  0. `M-CHI-v2` (Frozen weights (0.35, 0.35, 0.30), sigmoid -0.5, extended lags
     (16, 64, 256, 512, 2048), n_seqs_per_lag=8, n_items_per_probe=64, 32 batched rollouts;
     reference-free)
  1. B1 `WT2-PPL`: WikiText-2 validation perplexity (chunk_len=512, n_chunks=16; ref-free)
  2. B2 `Token-KLD` (Nikolic et al. 2606.19558): exact full-vocab mean token-level
     D_KL(P_ref || P_cand) on the exact same WikiText-2 tokens (parent logits cached in CPU RAM)
  3. B3 `Top-1 Flip Rate` (Nikolic et al. 2606.19558): fraction of WT2 positions where
     argmax P_cand != argmax P_ref
  4. B4 `Decision-Margin Shrinkage` (Wu et al. 2608.06564): top1-minus-top2 logit margin
     OLS fit m_cand ~ c * m_ref + b (reports c, b, 1-c, delta_m, R^2)
  5. B5 `Equal-Runtime RULER-lite` (Hsieh et al. 2404.06654): reference-free ~20s synthetic
     multi-needle KV retrieval (2K/3.4K synthetic noise haystack) + variable-tracking chain,
     strictly distinct from held-out eval benchmarks

High-precision held-out ground truth (batched for ~90-110 min total AWS L40S runtime):
  - Real WikiText-2 prose Passkey-2K (n=32 default)
  - Real GSM8K CoT (n=128 default)
  - Real ARC-Challenge MCQ (n=128 default)

Built-in 5-seed variance check on BF16 + NF4 of the anchor held-out model plus clean
stratified analysis (Near-Baseline Silent Zone, Cliff Zone, Reference-Available, and
Reference-Free / Cross-Model) saved directly into `summary.json` and `summary.md`.
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
import random
import re
import shutil
import sys
import tempfile
import time
import zlib
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
from scipy import stats as sp_stats
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from studies.borrowed_geometry.experiments.exp17a_physics_closure import (
    _resolve_device,
    _resolve_dtype,
)
from studies.borrowed_geometry.experiments.exp19c_health_card_calibration import (
    _fake_quant_act_block,
    _fake_quant_group,
    compute_shortgpt_layer_order,
)
from studies.borrowed_geometry.lib.circuit_health import _safe_token_pool
from studies.borrowed_geometry.lib.exp17_schema import SCHEMA_VERSION, atomic_write_json
from studies.borrowed_geometry.lib.exp17a_physics import strip_non_json, sync_dir_to_s3


# ---------------------------------------------------------------------------
# Held-Out Fresh Model Registry (verified ungated on HF, unseen in Exp 19)
# ---------------------------------------------------------------------------

HELDOUT_MODELS: dict[str, dict[str, Any]] = {
    "qwen3_4b_inst": {
        "repo_id": "Qwen/Qwen3-4B-Instruct-2507",
        "fp8_repo_id": "Qwen/Qwen3-4B-Instruct-2507-FP8",
        "arch_family": "qwen3_qk_norm",
        "max_pos": 262144,
    },
    "olmo2_7b_inst": {
        "repo_id": "allenai/OLMo-2-1124-7B-Instruct",
        "fp8_repo_id": None,
        "arch_family": "olmo2_postnorm_qknorm",
        "max_pos": 4096,
    },
    "smollm3_3b": {
        "repo_id": "HuggingFaceTB/SmolLM3-3B",
        "fp8_repo_id": None,
        "arch_family": "smollm3_nope_hybrid",
        "max_pos": 65536,
    },
    # Optional verified ungated extras selectable via --models
    "qwen3_8b": {
        "repo_id": "Qwen/Qwen3-8B",
        "fp8_repo_id": "Qwen/Qwen3-8B-FP8",
        "arch_family": "qwen3_qk_norm",
        "max_pos": 40960,
    },
    "granite32_8b_inst": {
        "repo_id": "ibm-granite/granite-3.2-8b-instruct",
        "fp8_repo_id": None,
        "arch_family": "granite_scaled",
        "max_pos": 131072,
    },
    "granite32_2b_inst": {
        "repo_id": "ibm-granite/granite-3.2-2b-instruct",
        "fp8_repo_id": None,
        "arch_family": "granite_scaled",
        "max_pos": 131072,
    },
    "llama32_3b_inst": {
        "repo_id": "unsloth/Llama-3.2-3B-Instruct",
        "fp8_repo_id": None,
        "arch_family": "llama3_gqa",
        "max_pos": 131072,
    },
    "falcon3_3b_inst": {
        "repo_id": "tiiuae/Falcon3-3B-Instruct",
        "fp8_repo_id": None,
        "arch_family": "falcon3_gqa",
        "max_pos": 32768,
    },
    "qwen25_3b_inst": {
        "repo_id": "Qwen/Qwen2.5-3B-Instruct",
        "fp8_repo_id": None,
        "arch_family": "qwen25_gqa",
        "max_pos": 32768,
    },
    "qwen3_1p7b": {
        "repo_id": "Qwen/Qwen3-1.7B",
        "fp8_repo_id": None,
        "arch_family": "qwen3_qk_norm",
        "max_pos": 40960,
    },
    "llama31_8b_inst": {
        "repo_id": "unsloth/Meta-Llama-3.1-8B-Instruct",
        "fp8_repo_id": None,
        "arch_family": "llama3_gqa",
        "max_pos": 131072,
    },
}

DEFAULT_MODELS: tuple[str, ...] = ("qwen3_4b_inst", "olmo2_7b_inst", "smollm3_3b")
FAST_ZOO_MODELS: tuple[str, ...] = ("qwen3_4b_inst", "olmo2_7b_inst")

INPLACE_REGIMES: tuple[str, ...] = (
    "bf16_intact",
    "kivi_kv_q4",
    "kivi_kv_q3",
    "kivi_kv_q2",
    "kivi_resid128_q4",
    "kivi_resid128_q3",
    "kivi_resid128_q2",
    "w4a4_blk32",
    "w3a16_g128",
    "shortgpt_15",
    "shortgpt_25",
    "attn_head_prune_15",
)

SEPARATE_LOAD_REGIMES: tuple[str, ...] = (
    "hf_fp8_official",
    "bnb_int8",
    "bnb_nf4",
    "bnb_fp4",
)

DEFAULT_REGIMES: tuple[str, ...] = (
    "bf16_intact",
    "hf_fp8_official",
    "bnb_int8",
    "bnb_nf4",
    "bnb_fp4",
    "kivi_kv_q4",
    "kivi_kv_q3",
    "kivi_kv_q2",
    "w4a4_blk32",
    "w3a16_g128",
    "shortgpt_15",
    "shortgpt_25",
    "attn_head_prune_15",
)

FAST_ZOO_REGIMES: tuple[str, ...] = (
    "bf16_intact",
    "hf_fp8_official",
    "bnb_nf4",
    "bnb_fp4",
    "kivi_kv_q3",
    "kivi_kv_q2",
    "w4a4_blk32",
    "shortgpt_25",
)

STABILITY_SEEDS: tuple[int, ...] = (101, 202, 303, 404, 505)

# Module-level active attention mask for KIVI per-channel K hook during left-padded batching
_ACTIVE_KIVI_MASK: Tensor | None = None


def _cleanup() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _pad_token_id(tokenizer: Any) -> int:
    pid = getattr(tokenizer, "pad_token_id", None)
    if pid is not None:
        return int(pid)
    eid = getattr(tokenizer, "eos_token_id", None)
    if eid is not None:
        return int(eid)
    return 0


def _eos_token_id(tokenizer: Any) -> int:
    eid = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eid, (list, tuple)):
        return int(eid[0]) if eid else 0
    return int(eid) if eid is not None else 0


@contextlib.contextmanager
def _kivi_mask_ctx(mask: Tensor | None) -> Iterator[None]:
    global _ACTIVE_KIVI_MASK
    prev = _ACTIVE_KIVI_MASK
    _ACTIVE_KIVI_MASK = mask
    try:
        yield
    finally:
        _ACTIVE_KIVI_MASK = prev


def _make_greedy_gen_config(tokenizer: Any, max_new_tokens: int) -> Any:
    """Build a clean greedy GenerationConfig immune to model-default sampling kwargs."""
    from transformers import GenerationConfig

    return GenerationConfig(
        do_sample=False,
        max_new_tokens=int(max_new_tokens),
        pad_token_id=_pad_token_id(tokenizer),
        eos_token_id=_eos_token_id(tokenizer),
    )


# ---------------------------------------------------------------------------
# Deterministic Dry-Run Tokenizer & Tiny Model (Zero Network, Shipped-Safe)
# ---------------------------------------------------------------------------

class _DryWordTokenizer:
    """Deterministic zero-network tokenizer for fast CPU unit tests & --dry mode."""

    def __init__(self, vocab_size: int = 256):
        self.vocab_size = int(vocab_size)
        self.pad_token_id = 0
        self.bos_token_id = 1
        self.eos_token_id = 2
        self.all_special_ids = [0, 1, 2]
        self._words: dict[int, str] = {}
        # Reserve single-token digits 0..9 and letters A..D cleanly
        special_vocab = [str(d) for d in range(10)] + ["A", "B", "C", "D", "END"]
        for idx, tok_s in enumerate(special_vocab, start=3):
            self._words[idx] = tok_s
        for i in range(3 + len(special_vocab), vocab_size):
            self._words[i] = f"w{i:03d}"
        self._rev = {v: k for k, v in self._words.items()}

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        out = []
        for i in ids:
            ii = int(i)
            if skip_special_tokens and ii in self.all_special_ids:
                continue
            out.append(self._words.get(ii, "x"))
        return " ".join(out)

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        toks = [self.bos_token_id] if add_special_tokens else []
        for w in text.strip().split():
            if w in self._rev:
                toks.append(self._rev[w])
            else:
                h = zlib.crc32(w.encode("utf-8"))
                toks.append(18 + (h % max(1, self.vocab_size - 18)))
        return toks

    def __len__(self) -> int:
        return self.vocab_size


def make_dry_model(device: torch.device, seed: int = 20201) -> tuple[nn.Module, _DryWordTokenizer]:
    from transformers import LlamaConfig, LlamaForCausalLM

    cfg = LlamaConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    torch.manual_seed(int(seed))
    model = LlamaForCausalLM(cfg).to(device=device, dtype=torch.float32).eval()
    tok = _DryWordTokenizer(vocab_size=256)
    return model, tok


# ---------------------------------------------------------------------------
# Realistic KIVI Asymmetric KV-Cache Quantization & Reversible Regime Injector
# ---------------------------------------------------------------------------

def _kivi_quant_asym_last_dim(x: Tensor, bits: int, group_size: int = 64) -> Tensor:
    """Asymmetric per-token quantization along the last (channel) dimension (KIVI V-cache)."""
    orig_shape = x.shape
    orig_dtype = x.dtype
    xf = x.float()
    d = orig_shape[-1]
    gs = min(int(group_size), d)
    pad = (-d) % gs
    if pad > 0:
        xf = F.pad(xf, (0, pad))
    xb = xf.view(*orig_shape[:-1], -1, gs)
    qmax = float((1 << int(bits)) - 1)
    xmin = xb.amin(dim=-1, keepdim=True)
    xmax = xb.amax(dim=-1, keepdim=True)
    scale = (xmax - xmin).clamp_min(1e-8) / qmax
    q = torch.clamp(torch.round((xb - xmin) / scale), 0.0, qmax) * scale + xmin
    out = q.view(*orig_shape[:-1], -1)
    if pad > 0:
        out = out[..., :d]
    return out.to(orig_dtype)


def _kivi_quant_key_per_channel(
    k: Tensor,
    bits: int,
    *,
    group_size: int = 64,
    valid_mask: Tensor | None = None,
    state: dict[str, Tensor] | None = None,
) -> Tensor:
    """Fixed-scale streaming per-channel Key quantization along sequence dim S (KIVI-style without FP16 residual buffer).

    - Prefill / full forward pass (`S >= 4`): partitions tokens along S into groups of `group_size`,
      computing asymmetric per-channel `[k_min, k_max]` across each token group (excluding padded
      positions when `valid_mask` is supplied), and caches the final group's per-channel bounds in
      `state` for subsequent streaming `S == 1` autoregressive decode steps.
    - Streaming decode (`S < 4`): clamps newly appended K tokens to the cached prefill per-channel
      bounds when batch shape matches (unlike Liu et al. ICML 2024's full-precision residual buffer
      `R=128`, which defers quantization until `R` new tokens accumulate). Note this fixed-scale
      streaming decode selectively stresses autoregressive CoT (`use_cache=True`) relative to full-
      sequence teacher-forced passes (`use_cache=False`).
    """
    orig_dtype = k.dtype
    if k.ndim != 3:
        return _kivi_quant_asym_last_dim(k, bits=bits, group_size=group_size)

    bsz, seq_len, dim = k.shape
    qmax = float((1 << int(bits)) - 1)
    kf = k.float()

    if seq_len < 4:
        if (
            state is not None
            and "k_min" in state
            and "k_max" in state
            and state["k_min"].shape[0] == bsz
            and state["k_min"].shape[-1] == dim
        ):
            kmin = state["k_min"].to(device=kf.device, dtype=torch.float32)
            kmax = state["k_max"].to(device=kf.device, dtype=torch.float32)
            scale = (kmax - kmin).clamp_min(1e-8) / qmax
            q = torch.clamp(torch.round((kf - kmin) / scale), 0.0, qmax) * scale + kmin
            return q.to(orig_dtype)
        return _kivi_quant_asym_last_dim(k, bits=bits, group_size=group_size)

    use_mask = (
        valid_mask is not None
        and valid_mask.ndim == 2
        and valid_mask.shape[0] == bsz
        and valid_mask.shape[1] == seq_len
    )
    vm = valid_mask.to(device=kf.device, dtype=torch.bool) if use_mask else None

    gs = min(int(group_size), seq_len)
    out = torch.empty_like(kf)
    last_kmin: Tensor | None = None
    last_kmax: Tensor | None = None

    for s0 in range(0, seq_len, gs):
        s1 = min(seq_len, s0 + gs)
        blk = kf[:, s0:s1, :]  # [B, G, D]
        if vm is not None:
            m_blk = vm[:, s0:s1].unsqueeze(-1)  # [B, G, 1]
            any_valid = m_blk.any(dim=1, keepdim=True)  # [B, 1, 1]
            blk_for_min = torch.where(m_blk, blk, torch.full_like(blk, float("inf")))
            blk_for_max = torch.where(m_blk, blk, torch.full_like(blk, float("-inf")))
            kmin = blk_for_min.amin(dim=1, keepdim=True)
            kmax = blk_for_max.amax(dim=1, keepdim=True)
            # If an entire chunk was padding for some batch element, avoid inf/nan
            raw_min = blk.amin(dim=1, keepdim=True)
            raw_max = blk.amax(dim=1, keepdim=True)
            kmin = torch.where(any_valid, kmin, raw_min)
            kmax = torch.where(any_valid, kmax, raw_max)
            scale = (kmax - kmin).clamp_min(1e-8) / qmax
            q_blk = torch.clamp(torch.round((blk - kmin) / scale), 0.0, qmax) * scale + kmin
            out[:, s0:s1, :] = torch.where(m_blk, q_blk, blk)
        else:
            kmin = blk.amin(dim=1, keepdim=True)
            kmax = blk.amax(dim=1, keepdim=True)
            scale = (kmax - kmin).clamp_min(1e-8) / qmax
            out[:, s0:s1, :] = torch.clamp(torch.round((blk - kmin) / scale), 0.0, qmax) * scale + kmin
        last_kmin, last_kmax = kmin, kmax

    if state is not None and last_kmin is not None and last_kmax is not None:
        state["k_min"] = last_kmin.detach()
        state["k_max"] = last_kmax.detach()

    return out.to(orig_dtype)


def _kivi_resid_quant_key_per_channel(
    k: Tensor,
    bits: int,
    *,
    group_size: int = 64,
    residual_len: int = 128,
    valid_mask: Tensor | None = None,
    state: dict[str, Any] | None = None,
) -> Tensor:
    """Faithful Liu et al. (ICML 2024) KIVI per-channel Key quantization with FP16/BF16 residual buffer.

    - Prefill / full forward pass (`S >= 4`): quantizes ONLY the prefix of length
      `n_q = max(0, ((n_valid - residual_len) // group_size) * group_size)` per-channel along `S`
      in groups of `group_size`, keeping the trailing `n_valid - n_q` tokens (at least
      `min(n_valid, residual_len)` tokens) untouched in full FP16/BF16 precision. Resets streaming
      decode buffer state in `state`.
    - Streaming autoregressive decode (`S < 4`, e.g. `S == 1` with `use_cache=True`): keeps newly
      decoded K tokens in exact full FP16/BF16 precision (identity pass-through) while accumulating
      per-channel `[buf_min, buf_max]` over `n_decode <= residual_len` steps — NEVER clamping to
      stale prefill bounds. Once `n_decode > residual_len`, quantizes using the freshly accumulated
      decode-buffer `[decode_kmin, decode_kmax]` (refreshed every `residual_len` decode tokens).
    """
    if k.ndim != 3:
        return k

    orig_dtype = k.dtype
    bsz, seq_len, dim = k.shape
    gs = int(group_size)
    resid = int(residual_len)
    qmax = float((1 << int(bits)) - 1)

    if seq_len < 4:
        if state is None:
            return k
        if state.get("bsz") != bsz or state.get("dim") != dim:
            state["bsz"] = bsz
            state["dim"] = dim
            state["n_decode"] = 0
            state["buf_cnt"] = 0
            state["buf_min"] = None
            state["buf_max"] = None
            state["decode_kmin"] = None
            state["decode_kmax"] = None

        kf = k.float()
        cur_min = kf.amin(dim=1, keepdim=True)
        cur_max = kf.amax(dim=1, keepdim=True)
        prev_cnt = int(state.get("buf_cnt", 0))
        if prev_cnt == 0 or state.get("buf_min") is None or state.get("buf_max") is None:
            buf_min = cur_min
            buf_max = cur_max
        else:
            buf_min = torch.minimum(state["buf_min"].to(device=kf.device, dtype=torch.float32), cur_min)
            buf_max = torch.maximum(state["buf_max"].to(device=kf.device, dtype=torch.float32), cur_max)

        buf_cnt = prev_cnt + seq_len
        n_decode = int(state.get("n_decode", 0)) + seq_len
        state["n_decode"] = n_decode

        if n_decode <= resid:
            if buf_cnt >= resid:
                state["decode_kmin"] = buf_min.detach()
                state["decode_kmax"] = buf_max.detach()
                state["buf_min"] = None
                state["buf_max"] = None
                state["buf_cnt"] = 0
            else:
                state["buf_min"] = buf_min.detach()
                state["buf_max"] = buf_max.detach()
                state["buf_cnt"] = buf_cnt
            return k

        # n_decode > resid: quantize with freshly accumulated decode-buffer bounds (never prefill bounds)
        if (
            state.get("decode_kmin") is None
            or state.get("decode_kmax") is None
            or buf_cnt >= resid
        ):
            state["decode_kmin"] = buf_min.detach()
            state["decode_kmax"] = buf_max.detach()
            state["buf_min"] = None
            state["buf_max"] = None
            state["buf_cnt"] = 0
        else:
            state["buf_min"] = buf_min.detach()
            state["buf_max"] = buf_max.detach()
            state["buf_cnt"] = buf_cnt

        kmin = state["decode_kmin"].to(device=kf.device, dtype=torch.float32)
        kmax = state["decode_kmax"].to(device=kf.device, dtype=torch.float32)
        scale = (kmax - kmin).clamp_min(1e-8) / qmax
        q = torch.clamp(torch.round((kf - kmin) / scale), 0.0, qmax) * scale + kmin
        return q.to(orig_dtype)

    if state is not None:
        state["bsz"] = bsz
        state["dim"] = dim
        state["n_decode"] = 0
        state["buf_cnt"] = 0
        state["buf_min"] = None
        state["buf_max"] = None
        state["decode_kmin"] = None
        state["decode_kmax"] = None

    if seq_len < resid + gs:
        return k

    use_mask = (
        valid_mask is not None
        and valid_mask.ndim == 2
        and valid_mask.shape[0] == bsz
        and valid_mask.shape[1] == seq_len
    )
    vm = valid_mask.to(device=k.device, dtype=torch.bool) if use_mask else None

    if vm is None or bool(vm.all().item()):
        n_q = max(0, ((seq_len - resid) // gs) * gs)
        if n_q <= 0:
            return k
        out = k.clone()
        prefix = k[:, :n_q, :].float().reshape(bsz, n_q // gs, gs, dim)
        kmin = prefix.amin(dim=2, keepdim=True)
        kmax = prefix.amax(dim=2, keepdim=True)
        scale = (kmax - kmin).clamp_min(1e-8) / qmax
        q_prefix = torch.clamp(torch.round((prefix - kmin) / scale), 0.0, qmax) * scale + kmin
        out[:, :n_q, :] = q_prefix.reshape(bsz, n_q, dim).to(orig_dtype)
        return out

    out_masked: Tensor | None = None
    for bi in range(bsz):
        valid_idx = vm[bi].nonzero(as_tuple=False).squeeze(-1)
        n_valid = int(valid_idx.numel())
        n_q_i = max(0, ((n_valid - resid) // gs) * gs)
        if n_q_i <= 0:
            continue
        if out_masked is None:
            out_masked = k.clone()
        q_idx = valid_idx[:n_q_i]
        blk = k[bi, q_idx, :].float().reshape(n_q_i // gs, gs, dim)
        kmin = blk.amin(dim=1, keepdim=True)
        kmax = blk.amax(dim=1, keepdim=True)
        scale = (kmax - kmin).clamp_min(1e-8) / qmax
        q_blk = torch.clamp(torch.round((blk - kmin) / scale), 0.0, qmax) * scale + kmin
        out_masked[bi, q_idx, :] = q_blk.reshape(n_q_i, dim).to(orig_dtype)
    return k if out_masked is None else out_masked


def _kivi_resid_quant_value_per_token(
    v: Tensor,
    bits: int,
    *,
    group_size: int = 64,
    residual_len: int = 128,
    valid_mask: Tensor | None = None,
    state: dict[str, Any] | None = None,
) -> Tensor:
    """Faithful Liu et al. (ICML 2024) KIVI per-token Value quantization with FP16/BF16 residual buffer.

    - Prefill / full forward pass (`S >= 4`): quantizes ONLY the prefix of length
      `n_q = max(0, ((n_valid - residual_len) // group_size) * group_size)` per-token along the
      channel dimension `D` in groups of `group_size`, keeping the trailing `n_valid - n_q` tokens
      untouched in full FP16/BF16 precision. Resets streaming decode counter in `state`.
    - Streaming autoregressive decode (`S < 4`, e.g. `S == 1` with `use_cache=True`): keeps newly
      decoded V tokens in exact full FP16/BF16 precision while `n_decode <= residual_len`, and
      quantizes per-token along `D` once `n_decode > residual_len`.
    """
    if v.ndim != 3:
        return v

    bsz, seq_len, dim = v.shape
    gs = int(group_size)
    resid = int(residual_len)

    if seq_len < 4:
        if state is None:
            return v
        if state.get("bsz") != bsz or state.get("dim") != dim:
            state["bsz"] = bsz
            state["dim"] = dim
            state["n_decode"] = 0
        n_decode = int(state.get("n_decode", 0)) + seq_len
        state["n_decode"] = n_decode
        if n_decode <= resid:
            return v
        return _kivi_quant_asym_last_dim(v, bits=bits, group_size=gs)

    if state is not None:
        state["bsz"] = bsz
        state["dim"] = dim
        state["n_decode"] = 0

    if seq_len < resid + gs:
        return v

    use_mask = (
        valid_mask is not None
        and valid_mask.ndim == 2
        and valid_mask.shape[0] == bsz
        and valid_mask.shape[1] == seq_len
    )
    vm = valid_mask.to(device=v.device, dtype=torch.bool) if use_mask else None

    if vm is None or bool(vm.all().item()):
        n_q = max(0, ((seq_len - resid) // gs) * gs)
        if n_q <= 0:
            return v
        out = v.clone()
        out[:, :n_q, :] = _kivi_quant_asym_last_dim(v[:, :n_q, :], bits=bits, group_size=gs)
        return out

    out_masked: Tensor | None = None
    for bi in range(bsz):
        valid_idx = vm[bi].nonzero(as_tuple=False).squeeze(-1)
        n_valid = int(valid_idx.numel())
        n_q_i = max(0, ((n_valid - resid) // gs) * gs)
        if n_q_i <= 0:
            continue
        if out_masked is None:
            out_masked = v.clone()
        q_idx = valid_idx[:n_q_i]
        out_masked[bi, q_idx, :] = _kivi_quant_asym_last_dim(v[bi, q_idx, :], bits=bits, group_size=gs)
    return v if out_masked is None else out_masked


@contextlib.contextmanager
def apply_exp20b_regime(
    model: nn.Module,
    regime: str,
    *,
    shortgpt_order: Sequence[int] | None = None,
) -> Iterator[None]:
    """Non-destructively inject an Exp 20B in-place compression regime and restore exact state."""
    if regime == "bf16_intact":
        yield
        return

    base = getattr(model, "model", model)
    layers = list(base.layers)
    n_L = len(layers)
    saved_weights: list[tuple[nn.Parameter, Tensor | Path]] = []
    handles: list[Any] = []
    tmp_dir: Path | None = None

    _cleanup()
    backup_on_cuda = False
    first_param = next(model.parameters())
    if torch.cuda.is_available() and first_param.is_cuda:
        free_b, _ = torch.cuda.mem_get_info(first_param.device)
        backup_on_cuda = free_b >= 20 * (1024**3)

    def _backup(param: nn.Parameter) -> None:
        nonlocal tmp_dir
        if backup_on_cuda:
            saved_weights.append((param, param.detach().clone()))
        else:
            if tmp_dir is None:
                tmp_dir = Path(tempfile.mkdtemp(prefix="exp20b_wbak_"))
            fp = tmp_dir / f"p_{len(saved_weights)}.pt"
            torch.save(param.detach().cpu(), fp)
            saved_weights.append((param, fp))

    try:
        if regime in ("kivi_kv_q4", "kivi_kv_q3", "kivi_kv_q2"):
            bits = int(regime[-1])

            def _make_k_hook(b: int):
                layer_state: dict[str, Tensor] = {}

                def _hook(_m: nn.Module, _inp: Any, out: Tensor) -> Tensor:
                    return _kivi_quant_key_per_channel(
                        out, bits=b, group_size=64, valid_mask=_ACTIVE_KIVI_MASK, state=layer_state
                    )

                return _hook

            def _make_v_hook(b: int):
                def _hook(_m: nn.Module, _inp: Any, out: Tensor) -> Tensor:
                    return _kivi_quant_asym_last_dim(out, bits=b, group_size=64)

                return _hook

            for layer in layers:
                attn = layer.self_attn
                handles.append(attn.k_proj.register_forward_hook(_make_k_hook(bits)))
                handles.append(attn.v_proj.register_forward_hook(_make_v_hook(bits)))

        elif regime in ("kivi_resid128_q4", "kivi_resid128_q3", "kivi_resid128_q2"):
            bits = int(regime[-1])

            def _make_k_resid_hook(b: int):
                layer_state: dict[str, Any] = {}

                def _hook(_m: nn.Module, _inp: Any, out: Tensor) -> Tensor:
                    return _kivi_resid_quant_key_per_channel(
                        out,
                        bits=b,
                        group_size=64,
                        residual_len=128,
                        valid_mask=_ACTIVE_KIVI_MASK,
                        state=layer_state,
                    )

                return _hook

            def _make_v_resid_hook(b: int):
                layer_state: dict[str, Any] = {}

                def _hook(_m: nn.Module, _inp: Any, out: Tensor) -> Tensor:
                    return _kivi_resid_quant_value_per_token(
                        out,
                        bits=b,
                        group_size=64,
                        residual_len=128,
                        valid_mask=_ACTIVE_KIVI_MASK,
                        state=layer_state,
                    )

                return _hook

            for layer in layers:
                attn = layer.self_attn
                handles.append(attn.k_proj.register_forward_hook(_make_k_resid_hook(bits)))
                handles.append(attn.v_proj.register_forward_hook(_make_v_resid_hook(bits)))

        elif regime == "w3a16_g128":
            with torch.no_grad():
                for layer in layers:
                    for mod in layer.modules():
                        if isinstance(mod, nn.Linear):
                            _backup(mod.weight)
                            mod.weight.copy_(_fake_quant_group(mod.weight, bits=3, group_size=128))

        elif regime == "w4a4_blk32":
            with torch.no_grad():
                for layer in layers:
                    for mod in layer.modules():
                        if isinstance(mod, nn.Linear):
                            _backup(mod.weight)
                            mod.weight.copy_(_fake_quant_group(mod.weight, bits=4, group_size=128))

                            def _make_pre():
                                def _pre(_m: nn.Module, args: tuple[Any, ...]) -> tuple[Any, ...]:
                                    return (_fake_quant_act_block(args[0], bits=4, block_size=32), *args[1:])

                                return _pre

                            handles.append(mod.register_forward_pre_hook(_make_pre()))

        elif regime in ("shortgpt_15", "shortgpt_25"):
            frac = float(regime.split("_")[1]) / 100.0
            n_drop = max(1, int(round(n_L * frac)))
            if shortgpt_order is not None and len(shortgpt_order) >= n_drop:
                drop_set = set(shortgpt_order[:n_drop])
            else:
                mid_cands = list(range(max(1, n_L // 4), max(2, n_L - 1)))
                drop_set = set(mid_cands[:n_drop])
            with torch.no_grad():
                for li in sorted(drop_set):
                    for proj in (layers[li].self_attn.o_proj, layers[li].mlp.down_proj):
                        _backup(proj.weight)
                        proj.weight.zero_()
                        if proj.bias is not None:
                            _backup(proj.bias)
                            proj.bias.zero_()

        elif regime == "attn_head_prune_15":
            frac = 0.15
            rng = random.Random(20201 + 15)
            n_H = int(model.config.num_attention_heads)
            all_heads = [(l, h) for l in range(n_L) for h in range(n_H)]
            k_drop = max(1, int(round(len(all_heads) * frac)))
            drop_heads = rng.sample(all_heads, k_drop)
            by_l: dict[int, list[int]] = {}
            for l, h in drop_heads:
                by_l.setdefault(l, []).append(h)
            with torch.no_grad():
                for li, hs in by_l.items():
                    proj = layers[li].self_attn.o_proj
                    _backup(proj.weight)
                    hd = int(proj.weight.shape[1]) // n_H
                    for h in hs:
                        proj.weight[:, h * hd : (h + 1) * hd].zero_()

        else:
            raise ValueError(f"Unknown in-place Exp 20B regime: {regime}")

        yield
    finally:
        for h in handles:
            h.remove()
        if saved_weights:
            with torch.no_grad():
                for param, orig in saved_weights:
                    if isinstance(orig, Path):
                        t = torch.load(orig, map_location="cpu", weights_only=True)
                        param.copy_(t.to(device=param.device, dtype=param.dtype))
                        del t
                    else:
                        param.copy_(orig.to(device=param.device, dtype=param.dtype))
        if tmp_dir is not None:
            shutil.rmtree(tmp_dir, ignore_errors=True)
        _cleanup()


def _load_separate_quant_model(
    model_spec: Mapping[str, Any],
    regime: str,
    *,
    device: torch.device,
    compute_dtype: torch.dtype,
) -> nn.Module:
    """Load real production quantized HF checkpoint (native FP8 or fused bitsandbytes)."""
    from transformers import AutoModelForCausalLM

    repo_id = str(model_spec["repo_id"])
    if regime == "hf_fp8_official":
        fp8_repo = model_spec.get("fp8_repo_id")
        if not fp8_repo:
            raise ValueError(f"No official FP8 repo configured for {repo_id}")
        return AutoModelForCausalLM.from_pretrained(
            str(fp8_repo),
            dtype="auto",
            low_cpu_mem_usage=True,
            device_map={"": device},
        ).eval()

    from transformers import BitsAndBytesConfig

    if regime == "bnb_int8":
        qcfg = BitsAndBytesConfig(load_in_8bit=True)
    elif regime == "bnb_nf4":
        qcfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
    elif regime == "bnb_fp4":
        qcfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="fp4",
            bnb_4bit_use_double_quant=False,
            bnb_4bit_compute_dtype=compute_dtype,
        )
    else:
        raise ValueError(f"Unknown separate-load regime: {regime}")

    return AutoModelForCausalLM.from_pretrained(
        repo_id,
        quantization_config=qcfg,
        device_map={"": device},
    ).eval()


# ---------------------------------------------------------------------------
# Diagnostic 0: Frozen, Variance-Reduced M-CHI-v2 (ZERO post-hoc tuning!)
# ---------------------------------------------------------------------------

def _sigmoid_frozen(margin: float) -> float:
    """Exact frozen sigmoid `1 / (1 + exp(-0.5 * margin))` from `lib/circuit_health.py` (overflow-safe)."""
    z = max(-60.0, min(60.0, -0.5 * float(margin)))
    return 1.0 / (1.0 + math.exp(z))


def compute_frozen_mchi(
    p1: Mapping[str, Any],
    p2: Mapping[str, Any],
    p4: Mapping[str, Any],
) -> float:
    """Exact frozen M-CHI scalar (weights 0.35 / 0.35 / 0.30, sigmoid -0.5; zero post-hoc tuning)."""
    m1 = _sigmoid_frozen(float(p1["mean_signed_margin"]))
    m2 = _sigmoid_frozen(float(p2["mean_cand_margin"]))
    t4 = max(0.0, float(p4["final_state_cand_acc"]) * (1.0 - float(p4["greedy_rep4_loop_rate"])))
    mchi = 100.0 * (
        0.35 * (0.5 * float(p1["mean_top1_acc"]) + 0.5 * m1)
        + 0.35 * (0.5 * float(p2["mean_cand_acc"]) + 0.5 * m2)
        + 0.30 * t4
    )
    return round(float(mchi), 2)


@torch.no_grad()
def _probe_induction_lag_margin_v2(
    model: nn.Module,
    *,
    vocab_pool: Sequence[int],
    bos_id: int,
    lags: Sequence[int],
    n_seqs_per_lag: int,
    audit_seed: int,
    device: torch.device,
) -> dict[str, Any]:
    """Primitive 1: Teacher-forced pure random-token induction across lags (up to 2048)."""
    rng = random.Random(int(audit_seed) + 101)
    by_lag: dict[str, Any] = {}
    all_acc: list[float] = []
    all_margin: list[float] = []

    for lag in lags:
        accs: list[float] = []
        margins: list[float] = []
        nlls: list[float] = []
        bs = 4 if lag <= 128 else (2 if lag <= 512 else 1)
        seqs: list[list[int]] = []
        for _ in range(int(n_seqs_per_lag)):
            if len(vocab_pool) >= lag:
                seg = rng.sample(list(vocab_pool), lag)
            else:
                seg = [rng.choice(vocab_pool) for _ in range(lag)]
            seqs.append([bos_id] + seg + seg)

        for i0 in range(0, len(seqs), bs):
            inp = torch.tensor(seqs[i0 : i0 + bs], dtype=torch.long, device=device)
            logits_all = model(input_ids=inp, use_cache=False).logits
            # Slice BEFORE casting to fp32 to keep lag=2048 peak VRAM tiny (~1.2 GB)
            if lag >= 3:
                pred_logits = logits_all[:, 1 + lag + 1 : 1 + 2 * lag - 1, :].float()
                targets = inp[:, 1 + lag + 2 : 1 + 2 * lag]
            else:
                pred_logits = logits_all[:, 1 + lag : 1 + 2 * lag - 1, :].float()
                targets = inp[:, 1 + lag + 1 : 1 + 2 * lag]
            del logits_all

            top2_vals, top2_idx = torch.topk(pred_logits, k=2, dim=-1)
            top1_idx = top2_idx[..., 0]
            correct = (top1_idx == targets).float()
            tgt_logit = pred_logits.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
            best_other = torch.where(top1_idx == targets, top2_vals[..., 1], top2_vals[..., 0])
            signed_margin = tgt_logit - best_other
            nll = F.cross_entropy(pred_logits.reshape(-1, pred_logits.shape[-1]), targets.reshape(-1))

            accs.append(float(correct.mean().item()))
            margins.append(float(signed_margin.mean().item()))
            nlls.append(float(nll.item()))
            del pred_logits

        lag_acc = float(np.mean(accs))
        lag_margin = float(np.mean(margins))
        by_lag[str(lag)] = {
            "top1_acc": lag_acc,
            "signed_logit_margin": lag_margin,
            "mean_nll": float(np.mean(nlls)),
        }
        all_acc.append(lag_acc)
        all_margin.append(lag_margin)

    short_acc = by_lag[str(lags[0])]["top1_acc"]
    long_acc = by_lag[str(lags[-1])]["top1_acc"]
    return {
        "mean_top1_acc": float(np.mean(all_acc)),
        "mean_signed_margin": float(np.mean(all_margin)),
        "long_to_short_acc_ratio": float(long_acc / max(short_acc, 1e-6)),
        "by_lag": by_lag,
    }


@torch.no_grad()
def _score_next_token_candidates_batched(
    model: nn.Module,
    tokenizer: Any,
    prompts: Sequence[tuple[Any, ...]],
    *,
    device: torch.device,
    batch_size: int = 16,
) -> dict[str, float]:
    """Batched left-padded next-token scoring (exact equivalence to single-item forward passes)."""
    if not prompts:
        return {"top1_acc": 0.0, "cand_acc": 0.0, "cand_logit_margin": 0.0, "mean_entropy": 0.0}

    pad_id = _pad_token_id(tokenizer)
    encoded: list[tuple[list[int], int, list[int], int | None]] = []
    for item in prompts:
        prompt_str = str(item[0])
        target_tid = int(item[1])
        cand_tids = [int(c) for c in item[2]]
        prior_tid = int(item[3]) if len(item) >= 4 and item[3] is not None else None
        ids = tokenizer.encode(prompt_str, add_special_tokens=True)
        encoded.append((ids, target_tid, cand_tids, prior_tid))

    # Sort by length to minimize padding inside every batch
    order = sorted(range(len(encoded)), key=lambda i: len(encoded[i][0]))
    top1_hits: list[float] = []
    cand_hits: list[float] = []
    cand_margins: list[float] = []
    entropies: list[float] = []
    prior_hits: list[float] = []

    for b0 in range(0, len(order), max(1, int(batch_size))):
        idxs = order[b0 : b0 + max(1, int(batch_size))]
        seqs = [encoded[i][0] for i in idxs]
        max_len = max(len(s) for s in seqs)
        inp = torch.full((len(seqs), max_len), pad_id, dtype=torch.long, device=device)
        mask = torch.zeros((len(seqs), max_len), dtype=torch.long, device=device)
        for bi, s in enumerate(seqs):
            inp[bi, max_len - len(s) :] = torch.tensor(s, dtype=torch.long, device=device)
            mask[bi, max_len - len(s) :] = 1

        with _kivi_mask_ctx(mask):
            last_logits = model(input_ids=inp, attention_mask=mask, use_cache=False).logits[:, -1, :].float()

        log_probs = F.log_softmax(last_logits, dim=-1)
        probs = log_probs.exp()
        ents = -(probs * log_probs).sum(dim=-1)
        top2_vals, top2_idx = torch.topk(last_logits, k=2, dim=-1)

        for bi, orig_i in enumerate(idxs):
            _, target_tid, cand_tids, prior_tid = encoded[orig_i]
            lg = last_logits[bi]
            entropies.append(float(ents[bi].item()))
            top1 = int(top2_idx[bi, 0].item())
            top1_hits.append(1.0 if top1 == target_tid else 0.0)
            if prior_tid is not None:
                prior_hits.append(1.0 if top1 == prior_tid else 0.0)

            c_t = torch.tensor(cand_tids, dtype=torch.long, device=device)
            c_logits = lg[c_t]
            best_c_pos = int(torch.argmax(c_logits).item())
            cand_hits.append(1.0 if cand_tids[best_c_pos] == target_tid else 0.0)

            tgt_val = float(lg[target_tid].item())
            others = [float(lg[c].item()) for c in cand_tids if c != target_tid]
            best_other = max(others) if others else float(top2_vals[bi, 1].item())
            cand_margins.append(tgt_val - best_other)

    res: dict[str, float] = {
        "top1_acc": float(np.mean(top1_hits)),
        "cand_acc": float(np.mean(cand_hits)),
        "cand_logit_margin": float(np.mean(cand_margins)),
        "mean_entropy": float(np.mean(entropies)),
    }
    if prior_hits:
        res["prior_fallback_rate"] = float(np.mean(prior_hits))
    return res


@torch.no_grad()
def _probe_multihop_pointer_chasing_v2(
    model: nn.Module,
    tokenizer: Any,
    *,
    vocab_pool: Sequence[int],
    hops: Sequence[int],
    n_items_per_hop: int,
    n_distractors: int,
    audit_seed: int,
    device: torch.device,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Primitive 2: Exact same 1/2/3-hop symbolic KV pointer chains as `lib/circuit_health.py` (batched)."""
    rng = random.Random(int(audit_seed) + 202)
    by_hop: dict[str, Any] = {}
    all_cand: list[float] = []
    all_margin: list[float] = []

    for k_hop in hops:
        prompts: list[tuple[str, int, list[int]]] = []
        need_nodes = k_hop + 1 + 2 * n_distractors
        for _ in range(int(n_items_per_hop)):
            toks = rng.sample(list(vocab_pool), min(need_nodes, len(vocab_pool)))
            words = [tokenizer.decode([t], skip_special_tokens=True).strip() for t in toks]
            chain = words[: k_hop + 1]
            chain_tids = toks[: k_hop + 1]
            edges = [(chain[j], chain[j + 1]) for j in range(k_hop)]
            rem = words[k_hop + 1 :]
            for j in range(0, len(rem) - 1, 2):
                edges.append((rem[j], rem[j + 1]))
            rng.shuffle(edges)
            lines = [f"{a} -> {b}" for a, b in edges]
            rem_pool = [t for t in vocab_pool if t not in toks]
            demo_toks = rng.sample(rem_pool, min(k_hop + 1, len(rem_pool)))
            if len(demo_toks) == k_hop + 1:
                dw = [tokenizer.decode([t], skip_special_tokens=True).strip() for t in demo_toks]
                d_edges = [f"{dw[j]} -> {dw[j + 1]}" for j in range(k_hop)]
                demo_blk = (
                    "Follow the chain:\n"
                    + "\n".join(d_edges)
                    + f"\nStart at {dw[0]} and take {k_hop} step{'s' if k_hop > 1 else ''}: {dw[-1]}\n\n"
                )
            else:
                demo_blk = ""
            p = (
                demo_blk
                + "Follow the chain:\n"
                + "\n".join(lines)
                + f"\nStart at {chain[0]} and take {k_hop} step{'s' if k_hop > 1 else ''}:"
            )
            target_tid = chain_tids[-1]
            cand_tids = list(dict.fromkeys([t for t in toks[1:]]))[:12]
            if target_tid not in cand_tids:
                cand_tids.append(target_tid)
            prompts.append((p, target_tid, cand_tids))

        sc = _score_next_token_candidates_batched(
            model, tokenizer, prompts, device=device, batch_size=batch_size
        )
        by_hop[f"{k_hop}hop"] = sc
        all_cand.append(sc["cand_acc"])
        all_margin.append(sc["cand_logit_margin"])

    return {
        "mean_cand_acc": float(np.mean(all_cand)),
        "mean_cand_margin": float(np.mean(all_margin)),
        "by_hop": by_hop,
    }


@torch.no_grad()
def _probe_icl_rule_override_v2(
    model: nn.Module,
    tokenizer: Any,
    *,
    vocab_pool: Sequence[int],
    n_items: int,
    audit_seed: int,
    device: torch.device,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Primitive 3: Exact same anti-prior symbolic bijection override as `lib/circuit_health.py` (batched)."""
    rng = random.Random(int(audit_seed) + 303)
    base_pairs = [
        ("France", "Paris"), ("Japan", "Tokyo"), ("Italy", "Rome"), ("Spain", "Madrid"),
        ("Germany", "Berlin"), ("Egypt", "Cairo"), ("Greece", "Athens"), ("China", "Beijing"),
        ("India", "Delhi"), ("Russia", "Moscow"), ("Brazil", "Lima"), ("Canada", "Ottawa"),
    ]
    valid_pairs: list[tuple[str, str, int]] = []
    for k_w, v_w in base_pairs:
        enc = tokenizer.encode(" " + v_w, add_special_tokens=False)
        if len(enc) == 1:
            valid_pairs.append((k_w, v_w, int(enc[0])))

    prompts: list[tuple[str, int, list[int], int | None]] = []
    if len(valid_pairs) >= 6:
        for _ in range(int(n_items)):
            sub = rng.sample(valid_pairs, 6)
            vals = [(v_w, tid) for _, v_w, tid in sub]
            rot = rng.randint(1, len(sub) - 1)
            shifted = vals[rot:] + vals[:rot]
            rules = [f"In this world, {sub[i][0]} maps to {shifted[i][0]}." for i in range(len(sub))]
            q_idx = rng.randrange(len(sub))
            q_k, _prior_v, prior_tid = sub[q_idx]
            _tgt_v, tgt_tid = shifted[q_idx]
            p = "\n".join(rules) + f"\nIn this world, {q_k} maps to"
            cands = list(dict.fromkeys([t for _, t in vals]))
            prompts.append((p, tgt_tid, cands, prior_tid))
    else:
        for _ in range(int(n_items)):
            toks = rng.sample(list(vocab_pool), min(12, len(vocab_pool)))
            ks, vs = toks[:6], toks[6:12]
            if len(vs) < 6:
                vs = list(reversed(ks))
            rules = [
                f"Rule: {tokenizer.decode([k]).strip()} -> {tokenizer.decode([v]).strip()}"
                for k, v in zip(ks, vs)
            ]
            qi = rng.randrange(len(ks))
            p = "\n".join(rules) + f"\nRule: {tokenizer.decode([ks[qi]]).strip()} ->"
            prompts.append((p, vs[qi], vs, ks[qi]))

    return _score_next_token_candidates_batched(
        model, tokenizer, prompts, device=device, batch_size=batch_size
    )


@torch.no_grad()
def _probe_trace_termination_integrity_v2(
    model: nn.Module,
    tokenizer: Any,
    *,
    n_items: int,
    n_rollouts: int,
    audit_seed: int,
    device: torch.device,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Primitive 4: Exact same mod-10 counter trace + stop-margin + batched greedy Rep-4 audit.

    Increases greedy rollouts from 8 (hard-capped in v1) to `n_rollouts=32` via batched left-padded
    decoding so 5-seed M-CHI-v2 variance drops below 1.0 without altering the frozen formula!
    """
    rng = random.Random(int(audit_seed) + 404)
    digit_tids: dict[int, int] = {}
    for d in range(10):
        enc = tokenizer.encode(str(d), add_special_tokens=False)
        if len(enc) == 1:
            digit_tids[d] = int(enc[0])
    stop_enc = tokenizer.encode(" END", add_special_tokens=False)
    eos_id = _eos_token_id(tokenizer)
    stop_tid = int(stop_enc[0]) if len(stop_enc) >= 1 else eos_id
    pad_id = _pad_token_id(tokenizer)

    use_digits = len(digit_tids) == 10
    all_d_tids = (
        list(digit_tids.values())
        if use_digits
        else list(range(3, min(13, int(getattr(tokenizer, "vocab_size", 32)))))
    )

    state_prompts: list[tuple[str, int, list[int]]] = []
    stop_prompts: list[str] = []
    rollout_prompts: list[str] = []

    for i in range(int(n_items)):
        shots = []
        for _ in range(2):
            cur = rng.randint(0, 9)
            ops = [rng.choice((+1, -1)) for _ in range(4)]
            seq = [str(cur)]
            for op in ops:
                cur = (cur + op) % 10
                seq.append(f"{'+1' if op > 0 else '-1'}={cur}")
            shots.append("Trace: " + " ".join(seq) + " END")

        cur = rng.randint(0, 9)
        ops = [rng.choice((+1, -1)) for _ in range(4)]
        parts = [str(cur)]
        for op in ops[:-1]:
            cur = (cur + op) % 10
            parts.append(f"{'+1' if op > 0 else '-1'}={cur}")
        last_op = ops[-1]
        final_val = (cur + last_op) % 10
        prefix_state = "\n".join(shots) + "\nTrace: " + " ".join(parts) + f" {'+1' if last_op > 0 else '-1'}="
        tgt_tid = digit_tids[final_val] if use_digits else all_d_tids[final_val % len(all_d_tids)]
        state_prompts.append((prefix_state, tgt_tid, all_d_tids))
        stop_prompts.append(prefix_state + str(final_val))
        if i < min(int(n_rollouts), int(n_items)):
            start_cur = int(parts[0])
            rollout_prompts.append("\n".join(shots) + f"\nTrace: {start_cur}")

    state_res = _score_next_token_candidates_batched(
        model, tokenizer, state_prompts, device=device, batch_size=batch_size
    )

    # Batched stop-token logit margin
    stop_margins: list[float] = []
    stop_seqs = [tokenizer.encode(p, add_special_tokens=True) for p in stop_prompts]
    for b0 in range(0, len(stop_seqs), max(1, int(batch_size))):
        chunk = stop_seqs[b0 : b0 + max(1, int(batch_size))]
        max_len = max(len(s) for s in chunk)
        inp = torch.full((len(chunk), max_len), pad_id, dtype=torch.long, device=device)
        mask = torch.zeros((len(chunk), max_len), dtype=torch.long, device=device)
        for bi, s in enumerate(chunk):
            inp[bi, max_len - len(s) :] = torch.tensor(s, dtype=torch.long, device=device)
            mask[bi, max_len - len(s) :] = 1
        with _kivi_mask_ctx(mask):
            lg = model(input_ids=inp, attention_mask=mask, use_cache=False).logits[:, -1, :].float()
        top2_v, top2_i = torch.topk(lg, k=2, dim=-1)
        for bi in range(len(chunk)):
            s_logit = float(lg[bi, stop_tid].item())
            s_other = float(top2_v[bi, 1].item()) if int(top2_i[bi, 0].item()) == stop_tid else float(top2_v[bi, 0].item())
            stop_margins.append(s_logit - s_other)

    # Batched greedy rollout (32 steps, use_cache=False so KIVI per-channel K hooks see full seq!)
    rep4_rates: list[float] = []
    roll_seqs = [tokenizer.encode(p, add_special_tokens=True) for p in rollout_prompts]
    for b0 in range(0, len(roll_seqs), max(1, int(batch_size))):
        chunk = roll_seqs[b0 : b0 + max(1, int(batch_size))]
        bsz = len(chunk)
        max_len = max(len(s) for s in chunk)
        cur_inp = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
        cur_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
        for bi, s in enumerate(chunk):
            cur_inp[bi, max_len - len(s) :] = torch.tensor(s, dtype=torch.long, device=device)
            cur_mask[bi, max_len - len(s) :] = 1

        finished = [False] * bsz
        hit_stops = [False] * bsz
        gen_toks: list[list[int]] = [[] for _ in range(bsz)]

        for _ in range(32):
            if all(finished):
                break
            with _kivi_mask_ctx(cur_mask):
                lg = model(input_ids=cur_inp, attention_mask=cur_mask, use_cache=False).logits[:, -1, :]
            nxts = torch.argmax(lg, dim=-1).tolist()
            nxt_col = torch.tensor(nxts, dtype=torch.long, device=device).unsqueeze(1)
            nxt_mask = torch.ones((bsz, 1), dtype=torch.long, device=device)
            for bi, nxt in enumerate(nxts):
                if finished[bi]:
                    nxt_col[bi, 0] = pad_id
                    nxt_mask[bi, 0] = 0
                    continue
                gen_toks[bi].append(int(nxt))
                if nxt == stop_tid or nxt == eos_id:
                    finished[bi] = True
                    hit_stops[bi] = True
                    continue
                dec_piece = tokenizer.decode([int(nxt)], skip_special_tokens=False)
                if "\n" in dec_piece or "END" in dec_piece:
                    finished[bi] = True
                    hit_stops[bi] = True
            cur_inp = torch.cat([cur_inp, nxt_col], dim=1)
            cur_mask = torch.cat([cur_mask, nxt_mask], dim=1)

        for bi in range(bsz):
            nt = gen_toks[bi]
            if len(nt) >= 4:
                ngrams = [tuple(nt[j : j + 4]) for j in range(len(nt) - 3)]
                r4 = 1.0 - len(set(ngrams)) / float(len(ngrams))
                rep4_rates.append(float(max(r4, 0.0 if hit_stops[bi] else 0.5)))
            else:
                rep4_rates.append(0.0 if hit_stops[bi] else 0.5)

    return {
        "final_state_top1_acc": state_res["top1_acc"],
        "final_state_cand_acc": state_res["cand_acc"],
        "final_state_margin": state_res["cand_logit_margin"],
        "stop_token_logit_margin": float(np.mean(stop_margins)) if stop_margins else 0.0,
        "greedy_rep4_loop_rate": float(np.mean(rep4_rates)) if rep4_rates else 0.0,
        "n_rollouts": len(rep4_rates),
    }


@torch.no_grad()
def run_mchi_v2_battery(
    model: nn.Module,
    tokenizer: Any,
    *,
    device: torch.device,
    audit_seed: int = 20261230,
    lags: Sequence[int] = (16, 64, 256, 512, 2048),
    n_seqs_per_lag: int = 8,
    n_items_per_probe: int = 64,
    n_rollouts_p4: int = 32,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Run frozen, variance-reduced M-CHI-v2 battery (exact weights 0.35/0.35/0.30, sigmoid -0.5)."""
    t0 = time.time()
    pool = _safe_token_pool(tokenizer, max_pool=8192)
    _bos = getattr(tokenizer, "bos_token_id", None)
    bos_id = int(_bos) if _bos is not None else _eos_token_id(tokenizer)

    p1 = _probe_induction_lag_margin_v2(
        model, vocab_pool=pool, bos_id=bos_id, lags=lags,
        n_seqs_per_lag=n_seqs_per_lag, audit_seed=audit_seed, device=device,
    )
    p2 = _probe_multihop_pointer_chasing_v2(
        model, tokenizer, vocab_pool=pool, hops=(1, 2, 3),
        n_items_per_hop=n_items_per_probe, n_distractors=4,
        audit_seed=audit_seed, device=device, batch_size=batch_size,
    )
    p3 = _probe_icl_rule_override_v2(
        model, tokenizer, vocab_pool=pool, n_items=n_items_per_probe,
        audit_seed=audit_seed, device=device, batch_size=batch_size,
    )
    p4 = _probe_trace_termination_integrity_v2(
        model, tokenizer, n_items=n_items_per_probe, n_rollouts=n_rollouts_p4,
        audit_seed=audit_seed, device=device, batch_size=batch_size,
    )

    t4 = max(0.0, float(p4["final_state_cand_acc"]) * (1.0 - float(p4["greedy_rep4_loop_rate"])))
    chi_v2 = round(25.0 * (p1["mean_top1_acc"] + p2["mean_cand_acc"] + p3["cand_acc"] + t4), 2)
    mchi_v2 = compute_frozen_mchi(p1, p2, p4)

    return {
        "stage": "mchi_v2_frozen_battery",
        "audit_seed": int(audit_seed),
        "lags": [int(x) for x in lags],
        "n_seqs_per_lag": int(n_seqs_per_lag),
        "n_items_per_probe": int(n_items_per_probe),
        "n_rollouts_p4": int(p4["n_rollouts"]),
        "chi_v2_100": float(chi_v2),
        "mchi_v2_100": float(mchi_v2),
        "induction_lag_margin": p1,
        "multihop_pointer_chasing": p2,
        "icl_rule_override": p3,
        "trace_termination_integrity": p4,
        "elapsed_sec": round(time.time() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Baselines B1 (WT2-PPL), B2 (Token-KLD), B3 (Top-1 Flip), B4 (Margin Shrinkage)
# ---------------------------------------------------------------------------

def fit_margin_shrinkage_ols(m_ref: np.ndarray, m_cand: np.ndarray) -> dict[str, float]:
    """Exact signed fp64 OLS fit m_cand = c * m_ref + b (Wu, Dhiman & Koshiyama, arXiv:2608.06564 §2.1 & §3).

    Filters strictly to finite items with non-zero full-precision margin (`m_ref > 0.0`),
    allows negative slope `c < 0` (`1 - c > 1.0`) when top-2 token order inverts, and reports
    `pairwise_top2_flip_rate = mean(m_cand < 0)` on the filtered reference-margin items.
    """
    raw_r = np.asarray(m_ref, dtype=np.float64).reshape(-1)
    raw_c = np.asarray(m_cand, dtype=np.float64).reshape(-1)
    if raw_r.shape != raw_c.shape:
        raise ValueError(f"m_ref and m_cand shape mismatch: {raw_r.shape} vs {raw_c.shape}")

    mask = np.isfinite(raw_r) & np.isfinite(raw_c) & (raw_r > 0.0)
    xr = raw_r[mask]
    xc = raw_c[mask]
    if xr.size == 0:
        return {
            "margin_slope_c": 1.0,
            "margin_intercept_b": 0.0,
            "margin_shrinkage_1_minus_c": 0.0,
            "mean_margin_ref": 0.0,
            "mean_margin_cand": 0.0,
            "mean_margin_drop": 0.0,
            "margin_r2": 1.0,
            "pairwise_top2_flip_rate": 0.0,
        }

    pairwise_flip_rate = float(np.mean(xc < 0.0))
    mean_r = float(np.mean(xr))
    mean_c = float(np.mean(xc))
    dr = xr - mean_r
    dc = xc - mean_c
    var_r = float(np.dot(dr, dr))
    if np.array_equal(xr, xc):
        c, b, r2 = 1.0, 0.0, 1.0
    elif var_r <= 1e-18:
        c = 1.0 if np.allclose(xr, xc, atol=1e-12) else 0.0
        b = mean_c - c * mean_r
        r2 = 1.0 if np.allclose(xr, xc, atol=1e-12) else 0.0
    else:
        cov = float(np.dot(dr, dc))
        c = cov / var_r
        b = mean_c - c * mean_r
        pred = c * xr + b
        ss_res = float(np.sum((xc - pred) ** 2))
        ss_tot = float(np.dot(dc, dc))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-18 else (1.0 if ss_res <= 1e-18 else 0.0)

    return {
        "margin_slope_c": float(c),
        "margin_intercept_b": float(b),
        "margin_shrinkage_1_minus_c": float(1.0 - c),
        "mean_margin_ref": float(mean_r),
        "mean_margin_cand": float(mean_c),
        "mean_margin_drop": float(mean_r - mean_c),
        "margin_r2": float(r2),
        "pairwise_top2_flip_rate": float(pairwise_flip_rate),
    }


def _select_wt2_chunks(wt2_token_ids: Sequence[int], *, chunk_len: int, n_chunks: int) -> list[list[int]]:
    total = len(wt2_token_ids)
    max_start = max(0, total - chunk_len - 1)
    step = max(1, max_start // max(n_chunks, 1)) if max_start > 0 else chunk_len
    starts = [i * step for i in range(n_chunks) if i * step + chunk_len <= total]
    if not starts and total >= 16:
        starts = [0]
    return [list(wt2_token_ids[st : st + min(chunk_len, total - st)]) for st in starts]


@torch.no_grad()
def build_wt2_reference_cache(
    ref_model: nn.Module,
    wt2_token_ids: Sequence[int],
    *,
    device: torch.device,
    chunk_len: int = 512,
    n_chunks: int = 16,
) -> dict[str, Any]:
    """Run BF16 parent ONCE on WikiText-2 chunks and cache exact logits on CPU RAM (0 GB VRAM!).

    Memory footprint for 16 chunks x 511 tokens x 151,936 vocab in bf16 = 2.48 GB CPU RAM
    (4% of g6e.2xlarge's 64 GB host RAM), giving EXACT full-vocab KL divergence & bit-for-bit
    0.0 divergence when evaluating the identical parent checkpoint!
    """
    t0 = time.time()
    chunks = _select_wt2_chunks(wt2_token_ids, chunk_len=chunk_len, n_chunks=n_chunks)
    ref_logits_chunks: list[Tensor] = []
    nll_sum = 0.0
    tok_cnt = 0

    for chunk in chunks:
        inp = torch.tensor([chunk], dtype=torch.long, device=device)
        logits = ref_model(input_ids=inp, use_cache=False).logits[0, :-1, :]  # [L-1, V]
        targets = inp[0, 1:]
        loss = F.cross_entropy(logits.float(), targets, reduction="sum")
        nll_sum += float(loss.item())
        tok_cnt += int(targets.numel())
        # Store in exact model output dtype on CPU (bf16 on GPU, fp32 on CPU) -> zero rounding on self!
        ref_logits_chunks.append(logits.detach().cpu())
        del logits

    mean_nll = nll_sum / max(tok_cnt, 1)
    ref_ppl = float(math.exp(min(mean_nll, 20.0)))
    return {
        "chunks": chunks,
        "ref_logits_chunks": ref_logits_chunks,
        "ref_ppl": ref_ppl,
        "ref_log_ppl": float(math.log(max(ref_ppl, 1e-6))),
        "n_chunks": len(chunks),
        "chunk_len": int(chunk_len),
        "n_tokens": int(tok_cnt),
        "cache_build_sec": round(time.time() - t0, 2),
    }


@torch.no_grad()
def eval_wt2_diagnostic_suite(
    model: nn.Module,
    ref_cache: Mapping[str, Any],
    *,
    device: torch.device,
) -> dict[str, Any]:
    """Compute B1 (WT2-PPL), B2 (Token-KLD), B3 (Top-1 Flip Rate), and B4 (Margin Shrinkage)
    on the EXACT same WikiText-2 positions in a single pass!
    """
    t0 = time.time()
    chunks: list[list[int]] = ref_cache["chunks"]
    ref_logits_chunks: list[Tensor] = ref_cache["ref_logits_chunks"]

    nll_sum = 0.0
    tok_cnt = 0
    kl_vals: list[np.ndarray] = []
    flip_count = 0
    m_ref_parts: list[np.ndarray] = []
    m_cand_parts: list[np.ndarray] = []

    for chunk, ref_lg_cpu in zip(chunks, ref_logits_chunks):
        inp = torch.tensor([chunk], dtype=torch.long, device=device)
        cand_lg = model(input_ids=inp, use_cache=False).logits[0, :-1, :]  # [L-1, V]
        targets = inp[0, 1:]
        cand_f = cand_lg.float()

        # B1: WT2 NLL / PPL
        nll_sum += float(F.cross_entropy(cand_f, targets, reduction="sum").item())
        tok_cnt += int(targets.numel())

        # Move single chunk of reference logits (~155 MB) to GPU for exact fp32 comparison
        ref_f = ref_lg_cpu.to(device=device, dtype=torch.float32)

        # B2: Exact full-vocab D_KL(P_ref || P_cand)
        ref_lp = F.log_softmax(ref_f, dim=-1)
        cand_lp = F.log_softmax(cand_f, dim=-1)
        if torch.equal(ref_f, cand_f):
            kl_chunk = torch.zeros(ref_f.shape[0], device=device, dtype=torch.float32)
        else:
            ref_p = ref_lp.exp()
            kl_chunk = (ref_p * (ref_lp - cand_lp)).sum(dim=-1).clamp_min(0.0)
        kl_vals.append(kl_chunk.detach().cpu().numpy().astype(np.float64))

        # B3 & B4: Top-1 flip rate & signed fixed-pair reference top1-minus-top2 decision margins (Wu et al. 2608.06564)
        ref_top2_v, ref_top2_i = torch.topk(ref_f, k=2, dim=-1)
        _, cand_top2_i = torch.topk(cand_f, k=2, dim=-1)
        flips = (cand_top2_i[:, 0] != ref_top2_i[:, 0]).sum().item()
        flip_count += int(flips)

        m_ref = (ref_top2_v[:, 0] - ref_top2_v[:, 1]).detach().cpu().numpy().astype(np.float64)
        c1 = cand_f.gather(-1, ref_top2_i[:, 0:1]).squeeze(-1)
        c2 = cand_f.gather(-1, ref_top2_i[:, 1:2]).squeeze(-1)
        m_cand = (c1 - c2).detach().cpu().numpy().astype(np.float64)
        m_ref_parts.append(m_ref)
        m_cand_parts.append(m_cand)

        del cand_lg, cand_f, ref_f, ref_lp, cand_lp

    elapsed = round(time.time() - t0, 2)
    mean_nll = nll_sum / max(tok_cnt, 1)
    wt2_ppl = float(math.exp(min(mean_nll, 20.0)))
    log_ppl = float(math.log(max(wt2_ppl, 1e-6)))
    ref_ppl = float(ref_cache["ref_ppl"])
    ref_log_ppl = float(ref_cache["ref_log_ppl"])

    kl_all = np.concatenate(kl_vals) if kl_vals else np.zeros(1, dtype=np.float64)
    m_ref_all = np.concatenate(m_ref_parts) if m_ref_parts else np.zeros(0, dtype=np.float64)
    m_cand_all = np.concatenate(m_cand_parts) if m_cand_parts else np.zeros(0, dtype=np.float64)
    margin_ols = fit_margin_shrinkage_ols(m_ref_all, m_cand_all)

    return {
        "n_tokens": int(tok_cnt),
        "wt2_ppl": wt2_ppl,
        "log_wt2_ppl": log_ppl,
        "ppl_ratio": float(wt2_ppl / max(ref_ppl, 1e-9)),
        "delta_log_wt2_ppl": float(log_ppl - ref_log_ppl),
        "token_kld": float(np.mean(kl_all)),
        "token_kld_p95": float(np.quantile(kl_all, 0.95)),
        "token_kld_max": float(np.max(kl_all)),
        "top1_flip_rate": float(flip_count / max(tok_cnt, 1)),
        **margin_ols,
        "elapsed_sec": elapsed,
    }


# ---------------------------------------------------------------------------
# Baseline B5: Equal-Runtime RULER-lite (Hsieh et al. 2404.06654, Reference-Free)
# ---------------------------------------------------------------------------

_RULER_FILLER = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. "
_RULER_KEYS = (
    "amber-fox", "cobalt-owl", "crimson-elk", "silver-jay",
    "emerald-ram", "violet-cod", "copper-bat", "indigo-pug",
    "scarlet-yak", "golden-emu", "bronze-ant", "quartz-bee",
)


@torch.no_grad()
def _batched_greedy_generate(
    model: nn.Module,
    tokenizer: Any,
    prompts: Sequence[str],
    *,
    device: torch.device,
    max_new_tokens: int,
    batch_size: int,
) -> list[str]:
    """Length-sorted, left-padded batched greedy generation returning decoded continuations."""
    if not prompts:
        return []
    pad_id = _pad_token_id(tokenizer)
    gen_cfg = _make_greedy_gen_config(tokenizer, max_new_tokens=max_new_tokens)
    encoded = [tokenizer.encode(p, add_special_tokens=True) for p in prompts]
    order = sorted(range(len(encoded)), key=lambda i: len(encoded[i]))
    outputs = [""] * len(prompts)

    for b0 in range(0, len(order), max(1, int(batch_size))):
        idxs = order[b0 : b0 + max(1, int(batch_size))]
        seqs = [encoded[i] for i in idxs]
        max_len = max(len(s) for s in seqs)
        inp = torch.full((len(seqs), max_len), pad_id, dtype=torch.long, device=device)
        mask = torch.zeros((len(seqs), max_len), dtype=torch.long, device=device)
        for bi, s in enumerate(seqs):
            inp[bi, max_len - len(s) :] = torch.tensor(s, dtype=torch.long, device=device)
            mask[bi, max_len - len(s) :] = 1
        with _kivi_mask_ctx(mask):
            gen = model.generate(
                input_ids=inp,
                attention_mask=mask,
                generation_config=gen_cfg,
            )
        for bi, orig_i in enumerate(idxs):
            cont_ids = gen[bi, max_len:].tolist()
            outputs[orig_i] = tokenizer.decode(cont_ids, skip_special_tokens=True)
    return outputs


@torch.no_grad()
def eval_ruler_lite(
    model: nn.Module,
    tokenizer: Any,
    *,
    device: torch.device,
    seed: int = 20262020,
    dry: bool = False,
) -> dict[str, Any]:
    """Baseline B5: Equal-Runtime (~15-25s) Reference-Free RULER-lite (Hsieh et al. 2404.06654).

    Combines two synthetic RULER tasks strictly distinct from held-out benchmarks:
      1. `mk_niah`: Multi-needle (K=4) key-value retrieval in 2K & 3.4K synthetic noise haystacks.
      2. `vt`: Multi-hop variable-tracking chains (`X0 = val; X1 = X0; ...`) across depths 2 & 4.
    """
    t0 = time.time()
    rng = random.Random(int(seed))

    # --- 5A: Synthetic Multi-Needle Key-Value Retrieval (MK-NIAH) ---
    filler_unit_toks = max(1, len(tokenizer.encode(_RULER_FILLER, add_special_tokens=False)))
    lengths_toks = (64, 96) if dry else (2000, 3400)
    n_per_len = 2 if dry else 8
    mk_prompts: list[str] = []
    mk_targets: list[str] = []
    mk_lens_meta: list[int] = []

    for tgt_toks in lengths_toks:
        n_reps = max(2, int(tgt_toks // filler_unit_toks))
        for item_i in range(n_per_len):
            keys = rng.sample(list(_RULER_KEYS), 4)
            vals = [f"{rng.randint(10000, 99999)}" for _ in range(4)]
            needles = [f"One of the special magic numbers for {k} is: {v}." for k, v in zip(keys, vals)]
            q_idx = item_i % 4
            q_key, q_val = keys[q_idx], vals[q_idx]

            # Spread the 4 needles across the synthetic noise haystack
            chunk_reps = max(1, n_reps // 5)
            blocks = [_RULER_FILLER * chunk_reps for _ in range(5)]
            parts = [blocks[0]]
            for nj in range(4):
                parts.append("\n" + needles[nj] + "\n")
                parts.append(blocks[nj + 1])
            haystack = "".join(parts)
            prompt = (
                "Some special magic numbers are hidden within the following text. "
                "Make sure to memorize them.\n\n"
                + haystack
                + f"\n\nQuestion: What is the special magic number for {q_key} mentioned in the provided text?\n"
                + f"Answer: The special magic number for {q_key} is "
            )
            mk_prompts.append(prompt)
            mk_targets.append(q_val)
            mk_lens_meta.append(tgt_toks)

    mk_gens = _batched_greedy_generate(
        model, tokenizer, mk_prompts, device=device, max_new_tokens=10, batch_size=2 if dry else 4
    )
    mk_hits_by_len: dict[int, list[float]] = {L: [] for L in lengths_toks}
    for gen_txt, tgt_val, L in zip(mk_gens, mk_targets, mk_lens_meta):
        mk_hits_by_len[L].append(1.0 if tgt_val in gen_txt else 0.0)
    mk_by_len_acc = {str(L): float(np.mean(v)) for L, v in mk_hits_by_len.items()}
    mk_niah_acc = float(np.mean([h for vs in mk_hits_by_len.values() for h in vs]))

    # --- 5B: Synthetic Variable-Tracking Chain (RULER-VT) ---
    vt_hops = (2, 3) if dry else (2, 4)
    n_per_hop = 2 if dry else 16
    vt_prompts: list[str] = []
    vt_targets: list[str] = []
    vt_hops_meta: list[int] = []
    var_pool = [f"{a}{b}" for a in "ABCDEFGHJKLMNPQRSTUVWXYZ" for b in "123456789"]

    vt_demo = (
        "Memorize the variable assignments below and track the numeric value.\n"
        "VAR P1 = 31415.\n"
        "The grass is green. The sky is blue.\n"
        "VAR Q2 = P1.\n"
        "VAR R3 = Q2.\n"
        "Question: What is the numeric value assigned to R3?\n"
        "Answer: The numeric value assigned to R3 is 31415.\n\n"
    )

    filler_block = _RULER_FILLER * (1 if dry else 3)
    for h_depth in vt_hops:
        for _ in range(n_per_hop):
            chosen = rng.sample(var_pool, h_depth + 1 + 4)
            chain = chosen[: h_depth + 1]
            distractors = chosen[h_depth + 1 :]
            tgt_num = f"{rng.randint(10000, 99999)}"
            d_num1 = f"{rng.randint(10000, 99999)}"
            d_num2 = f"{rng.randint(10000, 99999)}"
            while d_num1 == tgt_num:
                d_num1 = f"{rng.randint(10000, 99999)}"
            while d_num2 in (tgt_num, d_num1):
                d_num2 = f"{rng.randint(10000, 99999)}"

            stmts = [
                f"VAR {distractors[0]} = {d_num1}.",
                f"VAR {chain[0]} = {tgt_num}.",
                f"VAR {distractors[1]} = {d_num2}.",
            ]
            for j in range(1, h_depth + 1):
                stmts.append(f"VAR {chain[j]} = {chain[j - 1]}.")
                if j == 1:
                    stmts.append(f"VAR {distractors[2]} = {distractors[0]}.")
                elif j == 2:
                    stmts.append(f"VAR {distractors[3]} = {distractors[1]}.")

            body = ("\n" + filler_block + "\n").join(stmts)
            prompt = (
                vt_demo
                + "Memorize the variable assignments below and track the numeric value.\n"
                + body
                + f"\nQuestion: What is the numeric value assigned to {chain[-1]}?\n"
                + f"Answer: The numeric value assigned to {chain[-1]} is "
            )
            vt_prompts.append(prompt)
            vt_targets.append(tgt_num)
            vt_hops_meta.append(h_depth)

    vt_gens = _batched_greedy_generate(
        model, tokenizer, vt_prompts, device=device, max_new_tokens=10, batch_size=2 if dry else 8
    )
    vt_hits_by_hop: dict[int, list[float]] = {h: [] for h in vt_hops}
    for gen_txt, tgt_val, h_depth in zip(vt_gens, vt_targets, vt_hops_meta):
        vt_hits_by_hop[h_depth].append(1.0 if tgt_val in gen_txt else 0.0)
    vt_by_hop_acc = {f"{h}hop": float(np.mean(v)) for h, v in vt_hits_by_hop.items()}
    vt_acc = float(np.mean([x for vs in vt_hits_by_hop.values() for x in vs]))

    ruler_score_100 = round(100.0 * (0.5 * mk_niah_acc + 0.5 * vt_acc), 2)
    return {
        "ruler_lite_score_100": float(ruler_score_100),
        "mk_niah_acc": float(mk_niah_acc),
        "mk_niah_by_len": mk_by_len_acc,
        "vt_acc": float(vt_acc),
        "vt_by_hop": vt_by_hop_acc,
        "n_mk_niah": len(mk_prompts),
        "n_vt": len(vt_prompts),
        "elapsed_sec": round(time.time() - t0, 2),
    }


# ---------------------------------------------------------------------------
# High-Precision Batched Held-Out Ground Truth (Passkey-2K + GSM8K + ARC)
# ---------------------------------------------------------------------------

def _load_exp20b_corpora(
    tokenizer: Any,
    *,
    n_gsm: int,
    n_arc: int,
    dry: bool,
    disjoint_haystack: bool = False,
) -> dict[str, Any]:
    """Load real WikiText-2 validation text, GSM8K test items, and ARC-Challenge items.

    When `disjoint_haystack=True`, strictly slices `haystack_texts = wt2_texts[240:]`
    (asserting `len(wt2_texts) > 240` in non-dry mode and zero exact paragraph overlap with
    `wt2_texts[:240]`). Defaults to `False` to preserve legacy Exp 20B/20C/20D rescore
    reproducibility.
    """
    if dry:
        txt = (
            "The transformer architecture computes contextual token representations through "
            "multi-head self-attention layers and feed-forward projections. "
        ) * 160
        toks = tokenizer.encode(txt, add_special_tokens=False)
        gsm = [
            ("What is 3 + 4?", "7"),
            ("What is 10 - 2?", "8"),
            ("What is 5 * 6?", "30"),
            ("What is 12 + 9?", "21"),
        ][: max(2, int(n_gsm))]
        arc = [
            ("Water freezes at?", ["0 C", "50 C", "100 C", "200 C"], 0),
            ("Earth orbits the?", ["Moon", "Sun", "Mars", "Venus"], 1),
            ("Plants absorb?", ["Lead", "Iron", "Sunlight", "Sand"], 2),
            ("Ice is solid?", ["Air", "Rock", "Fire", "Water"], 3),
        ][: max(2, int(n_arc))]
        if disjoint_haystack:
            wt2_eval_paras = [
                f"Validation prose segment {i}: " + txt[:340] for i in range(6)
            ]
            hay_base = (
                "Historical chronicles document maritime trade routes across coastal harbors "
                "and astronomical navigation instruments built during early voyages. "
            ) * 160
            haystack_paras = [
                f"Heldout haystack segment {i}: " + hay_base[:340] for i in range(6)
            ]
            return {
                "wt2_texts": wt2_eval_paras,
                "wt2_ids": tokenizer.encode("\n\n".join(wt2_eval_paras), add_special_tokens=False),
                "haystack": "\n\n".join(haystack_paras) + "\n\n" + hay_base,
                "haystack_texts": haystack_paras,
                "disjoint_haystack": True,
                "gsm8k": gsm,
                "arc": arc,
            }
        return {
            "wt2_texts": [txt[:400]] * 6,
            "wt2_ids": toks,
            "haystack": txt,
            "gsm8k": gsm,
            "arc": arc,
        }

    from datasets import load_dataset

    wt2_ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
    wt2_texts = [r["text"].strip() for r in wt2_ds if isinstance(r.get("text"), str) and len(r["text"].strip()) > 120]
    wt2_eval_texts = wt2_texts[:240]
    joined_wt2 = "\n\n".join(wt2_eval_texts)
    wt2_ids = tokenizer.encode(joined_wt2, add_special_tokens=False)
    if disjoint_haystack:
        assert len(wt2_texts) > 240, (
            f"disjoint_haystack=True requires len(wt2_texts) > 240, got {len(wt2_texts)}"
        )
        eval_set = set(wt2_eval_texts)
        haystack_texts = [t for t in wt2_texts[240:] if t not in eval_set]
        assert len(haystack_texts) > 0, (
            "disjoint_haystack=True produced 0 non-overlapping haystack paragraphs after wt2_texts[240:]"
        )
    else:
        # Legacy slice preserved when disjoint_haystack=False for exact rescore reproducibility
        haystack_texts = wt2_texts[40:] if len(wt2_texts) > 80 else wt2_texts
    haystack = "\n\n".join(haystack_texts)

    gsm_ds = load_dataset("openai/gsm8k", "main", split="test")
    gsm_items: list[tuple[str, str]] = []
    for i in range(min(int(n_gsm), len(gsm_ds))):
        q = str(gsm_ds[i]["question"]).strip()
        a = str(gsm_ds[i]["answer"]).strip()
        m = re.search(r"####\s*(-?\d[\d,\.]*)", a)
        if m:
            gsm_items.append((q, m.group(1).replace(",", "").strip()))

    arc_ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    arc_items: list[tuple[str, list[str], int]] = []
    label_map = {"A": 0, "B": 1, "C": 2, "D": 3, "1": 0, "2": 1, "3": 2, "4": 3}
    for row in arc_ds:
        texts = list(row["choices"]["text"])
        ak = str(row["answerKey"]).strip()
        if len(texts) == 4 and ak in label_map:
            arc_items.append((str(row["question"]).strip(), texts, label_map[ak]))
            if len(arc_items) >= int(n_arc):
                break

    return {
        "wt2_texts": wt2_texts,
        "wt2_ids": wt2_ids,
        "haystack": haystack,
        "haystack_texts": haystack_texts,
        "disjoint_haystack": bool(disjoint_haystack),
        "gsm8k": gsm_items,
        "arc": arc_items,
    }


@torch.no_grad()
def eval_heldout_ground_truth(
    model: nn.Module,
    tokenizer: Any,
    corpora: Mapping[str, Any],
    *,
    device: torch.device,
    n_pk: int = 32,
    dry: bool = False,
) -> dict[str, Any]:
    """Batched high-precision held-out ground truth: Real Passkey-2K + GSM8K + ARC-Challenge."""
    t0 = time.time()

    # 1. Held-Out Real WikiText-2 Prose Passkey-2K (batched)
    rng = random.Random(202011)
    haystack_text: str = corpora["haystack"]
    context_chars = 300 if dry else 8000
    pk_prompts: list[str] = []
    pk_keys: list[str] = []
    for i in range(int(n_pk)):
        passkey = f"{rng.randint(10000, 99999)}"
        pos_frac = (i + 0.5) / max(int(n_pk), 1)
        off = rng.randint(0, max(0, len(haystack_text) - context_chars - 1))
        chunk = haystack_text[off : off + context_chars]
        cut = int(len(chunk) * pos_frac)
        prompt = (
            "Read the document carefully and remember the hidden passkey.\n\n"
            + chunk[:cut]
            + f"\nIMPORTANT: The secret passkey is {passkey}.\n"
            + chunk[cut:]
            + "\n\nQuestion: What is the secret passkey mentioned in the document?\nAnswer: The secret passkey is "
        )
        pk_prompts.append(prompt)
        pk_keys.append(passkey)

    pk_gens = _batched_greedy_generate(
        model, tokenizer, pk_prompts, device=device, max_new_tokens=10, batch_size=2 if dry else 4
    )
    pk_acc = float(sum(1 for g, k in zip(pk_gens, pk_keys) if k in g) / max(len(pk_keys), 1))

    # 2. Held-Out Real GSM8K CoT (batched bs=16 on GPU, max_new_tokens=160)
    few_shot = (
        "Question: Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. "
        "How many clips did Natalia sell altogether in April and May?\n"
        "Answer: Natalia sold 48/2 = 24 clips in May. Altogether she sold 48 + 24 = 72 clips. #### 72\n\n"
    )
    gsm_items: list[tuple[str, str]] = list(corpora["gsm8k"])
    gsm_prompts = [few_shot + f"Question: {q}\nAnswer:" for q, _ in gsm_items]
    gsm_gens = _batched_greedy_generate(
        model, tokenizer, gsm_prompts, device=device,
        max_new_tokens=12 if dry else 160, batch_size=2 if dry else 16,
    )
    gsm_hits = 0
    for txt_raw, (_, gold) in zip(gsm_gens, gsm_items):
        txt = txt_raw.split("\nQuestion:")[0]
        m = re.search(r"####\s*(-?\d[\d,\.]*)", txt)
        if m:
            pred = m.group(1).replace(",", "").strip().rstrip(".")
        else:
            nums = re.findall(r"-?\d[\d,\.]*", txt)
            pred = nums[-1].replace(",", "").strip().rstrip(".") if nums else ""
        if pred == gold.replace(",", "").strip():
            gsm_hits += 1
    gsm_acc = float(gsm_hits / max(len(gsm_items), 1))

    # 3. Held-Out Real ARC-Challenge MCQ (batched forward pass)
    arc_items: list[tuple[str, list[str], int]] = list(corpora["arc"])
    letters = ["A", "B", "C", "D"]
    letter_tids = [tokenizer.encode(" " + l, add_special_tokens=False)[-1] for l in letters]
    arc_prompts = [
        f"Question: {q}\n" + "\n".join(f"{letters[i]}. {choices[i]}" for i in range(min(4, len(choices)))) + "\nAnswer:"
        for q, choices, _ in arc_items
    ]
    pad_id = _pad_token_id(tokenizer)
    arc_enc = [tokenizer.encode(p, add_special_tokens=True) for p in arc_prompts]
    arc_order = sorted(range(len(arc_enc)), key=lambda i: len(arc_enc[i]))
    arc_hits = 0
    arc_bs = 2 if dry else 16
    for b0 in range(0, len(arc_order), arc_bs):
        idxs = arc_order[b0 : b0 + arc_bs]
        seqs = [arc_enc[i] for i in idxs]
        max_len = max(len(s) for s in seqs)
        inp = torch.full((len(seqs), max_len), pad_id, dtype=torch.long, device=device)
        mask = torch.zeros((len(seqs), max_len), dtype=torch.long, device=device)
        for bi, s in enumerate(seqs):
            inp[bi, max_len - len(s) :] = torch.tensor(s, dtype=torch.long, device=device)
            mask[bi, max_len - len(s) :] = 1
        with _kivi_mask_ctx(mask):
            last_lg = model(input_ids=inp, attention_mask=mask, use_cache=False).logits[:, -1, :].float()
        for bi, orig_i in enumerate(idxs):
            _, choices, gold_idx = arc_items[orig_i]
            scores = [float(last_lg[bi, t].item()) for t in letter_tids[: len(choices)]]
            if int(np.argmax(scores)) == int(gold_idx):
                arc_hits += 1
    arc_acc = float(arc_hits / max(len(arc_items), 1))

    downstream_mean = float((pk_acc + gsm_acc + arc_acc) / 3.0)
    return {
        "n_passkey": int(n_pk),
        "n_gsm8k": len(gsm_items),
        "n_arc": len(arc_items),
        "heldout_passkey_2k_acc": pk_acc,
        "heldout_gsm8k_acc": gsm_acc,
        "heldout_arc_acc": arc_acc,
        "heldout_downstream_mean": downstream_mean,
        "elapsed_sec": round(time.time() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Built-In 5-Seed Variance Check (Does n_items=64 push M-CHI-v2 SD < 1.0?)
# ---------------------------------------------------------------------------

def run_5seed_mchi_v2_stability(
    out_dir: Path,
    *,
    anchor_model_key: str,
    device: torch.device,
    compute_dtype: torch.dtype,
    s3_sync_prefix: str | None,
    dry: bool,
) -> dict[str, Any]:
    """Built-in 5-seed variance check on BF16 + NF4 pair of one fresh held-out model."""
    print(f"\n================ [Exp 20B-Stability] 5-Seed M-CHI-v2 Variance Check ({anchor_model_key}) ================", flush=True)
    seeds = STABILITY_SEEDS[:3] if dry else STABILITY_SEEDS
    lags = (8, 16) if dry else (16, 64, 256, 512, 2048)
    n_seqs = 2 if dry else 8
    n_items = 4 if dry else 64
    n_rollouts = 4 if dry else 32
    bs = 2 if dry else 16

    pair_modes = (
        [("bf16_intact", "bf16_intact"), ("perturbed_w3", "w3a16_g128")]
        if dry
        else [("bf16_intact", "bf16_intact"), ("bnb_nf4", "bnb_nf4")]
    )
    results: dict[str, Any] = {}

    for label, mode in pair_modes:
        if dry:
            model, tok = make_dry_model(device, seed=20201)
            ctx = apply_exp20b_regime(model, mode)
        else:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            mspec = HELDOUT_MODELS[anchor_model_key]
            tok = AutoTokenizer.from_pretrained(mspec["repo_id"])
            if mode == "bf16_intact":
                model = AutoModelForCausalLM.from_pretrained(
                    mspec["repo_id"], dtype=compute_dtype, low_cpu_mem_usage=True, device_map={"": device}
                ).eval()
            else:
                model = _load_separate_quant_model(mspec, mode, device=device, compute_dtype=compute_dtype)
            ctx = contextlib.nullcontext()

        per_seed: list[dict[str, Any]] = []
        with ctx:
            for sd in seeds:
                s1 = run_mchi_v2_battery(
                    model, tok, device=device, audit_seed=int(sd),
                    lags=lags, n_seqs_per_lag=n_seqs, n_items_per_probe=n_items,
                    n_rollouts_p4=n_rollouts, batch_size=bs,
                )
                per_seed.append({
                    "audit_seed": int(sd),
                    "mchi_v2": float(s1["mchi_v2_100"]),
                    "chi_v2": float(s1["chi_v2_100"]),
                    "p1_margin": float(s1["induction_lag_margin"]["mean_signed_margin"]),
                    "p2_margin": float(s1["multihop_pointer_chasing"]["mean_cand_margin"]),
                    "p4_acc": float(s1["trace_termination_integrity"]["final_state_cand_acc"]),
                    "rep4": float(s1["trace_termination_integrity"]["greedy_rep4_loop_rate"]),
                    "elapsed_sec": float(s1["elapsed_sec"]),
                })

        vals = np.asarray([r["mchi_v2"] for r in per_seed], dtype=np.float64)
        sd_val = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        results[label] = {
            "model_key": anchor_model_key,
            "mode": mode,
            "seeds": [int(s) for s in seeds],
            "per_seed": per_seed,
            "mchi_v2_mean": float(np.mean(vals)),
            "mchi_v2_sd": sd_val,
            "passes_sd_lt_1_0": bool(sd_val < 1.0),
            "mean_elapsed_sec": float(np.mean([r["elapsed_sec"] for r in per_seed])),
        }
        print(
            f"  [5-Seed | {anchor_model_key:14s} | {label:14s}] M-CHI-v2 = {results[label]['mchi_v2_mean']:5.2f} "
            f"± {sd_val:.3f} (SD<1.0: {sd_val < 1.0}) | runtime={results[label]['mean_elapsed_sec']:.1f}s",
            flush=True,
        )
        del model
        _cleanup()

    k_b, k_q = pair_modes[0][0], pair_modes[1][0]
    dms = [
        results[k_q]["per_seed"][i]["mchi_v2"] - results[k_b]["per_seed"][i]["mchi_v2"]
        for i in range(len(seeds))
    ]
    gates = ["GREEN" if d >= -3.0 else ("YELLOW" if d >= -8.0 else "RED") for d in dms]
    dm_sd = float(np.std(dms, ddof=1)) if len(dms) > 1 else 0.0
    most_common_gate = max(set(gates), key=gates.count) if gates else "GREEN"
    out = {
        "schema_version": SCHEMA_VERSION,
        "anchor_model_key": anchor_model_key,
        "n_items_per_probe": int(n_items),
        "n_rollouts_p4": int(n_rollouts),
        "records": results,
        "paired_delta_mchi_v2_per_seed": [round(float(d), 2) for d in dms],
        "paired_delta_mchi_v2_mean": float(np.mean(dms)),
        "paired_delta_mchi_v2_sd": dm_sd,
        "gates_per_seed": gates,
        "gate_agreement_frac": float(gates.count(most_common_gate) / max(len(gates), 1)),
        "both_arms_sd_lt_1_0": bool(all(r["passes_sd_lt_1_0"] for r in results.values())),
    }
    atomic_write_json(out_dir / "stability_5seed.json", strip_non_json(out))
    sync_dir_to_s3(out_dir, s3_sync_prefix)
    return out


# ---------------------------------------------------------------------------
# Stratified Statistical Tribunal (Near-Baseline / Cliff / Ref-Avail / Ref-Free)
# ---------------------------------------------------------------------------

def _safe_corr_metrics(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    n = int(len(x))
    if n < 3 or float(np.std(x)) <= 1e-12 or float(np.std(y)) <= 1e-12:
        return {
            "n": n,
            "spearman_rho": 0.0,
            "spearman_p": 1.0,
            "kendall_tau": 0.0,
            "kendall_p": 1.0,
            "pearson_r": 0.0,
            "pearson_p": 1.0,
        }
    rho, p_rho = sp_stats.spearmanr(x, y)
    tau, p_tau = sp_stats.kendalltau(x, y)
    r_p, p_r = sp_stats.pearsonr(x, y)
    return {
        "n": n,
        "spearman_rho": 0.0 if np.isnan(rho) else float(rho),
        "spearman_p": 1.0 if np.isnan(p_rho) else float(p_rho),
        "kendall_tau": 0.0 if np.isnan(tau) else float(tau),
        "kendall_p": 1.0 if np.isnan(p_tau) else float(p_tau),
        "pearson_r": 0.0 if np.isnan(r_p) else float(r_p),
        "pearson_p": 1.0 if np.isnan(p_r) else float(p_r),
    }


def _safe_auroc(scores: np.ndarray, labels: np.ndarray) -> float | None:
    """Exact rank-based Mann-Whitney AUROC (None if single class)."""
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = sp_stats.rankdata(s)
    u = float(np.sum(ranks[y == 1]) - n_pos * (n_pos + 1) / 2.0)
    return float(u / float(n_pos * n_neg))


def _paired_bootstrap_delta_rho(
    x_a: np.ndarray,
    x_b: np.ndarray,
    y: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 202099,
) -> dict[str, float]:
    n = len(y)
    obs_a = _safe_corr_metrics(x_a, y)["spearman_rho"]
    obs_b = _safe_corr_metrics(x_b, y)["spearman_rho"]
    obs_diff = float(obs_a - obs_b)
    if n < 4:
        return {"delta_rho": obs_diff, "ci95_lo": obs_diff, "ci95_hi": obs_diff, "p_two_sided": 1.0}

    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_boot), n))

    def _batch_spearman(mat_x: np.ndarray, mat_y: np.ndarray) -> np.ndarray:
        rx = sp_stats.rankdata(mat_x, axis=1)
        ry = sp_stats.rankdata(mat_y, axis=1)
        rx -= rx.mean(axis=1, keepdims=True)
        ry -= ry.mean(axis=1, keepdims=True)
        denom = np.sqrt(np.sum(rx * rx, axis=1) * np.sum(ry * ry, axis=1))
        out = np.zeros(mat_x.shape[0], dtype=np.float64)
        valid = denom > 1e-12
        out[valid] = np.sum(rx[valid] * ry[valid], axis=1) / denom[valid]
        return out

    ya = y[idx]
    ra = _batch_spearman(x_a[idx], ya)
    rb = _batch_spearman(x_b[idx], ya)
    diffs = ra - rb
    lo, hi = float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))
    p_pos = float(np.mean(diffs <= 0.0))
    p_neg = float(np.mean(diffs >= 0.0))
    p_two = min(1.0, 2.0 * min(p_pos, p_neg))
    return {"delta_rho": obs_diff, "ci95_lo": lo, "ci95_hi": hi, "p_two_sided": p_two}


def _evaluate_diagnostic_panel(
    rows: Sequence[Mapping[str, Any]],
    *,
    diag_specs: Sequence[tuple[str, str]],
    target_key: str,
    primary_name: str,
    cliff_thresh_pp: float | None = 10.0,
) -> dict[str, Any]:
    y = np.asarray([float(r[target_key]) for r in rows], dtype=np.float64)
    metrics_by_diag: dict[str, Any] = {}
    arrays: dict[str, np.ndarray] = {}

    for d_name, r_key in diag_specs:
        x = np.asarray([float(r[r_key]) for r in rows], dtype=np.float64)
        arrays[d_name] = x
        m = _safe_corr_metrics(x, y)
        if cliff_thresh_pp is not None:
            m["auroc_cliff_10pp"] = _safe_auroc(x, (y >= 10.0).astype(np.int64))
            m["auroc_mod_5pp"] = _safe_auroc(x, (y >= 5.0).astype(np.int64))
        metrics_by_diag[d_name] = m

    paired_vs_primary: dict[str, Any] = {}
    if primary_name in arrays:
        x_p = arrays[primary_name]
        for d_name, _ in diag_specs:
            if d_name == primary_name:
                continue
            paired_vs_primary[f"{primary_name}_minus_{d_name}"] = _paired_bootstrap_delta_rho(
                x_p, arrays[d_name], y
            )

    return {
        "n_checkpoints": len(rows),
        "target_key": target_key,
        "diagnostics": metrics_by_diag,
        "paired_bootstrap_delta_rho": paired_vs_primary,
    }


def compute_stratified_analysis(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute all 4 mandatory stratified evaluations cleanly for `summary.json`."""
    valid = [r for r in records if not r.get("error")]
    pert = [r for r in valid if r.get("regime") != "bf16_intact" and "delta_downstream_drop_pp" in r]

    ref_avail_specs: tuple[tuple[str, str], ...] = (
        ("mchi_v2", "delta_mchi_v2_drop"),
        ("b1_wt2_ppl", "delta_log_wt2_ppl"),
        ("b2_token_kld", "token_kld"),
        ("b3_top1_flip", "top1_flip_rate"),
        ("b4_margin_shrinkage_1mc", "margin_shrinkage_1_minus_c"),
        ("b4_margin_drop_dm", "mean_margin_drop"),
        ("b5_ruler_lite", "delta_ruler_lite_drop"),
    )
    ref_free_specs: tuple[tuple[str, str], ...] = (
        ("mchi_v2", "mchi_v2"),
        ("b5_ruler_lite", "ruler_lite_score_100"),
        ("b1_neg_log_wt2_ppl", "neg_log_wt2_ppl"),
    )

    # (a) Near-Baseline Silent Zone: DeltaDown <= 5pp OR PPL <= 1.25x (plus clean sub-slices!)
    stratum_near_baseline_union = [
        r for r in pert if float(r["delta_downstream_drop_pp"]) <= 5.0 or float(r["ppl_ratio"]) <= 1.25
    ]
    stratum_ppl_blind = [r for r in pert if float(r["ppl_ratio"]) <= 1.25]
    stratum_mild_5pp = [r for r in pert if float(r["delta_downstream_drop_pp"]) <= 5.0]

    # (b) Cliff Zone: DeltaDown >= 10pp + explicit silent-cliff enumeration (DeltaDown >= 10pp & PPL <= 1.25x)
    stratum_cliff = [r for r in pert if float(r["delta_downstream_drop_pp"]) >= 10.0]
    silent_cliffs = [
        {
            "model_key": r["model_key"],
            "regime": r["regime"],
            "delta_downstream_drop_pp": round(float(r["delta_downstream_drop_pp"]), 2),
            "ppl_ratio": round(float(r["ppl_ratio"]), 4),
            "delta_mchi_v2_drop": round(float(r["delta_mchi_v2_drop"]), 2),
            "token_kld": round(float(r["token_kld"]), 5),
            "top1_flip_rate": round(float(r["top1_flip_rate"]), 4),
            "margin_shrinkage_1_minus_c": round(float(r["margin_shrinkage_1_minus_c"]), 4),
            "delta_ruler_lite_drop": round(float(r["delta_ruler_lite_drop"]), 2),
        }
        for r in stratum_cliff
        if float(r["ppl_ratio"]) <= 1.25
    ]

    # (c) Reference-Available (all 6 diagnostics)
    reference_available = {
        "all_perturbed": _evaluate_diagnostic_panel(
            pert, diag_specs=ref_avail_specs, target_key="delta_downstream_drop_pp", primary_name="mchi_v2"
        ),
        "near_baseline_silent_zone": _evaluate_diagnostic_panel(
            stratum_near_baseline_union,
            diag_specs=ref_avail_specs,
            target_key="delta_downstream_drop_pp",
            primary_name="mchi_v2",
        ),
        "ppl_blind_silent_zone_le_1p25x": _evaluate_diagnostic_panel(
            stratum_ppl_blind,
            diag_specs=ref_avail_specs,
            target_key="delta_downstream_drop_pp",
            primary_name="mchi_v2",
        ),
        "mild_down_le_5pp": _evaluate_diagnostic_panel(
            stratum_mild_5pp,
            diag_specs=ref_avail_specs,
            target_key="delta_downstream_drop_pp",
            primary_name="mchi_v2",
        ),
        "cliff_zone_ge_10pp": _evaluate_diagnostic_panel(
            stratum_cliff,
            diag_specs=ref_avail_specs,
            target_key="delta_downstream_drop_pp",
            primary_name="mchi_v2",
            cliff_thresh_pp=None,
        ),
    }

    # (d) Reference-Free / Cross-Model (ONLY M-CHI-v2, RULER-lite, WT2-PPL across all checkpoints!)
    rf_rows = [
        {**r, "neg_log_wt2_ppl": -float(r["log_wt2_ppl"])}
        for r in valid
        if "mchi_v2" in r and "ruler_lite_score_100" in r and "log_wt2_ppl" in r and "heldout_downstream_mean" in r
    ]
    bf16_rows = [r for r in rf_rows if r.get("regime") == "bf16_intact"]
    reference_free_cross_model = {
        "note": "B2 (Token-KLD), B3 (Top-1 Flip Rate), and B4 (Decision-Margin Shrinkage) are N/A in the reference-free cross-model setting because they require a matched-tokenizer BF16 parent.",
        "unavailable_baselines": ["b2_token_kld", "b3_top1_flip", "b4_margin_shrinkage_1mc"],
        "all_checkpoints_pooled": _evaluate_diagnostic_panel(
            rf_rows,
            diag_specs=ref_free_specs,
            target_key="heldout_downstream_mean",
            primary_name="mchi_v2",
            cliff_thresh_pp=None,
        ),
        "bf16_cross_architecture_only": _evaluate_diagnostic_panel(
            bf16_rows,
            diag_specs=ref_free_specs,
            target_key="heldout_downstream_mean",
            primary_name="mchi_v2",
            cliff_thresh_pp=None,
        ),
    }

    # Per-model breakdown (eliminates cross-model Simpson's paradox)
    per_model: dict[str, Any] = {}
    for mk in sorted({str(r["model_key"]) for r in pert}):
        sub = [r for r in pert if str(r["model_key"]) == mk]
        per_model[mk] = _evaluate_diagnostic_panel(
            sub, diag_specs=ref_avail_specs, target_key="delta_downstream_drop_pp", primary_name="mchi_v2"
        )

    # Equal-runtime summary
    def _mean_rt(key: str) -> float:
        vals = [float(r[key]) for r in valid if key in r and r[key] is not None]
        return round(float(np.mean(vals)), 2) if vals else 0.0

    runtime_summary = {
        "mchi_v2_mean_sec": _mean_rt("mchi_v2_elapsed_sec"),
        "wt2_b1_b2_b3_b4_shared_pass_mean_sec": _mean_rt("wt2_suite_elapsed_sec"),
        "ruler_lite_b5_mean_sec": _mean_rt("ruler_lite_elapsed_sec"),
        "heldout_ground_truth_mean_sec": _mean_rt("heldout_elapsed_sec"),
    }

    return {
        "n_valid_checkpoints": len(valid),
        "n_perturbed_checkpoints": len(pert),
        "n_near_baseline_silent_zone": len(stratum_near_baseline_union),
        "n_ppl_blind_silent_zone": len(stratum_ppl_blind),
        "n_cliff_zone": len(stratum_cliff),
        "silent_cliff_cases": silent_cliffs,
        "reference_available": reference_available,
        "reference_free_cross_model": reference_free_cross_model,
        "per_model_breakdown": per_model,
        "runtime_summary": runtime_summary,
    }


def render_summary_markdown(summary: Mapping[str, Any]) -> str:
    st = summary["stratified_analysis"]
    ra_all = st["reference_available"]["all_perturbed"]["diagnostics"]
    ra_sil = st["reference_available"]["ppl_blind_silent_zone_le_1p25x"]["diagnostics"]
    ra_near = st["reference_available"]["near_baseline_silent_zone"]["diagnostics"]
    ra_cliff = st["reference_available"]["cliff_zone_ge_10pp"]["diagnostics"]
    rf_all = st["reference_free_cross_model"]["all_checkpoints_pooled"]["diagnostics"]
    rt = st["runtime_summary"]

    lines = [
        "# Exp 20B — Track B Equal-Runtime SOTA Head-to-Head Tribunal",
        f"- Models: `{summary['models']}` | Valid checkpoints: `{st['n_valid_checkpoints']}` (perturbed: `{st['n_perturbed_checkpoints']}`)",
        f"- Mean diagnostic runtimes: `M-CHI-v2={rt['mchi_v2_mean_sec']}s` | `WT2 B1–B4 pass={rt['wt2_b1_b2_b3_b4_shared_pass_mean_sec']}s` | `RULER-lite B5={rt['ruler_lite_b5_mean_sec']}s`",
        "",
        "## Reference-Available Head-to-Head (Spearman ρ vs ΔDownstream)",
        "| Diagnostic | All Perturbed (n=%d) | Silent PPL≤1.25x (n=%d) | Near-Base Union (n=%d) | Cliff ≥10pp (n=%d) | AUROC Cliff |"
        % (
            st["n_perturbed_checkpoints"],
            st["n_ppl_blind_silent_zone"],
            st["n_near_baseline_silent_zone"],
            st["n_cliff_zone"],
        ),
        "|---|---:|---:|---:|---:|---:|",
    ]
    for dkey in ("mchi_v2", "b1_wt2_ppl", "b2_token_kld", "b3_top1_flip", "b4_margin_shrinkage_1mc", "b4_margin_drop_dm", "b5_ruler_lite"):
        auroc = ra_all[dkey].get("auroc_cliff_10pp")
        auroc_s = f"{auroc:.3f}" if auroc is not None else "—"
        lines.append(
            f"| `{dkey}` | `{ra_all[dkey]['spearman_rho']:+.3f}` | `{ra_sil[dkey]['spearman_rho']:+.3f}` | "
            f"`{ra_near[dkey]['spearman_rho']:+.3f}` | `{ra_cliff[dkey]['spearman_rho']:+.3f}` | `{auroc_s}` |"
        )

    lines += [
        "",
        "## Reference-Free Cross-Model Ranking (Spearman ρ vs Raw Downstream Mean)",
        "| Diagnostic | All Checkpoints Pooled (n=%d) | Ref-Free? |" % st["reference_free_cross_model"]["all_checkpoints_pooled"]["n_checkpoints"],
        "|---|---:|:---:|",
    ]
    for dkey in ("mchi_v2", "b5_ruler_lite", "b1_neg_log_wt2_ppl"):
        lines.append(f"| `{dkey}` | `{rf_all[dkey]['spearman_rho']:+.3f}` | YES |")
    for dkey in ("b2_token_kld", "b3_top1_flip", "b4_margin_shrinkage_1mc"):
        lines.append(f"| `{dkey}` | `N/A (matched parent required)` | NO |")

    if summary.get("stability_5seed"):
        sb = summary["stability_5seed"]
        lines += ["", f"## 5-Seed M-CHI-v2 Stability ({sb['anchor_model_key']})"]
        for lbl, rec in sb["records"].items():
            lines.append(
                f"- `{lbl}`: `M-CHI-v2 = {rec['mchi_v2_mean']:.2f} ± {rec['mchi_v2_sd']:.3f}` (SD<1.0: `{rec['passes_sd_lt_1_0']}`, runtime=`{rec['mean_elapsed_sec']:.1f}s`)"
            )
        lines.append(
            f"- Paired ΔM-CHI-v2: `{sb['paired_delta_mchi_v2_mean']:+.2f} ± {sb['paired_delta_mchi_v2_sd']:.3f}` | gates=`{sb['gates_per_seed']}`"
        )
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Main Runner Orchestration
# ---------------------------------------------------------------------------

def _evaluate_single_checkpoint(
    model: nn.Module,
    tokenizer: Any,
    *,
    model_key: str,
    repo_id: str,
    arch_family: str,
    regime: str,
    ref_cache: Mapping[str, Any],
    corpora: Mapping[str, Any],
    parent_rec: Mapping[str, Any] | None,
    device: torch.device,
    n_pk: int,
    dry: bool,
) -> dict[str, Any]:
    t0 = time.time()
    mchi_out = run_mchi_v2_battery(
        model, tokenizer, device=device, audit_seed=20261230,
        lags=(8, 16) if dry else (16, 64, 256, 512, 2048),
        n_seqs_per_lag=2 if dry else 8,
        n_items_per_probe=4 if dry else 64,
        n_rollouts_p4=4 if dry else 32,
        batch_size=2 if dry else 16,
    )
    wt2_out = eval_wt2_diagnostic_suite(model, ref_cache, device=device)
    ruler_out = eval_ruler_lite(model, tokenizer, device=device, seed=20262020, dry=dry)
    gt_out = eval_heldout_ground_truth(model, tokenizer, corpora, device=device, n_pk=n_pk, dry=dry)

    rec: dict[str, Any] = {
        "model_key": model_key,
        "repo_id": repo_id,
        "arch_family": arch_family,
        "regime": regime,
        # Diagnostic 0: Frozen M-CHI-v2
        "mchi_v2": float(mchi_out["mchi_v2_100"]),
        "chi_v2": float(mchi_out["chi_v2_100"]),
        "mchi_v2_elapsed_sec": float(mchi_out["elapsed_sec"]),
        "mchi_v2_detail": mchi_out,
        # Baselines B1..B4 (WT2 shared single pass)
        "wt2_ppl": float(wt2_out["wt2_ppl"]),
        "log_wt2_ppl": float(wt2_out["log_wt2_ppl"]),
        "ppl_ratio": float(wt2_out["ppl_ratio"]),
        "delta_log_wt2_ppl": float(wt2_out["delta_log_wt2_ppl"]),
        "token_kld": float(wt2_out["token_kld"]),
        "token_kld_p95": float(wt2_out["token_kld_p95"]),
        "token_kld_max": float(wt2_out["token_kld_max"]),
        "top1_flip_rate": float(wt2_out["top1_flip_rate"]),
        "margin_slope_c": float(wt2_out["margin_slope_c"]),
        "margin_intercept_b": float(wt2_out["margin_intercept_b"]),
        "margin_shrinkage_1_minus_c": float(wt2_out["margin_shrinkage_1_minus_c"]),
        "mean_margin_ref": float(wt2_out["mean_margin_ref"]),
        "mean_margin_cand": float(wt2_out["mean_margin_cand"]),
        "mean_margin_drop": float(wt2_out["mean_margin_drop"]),
        "margin_r2": float(wt2_out["margin_r2"]),
        "pairwise_top2_flip_rate": float(wt2_out["pairwise_top2_flip_rate"]),
        "wt2_suite_elapsed_sec": float(wt2_out["elapsed_sec"]),
        # Baseline B5: Equal-Runtime RULER-lite
        "ruler_lite_score_100": float(ruler_out["ruler_lite_score_100"]),
        "ruler_mk_niah_acc": float(ruler_out["mk_niah_acc"]),
        "ruler_vt_acc": float(ruler_out["vt_acc"]),
        "ruler_lite_elapsed_sec": float(ruler_out["elapsed_sec"]),
        "ruler_lite_detail": ruler_out,
        # Held-Out Ground Truth
        "n_passkey": int(gt_out["n_passkey"]),
        "n_gsm8k": int(gt_out["n_gsm8k"]),
        "n_arc": int(gt_out["n_arc"]),
        "heldout_passkey_2k_acc": float(gt_out["heldout_passkey_2k_acc"]),
        "heldout_gsm8k_acc": float(gt_out["heldout_gsm8k_acc"]),
        "heldout_arc_acc": float(gt_out["heldout_arc_acc"]),
        "heldout_downstream_mean": float(gt_out["heldout_downstream_mean"]),
        "heldout_elapsed_sec": float(gt_out["elapsed_sec"]),
        "total_elapsed_sec": round(time.time() - t0, 2),
    }

    ref_r = rec if parent_rec is None else parent_rec
    rec["delta_mchi_v2_drop"] = float(ref_r["mchi_v2"] - rec["mchi_v2"])
    rec["delta_ruler_lite_drop"] = float(ref_r["ruler_lite_score_100"] - rec["ruler_lite_score_100"])
    rec["delta_downstream_drop_pp"] = float(100.0 * (ref_r["heldout_downstream_mean"] - rec["heldout_downstream_mean"]))
    dm = -rec["delta_mchi_v2_drop"]
    rec["mchi_v2_gate"] = "GREEN" if dm >= -3.0 else ("YELLOW" if dm >= -8.0 else "RED")
    return rec


def run_exp20b_tribunal(
    out_dir: Path,
    *,
    models: Sequence[str],
    regimes: Sequence[str],
    n_gsm: int,
    n_arc: int,
    n_pk: int,
    device: torch.device,
    compute_dtype: torch.dtype,
    s3_sync_prefix: str | None,
    skip_stability: bool,
    resume: bool,
    dry: bool,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    models_to_run = ["dry_heldout_a", "dry_heldout_b"] if dry else list(models)
    regimes_to_run = (
        ["bf16_intact", "kivi_kv_q2", "w4a4_blk32", "w3a16_g128", "shortgpt_25"]
        if dry
        else list(regimes)
    )
    if "bf16_intact" not in regimes_to_run:
        regimes_to_run = ["bf16_intact"] + list(regimes_to_run)

    n_gsm_eff = min(4, int(n_gsm)) if dry else int(n_gsm)
    n_arc_eff = min(4, int(n_arc)) if dry else int(n_arc)
    n_pk_eff = min(2, int(n_pk)) if dry else int(n_pk)

    all_records: list[dict[str, Any]] = []

    for m_idx, mkey in enumerate(models_to_run):
        if dry:
            model, tok = make_dry_model(device, seed=20201 + m_idx * 17)
            repo_id = f"dry://{mkey}"
            arch_family = f"dry_arch_{m_idx}"
            mspec: dict[str, Any] = {"repo_id": repo_id, "fp8_repo_id": None, "arch_family": arch_family}
        else:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            mspec = HELDOUT_MODELS[mkey]
            repo_id = str(mspec["repo_id"])
            arch_family = str(mspec["arch_family"])
            tok = AutoTokenizer.from_pretrained(repo_id)
            model = AutoModelForCausalLM.from_pretrained(
                repo_id, dtype=compute_dtype, low_cpu_mem_usage=True, device_map={"": device}
            ).eval()

        print(f"\n================ [Exp 20B] Held-Out Model: {mkey} ({repo_id}) ================", flush=True)
        corpora = _load_exp20b_corpora(tok, n_gsm=n_gsm_eff, n_arc=n_arc_eff, dry=dry)
        shortgpt_order = compute_shortgpt_layer_order(model, tok, corpora["wt2_texts"], device=device)
        ref_cache = build_wt2_reference_cache(
            model, corpora["wt2_ids"], device=device,
            chunk_len=32 if dry else 512, n_chunks=2 if dry else 16,
        )
        print(
            f"  [Ref Cache] WT2 ref_ppl={ref_cache['ref_ppl']:.3f} across {ref_cache['n_tokens']} tokens "
            f"({ref_cache['cache_build_sec']}s) | ShortGPT[:6]={shortgpt_order[:6]}",
            flush=True,
        )

        # Split regimes: run all in-place regimes while BF16 model is resident, then free BF16 and run separate-load quants!
        inplace_list = [r for r in regimes_to_run if r in INPLACE_REGIMES]
        separate_list = [r for r in regimes_to_run if r in SEPARATE_LOAD_REGIMES]
        parent_rec: dict[str, Any] | None = None

        for reg in inplace_list:
            ckpt_path = out_dir / f"ckpt_{mkey}__{reg}.json"
            if resume and ckpt_path.exists():
                rec = json.loads(ckpt_path.read_text())
                if reg == "bf16_intact":
                    parent_rec = rec
                all_records.append(rec)
                print(f"  [RESUME] Loaded {ckpt_path.name}", flush=True)
                continue

            try:
                with apply_exp20b_regime(model, reg, shortgpt_order=shortgpt_order):
                    rec = _evaluate_single_checkpoint(
                        model, tok,
                        model_key=mkey, repo_id=repo_id, arch_family=arch_family, regime=reg,
                        ref_cache=ref_cache, corpora=corpora, parent_rec=parent_rec,
                        device=device, n_pk=n_pk_eff, dry=dry,
                    )
                clean_rec = strip_non_json(rec)
            except Exception as exc:
                err_rec = {
                    "model_key": mkey,
                    "repo_id": repo_id,
                    "arch_family": arch_family,
                    "regime": reg,
                    "error": f"{type(exc).__name__}: {exc}",
                }
                all_records.append(err_rec)
                atomic_write_json(ckpt_path, strip_non_json(err_rec))
                sync_dir_to_s3(out_dir, s3_sync_prefix)
                print(f"  [{mkey:14s} | {reg:18s}] EVAL_ERROR: {type(exc).__name__}: {exc}", flush=True)
                _cleanup()
                continue
            if reg == "bf16_intact":
                parent_rec = rec
            all_records.append(rec)
            atomic_write_json(ckpt_path, clean_rec)
            sync_dir_to_s3(out_dir, s3_sync_prefix)
            print(
                f"  [{mkey:14s} | {reg:18s}] M-CHI2={rec['mchi_v2']:5.1f} (Δ={-rec['delta_mchi_v2_drop']:+5.1f} {rec['mchi_v2_gate']:6s}) | "
                f"PPL={rec['wt2_ppl']:6.2f} ({rec['ppl_ratio']:.2f}x) KLD={rec['token_kld']:.4f} Flip={100*rec['top1_flip_rate']:4.1f}% "
                f"1-c={rec['margin_shrinkage_1_minus_c']:+.3f} RULER={rec['ruler_lite_score_100']:5.1f} | "
                f"Down={100*rec['heldout_downstream_mean']:5.1f}% (Δ={-rec['delta_downstream_drop_pp']:+5.1f}pp) [{rec['total_elapsed_sec']:.0f}s]",
                flush=True,
            )

        # Free BF16 weights from VRAM while keeping CPU ref_cache for B2/B3/B4 on real fused quant checkpoints!
        del model
        _cleanup()

        if not dry:
            for reg in separate_list:
                if reg == "hf_fp8_official" and not mspec.get("fp8_repo_id"):
                    continue
                ckpt_path = out_dir / f"ckpt_{mkey}__{reg}.json"
                if resume and ckpt_path.exists():
                    rec = json.loads(ckpt_path.read_text())
                    all_records.append(rec)
                    print(f"  [RESUME] Loaded {ckpt_path.name}", flush=True)
                    continue
                try:
                    qmodel = _load_separate_quant_model(mspec, reg, device=device, compute_dtype=compute_dtype)
                except Exception as exc:
                    err_rec = {
                        "model_key": mkey,
                        "repo_id": mspec.get("fp8_repo_id") if reg == "hf_fp8_official" else repo_id,
                        "arch_family": arch_family,
                        "regime": reg,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                    all_records.append(err_rec)
                    atomic_write_json(ckpt_path, strip_non_json(err_rec))
                    sync_dir_to_s3(out_dir, s3_sync_prefix)
                    print(f"  [{mkey:14s} | {reg:18s}] LOAD_ERROR: {type(exc).__name__}: {exc}", flush=True)
                    _cleanup()
                    continue

                try:
                    rec = _evaluate_single_checkpoint(
                        qmodel, tok,
                        model_key=mkey,
                        repo_id=str(mspec["fp8_repo_id"]) if reg == "hf_fp8_official" else repo_id,
                        arch_family=arch_family,
                        regime=reg,
                        ref_cache=ref_cache,
                        corpora=corpora,
                        parent_rec=parent_rec,
                        device=device,
                        n_pk=n_pk_eff,
                        dry=dry,
                    )
                    clean_rec = strip_non_json(rec)
                except Exception as exc:
                    err_rec = {
                        "model_key": mkey,
                        "repo_id": str(mspec["fp8_repo_id"]) if reg == "hf_fp8_official" else repo_id,
                        "arch_family": arch_family,
                        "regime": reg,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                    all_records.append(err_rec)
                    atomic_write_json(ckpt_path, strip_non_json(err_rec))
                    sync_dir_to_s3(out_dir, s3_sync_prefix)
                    print(f"  [{mkey:14s} | {reg:18s}] EVAL_ERROR: {type(exc).__name__}: {exc}", flush=True)
                    del qmodel
                    _cleanup()
                    continue
                all_records.append(rec)
                atomic_write_json(ckpt_path, clean_rec)
                sync_dir_to_s3(out_dir, s3_sync_prefix)
                print(
                    f"  [{mkey:14s} | {reg:18s}] M-CHI2={rec['mchi_v2']:5.1f} (Δ={-rec['delta_mchi_v2_drop']:+5.1f} {rec['mchi_v2_gate']:6s}) | "
                    f"PPL={rec['wt2_ppl']:6.2f} ({rec['ppl_ratio']:.2f}x) KLD={rec['token_kld']:.4f} Flip={100*rec['top1_flip_rate']:4.1f}% "
                    f"1-c={rec['margin_shrinkage_1_minus_c']:+.3f} RULER={rec['ruler_lite_score_100']:5.1f} | "
                    f"Down={100*rec['heldout_downstream_mean']:5.1f}% (Δ={-rec['delta_downstream_drop_pp']:+5.1f}pp) [{rec['total_elapsed_sec']:.0f}s]",
                    flush=True,
                )
                del qmodel
                _cleanup()

        # Free CPU reference cache before moving to next held-out architecture
        del ref_cache
        _cleanup()

    stability_out: dict[str, Any] | None = None
    if not skip_stability:
        stability_out = run_5seed_mchi_v2_stability(
            out_dir,
            anchor_model_key=models_to_run[0],
            device=device,
            compute_dtype=compute_dtype,
            s3_sync_prefix=s3_sync_prefix,
            dry=dry,
        )

    stratified = compute_stratified_analysis(all_records)
    summary: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "experiment": "exp20b_track_b_sota_head_to_head",
        "dry": bool(dry),
        "models": list(models_to_run),
        "regimes": list(regimes_to_run),
        "eval_counts": {"n_gsm": n_gsm_eff, "n_arc": n_arc_eff, "n_pk": n_pk_eff},
        "mchi_v2_frozen_config": {
            "weights": [0.35, 0.35, 0.30],
            "margin_sigmoid_scale": -0.5,
            "lags": [8, 16] if dry else [16, 64, 256, 512, 2048],
            "n_seqs_per_lag": 2 if dry else 8,
            "n_items_per_probe": 4 if dry else 64,
            "n_rollouts_p4": 4 if dry else 32,
        },
        "stability_5seed": stability_out,
        "stratified_analysis": stratified,
        "records": all_records,
    }
    atomic_write_json(out_dir / "summary.json", strip_non_json(summary))
    (out_dir / "summary.md").write_text(render_summary_markdown(summary))
    sync_dir_to_s3(out_dir, s3_sync_prefix)
    print(f"\n[Exp 20B DONE] Saved summary.json & summary.md to {out_dir}", flush=True)
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Exp 20B — Track B Equal-Runtime SOTA Head-to-Head Tribunal")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--models", type=str, default=",".join(DEFAULT_MODELS))
    ap.add_argument("--regimes", type=str, default=",".join(DEFAULT_REGIMES))
    ap.add_argument("--n-gsm", type=int, default=128)
    ap.add_argument("--n-arc", type=int, default=128)
    ap.add_argument("--n-pk", type=int, default=32)
    ap.add_argument("--fast-zoo", action="store_true", help="Curated 2-model subset at n=256/256/64 precision")
    ap.add_argument("--skip-stability", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--dtype", type=str, default="bfloat16")
    ap.add_argument("--s3-sync-prefix", type=str, default=None)
    ap.add_argument("--dry", action="store_true")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    device = _resolve_device(args.device)
    compute_dtype = _resolve_dtype(args.dtype, device, bool(args.dry))

    if args.fast_zoo:
        models = list(FAST_ZOO_MODELS)
        regimes = list(FAST_ZOO_REGIMES)
        n_gsm = max(256, int(args.n_gsm))
        n_arc = max(256, int(args.n_arc))
        n_pk = max(64, int(args.n_pk))
    else:
        models = [m.strip() for m in args.models.split(",") if m.strip()]
        regimes = [r.strip() for r in args.regimes.split(",") if r.strip()]
        n_gsm, n_arc, n_pk = int(args.n_gsm), int(args.n_arc), int(args.n_pk)

    run_exp20b_tribunal(
        args.out_dir,
        models=models,
        regimes=regimes,
        n_gsm=n_gsm,
        n_arc=n_arc,
        n_pk=n_pk,
        device=device,
        compute_dtype=compute_dtype,
        s3_sync_prefix=args.s3_sync_prefix,
        skip_stability=bool(args.skip_stability),
        resume=bool(args.resume),
        dry=bool(args.dry),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
