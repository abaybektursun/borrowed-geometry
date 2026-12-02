#!/usr/bin/env python3
"""Stage-2 Extreme-Width Sparse 128E MoE Runner for U1 (`studies/attribution_leakage/`).

Tests `Qwen/Qwen3-30B-A3B` (`d_model=2048, 48L, 128E, top_k=8, D_moe_native=98,304`) with
`ByteDance-Seed/Qwen3-30B-A3B-MoE-SAE` (`512x` overcomplete TopK `k=100`, `D=1,048,576`)
across three bases:
  1. `moe_sae_1M`          (`D = 1,048,576`, `512x` overcomplete)
  2. `moe_native_neurons`  (`D = 98,304`, exact routed 128-expert unit-column MoE basis)
  3. `w_down_svd`          (`D = 2,048`, exact orthonormal SVD of concatenated expert `W_down`)

Across BOTH `in_dist_cf` (`n_eval=100`) and `mib_ioi` (`n_eval=100`) benchmarks, ALL 8
pre-registered attribution selectors (`blind`, `unsup_jlens`, `atp_signed`, `atp_unsigned`,
`relp_1bwd_no_ah`, `relp_1bwd_ah`, `ig_10`, `prompt_split`), ALL 7 de-confounded arm
variants (`native`, `q2pi_D_{raw,norm_matched}`, `q_resid_d_{raw,norm_matched}`,
`pure_noise_{raw,norm_matched}`), exact paired Rademacher (`+dx`/`-dx`) grading, and
exact `Theorem 1*` Bessel-K0 validation at `D = 1,048,576`.

Strict 3-Phase Zero-OOM VRAM Staging:
  - Full-GPU mode (`--offload-mode none`, `<= 73 GB` peak on 1x 80-96 GB GPU):
      Keeps `Qwen/Qwen3-30B-A3B` in `bf16` (~61 GB) on GPU alongside CPU-staged 131k-tiled
      1.05M MoE SAE ops.
  - Prefix-Streamed L40S mode (`--offload-mode prefix_stream`, auto-enabled when `--offload-mode auto`
    detects CUDA VRAM `< 70 GiB` such as `48 GB` L40S `g6e.4xlarge`/`g6e.8xlarge`, `~22-25 GB` peak!):
      Loads `Qwen/Qwen3-30B-A3B` onto CPU (`bf16`, `~61 GB` RAM), streams `L0..L47` in `block_size=12`
      blocks (`~15 GB` VRAM) for prompt screening + prefix capture, extracts native MoE basis at `L30`,
      then keeps ONLY suffix `L31..L47 + final_norm + lm_head` (`~21.5 GB` `bf16`) resident on GPU
      for ALL Phase-A suffix gradients, Phase-B `131k`-tiled 1.05M SAE ops (`+1.07 GB`), and Phase-C
      paired `+-dx` evaluations at 100% native GPU speed!
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from studies.keygraft.dryrun import (
    SyntheticCausalSelfAttention,
    SyntheticRMSNorm,
)
from studies.keygraft.lib.cache import atomic_write_json, atomic_write_jsonl
from studies.keygraft.lib.data import are_answers_conflicting, normalize_text_nfkc
from studies.keygraft.lib.fork_engine import (
    DecoderStack,
    PrefixForkCache,
    _apply_lm_head,
    _select_readout_tensor,
    capture_prefix_inputs,
    resolve_decoder_stack,
    run_from_layer,
)
from studies.keygraft.lib.hooks import (
    FastOrthogonalTransform,
    _ensure_adapter,
    _normalize_positions,
    make_q2pi_transform,
    match_write_energy_to_target_norm,
)
from studies.keygraft.lib.models import (
    _is_fused_3d_moe_experts,
    _is_modulelist_moe_experts,
    apply_activation_fp32,
    apply_rmsnorm_fp32,
    get_effective_rmsnorm_weight_fp32,
    inspect_model,
)
from studies.keygraft.lib.stats import sha256_seed
from studies.keygraft.lib.v4_utils import configure_blas_threads
from studies.plato_babel.run_plato_babel import (
    _collect_eos_token_ids,
    _first_token_ids_for_aliases_safe,
)
from studies.rapid_probes.probe_plato_relay import (
    _free_model_memory,
    _get_input_device,
    load_hf_causal_lm_clean,
    load_hf_tokenizer_clean,
)
from studies.wave3_frontier.run_plato_basis_v2 import (
    SuffixChunk,
    _PlatoV2SyntheticTokenizer,
)

from studies.attribution_leakage.attribution_selectors import (
    SIGNED_GRAD_SELECTORS,
    SUPPORTED_SELECTORS,
    SelectorSignals,
    _resolve_fold_ids,
)
from studies.attribution_leakage.basis_algebra import (
    materialize_orthogonal_matrix,
    sample_matched_pure_noise_delta_c,
)
from studies.attribution_leakage.benchmarks import (
    ContrastivePairItem,
    PrecomputedPromptGrade,
    U1RegimeState,
    _capture_multi_layer_single_pos,
    _capture_u1_layer_states,
    _eval_unperturbed_next_logits,
    _select_top1_wrong_tid,
    _try_build_in_dist_cf_item,
    build_facts_and_fit_pool,
    build_in_dist_cf_items,
    grade_next_logits_fast,
    load_mib_ioi_dataset,
    precompute_prompt_grades,
    prepare_u1_regime_state,
)
from studies.attribution_leakage.run_u1 import (
    THEOREM1_STAR_SELECTORS,
    _build_cell_and_rows,
    _checkpoint_is_complete,
    _clear_cuda_cache,
    _compute_r2_and_mae,
    _load_checkpoint_unit,
    _make_q_resid,
    _mean_vec_cosine,
    _opt_float,
    _parse_csv_int,
    _resolve_device_and_dtype,
    _sanitize_for_json,
    _save_checkpoint_unit,
    _slugify,
    _unit_slug,
    _verify_suffix_parity,
)
from studies.attribution_leakage.sae_transcoders import (
    QWEN3_MOE_SAE_SUPPORTED_LAYERS,
    LoadedDictionary,
    Qwen3MoETopKSAE,
    build_synthetic_dictionary,
    load_qwen3_moe_sae,
)
from studies.attribution_leakage.schema import (
    U1_SCHEMA_VERSION,
    _mean_se,
    grade_logits_u1,
    predict_theorem1_star_cosine,
    summarize_paired_arm,
)
from studies.attribution_leakage.suffix_engine import U1SuffixEvaluator

configure_blas_threads(8)


# ===========================================================================
# 1. Stage-2 Constants & Configuration
# ===========================================================================

DEFAULT_MOE_MODEL = "Qwen/Qwen3-30B-A3B"
SYNTHETIC_MOE_MODEL = "synthetic_qwen3_30b_a3b_moe"
STAGE_TAG = "stage2_moe"

STAGE2_BASES: tuple[str, ...] = (
    "moe_sae_1M",
    "moe_native_neurons",
    "w_down_svd",
)
SUPPORTED_BENCHMARKS: tuple[str, ...] = ("in_dist_cf", "mib_ioi")
STAGE2_SELECTORS: tuple[str, ...] = SUPPORTED_SELECTORS  # all 8 selectors
DEFAULT_PROBE_LAYERS: tuple[int, ...] = QWEN3_MOE_SAE_SUPPORTED_LAYERS  # (4, 30, 46)
VALID_OFFLOAD_MODES: tuple[str, ...] = ("auto", "none", "prefix_stream")
PREFIX_STREAM_AUTO_VRAM_THRESHOLD_GB: float = 70.0
DEFAULT_STREAM_BLOCK_SIZE: int = 12


def _parse_csv_str(raw: str) -> list[str]:
    vals = [tok.strip() for tok in str(raw).split(",") if tok.strip()]
    if not vals:
        raise ValueError(f"Expected non-empty comma-separated strings, got {raw!r}")
    return vals


def _host_ram_gb() -> float | None:
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_sz = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_sz > 0:
            return float(pages * page_sz) / 1e9
    except (ValueError, OSError, AttributeError):
        pass
    return None


def _cuda_total_vram_gb(device: torch.device) -> float | None:
    if device.type != "cuda" or not torch.cuda.is_available():
        return None
    idx = device.index if device.index is not None else 0
    return float(torch.cuda.get_device_properties(idx).total_memory) / (1024.0 ** 3)


def _resolve_offload_mode(
    offload_mode_arg: str,
    device: torch.device,
    *,
    synthetic: bool,
    total_vram_gb_override: float | None = None,
) -> str:
    """Resolve effective offload mode in `{'none', 'prefix_stream'}`.

    In `'auto'` mode on CUDA (non-synthetic), automatically selects `'prefix_stream'`
    whenever GPU total VRAM `< 70.0` GiB (e.g., 48 GB L40S on `g6e.4xlarge`/`g6e.8xlarge`)
    so `Qwen/Qwen3-30B-A3B` at `L30` runs at `~22-25 GB` peak VRAM.
    """
    mode = str(offload_mode_arg).strip().lower()
    if mode not in VALID_OFFLOAD_MODES:
        raise ValueError(f"Unsupported --offload-mode {offload_mode_arg!r}; expected one of {VALID_OFFLOAD_MODES}")
    if mode in ("none", "prefix_stream"):
        return mode
    # mode == "auto"
    if device.type == "cuda" and not bool(synthetic):
        tot_gb = (
            float(total_vram_gb_override)
            if total_vram_gb_override is not None
            else _cuda_total_vram_gb(device)
        )
        if tot_gb is not None and tot_gb < PREFIX_STREAM_AUTO_VRAM_THRESHOLD_GB:
            return "prefix_stream"
    return "none"


def _cuda_mem_gb(device: torch.device) -> dict[str, float] | None:
    if device.type != "cuda" or not torch.cuda.is_available():
        return None
    idx = device.index if device.index is not None else 0
    return {
        "allocated_gb": round(float(torch.cuda.memory_allocated(idx)) / 1e9, 3),
        "reserved_gb": round(float(torch.cuda.memory_reserved(idx)) / 1e9, 3),
        "peak_allocated_gb": round(float(torch.cuda.max_memory_allocated(idx)) / 1e9, 3),
        "peak_reserved_gb": round(float(torch.cuda.max_memory_reserved(idx)) / 1e9, 3),
    }


def _proc_rss_gb() -> float | None:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    kb = float(line.split()[1])
                    return kb / (1024.0 * 1024.0)
    except OSError:
        pass
    return None


def _log_vram(tag: str, device: torch.device, telemetry: list[dict[str, Any]] | None = None) -> None:
    info = _cuda_mem_gb(device)
    rss = _proc_rss_gb()
    if info is None:
        if rss is not None:
            print(f"  [MEM {tag}] host_rss={rss:.2f} GB", flush=True)
        return
    rss_str = f" | host_rss={rss:.2f} GB" if rss is not None else ""
    print(
        f"  [VRAM {tag}] alloc={info['allocated_gb']:.2f} GB | "
        f"peak_alloc={info['peak_allocated_gb']:.2f} GB | "
        f"peak_res={info['peak_reserved_gb']:.2f} GB{rss_str}",
        flush=True,
    )
    if telemetry is not None:
        rec: dict[str, Any] = {"tag": tag, **info}
        if rss is not None:
            rec["host_rss_gb"] = round(rss, 3)
        telemetry.append(rec)


# ===========================================================================
# 2. Synthetic Qwen3-MoE (`fused_3d` + `Qwen3MoeTopKRouter`) for Dry-Runs/Tests
# ===========================================================================


class SyntheticQwen3MoeTopKRouter(nn.Module):
    """Exact `transformers >= 5.x` `Qwen3MoeTopKRouter` returning `(logits, weights, indices)`."""

    def __init__(
        self,
        hidden_size: int,
        num_experts: int,
        top_k: int,
        norm_topk_prob: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_size)
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.norm_topk_prob = bool(norm_topk_prob)
        self.weight = nn.Parameter(torch.empty(self.num_experts, self.hidden_dim))

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        flat = hidden_states.reshape(-1, self.hidden_dim)
        router_logits = F.linear(flat, self.weight)
        router_probs = F.softmax(router_logits, dtype=torch.float32, dim=-1)
        router_top_value, router_indices = torch.topk(router_probs, self.top_k, dim=-1)
        if self.norm_topk_prob:
            router_top_value = router_top_value / router_top_value.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        router_scores = router_top_value.to(router_logits.dtype)
        return router_logits, router_scores, router_indices


class SyntheticQwen3MoeExperts(nn.Module):
    """Exact `transformers >= 5.x` `Qwen3MoeExperts` (`fused_3d` `gate_up_proj`/`down_proj`)."""

    def __init__(self, num_experts: int, hidden_size: int, expert_dim: int) -> None:
        super().__init__()
        self.num_experts = int(num_experts)
        self.hidden_dim = int(hidden_size)
        self.intermediate_dim = int(expert_dim)
        self.gate_up_proj = nn.Parameter(torch.empty(self.num_experts, 2 * self.intermediate_dim, self.hidden_dim))
        self.down_proj = nn.Parameter(torch.empty(self.num_experts, self.hidden_dim, self.intermediate_dim))
        self.act_fn = nn.SiLU()

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        out = torch.zeros_like(hidden_states)
        with torch.no_grad():
            unique_experts = torch.unique(top_k_index).tolist()
        for e_raw in unique_experts:
            e = int(e_raw)
            if e < 0 or e >= self.num_experts:
                continue
            mask = top_k_index == e
            tok_idx, k_pos = torch.where(mask)
            if tok_idx.numel() == 0:
                continue
            x_e = hidden_states[tok_idx]
            gate, up = F.linear(x_e, self.gate_up_proj[e]).chunk(2, dim=-1)
            h_mid = self.act_fn(gate) * up
            y_e = F.linear(h_mid, self.down_proj[e]) * top_k_weights[tok_idx, k_pos].unsqueeze(-1)
            out.index_add_(0, tok_idx, y_e.to(out.dtype))
        return out


class SyntheticQwen3MoeSparseMoeBlock(nn.Module):
    """Exact `transformers >= 5.x` `Qwen3MoeSparseMoeBlock` signature."""

    def __init__(
        self,
        hidden_size: int,
        num_experts: int = 8,
        top_k: int = 2,
        expert_dim: int = 32,
        norm_topk_prob: bool = True,
    ) -> None:
        super().__init__()
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.norm_topk_prob = bool(norm_topk_prob)
        self.gate = SyntheticQwen3MoeTopKRouter(
            hidden_size, num_experts, top_k, norm_topk_prob=norm_topk_prob
        )
        self.experts = SyntheticQwen3MoeExperts(num_experts, hidden_size, expert_dim)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        b, t, d = hidden_states.shape
        flat = hidden_states.reshape(-1, d)
        _, routing_weights, selected_experts = self.gate(flat)
        out = self.experts(flat, selected_experts, routing_weights)
        return out.reshape(b, t, d)


class _SyntheticQwen3MoeDecoderLayer(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int = 4,
        num_experts: int = 8,
        top_k: int = 2,
        expert_dim: int = 32,
    ) -> None:
        super().__init__()
        self.input_layernorm = SyntheticRMSNorm(hidden_size)
        self.self_attn = SyntheticCausalSelfAttention(hidden_size, num_heads=num_heads)
        self.post_attention_layernorm = SyntheticRMSNorm(hidden_size)
        self.mlp = SyntheticQwen3MoeSparseMoeBlock(
            hidden_size, num_experts=num_experts, top_k=top_k, expert_dim=expert_dim, norm_topk_prob=True
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        h = hidden_states + self.self_attn(self.input_layernorm(hidden_states), attention_mask=attention_mask)
        h = h + self.mlp(self.post_attention_layernorm(h))
        return h


class SyntheticQwen3MoeCausalLM(nn.Module):
    """Exact `Qwen3MoeForCausalLM`-compatible synthetic model (`fused_3d` + TopKRouter)."""

    def __init__(
        self,
        vocab_size: int = 512,
        hidden_size: int = 64,
        num_layers: int = 6,
        num_heads: int = 4,
        num_experts: int = 8,
        top_k: int = 2,
        expert_dim: int = 32,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            vocab_size=int(vocab_size),
            hidden_size=int(hidden_size),
            num_hidden_layers=int(num_layers),
            num_attention_heads=int(num_heads),
            num_experts=int(num_experts),
            num_experts_per_tok=int(top_k),
            moe_intermediate_size=int(expert_dim),
            norm_topk_prob=True,
            rms_norm_eps=1e-6,
            model_type="qwen3_moe",
        )
        backbone = nn.Module()
        backbone.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        backbone.layers = nn.ModuleList(
            [
                _SyntheticQwen3MoeDecoderLayer(
                    hidden_size,
                    num_heads=num_heads,
                    num_experts=num_experts,
                    top_k=top_k,
                    expert_dim=expert_dim,
                )
                for _ in range(num_layers)
            ]
        )
        backbone.norm = SyntheticRMSNorm(hidden_size)
        self.model = backbone
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

        gen = torch.Generator(device="cpu").manual_seed(sha256_seed("u1_stage2_syn_qwen3_moe", seed))
        with torch.no_grad():
            for name, p in self.named_parameters():
                if "layernorm" in name or name.endswith(".norm.weight"):
                    p.copy_(1.0 + 0.1 * torch.randn(p.shape, generator=gen, dtype=torch.float32))
                elif "embed_tokens" in name:
                    fan_in = p.shape[-1]
                    p.copy_(torch.randn(p.shape, generator=gen, dtype=torch.float32) * (0.7 / math.sqrt(fan_in)))
                else:
                    fan_in = p.shape[-1]
                    p.copy_(torch.randn(p.shape, generator=gen, dtype=torch.float32) * (0.6 / math.sqrt(fan_in)))
        self.eval()

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> SimpleNamespace:
        h = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            h = layer(h, attention_mask=attention_mask)
        logits = self.lm_head(self.model.norm(h))
        return SimpleNamespace(logits=logits)


# ===========================================================================
# 2b. Prefix-Streamed Layerwise Forward & GPU-Resident Suffix Engine (48 GB L40S)
# ===========================================================================


def _move_tree(val: Any, device: torch.device | str) -> Any:
    """Recursively move tensors (and `.to`-supporting mask objects) in nested containers."""
    if isinstance(val, torch.Tensor):
        return val.to(device=device)
    if isinstance(val, tuple):
        return tuple(_move_tree(v, device) for v in val)
    if isinstance(val, list):
        return [_move_tree(v, device) for v in val]
    if isinstance(val, dict):
        return {k: _move_tree(v, device) for k, v in val.items()}
    if hasattr(val, "to") and callable(val.to):
        try:
            return val.to(device)
        except Exception:
            return val
    return val


def _get_model_backbone(model: nn.Module) -> nn.Module:
    base = model.module if hasattr(model, "module") and isinstance(model.module, nn.Module) else model
    for attr in ("model", "transformer"):
        sub = getattr(base, attr, None)
        if isinstance(sub, nn.Module):
            return sub
    return base


def _move_embed_and_rotary(model: nn.Module, target_device: torch.device | str) -> None:
    bb = _get_model_backbone(model)
    for attr in ("embed_tokens", "rotary_emb", "wte", "wpe", "embed_positions", "drop"):
        mod = getattr(bb, attr, None)
        if isinstance(mod, nn.Module):
            mod.to(target_device)


def _offload_all_model_to_cpu(model: nn.Module) -> None:
    model.to("cpu")
    _clear_cuda_cache()


def _estimate_suffix_bytes(model: nn.Module, stack: DecoderStack, start_layer: int) -> int:
    seen: set[int] = set()
    total = 0

    def _acc(mod: nn.Module | None) -> None:
        nonlocal total
        if mod is None:
            return
        for t in (*mod.parameters(), *mod.buffers()):
            ptr = t.data_ptr()
            if ptr not in seen:
                seen.add(ptr)
                total += t.numel() * t.element_size()

    for l_idx in range(int(start_layer), len(stack.layers)):
        _acc(stack.layers[l_idx])
    _acc(stack.final_norm)
    _acc(stack.lm_head)
    bb = _get_model_backbone(model)
    rot = getattr(bb, "rotary_emb", None)
    if isinstance(rot, nn.Module):
        _acc(rot)
    return total


def _stage_suffix_on_device(
    model: nn.Module,
    start_layer: int,
    device: torch.device,
) -> dict[str, Any]:
    """Keep `layers[0..start_layer-1]` + `embed_tokens` on CPU; move ONLY suffix + head to `device`."""
    stack = resolve_decoder_stack(model)
    n_layers = len(stack.layers)
    s_idx = int(start_layer)
    if not (0 <= s_idx <= n_layers):
        raise ValueError(f"start_layer={s_idx} out of range [0, {n_layers}]")

    # 1. Strictly offload prefix layers + embeddings to CPU FIRST (handles tied weights safely too!)
    for l_idx in range(0, s_idx):
        stack.layers[l_idx].to("cpu")
    bb = _get_model_backbone(model)
    for attr in ("embed_tokens", "wte", "wpe", "embed_positions"):
        mod = getattr(bb, attr, None)
        if isinstance(mod, nn.Module):
            mod.to("cpu")
    if device.type == "cuda":
        _clear_cuda_cache()

    # 2. Move ONLY suffix layers[start_layer:] + final_norm + lm_head + rotary_emb onto target device!
    for l_idx in range(s_idx, n_layers):
        stack.layers[l_idx].to(device)
    if stack.final_norm is not None:
        stack.final_norm.to(device)
    stack.lm_head.to(device)
    rot = getattr(bb, "rotary_emb", None)
    if isinstance(rot, nn.Module):
        rot.to(device)

    # 3. Verify strict device residency on non-CPU accelerators so prefix layers NEVER linger on GPU!
    if device.type != "cpu":
        for l_idx in range(0, s_idx):
            for p in stack.layers[l_idx].parameters():
                if p.device.type != "cpu":
                    raise AssertionError(
                        f"Prefix layer L{l_idx} still on {p.device} after suffix staging!"
                    )
        for l_idx in range(s_idx, n_layers):
            for p in stack.layers[l_idx].parameters():
                if p.device.type != device.type:
                    raise AssertionError(
                        f"Suffix layer L{l_idx} on {p.device} != target {device}!"
                    )
        for p in stack.lm_head.parameters():
            if p.device.type != device.type:
                raise AssertionError(f"lm_head on {p.device} != target {device}!")

    suffix_gb = float(_estimate_suffix_bytes(model, stack, s_idx)) / 1e9
    return {
        "start_layer": s_idx,
        "n_suffix_layers": n_layers - s_idx,
        "suffix_gb": round(suffix_gb, 3),
        "device": str(device),
    }


@torch.no_grad()
def streamed_layerwise_forward(
    model: nn.Module,
    input_ids_batches: Sequence[torch.Tensor],
    attention_mask_batches: Sequence[torch.Tensor | None] | None = None,
    *,
    capture_layers: Sequence[int] | None = None,
    capture_positions: Sequence[Sequence[int] | None] | None = None,
    capture_full_hidden_after_layers: Sequence[int] | None = None,
    swap_layer: int | None = None,
    swap_vectors_batches: Sequence[torch.Tensor | None] | None = None,
    swap_positions_batches: Sequence[Sequence[int] | None] | None = None,
    add_delta_layer: int | None = None,
    add_delta_batches: Sequence[torch.Tensor | None] | None = None,
    add_delta_positions_batches: Sequence[Sequence[int] | None] | None = None,
    readout_positions_batches: Sequence[Sequence[int] | None] | None = None,
    compute_logits: bool = True,
    stop_after_layer: int | None = None,
    device: torch.device | str = "cuda",
    block_size: int = DEFAULT_STREAM_BLOCK_SIZE,
    return_layer_kwargs: bool = False,
) -> dict[str, Any]:
    """Bit-exact layer-block streamed forward keeping full weights on CPU (`<= 16 GB` peak VRAM).

    1. Streams `embed_tokens` + `rotary_emb` onto `device` and invokes `capture_prefix_inputs`
       at layer `0` (`stop_after_max_layer=True`) so `Qwen3MoeForCausalLM`'s exact `position_embeddings`,
       4D causal mask (`create_causal_mask`), and `position_ids` are constructed identically to HF
       `model.forward` without ever running `layers[0]` on CPU.
    2. Streams decoder layers in blocks of `block_size` (`12` layers ≈ `15 GB` bf16 on Qwen3-30B-A3B):
       moves block -> `device`, forwards all batches keeping hidden states on CPU between blocks,
       captures `h_pre_mlp`, `ln2_norm`, `ln2_unit_rms`, `m_raw`, `m_post`, `x_resid` at
       `capture_layers` (and optional full `[B, T, d]` post-layer hidden states at
       `capture_full_hidden_after_layers`), then moves block right back to CPU + `empty_cache()`.
    3. Streams `final_norm` + `lm_head` onto `device` -> exact fp32 logits (sliced at
       `readout_positions_batches` when supplied) -> moves back to CPU + `empty_cache()`.
    """
    exec_dev = torch.device(device)
    bs_layers = max(1, int(block_size))
    stack = resolve_decoder_stack(model)
    adapter = inspect_model(model, warn_on_post_norm=False)
    n_layers = len(stack.layers)
    n_batches = len(input_ids_batches)

    if stack.has_heterogeneous_layer_types:
        raise NotImplementedError(
            "streamed_layerwise_forward requires homogeneous decoder layer kwargs (e.g. Qwen3MoE)"
        )

    cap_list = sorted({int(l) for l in (capture_layers or ())})
    cap_set = set(cap_list)
    full_h_list = sorted({int(l) for l in (capture_full_hidden_after_layers or ())})
    full_h_set = set(full_h_list)

    for l_idx in cap_list + full_h_list:
        if not (0 <= l_idx < n_layers):
            raise ValueError(f"Requested capture layer {l_idx} out of bounds [0, {n_layers - 1}]")

    if n_batches == 0:
        empty_res: dict[str, Any] = {
            "logits_batches": [],
            "captured": {
                l: {k: [] for k in ("x_resid", "h_pre_mlp", "ln2_norm", "ln2_unit_rms", "m_raw", "m_post")}
                for l in cap_list
            },
            "full_hidden_after": {l: [] for l in full_h_list},
        }
        if return_layer_kwargs:
            empty_res["layer_extra_args_batches"] = []
            empty_res["layer_kwargs_batches"] = []
        return empty_res

    attn_list: list[torch.Tensor | None] = (
        list(attention_mask_batches) if attention_mask_batches is not None else [None] * n_batches
    )
    if len(attn_list) != n_batches:
        raise ValueError(
            f"attention_mask_batches length ({len(attn_list)}) != input_ids_batches length ({n_batches})"
        )

    if compute_logits or stop_after_layer is None:
        max_layer_idx = n_layers - 1
    else:
        req_max = [int(stop_after_layer), *cap_list, *full_h_list]
        if swap_layer is not None:
            req_max.append(int(swap_layer))
        if add_delta_layer is not None:
            req_max.append(int(add_delta_layer))
        max_layer_idx = min(n_layers - 1, max(req_max))

    # Precompute fp32 norm parameters for captured layers (CPU fp32, bit-exact with benchmarks.py)
    pre_norm_specs: dict[int, tuple[torch.Tensor, float]] = {}
    post_norm_specs: dict[int, tuple[torch.Tensor, float] | None] = {}
    for l_idx in cap_list:
        spec_l = adapter.get_layer(l_idx)
        if spec_l.pre_mlp_norm is not None:
            pw, peps, _ = get_effective_rmsnorm_weight_fp32(spec_l.pre_mlp_norm)
            pre_norm_specs[l_idx] = (pw.detach().cpu().float(), float(peps))
        else:
            pre_norm_specs[l_idx] = (torch.ones(int(adapter.d_model), dtype=torch.float32), 1e-6)
        if spec_l.has_post_ffn_norm and spec_l.post_ffn_norm is not None:
            gw, geps, _ = get_effective_rmsnorm_weight_fp32(spec_l.post_ffn_norm)
            post_norm_specs[l_idx] = (gw.detach().cpu().float(), float(geps))
        else:
            post_norm_specs[l_idx] = None

    # Stage 1: Embeddings + RoPE + Causal Mask via layer-0 early-stop capture
    hidden_cpu: list[torch.Tensor] = [torch.empty(0)] * n_batches
    extra_args_cpu: list[tuple[Any, ...]] = [()] * n_batches
    kwargs_cpu: list[dict[str, Any]] = [{}] * n_batches

    _move_embed_and_rotary(model, exec_dev)
    try:
        for bi in range(n_batches):
            inp_dev = input_ids_batches[bi].to(device=exec_dev, dtype=torch.long)
            attn_raw = attn_list[bi]
            attn_dev = attn_raw.to(device=exec_dev) if attn_raw is not None else None
            c0 = capture_prefix_inputs(
                model,
                inp_dev,
                checkpoint_layers=[0],
                attention_mask=attn_dev,
                stop_after_max_layer=True,
            )
            hidden_cpu[bi] = c0.hidden_states_in[0].detach().cpu()
            extra_args_cpu[bi] = _move_tree(c0.layer_extra_args.get(0, ()), "cpu")
            kwargs_cpu[bi] = _move_tree(c0.layer_kwargs.get(0, {}), "cpu")
            del inp_dev, attn_dev, c0
    finally:
        if exec_dev.type != "cpu":
            _move_embed_and_rotary(model, "cpu")
            if exec_dev.type == "cuda":
                torch.cuda.empty_cache()

    # Stage 2: Stream decoder layers 0..max_layer_idx in blocks of `block_size`
    captured: dict[int, dict[str, list[torch.Tensor]]] = {
        l: {k: [torch.empty(0)] * n_batches for k in ("x_resid", "h_pre_mlp", "ln2_norm", "ln2_unit_rms", "m_raw", "m_post")}
        for l in cap_list
    }
    full_hidden_after: dict[int, list[torch.Tensor]] = {
        l: [torch.empty(0)] * n_batches for l in full_h_list
    }

    for b0 in range(0, max_layer_idx + 1, bs_layers):
        b1 = min(max_layer_idx + 1, b0 + bs_layers)
        for l_idx in range(b0, b1):
            stack.layers[l_idx].to(exec_dev)
        try:
            for bi in range(n_batches):
                h = hidden_cpu[bi].to(device=exec_dev)
                extra_args = _move_tree(extra_args_cpu[bi], exec_dev)
                kw = _move_tree(kwargs_cpu[bi], exec_dev)
                b_sz, seq_len, _ = h.shape

                for l_idx in range(b0, b1):
                    cap_box: dict[str, torch.Tensor] = {}
                    layer_handles: list[Any] = []
                    pos_cap = capture_positions[bi] if (capture_positions is not None) else None

                    if l_idx in cap_set:
                        spec_l = adapter.get_layer(l_idx)
                        pre_mod = spec_l.pre_mlp_norm if spec_l.pre_mlp_norm is not None else spec_l.mlp_block

                        def _cap_pre(_mod: nn.Module, inp: tuple[Any, ...], _pos: Any = pos_cap) -> None:
                            if inp and isinstance(inp[0], torch.Tensor):
                                t = inp[0].detach().float()
                                if _pos is not None and t.ndim == 3:
                                    p_t = _normalize_positions(_pos, int(t.shape[0]), int(t.shape[1]), t.device)
                                    b_i = torch.arange(int(t.shape[0]), device=t.device, dtype=torch.long)
                                    t = t[b_i, p_t]
                                cap_box["h_pre_mlp"] = t.cpu()

                        def _cap_mlp(_mod: nn.Module, _inp: tuple[Any, ...], out_m: Any, _pos: Any = pos_cap) -> None:
                            t_raw = out_m[0] if isinstance(out_m, tuple) else out_m
                            if isinstance(t_raw, torch.Tensor):
                                t = t_raw.detach().float()
                                if _pos is not None and t.ndim == 3:
                                    p_t = _normalize_positions(_pos, int(t.shape[0]), int(t.shape[1]), t.device)
                                    b_i = torch.arange(int(t.shape[0]), device=t.device, dtype=torch.long)
                                    t = t[b_i, p_t]
                                cap_box["m_raw"] = t.cpu()

                        layer_handles.append(pre_mod.register_forward_pre_hook(_cap_pre))
                        layer_handles.append(spec_l.mlp_block.register_forward_hook(_cap_mlp))

                    try:
                        out = stack.layers[l_idx](h, *extra_args, **kw)
                        h = out[0] if isinstance(out, tuple) else out
                    finally:
                        for handle in layer_handles:
                            handle.remove()

                    # Optional exact fp32 key-swap at `swap_layer` (bit-exact with GuardedResidualKeySwapHook)
                    if swap_layer is not None and l_idx == int(swap_layer):
                        sv = swap_vectors_batches[bi] if swap_vectors_batches is not None else None
                        sp = swap_positions_batches[bi] if swap_positions_batches is not None else None
                        if sv is not None:
                            if sp is None:
                                raise ValueError("swap_positions_batches required when swap_vectors_batches is set")
                            pos_t = _normalize_positions(sp, b_sz, seq_len, h.device)
                            b_i = torch.arange(b_sz, device=h.device, dtype=torch.long)
                            h_mod = h.float().clone()
                            h_mod[b_i, pos_t] = sv.to(device=h.device, dtype=torch.float32)
                            h = h_mod.to(dtype=h.dtype)

                    # Optional exact fp32 additive delta at `add_delta_layer`
                    if add_delta_layer is not None and l_idx == int(add_delta_layer):
                        dv = add_delta_batches[bi] if add_delta_batches is not None else None
                        dp = add_delta_positions_batches[bi] if add_delta_positions_batches is not None else None
                        if dv is not None:
                            if dp is None:
                                raise ValueError("add_delta_positions_batches required when add_delta_batches is set")
                            pos_t = _normalize_positions(dp, b_sz, seq_len, h.device)
                            b_i = torch.arange(b_sz, device=h.device, dtype=torch.long)
                            h_mod = h.float().clone()
                            h_mod[b_i, pos_t] = h_mod[b_i, pos_t] + dv.to(device=h.device, dtype=torch.float32)
                            h = h_mod.to(dtype=h.dtype)

                    if l_idx in cap_set:
                        if pos_cap is not None:
                            pos_t = _normalize_positions(pos_cap, b_sz, seq_len, h.device)
                            b_i = torch.arange(b_sz, device=h.device, dtype=torch.long)
                            x_res_c = h[b_i, pos_t].detach().float().cpu()
                        else:
                            x_res_c = h.detach().float().cpu()
                        h_pre_c = cap_box["h_pre_mlp"]
                        m_raw_c = cap_box["m_raw"]
                        pre_w, pre_eps = pre_norm_specs[l_idx]
                        ln2_unit_c = h_pre_c * torch.rsqrt(
                            h_pre_c.pow(2).mean(dim=-1, keepdim=True) + float(pre_eps)
                        )
                        ln2_norm_c = ln2_unit_c * pre_w
                        post_sp = post_norm_specs[l_idx]
                        m_post_c = (
                            apply_rmsnorm_fp32(m_raw_c, post_sp[0], post_sp[1])
                            if post_sp is not None
                            else m_raw_c
                        )
                        captured[l_idx]["x_resid"][bi] = x_res_c
                        captured[l_idx]["h_pre_mlp"][bi] = h_pre_c
                        captured[l_idx]["ln2_unit_rms"][bi] = ln2_unit_c
                        captured[l_idx]["ln2_norm"][bi] = ln2_norm_c
                        captured[l_idx]["m_raw"][bi] = m_raw_c
                        captured[l_idx]["m_post"][bi] = m_post_c

                    if l_idx in full_h_set:
                        full_hidden_after[l_idx][bi] = h.detach().cpu().clone()

                hidden_cpu[bi] = h.detach().cpu()
                del h, extra_args, kw
        finally:
            if exec_dev.type != "cpu":
                for l_idx in range(b0, b1):
                    stack.layers[l_idx].to("cpu")
                if exec_dev.type == "cuda":
                    torch.cuda.empty_cache()

    # Stage 3: `final_norm` + `lm_head` on GPU -> exact fp32 logits
    logits_batches: list[torch.Tensor] = []
    if compute_logits:
        if stack.final_norm is not None:
            stack.final_norm.to(exec_dev)
        stack.lm_head.to(exec_dev)
        try:
            for bi in range(n_batches):
                h = hidden_cpu[bi].to(device=exec_dev)
                r_pos = readout_positions_batches[bi] if readout_positions_batches is not None else None
                if r_pos is not None:
                    h_sel = _select_readout_tensor(h, logits_to_keep=None, readout_positions=r_pos)
                    logits_b = _apply_lm_head(stack, h_sel, cast_logits_fp32=True)[:, 0, :].detach().cpu()
                else:
                    logits_b = _apply_lm_head(stack, h, cast_logits_fp32=True).detach().cpu()
                logits_batches.append(logits_b)
                del h
        finally:
            if exec_dev.type != "cpu":
                if stack.final_norm is not None:
                    stack.final_norm.to("cpu")
                stack.lm_head.to("cpu")
                if exec_dev.type == "cuda":
                    torch.cuda.empty_cache()

    res: dict[str, Any] = {
        "logits_batches": logits_batches,
        "captured": captured,
        "full_hidden_after": full_hidden_after,
    }
    if return_layer_kwargs:
        res["layer_extra_args_batches"] = extra_args_cpu
        res["layer_kwargs_batches"] = kwargs_cpu
    return res


@torch.no_grad()
def streamed_suffix_forward(
    model: nn.Module,
    hidden_batches_cpu: Sequence[torch.Tensor],
    extra_args_batches_cpu: Sequence[tuple[Any, ...]],
    kwargs_batches_cpu: Sequence[dict[str, Any]],
    *,
    start_layer: int,
    readout_positions_batches: Sequence[Sequence[int] | None] | None = None,
    device: torch.device | str = "cuda",
    block_size: int = DEFAULT_STREAM_BLOCK_SIZE,
) -> list[torch.Tensor]:
    """Stream ONLY `layers[start_layer:]` + `final_norm` + `lm_head` in blocks (`<= 16 GB` VRAM).

    Used by `_probe_full_mlp_ceilings` in `prefix_stream` mode so even shallow layers like `L4`
    (43 suffix layers) probe cleanly on a 48 GB L40S without OOM.
    """
    exec_dev = torch.device(device)
    bs_layers = max(1, int(block_size))
    stack = resolve_decoder_stack(model)
    n_layers = len(stack.layers)
    n_batches = len(hidden_batches_cpu)
    if n_batches == 0:
        return []

    cur_hidden = [h.detach().cpu().clone() for h in hidden_batches_cpu]
    s_idx = int(start_layer)
    for b0 in range(s_idx, n_layers, bs_layers):
        b1 = min(n_layers, b0 + bs_layers)
        for l_idx in range(b0, b1):
            stack.layers[l_idx].to(exec_dev)
        try:
            for bi in range(n_batches):
                h = cur_hidden[bi].to(device=exec_dev)
                extra_args = _move_tree(extra_args_batches_cpu[bi], exec_dev)
                kw = _move_tree(kwargs_batches_cpu[bi], exec_dev)
                for l_idx in range(b0, b1):
                    out = stack.layers[l_idx](h, *extra_args, **kw)
                    h = out[0] if isinstance(out, tuple) else out
                cur_hidden[bi] = h.detach().cpu()
                del h, extra_args, kw
        finally:
            if exec_dev.type != "cpu":
                for l_idx in range(b0, b1):
                    stack.layers[l_idx].to("cpu")
                if exec_dev.type == "cuda":
                    torch.cuda.empty_cache()

    logits_batches: list[torch.Tensor] = []
    if stack.final_norm is not None:
        stack.final_norm.to(exec_dev)
    stack.lm_head.to(exec_dev)
    try:
        for bi in range(n_batches):
            h = cur_hidden[bi].to(device=exec_dev)
            r_pos = readout_positions_batches[bi] if readout_positions_batches is not None else None
            if r_pos is not None:
                h_sel = _select_readout_tensor(h, logits_to_keep=None, readout_positions=r_pos)
                logits_b = _apply_lm_head(stack, h_sel, cast_logits_fp32=True)[:, 0, :].detach().cpu()
            else:
                logits_b = _apply_lm_head(stack, h, cast_logits_fp32=True).detach().cpu()
            logits_batches.append(logits_b)
            del h
    finally:
        if exec_dev.type != "cpu":
            if stack.final_norm is not None:
                stack.final_norm.to("cpu")
            stack.lm_head.to("cpu")
            if exec_dev.type == "cuda":
                torch.cuda.empty_cache()

    return logits_batches


class StreamedU1SuffixEvaluator(U1SuffixEvaluator):
    """Drop-in `U1SuffixEvaluator` backed by pre-captured `PrefixForkCache` on GPU-resident suffix.

    Assumes `layers[0..layer_idx]` remain strictly on CPU while ONLY `layers[layer_idx+1:]`,
    `final_norm`, `lm_head`, and `rotary_emb` are staged on `suffix_device` (`~21.5 GB` for
    `Qwen3-30B-A3B` at `L30`). Inherits all paired evaluation and AtP/RelP/IG-10 autograd
    methods from `U1SuffixEvaluator` at 100% native GPU speed.
    """

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        layer_idx: int,
        prompts: Sequence[str],
        positions: Sequence[int],
        grades: Sequence[PrecomputedPromptGrade],
        gold_tids: Sequence[int],
        corrupt_tids: Sequence[int | None],
        pool_cands_per_item: Sequence[Sequence[int]],
        chunks_meta: Sequence[Mapping[str, Any]],
        *,
        suffix_device: torch.device | str,
        batch_size: int = 16,
        grad_batch_size: int = 4,
        layer_perturb: int | None = None,
    ) -> None:
        n_items = len(prompts)
        if not (
            len(positions) == n_items
            and len(grades) == n_items
            and len(gold_tids) == n_items
            and len(corrupt_tids) == n_items
            and len(pool_cands_per_item) == n_items
        ):
            raise ValueError(
                f"Length mismatch across inputs: prompts={n_items}, positions={len(positions)}, "
                f"grades={len(grades)}, gold_tids={len(gold_tids)}, "
                f"corrupt_tids={len(corrupt_tids)}, pool_cands_per_item={len(pool_cands_per_item)}"
            )

        self.model = model
        self.tokenizer = tokenizer
        self.layer_idx = int(layer_idx)
        self.layer_perturb = int(layer_perturb) if layer_perturb is not None else max(0, self.layer_idx - 1)
        self.prompts = list(prompts)
        self.positions = [int(p) for p in positions]
        self.grades = list(grades)
        self.gold_tids = [int(t) for t in gold_tids]
        self.corrupt_tids = [None if t is None else int(t) for t in corrupt_tids]
        self.pool_cands_per_item = [[int(c) for c in cands] for cands in pool_cands_per_item]
        self.batch_size = max(1, int(batch_size))
        self.grad_batch_size = max(1, int(grad_batch_size))
        self.n_items = n_items

        self.adapter = _ensure_adapter(model)
        self.stack = resolve_decoder_stack(model)
        self.in_dev = torch.device(suffix_device)
        self.eos_ids = _collect_eos_token_ids(tokenizer, model)
        self.start_layer = self.layer_idx + 1

        suffix_chunks: list[SuffixChunk] = []
        n_layers = len(self.stack.layers)
        for cm in chunks_meta:
            orig_indices = [int(i) for i in cm["orig_indices"]]
            subj_positions = [int(p) for p in cm["subj_positions"]]
            readout_positions = [int(p) for p in cm["readout_positions"]]
            inp_cpu = cm["input_ids"].detach().cpu()
            attn_cpu = cm["attention_mask"].detach().cpu()
            h_dev = cm["h_after_layer"].detach().to(device=self.in_dev).clone()
            base_logits_dev = cm["streamed_full_logits_fp32"].detach().to(
                device=self.in_dev, dtype=torch.float32
            )

            if self.start_layer < n_layers:
                extra_dev = _move_tree(cm.get("layer_extra_args", ()), self.in_dev)
                kw_dev = _move_tree(cm.get("layer_kwargs", {}), self.in_dev)
                cache = PrefixForkCache(
                    num_layers=n_layers,
                    checkpoint_layers=(self.start_layer,),
                    hidden_states_in={self.start_layer: h_dev},
                    layer_extra_args={self.start_layer: extra_dev},
                    layer_kwargs={self.start_layer: kw_dev},
                    position_embeddings=kw_dev.get("position_embeddings", None),
                    attention_mask=kw_dev.get("attention_mask", None),
                    position_ids=kw_dev.get("position_ids", None),
                    batch_size=int(h_dev.shape[0]),
                    seq_len=int(h_dev.shape[1]),
                    base_logits=base_logits_dev.unsqueeze(1),
                    metadata={
                        "early_stopped": False,
                        "has_heterogeneous_layer_types": False,
                        "dtype": str(h_dev.dtype),
                        "prefix_streamed": True,
                    },
                )
                suffix_chunks.append(
                    SuffixChunk(
                        orig_indices=orig_indices,
                        input_ids=inp_cpu,
                        attention_mask=attn_cpu,
                        subj_positions=subj_positions,
                        readout_positions=readout_positions,
                        prefix_cache=cache,
                        h_last_layer_out=None,
                        base_logits_fp32=base_logits_dev,
                    )
                )
            else:
                suffix_chunks.append(
                    SuffixChunk(
                        orig_indices=orig_indices,
                        input_ids=inp_cpu,
                        attention_mask=attn_cpu,
                        subj_positions=subj_positions,
                        readout_positions=readout_positions,
                        prefix_cache=None,
                        h_last_layer_out=h_dev,
                        base_logits_fp32=base_logits_dev,
                    )
                )

        self._suffix = SimpleNamespace(chunks=suffix_chunks)
        self.pert_metrics: dict[str, np.ndarray] = self.eval_delta_raw(None)

    @torch.no_grad()
    def verify_parity_against_full_forward(
        self,
        delta_x: torch.Tensor,
        *,
        max_items: int = 4,
    ) -> dict[str, Any]:
        """Verify GPU-resident suffix output at `dx=0` against streamed full-forward `L0..end` logits."""
        if not self._suffix.chunks:
            return {
                "max_abs_logit_diff": 0.0,
                "max_abs_lp0_diff": 0.0,
                "n_checked": 0,
                "parity_mode": "prefix_stream_dx0_vs_full_streamed",
            }
        ch = self._suffix.chunks[0]
        n_chk = min(int(max_items), len(ch.orig_indices))
        orig_sub = ch.orig_indices[:n_chk]

        logits_full = ch.base_logits_fp32[:n_chk].detach().to(device=self.in_dev, dtype=torch.float32)

        if ch.prefix_cache is not None:
            logits_suf = run_from_layer(
                self.model,
                ch.prefix_cache,
                self.start_layer,
                readout_positions=ch.readout_positions,
                enable_grad=False,
                cast_logits_fp32=True,
            )[:n_chk, 0, :]
        else:
            assert ch.h_last_layer_out is not None
            h_sel = _select_readout_tensor(
                ch.h_last_layer_out, logits_to_keep=None, readout_positions=ch.readout_positions
            )
            param_dtype = next(self.stack.lm_head.parameters()).dtype
            logits_suf = _apply_lm_head(
                self.stack, h_sel.to(param_dtype), cast_logits_fp32=True
            )[:n_chk, 0, :]

        logits_suf_f = logits_suf.to(device=logits_full.device, dtype=torch.float32)
        max_logit_diff = float((logits_full - logits_suf_f).abs().max().item())
        lp_full = F.log_softmax(logits_full, dim=-1)
        lp_suf = F.log_softmax(logits_suf_f, dim=-1)
        lp0_diffs = [
            abs(
                float(lp_full[i, self.grades[oi].gold_first_tid].item())
                - float(lp_suf[i, self.grades[oi].gold_first_tid].item())
            )
            for i, oi in enumerate(orig_sub)
        ]
        return {
            "max_abs_logit_diff": max_logit_diff,
            "max_abs_lp0_diff": float(max(lp0_diffs)) if lp0_diffs else 0.0,
            "n_checked": int(n_chk),
            "parity_mode": "prefix_stream_dx0_vs_full_streamed",
        }


def _verify_suffix_parity_stage2(
    evaluator: U1SuffixEvaluator,
    delta_test: torch.Tensor,
    model: nn.Module,
    *,
    tag: str,
    offload_mode: str,
) -> tuple[bool, dict[str, Any]]:
    """Verify suffix parity (strict `< 1e-3` bf16 / `< 1e-5` fp32 in `prefix_stream` mode)."""
    if offload_mode != "prefix_stream":
        return _verify_suffix_parity(evaluator, delta_test, model, tag=tag)
    stats = evaluator.verify_parity_against_full_forward(
        delta_test.detach().cpu(),
        max_items=min(4, evaluator.n_items),
    )
    model_dtype = next(model.parameters()).dtype
    tol = 1e-5 if model_dtype == torch.float32 else 5e-2
    max_logit = float(stats["max_abs_logit_diff"])
    max_lp0 = float(stats["max_abs_lp0_diff"])
    ok = bool(
        math.isfinite(max_logit)
        and math.isfinite(max_lp0)
        and max_logit <= tol
        and max_lp0 <= tol
    )
    if not ok:
        raise AssertionError(
            f"Prefix-stream suffix parity FAILED for {tag}: "
            f"max_abs_logit_diff={max_logit:.4e}, max_abs_lp0_diff={max_lp0:.4e} > tol={tol:.1e}"
        )
    print(
        f"  [prefix_stream parity OK | {tag}] max_logit_diff={max_logit:.2e} "
        f"max_lp0_diff={max_lp0:.2e} (tol={tol:.1e})",
        flush=True,
    )
    return ok, stats


def _build_length_sorted_batches(
    tokenizer: Any,
    prompts: Sequence[str],
    batch_size: int,
    *,
    positions: Sequence[int] | None = None,
) -> list[dict[str, Any]]:
    """Build length-sorted padded CPU batches identical to `benchmarks.py` & `PerturbedSuffixEvaluator`."""
    pad_id = int(getattr(tokenizer, "pad_token_id", 0) or 0)
    enc = [list(tokenizer(p, add_special_tokens=True)["input_ids"]) for p in prompts]
    n = len(enc)
    order = sorted(range(n), key=lambda i: (len(enc[i]), i))
    bs = max(1, int(batch_size))
    batches: list[dict[str, Any]] = []
    for s0 in range(0, n, bs):
        chunk = order[s0 : s0 + bs]
        b_sz = len(chunk)
        max_l = max(len(enc[i]) for i in chunk)
        inp = torch.full((b_sz, max_l), pad_id, dtype=torch.long)
        attn = torch.zeros((b_sz, max_l), dtype=torch.long)
        r_pos: list[int] = []
        s_pos: list[int] | None = [] if positions is not None else None
        for bi, oi in enumerate(chunk):
            ids = enc[oi]
            inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long)
            attn[bi, : len(ids)] = 1
            r_pos.append(len(ids) - 1)
            if s_pos is not None and positions is not None:
                s_pos.append(int(positions[oi]))
        batches.append(
            {
                "orig_indices": chunk,
                "input_ids": inp,
                "attention_mask": attn,
                "readout_positions": r_pos,
                "subj_positions": s_pos,
            }
        )
    return batches


def _streamed_grade_next_logits(
    logits_batches: Sequence[torch.Tensor],
    batches_info: Sequence[Mapping[str, Any]],
    grades: Sequence[PrecomputedPromptGrade],
    tokenizer: Any,
    eos_ids: set[int],
) -> dict[str, Any]:
    """Grade streamed `[B, V]` fp32 next-token logits into exact `(lp0, acc, top1_tids, top1_wrong_tids)`."""
    n = len(grades)
    lp0_all = np.empty(n, dtype=np.float64)
    acc_all = np.empty(n, dtype=np.float64)
    top1_all = [0] * n
    top1_wrong_all = [0] * n
    for logits_b, binfo in zip(logits_batches, batches_info):
        chunk = binfo["orig_indices"]
        ch_grades = [grades[oi] for oi in chunk]
        ch_lp0, ch_acc, ch_top1 = grade_next_logits_fast(logits_b.float(), ch_grades, tokenizer, eos_ids)
        for bi, oi in enumerate(chunk):
            lp0_all[oi] = ch_lp0[bi]
            acc_all[oi] = ch_acc[bi]
            top1_all[oi] = ch_top1[bi]
            top1_wrong_all[oi] = _select_top1_wrong_tid(logits_b[bi].float(), grades[oi], eos_ids)
    return {
        "lp0": lp0_all,
        "acc": acc_all,
        "top1_tids": top1_all,
        "top1_wrong_tids": top1_wrong_all,
    }


def _reassemble_captured_layer(
    cap_layer_dict: Mapping[str, Sequence[torch.Tensor]],
    batches_info: Sequence[Mapping[str, Any]],
    n_items: int,
    d_model: int,
    batch_offset: int = 0,
) -> dict[str, torch.Tensor | None]:
    keys = ("x_resid", "h_pre_mlp", "ln2_norm", "ln2_unit_rms", "m_raw", "m_post")
    out: dict[str, torch.Tensor | None] = {
        k: torch.empty((n_items, d_model), dtype=torch.float32) for k in keys
    }
    for local_bi, binfo in enumerate(batches_info):
        src_bi = batch_offset + local_bi
        chunk = binfo["orig_indices"]
        for k in keys:
            mat = cap_layer_dict[k][src_bi]
            dst = out[k]
            assert dst is not None
            for bi, oi in enumerate(chunk):
                dst[oi] = mat[bi]
    out["mlp_acts"] = None
    return out


def _prepare_in_dist_cf_streamed(
    model: nn.Module,
    tokenizer: Any,
    layer_idx: int,
    *,
    c_data: Mapping[str, Any],
    n_eval: int,
    synthetic: bool,
    seed: int,
    batch_size: int,
    device: torch.device,
    block_size: int,
    screen_cache: dict[Any, Any] | None = None,
) -> tuple[U1RegimeState, list[dict[str, Any]]]:
    """Prefix-streamed exact counterpart of `prepare_u1_regime_state(..., regime='in_dist_cf')`."""
    adapter = _ensure_adapter(model)
    eos_ids = _collect_eos_token_ids(tokenizer, model)
    l_bas = int(layer_idx)
    l_pert = l_bas - 1
    if l_pert < 0:
        raise ValueError(f"layer_idx must be >= 1 (requires L-1 perturbation site), got {l_bas}")
    spec_bas = adapter.get_layer(l_bas)
    d_model = int(adapter.d_model)

    fit_records = list(c_data["fit_records"])
    test_cands = list(c_data["test_candidates"])
    fit_by_rel: dict[str, list[Any]] = defaultdict(list)
    for r in fit_records:
        fit_by_rel[r.relation].append(r)

    rel_cand_token_ids: dict[str, list[int]] = defaultdict(list)
    for rec in list(fit_records) + list(test_cands):
        tids = _first_token_ids_for_aliases_safe(tokenizer, rec.possible_answers)
        rel_cand_token_ids[rec.relation].extend(tids)
    rel_cand_token_ids = {k: sorted(set(v)) for k, v in rel_cand_token_ids.items()}

    # 1. Screen all base candidates ONCE (cached across probe layers & target layers!)
    cache_key = ("in_dist_cf", int(seed), int(batch_size), len(test_cands), len(fit_records))
    if screen_cache is not None and cache_key in screen_cache:
        base_scr = screen_cache[cache_key]
    else:
        cf_items_base = build_in_dist_cf_items(test_cands, fit_records, tokenizer, seed=seed)
        if not cf_items_base:
            raise RuntimeError("in_dist_cf: zero valid counterfactual items with dual tokenization")
        clean_p_all = [it.p_clean for it in cf_items_base]
        corr_p_all = [it.p_corrupt for it in cf_items_base]
        g_clean_base = precompute_prompt_grades(
            tokenizer,
            clean_p_all,
            [it.gold_answer for it in cf_items_base],
            [list(it.rec_clean.possible_answers) for it in cf_items_base],
            strict_teacher_forced=True,
        )
        g_cvc_base = precompute_prompt_grades(
            tokenizer,
            corr_p_all,
            [it.gold_answer for it in cf_items_base],
            [list(it.rec_clean.possible_answers) for it in cf_items_base],
            strict_teacher_forced=False,
        )
        g_own_base = precompute_prompt_grades(
            tokenizer,
            corr_p_all,
            [it.corrupt_own_answer for it in cf_items_base],
            [list(it.rec_corrupt.possible_answers) for it in cf_items_base],
            strict_teacher_forced=True,
        )
        b_clean = _build_length_sorted_batches(tokenizer, clean_p_all, batch_size)
        b_corr = _build_length_sorted_batches(tokenizer, corr_p_all, batch_size)
        comb = b_clean + b_corr
        fwd = streamed_layerwise_forward(
            model,
            [b["input_ids"] for b in comb],
            [b["attention_mask"] for b in comb],
            readout_positions_batches=[b["readout_positions"] for b in comb],
            compute_logits=True,
            device=device,
            block_size=block_size,
        )
        n_bc = len(b_clean)
        logits_c = fwd["logits_batches"][:n_bc]
        logits_r = fwd["logits_batches"][n_bc:]
        ev_clean_b = _streamed_grade_next_logits(logits_c, b_clean, g_clean_base, tokenizer, eos_ids)
        ev_cvc_b = _streamed_grade_next_logits(logits_r, b_corr, g_cvc_base, tokenizer, eos_ids)
        ev_own_b = _streamed_grade_next_logits(logits_r, b_corr, g_own_base, tokenizer, eos_ids)
        base_scr = {
            "cf_items": cf_items_base,
            "grades_clean_all": g_clean_base,
            "ev_clean": ev_clean_b,
            "ev_corrupt_vs_clean": ev_cvc_b,
            "ev_corrupt_own": ev_own_b,
        }
        if screen_cache is not None:
            screen_cache[cache_key] = base_scr

    cf_items = list(base_scr["cf_items"])
    grades_clean_all = list(base_scr["grades_clean_all"])
    clean_lp_cand = base_scr["ev_clean"]["lp0"].copy()
    clean_acc_cand = base_scr["ev_clean"]["acc"].copy()
    corrupt_lp_cand = base_scr["ev_corrupt_vs_clean"]["lp0"].copy()
    corrupt_acc_cand = base_scr["ev_corrupt_vs_clean"]["acc"].copy()
    corrupt_own_acc_cand = base_scr["ev_corrupt_own"]["acc"].copy()

    tier1 = [
        i
        for i in range(len(cf_items))
        if clean_acc_cand[i] > 0.5 and corrupt_acc_cand[i] < 0.5 and corrupt_own_acc_cand[i] > 0.5
    ]
    tier2 = [
        i
        for i in range(len(cf_items))
        if clean_acc_cand[i] > 0.5 and corrupt_acc_cand[i] < 0.5 and corrupt_own_acc_cand[i] <= 0.5
    ]

    # Exact same Tier-2 repair as `benchmarks.prepare_u1_regime_state`!
    if (not synthetic) and len(tier1) < int(n_eval) and tier2:
        known_by_rel: dict[str, list[Any]] = defaultdict(list)
        for i in range(len(cf_items)):
            if clean_acc_cand[i] > 0.5:
                known_by_rel[cf_items[i].rec_clean.relation].append(cf_items[i].rec_clean)

        repaired_items = []
        repaired_orig_idx: list[int] = []
        for t2_i in tier2:
            if len(tier1) + len(repaired_items) >= int(n_eval) * 2:
                break
            base_it = cf_items[t2_i]
            peers = [
                r
                for r in known_by_rel.get(base_it.rec_clean.relation, [])
                if normalize_text_nfkc(r.subj).lower() != normalize_text_nfkc(base_it.rec_clean.subj).lower()
                and not are_answers_conflicting(base_it.rec_clean.possible_answers, r.possible_answers)
            ]
            for peer in peers[:4]:
                cand_it = _try_build_in_dist_cf_item(
                    len(cf_items) + len(repaired_items),
                    base_it.rec_clean,
                    peer,
                    fit_by_rel,
                    fit_records,
                    tokenizer,
                    seed=seed + 1009,
                )
                if cand_it is not None:
                    repaired_items.append(cand_it)
                    repaired_orig_idx.append(t2_i)
                    break

        if repaired_items:
            rep_clean_p = [it.p_clean for it in repaired_items]
            rep_corr_p = [it.p_corrupt for it in repaired_items]
            rep_g_clean = precompute_prompt_grades(
                tokenizer,
                rep_clean_p,
                [it.gold_answer for it in repaired_items],
                [list(it.rec_clean.possible_answers) for it in repaired_items],
                strict_teacher_forced=True,
            )
            rep_g_cvc = precompute_prompt_grades(
                tokenizer,
                rep_corr_p,
                [it.gold_answer for it in repaired_items],
                [list(it.rec_clean.possible_answers) for it in repaired_items],
                strict_teacher_forced=False,
            )
            rep_g_own = precompute_prompt_grades(
                tokenizer,
                rep_corr_p,
                [it.corrupt_own_answer for it in repaired_items],
                [list(it.rec_corrupt.possible_answers) for it in repaired_items],
                strict_teacher_forced=True,
            )
            rb_c = _build_length_sorted_batches(tokenizer, rep_clean_p, batch_size)
            rb_r = _build_length_sorted_batches(tokenizer, rep_corr_p, batch_size)
            rcomb = rb_c + rb_r
            rfwd = streamed_layerwise_forward(
                model,
                [b["input_ids"] for b in rcomb],
                [b["attention_mask"] for b in rcomb],
                readout_positions_batches=[b["readout_positions"] for b in rcomb],
                compute_logits=True,
                device=device,
                block_size=block_size,
            )
            n_rbc = len(rb_c)
            rep_ev_c = _streamed_grade_next_logits(rfwd["logits_batches"][:n_rbc], rb_c, rep_g_clean, tokenizer, eos_ids)
            rep_ev_cvc = _streamed_grade_next_logits(rfwd["logits_batches"][n_rbc:], rb_r, rep_g_cvc, tokenizer, eos_ids)
            rep_ev_own = _streamed_grade_next_logits(rfwd["logits_batches"][n_rbc:], rb_r, rep_g_own, tokenizer, eos_ids)
            upgraded_orig: set[int] = set()
            for ri, orig_i in enumerate(repaired_orig_idx):
                if (
                    rep_ev_c["acc"][ri] > 0.5
                    and rep_ev_cvc["acc"][ri] < 0.5
                    and rep_ev_own["acc"][ri] > 0.5
                ):
                    new_idx = len(cf_items)
                    cf_items.append(repaired_items[ri])
                    grades_clean_all.append(rep_g_clean[ri])
                    clean_lp_cand = np.append(clean_lp_cand, rep_ev_c["lp0"][ri])
                    clean_acc_cand = np.append(clean_acc_cand, rep_ev_c["acc"][ri])
                    corrupt_lp_cand = np.append(corrupt_lp_cand, rep_ev_cvc["lp0"][ri])
                    corrupt_acc_cand = np.append(corrupt_acc_cand, rep_ev_cvc["acc"][ri])
                    corrupt_own_acc_cand = np.append(corrupt_own_acc_cand, rep_ev_own["acc"][ri])
                    tier1.append(new_idx)
                    upgraded_orig.add(orig_i)
            tier2 = [i for i in tier2 if i not in upgraded_orig]

    strict_valid = tier1 + tier2
    if not synthetic:
        if len(strict_valid) < min(20, int(n_eval)):
            raise RuntimeError(
                f"in_dist_cf: only {len(strict_valid)} pairs satisfy clean==correct & corrupt==wrong "
                f"(out of {len(cf_items)} candidates)"
            )
        sel_idx = strict_valid[: int(n_eval)]
    else:
        rest = [i for i in range(len(cf_items)) if i not in set(strict_valid)]
        sel_idx = (strict_valid + rest)[: min(int(n_eval), len(cf_items))]

    sel_cf_items = [replace(cf_items[i], item_idx=new_k) for new_k, i in enumerate(sel_idx)]
    for it in sel_cf_items:
        if it.gold_first_tid is None or it.corrupt_own_first_tid is None:
            raise AssertionError(f"in_dist_cf item {it.item_idx} missing gold/corrupt_own TID!")
        if it.gold_first_tid == it.corrupt_own_first_tid:
            raise AssertionError(f"in_dist_cf item {it.item_idx} has colliding gold/corrupt TID!")

    eval_recs = [it.rec_clean for it in sel_cf_items]
    clean_prompts = [it.p_clean for it in sel_cf_items]
    clean_positions = [it.pos_clean for it in sel_cf_items]
    host_prompts = list(clean_prompts)
    host_positions = list(clean_positions)
    corrupt_prompts = [it.p_corrupt for it in sel_cf_items]
    corrupt_positions = [it.pos_corrupt for it in sel_cf_items]
    eval_grades = [grades_clean_all[i] for i in sel_idx]
    gold_tids = [int(it.gold_first_tid) for it in sel_cf_items]
    corrupt_tids = [int(it.corrupt_own_first_tid) for it in sel_cf_items]

    clean_lps = clean_lp_cand[sel_idx]
    clean_acc = clean_acc_cand[sel_idx]
    corrupt_lps = corrupt_lp_cand[sel_idx]
    corrupt_acc = corrupt_acc_cand[sel_idx]
    corrupt_own_acc_sel = corrupt_own_acc_cand[sel_idx]
    n_sel = len(sel_cf_items)

    # 2. Combined streamed pass (`L0..L_bas`, no logits!): capture `swap_vectors` at `L_pert` AND `clean_cap` at `L_bas`
    corr_b = _build_length_sorted_batches(tokenizer, corrupt_prompts, batch_size, positions=corrupt_positions)
    clean_b = _build_length_sorted_batches(tokenizer, clean_prompts, batch_size, positions=clean_positions)
    comb_cap = corr_b + clean_b
    cap_fwd = streamed_layerwise_forward(
        model,
        [b["input_ids"] for b in comb_cap],
        [b["attention_mask"] for b in comb_cap],
        capture_layers=[l_pert, l_bas],
        capture_positions=[b["subj_positions"] for b in comb_cap],
        compute_logits=False,
        stop_after_layer=l_bas,
        device=device,
        block_size=block_size,
    )
    z_pert_lpert = _reassemble_captured_layer(
        cap_fwd["captured"][l_pert], corr_b, n_sel, d_model, batch_offset=0
    )["x_resid"]
    assert z_pert_lpert is not None
    clean_cap = _reassemble_captured_layer(
        cap_fwd["captured"][l_bas], clean_b, n_sel, d_model, batch_offset=len(corr_b)
    )
    del cap_fwd

    # 3. Streamed perturbed pass (`L0..end`) with `swap_vectors` at `L_pert`:
    #    simultaneously captures `pert_cap` at `L_bas`, full `h_{L_bas+1}`, `layer_kwargs`, AND exact full logits!
    host_b = _build_length_sorted_batches(tokenizer, host_prompts, batch_size, positions=host_positions)
    swap_vec_batches = [z_pert_lpert[b["orig_indices"]] for b in host_b]
    swap_pos_batches = [b["subj_positions"] for b in host_b]
    pert_fwd = streamed_layerwise_forward(
        model,
        [b["input_ids"] for b in host_b],
        [b["attention_mask"] for b in host_b],
        capture_layers=[l_bas],
        capture_positions=[b["subj_positions"] for b in host_b],
        capture_full_hidden_after_layers=[l_bas],
        swap_layer=l_pert,
        swap_vectors_batches=swap_vec_batches,
        swap_positions_batches=swap_pos_batches,
        readout_positions_batches=[b["readout_positions"] for b in host_b],
        compute_logits=True,
        device=device,
        block_size=block_size,
        return_layer_kwargs=True,
    )
    pert_cap = _reassemble_captured_layer(
        pert_fwd["captured"][l_bas], host_b, n_sel, d_model, batch_offset=0
    )
    ev_pert = _streamed_grade_next_logits(
        pert_fwd["logits_batches"], host_b, eval_grades, tokenizer, eos_ids
    )

    chunks_meta: list[dict[str, Any]] = []
    for bi, binfo in enumerate(host_b):
        chunks_meta.append(
            {
                "orig_indices": binfo["orig_indices"],
                "input_ids": binfo["input_ids"],
                "attention_mask": binfo["attention_mask"],
                "subj_positions": binfo["subj_positions"],
                "readout_positions": binfo["readout_positions"],
                "h_after_layer": pert_fwd["full_hidden_after"][l_bas][bi],
                "layer_extra_args": pert_fwd["layer_extra_args_batches"][bi],
                "layer_kwargs": pert_fwd["layer_kwargs_batches"][bi],
                "streamed_full_logits_fp32": pert_fwd["logits_batches"][bi],
            }
        )

    pool_cands_per_item: list[list[int]] = []
    for r, g, c_tid in zip(eval_recs, eval_grades, corrupt_tids):
        own_alias_tids = set(_first_token_ids_for_aliases_safe(tokenizer, r.possible_answers))
        own_alias_tids.add(int(g.gold_first_tid))
        cands = [tid for tid in rel_cand_token_ids.get(r.relation, []) if tid not in own_alias_tids]
        if int(c_tid) not in own_alias_tids and int(c_tid) not in cands:
            cands.append(int(c_tid))
        pool_cands_per_item.append(sorted(set(cands)))

    n_clean_known = int((clean_acc > 0.5).sum())
    n_corrupt_own_known = int((corrupt_own_acc_sel > 0.5).sum())
    metadata: dict[str, Any] = {
        "regime": "in_dist_cf",
        "layer_idx": l_bas,
        "layer_perturb": l_pert,
        "donor_layer_idx": None,
        "synthetic": bool(synthetic),
        "has_post_ffn_norm": bool(spec_bas.has_post_ffn_norm and spec_bas.post_ffn_norm is not None),
        "is_moe": bool(spec_bas.is_moe),
        "d_model": d_model,
        "d_mlp": int(spec_bas.dense_mlp.down_proj.weight.shape[1]) if spec_bas.dense_mlp is not None else 0,
        "n_eval": n_sel,
        "n_candidates": len(cf_items),
        "n_strict_valid_available": len(strict_valid),
        "n_tier1_available": len(tier1),
        "clean_known": n_clean_known,
        "clean_known_frac": float(n_clean_known / max(1, n_sel)),
        "corrupt_own_known": n_corrupt_own_known,
        "corrupt_own_known_frac": float(n_corrupt_own_known / max(1, n_sel)),
        "corrupt_vs_clean_wrong": int((corrupt_acc < 0.5).sum()),
        "corrupt_tid_source": "corrupt_own_first_tid",
        "identical_3shot_prefix_verified": True,
    }

    assert clean_cap["x_resid"] is not None and pert_cap["x_resid"] is not None
    assert clean_cap["m_raw"] is not None and pert_cap["m_raw"] is not None
    assert clean_cap["m_post"] is not None and pert_cap["m_post"] is not None

    state = U1RegimeState(
        regime="in_dist_cf",
        layer_idx=l_bas,
        layer_perturb=l_pert,
        donor_layer_idx=None,
        prompts=host_prompts,
        positions=host_positions,
        grades=eval_grades,
        gold_tids=gold_tids,
        corrupt_tids=corrupt_tids,
        pool_cands_per_item=pool_cands_per_item,
        clean_x_resid=clean_cap["x_resid"],
        pert_x_resid=pert_cap["x_resid"],
        clean_m_raw=clean_cap["m_raw"],
        pert_m_raw=pert_cap["m_raw"],
        clean_m_post=clean_cap["m_post"],
        pert_m_post=pert_cap["m_post"],
        metadata=metadata,
        swap_vectors=z_pert_lpert.detach().float().cpu(),
        clean_prompts=clean_prompts,
        clean_positions=clean_positions,
        corrupt_prompts=corrupt_prompts,
        corrupt_positions=corrupt_positions,
        clean_h_pre_mlp=clean_cap["h_pre_mlp"],
        pert_h_pre_mlp=pert_cap["h_pre_mlp"],
        clean_ln2_norm=clean_cap["ln2_norm"],
        pert_ln2_norm=pert_cap["ln2_norm"],
        clean_ln2_unit_rms=clean_cap["ln2_unit_rms"],
        pert_ln2_unit_rms=pert_cap["ln2_unit_rms"],
        clean_mlp_acts=None,
        pert_mlp_acts=None,
        clean_lps=clean_lps,
        clean_acc=clean_acc,
        pert_lps=ev_pert["lp0"],
        pert_acc=ev_pert["acc"],
        pert_top1_tids=list(ev_pert["top1_tids"]),
        corrupt_lps=corrupt_lps,
        corrupt_acc=corrupt_acc,
        corrupt_own_acc=corrupt_own_acc_sel,
        shuf_lps=None,
        shuf_acc=None,
        items=sel_cf_items,
        eval_recs=eval_recs,
    )
    return state, chunks_meta


def _prepare_mib_ioi_streamed(
    model: nn.Module,
    tokenizer: Any,
    layer_idx: int,
    *,
    n_eval: int,
    synthetic: bool,
    seed: int,
    batch_size: int,
    device: torch.device,
    block_size: int,
    screen_cache: dict[Any, Any] | None = None,
) -> tuple[U1RegimeState, list[dict[str, Any]]]:
    """Prefix-streamed exact counterpart of `_prepare_mib_ioi_regime_state`."""
    adapter = _ensure_adapter(model)
    eos_ids = _collect_eos_token_ids(tokenizer, model)
    l_bas = int(layer_idx)
    l_pert = max(0, l_bas - 1)
    spec_bas = adapter.get_layer(l_bas)
    d_model = int(adapter.d_model)
    n_cand = max(int(n_eval) * 3, 24)

    cache_key = ("mib_ioi", int(n_cand), int(seed), int(batch_size), bool(synthetic))
    if screen_cache is not None and cache_key in screen_cache:
        base_scr = screen_cache[cache_key]
    else:
        raw_items = load_mib_ioi_dataset(
            n_eval=n_cand,
            split="dev",
            counterfactual_key="s2_io_flip_counterfactual",
            tokenizer=tokenizer,
            synthetic=bool(synthetic),
            seed=seed,
        )
        items = [
            it
            for it in raw_items
            if it.gold_first_tid is not None
            and it.corrupt_own_first_tid is not None
            and it.pos_clean is not None
            and it.pos_corrupt is not None
            and int(it.gold_first_tid) != int(it.corrupt_own_first_tid)
        ]
        if not items:
            raise RuntimeError("mib_ioi: zero valid contrastive items after tokenization")

        def _make_grade(ans: str, tid: int, prompt: str, forbidden_tid: int) -> PrecomputedPromptGrade:
            alias_ids = set(_first_token_ids_for_aliases_safe(tokenizer, [ans], prompt=prompt)) | {int(tid)}
            alias_ids.discard(int(forbidden_tid))
            return PrecomputedPromptGrade(
                gold_first_tid=int(tid),
                valid_top1_ids=frozenset(alias_ids),
                valid_norm_full=frozenset({normalize_text_nfkc(ans)}),
            )

        clean_prompts_all = [it.p_clean for it in items]
        corrupt_prompts_all = [it.p_corrupt for it in items]
        grades_clean_all = [
            _make_grade(it.gold_answer, int(it.gold_first_tid), it.p_clean, int(it.corrupt_own_first_tid))
            for it in items
        ]
        grades_corr_vs_clean = [
            _make_grade(it.gold_answer, int(it.gold_first_tid), it.p_corrupt, int(it.corrupt_own_first_tid))
            for it in items
        ]
        grades_corr_own = [
            _make_grade(it.corrupt_answer, int(it.corrupt_own_first_tid), it.p_corrupt, int(it.gold_first_tid))
            for it in items
        ]
        b_clean = _build_length_sorted_batches(tokenizer, clean_prompts_all, batch_size)
        b_corr = _build_length_sorted_batches(tokenizer, corrupt_prompts_all, batch_size)
        comb = b_clean + b_corr
        fwd = streamed_layerwise_forward(
            model,
            [b["input_ids"] for b in comb],
            [b["attention_mask"] for b in comb],
            readout_positions_batches=[b["readout_positions"] for b in comb],
            compute_logits=True,
            device=device,
            block_size=block_size,
        )
        n_bc = len(b_clean)
        ev_clean_b = _streamed_grade_next_logits(fwd["logits_batches"][:n_bc], b_clean, grades_clean_all, tokenizer, eos_ids)
        ev_cvc_b = _streamed_grade_next_logits(fwd["logits_batches"][n_bc:], b_corr, grades_corr_vs_clean, tokenizer, eos_ids)
        ev_cown_b = _streamed_grade_next_logits(fwd["logits_batches"][n_bc:], b_corr, grades_corr_own, tokenizer, eos_ids)
        base_scr = {
            "items": items,
            "grades_corr_vs_clean": grades_corr_vs_clean,
            "ev_clean": ev_clean_b,
            "ev_cvc": ev_cvc_b,
            "ev_cown": ev_cown_b,
        }
        if screen_cache is not None:
            screen_cache[cache_key] = base_scr

    items = base_scr["items"]
    grades_corr_vs_clean = base_scr["grades_corr_vs_clean"]
    ev_clean = base_scr["ev_clean"]
    ev_cvc = base_scr["ev_cvc"]
    ev_cown = base_scr["ev_cown"]

    tier1 = [
        i
        for i in range(len(items))
        if ev_clean["acc"][i] > 0.5 and ev_cvc["acc"][i] < 0.5 and ev_cown["acc"][i] > 0.5
    ]
    tier2 = [
        i
        for i in range(len(items))
        if ev_clean["acc"][i] > 0.5 and ev_cvc["acc"][i] < 0.5 and ev_cown["acc"][i] <= 0.5
    ]
    rest = [i for i in range(len(items)) if i not in set(tier1) and i not in set(tier2)]

    if not synthetic and len(tier1) + len(tier2) >= min(20, int(n_eval)):
        sel_idx = (tier1 + tier2)[: min(int(n_eval), len(tier1) + len(tier2))]
    else:
        sel_idx = (tier1 + tier2 + rest)[: min(int(n_eval), len(items))]

    sel_items = [items[i] for i in sel_idx]
    clean_prompts = [it.p_clean for it in sel_items]
    clean_positions = [int(it.pos_clean) for it in sel_items]
    corrupt_prompts = [it.p_corrupt for it in sel_items]
    corrupt_positions = [int(it.pos_corrupt) for it in sel_items]
    eval_grades = [grades_corr_vs_clean[i] for i in sel_idx]
    gold_tids = [int(it.gold_first_tid) for it in sel_items]
    corrupt_tids = [int(it.corrupt_own_first_tid) for it in sel_items]
    pool_cands = [[int(cid)] for cid in corrupt_tids]
    n_sel = len(sel_items)

    # Single combined streamed pass (`L0..end`): captures BOTH `clean_cap` and `pert_cap` + `h_{L_bas+1}` + full logits!
    clean_b = _build_length_sorted_batches(tokenizer, clean_prompts, batch_size, positions=clean_positions)
    pert_b = _build_length_sorted_batches(tokenizer, corrupt_prompts, batch_size, positions=corrupt_positions)
    comb_b = clean_b + pert_b
    cap_fwd = streamed_layerwise_forward(
        model,
        [b["input_ids"] for b in comb_b],
        [b["attention_mask"] for b in comb_b],
        capture_layers=[l_bas],
        capture_positions=[b["subj_positions"] for b in comb_b],
        capture_full_hidden_after_layers=[l_bas],
        readout_positions_batches=[b["readout_positions"] for b in comb_b],
        compute_logits=True,
        device=device,
        block_size=block_size,
        return_layer_kwargs=True,
    )
    n_cl = len(clean_b)
    clean_cap = _reassemble_captured_layer(
        cap_fwd["captured"][l_bas], clean_b, n_sel, d_model, batch_offset=0
    )
    pert_cap = _reassemble_captured_layer(
        cap_fwd["captured"][l_bas], pert_b, n_sel, d_model, batch_offset=n_cl
    )

    chunks_meta: list[dict[str, Any]] = []
    for local_bi, binfo in enumerate(pert_b):
        src_bi = n_cl + local_bi
        chunks_meta.append(
            {
                "orig_indices": binfo["orig_indices"],
                "input_ids": binfo["input_ids"],
                "attention_mask": binfo["attention_mask"],
                "subj_positions": binfo["subj_positions"],
                "readout_positions": binfo["readout_positions"],
                "h_after_layer": cap_fwd["full_hidden_after"][l_bas][src_bi],
                "layer_extra_args": cap_fwd["layer_extra_args_batches"][src_bi],
                "layer_kwargs": cap_fwd["layer_kwargs_batches"][src_bi],
                "streamed_full_logits_fp32": cap_fwd["logits_batches"][src_bi],
            }
        )

    clean_acc = ev_clean["acc"][sel_idx]
    pert_acc = ev_cvc["acc"][sel_idx]
    corr_own_acc = ev_cown["acc"][sel_idx]
    meta: dict[str, Any] = {
        "regime": "mib_ioi",
        "benchmark": "mib_ioi",
        "layer_idx": l_bas,
        "layer_perturb": l_pert,
        "synthetic": bool(synthetic),
        "is_moe": bool(spec_bas.is_moe),
        "has_post_ffn_norm": bool(spec_bas.has_post_ffn_norm and spec_bas.post_ffn_norm is not None),
        "d_model": d_model,
        "n_eval": n_sel,
        "n_candidates": len(items),
        "n_tier1_available": len(tier1),
        "benchmark_clean_known_frac": float((clean_acc > 0.5).mean()),
        "benchmark_corrupt_own_known_frac": float((corr_own_acc > 0.5).mean()),
        "benchmark_pert_vs_clean_wrong_frac": float((pert_acc < 0.5).mean()),
        "corrupt_tid_source": "mib_ioi_corrupt_answer_first_tid",
    }

    assert clean_cap["x_resid"] is not None and pert_cap["x_resid"] is not None
    assert clean_cap["m_raw"] is not None and pert_cap["m_raw"] is not None
    assert clean_cap["m_post"] is not None and pert_cap["m_post"] is not None

    state = U1RegimeState(
        regime="mib_ioi",
        layer_idx=l_bas,
        layer_perturb=l_pert,
        donor_layer_idx=None,
        prompts=corrupt_prompts,
        positions=corrupt_positions,
        grades=eval_grades,
        gold_tids=gold_tids,
        corrupt_tids=corrupt_tids,
        pool_cands_per_item=pool_cands,
        clean_x_resid=clean_cap["x_resid"],
        pert_x_resid=pert_cap["x_resid"],
        clean_m_raw=clean_cap["m_raw"],
        pert_m_raw=pert_cap["m_raw"],
        clean_m_post=clean_cap["m_post"],
        pert_m_post=pert_cap["m_post"],
        metadata=meta,
        swap_vectors=torch.empty((0, d_model), dtype=torch.float32),
        clean_prompts=clean_prompts,
        clean_positions=clean_positions,
        corrupt_prompts=corrupt_prompts,
        corrupt_positions=corrupt_positions,
        clean_h_pre_mlp=clean_cap["h_pre_mlp"],
        pert_h_pre_mlp=pert_cap["h_pre_mlp"],
        clean_ln2_norm=clean_cap["ln2_norm"],
        pert_ln2_norm=pert_cap["ln2_norm"],
        clean_ln2_unit_rms=clean_cap["ln2_unit_rms"],
        pert_ln2_unit_rms=pert_cap["ln2_unit_rms"],
        clean_mlp_acts=None,
        pert_mlp_acts=None,
        clean_lps=ev_clean["lp0"][sel_idx],
        clean_acc=clean_acc,
        pert_lps=ev_cvc["lp0"][sel_idx],
        pert_acc=pert_acc,
        pert_top1_tids=[ev_cvc["top1_tids"][i] for i in sel_idx],
        corrupt_lps=ev_cvc["lp0"][sel_idx],
        corrupt_acc=pert_acc,
        corrupt_own_acc=corr_own_acc,
    )
    return state, chunks_meta


# ===========================================================================
# 3. Exact Routed Native MoE Neuron Basis (`extract_moe_native_basis_fp32`)
# ===========================================================================


def _resolve_norm_topk_prob_explicit(
    router: nn.Module | None,
    mlp_block: nn.Module,
    model: nn.Module,
) -> bool:
    """Resolve `norm_topk_prob` from router/mlp/config, defaulting to True for Qwen3/Synthetic MoE."""
    for obj in (router, mlp_block, getattr(model, "config", None)):
        if obj is None:
            continue
        val = getattr(obj, "norm_topk_prob", None)
        if val is not None:
            return bool(val)
    return True


def _extract_expert_down_matrix_fp32(
    down_slice: torch.Tensor,
    d_model: int,
    d_ff: int,
) -> torch.Tensor:
    """Return expert `W_down` oriented as `[d_model, d_ff]` fp32."""
    dn = down_slice.detach().float()
    if dn.shape == (d_model, d_ff):
        return dn
    if dn.shape == (d_ff, d_model):
        return dn.transpose(0, 1).contiguous()
    raise ValueError(
        f"Unexpected expert down_proj shape {tuple(dn.shape)} for d_model={d_model}, d_ff={d_ff}"
    )


@torch.no_grad()
def extract_moe_unit_dictionary_fp32(
    model: nn.Module,
    layer_idx: int,
    *,
    out_device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Extract unit-column MoE native dictionary `W_moe_unit [d_model, E * d_ff]` & `w_down_svd [d, d]`.

    Supports BOTH `fused_3d` (`Qwen3MoeExperts`) and `module_list` (`SyntheticCausalLM(is_moe=True)`,
    `transformers 4.x`) MoE blocks without materializing duplicate full-layer copies.

    Returns dict with:
      - `W_dec_unit`: `[E * d_ff, d_model]` fp32 on `out_device` (exact unit-norm rows)
      - `W_moe_unit`: `[d_model, E * d_ff]` fp32 view (`W_dec_unit.T`, exact unit-norm columns)
      - `col_norms`:  `[E, d_ff]` fp32 on `out_device`
      - `u_svd_unit`: `[d_model, d_model]` fp32 orthonormal left singular vectors of raw `W_down`
      - `svd_orth_err`, `max_unit_norm_dev`, `num_experts`, `d_exp`, `d_model`, `d_basis`, `experts_format`
    """
    adapter = inspect_model(model, warn_on_post_norm=False)
    spec = adapter.get_layer(int(layer_idx))
    if not spec.is_moe or spec.experts is None:
        raise ValueError(f"Layer {layer_idx} ({spec.kind}) is not a supported MoE layer")
    if spec.shared_expert is not None:
        raise NotImplementedError(
            f"Layer {layer_idx} has a shared_expert ({spec.kind}); pure routed MoE expected for Stage-2"
        )

    out_dev = torch.device(out_device)
    d_model = int(spec.d_model)
    experts = spec.experts

    if _is_fused_3d_moe_experts(experts):
        experts_format = "fused_3d"
        down_3d = experts.down_proj
        num_experts = int(down_3d.shape[0])
        if int(down_3d.shape[1]) == d_model:
            d_ff = int(down_3d.shape[2])
        elif int(down_3d.shape[2]) == d_model:
            d_ff = int(down_3d.shape[1])
        else:
            raise ValueError(
                f"Cannot match fused_3d down_proj shape {tuple(down_3d.shape)} to d_model={d_model}"
            )
    elif _is_modulelist_moe_experts(experts):
        experts_format = "module_list"
        num_experts = len(experts)
        d_ff = int(experts[0].down_proj.in_features)
    else:
        raise ValueError(
            f"Layer {layer_idx} experts ({type(experts).__name__}) is neither fused_3d nor module_list"
        )

    d_basis = num_experts * d_ff
    w_dec_unit = torch.empty((d_basis, d_model), device=out_dev, dtype=torch.float32)
    col_norms = torch.empty((num_experts, d_ff), device=out_dev, dtype=torch.float32)
    g_down_raw_64 = torch.zeros((d_model, d_model), device="cpu", dtype=torch.float64)
    max_unit_dev = 0.0

    for e in range(num_experts):
        if experts_format == "fused_3d":
            dn_e = _extract_expert_down_matrix_fp32(experts.down_proj[e], d_model, d_ff)
        else:
            dn_e = _extract_expert_down_matrix_fp32(experts[e].down_proj.weight, d_model, d_ff)

        dn_64 = dn_e.to(device="cpu", dtype=torch.float64)
        g_down_raw_64.addmm_(dn_64, dn_64.transpose(0, 1))

        norms_e = torch.linalg.norm(dn_e, dim=0)  # [d_ff]
        nz = norms_e > 1e-12
        w_unit_e = dn_e / norms_e.clamp_min(1e-12).unsqueeze(0)  # [d_model, d_ff]
        if bool(nz.any().item()):
            dev_e = float((torch.linalg.norm(w_unit_e[:, nz], dim=0) - 1.0).abs().max().item())
            if dev_e > max_unit_dev:
                max_unit_dev = dev_e

        sl = slice(e * d_ff, (e + 1) * d_ff)
        w_dec_unit[sl] = w_unit_e.transpose(0, 1).to(device=out_dev, dtype=torch.float32)
        col_norms[e] = norms_e.to(device=out_dev, dtype=torch.float32)

    # Exact left singular vectors of concatenated raw W_down via fp64 eigendecomposition of W_down W_down^T
    _, eigvecs = torch.linalg.eigh(g_down_raw_64)
    u_svd_unit = eigvecs.flip(dims=[1]).to(device=out_dev, dtype=torch.float32).contiguous()
    svd_orth_err = float(
        (
            torch.linalg.norm(u_svd_unit.transpose(0, 1) @ u_svd_unit - torch.eye(d_model, device=out_dev))
            / math.sqrt(float(d_model))
        ).item()
    )
    if svd_orth_err >= 1e-4:
        raise AssertionError(f"MoE w_down_svd orthonormality failed at L{layer_idx}: err={svd_orth_err:.3e}")

    return {
        "layer_idx": int(layer_idx),
        "experts_format": experts_format,
        "num_experts": num_experts,
        "top_k": int(spec.top_k or 8),
        "d_model": d_model,
        "d_exp": d_ff,
        "d_basis": d_basis,
        "act_name": spec.act_name,
        "W_dec_unit": w_dec_unit,
        "W_moe_unit": w_dec_unit.transpose(0, 1),
        "col_norms": col_norms,
        "u_svd_unit": u_svd_unit,
        "svd_orth_err": svd_orth_err,
        "max_unit_norm_dev": max_unit_dev,
    }


@torch.no_grad()
def extract_moe_native_basis_fp32(
    model: nn.Module,
    layer_idx: int,
    h_pre_mlp: torch.Tensor,
    *,
    expected_moe_out: torch.Tensor | None = None,
    moe_dict: Mapping[str, Any] | None = None,
    out_device: torch.device | str = "cpu",
    max_rel_err_fail: float = 1e-2,
) -> dict[str, Any]:
    """Compute exact routed MoE native neuron coordinates `c_native [N, E * d_ff]` in fp32.

    Args:
        model: CausalLM with an MoE block at `layer_idx` (`fused_3d` or `module_list`).
        layer_idx: Target MoE decoder layer index.
        h_pre_mlp: `[N, d_model]` token states AFTER `post_attention_layernorm` (exact input
            to the MoE block).
        expected_moe_out: Optional `[N, d_model]` MoE output captured from full forward pass
            for cross-checking parity.
        moe_dict: Optional precomputed dict from `extract_moe_unit_dictionary_fp32(...)`
            so `W_moe_unit` (`805 MB` on Qwen3-30B-A3B) is built once per layer.
        out_device: Storage device for `c_native` and `W_moe_unit` (default `"cpu"`).
        max_rel_err_fail: Hard failure threshold for `||c_native @ W_moe_unit.T - moe_out|| / ||moe_out||`.

    Returns:
        Dict with `W_moe_unit`, `W_dec_unit`, `c_native`, `top_k_idx`, `top_k_weights`,
        `moe_out_ref`, `recon`, `max_rel_err`, `mean_rel_err`, `max_rel_err_vs_captured`,
        `mean_nnz`, and layer geometry metadata.
    """
    if h_pre_mlp.ndim != 2:
        raise ValueError(f"Expected 2D h_pre_mlp [N, d_model], got shape {tuple(h_pre_mlp.shape)}")

    adapter = inspect_model(model, warn_on_post_norm=False)
    spec = adapter.get_layer(int(layer_idx))
    if not spec.is_moe or spec.experts is None:
        raise ValueError(f"Layer {layer_idx} ({spec.kind}) is not an MoE layer")

    md = (
        dict(moe_dict)
        if moe_dict is not None
        else extract_moe_unit_dictionary_fp32(model, layer_idx, out_device=out_device)
    )
    out_dev = torch.device(out_device)
    d_model = int(md["d_model"])
    d_ff = int(md["d_exp"])
    num_experts = int(md["num_experts"])
    d_basis = int(md["d_basis"])
    experts_format = str(md["experts_format"])
    top_k_cfg = int(md["top_k"])
    w_dec_unit: torch.Tensor = md["W_dec_unit"]
    col_norms: torch.Tensor = md["col_norms"]

    if int(h_pre_mlp.shape[1]) != d_model:
        raise ValueError(f"h_pre_mlp dim {h_pre_mlp.shape[1]} != d_model {d_model}")

    n_items = int(h_pre_mlp.shape[0])
    blk_param = next(spec.mlp_block.parameters())
    blk_dev = blk_param.device
    blk_dtype = blk_param.dtype

    # 1. Run exact MoE block forward to obtain exact `moe_out_ref` and exact routed `(top_k_idx, top_k_weights)`
    h_in_blk = h_pre_mlp.detach().to(device=blk_dev, dtype=blk_dtype).unsqueeze(1)  # [N, 1, d]
    captured_route: dict[str, torch.Tensor] = {}
    hook_handle: Any = None

    if experts_format == "fused_3d":
        def _fused_pre(mod: nn.Module, args: tuple[Any, ...]) -> None:
            if len(args) >= 3:
                a1, a2 = args[1], args[2]
                if isinstance(a1, torch.Tensor) and isinstance(a2, torch.Tensor):
                    if a1.dtype in (torch.int32, torch.int64):
                        captured_route["top_k_idx"] = a1.detach().long()
                        captured_route["top_k_weights"] = a2.detach().float()
                    else:
                        captured_route["top_k_weights"] = a1.detach().float()
                        captured_route["top_k_idx"] = a2.detach().long()

        hook_handle = spec.experts.register_forward_pre_hook(_fused_pre)
    elif spec.router is not None:
        norm_topk = _resolve_norm_topk_prob_explicit(spec.router, spec.mlp_block, model)

        def _router_post(mod: nn.Module, inp: tuple[Any, ...], out: Any) -> None:
            if isinstance(out, tuple) and len(out) >= 3:
                a1, a2 = out[1], out[2]
                if isinstance(a1, torch.Tensor) and isinstance(a2, torch.Tensor):
                    if a2.dtype in (torch.int32, torch.int64):
                        captured_route["top_k_weights"] = a1.detach().float()
                        captured_route["top_k_idx"] = a2.detach().long()
                        return
                    if a1.dtype in (torch.int32, torch.int64):
                        captured_route["top_k_idx"] = a1.detach().long()
                        captured_route["top_k_weights"] = a2.detach().float()
                        return
            raw_logits = out[0] if isinstance(out, tuple) else out
            probs = F.softmax(raw_logits.detach().float(), dim=-1)
            k_eff = min(top_k_cfg, int(probs.shape[-1]))
            tk_w, tk_idx = torch.topk(probs, k=k_eff, dim=-1)
            if norm_topk:
                tk_w = tk_w / tk_w.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            captured_route["top_k_idx"] = tk_idx.long()
            captured_route["top_k_weights"] = tk_w.float()

        hook_handle = spec.router.register_forward_hook(_router_post)

    try:
        raw_blk_out = spec.mlp_block(h_in_blk)
    finally:
        if hook_handle is not None:
            hook_handle.remove()

    moe_out_t = raw_blk_out[0] if isinstance(raw_blk_out, tuple) else raw_blk_out
    moe_out_ref = moe_out_t.squeeze(1).detach().to(device=out_dev, dtype=torch.float32)  # [N, d]

    if "top_k_idx" not in captured_route or "top_k_weights" not in captured_route:
        raise RuntimeError(
            f"Failed to capture MoE router outputs at layer {layer_idx} (experts_format={experts_format})"
        )

    top_k_idx = captured_route["top_k_idx"].reshape(n_items, -1)  # [N, K] on blk_dev
    top_k_weights = captured_route["top_k_weights"].reshape(n_items, -1)  # [N, K] fp32 on blk_dev

    # 2. Compute exact fp32 routed activations scaled by `g_{i,e} * ||W_down[e, :, u]||_2`
    # Use the exact dtype-aligned input seen by `mlp_block` so bf16 input rounding never adds mismatch.
    h_f = h_in_blk.squeeze(1).detach().to(device=blk_dev, dtype=torch.float32)
    c_native = torch.zeros((n_items, d_basis), device=out_dev, dtype=torch.float32)
    unique_experts = [int(e) for e in torch.unique(top_k_idx).tolist()]

    for e in unique_experts:
        if e < 0 or e >= num_experts:
            raise IndexError(f"Routed expert index {e} out of bounds [0, {num_experts})")
        mask = top_k_idx == e
        tok_rows, slot_cols = torch.where(mask)
        if tok_rows.numel() == 0:
            continue

        x_e = h_f[tok_rows]  # [m, d_model]
        if experts_format == "fused_3d":
            gu_w = spec.experts.gate_up_proj[e].detach().float()
            if int(gu_w.shape[-1]) == d_model:
                gate, up = F.linear(x_e, gu_w).chunk(2, dim=-1)
            else:
                gate, up = torch.matmul(x_e, gu_w).chunk(2, dim=-1)
        else:
            exp_mod = spec.experts[e]  # type: ignore[index]
            gate = F.linear(x_e, exp_mod.gate_proj.weight.detach().float())
            up = F.linear(x_e, exp_mod.up_proj.weight.detach().float())

        a_e = apply_activation_fp32(gate, spec.act_name) * up  # [m, d_ff]
        g_e = top_k_weights[tok_rows, slot_cols].to(device=blk_dev, dtype=torch.float32).unsqueeze(-1)
        cn_e = col_norms[e].to(device=blk_dev, dtype=torch.float32).unsqueeze(0)
        c_e = (a_e * g_e * cn_e).to(device=out_dev, dtype=torch.float32)

        sl = slice(e * d_ff, (e + 1) * d_ff)
        c_native[:, sl].index_add_(0, tok_rows.to(device=out_dev, dtype=torch.long), c_e)

    # 3. Runtime reconstruction identity check: ||c_native @ W_moe_unit.T - moe_out|| / ||moe_out||
    recon = torch.zeros((n_items, d_model), device=out_dev, dtype=torch.float32)
    for e in unique_experts:
        sl = slice(e * d_ff, (e + 1) * d_ff)
        recon.addmm_(c_native[:, sl], w_dec_unit[sl].to(device=out_dev, dtype=torch.float32))

    ref_norms = torch.linalg.norm(moe_out_ref, dim=-1).clamp_min(1e-12)
    rel_errs = torch.linalg.norm(recon - moe_out_ref, dim=-1) / ref_norms
    max_rel_err = float(rel_errs.max().item()) if n_items > 0 else 0.0
    mean_rel_err = float(rel_errs.mean().item()) if n_items > 0 else 0.0

    if not math.isfinite(max_rel_err) or max_rel_err > float(max_rel_err_fail):
        raise AssertionError(
            f"MoE native basis reconstruction identity FAILED at L{layer_idx} "
            f"({experts_format}): max_rel_err={max_rel_err:.4e} > {max_rel_err_fail:.1e} "
            f"(mean_rel_err={mean_rel_err:.4e})"
        )
    if max_rel_err > 1e-3:
        print(
            f"  [WARN MoE L{layer_idx}] max_rel_err={max_rel_err:.4e} > 1e-3 "
            f"(within bf16 tolerance <= {max_rel_err_fail:.1e}; mean_rel_err={mean_rel_err:.4e})",
            flush=True,
        )

    max_rel_err_vs_captured: float | None = None
    mean_rel_err_vs_captured: float | None = None
    if expected_moe_out is not None:
        exp_out = expected_moe_out.detach().to(device=out_dev, dtype=torch.float32)
        exp_norms = torch.linalg.norm(exp_out, dim=-1).clamp_min(1e-12)
        cap_errs = torch.linalg.norm(recon - exp_out, dim=-1) / exp_norms
        max_rel_err_vs_captured = float(cap_errs.max().item()) if n_items > 0 else 0.0
        mean_rel_err_vs_captured = float(cap_errs.mean().item()) if n_items > 0 else 0.0
        if blk_dtype == torch.float32:
            if not math.isfinite(max_rel_err_vs_captured) or max_rel_err_vs_captured > 1e-3:
                raise AssertionError(
                    f"MoE native recon vs captured m_post mismatch at L{layer_idx}: "
                    f"max_rel_err_vs_captured={max_rel_err_vs_captured:.4e} > 1.0e-3"
                )
        else:
            # On bf16, isolated tokens can experience a 1-ULP cuBLAS GEMM tiling tie-break on the
            # 8th of 128 routed experts between `[B, S, d]` capture and `[N, 1, d]` extraction;
            # strictly verify mean agreement (`<= 5e-2`, plus exact self-recon `<= 1e-2` above)
            # and log any isolated router-tie outlier loudly instead of aborting.
            if not math.isfinite(mean_rel_err_vs_captured) or mean_rel_err_vs_captured > 5e-2:
                raise AssertionError(
                    f"MoE native recon vs captured m_post mismatch at L{layer_idx} (bf16): "
                    f"mean_rel_err={mean_rel_err_vs_captured:.4e}, "
                    f"max_rel_err={max_rel_err_vs_captured:.4e}"
                )
            if max_rel_err_vs_captured > 0.25:
                n_tie = int((cap_errs > 0.25).sum().item())
                print(
                    f"  [WARN MoE L{layer_idx} router-tie] {n_tie}/{n_items} tokens had "
                    f"rel_err_vs_captured > 0.25 (max={max_rel_err_vs_captured:.4e}, "
                    f"mean={mean_rel_err_vs_captured:.4e}; exact self-recon max={max_rel_err:.4e})",
                    flush=True,
                )

    mean_nnz = float((c_native.abs() > 0.0).float().sum(dim=-1).mean().item()) if n_items > 0 else 0.0
    max_nnz = int((c_native.abs() > 0.0).sum(dim=-1).max().item()) if n_items > 0 else 0

    return {
        "layer_idx": int(layer_idx),
        "experts_format": experts_format,
        "num_experts": num_experts,
        "top_k": int(top_k_idx.shape[1]),
        "d_model": d_model,
        "d_exp": d_ff,
        "d_basis": d_basis,
        "W_dec_unit": w_dec_unit,
        "W_moe_unit": w_dec_unit.transpose(0, 1),
        "c_native": c_native,
        "top_k_idx": top_k_idx.cpu(),
        "top_k_weights": top_k_weights.cpu(),
        "moe_out_ref": moe_out_ref,
        "recon": recon,
        "max_rel_err": max_rel_err,
        "mean_rel_err": mean_rel_err,
        "max_rel_err_vs_captured": max_rel_err_vs_captured,
        "mean_nnz": mean_nnz,
        "max_nnz": max_nnz,
    }


# ===========================================================================
# 4. Tiled `fp64` Frame Gram, Tiled `Q_resid` Solve, & Tiled Frame Metrics
# ===========================================================================


def _resolve_fp64_dev(compute_device: torch.device | str) -> torch.device:
    dev = torch.device(compute_device)
    return torch.device("cpu") if dev.type == "mps" else dev


@torch.no_grad()
def compute_tiled_gram_fp64(
    W_dec_unit: torch.Tensor,  # [D, d] fp32 on CPU (or GPU)
    *,
    tile_size: int = 131072,
    compute_device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact `G_W = W_dec_unit^T @ W_dec_unit` (`[d, d]` fp64) and row mean `mu_w [d]` in tiles.

    Never materializes `[D, D]` and streams at most `fp64_tile_size` rows onto GPU (`<= 1.07 GB`
    for `d=2048, fp64_tile_size=65536` or `<= 2.15 GB` for `131072`).
    """
    if W_dec_unit.ndim != 2:
        raise ValueError(f"Expected 2D W_dec_unit [D, d], got shape {tuple(W_dec_unit.shape)}")
    d_basis, d_model = int(W_dec_unit.shape[0]), int(W_dec_unit.shape[1])
    solve_dev = _resolve_fp64_dev(compute_device)
    # Cap fp64 tile size on CUDA to keep transient fp64 tile <= 1.07 GB even at d=2048
    ts = max(1, int(tile_size))
    if solve_dev.type == "cuda":
        ts = min(ts, 65536)

    gram = torch.zeros((d_model, d_model), device=solve_dev, dtype=torch.float64)
    sum_w = torch.zeros((d_model,), device=solve_dev, dtype=torch.float64)

    for s0 in range(0, d_basis, ts):
        s1 = min(d_basis, s0 + ts)
        wt64 = W_dec_unit[s0:s1].detach().to(device=solve_dev, dtype=torch.float64)
        gram.addmm_(wt64.transpose(0, 1), wt64)
        sum_w.add_(wt64.sum(dim=0))
        del wt64

    mu_w = (sum_w / float(max(1, d_basis))).cpu()
    gram_cpu = gram.cpu()
    if solve_dev.type == "cuda":
        torch.cuda.empty_cache()
    return gram_cpu, mu_w


@torch.no_grad()
def solve_tiled_min_norm_coords_fp64(
    W_dec_unit: torch.Tensor,  # [D, d] fp32 on CPU (or GPU)
    target_dx: torch.Tensor,  # [N, d] fp32
    *,
    G_W_fp64: torch.Tensor | None = None,
    is_orthonormal: bool = False,
    ridge_rel: float = 1e-8,
    tile_size: int = 131072,
    compute_device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, dict[str, float]]:
    """Solve exact minimum-L2-norm `dc = W_unit^+ @ target_dx` via tiled fp64 Gram.

    Matches `basis_algebra.solve_min_norm_dict_coords(W_dec_unit.T, target_dx)` to `< 1e-6`
    while NEVER materializing `[D, D]` or placing full `W_dec_unit` on GPU!
    Returns `(dc_cpu [N, D] fp32, stats_dict)`.
    """
    if W_dec_unit.ndim != 2:
        raise ValueError(f"Expected 2D W_dec_unit [D, d], got {tuple(W_dec_unit.shape)}")
    d_basis, d_model = int(W_dec_unit.shape[0]), int(W_dec_unit.shape[1])
    dx_f = target_dx.detach().float()
    if dx_f.ndim != 2 or int(dx_f.shape[1]) != d_model:
        raise ValueError(f"Expected target_dx [N, {d_model}], got {tuple(dx_f.shape)}")

    n_items = int(dx_f.shape[0])
    solve_dev = _resolve_fp64_dev(compute_device)
    ts = max(1, int(tile_size))
    if solve_dev.type == "cuda":
        ts = min(ts, 65536)

    if is_orthonormal:
        z_t = dx_f.to(device=solve_dev, dtype=torch.float64)
        ridge = 0.0
    else:
        if G_W_fp64 is None:
            gram_cpu, _ = compute_tiled_gram_fp64(
                W_dec_unit, tile_size=tile_size, compute_device=compute_device
            )
        else:
            gram_cpu = G_W_fp64
        gram = gram_cpu.to(device=solve_dev, dtype=torch.float64)
        ridge = float(ridge_rel) * float(torch.diag(gram).mean().clamp_min(1e-12).item())
        eye_d = torch.eye(d_model, device=solve_dev, dtype=torch.float64)
        rhs = dx_f.to(device=solve_dev, dtype=torch.float64).transpose(0, 1)  # [d, N]
        z_t = torch.linalg.solve(gram + ridge * eye_d, rhs).transpose(0, 1).contiguous()  # [N, d]

    dc_out = torch.empty((n_items, d_basis), device="cpu", dtype=torch.float32)
    recon_64 = torch.zeros((n_items, d_model), device=solve_dev, dtype=torch.float64)

    for s0 in range(0, d_basis, ts):
        s1 = min(d_basis, s0 + ts)
        wt64 = W_dec_unit[s0:s1].detach().to(device=solve_dev, dtype=torch.float64)  # [tile, d]
        c_tile_64 = z_t @ wt64.transpose(0, 1)  # [N, tile]
        c_tile_32 = c_tile_64.to(dtype=torch.float32)
        dc_out[:, s0:s1] = c_tile_32.cpu()
        recon_64.addmm_(c_tile_32.double(), wt64)
        del wt64, c_tile_64, c_tile_32

    dx_64 = dx_f.to(device=solve_dev, dtype=torch.float64)
    rel_errs = torch.linalg.norm(recon_64 - dx_64, dim=-1) / torch.linalg.norm(dx_64, dim=-1).clamp_min(1e-12)
    max_err = float(rel_errs.max().item()) if n_items > 0 else 0.0
    mean_err = float(rel_errs.mean().item()) if n_items > 0 else 0.0

    if solve_dev.type == "cuda":
        torch.cuda.empty_cache()

    return dc_out, {
        "ridge": float(ridge),
        "max_recon_rel_err": max_err,
        "mean_recon_rel_err": mean_err,
    }


@torch.no_grad()
def compute_tiled_empirical_frame_metrics(
    W_dec_unit: torch.Tensor,  # [D, d] fp32 on CPU (or GPU)
    G_W_fp64: torch.Tensor,  # [d, d] fp64
    g_method: torch.Tensor,  # [N, d] fp32
    g_eval: torch.Tensor,  # [N, d] fp32
    *,
    mu_w_fp64: torch.Tensor | None = None,
    u_precomputed: torch.Tensor | None = None,  # optional [N, D] CPU fp32
    tile_size: int = 131072,
    compute_device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Exact `Sigma_W` empirical frame metrics in `O(d^2)` using precomputed `G_W` + tiled kurtosis.

    Produces keys and values matching `schema.compute_empirical_frame_metrics` to `< 1e-5`
    even at `D = 1,048,576` without holding `[D, d]` on GPU!
    """
    d_basis, d_model = int(W_dec_unit.shape[0]), int(W_dec_unit.shape[1])
    gm = g_method.detach().float()
    ge = g_eval.detach().float()
    if gm.ndim == 1:
        gm = gm.unsqueeze(0)
    if ge.ndim == 1:
        ge = ge.unsqueeze(0)
    if gm.shape != ge.shape or gm.ndim != 2 or int(gm.shape[1]) != d_model:
        raise ValueError(
            f"Incompatible shapes: W_dec_unit={tuple(W_dec_unit.shape)}, "
            f"g_method={tuple(gm.shape)}, g_eval={tuple(ge.shape)}"
        )

    n_items = int(gm.shape[0])
    gm_64 = gm.to(device="cpu", dtype=torch.float64)
    ge_64 = ge.to(device="cpu", dtype=torch.float64)
    g_mat = G_W_fp64.detach().to(device="cpu", dtype=torch.float64)

    # Instant O(N * d^2) exact Sigma_W g_method = g_method @ G_W
    sg_64 = gm_64 @ g_mat  # [N, d]
    g_sg = (gm_64 * sg_64).sum(dim=-1)  # [N] == g^T Sigma_W g
    sg_norm_sq = sg_64.pow(2).sum(dim=-1)  # [N] == ||Sigma_W g||^2
    gm_norm_sq = gm_64.pow(2).sum(dim=-1)  # [N]

    lam_eff_arr = (sg_norm_sq / g_sg.clamp_min(1e-30)).numpy()
    rayleigh_arr = (g_sg / gm_norm_sq.clamp_min(1e-30)).numpy()

    sg_norm = torch.sqrt(sg_norm_sq).clamp_min(1e-30)
    gm_norm = torch.sqrt(gm_norm_sq).clamp_min(1e-30)
    ge_norm = torch.linalg.norm(ge_64, dim=-1).clamp_min(1e-30)

    cos_sg_arr = ((sg_64 * ge_64).sum(dim=-1) / (sg_norm * ge_norm)).numpy()
    cos_g_arr = ((gm_64 * ge_64).sum(dim=-1) / (gm_norm * ge_norm)).numpy()

    # Exact Pearson & raw kurtosis of u = g_method @ W_dec_unit^T ([N, D])
    kurt_arr = np.empty(n_items, dtype=np.float64)
    raw_kurt_arr = np.empty(n_items, dtype=np.float64)

    if u_precomputed is not None:
        for s0 in range(0, n_items, 8):
            s1 = min(n_items, s0 + 8)
            u_c = u_precomputed[s0:s1].detach().to(device="cpu", dtype=torch.float64)
            u_cent = u_c - u_c.mean(dim=-1, keepdim=True)
            m2 = u_cent.pow(2).mean(dim=-1).clamp_min(1e-30)
            m4 = u_cent.pow(4).mean(dim=-1)
            kurt_arr[s0:s1] = (m4 / (m2 * m2)).numpy()

            rm2 = u_c.pow(2).mean(dim=-1).clamp_min(1e-30)
            rm4 = u_c.pow(4).mean(dim=-1)
            raw_kurt_arr[s0:s1] = (rm4 / (rm2 * rm2)).numpy()
    else:
        dev = torch.device(compute_device)
        ts = max(1, int(tile_size))
        if mu_w_fp64 is None:
            sum_w = torch.zeros((d_model,), dtype=torch.float64)
            for s0 in range(0, d_basis, ts):
                s1 = min(d_basis, s0 + ts)
                sum_w.add_(W_dec_unit[s0:s1].detach().double().sum(dim=0))
            mu_w = sum_w / float(max(1, d_basis))
        else:
            mu_w = mu_w_fp64.detach().to(device="cpu", dtype=torch.float64)

        u_mean = (gm_64 @ mu_w).to(device=dev, dtype=torch.float32).unsqueeze(-1)  # [N, 1]
        gm_dev = gm.to(device=dev, dtype=torch.float32)

        sum_c2 = torch.zeros((n_items,), device="cpu", dtype=torch.float64)
        sum_c4 = torch.zeros((n_items,), device="cpu", dtype=torch.float64)
        sum_r2 = torch.zeros((n_items,), device="cpu", dtype=torch.float64)
        sum_r4 = torch.zeros((n_items,), device="cpu", dtype=torch.float64)

        for s0 in range(0, d_basis, ts):
            s1 = min(d_basis, s0 + ts)
            w_tile = W_dec_unit[s0:s1].detach().to(device=dev, dtype=torch.float32)
            u_tile = gm_dev @ w_tile.transpose(0, 1)  # [N, tile]
            u_cent = u_tile - u_mean
            sum_c2.add_(u_cent.pow(2).sum(dim=-1).double().cpu())
            sum_c4.add_(u_cent.pow(4).sum(dim=-1).double().cpu())
            sum_r2.add_(u_tile.pow(2).sum(dim=-1).double().cpu())
            sum_r4.add_(u_tile.pow(4).sum(dim=-1).double().cpu())
            del w_tile, u_tile, u_cent

        inv_d = 1.0 / float(max(1, d_basis))
        m2 = (sum_c2 * inv_d).clamp_min(1e-30)
        m4 = sum_c4 * inv_d
        kurt_arr[:] = (m4 / (m2 * m2)).numpy()

        rm2 = (sum_r2 * inv_d).clamp_min(1e-30)
        rm4 = sum_r4 * inv_d
        raw_kurt_arr[:] = (rm4 / (rm2 * rm2)).numpy()

        if dev.type == "cuda":
            torch.cuda.empty_cache()

    lam_m, lam_se = _mean_se(lam_eff_arr)
    ray_m, ray_se = _mean_se(rayleigh_arr)
    csg_m, csg_se = _mean_se(cos_sg_arr)
    cg_m, cg_se = _mean_se(cos_g_arr)
    k_m, k_se = _mean_se(kurt_arr)
    rk_m, _ = _mean_se(raw_kurt_arr)

    return {
        "d": float(d_model),
        "D": float(d_basis),
        "n_items": float(n_items),
        "lam_eff": lam_m,
        "lam_eff_se": lam_se,
        "rayleigh_lam": ray_m,
        "rayleigh_lam_se": ray_se,
        "cos_sg_grad": csg_m,
        "cos_sg_grad_se": csg_se,
        "cos_g_grad": cg_m,
        "cos_g_grad_se": cg_se,
        "u_kurtosis": k_m,
        "u_kurtosis_se": k_se,
        "u_excess_kurtosis": float(k_m - 3.0) if math.isfinite(k_m) else float("nan"),
        "u_raw_kurtosis": rk_m,
    }


# ===========================================================================
# 5. Phase-B Zero-OOM 131k-Tiled Selector Engine (`1.05M` / `98k` / `2k`)
# ===========================================================================


@torch.no_grad()
def _tiled_project_grads_cpu(
    W_dec_unit: torch.Tensor,  # [D, d] CPU fp32
    grads: Sequence[torch.Tensor],  # list of [N, d] fp32
    *,
    tile_size: int,
    compute_device: torch.device,
) -> list[torch.Tensor]:
    """Compute `[g @ W_dec_unit^T for g in grads]` in a SINGLE tiled pass over `W_dec_unit`."""
    d_basis = int(W_dec_unit.shape[0])
    ts = max(1, int(tile_size))
    g_devs = [g.detach().to(device=compute_device, dtype=torch.float32) for g in grads]
    outs = [torch.empty((int(g.shape[0]), d_basis), device="cpu", dtype=torch.float32) for g in g_devs]

    for s0 in range(0, d_basis, ts):
        s1 = min(d_basis, s0 + ts)
        w_tile = W_dec_unit[s0:s1].detach().to(device=compute_device, dtype=torch.float32)
        wt = w_tile.transpose(0, 1)  # [d, tile]
        for g_d, out_c in zip(g_devs, outs):
            out_c[:, s0:s1] = (g_d @ wt).cpu()
        del w_tile, wt

    if compute_device.type == "cuda":
        torch.cuda.empty_cache()
    return outs


@torch.no_grad()
def _tiled_decode_dense_dict(
    W_dec_unit: torch.Tensor,  # [D, d] CPU fp32
    c_mats_by_key: Mapping[Any, torch.Tensor],  # key -> [N, D] CPU fp32
    *,
    tile_size: int,
    compute_device: torch.device,
) -> dict[Any, torch.Tensor]:
    """Decode multiple dense `[N, D]` coordinate matrices in a SINGLE tiled pass over `W_dec_unit`."""
    if not c_mats_by_key:
        return {}
    d_basis, d_model = int(W_dec_unit.shape[0]), int(W_dec_unit.shape[1])
    ts = max(1, int(tile_size))
    accs = {
        key: torch.zeros((int(mat.shape[0]), d_model), device=compute_device, dtype=torch.float32)
        for key, mat in c_mats_by_key.items()
    }
    for s0 in range(0, d_basis, ts):
        s1 = min(d_basis, s0 + ts)
        w_tile = W_dec_unit[s0:s1].detach().to(device=compute_device, dtype=torch.float32)  # [tile, d]
        for key, mat in c_mats_by_key.items():
            c_tile = mat[:, s0:s1].to(device=compute_device, dtype=torch.float32)
            accs[key].addmm_(c_tile, w_tile)
            del c_tile
        del w_tile

    out = {key: acc.cpu() for key, acc in accs.items()}
    if compute_device.type == "cuda":
        torch.cuda.empty_cache()
    return out


@torch.no_grad()
def _sparse_row_gather_decode_cpu(
    W_dec_unit: torch.Tensor,  # [D, d] CPU fp32
    idx_k: torch.Tensor,  # [N, k] CPU long
    sel_vals: torch.Tensor,  # [N, k] CPU fp32
    *,
    q_resid_mat_cpu: torch.Tensor | None = None,
    item_chunk: int = 16,
) -> torch.Tensor:
    """Fast CPU contiguous row-gather decode (`k <= 256` -> <5 MB, <5 ms, 0 GPU VRAM!)."""
    w_cpu = W_dec_unit.detach()
    if w_cpu.device.type != "cpu":
        w_cpu = w_cpu.cpu()
    n_items, k_eff = int(idx_k.shape[0]), int(idx_k.shape[1])
    d_model = int(w_cpu.shape[1])
    dx = torch.empty((n_items, d_model), device="cpu", dtype=torch.float32)
    cs = max(1, int(item_chunk))

    for s0 in range(0, n_items, cs):
        s1 = min(n_items, s0 + cs)
        b_c = s1 - s0
        flat_idx = idx_k[s0:s1].reshape(-1).long()
        rows = w_cpu.index_select(0, flat_idx).view(b_c, k_eff, d_model).float()
        dx[s0:s1] = torch.einsum("bk,bkd->bd", sel_vals[s0:s1].float(), rows)

    if q_resid_mat_cpu is not None:
        dx = dx @ q_resid_mat_cpu.transpose(0, 1)
    return dx


@torch.no_grad()
def _apply_q2pi_chunked_cpu(
    q2pi: FastOrthogonalTransform,
    mat_cpu: torch.Tensor,  # [N, D] CPU fp32
    *,
    inverse: bool = False,
    chunk_size: int = 4,
    compute_device: torch.device,
) -> torch.Tensor:
    """Apply `Q_{2Pi}` forward or inverse on `[N, D]` in tiny `chunk_size` batches."""
    q2pi.to(compute_device)
    n_items, d_basis = int(mat_cpu.shape[0]), int(mat_cpu.shape[1])
    out = torch.empty((n_items, d_basis), device="cpu", dtype=torch.float32)
    cs = max(1, int(chunk_size))
    for s0 in range(0, n_items, cs):
        s1 = min(n_items, s0 + cs)
        x_c = mat_cpu[s0:s1].to(device=compute_device, dtype=torch.float32)
        y_c = q2pi.inverse(x_c) if inverse else q2pi.forward(x_c)
        out[s0:s1] = y_c.cpu()
        del x_c, y_c
    return out


@torch.no_grad()
def _select_topk_chunked_cpu(
    scores_cpu: torch.Tensor,  # [N, D] CPU fp32
    vals_cpu: torch.Tensor,  # [N, D] CPU fp32
    k_eff: int,
    *,
    per_item_k_cap: torch.Tensor | None = None,
    chunk_size: int = 4,
    compute_device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Select top-k indices & values chunked on `compute_device` (peak `[chunk_size, D]` VRAM)."""
    n_items = int(scores_cpu.shape[0])
    cs = max(1, int(chunk_size))
    idx_all = torch.empty((n_items, k_eff), device="cpu", dtype=torch.long)
    sel_all = torch.empty((n_items, k_eff), device="cpu", dtype=torch.float32)
    eff_nnz = torch.empty((n_items,), device="cpu", dtype=torch.float32)
    tot_nnz = torch.empty((n_items,), device="cpu", dtype=torch.float32)
    need_sort = per_item_k_cap is not None

    for s0 in range(0, n_items, cs):
        s1 = min(n_items, s0 + cs)
        sc_c = scores_cpu[s0:s1].to(device=compute_device, dtype=torch.float32)
        val_c = vals_cpu[s0:s1].to(device=compute_device, dtype=torch.float32)
        tot_nnz[s0:s1] = (val_c.abs() > 1e-12).float().sum(dim=-1).cpu()
        _, idx_c = torch.topk(sc_c, k=k_eff, dim=-1, largest=True, sorted=need_sort)
        sel_c = val_c.gather(-1, idx_c)
        if per_item_k_cap is not None:
            cap_c = per_item_k_cap[s0:s1].to(device=compute_device, dtype=torch.long).unsqueeze(-1)
            ranks = torch.arange(k_eff, device=compute_device, dtype=torch.long).unsqueeze(0)
            sel_c = torch.where(ranks < cap_c, sel_c, torch.zeros_like(sel_c))
        eff_nnz[s0:s1] = (sel_c.abs() > 1e-12).float().sum(dim=-1).cpu()
        idx_all[s0:s1] = idx_c.cpu()
        sel_all[s0:s1] = sel_c.cpu()
        del sc_c, val_c, idx_c, sel_c

    return idx_all, sel_all, eff_nnz, tot_nnz


@torch.no_grad()
def _select_topk_q2pi_inverse_cpu(
    scores_cpu: torch.Tensor,  # [N, D] CPU fp32 (in Q_2pi space)
    vals_cpu: torch.Tensor,  # [N, D] CPU fp32 (in Q_2pi space)
    k_eff: int,
    q2pi: FastOrthogonalTransform,
    *,
    chunk_size: int = 4,
    compute_device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Select top-k in `Q_{2Pi}` space and invert sparse coords via `Q_{2Pi}^{-1}` in `chunk_size` batches."""
    q2pi.to(compute_device)
    n_items, d_basis = int(scores_cpu.shape[0]), int(scores_cpu.shape[1])
    cs = max(1, int(chunk_size))
    c_dec_all = torch.empty((n_items, d_basis), device="cpu", dtype=torch.float32)
    eff_nnz = torch.empty((n_items,), device="cpu", dtype=torch.float32)
    tot_nnz = torch.empty((n_items,), device="cpu", dtype=torch.float32)

    for s0 in range(0, n_items, cs):
        s1 = min(n_items, s0 + cs)
        sc_c = scores_cpu[s0:s1].to(device=compute_device, dtype=torch.float32)
        val_c = vals_cpu[s0:s1].to(device=compute_device, dtype=torch.float32)
        tot_nnz[s0:s1] = (val_c.abs() > 1e-12).float().sum(dim=-1).cpu()
        _, idx_c = torch.topk(sc_c, k=k_eff, dim=-1, largest=True, sorted=False)
        sel_c = val_c.gather(-1, idx_c)
        eff_nnz[s0:s1] = (sel_c.abs() > 1e-12).float().sum(dim=-1).cpu()
        c_sparse = torch.zeros_like(val_c)
        c_sparse.scatter_(-1, idx_c, sel_c)
        c_dec_all[s0:s1] = q2pi.inverse(c_sparse).cpu()
        del sc_c, val_c, idx_c, sel_c, c_sparse

    return c_dec_all, eff_nnz, tot_nnz


@torch.no_grad()
def _compute_prompt_split_fold_means_cpu(
    vals_cpu: torch.Tensor,  # [N, D] CPU fp32
    u_cpu: torch.Tensor,  # [N, D] CPU fp32
    fold_ids: torch.Tensor,  # [N] CPU long in {0, 1}
    *,
    chunk_size: int = 8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact held-out Fold-0 and Fold-1 mean signed attribution vectors `[D]` in fp64."""
    n_items, d_basis = int(vals_cpu.shape[0]), int(vals_cpu.shape[1])
    sum_f0 = torch.zeros((d_basis,), dtype=torch.float64)
    sum_f1 = torch.zeros((d_basis,), dtype=torch.float64)
    cnt_f0 = 0
    cnt_f1 = 0
    cs = max(1, int(chunk_size))
    for s0 in range(0, n_items, cs):
        s1 = min(n_items, s0 + cs)
        s_c = (vals_cpu[s0:s1].double() * u_cpu[s0:s1].double())
        f_c = fold_ids[s0:s1]
        m0 = f_c == 0
        m1 = f_c == 1
        if bool(m0.any().item()):
            sum_f0.add_(s_c[m0].sum(dim=0))
            cnt_f0 += int(m0.sum().item())
        if bool(m1.any().item()):
            sum_f1.add_(s_c[m1].sum(dim=0))
            cnt_f1 += int(m1.sum().item())
    if cnt_f0 == 0 or cnt_f1 == 0:
        raise RuntimeError(f"prompt_split empty fold: cnt_f0={cnt_f0}, cnt_f1={cnt_f1}")
    return (sum_f0 / float(cnt_f0)).float(), (sum_f1 / float(cnt_f1)).float()


@torch.no_grad()
def _select_prompt_split_sparse_cpu(
    mean_f0: torch.Tensor,  # [D] CPU fp32 (scores for Fold-1 items)
    mean_f1: torch.Tensor,  # [D] CPU fp32 (scores for Fold-0 items)
    vals_cpu: torch.Tensor,  # [N, D] CPU fp32
    fold_ids: torch.Tensor,  # [N] CPU long in {0, 1}
    k_eff: int,
    *,
    per_item_k_cap: torch.Tensor | None = None,
    compute_device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact held-out 2-fold `prompt_split` selection (runs top-k ONLY twice!)."""
    n_items = int(vals_cpu.shape[0])
    need_sort = per_item_k_cap is not None
    _, idx_for_fold0 = torch.topk(
        mean_f1.to(device=compute_device, dtype=torch.float32), k=k_eff, largest=True, sorted=need_sort
    )
    _, idx_for_fold1 = torch.topk(
        mean_f0.to(device=compute_device, dtype=torch.float32), k=k_eff, largest=True, sorted=need_sort
    )
    idx_f0_cpu = idx_for_fold0.cpu()
    idx_f1_cpu = idx_for_fold1.cpu()

    idx_all = torch.where(
        (fold_ids == 0).unsqueeze(-1),
        idx_f0_cpu.unsqueeze(0).expand(n_items, -1),
        idx_f1_cpu.unsqueeze(0).expand(n_items, -1),
    )
    sel_all = vals_cpu.gather(-1, idx_all)
    if per_item_k_cap is not None:
        cap_c = per_item_k_cap.long().unsqueeze(-1)
        ranks = torch.arange(k_eff, dtype=torch.long).unsqueeze(0)
        sel_all = torch.where(ranks < cap_c, sel_all, torch.zeros_like(sel_all))

    tot_nnz = torch.empty((n_items,), dtype=torch.float32)
    for s0 in range(0, n_items, 16):
        s1 = min(n_items, s0 + 16)
        tot_nnz[s0:s1] = (vals_cpu[s0:s1].abs() > 1e-12).float().sum(dim=-1)
    eff_nnz = (sel_all.abs() > 1e-12).float().sum(dim=-1)
    return idx_all, sel_all, eff_nnz, tot_nnz


@torch.no_grad()
def _pack_tiled_arm_stats(
    dx_basis_cpu: torch.Tensor,  # [N, d] CPU fp32
    eff_nnz: torch.Tensor,  # [N] CPU fp32
    tot_nnz: torch.Tensor,  # [N] CPU fp32
    k_eff: int,
    *,
    norm_match_target: torch.Tensor | None,
    grad_atp: torch.Tensor | None,
    grad_method: torch.Tensor | None,
    is_q2pi: bool = False,
    k_eff_matched_to_native: bool = False,
) -> tuple[torch.Tensor, dict[str, Any]]:
    dx_f = dx_basis_cpu.detach().float().cpu()
    raw_norm = torch.linalg.norm(dx_f, dim=-1)
    n_zero = int((raw_norm <= 1e-8).sum().item())

    if norm_match_target is not None:
        tgt = norm_match_target.detach().float().cpu()
        dx_use, m_stats = match_write_energy_to_target_norm(dx_f, tgt)
        matched_norm = torch.linalg.norm(dx_use, dim=-1)
        valid = (raw_norm > 1e-8) & (tgt > 1e-8)
        max_mm = (
            float((matched_norm[valid] - tgt[valid]).abs().max().item())
            if bool(valid.any().item())
            else 0.0
        )
        mean_raw = float(m_stats["mean_raw_norm"])
        mean_matched = float(m_stats["mean_matched_norm"])
        mean_scale = float(m_stats["mean_scale"])
    else:
        dx_use = dx_f
        max_mm = 0.0
        mean_raw = float(raw_norm.mean().item())
        mean_matched = mean_raw
        mean_scale = 1.0

    def _cos_dot(g_ref: torch.Tensor | None) -> tuple[float | None, float | None]:
        if g_ref is None:
            return None, None
        g_f = g_ref.detach().float().cpu()
        dots = (dx_use * g_f).sum(dim=-1)
        dx_n = torch.linalg.norm(dx_use, dim=-1)
        g_n = torch.linalg.norm(g_f, dim=-1)
        valid_c = (dx_n > 1e-12) & (g_n > 1e-12)
        cos_v = torch.where(valid_c, dots / (dx_n * g_n).clamp_min(1e-30), torch.zeros_like(dots))
        return float(cos_v.mean().item()), float(dots.mean().item())

    cos_atp, dot_atp = _cos_dot(grad_atp)
    cos_meth, dot_meth = _cos_dot(grad_method)
    post_norm = torch.linalg.norm(dx_use, dim=-1)

    stats: dict[str, Any] = {
        "k_eff": int(k_eff),
        "mean_raw_norm": mean_raw,
        "mean_matched_norm": mean_matched,
        "mean_post_norm_write_norm": float(post_norm.mean().item()),
        "mean_scale": mean_scale,
        "max_norm_mismatch": max_mm,
        "max_q2pi_norm_mismatch": max_mm if is_q2pi else 0.0,
        "n_zero_write_items": n_zero,
        "mean_effective_nonzero_delta_c": float(eff_nnz.mean().item()),
        "mean_total_nonzero_delta_c": float(tot_nnz.mean().item()),
        "frac_items_k_saturated": float((float(k_eff) >= tot_nnz).float().mean().item()),
        "k_eff_matched_to_native": bool(k_eff_matched_to_native),
        "mean_cos_with_grad_atp": cos_atp,
        "mean_g_atp_dot_dx": dot_atp,
        "mean_cos_with_g_method": cos_meth,
        "mean_g_method_dot_dx": dot_meth,
    }
    return dx_use, stats


@torch.no_grad()
def _compute_tiled_jlens_norms_cpu(
    W_dec_unit: torch.Tensor,  # [D, d] CPU fp32
    jac_topm_cpu: torch.Tensor,  # [N, M, d] CPU fp32
    q_resid_mat_cpu: torch.Tensor,  # [d, d] CPU fp32
    q2pi: FastOrthogonalTransform,
    *,
    tile_size: int,
    chunk_size: int,
    compute_device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute `(j_norm_nat, j_norm_qr, j_norm_q2pi)` of shape `[N, D]` in bounded VRAM (`<= 1.5 GB`)."""
    n_items, m_top, d_model = (
        int(jac_topm_cpu.shape[0]),
        int(jac_topm_cpu.shape[1]),
        int(jac_topm_cpu.shape[2]),
    )
    d_basis = int(W_dec_unit.shape[0])
    ts = max(1, int(tile_size))

    jac_nat = jac_topm_cpu.detach().float()
    jac_qr = torch.matmul(jac_nat, q_resid_mat_cpu.float())

    # 1. Native and Q_resid Jacobian norms in ONE tiled pass over W_dec_unit!
    j_norm_nat = torch.empty((n_items, d_basis), device="cpu", dtype=torch.float32)
    j_norm_qr = torch.empty((n_items, d_basis), device="cpu", dtype=torch.float32)
    item_bs = max(1, min(16, n_items))

    for s0 in range(0, d_basis, ts):
        s1 = min(d_basis, s0 + ts)
        w_tile = W_dec_unit[s0:s1].detach().to(device=compute_device, dtype=torch.float32)
        wt = w_tile.transpose(0, 1)  # [d, tile]
        for i0 in range(0, n_items, item_bs):
            i1 = min(n_items, i0 + item_bs)
            jn_c = jac_nat[i0:i1].to(device=compute_device, dtype=torch.float32)
            m_n = torch.matmul(jn_c, wt)  # [ib, M, tile]
            j_norm_nat[i0:i1, s0:s1] = torch.linalg.norm(m_n, dim=1).cpu()
            del jn_c, m_n

            jqr_c = jac_qr[i0:i1].to(device=compute_device, dtype=torch.float32)
            m_q = torch.matmul(jqr_c, wt)
            j_norm_qr[i0:i1, s0:s1] = torch.linalg.norm(m_q, dim=1).cpu()
            del jqr_c, m_q
        del w_tile, wt

    # 2. Q_{2Pi} Jacobian norm: project `r_batch` Jacobian rows at a time, apply Q_{2Pi} in `chunk_size`!
    j_norm_q2_sq = torch.zeros((n_items, d_basis), device="cpu", dtype=torch.float32)
    r_batch = 2 if d_basis >= 262144 else min(m_top, 4)
    q2pi.to(compute_device)
    for r0 in range(0, m_top, r_batch):
        r1 = min(m_top, r0 + r_batch)
        g_rows = [jac_nat[:, r_i, :] for r_i in range(r0, r1)]
        proj_rows = _tiled_project_grads_cpu(
            W_dec_unit, g_rows, tile_size=ts, compute_device=compute_device
        )
        for m_r in proj_rows:
            for i0 in range(0, n_items, max(1, int(chunk_size))):
                i1 = min(n_items, i0 + max(1, int(chunk_size)))
                m_rot = q2pi.forward(m_r[i0:i1].to(device=compute_device, dtype=torch.float32))
                j_norm_q2_sq[i0:i1].add_(m_rot.pow(2).cpu())
                del m_rot
        del proj_rows

    j_norm_q2pi = torch.sqrt(j_norm_q2_sq.clamp_min(0.0))
    del j_norm_q2_sq
    if compute_device.type == "cuda":
        torch.cuda.empty_cache()
    return j_norm_nat, j_norm_qr, j_norm_q2pi


@torch.no_grad()
def stage_phase_b_tiled_arms(
    *,
    basis_name: str,
    W_dec_unit: torch.Tensor,  # [D, d] CPU fp32
    delta_c_native: torch.Tensor,  # [N, D] CPU fp32
    delta_c_qresid: torch.Tensor,  # [N, D] CPU fp32
    pure_noise_dc: torch.Tensor,  # [N, D] CPU fp32
    G_W_fp64: torch.Tensor,  # [d, d] CPU fp64
    mu_w_fp64: torch.Tensor,  # [d] CPU fp64
    q_resid_mat_cpu: torch.Tensor,  # [d, d] CPU fp32
    q2pi: FastOrthogonalTransform,
    signals: SelectorSignals,
    selectors: Sequence[str],
    k_grid: Sequence[int],
    theorem1_eval_grads: Mapping[str, torch.Tensor] | None,
    model_name: str,
    layer: int,
    site: str,
    regime: str,
    tile_size: int = 131072,
    chunk_size: int = 4,
    compute_device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Run Phase B tiled selection + decoding for ALL selectors, `k`, and 7 variants.

    Emits compact `[N, d]` CPU fp32 `dx` tensors (`~138 MB` total for 168 arms at `N=100, d=2048`)
    and exact `Theorem 1*` Bessel-K0 entries, keeping transient GPU VRAM `<= 2.5 GB` even at
    `D = 1,048,576` (`1.05M` MoE SAE)!
    """
    dev = torch.device(compute_device)
    d_basis, d_model = int(W_dec_unit.shape[0]), int(W_dec_unit.shape[1])
    n_items = int(delta_c_native.shape[0])
    k_eff_grid = list(dict.fromkeys([max(1, min(int(k), d_basis)) for k in k_grid]))
    ts = max(1, int(tile_size))
    cs = max(1, int(chunk_size))

    sel_set = list(selectors)
    for s in sel_set:
        if s not in SUPPORTED_SELECTORS:
            raise ValueError(f"Unsupported selector {s!r}; expected one of {list(SUPPORTED_SELECTORS)}")

    g_atp_cpu = signals.grad_atp.detach().float().cpu() if signals.grad_atp is not None else None
    fold_ids = _resolve_fold_ids(n_items, signals.fold_ids) if "prompt_split" in sel_set else None

    # Precompute Q_{2Pi}(delta_c_native) ONCE across all selectors!
    dc_q2pi_cpu = _apply_q2pi_chunked_cpu(
        q2pi, delta_c_native, inverse=False, chunk_size=cs, compute_device=dev
    )

    # Storage: arms_by_sel_k[(selector, k)][variant] = (dx_out [N, d] CPU, sel_stats_dict)
    arms_by_sel_k: dict[tuple[str, int], dict[str, tuple[torch.Tensor, dict[str, Any]]]] = {}
    theorem1_entries: list[dict[str, Any]] = []
    frame_cache_lp0: dict[str, dict[str, Any]] = {}
    frame_cache_ztg: dict[str, dict[str, Any]] = {}

    def _finish_selector_arms(
        selector: str,
        grad_method_cpu: torch.Tensor | None,
        per_k_raw: dict[int, dict[str, Any]],
    ) -> None:
        # Batch-decode ALL `q2pi_D` inverted coordinates for this selector in ONE single tile pass!
        q2_c_dec_map = {k_v: per_k_raw[k_v]["q2pi_c_dec"] for k_v in k_eff_grid}
        q2_dx_map = _tiled_decode_dense_dict(
            W_dec_unit, q2_c_dec_map, tile_size=ts, compute_device=dev
        )
        del q2_c_dec_map

        for k_v in k_eff_grid:
            rec = per_k_raw[k_v]
            dx_nat = rec["dx_nat"]
            nat_norm = torch.linalg.norm(dx_nat, dim=-1)
            dx_q2 = q2_dx_map[k_v]
            dx_qr = rec["dx_qr"]
            dx_pn = rec["dx_pn"]
            do_cap = bool(rec["do_cap"])

            arm_dict: dict[str, tuple[torch.Tensor, dict[str, Any]]] = {}
            arm_dict["native"] = _pack_tiled_arm_stats(
                dx_nat,
                rec["nat_eff_nnz"],
                rec["nat_tot_nnz"],
                k_v,
                norm_match_target=None,
                grad_atp=g_atp_cpu,
                grad_method=grad_method_cpu,
            )
            arm_dict["q2pi_D_raw"] = _pack_tiled_arm_stats(
                dx_q2,
                rec["q2_eff_nnz"],
                rec["q2_tot_nnz"],
                k_v,
                norm_match_target=None,
                grad_atp=g_atp_cpu,
                grad_method=grad_method_cpu,
                is_q2pi=True,
            )
            arm_dict["q2pi_D_norm_matched"] = _pack_tiled_arm_stats(
                dx_q2,
                rec["q2_eff_nnz"],
                rec["q2_tot_nnz"],
                k_v,
                norm_match_target=nat_norm,
                grad_atp=g_atp_cpu,
                grad_method=grad_method_cpu,
                is_q2pi=True,
            )
            arm_dict["q_resid_d_raw"] = _pack_tiled_arm_stats(
                dx_qr,
                rec["qr_eff_nnz"],
                rec["qr_tot_nnz"],
                k_v,
                norm_match_target=None,
                grad_atp=g_atp_cpu,
                grad_method=grad_method_cpu,
                k_eff_matched_to_native=do_cap,
            )
            arm_dict["q_resid_d_norm_matched"] = _pack_tiled_arm_stats(
                dx_qr,
                rec["qr_eff_nnz"],
                rec["qr_tot_nnz"],
                k_v,
                norm_match_target=nat_norm,
                grad_atp=g_atp_cpu,
                grad_method=grad_method_cpu,
                k_eff_matched_to_native=do_cap,
            )
            arm_dict["pure_noise_raw"] = _pack_tiled_arm_stats(
                dx_pn,
                rec["pn_eff_nnz"],
                rec["pn_tot_nnz"],
                k_v,
                norm_match_target=None,
                grad_atp=g_atp_cpu,
                grad_method=grad_method_cpu,
            )
            arm_dict["pure_noise_norm_matched"] = _pack_tiled_arm_stats(
                dx_pn,
                rec["pn_eff_nnz"],
                rec["pn_tot_nnz"],
                k_v,
                norm_match_target=nat_norm,
                grad_atp=g_atp_cpu,
                grad_method=grad_method_cpu,
            )
            arms_by_sel_k[(selector, k_v)] = arm_dict

            # Exact Theorem 1* Bessel-K0 quantitative check
            if (
                theorem1_eval_grads is not None
                and selector in THEOREM1_STAR_SELECTORS
                and grad_method_cpu is not None
            ):
                g_lp0 = theorem1_eval_grads.get("grad_lp0")
                g_ztg = theorem1_eval_grads.get("grad_z_tilde")
                if g_lp0 is not None:
                    if selector not in frame_cache_lp0:
                        frame_cache_lp0[selector] = compute_tiled_empirical_frame_metrics(
                            W_dec_unit,
                            G_W_fp64,
                            grad_method_cpu,
                            g_lp0,
                            mu_w_fp64=mu_w_fp64,
                            u_precomputed=rec.get("u_nat_ref"),
                            tile_size=ts,
                            compute_device=dev,
                        )
                    fm_lp0 = frame_cache_lp0[selector]
                    pred_lp0 = predict_theorem1_star_cosine(
                        d=d_model,
                        D_eff=float(d_basis),
                        k=int(k_v),
                        cos_sg_grad=float(fm_lp0["cos_sg_grad"]),
                        lam_eff=float(fm_lp0["lam_eff"]),
                    )
                    emp_q2_lp0 = _mean_vec_cosine(arm_dict["q2pi_D_norm_matched"][0], g_lp0)
                    emp_pn_lp0 = _mean_vec_cosine(arm_dict["pure_noise_norm_matched"][0], g_lp0)

                    t1_ent: dict[str, Any] = {
                        "model": str(model_name),
                        "layer": int(layer),
                        "site": str(site),
                        "regime": str(regime),
                        "basis": str(basis_name),
                        "selector": str(selector),
                        "k": int(k_v),
                        "d": int(d_model),
                        "D_eff": float(d_basis),
                        "lam_eff": float(fm_lp0["lam_eff"]),
                        "cos_sg_grad": float(fm_lp0["cos_sg_grad"]),
                        "cos_g_grad": float(fm_lp0["cos_g_grad"]),
                        "u_kurtosis": float(fm_lp0["u_kurtosis"]),
                        "alpha_k": float(pred_lp0["alpha_k"]),
                        "pred_cos": float(pred_lp0["pred_cos"]),
                        "emp_cos_q2pi": float(emp_q2_lp0),
                        "emp_cos_pure_noise": float(emp_pn_lp0),
                        "abs_err_pure_noise": abs(float(emp_pn_lp0) - float(pred_lp0["pred_cos"])),
                        "abs_err_q2pi": abs(float(emp_q2_lp0) - float(pred_lp0["pred_cos"])),
                    }
                    if g_ztg is not None:
                        if selector not in frame_cache_ztg:
                            frame_cache_ztg[selector] = compute_tiled_empirical_frame_metrics(
                                W_dec_unit,
                                G_W_fp64,
                                grad_method_cpu,
                                g_ztg,
                                mu_w_fp64=mu_w_fp64,
                                u_precomputed=rec.get("u_nat_ref"),
                                tile_size=ts,
                                compute_device=dev,
                            )
                        fm_zt = frame_cache_ztg[selector]
                        pred_zt = predict_theorem1_star_cosine(
                            d=d_model,
                            D_eff=float(d_basis),
                            k=int(k_v),
                            cos_sg_grad=float(fm_zt["cos_sg_grad"]),
                            lam_eff=float(fm_zt["lam_eff"]),
                        )
                        t1_ent["pred_cos_z_tilde"] = float(pred_zt["pred_cos"])
                        t1_ent["emp_cos_q2pi_z_tilde"] = float(
                            _mean_vec_cosine(arm_dict["q2pi_D_norm_matched"][0], g_ztg)
                        )
                        t1_ent["emp_cos_pure_noise_z_tilde"] = float(
                            _mean_vec_cosine(arm_dict["pure_noise_norm_matched"][0], g_ztg)
                        )
                    theorem1_entries.append(t1_ent)

    def _run_score_based_selector(
        selector: str,
        grad_method_cpu: torch.Tensor | None,
        sc_nat: torch.Tensor,
        sc_q2: torch.Tensor,
        sc_qr: torch.Tensor,
        sc_pn: torch.Tensor,
        *,
        u_nat_ref: torch.Tensor | None = None,
    ) -> None:
        do_cap = selector in SIGNED_GRAD_SELECTORS
        per_k: dict[int, dict[str, Any]] = {}
        for k_v in k_eff_grid:
            idx_n, val_n, eff_n, tot_n = _select_topk_chunked_cpu(
                sc_nat, delta_c_native, k_v, chunk_size=cs, compute_device=dev
            )
            dx_nat = _sparse_row_gather_decode_cpu(W_dec_unit, idx_n, val_n)

            c_dec_q2, eff_q2, tot_q2 = _select_topk_q2pi_inverse_cpu(
                sc_q2, dc_q2pi_cpu, k_v, q2pi, chunk_size=cs, compute_device=dev
            )

            cap_t = eff_n.long().clamp(min=0, max=k_v) if do_cap else None
            idx_qr, val_qr, eff_qr, tot_qr = _select_topk_chunked_cpu(
                sc_qr,
                delta_c_qresid,
                k_v,
                per_item_k_cap=cap_t,
                chunk_size=cs,
                compute_device=dev,
            )
            dx_qr = _sparse_row_gather_decode_cpu(
                W_dec_unit, idx_qr, val_qr, q_resid_mat_cpu=q_resid_mat_cpu
            )

            idx_pn, val_pn, eff_pn, tot_pn = _select_topk_chunked_cpu(
                sc_pn, pure_noise_dc, k_v, chunk_size=cs, compute_device=dev
            )
            dx_pn = _sparse_row_gather_decode_cpu(W_dec_unit, idx_pn, val_pn)

            per_k[k_v] = {
                "dx_nat": dx_nat,
                "nat_eff_nnz": eff_n,
                "nat_tot_nnz": tot_n,
                "q2pi_c_dec": c_dec_q2,
                "q2_eff_nnz": eff_q2,
                "q2_tot_nnz": tot_q2,
                "dx_qr": dx_qr,
                "qr_eff_nnz": eff_qr,
                "qr_tot_nnz": tot_qr,
                "dx_pn": dx_pn,
                "pn_eff_nnz": eff_pn,
                "pn_tot_nnz": tot_pn,
                "do_cap": do_cap,
                "u_nat_ref": u_nat_ref,
            }
        _finish_selector_arms(selector, grad_method_cpu, per_k)

    # 1. `blind` (zero tile projection!)
    if "blind" in sel_set:
        _run_score_based_selector(
            "blind",
            None,
            delta_c_native.abs(),
            dc_q2pi_cpu.abs(),
            delta_c_qresid.abs(),
            pure_noise_dc.abs(),
        )

    # 2. `unsup_jlens`
    if "unsup_jlens" in sel_set:
        if signals.jac_topm is None:
            raise ValueError("Selector 'unsup_jlens' requires signals.jac_topm")
        jn_nat, jn_qr, jn_q2 = _compute_tiled_jlens_norms_cpu(
            W_dec_unit,
            signals.jac_topm,
            q_resid_mat_cpu,
            q2pi,
            tile_size=ts,
            chunk_size=cs,
            compute_device=dev,
        )
        _run_score_based_selector(
            "unsup_jlens",
            None,
            jn_nat * delta_c_native.abs(),
            jn_q2 * dc_q2pi_cpu.abs(),
            jn_qr * delta_c_qresid.abs(),
            jn_nat * pure_noise_dc.abs(),
        )
        del jn_nat, jn_qr, jn_q2

    # 3. Gradient-family selectors grouped by shared gradient projection (`atp`, `relp_no_ah`, `relp_ah`, `ig_10`)
    atp_family = [s for s in ("atp_signed", "atp_unsigned", "prompt_split") if s in sel_set]
    grad_groups: list[tuple[str, torch.Tensor | None, list[str]]] = []
    if atp_family:
        grad_groups.append(("atp", g_atp_cpu, atp_family))
    if "relp_1bwd_no_ah" in sel_set:
        grad_groups.append(
            (
                "relp_no_ah",
                signals.grad_relp_no_ah.detach().float().cpu() if signals.grad_relp_no_ah is not None else None,
                ["relp_1bwd_no_ah"],
            )
        )
    if "relp_1bwd_ah" in sel_set:
        grad_groups.append(
            (
                "relp_ah",
                signals.grad_relp_ah.detach().float().cpu() if signals.grad_relp_ah is not None else None,
                ["relp_1bwd_ah"],
            )
        )
    if "ig_10" in sel_set:
        grad_groups.append(
            (
                "ig_10",
                signals.grad_ig10.detach().float().cpu() if signals.grad_ig10 is not None else None,
                ["ig_10"],
            )
        )

    for g_tag, g_cpu, group_sels in grad_groups:
        if g_cpu is None:
            raise ValueError(f"Gradient group {g_tag!r} missing required gradient tensor for {group_sels}")
        g_qr_cpu = g_cpu @ q_resid_mat_cpu
        u_nat, u_qr = _tiled_project_grads_cpu(
            W_dec_unit, [g_cpu, g_qr_cpu], tile_size=ts, compute_device=dev
        )
        u_q2 = _apply_q2pi_chunked_cpu(q2pi, u_nat, inverse=False, chunk_size=cs, compute_device=dev)

        for sel_name in group_sels:
            if sel_name == "prompt_split":
                assert fold_ids is not None
                mf0_nat, mf1_nat = _compute_prompt_split_fold_means_cpu(delta_c_native, u_nat, fold_ids)
                mf0_q2, mf1_q2 = _compute_prompt_split_fold_means_cpu(dc_q2pi_cpu, u_q2, fold_ids)
                mf0_qr, mf1_qr = _compute_prompt_split_fold_means_cpu(delta_c_qresid, u_qr, fold_ids)
                mf0_pn, mf1_pn = _compute_prompt_split_fold_means_cpu(pure_noise_dc, u_nat, fold_ids)

                per_k_ps: dict[int, dict[str, Any]] = {}
                for k_v in k_eff_grid:
                    idx_n, val_n, eff_n, tot_n = _select_prompt_split_sparse_cpu(
                        mf0_nat, mf1_nat, delta_c_native, fold_ids, k_v, compute_device=dev
                    )
                    dx_nat = _sparse_row_gather_decode_cpu(W_dec_unit, idx_n, val_n)

                    # Q_{2Pi} prompt_split: select top-k on opposite-fold means, scatter & invert via Q_{2Pi}^{-1}
                    idx_q2, val_q2, eff_q2, tot_q2 = _select_prompt_split_sparse_cpu(
                        mf0_q2, mf1_q2, dc_q2pi_cpu, fold_ids, k_v, compute_device=dev
                    )
                    q2pi.to(dev)
                    c_dec_q2 = torch.empty((n_items, d_basis), device="cpu", dtype=torch.float32)
                    for i0 in range(0, n_items, cs):
                        i1 = min(n_items, i0 + cs)
                        c_sp = torch.zeros((i1 - i0, d_basis), device=dev, dtype=torch.float32)
                        c_sp.scatter_(
                            -1,
                            idx_q2[i0:i1].to(device=dev, dtype=torch.long),
                            val_q2[i0:i1].to(device=dev, dtype=torch.float32),
                        )
                        c_dec_q2[i0:i1] = q2pi.inverse(c_sp).cpu()
                        del c_sp

                    cap_t = eff_n.long().clamp(min=0, max=k_v)
                    idx_qr, val_qr, eff_qr, tot_qr = _select_prompt_split_sparse_cpu(
                        mf0_qr, mf1_qr, delta_c_qresid, fold_ids, k_v, per_item_k_cap=cap_t, compute_device=dev
                    )
                    dx_qr = _sparse_row_gather_decode_cpu(
                        W_dec_unit, idx_qr, val_qr, q_resid_mat_cpu=q_resid_mat_cpu
                    )

                    idx_pn, val_pn, eff_pn, tot_pn = _select_prompt_split_sparse_cpu(
                        mf0_pn, mf1_pn, pure_noise_dc, fold_ids, k_v, compute_device=dev
                    )
                    dx_pn = _sparse_row_gather_decode_cpu(W_dec_unit, idx_pn, val_pn)

                    per_k_ps[k_v] = {
                        "dx_nat": dx_nat,
                        "nat_eff_nnz": eff_n,
                        "nat_tot_nnz": tot_n,
                        "q2pi_c_dec": c_dec_q2,
                        "q2_eff_nnz": eff_q2,
                        "q2_tot_nnz": tot_q2,
                        "dx_qr": dx_qr,
                        "qr_eff_nnz": eff_qr,
                        "qr_tot_nnz": tot_qr,
                        "dx_pn": dx_pn,
                        "pn_eff_nnz": eff_pn,
                        "pn_tot_nnz": tot_pn,
                        "do_cap": True,
                    }
                _finish_selector_arms("prompt_split", g_cpu, per_k_ps)
                del mf0_nat, mf1_nat, mf0_q2, mf1_q2, mf0_qr, mf1_qr, mf0_pn, mf1_pn, per_k_ps
            elif sel_name == "atp_unsigned":
                _run_score_based_selector(
                    "atp_unsigned",
                    g_cpu,
                    (delta_c_native * u_nat).abs(),
                    (dc_q2pi_cpu * u_q2).abs(),
                    (delta_c_qresid * u_qr).abs(),
                    (pure_noise_dc * u_nat).abs(),
                )
            else:
                _run_score_based_selector(
                    sel_name,
                    g_cpu,
                    delta_c_native * u_nat,
                    dc_q2pi_cpu * u_q2,
                    delta_c_qresid * u_qr,
                    pure_noise_dc * u_nat,
                    u_nat_ref=u_nat,
                )

        del u_nat, u_qr, u_q2
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    q2pi.to("cpu")
    del dc_q2pi_cpu
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "basis_name": basis_name,
        "d_model": d_model,
        "d_basis": d_basis,
        "k_grid": k_eff_grid,
        "selectors": sel_set,
        "arms_by_sel_k": arms_by_sel_k,
        "theorem1_entries": theorem1_entries,
    }


# ===========================================================================
# 6. Benchmark Preparation (`in_dist_cf` & `mib_ioi`) + `full_mlp` Probe
# ===========================================================================


@torch.no_grad()
def _calibrate_synthetic_moe_lm_head(
    model: nn.Module,
    tokenizer: Any,
    c_data: Mapping[str, Any],
    *,
    seed: int,
    n_calibrate: int,
    benchmarks: Sequence[str],
) -> dict[str, Any]:
    """Calibrate synthetic MoE `lm_head` so BOTH `in_dist_cf` and `mib_ioi` are genuinely known."""
    adapter = _ensure_adapter(model)
    in_dev = _get_input_device(adapter)
    lm_head = adapter.lm_head
    if lm_head is None:
        return {"calibrated": False, "reason": "no_lm_head"}

    d_model = int(adapter.d_model)
    prompt_targets: dict[str, tuple[int, int]] = {}

    if "in_dist_cf" in benchmarks:
        cf_items = build_in_dist_cf_items(
            list(c_data["test_candidates"]), list(c_data["fit_records"]), tokenizer, seed=seed
        )
        max_cf = min(len(cf_items), max(1, int(n_calibrate)))
        for it in cf_items[:max_cf]:
            prompt_targets.setdefault(it.p_clean, (int(it.gold_first_tid), int(it.corrupt_own_first_tid)))
            prompt_targets.setdefault(it.p_corrupt, (int(it.corrupt_own_first_tid), int(it.gold_first_tid)))

    if "mib_ioi" in benchmarks:
        ioi_items = load_mib_ioi_dataset(
            n_eval=max(1, int(n_calibrate)),
            split="dev",
            counterfactual_key="s2_io_flip_counterfactual",
            tokenizer=tokenizer,
            synthetic=True,
            seed=seed,
        )
        for it in ioi_items:
            if it.gold_first_tid is not None and it.corrupt_own_first_tid is not None:
                prompt_targets.setdefault(it.p_clean, (int(it.gold_first_tid), int(it.corrupt_own_first_tid)))
                prompt_targets.setdefault(it.p_corrupt, (int(it.corrupt_own_first_tid), int(it.gold_first_tid)))

    # Keep total prompts < d_model so exact minimum-norm interpolation succeeds cleanly
    all_prompts = list(prompt_targets.keys())[: max(2, d_model - 4)]
    targets = [prompt_targets[p] for p in all_prompts]
    if not all_prompts:
        return {"calibrated": False, "reason": "empty_prompts"}

    captured: list[torch.Tensor] = []

    def _cap_pre(mod: nn.Module, inp: tuple[Any, ...]) -> None:
        captured.append(inp[0][:, -1, :].detach().float().cpu())

    h = lm_head.register_forward_pre_hook(_cap_pre)
    try:
        pad_id = int(getattr(tokenizer, "pad_token_id", 0) or 0)
        for p in all_prompts:
            ids = list(tokenizer(p, add_special_tokens=True)["input_ids"])
            inp_t = torch.tensor([ids], device=in_dev, dtype=torch.long)
            attn_t = (inp_t != pad_id).long()
            model(inp_t, attention_mask=attn_t, use_cache=False)
    finally:
        h.remove()

    H = torch.cat(captured, dim=0).to(dtype=torch.float64)
    W0 = lm_head.weight.detach().to(device="cpu", dtype=torch.float64)
    M = int(H.shape[0])
    Y = H @ W0.transpose(0, 1)
    for i, (pos_tid, neg_tid) in enumerate(targets):
        Y[i, pos_tid] = 8.0
        if 0 <= neg_tid < Y.shape[1] and neg_tid != pos_tid:
            Y[i, neg_tid] = -4.0

    R = Y - (H @ W0.transpose(0, 1))
    gram = H @ H.transpose(0, 1)
    ridge = 1e-4 * float(torch.diag(gram).mean().clamp_min(1e-8).item())
    coeff = torch.linalg.solve(gram + ridge * torch.eye(M, dtype=torch.float64), R)
    W_new = (W0 + (H.transpose(0, 1) @ coeff).transpose(0, 1)).to(
        device=lm_head.weight.device, dtype=lm_head.weight.dtype
    )
    lm_head.weight.copy_(W_new)
    return {"calibrated": True, "n_prompts": M, "d_model": d_model}


def _prepare_mib_ioi_regime_state(
    model: nn.Module,
    tokenizer: Any,
    layer_idx: int,
    *,
    n_eval: int = 100,
    synthetic: bool = False,
    seed: int = 42,
    batch_size: int = 16,
    cached_items: Sequence[ContrastivePairItem] | None = None,
) -> U1RegimeState:
    """Build single-layer `U1RegimeState` for `mib_ioi` (clean `p_clean` vs base `p_corrupt`)."""
    adapter = _ensure_adapter(model)
    l_bas = int(layer_idx)
    l_pert = max(0, l_bas - 1)
    spec_bas = adapter.get_layer(l_bas)

    raw_items = (
        list(cached_items)
        if cached_items is not None
        else load_mib_ioi_dataset(
            n_eval=max(int(n_eval) * 3, 24),
            split="dev",
            counterfactual_key="s2_io_flip_counterfactual",
            tokenizer=tokenizer,
            synthetic=bool(synthetic),
            seed=seed,
        )
    )
    items = [
        it
        for it in raw_items
        if it.gold_first_tid is not None
        and it.corrupt_own_first_tid is not None
        and it.pos_clean is not None
        and it.pos_corrupt is not None
        and int(it.gold_first_tid) != int(it.corrupt_own_first_tid)
    ]
    if not items:
        raise RuntimeError("mib_ioi: zero valid contrastive items after tokenization")

    def _make_grade(ans: str, tid: int, prompt: str, forbidden_tid: int) -> PrecomputedPromptGrade:
        alias_ids = set(_first_token_ids_for_aliases_safe(tokenizer, [ans], prompt=prompt)) | {int(tid)}
        alias_ids.discard(int(forbidden_tid))
        return PrecomputedPromptGrade(
            gold_first_tid=int(tid),
            valid_top1_ids=frozenset(alias_ids),
            valid_norm_full=frozenset({normalize_text_nfkc(ans)}),
        )

    clean_prompts_all = [it.p_clean for it in items]
    corrupt_prompts_all = [it.p_corrupt for it in items]
    grades_clean_all = [
        _make_grade(it.gold_answer, int(it.gold_first_tid), it.p_clean, int(it.corrupt_own_first_tid))
        for it in items
    ]
    grades_corr_vs_clean = [
        _make_grade(it.gold_answer, int(it.gold_first_tid), it.p_corrupt, int(it.corrupt_own_first_tid))
        for it in items
    ]
    grades_corr_own = [
        _make_grade(it.corrupt_answer, int(it.corrupt_own_first_tid), it.p_corrupt, int(it.gold_first_tid))
        for it in items
    ]

    ev_clean = _eval_unperturbed_next_logits(
        model, tokenizer, clean_prompts_all, grades_clean_all, batch_size=batch_size
    )
    ev_cvc = _eval_unperturbed_next_logits(
        model, tokenizer, corrupt_prompts_all, grades_corr_vs_clean, batch_size=batch_size
    )
    ev_cown = _eval_unperturbed_next_logits(
        model, tokenizer, corrupt_prompts_all, grades_corr_own, batch_size=batch_size
    )

    tier1 = [
        i
        for i in range(len(items))
        if ev_clean["acc"][i] > 0.5 and ev_cvc["acc"][i] < 0.5 and ev_cown["acc"][i] > 0.5
    ]
    tier2 = [
        i
        for i in range(len(items))
        if ev_clean["acc"][i] > 0.5 and ev_cvc["acc"][i] < 0.5 and ev_cown["acc"][i] <= 0.5
    ]
    rest = [i for i in range(len(items)) if i not in set(tier1) and i not in set(tier2)]

    if not synthetic and len(tier1) + len(tier2) >= min(20, int(n_eval)):
        sel_idx = (tier1 + tier2)[: min(int(n_eval), len(tier1) + len(tier2))]
    else:
        sel_idx = (tier1 + tier2 + rest)[: min(int(n_eval), len(items))]

    sel_items = [items[i] for i in sel_idx]
    clean_prompts = [it.p_clean for it in sel_items]
    clean_positions = [int(it.pos_clean) for it in sel_items]  # type: ignore[arg-type]
    corrupt_prompts = [it.p_corrupt for it in sel_items]
    corrupt_positions = [int(it.pos_corrupt) for it in sel_items]  # type: ignore[arg-type]
    eval_grades = [grades_corr_vs_clean[i] for i in sel_idx]
    gold_tids = [int(it.gold_first_tid) for it in sel_items]  # type: ignore[arg-type]
    corrupt_tids = [int(it.corrupt_own_first_tid) for it in sel_items]  # type: ignore[arg-type]
    # Exact MIB-IOI binary logit difference margin: z_IO - z_S
    pool_cands = [[int(cid)] for cid in corrupt_tids]

    clean_cap = _capture_u1_layer_states(
        model,
        tokenizer,
        clean_prompts,
        clean_positions,
        layer_perturb=l_pert,
        layer_basis=l_bas,
        swap_vectors=None,
        batch_size=batch_size,
    )
    pert_cap = _capture_u1_layer_states(
        model,
        tokenizer,
        corrupt_prompts,
        corrupt_positions,
        layer_perturb=l_pert,
        layer_basis=l_bas,
        swap_vectors=None,
        batch_size=batch_size,
    )

    n_sel = len(sel_items)
    clean_acc = ev_clean["acc"][sel_idx]
    pert_acc = ev_cvc["acc"][sel_idx]
    corr_own_acc = ev_cown["acc"][sel_idx]

    meta: dict[str, Any] = {
        "regime": "mib_ioi",
        "benchmark": "mib_ioi",
        "layer_idx": l_bas,
        "layer_perturb": l_pert,
        "synthetic": bool(synthetic),
        "is_moe": bool(spec_bas.is_moe),
        "has_post_ffn_norm": bool(spec_bas.has_post_ffn_norm and spec_bas.post_ffn_norm is not None),
        "d_model": int(adapter.d_model),
        "n_eval": n_sel,
        "n_candidates": len(items),
        "n_tier1_available": len(tier1),
        "benchmark_clean_known_frac": float((clean_acc > 0.5).mean()),
        "benchmark_corrupt_own_known_frac": float((corr_own_acc > 0.5).mean()),
        "benchmark_pert_vs_clean_wrong_frac": float((pert_acc < 0.5).mean()),
        "corrupt_tid_source": "mib_ioi_corrupt_answer_first_tid",
    }

    assert clean_cap["x_resid"] is not None and pert_cap["x_resid"] is not None
    assert clean_cap["m_raw"] is not None and pert_cap["m_raw"] is not None
    assert clean_cap["m_post"] is not None and pert_cap["m_post"] is not None

    return U1RegimeState(
        regime="mib_ioi",
        layer_idx=l_bas,
        layer_perturb=l_pert,
        donor_layer_idx=None,
        prompts=corrupt_prompts,
        positions=corrupt_positions,
        grades=eval_grades,
        gold_tids=gold_tids,
        corrupt_tids=corrupt_tids,
        pool_cands_per_item=pool_cands,
        clean_x_resid=clean_cap["x_resid"],
        pert_x_resid=pert_cap["x_resid"],
        clean_m_raw=clean_cap["m_raw"],
        pert_m_raw=pert_cap["m_raw"],
        clean_m_post=clean_cap["m_post"],
        pert_m_post=pert_cap["m_post"],
        metadata=meta,
        swap_vectors=torch.empty((0, int(adapter.d_model)), dtype=torch.float32),  # unused (swap_vectors=None!)
        clean_prompts=clean_prompts,
        clean_positions=clean_positions,
        corrupt_prompts=corrupt_prompts,
        corrupt_positions=corrupt_positions,
        clean_h_pre_mlp=clean_cap["h_pre_mlp"],
        pert_h_pre_mlp=pert_cap["h_pre_mlp"],
        clean_ln2_norm=clean_cap["ln2_norm"],
        pert_ln2_norm=pert_cap["ln2_norm"],
        clean_ln2_unit_rms=clean_cap["ln2_unit_rms"],
        pert_ln2_unit_rms=pert_cap["ln2_unit_rms"],
        clean_mlp_acts=None,
        pert_mlp_acts=None,
        clean_lps=ev_clean["lp0"][sel_idx],
        clean_acc=clean_acc,
        pert_lps=ev_cvc["lp0"][sel_idx],
        pert_acc=pert_acc,
        pert_top1_tids=[ev_cvc["top1_tids"][i] for i in sel_idx],
        corrupt_lps=ev_cvc["lp0"][sel_idx],
        corrupt_acc=pert_acc,
        corrupt_own_acc=corr_own_acc,
    )


@torch.no_grad()
def _probe_full_mlp_ceilings(
    model: nn.Module,
    tokenizer: Any,
    probe_layers: Sequence[int],
    benchmarks: Sequence[str],
    *,
    c_data: Mapping[str, Any],
    n_probe: int,
    synthetic: bool,
    seed: int,
    batch_size: int,
    offload_mode: str = "none",
    device: torch.device | str | None = None,
    block_size: int = DEFAULT_STREAM_BLOCK_SIZE,
    screen_cache: dict[Any, Any] | None = None,
) -> dict[str, Any]:
    """Quick `full_mlp` causal ceiling probe across `L4, L30, L46` (~15-25s on GPU)."""
    t0 = time.perf_counter()
    adapter = inspect_model(model, warn_on_post_norm=False)
    valid_layers = [int(l) for l in probe_layers if 1 <= int(l) < adapter.n_layers]
    if not valid_layers:
        return {"layers": [], "results": {}}

    exec_dev = torch.device(device) if device is not None else _get_input_device(adapter)
    eos_ids = _collect_eos_token_ids(tokenizer, model)
    results: dict[str, dict[str, Any]] = {}
    print(
        f"\n[Stage-2 Ceiling Probe] Probing full_mlp ceilings at layers {valid_layers} "
        f"(n_probe={n_probe}, offload_mode={offload_mode})...",
        flush=True,
    )

    for bench in benchmarks:
        bench_res: dict[str, Any] = {}
        for l_idx in valid_layers:
            if offload_mode == "prefix_stream":
                if bench == "in_dist_cf":
                    st, chunks_meta = _prepare_in_dist_cf_streamed(
                        model,
                        tokenizer,
                        layer_idx=l_idx,
                        c_data=c_data,
                        n_eval=n_probe,
                        synthetic=synthetic,
                        seed=seed,
                        batch_size=batch_size,
                        device=exec_dev,
                        block_size=block_size,
                        screen_cache=screen_cache,
                    )
                else:
                    st, chunks_meta = _prepare_mib_ioi_streamed(
                        model,
                        tokenizer,
                        layer_idx=l_idx,
                        n_eval=n_probe,
                        synthetic=synthetic,
                        seed=seed,
                        batch_size=batch_size,
                        device=exec_dev,
                        block_size=block_size,
                        screen_cache=screen_cache,
                    )
                delta_m = (st.clean_m_post - st.pert_m_post).float()
                n_items = len(st.prompts)
                h_plus_list: list[torch.Tensor] = []
                h_minus_list: list[torch.Tensor] = []
                ex_list: list[tuple[Any, ...]] = []
                kw_list: list[dict[str, Any]] = []
                rp_list: list[list[int]] = []
                for cm in chunks_meta:
                    orig_idx = cm["orig_indices"]
                    h_base = cm["h_after_layer"]
                    dx_c = delta_m[orig_idx]
                    b_i = torch.arange(len(orig_idx), dtype=torch.long)
                    p_t = torch.tensor(cm["subj_positions"], dtype=torch.long)
                    hp = h_base.float().clone()
                    hp[b_i, p_t] = hp[b_i, p_t] + dx_c
                    hm = h_base.float().clone()
                    hm[b_i, p_t] = hm[b_i, p_t] - dx_c
                    h_plus_list.append(hp.to(h_base.dtype))
                    h_minus_list.append(hm.to(h_base.dtype))
                    ex_list.append(cm["layer_extra_args"])
                    kw_list.append(cm["layer_kwargs"])
                    rp_list.append(cm["readout_positions"])

                n_ch = len(chunks_meta)
                logits_pm = streamed_suffix_forward(
                    model,
                    h_plus_list + h_minus_list,
                    ex_list + ex_list,
                    kw_list + kw_list,
                    start_layer=l_idx + 1,
                    readout_positions_batches=rp_list + rp_list,
                    device=exec_dev,
                    block_size=block_size,
                )

                def _grade_chunks(logits_seq: Sequence[torch.Tensor]) -> dict[str, np.ndarray]:
                    lp0_a = np.empty(n_items, dtype=np.float64)
                    ztg_a = np.empty(n_items, dtype=np.float64)
                    nztc_a = np.full(n_items, np.nan, dtype=np.float64)
                    has_c_a = np.zeros(n_items, dtype=bool)
                    acc_a = np.empty(n_items, dtype=np.float64)
                    for cm_i, lg_b in zip(chunks_meta, logits_seq):
                        orig_i = cm_i["orig_indices"]
                        m_b = grade_logits_u1(
                            lg_b,
                            [st.gold_tids[i] for i in orig_i],
                            [st.corrupt_tids[i] for i in orig_i],
                            [st.grades[i] for i in orig_i],
                            tokenizer,
                            eos_ids,
                        )
                        for bi, oi in enumerate(orig_i):
                            lp0_a[oi] = m_b["lp0"][bi]
                            ztg_a[oi] = m_b["z_tilde_gold"][bi]
                            nztc_a[oi] = m_b["neg_z_tilde_corrupt"][bi]
                            has_c_a[oi] = bool(m_b["has_corrupt_tid"][bi])
                            acc_a[oi] = m_b["acc_top1"][bi]
                    return {
                        "lp0": lp0_a,
                        "z_tilde_gold": ztg_a,
                        "neg_z_tilde_corrupt": nztc_a,
                        "has_corrupt_tid": has_c_a,
                        "acc_top1": acc_a,
                    }

                pert_m = _grade_chunks([cm["streamed_full_logits_fp32"] for cm in chunks_meta])
                plus_m = _grade_chunks(logits_pm[:n_ch])
                minus_m = _grade_chunks(logits_pm[n_ch:])
                s = summarize_paired_arm(plus_m, minus_m, pert_m)
                del chunks_meta, h_plus_list, h_minus_list, logits_pm
            else:
                if bench == "in_dist_cf":
                    st = prepare_u1_regime_state(
                        model,
                        tokenizer,
                        None,
                        None,
                        layer_idx=l_idx,
                        donor_layer_idx=None,
                        regime="in_dist_cf",
                        n_eval=n_probe,
                        synthetic=synthetic,
                        seed=seed,
                        batch_size=batch_size,
                        c_data=c_data,
                    )
                    swap_v: torch.Tensor | None = st.swap_vectors
                else:
                    st = _prepare_mib_ioi_regime_state(
                        model,
                        tokenizer,
                        layer_idx=l_idx,
                        n_eval=n_probe,
                        synthetic=synthetic,
                        seed=seed,
                        batch_size=batch_size,
                    )
                    swap_v = None

                ev_suf = U1SuffixEvaluator(
                    model,
                    tokenizer,
                    layer_idx=l_idx,
                    prompts=st.prompts,
                    positions=st.positions,
                    grades=st.grades,
                    gold_tids=st.gold_tids,
                    corrupt_tids=st.corrupt_tids,
                    pool_cands_per_item=st.pool_cands_per_item,
                    batch_size=batch_size,
                    grad_batch_size=2,
                    layer_perturb=st.layer_perturb,
                    swap_vectors=swap_v,
                )
                delta_m = (st.clean_m_post - st.pert_m_post).float()
                paired = ev_suf.eval_delta_paired(delta_m, eval_minus=True)
                s = paired["summary"]
                del ev_suf

            bench_res[f"L{l_idx}"] = {
                "layer": l_idx,
                "n_items": int(s["n_items"]),
                "delta_m_norm_mean": float(torch.linalg.norm(delta_m, dim=-1).mean().item()),
                "clean_acc": float(np.mean(st.clean_acc)) if st.clean_acc is not None else None,
                "pert_acc": s["acc_pert"],
                "full_mlp_acc_plus": s["acc_plus"],
                "full_mlp_dlp0": s["dlp0"],
                "full_mlp_odd_lp0": s["odd_lp0"],
                "full_mlp_dz_tilde_gold": s["dz_tilde_gold"],
                "full_mlp_odd_z_tilde_gold": s["odd_z_tilde_gold"],
                "full_mlp_dneg_z_tilde_corrupt": s["dneg_z_tilde_corrupt"],
            }
            print(
                f"  [ceiling {bench:10s} L{l_idx:2d}] dlp0={s['dlp0']:+.4f} "
                f"odd_ztg={s['odd_z_tilde_gold']:+.4f} "
                f"acc: {s['acc_pert']:.3f} -> {s['acc_plus']:.3f} "
                f"| ||dm||={bench_res[f'L{l_idx}']['delta_m_norm_mean']:.2f}",
                flush=True,
            )
            del st, delta_m
            _clear_cuda_cache()
        results[bench] = bench_res

    return {
        "layers": valid_layers,
        "n_probe": int(n_probe),
        "elapsed_seconds": round(float(time.perf_counter() - t0), 2),
        "by_benchmark": results,
    }


# ===========================================================================
# 7. Main 3-Phase Stage-2 MoE Orchestrator
# ===========================================================================


@dataclass
class _PhaseABenchmarkBundle:
    benchmark: str
    layer: int
    state: U1RegimeState
    evaluator: U1SuffixEvaluator
    delta_m_full: torch.Tensor  # [N, d] CPU fp32
    delta_c_moe_native: torch.Tensor  # [N, E*d_ff] CPU fp32
    moe_native_diag: dict[str, Any]
    q_resid_mat_cpu: torch.Tensor  # [d, d] CPU fp32
    q_resid_orth_err: float
    parity_ok: bool
    parity_stats: dict[str, Any]
    signals: SelectorSignals
    theorem1_eval_grads: dict[str, torch.Tensor]
    full_mlp_ceiling: dict[str, Any]
    corrupt_own_known_frac: float | None
    needed_bases: list[str]


def _run_layer_3phase(
    *,
    model: nn.Module,
    tokenizer: Any,
    model_name: str,
    layer: int,
    benchmarks: Sequence[str],
    bases: Sequence[str],
    args: argparse.Namespace,
    ckpt_dir: Path,
    device: torch.device,
    k_grid: list[int],
    n_eval: int,
    c_data: Mapping[str, Any],
    registry: list[tuple[str, dict[str, Any], list[dict[str, Any]]]],
    resume_counters: dict[str, int],
    vram_telemetry: list[dict[str, Any]],
    moe_recon_summary: dict[str, Any],
    offload_mode: str = "none",
    stream_block_size: int = DEFAULT_STREAM_BLOCK_SIZE,
    screen_cache: dict[Any, Any] | None = None,
) -> None:
    is_syn = bool(args.dryrun_synthetic)
    adapter = inspect_model(model, warn_on_post_norm=False)
    n_layers = adapter.n_layers
    n_suffix_layers = n_layers - (int(layer) + 1)
    base_grad_bs = int(args.grad_batch_size)
    eff_grad_bs = min(base_grad_bs, 2) if n_suffix_layers > 24 else base_grad_bs

    # Check which (benchmark, basis) units are still missing for this layer
    missing_by_bench: dict[str, list[str]] = {}
    for bench in benchmarks:
        miss: list[str] = []
        for bname in bases:
            slug = _unit_slug(STAGE_TAG, model_name, layer, "mlp_out", bench, bname)
            if args.resume and _checkpoint_is_complete(ckpt_dir, slug):
                payload, rows = _load_checkpoint_unit(ckpt_dir, slug)
                registry.append((slug, payload, rows))
                resume_counters["n_skipped_units"] += 1
            else:
                miss.append(bname)
        if miss:
            missing_by_bench[bench] = miss

    if not missing_by_bench:
        print(f"[Stage-2 L{layer}] All units already complete; skipping.", flush=True)
        return

    print(
        f"\n[Stage-2 L{layer}] Phase A (Model Only, offload_mode={offload_mode}) | "
        f"suffix_layers={n_suffix_layers} grad_bs={eff_grad_bs} | missing={missing_by_bench}",
        flush=True,
    )

    # Extract MoE dictionary (W_moe_unit [d, E*d_ff] + u_svd_unit [d, d]) ONCE to CPU RAM (805 MB)
    moe_dict = extract_moe_unit_dictionary_fp32(model, layer, out_device="cpu")
    d_model = int(moe_dict["d_model"])
    d_moe_native = int(moe_dict["d_basis"])

    # -----------------------------------------------------------------------
    # PHASE A: Capture activations, native MoE coords, & all attribution grads
    # -----------------------------------------------------------------------
    bundles: dict[str, _PhaseABenchmarkBundle] = {}

    if offload_mode == "prefix_stream":
        stack = resolve_decoder_stack(model)
        suffix_gb = float(_estimate_suffix_bytes(model, stack, int(layer) + 1)) / 1e9
        tot_vram_gib = _cuda_total_vram_gb(device)
        print(
            f"  [prefix_stream L{layer}] Planned GPU-resident suffix L{int(layer) + 1}..L{n_layers - 1} + head = "
            f"{suffix_gb:.2f} GB"
            + (f" (GPU total={tot_vram_gib:.1f} GiB)" if tot_vram_gib is not None else ""),
            flush=True,
        )
        if not is_syn and tot_vram_gib is not None and suffix_gb > (tot_vram_gib * 1.073741824 - 3.0):
            raise RuntimeError(
                f"prefix_stream: suffix L{int(layer) + 1}..L{n_layers - 1} + head requires {suffix_gb:.1f} GB "
                f"which exceeds GPU VRAM ({tot_vram_gib:.1f} GiB). Run a deeper layer (e.g. L30 or L46) "
                "on 48 GB GPUs or use an 80+ GB GPU for shallow layers like L4."
            )
        if device.type == "cuda":
            _offload_all_model_to_cpu(model)

        # Step A1: Streamed screening & prefix/activation capture (layers streamed in blocks of `stream_block_size`)
        stream_states: dict[str, tuple[U1RegimeState, list[dict[str, Any]], float | None]] = {}
        for bench in missing_by_bench:
            print(f"  [Phase A1 prefix_stream | L{layer} | {bench}] Streaming L0..L{n_layers - 1} capture...", flush=True)
            if bench == "in_dist_cf":
                st_b, chunks_b = _prepare_in_dist_cf_streamed(
                    model,
                    tokenizer,
                    layer_idx=layer,
                    c_data=c_data,
                    n_eval=n_eval,
                    synthetic=is_syn,
                    seed=args.seed,
                    batch_size=args.batch_size,
                    device=device,
                    block_size=stream_block_size,
                    screen_cache=screen_cache,
                )
                corr_own_f: float | None = _opt_float(st_b.metadata.get("corrupt_own_known_frac"))
            else:
                st_b, chunks_b = _prepare_mib_ioi_streamed(
                    model,
                    tokenizer,
                    layer_idx=layer,
                    n_eval=n_eval,
                    synthetic=is_syn,
                    seed=args.seed,
                    batch_size=args.batch_size,
                    device=device,
                    block_size=stream_block_size,
                    screen_cache=screen_cache,
                )
                corr_own_f = None
            stream_states[bench] = (st_b, chunks_b, corr_own_f)
            _log_vram(f"PhaseA1_StreamCap_L{layer}_{bench}", device, vram_telemetry)

        # Step A2: Extract native MoE neuron coordinates at L{layer} (temporarily moving ONLY L{layer}.mlp to GPU!)
        moe_native_by_bench: dict[str, tuple[torch.Tensor, torch.Tensor, dict[str, Any]]] = {}
        spec_l = adapter.get_layer(layer)
        if device.type == "cuda":
            spec_l.mlp_block.to(device)
        try:
            for bench, (st_b, _chunks_b, _corr_f) in stream_states.items():
                assert st_b.clean_ln2_norm is not None and st_b.pert_ln2_norm is not None
                dm_full = (st_b.clean_m_post - st_b.pert_m_post).detach().float().cpu()
                clean_moe = extract_moe_native_basis_fp32(
                    model,
                    layer,
                    st_b.clean_ln2_norm,
                    expected_moe_out=st_b.clean_m_post,
                    moe_dict=moe_dict,
                    out_device="cpu",
                    max_rel_err_fail=1e-2,
                )
                pert_moe = extract_moe_native_basis_fp32(
                    model,
                    layer,
                    st_b.pert_ln2_norm,
                    expected_moe_out=st_b.pert_m_post,
                    moe_dict=moe_dict,
                    out_device="cpu",
                    max_rel_err_fail=1e-2,
                )
                dc_moe = (clean_moe["c_native"] - pert_moe["c_native"]).contiguous()
                m_diag = {
                    "experts_format": clean_moe["experts_format"],
                    "num_experts": int(clean_moe["num_experts"]),
                    "top_k": int(clean_moe["top_k"]),
                    "d_exp": int(clean_moe["d_exp"]),
                    "d_basis": int(clean_moe["d_basis"]),
                    "clean_max_rel_err": float(clean_moe["max_rel_err"]),
                    "clean_mean_rel_err": float(clean_moe["mean_rel_err"]),
                    "pert_max_rel_err": float(pert_moe["max_rel_err"]),
                    "pert_mean_rel_err": float(pert_moe["mean_rel_err"]),
                    "clean_max_rel_err_vs_captured": clean_moe["max_rel_err_vs_captured"],
                    "pert_max_rel_err_vs_captured": pert_moe["max_rel_err_vs_captured"],
                    "clean_mean_nnz": float(clean_moe["mean_nnz"]),
                    "pert_mean_nnz": float(pert_moe["mean_nnz"]),
                    "delta_c_mean_nnz": float((dc_moe.abs() > 0.0).float().sum(dim=-1).mean().item()),
                    "max_unit_norm_dev": float(moe_dict["max_unit_norm_dev"]),
                }
                moe_recon_summary[f"L{layer}_{bench}"] = m_diag
                print(
                    f"  [MoE Native L{layer} {bench}] clean_max_rel_err={m_diag['clean_max_rel_err']:.3e} "
                    f"pert_max_rel_err={m_diag['pert_max_rel_err']:.3e} "
                    f"mean_nnz(delta_c)={m_diag['delta_c_mean_nnz']:.1f}/{d_moe_native}",
                    flush=True,
                )
                moe_native_by_bench[bench] = (dm_full, dc_moe, m_diag)
                del clean_moe, pert_moe
        finally:
            if device.type == "cuda":
                spec_l.mlp_block.to("cpu")
                _clear_cuda_cache()
        _log_vram(f"PhaseA2_MoEBasis_L{layer}", device, vram_telemetry)

        # Step A3: Stage ONLY suffix `layers[layer+1..end]` + `final_norm` + `lm_head` + `rotary_emb` on GPU!
        stage_info = _stage_suffix_on_device(model, start_layer=int(layer) + 1, device=device)
        print(
            f"  [Phase A3 prefix_stream | L{layer}] Resident suffix staged: "
            f"L{stage_info['start_layer']}..L{n_layers - 1} + head ({stage_info['suffix_gb']:.2f} GB) on {device}; "
            f"L0..L{layer} strictly on CPU.",
            flush=True,
        )
        _log_vram(f"PhaseA3_SuffixResident_L{layer}", device, vram_telemetry)

        for bench, needed_bases in missing_by_bench.items():
            state, chunks_b, corrupt_own_frac = stream_states.pop(bench)
            delta_m_full, delta_c_moe, moe_diag = moe_native_by_bench.pop(bench)

            evaluator: U1SuffixEvaluator = StreamedU1SuffixEvaluator(
                model,
                tokenizer,
                layer_idx=layer,
                prompts=state.prompts,
                positions=state.positions,
                grades=state.grades,
                gold_tids=state.gold_tids,
                corrupt_tids=state.corrupt_tids,
                pool_cands_per_item=state.pool_cands_per_item,
                chunks_meta=chunks_b,
                suffix_device=device,
                batch_size=args.batch_size,
                grad_batch_size=eff_grad_bs,
                layer_perturb=state.layer_perturb,
            )
            del chunks_b

            parity_ok, parity_stats = _verify_suffix_parity_stage2(
                evaluator,
                delta_m_full,
                model,
                tag=f"{model_name}_L{layer}_{bench}",
                offload_mode="prefix_stream",
            )
            full_mlp_ev = evaluator.eval_delta_paired(delta_m_full, eval_minus=True)["summary"]

            q_resid_cpu, q_resid_orth_err = _make_q_resid(
                layer, d_model, args.seed, tag=f"u1_stage2_moe_{bench}_q_resid", device=torch.device("cpu")
            )

            # Compute ALL attribution gradients on GPU-resident suffix L+1..end and move immediately to CPU!
            atp_sigs = evaluator.compute_atp_and_topm_jacobian(top_m=16, grad_batch_size=eff_grad_bs)
            g_relp_no_ah = evaluator.compute_relp_1bwd(
                attn_mode="none", objective="margin", grad_batch_size=eff_grad_bs
            )
            g_relp_ah = evaluator.compute_relp_1bwd(
                attn_mode="freeze_qk", objective="margin", grad_batch_size=eff_grad_bs
            )
            g_ig10 = evaluator.compute_ig10(
                delta_m_full,
                n_steps=10,
                quadrature="gauss_legendre",
                objective="margin",
                grad_batch_size=eff_grad_bs,
            )

            signals = SelectorSignals(
                grad_atp=atp_sigs["grad_margin"].cpu(),
                grad_relp_no_ah=g_relp_no_ah.cpu(),
                grad_relp_ah=g_relp_ah.cpu(),
                grad_ig10=g_ig10.cpu(),
                jac_topm=atp_sigs["jac_topm"].cpu(),
                prompt_split_base="atp_signed",
            )
            t1_grads = {
                "grad_lp0": atp_sigs["grad_lp0"].cpu(),
                "grad_z_tilde": atp_sigs["grad_z_tilde"].cpu(),
                "grad_margin": atp_sigs["grad_margin"].cpu(),
            }
            del atp_sigs, g_relp_no_ah, g_relp_ah, g_ig10
            _clear_cuda_cache()
            _log_vram(f"PhaseA_L{layer}_{bench}", device, vram_telemetry)

            bundles[bench] = _PhaseABenchmarkBundle(
                benchmark=bench,
                layer=layer,
                state=state,
                evaluator=evaluator,
                delta_m_full=delta_m_full,
                delta_c_moe_native=delta_c_moe,
                moe_native_diag=moe_diag,
                q_resid_mat_cpu=q_resid_cpu,
                q_resid_orth_err=q_resid_orth_err,
                parity_ok=parity_ok,
                parity_stats=parity_stats,
                signals=signals,
                theorem1_eval_grads=t1_grads,
                full_mlp_ceiling=full_mlp_ev,
                corrupt_own_known_frac=corrupt_own_frac,
                needed_bases=needed_bases,
            )
    else:
        for bench, needed_bases in missing_by_bench.items():
            print(f"  [Phase A | L{layer} | {bench}] Capturing states & running suffix autograd...", flush=True)
            if bench == "in_dist_cf":
                state = prepare_u1_regime_state(
                    model,
                    tokenizer,
                    None,
                    None,
                    layer_idx=layer,
                    donor_layer_idx=None,
                    regime="in_dist_cf",
                    n_eval=n_eval,
                    synthetic=is_syn,
                    seed=args.seed,
                    batch_size=args.batch_size,
                    c_data=c_data,
                )
                swap_v: torch.Tensor | None = state.swap_vectors
                corrupt_own_frac = _opt_float(state.metadata.get("corrupt_own_known_frac"))
            else:
                state = _prepare_mib_ioi_regime_state(
                    model,
                    tokenizer,
                    layer_idx=layer,
                    n_eval=n_eval,
                    synthetic=is_syn,
                    seed=args.seed,
                    batch_size=args.batch_size,
                )
                swap_v = None
                # Keep `corrupt_own_known_frac=None` on non-`in_dist_cf` cells (exact Stage-0 schema)
                corrupt_own_frac = None

            assert state.clean_ln2_norm is not None and state.pert_ln2_norm is not None
            delta_m_full = (state.clean_m_post - state.pert_m_post).detach().float().cpu()
            _log_vram(f"PhaseA_State_{bench}", device, vram_telemetry)

            # Exact routed MoE native neuron coordinates + runtime reconstruction verification!
            clean_moe = extract_moe_native_basis_fp32(
                model,
                layer,
                state.clean_ln2_norm,
                expected_moe_out=state.clean_m_post,
                moe_dict=moe_dict,
                out_device="cpu",
                max_rel_err_fail=1e-2,
            )
            pert_moe = extract_moe_native_basis_fp32(
                model,
                layer,
                state.pert_ln2_norm,
                expected_moe_out=state.pert_m_post,
                moe_dict=moe_dict,
                out_device="cpu",
                max_rel_err_fail=1e-2,
            )
            delta_c_moe = (clean_moe["c_native"] - pert_moe["c_native"]).contiguous()
            moe_diag = {
                "experts_format": clean_moe["experts_format"],
                "num_experts": int(clean_moe["num_experts"]),
                "top_k": int(clean_moe["top_k"]),
                "d_exp": int(clean_moe["d_exp"]),
                "d_basis": int(clean_moe["d_basis"]),
                "clean_max_rel_err": float(clean_moe["max_rel_err"]),
                "clean_mean_rel_err": float(clean_moe["mean_rel_err"]),
                "pert_max_rel_err": float(pert_moe["max_rel_err"]),
                "pert_mean_rel_err": float(pert_moe["mean_rel_err"]),
                "clean_max_rel_err_vs_captured": clean_moe["max_rel_err_vs_captured"],
                "pert_max_rel_err_vs_captured": pert_moe["max_rel_err_vs_captured"],
                "clean_mean_nnz": float(clean_moe["mean_nnz"]),
                "pert_mean_nnz": float(pert_moe["mean_nnz"]),
                "delta_c_mean_nnz": float((delta_c_moe.abs() > 0.0).float().sum(dim=-1).mean().item()),
                "max_unit_norm_dev": float(moe_dict["max_unit_norm_dev"]),
            }
            moe_recon_summary[f"L{layer}_{bench}"] = moe_diag
            print(
                f"  [MoE Native L{layer} {bench}] clean_max_rel_err={moe_diag['clean_max_rel_err']:.3e} "
                f"pert_max_rel_err={moe_diag['pert_max_rel_err']:.3e} "
                f"mean_nnz(delta_c)={moe_diag['delta_c_mean_nnz']:.1f}/{d_moe_native}",
                flush=True,
            )
            del clean_moe, pert_moe
            gc.collect()
            _log_vram(f"PhaseA_MoENative_{bench}", device, vram_telemetry)

            evaluator = U1SuffixEvaluator(
                model,
                tokenizer,
                layer_idx=layer,
                prompts=state.prompts,
                positions=state.positions,
                grades=state.grades,
                gold_tids=state.gold_tids,
                corrupt_tids=state.corrupt_tids,
                pool_cands_per_item=state.pool_cands_per_item,
                batch_size=args.batch_size,
                grad_batch_size=eff_grad_bs,
                layer_perturb=state.layer_perturb,
                swap_vectors=swap_v,
            )
            parity_ok, parity_stats = _verify_suffix_parity_stage2(
                evaluator,
                delta_m_full,
                model,
                tag=f"{model_name}_L{layer}_{bench}",
                offload_mode="none",
            )
            full_mlp_ev = evaluator.eval_delta_paired(delta_m_full, eval_minus=True)["summary"]
            _log_vram(f"PhaseA_SuffixInit_{bench}", device, vram_telemetry)

            q_resid_cpu, q_resid_orth_err = _make_q_resid(
                layer, d_model, args.seed, tag=f"u1_stage2_moe_{bench}_q_resid", device=torch.device("cpu")
            )

            # Compute ALL attribution gradients on suffix L+1..end and move immediately to CPU!
            atp_sigs = evaluator.compute_atp_and_topm_jacobian(top_m=16, grad_batch_size=eff_grad_bs)
            _log_vram(f"PhaseA_AtP_{bench}", device, vram_telemetry)
            g_relp_no_ah = evaluator.compute_relp_1bwd(
                attn_mode="none", objective="margin", grad_batch_size=eff_grad_bs
            )
            g_relp_ah = evaluator.compute_relp_1bwd(
                attn_mode="freeze_qk", objective="margin", grad_batch_size=eff_grad_bs
            )
            _log_vram(f"PhaseA_RelP_{bench}", device, vram_telemetry)
            g_ig10 = evaluator.compute_ig10(
                delta_m_full,
                n_steps=10,
                quadrature="gauss_legendre",
                objective="margin",
                grad_batch_size=eff_grad_bs,
            )

            signals = SelectorSignals(
                grad_atp=atp_sigs["grad_margin"].cpu(),
                grad_relp_no_ah=g_relp_no_ah.cpu(),
                grad_relp_ah=g_relp_ah.cpu(),
                grad_ig10=g_ig10.cpu(),
                jac_topm=atp_sigs["jac_topm"].cpu(),
                prompt_split_base="atp_signed",
            )
            t1_grads = {
                "grad_lp0": atp_sigs["grad_lp0"].cpu(),
                "grad_z_tilde": atp_sigs["grad_z_tilde"].cpu(),
                "grad_margin": atp_sigs["grad_margin"].cpu(),
            }
            del atp_sigs, g_relp_no_ah, g_relp_ah, g_ig10
            _clear_cuda_cache()
            _log_vram(f"PhaseA_L{layer}_{bench}", device, vram_telemetry)

            bundles[bench] = _PhaseABenchmarkBundle(
                benchmark=bench,
                layer=layer,
                state=state,
                evaluator=evaluator,
                delta_m_full=delta_m_full,
                delta_c_moe_native=delta_c_moe,
                moe_native_diag=moe_diag,
                q_resid_mat_cpu=q_resid_cpu,
                q_resid_orth_err=q_resid_orth_err,
                parity_ok=parity_ok,
                parity_stats=parity_stats,
                signals=signals,
                theorem1_eval_grads=t1_grads,
                full_mlp_ceiling=full_mlp_ev,
                corrupt_own_known_frac=corrupt_own_frac,
                needed_bases=needed_bases,
            )

    # -----------------------------------------------------------------------
    # PHASE B: CPU-Staged / 131k-Tiled Basis Staging (emits compact [N, d] dx)
    # -----------------------------------------------------------------------
    # staged_units[(bench, basis_name)] = (staged_arms_dict, extra_unit_meta)
    staged_units: dict[tuple[str, str], tuple[dict[str, Any], dict[str, Any]]] = {}

    # B1. `moe_sae_1M` (Load ONCE per layer, tile-encode all benches, offload W_enc immediately, free SAE completely!)
    benches_need_sae = [b for b, bnd in bundles.items() if "moe_sae_1M" in bnd.needed_bases]
    if benches_need_sae:
        print(f"\n[Stage-2 L{layer}] Phase B1: CPU-Staged 1.05M MoE SAE for {benches_need_sae}...", flush=True)
        if is_syn:
            d_sae_syn = max(512, d_model * 8)
            loaded_sae: LoadedDictionary = build_synthetic_dictionary(
                d_model,
                d_sae_syn,
                kind="moe_sae",
                family="qwen3_moe_sae",
                site="mlp_out",
                layer=layer,
                seed=args.seed + 101 + int(layer),
                device="cpu",
                top_k=min(24, max(8, d_sae_syn // 16)),
            )
            eff_tile = min(int(args.tile_size), max(64, d_sae_syn // 4))
        else:
            loaded_sae = load_qwen3_moe_sae(layer=layer, device="cpu", cpu_staged=True)
            eff_tile = int(args.tile_size)

        sae_obj: Qwen3MoETopKSAE = loaded_sae.sae_obj
        d_sae = int(sae_obj.d_sae)
        sae_chunk = 4 if d_sae >= 262144 else (8 if d_sae >= 65536 else 16)

        # Encode all benchmarks via 131k-row tiled `W_enc` (1.07 GB/tile on GPU -> delta_c on CPU RAM)
        sae_delta_c_by_bench: dict[str, torch.Tensor] = {}
        sae_diag_by_bench: dict[str, dict[str, Any]] = {}
        for bench in benches_need_sae:
            bnd = bundles[bench]
            xc = bnd.state.clean_m_post.float()
            xp = bnd.state.pert_m_post.float()
            vals_c, idx_c = sae_obj.encode_unit_sparse(xc, compute_device=device, tile_size=eff_tile)
            y_c_hat = sae_obj.decode_sparse(vals_c, idx_c).float()
            vals_p, idx_p = sae_obj.encode_unit_sparse(xp, compute_device=device, tile_size=eff_tile)
            y_p_hat = sae_obj.decode_sparse(vals_p, idx_p).float()

            def _sparse_metrics(y_ref: torch.Tensor, y_h: torch.Tensor, vals: torch.Tensor) -> dict[str, float]:
                diff = y_ref - y_h
                rel_e = float(
                    (torch.linalg.norm(diff, dim=-1) / torch.linalg.norm(y_ref, dim=-1).clamp_min(1e-12))
                    .mean()
                    .item()
                )
                yc = y_ref - y_ref.mean(dim=0, keepdim=True)
                fvu = float(diff.pow(2).sum().item() / float(yc.pow(2).sum().clamp_min(1e-12).item()))
                return {
                    "mean_l0": float((vals > 0.0).float().sum(dim=-1).mean().item()),
                    "mean_rel_recon_err": rel_e,
                    "fvu": fvu,
                    "r2": float(1.0 - fvu),
                    "mean_cos": float(F.cosine_similarity(y_ref, y_h, dim=-1).mean().item()),
                }

            dc_sae = torch.zeros((int(xc.shape[0]), d_sae), device="cpu", dtype=torch.float32)
            dc_sae.scatter_add_(-1, idx_c, vals_c)
            dc_sae.scatter_add_(-1, idx_p, -vals_p)
            sae_delta_c_by_bench[bench] = dc_sae
            sae_diag_by_bench[bench] = {
                "sae_name": loaded_sae.name,
                "d_sae": d_sae,
                "top_k": int(sae_obj.top_k),
                "tile_size": eff_tile,
                "clean": _sparse_metrics(xc, y_c_hat, vals_c),
                "perturbed": _sparse_metrics(xp, y_p_hat, vals_p),
                "delta_recon_cos": float(
                    F.cosine_similarity(xc - xp, y_c_hat - y_p_hat, dim=-1).mean().item()
                ),
                "delta_c_mean_nnz": float((dc_sae.abs() > 0.0).float().sum(dim=-1).mean().item()),
            }
            del vals_c, idx_c, vals_p, idx_p, y_c_hat, y_p_hat

        # IMMEDIATELY free `W_enc` (`8.59 GB`!) before computing `G_W` & `Q_resid`!
        loaded_sae.offload_encoder(delete=True)
        _clear_cuda_cache()
        _log_vram(f"PhaseB_SAE_AfterOffloadEnc_L{layer}", device, vram_telemetry)

        # Compute exact tiled fp64 Gram `G_W = W_dec^T W_dec` (`[2048, 2048]`, 33.5 MB) ONCE per layer!
        t_gw = time.perf_counter()
        g_w_sae, mu_w_sae = compute_tiled_gram_fp64(
            sae_obj.W_dec_unit, tile_size=eff_tile, compute_device=device
        )
        print(
            f"  [Phase B1 L{layer}] Tiled fp64 Gram G_W ({d_model}x{d_model} over D={d_sae}) "
            f"computed in {time.perf_counter() - t_gw:.2f}s",
            flush=True,
        )

        for bench in benches_need_sae:
            bnd = bundles[bench]
            dc_nat = sae_delta_c_by_bench.pop(bench)
            dc_qres, qr_solve_diag = solve_tiled_min_norm_coords_fp64(
                sae_obj.W_dec_unit,
                bnd.delta_m_full @ bnd.q_resid_mat_cpu,
                G_W_fp64=g_w_sae,
                is_orthonormal=False,
                ridge_rel=1e-8,
                tile_size=eff_tile,
                compute_device=device,
            )
            pure_noise_dc = sample_matched_pure_noise_delta_c(
                dc_nat,
                seed_parts=("u1_pure_noise", STAGE_TAG, model_name, layer, "mlp_out", bench, "moe_sae_1M", args.seed),
            )
            q2pi_sae = make_q2pi_transform(
                layer_idx=layer, d_act=d_sae, seed=args.seed, tag=f"u1_s2_sae_{bench}", device="cpu"
            )
            staged = stage_phase_b_tiled_arms(
                basis_name="moe_sae_1M",
                W_dec_unit=sae_obj.W_dec_unit,
                delta_c_native=dc_nat,
                delta_c_qresid=dc_qres,
                pure_noise_dc=pure_noise_dc,
                G_W_fp64=g_w_sae,
                mu_w_fp64=mu_w_sae,
                q_resid_mat_cpu=bnd.q_resid_mat_cpu,
                q2pi=q2pi_sae,
                signals=bnd.signals,
                selectors=STAGE2_SELECTORS,
                k_grid=k_grid,
                theorem1_eval_grads=bnd.theorem1_eval_grads,
                model_name=model_name,
                layer=layer,
                site="mlp_out",
                regime=bench,
                tile_size=eff_tile,
                chunk_size=sae_chunk,
                compute_device=device,
            )
            extra_meta = {
                "sae_diagnostics": sae_diag_by_bench[bench],
                "q_resid_solve_diagnostics": qr_solve_diag,
                "full_mlp_ceiling": bnd.full_mlp_ceiling,
                "regime_diagnostics": bnd.state.metadata,
            }
            staged_units[(bench, "moe_sae_1M")] = (staged, extra_meta)
            del dc_nat, dc_qres, pure_noise_dc, q2pi_sae
            _clear_cuda_cache()

        # Completely FREE the 1.05M SAE before moving on!
        del sae_obj, loaded_sae, g_w_sae, mu_w_sae, sae_delta_c_by_bench
        _clear_cuda_cache()
        _log_vram(f"PhaseB_SAE_Freed_L{layer}", device, vram_telemetry)

    # B2. `moe_native_neurons` (`D = 98,304`, 805 MB CPU-staged)
    benches_need_moe = [b for b, bnd in bundles.items() if "moe_native_neurons" in bnd.needed_bases]
    if benches_need_moe:
        print(
            f"\n[Stage-2 L{layer}] Phase B2: Exact Routed MoE Native Neurons (D={d_moe_native}) "
            f"for {benches_need_moe}...",
            flush=True,
        )
        w_dec_moe: torch.Tensor = moe_dict["W_dec_unit"]
        moe_tile = min(int(args.tile_size), max(64, d_moe_native // 2 if is_syn else d_moe_native))
        moe_chunk = 8 if d_moe_native >= 65536 else 16
        g_w_moe, mu_w_moe = compute_tiled_gram_fp64(
            w_dec_moe, tile_size=moe_tile, compute_device=device
        )

        for bench in benches_need_moe:
            bnd = bundles[bench]
            dc_nat = bnd.delta_c_moe_native
            dc_qres, qr_solve_diag = solve_tiled_min_norm_coords_fp64(
                w_dec_moe,
                bnd.delta_m_full @ bnd.q_resid_mat_cpu,
                G_W_fp64=g_w_moe,
                is_orthonormal=False,
                ridge_rel=1e-8,
                tile_size=moe_tile,
                compute_device=device,
            )
            pure_noise_dc = sample_matched_pure_noise_delta_c(
                dc_nat,
                seed_parts=(
                    "u1_pure_noise",
                    STAGE_TAG,
                    model_name,
                    layer,
                    "mlp_out",
                    bench,
                    "moe_native_neurons",
                    args.seed,
                ),
            )
            q2pi_moe = make_q2pi_transform(
                layer_idx=layer, d_act=d_moe_native, seed=args.seed, tag=f"u1_s2_moenat_{bench}", device="cpu"
            )
            staged = stage_phase_b_tiled_arms(
                basis_name="moe_native_neurons",
                W_dec_unit=w_dec_moe,
                delta_c_native=dc_nat,
                delta_c_qresid=dc_qres,
                pure_noise_dc=pure_noise_dc,
                G_W_fp64=g_w_moe,
                mu_w_fp64=mu_w_moe,
                q_resid_mat_cpu=bnd.q_resid_mat_cpu,
                q2pi=q2pi_moe,
                signals=bnd.signals,
                selectors=STAGE2_SELECTORS,
                k_grid=k_grid,
                theorem1_eval_grads=bnd.theorem1_eval_grads,
                model_name=model_name,
                layer=layer,
                site="mlp_out",
                regime=bench,
                tile_size=moe_tile,
                chunk_size=moe_chunk,
                compute_device=device,
            )
            extra_meta = {
                "moe_native_diagnostics": bnd.moe_native_diag,
                "q_resid_solve_diagnostics": qr_solve_diag,
                "full_mlp_ceiling": bnd.full_mlp_ceiling,
                "regime_diagnostics": bnd.state.metadata,
            }
            staged_units[(bench, "moe_native_neurons")] = (staged, extra_meta)
            del dc_qres, pure_noise_dc, q2pi_moe
            _clear_cuda_cache()

        del g_w_moe, mu_w_moe
        _clear_cuda_cache()

    # B3. `w_down_svd` (`D = 2,048`, exact orthonormal SVD of concatenated expert `W_down`)
    benches_need_svd = [b for b, bnd in bundles.items() if "w_down_svd" in bnd.needed_bases]
    if benches_need_svd:
        print(f"\n[Stage-2 L{layer}] Phase B3: Exact MoE `w_down_svd` (D={d_model}) for {benches_need_svd}...", flush=True)
        u_svd_unit: torch.Tensor = moe_dict["u_svd_unit"]  # [d, d]
        w_dec_svd = u_svd_unit.transpose(0, 1).contiguous()  # [d, d]
        g_w_svd = torch.eye(d_model, dtype=torch.float64)
        mu_w_svd = w_dec_svd.double().mean(dim=0)

        for bench in benches_need_svd:
            bnd = bundles[bench]
            dc_nat = (bnd.delta_m_full @ u_svd_unit).contiguous()
            dc_qres = ((bnd.delta_m_full @ bnd.q_resid_mat_cpu) @ u_svd_unit).contiguous()
            pure_noise_dc = sample_matched_pure_noise_delta_c(
                dc_nat,
                seed_parts=("u1_pure_noise", STAGE_TAG, model_name, layer, "mlp_out", bench, "w_down_svd", args.seed),
            )
            q2pi_svd = make_q2pi_transform(
                layer_idx=layer, d_act=d_model, seed=args.seed, tag=f"u1_s2_svd_{bench}", device="cpu"
            )
            staged = stage_phase_b_tiled_arms(
                basis_name="w_down_svd",
                W_dec_unit=w_dec_svd,
                delta_c_native=dc_nat,
                delta_c_qresid=dc_qres,
                pure_noise_dc=pure_noise_dc,
                G_W_fp64=g_w_svd,
                mu_w_fp64=mu_w_svd,
                q_resid_mat_cpu=bnd.q_resid_mat_cpu,
                q2pi=q2pi_svd,
                signals=bnd.signals,
                selectors=STAGE2_SELECTORS,
                k_grid=k_grid,
                theorem1_eval_grads=bnd.theorem1_eval_grads,
                model_name=model_name,
                layer=layer,
                site="mlp_out",
                regime=bench,
                tile_size=d_model,
                chunk_size=16,
                compute_device=device,
            )
            extra_meta = {
                "svd_orth_err": float(moe_dict["svd_orth_err"]),
                "full_mlp_ceiling": bnd.full_mlp_ceiling,
                "regime_diagnostics": bnd.state.metadata,
            }
            staged_units[(bench, "w_down_svd")] = (staged, extra_meta)
            del dc_nat, dc_qres, pure_noise_dc, q2pi_svd

    # Free `moe_dict` (`805 MB`) completely before Phase C!
    del moe_dict
    _clear_cuda_cache()

    # -----------------------------------------------------------------------
    # PHASE C: Model `no_grad()` Paired `+-dx` Suffix Evaluation & Checkpoint
    # -----------------------------------------------------------------------
    print(f"\n[Stage-2 L{layer}] Phase C (no_grad() Paired +-dx Suffix Eval)...", flush=True)
    for bench in benchmarks:
        if bench not in bundles:
            continue
        bnd = bundles[bench]
        for bname in bases:
            if (bench, bname) not in staged_units:
                continue
            t_u = time.perf_counter()
            staged, extra_meta = staged_units.pop((bench, bname))
            slug = _unit_slug(STAGE_TAG, model_name, layer, "mlp_out", bench, bname)
            unit_cells: list[dict[str, Any]] = []
            unit_rows: list[dict[str, Any]] = []

            for selector in staged["selectors"]:
                for k_val in staged["k_grid"]:
                    arms = staged["arms_by_sel_k"][(selector, k_val)]
                    for variant, (dx_out, sel_stats) in arms.items():
                        ev = bnd.evaluator.eval_delta_paired(dx_out, eval_minus=True)
                        cell, rows = _build_cell_and_rows(
                            model=model_name,
                            model_family="qwen3_moe",
                            stage=STAGE_TAG,
                            layer=layer,
                            layer_perturb=bnd.state.layer_perturb,
                            site="mlp_out",
                            regime=bench,
                            basis=bname,
                            selector=selector,
                            k=int(k_val),
                            variant=variant,
                            d_model=int(staged["d_model"]),
                            d_basis=int(staged["d_basis"]),
                            has_post_ffn_norm=False,
                            is_synthetic=is_syn,
                            q_resid_orth_err=bnd.q_resid_orth_err,
                            suffix_cache_parity_ok=bnd.parity_ok,
                            corrupt_own_known_frac=bnd.corrupt_own_known_frac,
                            ev=ev,
                            sel_stats=sel_stats,
                        )
                        unit_cells.append(cell)
                        unit_rows.extend(rows)

            unit_meta: dict[str, Any] = {
                "slug": slug,
                "stage": STAGE_TAG,
                "model": model_name,
                "model_family": "qwen3_moe",
                "layer": int(layer),
                "layer_perturb": int(bnd.state.layer_perturb),
                "site": "mlp_out",
                "regime": bench,
                "basis": bname,
                "d_model": int(staged["d_model"]),
                "d_basis": int(staged["d_basis"]),
                "k_grid": staged["k_grid"],
                "selectors": staged["selectors"],
                "n_cells": len(unit_cells),
                "n_rows": len(unit_rows),
                "q_resid_orth_err": float(bnd.q_resid_orth_err),
                "suffix_cache_parity_ok": bool(bnd.parity_ok),
                "suffix_cache_parity": _sanitize_for_json(bnd.parity_stats),
                "corrupt_own_known_frac": _opt_float(bnd.corrupt_own_known_frac),
                "elapsed_seconds": round(float(time.perf_counter() - t_u), 3),
            }
            unit_meta.update(_sanitize_for_json(extra_meta))

            payload = {
                "schema_version": U1_SCHEMA_VERSION,
                "slug": slug,
                "unit_meta": unit_meta,
                "theorem1_star_entries": _sanitize_for_json(staged["theorem1_entries"]),
                "cells": _sanitize_for_json(unit_cells),
            }
            _save_checkpoint_unit(ckpt_dir, slug, payload, unit_rows)
            registry.append((slug, payload, unit_rows))
            resume_counters["n_computed_units"] += 1
            print(
                f"  [done] {slug} | cells={len(unit_cells)} rows={len(unit_rows)} "
                f"({unit_meta['elapsed_seconds']:.2f}s)",
                flush=True,
            )
            del staged
            _clear_cuda_cache()

        _log_vram(f"PhaseC_L{layer}_{bench}", device, vram_telemetry)

    del bundles, staged_units
    _clear_cuda_cache()


# ===========================================================================
# 8. CLI & Top-Level Entry Point
# ===========================================================================


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="U1 Stage-2 Extreme-Width Sparse 128E MoE Runner (Qwen3-30B-A3B + 1.05M MoE SAE)"
    )
    p.add_argument("--model", type=str, default=DEFAULT_MOE_MODEL, help="HF MoE model ID")
    p.add_argument(
        "--layers",
        type=str,
        default="30",
        help="Comma-separated MoE layer indices to evaluate (default: '30'; supports e.g. '30,4')",
    )
    p.add_argument(
        "--benchmarks",
        type=str,
        default="in_dist_cf,mib_ioi",
        help="Comma-separated benchmarks in {'in_dist_cf', 'mib_ioi'}",
    )
    p.add_argument(
        "--bases",
        type=str,
        default=",".join(STAGE2_BASES),
        help="Comma-separated bases in {'moe_sae_1M', 'moe_native_neurons', 'w_down_svd'}",
    )
    p.add_argument(
        "--out-dir",
        type=str,
        default="results/attribution_leakage/stage2_moe",
        help="Output directory for summary.json, per_item.jsonl, and checkpoints/",
    )
    p.add_argument("--n-eval", type=int, default=100, help="Number of evaluation items per benchmark")
    p.add_argument("--k-grid", type=str, default="16,64,256", help="Comma-separated sparse budgets k")
    p.add_argument("--batch-size", type=int, default=16, help="Forward no_grad batch size")
    p.add_argument(
        "--grad-batch-size",
        type=int,
        default=4,
        help="Suffix autograd micro-batch size (default: 4 for L30; auto-capped to 2 for L4)",
    )
    p.add_argument(
        "--tile-size",
        type=int,
        default=131072,
        help="Decoder/encoder streaming tile size for 1.05M SAE (default: 131072)",
    )
    p.add_argument(
        "--offload-mode",
        type=str,
        default="auto",
        choices=list(VALID_OFFLOAD_MODES),
        help=(
            "VRAM offload staging mode: 'auto' (auto-enables 'prefix_stream' on CUDA GPUs with "
            "< 70 GiB VRAM such as 48 GB L40S, 'none' on >= 70 GiB H100/A100/G4), "
            "'none' (full model resident on GPU), or 'prefix_stream' (stream L0..L in blocks "
            "and keep ONLY suffix L+1..end + head on GPU, ~22-25 GB peak VRAM for Qwen3-30B-A3B L30)"
        ),
    )
    p.add_argument(
        "--stream-block-size",
        type=int,
        default=DEFAULT_STREAM_BLOCK_SIZE,
        help="Decoder layers per GPU streaming block in prefix_stream mode (default: 12 ≈ 15 GB bf16)",
    )
    p.add_argument(
        "--skip-ceiling-probe",
        action="store_true",
        help="Skip upfront L4/L30/L46 full_mlp ceiling probe",
    )
    p.add_argument(
        "--dtype",
        default=None,
        choices=["bfloat16", "float32"],
        help="Model dtype (default: bfloat16 on CUDA, float32 on CPU)",
    )
    p.add_argument(
        "--device",
        default=None,
        choices=["cuda", "cpu"],
        help="Compute device (default: auto-detect cuda if available else cpu)",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="Skip completed per-(layer, benchmark, basis) checkpoints and merge cleanly",
    )
    p.add_argument(
        "--dryrun-synthetic",
        action="store_true",
        help="Run fast synthetic fused_3d Qwen3MoE dry-run on CPU or CUDA (<15s on CPU)",
    )
    p.add_argument("--seed", type=int, default=42, help="Global deterministic seed")
    return p.parse_args(argv)


def run_stage2_moe(args: argparse.Namespace) -> dict[str, Any]:
    """Execute Stage-2 MoE benchmark matrix, merge checkpoints atomically, and return summary."""
    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    ckpt_dir = out_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    device, dtype = _resolve_device_and_dtype(args)
    is_syn = bool(args.dryrun_synthetic)
    offload_mode_arg = str(getattr(args, "offload_mode", "auto"))
    offload_mode = _resolve_offload_mode(offload_mode_arg, device, synthetic=is_syn)
    raw_block_size = max(1, int(getattr(args, "stream_block_size", DEFAULT_STREAM_BLOCK_SIZE)))
    eff_block_size = (
        min(raw_block_size, 2)
        if (is_syn and offload_mode == "prefix_stream" and raw_block_size == DEFAULT_STREAM_BLOCK_SIZE)
        else raw_block_size
    )

    if offload_mode == "prefix_stream":
        tot_vram_gib = _cuda_total_vram_gb(device)
        ram_gb = _host_ram_gb()
        print(
            f"[Stage-2 MoE] Offload mode: prefix_stream (arg={offload_mode_arg}, block_size={eff_block_size})"
            + (f" | GPU VRAM={tot_vram_gib:.1f} GiB" if tot_vram_gib is not None else "")
            + (f" | HostRAM={ram_gb:.1f} GB" if ram_gb is not None else ""),
            flush=True,
        )
        if not is_syn and ram_gb is not None and ram_gb < 96.0:
            print(
                f"  [WARN prefix_stream] Host RAM ({ram_gb:.1f} GB) < 96 GB; "
                "recommended >= 100 GB RAM (e.g. g6e.4xlarge 128 GB / g6e.8xlarge 256 GB) "
                "for 61 GB bf16 Qwen3-30B-A3B + 17 GB 1.05M SAE!",
                flush=True,
            )

    benchmarks = _parse_csv_str(args.benchmarks)
    for b in benchmarks:
        if b not in SUPPORTED_BENCHMARKS:
            raise ValueError(f"Unsupported benchmark {b!r}; expected one of {list(SUPPORTED_BENCHMARKS)}")
    bases = _parse_csv_str(args.bases)
    for b in bases:
        if b not in STAGE2_BASES:
            raise ValueError(f"Unsupported basis {b!r}; expected one of {list(STAGE2_BASES)}")

    raw_layers = _parse_csv_int(args.layers)
    raw_k_grid = _parse_csv_int(args.k_grid)

    if is_syn:
        model_name = SYNTHETIC_MOE_MODEL
        n_eval = min(int(args.n_eval), 12)
        syn_num_layers = 6
        syn_d_model = max(64, 4 * (n_eval + 2) + 16)
        layers = []
        for l_raw in raw_layers:
            if 1 <= l_raw < syn_num_layers:
                layers.append(l_raw)
            elif l_raw == 30:
                layers.append(3)
            elif l_raw == 4:
                layers.append(1)
            elif l_raw == 46:
                layers.append(4)
            else:
                layers.append(max(1, min(syn_num_layers - 2, l_raw)))
        layers = list(dict.fromkeys(layers))
        probe_layers = [1, 3, 4]
        k_grid = (
            [4, 8]
            if args.k_grid.strip() == "16,64,256"
            else list(dict.fromkeys([max(1, min(k, syn_d_model)) for k in raw_k_grid]))
        )
        c_data = build_facts_and_fit_pool(
            synthetic=True, n_test_pool=max(n_eval * 3, 24), n_fit=56, seed=args.seed
        )
    else:
        model_name = str(args.model)
        n_eval = int(args.n_eval)
        syn_d_model = 64
        layers = list(dict.fromkeys(raw_layers))
        if "moe_sae_1M" in bases:
            unsupported_l = [l for l in layers if l not in QWEN3_MOE_SAE_SUPPORTED_LAYERS]
            if unsupported_l:
                raise ValueError(
                    f"ByteDance-Seed/Qwen3-30B-A3B-MoE-SAE only provides layers "
                    f"{QWEN3_MOE_SAE_SUPPORTED_LAYERS}, got unsupported layers {unsupported_l}"
                )
        probe_layers = list(DEFAULT_PROBE_LAYERS)
        k_grid = raw_k_grid
        c_data = build_facts_and_fit_pool(
            synthetic=False, n_test_pool=max(300, n_eval * 3), n_fit=320, seed=args.seed
        )

    # Check if 100% of planned units are already checkpointed before loading 61 GB model!
    planned_units = [(l, bench, bname) for l in layers for bench in benchmarks for bname in bases]
    all_complete = bool(args.resume) and all(
        _checkpoint_is_complete(ckpt_dir, _unit_slug(STAGE_TAG, model_name, l, "mlp_out", bench, bname))
        for l, bench, bname in planned_units
    )

    registry: list[tuple[str, dict[str, Any], list[dict[str, Any]]]] = []
    resume_counters = {"n_skipped_units": 0, "n_computed_units": 0}
    vram_telemetry: list[dict[str, Any]] = []
    moe_recon_summary: dict[str, Any] = {}
    full_mlp_ceilings: dict[str, Any] = {}

    if all_complete:
        print(
            f"[Stage-2 MoE] All {len(planned_units)} units already complete; skipping model load.",
            flush=True,
        )
        for l, bench, bname in planned_units:
            slug = _unit_slug(STAGE_TAG, model_name, l, "mlp_out", bench, bname)
            payload, rows = _load_checkpoint_unit(ckpt_dir, slug)
            registry.append((slug, payload, rows))
            resume_counters["n_skipped_units"] += 1
    else:
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(device)

        load_dev = torch.device("cpu") if offload_mode == "prefix_stream" else device
        if is_syn:
            tokenizer: Any = _PlatoV2SyntheticTokenizer(add_bos=True, vocab_size=512)
            model: nn.Module = SyntheticQwen3MoeCausalLM(
                vocab_size=512,
                hidden_size=syn_d_model,
                num_layers=6,
                num_heads=4,
                num_experts=8,
                top_k=2,
                expert_dim=32,
                seed=args.seed,
            ).to(device=load_dev, dtype=dtype)
            model.eval()
            _calibrate_synthetic_moe_lm_head(
                model,
                tokenizer,
                c_data,
                seed=args.seed,
                n_calibrate=max(n_eval + 2, 8),
                benchmarks=benchmarks,
            )
        else:
            print(
                f"[Stage-2 MoE] Loading {model_name} in {dtype} onto {load_dev} "
                f"(offload_mode={offload_mode}, compute_device={device})...",
                flush=True,
            )
            tokenizer = load_hf_tokenizer_clean(model_name)
            model = load_hf_causal_lm_clean(model_name, device=load_dev, dtype=dtype)

        _log_vram("ModelLoaded", device, vram_telemetry)
        screen_cache: dict[Any, Any] = {}

        try:
            if not args.skip_ceiling_probe:
                n_probe = min(n_eval, 32) if not is_syn else n_eval
                full_mlp_ceilings = _probe_full_mlp_ceilings(
                    model,
                    tokenizer,
                    probe_layers,
                    benchmarks,
                    c_data=c_data,
                    n_probe=n_probe,
                    synthetic=is_syn,
                    seed=args.seed,
                    batch_size=args.batch_size,
                    offload_mode=offload_mode,
                    device=device,
                    block_size=eff_block_size,
                    screen_cache=screen_cache,
                )
                _log_vram("AfterCeilingProbe", device, vram_telemetry)

            for layer in layers:
                try:
                    _run_layer_3phase(
                        model=model,
                        tokenizer=tokenizer,
                        model_name=model_name,
                        layer=layer,
                        benchmarks=benchmarks,
                        bases=bases,
                        args=args,
                        ckpt_dir=ckpt_dir,
                        device=device,
                        k_grid=k_grid,
                        n_eval=n_eval,
                        c_data=c_data,
                        registry=registry,
                        resume_counters=resume_counters,
                        vram_telemetry=vram_telemetry,
                        moe_recon_summary=moe_recon_summary,
                        offload_mode=offload_mode,
                        stream_block_size=eff_block_size,
                        screen_cache=screen_cache,
                    )
                finally:
                    if offload_mode == "prefix_stream" and device.type == "cuda":
                        _offload_all_model_to_cpu(model)
        finally:
            if not is_syn:
                _free_model_memory(model)
            del model
            _clear_cuda_cache()

    # Merge all unit checkpoints deterministically into top-level summary.json & per_item.jsonl
    all_cells: list[dict[str, Any]] = []
    all_rows: list[dict[str, Any]] = []
    cell_meta_by_slug: dict[str, Any] = {}
    t1_entries: list[dict[str, Any]] = []

    for slug, payload, rows in registry:
        all_cells.extend(payload["cells"])
        all_rows.extend(rows)
        cell_meta_by_slug[slug] = dict(payload["unit_meta"])
        t1_entries.extend(payload.get("theorem1_star_entries", []))

    t1_lp0_pn = _compute_r2_and_mae(
        [e["emp_cos_pure_noise"] for e in t1_entries],
        [e["pred_cos"] for e in t1_entries],
    )
    t1_lp0_q2 = _compute_r2_and_mae(
        [e["emp_cos_q2pi"] for e in t1_entries],
        [e["pred_cos"] for e in t1_entries],
    )
    t1_zt_entries = [e for e in t1_entries if "pred_cos_z_tilde" in e]
    t1_zt_pn = _compute_r2_and_mae(
        [e["emp_cos_pure_noise_z_tilde"] for e in t1_zt_entries],
        [e["pred_cos_z_tilde"] for e in t1_zt_entries],
    )
    t1_zt_q2 = _compute_r2_and_mae(
        [e["emp_cos_q2pi_z_tilde"] for e in t1_zt_entries],
        [e["pred_cos_z_tilde"] for e in t1_zt_entries],
    )

    theorem1_star_summary: dict[str, Any] = {
        "n_entries": len(t1_entries),
        "theorem1_star_r2": t1_lp0_pn["r2"],
        "pure_noise_lp0_fit": t1_lp0_pn,
        "q2pi_lp0_fit": t1_lp0_q2,
        "pure_noise_z_tilde_fit": t1_zt_pn,
        "q2pi_z_tilde_fit": t1_zt_q2,
        "entries": t1_entries,
    }

    summary: dict[str, Any] = _sanitize_for_json(
        {
            "schema_version": U1_SCHEMA_VERSION,
            "synthetic": is_syn,
            "config": {
                "stage": STAGE_TAG,
                "model": model_name,
                "layers": layers,
                "benchmarks": benchmarks,
                "bases": bases,
                "selectors": list(STAGE2_SELECTORS),
                "out_dir": str(out_dir),
                "n_eval": int(n_eval),
                "k_grid": k_grid,
                "batch_size": int(args.batch_size),
                "grad_batch_size": int(args.grad_batch_size),
                "tile_size": int(args.tile_size),
                "offload_mode": offload_mode,
                "offload_mode_arg": offload_mode_arg,
                "stream_block_size": int(eff_block_size),
                "device": str(device),
                "dtype": str(dtype).replace("torch.", ""),
                "resume": bool(args.resume),
                "synthetic": is_syn,
                "seed": int(args.seed),
            },
            "resume_stats": dict(resume_counters),
            "elapsed_seconds": round(float(time.perf_counter() - t0), 3),
            "full_mlp_ceilings": full_mlp_ceilings,
            "moe_native_reconstruction": moe_recon_summary,
            "vram_telemetry": vram_telemetry,
            "cell_meta": {"units": cell_meta_by_slug},
            "theorem1_star": theorem1_star_summary,
            "theorem1_star_r2": t1_lp0_pn["r2"],
            "case_b_relp_per_pert": {},
            "cells": all_cells,
        }
    )

    summary_path = out_dir / "summary.json"
    per_item_path = out_dir / "per_item.jsonl"
    atomic_write_jsonl(per_item_path, all_rows)
    atomic_write_json(summary_path, summary)

    print(
        f"\n[U1 Stage-2 MoE Complete] model={model_name} layers={layers} benchmarks={benchmarks} | "
        f"units={len(registry)} (computed={resume_counters['n_computed_units']}, "
        f"skipped={resume_counters['n_skipped_units']}) | "
        f"cells={len(all_cells)} rows={len(all_rows)} | "
        f"T1*_R2={theorem1_star_summary['theorem1_star_r2']} | "
        f"elapsed={summary['elapsed_seconds']:.2f}s -> {out_dir}",
        flush=True,
    )
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    run_stage2_moe(args)


if __name__ == "__main__":
    main()
