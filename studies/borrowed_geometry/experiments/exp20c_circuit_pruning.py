#!/usr/bin/env python3
"""Exp 20C-2 — Zero-Data Circuit-Preserving Layer Pruning (Local vs Algorithmic Dissociation).

Tests a zero-retraining, zero-benchmark-data practical capability directly derived from our
Local-vs.-Algorithmic Compression Dissociation:
  - Standard ShortGPT (Men et al., ACL 2025) prunes layers with smallest Block Influence
    BI = 1 - cos(h_in, h_out), which preserves average prose geometry but deletes sparse
    algorithmic-circuit layers (devastating GSM8K / multi-step reasoning).
  - Hypothesis: Selecting pruned layers via zero-data synthetic algorithmic-circuit
    sensitivity (`M-CHI-det`) or parameter-free Two-Axis Min-Sum-Rank (`M-CHI-det + WT2-KLD`)
    under identical iterative greedy selection preserves held-out GSM8K + Passkey-2K +
    MultiKey-Passkey-3K + ARC at the exact same 15% and 25% layer reduction with ZERO
    fine-tuning and ZERO benchmark data.

Six fair head-to-head layer-selection methods (identical candidate pool 1..L-2, identical
k_15 = round(0.15*L) and k_25 = round(0.25*L)):
  1. `shortgpt_bi`     : lowest Block Influence BI (Pass 0; Men et al. ACL 2025 baseline)
  2. `wt2_kld_loo`     : lowest single-layer LOO WikiText-2 Token-KLD (Pass 0)
  3. `mchi_det_loo`    : lowest single-layer LOO M-CHI-det drop (Pass 0; ZERO DATA)
  4. `wt2_kld_greedy`  : iterative greedy minimizing fast WT2 Token-KLD
  5. `mchi_det_greedy` : iterative greedy minimizing fast M-CHI-det drop (ZERO DATA)
  6. `two_axis_greedy` : iterative greedy minimizing rank(WT2-KLD) + rank(M-CHI-det drop)
                         (zero scale hyperparameters; tie-break by rank_mchi)

Models (4 distinct ungated 4B–8B architectures):
  - `qwen3_4b_inst`   : Qwen/Qwen3-4B-Instruct-2507        (L=36 -> k_15=5, k_25=9)
  - `qwen3_8b`        : Qwen/Qwen3-8B                      (L=36 -> k_15=5, k_25=9)
  - `llama31_8b_inst` : unsloth/Meta-Llama-3.1-8B-Instruct (L=32 -> k_15=5, k_25=8)
  - `olmo2_7b_inst`   : allenai/OLMo-2-1124-7B-Instruct    (L=32 -> k_15=5, k_25=8)
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import inspect
import json
import math
import random
import sys
import time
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
from studies.borrowed_geometry.experiments.exp20b_track_b_sota_head_to_head import (
    HELDOUT_MODELS,
    _DryWordTokenizer,
    _batched_greedy_generate,
    _cleanup,
    _eos_token_id,
    _load_exp20b_corpora,
    _pad_token_id,
    _select_wt2_chunks,
    build_wt2_reference_cache,
    compute_frozen_mchi,
    eval_heldout_ground_truth,
    eval_wt2_diagnostic_suite,
    run_mchi_v2_battery,
)
from studies.borrowed_geometry.lib.circuit_health import _safe_token_pool
from studies.borrowed_geometry.lib.exp17_schema import SCHEMA_VERSION, atomic_write_json
from studies.borrowed_geometry.lib.exp17a_physics import strip_non_json, sync_dir_to_s3


# ---------------------------------------------------------------------------
# Experiment Constants & Model Registry
# ---------------------------------------------------------------------------

DEFAULT_PRUNING_MODELS: tuple[str, ...] = (
    "qwen3_4b_inst",
    "qwen3_8b",
    "llama31_8b_inst",
    "olmo2_7b_inst",
)

SELECTION_METHODS: tuple[str, ...] = (
    "shortgpt_bi",
    "wt2_kld_loo",
    "mchi_det_loo",
    "wt2_kld_greedy",
    "mchi_det_greedy",
    "two_axis_greedy",
)

PRUNE_PCTS: tuple[int, ...] = (15, 25)

PHI_SYM_SCALE: float = 6.0

# Disjoint seed from Exp 20B final M-CHI-v2 eval (20261230) so selection probes never reuse eval items
SELECTION_PROBE_SEED: int = 20260701
FINAL_MCHI_EVAL_SEED: int = 20261230

_MULTIKEY_CODENAMES: tuple[str, ...] = (
    "ALPHA-7", "BRAVO-3", "COBALT-9", "DELTA-4",
    "EMBER-2", "FALCON-8", "GRANITE-5", "HARBOR-6",
    "IVORY-1", "JASPER-4", "KESTREL-7", "LANTERN-9",
)


def compute_prune_counts(n_layers: int) -> tuple[int, int]:
    """Return exact `(k_15, k_25)` layer counts from candidate pool `range(1, n_layers - 1)`.

    Matches standard `ShortGPT` / `LaCo` practice (protecting layer 0 and layer L-1):
      - L=36 -> (5, 9)
      - L=32 -> (5, 8)
      - L=8  -> (1, 2) (dry test model)
    """
    n_cands = max(0, int(n_layers) - 2)
    if n_cands == 0:
        return 0, 0
    k_15 = max(1, int(round(0.15 * int(n_layers))))
    k_25 = max(k_15, int(round(0.25 * int(n_layers))))
    if n_cands >= 2 and k_25 == k_15:
        k_25 = min(n_cands, k_15 + 1)
    k_15 = min(k_15, n_cands)
    k_25 = min(k_25, n_cands)
    return int(k_15), int(k_25)


def make_dry_pruning_model(
    device: torch.device,
    *,
    num_layers: int = 8,
    seed: int = 20301,
) -> tuple[nn.Module, _DryWordTokenizer]:
    """Deterministic zero-network tiny Llama model with `num_layers=8` for CPU tests & `--dry`."""
    from transformers import LlamaConfig, LlamaForCausalLM

    cfg = LlamaConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=int(num_layers),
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
# Clean, Reversible Multi-Layer Identity Bypass Context Manager
# ---------------------------------------------------------------------------

def _get_decoder_layers(model: nn.Module) -> nn.ModuleList:
    """Locate the transformer decoder `ModuleList` across Llama / Qwen3 / OLMo-2 / GPT-style models."""
    base = getattr(model, "model", None)
    if base is not None and hasattr(base, "layers"):
        return base.layers
    if hasattr(model, "layers"):
        return model.layers
    tr = getattr(model, "transformer", None)
    if tr is not None and hasattr(tr, "h"):
        return tr.h
    raise AttributeError(f"Cannot locate decoder layer list on {type(model).__name__}")


def _layer_returns_tuple(layer: nn.Module) -> bool:
    """Detect whether a decoder layer returns a tuple (HF 4.x) or single Tensor (HF 5.x+)."""
    try:
        sig = inspect.signature(layer.forward)
        ann = sig.return_annotation
        if ann is not inspect.Signature.empty:
            ann_s = str(ann).lower()
            if "tuple" in ann_s:
                return True
            if "tensor" in ann_s:
                return False
    except (TypeError, ValueError):
        pass
    try:
        src = inspect.getsource(layer.forward)
        for line in reversed(src.splitlines()):
            s = line.strip()
            if s.startswith("return "):
                expr = s[len("return "):].strip()
                if expr.startswith("(") or "," in expr or expr == "outputs":
                    return True
                return False
    except (OSError, TypeError):
        pass
    return False


class _BypassLayer(nn.Module):
    """Exact identity pass-through replacement for a pruned decoder layer.

    Preserves `attention_type` and `layer_idx` metadata and mirrors the original layer's
    return signature (single `Tensor` on `transformers>=5.x` vs `(hidden_states,)` tuple on
    4.x / custom tuple-returning layers), compatible with both `use_cache=False` forward passes
    and `model.generate(..., use_cache=True)` across Qwen3, Llama-3.1, and OLMo-2.
    """

    def __init__(self, orig_layer: nn.Module, *, returns_tuple: bool | None = None) -> None:
        super().__init__()
        if hasattr(orig_layer, "attention_type"):
            self.attention_type = orig_layer.attention_type
        if hasattr(orig_layer, "layer_idx"):
            self.layer_idx = orig_layer.layer_idx
        self._returns_tuple = (
            _layer_returns_tuple(orig_layer) if returns_tuple is None else bool(returns_tuple)
        )

    def forward(self, hidden_states: Tensor, *args: Any, **kwargs: Any) -> Any:
        if self._returns_tuple:
            return (hidden_states,)
        return hidden_states


@contextlib.contextmanager
def bypass_layers_ctx(
    model: nn.Module,
    layer_indices: Sequence[int],
) -> Iterator[None]:
    """Reversibly replace `layers[i]` for `i in layer_indices` with exact identity `_BypassLayer`.

    Guarantees exact original module restoration on normal exit or exception, with zero weight
    copies and full inference speedup (skipped attention + MLP compute).
    """
    layers = _get_decoder_layers(model)
    n_L = len(layers)
    unique_idx = sorted(set(int(i) for i in layer_indices))
    if not unique_idx:
        yield
        return

    for li in unique_idx:
        if li < 0 or li >= n_L:
            raise IndexError(f"Layer index {li} out of range for model with {n_L} layers")

    saved: dict[int, nn.Module] = {}
    try:
        for li in unique_idx:
            orig = layers[li]
            saved[li] = orig
            layers[li] = _BypassLayer(orig)
        yield
    finally:
        for li, orig in saved.items():
            layers[li] = orig


# ---------------------------------------------------------------------------
# Symmetric Margin Squashing & Unified M-CHI-v2 / M-CHI-sym / M-CHI-det Scoring
# ---------------------------------------------------------------------------

def phi_sym(margin: float, scale: float = PHI_SYM_SCALE) -> float:
    """Symmetric overflow-safe margin squash `sigmoid(m / 6.0)`."""
    z = max(-60.0, min(60.0, -float(margin) / float(scale)))
    return 1.0 / (1.0 + math.exp(z))


def compute_mchi_det_from_components(
    c1_acc: float,
    c1_margin: float,
    c2_acc: float,
    c2_margin: float,
    c4_acc: float,
    c4_margin: float,
) -> dict[str, float]:
    """Compute symmetric deterministic `M-CHI-det = 100 * (C1_sym + C2_sym + C4_det) / 3.0`."""
    c1_sym = 0.5 * float(c1_acc) + 0.5 * phi_sym(float(c1_margin))
    c2_sym = 0.5 * float(c2_acc) + 0.5 * phi_sym(float(c2_margin))
    c4_det = 0.5 * float(c4_acc) + 0.5 * phi_sym(float(c4_margin))
    mchi_det = 100.0 * (c1_sym + c2_sym + c4_det) / 3.0
    return {
        "mchi_det": float(mchi_det),
        "c1_sym": float(c1_sym),
        "c2_sym": float(c2_sym),
        "c4_det": float(c4_det),
        "c1_acc": float(c1_acc),
        "c1_margin": float(c1_margin),
        "c2_acc": float(c2_acc),
        "c2_margin": float(c2_margin),
        "c4_acc": float(c4_acc),
        "c4_margin": float(c4_margin),
    }


def compute_mchi_suite_from_v2_output(mchi_v2_out: Mapping[str, Any]) -> dict[str, float]:
    """Derive exact `M-CHI-v2`, `M-CHI-sym`, and `M-CHI-det` from a full `run_mchi_v2_battery` output."""
    p1 = mchi_v2_out["induction_lag_margin"]
    p2 = mchi_v2_out["multihop_pointer_chasing"]
    p4 = mchi_v2_out["trace_termination_integrity"]

    mchi_v2 = compute_frozen_mchi(p1, p2, p4)
    det = compute_mchi_det_from_components(
        c1_acc=float(p1["mean_top1_acc"]),
        c1_margin=float(p1["mean_signed_margin"]),
        c2_acc=float(p2["mean_cand_acc"]),
        c2_margin=float(p2["mean_cand_margin"]),
        c4_acc=float(p4["final_state_cand_acc"]),
        c4_margin=float(p4["final_state_margin"]),
    )
    rep4 = float(p4["greedy_rep4_loop_rate"])
    c4_eff = max(0.0, float(det["c4_acc"]) * (1.0 - rep4))
    c4_sym = 0.5 * c4_eff + 0.5 * phi_sym(float(det["c4_margin"]))
    mchi_sym = 100.0 * (det["c1_sym"] + det["c2_sym"] + c4_sym) / 3.0
    return {
        "mchi_v2": float(mchi_v2),
        "mchi_sym": round(float(mchi_sym), 2),
        "mchi_det": round(float(det["mchi_det"]), 2),
        "c1_sym": float(det["c1_sym"]),
        "c2_sym": float(det["c2_sym"]),
        "c4_det": float(det["c4_det"]),
        "c4_sym": float(c4_sym),
    }


# ---------------------------------------------------------------------------
# Fast, Deterministic Selection Probes (ZERO Benchmark Data!)
# ---------------------------------------------------------------------------

def _pack_candidate_batch(
    tokenizer: Any,
    prompts: Sequence[tuple[str, int, Sequence[int]]],
) -> dict[str, Tensor]:
    """Pre-tokenize & left-pad a candidate next-token batch into vectorized integer tensors."""
    pad_id = _pad_token_id(tokenizer)
    seqs = [tokenizer.encode(p, add_special_tokens=True) for p, _, _ in prompts]
    bsz = len(seqs)
    max_len = max(len(s) for s in seqs)
    max_c = max(len(cands) for _, _, cands in prompts)

    inp = torch.full((bsz, max_len), pad_id, dtype=torch.long)
    mask = torch.zeros((bsz, max_len), dtype=torch.long)
    target_tids = torch.zeros((bsz,), dtype=torch.long)
    cand_tids = torch.zeros((bsz, max_c), dtype=torch.long)
    cand_mask = torch.zeros((bsz, max_c), dtype=torch.bool)

    for bi, (s, (_, tgt, cands)) in enumerate(zip(seqs, prompts)):
        inp[bi, max_len - len(s) :] = torch.tensor(s, dtype=torch.long)
        mask[bi, max_len - len(s) :] = 1
        target_tids[bi] = int(tgt)
        c_list = [int(c) for c in cands]
        cand_tids[bi, : len(c_list)] = torch.tensor(c_list, dtype=torch.long)
        cand_mask[bi, : len(c_list)] = True

    return {
        "input_ids": inp,
        "attention_mask": mask,
        "target_tids": target_tids,
        "cand_tids": cand_tids,
        "cand_mask": cand_mask,
    }


def build_fast_mchi_det_inputs(
    tokenizer: Any,
    *,
    seed: int = SELECTION_PROBE_SEED,
    c1_lags: Sequence[int] = (16, 64, 256, 512),
    c1_n_seqs: int = 4,
    c2_hops: Sequence[int] = (1, 2, 3),
    c2_n_items: int = 16,
    c2_n_distractors: int = 4,
    c4_n_items: int = 16,
    dry: bool = False,
) -> dict[str, Any]:
    """Pre-tokenize the deterministic synthetic micro-battery ONCE per model (zero benchmark data).

    - `C1`: teacher-forced pure random-token induction across lags (16, 64, 256, 512), n_seqs=4
    - `C2`: 1/2/3-hop symbolic pointer chasing over distractors, n_items=16 per hop
    - `C4`: deterministic mod-10 counter trace final-state next-token accuracy & margin, n_items=16
            (NO greedy rollouts!)
    """
    if dry:
        c1_lags = (8, 16)
        c1_n_seqs = 2
        c2_n_items = 4
        c4_n_items = 4

    pool = _safe_token_pool(tokenizer, max_pool=8192)
    _bos = getattr(tokenizer, "bos_token_id", None)
    bos_id = int(_bos) if _bos is not None else _eos_token_id(tokenizer)

    # --- C1: Induction sequences pre-packed by lag ---
    rng1 = random.Random(int(seed) + 101)
    c1_batches: list[dict[str, Any]] = []
    for lag in c1_lags:
        seqs: list[list[int]] = []
        for _ in range(int(c1_n_seqs)):
            if len(pool) >= lag:
                seg = rng1.sample(list(pool), lag)
            else:
                seg = [rng1.choice(pool) for _ in range(lag)]
            seqs.append([bos_id] + seg + seg)
        # Split lag=512 into chunks of 2 to keep peak fp32 logits small (~600 MB)
        bs = 4 if lag <= 256 else 2
        sub_batches = [
            torch.tensor(seqs[i0 : i0 + bs], dtype=torch.long)
            for i0 in range(0, len(seqs), bs)
        ]
        c1_batches.append({"lag": int(lag), "chunks": sub_batches})

    # --- C2: 1/2/3-hop pointer chasing pre-packed per hop ---
    rng2 = random.Random(int(seed) + 202)
    c2_batches: list[dict[str, Any]] = []
    for k_hop in c2_hops:
        prompts: list[tuple[str, int, list[int]]] = []
        need_nodes = int(k_hop) + 1 + 2 * int(c2_n_distractors)
        for _ in range(int(c2_n_items)):
            toks = rng2.sample(list(pool), min(need_nodes, len(pool)))
            words = [tokenizer.decode([t], skip_special_tokens=True).strip() for t in toks]
            chain = words[: k_hop + 1]
            chain_tids = toks[: k_hop + 1]
            edges = [(chain[j], chain[j + 1]) for j in range(k_hop)]
            rem = words[k_hop + 1 :]
            for j in range(0, len(rem) - 1, 2):
                edges.append((rem[j], rem[j + 1]))
            rng2.shuffle(edges)
            lines = [f"{a} -> {b}" for a, b in edges]
            rem_pool = [t for t in pool if t not in toks]
            demo_toks = rng2.sample(rem_pool, min(k_hop + 1, len(rem_pool)))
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
            target_tid = int(chain_tids[-1])
            cand_tids = list(dict.fromkeys([int(t) for t in toks[1:]]))[:12]
            if target_tid not in cand_tids:
                cand_tids.append(target_tid)
            prompts.append((p, target_tid, cand_tids))
        c2_batches.append({"hop": int(k_hop), "batch": _pack_candidate_batch(tokenizer, prompts)})

    # --- C4: Deterministic mod-10 counter trace final-state next-token (NO greedy rollouts!) ---
    rng4 = random.Random(int(seed) + 404)
    digit_tids: dict[int, int] = {}
    for d in range(10):
        enc = tokenizer.encode(str(d), add_special_tokens=False)
        if len(enc) == 1:
            digit_tids[d] = int(enc[0])
    use_digits = len(digit_tids) == 10
    all_d_tids = (
        list(digit_tids.values())
        if use_digits
        else list(range(3, min(13, int(getattr(tokenizer, "vocab_size", 32)))))
    )

    c4_prompts: list[tuple[str, int, list[int]]] = []
    for _ in range(int(c4_n_items)):
        shots = []
        for _ in range(2):
            cur = rng4.randint(0, 9)
            ops = [rng4.choice((+1, -1)) for _ in range(4)]
            seq = [str(cur)]
            for op in ops:
                cur = (cur + op) % 10
                seq.append(f"{'+1' if op > 0 else '-1'}={cur}")
            shots.append("Trace: " + " ".join(seq) + " END")
        cur = rng4.randint(0, 9)
        ops = [rng4.choice((+1, -1)) for _ in range(4)]
        parts = [str(cur)]
        for op in ops[:-1]:
            cur = (cur + op) % 10
            parts.append(f"{'+1' if op > 0 else '-1'}={cur}")
        last_op = ops[-1]
        final_val = (cur + last_op) % 10
        prefix_state = "\n".join(shots) + "\nTrace: " + " ".join(parts) + f" {'+1' if last_op > 0 else '-1'}="
        tgt_tid = digit_tids[final_val] if use_digits else all_d_tids[final_val % len(all_d_tids)]
        c4_prompts.append((prefix_state, int(tgt_tid), list(all_d_tids)))
    c4_batch = _pack_candidate_batch(tokenizer, c4_prompts)

    return {
        "seed": int(seed),
        "c1_lags": [int(x) for x in c1_lags],
        "c1_n_seqs": int(c1_n_seqs),
        "c2_hops": [int(x) for x in c2_hops],
        "c2_n_items": int(c2_n_items),
        "c4_n_items": int(c4_n_items),
        "c1_batches": c1_batches,
        "c2_batches": c2_batches,
        "c4_batch": c4_batch,
    }


@torch.no_grad()
def _score_packed_candidate_batch(
    model: nn.Module,
    packed: Mapping[str, Tensor],
    device: torch.device,
) -> tuple[float, float]:
    """Vectorized GPU next-token candidate accuracy & margin (zero Python inner loop)."""
    inp = packed["input_ids"].to(device, non_blocking=True)
    mask = packed["attention_mask"].to(device, non_blocking=True)
    target_tids = packed["target_tids"].to(device, non_blocking=True)
    cand_tids = packed["cand_tids"].to(device, non_blocking=True)
    cand_mask = packed["cand_mask"].to(device, non_blocking=True)

    last_logits = model(input_ids=inp, attention_mask=mask, use_cache=False).logits[:, -1, :].float()
    c_logits = last_logits.gather(-1, cand_tids)
    c_logits_valid = c_logits.masked_fill(~cand_mask, -1e9)
    best_pos = c_logits_valid.argmax(dim=-1)
    best_tid = cand_tids.gather(-1, best_pos.unsqueeze(-1)).squeeze(-1)
    cand_acc = float((best_tid == target_tids).float().mean().item())

    tgt_logit = last_logits.gather(-1, target_tids.unsqueeze(-1)).squeeze(-1)
    other_mask = cand_mask & (cand_tids != target_tids.unsqueeze(-1))
    has_other = other_mask.any(dim=-1)
    other_logits = c_logits.masked_fill(~other_mask, -1e9)
    best_other = other_logits.max(dim=-1).values
    if not bool(has_other.all().item()):
        top2_vals = torch.topk(last_logits, k=2, dim=-1).values
        best_other = torch.where(has_other, best_other, top2_vals[:, 1])
    cand_margin = float((tgt_logit - best_other).mean().item())
    return cand_acc, cand_margin


@torch.no_grad()
def fast_mchi_det_score(
    model: nn.Module,
    tokenizer: Any,
    prebuilt_inputs: Mapping[str, Any],
    device: torch.device,
) -> dict[str, float]:
    """Deterministic zero-data micro-battery score `M-CHI-det = 100 * (C1_sym + C2_sym + C4_det) / 3.0`.

    Uses pre-tokenized tensors built ONCE per model (~0.15–0.30s per candidate layer on L40S).
    Bit-for-bit deterministic across repeated evaluations.
    """
    _ = tokenizer  # kept in signature for API clarity & parity with callers

    # --- C1: Random-token induction across lags ---
    c1_lag_accs: list[float] = []
    c1_lag_margins: list[float] = []
    for entry in prebuilt_inputs["c1_batches"]:
        lag = int(entry["lag"])
        acc_sum = 0.0
        margin_sum = 0.0
        n_items_lag = 0
        for chunk in entry["chunks"]:
            inp = chunk.to(device, non_blocking=True)
            bsz = int(inp.shape[0])
            logits_all = model(input_ids=inp, use_cache=False).logits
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

            acc_sum += float(correct.mean(dim=-1).sum().item())
            margin_sum += float(signed_margin.mean(dim=-1).sum().item())
            n_items_lag += bsz
            del pred_logits
        c1_lag_accs.append(acc_sum / max(n_items_lag, 1))
        c1_lag_margins.append(margin_sum / max(n_items_lag, 1))

    c1_acc = float(np.mean(c1_lag_accs)) if c1_lag_accs else 0.0
    c1_margin = float(np.mean(c1_lag_margins)) if c1_lag_margins else 0.0

    # --- C2: Multi-hop pointer chasing ---
    c2_accs: list[float] = []
    c2_margins: list[float] = []
    for entry in prebuilt_inputs["c2_batches"]:
        acc_h, marg_h = _score_packed_candidate_batch(model, entry["batch"], device)
        c2_accs.append(acc_h)
        c2_margins.append(marg_h)
    c2_acc = float(np.mean(c2_accs)) if c2_accs else 0.0
    c2_margin = float(np.mean(c2_margins)) if c2_margins else 0.0

    # --- C4: Deterministic trace next-token (no greedy rollouts) ---
    c4_acc, c4_margin = _score_packed_candidate_batch(model, prebuilt_inputs["c4_batch"], device)

    return compute_mchi_det_from_components(
        c1_acc=c1_acc,
        c1_margin=c1_margin,
        c2_acc=c2_acc,
        c2_margin=c2_margin,
        c4_acc=c4_acc,
        c4_margin=c4_margin,
    )


@torch.no_grad()
def build_fast_wt2_ref_cache(
    ref_model: nn.Module,
    wt2_token_ids: Sequence[int],
    *,
    device: torch.device,
    chunk_len: int = 512,
    n_chunks: int = 4,
    batch_size: int = 2,
) -> dict[str, Any]:
    """Build fast 4-chunk x 512-token (2,044-token) WT2 reference cache for greedy layer selection.

    When >= 8 GiB VRAM is free (e.g., L40S 48 GB), caches `ref_lp` and `ref_p` directly on GPU
    (~2.4 GB VRAM) to eliminate PCIe H2D copies across ~500 greedy candidate evaluations (~0.10s/eval).
    """
    t0 = time.time()
    chunks = _select_wt2_chunks(wt2_token_ids, chunk_len=chunk_len, n_chunks=n_chunks)
    if not chunks:
        raise ValueError("WT2 token stream is too short to form even one chunk")

    # Group equal-length chunks cleanly into fixed batches
    chunk_len_eff = min(len(c) for c in chunks)
    chunks = [c[:chunk_len_eff] for c in chunks]

    cache_on_gpu = False
    if device.type == "cuda" and torch.cuda.is_available():
        free_b, _ = torch.cuda.mem_get_info(device)
        cache_on_gpu = free_b >= 8 * (1024**3)

    batches: list[dict[str, Any]] = []
    nll_sum = 0.0
    tok_cnt = 0

    bs = max(1, int(batch_size))
    for i0 in range(0, len(chunks), bs):
        sub = chunks[i0 : i0 + bs]
        inp = torch.tensor(sub, dtype=torch.long, device=device)
        targets = inp[:, 1:]
        logits = ref_model(input_ids=inp, use_cache=False).logits[:, :-1, :]  # [B, L-1, V]
        logits_f = logits.float()
        nll_sum += float(
            F.cross_entropy(logits_f.reshape(-1, logits_f.shape[-1]), targets.reshape(-1), reduction="sum").item()
        )
        tok_cnt += int(targets.numel())

        if cache_on_gpu:
            ref_lp = F.log_softmax(logits_f, dim=-1)
            ref_p = ref_lp.exp()
            batches.append({
                "input_ids": inp,
                "targets": targets,
                "ref_lp_gpu": ref_lp,
                "ref_p_gpu": ref_p,
                "ref_logits_cpu": None,
            })
        else:
            batches.append({
                "input_ids": inp.detach().cpu(),
                "targets": targets.detach().cpu(),
                "ref_lp_gpu": None,
                "ref_p_gpu": None,
                "ref_logits_cpu": logits.detach().cpu(),
            })
        del logits, logits_f

    mean_nll = nll_sum / max(tok_cnt, 1)
    ref_ppl = float(math.exp(min(mean_nll, 20.0)))
    return {
        "batches": batches,
        "cache_on_gpu": bool(cache_on_gpu),
        "n_chunks": len(chunks),
        "chunk_len": int(chunk_len_eff),
        "n_tokens": int(tok_cnt),
        "ref_ppl": ref_ppl,
        "cache_build_sec": round(time.time() - t0, 2),
    }


def release_fast_wt2_ref_cache(fast_ref_cache: dict[str, Any]) -> None:
    """Explicitly release any GPU-resident fast reference tensors after layer selection finishes."""
    for b in fast_ref_cache.get("batches", []):
        b["ref_lp_gpu"] = None
        b["ref_p_gpu"] = None
        b["ref_logits_cpu"] = None
    fast_ref_cache["batches"] = []
    _cleanup()


@torch.no_grad()
def fast_wt2_kld_score(
    model: nn.Module,
    fast_ref_cache: Mapping[str, Any],
    device: torch.device,
) -> dict[str, float]:
    """Compute exact mean `D_KL(P_ref || P_cand)` and WT2-PPL across the 4-chunk fast cache."""
    kl_sum = 0.0
    nll_sum = 0.0
    tok_cnt = 0

    for b in fast_ref_cache["batches"]:
        inp = b["input_ids"]
        targets = b["targets"]
        if inp.device != device:
            inp = inp.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

        cand_f = model(input_ids=inp, use_cache=False).logits[:, :-1, :].float()
        nll_sum += float(
            F.cross_entropy(cand_f.reshape(-1, cand_f.shape[-1]), targets.reshape(-1), reduction="sum").item()
        )
        tok_cnt += int(targets.numel())

        cand_lp = F.log_softmax(cand_f, dim=-1)
        if b["ref_lp_gpu"] is not None:
            ref_lp = b["ref_lp_gpu"]
            ref_p = b["ref_p_gpu"]
        else:
            ref_f = b["ref_logits_cpu"].to(device=device, dtype=torch.float32)
            ref_lp = F.log_softmax(ref_f, dim=-1)
            ref_p = ref_lp.exp()
            del ref_f

        if not torch.equal(cand_lp, ref_lp):
            kl_chunk = (ref_p * (ref_lp - cand_lp)).sum(dim=-1).clamp_min(0.0)
            kl_sum += float(kl_chunk.sum().item())

        del cand_f, cand_lp
        if b["ref_lp_gpu"] is None:
            del ref_lp, ref_p

    mean_kld = kl_sum / max(tok_cnt, 1)
    mean_nll = nll_sum / max(tok_cnt, 1)
    wt2_ppl = float(math.exp(min(mean_nll, 20.0)))
    return {
        "fast_wt2_kld": float(mean_kld),
        "fast_wt2_ppl": float(wt2_ppl),
        "n_tokens": int(tok_cnt),
    }


# ---------------------------------------------------------------------------
# Pass 0 (Full Leave-One-Layer-Out Anatomy Scan) + 6 Selection Methods
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_shortgpt_bi_scores(
    model: nn.Module,
    tokenizer: Any,
    texts: Sequence[str],
    device: torch.device,
) -> list[float]:
    """Compute exact ShortGPT Block Influence `BI[i] = 1 - mean cos(h_in, h_out)` for all layers `0..L-1`.

    Matches `compute_shortgpt_layer_order` in `exp19c_health_card_calibration.py` identically.
    """
    layers = _get_decoder_layers(model)
    n_L = len(layers)
    cos_sums = np.zeros(n_L, dtype=np.float64)
    counts = np.zeros(n_L, dtype=np.float64)
    handles = []

    def _make_hook(li: int):
        def _hook(_m: nn.Module, inp: tuple[Any, ...], out: Any) -> None:
            hin = inp[0].float().reshape(-1, inp[0].shape[-1])
            hout_t = out[0] if isinstance(out, tuple) else out
            hout = hout_t.float().reshape(-1, hout_t.shape[-1])
            c = F.cosine_similarity(hin, hout, dim=-1).mean().item()
            cos_sums[li] += c
            counts[li] += 1.0

        return _hook

    for li in range(n_L):
        handles.append(layers[li].register_forward_hook(_make_hook(li)))
    try:
        for txt in texts[:6]:
            ids = tokenizer.encode(txt, add_special_tokens=True)[:256]
            if len(ids) >= 8:
                model(input_ids=torch.tensor([ids], dtype=torch.long, device=device), use_cache=False)
    finally:
        for h in handles:
            h.remove()

    bi = 1.0 - (cos_sums / np.maximum(counts, 1.0))
    return [float(x) for x in bi.tolist()]


def _safe_spearman(x: Sequence[float], y: Sequence[float]) -> dict[str, float]:
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if len(xa) < 3 or float(np.std(xa)) <= 1e-12 or float(np.std(ya)) <= 1e-12:
        return {"rho": 0.0, "p_value": 1.0}
    rho, p = sp_stats.spearmanr(xa, ya)
    return {
        "rho": 0.0 if np.isnan(rho) else float(rho),
        "p_value": 1.0 if np.isnan(p) else float(p),
    }


def run_pass0_and_all_selections(
    model: nn.Module,
    tokenizer: Any,
    *,
    wt2_texts: Sequence[str],
    fast_ref_cache: Mapping[str, Any],
    prebuilt_mchi_inputs: Mapping[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    """Run Pass 0 (Full LOO Layer Anatomy Scan) and construct all 6 selection sequences of length `k_25`.

    All 6 methods operate on the exact same candidate pool `range(1, L-1)`.
    Step 1 of every greedy method reuses Pass 0 directly; repeated subset queries across
    methods hit an exact in-memory cache keyed by `frozenset(pruned_layers)`.
    """
    layers = _get_decoder_layers(model)
    n_L = len(layers)
    candidates = list(range(1, n_L - 1))
    k_15, k_25 = compute_prune_counts(n_L)

    # Intact reference scores for fast probes
    t0_pass0 = time.time()
    t0_bi = time.time()
    bi_all = compute_shortgpt_bi_scores(model, tokenizer, wt2_texts, device=device)
    bi_elapsed = round(time.time() - t0_bi, 2)
    base_kld_out = fast_wt2_kld_score(model, fast_ref_cache, device)
    base_mchi_out = fast_mchi_det_score(model, tokenizer, prebuilt_mchi_inputs, device)

    # Shared memoization caches keyed by frozenset(pruned_layers)
    kld_cache: dict[frozenset[int], dict[str, float]] = {frozenset(): dict(base_kld_out)}
    mchi_cache: dict[frozenset[int], dict[str, float]] = {frozenset(): dict(base_mchi_out)}

    def _eval_kld(layer_set: frozenset[int]) -> dict[str, float]:
        if layer_set not in kld_cache:
            with bypass_layers_ctx(model, sorted(layer_set)):
                kld_cache[layer_set] = fast_wt2_kld_score(model, fast_ref_cache, device)
        return kld_cache[layer_set]

    def _eval_mchi(layer_set: frozenset[int]) -> dict[str, float]:
        if layer_set not in mchi_cache:
            with bypass_layers_ctx(model, sorted(layer_set)):
                mchi_cache[layer_set] = fast_mchi_det_score(model, tokenizer, prebuilt_mchi_inputs, device)
        return mchi_cache[layer_set]

    # --- Pass 0: Full Leave-One-Layer-Out Anatomy Scan over 1..L-2 ---
    layer_anatomy: list[dict[str, Any]] = []
    loo_by_layer: dict[int, dict[str, Any]] = {}
    pass0_kld_sec = 0.0
    pass0_mchi_sec = 0.0
    for li in candidates:
        s_one = frozenset((li,))
        with bypass_layers_ctx(model, (li,)):
            t_k = time.time()
            ko = fast_wt2_kld_score(model, fast_ref_cache, device)
            pass0_kld_sec += time.time() - t_k
            t_m = time.time()
            mo = fast_mchi_det_score(model, tokenizer, prebuilt_mchi_inputs, device)
            pass0_mchi_sec += time.time() - t_m
        kld_cache[s_one] = ko
        mchi_cache[s_one] = mo

        d_mchi = float(base_mchi_out["mchi_det"] - mo["mchi_det"])
        d_c1 = float(100.0 * (base_mchi_out["c1_sym"] - mo["c1_sym"]))
        d_c2 = float(100.0 * (base_mchi_out["c2_sym"] - mo["c2_sym"]))
        d_c4 = float(100.0 * (base_mchi_out["c4_det"] - mo["c4_det"]))
        row = {
            "layer": int(li),
            "shortgpt_bi": float(bi_all[li]),
            "loo_wt2_kld": float(ko["fast_wt2_kld"]),
            "loo_wt2_ppl": float(ko["fast_wt2_ppl"]),
            "loo_delta_mchi_det": d_mchi,
            "loo_delta_c1": d_c1,
            "loo_delta_c2": d_c2,
            "loo_delta_c4": d_c4,
            "loo_mchi_det": float(mo["mchi_det"]),
            "loo_c1_sym": float(mo["c1_sym"]),
            "loo_c2_sym": float(mo["c2_sym"]),
            "loo_c4_det": float(mo["c4_det"]),
        }
        layer_anatomy.append(row)
        loo_by_layer[li] = row
    pass0_elapsed = round(time.time() - t0_pass0, 2)
    pass0_kld_sec = round(pass0_kld_sec, 2)
    pass0_mchi_sec = round(pass0_mchi_sec, 2)

    anatomy_correlations = {
        "shortgpt_bi_vs_loo_wt2_kld": _safe_spearman(
            [r["shortgpt_bi"] for r in layer_anatomy],
            [r["loo_wt2_kld"] for r in layer_anatomy],
        ),
        "shortgpt_bi_vs_loo_delta_mchi_det": _safe_spearman(
            [r["shortgpt_bi"] for r in layer_anatomy],
            [r["loo_delta_mchi_det"] for r in layer_anatomy],
        ),
        "loo_wt2_kld_vs_loo_delta_mchi_det": _safe_spearman(
            [r["loo_wt2_kld"] for r in layer_anatomy],
            [r["loo_delta_mchi_det"] for r in layer_anatomy],
        ),
    }

    # --- Methods 1..3: Single-Pass Ranking (from Pass 0) ---
    order_shortgpt = sorted(candidates, key=lambda i: (loo_by_layer[i]["shortgpt_bi"], i))[:k_25]
    order_wt2_loo = sorted(candidates, key=lambda i: (loo_by_layer[i]["loo_wt2_kld"], i))[:k_25]
    order_mchi_loo = sorted(candidates, key=lambda i: (loo_by_layer[i]["loo_delta_mchi_det"], i))[:k_25]

    selections: dict[str, dict[str, Any]] = {
        "shortgpt_bi": {
            "order_k25": [int(i) for i in order_shortgpt],
            "layers_15": [int(i) for i in order_shortgpt[:k_15]],
            "layers_25": [int(i) for i in order_shortgpt[:k_25]],
            "selection_elapsed_sec": bi_elapsed,
            "greedy_trace": None,
        },
        "wt2_kld_loo": {
            "order_k25": [int(i) for i in order_wt2_loo],
            "layers_15": [int(i) for i in order_wt2_loo[:k_15]],
            "layers_25": [int(i) for i in order_wt2_loo[:k_25]],
            "selection_elapsed_sec": pass0_kld_sec,
            "greedy_trace": None,
        },
        "mchi_det_loo": {
            "order_k25": [int(i) for i in order_mchi_loo],
            "layers_15": [int(i) for i in order_mchi_loo[:k_15]],
            "layers_25": [int(i) for i in order_mchi_loo[:k_25]],
            "selection_elapsed_sec": pass0_mchi_sec,
            "greedy_trace": None,
        },
    }

    # --- Method 4: `wt2_kld_greedy` ---
    t0_wk = time.time()
    chosen_wk: list[int] = []
    trace_wk: list[dict[str, Any]] = []
    for step in range(1, k_25 + 1):
        t_st = time.time()
        rem = [i for i in candidates if i not in chosen_wk]
        best_i: int | None = None
        best_val = float("inf")
        for i in rem:
            cand_set = frozenset(chosen_wk + [i])
            k_val = float(_eval_kld(cand_set)["fast_wt2_kld"])
            if k_val < best_val:
                best_val = k_val
                best_i = i
        assert best_i is not None
        chosen_wk.append(best_i)
        cur_set = frozenset(chosen_wk)
        cur_kld = _eval_kld(cur_set)
        cur_mchi = _eval_mchi(cur_set)
        trace_wk.append({
            "step": int(step),
            "chosen_layer": int(best_i),
            "pruned_set": list(chosen_wk),
            "cum_fast_wt2_kld": float(cur_kld["fast_wt2_kld"]),
            "cum_fast_wt2_ppl": float(cur_kld["fast_wt2_ppl"]),
            "cum_fast_mchi_det": float(cur_mchi["mchi_det"]),
            "cum_mchi_det_drop": float(base_mchi_out["mchi_det"] - cur_mchi["mchi_det"]),
            "step_elapsed_sec": round(time.time() - t_st, 2),
        })
    selections["wt2_kld_greedy"] = {
        "order_k25": list(chosen_wk),
        "layers_15": list(chosen_wk[:k_15]),
        "layers_25": list(chosen_wk[:k_25]),
        "selection_elapsed_sec": round(pass0_kld_sec + (time.time() - t0_wk), 2),
        "greedy_trace": trace_wk,
    }

    # --- Method 5: `mchi_det_greedy` (ZERO DATA!) ---
    t0_mg = time.time()
    chosen_mg: list[int] = []
    trace_mg: list[dict[str, Any]] = []
    for step in range(1, k_25 + 1):
        t_st = time.time()
        rem = [i for i in candidates if i not in chosen_mg]
        best_i = None
        best_drop = float("inf")
        for i in rem:
            cand_set = frozenset(chosen_mg + [i])
            m_val = float(_eval_mchi(cand_set)["mchi_det"])
            drop_val = float(base_mchi_out["mchi_det"] - m_val)
            if drop_val < best_drop:
                best_drop = drop_val
                best_i = i
        assert best_i is not None
        chosen_mg.append(best_i)
        cur_set = frozenset(chosen_mg)
        cur_kld = _eval_kld(cur_set)
        cur_mchi = _eval_mchi(cur_set)
        trace_mg.append({
            "step": int(step),
            "chosen_layer": int(best_i),
            "pruned_set": list(chosen_mg),
            "cum_fast_wt2_kld": float(cur_kld["fast_wt2_kld"]),
            "cum_fast_wt2_ppl": float(cur_kld["fast_wt2_ppl"]),
            "cum_fast_mchi_det": float(cur_mchi["mchi_det"]),
            "cum_mchi_det_drop": float(base_mchi_out["mchi_det"] - cur_mchi["mchi_det"]),
            "step_elapsed_sec": round(time.time() - t_st, 2),
        })
    selections["mchi_det_greedy"] = {
        "order_k25": list(chosen_mg),
        "layers_15": list(chosen_mg[:k_15]),
        "layers_25": list(chosen_mg[:k_25]),
        "selection_elapsed_sec": round(pass0_mchi_sec + (time.time() - t0_mg), 2),
        "greedy_trace": trace_mg,
    }

    # --- Method 6: `two_axis_greedy` (Min-Sum-Rank, ZERO Scale Hyperparameters!) ---
    t0_ta = time.time()
    chosen_ta: list[int] = []
    trace_ta: list[dict[str, Any]] = []
    for step in range(1, k_25 + 1):
        t_st = time.time()
        rem = [i for i in candidates if i not in chosen_ta]
        kld_vals = np.empty(len(rem), dtype=np.float64)
        drop_vals = np.empty(len(rem), dtype=np.float64)
        for idx_r, i in enumerate(rem):
            cand_set = frozenset(chosen_ta + [i])
            if cand_set not in kld_cache or cand_set not in mchi_cache:
                with bypass_layers_ctx(model, sorted(cand_set)):
                    if cand_set not in kld_cache:
                        kld_cache[cand_set] = fast_wt2_kld_score(model, fast_ref_cache, device)
                    if cand_set not in mchi_cache:
                        mchi_cache[cand_set] = fast_mchi_det_score(
                            model, tokenizer, prebuilt_mchi_inputs, device
                        )
            kld_vals[idx_r] = float(kld_cache[cand_set]["fast_wt2_kld"])
            drop_vals[idx_r] = float(base_mchi_out["mchi_det"] - mchi_cache[cand_set]["mchi_det"])

        # 1..m ascending ranks (smaller KLD = safer; smaller M-CHI-det drop = safer)
        ranks_kld = sp_stats.rankdata(kld_vals, method="average")
        ranks_mchi = sp_stats.rankdata(drop_vals, method="average")
        sum_ranks = ranks_kld + ranks_mchi

        # Minimize rank_kld + rank_mchi; tie-break by rank_mchi, then layer index
        best_pos = min(
            range(len(rem)),
            key=lambda p: (float(sum_ranks[p]), float(ranks_mchi[p]), int(rem[p])),
        )
        best_i = int(rem[best_pos])
        chosen_ta.append(best_i)
        cur_set = frozenset(chosen_ta)
        cur_kld = _eval_kld(cur_set)
        cur_mchi = _eval_mchi(cur_set)
        trace_ta.append({
            "step": int(step),
            "chosen_layer": int(best_i),
            "pruned_set": list(chosen_ta),
            "chosen_rank_kld": float(ranks_kld[best_pos]),
            "chosen_rank_mchi": float(ranks_mchi[best_pos]),
            "chosen_rank_sum": float(sum_ranks[best_pos]),
            "cum_fast_wt2_kld": float(cur_kld["fast_wt2_kld"]),
            "cum_fast_wt2_ppl": float(cur_kld["fast_wt2_ppl"]),
            "cum_fast_mchi_det": float(cur_mchi["mchi_det"]),
            "cum_mchi_det_drop": float(base_mchi_out["mchi_det"] - cur_mchi["mchi_det"]),
            "step_elapsed_sec": round(time.time() - t_st, 2),
        })
    selections["two_axis_greedy"] = {
        "order_k25": list(chosen_ta),
        "layers_15": list(chosen_ta[:k_15]),
        "layers_25": list(chosen_ta[:k_25]),
        "selection_elapsed_sec": round(pass0_kld_sec + pass0_mchi_sec + (time.time() - t0_ta), 2),
        "greedy_trace": trace_ta,
    }

    return {
        "n_layers": int(n_L),
        "candidate_layers": candidates,
        "k_15": int(k_15),
        "k_25": int(k_25),
        "intact_fast_wt2": dict(base_kld_out),
        "intact_fast_mchi_det": dict(base_mchi_out),
        "shortgpt_bi_all_layers": bi_all,
        "pass0_elapsed_sec": pass0_elapsed,
        "layer_anatomy": layer_anatomy,
        "anatomy_correlations": anatomy_correlations,
        "selections": selections,
        "unique_kld_evals": len(kld_cache),
        "unique_mchi_evals": len(mchi_cache),
    }


# ---------------------------------------------------------------------------
# Held-Out MultiKey-Passkey-3K Stress Probe (Safe for OLMo-2 max_pos=4096!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_heldout_multikey_passkey_3k(
    model: nn.Module,
    tokenizer: Any,
    haystack_text: str,
    *,
    device: torch.device,
    n_items: int = 32,
    target_tokens: int = 3000,
    n_keys: int = 4,
    seed: int = 20263030,
    dry: bool = False,
) -> dict[str, Any]:
    """Held-out MultiKey-Passkey-3K retrieval embedded in real WikiText-2 prose.

    Embeds `n_keys=4` distinct `(codename, 5-digit passkey)` needles across ~3,000 tokens of
    real WikiText-2 prose (token-bounded to stay safely below OLMo-2's 4096 context window)
    and queries one needle uniformly across all 4 depth slots.
    """
    t0 = time.time()
    rng = random.Random(int(seed))
    eff_target_toks = 80 if dry else int(target_tokens)
    eff_n_items = min(2, int(n_items)) if dry else int(n_items)

    # Tokenize haystack prose once and slice cleanly by token count so every architecture gets ~3K tokens
    hay_ids = tokenizer.encode(haystack_text, add_special_tokens=False)
    if len(hay_ids) < eff_target_toks + 32:
        reps = max(2, (eff_target_toks + 64) // max(1, len(hay_ids)) + 1)
        hay_ids = (hay_ids * reps)[: eff_target_toks + 128]

    seg_toks = max(12, (eff_target_toks - 180) // (int(n_keys) + 1))
    max_off = max(0, len(hay_ids) - seg_toks * (int(n_keys) + 1) - 1)

    prompts: list[str] = []
    targets: list[str] = []
    slots: list[int] = []

    for item_i in range(eff_n_items):
        codenames = rng.sample(list(_MULTIKEY_CODENAMES), int(n_keys))
        keys = [f"{rng.randint(10000, 99999)}" for _ in range(int(n_keys))]
        q_slot = item_i % int(n_keys)
        q_code, q_key = codenames[q_slot], keys[q_slot]

        off = rng.randint(0, max_off) if max_off > 0 else 0
        parts: list[str] = []
        for s_idx in range(int(n_keys) + 1):
            st = off + s_idx * seg_toks
            seg_str = tokenizer.decode(hay_ids[st : st + seg_toks], skip_special_tokens=True)
            parts.append(seg_str)
            if s_idx < int(n_keys):
                parts.append(
                    f"\nIMPORTANT RECORD: The secret passkey for vault {codenames[s_idx]} is {keys[s_idx]}.\n"
                )
        doc = "".join(parts)
        prompt = (
            "Read the document carefully and memorize every vault passkey.\n\n"
            + doc
            + f"\n\nQuestion: What is the secret passkey for vault {q_code} mentioned in the document?\n"
            + f"Answer: The secret passkey for vault {q_code} is "
        )
        prompts.append(prompt)
        targets.append(q_key)
        slots.append(q_slot)

    gens = _batched_greedy_generate(
        model, tokenizer, prompts, device=device, max_new_tokens=10, batch_size=2 if dry else 4
    )
    hits_by_slot: dict[int, list[float]] = {s: [] for s in range(int(n_keys))}
    for g, k, sl in zip(gens, targets, slots):
        hits_by_slot[sl].append(1.0 if k in g else 0.0)

    all_hits = [h for vs in hits_by_slot.values() for h in vs]
    return {
        "n_items": len(prompts),
        "n_keys": int(n_keys),
        "target_tokens": int(eff_target_toks),
        "heldout_multikey_3k_acc": float(np.mean(all_hits)) if all_hits else 0.0,
        "by_slot": {f"slot_{s}": float(np.mean(vs)) if vs else 0.0 for s, vs in hits_by_slot.items()},
        "elapsed_sec": round(time.time() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Full Final Checkpoint Evaluation (Intact + 6 Methods x {15%, 25%})
# ---------------------------------------------------------------------------

def _evaluate_pruned_checkpoint(
    model: nn.Module,
    tokenizer: Any,
    *,
    model_key: str,
    repo_id: str,
    arch_family: str,
    n_layers: int,
    method: str,
    prune_pct: int,
    pruned_layers_ordered: Sequence[int],
    ref_cache: Mapping[str, Any],
    corpora: Mapping[str, Any],
    intact_rec: Mapping[str, Any] | None,
    selection_elapsed_sec: float,
    device: torch.device,
    n_pk: int,
    n_mk_pk: int,
    dry: bool,
) -> dict[str, Any]:
    """Run complete held-out ground truth + 16-chunk WT2 suite + full M-CHI-v2/sym/det under bypass."""
    t0 = time.time()
    pruned_sorted = sorted(set(int(i) for i in pruned_layers_ordered))
    with bypass_layers_ctx(model, pruned_sorted):
        mchi_out = run_mchi_v2_battery(
            model, tokenizer, device=device, audit_seed=FINAL_MCHI_EVAL_SEED,
            lags=(8, 16) if dry else (16, 64, 256, 512, 2048),
            n_seqs_per_lag=2 if dry else 8,
            n_items_per_probe=4 if dry else 64,
            n_rollouts_p4=4 if dry else 32,
            batch_size=2 if dry else 16,
        )
        wt2_out = eval_wt2_diagnostic_suite(model, ref_cache, device=device)
        gt_out = eval_heldout_ground_truth(model, tokenizer, corpora, device=device, n_pk=n_pk, dry=dry)
        mk_out = eval_heldout_multikey_passkey_3k(
            model, tokenizer, corpora["haystack"], device=device, n_items=n_mk_pk, dry=dry
        )

    mchi_scores = compute_mchi_suite_from_v2_output(mchi_out)
    gsm_acc = float(gt_out["heldout_gsm8k_acc"])
    arc_acc = float(gt_out["heldout_arc_acc"])
    pk2k_acc = float(gt_out["heldout_passkey_2k_acc"])
    mk3k_acc = float(mk_out["heldout_multikey_3k_acc"])
    down_4 = float((gsm_acc + arc_acc + pk2k_acc + mk3k_acc) / 4.0)
    down_3 = float(gt_out["heldout_downstream_mean"])

    rec: dict[str, Any] = {
        "model_key": model_key,
        "repo_id": repo_id,
        "arch_family": arch_family,
        "n_layers": int(n_layers),
        "method": method,
        "prune_pct": int(prune_pct),
        "n_pruned_layers": len(pruned_sorted),
        "pruned_layers_ordered": [int(i) for i in pruned_layers_ordered],
        "pruned_layers_sorted": pruned_sorted,
        "deduplicated_from": None,
        "selection_elapsed_sec": float(selection_elapsed_sec),
        # Held-out benchmarks
        "n_gsm8k": int(gt_out["n_gsm8k"]),
        "n_arc": int(gt_out["n_arc"]),
        "n_passkey_2k": int(gt_out["n_passkey"]),
        "n_multikey_3k": int(mk_out["n_items"]),
        "heldout_gsm8k_acc": gsm_acc,
        "heldout_arc_acc": arc_acc,
        "heldout_passkey_2k_acc": pk2k_acc,
        "heldout_multikey_3k_acc": mk3k_acc,
        "heldout_multikey_3k_by_slot": mk_out["by_slot"],
        "heldout_downstream_mean": down_4,
        "heldout_downstream_mean_3task": down_3,
        "heldout_elapsed_sec": round(float(gt_out["elapsed_sec"]) + float(mk_out["elapsed_sec"]), 2),
        # Full 16-chunk WT2 diagnostics
        "wt2_ppl": float(wt2_out["wt2_ppl"]),
        "log_wt2_ppl": float(wt2_out["log_wt2_ppl"]),
        "ppl_ratio": float(wt2_out["ppl_ratio"]),
        "delta_log_wt2_ppl": float(wt2_out["delta_log_wt2_ppl"]),
        "token_kld": float(wt2_out["token_kld"]),
        "top1_flip_rate": float(wt2_out["top1_flip_rate"]),
        "margin_slope_c": float(wt2_out["margin_slope_c"]),
        "margin_shrinkage_1_minus_c": float(wt2_out["margin_shrinkage_1_minus_c"]),
        "margin_intercept_b": float(wt2_out["margin_intercept_b"]),
        "margin_r2": float(wt2_out["margin_r2"]),
        "pairwise_top2_flip_rate": float(wt2_out["pairwise_top2_flip_rate"]),
        "wt2_suite_elapsed_sec": float(wt2_out["elapsed_sec"]),
        # Full M-CHI-v2 / M-CHI-sym / M-CHI-det
        "mchi_v2": float(mchi_scores["mchi_v2"]),
        "mchi_sym": float(mchi_scores["mchi_sym"]),
        "mchi_det": float(mchi_scores["mchi_det"]),
        "c1_sym": float(mchi_scores["c1_sym"]),
        "c2_sym": float(mchi_scores["c2_sym"]),
        "c4_det": float(mchi_scores["c4_det"]),
        "c4_sym": float(mchi_scores["c4_sym"]),
        "mchi_v2_elapsed_sec": float(mchi_out["elapsed_sec"]),
        "mchi_v2_detail": mchi_out,
        "total_eval_elapsed_sec": round(time.time() - t0, 2),
    }

    _attach_deltas_vs_intact(rec, intact_rec if intact_rec is not None else rec)
    return rec


def _attach_deltas_vs_intact(rec: dict[str, Any], intact_rec: Mapping[str, Any]) -> None:
    rec["delta_gsm8k_pp"] = round(100.0 * (rec["heldout_gsm8k_acc"] - float(intact_rec["heldout_gsm8k_acc"])), 2)
    rec["delta_arc_pp"] = round(100.0 * (rec["heldout_arc_acc"] - float(intact_rec["heldout_arc_acc"])), 2)
    rec["delta_passkey_2k_pp"] = round(
        100.0 * (rec["heldout_passkey_2k_acc"] - float(intact_rec["heldout_passkey_2k_acc"])), 2
    )
    rec["delta_multikey_3k_pp"] = round(
        100.0 * (rec["heldout_multikey_3k_acc"] - float(intact_rec["heldout_multikey_3k_acc"])), 2
    )
    rec["delta_downstream_pp"] = round(
        100.0 * (rec["heldout_downstream_mean"] - float(intact_rec["heldout_downstream_mean"])), 2
    )
    rec["delta_downstream_3task_pp"] = round(
        100.0 * (rec["heldout_downstream_mean_3task"] - float(intact_rec["heldout_downstream_mean_3task"])), 2
    )
    rec["delta_mchi_v2"] = round(float(rec["mchi_v2"]) - float(intact_rec["mchi_v2"]), 2)
    rec["delta_mchi_sym"] = round(float(rec["mchi_sym"]) - float(intact_rec["mchi_sym"]), 2)
    rec["delta_mchi_det"] = round(float(rec["mchi_det"]) - float(intact_rec["mchi_det"]), 2)


# ---------------------------------------------------------------------------
# Cross-Model Aggregation & Markdown Summary Renderer
# ---------------------------------------------------------------------------

def build_method_comparison(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate mean GSM8K, ARC, Passkey-2K, MultiKey-3K, Downstream Mean, WT2-PPL, and gains."""
    def _agg_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        if not rows:
            return {"n_models": 0}
        keys = (
            "heldout_gsm8k_acc",
            "heldout_arc_acc",
            "heldout_passkey_2k_acc",
            "heldout_multikey_3k_acc",
            "heldout_downstream_mean",
            "heldout_downstream_mean_3task",
            "delta_gsm8k_pp",
            "delta_arc_pp",
            "delta_passkey_2k_pp",
            "delta_multikey_3k_pp",
            "delta_downstream_pp",
            "delta_downstream_3task_pp",
            "wt2_ppl",
            "ppl_ratio",
            "token_kld",
            "mchi_v2",
            "mchi_sym",
            "mchi_det",
            "selection_elapsed_sec",
        )
        out: dict[str, Any] = {
            "n_models": len(rows),
            "models": [str(r["model_key"]) for r in rows],
        }
        for k in keys:
            vals = [float(r[k]) for r in rows if k in r and r[k] is not None]
            out[k] = float(np.mean(vals)) if vals else 0.0
        return out

    intact_rows = [r for r in records if r.get("method") == "intact" and int(r.get("prune_pct", 0)) == 0]
    comparison: dict[str, Any] = {"intact": _agg_rows(intact_rows), "by_prune_pct": {}}

    for pct in PRUNE_PCTS:
        pct_tbl: dict[str, Any] = {}
        for m in SELECTION_METHODS:
            m_rows = [r for r in records if r.get("method") == m and int(r.get("prune_pct", -1)) == pct]
            pct_tbl[m] = _agg_rows(m_rows)
        # Direct head-to-head gains vs ShortGPT baseline & WT2-KLD-Greedy
        sg = pct_tbl.get("shortgpt_bi", {})
        wg = pct_tbl.get("wt2_kld_greedy", {})
        for m in SELECTION_METHODS:
            cur = pct_tbl[m]
            if cur.get("n_models", 0) > 0 and sg.get("n_models", 0) > 0:
                cur["gain_vs_shortgpt_gsm8k_pp"] = round(
                    100.0 * (cur["heldout_gsm8k_acc"] - sg["heldout_gsm8k_acc"]), 2
                )
                cur["gain_vs_shortgpt_downstream_pp"] = round(
                    100.0 * (cur["heldout_downstream_mean"] - sg["heldout_downstream_mean"]), 2
                )
            if cur.get("n_models", 0) > 0 and wg.get("n_models", 0) > 0:
                cur["gain_vs_wt2_greedy_gsm8k_pp"] = round(
                    100.0 * (cur["heldout_gsm8k_acc"] - wg["heldout_gsm8k_acc"]), 2
                )
                cur["gain_vs_wt2_greedy_downstream_pp"] = round(
                    100.0 * (cur["heldout_downstream_mean"] - wg["heldout_downstream_mean"]), 2
                )
        comparison["by_prune_pct"][f"{pct}pct"] = pct_tbl

    return comparison


def render_pruning_summary_markdown(summary: Mapping[str, Any]) -> str:
    comp = summary["method_comparison"]
    intact = comp["intact"]
    lines = [
        "# Exp 20C-2 — Zero-Data Circuit-Preserving Layer Pruning",
        f"- Models: `{summary['models']}` | Dry: `{summary['dry']}`",
        f"- Eval counts: `GSM8K={summary['eval_counts']['n_gsm']}`, `ARC={summary['eval_counts']['n_arc']}`, "
        f"`Passkey-2K={summary['eval_counts']['n_pk']}`, `MultiKey-3K={summary['eval_counts']['n_mk_pk']}`",
        "",
    ]

    for pct in PRUNE_PCTS:
        tbl = comp["by_prune_pct"][f"{pct}pct"]
        lines += [
            f"## {pct}% Layer Pruning Head-to-Head (Mean Across Models)",
            "| Method | GSM8K | ARC | Passkey-2K | MultiKey-3K | Down Mean | Δ vs ShortGPT | WT2-PPL | Token-KLD | M-CHI-v2 | M-CHI-det | Sel (s) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        if intact.get("n_models", 0) > 0:
            lines.append(
                f"| `intact (0%)` | `{100*intact['heldout_gsm8k_acc']:5.1f}%` | `{100*intact['heldout_arc_acc']:5.1f}%` | "
                f"`{100*intact['heldout_passkey_2k_acc']:5.1f}%` | `{100*intact['heldout_multikey_3k_acc']:5.1f}%` | "
                f"`{100*intact['heldout_downstream_mean']:5.1f}%` | `—` | `{intact['wt2_ppl']:6.2f}` | "
                f"`{intact['token_kld']:.4f}` | `{intact['mchi_v2']:5.1f}` | `{intact['mchi_det']:5.1f}` | `0.0` |"
            )
        for m in SELECTION_METHODS:
            r = tbl[m]
            if r.get("n_models", 0) == 0:
                continue
            g_sg = r.get("gain_vs_shortgpt_downstream_pp", 0.0)
            lines.append(
                f"| `{m}` | `{100*r['heldout_gsm8k_acc']:5.1f}%` | `{100*r['heldout_arc_acc']:5.1f}%` | "
                f"`{100*r['heldout_passkey_2k_acc']:5.1f}%` | `{100*r['heldout_multikey_3k_acc']:5.1f}%` | "
                f"`{100*r['heldout_downstream_mean']:5.1f}%` | `{g_sg:+5.1f}pp` | `{r['wt2_ppl']:6.2f}` | "
                f"`{r['token_kld']:.4f}` | `{r['mchi_v2']:5.1f}` | `{r['mchi_det']:5.1f}` | `{r['selection_elapsed_sec']:.1f}` |"
            )
        lines.append("")

    # Layer-wise anatomy dissociation table
    lines += [
        "## Pass 0 Layer-Wise Anatomy Dissociation (Layers 1..L-2)",
        "| Model | L | k_15 / k_25 | ρ(BI, KLD) | ρ(BI, ΔM-CHI-det) | ρ(KLD, ΔM-CHI-det) | Top-3 Circuit-Critical Layers |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for mk, mdata in summary["per_model"].items():
        ac = mdata["anatomy_correlations"]
        top3 = sorted(mdata["layer_anatomy"], key=lambda r: float(r["loo_delta_mchi_det"]), reverse=True)[:3]
        top3_s = ", ".join(f"L{r['layer']}({r['loo_delta_mchi_det']:+.1f})" for r in top3)
        lines.append(
            f"| `{mk}` | `{mdata['n_layers']}` | `{mdata['k_15']} / {mdata['k_25']}` | "
            f"`{ac['shortgpt_bi_vs_loo_wt2_kld']['rho']:+.3f}` | "
            f"`{ac['shortgpt_bi_vs_loo_delta_mchi_det']['rho']:+.3f}` | "
            f"`{ac['loo_wt2_kld_vs_loo_delta_mchi_det']['rho']:+.3f}` | `{top3_s}` |"
        )
    lines.append("")

    # Per-model detail summary
    lines += [
        "## Per-Model Held-Out Downstream Breakdown",
        "| Model | Prune | Method | Layers | GSM8K | ARC | PK-2K | MK-3K | Down Mean | WT2-PPL | Dedup |",
        "|---|---:|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in summary["records"]:
        layers_s = ",".join(str(i) for i in r["pruned_layers_sorted"]) or "none"
        dedup_s = str(r.get("deduplicated_from") or "—")
        lines.append(
            f"| `{r['model_key']}` | `{r['prune_pct']}%` | `{r['method']}` | `{layers_s}` | "
            f"`{100*r['heldout_gsm8k_acc']:5.1f}%` | `{100*r['heldout_arc_acc']:5.1f}%` | "
            f"`{100*r['heldout_passkey_2k_acc']:5.1f}%` | `{100*r['heldout_multikey_3k_acc']:5.1f}%` | "
            f"`{100*r['heldout_downstream_mean']:5.1f}%` | `{r['wt2_ppl']:6.2f}` | `{dedup_s}` |"
        )
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------

def run_exp20c_circuit_pruning(
    out_dir: Path,
    *,
    models: Sequence[str],
    n_gsm: int,
    n_arc: int,
    n_pk: int,
    n_mk_pk: int,
    device: torch.device,
    compute_dtype: torch.dtype,
    s3_sync_prefix: str | None,
    resume: bool,
    dry: bool,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    models_to_run = ["dry_pruning_8l"] if dry else list(models)
    n_gsm_eff = min(4, int(n_gsm)) if dry else int(n_gsm)
    n_arc_eff = min(4, int(n_arc)) if dry else int(n_arc)
    n_pk_eff = min(2, int(n_pk)) if dry else int(n_pk)
    n_mk_pk_eff = min(2, int(n_mk_pk)) if dry else int(n_mk_pk)

    per_model_results: dict[str, Any] = {}
    all_records: list[dict[str, Any]] = []

    for m_idx, mkey in enumerate(models_to_run):
        model_json_path = out_dir / f"model_{mkey}.json"
        if resume and model_json_path.exists():
            mdata = json.loads(model_json_path.read_text())
            per_model_results[mkey] = mdata
            all_records.extend(mdata["checkpoints"])
            print(f"\n[RESUME] Loaded completed model artifact {model_json_path.name}", flush=True)
            continue

        t0_model = time.time()
        if dry:
            model, tok = make_dry_pruning_model(device, num_layers=8, seed=20301 + m_idx * 17)
            repo_id = f"dry://{mkey}"
            arch_family = "dry_llama_8l"
        else:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            if mkey not in HELDOUT_MODELS:
                raise KeyError(f"Unknown model key '{mkey}'. Available: {sorted(HELDOUT_MODELS)}")
            mspec = HELDOUT_MODELS[mkey]
            repo_id = str(mspec["repo_id"])
            arch_family = str(mspec["arch_family"])
            tok = AutoTokenizer.from_pretrained(repo_id)
            model = AutoModelForCausalLM.from_pretrained(
                repo_id,
                dtype=compute_dtype,
                low_cpu_mem_usage=True,
                device_map={"": device},
            ).eval()

        n_L = len(_get_decoder_layers(model))
        k_15, k_25 = compute_prune_counts(n_L)
        print(
            f"\n================ [Exp 20C-2] Model: {mkey} ({repo_id}) | L={n_L} -> k_15={k_15}, k_25={k_25} ================",
            flush=True,
        )

        # 1. Load corpora & build full 16-chunk reference cache + fast 4-chunk selection cache + fast M-CHI-det inputs
        corpora = _load_exp20b_corpora(tok, n_gsm=n_gsm_eff, n_arc=n_arc_eff, dry=dry)
        ref_cache = build_wt2_reference_cache(
            model,
            corpora["wt2_ids"],
            device=device,
            chunk_len=32 if dry else 512,
            n_chunks=2 if dry else 16,
        )
        fast_ref_cache = build_fast_wt2_ref_cache(
            model,
            corpora["wt2_ids"],
            device=device,
            chunk_len=32 if dry else 512,
            n_chunks=2 if dry else 4,
            batch_size=2,
        )
        prebuilt_mchi = build_fast_mchi_det_inputs(tok, seed=SELECTION_PROBE_SEED, dry=dry)
        print(
            f"  [Caches] Full WT2 ref_ppl={ref_cache['ref_ppl']:.3f} ({ref_cache['n_tokens']} toks, {ref_cache['cache_build_sec']}s) | "
            f"Fast WT2 ({fast_ref_cache['n_tokens']} toks, gpu={fast_ref_cache['cache_on_gpu']}, {fast_ref_cache['cache_build_sec']}s)",
            flush=True,
        )

        # 2. Pass 0 LOO Anatomy Scan + All 6 Selection Methods
        sel_out = run_pass0_and_all_selections(
            model,
            tok,
            wt2_texts=corpora["wt2_texts"],
            fast_ref_cache=fast_ref_cache,
            prebuilt_mchi_inputs=prebuilt_mchi,
            device=device,
        )
        # Release GPU fast-selection cache immediately before final eval
        release_fast_wt2_ref_cache(fast_ref_cache)

        ac = sel_out["anatomy_correlations"]
        print(
            f"  [Pass 0 Anatomy ({sel_out['pass0_elapsed_sec']}s)] "
            f"rho(BI,KLD)={ac['shortgpt_bi_vs_loo_wt2_kld']['rho']:+.3f} | "
            f"rho(BI,dMCHI)={ac['shortgpt_bi_vs_loo_delta_mchi_det']['rho']:+.3f} | "
            f"rho(KLD,dMCHI)={ac['loo_wt2_kld_vs_loo_delta_mchi_det']['rho']:+.3f} | "
            f"unique_evals(kld={sel_out['unique_kld_evals']}, mchi={sel_out['unique_mchi_evals']})",
            flush=True,
        )
        for m in SELECTION_METHODS:
            s_m = sel_out["selections"][m]
            print(
                f"    [Select | {m:16s}] 15%={s_m['layers_15']} | 25%={s_m['layers_25']} ({s_m['selection_elapsed_sec']}s)",
                flush=True,
            )

        # Save anatomy + selections right away for crash safety before held-out eval starts
        atomic_write_json(out_dir / f"anatomy_{mkey}.json", strip_non_json(sel_out))
        sync_dir_to_s3(out_dir, s3_sync_prefix)

        # 3. Held-Out Final Evaluation (Intact + 6 methods x {15%, 25%}, with exact set deduplication!)
        eval_schedule: list[tuple[str, int, list[int], float]] = [("intact", 0, [], 0.0)]
        for pct in PRUNE_PCTS:
            key_l = f"layers_{pct}"
            for m in SELECTION_METHODS:
                s_m = sel_out["selections"][m]
                eval_schedule.append((m, pct, list(s_m[key_l]), float(s_m["selection_elapsed_sec"])))

        evaluated_by_set: dict[frozenset[int], tuple[str, dict[str, Any]]] = {}
        model_checkpoints: list[dict[str, Any]] = []
        intact_rec: dict[str, Any] | None = None
        n_unique_eval = 0
        n_dedup_reused = 0

        for method, pct, ordered_layers, sel_sec in eval_schedule:
            ckpt_path = out_dir / f"ckpt_{mkey}__{method}_{pct}pct.json"
            layer_fset = frozenset(int(i) for i in ordered_layers)

            if resume and ckpt_path.exists():
                rec = json.loads(ckpt_path.read_text())
                if method == "intact":
                    intact_rec = rec
                if layer_fset not in evaluated_by_set:
                    evaluated_by_set[layer_fset] = (f"{method}@{pct}%", rec)
                model_checkpoints.append(rec)
                print(f"  [RESUME] Loaded {ckpt_path.name}", flush=True)
                continue

            if layer_fset in evaluated_by_set:
                src_label, src_rec = evaluated_by_set[layer_fset]
                rec = copy.deepcopy(src_rec)
                rec["method"] = method
                rec["prune_pct"] = int(pct)
                rec["pruned_layers_ordered"] = [int(i) for i in ordered_layers]
                rec["pruned_layers_sorted"] = sorted(layer_fset)
                rec["deduplicated_from"] = src_label
                rec["selection_elapsed_sec"] = float(sel_sec)
                rec["total_eval_elapsed_sec"] = 0.0
                if intact_rec is not None:
                    _attach_deltas_vs_intact(rec, intact_rec)
                n_dedup_reused += 1
                print(
                    f"  [{mkey:15s} | {pct:2d}% | {method:16s}] DEDUP<-{src_label} | "
                    f"GSM={100*rec['heldout_gsm8k_acc']:5.1f}% ARC={100*rec['heldout_arc_acc']:5.1f}% "
                    f"PK2K={100*rec['heldout_passkey_2k_acc']:5.1f}% MK3K={100*rec['heldout_multikey_3k_acc']:5.1f}% "
                    f"Down={100*rec['heldout_downstream_mean']:5.1f}% PPL={rec['wt2_ppl']:6.2f}",
                    flush=True,
                )
            else:
                rec = _evaluate_pruned_checkpoint(
                    model,
                    tok,
                    model_key=mkey,
                    repo_id=repo_id,
                    arch_family=arch_family,
                    n_layers=n_L,
                    method=method,
                    prune_pct=pct,
                    pruned_layers_ordered=ordered_layers,
                    ref_cache=ref_cache,
                    corpora=corpora,
                    intact_rec=intact_rec,
                    selection_elapsed_sec=sel_sec,
                    device=device,
                    n_pk=n_pk_eff,
                    n_mk_pk=n_mk_pk_eff,
                    dry=dry,
                )
                evaluated_by_set[layer_fset] = (f"{method}@{pct}%", rec)
                n_unique_eval += 1
                print(
                    f"  [{mkey:15s} | {pct:2d}% | {method:16s}] "
                    f"GSM={100*rec['heldout_gsm8k_acc']:5.1f}% ({rec['delta_gsm8k_pp']:+5.1f}) "
                    f"ARC={100*rec['heldout_arc_acc']:5.1f}% PK2K={100*rec['heldout_passkey_2k_acc']:5.1f}% "
                    f"MK3K={100*rec['heldout_multikey_3k_acc']:5.1f}% | Down={100*rec['heldout_downstream_mean']:5.1f}% "
                    f"| PPL={rec['wt2_ppl']:6.2f} KLD={rec['token_kld']:.4f} M-CHI2={rec['mchi_v2']:5.1f} "
                    f"M-CHIdet={rec['mchi_det']:5.1f} [{rec['total_eval_elapsed_sec']:.0f}s]",
                    flush=True,
                )

            if method == "intact":
                intact_rec = rec
            model_checkpoints.append(rec)
            atomic_write_json(ckpt_path, strip_non_json(rec))

        model_data = {
            "schema_version": SCHEMA_VERSION,
            "model_key": mkey,
            "repo_id": repo_id,
            "arch_family": arch_family,
            "n_layers": int(n_L),
            "k_15": int(k_15),
            "k_25": int(k_25),
            "candidate_layers": sel_out["candidate_layers"],
            "intact_fast_wt2": sel_out["intact_fast_wt2"],
            "intact_fast_mchi_det": sel_out["intact_fast_mchi_det"],
            "shortgpt_bi_all_layers": sel_out["shortgpt_bi_all_layers"],
            "pass0_elapsed_sec": sel_out["pass0_elapsed_sec"],
            "layer_anatomy": sel_out["layer_anatomy"],
            "anatomy_correlations": sel_out["anatomy_correlations"],
            "selections": sel_out["selections"],
            "n_unique_checkpoints_evaluated": int(n_unique_eval),
            "n_deduplicated_reused": int(n_dedup_reused),
            "model_elapsed_sec": round(time.time() - t0_model, 2),
            "checkpoints": model_checkpoints,
        }
        per_model_results[mkey] = model_data
        all_records.extend(model_checkpoints)

        # Atomic per-model JSON save + immediate S3 sync after every model
        atomic_write_json(model_json_path, strip_non_json(model_data))
        sync_dir_to_s3(out_dir, s3_sync_prefix)
        print(
            f"  [MODEL DONE | {mkey}] unique_eval={n_unique_eval}, dedup={n_dedup_reused}, "
            f"elapsed={model_data['model_elapsed_sec']}s -> saved {model_json_path.name}",
            flush=True,
        )

        del model, ref_cache, prebuilt_mchi
        _cleanup()

    comparison = build_method_comparison(all_records)
    summary: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "experiment": "exp20c_circuit_pruning",
        "dry": bool(dry),
        "models": list(models_to_run),
        "selection_methods": list(SELECTION_METHODS),
        "prune_pcts": list(PRUNE_PCTS),
        "eval_counts": {
            "n_gsm": n_gsm_eff,
            "n_arc": n_arc_eff,
            "n_pk": n_pk_eff,
            "n_mk_pk": n_mk_pk_eff,
        },
        "selection_probe_config": {
            "seed": SELECTION_PROBE_SEED,
            "phi_sym_scale": PHI_SYM_SCALE,
            "c1_lags": [8, 16] if dry else [16, 64, 256, 512],
            "c1_n_seqs": 2 if dry else 4,
            "c2_hops": [1, 2, 3],
            "c2_n_items": 4 if dry else 16,
            "c4_n_items": 4 if dry else 16,
            "fast_wt2_chunks": 2 if dry else 4,
            "fast_wt2_chunk_len": 32 if dry else 512,
        },
        "per_model": per_model_results,
        "method_comparison": comparison,
        "records": all_records,
    }
    atomic_write_json(out_dir / "summary.json", strip_non_json(summary))
    (out_dir / "summary.md").write_text(render_pruning_summary_markdown(summary))
    sync_dir_to_s3(out_dir, s3_sync_prefix)
    print(f"\n[Exp 20C-2 DONE] Saved summary.json & summary.md to {out_dir}", flush=True)
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Exp 20C-2 — Zero-Data Circuit-Preserving Layer Pruning (6-Method Head-to-Head)"
    )
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--models", type=str, default=",".join(DEFAULT_PRUNING_MODELS))
    ap.add_argument("--n-gsm", type=int, default=128)
    ap.add_argument("--n-arc", type=int, default=128)
    ap.add_argument("--n-pk", type=int, default=32)
    ap.add_argument("--n-mk-pk", type=int, default=32)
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
    models = [m.strip() for m in args.models.split(",") if m.strip()]

    run_exp20c_circuit_pruning(
        args.out_dir,
        models=models,
        n_gsm=int(args.n_gsm),
        n_arc=int(args.n_arc),
        n_pk=int(args.n_pk),
        n_mk_pk=int(args.n_mk_pk),
        device=device,
        compute_dtype=compute_dtype,
        s3_sync_prefix=args.s3_sync_prefix,
        resume=bool(args.resume),
        dry=bool(args.dry),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
