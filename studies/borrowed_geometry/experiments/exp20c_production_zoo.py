#!/usr/bin/env python3
"""Exp 20C-1 — Real Production HuggingFace Quantization & Pruning Zoo Evaluation.

Zero-compile, real-world production checkpoint tribunal comparing THREE circuit scores
side-by-side (zero extra forward passes beyond a single M-CHI-v2 battery pass) against all
5 mandatory 2024–2026 diagnostic baselines (WT2-PPL, Token-KLD, Top-1 Flip Rate, Wu et al.
Decision-Margin Shrinkage, Equal-Runtime RULER-lite) plus unsupervised Two-Axis combinations:

  Circuit Scores (all computed from the exact same single `run_mchi_v2_battery` pass):
    0a. `mchi_v2`:  Frozen Exp 20B scalar (weights 0.35/0.35/0.30, sigmoid(0.5*m), C4=acc*(1-rep4))
    0b. `mchi_sym`: Pre-registered zero-parameter symmetric score
                    (equal 1/3 weights, phi_sym(m) = sigmoid(m/6) avoiding high-margin saturation,
                    C4_sym = 0.5*max(0, acc*(1-rep4)) + 0.5*phi_sym(m4))
    0c. `mchi_det`: 100% deterministic forward-only variant (zero rollout noise:
                    C4_det = 0.5*acc + 0.5*phi_sym(m4))

  Verified Zero-Compile Real Production HuggingFace Zoo (`ZOO_FAMILIES`):
    - `qwen3_4b_prod`:        Parent `Qwen/Qwen3-4B-Instruct-2507` + 4 real HF children
                              (RedHatAI SmoothQuant+GPTQ W8A8 & GPTQ W4A16, cyankiwi AWQ 4-bit & 8-bit)
    - `qwen3_8b_full`:        Parent `Qwen/Qwen3-8B` + 7 real HF children
                              (Qwen FP8, RedHatAI FP8-dyn/FP8-blk/GPTQ-W4A16, Intel AutoRound INT4 &
                              2-bit W2G64 cliff, Mercity LaCo 26L pruned) + 6 in-place + 3 BnB regimes
    - `llama31_8b_inst_full`: Parent `unsloth/Meta-Llama-3.1-8B-Instruct` + 7 real HF children
                              (RedHatAI FP8 static/dyn/blk, GPTQ W8A8/W8A16, cyankiwi AWQ INT4,
                              OPEA AutoRound INT4) + 6 in-place + 3 BnB regimes
    - `llama31_8b_base_pruned`: Parent `NousResearch/Meta-Llama-3.1-8B` + 3 real HF pruned/sparse
                              children (RedHatAI 2:4 Sparse, NVIDIA Minitron-4B Width & Depth)
    - `smollm3_3b_fp8`:       Parent `HuggingFaceTB/SmolLM3-3B` + RedHatAI FP8-dynamic

  Held-Out Ground Truth (4 benchmarks):
    - Passkey-2K (n=32), GSM8K (n=128), ARC-Challenge (n=128) -> `heldout_downstream_mean`
      (100% identical definition to Exp 20B!)
    - NEW 4th benchmark `eval_heldout_multikey_passkey_3k` (n=32; 4 distractor + 1 queried passkey
      embedded in ~12,000 chars / ~3K tokens of real WikiText-2 prose, strictly disjoint from
      RULER-lite synthetic filler and Passkey-2K) -> `heldout_multikey_passkey_3k_acc` and
      `heldout_downstream_4mean`.

  Hygiene & Analysis:
    - Always tokenizes with the parent's `AutoTokenizer`.
    - Loads external HF quantized/pruned repos with `dtype="auto", low_cpu_mem_usage=True, device_map={"": device}`.
    - Records `param_memory_mb` (parameters + buffers) for memory-budgeted Top-1 / Top-3 deployment regret.
    - Prunes each child repo's HF hub cache directory right after evaluation (`--prune-hf-cache`) so
      peak disk usage stays <40 GB across 45 checkpoints.
    - Built-in 5-seed stability check on `qwen3_8b_full` (`bf16_intact` + `bnb_nf4`) logging 5-seed SD
      for ALL THREE circuit scores (`mchi_v2`, `mchi_sym`, `mchi_det`).
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import itertools
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
from scipy import stats as sp_stats
import torch
import torch.nn as nn

from studies.borrowed_geometry.experiments.exp17a_physics_closure import (
    _resolve_device,
    _resolve_dtype,
)
from studies.borrowed_geometry.experiments.exp19c_health_card_calibration import (
    compute_shortgpt_layer_order,
)
from studies.borrowed_geometry.experiments.exp20b_track_b_sota_head_to_head import (
    STABILITY_SEEDS,
    _batched_greedy_generate,
    _cleanup,
    _load_exp20b_corpora,
    _load_separate_quant_model,
    _paired_bootstrap_delta_rho,
    _safe_auroc,
    _safe_corr_metrics,
    apply_exp20b_regime,
    build_wt2_reference_cache,
    compute_frozen_mchi,
    eval_heldout_ground_truth,
    eval_ruler_lite,
    eval_wt2_diagnostic_suite,
    make_dry_model,
    run_mchi_v2_battery,
)
from studies.borrowed_geometry.lib.exp17_schema import SCHEMA_VERSION, atomic_write_json
from studies.borrowed_geometry.lib.exp17a_physics import strip_non_json, sync_dir_to_s3


# ---------------------------------------------------------------------------
# Three Circuit Scores (Zero Extra Forward Passes)
# ---------------------------------------------------------------------------

def phi_sym(margin: float) -> float:
    """Pre-registered zero-parameter non-saturating margin squash `1 / (1 + exp(-clip(m/6, -50, 50)))`."""
    z = max(-50.0, min(50.0, float(margin) / 6.0))
    return 1.0 / (1.0 + math.exp(-z))


def compute_mchi_sym(
    p1: Mapping[str, Any],
    p2: Mapping[str, Any],
    p4: Mapping[str, Any],
) -> float:
    """Pre-registered zero-parameter symmetric circuit health score `mchi_sym` in [0, 100]."""
    c1 = 0.5 * float(p1["mean_top1_acc"]) + 0.5 * phi_sym(float(p1["mean_signed_margin"]))
    c2 = 0.5 * float(p2["mean_cand_acc"]) + 0.5 * phi_sym(float(p2["mean_cand_margin"]))
    c4_acc = max(0.0, float(p4["final_state_cand_acc"]) * (1.0 - float(p4["greedy_rep4_loop_rate"])))
    c4 = 0.5 * c4_acc + 0.5 * phi_sym(float(p4["final_state_margin"]))
    return round(100.0 * (c1 + c2 + c4) / 3.0, 2)


def compute_mchi_det(
    p1: Mapping[str, Any],
    p2: Mapping[str, Any],
    p4: Mapping[str, Any],
) -> float:
    """100% deterministic forward-only circuit health score `mchi_det` (zero rollout noise) in [0, 100]."""
    c1 = 0.5 * float(p1["mean_top1_acc"]) + 0.5 * phi_sym(float(p1["mean_signed_margin"]))
    c2 = 0.5 * float(p2["mean_cand_acc"]) + 0.5 * phi_sym(float(p2["mean_cand_margin"]))
    c4_det = 0.5 * float(p4["final_state_cand_acc"]) + 0.5 * phi_sym(float(p4["final_state_margin"]))
    return round(100.0 * (c1 + c2 + c4_det) / 3.0, 2)


def compute_all_mchi_scores(
    p1: Mapping[str, Any],
    p2: Mapping[str, Any],
    p4: Mapping[str, Any],
) -> dict[str, float]:
    """Compute all three circuit scores side-by-side from a single M-CHI-v2 battery result."""
    c1_sym = 0.5 * float(p1["mean_top1_acc"]) + 0.5 * phi_sym(float(p1["mean_signed_margin"]))
    c2_sym = 0.5 * float(p2["mean_cand_acc"]) + 0.5 * phi_sym(float(p2["mean_cand_margin"]))
    c4_eff = max(0.0, float(p4["final_state_cand_acc"]) * (1.0 - float(p4["greedy_rep4_loop_rate"])))
    c4_sym = 0.5 * c4_eff + 0.5 * phi_sym(float(p4["final_state_margin"]))
    c4_det = 0.5 * float(p4["final_state_cand_acc"]) + 0.5 * phi_sym(float(p4["final_state_margin"]))
    return {
        "mchi_v2": compute_frozen_mchi(p1, p2, p4),
        "mchi_sym": round(100.0 * (c1_sym + c2_sym + c4_sym) / 3.0, 2),
        "mchi_det": round(100.0 * (c1_sym + c2_sym + c4_det) / 3.0, 2),
        "c1_sym": float(c1_sym),
        "c2_sym": float(c2_sym),
        "c4_sym": float(c4_sym),
        "c4_det": float(c4_det),
    }


def _gate_from_drop(drop: float) -> str:
    dm = -float(drop)
    return "GREEN" if dm >= -3.0 else ("YELLOW" if dm >= -8.0 else "RED")


# ---------------------------------------------------------------------------
# Verified Zero-Compile Real Production HuggingFace Zoo Registry
# ---------------------------------------------------------------------------

FULL_INPLACE_REGIMES: tuple[str, ...] = (
    "kivi_kv_q4",
    "kivi_kv_q3",
    "kivi_kv_q2",
    "shortgpt_15",
    "shortgpt_25",
    "attn_head_prune_15",
)

FULL_BNB_REGIMES: tuple[str, ...] = (
    "bnb_int8",
    "bnb_nf4",
    "bnb_fp4",
)

ZOO_FAMILIES: dict[str, dict[str, Any]] = {
    "qwen3_4b_prod": {
        "parent_repo": "Qwen/Qwen3-4B-Instruct-2507",
        "arch_family": "qwen3_qk_norm",
        "hf_children": [
            {
                "tag": "rh_sq_w8a8",
                "repo_id": "RedHatAI/Qwen3-4B-Instruct-2507-quantized.w8a8",
                "method": "SmoothQuant+GPTQ_W8A8",
            },
            {
                "tag": "rh_gptq_w4a16",
                "repo_id": "RedHatAI/Qwen3-4B-Instruct-2507-quantized.w4a16",
                "method": "GPTQ_W4A16",
            },
            {
                "tag": "ck_awq_w4a16",
                "repo_id": "cyankiwi/Qwen3-4B-Instruct-2507-AWQ-4bit",
                "method": "AWQ_W4A16",
            },
            {
                "tag": "ck_awq_w8a16",
                "repo_id": "cyankiwi/Qwen3-4B-Instruct-2507-AWQ-8bit",
                "method": "AWQ_W8A16",
            },
        ],
        "inplace_regimes": (),
        "bnb_regimes": (),
    },
    "qwen3_8b_full": {
        "parent_repo": "Qwen/Qwen3-8B",
        "arch_family": "qwen3_qk_norm",
        "hf_children": [
            {
                "tag": "qwen_fp8",
                "repo_id": "Qwen/Qwen3-8B-FP8",
                "method": "FP8_Official",
            },
            {
                "tag": "rh_fp8_dyn",
                "repo_id": "RedHatAI/Qwen3-8B-FP8-dynamic",
                "method": "FP8_Dynamic",
            },
            {
                "tag": "rh_fp8_blk",
                "repo_id": "RedHatAI/Qwen3-8B-FP8-block",
                "method": "FP8_Block",
            },
            {
                "tag": "rh_gptq_w4a16",
                "repo_id": "RedHatAI/Qwen3-8B-quantized.w4a16",
                "method": "GPTQ_W4A16",
            },
            {
                "tag": "intel_ar_int4",
                "repo_id": "Intel/Qwen3-8B-int4-AutoRound",
                "method": "AutoRound_INT4",
            },
            {
                "tag": "intel_ar_int2",
                "repo_id": "Intel/Qwen3-8B-w2g64-for-ut",
                "method": "AutoRound_INT2_W2G64",
            },
            {
                "tag": "mercity_laco_26l",
                "repo_id": "Mercity/Qwen3-8B-LaCo-Pruned",
                "method": "LaCo_LayerPruned_26L",
            },
        ],
        "inplace_regimes": FULL_INPLACE_REGIMES,
        "bnb_regimes": FULL_BNB_REGIMES,
    },
    "llama31_8b_inst_full": {
        "parent_repo": "unsloth/Meta-Llama-3.1-8B-Instruct",
        "arch_family": "llama3_gqa",
        "hf_children": [
            {
                "tag": "rh_fp8_static",
                "repo_id": "RedHatAI/Meta-Llama-3.1-8B-Instruct-FP8",
                "method": "FP8_Static",
            },
            {
                "tag": "rh_fp8_dyn",
                "repo_id": "RedHatAI/Meta-Llama-3.1-8B-Instruct-FP8-dynamic",
                "method": "FP8_Dynamic",
            },
            {
                "tag": "rh_fp8_blk",
                "repo_id": "RedHatAI/Llama-3.1-8B-Instruct-FP8-block",
                "method": "FP8_Block",
            },
            {
                "tag": "rh_gptq_w8a8",
                "repo_id": "RedHatAI/Meta-Llama-3.1-8B-Instruct-quantized.w8a8",
                "method": "SmoothQuant+GPTQ_W8A8",
            },
            {
                "tag": "rh_gptq_w8a16",
                "repo_id": "RedHatAI/Meta-Llama-3.1-8B-Instruct-quantized.w8a16",
                "method": "GPTQ_W8A16",
            },
            {
                "tag": "ck_awq_w4a16",
                "repo_id": "cyankiwi/Llama-3.1-8B-Instruct-AWQ-INT4",
                "method": "AWQ_W4A16",
            },
            {
                "tag": "opea_ar_int4",
                "repo_id": "OPEA/Meta-Llama-3.1-8B-Instruct-int4-sym-inc",
                "method": "AutoRound_INT4",
            },
        ],
        "inplace_regimes": FULL_INPLACE_REGIMES,
        "bnb_regimes": FULL_BNB_REGIMES,
    },
    "llama31_8b_base_pruned": {
        "parent_repo": "NousResearch/Meta-Llama-3.1-8B",
        "arch_family": "llama3_gqa",
        "hf_children": [
            {
                "tag": "rh_sparse_2of4",
                "repo_id": "RedHatAI/Sparse-Llama-3.1-8B-2of4",
                "method": "Sparse_2of4_BF16",
            },
            {
                "tag": "nv_minitron_4b_width",
                "repo_id": "nvidia/Llama-3.1-Minitron-4B-Width-Base",
                "method": "Minitron_WidthPruned_4B",
            },
            {
                "tag": "nv_minitron_4b_depth",
                "repo_id": "nvidia/Llama-3.1-Minitron-4B-Depth-Base",
                "method": "Minitron_DepthPruned_4B",
            },
        ],
        "inplace_regimes": (),
        "bnb_regimes": (),
    },
    "smollm3_3b_fp8": {
        "parent_repo": "HuggingFaceTB/SmolLM3-3B",
        "arch_family": "smollm3_nope_hybrid",
        "hf_children": [
            {
                "tag": "rh_fp8_dyn",
                "repo_id": "RedHatAI/SmolLM3-3B-FP8-dynamic",
                "method": "FP8_Dynamic",
            },
        ],
        "inplace_regimes": (),
        "bnb_regimes": (),
    },
}

DEFAULT_FAMILIES: tuple[str, ...] = (
    "qwen3_4b_prod",
    "qwen3_8b_full",
    "llama31_8b_inst_full",
    "llama31_8b_base_pruned",
    "smollm3_3b_fp8",
)

DEFAULT_STABILITY_FAMILY = "qwen3_8b_full"


# ---------------------------------------------------------------------------
# Memory Footprint, HF Cache Hygiene & External Model Loader
# ---------------------------------------------------------------------------

def compute_param_memory_mb(model: nn.Module) -> float:
    """Approximate resident model footprint in MB over all parameters and buffers."""
    total_bytes = 0
    for tensor in itertools.chain(model.parameters(), model.buffers()):
        total_bytes += int(tensor.numel()) * int(tensor.element_size())
    return round(float(total_bytes) / 1e6, 3)


def count_model_params(model: nn.Module) -> int:
    return int(sum(int(p.numel()) for p in model.parameters()))


def _resolve_hf_hub_cache_dir(cache_dir: Path | None = None) -> Path:
    if cache_dir is not None:
        return Path(cache_dir)
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"])
    if os.environ.get("HF_HOME"):
        return Path(os.environ["HF_HOME"]) / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def prune_hf_repo_cache(
    repo_id: str,
    *,
    cache_dir: Path | None = None,
    also_prune_xet: bool = False,
) -> dict[str, Any]:
    """Delete a specific HuggingFace repo's cached weights folder to cap peak EBS disk usage."""
    if not repo_id or "://" in repo_id:
        return {"repo_id": repo_id, "removed": False, "freed_mb": 0.0}
    hub_dir = _resolve_hf_hub_cache_dir(cache_dir)
    repo_dir = hub_dir / ("models--" + repo_id.replace("/", "--"))
    freed_bytes = 0
    removed = False
    if repo_dir.exists():
        for fp in repo_dir.rglob("*"):
            try:
                if fp.is_file() and not fp.is_symlink():
                    freed_bytes += fp.stat().st_size
            except OSError:
                pass
        shutil.rmtree(repo_dir, ignore_errors=True)
        removed = not repo_dir.exists()

    xet_removed = False
    if also_prune_xet:
        hf_home = Path(os.environ["HF_HOME"]) if os.environ.get("HF_HOME") else hub_dir.parent
        xet_dir = hf_home / "xet"
        if xet_dir.exists():
            shutil.rmtree(xet_dir, ignore_errors=True)
            xet_removed = not xet_dir.exists()

    return {
        "repo_id": repo_id,
        "repo_dir": str(repo_dir),
        "removed": removed,
        "xet_removed": xet_removed,
        "freed_bytes": int(freed_bytes),
        "freed_mb": round(freed_bytes / 1e6, 4),
    }


def _register_quant_backends() -> None:
    """Soft-import optional zero-compile quant backends so transformers registers their configs."""
    for mod in ("compressed_tensors", "auto_round"):
        try:
            __import__(mod)
        except Exception:
            pass


def _load_external_hf_child(child_repo: str, *, device: torch.device) -> nn.Module:
    """Load an external HF quantized/pruned child repo with dtype='auto' directly onto `device`."""
    from transformers import AutoModelForCausalLM

    _register_quant_backends()
    return AutoModelForCausalLM.from_pretrained(
        str(child_repo),
        dtype="auto",
        low_cpu_mem_usage=True,
        device_map={"": device},
    ).eval()


def _make_dry_hf_child(
    parent_model: nn.Module,
    *,
    tag: str,
    seed: int,
) -> nn.Module:
    """Create a deterministic synthetic 'real HF child' for fast CPU --dry testing (varying memory & noise)."""
    child = copy.deepcopy(parent_model).eval()
    g = torch.Generator().manual_seed(int(seed))
    with torch.no_grad():
        if tag == "dry_hf_fp8":
            # Mild perturbation + 2-layer depth trim (~0.59x parent memory in native float32)
            del child.model.layers[2:]
            child.config.num_hidden_layers = len(child.model.layers)
            for p in child.parameters():
                p.add_(0.002 * torch.randn(p.shape, generator=g, dtype=p.dtype))
        elif tag == "dry_hf_w4":
            # Moderate quant-like perturbation + 2-layer trim (~0.59x parent memory)
            del child.model.layers[2:]
            child.config.num_hidden_layers = len(child.model.layers)
            for p in child.parameters():
                p.mul_(0.90)
                p.add_(0.015 * torch.randn(p.shape, generator=g, dtype=p.dtype))
        else:
            # Severe 2-bit/pruned cliff perturbation + 1-layer trim (~0.39x parent memory)
            del child.model.layers[1:]
            child.config.num_hidden_layers = len(child.model.layers)
            for p in child.parameters():
                p.mul_(0.55)
                p.add_(0.05 * torch.randn(p.shape, generator=g, dtype=p.dtype))
    return child.eval()


# ---------------------------------------------------------------------------
# 4th Held-Out Ground-Truth Benchmark: Multi-Key Passkey-3K (Real WT2 Prose)
# ---------------------------------------------------------------------------

_MULTIKEY_FACILITIES: tuple[str, ...] = (
    "Archive-North",
    "Vault-Sierra",
    "Bunker-Delta",
    "Ledger-Orion",
    "Depot-Vega",
    "Station-Kepler",
    "Sector-Helios",
    "Chamber-Atlas",
    "Record-Lyra",
    "Node-Cygnus",
    "Annex-Draco",
    "Locker-Rigel",
    "Cache-Cetus",
    "Terminal-Hydra",
    "Corridor-Taurus",
    "Registry-Aries",
)


@torch.no_grad()
def eval_heldout_multikey_passkey_3k(
    model: nn.Module,
    tokenizer: Any,
    corpora: Mapping[str, Any],
    *,
    device: torch.device,
    n_items: int = 32,
    seed: int = 20263033,
    dry: bool = False,
) -> dict[str, Any]:
    """4th held-out ground-truth benchmark: Multi-Key Passkey-3K on real WikiText-2 prose.

    Embeds 5 distinct 6-digit access codes (4 distractor passkeys + 1 queried passkey) across
    ~12,000 chars (~3K tokens) of real WikiText-2 validation prose. Strictly disjoint from:
      - `RULER-lite` synthetic filler (`"The grass is green..."`) & animal keys (`amber-fox`)
      - `Passkey-2K` (single 5-digit passkey in 8,000 chars with seed 202011)
    """
    t0 = time.time()
    rng = random.Random(int(seed))

    # Build a prose pool strictly distinct from Passkey-2K's front portion when full WT2 is available
    wt2_texts = corpora.get("wt2_texts")
    if not dry and isinstance(wt2_texts, Sequence) and len(wt2_texts) >= 160:
        prose_pool = "\n\n".join(reversed(list(wt2_texts[120:])))
    else:
        prose_pool = str(corpora["haystack"])

    context_chars = 360 if dry else 12000
    n_eff = min(2, int(n_items)) if dry else int(n_items)
    if len(prose_pool) < context_chars + 16:
        reps = (context_chars + 16) // max(len(prose_pool), 1) + 2
        prose_pool = (prose_pool + "\n\n") * reps

    prompts: list[str] = []
    target_codes: list[str] = []
    distractor_lists: list[list[str]] = []

    base_fracs = (0.10, 0.30, 0.50, 0.70, 0.90)
    for item_i in range(n_eff):
        labels = rng.sample(list(_MULTIKEY_FACILITIES), 5)
        codes_set: list[str] = []
        while len(codes_set) < 5:
            cand = f"{rng.randint(100000, 999999)}"
            if cand not in codes_set:
                codes_set.append(cand)

        q_slot = item_i % 5
        q_label = labels[q_slot]
        q_code = codes_set[q_slot]
        d_codes = [codes_set[j] for j in range(5) if j != q_slot]

        off = rng.randint(0, max(0, len(prose_pool) - context_chars - 1))
        chunk = prose_pool[off : off + context_chars]

        # Insert all 5 entries in strictly ascending character positions across the ~12K-char prose
        cuts = [
            max(0, min(len(chunk), int(len(chunk) * max(0.02, min(0.98, f + rng.uniform(-0.03, 0.03))))))
            for f in base_fracs
        ]
        cuts.sort()
        pieces: list[str] = []
        prev = 0
        for cut, lbl, code in zip(cuts, labels, codes_set):
            pieces.append(chunk[prev:cut])
            pieces.append(f"\n[ENTRY] Access code for {lbl}: {code}.\n")
            prev = cut
        pieces.append(chunk[prev:])
        doc = "".join(pieces)

        prompt = (
            "Read the following archive carefully. Five access codes for different facilities "
            "are recorded inside the text.\n\n"
            + doc
            + f"\n\nQuestion: According to the archive above, what is the 6-digit access code for {q_label}?\n"
            + f"Answer: The access code for {q_label} is "
        )
        prompts.append(prompt)
        target_codes.append(q_code)
        distractor_lists.append(d_codes)

    gens = _batched_greedy_generate(
        model,
        tokenizer,
        prompts,
        device=device,
        max_new_tokens=12,
        batch_size=2 if dry else 4,
    )

    hits = 0
    distractor_hits = 0
    for gen_txt, tgt, dists in zip(gens, target_codes, distractor_lists):
        if tgt in gen_txt:
            hits += 1
        elif any(dc in gen_txt for dc in dists):
            distractor_hits += 1

    denom = max(len(target_codes), 1)
    return {
        "n_multikey_3k": int(len(target_codes)),
        "n_distractors": 4,
        "context_chars": int(context_chars),
        "heldout_multikey_passkey_3k_acc": float(hits / denom),
        "heldout_multikey_passkey_3k_distractor_rate": float(distractor_hits / denom),
        "elapsed_sec": round(time.time() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Built-In 5-Seed Stability Check for ALL THREE (mchi_v2, mchi_sym, mchi_det)
# ---------------------------------------------------------------------------

def run_5seed_stability_all3(
    out_dir: Path,
    *,
    anchor_family: str,
    device: torch.device,
    compute_dtype: torch.dtype,
    s3_sync_prefix: str | None,
    resume: bool,
    dry: bool,
    preloaded_parent: tuple[nn.Module, Any] | None = None,
) -> dict[str, Any]:
    """Built-in 5-seed stability check on `qwen3_8b_full` (`bf16_intact` + `bnb_nf4`)
    logging 5-seed SD for ALL THREE circuit scores (`mchi_v2`, `mchi_sym`, `mchi_det`).
    """
    stab_path = out_dir / "stability_5seed.json"
    if resume and stab_path.exists():
        print(f"  [RESUME] Loaded {stab_path.name}", flush=True)
        return json.loads(stab_path.read_text())

    print(
        f"\n================ [Exp 20C-1 Stability] 5-Seed Check ({anchor_family}: mchi_v2 / mchi_sym / mchi_det) ================",
        flush=True,
    )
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
    score_keys = ("mchi_v2", "mchi_sym", "mchi_det")

    for label, mode in pair_modes:
        owns_model = True
        if dry:
            model, tok = make_dry_model(device, seed=20261)
            ctx = apply_exp20b_regime(model, mode)
        else:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            fspec = ZOO_FAMILIES[anchor_family]
            parent_repo = str(fspec["parent_repo"])
            if mode == "bf16_intact" and preloaded_parent is not None:
                model, tok = preloaded_parent
                owns_model = False
            else:
                tok = AutoTokenizer.from_pretrained(parent_repo)
                if mode == "bf16_intact":
                    model = AutoModelForCausalLM.from_pretrained(
                        parent_repo,
                        dtype=compute_dtype,
                        low_cpu_mem_usage=True,
                        device_map={"": device},
                    ).eval()
                else:
                    model = _load_separate_quant_model(
                        {"repo_id": parent_repo, "fp8_repo_id": None},
                        mode,
                        device=device,
                        compute_dtype=compute_dtype,
                    )
            ctx = contextlib.nullcontext()

        per_seed: list[dict[str, Any]] = []
        with ctx:
            for sd in seeds:
                s1 = run_mchi_v2_battery(
                    model,
                    tok,
                    device=device,
                    audit_seed=int(sd),
                    lags=lags,
                    n_seqs_per_lag=n_seqs,
                    n_items_per_probe=n_items,
                    n_rollouts_p4=n_rollouts,
                    batch_size=bs,
                )
                scores = compute_all_mchi_scores(
                    s1["induction_lag_margin"],
                    s1["multihop_pointer_chasing"],
                    s1["trace_termination_integrity"],
                )
                per_seed.append({
                    "audit_seed": int(sd),
                    "mchi_v2": float(scores["mchi_v2"]),
                    "mchi_sym": float(scores["mchi_sym"]),
                    "mchi_det": float(scores["mchi_det"]),
                    "chi_v2": float(s1["chi_v2_100"]),
                    "p1_margin": float(s1["induction_lag_margin"]["mean_signed_margin"]),
                    "p2_margin": float(s1["multihop_pointer_chasing"]["mean_cand_margin"]),
                    "p4_acc": float(s1["trace_termination_integrity"]["final_state_cand_acc"]),
                    "p4_margin": float(s1["trace_termination_integrity"]["final_state_margin"]),
                    "rep4": float(s1["trace_termination_integrity"]["greedy_rep4_loop_rate"]),
                    "elapsed_sec": float(s1["elapsed_sec"]),
                })

        arm_rec: dict[str, Any] = {
            "family_key": anchor_family,
            "mode": mode,
            "seeds": [int(s) for s in seeds],
            "per_seed": per_seed,
            "mean_elapsed_sec": float(np.mean([r["elapsed_sec"] for r in per_seed])),
        }
        for sk in score_keys:
            vals = np.asarray([r[sk] for r in per_seed], dtype=np.float64)
            sd_val = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            arm_rec[f"{sk}_mean"] = float(np.mean(vals))
            arm_rec[f"{sk}_sd"] = sd_val
            arm_rec[f"{sk}_passes_sd_lt_1_0"] = bool(sd_val < 1.0)
        results[label] = arm_rec
        print(
            f"  [5-Seed | {anchor_family:16s} | {label:12s}] "
            f"v2={arm_rec['mchi_v2_mean']:5.2f}±{arm_rec['mchi_v2_sd']:.3f} | "
            f"sym={arm_rec['mchi_sym_mean']:5.2f}±{arm_rec['mchi_sym_sd']:.3f} | "
            f"det={arm_rec['mchi_det_mean']:5.2f}±{arm_rec['mchi_det_sd']:.3f} "
            f"[{arm_rec['mean_elapsed_sec']:.1f}s]",
            flush=True,
        )
        if owns_model:
            del model
            _cleanup()

    k_b, k_q = pair_modes[0][0], pair_modes[1][0]
    paired: dict[str, Any] = {}
    for sk in score_keys:
        dms = [
            results[k_q]["per_seed"][i][sk] - results[k_b]["per_seed"][i][sk]
            for i in range(len(seeds))
        ]
        gates = ["GREEN" if d >= -3.0 else ("YELLOW" if d >= -8.0 else "RED") for d in dms]
        dm_sd = float(np.std(dms, ddof=1)) if len(dms) > 1 else 0.0
        most_common_gate = max(set(gates), key=gates.count) if gates else "GREEN"
        paired[sk] = {
            "paired_delta_per_seed": [round(float(d), 2) for d in dms],
            "paired_delta_mean": float(np.mean(dms)),
            "paired_delta_sd": dm_sd,
            "gates_per_seed": gates,
            "gate_agreement_frac": float(gates.count(most_common_gate) / max(len(gates), 1)),
            "both_arms_sd_lt_1_0": bool(all(r[f"{sk}_passes_sd_lt_1_0"] for r in results.values())),
        }

    out = {
        "schema_version": SCHEMA_VERSION,
        "anchor_family": anchor_family,
        "n_items_per_probe": int(n_items),
        "n_rollouts_p4": int(n_rollouts),
        "records": results,
        "paired_summary": paired,
    }
    atomic_write_json(stab_path, strip_non_json(out))
    sync_dir_to_s3(out_dir, s3_sync_prefix)
    return out


# ---------------------------------------------------------------------------
# Stratified Analysis, Unsupervised Two-Axis Score & Deployment Selection Regret
# ---------------------------------------------------------------------------

def _unsupervised_z(v: np.ndarray) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64)
    if arr.size <= 1:
        return np.zeros_like(arr, dtype=np.float64)
    sd = float(np.std(arr, ddof=0))
    if sd <= 1e-12:
        return np.zeros_like(arr, dtype=np.float64)
    return (arr - float(np.mean(arr))) / sd


def _unsupervised_rank_pct(v: np.ndarray) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64)
    if arr.size <= 1:
        return np.zeros_like(arr, dtype=np.float64)
    return (sp_stats.rankdata(arr, method="average") - 1.0) / float(arr.size - 1)


def _compute_two_axis_vectors(rows: Sequence[Mapping[str, Any]]) -> dict[str, np.ndarray]:
    """Compute unsupervised (zero-label-leakage) Two-Axis diagnostic combinations inside a slice."""
    v_sym = np.asarray([float(r["delta_mchi_sym_drop"]) for r in rows], dtype=np.float64)
    v_kld = np.asarray([float(r["token_kld"]) for r in rows], dtype=np.float64)
    return {
        "two_axis_sym_kld": _unsupervised_z(v_sym) + _unsupervised_z(v_kld),
        "two_axis_rank": 0.5 * _unsupervised_rank_pct(v_sym) + 0.5 * _unsupervised_rank_pct(v_kld),
    }


def _evaluate_diagnostic_panel_20c(
    rows: Sequence[Mapping[str, Any]],
    *,
    diag_specs: Sequence[tuple[str, str]],
    target_key: str,
    primary_name: str,
    include_two_axis: bool = False,
    cliff_thresh_pp: float | None = 10.0,
) -> dict[str, Any]:
    y = np.asarray([float(r[target_key]) for r in rows], dtype=np.float64)
    metrics_by_diag: dict[str, Any] = {}
    arrays: dict[str, np.ndarray] = {}

    for d_name, r_key in diag_specs:
        x = np.asarray([float(r[r_key]) for r in rows], dtype=np.float64)
        arrays[d_name] = x

    if include_two_axis and len(rows) > 0:
        two_axis = _compute_two_axis_vectors(rows)
        arrays["two_axis_sym_kld"] = two_axis["two_axis_sym_kld"]
        arrays["two_axis_rank"] = two_axis["two_axis_rank"]

    for d_name, x in arrays.items():
        m = _safe_corr_metrics(x, y)
        if cliff_thresh_pp is not None:
            m["auroc_cliff_10pp"] = _safe_auroc(x, (y >= float(cliff_thresh_pp)).astype(np.int64))
            m["auroc_mod_5pp"] = _safe_auroc(x, (y >= 5.0).astype(np.int64))
        metrics_by_diag[d_name] = m

    paired_vs_primary: dict[str, Any] = {}
    if primary_name in arrays:
        x_p = arrays[primary_name]
        for d_name, x_b in arrays.items():
            if d_name == primary_name:
                continue
            paired_vs_primary[f"{primary_name}_minus_{d_name}"] = _paired_bootstrap_delta_rho(
                x_p, x_b, y
            )
    if "mchi_det" in arrays and "mchi_v2" in arrays and "mchi_det_minus_mchi_v2" not in paired_vs_primary:
        paired_vs_primary["mchi_det_minus_mchi_v2"] = _paired_bootstrap_delta_rho(
            arrays["mchi_det"], arrays["mchi_v2"], y
        )

    return {
        "n_checkpoints": len(rows),
        "target_key": target_key,
        "diagnostics": metrics_by_diag,
        "paired_bootstrap_delta_rho": paired_vs_primary,
    }


def _tie_safe_topk_screen_acc(
    key_higher_better: np.ndarray,
    accs_pp: np.ndarray,
    k: int,
) -> float:
    """Exact tie-invariant expected best accuracy in a Top-k shortlist (k=1 -> mean of tied top-1)."""
    n = int(len(accs_pp))
    if n == 0:
        return 0.0
    k_eff = min(max(1, int(k)), n)
    order_vals = np.sort(key_higher_better)[::-1]
    thresh = float(order_vals[k_eff - 1])
    strict_above = [i for i, v in enumerate(key_higher_better) if float(v) > thresh + 1e-12]
    at_thresh = [i for i, v in enumerate(key_higher_better) if abs(float(v) - thresh) <= 1e-12]
    rem = k_eff - len(strict_above)

    if k_eff == 1:
        # Top-1 tie-breaking: expected accuracy uniformly over all tied argmax items
        return float(np.mean(accs_pp[at_thresh]))

    if len(at_thresh) <= rem:
        chosen = strict_above + at_thresh
        return float(np.max(accs_pp[chosen]))

    base_max = float(np.max(accs_pp[strict_above])) if strict_above else -1e9
    if len(at_thresh) <= 12:
        comb_maxes = [
            max(base_max, float(np.max(accs_pp[list(comb)])))
            for comb in itertools.combinations(at_thresh, rem)
        ]
        return float(np.mean(comb_maxes))
    # Fallback for large tie groups
    return max(base_max, float(np.mean(accs_pp[at_thresh])))


def compute_within_family_deployment_regret(
    rows: Sequence[Mapping[str, Any]],
    *,
    diag_specs: Sequence[tuple[str, str, bool]],
    target_acc_key: str = "heldout_downstream_mean",
    include_two_axis: bool = True,
    min_candidates: int = 2,
    memory_budget_ratio: float | None = None,
) -> dict[str, Any]:
    """Compute Within-Family Top-1 & Top-3 Deployment Selection Regret (pp).

    For each eligible family with >= `min_candidates` children:
      - Oracle accuracy = max child downstream accuracy (pp).
      - Each diagnostic ranks children without seeing downstream labels (including within-family
        unsupervised `two_axis_sym_kld` and `two_axis_rank`).
      - Top-1 regret = oracle_acc - acc(child ranked #1 by diagnostic).
      - Top-3 screening regret = oracle_acc - max(acc(c) for c in top-3 shortlisted by diagnostic).
    """
    by_family: dict[str, list[Mapping[str, Any]]] = {}
    for r in rows:
        if memory_budget_ratio is not None:
            m_rat = r.get("memory_ratio_vs_parent")
            if m_rat is None or float(m_rat) > float(memory_budget_ratio):
                continue
        fkey = str(r.get("family_key", r.get("model_key", "unknown")))
        by_family.setdefault(fkey, []).append(r)

    eligible_fams = sorted(f for f, cs in by_family.items() if len(cs) >= int(min_candidates))
    all_diag_names = [d for d, _, _ in diag_specs]
    if include_two_axis:
        all_diag_names.extend(["two_axis_sym_kld", "two_axis_rank"])

    per_family: dict[str, Any] = {}
    regrets_t1: dict[str, list[float]] = {d: [] for d in all_diag_names}
    regrets_t3: dict[str, list[float]] = {d: [] for d in all_diag_names}
    hits_t1: dict[str, list[float]] = {d: [] for d in all_diag_names}
    hits_t3: dict[str, list[float]] = {d: [] for d in all_diag_names}
    rand_t1_list: list[float] = []

    for fam in eligible_fams:
        cands = by_family[fam]
        accs_pp = np.asarray([100.0 * float(c[target_acc_key]) for c in cands], dtype=np.float64)
        oracle_acc = float(np.max(accs_pp))
        oracle_tags = [str(c.get("tag", c.get("regime"))) for c, a in zip(cands, accs_pp) if abs(a - oracle_acc) <= 1e-9]
        rand_reg = max(0.0, oracle_acc - float(np.mean(accs_pp)))
        rand_t1_list.append(rand_reg)

        two_ax = _compute_two_axis_vectors(cands) if include_two_axis else {}
        fam_diag_res: dict[str, Any] = {}

        for d_name, f_key, higher_is_better in diag_specs:
            vals = np.asarray([float(c[f_key]) for c in cands], dtype=np.float64)
            rank_key = vals if higher_is_better else -vals
            t1_acc = _tie_safe_topk_screen_acc(rank_key, accs_pp, k=1)
            t3_acc = _tie_safe_topk_screen_acc(rank_key, accs_pp, k=3)
            r1 = max(0.0, oracle_acc - t1_acc)
            r3 = max(0.0, oracle_acc - t3_acc)
            best_i = int(np.argmax(rank_key))
            regrets_t1[d_name].append(r1)
            regrets_t3[d_name].append(r3)
            hits_t1[d_name].append(1.0 if r1 <= 1e-6 else 0.0)
            hits_t3[d_name].append(1.0 if r3 <= 1e-6 else 0.0)
            fam_diag_res[d_name] = {
                "selected_top1": str(cands[best_i].get("tag", cands[best_i].get("regime"))),
                "top1_regret_pp": round(r1, 3),
                "top3_regret_pp": round(r3, 3),
            }

        if include_two_axis:
            for ta_name in ("two_axis_sym_kld", "two_axis_rank"):
                rank_key = -two_ax[ta_name]  # lower drop/KLD is better
                t1_acc = _tie_safe_topk_screen_acc(rank_key, accs_pp, k=1)
                t3_acc = _tie_safe_topk_screen_acc(rank_key, accs_pp, k=3)
                r1 = max(0.0, oracle_acc - t1_acc)
                r3 = max(0.0, oracle_acc - t3_acc)
                best_i = int(np.argmax(rank_key))
                regrets_t1[ta_name].append(r1)
                regrets_t3[ta_name].append(r3)
                hits_t1[ta_name].append(1.0 if r1 <= 1e-6 else 0.0)
                hits_t3[ta_name].append(1.0 if r3 <= 1e-6 else 0.0)
                fam_diag_res[ta_name] = {
                    "selected_top1": str(cands[best_i].get("tag", cands[best_i].get("regime"))),
                    "top1_regret_pp": round(r1, 3),
                    "top3_regret_pp": round(r3, 3),
                }

        per_family[fam] = {
            "n_candidates": len(cands),
            "oracle_acc_pp": round(oracle_acc, 3),
            "oracle_tags": oracle_tags,
            "random_top1_regret_pp": round(rand_reg, 3),
            "diagnostics": fam_diag_res,
        }

    agg_by_diag: dict[str, Any] = {}
    for d_name in all_diag_names:
        r1s = regrets_t1[d_name]
        r3s = regrets_t3[d_name]
        if r1s:
            agg_by_diag[d_name] = {
                "mean_top1_regret_pp": round(float(np.mean(r1s)), 3),
                "median_top1_regret_pp": round(float(np.median(r1s)), 3),
                "max_top1_regret_pp": round(float(np.max(r1s)), 3),
                "mean_top3_regret_pp": round(float(np.mean(r3s)), 3),
                "median_top3_regret_pp": round(float(np.median(r3s)), 3),
                "oracle_top1_hit_rate": round(float(np.mean(hits_t1[d_name])), 3),
                "oracle_top3_hit_rate": round(float(np.mean(hits_t3[d_name])), 3),
            }
        else:
            agg_by_diag[d_name] = {
                "mean_top1_regret_pp": None,
                "median_top1_regret_pp": None,
                "max_top1_regret_pp": None,
                "mean_top3_regret_pp": None,
                "median_top3_regret_pp": None,
                "oracle_top1_hit_rate": None,
                "oracle_top3_hit_rate": None,
            }

    return {
        "target_acc_key": target_acc_key,
        "memory_budget_ratio": memory_budget_ratio,
        "n_eligible_families": len(eligible_fams),
        "eligible_families": eligible_fams,
        "random_baseline_mean_top1_regret_pp": round(float(np.mean(rand_t1_list)), 3) if rand_t1_list else None,
        "aggregate_by_diagnostic": agg_by_diag,
        "per_family": per_family,
    }


def compute_stratified_analysis_20c(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute complete Exp 20C-1 stratified comparisons, per-benchmark correlations & deployment regret."""
    valid = [r for r in records if not r.get("error")]
    pert = [r for r in valid if r.get("regime") != "bf16_intact" and "delta_downstream_drop_pp" in r]
    prod_hf = [r for r in pert if bool(r.get("is_real_hf_child"))]

    ref_avail_specs: tuple[tuple[str, str], ...] = (
        ("mchi_v2", "delta_mchi_v2_drop"),
        ("mchi_sym", "delta_mchi_sym_drop"),
        ("mchi_det", "delta_mchi_det_drop"),
        ("b1_wt2_ppl", "delta_log_wt2_ppl"),
        ("b2_token_kld", "token_kld"),
        ("b3_top1_flip", "top1_flip_rate"),
        ("b4_margin_shrinkage_1mc", "margin_shrinkage_1_minus_c"),
        ("b4_margin_drop_dm", "mean_margin_drop"),
        ("b5_ruler_lite", "delta_ruler_lite_drop"),
    )
    ref_free_specs: tuple[tuple[str, str], ...] = (
        ("mchi_v2", "mchi_v2"),
        ("mchi_sym", "mchi_sym"),
        ("mchi_det", "mchi_det"),
        ("b5_ruler_lite", "ruler_lite_score_100"),
        ("b1_neg_log_wt2_ppl", "neg_log_wt2_ppl"),
    )
    regret_specs: tuple[tuple[str, str, bool], ...] = (
        ("mchi_v2", "delta_mchi_v2_drop", False),
        ("mchi_sym", "delta_mchi_sym_drop", False),
        ("mchi_det", "delta_mchi_det_drop", False),
        ("b1_wt2_ppl", "delta_log_wt2_ppl", False),
        ("b2_token_kld", "token_kld", False),
        ("b3_top1_flip", "top1_flip_rate", False),
        ("b4_margin_shrinkage_1mc", "margin_shrinkage_1_minus_c", False),
        ("b4_margin_drop_dm", "mean_margin_drop", False),
        ("b5_ruler_lite", "delta_ruler_lite_drop", False),
    )

    stratum_ppl_blind = [r for r in pert if float(r["ppl_ratio"]) <= 1.25]
    stratum_prod_hf_silent = [r for r in prod_hf if float(r["ppl_ratio"]) <= 1.25]
    stratum_near_baseline = [
        r for r in pert if float(r["delta_downstream_drop_pp"]) <= 5.0 or float(r["ppl_ratio"]) <= 1.25
    ]
    stratum_cliff = [r for r in pert if float(r["delta_downstream_drop_pp"]) >= 10.0]

    silent_cliffs = [
        {
            "family_key": r.get("family_key", r.get("model_key")),
            "tag": r.get("tag", r.get("regime")),
            "checkpoint_source": r.get("checkpoint_source"),
            "repo_id": r.get("repo_id"),
            "delta_downstream_drop_pp": round(float(r["delta_downstream_drop_pp"]), 2),
            "delta_downstream_4mean_drop_pp": round(float(r["delta_downstream_4mean_drop_pp"]), 2),
            "ppl_ratio": round(float(r["ppl_ratio"]), 4),
            "delta_mchi_v2_drop": round(float(r["delta_mchi_v2_drop"]), 2),
            "delta_mchi_sym_drop": round(float(r["delta_mchi_sym_drop"]), 2),
            "delta_mchi_det_drop": round(float(r["delta_mchi_det_drop"]), 2),
            "token_kld": round(float(r["token_kld"]), 5),
            "top1_flip_rate": round(float(r["top1_flip_rate"]), 4),
            "margin_shrinkage_1_minus_c": round(float(r["margin_shrinkage_1_minus_c"]), 4),
            "delta_ruler_lite_drop": round(float(r["delta_ruler_lite_drop"]), 2),
        }
        for r in stratum_cliff
        if float(r["ppl_ratio"]) <= 1.25
    ]

    reference_available = {
        "all_perturbed": _evaluate_diagnostic_panel_20c(
            pert, diag_specs=ref_avail_specs, target_key="delta_downstream_drop_pp",
            primary_name="mchi_sym", include_two_axis=True,
        ),
        "all_perturbed_4mean": _evaluate_diagnostic_panel_20c(
            pert, diag_specs=ref_avail_specs, target_key="delta_downstream_4mean_drop_pp",
            primary_name="mchi_sym", include_two_axis=True,
        ),
        "prod_hf_only": _evaluate_diagnostic_panel_20c(
            prod_hf, diag_specs=ref_avail_specs, target_key="delta_downstream_drop_pp",
            primary_name="mchi_sym", include_two_axis=True,
        ),
        "prod_hf_only_4mean": _evaluate_diagnostic_panel_20c(
            prod_hf, diag_specs=ref_avail_specs, target_key="delta_downstream_4mean_drop_pp",
            primary_name="mchi_sym", include_two_axis=True,
        ),
        "ppl_blind_silent_zone_le_1p25x": _evaluate_diagnostic_panel_20c(
            stratum_ppl_blind, diag_specs=ref_avail_specs, target_key="delta_downstream_drop_pp",
            primary_name="mchi_sym", include_two_axis=True,
        ),
        "prod_hf_silent_le_1p25x": _evaluate_diagnostic_panel_20c(
            stratum_prod_hf_silent, diag_specs=ref_avail_specs, target_key="delta_downstream_drop_pp",
            primary_name="mchi_sym", include_two_axis=True,
        ),
        "near_baseline_silent_zone": _evaluate_diagnostic_panel_20c(
            stratum_near_baseline, diag_specs=ref_avail_specs, target_key="delta_downstream_drop_pp",
            primary_name="mchi_sym", include_two_axis=True,
        ),
        "cliff_zone_ge_10pp": _evaluate_diagnostic_panel_20c(
            stratum_cliff, diag_specs=ref_avail_specs, target_key="delta_downstream_drop_pp",
            primary_name="mchi_sym", include_two_axis=True, cliff_thresh_pp=None,
        ),
    }

    # Per-benchmark breakdown (GSM8K, ARC, Passkey-2K, MultiKey-3K) on all_perturbed & prod_hf_only
    bench_targets = (
        ("gsm8k", "delta_gsm8k_drop_pp"),
        ("arc", "delta_arc_drop_pp"),
        ("passkey_2k", "delta_passkey_2k_drop_pp"),
        ("multikey_3k", "delta_multikey_3k_drop_pp"),
    )
    per_benchmark = {
        "all_perturbed": {
            bname: _evaluate_diagnostic_panel_20c(
                pert, diag_specs=ref_avail_specs, target_key=tkey,
                primary_name="mchi_sym", include_two_axis=True,
            )
            for bname, tkey in bench_targets
        },
        "prod_hf_only": {
            bname: _evaluate_diagnostic_panel_20c(
                prod_hf, diag_specs=ref_avail_specs, target_key=tkey,
                primary_name="mchi_sym", include_two_axis=True,
            )
            for bname, tkey in bench_targets
        },
    }

    # Reference-Free Cross-Model Ranking
    rf_rows = [
        {**r, "neg_log_wt2_ppl": -float(r["log_wt2_ppl"])}
        for r in valid
        if all(k in r for k in ("mchi_v2", "mchi_sym", "mchi_det", "ruler_lite_score_100", "log_wt2_ppl", "heldout_downstream_mean"))
    ]
    rf_prod_and_parents = [
        r for r in rf_rows if r.get("checkpoint_source") in ("parent_bf16", "hf_prod_child")
    ]
    rf_parents_only = [r for r in rf_rows if r.get("regime") == "bf16_intact"]
    reference_free_cross_model = {
        "note": (
            "B2 (Token-KLD), B3 (Top-1 Flip), B4 (Margin Shrinkage), and Two-Axis (sym+KLD) are N/A "
            "in the reference-free cross-model setting because they require a matched-tokenizer BF16 parent."
        ),
        "unavailable_baselines": ["b2_token_kld", "b3_top1_flip", "b4_margin_shrinkage_1mc", "two_axis_sym_kld"],
        "all_checkpoints_pooled": _evaluate_diagnostic_panel_20c(
            rf_rows, diag_specs=ref_free_specs, target_key="heldout_downstream_mean",
            primary_name="mchi_sym", include_two_axis=False, cliff_thresh_pp=None,
        ),
        "all_checkpoints_pooled_4mean": _evaluate_diagnostic_panel_20c(
            rf_rows, diag_specs=ref_free_specs, target_key="heldout_downstream_4mean",
            primary_name="mchi_sym", include_two_axis=False, cliff_thresh_pp=None,
        ),
        "prod_hf_and_parents_pooled": _evaluate_diagnostic_panel_20c(
            rf_prod_and_parents, diag_specs=ref_free_specs, target_key="heldout_downstream_mean",
            primary_name="mchi_sym", include_two_axis=False, cliff_thresh_pp=None,
        ),
        "bf16_parents_only": _evaluate_diagnostic_panel_20c(
            rf_parents_only, diag_specs=ref_free_specs, target_key="heldout_downstream_mean",
            primary_name="mchi_sym", include_two_axis=False, cliff_thresh_pp=None,
        ),
    }

    # Per-family correlations
    per_family_corr: dict[str, Any] = {}
    for fk in sorted({str(r.get("family_key", r.get("model_key"))) for r in pert}):
        sub = [r for r in pert if str(r.get("family_key", r.get("model_key"))) == fk]
        per_family_corr[fk] = _evaluate_diagnostic_panel_20c(
            sub, diag_specs=ref_avail_specs, target_key="delta_downstream_drop_pp",
            primary_name="mchi_sym", include_two_axis=True,
        )

    # Within-Family Deployment Selection Regret (Top-1 & Top-3, unconstrained + memory-budgeted!)
    deployment_selection_regret = {
        "prod_hf_only_3mean": compute_within_family_deployment_regret(
            prod_hf, diag_specs=regret_specs, target_acc_key="heldout_downstream_mean",
            include_two_axis=True, min_candidates=2, memory_budget_ratio=None,
        ),
        "prod_hf_only_4mean": compute_within_family_deployment_regret(
            prod_hf, diag_specs=regret_specs, target_acc_key="heldout_downstream_4mean",
            include_two_axis=True, min_candidates=2, memory_budget_ratio=None,
        ),
        "prod_hf_memory_budget_le_60pct": compute_within_family_deployment_regret(
            prod_hf, diag_specs=regret_specs, target_acc_key="heldout_downstream_mean",
            include_two_axis=True, min_candidates=2, memory_budget_ratio=0.60,
        ),
        "all_perturbed_3mean": compute_within_family_deployment_regret(
            pert, diag_specs=regret_specs, target_acc_key="heldout_downstream_mean",
            include_two_axis=True, min_candidates=2, memory_budget_ratio=None,
        ),
    }

    def _mean_rt(key: str) -> float:
        vals = [float(r[key]) for r in valid if key in r and r[key] is not None]
        return round(float(np.mean(vals)), 2) if vals else 0.0

    runtime_summary = {
        "mchi_battery_mean_sec": _mean_rt("mchi_v2_elapsed_sec"),
        "wt2_b1_b2_b3_b4_shared_pass_mean_sec": _mean_rt("wt2_suite_elapsed_sec"),
        "ruler_lite_b5_mean_sec": _mean_rt("ruler_lite_elapsed_sec"),
        "heldout_3bench_mean_sec": _mean_rt("heldout_elapsed_sec"),
        "heldout_multikey_3k_mean_sec": _mean_rt("multikey_3k_elapsed_sec"),
    }

    return {
        "n_valid_checkpoints": len(valid),
        "n_error_checkpoints": len(records) - len(valid),
        "n_perturbed_checkpoints": len(pert),
        "n_prod_hf_children": len(prod_hf),
        "n_ppl_blind_silent_zone": len(stratum_ppl_blind),
        "n_cliff_zone": len(stratum_cliff),
        "silent_cliff_cases": silent_cliffs,
        "reference_available": reference_available,
        "per_benchmark": per_benchmark,
        "reference_free_cross_model": reference_free_cross_model,
        "per_family_breakdown": per_family_corr,
        "deployment_selection_regret": deployment_selection_regret,
        "runtime_summary": runtime_summary,
    }


def render_summary_markdown_20c(summary: Mapping[str, Any]) -> str:
    st = summary["stratified_analysis"]
    ra = st["reference_available"]
    ra_all = ra["all_perturbed"]["diagnostics"]
    ra_hf = ra["prod_hf_only"]["diagnostics"]
    ra_sil = ra["ppl_blind_silent_zone_le_1p25x"]["diagnostics"]
    ra_cliff = ra["cliff_zone_ge_10pp"]["diagnostics"]
    pb_all = st["per_benchmark"]["all_perturbed"]
    rf_all = st["reference_free_cross_model"]["all_checkpoints_pooled"]["diagnostics"]
    reg_hf = st["deployment_selection_regret"]["prod_hf_only_3mean"]
    reg_mem = st["deployment_selection_regret"]["prod_hf_memory_budget_le_60pct"]
    rt = st["runtime_summary"]

    diag_order = (
        "mchi_v2",
        "mchi_sym",
        "mchi_det",
        "b1_wt2_ppl",
        "b2_token_kld",
        "b3_top1_flip",
        "b4_margin_shrinkage_1mc",
        "b4_margin_drop_dm",
        "b5_ruler_lite",
        "two_axis_sym_kld",
        "two_axis_rank",
    )

    def _fmt_rho(panel_diag: Mapping[str, Any], k: str) -> str:
        if k not in panel_diag:
            return "—"
        return f"{panel_diag[k]['spearman_rho']:+.3f}"

    def _fmt_auroc(panel_diag: Mapping[str, Any], k: str) -> str:
        if k not in panel_diag or panel_diag[k].get("auroc_cliff_10pp") is None:
            return "—"
        return f"{panel_diag[k]['auroc_cliff_10pp']:.3f}"

    lines = [
        "# Exp 20C-1 — Real Production HF Quantization & Pruning Zoo Tribunal",
        f"- Families: `{summary['families']}` | Valid checkpoints: `{st['n_valid_checkpoints']}` "
        f"(perturbed: `{st['n_perturbed_checkpoints']}`, real HF children: `{st['n_prod_hf_children']}`, errors: `{st['n_error_checkpoints']}`)",
        f"- Mean runtimes: `M-CHI battery={rt['mchi_battery_mean_sec']}s` | `WT2 B1–B4={rt['wt2_b1_b2_b3_b4_shared_pass_mean_sec']}s` | "
        f"`RULER-lite={rt['ruler_lite_b5_mean_sec']}s` | `HeldOut-3={rt['heldout_3bench_mean_sec']}s` | `MultiKey-3K={rt['heldout_multikey_3k_mean_sec']}s`",
        "",
        "## 1. Stratified Reference-Available Head-to-Head (Spearman ρ vs ΔDownstream-3Mean)",
        f"| Diagnostic | All Pert (n={st['n_perturbed_checkpoints']}) | Real HF Only (n={st['n_prod_hf_children']}) | "
        f"Silent PPL≤1.25x (n={st['n_ppl_blind_silent_zone']}) | Cliff ≥10pp (n={st['n_cliff_zone']}) | AUROC Cliff (All) | AUROC Cliff (HF) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for dkey in diag_order:
        lines.append(
            f"| `{dkey}` | `{_fmt_rho(ra_all, dkey)}` | `{_fmt_rho(ra_hf, dkey)}` | "
            f"`{_fmt_rho(ra_sil, dkey)}` | `{_fmt_rho(ra_cliff, dkey)}` | "
            f"`{_fmt_auroc(ra_all, dkey)}` | `{_fmt_auroc(ra_hf, dkey)}` |"
        )

    lines += [
        "",
        "## 2. Per-Benchmark Breakdown (All Perturbed, Spearman ρ vs ΔBenchmark)",
        "| Diagnostic | GSM8K | ARC | Passkey-2K | MultiKey-3K | 4-Mean |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    ra_4m = ra["all_perturbed_4mean"]["diagnostics"]
    for dkey in diag_order:
        lines.append(
            f"| `{dkey}` | `{_fmt_rho(pb_all['gsm8k']['diagnostics'], dkey)}` | "
            f"`{_fmt_rho(pb_all['arc']['diagnostics'], dkey)}` | "
            f"`{_fmt_rho(pb_all['passkey_2k']['diagnostics'], dkey)}` | "
            f"`{_fmt_rho(pb_all['multikey_3k']['diagnostics'], dkey)}` | "
            f"`{_fmt_rho(ra_4m, dkey)}` |"
        )

    lines += [
        "",
        f"## 3. Within-Family Deployment Selection Regret — Real Published HF Children "
        f"(n_fam={reg_hf['n_eligible_families']}, random Top-1 regret={reg_hf['random_baseline_mean_top1_regret_pp']}pp)",
        f"| Diagnostic | Mean Top-1 Regret (pp) | Mean Top-3 Regret (pp) | Top-1 Oracle Hit | Mem≤60% Top-1 Regret (n_fam={reg_mem['n_eligible_families']}) |",
        "|---|---:|---:|---:|---:|",
    ]
    for dkey in diag_order:
        r_h = reg_hf["aggregate_by_diagnostic"].get(dkey, {})
        r_m = reg_mem["aggregate_by_diagnostic"].get(dkey, {})
        t1 = f"{r_h['mean_top1_regret_pp']:.2f}" if r_h.get("mean_top1_regret_pp") is not None else "—"
        t3 = f"{r_h['mean_top3_regret_pp']:.2f}" if r_h.get("mean_top3_regret_pp") is not None else "—"
        hr = f"{100.0 * r_h['oracle_top1_hit_rate']:.0f}%" if r_h.get("oracle_top1_hit_rate") is not None else "—"
        tm = f"{r_m['mean_top1_regret_pp']:.2f}" if r_m.get("mean_top1_regret_pp") is not None else "—"
        lines.append(f"| `{dkey}` | `{t1}` | `{t3}` | `{hr}` | `{tm}` |")

    lines += [
        "",
        f"## 4. Reference-Free Cross-Model Ranking (n={st['reference_free_cross_model']['all_checkpoints_pooled']['n_checkpoints']})",
        "| Diagnostic | All Checkpoints Pooled (ρ vs 3-Mean) | All Checkpoints Pooled (ρ vs 4-Mean) | Ref-Free? |",
        "|---|---:|---:|:---:|",
    ]
    rf_4m = st["reference_free_cross_model"]["all_checkpoints_pooled_4mean"]["diagnostics"]
    for dkey in ("mchi_v2", "mchi_sym", "mchi_det", "b5_ruler_lite", "b1_neg_log_wt2_ppl"):
        lines.append(f"| `{dkey}` | `{_fmt_rho(rf_all, dkey)}` | `{_fmt_rho(rf_4m, dkey)}` | YES |")
    for dkey in ("b2_token_kld", "b3_top1_flip", "b4_margin_shrinkage_1mc", "two_axis_sym_kld"):
        lines.append(f"| `{dkey}` | `N/A (matched parent required)` | `N/A` | NO |")

    if summary.get("stability_5seed"):
        sb = summary["stability_5seed"]
        lines += ["", f"## 5. 5-Seed Stability Check ({sb['anchor_family']})"]
        for lbl, rec in sb["records"].items():
            lines.append(
                f"- `{lbl}`: `mchi_v2={rec['mchi_v2_mean']:.2f}±{rec['mchi_v2_sd']:.3f}` | "
                f"`mchi_sym={rec['mchi_sym_mean']:.2f}±{rec['mchi_sym_sd']:.3f}` | "
                f"`mchi_det={rec['mchi_det_mean']:.2f}±{rec['mchi_det_sd']:.3f}` (runtime=`{rec['mean_elapsed_sec']:.1f}s`)"
            )
        for sk in ("mchi_v2", "mchi_sym", "mchi_det"):
            ps = sb["paired_summary"][sk]
            lines.append(
                f"- Paired Δ`{sk}`: `{ps['paired_delta_mean']:+.2f} ± {ps['paired_delta_sd']:.3f}` | "
                f"both_arms_SD<1.0=`{ps['both_arms_sd_lt_1_0']}` | gates=`{ps['gates_per_seed']}`"
            )
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Checkpoint Evaluation & Orchestration
# ---------------------------------------------------------------------------

def _assert_finite_record(rec: Mapping[str, Any]) -> None:
    """Guard against silent NaN/Inf propagation from broken extreme low-bit checkpoints."""
    check_keys = (
        "mchi_v2",
        "mchi_sym",
        "mchi_det",
        "wt2_ppl",
        "token_kld",
        "top1_flip_rate",
        "margin_slope_c",
        "ruler_lite_score_100",
        "heldout_passkey_2k_acc",
        "heldout_gsm8k_acc",
        "heldout_arc_acc",
        "heldout_multikey_passkey_3k_acc",
        "heldout_downstream_mean",
        "heldout_downstream_4mean",
    )
    for k in check_keys:
        val = rec.get(k)
        if val is None or not math.isfinite(float(val)):
            raise ValueError(f"Non-finite diagnostic value for {k}: {val}")


def _evaluate_zoo_checkpoint(
    model: nn.Module,
    tokenizer: Any,
    *,
    family_key: str,
    tag: str,
    checkpoint_source: str,
    quant_method: str,
    repo_id: str,
    parent_repo_id: str,
    arch_family: str,
    ref_cache: Mapping[str, Any],
    corpora: Mapping[str, Any],
    parent_rec: Mapping[str, Any] | None,
    device: torch.device,
    n_pk: int,
    n_mk3k: int,
    dry: bool,
) -> dict[str, Any]:
    t0 = time.time()
    param_memory_mb = compute_param_memory_mb(model)
    n_params = count_model_params(model)

    mchi_out = run_mchi_v2_battery(
        model,
        tokenizer,
        device=device,
        audit_seed=20261230,
        lags=(8, 16) if dry else (16, 64, 256, 512, 2048),
        n_seqs_per_lag=2 if dry else 8,
        n_items_per_probe=4 if dry else 64,
        n_rollouts_p4=4 if dry else 32,
        batch_size=2 if dry else 16,
    )
    scores3 = compute_all_mchi_scores(
        mchi_out["induction_lag_margin"],
        mchi_out["multihop_pointer_chasing"],
        mchi_out["trace_termination_integrity"],
    )
    wt2_out = eval_wt2_diagnostic_suite(model, ref_cache, device=device)
    ruler_out = eval_ruler_lite(model, tokenizer, device=device, seed=20262020, dry=dry)
    gt_out = eval_heldout_ground_truth(model, tokenizer, corpora, device=device, n_pk=n_pk, dry=dry)
    mk3k_out = eval_heldout_multikey_passkey_3k(
        model, tokenizer, corpora, device=device, n_items=n_mk3k, seed=20263033, dry=dry
    )

    pk2k_acc = float(gt_out["heldout_passkey_2k_acc"])
    gsm_acc = float(gt_out["heldout_gsm8k_acc"])
    arc_acc = float(gt_out["heldout_arc_acc"])
    mk3k_acc = float(mk3k_out["heldout_multikey_passkey_3k_acc"])
    downstream_3mean = float(gt_out["heldout_downstream_mean"])
    downstream_4mean = float((pk2k_acc + gsm_acc + arc_acc + mk3k_acc) / 4.0)

    rec: dict[str, Any] = {
        "family_key": family_key,
        "model_key": family_key,
        "tag": tag,
        "regime": tag,
        "checkpoint_source": checkpoint_source,
        "is_real_hf_child": bool(checkpoint_source == "hf_prod_child"),
        "quant_method": quant_method,
        "repo_id": repo_id,
        "parent_repo_id": parent_repo_id,
        "arch_family": arch_family,
        "param_memory_mb": float(param_memory_mb),
        "n_params": int(n_params),
        # Three Circuit Scores (single battery pass, zero extra forward passes)
        "mchi_v2": float(scores3["mchi_v2"]),
        "mchi_sym": float(scores3["mchi_sym"]),
        "mchi_det": float(scores3["mchi_det"]),
        "chi_v2": float(mchi_out["chi_v2_100"]),
        "mchi_c1_sym": float(scores3["c1_sym"]),
        "mchi_c2_sym": float(scores3["c2_sym"]),
        "mchi_c4_sym": float(scores3["c4_sym"]),
        "mchi_c4_det": float(scores3["c4_det"]),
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
        # Held-Out Ground Truth (3 Exp 20B benchmarks + 4th MultiKey-3K)
        "n_passkey": int(gt_out["n_passkey"]),
        "n_gsm8k": int(gt_out["n_gsm8k"]),
        "n_arc": int(gt_out["n_arc"]),
        "n_multikey_3k": int(mk3k_out["n_multikey_3k"]),
        "heldout_passkey_2k_acc": pk2k_acc,
        "heldout_gsm8k_acc": gsm_acc,
        "heldout_arc_acc": arc_acc,
        "heldout_multikey_passkey_3k_acc": mk3k_acc,
        "heldout_multikey_passkey_3k_distractor_rate": float(
            mk3k_out["heldout_multikey_passkey_3k_distractor_rate"]
        ),
        "heldout_downstream_mean": downstream_3mean,
        "heldout_downstream_4mean": downstream_4mean,
        "heldout_elapsed_sec": float(gt_out["elapsed_sec"]),
        "multikey_3k_elapsed_sec": float(mk3k_out["elapsed_sec"]),
        "total_elapsed_sec": round(time.time() - t0, 2),
    }

    ref_r = rec if parent_rec is None else parent_rec
    ref_mem = max(float(ref_r.get("param_memory_mb", param_memory_mb)), 1e-6)
    rec["memory_ratio_vs_parent"] = round(float(param_memory_mb / ref_mem), 4)
    rec["delta_mchi_v2_drop"] = float(ref_r["mchi_v2"] - rec["mchi_v2"])
    rec["delta_mchi_sym_drop"] = float(ref_r["mchi_sym"] - rec["mchi_sym"])
    rec["delta_mchi_det_drop"] = float(ref_r["mchi_det"] - rec["mchi_det"])
    rec["delta_ruler_lite_drop"] = float(ref_r["ruler_lite_score_100"] - rec["ruler_lite_score_100"])
    rec["delta_downstream_drop_pp"] = float(100.0 * (ref_r["heldout_downstream_mean"] - rec["heldout_downstream_mean"]))
    rec["delta_downstream_4mean_drop_pp"] = float(
        100.0 * (ref_r["heldout_downstream_4mean"] - rec["heldout_downstream_4mean"])
    )
    rec["delta_gsm8k_drop_pp"] = float(100.0 * (ref_r["heldout_gsm8k_acc"] - rec["heldout_gsm8k_acc"]))
    rec["delta_arc_drop_pp"] = float(100.0 * (ref_r["heldout_arc_acc"] - rec["heldout_arc_acc"]))
    rec["delta_passkey_2k_drop_pp"] = float(
        100.0 * (ref_r["heldout_passkey_2k_acc"] - rec["heldout_passkey_2k_acc"])
    )
    rec["delta_multikey_3k_drop_pp"] = float(
        100.0 * (ref_r["heldout_multikey_passkey_3k_acc"] - rec["heldout_multikey_passkey_3k_acc"])
    )
    rec["mchi_v2_gate"] = _gate_from_drop(rec["delta_mchi_v2_drop"])
    rec["mchi_sym_gate"] = _gate_from_drop(rec["delta_mchi_sym_drop"])
    rec["mchi_det_gate"] = _gate_from_drop(rec["delta_mchi_det_drop"])
    _assert_finite_record(rec)
    return rec


def _make_error_record(
    *,
    family_key: str,
    tag: str,
    checkpoint_source: str,
    quant_method: str,
    repo_id: str,
    parent_repo_id: str,
    arch_family: str,
    exc: Exception,
    phase: str,
) -> dict[str, Any]:
    return {
        "family_key": family_key,
        "model_key": family_key,
        "tag": tag,
        "regime": tag,
        "checkpoint_source": checkpoint_source,
        "is_real_hf_child": bool(checkpoint_source == "hf_prod_child"),
        "quant_method": quant_method,
        "repo_id": repo_id,
        "parent_repo_id": parent_repo_id,
        "arch_family": arch_family,
        "error_phase": phase,
        "error": f"{type(exc).__name__}: {exc}",
    }


def _log_checkpoint_line(rec: Mapping[str, Any]) -> None:
    print(
        f"  [{rec['family_key']:20s} | {rec['tag']:20s}] "
        f"v2={rec['mchi_v2']:5.1f} sym={rec['mchi_sym']:5.1f} det={rec['mchi_det']:5.1f} "
        f"(Δsym={-rec['delta_mchi_sym_drop']:+5.1f} {rec['mchi_sym_gate']:6s}) | "
        f"PPL={rec['wt2_ppl']:6.2f} ({rec['ppl_ratio']:.2f}x) KLD={rec['token_kld']:.4f} "
        f"Mem={rec['param_memory_mb']/1000.0:.2f}GB ({rec['memory_ratio_vs_parent']:.2f}x) | "
        f"Down3={100*rec['heldout_downstream_mean']:5.1f}% MK3K={100*rec['heldout_multikey_passkey_3k_acc']:5.1f}% "
        f"(Δ3={-rec['delta_downstream_drop_pp']:+5.1f}pp) [{rec['total_elapsed_sec']:.0f}s]",
        flush=True,
    )


def _build_dry_families() -> dict[str, dict[str, Any]]:
    return {
        "dry_family_a": {
            "parent_repo": "dry://family_a_parent",
            "arch_family": "dry_arch_a",
            "hf_children": [
                {"tag": "dry_hf_fp8", "repo_id": "dry://family_a_fp8", "method": "FP8_Dynamic"},
                {"tag": "dry_hf_w4", "repo_id": "dry://family_a_w4", "method": "GPTQ_W4A16"},
                {"tag": "dry_hf_w2", "repo_id": "dry://family_a_w2", "method": "AutoRound_INT2"},
            ],
            "inplace_regimes": ("kivi_kv_q2", "shortgpt_25"),
            "bnb_regimes": (),
        },
        "dry_family_b": {
            "parent_repo": "dry://family_b_parent",
            "arch_family": "dry_arch_b",
            "hf_children": [
                {"tag": "dry_hf_fp8", "repo_id": "dry://family_b_fp8", "method": "FP8_Dynamic"},
                {"tag": "dry_hf_w4", "repo_id": "dry://family_b_w4", "method": "AWQ_W4A16"},
                {"tag": "dry_hf_w2", "repo_id": "dry://family_b_w2", "method": "LaCo_Pruned"},
            ],
            "inplace_regimes": ("kivi_kv_q2",),
            "bnb_regimes": (),
        },
    }


def run_exp20c_production_zoo(
    out_dir: Path,
    *,
    families: Sequence[str],
    n_gsm: int,
    n_arc: int,
    n_pk: int,
    n_mk3k: int,
    device: torch.device,
    compute_dtype: torch.dtype,
    s3_sync_prefix: str | None,
    stability_family: str,
    skip_stability: bool,
    resume: bool,
    prune_hf_cache: bool,
    dry: bool,
    hf_child_loader: Callable[[str, torch.device], nn.Module] | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    if dry:
        fam_registry = _build_dry_families()
        families_to_run = list(fam_registry.keys())
        stab_fam_eff = families_to_run[0]
    else:
        fam_registry = ZOO_FAMILIES
        families_to_run = list(families)
        for fk in families_to_run:
            if fk not in fam_registry:
                raise ValueError(f"Unknown zoo family '{fk}'. Valid: {sorted(fam_registry.keys())}")
        stab_fam_eff = stability_family if stability_family in fam_registry else families_to_run[0]

    n_gsm_eff = min(4, int(n_gsm)) if dry else int(n_gsm)
    n_arc_eff = min(4, int(n_arc)) if dry else int(n_arc)
    n_pk_eff = min(2, int(n_pk)) if dry else int(n_pk)
    n_mk3k_eff = min(2, int(n_mk3k)) if dry else int(n_mk3k)

    all_records: list[dict[str, Any]] = []
    stability_out: dict[str, Any] | None = None

    for f_idx, fkey in enumerate(families_to_run):
        fspec = fam_registry[fkey]
        parent_repo = str(fspec["parent_repo"])
        arch_family = str(fspec["arch_family"])
        hf_children: list[dict[str, Any]] = list(fspec["hf_children"])
        inplace_regimes: list[str] = list(fspec["inplace_regimes"])
        bnb_regimes: list[str] = list(fspec["bnb_regimes"])

        print(
            f"\n================ [Exp 20C-1] Family: {fkey} ({parent_repo}) "
            f"[HF={len(hf_children)}, InPlace={len(inplace_regimes)}, BnB={len(bnb_regimes)}] ================",
            flush=True,
        )

        # Determine if ALL checkpoints for this family are already cached on disk under --resume
        expected_tags = (
            ["bf16_intact"]
            + inplace_regimes
            + bnb_regimes
            + [str(c["tag"]) for c in hf_children]
        )
        all_cached = resume and all((out_dir / f"ckpt_{fkey}__{tg}.json").exists() for tg in expected_tags)
        if all_cached:
            for tg in expected_tags:
                ckpt_path = out_dir / f"ckpt_{fkey}__{tg}.json"
                rec = json.loads(ckpt_path.read_text())
                all_records.append(rec)
                print(f"  [RESUME] Loaded {ckpt_path.name}", flush=True)
            continue

        # Load parent model + parent tokenizer (ALWAYS tokenize every child with parent's AutoTokenizer!)
        try:
            if dry:
                parent_model, tok = make_dry_model(device, seed=20261 + f_idx * 31)
            else:
                from transformers import AutoModelForCausalLM, AutoTokenizer

                tok = AutoTokenizer.from_pretrained(parent_repo)
                parent_model = AutoModelForCausalLM.from_pretrained(
                    parent_repo,
                    dtype=compute_dtype,
                    low_cpu_mem_usage=True,
                    device_map={"": device},
                ).eval()
        except Exception as exc:
            err_rec = _make_error_record(
                family_key=fkey,
                tag="bf16_intact",
                checkpoint_source="parent_bf16",
                quant_method="BF16_Parent",
                repo_id=parent_repo,
                parent_repo_id=parent_repo,
                arch_family=arch_family,
                exc=exc,
                phase="parent_load",
            )
            all_records.append(err_rec)
            atomic_write_json(out_dir / f"ckpt_{fkey}__bf16_intact.json", strip_non_json(err_rec))
            sync_dir_to_s3(out_dir, s3_sync_prefix)
            print(f"  [{fkey:20s} | bf16_intact         ] PARENT_LOAD_ERROR: {type(exc).__name__}: {exc}", flush=True)
            _cleanup()
            continue

        corpora = _load_exp20b_corpora(tok, n_gsm=n_gsm_eff, n_arc=n_arc_eff, dry=dry)
        need_shortgpt = any(r.startswith("shortgpt_") for r in inplace_regimes)
        shortgpt_order = (
            compute_shortgpt_layer_order(parent_model, tok, corpora["wt2_texts"], device=device)
            if need_shortgpt
            else None
        )
        ref_cache = build_wt2_reference_cache(
            parent_model,
            corpora["wt2_ids"],
            device=device,
            chunk_len=32 if dry else 512,
            n_chunks=2 if dry else 16,
        )
        print(
            f"  [Ref Cache] WT2 ref_ppl={ref_cache['ref_ppl']:.3f} across {ref_cache['n_tokens']} tokens "
            f"({ref_cache['cache_build_sec']}s)"
            + (f" | ShortGPT[:6]={shortgpt_order[:6]}" if shortgpt_order else ""),
            flush=True,
        )

        # --- Phase A: Parent BF16 + In-Place Regimes (while BF16 parent is resident on GPU) ---
        parent_rec: dict[str, Any] | None = None
        for reg in ["bf16_intact"] + inplace_regimes:
            ckpt_path = out_dir / f"ckpt_{fkey}__{reg}.json"
            ckpt_src = "parent_bf16" if reg == "bf16_intact" else "inplace_synth"
            q_method = "BF16_Parent" if reg == "bf16_intact" else reg.upper()
            if resume and ckpt_path.exists():
                rec = json.loads(ckpt_path.read_text())
                if reg == "bf16_intact" and not rec.get("error"):
                    parent_rec = rec
                all_records.append(rec)
                print(f"  [RESUME] Loaded {ckpt_path.name}", flush=True)
                continue

            try:
                with apply_exp20b_regime(parent_model, reg, shortgpt_order=shortgpt_order):
                    rec = _evaluate_zoo_checkpoint(
                        parent_model,
                        tok,
                        family_key=fkey,
                        tag=reg,
                        checkpoint_source=ckpt_src,
                        quant_method=q_method,
                        repo_id=parent_repo,
                        parent_repo_id=parent_repo,
                        arch_family=arch_family,
                        ref_cache=ref_cache,
                        corpora=corpora,
                        parent_rec=parent_rec,
                        device=device,
                        n_pk=n_pk_eff,
                        n_mk3k=n_mk3k_eff,
                        dry=dry,
                    )
                clean_rec = strip_non_json(rec)
            except Exception as exc:
                err_rec = _make_error_record(
                    family_key=fkey,
                    tag=reg,
                    checkpoint_source=ckpt_src,
                    quant_method=q_method,
                    repo_id=parent_repo,
                    parent_repo_id=parent_repo,
                    arch_family=arch_family,
                    exc=exc,
                    phase="eval",
                )
                all_records.append(err_rec)
                atomic_write_json(ckpt_path, strip_non_json(err_rec))
                sync_dir_to_s3(out_dir, s3_sync_prefix)
                print(f"  [{fkey:20s} | {reg:20s}] EVAL_ERROR: {type(exc).__name__}: {exc}", flush=True)
                _cleanup()
                continue

            if reg == "bf16_intact":
                parent_rec = rec
            all_records.append(rec)
            atomic_write_json(ckpt_path, clean_rec)
            sync_dir_to_s3(out_dir, s3_sync_prefix)
            _log_checkpoint_line(rec)

        # Keep a dry parent clone before deleting parent_model so dry HF children can be derived
        dry_parent_template = copy.deepcopy(parent_model) if dry else None

        # If this family is the stability anchor and not dry, run the BF16 half / full 5-seed check
        # BEFORE pruning parent_repo from disk so we never re-download 16 GB of parent weights!
        if not skip_stability and fkey == stab_fam_eff and stability_out is None and not dry:
            # Free parent_model VRAM after BF16 arm inside run_5seed_stability_all3 -> pass preloaded!
            # Wait: run_5seed_stability_all3 loads bnb_nf4 right after bf16_intact, so free parent_model
            # first if VRAM would otherwise be tight; parent weights are still hot on local EBS disk!
            del parent_model
            _cleanup()
            stability_out = run_5seed_stability_all3(
                out_dir,
                anchor_family=stab_fam_eff,
                device=device,
                compute_dtype=compute_dtype,
                s3_sync_prefix=s3_sync_prefix,
                resume=resume,
                dry=dry,
            )
        else:
            # Free BF16 parent from VRAM while keeping CPU ref_cache for B2/B3/B4 on children!
            del parent_model
            _cleanup()

        # --- Phase B: Separate-Load BitsAndBytes Quantized Regimes (from parent_repo) ---
        if not dry:
            for reg in bnb_regimes:
                ckpt_path = out_dir / f"ckpt_{fkey}__{reg}.json"
                q_method = reg.upper()
                if resume and ckpt_path.exists():
                    rec = json.loads(ckpt_path.read_text())
                    all_records.append(rec)
                    print(f"  [RESUME] Loaded {ckpt_path.name}", flush=True)
                    continue
                qmodel: nn.Module | None = None
                try:
                    qmodel = _load_separate_quant_model(
                        {"repo_id": parent_repo, "fp8_repo_id": None},
                        reg,
                        device=device,
                        compute_dtype=compute_dtype,
                    )
                    rec = _evaluate_zoo_checkpoint(
                        qmodel,
                        tok,
                        family_key=fkey,
                        tag=reg,
                        checkpoint_source="bnb_quant",
                        quant_method=q_method,
                        repo_id=parent_repo,
                        parent_repo_id=parent_repo,
                        arch_family=arch_family,
                        ref_cache=ref_cache,
                        corpora=corpora,
                        parent_rec=parent_rec,
                        device=device,
                        n_pk=n_pk_eff,
                        n_mk3k=n_mk3k_eff,
                        dry=dry,
                    )
                    clean_rec = strip_non_json(rec)
                except Exception as exc:
                    err_rec = _make_error_record(
                        family_key=fkey,
                        tag=reg,
                        checkpoint_source="bnb_quant",
                        quant_method=q_method,
                        repo_id=parent_repo,
                        parent_repo_id=parent_repo,
                        arch_family=arch_family,
                        exc=exc,
                        phase="load_or_eval",
                    )
                    all_records.append(err_rec)
                    atomic_write_json(ckpt_path, strip_non_json(err_rec))
                    sync_dir_to_s3(out_dir, s3_sync_prefix)
                    print(f"  [{fkey:20s} | {reg:20s}] BNB_ERROR: {type(exc).__name__}: {exc}", flush=True)
                    if qmodel is not None:
                        del qmodel
                    _cleanup()
                    continue

                all_records.append(rec)
                atomic_write_json(ckpt_path, clean_rec)
                sync_dir_to_s3(out_dir, s3_sync_prefix)
                _log_checkpoint_line(rec)
                del qmodel
                _cleanup()

        # Parent weights on disk are no longer needed once in-place + stability + BnB regimes are done!
        if prune_hf_cache and not dry:
            pinfo = prune_hf_repo_cache(parent_repo)
            if pinfo["removed"]:
                print(
                    f"  [Cache Prune] Removed parent {parent_repo} ({pinfo['freed_mb']:.1f} MB freed)",
                    flush=True,
                )

        # --- Phase C: Real Published HuggingFace Quantized / Pruned Children ---
        for c_idx, child_spec in enumerate(hf_children):
            tag = str(child_spec["tag"])
            child_repo = str(child_spec["repo_id"])
            method = str(child_spec["method"])
            ckpt_path = out_dir / f"ckpt_{fkey}__{tag}.json"
            if resume and ckpt_path.exists():
                rec = json.loads(ckpt_path.read_text())
                all_records.append(rec)
                print(f"  [RESUME] Loaded {ckpt_path.name}", flush=True)
                continue

            qmodel = None
            try:
                if hf_child_loader is not None:
                    qmodel = hf_child_loader(child_repo, device)
                elif dry:
                    assert dry_parent_template is not None
                    qmodel = _make_dry_hf_child(
                        dry_parent_template,
                        tag=tag,
                        seed=20269 + f_idx * 100 + c_idx * 13,
                    )
                else:
                    qmodel = _load_external_hf_child(child_repo, device=device)

                rec = _evaluate_zoo_checkpoint(
                    qmodel,
                    tok,
                    family_key=fkey,
                    tag=tag,
                    checkpoint_source="hf_prod_child",
                    quant_method=method,
                    repo_id=child_repo,
                    parent_repo_id=parent_repo,
                    arch_family=arch_family,
                    ref_cache=ref_cache,
                    corpora=corpora,
                    parent_rec=parent_rec,
                    device=device,
                    n_pk=n_pk_eff,
                    n_mk3k=n_mk3k_eff,
                    dry=dry,
                )
                clean_rec = strip_non_json(rec)
            except Exception as exc:
                err_rec = _make_error_record(
                    family_key=fkey,
                    tag=tag,
                    checkpoint_source="hf_prod_child",
                    quant_method=method,
                    repo_id=child_repo,
                    parent_repo_id=parent_repo,
                    arch_family=arch_family,
                    exc=exc,
                    phase="load_or_eval",
                )
                all_records.append(err_rec)
                atomic_write_json(ckpt_path, strip_non_json(err_rec))
                sync_dir_to_s3(out_dir, s3_sync_prefix)
                print(f"  [{fkey:20s} | {tag:20s}] HF_CHILD_ERROR: {type(exc).__name__}: {exc}", flush=True)
            else:
                all_records.append(rec)
                atomic_write_json(ckpt_path, clean_rec)
                sync_dir_to_s3(out_dir, s3_sync_prefix)
                _log_checkpoint_line(rec)
            finally:
                if qmodel is not None:
                    del qmodel
                _cleanup()
                if prune_hf_cache and not dry and child_repo != parent_repo:
                    cinfo = prune_hf_repo_cache(child_repo)
                    if cinfo["removed"]:
                        print(
                            f"  [Cache Prune] Removed child {child_repo} ({cinfo['freed_mb']:.1f} MB freed)",
                            flush=True,
                        )

        if dry_parent_template is not None:
            del dry_parent_template
        del ref_cache
        _cleanup()
        # Clean residual HF xet chunk cache between families so disk stays bounded
        if prune_hf_cache and not dry:
            prune_hf_repo_cache(parent_repo, also_prune_xet=True)

    # Run stability check if it hasn't run yet (e.g. dry mode, or anchor family was resumed/excluded)
    if not skip_stability and stability_out is None:
        stability_out = run_5seed_stability_all3(
            out_dir,
            anchor_family=stab_fam_eff,
            device=device,
            compute_dtype=compute_dtype,
            s3_sync_prefix=s3_sync_prefix,
            resume=resume,
            dry=dry,
        )
        if prune_hf_cache and not dry and stab_fam_eff in ZOO_FAMILIES:
            prune_hf_repo_cache(str(ZOO_FAMILIES[stab_fam_eff]["parent_repo"]), also_prune_xet=True)

    stratified = compute_stratified_analysis_20c(all_records)
    summary: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "experiment": "exp20c_production_zoo",
        "dry": bool(dry),
        "families": list(families_to_run),
        "eval_counts": {
            "n_gsm": n_gsm_eff,
            "n_arc": n_arc_eff,
            "n_pk": n_pk_eff,
            "n_mk3k": n_mk3k_eff,
        },
        "circuit_score_configs": {
            "mchi_v2": {"weights": [0.35, 0.35, 0.30], "margin_sigmoid_scale": 0.5},
            "mchi_sym": {"weights": [1 / 3, 1 / 3, 1 / 3], "phi_sym_div": 6.0, "uses_rep4": True},
            "mchi_det": {"weights": [1 / 3, 1 / 3, 1 / 3], "phi_sym_div": 6.0, "uses_rep4": False},
        },
        "stability_5seed": stability_out,
        "stratified_analysis": stratified,
        "records": all_records,
    }
    atomic_write_json(out_dir / "summary.json", strip_non_json(summary))
    (out_dir / "summary.md").write_text(render_summary_markdown_20c(summary))
    sync_dir_to_s3(out_dir, s3_sync_prefix)
    print(f"\n[Exp 20C-1 DONE] Saved summary.json & summary.md to {out_dir}", flush=True)
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Exp 20C-1 — Real Production HF Quantization & Pruning Zoo Evaluation"
    )
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--families", type=str, default=",".join(DEFAULT_FAMILIES))
    ap.add_argument("--n-gsm", type=int, default=128)
    ap.add_argument("--n-arc", type=int, default=128)
    ap.add_argument("--n-pk", type=int, default=32)
    ap.add_argument("--n-mk3k", type=int, default=32)
    ap.add_argument("--stability-family", type=str, default=DEFAULT_STABILITY_FAMILY)
    ap.add_argument("--skip-stability", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument(
        "--prune-hf-cache",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Prune each repo's HF hub cache right after evaluation (default: True; no-op in --dry)",
    )
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--dtype", type=str, default="bfloat16")
    ap.add_argument("--s3-sync-prefix", type=str, default=None)
    ap.add_argument("--dry", action="store_true")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    device = _resolve_device(args.device)
    compute_dtype = _resolve_dtype(args.dtype, device, bool(args.dry))
    families = [f.strip() for f in args.families.split(",") if f.strip()]

    run_exp20c_production_zoo(
        args.out_dir,
        families=families,
        n_gsm=int(args.n_gsm),
        n_arc=int(args.n_arc),
        n_pk=int(args.n_pk),
        n_mk3k=int(args.n_mk3k),
        device=device,
        compute_dtype=compute_dtype,
        s3_sync_prefix=args.s3_sync_prefix,
        stability_family=str(args.stability_family),
        skip_stability=bool(args.skip_stability),
        resume=bool(args.resume),
        prune_hf_cache=bool(args.prune_hf_cache),
        dry=bool(args.dry),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
