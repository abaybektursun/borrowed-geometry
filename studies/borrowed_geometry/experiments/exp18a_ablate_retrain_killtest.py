"""Exp 18A — Attack #1: Pre-Training Ablate Head -> Retrain Adapter Kill-Test.

Tests whether frozen LLM slices genuinely REQUIRE their pretrained English
induction / previous-token heads when linear adapters ``(W_in, W_out)`` are
trained FROM SCRATCH with those heads already ablated (differentiable fp32
pre-``o_proj`` zero or English-corpus-mean ablation).

Key invariants enforced:
  1. Uses ``studies.borrowed_geometry.lib.clean_adapter`` exclusively:
     - Deterministic ``init_seed`` on every candidate.
     - Strictly disjoint ``val_tag != test_tag`` (zero test-set selection leak).
     - Locked ``pre_readout_rmsnorm=False`` across all arms & candidates.
     - Symmetric candidate schedule across ALL arms including ``row_shuffle``.
  2. Pre-training ablation ladder (global layer indices ``(gL, h)``):
     - ``k0_intact``             : no heads ablated
     - ``k1_prev``               : top-1 English prev-token head in slice
     - ``k8_eng``                : top-4 English induction U top-4 prev-token (exact 8H)
     - ``kv_group_eng``          : ALL Q-heads in the GQA KV groups containing the
                                   top-1 interior prev-token + top-2 induction heads
     - ``tierB_eng_wipe``        : ALL slice heads with ind > 0.05 or prev > 0.10 (<= 50% cap)
     - ``tierB_english_mean``    : same heads as ``tierB_eng_wipe``, English-corpus mean
                                   ablation (0 task bits), run on ``c1a`` seed 42
     - ``rand_k8_d{0,1,2}``      : 3x layer+entropy-matched random draws (size |k8_eng|)
     - ``rand_kv_group_d{0,1,2}``: 3x KV-group-matched untouched random draws
     - ``rand_tierB_d{0,1,2}``   : 3x layer+entropy-matched random draws (size |tierB|)
     - ``row_shuffle``           : ``FrozenHFSlice(..., mode="row_shuffle")`` null
     - ``whackamole_tierB_plus_top16_recruited``: automatic 2nd-round retrain on ``c1a``
       seed 42 if ``tierB_eng_wipe`` achieves retained skill >= 0.50 (test_l64 < 0.55)
  3. Post-retrain surviving-head S-bar attention autopsy on EVERY non-RS arm
     with ``HeadAblationContext`` ACTIVE during probing and ``S`` strictly masked
     out before computing Spearman correlations and top recruited heads.
  4. 2nd-order post-hoc causal ablation on key retrained arms
     (``k0_intact``, ``k1_prev``, ``kv_group_eng``, ``tierB_eng_wipe``, ``rand_tierB_d0``)
     comparing top-4 surviving English heads vs top-4 newly task-recruited heads
     vs 3x layer+entropy-matched random draws in S-bar.
  5. SPOT-preemption resilience: atomic per-arm JSON saves, live ``progress.json``,
     full ``--resume`` skipping without reloading completed models/regimes.
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import inspect
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[3]
_STUDY_DIR = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor

from studies.borrowed_geometry.lib.backbones import (
    CALIBRATION_TEXTS,
    FrozenHFSlice,
    InputStatsMatcher,
    _SafetensorsCheckpoint,
    _build_4d_causal_mask,
    _extract_slice_config_meta,
    _get_layer_attention,
    _is_ssm_layer,
    _load_embed_tokens,
    _load_single_layer,
    _resolve_text_model_classes,
    evict_hf_model_cache,
)
from studies.borrowed_geometry.lib.clean_adapter import (
    CandidateSpec,
    HeadAblationContext,
    compute_corpus_head_means,
    default_clean_schedule,
    fit_adapter_clean,
)
from studies.borrowed_geometry.lib.exp17_schema import atomic_write_json
from studies.borrowed_geometry.lib.exp17a_physics import is_valid_json, strip_non_json
from studies.borrowed_geometry.lib.mechanistic import (
    _sample_layer_entropy_matched,
    probe_continuous_task_attention,
    probe_english_heads_streamed,
    probe_task_attention_alignment,
)
from studies.borrowed_geometry.lib.tasks import (
    AssociativeRecallTask,
    InContextLDSTask,
    InContextLinearRegressionTask,
    derive_seed,
)
from studies.borrowed_geometry.lib.transfer import LinearTransferModel, evaluate_lengths


# ---------------------------------------------------------------------------
# 1. Canonical Model, Task & Arm Specifications
# ---------------------------------------------------------------------------

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "llama31_8b": {
        "repo_id": "NousResearch/Meta-Llama-3.1-8B",
        "slice": (12, 17),
        "n_q": 32,
        "n_kv": 8,
        "probe_rel_path": "results/exp2_full/probes/llama_english_probe.json",
    },
    "qwen25_7b": {
        "repo_id": "Qwen/Qwen2.5-7B",
        "slice": (10, 15),
        "n_q": 28,
        "n_kv": 4,
        "probe_rel_path": "results/exp2_full/probes/qwen_english_probe.json",
    },
    "mistral_7b": {
        "repo_id": "mistralai/Mistral-7B-v0.1",
        "slice": (15, 20),
        "n_q": 32,
        "n_kv": 8,
        "probe_rel_path": "results/exp3_full/probes/mistral_english_probe.json",
    },
    "mistral_7b_l12_17": {
        "repo_id": "mistralai/Mistral-7B-v0.1",
        "slice": (12, 17),
        "n_q": 32,
        "n_kv": 8,
        "probe_rel_path": "results/exp3_full/probes/mistral_english_probe.json",
    },
    "pythia_410m": {
        "repo_id": "EleutherAI/pythia-410m-deduped",
        "slice": (4, 11),
        "n_q": 16,
        "n_kv": 16,
        "probe_rel_path": None,
    },
}

VALID_REGIMES: tuple[str, ...] = ("0mlp", "intact")
VALID_TASKS: tuple[str, ...] = ("c1a", "c2", "1a")

DTYPE_MAP: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}

BASE_ARM_ORDER: tuple[str, ...] = (
    "row_shuffle",
    "k0_intact",
    "k1_prev",
    "k8_eng",
    "kv_group_eng",
    "tierB_eng_wipe",
    "tierB_english_mean",
    "rand_k8_d0",
    "rand_k8_d1",
    "rand_k8_d2",
    "rand_kv_group_d0",
    "rand_kv_group_d1",
    "rand_kv_group_d2",
    "rand_tierB_d0",
    "rand_tierB_d1",
    "rand_tierB_d2",
)

STATS_MATCHER_SUBSUITE_ARMS: tuple[str, ...] = (
    "row_shuffle",
    "k0_intact",
    "k1_prev",
    "kv_group_eng",
    "tierB_eng_wipe",
    "rand_tierB_d0",
)

SECOND_ORDER_ARMS: frozenset[str] = frozenset(
    {
        "k0_intact",
        "k1_prev",
        "kv_group_eng",
        "tierB_eng_wipe",
        "rand_tierB_d0",
    }
)

WHACKAMOLE_ARM_NAME = "whackamole_tierB_plus_top16_recruited"


def make_task(task_key: str) -> tuple[Any, dict[str, Any]]:
    """Return ``(task_obj, task_meta)`` with explicit ``loss_kind`` guaranteed."""
    if task_key == "c1a":
        t = InContextLinearRegressionTask(d=8, noise_std=0.1)
        t.loss_kind = "mse"
        return t, {
            "task_key": "c1a",
            "loss_kind": "mse",
            "train_min_len": 4,
            "train_max_len": 16,
            "eval_lengths": (16, 32, 64),
            "probe_kind": "c1_linear",
            "probe_len": 32,
            "task_ind_key": "y_slot_raw_awcos",
            "task_bind_key": "y_to_x_bind",
        }
    if task_key == "c2":
        t = InContextLDSTask(d=6, rho=0.98)
        t.loss_kind = "mse"
        return t, {
            "task_key": "c2",
            "loss_kind": "mse",
            "train_min_len": 16,
            "train_max_len": 16,
            "eval_lengths": (16, 32, 64),
            "probe_kind": "c2_lds",
            "probe_len": 32,
            "task_ind_key": "shifted_raw_awcos",
            "task_bind_key": "trans_bind",
        }
    if task_key == "1a":
        t = AssociativeRecallTask(num_bits=8, unique_keys=True, direct_readout=False)
        # AssociativeRecallTask does not set .loss_kind in tasks.py; set explicitly so
        # fit_adapter_clean never falls back to "mse".
        t.loss_kind = "bce"
        return t, {
            "task_key": "1a",
            "loss_kind": "bce",
            "train_min_len": 2,
            "train_max_len": 8,
            "eval_lengths": (8, 20, 60),
            "probe_kind": "ar",
            "probe_len": 20,
            "task_ind_key": "task_val_retrieval",
            "task_bind_key": "task_key_bind",
        }
    raise ValueError(f"Unknown task_key {task_key!r}; expected one of {VALID_TASKS}")


# ---------------------------------------------------------------------------
# 2. Programmatic Head & GQA KV-Group Ablation Set Selection
# ---------------------------------------------------------------------------

def _validate_slice_probe(
    english_probe: Mapping[str, Any],
    slice_layers: Sequence[int],
    n_q: int,
) -> list[dict[str, Any]]:
    slice_set = {int(L) for L in slice_layers}
    slice_heads = [
        {
            "layer": int(h["layer"]),
            "head": int(h["head"]),
            "induction": float(h["induction"]),
            "prev_token": float(h["prev_token"]),
            "dup_token": float(h.get("dup_token", 0.0)),
            "entropy": float(h.get("entropy", 1.0)),
        }
        for h in english_probe["heads"]
        if int(h["layer"]) in slice_set
    ]
    expected = len(slice_set) * int(n_q)
    if len(slice_heads) != expected:
        raise ValueError(
            f"English probe has {len(slice_heads)} heads for slice layers {sorted(slice_set)}, "
            f"expected {expected} (n_layers={len(slice_set)}, n_q={n_q})"
        )
    return slice_heads


def select_kv_group_eng(
    slice_heads: Sequence[Mapping[str, Any]],
    slice_layers: Sequence[int],
    n_q: int,
    n_kv: int,
    *,
    top_n_prev_interior: int = 1,
    top_n_ind: int = 2,
) -> tuple[list[tuple[int, int]], list[tuple[int, int]], list[tuple[int, int]]]:
    """Programmatically select ALL Q-heads in the GQA KV groups containing the
    top-1 interior English prev-token head + top-2 English induction heads.

    Returns ``(heads_sorted, kv_groups_sorted, seed_heads)``.
    """
    if n_q <= 0 or n_kv <= 0 or n_q % n_kv != 0:
        raise ValueError(f"Invalid GQA geometry: n_q={n_q}, n_kv={n_kv}")
    g_size = n_q // n_kv
    max_layer = max(int(L) for L in slice_layers)
    interior = [h for h in slice_heads if int(h["layer"]) < max_layer]
    prev_pool = interior if interior else list(slice_heads)

    top_prev = sorted(
        prev_pool, key=lambda h: (-float(h["prev_token"]), int(h["layer"]), int(h["head"]))
    )[:top_n_prev_interior]
    top_ind = sorted(
        slice_heads, key=lambda h: (-float(h["induction"]), int(h["layer"]), int(h["head"]))
    )[:top_n_ind]

    seed_heads = [(int(h["layer"]), int(h["head"])) for h in (*top_prev, *top_ind)]
    kv_groups = sorted({(gL, h // g_size) for gL, h in seed_heads})
    heads = sorted(
        {
            (gL, kv * g_size + j)
            for gL, kv in kv_groups
            for j in range(g_size)
        }
    )
    return heads, kv_groups, seed_heads


def sample_kv_group_matched_random(
    target_kv_groups: Sequence[tuple[int, int]],
    slice_layers: Sequence[int],
    n_q: int,
    n_kv: int,
    *,
    rng: random.Random,
    allow_cross_layer_fallback: bool = False,
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Select the exact same number of random UNTOUCHED KV groups in the exact same layers.

    Returns ``(heads_sorted, chosen_kv_groups_sorted)``.
    Fails loudly if a layer does not have enough untouched KV groups (unless
    ``allow_cross_layer_fallback=True``).
    """
    if n_q <= 0 or n_kv <= 0 or n_q % n_kv != 0:
        raise ValueError(f"Invalid GQA geometry: n_q={n_q}, n_kv={n_kv}")
    g_size = n_q // n_kv
    excluded = {(int(gL), int(kv)) for gL, kv in target_kv_groups}
    counts_by_layer: dict[int, int] = {}
    for gL, _ in excluded:
        counts_by_layer[gL] = counts_by_layer.get(gL, 0) + 1

    chosen_kv: set[tuple[int, int]] = set()
    deficit = 0
    for gL in sorted(counts_by_layer.keys()):
        need = counts_by_layer[gL]
        untouched = [kv for kv in range(n_kv) if (gL, kv) not in excluded and (gL, kv) not in chosen_kv]
        if len(untouched) >= need:
            picks = rng.sample(untouched, need)
            for kv in picks:
                chosen_kv.add((gL, kv))
        elif allow_cross_layer_fallback:
            for kv in untouched:
                chosen_kv.add((gL, kv))
            deficit += need - len(untouched)
        else:
            raise ValueError(
                f"Layer {gL} has only {len(untouched)} untouched KV groups (n_kv={n_kv}), "
                f"cannot sample {need} disjoint KV groups without overlap."
            )

    if deficit > 0:
        pool = [
            (int(L), kv)
            for L in slice_layers
            for kv in range(n_kv)
            if (int(L), kv) not in excluded and (int(L), kv) not in chosen_kv
        ]
        if len(pool) < deficit:
            raise ValueError(f"Not enough untouched KV groups across slice for deficit={deficit}")
        for item in rng.sample(pool, deficit):
            chosen_kv.add(item)

    chosen_sorted = sorted(chosen_kv)
    heads = sorted(
        {
            (gL, kv * g_size + j)
            for gL, kv in chosen_sorted
            for j in range(g_size)
        }
    )
    return heads, chosen_sorted


def build_ablation_sets(
    english_probe: Mapping[str, Any],
    slice_layers: Sequence[int],
    n_q: int,
    n_kv: int,
    *,
    model_key: str = "model",
) -> dict[str, dict[str, Any]]:
    """Construct all pre-training ablation head sets deterministically from ``english_probe``."""
    slice_heads = _validate_slice_probe(english_probe, slice_layers, n_q)
    n_slice = len(slice_heads)

    # k0_intact
    sets: dict[str, dict[str, Any]] = {
        "k0_intact": {"heads": [], "mode": "zero", "meta": {"description": "intact baseline"}},
    }

    # k1_prev: top-1 English prev_token head in slice
    top1_prev = sorted(
        slice_heads, key=lambda h: (-h["prev_token"], h["layer"], h["head"])
    )[0]
    k1_heads = [(top1_prev["layer"], top1_prev["head"])]
    sets["k1_prev"] = {
        "heads": k1_heads,
        "mode": "zero",
        "meta": {"top1_prev_score": top1_prev["prev_token"]},
    }

    # k8_eng: union of top-4 induction + top-4 prev_token, padded cleanly to exact 8
    top4_ind = sorted(slice_heads, key=lambda h: (-h["induction"], h["layer"], h["head"]))[:4]
    top4_prev = sorted(slice_heads, key=lambda h: (-h["prev_token"], h["layer"], h["head"]))[:4]
    k8_map: dict[tuple[int, int], dict[str, Any]] = {}
    for h in (*top4_ind, *top4_prev):
        k8_map[(h["layer"], h["head"])] = h
    target_k8 = min(8, n_slice)
    if len(k8_map) < target_k8:
        for h in sorted(
            slice_heads,
            key=lambda x: (-max(x["induction"], x["prev_token"]), x["layer"], x["head"]),
        ):
            k8_map.setdefault((h["layer"], h["head"]), h)
            if len(k8_map) == target_k8:
                break
    k8_objs = sorted(k8_map.values(), key=lambda h: (h["layer"], h["head"]))
    k8_heads = [(h["layer"], h["head"]) for h in k8_objs]
    sets["k8_eng"] = {
        "heads": k8_heads,
        "mode": "zero",
        "meta": {"n_heads": len(k8_heads)},
    }

    # kv_group_eng
    kv_heads, kv_groups, kv_seeds = select_kv_group_eng(
        slice_heads, slice_layers, n_q, n_kv, top_n_prev_interior=1, top_n_ind=2
    )
    sets["kv_group_eng"] = {
        "heads": kv_heads,
        "mode": "zero",
        "meta": {
            "kv_groups": [[gL, kv] for gL, kv in kv_groups],
            "seed_heads": [[gL, h] for gL, h in kv_seeds],
            "n_kv_groups": len(kv_groups),
            "n_heads": len(kv_heads),
        },
    }

    # tierB_eng_wipe: ALL slice heads with induction > 0.05 OR prev_token > 0.10 (<= 50% cap)
    tierB_raw = [h for h in slice_heads if h["induction"] > 0.05 or h["prev_token"] > 0.10]
    max_tierB = max(1, n_slice // 2)
    if len(tierB_raw) > max_tierB:
        tierB_raw = sorted(
            tierB_raw,
            key=lambda h: (-max(h["induction"] / 0.05, h["prev_token"] / 0.10), h["layer"], h["head"]),
        )[:max_tierB]
    if not tierB_raw:
        # Degenerate fallback (only possible on uncalibrated random toy probes)
        tierB_raw = list(k8_objs)
    tierB_objs = sorted(tierB_raw, key=lambda h: (h["layer"], h["head"]))
    tierB_heads = [(h["layer"], h["head"]) for h in tierB_objs]
    sets["tierB_eng_wipe"] = {
        "heads": tierB_heads,
        "mode": "zero",
        "meta": {"n_heads": len(tierB_heads), "frac_slice": len(tierB_heads) / float(n_slice)},
    }
    sets["tierB_english_mean"] = {
        "heads": list(tierB_heads),
        "mode": "mean",
        "meta": {
            "n_heads": len(tierB_heads),
            "frac_slice": len(tierB_heads) / float(n_slice),
            "mean_source": "CALIBRATION_TEXTS_only_zero_task_bits",
        },
    }

    # 3x layer+entropy-matched random draws for k8_eng
    k8_excl = set(k8_heads) | set(tierB_heads)
    for d_idx in range(3):
        rng = random.Random(derive_seed(f"exp18a::rand_k8::{model_key}::{d_idx}"))
        picked = _sample_layer_entropy_matched(k8_objs, slice_heads, k8_excl, rng)
        picked_heads = sorted((int(h["layer"]), int(h["head"])) for h in picked)
        sets[f"rand_k8_d{d_idx}"] = {
            "heads": picked_heads,
            "mode": "zero",
            "meta": {"draw": d_idx, "n_heads": len(picked_heads)},
        }

    # 3x KV-group-matched untouched random draws
    for d_idx in range(3):
        rng = random.Random(derive_seed(f"exp18a::rand_kv_group::{model_key}::{d_idx}"))
        r_heads, r_kv = sample_kv_group_matched_random(
            kv_groups, slice_layers, n_q, n_kv, rng=rng, allow_cross_layer_fallback=False
        )
        sets[f"rand_kv_group_d{d_idx}"] = {
            "heads": r_heads,
            "mode": "zero",
            "meta": {
                "draw": d_idx,
                "kv_groups": [[gL, kv] for gL, kv in r_kv],
                "n_kv_groups": len(r_kv),
                "n_heads": len(r_heads),
            },
        }

    # 3x layer+entropy-matched random draws for tierB_eng_wipe
    tierB_excl = set(tierB_heads)
    for d_idx in range(3):
        rng = random.Random(derive_seed(f"exp18a::rand_tierB::{model_key}::{d_idx}"))
        picked = _sample_layer_entropy_matched(tierB_objs, slice_heads, tierB_excl, rng)
        picked_heads = sorted((int(h["layer"]), int(h["head"])) for h in picked)
        sets[f"rand_tierB_d{d_idx}"] = {
            "heads": picked_heads,
            "mode": "zero",
            "meta": {"draw": d_idx, "n_heads": len(picked_heads)},
        }

    # row_shuffle placeholder
    sets["row_shuffle"] = {
        "heads": [],
        "mode": "row_shuffle",
        "meta": {"description": "FrozenHFSlice mode=row_shuffle null"},
    }
    return sets


# ---------------------------------------------------------------------------
# 3. Surviving-Head (S-bar) Masked Attention Autopsy & 2nd-Order Ablation
# ---------------------------------------------------------------------------

def _safe_spearman(x: Sequence[float], y: Sequence[float]) -> dict[str, Any]:
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if xa.size < 3 or np.std(xa) < 1e-12 or np.std(ya) < 1e-12:
        return {"rho": 0.0, "p_value": 1.0, "n": int(xa.size), "degenerate": True}
    from scipy.stats import spearmanr

    res = spearmanr(xa, ya)
    rho = float(res.statistic)
    pval = float(res.pvalue)
    if not (math.isfinite(rho) and math.isfinite(pval)):
        return {"rho": 0.0, "p_value": 1.0, "n": int(xa.size), "degenerate": True}
    return {"rho": rho, "p_value": pval, "n": int(xa.size), "degenerate": False}


def compute_surviving_head_autopsy(
    probe_rows: Sequence[Mapping[str, Any]],
    ablated_heads: Sequence[tuple[int, int]],
    *,
    task_key: str,
    n_q: int,
    n_kv: int,
) -> dict[str, Any]:
    """Strictly filter out ``ablated_heads`` (S) BEFORE computing surviving-head S-bar
    Spearman alignment and top-recruited task heads.
    """
    if n_q <= 0 or n_kv <= 0 or n_q % n_kv != 0:
        raise ValueError(f"Invalid GQA geometry: n_q={n_q}, n_kv={n_kv}")
    g_size = n_q // n_kv

    if task_key == "c1a":
        task_ind_key, task_bind_key = "y_slot_raw_awcos", "y_to_x_bind"
        dot_sp_key = "y_slot_dot_spearman"
    elif task_key == "c2":
        task_ind_key, task_bind_key = "shifted_raw_awcos", "trans_bind"
        dot_sp_key = "shifted_dot_spearman"
    elif task_key == "1a":
        task_ind_key, task_bind_key = "task_val_retrieval", "task_key_bind"
        dot_sp_key = None
    else:
        raise ValueError(f"Unsupported task_key: {task_key!r}")

    ablated_set = {(int(gL), int(h)) for gL, h in ablated_heads}
    surviving = [
        r for r in probe_rows if (int(r["layer"]), int(r["head"])) not in ablated_set
    ]

    # Paranoid zero-leak invariant
    for r in surviving:
        if (int(r["layer"]), int(r["head"])) in ablated_set:
            raise RuntimeError("Ablated head leaked into surviving S-bar set!")

    rho_ind = _safe_spearman(
        [float(r["english_induction"]) for r in surviving],
        [float(r[task_ind_key]) for r in surviving],
    )
    rho_prev = _safe_spearman(
        [float(r["english_prev_token"]) for r in surviving],
        [float(r[task_bind_key]) for r in surviving],
    )
    rho_dot = (
        _safe_spearman(
            [float(r["english_induction"]) for r in surviving],
            [float(r[dot_sp_key]) for r in surviving],
        )
        if (dot_sp_key is not None and surviving and dot_sp_key in surviving[0])
        else None
    )

    def _fmt_head(r: Mapping[str, Any]) -> dict[str, Any]:
        h_idx = int(r["head"])
        return {
            "layer": int(r["layer"]),
            "head": h_idx,
            "kv_group": int(h_idx // g_size),
            "task_score": float(r[task_ind_key]),
            "task_bind_score": float(r[task_bind_key]),
            "eng_ind": float(r["english_induction"]),
            "eng_prev": float(r["english_prev_token"]),
            "eng_entropy": float(r.get("english_entropy", 0.0)),
        }

    ranked_ind = sorted(
        surviving,
        key=lambda r: (-float(r[task_ind_key]), int(r["layer"]), int(r["head"])),
    )
    ranked_bind = sorted(
        surviving,
        key=lambda r: (-float(r[task_bind_key]), int(r["layer"]), int(r["head"])),
    )
    top10_recruited = [_fmt_head(r) for r in ranked_ind[:10]]
    top10_bind = [_fmt_head(r) for r in ranked_bind[:10]]
    top16_recruited_heads = [(int(r["layer"]), int(r["head"])) for r in ranked_ind[:16]]

    top4 = top10_recruited[:4]
    mean_eng_ind_top4 = (
        float(np.mean([h["eng_ind"] for h in top4])) if top4 else 0.0
    )
    max_eng_ind_top4 = max((h["eng_ind"] for h in top4), default=0.0)
    max_eng_prev_top4 = max((h["eng_prev"] for h in top4), default=0.0)
    top4_any_eng_gt_010 = any(
        (h["eng_ind"] > 0.10 or h["eng_prev"] > 0.10) for h in top4
    )

    return {
        "task_key": task_key,
        "task_ind_metric": task_ind_key,
        "task_bind_metric": task_bind_key,
        "n_total_heads": len(probe_rows),
        "n_ablated_heads": len(ablated_set),
        "n_surviving_heads": len(surviving),
        "rho_surv_ind_vs_task_ind": rho_ind,
        "rho_surv_prev_vs_task_bind": rho_prev,
        "rho_surv_ind_vs_dot_spearman": rho_dot,
        "top10_recruited": top10_recruited,
        "top10_bind_surviving": top10_bind,
        "top16_recruited_heads": [[gL, h] for gL, h in top16_recruited_heads],
        "top4_recruited_summary": {
            "mean_eng_ind": mean_eng_ind_top4,
            "max_eng_ind": float(max_eng_ind_top4),
            "max_eng_prev": float(max_eng_prev_top4),
            "any_eng_gt_010": bool(top4_any_eng_gt_010),
        },
    }


def _extract_primary_scalar(eval_map: Mapping[str, Any], length_key: str) -> float:
    val = eval_map[length_key]
    if isinstance(val, Mapping):
        for k in ("mse_second_half", "mse", "bit_err", "slot_err_second_half", "loss"):
            if k in val:
                return float(val[k])
        raise KeyError(f"Unrecognized eval dict keys: {sorted(val.keys())}")
    return float(val)


@torch.no_grad()
def run_second_order_ablation(
    model: LinearTransferModel,
    task: Any,
    *,
    base_ablated_heads: Sequence[tuple[int, int]],
    base_mode: str,
    mean_vectors: Mapping[int, Tensor] | None,
    surviving_autopsy: Mapping[str, Any],
    slice_heads: Sequence[Mapping[str, Any]],
    device: torch.device,
    eval_length: int,
    batch_size: int,
    n_samples: int,
    test_tag: str,
    seed: int,
) -> dict[str, Any]:
    """2nd-order post-hoc causal ablation on a retrained model ``M_{-S}``.

    Keeping primary ablation ``S`` active, ablates (zero-ablation on ``test_tag``):
      - ``top4_surv_recruited`` : top-4 newly task-recruited heads in S-bar
      - ``top4_surv_eng_ind``   : top-4 surviving English induction heads in S-bar
      - ``top4_surv_eng_comb``  : top-2 surv ind U top-2 surv prev in S-bar (size 4)
      - ``rand4_surv_d{0,1,2}`` : 3x layer+entropy-matched random draws in S-bar
    """
    base_set = {(int(gL), int(h)) for gL, h in base_ablated_heads}
    surv_heads_objs = [
        dict(h) for h in slice_heads if (int(h["layer"]), int(h["head"])) not in base_set
    ]
    if not surv_heads_objs:
        return {"skipped": True, "reason": "no_surviving_heads"}

    k2 = min(4, len(surv_heads_objs))
    top_rec_heads = [
        (int(h["layer"]), int(h["head"]))
        for h in surviving_autopsy["top10_recruited"][:k2]
    ]
    surv_by_id = {(int(h["layer"]), int(h["head"])): h for h in surv_heads_objs}
    top_rec_objs = [surv_by_id[hh] for hh in top_rec_heads if hh in surv_by_id]

    top_eng_ind = [
        (int(h["layer"]), int(h["head"]))
        for h in sorted(
            surv_heads_objs, key=lambda x: (-x["induction"], x["layer"], x["head"])
        )[:k2]
    ]

    t2_i = sorted(surv_heads_objs, key=lambda x: (-x["induction"], x["layer"], x["head"]))[:2]
    t2_p = sorted(surv_heads_objs, key=lambda x: (-x["prev_token"], x["layer"], x["head"]))[:2]
    comb_map = {(int(h["layer"]), int(h["head"])): h for h in (*t2_i, *t2_p)}
    if len(comb_map) < k2:
        for h in sorted(
            surv_heads_objs,
            key=lambda x: (-max(x["induction"], x["prev_token"]), x["layer"], x["head"]),
        ):
            comb_map.setdefault((int(h["layer"]), int(h["head"])), h)
            if len(comb_map) == k2:
                break
    top_eng_comb = sorted(comb_map.keys())

    # 3x random draws strictly inside S-bar
    rand_draws: list[list[tuple[int, int]]] = []
    excl_for_rand = set(top_rec_heads) | set(top_eng_ind)
    for d_idx in range(3):
        rng = random.Random(derive_seed(f"exp18a::2nd_order_rand::{seed}::{d_idx}"))
        if len(surv_heads_objs) > len(excl_for_rand) + k2:
            picked = _sample_layer_entropy_matched(top_rec_objs, surv_heads_objs, excl_for_rand, rng)
        else:
            picked = _sample_layer_entropy_matched(top_rec_objs, surv_heads_objs, set(top_rec_heads), rng)
        rand_draws.append(sorted((int(h["layer"]), int(h["head"])) for h in picked))

    def _eval_with_extra(extra_heads: Sequence[tuple[int, int]]) -> float:
        with contextlib.ExitStack() as stack:
            if base_set:
                stack.enter_context(
                    HeadAblationContext(
                        model,
                        sorted(base_set),
                        mode=base_mode,
                        mean_vectors=mean_vectors if base_mode == "mean" else None,
                        use_global_indices=True,
                    )
                )
            extra_clean = sorted({(int(gL), int(h)) for gL, h in extra_heads} - base_set)
            if extra_clean:
                stack.enter_context(
                    HeadAblationContext(
                        model,
                        extra_clean,
                        mode="zero",
                        use_global_indices=True,
                    )
                )
            ev = evaluate_lengths(
                model,
                task,
                lengths=(eval_length,),
                batch_size=batch_size,
                samples_per_length=n_samples,
                device=device,
                eval_tag=test_tag,
            )
            return _extract_primary_scalar(ev, str(eval_length))

    base_err = _eval_with_extra([])
    rec_err = _eval_with_extra(top_rec_heads)
    eng_ind_err = _eval_with_extra(top_eng_ind)
    eng_comb_err = _eval_with_extra(top_eng_comb)
    rand_errs = [_eval_with_extra(r) for r in rand_draws]

    rand_mean = float(np.mean(rand_errs))
    rand_std = float(np.std(rand_errs))
    denom_z = max(rand_std, 1e-6)

    return {
        "eval_length": int(eval_length),
        "test_tag": test_tag,
        "k2": int(k2),
        "baseline_err": float(base_err),
        "plus_top4_surv_recruited": {
            "heads": [[gL, h] for gL, h in top_rec_heads],
            "err": float(rec_err),
            "delta": float(rec_err - base_err),
            "z_vs_rand": float((rec_err - rand_mean) / denom_z),
        },
        "plus_top4_surv_eng_ind": {
            "heads": [[gL, h] for gL, h in top_eng_ind],
            "err": float(eng_ind_err),
            "delta": float(eng_ind_err - base_err),
            "z_vs_rand": float((eng_ind_err - rand_mean) / denom_z),
        },
        "plus_top4_surv_eng_comb": {
            "heads": [[gL, h] for gL, h in top_eng_comb],
            "err": float(eng_comb_err),
            "delta": float(eng_comb_err - base_err),
            "z_vs_rand": float((eng_comb_err - rand_mean) / denom_z),
        },
        "plus_rand4_surv": {
            "draws": [[[gL, h] for gL, h in r] for r in rand_draws],
            "errs": [float(v) for v in rand_errs],
            "mean_err": rand_mean,
            "std_err": rand_std,
            "mean_delta": float(rand_mean - base_err),
        },
    }


# ---------------------------------------------------------------------------
# 4. Retained Skill, Whack-a-Mole Trigger & Pre-Registered H1/H2/H3 Grading
# ---------------------------------------------------------------------------

def compute_retained_skill(
    arm_err: float,
    e0_intact: float,
    e_rs: float,
    *,
    min_gap: float = 0.02,
) -> float | None:
    """``Skill(S) = (E_RS - E(M_{-S})) / (E_RS - E_0)``; returns ``None`` if baseline non-viable."""
    denom = float(e_rs) - float(e0_intact)
    if denom < min_gap or not math.isfinite(denom):
        return None
    return float((float(e_rs) - float(arm_err)) / denom)


def should_trigger_whackamole(
    tierB_err: float,
    e0_intact: float,
    e_rs: float,
    *,
    skill_thresh: float = 0.50,
    err_thresh: float = 0.55,
) -> tuple[bool, float | None]:
    skill = compute_retained_skill(tierB_err, e0_intact, e_rs, min_gap=0.05)
    if skill is not None and skill >= skill_thresh:
        return True, skill
    if float(tierB_err) < err_thresh and (float(e_rs) - float(e0_intact)) >= 0.05:
        return True, skill
    return False, skill


def classify_pre_registered_hypothesis(group_summary: Mapping[str, Any]) -> str:
    """Literally grade a ``(model, regime, task, seed)`` block against H1/H2/H3."""
    if not group_summary.get("intact_viable", False):
        return "NON_VIABLE_BASELINE"

    arms = group_summary.get("arms", {})
    tb = arms.get("tierB_eng_wipe")
    k1 = arms.get("k1_prev")
    rand_tb_mean = group_summary.get("rand_tierB_mean_skill")

    if tb is None or tb.get("retained_skill") is None or rand_tb_mean is None:
        return "INCOMPLETE"

    tb_skill = float(tb["retained_skill"])
    delta_tb = float(rand_tb_mean) - tb_skill

    # H1: Hard English-Induction Necessity
    if tb_skill <= 0.25 and float(rand_tb_mean) >= 0.80 and delta_tb >= 0.55:
        return "H1_HARD_NECESSITY"

    # H2: Redundant English-Head Pool / Backup Recruitment
    if k1 is not None and k1.get("retained_skill") is not None:
        k1_skill = float(k1["retained_skill"])
        k1_rho = k1.get("rho_surv_ind")
        k1_p = k1.get("p_surv_ind")
        k1_eng_top4 = bool(k1.get("top4_any_eng_gt_010", False))
        if (
            k1_skill >= 0.70
            and k1_rho is not None
            and float(k1_rho) > 0.25
            and k1_p is not None
            and float(k1_p) < 0.01
            and k1_eng_top4
            and tb_skill <= 0.35
            and delta_tb >= 0.45
        ):
            return "H2_BACKUP_ENGLISH_POOL"

    # H3: Generic Pretrained Routing (Kills Strong Induction Necessity)
    tb_rho = tb.get("rho_surv_ind")
    tb_max_eng = tb.get("top4_max_eng_ind")
    if (
        tb_skill >= 0.70
        and abs(delta_tb) <= 0.15
        and tb_rho is not None
        and float(tb_rho) <= 0.10
        and tb_max_eng is not None
        and float(tb_max_eng) < 0.05
    ):
        return "H3_GENERIC_ROUTING"

    return "INTERMEDIATE_OR_INCONCLUSIVE"


# ---------------------------------------------------------------------------
# 5. Model, Probe & Corpus-Mean Loading (Real Streamed + Dry Synthetic)
# ---------------------------------------------------------------------------

class _MockTokenizer:
    """Deterministic zero-network tokenizer for ``--dry`` / ``--dryrun-cuda-bf16``."""

    def __init__(self, vocab_size: int = 256, bos_token_id: int = 1, eos_token_id: int = 2):
        self.vocab_size = int(vocab_size)
        self.bos_token_id = int(bos_token_id)
        self.eos_token_id = int(eos_token_id)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids: list[int] = [self.bos_token_id] if add_special_tokens else []
        for word in text.split():
            h = int.from_bytes(hashlib.sha256(word.encode("utf-8")).digest()[:4], "little")
            ids.append(3 + (h % (self.vocab_size - 3)))
        return ids

    def __call__(
        self, text: str, return_tensors: str = "pt", add_special_tokens: bool = True
    ) -> dict[str, Tensor]:
        return {"input_ids": torch.tensor([self.encode(text, add_special_tokens)], dtype=torch.long)}


def build_synthetic_dry_bundle(
    *,
    device: torch.device,
    compute_dtype: torch.dtype,
) -> dict[str, Any]:
    """Build tiny synthetic 4-layer 8-head 2-KV-group Llama-like slice + probe + corpus inputs."""
    from transformers import LlamaConfig, LlamaModel

    torch.manual_seed(18000)
    cfg = LlamaConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=8,
        num_key_value_heads=2,
        rms_norm_eps=1e-5,
    )
    base = LlamaModel(cfg).eval()
    slice_layers = [0, 1, 2, 3]
    n_q, n_kv = 8, 2

    # Structured synthetic English probe with clear interior prev-token (L1 kv0) &
    # induction (L2 kv0) peaks + Tier-B tail (< 50%), leaving L1 kv1 & L2 kv1 untouched.
    rng = random.Random(18001)
    heads_rows: list[dict[str, Any]] = []
    peaks_prev = {(1, 0): 0.68, (1, 1): 0.22, (2, 2): 0.14, (0, 3): 0.12}
    peaks_ind = {(2, 0): 0.84, (2, 1): 0.61, (3, 4): 0.35, (3, 5): 0.18, (2, 3): 0.08, (3, 6): 0.07}
    for gL in slice_layers:
        for h in range(n_q):
            ind = peaks_ind.get((gL, h), rng.uniform(0.002, 0.025))
            prv = peaks_prev.get((gL, h), rng.uniform(0.005, 0.045))
            dup = rng.uniform(0.002, 0.03)
            ent = 1.2 + rng.uniform(0.0, 2.2) - 0.8 * max(ind, prv)
            heads_rows.append(
                {
                    "layer": gL,
                    "head": h,
                    "induction": float(ind),
                    "prev_token": float(prv),
                    "dup_token": float(dup),
                    "entropy": float(max(0.2, ent)),
                }
            )
    english_probe = {
        "model_id": "synthetic_llama_4L_8H_2KV",
        "layer_indices": slice_layers,
        "n_heads": n_q,
        "heads": heads_rows,
    }

    tok = _MockTokenizer(vocab_size=256)
    corpus_batches: list[Tensor] = []
    captured_no_bos: list[Tensor] = []
    with torch.no_grad():
        for txt in CALIBRATION_TEXTS[:8]:
            ids = tok(txt, return_tensors="pt", add_special_tokens=True)["input_ids"][:, :32]
            h0 = base.embed_tokens(ids).detach().float().cpu()
            corpus_batches.append(h0)
            captured_no_bos.append(h0[:, 1:, :].reshape(-1, h0.shape[-1]))
    all_h = torch.cat(captured_no_bos, dim=0)
    mean_ref = all_h.mean(dim=0)
    std_ref = all_h.std(dim=0, correction=0).clamp_min(1e-5)
    calib_rms = float(torch.sqrt((std_ref.pow(2) + mean_ref.pow(2)).mean()).item())

    return {
        "base_model": base,
        "slice_layers": slice_layers,
        "n_q": n_q,
        "n_kv": n_kv,
        "english_probe": english_probe,
        "corpus_hidden_batches": corpus_batches,
        "mean_ref": mean_ref,
        "std_ref": std_ref,
        "calib_rms": calib_rms,
        "device": device,
        "compute_dtype": compute_dtype,
    }


@torch.no_grad()
def capture_slice_corpus_inputs_streamed(
    repo_id: str,
    tokenizer: Any,
    layer_idx: int,
    device: torch.device,
    compute_dtype: torch.dtype,
    *,
    texts: Sequence[str] = CALIBRATION_TEXTS,
    skip_bos: bool = True,
    max_tokens: int = 128,
) -> tuple[list[Tensor], Tensor, Tensor, float]:
    """Stream layers ``0 .. layer_idx - 1`` once to collect:
    ``(corpus_hidden_batches_cpu, mean_ref, std_ref, calib_rms)``
    strictly from English ``CALIBRATION_TEXTS`` (0 task bits).
    """
    ids_list: list[Tensor] = []
    for item in texts:
        ids = tokenizer(item, return_tensors="pt", add_special_tokens=True)["input_ids"]
        if max_tokens is not None and ids.shape[1] > max_tokens:
            ids = ids[:, :max_tokens]
        ids_list.append(ids.to(dtype=torch.long))

    with _SafetensorsCheckpoint(
        repo_id,
        needed_layer_indices=list(range(max(0, int(layer_idx)))),
        include_embeddings=True,
    ) as ckpt:
        assert ckpt.snapshot_dir is not None
        text_cfg, _, layer_cls, rotary_cls, embed_meta, resolved_attn_impl = _resolve_text_model_classes(
            ckpt.snapshot_dir
        )
        num_layers = int(text_cfg.num_hidden_layers)
        if not (0 <= layer_idx < num_layers):
            raise ValueError(f"Invalid layer_idx={layer_idx} for {num_layers} layers")

        embed = _load_embed_tokens(ckpt, embed_meta, compute_dtype).to(device)
        embed.eval()
        hidden_list = [embed(ids.to(device)).detach().cpu() for ids in ids_list]
        del embed
        if device.type == "cuda":
            torch.cuda.empty_cache()

        rotary_emb = rotary_cls(text_cfg).to(device=device) if rotary_cls is not None else None
        rotary_has_layer_type = (
            rotary_emb is not None
            and "layer_type" in inspect.signature(rotary_emb.forward).parameters
        )
        raw_types = getattr(text_cfg, "layer_types", None)
        _, _, sliding_window, _ = _extract_slice_config_meta(text_cfg, list(range(max(layer_idx, 1))))
        use_none_for_full = resolved_attn_impl in ("sdpa", "flash_attention_2")
        use_bool_mask = resolved_attn_impl == "sdpa"

        for L in range(layer_idx):
            layer = _load_single_layer(ckpt, text_cfg, layer_cls, L, compute_dtype).to(device)
            layer.eval()
            try:
                lt = raw_types[L] if raw_types is not None else None
                is_ssm = _is_ssm_layer(layer, lt)
                pset = frozenset(inspect.signature(layer.forward).parameters.keys())
                for si, h_cpu in enumerate(hidden_list):
                    h = h_cpu.to(device=device, dtype=compute_dtype)
                    B, T, _ = h.shape
                    position_ids = torch.arange(T, device=device).unsqueeze(0).expand(B, -1)
                    cache_position = torch.arange(T, device=device)
                    if is_ssm:
                        attn_mask = None
                    elif lt in ("sliding_attention", None) and sliding_window is not None and T > sliding_window:
                        attn_mask = _build_4d_causal_mask(
                            B, T, h.dtype, device, sliding_window=sliding_window, boolean=use_bool_mask
                        )
                    elif use_none_for_full:
                        attn_mask = None
                    else:
                        attn_mask = _build_4d_causal_mask(
                            B, T, h.dtype, device, sliding_window=None, boolean=use_bool_mask
                        )
                    kwargs: dict[str, Any] = {}
                    if "attention_mask" in pset:
                        kwargs["attention_mask"] = attn_mask
                    if "position_ids" in pset:
                        kwargs["position_ids"] = position_ids
                    if "past_key_values" in pset:
                        kwargs["past_key_values"] = None
                    elif "past_key_value" in pset:
                        kwargs["past_key_value"] = None
                    if "use_cache" in pset:
                        kwargs["use_cache"] = False
                    if "cache_position" in pset:
                        kwargs["cache_position"] = cache_position
                    if "position_embeddings" in pset and rotary_emb is not None:
                        if rotary_has_layer_type and lt is not None:
                            kwargs["position_embeddings"] = rotary_emb(h, position_ids, layer_type=lt)
                        else:
                            kwargs["position_embeddings"] = rotary_emb(h, position_ids)
                    out = layer(h, **kwargs)
                    hidden_list[si] = (out[0] if isinstance(out, tuple) else out).detach().cpu()
            finally:
                del layer
                if device.type == "cuda":
                    torch.cuda.empty_cache()
        del rotary_emb

    captured: list[Tensor] = []
    for t in hidden_list:
        t_use = t[:, 1:, :] if (skip_bos and t.ndim == 3 and t.shape[1] > 1) else t
        captured.append(t_use.float().reshape(-1, t_use.shape[-1]))
    all_h = torch.cat(captured, dim=0)
    mean_ref = all_h.mean(dim=0)
    std_ref = all_h.std(dim=0, correction=0).clamp_min(1e-5)
    calib_rms = float(torch.sqrt((std_ref.pow(2) + mean_ref.pow(2)).mean()).item())
    return hidden_list, mean_ref, std_ref, calib_rms


def load_or_compute_english_probe(
    model_key: str,
    spec: Mapping[str, Any],
    *,
    out_dir: Path,
    device: torch.device,
    compute_dtype: torch.dtype,
) -> dict[str, Any]:
    lo, hi = spec["slice"]
    slice_layers = list(range(int(lo), int(hi) + 1))
    n_q = int(spec["n_q"])
    rel = str(spec["probe_rel_path"])

    candidates = [
        _STUDY_DIR / rel,
        _REPO_ROOT / "studies" / "borrowed_geometry" / rel,
        Path(rel),
        out_dir / "probes" / f"{model_key}_english_probe.json",
    ]
    for path in candidates:
        if path.is_file() and is_valid_json(path):
            probe = json.loads(path.read_text(encoding="utf-8"))
            _validate_slice_probe(probe, slice_layers, n_q)
            print(f"[Exp18A] Loaded saved English probe for {model_key}: {path}", flush=True)
            return probe

    print(
        f"[Exp18A] Saved probe missing for {model_key}; computing via probe_english_heads_streamed...",
        flush=True,
    )
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(spec["repo_id"])
    probe = probe_english_heads_streamed(
        spec["repo_id"],
        tok,
        slice_layers,
        device=device,
        compute_dtype=compute_dtype,
    )
    _validate_slice_probe(probe, slice_layers, n_q)
    cache_path = out_dir / "probes" / f"{model_key}_english_probe.json"
    atomic_write_json(cache_path, strip_non_json(probe))
    return probe


def _cleanup_mem(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# 6. Single-Arm Execution & Summary Aggregator
# ---------------------------------------------------------------------------

def _arm_id(model_key: str, regime: str, task_key: str, seed: int, arm_name: str) -> str:
    return f"{model_key}__{regime}__{task_key}__s{seed}__{arm_name}"


def _run_single_arm(
    *,
    arm_id: str,
    model_key: str,
    regime: str,
    task_key: str,
    seed: int,
    arm_name: str,
    arm_heads: list[tuple[int, int]],
    arm_mode: str,
    arm_meta: Mapping[str, Any],
    backbone: FrozenHFSlice,
    task: Any,
    task_meta: Mapping[str, Any],
    english_probe: Mapping[str, Any],
    slice_heads: list[dict[str, Any]],
    n_q: int,
    n_kv: int,
    steps: int,
    batch_size: int,
    device: torch.device,
    calib_rms: float,
    stats_matcher_factory: Any | None,
    corpus_head_means: Mapping[int, Tensor] | None,
    dry: bool,
) -> dict[str, Any]:
    t0 = time.time()
    candidates = default_clean_schedule(
        steps,
        seed,
        primary_lr=1e-3,
        alt_lrs=(3e-3,),
    )
    val_tag = f"exp18a_val_{task_key}_s{seed}"
    test_tag = f"exp18a_test_{task_key}_s{seed}"

    is_rs = arm_mode == "row_shuffle"
    if is_rs or not arm_heads:
        ab_factory = None
    else:
        def ab_factory(m: nn.Module) -> HeadAblationContext:
            return HeadAblationContext(
                m,
                arm_heads,
                mode=arm_mode,
                mean_vectors=corpus_head_means if arm_mode == "mean" else None,
                use_global_indices=True,
            )

    best_model, fit_res = fit_adapter_clean(
        backbone,
        task,
        device=device,
        candidates=candidates,
        batch_size=batch_size,
        train_min_len=int(task_meta["train_min_len"]),
        train_max_len=int(task_meta["train_max_len"]),
        eval_lengths=tuple(int(x) for x in task_meta["eval_lengths"]),
        val_samples_per_length=256,
        test_samples_per_length=512,
        val_tag=val_tag,
        test_tag=test_tag,
        pre_readout_rmsnorm=False,
        stats_matcher_factory=stats_matcher_factory,
        use_rms_matcher=(stats_matcher_factory is None),
        rms_init=float(calib_rms),
        ablation_ctx_factory=ab_factory,
        dry=dry,
    )

    surviving_autopsy: dict[str, Any] | None = None
    second_order: dict[str, Any] | None = None

    if not is_rs:
        probe_len = (
            min(int(task_meta["probe_len"]), 12 if task_key != "1a" else 8)
            if dry
            else int(task_meta["probe_len"])
        )
        probe_n = 8 if dry else 64
        probe_bs = 4 if dry else 16
        probe_seed = derive_seed(f"exp18a_autopsy::{task_key}::s{seed}")

        with contextlib.ExitStack() as stack:
            if arm_heads:
                stack.enter_context(
                    HeadAblationContext(
                        best_model,
                        arm_heads,
                        mode=arm_mode,
                        mean_vectors=corpus_head_means if arm_mode == "mean" else None,
                        use_global_indices=True,
                    )
                )
            if task_key == "1a":
                raw_probe = probe_task_attention_alignment(
                    best_model,
                    task,
                    dict(english_probe),
                    device=device,
                    length=probe_len,
                    n_samples=probe_n,
                    seed=probe_seed,
                    task_kind="ar",
                )
            else:
                raw_probe = probe_continuous_task_attention(
                    best_model,
                    task,
                    dict(english_probe),
                    device=device,
                    task_kind=str(task_meta["probe_kind"]),
                    length=probe_len,
                    n_samples=probe_n,
                    batch_size=probe_bs,
                    seed=probe_seed,
                )

        surviving_autopsy = compute_surviving_head_autopsy(
            raw_probe["heads"],
            arm_heads,
            task_key=task_key,
            n_q=n_q,
            n_kv=n_kv,
        )

        if arm_name in SECOND_ORDER_ARMS:
            eff_eval_len = int(fit_res["selection_length"])
            eff_bs = min(batch_size, 8) if dry else int(batch_size)
            eff_n = (eff_bs * 2) if dry else 512
            second_order = run_second_order_ablation(
                best_model,
                task,
                base_ablated_heads=arm_heads,
                base_mode=arm_mode,
                mean_vectors=corpus_head_means,
                surviving_autopsy=surviving_autopsy,
                slice_heads=slice_heads,
                device=device,
                eval_length=eff_eval_len,
                batch_size=eff_bs,
                n_samples=eff_n,
                test_tag=test_tag,
                seed=seed,
            )

    del best_model
    _cleanup_mem(device)

    return strip_non_json(
        {
            "arm_id": arm_id,
            "model_key": model_key,
            "regime": regime,
            "task_key": task_key,
            "seed": int(seed),
            "arm_name": arm_name,
            "ablation_mode": arm_mode,
            "n_ablated_heads": len(arm_heads),
            "ablated_heads": [[int(gL), int(h)] for gL, h in arm_heads],
            "arm_meta": dict(arm_meta),
            "stats_matcher": "InputStatsMatcher" if stats_matcher_factory is not None else "ScalarRMSMatcher",
            "calib_rms": float(calib_rms),
            "fit": fit_res,
            "test_err": float(fit_res["val_selected_test_max_len"]),
            "primary_fixed_test_err": float(fit_res["primary_fixed_test_max_len"]),
            "surviving_autopsy": surviving_autopsy,
            "second_order_ablation": second_order,
            "elapsed_sec": round(time.time() - t0, 3),
        }
    )


def summarize_exp18a(out_dir: Path, *, dry: bool, dryrun_cuda_bf16: bool) -> dict[str, Any]:
    """Build deterministic ``summary.json`` from all persisted atomic arm JSONs."""
    arms_dir = out_dir / "arms"
    arm_payloads: dict[str, dict[str, Any]] = {}
    if arms_dir.is_dir():
        for p in sorted(arms_dir.glob("*.json")):
            if is_valid_json(p):
                data = json.loads(p.read_text(encoding="utf-8"))
                arm_payloads[str(data["arm_id"])] = data

    grouped: dict[tuple[str, str, str, int], dict[str, dict[str, Any]]] = {}
    for payload in arm_payloads.values():
        key = (
            str(payload["model_key"]),
            str(payload["regime"]),
            str(payload["task_key"]),
            int(payload["seed"]),
        )
        grouped.setdefault(key, {})[str(payload["arm_name"])] = payload

    groups_out: dict[str, dict[str, Any]] = {}
    for (mkey, reg, tkey, sd), arms in sorted(grouped.items()):
        gkey = f"{mkey}__{reg}__{tkey}__s{sd}"
        k0 = arms.get("k0_intact")
        rs = arms.get("row_shuffle")
        e0 = float(k0["test_err"]) if k0 is not None else None
        ers = float(rs["test_err"]) if rs is not None else None
        e0_fix = float(k0["primary_fixed_test_err"]) if k0 is not None else None
        ers_fix = float(rs["primary_fixed_test_err"]) if rs is not None else None
        intact_viable = (
            e0 is not None and ers is not None and (ers - e0) >= 0.05
        )

        arm_summaries: dict[str, dict[str, Any]] = {}
        for aname, ap in sorted(arms.items()):
            err = float(ap["test_err"])
            err_fix = float(ap["primary_fixed_test_err"])
            skill = (
                compute_retained_skill(err, e0, ers)
                if (e0 is not None and ers is not None)
                else None
            )
            skill_fix = (
                compute_retained_skill(err_fix, e0_fix, ers_fix)
                if (e0_fix is not None and ers_fix is not None)
                else None
            )
            aut = ap.get("surviving_autopsy") or {}
            t4 = aut.get("top4_recruited_summary") or {}
            arm_summaries[aname] = {
                "arm_id": ap["arm_id"],
                "ablation_mode": ap["ablation_mode"],
                "n_ablated_heads": int(ap["n_ablated_heads"]),
                "test_err": err,
                "primary_fixed_test_err": err_fix,
                "retained_skill": skill,
                "primary_fixed_retained_skill": skill_fix,
                "rho_surv_ind": (aut.get("rho_surv_ind_vs_task_ind") or {}).get("rho"),
                "p_surv_ind": (aut.get("rho_surv_ind_vs_task_ind") or {}).get("p_value"),
                "rho_surv_prev": (aut.get("rho_surv_prev_vs_task_bind") or {}).get("rho"),
                "p_surv_prev": (aut.get("rho_surv_prev_vs_task_bind") or {}).get("p_value"),
                "top4_mean_eng_ind": t4.get("mean_eng_ind"),
                "top4_max_eng_ind": t4.get("max_eng_ind"),
                "top4_any_eng_gt_010": t4.get("any_eng_gt_010"),
            }

        def _mean_rand_skill(prefix: str) -> float | None:
            vals = [
                float(arm_summaries[f"{prefix}{d}"]["retained_skill"])
                for d in range(3)
                if f"{prefix}{d}" in arm_summaries
                and arm_summaries[f"{prefix}{d}"]["retained_skill"] is not None
            ]
            return float(np.mean(vals)) if vals else None

        rk8 = _mean_rand_skill("rand_k8_d")
        rkv = _mean_rand_skill("rand_kv_group_d")
        rtb = _mean_rand_skill("rand_tierB_d")
        tb_sk = (arm_summaries.get("tierB_eng_wipe") or {}).get("retained_skill")
        delta_tb = (
            float(rtb - float(tb_sk))
            if (rtb is not None and tb_sk is not None)
            else None
        )

        gsum: dict[str, Any] = {
            "model_key": mkey,
            "regime": reg,
            "task_key": tkey,
            "seed": sd,
            "e0_intact": e0,
            "e_rs_row_shuffle": ers,
            "intact_viable": bool(intact_viable),
            "rand_k8_mean_skill": rk8,
            "rand_kv_group_mean_skill": rkv,
            "rand_tierB_mean_skill": rtb,
            "delta_skill_tierB_vs_rand": delta_tb,
            "arms": arm_summaries,
        }
        gsum["verdict"] = classify_pre_registered_hypothesis(gsum)
        groups_out[gkey] = gsum

    # Cross-regime H_MLP_Split check (0mlp vs intact on matched model/task/seed)
    mlp_split: dict[str, dict[str, Any]] = {}
    for (mkey, reg, tkey, sd) in sorted(grouped.keys()):
        if reg != "0mlp":
            continue
        k_0mlp = f"{mkey}__0mlp__{tkey}__s{sd}"
        k_int = f"{mkey}__intact__{tkey}__s{sd}"
        if k_0mlp in groups_out and k_int in groups_out:
            v0 = groups_out[k_0mlp]["verdict"]
            vi = groups_out[k_int]["verdict"]
            mlp_split[f"{mkey}__{tkey}__s{sd}"] = {
                "verdict_0mlp": v0,
                "verdict_intact": vi,
                "h_mlp_split_confirmed": bool(
                    v0 in ("H1_HARD_NECESSITY", "H2_BACKUP_ENGLISH_POOL")
                    and vi == "H3_GENERIC_ROUTING"
                ),
            }

    summary = strip_non_json(
        {
            "experiment": "exp18a_ablate_retrain_killtest",
            "protocol": "fit_adapter_clean_v1",
            "dry": bool(dry),
            "dryrun_cuda_bf16": bool(dryrun_cuda_bf16),
            "n_arms_completed": len(arm_payloads),
            "n_groups": len(groups_out),
            "groups": groups_out,
            "mlp_split_comparison": mlp_split,
        }
    )
    atomic_write_json(out_dir / "summary.json", summary)
    return summary


# ---------------------------------------------------------------------------
# 7. CLI & Orchestrator
# ---------------------------------------------------------------------------

def _parse_csv(raw: str) -> list[str]:
    return [tok.strip() for tok in raw.split(",") if tok.strip()]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Exp 18A — Pre-Training Ablate Head -> Retrain Adapter Kill-Test"
    )
    p.add_argument(
        "--models",
        type=str,
        default="llama31_8b",
        help=f"Comma list from {','.join(MODEL_SPECS.keys())}",
    )
    p.add_argument(
        "--regimes",
        type=str,
        default="0mlp,intact",
        help="Comma list from 0mlp,intact",
    )
    p.add_argument(
        "--tasks",
        type=str,
        default="c1a,c2,1a",
        help="Comma list from c1a,c2,1a",
    )
    p.add_argument(
        "--out-dir",
        type=str,
        default="studies/borrowed_geometry/results/exp18a",
    )
    p.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    p.add_argument(
        "--dtype",
        type=str,
        default="bfloat16",
        choices=tuple(DTYPE_MAP.keys()),
    )
    p.add_argument("--seeds", type=str, default="42,101")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry", action="store_true")
    p.add_argument("--dryrun-cuda-bf16", action="store_true")
    p.add_argument("--include-stats-matcher-check", action="store_true")
    p.add_argument("--skip-mean-ctrl", action="store_true")
    p.add_argument("--steps-c1a", type=int, default=3000)
    p.add_argument("--steps-c2", type=int, default=3000)
    p.add_argument("--steps-1a", type=int, default=4000)
    p.add_argument("--no-evict", action="store_true")
    return p.parse_args(argv)


def _planned_arms_for_job(
    regime: str,
    task_key: str,
    seed: int,
    *,
    skip_mean_ctrl: bool,
    primary_seed: int,
) -> list[str]:
    if regime == "intact_stats":
        return list(STATS_MATCHER_SUBSUITE_ARMS)
    out: list[str] = []
    for aname in BASE_ARM_ORDER:
        if aname == "tierB_english_mean":
            if skip_mean_ctrl or task_key != "c1a" or seed != primary_seed:
                continue
        out.append(aname)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    t_start = time.time()

    if args.dry and args.dryrun_cuda_bf16:
        raise ValueError("Specify at most one of --dry or --dryrun-cuda-bf16")

    is_synthetic = bool(args.dry or args.dryrun_cuda_bf16)
    if args.dryrun_cuda_bf16:
        if not torch.cuda.is_available():
            raise RuntimeError("--dryrun-cuda-bf16 requires CUDA, but torch.cuda.is_available() is False")
        device = torch.device("cuda")
        compute_dtype = torch.bfloat16
    elif args.dry:
        device = torch.device("cpu")
        compute_dtype = torch.float32
    else:
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested, but CUDA is unavailable")
        compute_dtype = DTYPE_MAP[args.dtype]

    models = _parse_csv(args.models)
    for mk in models:
        if mk not in MODEL_SPECS:
            raise ValueError(f"Unknown model {mk!r}; valid: {sorted(MODEL_SPECS.keys())}")
    regimes = _parse_csv(args.regimes)
    for r in regimes:
        if r not in VALID_REGIMES:
            raise ValueError(f"Unknown regime {r!r}; valid: {VALID_REGIMES}")
    tasks = _parse_csv(args.tasks)
    for tk in tasks:
        if tk not in VALID_TASKS:
            raise ValueError(f"Unknown task {tk!r}; valid: {VALID_TASKS}")
    seeds = [int(s) for s in _parse_csv(args.seeds)]
    if not seeds:
        raise ValueError("--seeds must specify at least one integer seed")
    primary_seed = 42 if 42 in seeds else seeds[0]

    steps_by_task = {
        "c1a": int(args.steps_c1a),
        "c2": int(args.steps_c2),
        "1a": int(args.steps_1a),
    }

    out_dir = Path(args.out_dir)
    arms_dir = out_dir / "arms"
    arms_dir.mkdir(parents=True, exist_ok=True)

    # Pre-count total planned baseline arms for progress.json
    planned_arm_ids: list[str] = []
    for mk in models:
        eff_regimes: list[str] = list(regimes)
        if args.include_stats_matcher_check and mk == "llama31_8b" and "intact" in regimes:
            eff_regimes.append("intact_stats")
        for reg in eff_regimes:
            reg_tasks = (
                [t for t in ("1a", "c1a") if t in tasks] if reg == "intact_stats" else list(tasks)
            )
            for tk in reg_tasks:
                for sd in seeds:
                    for aname in _planned_arms_for_job(
                        reg, tk, sd, skip_mean_ctrl=args.skip_mean_ctrl, primary_seed=primary_seed
                    ):
                        planned_arm_ids.append(_arm_id(mk, reg, tk, sd, aname))

    completed_ids: set[str] = set()
    if args.resume:
        for p in arms_dir.glob("*.json"):
            if is_valid_json(p):
                completed_ids.add(p.stem)

    def _write_progress(last_arm: str | None) -> None:
        atomic_write_json(
            out_dir / "progress.json",
            strip_non_json(
                {
                    "experiment": "exp18a_ablate_retrain_killtest",
                    "completed_arms": len(completed_ids),
                    "total_planned_arms": len(planned_arm_ids),
                    "last_arm_id": last_arm,
                    "elapsed_sec": round(time.time() - t_start, 2),
                }
            ),
        )

    _write_progress(None)

    for mi, model_key in enumerate(models):
        spec = MODEL_SPECS[model_key]
        eff_regimes = list(regimes)
        if args.include_stats_matcher_check and model_key == "llama31_8b" and "intact" in regimes:
            eff_regimes.append("intact_stats")

        # Determine which (regime, task, seed, arm_name) remain uncompleted for this model
        def _missing_arms_for_regime(reg: str) -> list[tuple[str, int, str]]:
            reg_tasks = (
                [t for t in ("1a", "c1a") if t in tasks] if reg == "intact_stats" else list(tasks)
            )
            missing: list[tuple[str, int, str]] = []
            for tk in reg_tasks:
                for sd in seeds:
                    for aname in _planned_arms_for_job(
                        reg, tk, sd, skip_mean_ctrl=args.skip_mean_ctrl, primary_seed=primary_seed
                    ):
                        aid = _arm_id(model_key, reg, tk, sd, aname)
                        if not (args.resume and is_valid_json(arms_dir / f"{aid}.json")):
                            missing.append((tk, sd, aname))
            # Also check if a triggered whack-a-mole arm was interrupted before completion
            if reg in ("0mlp", "intact") and "c1a" in reg_tasks and primary_seed in seeds:
                whack_id = _arm_id(model_key, reg, "c1a", primary_seed, WHACKAMOLE_ARM_NAME)
                if not (args.resume and is_valid_json(arms_dir / f"{whack_id}.json")):
                    p_k0 = arms_dir / f"{_arm_id(model_key, reg, 'c1a', primary_seed, 'k0_intact')}.json"
                    p_rs = arms_dir / f"{_arm_id(model_key, reg, 'c1a', primary_seed, 'row_shuffle')}.json"
                    p_tb = arms_dir / f"{_arm_id(model_key, reg, 'c1a', primary_seed, 'tierB_eng_wipe')}.json"
                    if is_valid_json(p_k0) and is_valid_json(p_rs) and is_valid_json(p_tb):
                        d_k0 = json.loads(p_k0.read_text(encoding="utf-8"))
                        d_rs = json.loads(p_rs.read_text(encoding="utf-8"))
                        d_tb = json.loads(p_tb.read_text(encoding="utf-8"))
                        trig, _ = should_trigger_whackamole(
                            float(d_tb["test_err"]),
                            float(d_k0["test_err"]),
                            float(d_rs["test_err"]),
                        )
                        if trig:
                            missing.append(("c1a", primary_seed, WHACKAMOLE_ARM_NAME))
            return missing

        any_work_for_model = any(_missing_arms_for_regime(r) for r in eff_regimes)
        if not any_work_for_model:
            print(f"[Exp18A] All planned arms already complete for {model_key} (--resume skip)", flush=True)
            continue

        # Load probe + corpus calibration ONCE per model
        synth_bundle: dict[str, Any] | None = None
        if is_synthetic:
            synth_bundle = build_synthetic_dry_bundle(device=device, compute_dtype=compute_dtype)
            slice_layers = synth_bundle["slice_layers"]
            n_q = synth_bundle["n_q"]
            n_kv = synth_bundle["n_kv"]
            english_probe = synth_bundle["english_probe"]
            corpus_batches: list[Tensor] | None = synth_bundle["corpus_hidden_batches"]
            mean_ref: Tensor | None = synth_bundle["mean_ref"]
            std_ref: Tensor | None = synth_bundle["std_ref"]
            calib_rms: float = float(synth_bundle["calib_rms"])
        else:
            lo, hi = spec["slice"]
            slice_layers = list(range(int(lo), int(hi) + 1))
            n_q = int(spec["n_q"])
            n_kv = int(spec["n_kv"])
            english_probe = load_or_compute_english_probe(
                model_key, spec, out_dir=out_dir, device=device, compute_dtype=compute_dtype
            )
            need_corpus = (not args.skip_mean_ctrl and "c1a" in tasks) or (
                "intact_stats" in eff_regimes
            )
            if need_corpus:
                from transformers import AutoTokenizer

                tok = AutoTokenizer.from_pretrained(spec["repo_id"])
                corpus_batches, mean_ref, std_ref, calib_rms = capture_slice_corpus_inputs_streamed(
                    spec["repo_id"],
                    tok,
                    int(lo),
                    device=device,
                    compute_dtype=compute_dtype,
                )
            else:
                corpus_batches, mean_ref, std_ref, calib_rms = None, None, None, 1.0

        slice_heads = _validate_slice_probe(english_probe, slice_layers, n_q)
        ablation_sets = build_ablation_sets(
            english_probe, slice_layers, n_q, n_kv, model_key=model_key
        )
        atomic_write_json(
            out_dir / f"ablation_sets_{model_key}.json",
            strip_non_json(
                {
                    "model_key": model_key,
                    "slice_layers": slice_layers,
                    "n_q": n_q,
                    "n_kv": n_kv,
                    "calib_rms": calib_rms,
                    "sets": {
                        k: {
                            "mode": v["mode"],
                            "n_heads": len(v["heads"]),
                            "heads": [[gL, h] for gL, h in v["heads"]],
                            "meta": v["meta"],
                        }
                        for k, v in ablation_sets.items()
                    },
                }
            ),
        )

        # Group execution by physical zero_mlp slice so intact & intact_stats share weights
        for reg in eff_regimes:
            missing_list = _missing_arms_for_regime(reg)
            if not missing_list:
                print(f"[Exp18A] Skipping completed ({model_key}, {reg})", flush=True)
                continue

            zero_mlp = reg == "0mlp"
            reg_tasks = (
                [t for t in ("1a", "c1a") if t in tasks] if reg == "intact_stats" else list(tasks)
            )
            use_stats_matcher = reg == "intact_stats"
            if use_stats_matcher:
                assert mean_ref is not None and std_ref is not None
                sm_factory: Any | None = (
                    lambda mr=mean_ref, sr=std_ref: InputStatsMatcher(mr, sr, learnable_affine=True)
                )
            else:
                sm_factory = None

            def _load_slice(mode: str) -> FrozenHFSlice:
                if is_synthetic:
                    assert synth_bundle is not None
                    sl = FrozenHFSlice.from_hf_model(
                        synth_bundle["base_model"],
                        0,
                        len(slice_layers) - 1,
                        compute_dtype=compute_dtype,
                        mode=mode,
                        zero_mlp=zero_mlp,
                    ).to(device)
                    return sl.eval()
                lo_i, hi_i = spec["slice"]
                return FrozenHFSlice.from_pretrained_selective(
                    spec["repo_id"],
                    start=int(lo_i),
                    end=int(hi_i),
                    compute_dtype=compute_dtype,
                    mode=mode,
                    zero_mlp=zero_mlp,
                    device=device,
                ).eval()

            # Step A: Run all missing row_shuffle arms first (keeps only 1 slice in VRAM)
            missing_rs = [(tk, sd) for tk, sd, an in missing_list if an == "row_shuffle"]
            if missing_rs:
                rs_backbone = _load_slice("row_shuffle")
                try:
                    for tk, sd in missing_rs:
                        task_obj, task_meta = make_task(tk)
                        aid = _arm_id(model_key, reg, tk, sd, "row_shuffle")
                        print(f"[Exp18A] Running {aid} ...", flush=True)
                        res = _run_single_arm(
                            arm_id=aid,
                            model_key=model_key,
                            regime=reg,
                            task_key=tk,
                            seed=sd,
                            arm_name="row_shuffle",
                            arm_heads=[],
                            arm_mode="row_shuffle",
                            arm_meta=ablation_sets["row_shuffle"]["meta"],
                            backbone=rs_backbone,
                            task=task_obj,
                            task_meta=task_meta,
                            english_probe=english_probe,
                            slice_heads=slice_heads,
                            n_q=n_q,
                            n_kv=n_kv,
                            steps=steps_by_task[tk],
                            batch_size=int(args.batch_size),
                            device=device,
                            calib_rms=calib_rms,
                            stats_matcher_factory=sm_factory,
                            corpus_head_means=None,
                            dry=is_synthetic,
                        )
                        atomic_write_json(arms_dir / f"{aid}.json", res)
                        completed_ids.add(aid)
                        _write_progress(aid)
                finally:
                    del rs_backbone
                    _cleanup_mem(device)

            # Step B: Load pretrained slice ONCE for all non-RS arms + conditional whack-a-mole
            missing_pre = [(tk, sd, an) for tk, sd, an in missing_list if an != "row_shuffle"]
            if missing_pre:
                pre_backbone = _load_slice("pretrained")
                try:
                    need_means = any(an == "tierB_english_mean" for _, _, an in missing_pre)
                    corpus_means: dict[int, Tensor] | None = None
                    if need_means:
                        if corpus_batches is None:
                            raise RuntimeError(
                                "tierB_english_mean requested but corpus_hidden_batches is None"
                            )
                        corpus_means = compute_corpus_head_means(
                            pre_backbone,
                            corpus_batches,
                            device=device,
                            use_global_indices=True,
                        )

                    for tk in reg_tasks:
                        task_obj, task_meta = make_task(tk)
                        for sd in seeds:
                            arm_order = _planned_arms_for_job(
                                reg, tk, sd, skip_mean_ctrl=args.skip_mean_ctrl, primary_seed=primary_seed
                            )
                            for aname in arm_order:
                                if aname == "row_shuffle":
                                    continue
                                aid = _arm_id(model_key, reg, tk, sd, aname)
                                apath = arms_dir / f"{aid}.json"
                                if args.resume and is_valid_json(apath):
                                    continue
                                aset = ablation_sets[aname]
                                print(f"[Exp18A] Running {aid} ({len(aset['heads'])}H, mode={aset['mode']}) ...", flush=True)
                                res = _run_single_arm(
                                    arm_id=aid,
                                    model_key=model_key,
                                    regime=reg,
                                    task_key=tk,
                                    seed=sd,
                                    arm_name=aname,
                                    arm_heads=list(aset["heads"]),
                                    arm_mode=str(aset["mode"]),
                                    arm_meta=aset["meta"],
                                    backbone=pre_backbone,
                                    task=task_obj,
                                    task_meta=task_meta,
                                    english_probe=english_probe,
                                    slice_heads=slice_heads,
                                    n_q=n_q,
                                    n_kv=n_kv,
                                    steps=steps_by_task[tk],
                                    batch_size=int(args.batch_size),
                                    device=device,
                                    calib_rms=calib_rms,
                                    stats_matcher_factory=sm_factory,
                                    corpus_head_means=corpus_means,
                                    dry=is_synthetic,
                                )
                                atomic_write_json(apath, res)
                                completed_ids.add(aid)
                                _write_progress(aid)

                            # Automatic 2nd-round "Whack-a-Mole" retrain on c1a primary seed
                            if tk == "c1a" and sd == primary_seed and reg in ("0mlp", "intact"):
                                whack_id = _arm_id(model_key, reg, tk, sd, WHACKAMOLE_ARM_NAME)
                                whack_path = arms_dir / f"{whack_id}.json"
                                if not (args.resume and is_valid_json(whack_path)):
                                    p_k0 = arms_dir / f"{_arm_id(model_key, reg, tk, sd, 'k0_intact')}.json"
                                    p_rs = arms_dir / f"{_arm_id(model_key, reg, tk, sd, 'row_shuffle')}.json"
                                    p_tb = arms_dir / f"{_arm_id(model_key, reg, tk, sd, 'tierB_eng_wipe')}.json"
                                    if is_valid_json(p_k0) and is_valid_json(p_rs) and is_valid_json(p_tb):
                                        d_k0 = json.loads(p_k0.read_text(encoding="utf-8"))
                                        d_rs = json.loads(p_rs.read_text(encoding="utf-8"))
                                        d_tb = json.loads(p_tb.read_text(encoding="utf-8"))
                                        trig, tb_skill = should_trigger_whackamole(
                                            float(d_tb["test_err"]),
                                            float(d_k0["test_err"]),
                                            float(d_rs["test_err"]),
                                        )
                                        if trig:
                                            top16_raw = (d_tb.get("surviving_autopsy") or {}).get(
                                                "top16_recruited_heads", []
                                            )
                                            top16 = [(int(gL), int(h)) for gL, h in top16_raw]
                                            whack_heads = sorted(
                                                set(ablation_sets["tierB_eng_wipe"]["heads"]) | set(top16)
                                            )
                                            print(
                                                f"[Exp18A] Triggering 2nd-round whack-a-mole {whack_id} "
                                                f"(tierB_skill={tb_skill}, |heads|={len(whack_heads)}) ...",
                                                flush=True,
                                            )
                                            res_w = _run_single_arm(
                                                arm_id=whack_id,
                                                model_key=model_key,
                                                regime=reg,
                                                task_key=tk,
                                                seed=sd,
                                                arm_name=WHACKAMOLE_ARM_NAME,
                                                arm_heads=whack_heads,
                                                arm_mode="zero",
                                                arm_meta={
                                                    "trigger_tierB_skill": tb_skill,
                                                    "trigger_tierB_test_err": float(d_tb["test_err"]),
                                                    "n_tierB": len(ablation_sets["tierB_eng_wipe"]["heads"]),
                                                    "n_added_top16_recruited": len(top16),
                                                    "added_top16_recruited": [[gL, h] for gL, h in top16],
                                                },
                                                backbone=pre_backbone,
                                                task=task_obj,
                                                task_meta=task_meta,
                                                english_probe=english_probe,
                                                slice_heads=slice_heads,
                                                n_q=n_q,
                                                n_kv=n_kv,
                                                steps=steps_by_task[tk],
                                                batch_size=int(args.batch_size),
                                                device=device,
                                                calib_rms=calib_rms,
                                                stats_matcher_factory=sm_factory,
                                                corpus_head_means=None,
                                                dry=is_synthetic,
                                            )
                                            atomic_write_json(whack_path, res_w)
                                            completed_ids.add(whack_id)
                                            _write_progress(whack_id)
                finally:
                    del pre_backbone
                    _cleanup_mem(device)

            summarize_exp18a(out_dir, dry=bool(args.dry), dryrun_cuda_bf16=bool(args.dryrun_cuda_bf16))

        # Evict HF cache once no remaining requested model shares this repo_id
        if not is_synthetic and not args.no_evict:
            rem_repos = {MODEL_SPECS[m]["repo_id"] for m in models[mi + 1 :]}
            if spec["repo_id"] not in rem_repos:
                evict_hf_model_cache(spec["repo_id"])

    summary = summarize_exp18a(out_dir, dry=bool(args.dry), dryrun_cuda_bf16=bool(args.dryrun_cuda_bf16))
    print(
        f"[Exp18A] DONE in {time.time() - t_start:.1f}s: "
        f"{summary['n_arms_completed']} arms across {summary['n_groups']} groups -> {out_dir / 'summary.json'}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
