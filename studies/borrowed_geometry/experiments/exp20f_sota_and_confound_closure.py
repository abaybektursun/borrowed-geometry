#!/usr/bin/env python3
"""Exp 20F — SOTA Head-to-Head & Confound-Closure Kill-Tests (Stages A–E).

Directly closes all five reviewer / cold-metal audit kill-tests under a strictly disjoint
Passkey haystack (`disjoint_haystack=True` -> `wt2_texts[240:]`, zero overlap with
`wt2_texts[:240]`):

  Stage A — Full-Calibration `SLEB` (`sleb_full_train`, Song et al. ICML '24, arXiv:2402.09025):
    Calibrates strictly on `Salesforce/wikitext` `wikitext-2-raw-v1` `split="train"`
    (default `128 x 2048 = 262,144` tokens, OOM-safe batched `torch.inference_mode()`),
    evaluates zero-repair (15%, 25%) + 200-step WT2-train LoRA healing (25%), and logs exact
    Jaccard vs legacy 4x512 WT2-val SLEB + middle-core `d in [0.30, 0.62]` cut share.

  Stage B — Depth-Matched Random Masks (`depth_matched_rand_s{0,1,2}`) + `uniform_rand_s0`:
    Samples 3 independent interior masks matched to `mchi_det_greedy`'s exact mean normalized
    depth `mean(l / (L-1))` within `+-0.015` (guaranteed `<= 0.02` on real models, disjoint
    from `mchi_det_greedy`), plus 1 uniform random control, evaluating zero-repair (15%, 25%)
    and 200-step WT2-train LoRA healing (25%) alongside `mchi_det_greedy` under identical
    `disjoint_haystack=True`.

  Stage C — `ReplaceMe` (NeurIPS '25, arXiv:2505.02819) & `Su et al.` (arXiv:2610.30552)
    Training-Free Closed-Form Linear Block Replacement (25% pruning, zero gradient steps):
    Evaluates `replaceme_contig_raw`, `replaceme_contig_linear` (best contiguous cosine block
    with Ridge-stabilized fp64 `T = (X^T X + lambda I)^{-1} X^T Y`), `mchi_det_greedy_linear`,
    and `sleb_full_train_linear`, restoring exact `0.0` weight drift on context exit.

  Stage D — `GDPruner` (NeurIPS '26 — Zero-External-Data Self-Generated Rollout Tail-Drift):
    Generates `16 x 64`-token greedy self-rollouts from minimal domain-neutral seed prompts
    with zero external calibration text, greedily minimizes forward KL divergence over the
    tail `32` generated tokens, and evaluates 15%/25% zero-repair + 25% 200-step WT2 LoRA
    while logging exact wall-clock selection time vs `mchi_det_greedy`.

  Stage E — `LongPPL` (ICLR '25, arXiv:2410.23771) Half-1 / Half-2 Diagnostic Head-to-Head:
    Uses the intact BF16 parent as the oracle evaluator (`theta_0`) on `4 x 2048` WT2-val long
    windows (`short_len=64`, `alpha=2.0`, `beta=-2.0`), rescoring saved Half-1 (`Exp 20B`,
    `Exp 20C-1`) and Half-2 (`Exp 20C-2`) checkpoints in a single parent load per architecture
    to compare pooled and within-parent (Parent-FE) Spearman `rho` against `M-CHI-det`,
    `WT2-PPL`, `Token-KLD`, and `TwoAxis_n1`.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import json
import math
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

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
    compute_shortgpt_layer_order,
)
from studies.borrowed_geometry.experiments.exp20b_track_b_sota_head_to_head import (
    HELDOUT_MODELS,
    _cleanup,
    _load_exp20b_corpora,
    _load_separate_quant_model,
    _pad_token_id,
    apply_exp20b_regime,
    build_wt2_reference_cache,
)
from studies.borrowed_geometry.experiments.exp20c_circuit_pruning import (
    FINAL_MCHI_EVAL_SEED,
    PRUNE_PCTS,
    SELECTION_PROBE_SEED,
    _BypassLayer,
    _attach_deltas_vs_intact,
    _evaluate_pruned_checkpoint,
    _get_decoder_layers,
    _layer_returns_tuple,
    build_fast_mchi_det_inputs,
    bypass_layers_ctx,
    compute_prune_counts,
    fast_mchi_det_score,
    make_dry_pruning_model,
)
from studies.borrowed_geometry.experiments.exp20c_production_zoo import (
    _make_dry_hf_child,
    prune_hf_repo_cache,
)
from studies.borrowed_geometry.experiments.exp20d_pruning_ablations_and_repair import (
    DEFAULT_EXISTING_PRUNING_DIR,
    HEAL_DATA_SEED,
    HEAL_INIT_SEED,
    HEAL_MIX_CHOICES,
    LORA_TARGET_MODULES,
    WeightSnapshot,
    build_heal_train_chunks,
    build_wt2_train_chunks,
    compute_healing_deltas,
    discover_existing_exp20c_artifacts,
    heal_dataset_label,
    run_lora_recovery_healing,
)
from studies.borrowed_geometry.experiments.exp20e_rescore_signed_wu_b4 import (
    DEFAULT_MANIFEST_PATH,
    DEFAULT_RESULTS_ROOT,
    _load_external_hf_model_safe,
    _load_wt2_only_corpus,
    _serialize_sig_key,
    _signature_key,
    _slugify_repo,
    resolve_rescore_targets,
)
from studies.borrowed_geometry.lib.exp17_schema import SCHEMA_VERSION, atomic_write_json
from studies.borrowed_geometry.lib.exp17a_physics import strip_non_json, sync_dir_to_s3


# ---------------------------------------------------------------------------
# Constants, Default Model Lists & Harvested Masks (Fallback for --no-weights)
# ---------------------------------------------------------------------------

DEFAULT_EXP20F_MODELS: tuple[str, ...] = (
    "qwen25_3b_inst",
    "olmo2_7b_inst",
    "llama31_8b_inst",
    "qwen3_8b",
)

DEFAULT_STAGE_E_MODELS: tuple[str, ...] = (
    "olmo2_7b_inst",
    "qwen3_4b_inst",
    "smollm3_3b",
    "llama31_8b_inst",
    "qwen3_8b",
)

ALL_STAGES: tuple[str, ...] = ("A", "B", "C", "D", "E")

SLEB_TRAIN_SEED: int = 20260704
REPLACEME_CAL_SEED: int = 20260705
DEPTH_MATCH_BASE_SEED: int = 20260710
UNIFORM_RAND_SEED: int = 20260799

GDPRUNER_SEED_PROMPTS: tuple[str, ...] = (
    "The",
    "In",
    "1.",
    "When",
    "A",
    "To",
    "For",
    "On",
    "It",
    "As",
    "By",
    "An",
    "We",
    "If",
    "At",
    "From",
)

# Verified harvested Exp 20C-2 `mchi_det_greedy` 15% & 25% masks across all 8 architectures.
HARVESTED_MCHI_MASKS: dict[str, dict[str, list[int]]] = {
    "qwen25_3b_inst": {
        "layers_15": [13, 6, 29, 34, 28],
        "layers_25": [13, 6, 29, 34, 28, 9, 23, 22, 30],
    },
    "llama32_3b_inst": {
        "layers_15": [17, 26, 22, 18],
        "layers_25": [17, 26, 22, 18, 23, 25, 15],
    },
    "falcon3_3b_inst": {
        "layers_15": [6, 17, 20],
        "layers_25": [6, 17, 20, 16, 10, 7],
    },
    "smollm3_3b": {
        "layers_15": [2, 24, 31, 29, 16],
        "layers_25": [2, 24, 31, 29, 16, 28, 30, 6, 7],
    },
    "qwen3_4b_inst": {
        "layers_15": [34, 28, 7, 26, 25],
        "layers_25": [34, 28, 7, 26, 25, 31, 18, 11, 27],
    },
    "olmo2_7b_inst": {
        "layers_15": [13, 24, 26, 25, 29],
        "layers_25": [13, 24, 26, 25, 29, 23, 27, 2],
    },
    "llama31_8b_inst": {
        "layers_15": [20, 25, 28, 19, 3],
        "layers_25": [20, 25, 28, 19, 3, 24, 26, 23],
    },
    "qwen3_8b": {
        "layers_15": [9, 34, 2, 28, 26],
        "layers_25": [9, 34, 2, 28, 26, 25, 31, 11, 7],
    },
}

# Verified harvested legacy 4x512 WT2-val `sleb_ppl_greedy` masks from Exp 20E baselines.
HARVESTED_OLD_SLEB_VAL_MASKS: dict[str, dict[str, list[int]]] = {
    "qwen25_3b_inst": {
        "layers_15": [17, 18, 19, 20, 21],
        "layers_25": [17, 18, 19, 20, 21, 22, 23, 3, 16],
    },
    "llama32_3b_inst": {
        "layers_15": [8, 22, 23, 17],
        "layers_25": [8, 22, 23, 17, 9, 18, 19],
    },
    "falcon3_3b_inst": {
        "layers_15": [12, 11, 10],
        "layers_25": [12, 11, 10, 8, 7, 13],
    },
    "smollm3_3b": {
        "layers_15": [15, 14, 27, 12, 32],
        "layers_25": [15, 14, 27, 12, 32, 16, 13, 11, 17],
    },
    "qwen3_4b_inst": {
        "layers_15": [17, 16, 26, 2, 15],
        "layers_25": [17, 16, 26, 2, 15, 14, 18, 32, 21],
    },
    "olmo2_7b_inst": {
        "layers_15": [12, 15, 21, 4, 28],
        "layers_25": [12, 15, 21, 4, 28, 22, 9, 23],
    },
    "llama31_8b_inst": {
        "layers_15": [25, 10, 11, 26, 19],
        "layers_25": [25, 10, 11, 26, 19, 12, 28, 9],
    },
    "qwen3_8b": {
        "layers_15": [2, 20, 17, 16, 15],
        "layers_25": [2, 20, 17, 16, 15, 26, 21, 14, 18],
    },
}


# ---------------------------------------------------------------------------
# Geometry & Metric Helpers
# ---------------------------------------------------------------------------

def _jaccard(a: Sequence[int], b: Sequence[int]) -> float:
    sa, sb = set(int(x) for x in a), set(int(x) for x in b)
    if not sa and not sb:
        return 1.0
    return float(len(sa & sb) / max(1, len(sa | sb)))


def compute_mean_depth(layers: Sequence[int], n_layers: int) -> float:
    """Mean normalized layer depth `mean(l / (L - 1))`."""
    if not layers:
        return 0.0
    denom = float(max(1, int(n_layers) - 1))
    return float(np.mean([float(int(l)) / denom for l in layers]))


def compute_middle_core_share(
    layers: Sequence[int],
    n_layers: int,
    *,
    lo: float = 0.30,
    hi: float = 0.62,
) -> float:
    """Fraction of pruned layers whose normalized depth `l / (L - 1)` lies in `[0.30, 0.62]`."""
    if not layers:
        return 0.0
    denom = float(max(1, int(n_layers) - 1))
    hits = sum(1 for l in layers if lo <= (float(int(l)) / denom) <= hi)
    return float(hits / len(layers))


def _safe_spearman(x: Sequence[float], y: Sequence[float]) -> dict[str, float]:
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(xa) & np.isfinite(ya)
    xa, ya = xa[mask], ya[mask]
    if len(xa) < 3 or float(np.std(xa)) <= 1e-12 or float(np.std(ya)) <= 1e-12:
        return {"rho": 0.0, "p_value": 1.0, "n": int(len(xa))}
    rho, p = sp_stats.spearmanr(xa, ya)
    return {
        "rho": 0.0 if np.isnan(rho) else float(rho),
        "p_value": 1.0 if np.isnan(p) else float(p),
        "n": int(len(xa)),
    }


def _parent_fe_spearman(
    x: Sequence[float],
    y: Sequence[float],
    parents: Sequence[str],
) -> dict[str, float]:
    """Within-parent demeaned (Parent Fixed-Effects) Spearman rank correlation."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    pa = list(parents)
    mask = np.isfinite(xa) & np.isfinite(ya)
    idx_valid = [i for i, ok in enumerate(mask) if ok]
    if len(idx_valid) < 4:
        return {"rho": 0.0, "p_value": 1.0, "n": len(idx_valid), "n_parents": 0}

    groups: dict[str, list[int]] = {}
    for i in idx_valid:
        groups.setdefault(pa[i], []).append(i)

    xr: list[float] = []
    yr: list[float] = []
    n_p = 0
    for _p, idxs in groups.items():
        if len(idxs) < 2:
            continue
        n_p += 1
        mx = float(np.mean(xa[idxs]))
        my = float(np.mean(ya[idxs]))
        for i in idxs:
            xr.append(round(float(xa[i] - mx), 12))
            yr.append(round(float(ya[i] - my), 12))

    res = _safe_spearman(xr, yr)
    res["n_parents"] = int(n_p)
    return res


def _extract_hidden_tensor(obj: Any) -> Tensor:
    """Extract primary hidden-state Tensor from HF layer hook input/output (4.x tuple or 5.x Tensor)."""
    if isinstance(obj, Tensor):
        return obj
    if isinstance(obj, (tuple, list)) and len(obj) > 0 and isinstance(obj[0], Tensor):
        return obj[0]
    raise TypeError(f"Expected Tensor or tuple/list starting with Tensor, got {type(obj).__name__}")


def _resolve_mchi_masks(
    model: nn.Module,
    tokenizer: Any,
    model_key: str,
    *,
    existing_pruning_dir: Path | None,
    device: torch.device,
    dry: bool,
) -> tuple[list[int], list[int], str]:
    """Resolve `mchi_det_greedy` 15% and 25% ordered layer masks from disk, embedded registry, or live compute."""
    n_L = len(_get_decoder_layers(model))
    k_15, k_25 = compute_prune_counts(n_L)

    if not dry and existing_pruning_dir is not None and existing_pruning_dir.exists():
        for p in sorted(existing_pruning_dir.rglob(f"model_{model_key}.json")):
            try:
                d = json.loads(p.read_text())
                mg = d.get("selections", {}).get("mchi_det_greedy")
                if isinstance(mg, Mapping) and "layers_15" in mg and "layers_25" in mg:
                    l15 = [int(x) for x in mg["layers_15"]]
                    l25 = [int(x) for x in mg["layers_25"]]
                    if len(l15) == k_15 and len(l25) == k_25:
                        return l15, l25, "existing_pruning_dir"
            except Exception:
                continue

    if not dry and model_key in HARVESTED_MCHI_MASKS:
        hm = HARVESTED_MCHI_MASKS[model_key]
        if len(hm["layers_15"]) == k_15 and len(hm["layers_25"]) == k_25:
            return list(hm["layers_15"]), list(hm["layers_25"]), "embedded_harvested_exp20c"

    # Fallback: compute live zero-data `mchi_det_greedy` (used in --dry or fresh architectures)
    prebuilt = build_fast_mchi_det_inputs(tokenizer, seed=SELECTION_PROBE_SEED, dry=dry)
    base_m = float(fast_mchi_det_score(model, tokenizer, prebuilt, device)["mchi_det"])
    candidates = list(range(1, n_L - 1))
    chosen: list[int] = []
    for _ in range(k_25):
        rem = [i for i in candidates if i not in chosen]
        best_i = None
        best_drop = float("inf")
        for i in rem:
            with bypass_layers_ctx(model, sorted(chosen + [i])):
                val = float(fast_mchi_det_score(model, tokenizer, prebuilt, device)["mchi_det"])
            drop = base_m - val
            if drop < best_drop:
                best_drop = drop
                best_i = i
        assert best_i is not None
        chosen.append(int(best_i))
    return chosen[:k_15], chosen[:k_25], "computed_live"


def _evaluate_disjoint_ckpt(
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
    extra_ctx: Callable[[], contextlib.AbstractContextManager[Any]] | None = None,
) -> dict[str, Any]:
    """Evaluate a checkpoint strictly with `disjoint_haystack=True` corpora, attaching depth geometry."""
    assert corpora.get("disjoint_haystack") is True, (
        "Exp 20F requires corpora loaded with disjoint_haystack=True"
    )
    if extra_ctx is not None:
        # Used for Stage C linear replacement where `extra_ctx` installs `_LinearReplaceLayer` + `_BypassLayer`
        with extra_ctx():
            rec = _evaluate_pruned_checkpoint(
                model,
                tokenizer,
                model_key=model_key,
                repo_id=repo_id,
                arch_family=arch_family,
                n_layers=n_layers,
                method=method,
                prune_pct=prune_pct,
                pruned_layers_ordered=[],  # already installed by extra_ctx
                ref_cache=ref_cache,
                corpora=corpora,
                intact_rec=intact_rec,
                selection_elapsed_sec=selection_elapsed_sec,
                device=device,
                n_pk=n_pk,
                n_mk_pk=n_mk_pk,
                dry=dry,
            )
        pruned_sorted = sorted(set(int(i) for i in pruned_layers_ordered))
        rec["n_pruned_layers"] = len(pruned_sorted)
        rec["pruned_layers_ordered"] = [int(i) for i in pruned_layers_ordered]
        rec["pruned_layers_sorted"] = pruned_sorted
    else:
        rec = _evaluate_pruned_checkpoint(
            model,
            tokenizer,
            model_key=model_key,
            repo_id=repo_id,
            arch_family=arch_family,
            n_layers=n_layers,
            method=method,
            prune_pct=prune_pct,
            pruned_layers_ordered=pruned_layers_ordered,
            ref_cache=ref_cache,
            corpora=corpora,
            intact_rec=intact_rec,
            selection_elapsed_sec=selection_elapsed_sec,
            device=device,
            n_pk=n_pk,
            n_mk_pk=n_mk_pk,
            dry=dry,
        )

    pruned_sorted = rec["pruned_layers_sorted"]
    rec["disjoint_haystack"] = True
    rec["mean_depth"] = round(compute_mean_depth(pruned_sorted, n_layers), 4)
    rec["middle_core_share_030_062"] = round(
        compute_middle_core_share(pruned_sorted, n_layers, lo=0.30, hi=0.62), 4
    )
    return rec


# ---------------------------------------------------------------------------
# Stage A — Full-Calibration `SLEB` (`sleb_full_train`, Song et al. ICML '24)
# ---------------------------------------------------------------------------

def _eval_nll_batched_oom_safe(
    model: nn.Module,
    chunks: Sequence[Sequence[int]],
    device: torch.device,
    batch_size: int,
) -> tuple[float, int]:
    """Evaluate exact float32 teacher-forced NLL across `chunks` with OOM-safe batch auto-halving."""
    bs = max(1, int(batch_size))
    while True:
        try:
            nll_sum = 0.0
            tok_cnt = 0
            with torch.inference_mode():
                for i0 in range(0, len(chunks), bs):
                    batch = chunks[i0 : i0 + bs]
                    inp = torch.tensor(batch, dtype=torch.long, device=device)
                    logits = model(input_ids=inp, use_cache=False).logits
                    targets = inp[:, 1:].contiguous()
                    # Per-row float32 CE keeps peak logit RAM 4x smaller than casting whole batch!
                    for bi in range(logits.shape[0]):
                        loss_sum = F.cross_entropy(
                            logits[bi, :-1, :].float(),
                            targets[bi],
                            reduction="sum",
                        )
                        nll_sum += float(loss_sum.item())
                        tok_cnt += int(targets[bi].numel())
                    del logits, inp, targets
            return float(nll_sum / max(tok_cnt, 1)), bs
        except torch.cuda.OutOfMemoryError:
            _cleanup()
            if bs <= 1:
                raise
            bs = max(1, bs // 2)
            print(f"    [SLEB OOM Guard] Halving prefill batch_size -> {bs}", flush=True)


def select_sleb_full_train(
    model: nn.Module,
    tokenizer: Any,
    *,
    device: torch.device,
    k_15: int | None = None,
    k_25: int | None = None,
    n_chunks: int = 128,
    seq_len: int = 2048,
    batch_size: int = 4,
    seed: int = SLEB_TRAIN_SEED,
    train_chunks: Sequence[Sequence[int]] | None = None,
    old_sleb_val_15: Sequence[int] | None = None,
    old_sleb_val_25: Sequence[int] | None = None,
    dry: bool = False,
) -> dict[str, Any]:
    """Full-calibration Song et al. (ICML '24) `SLEB` strictly on WikiText-2 `train` split.

    Defaults to `128 x 2048 = 262,144` WT2-train tokens (100% disjoint from WT2-validation eval),
    evaluated with OOM-safe batched `torch.inference_mode()` prefill over interior candidates
    `{1..L-2}` (`early_barrier=1, latter_barrier=1`).
    """
    t0 = time.time()
    n_L = len(_get_decoder_layers(model))
    if n_L < 3:
        raise ValueError(f"SLEB requires L >= 3 layers, got L={n_L}")
    default_k15, default_k25 = compute_prune_counts(n_L)
    k15 = default_k15 if k_15 is None else int(k_15)
    k25 = default_k25 if k_25 is None else int(k_25)
    candidates = list(range(1, n_L - 1))
    k15 = min(k15, len(candidates))
    k25 = min(k25, len(candidates))

    eff_n_chunks = min(4, int(n_chunks)) if dry else int(n_chunks)
    eff_seq_len = min(32, int(seq_len)) if dry else int(seq_len)
    eff_bs = min(2, int(batch_size)) if dry else max(1, int(batch_size))

    if train_chunks is not None:
        cal_chunks = [list(c[:eff_seq_len]) for c in list(train_chunks)[:eff_n_chunks]]
    else:
        pool_chunks = build_wt2_train_chunks(
            tokenizer,
            seq_len=eff_seq_len,
            n_chunks_needed=eff_n_chunks,
            seed=seed,
            dry=dry,
        )
        cal_chunks = [list(c) for c in pool_chunks[:eff_n_chunks]]

    if not cal_chunks:
        raise ValueError("select_sleb_full_train received 0 calibration chunks")
    min_len = min(len(c) for c in cal_chunks)
    if min_len < 2:
        raise ValueError(f"SLEB calibration chunk length {min_len} < 2")
    cal_chunks = [c[:min_len] for c in cal_chunks]
    n_cal_tokens = sum(len(c) - 1 for c in cal_chunks)

    intact_nll, eff_bs = _eval_nll_batched_oom_safe(model, cal_chunks, device, eff_bs)
    intact_ppl = float(math.exp(min(intact_nll, 20.0)))

    chosen: list[int] = []
    trace: list[dict[str, Any]] = []
    step0_endpoint_nll: dict[str, Any] = {}

    for step in range(1, k25 + 1):
        t_st = time.time()
        rem = [j for j in candidates if j not in chosen]
        cand_nlls: dict[int, float] = {}

        with bypass_layers_ctx(model, sorted(chosen)):
            if step == 1:
                with bypass_layers_ctx(model, [0]):
                    nll_0, eff_bs = _eval_nll_batched_oom_safe(model, cal_chunks, device, eff_bs)
                with bypass_layers_ctx(model, [n_L - 1]):
                    nll_last, eff_bs = _eval_nll_batched_oom_safe(model, cal_chunks, device, eff_bs)
            for j in rem:
                with bypass_layers_ctx(model, [j]):
                    cand_nlls[j], eff_bs = _eval_nll_batched_oom_safe(model, cal_chunks, device, eff_bs)

        best_j = min(rem, key=lambda j: (float(cand_nlls[j]), int(j)))
        best_nll = float(cand_nlls[best_j])
        best_ppl = float(math.exp(min(best_nll, 20.0)))

        if step == 1:
            step0_endpoint_nll = {
                "layer_0_nll": float(nll_0),
                "layer_0_ppl": float(math.exp(min(nll_0, 20.0))),
                "layer_last_idx": int(n_L - 1),
                "layer_last_nll": float(nll_last),
                "layer_last_ppl": float(math.exp(min(nll_last, 20.0))),
                "min_interior_layer": int(best_j),
                "min_interior_nll": float(best_nll),
                "min_interior_ppl": float(best_ppl),
                "neither_endpoint_is_global_min": bool(nll_0 > best_nll and nll_last > best_nll),
            }

        chosen.append(int(best_j))
        trace.append({
            "step": int(step),
            "chosen_layer": int(best_j),
            "chosen_nll": float(best_nll),
            "chosen_ppl": float(best_ppl),
            "pruned_set": list(chosen),
            "remaining_nll_scores": {str(j): float(cand_nlls[j]) for j in rem},
            "step_elapsed_sec": round(time.time() - t_st, 2),
        })
        print(
            f"    [StageA SLEB-Train | step {step}/{k25}] chosen=L{best_j} "
            f"nll={best_nll:.4f} ppl={best_ppl:.2f} bs={eff_bs} ({trace[-1]['step_elapsed_sec']:.1f}s)",
            flush=True,
        )

    l15 = list(chosen[:k15])
    l25 = list(chosen[:k25])
    j15 = round(_jaccard(l15, old_sleb_val_15), 4) if old_sleb_val_15 else None
    j25 = round(_jaccard(l25, old_sleb_val_25), 4) if old_sleb_val_25 else None

    return {
        "method": "sleb_full_train",
        "calibration_split": "Salesforce/wikitext:wikitext-2-raw-v1:train" if not dry else "dry_synthetic_train",
        "n_layers": int(n_L),
        "early_barrier": 1,
        "latter_barrier": 1,
        "candidate_layers": candidates,
        "n_calibration_chunks": len(cal_chunks),
        "calibration_seq_len": int(min_len),
        "n_calibration_tokens": int(n_cal_tokens),
        "effective_batch_size": int(eff_bs),
        "intact_nll": float(intact_nll),
        "intact_ppl": float(intact_ppl),
        "step0_endpoint_nll": step0_endpoint_nll,
        "order_k25": list(chosen),
        "layers_15": l15,
        "layers_25": l25,
        "pruned_15": sorted(l15),
        "pruned_25": sorted(l25),
        "mean_depth_15": round(compute_mean_depth(l15, n_L), 4),
        "mean_depth_25": round(compute_mean_depth(l25, n_L), 4),
        "middle_core_share_15": round(compute_middle_core_share(l15, n_L), 4),
        "middle_core_share_25": round(compute_middle_core_share(l25, n_L), 4),
        "old_sleb_val_layers_15": list(old_sleb_val_15) if old_sleb_val_15 else None,
        "old_sleb_val_layers_25": list(old_sleb_val_25) if old_sleb_val_25 else None,
        "jaccard_vs_old_val_sleb_15": j15,
        "jaccard_vs_old_val_sleb_25": j25,
        "selection_elapsed_sec": round(time.time() - t0, 2),
        "greedy_trace": trace,
    }


# ---------------------------------------------------------------------------
# Stage B — Depth-Matched Random Masks + Uniform Random Control
# ---------------------------------------------------------------------------

def sample_depth_matched_random_mask(
    n_layers: int,
    k: int,
    target_mean_depth: float,
    seed: int,
    *,
    exclude_masks: Sequence[Sequence[int]] = (),
    tol: float = 0.015,
    max_trials: int = 20000,
) -> dict[str, Any]:
    """Deterministically sample a random `k`-subset of interior `{1..L-2}` matched to `target_mean_depth`.

    Excludes `exclude_masks` (e.g. `mchi_det_greedy` and prior seeds). Accepts the first random
    non-excluded subset within `+-tol` of `target_mean_depth` (preserving uniform randomness over
    the depth-matched slice); if none hits `tol` within `max_trials`, returns the closest
    non-excluded subset found.
    """
    n_L = int(n_layers)
    k = int(k)
    pool = list(range(1, n_L - 1))
    if k <= 0 or k > len(pool):
        raise ValueError(f"Invalid k={k} for interior pool size {len(pool)} (L={n_L})")

    excluded = {frozenset(int(x) for x in m) for m in exclude_masks if m}
    rng = random.Random(int(seed))

    best_subset: list[int] | None = None
    best_diff = float("inf")
    best_depth = 0.0
    exact_tol_hit = False
    trials_used = 0

    for t in range(1, max(1, int(max_trials)) + 1):
        trials_used = t
        cand = sorted(rng.sample(pool, k))
        fset = frozenset(cand)
        if fset in excluded:
            continue
        md = compute_mean_depth(cand, n_L)
        diff = abs(md - float(target_mean_depth))
        if diff < best_diff:
            best_diff = diff
            best_depth = md
            best_subset = cand
        if diff <= float(tol):
            exact_tol_hit = True
            best_subset = cand
            best_depth = md
            best_diff = diff
            break

    # Exhaustive fallback for very small L (e.g. dry L=8) if random draws hit excluded repeatedly
    if best_subset is None:
        import itertools

        for comb in itertools.combinations(pool, k):
            if frozenset(comb) in excluded:
                continue
            md = compute_mean_depth(comb, n_L)
            diff = abs(md - float(target_mean_depth))
            if diff < best_diff:
                best_diff = diff
                best_depth = md
                best_subset = list(comb)
        if best_subset is None:
            raise RuntimeError(
                f"No non-excluded k={k} subset exists in interior pool {pool} (excluded={len(excluded)})"
            )

    return {
        "layers": list(best_subset),
        "n_layers": int(n_L),
        "k": int(k),
        "seed": int(seed),
        "target_mean_depth": round(float(target_mean_depth), 6),
        "achieved_mean_depth": round(float(best_depth), 6),
        "abs_depth_diff": round(float(best_diff), 6),
        "tol": float(tol),
        "exact_tol_hit": bool(exact_tol_hit),
        "trials_used": int(trials_used),
        "middle_core_share_030_062": round(compute_middle_core_share(best_subset, n_L), 4),
    }


def sample_uniform_random_mask(
    n_layers: int,
    k: int,
    seed: int,
    *,
    exclude_masks: Sequence[Sequence[int]] = (),
) -> dict[str, Any]:
    """Deterministically sample a uniform random `k`-subset of interior `{1..L-2}`."""
    n_L = int(n_layers)
    k = int(k)
    pool = list(range(1, n_L - 1))
    excluded = {frozenset(int(x) for x in m) for m in exclude_masks if m}
    rng = random.Random(int(seed))
    chosen: list[int] | None = None
    for _ in range(5000):
        cand = sorted(rng.sample(pool, k))
        if frozenset(cand) not in excluded:
            chosen = cand
            break
    if chosen is None:
        chosen = sorted(rng.sample(pool, k))
    return {
        "layers": list(chosen),
        "n_layers": int(n_L),
        "k": int(k),
        "seed": int(seed),
        "achieved_mean_depth": round(compute_mean_depth(chosen, n_L), 6),
        "middle_core_share_030_062": round(compute_middle_core_share(chosen, n_L), 4),
    }


# ---------------------------------------------------------------------------
# Stage C — `ReplaceMe` (NeurIPS '25) & `Su et al.` Training-Free Linear Replacement
# ---------------------------------------------------------------------------

def group_contiguous_segments(pruned_layers: Sequence[int]) -> list[list[int]]:
    """Group sorted unique pruned layer indices into maximal contiguous segments `[a..b]`."""
    uniq = sorted(set(int(x) for x in pruned_layers))
    if not uniq:
        return []
    segs: list[list[int]] = [[uniq[0]]]
    for idx in uniq[1:]:
        if idx == segs[-1][-1] + 1:
            segs[-1].append(idx)
        else:
            segs.append([idx])
    return segs


class _LinearReplaceLayer(nn.Module):
    """Training-free closed-form linear replacement `h_out = h_in @ T` for a bypassed segment."""

    def __init__(
        self,
        orig_layer: nn.Module,
        transform_T: Tensor,
        *,
        returns_tuple: bool | None = None,
    ) -> None:
        super().__init__()
        if hasattr(orig_layer, "attention_type"):
            self.attention_type = orig_layer.attention_type
        if hasattr(orig_layer, "layer_idx"):
            self.layer_idx = orig_layer.layer_idx
        self._returns_tuple = (
            _layer_returns_tuple(orig_layer) if returns_tuple is None else bool(returns_tuple)
        )
        self.register_buffer("T", transform_T.detach().clone())

    def forward(self, hidden_states: Tensor, *args: Any, **kwargs: Any) -> Any:
        t_mat = self.T
        if t_mat.device != hidden_states.device or t_mat.dtype != hidden_states.dtype:
            t_mat = t_mat.to(device=hidden_states.device, dtype=hidden_states.dtype)
        out = torch.matmul(hidden_states, t_mat)
        if self._returns_tuple:
            return (out,)
        return out


@contextlib.contextmanager
def linear_replace_layers_ctx(
    model: nn.Module,
    segment_transforms: Sequence[tuple[Sequence[int], Tensor]],
) -> Iterator[None]:
    """Reversibly install `_LinearReplaceLayer(T)` at each segment head and `_BypassLayer` on the tail.

    Guarantees bit-for-bit exact original module restoration (`0.0` weight drift) on context exit.
    """
    layers = _get_decoder_layers(model)
    n_L = len(layers)
    saved: dict[int, nn.Module] = {}
    try:
        for seg, T_mat in segment_transforms:
            seg_sorted = sorted(set(int(x) for x in seg))
            if not seg_sorted:
                continue
            for li in seg_sorted:
                if li < 0 or li >= n_L:
                    raise IndexError(f"Layer index {li} out of range for L={n_L}")
                if li in saved:
                    raise ValueError(f"Overlapping segment layer index {li}")
            head = seg_sorted[0]
            saved[head] = layers[head]
            layers[head] = _LinearReplaceLayer(layers[head], T_mat)
            for li in seg_sorted[1:]:
                saved[li] = layers[li]
                layers[li] = _BypassLayer(layers[li])
        yield
    finally:
        for li, orig in saved.items():
            layers[li] = orig


@torch.no_grad()
def select_replaceme_contiguous_block(
    model: nn.Module,
    cal_chunks: Sequence[Sequence[int]],
    *,
    k: int,
    device: torch.device,
    batch_size: int = 2,
) -> dict[str, Any]:
    """Canonical `ReplaceMe` (NeurIPS '25) contiguous `k`-layer block selector.

    Chooses the interior contiguous segment `[a, ..., a+k-1]` (`1 <= a` and `a+k-1 <= L-2`)
    minimizing mean token-wise cosine distance `1 - cos(h_in[a], h_out[a+k-1])` over `cal_chunks`.
    """
    t0 = time.time()
    layers = _get_decoder_layers(model)
    n_L = len(layers)
    k = int(k)
    starts = list(range(1, n_L - 1 - k + 1))
    if not starts:
        raise ValueError(f"Cannot fit contiguous k={k} block in interior pool 1..{n_L - 2}")

    # Accumulate cosine similarity sum & token count for each candidate start `a`
    cos_sums: dict[int, float] = {a: 0.0 for a in starts}
    tok_counts: dict[int, int] = {a: 0 for a in starts}

    cur_in: dict[int, Tensor] = {}
    cur_out: dict[int, Tensor] = {}
    need_in = set(starts)
    need_out = {a + k - 1 for a in starts}
    hooks: list[Any] = []

    def _make_hook(li: int):
        def _hook(_mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any], output: Any) -> None:
            if li in need_in:
                h_in = _extract_hidden_tensor(args[0] if args else kwargs["hidden_states"])
                cur_in[li] = h_in.detach().float()
            if li in need_out:
                h_out = _extract_hidden_tensor(output)
                cur_out[li] = h_out.detach().float()
        return _hook

    try:
        for li in sorted(need_in | need_out):
            hooks.append(layers[li].register_forward_hook(_make_hook(li), with_kwargs=True))

        bs = max(1, int(batch_size))
        for i0 in range(0, len(cal_chunks), bs):
            cur_in.clear()
            cur_out.clear()
            inp = torch.tensor(cal_chunks[i0 : i0 + bs], dtype=torch.long, device=device)
            _ = model(input_ids=inp, use_cache=False)
            for a in starts:
                b = a + k - 1
                hi = cur_in[a].reshape(-1, cur_in[a].shape[-1])
                ho = cur_out[b].reshape(-1, cur_out[b].shape[-1])
                cs = F.cosine_similarity(hi, ho, dim=-1, eps=1e-8)
                cos_sums[a] += float(cs.sum().item())
                tok_counts[a] += int(cs.numel())
            cur_in.clear()
            cur_out.clear()
    finally:
        for h in hooks:
            h.remove()

    cos_dists = {
        a: float(1.0 - cos_sums[a] / max(tok_counts[a], 1))
        for a in starts
    }
    best_a = min(starts, key=lambda a: (cos_dists[a], a))
    chosen_layers = list(range(best_a, best_a + k))

    return {
        "method": "replaceme_contig",
        "n_layers": int(n_L),
        "k": int(k),
        "best_start_layer": int(best_a),
        "best_end_layer": int(best_a + k - 1),
        "best_cos_distance": float(cos_dists[best_a]),
        "pruned_layers": chosen_layers,
        "candidate_cos_distances": {str(a): round(float(v), 6) for a, v in cos_dists.items()},
        "mean_depth": round(compute_mean_depth(chosen_layers, n_L), 4),
        "middle_core_share_030_062": round(compute_middle_core_share(chosen_layers, n_L), 4),
        "selection_elapsed_sec": round(time.time() - t0, 2),
    }


@torch.no_grad()
def fit_linear_replacements(
    model: nn.Module,
    pruned_layers: Sequence[int],
    cal_chunks: Sequence[Sequence[int]],
    *,
    ridge_lambda: float = 1e-2,
    device: torch.device,
    batch_size: int = 2,
) -> dict[str, Any]:
    """Fit training-free closed-form Ridge linear replacements `Y ~ X T` for each contiguous segment.

    Accumulates exact float64 normal equations `XtX`, `XtY`, `||Y||_F^2`, `sum(Y)` across all
    tokens in `cal_chunks`, solves `(XtX + lambda_eff * I) T = XtY` with scale-invariant
    `lambda_eff = ridge_lambda * mean(diag(XtX))`, and reports exact training `R^2(X T, Y)` per
    segment. Fits segments sequentially so downstream segments adapt to upstream linear maps.
    """
    t0 = time.time()
    layers = _get_decoder_layers(model)
    base_dtype = next(model.parameters()).dtype
    segments = group_contiguous_segments(pruned_layers)
    if not segments:
        return {
            "segments": [],
            "segment_transforms": [],
            "segment_stats": [],
            "mean_r2": 1.0,
            "min_r2": 1.0,
            "fit_elapsed_sec": 0.0,
        }

    bs = max(1, int(batch_size))
    segment_transforms: list[tuple[list[int], Tensor]] = []
    segment_stats: list[dict[str, Any]] = []

    for seg in segments:
        a, b = seg[0], seg[-1]
        XtX: Tensor | None = None
        XtY: Tensor | None = None
        y_sum: Tensor | None = None
        y_sq_sum = 0.0
        n_toks = 0

        # Capture paired (X_in[a], Y_out[b]) under already-fitted upstream linear replacements!
        # Wait: Y_out[b] is the exact output exiting layer b of this segment given X_in[a] entering layer a.
        buf: dict[str, Tensor] = {}
        hooks: list[Any] = []

        def _hook_a(_mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any], output: Any) -> None:
            h_in = _extract_hidden_tensor(args[0] if args else kwargs["hidden_states"])
            buf["x"] = h_in.detach()
            if a == b:
                buf["y"] = _extract_hidden_tensor(output).detach()

        def _hook_b(_mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any], output: Any) -> None:
            buf["y"] = _extract_hidden_tensor(output).detach()

        with linear_replace_layers_ctx(model, segment_transforms):
            try:
                hooks.append(layers[a].register_forward_hook(_hook_a, with_kwargs=True))
                if b != a:
                    hooks.append(layers[b].register_forward_hook(_hook_b, with_kwargs=True))

                for i0 in range(0, len(cal_chunks), bs):
                    buf.clear()
                    inp = torch.tensor(cal_chunks[i0 : i0 + bs], dtype=torch.long, device=device)
                    _ = model(input_ids=inp, use_cache=False)
                    X = buf["x"].reshape(-1, buf["x"].shape[-1]).to(dtype=torch.float64)
                    Y = buf["y"].reshape(-1, buf["y"].shape[-1]).to(dtype=torch.float64)
                    if XtX is None:
                        d = X.shape[-1]
                        XtX = torch.zeros((d, d), dtype=torch.float64, device=device)
                        XtY = torch.zeros((d, d), dtype=torch.float64, device=device)
                        y_sum = torch.zeros((d,), dtype=torch.float64, device=device)
                    XtX.add_(X.T @ X)
                    XtY.add_(X.T @ Y)
                    y_sum.add_(Y.sum(dim=0))
                    y_sq_sum += float((Y * Y).sum().item())
                    n_toks += int(X.shape[0])
                    buf.clear()
            finally:
                for h in hooks:
                    h.remove()

        assert XtX is not None and XtY is not None and y_sum is not None
        d = XtX.shape[0]
        mean_diag = float(torch.diagonal(XtX).mean().item())
        lam_eff = float(ridge_lambda) * max(mean_diag, 1e-12)
        eye = torch.eye(d, dtype=torch.float64, device=device)
        # Identity-centered residual Ridge (ReplaceMe arXiv:2505.02819: Y - X ~ X @ dT, T = I + dT):
        # preserves exact identity skip connection (T u = u) on unseen/OOD subspaces where X u = 0,
        # instead of shrinking unseen task subspaces toward zero!
        dT_f64 = torch.linalg.solve(XtX + lam_eff * eye, XtY - XtX)
        T_f64 = eye + dT_f64

        # Exact float64 R^2 = 1 - ||X T - Y||_F^2 / ||Y - mean(Y)||_F^2
        # ||X T - Y||_F^2 = tr(T^T XtX T) - 2 tr(T^T XtY) + ||Y||_F^2
        term_quad = float((T_f64 * (XtX @ T_f64)).sum().item())
        term_cross = float((T_f64 * XtY).sum().item())
        ss_res = max(0.0, term_quad - 2.0 * term_cross + y_sq_sum)
        y_mean_sq = float((y_sum * y_sum).sum().item()) / max(n_toks, 1)
        ss_tot = max(0.0, y_sq_sum - y_mean_sq)
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-18 else (1.0 if ss_res <= 1e-18 else 0.0)
        mse = ss_res / max(n_toks * d, 1)
        baseline_mse = ss_tot / max(n_toks * d, 1)

        T_cast = T_f64.to(dtype=base_dtype, device=device).contiguous()
        segment_transforms.append((list(seg), T_cast))
        segment_stats.append({
            "segment": list(seg),
            "formulation": "identity_centered_residual_ridge",
            "n_layers_in_segment": len(seg),
            "n_tokens": int(n_toks),
            "ridge_lambda": float(ridge_lambda),
            "lambda_eff": float(lam_eff),
            "r2": round(float(r2), 6),
            "mse": float(mse),
            "baseline_var_mse": float(baseline_mse),
            "t_frobenius_norm": round(float(torch.linalg.norm(T_f64).item()), 4),
            "dt_frobenius_norm": round(float(torch.linalg.norm(dT_f64).item()), 4),
        })
        del XtX, XtY, y_sum, eye, T_f64, dT_f64

    r2_vals = [float(s["r2"]) for s in segment_stats]
    return {
        "segments": [list(s) for s in segments],
        "segment_transforms": segment_transforms,
        "segment_stats": segment_stats,
        "mean_r2": round(float(np.mean(r2_vals)), 6) if r2_vals else 1.0,
        "min_r2": round(float(np.min(r2_vals)), 6) if r2_vals else 1.0,
        "fit_elapsed_sec": round(time.time() - t0, 2),
    }


def fit_and_apply_linear_replacement(
    model: nn.Module,
    tokenizer: Any,
    pruned_layers: Sequence[int],
    cal_chunks: Sequence[Sequence[int]],
    *,
    ridge_lambda: float = 1e-2,
    device: torch.device,
    batch_size: int = 2,
) -> tuple[contextlib.AbstractContextManager[None], dict[str, Any]]:
    """Fit closed-form linear replacement `T` and return `(context_manager, fit_info)`."""
    _ = tokenizer
    fit_info = fit_linear_replacements(
        model,
        pruned_layers,
        cal_chunks,
        ridge_lambda=ridge_lambda,
        device=device,
        batch_size=batch_size,
    )
    ctx = linear_replace_layers_ctx(model, fit_info["segment_transforms"])
    return ctx, fit_info


# ---------------------------------------------------------------------------
# Stage D — `GDPruner` (NeurIPS '26 — Zero-External-Data Self-Rollout Tail-Drift)
# ---------------------------------------------------------------------------

@torch.no_grad()
def _generate_self_rollout_trajectories(
    model: nn.Module,
    tokenizer: Any,
    seed_prompts: Sequence[str],
    *,
    gen_tokens: int,
    device: torch.device,
    batch_size: int = 4,
) -> list[dict[str, Any]]:
    """Greedily generate `gen_tokens` continuation tokens from minimal seed prompts using intact model."""
    pad_id = _pad_token_id(tokenizer)
    trajectories: list[dict[str, Any]] = []
    bs = max(1, int(batch_size))

    for i0 in range(0, len(seed_prompts), bs):
        batch_prompts = list(seed_prompts[i0 : i0 + bs])
        seqs = [tokenizer.encode(p, add_special_tokens=True) for p in batch_prompts]
        # Ensure every prompt has at least 1 token
        seqs = [s if s else [pad_id] for s in seqs]
        max_p = max(len(s) for s in seqs)

        inp = torch.full((len(seqs), max_p), pad_id, dtype=torch.long, device=device)
        mask = torch.zeros((len(seqs), max_p), dtype=torch.long, device=device)
        for bi, s in enumerate(seqs):
            inp[bi, max_p - len(s) :] = torch.tensor(s, dtype=torch.long, device=device)
            mask[bi, max_p - len(s) :] = 1

        # Greedy decoding forcing `min_new_tokens=gen_tokens` so every rollout has full tail length
        gen_out = model.generate(
            input_ids=inp,
            attention_mask=mask,
            max_new_tokens=int(gen_tokens),
            min_new_tokens=int(gen_tokens),
            do_sample=False,
            use_cache=True,
            pad_token_id=pad_id,
        )
        for bi, (p_str, orig_s) in enumerate(zip(batch_prompts, seqs)):
            full_ids = gen_out[bi, max_p - len(orig_s) :].detach().cpu().tolist()
            trajectories.append({
                "seed_prompt": p_str,
                "prompt_len": len(orig_s),
                "n_generated": max(0, len(full_ids) - len(orig_s)),
                "token_ids": [int(t) for t in full_ids],
            })
        del inp, mask, gen_out
    return trajectories


@torch.no_grad()
def _compute_tail_kl_drift(
    model: nn.Module,
    traj_batches: Sequence[dict[str, Any]],
    device: torch.device,
) -> float:
    """Compute mean forward KL `D_KL(p_intact || p_cand)` over cached tail generated positions."""
    kl_sum = 0.0
    tok_cnt = 0
    with torch.inference_mode():
        for tb in traj_batches:
            inp = tb["input_ids"].to(device, non_blocking=True)
            mask = tb["attention_mask"].to(device, non_blocking=True)
            tail_idx = tb["tail_logit_positions"].to(device, non_blocking=True)  # [B, T_tail]
            ref_lp = tb["ref_tail_logprobs"].to(device=device, dtype=torch.float32)  # [B, T_tail, V]

            logits = model(input_ids=inp, attention_mask=mask, use_cache=False).logits
            B, _, V = logits.shape
            gather_idx = tail_idx.unsqueeze(-1).expand(B, tail_idx.shape[1], V)
            cand_tail_lg = logits.gather(1, gather_idx).float()
            cand_lp = F.log_softmax(cand_tail_lg, dim=-1)

            ref_p = ref_lp.exp()
            kl = (ref_p * (ref_lp - cand_lp)).sum(dim=-1).clamp_min(0.0)
            kl_sum += float(kl.sum().item())
            tok_cnt += int(kl.numel())
            del inp, mask, tail_idx, ref_lp, logits, cand_tail_lg, cand_lp, ref_p, kl
    return float(kl_sum / max(tok_cnt, 1))


def select_gdpruner_greedy(
    model: nn.Module,
    tokenizer: Any,
    *,
    device: torch.device,
    k_15: int | None = None,
    k_25: int | None = None,
    n_prompts: int = 16,
    gen_tokens: int = 64,
    tail_tokens: int = 32,
    batch_size: int = 4,
    dry: bool = False,
) -> dict[str, Any]:
    """`GDPruner` (NeurIPS '26) — Zero-External-Data Self-Generated Rollout Tail-Drift Pruning.

    1. Generates `n_prompts` greedy self-rollouts of length `gen_tokens` from domain-neutral
       seed prompts using the intact model (0 external calibration text).
    2. Records intact next-token log-probabilities on the tail `tail_tokens` generated positions.
    3. Greedily selects layers `j in {1..L-2} \\ chosen` minimizing mean tail forward KL drift.
    """
    t0_total = time.time()
    n_L = len(_get_decoder_layers(model))
    if n_L < 3:
        raise ValueError(f"GDPruner requires L >= 3 layers, got L={n_L}")
    default_k15, default_k25 = compute_prune_counts(n_L)
    k15 = default_k15 if k_15 is None else int(k_15)
    k25 = default_k25 if k_25 is None else int(k_25)
    candidates = list(range(1, n_L - 1))
    k15 = min(k15, len(candidates))
    k25 = min(k25, len(candidates))

    eff_n_prompts = min(4, int(n_prompts)) if dry else int(n_prompts)
    eff_gen = min(16, int(gen_tokens)) if dry else int(gen_tokens)
    eff_tail = min(8, int(tail_tokens), eff_gen) if dry else min(int(tail_tokens), eff_gen)
    eff_bs = min(2, int(batch_size)) if dry else max(1, int(batch_size))

    prompts = list(GDPRUNER_SEED_PROMPTS[:eff_n_prompts])
    pad_id = _pad_token_id(tokenizer)

    # 1. Self-generated greedy rollouts from intact model
    t0_gen = time.time()
    trajectories = _generate_self_rollout_trajectories(
        model, tokenizer, prompts, gen_tokens=eff_gen, device=device, batch_size=eff_bs
    )
    rollout_gen_sec = round(time.time() - t0_gen, 2)

    # 2. Build padded rollout batches & cache intact tail log-probabilities
    t0_ref = time.time()
    traj_batches: list[dict[str, Any]] = []
    store_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    total_tail_positions = 0

    with torch.inference_mode():
        for i0 in range(0, len(trajectories), eff_bs):
            sub = trajectories[i0 : i0 + eff_bs]
            max_len = max(len(t["token_ids"]) for t in sub)
            bsz = len(sub)
            inp = torch.full((bsz, max_len), pad_id, dtype=torch.long)
            mask = torch.zeros((bsz, max_len), dtype=torch.long)
            tail_pos = torch.zeros((bsz, eff_tail), dtype=torch.long)

            for bi, tr in enumerate(sub):
                ids = tr["token_ids"]
                L_seq = len(ids)
                # Right-pad so position indices `0..L_seq-1` align naturally with sequence start
                inp[bi, :L_seq] = torch.tensor(ids, dtype=torch.long)
                mask[bi, :L_seq] = 1
                # Logit at position `p - 1` predicts token `ids[p]` for the last `eff_tail` tokens
                start_logit_pos = max(0, L_seq - eff_tail - 1)
                pos_list = [min(L_seq - 2, start_logit_pos + o) for o in range(eff_tail)]
                tail_pos[bi] = torch.tensor(pos_list, dtype=torch.long)

            inp_d = inp.to(device)
            mask_d = mask.to(device)
            tp_d = tail_pos.to(device)
            logits = model(input_ids=inp_d, attention_mask=mask_d, use_cache=False).logits
            B, _, V = logits.shape
            g_idx = tp_d.unsqueeze(-1).expand(B, eff_tail, V)
            ref_tail_lp = F.log_softmax(logits.gather(1, g_idx).float(), dim=-1).to(dtype=store_dtype).cpu()
            total_tail_positions += int(bsz * eff_tail)

            traj_batches.append({
                "input_ids": inp,
                "attention_mask": mask,
                "tail_logit_positions": tail_pos,
                "ref_tail_logprobs": ref_tail_lp,
            })
            del inp_d, mask_d, tp_d, logits

    ref_cache_sec = round(time.time() - t0_ref, 2)
    intact_self_kl = _compute_tail_kl_drift(model, traj_batches, device)

    # 3. Greedy selection minimizing tail KL drift
    t0_greedy = time.time()
    chosen: list[int] = []
    trace: list[dict[str, Any]] = []

    for step in range(1, k25 + 1):
        t_st = time.time()
        rem = [j for j in candidates if j not in chosen]
        cand_kls: dict[int, float] = {}
        with bypass_layers_ctx(model, sorted(chosen)):
            for j in rem:
                with bypass_layers_ctx(model, [j]):
                    cand_kls[j] = _compute_tail_kl_drift(model, traj_batches, device)

        best_j = min(rem, key=lambda j: (float(cand_kls[j]), int(j)))
        best_kl = float(cand_kls[best_j])
        chosen.append(int(best_j))
        trace.append({
            "step": int(step),
            "chosen_layer": int(best_j),
            "chosen_tail_kl": float(best_kl),
            "pruned_set": list(chosen),
            "remaining_tail_kl": {str(j): round(float(cand_kls[j]), 6) for j in rem},
            "step_elapsed_sec": round(time.time() - t_st, 2),
        })
        print(
            f"    [StageD GDPruner | step {step}/{k25}] chosen=L{best_j} "
            f"tail_kl={best_kl:.5f} ({trace[-1]['step_elapsed_sec']:.1f}s)",
            flush=True,
        )

    greedy_sec = round(time.time() - t0_greedy, 2)
    total_sec = round(time.time() - t0_total, 2)
    del traj_batches

    l15 = list(chosen[:k15])
    l25 = list(chosen[:k25])
    return {
        "method": "gdpruner_greedy",
        "n_layers": int(n_L),
        "candidate_layers": candidates,
        "n_seed_prompts": len(prompts),
        "gen_tokens": int(eff_gen),
        "tail_tokens": int(eff_tail),
        "total_tail_positions": int(total_tail_positions),
        "intact_self_kl": float(intact_self_kl),
        "order_k25": list(chosen),
        "layers_15": l15,
        "layers_25": l25,
        "pruned_15": sorted(l15),
        "pruned_25": sorted(l25),
        "mean_depth_15": round(compute_mean_depth(l15, n_L), 4),
        "mean_depth_25": round(compute_mean_depth(l25, n_L), 4),
        "middle_core_share_15": round(compute_middle_core_share(l15, n_L), 4),
        "middle_core_share_25": round(compute_middle_core_share(l25, n_L), 4),
        "rollout_gen_elapsed_sec": float(rollout_gen_sec),
        "ref_cache_elapsed_sec": float(ref_cache_sec),
        "greedy_select_elapsed_sec": float(greedy_sec),
        "selection_elapsed_sec": float(total_sec),
        "greedy_trace": trace,
    }


# ---------------------------------------------------------------------------
# Stage E — `LongPPL` (ICLR '25, arXiv:2410.23771) Half-1 / Half-2 Diagnostic
# ---------------------------------------------------------------------------

def _extract_long_windows(
    tokenizer: Any,
    long_texts: Sequence[str],
    *,
    long_len: int,
    n_windows: int,
) -> list[list[int]]:
    """Tokenize `long_texts` into `n_windows` non-overlapping long windows of length `long_len`."""
    joined = "\n\n".join(str(t) for t in long_texts if str(t).strip())
    ids = tokenizer.encode(joined, add_special_tokens=False)
    if len(ids) < long_len:
        reps = max(2, (long_len * n_windows) // max(1, len(ids)) + 1)
        ids = ids * reps
    max_w = len(ids) // long_len
    n_take = min(int(n_windows), max(1, max_w))
    step = max(long_len, (len(ids) - long_len) // max(1, n_take)) if n_take > 1 else long_len
    windows: list[list[int]] = []
    for wi in range(n_take):
        st = min(wi * step, max(0, len(ids) - long_len))
        windows.append([int(t) for t in ids[st : st + long_len]])
    return windows


@torch.no_grad()
def _compute_window_long_logprobs(
    model: nn.Module,
    window_ids: Sequence[int],
    device: torch.device,
) -> Tensor:
    """Compute exact per-token log P(x_i | x_<i) for `i = 1..L-1` in float32 (length `L-1`)."""
    inp = torch.tensor([window_ids], dtype=torch.long, device=device)
    with torch.inference_mode():
        logits = model(input_ids=inp, use_cache=False).logits[0, :-1, :].float()  # [L-1, V]
        targets = inp[0, 1:]
        lp = F.log_softmax(logits, dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    out = lp.detach().cpu()
    del inp, logits, targets, lp
    return out


@torch.no_grad()
def _compute_window_short_logprobs(
    model: nn.Module,
    window_ids: Sequence[int],
    *,
    short_len: int,
    device: torch.device,
    batch_size: int = 16,
) -> Tensor:
    """Compute strided short-context log P(x_i | s_i) for `i = short_len..L-1` (strictly <= short_len ctx).

    Uses windows of length `short_len` with stride `half = max(1, short_len // 2)` so every
    evaluated token `i >= short_len` receives short context in `[half, short_len - 1]`.
    Returns a float32 tensor of shape `[L - 1]` (entries `< short_len - 1` filled with `nan`).
    """
    L = len(window_ids)
    short_len = int(short_len)
    half = max(1, short_len // 2)
    short_lp = torch.full((L - 1,), float("nan"), dtype=torch.float32)

    # Collect (chunk_ids, slice_start_in_chunk, target_start_global_idx, count)
    tasks: list[tuple[list[int], int, int, int]] = []
    t_start = short_len
    while t_start < L:
        t_end = min(L, t_start + half)
        win_start = t_start - half
        chunk = list(window_ids[win_start:t_end])
        # Target token `window_ids[t_start + o]` is at chunk index `half + o`, predicted by logit `half + o - 1`
        tasks.append((chunk, half - 1, t_start - 1, t_end - t_start))
        t_start = t_end

    if not tasks:
        return short_lp

    # Group by identical chunk length for exact zero-pad batching
    by_len: dict[int, list[tuple[list[int], int, int, int]]] = {}
    for tk in tasks:
        by_len.setdefault(len(tk[0]), []).append(tk)

    bs = max(1, int(batch_size))
    with torch.inference_mode():
        for _clen, group in by_len.items():
            for i0 in range(0, len(group), bs):
                sub = group[i0 : i0 + bs]
                inp = torch.tensor([x[0] for x in sub], dtype=torch.long, device=device)
                logits = model(input_ids=inp, use_cache=False).logits[:, :-1, :].float()
                targets = inp[:, 1:]
                logp = F.log_softmax(logits, dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1).cpu()
                for bi, (_ch, loc_off, glob_off, cnt) in enumerate(sub):
                    short_lp[glob_off : glob_off + cnt] = logp[bi, loc_off : loc_off + cnt]
                del inp, logits, targets, logp
    return short_lp


@torch.no_grad()
def compute_longppl_reference_cache(
    ref_model: nn.Module,
    tokenizer: Any,
    long_texts: Sequence[str],
    *,
    device: torch.device,
    long_len: int = 2048,
    short_len: int = 64,
    n_windows: int = 4,
    alpha: float = 2.0,
    beta: float = -2.0,
    min_key_tokens: int = 32,
    short_batch_size: int = 16,
    dry: bool = False,
) -> dict[str, Any]:
    """Build exact `LongPPL` (ICLR '25) key-token reference cache using intact BF16 parent as oracle `theta_0`.

    Computes `LCL(x_i) = log P_{theta_0}(x_i | l_i)` and `LSD(x_i) = LCL(x_i) - log P_{theta_0}(x_i | s_i)`
    across `n_windows x long_len` windows, selecting key tokens satisfying `LSD >= alpha` and `LCL >= beta`
    (with deterministic top-LSD fallback if fewer than `min_key_tokens` survive).
    """
    t0 = time.time()
    eff_long_len = min(64, int(long_len)) if dry else int(long_len)
    eff_short_len = min(16, int(short_len), eff_long_len // 2) if dry else int(short_len)
    eff_n_windows = min(2, int(n_windows)) if dry else int(n_windows)
    eff_min_keys = min(8, int(min_key_tokens)) if dry else int(min_key_tokens)

    # Respect architecture max position embeddings defensively (e.g. OLMo-2 max_pos=4096)
    max_pos = getattr(getattr(ref_model, "config", None), "max_position_embeddings", None)
    if isinstance(max_pos, int) and max_pos > 128:
        eff_long_len = min(eff_long_len, max_pos - 64)

    windows = _extract_long_windows(
        tokenizer, long_texts, long_len=eff_long_len, n_windows=eff_n_windows
    )

    lcl_list: list[Tensor] = []
    short_list: list[Tensor] = []
    lsd_list: list[Tensor] = []
    valid_list: list[Tensor] = []

    for win in windows:
        lcl = _compute_window_long_logprobs(ref_model, win, device=device)
        slp = _compute_window_short_logprobs(
            ref_model, win, short_len=eff_short_len, device=device, batch_size=short_batch_size
        )
        lsd = lcl - slp
        valid = torch.isfinite(lsd)
        lcl_list.append(lcl)
        short_list.append(slp)
        lsd_list.append(lsd)
        valid_list.append(valid)

    # Pool across windows to determine exact key-token masks
    all_lcl = torch.cat(lcl_list)
    all_lsd = torch.cat(lsd_list)
    all_valid = torch.cat(valid_list)
    n_valid = int(all_valid.sum().item())

    raw_key_mask = all_valid & (all_lsd >= float(alpha)) & (all_lcl >= float(beta))
    n_raw_keys = int(raw_key_mask.sum().item())
    fallback_used = False

    if n_raw_keys >= eff_min_keys:
        final_key_mask = raw_key_mask
    else:
        fallback_used = True
        k_need = min(eff_min_keys, max(1, n_valid))
        cand_mask = all_valid & (all_lcl >= float(beta))
        if int(cand_mask.sum().item()) < k_need:
            cand_mask = all_valid
        scores = torch.where(cand_mask, all_lsd, torch.tensor(-1e9, dtype=torch.float32))
        top_idx = torch.topk(scores, k=k_need).indices
        final_key_mask = torch.zeros_like(all_valid)
        final_key_mask[top_idx] = True

    # Slice flat mask back per window
    key_masks: list[Tensor] = []
    key_weights: list[Tensor] = []
    off = 0
    for lcl, lsd in zip(lcl_list, lsd_list):
        sz = lcl.numel()
        km = final_key_mask[off : off + sz]
        kw = torch.where(km, lsd.clamp_min(1e-4), torch.zeros_like(lsd))
        key_masks.append(km)
        key_weights.append(kw)
        off += sz

    # Reference model's own LongPPL and full-window PPL
    key_nlls = -all_lcl[final_key_mask]
    ref_long_nll = float(key_nlls.mean().item())
    ref_longppl = float(math.exp(min(ref_long_nll, 20.0)))

    flat_w = torch.cat(key_weights)[final_key_mask]
    ref_w_nll = float((key_nlls * flat_w).sum().item() / max(float(flat_w.sum().item()), 1e-12))
    ref_longppl_w = float(math.exp(min(ref_w_nll, 20.0)))

    ref_full_nll = float((-all_lcl[all_valid]).mean().item())
    ref_full_ppl = float(math.exp(min(ref_full_nll, 20.0)))

    return {
        "windows": windows,
        "key_masks": key_masks,
        "key_weights": key_weights,
        "valid_masks": valid_list,
        "long_len": int(eff_long_len),
        "short_len": int(eff_short_len),
        "n_windows": len(windows),
        "alpha": float(alpha),
        "beta": float(beta),
        "n_valid_tokens": int(n_valid),
        "n_raw_key_tokens": int(n_raw_keys),
        "n_key_tokens": int(final_key_mask.sum().item()),
        "key_token_fraction": round(float(final_key_mask.sum().item()) / max(n_valid, 1), 6),
        "fallback_used": bool(fallback_used),
        "ref_long_nll": float(ref_long_nll),
        "ref_longppl": float(ref_longppl),
        "ref_longppl_weighted": float(ref_longppl_w),
        "ref_full_long_ppl": float(ref_full_ppl),
        "mean_key_lsd": round(float(all_lsd[final_key_mask].mean().item()), 4),
        "cache_build_sec": round(time.time() - t0, 2),
    }


@torch.no_grad()
def eval_longppl_candidate(
    cand_model: nn.Module,
    ref_cache: Mapping[str, Any],
    *,
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate candidate model `LongPPL`, LSD-weighted `LongPPL`, and full long-window PPL."""
    t0 = time.time()
    key_nll_sum = 0.0
    key_cnt = 0
    w_nll_sum = 0.0
    w_sum = 0.0
    full_nll_sum = 0.0
    full_cnt = 0

    for win, km, kw, vm in zip(
        ref_cache["windows"],
        ref_cache["key_masks"],
        ref_cache["key_weights"],
        ref_cache["valid_masks"],
    ):
        cand_lp = _compute_window_long_logprobs(cand_model, win, device=device)
        cand_nll = -cand_lp
        if bool(km.any().item()):
            kn = cand_nll[km]
            key_nll_sum += float(kn.sum().item())
            key_cnt += int(kn.numel())
            w_sub = kw[km]
            w_nll_sum += float((kn * w_sub).sum().item())
            w_sum += float(w_sub.sum().item())
        if bool(vm.any().item()):
            fn = cand_nll[vm]
            full_nll_sum += float(fn.sum().item())
            full_cnt += int(fn.numel())

    mean_key_nll = key_nll_sum / max(key_cnt, 1)
    mean_w_nll = w_nll_sum / max(w_sum, 1e-12)
    mean_full_nll = full_nll_sum / max(full_cnt, 1)

    longppl = float(math.exp(min(mean_key_nll, 20.0)))
    longppl_w = float(math.exp(min(mean_w_nll, 20.0)))
    full_ppl = float(math.exp(min(mean_full_nll, 20.0)))

    ref_lppl = float(ref_cache["ref_longppl"])
    ref_full_ppl = float(ref_cache["ref_full_long_ppl"])
    log_longppl = float(math.log(max(longppl, 1e-9)))
    ref_log_longppl = float(math.log(max(ref_lppl, 1e-9)))

    return {
        "longppl": float(longppl),
        "log_longppl": float(log_longppl),
        "longppl_ratio": float(longppl / max(ref_lppl, 1e-9)),
        "delta_log_longppl": float(log_longppl - ref_log_longppl),
        "longppl_weighted": float(longppl_w),
        "full_long_ppl": float(full_ppl),
        "full_long_ppl_ratio": float(full_ppl / max(ref_full_ppl, 1e-9)),
        "n_key_tokens": int(key_cnt),
        "n_valid_tokens": int(full_cnt),
        "elapsed_sec": round(time.time() - t0, 2),
    }


def _load_saved_metrics_for_target(
    target: Mapping[str, Any],
    *,
    repo_root: Path = _REPO_ROOT,
    results_root: Path | None = DEFAULT_RESULTS_ROOT,
) -> dict[str, float | None]:
    """Load saved downstream & diagnostic metrics from checkpoint JSON if present on disk."""
    cand_path = repo_root / str(target["rel_path"])
    if not cand_path.exists() and results_root is not None and target.get("rel_to_results"):
        alt = results_root / str(target["rel_to_results"])
        if alt.exists():
            cand_path = alt
    if not cand_path.exists():
        return {}
    try:
        raw = json.loads(cand_path.read_text())
    except Exception:
        return {}
    out: dict[str, float | None] = {}
    for k in (
        "heldout_downstream_mean",
        "heldout_gsm8k_acc",
        "heldout_arc_acc",
        "heldout_passkey_2k_acc",
        "heldout_multikey_3k_acc",
        "mchi_det",
        "mchi_v2",
        "mchi_sym",
        "wt2_ppl",
        "token_kld",
        "margin_shrinkage_1_minus_c",
    ):
        if raw.get(k) is not None:
            out[k] = float(raw[k])
    return out


def compute_stage_e_correlations(entries: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute pooled and Parent-FE Spearman `rho` comparing `LongPPL` vs `M-CHI-det`, `WT2-PPL`, `Token-KLD`, `TwoAxis_n1`."""
    valid_rows = [
        e for e in entries
        if not e.get("error")
        and isinstance(e.get("longppl_eval"), Mapping)
        and isinstance(e.get("saved_metrics"), Mapping)
        and e["saved_metrics"].get("heldout_downstream_mean") is not None
    ]
    if not valid_rows:
        return {"n_joined": 0, "by_experiment": {}, "overall": {}}

    def _corr_block(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        y_down = [float(r["saved_metrics"]["heldout_downstream_mean"]) for r in rows]
        parents = [str(r["parent_repo"]) for r in rows]

        # Higher diagnostic score = worse degradation -> expect negative Spearman vs downstream
        # (we also report `-score` so positive rho = higher agreement with downstream accuracy!)
        metrics: dict[str, list[float]] = {
            "neg_longppl": [-float(r["longppl_eval"]["longppl"]) for r in rows],
            "neg_delta_log_longppl": [-float(r["longppl_eval"]["delta_log_longppl"]) for r in rows],
            "neg_longppl_weighted": [-float(r["longppl_eval"]["longppl_weighted"]) for r in rows],
            "neg_full_long_ppl": [-float(r["longppl_eval"]["full_long_ppl"]) for r in rows],
        }
        for mk, sign in (("mchi_det", 1.0), ("wt2_ppl", -1.0), ("token_kld", -1.0)):
            vals = [
                sign * float(r["saved_metrics"][mk])
                if r["saved_metrics"].get(mk) is not None
                else float("nan")
                for r in rows
            ]
            metrics[mk if sign > 0 else f"neg_{mk}"] = vals

        # Parameter-free TwoAxis_n1 rank average: rank(mchi_det) + rank(-token_kld)
        mchi_arr = np.asarray(
            [
                float(r["saved_metrics"]["mchi_det"])
                if r["saved_metrics"].get("mchi_det") is not None
                else float("nan")
                for r in rows
            ],
            dtype=np.float64,
        )
        kld_arr = np.asarray(
            [
                float(r["saved_metrics"]["token_kld"])
                if r["saved_metrics"].get("token_kld") is not None
                else float("nan")
                for r in rows
            ],
            dtype=np.float64,
        )
        both_ok = np.isfinite(mchi_arr) & np.isfinite(kld_arr)
        two_axis = np.full(len(rows), float("nan"), dtype=np.float64)
        if int(both_ok.sum()) >= 3:
            r_m = sp_stats.rankdata(mchi_arr[both_ok])
            r_k = sp_stats.rankdata(-kld_arr[both_ok])
            two_axis[both_ok] = 0.5 * (r_m + r_k)
        metrics["two_axis_n1"] = two_axis.tolist()

        out_b: dict[str, Any] = {"n": len(rows)}
        for name, x_vals in metrics.items():
            out_b[name] = {
                "pooled": _safe_spearman(x_vals, y_down),
                "parent_fe": _parent_fe_spearman(x_vals, y_down, parents),
            }
        return out_b

    by_exp: dict[str, Any] = {}
    for exp_g in sorted(set(str(r["experiment"]) for r in valid_rows)):
        sub = [r for r in valid_rows if str(r["experiment"]) == exp_g]
        by_exp[exp_g] = _corr_block(sub)
    half1 = [r for r in valid_rows if str(r["experiment"]) in ("exp20b", "exp20c1")]
    if half1:
        by_exp["half1_combined"] = _corr_block(half1)

    return {
        "n_joined": len(valid_rows),
        "overall": _corr_block(valid_rows),
        "by_experiment": by_exp,
    }


def run_stage_e_longppl(
    out_dir: Path,
    *,
    stage_e_models: Sequence[str],
    collections_filter: Sequence[str] | None,
    results_root: Path | None,
    manifest_path: Path | None,
    long_len: int,
    short_len: int,
    n_windows: int,
    alpha: float,
    beta: float,
    prune_hf_cache: bool,
    device: torch.device,
    compute_dtype: torch.dtype,
    resume: bool,
    s3_sync_prefix: str | None,
    dry: bool,
    parent_loader: Callable[[str, torch.device, torch.dtype], tuple[nn.Module, Any]] | None = None,
    external_hf_loader: Callable[[str, torch.device], nn.Module] | None = None,
    bnb_loader: Callable[[str, str, torch.device, torch.dtype], nn.Module] | None = None,
) -> dict[str, Any]:
    """Run Stage E (`LongPPL`) single-parent-load head-to-head across Half-1 & Half-2 checkpoints."""
    t0 = time.time()
    stage_dir = out_dir / "stage_e_longppl"
    stage_dir.mkdir(parents=True, exist_ok=True)

    parent_repos_filter: list[str] | None = None
    if not dry and stage_e_models:
        parent_repos_filter = [
            str(HELDOUT_MODELS[mk]["repo_id"])
            for mk in stage_e_models
            if mk in HELDOUT_MODELS
        ]

    targets = resolve_rescore_targets(
        results_root=results_root,
        manifest_path=manifest_path,
        collections_filter=collections_filter,
        parent_repos_filter=parent_repos_filter,
        dry=dry,
        custom_results_root_supplied=False,
    )
    if not targets:
        return {
            "stage": "E",
            "n_targets": 0,
            "entries": [],
            "correlations": {"n_joined": 0},
            "elapsed_sec": 0.0,
        }

    by_parent: dict[str, list[dict[str, Any]]] = {}
    for t in targets:
        by_parent.setdefault(str(t["parent_repo"]), []).append(t)

    eval_by_parent_sig: dict[tuple[str, str], dict[str, Any]] = {}
    ref_meta_by_parent: dict[str, dict[str, Any]] = {}

    for p_idx, (parent_repo, p_targets) in enumerate(by_parent.items()):
        parent_slug = _slugify_repo(parent_repo)
        cache_path = stage_dir / f"longppl_parent_{parent_slug}.json"

        unique_sigs: list[tuple[str, Any]] = []
        seen_s: set[tuple[str, Any]] = set()
        for t in p_targets:
            sk = _signature_key(t["eval_kind"], t["eval_arg"])
            if sk not in seen_s:
                seen_s.add(sk)
                unique_sigs.append(sk)
        req_skeys = [_serialize_sig_key(sk) for sk in unique_sigs]

        cached_map: dict[str, dict[str, Any]] = {}
        cached_ref_meta: dict[str, Any] = {}
        if resume and cache_path.exists():
            try:
                pdoc = json.loads(cache_path.read_text())
                cached_map = dict(pdoc.get("evaluations", {}))
                cached_ref_meta = dict(pdoc.get("ref_cache_meta", {}))
            except Exception:
                cached_map = {}

        if resume and all(ss in cached_map and not cached_map[ss].get("error") for ss in req_skeys):
            for ss in req_skeys:
                eval_by_parent_sig[(parent_repo, ss)] = cached_map[ss]
            ref_meta_by_parent[parent_repo] = cached_ref_meta
            print(
                f"  [StageE RESUME | {parent_repo}] Loaded {len(req_skeys)} LongPPL evals from {cache_path.name}",
                flush=True,
            )
            continue

        print(
            f"\n  ======== [StageE LongPPL] Parent {p_idx+1}/{len(by_parent)}: {parent_repo} "
            f"({len(p_targets)} ckpts -> {len(unique_sigs)} unique evals) ========",
            flush=True,
        )
        is_dry_repo = dry or parent_repo.startswith("dry://")

        if parent_loader is not None:
            parent_model, tok = parent_loader(parent_repo, device, compute_dtype)
        elif is_dry_repo:
            parent_model, tok = make_dry_pruning_model(device, num_layers=8, seed=20601 + p_idx * 19)
        else:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            tok = AutoTokenizer.from_pretrained(parent_repo)
            parent_model = AutoModelForCausalLM.from_pretrained(
                parent_repo,
                dtype=compute_dtype,
                low_cpu_mem_usage=True,
                device_map={"": device},
            ).eval()

        wt2_corpus = _load_wt2_only_corpus(tok, dry=is_dry_repo)
        lppl_ref = compute_longppl_reference_cache(
            parent_model,
            tok,
            wt2_corpus["wt2_texts"],
            device=device,
            long_len=long_len,
            short_len=short_len,
            n_windows=n_windows,
            alpha=alpha,
            beta=beta,
            dry=is_dry_repo,
        )
        ref_meta = {
            k: v
            for k, v in lppl_ref.items()
            if k not in ("windows", "key_masks", "key_weights", "valid_masks")
        }
        ref_meta_by_parent[parent_repo] = ref_meta
        print(
            f"    [LongPPL Ref] ref_longppl={ref_meta['ref_longppl']:.3f} full_ppl={ref_meta['ref_full_long_ppl']:.3f} "
            f"keys={ref_meta['n_key_tokens']}/{ref_meta['n_valid_tokens']} ({100*ref_meta['key_token_fraction']:.2f}%, "
            f"fallback={ref_meta['fallback_used']}, {ref_meta['cache_build_sec']}s)",
            flush=True,
        )

        resident_sigs = [sk for sk in unique_sigs if sk[0] in ("intact", "inplace_regime", "bypass_mask")]
        bnb_sigs = [sk for sk in unique_sigs if sk[0] == "bnb_quant"]
        ext_sigs = [sk for sk in unique_sigs if sk[0] == "external_hf"]

        need_shortgpt = any(
            sk[0] == "inplace_regime" and str(sk[1]).startswith("shortgpt_")
            for sk in resident_sigs
        )
        shortgpt_order = (
            compute_shortgpt_layer_order(parent_model, tok, wt2_corpus["wt2_texts"], device=device)
            if need_shortgpt
            else None
        )

        eval_map: dict[str, dict[str, Any]] = dict(cached_map)

        for sk in resident_sigs:
            skey = _serialize_sig_key(sk)
            if resume and skey in eval_map and not eval_map[skey].get("error"):
                continue
            kind, arg = sk
            try:
                if kind == "intact":
                    out_l = eval_longppl_candidate(parent_model, lppl_ref, device=device)
                elif kind == "inplace_regime":
                    with apply_exp20b_regime(parent_model, str(arg), shortgpt_order=shortgpt_order):
                        out_l = eval_longppl_candidate(parent_model, lppl_ref, device=device)
                elif kind == "bypass_mask":
                    with bypass_layers_ctx(parent_model, list(arg)):
                        out_l = eval_longppl_candidate(parent_model, lppl_ref, device=device)
                else:
                    raise ValueError(f"Unexpected eval_kind {kind!r}")
                eval_map[skey] = strip_non_json(out_l)
            except Exception as exc:
                eval_map[skey] = {"error": f"{type(exc).__name__}: {exc}"}

        dry_template = copy.deepcopy(parent_model) if (is_dry_repo and (bnb_sigs or ext_sigs)) else None
        del parent_model
        _cleanup()

        atomic_write_json(
            cache_path,
            strip_non_json({
                "parent_repo": parent_repo,
                "ref_cache_meta": ref_meta,
                "evaluations": eval_map,
            }),
        )
        sync_dir_to_s3(out_dir, s3_sync_prefix)

        for b_idx, sk in enumerate(bnb_sigs):
            skey = _serialize_sig_key(sk)
            if resume and skey in eval_map and not eval_map[skey].get("error"):
                continue
            _, reg = sk
            qmodel: nn.Module | None = None
            try:
                if bnb_loader is not None:
                    qmodel = bnb_loader(parent_repo, str(reg), device, compute_dtype)
                elif is_dry_repo:
                    assert dry_template is not None
                    qmodel = _make_dry_hf_child(dry_template, tag="dry_hf_w4", seed=20651 + b_idx * 11)
                else:
                    qmodel = _load_separate_quant_model(
                        {"repo_id": parent_repo, "fp8_repo_id": None},
                        str(reg),
                        device=device,
                        compute_dtype=compute_dtype,
                    )
                eval_map[skey] = strip_non_json(eval_longppl_candidate(qmodel, lppl_ref, device=device))
            except Exception as exc:
                eval_map[skey] = {"error": f"{type(exc).__name__}: {exc}"}
            finally:
                if qmodel is not None:
                    del qmodel
                _cleanup()

        if prune_hf_cache and not is_dry_repo:
            prune_hf_repo_cache(parent_repo)

        for e_idx, sk in enumerate(ext_sigs):
            skey = _serialize_sig_key(sk)
            if resume and skey in eval_map and not eval_map[skey].get("error"):
                continue
            _, child_repo = sk
            cmodel: nn.Module | None = None
            try:
                if external_hf_loader is not None:
                    cmodel = external_hf_loader(str(child_repo), device)
                elif is_dry_repo:
                    assert dry_template is not None
                    cmodel = _make_dry_hf_child(dry_template, tag="dry_hf_w4", seed=20681 + e_idx * 13)
                else:
                    cmodel = _load_external_hf_model_safe(str(child_repo), device=device)
                eval_map[skey] = strip_non_json(eval_longppl_candidate(cmodel, lppl_ref, device=device))
            except Exception as exc:
                eval_map[skey] = {"error": f"{type(exc).__name__}: {exc}"}
            finally:
                if cmodel is not None:
                    del cmodel
                _cleanup()
                if prune_hf_cache and not is_dry_repo and str(child_repo) != parent_repo:
                    prune_hf_repo_cache(str(child_repo))

        del lppl_ref
        if dry_template is not None:
            del dry_template
        _cleanup()

        atomic_write_json(
            cache_path,
            strip_non_json({
                "parent_repo": parent_repo,
                "ref_cache_meta": ref_meta,
                "evaluations": eval_map,
            }),
        )
        sync_dir_to_s3(out_dir, s3_sync_prefix)

        for ss in req_skeys:
            eval_by_parent_sig[(parent_repo, ss)] = eval_map[ss]

    entries: list[dict[str, Any]] = []
    for t in targets:
        sk = _serialize_sig_key(_signature_key(t["eval_kind"], t["eval_arg"]))
        res = eval_by_parent_sig[(str(t["parent_repo"]), sk)]
        saved_m = _load_saved_metrics_for_target(t, results_root=results_root)
        entry: dict[str, Any] = {
            "rel_path": t["rel_path"],
            "collection": t["collection"],
            "experiment": t["experiment"],
            "parent_repo": t["parent_repo"],
            "model_key": t["model_key"],
            "variant_or_method": t["variant_or_method"],
            "eval_kind": t["eval_kind"],
            "eval_arg": t["eval_arg"],
            "saved_metrics": saved_m,
        }
        if res.get("error"):
            entry["error"] = res["error"]
            entry["longppl_eval"] = None
        else:
            entry["error"] = None
            entry["longppl_eval"] = res
        entries.append(entry)

    corrs = compute_stage_e_correlations(entries)
    stage_e_doc = {
        "schema_version": SCHEMA_VERSION,
        "stage": "E",
        "long_len": int(long_len),
        "short_len": int(short_len),
        "n_windows": int(n_windows),
        "alpha": float(alpha),
        "beta": float(beta),
        "n_targets": len(entries),
        "n_valid": sum(1 for e in entries if not e.get("error")),
        "n_errors": sum(1 for e in entries if e.get("error")),
        "ref_meta_by_parent": ref_meta_by_parent,
        "correlations": corrs,
        "entries": entries,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    atomic_write_json(stage_dir / "stage_e_longppl_ledger.json", strip_non_json(stage_e_doc))
    sync_dir_to_s3(out_dir, s3_sync_prefix)
    return stage_e_doc


# ---------------------------------------------------------------------------
# Unified Healing Helper for Stages A, B, D (`disjoint_haystack=True`, 0.0 Drift)
# ---------------------------------------------------------------------------

def _heal_25pct_and_evaluate(
    model: nn.Module,
    tokenizer: Any,
    *,
    snapshot: WeightSnapshot,
    model_key: str,
    repo_id: str,
    arch_family: str,
    n_layers: int,
    method: str,
    pruned_layers_ordered: Sequence[int],
    before_rec: Mapping[str, Any],
    intact_rec: Mapping[str, Any],
    ref_cache: Mapping[str, Any],
    corpora: Mapping[str, Any],
    train_chunks: Sequence[Any],
    heal_data_meta: Mapping[str, Any],
    heal_mix: str,
    heal_steps: int,
    heal_grad_accum: int,
    heal_batch_size: int,
    heal_lr: float,
    lora_r: int,
    lora_alpha: float,
    grad_checkpointing: bool,
    device: torch.device,
    n_pk: int,
    n_mk_pk: int,
    dry: bool,
) -> dict[str, Any]:
    """Run 200-step LoRA healing on a 25%-pruned mask, evaluate with `disjoint_haystack=True`, and restore `0.0` drift."""
    pruned_sorted = sorted(set(int(x) for x in pruned_layers_ordered))
    try:
        train_stats = run_lora_recovery_healing(
            model,
            pruned_layers=pruned_sorted,
            train_chunks=train_chunks,
            device=device,
            steps=heal_steps,
            grad_accum=heal_grad_accum,
            batch_size=heal_batch_size,
            lr=heal_lr,
            weight_decay=0.0,
            grad_clip=1.0,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            target_modules=LORA_TARGET_MODULES,
            init_seed=HEAL_INIT_SEED,
            grad_checkpointing=grad_checkpointing,
            heal_mix=heal_mix,
        )
        after_rec = _evaluate_disjoint_ckpt(
            model,
            tokenizer,
            model_key=model_key,
            repo_id=repo_id,
            arch_family=arch_family,
            n_layers=n_layers,
            method=f"{method}__healed",
            prune_pct=25,
            pruned_layers_ordered=pruned_layers_ordered,
            ref_cache=ref_cache,
            corpora=corpora,
            intact_rec=intact_rec,
            selection_elapsed_sec=float(train_stats["train_elapsed_sec"]),
            device=device,
            n_pk=n_pk,
            n_mk_pk=n_mk_pk,
            dry=dry,
        )
    finally:
        restore_drift = snapshot.restore(model)
        _cleanup()

    assert restore_drift == 0.0, f"Non-zero LoRA weight restore drift after {model_key}/{method}: {restore_drift}"
    train_stats["restore_max_abs_drift"] = float(restore_drift)
    train_stats["dataset"] = str(heal_data_meta["dataset"])
    train_stats["prompt_masked"] = bool(heal_data_meta.get("prompt_masked", False))
    h_deltas = compute_healing_deltas(before_rec, after_rec, intact_rec)

    return {
        "schema_version": SCHEMA_VERSION,
        "model_key": model_key,
        "repo_id": repo_id,
        "arch_family": arch_family,
        "n_layers": int(n_layers),
        "method": method,
        "heal_mode": "lora",
        "heal_mix": str(heal_mix),
        "disjoint_haystack": True,
        "prune_pct": 25,
        "n_pruned_layers": len(pruned_sorted),
        "pruned_layers_ordered": [int(x) for x in pruned_layers_ordered],
        "pruned_layers_sorted": pruned_sorted,
        "mean_depth": round(compute_mean_depth(pruned_sorted, n_layers), 4),
        "middle_core_share_030_062": round(compute_middle_core_share(pruned_sorted, n_layers), 4),
        "before": dict(before_rec),
        "after": after_rec,
        "healing_deltas": h_deltas,
        "training": train_stats,
        "before_downstream_mean": float(before_rec["heldout_downstream_mean"]),
        "after_downstream_mean": float(after_rec["heldout_downstream_mean"]),
        "before_gsm8k_acc": float(before_rec["heldout_gsm8k_acc"]),
        "after_gsm8k_acc": float(after_rec["heldout_gsm8k_acc"]),
        "heal_delta_downstream_pp": float(h_deltas["delta_downstream_pp"]),
        "heal_delta_gsm8k_pp": float(h_deltas["delta_gsm8k_pp"]),
    }


# ---------------------------------------------------------------------------
# Summary Rendering & Main Orchestrator
# ---------------------------------------------------------------------------

def render_exp20f_markdown(summary: Mapping[str, Any]) -> str:
    lines = [
        "# Exp 20F — SOTA Head-to-Head & Confound-Closure Kill-Tests (Stages A–E)",
        f"- Models: `{summary['models']}` | Stages: `{summary['stages']}` | Dry: `{summary['dry']}`",
        f"- Disjoint Haystack: `True` (`wt2_texts[240:]`, zero overlap with `wt2_texts[:240]`)",
        f"- SLEB Config: `n_chunks={summary['sleb_config']['n_chunks']}`, `seq_len={summary['sleb_config']['seq_len']}`, `batch_size={summary['sleb_config']['batch_size']}` (`WT2-train`)",
        f"- Healing Config: `heal_mix={summary['heal_config']['heal_mix']}`, `steps={summary['heal_config']['steps']}`",
        "",
    ]

    for mkey, mdoc in summary.get("per_model", {}).items():
        lines.append(f"## Model: `{mkey}` (`L={mdoc['n_layers']}`, `k_15={mdoc['k_15']}`, `k_25={mdoc['k_25']}`)")
        rows = mdoc.get("zero_repair_checkpoints", [])
        if rows:
            lines += [
                "| Stage | Method | Prune | MeanDepth | MidCore | GSM8K | ARC | PK-2K | MK-3K | Down4 | WT2-PPL | Token-KLD | M-CHI-det | Sel (s) |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
            for r in rows:
                lines.append(
                    f"| `{r.get('stage', '')}` | `{r['method']}` | `{r['prune_pct']}%` | "
                    f"`{r.get('mean_depth', 0.0):.3f}` | `{100*r.get('middle_core_share_030_062', 0.0):4.1f}%` | "
                    f"`{100*r['heldout_gsm8k_acc']:5.1f}%` | `{100*r['heldout_arc_acc']:5.1f}%` | "
                    f"`{100*r['heldout_passkey_2k_acc']:5.1f}%` | `{100*r['heldout_multikey_3k_acc']:5.1f}%` | "
                    f"`{100*r['heldout_downstream_mean']:5.1f}%` | `{r['wt2_ppl']:6.2f}` | "
                    f"`{r['token_kld']:.4f}` | `{r['mchi_det']:5.1f}` | `{r['selection_elapsed_sec']:.1f}` |"
                )
            lines.append("")

        hrows = mdoc.get("healed_checkpoints", [])
        if hrows:
            lines += [
                "### 25%-Pruned LoRA Healed (Before → After, `disjoint_haystack=True`)",
                "| Stage | Method | MeanDepth | Before→After Down4 | ΔDown4 | Before→After GSM8K | Before→After PPL | Drift |",
                "|---|---|---:|---|---:|---|---|---:|",
            ]
            for h in hrows:
                b, a, hd = h["before"], h["after"], h["healing_deltas"]
                lines.append(
                    f"| `{h.get('stage', '')}` | `{h['method']}` | `{h['mean_depth']:.3f}` | "
                    f"`{100*b['heldout_downstream_mean']:4.1f}%→{100*a['heldout_downstream_mean']:4.1f}%` | "
                    f"`{hd['delta_downstream_pp']:+5.1f}pp` | "
                    f"`{100*b['heldout_gsm8k_acc']:4.1f}%→{100*a['heldout_gsm8k_acc']:4.1f}%` | "
                    f"`{b['wt2_ppl']:5.1f}→{a['wt2_ppl']:5.1f}` | `{h['training']['restore_max_abs_drift']:.1e}` |"
                )
            lines.append("")

    se = summary.get("stage_e_longppl")
    if isinstance(se, Mapping) and se.get("n_targets", 0) > 0:
        lines.append(
            f"## Stage E — `LongPPL` Head-to-Head (`n_valid={se['n_valid']}/{se['n_targets']}`, "
            f"`long_len={se['long_len']}`, `short_len={se['short_len']}`)"
        )
        ov = se.get("correlations", {}).get("overall", {})
        if ov:
            lines += [
                "| Diagnostic | Pooled Spearman `rho` | Parent-FE Spearman `rho` | N |",
                "|---|---:|---:|---:|",
            ]
            for dname in ("neg_longppl", "neg_delta_log_longppl", "mchi_det", "neg_wt2_ppl", "neg_token_kld", "two_axis_n1"):
                if dname in ov:
                    p_r = ov[dname]["pooled"]["rho"]
                    fe_r = ov[dname]["parent_fe"]["rho"]
                    n_v = ov[dname]["pooled"]["n"]
                    lines.append(f"| `{dname}` | `{p_r:+.4f}` | `{fe_r:+.4f}` | `{n_v}` |")
            lines.append("")

    return "\n".join(lines) + "\n"


def run_exp20f(
    out_dir: Path,
    *,
    models: Sequence[str],
    stages: Sequence[str],
    existing_pruning_dir: Path | None,
    sleb_n_chunks: int,
    sleb_seq_len: int,
    sleb_batch_size: int,
    replaceme_n_chunks: int,
    replaceme_seq_len: int,
    replaceme_ridge_lambda: float,
    gdpruner_n_prompts: int,
    gdpruner_gen_tokens: int,
    gdpruner_tail_tokens: int,
    heal_mix: str,
    heal_steps: int,
    heal_seq_len: int,
    heal_grad_accum: int,
    heal_batch_size: int,
    heal_lr: float,
    lora_r: int,
    lora_alpha: float,
    grad_checkpointing: bool,
    n_gsm: int,
    n_arc: int,
    n_pk: int,
    n_mk_pk: int,
    stage_e_models: Sequence[str],
    stage_e_collections: Sequence[str] | None,
    stage_e_long_len: int,
    stage_e_short_len: int,
    stage_e_n_windows: int,
    stage_e_alpha: float,
    stage_e_beta: float,
    prune_hf_cache: bool,
    results_root: Path | None,
    manifest_path: Path | None,
    device: torch.device,
    compute_dtype: torch.dtype,
    resume: bool,
    s3_sync_prefix: str | None,
    dry: bool,
) -> dict[str, Any]:
    t0_all = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    stage_set = [s.strip().upper() for s in stages if s.strip()]
    for s in stage_set:
        if s not in ALL_STAGES:
            raise ValueError(f"Unknown stage {s!r}; expected subset of {ALL_STAGES}")
    if heal_mix not in HEAL_MIX_CHOICES:
        raise ValueError(f"Unsupported heal_mix={heal_mix!r}; expected one of {HEAL_MIX_CHOICES}")

    if dry:
        model_list = ["dry_pruning_8l"] if any(s in stage_set for s in ("A", "B", "C", "D")) else []
        n_gsm_eff = min(4, int(n_gsm))
        n_arc_eff = min(4, int(n_arc))
        n_pk_eff = min(2, int(n_pk))
        n_mk_pk_eff = min(2, int(n_mk_pk))
        heal_steps_eff = min(6, int(heal_steps))
        heal_seq_len_eff = min(32, int(heal_seq_len))
        heal_grad_accum_eff = min(2, int(heal_grad_accum))
        heal_batch_size_eff = 1
        rep_n_chunks_eff = min(4, int(replaceme_n_chunks))
        rep_seq_len_eff = min(32, int(replaceme_seq_len))
    else:
        model_list = list(models) if any(s in stage_set for s in ("A", "B", "C", "D")) else []
        n_gsm_eff = int(n_gsm)
        n_arc_eff = int(n_arc)
        n_pk_eff = int(n_pk)
        n_mk_pk_eff = int(n_mk_pk)
        heal_steps_eff = int(heal_steps)
        heal_seq_len_eff = int(heal_seq_len)
        heal_grad_accum_eff = int(heal_grad_accum)
        heal_batch_size_eff = int(heal_batch_size)
        rep_n_chunks_eff = int(replaceme_n_chunks)
        rep_seq_len_eff = int(replaceme_seq_len)

    per_model_results: dict[str, Any] = {}

    for m_idx, mkey in enumerate(model_list):
        t0_model = time.time()
        if dry:
            model, tok = make_dry_pruning_model(device, num_layers=8, seed=20601 + m_idx * 17)
            repo_id = f"dry://{mkey}"
            arch_family = "dry_llama_8l"
        else:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            if mkey not in HELDOUT_MODELS:
                raise KeyError(f"Unknown model key {mkey!r}. Available: {sorted(HELDOUT_MODELS)}")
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
            f"\n================ [Exp 20F] Model: {mkey} ({repo_id}) | L={n_L} (k15={k_15}, k25={k_25}) "
            f"| Stages={stage_set} | disjoint_haystack=True ================",
            flush=True,
        )

        # Strictly disjoint haystack (`wt2_texts[240:]`, zero overlap with `wt2_texts[:240]`)
        corpora = _load_exp20b_corpora(
            tok, n_gsm=n_gsm_eff, n_arc=n_arc_eff, dry=dry, disjoint_haystack=True
        )
        ref_cache = build_wt2_reference_cache(
            model,
            corpora["wt2_ids"],
            device=device,
            chunk_len=32 if dry else 512,
            n_chunks=2 if dry else 16,
        )

        # Intact reference under `disjoint_haystack=True`
        intact_path = out_dir / f"ckpt_intact_{mkey}_disjoint.json"
        if resume and intact_path.exists():
            intact_rec = json.loads(intact_path.read_text())
        else:
            intact_rec = _evaluate_disjoint_ckpt(
                model,
                tok,
                model_key=mkey,
                repo_id=repo_id,
                arch_family=arch_family,
                n_layers=n_L,
                method="intact",
                prune_pct=0,
                pruned_layers_ordered=[],
                ref_cache=ref_cache,
                corpora=corpora,
                intact_rec=None,
                selection_elapsed_sec=0.0,
                device=device,
                n_pk=n_pk_eff,
                n_mk_pk=n_mk_pk_eff,
                dry=dry,
            )
            atomic_write_json(intact_path, strip_non_json(intact_rec))

        # Resolve `mchi_det_greedy` masks once if needed by B or C
        mchi_15, mchi_25, mchi_src = ([], [], "none")
        if any(s in stage_set for s in ("B", "C")):
            mchi_15, mchi_25, mchi_src = _resolve_mchi_masks(
                model, tok, mkey, existing_pruning_dir=existing_pruning_dir, device=device, dry=dry
            )

        # Prepare healing data & single WeightSnapshot once if any healing stage (A, B, D) runs
        need_heal = any(s in stage_set for s in ("A", "B", "D"))
        train_chunks: list[Any] = []
        heal_data_meta: dict[str, Any] = {}
        if need_heal:
            n_chunks_need = heal_steps_eff * heal_grad_accum_eff * heal_batch_size_eff
            train_chunks, heal_data_meta = build_heal_train_chunks(
                tok,
                heal_mix=heal_mix,
                seq_len=heal_seq_len_eff,
                n_chunks_needed=n_chunks_need,
                seed=HEAL_DATA_SEED,
                dry=dry,
            )

        zero_repair_ckpts: list[dict[str, Any]] = []
        healed_ckpts: list[dict[str, Any]] = []
        stage_artifacts: dict[str, Any] = {}
        sleb_full_layers_25: list[int] | None = None

        snap_cm: Any = (
            WeightSnapshot(model, target_modules=LORA_TARGET_MODULES)
            if need_heal
            else contextlib.nullcontext()
        )

        with snap_cm as snapshot:
            # ---------------------------------------------------------------
            # Stage A — Full-Calibration `SLEB` (`sleb_full_train`, WT2-train)
            # ---------------------------------------------------------------
            if "A" in stage_set:
                sel_a_path = out_dir / f"stage_a_sleb_selection_{mkey}.json"
                old_sleb = HARVESTED_OLD_SLEB_VAL_MASKS.get(mkey, {})
                if resume and sel_a_path.exists():
                    sel_a = json.loads(sel_a_path.read_text())
                    print(f"  [StageA RESUME] Loaded {sel_a_path.name}", flush=True)
                else:
                    sel_a = select_sleb_full_train(
                        model,
                        tok,
                        device=device,
                        k_15=k_15,
                        k_25=k_25,
                        n_chunks=sleb_n_chunks,
                        seq_len=sleb_seq_len,
                        batch_size=sleb_batch_size,
                        seed=SLEB_TRAIN_SEED,
                        old_sleb_val_15=old_sleb.get("layers_15"),
                        old_sleb_val_25=old_sleb.get("layers_25"),
                        dry=dry,
                    )
                    atomic_write_json(sel_a_path, strip_non_json(sel_a))
                    sync_dir_to_s3(out_dir, s3_sync_prefix)

                stage_artifacts["A"] = sel_a
                sleb_full_layers_25 = [int(x) for x in sel_a["layers_25"]]

                sleb_25_rec: dict[str, Any] | None = None
                for pct in PRUNE_PCTS:
                    p_layers = [int(x) for x in sel_a[f"layers_{pct}"]]
                    ck_p = out_dir / f"ckpt_stage_a_{mkey}__sleb_full_train_{pct}pct.json"
                    if resume and ck_p.exists():
                        rec = json.loads(ck_p.read_text())
                    else:
                        rec = _evaluate_disjoint_ckpt(
                            model,
                            tok,
                            model_key=mkey,
                            repo_id=repo_id,
                            arch_family=arch_family,
                            n_layers=n_L,
                            method="sleb_full_train",
                            prune_pct=pct,
                            pruned_layers_ordered=p_layers,
                            ref_cache=ref_cache,
                            corpora=corpora,
                            intact_rec=intact_rec,
                            selection_elapsed_sec=float(sel_a["selection_elapsed_sec"]),
                            device=device,
                            n_pk=n_pk_eff,
                            n_mk_pk=n_mk_pk_eff,
                            dry=dry,
                        )
                        rec["stage"] = "A"
                        rec["jaccard_vs_old_val_sleb"] = sel_a.get(f"jaccard_vs_old_val_sleb_{pct}")
                        atomic_write_json(ck_p, strip_non_json(rec))
                    zero_repair_ckpts.append(rec)
                    if pct == 25:
                        sleb_25_rec = rec

                # Stage A 25% 200-step LoRA healing
                assert sleb_25_rec is not None and snapshot is not None
                hp_a = out_dir / f"ckpt_stage_a_{mkey}__sleb_full_train_25pct_healed.json"
                if resume and hp_a.exists():
                    hrec_a = json.loads(hp_a.read_text())
                else:
                    hrec_a = _heal_25pct_and_evaluate(
                        model,
                        tok,
                        snapshot=snapshot,
                        model_key=mkey,
                        repo_id=repo_id,
                        arch_family=arch_family,
                        n_layers=n_L,
                        method="sleb_full_train",
                        pruned_layers_ordered=sleb_full_layers_25,
                        before_rec=sleb_25_rec,
                        intact_rec=intact_rec,
                        ref_cache=ref_cache,
                        corpora=corpora,
                        train_chunks=train_chunks,
                        heal_data_meta=heal_data_meta,
                        heal_mix=heal_mix,
                        heal_steps=heal_steps_eff,
                        heal_grad_accum=heal_grad_accum_eff,
                        heal_batch_size=heal_batch_size_eff,
                        heal_lr=heal_lr,
                        lora_r=lora_r,
                        lora_alpha=lora_alpha,
                        grad_checkpointing=grad_checkpointing,
                        device=device,
                        n_pk=n_pk_eff,
                        n_mk_pk=n_mk_pk_eff,
                        dry=dry,
                    )
                    hrec_a["stage"] = "A"
                    atomic_write_json(hp_a, strip_non_json(hrec_a))
                healed_ckpts.append(hrec_a)
                sync_dir_to_s3(out_dir, s3_sync_prefix)

            # ---------------------------------------------------------------
            # Stage B — Depth-Matched Random Masks + Uniform Random Control
            # ---------------------------------------------------------------
            if "B" in stage_set:
                sel_b_path = out_dir / f"stage_b_depth_matched_masks_{mkey}.json"
                if resume and sel_b_path.exists():
                    sel_b = json.loads(sel_b_path.read_text())
                    print(f"  [StageB RESUME] Loaded {sel_b_path.name}", flush=True)
                else:
                    target_d15 = compute_mean_depth(mchi_15, n_L)
                    target_d25 = compute_mean_depth(mchi_25, n_L)
                    masks_b: dict[str, dict[str, Any]] = {
                        "mchi_det_greedy": {
                            "layers_15": list(mchi_15),
                            "layers_25": list(mchi_25),
                            "mean_depth_15": round(target_d15, 6),
                            "mean_depth_25": round(target_d25, 6),
                            "mask_source": mchi_src,
                        }
                    }
                    excl_15: list[list[int]] = [list(mchi_15)]
                    excl_25: list[list[int]] = [list(mchi_25)]
                    for si in range(3):
                        dm15 = sample_depth_matched_random_mask(
                            n_L, k_15, target_d15, DEPTH_MATCH_BASE_SEED + si * 101 + 15,
                            exclude_masks=excl_15, tol=0.015,
                        )
                        excl_15.append(dm15["layers"])
                        dm25 = sample_depth_matched_random_mask(
                            n_L, k_25, target_d25, DEPTH_MATCH_BASE_SEED + si * 101 + 25,
                            exclude_masks=excl_25, tol=0.015,
                        )
                        excl_25.append(dm25["layers"])
                        masks_b[f"depth_matched_rand_s{si}"] = {
                            "layers_15": dm15["layers"],
                            "layers_25": dm25["layers"],
                            "detail_15": dm15,
                            "detail_25": dm25,
                        }

                    u15 = sample_uniform_random_mask(n_L, k_15, UNIFORM_RAND_SEED + 15, exclude_masks=excl_15)
                    u25 = sample_uniform_random_mask(n_L, k_25, UNIFORM_RAND_SEED + 25, exclude_masks=excl_25)
                    masks_b["uniform_rand_s0"] = {
                        "layers_15": u15["layers"],
                        "layers_25": u25["layers"],
                        "detail_15": u15,
                        "detail_25": u25,
                    }
                    sel_b = {
                        "model_key": mkey,
                        "n_layers": int(n_L),
                        "target_mean_depth_15": round(target_d15, 6),
                        "target_mean_depth_25": round(target_d25, 6),
                        "masks": masks_b,
                    }
                    atomic_write_json(sel_b_path, strip_non_json(sel_b))
                    sync_dir_to_s3(out_dir, s3_sync_prefix)

                stage_artifacts["B"] = sel_b
                stage_b_methods = (
                    "mchi_det_greedy",
                    "depth_matched_rand_s0",
                    "depth_matched_rand_s1",
                    "depth_matched_rand_s2",
                    "uniform_rand_s0",
                )
                stage_b_25_recs: dict[str, dict[str, Any]] = {}

                for bm in stage_b_methods:
                    for pct in PRUNE_PCTS:
                        p_layers = [int(x) for x in sel_b["masks"][bm][f"layers_{pct}"]]
                        ck_b = out_dir / f"ckpt_stage_b_{mkey}__{bm}_{pct}pct.json"
                        if resume and ck_b.exists():
                            rec = json.loads(ck_b.read_text())
                        else:
                            rec = _evaluate_disjoint_ckpt(
                                model,
                                tok,
                                model_key=mkey,
                                repo_id=repo_id,
                                arch_family=arch_family,
                                n_layers=n_L,
                                method=bm,
                                prune_pct=pct,
                                pruned_layers_ordered=p_layers,
                                ref_cache=ref_cache,
                                corpora=corpora,
                                intact_rec=intact_rec,
                                selection_elapsed_sec=0.0,
                                device=device,
                                n_pk=n_pk_eff,
                                n_mk_pk=n_mk_pk_eff,
                                dry=dry,
                            )
                            rec["stage"] = "B"
                            atomic_write_json(ck_b, strip_non_json(rec))
                        zero_repair_ckpts.append(rec)
                        if pct == 25:
                            stage_b_25_recs[bm] = rec

                # Stage B 25% LoRA healing for `mchi_det_greedy` + `depth_matched_rand_s{0,1,2}`
                assert snapshot is not None
                for bm in (
                    "mchi_det_greedy",
                    "depth_matched_rand_s0",
                    "depth_matched_rand_s1",
                    "depth_matched_rand_s2",
                ):
                    p_layers = [int(x) for x in sel_b["masks"][bm]["layers_25"]]
                    hp_b = out_dir / f"ckpt_stage_b_{mkey}__{bm}_25pct_healed.json"
                    if resume and hp_b.exists():
                        hrec_b = json.loads(hp_b.read_text())
                    else:
                        hrec_b = _heal_25pct_and_evaluate(
                            model,
                            tok,
                            snapshot=snapshot,
                            model_key=mkey,
                            repo_id=repo_id,
                            arch_family=arch_family,
                            n_layers=n_L,
                            method=bm,
                            pruned_layers_ordered=p_layers,
                            before_rec=stage_b_25_recs[bm],
                            intact_rec=intact_rec,
                            ref_cache=ref_cache,
                            corpora=corpora,
                            train_chunks=train_chunks,
                            heal_data_meta=heal_data_meta,
                            heal_mix=heal_mix,
                            heal_steps=heal_steps_eff,
                            heal_grad_accum=heal_grad_accum_eff,
                            heal_batch_size=heal_batch_size_eff,
                            heal_lr=heal_lr,
                            lora_r=lora_r,
                            lora_alpha=lora_alpha,
                            grad_checkpointing=grad_checkpointing,
                            device=device,
                            n_pk=n_pk_eff,
                            n_mk_pk=n_mk_pk_eff,
                            dry=dry,
                        )
                        hrec_b["stage"] = "B"
                        atomic_write_json(hp_b, strip_non_json(hrec_b))
                    healed_ckpts.append(hrec_b)
                sync_dir_to_s3(out_dir, s3_sync_prefix)

            # ---------------------------------------------------------------
            # Stage C — `ReplaceMe` (NeurIPS '25) Training-Free Linear Replacement
            # ---------------------------------------------------------------
            if "C" in stage_set:
                cal_chunks_c = build_wt2_train_chunks(
                    tok,
                    seq_len=rep_seq_len_eff,
                    n_chunks_needed=rep_n_chunks_eff,
                    seed=REPLACEME_CAL_SEED,
                    dry=dry,
                )[:rep_n_chunks_eff]

                sel_c_path = out_dir / f"stage_c_replaceme_selection_{mkey}.json"
                if resume and sel_c_path.exists():
                    sel_c = json.loads(sel_c_path.read_text())
                else:
                    sel_c = select_replaceme_contiguous_block(
                        model, cal_chunks_c, k=k_25, device=device, batch_size=2
                    )
                    atomic_write_json(sel_c_path, strip_non_json(sel_c))

                contig_layers = [int(x) for x in sel_c["pruned_layers"]]

                # Resolve SLEB 25% mask for `sleb_full_train_linear`
                _HARVESTED_FULL_SLEB_25 = {
                    "qwen25_3b_inst": [3, 16, 17, 18, 19, 20, 21, 22, 23],
                    "olmo2_7b_inst": [2, 4, 12, 17, 18, 19, 25, 28],
                    "llama31_8b_inst": [8, 10, 11, 12, 19, 23, 25, 26],
                    "qwen3_8b": [2, 14, 15, 16, 17, 18, 21, 26, 32],
                }
                if sleb_full_layers_25 is None:
                    sel_a_disk = out_dir / f"stage_a_sleb_selection_{mkey}.json"
                    if sel_a_disk.exists():
                        sleb_full_layers_25 = [int(x) for x in json.loads(sel_a_disk.read_text())["layers_25"]]
                    elif not dry and mkey in _HARVESTED_FULL_SLEB_25:
                        sleb_full_layers_25 = list(_HARVESTED_FULL_SLEB_25[mkey])
                    elif not dry and mkey in HARVESTED_OLD_SLEB_VAL_MASKS:
                        sleb_full_layers_25 = list(HARVESTED_OLD_SLEB_VAL_MASKS[mkey]["layers_25"])
                    else:
                        sleb_tmp = select_sleb_full_train(
                            model, tok, device=device, k_15=k_15, k_25=k_25,
                            n_chunks=min(8, sleb_n_chunks), seq_len=min(512, sleb_seq_len),
                            batch_size=sleb_batch_size, dry=dry,
                        )
                        sleb_full_layers_25 = [int(x) for x in sleb_tmp["layers_25"]]

                stage_c_specs = [
                    ("replaceme_contig_raw", contig_layers, False),
                    ("replaceme_contig_linear", contig_layers, True),
                    ("mchi_det_greedy_linear", list(mchi_25), True),
                    ("sleb_full_train_linear", list(sleb_full_layers_25), True),
                ]
                stage_c_fit_summary: dict[str, Any] = {}

                for cname, clayers, use_linear in stage_c_specs:
                    ck_c = out_dir / f"ckpt_stage_c_{mkey}__{cname}_25pct.json"
                    if resume and ck_c.exists():
                        rec = json.loads(ck_c.read_text())
                    else:
                        if not use_linear:
                            rec = _evaluate_disjoint_ckpt(
                                model,
                                tok,
                                model_key=mkey,
                                repo_id=repo_id,
                                arch_family=arch_family,
                                n_layers=n_L,
                                method=cname,
                                prune_pct=25,
                                pruned_layers_ordered=clayers,
                                ref_cache=ref_cache,
                                corpora=corpora,
                                intact_rec=intact_rec,
                                selection_elapsed_sec=float(sel_c["selection_elapsed_sec"]),
                                device=device,
                                n_pk=n_pk_eff,
                                n_mk_pk=n_mk_pk_eff,
                                dry=dry,
                            )
                        else:
                            fit_info = fit_linear_replacements(
                                model,
                                clayers,
                                cal_chunks_c,
                                ridge_lambda=replaceme_ridge_lambda,
                                device=device,
                                batch_size=2,
                            )
                            rec = _evaluate_disjoint_ckpt(
                                model,
                                tok,
                                model_key=mkey,
                                repo_id=repo_id,
                                arch_family=arch_family,
                                n_layers=n_L,
                                method=cname,
                                prune_pct=25,
                                pruned_layers_ordered=clayers,
                                ref_cache=ref_cache,
                                corpora=corpora,
                                intact_rec=intact_rec,
                                selection_elapsed_sec=float(fit_info["fit_elapsed_sec"]),
                                device=device,
                                n_pk=n_pk_eff,
                                n_mk_pk=n_mk_pk_eff,
                                dry=dry,
                                extra_ctx=lambda ft=fit_info["segment_transforms"]: linear_replace_layers_ctx(model, ft),
                            )
                            rec["linear_replacement"] = {
                                "n_segments": len(fit_info["segments"]),
                                "segments": fit_info["segments"],
                                "mean_r2": fit_info["mean_r2"],
                                "min_r2": fit_info["min_r2"],
                                "fit_elapsed_sec": fit_info["fit_elapsed_sec"],
                                "segment_stats": fit_info["segment_stats"],
                            }
                            stage_c_fit_summary[cname] = rec["linear_replacement"]
                            del fit_info
                            _cleanup()
                        rec["stage"] = "C"
                        atomic_write_json(ck_c, strip_non_json(rec))
                    zero_repair_ckpts.append(rec)

                stage_artifacts["C"] = {"selection": sel_c, "fit_summary": stage_c_fit_summary}
                sync_dir_to_s3(out_dir, s3_sync_prefix)

            # ---------------------------------------------------------------
            # Stage D — `GDPruner` (NeurIPS '26 — Self-Rollout Tail-Drift)
            # ---------------------------------------------------------------
            if "D" in stage_set:
                sel_d_path = out_dir / f"stage_d_gdpruner_selection_{mkey}.json"
                if resume and sel_d_path.exists():
                    sel_d = json.loads(sel_d_path.read_text())
                    print(f"  [StageD RESUME] Loaded {sel_d_path.name}", flush=True)
                else:
                    sel_d = select_gdpruner_greedy(
                        model,
                        tok,
                        device=device,
                        k_15=k_15,
                        k_25=k_25,
                        n_prompts=gdpruner_n_prompts,
                        gen_tokens=gdpruner_gen_tokens,
                        tail_tokens=gdpruner_tail_tokens,
                        batch_size=4,
                        dry=dry,
                    )
                    atomic_write_json(sel_d_path, strip_non_json(sel_d))
                    sync_dir_to_s3(out_dir, s3_sync_prefix)

                stage_artifacts["D"] = sel_d
                gd_25_rec: dict[str, Any] | None = None
                for pct in PRUNE_PCTS:
                    p_layers = [int(x) for x in sel_d[f"layers_{pct}"]]
                    ck_d = out_dir / f"ckpt_stage_d_{mkey}__gdpruner_greedy_{pct}pct.json"
                    if resume and ck_d.exists():
                        rec = json.loads(ck_d.read_text())
                    else:
                        rec = _evaluate_disjoint_ckpt(
                            model,
                            tok,
                            model_key=mkey,
                            repo_id=repo_id,
                            arch_family=arch_family,
                            n_layers=n_L,
                            method="gdpruner_greedy",
                            prune_pct=pct,
                            pruned_layers_ordered=p_layers,
                            ref_cache=ref_cache,
                            corpora=corpora,
                            intact_rec=intact_rec,
                            selection_elapsed_sec=float(sel_d["selection_elapsed_sec"]),
                            device=device,
                            n_pk=n_pk_eff,
                            n_mk_pk=n_mk_pk_eff,
                            dry=dry,
                        )
                        rec["stage"] = "D"
                        atomic_write_json(ck_d, strip_non_json(rec))
                    zero_repair_ckpts.append(rec)
                    if pct == 25:
                        gd_25_rec = rec

                assert gd_25_rec is not None and snapshot is not None
                hp_d = out_dir / f"ckpt_stage_d_{mkey}__gdpruner_greedy_25pct_healed.json"
                if resume and hp_d.exists():
                    hrec_d = json.loads(hp_d.read_text())
                else:
                    hrec_d = _heal_25pct_and_evaluate(
                        model,
                        tok,
                        snapshot=snapshot,
                        model_key=mkey,
                        repo_id=repo_id,
                        arch_family=arch_family,
                        n_layers=n_L,
                        method="gdpruner_greedy",
                        pruned_layers_ordered=sel_d["layers_25"],
                        before_rec=gd_25_rec,
                        intact_rec=intact_rec,
                        ref_cache=ref_cache,
                        corpora=corpora,
                        train_chunks=train_chunks,
                        heal_data_meta=heal_data_meta,
                        heal_mix=heal_mix,
                        heal_steps=heal_steps_eff,
                        heal_grad_accum=heal_grad_accum_eff,
                        heal_batch_size=heal_batch_size_eff,
                        heal_lr=heal_lr,
                        lora_r=lora_r,
                        lora_alpha=lora_alpha,
                        grad_checkpointing=grad_checkpointing,
                        device=device,
                        n_pk=n_pk_eff,
                        n_mk_pk=n_mk_pk_eff,
                        dry=dry,
                    )
                    hrec_d["stage"] = "D"
                    atomic_write_json(hp_d, strip_non_json(hrec_d))
                healed_ckpts.append(hrec_d)
                sync_dir_to_s3(out_dir, s3_sync_prefix)

        mdoc = {
            "schema_version": SCHEMA_VERSION,
            "model_key": mkey,
            "repo_id": repo_id,
            "arch_family": arch_family,
            "n_layers": int(n_L),
            "k_15": int(k_15),
            "k_25": int(k_25),
            "disjoint_haystack": True,
            "intact": intact_rec,
            "stage_artifacts": stage_artifacts,
            "zero_repair_checkpoints": zero_repair_ckpts,
            "healed_checkpoints": healed_ckpts,
            "model_elapsed_sec": round(time.time() - t0_model, 2),
        }
        per_model_results[mkey] = mdoc
        atomic_write_json(out_dir / f"model_{mkey}.json", strip_non_json(mdoc))
        sync_dir_to_s3(out_dir, s3_sync_prefix)

        del model, ref_cache
        _cleanup()

    # -----------------------------------------------------------------------
    # Stage E — `LongPPL` Half-1 / Half-2 Diagnostic Head-to-Head
    # -----------------------------------------------------------------------
    stage_e_res: dict[str, Any] | None = None
    if "E" in stage_set:
        stage_e_res = run_stage_e_longppl(
            out_dir,
            stage_e_models=stage_e_models,
            collections_filter=stage_e_collections,
            results_root=results_root,
            manifest_path=manifest_path,
            long_len=stage_e_long_len,
            short_len=stage_e_short_len,
            n_windows=stage_e_n_windows,
            alpha=stage_e_alpha,
            beta=stage_e_beta,
            prune_hf_cache=prune_hf_cache,
            device=device,
            compute_dtype=compute_dtype,
            resume=resume,
            s3_sync_prefix=s3_sync_prefix,
            dry=dry,
        )

    summary = {
        "schema_version": SCHEMA_VERSION,
        "experiment": "exp20f_sota_and_confound_closure",
        "dry": bool(dry),
        "disjoint_haystack": True,
        "models": list(model_list),
        "stages": list(stage_set),
        "sleb_config": {
            "n_chunks": int(sleb_n_chunks),
            "seq_len": int(sleb_seq_len),
            "batch_size": int(sleb_batch_size),
        },
        "replaceme_config": {
            "n_chunks": int(rep_n_chunks_eff),
            "seq_len": int(rep_seq_len_eff),
            "ridge_lambda": float(replaceme_ridge_lambda),
        },
        "gdpruner_config": {
            "n_prompts": int(gdpruner_n_prompts),
            "gen_tokens": int(gdpruner_gen_tokens),
            "tail_tokens": int(gdpruner_tail_tokens),
        },
        "heal_config": {
            "heal_mix": str(heal_mix),
            "dataset": heal_dataset_label(heal_mix, dry=dry),
            "steps": int(heal_steps_eff),
            "seq_len": int(heal_seq_len_eff),
            "grad_accum": int(heal_grad_accum_eff),
            "batch_size": int(heal_batch_size_eff),
            "lr": float(heal_lr),
            "lora_r": int(lora_r),
            "lora_alpha": float(lora_alpha),
        },
        "per_model": per_model_results,
        "stage_e_longppl": stage_e_res,
        "total_elapsed_sec": round(time.time() - t0_all, 2),
    }
    atomic_write_json(out_dir / "summary.json", strip_non_json(summary))
    (out_dir / "summary.md").write_text(render_exp20f_markdown(summary))
    sync_dir_to_s3(out_dir, s3_sync_prefix)
    print(f"\n[Exp 20F DONE] Completed stages {stage_set} in {summary['total_elapsed_sec']}s -> {out_dir}", flush=True)
    return summary


def _parse_csv(raw: str | None) -> list[str]:
    if not raw or not raw.strip() or raw.strip().lower() == "none":
        return []
    return [x.strip() for x in raw.split(",") if x.strip()]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Exp 20F — SOTA Head-to-Head (Full SLEB, Depth-Matched Random, ReplaceMe, GDPruner, LongPPL) & Disjoint Haystack Closure"
    )
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--models", type=str, default=",".join(DEFAULT_EXP20F_MODELS))
    ap.add_argument("--stages", type=str, default=",".join(ALL_STAGES))
    ap.add_argument("--existing-pruning-dir", type=Path, default=DEFAULT_EXISTING_PRUNING_DIR)

    # Stage A: Full-calibration SLEB on WT2-train
    ap.add_argument("--sleb-n-chunks", type=int, default=128)
    ap.add_argument("--sleb-seq-len", type=int, default=2048)
    ap.add_argument("--sleb-batch-size", type=int, default=4)

    # Stage C: ReplaceMe linear replacement
    ap.add_argument("--replaceme-n-chunks", type=int, default=16)
    ap.add_argument("--replaceme-seq-len", type=int, default=512)
    ap.add_argument("--replaceme-ridge-lambda", type=float, default=1e-2)

    # Stage D: GDPruner self-generated rollout tail-drift
    ap.add_argument("--gdpruner-n-prompts", type=int, default=16)
    ap.add_argument("--gdpruner-gen-tokens", type=int, default=64)
    ap.add_argument("--gdpruner-tail-tokens", type=int, default=32)

    # Shared LoRA healing (Stages A, B, D)
    ap.add_argument("--heal-mix", type=str, choices=list(HEAL_MIX_CHOICES), default="wt2")
    ap.add_argument("--heal-steps", type=int, default=200)
    ap.add_argument("--heal-seq-len", type=int, default=512)
    ap.add_argument("--heal-grad-accum", type=int, default=4)
    ap.add_argument("--heal-batch-size", type=int, default=1)
    ap.add_argument("--heal-lr", type=float, default=2e-4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=float, default=32.0)
    ap.add_argument("--grad-checkpointing", action="store_true")

    # Eval counts
    ap.add_argument("--n-gsm", type=int, default=128)
    ap.add_argument("--n-arc", type=int, default=128)
    ap.add_argument("--n-pk", type=int, default=32)
    ap.add_argument("--n-mk-pk", type=int, default=32)

    # Stage E: LongPPL
    ap.add_argument("--stage-e-models", type=str, default=",".join(DEFAULT_STAGE_E_MODELS))
    ap.add_argument("--stage-e-collections", type=str, default=None)
    ap.add_argument("--stage-e-long-len", type=int, default=2048)
    ap.add_argument("--stage-e-short-len", type=int, default=64)
    ap.add_argument("--stage-e-n-windows", type=int, default=4)
    ap.add_argument("--stage-e-alpha", type=float, default=2.0)
    ap.add_argument("--stage-e-beta", type=float, default=-2.0)
    ap.add_argument(
        "--prune-hf-cache",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    ap.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    ap.add_argument("--manifest-path", type=Path, default=DEFAULT_MANIFEST_PATH)

    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--dtype", type=str, default="auto")
    ap.add_argument("--s3-sync-prefix", type=str, default=None)
    ap.add_argument("--dry", "--dry-run", dest="dry", action="store_true")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    device = _resolve_device(args.device)
    compute_dtype = _resolve_dtype(args.dtype, device, bool(args.dry))
    models = _parse_csv(args.models)
    stages = [s.upper() for s in _parse_csv(args.stages)]
    stage_e_models = _parse_csv(args.stage_e_models)
    stage_e_colls = _parse_csv(args.stage_e_collections) or None

    run_exp20f(
        args.out_dir,
        models=models,
        stages=stages,
        existing_pruning_dir=args.existing_pruning_dir,
        sleb_n_chunks=int(args.sleb_n_chunks),
        sleb_seq_len=int(args.sleb_seq_len),
        sleb_batch_size=int(args.sleb_batch_size),
        replaceme_n_chunks=int(args.replaceme_n_chunks),
        replaceme_seq_len=int(args.replaceme_seq_len),
        replaceme_ridge_lambda=float(args.replaceme_ridge_lambda),
        gdpruner_n_prompts=int(args.gdpruner_n_prompts),
        gdpruner_gen_tokens=int(args.gdpruner_gen_tokens),
        gdpruner_tail_tokens=int(args.gdpruner_tail_tokens),
        heal_mix=str(args.heal_mix),
        heal_steps=int(args.heal_steps),
        heal_seq_len=int(args.heal_seq_len),
        heal_grad_accum=int(args.heal_grad_accum),
        heal_batch_size=int(args.heal_batch_size),
        heal_lr=float(args.heal_lr),
        lora_r=int(args.lora_r),
        lora_alpha=float(args.lora_alpha),
        grad_checkpointing=bool(args.grad_checkpointing),
        n_gsm=int(args.n_gsm),
        n_arc=int(args.n_arc),
        n_pk=int(args.n_pk),
        n_mk_pk=int(args.n_mk_pk),
        stage_e_models=stage_e_models,
        stage_e_collections=stage_e_colls,
        stage_e_long_len=int(args.stage_e_long_len),
        stage_e_short_len=int(args.stage_e_short_len),
        stage_e_n_windows=int(args.stage_e_n_windows),
        stage_e_alpha=float(args.stage_e_alpha),
        stage_e_beta=float(args.stage_e_beta),
        prune_hf_cache=bool(args.prune_hf_cache),
        results_root=args.results_root,
        manifest_path=args.manifest_path,
        device=device,
        compute_dtype=compute_dtype,
        resume=bool(args.resume),
        s3_sync_prefix=args.s3_sync_prefix,
        dry=bool(args.dry),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
