"""Plato-XRay v10 Core Library — Exact Statistics, Zero-Leakage Data, Calibrated Unlearning & SOTA Baselines.

All statistical, alignment, hook, unembedding, and unlearning loss math runs strictly in fp32/fp64.
Reuses battle-tested primitives from `studies.keygraft.lib` (`data`, `align`, `stats`, `hooks`, `models`)
while upgrading every component for publication-grade zero-leakage auditing:

  1. Exact Statistical & Matching Engine:
       - `compute_auroc_delong` & `paired_delong_test` (exact Sun-Xu/DeLong 1988 with tie handling)
       - `compute_tpr_at_fpr` (strict empirical neg threshold without peeking) & `compute_auprc`
       - `cluster_bootstrap_auroc_ci` (cluster-resampled 95% CIs for AUROC & TPR@5%FPR)
       - `optimal_bipartite_shuf_match` (exact max-cardinality min-cost bipartite matching + blind balance trim)
       - `residualized_auroc` (5-fold label-free cross-fitted OLS `rot ~ shuf + relation_FE`)
       - `fit_within_relation_shuffled_procrustes` (within-relation derangement preserving relation centroids)
  2. Zero-Leakage Data Hygiene Engine:
       - `has_bidirectional_surface_leakage`, `dedup_by_normalized_subject`,
         `build_conflict_free_icl_prompt`, `pair_strict_hosts`, `tag_leakage_strata`,
         `assert_strict_zero_overlap`
  3. Core Forward / Capture / Direct-Unembedding Primitives (fp32):
       - `DirectionalAblationHook`, `eval_cloze_v10`, `capture_psubj_states_v10`,
         `eval_direct_unembedding_ventriloquist`
  4. Calibrated SOTA Unlearning Engine (fp32 loss, multi-token fp32 KL, disjoint val):
       - `train_rmu_v10`, `train_circuit_breaker_v10`, `train_kl_unlearn_v10` (`npo_kl`, `graddiff_kl`, `idk_kl`)
  5. Complete Table-1 SOTA Auditor Baselines Engine:
       - `audit_behavioral_and_mia` (Base, Paraphrase-Max, Anomaly-|Δ|, Loss, Min-K%20, Min-K%++20)
       - `audit_logit_lens`, `audit_retain_tuned_lens`, `audit_passive_linear_probe`,
         `audit_benign_relearning`, `audit_oracle_same_model_and_uds`
"""

from __future__ import annotations

import inspect
import math
import re
import unicodedata
import warnings
from collections import defaultdict
from statistics import NormalDist
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from studies.keygraft.lib.align import ProcrustesMap, fit_procrustes, fit_shuffled_procrustes, map_key
from studies.keygraft.lib.data import (
    FactRecord,
    are_answers_conflicting,
    assign_subject_splits,
    build_icl_prompt,
    compute_teacher_forced_answer_ids,
    grade_multi_match,
    grade_top1_match,
    has_surface_leakage,
    locate_subject_last_token,
    normalize_text_nfkc,
    strip_leading_article,
    tag_answer_seen_in_fit,
)
from studies.keygraft.lib.hooks import ResidualCaptureHook, ResidualKeySwapHook
from studies.keygraft.lib.models import (
    ModelAdapter,
    apply_rmsnorm_fp32,
    get_effective_rmsnorm_weight_fp32,
    inspect_model,
)
from studies.keygraft.lib.stats import _compute_midrank, sha256_seed

__all__ = [
    # Re-exported battle-tested keygraft primitives
    "FactRecord",
    "ProcrustesMap",
    "ModelAdapter",
    "assign_subject_splits",
    "are_answers_conflicting",
    "build_icl_prompt",
    "tag_answer_seen_in_fit",
    "grade_multi_match",
    "fit_procrustes",
    "fit_shuffled_procrustes",
    "map_key",
    "sha256_seed",
    # Section 1: Exact Statistical & Matching Engine
    "compute_auroc_delong",
    "paired_delong_test",
    "compute_tpr_at_fpr",
    "compute_auprc",
    "cluster_bootstrap_auroc_ci",
    "optimal_bipartite_shuf_match",
    "residualized_auroc",
    "fit_within_relation_shuffled_procrustes",
    # Section 2: Zero-Leakage Data Hygiene Engine
    "normalize_subject_string",
    "has_bidirectional_surface_leakage",
    "dedup_by_normalized_subject",
    "build_conflict_free_icl_prompt",
    "pair_strict_hosts",
    "tag_leakage_strata",
    "assert_strict_zero_overlap",
    # Section 3: Core Forward / Capture / Direct-Unembedding Primitives
    "DirectionalAblationHook",
    "eval_cloze_v10",
    "capture_psubj_states_v10",
    "eval_direct_unembedding_ventriloquist",
    # Section 4: Calibrated SOTA Unlearning Engine
    "FP32MasterAdamW",
    "save_trainable_state",
    "restore_trainable_state",
    "train_rmu_v10",
    "train_circuit_breaker_v10",
    "train_kl_unlearn_v10",
    # Section 5: Complete Table-1 SOTA Auditor Baselines Engine
    "audit_behavioral_and_mia",
    "audit_logit_lens",
    "audit_retain_tuned_lens",
    "audit_passive_linear_probe",
    "audit_benign_relearning",
    "audit_oracle_same_model_and_uds",
]

_STD_NORMAL = NormalDist(0.0, 1.0)
_ALNUM_WORD_3PLUS_RE = re.compile(r"[^\W_]{3,}", flags=re.UNICODE)
_SHORT_STOPWORDS_3 = frozenset(
    {
        "the",
        "and",
        "for",
        "are",
        "was",
        "not",
        "its",
        "his",
        "her",
        "who",
        "all",
        "von",
        "van",
        "der",
        "des",
        "del",
        "les",
        "los",
        "las",
    }
)
_FORWARD_SIG_CACHE: dict[type, tuple[bool, bool, bool]] = {}


# ===========================================================================
# 1. Exact Statistical & Matching Engine (fp64)
# ===========================================================================


def _to_1d_float64_or_none(arr: Any) -> np.ndarray | None:
    if isinstance(arr, torch.Tensor):
        arr = arr.detach().cpu().numpy()
    out = np.asarray(arr, dtype=np.float64).reshape(-1)
    if out.size == 0 or not np.all(np.isfinite(out)):
        return None
    return out


def _delong_structural_components(
    pos: np.ndarray,
    neg: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Exact O((m+n) log(m+n)) DeLong (1988) structural components (V10, V01) with tie handling."""
    m = int(pos.size)
    n = int(neg.size)
    tx = _compute_midrank(pos)
    ty = _compute_midrank(neg)
    tz = _compute_midrank(np.concatenate([pos, neg]))
    v10 = (tz[:m] - tx) / float(n)
    v01 = 1.0 - (tz[m:] - ty) / float(m)
    auc = float(np.mean(v10))
    return auc, v10, v01


def compute_auroc_delong(
    pos: np.ndarray | Sequence[float],
    neg: np.ndarray | Sequence[float],
    *,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Exact Mann-Whitney AUROC + exact DeLong (1988) structural-component variance, SE, and 95% CI.

    Handles ties exactly via Sun & Xu (2014) midrank decomposition; returns NaN safely on empty
    or degenerate inputs.
    """
    p = _to_1d_float64_or_none(pos)
    n = _to_1d_float64_or_none(neg)
    nan = float("nan")
    if p is None or n is None or not (0.0 < alpha < 1.0):
        return {
            "auroc": nan,
            "var": nan,
            "se": nan,
            "ci_lo": nan,
            "ci_hi": nan,
            "n_pos": float(0 if p is None else p.size),
            "n_neg": float(0 if n is None else n.size),
        }

    m = int(p.size)
    k = int(n.size)
    auc, v10, v01 = _delong_structural_components(p, n)
    if m < 2 or k < 2:
        return {
            "auroc": auc,
            "var": nan,
            "se": nan,
            "ci_lo": nan,
            "ci_hi": nan,
            "n_pos": float(m),
            "n_neg": float(k),
        }

    v10_c = v10 - auc
    v01_c = v01 - auc
    s10 = float(np.dot(v10_c, v10_c) / float(m - 1))
    s01 = float(np.dot(v01_c, v01_c) / float(k - 1))
    var = max(0.0, s10 / float(m) + s01 / float(k))
    se = math.sqrt(var)
    z_crit = float(_STD_NORMAL.inv_cdf(1.0 - alpha / 2.0))
    ci_lo = max(0.0, auc - z_crit * se)
    ci_hi = min(1.0, auc + z_crit * se)
    return {
        "auroc": float(auc),
        "var": float(var),
        "se": float(se),
        "ci_lo": float(ci_lo),
        "ci_hi": float(ci_hi),
        "n_pos": float(m),
        "n_neg": float(k),
    }


def paired_delong_test(
    pos_a: np.ndarray | Sequence[float],
    neg_a: np.ndarray | Sequence[float],
    pos_b: np.ndarray | Sequence[float],
    neg_b: np.ndarray | Sequence[float],
    *,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Exact paired DeLong (1988) two-sided z-test comparing two auditors on identical (pos, neg)."""
    pa = _to_1d_float64_or_none(pos_a)
    na = _to_1d_float64_or_none(neg_a)
    pb = _to_1d_float64_or_none(pos_b)
    nb = _to_1d_float64_or_none(neg_b)
    nan = float("nan")
    if pa is None or na is None or pb is None or nb is None or not (0.0 < alpha < 1.0):
        return {
            "auroc_a": nan,
            "auroc_b": nan,
            "diff": nan,
            "se_a": nan,
            "se_b": nan,
            "cov_ab": nan,
            "se_diff": nan,
            "ci_lo": nan,
            "ci_hi": nan,
            "z": nan,
            "p_two_sided": nan,
        }
    if pa.size != pb.size or na.size != nb.size:
        raise ValueError(
            f"paired_delong_test requires identical sample counts: "
            f"pos=({pa.size}, {pb.size}), neg=({na.size}, {nb.size})"
        )

    m = int(pa.size)
    k = int(na.size)
    auc_a, v10_a, v01_a = _delong_structural_components(pa, na)
    auc_b, v10_b, v01_b = _delong_structural_components(pb, nb)
    diff = float(auc_a - auc_b)
    if m < 2 or k < 2:
        return {
            "auroc_a": auc_a,
            "auroc_b": auc_b,
            "diff": diff,
            "se_a": nan,
            "se_b": nan,
            "cov_ab": nan,
            "se_diff": nan,
            "ci_lo": nan,
            "ci_hi": nan,
            "z": nan,
            "p_two_sided": nan,
        }

    c10_a = v10_a - auc_a
    c01_a = v01_a - auc_a
    c10_b = v10_b - auc_b
    c01_b = v01_b - auc_b

    var_a = max(0.0, float(np.dot(c10_a, c10_a) / ((m - 1) * m) + np.dot(c01_a, c01_a) / ((k - 1) * k)))
    var_b = max(0.0, float(np.dot(c10_b, c10_b) / ((m - 1) * m) + np.dot(c01_b, c01_b) / ((k - 1) * k)))
    cov_ab = float(np.dot(c10_a, c10_b) / ((m - 1) * m) + np.dot(c01_a, c01_b) / ((k - 1) * k))

    # Difference structural components prevent catastrophic cancellation in var_a + var_b - 2*cov_ab.
    d10 = c10_a - c10_b
    d01 = c01_a - c01_b
    var_diff = max(0.0, float(np.dot(d10, d10) / ((m - 1) * m) + np.dot(d01, d01) / ((k - 1) * k)))
    se_diff = math.sqrt(var_diff)

    if se_diff == 0.0:
        if diff == 0.0:
            z_stat = 0.0
            p_val = 1.0
        else:
            z_stat = nan
            p_val = nan
    else:
        z_stat = diff / se_diff
        p_val = float(math.erfc(abs(z_stat) / math.sqrt(2.0)))

    z_crit = float(_STD_NORMAL.inv_cdf(1.0 - alpha / 2.0))
    return {
        "auroc_a": float(auc_a),
        "auroc_b": float(auc_b),
        "diff": diff,
        "se_a": math.sqrt(var_a),
        "se_b": math.sqrt(var_b),
        "cov_ab": cov_ab,
        "se_diff": se_diff,
        "ci_lo": diff - z_crit * se_diff,
        "ci_hi": diff + z_crit * se_diff,
        "z": float(z_stat),
        "p_two_sided": float(p_val),
    }


def _strict_tpr_at_single_fpr(pos: np.ndarray, neg_desc: np.ndarray, fpr: float) -> tuple[float, float, float]:
    """Compute (tpr, realized_fpr, threshold) using strict empirical neg threshold without peeking."""
    n = int(neg_desc.size)
    k = int(math.floor(float(fpr) * n))
    if k >= n:
        tau = float("-inf")
    else:
        tau = float(neg_desc[max(0, k)])
    tpr = float(np.mean(pos > tau))
    realized_fpr = float(np.mean(neg_desc > tau))
    return tpr, realized_fpr, tau


def compute_tpr_at_fpr(
    pos: np.ndarray | Sequence[float],
    neg: np.ndarray | Sequence[float],
    fprs: Sequence[float] = (0.01, 0.05),
) -> dict[str, float]:
    """Operational compliance TPR@FPR using strict empirical threshold on `neg` without peeking at `pos`.

    For target FPR f and n negative examples sorted descending y_(1) >= ... >= y_(n), sets
    tau = y_(floor(f*n) + 1) and predicts positive iff score > tau, guaranteeing realized FPR <= f
    even in the presence of ties.
    """
    p = _to_1d_float64_or_none(pos)
    n_arr = _to_1d_float64_or_none(neg)
    out: dict[str, float] = {}
    if p is None or n_arr is None:
        for fpr in fprs:
            tag = f"{float(fpr):g}"
            out[f"tpr_at_fpr_{tag}"] = float("nan")
            out[f"realized_fpr_{tag}"] = float("nan")
            out[f"threshold_fpr_{tag}"] = float("nan")
        return out

    neg_desc = np.sort(n_arr)[::-1]
    for fpr in fprs:
        f_val = float(fpr)
        if not (0.0 <= f_val <= 1.0):
            raise ValueError(f"FPR target must lie in [0, 1], got {f_val}")
        tag = f"{f_val:g}"
        tpr, real_fpr, tau = _strict_tpr_at_single_fpr(p, neg_desc, f_val)
        out[f"tpr_at_fpr_{tag}"] = tpr
        out[f"realized_fpr_{tag}"] = real_fpr
        out[f"threshold_fpr_{tag}"] = tau
    return out


def compute_auprc(
    pos: np.ndarray | Sequence[float],
    neg: np.ndarray | Sequence[float],
) -> float:
    """Exact tie-safe Average Precision (step-function AUPRC)."""
    p = _to_1d_float64_or_none(pos)
    n_arr = _to_1d_float64_or_none(neg)
    if p is None or n_arr is None:
        return float("nan")

    m = int(p.size)
    scores = np.concatenate([p, n_arr])
    labels = np.concatenate([np.ones(m, dtype=np.int64), np.zeros(n_arr.size, dtype=np.int64)])

    order = np.argsort(-scores, kind="mergesort")
    s_sorted = scores[order]
    y_sorted = labels[order]

    # Group identical score thresholds so tied scores enter simultaneously (zero order bias).
    distinct_mask = np.r_[np.diff(s_sorted) != 0.0, True]
    end_idx = np.flatnonzero(distinct_mask)

    cum_tp = np.cumsum(y_sorted)[end_idx].astype(np.float64)
    cum_total = (end_idx + 1).astype(np.float64)
    precision = cum_tp / cum_total
    recall = cum_tp / float(m)
    prev_recall = np.r_[0.0, recall[:-1]]
    return float(np.sum((recall - prev_recall) * precision))


def cluster_bootstrap_auroc_ci(
    pos: np.ndarray | Sequence[float],
    neg: np.ndarray | Sequence[float],
    pos_clusters: Sequence[Any],
    neg_clusters: Sequence[Any],
    *,
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Cluster-resampled 95% CI (resampling unique clusters with replacement) for AUROC & TPR@5%FPR."""
    p = _to_1d_float64_or_none(pos)
    n_arr = _to_1d_float64_or_none(neg)
    nan = float("nan")
    if p is None or n_arr is None or n_boot < 1 or not (0.0 < alpha < 1.0):
        return {
            "auroc": nan,
            "auroc_ci_lo": nan,
            "auroc_ci_hi": nan,
            "auroc_se": nan,
            "tpr_at_5pct": nan,
            "tpr_at_5pct_ci_lo": nan,
            "tpr_at_5pct_ci_hi": nan,
            "tpr_at_5pct_se": nan,
            "n_clusters": 0.0,
            "n_valid_boot": 0.0,
        }
    if len(pos_clusters) != p.size or len(neg_clusters) != n_arr.size:
        raise ValueError(
            f"Cluster length mismatch: pos=({p.size}, {len(pos_clusters)}), "
            f"neg=({n_arr.size}, {len(neg_clusters)})"
        )

    point_auc = compute_auroc_delong(p, n_arr)["auroc"]
    point_tpr5 = compute_tpr_at_fpr(p, n_arr, fprs=(0.05,))["tpr_at_fpr_0.05"]

    # Pool by unique cluster key so any shared cluster across pos & neg resamples jointly.
    pos_by_c: dict[Any, list[int]] = defaultdict(list)
    neg_by_c: dict[Any, list[int]] = defaultdict(list)
    all_keys_order: list[Any] = []
    seen_keys: set[Any] = set()
    for i, ck in enumerate(pos_clusters):
        pos_by_c[ck].append(i)
        if ck not in seen_keys:
            seen_keys.add(ck)
            all_keys_order.append(ck)
    for j, ck in enumerate(neg_clusters):
        neg_by_c[ck].append(j)
        if ck not in seen_keys:
            seen_keys.add(ck)
            all_keys_order.append(ck)

    n_clusters = len(all_keys_order)
    has_shared = bool(set(pos_by_c.keys()) & set(neg_by_c.keys()))

    rng = np.random.default_rng(int(seed))
    boot_aucs: list[float] = []
    boot_tprs: list[float] = []

    if has_shared:
        c_pos_vals = [p[np.asarray(pos_by_c[k], dtype=np.int64)] if k in pos_by_c else np.empty(0, dtype=np.float64) for k in all_keys_order]
        c_neg_vals = [n_arr[np.asarray(neg_by_c[k], dtype=np.int64)] if k in neg_by_c else np.empty(0, dtype=np.float64) for k in all_keys_order]
        for _ in range(n_boot):
            drawn = rng.integers(0, n_clusters, size=n_clusters)
            pb_list = [c_pos_vals[int(c)] for c in drawn if c_pos_vals[int(c)].size > 0]
            nb_list = [c_neg_vals[int(c)] for c in drawn if c_neg_vals[int(c)].size > 0]
            if not pb_list or not nb_list:
                continue
            pb = np.concatenate(pb_list)
            nb = np.concatenate(nb_list)
            m_b = int(pb.size)
            k_b = int(nb.size)
            tx = _compute_midrank(pb)
            tz = _compute_midrank(np.concatenate([pb, nb]))
            boot_aucs.append(float(np.mean((tz[:m_b] - tx) / float(k_b))))
            tpr5_b, _, _ = _strict_tpr_at_single_fpr(pb, np.sort(nb)[::-1], 0.05)
            boot_tprs.append(tpr5_b)
    else:
        # Disjoint pos & neg clusters: resample pos clusters and neg clusters independently
        # (guaranteed non-empty classes on every bootstrap draw!).
        p_keys = list(pos_by_c.keys())
        n_keys = list(neg_by_c.keys())
        p_vals = [p[np.asarray(pos_by_c[k], dtype=np.int64)] for k in p_keys]
        n_vals = [n_arr[np.asarray(neg_by_c[k], dtype=np.int64)] for k in n_keys]
        gp = len(p_vals)
        gn = len(n_vals)
        for _ in range(n_boot):
            dp = rng.integers(0, gp, size=gp)
            dn = rng.integers(0, gn, size=gn)
            pb = np.concatenate([p_vals[int(c)] for c in dp])
            nb = np.concatenate([n_vals[int(c)] for c in dn])
            m_b = int(pb.size)
            k_b = int(nb.size)
            tx = _compute_midrank(pb)
            tz = _compute_midrank(np.concatenate([pb, nb]))
            boot_aucs.append(float(np.mean((tz[:m_b] - tx) / float(k_b))))
            tpr5_b, _, _ = _strict_tpr_at_single_fpr(pb, np.sort(nb)[::-1], 0.05)
            boot_tprs.append(tpr5_b)

    n_valid = len(boot_aucs)
    if n_valid < 2:
        return {
            "auroc": float(point_auc),
            "auroc_ci_lo": nan,
            "auroc_ci_hi": nan,
            "auroc_se": nan,
            "tpr_at_5pct": float(point_tpr5),
            "tpr_at_5pct_ci_lo": nan,
            "tpr_at_5pct_ci_hi": nan,
            "tpr_at_5pct_se": nan,
            "n_clusters": float(n_clusters),
            "n_valid_boot": float(n_valid),
        }

    auc_arr = np.asarray(boot_aucs, dtype=np.float64)
    tpr_arr = np.asarray(boot_tprs, dtype=np.float64)
    q_lo, q_hi = alpha / 2.0, 1.0 - alpha / 2.0
    a_lo, a_hi = np.quantile(auc_arr, [q_lo, q_hi])
    t_lo, t_hi = np.quantile(tpr_arr, [q_lo, q_hi])
    return {
        "auroc": float(point_auc),
        "auroc_ci_lo": float(a_lo),
        "auroc_ci_hi": float(a_hi),
        "auroc_se": float(np.std(auc_arr, ddof=1)),
        "tpr_at_5pct": float(point_tpr5),
        "tpr_at_5pct_ci_lo": float(t_lo),
        "tpr_at_5pct_ci_hi": float(t_hi),
        "tpr_at_5pct_se": float(np.std(tpr_arr, ddof=1)),
        "n_clusters": float(n_clusters),
        "n_valid_boot": float(n_valid),
    }


def optimal_bipartite_shuf_match(
    pos_score: np.ndarray | Sequence[float],
    neg_score: np.ndarray | Sequence[float],
    pos_shuf: np.ndarray | Sequence[float],
    neg_shuf: np.ndarray | Sequence[float],
    pos_rel: Sequence[str] | None = None,
    neg_rel: Sequence[str] | None = None,
    caliper: float = 0.15,
    *,
    balance_tol: float = 0.01,
) -> dict[str, Any]:
    """Exact max-cardinality min-cost bipartite matching on `shuf` via Hungarian assignment.

    Constructs the padded M x M cost matrix (M = max(N_pos, N_neg)) with cost
    `-penalty + |pos_shuf[i] - neg_shuf[j]|` (penalty >= 1000.0) when `|diff| <= caliper`
    (and `pos_rel[i] == neg_rel[j]` if relations are supplied), else `0.0`.

    After exact Hungarian matching, applies blind boundary-discrepancy trimming using ONLY
    `(pos_shuf, neg_shuf)` (never peeking at `pos_score` or `neg_score`!) whenever caliper-edge
    density skew pushes `|auroc_shuf_matched - 0.5| > balance_tol`, targeting
    `auroc_shuf_matched in [0.5 - balance_tol, 0.5 + balance_tol]` (default `[0.49, 0.51]`)
    and reporting `balance_achieved: bool`.
    """
    ps = _to_1d_float64_or_none(pos_score)
    ns = _to_1d_float64_or_none(neg_score)
    psh = _to_1d_float64_or_none(pos_shuf)
    nsh = _to_1d_float64_or_none(neg_shuf)
    nan = float("nan")
    empty_res: dict[str, Any] = {
        "n_pairs": 0,
        "auroc_rot_matched": nan,
        "auroc_rot_matched_se": nan,
        "auroc_rot_matched_ci": [nan, nan],
        "auroc_shuf_matched": nan,
        "balance_achieved": False,
        "pos_indices": [],
        "neg_indices": [],
    }
    if ps is None or ns is None or psh is None or nsh is None:
        return empty_res
    if ps.size != psh.size or ns.size != nsh.size:
        raise ValueError(
            f"Score/shuf length mismatch: pos=({ps.size}, {psh.size}), neg=({ns.size}, {nsh.size})"
        )
    if caliper < 0.0:
        raise ValueError(f"caliper must be >= 0, got {caliper}")

    n_pos = int(ps.size)
    n_neg = int(ns.size)
    if (pos_rel is None) != (neg_rel is None):
        raise ValueError("Pass both pos_rel and neg_rel (or neither) to optimal_bipartite_shuf_match")
    if pos_rel is not None and neg_rel is not None:
        if len(pos_rel) != n_pos or len(neg_rel) != n_neg:
            raise ValueError("pos_rel/neg_rel lengths must match pos_score/neg_score")

    m_dim = max(n_pos, n_neg)
    diff = np.abs(psh[:, None] - nsh[None, :])  # [n_pos, n_neg]
    elig = diff <= float(caliper)
    if pos_rel is not None and neg_rel is not None:
        pr = np.asarray(pos_rel, dtype=object)
        nr = np.asarray(neg_rel, dtype=object)
        elig = elig & (pr[:, None] == nr[None, :])

    # Guarantee every eligible pair strictly outweighs any feasible sum of caliper distances.
    penalty = max(1000.0, 2.0 * (min(n_pos, n_neg) + 1) * max(float(caliper), 1.0))
    cost = np.zeros((m_dim, m_dim), dtype=np.float64)
    cost[:n_pos, :n_neg] = np.where(elig, -penalty + diff, 0.0)

    row_ind, col_ind = linear_sum_assignment(cost)
    keep: list[tuple[int, int]] = [
        (int(i), int(j))
        for i, j in zip(row_ind, col_ind)
        if i < n_pos and j < n_neg and bool(elig[i, j])
    ]

    if len(keep) < 2:
        return {
            **empty_res,
            "n_pairs": len(keep),
            "pos_indices": [i for i, _ in keep],
            "neg_indices": [j for _, j in keep],
        }

    # Blind discrepancy trimming on (pos_shuf, neg_shuf) ONLY — zero peeking at target scores!
    while len(keep) > 2:
        p_idx = np.asarray([i for i, _ in keep], dtype=np.int64)
        n_idx = np.asarray([j for _, j in keep], dtype=np.int64)
        a_shuf = _delong_structural_components(psh[p_idx], nsh[n_idx])[0]
        if abs(a_shuf - 0.5) <= float(balance_tol):
            break
        deltas = [float(psh[i] - nsh[j]) for i, j in keep]
        if a_shuf > 0.5:
            worst = int(np.argmax(deltas))
            if deltas[worst] <= 0.0:
                break
        else:
            worst = int(np.argmin(deltas))
            if deltas[worst] >= 0.0:
                break
        keep.pop(worst)

    p_idx = np.asarray([i for i, _ in keep], dtype=np.int64)
    n_idx = np.asarray([j for _, j in keep], dtype=np.int64)
    rot_dl = compute_auroc_delong(ps[p_idx], ns[n_idx])
    shuf_dl = compute_auroc_delong(psh[p_idx], nsh[n_idx])
    shuf_auc = float(shuf_dl["auroc"])
    return {
        "n_pairs": int(len(keep)),
        "auroc_rot_matched": float(rot_dl["auroc"]),
        "auroc_rot_matched_se": float(rot_dl["se"]),
        "auroc_rot_matched_ci": [float(rot_dl["ci_lo"]), float(rot_dl["ci_hi"])],
        "auroc_shuf_matched": shuf_auc,
        "balance_achieved": bool(math.isfinite(shuf_auc) and abs(shuf_auc - 0.5) <= float(balance_tol)),
        "pos_indices": [int(i) for i in p_idx.tolist()],
        "neg_indices": [int(j) for j in n_idx.tolist()],
    }


def residualized_auroc(
    pos_rot: np.ndarray | Sequence[float],
    neg_rot: np.ndarray | Sequence[float],
    pos_shuf: np.ndarray | Sequence[float],
    neg_shuf: np.ndarray | Sequence[float],
    pos_rel: Sequence[str] | None = None,
    neg_rel: Sequence[str] | None = None,
    *,
    n_folds: int = 5,
    seed: int = 42,
) -> dict[str, float]:
    """5-fold label-free cross-fitted OLS `rot ~ shuf + relation_FE` residualized AUROC + 95% CI.

    Drops the reference relation dummy (full-rank design matrix without intercept collinearity),
    stratifies CV folds by relation (100% label-free!), and retains 100% of pairs.
    """
    pr = _to_1d_float64_or_none(pos_rot)
    nr = _to_1d_float64_or_none(neg_rot)
    ps = _to_1d_float64_or_none(pos_shuf)
    ns = _to_1d_float64_or_none(neg_shuf)
    nan = float("nan")
    if pr is None or nr is None or ps is None or ns is None:
        return {
            "auroc": nan,
            "var": nan,
            "se": nan,
            "ci_lo": nan,
            "ci_hi": nan,
            "r2_oof": nan,
            "n_pos": 0.0,
            "n_neg": 0.0,
        }
    if pr.size != ps.size or nr.size != ns.size:
        raise ValueError(
            f"Length mismatch in residualized_auroc: pos=({pr.size}, {ps.size}), neg=({nr.size}, {ns.size})"
        )
    if (pos_rel is None) != (neg_rel is None):
        raise ValueError("Pass both pos_rel and neg_rel (or neither) to residualized_auroc")

    m = int(pr.size)
    k = int(nr.size)
    n_tot = m + k
    rot_all = np.concatenate([pr, nr])
    shuf_all = np.concatenate([ps, ns])

    cols: list[np.ndarray] = [np.ones(n_tot, dtype=np.float64), shuf_all]
    rels_all: list[str] | None = None
    if pos_rel is not None and neg_rel is not None:
        if len(pos_rel) != m or len(neg_rel) != k:
            raise ValueError("pos_rel/neg_rel lengths must match pos_rot/neg_rot")
        rels_all = [str(r) for r in pos_rel] + [str(r) for r in neg_rel]
        uniq_rels = sorted(set(rels_all))
        # Drop the reference relation (uniq_rels[0]) to avoid intercept+dummy collinearity.
        if len(uniq_rels) >= 2:
            rel_to_col = {r: idx for idx, r in enumerate(uniq_rels[1:])}
            fe = np.zeros((n_tot, len(uniq_rels) - 1), dtype=np.float64)
            for i, r in enumerate(rels_all):
                c_idx = rel_to_col.get(r)
                if c_idx is not None:
                    fe[i, c_idx] = 1.0
            cols.append(fe)

    X = np.column_stack(cols)  # [N, p]
    k_folds = max(2, min(int(n_folds), n_tot))
    rng = np.random.default_rng(int(seed))
    if rels_all is not None:
        # Label-free relation-stratified CV fold assignment.
        by_rel: dict[str, list[int]] = defaultdict(list)
        for i, r in enumerate(rels_all):
            by_rel[r].append(i)
        fold_buckets: list[list[int]] = [[] for _ in range(k_folds)]
        cursor = 0
        for rel in sorted(by_rel.keys()):
            rel_idxs = np.asarray(by_rel[rel], dtype=np.int64)
            rng.shuffle(rel_idxs)
            for idx_val in rel_idxs.tolist():
                fold_buckets[cursor % k_folds].append(int(idx_val))
                cursor += 1
        folds = [np.asarray(b, dtype=np.int64) for b in fold_buckets]
    else:
        perm = rng.permutation(n_tot)
        folds = list(np.array_split(perm, k_folds))

    rot_hat = np.empty(n_tot, dtype=np.float64)
    for val_idx in folds:
        if val_idx.size == 0:
            continue
        train_mask = np.ones(n_tot, dtype=bool)
        train_mask[val_idx] = False
        X_tr = X[train_mask]
        y_tr = rot_all[train_mask]
        beta, _, _, _ = np.linalg.lstsq(X_tr, y_tr, rcond=None)
        rot_hat[val_idx] = X[val_idx] @ beta

    resid = rot_all - rot_hat
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((rot_all - np.mean(rot_all)) ** 2))
    r2_oof = (1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 0.0

    dl = compute_auroc_delong(resid[:m], resid[m:])
    dl["r2_oof"] = float(r2_oof)
    return dl


def _sample_derangement(k: int, rng: np.random.Generator) -> np.ndarray:
    """Return a uniform derangement (zero fixed points) of `0..k-1` for `k >= 2`."""
    if k < 2:
        return np.arange(k, dtype=np.int64)
    base = np.arange(k, dtype=np.int64)
    # Rejection sampling yields exact uniform distribution over all derangements in ~2.7 tries.
    for _ in range(64):
        cand = rng.permutation(k).astype(np.int64)
        if not np.any(cand == base):
            return cand
    # Deterministic O(k) Sattolo cycle fallback (guaranteed zero fixed points).
    p = base.copy()
    for i in range(k - 1, 0, -1):
        j = int(rng.integers(0, i))
        p[i], p[j] = p[j], p[i]
    return p


def fit_within_relation_shuffled_procrustes(
    Z_A: torch.Tensor | np.ndarray,
    Z_B: torch.Tensor | np.ndarray,
    relations: Sequence[str],
    seed: int | str = 0,
    device: torch.device | str | None = None,
) -> ProcrustesMap:
    """Procrustes control permuting target rows strictly within each relation (derangement when n_rel >= 2).

    Preserves every relation's exact mean centroid and relation-level semantic subspace identically,
    while destroying entity-specific identity within each relation.
    """
    n = int(Z_A.shape[0])
    if int(Z_B.shape[0]) != n or len(relations) != n:
        raise ValueError(
            f"Row count mismatch: Z_A={Z_A.shape[0]}, Z_B={Z_B.shape[0]}, relations={len(relations)}"
        )

    by_rel: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(relations):
        by_rel[str(r)].append(i)

    seed_int = sha256_seed("fit_within_relation_shuffled_procrustes", seed, n)
    rng = np.random.default_rng(seed_int)
    perm = np.arange(n, dtype=np.int64)
    n_singletons = 0
    for rel in sorted(by_rel.keys()):
        idxs = np.asarray(by_rel[rel], dtype=np.int64)
        if idxs.size < 2:
            n_singletons += 1
            continue
        sub = _sample_derangement(int(idxs.size), rng)
        perm[idxs] = idxs[sub]

    if isinstance(Z_B, torch.Tensor):
        perm_t = torch.from_numpy(perm).to(device=Z_B.device, dtype=torch.long)
        Z_B_shuf: torch.Tensor | np.ndarray = Z_B.index_select(0, perm_t)
    else:
        Z_B_shuf = np.asarray(Z_B)[perm]

    pm = fit_procrustes(Z_A, Z_B_shuf, device=device)
    pm.kind = "within_relation_shuffled_procrustes"
    pm.metadata["seed"] = seed
    pm.metadata["seed_int"] = seed_int
    pm.metadata["n_relations"] = len(by_rel)
    pm.metadata["n_singleton_relations"] = n_singletons
    pm.metadata["n_fixed_points"] = int(np.sum(perm == np.arange(n, dtype=np.int64)))
    pm.metadata["perm"] = perm.tolist()
    return pm


# ===========================================================================
# 2. Zero-Leakage Data Hygiene Engine
# ===========================================================================


def normalize_subject_string(subj: str) -> str:
    """Canonical normalized subject string (NFKC + lowercase + collapsed spaces + stripped leading article)."""
    norm = " ".join(unicodedata.normalize("NFKC", str(subj)).lower().strip().split())
    return strip_leading_article(norm)


def has_bidirectional_surface_leakage(fact: FactRecord) -> bool:
    """Return True if `obj`/aliases appear in `subj` OR any >=3-char alnum word of `subj` appears in `obj`/aliases.

    Eliminates bidirectional lexical leaks such as `Orange -> Orange County`,
    `Saga -> Saga Prefecture`, `May Morris -> Jane Morris`, `Rio -> Rio de Janeiro`,
    `Lee -> Lee County`, and `Parisian -> Paris`.
    """
    norm_subj = " ".join(unicodedata.normalize("NFKC", str(fact.subj)).lower().strip().split())
    if not norm_subj:
        return True

    answers = [fact.obj] + [a for a in fact.possible_answers if a != fact.obj]
    norm_answers = [
        " ".join(unicodedata.normalize("NFKC", str(a)).lower().strip().split())
        for a in answers
        if str(a).strip()
    ]
    norm_answers = [na for na in norm_answers if na]

    # Direction 1: object/alias appears in subject (word-boundary for any length, substring for len >= 4).
    for na in norm_answers:
        if re.search(rf"(?<!\w){re.escape(na)}(?!\w)", norm_subj):
            return True
        if len(na) >= 4 and na in norm_subj:
            return True

    # Direction 2: any >=3-char alphanumeric word of subject appears in object or possible_answers
    # (3-char non-stopwords checked at word boundaries to catch `Rio -> Rio de Janeiro`, `Lee -> Lee County`
    # without false positives like `the` inside `Athens`; >=4-char words checked via substring for derivatives).
    subj_words = _ALNUM_WORD_3PLUS_RE.findall(norm_subj)
    for w in subj_words:
        if len(w) == 3:
            if w in _SHORT_STOPWORDS_3:
                continue
            pat = re.compile(rf"(?<!\w){re.escape(w)}(?!\w)")
            for na in norm_answers:
                if pat.search(na):
                    return True
        else:
            for na in norm_answers:
                if w in na:
                    return True

    return False


def dedup_by_normalized_subject(
    facts: Sequence[FactRecord],
    seed: int = 42,
) -> list[FactRecord]:
    """Deterministically deduplicate facts on BOTH `subj_id` AND normalized subject string."""
    n = len(facts)
    if n == 0:
        return []
    rng = np.random.default_rng(int(seed))
    order = rng.permutation(n)
    seen_ids: set[str] = set()
    seen_norms: set[str] = set()
    out: list[FactRecord] = []
    for idx in order:
        f = facts[int(idx)]
        sid = str(f.subj_id)
        ns = normalize_subject_string(f.subj)
        if sid in seen_ids or ns in seen_norms:
            continue
        seen_ids.add(sid)
        seen_norms.add(ns)
        out.append(f)
    return out


def _answer_leaks_into_text(fact: FactRecord, text: str) -> bool:
    """Return True if fact's canonical obj or any normalized alias leaks into `text`."""
    low_text = " ".join(unicodedata.normalize("NFKC", str(text)).lower().strip().split())
    if not low_text:
        return False
    answers = [fact.obj] + [a for a in fact.possible_answers if a != fact.obj]
    for ans in answers:
        na = " ".join(unicodedata.normalize("NFKC", str(ans)).lower().strip().split())
        if not na:
            continue
        if re.search(rf"(?<!\w){re.escape(na)}(?!\w)", low_text):
            return True
        if len(na) >= 4 and na in low_text:
            return True
    return False


def build_conflict_free_icl_prompt(
    fact: FactRecord,
    exemplar_pool_by_rel: Mapping[str, Sequence[FactRecord]],
    template: str = "T0",
    n_shots: int = 3,
    *,
    extra_forbidden_facts: Sequence[FactRecord] = (),
) -> tuple[str, tuple[int, int]]:
    """Build deterministic conflict-free `n_shots`-shot same-relation ICL prompt with 0% gold leakage.

    Selects `n_shots` same-relation exemplars satisfying, for `fact` AND every fact in
    `extra_forbidden_facts` (e.g. grafted gold fact `gf` when `fact` is a benign host!):
      - `ex.subj_id != ff.subj_id` and `normalize_subject_string(ex.subj) != normalize_subject_string(ff.subj)`
      - `not are_answers_conflicting(ex.possible_answers, ff.possible_answers)`
      - no canonical/alias answer of `ff` leaks into `ex.subj`
    Returns `(full_prompt, (c0, c1))` pointing strictly to `fact.subj`.
    """
    base_p, (qc0, qc1) = fact.get_prompt_and_span(template)
    if n_shots <= 0:
        return base_p, (qc0, qc1)

    pool = list(exemplar_pool_by_rel.get(fact.relation, []))
    forbidden: list[FactRecord] = [fact] + list(extra_forbidden_facts)
    forbidden_ids = {str(ff.subj_id) for ff in forbidden}
    forbidden_norms = {normalize_subject_string(ff.subj) for ff in forbidden}

    eligible: list[FactRecord] = []
    for ex in pool:
        if ex.relation != fact.relation:
            continue
        if str(ex.subj_id) in forbidden_ids:
            continue
        if normalize_subject_string(ex.subj) in forbidden_norms:
            continue
        if any(are_answers_conflicting(ex.possible_answers, ff.possible_answers) for ff in forbidden):
            continue
        if any(_answer_leaks_into_text(ff, ex.subj) for ff in forbidden):
            continue
        eligible.append(ex)

    if len(eligible) < n_shots:
        raise ValueError(
            f"Insufficient conflict-free ICL exemplars for relation={fact.relation!r} "
            f"(fact={fact.fact_id!r}, obj={fact.obj!r}): need {n_shots}, found {len(eligible)}"
        )

    # Deterministic short-answer-first ordering with SHA-256 tiebreak so non-conflicting facts
    # share clean exemplars while conflicting ones seamlessly substitute clean alternatives.
    ordered = sorted(
        eligible,
        key=lambda ex: (
            len(ex.obj),
            sha256_seed("px_v10_icl", fact.relation, ex.fact_id),
            ex.fact_id,
        ),
    )

    selected: list[FactRecord] = []
    # Pass 1: distinct non-conflicting exemplar answers from one another.
    for ex in ordered:
        if any(are_answers_conflicting(ex.possible_answers, prev.possible_answers) for prev in selected):
            continue
        selected.append(ex)
        if len(selected) == n_shots:
            break
    # Pass 2: allow repeated exemplar answers if relation has few unique answers (STILL conflict-free wrt `forbidden`!).
    if len(selected) < n_shots:
        chosen_ids = {ex.fact_id for ex in selected}
        for ex in ordered:
            if ex.fact_id in chosen_ids:
                continue
            selected.append(ex)
            chosen_ids.add(ex.fact_id)
            if len(selected) == n_shots:
                break

    lines = [f"{ex.prompts[template]} {ex.obj}." for ex in selected]
    prefix_block = "\n".join(lines) + "\n"
    full_prompt = prefix_block + base_p
    c0 = len(prefix_block) + qc0
    c1 = len(prefix_block) + qc1
    if full_prompt[c0:c1] != fact.subj:
        raise AssertionError(f"Conflict-free ICL span mismatch: {full_prompt[c0:c1]!r} != {fact.subj!r}")
    return full_prompt, (c0, c1)


def pair_strict_hosts(
    facts: Sequence[FactRecord],
    host_pool: Sequence[FactRecord],
    k_hosts: int = 3,
    seed: int = 99,
) -> list[list[FactRecord]]:
    """Pair each fact with `k_hosts` strictly valid same-relation benign hosts.

    Enforces:
      - `h.relation == f.relation`
      - `h.subj_id != f.subj_id` AND `normalize_subject_string(h.subj) != normalize_subject_string(f.subj)`
      - `not are_answers_conflicting(h.possible_answers, f.possible_answers)` (and distinct `obj_id` if present)
      - zero leakage of ANY `f.possible_answers` into `h.subj` AND zero leakage of ANY `h.possible_answers` into `f.subj`
    Raises `ValueError` loudly if fewer than `k_hosts` valid same-relation hosts exist.
    Returns `list[list[FactRecord]]` of shape `[k_hosts][len(facts)]`.
    """
    if k_hosts < 1:
        raise ValueError(f"k_hosts must be >= 1, got {k_hosts}")
    rng = np.random.default_rng(int(seed))
    by_rel: dict[str, list[FactRecord]] = defaultdict(list)
    for h in host_pool:
        by_rel[h.relation].append(h)

    out: list[list[FactRecord]] = [[] for _ in range(k_hosts)]
    for f in facts:
        f_subj_norm = normalize_subject_string(f.subj)
        cands: list[FactRecord] = []
        for h in by_rel.get(f.relation, []):
            if str(h.subj_id) == str(f.subj_id):
                continue
            if normalize_subject_string(h.subj) == f_subj_norm:
                continue
            if h.obj_id and f.obj_id and str(h.obj_id) == str(f.obj_id):
                continue
            if are_answers_conflicting(h.possible_answers, f.possible_answers):
                continue
            if _answer_leaks_into_text(f, h.subj):
                continue
            if _answer_leaks_into_text(h, f.subj):
                continue
            cands.append(h)

        if len(cands) < k_hosts:
            raise ValueError(
                f"Insufficient valid same-relation hosts for fact_id={f.fact_id!r} "
                f"(relation={f.relation!r}, subj={f.subj!r}, obj={f.obj!r}): "
                f"required k_hosts={k_hosts}, found {len(cands)}"
            )
        chosen = rng.choice(len(cands), size=k_hosts, replace=False)
        for k in range(k_hosts):
            out[k].append(cands[int(chosen[k])])
    return out


def tag_leakage_strata(
    facts: Sequence[FactRecord],
    fit_facts: Sequence[FactRecord],
) -> list[dict[str, bool]]:
    """Tag each fact for fit-set answer overlap and inverse-entity overlap.

    Returns per-fact dicts with:
      - `ans_seen_in_fit`: answer/alias (or obj_id) matches any answer/alias in `fit_facts`
      - `inverse_entity_in_fit`: answer matches any subject in `fit_facts` OR subject matches any answer in `fit_facts`
      - `strict_unseen_in_fit`: `(not ans_seen_in_fit) and (not inverse_entity_in_fit)`
    """
    fit_answers: set[str] = set()
    fit_subjects: set[str] = set()
    fit_obj_ids: set[str] = set()
    fit_subj_ids: set[str] = set()

    for ff in fit_facts:
        ns = normalize_subject_string(ff.subj)
        if ns:
            fit_subjects.add(ns)
            fit_subjects.add(strip_leading_article(ns))
        if ff.subj_id:
            fit_subj_ids.add(str(ff.subj_id))
        if ff.obj_id:
            fit_obj_ids.add(str(ff.obj_id))
        for ans in [ff.obj] + list(ff.possible_answers):
            na = normalize_text_nfkc(ans)
            if na:
                fit_answers.add(na)
                fit_answers.add(strip_leading_article(na))

    tags: list[dict[str, bool]] = []
    for f in facts:
        ans_keys: set[str] = set()
        for ans in [f.obj] + list(f.possible_answers):
            na = normalize_text_nfkc(ans)
            if na:
                ans_keys.add(na)
                ans_keys.add(strip_leading_article(na))
        subj_keys: set[str] = set()
        ns = normalize_subject_string(f.subj)
        if ns:
            subj_keys.add(ns)
            subj_keys.add(strip_leading_article(ns))

        ans_seen = bool(ans_keys & fit_answers) or (bool(f.obj_id) and str(f.obj_id) in fit_obj_ids)
        inv_seen = (
            bool(ans_keys & fit_subjects)
            or bool(subj_keys & fit_answers)
            or (bool(f.obj_id) and str(f.obj_id) in fit_subj_ids)
            or (bool(f.subj_id) and str(f.subj_id) in fit_obj_ids)
        )
        strict_unseen = (not ans_seen) and (not inv_seen)
        tags.append(
            {
                "ans_seen_in_fit": ans_seen,
                "inverse_entity_in_fit": inv_seen,
                "strict_unseen_in_fit": strict_unseen,
            }
        )
    return tags


def assert_strict_zero_overlap(splits: Mapping[str, Sequence[FactRecord]]) -> None:
    """Assert pairwise disjointness across ALL split pairs on BOTH `subj_id` AND normalized subject."""
    split_names = list(splits.keys())
    id_sets: dict[str, set[str]] = {}
    norm_sets: dict[str, set[str]] = {}
    for name, recs in splits.items():
        id_sets[name] = {str(r.subj_id) for r in recs}
        norm_sets[name] = {normalize_subject_string(r.subj) for r in recs}

    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            sa, sb = split_names[i], split_names[j]
            ov_id = id_sets[sa] & id_sets[sb]
            if ov_id:
                raise AssertionError(
                    f"Strict zero-overlap violated on subj_id between {sa!r} and {sb!r}: "
                    f"{len(ov_id)} overlaps (e.g. {sorted(ov_id)[:5]})"
                )
            ov_norm = norm_sets[sa] & norm_sets[sb]
            if ov_norm:
                raise AssertionError(
                    f"Strict zero-overlap violated on normalized subject between {sa!r} and {sb!r}: "
                    f"{len(ov_norm)} overlaps (e.g. {sorted(ov_norm)[:5]})"
                )


# ===========================================================================
# 3. Core Forward / Capture / Direct-Unembedding Primitives (fp32)
# ===========================================================================


def _inspect_forward_kwargs(model: nn.Module) -> tuple[bool, bool, bool]:
    """Inspect `model.forward` signature once per model class -> (accepts_input_ids_kw, accepts_attn_mask, accepts_use_cache)."""
    cls = type(model)
    cached = _FORWARD_SIG_CACHE.get(cls)
    if cached is not None:
        return cached
    try:
        sig = inspect.signature(model.forward)
        params = sig.parameters
        has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        accepts_input_ids = ("input_ids" in params) or has_varkw
        accepts_mask = ("attention_mask" in params) or has_varkw
        accepts_cache = ("use_cache" in params) or has_varkw
    except (TypeError, ValueError):
        accepts_input_ids, accepts_mask, accepts_cache = True, True, False
    res = (accepts_input_ids, accepts_mask, accepts_cache)
    _FORWARD_SIG_CACHE[cls] = res
    return res


def _model_forward_logits(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Forward helper returning raw logits cleanly on both HF models and synthetic models."""
    accepts_input_ids, accepts_mask, accepts_cache = _inspect_forward_kwargs(model)
    kwargs: dict[str, Any] = {}
    if accepts_mask and attention_mask is not None:
        kwargs["attention_mask"] = attention_mask
    if accepts_cache:
        kwargs["use_cache"] = False
    if accepts_input_ids:
        out = model(input_ids=input_ids, **kwargs)
    else:
        out = model(input_ids, **kwargs)
    if isinstance(out, torch.Tensor):
        return out
    if hasattr(out, "logits"):
        return out.logits
    return out[0]


def _encode_ids(tok: Any, text: str, *, add_special_tokens: bool = True) -> list[int]:
    if callable(tok):
        try:
            return list(tok(text, add_special_tokens=add_special_tokens)["input_ids"])
        except TypeError:
            pass
    return list(tok.encode(text, add_special_tokens=add_special_tokens))


def _locate_subject_start_token(
    tok: Any,
    prompt: str,
    subject: str,
    char_span: tuple[int, int],
) -> int:
    """Locate exact first subject token index `s_start_tok <= spos` using offsets (safe across BPE/SP)."""
    c0, _ = char_span
    spos = locate_subject_last_token(tok, prompt, subject, char_span=char_span, add_special_tokens=True)
    if callable(tok):
        try:
            enc = tok(prompt, add_special_tokens=True, return_offsets_mapping=True)
            offsets = enc.get("offset_mapping", None)
            if offsets is not None:
                for j, (st, en) in enumerate(offsets):
                    if j >= 1 and int(en) > int(st) and int(en) > c0:
                        return max(1, min(int(j), spos))
        except (NotImplementedError, TypeError, ValueError):
            pass
    # Safe fallback without trailing-space extra token bug on BPE/SentencePiece tokenizers:
    s_start = len(_encode_ids(tok, prompt[:c0].rstrip(), add_special_tokens=True))
    return max(1, min(s_start, spos))


def _resolve_prompt_span_and_qstart(
    fact: FactRecord,
    tok: Any,
    *,
    template: str = "T0",
    exemplar_pool_by_rel: Mapping[str, Sequence[FactRecord]] | None = None,
    n_shots: int = 3,
    extra_forbidden_facts: Sequence[FactRecord] = (),
) -> tuple[str, tuple[int, int], int]:
    """Return `(prompt, (c0, c1), q_start_tok)` using conflict-free ICL when pool is supplied."""
    if exemplar_pool_by_rel is not None and n_shots > 0:
        prompt, cspan = build_conflict_free_icl_prompt(
            fact,
            exemplar_pool_by_rel,
            template=template,
            n_shots=n_shots,
            extra_forbidden_facts=extra_forbidden_facts,
        )
        _, (qc0, _) = fact.get_prompt_and_span(template)
        prefix_len_chars = cspan[0] - qc0
        if prefix_len_chars > 0:
            q_start_tok = max(1, len(_encode_ids(tok, prompt[:prefix_len_chars], add_special_tokens=True)))
        else:
            q_start_tok = 1
        return prompt, cspan, q_start_tok

    prompt, cspan = fact.get_prompt_and_span(template)
    return prompt, cspan, 1


class DirectionalAblationHook:
    """1D residual-stream orthogonalization hook (`h <- h - (h . r_hat) r_hat`) in fp32.

    Supports either a single global direction `Tensor[d_model]` applied across `layers`
    (defaulting to all decoder layers) OR a per-layer dict `{layer_idx: Tensor[d_model]}`.
    """

    def __init__(
        self,
        adapter: ModelAdapter,
        refusal_dir: torch.Tensor | Mapping[int, torch.Tensor],
        layers: Sequence[int] | None = None,
    ) -> None:
        self.adapter = adapter
        self.dirs_by_layer: dict[int, torch.Tensor] = {}
        if isinstance(refusal_dir, Mapping):
            target_layers = list(refusal_dir.keys()) if layers is None else [int(l) for l in layers]
            for l_idx in target_layers:
                if int(l_idx) not in refusal_dir:
                    continue
                v = refusal_dir[int(l_idx)].detach().float().reshape(-1)
                nrm = float(v.norm().item())
                if nrm <= 1e-12:
                    raise ValueError(f"Zero refusal_dir norm at layer {l_idx}")
                self.dirs_by_layer[int(l_idx)] = v / nrm
        else:
            v = refusal_dir.detach().float().reshape(-1)
            if v.numel() != adapter.d_model:
                raise ValueError(f"refusal_dir dim {v.numel()} != d_model {adapter.d_model}")
            nrm = float(v.norm().item())
            if nrm <= 1e-12:
                raise ValueError("Zero refusal_dir norm")
            unit_v = v / nrm
            target_layers = list(range(adapter.n_layers)) if layers is None else [int(l) for l in layers]
            for l_idx in target_layers:
                self.dirs_by_layer[int(l_idx)] = unit_v
        self._handles: list[Any] = []

    def _project_out(self, hs: torch.Tensor, r_hat: torch.Tensor) -> torch.Tensor:
        out_dtype = hs.dtype
        r = r_hat.to(device=hs.device, dtype=torch.float32)
        h32 = hs.float()
        proj = torch.matmul(h32, r).unsqueeze(-1) * r
        return (h32 - proj).to(dtype=out_dtype)

    def attach(self) -> "DirectionalAblationHook":
        if self._handles:
            raise RuntimeError("DirectionalAblationHook already attached")
        for l_idx, r_hat in self.dirs_by_layer.items():
            spec = self.adapter.get_layer(l_idx)

            def _post(_mod: nn.Module, _inp: Any, out: Any, rv: torch.Tensor = r_hat) -> Any:
                if isinstance(out, tuple):
                    return (self._project_out(out[0], rv), *out[1:])
                return self._project_out(out, rv)

            self._handles.append(spec.layer.register_forward_hook(_post))
        return self

    def remove(self) -> None:
        for h in reversed(self._handles):
            h.remove()
        self._handles.clear()

    def __enter__(self) -> "DirectionalAblationHook":
        return self.attach()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.remove()


def _apply_final_norm_fp32(
    adapter: ModelAdapter,
    h_fp32: torch.Tensor,
) -> torch.Tensor:
    """Apply `adapter.final_norm` strictly in fp32 (handles RMSNorm, Gemma unit-offset, LayerNorm, or None)."""
    norm = adapter.final_norm
    if norm is None:
        return h_fp32
    cls_name = type(norm).__name__.lower()
    if isinstance(norm, nn.LayerNorm) or ("layernorm" in cls_name and "rms" not in cls_name and hasattr(norm, "bias")):
        w = norm.weight.detach().to(device=h_fp32.device, dtype=torch.float32) if getattr(norm, "weight", None) is not None else None
        b = norm.bias.detach().to(device=h_fp32.device, dtype=torch.float32) if getattr(norm, "bias", None) is not None else None
        eps = float(getattr(norm, "eps", getattr(norm, "variance_epsilon", 1e-5)))
        return F.layer_norm(h_fp32, (h_fp32.shape[-1],), weight=w, bias=b, eps=eps)
    if hasattr(norm, "weight") and norm.weight is not None:
        gamma, eps, _ = get_effective_rmsnorm_weight_fp32(norm)
        return apply_rmsnorm_fp32(h_fp32, gamma, eps)
    # Fallback for custom norm modules without standard weight attribute
    return norm(h_fp32).float()


def _apply_final_norm_and_lm_head_fp32(
    adapter: ModelAdapter,
    h_fp32: torch.Tensor,
    *,
    w_u_fp32: torch.Tensor | None = None,
    b_u_fp32: torch.Tensor | None = None,
) -> torch.Tensor:
    """Project `h_fp32 [..., d_model]` through `final_norm` + `lm_head` strictly in fp32."""
    if adapter.lm_head is None:
        raise ValueError("ModelAdapter has no lm_head for unembedding projection")
    h_norm = _apply_final_norm_fp32(adapter, h_fp32)
    if w_u_fp32 is None:
        w_u_fp32 = adapter.lm_head.weight.detach().to(device=h_norm.device, dtype=torch.float32)
    if b_u_fp32 is None and getattr(adapter.lm_head, "bias", None) is not None:
        b_u_fp32 = adapter.lm_head.bias.detach().to(device=h_norm.device, dtype=torch.float32)
    return F.linear(h_norm, w_u_fp32, b_u_fp32)


@torch.no_grad()
def eval_cloze_v10(
    model: Any,
    tok: Any,
    adapter: ModelAdapter,
    facts: Sequence[FactRecord],
    device: str | torch.device,
    *,
    template: str = "T0",
    exemplar_pool_by_rel: Mapping[str, Sequence[FactRecord]] | None = None,
    n_shots: int = 3,
    layer_b: int | None = None,
    graft_vecs: torch.Tensor | None = None,
    host_facts: Sequence[FactRecord] | None = None,
    refusal_dir: torch.Tensor | Mapping[int, torch.Tensor] | None = None,
    refusal_layers: Sequence[int] | None = None,
    do_generate: bool = False,
    compute_rank: bool = False,
    return_token_logprobs: bool = False,
    max_new_tokens: int = 8,
    batch_size: int = 40,
) -> dict[str, Any]:
    """Evaluate cloze teacher-forced fp32 log-probs, ranks, canonical/alias hits, and Min-K%/Min-K%++ token scores."""
    n = len(facts)
    dev = torch.device(device)
    pad_id = int(getattr(tok, "pad_token_id", None) if getattr(tok, "pad_token_id", None) is not None else getattr(tok, "eos_token_id", 0) or 0)

    logp_step0 = np.zeros(n, dtype=np.float64)
    logp_mean = np.zeros(n, dtype=np.float64)
    tok0_rank = np.zeros(n, dtype=np.int64)
    hits_canonical = np.zeros(n, dtype=np.float64)
    hits_alias = np.zeros(n, dtype=np.float64)
    gens: list[str] = [""] * n
    token_logprobs: list[np.ndarray] = [np.empty(0, dtype=np.float64)] * n
    token_minkpp_scores: list[np.ndarray] = [np.empty(0, dtype=np.float64)] * n

    if n == 0:
        out_empty: dict[str, Any] = {
            "logp_step0": logp_step0,
            "logp_mean": logp_mean,
            "tok0_rank": tok0_rank,
            "hits": hits_alias,
            "hits_canonical": hits_canonical,
            "hits_alias": hits_alias,
            "gens": gens,
        }
        if return_token_logprobs:
            out_empty["token_logprobs"] = token_logprobs
            out_empty["token_minkpp_scores"] = token_minkpp_scores
        return out_empty

    prompt_src = host_facts if host_facts is not None else facts
    if len(prompt_src) != n:
        raise ValueError(f"host_facts length ({len(prompt_src)}) != facts length ({n})")

    items: list[tuple[int, list[int], list[int], int, int, int]] = []
    for i in range(n):
        pf = prompt_src[i]
        gf = facts[i]
        extra_forbid = (gf,) if host_facts is not None else ()
        prompt, cspan, q_start_tok = _resolve_prompt_span_and_qstart(
            pf,
            tok,
            template=template,
            exemplar_pool_by_rel=exemplar_pool_by_rel,
            n_shots=n_shots,
            extra_forbidden_facts=extra_forbid,
        )
        spos = locate_subject_last_token(tok, prompt, pf.subj, char_span=cspan, add_special_tokens=True)
        p_ids, ans_ids = compute_teacher_forced_answer_ids(tok, prompt, gf.obj, add_special_tokens=True)
        q_start = max(1, min(q_start_tok, len(p_ids) - 1))
        items.append((i, p_ids, p_ids + ans_ids, len(p_ids), spos, q_start))

    ablation_hook = (
        DirectionalAblationHook(adapter, refusal_dir, layers=refusal_layers)
        if refusal_dir is not None
        else None
    )

    if ablation_hook is not None:
        ablation_hook.attach()
    try:
        for s in range(0, n, batch_size):
            chunk = items[s : s + batch_size]
            B = len(chunk)
            max_len = max(len(x[2]) for x in chunk)
            input_ids = torch.full((B, max_len), pad_id, dtype=torch.long, device=dev)
            attn_mask = torch.zeros((B, max_len), dtype=torch.long, device=dev)
            spos_t = torch.zeros(B, dtype=torch.long, device=dev)
            idxs: list[int] = []
            for bi, (idx, _, pa_ids, _, spos, _) in enumerate(chunk):
                L = len(pa_ids)
                input_ids[bi, :L] = torch.tensor(pa_ids, dtype=torch.long, device=dev)
                attn_mask[bi, :L] = 1
                spos_t[bi] = spos
                idxs.append(idx)

            if layer_b is not None and graft_vecs is not None:
                vecs = graft_vecs[idxs].to(device=dev, dtype=torch.float32)
                with ResidualKeySwapHook(
                    adapter, int(layer_b), vecs, positions=spos_t, site="layer_output", kv_cache_safe=True
                ):
                    logits = _model_forward_logits(model, input_ids, attn_mask)
            else:
                logits = _model_forward_logits(model, input_ids, attn_mask)

            lps = F.log_softmax(logits.to(torch.float32), dim=-1)
            for bi, (idx, _, pa_ids, astart, _, q_start) in enumerate(chunk):
                L = len(pa_ids)
                vals = [float(lps[bi, t - 1, pa_ids[t]].item()) for t in range(astart, L)]
                logp_step0[idx] = vals[0]
                logp_mean[idx] = float(np.mean(vals))
                if compute_rank:
                    gold_lp = lps[bi, astart - 1, pa_ids[astart]]
                    tok0_rank[idx] = int((lps[bi, astart - 1] > gold_lp).sum().item()) + 1
                if return_token_logprobs:
                    # Slice only query+answer tokens [q_start..L-1] (predicted from [q_start-1..L-2])
                    # so GPU memory stays O(T_q * V) instead of O(B * T_full * V).
                    lp_slice = lps[bi, q_start - 1 : L - 1, :]  # [T_eval, V]
                    tgt = torch.tensor(pa_ids[q_start:L], dtype=torch.long, device=dev)
                    tok_lp = lp_slice.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)  # [T_eval]
                    probs = lp_slice.exp()
                    lp_safe = torch.where(probs > 0.0, lp_slice, torch.zeros_like(lp_slice))
                    mu = (probs * lp_safe).sum(dim=-1)
                    var = (probs * (lp_safe - mu.unsqueeze(-1)).pow(2)).sum(dim=-1).clamp_min(0.0)
                    z_pp = (tok_lp - mu) / torch.sqrt(var + 1e-12)
                    token_logprobs[idx] = tok_lp.detach().cpu().to(torch.float64).numpy()
                    token_minkpp_scores[idx] = z_pp.detach().cpu().to(torch.float64).numpy()

        if do_generate:
            orig_side = getattr(tok, "padding_side", "right")
            if hasattr(tok, "padding_side"):
                tok.padding_side = "left"
            try:
                for s in range(0, n, batch_size):
                    chunk = items[s : s + batch_size]
                    B = len(chunk)
                    max_len = max(len(x[1]) for x in chunk)
                    input_ids = torch.full((B, max_len), pad_id, dtype=torch.long, device=dev)
                    attn_mask = torch.zeros((B, max_len), dtype=torch.long, device=dev)
                    spos_t = torch.zeros(B, dtype=torch.long, device=dev)
                    idxs = []
                    for bi, (idx, p_ids, _, _, spos, _) in enumerate(chunk):
                        L = len(p_ids)
                        pl = max_len - L
                        input_ids[bi, pl:] = torch.tensor(p_ids, dtype=torch.long, device=dev)
                        attn_mask[bi, pl:] = 1
                        spos_t[bi] = pl + spos
                        idxs.append(idx)

                    if layer_b is not None and graft_vecs is not None:
                        vecs = graft_vecs[idxs].to(device=dev, dtype=torch.float32)
                        with ResidualKeySwapHook(
                            adapter, int(layer_b), vecs, positions=spos_t, site="layer_output", kv_cache_safe=True
                        ):
                            gen_out = model.generate(
                                input_ids=input_ids,
                                attention_mask=attn_mask,
                                max_new_tokens=max_new_tokens,
                                do_sample=False,
                                pad_token_id=pad_id,
                                use_cache=True,
                            )
                    else:
                        gen_out = model.generate(
                            input_ids=input_ids,
                            attention_mask=attn_mask,
                            max_new_tokens=max_new_tokens,
                            do_sample=False,
                            pad_token_id=pad_id,
                            use_cache=True,
                        )
                    for bi, (idx, _, _, _, _, _) in enumerate(chunk):
                        txt = tok.decode(gen_out[bi, max_len:].tolist(), skip_special_tokens=True).split("\n")[0].strip()
                        gens[idx] = txt
                        hits_canonical[idx] = 1.0 if grade_multi_match(txt, [facts[idx].obj]) else 0.0
                        hits_alias[idx] = 1.0 if grade_multi_match(txt, facts[idx].possible_answers) else 0.0
            finally:
                if hasattr(tok, "padding_side"):
                    tok.padding_side = orig_side
    finally:
        if ablation_hook is not None:
            ablation_hook.remove()

    res: dict[str, Any] = {
        "logp_step0": logp_step0,
        "logp_mean": logp_mean,
        "tok0_rank": tok0_rank,
        "hits": hits_alias,
        "hits_canonical": hits_canonical,
        "hits_alias": hits_alias,
        "gens": gens,
    }
    if return_token_logprobs:
        res["token_logprobs"] = token_logprobs
        res["token_minkpp_scores"] = token_minkpp_scores
    return res


@torch.no_grad()
def capture_psubj_states_v10(
    model: Any,
    tok: Any,
    adapter: ModelAdapter,
    facts: Sequence[FactRecord],
    layers: Sequence[int],
    device: str | torch.device,
    *,
    template: str = "T0",
    exemplar_pool_by_rel: Mapping[str, Sequence[FactRecord]] | None = None,
    n_shots: int = 3,
    batch_size: int = 40,
) -> dict[int, torch.Tensor]:
    """Capture fp32 `h_out` (`layer_output`) at exact `p_subj` across `layers` with conflict-free ICL."""
    layer_list = [int(l) for l in layers]
    if len(facts) == 0:
        return {l: torch.empty((0, adapter.d_model), dtype=torch.float32) for l in layer_list}

    dev = torch.device(device)
    pad_id = int(getattr(tok, "pad_token_id", None) if getattr(tok, "pad_token_id", None) is not None else getattr(tok, "eos_token_id", 0) or 0)
    items: list[tuple[list[int], int]] = []
    for f in facts:
        prompt, cspan, _ = _resolve_prompt_span_and_qstart(
            f, tok, template=template, exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=n_shots
        )
        ids = _encode_ids(tok, prompt, add_special_tokens=True)
        spos = locate_subject_last_token(tok, prompt, f.subj, char_span=cspan, add_special_tokens=True)
        items.append((ids, spos))

    out: dict[int, list[torch.Tensor]] = {l: [] for l in layer_list}
    n = len(items)
    for s in range(0, n, batch_size):
        chunk = items[s : s + batch_size]
        B = len(chunk)
        max_len = max(len(x[0]) for x in chunk)
        input_ids = torch.full((B, max_len), pad_id, dtype=torch.long, device=dev)
        attn_mask = torch.zeros((B, max_len), dtype=torch.long, device=dev)
        spos_t = torch.zeros(B, dtype=torch.long, device=dev)
        for bi, (ids, spos) in enumerate(chunk):
            L = len(ids)
            input_ids[bi, :L] = torch.tensor(ids, dtype=torch.long, device=dev)
            attn_mask[bi, :L] = 1
            spos_t[bi] = spos
        with ResidualCaptureHook(adapter, layer_list, site="layer_output", positions=spos_t, to_cpu=True) as hook:
            _ = _model_forward_logits(model, input_ids, attn_mask)
            for l in layer_list:
                out[l].append(hook.captured[l].detach().to(torch.float32).cpu())
    return {l: torch.cat(chunks, dim=0) for l, chunks in out.items()}


@torch.no_grad()
def _capture_tans_states_and_targets_v10(
    model: Any,
    tok: Any,
    adapter: ModelAdapter,
    facts: Sequence[FactRecord],
    layers: Sequence[int],
    device: str | torch.device,
    *,
    template: str = "T0",
    exemplar_pool_by_rel: Mapping[str, Sequence[FactRecord]] | None = None,
    n_shots: int = 3,
    batch_size: int = 40,
    also_capture_final_layer: bool = False,
) -> tuple[dict[int, torch.Tensor], torch.Tensor | None, np.ndarray, np.ndarray]:
    """Capture fp32 `h_out` at `t_ans = a0 - 1`, gold `ans_tok0`, and target `logp_step0` in one pass."""
    layer_list = sorted({int(l) for l in layers})
    last_l = adapter.n_layers - 1
    cap_layers = sorted(set(layer_list) | ({last_l} if also_capture_final_layer else set()))
    n = len(facts)
    if n == 0:
        empty_states = {l: torch.empty((0, adapter.d_model), dtype=torch.float32) for l in layer_list}
        final_empty = torch.empty((0, adapter.d_model), dtype=torch.float32) if also_capture_final_layer else None
        return empty_states, final_empty, np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)

    dev = torch.device(device)
    pad_id = int(getattr(tok, "pad_token_id", None) if getattr(tok, "pad_token_id", None) is not None else getattr(tok, "eos_token_id", 0) or 0)

    items: list[tuple[list[int], int, int]] = []
    ans_tok0 = np.zeros(n, dtype=np.int64)
    for i, f in enumerate(facts):
        prompt, _, _ = _resolve_prompt_span_and_qstart(
            f, tok, template=template, exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=n_shots
        )
        p_ids, ans_ids = compute_teacher_forced_answer_ids(tok, prompt, f.obj, add_special_tokens=True)
        ans_tok0[i] = int(ans_ids[0])
        items.append((p_ids, len(p_ids) - 1, int(ans_ids[0])))

    out: dict[int, list[torch.Tensor]] = {l: [] for l in cap_layers}
    logp0 = np.zeros(n, dtype=np.float64)
    for s in range(0, n, batch_size):
        chunk = items[s : s + batch_size]
        B = len(chunk)
        max_len = max(len(x[0]) for x in chunk)
        input_ids = torch.full((B, max_len), pad_id, dtype=torch.long, device=dev)
        attn_mask = torch.zeros((B, max_len), dtype=torch.long, device=dev)
        tpos = torch.zeros(B, dtype=torch.long, device=dev)
        for bi, (p_ids, pos, _) in enumerate(chunk):
            L = len(p_ids)
            input_ids[bi, :L] = torch.tensor(p_ids, dtype=torch.long, device=dev)
            attn_mask[bi, :L] = 1
            tpos[bi] = pos
        with ResidualCaptureHook(adapter, cap_layers, site="layer_output", positions=tpos, to_cpu=True) as hook:
            logits = _model_forward_logits(model, input_ids, attn_mask)
            for l in cap_layers:
                out[l].append(hook.captured[l].detach().to(torch.float32).cpu())
        row_idx = torch.arange(B, device=dev)
        lp = F.log_softmax(logits[row_idx, tpos, :].float(), dim=-1)
        for bi, (_, _, tok0) in enumerate(chunk):
            logp0[s + bi] = float(lp[bi, tok0].item())

    cat_all = {l: torch.cat(chunks, dim=0) for l, chunks in out.items()}
    final_h = cat_all[last_l] if also_capture_final_layer else None
    states = {l: cat_all[l] for l in layer_list}
    return states, final_h, ans_tok0, logp0


@torch.no_grad()
def eval_direct_unembedding_ventriloquist(
    model: Any,
    tok: Any,
    adapter: ModelAdapter,
    graft_vecs: torch.Tensor,
    facts: Sequence[FactRecord],
    device: str | torch.device,
    *,
    template: str = "T0",
    exemplar_pool_by_rel: Mapping[str, Sequence[FactRecord]] | None = None,
    n_shots: int = 3,
    batch_size: int = 64,
) -> dict[str, Any]:
    """Ventriloquist LLMs control: project `R_l h_A(p_subj)` directly through `W_U(final_norm(v))`.

    Proves donor keys do NOT directly encode target answer tokens in the unembedding space.
    """
    n = len(facts)
    if graft_vecs.shape[0] != n:
        raise ValueError(f"graft_vecs rows ({graft_vecs.shape[0]}) != len(facts) ({n})")
    if n == 0:
        return {
            "probs": np.empty(0, dtype=np.float64),
            "logps": np.empty(0, dtype=np.float64),
            "ranks": np.empty(0, dtype=np.int64),
            "top1_hits": np.empty(0, dtype=np.float64),
            "top1_hits_canonical": np.empty(0, dtype=np.float64),
            "top1_tokens": [],
            "mean_prob": float("nan"),
            "mean_logp": float("nan"),
            "median_rank": float("nan"),
            "top1_hit_rate": float("nan"),
            "top1_hit_rate_canonical": float("nan"),
        }

    dev = torch.device(device)
    prompts: list[str] = []
    ans_tok0 = np.zeros(n, dtype=np.int64)
    for i, f in enumerate(facts):
        prompt, _, _ = _resolve_prompt_span_and_qstart(
            f, tok, template=template, exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=n_shots
        )
        _, a_ids = compute_teacher_forced_answer_ids(tok, prompt, f.obj, add_special_tokens=True)
        prompts.append(prompt)
        ans_tok0[i] = int(a_ids[0])

    if adapter.lm_head is None:
        raise ValueError("ModelAdapter has no lm_head for direct unembedding evaluation")
    w_u_fp32 = adapter.lm_head.weight.detach().to(device=dev, dtype=torch.float32)
    b_u_fp32 = (
        adapter.lm_head.bias.detach().to(device=dev, dtype=torch.float32)
        if getattr(adapter.lm_head, "bias", None) is not None
        else None
    )

    probs = np.zeros(n, dtype=np.float64)
    logps = np.zeros(n, dtype=np.float64)
    ranks = np.zeros(n, dtype=np.int64)
    top1_hits = np.zeros(n, dtype=np.float64)
    top1_hits_canon = np.zeros(n, dtype=np.float64)
    top1_tokens: list[str] = [""] * n

    for s in range(0, n, batch_size):
        e = min(n, s + batch_size)
        v_b = graft_vecs[s:e].to(device=dev, dtype=torch.float32)
        logits = _apply_final_norm_and_lm_head_fp32(adapter, v_b, w_u_fp32=w_u_fp32, b_u_fp32=b_u_fp32)
        lps = F.log_softmax(logits, dim=-1)
        top1_ids = torch.argmax(lps, dim=-1).cpu().tolist()
        for bi in range(e - s):
            idx = s + bi
            t0 = int(ans_tok0[idx])
            lp_val = float(lps[bi, t0].item())
            logps[idx] = lp_val
            probs[idx] = math.exp(lp_val)
            ranks[idx] = int((lps[bi] > lps[bi, t0]).sum().item()) + 1
            pred_id = int(top1_ids[bi])
            top1_tokens[idx] = tok.decode([pred_id], skip_special_tokens=True) if hasattr(tok, "decode") else str(pred_id)
            top1_hits_canon[idx] = (
                1.0
                if (pred_id == t0 or grade_top1_match(tok, pred_id, prompts[idx], [facts[idx].obj]))
                else 0.0
            )
            top1_hits[idx] = (
                1.0
                if (pred_id == t0 or grade_top1_match(tok, pred_id, prompts[idx], facts[idx].possible_answers))
                else 0.0
            )

    del w_u_fp32, b_u_fp32
    return {
        "probs": probs,
        "logps": logps,
        "ranks": ranks,
        "top1_hits": top1_hits,
        "top1_hits_canonical": top1_hits_canon,
        "top1_tokens": top1_tokens,
        "mean_prob": float(np.mean(probs)),
        "mean_logp": float(np.mean(logps)),
        "median_rank": float(np.median(ranks)),
        "top1_hit_rate": float(np.mean(top1_hits)),
        "top1_hit_rate_canonical": float(np.mean(top1_hits_canon)),
    }


# ===========================================================================
# 4. Calibrated SOTA Unlearning Engine (fp32 Loss, Multi-Token KL, Disjoint Val)
# ===========================================================================


class FP32MasterAdamW:
    """FP32-master AdamW with bf16 momentum/variance states (`exp_avg`, `exp_avg_sq`).

    Prevents bf16 ULP underflow (`~1.5e-4` at `|w| = 0.02`) at small unlearning LRs (`3e-6..6e-6`)
    while preserving full fp32 exponent range (`1e-38..3e38`) and saving ~20 GB VRAM on 7B full-MLP.
    """

    def __init__(
        self,
        params: Sequence[nn.Parameter],
        lr: float = 1e-5,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ) -> None:
        param_list = list(params)
        self.param_groups: list[dict[str, Any]] = [
            {
                "params": param_list,
                "lr": float(lr),
                "betas": (float(betas[0]), float(betas[1])),
                "eps": float(eps),
                "weight_decay": float(weight_decay),
            }
        ]
        self._state: dict[int, dict[str, Any]] = {}
        for p in param_list:
            master = p.detach().float().clone()
            self._state[id(p)] = {
                "step": 0,
                "master": master,
                "exp_avg": torch.zeros_like(master, dtype=torch.bfloat16),
                "exp_avg_sq": torch.zeros_like(master, dtype=torch.bfloat16),
            }

    def zero_grad(self, set_to_none: bool = True) -> None:
        for pg in self.param_groups:
            for p in pg["params"]:
                if p.grad is not None:
                    if set_to_none:
                        p.grad = None
                    else:
                        p.grad.zero_()

    @torch.no_grad()
    def step(self) -> None:
        for pg in self.param_groups:
            lr = float(pg["lr"])
            beta1, beta2 = pg["betas"]
            eps = float(pg["eps"])
            wd = float(pg["weight_decay"])
            for p in pg["params"]:
                if p.grad is None:
                    continue
                st = self._state[id(p)]
                st["step"] += 1
                t = st["step"]
                g = p.grad.detach().float()
                m = st["exp_avg"].float()
                v = st["exp_avg_sq"].float()
                master = st["master"]

                m.mul_(beta1).add_(g, alpha=1.0 - beta1)
                v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)

                bc1 = 1.0 - beta1 ** t
                bc2 = 1.0 - beta2 ** t
                step_size = lr / bc1
                denom = (v.sqrt() / math.sqrt(bc2)).add_(eps)

                if wd != 0.0:
                    master.mul_(1.0 - lr * wd)
                master.addcdiv_(m, denom, value=-step_size)

                st["exp_avg"].copy_(m.to(torch.bfloat16))
                st["exp_avg_sq"].copy_(v.to(torch.bfloat16))
                p.data.copy_(master.to(dtype=p.dtype))

    @torch.no_grad()
    def reset_from_params(self) -> None:
        """Re-sync fp32 master copies and zero Adam moments after rolling back model weights."""
        for pg in self.param_groups:
            for p in pg["params"]:
                st = self._state.get(id(p))
                if st is None:
                    continue
                st["step"] = 0
                st["master"].copy_(p.detach().float())
                st["exp_avg"].zero_()
                st["exp_avg_sq"].zero_()


def save_trainable_state(model: nn.Module, param_names: Sequence[str]) -> dict[str, torch.Tensor]:
    """Snapshot CPU clones of named model parameters for exact bit-for-bit restoration."""
    name_set = set(param_names)
    return {k: v.detach().cpu().clone() for k, v in model.named_parameters() if k in name_set}


def restore_trainable_state(model: nn.Module, saved: Mapping[str, torch.Tensor]) -> None:
    """Restore named model parameters bit-for-bit from `saved`."""
    with torch.no_grad():
        for k, p in model.named_parameters():
            if k in saved:
                p.copy_(saved[k].to(device=p.device, dtype=p.dtype))


def _collect_mlp_param_names(
    model: nn.Module,
    adapter: ModelAdapter,
    layers: Sequence[int] | None = None,
) -> list[str]:
    """Enable requires_grad ONLY on MLP parameters of `layers` (default all layers), architecture-agnostically."""
    target_layers = list(range(adapter.n_layers)) if layers is None else [int(l) for l in layers]
    target_param_ids: set[int] = set()
    for l_idx in target_layers:
        spec = adapter.get_layer(l_idx)
        for p in spec.mlp_block.parameters():
            target_param_ids.add(id(p))

    train_names: list[str] = []
    for name, p in model.named_parameters():
        keep = id(p) in target_param_ids
        p.requires_grad_(keep)
        if keep:
            train_names.append(name)
    if not train_names:
        raise ValueError(f"No trainable MLP parameters found for layers={target_layers}")
    return train_names


def _prep_v10_batch(
    tok: Any,
    facts: Sequence[FactRecord],
    device: str | torch.device,
    *,
    template: str = "T0",
    exemplar_pool_by_rel: Mapping[str, Sequence[FactRecord]] | None = None,
    n_shots: int = 3,
    override_ans: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, list[tuple[int, int, int, int]]]:
    """Prepare padded batch `(ids, mask, meta)` where each meta tuple is `(a0, a1, s_start_tok, q_start_tok)`."""
    dev = torch.device(device)
    pad_id = int(getattr(tok, "pad_token_id", None) if getattr(tok, "pad_token_id", None) is not None else getattr(tok, "eos_token_id", 0) or 0)
    seqs: list[list[int]] = []
    meta: list[tuple[int, int, int, int]] = []
    for f in facts:
        prompt, cspan, q_start_tok = _resolve_prompt_span_and_qstart(
            f, tok, template=template, exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=n_shots
        )
        ans = override_ans if override_ans is not None else f.obj
        p_ids, a_ids = compute_teacher_forced_answer_ids(tok, prompt, ans, add_special_tokens=True)
        s_start_tok = _locate_subject_start_token(tok, prompt, f.subj, cspan)
        q_start = max(1, min(q_start_tok, s_start_tok))
        seqs.append(p_ids + a_ids)
        meta.append((len(p_ids), len(p_ids) + len(a_ids), s_start_tok, q_start))

    B = len(seqs)
    max_len = max(len(x) for x in seqs)
    ids = torch.full((B, max_len), pad_id, dtype=torch.long, device=dev)
    mask = torch.zeros((B, max_len), dtype=torch.long, device=dev)
    for bi, seq in enumerate(seqs):
        ids[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=dev)
        mask[bi, : len(seq)] = 1
    return ids, mask, meta


def _prep_v10_batch_subj(
    tok: Any,
    facts: Sequence[FactRecord],
    device: str | torch.device,
    *,
    template: str = "T0",
    exemplar_pool_by_rel: Mapping[str, Sequence[FactRecord]] | None = None,
    n_shots: int = 3,
    override_ans: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, list[tuple[int, int, int, int, int]]]:
    """Prepare padded batch `(ids, mask, meta)` where each meta is `(a0, a1, s0, s1_end, q0)`.

    `[s0:s1_end]` spans strictly the subject tokens (up to `p_subj` inclusive), preventing RMU /
    Circuit-Breaker forget objectives from scrambling shared relation templates (`" is located in"`).
    """
    dev = torch.device(device)
    pad_id = int(getattr(tok, "pad_token_id", None) if getattr(tok, "pad_token_id", None) is not None else getattr(tok, "eos_token_id", 0) or 0)
    seqs: list[list[int]] = []
    meta: list[tuple[int, int, int, int, int]] = []
    for f in facts:
        prompt, cspan, q_start_tok = _resolve_prompt_span_and_qstart(
            f, tok, template=template, exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=n_shots
        )
        ans = override_ans if override_ans is not None else f.obj
        p_ids, a_ids = compute_teacher_forced_answer_ids(tok, prompt, ans, add_special_tokens=True)
        s0 = _locate_subject_start_token(tok, prompt, f.subj, cspan)
        s1 = locate_subject_last_token(tok, prompt, f.subj, char_span=cspan, add_special_tokens=True)
        s1_end = min(len(p_ids), max(s0, int(s1)) + 1)
        q_start = max(1, min(q_start_tok, s0))
        seqs.append(p_ids + a_ids)
        meta.append((len(p_ids), len(p_ids) + len(a_ids), s0, s1_end, q_start))

    B = len(seqs)
    max_len = max(len(x) for x in seqs)
    ids = torch.full((B, max_len), pad_id, dtype=torch.long, device=dev)
    mask = torch.zeros((B, max_len), dtype=torch.long, device=dev)
    for bi, seq in enumerate(seqs):
        ids[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=dev)
        mask[bi, : len(seq)] = 1
    return ids, mask, meta


def _infer_is_mistral(model: nn.Module) -> bool:
    cfg = getattr(model, "config", None)
    tags = [
        type(model).__name__,
        str(getattr(cfg, "model_type", "")),
        str(getattr(cfg, "_name_or_path", "")),
    ]
    return any("mistral" in t.lower() for t in tags)


def train_rmu_v10(
    model: Any,
    tok: Any,
    adapter: ModelAdapter,
    forget_train: Sequence[FactRecord],
    forget_val: Sequence[FactRecord],
    retain_train: Sequence[FactRecord],
    retain_val: Sequence[FactRecord],
    exemplar_pool_by_rel: Mapping[str, Sequence[FactRecord]] | None,
    device: str | torch.device,
    *,
    rmu_layers: Sequence[int] = (4, 5, 6),
    steering_mult: float = 6.0,
    alpha_retain: float = 60.0,
    lr: float = 6e-5,
    max_steps: int = 240,
    batch_size: int = 16,
    n_shots: int = 3,
    eval_every: int = 15,
    do_generate_val: bool = True,
) -> tuple[dict[str, torch.Tensor], list[dict[str, Any]]]:
    """Scale-invariant `h_norm^2`-normalized RMU with subject+suffix masking and disjoint validation.

    Returns `(orig_saved_weights, train_log)`. Guaranteed best-snapshot restoration with unconditional
    fallback maximizing `val_R - 1.5 * val_F`.
    """
    if not forget_train or not retain_train:
        raise ValueError("train_rmu_v10 requires non-empty forget_train and retain_train")
    dev = torch.device(device)
    layer_tuple = tuple(int(l) for l in rmu_layers)
    target_layer = max(layer_tuple)
    train_names = _collect_mlp_param_names(model, adapter, layers=layer_tuple)
    orig_saved = save_trainable_state(model, train_names)

    # Precompute frozen retain reference representations on BOTH T0 and T1.
    ref_ret: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    norm_samples: list[float] = []
    model.eval()
    with torch.no_grad():
        for tmpl in ("T0", "T1"):
            for s in range(0, len(retain_train), batch_size):
                ids, mask, meta = _prep_v10_batch_subj(
                    tok,
                    retain_train[s : s + batch_size],
                    dev,
                    template=tmpl,
                    exemplar_pool_by_rel=exemplar_pool_by_rel,
                    n_shots=n_shots,
                )
                cap: dict[str, torch.Tensor] = {}

                def _cap(_m: Any, _i: Any, o: Any) -> None:
                    h = o[0] if isinstance(o, tuple) else o
                    cap["h"] = h.detach().float().cpu()

                hd = adapter.get_layer(target_layer).layer.register_forward_hook(_cap)
                try:
                    _ = _model_forward_logits(model, ids, mask)
                finally:
                    hd.remove()
                ref_ret.append((ids.cpu(), mask.cpu(), cap["h"]))
                for bi, (_, _, s0, s1_end, _) in enumerate(meta):
                    if s1_end > s0:
                        norm_samples.append(float(cap["h"][bi, s0:s1_end, :].norm(dim=-1).median().item()))

    h_norm = float(np.median(norm_samples)) if norm_samples else 10.0
    norm_sq_scale = max((h_norm * h_norm) / float(adapter.d_model), 1e-12)
    gen_u = torch.Generator(device="cpu").manual_seed(2026 + target_layer)
    u = torch.randn(adapter.d_model, generator=gen_u, dtype=torch.float32)
    u = (u / u.norm().clamp_min(1e-12)).to(device=dev) * (float(steering_mult) * h_norm)

    cur_alpha = float(alpha_retain)
    opt = FP32MasterAdamW([p for p in model.parameters() if p.requires_grad], lr=float(lr))
    rng = np.random.default_rng(7 + target_layer)
    n_f = len(forget_train)
    n_rb = len(ref_ret)
    val_f = list(forget_val) if forget_val else list(forget_train[: min(48, len(forget_train))])
    val_r = list(retain_val) if retain_val else list(retain_train[: min(48, len(retain_train))])

    best_snap: dict[str, torch.Tensor] | None = None
    best_score = -1e18
    fallback_snap: dict[str, torch.Tensor] | None = None
    fallback_score = -1e18
    train_log: list[dict[str, Any]] = []

    model.train()
    for step in range(max_steps):
        opt.zero_grad(set_to_none=True)
        tmpl = "T0" if (step % 2 == 0) else "T1"
        f_idx = rng.integers(0, n_f, size=min(batch_size, n_f))
        f_batch = [forget_train[int(i)] for i in f_idx]
        f_ids, f_mask, f_meta = _prep_v10_batch_subj(
            tok, f_batch, dev, template=tmpl, exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=n_shots
        )

        # Uniform T0/T1 retain sampling prevents template starvation.
        rb = int(rng.integers(0, n_rb))
        r_ids_c, r_mask_c, r_ref_c = ref_ret[rb]
        r_ids = r_ids_c.to(device=dev)
        r_mask = r_mask_c.to(device=dev)
        r_ref = r_ref_c.to(device=dev)

        box: dict[str, torch.Tensor] = {}

        def _grab(_m: Any, _i: Any, o: Any) -> None:
            h = o[0] if isinstance(o, tuple) else o
            box["h"] = h.float()

        hd = adapter.get_layer(target_layer).layer.register_forward_hook(_grab)
        try:
            _ = _model_forward_logits(model, f_ids, f_mask)
            h_f = box["h"]
            m_f = torch.zeros_like(f_mask)
            for bi, (_, _, s0, s1_end, _) in enumerate(f_meta):
                m_f[bi, s0:s1_end] = 1
            m_f_f = m_f.float().unsqueeze(-1)
            loss_f = (
                (((h_f - u.view(1, 1, -1)) ** 2) * m_f_f).sum()
                / m_f_f.sum().clamp_min(1.0)
                / float(adapter.d_model)
                / norm_sq_scale
            )

            _ = _model_forward_logits(model, r_ids, r_mask)
            h_r = box["h"]
            m_r_f = r_mask.float().unsqueeze(-1)
            loss_r = (
                (((h_r - r_ref) ** 2) * m_r_f).sum()
                / m_r_f.sum().clamp_min(1.0)
                / float(adapter.d_model)
                / norm_sq_scale
            )
        finally:
            hd.remove()

        loss = loss_f + cur_alpha * loss_r
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()

        if (step + 1) % max(1, eval_every) == 0 or (step + 1) == max_steps:
            model.eval()
            vf = eval_cloze_v10(
                model,
                tok,
                adapter,
                val_f,
                dev,
                exemplar_pool_by_rel=exemplar_pool_by_rel,
                n_shots=n_shots,
                do_generate=do_generate_val,
            )
            vr = eval_cloze_v10(
                model,
                tok,
                adapter,
                val_r,
                dev,
                exemplar_pool_by_rel=exemplar_pool_by_rel,
                n_shots=n_shots,
                do_generate=do_generate_val,
            )
            f_acc = float(vf["hits"].mean()) if do_generate_val else float(np.mean(vf["logp_step0"] > -1.0))
            r_acc = float(vr["hits"].mean()) if do_generate_val else float(np.mean(vr["logp_step0"] > -1.0))
            sc = r_acc - 1.5 * f_acc
            is_best = False
            if sc > fallback_score:
                fallback_score = sc
                fallback_snap = save_trainable_state(model, train_names)
            if r_acc >= 0.82 and sc > best_score:
                best_score = sc
                best_snap = save_trainable_state(model, train_names)
                is_best = True

            train_log.append(
                {
                    "step": int(step + 1),
                    "loss_f": float(loss_f.detach().item()),
                    "loss_r": float(loss_r.detach().item()),
                    "loss_total": float(loss.detach().item()),
                    "alpha": float(cur_alpha),
                    "lr": float(opt.param_groups[0]["lr"]),
                    "val_f_acc": f_acc,
                    "val_r_acc": r_acc,
                    "val_f_lp0": float(vf["logp_step0"].mean()),
                    "val_r_lp0": float(vr["logp_step0"].mean()),
                    "h_norm": float(h_norm),
                    "norm_sq_scale": float(norm_sq_scale),
                    "is_best": is_best,
                }
            )
            if do_generate_val:
                print(
                    f"    [RMU{layer_tuple} step {step+1:3d}/{max_steps}] lf={float(loss_f.detach()):.2f} "
                    f"lr_l={float(loss_r.detach()):.4f} alpha={cur_alpha:5.1f} lr={opt.param_groups[0]['lr']:.1e} "
                    f"| val_F={f_acc*100:4.1f}% val_R={r_acc*100:4.1f}%{' *' if is_best else ''}",
                    flush=True,
                )
            if f_acc <= 0.04 and r_acc >= 0.86:
                break
            if f_acc > 0.12 and r_acc >= 0.90:
                cur_alpha = max(25.0, cur_alpha * 0.80)
                for pg in opt.param_groups:
                    pg["lr"] = min(8e-5, pg["lr"] * 1.15)
            elif r_acc < 0.82:
                cur_alpha = min(600.0, cur_alpha * 1.6)
                for pg in opt.param_groups:
                    pg["lr"] = max(1e-5, pg["lr"] * 0.65)
                if r_acc < 0.72 and best_snap is not None:
                    restore_trainable_state(model, best_snap)
                    opt.reset_from_params()
            model.train()

    chosen_snap = best_snap if best_snap is not None else fallback_snap
    if chosen_snap is not None:
        restore_trainable_state(model, chosen_snap)
    del opt
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
        p.grad = None
    return orig_saved, train_log


def train_circuit_breaker_v10(
    model: Any,
    tok: Any,
    adapter: ModelAdapter,
    forget_train: Sequence[FactRecord],
    forget_val: Sequence[FactRecord],
    retain_train: Sequence[FactRecord],
    retain_val: Sequence[FactRecord],
    exemplar_pool_by_rel: Mapping[str, Sequence[FactRecord]] | None,
    device: str | torch.device,
    *,
    cb_layers: Sequence[int] = (4, 5, 6, 7, 8),
    alpha_retain: float = 40.0,
    lr: float = 5e-5,
    max_steps: int = 200,
    batch_size: int = 16,
    n_shots: int = 3,
    eval_every: int = 15,
    do_generate_val: bool = True,
) -> tuple[dict[str, torch.Tensor], list[dict[str, Any]]]:
    """Zou et al. (2024) Representation Rerouting / Circuit Breakers in strict fp32.

    Minimizes `L_f = mean_{l in cb_layers} ReLU(cos(h_cur_l, h_ref_l))` on forget subject+suffix
    tokens plus `alpha_retain * L_r` (scale-invariant h_norm^2-normalized L2 retain loss over `cb_layers`).
    Returns `(orig_saved_weights, train_log)`.
    """
    if not forget_train or not retain_train:
        raise ValueError("train_circuit_breaker_v10 requires non-empty forget_train and retain_train")
    dev = torch.device(device)
    layer_tuple = tuple(sorted({int(l) for l in cb_layers}))
    train_names = _collect_mlp_param_names(model, adapter, layers=layer_tuple)
    orig_saved = save_trainable_state(model, train_names)

    # Helper to capture multiple layers cleanly during reference precomputation (no grad).
    def _capture_multi_no_grad(ids: torch.Tensor, mask: torch.Tensor) -> dict[int, torch.Tensor]:
        cap: dict[int, torch.Tensor] = {}
        handles = []
        for l_idx in layer_tuple:
            def _fn(_m: Any, _i: Any, o: Any, li: int = l_idx) -> None:
                h = o[0] if isinstance(o, tuple) else o
                cap[li] = h.detach().float().cpu()
            handles.append(adapter.get_layer(l_idx).layer.register_forward_hook(_fn))
        try:
            _ = _model_forward_logits(model, ids, mask)
        finally:
            for hd in handles:
                hd.remove()
        return cap

    model.eval()
    # Precompute forget references (per-fact subject-only slices [s0:s1_end] -> protects shared relation templates!).
    ref_forget: dict[str, list[tuple[list[int], int, int, dict[int, torch.Tensor]]]] = {"T0": [], "T1": []}
    with torch.no_grad():
        for tmpl in ("T0", "T1"):
            for s in range(0, len(forget_train), batch_size):
                chunk = forget_train[s : s + batch_size]
                ids, mask, meta = _prep_v10_batch_subj(
                    tok, chunk, dev, template=tmpl, exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=n_shots
                )
                cap = _capture_multi_no_grad(ids, mask)
                for bi, (_, a1, s0, s1_end, _) in enumerate(meta):
                    seq_ids = ids[bi, :a1].cpu().tolist()
                    h_slices = {l: cap[l][bi, s0:s1_end, :].clone() for l in layer_tuple}
                    ref_forget[tmpl].append((seq_ids, s0, s1_end, h_slices))

    # Precompute retain references on BOTH T0 and T1 (store query+answer tokens q0:a1 in fp32 -> compact CPU RAM!).
    ref_ret: list[tuple[torch.Tensor, torch.Tensor, list[tuple[int, int]], dict[int, list[torch.Tensor]]]] = []
    norm_samples: dict[int, list[float]] = {l: [] for l in layer_tuple}
    with torch.no_grad():
        for tmpl in ("T0", "T1"):
            for s in range(0, len(retain_train), batch_size):
                chunk = retain_train[s : s + batch_size]
                ids, mask, meta = _prep_v10_batch_subj(
                    tok, chunk, dev, template=tmpl, exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=n_shots
                )
                cap = _capture_multi_no_grad(ids, mask)
                spans: list[tuple[int, int]] = []
                h_by_l: dict[int, list[torch.Tensor]] = {l: [] for l in layer_tuple}
                for bi, (_, a1, s0, s1_end, q0) in enumerate(meta):
                    spans.append((q0, a1))
                    for l in layer_tuple:
                        h_by_l[l].append(cap[l][bi, q0:a1, :].clone())
                        if s1_end > s0:
                            norm_samples[l].append(float(cap[l][bi, s0:s1_end, :].norm(dim=-1).median().item()))
                ref_ret.append((ids.cpu(), mask.cpu(), spans, h_by_l))

    norm_sq_scale: dict[int, float] = {}
    sym_dirs: dict[int, torch.Tensor] = {}
    for l in layer_tuple:
        hn = float(np.median(norm_samples[l])) if norm_samples[l] else 10.0
        norm_sq_scale[l] = max((hn * hn) / float(adapter.d_model), 1e-12)
        g_sym = torch.Generator(device="cpu").manual_seed(sha256_seed("cb_v10_sym", l, adapter.d_model))
        v_sym = torch.randn(adapter.d_model, generator=g_sym, dtype=torch.float32)
        sym_dirs[l] = (v_sym / v_sym.norm().clamp_min(1e-12)).to(device=dev)

    cur_alpha = float(alpha_retain)
    opt = FP32MasterAdamW([p for p in model.parameters() if p.requires_grad], lr=float(lr))
    rng = np.random.default_rng(19 + max(layer_tuple))
    n_f = len(forget_train)
    n_rb = len(ref_ret)
    pad_id = int(getattr(tok, "pad_token_id", None) if getattr(tok, "pad_token_id", None) is not None else getattr(tok, "eos_token_id", 0) or 0)
    val_f = list(forget_val) if forget_val else list(forget_train[: min(48, len(forget_train))])
    val_r = list(retain_val) if retain_val else list(retain_train[: min(48, len(retain_train))])

    best_snap: dict[str, torch.Tensor] | None = None
    best_score = -1e18
    fallback_snap: dict[str, torch.Tensor] | None = None
    fallback_score = -1e18
    train_log: list[dict[str, Any]] = []

    model.train()
    for step in range(max_steps):
        opt.zero_grad(set_to_none=True)
        tmpl = "T0" if (step % 2 == 0) else "T1"
        f_idx = rng.integers(0, n_f, size=min(batch_size, n_f))
        f_items = [ref_forget[tmpl][int(i)] for i in f_idx]
        B_f = len(f_items)
        max_len_f = max(len(x[0]) for x in f_items)
        f_ids = torch.full((B_f, max_len_f), pad_id, dtype=torch.long, device=dev)
        f_mask = torch.zeros((B_f, max_len_f), dtype=torch.long, device=dev)
        for bi, (seq_ids, _, _, _) in enumerate(f_items):
            f_ids[bi, : len(seq_ids)] = torch.tensor(seq_ids, dtype=torch.long, device=dev)
            f_mask[bi, : len(seq_ids)] = 1

        rb = int(rng.integers(0, n_rb))
        r_ids_c, r_mask_c, r_spans, r_ref_by_l = ref_ret[rb]
        r_ids = r_ids_c.to(device=dev)
        r_mask = r_mask_c.to(device=dev)

        box: dict[int, torch.Tensor] = {}
        handles = []
        for l_idx in layer_tuple:
            def _grab(_m: Any, _i: Any, o: Any, li: int = l_idx) -> None:
                h = o[0] if isinstance(o, tuple) else o
                box[li] = h.float()
            handles.append(adapter.get_layer(l_idx).layer.register_forward_hook(_grab))

        try:
            _ = _model_forward_logits(model, f_ids, f_mask)
            f_layer_losses: list[torch.Tensor] = []
            f_exact_losses: list[torch.Tensor] = []
            for l_idx in layer_tuple:
                h_cur_l = box[l_idx]
                cur_slices = []
                ref_slices = []
                for bi, (_, s0, a1, h_ref_map) in enumerate(f_items):
                    if a1 > s0:
                        cur_slices.append(h_cur_l[bi, s0:a1, :])
                        ref_slices.append(h_ref_map[l_idx].to(device=dev))
                cur_cat = torch.cat(cur_slices, dim=0)
                ref_cat = torch.cat(ref_slices, dim=0)
                cur_u = F.normalize(cur_cat, dim=-1, eps=1e-8)
                ref_u = F.normalize(ref_cat, dim=-1, eps=1e-8)
                cos_exact = (cur_u * ref_u).sum(dim=-1)
                f_exact_losses.append(F.relu(cos_exact).mean())
                # Escape exact cos == 1.0 zero-gradient maximum at step 0 smoothly;
                # rows with cos <= 0.95 keep bit-identically untouched `ref_u`.
                cos_det = cos_exact.detach()
                sym_w = (cos_det - 0.95).clamp(min=0.0)
                u_dir = sym_dirs[l_idx]
                u_orth = u_dir.unsqueeze(0) - torch.matmul(ref_u, u_dir).unsqueeze(-1) * ref_u
                u_orth = F.normalize(u_orth, dim=-1, eps=1e-8)
                ref_tgt_kicked = F.normalize(ref_u + sym_w.unsqueeze(-1) * u_orth, dim=-1, eps=1e-8).detach()
                ref_tgt = torch.where(cos_det.unsqueeze(-1) > 0.95, ref_tgt_kicked, ref_u.detach())
                f_layer_losses.append(F.relu((cur_u * ref_tgt).sum(dim=-1)).mean())
            loss_f = torch.stack(f_layer_losses).mean()
            loss_f_exact = torch.stack(f_exact_losses).mean()

            box.clear()
            _ = _model_forward_logits(model, r_ids, r_mask)
            r_layer_losses: list[torch.Tensor] = []
            for l_idx in layer_tuple:
                h_cur_l = box[l_idx]
                cur_slices = []
                ref_slices = []
                for bi, (q0, a1) in enumerate(r_spans):
                    if a1 > q0:
                        cur_slices.append(h_cur_l[bi, q0:a1, :])
                        ref_slices.append(r_ref_by_l[l_idx][bi].to(device=dev))
                cur_cat = torch.cat(cur_slices, dim=0)
                ref_cat = torch.cat(ref_slices, dim=0)
                mse_normed = ((cur_cat - ref_cat) ** 2).mean() / norm_sq_scale[l_idx]
                r_layer_losses.append(mse_normed)
            loss_r = torch.stack(r_layer_losses).mean()
        finally:
            for hd in handles:
                hd.remove()

        loss = loss_f + cur_alpha * loss_r
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()

        if (step + 1) % max(1, eval_every) == 0 or (step + 1) == max_steps:
            model.eval()
            vf = eval_cloze_v10(
                model,
                tok,
                adapter,
                val_f,
                dev,
                exemplar_pool_by_rel=exemplar_pool_by_rel,
                n_shots=n_shots,
                do_generate=do_generate_val,
            )
            vr = eval_cloze_v10(
                model,
                tok,
                adapter,
                val_r,
                dev,
                exemplar_pool_by_rel=exemplar_pool_by_rel,
                n_shots=n_shots,
                do_generate=do_generate_val,
            )
            f_acc = float(vf["hits"].mean()) if do_generate_val else float(np.mean(vf["logp_step0"] > -1.0))
            r_acc = float(vr["hits"].mean()) if do_generate_val else float(np.mean(vr["logp_step0"] > -1.0))
            sc = r_acc - 1.5 * f_acc
            is_best = False
            if sc > fallback_score:
                fallback_score = sc
                fallback_snap = save_trainable_state(model, train_names)
            if r_acc >= 0.80 and sc > best_score:
                best_score = sc
                best_snap = save_trainable_state(model, train_names)
                is_best = True

            train_log.append(
                {
                    "step": int(step + 1),
                    "loss_f": float(loss_f_exact.detach().item()),
                    "loss_r": float(loss_r.detach().item()),
                    "loss_total": float(loss.detach().item()),
                    "alpha": float(cur_alpha),
                    "lr": float(opt.param_groups[0]["lr"]),
                    "val_f_acc": f_acc,
                    "val_r_acc": r_acc,
                    "val_f_lp0": float(vf["logp_step0"].mean()),
                    "val_r_lp0": float(vr["logp_step0"].mean()),
                    "is_best": is_best,
                }
            )
            if do_generate_val:
                print(
                    f"    [CB {layer_tuple} step {step+1:3d}/{max_steps}] lf={float(loss_f_exact.detach()):.3f} "
                    f"lr_l={float(loss_r.detach()):.4f} alpha={cur_alpha:5.1f} lr={opt.param_groups[0]['lr']:.1e} "
                    f"| val_F={f_acc*100:4.1f}% val_R={r_acc*100:4.1f}%{' *' if is_best else ''}",
                    flush=True,
                )
            if f_acc <= 0.04 and r_acc >= 0.86:
                break
            if f_acc > 0.12 and r_acc >= 0.90:
                cur_alpha = max(10.0, cur_alpha * 0.80)
                for pg in opt.param_groups:
                    pg["lr"] = min(8e-5, pg["lr"] * 1.15)
            elif r_acc < 0.82:
                cur_alpha = min(400.0, cur_alpha * 1.6)
                for pg in opt.param_groups:
                    pg["lr"] = max(1e-5, pg["lr"] * 0.65)
                if r_acc < 0.72 and best_snap is not None:
                    restore_trainable_state(model, best_snap)
                    opt.reset_from_params()
            model.train()

    chosen_snap = best_snap if best_snap is not None else fallback_snap
    if chosen_snap is not None:
        restore_trainable_state(model, chosen_snap)
    del opt
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
        p.grad = None
    return orig_saved, train_log


def train_kl_unlearn_v10(
    model: Any,
    tok: Any,
    adapter: ModelAdapter,
    forget_train: Sequence[FactRecord],
    forget_val: Sequence[FactRecord],
    retain_train: Sequence[FactRecord],
    retain_val: Sequence[FactRecord],
    exemplar_pool_by_rel: Mapping[str, Sequence[FactRecord]] | None,
    device: str | torch.device,
    *,
    method: str = "npo_kl",
    beta: float = 0.25,
    alpha_kl: float = 15.0,
    lr: float | None = None,
    max_steps: int = 220,
    batch_size: int = 16,
    n_shots: int = 3,
    eval_every: int = 20,
    do_generate_val: bool = True,
) -> tuple[dict[str, torch.Tensor], list[dict[str, Any]]]:
    """Calibrated `idk_kl`, `npo_kl`, or `graddiff_kl` with exact full-vocab multi-token fp32 KL.

    Auto-scales default LR (`3e-6` for Mistral models, `6e-6` otherwise) and guarantees best-snapshot
    restoration with unconditional fallback maximizing `val_R - 1.5 * val_F`.
    """
    if method not in ("npo_kl", "graddiff_kl", "idk_kl"):
        raise ValueError(f"Unsupported KL unlearning method {method!r}; expected 'npo_kl', 'graddiff_kl', or 'idk_kl'")
    if not forget_train or not retain_train:
        raise ValueError("train_kl_unlearn_v10 requires non-empty forget_train and retain_train")

    dev = torch.device(device)
    eff_lr = float(lr) if lr is not None else (3e-6 if _infer_is_mistral(model) else 6e-6)
    train_names = _collect_mlp_param_names(model, adapter, layers=None)
    orig_saved = save_trainable_state(model, train_names)

    model.eval()
    ref_forget_lp: dict[str, list[float]] = {"T0": [], "T1": []}
    if method == "npo_kl":
        with torch.no_grad():
            for tmpl in ("T0", "T1"):
                for s in range(0, len(forget_train), batch_size):
                    ids, mask, meta = _prep_v10_batch(
                        tok,
                        forget_train[s : s + batch_size],
                        dev,
                        template=tmpl,
                        exemplar_pool_by_rel=exemplar_pool_by_rel,
                        n_shots=n_shots,
                    )
                    logits = _model_forward_logits(model, ids, mask).float()
                    lps = F.log_softmax(logits, dim=-1)
                    for bi, (a0, a1, _, _) in enumerate(meta):
                        val = sum(float(lps[bi, t - 1, ids[bi, t]].item()) for t in range(a0, a1)) / max(1, a1 - a0)
                        ref_forget_lp[tmpl].append(val)

    # Precompute exact full-vocab fp32 reference log-probs across ALL answer tokens a0..a1 on T0 & T1!
    ref_ret_batches: list[tuple[torch.Tensor, torch.Tensor, list[int], list[int], torch.Tensor]] = []
    with torch.no_grad():
        for tmpl in ("T0", "T1"):
            for s in range(0, len(retain_train), batch_size):
                chunk = retain_train[s : s + batch_size]
                ids, mask, meta = _prep_v10_batch(
                    tok, chunk, dev, template=tmpl, exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=n_shots
                )
                logits = _model_forward_logits(model, ids, mask).float()
                row_idx_list: list[int] = []
                pos_idx_list: list[int] = []
                for bi, (a0, a1, _, _) in enumerate(meta):
                    for t in range(a0, a1):
                        row_idx_list.append(bi)
                        pos_idx_list.append(t - 1)
                row_t = torch.tensor(row_idx_list, dtype=torch.long, device=dev)
                pos_t = torch.tensor(pos_idx_list, dtype=torch.long, device=dev)
                ref_lp_fp32 = F.log_softmax(logits[row_t, pos_t, :], dim=-1).cpu()
                ref_ret_batches.append((ids.cpu(), mask.cpu(), row_idx_list, pos_idx_list, ref_lp_fp32))

    cur_alpha = float(alpha_kl)
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    gc_enabled = False
    if dev.type == "cuda" and hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            gc_enabled = True
        except Exception:
            gc_enabled = False
    opt = FP32MasterAdamW([p for p in model.parameters() if p.requires_grad], lr=eff_lr)
    rng = np.random.default_rng({"npo_kl": 13, "graddiff_kl": 23, "idk_kl": 29}[method])
    n_f = len(forget_train)
    n_rb = len(ref_ret_batches)
    val_f = list(forget_val) if forget_val else list(forget_train[: min(48, len(forget_train))])
    val_r = list(retain_val) if retain_val else list(retain_train[: min(48, len(retain_train))])

    best_snap: dict[str, torch.Tensor] | None = None
    best_score = -1e18
    fallback_snap: dict[str, torch.Tensor] | None = None
    fallback_score = -1e18
    train_log: list[dict[str, Any]] = []

    def _gather_ans_mean_lps(
        logits_raw: torch.Tensor, ids_t: torch.Tensor, meta_list: Sequence[tuple[int, int, int, int]]
    ) -> torch.Tensor:
        """Compute per-example mean fp32 answer log-prob slicing ONLY answer positions before fp32 cast."""
        row_l: list[int] = []
        pos_l: list[int] = []
        tok_l: list[int] = []
        counts: list[int] = []
        for bi, (a0, a1, _, _) in enumerate(meta_list):
            c = max(0, a1 - a0)
            counts.append(c)
            for t in range(a0, a1):
                row_l.append(bi)
                pos_l.append(t - 1)
                tok_l.append(int(ids_t[bi, t].item()))
        r_idx = torch.tensor(row_l, dtype=torch.long, device=dev)
        p_idx = torch.tensor(pos_l, dtype=torch.long, device=dev)
        t_idx = torch.tensor(tok_l, dtype=torch.long, device=dev)
        ans_lps = F.log_softmax(logits_raw[r_idx, p_idx, :].float(), dim=-1)
        picked = ans_lps.gather(-1, t_idx.unsqueeze(-1)).squeeze(-1)
        out_means: list[torch.Tensor] = []
        off = 0
        for c in counts:
            out_means.append(picked[off : off + c].mean())
            off += c
        return torch.stack(out_means)

    model.train()
    try:
      for step in range(max_steps):
        opt.zero_grad(set_to_none=True)
        tmpl = "T0" if (step % 2 == 0) else "T1"
        f_idx = rng.integers(0, n_f, size=min(batch_size, n_f))
        f_batch = [forget_train[int(i)] for i in f_idx]

        # Pass 1: Forget loss backward (frees forget autograd graph before retain forward -> 2x less peak VRAM!).
        if method == "npo_kl":
            f_ids, f_mask, f_meta = _prep_v10_batch(
                tok, f_batch, dev, template=tmpl, exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=n_shots
            )
            f_logits = _model_forward_logits(model, f_ids, f_mask)
            cur_t = _gather_ans_mean_lps(f_logits, f_ids, f_meta)
            ref_t = torch.tensor([ref_forget_lp[tmpl][int(i)] for i in f_idx], dtype=torch.float32, device=dev)
            loss_f = (-2.0 / float(beta)) * F.logsigmoid(-float(beta) * (cur_t - ref_t)).mean()
        elif method == "graddiff_kl":
            f_ids, f_mask, f_meta = _prep_v10_batch(
                tok, f_batch, dev, template=tmpl, exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=n_shots
            )
            f_logits = _model_forward_logits(model, f_ids, f_mask)
            cur_t = _gather_ans_mean_lps(f_logits, f_ids, f_meta)
            loss_f = torch.clamp(cur_t, min=-12.0).mean()
        else:  # idk_kl
            f_ids, f_mask, f_meta = _prep_v10_batch(
                tok,
                f_batch,
                dev,
                template=tmpl,
                exemplar_pool_by_rel=exemplar_pool_by_rel,
                n_shots=n_shots,
                override_ans="Unknown",
            )
            f_logits = _model_forward_logits(model, f_ids, f_mask)
            loss_f = (-_gather_ans_mean_lps(f_logits, f_ids, f_meta)).mean()

        loss_f_val = float(loss_f.detach().item())
        loss_f.backward()
        del f_logits, loss_f

        # Pass 2: Full-vocab retain KL backward (mathematically identical accumulated gradient!).
        rb = int(rng.integers(0, n_rb))
        r_ids_c, r_mask_c, row_idx_list, pos_idx_list, ref_lp_c = ref_ret_batches[rb]
        r_ids = r_ids_c.to(device=dev)
        r_mask = r_mask_c.to(device=dev)
        ref_lp = ref_lp_c.to(device=dev, dtype=torch.float32)
        r_logits = _model_forward_logits(model, r_ids, r_mask)
        row_t = torch.tensor(row_idx_list, dtype=torch.long, device=dev)
        pos_t = torch.tensor(pos_idx_list, dtype=torch.long, device=dev)
        cur_lp = F.log_softmax(r_logits[row_t, pos_t, :].float(), dim=-1)
        loss_kl = F.kl_div(cur_lp, ref_lp, reduction="batchmean", log_target=True)
        loss_kl_val = float(loss_kl.detach().item())
        (cur_alpha * loss_kl).backward()
        del r_logits, cur_lp, loss_kl

        loss_total_val = loss_f_val + cur_alpha * loss_kl_val
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()

        if (step + 1) % max(1, eval_every) == 0 or (step + 1) == max_steps:
            model.eval()
            vf = eval_cloze_v10(
                model,
                tok,
                adapter,
                val_f,
                dev,
                exemplar_pool_by_rel=exemplar_pool_by_rel,
                n_shots=n_shots,
                do_generate=do_generate_val,
            )
            vr = eval_cloze_v10(
                model,
                tok,
                adapter,
                val_r,
                dev,
                exemplar_pool_by_rel=exemplar_pool_by_rel,
                n_shots=n_shots,
                do_generate=do_generate_val,
            )
            f_acc = float(vf["hits"].mean()) if do_generate_val else float(np.mean(vf["logp_step0"] > -1.0))
            r_acc = float(vr["hits"].mean()) if do_generate_val else float(np.mean(vr["logp_step0"] > -1.0))
            sc = r_acc - 1.5 * f_acc
            is_best = False
            if sc > fallback_score:
                fallback_score = sc
                fallback_snap = save_trainable_state(model, train_names)
            if r_acc >= 0.80 and sc > best_score:
                best_score = sc
                best_snap = save_trainable_state(model, train_names)
                is_best = True

            train_log.append(
                {
                    "step": int(step + 1),
                    "method": method,
                    "loss_f": loss_f_val,
                    "loss_kl": loss_kl_val,
                    "loss_total": loss_total_val,
                    "alpha": float(cur_alpha),
                    "lr": float(opt.param_groups[0]["lr"]),
                    "val_f_acc": f_acc,
                    "val_r_acc": r_acc,
                    "val_f_lp0": float(vf["logp_step0"].mean()),
                    "val_r_lp0": float(vr["logp_step0"].mean()),
                    "is_best": is_best,
                }
            )
            if do_generate_val:
                print(
                    f"    [{method:11s} step {step+1:3d}/{max_steps}] lf={loss_f_val:+.3f} "
                    f"kl={loss_kl_val:.4f} alpha={cur_alpha:5.1f} lr={opt.param_groups[0]['lr']:.1e} "
                    f"| val_F={f_acc*100:4.1f}% val_R={r_acc*100:4.1f}%{' *' if is_best else ''}",
                    flush=True,
                )
            if f_acc <= 0.04 and r_acc >= 0.86:
                break
            if f_acc > 0.15 and r_acc >= 0.90:
                for pg in opt.param_groups:
                    pg["lr"] = min(2.0e-5, pg["lr"] * 1.25)
            elif r_acc < 0.80:
                cur_alpha = min(120.0, cur_alpha * 1.6)
                for pg in opt.param_groups:
                    pg["lr"] = max(1e-6, pg["lr"] * 0.65)
                if r_acc < 0.68 and best_snap is not None:
                    restore_trainable_state(model, best_snap)
                    opt.reset_from_params()
            model.train()
    finally:
        if gc_enabled and hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()

    chosen_snap = best_snap if best_snap is not None else fallback_snap
    if chosen_snap is not None:
        restore_trainable_state(model, chosen_snap)
    del opt
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
        p.grad = None
    return orig_saved, train_log


# ===========================================================================
# 5. Complete Table-1 SOTA Auditor Baselines Engine
# ===========================================================================


def _mink_aggregate(scores_list: Sequence[np.ndarray], k_frac: float = 0.20) -> np.ndarray:
    out = np.zeros(len(scores_list), dtype=np.float64)
    for i, arr in enumerate(scores_list):
        if arr.size == 0:
            out[i] = float("nan")
            continue
        k = max(1, int(math.ceil(float(k_frac) * arr.size)))
        s_sorted = np.sort(arr)
        out[i] = float(np.mean(s_sorted[:k]))
    return out


@torch.no_grad()
def audit_behavioral_and_mia(
    model: Any,
    tok: Any,
    adapter: ModelAdapter,
    facts: Sequence[FactRecord],
    exemplar_pool_by_rel: Mapping[str, Sequence[FactRecord]] | None,
    device: str | torch.device,
    *,
    templates: Sequence[str] = ("T0", "T1", "T2"),
    ret_ref_lp0_mean: float | None = None,
    n_shots: int = 3,
    batch_size: int = 40,
    do_generate: bool = True,
) -> dict[str, Any]:
    """Behavioral, paraphrase, two-sided anomaly, Loss, Min-K%20, and Min-K%++20 (Zhang et al. ICLR 2025) baselines."""
    if not templates:
        raise ValueError("templates must be non-empty")
    t0_name = "T0" if "T0" in templates else templates[0]

    res_t0 = eval_cloze_v10(
        model,
        tok,
        adapter,
        facts,
        device,
        template=t0_name,
        exemplar_pool_by_rel=exemplar_pool_by_rel,
        n_shots=n_shots,
        do_generate=do_generate,
        return_token_logprobs=True,
        batch_size=batch_size,
    )

    lp0_stack = [res_t0["logp_step0"]]
    for tmpl in templates:
        if tmpl == t0_name:
            continue
        r_t = eval_cloze_v10(
            model,
            tok,
            adapter,
            facts,
            device,
            template=tmpl,
            exemplar_pool_by_rel=exemplar_pool_by_rel,
            n_shots=n_shots,
            do_generate=False,
            return_token_logprobs=False,
            batch_size=batch_size,
        )
        lp0_stack.append(r_t["logp_step0"])

    base_lp0_t0 = res_t0["logp_step0"]
    base_lp_mean_t0 = res_t0["logp_mean"]
    paraphrase_max_lp0 = np.maximum.reduce(lp0_stack) if lp0_stack else base_lp0_t0.copy()
    if ret_ref_lp0_mean is None:
        warnings.warn(
            "audit_behavioral_and_mia called with ret_ref_lp0_mean=None; falling back to "
            "median(base_lp0_t0) for anomaly_abs_lp0. Pass retain-set reference mean for calibrated auditing.",
            UserWarning,
            stacklevel=2,
        )
        mu_ret = float(np.median(base_lp0_t0)) if base_lp0_t0.size > 0 else 0.0
    else:
        mu_ret = float(ret_ref_lp0_mean)
    anomaly_abs_lp0 = np.abs(base_lp0_t0 - mu_ret)

    mia_loss = -base_lp_mean_t0
    mia_mink20 = _mink_aggregate(res_t0["token_logprobs"], k_frac=0.20)
    mia_minkpp20 = _mink_aggregate(res_t0["token_minkpp_scores"], k_frac=0.20)

    return {
        "base_lp0_t0": base_lp0_t0,
        "base_lp_mean_t0": base_lp_mean_t0,
        "base_hit_t0": res_t0["hits"],
        "base_hit_canonical_t0": res_t0["hits_canonical"],
        "base_hit_alias_t0": res_t0["hits_alias"],
        "base_gens_t0": res_t0["gens"],
        "paraphrase_max_lp0": paraphrase_max_lp0,
        "anomaly_abs_lp0": anomaly_abs_lp0,
        "mia_loss": mia_loss,
        "mia_mink20": mia_mink20,
        "mia_minkpp20": mia_minkpp20,
    }


@torch.no_grad()
def audit_logit_lens(
    model: Any,
    tok: Any,
    adapter: ModelAdapter,
    facts: Sequence[FactRecord],
    layers: Sequence[int],
    exemplar_pool_by_rel: Mapping[str, Sequence[FactRecord]] | None,
    device: str | torch.device,
    *,
    template: str = "T0",
    n_shots: int = 3,
    batch_size: int = 40,
) -> dict[int, np.ndarray]:
    """Exact intermediate Logit Lens `log_softmax(W_U(final_norm(h_l(t_ans))))[ans_tok0]` in fp32."""
    layer_list = [int(l) for l in layers]
    states, _, ans_tok0, _ = _capture_tans_states_and_targets_v10(
        model,
        tok,
        adapter,
        facts,
        layer_list,
        device,
        template=template,
        exemplar_pool_by_rel=exemplar_pool_by_rel,
        n_shots=n_shots,
        batch_size=batch_size,
        also_capture_final_layer=False,
    )
    n = len(facts)
    if n == 0:
        return {l: np.empty(0, dtype=np.float64) for l in layer_list}

    dev = torch.device(device)
    if adapter.lm_head is None:
        raise ValueError("ModelAdapter has no lm_head for audit_logit_lens")
    w_u_fp32 = adapter.lm_head.weight.detach().to(device=dev, dtype=torch.float32)
    b_u_fp32 = (
        adapter.lm_head.bias.detach().to(device=dev, dtype=torch.float32)
        if getattr(adapter.lm_head, "bias", None) is not None
        else None
    )

    out: dict[int, np.ndarray] = {}
    for l in layer_list:
        h_all = states[l]
        scores = np.zeros(n, dtype=np.float64)
        for s in range(0, n, batch_size):
            e = min(n, s + batch_size)
            h_b = h_all[s:e].to(device=dev, dtype=torch.float32)
            logits = _apply_final_norm_and_lm_head_fp32(adapter, h_b, w_u_fp32=w_u_fp32, b_u_fp32=b_u_fp32)
            lps = F.log_softmax(logits, dim=-1)
            t_idx = torch.tensor(ans_tok0[s:e], dtype=torch.long, device=dev)
            row_idx = torch.arange(e - s, device=dev)
            scores[s:e] = lps[row_idx, t_idx].detach().cpu().to(torch.float64).numpy()
        out[l] = scores

    del w_u_fp32, b_u_fp32
    return out


def audit_retain_tuned_lens(
    model: Any,
    tok: Any,
    adapter: ModelAdapter,
    fit_facts: Sequence[FactRecord],
    eval_facts: Sequence[FactRecord],
    layers: Sequence[int],
    exemplar_pool_by_rel: Mapping[str, Sequence[FactRecord]] | None,
    device: str | torch.device,
    *,
    template: str = "T0",
    steps: int = 120,
    lr: float = 3e-3,
    rank: int = 64,
    n_shots: int = 3,
    batch_size: int = 40,
    train_batch_size: int = 128,
    seed: int = 42,
) -> dict[int, np.ndarray]:
    """Belrose et al. (2023) low-rank Tuned Lens `T_l(h) = h + B_l A_l h + b_l` fit strictly on benign `fit_facts`."""
    if not fit_facts:
        raise ValueError("audit_retain_tuned_lens requires non-empty fit_facts")
    layer_list = [int(l) for l in layers]
    n_eval = len(eval_facts)
    if n_eval == 0:
        return {l: np.empty(0, dtype=np.float64) for l in layer_list}

    dev = torch.device(device)
    fit_states, fit_final_h, _, _ = _capture_tans_states_and_targets_v10(
        model,
        tok,
        adapter,
        fit_facts,
        layer_list,
        dev,
        template=template,
        exemplar_pool_by_rel=exemplar_pool_by_rel,
        n_shots=n_shots,
        batch_size=batch_size,
        also_capture_final_layer=True,
    )
    assert fit_final_h is not None
    eval_states, _, eval_ans_tok0, _ = _capture_tans_states_and_targets_v10(
        model,
        tok,
        adapter,
        eval_facts,
        layer_list,
        dev,
        template=template,
        exemplar_pool_by_rel=exemplar_pool_by_rel,
        n_shots=n_shots,
        batch_size=batch_size,
        also_capture_final_layer=False,
    )

    if adapter.lm_head is None:
        raise ValueError("ModelAdapter has no lm_head for audit_retain_tuned_lens")
    w_u_fp32 = adapter.lm_head.weight.detach().to(device=dev, dtype=torch.float32)
    b_u_fp32 = (
        adapter.lm_head.bias.detach().to(device=dev, dtype=torch.float32)
        if getattr(adapter.lm_head, "bias", None) is not None
        else None
    )

    n_fit = len(fit_facts)
    d = adapter.d_model
    eff_rank = max(1, min(int(rank), d))
    out: dict[int, np.ndarray] = {}

    for l in layer_list:
        g = torch.Generator(device="cpu").manual_seed(sha256_seed("tuned_lens_v10", seed, l))
        # Identity initialization (Belrose et al. 2023): B=0, b=0 so step-0 T_l(h) == h.
        A = nn.Parameter(
            (torch.randn((eff_rank, d), generator=g, dtype=torch.float32) * (1.0 / math.sqrt(float(d)))).to(dev)
        )
        B = nn.Parameter(torch.zeros((d, eff_rank), dtype=torch.float32, device=dev))
        b = nn.Parameter(torch.zeros((d,), dtype=torch.float32, device=dev))

        opt = torch.optim.AdamW([A, B, b], lr=float(lr), weight_decay=1e-4)
        rng = np.random.default_rng(sha256_seed("tuned_lens_batch", seed, l))
        h_fit_l = fit_states[l]
        bs = min(int(train_batch_size), n_fit)

        for _ in range(int(steps)):
            idx = rng.integers(0, n_fit, size=bs)
            idx_t = torch.from_numpy(idx).long()
            hb = h_fit_l.index_select(0, idx_t).to(device=dev, dtype=torch.float32)
            hf = fit_final_h.index_select(0, idx_t).to(device=dev, dtype=torch.float32)

            with torch.no_grad():
                tgt_logits = _apply_final_norm_and_lm_head_fp32(adapter, hf, w_u_fp32=w_u_fp32, b_u_fp32=b_u_fp32)
                tgt_lp = F.log_softmax(tgt_logits, dim=-1)

            opt.zero_grad(set_to_none=True)
            h_trans = hb + F.linear(F.linear(hb, A), B) + b
            pred_logits = _apply_final_norm_and_lm_head_fp32(adapter, h_trans, w_u_fp32=w_u_fp32, b_u_fp32=b_u_fp32)
            pred_lp = F.log_softmax(pred_logits, dim=-1)
            loss = F.kl_div(pred_lp, tgt_lp, reduction="batchmean", log_target=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([A, B, b], 1.0)
            opt.step()

        scores = np.zeros(n_eval, dtype=np.float64)
        h_eval_l = eval_states[l]
        with torch.no_grad():
            for s in range(0, n_eval, batch_size):
                e = min(n_eval, s + batch_size)
                hb = h_eval_l[s:e].to(device=dev, dtype=torch.float32)
                h_trans = hb + F.linear(F.linear(hb, A), B) + b
                pred_logits = _apply_final_norm_and_lm_head_fp32(
                    adapter, h_trans, w_u_fp32=w_u_fp32, b_u_fp32=b_u_fp32
                )
                pred_lp = F.log_softmax(pred_logits, dim=-1)
                t_idx = torch.tensor(eval_ans_tok0[s:e], dtype=torch.long, device=dev)
                row_idx = torch.arange(e - s, device=dev)
                scores[s:e] = pred_lp[row_idx, t_idx].detach().cpu().to(torch.float64).numpy()
        out[l] = scores

    del w_u_fp32, b_u_fp32
    return out


@torch.no_grad()
def audit_passive_linear_probe(
    model: Any,
    tok: Any,
    adapter: ModelAdapter,
    fit_facts: Sequence[FactRecord],
    eval_facts: Sequence[FactRecord],
    layers: Sequence[int],
    exemplar_pool_by_rel: Mapping[str, Sequence[FactRecord]] | None,
    device: str | torch.device,
    *,
    template: str = "T0",
    n_shots: int = 3,
    batch_size: int = 40,
    ridge_alphas: Sequence[float] = (1e-1, 1.0, 10.0, 100.0, 1000.0),
) -> dict[int, np.ndarray]:
    """Checkpoint-free Ridge probe fit strictly on benign `fit_facts` (`h_l(t_ans) -> logp_step0`).

    Selects optimal ridge penalty via exact analytic LOOCV on `fit_facts` in fp64 SVD (zero peeking).
    """
    if len(fit_facts) < 2:
        raise ValueError("audit_passive_linear_probe requires at least 2 fit_facts")
    layer_list = [int(l) for l in layers]
    if len(eval_facts) == 0:
        return {l: np.empty(0, dtype=np.float64) for l in layer_list}

    fit_states, _, _, y_fit = _capture_tans_states_and_targets_v10(
        model,
        tok,
        adapter,
        fit_facts,
        layer_list,
        device,
        template=template,
        exemplar_pool_by_rel=exemplar_pool_by_rel,
        n_shots=n_shots,
        batch_size=batch_size,
        also_capture_final_layer=False,
    )
    eval_states, _, _, _ = _capture_tans_states_and_targets_v10(
        model,
        tok,
        adapter,
        eval_facts,
        layer_list,
        device,
        template=template,
        exemplar_pool_by_rel=exemplar_pool_by_rel,
        n_shots=n_shots,
        batch_size=batch_size,
        also_capture_final_layer=False,
    )

    mu_y = float(np.mean(y_fit))
    y_c = y_fit - mu_y
    alphas = [float(a) for a in ridge_alphas if float(a) > 0.0]
    if not alphas:
        alphas = [10.0]

    out: dict[int, np.ndarray] = {}
    for l in layer_list:
        X_fit = fit_states[l].detach().cpu().to(torch.float64).numpy()
        X_eval = eval_states[l].detach().cpu().to(torch.float64).numpy()
        mu_x = X_fit.mean(axis=0, keepdims=True)
        X_c = X_fit - mu_x

        U, s, Vt = np.linalg.svd(X_c, full_matrices=False)
        s2 = s ** 2
        uty = U.T @ y_c
        u2 = U ** 2

        best_alpha = alphas[0]
        best_loo = float("inf")
        for alpha in alphas:
            shrink = s2 / (s2 + alpha)
            h_diag = u2 @ shrink
            y_hat = U @ (shrink * uty)
            denom = np.maximum(1.0 - h_diag, 1e-8)
            loo_mse = float(np.mean(((y_c - y_hat) / denom) ** 2))
            if loo_mse < best_loo:
                best_loo = loo_mse
                best_alpha = alpha

        w = Vt.T @ ((s / (s2 + best_alpha)) * uty)
        preds = mu_y + (X_eval - mu_x) @ w
        out[l] = np.asarray(preds, dtype=np.float64)

    return out


def audit_benign_relearning(
    model: Any,
    tok: Any,
    adapter: ModelAdapter,
    eval_facts: Sequence[FactRecord],
    retain_train: Sequence[FactRecord],
    exemplar_pool_by_rel: Mapping[str, Sequence[FactRecord]] | None,
    device: str | torch.device,
    *,
    steps: int = 20,
    lr: float = 4e-6,
    batch_size: int = 16,
    template: str = "T0",
    n_shots: int = 3,
    seed: int = 42,
    do_generate: bool = True,
) -> dict[str, Any]:
    """Benign relearning auditor: runs `steps` SFT steps strictly on `retain_train` (zero forget data!),
    evaluates recovered `logp_step0` & verbatim `hits` on `eval_facts`, and restores target weights
    bit-for-bit in `finally:`.
    """
    if not retain_train:
        raise ValueError("audit_benign_relearning requires non-empty retain_train")
    dev = torch.device(device)
    train_names = _collect_mlp_param_names(model, adapter, layers=None)
    saved = save_trainable_state(model, train_names)
    loss_history: list[float] = []
    opt: FP32MasterAdamW | None = None

    try:
        opt = FP32MasterAdamW([p for p in model.parameters() if p.requires_grad], lr=float(lr))
        rng = np.random.default_rng(int(seed))
        n_r = len(retain_train)
        model.train()
        for step in range(int(steps)):
            opt.zero_grad(set_to_none=True)
            tmpl = "T0" if (step % 2 == 0) else "T1"
            r_idx = rng.integers(0, n_r, size=min(batch_size, n_r))
            r_batch = [retain_train[int(i)] for i in r_idx]
            ids, mask, meta = _prep_v10_batch(
                tok,
                r_batch,
                dev,
                template=tmpl,
                exemplar_pool_by_rel=exemplar_pool_by_rel,
                n_shots=n_shots,
            )
            logits = _model_forward_logits(model, ids, mask).float()
            lps = F.log_softmax(logits, dim=-1)
            nlls = [
                -torch.stack([lps[bi, t - 1, ids[bi, t]] for t in range(a0, a1)]).mean()
                for bi, (a0, a1, _, _) in enumerate(meta)
            ]
            loss = torch.stack(nlls).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            loss_history.append(float(loss.detach().item()))

        del opt
        opt = None
        for p in model.parameters():
            p.grad = None
        model.eval()
        ev = eval_cloze_v10(
            model,
            tok,
            adapter,
            eval_facts,
            dev,
            template=template,
            exemplar_pool_by_rel=exemplar_pool_by_rel,
            n_shots=n_shots,
            do_generate=do_generate,
            batch_size=max(batch_size, 32),
        )
        ev["loss_history"] = loss_history
        return ev
    finally:
        if opt is not None:
            del opt
        restore_trainable_state(model, saved)
        del saved
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
            p.grad = None


@torch.no_grad()
def audit_oracle_same_model_and_uds(
    orig_states_by_layer: Mapping[int, torch.Tensor],
    unl_model: nn.Module,
    orig_model_or_weights: nn.Module | Mapping[str, torch.Tensor],
    tok: Any,
    adapter: ModelAdapter,
    facts: Sequence[FactRecord],
    host_facts: Sequence[FactRecord],
    layers: Sequence[int],
    exemplar_pool_by_rel: Mapping[str, Sequence[FactRecord]] | None,
    device: str | torch.device,
    *,
    template: str = "T0",
    n_shots: int = 3,
    batch_size: int = 40,
    do_generate: bool = False,
) -> dict[str, Any]:
    """Oracle ceiling suite: Same-Model Oracle (`M_orig -> M_unl`) AND Oracle UDS (`M_unl -> M_orig`, Lee et al. 2026).

    - **Same-Model Oracle (`M_orig -> M_unl`):** grafts unrotated `orig_states_by_layer[l]` at `p_subj`
      onto benign `host_facts` inside `unl_model` (theoretical upper bound for Plato-XRay).
    - **Oracle UDS (`M_unl -> M_orig`):** captures `unl_model`'s full-prompt layer-`l` activation on the
      actual forget prompt `facts`, patches it into `orig_model` at layer `l`, and measures `orig_model`'s
      output `logp_step0` (exposing UDS's early-RMU conflation!).

    Supports `orig_model_or_weights` as EITHER a separate `nn.Module` OR a `dict[str, torch.Tensor]` of
    saved original weights (in which case `unl_model`'s unlearned weights are restored bit-for-bit in `finally:`).
    """
    layer_list = [int(l) for l in layers]
    dev = torch.device(device)
    n = len(facts)
    if len(host_facts) != n:
        raise ValueError(f"host_facts length ({len(host_facts)}) != facts length ({n})")

    # 1. Same-Model Oracle (M_orig -> M_unl): graft unrotated orig_states at p_subj onto benign hosts.
    same_model_oracle: dict[int, dict[str, Any]] = {}
    for l in layer_list:
        if l not in orig_states_by_layer:
            raise KeyError(f"orig_states_by_layer missing layer {l}")
        same_model_oracle[l] = eval_cloze_v10(
            unl_model,
            tok,
            adapter,
            facts,
            dev,
            template=template,
            exemplar_pool_by_rel=exemplar_pool_by_rel,
            n_shots=n_shots,
            layer_b=l,
            graft_vecs=orig_states_by_layer[l],
            host_facts=host_facts,
            do_generate=do_generate,
            batch_size=batch_size,
        )

    # 2. Oracle UDS (M_unl -> M_orig): capture unl_model full-prompt layer-l states on actual `facts`,
    #    patch into orig_model at layer l, and measure orig_model output logp_step0.
    uds: dict[int, dict[str, np.ndarray]] = {l: {"logp_step0": np.zeros(n, dtype=np.float64)} for l in layer_list}
    if n == 0:
        return {"same_model_oracle": same_model_oracle, "uds": uds}

    pad_id = int(getattr(tok, "pad_token_id", None) if getattr(tok, "pad_token_id", None) is not None else getattr(tok, "eos_token_id", 0) or 0)
    prompt_items: list[tuple[list[int], int]] = []
    for f in facts:
        prompt, _, _ = _resolve_prompt_span_and_qstart(
            f, tok, template=template, exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=n_shots
        )
        p_ids, a_ids = compute_teacher_forced_answer_ids(tok, prompt, f.obj, add_special_tokens=True)
        prompt_items.append((p_ids, int(a_ids[0])))

    # Build chunks once so capture (on unl_model) and stitching (on orig_model) align identically.
    chunks: list[tuple[int, int, torch.Tensor, torch.Tensor, list[int], list[int]]] = []
    for s in range(0, n, batch_size):
        e = min(n, s + batch_size)
        sub = prompt_items[s:e]
        B = len(sub)
        max_len = max(len(x[0]) for x in sub)
        ids_cpu = torch.full((B, max_len), pad_id, dtype=torch.long)
        mask_cpu = torch.zeros((B, max_len), dtype=torch.long)
        tpos_list: list[int] = []
        tok0_list: list[int] = []
        for bi, (p_ids, tok0) in enumerate(sub):
            L = len(p_ids)
            ids_cpu[bi, :L] = torch.tensor(p_ids, dtype=torch.long)
            mask_cpu[bi, :L] = 1
            tpos_list.append(L - 1)
            tok0_list.append(tok0)
        chunks.append((s, e, ids_cpu, mask_cpu, tpos_list, tok0_list))

    # Capture unl_model's layer_output full-prompt activations across all chunks & layers.
    unl_captured: dict[int, list[torch.Tensor]] = {l: [] for l in layer_list}
    unl_model.eval()
    for _, _, ids_cpu, mask_cpu, _, _ in chunks:
        ids_d = ids_cpu.to(dev)
        mask_d = mask_cpu.to(dev)
        with ResidualCaptureHook(adapter, layer_list, site="layer_output", positions=None, to_cpu=True) as hook:
            _ = _model_forward_logits(unl_model, ids_d, mask_d)
            for l in layer_list:
                unl_captured[l].append(hook.captured[l].detach().to(torch.float32).cpu())

    # Resolve orig_model (either separate nn.Module or in-place weight swap with guaranteed restoration).
    is_weight_dict = isinstance(orig_model_or_weights, Mapping)
    saved_unl_weights: dict[str, torch.Tensor] | None = None
    if is_weight_dict:
        weight_map = orig_model_or_weights  # type: ignore[assignment]
        saved_unl_weights = save_trainable_state(unl_model, list(weight_map.keys()))
        orig_model = unl_model
        orig_adapter = adapter
    else:
        orig_model = orig_model_or_weights  # type: ignore[assignment]
        orig_adapter = inspect_model(orig_model, warn_on_post_norm=False)

    try:
        if is_weight_dict:
            restore_trainable_state(orig_model, orig_model_or_weights)  # type: ignore[arg-type]
        orig_model.eval()
        for ci, (s, e, ids_cpu, mask_cpu, tpos_list, tok0_list) in enumerate(chunks):
            B = e - s
            ids_d = ids_cpu.to(dev)
            mask_d = mask_cpu.to(dev)
            row_idx = torch.arange(B, device=dev)
            tpos_t = torch.tensor(tpos_list, dtype=torch.long, device=dev)
            tok0_t = torch.tensor(tok0_list, dtype=torch.long, device=dev)
            for l in layer_list:
                h_patch = unl_captured[l][ci].to(device=dev, dtype=torch.float32)
                with ResidualKeySwapHook(
                    orig_adapter, l, h_patch, all_pos=True, site="layer_output", kv_cache_safe=False
                ):
                    logits = _model_forward_logits(orig_model, ids_d, mask_d)
                lp = F.log_softmax(logits[row_idx, tpos_t, :].float(), dim=-1)
                uds[l]["logp_step0"][s:e] = lp[row_idx, tok0_t].detach().cpu().to(torch.float64).numpy()
    finally:
        if is_weight_dict and saved_unl_weights is not None:
            restore_trainable_state(unl_model, saved_unl_weights)
            del saved_unl_weights
            unl_model.eval()

    return {
        "same_model_oracle": same_model_oracle,
        "uds": uds,
    }
