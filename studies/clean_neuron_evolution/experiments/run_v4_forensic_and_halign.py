"""Lean, Zero-Procrustes V4 P1 (Forensic Gallery + Two-Sided Harvest) & P2 (Alignment-Free H_ALIGN).

Supported families & checkpoints:
  - pythia160m : EleutherAI/pythia-160m
      ["step0", "step1000", "step7000", "step143000"] (0%, 0.7%, 5%, 100%)
  - pythia6.9b : EleutherAI/pythia-6.9b
      ["step0", "step1000", "step7000", "step143000"] (0%, 0.7%, 5%, 100%)
  - olmo3-7b   : allenai/Olmo-3-1025-7B
      ["stage1-step7000", "stage1-step28000", "stage1-step71000", "stage1-step1413814"]
      (0.5%, 2%, 5%, 100%) + uncontextualized embed_tokens lexical baseline at 0%.

Outputs:
  - <out_dir>/v4_<family>_summary.json
  - <out_dir>/v4_<family>_gallery.json
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import math
import os
import re
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Set, Tuple

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch
from scipy.stats import rankdata, spearmanr

from studies.clean_neuron_evolution.lib.mlp_adapter import (
    MLPAdapter,
    make_random_rotation_basis,
)
from studies.clean_neuron_evolution.lib.stats import atomic_write_json, atomic_write_npz
from studies.clean_neuron_evolution.lib.ward_geometry import (
    adaptive_ward_select_k,
    bounded_i_marked,
    cosine_normalize,
    orthogonalize_residuals,
    sample_distinct_token_twins,
    sup_f_hinge_break,
    ward_cluster_fit,
)

LANGGAO_HF_DATASET = "LangGao/pythia-160m-neuron-evolution"

FAMILY_SPECS: Dict[str, Dict[str, Any]] = {
    "pythia160m": {
        "model_id": "EleutherAI/pythia-160m",
        "checkpoints": ["step0", "step1000", "step7000", "step143000"],
        "ckpt_pcts": [0.0, 0.7, 5.0, 100.0],
        "early_indices": [1, 2],  # step1000, step7000
        "default_layers": [2, 5, 8, 10],
        "default_batch_size": 32,
        "is_160m": True,
        "both_poles": False,
    },
    "pythia6.9b": {
        "model_id": "EleutherAI/pythia-6.9b",
        "checkpoints": ["step0", "step1000", "step7000", "step143000"],
        "ckpt_pcts": [0.0, 0.7, 5.0, 100.0],
        "early_indices": [1, 2],  # step1000, step7000
        "default_layers": [4, 12, 20, 28],
        "default_batch_size": 8,
        "is_160m": False,
        "both_poles": False,
    },
    "olmo3-7b": {
        "model_id": "allenai/Olmo-3-1025-7B",
        "checkpoints": [
            "stage1-step7000",
            "stage1-step28000",
            "stage1-step71000",
            "stage1-step1413814",
        ],
        "ckpt_pcts": [0.5, 2.0, 5.0, 100.0],
        "early_indices": [0, 2],  # stage1-step7000 (0.5%), stage1-step71000 (5%)
        "default_layers": [4, 12, 20, 28],
        "default_batch_size": 8,
        "is_160m": False,
        "both_poles": True,
    },
}


@dataclass(frozen=True)
class NeuronSpec:
    uid: str
    panel: str               # "langgao_rg" | "rare_tail" | "rotated"
    layer: int
    neuron: int              # real neuron idx OR rotated row idx within layer
    sign: int                # +1 or -1
    is_rotated: bool
    langgao_label: str = ""
    langgao_description: str = ""
    kurtosis: float = 0.0


def _log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def _cleanup_hf_model_cache(model_id: str) -> None:
    """Remove downloaded HF hub snapshots/blobs/xet for model_id to keep disk bounded."""
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    hub_dir = Path(os.environ.get("HF_HUB_CACHE", hf_home / "hub"))
    repo_dir = hub_dir / f"models--{model_id.replace('/', '--')}"
    if repo_dir.is_dir():
        shutil.rmtree(repo_dir, ignore_errors=True)
    for extra in ("blobs", "xet"):
        d = hub_dir / extra
        if d.is_dir():
            shutil.rmtree(d, ignore_errors=True)


# ---------------------------------------------------------------------------
# Pure Math Core (fp64): Alignment-Free Ridge Probe, Tightness, Bogatyy Bridge,
# Two-Sided Harvest, Bootstrap CIs, Emergence Timing & Step-Break F
# ---------------------------------------------------------------------------

def compute_auroc_fp64(y_true: Sequence[int], scores: Sequence[float]) -> float:
    """Exact rank-based AUROC (Mann-Whitney U with average tie ranks) in fp64."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    if y.ndim != 1 or s.ndim != 1 or y.shape[0] != s.shape[0]:
        raise ValueError(f"y_true and scores must be 1D of equal length, got {y.shape} vs {s.shape}")
    if not np.all(np.isfinite(s)):
        raise ValueError("scores contains non-finite values")
    pos = y == 1
    n_pos = int(np.sum(pos))
    n_neg = int(y.shape[0] - n_pos)
    if n_pos == 0 or n_neg == 0:
        raise ValueError(f"AUROC requires both classes present, got n_pos={n_pos}, n_neg={n_neg}")
    ranks = rankdata(s, method="average")
    pos_rank_sum = float(np.sum(ranks[pos]))
    auroc = (pos_rank_sum - n_pos * (n_pos + 1.0) * 0.5) / float(n_pos * n_neg)
    return float(np.clip(auroc, 0.0, 1.0))


def fit_eval_ridge_probe_auroc(
    X_train: np.ndarray,
    y_train: Sequence[int],
    X_eval: np.ndarray,
    y_eval: Sequence[int],
    lam_grid: Sequence[float] = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0),
) -> Dict[str, Any]:
    """Alignment-free closed-form dual Ridge probe in fp64 with scale-invariant LOO-CV.

    Uses the exact Woodbury / kernel identity on centered X_train so solving in
    D=4096 with N=288 takes a single [N, N] eigendecomposition (~2ms) and is
    mathematically identical to primal (X_c^T X_c + lam I)^{-1} X_c^T y_c.
    """
    Xtr = np.asarray(X_train, dtype=np.float64)
    ytr = np.asarray(y_train, dtype=np.float64)
    Xev = np.asarray(X_eval, dtype=np.float64)
    yev = np.asarray(y_eval, dtype=np.int64)

    if Xtr.ndim != 2 or Xev.ndim != 2 or Xtr.shape[1] != Xev.shape[1]:
        raise ValueError(f"Feature dim mismatch: X_train={Xtr.shape}, X_eval={Xev.shape}")
    if ytr.ndim != 1 or ytr.shape[0] != Xtr.shape[0]:
        raise ValueError(f"y_train shape mismatch: {ytr.shape} vs {Xtr.shape[0]}")
    if yev.ndim != 1 or yev.shape[0] != Xev.shape[0]:
        raise ValueError(f"y_eval shape mismatch: {yev.shape} vs {Xev.shape[0]}")
    if not (np.all(np.isfinite(Xtr)) and np.all(np.isfinite(Xev)) and np.all(np.isfinite(ytr))):
        raise ValueError("Non-finite inputs to fit_eval_ridge_probe_auroc")

    n_tr = Xtr.shape[0]
    mu_x = Xtr.mean(axis=0, keepdims=True)
    mu_y = float(ytr.mean())
    Xc = Xtr - mu_x
    yc = ytr - mu_y
    Xev_c = Xev - mu_x

    # Symmetric Gram matrix K = Xc @ Xc.T in fp64
    K = Xc @ Xc.T
    eigvals, U = np.linalg.eigh(K)
    eigvals = np.maximum(eigvals, 0.0)
    scale = max(float(np.mean(eigvals)), 1e-8)
    Uty = U.T @ yc
    U_sq = U * U

    best_lam = float(lam_grid[0]) * scale
    best_loo = float("inf")
    for mult in lam_grid:
        lam = max(float(mult) * scale, 1e-12)
        shrink = eigvals / (eigvals + lam)
        y_hat = U @ (shrink * Uty)
        # Hat diagonal includes 1/n_tr for the unpenalized intercept
        h_diag = np.clip((U_sq @ shrink) + (1.0 / float(n_tr)), 0.0, 1.0 - 1e-9)
        loo_resid = (yc - y_hat) / (1.0 - h_diag)
        loo_mse = float(np.mean(loo_resid * loo_resid))
        if loo_mse < best_loo:
            best_loo = loo_mse
            best_lam = lam

    # Dual coefficients alpha = (K + best_lam I)^{-1} yc = U ((eigvals + best_lam)^{-1} (U^T yc))
    alpha = U @ (Uty / (eigvals + best_lam))
    w = Xc.T @ alpha  # [D]
    scores_eval = mu_y + (Xev_c @ w)
    auroc = compute_auroc_fp64(yev, scores_eval)
    return {
        "auroc": float(auroc),
        "best_lam": float(best_lam),
        "loo_mse": float(best_loo),
        "scores_eval": scores_eval,
    }


def compute_within_cluster_cosine_tightness(
    X: np.ndarray,
    labels: Optional[Sequence[int]] = None,
) -> Dict[str, float]:
    """Compute overall and within-cluster mean pairwise cosine similarity in fp64.

    Directly tests whether K*=1 rotated directions are diffuse clouds (~0 cosine)
    vs tight monosemantic real neurons (high cosine).
    """
    Xn = cosine_normalize(np.asarray(X, dtype=np.float64))
    n = Xn.shape[0]
    if n < 2:
        return {"overall_mean_cos": 0.0, "within_cluster_mean_cos": 0.0, "between_cluster_mean_cos": 0.0}

    G = Xn @ Xn.T
    overall = float((np.sum(G) - np.trace(G)) / float(n * (n - 1)))

    if labels is None:
        return {
            "overall_mean_cos": overall,
            "within_cluster_mean_cos": overall,
            "between_cluster_mean_cos": overall,
        }

    lbl = np.asarray(labels, dtype=np.int64)
    if lbl.shape != (n,):
        raise ValueError(f"labels shape {lbl.shape} != ({n},)")
    uniq = np.unique(lbl)
    if uniq.size <= 1:
        return {
            "overall_mean_cos": overall,
            "within_cluster_mean_cos": overall,
            "between_cluster_mean_cos": overall,
        }

    within_sum = 0.0
    within_pairs = 0
    for c in uniq.tolist():
        idx = np.nonzero(lbl == c)[0]
        m = idx.size
        if m >= 2:
            sub = G[np.ix_(idx, idx)]
            within_sum += float(np.sum(sub) - np.trace(sub))
            within_pairs += m * (m - 1)

    total_pairs = n * (n - 1)
    between_pairs = total_pairs - within_pairs
    between_sum = float(np.sum(G) - np.trace(G)) - within_sum

    within_mean = float(within_sum / within_pairs) if within_pairs > 0 else overall
    between_mean = float(between_sum / between_pairs) if between_pairs > 0 else overall
    return {
        "overall_mean_cos": overall,
        "within_cluster_mean_cos": within_mean,
        "between_cluster_mean_cos": between_mean,
    }


def compute_bogatyy_static_bridge(
    embed_matrix_fp32: np.ndarray,
    mode_a_tok_ids: Sequence[int],
    mode_b_tok_ids: Sequence[int],
    random_tok_ids: Sequence[int],
) -> Dict[str, float]:
    """Compute Bogatyy static co-occurrence bridge in uncontextualized embed_tokens space.

    Compares mean cosine similarity between Mode A and Mode B top tokens against
    random token pairs from the corpus, both occurrence-weighted and unique-token.
    """
    E = np.asarray(embed_matrix_fp32, dtype=np.float64)
    a_ids = np.asarray(mode_a_tok_ids, dtype=np.int64)
    b_ids = np.asarray(mode_b_tok_ids, dtype=np.int64)
    r_ids = np.asarray(random_tok_ids, dtype=np.int64)

    if a_ids.size == 0 or b_ids.size == 0 or r_ids.size < 2:
        raise ValueError("Mode A, Mode B must be non-empty and random_tok_ids must have >= 2 tokens")

    Ea = cosine_normalize(E[a_ids])
    Eb = cosine_normalize(E[b_ids])
    Er = cosine_normalize(E[r_ids])

    bridge_cos = float(np.mean(Ea @ Eb.T))

    ua = np.unique(a_ids)
    ub = np.unique(b_ids)
    bridge_cos_unique = float(np.mean(cosine_normalize(E[ua]) @ cosine_normalize(E[ub]).T))

    Gr = Er @ Er.T
    nr = r_ids.size
    rand_cos = float((np.sum(Gr) - np.trace(Gr)) / float(nr * (nr - 1)))
    off_mask = ~np.eye(nr, dtype=bool)
    rand_std = max(float(np.std(Gr[off_mask])), 1e-8)

    return {
        "bridge_cos": bridge_cos,
        "bridge_cos_unique": bridge_cos_unique,
        "random_pair_cos": rand_cos,
        "bridge_delta": float(bridge_cos - rand_cos),
        "bridge_z": float((bridge_cos - rand_cos) / rand_std),
    }


def select_top_k_one_per_doc(
    scores_2d: np.ndarray,
    doc_ids: Sequence[int],
    k: int,
    skip_pos0: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Select top-k (doc_id, pos) pairs with <= 1 token per doc, strictly deterministic.

    Args:
        scores_2d: [N_docs, seq_len] signed activation scores.
        doc_ids: Length N_docs global document IDs corresponding to rows of scores_2d.
        k: Number of top tokens to return (must be <= N_docs).
        skip_pos0: If True, exclude sequence position 0 (no left context).

    Returns:
        (pairs [k, 2] of (doc_id, pos), top_vals [k]).
    """
    S = np.asarray(scores_2d, dtype=np.float64)
    d_ids = np.asarray(doc_ids, dtype=np.int64)
    if S.ndim != 2 or S.shape[0] != d_ids.shape[0]:
        raise ValueError(f"scores_2d shape {S.shape} incompatible with doc_ids length {d_ids.shape[0]}")
    n_docs, seq_len = S.shape
    if k > n_docs:
        raise ValueError(f"Requested top k={k} exceeds n_docs={n_docs} (<=1 token/doc constraint)")
    start_pos = 1 if (skip_pos0 and seq_len > 1) else 0
    sub = S[:, start_pos:]
    best_rel_pos = np.argmax(sub, axis=1)
    best_vals = sub[np.arange(n_docs), best_rel_pos]
    best_pos = best_rel_pos + start_pos

    order = np.argsort(-best_vals, kind="mergesort")[:k]
    pairs = np.stack([d_ids[order], best_pos[order]], axis=1).astype(np.int64)
    vals = best_vals[order].astype(np.float64)
    return pairs, vals


def compute_two_sided_overlap_and_spearman(
    early_pairs: np.ndarray,
    final_pairs: np.ndarray,
    early_union_vals: Sequence[float],
    final_union_vals: Sequence[float],
) -> Dict[str, float]:
    """Compute Early->Late top-k token Jaccard overlap & Spearman rho on union of top tokens."""
    set_e = {(int(d), int(p)) for d, p in np.asarray(early_pairs, dtype=np.int64).tolist()}
    set_f = {(int(d), int(p)) for d, p in np.asarray(final_pairs, dtype=np.int64).tolist()}
    inter = len(set_e & set_f)
    union = len(set_e | set_f)
    jaccard = float(inter / union) if union > 0 else 0.0

    ve = np.asarray(early_union_vals, dtype=np.float64)
    vf = np.asarray(final_union_vals, dtype=np.float64)
    if ve.shape != vf.shape or ve.size < 3:
        rho = 0.0
    elif float(np.std(ve)) < 1e-12 or float(np.std(vf)) < 1e-12:
        rho = 0.0
    else:
        r = spearmanr(ve, vf).statistic
        rho = float(r) if np.isfinite(r) else 0.0

    return {
        "jaccard": jaccard,
        "intersection_count": int(inter),
        "union_count": int(union),
        "union_spearman": rho,
    }


def _mode_emergence_tau(y_t: Sequence[float]) -> float:
    """Continuous emergence lag tau in [0, T-2]: smaller tau = earlier birth."""
    y = np.asarray(y_t, dtype=np.float64)
    T = y.shape[0]
    if T < 2:
        return 0.0
    span = float(y[-1] - y[0])
    if span <= 1e-9:
        return float(T - 1)
    norm_e = np.clip((y - y[0]) / span, 0.0, 1.0)
    if T == 2:
        return 0.5
    return float(np.sum(1.0 - norm_e[1:-1]))


def _step_break_f_stat(y_t: Sequence[float], fixed_tb: Optional[int] = None, eps: float = 1e-12) -> Tuple[float, int]:
    """Step-break F-stat for T=4 (3-param vs 2-param) or sup-F hinge-break for T>=5."""
    y = np.asarray(y_t, dtype=np.float64)
    T = y.shape[0]
    if T >= 5:
        if fixed_tb is not None and 2 <= fixed_tb <= T - 2:
            from studies.clean_neuron_evolution.lib.ward_geometry import evaluate_hinge_break_at
            return float(evaluate_hinge_break_at(y, fixed_tb, eps=eps)), int(fixed_tb)
        return sup_f_hinge_break(y, eps=eps)
    if T < 4:
        return 0.0, -1

    x = np.arange(T, dtype=np.float64)
    X_lin = np.column_stack([np.ones(T, dtype=np.float64), x])
    beta_lin, _, _, _ = np.linalg.lstsq(X_lin, y, rcond=None)
    resid_lin = y - X_lin @ beta_lin
    rss_lin = float(np.dot(resid_lin, resid_lin))
    if rss_lin <= eps:
        return 0.0, -1

    floor = eps * max(rss_lin, 1.0)
    df_den = float(T - 3)
    candidates = [int(fixed_tb)] if (fixed_tb is not None and 1 <= fixed_tb <= T - 1) else list(range(1, T))
    best_f = -1.0
    best_tb = -1
    for tb in candidates:
        step = (x >= float(tb)).astype(np.float64)
        X_s = np.column_stack([np.ones(T, dtype=np.float64), x, step])
        beta_s, _, _, _ = np.linalg.lstsq(X_s, y, rcond=None)
        resid_s = y - X_s @ beta_s
        rss_s = float(np.dot(resid_s, resid_s))
        f_val = max(0.0, rss_lin - rss_s) / (max(rss_s, floor) / df_den)
        if f_val > best_f:
            best_f = f_val
            best_tb = tb
    return float(best_f), int(best_tb)


def compute_birth_and_dt_twin_delta(
    y_train: np.ndarray,
    y_eval: np.ndarray,
    labels_train: np.ndarray,
    labels_eval: np.ndarray,
    eval_tok_ids: Sequence[int],
    n_twin_draws: int = 200,
    seed: int = 0,
) -> Dict[str, Any]:
    """Compute OOS b_score, mode birth ordering (tau_0 vs tau_1), and delta_birth_dt_log."""
    c0 = np.nonzero(labels_train == 0)[0]
    c1 = np.nonzero(labels_train == 1)[0]
    g0 = np.nonzero(labels_eval == 0)[0]
    g1 = np.nonzero(labels_eval == 1)[0]
    if c0.size < 2 or c1.size < 2 or g0.size < 2 or g1.size < 2:
        return {
            "valid_split": False,
            "tau0": 0.0,
            "tau1": 0.0,
            "older_mode": -1,
            "b_score": 0.5,
            "delta_birth_dt_log": 0.0,
            "f_real": 0.0,
            "f_dt_twin": 0.0,
        }

    m0_tr = np.median(y_train[:, c0], axis=1)
    m1_tr = np.median(y_train[:, c1], axis=1)
    m0_ev = np.median(y_eval[:, g0], axis=1)
    m1_ev = np.median(y_eval[:, g1], axis=1)

    tau0 = _mode_emergence_tau(m0_tr)
    tau1 = _mode_emergence_tau(m1_tr)
    older_mode = 0 if tau0 < tau1 else (1 if tau1 < tau0 else -1)

    # b_score: does the stronger final mode on D_eval emerge earlier on D_train?
    if float(m0_ev[-1]) >= float(m1_ev[-1]):
        tau_main, tau_other = tau0, tau1
    else:
        tau_main, tau_other = tau1, tau0
    if abs(tau_main - tau_other) < 1e-9:
        b_score = 0.5
    else:
        b_score = 1.0 if tau_main < tau_other else 0.0

    _, tb0 = _step_break_f_stat(m0_tr)
    _, tb1 = _step_break_f_stat(m1_tr)
    f0, _ = _step_break_f_stat(m0_ev, fixed_tb=tb0 if tb0 >= 1 else None)
    f1, _ = _step_break_f_stat(m1_ev, fixed_tb=tb1 if tb1 >= 1 else None)
    f_real = 0.5 * (f0 + f1)
    log_f_real = 0.5 * (math.log1p(max(0.0, f0)) + math.log1p(max(0.0, f1)))

    dt_twins = sample_distinct_token_twins(
        list(eval_tok_ids), [int(g0.size), int(g1.size)], n_draws=n_twin_draws, seed=seed
    )
    f_twins = np.zeros(n_twin_draws, dtype=np.float64)
    log_twins = np.zeros(n_twin_draws, dtype=np.float64)
    for d_i, (t0, t1) in enumerate(dt_twins):
        ft0, _ = _step_break_f_stat(np.median(y_eval[:, t0], axis=1), fixed_tb=tb0 if tb0 >= 1 else None)
        ft1, _ = _step_break_f_stat(np.median(y_eval[:, t1], axis=1), fixed_tb=tb1 if tb1 >= 1 else None)
        f_twins[d_i] = 0.5 * (ft0 + ft1)
        log_twins[d_i] = 0.5 * (math.log1p(max(0.0, ft0)) + math.log1p(max(0.0, ft1)))

    return {
        "valid_split": True,
        "tau0": float(tau0),
        "tau1": float(tau1),
        "older_mode": int(older_mode),
        "b_score": float(b_score),
        "delta_birth_dt_log": float(log_f_real - float(np.mean(log_twins))),
        "f_real": float(f_real),
        "f_dt_twin": float(np.mean(f_twins)),
    }


def bootstrap_mean_ci(
    values: Sequence[float],
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> Dict[str, Any]:
    """Neuron-level 95% bootstrap CI with exact n."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n == 0:
        return {"n": 0, "mean": None, "ci_low": None, "ci_high": None}
    mean_val = float(np.mean(arr))
    if n == 1:
        return {"n": 1, "mean": mean_val, "ci_low": mean_val, "ci_high": mean_val}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = arr[idx].mean(axis=1)
    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return {"n": n, "mean": mean_val, "ci_low": lo, "ci_high": hi}


# ---------------------------------------------------------------------------
# Lang Gao Pure RG Loader (with HF label & description)
# ---------------------------------------------------------------------------

def _canonicalize_evolution_label(raw: Any) -> str:
    if raw is None:
        return "Other"
    s = str(raw).strip().lower()
    if not s or s in ("none", "nan", "null"):
        return "Other"
    if "recursive" in s or s == "rg" or "generaliz" in s:
        return "RG"
    if "superpos" in s or "polysem" in s or s == "sp":
        return "Superposition"
    if "mix" in s or "hybrid" in s or "both" in s:
        return "Mixed"
    if "replac" in s or "shift" in s or "switch" in s:
        return "Replacement"
    return "Other"


def _parse_layer_neuron_id(val: Any) -> Optional[Tuple[int, int]]:
    s = str(val).strip()
    m = re.match(r"^[Ll](\d+)[Nn_](\d+)$", s)
    if m:
        return int(m.group(1)), int(m.group(2))
    m2 = re.match(r"^(\d+)[_:/-](\d+)$", s)
    if m2:
        return int(m2.group(1)), int(m2.group(2))
    return None


def _read_parquet_table(path: str) -> Tuple[List[str], List[Dict[str, Any]]]:
    try:
        import pyarrow.parquet as pq
        table = pq.read_table(path)
        return list(table.column_names), table.to_pylist()
    except ImportError:
        import pandas as pd
        df = pd.read_parquet(path)
        return list(df.columns), df.to_dict(orient="records")


def _extract_description_from_row(row: Dict[str, Any]) -> str:
    parts: List[str] = []
    rec_obj = row.get("recursive")
    if isinstance(rec_obj, dict):
        for k in ("explanation", "description", "reason", "summary", "concept", "label"):
            v = rec_obj.get(k)
            if v is not None and str(v).strip():
                parts.append(f"recursive.{k}={str(v).strip()}")
    for k, v in row.items():
        kl = k.lower()
        if any(tok in kl for tok in ("desc", "expl", "summary", "concept", "interp", "note")):
            if v is not None and str(v).strip():
                parts.append(f"{k}={str(v).strip()}")
    return " | ".join(parts)[:500]


def load_langgao_rg_neurons(dataset_id: str = LANGGAO_HF_DATASET) -> List[Dict[str, Any]]:
    """Load ALL pure RG neurons from LangGao/pythia-160m-neuron-evolution with metadata."""
    from huggingface_hub import hf_hub_download

    neurons_path = hf_hub_download(dataset_id, "data/neurons.parquet", repo_type="dataset")
    cols, rows = _read_parquet_table(neurons_path)
    if not rows:
        raise RuntimeError(f"{dataset_id}/data/neurons.parquet is empty")

    col_lower = {c.lower(): c for c in cols}
    layer_col = next((col_lower[c] for c in ["layer", "layer_idx", "layer_index", "l"] if c in col_lower), None)
    neuron_col = next((col_lower[c] for c in ["neuron", "neuron_idx", "neuron_index", "unit", "n"] if c in col_lower), None)
    id_col = next((col_lower[c] for c in ["neuron_id", "id", "pole", "name"] if c in col_lower), None)
    label_col = next(
        (
            col_lower[c]
            for c in [
                "evolution_type", "evolution_label", "evolution", "category",
                "label", "type", "mechanism", "class", "pattern", "lineage_type",
            ]
            if c in col_lower
        ),
        None,
    )

    lineage_labels: Dict[Tuple[int, int], List[str]] = {}
    if label_col is None:
        try:
            lin_path = hf_hub_download(dataset_id, "data/lineages.parquet", repo_type="dataset")
            l_cols, lin_rows = _read_parquet_table(lin_path)
            ll = {c.lower(): c for c in l_cols}
            ll_c = next((ll[c] for c in ["layer", "layer_idx", "l"] if c in ll), None)
            ln_c = next((ll[c] for c in ["neuron", "neuron_idx", "unit", "n"] if c in ll), None)
            li_c = next((ll[c] for c in ["neuron_id", "id"] if c in ll), None)
            lb_c = next(
                (ll[c] for c in ["evolution_type", "evolution_label", "lineage_type", "evolution", "category", "label", "type"] if c in ll),
                None,
            )
            if lb_c is not None:
                for r in lin_rows:
                    key = None
                    if ll_c is not None and ln_c is not None:
                        key = (int(r[ll_c]), int(r[ln_c]))
                    elif li_c is not None:
                        key = _parse_layer_neuron_id(r[li_c])
                    if key is not None and r.get(lb_c) is not None:
                        lineage_labels.setdefault(key, []).append(str(r[lb_c]))
        except Exception:
            pass

    seen: Set[Tuple[int, int]] = set()
    rg_out: List[Dict[str, Any]] = []
    for r in rows:
        if layer_col is not None and neuron_col is not None:
            lyr, nrn = int(r[layer_col]), int(r[neuron_col])
        elif id_col is not None:
            parsed = _parse_layer_neuron_id(r[id_col])
            if parsed is None:
                continue
            lyr, nrn = parsed
        else:
            raise RuntimeError(f"Unrecognized schema in {dataset_id}/data/neurons.parquet: cols={cols}")

        if (lyr, nrn) in seen:
            continue
        seen.add((lyr, nrn))

        rec_obj = r.get("recursive")
        if isinstance(rec_obj, dict) and rec_obj.get("label") is not None:
            canon = _canonicalize_evolution_label(rec_obj["label"])
        elif label_col is not None:
            canon = _canonicalize_evolution_label(r.get(label_col))
        elif (lyr, nrn) in lineage_labels:
            canon_set = {_canonicalize_evolution_label(x) for x in lineage_labels[(lyr, nrn)]}
            canon = "RG" if (len(canon_set) == 1 and "RG" in canon_set) else "Other"
        else:
            canon = "Other"

        if canon == "RG":
            rg_out.append({
                "layer": lyr,
                "neuron": nrn,
                "label": canon,
                "description": _extract_description_from_row(r),
            })

    rg_out.sort(key=lambda x: (x["layer"], x["neuron"]))
    if not rg_out:
        raise RuntimeError(f"No RG neurons found in {dataset_id}")
    return rg_out


# ---------------------------------------------------------------------------
# Deterministic Doc-Disjoint Wikitext-103 Corpus (50/50 D_train / D_eval)
# ---------------------------------------------------------------------------

def _text_13gram_hashes(text: str) -> Set[bytes]:
    words = text.lower().split()
    if len(words) < 13:
        return set()
    out: Set[bytes] = set()
    for i in range(0, len(words) - 12, 4):
        gram = " ".join(words[i : i + 13]).encode("utf-8", errors="ignore")
        out.add(hashlib.blake2b(gram, digest_size=8).digest())
    return out


def load_or_build_wikitext_corpus(
    cache_path: Path,
    tokenizer,
    n_docs: int,
    seq_len: int,
    seed: int,
) -> Dict[str, np.ndarray]:
    """Load/stream Salesforce/wikitext (wikitext-103-raw-v1), dedup, split 50/50 by doc."""
    if cache_path.is_file():
        with np.load(cache_path, allow_pickle=False) as d:
            if d["input_ids"].shape == (n_docs, seq_len):
                return {k: np.asarray(d[k], dtype=np.int64) for k in d.files}

    from datasets import load_dataset

    _log(f"Streaming & deduplicating {n_docs} docs x {seq_len} tokens from Salesforce/wikitext...")
    seen_exact: Set[bytes] = set()
    seen_13grams: Set[bytes] = set()
    collected: List[np.ndarray] = []

    ds = None
    last_err: Optional[Exception] = None
    for ds_name in ("Salesforce/wikitext", "wikitext"):
        try:
            ds = load_dataset(ds_name, "wikitext-103-raw-v1", split="train", streaming=True)
            break
        except Exception as exc:
            last_err = exc
    if ds is None:
        raise RuntimeError(f"Failed to load wikitext-103-raw-v1: {last_err}")

    for row in ds:
        txt = row.get("text", "")
        if not isinstance(txt, str) or len(txt) < 200:
            continue
        h_exact = hashlib.blake2b(txt.strip().encode("utf-8", errors="ignore"), digest_size=16).digest()
        if h_exact in seen_exact:
            continue
        grams = _text_13gram_hashes(txt)
        if grams and any(g in seen_13grams for g in grams):
            continue
        toks = tokenizer.encode(txt, add_special_tokens=False)
        if len(toks) < seq_len:
            continue
        seen_exact.add(h_exact)
        seen_13grams.update(grams)
        collected.append(np.asarray(toks[:seq_len], dtype=np.int64))
        if len(collected) >= n_docs:
            break

    if len(collected) < n_docs:
        raise RuntimeError(f"Only collected {len(collected)} docs (needed {n_docs})")

    input_ids = np.stack(collected, axis=0)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_docs)
    half = n_docs // 2
    d_train_docs = np.sort(perm[:half]).astype(np.int64)
    d_eval_docs = np.sort(perm[half : 2 * half]).astype(np.int64)

    out = {
        "input_ids": input_ids,
        "d_train_docs": d_train_docs,
        "d_eval_docs": d_eval_docs,
    }
    atomic_write_npz(cache_path, **out)
    return out


# ---------------------------------------------------------------------------
# Model Loading, Streaming Moments, Harvesting, Snippets & Causal Ablations
# ---------------------------------------------------------------------------

def _load_model(model_id: str, revision: str, device: torch.device):
    from transformers import AutoModelForCausalLM

    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=revision,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    )
    model.to(device)
    model.eval()
    return model


@torch.inference_mode()
def _stream_moments_fp32(
    adapter: MLPAdapter,
    input_ids: np.ndarray,
    doc_indices: np.ndarray,
    layers: Sequence[int],
    batch_size: int,
    device: torch.device,
) -> Dict[int, Dict[str, np.ndarray]]:
    """Compute per-neuron mean, std, excess kurtosis, fire_pos, fire_neg on doc_indices."""
    d_mlp = adapter.d_mlp
    stats_gpu: Dict[int, Dict[str, torch.Tensor]] = {
        l: {
            "s1": torch.zeros(d_mlp, dtype=torch.float64, device=device),
            "s2": torch.zeros(d_mlp, dtype=torch.float64, device=device),
            "s3": torch.zeros(d_mlp, dtype=torch.float64, device=device),
            "s4": torch.zeros(d_mlp, dtype=torch.float64, device=device),
            "fire_pos": torch.zeros(d_mlp, dtype=torch.float64, device=device),
            "fire_neg": torch.zeros(d_mlp, dtype=torch.float64, device=device),
        }
        for l in layers
    }
    total_toks = 0

    for start in range(0, len(doc_indices), batch_size):
        docs = doc_indices[start : start + batch_size]
        b_ids = torch.as_tensor(input_ids[docs], dtype=torch.long, device=device)
        io = adapter.capture_mlp_io_fp32(b_ids, layers=layers, fold_pre_ln=True)
        total_toks += int(b_ids.shape[0] * (b_ids.shape[1] - 1))
        for l in layers:
            a = io[l]["a"][:, 1:, :].reshape(-1, d_mlp).to(torch.float64)
            a2 = a * a
            stats_gpu[l]["s1"] += a.sum(dim=0)
            stats_gpu[l]["s2"] += a2.sum(dim=0)
            stats_gpu[l]["s3"] += (a2 * a).sum(dim=0)
            stats_gpu[l]["s4"] += (a2 * a2).sum(dim=0)
            stats_gpu[l]["fire_pos"] += (a > 0.5).to(torch.float64).sum(dim=0)
            stats_gpu[l]["fire_neg"] += (a < -0.5).to(torch.float64).sum(dim=0)
        del io, b_ids

    out: Dict[int, Dict[str, np.ndarray]] = {}
    denom = max(float(total_toks), 1.0)
    for l in layers:
        m1 = (stats_gpu[l]["s1"] / denom).cpu().numpy()
        m2 = (stats_gpu[l]["s2"] / denom).cpu().numpy()
        m3 = (stats_gpu[l]["s3"] / denom).cpu().numpy()
        m4 = (stats_gpu[l]["s4"] / denom).cpu().numpy()
        var = np.maximum(m2 - m1 * m1, 1e-12)
        mu4 = m4 - 4.0 * m1 * m3 + 6.0 * (m1 * m1) * m2 - 3.0 * (m1 ** 4)
        kurt = np.where(np.isfinite((mu4 / (var * var)) - 3.0), (mu4 / (var * var)) - 3.0, 0.0)
        out[l] = {
            "mean": m1.astype(np.float32),
            "std": np.sqrt(var).astype(np.float32),
            "kurtosis": kurt.astype(np.float32),
            "fire_pos": (stats_gpu[l]["fire_pos"] / denom).cpu().numpy().astype(np.float32),
            "fire_neg": (stats_gpu[l]["fire_neg"] / denom).cpu().numpy().astype(np.float32),
        }
    return out


def _select_v4_neurons(
    family: str,
    spec: Dict[str, Any],
    d_mlp: int,
    moments: Dict[int, Dict[str, np.ndarray]],
    rg_records: Optional[List[Dict[str, Any]]],
    seed: int,
    smoke: bool,
) -> Tuple[List[NeuronSpec], Dict[int, np.ndarray]]:
    """Select V4 neurons + Haar-rotated virtual directions."""
    neurons: List[NeuronSpec] = []
    rot_map: Dict[int, np.ndarray] = {}
    used_real: Set[Tuple[int, int]] = set()
    both_poles = bool(spec["both_poles"])

    if family == "pythia160m":
        assert rg_records is not None
        pick_rg = rg_records[:4] if smoke else rg_records
        layer_counts: Dict[int, int] = {}
        for rec in pick_rg:
            lyr, nrn = int(rec["layer"]), int(rec["neuron"])
            used_real.add((lyr, nrn))
            layer_counts[lyr] = layer_counts.get(lyr, 0) + 1
            neurons.append(
                NeuronSpec(
                    uid=f"langgao_rg:L{lyr:02d}N{nrn}+",
                    panel="langgao_rg",
                    layer=lyr,
                    neuron=nrn,
                    sign=1,
                    is_rotated=False,
                    langgao_label=str(rec["label"]),
                    langgao_description=str(rec["description"]),
                    kurtosis=float(moments[lyr]["kurtosis"][nrn]),
                )
            )
        # Matched rare_tail controls from the exact same layers as RG
        for lyr, cnt in sorted(layer_counts.items()):
            kurt = moments[lyr]["kurtosis"]
            std_l = moments[lyr]["std"]
            order = np.argsort(-kurt)
            chosen: List[int] = []
            for idx in order.tolist():
                if (lyr, int(idx)) not in used_real and std_l[int(idx)] > 1e-5:
                    chosen.append(int(idx))
                    used_real.add((lyr, int(idx)))
                    if len(chosen) >= cnt:
                        break
            for nrn in chosen:
                neurons.append(
                    NeuronSpec(
                        uid=f"rare_tail:L{lyr:02d}N{nrn}+",
                        panel="rare_tail",
                        layer=lyr,
                        neuron=nrn,
                        sign=1,
                        is_rotated=False,
                        kurtosis=float(kurt[nrn]),
                    )
                )
        # Matched Haar-rotated virtual directions from the exact same layers
        for lyr, cnt in sorted(layer_counts.items()):
            R = np.ascontiguousarray(
                make_random_rotation_basis(d_mlp, seed=2000 + seed * 31 + lyr, n_rows=cnt),
                dtype=np.float32,
            )
            rot_map[lyr] = R
            for r_i in range(cnt):
                neurons.append(
                    NeuronSpec(
                        uid=f"rotated:L{lyr:02d}R{r_i}+",
                        panel="rotated",
                        layer=lyr,
                        neuron=r_i,
                        sign=1,
                        is_rotated=True,
                    )
                )
    else:
        target_layers = list(spec["default_layers"])
        n_rare_per_l = 1 if smoke else 6   # 24 total across 4 layers
        n_rot_per_l = 1 if smoke else 3    # 12 total across 4 layers
        for lyr in target_layers:
            kurt = moments[lyr]["kurtosis"]
            std_l = moments[lyr]["std"]
            fp = moments[lyr]["fire_pos"]
            fn = moments[lyr]["fire_neg"]
            order = np.argsort(-kurt)
            chosen: List[int] = []
            for idx in order.tolist():
                if (lyr, int(idx)) not in used_real and std_l[int(idx)] > 1e-5:
                    chosen.append(int(idx))
                    used_real.add((lyr, int(idx)))
                    if len(chosen) >= n_rare_per_l:
                        break
            for nrn in chosen:
                sgn = 1 if (not both_poles or fp[nrn] >= fn[nrn]) else -1
                s_ch = "+" if sgn > 0 else "-"
                neurons.append(
                    NeuronSpec(
                        uid=f"rare_tail:L{lyr:02d}N{nrn}{s_ch}",
                        panel="rare_tail",
                        layer=lyr,
                        neuron=nrn,
                        sign=sgn,
                        is_rotated=False,
                        kurtosis=float(kurt[nrn]),
                    )
                )
            R = np.ascontiguousarray(
                make_random_rotation_basis(d_mlp, seed=2000 + seed * 31 + lyr, n_rows=n_rot_per_l),
                dtype=np.float32,
            )
            rot_map[lyr] = R
            for r_i in range(n_rot_per_l):
                neurons.append(
                    NeuronSpec(
                        uid=f"rotated:L{lyr:02d}R{r_i}+",
                        panel="rotated",
                        layer=lyr,
                        neuron=r_i,
                        sign=1,
                        is_rotated=True,
                    )
                )

    return neurons, rot_map


@torch.inference_mode()
def _harvest_top_k_for_split(
    adapter: MLPAdapter,
    input_ids: np.ndarray,
    doc_indices: np.ndarray,
    neurons: Sequence[NeuronSpec],
    rot_map: Dict[int, np.ndarray],
    k_top: int,
    batch_size: int,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Stream doc_indices and harvest top-k (doc_id, pos) pairs (<=1/doc) per neuron.

    Returns:
        pairs: int64 [n_neurons, k_top, 2]
        vals:  float32 [n_neurons, k_top]
    """
    n_nrn = len(neurons)
    n_docs = len(doc_indices)
    active_layers = sorted(set(n.layer for n in neurons))
    by_layer: Dict[int, List[int]] = {l: [] for l in active_layers}
    for idx, n in enumerate(neurons):
        by_layer[n.layer].append(idx)

    # Pre-upload rotation matrices to device
    rot_gpu: Dict[int, torch.Tensor] = {
        l: torch.as_tensor(R, dtype=torch.float32, device=device) for l, R in rot_map.items()
    }

    # For each neuron, store per-doc best (val, pos) across n_docs
    best_vals = np.full((n_nrn, n_docs), -1e30, dtype=np.float32)
    best_pos = np.ones((n_nrn, n_docs), dtype=np.int64)

    for start in range(0, n_docs, batch_size):
        end = min(start + batch_size, n_docs)
        docs = doc_indices[start:end]
        b_ids = torch.as_tensor(input_ids[docs], dtype=torch.long, device=device)
        io = adapter.capture_mlp_io_fp32(b_ids, layers=active_layers, fold_pre_ln=True)

        for l in active_layers:
            a_l = io[l]["a"][:, 1:, :]  # [B, T-1, d_mlp], skip pos 0
            real_n_idxs = [i for i in by_layer[l] if not neurons[i].is_rotated]
            rot_n_idxs = [i for i in by_layer[l] if neurons[i].is_rotated]

            if real_n_idxs:
                col_idx = torch.as_tensor([neurons[i].neuron for i in real_n_idxs], dtype=torch.long, device=device)
                signs = torch.as_tensor([float(neurons[i].sign) for i in real_n_idxs], dtype=torch.float32, device=device)
                sub = a_l[:, :, col_idx] * signs.view(1, 1, -1)  # [B, T-1, K_real]
                mx_v, mx_p = sub.max(dim=1)  # [B, K_real]
                mx_v_np = mx_v.cpu().numpy()
                mx_p_np = mx_p.cpu().numpy() + 1
                for j_loc, n_idx in enumerate(real_n_idxs):
                    best_vals[n_idx, start:end] = mx_v_np[:, j_loc]
                    best_pos[n_idx, start:end] = mx_p_np[:, j_loc]

            if rot_n_idxs:
                R_l = rot_gpu[l]  # [n_rot, d_mlp]
                proj = torch.matmul(a_l, R_l.t())  # [B, T-1, n_rot]
                mx_v, mx_p = proj.max(dim=1)
                mx_v_np = mx_v.cpu().numpy()
                mx_p_np = mx_p.cpu().numpy() + 1
                for n_idx in rot_n_idxs:
                    r_row = neurons[n_idx].neuron
                    best_vals[n_idx, start:end] = mx_v_np[:, r_row]
                    best_pos[n_idx, start:end] = mx_p_np[:, r_row]

        del io, b_ids

    pairs_out = np.zeros((n_nrn, k_top, 2), dtype=np.int64)
    vals_out = np.zeros((n_nrn, k_top), dtype=np.float32)
    for n_idx in range(n_nrn):
        order = np.argsort(-best_vals[n_idx], kind="mergesort")[:k_top]
        pairs_out[n_idx, :, 0] = doc_indices[order]
        pairs_out[n_idx, :, 1] = best_pos[n_idx, order]
        vals_out[n_idx] = best_vals[n_idx, order]
    return pairs_out, vals_out


@torch.inference_mode()
def _capture_h_and_a_at_pairs(
    adapter: MLPAdapter,
    input_ids: np.ndarray,
    pairs: np.ndarray,
    layers: Sequence[int],
    batch_size: int,
    device: torch.device,
) -> Dict[int, Dict[str, np.ndarray]]:
    """Capture fp32 h_in and a at explicit (doc_id, pos) pairs [N, 2] for given layers."""
    n = len(pairs)
    req_layers = sorted(set(int(l) for l in layers))
    out_h = {l: np.zeros((n, adapter.d_model), dtype=np.float32) for l in req_layers}
    out_a = {l: np.zeros((n, adapter.d_mlp), dtype=np.float32) for l in req_layers}

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        sub = pairs[start:end]
        b_ids = torch.as_tensor(input_ids[sub[:, 0]], dtype=torch.long, device=device)
        pos_t = torch.as_tensor(sub[:, 1], dtype=torch.long, device=device)
        b_ar = torch.arange(end - start, dtype=torch.long, device=device)
        io = adapter.capture_mlp_io_fp32(
            b_ids, layers=req_layers, token_positions=(b_ar, pos_t), fold_pre_ln=True
        )
        for l in req_layers:
            out_h[l][start:end] = io[l]["h_in"].cpu().numpy()
            out_a[l][start:end] = io[l]["a"].cpu().numpy()
        del io, b_ids

    return {l: {"h_in": out_h[l], "a": out_a[l]} for l in req_layers}


def _eval_neuron_act_from_a(
    a_mat: np.ndarray,
    n_spec: NeuronSpec,
    rot_map: Dict[int, np.ndarray],
) -> np.ndarray:
    """Return signed fp32 scalar activation [N] for real or rotated neuron from [N, d_mlp]."""
    if not n_spec.is_rotated:
        return (float(n_spec.sign) * a_mat[:, n_spec.neuron]).astype(np.float32)
    r_vec = rot_map[n_spec.layer][n_spec.neuron].astype(np.float32)
    return (a_mat @ r_vec).astype(np.float32)


def _format_snippet(
    tokenizer,
    seq_ids: np.ndarray,
    pos: int,
    act_val: float,
    doc_id: int,
    window: int = 10,
) -> Dict[str, Any]:
    lo = max(0, pos - window)
    hi = min(len(seq_ids), pos + window + 1)
    left_str = tokenizer.decode(seq_ids[lo:pos].tolist(), skip_special_tokens=False)
    peak_str = tokenizer.decode([int(seq_ids[pos])], skip_special_tokens=False)
    right_str = tokenizer.decode(seq_ids[pos + 1 : hi].tolist(), skip_special_tokens=False)
    return {
        "doc_id": int(doc_id),
        "pos": int(pos),
        "token_id": int(seq_ids[pos]),
        "peak_token": peak_str,
        "activation": float(act_val),
        "context": f"{left_str}<<<{peak_str}>>>{right_str}",
    }


def _find_upstream_drivers_autograd_fp32(
    adapter: MLPAdapter,
    input_ids: np.ndarray,
    target_layer: int,
    target_neuron: int,
    target_sign: int,
    pairs: np.ndarray,
    k_drivers: int,
    device: torch.device,
) -> np.ndarray:
    """Exact autograd a*grad upstream driver attribution in layer (target_layer - 1)."""
    src_layer = target_layer - 1
    if src_layer < 0 or len(pairs) == 0:
        return np.zeros(0, dtype=np.int64)

    b_ids = torch.as_tensor(input_ids[pairs[:, 0]], dtype=torch.long, device=device)
    pos_t = torch.as_tensor(pairs[:, 1], dtype=torch.long, device=device)
    b_ar = torch.arange(b_ids.shape[0], dtype=torch.long, device=device)

    src_a_holder: Dict[str, torch.Tensor] = {}
    tgt_a_holder: Dict[str, torch.Tensor] = {}

    def _src_hook(_mod, args):
        a = args[0]
        a_req = a.detach().to(torch.float32).requires_grad_(True)
        src_a_holder["a"] = a_req
        return (a_req.to(dtype=a.dtype),) + args[1:]

    def _tgt_hook(_mod, args):
        tgt_a_holder["a"] = args[0]

    h_src = adapter._down_proj_module(src_layer).register_forward_pre_hook(_src_hook)
    h_tgt = adapter._down_proj_module(target_layer).register_forward_pre_hook(_tgt_hook)
    try:
        with torch.enable_grad():
            adapter.model.zero_grad(set_to_none=True)
            adapter.model(input_ids=b_ids)
            a_tgt = tgt_a_holder["a"][b_ar, pos_t, target_neuron].to(torch.float32)
            loss = float(target_sign) * a_tgt.sum()
            grad_src = torch.autograd.grad(loss, src_a_holder["a"], retain_graph=False)[0]
            attr = (
                src_a_holder["a"].detach()[b_ar, pos_t, :]
                * grad_src.detach()[b_ar, pos_t, :]
            ).mean(dim=0).cpu().numpy()
    finally:
        h_src.remove()
        h_tgt.remove()
        adapter.model.zero_grad(set_to_none=True)

    return np.argsort(-attr)[:k_drivers].astype(np.int64)


@torch.inference_mode()
def _measure_upstream_ablation_fp32(
    adapter: MLPAdapter,
    input_ids: np.ndarray,
    src_layer: int,
    tgt_layer: int,
    tgt_neuron: int,
    driver_indices: np.ndarray,
    pairs: np.ndarray,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (a_clean, a_abl_zero) in fp32 for tgt_neuron when ablating driver_indices strictly at marked tokens."""
    b_ids = torch.as_tensor(input_ids[pairs[:, 0]], dtype=torch.long, device=device)
    pos_t = torch.as_tensor(pairs[:, 1], dtype=torch.long, device=device)
    b_ar = torch.arange(b_ids.shape[0], dtype=torch.long, device=device)
    d_idx = torch.as_tensor(driver_indices, dtype=torch.long, device=device)

    io_clean = adapter.capture_mlp_io_fp32(
        b_ids, layers=[tgt_layer], token_positions=(b_ar, pos_t), fold_pre_ln=True
    )
    a_clean = io_clean[tgt_layer]["a"][:, tgt_neuron].cpu().numpy()

    cap: Dict[str, torch.Tensor] = {}

    def _abl_src(_mod, args):
        a_m = args[0].clone()
        rep = torch.zeros(d_idx.numel(), dtype=a_m.dtype, device=a_m.device)
        a_m[b_ar.unsqueeze(1), pos_t.unsqueeze(1), d_idx.unsqueeze(0)] = rep.unsqueeze(0)
        return (a_m,) + args[1:]

    def _cap_tgt(_mod, args):
        cap["a"] = args[0][b_ar, pos_t, tgt_neuron].to(torch.float32).detach().clone()

    hs = adapter._down_proj_module(src_layer).register_forward_pre_hook(_abl_src)
    ht = adapter._down_proj_module(tgt_layer).register_forward_pre_hook(_cap_tgt)
    try:
        adapter.model(input_ids=b_ids)
    finally:
        hs.remove()
        ht.remove()

    return a_clean, cap["a"].cpu().numpy()


def _sample_background_pairs(
    doc_indices: np.ndarray,
    seq_len: int,
    n_bg: int,
    seed: int,
) -> np.ndarray:
    """Sample n_bg deterministic random (doc_id, pos) pairs with pos >= 1."""
    rng = np.random.default_rng(seed)
    replace = len(doc_indices) < n_bg
    chosen_docs = rng.choice(doc_indices, size=n_bg, replace=replace)
    chosen_pos = rng.integers(1, seq_len, size=n_bg)
    return np.stack([chosen_docs, chosen_pos], axis=1).astype(np.int64)


# ---------------------------------------------------------------------------
# Main V4 Runner
# ---------------------------------------------------------------------------

def run_v4(
    family: str,
    out_dir: Path,
    smoke: bool = False,
    seed: int = 42,
    batch_size_override: Optional[int] = None,
    device_str: Optional[str] = None,
) -> Tuple[Path, Path]:
    if family not in FAMILY_SPECS:
        raise ValueError(f"Unsupported family {family!r}; expected one of {list(FAMILY_SPECS)}")

    spec = FAMILY_SPECS[family]
    model_id: str = spec["model_id"]
    checkpoints: List[str] = list(spec["checkpoints"])
    early_indices: List[int] = list(spec["early_indices"])
    is_160m: bool = bool(spec["is_160m"])
    batch_size = int(batch_size_override or spec["default_batch_size"])
    device = torch.device(device_str if device_str else ("cuda" if torch.cuda.is_available() else "cpu"))

    n_docs = 120 if smoke else 2400
    seq_len = 192
    k_top = 32
    n_bg = 64 if smoke else 256
    n_twin_draws = 50 if smoke else 200
    k_drivers = 8 if smoke else 16
    n_tok_causal = 8 if smoke else 16

    out_dir.mkdir(parents=True, exist_ok=True)
    _log(f"=== V4 Forensic & H_ALIGN: family={family}, smoke={smoke}, device={device} ===")

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=checkpoints[-1])

    corpus_cache = out_dir / f"v4_{family}_corpus_{n_docs}x{seq_len}_s{seed}.npz"
    corpus = load_or_build_wikitext_corpus(
        cache_path=corpus_cache, tokenizer=tokenizer, n_docs=n_docs, seq_len=seq_len, seed=seed
    )
    input_ids = corpus["input_ids"]
    d_train_docs = corpus["d_train_docs"]
    d_eval_docs = corpus["d_eval_docs"]

    bg_train_pairs = _sample_background_pairs(d_train_docs, seq_len, n_bg=n_bg, seed=seed + 11)
    bg_eval_pairs = _sample_background_pairs(d_eval_docs, seq_len, n_bg=n_bg, seed=seed + 22)

    rg_records = load_langgao_rg_neurons(LANGGAO_HF_DATASET) if family == "pythia160m" else None
    if rg_records is not None:
        _log(f"Loaded {len(rg_records)} pure RG neurons from {LANGGAO_HF_DATASET}")

    # -----------------------------------------------------------------------
    # Stage 1: Load t_final -> select neurons, harvest T_final, Ward K*,
    #          within-cluster tightness, Bogatyy bridge, E_tok baseline,
    #          causal upstream ablations, and P2 H(t_final) -> T_final.
    # -----------------------------------------------------------------------
    t_final_rev = checkpoints[-1]
    _log(f"[Stage 1] Loading t_final={t_final_rev}...")
    model = _load_model(model_id, t_final_rev, device)
    adapter = MLPAdapter.from_model(model)

    if family == "pythia160m":
        assert rg_records is not None
        moment_layers = sorted(set(int(r["layer"]) for r in (rg_records[:4] if smoke else rg_records)))
    else:
        moment_layers = list(spec["default_layers"])

    moments = _stream_moments_fp32(
        adapter, input_ids, d_train_docs, layers=moment_layers, batch_size=batch_size, device=device
    )
    neurons, rot_map = _select_v4_neurons(
        family=family, spec=spec, d_mlp=adapter.d_mlp, moments=moments,
        rg_records=rg_records, seed=seed, smoke=smoke,
    )
    active_layers = sorted(set(n.layer for n in neurons))
    _log(f"Selected {len(neurons)} neurons across layers {active_layers}")

    # Harvest T_final on D_train and D_eval
    final_train_pairs, final_train_vals = _harvest_top_k_for_split(
        adapter, input_ids, d_train_docs, neurons, rot_map, k_top, batch_size, device
    )
    final_eval_pairs, final_eval_vals = _harvest_top_k_for_split(
        adapter, input_ids, d_eval_docs, neurons, rot_map, k_top, batch_size, device
    )

    # Extract uncontextualized embed_tokens matrix (fp32 on CPU) for Bogatyy & P2 t=0% lexical baseline
    embed_weight_fp32 = model.get_input_embeddings().weight.detach().to(torch.float32).cpu().numpy()
    rng_bg = np.random.default_rng(seed + 99)
    rand_corpus_tok_ids = input_ids[
        rng_bg.integers(0, len(input_ids), size=512),
        rng_bg.integers(1, seq_len, size=512),
    ]

    # Capture h_in and a at bg_train and bg_eval for t_final
    bg_tr_final = _capture_h_and_a_at_pairs(adapter, input_ids, bg_train_pairs, active_layers, batch_size, device)
    bg_ev_final = _capture_h_and_a_at_pairs(adapter, input_ids, bg_eval_pairs, active_layers, batch_size, device)

    # Per-neuron geometry (h_perp, adaptive Ward K*, tightness, Bogatyy, causal I_marked, E_tok probe)
    ward_info: Dict[str, Dict[str, Any]] = {}
    tightness_info: Dict[str, Dict[str, float]] = {}
    bogatyy_info: Dict[str, Dict[str, float]] = {}
    causal_i_marked: Dict[str, Dict[str, float]] = {}
    p2_probe_to_final: Dict[str, Dict[str, float]] = {n.uid: {} for n in neurons}
    p2_neuron_to_final: Dict[str, Dict[str, float]] = {n.uid: {} for n in neurons}
    p2_emb_to_final: Dict[str, float] = {}
    final_snippets: Dict[str, List[Dict[str, Any]]] = {}

    y_tr_bin = np.concatenate([np.ones(k_top, dtype=np.int64), np.zeros(n_bg, dtype=np.int64)])
    y_ev_bin = np.concatenate([np.ones(k_top, dtype=np.int64), np.zeros(n_bg, dtype=np.int64)])

    # Batch capture h_in & a at all T_final_train and T_final_eval pairs
    flat_tr_pairs = final_train_pairs.reshape(-1, 2)
    flat_ev_pairs = final_eval_pairs.reshape(-1, 2)
    cap_tr_final = _capture_h_and_a_at_pairs(adapter, input_ids, flat_tr_pairs, active_layers, batch_size, device)
    cap_ev_final = _capture_h_and_a_at_pairs(adapter, input_ids, flat_ev_pairs, active_layers, batch_size, device)

    bg_tr_tok_ids = input_ids[bg_train_pairs[:, 0], bg_train_pairs[:, 1]]
    bg_ev_tok_ids = input_ids[bg_eval_pairs[:, 0], bg_eval_pairs[:, 1]]
    E_bg_tr = embed_weight_fp32[bg_tr_tok_ids]
    E_bg_ev = embed_weight_fp32[bg_ev_tok_ids]

    for n_idx, n_spec in enumerate(neurons):
        sl = slice(n_idx * k_top, (n_idx + 1) * k_top)
        h_tr = cap_tr_final[n_spec.layer]["h_in"][sl]
        h_ev = cap_ev_final[n_spec.layer]["h_in"][sl]
        a_ev_pos = _eval_neuron_act_from_a(cap_ev_final[n_spec.layer]["a"][sl], n_spec, rot_map)
        a_ev_neg = _eval_neuron_act_from_a(bg_ev_final[n_spec.layer]["a"], n_spec, rot_map)

        # Build W_basis for h_perp orthogonalization
        if not n_spec.is_rotated:
            w_obj = adapter.extract_neuron_weights_fp32(n_spec.layer, n_spec.neuron, fold_pre_ln=True)
            W_basis = w_obj.w_in if w_obj.arch == "gelu_bias" else np.stack([w_obj.w_g, w_obj.w_u], axis=0)
        else:
            # Rotated virtual neuron: project out linear combination of layer weights if GELU, else top-1 SVD of weighted rows
            w_layer = adapter._extract_layer_weights_fp32_torch(n_spec.layer, fold_pre_ln=True)
            r_t = torch.as_tensor(rot_map[n_spec.layer][n_spec.neuron], dtype=torch.float32, device=device)
            if adapter.arch == "gelu_bias":
                W_basis = torch.matmul(r_t, w_layer["W_in"]).cpu().numpy()
            else:
                wg = torch.matmul(r_t, w_layer["W_g"]).cpu().numpy()
                wu = torch.matmul(r_t, w_layer["W_u"]).cpu().numpy()
                W_basis = np.stack([wg, wu], axis=0)

        h_perp_tr = orthogonalize_residuals(h_tr, W_basis)
        h_perp_ev = orthogonalize_residuals(h_ev, W_basis)

        w_sel = adaptive_ward_select_k(h_perp_tr, h_perp_ev, k_max=6, min_cluster_size=4)
        k_star = int(w_sel["k_star"])

        # For 2-mode split metrics (b_real, d_old, Bogatyy bridge), use K* labels if K*>=2, else K=2 Ward split
        if k_star >= 2:
            lbl_tr_2 = w_sel["labels_clu"]
            lbl_ev_2 = w_sel["labels_ev"]
        else:
            lbl_tr_2, cent_2 = ward_cluster_fit(h_perp_tr, n_clusters=2, normalize=True)
            from studies.clean_neuron_evolution.lib.ward_geometry import assign_nearest_centroid
            lbl_ev_2 = assign_nearest_centroid(h_perp_ev, cent_2, normalize=True)

        ward_info[n_spec.uid] = {
            "k_star": k_star,
            "best_sil_oos": float(w_sel["best_sil_oos"]),
            "best_ari_oos": float(w_sel["best_ari_oos"]),
            "labels_clu": w_sel["labels_clu"],
            "labels_ev": w_sel["labels_ev"],
            "labels_clu_2": lbl_tr_2,
            "labels_ev_2": lbl_ev_2,
        }

        tightness_info[n_spec.uid] = compute_within_cluster_cosine_tightness(
            h_perp_ev, labels=w_sel["labels_ev"]
        )

        # Bogatyy static co-occurrence bridge for K* >= 2 and all Lang Gao RG neurons
        if k_star >= 2 or n_spec.panel == "langgao_rg":
            ev_tids = input_ids[final_eval_pairs[n_idx, :, 0], final_eval_pairs[n_idx, :, 1]]
            ma_ids = ev_tids[lbl_ev_2 == 0]
            mb_ids = ev_tids[lbl_ev_2 == 1]
            if ma_ids.size > 0 and mb_ids.size > 0:
                bogatyy_info[n_spec.uid] = compute_bogatyy_static_bridge(
                    embed_weight_fp32, ma_ids, mb_ids, rand_corpus_tok_ids
                )

        # P2 at t_final: H(t_final) -> T_final and a_j(t_final) -> T_final
        X_tr_f = np.concatenate([h_tr, bg_tr_final[n_spec.layer]["h_in"]], axis=0)
        X_ev_f = np.concatenate([h_ev, bg_ev_final[n_spec.layer]["h_in"]], axis=0)
        res_f = fit_eval_ridge_probe_auroc(X_tr_f, y_tr_bin, X_ev_f, y_ev_bin)
        p2_probe_to_final[n_spec.uid][t_final_rev] = float(res_f["auroc"])
        p2_neuron_to_final[n_spec.uid][t_final_rev] = compute_auroc_fp64(
            y_ev_bin, np.concatenate([a_ev_pos, a_ev_neg])
        )

        # P2 t=0% uncontextualized embed_tokens lexical baseline -> T_final
        tr_tids = input_ids[final_train_pairs[n_idx, :, 0], final_train_pairs[n_idx, :, 1]]
        ev_tids = input_ids[final_eval_pairs[n_idx, :, 0], final_eval_pairs[n_idx, :, 1]]
        E_tr = np.concatenate([embed_weight_fp32[tr_tids], E_bg_tr], axis=0)
        E_ev = np.concatenate([embed_weight_fp32[ev_tids], E_bg_ev], axis=0)
        p2_emb_to_final[n_spec.uid] = float(
            fit_eval_ridge_probe_auroc(E_tr, y_tr_bin, E_ev, y_ev_bin)["auroc"]
        )

        # Top-8 raw activating text snippets at t_final (from D_train)
        final_snippets[n_spec.uid] = [
            _format_snippet(
                tokenizer,
                input_ids[int(final_train_pairs[n_idx, j, 0])],
                int(final_train_pairs[n_idx, j, 1]),
                float(final_train_vals[n_idx, j]),
                int(final_train_pairs[n_idx, j, 0]),
            )
            for j in range(min(8, k_top))
        ]

        # Causal upstream driver ablation at t_final for real neurons with layer >= 1 and (K* >= 2 or RG)
        if (not n_spec.is_rotated) and n_spec.layer >= 1 and (k_star >= 2 or n_spec.panel == "langgao_rg"):
            c0 = np.nonzero(lbl_tr_2 == 0)[0][:n_tok_causal]
            c1 = np.nonzero(lbl_tr_2 == 1)[0][:n_tok_causal]
            g0 = np.nonzero(lbl_ev_2 == 0)[0][:n_tok_causal]
            g1 = np.nonzero(lbl_ev_2 == 1)[0][:n_tok_causal]
            if c0.size >= 2 and c1.size >= 2 and g0.size >= 2 and g1.size >= 2:
                drv0 = _find_upstream_drivers_autograd_fp32(
                    adapter, input_ids, n_spec.layer, n_spec.neuron, n_spec.sign,
                    final_train_pairs[n_idx, c0], k_drivers, device,
                )
                drv1 = _find_upstream_drivers_autograd_fp32(
                    adapter, input_ids, n_spec.layer, n_spec.neuron, n_spec.sign,
                    final_train_pairs[n_idx, c1], k_drivers, device,
                )
                ac01, aa01 = _measure_upstream_ablation_fp32(
                    adapter, input_ids, n_spec.layer - 1, n_spec.layer, n_spec.neuron,
                    drv0, final_eval_pairs[n_idx, g1], device,
                )
                ac10, aa10 = _measure_upstream_ablation_fp32(
                    adapter, input_ids, n_spec.layer - 1, n_spec.layer, n_spec.neuron,
                    drv1, final_eval_pairs[n_idx, g0], device,
                )
                causal_i_marked[n_spec.uid] = {
                    "i_marked_0_to_1": bounded_i_marked(ac01, aa01, sign=float(n_spec.sign)),
                    "i_marked_1_to_0": bounded_i_marked(ac10, aa10, sign=float(n_spec.sign)),
                }

    # Trajectories of activations on T_final_train and T_final_eval across all T checkpoints
    T_ckpts = len(checkpoints)
    traj_tr = np.zeros((T_ckpts, len(neurons), k_top), dtype=np.float32)
    traj_ev = np.zeros((T_ckpts, len(neurons), k_top), dtype=np.float32)
    for n_idx, n_spec in enumerate(neurons):
        sl = slice(n_idx * k_top, (n_idx + 1) * k_top)
        traj_tr[-1, n_idx] = _eval_neuron_act_from_a(cap_tr_final[n_spec.layer]["a"][sl], n_spec, rot_map)
        traj_ev[-1, n_idx] = _eval_neuron_act_from_a(cap_ev_final[n_spec.layer]["a"][sl], n_spec, rot_map)

    # Free t_final
    del model, adapter, cap_tr_final, cap_ev_final, bg_tr_final, bg_ev_final
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if not is_160m:
        _cleanup_hf_model_cache(model_id)

    # -----------------------------------------------------------------------
    # Stage 2: Iterate early checkpoints -> P2 H(t) -> T_final, trajectories,
    #          and Two-Sided Harvest T_early at early_indices.
    # -----------------------------------------------------------------------
    early_harvest: Dict[str, Dict[str, Any]] = {}
    early_snippets: Dict[str, Dict[str, List[Dict[str, Any]]]] = {n.uid: {} for n in neurons}
    # Store activations at t_early on (T_early union T_final) for Spearman
    early_union_acts: Dict[str, Dict[str, np.ndarray]] = {}

    for ckpt_idx in range(T_ckpts - 1):
        rev = checkpoints[ckpt_idx]
        _log(f"[Stage 2] Loading checkpoint {ckpt_idx + 1}/{T_ckpts}: {rev}...")
        model = _load_model(model_id, rev, device)
        adapter = MLPAdapter.from_model(model)

        bg_tr_c = _capture_h_and_a_at_pairs(adapter, input_ids, bg_train_pairs, active_layers, batch_size, device)
        bg_ev_c = _capture_h_and_a_at_pairs(adapter, input_ids, bg_eval_pairs, active_layers, batch_size, device)
        cap_tr_c = _capture_h_and_a_at_pairs(adapter, input_ids, flat_tr_pairs, active_layers, batch_size, device)
        cap_ev_c = _capture_h_and_a_at_pairs(adapter, input_ids, flat_ev_pairs, active_layers, batch_size, device)

        for n_idx, n_spec in enumerate(neurons):
            sl = slice(n_idx * k_top, (n_idx + 1) * k_top)
            h_tr = cap_tr_c[n_spec.layer]["h_in"][sl]
            h_ev = cap_ev_c[n_spec.layer]["h_in"][sl]
            a_tr_pos = _eval_neuron_act_from_a(cap_tr_c[n_spec.layer]["a"][sl], n_spec, rot_map)
            a_ev_pos = _eval_neuron_act_from_a(cap_ev_c[n_spec.layer]["a"][sl], n_spec, rot_map)
            a_ev_neg = _eval_neuron_act_from_a(bg_ev_c[n_spec.layer]["a"], n_spec, rot_map)

            traj_tr[ckpt_idx, n_idx] = a_tr_pos
            traj_ev[ckpt_idx, n_idx] = a_ev_pos

            X_tr_c = np.concatenate([h_tr, bg_tr_c[n_spec.layer]["h_in"]], axis=0)
            X_ev_c = np.concatenate([h_ev, bg_ev_c[n_spec.layer]["h_in"]], axis=0)
            res_c = fit_eval_ridge_probe_auroc(X_tr_c, y_tr_bin, X_ev_c, y_ev_bin)
            p2_probe_to_final[n_spec.uid][rev] = float(res_c["auroc"])
            p2_neuron_to_final[n_spec.uid][rev] = compute_auroc_fp64(
                y_ev_bin, np.concatenate([a_ev_pos, a_ev_neg])
            )

        # Two-sided harvest at designated early checkpoints
        if ckpt_idx in early_indices:
            _log(f"  Harvesting T_early at {rev}...")
            e_tr_pairs, e_tr_vals = _harvest_top_k_for_split(
                adapter, input_ids, d_train_docs, neurons, rot_map, k_top, batch_size, device
            )
            e_ev_pairs, e_ev_vals = _harvest_top_k_for_split(
                adapter, input_ids, d_eval_docs, neurons, rot_map, k_top, batch_size, device
            )
            early_harvest[rev] = {
                "train_pairs": e_tr_pairs,
                "eval_pairs": e_ev_pairs,
            }
            early_union_acts[rev] = {}

            # Build union pairs per neuron and capture activations at rev
            for n_idx, n_spec in enumerate(neurons):
                early_snippets[n_spec.uid][rev] = [
                    _format_snippet(
                        tokenizer,
                        input_ids[int(e_tr_pairs[n_idx, j, 0])],
                        int(e_tr_pairs[n_idx, j, 1]),
                        float(e_tr_vals[n_idx, j]),
                        int(e_tr_pairs[n_idx, j, 0]),
                    )
                    for j in range(min(8, k_top))
                ]
                # Deduplicated union of early_train_pairs and final_train_pairs
                u_list: List[Tuple[int, int]] = []
                seen_u: Set[Tuple[int, int]] = set()
                for arr in (e_tr_pairs[n_idx], final_train_pairs[n_idx]):
                    for d_i, p_i in arr.tolist():
                        key = (int(d_i), int(p_i))
                        if key not in seen_u:
                            seen_u.add(key)
                            u_list.append(key)
                u_pairs = np.asarray(u_list, dtype=np.int64)
                cap_u = _capture_h_and_a_at_pairs(
                    adapter, input_ids, u_pairs, [n_spec.layer], batch_size, device
                )
                early_union_acts[rev][n_spec.uid] = {
                    "union_pairs": u_pairs,
                    "early_vals": _eval_neuron_act_from_a(cap_u[n_spec.layer]["a"], n_spec, rot_map),
                }

        del model, adapter, cap_tr_c, cap_ev_c, bg_tr_c, bg_ev_c
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if not is_160m:
            _cleanup_hf_model_cache(model_id)

    # -----------------------------------------------------------------------
    # Stage 3: Quick t_final pass on T_early pairs for:
    #   (a) Symmetric reverse P2 probe H(t_final) -> T_early vs a_j(t_final) -> T_early
    #   (b) Early->Late union Spearman correlation at t_final
    # -----------------------------------------------------------------------
    _log(f"[Stage 3] Reloading t_final={t_final_rev} for symmetric reverse probe & union Spearman...")
    model = _load_model(model_id, t_final_rev, device)
    adapter = MLPAdapter.from_model(model)

    bg_tr_final = _capture_h_and_a_at_pairs(adapter, input_ids, bg_train_pairs, active_layers, batch_size, device)
    bg_ev_final = _capture_h_and_a_at_pairs(adapter, input_ids, bg_eval_pairs, active_layers, batch_size, device)

    p2_reverse_probe: Dict[str, Dict[str, float]] = {n.uid: {} for n in neurons}
    p2_reverse_neuron: Dict[str, Dict[str, float]] = {n.uid: {} for n in neurons}
    two_sided_metrics: Dict[str, Dict[str, Dict[str, float]]] = {n.uid: {} for n in neurons}

    for rev, eh in early_harvest.items():
        flat_etr = eh["train_pairs"].reshape(-1, 2)
        flat_eev = eh["eval_pairs"].reshape(-1, 2)
        cap_etr = _capture_h_and_a_at_pairs(adapter, input_ids, flat_etr, active_layers, batch_size, device)
        cap_eev = _capture_h_and_a_at_pairs(adapter, input_ids, flat_eev, active_layers, batch_size, device)

        for n_idx, n_spec in enumerate(neurons):
            sl = slice(n_idx * k_top, (n_idx + 1) * k_top)
            h_tr = cap_etr[n_spec.layer]["h_in"][sl]
            h_ev = cap_eev[n_spec.layer]["h_in"][sl]
            a_ev_pos = _eval_neuron_act_from_a(cap_eev[n_spec.layer]["a"][sl], n_spec, rot_map)
            a_ev_neg = _eval_neuron_act_from_a(bg_ev_final[n_spec.layer]["a"], n_spec, rot_map)

            X_tr_r = np.concatenate([h_tr, bg_tr_final[n_spec.layer]["h_in"]], axis=0)
            X_ev_r = np.concatenate([h_ev, bg_ev_final[n_spec.layer]["h_in"]], axis=0)
            res_r = fit_eval_ridge_probe_auroc(X_tr_r, y_tr_bin, X_ev_r, y_ev_bin)
            p2_reverse_probe[n_spec.uid][rev] = float(res_r["auroc"])
            p2_reverse_neuron[n_spec.uid][rev] = compute_auroc_fp64(
                y_ev_bin, np.concatenate([a_ev_pos, a_ev_neg])
            )

            # Union Spearman at t_final
            u_rec = early_union_acts[rev][n_spec.uid]
            cap_uf = _capture_h_and_a_at_pairs(
                adapter, input_ids, u_rec["union_pairs"], [n_spec.layer], batch_size, device
            )
            final_u_vals = _eval_neuron_act_from_a(cap_uf[n_spec.layer]["a"], n_spec, rot_map)
            two_sided_metrics[n_spec.uid][rev] = compute_two_sided_overlap_and_spearman(
                eh["train_pairs"][n_idx],
                final_train_pairs[n_idx],
                u_rec["early_vals"],
                final_u_vals,
            )

    del model, adapter, bg_tr_final, bg_ev_final
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if not is_160m:
        _cleanup_hf_model_cache(model_id)

    # -----------------------------------------------------------------------
    # Stage 4: Compute Birth/Twin Deltas, d_old, Build Gallery & Summary JSONs
    # -----------------------------------------------------------------------
    gallery_entries: List[Dict[str, Any]] = []
    birth_info: Dict[str, Dict[str, Any]] = {}
    d_old_by_uid: Dict[str, float] = {}

    for n_idx, n_spec in enumerate(neurons):
        w_i = ward_info[n_spec.uid]
        ev_tids = input_ids[final_eval_pairs[n_idx, :, 0], final_eval_pairs[n_idx, :, 1]]
        b_res = compute_birth_and_dt_twin_delta(
            y_train=traj_tr[:, n_idx, :],
            y_eval=traj_ev[:, n_idx, :],
            labels_train=w_i["labels_clu_2"],
            labels_eval=w_i["labels_ev_2"],
            eval_tok_ids=ev_tids.tolist(),
            n_twin_draws=n_twin_draws,
            seed=seed + 1000 + n_idx,
        )
        birth_info[n_spec.uid] = b_res

        d_old_val: Optional[float] = None
        if n_spec.uid in causal_i_marked and b_res["older_mode"] in (0, 1):
            i01 = causal_i_marked[n_spec.uid]["i_marked_0_to_1"]
            i10 = causal_i_marked[n_spec.uid]["i_marked_1_to_0"]
            d_old_val = float((i01 - i10) if b_res["older_mode"] == 0 else (i10 - i01))
            d_old_by_uid[n_spec.uid] = d_old_val

        gallery_entries.append({
            "uid": n_spec.uid,
            "panel": n_spec.panel,
            "layer": n_spec.layer,
            "neuron": n_spec.neuron,
            "sign": n_spec.sign,
            "is_rotated": n_spec.is_rotated,
            "kurtosis": n_spec.kurtosis,
            "langgao_label": n_spec.langgao_label,
            "langgao_description": n_spec.langgao_description,
            "k_star": w_i["k_star"],
            "best_sil_oos": w_i["best_sil_oos"],
            "best_ari_oos": w_i["best_ari_oos"],
            "h_perp_tightness": tightness_info[n_spec.uid],
            "bogatyy_static_bridge": bogatyy_info.get(n_spec.uid),
            "birth_metrics": b_res,
            "causal_upstream": {
                **(causal_i_marked.get(n_spec.uid, {})),
                "d_old": d_old_val,
            },
            "two_sided_early_to_final": two_sided_metrics[n_spec.uid],
            "p2_h_align": {
                "auroc_emb_to_final": p2_emb_to_final[n_spec.uid],
                "auroc_probe_to_final_by_ckpt": p2_probe_to_final[n_spec.uid],
                "auroc_neuron_to_final_by_ckpt": p2_neuron_to_final[n_spec.uid],
                "reverse_auroc_probe_final_to_early": p2_reverse_probe[n_spec.uid],
                "reverse_auroc_neuron_final_to_early": p2_reverse_neuron[n_spec.uid],
            },
            "snippets_t_early": early_snippets[n_spec.uid],
            "snippets_t_final": final_snippets[n_spec.uid],
        })

    # Aggregate summaries
    def _summarize_cohort(cohort_neurons: Sequence[NeuronSpec], tag: str) -> Dict[str, Any]:
        uids = [n.uid for n in cohort_neurons]
        k2_uids = [u for u in uids if ward_info[u]["k_star"] >= 2]
        return {
            "n_total": len(uids),
            "n_k_ge_2": len(k2_uids),
            "frac_k_ge_2": float(len(k2_uids) / len(uids)) if uids else 0.0,
            "k_star_mean": float(np.mean([ward_info[u]["k_star"] for u in uids])) if uids else 0.0,
            "h_perp_overall_cos_ci": bootstrap_mean_ci(
                [tightness_info[u]["overall_mean_cos"] for u in uids], seed=seed + 1
            ),
            "h_perp_within_cluster_cos_ci": bootstrap_mean_ci(
                [tightness_info[u]["within_cluster_mean_cos"] for u in uids], seed=seed + 2
            ),
            "bogatyy_bridge_delta_ci": bootstrap_mean_ci(
                [bogatyy_info[u]["bridge_delta"] for u in uids if u in bogatyy_info], seed=seed + 3
            ),
            "bogatyy_bridge_cos_ci": bootstrap_mean_ci(
                [bogatyy_info[u]["bridge_cos"] for u in uids if u in bogatyy_info], seed=seed + 4
            ),
            "all_b_score_ci": bootstrap_mean_ci(
                [birth_info[u]["b_score"] for u in uids if birth_info[u]["valid_split"]], seed=seed + 5
            ),
            "all_d_old_ci": bootstrap_mean_ci(
                [d_old_by_uid[u] for u in uids if u in d_old_by_uid], seed=seed + 6
            ),
            "all_delta_birth_dt_log_ci": bootstrap_mean_ci(
                [birth_info[u]["delta_birth_dt_log"] for u in uids if birth_info[u]["valid_split"]], seed=seed + 7
            ),
            "restricted_k_ge_2": {
                "b_real_ci": bootstrap_mean_ci(
                    [birth_info[u]["b_score"] for u in k2_uids if birth_info[u]["valid_split"]], seed=seed + 8
                ),
                "d_old_ci": bootstrap_mean_ci(
                    [d_old_by_uid[u] for u in k2_uids if u in d_old_by_uid], seed=seed + 9
                ),
                "delta_birth_dt_log_ci": bootstrap_mean_ci(
                    [birth_info[u]["delta_birth_dt_log"] for u in k2_uids if birth_info[u]["valid_split"]], seed=seed + 10
                ),
            },
            "two_sided_by_early_ckpt": {
                rev: {
                    "jaccard_ci": bootstrap_mean_ci(
                        [two_sided_metrics[u][rev]["jaccard"] for u in uids], seed=seed + 11
                    ),
                    "union_spearman_ci": bootstrap_mean_ci(
                        [two_sided_metrics[u][rev]["union_spearman"] for u in uids], seed=seed + 12
                    ),
                }
                for rev in early_harvest
            },
            "p2_h_align": {
                "auroc_emb_to_final_ci": bootstrap_mean_ci(
                    [p2_emb_to_final[u] for u in uids], seed=seed + 13
                ),
                "by_ckpt": {
                    rev: {
                        "auroc_probe_ci": bootstrap_mean_ci(
                            [p2_probe_to_final[u][rev] for u in uids], seed=seed + 14
                        ),
                        "auroc_neuron_ci": bootstrap_mean_ci(
                            [p2_neuron_to_final[u][rev] for u in uids], seed=seed + 15
                        ),
                        "probe_minus_neuron_ci": bootstrap_mean_ci(
                            [p2_probe_to_final[u][rev] - p2_neuron_to_final[u][rev] for u in uids], seed=seed + 16
                        ),
                    }
                    for rev in checkpoints
                },
                "symmetric_reverse_final_to_early": {
                    rev: {
                        "auroc_probe_ci": bootstrap_mean_ci(
                            [p2_reverse_probe[u][rev] for u in uids], seed=seed + 17
                        ),
                        "auroc_neuron_ci": bootstrap_mean_ci(
                            [p2_reverse_neuron[u][rev] for u in uids], seed=seed + 18
                        ),
                        "probe_minus_neuron_ci": bootstrap_mean_ci(
                            [p2_reverse_probe[u][rev] - p2_reverse_neuron[u][rev] for u in uids], seed=seed + 19
                        ),
                    }
                    for rev in early_harvest
                },
            },
        }

    real_neurons = [n for n in neurons if not n.is_rotated]
    rot_neurons = [n for n in neurons if n.is_rotated]
    rg_neurons = [n for n in neurons if n.panel == "langgao_rg"]
    rare_neurons = [n for n in neurons if n.panel == "rare_tail"]

    summary: Dict[str, Any] = {
        "schema_version": "v4_forensic_and_halign",
        "family": family,
        "model_id": model_id,
        "smoke": bool(smoke),
        "seed": int(seed),
        "checkpoints": checkpoints,
        "ckpt_pcts": spec["ckpt_pcts"],
        "early_harvest_revisions": list(early_harvest.keys()),
        "corpus": {"dataset": "Salesforce/wikitext", "config": "wikitext-103-raw-v1", "n_docs": n_docs, "seq_len": seq_len},
        "cohorts": {
            "real_all": _summarize_cohort(real_neurons, "real_all"),
            "rotated": _summarize_cohort(rot_neurons, "rotated"),
            "rare_tail": _summarize_cohort(rare_neurons, "rare_tail"),
        },
    }
    if rg_neurons:
        summary["cohorts"]["langgao_rg"] = _summarize_cohort(rg_neurons, "langgao_rg")

    summary_path = out_dir / f"v4_{family}_summary.json"
    gallery_path = out_dir / f"v4_{family}_gallery.json"
    atomic_write_json(summary_path, summary)
    atomic_write_json(gallery_path, {
        "family": family,
        "model_id": model_id,
        "checkpoints": checkpoints,
        "early_harvest_revisions": list(early_harvest.keys()),
        "neurons": gallery_entries,
    })
    _log(f"Wrote summary -> {summary_path}")
    _log(f"Wrote gallery -> {gallery_path}")
    return summary_path, gallery_path


def main() -> None:
    parser = argparse.ArgumentParser(description="V4 Forensic Gallery + Alignment-Free H_ALIGN Runner")
    parser.add_argument("--family", required=True, choices=["pythia160m", "pythia6.9b", "olmo3-7b"])
    parser.add_argument("--out_dir", default="results/v4")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    run_v4(
        family=args.family,
        out_dir=Path(args.out_dir),
        smoke=bool(args.smoke),
        seed=int(args.seed),
        batch_size_override=args.batch_size,
        device_str=args.device,
    )


if __name__ == "__main__":
    main()
