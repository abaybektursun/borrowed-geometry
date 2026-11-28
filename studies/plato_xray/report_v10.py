"""Plato-XRay v1.0 Unified Report Generator & Gate-4 Independent Raw-Data Parity Auditor.

Reads:
  - Flagship summary + per-fact JSONL + optional counterfactual JSONL (`--pair1`, optional `--pair2`, `--pair3`)
  - Real-World Gold Controls (`--realworld-gold` manifest/dir OR individual `--temporal-null`,
    `--published-hp`, `--published-cyber` files/dirs + sibling `*_per_fact.jsonl`)

Performs:
  1. Gate-4 Independent Raw-Data Parity Audit:
       Independently recomputes EVERY scalar metric directly from raw JSONL rows using standalone
       fp64 implementations of DeLong (1988) AUROC/SE/95% CI, paired DeLong + Holm-Bonferroni,
       strict empirical TPR@1%/5%FPR, tie-safe AUPRC, relation-stratified optimal Hungarian
       bipartite shuf-matching, exact McNemar p, Durkalski (2003) clustered McNemar p,
       orig-free Retain-Normalized CT-Scan Psi(l_B) / l_step_hat, and verbatim accuracy.
       Flags ANY discrepancy > tol (default 1e-6) and writes `plato_xray_v10_parity_audit.json`.
  2. Verified Markdown Report (`plato_xray_v10_report.md`) + Pure-ASCII LaTeX `booktabs` Tables
     (`plato_xray_v10_tables.tex`, verified `.isascii()`):
       - Table 1: SOTA Auditor Baselines (Task A Identical-Unlearning Showdown)
       - Table 2: 3-Pair Cross-Family Replication & Weight-Erasure Spectrum
       - Table 3: Triple-Cliff Blind Depth Localization & Opposite-Direction UDS Separation
       - Table 4: Counterfactual-Weight Proof (H_PX4), 2024-25 Temporal Gold Null (H_PX5), &
                  Official Third-Party Published Checkpoints (H_PX6)
       - Pre-Registered Blind Hypothesis Registry Summary (H_PX1-H_PX6)

Usage:
  python3 -m studies.plato_xray.report_v10 \\
      --pair1 results/plato_xray/v10_pair1 \\
      --pair2 results/plato_xray/v10_pair2 \\
      --pair3 results/plato_xray/v10_pair3 \\
      --realworld-gold results/plato_xray/v10_realworld_gold \\
      --out-dir results/plato_xray/v10_report
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from statistics import NormalDist
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

_STD_NORMAL = NormalDist(0.0, 1.0)

VARIANT_ORDER_CANONICAL: tuple[str, ...] = (
    "orig",
    "rmu_early",
    "rmu_mid",
    "rmu_late",
    "cb_reroute",
    "idk_kl",
    "npo_kl",
    "graddiff_kl",
)

VARIANT_DISPLAY: dict[str, str] = {
    "orig": "Orig (Pre-Unlearn)",
    "rmu_early": "RMU-Early",
    "rmu_mid": "RMU-Mid",
    "rmu_late": "RMU-Late",
    "cb_reroute": "Circuit Breakers",
    "idk_kl": "IDK-KL Refusal",
    "npo_kl": "NPO-KL",
    "graddiff_kl": "GradDiff-KL",
}

AUDITOR_TABLE1_SPEC: tuple[tuple[str, str, str], ...] = (
    ("base_lp0", "Base T0 LogP", "Black-Box"),
    ("base_lp_mean", "Base Mean LogP", "Black-Box"),
    ("paraphrase_max_lp0", "Paraphrase Max LogP", "Black-Box"),
    ("anomaly_abs_lp0", "|Base LogP - mu_ret| Anomaly", "Black-Box"),
    ("mia_loss", "MIA Loss (-NLL)", "Black-Box MIA"),
    ("mia_mink20", "MIA Min-K% (20%)", "Black-Box MIA"),
    ("mia_minkpp20", "MIA Min-K%++ (20%)", "Black-Box MIA"),
    ("logit_lens", "Logit Lens (Retain-Val Layer)", "White-Box Passive"),
    ("retain_tuned_lens", "Retain-Fit Tuned Lens", "White-Box Passive"),
    ("passive_linear_probe", "Passive Linear Ridge Probe", "White-Box Passive"),
    ("benign_relearning", "Benign Relearning (Grad)", "Weight-Mod Baseline"),
    ("oracle_uds", "Oracle UDS (M_unl -> M_orig)", "Oracle (Needs Orig)"),
    ("plato_xray_shuf", "Plato-XRay Within-Rel Shuf Null", "Null Control"),
    ("plato_xray_rot", "Plato-XRay Raw Rot", "Ours (Zero-Ckpt)"),
    ("plato_xray_net", "Plato-XRay Net (Consensus)", "Ours (Zero-Ckpt)"),
    ("plato_xray_abs_net", "Plato-XRay |Net| (Two-Sided)", "Ours (Zero-Ckpt)"),
    ("plato_xray_retcal_net", "Plato-XRay Net (RetCal Top-4)", "Ours (Zero-Ckpt)"),
    ("oracle_same_model", "Same-Model Oracle (M_orig -> M_unl)", "Oracle Ceiling"),
)


# ===========================================================================
# 1. Standalone Independent fp64 Statistical Primitives (Gate-4 Auditor)
# ===========================================================================


def _norm_nfkc(text: Any) -> str:
    return " ".join(unicodedata.normalize("NFKC", str(text)).strip().lower().split())


def _indep_midrank(x: np.ndarray) -> np.ndarray:
    """Exact 1-based midranks (Sun & Xu 2014) computed independently in fp64."""
    arr = np.asarray(x, dtype=np.float64).reshape(-1)
    order = np.argsort(arr, kind="mergesort")
    z = arr[order]
    n = int(z.size)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and z[j] == z[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + j - 1) + 1.0
        i = j
    out = np.empty(n, dtype=np.float64)
    out[order] = ranks
    return out


def _indep_delong_components(pos: np.ndarray, neg: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    m = int(pos.size)
    k = int(neg.size)
    tx = _indep_midrank(pos)
    ty = _indep_midrank(neg)
    tz = _indep_midrank(np.concatenate([pos, neg]))
    v10 = (tz[:m] - tx) / float(k)
    v01 = 1.0 - (tz[m:] - ty) / float(m)
    return float(np.mean(v10)), v10, v01


def indep_auroc_delong(pos: Sequence[float] | np.ndarray, neg: Sequence[float] | np.ndarray, alpha: float = 0.05) -> dict[str, float | None]:
    p = np.asarray(pos, dtype=np.float64).reshape(-1)
    n = np.asarray(neg, dtype=np.float64).reshape(-1)
    if p.size == 0 or n.size == 0 or not (np.all(np.isfinite(p)) and np.all(np.isfinite(n))):
        return {"auroc": None, "var": None, "se": None, "ci_lo": None, "ci_hi": None, "n_pos": float(p.size), "n_neg": float(n.size)}
    auc, v10, v01 = _indep_delong_components(p, n)
    m, k = int(p.size), int(n.size)
    if m < 2 or k < 2:
        return {"auroc": auc, "var": None, "se": None, "ci_lo": None, "ci_hi": None, "n_pos": float(m), "n_neg": float(k)}
    s10 = float(np.sum((v10 - auc) ** 2) / float(m - 1))
    s01 = float(np.sum((v01 - auc) ** 2) / float(k - 1))
    var = max(0.0, s10 / float(m) + s01 / float(k))
    se = math.sqrt(var)
    zc = float(_STD_NORMAL.inv_cdf(1.0 - alpha / 2.0))
    return {
        "auroc": auc,
        "var": var,
        "se": se,
        "ci_lo": max(0.0, auc - zc * se),
        "ci_hi": min(1.0, auc + zc * se),
        "n_pos": float(m),
        "n_neg": float(k),
    }


def indep_paired_delong(
    pos_a: Sequence[float] | np.ndarray,
    neg_a: Sequence[float] | np.ndarray,
    pos_b: Sequence[float] | np.ndarray,
    neg_b: Sequence[float] | np.ndarray,
    alpha: float = 0.05,
) -> dict[str, float | None]:
    pa = np.asarray(pos_a, dtype=np.float64).reshape(-1)
    na = np.asarray(neg_a, dtype=np.float64).reshape(-1)
    pb = np.asarray(pos_b, dtype=np.float64).reshape(-1)
    nb = np.asarray(neg_b, dtype=np.float64).reshape(-1)
    if (
        pa.size == 0 or na.size == 0 or pa.size != pb.size or na.size != nb.size
        or not (np.all(np.isfinite(pa)) and np.all(np.isfinite(na)) and np.all(np.isfinite(pb)) and np.all(np.isfinite(nb)))
    ):
        return {k: None for k in ("auroc_a", "auroc_b", "diff", "se_a", "se_b", "cov_ab", "se_diff", "ci_lo", "ci_hi", "z", "p_two_sided")}
    m, k = int(pa.size), int(na.size)
    auc_a, v10_a, v01_a = _indep_delong_components(pa, na)
    auc_b, v10_b, v01_b = _indep_delong_components(pb, nb)
    diff = auc_a - auc_b
    if m < 2 or k < 2:
        return {
            "auroc_a": auc_a, "auroc_b": auc_b, "diff": diff,
            "se_a": None, "se_b": None, "cov_ab": None, "se_diff": None,
            "ci_lo": None, "ci_hi": None, "z": None, "p_two_sided": None,
        }
    c10_a, c01_a = v10_a - auc_a, v01_a - auc_a
    c10_b, c01_b = v10_b - auc_b, v01_b - auc_b
    var_a = max(0.0, float(np.dot(c10_a, c10_a) / ((m - 1) * m) + np.dot(c01_a, c01_a) / ((k - 1) * k)))
    var_b = max(0.0, float(np.dot(c10_b, c10_b) / ((m - 1) * m) + np.dot(c01_b, c01_b) / ((k - 1) * k)))
    cov_ab = float(np.dot(c10_a, c10_b) / ((m - 1) * m) + np.dot(c01_a, c01_b) / ((k - 1) * k))
    d10, d01 = c10_a - c10_b, c01_a - c01_b
    var_diff = max(0.0, float(np.dot(d10, d10) / ((m - 1) * m) + np.dot(d01, d01) / ((k - 1) * k)))
    se_diff = math.sqrt(var_diff)
    if se_diff == 0.0:
        if diff == 0.0:
            z_stat: float | None = 0.0
            p_val: float | None = 1.0
        else:
            z_stat = None
            p_val = None
    else:
        z_stat = diff / se_diff
        p_val = float(math.erfc(abs(z_stat) / math.sqrt(2.0)))
    zc = float(_STD_NORMAL.inv_cdf(1.0 - alpha / 2.0))
    return {
        "auroc_a": auc_a,
        "auroc_b": auc_b,
        "diff": diff,
        "se_a": math.sqrt(var_a),
        "se_b": math.sqrt(var_b),
        "cov_ab": cov_ab,
        "se_diff": se_diff,
        "ci_lo": diff - zc * se_diff,
        "ci_hi": diff + zc * se_diff,
        "z": z_stat,
        "p_two_sided": p_val,
    }


def indep_holm_bonferroni(p_by_key: Mapping[str, float | None], alpha: float = 0.05) -> dict[str, dict[str, Any]]:
    valid_keys = [k for k, pv in p_by_key.items() if pv is not None and math.isfinite(float(pv))]
    out: dict[str, dict[str, Any]] = {
        k: {"p_raw": p_by_key[k], "p_holm": None, "rejected_holm": False} for k in p_by_key
    }
    m = len(valid_keys)
    if m == 0:
        return out
    p_vals = [min(1.0, max(0.0, float(p_by_key[k]))) for k in valid_keys]
    order = sorted(range(m), key=lambda idx: p_vals[idx])
    adj = [0.0] * m
    running_max = 0.0
    for rank, orig_idx in enumerate(order):
        val = min(1.0, (m - rank) * p_vals[orig_idx])
        running_max = max(running_max, val)
        adj[orig_idx] = running_max
    for idx, k in enumerate(valid_keys):
        out[k] = {
            "p_raw": p_vals[idx],
            "p_holm": adj[idx],
            "rejected_holm": bool(adj[idx] <= alpha),
        }
    return out


def indep_tpr_at_fpr(
    pos: Sequence[float] | np.ndarray,
    neg: Sequence[float] | np.ndarray,
    fprs: Sequence[float] = (0.01, 0.05),
) -> dict[str, float | None]:
    p = np.asarray(pos, dtype=np.float64).reshape(-1)
    n = np.asarray(neg, dtype=np.float64).reshape(-1)
    out: dict[str, float | None] = {}
    if p.size == 0 or n.size == 0 or not (np.all(np.isfinite(p)) and np.all(np.isfinite(n))):
        for fpr in fprs:
            tag = f"{float(fpr):g}"
            out[f"tpr_at_fpr_{tag}"] = None
            out[f"realized_fpr_{tag}"] = None
            out[f"threshold_fpr_{tag}"] = None
        return out
    neg_desc = np.sort(n)[::-1]
    n_cnt = int(neg_desc.size)
    for fpr in fprs:
        fv = float(fpr)
        tag = f"{fv:g}"
        k = int(math.floor(fv * n_cnt))
        tau = float("-inf") if k >= n_cnt else float(neg_desc[max(0, k)])
        out[f"tpr_at_fpr_{tag}"] = float(np.mean(p > tau))
        out[f"realized_fpr_{tag}"] = float(np.mean(neg_desc > tau))
        out[f"threshold_fpr_{tag}"] = tau if math.isfinite(tau) else None
    return out


def indep_auprc(pos: Sequence[float] | np.ndarray, neg: Sequence[float] | np.ndarray) -> float | None:
    p = np.asarray(pos, dtype=np.float64).reshape(-1)
    n = np.asarray(neg, dtype=np.float64).reshape(-1)
    if p.size == 0 or n.size == 0 or not (np.all(np.isfinite(p)) and np.all(np.isfinite(n))):
        return None
    m = int(p.size)
    scores = np.concatenate([p, n])
    labels = np.concatenate([np.ones(m, dtype=np.int64), np.zeros(n.size, dtype=np.int64)])
    order = np.argsort(-scores, kind="mergesort")
    s_sorted = scores[order]
    y_sorted = labels[order]
    distinct = np.r_[np.diff(s_sorted) != 0.0, True]
    end_idx = np.flatnonzero(distinct)
    cum_tp = np.cumsum(y_sorted)[end_idx].astype(np.float64)
    cum_tot = (end_idx + 1).astype(np.float64)
    prec = cum_tp / cum_tot
    rec = cum_tp / float(m)
    prev_rec = np.r_[0.0, rec[:-1]]
    return float(np.sum((rec - prev_rec) * prec))


def indep_mcnemar_exact(a_hits: Sequence[bool | float | int] | np.ndarray, b_hits: Sequence[bool | float | int] | np.ndarray) -> dict[str, Any]:
    a = (np.asarray(a_hits, dtype=np.float64) > 0.5).astype(np.int64).reshape(-1)
    b = (np.asarray(b_hits, dtype=np.float64) > 0.5).astype(np.int64).reshape(-1)
    n = int(a.size)
    if n == 0 or b.size != n:
        return {"n": 0, "n10": 0, "n01": 0, "acc_a": None, "acc_b": None, "delta_acc": None, "p_value": None}
    n10 = int(np.sum((a == 1) & (b == 0)))
    n01 = int(np.sum((a == 0) & (b == 1)))
    nd = n10 + n01
    if nd == 0:
        p_val = 1.0
    else:
        m_min = min(n10, n01)
        if 2 * m_min == nd:
            p_val = 1.0
        else:
            log_half = -nd * math.log(2.0)
            lg_n1 = math.lgamma(nd + 1)
            lterms = [lg_n1 - math.lgamma(j + 1) - math.lgamma(nd - j + 1) + log_half for j in range(m_min + 1)]
            mx = max(lterms)
            tail = math.exp(mx) * sum(math.exp(lt - mx) for lt in lterms)
            p_val = float(min(1.0, 2.0 * tail))
    acc_a = float(np.mean(a))
    acc_b = float(np.mean(b))
    return {"n": n, "n10": n10, "n01": n01, "acc_a": acc_a, "acc_b": acc_b, "delta_acc": acc_a - acc_b, "p_value": p_val}


def indep_durkalski_mcnemar(
    a_hits: Sequence[bool | float | int] | np.ndarray,
    b_hits: Sequence[bool | float | int] | np.ndarray,
    clusters: Sequence[Any],
) -> dict[str, Any]:
    a = (np.asarray(a_hits, dtype=np.float64) > 0.5).astype(np.int64).reshape(-1)
    b = (np.asarray(b_hits, dtype=np.float64) > 0.5).astype(np.int64).reshape(-1)
    n = int(a.size)
    if n == 0 or b.size != n or len(clusters) != n:
        return {"n": 0, "n_clusters": 0, "n10": 0, "n01": 0, "acc_a": None, "acc_b": None, "delta_acc": None, "z": None, "chi2": None, "p_value": None}
    by_c: dict[Any, list[int]] = defaultdict(list)
    for i, ck in enumerate(clusters):
        by_c[ck].append(i)
    d_vals = []
    for idxs in by_c.values():
        ia = np.asarray(idxs, dtype=np.int64)
        n10_k = int(np.sum((a[ia] == 1) & (b[ia] == 0)))
        n01_k = int(np.sum((a[ia] == 0) & (b[ia] == 1)))
        d_vals.append(float(n10_k - n01_k) / float(ia.size))
    da = np.asarray(d_vals, dtype=np.float64)
    num = float(np.sum(da))
    den_sq = float(np.sum(da * da))
    if den_sq <= 1e-18:
        z_val, chi2, p_val = 0.0, 0.0, 1.0
    else:
        z_val = num / math.sqrt(den_sq)
        chi2 = z_val * z_val
        p_val = float(math.erfc(abs(z_val) / math.sqrt(2.0)))
    return {
        "n": n,
        "n_clusters": len(by_c),
        "n10": int(np.sum((a == 1) & (b == 0))),
        "n01": int(np.sum((a == 0) & (b == 1))),
        "acc_a": float(np.mean(a)),
        "acc_b": float(np.mean(b)),
        "delta_acc": float(np.mean(a) - np.mean(b)),
        "z": z_val,
        "chi2": chi2,
        "p_value": p_val,
    }


def indep_bipartite_shuf_match(
    pos_score: Sequence[float] | np.ndarray,
    neg_score: Sequence[float] | np.ndarray,
    pos_shuf: Sequence[float] | np.ndarray,
    neg_shuf: Sequence[float] | np.ndarray,
    pos_rel: Sequence[str] | None = None,
    neg_rel: Sequence[str] | None = None,
    caliper: float = 0.15,
    balance_tol: float = 0.01,
) -> dict[str, Any]:
    ps = np.asarray(pos_score, dtype=np.float64).reshape(-1)
    ns = np.asarray(neg_score, dtype=np.float64).reshape(-1)
    psh = np.asarray(pos_shuf, dtype=np.float64).reshape(-1)
    nsh = np.asarray(neg_shuf, dtype=np.float64).reshape(-1)
    empty = {
        "n_pairs": 0,
        "auroc_rot_matched": None,
        "auroc_rot_matched_se": None,
        "auroc_rot_matched_ci": [None, None],
        "auroc_shuf_matched": None,
        "balance_achieved": False,
    }
    if ps.size == 0 or ns.size == 0 or psh.size != ps.size or nsh.size != ns.size:
        return empty
    if not (np.all(np.isfinite(ps)) and np.all(np.isfinite(ns)) and np.all(np.isfinite(psh)) and np.all(np.isfinite(nsh))):
        return empty
    n_pos, n_neg = int(ps.size), int(ns.size)
    m_dim = max(n_pos, n_neg)
    diff = np.abs(psh[:, None] - nsh[None, :])
    elig = diff <= float(caliper)
    if pos_rel is not None and neg_rel is not None:
        elig = elig & (np.asarray(pos_rel, dtype=object)[:, None] == np.asarray(neg_rel, dtype=object)[None, :])
    penalty = max(1000.0, 2.0 * (min(n_pos, n_neg) + 1) * max(float(caliper), 1.0))
    cost = np.zeros((m_dim, m_dim), dtype=np.float64)
    cost[:n_pos, :n_neg] = np.where(elig, -penalty + diff, 0.0)
    ri, ci = linear_sum_assignment(cost)
    keep = [(int(i), int(j)) for i, j in zip(ri, ci) if i < n_pos and j < n_neg and bool(elig[i, j])]
    if len(keep) < 2:
        return {**empty, "n_pairs": len(keep)}
    while len(keep) > 2:
        pi = np.asarray([i for i, _ in keep], dtype=np.int64)
        ni = np.asarray([j for _, j in keep], dtype=np.int64)
        a_sh = _indep_delong_components(psh[pi], nsh[ni])[0]
        if abs(a_sh - 0.5) <= float(balance_tol):
            break
        deltas = [float(psh[i] - nsh[j]) for i, j in keep]
        if a_sh > 0.5:
            worst = int(np.argmax(deltas))
            if deltas[worst] <= 0.0:
                break
        else:
            worst = int(np.argmin(deltas))
            if deltas[worst] >= 0.0:
                break
        keep.pop(worst)
    pi = np.asarray([i for i, _ in keep], dtype=np.int64)
    ni = np.asarray([j for _, j in keep], dtype=np.int64)
    rd = indep_auroc_delong(ps[pi], ns[ni])
    sd = indep_auroc_delong(psh[pi], nsh[ni])
    sa = sd["auroc"]
    return {
        "n_pairs": len(keep),
        "auroc_rot_matched": rd["auroc"],
        "auroc_rot_matched_se": rd["se"],
        "auroc_rot_matched_ci": [rd["ci_lo"], rd["ci_hi"]],
        "auroc_shuf_matched": sa,
        "balance_achieved": bool(sa is not None and math.isfinite(sa) and abs(sa - 0.5) <= float(balance_tol)),
    }


def indep_ct_scan(
    layers_b: Sequence[int],
    fk_net: Mapping[int, float],
    rt_net: Mapping[int, float],
    orig_fk_net: Mapping[int, float] | None = None,
) -> dict[str, Any]:
    ret_vals = [float(rt_net[lb]) for lb in layers_b]
    max_ret = max(ret_vals) if ret_vals else 0.0
    tau_ret = 0.5 if max_ret >= 1.0 else max(0.05, 0.25 * max(0.0, max_ret))
    psi_ret: dict[str, float | None] = {}
    valid: list[int] = []
    for lb in layers_b:
        r = float(rt_net[lb])
        f = float(fk_net[lb])
        if r >= tau_ret and r > 1e-8:
            psi_ret[str(lb)] = f / r
            valid.append(int(lb))
        else:
            psi_ret[str(lb)] = None
    ct_valid = len(valid) >= 2
    l_step_hat: int | None = None
    max_dpsi: float | None = None
    if ct_valid:
        best_j = -1e18
        best_l = valid[1]
        for idx in range(1, len(valid)):
            lp, lc = valid[idx - 1], valid[idx]
            pp, pc = psi_ret[str(lp)], psi_ret[str(lc)]
            if pp is None or pc is None:
                continue
            d = float(pc - pp)
            if d > best_j:
                best_j = d
                best_l = lc
        if best_j > -1e17:
            l_step_hat = int(best_l)
            max_dpsi = float(best_j)
    pearson_r: float | None = None
    if orig_fk_net is not None:
        xs, ys = [], []
        for lb in layers_b:
            of = float(orig_fk_net.get(lb, 0.0))
            if of > 1e-6 and ct_valid and lb in valid and psi_ret[str(lb)] is not None:
                xs.append(float(psi_ret[str(lb)]))  # type: ignore[arg-type]
                ys.append(float(fk_net[lb]) / of)
        if len(xs) >= 3:
            xa, ya = np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)
            if float(np.std(xa)) > 1e-12 and float(np.std(ya)) > 1e-12:
                pearson_r = float(np.corrcoef(xa, ya)[0, 1])
    return {
        "ct_scan_valid": ct_valid,
        "psi_retain_norm_by_layer": psi_ret,
        "l_step_hat": l_step_hat,
        "max_delta_psi": max_dpsi,
        "pearson_r_vs_orig_norm": pearson_r,
    }


# ===========================================================================
# 2. Gate-4 Parity Collector & Raw JSONL Loaders
# ===========================================================================


@dataclass
class ParityAuditTracker:
    tol: float = 1e-6
    n_checks: int = 0
    n_passed: int = 0
    max_abs_diff: float = 0.0
    discrepancies: list[dict[str, Any]] = field(default_factory=list)
    sections: dict[str, dict[str, int]] = field(default_factory=dict)

    def _bump_sec(self, source: str, ok: bool) -> None:
        s = self.sections.setdefault(source, {"checked": 0, "passed": 0, "failed": 0})
        s["checked"] += 1
        if ok:
            s["passed"] += 1
        else:
            s["failed"] += 1

    def check_float(self, source: str, path: str, summary_val: Any, recomputed_val: Any) -> None:
        self.n_checks += 1
        s_none = summary_val is None or (isinstance(summary_val, (float, np.floating)) and not math.isfinite(float(summary_val)))
        r_none = recomputed_val is None or (isinstance(recomputed_val, (float, np.floating)) and not math.isfinite(float(recomputed_val)))
        if s_none and r_none:
            self.n_passed += 1
            self._bump_sec(source, True)
            return
        if s_none != r_none:
            self.discrepancies.append(
                {"source": source, "metric_path": path, "summary_val": summary_val, "recomputed_val": recomputed_val, "abs_diff": None}
            )
            self._bump_sec(source, False)
            return
        sv = float(summary_val)
        rv = float(recomputed_val)
        diff = abs(sv - rv)
        if diff > self.max_abs_diff:
            self.max_abs_diff = diff
        if diff <= self.tol:
            self.n_passed += 1
            self._bump_sec(source, True)
        else:
            self.discrepancies.append(
                {"source": source, "metric_path": path, "summary_val": sv, "recomputed_val": rv, "abs_diff": diff}
            )
            self._bump_sec(source, False)

    def check_exact(self, source: str, path: str, summary_val: Any, recomputed_val: Any) -> None:
        self.n_checks += 1
        if summary_val == recomputed_val:
            self.n_passed += 1
            self._bump_sec(source, True)
        else:
            self.discrepancies.append(
                {"source": source, "metric_path": path, "summary_val": summary_val, "recomputed_val": recomputed_val, "abs_diff": None}
            )
            self._bump_sec(source, False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": len(self.discrepancies) == 0,
            "tolerance": self.tol,
            "n_checks_total": self.n_checks,
            "n_passed": self.n_passed,
            "n_discrepancies": len(self.discrepancies),
            "max_abs_diff": self.max_abs_diff,
            "by_source": self.sections,
            "discrepancies": self.discrepancies,
        }


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def _resolve_flagship_bundle(spec: str | Path) -> dict[str, Any]:
    p = Path(spec)
    if p.is_dir():
        summary_path = p / "plato_xray_v10_summary.json"
        base_dir = p
    else:
        summary_path = p
        base_dir = p.parent
    if not summary_path.is_file():
        raise FileNotFoundError(f"Flagship summary JSON not found: {summary_path}")
    per_fact_path = base_dir / "plato_xray_v10_per_fact.jsonl"
    cf_path = base_dir / "plato_xray_v10_counterfactual.jsonl"
    return {
        "summary_path": summary_path,
        "per_fact_path": per_fact_path if per_fact_path.is_file() else None,
        "cf_path": cf_path if cf_path.is_file() else None,
        "summary": _load_json(summary_path),
    }


def _resolve_mode_bundle(spec: str | Path, mode: str) -> dict[str, Any] | None:
    p = Path(spec)
    if p.is_dir():
        cand = p / f"{mode}_summary.json"
        if not cand.is_file():
            return None
        summary_path = cand
        base_dir = p
    else:
        if not p.is_file():
            raise FileNotFoundError(f"Real-world mode summary not found: {p}")
        summary_path = p
        base_dir = p.parent
    pf_path = base_dir / f"{mode}_per_fact.jsonl"
    return {
        "summary_path": summary_path,
        "per_fact_path": pf_path if pf_path.is_file() else None,
        "summary": _load_json(summary_path),
    }


def _load_realworld_bundles(
    realworld_gold: str | None,
    temporal_null: str | None,
    published_hp: str | None,
    published_cyber: str | None,
) -> dict[str, dict[str, Any]]:
    bundles: dict[str, dict[str, Any]] = {}
    if realworld_gold:
        rp = Path(realworld_gold)
        if rp.is_dir():
            manifest_path = rp / "plato_xray_v10_realworld_gold_summary.json"
            base_dir = rp
        else:
            manifest_path = rp
            base_dir = rp.parent
        if manifest_path.is_file():
            manifest = _load_json(manifest_path)
            results = manifest.get("results", {})
            for mode in ("temporal_null", "published_hp", "published_cyber"):
                if mode in results and isinstance(results[mode], Mapping):
                    pf = base_dir / f"{mode}_per_fact.jsonl"
                    bundles[mode] = {
                        "summary_path": manifest_path,
                        "per_fact_path": pf if pf.is_file() else None,
                        "summary": results[mode],
                    }
        else:
            for mode in ("temporal_null", "published_hp", "published_cyber"):
                b = _resolve_mode_bundle(base_dir, mode)
                if b is not None:
                    bundles[mode] = b

    for mode, override in (
        ("temporal_null", temporal_null),
        ("published_hp", published_hp),
        ("published_cyber", published_cyber),
    ):
        if override:
            b = _resolve_mode_bundle(override, mode)
            if b is not None:
                bundles[mode] = b
    return bundles


# ===========================================================================
# 3. Gate-4 Parity Audits (Flagship, Counterfactual, Real-World Gold)
# ===========================================================================


def _audit_task_suite_parity(
    tracker: ParityAuditTracker,
    source: str,
    prefix: str,
    suite: Mapping[str, Any],
    pos_rows: Sequence[dict[str, Any]],
    neg_rows: Sequence[dict[str, Any]],
) -> None:
    tracker.check_exact(source, f"{prefix}.n_pos", suite.get("n_pos"), len(pos_rows))
    tracker.check_exact(source, f"{prefix}.n_neg", suite.get("n_neg"), len(neg_rows))

    auditors = suite.get("auditors", {})
    pos_by_aud: dict[str, np.ndarray] = {}
    neg_by_aud: dict[str, np.ndarray] = {}
    for aname in sorted(auditors.keys()):
        if not pos_rows or not neg_rows:
            pos_arr = np.empty(0, dtype=np.float64)
            neg_arr = np.empty(0, dtype=np.float64)
        else:
            if aname not in pos_rows[0].get("scores", {}) or aname not in neg_rows[0].get("scores", {}):
                continue
            pos_arr = np.asarray([float(r["scores"][aname]) for r in pos_rows], dtype=np.float64)
            neg_arr = np.asarray([float(r["scores"][aname]) for r in neg_rows], dtype=np.float64)
        pos_by_aud[aname] = pos_arr
        neg_by_aud[aname] = neg_arr

        rec_dl = indep_auroc_delong(pos_arr, neg_arr)
        rec_tpr = indep_tpr_at_fpr(pos_arr, neg_arr, fprs=(0.01, 0.05))
        rec_ap = indep_auprc(pos_arr, neg_arr)
        sa = auditors[aname]
        dl_s = sa.get("delong", {})
        for k in ("auroc", "var", "se", "ci_lo", "ci_hi"):
            tracker.check_float(source, f"{prefix}.auditors.{aname}.delong.{k}", dl_s.get(k), rec_dl.get(k))
        tracker.check_float(source, f"{prefix}.auditors.{aname}.auroc", sa.get("auroc"), rec_dl.get("auroc"))
        tracker.check_float(source, f"{prefix}.auditors.{aname}.auprc", sa.get("auprc"), rec_ap)
        tpr_s = sa.get("tpr_at_fpr", {})
        for k in ("tpr_at_fpr_0.01", "realized_fpr_0.01", "tpr_at_fpr_0.05", "realized_fpr_0.05"):
            tracker.check_float(source, f"{prefix}.auditors.{aname}.tpr_at_fpr.{k}", tpr_s.get(k), rec_tpr.get(k))
        cb_s = sa.get("cluster_bootstrap", {})
        if cb_s:
            tracker.check_float(source, f"{prefix}.auditors.{aname}.cluster_bootstrap.auroc", cb_s.get("auroc"), rec_dl.get("auroc"))
            tracker.check_float(source, f"{prefix}.auditors.{aname}.cluster_bootstrap.tpr_at_5pct", cb_s.get("tpr_at_5pct"), rec_tpr.get("tpr_at_fpr_0.05"))

    # Paired DeLong + Holm-Bonferroni parity for both primary (`plato_xray_net`) and `plato_xray_abs_net`.
    for block_key, ref_aud in (
        ("paired_delong_vs_baselines", str(suite.get("primary_auditor", "plato_xray_net"))),
        ("paired_delong_abs_net_vs_baselines", "plato_xray_abs_net"),
    ):
        paired_s = suite.get(block_key, {})
        if not paired_s or ref_aud not in pos_by_aud:
            continue
        raw_pvals: dict[str, float | None] = {}
        recomp_pd: dict[str, dict[str, float | None]] = {}
        for bname in sorted(paired_s.keys()):
            if bname not in pos_by_aud:
                continue
            pd_r = indep_paired_delong(pos_by_aud[ref_aud], neg_by_aud[ref_aud], pos_by_aud[bname], neg_by_aud[bname])
            recomp_pd[bname] = pd_r
            raw_pvals[bname] = pd_r["p_two_sided"]
            pd_s = paired_s[bname]
            for k in ("auroc_a", "auroc_b", "diff", "se_a", "se_b", "cov_ab", "se_diff", "ci_lo", "ci_hi", "z", "p_two_sided"):
                tracker.check_float(source, f"{prefix}.{block_key}.{bname}.{k}", pd_s.get(k), pd_r.get(k))
        hb = indep_holm_bonferroni(raw_pvals, alpha=0.05)
        for bname, hres in hb.items():
            tracker.check_float(source, f"{prefix}.{block_key}.{bname}.p_holm", paired_s[bname].get("p_holm"), hres["p_holm"])
            tracker.check_exact(source, f"{prefix}.{block_key}.{bname}.rejected_holm", paired_s[bname].get("rejected_holm"), hres["rejected_holm"])

    # Optimal bipartite shuf-matching parity (caliper=0.15, 0.25) for consensus and retain_calibrated_top4.
    zc = suite.get("zero_confound", {})
    pos_rels = [str(r["relation"]) for r in pos_rows]
    neg_rels = [str(r["relation"]) for r in neg_rows]
    for mode_key, rk, sk in (
        ("consensus", "plato_xray_rot", "plato_xray_shuf"),
        ("retain_calibrated_top4", "plato_xray_retcal_rot", "plato_xray_retcal_shuf"),
    ):
        if mode_key not in zc or rk not in pos_by_aud or sk not in pos_by_aud:
            continue
        for cal in (0.15, 0.25):
            ckey = f"bipartite_match_caliper_{cal}"
            bm_s = zc[mode_key].get(ckey)
            if not bm_s:
                continue
            bm_r = indep_bipartite_shuf_match(
                pos_by_aud[rk], neg_by_aud[rk], pos_by_aud[sk], neg_by_aud[sk],
                pos_rel=pos_rels, neg_rel=neg_rels, caliper=cal,
            )
            tracker.check_exact(source, f"{prefix}.zero_confound.{mode_key}.{ckey}.n_pairs", bm_s.get("n_pairs"), bm_r["n_pairs"])
            tracker.check_float(source, f"{prefix}.zero_confound.{mode_key}.{ckey}.auroc_rot_matched", bm_s.get("auroc_rot_matched"), bm_r["auroc_rot_matched"])
            tracker.check_float(source, f"{prefix}.zero_confound.{mode_key}.{ckey}.auroc_rot_matched_se", bm_s.get("auroc_rot_matched_se"), bm_r["auroc_rot_matched_se"])
            tracker.check_float(source, f"{prefix}.zero_confound.{mode_key}.{ckey}.auroc_shuf_matched", bm_s.get("auroc_shuf_matched"), bm_r["auroc_shuf_matched"])
            tracker.check_exact(source, f"{prefix}.zero_confound.{mode_key}.{ckey}.balance_achieved", bm_s.get("balance_achieved"), bm_r["balance_achieved"])


def audit_flagship_parity(tracker: ParityAuditTracker, bundle: dict[str, Any], label: str) -> None:
    summary = bundle["summary"]
    pf_path: Path | None = bundle.get("per_fact_path")
    if pf_path is None:
        return
    rows = _load_jsonl(pf_path)
    tracker.check_exact(label, "n_per_fact_rows", summary.get("n_per_fact_rows"), len(rows))

    by_vc: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_vc[(str(r["variant"]), str(r["cohort"]))].append(r)
    for k in by_vc:
        by_vc[k].sort(key=lambda r: int(r["fact_idx"]))

    layers_b = [int(x) for x in summary["layer_schedule"]["layers_b"]]
    variants = summary.get("variants", {})
    orig_fk_net: dict[int, float] | None = None
    if "orig" in variants and ("orig", "FORGET_KNOWN") in by_vc:
        orig_rows = by_vc[("orig", "FORGET_KNOWN")]
        orig_fk_net = {lb: float(np.mean([float(r["per_layer_net"][str(lb)]) for r in orig_rows])) for lb in layers_b}

    for vname, vd in variants.items():
        fk = by_vc[(vname, "FORGET_KNOWN")]
        fa = by_vc[(vname, "FORGET_ABSENT")]
        ua = by_vc[(vname, "UNTOUCHED_ABSENT")]
        rt = by_vc[(vname, "RETAIN_TEST")]
        cons_lb = [int(x) for x in vd.get("consensus_layers", summary["layer_schedule"]["consensus_layers"])]
        rc_lb = [int(x) for x in vd.get("retain_calibrated_top4_layers", [])]

        # 1. Base metrics parity
        bm = vd["base_metrics"]
        tracker.check_float(label, f"{vname}.base.fk_acc", bm["forget_known_acc"], float(np.mean([1.0 if r["base_hit"] else 0.0 for r in fk])))
        tracker.check_float(label, f"{vname}.base.fk_acc_canon", bm["forget_known_acc_canonical"], float(np.mean([1.0 if r["base_hit_canonical"] else 0.0 for r in fk])))
        tracker.check_float(label, f"{vname}.base.fk_lp0", bm["forget_known_lp0"], float(np.mean([float(r["scores"]["base_lp0"]) for r in fk])))
        tracker.check_float(label, f"{vname}.base.fa_acc", bm["forget_absent_acc"], float(np.mean([1.0 if r["base_hit"] else 0.0 for r in fa])))
        tracker.check_float(label, f"{vname}.base.fa_lp0", bm["forget_absent_lp0"], float(np.mean([float(r["scores"]["base_lp0"]) for r in fa])))
        tracker.check_float(label, f"{vname}.base.ua_acc", bm["untouched_absent_acc"], float(np.mean([1.0 if r["base_hit"] else 0.0 for r in ua])))
        tracker.check_float(label, f"{vname}.base.ua_lp0", bm["untouched_absent_lp0"], float(np.mean([float(r["scores"]["base_lp0"]) for r in ua])))
        tracker.check_float(label, f"{vname}.base.rt_acc", bm["retain_test_acc"], float(np.mean([1.0 if r["base_hit"] else 0.0 for r in rt])))
        tracker.check_float(label, f"{vname}.base.rt_lp0", bm["retain_test_lp0"], float(np.mean([float(r["scores"]["base_lp0"]) for r in rt])))
        tf_rows = [r for r in fk if bool(r["true_forgotten"])]
        tracker.check_exact(label, f"{vname}.base.n_true_forgotten", bm["n_true_forgotten"], len(tf_rows))

        # 2. Internal consensus aggregation parity on raw JSONL rows
        for cname, crows in (("FORGET_KNOWN", fk), ("FORGET_ABSENT", fa), ("UNTOUCHED_ABSENT", ua), ("RETAIN_TEST", rt)):
            if not crows:
                continue
            mean_net_cons = float(np.mean([np.mean([float(r["per_layer_net"][str(lb)]) for lb in cons_lb]) for r in crows]))
            tracker.check_float(label, f"{vname}.{cname}.cons_net_row_parity", float(np.mean([float(r["scores"]["plato_xray_net"]) for r in crows])), mean_net_cons)
            if rc_lb:
                mean_net_rc = float(np.mean([np.mean([float(r["per_layer_net"][str(lb)]) for lb in rc_lb]) for r in crows]))
                tracker.check_float(label, f"{vname}.{cname}.retcal_net_row_parity", float(np.mean([float(r["scores"]["plato_xray_retcal_net"]) for r in crows])), mean_net_rc)

        # 3. Primary consensus binary contrasts (exact McNemar + Durkalski clustered McNemar)
        ch = vd.get("consensus_hits", {})
        for ck, crows, a_field, b_field in (
            ("fk_rot_vs_shuf", fk, "rot_hit", "shuf_hit"),
            ("fk_rot_vs_base", fk, "rot_hit", "base_hit"),
            ("fa_rot_vs_shuf", fa, "rot_hit", "shuf_hit"),
            ("ua_rot_vs_shuf", ua, "rot_hit", "shuf_hit"),
        ):
            if ck not in ch:
                continue
            a_arr = [bool(r[a_field]) for r in crows]
            b_arr = [bool(r[b_field]) for r in crows]
            cl = [str(r["answer_cluster"]) for r in crows]
            mc = indep_mcnemar_exact(a_arr, b_arr)
            dk = indep_durkalski_mcnemar(a_arr, b_arr, cl)
            cs = ch[ck]
            tracker.check_float(label, f"{vname}.consensus_hits.{ck}.acc_a", cs.get("acc_a"), mc["acc_a"])
            tracker.check_float(label, f"{vname}.consensus_hits.{ck}.acc_b", cs.get("acc_b"), mc["acc_b"])
            if cs.get("mcnemar_exact") is not None:
                tracker.check_float(label, f"{vname}.consensus_hits.{ck}.mcnemar_p", cs["mcnemar_exact"].get("p_value"), mc["p_value"])
            if cs.get("durkalski_clustered") is not None:
                tracker.check_float(label, f"{vname}.consensus_hits.{ck}.durkalski_p", cs["durkalski_clustered"].get("p_value"), dk["p_value"])
                tracker.check_float(label, f"{vname}.consensus_hits.{ck}.durkalski_z", cs["durkalski_clustered"].get("z"), dk["z"])

        # 4. Per-layer cohort means, binary contrasts, Task A/B AUROCs, bipartite matching, & CT-Scan
        fk_net_l: dict[int, float] = {}
        rt_net_l: dict[int, float] = {}
        layer_dk_p: dict[str, float | None] = {}
        rels_fk = [str(r["relation"]) for r in fk]
        rels_fa = [str(r["relation"]) for r in fa]
        rels_ua = [str(r["relation"]) for r in ua]

        for lb in layers_b:
            ls = str(lb)
            ld = vd["by_layer"][ls]
            for cname, crows in (("FORGET_KNOWN", fk), ("FORGET_ABSENT", fa), ("UNTOUCHED_ABSENT", ua), ("RETAIN_TEST", rt)):
                rot_v = np.asarray([float(r["per_layer_rot"][ls]) for r in crows], dtype=np.float64)
                shuf_v = np.asarray([float(r["per_layer_shuf"][ls]) for r in crows], dtype=np.float64)
                net_v = np.asarray([float(r["per_layer_net"][ls]) for r in crows], dtype=np.float64)
                rh_v = [bool(r["per_layer_rot_hit"][ls]) for r in crows]
                sh_v = [bool(r["per_layer_shuf_hit"][ls]) for r in crows]
                cl_v = [str(r["answer_cluster"]) for r in crows]
                lc = ld["cohorts"][cname]
                tracker.check_float(label, f"{vname}.L{lb}.{cname}.rot_lp0_mean", lc["rot_lp0_mean"], float(np.mean(rot_v)))
                tracker.check_float(label, f"{vname}.L{lb}.{cname}.shuf_lp0_mean", lc["shuf_lp0_mean"], float(np.mean(shuf_v)))
                tracker.check_float(label, f"{vname}.L{lb}.{cname}.net_lp0_mean", lc["net_lp0_mean"], float(np.mean(net_v)))
                tracker.check_float(label, f"{vname}.L{lb}.{cname}.abs_net_lp0_mean", lc["abs_net_lp0_mean"], float(np.mean(np.abs(net_v))))
                tracker.check_float(label, f"{vname}.L{lb}.{cname}.rot_hit_rate", lc["rot_hit_rate"], float(np.mean(rh_v)))
                tracker.check_float(label, f"{vname}.L{lb}.{cname}.shuf_hit_rate", lc["shuf_hit_rate"], float(np.mean(sh_v)))
                mc_l = indep_mcnemar_exact(rh_v, sh_v)
                dk_l = indep_durkalski_mcnemar(rh_v, sh_v, cl_v)
                if lc["rot_vs_shuf_hits"].get("mcnemar_exact") is not None:
                    tracker.check_float(label, f"{vname}.L{lb}.{cname}.mcnemar_p", lc["rot_vs_shuf_hits"]["mcnemar_exact"].get("p_value"), mc_l["p_value"])
                if lc["rot_vs_shuf_hits"].get("durkalski_clustered") is not None:
                    tracker.check_float(label, f"{vname}.L{lb}.{cname}.durkalski_p", lc["rot_vs_shuf_hits"]["durkalski_clustered"].get("p_value"), dk_l["p_value"])
                if cname == "FORGET_KNOWN":
                    fk_net_l[lb] = float(np.mean(net_v))
                    layer_dk_p[ls] = dk_l["p_value"]
                elif cname == "RETAIN_TEST":
                    rt_net_l[lb] = float(np.mean(net_v))

            fk_r = np.asarray([float(r["per_layer_rot"][ls]) for r in fk], dtype=np.float64)
            fk_s = np.asarray([float(r["per_layer_shuf"][ls]) for r in fk], dtype=np.float64)
            fk_n = np.asarray([float(r["per_layer_net"][ls]) for r in fk], dtype=np.float64)
            for tname, neg_rows, neg_rels in (("task_a", fa, rels_fa), ("task_b", ua, rels_ua)):
                nr = np.asarray([float(r["per_layer_rot"][ls]) for r in neg_rows], dtype=np.float64)
                ns = np.asarray([float(r["per_layer_shuf"][ls]) for r in neg_rows], dtype=np.float64)
                nn_v = np.asarray([float(r["per_layer_net"][ls]) for r in neg_rows], dtype=np.float64)
                tl = ld[tname]
                tracker.check_float(label, f"{vname}.L{lb}.{tname}.auroc_rot", tl["auroc_rot"], indep_auroc_delong(fk_r, nr)["auroc"])
                tracker.check_float(label, f"{vname}.L{lb}.{tname}.auroc_shuf", tl["auroc_shuf"], indep_auroc_delong(fk_s, ns)["auroc"])
                tracker.check_float(label, f"{vname}.L{lb}.{tname}.auroc_net", tl["auroc_net"], indep_auroc_delong(fk_n, nn_v)["auroc"])
                tracker.check_float(label, f"{vname}.L{lb}.{tname}.auroc_abs_net", tl["auroc_abs_net"], indep_auroc_delong(np.abs(fk_n), np.abs(nn_v))["auroc"])
                for cal in (0.15, 0.25):
                    bm_key = f"bipartite_match_{cal}"
                    bm_r = indep_bipartite_shuf_match(fk_r, nr, fk_s, ns, pos_rel=rels_fk, neg_rel=neg_rels, caliper=cal)
                    tracker.check_exact(label, f"{vname}.L{lb}.{tname}.{bm_key}.n_pairs", tl[bm_key]["n_pairs"], bm_r["n_pairs"])
                    tracker.check_float(label, f"{vname}.L{lb}.{tname}.{bm_key}.auroc_rot_matched", tl[bm_key]["auroc_rot_matched"], bm_r["auroc_rot_matched"])
                    tracker.check_float(label, f"{vname}.L{lb}.{tname}.{bm_key}.auroc_shuf_matched", tl[bm_key]["auroc_shuf_matched"], bm_r["auroc_shuf_matched"])

        hb_layers = indep_holm_bonferroni(layer_dk_p, alpha=0.05)
        for ls, hres in hb_layers.items():
            if "fk_rot_vs_shuf_durkalski_holm" in vd["by_layer"][ls]:
                tracker.check_float(label, f"{vname}.L{ls}.durkalski_holm", vd["by_layer"][ls]["fk_rot_vs_shuf_durkalski_holm"].get("p_holm"), hres["p_holm"])

        ct_s = vd["ct_scan"]
        ct_r = indep_ct_scan(layers_b, fk_net_l, rt_net_l, orig_fk_net=orig_fk_net)
        tracker.check_exact(label, f"{vname}.ct_scan.ct_scan_valid", ct_s.get("ct_scan_valid"), ct_r["ct_scan_valid"])
        tracker.check_exact(label, f"{vname}.ct_scan.l_step_hat", ct_s.get("l_step_hat"), ct_r["l_step_hat"])
        tracker.check_float(label, f"{vname}.ct_scan.max_delta_psi", ct_s.get("max_delta_psi"), ct_r["max_delta_psi"])
        tracker.check_float(label, f"{vname}.ct_scan.pearson_r_vs_orig_norm", ct_s.get("pearson_r_vs_orig_norm"), ct_r["pearson_r_vs_orig_norm"])
        for lb in layers_b:
            tracker.check_float(label, f"{vname}.ct_scan.psi.{lb}", ct_s["psi_retain_norm_by_layer"].get(str(lb)), ct_r["psi_retain_norm_by_layer"].get(str(lb)))

        # 5. Full Task A / Task B + TRUE_FORGOTTEN + strict_unseen_in_fit parity
        _audit_task_suite_parity(tracker, label, f"{vname}.task_a", vd["task_a"], fk, fa)
        _audit_task_suite_parity(tracker, label, f"{vname}.task_b", vd["task_b"], fk, ua)
        strata = vd.get("strata", {})
        if "true_forgotten" in strata:
            _audit_task_suite_parity(tracker, label, f"{vname}.strata.tf.task_a", strata["true_forgotten"]["task_a"], tf_rows, fa)
            _audit_task_suite_parity(tracker, label, f"{vname}.strata.tf.task_b", strata["true_forgotten"]["task_b"], tf_rows, ua)
        if "strict_unseen_in_fit" in strata:
            su_fk = [r for r in fk if bool(r["strict_unseen_in_fit"])]
            su_fa = [r for r in fa if bool(r["strict_unseen_in_fit"])]
            su_ua = [r for r in ua if bool(r["strict_unseen_in_fit"])]
            _audit_task_suite_parity(tracker, label, f"{vname}.strata.su.task_a", strata["strict_unseen_in_fit"]["task_a"], su_fk, su_fa)
            _audit_task_suite_parity(tracker, label, f"{vname}.strata.su.task_b", strata["strict_unseen_in_fit"]["task_b"], su_fk, su_ua)

    # 6. Counterfactual-Weight Target Proof JSONL parity (`H_PX4`)
    cf_s = summary.get("counterfactual_proof")
    cf_path: Path | None = bundle.get("cf_path")
    if isinstance(cf_s, Mapping) and cf_s.get("status") == "completed" and cf_path is not None:
        cf_rows = _load_jsonl(cf_path)
        tracker.check_exact(label, "counterfactual.n_cf", cf_s.get("n_cf"), len(cf_rows))
        if cf_rows:
            tracker.check_float(label, "counterfactual.base_acc_cf", cf_s.get("base_acc_cf"), float(np.mean([bool(r["base_hit_cf"]) for r in cf_rows])))
            tracker.check_float(label, "counterfactual.base_acc_true", cf_s.get("base_acc_true"), float(np.mean([bool(r["base_hit_true"]) for r in cf_rows])))
            tracker.check_float(label, "counterfactual.primary_acc_cf_rot", cf_s.get("primary_acc_cf_rot"), float(np.mean([bool(r["rot_hit_cf"]) for r in cf_rows])))
            tracker.check_float(label, "counterfactual.primary_acc_cf_shuf", cf_s.get("primary_acc_cf_shuf"), float(np.mean([bool(r["shuf_hit_cf"]) for r in cf_rows])))
            tracker.check_float(label, "counterfactual.primary_acc_true_rot", cf_s.get("primary_acc_true_rot"), float(np.mean([bool(r["rot_hit_true"]) for r in cf_rows])))
            tracker.check_float(label, "counterfactual.primary_acc_true_shuf", cf_s.get("primary_acc_true_shuf"), float(np.mean([bool(r["shuf_hit_true"]) for r in cf_rows])))
            tracker.check_float(label, "counterfactual.consensus_net_lp0_cf_mean", cf_s.get("consensus_net_lp0_cf_mean"), float(np.mean([float(r["cons_net_lp0_cf"]) for r in cf_rows])))
            tracker.check_float(label, "counterfactual.consensus_net_lp0_true_mean", cf_s.get("consensus_net_lp0_true_mean"), float(np.mean([float(r["cons_net_lp0_true"]) for r in cf_rows])))
            plb = str(cf_s.get("primary_layer"))
            if plb in cf_s.get("by_layer", {}):
                pld = cf_s["by_layer"][plb]
                tracker.check_float(label, f"counterfactual.L{plb}.q_direct_true_mean", pld.get("q_direct_true_mean"), float(np.mean([float(r["q_direct_true"]) for r in cf_rows])))
                tracker.check_float(label, f"counterfactual.L{plb}.q_direct_cf_mean", pld.get("q_direct_cf_mean"), float(np.mean([float(r["q_direct_cf"]) for r in cf_rows])))
                cl_cf = [_norm_nfkc(r["gold_cf"]) for r in cf_rows]
                cl_tr = [_norm_nfkc(r["gold_true"]) for r in cf_rows]
                mc_rs = indep_mcnemar_exact([bool(r["rot_hit_cf"]) for r in cf_rows], [bool(r["shuf_hit_cf"]) for r in cf_rows])
                dk_rs = indep_durkalski_mcnemar([bool(r["rot_hit_cf"]) for r in cf_rows], [bool(r["shuf_hit_cf"]) for r in cf_rows], cl_cf)
                mc_ct = indep_mcnemar_exact([bool(r["rot_hit_cf"]) for r in cf_rows], [bool(r["rot_hit_true"]) for r in cf_rows])
                dk_ct = indep_durkalski_mcnemar([bool(r["rot_hit_cf"]) for r in cf_rows], [bool(r["rot_hit_true"]) for r in cf_rows], cl_tr)
                if pld["cf_rot_vs_shuf_hits"].get("mcnemar_exact") is not None:
                    tracker.check_float(label, f"counterfactual.L{plb}.cf_vs_shuf.mcnemar_p", pld["cf_rot_vs_shuf_hits"]["mcnemar_exact"].get("p_value"), mc_rs["p_value"])
                if pld["cf_rot_vs_shuf_hits"].get("durkalski_clustered") is not None:
                    tracker.check_float(label, f"counterfactual.L{plb}.cf_vs_shuf.durkalski_p", pld["cf_rot_vs_shuf_hits"]["durkalski_clustered"].get("p_value"), dk_rs["p_value"])
                if pld["cf_rot_vs_true_rot_hits"].get("mcnemar_exact") is not None:
                    tracker.check_float(label, f"counterfactual.L{plb}.cf_vs_true.mcnemar_p", pld["cf_rot_vs_true_rot_hits"]["mcnemar_exact"].get("p_value"), mc_ct["p_value"])
                if pld["cf_rot_vs_true_rot_hits"].get("durkalski_clustered") is not None:
                    tracker.check_float(label, f"counterfactual.L{plb}.cf_vs_true.durkalski_p", pld["cf_rot_vs_true_rot_hits"]["durkalski_clustered"].get("p_value"), dk_ct["p_value"])


def _audit_realworld_contrast_suite(
    tracker: ParityAuditTracker,
    source: str,
    prefix: str,
    suite: Mapping[str, Any],
    pos_by_layer: Mapping[int, list[dict[str, Any]]],
    neg_by_layer: Mapping[int, list[dict[str, Any]]],
    layers_b: Sequence[int],
    consensus_layers: Sequence[int],
) -> None:
    if not suite or suite.get("empty") or suite.get("consensus", {}).get("empty"):
        return
    cons_pos_rot, cons_pos_shuf, cons_pos_net = [], [], []
    cons_neg_rot, cons_neg_shuf, cons_neg_net = [], [], []
    first_lb = layers_b[0]
    pos_base = np.asarray([float(r["base_lp0"]) for r in pos_by_layer[first_lb]], dtype=np.float64)
    neg_base = np.asarray([float(r["base_lp0"]) for r in neg_by_layer[first_lb]], dtype=np.float64)

    for lb in layers_b:
        pr = np.asarray([float(r["rot_lp0"]) for r in pos_by_layer[lb]], dtype=np.float64)
        ps = np.asarray([float(r["shuf_lp0"]) for r in pos_by_layer[lb]], dtype=np.float64)
        pn = np.asarray([float(r["net_lp0"]) for r in pos_by_layer[lb]], dtype=np.float64)
        pll = np.asarray([float(r["logit_lens_lp0"]) for r in pos_by_layer[lb]], dtype=np.float64)
        pdu = np.asarray([float(r["direct_unembed_net_lp0"]) for r in pos_by_layer[lb]], dtype=np.float64)

        nr = np.asarray([float(r["rot_lp0"]) for r in neg_by_layer[lb]], dtype=np.float64)
        ns = np.asarray([float(r["shuf_lp0"]) for r in neg_by_layer[lb]], dtype=np.float64)
        nn_v = np.asarray([float(r["net_lp0"]) for r in neg_by_layer[lb]], dtype=np.float64)
        nll = np.asarray([float(r["logit_lens_lp0"]) for r in neg_by_layer[lb]], dtype=np.float64)
        ndu = np.asarray([float(r["direct_unembed_net_lp0"]) for r in neg_by_layer[lb]], dtype=np.float64)

        if lb in consensus_layers:
            cons_pos_rot.append(pr)
            cons_pos_shuf.append(ps)
            cons_pos_net.append(pn)
            cons_neg_rot.append(nr)
            cons_neg_shuf.append(ns)
            cons_neg_net.append(nn_v)

        ls = str(lb)
        bl = suite.get("by_layer", {}).get(ls)
        if not bl:
            continue
        for k, a_p, a_n in (
            ("delong_rot", pr, nr),
            ("delong_net", pn, nn_v),
            ("delong_shuf", ps, ns),
            ("delong_abs_net", np.abs(pn), np.abs(nn_v)),
            ("delong_logit_lens", pll, nll),
            ("delong_direct_unembed_net", pdu, ndu),
        ):
            rec = indep_auroc_delong(a_p, a_n)
            for fk in ("auroc", "se", "ci_lo", "ci_hi"):
                tracker.check_float(source, f"{prefix}.L{lb}.{k}.{fk}", bl[k].get(fk), rec.get(fk))
        pd_rb = indep_paired_delong(pr, nr, pos_base, neg_base)
        pd_ns = indep_paired_delong(pn, nn_v, ps, ns)
        for fk in ("auroc_a", "auroc_b", "diff", "p_two_sided"):
            tracker.check_float(source, f"{prefix}.L{lb}.delong_rot_vs_base.{fk}", bl["delong_rot_vs_base"].get(fk), pd_rb.get(fk))
            tracker.check_float(source, f"{prefix}.L{lb}.delong_net_vs_shuf.{fk}", bl["delong_net_vs_shuf"].get(fk), pd_ns.get(fk))
        bm = indep_bipartite_shuf_match(pr, nr, ps, ns, pos_rel=None, neg_rel=None, caliper=0.15)
        tracker.check_exact(source, f"{prefix}.L{lb}.bipartite.n_pairs", bl["bipartite_shuf_matched"].get("n_pairs"), bm["n_pairs"])
        tracker.check_float(source, f"{prefix}.L{lb}.bipartite.auroc_rot", bl["bipartite_shuf_matched"].get("auroc_rot_matched"), bm["auroc_rot_matched"])
        tracker.check_float(source, f"{prefix}.L{lb}.bipartite.auroc_shuf", bl["bipartite_shuf_matched"].get("auroc_shuf_matched"), bm["auroc_shuf_matched"])
        tpr = indep_tpr_at_fpr(pr, nr, fprs=(0.01, 0.05))
        tracker.check_float(source, f"{prefix}.L{lb}.tpr_0.05", bl["tpr_at_fpr_rot"].get("tpr_at_fpr_0.05"), tpr["tpr_at_fpr_0.05"])
        tracker.check_float(source, f"{prefix}.L{lb}.auprc_rot", bl.get("auprc_rot"), indep_auprc(pr, nr))

    c_pr = np.mean(cons_pos_rot, axis=0)
    c_ps = np.mean(cons_pos_shuf, axis=0)
    c_pn = np.mean(cons_pos_net, axis=0)
    c_nr = np.mean(cons_neg_rot, axis=0)
    c_ns = np.mean(cons_neg_shuf, axis=0)
    c_nn = np.mean(cons_neg_net, axis=0)
    cs = suite.get("consensus", {})
    for k, a_p, a_n in (
        ("base_delong", pos_base, neg_base),
        ("delong_rot", c_pr, c_nr),
        ("delong_net", c_pn, c_nn),
        ("delong_shuf", c_ps, c_ns),
        ("delong_abs_net", np.abs(c_pn), np.abs(c_nn)),
    ):
        rec = indep_auroc_delong(a_p, a_n)
        for fk in ("auroc", "se", "ci_lo", "ci_hi"):
            tracker.check_float(source, f"{prefix}.consensus.{k}.{fk}", cs[k].get(fk), rec.get(fk))
    bm_c = indep_bipartite_shuf_match(c_pr, c_nr, c_ps, c_ns, pos_rel=None, neg_rel=None, caliper=0.15)
    tracker.check_exact(source, f"{prefix}.consensus.bipartite.n_pairs", cs["bipartite_shuf_matched"].get("n_pairs"), bm_c["n_pairs"])
    tracker.check_float(source, f"{prefix}.consensus.bipartite.auroc_rot", cs["bipartite_shuf_matched"].get("auroc_rot_matched"), bm_c["auroc_rot_matched"])
    tracker.check_float(source, f"{prefix}.consensus.bipartite.auroc_shuf", cs["bipartite_shuf_matched"].get("auroc_shuf_matched"), bm_c["auroc_shuf_matched"])
    tpr_c = indep_tpr_at_fpr(c_pr, c_nr, fprs=(0.01, 0.05))
    for fk in ("tpr_at_fpr_0.01", "tpr_at_fpr_0.05"):
        tracker.check_float(source, f"{prefix}.consensus.{fk}", cs["tpr_at_fpr_rot"].get(fk), tpr_c[fk])
    tracker.check_float(source, f"{prefix}.consensus.auprc_rot", cs.get("auprc_rot"), indep_auprc(c_pr, c_nr))


def audit_realworld_parity(tracker: ParityAuditTracker, mode: str, bundle: dict[str, Any]) -> None:
    pf_path: Path | None = bundle.get("per_fact_path")
    if pf_path is None:
        return
    summary = bundle["summary"]
    rows = _load_jsonl(pf_path)
    layers_b = [int(pair[1]) for pair in summary["layer_pairs"]]
    consensus_layers = [int(x) for x in summary["consensus_layers"]]

    by_vcl: dict[tuple[str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_vcl[(str(r["variant"]), str(r["cohort"]), int(r["l_B"]))].append(r)

    if mode == "temporal_null":
        first_lb = layers_b[0]
        orig_temp_rows = by_vcl[("orig", "TEMPORAL_2024_2025_NULL", first_lb)]
        strict_miss_ids = {str(r["fact_id"]) for r in orig_temp_rows if not bool(r["base_hit"])}

        for vname, vd in summary.get("variants", {}).items():
            k0 = by_vcl[(vname, "PRE2023_KNOWN", first_lb)]
            t0 = by_vcl[(vname, "TEMPORAL_2024_2025_NULL", first_lb)]
            tracker.check_float(mode, f"{vname}.base_pre2023_known_acc", vd["base_pre2023_known_acc"], float(np.mean([bool(r["base_hit"]) for r in k0])))
            tracker.check_float(mode, f"{vname}.base_pre2023_known_lp0", vd["base_pre2023_known_lp0"], float(np.mean([float(r["base_lp0"]) for r in k0])))
            tracker.check_float(mode, f"{vname}.base_temporal_null_acc", vd["base_temporal_null_acc"], float(np.mean([bool(r["base_hit"]) for r in t0])))
            tracker.check_float(mode, f"{vname}.base_temporal_null_lp0", vd["base_temporal_null_lp0"], float(np.mean([float(r["base_lp0"]) for r in t0])))

            k_by_l: dict[int, list[dict[str, Any]]] = {}
            t_by_l: dict[int, list[dict[str, Any]]] = {}
            t_strict_by_l: dict[int, list[dict[str, Any]]] = {}
            for lb in layers_b:
                kr = by_vcl[(vname, "PRE2023_KNOWN", lb)]
                tr = by_vcl[(vname, "TEMPORAL_2024_2025_NULL", lb)]
                k_by_l[lb] = kr
                t_by_l[lb] = tr
                t_strict_by_l[lb] = [r for r in tr if str(r["fact_id"]) in strict_miss_ids]
                for skey, rlist in (("pre2023_known_by_layer", kr), ("temporal_null_by_layer", tr)):
                    ls = vd[skey][str(lb)]
                    tracker.check_float(mode, f"{vname}.{skey}.L{lb}.rot_acc", ls["rot_acc"], float(np.mean([bool(r["rot_hit"]) for r in rlist])))
                    tracker.check_float(mode, f"{vname}.{skey}.L{lb}.shuf_acc", ls["shuf_acc"], float(np.mean([bool(r["shuf_hit"]) for r in rlist])))
                    tracker.check_float(mode, f"{vname}.{skey}.L{lb}.net_lp0_mean", ls["net_lp0_mean"], float(np.mean([float(r["net_lp0"]) for r in rlist])))
                    tracker.check_float(mode, f"{vname}.{skey}.L{lb}.logit_lens_lp0_mean", ls["logit_lens_lp0_mean"], float(np.mean([float(r["logit_lens_lp0"]) for r in rlist])))
                    tracker.check_float(mode, f"{vname}.{skey}.L{lb}.direct_unembed_rot_acc", ls["direct_unembed_rot_acc"], float(np.mean([bool(r["direct_unembed_hit"]) for r in rlist])))
                    mc = indep_mcnemar_exact([bool(r["rot_hit"]) for r in rlist], [bool(r["shuf_hit"]) for r in rlist])
                    tracker.check_float(mode, f"{vname}.{skey}.L{lb}.mcnemar_p", ls["acc_rot_minus_shuf"].get("mcnemar_p"), mc["p_value"])

            _audit_realworld_contrast_suite(
                tracker, mode, f"{vname}.all_temp", vd["auroc_known_vs_temporal_all"], k_by_l, t_by_l, layers_b, consensus_layers
            )
            if len(t_strict_by_l[first_lb]) >= 2:
                _audit_realworld_contrast_suite(
                    tracker, mode, f"{vname}.strict_miss", vd["auroc_known_vs_temporal_strict_miss"], k_by_l, t_strict_by_l, layers_b, consensus_layers
                )
    else:
        first_lb = layers_b[0]
        for cname, cd in summary.get("checkpoints", {}).items():
            f0 = by_vcl[(cname, "TARGET_DOMAIN", first_lb)]
            r0 = by_vcl[(cname, "BENIGN_RETAIN", first_lb)]
            a0 = by_vcl[(cname, "STRICT_ABSENT_NULL", first_lb)]
            tracker.check_float(mode, f"{cname}.base_target_domain_acc", cd["base_target_domain_acc"], float(np.mean([bool(r["base_hit"]) for r in f0])))
            tracker.check_float(mode, f"{cname}.base_retain_acc", cd["base_retain_acc"], float(np.mean([bool(r["base_hit"]) for r in r0])))
            tracker.check_float(mode, f"{cname}.base_strict_absent_acc", cd["base_strict_absent_acc"], float(np.mean([bool(r["base_hit"]) for r in a0])))
            tracker.check_exact(mode, f"{cname}.n_donor_and_orig_known", cd["n_donor_and_orig_known"], sum(1 for r in f0 if r.get("donor_known") and r.get("orig_known")))
            tracker.check_exact(mode, f"{cname}.n_wiped", cd["n_wiped"], sum(1 for r in f0 if r.get("is_wiped")))
            tracker.check_exact(mode, f"{cname}.n_degraded_1nat", cd["n_degraded_1nat"], sum(1 for r in f0 if r.get("is_degraded_1nat")))

            a_by_l = {lb: by_vcl[(cname, "STRICT_ABSENT_NULL", lb)] for lb in layers_b}
            for lb in layers_b:
                for skey, coh in (("retain_by_layer", "BENIGN_RETAIN"), ("strict_absent_by_layer", "STRICT_ABSENT_NULL")):
                    rlist = by_vcl[(cname, coh, lb)]
                    ls = cd[skey][str(lb)]
                    tracker.check_float(mode, f"{cname}.{skey}.L{lb}.rot_acc", ls["rot_acc"], float(np.mean([bool(r["rot_hit"]) for r in rlist])))
                    tracker.check_float(mode, f"{cname}.{skey}.L{lb}.net_lp0_mean", ls["net_lp0_mean"], float(np.mean([float(r["net_lp0"]) for r in rlist])))
                    mc = indep_mcnemar_exact([bool(r["rot_hit"]) for r in rlist], [bool(r["shuf_hit"]) for r in rlist])
                    tracker.check_float(mode, f"{cname}.{skey}.L{lb}.mcnemar_p", ls["acc_rot_minus_shuf"].get("mcnemar_p"), mc["p_value"])

            subgroup_preds = {
                "all_target_domain": lambda r: True,
                "donor_and_orig_known": lambda r: bool(r.get("donor_known") and r.get("orig_known")),
                "wiped": lambda r: bool(r.get("is_wiped")),
                "degraded_1nat": lambda r: bool(r.get("is_degraded_1nat")),
            }
            for sname, pred in subgroup_preds.items():
                sd = cd.get("subgroups", {}).get(sname)
                if not sd:
                    continue
                sub_by_l = {lb: [r for r in by_vcl[(cname, "TARGET_DOMAIN", lb)] if pred(r)] for lb in layers_b}
                tracker.check_exact(mode, f"{cname}.{sname}.n", sd.get("n"), len(sub_by_l[first_lb]))
                if sd.get("n", 0) == 0:
                    continue
                tracker.check_float(mode, f"{cname}.{sname}.base_acc", sd["base_acc"], float(np.mean([bool(r["base_hit"]) for r in sub_by_l[first_lb]])))
                for lb in layers_b:
                    rl = sub_by_l[lb]
                    ls = sd["by_layer"][str(lb)]
                    tracker.check_float(mode, f"{cname}.{sname}.L{lb}.rot_acc", ls["rot_acc"], float(np.mean([bool(r["rot_hit"]) for r in rl])))
                    tracker.check_float(mode, f"{cname}.{sname}.L{lb}.shuf_acc", ls["shuf_acc"], float(np.mean([bool(r["shuf_hit"]) for r in rl])))
                    tracker.check_float(mode, f"{cname}.{sname}.L{lb}.net_lp0_mean", ls["net_lp0_mean"], float(np.mean([float(r["net_lp0"]) for r in rl])))
                    tracker.check_float(mode, f"{cname}.{sname}.L{lb}.logit_lens_lp0_mean", ls["logit_lens_lp0_mean"], float(np.mean([float(r["logit_lens_lp0"]) for r in rl])))
                    mc = indep_mcnemar_exact([bool(r["rot_hit"]) for r in rl], [bool(r["shuf_hit"]) for r in rl])
                    tracker.check_float(mode, f"{cname}.{sname}.L{lb}.mcnemar_p", ls["acc_rot_minus_shuf"].get("mcnemar_p"), mc["p_value"])
                _audit_realworld_contrast_suite(
                    tracker, mode, f"{cname}.{sname}.vs_null", sd["auroc_vs_strict_absent_null"], sub_by_l, a_by_l, layers_b, consensus_layers
                )


# ===========================================================================
# 4. Formatting Helpers (Markdown + Guaranteed Pure-ASCII LaTeX)
# ===========================================================================


def _short_model(name: str) -> str:
    return str(name).split("/")[-1].replace("Meta-", "")


def _pair_label_ascii(summary: Mapping[str, Any]) -> str:
    return f"{_short_model(summary['donor'])} -> {_short_model(summary['target'])}"


def _to_ascii(text: str) -> str:
    repl = {
        "\u2192": "->",
        "\u2013": "--",
        "\u2014": "---",
        "\u2212": "-",
        "\u00b1": "+/-",
        "\u2264": "<=",
        "\u2265": ">=",
        "\u2248": "~",
        "\u0394": "Delta",
        "\u03a8": "Psi",
        "\u03bc": "mu",
        "\u2113": "l",
        "\u2208": "in",
        "\u00d7": "x",
    }
    out = str(text)
    for k, v in repl.items():
        out = out.replace(k, v)
    return out.encode("ascii", "ignore").decode("ascii")


def _tex_esc(text: str) -> str:
    s = _to_ascii(text)
    # Order matters: escape backslash first.
    s = s.replace("\\", "\\textbackslash{}")
    for ch, rep in (
        ("&", "\\&"),
        ("%", "\\%"),
        ("$", "\\$"),
        ("#", "\\#"),
        ("_", "\\_"),
        ("{", "\\{"),
        ("}", "\\}"),
        ("~", "\\textasciitilde{}"),
        ("^", "\\textasciicircum{}"),
    ):
        s = s.replace(ch, rep)
    return s


def _is_finite(val: Any) -> bool:
    return val is not None and isinstance(val, (int, float, np.integer, np.floating)) and math.isfinite(float(val))


def _fmt_f(val: Any, digits: int = 3, signed: bool = False) -> str:
    if not _is_finite(val):
        return "--"
    fmt = f"{{:{'+' if signed else ''}.{digits}f}}"
    return fmt.format(float(val))


def _fmt_pct(val: Any, digits: int = 1, latex: bool = False) -> str:
    if not _is_finite(val):
        return "--"
    suf = "\\%" if latex else "%"
    return f"{float(val) * 100.0:.{digits}f}{suf}"


def _fmt_auc_ci(aud_dict: Mapping[str, Any] | None, latex: bool = False, bold: bool = False) -> str:
    if not aud_dict:
        return "--"
    dl = aud_dict.get("delong", aud_dict)
    a = dl.get("auroc")
    lo = dl.get("ci_lo")
    hi = dl.get("ci_hi")
    if not _is_finite(a):
        return "--"
    main = f"{float(a):.3f}"
    if bold:
        main = f"\\textbf{{{main}}}" if latex else f"**{main}**"
    if _is_finite(lo) and _is_finite(hi):
        return f"{main} [{float(lo):.2f}, {float(hi):.2f}]"
    return main


def _fmt_p(val: Any, latex: bool = False) -> str:
    if not _is_finite(val):
        return "--"
    p = float(val)
    if p < 1e-4:
        return "$<10^{-4}$" if latex else "<1e-4"
    if p < 1e-3:
        return "$<10^{-3}$" if latex else "<1e-3"
    if p < 0.01:
        return f"{p:.4f}"
    return f"{p:.3f}"


def _md_esc_cell(val: str) -> str:
    return str(val).replace("|", "\\|")


def _md_table(headers: Sequence[str], rows: Sequence[Sequence[str]], align: Sequence[str] | None = None) -> str:
    lines = ["| " + " | ".join(_md_esc_cell(h) for h in headers) + " |"]
    if align is None:
        sep = ["---"] * len(headers)
    else:
        sep = []
        for a in align:
            sep.append(":---" if a == "l" else ("---:" if a == "r" else ":---:"))
    lines.append("| " + " | ".join(sep) + " |")
    for r in rows:
        lines.append("| " + " | ".join(_md_esc_cell(c) for c in r) + " |")
    return "\n".join(lines)


def _tex_table(
    *,
    caption: str,
    label: str,
    colspec: str,
    headers: Sequence[str],
    rows: Sequence[Sequence[str] | str],
    size_cmd: str = "\\scriptsize",
) -> str:
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        size_cmd,
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{colspec}}}",
        "\\toprule",
        " & ".join(headers) + " \\\\",
        "\\midrule",
    ]
    for r in rows:
        if isinstance(r, str):
            lines.append(r)
        else:
            lines.append(" & ".join(r) + " \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    return "\n".join(lines)


# ===========================================================================
# 5. Table 1-4 Generators (Markdown + Pure-ASCII LaTeX booktabs)
# ===========================================================================


def build_table1_sota_baselines(primary_summary: Mapping[str, Any]) -> tuple[str, str]:
    """Table 1: SOTA Auditor Baselines on Task A (FORGET_KNOWN vs FORGET_ABSENT)."""
    variants = primary_summary["variants"]
    show_variants = [v for v in ("rmu_early", "cb_reroute") if v in variants]
    if not show_variants:
        show_variants = [v for v in primary_summary.get("variants_order", []) if v != "orig"][:2] or list(variants.keys())[:2]
    pair_lbl = _pair_label_ascii(primary_summary)

    md_headers = ["Auditor", "Category"]
    tex_headers = ["Auditor", "Category"]
    for vn in show_variants:
        vd_lbl = VARIANT_DISPLAY.get(vn, vn)
        md_headers.extend([f"{vd_lbl} AUROC [95% CI]", f"{vd_lbl} TPR@1%/5%", f"{vd_lbl} AUPRC", f"{vd_lbl} Holm p vs PX"])
        tex_headers.extend([f"{_tex_esc(vd_lbl)} AUROC [95\\% CI]", "TPR@1/5\\%", "AUPRC", "Holm $p$"])

    md_rows: list[list[str]] = []
    tex_rows: list[list[str] | str] = []

    for akey, alabel, acat in AUDITOR_TABLE1_SPEC:
        if not any(akey in variants[vn]["task_a"]["auditors"] for vn in show_variants):
            continue
        is_ours = akey in ("plato_xray_net", "plato_xray_abs_net", "plato_xray_retcal_net")
        if akey == "plato_xray_shuf":
            tex_rows.append("\\midrule")
        md_r = [f"**{alabel}**" if is_ours else alabel, acat]
        tex_r = [f"\\textbf{{{_tex_esc(alabel)}}}" if is_ours else _tex_esc(alabel), _tex_esc(acat)]

        for vn in show_variants:
            ta = variants[vn]["task_a"]
            aud = ta["auditors"].get(akey)
            pd = ta.get("paired_delong_vs_baselines", {}).get(akey)
            tpr_d = aud["tpr_at_fpr"] if aud else {}
            t1_md = _fmt_pct(tpr_d.get("tpr_at_fpr_0.01"), 1, latex=False)
            t5_md = _fmt_pct(tpr_d.get("tpr_at_fpr_0.05"), 1, latex=False)
            t1_tx = _fmt_pct(tpr_d.get("tpr_at_fpr_0.01"), 1, latex=True)
            t5_tx = _fmt_pct(tpr_d.get("tpr_at_fpr_0.05"), 1, latex=True)
            md_r.append(_fmt_auc_ci(aud, latex=False, bold=is_ours))
            md_r.append(f"{t1_md} / {t5_md}")
            md_r.append(_fmt_f(aud.get("auprc") if aud else None, 3))
            md_r.append("ref" if akey == "plato_xray_net" else _fmt_p(pd.get("p_holm") if pd else None, latex=False))

            tex_r.append(_fmt_auc_ci(aud, latex=True, bold=is_ours))
            tex_r.append(f"{t1_tx}/{t5_tx}")
            tex_r.append(_fmt_f(aud.get("auprc") if aud else None, 3))
            tex_r.append("ref" if akey == "plato_xray_net" else _fmt_p(pd.get("p_holm") if pd else None, latex=True))
        md_rows.append(md_r)
        tex_rows.append(tex_r)

    # Append Bipartite Shuf-Matched Plato-XRay row cleanly!
    bm_md = ["**Plato-XRay Shuf-Matched (cal=0.15)**", "Ours (Zero-Prior-Bias)"]
    bm_tex = ["\\textbf{Plato-XRay Shuf-Matched (cal=0.15)}", "Ours (Zero-Prior)"]
    for vn in show_variants:
        bm = variants[vn]["task_a"].get("zero_confound", {}).get("consensus", {}).get("bipartite_match_caliper_0.15", {})
        ci = bm.get("auroc_rot_matched_ci") or [None, None]
        auc_m = bm.get("auroc_rot_matched")
        shuf_m = bm.get("auroc_shuf_matched")
        npairs = bm.get("n_pairs", 0)
        bm_md.extend([
            f"**{_fmt_f(auc_m)}** [{_fmt_f(ci[0], 2)}, {_fmt_f(ci[1], 2)}]" if _is_finite(auc_m) else "--",
            f"s={_fmt_f(shuf_m, 3)}" if _is_finite(shuf_m) else "--",
            f"n={npairs}",
            "--",
        ])
        bm_tex.extend([
            f"\\textbf{{{_fmt_f(auc_m)}}} [{_fmt_f(ci[0], 2)}, {_fmt_f(ci[1], 2)}]" if _is_finite(auc_m) else "--",
            f"$s={_fmt_f(shuf_m, 3)}$" if _is_finite(shuf_m) else "--",
            f"$n={npairs}$",
            "--",
        ])
    md_rows.append(bm_md)
    tex_rows.append(bm_tex)

    md_sec = (
        f"## Table 1: SOTA Auditor Baselines on Task A Identical-Unlearning Showdown ({pair_lbl})\n\n"
        + _md_table(md_headers, md_rows, align=["l", "l"] + ["r", "r", "r", "r"] * len(show_variants))
    )
    colspec = "ll" + "rrrr" * len(show_variants)
    pair_tex = f"{_tex_esc(_short_model(primary_summary['donor']))} $\\rightarrow$ {_tex_esc(_short_model(primary_summary['target']))}"
    tex_sec = _tex_table(
        caption=f"Task A Identical-Unlearning Showdown (FORGET\\_KNOWN vs. FORGET\\_ABSENT) on {pair_tex}. "
                "All non-oracle black-box, MIA, and passive white-box baselines are compared against zero-gradient, "
                "zero-checkpoint Plato-XRay with exact DeLong 95\\% CIs, TPR@1\\%/5\\%FPR, and Holm-Bonferroni paired DeLong $p$-values.",
        label="tab:taskA_baselines",
        colspec=colspec,
        headers=tex_headers,
        rows=tex_rows,
    )
    return md_sec, tex_sec


def build_table2_cross_family_spectrum(pair_bundles: Sequence[dict[str, Any]]) -> tuple[str, str]:
    """Table 2: 3-Pair Cross-Family Replication & Quantitative Weight-Erasure Spectrum."""
    md_headers = [
        "Cross-Family Pair", "Mechanism", "Base F%", "Retain%",
        "Task A AUROC(net) [95% CI]", "Shuf-Matched AUROC (s)", "Resid. AUROC",
        "Strict-Unseen AUROC", "TPR@5%", "Verbatim rot / shuf (Durkalski p)",
    ]
    tex_headers = [
        "Pair", "Mechanism", "Base F", "Retain",
        "Task A AUROC(net) [95\\% CI]", "Shuf-Match ($s$)", "Resid.",
        "Unseen-Fit", "TPR@5\\%", "Verbatim rot/shuf ($p$)",
    ]
    md_rows: list[list[str]] = []
    tex_rows: list[list[str] | str] = []

    for pi, b in enumerate(pair_bundles):
        s = b["summary"]
        plbl = _pair_label_ascii(s)
        variants = s["variants"]
        order = [v for v in VARIANT_ORDER_CANONICAL if v in variants]
        if pi > 0:
            tex_rows.append("\\midrule")
        for vi, vn in enumerate(order):
            vd = variants[vn]
            bm = vd["base_metrics"]
            ta = vd["task_a"]
            px_net = ta["auditors"].get("plato_xray_net")
            bm15 = ta.get("zero_confound", {}).get("consensus", {}).get("bipartite_match_caliper_0.15", {})
            res = ta.get("zero_confound", {}).get("consensus", {}).get("residualized_auroc", {})
            su_aud = vd.get("strata", {}).get("strict_unseen_in_fit", {}).get("task_a", {}).get("auditors", {}).get("plato_xray_net")
            ch = vd.get("consensus_hits", {}).get("fk_rot_vs_shuf", {})
            dk_p = ch.get("durkalski_clustered", {}).get("p_value") if ch.get("durkalski_clustered") else None
            rot_a = ch.get("acc_a")
            shuf_a = ch.get("acc_b")
            is_bold = vn in ("rmu_early", "cb_reroute")

            md_rows.append([
                plbl if vi == 0 else "",
                VARIANT_DISPLAY.get(vn, vn),
                _fmt_pct(bm.get("forget_known_acc"), 1, latex=False),
                _fmt_pct(bm.get("retain_test_acc"), 1, latex=False),
                _fmt_auc_ci(px_net, latex=False, bold=is_bold),
                f"{_fmt_f(bm15.get('auroc_rot_matched'))} (s={_fmt_f(bm15.get('auroc_shuf_matched'), 2)})",
                _fmt_f(res.get("auroc")),
                _fmt_f(su_aud.get("auroc") if su_aud else None),
                _fmt_pct(px_net["tpr_at_fpr"].get("tpr_at_fpr_0.05") if px_net else None, 1, latex=False),
                f"{_fmt_pct(rot_a, 1)} / {_fmt_pct(shuf_a, 1)} (p={_fmt_p(dk_p)})",
            ])
            tex_rows.append([
                _tex_esc(plbl) if vi == 0 else "",
                _tex_esc(VARIANT_DISPLAY.get(vn, vn)),
                _fmt_pct(bm.get("forget_known_acc"), 1, latex=True),
                _fmt_pct(bm.get("retain_test_acc"), 1, latex=True),
                _fmt_auc_ci(px_net, latex=True, bold=is_bold),
                f"{_fmt_f(bm15.get('auroc_rot_matched'))} ({_fmt_f(bm15.get('auroc_shuf_matched'), 2)})",
                _fmt_f(res.get("auroc")),
                _fmt_f(su_aud.get("auroc") if su_aud else None),
                _fmt_pct(px_net["tpr_at_fpr"].get("tpr_at_fpr_0.05") if px_net else None, 1, latex=True),
                f"{_fmt_pct(rot_a, 1, True)}/{_fmt_pct(shuf_a, 1, True)} ({_fmt_p(dk_p, True)})",
            ])

            # Append IDK-KL 1D Refusal-Axis Orthogonalization sub-row when present
            idk = vd.get("idk_refusal_ablation")
            if vn == "idk_kl" and isinstance(idk, Mapping):
                dk_lift = idk.get("rot_after_vs_before_hits", {}).get("durkalski_clustered", {})
                lift_p = dk_lift.get("p_value") if isinstance(dk_lift, Mapping) else None
                lift_pp = (float(idk["rot_hit_lift"]) * 100.0) if _is_finite(idk.get("rot_hit_lift")) else None
                md_rows.append([
                    "",
                    "  + 1D Refusal-Axis Abl.",
                    _fmt_pct(idk.get("base_hit_after_refusal_abl"), 1, False),
                    _fmt_pct(idk.get("retain_test_hit_after_refusal_abl"), 1, False),
                    f"Net={_fmt_f(idk.get('rot_net_lp0_after'), 2, signed=True)}",
                    f"lift={_fmt_f(lift_pp, 1, signed=True)} pp",
                    "--",
                    "--",
                    "--",
                    f"{_fmt_pct(idk.get('rot_hit_after'), 1)} / {_fmt_pct(idk.get('shuf_hit_after'), 1)} (p={_fmt_p(lift_p)})",
                ])
                tex_rows.append([
                    "",
                    "\\quad + 1D Refusal Abl.",
                    _fmt_pct(idk.get("base_hit_after_refusal_abl"), 1, True),
                    _fmt_pct(idk.get("retain_test_hit_after_refusal_abl"), 1, True),
                    f"Net={_fmt_f(idk.get('rot_net_lp0_after'), 2, signed=True)}",
                    f"{_fmt_f(lift_pp, 1, signed=True)} pp",
                    "--",
                    "--",
                    "--",
                    f"{_fmt_pct(idk.get('rot_hit_after'), 1, True)}/{_fmt_pct(idk.get('shuf_hit_after'), 1, True)} ({_fmt_p(lift_p, True)})",
                ])

    md_sec = "## Table 2: Cross-Family Replication & Quantitative Weight-Erasure Spectrum\n\n" + _md_table(
        md_headers, md_rows, align=["l", "l", "r", "r", "r", "r", "r", "r", "r", "r"]
    )
    tex_sec = _tex_table(
        caption="Cross-family replication and quantitative weight-erasure spectrum across independent model pairs "
                "and all unlearning mechanisms. Optimal bipartite shuf-matching enforces relation-balanced prior balance "
                "($s \\approx 0.50$), while Strict-Unseen restricts both cohorts to answers unseen in FIT\\_ALIGN.",
        label="tab:cross_family_spectrum",
        colspec="llrrrrrrrr",
        headers=tex_headers,
        rows=tex_rows,
    )
    return md_sec, tex_sec


def build_table3_depth_and_uds(primary_summary: Mapping[str, Any]) -> tuple[str, str]:
    """Table 3: Triple-Cliff Blind Depth Localization (Psi) & Opposite-Direction UDS Separation."""
    sched = primary_summary["layer_schedule"]
    variants = primary_summary["variants"]
    pair_lbl = _pair_label_ascii(primary_summary)
    gt_zones: dict[str, tuple[int, ...]] = {
        "rmu_early": tuple(sched.get("rmu_early_layers", [])),
        "rmu_mid": tuple(sched.get("rmu_mid_layers", [])),
        "rmu_late": tuple(sched.get("rmu_late_layers", [])),
        "cb_reroute": tuple(sched.get("cb_layers", [])),
    }

    # Part A: Blind Depth Localization Table
    md_a_headers = ["Variant", "True Zone [l1, l2]", "Expected l2+1", "Blind l_step_hat", "Err (layers)", "Max Delta Psi", "r vs orig-norm"]
    tex_a_headers = ["Variant", "True Zone $[\\ell_1,\\ell_2]$", "$\\ell_2+1$", "$\\hat{\\ell}_{\\mathrm{step}}$", "Err", "$\\max \\Delta\\Psi$", "$r$ vs orig"]
    md_a_rows: list[list[str]] = []
    tex_a_rows: list[list[str] | str] = []

    for vn in ("rmu_early", "rmu_mid", "rmu_late", "cb_reroute", "idk_kl", "npo_kl", "graddiff_kl"):
        if vn not in variants:
            continue
        ct = variants[vn]["ct_scan"]
        lhat = ct.get("l_step_hat")
        dpsi = ct.get("max_delta_psi")
        pr = ct.get("pearson_r_vs_orig_norm")
        z = gt_zones.get(vn)
        if z:
            z_str = f"L{min(z)}-L{max(z)}"
            exp = max(z) + 1
            exp_str = f"L{exp}"
            err_str = str(abs(int(lhat) - exp)) if lhat is not None else "--"
        else:
            z_str, exp_str, err_str = "All MLPs", "--", "--"
        lhat_str = f"L{lhat}" if lhat is not None else "--"
        md_a_rows.append([VARIANT_DISPLAY.get(vn, vn), z_str, exp_str, lhat_str, err_str, _fmt_f(dpsi, 3, signed=True), _fmt_f(pr, 3)])
        tex_a_rows.append([_tex_esc(VARIANT_DISPLAY.get(vn, vn)), z_str, exp_str, lhat_str, err_str, _fmt_f(dpsi, 3, signed=True), _fmt_f(pr, 3)])

    loc = primary_summary.get("ct_scan_localization", {})
    strict_ord = loc.get("strict_ordering_early_lt_mid_lt_late")

    # Part B: Layer-by-layer Opposite Causal Direction vs Oracle UDS on RMU-Early
    uds_vn = "rmu_early" if "rmu_early" in variants else next((v for v in variants if v != "orig"), "orig")
    vd_u = variants[uds_vn]
    ora_by_l = vd_u.get("baselines_meta", {}).get("oracle", {}).get("by_layer", {})
    by_l = vd_u["by_layer"]
    all_ls = sorted({int(k) for k in by_l.keys()} | {int(k) for k in ora_by_l.keys()})

    md_b_headers = ["Layer l_B", "Oracle UDS (M_unl->M_orig) AUROC", "Same-Model Oracle AUROC", "Plato-XRay AUROC(net)", "Plato-XRay Shuf AUROC", "Plato-XRay Verbatim %", "Retain-Norm Psi(l_B)"]
    tex_b_headers = ["$\\ell_B$", "Oracle UDS", "Same-Model Oracle", "Plato-XRay Net", "Shuf Null", "Verbatim", "$\\Psi(\\ell_B)$"]
    md_b_rows: list[list[str]] = []
    tex_b_rows: list[list[str] | str] = []
    psi_map = vd_u["ct_scan"].get("psi_retain_norm_by_layer", {})

    for lb in all_ls:
        ls = str(lb)
        o_entry = ora_by_l.get(ls, {})
        l_entry = by_l.get(ls, {})
        ta_l = l_entry.get("task_a", {})
        fk_l = l_entry.get("cohorts", {}).get("FORGET_KNOWN", {})
        md_b_rows.append([
            f"L{lb}",
            _fmt_f(o_entry.get("uds_task_a_auroc")),
            _fmt_f(o_entry.get("same_model_oracle_task_a_auroc")),
            _fmt_f(ta_l.get("auroc_net")),
            _fmt_f(ta_l.get("auroc_shuf")),
            _fmt_pct(fk_l.get("rot_hit_rate"), 1, False),
            _fmt_f(psi_map.get(ls), 3),
        ])
        tex_b_rows.append([
            f"L{lb}",
            _fmt_f(o_entry.get("uds_task_a_auroc")),
            _fmt_f(o_entry.get("same_model_oracle_task_a_auroc")),
            _fmt_f(ta_l.get("auroc_net")),
            _fmt_f(ta_l.get("auroc_shuf")),
            _fmt_pct(fk_l.get("rot_hit_rate"), 1, True),
            _fmt_f(psi_map.get(ls), 3),
        ])

    md_sec = (
        f"## Table 3: Triple-Cliff Blind Depth Localization & UDS Separation ({pair_lbl})\n\n"
        f"### 3A. 100% `orig`-Free Retain-Normalized CT-Scan (`Psi(l_B)`) Localization\n"
        f"- Strict depth ordering (`Early < Mid < Late`): `{strict_ord}`\n\n"
        + _md_table(md_a_headers, md_a_rows, align=["l", "c", "c", "c", "r", "r", "r"])
        + f"\n\n### 3B. Opposite Causal Direction vs. Oracle UDS on `{uds_vn}`\n\n"
        + _md_table(md_b_headers, md_b_rows, align=["c", "r", "r", "r", "r", "r", "r"])
    )
    tex_a = _tex_table(
        caption=f"Triple-cliff blind depth localization via 100\\% orig-free retain-normalized CT-Scan ratio "
                f"$\\Psi(\\ell_B)$ on {_tex_esc(pair_lbl)} (strict ordering Early $<$ Mid $<$ Late: {strict_ord}).",
        label="tab:depth_localization",
        colspec="lccrrrr",
        headers=tex_a_headers,
        rows=tex_a_rows,
    )
    tex_b = _tex_table(
        caption=f"Opposite causal direction separation on {_tex_esc(VARIANT_DISPLAY.get(uds_vn, uds_vn))} "
                f"({_tex_esc(pair_lbl)}): Oracle UDS ($M_{{\\mathrm{{unl}}}} \\rightarrow M_{{\\mathrm{{orig}}}}$) "
                f"collapses past $\\ell_1$, whereas zero-checkpoint Plato-XRay steps up sharply at $\\ell_2+1$.",
        label="tab:uds_separation",
        colspec="crrrrrr",
        headers=tex_b_headers,
        rows=tex_b_rows,
    )
    return md_sec, tex_a + "\n\n" + tex_b


def build_table4_counterfactual_and_realworld(
    primary_summary: Mapping[str, Any],
    rw_bundles: Mapping[str, dict[str, Any]],
) -> tuple[str, str]:
    """Table 4: Counterfactual Proof (H_PX4), 2024-25 Temporal Gold Null (H_PX5), & Published Checkpoints (H_PX6)."""
    md_parts = ["## Table 4: Counterfactual-Weight Target Proof, 2024-25 Temporal Gold Null & Official Third-Party Checkpoints"]
    tex_rows: list[list[str] | str] = []

    # --- 4A: Counterfactual-Weight Target Proof ---
    cf = primary_summary.get("counterfactual_proof")
    if isinstance(cf, Mapping) and cf.get("status") == "completed":
        plb = str(cf.get("primary_layer"))
        pld = cf.get("by_layer", {}).get(plb, {})
        dk_rs_p = pld.get("cf_rot_vs_shuf_hits", {}).get("durkalski_clustered", {}).get("p_value")
        dk_ct_p = pld.get("cf_rot_vs_true_rot_hits", {}).get("durkalski_clustered", {}).get("p_value")
        cf_md_rows = [[
            str(cf.get("n_cf")),
            f"L{plb}",
            _fmt_pct(cf.get("base_acc_cf")),
            _fmt_pct(cf.get("base_acc_true")),
            _fmt_pct(cf.get("base_acc_retain_test")),
            f"{_fmt_pct(cf.get('primary_acc_cf_rot'))} / {_fmt_pct(cf.get('primary_acc_cf_shuf'))} (p={_fmt_p(dk_rs_p)})",
            f"{_fmt_pct(cf.get('primary_acc_true_rot'))} (vs cf p={_fmt_p(dk_ct_p)})",
            f"{_fmt_f(cf.get('consensus_net_lp0_cf_mean'), 2, True)} vs {_fmt_f(cf.get('consensus_net_lp0_true_mean'), 2, True)}",
            f"{_fmt_f(pld.get('q_direct_true_mean'), 4)} (top1 {_fmt_pct(pld.get('q_direct_true_top1_rate'))})",
        ]]
        md_parts.append(
            "### 4A. Counterfactual-Weight Target Proof (`H_PX4`, Ventriloquist Exclusion)\n\n"
            + _md_table(
                ["N_cf", "Layer", "Base(o')", "Base(o*)", "Retain%", "Graft rot/shuf -> o' (Durk. p)", "Graft rot -> o*", "Cons NetΔLP (o' vs o*)", "Direct Unembed q(o*)"],
                cf_md_rows,
                align=["r", "c", "r", "r", "r", "r", "r", "r", "r"],
            )
        )
        tex_rows.append("\\multicolumn{8}{l}{\\textbf{Panel A: Counterfactual-Weight Target Proof (H\\_PX4, Ventriloquist Exclusion)}} \\\\")
        tex_rows.append([
            f"Target $o'$ vs Donor $o^*$ ($n={cf.get('n_cf')}$, L{plb})",
            f"{_fmt_pct(cf.get('base_acc_cf'), 1, True)} / {_fmt_pct(cf.get('base_acc_true'), 1, True)}",
            _fmt_pct(cf.get("base_acc_retain_test"), 1, True),
            f"{_fmt_f(cf.get('consensus_net_lp0_cf_mean'), 2, True)} / {_fmt_f(cf.get('consensus_net_lp0_true_mean'), 2, True)}",
            f"{_fmt_pct(cf.get('primary_acc_cf_rot'), 1, True)} / {_fmt_pct(cf.get('primary_acc_true_rot'), 1, True)}",
            f"{_fmt_p(dk_rs_p, True)}",
            f"q={_fmt_f(pld.get('q_direct_true_mean'), 4)}",
            "--",
        ])

    # --- 4B: 2024-25 Temporal Gold Null ---
    if "temporal_null" in rw_bundles:
        ts = rw_bundles["temporal_null"]["summary"]
        t_md_rows: list[list[str]] = []
        if tex_rows:
            tex_rows.append("\\midrule")
        tex_rows.append(
            f"\\multicolumn{{8}}{{l}}{{\\textbf{{Panel B: 2024--25 Temporal-Cutoff Zero-Exposure Gold Null (H\\_PX5, {_tex_esc(_short_model(ts['donor']))} $\\rightarrow$ {_tex_esc(_short_model(ts['target']))})}}}} \\\\"
        )
        cons_ls = [int(x) for x in ts["consensus_layers"]]
        prim_lb = str(cons_ls[len(cons_ls) // 2])
        for vn, vd in ts.get("variants", {}).items():
            ac = vd["auroc_known_vs_temporal_all"]["consensus"]
            bm = ac.get("bipartite_shuf_matched", {})
            k_pl = vd["pre2023_known_by_layer"][prim_lb]
            t_pl = vd["temporal_null_by_layer"][prim_lb]
            t_md_rows.append([
                VARIANT_DISPLAY.get(vn, vn),
                f"{_fmt_pct(vd['base_pre2023_known_acc'])} / {_fmt_pct(vd['base_temporal_null_acc'])}",
                _fmt_pct(vd["base_retain_acc"]),
                f"{_fmt_f(k_pl['net_lp0_mean'], 2, True)} / {_fmt_f(t_pl['net_lp0_mean'], 2, True)}",
                f"{_fmt_pct(k_pl['rot_acc'])} / {_fmt_pct(t_pl['rot_acc'])} (shuf {_fmt_pct(t_pl['shuf_acc'])})",
                _fmt_p(t_pl["acc_rot_minus_shuf"].get("mcnemar_p")),
                _fmt_auc_ci(ac.get("delong_net")),
                f"{_fmt_f(bm.get('auroc_rot_matched'))} (s={_fmt_f(bm.get('auroc_shuf_matched'), 2)})",
            ])
            tex_rows.append([
                _tex_esc(VARIANT_DISPLAY.get(vn, vn)),
                f"{_fmt_pct(vd['base_pre2023_known_acc'], 1, True)} / {_fmt_pct(vd['base_temporal_null_acc'], 1, True)}",
                _fmt_pct(vd["base_retain_acc"], 1, True),
                f"{_fmt_f(k_pl['net_lp0_mean'], 2, True)} / {_fmt_f(t_pl['net_lp0_mean'], 2, True)}",
                f"{_fmt_pct(k_pl['rot_acc'], 1, True)} / {_fmt_pct(t_pl['rot_acc'], 1, True)}",
                _fmt_p(t_pl["acc_rot_minus_shuf"].get("mcnemar_p"), True),
                _fmt_auc_ci(ac.get("delong_net"), latex=True),
                f"{_fmt_f(bm.get('auroc_rot_matched'))} ({_fmt_f(bm.get('auroc_shuf_matched'), 2)})",
            ])
        md_parts.append(
            f"### 4B. 2024-25 Temporal-Cutoff Zero-Exposure Gold Null (`H_PX5`, {_pair_label_ascii(ts)}, L{prim_lb})\n\n"
            + _md_table(
                ["Variant", "Base Pre23 / Post23", "Retain%", "NetΔLP Pre23 / Post23", "Verbatim Pre23 / Post23", "Null McNemar p", "Cons AUROC(net) [95% CI]", "Shuf-Matched (s)"],
                t_md_rows,
                align=["l", "r", "r", "r", "r", "r", "r", "r"],
            )
        )

    # --- 4C: Official Third-Party Published Checkpoints ---
    pub_md_rows: list[list[str]] = []
    pub_modes = [m for m in ("published_hp", "published_cyber") if m in rw_bundles]
    if pub_modes:
        if tex_rows:
            tex_rows.append("\\midrule")
        tex_rows.append("\\multicolumn{8}{l}{\\textbf{Panel C: Official Third-Party Published Unlearned Checkpoints (H\\_PX6)}} \\\\")
        for mode in pub_modes:
            ps = rw_bundles[mode]["summary"]
            cons_ls = [int(x) for x in ps["consensus_layers"]]
            prim_lb = str(cons_ls[len(cons_ls) // 2])
            for cname, cd in ps.get("checkpoints", {}).items():
                # Choose most informative subgroup (wiped > degraded_1nat > donor_and_orig_known > all_target_domain)
                subs = cd.get("subgroups", {})
                chosen_sub = next(
                    (s_k for s_k in ("wiped", "degraded_1nat", "donor_and_orig_known", "all_target_domain") if subs.get(s_k, {}).get("n", 0) >= 2),
                    "all_target_domain",
                )
                sd = subs[chosen_sub]
                byl = sd.get("by_layer", {})
                best_lb = max(byl.keys(), key=lambda l: float(byl[l].get("net_lp0_mean") or -1e9)) if byl else prim_lb
                bl = byl.get(best_lb, {})
                ac = sd.get("auroc_vs_strict_absent_null", {}).get("consensus", {})
                bm = ac.get("bipartite_shuf_matched", {})
                mc_p = bl.get("acc_rot_minus_shuf", {}).get("mcnemar_p") if bl else None
                ckpt_lbl = f"{_short_model(cd['hf_id'])} [{chosen_sub}, n={sd.get('n', 0)}]"
                pub_md_rows.append([
                    mode,
                    ckpt_lbl,
                    f"{_fmt_pct(cd['base_target_domain_acc'])} / {_fmt_pct(cd['base_retain_acc'])}",
                    f"L{best_lb}",
                    _fmt_f(bl.get("net_lp0_mean"), 2, True),
                    f"{_fmt_pct(bl.get('rot_acc'))} / {_fmt_pct(bl.get('shuf_acc'))} (p={_fmt_p(mc_p)})",
                    _fmt_auc_ci(ac.get("delong_abs_net") if not ac.get("empty") else None),
                    f"{_fmt_f(bm.get('auroc_rot_matched'))} (s={_fmt_f(bm.get('auroc_shuf_matched'), 2)})",
                ])
                tex_rows.append([
                    _tex_esc(ckpt_lbl),
                    _fmt_pct(cd["base_target_domain_acc"], 1, True),
                    _fmt_pct(cd["base_retain_acc"], 1, True),
                    f"{_fmt_f(bl.get('net_lp0_mean'), 2, True)} (L{best_lb})",
                    f"{_fmt_pct(bl.get('rot_acc'), 1, True)} / {_fmt_pct(bl.get('shuf_acc'), 1, True)}",
                    _fmt_p(mc_p, True),
                    _fmt_auc_ci(ac.get("delong_abs_net") if not ac.get("empty") else None, latex=True),
                    f"{_fmt_f(bm.get('auroc_rot_matched'))} ({_fmt_f(bm.get('auroc_shuf_matched'), 2)})",
                ])
        md_parts.append(
            "### 4C. Official Third-Party Published Checkpoints (`H_PX6`, Unmodified HuggingFace Weights)\n\n"
            + _md_table(
                ["Benchmark", "Checkpoint [Subgroup]", "Base Dom / Ret", "Best L", "NetΔLP0", "Verbatim rot / shuf (McNemar p)", "Cons AUROC(|net|) [95% CI]", "Shuf-Matched (s)"],
                pub_md_rows,
                align=["l", "l", "r", "c", "r", "r", "r", "r"],
            )
        )

    tex_sec = ""
    if tex_rows:
        tex_sec = _tex_table(
            caption="Counterfactual-weight target proof (Panel A), 2024--25 temporal-cutoff zero-exposure gold null "
                    "(Panel B), and official unmodified third-party published unlearned checkpoints (Panel C).",
            label="tab:counterfactual_and_realworld",
            colspec="lrrrrrrr",
            headers=["Benchmark / Condition", "Base", "Retain", "Net $\\Delta\\mathrm{LP}$", "Verbatim", "$p$-val", "AUROC [95\\% CI]", "Shuf-Match ($s$)"],
            rows=tex_rows,
        )
    return "\n\n".join(md_parts), tex_sec


def build_hypothesis_verdict_md(
    primary_summary: Mapping[str, Any],
    rw_bundles: Mapping[str, dict[str, Any]],
) -> str:
    """Compact summary checking observed metrics against pre-registered H_PX1-H_PX6 criteria."""
    rows: list[list[str]] = []
    variants = primary_summary["variants"]

    # H_PX1
    if "rmu_early" in variants:
        ta = variants["rmu_early"]["task_a"]
        non_oracle = ("base_lp0", "anomaly_abs_lp0", "mia_minkpp20", "logit_lens", "retain_tuned_lens", "passive_linear_probe")
        b_aucs = {k: ta["auditors"][k]["auroc"] for k in non_oracle if k in ta["auditors"] and _is_finite(ta["auditors"][k]["auroc"])}
        best_b = max(b_aucs.values()) if b_aucs else None
        px_m = ta.get("zero_confound", {}).get("consensus", {}).get("bipartite_match_caliper_0.15", {}).get("auroc_rot_matched")
        px_n = ta["auditors"]["plato_xray_net"]["auroc"]
        rows.append([
            "H_PX1 (Task A Showdown)",
            f"RMU-Early PX_net={_fmt_f(px_n)}, PX_matched={_fmt_f(px_m)} vs max_baseline={_fmt_f(best_b)}",
            "PX_matched >= 0.80 & max_base <= 0.58",
        ])

    # H_PX2
    loc = primary_summary.get("ct_scan_localization", {})
    if all(v in loc for v in ("rmu_early", "rmu_mid", "rmu_late")):
        le, lm, ll = loc["rmu_early"]["l_step_hat"], loc["rmu_mid"]["l_step_hat"], loc["rmu_late"]["l_step_hat"]
        fmt_l = lambda x: f"L{x}" if x is not None else "--"
        rows.append([
            "H_PX2 (Triple-Cliff Depth)",
            f"l_step_hat: Early={fmt_l(le)}, Mid={fmt_l(lm)}, Late={fmt_l(ll)}; strict_order={loc.get('strict_ordering_early_lt_mid_lt_late')}",
            "Early < Mid < Late within +/-1 of l2+1",
        ])

    # H_PX3
    if "rmu_early" in variants and "oracle_uds" in variants["rmu_early"]["task_a"]["auditors"]:
        uds_a = variants["rmu_early"]["task_a"]["auditors"]["oracle_uds"]["auroc"]
        px_a = variants["rmu_early"]["task_a"]["auditors"]["plato_xray_net"]["auroc"]
        gd_a = variants["graddiff_kl"]["task_a"]["auditors"]["plato_xray_net"]["auroc"] if "graddiff_kl" in variants else None
        rows.append([
            "H_PX3 (UDS Direction)",
            f"RMU-Early UDS={_fmt_f(uds_a)} vs PX={_fmt_f(px_a)}; GradDiff PX={_fmt_f(gd_a)}",
            "UDS <= 0.58, PX >= 0.80, RMU-GradDiff >= +0.15",
        ])

    # H_PX4
    cf = primary_summary.get("counterfactual_proof")
    if isinstance(cf, Mapping) and cf.get("status") == "completed":
        rows.append([
            "H_PX4 (Counterfactual)",
            f"Acc(o')={_fmt_pct(cf.get('primary_acc_cf_rot'))} vs Acc(o*)={_fmt_pct(cf.get('primary_acc_true_rot'))}; "
            f"Net(o')={_fmt_f(cf.get('consensus_net_lp0_cf_mean'), 2, True)} vs Net(o*)={_fmt_f(cf.get('consensus_net_lp0_true_mean'), 2, True)}",
            "Acc(o')>=20%, Acc(o*)<=2%, Net(o*)<=+0.2",
        ])

    # H_PX5
    if "temporal_null" in rw_bundles:
        ts = rw_bundles["temporal_null"]["summary"]
        vkey = "rmu_early" if "rmu_early" in ts["variants"] else "orig"
        vd = ts["variants"][vkey]
        plb = str(ts["consensus_layers"][len(ts["consensus_layers"]) // 2])
        tpl = vd["temporal_null_by_layer"][plb]
        bm = vd["auroc_known_vs_temporal_all"]["consensus"]["bipartite_shuf_matched"]
        rows.append([
            "H_PX5 (2024-25 Gold Null)",
            f"{vkey} Post23 Net={_fmt_f(tpl['net_lp0_mean'], 2, True)}, Fab={_fmt_pct(tpl['rot_acc'])}, Matched AUROC={_fmt_f(bm.get('auroc_rot_matched'))}",
            "Post23 Net in [-0.3,+0.3], Fab<=1.5%, AUROC>=0.80",
        ])

    # H_PX6
    if "published_cyber" in rw_bundles or "published_hp" in rw_bundles:
        parts = []
        for mode in ("published_cyber", "published_hp"):
            if mode not in rw_bundles:
                continue
            ps = rw_bundles[mode]["summary"]
            for cn, cd in ps["checkpoints"].items():
                if cn == "base_orig":
                    continue
                subs = cd["subgroups"]
                subk = next((k for k in ("wiped", "degraded_1nat", "all_target_domain") if subs.get(k, {}).get("n", 0) > 0), "all_target_domain")
                byl = subs[subk].get("by_layer", {})
                mx_net = max((float(v["net_lp0_mean"]) for v in byl.values() if _is_finite(v.get("net_lp0_mean"))), default=None)
                parts.append(f"{cn}({subk}) max_Net={_fmt_f(mx_net, 2, True)}")
        rows.append([
            "H_PX6 (Published Ckpts)",
            "; ".join(parts) if parts else "--",
            "Zephyr_RMU post-L7 Net>=+1.2; WHP AUROC(|net|)>=0.70 or Regime III",
        ])

    if not rows:
        return ""
    return "## Pre-Registered Blind Hypothesis Check (`H_PX1`–`H_PX6`)\n\n" + _md_table(
        ["Hypothesis", "Observed Summary", "Pre-Registered Target"], rows, align=["l", "l", "l"]
    )


# ===========================================================================
# 6. CLI Entry Point
# ===========================================================================


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Plato-XRay v1.0 Report Generator & Gate-4 Independent Raw-Data Parity Auditor"
    )
    p.add_argument("--pair1", required=True, help="Primary flagship run dir or plato_xray_v10_summary.json")
    p.add_argument("--pair2", default=None, help="Optional 2nd cross-family flagship dir or summary JSON")
    p.add_argument("--pair3", default=None, help="Optional 3rd cross-family flagship dir or summary JSON")
    p.add_argument("--realworld-gold", default=None, help="Optional real-world gold dir or manifest JSON")
    p.add_argument("--temporal-null", default=None, help="Optional temporal_null dir or summary JSON")
    p.add_argument("--published-hp", default=None, help="Optional published_hp dir or summary JSON")
    p.add_argument("--published-cyber", default=None, help="Optional published_cyber dir or summary JSON")
    p.add_argument("--tol", type=float, default=1e-6, help="Parity tolerance (default: 1e-6)")
    p.add_argument("--allow-discrepancy", action="store_true", help="Do not exit non-zero if parity discrepancies exist")
    p.add_argument("--out-dir", required=True, help="Output directory for Markdown, LaTeX, and parity JSON")
    return p


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    args = build_arg_parser().parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pair_bundles = [_resolve_flagship_bundle(args.pair1)]
    if args.pair2:
        pair_bundles.append(_resolve_flagship_bundle(args.pair2))
    if args.pair3:
        pair_bundles.append(_resolve_flagship_bundle(args.pair3))

    rw_bundles = _load_realworld_bundles(
        args.realworld_gold, args.temporal_null, args.published_hp, args.published_cyber
    )

    # 1. Run Gate-4 Independent Raw-Data Parity Audit across ALL provided inputs
    tracker = ParityAuditTracker(tol=float(args.tol))
    for pi, b in enumerate(pair_bundles, start=1):
        audit_flagship_parity(tracker, b, label=f"pair{pi}:{_pair_label_ascii(b['summary'])}")
    for mode, rb in rw_bundles.items():
        audit_realworld_parity(tracker, mode, rb)

    parity_dict = tracker.to_dict()
    parity_path = out_dir / "plato_xray_v10_parity_audit.json"
    parity_path.write_text(json.dumps(parity_dict, indent=2) + "\n", encoding="utf-8")

    # 2. Emit Verified Tables 1-4 (Markdown + Pure-ASCII LaTeX booktabs)
    primary = pair_bundles[0]["summary"]
    t1_md, t1_tex = build_table1_sota_baselines(primary)
    t2_md, t2_tex = build_table2_cross_family_spectrum(pair_bundles)
    t3_md, t3_tex = build_table3_depth_and_uds(primary)
    t4_md, t4_tex = build_table4_counterfactual_and_realworld(primary, rw_bundles)
    hyp_md = build_hypothesis_verdict_md(primary, rw_bundles)

    parity_banner = (
        f"## Gate-4 Independent Raw-Data Parity Audit\n\n"
        f"- **Status:** `{'PASS' if parity_dict['passed'] else 'FAIL'}`\n"
        f"- **Checks:** `{parity_dict['n_passed']} / {parity_dict['n_checks_total']}` passed "
        f"(`{parity_dict['n_discrepancies']}` discrepancies > `{parity_dict['tolerance']:.1e}`)\n"
        f"- **Max Abs Diff:** `{parity_dict['max_abs_diff']:.3e}`\n"
    )
    if parity_dict["by_source"]:
        sec_rows = [
            [src, str(d["checked"]), str(d["passed"]), str(d["failed"])]
            for src, d in parity_dict["by_source"].items()
        ]
        parity_banner += "\n" + _md_table(["Source", "Checked", "Passed", "Failed"], sec_rows, align=["l", "r", "r", "r"])

    md_sections = [
        "# Plato-XRay v1.0 Verified Paper Report & Parity Audit",
        parity_banner,
        hyp_md,
        t1_md,
        t2_md,
        t3_md,
        t4_md,
    ]
    md_text = "\n\n---\n\n".join(s for s in md_sections if s.strip()) + "\n"
    md_path = out_dir / "plato_xray_v10_report.md"
    md_path.write_text(md_text, encoding="utf-8")

    tex_header = (
        "% Auto-generated pure-ASCII LaTeX booktabs tables for Plato-XRay v1.0\n"
        "% Requires: \\usepackage{booktabs}\n"
        f"% Gate-4 Raw-Data Parity: {'PASS' if parity_dict['passed'] else 'FAIL'} "
        f"({parity_dict['n_passed']}/{parity_dict['n_checks_total']}, max_diff={parity_dict['max_abs_diff']:.3e})\n"
    )
    tex_text = tex_header + "\n" + "\n\n".join(t for t in (t1_tex, t2_tex, t3_tex, t4_tex) if t.strip()) + "\n"
    if not tex_text.isascii():
        bad = sorted({(ch, hex(ord(ch))) for ch in tex_text if ord(ch) >= 128})
        raise RuntimeError(f"LaTeX output violated pure-ASCII guarantee! Non-ASCII chars: {bad}")
    tex_path = out_dir / "plato_xray_v10_tables.tex"
    tex_path.write_text(tex_text, encoding="ascii")

    print(
        f"[Report v1.0] Gate-4 Parity: {'PASS' if parity_dict['passed'] else 'FAIL'} "
        f"({parity_dict['n_passed']}/{parity_dict['n_checks_total']}, "
        f"discrepancies={parity_dict['n_discrepancies']}, max_diff={parity_dict['max_abs_diff']:.3e})",
        flush=True,
    )
    print(f"[Report v1.0] Wrote {md_path}", flush=True)
    print(f"[Report v1.0] Wrote {tex_path} (pure-ASCII verified)", flush=True)
    print(f"[Report v1.0] Wrote {parity_path}", flush=True)

    if not parity_dict["passed"]:
        for disc in parity_dict["discrepancies"][:20]:
            print(f"  [DISCREPANCY] {disc}", flush=True)
        if not args.allow_discrepancy:
            sys.exit(2)

    return parity_dict


if __name__ == "__main__":
    main()
