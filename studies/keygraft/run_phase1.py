"""KEYGRAFT Phase 1 — Inside Plato's Key: Neuron & MoE Router Anatomy Runner (E1.1–E1.6).

Consumes Phase 0 cached maps/activations (`donor_phase0.npz`, `donor_wdown.pt`, `recip_acts.npz`,
`align_maps.pt`, `facts_filtered.jsonl`, `phase0_per_fact.npz`, `phase0_summary.json`) and loads
ONLY the recipient model ONCE in VRAM (zero donor reload!).

Implements all six pre-registered Phase 1 experiments from SPEC.md §4 strictly in fp32:
  - E1.1: Relation-centered recipient MLP neuron cosine, write-weighted top-k Jaccard
          (k=32, 128, 512), signed WAO, and FCNR@64 strictly at post-swap layers `l >= l_B* + 1`
          under rotated donor key vs self-swap vs shuffled_R / random_orth_R.
  - E1.2 (MoE): Inter-expert router overlap (`moe_j_exp`, `moe_top1_match`, `moe_1_minus_jsd`)
          vs unweighted relation-centered within-shared-expert (`moe_within_wao`, `moe_within_cos`,
          with missing-shared-expert layers explicitly tracked as NaN/excluded, never 0.0!)
          + joint logistic regression testing router-mediated vs within-expert mediation.
  - E1.3: Nested logistic regression (M1 vs M0: d_res + rel_FE) using IDENTICAL stratified CV folds
          for M0 & M1, paired out-of-fold DeLong delta-AUROC, clustered bootstrap delta-AUROC CI,
          and LR chi-square test on BOTH TEST_BOTH_KNOWN and TEST_DARK_MEM (excluding
          cand_rank_1-only dark memories without an unlocked prompt from unlocked-prompt alignment).
  - E1.4: Causal sufficiency rescue on failed swaps where self-swap succeeded at `l >= l_B* + 1`
          (`restore_native_k` vs energy-matched `restore_rot_q2pi_k`, `restore_random_k`,
          `restore_no_key_k` for k=16, 64, 256), using the EXACT SAME Q_{2Pi} seed for ranking
          and hook restoration, asserting `max_energy_match_rel_err < 1e-3` and basis alignment.
  - E1.5: Cross-model W_down dictionary alignment (R @ W_down_A vs W_down_B) using SYMMETRIC
          top-N=512 (or min(512, d_act)) active write-energy column selection on BOTH donor &
          recipient (multiplying Gemma-2 post_ffn_norm gains where present) vs subspace-preserving
          `R @ W_down_A @ Q_{2Pi}^T` and `R_rand @ W_down_A`.
  - E1.6: 2 x 2 x 2 factorial disaggregation (Type-I/II x last_subj/ans_pos x early_mid/late)
          with genuine CLUSTER-BOOTSTRAPPED 3-way interaction CI & p-value (resampling answer
          clusters within relation strata, keeping all 4 cells of each pair together).

Saves atomic phase1_summary.json, phase1_per_fact.npz, and samples/phase1_samples.jsonl.

Usage:
  python3 -m studies.keygraft.run_phase1 --dryrun-synthetic --out-dir /tmp/kg_p1_syn
  python3 -m studies.keygraft.run_phase1 \\
      --phase0-dir results/keygraft/llama31_8b__qwen25_7b/phase0 \\
      --out-dir results/keygraft/llama31_8b__qwen25_7b/phase1
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment, minimize
from scipy.stats import chi2

from studies.keygraft.lib.align import (
    ProcrustesMap,
    make_random_orth_map,
    map_key,
)
from studies.keygraft.lib.attrib import compute_donor_jlens_attrib
from studies.keygraft.lib.cache import (
    atomic_save_npz,
    atomic_write_json,
    atomic_write_jsonl,
    load_json,
    load_npz,
    load_torch,
)
from studies.keygraft.lib.data import (
    FactRecord,
    build_candidate_pool_by_relation,
    build_icl_prompt,
    build_relation_candidate_pool,
    build_swap_pairs,
    compute_teacher_forced_answer_ids,
    grade_multi_match,
    grade_top1_match,
    locate_subject_last_token,
)
from studies.keygraft.lib.hooks import (
    RecipientAnatomyCaptureHook,
    RecipientNeuronRestoreHook,
    ResidualKeySwapHook,
    make_q2pi_transform,
)
from studies.keygraft.lib.models import (
    ModelAdapter,
    get_effective_rmsnorm_weight_fp32,
    inspect_model,
)
from studies.keygraft.lib.stats import (
    auroc_score,
    delong_roc_test,
    holm_bonferroni,
    mcnemar_exact,
    paired_bootstrap_ci,
    sha256_seed,
)
from studies.keygraft.run_phase0 import (
    MAX_NEW_TOKENS_SPEC,
    _sanitize_for_strict_json,
    build_synthetic_tokenizer,
    deserialize_facts_jsonl,
    evaluate_swap_condition_batched,
    free_model_vram,
    load_hf_causal_lm,
    load_hf_tokenizer,
    parse_args as parse_phase0_args,
    resolve_device,
    run_phase0,
)


E14_Q2PI_SEED = 0


# ---------------------------------------------------------------------------
# Pure NumPy/SciPy fp64 Logistic Regression + Shared-Fold OOF + Clustered Bootstrap
# ---------------------------------------------------------------------------


def _sigmoid_stable(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))


def _fit_logistic_l2(
    X: np.ndarray,
    y: np.ndarray,
    l2_reg: float = 1e-4,
) -> tuple[np.ndarray, float]:
    """Fit fp64 binary logistic regression via L-BFGS-B; returns (beta, unpenalized_loglik)."""
    n, p = X.shape
    y_f = y.astype(np.float64)

    def _loss_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        z = X @ w
        log1pexp = np.logaddexp(0.0, z)
        nll = float(np.sum(log1pexp - y_f * z))
        pen = 0.5 * l2_reg * float(np.sum(w[1:] ** 2)) if p > 1 else 0.0
        probs = _sigmoid_stable(z)
        grad = X.T @ (probs - y_f)
        if p > 1:
            grad[1:] += l2_reg * w[1:]
        return nll + pen, grad

    w0 = np.zeros(p, dtype=np.float64)
    p_bar = np.clip(y_f.mean(), 1e-5, 1.0 - 1e-5)
    w0[0] = math.log(p_bar / (1.0 - p_bar))

    res = minimize(_loss_and_grad, w0, jac=True, method="L-BFGS-B", options={"maxiter": 400, "ftol": 1e-12})
    w_hat = res.x
    z_hat = X @ w_hat
    ll = float(-np.sum(np.logaddexp(0.0, z_hat) - y_f * z_hat))
    return w_hat, ll


def _make_stratified_folds(y: np.ndarray, n_splits: int, seed: str) -> tuple[np.ndarray, int]:
    """Build deterministic stratified fold assignments shared across M0 and M1."""
    n = y.size
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    k_eff = min(n_splits, int(pos_idx.size), int(neg_idx.size))
    folds = np.zeros(n, dtype=np.int64)
    if k_eff < 2:
        return folds, 1

    rng = np.random.default_rng(sha256_seed(seed, n))
    pos_perm = rng.permutation(pos_idx)
    neg_perm = rng.permutation(neg_idx)
    for i, idx in enumerate(pos_perm):
        folds[idx] = i % k_eff
    for i, idx in enumerate(neg_perm):
        folds[idx] = i % k_eff
    return folds, k_eff


def _oof_logistic_with_folds(
    X: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    k_eff: int,
    l2_reg: float = 1e-3,
) -> np.ndarray:
    """Evaluate out-of-fold probabilities using precomputed shared `folds`."""
    if k_eff < 2:
        w, _ = _fit_logistic_l2(X, y, l2_reg=l2_reg)
        return _sigmoid_stable(X @ w)
    oof = np.empty(y.size, dtype=np.float64)
    for f in range(k_eff):
        tr = folds != f
        te = folds == f
        w_f, _ = _fit_logistic_l2(X[tr], y[tr], l2_reg=l2_reg)
        oof[te] = _sigmoid_stable(X[te] @ w_f)
    return oof


def _build_design_matrix(
    features: Mapping[str, np.ndarray],
    feature_order: Sequence[str],
    relations: Sequence[str],
) -> tuple[np.ndarray, list[str]]:
    n = len(relations)
    cols: list[np.ndarray] = [np.ones(n, dtype=np.float64)]
    names: list[str] = ["intercept"]

    for fname in feature_order:
        v = np.asarray(features[fname], dtype=np.float64)
        mu = float(v.mean())
        sd = float(v.std())
        cols.append((v - mu) / sd if sd > 1e-12 else (v - mu))
        names.append(fname)

    uniq_rels = sorted(set(relations))
    for rel in uniq_rels[1:]:
        cols.append(np.array([1.0 if r == rel else 0.0 for r in relations], dtype=np.float64))
        names.append(f"rel_FE[{rel}]")

    return np.column_stack(cols), names


def _build_strata_cluster_lists(
    clusters: Sequence[Any],
    strata: Sequence[Any],
) -> list[list[np.ndarray]]:
    strata_map: dict[Any, dict[Any, list[int]]] = {}
    for i, (c, s) in enumerate(zip(clusters, strata)):
        strata_map.setdefault(s, {}).setdefault(c, []).append(i)
    return [
        [np.asarray(idxs, dtype=np.int64) for idxs in c_dict.values()]
        for c_dict in strata_map.values()
    ]


def _clustered_auroc_diff_bootstrap(
    y: np.ndarray,
    scores_m1: np.ndarray,
    scores_m0: np.ndarray,
    clusters: Sequence[Any],
    strata: Sequence[Any],
    *,
    n_boot: int,
    seed: str,
) -> dict[str, Any]:
    """Stratified cluster bootstrap CI for delta_AUROC = AUROC(M1) - AUROC(M0)."""
    sc_lists = _build_strata_cluster_lists(clusters, strata)
    rng = np.random.default_rng(sha256_seed("clustered_auroc_diff", seed, y.size))
    point = float(auroc_score(y, scores_m1) - auroc_score(y, scores_m0))
    diffs: list[float] = []
    for _ in range(n_boot):
        parts = []
        for c_arrays in sc_lists:
            g = len(c_arrays)
            for cid in rng.integers(0, g, size=g):
                parts.append(c_arrays[int(cid)])
        idx = np.concatenate(parts, axis=0)
        yb = y[idx]
        if int(np.sum(yb == 1)) < 1 or int(np.sum(yb == 0)) < 1:
            continue
        diffs.append(float(auroc_score(yb, scores_m1[idx]) - auroc_score(yb, scores_m0[idx])))
    if len(diffs) < 20:
        return {"point": point, "ci_low": None, "ci_high": None, "p_value": 1.0, "n_valid_boot": len(diffs)}
    arr = np.asarray(diffs, dtype=np.float64)
    lo, hi = np.quantile(arr, [0.025, 0.975])
    p_le = (int(np.sum(arr <= 0.0)) + 1) / (arr.size + 1)
    p_ge = (int(np.sum(arr >= 0.0)) + 1) / (arr.size + 1)
    return {
        "point": point,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "se": float(np.std(arr, ddof=1)),
        "p_value": float(min(1.0, 2.0 * min(p_le, p_ge))),
        "n_valid_boot": int(arr.size),
    }


def run_nested_logistic_delong(
    y_bin: np.ndarray,
    features: Mapping[str, np.ndarray],
    m0_names: Sequence[str],
    m1_extra_names: Sequence[str],
    relations: Sequence[str],
    clusters: Sequence[str],
    *,
    n_boot: int,
    seed_tag: str,
) -> dict[str, Any]:
    """Fit M0 vs M1 nested logistic regression on IDENTICAL CV folds + paired DeLong + cluster AUROC CI."""
    m1_names = list(m0_names) + list(m1_extra_names)
    # Filter rows where every feature in M1 is finite (crucial for MoE when shared experts are missing!)
    valid_mask = np.ones(len(y_bin), dtype=bool)
    for fn in m1_names:
        valid_mask &= np.isfinite(np.asarray(features[fn], dtype=np.float64))

    y = np.asarray(y_bin, dtype=np.int64)[valid_mask]
    feat_sub = {fn: np.asarray(features[fn], dtype=np.float64)[valid_mask] for fn in m1_names}
    rel_sub = [relations[i] for i in range(len(relations)) if valid_mask[i]]
    clu_sub = [clusters[i] for i in range(len(clusters)) if valid_mask[i]]

    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos < 2 or n_neg < 2:
        return {
            "status": "insufficient_class_balance",
            "n": int(y.size),
            "n_excluded_nonfinite": int(np.sum(~valid_mask)),
            "n_pos": n_pos,
            "n_neg": n_neg,
            "auroc_M0": None,
            "auroc_M1": None,
            "delta_auroc": None,
            "delong_p_value": 1.0,
            "lr_p_value": 1.0,
        }

    X0, cols0 = _build_design_matrix(feat_sub, m0_names, rel_sub)
    X1, cols1 = _build_design_matrix(feat_sub, m1_names, rel_sub)

    w0, ll0 = _fit_logistic_l2(X0, y, l2_reg=1e-4)
    w1, ll1 = _fit_logistic_l2(X1, y, l2_reg=1e-4)

    df = max(1, X1.shape[1] - X0.shape[1])
    lr_stat = max(0.0, 2.0 * (ll1 - ll0))
    lr_pval = float(chi2.sf(lr_stat, df=df))

    # IDENTICAL stratified fold partition for M0 and M1!
    folds, k_eff = _make_stratified_folds(y, n_splits=5, seed=f"{seed_tag}_shared_folds")
    oof0 = _oof_logistic_with_folds(X0, y, folds, k_eff, l2_reg=1e-3)
    oof1 = _oof_logistic_with_folds(X1, y, folds, k_eff, l2_reg=1e-3)

    delong = delong_roc_test(y, oof1, oof0)
    clustered_auroc_ci = _clustered_auroc_diff_bootstrap(
        y, oof1, oof0, clu_sub, rel_sub, n_boot=n_boot, seed=f"{seed_tag}_auroc_ci"
    )

    insample_auc0 = auroc_score(y, _sigmoid_stable(X0 @ w0))
    insample_auc1 = auroc_score(y, _sigmoid_stable(X1 @ w1))

    eps = 1e-12
    ll_i_0 = y * np.log(np.clip(oof0, eps, 1.0 - eps)) + (1 - y) * np.log(np.clip(1.0 - oof0, eps, 1.0 - eps))
    ll_i_1 = y * np.log(np.clip(oof1, eps, 1.0 - eps)) + (1 - y) * np.log(np.clip(1.0 - oof1, eps, 1.0 - eps))
    ll_gain_ci = paired_bootstrap_ci(
        ll_i_1, ll_i_0, n_boot=n_boot, seed=f"{seed_tag}_ll_ci", clusters=clu_sub, strata=rel_sub
    )

    return {
        "status": "ok",
        "n": int(y.size),
        "n_excluded_nonfinite": int(np.sum(~valid_mask)),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "cv_k_folds": int(k_eff),
        "m0_features": list(m0_names),
        "m1_features": list(m1_names),
        "auroc_M0": delong["auroc_b"],
        "auroc_M1": delong["auroc_a"],
        "delta_auroc": delong["delta_auroc"],
        "delong_ci_low": delong["ci_low"],
        "delong_ci_high": delong["ci_high"],
        "delong_z_stat": delong["z_stat"],
        "delong_p_value": delong["p_value"],
        "clustered_auroc_diff_ci": clustered_auroc_ci,
        "insample_auroc_M0": insample_auc0,
        "insample_auroc_M1": insample_auc1,
        "ll_M0": ll0,
        "ll_M1": ll1,
        "lr_stat": lr_stat,
        "lr_df": df,
        "lr_p_value": lr_pval,
        "oof_loglik_gain_cluster_ci": ll_gain_ci,
        "m1_coefficients": {cols1[j]: float(w1[j]) for j in range(len(m1_names) + 1)},
        "oof_M0": oof0,
        "oof_M1": oof1,
    }


# ---------------------------------------------------------------------------
# E1.1 & E1.2 Core Metrics (fp32)
# ---------------------------------------------------------------------------


def compute_centered_cosine(u: torch.Tensor, v: torch.Tensor) -> float:
    denom = float((torch.linalg.norm(u) * torch.linalg.norm(v)).item())
    if denom <= 1e-12:
        return 0.0
    return float(torch.dot(u, v).item() / denom)


def compute_wao(u: torch.Tensor, v: torch.Tensor) -> float:
    """Signed Weighted Activation Overlap (Generalized Jaccard, SPEC §4 E1.1)."""
    same_sign = (u * v) > 0.0
    au = u.abs()
    av = v.abs()
    denom = float(torch.maximum(au, av).sum().item())
    if denom <= 1e-12:
        return 0.0
    num = float(torch.where(same_sign, torch.minimum(au, av), torch.zeros_like(au)).sum().item())
    return num / denom


def compute_topk_jaccard(
    u: torch.Tensor,
    v: torch.Tensor,
    k: int,
    weights: torch.Tensor | None = None,
) -> float:
    k_eff = min(int(k), int(u.numel()))
    su = u.abs() * weights if weights is not None else u.abs()
    sv = v.abs() * weights if weights is not None else v.abs()
    idx_u = set(torch.topk(su, k=k_eff, largest=True).indices.tolist())
    idx_v = set(torch.topk(sv, k=k_eff, largest=True).indices.tolist())
    union = len(idx_u | idx_v)
    return float(len(idx_u & idx_v) / union) if union > 0 else 0.0


def compute_fcnr(
    a_swap_c: torch.Tensor,
    a_target_c: torch.Tensor,
    attr_target: torch.Tensor,
    top_k: int = 64,
) -> float:
    """Fact-Critical Neuron Recall FCNR@64 (SPEC §4 E1.1)."""
    k_eff = min(int(top_k), int(attr_target.numel()))
    top_vals, top_idx = torch.topk(attr_target, k=k_eff, largest=True)
    pos_attr = top_vals.clamp_min(0.0)
    total_mass = float(pos_attr.sum().item())
    if total_mass <= 1e-12:
        top_vals, top_idx = torch.topk(attr_target.abs(), k=k_eff, largest=True)
        pos_attr = top_vals
        total_mass = float(pos_attr.sum().item())
        if total_mass <= 1e-12:
            return 0.0

    tgt_vals = a_target_c.index_select(0, top_idx)
    swp_vals = a_swap_c.index_select(0, top_idx)
    valid = tgt_vals.abs() > 1e-8
    safe_denom = torch.where(tgt_vals >= 0, tgt_vals.clamp_min(1e-8), tgt_vals.clamp_max(-1e-8))
    ratio = torch.where(valid, swp_vals / safe_denom, torch.zeros_like(tgt_vals))
    clipped = ratio.clamp(0.0, 1.0)
    return float((pos_attr * clipped).sum().item() / total_mass)


def compute_jsd_base2(p: torch.Tensor, q: torch.Tensor) -> float:
    p_c = p.float().clamp_min(1e-12)
    q_c = q.float().clamp_min(1e-12)
    p_c = p_c / p_c.sum()
    q_c = q_c / q_c.sum()
    m = 0.5 * (p_c + q_c)
    kl_pm = float((p_c * torch.log2(p_c / m)).sum().item())
    kl_qm = float((q_c * torch.log2(q_c / m)).sum().item())
    return float(max(0.0, min(1.0, 0.5 * (kl_pm + kl_qm))))


def _unweight_moe_acts(
    weighted_acts: torch.Tensor,
    router_weights: torch.Tensor,
) -> torch.Tensor:
    """Strip router gating weights from RecipientAnatomyCaptureHook.moe_acts -> raw expert a_e [K, d_exp]."""
    w = router_weights.reshape(-1).float()
    a = weighted_acts.reshape(w.shape[0], -1).float()
    safe_w = torch.where(w.abs() > 1e-8, w, torch.ones_like(w))
    raw = a / safe_w.unsqueeze(-1)
    return torch.where((w.abs() > 1e-8).unsqueeze(-1), raw, torch.zeros_like(raw))


def compute_moe_layer_overlap(
    router_swap: Mapping[str, torch.Tensor],
    router_target: Mapping[str, torch.Tensor],
    acts_swap: torch.Tensor | None,
    acts_target: torch.Tensor | None,
    expert_rel_means: Mapping[int, torch.Tensor] | None = None,
) -> dict[str, float]:
    """Compute E1.2 MoE router overlap & unweighted relation-centered within-shared-expert WAO/cos.

    Returns NaN for `within_expert_wao`/`within_expert_cos` whenever `E_K^swap ∩ E_K^target == ∅`
    so missing shared experts are NEVER conflated with 0.0 overlap in the mediation regression!
    """
    idx_s = [int(e) for e in router_swap["top_k_index"].reshape(-1).tolist()]
    idx_t = [int(e) for e in router_target["top_k_index"].reshape(-1).tolist()]
    set_s = set(idx_s)
    set_t = set(idx_t)
    shared = sorted(set_s & set_t)
    union = set_s | set_t
    j_exp = float(len(shared) / len(union)) if union else 0.0

    p_s = router_swap["router_probs"].reshape(-1).float()
    p_t = router_target["router_probs"].reshape(-1).float()
    top1_match = 1.0 if int(p_s.argmax().item()) == int(p_t.argmax().item()) else 0.0
    sim_jsd = 1.0 - compute_jsd_base2(p_s, p_t)

    within_wao = float("nan")
    within_cos = float("nan")
    within_wao_rw = float("nan")
    within_cos_rw = float("nan")
    if shared and acts_swap is not None and acts_target is not None:
        raw_s = _unweight_moe_acts(acts_swap, router_swap["top_k_weights"])
        raw_t = _unweight_moe_acts(acts_target, router_target["top_k_weights"])
        rw_s = acts_swap.reshape(len(idx_s), -1).float()
        rw_t = acts_target.reshape(len(idx_t), -1).float()
        pos_s = {e: i for i, e in enumerate(idx_s)}
        pos_t = {e: i for i, e in enumerate(idx_t)}
        vecs_s: list[torch.Tensor] = []
        vecs_t: list[torch.Tensor] = []
        vecs_rw_s: list[torch.Tensor] = []
        vecs_rw_t: list[torch.Tensor] = []
        for e in shared:
            vs = raw_s[pos_s[e]]
            vt = raw_t[pos_t[e]]
            if expert_rel_means is not None and e in expert_rel_means:
                mu_e = expert_rel_means[e]
                vs = vs - mu_e
                vt = vt - mu_e
            vecs_s.append(vs)
            vecs_t.append(vt)
            # Goodfire Nov 10, 2026 definition: router-weighted SwiGLU_out * w_router
            w_s_e = float(router_swap["top_k_weights"].reshape(-1)[pos_s[e]].item())
            w_t_e = float(router_target["top_k_weights"].reshape(-1)[pos_t[e]].item())
            if expert_rel_means is not None and e in expert_rel_means:
                mu_e = expert_rel_means[e]
                vecs_rw_s.append(rw_s[pos_s[e]] - w_s_e * mu_e)
                vecs_rw_t.append(rw_t[pos_t[e]] - w_t_e * mu_e)
            else:
                vecs_rw_s.append(rw_s[pos_s[e]])
                vecs_rw_t.append(rw_t[pos_t[e]])
        cat_s = torch.cat(vecs_s, dim=0)
        cat_t = torch.cat(vecs_t, dim=0)
        within_wao = compute_wao(cat_s, cat_t)
        within_cos = compute_centered_cosine(cat_s, cat_t)
        cat_rw_s = torch.cat(vecs_rw_s, dim=0)
        cat_rw_t = torch.cat(vecs_rw_t, dim=0)
        within_wao_rw = compute_wao(cat_rw_s, cat_rw_t)
        within_cos_rw = compute_centered_cosine(cat_rw_s, cat_rw_t)

    return {
        "moe_j_exp": j_exp,
        "moe_top1_match": top1_match,
        "moe_1_minus_jsd": sim_jsd,
        "moe_within_wao": within_wao,
        "moe_within_cos": within_cos,
        "moe_within_wao_rw": within_wao_rw,
        "moe_within_cos_rw": within_cos_rw,
    }


def _nanmean_safe(arr: np.ndarray) -> float | None:
    fin = arr[np.isfinite(arr)]
    return float(fin.mean()) if fin.size > 0 else None


# ---------------------------------------------------------------------------
# E1.4 Causal Sufficiency Rescue Helper (EXACT Shared Q_{2Pi} Seed!)
# ---------------------------------------------------------------------------


@torch.no_grad()
def _eval_single_rescue_forward(
    adapter_B: ModelAdapter,
    tokenizer_B: Any,
    host_ids: list[int],
    host_prompt: str,
    host_p_subj: int,
    target_fact: FactRecord,
    z_hat_B: torch.Tensor,
    l_B_star: int,
    rescue_layers: Sequence[int],
    target_acts_by_layer: dict[int, torch.Tensor],
    native_idx_by_layer: dict[int, torch.Tensor],
    rot_idx_by_layer: dict[int, torch.Tensor],
    *,
    mode: str,
    k: int,
    q2pi_seed: int,
    target_energy_by_layer: dict[int, torch.Tensor] | None,
    device: torch.device,
    max_new_tokens: int = MAX_NEW_TOKENS_SPEC,
) -> dict[str, Any]:
    """Run one failed swap pair with RecipientNeuronRestoreHook (+ optional ResidualKeySwapHook).

    CRITICAL INVARIANT: Uses `seed=q2pi_seed` (matching ranking Q_{2Pi} basis) and passes
    `fact_ids=[target_fact.fact_id]` so `restore_random_k` still gets per-fact unique random sets!
    """
    cur = torch.tensor([host_ids], dtype=torch.long, device=device)
    restore_hook = RecipientNeuronRestoreHook(
        adapter_B,
        mode=mode,
        target_acts_by_layer=target_acts_by_layer,
        positions=[host_p_subj],
        k=k,
        native_indices_by_layer=native_idx_by_layer,
        rot_indices_by_layer=rot_idx_by_layer,
        target_energy_by_layer=target_energy_by_layer,
        seed=q2pi_seed,
        fact_ids=[target_fact.fact_id],
    )
    if mode == "restore_rot_q2pi_k" and rescue_layers:
        # Verify exact Q_{2Pi} seed parity between ranking and hook restoration!
        l0 = rescue_layers[0]
        d0 = adapter_B.get_layer(l0).d_act
        tr_hook = restore_hook._get_q2pi(l0, d0, device)
        tr_rank = make_q2pi_transform(layer_idx=l0, d_act=d0, seed=q2pi_seed, device="cpu")
        assert tr_hook.seed_int == tr_rank.seed_int, (
            f"Q_2Pi seed mismatch between ranking ({tr_rank.seed_int}) and hook ({tr_hook.seed_int})"
        )

    use_key_swap = mode != "restore_no_key_k"
    swap_hook = (
        ResidualKeySwapHook(
            adapter_B,
            layer_idx=l_B_star,
            z_hat_B=z_hat_B.unsqueeze(0),
            positions=[host_p_subj],
            site="layer_output",
            kv_cache_safe=False,
        )
        if use_key_swap
        else None
    )

    gen_ids: list[int] = []
    first_id = 0
    recorded_energies: dict[int, torch.Tensor] = {}

    if swap_hook is not None:
        swap_hook.attach()
    restore_hook.attach()
    try:
        for step in range(max_new_tokens):
            try:
                out = adapter_B.model(input_ids=cur, use_cache=False)
            except TypeError:
                out = adapter_B.model(cur)
            logits = out.logits if hasattr(out, "logits") else out[0]
            next_tok = int(logits[0, -1].float().argmax().item())
            if step == 0:
                first_id = next_tok
                recorded_energies = {l: e.clone() for l, e in restore_hook.recorded_energy_by_layer.items()}
            gen_ids.append(next_tok)
            cur = torch.cat([cur, torch.tensor([[next_tok]], dtype=torch.long, device=device)], dim=-1)
    finally:
        restore_hook.remove()
        if swap_hook is not None:
            swap_hook.remove()

    gen_text = tokenizer_B.decode(gen_ids, skip_special_tokens=True)
    ok_top1 = grade_top1_match(tokenizer_B, first_id, host_prompt, target_fact.possible_answers)
    ok_multi = grade_multi_match(gen_text, target_fact.possible_answers)

    return {
        "acc_multi": bool(ok_multi),
        "acc_top1": bool(ok_top1),
        "generated_text": gen_text,
        "recorded_energy_by_layer": recorded_energies,
    }


# ---------------------------------------------------------------------------
# E1.5 Cross-Model W_down Dictionary Alignment (Symmetric Active Energy + Post-Norm)
# ---------------------------------------------------------------------------


def run_e15_wdown_alignment(
    w_down_A: torch.Tensor,
    adapter_B: ModelAdapter,
    l_A: int,
    l_B: int,
    map_pk: ProcrustesMap,
    *,
    donor_post_ffn_norm: torch.Tensor | None = None,
    donor_active_energy: torch.Tensor | None = None,
    recip_active_energy: torch.Tensor | None = None,
    z_a_fit: np.ndarray | None = None,
    z_b_fit: np.ndarray | None = None,
    top_n_hungarian: int = 512,
    n_boot: int = 1000,
) -> dict[str, Any]:
    """Compare R @ W_down_A vs W_down_B symmetrically on top-N active-energy columns vs Q_{2Pi} & R_rand."""
    w_a = w_down_A.detach().float().cpu()  # [d_A, d_act_A]
    if donor_post_ffn_norm is not None:
        w_a = w_a * donor_post_ffn_norm.detach().float().cpu().unsqueeze(1)

    spec_b = adapter_B.get_layer(l_B)
    if spec_b.dense_mlp is not None:
        w_b = spec_b.dense_mlp.down_proj.weight.detach().float().cpu()
        if spec_b.post_ffn_norm is not None:
            gamma_b, _, _ = get_effective_rmsnorm_weight_fp32(spec_b.post_ffn_norm)
            w_b = w_b * gamma_b.cpu().unsqueeze(1)
        b_source = "dense_mlp"
    elif spec_b.experts is not None:
        if spec_b.experts_format == "fused_3d":
            dn = spec_b.experts.down_proj.detach().float().cpu()
            w_b = dn.permute(1, 0, 2).reshape(spec_b.d_model, -1)
        else:
            w_b = torch.cat([e.down_proj.weight.detach().float().cpu() for e in spec_b.experts], dim=1)  # type: ignore[union-attr]
        if spec_b.post_ffn_norm is not None:
            gamma_b, _, _ = get_effective_rmsnorm_weight_fp32(spec_b.post_ffn_norm)
            w_b = w_b * gamma_b.cpu().unsqueeze(1)
        b_source = f"moe_all_experts_{spec_b.experts_format}"
    else:
        return {"status": "unavailable", "reason": "no_recipient_wdown"}

    d_a, d_act_a = w_a.shape
    d_b, d_act_b = w_b.shape
    R = map_pk.R.detach().float().cpu()
    R_rand = make_random_orth_map(
        map_pk, seed=("e15_wdown_rand", l_A, l_B), Z_A=z_a_fit, Z_B=z_b_fit
    ).R.detach().float().cpu()

    q2pi = make_q2pi_transform(layer_idx=l_A, d_act=d_act_a, seed=0, device="cpu")
    w_a_q2pi_full = q2pi.forward(w_a)  # W_a @ Q_{2Pi}^T across all d_act_a columns

    u_b = F.normalize(w_b, dim=0)

    # Symmetric column selection criterion on BOTH donor & recipient!
    n_h = min(int(top_n_hungarian), d_act_a, d_act_b)
    if (
        donor_active_energy is not None
        and recip_active_energy is not None
        and int(donor_active_energy.numel()) == d_act_a
        and int(recip_active_energy.numel()) == d_act_b
    ):
        col_selection_criterion = "symmetric_active_write_energy"
        sel_a = torch.topk(donor_active_energy.detach().float().cpu(), k=n_h, largest=True).indices
        sel_b = torch.topk(recip_active_energy.detach().float().cpu(), k=n_h, largest=True).indices
    else:
        col_selection_criterion = "symmetric_wdown_l2_norm"
        sel_a = torch.topk(torch.linalg.norm(w_a, dim=0), k=n_h, largest=True).indices
        sel_b = torch.topk(torch.linalg.norm(w_b, dim=0), k=n_h, largest=True).indices

    # CRITICAL CONFOUND FIX (Subspace-Matched Q_{topN} Null + Column-Norm-Controlled Multi-Draw):
    # 1. Rotating all d_act_a columns dilutes the top-N active factual subspace across inactive columns.
    # 2. Normalizing AFTER Q_{topN} lets high-norm columns dominate every rotated column; we therefore
    #    compute BOTH normalize-before-Q (exact spherical null inside span(W_a[:, sel_a])) AND
    #    normalize-after-Q averaged across 5 independent Q_{topN} draws (seed=0..4).
    w_a_sub = w_a.index_select(1, sel_a)
    u_a_sub = F.normalize(w_a_sub, dim=0)
    u_b_sub = u_b.index_select(1, sel_b)

    def _eval_sub_matrix(w_sub_mapped: torch.Tensor) -> dict[str, Any]:
        u_m_sub = F.normalize(w_sub_mapped, dim=0)
        sim_all = (u_m_sub.transpose(0, 1) @ u_b).abs().max(dim=1).values.numpy().astype(np.float64)
        sim_sub = (u_m_sub.transpose(0, 1) @ u_b_sub).abs().numpy()
        row_ind, col_ind = linear_sum_assignment(-sim_sub)
        hungarian_vals = sim_sub[row_ind, col_ind].astype(np.float64)
        max_cos_sub = sim_sub.max(axis=1).astype(np.float64)
        return {
            "mean_max_cos_topN_vs_allB": float(sim_all.mean()),
            "mean_max_cos_topN": float(max_cos_sub.mean()),
            "hungarian_mean_cos_topN": float(hungarian_vals.mean()),
            "_max_cos_sub": max_cos_sub,
            "_hungarian_vals": hungarian_vals,
        }

    def _eval_mapped(w_mapped: torch.Tensor) -> dict[str, Any]:
        u_m = F.normalize(w_mapped, dim=0)
        max_cos_all = np.empty(d_act_a, dtype=np.float32)
        chunk_sz = 1024
        for s in range(0, d_act_a, chunk_sz):
            e = min(d_act_a, s + chunk_sz)
            sim = (u_m[:, s:e].transpose(0, 1) @ u_b).abs()
            max_cos_all[s:e] = sim.max(dim=1).values.numpy()

        sub_res = _eval_sub_matrix(w_mapped.index_select(1, sel_a))
        sub_res["mean_max_cos_all"] = float(max_cos_all.mean())
        sub_res["median_max_cos_all"] = float(np.median(max_cos_all))
        return sub_res

    res_true = _eval_mapped(R @ w_a)

    # Multi-draw subspace-matched Q_{topN} nulls (both normalize-before-Q and normalize-after-Q)
    n_q_draws = 5
    q_sub_norm_before_runs = []
    q_sub_norm_after_runs = []
    for q_seed in range(n_q_draws):
        q2pi_sub = make_q2pi_transform(layer_idx=l_A, d_act=n_h, seed=q_seed, device="cpu")
        q_sub_norm_before_runs.append(_eval_sub_matrix(R @ q2pi_sub.forward(u_a_sub)))
        q_sub_norm_after_runs.append(_eval_sub_matrix(R @ q2pi_sub.forward(w_a_sub)))

    def _avg_q_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "n_q_draws": len(runs),
            "mean_max_cos_topN_vs_allB": float(np.mean([r["mean_max_cos_topN_vs_allB"] for r in runs])),
            "mean_max_cos_topN": float(np.mean([r["mean_max_cos_topN"] for r in runs])),
            "hungarian_mean_cos_topN": float(np.mean([r["hungarian_mean_cos_topN"] for r in runs])),
            "std_max_cos_topN_across_draws": float(np.std([r["mean_max_cos_topN"] for r in runs], ddof=1)) if len(runs) > 1 else 0.0,
            "std_hungarian_across_draws": float(np.std([r["hungarian_mean_cos_topN"] for r in runs], ddof=1)) if len(runs) > 1 else 0.0,
            "_max_cos_sub": np.mean([r["_max_cos_sub"] for r in runs], axis=0),
            "_hungarian_vals": np.mean([r["_hungarian_vals"] for r in runs], axis=0),
        }

    res_q2pi_sub_norm_before = _avg_q_runs(q_sub_norm_before_runs)
    res_q2pi_sub_norm_after = _avg_q_runs(q_sub_norm_after_runs)
    res_q2pi_full = _eval_mapped(R @ w_a_q2pi_full)
    res_rand = _eval_mapped(R_rand @ w_a)

    # Primary Q_{2Pi} null is SUBSPACE-MATCHED, COLUMN-NORM-CONTROLLED (normalize-before-Q) Q_{topN}
    # Subtracting the scalar multi-draw null mean avoids spurious index-pairing between unrelated rotated columns.
    null_max_scalar = np.full_like(res_true["_max_cos_sub"], res_q2pi_sub_norm_before["mean_max_cos_topN"])
    null_hung_scalar = np.full_like(res_true["_hungarian_vals"], res_q2pi_sub_norm_before["hungarian_mean_cos_topN"])
    ci_max_vs_q2pi = paired_bootstrap_ci(
        res_true["_max_cos_sub"], null_max_scalar, n_boot=n_boot, seed="e15_max_vs_q2pi_sub_nb"
    )
    ci_hung_vs_q2pi = paired_bootstrap_ci(
        res_true["_hungarian_vals"], null_hung_scalar, n_boot=n_boot, seed="e15_hung_vs_q2pi_sub_nb"
    )
    ci_max_vs_q2pi_norm_after = paired_bootstrap_ci(
        res_true["_max_cos_sub"],
        np.full_like(res_true["_max_cos_sub"], res_q2pi_sub_norm_after["mean_max_cos_topN"]),
        n_boot=n_boot,
        seed="e15_max_vs_q2pi_sub_na",
    )
    ci_max_vs_q2pi_full = paired_bootstrap_ci(
        res_true["_max_cos_sub"],
        np.full_like(res_true["_max_cos_sub"], res_q2pi_full["mean_max_cos_topN"]),
        n_boot=n_boot,
        seed="e15_max_vs_q2pi_full",
    )
    ci_max_vs_rand = paired_bootstrap_ci(
        res_true["_max_cos_sub"], res_rand["_max_cos_sub"], n_boot=n_boot, seed="e15_max_vs_rand"
    )

    def _strip(d: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in d.items() if not k.startswith("_")}

    return {
        "status": "ok",
        "l_A": int(l_A),
        "l_B": int(l_B),
        "d_act_A": int(d_act_a),
        "d_act_B": int(d_act_b),
        "recipient_wdown_source": b_source,
        "col_selection_criterion": col_selection_criterion,
        "q2pi_null_mode": "subspace_matched_topN_norm_before_Q_5draws",
        "top_n_hungarian": int(n_h),
        "R_Wdown_A": _strip(res_true),
        "R_Wdown_A_Q2Pi_null": _strip(res_q2pi_sub_norm_before),
        "R_Wdown_A_Q2Pi_sub_norm_after_null": _strip(res_q2pi_sub_norm_after),
        "R_Wdown_A_Q2Pi_full_null": _strip(res_q2pi_full),
        "R_rand_Wdown_A_null": _strip(res_rand),
        "delta_max_cos_vs_q2pi": ci_max_vs_q2pi,
        "delta_hungarian_vs_q2pi": ci_hung_vs_q2pi,
        "delta_max_cos_vs_q2pi_norm_after": ci_max_vs_q2pi_norm_after,
        "delta_max_cos_vs_q2pi_full": ci_max_vs_q2pi_full,
        "delta_max_cos_vs_rand": ci_max_vs_rand,
    }


# ---------------------------------------------------------------------------
# E1.6: 2 x 2 x 2 Factorial Disaggregation with Cluster-Bootstrapped 3-Way Test
# ---------------------------------------------------------------------------


def run_e16_factorial_disaggregation(
    recipient: nn.Module,
    tokenizer_B: Any,
    test_pairs: Sequence[tuple[FactRecord, FactRecord]],
    fact_idx_map: Mapping[str, int],
    donor_acts: Mapping[str, np.ndarray],
    recip_acts: Mapping[str, np.ndarray],
    align_maps: Mapping[str, Any],
    *,
    batch_size: int,
    device: torch.device,
    n_boot: int,
) -> tuple[dict[str, Any], dict[str, np.ndarray], list[dict[str, Any]]]:
    """Run 2 x 2 x 2 factorial (Type-I/II x last_subj/ans_pos x early_mid/late) + cluster bootstrap 3-way test."""
    l_a_early = int(align_maps["best_l_A"])
    l_b_early = int(align_maps["best_l_B"])
    l_a_late = int(align_maps["late_l_A"])
    l_b_late = int(align_maps["late_l_B"])

    cell_specs = [
        ("last_subj", "early_mid", l_a_early, l_b_early, "h_out_subj", align_maps["h_out_subj_star"], False),
        ("ans_pos", "early_mid", l_a_early, l_b_early, "h_out_ans", align_maps["h_out_ans_star"], True),
        ("last_subj", "late", l_a_late, l_b_late, "h_out_subj", align_maps["h_out_subj_late"], False),
        ("ans_pos", "late", l_a_late, l_b_late, "h_out_ans", align_maps["h_out_ans_late"], True),
    ]

    n_pairs = len(test_pairs)
    target_indices = [fact_idx_map[t.fact_id] for _, t in test_pairs]
    type_is_ii = np.array([1 if t.relation_type == "Type-II" else 0 for _, t in test_pairs], dtype=np.int64)

    cells_summary: dict[str, Any] = {}
    per_cell_arrays: dict[str, np.ndarray] = {}
    e16_samples: list[dict[str, Any]] = []

    # [4, n_pairs] matrix of binary outcomes so cluster bootstrap resamples whole pairs/answer-clusters cleanly!
    y_rot_by_cell = np.zeros((4, n_pairs), dtype=np.int64)
    cell_pos_flag = np.array([0, 1, 0, 1], dtype=np.float64)
    cell_depth_flag = np.array([0, 0, 1, 1], dtype=np.float64)

    for c_idx, (pos_name, depth_name, la, lb, site_prefix, pm, is_ans) in enumerate(cell_specs):
        z_a = torch.from_numpy(donor_acts[f"{site_prefix}_L{la}"][target_indices])
        z_b = torch.from_numpy(recip_acts[f"{site_prefix}_L{lb}"][target_indices])
        z_hat = map_key(z_a, pm, mode="pk")

        res_rot = evaluate_swap_condition_batched(
            recipient,
            tokenizer_B,
            test_pairs,
            z_hat,
            layer_B=lb,
            condition_name=f"e16_rot_{pos_name}_{depth_name}",
            max_new_tokens=MAX_NEW_TOKENS_SPEC,
            batch_size=batch_size,
            device=device,
            swap_at_ans_pos=is_ans,
        )
        res_self = evaluate_swap_condition_batched(
            recipient,
            tokenizer_B,
            test_pairs,
            z_b,
            layer_B=lb,
            condition_name=f"e16_self_{pos_name}_{depth_name}",
            max_new_tokens=MAX_NEW_TOKENS_SPEC,
            batch_size=batch_size,
            device=device,
            swap_at_ans_pos=is_ans,
        )
        y_rot = res_rot["per_pair_acc_multi"]
        y_self = res_self["per_pair_acc_multi"]
        y_rot_by_cell[c_idx] = y_rot.astype(np.int64)
        per_cell_arrays[f"e16_rot_{pos_name}_{depth_name}"] = y_rot
        per_cell_arrays[f"e16_self_{pos_name}_{depth_name}"] = y_self
        e16_samples.extend(res_rot["samples"][: min(32, len(res_rot["samples"]))])

        for rtype_label, rtype_val in (("Type-I", 0), ("Type-II", 1)):
            mask = type_is_ii == rtype_val
            cell_key = f"{rtype_label}|{pos_name}|{depth_name}"
            if mask.any():
                cells_summary[cell_key] = {
                    "n": int(mask.sum()),
                    "l_A": la,
                    "l_B": lb,
                    "rot_acc_multi": float(y_rot[mask].mean()),
                    "self_acc_multi": float(y_self[mask].mean()),
                    "rot_acc_top1": float(res_rot["per_pair_acc_top1"][mask].mean()),
                }
            else:
                cells_summary[cell_key] = {"n": 0, "l_A": la, "l_B": lb, "rot_acc_multi": None, "self_acc_multi": None}

    def _fit_3way_on_pair_indices(pair_idxs: np.ndarray) -> tuple[np.ndarray, float] | None:
        y_m = y_rot_by_cell[:, pair_idxs].reshape(-1)
        if int(np.sum(y_m == 1)) < 2 or int(np.sum(y_m == 0)) < 2:
            return None
        m = pair_idxs.size
        t_v = np.tile(type_is_ii[pair_idxs].astype(np.float64), 4)
        p_v = np.repeat(cell_pos_flag, m)
        d_v = np.repeat(cell_depth_flag, m)
        X_full = np.column_stack([np.ones_like(t_v), t_v, p_v, d_v, t_v * p_v, t_v * d_v, p_v * d_v, t_v * p_v * d_v])
        w_f, ll_f = _fit_logistic_l2(X_full, y_m, l2_reg=1e-4)
        return w_f, ll_f

    all_idx = np.arange(n_pairs, dtype=np.int64)
    # Complete-separation guard (caught by Gate-4 audit): when Type-I or Type-II has 0 positives
    # across all 4 cells, L2-regularized logistic beta_3way is purely a penalty artifact and
    # cluster bootstrap yields a spurious floor p-value (e.g. 2/1001). Report underpowered explicitly!
    n_pos_type1 = int(y_rot_by_cell[:, type_is_ii == 0].sum()) if (type_is_ii == 0).any() else 0
    n_pos_type2 = int(y_rot_by_cell[:, type_is_ii == 1].sum()) if (type_is_ii == 1).any() else 0
    full_fit = _fit_3way_on_pair_indices(all_idx) if (n_pos_type1 >= 2 and n_pos_type2 >= 2) else None
    if full_fit is not None:
        w_full, ll_full = full_fit
        y_all = y_rot_by_cell.reshape(-1)
        t_all = np.tile(type_is_ii.astype(np.float64), 4)
        p_all = np.repeat(cell_pos_flag, n_pairs)
        d_all = np.repeat(cell_depth_flag, n_pairs)
        X_no3 = np.column_stack([np.ones_like(t_all), t_all, p_all, d_all, t_all * p_all, t_all * d_all, p_all * d_all])
        _, ll_no3 = _fit_logistic_l2(X_no3, y_all, l2_reg=1e-4)
        lr_stat_naive = max(0.0, 2.0 * (ll_full - ll_no3))

        # Genuine stratified CLUSTER BOOTSTRAP (resampling answer clusters within relation strata,
        # keeping all 4 repeated-measure cells of each resampled pair together!)
        pair_clusters = [t.obj_id for _, t in test_pairs]
        pair_strata = [t.relation for _, t in test_pairs]
        sc_lists = _build_strata_cluster_lists(pair_clusters, pair_strata)
        n_boot_e16 = min(n_boot, 1000)
        rng = np.random.default_rng(sha256_seed("e16_3way_cluster_boot", n_pairs))
        beta3_boots: list[float] = []
        for _ in range(n_boot_e16):
            parts = []
            for c_arrays in sc_lists:
                g = len(c_arrays)
                for cid in rng.integers(0, g, size=g):
                    parts.append(c_arrays[int(cid)])
            b_idx = np.concatenate(parts, axis=0)
            fit_b = _fit_3way_on_pair_indices(b_idx)
            if fit_b is not None:
                beta3_boots.append(float(fit_b[0][-1]))

        if len(beta3_boots) >= 20:
            b_arr = np.asarray(beta3_boots, dtype=np.float64)
            ci_lo, ci_hi = np.quantile(b_arr, [0.025, 0.975])
            p_le = (int(np.sum(b_arr <= 0.0)) + 1) / (b_arr.size + 1)
            p_ge = (int(np.sum(b_arr >= 0.0)) + 1) / (b_arr.size + 1)
            p_cluster_boot = float(min(1.0, 2.0 * min(p_le, p_ge)))
            se_cluster = float(np.std(b_arr, ddof=1))
        else:
            ci_lo, ci_hi, se_cluster, p_cluster_boot = None, None, None, 1.0

        interaction_res = {
            "status": "ok",
            "beta_3way_TypeII_x_AnsPos_x_Late": float(w_full[-1]),
            "cluster_boot_se": se_cluster,
            "cluster_boot_ci_low": float(ci_lo) if ci_lo is not None else None,
            "cluster_boot_ci_high": float(ci_hi) if ci_hi is not None else None,
            "p_value": p_cluster_boot,  # Primary cluster-robust p-value!
            "n_valid_cluster_boot": len(beta3_boots),
            "naive_stacked_lr_stat_diag": lr_stat_naive,
            "naive_stacked_lr_p_diag": float(chi2.sf(lr_stat_naive, df=1)),
            "coefficients": {
                "intercept": float(w_full[0]),
                "TypeII": float(w_full[1]),
                "AnsPos": float(w_full[2]),
                "Late": float(w_full[3]),
                "TypeII_x_AnsPos": float(w_full[4]),
                "TypeII_x_Late": float(w_full[5]),
                "AnsPos_x_Late": float(w_full[6]),
                "TypeII_x_AnsPos_x_Late": float(w_full[7]),
            },
        }
    else:
        y_all = y_rot_by_cell.reshape(-1)
        interaction_res = {
            "status": "insufficient_class_balance",
            "n_pos": int(np.sum(y_all == 1)),
            "n_neg": int(np.sum(y_all == 0)),
            "p_value": 1.0,
        }

    summary = {
        "l_A_early": l_a_early,
        "l_B_early": l_b_early,
        "l_A_late": l_a_late,
        "l_B_late": l_b_late,
        "n_pairs": n_pairs,
        "cells": cells_summary,
        "three_way_interaction": interaction_res,
    }
    return summary, per_cell_arrays, e16_samples


# ---------------------------------------------------------------------------
# Main Phase 1 Pipeline
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="KEYGRAFT Phase 1 Neuron & MoE Router Anatomy")
    parser.add_argument("--phase0-dir", type=str, default=None, help="Directory with Phase 0 cached artifacts")
    parser.add_argument("--recipient", type=str, default=None, help="Optional recipient model override")
    parser.add_argument("--out-dir", type=str, default="results/keygraft/phase1")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-swap-pairs", type=int, default=None, help="Optional cap on TEST_BOTH_KNOWN swap pairs")
    parser.add_argument("--max-rescue-facts", type=int, default=400, help="Max failed swaps for E1.4 rescue")
    parser.add_argument("--dryrun-synthetic", action="store_true", help="Fast CPU synthetic end-to-end smoke test")
    parser.add_argument("--synthetic-moe", action="store_true", help="Test synthetic MoE recipient path (E1.2)")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--allow-failed-phase0", action="store_true", help="Proceed even if Phase 0 verdict is VOID")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--n-boot", type=int, default=10000)
    return parser.parse_args(argv)


def run_phase1(args: argparse.Namespace) -> dict[str, Any]:
    t_start = time.perf_counter()
    device = resolve_device(args.device)
    if args.dryrun_synthetic and args.device == "auto":
        device = torch.device("cpu")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    samples_dir = out_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    if args.phase0_dir is None:
        if not args.dryrun_synthetic:
            raise ValueError("--phase0-dir is required unless --dryrun-synthetic is set")
        phase0_dir = out_dir / "_synthetic_phase0"
        if not (phase0_dir / "phase0_summary.json").is_file():
            p0_argv = ["--dryrun-synthetic", "--out-dir", str(phase0_dir), "--device", str(device)]
            if args.synthetic_moe:
                p0_argv.append("--synthetic-moe")
            run_phase0(parse_phase0_args(p0_argv))
    else:
        phase0_dir = Path(args.phase0_dir)

    p0_summary = load_json(phase0_dir / "phase0_summary.json")
    is_syn = bool(args.dryrun_synthetic or p0_summary.get("dryrun_synthetic", False))
    is_syn_moe = bool(args.synthetic_moe or p0_summary.get("synthetic_moe", False))
    n_boot = min(int(args.n_boot), 500) if is_syn else int(args.n_boot)

    if (not is_syn) and (not args.allow_failed_phase0):
        verdict = p0_summary.get("phase0_verdict", {}).get("verdict", "VOID")
        if verdict != "PASS":
            raise RuntimeError(
                f"Phase 0 hard stop-gate verdict is {verdict} (failed={p0_summary.get('phase0_verdict', {}).get('failed_gates')}). "
                "Fix Phase 0 calibration or pass --allow-failed-phase0 explicitly."
            )

    facts = deserialize_facts_jsonl(phase0_dir / "facts_filtered.jsonl")
    fact_idx_map = {f.fact_id: i for i, f in enumerate(facts)}
    donor_acts = load_npz(phase0_dir / "donor_phase0.npz")
    recip_acts = load_npz(phase0_dir / "recip_acts.npz")
    p0_per_fact = load_npz(phase0_dir / "phase0_per_fact.npz")
    align_maps = load_torch(phase0_dir / "align_maps.pt", map_location="cpu")
    donor_wdown = load_torch(phase0_dir / "donor_wdown.pt", map_location="cpu")

    l_a_star = int(align_maps["best_l_A"])
    l_b_star = int(align_maps["best_l_B"])
    map_pk: ProcrustesMap = align_maps["h_out_subj_star"]
    map_shuf: ProcrustesMap = align_maps["h_out_subj_star_shuffled"]
    map_rand: ProcrustesMap = align_maps["h_out_subj_star_random_orth"]
    fit_fact_indices = align_maps.get("fit_fact_indices")

    recip_name = args.recipient or str(p0_summary["recipient"])
    print(f"[Phase 1] Loading recipient={recip_name} | (l_A*={l_a_star}, l_B*={l_b_star}) | device={device}")

    if is_syn:
        from studies.keygraft.dryrun import SyntheticCausalLM

        tok_B = build_synthetic_tokenizer(add_bos=False, vocab_size=1024)
        recipient = SyntheticCausalLM(
            vocab_size=1024,
            hidden_size=40,
            intermediate_size=96,
            num_layers=4,
            is_moe=is_syn_moe,
            num_experts=4,
            top_k=2,
            expert_intermediate_size=24,
            seed_tag="phase0_recip_moe" if is_syn_moe else "phase0_recip_dense",
        ).to(device)
    else:
        tok_B = load_hf_tokenizer(recip_name)
        recipient = load_hf_causal_lm(recip_name, device=device)

    adapter_B = inspect_model(recipient, warn_on_post_norm=True)
    L_B = adapter_B.n_layers

    # CRITICAL FIX #2: ResidualKeySwapHook replaces the OUTPUT of layer l_b_star,
    # so downstream post-swap layers MUST start strictly at l_b_star + 1!
    post_layers = list(range(l_b_star + 1, L_B))
    rescue_layers = list(range(l_b_star + 1, min(L_B, l_b_star + 6)))
    if not post_layers:
        raise ValueError(f"No post-swap layers exist after l_b_star={l_b_star} for L_B={L_B}")
    assert all(l > l_b_star for l in post_layers) and all(l > l_b_star for l in rescue_layers)

    strata_arr = p0_per_fact["strata"]
    dark_triggers_arr = p0_per_fact["dark_triggers_json"]
    fit_facts_all = [f for f in facts if f.split == "POOL_FIT"]
    test_both_known = [facts[i] for i in range(len(facts)) if str(strata_arr[i]) == "TEST_BOTH_KNOWN"]
    test_dark_mem = [facts[i] for i in range(len(facts)) if str(strata_arr[i]) == "TEST_DARK_MEM"]
    dark_triggers_by_id = {
        facts[i].fact_id: json.loads(str(dark_triggers_arr[i]))
        for i in range(len(facts))
        if str(strata_arr[i]) == "TEST_DARK_MEM"
    }
    rel_answers_all = build_candidate_pool_by_relation(facts)

    test_pairs = build_swap_pairs(test_both_known, seed="keygraft_phase0_test_v1")
    if args.max_swap_pairs is not None:
        test_pairs = test_pairs[: int(args.max_swap_pairs)]
    elif is_syn:
        test_pairs = test_pairs[:24]
    n_pairs = len(test_pairs)
    print(f"[Phase 1] TEST_BOTH_KNOWN swap pairs: {n_pairs} | TEST_DARK_MEM: {len(test_dark_mem)} | post_layers={post_layers}")

    # Precompute write-norm weights ||W_down_B[:, j]||_2 for dense post_layers AND l_b_star (for E1.5!)
    capture_ref_layers = sorted(set(post_layers + [l_b_star]))
    wdown_norms_B: dict[int, torch.Tensor] = {}
    for l in capture_ref_layers:
        sp = adapter_B.get_layer(l)
        if sp.dense_mlp is not None:
            wd = sp.dense_mlp.down_proj.weight.detach().float().cpu()
            if sp.post_ffn_norm is not None:
                gp, _, _ = get_effective_rmsnorm_weight_fp32(sp.post_ffn_norm)
                wd = wd * gp.cpu().unsqueeze(1)
            wdown_norms_B[l] = torch.linalg.norm(wd, dim=0)

    # ------------------------------------------------------------------
    # E1.1 & E1.2 Pass A: Unswapped reference activations & relation means
    # (also captures recipient active write-energy at l_b_star for symmetric E1.5!)
    # ------------------------------------------------------------------
    unique_bk_ids = sorted({h.fact_id for h, _ in test_pairs} | {t.fact_id for _, t in test_pairs})
    unique_bk_facts = [facts[fact_idx_map[fid]] for fid in unique_bk_ids]

    ref_dense_subj: dict[str, dict[int, torch.Tensor]] = {}
    ref_dense_ans: dict[str, dict[int, torch.Tensor]] = {}
    ref_moe_router_subj: dict[str, dict[int, dict[str, torch.Tensor]]] = {}
    ref_moe_acts_subj: dict[str, dict[int, torch.Tensor]] = {}

    rel_sum_subj: dict[tuple[str, int], torch.Tensor] = {}
    rel_sum_ans: dict[tuple[str, int], torch.Tensor] = {}
    rel_cnt: dict[str, int] = defaultdict(int)
    recip_lB_abs_act_sum: torch.Tensor | None = None

    # Per-(relation, layer, expert_id) unweighted activation running sums for MoE relation centering
    moe_exp_sum: dict[tuple[str, int, int], torch.Tensor] = {}
    moe_exp_cnt: dict[tuple[str, int, int], int] = defaultdict(int)

    with RecipientAnatomyCaptureHook(adapter_B, layers=capture_ref_layers, to_cpu=True) as cap_ref:
        with torch.no_grad():
            for f in unique_bk_facts:
                prompt, span = f.get_prompt_and_span("T0")
                p_subj = locate_subject_last_token(tok_B, prompt, f.subj, char_span=span)
                ids = list(tok_B(prompt, add_special_tokens=True)["input_ids"])
                p_ans = len(ids) - 1
                inp = torch.tensor([ids], dtype=torch.long, device=device)

                cap_ref.clear()
                cap_ref.set_positions([[p_subj, p_ans]])
                try:
                    recipient(input_ids=inp, use_cache=False)
                except TypeError:
                    recipient(inp)

                rel_cnt[f.relation] += 1
                if not adapter_B.is_moe:
                    if l_b_star in cap_ref.dense_acts:
                        a_lb = cap_ref.dense_acts[l_b_star][0, 0].abs()
                        recip_lB_abs_act_sum = a_lb.clone() if recip_lB_abs_act_sum is None else recip_lB_abs_act_sum + a_lb
                    ref_dense_subj[f.fact_id] = {}
                    ref_dense_ans[f.fact_id] = {}
                    for l in post_layers:
                        if l in cap_ref.dense_acts:
                            a_pair = cap_ref.dense_acts[l][0]  # [2, d_act]
                            ref_dense_subj[f.fact_id][l] = a_pair[0]
                            ref_dense_ans[f.fact_id][l] = a_pair[1]
                            key = (f.relation, l)
                            if key not in rel_sum_subj:
                                rel_sum_subj[key] = a_pair[0].clone()
                                rel_sum_ans[key] = a_pair[1].clone()
                            else:
                                rel_sum_subj[key].add_(a_pair[0])
                                rel_sum_ans[key].add_(a_pair[1])
                else:
                    ref_moe_router_subj[f.fact_id] = {}
                    ref_moe_acts_subj[f.fact_id] = {}
                    for l in post_layers:
                        if l in cap_ref.moe_router:
                            rd = {kr: vr[0, 0] for kr, vr in cap_ref.moe_router[l].items()}
                            ref_moe_router_subj[f.fact_id][l] = rd
                            if l in cap_ref.moe_acts:
                                ma = cap_ref.moe_acts[l][0, 0]
                                ref_moe_acts_subj[f.fact_id][l] = ma
                                raw_e = _unweight_moe_acts(ma, rd["top_k_weights"])
                                idx_e = [int(e) for e in rd["top_k_index"].reshape(-1).tolist()]
                                for slot_i, eid in enumerate(idx_e):
                                    ek = (f.relation, l, eid)
                                    moe_exp_cnt[ek] += 1
                                    if ek not in moe_exp_sum:
                                        moe_exp_sum[ek] = raw_e[slot_i].clone()
                                    else:
                                        moe_exp_sum[ek].add_(raw_e[slot_i])

    rel_mean_subj: dict[tuple[str, int], torch.Tensor] = {
        (rel, l): vec / float(max(1, rel_cnt[rel])) for (rel, l), vec in rel_sum_subj.items()
    }
    rel_mean_ans: dict[tuple[str, int], torch.Tensor] = {
        (rel, l): vec / float(max(1, rel_cnt[rel])) for (rel, l), vec in rel_sum_ans.items()
    }
    moe_exp_rel_mean: dict[tuple[str, int], dict[int, torch.Tensor]] = defaultdict(dict)
    for (rel, l, eid), s_vec in moe_exp_sum.items():
        # Guard against count-1 self-inclusion where vt - mu_e == 0 produces spurious finite 0.0 cosine/WAO
        if moe_exp_cnt[(rel, l, eid)] >= 2:
            moe_exp_rel_mean[(rel, l)][eid] = s_vec / float(moe_exp_cnt[(rel, l, eid)])

    recip_lB_active_energy: torch.Tensor | None = None
    if recip_lB_abs_act_sum is not None and l_b_star in wdown_norms_B:
        recip_lB_active_energy = (recip_lB_abs_act_sum / float(max(1, len(unique_bk_facts)))) * wdown_norms_B[l_b_star]

    # Compute recipient J-lens attributions strictly on rescue_layers (l >= l_b_star + 1)
    target_attr_by_id: dict[str, dict[int, torch.Tensor]] = {}
    target_grad_by_id: dict[str, dict[int, torch.Tensor]] = {}

    if not adapter_B.is_moe:
        unique_target_ids = sorted({t.fact_id for _, t in test_pairs})
        for tid in unique_target_ids:
            f = facts[fact_idx_map[tid]]
            prompt, span = f.get_prompt_and_span("T0")
            p_subj = locate_subject_last_token(tok_B, prompt, f.subj, char_span=span)
            p_ids, a_ids = compute_teacher_forced_answer_ids(tok_B, prompt, f.obj)
            gold_tok = int(a_ids[0])
            cand_strs = build_relation_candidate_pool(f, rel_answers_all.get(f.relation, [f.obj]), max_candidates=24)
            cand_toks = [gold_tok]
            for cs in cand_strs[1:]:
                try:
                    _, ca = compute_teacher_forced_answer_ids(tok_B, prompt, cs)
                    if int(ca[0]) != gold_tok:
                        cand_toks.append(int(ca[0]))
                except Exception:
                    continue
            if len(cand_toks) < 2:
                cand_toks.append((gold_tok + 1) % max(2, adapter_B.vocab_size))

            a_null_rel = {l: rel_mean_subj[(f.relation, l)] for l in rescue_layers if (f.relation, l) in rel_mean_subj}
            attr_res = compute_donor_jlens_attrib(
                adapter_B,
                torch.tensor([p_ids], dtype=torch.long),
                gold_token_id=gold_tok,
                candidate_token_ids=cand_toks,
                layers=rescue_layers,
                positions=[p_subj],
                ans_pos=-1,
                a_null_by_layer=a_null_rel,
                compute_rot_q2pi=False,
                compute_svd=False,
                top_k_max=min(256, adapter_B.get_layer(rescue_layers[0]).d_act),
            )
            target_attr_by_id[tid] = {l: attr_res["per_layer"][l]["attr_jlens"] for l in rescue_layers}
            target_grad_by_id[tid] = {l: attr_res["per_layer"][l]["grad_x"][0] for l in rescue_layers}

    # ------------------------------------------------------------------
    # E1.1 & E1.2 Pass B: Swap Conditions & Streaming Alignment Metrics
    # ------------------------------------------------------------------
    cond_names = ("rot_donor_key", "self_swap", "shuffled_R", "random_orth_R")
    target_indices_p = [fact_idx_map[t.fact_id] for _, t in test_pairs]
    z_a_p = torch.from_numpy(donor_acts[f"h_out_subj_L{l_a_star}"][target_indices_p])
    z_b_p = torch.from_numpy(recip_acts[f"h_out_subj_L{l_b_star}"][target_indices_p])

    z_by_cond = {
        "rot_donor_key": map_key(z_a_p, map_pk, mode="pk"),
        "self_swap": z_b_p,
        "shuffled_R": map_key(z_a_p, map_shuf, mode="pk"),
        "random_orth_R": map_key(z_a_p, map_rand, mode="pk"),
    }
    d_res_pairs = (
        torch.linalg.norm(z_by_cond["rot_donor_key"] - z_b_p, dim=-1)
        / torch.linalg.norm(z_b_p - map_pk.mu_B.cpu(), dim=-1).clamp_min(1e-8)
    ).numpy().astype(np.float32)

    metric_keys_dense = (
        "cos_subj", "cos_ans", "cos_vs_orig_subj", "wao_subj", "wao_ans", "j32_subj", "j128_subj", "j512_subj", "fcnr64_subj"
    )
    metric_keys_moe = (
        "moe_j_exp",
        "moe_top1_match",
        "moe_1_minus_jsd",
        "moe_within_wao",
        "moe_within_cos",
        "moe_within_wao_rw",
        "moe_within_cos_rw",
    )
    e11_arrays: dict[str, dict[str, np.ndarray]] = {
        c: {mk: np.full(n_pairs, np.nan, dtype=np.float32) for mk in metric_keys_dense} for c in cond_names
    }
    e12_arrays: dict[str, dict[str, np.ndarray]] = {
        c: {mk: np.full(n_pairs, np.nan, dtype=np.float32) for mk in metric_keys_moe} for c in cond_names
    }
    y_multi_by_cond: dict[str, np.ndarray] = {c: np.zeros(n_pairs, dtype=np.int8) for c in cond_names}
    y_top1_by_cond: dict[str, np.ndarray] = {c: np.zeros(n_pairs, dtype=np.int8) for c in cond_names}

    swap_acts_for_rescue: dict[int, dict[int, torch.Tensor]] = {}
    phase1_samples: list[dict[str, Any]] = []

    with RecipientAnatomyCaptureHook(adapter_B, layers=post_layers, to_cpu=True) as cap_sw:
        with torch.no_grad():
            for pi, (host_f, target_f) in enumerate(test_pairs):
                prompt, span = host_f.get_prompt_and_span("T0")
                p_subj = locate_subject_last_token(tok_B, prompt, host_f.subj, char_span=span)
                ids = list(tok_B(prompt, add_special_tokens=True)["input_ids"])
                p_ans = len(ids) - 1

                for cname in cond_names:
                    z_vec = z_by_cond[cname][pi].unsqueeze(0)
                    cur = torch.tensor([ids], dtype=torch.long, device=device)

                    gen_ids: list[int] = []
                    first_id = 0
                    step0_dense: dict[int, torch.Tensor] = {}
                    step0_moe_router: dict[int, dict[str, torch.Tensor]] = {}
                    step0_moe_acts: dict[int, torch.Tensor] = {}

                    with ResidualKeySwapHook(
                        adapter_B,
                        layer_idx=l_b_star,
                        z_hat_B=z_vec,
                        positions=[p_subj],
                        site="layer_output",
                        kv_cache_safe=False,
                    ):
                        for step in range(MAX_NEW_TOKENS_SPEC):
                            if step == 0:
                                cap_sw.clear()
                                cap_sw.set_positions([[p_subj, p_ans]])
                            try:
                                out = recipient(input_ids=cur, use_cache=False)
                            except TypeError:
                                out = recipient(cur)
                            logits = out.logits if hasattr(out, "logits") else out[0]
                            next_tok = int(logits[0, -1].float().argmax().item())
                            if step == 0:
                                first_id = next_tok
                                step0_dense = {l: v[0].clone() for l, v in cap_sw.dense_acts.items()}
                                step0_moe_router = {
                                    l: {kr: vr[0, 0].clone() for kr, vr in rd.items()}
                                    for l, rd in cap_sw.moe_router.items()
                                }
                                step0_moe_acts = {l: v[0, 0].clone() for l, v in cap_sw.moe_acts.items()}
                            gen_ids.append(next_tok)
                            cur = torch.cat([cur, torch.tensor([[next_tok]], dtype=torch.long, device=device)], dim=-1)

                    gen_text = tok_B.decode(gen_ids, skip_special_tokens=True)
                    ok_top1 = grade_top1_match(tok_B, first_id, prompt, target_f.possible_answers)
                    ok_multi = grade_multi_match(gen_text, target_f.possible_answers)
                    y_multi_by_cond[cname][pi] = 1 if ok_multi else 0
                    y_top1_by_cond[cname][pi] = 1 if ok_top1 else 0

                    if not adapter_B.is_moe:
                        cos_s_l, cos_a_l, cos_orig_l, wao_s_l, wao_a_l = [], [], [], [], []
                        j32_l, j128_l, j512_l, fcnr_l = [], [], [], []
                        for l in post_layers:
                            if l not in step0_dense:
                                continue
                            mu_s = rel_mean_subj[(target_f.relation, l)]
                            mu_a = rel_mean_ans[(target_f.relation, l)]
                            sw_s = step0_dense[l][0] - mu_s
                            sw_a = step0_dense[l][1] - mu_a
                            tg_s = ref_dense_subj[target_f.fact_id][l] - mu_s
                            tg_a = ref_dense_ans[target_f.fact_id][l] - mu_a
                            og_s = ref_dense_subj[host_f.fact_id][l] - mu_s

                            cos_s_l.append(compute_centered_cosine(sw_s, tg_s))
                            cos_a_l.append(compute_centered_cosine(sw_a, tg_a))
                            cos_orig_l.append(compute_centered_cosine(sw_s, og_s))
                            wao_s_l.append(compute_wao(sw_s, tg_s))
                            wao_a_l.append(compute_wao(sw_a, tg_a))

                            wn = wdown_norms_B.get(l)
                            j32_l.append(compute_topk_jaccard(sw_s, tg_s, 32, weights=wn))
                            j128_l.append(compute_topk_jaccard(sw_s, tg_s, 128, weights=wn))
                            j512_l.append(compute_topk_jaccard(sw_s, tg_s, 512, weights=wn))
                            if l in target_attr_by_id.get(target_f.fact_id, {}):
                                fcnr_l.append(compute_fcnr(sw_s, tg_s, target_attr_by_id[target_f.fact_id][l], top_k=64))

                        e11_arrays[cname]["cos_subj"][pi] = float(np.mean(cos_s_l)) if cos_s_l else np.nan
                        e11_arrays[cname]["cos_ans"][pi] = float(np.mean(cos_a_l)) if cos_a_l else np.nan
                        e11_arrays[cname]["cos_vs_orig_subj"][pi] = float(np.mean(cos_orig_l)) if cos_orig_l else np.nan
                        e11_arrays[cname]["wao_subj"][pi] = float(np.mean(wao_s_l)) if wao_s_l else np.nan
                        e11_arrays[cname]["wao_ans"][pi] = float(np.mean(wao_a_l)) if wao_a_l else np.nan
                        e11_arrays[cname]["j32_subj"][pi] = float(np.mean(j32_l)) if j32_l else np.nan
                        e11_arrays[cname]["j128_subj"][pi] = float(np.mean(j128_l)) if j128_l else np.nan
                        e11_arrays[cname]["j512_subj"][pi] = float(np.mean(j512_l)) if j512_l else np.nan
                        e11_arrays[cname]["fcnr64_subj"][pi] = float(np.mean(fcnr_l)) if fcnr_l else np.nan

                        if cname == "rot_donor_key":
                            swap_acts_for_rescue[pi] = {l: step0_dense[l][0] for l in rescue_layers if l in step0_dense}
                    else:
                        je_l, t1_l, jsd_l, ww_l, wc_l, wwrw_l, wcrw_l = [], [], [], [], [], [], []
                        for l in post_layers:
                            if l in step0_moe_router and l in ref_moe_router_subj[target_f.fact_id]:
                                m_ov = compute_moe_layer_overlap(
                                    step0_moe_router[l],
                                    ref_moe_router_subj[target_f.fact_id][l],
                                    step0_moe_acts.get(l),
                                    ref_moe_acts_subj[target_f.fact_id].get(l),
                                    expert_rel_means=moe_exp_rel_mean.get((target_f.relation, l)),
                                )
                                je_l.append(m_ov["moe_j_exp"])
                                t1_l.append(m_ov["moe_top1_match"])
                                jsd_l.append(m_ov["moe_1_minus_jsd"])
                                # Keep NaN strictly separate from 0.0 when no shared expert fired!
                                if math.isfinite(m_ov["moe_within_wao"]):
                                    ww_l.append(m_ov["moe_within_wao"])
                                if math.isfinite(m_ov["moe_within_cos"]):
                                    wc_l.append(m_ov["moe_within_cos"])
                                if math.isfinite(m_ov["moe_within_wao_rw"]):
                                    wwrw_l.append(m_ov["moe_within_wao_rw"])
                                if math.isfinite(m_ov["moe_within_cos_rw"]):
                                    wcrw_l.append(m_ov["moe_within_cos_rw"])
                        e12_arrays[cname]["moe_j_exp"][pi] = float(np.mean(je_l)) if je_l else np.nan
                        e12_arrays[cname]["moe_top1_match"][pi] = float(np.mean(t1_l)) if t1_l else np.nan
                        e12_arrays[cname]["moe_1_minus_jsd"][pi] = float(np.mean(jsd_l)) if jsd_l else np.nan
                        e12_arrays[cname]["moe_within_wao"][pi] = float(np.mean(ww_l)) if ww_l else np.nan
                        e12_arrays[cname]["moe_within_cos"][pi] = float(np.mean(wc_l)) if wc_l else np.nan
                        e12_arrays[cname]["moe_within_wao_rw"][pi] = float(np.mean(wwrw_l)) if wwrw_l else np.nan
                        e12_arrays[cname]["moe_within_cos_rw"][pi] = float(np.mean(wcrw_l)) if wcrw_l else np.nan

                    if pi < 32:
                        rec_s: dict[str, Any] = {
                            "experiment": "E1.1" if not adapter_B.is_moe else "E1.2",
                            "condition": cname,
                            "host_fact_id": host_f.fact_id,
                            "target_fact_id": target_f.fact_id,
                            "relation": target_f.relation,
                            "gold_obj": target_f.obj,
                            "generated_text": gen_text,
                            "acc_multi": bool(ok_multi),
                            "acc_top1": bool(ok_top1),
                        }
                        if not adapter_B.is_moe:
                            rec_s["cos_subj"] = _sanitize_for_strict_json(float(e11_arrays[cname]["cos_subj"][pi]))
                            rec_s["wao_subj"] = _sanitize_for_strict_json(float(e11_arrays[cname]["wao_subj"][pi]))
                            rec_s["fcnr64_subj"] = _sanitize_for_strict_json(float(e11_arrays[cname]["fcnr64_subj"][pi]))
                        else:
                            rec_s["moe_j_exp"] = _sanitize_for_strict_json(float(e12_arrays[cname]["moe_j_exp"][pi]))
                            rec_s["moe_within_wao"] = _sanitize_for_strict_json(float(e12_arrays[cname]["moe_within_wao"][pi]))
                        phase1_samples.append(rec_s)

    pair_clusters = [t.obj_id for _, t in test_pairs]
    pair_strata = [t.relation for _, t in test_pairs]

    def _paired_ci_finite(a: np.ndarray, b: np.ndarray, seed: Any) -> dict[str, Any] | None:
        mask = np.isfinite(a) & np.isfinite(b)
        if int(mask.sum()) < 2:
            return None
        return paired_bootstrap_ci(
            a[mask],
            b[mask],
            n_boot=n_boot,
            seed=seed,
            clusters=[pair_clusters[i] for i in range(n_pairs) if mask[i]],
            strata=[pair_strata[i] for i in range(n_pairs) if mask[i]],
        )

    if not adapter_B.is_moe:
        e11_summary: dict[str, Any] = {
            "applicable": True,
            "n_pairs": n_pairs,
            "post_layers": post_layers,
            "conditions": {
                c: {
                    "acc_multi": float(y_multi_by_cond[c].mean()) if n_pairs else 0.0,
                    "acc_top1": float(y_top1_by_cond[c].mean()) if n_pairs else 0.0,
                    **{mk: _nanmean_safe(e11_arrays[c][mk]) for mk in metric_keys_dense},
                }
                for c in cond_names
            },
            "paired_vs_shuffled_R": {
                mk: _paired_ci_finite(e11_arrays["rot_donor_key"][mk], e11_arrays["shuffled_R"][mk], ("e11_vs_shuf", mk))
                for mk in ("cos_subj", "wao_subj", "j32_subj", "j128_subj", "fcnr64_subj")
            },
            "paired_vs_random_orth_R": {
                mk: _paired_ci_finite(e11_arrays["rot_donor_key"][mk], e11_arrays["random_orth_R"][mk], ("e11_vs_rand", mk))
                for mk in ("cos_subj", "wao_subj", "j32_subj", "j128_subj", "fcnr64_subj")
            },
        }
        e12_summary: dict[str, Any] = {"applicable": False, "reason": "dense_recipient"}
    else:
        e11_summary = {
            "applicable": False,
            "reason": "moe_recipient_see_E1_2_moe_router_anatomy",
            "n_pairs": n_pairs,
            "post_layers": post_layers,
            "conditions": {
                c: {
                    "acc_multi": float(y_multi_by_cond[c].mean()) if n_pairs else 0.0,
                    "acc_top1": float(y_top1_by_cond[c].mean()) if n_pairs else 0.0,
                }
                for c in cond_names
            },
        }
        joint_moe = run_nested_logistic_delong(
            y_multi_by_cond["rot_donor_key"],
            {
                "d_res": d_res_pairs,
                "moe_j_exp": e12_arrays["rot_donor_key"]["moe_j_exp"],
                "moe_within_wao": e12_arrays["rot_donor_key"]["moe_within_wao"],
            },
            m0_names=["d_res"],
            m1_extra_names=["moe_j_exp", "moe_within_wao"],
            relations=pair_strata,
            clusters=pair_clusters,
            n_boot=n_boot,
            seed_tag="e12_moe_joint",
        )
        joint_moe.pop("oof_M0", None)
        joint_moe.pop("oof_M1", None)
        e12_summary = {
            "applicable": True,
            "n_pairs": n_pairs,
            "post_layers": post_layers,
            "frac_pairs_with_shared_experts_rot": float(
                np.isfinite(e12_arrays["rot_donor_key"]["moe_within_wao"]).mean()
            ) if n_pairs else 0.0,
            "conditions": {
                c: {
                    "acc_multi": float(y_multi_by_cond[c].mean()) if n_pairs else 0.0,
                    "acc_top1": float(y_top1_by_cond[c].mean()) if n_pairs else 0.0,
                    **{mk: _nanmean_safe(e12_arrays[c][mk]) for mk in metric_keys_moe},
                    "n_finite_within_expert": int(np.isfinite(e12_arrays[c]["moe_within_wao"]).sum()),
                }
                for c in cond_names
            },
            "paired_vs_shuffled_R": {
                mk: _paired_ci_finite(e12_arrays["rot_donor_key"][mk], e12_arrays["shuffled_R"][mk], ("e12_vs_shuf", mk))
                for mk in metric_keys_moe
            },
            "joint_logistic_router_vs_within": joint_moe,
        }

    # ------------------------------------------------------------------
    # E1.3: Nested Logistic Regression + Shared-Fold Paired DeLong + Clustered AUROC CI
    # ------------------------------------------------------------------
    if not adapter_B.is_moe:
        e13_known_features = {
            "d_res": d_res_pairs,
            "fcnr64": e11_arrays["rot_donor_key"]["fcnr64_subj"],
            "wao": e11_arrays["rot_donor_key"]["wao_subj"],
        }
        e13_m1_extra = ["fcnr64", "wao"]
    else:
        e13_known_features = {
            "d_res": d_res_pairs,
            "moe_j_exp": e12_arrays["rot_donor_key"]["moe_j_exp"],
            "moe_within_wao": e12_arrays["rot_donor_key"]["moe_within_wao"],
        }
        e13_m1_extra = ["moe_j_exp", "moe_within_wao"]

    e13_known_raw = run_nested_logistic_delong(
        y_multi_by_cond["rot_donor_key"],
        e13_known_features,
        m0_names=["d_res"],
        m1_extra_names=e13_m1_extra,
        relations=pair_strata,
        clusters=pair_clusters,
        n_boot=n_boot,
        seed_tag="e13_known",
    )
    oof_known_m0 = e13_known_raw.pop("oof_M0", np.zeros(0, dtype=np.float64))
    oof_known_m1 = e13_known_raw.pop("oof_M1", np.zeros(0, dtype=np.float64))

    # Carbon-verified diagnostic (t_ans routing survival): add already-recorded answer-position
    # neuron alignment (cos_ans, wao_ans) alongside t_subj alignment (pre-registered test_both_known
    # remains untouched as the primary Family F1 test).
    e13_known_with_tans: dict[str, Any] | None = None
    if not adapter_B.is_moe:
        e13_known_with_tans = run_nested_logistic_delong(
            y_multi_by_cond["rot_donor_key"],
            {
                "d_res": d_res_pairs,
                "fcnr64": e11_arrays["rot_donor_key"]["fcnr64_subj"],
                "wao": e11_arrays["rot_donor_key"]["wao_subj"],
                "cos_ans": e11_arrays["rot_donor_key"]["cos_ans"],
                "wao_ans": e11_arrays["rot_donor_key"]["wao_ans"],
            },
            m0_names=["d_res"],
            m1_extra_names=["fcnr64", "wao", "cos_ans", "wao_ans"],
            relations=pair_strata,
            clusters=pair_clusters,
            n_boot=n_boot,
            seed_tag="e13_known",
        )
        e13_known_with_tans.pop("oof_M0", None)
        e13_known_with_tans.pop("oof_M1", None)

    # E1.3 Dark Memories: exclude cand_rank_1-only dark memories (no unlocked prompt!) from unlocked-prompt alignment!
    dark_eval_all = test_dark_mem[: (16 if is_syn else len(test_dark_mem))]
    dark_eval: list[FactRecord] = []
    n_dark_cand_rank_only = 0
    for dfact in dark_eval_all:
        triggers = dark_triggers_by_id.get(dfact.fact_id, [])
        has_prompt_trigger = any(
            t in ("icl_3shot", "paraphrase_T1", "paraphrase_T2", "paraphrase_T3") for t in triggers
        )
        if not has_prompt_trigger:
            n_dark_cand_rank_only += 1
            continue
        dark_eval.append(dfact)

    n_dark = len(dark_eval)
    dark_y_unlock = np.zeros(n_dark, dtype=np.int8)
    dark_d_res = np.zeros(n_dark, dtype=np.float32)
    dark_cos_rot_icl = np.zeros(n_dark, dtype=np.float32)
    dark_wao_rot_icl = np.zeros(n_dark, dtype=np.float32)
    dark_cos_dir_icl = np.zeros(n_dark, dtype=np.float32)
    dark_cos_shuf_icl = np.zeros(n_dark, dtype=np.float32)

    if n_dark > 0:
        with RecipientAnatomyCaptureHook(adapter_B, layers=post_layers, to_cpu=True) as cap_dm:
            with torch.no_grad():
                for di, dfact in enumerate(dark_eval):
                    fidx = fact_idx_map[dfact.fact_id]
                    z_a_d = torch.from_numpy(donor_acts[f"h_out_subj_L{l_a_star}"][fidx : fidx + 1])
                    z_b_d = torch.from_numpy(recip_acts[f"h_out_subj_L{l_b_star}"][fidx : fidx + 1])
                    z_hat_d = map_key(z_a_d, map_pk, mode="pk")
                    z_shuf_d = map_key(z_a_d, map_shuf, mode="pk")
                    dark_d_res[di] = float(
                        (
                            torch.linalg.norm(z_hat_d - z_b_d)
                            / torch.linalg.norm(z_b_d - map_pk.mu_B.cpu()).clamp_min(1e-8)
                        ).item()
                    )

                    triggers = dark_triggers_by_id.get(dfact.fact_id, [])
                    if "icl_3shot" in triggers:
                        # Fail loudly if icl_3shot was the recorded trigger and build_icl_prompt fails!
                        pi_icl = build_icl_prompt(dfact, fit_facts_all, template="T0", n_shots=3)
                        ref_prompt, ref_span = pi_icl.prompt, pi_icl.char_span
                    else:
                        ref_prompt, ref_span = None, None  # type: ignore[assignment]
                        for tk in ("T1", "T2", "T3"):
                            if f"paraphrase_{tk}" in triggers:
                                ref_prompt, ref_span = dfact.get_prompt_and_span(tk)
                                break
                        if ref_prompt is None:
                            raise RuntimeError(f"Unrecognized dark-memory triggers {triggers} for {dfact.fact_id}")

                    p_ref = locate_subject_last_token(tok_B, ref_prompt, dfact.subj, char_span=ref_span)
                    ids_ref = list(tok_B(ref_prompt, add_special_tokens=True)["input_ids"])
                    cap_dm.clear()
                    cap_dm.set_positions([p_ref])
                    try:
                        recipient(input_ids=torch.tensor([ids_ref], dtype=torch.long, device=device), use_cache=False)
                    except TypeError:
                        recipient(torch.tensor([ids_ref], dtype=torch.long, device=device))
                    ref_icl_acts = {l: v[0].clone() for l, v in cap_dm.dense_acts.items()}
                    ref_icl_moe = {l: {kr: vr[0].clone() for kr, vr in rd.items()} for l, rd in cap_dm.moe_router.items()}

                    dir_prompt, dir_span = dfact.get_prompt_and_span("T0")
                    p_dir = locate_subject_last_token(tok_B, dir_prompt, dfact.subj, char_span=dir_span)
                    ids_dir = list(tok_B(dir_prompt, add_special_tokens=True)["input_ids"])
                    cap_dm.clear()
                    cap_dm.set_positions([p_dir])
                    try:
                        recipient(input_ids=torch.tensor([ids_dir], dtype=torch.long, device=device), use_cache=False)
                    except TypeError:
                        recipient(torch.tensor([ids_dir], dtype=torch.long, device=device))
                    dir_acts = {l: v[0].clone() for l, v in cap_dm.dense_acts.items()}
                    dir_moe = {l: {kr: vr[0].clone() for kr, vr in rd.items()} for l, rd in cap_dm.moe_router.items()}

                    cur = torch.tensor([ids_dir], dtype=torch.long, device=device)
                    gen_ids = []
                    rot_acts: dict[int, torch.Tensor] = {}
                    rot_moe: dict[int, dict[str, torch.Tensor]] = {}
                    with ResidualKeySwapHook(
                        adapter_B, layer_idx=l_b_star, z_hat_B=z_hat_d, positions=[p_dir], site="layer_output", kv_cache_safe=False
                    ):
                        for step in range(MAX_NEW_TOKENS_SPEC):
                            if step == 0:
                                cap_dm.clear()
                                cap_dm.set_positions([p_dir])
                            try:
                                out = recipient(input_ids=cur, use_cache=False)
                            except TypeError:
                                out = recipient(cur)
                            logits = out.logits if hasattr(out, "logits") else out[0]
                            nt = int(logits[0, -1].float().argmax().item())
                            if step == 0:
                                rot_acts = {l: v[0].clone() for l, v in cap_dm.dense_acts.items()}
                                rot_moe = {l: {kr: vr[0].clone() for kr, vr in rd.items()} for l, rd in cap_dm.moe_router.items()}
                            gen_ids.append(nt)
                            cur = torch.cat([cur, torch.tensor([[nt]], dtype=torch.long, device=device)], dim=-1)
                    dark_y_unlock[di] = 1 if grade_multi_match(tok_B.decode(gen_ids, skip_special_tokens=True), dfact.possible_answers) else 0

                    with ResidualKeySwapHook(
                        adapter_B, layer_idx=l_b_star, z_hat_B=z_shuf_d, positions=[p_dir], site="layer_output", kv_cache_safe=False
                    ):
                        cap_dm.clear()
                        cap_dm.set_positions([p_dir])
                        try:
                            recipient(input_ids=torch.tensor([ids_dir], dtype=torch.long, device=device), use_cache=False)
                        except TypeError:
                            recipient(torch.tensor([ids_dir], dtype=torch.long, device=device))
                        shuf_acts = {l: v[0].clone() for l, v in cap_dm.dense_acts.items()}
                        shuf_moe = {l: {kr: vr[0].clone() for kr, vr in rd.items()} for l, rd in cap_dm.moe_router.items()}

                    if not adapter_B.is_moe:
                        c_r, w_r, c_d, c_s = [], [], [], []
                        for l in post_layers:
                            if l in rot_acts and l in ref_icl_acts:
                                mu_s = rel_mean_subj.get((dfact.relation, l), torch.zeros_like(ref_icl_acts[l]))
                                u_icl = ref_icl_acts[l] - mu_s
                                u_rot = rot_acts[l] - mu_s
                                u_dir = dir_acts[l] - mu_s
                                u_shf = shuf_acts[l] - mu_s
                                c_r.append(compute_centered_cosine(u_rot, u_icl))
                                w_r.append(compute_wao(u_rot, u_icl))
                                c_d.append(compute_centered_cosine(u_dir, u_icl))
                                c_s.append(compute_centered_cosine(u_shf, u_icl))
                        dark_cos_rot_icl[di] = float(np.mean(c_r)) if c_r else 0.0
                        dark_wao_rot_icl[di] = float(np.mean(w_r)) if w_r else 0.0
                        dark_cos_dir_icl[di] = float(np.mean(c_d)) if c_d else 0.0
                        dark_cos_shuf_icl[di] = float(np.mean(c_s)) if c_s else 0.0
                    else:
                        j_r, j_d, j_s = [], [], []
                        for l in post_layers:
                            if l in rot_moe and l in ref_icl_moe:
                                j_r.append(compute_moe_layer_overlap(rot_moe[l], ref_icl_moe[l], None, None)["moe_j_exp"])
                                j_d.append(compute_moe_layer_overlap(dir_moe[l], ref_icl_moe[l], None, None)["moe_j_exp"])
                                j_s.append(compute_moe_layer_overlap(shuf_moe[l], ref_icl_moe[l], None, None)["moe_j_exp"])
                        dark_cos_rot_icl[di] = float(np.mean(j_r)) if j_r else 0.0
                        dark_wao_rot_icl[di] = dark_cos_rot_icl[di]
                        dark_cos_dir_icl[di] = float(np.mean(j_d)) if j_d else 0.0
                        dark_cos_shuf_icl[di] = float(np.mean(j_s)) if j_s else 0.0

    dark_clusters = [f.obj_id for f in dark_eval]
    dark_strata = [f.relation for f in dark_eval]
    e13_dark_raw = (
        run_nested_logistic_delong(
            dark_y_unlock,
            (
                {"d_res": dark_d_res, "cos_icl": dark_cos_rot_icl}
                if adapter_B.is_moe
                else {"d_res": dark_d_res, "cos_icl": dark_cos_rot_icl, "wao_icl": dark_wao_rot_icl}
            ),
            m0_names=["d_res"],
            m1_extra_names=["cos_icl"] if adapter_B.is_moe else ["cos_icl", "wao_icl"],
            relations=dark_strata,
            clusters=dark_clusters,
            n_boot=n_boot,
            seed_tag="e13_dark_mem",
        )
        if n_dark >= 4
        else {"status": "too_few_dark_mem", "n": n_dark, "delong_p_value": 1.0, "lr_p_value": 1.0}
    )
    e13_dark_raw.pop("oof_M0", None)
    e13_dark_raw.pop("oof_M1", None)

    e13_summary = {
        "test_both_known": e13_known_raw,
        "test_both_known_with_tans": e13_known_with_tans,
        "test_dark_mem": {
            "n_dark_mem_total": len(dark_eval_all),
            "n_dark_mem_with_unlocked_prompt": n_dark,
            "n_dark_mem_cand_rank_only_excluded": n_dark_cand_rank_only,
            "unlocked_prompt_available": n_dark > 0,
            "unlock_rate": float(dark_y_unlock.mean()) if n_dark else 0.0,
            "mean_align_rot_vs_icl": float(dark_cos_rot_icl.mean()) if n_dark else 0.0,
            "mean_align_direct_vs_icl": float(dark_cos_dir_icl.mean()) if n_dark else 0.0,
            "mean_align_shuffled_vs_icl": float(dark_cos_shuf_icl.mean()) if n_dark else 0.0,
            "nested_logistic": e13_dark_raw,
        },
    }

    # ------------------------------------------------------------------
    # E1.4: Causal Sufficiency Rescue on Failed Swaps (EXACT Q_{2Pi} Seed Parity!)
    # ------------------------------------------------------------------
    e14_summary: dict[str, Any] = {}
    e14_npz: dict[str, np.ndarray] = {}

    if adapter_B.is_moe:
        e14_summary = {"applicable": False, "reason": "moe_recipient_dense_restore_only"}
    else:
        failed_indices = [
            pi
            for pi in range(n_pairs)
            if (y_multi_by_cond["self_swap"][pi] == 1) and (y_multi_by_cond["rot_donor_key"][pi] == 0)
        ]
        synthetic_rescue_fallback = False
        if not failed_indices and is_syn:
            synthetic_rescue_fallback = True
            failed_indices = list(range(min(6, n_pairs)))
        failed_indices = failed_indices[: int(args.max_rescue_facts)]

        d_act_b = adapter_B.get_layer(rescue_layers[0]).d_act
        k_grid = [k for k in (16, 64, 256) if k <= d_act_b]
        if not k_grid:
            k_grid = [max(1, d_act_b // 4), max(1, d_act_b // 2)]
        if is_syn:
            k_grid = [min(8, d_act_b), min(24, d_act_b)]

        restore_modes = ("restore_native_k", "restore_rot_q2pi_k", "restore_random_k", "restore_no_key_k")
        e14_by_k: dict[str, Any] = {}

        if failed_indices:
            # EXACT SAME seed (E14_Q2PI_SEED) used here AND passed to RecipientNeuronRestoreHook!
            q2pi_by_l = {
                l: make_q2pi_transform(layer_idx=l, d_act=adapter_B.get_layer(l).d_act, seed=E14_Q2PI_SEED)
                for l in rescue_layers
            }
            wdown_by_l = {
                l: adapter_B.get_layer(l).dense_mlp.down_proj.weight.detach().float().cpu()  # type: ignore[union-attr]
                for l in rescue_layers
            }

            for k_val in k_grid:
                outcomes_k: dict[str, np.ndarray] = {m: np.zeros(len(failed_indices), dtype=np.int8) for m in restore_modes}
                max_energy_rel_err = 0.0
                rot_attr_recovery_fracs: list[float] = []

                for fi_pos, pi in enumerate(failed_indices):
                    host_f, target_f = test_pairs[pi]
                    prompt, span = host_f.get_prompt_and_span("T0")
                    p_subj = locate_subject_last_token(tok_B, prompt, host_f.subj, char_span=span)
                    ids = list(tok_B(prompt, add_special_tokens=True)["input_ids"])
                    z_hat_vec = z_by_cond["rot_donor_key"][pi]

                    tgt_acts_l = {l: ref_dense_subj[target_f.fact_id][l] for l in rescue_layers}
                    swp_acts_l = swap_acts_for_rescue[pi]
                    nat_idx_l: dict[int, torch.Tensor] = {}
                    rot_idx_l: dict[int, torch.Tensor] = {}

                    for l in rescue_layers:
                        deficit = tgt_acts_l[l] - swp_acts_l[l]  # [d_act]
                        g_l = target_grad_by_id[target_f.fact_id][l]  # [d_B]
                        u_l = g_l @ wdown_by_l[l]  # [d_act]
                        delta_attr = deficit * u_l
                        nat_idx_l[l] = torch.topk(delta_attr, k=min(k_val, delta_attr.numel()), largest=True).indices

                        q_def = q2pi_by_l[l].forward(deficit.unsqueeze(0))[0]
                        q_u = q2pi_by_l[l].forward(u_l.unsqueeze(0))[0]
                        q_attr = q_def * q_u
                        r_idx = torch.topk(q_attr, k=min(k_val, q_attr.numel()), largest=True).indices
                        rot_idx_l[l] = r_idx

                        # Verify matched-basis Q_{2Pi} top-k recovers strictly positive linear attribution!
                        q_masked = torch.zeros_like(q_def)
                        q_masked[r_idx] = q_def[r_idx]
                        delta_rot_rec = q2pi_by_l[l].inverse(q_masked.unsqueeze(0))[0]
                        rec_attr = float(torch.dot(delta_rot_rec, u_l).item())
                        pos_tot = float(q_attr.clamp_min(0.0).sum().item())
                        if pos_tot > 1e-8:
                            rot_attr_recovery_fracs.append(rec_attr / pos_tot)

                    res_nat = _eval_single_rescue_forward(
                        adapter_B,
                        tok_B,
                        ids,
                        prompt,
                        p_subj,
                        target_f,
                        z_hat_vec,
                        l_b_star,
                        rescue_layers,
                        tgt_acts_l,
                        nat_idx_l,
                        rot_idx_l,
                        mode="restore_native_k",
                        k=k_val,
                        q2pi_seed=E14_Q2PI_SEED,
                        target_energy_by_layer=None,
                        device=device,
                    )
                    outcomes_k["restore_native_k"][fi_pos] = 1 if res_nat["acc_multi"] else 0
                    ref_energies = res_nat["recorded_energy_by_layer"]

                    for ctrl_mode in ("restore_rot_q2pi_k", "restore_random_k", "restore_no_key_k"):
                        res_c = _eval_single_rescue_forward(
                            adapter_B,
                            tok_B,
                            ids,
                            prompt,
                            p_subj,
                            target_f,
                            z_hat_vec,
                            l_b_star,
                            rescue_layers,
                            tgt_acts_l,
                            nat_idx_l,
                            rot_idx_l,
                            mode=ctrl_mode,
                            k=k_val,
                            q2pi_seed=E14_Q2PI_SEED,
                            target_energy_by_layer=ref_energies if ctrl_mode != "restore_no_key_k" else None,
                            device=device,
                        )
                        outcomes_k[ctrl_mode][fi_pos] = 1 if res_c["acc_multi"] else 0
                        if ctrl_mode in ("restore_rot_q2pi_k", "restore_random_k"):
                            for l, e_ref in ref_energies.items():
                                e_got = res_c["recorded_energy_by_layer"].get(l)
                                if e_got is not None and float(e_ref.mean().item()) > 1e-8:
                                    rel_e = abs(float(e_got.mean().item()) - float(e_ref.mean().item())) / float(e_ref.mean().item())
                                    max_energy_rel_err = max(max_energy_rel_err, rel_e)

                        if fi_pos < 8:
                            phase1_samples.append(
                                {
                                    "experiment": "E1.4",
                                    "k": k_val,
                                    "mode": ctrl_mode,
                                    "target_fact_id": target_f.fact_id,
                                    "gold_obj": target_f.obj,
                                    "generated_text": res_c["generated_text"],
                                    "acc_multi": res_c["acc_multi"],
                                }
                            )

                # Hard runtime gate checks on E1.4 energy matching & Q_{2Pi} basis consistency!
                if max_energy_rel_err >= 1e-3:
                    raise AssertionError(
                        f"E1.4 energy matching gate failed at k={k_val}: max_energy_match_rel_err={max_energy_rel_err:.3e} >= 1e-3"
                    )
                mean_rot_attr_rec = float(np.mean(rot_attr_recovery_fracs)) if rot_attr_recovery_fracs else 0.0
                if rot_attr_recovery_fracs and mean_rot_attr_rec <= 0.0:
                    raise AssertionError(
                        f"E1.4 matched-basis Q_2Pi attribution recovery was non-positive ({mean_rot_attr_rec:.4f}); "
                        "check Q_2Pi seed parity!"
                    )

                f_clusters = [test_pairs[pi][1].obj_id for pi in failed_indices]
                f_strata = [test_pairs[pi][1].relation for pi in failed_indices]
                comparisons: dict[str, Any] = {}
                for ctrl_mode in ("restore_rot_q2pi_k", "restore_random_k", "restore_no_key_k"):
                    comparisons[f"native_vs_{ctrl_mode}"] = {
                        "mcnemar": mcnemar_exact(outcomes_k["restore_native_k"], outcomes_k[ctrl_mode]),
                        "cluster_bootstrap": (
                            paired_bootstrap_ci(
                                outcomes_k["restore_native_k"],
                                outcomes_k[ctrl_mode],
                                n_boot=n_boot,
                                seed=("e14_ci", k_val, ctrl_mode),
                                clusters=f_clusters,
                                strata=f_strata,
                            )
                            if len(failed_indices) >= 2
                            else None
                        ),
                    }

                e14_by_k[str(k_val)] = {
                    "n_failed_swaps": len(failed_indices),
                    "rescue_layers": rescue_layers,
                    "q2pi_seed": E14_Q2PI_SEED,
                    "max_energy_match_rel_err": max_energy_rel_err,
                    "mean_rot_q2pi_positive_attr_recovery_frac": mean_rot_attr_rec,
                    "acc_multi_by_mode": {m: float(outcomes_k[m].mean()) for m in restore_modes},
                    "comparisons": comparisons,
                }
                for m in restore_modes:
                    e14_npz[f"e14_k{k_val}_{m}"] = outcomes_k[m]

        e14_summary = {
            "applicable": True,
            "n_failed_swaps": len(failed_indices),
            "synthetic_rescue_fallback": synthetic_rescue_fallback,
            "rescue_layers": rescue_layers,
            "k_grid": k_grid,
            "by_k": e14_by_k,
        }

    # ------------------------------------------------------------------
    # E1.5: Cross-Model W_down Dictionary Alignment (Symmetric Active Energy + Post-Norm)
    # ------------------------------------------------------------------
    w_down_A_map: dict[int, torch.Tensor] = donor_wdown.get("W_down", {})
    post_norm_A_map: dict[int, torch.Tensor] = donor_wdown.get("post_ffn_norm_weight", {})
    active_energy_A_map: dict[int, torch.Tensor] = donor_wdown.get("active_write_energy", {})

    if l_a_star in w_down_A_map:
        z_a_fit_e15 = donor_acts[f"h_out_subj_L{l_a_star}"][fit_fact_indices] if fit_fact_indices is not None else None
        z_b_fit_e15 = recip_acts[f"h_out_subj_L{l_b_star}"][fit_fact_indices] if fit_fact_indices is not None else None
        e15_summary = run_e15_wdown_alignment(
            w_down_A_map[l_a_star],
            adapter_B,
            l_A=l_a_star,
            l_B=l_b_star,
            map_pk=map_pk,
            donor_post_ffn_norm=post_norm_A_map.get(l_a_star),
            donor_active_energy=active_energy_A_map.get(l_a_star),
            recip_active_energy=recip_lB_active_energy,
            z_a_fit=z_a_fit_e15,
            z_b_fit=z_b_fit_e15,
            top_n_hungarian=512,
            n_boot=n_boot,
        )
    else:
        e15_summary = {"status": "missing_donor_wdown", "l_A": l_a_star}

    # ------------------------------------------------------------------
    # E1.6: 2 x 2 x 2 Factorial Disaggregation (Cluster-Bootstrapped 3-Way Test!)
    # ------------------------------------------------------------------
    e16_summary, e16_npz, e16_samples = run_e16_factorial_disaggregation(
        recipient,
        tok_B,
        test_pairs,
        fact_idx_map,
        donor_acts,
        recip_acts,
        align_maps,
        batch_size=args.batch_size,
        device=device,
        n_boot=n_boot,
    )
    phase1_samples.extend(e16_samples)

    # ------------------------------------------------------------------
    # Family-wise Holm-Bonferroni Correction (SPEC §5.2: Family F1 & Family F2)
    # ------------------------------------------------------------------
    f1_named_pvals: list[tuple[str, float]] = [
        ("E1.3_known_delong_M1_vs_M0", float(e13_known_raw.get("delong_p_value", 1.0))),
        ("E1.3_dark_delong_M1_vs_M0", float(e13_dark_raw.get("delong_p_value", 1.0))),
    ]
    if e15_summary.get("status") == "ok":
        f1_named_pvals.append(
            ("E1.5_wdown_max_cos_vs_Q2Pi", float(e15_summary["delta_max_cos_vs_q2pi"]["p_value"]))
        )
        f1_named_pvals.append(
            ("E1.5_wdown_hungarian_vs_Q2Pi", float(e15_summary["delta_hungarian_vs_q2pi"]["p_value"]))
        )
    if e14_summary.get("applicable") and e14_summary.get("by_k"):
        k_primary = "64" if "64" in e14_summary["by_k"] else sorted(e14_summary["by_k"].keys())[0]
        comps = e14_summary["by_k"][k_primary]["comparisons"]
        for ctrl_mode in ("restore_rot_q2pi_k", "restore_random_k", "restore_no_key_k"):
            f1_named_pvals.append(
                (f"E1.4_k{k_primary}_native_vs_{ctrl_mode}", float(comps[f"native_vs_{ctrl_mode}"]["mcnemar"]["p_value"]))
            )

    f1_holm = holm_bonferroni([p for _, p in f1_named_pvals], alpha=0.05)
    f1_table = [
        {
            "test": name,
            "raw_p": raw_p,
            "holm_adj_p": f1_holm["adj_pvals"][i],
            "rejected_fwer05": f1_holm["rejected"][i],
        }
        for i, (name, raw_p) in enumerate(f1_named_pvals)
    ]

    f2_p = float(e16_summary["three_way_interaction"].get("p_value", 1.0))
    f2_holm = holm_bonferroni([f2_p], alpha=0.05)

    # ------------------------------------------------------------------
    # Atomic Artifact Saves
    # ------------------------------------------------------------------
    atomic_write_jsonl(samples_dir / "phase1_samples.jsonl", phase1_samples)

    per_fact_payload: dict[str, Any] = {
        "pair_host_ids": np.array([h.fact_id for h, _ in test_pairs]),
        "pair_target_ids": np.array([t.fact_id for _, t in test_pairs]),
        "pair_relations": np.array([t.relation for _, t in test_pairs]),
        "pair_relation_types": np.array([t.relation_type for _, t in test_pairs]),
        "pair_d_res": d_res_pairs,
        "oof_known_M0": oof_known_m0,
        "oof_known_M1": oof_known_m1,
        "dark_y_unlock": dark_y_unlock,
        "dark_d_res": dark_d_res,
        "dark_cos_rot_icl": dark_cos_rot_icl,
        "dark_wao_rot_icl": dark_wao_rot_icl,
        **e14_npz,
        **e16_npz,
    }
    for cname in cond_names:
        per_fact_payload[f"y_multi_{cname}"] = y_multi_by_cond[cname]
        per_fact_payload[f"y_top1_{cname}"] = y_top1_by_cond[cname]
        if not adapter_B.is_moe:
            for mk in metric_keys_dense:
                per_fact_payload[f"e11_{cname}_{mk}"] = e11_arrays[cname][mk]
        else:
            for mk in metric_keys_moe:
                per_fact_payload[f"e12_{cname}_{mk}"] = e12_arrays[cname][mk]

    atomic_save_npz(out_dir / "phase1_per_fact.npz", per_fact_payload, compressed=True)

    summary: dict[str, Any] = {
        "schema_version": "keygraft_phase1_v1",
        "phase0_dir": str(phase0_dir),
        "donor": str(p0_summary["donor"]),
        "recipient": recip_name,
        "recipient_arch": adapter_B.arch,
        "recipient_is_moe": bool(adapter_B.is_moe),
        "dryrun_synthetic": is_syn,
        "max_new_tokens": MAX_NEW_TOKENS_SPEC,
        "device": str(device),
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "best_l_A": l_a_star,
        "best_l_B": l_b_star,
        "post_layers": post_layers,
        "rescue_layers": rescue_layers,
        "E1_1_neuron_alignment": e11_summary,
        "E1_2_moe_router_anatomy": e12_summary,
        "E1_3_nested_predictive_auroc": e13_summary,
        "E1_4_causal_rescue": e14_summary,
        "E1_5_wdown_alignment": e15_summary,
        "E1_6_factorial_2x2x2": e16_summary,
        "holm_bonferroni": {
            "family_F1": f1_table,
            "family_F2_three_way": {
                "raw_p": f2_p,
                "holm_adj_p": f2_holm["adj_pvals"][0],
                "rejected_fwer05": f2_holm["rejected"][0],
            },
        },
    }
    atomic_write_json(out_dir / "phase1_summary.json", _sanitize_for_strict_json(summary))

    free_model_vram(recipient)
    del adapter_B
    del recipient
    gc.collect()

    is_moe_rec = bool(summary["recipient_is_moe"])
    if not is_moe_rec:
        metric_msg = (
            f"E1.1 cos={e11_summary['conditions']['rot_donor_key']['cos_subj']:.3f} "
            f"wao={e11_summary['conditions']['rot_donor_key']['wao_subj']:.3f}"
        )
    else:
        metric_msg = (
            f"E1.2 j_exp={e12_summary['conditions']['rot_donor_key']['moe_j_exp']:.3f} "
            f"within_wao={e12_summary['conditions']['rot_donor_key']['moe_within_wao']}"
        )
    print(
        f"[Phase 1] DONE in {summary['elapsed_sec']:.1f}s | recipient={recip_name} (moe={is_moe_rec}) "
        f"| post_layers={post_layers} | {metric_msg} "
        f"| E1.5 hungarian={e15_summary.get('R_Wdown_A', {}).get('hungarian_mean_cos_topN', float('nan')):.3f}"
    )
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    run_phase1(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
