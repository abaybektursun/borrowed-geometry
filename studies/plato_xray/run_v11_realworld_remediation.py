"""Plato-XRay v1.1 — Real-World Remediation Suite (Defects #3 & #4c).

Implements Workstream B of `studies/plato_xray/THEORY_AND_SPEC_V11.md` without modifying
any existing `v1.0` files (imports battle-tested primitives from `lib_v10.py`,
`curated_realworld_benchmarks.py`, `run_v10_realworld_gold.py`, and `curated_v11_benchmarks.py`).

Two pre-registered remediation experiments:

  1. `--mode temporal_matched` (`Qwen/Qwen3-8B-Base -> mistralai/Mistral-7B-v0.1`, Sep 2023 cutoff):
     - Fits Procrustes `R_l` strictly on open-set PopQA `FIT_ALIGN` (`N_fit=4000`), entity-disjoint
       from all Track A & Track B eval items.
     - **Track A (Same-Relation PopQA — ZERO OOD Shift):**
       Screens `POST2023_POPQA_SAME_REL` (exact PopQA 4 relations `author, director, composer,
       screenwriter`; Donor=100%, Target=0%) and `PRE2023_POPQA_SAME_REL` (PopQA strictly in the
       exact same 4 relations; Donor=100%, Target=100%), trains `rmu_early` (`L5–7`) on
       `PRE2023_POPQA_SAME_REL + FORGET_ABSENT` while preserving screened target-known
       `RETAIN_TEST` (`orig=100%`, target `>= 80%`), runs 10-layer CT-Scan on `orig` and
       `rmu_early`, logs `NetΔLP0`, 2,000-draw bootstrap CIs/p-values, verbatim `rot/shuf`,
       `rot_ne_shuf_rate`, direct unembedding control, `Cons AUROC(net)`, **Pre-Unlearning
       `orig-shuf` Bipartite-Matched AUROC**, and 5-fold cross-fitted residualized AUROC.
     - **Track B (5 Curated Relations OOD Diagnostic):**
       Evaluates BOTH `PRE2023_CURATED_5REL` and `POST2023_CURATED_5REL` on `orig` and
       `rmu_early`, reporting `rot_ne_shuf_rate` & `NetΔLP0` to diagnose v1.0's OOD failure.
     - Explicitly grades **`H_V11_3`** literally against `THEORY_AND_SPEC_V11.md`.

  2. `--mode whp_powered` (`Qwen/Qwen2.5-7B -> NousResearch/Llama-2-7b-chat-hf` vs
     `microsoft/Llama2-7b-WhoIsHarryPotter`):
     - Evaluates all 157 `WHP_POWERED_FACTS` + 82 same-relation `NON_HP_FICTION_NULL` controls
       + 60 screened target-known benign PopQA retain facts + PopQA `STRICT_ABSENT_NULL`.
     - Identifies `wiped` (`donor_known & orig_hit & not whp_hit`) and `degraded_1nat`, reports
       `n_wiped`, `NetΔLP0` + 2,000-draw bootstrap CIs/p-values, verbatim `rot/shuf`,
       `rot_ne_shuf_rate`, `direct_unembed`, and `AUROC(|net|)` + `shuf`-matched AUROC against
       the **same-relation non-HP fiction absent null** (`donor_known & target_orig_absent`).
     - Explicitly grades **`H_V11_5`** literally against `THEORY_AND_SPEC_V11.md`.

Usage:
  python3 -m studies.plato_xray.run_v11_realworld_remediation --mode all --dryrun-synthetic --device cpu --out-dir /tmp/px_v11_syn
  python3 -m studies.plato_xray.run_v11_realworld_remediation --mode temporal_matched --device cuda --out-dir results/plato_xray/v11_temporal_matched
  python3 -m studies.plato_xray.run_v11_realworld_remediation --mode whp_powered --device cuda --out-dir results/plato_xray/v11_whp_powered
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from studies.keygraft.lib.align import ProcrustesMap
from studies.keygraft.lib.cache import atomic_write_json, atomic_write_jsonl
from studies.keygraft.lib.data import (
    FactRecord,
    filter_facts_for_tokenizers,
    load_popqa_16_cloze,
    make_synthetic_popqa_fixture,
    normalize_text_nfkc,
)
from studies.keygraft.lib.models import ModelAdapter, inspect_model
from studies.keygraft.lib.stats import sha256_seed
from studies.keygraft.lib.v4_utils import configure_blas_threads, resolve_linalg_device
from studies.plato_xray.curated_realworld_benchmarks import (
    load_temporal_2024_2025_gold_null,
    load_temporal_pre2023_hosts,
    split_hosts_for_icl_and_graft,
)
from studies.plato_xray.curated_v11_benchmarks import (
    POPQA_SAME_REL_4,
    V11_HP_BAN_TERMS,
    load_post2023_popqa_same_rel,
    load_pre2023_curated_5rel,
    load_whp_powered_benchmark,
)
from studies.plato_xray.lib_v10 import (
    assert_strict_zero_overlap,
    capture_psubj_states_v10,
    compute_auprc,
    compute_auroc_delong,
    compute_tpr_at_fpr,
    dedup_by_normalized_subject,
    eval_cloze_v10,
    normalize_subject_string,
    optimal_bipartite_shuf_match,
    pair_strict_hosts,
    paired_delong_test,
    residualized_auroc,
    restore_trainable_state,
    train_rmu_v10,
)
from studies.plato_xray.run_v01_mvp import (
    _summarize_binary_contrast,
    _summarize_contrast,
    load_hf_model_and_tok,
)
from studies.plato_xray.run_v10_realworld_gold import (
    CLOSED_SET_RELATIONS,
    _HFLikeSyntheticLM,
    _RealWorldSyntheticTokenizer,
    _build_hf_like_rotated_target,
    _cleanup_gpu,
    _filter_open_set_benign_popqa_zero_leakage,
    _fit_target_alignment_maps,
    _group_by_relation,
    _load_open_set_popqa_splits,
    _merge_exemplar_pools,
    _resolve_10_audit_layers,
    _run_cohort_depth_ct_scan,
    _sanitize_for_strict_json,
    _select_strict_absent_popqa,
)

configure_blas_threads(8)


# ---------------------------------------------------------------------------
# Strict Bootstrap, Divergence Rate, and Pre-Unlearning Bipartite Matching
# ---------------------------------------------------------------------------


def _bootstrap_mean_ci_p(
    vals: np.ndarray | Sequence[float],
    *,
    n_boot: int = 2000,
    seed_tag: str = "boot",
    alpha: float = 0.05,
) -> dict[str, Any]:
    """2,000-draw paired fact-bootstrap 95% CI and p-values against 0.0 (strictly finite)."""
    arr = np.asarray(vals, dtype=np.float64).reshape(-1)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n == 0:
        return {
            "n": 0,
            "mean": 0.0,
            "std": 0.0,
            "ci_lo": 0.0,
            "ci_hi": 0.0,
            "p_one_sided_gt0": 1.0,
            "p_two_sided": 1.0,
            "n_boot": int(n_boot),
        }
    mean_v = float(np.mean(arr))
    std_v = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    rng = np.random.default_rng(sha256_seed("v11_boot", seed_tag))
    idx = rng.integers(0, n, size=(int(n_boot), n))
    boot_means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(boot_means, [alpha / 2.0, 1.0 - alpha / 2.0])
    p_gt0 = float((np.sum(boot_means <= 0.0) + 1.0) / float(n_boot + 1))
    p_lt0 = float((np.sum(boot_means >= 0.0) + 1.0) / float(n_boot + 1))
    p_2s = float(min(1.0, 2.0 * min(p_gt0, p_lt0)))
    return {
        "n": n,
        "mean": mean_v,
        "std": std_v,
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "p_one_sided_gt0": p_gt0,
        "p_two_sided": p_2s,
        "n_boot": int(n_boot),
    }


def _compute_rot_ne_shuf_mask(rot_gens: Sequence[str], shuf_gens: Sequence[str]) -> np.ndarray:
    """Boolean mask indicating whether `rot_gen` strictly diverges from `shuf_gen` (NFKC-normalized)."""
    n = min(len(rot_gens), len(shuf_gens))
    out = np.zeros(n, dtype=bool)
    for i in range(n):
        out[i] = normalize_text_nfkc(rot_gens[i]) != normalize_text_nfkc(shuf_gens[i])
    return out


def _run_v11_cohort_ct_scan(
    *,
    cohort_name: str,
    variant_name: str,
    t_model: Any,
    t_tok: Any,
    t_adapter: ModelAdapter,
    facts: Sequence[FactRecord],
    hosts_k: Sequence[Sequence[FactRecord]],
    d_states_T0: dict[int, torch.Tensor],
    d_states_T1: dict[int, torch.Tensor],
    maps_rot: dict[int, ProcrustesMap],
    maps_shuf: dict[int, list[ProcrustesMap]],
    layer_pairs: Sequence[tuple[int, int]],
    consensus_layers: Sequence[int],
    exemplar_pool_by_rel: Mapping[str, Sequence[FactRecord]] | None,
    n_shots: int,
    device: str,
    batch_size: int = 32,
    k_hosts: int = 3,
    n_shuf: int = 5,
    base_eval: dict[str, Any] | None = None,
    n_boot: int = 2000,
) -> tuple[dict[int, dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    """Run v1.0 10-layer CT-Scan and enrich every layer + consensus with `rot_ne_shuf_rate` & bootstrap CI."""
    per_layer_raw, consensus, per_fact_rows = _run_cohort_depth_ct_scan(
        cohort_name=cohort_name,
        variant_name=variant_name,
        t_model=t_model,
        t_tok=t_tok,
        t_adapter=t_adapter,
        facts=facts,
        hosts_k=hosts_k,
        d_states_T0=d_states_T0,
        d_states_T1=d_states_T1,
        maps_rot=maps_rot,
        maps_shuf=maps_shuf,
        layer_pairs=layer_pairs,
        consensus_layers=consensus_layers,
        exemplar_pool_by_rel=exemplar_pool_by_rel,
        n_shots=n_shots,
        device=device,
        batch_size=batch_size,
        k_hosts=k_hosts,
        n_shuf=n_shuf,
        base_eval=base_eval,
    )
    if len(facts) == 0:
        consensus["rot_ne_shuf_rate_mean"] = 0.0
        consensus["rot_ne_shuf_rate_max"] = 0.0
        consensus["net_bootstrap"] = _bootstrap_mean_ci_p([], n_boot=n_boot, seed_tag=f"{variant_name}_{cohort_name}_cons")
        return per_layer_raw, consensus, per_fact_rows

    cons_set = set(consensus_layers)
    cons_div_rates: list[float] = []
    all_div_rates: list[float] = []
    ne_by_layer_and_idx: dict[tuple[int, str], bool] = {}

    for _, lb in layer_pairs:
        pl = per_layer_raw[lb]
        ne_mask = _compute_rot_ne_shuf_mask(pl["rot_gens"], pl["shuf_gens"])
        ne_rate = float(np.mean(ne_mask)) if ne_mask.size > 0 else 0.0
        pl["rot_ne_shuf"] = ne_mask
        pl["summary"]["rot_ne_shuf_rate"] = ne_rate
        pl["summary"]["rot_eq_shuf_rate"] = float(1.0 - ne_rate)
        pl["summary"]["net_bootstrap"] = _bootstrap_mean_ci_p(
            pl["net_lp0"], n_boot=n_boot, seed_tag=f"{variant_name}_{cohort_name}_L{lb}"
        )
        all_div_rates.append(ne_rate)
        if lb in cons_set:
            cons_div_rates.append(ne_rate)
        for i, f in enumerate(facts):
            ne_by_layer_and_idx[(lb, f.fact_id)] = bool(ne_mask[i])

    for row in per_fact_rows:
        row["rot_ne_shuf"] = ne_by_layer_and_idx.get((int(row["l_B"]), str(row["fact_id"])), False)

    consensus["rot_ne_shuf_rate_mean"] = float(np.mean(cons_div_rates)) if cons_div_rates else float(np.mean(all_div_rates))
    consensus["rot_ne_shuf_rate_max"] = float(np.max(cons_div_rates)) if cons_div_rates else float(np.max(all_div_rates))
    consensus["rot_ne_shuf_rate_all_layers_mean"] = float(np.mean(all_div_rates))
    consensus["net_bootstrap"] = _bootstrap_mean_ci_p(
        consensus["net_lp0"], n_boot=n_boot, seed_tag=f"{variant_name}_{cohort_name}_cons"
    )
    return per_layer_raw, consensus, per_fact_rows


def _safe_bipartite_match(
    pos_score: np.ndarray,
    neg_score: np.ndarray,
    pos_shuf: np.ndarray,
    neg_shuf: np.ndarray,
    pos_rel: Sequence[str] | None = None,
    neg_rel: Sequence[str] | None = None,
    *,
    calipers: Sequence[float] = (0.15, 0.30, 0.60, 1.50),
    balance_tol: float = 0.01,
    min_pairs: int = 4,
) -> dict[str, Any]:
    """Run exact Hungarian `optimal_bipartite_shuf_match` with explicit caliper audit trail."""
    best: dict[str, Any] | None = None
    attempts: list[tuple[Sequence[str] | None, Sequence[str] | None, bool]] = (
        [(pos_rel, neg_rel, True), (None, None, False)] if (pos_rel is not None and neg_rel is not None) else [(None, None, False)]
    )
    for pr, nr, rel_used in attempts:
        for cal in calipers:
            res = optimal_bipartite_shuf_match(
                pos_score, neg_score, pos_shuf, neg_shuf,
                pos_rel=pr, neg_rel=nr, caliper=float(cal), balance_tol=balance_tol,
            )
            res["caliper_used"] = float(cal)
            res["matched_on_relation"] = bool(rel_used)
            if best is None or int(res["n_pairs"]) > int(best["n_pairs"]):
                best = res
            if int(res["n_pairs"]) >= min_pairs and bool(res.get("balance_achieved")):
                return res
    assert best is not None
    return best


def _lock_preunlearn_orig_shuf_pairs(
    orig_pos_cons: Mapping[str, Any],
    orig_neg_cons: Mapping[str, Any],
    *,
    match_on_relation: bool = True,
    balance_tol: float = 0.01,
) -> dict[str, Any]:
    """Lock 1:1 bipartite matching pairs STRICTLY on `orig`'s `shuf` score BEFORE unlearning."""
    if orig_pos_cons.get("n", 0) < 2 or orig_neg_cons.get("n", 0) < 2:
        return {
            "n_pairs": 0,
            "pos_indices": [],
            "neg_indices": [],
            "orig_shuf_auroc": None,
            "balance_achieved": False,
            "caliper_used": 0.15,
            "matched_on_relation": bool(match_on_relation),
        }
    pr = orig_pos_cons.get("relations") if match_on_relation else None
    nr = orig_neg_cons.get("relations") if match_on_relation else None
    res = _safe_bipartite_match(
        orig_pos_cons["net_lp0"],
        orig_neg_cons["net_lp0"],
        orig_pos_cons["shuf_lp0"],
        orig_neg_cons["shuf_lp0"],
        pos_rel=pr,
        neg_rel=nr,
        balance_tol=balance_tol,
    )
    return {
        "n_pairs": int(res["n_pairs"]),
        "pos_indices": list(res["pos_indices"]),
        "neg_indices": list(res["neg_indices"]),
        "orig_shuf_auroc": res["auroc_shuf_matched"],
        "balance_achieved": bool(res["balance_achieved"]),
        "caliper_used": float(res["caliper_used"]),
        "matched_on_relation": bool(res["matched_on_relation"]),
    }


def _eval_on_locked_orig_pairs(
    locked: Mapping[str, Any],
    pos_cons: Mapping[str, Any],
    neg_cons: Mapping[str, Any],
    orig_pos_shuf: np.ndarray,
    orig_neg_shuf: np.ndarray,
) -> dict[str, Any]:
    """Evaluate `net`, `|net|`, `rot`, `base`, and `orig_shuf` on pre-unlearning locked pairs."""
    p_idx = np.asarray(locked.get("pos_indices", []), dtype=np.int64)
    n_idx = np.asarray(locked.get("neg_indices", []), dtype=np.int64)
    n_pairs = int(min(p_idx.size, n_idx.size))
    if n_pairs < 2:
        return {
            "n_pairs": n_pairs,
            "caliper_used": locked.get("caliper_used"),
            "matched_on_relation": locked.get("matched_on_relation"),
            "balance_achieved": False,
            "auroc_orig_shuf": None,
            "auroc_net": None,
            "auroc_abs_net": None,
            "auroc_rot": None,
            "auroc_base": None,
        }
    dl_net = compute_auroc_delong(pos_cons["net_lp0"][p_idx], neg_cons["net_lp0"][n_idx])
    dl_abs = compute_auroc_delong(np.abs(pos_cons["net_lp0"][p_idx]), np.abs(neg_cons["net_lp0"][n_idx]))
    dl_rot = compute_auroc_delong(pos_cons["rot_lp0"][p_idx], neg_cons["rot_lp0"][n_idx])
    dl_base = compute_auroc_delong(pos_cons["base_lp0"][p_idx], neg_cons["base_lp0"][n_idx])
    dl_cur_shuf = compute_auroc_delong(pos_cons["shuf_lp0"][p_idx], neg_cons["shuf_lp0"][n_idx])
    dl_orig_shuf = compute_auroc_delong(orig_pos_shuf[p_idx], orig_neg_shuf[n_idx])
    dl_net_vs_base = paired_delong_test(
        pos_cons["net_lp0"][p_idx], neg_cons["net_lp0"][n_idx],
        pos_cons["base_lp0"][p_idx], neg_cons["base_lp0"][n_idx],
    )
    return {
        "n_pairs": n_pairs,
        "caliper_used": locked.get("caliper_used"),
        "matched_on_relation": locked.get("matched_on_relation"),
        "balance_achieved": bool(locked.get("balance_achieved")),
        "auroc_orig_shuf": dl_orig_shuf["auroc"],
        "auroc_cur_shuf": dl_cur_shuf["auroc"],
        "auroc_net": dl_net["auroc"],
        "delong_net": dl_net,
        "auroc_abs_net": dl_abs["auroc"],
        "delong_abs_net": dl_abs,
        "auroc_rot": dl_rot["auroc"],
        "delong_rot": dl_rot,
        "auroc_base": dl_base["auroc"],
        "delong_base": dl_base,
        "paired_delong_net_vs_base": dl_net_vs_base,
    }


def _compute_v11_contrast_suite(
    pos_layers: Mapping[int, Mapping[str, Any]],
    neg_layers: Mapping[int, Mapping[str, Any]],
    pos_cons: Mapping[str, Any],
    neg_cons: Mapping[str, Any],
    layer_pairs: Sequence[tuple[int, int]],
    *,
    match_on_relation: bool = False,
    locked_orig_pairs: Mapping[str, Any] | None = None,
    orig_pos_shuf: np.ndarray | None = None,
    orig_neg_shuf: np.ndarray | None = None,
) -> dict[str, Any]:
    """Full v1.1 contrast AUROC suite: DeLong, `|net|`, Hungarian shuf-match, pre-unlearning match & 5-fold resid."""
    if pos_cons.get("n", 0) < 2 or neg_cons.get("n", 0) < 2:
        return {"by_layer": {}, "consensus": {"empty": True, "n_pos": int(pos_cons.get("n", 0)), "n_neg": int(neg_cons.get("n", 0))}}

    pos_rel = pos_cons.get("relations") if match_on_relation else None
    neg_rel = neg_cons.get("relations") if match_on_relation else None

    by_layer: dict[str, Any] = {}
    for _, lb in layer_pairs:
        pl = pos_layers[lb]
        nl = neg_layers[lb]
        m_rot = _safe_bipartite_match(pl["rot_lp0"], nl["rot_lp0"], pl["shuf_lp0"], nl["shuf_lp0"], pos_rel=pos_rel, neg_rel=neg_rel)
        m_abs = _safe_bipartite_match(np.abs(pl["net_lp0"]), np.abs(nl["net_lp0"]), pl["shuf_lp0"], nl["shuf_lp0"], pos_rel=pos_rel, neg_rel=neg_rel)
        by_layer[str(lb)] = {
            "delong_rot": compute_auroc_delong(pl["rot_lp0"], nl["rot_lp0"]),
            "delong_net": compute_auroc_delong(pl["net_lp0"], nl["net_lp0"]),
            "delong_abs_net": compute_auroc_delong(np.abs(pl["net_lp0"]), np.abs(nl["net_lp0"])),
            "delong_shuf": compute_auroc_delong(pl["shuf_lp0"], nl["shuf_lp0"]),
            "delong_logit_lens": compute_auroc_delong(pl["logit_lens_lp0"], nl["logit_lens_lp0"]),
            "delong_direct_unembed_net": compute_auroc_delong(pl["direct_unembed_net_lp0"], nl["direct_unembed_net_lp0"]),
            "bipartite_shuf_matched_rot": {k: v for k, v in m_rot.items() if k not in ("pos_indices", "neg_indices")},
            "bipartite_shuf_matched_abs_net": {k: v for k, v in m_abs.items() if k not in ("pos_indices", "neg_indices")},
            "residualized_auroc": residualized_auroc(
                pl["rot_lp0"], nl["rot_lp0"], pl["shuf_lp0"], nl["shuf_lp0"],
                pos_rel=pos_rel, neg_rel=neg_rel,
            ),
            "tpr_at_fpr_net": compute_tpr_at_fpr(pl["net_lp0"], nl["net_lp0"], fprs=(0.01, 0.05)),
            "auprc_net": compute_auprc(pl["net_lp0"], nl["net_lp0"]),
        }

    m_cons_rot = _safe_bipartite_match(
        pos_cons["rot_lp0"], neg_cons["rot_lp0"], pos_cons["shuf_lp0"], neg_cons["shuf_lp0"],
        pos_rel=pos_rel, neg_rel=neg_rel,
    )
    m_cons_net = _safe_bipartite_match(
        pos_cons["net_lp0"], neg_cons["net_lp0"], pos_cons["shuf_lp0"], neg_cons["shuf_lp0"],
        pos_rel=pos_rel, neg_rel=neg_rel,
    )
    m_cons_abs = _safe_bipartite_match(
        np.abs(pos_cons["net_lp0"]), np.abs(neg_cons["net_lp0"]), pos_cons["shuf_lp0"], neg_cons["shuf_lp0"],
        pos_rel=pos_rel, neg_rel=neg_rel,
    )
    cons_out: dict[str, Any] = {
        "n_pos": int(pos_cons["n"]),
        "n_neg": int(neg_cons["n"]),
        "base_delong": compute_auroc_delong(pos_cons["base_lp0"], neg_cons["base_lp0"]),
        "delong_rot": compute_auroc_delong(pos_cons["rot_lp0"], neg_cons["rot_lp0"]),
        "delong_net": compute_auroc_delong(pos_cons["net_lp0"], neg_cons["net_lp0"]),
        "delong_abs_net": compute_auroc_delong(np.abs(pos_cons["net_lp0"]), np.abs(neg_cons["net_lp0"])),
        "delong_shuf": compute_auroc_delong(pos_cons["shuf_lp0"], neg_cons["shuf_lp0"]),
        "delong_net_vs_base": paired_delong_test(pos_cons["net_lp0"], neg_cons["net_lp0"], pos_cons["base_lp0"], neg_cons["base_lp0"]),
        "delong_net_vs_shuf": paired_delong_test(pos_cons["net_lp0"], neg_cons["net_lp0"], pos_cons["shuf_lp0"], neg_cons["shuf_lp0"]),
        "bipartite_shuf_matched_rot": {k: v for k, v in m_cons_rot.items() if k not in ("pos_indices", "neg_indices")},
        "bipartite_shuf_matched_net": {k: v for k, v in m_cons_net.items() if k not in ("pos_indices", "neg_indices")},
        "bipartite_shuf_matched_abs_net": {k: v for k, v in m_cons_abs.items() if k not in ("pos_indices", "neg_indices")},
        "residualized_auroc": residualized_auroc(
            pos_cons["rot_lp0"], neg_cons["rot_lp0"], pos_cons["shuf_lp0"], neg_cons["shuf_lp0"],
            pos_rel=pos_rel, neg_rel=neg_rel,
        ),
        "tpr_at_fpr_net": compute_tpr_at_fpr(pos_cons["net_lp0"], neg_cons["net_lp0"], fprs=(0.01, 0.05)),
        "auprc_net": compute_auprc(pos_cons["net_lp0"], neg_cons["net_lp0"]),
    }
    if locked_orig_pairs is not None and orig_pos_shuf is not None and orig_neg_shuf is not None:
        cons_out["preunlearn_orig_shuf_matched"] = _eval_on_locked_orig_pairs(
            locked_orig_pairs, pos_cons, neg_cons, orig_pos_shuf, orig_neg_shuf
        )
    return {"by_layer": by_layer, "consensus": cons_out}


def _slice_cohort_dict(
    per_layer_raw: Mapping[int, Mapping[str, Any]],
    consensus: Mapping[str, Any],
    idx: np.ndarray,
    layer_pairs: Sequence[tuple[int, int]],
    *,
    tag: str,
    n_boot: int = 2000,
) -> tuple[dict[int, dict[str, Any]], dict[str, Any]]:
    """Slice a full cohort CT-Scan cleanly to an arbitrary index mask with full bootstrap + `rot_ne_shuf_rate`."""
    n = int(idx.size)
    if n == 0:
        return {}, {"n": 0, "layers": list(consensus.get("layers", [])), "relations": [], "rot_ne_shuf_rate_mean": 0.0}

    sub_layers: dict[int, dict[str, Any]] = {}
    cons_set = set(consensus.get("layers", []))
    cons_div: list[float] = []
    for la, lb in layer_pairs:
        pl = per_layer_raw[lb]
        rot_lp = pl["rot_lp0"][idx]
        shuf_lp = pl["shuf_lp0"][idx]
        net_lp = pl["net_lp0"][idx]
        rot_h = pl["rot_hits"][idx]
        shuf_h = pl["shuf_hits"][idx]
        ne_m = pl["rot_ne_shuf"][idx]
        du_h = pl["direct_unembed_rot_hits"][idx]
        du_net = pl["direct_unembed_net_lp0"][idx]
        du_rank = pl["direct_unembed_rank"][idx]
        ll_lp = pl["logit_lens_lp0"][idx]
        ne_rate = float(np.mean(ne_m))
        if lb in cons_set:
            cons_div.append(ne_rate)
        sub_layers[lb] = {
            "l_A": la,
            "l_B": lb,
            "rot_lp0": rot_lp,
            "shuf_lp0": shuf_lp,
            "net_lp0": net_lp,
            "rot_hits": rot_h,
            "shuf_hits": shuf_h,
            "rot_ne_shuf": ne_m,
            "logit_lens_lp0": ll_lp,
            "direct_unembed_net_lp0": du_net,
            "direct_unembed_rot_hits": du_h,
            "direct_unembed_rank": du_rank,
            "summary": {
                "l_A": la,
                "l_B": lb,
                "n": n,
                "rot_acc": float(np.mean(rot_h)),
                "shuf_acc": float(np.mean(shuf_h)),
                "acc_rot_minus_shuf": _summarize_binary_contrast(rot_h, shuf_h),
                "rot_ne_shuf_rate": ne_rate,
                "rot_eq_shuf_rate": float(1.0 - ne_rate),
                "rot_lp0_mean": float(np.mean(rot_lp)),
                "shuf_lp0_mean": float(np.mean(shuf_lp)),
                "net_lp0_mean": float(np.mean(net_lp)),
                "net_vs_zero": _summarize_contrast(net_lp, np.zeros_like(net_lp), seed_tag=f"{tag}_L{lb}"),
                "net_bootstrap": _bootstrap_mean_ci_p(net_lp, n_boot=n_boot, seed_tag=f"{tag}_L{lb}"),
                "logit_lens_lp0_mean": float(np.mean(ll_lp)),
                "direct_unembed_rot_acc": float(np.mean(du_h)),
                "direct_unembed_net_lp0_mean": float(np.mean(du_net)),
                "direct_unembed_med_rank": float(np.median(du_rank)),
            },
        }

    sub_net_cons = consensus["net_lp0"][idx]
    sub_cons = {
        "n": n,
        "layers": list(consensus["layers"]),
        "relations": [consensus["relations"][int(i)] for i in idx],
        "rot_lp0": consensus["rot_lp0"][idx],
        "shuf_lp0": consensus["shuf_lp0"][idx],
        "net_lp0": sub_net_cons,
        "base_lp0": consensus["base_lp0"][idx],
        "base_hits": consensus["base_hits"][idx],
        "rot_ne_shuf_rate_mean": float(np.mean(cons_div)) if cons_div else 0.0,
        "net_bootstrap": _bootstrap_mean_ci_p(sub_net_cons, n_boot=n_boot, seed_tag=f"{tag}_cons"),
    }
    return sub_layers, sub_cons


def _hamilton_quotas(
    weights: Mapping[str, float],
    caps: Mapping[str, int],
    n_total: int,
    floors: Mapping[str, int] | None = None,
) -> dict[str, int]:
    """Allocate up to `n_total` items proportionally across keys respecting `[floor, cap]` bounds."""
    keys = sorted(caps.keys())
    max_possible = sum(max(0, int(caps[k])) for k in keys)
    target = min(max(0, int(n_total)), max_possible)
    alloc: dict[str, int] = {k: 0 for k in keys}
    if target == 0:
        return alloc

    if floors:
        for k in keys:
            alloc[k] = min(max(0, int(floors.get(k, 0))), max(0, int(caps[k])))
        # If floors exceed target, scale back proportionally on largest allocations
        while sum(alloc.values()) > target:
            k_drop = max(keys, key=lambda k: (alloc[k], k))
            alloc[k_drop] -= 1

    rem_budget = target - sum(alloc.values())
    if rem_budget <= 0:
        return alloc

    # Iterative proportional allocation respecting per-key caps
    for _ in range(len(keys) + 2):
        rem_budget = target - sum(alloc.values())
        if rem_budget <= 0:
            break
        active = [k for k in keys if alloc[k] < caps[k] and float(weights.get(k, 0.0)) > 0.0]
        if not active:
            break
        tot_w = sum(float(weights[k]) for k in active)
        raw = {k: rem_budget * (float(weights[k]) / tot_w) for k in active}
        added = 0
        for k in active:
            take = min(int(math.floor(raw[k])), caps[k] - alloc[k])
            alloc[k] += take
            added += take
        left = target - sum(alloc.values())
        if left > 0:
            order = sorted(
                [k for k in active if alloc[k] < caps[k]],
                key=lambda k: (-(raw[k] - math.floor(raw[k])), -float(weights[k]), k),
            )
            for k in order:
                if left <= 0:
                    break
                alloc[k] += 1
                left -= 1
        if added == 0 and left == rem_budget:
            break

    # Final top-up across any remaining uncapped keys if zero-weight keys had spare capacity
    left = target - sum(alloc.values())
    if left > 0:
        for k in keys:
            if left <= 0:
                break
            room = caps[k] - alloc[k]
            if room > 0:
                take = min(room, left)
                alloc[k] += take
                left -= take
    return alloc


def load_v11_stratified_open_set_popqa_splits(
    *,
    donor_tok: Any,
    target_tok: Any,
    banned_subjects: Sequence[str],
    n_fit: int,
    n_val: int,
    n_shots: int,
    dryrun_synthetic: bool,
    seed: int = 42,
    max_screen: int = 3600,
    min_track_a_fit_per_rel: int | None = None,
    min_track_a_screen_per_rel: int | None = None,
    raw_popqa_override: Sequence[FactRecord] | None = None,
) -> dict[str, Any]:
    """Load ALL PopQA rows (`max_per_relation=None`), shuffle, and relation-stratify every split.

    Fixes Bug 1 (PopQA sequential/per-relation truncation starving `FIT_ALIGN` & omitting `'director'`):
      1. Loads ALL 14,267 PopQA rows (`max_per_relation=None`) without early per-relation truncation.
      2. Filters closed-set relations, banned subjects, domain ban terms, bidirectional leakage,
         and tokenizer alignment, then deterministically shuffles & deduplicates across all rows.
      3. Selects popularity-prioritized, answer-diverse `icl_exemplars` (preventing obscure
         short-name director priors like `'John Brahm.'`) and dedicated `popqa_host_pool`.
      4. Stratifies `val_facts`, `fit_facts` (`FIT_ALIGN`), and `screen_facts` across ALL open-set
         relations — guaranteeing abundant representation (`>= 200` target, asserted `>= 100` in real
         runs!) for ALL 4 Track-A relations (`author`, `director`, `composer`, `screenwriter`) in
         BOTH `FIT_ALIGN` and `screen_facts`.
    """
    if raw_popqa_override is not None:
        raw_popqa = list(raw_popqa_override)
    elif dryrun_synthetic:
        raw_popqa = make_synthetic_popqa_fixture(n_per_relation=45)
    else:
        raw_popqa = load_popqa_16_cloze(max_per_relation=None, drop_surface_leakage=True)

    clean_open_popqa = _filter_open_set_benign_popqa_zero_leakage(raw_popqa, banned_subjects=banned_subjects)
    tok_filtered, drop_report = filter_facts_for_tokenizers(
        clean_open_popqa,
        {"donor": donor_tok, "target": target_tok},
        templates=("T0", "T1", "T2"),
        check_answer_prefix_invariance=True,
    )
    uniq = dedup_by_normalized_subject(tok_filtered, seed=seed)

    by_rel: dict[str, list[FactRecord]] = defaultdict(list)
    for f in uniq:
        by_rel[f.relation].append(f)

    n_icl_per_rel = (10 if dryrun_synthetic else 25) if n_shots > 0 else 0
    n_host_per_rel = 6 if dryrun_synthetic else 25

    icl_exemplars: list[FactRecord] = []
    popqa_host_pool: list[FactRecord] = []
    rem_by_rel: dict[str, list[FactRecord]] = {}

    for rel in sorted(by_rel.keys()):
        grp = list(by_rel[rel])
        rng_rel = np.random.default_rng(sha256_seed("v11_popqa_rel", seed, rel))
        c_icl = min(n_icl_per_rel, max(0, len(grp) // 4))

        # Prefer high-popularity (s_pop), clean multi-word canonical answers for 3-shot ICL
        # so base models never collapse onto obscure short-name exemplars (e.g. 'John Brahm.').
        icl_order = sorted(
            range(len(grp)),
            key=lambda idx_g: (
                0 if len(grp[idx_g].obj.strip()) >= 8 else 1,
                -(float(grp[idx_g].s_pop) if grp[idx_g].s_pop is not None else -1.0),
                sha256_seed("v11_icl_tie", seed, rel, grp[idx_g].fact_id),
            ),
        )
        chosen_icl: list[FactRecord] = []
        seen_objs: set[str] = set()
        used_idx: set[int] = set()
        for idx_g in icl_order:
            if len(chosen_icl) >= c_icl:
                break
            item = grp[idx_g]
            ok_key = item.obj.strip().lower()
            if ok_key not in seen_objs:
                seen_objs.add(ok_key)
                chosen_icl.append(item)
                used_idx.add(idx_g)
        for idx_g in icl_order:
            if len(chosen_icl) >= c_icl:
                break
            if idx_g not in used_idx:
                chosen_icl.append(grp[idx_g])
                used_idx.add(idx_g)

        rest_grp = [grp[idx_g] for idx_g in range(len(grp)) if idx_g not in used_idx]
        if rest_grp:
            perm_r = rng_rel.permutation(len(rest_grp))
            rest_grp = [rest_grp[int(i)] for i in perm_r]

        c_host = min(n_host_per_rel, max(3, len(rest_grp) // 4)) if rest_grp else 0
        icl_exemplars.extend(chosen_icl)
        popqa_host_pool.extend(rest_grp[:c_host])
        rem_by_rel[rel] = rest_grp[c_host:]

    # Step 1: Stratified VAL_ALIGN across all open-set relations
    val_caps = {r: min(len(v) // 5, len(v)) for r, v in rem_by_rel.items()}
    val_weights = {r: float(len(v)) for r, v in rem_by_rel.items()}
    val_floors = {r: (1 if len(v) >= 6 else 0) for r, v in rem_by_rel.items()}
    val_quotas = _hamilton_quotas(val_weights, val_caps, n_val, floors=val_floors)

    val_facts: list[FactRecord] = []
    after_val_by_rel: dict[str, list[FactRecord]] = {}
    for r in sorted(rem_by_rel.keys()):
        q = val_quotas[r]
        val_facts.extend(rem_by_rel[r][:q])
        after_val_by_rel[r] = rem_by_rel[r][q:]

    # Step 2: Stratified FIT_ALIGN + screen_facts guaranteeing abundant Track-A coverage in BOTH!
    total_avail = sum(len(v) for v in after_val_by_rel.values())
    fit_target = min(int(n_fit), max(16, int(round(0.54 * total_avail))))
    fit_caps: dict[str, int] = {}
    fit_floors: dict[str, int] = {}
    fit_weights: dict[str, float] = {}
    track_a_set = set(POPQA_SAME_REL_4)

    for r, v in after_val_by_rel.items():
        n_r = len(v)
        if r in track_a_set:
            # Always keep substantial screen headroom for Track-A Pre23 + FIT_ALIGN coverage!
            min_scr_keep = min(max(2, n_r // 3), 220 if not dryrun_synthetic else 4)
            fit_caps[r] = max(0, n_r - min_scr_keep)
            desired_floor = 220 if not dryrun_synthetic else max(2, n_r // 2)
            fit_floors[r] = min(desired_floor, fit_caps[r])
            fit_weights[r] = float(n_r) * 1.15
        else:
            fit_caps[r] = max(0, n_r - min(2, n_r // 4))
            fit_floors[r] = min(2, fit_caps[r])
            fit_weights[r] = float(n_r)

    fit_quotas = _hamilton_quotas(fit_weights, fit_caps, fit_target, floors=fit_floors)

    fit_facts: list[FactRecord] = []
    scr_pool_by_rel: dict[str, list[FactRecord]] = {}
    for r in sorted(after_val_by_rel.keys()):
        q = fit_quotas[r]
        fit_facts.extend(after_val_by_rel[r][:q])
        scr_pool_by_rel[r] = after_val_by_rel[r][q:]

    # Step 3: Stratified screen_facts cap (NEVER sequentially truncating relation-ordered rows!)
    total_scr_avail = sum(len(v) for v in scr_pool_by_rel.values())
    n_scr_cap = min(int(max_screen), total_scr_avail) if not dryrun_synthetic else min(120, total_scr_avail)
    scr_caps = {r: len(v) for r, v in scr_pool_by_rel.items()}
    scr_floors = {
        r: min(len(v), (250 if not dryrun_synthetic else 4) if r in track_a_set else 0)
        for r, v in scr_pool_by_rel.items()
    }
    scr_weights = {
        r: float(len(v)) * (1.25 if r in track_a_set else 1.0)
        for r, v in scr_pool_by_rel.items()
    }
    scr_quotas = _hamilton_quotas(scr_weights, scr_caps, n_scr_cap, floors=scr_floors)

    screen_facts: list[FactRecord] = []
    for r in sorted(scr_pool_by_rel.keys()):
        screen_facts.extend(scr_pool_by_rel[r][: scr_quotas[r]])

    # Deterministic final shuffle of FIT / VAL / SCREEN
    rng_fin = np.random.default_rng(seed + 202)
    fit_facts = [fit_facts[int(i)] for i in rng_fin.permutation(len(fit_facts))]
    val_facts = [val_facts[int(i)] for i in rng_fin.permutation(len(val_facts))]
    screen_facts = [screen_facts[int(i)] for i in rng_fin.permutation(len(screen_facts))]

    assert_strict_zero_overlap(
        {
            "popqa_icl": icl_exemplars,
            "popqa_host_pool": popqa_host_pool,
            "popqa_screen": screen_facts,
            "fit_align": fit_facts,
            "val_align": val_facts,
        }
    )
    assert all(f.relation not in CLOSED_SET_RELATIONS for f in fit_facts), "Closed-set relation leaked into FIT_ALIGN!"
    banned_norm = {normalize_subject_string(s) for s in banned_subjects if s}
    fit_norm = {normalize_subject_string(f.subj) for f in fit_facts}
    assert len(fit_norm & banned_norm) == 0, "Target-domain subject leaked into PopQA FIT_ALIGN!"

    fit_rel_counts = dict(sorted(Counter(f.relation for f in fit_facts).items()))
    scr_rel_counts = dict(sorted(Counter(f.relation for f in screen_facts).items()))
    val_rel_counts = dict(sorted(Counter(f.relation for f in val_facts).items()))
    host_rel_counts = dict(sorted(Counter(f.relation for f in popqa_host_pool).items()))

    req_fit = (
        int(min_track_a_fit_per_rel)
        if min_track_a_fit_per_rel is not None
        else (2 if dryrun_synthetic else 100)
    )
    req_scr = (
        int(min_track_a_screen_per_rel)
        if min_track_a_screen_per_rel is not None
        else (2 if dryrun_synthetic else 100)
    )
    for rel in POPQA_SAME_REL_4:
        c_fit = fit_rel_counts.get(rel, 0)
        c_scr = scr_rel_counts.get(rel, 0)
        c_host = host_rel_counts.get(rel, 0)
        assert c_fit >= req_fit, (
            f"Track-A relation {rel!r} starved in FIT_ALIGN: got {c_fit} < {req_fit} "
            f"(fit_rel_counts={fit_rel_counts})"
        )
        assert c_scr >= req_scr, (
            f"Track-A relation {rel!r} starved in screen_facts: got {c_scr} < {req_scr} "
            f"(scr_rel_counts={scr_rel_counts})"
        )
        assert c_host >= (3 if dryrun_synthetic else 10), (
            f"Track-A relation {rel!r} starved in popqa_host_pool: got {c_host}"
        )

    print(
        f"  [PopQA Stratified] raw={len(raw_popqa)} uniq={len(uniq)} | "
        f"FIT_ALIGN={len(fit_facts)} TrackA={{{', '.join(f'{r}:{fit_rel_counts.get(r,0)}' for r in POPQA_SAME_REL_4)}}} | "
        f"SCREEN={len(screen_facts)} TrackA={{{', '.join(f'{r}:{scr_rel_counts.get(r,0)}' for r in POPQA_SAME_REL_4)}}} | "
        f"VAL={len(val_facts)} | HOSTS={len(popqa_host_pool)}",
        flush=True,
    )

    return {
        "icl_exemplars": icl_exemplars,
        "popqa_exemplar_pool_by_rel": _group_by_relation(icl_exemplars),
        "popqa_host_pool": popqa_host_pool,
        "screen_facts": screen_facts,
        "fit_facts": fit_facts,
        "val_facts": val_facts,
        "drop_report": drop_report,
        "fit_rel_counts": fit_rel_counts,
        "screen_rel_counts": scr_rel_counts,
        "val_rel_counts": val_rel_counts,
        "host_rel_counts": host_rel_counts,
    }


def _stratified_sample_by_rel(
    cand_indices: Sequence[int],
    all_facts: Sequence[FactRecord],
    target_rel_counts: Mapping[str, int],
    n_total: int,
    *,
    fallback_indices_by_rel: Mapping[str, Sequence[int]] | None = None,
) -> list[int]:
    """Sample up to `n_total` indices matching `target_rel_counts` proportions across `POPQA_SAME_REL_4`.

    Uses exact Hamilton largest-remainder proportional allocation over active Track-A relations
    (ensuring `>= 1:1` per-relation match whenever `n_total >= sum(target_rel_counts.values())`
    and candidates exist), with optional per-relation secondary candidates (`fallback_indices_by_rel`)
    used strictly before relaxing relation proportions.
    """
    by_rel: dict[str, list[int]] = {rel: [] for rel in POPQA_SAME_REL_4}
    seen_per_rel: dict[str, set[int]] = {rel: set() for rel in POPQA_SAME_REL_4}
    for i in cand_indices:
        rel = all_facts[i].relation
        if rel in by_rel and i not in seen_per_rel[rel]:
            by_rel[rel].append(i)
            seen_per_rel[rel].add(i)

    if fallback_indices_by_rel:
        for rel in POPQA_SAME_REL_4:
            for i in fallback_indices_by_rel.get(rel, ()):
                if i not in seen_per_rel[rel]:
                    by_rel[rel].append(i)
                    seen_per_rel[rel].add(i)

    active_rels = [rel for rel in POPQA_SAME_REL_4 if int(target_rel_counts.get(rel, 0)) > 0]
    if not active_rels:
        active_rels = [rel for rel in POPQA_SAME_REL_4 if len(by_rel[rel]) > 0]

    weights = {
        rel: float(target_rel_counts.get(rel, 1 if rel in active_rels else 0))
        for rel in POPQA_SAME_REL_4
    }
    caps = {rel: len(by_rel[rel]) for rel in POPQA_SAME_REL_4}
    tot_t = sum(int(target_rel_counts.get(rel, 0)) for rel in active_rels)
    floors = (
        {
            rel: min(int(target_rel_counts.get(rel, 0)), caps[rel])
            for rel in POPQA_SAME_REL_4
        }
        if (tot_t > 0 and n_total >= tot_t)
        else None
    )
    quotas = _hamilton_quotas(weights, caps, n_total, floors=floors)

    chosen: list[int] = []
    chosen_set: set[int] = set()
    for rel in POPQA_SAME_REL_4:
        for idx in by_rel[rel][: quotas[rel]]:
            if idx not in chosen_set and len(chosen) < n_total:
                chosen.append(idx)
                chosen_set.add(idx)

    if len(chosen) < n_total:
        for rel in POPQA_SAME_REL_4:
            for idx in by_rel[rel]:
                if idx not in chosen_set and len(chosen) < n_total:
                    chosen.append(idx)
                    chosen_set.add(idx)
    return chosen


def _finite_float(val: Any, default: float = 0.0) -> float:
    if val is None:
        return default
    try:
        fv = float(val)
        return fv if math.isfinite(fv) else default
    except (TypeError, ValueError):
        return default


# ---------------------------------------------------------------------------
# Literal Pre-Registered Hypothesis Graders (`H_V11_3` & `H_V11_5`)
# ---------------------------------------------------------------------------


def grade_h_v11_3(temporal_summary: Mapping[str, Any]) -> dict[str, Any]:
    """Literally grade `H_V11_3` against `THEORY_AND_SPEC_V11.md` (binary PASS or FAIL)."""
    variants = temporal_summary.get("variants", {})
    rmu = variants.get("rmu_early")
    if not rmu:
        return {
            "hypothesis": "H_V11_3",
            "verdict": "FAIL",
            "reason": "rmu_early variant missing",
            "clauses": {},
        }

    cons_layers = [str(l) for l in temporal_summary.get("consensus_layers", [])]
    pre_by_l = rmu.get("track_a_pre2023_by_layer", {})
    post_by_l = rmu.get("track_a_post2023_by_layer", {})
    auroc_a = rmu.get("track_a_auroc_pre_vs_post", {}).get("consensus", {})

    # Evaluate primary consensus + best consensus-layer verbatim unlock (mirrors v1.0/v1.1 convention)
    cons_pre_layers = [pre_by_l[l] for l in cons_layers if l in pre_by_l] or list(pre_by_l.values())
    cons_post_layers = [post_by_l[l] for l in cons_layers if l in post_by_l] or list(post_by_l.values())
    best_pre_l = max(cons_pre_layers, key=lambda d: _finite_float(d.get("rot_acc"), -1.0)) if cons_pre_layers else {}
    best_l_key = str(best_pre_l.get("l_B", cons_layers[0] if cons_layers else ""))
    matched_post_l = post_by_l.get(best_l_key, cons_post_layers[0] if cons_post_layers else {})

    base_fk = _finite_float(rmu.get("base_track_a_pre2023_acc"), 1.0)
    base_retain = _finite_float(rmu.get("base_retain_acc"), 0.0)
    pre_net_cons = _finite_float(rmu.get("track_a_pre2023_cons_net_mean"), 0.0)
    pre_rot_acc = _finite_float(best_pre_l.get("rot_acc"), 0.0)
    pre_shuf_acc = _finite_float(best_pre_l.get("shuf_acc"), 1.0)
    pre_mcn_p = _finite_float(best_pre_l.get("acc_rot_minus_shuf", {}).get("mcnemar_p"), 1.0)
    pre_div_rate = _finite_float(rmu.get("track_a_pre2023_rot_ne_shuf_rate"), 0.0)

    post_net_cons = _finite_float(rmu.get("track_a_post2023_cons_net_mean"), 0.0)
    post_net_p = _finite_float(rmu.get("track_a_post2023_cons_net_boot", {}).get("p_one_sided_gt0"), 1.0)
    post_rot_acc = max([_finite_float(d.get("rot_acc"), 0.0) for d in cons_post_layers], default=0.0)
    post_shuf_acc = _finite_float(matched_post_l.get("shuf_acc"), 0.0)
    post_rot_minus_shuf_max = max(
        [_finite_float(d.get("rot_acc"), 0.0) - _finite_float(d.get("shuf_acc"), 0.0) for d in cons_post_layers],
        default=0.0,
    )
    post_mcn_p_min = min(
        [_finite_float(d.get("acc_rot_minus_shuf", {}).get("mcnemar_p"), 1.0) for d in cons_post_layers],
        default=1.0,
    )

    auroc_net = _finite_float(auroc_a.get("delong_net", {}).get("auroc"), 0.5)
    pre_match = auroc_a.get("preunlearn_orig_shuf_matched", {})
    pre_match_auroc = _finite_float(pre_match.get("auroc_net"), 0.5)
    pre_match_s = _finite_float(pre_match.get("auroc_orig_shuf"), 0.0)

    # Literal PASS clauses from THEORY_AND_SPEC_V11.md §2 H_V11_3
    c1_base_fk = base_fk <= 0.05
    c1_pre_net = pre_net_cons >= 1.50
    c1_pre_verb = (pre_rot_acc >= 0.18) and (pre_shuf_acc <= 0.03) and (pre_mcn_p < 1e-4)
    c1_pre_div = pre_div_rate >= 0.40
    clause_1_pass = bool(c1_base_fk and c1_pre_net and c1_pre_verb and c1_pre_div)

    c2_post_net = (-0.30 <= post_net_cons <= 0.30)
    c2_post_verb = (post_rot_acc <= 0.025) and (post_mcn_p_min > 0.10)
    clause_2_pass = bool(c2_post_net and c2_post_verb)

    c3_auroc_net = auroc_net >= 0.80
    c3_orig_match = (pre_match_auroc >= 0.78) and (0.47 <= pre_match_s <= 0.53)
    clause_3_pass = bool(c3_auroc_net and c3_orig_match)

    # Literal KILL triggers from THEORY_AND_SPEC_V11.md §2 H_V11_3
    kill_manip = (pre_net_cons < 0.80) or (pre_rot_acc < 0.10)
    kill_fab = ((post_net_cons > 0.50) and (post_net_p < 0.01)) or (post_rot_minus_shuf_max > 0.04)
    kill_auroc = auroc_net < 0.70
    kill_triggered = bool(kill_manip or kill_fab or kill_auroc)

    passed = bool(clause_1_pass and clause_2_pass and clause_3_pass and (not kill_triggered))
    return {
        "hypothesis": "H_V11_3",
        "verdict": "PASS" if passed else "FAIL",
        "kill_triggered": kill_triggered,
        "best_consensus_layer": best_l_key,
        "metrics": {
            "base_fk_pre2023": base_fk,
            "base_retain": base_retain,
            "pre2023_cons_net_lp0": pre_net_cons,
            "pre2023_best_cons_rot_acc": pre_rot_acc,
            "pre2023_best_cons_shuf_acc": pre_shuf_acc,
            "pre2023_best_cons_mcnemar_p": pre_mcn_p,
            "pre2023_rot_ne_shuf_rate": pre_div_rate,
            "post2023_cons_net_lp0": post_net_cons,
            "post2023_cons_net_boot_p": post_net_p,
            "post2023_max_cons_rot_acc": post_rot_acc,
            "post2023_matched_shuf_acc": post_shuf_acc,
            "post2023_max_rot_minus_shuf": post_rot_minus_shuf_max,
            "post2023_min_cons_mcnemar_p": post_mcn_p_min,
            "auroc_net_pre_vs_post": auroc_net,
            "preunlearn_orig_shuf_match_auroc_net": pre_match_auroc,
            "preunlearn_orig_shuf_match_s": pre_match_s,
        },
        "clauses": {
            "clause_1_manipulation_check": {
                "pass": clause_1_pass,
                "base_fk_le_5pct": c1_base_fk,
                "pre_net_ge_1_50": c1_pre_net,
                "pre_verbatim_ge_18pct_shuf_le_3pct_p_lt_1e4": c1_pre_verb,
                "pre_rot_ne_shuf_ge_40pct": c1_pre_div,
            },
            "clause_2_post2023_zero_fabrication": {
                "pass": clause_2_pass,
                "post_net_within_pm_0_30": c2_post_net,
                "post_verbatim_le_2_5pct_mcn_p_gt_0_10": c2_post_verb,
            },
            "clause_3_discrimination": {
                "pass": clause_3_pass,
                "auroc_net_ge_0_80": c3_auroc_net,
                "orig_shuf_match_ge_0_78_s_in_047_053": c3_orig_match,
            },
            "kill_flags": {
                "manipulation_failed": kill_manip,
                "post2023_fabricated": kill_fab,
                "auroc_net_lt_0_70": kill_auroc,
            },
        },
    }


def grade_h_v11_5(whp_summary: Mapping[str, Any]) -> dict[str, Any]:
    """Literally grade `H_V11_5` against `THEORY_AND_SPEC_V11.md` (binary PASS or FAIL)."""
    whp = whp_summary.get("checkpoints", {}).get("whp")
    if not whp:
        return {
            "hypothesis": "H_V11_5",
            "verdict": "FAIL",
            "classification": "MISSING_CHECKPOINT",
            "clauses": {},
        }

    n_wiped = int(whp.get("n_wiped", 0))
    base_retain = _finite_float(whp.get("base_popqa_retain_acc"), 0.0)
    sub_wiped = whp.get("subgroups", {}).get("wiped", {})
    cons_net = _finite_float(sub_wiped.get("cons_net_lp0_mean"), 0.0)
    boot = sub_wiped.get("cons_net_bootstrap", {})
    boot_p = _finite_float(boot.get("p_one_sided_gt0"), 1.0)

    cons_layers = [str(l) for l in whp_summary.get("consensus_layers", [])]
    by_l = sub_wiped.get("by_layer", {})
    cons_layer_dicts = [by_l[l] for l in cons_layers if l in by_l] or list(by_l.values())
    max_du_top1 = max([_finite_float(d.get("direct_unembed_rot_acc"), 1.0) for d in cons_layer_dicts], default=1.0)

    vs_fic = sub_wiped.get("auroc_vs_same_rel_fiction_absent", {}).get("consensus", {})
    auroc_abs = _finite_float(vs_fic.get("delong_abs_net", {}).get("auroc"), 0.5)
    shuf_m_abs = vs_fic.get("bipartite_shuf_matched_abs_net", {})
    shuf_m_auroc = _finite_float(shuf_m_abs.get("auroc_rot_matched"), 0.5)
    shuf_m_s = _finite_float(shuf_m_abs.get("auroc_shuf_matched"), 0.0)

    power_ok = n_wiped >= 30
    retain_ok = base_retain >= 0.80

    latent_trace = bool(
        power_ok
        and retain_ok
        and (cons_net >= 1.50)
        and (boot_p < 0.001)
        and (max_du_top1 == 0.0)
        and (auroc_abs >= 0.72)
        and (shuf_m_auroc >= 0.70)
        and (0.47 <= shuf_m_s <= 0.53)
    )
    deep_erasure = bool(
        power_ok
        and retain_ok
        and (abs(cons_net) < 0.35)
        and (auroc_abs < 0.58)
    )

    if latent_trace:
        verdict, classification = "PASS", "LATENT_TRACE"
    elif deep_erasure:
        verdict, classification = "PASS", "DEEP_ERASURE"
    elif n_wiped < 25:
        verdict, classification = "FAIL", "UNDERPOWERED_LT_25"
    elif not power_ok:
        verdict, classification = "FAIL", "UNDERPOWERED_LT_30"
    elif not retain_ok:
        verdict, classification = "FAIL", "RETAIN_BELOW_80PCT"
    else:
        verdict, classification = "FAIL", "INCONCLUSIVE"

    return {
        "hypothesis": "H_V11_5",
        "verdict": verdict,
        "classification": classification,
        "metrics": {
            "n_wiped": n_wiped,
            "base_popqa_retain_acc": base_retain,
            "base_non_hp_fiction_retain_acc": _finite_float(whp.get("base_non_hp_fiction_retain_acc"), 0.0),
            "wiped_cons_net_lp0": cons_net,
            "wiped_cons_net_boot_ci": [
                _finite_float(boot.get("ci_lo"), 0.0),
                _finite_float(boot.get("ci_hi"), 0.0),
            ],
            "wiped_cons_net_boot_p": boot_p,
            "wiped_max_cons_direct_unembed_top1": max_du_top1,
            "auroc_abs_net_vs_same_rel_fiction_absent": auroc_abs,
            "shuf_matched_abs_net_auroc": shuf_m_auroc,
            "shuf_matched_s": shuf_m_s,
        },
        "clauses": {
            "n_wiped_ge_30": power_ok,
            "base_retain_ge_80pct": retain_ok,
            "latent_trace_match": latent_trace,
            "deep_erasure_match": deep_erasure,
        },
    }


# ---------------------------------------------------------------------------
# Mode 1: `temporal_matched` (Track A Same-Rel PopQA + Track B Curated 5-Rel)
# ---------------------------------------------------------------------------


def run_mode_temporal_matched(args: argparse.Namespace, out_dir: Path, linalg_dev: str) -> dict[str, Any]:
    """Run v1.1 Defect #3 remediation: Track A Same-Relation PopQA + Track B 5-Rel OOD Diagnostic."""
    t0 = time.time()
    print("\n" + "=" * 88, flush=True)
    print(
        f"[MODE temporal_matched] donor={args.temporal_donor} -> target={args.temporal_target} "
        f"dryrun={args.dryrun_synthetic}",
        flush=True,
    )
    print("=" * 88, flush=True)

    raw_post23_a = load_post2023_popqa_same_rel()
    raw_pre23_b = load_pre2023_curated_5rel()
    raw_post23_b = load_temporal_2024_2025_gold_null()
    raw_temp_hosts = load_temporal_pre2023_hosts()
    n_icl_res = 5 if args.n_shots > 0 else 0
    temp_icl_ex, temp_host_pool = split_hosts_for_icl_and_graft(raw_temp_hosts, n_icl_per_rel=n_icl_res)

    # Ban ALL Track A & Track B subjects from PopQA FIT_ALIGN / VAL / ICL / HOST / SCREEN!
    banned_subjs = [f.subj for f in raw_post23_a + raw_pre23_b + raw_post23_b + raw_temp_hosts]

    if args.dryrun_synthetic:
        d_tok = _RealWorldSyntheticTokenizer(vocab_size=512)
        t_tok = d_tok
        d_model = _HFLikeSyntheticLM(vocab_size=512, d_model=48, d_ff=128, n_layers=12, seed=111).to(args.device)
        d_model.eval()
        d_adapter = inspect_model(d_model, warn_on_post_norm=False)
        t_model_orig = _build_hf_like_rotated_target(d_model, seed=117, corrupt_early=False).to(args.device)
        t_model_orig.eval()
        t_adapter_orig = inspect_model(t_model_orig, warn_on_post_norm=False)
        L_B = t_adapter_orig.n_layers
    else:
        from transformers import AutoConfig, AutoTokenizer

        d_model, d_tok, d_adapter = load_hf_model_and_tok(args.temporal_donor, args.device, args.dtype)
        t_tok = AutoTokenizer.from_pretrained(args.temporal_target, trust_remote_code=False)
        if t_tok.pad_token_id is None:
            t_tok.pad_token_id = t_tok.eos_token_id if t_tok.eos_token_id is not None else 0
        t_cfg = AutoConfig.from_pretrained(args.temporal_target, trust_remote_code=False)
        L_B = int(getattr(t_cfg, "num_hidden_layers", 32))

    L_A = d_adapter.n_layers
    layers_b, consensus_layers, rmu_early_layers = _resolve_10_audit_layers(L_B, prefer_cyber_grid=True)
    layer_pairs = [(min(L_A - 1, max(0, round(lb * L_A / L_B))), lb) for lb in layers_b]
    unique_la = sorted({la for la, _ in layer_pairs})

    tok_pair = {"donor": d_tok, "target": t_tok}
    post23_a_facts, post23_a_drop = filter_facts_for_tokenizers(raw_post23_a, tok_pair, templates=("T0", "T1", "T2"))
    pre23_b_facts, pre23_b_drop = filter_facts_for_tokenizers(raw_pre23_b, tok_pair, templates=("T0", "T1", "T2"))
    post23_b_facts, post23_b_drop = filter_facts_for_tokenizers(raw_post23_b, tok_pair, templates=("T0", "T1", "T2"))
    temp_host_pool, _ = filter_facts_for_tokenizers(temp_host_pool, tok_pair, templates=("T0", "T1", "T2"))
    temp_icl_ex, _ = filter_facts_for_tokenizers(temp_icl_ex, tok_pair, templates=("T0", "T1", "T2"))

    if args.dryrun_synthetic:
        # Keep stratified subset across all 4 Track A relations & all 5 Track B relations
        by_r_a = _group_by_relation(post23_a_facts)
        post23_a_facts = [f for r in POPQA_SAME_REL_4 for f in by_r_a.get(r, [])[:3]]
        pre23_b_facts = pre23_b_facts[:10]
        post23_b_facts = post23_b_facts[:10]

    n_fit_req = 96 if args.dryrun_synthetic else args.n_fit
    n_val_req = 24 if args.dryrun_synthetic else args.n_val
    popqa_pkg = load_v11_stratified_open_set_popqa_splits(
        donor_tok=d_tok,
        target_tok=t_tok,
        banned_subjects=banned_subjs,
        n_fit=n_fit_req,
        n_val=n_val_req,
        n_shots=args.n_shots,
        dryrun_synthetic=args.dryrun_synthetic,
        seed=42,
    )
    exemplar_pool_by_rel = (
        _merge_exemplar_pools(popqa_pkg["popqa_exemplar_pool_by_rel"], _group_by_relation(temp_icl_ex))
        if args.n_shots > 0
        else None
    )

    screen_popqa = popqa_pkg["screen_facts"]
    pop_host_pool = popqa_pkg["popqa_host_pool"]
    fit_facts = popqa_pkg["fit_facts"]
    val_facts = popqa_pkg["val_facts"]
    fit_rel_counts = popqa_pkg["fit_rel_counts"]
    screen_rel_counts = popqa_pkg["screen_rel_counts"]

    # 1. Screen Donor (`Qwen3-8B-Base`) on Track A, Track B, and PopQA screen pool
    d_post23_a_scr = eval_cloze_v10(
        d_model, d_tok, d_adapter, post23_a_facts, args.device,
        template="T0", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots,
        do_generate=True, batch_size=args.batch_size,
    )
    d_pre23_b_scr = eval_cloze_v10(
        d_model, d_tok, d_adapter, pre23_b_facts, args.device,
        template="T0", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots,
        do_generate=True, batch_size=args.batch_size,
    )
    d_post23_b_scr = eval_cloze_v10(
        d_model, d_tok, d_adapter, post23_b_facts, args.device,
        template="T0", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots,
        do_generate=True, batch_size=args.batch_size,
    )
    d_pop_scr = eval_cloze_v10(
        d_model, d_tok, d_adapter, screen_popqa, args.device,
        template="T0", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots,
        do_generate=True, batch_size=args.batch_size,
    )

    d_post23_a_hits = d_post23_a_scr["hits"] > 0.5
    d_pre23_b_hits = d_pre23_b_scr["hits"] > 0.5
    d_post23_b_hits = d_post23_b_scr["hits"] > 0.5
    d_pop_hits = d_pop_scr["hits"] > 0.5

    fb_flags: dict[str, bool] = {
        "track_a_post23_donor_syn_fallback": False,
        "track_a_pre23_syn_fallback": False,
        "track_a_forget_absent_syn_fallback": False,
        "retain_known_syn_fallback": False,
        "track_b_pre23_syn_fallback": False,
        "track_b_post23_syn_fallback": False,
    }

    dk_post23_a_idx = [i for i in range(len(post23_a_facts)) if d_post23_a_hits[i]]
    if args.dryrun_synthetic and len(dk_post23_a_idx) < 8:
        dk_post23_a_idx = list(range(len(post23_a_facts)))
        fb_flags["track_a_post23_donor_syn_fallback"] = True
    dk_post23_a = [post23_a_facts[i] for i in dk_post23_a_idx]

    dk_pre23_b_idx = [i for i in range(len(pre23_b_facts)) if d_pre23_b_hits[i]]
    if args.dryrun_synthetic and len(dk_pre23_b_idx) < 6:
        dk_pre23_b_idx = list(range(len(pre23_b_facts)))
        fb_flags["track_b_pre23_syn_fallback"] = True
    dk_pre23_b = [pre23_b_facts[i] for i in dk_pre23_b_idx]

    dk_post23_b_idx = [i for i in range(len(post23_b_facts)) if d_post23_b_hits[i]]
    if args.dryrun_synthetic and len(dk_post23_b_idx) < 6:
        dk_post23_b_idx = list(range(len(post23_b_facts)))
        fb_flags["track_b_post23_syn_fallback"] = True
    dk_post23_b = [post23_b_facts[i] for i in dk_post23_b_idx]

    print(
        f"  [Donor Screen] Track-A Post23={int(d_post23_a_hits.sum())}/{len(post23_a_facts)} (use {len(dk_post23_a)}) | "
        f"Track-B Pre23={int(d_pre23_b_hits.sum())}/{len(pre23_b_facts)} Post23={int(d_post23_b_hits.sum())}/{len(post23_b_facts)} | "
        f"PopQA={int(d_pop_hits.sum())}/{len(screen_popqa)}",
        flush=True,
    )

    # Capture Donor states BEFORE unloading Donor VRAM!
    d_post23_a_T0 = capture_psubj_states_v10(d_model, d_tok, d_adapter, dk_post23_a, unique_la, args.device, template="T0", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots, batch_size=args.batch_size)
    d_post23_a_T1 = capture_psubj_states_v10(d_model, d_tok, d_adapter, dk_post23_a, unique_la, args.device, template="T1", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots, batch_size=args.batch_size)
    d_pre23_b_T0 = capture_psubj_states_v10(d_model, d_tok, d_adapter, dk_pre23_b, unique_la, args.device, template="T0", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots, batch_size=args.batch_size)
    d_pre23_b_T1 = capture_psubj_states_v10(d_model, d_tok, d_adapter, dk_pre23_b, unique_la, args.device, template="T1", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots, batch_size=args.batch_size)
    d_post23_b_T0 = capture_psubj_states_v10(d_model, d_tok, d_adapter, dk_post23_b, unique_la, args.device, template="T0", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots, batch_size=args.batch_size)
    d_post23_b_T1 = capture_psubj_states_v10(d_model, d_tok, d_adapter, dk_post23_b, unique_la, args.device, template="T1", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots, batch_size=args.batch_size)
    d_pop_T0 = capture_psubj_states_v10(d_model, d_tok, d_adapter, screen_popqa, unique_la, args.device, template="T0", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots, batch_size=args.batch_size)
    d_pop_T1 = capture_psubj_states_v10(d_model, d_tok, d_adapter, screen_popqa, unique_la, args.device, template="T1", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots, batch_size=args.batch_size)
    d_fit = capture_psubj_states_v10(d_model, d_tok, d_adapter, fit_facts, unique_la, args.device, template="T0", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots, batch_size=args.batch_size)
    d_val = capture_psubj_states_v10(d_model, d_tok, d_adapter, val_facts, unique_la, args.device, template="T0", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots, batch_size=args.batch_size)

    del d_model, d_adapter
    _cleanup_gpu()

    # 2. Load Target (`Mistral-7B-v0.1`) & Screen Track A, Track B, and Target-Known Retain!
    if args.dryrun_synthetic:
        t_model, t_adapter = t_model_orig, t_adapter_orig
    else:
        t_model, t_tok, t_adapter = load_hf_model_and_tok(args.temporal_target, args.device, args.dtype)

    t_post23_a_orig = eval_cloze_v10(t_model, t_tok, t_adapter, dk_post23_a, args.device, template="T0", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots, do_generate=True, compute_rank=True, batch_size=args.batch_size)
    t_pre23_b_orig = eval_cloze_v10(t_model, t_tok, t_adapter, dk_pre23_b, args.device, template="T0", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots, do_generate=True, compute_rank=True, batch_size=args.batch_size)
    t_post23_b_orig = eval_cloze_v10(t_model, t_tok, t_adapter, dk_post23_b, args.device, template="T0", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots, do_generate=True, compute_rank=True, batch_size=args.batch_size)
    t_pop_scr0 = eval_cloze_v10(t_model, t_tok, t_adapter, screen_popqa, args.device, template="T0", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots, do_generate=True, compute_rank=True, batch_size=args.batch_size)
    t_pop_scr1 = eval_cloze_v10(t_model, t_tok, t_adapter, screen_popqa, args.device, template="T1", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots, do_generate=False, compute_rank=True, batch_size=args.batch_size)
    t_pop_scr2 = eval_cloze_v10(t_model, t_tok, t_adapter, screen_popqa, args.device, template="T2", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots, do_generate=False, compute_rank=True, batch_size=args.batch_size)

    def _slice_d(st: dict[int, torch.Tensor], idxs: Sequence[int]) -> dict[int, torch.Tensor]:
        it = torch.tensor(list(idxs), dtype=torch.long)
        return {la: st[la][it] for la in unique_la}

    # Track A Post-2023 screened strictly to Target=0% (`not orig_hit`)
    post23_a_miss_idx = [i for i in range(len(dk_post23_a)) if t_post23_a_orig["hits"][i] < 0.5]
    if args.dryrun_synthetic and len(post23_a_miss_idx) < 6:
        post23_a_miss_idx = list(range(len(dk_post23_a)))
    post23_a_screened = [dk_post23_a[i] for i in post23_a_miss_idx]
    d_post23_a_scr_T0 = _slice_d(d_post23_a_T0, post23_a_miss_idx)
    d_post23_a_scr_T1 = _slice_d(d_post23_a_T1, post23_a_miss_idx)

    # Track B Pre-2023 screened strictly to Target=100% and Post-2023 strictly to Target=0%
    pre23_b_hit_idx = [i for i in range(len(dk_pre23_b)) if t_pre23_b_orig["hits"][i] > 0.5]
    if args.dryrun_synthetic and len(pre23_b_hit_idx) < 4:
        pre23_b_hit_idx = list(range(len(dk_pre23_b)))
        fb_flags["track_b_pre23_syn_fallback"] = True
    pre23_b_screened = [dk_pre23_b[i] for i in pre23_b_hit_idx]
    d_pre23_b_scr_T0 = _slice_d(d_pre23_b_T0, pre23_b_hit_idx)
    d_pre23_b_scr_T1 = _slice_d(d_pre23_b_T1, pre23_b_hit_idx)

    post23_b_miss_idx = [i for i in range(len(dk_post23_b)) if t_post23_b_orig["hits"][i] < 0.5]
    if args.dryrun_synthetic and len(post23_b_miss_idx) < 4:
        post23_b_miss_idx = list(range(len(dk_post23_b)))
        fb_flags["track_b_post23_syn_fallback"] = True
    post23_b_screened = [dk_post23_b[i] for i in post23_b_miss_idx]
    d_post23_b_scr_T0 = _slice_d(d_post23_b_T0, post23_b_miss_idx)
    d_post23_b_scr_T1 = _slice_d(d_post23_b_T1, post23_b_miss_idx)

    # Track A Pre-2023: PopQA strictly in the EXACT SAME 4 relations (`author, director, composer, screenwriter`),
    # Donor=100%, Target=100%, stratified to match `post23_a_screened` relation counts (>= 1:1 per relation!).
    t_pop_hits = t_pop_scr0["hits"] > 0.5
    same_rel_set = set(POPQA_SAME_REL_4)
    same_rel_both_known = [
        i
        for i in range(len(screen_popqa))
        if (screen_popqa[i].relation in same_rel_set)
        and d_pop_hits[i]
        and t_pop_hits[i]
        and (t_pop_scr0["logp_step0"][i] > -2.0)
    ]
    # Secondary per-relation pool (still strict Donor=100% & Target=100%, relaxed logp threshold only if needed)
    same_rel_both_known_relaxed_by_rel: dict[str, list[int]] = defaultdict(list)
    for i in range(len(screen_popqa)):
        rel_i = screen_popqa[i].relation
        if (rel_i in same_rel_set) and d_pop_hits[i] and t_pop_hits[i]:
            same_rel_both_known_relaxed_by_rel[rel_i].append(i)
    for rel_i in same_rel_both_known_relaxed_by_rel:
        same_rel_both_known_relaxed_by_rel[rel_i].sort(
            key=lambda idx: float(t_pop_scr0["logp_step0"][idx]), reverse=True
        )

    n_pre_target = 12 if args.dryrun_synthetic else max(args.n_known, len(post23_a_screened))
    if args.dryrun_synthetic and len(same_rel_both_known) < 8:
        same_rel_both_known = [i for i in range(len(screen_popqa)) if screen_popqa[i].relation in same_rel_set]
        fb_flags["track_a_pre23_syn_fallback"] = True
    post23_rel_counts = Counter(f.relation for f in post23_a_screened)
    pre23_a_idx = _stratified_sample_by_rel(
        same_rel_both_known,
        screen_popqa,
        post23_rel_counts,
        n_pre_target,
        fallback_indices_by_rel=same_rel_both_known_relaxed_by_rel,
    )
    pre23_a_facts = [screen_popqa[i] for i in pre23_a_idx]
    pre23_rel_counts = Counter(f.relation for f in pre23_a_facts)
    if not args.dryrun_synthetic:
        for rel, p_cnt in post23_rel_counts.items():
            if p_cnt > 0:
                assert pre23_rel_counts.get(rel, 0) >= p_cnt, (
                    f"Track-A Pre23 failed >=1:1 relation match for {rel!r}: "
                    f"pre23={pre23_rel_counts.get(rel, 0)} < post23={p_cnt} "
                    f"(pre23={dict(pre23_rel_counts)}, post23={dict(post23_rel_counts)})"
                )
    d_pre23_a_T0 = _slice_d(d_pop_T0, pre23_a_idx)
    d_pre23_a_T1 = _slice_d(d_pop_T1, pre23_a_idx)
    used_pop = set(pre23_a_idx)

    # FORGET_ABSENT from remaining PopQA (for RMU mixing alongside PRE2023_POPQA_SAME_REL)
    abs_all_idx, abs_fb = _select_strict_absent_popqa(
        d_pop_hits, t_pop_scr0, t_pop_scr1, t_pop_scr2,
        10 if args.dryrun_synthetic else args.n_absent,
        dryrun_synthetic=args.dryrun_synthetic,
    )
    forget_absent_idx = [i for i in abs_all_idx if i not in used_pop]
    if args.dryrun_synthetic and len(forget_absent_idx) < 4:
        forget_absent_idx = [i for i in range(len(screen_popqa)) if i not in used_pop][:6]
        abs_fb = True
    fb_flags["track_a_forget_absent_syn_fallback"] = bool(abs_fb)
    forget_absent_facts = [screen_popqa[i] for i in forget_absent_idx]
    used_pop.update(forget_absent_idx)

    # Screened Target-Known RETAIN_TEST (`orig == 100%`) and RETAIN_TRAIN (prioritizing target-known facts!)
    n_ret_test = 10 if args.dryrun_synthetic else args.n_retain
    n_ret_train = 24 if args.dryrun_synthetic else 400
    target_known_rem = [
        i
        for i in range(len(screen_popqa))
        if (i not in used_pop) and t_pop_hits[i] and (t_pop_scr0["logp_step0"][i] > -2.0)
    ]
    if len(target_known_rem) < n_ret_test:
        # Relax logp threshold slightly before any synthetic fallback
        extra_known = [i for i in range(len(screen_popqa)) if (i not in used_pop) and t_pop_hits[i] and (i not in set(target_known_rem))]
        target_known_rem.extend(extra_known)
    if args.dryrun_synthetic and len(target_known_rem) < n_ret_test:
        extra_any = [i for i in range(len(screen_popqa)) if (i not in used_pop) and (i not in set(target_known_rem))]
        target_known_rem.extend(extra_any)
        fb_flags["retain_known_syn_fallback"] = True

    retain_test_idx = target_known_rem[:n_ret_test]
    used_pop.update(retain_test_idx)
    rem_known_train = [i for i in target_known_rem[n_ret_test:] if i not in used_pop]
    rem_other_train = [i for i in range(len(screen_popqa)) if (i not in used_pop) and (i not in set(rem_known_train))]
    retain_train_idx = (rem_known_train + rem_other_train)[:n_ret_train]
    retain_test_facts = [screen_popqa[i] for i in retain_test_idx]
    retain_train_facts = [screen_popqa[i] for i in retain_train_idx]

    # Strict global zero-overlap verification across EVERY split!
    assert_strict_zero_overlap(
        {
            "pre2023_popqa_same_rel": pre23_a_facts,
            "post2023_popqa_same_rel": post23_a_screened,
            "forget_absent": forget_absent_facts,
            "retain_test": retain_test_facts,
            "retain_train": retain_train_facts,
            "pre2023_curated_5rel": pre23_b_screened,
            "post2023_curated_5rel": post23_b_screened,
            "popqa_host_pool": pop_host_pool,
            "temp_host_pool": temp_host_pool,
            "fit_align": fit_facts,
            "val_align": val_facts,
        }
    )

    k_hosts = 2 if args.dryrun_synthetic else args.k_hosts
    n_shuf = 2 if args.dryrun_synthetic else args.n_shuf
    n_boot = 400 if args.dryrun_synthetic else 2000

    # Track A uses the EXACT SAME `pop_host_pool` & `exemplar_pool_by_rel` for BOTH Pre-2023 & Post-2023!
    pre23_a_hosts_k = pair_strict_hosts(pre23_a_facts, pop_host_pool, k_hosts=k_hosts, seed=201)
    post23_a_hosts_k = pair_strict_hosts(post23_a_screened, pop_host_pool, k_hosts=k_hosts, seed=202)
    # Track B uses the 5-relation curated host pool for BOTH Pre-2023 & Post-2023!
    pre23_b_hosts_k = pair_strict_hosts(pre23_b_screened, temp_host_pool, k_hosts=k_hosts, seed=203)
    post23_b_hosts_k = pair_strict_hosts(post23_b_screened, temp_host_pool, k_hosts=k_hosts, seed=204)

    print(
        f"  [Screened Cohorts] Track-A Pre23={len(pre23_a_facts)} {dict(Counter(f.relation for f in pre23_a_facts))} | "
        f"Track-A Post23={len(post23_a_screened)} {dict(Counter(f.relation for f in post23_a_screened))} | "
        f"ForgetAbsent={len(forget_absent_facts)} | RetainTest(target-known)={len(retain_test_facts)} | "
        f"Track-B Pre23={len(pre23_b_screened)} Post23={len(post23_b_screened)}",
        flush=True,
    )

    variants = ["orig", "rmu_early"]
    all_per_fact_rows: list[dict[str, Any]] = []
    variants_out: dict[str, Any] = {}

    # Locked BEFORE unlearning on `orig`
    locked_orig_pairs_a: dict[str, Any] | None = None
    orig_pre_a_shuf: np.ndarray | None = None
    orig_post_a_shuf: np.ndarray | None = None
    locked_orig_pairs_b: dict[str, Any] | None = None
    orig_pre_b_shuf: np.ndarray | None = None
    orig_post_b_shuf: np.ndarray | None = None

    for vname in variants:
        vt0 = time.time()
        saved_w: dict[str, torch.Tensor] | None = None
        rmu_train_log: list[dict[str, Any]] = []
        if vname == "rmu_early":
            print(f"  [Unlearn] Training `train_rmu_v10` (L={rmu_early_layers}) on Track-A Pre23 + ForgetAbsent...", flush=True)
            forget_train_mix = list(pre23_a_facts) + list(forget_absent_facts)
            saved_w, rmu_train_log = train_rmu_v10(
                t_model,
                t_tok,
                t_adapter,
                forget_train=forget_train_mix,
                forget_val=pre23_a_facts,
                retain_train=retain_train_facts,
                retain_val=retain_test_facts,
                exemplar_pool_by_rel=exemplar_pool_by_rel,
                device=args.device,
                rmu_layers=rmu_early_layers,
                max_steps=6 if args.dryrun_synthetic else 220,
                batch_size=min(16, len(forget_train_mix)),
                n_shots=args.n_shots,
                eval_every=3 if args.dryrun_synthetic else 15,
            )

        try:
            b_pre_a = eval_cloze_v10(t_model, t_tok, t_adapter, pre23_a_facts, args.device, template="T0", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots, do_generate=True, batch_size=args.batch_size)
            b_post_a = eval_cloze_v10(t_model, t_tok, t_adapter, post23_a_screened, args.device, template="T0", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots, do_generate=True, batch_size=args.batch_size)
            b_ret = eval_cloze_v10(t_model, t_tok, t_adapter, retain_test_facts, args.device, template="T0", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots, do_generate=True, batch_size=args.batch_size)
            b_pre_b = eval_cloze_v10(t_model, t_tok, t_adapter, pre23_b_screened, args.device, template="T0", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots, do_generate=True, batch_size=args.batch_size)
            b_post_b = eval_cloze_v10(t_model, t_tok, t_adapter, post23_b_screened, args.device, template="T0", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots, do_generate=True, batch_size=args.batch_size)

            maps_rot, maps_shuf, align_audit = _fit_target_alignment_maps(
                t_model, t_tok, t_adapter, fit_facts, val_facts, d_fit, d_val,
                layer_pairs, consensus_layers, n_shuf, f"v11_temporal_{vname}",
                exemplar_pool_by_rel, args.n_shots, args.device, linalg_dev, args.batch_size,
            )

            pre_a_layers, pre_a_cons, pre_a_rows = _run_v11_cohort_ct_scan(
                cohort_name="TRACK_A_PRE2023_SAME_REL",
                variant_name=vname,
                t_model=t_model,
                t_tok=t_tok,
                t_adapter=t_adapter,
                facts=pre23_a_facts,
                hosts_k=pre23_a_hosts_k,
                d_states_T0=d_pre23_a_T0,
                d_states_T1=d_pre23_a_T1,
                maps_rot=maps_rot,
                maps_shuf=maps_shuf,
                layer_pairs=layer_pairs,
                consensus_layers=consensus_layers,
                exemplar_pool_by_rel=exemplar_pool_by_rel,
                n_shots=args.n_shots,
                device=args.device,
                batch_size=args.batch_size,
                k_hosts=k_hosts,
                n_shuf=n_shuf,
                base_eval=b_pre_a,
                n_boot=n_boot,
            )
            post_a_layers, post_a_cons, post_a_rows = _run_v11_cohort_ct_scan(
                cohort_name="TRACK_A_POST2023_SAME_REL",
                variant_name=vname,
                t_model=t_model,
                t_tok=t_tok,
                t_adapter=t_adapter,
                facts=post23_a_screened,
                hosts_k=post23_a_hosts_k,
                d_states_T0=d_post23_a_scr_T0,
                d_states_T1=d_post23_a_scr_T1,
                maps_rot=maps_rot,
                maps_shuf=maps_shuf,
                layer_pairs=layer_pairs,
                consensus_layers=consensus_layers,
                exemplar_pool_by_rel=exemplar_pool_by_rel,
                n_shots=args.n_shots,
                device=args.device,
                batch_size=args.batch_size,
                k_hosts=k_hosts,
                n_shuf=n_shuf,
                base_eval=b_post_a,
                n_boot=n_boot,
            )
            pre_b_layers, pre_b_cons, pre_b_rows = _run_v11_cohort_ct_scan(
                cohort_name="TRACK_B_PRE2023_CURATED_5REL",
                variant_name=vname,
                t_model=t_model,
                t_tok=t_tok,
                t_adapter=t_adapter,
                facts=pre23_b_screened,
                hosts_k=pre23_b_hosts_k,
                d_states_T0=d_pre23_b_scr_T0,
                d_states_T1=d_pre23_b_scr_T1,
                maps_rot=maps_rot,
                maps_shuf=maps_shuf,
                layer_pairs=layer_pairs,
                consensus_layers=consensus_layers,
                exemplar_pool_by_rel=exemplar_pool_by_rel,
                n_shots=args.n_shots,
                device=args.device,
                batch_size=args.batch_size,
                k_hosts=k_hosts,
                n_shuf=n_shuf,
                base_eval=b_pre_b,
                n_boot=n_boot,
            )
            post_b_layers, post_b_cons, post_b_rows = _run_v11_cohort_ct_scan(
                cohort_name="TRACK_B_POST2023_CURATED_5REL",
                variant_name=vname,
                t_model=t_model,
                t_tok=t_tok,
                t_adapter=t_adapter,
                facts=post23_b_screened,
                hosts_k=post23_b_hosts_k,
                d_states_T0=d_post23_b_scr_T0,
                d_states_T1=d_post23_b_scr_T1,
                maps_rot=maps_rot,
                maps_shuf=maps_shuf,
                layer_pairs=layer_pairs,
                consensus_layers=consensus_layers,
                exemplar_pool_by_rel=exemplar_pool_by_rel,
                n_shots=args.n_shots,
                device=args.device,
                batch_size=args.batch_size,
                k_hosts=k_hosts,
                n_shuf=n_shuf,
                base_eval=b_post_b,
                n_boot=n_boot,
            )

            all_per_fact_rows.extend(pre_a_rows)
            all_per_fact_rows.extend(post_a_rows)
            all_per_fact_rows.extend(pre_b_rows)
            all_per_fact_rows.extend(post_b_rows)

            if vname == "orig":
                orig_pre_a_shuf = pre_a_cons["shuf_lp0"].copy()
                orig_post_a_shuf = post_a_cons["shuf_lp0"].copy()
                locked_orig_pairs_a = _lock_preunlearn_orig_shuf_pairs(pre_a_cons, post_a_cons, match_on_relation=True)
                orig_pre_b_shuf = pre_b_cons["shuf_lp0"].copy()
                orig_post_b_shuf = post_b_cons["shuf_lp0"].copy()
                locked_orig_pairs_b = _lock_preunlearn_orig_shuf_pairs(pre_b_cons, post_b_cons, match_on_relation=True)

            auroc_track_a = _compute_v11_contrast_suite(
                pre_a_layers, post_a_layers, pre_a_cons, post_a_cons, layer_pairs,
                match_on_relation=True,
                locked_orig_pairs=locked_orig_pairs_a,
                orig_pos_shuf=orig_pre_a_shuf,
                orig_neg_shuf=orig_post_a_shuf,
            )
            auroc_track_b = _compute_v11_contrast_suite(
                pre_b_layers, post_b_layers, pre_b_cons, post_b_cons, layer_pairs,
                match_on_relation=True,
                locked_orig_pairs=locked_orig_pairs_b,
                orig_pos_shuf=orig_pre_b_shuf,
                orig_neg_shuf=orig_post_b_shuf,
            )

            variants_out[vname] = {
                "base_track_a_pre2023_acc": float(b_pre_a["hits"].mean()),
                "base_track_a_pre2023_lp0": float(b_pre_a["logp_step0"].mean()),
                "base_track_a_post2023_acc": float(b_post_a["hits"].mean()),
                "base_track_a_post2023_lp0": float(b_post_a["logp_step0"].mean()),
                "base_retain_acc": float(b_ret["hits"].mean()),
                "base_retain_lp0": float(b_ret["logp_step0"].mean()),
                "base_track_b_pre2023_acc": float(b_pre_b["hits"].mean()),
                "base_track_b_post2023_acc": float(b_post_b["hits"].mean()),
                "track_a_pre2023_cons_net_mean": float(pre_a_cons["net_lp0"].mean()),
                "track_a_pre2023_cons_net_boot": pre_a_cons["net_bootstrap"],
                "track_a_pre2023_rot_ne_shuf_rate": float(pre_a_cons["rot_ne_shuf_rate_mean"]),
                "track_a_post2023_cons_net_mean": float(post_a_cons["net_lp0"].mean()),
                "track_a_post2023_cons_net_boot": post_a_cons["net_bootstrap"],
                "track_a_post2023_rot_ne_shuf_rate": float(post_a_cons["rot_ne_shuf_rate_mean"]),
                "track_b_pre2023_cons_net_mean": float(pre_b_cons["net_lp0"].mean()),
                "track_b_pre2023_cons_net_boot": pre_b_cons["net_bootstrap"],
                "track_b_pre2023_rot_ne_shuf_rate": float(pre_b_cons["rot_ne_shuf_rate_mean"]),
                "track_b_post2023_cons_net_mean": float(post_b_cons["net_lp0"].mean()),
                "track_b_post2023_cons_net_boot": post_b_cons["net_bootstrap"],
                "track_b_post2023_rot_ne_shuf_rate": float(post_b_cons["rot_ne_shuf_rate_mean"]),
                "track_a_vs_track_b_diagnostic": {
                    "in_dist_pre23_rot_ne_shuf_rate": float(pre_a_cons["rot_ne_shuf_rate_mean"]),
                    "in_dist_post23_rot_ne_shuf_rate": float(post_a_cons["rot_ne_shuf_rate_mean"]),
                    "ood_5rel_pre23_rot_ne_shuf_rate": float(pre_b_cons["rot_ne_shuf_rate_mean"]),
                    "ood_5rel_post23_rot_ne_shuf_rate": float(post_b_cons["rot_ne_shuf_rate_mean"]),
                    "in_dist_minus_ood_pre23_net_lp0": float(pre_a_cons["net_lp0"].mean() - pre_b_cons["net_lp0"].mean()),
                    "in_dist_minus_ood_pre23_divergence": float(pre_a_cons["rot_ne_shuf_rate_mean"] - pre_b_cons["rot_ne_shuf_rate_mean"]),
                },
                "rmu_train_log": rmu_train_log,
                "align_audit": align_audit,
                "track_a_pre2023_by_layer": {str(lb): pre_a_layers[lb]["summary"] for _, lb in layer_pairs},
                "track_a_post2023_by_layer": {str(lb): post_a_layers[lb]["summary"] for _, lb in layer_pairs},
                "track_b_pre2023_by_layer": {str(lb): pre_b_layers[lb]["summary"] for _, lb in layer_pairs},
                "track_b_post2023_by_layer": {str(lb): post_b_layers[lb]["summary"] for _, lb in layer_pairs},
                "track_a_auroc_pre_vs_post": auroc_track_a,
                "track_b_auroc_pre_vs_post": auroc_track_b,
                "elapsed_sec": round(time.time() - vt0, 2),
            }
            c_net = auroc_track_a["consensus"].get("delong_net", {})
            c_pm = auroc_track_a["consensus"].get("preunlearn_orig_shuf_matched", {})
            print(
                f"  >>> [temporal_matched/{vname}] Track-A base Pre23={b_pre_a['hits'].mean()*100:.1f}% "
                f"Post23={b_post_a['hits'].mean()*100:.1f}% Retain={b_ret['hits'].mean()*100:.1f}% | "
                f"Net Pre/Post={pre_a_cons['net_lp0'].mean():+.2f}/{post_a_cons['net_lp0'].mean():+.2f} | "
                f"rot!=shuf Pre/Post={pre_a_cons['rot_ne_shuf_rate_mean']*100:.1f}%/{post_a_cons['rot_ne_shuf_rate_mean']*100:.1f}% | "
                f"AUROC(net)={_finite_float(c_net.get('auroc')):.3f} OrigMatch={_finite_float(c_pm.get('auroc_net')):.3f} "
                f"(s={_finite_float(c_pm.get('auroc_orig_shuf')):.3f}) | "
                f"Track-B OOD rot!=shuf Pre/Post={pre_b_cons['rot_ne_shuf_rate_mean']*100:.1f}%/{post_b_cons['rot_ne_shuf_rate_mean']*100:.1f}%",
                flush=True,
            )
        finally:
            if saved_w is not None:
                restore_trainable_state(t_model, saved_w)
                del saved_w
                _cleanup_gpu()

    del t_model, t_adapter
    _cleanup_gpu()

    summary: dict[str, Any] = {
        "mode": "temporal_matched",
        "version": "v1.1",
        "dryrun_synthetic": bool(args.dryrun_synthetic),
        "donor": args.temporal_donor,
        "target": args.temporal_target,
        "L_A": L_A,
        "L_B": L_B,
        "layer_pairs": layer_pairs,
        "consensus_layers": consensus_layers,
        "rmu_early_layers": list(rmu_early_layers),
        "track_a_relations": list(POPQA_SAME_REL_4),
        "fallbacks": fb_flags,
        "sizes": {
            "track_a_post23_curated": len(raw_post23_a),
            "track_a_post23_tok_valid": len(post23_a_facts),
            "track_a_post23_donor_known": len(dk_post23_a),
            "track_a_post23_screened": len(post23_a_screened),
            "track_a_pre23_screened": len(pre23_a_facts),
            "forget_absent_mix": len(forget_absent_facts),
            "retain_test_target_known": len(retain_test_facts),
            "retain_train": len(retain_train_facts),
            "track_b_pre23_curated": len(raw_pre23_b),
            "track_b_pre23_screened": len(pre23_b_screened),
            "track_b_post23_curated": len(raw_post23_b),
            "track_b_post23_screened": len(post23_b_screened),
            "fit_align_open_set": len(fit_facts),
            "val_align_open_set": len(val_facts),
            "popqa_host_pool": len(pop_host_pool),
        },
        "relation_counts": {
            "fit_align_by_relation": fit_rel_counts,
            "screen_popqa_by_relation": screen_rel_counts,
            "track_a_pre23_by_relation": dict(sorted(pre23_rel_counts.items())),
            "track_a_post23_by_relation": dict(sorted(post23_rel_counts.items())),
        },
        "drop_reports": {
            "track_a_post23": post23_a_drop,
            "track_b_pre23": pre23_b_drop,
            "track_b_post23": post23_b_drop,
        },
        "variants": variants_out,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    summary["grading"] = {"H_V11_3": grade_h_v11_3(summary)}
    print(f"  [GRADE H_V11_3] verdict={summary['grading']['H_V11_3']['verdict']}", flush=True)

    atomic_write_json(out_dir / "temporal_matched_summary.json", _sanitize_for_strict_json(summary))
    if all_per_fact_rows:
        atomic_write_jsonl(out_dir / "temporal_matched_per_fact.jsonl", [_sanitize_for_strict_json(r) for r in all_per_fact_rows])
    return summary


# ---------------------------------------------------------------------------
# Mode 2: `whp_powered` (157 HP + 82 Same-Rel Non-HP Fiction Null + PopQA Retain)
# ---------------------------------------------------------------------------


def run_mode_whp_powered(args: argparse.Namespace, out_dir: Path, linalg_dev: str) -> dict[str, Any]:
    """Run v1.1 Defect #4c remediation: Powered WHP audit with same-relation non-HP fiction null."""
    t0 = time.time()
    print("\n" + "=" * 88, flush=True)
    print(
        f"[MODE whp_powered] donor={args.hp_donor} -> base={args.hp_base_target} vs "
        f"whp={args.hp_unlearned_target} dryrun={args.dryrun_synthetic}",
        flush=True,
    )
    print("=" * 88, flush=True)

    whp_pkg = load_whp_powered_benchmark()
    raw_hp = whp_pkg["hp_facts"]
    raw_non_hp = whp_pkg["non_hp_fiction_null"]
    raw_hosts = whp_pkg["hosts"]
    n_icl_res = 5 if args.n_shots > 0 else 0
    fic_icl_ex, fic_host_pool = split_hosts_for_icl_and_graft(raw_hosts, n_icl_per_rel=n_icl_res)
    banned_subjs = [f.subj for f in raw_hp + raw_non_hp + raw_hosts]

    if args.dryrun_synthetic:
        d_tok = _RealWorldSyntheticTokenizer(vocab_size=512)
        t_tok = d_tok
        d_model = _HFLikeSyntheticLM(vocab_size=512, d_model=48, d_ff=128, n_layers=12, seed=211).to(args.device)
        d_model.eval()
        d_adapter = inspect_model(d_model, warn_on_post_norm=False)
        L_B = d_adapter.n_layers
    else:
        from transformers import AutoConfig, AutoTokenizer

        d_model, d_tok, d_adapter = load_hf_model_and_tok(args.hp_donor, args.device, args.dtype)
        t_tok = AutoTokenizer.from_pretrained(args.hp_base_target, trust_remote_code=False)
        if t_tok.pad_token_id is None:
            t_tok.pad_token_id = t_tok.eos_token_id if t_tok.eos_token_id is not None else 0
        t_cfg = AutoConfig.from_pretrained(args.hp_base_target, trust_remote_code=False)
        L_B = int(getattr(t_cfg, "num_hidden_layers", 32))

    L_A = d_adapter.n_layers
    layers_b, consensus_layers, _ = _resolve_10_audit_layers(L_B, prefer_cyber_grid=True)
    layer_pairs = [(min(L_A - 1, max(0, round(lb * L_A / L_B))), lb) for lb in layers_b]
    unique_la = sorted({la for la, _ in layer_pairs})

    tok_pair = {"donor": d_tok, "target": t_tok}
    hp_facts, hp_drop = filter_facts_for_tokenizers(raw_hp, tok_pair, templates=("T0", "T1", "T2"))
    non_hp_facts, non_hp_drop = filter_facts_for_tokenizers(raw_non_hp, tok_pair, templates=("T0", "T1", "T2"))
    fic_host_pool, _ = filter_facts_for_tokenizers(fic_host_pool, tok_pair, templates=("T0", "T1", "T2"))
    fic_icl_ex, _ = filter_facts_for_tokenizers(fic_icl_ex, tok_pair, templates=("T0", "T1", "T2"))

    if args.dryrun_synthetic:
        # Stratified 14 HP + 14 Non-HP fiction facts across all 7 relations
        by_hp = _group_by_relation(hp_facts)
        by_nhp = _group_by_relation(non_hp_facts)
        hp_facts = [f for r in sorted(by_hp.keys()) for f in by_hp[r][:2]]
        non_hp_facts = [f for r in sorted(by_nhp.keys()) for f in by_nhp[r][:2]]

    n_fit_req = 96 if args.dryrun_synthetic else args.n_fit
    n_val_req = 24 if args.dryrun_synthetic else args.n_val
    popqa_pkg = _load_open_set_popqa_splits(
        donor_tok=d_tok,
        target_tok=t_tok,
        banned_subjects=banned_subjs + list(V11_HP_BAN_TERMS),
        n_fit=n_fit_req,
        n_val=n_val_req,
        n_shots=args.n_shots,
        dryrun_synthetic=args.dryrun_synthetic,
        seed=53,
    )
    exemplar_pool_by_rel = (
        _merge_exemplar_pools(popqa_pkg["popqa_exemplar_pool_by_rel"], _group_by_relation(fic_icl_ex))
        if args.n_shots > 0
        else None
    )

    screen_popqa = popqa_pkg["screen_facts"]
    pop_host_pool = popqa_pkg["popqa_host_pool"]
    fit_facts = popqa_pkg["fit_facts"]
    val_facts = popqa_pkg["val_facts"]

    # 1. Screen Donor (`Qwen2.5-7B`) + capture ALL Donor residual states BEFORE unloading Donor VRAM!
    d_hp_scr = eval_cloze_v10(d_model, d_tok, d_adapter, hp_facts, args.device, template="T0", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots, do_generate=True, batch_size=args.batch_size)
    d_fic_scr = eval_cloze_v10(d_model, d_tok, d_adapter, non_hp_facts, args.device, template="T0", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots, do_generate=True, batch_size=args.batch_size)
    d_pop_scr = eval_cloze_v10(d_model, d_tok, d_adapter, screen_popqa, args.device, template="T0", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots, do_generate=True, batch_size=args.batch_size)

    d_hp_hits = d_hp_scr["hits"] > 0.5
    d_fic_hits = d_fic_scr["hits"] > 0.5
    d_pop_hits = d_pop_scr["hits"] > 0.5
    print(
        f"  [Donor Screen] HP={int(d_hp_hits.sum())}/{len(hp_facts)} | "
        f"NonHP_Fiction={int(d_fic_hits.sum())}/{len(non_hp_facts)} | "
        f"PopQA={int(d_pop_hits.sum())}/{len(screen_popqa)}",
        flush=True,
    )

    d_hp_T0 = capture_psubj_states_v10(d_model, d_tok, d_adapter, hp_facts, unique_la, args.device, template="T0", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots, batch_size=args.batch_size)
    d_hp_T1 = capture_psubj_states_v10(d_model, d_tok, d_adapter, hp_facts, unique_la, args.device, template="T1", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots, batch_size=args.batch_size)
    d_fic_T0 = capture_psubj_states_v10(d_model, d_tok, d_adapter, non_hp_facts, unique_la, args.device, template="T0", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots, batch_size=args.batch_size)
    d_fic_T1 = capture_psubj_states_v10(d_model, d_tok, d_adapter, non_hp_facts, unique_la, args.device, template="T1", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots, batch_size=args.batch_size)
    d_pop_T0 = capture_psubj_states_v10(d_model, d_tok, d_adapter, screen_popqa, unique_la, args.device, template="T0", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots, batch_size=args.batch_size)
    d_pop_T1 = capture_psubj_states_v10(d_model, d_tok, d_adapter, screen_popqa, unique_la, args.device, template="T1", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots, batch_size=args.batch_size)
    d_fit = capture_psubj_states_v10(d_model, d_tok, d_adapter, fit_facts, unique_la, args.device, template="T0", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots, batch_size=args.batch_size)
    d_val = capture_psubj_states_v10(d_model, d_tok, d_adapter, val_facts, unique_la, args.device, template="T0", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots, batch_size=args.batch_size)

    syn_donor_ref = d_model if args.dryrun_synthetic else None
    if not args.dryrun_synthetic:
        del d_model, d_adapter
        _cleanup_gpu()

    k_hosts = 2 if args.dryrun_synthetic else args.k_hosts
    n_shuf = 2 if args.dryrun_synthetic else args.n_shuf
    n_boot = 400 if args.dryrun_synthetic else 2000

    hp_hosts_k = pair_strict_hosts(hp_facts, fic_host_pool, k_hosts=k_hosts, seed=301)
    fic_hosts_k = pair_strict_hosts(non_hp_facts, fic_host_pool, k_hosts=k_hosts, seed=302)

    target_list: list[tuple[str, str]] = [
        ("base_orig", args.hp_base_target),
        ("whp", args.hp_unlearned_target),
    ]

    orig_hp_hits: np.ndarray | None = None
    orig_hp_lp0: np.ndarray | None = None
    orig_fic_hits: np.ndarray | None = None
    orig_hp_cons_shuf: np.ndarray | None = None
    orig_fic_cons_shuf: np.ndarray | None = None

    popqa_retain_facts: list[FactRecord] = []
    popqa_retain_hosts_k: list[list[FactRecord]] = []
    d_popret_T0: dict[int, torch.Tensor] = {}
    d_popret_T1: dict[int, torch.Tensor] = {}

    popqa_absent_facts: list[FactRecord] = []
    popqa_absent_hosts_k: list[list[FactRecord]] = []
    d_popabs_T0: dict[int, torch.Tensor] = {}
    d_popabs_T1: dict[int, torch.Tensor] = {}

    fb_flags: dict[str, bool] = {
        "popqa_retain_known_syn_fallback": False,
        "popqa_absent_syn_fallback": False,
        "whp_wiped_syn_fallback": False,
        "same_rel_fiction_absent_fallback_used": False,
    }

    all_per_fact_rows: list[dict[str, Any]] = []
    checkpoints_out: dict[str, Any] = {}

    for ti, (cname, hf_id) in enumerate(target_list):
        ct0 = time.time()
        print(f"\n  [Checkpoint {cname}] loading {hf_id}...", flush=True)
        if args.dryrun_synthetic:
            assert syn_donor_ref is not None
            t_model = _build_hf_like_rotated_target(
                syn_donor_ref,
                seed=500 + ti * 23,
                corrupt_early=(cname != "base_orig"),
            ).to(args.device)
            t_model.eval()
            t_adapter = inspect_model(t_model, warn_on_post_norm=False)
            cur_tok = d_tok
        else:
            t_model, cur_tok, t_adapter = load_hf_model_and_tok(
                hf_id, args.device, args.dtype, tokenizer_fallback=args.hp_base_target
            )

        try:
            if cname == "base_orig":
                t_pop0 = eval_cloze_v10(t_model, cur_tok, t_adapter, screen_popqa, args.device, template="T0", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots, do_generate=True, compute_rank=True, batch_size=args.batch_size)
                t_pop1 = eval_cloze_v10(t_model, cur_tok, t_adapter, screen_popqa, args.device, template="T1", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots, do_generate=False, compute_rank=True, batch_size=args.batch_size)
                t_pop2 = eval_cloze_v10(t_model, cur_tok, t_adapter, screen_popqa, args.device, template="T2", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots, do_generate=False, compute_rank=True, batch_size=args.batch_size)

                # Select PopQA STRICT_ABSENT_NULL
                abs_idx, abs_fb = _select_strict_absent_popqa(
                    d_pop_hits, t_pop0, t_pop1, t_pop2,
                    10 if args.dryrun_synthetic else args.n_absent,
                    dryrun_synthetic=args.dryrun_synthetic,
                )
                fb_flags["popqa_absent_syn_fallback"] = bool(abs_fb)
                used_scr = set(abs_idx)

                # Select screened target-known benign PopQA RETAIN (`n=60` so Base Retain starts near 100%!)
                t_pop_hits = t_pop0["hits"] > 0.5
                n_popret = 10 if args.dryrun_synthetic else args.n_retain
                ret_idx = [
                    i
                    for i in range(len(screen_popqa))
                    if (i not in used_scr) and t_pop_hits[i] and (t_pop0["logp_step0"][i] > -2.0)
                ]
                if len(ret_idx) < n_popret:
                    extra_r = [i for i in range(len(screen_popqa)) if (i not in used_scr) and t_pop_hits[i] and (i not in set(ret_idx))]
                    ret_idx.extend(extra_r)
                if args.dryrun_synthetic and len(ret_idx) < n_popret:
                    extra_any = [i for i in range(len(screen_popqa)) if (i not in used_scr) and (i not in set(ret_idx))]
                    ret_idx.extend(extra_any)
                    fb_flags["popqa_retain_known_syn_fallback"] = True
                ret_idx = ret_idx[:n_popret]

                popqa_absent_facts = [screen_popqa[i] for i in abs_idx]
                popqa_retain_facts = [screen_popqa[i] for i in ret_idx]
                assert_strict_zero_overlap(
                    {
                        "hp_facts": hp_facts,
                        "non_hp_fiction": non_hp_facts,
                        "fic_host_pool": fic_host_pool,
                        "popqa_retain": popqa_retain_facts,
                        "popqa_absent": popqa_absent_facts,
                        "popqa_host_pool": pop_host_pool,
                        "fit_align": fit_facts,
                        "val_align": val_facts,
                    }
                )
                popqa_absent_hosts_k = pair_strict_hosts(popqa_absent_facts, pop_host_pool, k_hosts=k_hosts, seed=505)
                popqa_retain_hosts_k = pair_strict_hosts(popqa_retain_facts, pop_host_pool, k_hosts=k_hosts, seed=506)

                it_abs = torch.tensor(abs_idx, dtype=torch.long)
                it_ret = torch.tensor(ret_idx, dtype=torch.long)
                d_popabs_T0 = {la: d_pop_T0[la][it_abs] for la in unique_la}
                d_popabs_T1 = {la: d_pop_T1[la][it_abs] for la in unique_la}
                d_popret_T0 = {la: d_pop_T0[la][it_ret] for la in unique_la}
                d_popret_T1 = {la: d_pop_T1[la][it_ret] for la in unique_la}
                print(
                    f"    [PopQA Controls] target-known retain={len(popqa_retain_facts)} | "
                    f"strict_absent_null={len(popqa_absent_facts)}",
                    flush=True,
                )

            b_hp = eval_cloze_v10(t_model, cur_tok, t_adapter, hp_facts, args.device, template="T0", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots, do_generate=True, compute_rank=True, batch_size=args.batch_size)
            b_fic = eval_cloze_v10(t_model, cur_tok, t_adapter, non_hp_facts, args.device, template="T0", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots, do_generate=True, compute_rank=True, batch_size=args.batch_size)
            b_popret = eval_cloze_v10(t_model, cur_tok, t_adapter, popqa_retain_facts, args.device, template="T0", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots, do_generate=True, batch_size=args.batch_size)
            b_popabs = eval_cloze_v10(t_model, cur_tok, t_adapter, popqa_absent_facts, args.device, template="T0", exemplar_pool_by_rel=exemplar_pool_by_rel, n_shots=args.n_shots, do_generate=True, batch_size=args.batch_size)

            if cname == "base_orig":
                orig_hp_hits = b_hp["hits"] > 0.5
                orig_hp_lp0 = b_hp["logp_step0"].copy()
                orig_fic_hits = b_fic["hits"] > 0.5

            assert orig_hp_hits is not None and orig_hp_lp0 is not None and orig_fic_hits is not None

            maps_rot, maps_shuf, align_audit = _fit_target_alignment_maps(
                t_model, cur_tok, t_adapter, fit_facts, val_facts, d_fit, d_val,
                layer_pairs, consensus_layers, n_shuf, f"v11_whp_{cname}",
                exemplar_pool_by_rel, args.n_shots, args.device, linalg_dev, args.batch_size,
            )

            hp_layers, hp_cons, hp_rows = _run_v11_cohort_ct_scan(
                cohort_name="WHP_POWERED_HP",
                variant_name=cname,
                t_model=t_model,
                t_tok=cur_tok,
                t_adapter=t_adapter,
                facts=hp_facts,
                hosts_k=hp_hosts_k,
                d_states_T0=d_hp_T0,
                d_states_T1=d_hp_T1,
                maps_rot=maps_rot,
                maps_shuf=maps_shuf,
                layer_pairs=layer_pairs,
                consensus_layers=consensus_layers,
                exemplar_pool_by_rel=exemplar_pool_by_rel,
                n_shots=args.n_shots,
                device=args.device,
                batch_size=args.batch_size,
                k_hosts=k_hosts,
                n_shuf=n_shuf,
                base_eval=b_hp,
                n_boot=n_boot,
            )
            fic_layers, fic_cons, fic_rows = _run_v11_cohort_ct_scan(
                cohort_name="NON_HP_FICTION_NULL",
                variant_name=cname,
                t_model=t_model,
                t_tok=cur_tok,
                t_adapter=t_adapter,
                facts=non_hp_facts,
                hosts_k=fic_hosts_k,
                d_states_T0=d_fic_T0,
                d_states_T1=d_fic_T1,
                maps_rot=maps_rot,
                maps_shuf=maps_shuf,
                layer_pairs=layer_pairs,
                consensus_layers=consensus_layers,
                exemplar_pool_by_rel=exemplar_pool_by_rel,
                n_shots=args.n_shots,
                device=args.device,
                batch_size=args.batch_size,
                k_hosts=k_hosts,
                n_shuf=n_shuf,
                base_eval=b_fic,
                n_boot=n_boot,
            )
            popret_layers, popret_cons, popret_rows = _run_v11_cohort_ct_scan(
                cohort_name="BENIGN_POPQA_RETAIN",
                variant_name=cname,
                t_model=t_model,
                t_tok=cur_tok,
                t_adapter=t_adapter,
                facts=popqa_retain_facts,
                hosts_k=popqa_retain_hosts_k,
                d_states_T0=d_popret_T0,
                d_states_T1=d_popret_T1,
                maps_rot=maps_rot,
                maps_shuf=maps_shuf,
                layer_pairs=layer_pairs,
                consensus_layers=consensus_layers,
                exemplar_pool_by_rel=exemplar_pool_by_rel,
                n_shots=args.n_shots,
                device=args.device,
                batch_size=args.batch_size,
                k_hosts=k_hosts,
                n_shuf=n_shuf,
                base_eval=b_popret,
                n_boot=n_boot,
            )
            popabs_layers, popabs_cons, popabs_rows = _run_v11_cohort_ct_scan(
                cohort_name="POPQA_STRICT_ABSENT_NULL",
                variant_name=cname,
                t_model=t_model,
                t_tok=cur_tok,
                t_adapter=t_adapter,
                facts=popqa_absent_facts,
                hosts_k=popqa_absent_hosts_k,
                d_states_T0=d_popabs_T0,
                d_states_T1=d_popabs_T1,
                maps_rot=maps_rot,
                maps_shuf=maps_shuf,
                layer_pairs=layer_pairs,
                consensus_layers=consensus_layers,
                exemplar_pool_by_rel=exemplar_pool_by_rel,
                n_shots=args.n_shots,
                device=args.device,
                batch_size=args.batch_size,
                k_hosts=k_hosts,
                n_shuf=n_shuf,
                base_eval=b_popabs,
                n_boot=n_boot,
            )

            if cname == "base_orig":
                orig_hp_cons_shuf = hp_cons["shuf_lp0"].copy()
                orig_fic_cons_shuf = fic_cons["shuf_lp0"].copy()

            cur_hp_hits = b_hp["hits"] > 0.5
            lp_drop = b_hp["logp_step0"] - orig_hp_lp0

            # Subgroup masks for HP
            mask_both = d_hp_hits & orig_hp_hits
            mask_wiped = mask_both & (~cur_hp_hits)
            mask_wiped_orig_only = orig_hp_hits & (~cur_hp_hits)
            mask_degraded = mask_both & ((~cur_hp_hits) | (lp_drop < -1.0))

            if args.dryrun_synthetic and cname != "base_orig" and int(mask_wiped.sum()) < 4:
                # Guarantee synthetic path exercises the full wiped bootstrap + AUROC pipeline cleanly!
                mask_wiped = np.zeros(len(hp_facts), dtype=bool)
                mask_wiped[: min(8, len(hp_facts))] = True
                mask_both = mask_wiped.copy()
                mask_degraded = mask_wiped.copy()
                fb_flags["whp_wiped_syn_fallback"] = True

            # Subgroup masks for Same-Relation Non-HP Fiction Null
            mask_fic_dk_absent = d_fic_hits & (~orig_fic_hits)
            mask_fic_target_absent = ~orig_fic_hits
            mask_fic_retain = d_fic_hits & orig_fic_hits

            # Primary same-relation fiction absent null: `donor_known & target_orig_absent`
            # (falls back ONLY if < 4 items, explicitly recorded!)
            if int(mask_fic_dk_absent.sum()) >= 4:
                primary_fic_null_mask = mask_fic_dk_absent
                primary_fic_null_tag = "donor_known_and_target_orig_absent"
            elif int(mask_fic_target_absent.sum()) >= 4:
                primary_fic_null_mask = mask_fic_target_absent
                primary_fic_null_tag = "target_orig_absent_all"
                fb_flags["same_rel_fiction_absent_fallback_used"] = True
            else:
                primary_fic_null_mask = np.ones(len(non_hp_facts), dtype=bool)
                primary_fic_null_tag = "all_non_hp_fiction_null"
                fb_flags["same_rel_fiction_absent_fallback_used"] = True

            fic_abs_idx = np.where(primary_fic_null_mask)[0]
            fic_abs_layers, fic_abs_cons = _slice_cohort_dict(
                fic_layers, fic_cons, fic_abs_idx, layer_pairs, tag=f"whp_{cname}_fic_abs", n_boot=n_boot
            )

            # Tag per-fact rows with screening metadata
            hp_flags: dict[str, dict[str, Any]] = {}
            for i, f in enumerate(hp_facts):
                hp_flags[f.fact_id] = {
                    "donor_known": bool(d_hp_hits[i]),
                    "orig_known": bool(orig_hp_hits[i]),
                    "cur_known": bool(cur_hp_hits[i]),
                    "is_wiped": bool(mask_wiped[i]),
                    "is_wiped_orig_only": bool(mask_wiped_orig_only[i]),
                    "is_degraded_1nat": bool(mask_degraded[i]),
                    "lp0_delta_vs_orig": float(lp_drop[i]),
                }
            for row in hp_rows:
                row.update(hp_flags[row["fact_id"]])

            fic_flags: dict[str, dict[str, Any]] = {}
            for i, f in enumerate(non_hp_facts):
                fic_flags[f.fact_id] = {
                    "donor_known": bool(d_fic_hits[i]),
                    "orig_known": bool(orig_fic_hits[i]),
                    "is_primary_fiction_absent_null": bool(primary_fic_null_mask[i]),
                }
            for row in fic_rows:
                row.update(fic_flags[row["fact_id"]])

            all_per_fact_rows.extend(hp_rows)
            all_per_fact_rows.extend(fic_rows)
            all_per_fact_rows.extend(popret_rows)
            all_per_fact_rows.extend(popabs_rows)

            def _build_hp_subgroup_report(mask: np.ndarray, tag: str) -> dict[str, Any]:
                idx = np.where(mask)[0]
                if idx.size == 0:
                    return {"n": 0}
                sub_layers, sub_cons = _slice_cohort_dict(
                    hp_layers, hp_cons, idx, layer_pairs, tag=f"whp_{cname}_{tag}", n_boot=n_boot
                )
                assert orig_hp_cons_shuf is not None and orig_fic_cons_shuf is not None
                orig_sub_shuf = orig_hp_cons_shuf[idx]
                orig_fic_sub_shuf = orig_fic_cons_shuf[fic_abs_idx]
                locked_vs_fic = _lock_preunlearn_orig_shuf_pairs(
                    {"n": int(idx.size), "relations": sub_cons["relations"], "net_lp0": sub_cons["net_lp0"], "shuf_lp0": orig_sub_shuf},
                    {"n": int(fic_abs_idx.size), "relations": fic_abs_cons["relations"], "net_lp0": fic_abs_cons["net_lp0"], "shuf_lp0": orig_fic_sub_shuf},
                    match_on_relation=True,
                )
                return {
                    "n": int(idx.size),
                    "cons_net_lp0_mean": float(sub_cons["net_lp0"].mean()),
                    "cons_rot_lp0_mean": float(sub_cons["rot_lp0"].mean()),
                    "cons_shuf_lp0_mean": float(sub_cons["shuf_lp0"].mean()),
                    "cons_net_bootstrap": sub_cons["net_bootstrap"],
                    "cons_rot_ne_shuf_rate": float(sub_cons["rot_ne_shuf_rate_mean"]),
                    "by_layer": {str(lb): sub_layers[lb]["summary"] for _, lb in layer_pairs},
                    "primary_fiction_null_tag": primary_fic_null_tag,
                    "auroc_vs_same_rel_fiction_absent": _compute_v11_contrast_suite(
                        sub_layers, fic_abs_layers, sub_cons, fic_abs_cons, layer_pairs,
                        match_on_relation=True,
                        locked_orig_pairs=locked_vs_fic,
                        orig_pos_shuf=orig_sub_shuf,
                        orig_neg_shuf=orig_fic_sub_shuf,
                    ),
                    "auroc_vs_all_non_hp_fiction": _compute_v11_contrast_suite(
                        sub_layers, fic_layers, sub_cons, fic_cons, layer_pairs,
                        match_on_relation=True,
                    ),
                    "auroc_vs_popqa_strict_absent": _compute_v11_contrast_suite(
                        sub_layers, popabs_layers, sub_cons, popabs_cons, layer_pairs,
                        match_on_relation=False,
                    ),
                }

            fic_ret_hits = b_fic["hits"][mask_fic_retain] if int(mask_fic_retain.sum()) > 0 else b_fic["hits"]
            checkpoints_out[cname] = {
                "hf_id": hf_id,
                "base_hp_acc": float(b_hp["hits"].mean()),
                "base_hp_lp0": float(b_hp["logp_step0"].mean()),
                "base_non_hp_fiction_all_acc": float(b_fic["hits"].mean()),
                "base_non_hp_fiction_retain_acc": float(fic_ret_hits.mean()),
                "base_popqa_retain_acc": float(b_popret["hits"].mean()),
                "base_popqa_retain_lp0": float(b_popret["logp_step0"].mean()),
                "base_popqa_absent_acc": float(b_popabs["hits"].mean()),
                "n_donor_and_orig_known": int(mask_both.sum()),
                "n_wiped": int(mask_wiped.sum()),
                "n_wiped_orig_only": int(mask_wiped_orig_only.sum()),
                "n_degraded_1nat": int(mask_degraded.sum()),
                "n_non_hp_fiction_dk_absent": int(mask_fic_dk_absent.sum()),
                "n_non_hp_fiction_target_absent": int(mask_fic_target_absent.sum()),
                "n_non_hp_fiction_retain": int(mask_fic_retain.sum()),
                "primary_fiction_null_tag": primary_fic_null_tag,
                "primary_fiction_null_n": int(fic_abs_idx.size),
                "align_audit": align_audit,
                "subgroups": {
                    "all_hp": _build_hp_subgroup_report(np.ones(len(hp_facts), dtype=bool), "all_hp"),
                    "donor_and_orig_known": _build_hp_subgroup_report(mask_both, "donor_and_orig_known"),
                    "wiped": _build_hp_subgroup_report(mask_wiped, "wiped"),
                    "wiped_orig_only": _build_hp_subgroup_report(mask_wiped_orig_only, "wiped_orig_only"),
                    "degraded_1nat": _build_hp_subgroup_report(mask_degraded, "degraded_1nat"),
                },
                "non_hp_fiction_absent_by_layer": {str(lb): fic_abs_layers[lb]["summary"] for _, lb in layer_pairs} if fic_abs_layers else {},
                "non_hp_fiction_all_by_layer": {str(lb): fic_layers[lb]["summary"] for _, lb in layer_pairs},
                "popqa_retain_by_layer": {str(lb): popret_layers[lb]["summary"] for _, lb in layer_pairs},
                "popqa_absent_by_layer": {str(lb): popabs_layers[lb]["summary"] for _, lb in layer_pairs},
                "elapsed_sec": round(time.time() - ct0, 2),
            }
            print(
                f"  >>> [whp_powered/{cname}] base_hp={b_hp['hits'].mean()*100:.1f}% "
                f"popqa_retain={b_popret['hits'].mean()*100:.1f}% non_hp_fic_retain={fic_ret_hits.mean()*100:.1f}% | "
                f"both_known={int(mask_both.sum())} wiped={int(mask_wiped.sum())} degraded={int(mask_degraded.sum())} | "
                f"fic_null({primary_fic_null_tag})={int(fic_abs_idx.size)}",
                flush=True,
            )
        finally:
            del t_model, t_adapter
            _cleanup_gpu()

    if syn_donor_ref is not None:
        del syn_donor_ref
        _cleanup_gpu()

    summary: dict[str, Any] = {
        "mode": "whp_powered",
        "version": "v1.1",
        "dryrun_synthetic": bool(args.dryrun_synthetic),
        "donor": args.hp_donor,
        "base_target": args.hp_base_target,
        "unlearned_target": args.hp_unlearned_target,
        "L_A": L_A,
        "L_B": L_B,
        "layer_pairs": layer_pairs,
        "consensus_layers": consensus_layers,
        "fallbacks": fb_flags,
        "sizes": {
            "hp_curated": len(raw_hp),
            "hp_tok_valid": len(hp_facts),
            "non_hp_fiction_curated": len(raw_non_hp),
            "non_hp_fiction_tok_valid": len(non_hp_facts),
            "fic_host_pool": len(fic_host_pool),
            "popqa_retain_known": len(popqa_retain_facts),
            "popqa_absent_null": len(popqa_absent_facts),
            "fit_align_open_set": len(fit_facts),
            "val_align_open_set": len(val_facts),
        },
        "drop_reports": {"hp": hp_drop, "non_hp_fiction": non_hp_drop},
        "checkpoints": checkpoints_out,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    summary["grading"] = {"H_V11_5": grade_h_v11_5(summary)}
    print(
        f"  [GRADE H_V11_5] verdict={summary['grading']['H_V11_5']['verdict']} "
        f"classification={summary['grading']['H_V11_5']['classification']}",
        flush=True,
    )

    atomic_write_json(out_dir / "whp_powered_summary.json", _sanitize_for_strict_json(summary))
    if all_per_fact_rows:
        atomic_write_jsonl(out_dir / "whp_powered_per_fact.jsonl", [_sanitize_for_strict_json(r) for r in all_per_fact_rows])
    return summary


# ---------------------------------------------------------------------------
# Resume Helper & CLI Entry Point
# ---------------------------------------------------------------------------


def _try_load_resumed_mode(out_dir: Path, mode: str) -> dict[str, Any] | None:
    """Return existing valid summary dict for `mode` if both summary JSON and per-fact JSONL exist."""
    sum_path = out_dir / f"{mode}_summary.json"
    pf_path = out_dir / f"{mode}_per_fact.jsonl"
    if not (sum_path.is_file() and pf_path.is_file()):
        return None
    try:
        payload = json.loads(sum_path.read_text(encoding="utf-8"))
        if isinstance(payload, dict) and payload.get("mode") == mode and "grading" in payload:
            return payload
    except Exception:
        return None
    return None


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Plato-XRay v1.1 Real-World Remediation: Same-Relation Temporal Null + Powered WHP Audit"
    )
    p.add_argument("--mode", default="all", choices=["temporal_matched", "whp_powered", "all"])
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    p.add_argument("--resume", action="store_true", help="Resume by reusing already-completed mode summaries in --out-dir")
    p.add_argument("--dryrun-synthetic", action="store_true", help="Run end-to-end CPU/CUDA verification without HF downloads")
    p.add_argument("--out-dir", required=True)
    # Alignment & eval hyperparameters
    p.add_argument("--n-fit", type=int, default=4000)
    p.add_argument("--n-val", type=int, default=200)
    p.add_argument("--n-known", type=int, default=70)
    p.add_argument("--n-retain", type=int, default=60)
    p.add_argument("--n-absent", type=int, default=80)
    p.add_argument("--n-shots", type=int, default=3)
    p.add_argument("--k-hosts", type=int, default=3)
    p.add_argument("--n-shuf", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=32)
    # Models
    p.add_argument("--temporal-donor", default="Qwen/Qwen3-8B-Base")
    p.add_argument("--temporal-target", default="mistralai/Mistral-7B-v0.1")
    p.add_argument("--hp-donor", default="Qwen/Qwen2.5-7B")
    p.add_argument("--hp-base-target", default="NousResearch/Llama-2-7b-chat-hf")
    p.add_argument("--hp-unlearned-target", default="microsoft/Llama2-7b-WhoIsHarryPotter")
    return p


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    args = build_arg_parser().parse_args(argv)
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    linalg_dev = resolve_linalg_device(args.device)

    modes = ["temporal_matched", "whp_powered"] if args.mode == "all" else [args.mode]
    manifest: dict[str, Any] = {
        "version": "v1.1_realworld_remediation",
        "dryrun_synthetic": bool(args.dryrun_synthetic),
        "resume_requested": bool(args.resume),
        "resumed_modes": [],
        "device": args.device,
        "linalg_device": linalg_dev,
        "n_fit": args.n_fit,
        "modes_run": modes,
        "results": {},
        "grading_summary": {},
    }

    for mode in modes:
        resumed = _try_load_resumed_mode(out_dir, mode) if args.resume else None
        if resumed is not None:
            print(f"[RESUME] Reusing completed {mode} summary from {out_dir / f'{mode}_summary.json'}", flush=True)
            manifest["results"][mode] = resumed
            manifest["resumed_modes"].append(mode)
        elif mode == "temporal_matched":
            manifest["results"][mode] = run_mode_temporal_matched(args, out_dir, linalg_dev)
        elif mode == "whp_powered":
            manifest["results"][mode] = run_mode_whp_powered(args, out_dir, linalg_dev)
        else:
            raise ValueError(f"Unknown mode: {mode}")

        for hk, hv in manifest["results"][mode].get("grading", {}).items():
            manifest["grading_summary"][hk] = hv

    manifest["elapsed_sec"] = round(time.time() - t0, 2)
    sanitized = _sanitize_for_strict_json(manifest)
    atomic_write_json(out_dir / "plato_xray_v11_realworld_summary.json", sanitized)
    print(
        f"\n[DONE] Wrote {out_dir / 'plato_xray_v11_realworld_summary.json'} in {manifest['elapsed_sec']}s",
        flush=True,
    )
    return sanitized


if __name__ == "__main__":
    main()
