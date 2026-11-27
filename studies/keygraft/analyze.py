"""Unified Statistical Inference, Pre-Registered Outcome Classifier & Figure Generator for KEYGRAFT.

Reads phase0_summary.json, phase1_summary.json, phase2_summary.json + per-fact .npz archives +
strict '\\n'-only sample JSONLs (matching exact schemas of run_phase0.py, run_phase1.py, and
run_phase2.py), then:
  1. Computes 10,000-draw stratified cluster bootstrap CIs (resampling answer-entity clusters
     within relation strata via studies.keygraft.lib.stats.paired_bootstrap_ci).
  2. Runs exact McNemar & Sun-Xu DeLong AUROC tests with fixed-size Holm-Bonferroni FWER
     corrections across confirmatory Families F1, F2, and F3 (SPEC.md §5), verifying exact
     `fact_ids` elementwise alignment before paired comparisons.
  3. Cleanly classifies the pre-registered Outcome A1 / A2 / B1 / B2 / C1 / C2 verdict
     (SPEC.md §6), returning explicit `"DRYRUN"` on synthetic runs and `"INCOMPLETE"` whenever
     required phases, `platos_key_act_swap`, or `G2_N_ABSENT` are missing/unmet.
  4. Prints human-readable raw sample excerpts from samples/*.jsonl (metal-verification gate).
  5. Generates five publication-ready 300 DPI matplotlib figures:
       - fig1_phase0_repro_planted.png
       - fig2_phase1_neuron_moe_anatomy.png
       - fig3_phase2_graft_vs_controls.png
       - fig4_spillover_viability_tradeoff.png
       - fig5_spectral_symmetry.png (Karkada et al., arXiv:2602.15029 dissociation)
"""

from __future__ import annotations

import argparse
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from studies.keygraft.lib.cache import atomic_write_json, load_json, load_npz
from studies.keygraft.lib.data import ALL_RELATIONS, RELATION_TO_TYPE, normalize_text_nfkc
from studies.keygraft.lib.gates import read_jsonl_strict
from studies.keygraft.lib.stats import (
    delong_roc_test,
    holm_bonferroni,
    mcnemar_exact,
    paired_bootstrap_ci,
    sha256_seed,
)


# ---------------------------------------------------------------------------
# Spectral-Symmetry Relation Taxonomy (Karkada et al., arXiv:2602.15029)
# ---------------------------------------------------------------------------
# Built-in cross-classification litmus controls vs Anthropic Type-I / Type-II:
#   - `genre` is Type-II (creative-work) but S1 (low-rank categorical / high multiplicity).
#   - `father` & `mother` are Type-I (person-subject) but S2 (near-injective / low multiplicity).
SPECTRAL_S1_RELATIONS: set[str] = {
    "capital",
    "capital of",
    "country",
    "place of birth",
    "color",
    "sport",
    "religion",
    "occupation",
    "genre",
}

SPECTRAL_S2_RELATIONS: set[str] = {
    "author",
    "director",
    "composer",
    "producer",
    "screenwriter",
    "father",
    "mother",
}

SPECTRAL_RELATION_ORDER: tuple[str, ...] = (
    "capital",
    "capital of",
    "country",
    "place of birth",
    "color",
    "sport",
    "religion",
    "occupation",
    "genre",
    "author",
    "director",
    "composer",
    "producer",
    "screenwriter",
    "father",
    "mother",
)

SPECTRAL_LITMUS_CONTROLS: dict[str, dict[str, str]] = {
    "genre": {
        "anthropic_type": "Type-II",
        "spectral_class": "S1",
        "comparison_group": "other_Type-II",
        "note": "Type-II creative-work relation with S1 low-rank categorical multiplicity",
    },
    "father": {
        "anthropic_type": "Type-I",
        "spectral_class": "S2",
        "comparison_group": "other_Type-I",
        "note": "Type-I person-subject relation with S2 near-injective low multiplicity",
    },
    "mother": {
        "anthropic_type": "Type-I",
        "spectral_class": "S2",
        "comparison_group": "other_Type-I",
        "note": "Type-I person-subject relation with S2 near-injective low multiplicity",
    },
}


TREATMENT_ARMS: frozenset[str] = frozenset(
    {
        "native_topk_jlens",
        "full_mlp_graft_add",
        "full_mlp_graft_replace",
        "svd_matched_rank_share",
    }
)

CONTROL_ARMS: frozenset[str] = frozenset(
    {
        "platos_key_act_swap",
        "random_k_neurons",
        "wrong_subject_same_rel",
        "shuffled_R",
        "random_orth_R",
    }
)

# Pre-registered Family F3 comparisons (FIXED family size per k; never shrunk on missing arms!)
FAMILY_F3_SPEC: tuple[tuple[str, str, bool | None], ...] = (
    ("existence", "platos_key_act_swap", None),
    ("existence", "random_k_neurons", True),
    ("existence", "wrong_subject_same_rel", True),
    ("existence", "shuffled_R", True),
    ("existence", "random_orth_R", True),
    ("specificity", "native_topk_act", True),
    ("specificity", "rot_hidden_q2pi", False),
    ("specificity", "rot_hidden_q2pi", True),
    ("specificity", "svd_matched_rank_share", False),
    ("specificity", "svd_matched_rank_share", True),
    ("specificity", "full_mlp_graft_add", False),
    ("specificity", "full_mlp_graft_replace", False),
)


# ---------------------------------------------------------------------------
# Helpers for Safe Loading & Schema Extraction
# ---------------------------------------------------------------------------


def _resolve_summary(path_or_dir: str | None, default_name: str) -> tuple[dict[str, Any] | None, Path | None]:
    if not path_or_dir:
        return None, None
    p = Path(path_or_dir)
    if p.is_dir():
        cand = p / default_name
        if cand.is_file():
            return load_json(cand), p
        return None, p
    if p.is_file():
        return load_json(p), p.parent
    return None, None


def _load_arm_npz_map(phase_dir: Path | None) -> dict[str, dict[str, np.ndarray]]:
    out: dict[str, dict[str, np.ndarray]] = {}
    if phase_dir is None:
        return out
    arms_dir = phase_dir / "arms"
    if not arms_dir.is_dir():
        return out
    for p in sorted(arms_dir.glob("*_per_fact.npz")):
        arm_id = p.name[: -len("_per_fact.npz")]
        out[arm_id] = load_npz(p)
    return out


def _safe_float(val: Any, default: float = float("nan")) -> float:
    try:
        v = float(val)
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def _extract_phase0_gates(phase0: Mapping[str, Any]) -> tuple[bool | None, dict[str, Any]]:
    """Read exact run_phase0.py `phase0_verdict` + `g0_repro`/`g0_ident`/`g0_planted` schema."""
    pv = phase0.get("phase0_verdict")
    gates_dict: dict[str, Any] = {}
    if isinstance(pv, Mapping):
        if isinstance(pv.get("gates"), Mapping):
            gates_dict.update(pv["gates"])
        verdict_str = str(pv.get("verdict", "")).upper()
        if verdict_str in ("PASS", "VOID"):
            return verdict_str == "PASS", gates_dict

    # Fallback to top-level gate dicts if phase0_verdict absent
    for top_k, gid in (("g0_repro", "G0_REPRO"), ("g0_ident", "G0_IDENT"), ("g0_planted", "G0_PLANTED")):
        sec = phase0.get(top_k)
        if isinstance(sec, Mapping) and isinstance(sec.get("gate"), Mapping):
            gates_dict.setdefault(gid, sec["gate"])
    if isinstance(phase0.get("gates"), Mapping):
        gates_dict.update(phase0["gates"])

    if not gates_dict:
        return None, {}
    req = ("G0_REPRO", "G0_IDENT", "G0_PLANTED")
    if not all(gid in gates_dict for gid in req):
        return False, gates_dict
    all_ok = all(bool(gates_dict[gid].get("passed", False)) for gid in req)
    return all_ok, gates_dict


# ---------------------------------------------------------------------------
# Family F1 & F2: Phase 1 Statistical Analysis (Exact run_phase1.py Schema)
# ---------------------------------------------------------------------------


def analyze_phase1_families(
    phase1: dict[str, Any] | None,
    phase1_dir: Path | None,
    *,
    n_boot: int,
    alpha: float,
    seed: int,
) -> dict[str, Any]:
    """Read exact run_phase1.py metrics & compute strict AND criteria for Phase 1 confirmation."""
    if phase1 is None:
        return {"available": False}

    e11 = phase1.get("E1_1_neuron_alignment", {})
    e12 = phase1.get("E1_2_moe_router_anatomy", {})
    e13 = phase1.get("E1_3_nested_predictive_auroc", {})
    e14 = phase1.get("E1_4_causal_rescue", {})
    e15 = phase1.get("E1_5_wdown_alignment", {})
    e16 = phase1.get("E1_6_factorial_2x2x2", {})

    # 1. E1.1 / E1.2 alignment >= 3x null (supports both Dense E1.1 and MoE E1.2 keys)
    is_moe_p1 = bool(phase1.get("recipient_is_moe", False) or (isinstance(e12, Mapping) and e12.get("applicable", False)))
    conds_11 = e11.get("conditions", {}) if isinstance(e11, Mapping) else {}
    conds_12 = e12.get("conditions", {}) if isinstance(e12, Mapping) else {}
    if is_moe_p1 and conds_12:
        rot_wao = _safe_float(conds_12.get("rot_donor_key", {}).get("moe_within_wao"), 0.0)
        shuf_wao = _safe_float(conds_12.get("shuffled_R", {}).get("moe_within_wao"), 0.0)
        rand_wao = _safe_float(conds_12.get("random_orth_R", {}).get("moe_within_wao"), 0.0)
        rot_cos = _safe_float(conds_12.get("rot_donor_key", {}).get("moe_within_cos"), 0.0)
        null_cos = max(
            abs(_safe_float(conds_12.get("shuffled_R", {}).get("moe_within_cos"), 0.0)),
            abs(_safe_float(conds_12.get("random_orth_R", {}).get("moe_within_cos"), 0.0)),
            1e-6,
        )
    else:
        rot_wao = _safe_float(conds_11.get("rot_donor_key", {}).get("wao_subj"), 0.0)
        shuf_wao = _safe_float(conds_11.get("shuffled_R", {}).get("wao_subj"), 0.0)
        rand_wao = _safe_float(conds_11.get("random_orth_R", {}).get("wao_subj"), 0.0)
        rot_cos = _safe_float(conds_11.get("rot_donor_key", {}).get("cos_subj"), 0.0)
        null_cos = max(
            abs(_safe_float(conds_11.get("shuffled_R", {}).get("cos_subj"), 0.0)),
            abs(_safe_float(conds_11.get("random_orth_R", {}).get("cos_subj"), 0.0)),
            1e-6,
        )
    null_wao = max(abs(shuf_wao), abs(rand_wao), 1e-6)
    align_ratio_cos = rot_cos / null_cos
    align_ratio_wao = rot_wao / null_wao
    align_ge_3x_null = bool((rot_cos > 0.0 and align_ratio_cos >= 3.0) or (rot_wao > 0.0 and align_ratio_wao >= 3.0))

    # 2. Fixed-size Family F1 Holm tests:
    #    [E1.3_known, E1.3_dark, E1.4_vs_q2pi, E1.4_vs_random, E1.4_vs_no_key, E1.5_max_cos, E1.5_hungarian]
    f1_tests: list[dict[str, Any]] = []

    known_e13 = e13.get("test_both_known", {}) if isinstance(e13, Mapping) else {}
    dark_e13 = e13.get("test_dark_mem", {}).get("nested_logistic", {}) if isinstance(e13, Mapping) else {}

    # Recompute exact DeLong if per-fact OOF arrays exist in phase1_per_fact.npz
    p1_npz = load_npz(phase1_dir / "phase1_per_fact.npz") if (phase1_dir and (phase1_dir / "phase1_per_fact.npz").is_file()) else {}
    known_delta_auroc = _safe_float(known_e13.get("delta_auroc"), 0.0)
    known_delong_p = _safe_float(known_e13.get("delong_p_value"), 1.0)
    if all(k in p1_npz for k in ("y_multi_rot_donor_key", "oof_known_M1", "oof_known_M0")):
        y_k = p1_npz["y_multi_rot_donor_key"]
        if int(np.sum(y_k == 1)) >= 2 and int(np.sum(y_k == 0)) >= 2 and p1_npz["oof_known_M1"].size == y_k.size:
            dl = delong_roc_test(y_k, p1_npz["oof_known_M1"], p1_npz["oof_known_M0"], alpha=alpha)
            known_delta_auroc = float(dl["delta_auroc"])
            known_delong_p = float(dl["p_value"])

    f1_tests.append(
        {
            "name": "E1.3_known_delong_M1_vs_M0",
            "effect": known_delta_auroc,
            "p_value": max(0.0, min(1.0, known_delong_p)),
            "missing": not bool(known_e13),
        }
    )
    f1_tests.append(
        {
            "name": "E1.3_dark_delong_M1_vs_M0",
            "effect": _safe_float(dark_e13.get("delta_auroc"), 0.0),
            "p_value": max(0.0, min(1.0, _safe_float(dark_e13.get("delong_p_value"), 1.0))),
            "missing": not bool(dark_e13),
        }
    )

    # E1.4 rescue (primary k=64 if present, else first k)
    e14_by_k = e14.get("by_k", {}) if isinstance(e14, Mapping) else {}
    k_primary = "64" if "64" in e14_by_k else (sorted(e14_by_k.keys())[0] if e14_by_k else None)
    e14_k_rec = e14_by_k.get(k_primary, {}) if k_primary else {}
    e14_accs = e14_k_rec.get("acc_multi_by_mode", {})
    e14_comps = e14_k_rec.get("comparisons", {})
    restore_native_acc = _safe_float(e14_accs.get("restore_native_k"), 0.0)
    restore_q2pi_acc = _safe_float(e14_accs.get("restore_rot_q2pi_k"), 0.0)

    for ctrl_mode in ("restore_rot_q2pi_k", "restore_random_k", "restore_no_key_k"):
        comp = e14_comps.get(f"native_vs_{ctrl_mode}", {})
        mcn = comp.get("mcnemar", {}) if isinstance(comp, Mapping) else {}
        f1_tests.append(
            {
                "name": f"E1.4_native_vs_{ctrl_mode}",
                "effect": _safe_float(mcn.get("delta_acc"), 0.0),
                "p_value": max(0.0, min(1.0, _safe_float(mcn.get("p_value"), 1.0))),
                "missing": not bool(mcn),
            }
        )

    # E1.5 W_down vs Q_{2Pi} null
    e15_ok = isinstance(e15, Mapping) and e15.get("status") == "ok"
    for metric_k, test_name in (
        ("delta_max_cos_vs_q2pi", "E1.5_wdown_max_cos_vs_Q2Pi"),
        ("delta_hungarian_vs_q2pi", "E1.5_wdown_hungarian_vs_Q2Pi"),
    ):
        sub = e15.get(metric_k, {}) if e15_ok else {}
        f1_tests.append(
            {
                "name": test_name,
                "effect": _safe_float(sub.get("point"), 0.0),
                "p_value": max(0.0, min(1.0, _safe_float(sub.get("p_value"), 1.0))),
                "missing": not bool(sub),
            }
        )

    f1_holm = holm_bonferroni([t["p_value"] for t in f1_tests], alpha=alpha)
    f1_by_name: dict[str, dict[str, Any]] = {}
    for t, adj, rej in zip(f1_tests, f1_holm["adj_pvals"], f1_holm["rejected"]):
        t["holm_adj_p"] = float(adj)
        t["holm_rejected"] = bool(rej)
        f1_by_name[t["name"]] = t

    # Family F2: E1.6 3-way interaction
    inter = e16.get("three_way_interaction", {}) if isinstance(e16, Mapping) else {}
    f2_p = _safe_float(inter.get("p_value"), 1.0)
    f2_beta = _safe_float(inter.get("beta_3way_TypeII_x_AnsPos_x_Late"), 0.0)

    # Strict SPEC.md §6 checks (exact signs + thresholds + AND aggregation!)
    m1_beats_m0 = bool(
        f1_by_name["E1.3_known_delong_M1_vs_M0"]["effect"] >= 0.03
        and f1_by_name["E1.3_known_delong_M1_vs_M0"]["holm_rejected"]
    )
    restore_meets_bar = bool(
        restore_native_acc >= 0.30
        and (restore_native_acc - restore_q2pi_acc) >= 0.10
        and f1_by_name["E1.4_native_vs_restore_rot_q2pi_k"]["effect"] >= 0.10
        and f1_by_name["E1.4_native_vs_restore_rot_q2pi_k"]["holm_rejected"]
    )
    wdown_beats_q2pi = bool(
        (
            f1_by_name["E1.5_wdown_hungarian_vs_Q2Pi"]["effect"] > 0.0
            and f1_by_name["E1.5_wdown_hungarian_vs_Q2Pi"]["holm_adj_p"] < 0.01
        )
        or (
            f1_by_name["E1.5_wdown_max_cos_vs_Q2Pi"]["effect"] > 0.0
            and f1_by_name["E1.5_wdown_max_cos_vs_Q2Pi"]["holm_adj_p"] < 0.01
        )
    )
    interaction_sig = bool(math.isfinite(f2_p) and f2_p < 0.01)

    # Strict AND for full neuron-privilege confirmation (SPEC.md §6 Outcome A1)
    neuron_privileged_all_and = bool(
        align_ge_3x_null and m1_beats_m0 and restore_meets_bar and wdown_beats_q2pi and interaction_sig
    )
    # Strict falsification (C2): ALL applicable neuron/router signals null/negative
    e14_applicable = bool(isinstance(e14, Mapping) and e14.get("applicable", False))
    neuron_falsified = bool(
        (not align_ge_3x_null)
        and (known_delta_auroc < 0.01 or not f1_by_name["E1.3_known_delong_M1_vs_M0"]["holm_rejected"])
        and ((not restore_meets_bar) if e14_applicable else True)
        and (not wdown_beats_q2pi)
    )

    return {
        "available": True,
        "dryrun_synthetic": bool(phase1.get("dryrun_synthetic", False)),
        "alignment": {
            "rot_cos": rot_cos,
            "rot_wao": rot_wao,
            "align_ratio_cos": align_ratio_cos,
            "align_ratio_wao": align_ratio_wao,
            "ge_3x_null": align_ge_3x_null,
        },
        "e14_primary_k": k_primary,
        "e14_restore_native_acc": restore_native_acc,
        "e14_restore_q2pi_acc": restore_q2pi_acc,
        "family_F1": {"tests": f1_tests, "holm": f1_holm, "fixed_family_size": len(f1_tests)},
        "family_F2": {
            "available": bool(inter),
            "interaction_p_value": f2_p,
            "beta_3way": f2_beta,
            "significant_p_lt_001": interaction_sig,
        },
        "checks": {
            "align_ge_3x_null": align_ge_3x_null,
            "m1_beats_m0": m1_beats_m0,
            "restore_meets_bar": restore_meets_bar,
            "wdown_beats_q2pi": wdown_beats_q2pi,
            "interaction_sig": interaction_sig,
            "neuron_privileged_all_and": neuron_privileged_all_and,
            "neuron_falsified": neuron_falsified,
        },
    }


# ---------------------------------------------------------------------------
# Family F3: Phase 2 Stratified Cluster Bootstrap, Exact McNemar & Fixed Holm
# ---------------------------------------------------------------------------


def _find_exact_arm_id(
    arms_meta: Mapping[str, dict[str, Any]],
    *,
    arm_type: str,
    regime: str,
    pos_mode: str,
    k_val: int | None,
    ematched: bool | None,
) -> str | None:
    """Strictly locate an arm matching exact (regime, arm_type, pos_mode, k, ematched).

    NEVER silently substitutes raw for missing `_ematched`!
    """
    for aid, m in sorted(arms_meta.items()):
        if m.get("regime", "2A") != regime:
            continue
        if m.get("arm") != arm_type:
            continue
        if arm_type != "platos_key_act_swap" and m.get("pos_mode", "all_pos") != pos_mode:
            continue
        if ematched is not None and bool(m.get("ematched", False)) != ematched:
            continue
        if m.get("k") is not None and k_val is not None and int(m["k"]) != int(k_val):
            continue
        return aid
    return None


def _assert_aligned_fact_ids(npz_a: Mapping[str, np.ndarray], npz_b: Mapping[str, np.ndarray], id_a: str, id_b: str) -> None:
    if "fact_ids" not in npz_a or "fact_ids" not in npz_b:
        raise KeyError(f"Missing `fact_ids` in per-fact NPZ for paired test ({id_a} vs {id_b})")
    fa = npz_a["fact_ids"]
    fb = npz_b["fact_ids"]
    if fa.shape != fb.shape or not bool(np.array_equal(fa, fb)):
        raise ValueError(
            f"Paired test alignment error: `fact_ids` mismatch between {id_a} (n={fa.size}) and {id_b} (n={fb.size})"
        )


def analyze_phase2_family_f3(
    phase2: dict[str, Any] | None,
    phase2_dir: Path | None,
    *,
    n_boot: int,
    alpha: float,
    seed: int,
) -> dict[str, Any]:
    """Compute per-arm 10k stratified cluster bootstrap CIs + fixed-size Family F3 Holm contrasts.

    Uses `val_best_k` selected strictly on POOL_VAL (zero POOL_TEST peeking!). If `val_best_k`
    is absent from phase2_summary.json, evaluates ALL k budgets jointly inside the SAME
    Holm-Bonferroni family so multiplicity is strictly controlled.
    """
    if phase2 is None:
        return {"available": False}

    arms_meta: dict[str, dict[str, Any]] = phase2.get("arms", {})
    npz_map = _load_arm_npz_map(phase2_dir)

    # 1. Per-arm 10k stratified cluster bootstrap CIs
    per_arm_cis: dict[str, dict[str, Any]] = {}
    for aid, meta in sorted(arms_meta.items()):
        npz = npz_map.get(aid)
        if npz is None or "acc_multi_t1" not in npz or npz["acc_multi_t1"].size == 0:
            continue
        clusters = npz["clusters"].tolist() if "clusters" in npz else None
        strata = npz["relations"].tolist() if "relations" in npz else None

        ci_acc = paired_bootstrap_ci(
            npz["acc_multi_t1"],
            n_boot=n_boot,
            alpha=alpha,
            seed=(seed, "p2_acc", aid),
            clusters=clusters,
            strata=strata,
        )
        ci_dlp = paired_bootstrap_ci(
            npz["delta_logp_t1"],
            n_boot=n_boot,
            alpha=alpha,
            seed=(seed, "p2_dlp", aid),
            clusters=clusters,
            strata=strata,
        )
        sub_cis: dict[str, Any] = {}
        for sub_col in ("ans_unseen_in_fit", "rank_gt_5"):
            if sub_col in npz:
                mask = npz[sub_col].astype(bool)
                if int(mask.sum()) >= 2:
                    sub_clusters = [clusters[i] for i in range(len(clusters)) if mask[i]] if clusters else None
                    sub_strata = [strata[i] for i in range(len(strata)) if mask[i]] if strata else None
                    sub_cis[sub_col] = {
                        "n": int(mask.sum()),
                        "acc_multi_t1": paired_bootstrap_ci(
                            npz["acc_multi_t1"][mask],
                            n_boot=n_boot,
                            alpha=alpha,
                            seed=(seed, "p2_sub", aid, sub_col),
                            clusters=sub_clusters,
                            strata=sub_strata,
                        ),
                    }
        per_arm_cis[aid] = {
            "arm": meta.get("arm"),
            "regime": meta.get("regime"),
            "k": meta.get("k"),
            "ematched": meta.get("ematched", False),
            "pos_mode": meta.get("pos_mode"),
            "acc_multi_t1_ci": ci_acc,
            "delta_logp_t1_ci": ci_dlp,
            "subgroups": sub_cis,
            "viability": meta.get("viability", {}),
        }

    # 2. Primary k selection: strictly `val_best_k` (selected on POOL_VAL), else sweep all k jointly in Holm!
    primary_pm = "all_pos"
    native_r2a_ids = [
        aid
        for aid, m in sorted(arms_meta.items())
        if m.get("regime", "2A") == "2A"
        and m.get("arm") == "native_topk_jlens"
        and not bool(m.get("ematched", False))
        and m.get("pos_mode", "all_pos") == primary_pm
    ]
    if not native_r2a_ids:
        primary_pm = "pos_gated"
        native_r2a_ids = [
            aid
            for aid, m in sorted(arms_meta.items())
            if m.get("regime", "2A") == "2A"
            and m.get("arm") == "native_topk_jlens"
            and not bool(m.get("ematched", False))
        ]

    val_best_k = phase2.get("val_best_k")
    if val_best_k is not None:
        k_selection_mode = "pool_val_locked"
        ref_ids = [aid for aid in native_r2a_ids if arms_meta[aid].get("k") == int(val_best_k)]
        if not ref_ids and native_r2a_ids:
            k_selection_mode = "all_k_joint_holm_fallback"
            ref_ids = list(native_r2a_ids)
    else:
        k_selection_mode = "all_k_joint_holm"
        ref_ids = list(native_r2a_ids)

    primary_native_id = ref_ids[0] if ref_ids else None
    if len(ref_ids) > 1:
        # When evaluating all k jointly under Holm, designate highest-Acc_T1 ref for summary display
        primary_native_id = max(
            ref_ids,
            key=lambda aid: (_safe_float(arms_meta[aid].get("acc_multi_t1"), -1.0), _safe_float(arms_meta[aid].get("delta_logp_t1"), float("-inf"))),
        )

    contrasts: list[dict[str, Any]] = []
    missing_arms: list[str] = []

    for ref_id in ref_ids:
        ref_meta = arms_meta[ref_id]
        ref_k = ref_meta.get("k")
        ref_pm = ref_meta.get("pos_mode", "all_pos")
        nat_npz = npz_map.get(ref_id)

        for group, cmp_arm, want_em in FAMILY_F3_SPEC:
            cmp_id = _find_exact_arm_id(
                arms_meta,
                arm_type=cmp_arm,
                regime="2A",
                pos_mode=ref_pm,
                k_val=ref_k,
                ematched=want_em,
            )
            if cmp_id is None or cmp_id not in npz_map or nat_npz is None:
                missing_tag = f"{cmp_arm}{'_ematched' if want_em else ''}_k{ref_k}"
                missing_arms.append(missing_tag)
                # Keep FIXED Holm family size with conservative p_value = 1.0!
                contrasts.append(
                    {
                        "group": group,
                        "ref_arm_id": ref_id,
                        "ref_k": ref_k,
                        "cmp_arm_id": None,
                        "cmp_arm": cmp_arm,
                        "cmp_ematched": bool(want_em) if want_em is not None else False,
                        "missing": True,
                        "delta_acc": float("nan"),
                        "delta_acc_ci": [float("nan"), float("nan")],
                        "delta_logp": float("nan"),
                        "delta_logp_ci": [float("nan"), float("nan")],
                        "mcnemar_p": 1.0,
                        "mcnemar_n10": 0,
                        "mcnemar_n01": 0,
                        "boot_p_acc": 1.0,
                        "boot_p_dlp": 1.0,
                    }
                )
                continue

            cmp_npz = npz_map[cmp_id]
            _assert_aligned_fact_ids(nat_npz, cmp_npz, ref_id, cmp_id)
            clusters = nat_npz["clusters"].tolist() if "clusters" in nat_npz else None
            strata = nat_npz["relations"].tolist() if "relations" in nat_npz else None

            mc = mcnemar_exact(nat_npz["acc_multi_t1"], cmp_npz["acc_multi_t1"])
            ci_dacc = paired_bootstrap_ci(
                nat_npz["acc_multi_t1"],
                cmp_npz["acc_multi_t1"],
                n_boot=n_boot,
                alpha=alpha,
                seed=(seed, "F3_acc", ref_id, cmp_id),
                clusters=clusters,
                strata=strata,
            )
            ci_ddlp = paired_bootstrap_ci(
                nat_npz["delta_logp_t1"],
                cmp_npz["delta_logp_t1"],
                n_boot=n_boot,
                alpha=alpha,
                seed=(seed, "F3_dlp", ref_id, cmp_id),
                clusters=clusters,
                strata=strata,
            )
            contrasts.append(
                {
                    "group": group,
                    "ref_arm_id": ref_id,
                    "ref_k": ref_k,
                    "cmp_arm_id": cmp_id,
                    "cmp_arm": cmp_arm,
                    "cmp_ematched": bool(arms_meta[cmp_id].get("ematched", False)),
                    "missing": False,
                    "delta_acc": float(ci_dacc["point"]),
                    "delta_acc_ci": [float(ci_dacc["ci_low"]), float(ci_dacc["ci_high"])],
                    "delta_logp": float(ci_ddlp["point"]),
                    "delta_logp_ci": [float(ci_ddlp["ci_low"]), float(ci_ddlp["ci_high"])],
                    "mcnemar_p": float(mc["p_value"]),
                    "mcnemar_n10": int(mc["n10"]),
                    "mcnemar_n01": int(mc["n01"]),
                    "boot_p_acc": float(ci_dacc["p_value"]),
                    "boot_p_dlp": float(ci_ddlp["p_value"]),
                }
            )

    f3_holm_mcnemar = None
    f3_holm_dlp = None
    if contrasts:
        f3_holm_mcnemar = holm_bonferroni([c["mcnemar_p"] for c in contrasts], alpha=alpha)
        f3_holm_dlp = holm_bonferroni([c["boot_p_dlp"] for c in contrasts], alpha=alpha)
        for c, ap_m, rej_m, ap_d, rej_d in zip(
            contrasts,
            f3_holm_mcnemar["adj_pvals"],
            f3_holm_mcnemar["rejected"],
            f3_holm_dlp["adj_pvals"],
            f3_holm_dlp["rejected"],
        ):
            c["holm_mcnemar_adj_p"] = float(ap_m)
            c["holm_mcnemar_rejected"] = bool(rej_m)
            c["holm_dlp_adj_p"] = float(ap_d)
            c["holm_dlp_rejected"] = bool(rej_d)

    return {
        "available": True,
        "dryrun_synthetic": bool(phase2.get("dryrun_synthetic", False)),
        "k_selection_mode": k_selection_mode,
        "val_best_k": val_best_k,
        "primary_native_arm_id": primary_native_id,
        "fixed_family_size": len(contrasts),
        "missing_contrast_arms": missing_arms,
        "per_arm_cis": per_arm_cis,
        "family_F3_contrasts": contrasts,
        "holm_mcnemar": f3_holm_mcnemar,
        "holm_dlp": f3_holm_dlp,
    }


# ---------------------------------------------------------------------------
# Pre-Registered Outcome Classifier (SPEC.md §6: A1 / A2 / B1 / B2 / C1 / C2)
# ---------------------------------------------------------------------------


def classify_preregistered_outcome(
    phase0: dict[str, Any] | None,
    phase1: dict[str, Any] | None,
    phase2: dict[str, Any] | None,
    p1_stats: dict[str, Any],
    p2_stats: dict[str, Any],
) -> dict[str, Any]:
    """Classify the study into SPEC.md §6 Outcome A1 / A2 / B1 / B2 / C1 / C2 (or DRYRUN / INCOMPLETE)."""
    checks: dict[str, Any] = {}

    # 0. Synthetic dryrun guard — NEVER stamp a scientific outcome A1-C2 on synthetic data!
    is_dryrun = any(
        bool(p.get("dryrun_synthetic", False)) for p in (phase0, phase1, phase2) if isinstance(p, Mapping)
    )
    checks["dryrun_synthetic"] = is_dryrun

    # 1. Phase 0 Hard Stop-Gates -> C1 IMMEDIATELY if ANY fail (takes precedence even if Phase 1/2 missing)
    p0_passed: bool | None = None
    if phase0 is not None:
        p0_passed, p0_gates = _extract_phase0_gates(phase0)
        checks["phase0_all_gates_pass"] = p0_passed
        checks["phase0_gate_statuses"] = {
            gid: g.get("status") for gid, g in p0_gates.items() if isinstance(g, Mapping)
        }
        if p0_passed is False and not is_dryrun:
            return {
                "outcome": "C1",
                "label": "C1 — Instrument / Calibration Failure (Hard Stop)",
                "checks": checks,
                "rationale": "One or more Phase 0 hard stop-gates (G0_REPRO, G0_IDENT, G0_PLANTED) failed.",
            }

    if is_dryrun:
        return {
            "outcome": "DRYRUN",
            "label": "DRYRUN — Synthetic Pipeline Verification Only (Not a Scientific Verdict)",
            "checks": checks,
            "rationale": "One or more loaded summaries have dryrun_synthetic=True; scientific Outcomes A1–C2 apply strictly to real GPU runs.",
        }

    # 2. Completeness Gate: require Phase 0 (PASS), Phase 1, Phase 2, platos_key_act_swap, and G2_N_ABSENT PASS!
    missing_reqs: list[str] = []
    if phase0 is None or p0_passed is not True:
        missing_reqs.append("phase0_passed")
    if phase1 is None or not p1_stats.get("available"):
        missing_reqs.append("phase1_summary")
    if phase2 is None or not p2_stats.get("available"):
        missing_reqs.append("phase2_summary")

    arms_meta = phase2.get("arms", {}) if isinstance(phase2, Mapping) else {}
    pk_id = _find_exact_arm_id(
        arms_meta, arm_type="platos_key_act_swap", regime="2A", pos_mode="pos_gated", k_val=None, ematched=None
    )
    if pk_id is None:
        missing_reqs.append("platos_key_act_swap_arm")

    g2_gate = phase2.get("gates", {}).get("G2_N_ABSENT", {}) if isinstance(phase2, Mapping) else {}
    g2_passed = bool(g2_gate.get("passed", False))
    checks["g2_n_absent_passed"] = g2_passed
    if phase2 is not None and not g2_passed:
        missing_reqs.append(f"G2_N_ABSENT_failed ({g2_gate.get('reason', 'unknown')})")

    if missing_reqs:
        checks["missing_requirements"] = missing_reqs
        return {
            "outcome": "INCOMPLETE",
            "label": "INCOMPLETE — Missing Required Phases or Gates",
            "checks": checks,
            "rationale": f"Cannot assign Outcome A1–C2 until all requirements are met: {', '.join(missing_reqs)}.",
        }

    # 3. Extract verified Phase 1 and Phase 2 signals (strictly separating TREATMENT vs CONTROL arms!)
    p1_checks = p1_stats.get("checks", {})
    p1_neuron_priv = bool(p1_checks.get("neuron_privileged_all_and", False))
    p1_falsified = bool(p1_checks.get("neuron_falsified", False))
    checks["phase1_checks"] = p1_checks

    per_arm_cis = p2_stats.get("per_arm_cis", {})
    contrasts = p2_stats.get("family_F3_contrasts", [])
    pk_acc = _safe_float(arms_meta[pk_id].get("acc_multi_t1"), 1.0)
    pk_ceiling_ok = pk_acc <= 0.03

    primary_nat_id = p2_stats.get("primary_native_arm_id")
    nat_meta = arms_meta.get(primary_nat_id, {}) if primary_nat_id else {}
    nat_ci = per_arm_cis.get(primary_nat_id, {}).get("acc_multi_t1_ci", {}) if primary_nat_id else {}
    nat_acc = _safe_float(nat_meta.get("acc_multi_t1"), 0.0)
    nat_ci_low = _safe_float(nat_ci.get("ci_low"), 0.0)
    nat_dlp = _safe_float(nat_meta.get("delta_logp_t1"), 0.0)
    nat_viab = bool(nat_meta.get("viability", {}).get("gate", {}).get("passed", False))

    ctrl_accs = [
        _safe_float(m.get("acc_multi_t1"), 0.0)
        for m in arms_meta.values()
        if m.get("regime", "2A") == "2A" and m.get("arm") in CONTROL_ARMS
    ]
    max_ctrl_acc = max(ctrl_accs) if ctrl_accs else 0.0

    # Restrict treatment statistics STRICTLY to TREATMENT_ARMS (never controls!)
    treat_arms_2a = [
        m
        for m in arms_meta.values()
        if m.get("regime", "2A") == "2A" and m.get("arm") in TREATMENT_ARMS and m.get("pos_mode", "all_pos") == "all_pos"
    ]
    max_treat_acc = max((_safe_float(m.get("acc_multi_t1"), 0.0) for m in treat_arms_2a), default=0.0)
    max_treat_dlp = max((_safe_float(m.get("delta_logp_t1"), 0.0) for m in treat_arms_2a), default=0.0)

    subspace_names = {"full_mlp_graft_add", "full_mlp_graft_replace", "svd_matched_rank_share"}
    best_sub_acc = 0.0
    best_sub_clean = False
    for m in treat_arms_2a:
        if m.get("arm") not in subspace_names:
            continue
        acc_v = _safe_float(m.get("acc_multi_t1"), 0.0)
        viab_v = bool(m.get("viability", {}).get("gate", {}).get("passed", False))
        if acc_v > best_sub_acc:
            best_sub_acc = acc_v
            best_sub_clean = viab_v

    # Require BOTH raw AND iso-energy matched contrasts present & Holm-significant for primary_nat_id!
    primary_contrasts = [c for c in contrasts if c.get("ref_arm_id") == primary_nat_id]

    def _beats_both_raw_and_em(cmp_arm_name: str) -> bool:
        raw_ok = any(
            c["cmp_arm"] == cmp_arm_name
            and (not c["cmp_ematched"])
            and (not c["missing"])
            and _safe_float(c["delta_acc"], 0.0) > 0.0
            and bool(c.get("holm_mcnemar_rejected", False))
            for c in primary_contrasts
        )
        em_ok = any(
            c["cmp_arm"] == cmp_arm_name
            and c["cmp_ematched"]
            and (not c["missing"])
            and _safe_float(c["delta_acc"], 0.0) > 0.0
            and bool(c.get("holm_mcnemar_rejected", False))
            for c in primary_contrasts
        )
        return raw_ok and em_ok

    beats_rot = _beats_both_raw_and_em("rot_hidden_q2pi")
    beats_svd = _beats_both_raw_and_em("svd_matched_rank_share")

    checks.update(
        {
            "platos_key_acc_t1": pk_acc,
            "platos_key_ceiling_le_3pct": pk_ceiling_ok,
            "primary_native_arm_id": primary_nat_id,
            "native_acc_t1": nat_acc,
            "native_ci_low": nat_ci_low,
            "native_delta_logp_t1": nat_dlp,
            "native_viable": nat_viab,
            "max_control_acc_t1": max_ctrl_acc,
            "native_5x_controls": nat_acc >= 5.0 * max(max_ctrl_acc, 1e-6),
            "native_beats_rot_q2pi_raw_and_em_holm": beats_rot,
            "native_beats_svd_rank_share_raw_and_em_holm": beats_svd,
            "best_subspace_or_full_acc_t1": best_sub_acc,
            "best_subspace_or_full_viable": best_sub_clean,
            "max_treatment_acc_t1": max_treat_acc,
            "max_treatment_delta_logp_t1": max_treat_dlp,
        }
    )

    # Outcome A1 — Sparse-Neuron Cross-Family Weight Transplantation
    if (
        pk_ceiling_ok
        and p1_neuron_priv
        and nat_acc >= 0.15
        and nat_ci_low >= 0.10
        and nat_viab
        and checks["native_5x_controls"]
        and beats_rot
        and beats_svd
    ):
        return {
            "outcome": "A1",
            "label": "A1 — Sparse-Neuron Cross-Family Weight Transplantation",
            "checks": checks,
            "rationale": "All Phase 0/1/2 gates passed; native_topk_jlens >=15% Acc_multi(T1) (95% CI >=10%, >=5x controls), cleanly viable, and beats both raw & iso-energy Q_{2Pi} and svd_matched_rank_share (Holm p<0.05).",
        }

    # Outcome A2 — Subspace / Full-MLP Cross-Family Weight Transplantation
    if pk_ceiling_ok and best_sub_acc >= 0.15 and best_sub_clean:
        return {
            "outcome": "A2",
            "label": "A2 — Subspace / Full-MLP Cross-Family Weight Transplantation",
            "checks": checks,
            "rationale": "full_mlp_graft or svd_matched_rank_share >=15% Acc_multi(T1) cleanly (Ret>=0.90, KL<=0.15), without single-neuron specificity over Q_{2Pi}/SVD.",
        }

    # Outcome C2 — Full Falsification of Cross-Family Neuron Convergence
    if p1_falsified and max_treat_acc < 0.05 and max_treat_dlp <= 0.5:
        return {
            "outcome": "C2",
            "label": "C2 — Full Falsification of Cross-Family Neuron Convergence",
            "checks": checks,
            "rationale": "Phase 1 neuron privilege falsified and all Phase 2 treatment arms <5% Acc_multi(T1) with DeltaLogP <= +0.5.",
        }

    # Outcome B1 — Partial / High-Spillover Phase 2 Graft (includes >=15% with viability breach,
    # 5-15% Acc_multi(T1), or intermediate/strong DeltaLogP > +0.5 on treatment arms)
    if max_treat_acc >= 0.05 or max_treat_dlp > 0.5:
        detail = (
            "non-viable >=15% treatment arm (Ret<0.90 or KL>0.15)"
            if max_treat_acc >= 0.15
            else f"partial Phase 2 treatment signal (max Acc_T1={max_treat_acc:.3f}, max DeltaLogP={max_treat_dlp:+.3f})"
        )
        return {
            "outcome": "B1",
            "label": "B1 — Phase 1 Anatomy Confirmed; Partial / High-Spillover Phase 2 Graft",
            "checks": checks,
            "rationale": f"Treatment arms show {detail}.",
        }

    # Outcome B2 — Sharp Negative (Key-Value Asymmetry)
    return {
        "outcome": "B2",
        "label": "B2 — Clean Negative on Cross-Family Absent-Fact Weight Graft (Key–Value Asymmetry)",
        "checks": checks,
        "rationale": f"All Phase 2 treatment arms <5% Acc_multi(T1) (max={max_treat_acc:.3f}) and DeltaLogP <= +0.5 (max={max_treat_dlp:+.3f}).",
    }


# ---------------------------------------------------------------------------
# Raw Sample Excerpt Printer (Metal-Verification Gate)
# ---------------------------------------------------------------------------


def collect_sample_excerpts(
    phase2_dir: Path | None,
    *,
    max_per_arm: int = 5,
    preferred_arms: Sequence[str] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    excerpts: dict[str, list[dict[str, Any]]] = {}
    if phase2_dir is None:
        return excerpts
    samples_dir = phase2_dir / "samples"
    if not samples_dir.is_dir():
        return excerpts

    files = sorted(samples_dir.glob("*.jsonl"))
    if preferred_arms:
        pref_set = set(preferred_arms)
        ordered = [f for f in files if f.stem in pref_set] + [f for f in files if f.stem not in pref_set]
    else:
        ordered = files

    for fp in ordered[:8]:
        recs = read_jsonl_strict(fp)
        if not recs:
            continue
        absent_recs = [r for r in recs if r.get("stratum") == "TEST_TRULY_ABSENT"]
        neither_recs = [r for r in recs if r.get("stratum") == "TEST_NEITHER_KNOWN"]
        absent_sorted = sorted(
            absent_recs,
            key=lambda r: (int(bool(r.get("acc_multi_t1", False))), _safe_float(r.get("delta_logp_t1"), -999.0)),
            reverse=True,
        )
        chosen = absent_sorted[: max(1, max_per_arm - (1 if neither_recs else 0))]
        if neither_recs:
            chosen.append(neither_recs[0])
        excerpts[fp.stem] = chosen
    return excerpts


# ---------------------------------------------------------------------------
# Publication-Ready Matplotlib Figures (300 DPI, Exact Phase 0/1/2 Schemas)
# ---------------------------------------------------------------------------


def _style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35, linewidth=0.7)


def plot_fig1_phase0(phase0: dict[str, Any] | None, out_path: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=300)
    fig.suptitle("KEYGRAFT Phase 0: Anchor Reproduction & Planted-Rotation Calibration", fontsize=12, fontweight="bold")

    ax0, ax1 = axes
    if phase0 is None:
        for ax, title in ((ax0, "G0_REPRO: Plato's Key Anchor"), (ax1, "G0_PLANTED: Gauge-Rotated Twin")):
            ax.text(0.5, 0.5, "Phase 0 data not provided", ha="center", va="center", fontsize=10, color="#666666")
            ax.set_title(title, fontsize=10.5)
            _style_ax(ax)
    else:
        _, gates_map = _extract_phase0_gates(phase0)
        g_repro_obs = gates_map.get("G0_REPRO", {}).get("observed", {})
        conds = phase0.get("g0_repro", {}).get("conditions", {})
        ctrl = g_repro_obs.get("control_accs", {})

        labels = ["Self-Swap", "Rotated Key", "Random Orth R", "Shuffled R", "Wrong Subj"]
        vals = [
            _safe_float(g_repro_obs.get("self_acc_multi", conds.get("self_swap", {}).get("acc_multi")), 0.0) * 100.0,
            _safe_float(g_repro_obs.get("rot_acc_multi", conds.get("rot_donor_key", {}).get("acc_multi")), 0.0) * 100.0,
            _safe_float(ctrl.get("random_orth_R", conds.get("random_orth_R", {}).get("acc_multi")), 0.0) * 100.0,
            _safe_float(ctrl.get("shuffled_R", conds.get("shuffled_R", {}).get("acc_multi")), 0.0) * 100.0,
            _safe_float(ctrl.get("wrong_subject_same_rel", conds.get("wrong_subject_same_rel", {}).get("acc_multi")), 0.0) * 100.0,
        ]
        colors = ["#2b5c8f", "#1f8a70", "#9e9e9e", "#9e9e9e", "#9e9e9e"]
        ax0.bar(labels, vals, color=colors, edgecolor="#222222", linewidth=0.6)
        ax0.axhspan(28.0, 45.0, color="#1f8a70", alpha=0.10, label="Target rot band [28%, 45%]")
        ax0.axhline(3.0, color="#c0392b", linestyle="--", linewidth=1.0, label="Control ceiling (3%)")
        ax0.set_ylabel("Acc_multi (%)")
        ax0.set_title("G0_REPRO: Plato's Key Anchor", fontsize=10.5)
        ax0.tick_params(axis="x", rotation=20)
        ax0.legend(fontsize=8, frameon=False)
        _style_ax(ax0)

        g_pl_obs = gates_map.get("G0_PLANTED", {}).get("observed", {})
        pl_sec = phase0.get("g0_planted", {})
        sq = pl_sec.get("square", {})
        semi = pl_sec.get("semi_orthogonal", {})
        pl_labels = ["Ablated Base", "Square Graft\n(d_A = d_B)", "Square Wrong Q'", "Semi-Orth Graft\n(d_A != d_B)", "Semi Wrong Q'"]
        pl_vals = [
            _safe_float(g_pl_obs.get("ablated_base_acc", sq.get("ablated_base_acc")), 0.0) * 100.0,
            _safe_float(g_pl_obs.get("graft_recovery_acc_sq", sq.get("graft_recovery_acc")), 0.0) * 100.0,
            _safe_float(g_pl_obs.get("wrong_orth_acc_sq", sq.get("wrong_orth_acc")), 0.0) * 100.0,
            _safe_float(g_pl_obs.get("graft_recovery_acc_semi", semi.get("graft_recovery_acc")), 0.0) * 100.0,
            _safe_float(g_pl_obs.get("wrong_orth_acc_semi", semi.get("wrong_orth_acc")), 0.0) * 100.0,
        ]
        pl_cols = ["#7f8c8d", "#2e7d32", "#c0392b", "#1565c0", "#c0392b"]
        ax1.bar(pl_labels, pl_vals, color=pl_cols, edgecolor="#222222", linewidth=0.6)
        ax1.axhline(90.0, color="#2e7d32", linestyle="--", linewidth=1.0, label="Recovery gate (>=90%)")
        ax1.axhline(3.0, color="#c0392b", linestyle=":", linewidth=1.0, label="Null ceiling (<=3%)")
        ax1.set_ylabel("Accuracy (%)")
        ax1.set_ylim(0, 108)
        ax1.set_title("G0_PLANTED: Exact Gauge-Twin Recovery", fontsize=10.5)
        ax1.tick_params(axis="x", rotation=15)
        ax1.legend(fontsize=8, frameon=False)
        _style_ax(ax1)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    return out_path


def plot_fig2_phase1(phase1: dict[str, Any] | None, out_path: Path) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), dpi=300)
    fig.suptitle("KEYGRAFT Phase 1: Inside Plato's Key — Neuron & MoE Router Anatomy", fontsize=12, fontweight="bold")
    titles = [
        "E1.1 / E1.2: Downstream Alignment vs Null",
        "E1.4: Causal Missing-Neuron Rescue",
        "E1.6: Type-I vs Type-II Disaggregation",
    ]
    if phase1 is None:
        for ax, t in zip(axes, titles):
            ax.text(0.5, 0.5, "Phase 1 data not provided", ha="center", va="center", fontsize=10, color="#666666")
            ax.set_title(t, fontsize=10)
            _style_ax(ax)
    else:
        e11_c = phase1.get("E1_1_neuron_alignment", {}).get("conditions", {})
        e12_c = phase1.get("E1_2_moe_router_anatomy", {}).get("conditions", {})
        is_moe_p1 = bool(phase1.get("recipient_is_moe", False) or phase1.get("E1_2_moe_router_anatomy", {}).get("applicable", False))
        if is_moe_p1 and e12_c:
            m_names = ["MoE J_exp", "Top-1 Exp", "Within Cos", "Within WAO"]
            swap_v = [
                _safe_float(e12_c.get("rot_donor_key", {}).get("moe_j_exp", e12_c.get("rot_donor_key", {}).get("j_exp")), 0.0),
                _safe_float(e12_c.get("rot_donor_key", {}).get("moe_top1_match"), 0.0),
                _safe_float(e12_c.get("rot_donor_key", {}).get("moe_within_cos"), 0.0),
                _safe_float(e12_c.get("rot_donor_key", {}).get("moe_within_wao"), 0.0),
            ]
            null_v = [
                _safe_float(e12_c.get("shuffled_R", {}).get("moe_j_exp", e12_c.get("shuffled_R", {}).get("j_exp")), 0.0),
                _safe_float(e12_c.get("shuffled_R", {}).get("moe_top1_match"), 0.0),
                _safe_float(e12_c.get("shuffled_R", {}).get("moe_within_cos"), 0.0),
                _safe_float(e12_c.get("shuffled_R", {}).get("moe_within_wao"), 0.0),
            ]
        else:
            m_names = ["Cosine", "WAO", "FCNR@64", "Cos (t_ans)"]
            swap_v = [
                _safe_float(e11_c.get("rot_donor_key", {}).get("cos_subj"), 0.0),
                _safe_float(e11_c.get("rot_donor_key", {}).get("wao_subj"), 0.0),
                _safe_float(e11_c.get("rot_donor_key", {}).get("fcnr64_subj"), 0.0),
                _safe_float(e11_c.get("rot_donor_key", {}).get("cos_ans"), 0.0),
            ]
            null_v = [
                _safe_float(e11_c.get("shuffled_R", {}).get("cos_subj"), 0.0),
                _safe_float(e11_c.get("shuffled_R", {}).get("wao_subj"), 0.0),
                _safe_float(e11_c.get("shuffled_R", {}).get("fcnr64_subj"), 0.0),
                _safe_float(e11_c.get("shuffled_R", {}).get("cos_ans"), 0.0),
            ]
        x = np.arange(len(m_names))
        w = 0.35
        axes[0].bar(x - w / 2, swap_v, w, label="Rotated Key Swap", color="#1f77b4")
        axes[0].bar(x + w / 2, null_v, w, label="Shuffled R Null", color="#b0bec5")
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(m_names)
        axes[0].set_title(titles[0], fontsize=10)
        axes[0].legend(fontsize=8, frameon=False)
        _style_ax(axes[0])

        e14_by_k = phase1.get("E1_4_causal_rescue", {}).get("by_k", {})
        kp = "64" if "64" in e14_by_k else (sorted(e14_by_k.keys())[0] if e14_by_k else None)
        e14_modes = e14_by_k.get(kp, {}).get("acc_multi_by_mode", {}) if kp else {}
        r_names = ["Native k", "Rot Q_2Pi k", "Random k", "No-Key k"]
        r_vals = [
            _safe_float(e14_modes.get("restore_native_k"), 0.0) * 100.0,
            _safe_float(e14_modes.get("restore_rot_q2pi_k"), 0.0) * 100.0,
            _safe_float(e14_modes.get("restore_random_k"), 0.0) * 100.0,
            _safe_float(e14_modes.get("restore_no_key_k"), 0.0) * 100.0,
        ]
        axes[1].bar(r_names, r_vals, color=["#2e7d32", "#ef6c00", "#9e9e9e", "#5c6bc0"])
        axes[1].set_ylabel("Failed-Swap Rescue Rate (%)")
        axes[1].set_title(f"E1.4: Causal Rescue (k={kp})", fontsize=10)
        axes[1].tick_params(axis="x", rotation=15)
        _style_ax(axes[1])

        cells = phase1.get("E1_6_factorial_2x2x2", {}).get("cells", {})
        c_labels = ["Subj/Early", "Subj/Late", "Ans/Early", "Ans/Late"]
        cell_suffixes = ("last_subj|early_mid", "last_subj|late", "ans_pos|early_mid", "ans_pos|late")
        t1_v = [_safe_float(cells.get(f"Type-I|{s}", {}).get("rot_acc_multi"), 0.0) * 100.0 for s in cell_suffixes]
        t2_v = [_safe_float(cells.get(f"Type-II|{s}", {}).get("rot_acc_multi"), 0.0) * 100.0 for s in cell_suffixes]
        cx = np.arange(len(c_labels))
        axes[2].bar(cx - w / 2, t1_v, w, label="Type-I (Subject)", color="#00897b")
        axes[2].bar(cx + w / 2, t2_v, w, label="Type-II (Associative)", color="#8e24aa")
        axes[2].set_xticks(cx)
        axes[2].set_xticklabels(c_labels, rotation=15)
        axes[2].set_ylabel("Swap Acc_multi (%)")
        axes[2].set_title(titles[2], fontsize=10)
        axes[2].legend(fontsize=8, frameon=False)
        _style_ax(axes[2])

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    return out_path


def plot_fig3_phase2_arms(
    phase2: dict[str, Any] | None,
    p2_stats: dict[str, Any],
    out_path: Path,
) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0), dpi=300)
    fig.suptitle("KEYGRAFT Phase 2: Absent-Fact Weight Graft vs Matched Controls (Held-Out T1)", fontsize=12, fontweight="bold")

    if phase2 is None or not phase2.get("arms"):
        for ax in axes:
            ax.text(0.5, 0.5, "Phase 2 data not provided", ha="center", va="center", color="#666666")
            _style_ax(ax)
        fig.tight_layout()
        fig.savefig(out_path, dpi=300)
        plt.close(fig)
        return out_path

    arms_meta = phase2["arms"]
    per_arm_cis = p2_stats.get("per_arm_cis", {})
    primary_id = p2_stats.get("primary_native_arm_id")
    ref_k = arms_meta[primary_id].get("k") if primary_id in arms_meta else None
    ref_pm = arms_meta[primary_id].get("pos_mode", "all_pos") if primary_id in arms_meta else "all_pos"

    arm_order = [
        ("native_topk_jlens", False, "Native J-lens"),
        ("native_topk_act", True, "Native Act (E)"),
        ("rot_hidden_q2pi", True, "Rot Q_2Pi (E)"),
        ("svd_matched_rank_share", True, "SVD Share (E)"),
        ("svd_matched_k", True, "SVD k (E)"),
        ("full_mlp_graft_add", False, "Full MLP Add"),
        ("full_mlp_graft_replace", False, "Full MLP Repl"),
        ("random_k_neurons", True, "Random k (E)"),
        ("wrong_subject_same_rel", True, "Wrong Subj (E)"),
        ("shuffled_R", True, "Shuffled R (E)"),
        ("random_orth_R", True, "Rand Orth R (E)"),
        ("platos_key_act_swap", False, "Plato's Key Swap"),
    ]

    labels, accs, acc_lo, acc_hi, dlps, dlp_lo, dlp_hi, neithers, colors = [], [], [], [], [], [], [], [], []
    palette = {
        "native_topk_jlens": "#1b5e20",
        "native_topk_act": "#43a047",
        "rot_hidden_q2pi": "#ef6c00",
        "svd_matched_rank_share": "#1565c0",
        "svd_matched_k": "#42a5f5",
        "full_mlp_graft_add": "#6a1b9a",
        "full_mlp_graft_replace": "#ab47bc",
        "platos_key_act_swap": "#c62828",
    }

    for arm_name, want_em, disp in arm_order:
        chosen_id = _find_exact_arm_id(
            arms_meta,
            arm_type=arm_name,
            regime="2A",
            pos_mode=ref_pm,
            k_val=ref_k,
            ematched=want_em if arm_name != "platos_key_act_swap" else None,
        )
        if chosen_id is None:
            continue
        m = arms_meta[chosen_id]
        ci_info = per_arm_cis.get(chosen_id, {})
        acc_v = _safe_float(m.get("acc_multi_t1"), 0.0) * 100.0
        dlp_v = _safe_float(m.get("delta_logp_t1"), 0.0)
        a_ci = ci_info.get("acc_multi_t1_ci", {})
        d_ci = ci_info.get("delta_logp_t1_ci", {})
        labels.append(disp)
        accs.append(acc_v)
        acc_lo.append(max(0.0, acc_v - _safe_float(a_ci.get("ci_low"), acc_v / 100.0) * 100.0))
        acc_hi.append(max(0.0, _safe_float(a_ci.get("ci_high"), acc_v / 100.0) * 100.0 - acc_v))
        dlps.append(dlp_v)
        dlp_lo.append(max(0.0, dlp_v - _safe_float(d_ci.get("ci_low"), dlp_v)))
        dlp_hi.append(max(0.0, _safe_float(d_ci.get("ci_high"), dlp_v) - dlp_v))
        neithers.append(_safe_float(m.get("falsifier_neither_known", {}).get("acc_multi_t1"), 0.0) * 100.0)
        colors.append(palette.get(arm_name, "#78909c"))

    x = np.arange(len(labels))
    axes[0].bar(x, accs, color=colors, edgecolor="#222222", linewidth=0.5, yerr=[acc_lo, acc_hi], capsize=3)
    axes[0].scatter(x, neithers, color="#000000", marker="x", s=35, zorder=5, label="TEST_NEITHER_KNOWN falsifier")
    axes[0].axhline(3.0, color="#c62828", linestyle="--", linewidth=1.0, label="Plato's Key ceiling (3%)")
    axes[0].axhline(15.0, color="#1b5e20", linestyle=":", linewidth=1.0, label="Outcome A1/A2 bar (15%)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=32, ha="right", fontsize=8.5)
    axes[0].set_ylabel("Acc_multi(T1) (%)")
    axes[0].set_title(f"Held-Out T1 Accuracy (k={ref_k}, {ref_pm})", fontsize=10.5)
    axes[0].legend(fontsize=8, frameon=False)
    _style_ax(axes[0])

    axes[1].bar(x, dlps, color=colors, edgecolor="#222222", linewidth=0.5, yerr=[dlp_lo, dlp_hi], capsize=3)
    axes[1].axhline(0.0, color="#333333", linewidth=0.8)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=32, ha="right", fontsize=8.5)
    axes[1].set_ylabel("Delta LogP(T1) (nats/tok)")
    axes[1].set_title(f"Teacher-Forced Log-Prob Gain (k={ref_k}, {ref_pm})", fontsize=10.5)
    _style_ax(axes[1])

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    return out_path


def plot_fig4_viability_tradeoff(phase2: dict[str, Any] | None, out_path: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=300)
    fig.suptitle("KEYGRAFT Phase 2: 3-Axis Viability Pareto Frontier (Efficacy vs Retention & KL_wiki)", fontsize=12, fontweight="bold")

    if phase2 is None or not phase2.get("arms"):
        for ax in axes:
            ax.text(0.5, 0.5, "Phase 2 data not provided", ha="center", va="center", color="#666666")
            _style_ax(ax)
        fig.tight_layout()
        fig.savefig(out_path, dpi=300)
        plt.close(fig)
        return out_path

    arms_meta = phase2["arms"]
    color_map = {
        "native_topk_jlens": "#1b5e20",
        "native_topk_act": "#66bb6a",
        "rot_hidden_q2pi": "#ef6c00",
        "svd_matched_rank_share": "#1565c0",
        "svd_matched_k": "#64b5f6",
        "full_mlp_graft_add": "#6a1b9a",
        "full_mlp_graft_replace": "#ab47bc",
        "platos_key_act_swap": "#c62828",
    }

    plotted_labels: set[str] = set()
    for _, m in arms_meta.items():
        arm = str(m.get("arm", "other"))
        regime = str(m.get("regime", "2A"))
        viab = m.get("viability", {})
        kl = _safe_float(viab.get("kl_wiki"), 0.0)
        ret = _safe_float(viab.get("ret_known"), 0.0) * 100.0
        acc = _safe_float(m.get("acc_multi_t1"), 0.0) * 100.0
        col = color_map.get(arm, "#90a4ae")
        marker = "o" if regime == "2A" else "^"
        lbl = f"{arm} ({regime})" if arm in color_map else f"control ({regime})"
        show_lbl = lbl if lbl not in plotted_labels else None
        if show_lbl:
            plotted_labels.add(lbl)
        axes[0].scatter(kl, acc, c=col, marker=marker, s=55, alpha=0.85, edgecolors="#222222", linewidths=0.4, label=show_lbl)
        axes[1].scatter(ret, acc, c=col, marker=marker, s=55, alpha=0.85, edgecolors="#222222", linewidths=0.4)

    axes[0].axvspan(0.0, 0.15, color="#2e7d32", alpha=0.08)
    axes[0].axvline(0.15, color="#2e7d32", linestyle="--", linewidth=1.0, label="Clean KL_wiki <= 0.15")
    axes[0].set_xlabel("KL_wiki (nats)")
    axes[0].set_ylabel("Acc_multi(T1) (%)")
    axes[0].set_title("Transplant Efficacy vs WikiText-103 KL", fontsize=10.5)
    axes[0].legend(fontsize=7.2, frameon=False, ncol=2)
    _style_ax(axes[0])

    axes[1].axvspan(90.0, 105.0, color="#2e7d32", alpha=0.08)
    axes[1].axvline(90.0, color="#2e7d32", linestyle="--", linewidth=1.0, label="Clean Ret_known >= 90%")
    axes[1].set_xlabel("Known-Fact Retention Ret_known (%)")
    axes[1].set_ylabel("Acc_multi(T1) (%)")
    axes[1].set_title("Transplant Efficacy vs Known-Fact Retention", fontsize=10.5)
    axes[1].legend(fontsize=8, frameon=False)
    _style_ax(axes[1])

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Spectral-Symmetry Dissociation Module (Karkada et al., arXiv:2602.15029)
# ---------------------------------------------------------------------------


def _linear_cka_fp64(Z_A: np.ndarray, Z_B: np.ndarray) -> float:
    """Exact cross-model linear Gram alignment CKA_lin on centered matrices [N, d_A], [N, d_B]."""
    if Z_A.ndim != 2 or Z_B.ndim != 2 or Z_A.shape[0] != Z_B.shape[0] or Z_A.shape[0] < 2:
        return float("nan")
    xa = Z_A.astype(np.float64, copy=False)
    xb = Z_B.astype(np.float64, copy=False)
    xa = xa - xa.mean(axis=0, keepdims=True)
    xb = xb - xb.mean(axis=0, keepdims=True)
    # ||X_B^T X_A||_F^2 / (||X_A^T X_A||_F * ||X_B^T X_B||_F) == <K_A, K_B>_F / (||K_A||_F ||K_B||_F)
    num = float(np.sum((xb.T @ xa) ** 2))
    denom_a = float(np.linalg.norm(xa.T @ xa, ord="fro"))
    denom_b = float(np.linalg.norm(xb.T @ xb, ord="fro"))
    denom = denom_a * denom_b
    if not math.isfinite(denom) or denom <= 1e-30:
        return float("nan")
    return float(max(0.0, min(1.0, num / denom)))


def _spectral_profile_fp64(Z: np.ndarray, top_k_subspace: int = 8) -> dict[str, Any]:
    """Compute within-relation effective rank r_eff, top-8 variance ratio E_8, and top-k basis U_r."""
    if Z.ndim != 2 or Z.shape[0] < 2:
        return {"r_eff": float("nan"), "e8": float("nan"), "rank": 0, "basis": None}
    x = Z.astype(np.float64, copy=False)
    x = x - x.mean(axis=0, keepdims=True)
    _, s, vt = np.linalg.svd(x, full_matrices=False)
    s2 = s * s
    total = float(s2.sum())
    if not math.isfinite(total) or total <= 1e-30:
        return {"r_eff": float("nan"), "e8": float("nan"), "rank": 0, "basis": None}

    probs = s2 / total
    nz = probs[probs > 1e-30]
    r_eff = float(math.exp(-float(np.sum(nz * np.log(nz)))))
    k_e8 = min(8, int(s2.size))
    e8 = float(s2[:k_e8].sum() / total)

    tol = max(x.shape) * np.finfo(np.float64).eps * float(s[0])
    num_rank = int(np.sum(s > tol))
    k_sub = min(int(top_k_subspace), num_rank)
    basis = vt[:k_sub, :].T.copy() if k_sub >= 1 else None  # [d, k_sub], orthonormal columns
    return {"r_eff": r_eff, "e8": e8, "rank": num_rank, "basis": basis}


def _spearman_corr(x: Sequence[float], y: Sequence[float]) -> dict[str, Any]:
    """Exact Spearman rank correlation rho and two-sided p-value across finite paired entries."""
    pairs = [(float(a), float(b)) for a, b in zip(x, y) if math.isfinite(a) and math.isfinite(b)]
    n = len(pairs)
    if n < 3:
        return {"n": n, "rho": float("nan"), "p_value": float("nan")}
    xa = np.asarray([p[0] for p in pairs], dtype=np.float64)
    ya = np.asarray([p[1] for p in pairs], dtype=np.float64)
    if float(np.ptp(xa)) <= 1e-9 or float(np.ptp(ya)) <= 1e-9:
        return {"n": n, "rho": float("nan"), "p_value": float("nan")}
    try:
        from scipy.stats import spearmanr

        res = spearmanr(xa, ya)
        rho = float(res.statistic)
        # Asymptotic t-approximation is invalid for n < 5 (e.g. returns p=0.0 for n=3 when exact p=1/3).
        pval = float(res.pvalue) if n >= 5 else float("nan")
        return {"n": n, "rho": rho, "p_value": pval}
    except Exception:
        # Pure-NumPy midrank fallback
        def _midrank(arr: np.ndarray) -> np.ndarray:
            order = np.argsort(arr, kind="mergesort")
            z = arr[order]
            r = np.empty(z.size, dtype=np.float64)
            i = 0
            while i < z.size:
                j = i
                while j < z.size and z[j] == z[i]:
                    j += 1
                r[i:j] = 0.5 * (i + j - 1) + 1.0
                i = j
            out = np.empty_like(r)
            out[order] = r
            return out

        rx = _midrank(xa)
        ry = _midrank(ya)
        rx_c = rx - rx.mean()
        ry_c = ry - ry.mean()
        denom = float(np.linalg.norm(rx_c) * np.linalg.norm(ry_c))
        rho = float(np.dot(rx_c, ry_c) / denom) if denom > 1e-30 else float("nan")
        return {"n": n, "rho": rho, "p_value": float("nan")}


def _s1_vs_s2_cluster_bootstrap(
    vals_s1: np.ndarray,
    clusters_s1: Sequence[str],
    strata_s1: Sequence[str],
    vals_s2: np.ndarray,
    clusters_s2: Sequence[str],
    strata_s2: Sequence[str],
    *,
    n_boot: int,
    alpha: float,
    seed: Sequence[Any],
) -> dict[str, Any]:
    """Stratified cluster bootstrap for S1 - S2 difference (resampling answer clusters within relation strata)."""
    if vals_s1.size == 0 or vals_s2.size == 0:
        return {"available": False, "n_s1": int(vals_s1.size), "n_s2": int(vals_s2.size)}
    ci_s1 = paired_bootstrap_ci(
        vals_s1, n_boot=n_boot, alpha=alpha, seed=(*seed, "s1"), clusters=clusters_s1, strata=strata_s1
    )
    ci_s2 = paired_bootstrap_ci(
        vals_s2, n_boot=n_boot, alpha=alpha, seed=(*seed, "s2"), clusters=clusters_s2, strata=strata_s2
    )
    # Independent two-group stratified cluster bootstrap for exact S1 - S2 CI & two-sided p-value
    rng = np.random.default_rng(sha256_seed("s1_vs_s2_diff", *seed))

    def _group_draws(vals: np.ndarray, clusters: Sequence[str], strata: Sequence[str]) -> np.ndarray:
        by_s: dict[str, dict[str, list[int]]] = {}
        for i in range(vals.size):
            by_s.setdefault(str(strata[i]), {}).setdefault(str(clusters[i]), []).append(i)
        s_sums, s_cnts = [], []
        for c_map in by_s.values():
            arrs = [np.asarray(idxs, dtype=np.int64) for idxs in c_map.values()]
            s_sums.append(np.array([float(vals[idx].sum()) for idx in arrs], dtype=np.float64))
            s_cnts.append(np.array([float(idx.size) for idx in arrs], dtype=np.float64))
        out = np.empty(n_boot, dtype=np.float64)
        offset = 0
        while offset < n_boot:
            m = min(2048, n_boot - offset)
            ts = np.zeros(m, dtype=np.float64)
            tc = np.zeros(m, dtype=np.float64)
            for sums, cnts in zip(s_sums, s_cnts):
                g = sums.size
                drawn = rng.integers(0, g, size=(m, g))
                ts += sums[drawn].sum(axis=1)
                tc += cnts[drawn].sum(axis=1)
            out[offset : offset + m] = ts / tc
            offset += m
        return out

    b1 = _group_draws(vals_s1, clusters_s1, strata_s1)
    b2 = _group_draws(vals_s2, clusters_s2, strata_s2)
    diff_b = b1 - b2
    point = float(vals_s1.mean() - vals_s2.mean())
    lo, hi = np.quantile(diff_b, [alpha / 2.0, 1.0 - alpha / 2.0])
    p_le = (int(np.sum(diff_b <= 0.0)) + 1) / (n_boot + 1)
    p_ge = (int(np.sum(diff_b >= 0.0)) + 1) / (n_boot + 1)
    p_val = float(min(1.0, 2.0 * min(p_le, p_ge)))
    return {
        "available": True,
        "s1_mean": float(ci_s1["point"]),
        "s1_ci": [float(ci_s1["ci_low"]), float(ci_s1["ci_high"])],
        "s2_mean": float(ci_s2["point"]),
        "s2_ci": [float(ci_s2["ci_low"]), float(ci_s2["ci_high"])],
        "diff_s1_minus_s2": point,
        "diff_ci": [float(lo), float(hi)],
        "p_value": p_val,
        "n_s1": int(vals_s1.size),
        "n_s2": int(vals_s2.size),
    }


def _relation_level_s1_vs_s2_boot(
    per_relation: Mapping[str, Mapping[str, Any]],
    metric_key: str,
    *,
    n_boot: int,
    alpha: float,
    seed: Sequence[Any],
) -> dict[str, Any]:
    import itertools

    s1_vals = np.array(
        [
            float(per_relation[r][metric_key])
            for r in SPECTRAL_RELATION_ORDER
            if r in SPECTRAL_S1_RELATIONS
            and r in per_relation
            and math.isfinite(_safe_float(per_relation[r].get(metric_key)))
        ],
        dtype=np.float64,
    )
    s2_vals = np.array(
        [
            float(per_relation[r][metric_key])
            for r in SPECTRAL_RELATION_ORDER
            if r in SPECTRAL_S2_RELATIONS
            and r in per_relation
            and math.isfinite(_safe_float(per_relation[r].get(metric_key)))
        ],
        dtype=np.float64,
    )
    if s1_vals.size < 2 or s2_vals.size < 2:
        return {"available": False, "n_s1_rel": int(s1_vals.size), "n_s2_rel": int(s2_vals.size)}
    rng = np.random.default_rng(sha256_seed("rel_s1_s2", metric_key, *seed))
    i1 = rng.integers(0, s1_vals.size, size=(n_boot, s1_vals.size))
    i2 = rng.integers(0, s2_vals.size, size=(n_boot, s2_vals.size))
    diff_b = s1_vals[i1].mean(axis=1) - s2_vals[i2].mean(axis=1)
    lo, hi = np.quantile(diff_b, [alpha / 2.0, 1.0 - alpha / 2.0])
    p_le = (int(np.sum(diff_b <= 0.0)) + 1) / (n_boot + 1)
    p_ge = (int(np.sum(diff_b >= 0.0)) + 1) / (n_boot + 1)
    boot_p = float(min(1.0, 2.0 * min(p_le, p_ge)))

    # Exact two-sided permutation test avoids small-G unstudentized bootstrap variance shrinkage.
    pooled = np.concatenate([s1_vals, s2_vals])
    n1 = int(s1_vals.size)
    n_tot = int(pooled.size)
    obs_diff = float(s1_vals.mean() - s2_vals.mean())
    n_comb = math.comb(n_tot, n1)
    if n_comb <= 50000:
        tot_sum = float(pooled.sum())
        n2 = n_tot - n1
        extreme = 0
        for idx in itertools.combinations(range(n_tot), n1):
            s1_sum = float(pooled[list(idx)].sum())
            perm_diff = (s1_sum / n1) - ((tot_sum - s1_sum) / n2)
            if abs(perm_diff) >= abs(obs_diff) - 1e-12:
                extreme += 1
        exact_perm_p = float(extreme / n_comb)
    else:
        n_perm = min(n_boot, 10000)
        extreme = 0
        for _ in range(n_perm):
            perm = rng.permutation(pooled)
            perm_diff = float(perm[:n1].mean() - perm[n1:].mean())
            if abs(perm_diff) >= abs(obs_diff) - 1e-12:
                extreme += 1
        exact_perm_p = float((extreme + 1) / (n_perm + 1))

    return {
        "available": True,
        "s1_mean": float(s1_vals.mean()),
        "s2_mean": float(s2_vals.mean()),
        "diff_s1_minus_s2": obs_diff,
        "diff_ci": [float(lo), float(hi)],
        "p_value": exact_perm_p,
        "exact_perm_p_value": exact_perm_p,
        "boot_p_value_unstudentized": boot_p,
        "n_s1_rel": n1,
        "n_s2_rel": int(s2_vals.size),
    }


def analyze_spectral_symmetry_dissociation(
    phase0_dir: Path | str | None,
    phase1_dir: Path | str | None,
    phase2_dir: Path | str | None,
    *,
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, Any]:
    """Zero-extra-GPU-cost Spectral-Symmetry Dissociation analysis (arXiv:2602.15029).

    Reads only already-saved Phase 0/1/2 artifacts (`donor_phase0.npz`, `recip_acts.npz`,
    `facts_filtered.jsonl`, `phase0_per_fact.npz`, `arms/*_per_fact.npz`), skipping cleanly
    any component whose artifacts are absent.
    """
    p0_path = Path(phase0_dir) if phase0_dir else None
    p2_path = Path(phase2_dir) if phase2_dir else None
    if p0_path is not None and p0_path.is_file():
        p0_path = p0_path.parent
    if p2_path is not None and p2_path.is_file():
        p2_path = p2_path.parent

    # Initialize per-relation table in canonical S1-then-S2 order
    per_rel: dict[str, dict[str, Any]] = {}
    for rel in SPECTRAL_RELATION_ORDER:
        per_rel[rel] = {
            "relation": rel,
            "spectral_class": "S1" if rel in SPECTRAL_S1_RELATIONS else "S2",
            "anthropic_type": RELATION_TO_TYPE.get(rel, "Unknown"),
            "is_litmus_control": rel in SPECTRAL_LITMUS_CONTROLS,
        }

    # ------------------------------------------------------------------
    # Part A: Phase 0 Spectral Geometry, H_emp(r), PCA-256 Retention & Dark-Mem
    # ------------------------------------------------------------------
    phase0_acts_available = False
    phase0_transfer_available = False
    ortho_matrix_B: list[list[float | None]] | None = None
    ortho_matrix_A: list[list[float | None]] | None = None
    ortho_summary: dict[str, Any] = {}
    s1_vs_s2_per_fact: dict[str, Any] = {}
    pca_k_used: int | None = None
    best_layer_pair: list[int] | None = None

    if p0_path is not None and (p0_path / "phase0_summary.json").is_file():
        p0_summ = load_json(p0_path / "phase0_summary.json")
        pfit = p0_summ.get("procrustes_fit", {})
        if "best_l_A" in pfit and "best_l_B" in pfit:
            l_a_star = int(pfit["best_l_A"])
            l_b_star = int(pfit["best_l_B"])
            best_layer_pair = [l_a_star, l_b_star]
        else:
            l_a_star = l_b_star = -1

        facts_path = p0_path / "facts_filtered.jsonl"
        facts_rows: list[dict[str, Any]] = read_jsonl_strict(facts_path) if facts_path.is_file() else []
        fact_by_id: dict[str, dict[str, Any]] = {str(r["fact_id"]): r for r in facts_rows}

        # Empirical helper-multiplicity proxy H_emp(r) strictly on POOL_FIT
        if facts_rows:
            fit_ans_by_rel: dict[str, list[str]] = defaultdict(list)
            for row in facts_rows:
                if str(row.get("split", "")) == "POOL_FIT":
                    rel = str(row.get("relation", ""))
                    if rel in per_rel:
                        fit_ans_by_rel[rel].append(normalize_text_nfkc(str(row.get("obj", ""))))
            for rel, ans_list in fit_ans_by_rel.items():
                n_fit_r = len(ans_list)
                ctr = Counter(ans_list)
                n_uniq = len(ctr)
                probs = np.array([c / float(n_fit_r) for c in ctr.values()], dtype=np.float64)
                ent = float(-np.sum(probs * np.log(np.clip(probs, 1e-30, 1.0))))
                eff_ans = float(math.exp(ent))
                per_rel[rel].update(
                    {
                        "n_fit": n_fit_r,
                        "n_unique_ans_fit": n_uniq,
                        "h_emp_subj_per_ans": float(n_fit_r / max(1, n_uniq)),
                        "ans_entropy_fit": ent,
                        "h_emp_inv_entropy": float(1.0 / max(ent, 1e-3)),
                        "h_emp_eff_multiplicity": float(n_fit_r / max(eff_ans, 1e-6)),
                    }
                )

        # Residual-stream spectral analysis from donor_phase0.npz & recip_acts.npz
        donor_npz_p = p0_path / "donor_phase0.npz"
        recip_npz_p = p0_path / "recip_acts.npz"
        p0_pf_p = p0_path / "phase0_per_fact.npz"

        if (
            l_a_star >= 0
            and donor_npz_p.is_file()
            and recip_npz_p.is_file()
            and p0_pf_p.is_file()
        ):
            d_acts = load_npz(donor_npz_p)
            r_acts = load_npz(recip_npz_p)
            pf0 = load_npz(p0_pf_p)
            key_a = f"h_out_subj_L{l_a_star}"
            key_b = f"h_out_subj_L{l_b_star}"

            if key_a in d_acts and key_b in r_acts and "relations" in pf0 and "splits" in pf0:
                phase0_acts_available = True
                Z_A_all = d_acts[key_a].astype(np.float64, copy=False)
                Z_B_all = r_acts[key_b].astype(np.float64, copy=False)
                rels_all = pf0["relations"].astype(str)
                splits_all = pf0["splits"].astype(str)

                # CONFOUND FIX (Gate-4 Audit): Fit global top-256 PCA basis on a RELATION-BALANCED
                # sample of POOL_FIT (equal cap per relation), NOT on the skewed both_known subset
                # (which was 92% geographic in Wave 0 and confounded f_256 with fit_share!).
                rng_spec = np.random.default_rng(sha256_seed("spectral_balanced_pca", int(seed), l_a_star, l_b_star))
                fit_base_mask = splits_all == "POOL_FIT"
                fit_counts_by_rel = {
                    rel: int(np.sum(fit_base_mask & (rels_all == rel))) for rel in SPECTRAL_RELATION_ORDER
                }
                eligible_fit_counts = [c for c in fit_counts_by_rel.values() if c >= 16]
                per_rel_cap = min(64, min(eligible_fit_counts)) if eligible_fit_counts else max(1, min(c for c in fit_counts_by_rel.values() if c > 0))
                bal_fit_indices: list[np.ndarray] = []
                for rel in SPECTRAL_RELATION_ORDER:
                    r_fit_idx = np.flatnonzero(fit_base_mask & (rels_all == rel))
                    if r_fit_idx.size == 0:
                        continue
                    if eligible_fit_counts and r_fit_idx.size < 16:
                        continue  # Exclude ultra-tiny relations (e.g. color n=8) from global balanced basis
                    k_take = min(per_rel_cap, r_fit_idx.size)
                    chosen = rng_spec.choice(r_fit_idx, size=k_take, replace=False)
                    bal_fit_indices.append(chosen)
                fit_idx = np.concatenate(bal_fit_indices, axis=0) if bal_fit_indices else np.flatnonzero(fit_base_mask)

                Z_A_fit = Z_A_all[fit_idx]
                Z_B_fit = Z_B_all[fit_idx]
                mu_A_fit = Z_A_fit.mean(axis=0, keepdims=True)
                mu_B_fit = Z_B_fit.mean(axis=0, keepdims=True)
                _, _, vh_A = np.linalg.svd(Z_A_fit - mu_A_fit, full_matrices=False)
                _, _, vh_B = np.linalg.svd(Z_B_fit - mu_B_fit, full_matrices=False)
                k_pca_A = min(256, int(vh_A.shape[0]), max(1, int(Z_A_fit.shape[0]) - 1))
                k_pca_B = min(256, int(vh_B.shape[0]), max(1, int(Z_B_fit.shape[0]) - 1))
                pca_k_used = min(k_pca_A, k_pca_B)
                P_A_256 = vh_A[:k_pca_A, :].T  # [d_A, k_pca_A]
                P_B_256 = vh_B[:k_pca_B, :].T  # [d_B, k_pca_B]

                # Prefer POOL_TEST keys for out-of-sample spectral geometry; fall back to all facts if tiny
                eval_mask = splits_all == "POOL_TEST"
                basis_A: dict[str, np.ndarray | None] = {}
                basis_B: dict[str, np.ndarray | None] = {}

                # CONFOUND FIX (Gate-4 Audit): Matched-n subsampling eliminates n_spectral sample-size
                # bias in r_eff (bounded by n-1) and e8 (floor 8/(n-1))!
                eval_counts = {}
                for rel in SPECTRAL_RELATION_ORDER:
                    rm = eval_mask & (rels_all == rel)
                    if int(rm.sum()) < 4:
                        rm = rels_all == rel
                    eval_counts[rel] = int(rm.sum())
                large_counts = [c for c in eval_counts.values() if c >= 64]
                n_sub_matched = 64 if large_counts else max(4, min([c for c in eval_counts.values() if c >= 4] or [4]))
                n_sub_draws = 20

                for rel in SPECTRAL_RELATION_ORDER:
                    r_mask = eval_mask & (rels_all == rel)
                    if int(r_mask.sum()) < 4:
                        r_mask = rels_all == rel
                    n_r = int(r_mask.sum())
                    if n_r < 2:
                        basis_A[rel] = None
                        basis_B[rel] = None
                        continue

                    za_r = Z_A_all[r_mask]
                    zb_r = Z_B_all[r_mask]
                    cka = _linear_cka_fp64(za_r, zb_r)
                    prof_a_raw = _spectral_profile_fp64(za_r, top_k_subspace=8)
                    prof_b_raw = _spectral_profile_fp64(zb_r, top_k_subspace=8)

                    # Matched-n_sub unbiased r_eff, e8, and matched-n basis (when n_r >= n_sub_matched)
                    if n_r >= n_sub_matched:
                        reff_a_d, reff_b_d, e8_a_d, e8_b_d = [], [], [], []
                        for draw_i in range(n_sub_draws):
                            sub_idx = rng_spec.choice(n_r, size=n_sub_matched, replace=False)
                            pa = _spectral_profile_fp64(za_r[sub_idx], top_k_subspace=8)
                            pb = _spectral_profile_fp64(zb_r[sub_idx], top_k_subspace=8)
                            reff_a_d.append(pa["r_eff"])
                            reff_b_d.append(pb["r_eff"])
                            e8_a_d.append(pa["e8"])
                            e8_b_d.append(pb["e8"])
                            if draw_i == 0:
                                basis_A[rel] = pa["basis"]
                                basis_B[rel] = pb["basis"]
                        reff_a_m = float(np.mean(reff_a_d))
                        reff_b_m = float(np.mean(reff_b_d))
                        e8_a_m = float(np.mean(e8_a_d))
                        e8_b_m = float(np.mean(e8_b_d))
                    else:
                        # Exclude under-powered relations (< n_sub_matched, e.g. color n=18) from matched-n primary metrics!
                        basis_A[rel] = None
                        basis_B[rel] = None
                        reff_a_m = float("nan")
                        reff_b_m = float("nan")
                        e8_a_m = float("nan")
                        e8_b_m = float("nan")

                    # Global top-256 PC capture fraction f_256(r) on relation-balanced fit-centered keys
                    za_c = za_r - mu_A_fit
                    zb_c = zb_r - mu_B_fit
                    e_tot_a = float(np.sum(za_c * za_c))
                    e_tot_b = float(np.sum(zb_c * zb_c))
                    f256_a = float(np.sum((za_c @ P_A_256) ** 2) / e_tot_a) if e_tot_a > 1e-30 else float("nan")
                    f256_b = float(np.sum((zb_c @ P_B_256) ** 2) / e_tot_b) if e_tot_b > 1e-30 else float("nan")

                    per_rel[rel].update(
                        {
                            "n_spectral": n_r,
                            "n_sub_matched": int(n_sub_matched),
                            "cka_lin": cka,
                            "r_eff_A": reff_a_m,
                            "r_eff_B": reff_b_m,
                            "r_eff": 0.5 * (reff_a_m + reff_b_m) if (math.isfinite(reff_a_m) and math.isfinite(reff_b_m)) else float("nan"),
                            "r_eff_raw": 0.5 * (prof_a_raw["r_eff"] + prof_b_raw["r_eff"]),
                            "e8_A": e8_a_m,
                            "e8_B": e8_b_m,
                            "e8": 0.5 * (e8_a_m + e8_b_m) if (math.isfinite(e8_a_m) and math.isfinite(e8_b_m)) else float("nan"),
                            "e8_raw": 0.5 * (prof_a_raw["e8"] + prof_b_raw["e8"]),
                            "f_256_A": f256_a,
                            "f_256_B": f256_b,
                            "f_256": 0.5 * (f256_a + f256_b),
                        }
                    )

                # 16 x 16 cross-relation subspace orthogonality matrix O_{r1, r2} = (1/k) ||U_r1^T U_r2||_F^2
                def _compute_ortho_mat(bases: Mapping[str, np.ndarray | None]) -> tuple[list[list[float | None]], dict[str, float]]:
                    n_rel = len(SPECTRAL_RELATION_ORDER)
                    mat: list[list[float | None]] = [[None for _ in range(n_rel)] for _ in range(n_rel)]
                    off_all, off_s1_s1, off_s2_s2, off_s1_s2 = [], [], [], []
                    for i, r1 in enumerate(SPECTRAL_RELATION_ORDER):
                        u1 = bases.get(r1)
                        for j, r2 in enumerate(SPECTRAL_RELATION_ORDER):
                            u2 = bases.get(r2)
                            if u1 is None or u2 is None:
                                continue
                            k_eff = min(int(u1.shape[1]), int(u2.shape[1]))
                            if k_eff < 1:
                                continue
                            ov = float(np.sum((u1.T @ u2) ** 2) / float(k_eff))
                            ov = max(0.0, min(1.0, ov))
                            mat[i][j] = ov
                            if i != j:
                                off_all.append(ov)
                                s1_1 = r1 in SPECTRAL_S1_RELATIONS
                                s1_2 = r2 in SPECTRAL_S1_RELATIONS
                                if s1_1 and s1_2:
                                    off_s1_s1.append(ov)
                                elif (not s1_1) and (not s1_2):
                                    off_s2_s2.append(ov)
                                else:
                                    off_s1_s2.append(ov)
                    stats = {
                        "mean_off_diag": float(np.mean(off_all)) if off_all else float("nan"),
                        "mean_within_S1": float(np.mean(off_s1_s1)) if off_s1_s1 else float("nan"),
                        "mean_within_S2": float(np.mean(off_s2_s2)) if off_s2_s2 else float("nan"),
                        "mean_between_S1_S2": float(np.mean(off_s1_s2)) if off_s1_s2 else float("nan"),
                    }
                    return mat, stats

                ortho_matrix_B, ortho_stats_B = _compute_ortho_mat(basis_B)
                ortho_matrix_A, ortho_stats_A = _compute_ortho_mat(basis_A)
                ortho_summary = {"recipient_B": ortho_stats_B, "donor_A": ortho_stats_A}

        # Join Phase 0 pca256 / full transfer retention & dark_mem unlock rate by relation
        if p0_pf_p.is_file():
            pf0 = load_npz(p0_pf_p)
            if all(k in pf0 for k in ("test_pair_target_ids", "test_pair_rot_donor_key", "test_pair_pca256_donor_key")):
                phase0_transfer_available = True
                t_ids = pf0["test_pair_target_ids"].astype(str)
                y_full = pf0["test_pair_rot_donor_key"].astype(np.float64)
                y_pca = pf0["test_pair_pca256_donor_key"].astype(np.float64)

                by_rel_full: dict[str, list[float]] = defaultdict(list)
                by_rel_pca: dict[str, list[float]] = defaultdict(list)
                s1_diff_p0, s1_c_p0, s1_r_p0 = [], [], []
                s2_diff_p0, s2_c_p0, s2_r_p0 = [], [], []

                for idx_p, tid in enumerate(t_ids):
                    frec = fact_by_id.get(tid)
                    if frec is None:
                        continue
                    rel = str(frec["relation"])
                    if rel not in per_rel:
                        continue
                    by_rel_full[rel].append(float(y_full[idx_p]))
                    by_rel_pca[rel].append(float(y_pca[idx_p]))
                    # Per-pair drop: pca256 - full (0 = full retention, negative = loss under 256 PCs)
                    d_pf = float(y_pca[idx_p] - y_full[idx_p])
                    cl = normalize_text_nfkc(str(frec.get("obj", tid)))
                    if rel in SPECTRAL_S1_RELATIONS:
                        s1_diff_p0.append(d_pf)
                        s1_c_p0.append(cl)
                        s1_r_p0.append(rel)
                    else:
                        s2_diff_p0.append(d_pf)
                        s2_c_p0.append(cl)
                        s2_r_p0.append(rel)

                for rel in SPECTRAL_RELATION_ORDER:
                    if by_rel_full[rel]:
                        m_full = float(np.mean(by_rel_full[rel]))
                        m_pca = float(np.mean(by_rel_pca[rel]))
                        per_rel[rel].update(
                            {
                                "n_phase0_pairs": len(by_rel_full[rel]),
                                "rot_full_acc": m_full,
                                "rot_pca256_acc": m_pca,
                                "pca256_retention": float(m_pca / m_full) if m_full > 1e-8 else float("nan"),
                            }
                        )

                s1_vs_s2_per_fact["phase0_pca256_minus_full_acc"] = _s1_vs_s2_cluster_bootstrap(
                    np.asarray(s1_diff_p0, dtype=np.float64), s1_c_p0, s1_r_p0,
                    np.asarray(s2_diff_p0, dtype=np.float64), s2_c_p0, s2_r_p0,
                    n_boot=n_boot, alpha=alpha, seed=(seed, "spec_p0_pca"),
                )

            if all(k in pf0 for k in ("dark_mem_fact_ids", "dark_mem_rot_acc_multi")):
                dm_ids = pf0["dark_mem_fact_ids"].astype(str)
                dm_acc = pf0["dark_mem_rot_acc_multi"].astype(np.float64)
                by_rel_dm: dict[str, list[float]] = defaultdict(list)
                s1_dm, s1_c_dm, s1_r_dm = [], [], []
                s2_dm, s2_c_dm, s2_r_dm = [], [], []
                for idx_d, did in enumerate(dm_ids):
                    frec = fact_by_id.get(did)
                    if frec is None:
                        continue
                    rel = str(frec["relation"])
                    if rel not in per_rel:
                        continue
                    v = float(dm_acc[idx_d])
                    by_rel_dm[rel].append(v)
                    cl = normalize_text_nfkc(str(frec.get("obj", did)))
                    if rel in SPECTRAL_S1_RELATIONS:
                        s1_dm.append(v)
                        s1_c_dm.append(cl)
                        s1_r_dm.append(rel)
                    else:
                        s2_dm.append(v)
                        s2_c_dm.append(cl)
                        s2_r_dm.append(rel)
                for rel in SPECTRAL_RELATION_ORDER:
                    if by_rel_dm[rel]:
                        per_rel[rel]["n_dark_mem"] = len(by_rel_dm[rel])
                        per_rel[rel]["dark_mem_unlock_rate"] = float(np.mean(by_rel_dm[rel]))
                s1_vs_s2_per_fact["phase0_dark_mem_unlock"] = _s1_vs_s2_cluster_bootstrap(
                    np.asarray(s1_dm, dtype=np.float64), s1_c_dm, s1_r_dm,
                    np.asarray(s2_dm, dtype=np.float64), s2_c_dm, s2_r_dm,
                    n_boot=n_boot, alpha=alpha, seed=(seed, "spec_p0_dark"),
                )

    # ------------------------------------------------------------------
    # Part B: Phase 2 Per-Relation Native-minus-SVD Graft Gap (Acc & ΔLogP)
    # ------------------------------------------------------------------
    phase2_gap_available = False
    phase2_pair_ids: dict[str, str | None] = {"native_arm_id": None, "svd_arm_id": None}

    if p2_path is not None and (p2_path / "phase2_summary.json").is_file():
        p2_summ = load_json(p2_path / "phase2_summary.json")
        arms_meta = p2_summ.get("arms", {})
        npz_map = _load_arm_npz_map(p2_path)

        val_k = p2_summ.get("val_best_k")
        nat_id = _find_exact_arm_id(
            arms_meta, arm_type="native_topk_jlens", regime="2A", pos_mode="all_pos", k_val=val_k, ematched=False
        )
        if nat_id is None:
            nat_id = _find_exact_arm_id(
                arms_meta, arm_type="native_topk_jlens", regime="2A", pos_mode="all_pos", k_val=None, ematched=False
            )
        if nat_id is not None:
            ref_k = arms_meta[nat_id].get("k")
            ref_pm = arms_meta[nat_id].get("pos_mode", "all_pos")
            # Prefer iso-energy matched svd_matched_rank_share; fall back to raw if ematched absent
            svd_id = _find_exact_arm_id(
                arms_meta, arm_type="svd_matched_rank_share", regime="2A", pos_mode=ref_pm, k_val=ref_k, ematched=True
            ) or _find_exact_arm_id(
                arms_meta, arm_type="svd_matched_rank_share", regime="2A", pos_mode=ref_pm, k_val=ref_k, ematched=False
            )
            phase2_pair_ids = {"native_arm_id": nat_id, "svd_arm_id": svd_id}

            if svd_id is not None and nat_id in npz_map and svd_id in npz_map:
                nat_npz = npz_map[nat_id]
                svd_npz = npz_map[svd_id]
                _assert_aligned_fact_ids(nat_npz, svd_npz, nat_id, svd_id)
                phase2_gap_available = True

                diff_acc = nat_npz["acc_multi_t1"].astype(np.float64) - svd_npz["acc_multi_t1"].astype(np.float64)
                diff_dlp = nat_npz["delta_logp_t1"].astype(np.float64) - svd_npz["delta_logp_t1"].astype(np.float64)
                rels_p2 = nat_npz["relations"].astype(str)
                cl_p2 = nat_npz["clusters"].astype(str) if "clusters" in nat_npz else nat_npz["fact_ids"].astype(str)

                for rel in SPECTRAL_RELATION_ORDER:
                    m = rels_p2 == rel
                    if int(m.sum()) > 0:
                        per_rel[rel].update(
                            {
                                "n_phase2_absent": int(m.sum()),
                                "p2_native_acc_t1": float(nat_npz["acc_multi_t1"][m].mean()),
                                "p2_svd_acc_t1": float(svd_npz["acc_multi_t1"][m].mean()),
                                "p2_native_minus_svd_acc_t1": float(diff_acc[m].mean()),
                                "p2_native_dlp_t1": float(nat_npz["delta_logp_t1"][m].mean()),
                                "p2_svd_dlp_t1": float(svd_npz["delta_logp_t1"][m].mean()),
                                "p2_native_minus_svd_dlp_t1": float(diff_dlp[m].mean()),
                            }
                        )

                s1_m = np.array([r in SPECTRAL_S1_RELATIONS for r in rels_p2], dtype=bool)
                s2_m = np.array([r in SPECTRAL_S2_RELATIONS for r in rels_p2], dtype=bool)
                s1_vs_s2_per_fact["phase2_native_minus_svd_acc_t1"] = _s1_vs_s2_cluster_bootstrap(
                    diff_acc[s1_m], cl_p2[s1_m].tolist(), rels_p2[s1_m].tolist(),
                    diff_acc[s2_m], cl_p2[s2_m].tolist(), rels_p2[s2_m].tolist(),
                    n_boot=n_boot, alpha=alpha, seed=(seed, "spec_p2_acc"),
                )
                s1_vs_s2_per_fact["phase2_native_minus_svd_dlp_t1"] = _s1_vs_s2_cluster_bootstrap(
                    diff_dlp[s1_m], cl_p2[s1_m].tolist(), rels_p2[s1_m].tolist(),
                    diff_dlp[s2_m], cl_p2[s2_m].tolist(), rels_p2[s2_m].tolist(),
                    n_boot=n_boot, alpha=alpha, seed=(seed, "spec_p2_dlp"),
                )

    # ------------------------------------------------------------------
    # Part C: Relation-Level S1 vs S2 Bootstrap, Spearman Correlations & Litmus Controls
    # ------------------------------------------------------------------
    rel_level_s1_vs_s2: dict[str, Any] = {}
    for mk in (
        "cka_lin",
        "r_eff",
        "e8",
        "f_256",
        "h_emp_subj_per_ans",
        "h_emp_inv_entropy",
        "pca256_retention",
        "dark_mem_unlock_rate",
        "p2_native_minus_svd_acc_t1",
        "p2_native_minus_svd_dlp_t1",
    ):
        res_m = _relation_level_s1_vs_s2_boot(per_rel, mk, n_boot=n_boot, alpha=alpha, seed=(seed, mk))
        if res_m.get("available"):
            rel_level_s1_vs_s2[mk] = res_m

    spearman_table: dict[str, Any] = {}
    x_keys = ("f_256", "cka_lin", "h_emp_subj_per_ans", "e8")
    y_keys = ("pca256_retention", "dark_mem_unlock_rate", "p2_native_minus_svd_acc_t1", "p2_native_minus_svd_dlp_t1")
    for xk in x_keys:
        xs = [_safe_float(per_rel[r].get(xk)) for r in SPECTRAL_RELATION_ORDER]
        for yk in y_keys:
            ys = [_safe_float(per_rel[r].get(yk)) for r in SPECTRAL_RELATION_ORDER]
            sp = _spearman_corr(xs, ys)
            if sp["n"] >= 3:
                spearman_table[f"{xk}__vs__{yk}"] = sp

    # Explicit cross-classification litmus controls:
    #   1. `genre` (Type-II & S1) vs other Type-II (`author`, `director`, `composer`, `producer`, `screenwriter`)
    #   2. `father` & `mother` (Type-I & S2) vs other Type-I (`capital`, `capital of`, `country`, `place of birth`, `color`, `sport`, `religion`, `occupation`)
    other_type2 = [r for r in SPECTRAL_RELATION_ORDER if RELATION_TO_TYPE.get(r) == "Type-II" and r != "genre"]
    other_type1 = [r for r in SPECTRAL_RELATION_ORDER if RELATION_TO_TYPE.get(r) == "Type-I" and r not in ("father", "mother")]

    litmus_metrics = (
        "cka_lin",
        "f_256",
        "r_eff",
        "e8",
        "h_emp_subj_per_ans",
        "pca256_retention",
        "dark_mem_unlock_rate",
        "p2_native_minus_svd_acc_t1",
        "p2_native_minus_svd_dlp_t1",
    )

    def _mean_over(rels: Sequence[str], key: str) -> float | None:
        vs = [_safe_float(per_rel[r].get(key)) for r in rels]
        vs = [v for v in vs if math.isfinite(v)]
        return float(np.mean(vs)) if vs else None

    genre_vs_type2: dict[str, Any] = {}
    parents_vs_type1: dict[str, Any] = {}
    for mk in litmus_metrics:
        g_v = _safe_float(per_rel["genre"].get(mk))
        o2_v = _mean_over(other_type2, mk)
        if math.isfinite(g_v) and o2_v is not None:
            genre_vs_type2[mk] = {"genre": g_v, "other_type_II_mean": o2_v, "delta_genre_minus_other_II": g_v - o2_v}

        p_v = _mean_over(("father", "mother"), mk)
        o1_v = _mean_over(other_type1, mk)
        if p_v is not None and o1_v is not None:
            parents_vs_type1[mk] = {
                "father_mother_mean": p_v,
                "other_type_I_mean": o1_v,
                "delta_parents_minus_other_I": p_v - o1_v,
            }

    return {
        "available": bool(phase0_acts_available or phase0_transfer_available or phase2_gap_available),
        "reference": "Karkada et al. (Jun 2026), arXiv:2602.15029",
        "phase0_acts_available": phase0_acts_available,
        "phase0_transfer_available": phase0_transfer_available,
        "phase2_gap_available": phase2_gap_available,
        "best_layer_pair": best_layer_pair,
        "pca_k_used": pca_k_used,
        "phase2_pair_ids": phase2_pair_ids,
        "taxonomy": {
            "S1": sorted(SPECTRAL_S1_RELATIONS),
            "S2": sorted(SPECTRAL_S2_RELATIONS),
            "relation_order": list(SPECTRAL_RELATION_ORDER),
            "litmus_controls": SPECTRAL_LITMUS_CONTROLS,
        },
        "per_relation": per_rel,
        "subspace_orthogonality_16x16": {
            "relation_order": list(SPECTRAL_RELATION_ORDER),
            "O_recipient_B": ortho_matrix_B,
            "O_donor_A": ortho_matrix_A,
            "summary": ortho_summary,
        },
        "s1_vs_s2_per_fact_cluster_bootstrap": s1_vs_s2_per_fact,
        "s1_vs_s2_relation_level_bootstrap": rel_level_s1_vs_s2,
        "spearman_correlations": spearman_table,
        "litmus_checks": {
            "genre_TypeII_S1_vs_other_TypeII": genre_vs_type2,
            "father_mother_TypeI_S2_vs_other_TypeI": parents_vs_type1,
        },
    }


def plot_fig5_spectral_symmetry(
    spectral: dict[str, Any] | None,
    out_path: Path,
) -> Path:
    """Render publication-ready 3-panel 300 DPI Spectral-Symmetry Dissociation figure (arXiv:2602.15029)."""
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.9), dpi=300)
    fig.suptitle(
        "KEYGRAFT Spectral-Symmetry Dissociation (Karkada et al., arXiv:2602.15029): S1 Subspace vs S2 Sparse",
        fontsize=12,
        fontweight="bold",
    )

    if not spectral or not spectral.get("available"):
        titles = [
            "A: f_256(r) vs Phase 0 PCA-256 Retention",
            "B: f_256(r) vs Phase 2 Native - SVD Gap",
            "C: 16x16 Cross-Relation Orthogonality O_{r1,r2}",
        ]
        for ax, t in zip(axes, titles):
            ax.text(0.5, 0.5, "Spectral artifacts not available", ha="center", va="center", color="#666666")
            ax.set_title(t, fontsize=10)
            _style_ax(ax)
        fig.tight_layout()
        fig.savefig(out_path, dpi=300)
        plt.close(fig)
        return out_path

    per_rel: dict[str, dict[str, Any]] = spectral.get("per_relation", {})
    spear = spectral.get("spearman_correlations", {})

    s1_color = "#00897b"  # Teal for S1 (low-rank symmetric / high multiplicity)
    s2_color = "#d84315"  # Vermilion for S2 (sparse / low multiplicity)

    def _scatter_panel(
        ax: plt.Axes,
        x_key: str,
        x_label: str,
        y_key: str,
        y_label: str,
        title: str,
        y_scale: float = 1.0,
    ) -> int:
        plotted = 0
        seen_legend: set[str] = set()
        for rel in SPECTRAL_RELATION_ORDER:
            rec = per_rel.get(rel, {})
            xv = _safe_float(rec.get(x_key))
            yv = _safe_float(rec.get(y_key))
            if not (math.isfinite(xv) and math.isfinite(yv)):
                continue
            is_s1 = rel in SPECTRAL_S1_RELATIONS
            is_t1 = RELATION_TO_TYPE.get(rel) == "Type-I"
            col = s1_color if is_s1 else s2_color
            mk = "o" if is_t1 else "D"
            lbl = f"{'S1' if is_s1 else 'S2'} / {'Type-I' if is_t1 else 'Type-II'}"
            show_lbl = lbl if lbl not in seen_legend else None
            if show_lbl:
                seen_legend.add(lbl)
            is_litmus = rel in SPECTRAL_LITMUS_CONTROLS
            ax.scatter(
                xv,
                yv * y_scale,
                c=col,
                marker=mk,
                s=95 if is_litmus else 62,
                edgecolors="#000000" if is_litmus else "#222222",
                linewidths=1.4 if is_litmus else 0.5,
                alpha=0.92,
                label=show_lbl,
                zorder=5 if is_litmus else 3,
            )
            if is_litmus:
                offsets = {"genre": (7, 6), "father": (7, 4), "mother": (7, -12)}
                ax.annotate(
                    rel,
                    (xv, yv * y_scale),
                    xytext=offsets.get(rel, (6, 5)),
                    textcoords="offset points",
                    fontsize=8.3,
                    fontweight="bold",
                    color="#111111",
                    bbox={"boxstyle": "round,pad=0.18", "fc": "#fffde7", "ec": col, "lw": 0.8, "alpha": 0.92},
                    zorder=6,
                )
            plotted += 1

        sp_rec = spear.get(f"{x_key}__vs__{y_key}", {})
        rho = _safe_float(sp_rec.get("rho"))
        pval = _safe_float(sp_rec.get("p_value"))
        if math.isfinite(rho):
            p_txt = f", p={pval:.3g}" if math.isfinite(pval) else ""
            ax.text(
                0.03,
                0.96,
                f"Spearman ρ = {rho:+.2f}{p_txt}",
                transform=ax.transAxes,
                va="top",
                ha="left",
                fontsize=8.5,
                bbox={"boxstyle": "round,pad=0.22", "fc": "white", "ec": "#cccccc", "alpha": 0.9},
            )
        ax.set_xlabel(x_label, fontsize=9.5)
        ax.set_ylabel(y_label, fontsize=9.5)
        ax.set_title(title, fontsize=10.2)
        if plotted > 0:
            ax.legend(fontsize=7.6, frameon=False, loc="lower right")
        _style_ax(ax)
        return plotted

    def _has_spread(key: str) -> bool:
        vals = [_safe_float(per_rel[r].get(key)) for r in SPECTRAL_RELATION_ORDER]
        vals = [v for v in vals if math.isfinite(v)]
        return len(vals) >= 3 and (max(vals) - min(vals)) > 1e-6

    # Pick f_256(r) on real models (d > 256); gracefully fall back to E_8(r) on tiny synthetic dryruns (d <= 256)
    if _has_spread("f_256"):
        spec_x_key = "f_256"
        spec_x_lbl = "Global Top-256 PC Capture f_256(r)"
        spec_x_short = "f_256(r)"
    elif _has_spread("e8"):
        spec_x_key = "e8"
        spec_x_lbl = "Top-8 Variance Concentration E_8(r)"
        spec_x_short = "E_8(r)"
    elif _has_spread("cka_lin"):
        spec_x_key = "cka_lin"
        spec_x_lbl = "Cross-Model Linear CKA_lin(r)"
        spec_x_short = "CKA_lin(r)"
    else:
        spec_x_key = ""
        spec_x_lbl = ""
        spec_x_short = ""

    # Panel A: f_256(r) (or E_8) vs Phase 0 pca256/full retention -> dark_mem unlock -> CKA_lin(r)
    has_p0_ret = any(math.isfinite(_safe_float(per_rel[r].get("pca256_retention"))) for r in SPECTRAL_RELATION_ORDER)
    has_p0_dm = any(math.isfinite(_safe_float(per_rel[r].get("dark_mem_unlock_rate"))) for r in SPECTRAL_RELATION_ORDER)
    has_cka = any(math.isfinite(_safe_float(per_rel[r].get("cka_lin"))) for r in SPECTRAL_RELATION_ORDER)

    if spec_x_key and has_p0_ret:
        _scatter_panel(
            axes[0],
            spec_x_key,
            spec_x_lbl,
            "pca256_retention",
            "Phase 0 PCA-256 / Full Retention (%)",
            f"A: {spec_x_short} vs Phase 0 PCA-256 Retention",
            y_scale=100.0,
        )
        if has_p0_dm:
            dm_boot = spectral.get("s1_vs_s2_per_fact_cluster_bootstrap", {}).get("phase0_dark_mem_unlock", {})
            if dm_boot.get("available"):
                axes[0].text(
                    0.03,
                    0.85,
                    f"Dark-Mem: S1={dm_boot['s1_mean']*100:.1f}% vs S2={dm_boot['s2_mean']*100:.1f}%",
                    transform=axes[0].transAxes,
                    va="top",
                    ha="left",
                    fontsize=7.8,
                    bbox={"boxstyle": "round,pad=0.2", "fc": "#f5f5f5", "ec": "#cccccc", "alpha": 0.9},
                )
    elif spec_x_key and has_p0_dm and _has_spread("dark_mem_unlock_rate"):
        _scatter_panel(
            axes[0],
            spec_x_key,
            spec_x_lbl,
            "dark_mem_unlock_rate",
            "Phase 0 Dark-Memory Unlock Rate (%)",
            f"A: {spec_x_short} vs Phase 0 Dark-Memory Unlock",
            y_scale=100.0,
        )
    elif spec_x_key and has_cka and spec_x_key != "cka_lin":
        _scatter_panel(
            axes[0],
            spec_x_key,
            spec_x_lbl,
            "cka_lin",
            "Cross-Model Linear CKA_lin(r)",
            f"A: {spec_x_short} vs Cross-Model CKA_lin(r)",
            y_scale=1.0,
        )
    else:
        axes[0].text(0.5, 0.5, "Phase 0 activations not provided\n(supply --phase0-dir for Panel A)", ha="center", va="center", color="#666666", fontsize=9.5)
        axes[0].set_title("A: f_256(r) vs Phase 0 PCA-256 Retention", fontsize=10.2)
        _style_ax(axes[0])

    # Panel B: f_256(r) (or E_8 / bar fallback if no Phase 0) vs Phase 2 Native-minus-SVD graft gap
    has_p2_acc = any(
        math.isfinite(_safe_float(per_rel[r].get("p2_native_minus_svd_acc_t1")))
        and abs(_safe_float(per_rel[r].get("p2_native_minus_svd_acc_t1"), 0.0)) > 1e-9
        for r in SPECTRAL_RELATION_ORDER
    )
    has_p2_dlp = any(math.isfinite(_safe_float(per_rel[r].get("p2_native_minus_svd_dlp_t1"))) for r in SPECTRAL_RELATION_ORDER)

    if has_p2_acc and spec_x_key:
        _scatter_panel(
            axes[1],
            spec_x_key,
            spec_x_lbl,
            "p2_native_minus_svd_acc_t1",
            "Native - SVD Acc_multi(T1) (pp)",
            f"B: {spec_x_short} vs Phase 2 Native - SVD Gap",
            y_scale=100.0,
        )
        axes[1].axhline(0.0, color="#444444", linestyle="--", linewidth=0.9)
    elif has_p2_dlp and spec_x_key:
        _scatter_panel(
            axes[1],
            spec_x_key,
            spec_x_lbl,
            "p2_native_minus_svd_dlp_t1",
            "Native - SVD ΔLogP(T1) (nats/tok)",
            f"B: {spec_x_short} vs Phase 2 Native - SVD ΔLogP Gap",
            y_scale=1.0,
        )
        axes[1].axhline(0.0, color="#444444", linestyle="--", linewidth=0.9)
    elif has_p2_dlp:
        # Phase 2 only (no Phase 0 spectral x): plot per-relation Native-minus-SVD ΔLogP bar chart colored S1 vs S2
        rels_avail = [r for r in SPECTRAL_RELATION_ORDER if math.isfinite(_safe_float(per_rel[r].get("p2_native_minus_svd_dlp_t1")))]
        vals_b = [float(per_rel[r]["p2_native_minus_svd_dlp_t1"]) for r in rels_avail]
        cols_b = [s1_color if r in SPECTRAL_S1_RELATIONS else s2_color for r in rels_avail]
        xb = np.arange(len(rels_avail))
        axes[1].bar(xb, vals_b, color=cols_b, edgecolor="#222222", linewidth=0.5)
        axes[1].axhline(0.0, color="#333333", linewidth=0.8)
        axes[1].set_xticks(xb)
        axes[1].set_xticklabels(rels_avail, rotation=40, ha="right", fontsize=7.5)
        axes[1].set_ylabel("Native - SVD ΔLogP(T1) (nats/tok)", fontsize=9.0)
        axes[1].set_title("B: Phase 2 Native - SVD Gap (S1 Teal vs S2 Red)", fontsize=10.0)
        _style_ax(axes[1])
    else:
        axes[1].text(0.5, 0.5, "Phase 2 native/SVD arms not provided", ha="center", va="center", color="#666666", fontsize=9.5)
        axes[1].set_title("B: f_256(r) vs Phase 2 Native - SVD Gap", fontsize=10.2)
        _style_ax(axes[1])

    # Panel C: 16 x 16 Cross-Relation Subspace Orthogonality Heatmap O_{r1, r2} (Theorem 5!)
    ortho_raw = spectral.get("subspace_orthogonality_16x16", {}).get("O_recipient_B")
    if ortho_raw is not None:
        mat = np.array([[np.nan if v is None else float(v) for v in row] for row in ortho_raw], dtype=np.float64)
        im = axes[2].imshow(mat, vmin=0.0, vmax=1.0, cmap="viridis", aspect="equal")
        n_s1 = len(SPECTRAL_S1_RELATIONS)
        # White block divider separating S1 (0..8) from S2 (9..15)
        axes[2].axhline(n_s1 - 0.5, color="white", linewidth=1.8, linestyle="--")
        axes[2].axvline(n_s1 - 0.5, color="white", linewidth=1.8, linestyle="--")
        full_lbls = list(SPECTRAL_RELATION_ORDER)
        ticks = np.arange(len(SPECTRAL_RELATION_ORDER))
        axes[2].set_xticks(ticks)
        axes[2].set_xticklabels(full_lbls, rotation=55, ha="right", fontsize=6.8)
        axes[2].set_yticks(ticks)
        axes[2].set_yticklabels(full_lbls, fontsize=6.8)
        off_b = _safe_float(spectral["subspace_orthogonality_16x16"].get("summary", {}).get("recipient_B", {}).get("mean_off_diag"))
        sub_t = f" (off-diag={off_b:.3f})" if math.isfinite(off_b) else ""
        axes[2].set_title(f"C: 16×16 Subspace Overlap O_{{r1,r2}}{sub_t}", fontsize=10.0)
        cbar = fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=7.5)
        cbar.set_label("(1/k) ||U_r1^T U_r2||_F^2", fontsize=8.0)
    else:
        axes[2].text(0.5, 0.5, "Phase 0 residual matrices not provided\n(supply --phase0-dir for 16×16 heatmap)", ha="center", va="center", color="#666666", fontsize=9.2)
        axes[2].set_title("C: 16×16 Subspace Overlap O_{r1,r2}", fontsize=10.0)
        _style_ax(axes[2])

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Strict JSON Sanitizer & CLI Entrypoint
# ---------------------------------------------------------------------------


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.floating):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="analyze",
        description="KEYGRAFT Statistical Analysis, Outcome Classifier (A1-C2), Sample Audit & Plotting",
    )
    p.add_argument("--phase0-dir", default=None, help="Path to phase0 directory or phase0_summary.json")
    p.add_argument("--phase1-dir", default=None, help="Path to phase1 directory or phase1_summary.json")
    p.add_argument("--phase2-dir", default=None, help="Path to phase2 directory or phase2_summary.json")
    p.add_argument("--out-dir", default="results/keygraft/analysis", help="Output directory for report & figures")
    p.add_argument("--n-boot", type=int, default=10000, help="Stratified cluster bootstrap draws (default 10000)")
    p.add_argument("--alpha", type=float, default=0.05, help="Family-wise significance level (default 0.05)")
    p.add_argument("--seed", type=int, default=0, help="Deterministic SHA-256 bootstrap seed")
    p.add_argument("--max-sample-excerpts", type=int, default=5, help="Max raw sample excerpts printed per arm")
    p.add_argument("--no-plots", action="store_true", help="Skip generating matplotlib PNG figures")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    phase0, p0_dir = _resolve_summary(args.phase0_dir, "phase0_summary.json")
    phase1, p1_dir = _resolve_summary(args.phase1_dir, "phase1_summary.json")
    phase2, p2_dir = _resolve_summary(args.phase2_dir, "phase2_summary.json")

    p1_stats = analyze_phase1_families(phase1, p1_dir, n_boot=args.n_boot, alpha=args.alpha, seed=args.seed)
    p2_stats = analyze_phase2_family_f3(phase2, p2_dir, n_boot=args.n_boot, alpha=args.alpha, seed=args.seed)
    spectral_stats = analyze_spectral_symmetry_dissociation(
        p0_dir, p1_dir, p2_dir, n_boot=args.n_boot, alpha=args.alpha, seed=args.seed
    )
    verdict = classify_preregistered_outcome(phase0, phase1, phase2, p1_stats, p2_stats)

    preferred_arms = [p2_stats["primary_native_arm_id"]] if p2_stats.get("primary_native_arm_id") else None
    excerpts = collect_sample_excerpts(p2_dir, max_per_arm=args.max_sample_excerpts, preferred_arms=preferred_arms)

    figures: dict[str, str] = {}
    if not args.no_plots:
        figures["fig1"] = str(plot_fig1_phase0(phase0, out_dir / "fig1_phase0_repro_planted.png"))
        figures["fig2"] = str(plot_fig2_phase1(phase1, out_dir / "fig2_phase1_neuron_moe_anatomy.png"))
        figures["fig3"] = str(plot_fig3_phase2_arms(phase2, p2_stats, out_dir / "fig3_phase2_graft_vs_controls.png"))
        figures["fig4"] = str(plot_fig4_viability_tradeoff(phase2, out_dir / "fig4_spillover_viability_tradeoff.png"))
        figures["fig5"] = str(plot_fig5_spectral_symmetry(spectral_stats, out_dir / "fig5_spectral_symmetry.png"))

    report = {
        "schema_version": "keygraft_analysis_v1",
        "n_boot": int(args.n_boot),
        "alpha": float(args.alpha),
        "seed": int(args.seed),
        "inputs": {
            "phase0_loaded": phase0 is not None,
            "phase1_loaded": phase1 is not None,
            "phase2_loaded": phase2 is not None,
        },
        "verdict": verdict,
        "phase1_stats": p1_stats,
        "phase2_stats": p2_stats,
        "spectral_symmetry_2602_15029": spectral_stats,
        "figures": figures,
        "sample_excerpts_count": {k: len(v) for k, v in excerpts.items()},
    }
    report_path = atomic_write_json(out_dir / "analysis_report.json", _sanitize_json(report))

    print("=" * 72)
    print(f"KEYGRAFT VERDICT: {verdict['label']}")
    print(f"Rationale: {verdict['rationale']}")
    print(f"Report saved: {report_path}")
    print("=" * 72)

    if p2_stats.get("family_F3_contrasts"):
        print(
            f"\nFamily F3 Paired Contrasts (k_mode={p2_stats.get('k_selection_mode')}, "
            f"fixed_family_size={p2_stats.get('fixed_family_size')}):"
        )
        print(f"{'Comparison':34s} {'dAcc':>8s} {'dLogP':>8s} {'McN p':>9s} {'Holm p':>9s} {'Sig':>5s}")
        for c in p2_stats["family_F3_contrasts"]:
            tag = f"{c['cmp_arm']}{'(E)' if c['cmp_ematched'] else ''}"
            if c.get("missing"):
                print(f"{tag:34s} {'MISSING':>8s} {'MISSING':>8s} {1.0:9.4g} {c['holm_mcnemar_adj_p']:9.4g} {'False':>5s}")
            else:
                print(
                    f"{tag:34s} {c['delta_acc']:+8.3f} {c['delta_logp']:+8.3f} "
                    f"{c['mcnemar_p']:9.4g} {c['holm_mcnemar_adj_p']:9.4g} {str(c['holm_mcnemar_rejected']):>5s}"
                )

    if excerpts:
        print("\nRaw Sample Excerpts (Metal-Check from samples/*.jsonl):")
        for arm_id, rows in list(excerpts.items())[:3]:
            print(f"\n--- {arm_id} ---")
            for r in rows[: args.max_sample_excerpts]:
                print(
                    f"  [{r.get('stratum')}] {r.get('fact_id')} | gold={r.get('gold_obj')!r} "
                    f"| base={r.get('base_gen_t1')!r} -> graft={r.get('graft_gen_t1')!r} "
                    f"| acc={r.get('acc_multi_t1')} dLogP={_safe_float(r.get('delta_logp_t1'), 0.0):+.3f}"
                )

    if figures:
        print("\nGenerated Figures:")
        for k, v in figures.items():
            print(f"  {k}: {v}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
