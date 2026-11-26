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
  5. Generates four publication-ready 300 DPI matplotlib figures:
       - fig1_phase0_repro_planted.png
       - fig2_phase1_neuron_moe_anatomy.png
       - fig3_phase2_graft_vs_controls.png
       - fig4_spillover_viability_tradeoff.png
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from studies.keygraft.lib.cache import atomic_write_json, load_json, load_npz
from studies.keygraft.lib.gates import read_jsonl_strict
from studies.keygraft.lib.stats import (
    delong_roc_test,
    holm_bonferroni,
    mcnemar_exact,
    paired_bootstrap_ci,
)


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

    # 1. E1.1 / E1.2 alignment >= 3x null
    conds_11 = e11.get("conditions", {}) if isinstance(e11, Mapping) else {}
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
    # Strict falsification (C2): ALL neuron-basis signals null/negative
    neuron_falsified = bool(
        (known_delta_auroc < 0.01 or not f1_by_name["E1.3_known_delong_M1_vs_M0"]["holm_rejected"])
        and (not restore_meets_bar)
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
    fig.savefig(out_path, dpi=300)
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
        m_names = ["Cosine", "WAO", "FCNR@64", "MoE J_exp"]
        swap_v = [
            _safe_float(e11_c.get("rot_donor_key", {}).get("cos_subj"), 0.0),
            _safe_float(e11_c.get("rot_donor_key", {}).get("wao_subj"), 0.0),
            _safe_float(e11_c.get("rot_donor_key", {}).get("fcnr64_subj"), 0.0),
            _safe_float(e12_c.get("rot_donor_key", {}).get("j_exp"), 0.0),
        ]
        null_v = [
            _safe_float(e11_c.get("shuffled_R", {}).get("cos_subj"), 0.0),
            _safe_float(e11_c.get("shuffled_R", {}).get("wao_subj"), 0.0),
            _safe_float(e11_c.get("shuffled_R", {}).get("fcnr64_subj"), 0.0),
            _safe_float(e12_c.get("shuffled_R", {}).get("j_exp"), 0.0),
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
    fig.savefig(out_path, dpi=300)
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
    fig.savefig(out_path, dpi=300)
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
    fig.savefig(out_path, dpi=300)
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

    phase0, _ = _resolve_summary(args.phase0_dir, "phase0_summary.json")
    phase1, p1_dir = _resolve_summary(args.phase1_dir, "phase1_summary.json")
    phase2, p2_dir = _resolve_summary(args.phase2_dir, "phase2_summary.json")

    p1_stats = analyze_phase1_families(phase1, p1_dir, n_boot=args.n_boot, alpha=args.alpha, seed=args.seed)
    p2_stats = analyze_phase2_family_f3(phase2, p2_dir, n_boot=args.n_boot, alpha=args.alpha, seed=args.seed)
    verdict = classify_preregistered_outcome(phase0, phase1, phase2, p1_stats, p2_stats)

    preferred_arms = [p2_stats["primary_native_arm_id"]] if p2_stats.get("primary_native_arm_id") else None
    excerpts = collect_sample_excerpts(p2_dir, max_per_arm=args.max_sample_excerpts, preferred_arms=preferred_arms)

    figures: dict[str, str] = {}
    if not args.no_plots:
        figures["fig1"] = str(plot_fig1_phase0(phase0, out_dir / "fig1_phase0_repro_planted.png"))
        figures["fig2"] = str(plot_fig2_phase1(phase1, out_dir / "fig2_phase1_neuron_moe_anatomy.png"))
        figures["fig3"] = str(plot_fig3_phase2_arms(phase2, p2_stats, out_dir / "fig3_phase2_graft_vs_controls.png"))
        figures["fig4"] = str(plot_fig4_viability_tradeoff(phase2, out_dir / "fig4_spillover_viability_tradeoff.png"))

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
