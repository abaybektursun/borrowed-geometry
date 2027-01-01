#!/usr/bin/env python3
"""Full Metal Audit of Weight-Only Order Parameters (Phi_K-comp, Phi_Platonic, Bento, Wang)
Across ALL Persisted Checkpoints on Disk (Exp 17A.1 + 17A.2 + 17A.4 + 17D + 17E + 17H + 17L).

Eliminates the silent 39/95 checkpoint drop in exp17a_physics_closure.py:856-875 and
computes exact tie-aware Mann-Whitney U AUROCs and inversion counts across all 9 cohorts:
  1. 17a1_code_56 (33 pos / 23 neg, 39 dropped — exact bug reproduction)
  2. 17a1_all95_mid50_labels (33 pos / 62 neg, 0 dropped)
  3. 17a1_all95_with_17a4_17a2_strict & 17a1_all95_with_17a4_17a2_generous
  4. 17a1_all95_c1a_lt_035_only
  5. all_standalone_models (incl. & excl. RowShuffle nulls; SmolLM2-135M/360M honestly NEG)
  6. unseen_open_models_post_17a1 (17 unseen models across 17D & 17L)
  7. thirdparty_protein_llms_17l_esm2 (ProGen2-S/M/L vs ProtGPT2 + ESM-2-35M/150M)
  8. matched_within_family_cohorts (88M n=3 Genesis, 17H 12 twins, 17H 36 ckpts, 17E 45 ckpts)
  9. grand_unified_pool (all unique checkpoints across 17a1 + 17d + 17e + 17h + 17l)

Writes: studies/borrowed_geometry/results/exp18_hardening/phi_full_audit.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from studies.borrowed_geometry.lib.exp17a_physics import compute_auroc_and_mann_whitney

RESULTS_ROOT = REPO_ROOT / "studies" / "borrowed_geometry" / "results"
OUT_PATH = RESULTS_ROOT / "exp18_hardening" / "phi_full_audit.json"

METRICS: tuple[tuple[str, str], ...] = (
    ("phi_kcomp", "Phi_K-comp"),
    ("phi_platonic", "Phi_Platonic"),
    ("phi_bento_single_head", "Bento"),
    ("phi_wang_unsigned", "Wang"),
)


def _load_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _eval_metric_cohort(
    records: Sequence[dict[str, Any]],
    label_fn: Callable[[dict[str, Any]], int | None],
    metric_key: str,
) -> dict[str, Any]:
    """Exact tie-aware Mann-Whitney U AUROC + inversion counts on non-null metric entries."""
    scores: list[float] = []
    labels: list[int] = []
    n_missing_metric = 0
    for rec in records:
        y = label_fn(rec)
        if y is None:
            continue
        v = rec.get(metric_key)
        if v is None:
            n_missing_metric += 1
            continue
        scores.append(float(v))
        labels.append(int(y))

    res = compute_auroc_and_mann_whitney(scores, labels)
    s_arr = np.asarray(scores, dtype=np.float64)
    y_arr = np.asarray(labels, dtype=np.int64)
    pos = s_arr[y_arr == 1]
    neg = s_arr[y_arr == 0]
    total_pairs = int(pos.size * neg.size)
    if total_pairs > 0:
        diff = pos[:, None] - neg[None, :]
        strict_inv = int(np.sum(diff < 0))
        ties = int(np.sum(diff == 0))
        tie_aware_inv = float(strict_inv + 0.5 * ties)
    else:
        strict_inv = 0
        ties = 0
        tie_aware_inv = 0.0

    return {
        "auroc": float(res["auroc"]),
        "u_stat": float(res["u_stat"]),
        "p_value": float(res["p_value"]),
        "n_pos": int(res["n_pos"]),
        "n_neg": int(res["n_neg"]),
        "n_total_scored": int(len(scores)),
        "n_missing_metric": int(n_missing_metric),
        "total_pairs": total_pairs,
        "inversions_tie_aware": tie_aware_inv,
        "inversions_strict": strict_inv,
        "ties": ties,
    }


def _eval_cohort(
    records: Sequence[dict[str, Any]],
    label_fn: Callable[[dict[str, Any]], int | None],
    description: str,
) -> dict[str, Any]:
    n_pos = 0
    n_neg = 0
    n_dropped = 0
    pos_ids: list[str] = []
    neg_ids: list[str] = []
    for r in records:
        y = label_fn(r)
        if y is None:
            n_dropped += 1
        elif y == 1:
            n_pos += 1
            pos_ids.append(str(r["id"]))
        else:
            n_neg += 1
            neg_ids.append(str(r["id"]))

    by_metric = {
        mk: _eval_metric_cohort(records, label_fn, mk)
        for mk, _ in METRICS
    }
    return {
        "description": description,
        "n_records_input": len(records),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "n_dropped": n_dropped,
        "metrics": by_metric,
        "pos_ids": pos_ids,
        "neg_ids": neg_ids,
    }


def load_17a1_and_rescues() -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, Any]]:
    d17a1 = _load_json(RESULTS_ROOT / "exp17a_full_p1" / "17a1_phase_diagram.json")
    rows = d17a1["rows"]

    # Load 17a4 Pythia autopsy items
    a4_map: dict[str, dict[str, Any]] = {}
    for p in sorted((RESULTS_ROOT / "exp17a_full_p1" / "17a4_pythia_autopsy" / "items").glob("*.json")):
        d = _load_json(p)
        if "scale" in d and "step" in d and "task" in d:
            cid = f"pythia_{d['scale']}_{d['step']}"
            a4_map.setdefault(cid, {})[str(d["task"])] = d

    # Load 17a2 beta unlock
    d17a2 = _load_json(RESULTS_ROOT / "exp17a_full_p2" / "17a2_beta_unlock.json")

    records: list[dict[str, Any]] = []
    for r in rows:
        cid = str(r["ckpt_id"])
        rec = {
            "id": cid,
            "source": "exp17a_full_p1/17a1_phase_diagram.json",
            "family": str(r["family"]),
            "universe": str(r["universe"]),
            "scale": str(r["scale"]),
            "tokens_m": float(r["tokens_m"]),
            "step": r.get("step"),
            "is_null": bool(r["is_null"]),
            "phi_kcomp": float(r["phi_kcomp"]),
            "phi_platonic": float(r["phi_platonic"]),
            "phi_bento_single_head": float(r["phi_bento_single_head"]),
            "phi_wang_unsigned": float(r["phi_wang_unsigned"]),
            "max_abs_ov_id": float(r.get("max_abs_ov_id", 0.0)),
            "p_prev_max": float(r.get("p_prev_max", 0.0)),
            "c1a_l64": None if r.get("c1a_l64") is None else float(r["c1a_l64"]),
            "c2_l64": None if r.get("c2_l64") is None else float(r["c2_l64"]),
            "p2_l64": None if r.get("p2_l64") is None else float(r["p2_l64"]),
            "a4_autopsy": a4_map.get(cid),
        }
        records.append(rec)
    return records, a4_map, d17a2


def load_unseen_open_models_post_17a1() -> list[dict[str, Any]]:
    """All 17 unique open models evaluated post-17A.1 across Exp 17D (v1/v4/v10/v11) & Exp 17L."""
    out: list[dict[str, Any]] = []

    # 1. Exp 17D v4 OOS (6 models: qwen25_0.5b, qwen25_1.5b, smollm2_135m, smollm2_360m, bert_base_uncased, esm2_t12_35M)
    d_v4 = _load_json(RESULTS_ROOT / "exp17d_colab_v4" / "exp17d_v4" / "oos_phi_generalization.json")
    for r in d_v4["rows"]:
        mid = str(r["model_id"])
        # Honest empirical labeling:
        # - qwen25_0.5b (C1a=0.183, C2=0.121) -> POS
        # - qwen25_1.5b (C1a=0.144, C2=0.162) -> POS
        # - smollm2_135m (C1a=1.011, C2=0.474; v5 26-cell beta sweep 0.990-1.075) -> NEG (mislabeled POS in 17d v4!)
        # - smollm2_360m (C1a=0.519, C2=0.342; v5 26-cell beta sweep best=0.659, no beta unlock) -> NEG on C1a / strict
        # - bert_base_uncased, esm2_t12_35M (bidirectional MLM) -> NEG
        emp_pos = mid in ("qwen25_0.5b", "qwen25_1.5b")
        out.append({
            "id": mid,
            "source": "exp17d_colab_v4/exp17d_v4/oos_phi_generalization.json",
            "family": str(r.get("arch", "oos_17d_v4")),
            "phi_kcomp": float(r["phi_kcomp"]),
            "phi_platonic": float(r["phi_platonic"]),
            "phi_bento_single_head": float(r["phi_bento_single_head"]),
            "phi_wang_unsigned": float(r["phi_wang_unsigned"]),
            "c1a_l64": None if r.get("c1a_l64") is None else float(r["c1a_l64"]),
            "c2_l64": None if r.get("c2_l64") is None else float(r["c2_l64"]),
            "expected_positive_in_17d_v4": bool(r.get("expected_positive", False)),
            "empirical_positive": emp_pos,
            "empirical_positive_c2_generous": emp_pos or (mid == "smollm2_360m"),
            "is_protein_llm": mid.startswith("esm2_"),
        })

    # 2. Exp 17D v1 MLM trap (2 models: esm2_t30_150M, roberta_base)
    d_mlm = _load_json(RESULTS_ROOT / "exp17d_colab" / "exp17d" / "mlm_and_duality.json")
    for r in d_mlm["mlm_trap"]:
        mid = str(r["model_id"])
        out.append({
            "id": mid,
            "source": "exp17d_colab/exp17d/mlm_and_duality.json",
            "family": str(r.get("arch", "mlm")),
            "phi_kcomp": float(r["phi_kcomp_mask_agnostic"]),
            "phi_platonic": float(r["phi_platonic"]),
            "phi_bento_single_head": float(r["phi_bento_single_head"]),
            "phi_wang_unsigned": float(r["phi_wang_unsigned"]),
            "c1a_l64": None,
            "c2_l64": None,
            "empirical_positive": False,
            "empirical_positive_c2_generous": False,
            "is_protein_llm": mid.startswith("esm2_"),
        })

    # 3. Exp 17D v10 Abs-PE English LLMs (3 new models: gpt2_medium, opt_350m, gpt2_large; pythia_410m & qwen25_0.5b already counted)
    for name in ("gpt2_medium", "opt_350m", "gpt2_large"):
        p = RESULTS_ROOT / "exp17d_colab_v10" / "exp17d_v10" / "rope_vs_abspos_disentanglement" / "items" / f"{name}.json"
        r = _load_json(p)
        c1a_v = None
        c2_v = None
        conds = r.get("conditions", {})
        if isinstance(conds, dict):
            nat = conds.get("native_pe", {})
            if isinstance(nat, dict):
                c1a_v = nat.get("c1a_l64")
                c2_v = nat.get("c2_l64")
        out.append({
            "id": name,
            "source": str(p.relative_to(RESULTS_ROOT)),
            "family": str(r.get("pe_type", "abs_learned")),
            "phi_kcomp": float(r["phi_kcomp"]),
            "phi_platonic": float(r["phi_platonic"]),
            "phi_bento_single_head": float(r["phi_bento_single_head"]),
            "phi_wang_unsigned": float(r["phi_wang_unsigned"]),
            "c1a_l64": None if c1a_v is None else float(c1a_v),
            "c2_l64": None if c2_v is None else float(c2_v),
            "empirical_positive": False,
            "empirical_positive_c2_generous": False,
            "is_protein_llm": False,
        })

    # 4. Exp 17D v11 ALiBi LLMs (2 new models: bloom_560m, bloom_1b1)
    for name in ("bloom_560m", "bloom_1b1"):
        p = RESULTS_ROOT / "exp17d_colab_v11" / "exp17d_v11" / "alibi_and_early_mlp_anatomy" / "items" / f"{name}.json"
        r = _load_json(p)
        al = r.get("alibi", {})
        out.append({
            "id": name,
            "source": str(p.relative_to(RESULTS_ROOT)),
            "family": "bloom_alibi",
            "phi_kcomp": float(r["phi_kcomp"]),
            "phi_platonic": float(r["phi_platonic"]),
            "phi_bento_single_head": None,
            "phi_wang_unsigned": None,
            "c1a_l64": None if al.get("c1a_l64") is None else float(al["c1a_l64"]),
            "c2_l64": None if al.get("c2_l64") is None else float(al["c2_l64"]),
            "empirical_positive": True,
            "empirical_positive_c2_generous": True,
            "is_protein_llm": False,
            "caveat": "P_prev in 17D v11 computed without ALiBi slopes inside compute_p_prev_probe_layer; recomputed in Exp 18B.",
        })

    # 5. Exp 17L Third-Party Protein LLMs (4 new models: progen2_small/medium/large, protgpt2_738m)
    for name in ("progen2_small", "progen2_medium", "progen2_large", "protgpt2_738m"):
        p = RESULTS_ROOT / "exp17l_thirdparty_protein_and_gauge" / "phase1_protein_axiom_triple" / f"{name}.json"
        r = _load_json(p)
        is_progen = name.startswith("progen2_")
        c2_raw = r.get("c2_best")
        if isinstance(c2_raw, dict):
            c2_val = c2_raw.get("eval_l64")
        else:
            c2_val = c2_raw
        c1a_val = r.get("c1a_best_l64")
        if c1a_val is None and isinstance(r.get("conditions"), dict):
            nat = r["conditions"].get("0mlp_native_pe", {})
            if isinstance(nat, dict):
                c1a_val = nat.get("c1a_l64")
                c2_val = nat.get("c2_l64")
        out.append({
            "id": name,
            "source": str(p.relative_to(RESULTS_ROOT)),
            "family": "progen2" if is_progen else "protgpt2",
            "phi_kcomp": float(r["phi_kcomp"]),
            "phi_platonic": float(r["phi_platonic"]),
            "phi_bento_single_head": None,
            "phi_wang_unsigned": None,
            "c1a_l64": None if c1a_val is None else float(c1a_val),
            "c2_l64": None if c2_val is None else float(c2_val),
            "empirical_positive": is_progen,
            "empirical_positive_c2_generous": is_progen,
            "is_protein_llm": True,
        })

    return out


def load_within_family_cohorts() -> dict[str, list[dict[str, Any]]]:
    # A. 88M n=3 matched-LR Genesis (9 checkpoints: 3 English 30M + 3 Proteins 100M + 3 Integers 100M)
    # Use v7 for English 30M (s42,s101,s202) and Proteins 100M (s42,s101), v8 for Proteins 100M (s202), v9b for Integers 100M (s42,s101,s202)
    gen_paths = [
        RESULTS_ROOT / "exp17d_colab_v7/exp17d_v7/multiseed_eval/items/english_s42_30M.json",
        RESULTS_ROOT / "exp17d_colab_v7/exp17d_v7/multiseed_eval/items/english_s101_30M.json",
        RESULTS_ROOT / "exp17d_colab_v7/exp17d_v7/multiseed_eval/items/english_s202_30M.json",
        RESULTS_ROOT / "exp17d_colab_v7/exp17d_v7/multiseed_eval/items/proteins_s42_100M.json",
        RESULTS_ROOT / "exp17d_colab_v7/exp17d_v7/multiseed_eval/items/proteins_s101_100M.json",
        RESULTS_ROOT / "exp17d_colab_v8/exp17d_v8/multiseed_eval/items/proteins_s202_100M.json",
        RESULTS_ROOT / "exp17d_colab_v9b/exp17d_v9b/multiseed_eval/items/integers_s42_100M.json",
        RESULTS_ROOT / "exp17d_colab_v9b/exp17d_v9b/multiseed_eval/items/integers_s101_100M.json",
        RESULTS_ROOT / "exp17d_colab_v9b/exp17d_v9b/multiseed_eval/items/integers_s202_100M.json",
    ]
    gen_n3: list[dict[str, Any]] = []
    for p in gen_paths:
        d = _load_json(p)
        gen_n3.append({
            "id": f"gen88m_n3__{d['ckpt_id']}",
            "raw_id": str(d["ckpt_id"]),
            "source": str(p.relative_to(RESULTS_ROOT)),
            "universe": str(d["universe"]),
            "seed": int(d["seed"]),
            "tokens_m": float(d["tokens_m"]),
            "phi_kcomp": float(d["phi_kcomp"]),
            "phi_platonic": float(d["phi_platonic"]),
            "phi_bento_single_head": float(d["phi_bento_single_head"]),
            "phi_wang_unsigned": float(d["phi_wang_unsigned"]),
            "c1a_l64": float(d["c1a_l64"]),
            "c2_l64": float(d["c2_l64"]),
            "is_positive": str(d["universe"]) in ("english", "proteins"),
        })

    # Also include earlier English 10M (v5/v4) + Integers/Proteins 30M (v6) for grand pool
    extra_17d_multiseed: list[dict[str, Any]] = []
    seen_ms: set[str] = {x["raw_id"] for x in gen_n3}
    for sub in (
        "exp17d_colab_v4/exp17d_v4/multiseed_eval/items",
        "exp17d_colab_v5/exp17d_v5/multiseed_eval/items",
        "exp17d_colab_v6/exp17d_v6/multiseed_eval/items",
    ):
        dpath = RESULTS_ROOT / sub
        if not dpath.is_dir():
            continue
        for p in sorted(dpath.glob("*.json")):
            d = _load_json(p)
            cid = str(d["ckpt_id"])
            if cid in seen_ms:
                continue
            # Skip s42 checkpoints that duplicate 17a1 genesis_s42
            if d.get("seed") == 42 and float(d.get("tokens_m", 0)) in (10.0, 30.0, 100.0):
                continue
            seen_ms.add(cid)
            extra_17d_multiseed.append({
                "id": f"gen88m_extra__{cid}",
                "raw_id": cid,
                "source": str(p.relative_to(RESULTS_ROOT)),
                "universe": str(d["universe"]),
                "seed": int(d["seed"]),
                "tokens_m": float(d["tokens_m"]),
                "phi_kcomp": float(d["phi_kcomp"]),
                "phi_platonic": float(d["phi_platonic"]),
                "phi_bento_single_head": float(d["phi_bento_single_head"]),
                "phi_wang_unsigned": float(d["phi_wang_unsigned"]),
                "c1a_l64": float(d["c1a_l64"]),
                "c2_l64": float(d["c2_l64"]),
                "is_positive": (float(d["c1a_l64"]) < 0.35 or float(d["c2_l64"]) < 0.35),
            })

    # B. Exp 17H (36 ckpts, incl. 12 final 100M twins)
    h_all: list[dict[str, Any]] = []
    for p in sorted((RESULTS_ROOT / "exp17h_pe_genesis" / "items").glob("*.json")):
        d = _load_json(p)
        h_all.append({
            "id": f"exp17h__{d['tag']}",
            "raw_id": str(d["tag"]),
            "source": str(p.relative_to(RESULTS_ROOT)),
            "pe_variant": str(d["pe_variant"]),
            "tokens_m": float(d["tokens_m"]),
            "phi_kcomp": float(d["phi_kcomp"]),
            "phi_platonic": float(d["phi_platonic"]),
            "phi_bento_single_head": float(d["phi_bento_single_head"]),
            "phi_wang_unsigned": float(d["phi_wang_unsigned"]),
            "c1a_l64": float(d["c1a_l64"]),
            "c2_l64": float(d["c2_l64"]),
            "is_shift_eq_100m": (float(d["tokens_m"]) == 100.0 and str(d["pe_variant"]) in ("rope", "alibi")),
            "emp_pos_or": (float(d["c1a_l64"]) < 0.35 or float(d["c2_l64"]) < 0.35),
            "emp_pos_c1a": (float(d["c1a_l64"]) < 0.35),
        })
    h_100m = [x for x in h_all if x["tokens_m"] == 100.0]

    # C. Exp 17E (45 ckpts)
    e_all: list[dict[str, Any]] = []
    for p in sorted((RESULTS_ROOT / "exp17e_engram" / "items").glob("*.json")):
        d = _load_json(p)
        e_all.append({
            "id": f"exp17e__{d['tag']}",
            "raw_id": str(d["tag"]),
            "source": str(p.relative_to(RESULTS_ROOT)),
            "variant": str(d["variant"]),
            "tokens_m": float(d["tokens_m"]),
            "phi_kcomp": float(d["phi_kcomp"]),
            "phi_platonic": float(d["phi_platonic"]),
            "phi_bento_single_head": float(d["phi_bento_single_head"]),
            "phi_wang_unsigned": float(d["phi_wang_unsigned"]),
            "c1a_l64": float(d["c1a_l64"]),
            "c2_l64": float(d["c2_l64"]),
            "emp_pos_or": (float(d["c1a_l64"]) < 0.35 or float(d["c2_l64"]) < 0.35),
            "emp_pos_c1a": (float(d["c1a_l64"]) < 0.35),
        })

    return {
        "genesis_88m_n3": gen_n3,
        "genesis_88m_extra_multiseed": extra_17d_multiseed,
        "exp17h_100m_12_twins": h_100m,
        "exp17h_all_36_ckpts": h_all,
        "exp17e_all_45_ckpts": e_all,
    }


def main() -> None:
    r17a1, a4_map, d17a2 = load_17a1_and_rescues()
    unseen_17 = load_unseen_open_models_post_17a1()
    wf = load_within_family_cohorts()

    # Exact 17a1 code logic (exp17a_physics_closure.py:856-875)
    ANCHOR_POS_IN_CODE = ("anchor_feynman_v2", "anchor_qwen3_30b", "anchor_qwen25_7b", "anchor_olmoe_1b_7b")

    def is_crystal_17a1_code(r: dict[str, Any]) -> bool:
        return (not r["is_null"]) and (
            (r["c1a_l64"] is not None and r["c1a_l64"] < 0.35)
            or (r["c2_l64"] is not None and r["c2_l64"] < 0.35)
            or r["id"] in ANCHOR_POS_IN_CODE
        )

    def label_17a1_code_56(r: dict[str, Any]) -> int | None:
        if is_crystal_17a1_code(r):
            return 1
        elif r["is_null"]:
            return 0
        else:
            return None  # SILENTLY DROPPED in exp17a_physics_closure.py:856-875!

    # Detailed 95-checkpoint kept vs dropped breakdown
    kept_56_ids: list[str] = []
    dropped_39_details: list[dict[str, Any]] = []
    for r in r17a1:
        y = label_17a1_code_56(r)
        if y is not None:
            kept_56_ids.append(r["id"])
        else:
            if r["family"] == "genesis" and r["universe"] == "proteins":
                reason = (
                    "non-null Genesis Proteins checkpoint failing mid50 C1a/C2 < 0.35 "
                    "(1M-30M pre-transition; 100M-1000M C2=0.382-0.456, 1000M later beta=8 unlocked in 17A.2)"
                )
            elif r["family"] == "genesis" and r["universe"] == "english":
                reason = "non-null Genesis English early pre-transition checkpoint (1M-10M, C1a=0.979, C2=0.710-0.934)"
            elif r["family"] == "pythia":
                if r["a4_autopsy"] is not None:
                    c1 = r["a4_autopsy"].get("c1a", {})
                    c2 = r["a4_autopsy"].get("c2", {})
                    reason = (
                        f"non-null Pythia failing mid50 <0.35 (mid50 C1a={r['c1a_l64']:.3f}, C2={r['c2_l64']:.3f}); "
                        f"17A.4 circuit/beta C1a={c1.get('attn_only_circuit_l64')}/{c1.get('attn_only_beta_best_l64')}, "
                        f"C2={c2.get('attn_only_circuit_l64')}/{c2.get('attn_only_beta_best_l64')}"
                    )
                else:
                    reason = (
                        f"non-null Pythia failing mid50 <0.35 (mid50 C1a={r['c1a_l64']:.3f}, C2={r['c2_l64']:.3f}); "
                        "not in 17A.4 7-step subset"
                    )
            else:
                reason = "non-null anchor_ar_assoc_d512 omitted from hardcoded 4-anchor list and c1a_l64=c2_l64=None"
            dropped_39_details.append({
                "ckpt_id": r["id"],
                "family": r["family"],
                "universe": r["universe"],
                "scale": r["scale"],
                "tokens_m": r["tokens_m"],
                "step": r["step"],
                "phi_kcomp": r["phi_kcomp"],
                "phi_platonic": r["phi_platonic"],
                "phi_bento_single_head": r["phi_bento_single_head"],
                "phi_wang_unsigned": r["phi_wang_unsigned"],
                "c1a_l64_mid50": r["c1a_l64"],
                "c2_l64_mid50": r["c2_l64"],
                "drop_reason": reason,
            })

    # Cohort 2: all 95 with mid50 labels (33 pos / 62 neg)
    def label_17a1_all95_mid50(r: dict[str, Any]) -> int:
        return 1 if is_crystal_17a1_code(r) else 0

    # Cohort 3a: strict 17a4 + 17a2 rescue (ONLY directly measured < 0.35 rescues on disk + anchor_ar_assoc_d512 [Exp 11B C2=0.283])
    def _rescued_17a4_strict(r: dict[str, Any]) -> bool:
        a4 = r.get("a4_autopsy")
        if not a4:
            return False
        for task in ("c1a", "c2"):
            td = a4.get(task, {})
            for k in ("attn_only_circuit_l64", "attn_only_beta_best_l64"):
                v = td.get(k)
                if v is not None and float(v) < 0.35:
                    return True
        return False

    def label_17a1_all95_strict(r: dict[str, Any]) -> int:
        if r["is_null"]:
            return 0
        if is_crystal_17a1_code(r):
            return 1
        if r["id"] in ("genesis_proteins_1000M", "anchor_ar_assoc_d512"):
            return 1
        if _rescued_17a4_strict(r):
            return 1
        return 0

    # Cohort 3b: generous 17a4 + 17a2 rescue (strict + post-transition Proteins 100M/300M/600M [C2=0.397-0.456]
    # and post-transition intermediate Pythia steps 32k/96k bracketed by 17A.4-rescued 16k/64k/143k)
    GENEROUS_INTERPOLATED_IDS = {
        "genesis_proteins_100M",
        "genesis_proteins_300M",
        "genesis_proteins_600M",
        "pythia_70m_step96000",
        "pythia_1b_step32000",
        "pythia_1b_step96000",
        "pythia_2.8b_step32000",
        "pythia_2.8b_step96000",
    }

    def label_17a1_all95_generous(r: dict[str, Any]) -> int:
        if label_17a1_all95_strict(r) == 1:
            return 1
        if r["id"] in GENEROUS_INTERPOLATED_IDS:
            return 1
        return 0

    # Cohort 4: c1a < 0.35 only on all 95
    def label_17a1_all95_c1a_only_strict(r: dict[str, Any]) -> int:
        return 1 if ((not r["is_null"]) and (r["c1a_l64"] is not None and r["c1a_l64"] < 0.35)) else 0

    def label_17a1_all95_c1a_only_with_c1a_anchors(r: dict[str, Any]) -> int:
        return 1 if (
            (not r["is_null"])
            and (
                (r["c1a_l64"] is not None and r["c1a_l64"] < 0.35)
                or r["id"] in ("anchor_feynman_v2", "anchor_qwen3_30b", "anchor_qwen25_7b")
            )
        ) else 0

    # Cohort 5: All standalone models (20 unique terminal/standalone from 17a1 + 17 unseen post-17a1 = 37)
    standalone_17a1: list[dict[str, Any]] = []
    for r in r17a1:
        if r["family"] in ("qwen3_moe", "qwen2", "olmoe", "tinylm_compiler", "feynman_v2", "row_shuffle"):
            standalone_17a1.append({
                **r,
                "empirical_positive": (not r["is_null"]),
                "is_rowshuffle": (r["family"] == "row_shuffle"),
            })
        elif r["family"] == "genesis" and r["tokens_m"] == 1000.0:
            standalone_17a1.append({
                **r,
                "empirical_positive": (r["id"] != "genesis_integers_1000M"),
                "is_rowshuffle": False,
            })
        elif r["family"] == "pythia" and r["step"] == 143000:
            standalone_17a1.append({
                **r,
                "empirical_positive": True,  # All 7/7 rescued in 17A.4 (0.131-0.205)
                "is_rowshuffle": False,
            })

    all_standalone_37 = standalone_17a1 + [
        {**u, "is_rowshuffle": False} for u in unseen_17
    ]
    all_standalone_32_no_rs = [x for x in all_standalone_37 if not x["is_rowshuffle"]]

    # Cohort 7: Third-party protein LLMs (ProGen2-S/M/L POS vs ProtGPT2 + ESM-2-35M + ESM-2-150M NEG = 6 models)
    protein_llms_6 = [u for u in unseen_17 if u.get("is_protein_llm")]

    # Cohort 9: Grand unified pool (all unique checkpoints across 17a1 + 17d + 17e + 17h + 17l)
    # Deduplication:
    # - 95 checkpoints from 17a1
    # - 17 unique unseen open models from 17d (v1/v4/v10/v11) & 17l
    # - 6 new non-s42 checkpoints from 88M n=3 Genesis (s101/s202 for English 30M, Proteins 100M, Integers 100M; s42 already in 17a1!)
    #   + extra non-s42 multiseed ckpts (v4/v5/v6)
    # - 36 checkpoints from 17h (12L d=512 PE twins)
    # - 45 checkpoints from 17e (12L d=512 Engram/MoE twins)
    grand_pool: list[dict[str, Any]] = []
    for r in r17a1:
        grand_pool.append({
            **r,
            "pool_group": "17a1_95",
            "label_strict": label_17a1_all95_strict(r),
            "label_generous": label_17a1_all95_generous(r),
        })
    for u in unseen_17:
        grand_pool.append({
            **u,
            "pool_group": "unseen_open_17",
            "label_strict": 1 if u["empirical_positive"] else 0,
            "label_generous": 1 if u["empirical_positive"] else 0,
        })
    for g in wf["genesis_88m_n3"]:
        if g["seed"] == 42:
            continue  # exact same s42 checkpoints already in 17a1_95
        grand_pool.append({
            **g,
            "pool_group": "17d_genesis_n3_new_seeds",
            "label_strict": 1 if g["is_positive"] else 0,
            "label_generous": 1 if g["is_positive"] else 0,
        })
    for g in wf["genesis_88m_extra_multiseed"]:
        grand_pool.append({
            **g,
            "pool_group": "17d_genesis_extra_multiseed",
            "label_strict": 1 if g["is_positive"] else 0,
            "label_generous": 1 if g["is_positive"] else 0,
        })
    for h in wf["exp17h_all_36_ckpts"]:
        grand_pool.append({
            **h,
            "pool_group": "17h_pe_genesis_36",
            "label_strict": 1 if h["emp_pos_or"] else 0,
            "label_generous": 1 if h["emp_pos_or"] else 0,
        })
    for e in wf["exp17e_all_45_ckpts"]:
        grand_pool.append({
            **e,
            "pool_group": "17e_engram_45",
            "label_strict": 1 if e["emp_pos_or"] else 0,
            "label_generous": 1 if e["emp_pos_or"] else 0,
        })

    # Verify key 17a1 numerical spot-checks for RESULTS.md errata
    by_id_17a1 = {r["id"]: r for r in r17a1}
    spot_checks = {
        cid: {
            "phi_kcomp": by_id_17a1[cid]["phi_kcomp"],
            "phi_platonic": by_id_17a1[cid]["phi_platonic"],
            "phi_bento_single_head": by_id_17a1[cid]["phi_bento_single_head"],
            "phi_wang_unsigned": by_id_17a1[cid]["phi_wang_unsigned"],
            "max_abs_ov_id": by_id_17a1[cid]["max_abs_ov_id"],
            "p_prev_max": by_id_17a1[cid]["p_prev_max"],
            "c1a_l64": by_id_17a1[cid]["c1a_l64"],
            "c2_l64": by_id_17a1[cid]["c2_l64"],
        }
        for cid in (
            "genesis_proteins_1000M",
            "genesis_english_1000M",
            "genesis_integers_1000M",
            "anchor_feynman_v2",
            "anchor_ar_assoc_d512",
        )
    }

    cohorts: dict[str, Any] = {
        "1_17a1_code_56": _eval_cohort(
            r17a1,
            label_17a1_code_56,
            "Exact reproduction of exp17a_physics_closure.py:856-875 (33 pos / 23 neg, 39 silently dropped).",
        ),
        "2_17a1_all95_mid50_labels": _eval_cohort(
            r17a1,
            label_17a1_all95_mid50,
            "All 95 Exp 17A.1 checkpoints using raw mid50 C1a/C2 < 0.35 + 4 anchors (33 pos / 62 neg, 0 dropped).",
        ),
        "3a_17a1_all95_with_17a4_17a2_strict": _eval_cohort(
            r17a1,
            label_17a1_all95_strict,
            "All 95 checkpoints adding ONLY directly measured 17A.4 circuit/beta < 0.35 rescues, 17A.2 Proteins 1000M, and anchor_ar_assoc_d512 (0 dropped).",
        ),
        "3b_17a1_all95_with_17a4_17a2_generous": _eval_cohort(
            r17a1,
            label_17a1_all95_generous,
            "All 95 checkpoints adding strict rescues PLUS post-transition Proteins 100M-600M and bracketed Pythia intermediate steps 32k/96k (0 dropped).",
        ),
        "4_17a1_all95_c1a_lt_035_only": _eval_cohort(
            r17a1,
            label_17a1_all95_c1a_only_strict,
            "All 95 checkpoints labeled strictly by raw 17A.1 c1a_l64 < 0.35 (19 pos / 76 neg, 0 dropped).",
        ),
        "4b_17a1_all95_c1a_lt_035_with_c1a_anchors": _eval_cohort(
            r17a1,
            label_17a1_all95_c1a_only_with_c1a_anchors,
            "All 95 checkpoints labeled by c1a_l64 < 0.35 plus Qwen3-30B & Qwen2.5-7B anchors (21 pos / 74 neg, 0 dropped).",
        ),
        "5a_all_standalone_models_incl_rowshuffle": _eval_cohort(
            all_standalone_37,
            lambda r: 1 if r["empirical_positive"] else 0,
            "All 37 unique standalone/terminal models across 17A.1 + 17D + 17L INCLUDING 5 RowShuffle nulls; SmolLM2-135M/360M honestly labeled NEG.",
        ),
        "5b_all_standalone_models_excl_rowshuffle": _eval_cohort(
            all_standalone_32_no_rs,
            lambda r: 1 if r["empirical_positive"] else 0,
            "All 32 unique standalone/terminal models across 17A.1 + 17D + 17L EXCLUDING 5 RowShuffle nulls; SmolLM2-135M/360M honestly labeled NEG.",
        ),
        "5c_all_standalone_37_smollm360m_pos_sensitivity": _eval_cohort(
            all_standalone_37,
            lambda r: 1 if (r["empirical_positive"] or r["id"] == "smollm2_360m") else 0,
            "Sensitivity check on 37 standalone models if SmolLM2-360M (C2=0.342, C1a=0.519) is labeled POS while SmolLM2-135M (C1a=1.011, C2=0.474) remains NEG.",
        ),
        "6_unseen_open_models_post_17a1": _eval_cohort(
            unseen_17,
            lambda r: 1 if r["empirical_positive"] else 0,
            "All 17 unseen open models evaluated post-17A.1 across 17D (v1/v4/v10/v11) & 17L (7 pos / 10 neg).",
        ),
        "7_thirdparty_protein_llms_17l_esm2": _eval_cohort(
            protein_llms_6,
            lambda r: 1 if r["empirical_positive"] else 0,
            "All 6 third-party protein LLMs: ProGen2-small/medium/large (POS, 3) vs ProtGPT2-738M + ESM-2-35M + ESM-2-150M (NEG, 3).",
        ),
        "8a_within_family_genesis_88m_n3": _eval_cohort(
            wf["genesis_88m_n3"],
            lambda r: 1 if r["is_positive"] else 0,
            "Matched within-family 88M n=3 Genesis (3 English 30M + 3 Proteins 100M vs 3 Integers 100M; 6 pos / 3 neg).",
        ),
        "8b_within_family_exp17h_100m_12_twins_shift_eq": _eval_cohort(
            wf["exp17h_100m_12_twins"],
            lambda r: 1 if r["is_shift_eq_100m"] else 0,
            "Matched within-family Exp 17H 100M 12 twins (6 RoPE/ALiBi crystals vs 6 Abs-PE/NoPE non-shift-eq).",
        ),
        "8b2_within_family_exp17h_100m_12_twins_emp_or": _eval_cohort(
            wf["exp17h_100m_12_twins"],
            lambda r: 1 if r["emp_pos_or"] else 0,
            "Matched within-family Exp 17H 100M 12 twins labeled empirically by C1a<0.35 or C2<0.35 (7 pos incl. nope_s101 / 5 neg).",
        ),
        "8c_within_family_exp17h_all_36_ckpts": _eval_cohort(
            wf["exp17h_all_36_ckpts"],
            lambda r: 1 if r["emp_pos_or"] else 0,
            "Matched within-family Exp 17H all 36 checkpoints (10M/30M/100M x 4 PE x 3 seeds; C1a<0.35 or C2<0.35).",
        ),
        "8d_within_family_exp17e_all_45_ckpts": _eval_cohort(
            wf["exp17e_all_45_ckpts"],
            lambda r: 1 if r["emp_pos_or"] else 0,
            "Matched within-family Exp 17E all 45 checkpoints (10M/30M/100M x 5 Engram/MoE variants x 3 seeds; C1a<0.35 or C2<0.35).",
        ),
        "9a_grand_unified_pool_strict": _eval_cohort(
            grand_pool,
            lambda r: int(r["label_strict"]),
            "Grand unified pool of all unique checkpoints across 17A.1 + 17D + 17E + 17H + 17L (strict 17A.4/17A.2 labels).",
        ),
        "9b_grand_unified_pool_generous": _eval_cohort(
            grand_pool,
            lambda r: int(r["label_generous"]),
            "Grand unified pool of all unique checkpoints across 17A.1 + 17D + 17E + 17H + 17L (generous 17A.4/17A.2 labels).",
        ),
    }

    payload: dict[str, Any] = {
        "schema_version": "exp18_phi_audit.v1",
        "audit_script": "studies/borrowed_geometry/scripts/audit_phi_all_checkpoints.py",
        "17a1_manifest_composition": {
            "total": len(r17a1),
            "genesis_88m": sum(1 for r in r17a1 if r["family"] == "genesis"),
            "pythia_70m_to_12b": sum(1 for r in r17a1 if r["family"] == "pythia"),
            "anchors": sum(1 for r in r17a1 if r["family"] in ("qwen3_moe", "qwen2", "olmoe", "tinylm_compiler", "feynman_v2")),
            "row_shuffle_nulls": sum(1 for r in r17a1 if r["family"] == "row_shuffle"),
            "code_kept_count": len(kept_56_ids),
            "code_dropped_count": len(dropped_39_details),
            "code_bug_location": "studies/borrowed_geometry/experiments/exp17a_physics_closure.py:856-875 (missing else: branch drops 39 non-null non-crystal checkpoints; 2nd elif on integers is dead code since integers already have is_null=True)",
        },
        "17a1_kept_56_ids": kept_56_ids,
        "17a1_dropped_39_details": dropped_39_details,
        "17a1_spot_checks": spot_checks,
        "17d_v4_smollm2_audit": {
            "smollm2_135m": next(u for u in unseen_17 if u["id"] == "smollm2_135m"),
            "smollm2_360m": next(u for u in unseen_17 if u["id"] == "smollm2_360m"),
            "note": "SmolLM2-135M (C1a=1.011, C2=0.474; v5 26-cell beta sweep 0.990-1.075) was mislabeled expected_positive=True in exp17d_colab_v4/oos_phi_generalization.json; SmolLM2-360M also failed C1a (0.519, no beta unlock).",
        },
        "grand_pool_composition": {
            grp: sum(1 for r in grand_pool if r["pool_group"] == grp)
            for grp in sorted({r["pool_group"] for r in grand_pool})
        },
        "cohorts": cohorts,
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    # Print clean summary table
    print(f"Wrote {OUT_PATH} ({OUT_PATH.stat().st_size:,} bytes)")
    print(
        f"\n17A.1 95-ckpt breakdown: {len(kept_56_ids)} kept (33 pos / 23 neg), "
        f"{len(dropped_39_details)} silently dropped "
        f"(8 Proteins, 3 English 1-10M, 27 Pythia, 1 anchor_ar_assoc_d512)"
    )
    print(
        f"\n{'Cohort':<48s} {'Pos/Neg':>9s} {'Drop':>5s} | "
        f"{'Phi_K (inv)':>15s} | {'Phi_P (inv)':>15s} | {'Bento (inv)':>15s} | {'Wang (inv)':>15s}"
    )
    print("-" * 135)
    for cname, cdata in cohorts.items():
        ms = cdata["metrics"]
        def _fmt(k: str) -> str:
            m = ms[k]
            if m["n_total_scored"] == 0 or m["n_pos"] == 0 or m["n_neg"] == 0:
                return "n/a"
            cov = "*" if m["n_missing_metric"] > 0 else ""
            inv = m["inversions_tie_aware"]
            inv_s = f"{int(inv)}" if inv == int(inv) else f"{inv:.1f}"
            return f"{m['auroc']:.4f}{cov} ({inv_s})"

        print(
            f"{cname:<48s} {cdata['n_pos']:>4d}/{cdata['n_neg']:<4d} {cdata['n_dropped']:>5d} | "
            f"{_fmt('phi_kcomp'):>15s} | {_fmt('phi_platonic'):>15s} | "
            f"{_fmt('phi_bento_single_head'):>15s} | {_fmt('phi_wang_unsigned'):>15s}"
        )
    print("* indicates subset with non-null persisted metric (BLOOM 17D v11 & Protein 17L omit Bento/Wang).")
    print("\n17A.1 Exact Spot-Checks:")
    for cid, sc in spot_checks.items():
        print(
            f"  {cid:<26s} Phi_K={sc['phi_kcomp']:.4f}  Phi_P={sc['phi_platonic']:.5f}  "
            f"Bento={sc['phi_bento_single_head']:.4f}  Wang={sc['phi_wang_unsigned']:.4f}  "
            f"|OV_id|={sc['max_abs_ov_id']:.4f}"
        )


if __name__ == "__main__":
    main()
