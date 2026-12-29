"""Merge Phase XIII (Exp 17Q) Confound-Free From-Scratch Duality Genesis results
across seeds (42, 101) into a unified summary.json, including:
  - n=2 seed mean +/- std for all 9 data-identical conditions (RoPE, ALiBi,
    Mamba-2 Selective, RWKV-4 0%-MLP, Hybrid 10 M2+2 RoPE [4 surgical modes],
    and RoPE RowShuffle Null)
  - Within-family seed-to-seed coordinate-free Jacobian cosine reproducibility
  - Full 18x18 per-seed and 9x9 seed-averaged coordinate-free Jacobian cosine matrices
  - Full 9x10 cross-scale Jacobian cosine matrix against wild pretrained Exp 17O models
  - Full 9x6 Jacobian cosine matrix against analytical algorithms (RLS, FF-RLS, GD1/3, NW)
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from studies.borrowed_geometry.lib.exp17_schema import SCHEMA_VERSION, atomic_write_json


CONDITION_ORDER: tuple[str, ...] = (
    "rope_0mlp",
    "alibi_0mlp",
    "mamba2_selective_intact",
    "rwkv4_linear_rec_0mlp",
    "hybrid_m2_rope__hybrid_0mlp",
    "hybrid_m2_rope__mamba_only_0mlp",
    "hybrid_m2_rope__hybrid_no_sel_0mlp",
    "hybrid_m2_rope__hybrid_intact",
    "rope_rs_null",
)

SEEDS: tuple[int, ...] = (42, 101)

EXP17O_REFS: tuple[str, ...] = (
    "qwen25_7b",
    "llama31_8b",
    "progen2_medium",
    "feynman_v2",
    "mamba2_2.7b",
    "mamba_codestral_7b",
    "mamba1_2.8b",
    "rwkv4_1.5b_0mlp",
    "mamba2_2.7b_no_sel",
    "qwen25_7b_rs",
)

ALGOS: tuple[str, ...] = (
    "rls_exact",
    "ff_rls_090",
    "ff_rls_080",
    "gd_1step",
    "gd_3step",
    "nw_kernel",
)


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom < 1e-12:
        return 0.0
    v = float(np.dot(a, b) / denom)
    return round(v if math.isfinite(v) else 0.0, 5)


def _stat(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": round(float(arr.mean()), 5),
        "std": round(float(arr.std(ddof=0)), 5),
        "min": round(float(arr.min()), 5),
        "max": round(float(arr.max()), 5),
    }


def _extract_ppl(rec: dict[str, Any]) -> dict[str, float | None]:
    meta = rec.get("meta", {})
    if "ppl" in meta and isinstance(meta["ppl"], dict):
        p = meta["ppl"]
        return {
            "intact_ppl": p.get("intact_ppl"),
            "zero_mlp_ppl": p.get("attn_only_ppl") or p.get("zero_mlp_ppl"),
        }
    return {
        "intact_ppl": meta.get("ppl_intact", {}).get("intact_ppl") if isinstance(meta.get("ppl_intact"), dict) else meta.get("ppl_intact"),
        "zero_mlp_ppl": meta.get("ppl_0mlp", {}).get("intact_ppl") if isinstance(meta.get("ppl_0mlp"), dict) else meta.get("ppl_0mlp"),
    }


def main() -> int:
    res_dir = _REPO_ROOT / "studies/borrowed_geometry/results/exp17q_scratch_duality"
    p17o_dir = _REPO_ROOT / "studies/borrowed_geometry/results/exp17o_operator_id"
    p17o_summary = json.loads((p17o_dir / "summary.json").read_text(encoding="utf-8"))

    n_jac_len, min_t = 48, 8
    tril = np.tril(np.ones((n_jac_len, n_jac_len), dtype=bool), k=-1)
    tril[:min_t, :] = False

    ref_vecs: dict[str, np.ndarray] = {}
    for rk in EXP17O_REFS:
        z = np.load(p17o_dir / "probe_arrays" / f"{rk}.npz")
        ref_vecs[rk] = z["jac"][:, tril].reshape(-1).astype(np.float64)

    runs: dict[str, Any] = {}
    jac_vecs: dict[str, np.ndarray] = {}
    full_keys: list[str] = []

    for cond in CONDITION_ORDER:
        for seed in SEEDS:
            tag = f"{cond}_s{seed}"
            seed_dir = res_dir / f"s{seed}"
            mp = seed_dir / "models" / f"{tag}.json"
            ap = seed_dir / "probe_arrays" / f"{tag}.npz"
            if not mp.is_file():
                raise FileNotFoundError(f"Missing Exp 17Q model JSON: {mp}")
            if not ap.is_file():
                raise FileNotFoundError(f"Missing Exp 17Q probe array: {ap}")
            rec = json.loads(mp.read_text(encoding="utf-8"))
            vec = np.load(ap)["jac"][:, tril].reshape(-1).astype(np.float64)
            rec["jac_cos_vs_exp17o"] = {rk: _cos(vec, ref_vecs[rk]) for rk in EXP17O_REFS}
            runs[tag] = rec
            jac_vecs[tag] = vec
            full_keys.append(tag)

    # Aggregate n=2 seeds per condition
    conditions: dict[str, Any] = {}
    for cond in CONDITION_ORDER:
        recs = [runs[f"{cond}_s{s}"] for s in SEEDS]
        vecs = [jac_vecs[f"{cond}_s{s}"] for s in SEEDS]

        c2_curves = np.asarray([r["shock_c2"]["per_step_mse"] for r in recs], dtype=np.float64)
        c1a_curves = np.asarray([r["shock_c1a"]["per_step_mse"] for r in recs], dtype=np.float64)
        lag_curves = np.asarray([r["jacobian"]["lag_rms_1_to_32"] for r in recs], dtype=np.float64)

        k1_vals = [float(r["kappa_mse"]["k1"]) for r in recs]
        k5_vals = [float(r["kappa_mse"]["k5"]) for r in recs]
        k20_vals = [float(r["kappa_mse"]["k20"]) for r in recs]
        k100_vals = [float(r["kappa_mse"]["k100"]) for r in recs]
        kratio_vals = [k100 / max(k1, 1e-8) for k1, k100 in zip(k1_vals, k100_vals)]

        ppls = [_extract_ppl(r) for r in recs]
        intact_ppls = [float(p["intact_ppl"]) for p in ppls if p["intact_ppl"] is not None]
        zmlp_ppls = [float(p["zero_mlp_ppl"]) for p in ppls if p["zero_mlp_ppl"] is not None]

        conditions[cond] = {
            "seeds": list(SEEDS),
            "n_seeds": len(SEEDS),
            "seed_to_seed_jac_cos": _cos(vecs[0], vecs[1]),
            "intact_ppl": _stat(intact_ppls) if intact_ppls else None,
            "zero_mlp_ppl": _stat(zmlp_ppls) if zmlp_ppls else None,
            "c1a_l16": _stat([float(r["c1a_base"]["eval_l16"]) for r in recs]),
            "c1a_l64": _stat([float(r["c1a_base"]["eval_l64"]) for r in recs]),
            "c2_l16": _stat([float(r["c2_base"]["eval_l16"]) for r in recs]),
            "c2_l64": _stat([float(r["c2_base"]["eval_l64"]) for r in recs]),
            "k1": _stat(k1_vals),
            "k5": _stat(k5_vals),
            "k20": _stat(k20_vals),
            "k100": _stat(k100_vals),
            "k100_over_k1": _stat(kratio_vals),
            "flush_ratio": _stat([float(r["shock_c1a"]["shock_flush_ratio_stale_over_fresh"]) for r in recs]),
            "shock_c1a_late": _stat([float(r["shock_c1a"]["late_post_mse"]) for r in recs]),
            "shock_c1a_hl": _stat([float(r["shock_c1a"]["recovery_half_life_steps"]) for r in recs]),
            "shock_c2_late": _stat([float(r["shock_c2"]["late_post_mse"]) for r in recs]),
            "shock_c2_hl": _stat([float(r["shock_c2"]["recovery_half_life_steps"]) for r in recs]),
            "d16_l64": _stat([float(r["dim_scaling_c1a"]["d16"]["eval_l64"]) for r in recs]),
            "d32_l64": _stat([float(r["dim_scaling_c1a"]["d32"]["eval_l64"]) for r in recs]),
            "l96_d16_l64": _stat([float(r["lorenz96_d16"]["eval_l64"]) for r in recs]),
            "lambda_eff": _stat([float(r["jacobian"]["lambda_eff"]) for r in recs]),
            "half_life_tokens": _stat([float(r["jacobian"]["half_life_tokens"]) for r in recs]),
            "neg_weight_frac": _stat([float(r["jacobian"]["neg_weight_frac"]) for r in recs]),
            "causality_leak_max": max(float(r["jacobian"]["causality_leak_max"]) for r in recs),
            "jac_cos_vs_algos": {
                a: _stat([float(r["jac_cos_vs_algos"][a]) for r in recs]) for a in ALGOS
            },
            "err_corr_vs_algos": {
                a: _stat([float(r["err_corr_vs_algos"][a]) for r in recs]) for a in ALGOS
            },
            "jac_cos_vs_exp17o": {
                rk: _stat([float(r["jac_cos_vs_exp17o"][rk]) for r in recs]) for rk in EXP17O_REFS
            },
            "shock_c1a_curve_mean": [round(float(x), 5) for x in c1a_curves.mean(axis=0)],
            "shock_c2_curve_mean": [round(float(x), 5) for x in c2_curves.mean(axis=0)],
            "lag_rms_curve_mean": [round(float(x), 5) for x in lag_curves.mean(axis=0)],
        }

    # Build 18x18 per-seed Jacobian cosine matrix
    mat_18 = [[_cos(jac_vecs[a], jac_vecs[b]) for b in full_keys] for a in full_keys]

    # Build 9x9 condition-level cross-paradigm Jacobian cosine matrix
    # Diagonal = seed-to-seed reproducibility cos(s42, s101); off-diagonal = mean of 4 seed pairs!
    mat_9 = []
    for ca in CONDITION_ORDER:
        row = []
        for cb in CONDITION_ORDER:
            if ca == cb:
                row.append(_cos(jac_vecs[f"{ca}_s42"], jac_vecs[f"{ca}_s101"]))
            else:
                vals = [
                    _cos(jac_vecs[f"{ca}_s{sa}"], jac_vecs[f"{cb}_s{sb}"])
                    for sa in SEEDS for sb in SEEDS
                ]
                row.append(round(float(np.mean(vals)), 5))
        mat_9.append(row)

    # Build 9x10 cross-scale matrix vs wild pretrained Exp 17O models
    mat_vs_17o = [
        [conditions[c]["jac_cos_vs_exp17o"][rk]["mean"] for rk in EXP17O_REFS]
        for c in CONDITION_ORDER
    ]

    summary = {
        "schema_version": SCHEMA_VERSION,
        "experiment": "exp17q_scratch_duality_genesis",
        "seeds": list(SEEDS),
        "n_runs": len(runs),
        "n_conditions": len(conditions),
        "condition_order": list(CONDITION_ORDER),
        "conditions": conditions,
        "runs": runs,
        "analytical_c1a": p17o_summary["analytical_c1a"],
        "analytical_c2_lds": p17o_summary["analytical_c2_lds"],
        "matrix_names_9": list(CONDITION_ORDER),
        "jacobian_cosine_matrix_9x9": mat_9,
        "matrix_names_18": full_keys,
        "jacobian_cosine_matrix_18x18": mat_18,
        "exp17o_ref_names": list(EXP17O_REFS),
        "jacobian_cosine_vs_exp17o_9x10": mat_vs_17o,
    }
    out_p = res_dir / "summary.json"
    atomic_write_json(out_p, summary)

    print(f"Merged {len(runs)} runs ({len(conditions)} conditions x {len(SEEDS)} seeds) -> {out_p}\n")
    hdr = f"{'Condition':34s} | {'C1a':6s} | {'k1->k100':13s} | {'Flush':6s} | {'shC1a':6s} | {'shC2(hl)':10s} | {'d16':6s} | {'s42↔101':7s}"
    print(hdr)
    print("-" * len(hdr))
    for c in CONDITION_ORDER:
        r = conditions[c]
        print(
            f"{c:34s} | {r['c1a_l64']['mean']:6.3f} | "
            f"{r['k1']['mean']:5.3f}->{r['k100']['mean']:5.3f} | "
            f"{r['flush_ratio']['mean']:6.3f} | {r['shock_c1a_late']['mean']:6.3f} | "
            f"{r['shock_c2_late']['mean']:5.3f} ({r['shock_c2_hl']['mean']:3.1f}) | "
            f"{r['d16_l64']['mean']:6.3f} | {r['seed_to_seed_jac_cos']:+7.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
