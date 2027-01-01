"""Merge Phase XII (Exp 17P) Hybrid SSM+Attention Pareto Dissection results into a unified
summary.json, including full cross-paradigm coordinate-free Jacobian cosines against all
10 Phase XI (Exp 17O) neural models and 6 analytical reference algorithms, plus optional
matched pre_rmsnorm=False Zamba2 controls.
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


PRIMARY_ORDER: tuple[str, ...] = (
    "falcon_h1_3b__hybrid_0mlp",
    "falcon_h1_3b__mamba_only_0mlp",
    "falcon_h1_3b__attn_only_0mlp",
    "falcon_h1_3b__hybrid_no_sel_0mlp",
    "falcon_h1_3b__hybrid_intact",
    "falcon_h1_3b__null_no_both_0mlp",
    "zamba2_2.7b__hybrid_0mlp",
    "zamba2_2.7b__hybrid_intact",
    "zamba2_2.7b__mamba_only_0mlp",
    "zamba2_2.7b__hybrid_no_sel_0mlp",
    "granite4_h_1b__hybrid_0mlp",
    "granite4_h_1b__mamba_only_0mlp",
    "granite4_h_1b__hybrid_no_sel_0mlp",
    "bamba_9b__hybrid_0mlp",
    "bamba_9b__mamba_only_0mlp",
    "bamba_9b__hybrid_no_sel_0mlp",
)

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


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom < 1e-12:
        return 0.0
    v = float(np.dot(a, b) / denom)
    return round(v if math.isfinite(v) else 0.0, 5)


def main() -> int:
    res_dir = _REPO_ROOT / "studies/borrowed_geometry/results/exp17p_hybrid_pareto"
    models_dir = res_dir / "models"
    probes_dir = res_dir / "probe_arrays"
    p17o_dir = _REPO_ROOT / "studies/borrowed_geometry/results/exp17o_operator_id"
    p17o_summary = json.loads((p17o_dir / "summary.json").read_text(encoding="utf-8"))

    n_jac_len, min_t = 48, 8
    tril = np.tril(np.ones((n_jac_len, n_jac_len), dtype=bool), k=-1)
    tril[:min_t, :] = False

    # Load Exp 17O reference Jacobian vectors
    ref_vecs: dict[str, np.ndarray] = {}
    for rk in EXP17O_REFS:
        z = np.load(p17o_dir / "probe_arrays" / f"{rk}.npz")
        ref_vecs[rk] = z["jac"][:, tril].reshape(-1).astype(np.float64)

    models: dict[str, Any] = {}
    jac_vecs: dict[str, np.ndarray] = {}
    for key in PRIMARY_ORDER:
        mp = models_dir / f"{key}.json"
        if not mp.is_file():
            raise FileNotFoundError(f"Missing model JSON: {mp}")
        rec = json.loads(mp.read_text(encoding="utf-8"))
        z = np.load(probes_dir / f"{key}.npz")
        vec = z["jac"][:, tril].reshape(-1).astype(np.float64)
        jac_vecs[key] = vec
        rec["jac_cos_vs_exp17o"] = {rk: _cos(vec, ref_vecs[rk]) for rk in EXP17O_REFS}
        models[key] = rec

    # Include matched pre_rmsnorm=False Zamba2 control if present
    matched_ctrl: dict[str, Any] = {}
    ctrl_dir = res_dir / "zamba2_matched_ctrl" / "models"
    if ctrl_dir.is_dir():
        for jp in sorted(ctrl_dir.glob("*.json")):
            rec = json.loads(jp.read_text(encoding="utf-8"))
            npz_p = res_dir / "zamba2_matched_ctrl" / "probe_arrays" / f"{jp.stem}.npz"
            if npz_p.is_file():
                vec = np.load(npz_p)["jac"][:, tril].reshape(-1).astype(np.float64)
                rec["jac_cos_vs_exp17o"] = {rk: _cos(vec, ref_vecs[rk]) for rk in EXP17O_REFS}
            matched_ctrl[jp.stem] = rec

    # Build 16x16 within-Exp17P Jacobian cosine matrix + 16x10 cross-paradigm matrix vs Exp 17O
    names_17p = list(PRIMARY_ORDER)
    mat_17p = [[_cos(jac_vecs[a], jac_vecs[b]) for b in names_17p] for a in names_17p]
    mat_vs_17o = [[_cos(jac_vecs[a], ref_vecs[b]) for b in EXP17O_REFS] for a in names_17p]

    summary = {
        "schema_version": SCHEMA_VERSION,
        "experiment": "exp17p_hybrid_pareto_dissection",
        "n_conditions": len(models),
        "models": models,
        "zamba2_matched_pre_rms_false_ctrl": matched_ctrl,
        "analytical_c1a": p17o_summary["analytical_c1a"],
        "analytical_c2_lds": p17o_summary["analytical_c2_lds"],
        "matrix_names_17p": names_17p,
        "jacobian_cosine_matrix_17p": mat_17p,
        "exp17o_ref_names": list(EXP17O_REFS),
        "jacobian_cosine_vs_exp17o": mat_vs_17o,
    }
    out_p = res_dir / "summary.json"
    atomic_write_json(out_p, summary)
    print(f"Merged {len(models)} primary conditions + {len(matched_ctrl)} matched controls -> {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
