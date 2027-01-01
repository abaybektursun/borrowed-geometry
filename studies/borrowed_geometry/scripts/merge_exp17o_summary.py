#!/usr/bin/env python3
"""Merge Part A + Part B of Phase XI (Exp 17O: Coordinate-Free Functional Operator
Identification) into a unified ``summary.json`` containing the full 16 x 16
Cross-Paradigm & Model-vs-Algorithm Functional Jacobian Cosine & Error-Correlation
Matrices across all 10 neural models and 6 analytical algorithms.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from studies.borrowed_geometry.experiments.exp17o_operator_identification import (
    ALL_EXP17O_MODELS,
    ANALYTICAL_ALGOS,
    eval_analytical_c1a,
    sample_anisotropic_c1a,
    tune_analytical_hparams,
)
from studies.borrowed_geometry.lib.exp17_schema import SCHEMA_VERSION, atomic_write_json


def main() -> int:
    base = _REPO_ROOT / "studies/borrowed_geometry/results/exp17o_operator_id"
    models_dir = base / "models"
    arrays_dir = base / "probe_arrays"

    sum_a = json.loads((base / "summary_part_a.json").read_text(encoding="utf-8"))
    analytical_c1a = sum_a["analytical_c1a"]
    analytical_c2 = sum_a["analytical_c2_lds"]

    models: dict[str, Any] = {}
    neural_jacs: dict[str, torch.Tensor] = {}
    neural_preds: dict[str, torch.Tensor] = {}
    for tag in ALL_EXP17O_MODELS:
        mp = models_dir / f"{tag}.json"
        ap = arrays_dir / f"{tag}.npz"
        if mp.is_file() and ap.is_file():
            models[tag] = json.loads(mp.read_text(encoding="utf-8"))
            z = np.load(ap)
            neural_jacs[tag] = torch.from_numpy(z["jac"])
            neural_preds[tag] = torch.from_numpy(z["preds_jac"])

    # Recompute exact deterministic analytical probe arrays on identical seeds (17201 / 17211)
    n_eval = int(next(iter(neural_preds.values())).shape[0])
    n_jac, n_len, _ = next(iter(neural_jacs.values())).shape
    min_t = 8
    _, xs_cv, ys_cv, _ = sample_anisotropic_c1a(128, n_len, d=8, kappa=1.0, noise_std=0.1, seed=17201)
    hparams = tune_analytical_hparams(xs_cv, ys_cv, skip_early=min_t)
    _, xs_jac, ys_jac, _ = sample_anisotropic_c1a(n_eval, n_len, d=8, kappa=1.0, noise_std=0.1, seed=17211)

    algo_jacs: dict[str, torch.Tensor] = {}
    algo_preds: dict[str, torch.Tensor] = {}
    for algo in ANALYTICAL_ALGOS:
        hp = {k: v for k, v in hparams[algo].items() if k != "cv_mse"}
        p_j, j_all = eval_analytical_c1a(algo, xs_jac, ys_jac, **hp)
        algo_preds[algo] = p_j
        algo_jacs[algo] = j_all[:n_jac]

    all_names = [t for t in ALL_EXP17O_MODELS if t in neural_jacs] + list(ANALYTICAL_ALGOS)
    valid = torch.tril(torch.ones((n_len, n_len), dtype=torch.bool), diagonal=-1)
    valid[:min_t, :] = False
    y_true = ys_jac.squeeze(-1)[:, min_t:]

    jac_vecs: dict[str, torch.Tensor] = {}
    err_vecs: dict[str, torch.Tensor] = {}
    for name in all_names:
        jm = neural_jacs[name] if name in neural_jacs else algo_jacs[name]
        pm = neural_preds[name] if name in neural_preds else algo_preds[name]
        jac_vecs[name] = jm[:, valid].reshape(-1).double()
        err_vecs[name] = (pm[:, min_t:] - y_true).reshape(-1).double()

    n_all = len(all_names)
    jac_mat = [[0.0] * n_all for _ in range(n_all)]
    err_mat = [[0.0] * n_all for _ in range(n_all)]
    for i, ni in enumerate(all_names):
        vi, ei = jac_vecs[ni], err_vecs[ni]
        for j, nj in enumerate(all_names):
            vj, ej = jac_vecs[nj], err_vecs[nj]
            cos = float((vi @ vj) / (vi.norm() * vj.norm()).clamp_min(1e-12))
            jac_mat[i][j] = round(cos if math.isfinite(cos) else 0.0, 5)
            ec = float(torch.corrcoef(torch.stack([ei, ej]))[0, 1].item()) if ei.std() > 1e-8 and ej.std() > 1e-8 else 0.0
            err_mat[i][j] = round(ec if math.isfinite(ec) else 0.0, 5)

    unified = {
        "schema_version": SCHEMA_VERSION,
        "experiment": "exp17o_operator_identification",
        "n_models": len(models),
        "models": models,
        "analytical_c1a": analytical_c1a,
        "analytical_c2_lds": analytical_c2,
        "matrix_names": all_names,
        "jacobian_cosine_matrix": jac_mat,
        "error_correlation_matrix": err_mat,
    }
    atomic_write_json(base / "summary.json", unified)

    # Print comprehensive metal verification tables
    print(f"=== EXP 17O UNIFIED SUMMARY ({len(models)}/10 neural + {len(ANALYTICAL_ALGOS)} analytical) ===\n")
    print("1. CROSS-PARADIGM COORDINATE-FREE JACOBIAN COSINE MATRIX (10 neural x 10 neural):")
    n_m = len(models)
    m_names = all_names[:n_m]
    print(f"{'':19s} " + " ".join(f"{n[:7]:>7s}" for n in m_names))
    for i, ni in enumerate(m_names):
        print(f"{ni:19s} " + " ".join(f"{jac_mat[i][j]:7.3f}" for j in range(n_m)))

    print("\n2. NEURAL vs. ANALYTICAL ALGORITHM JACOBIAN COSINE (and ERROR-PATTERN CORR):")
    print(f"{'Model':19s} | " + " | ".join(f"{a[:10]:>10s}" for a in ANALYTICAL_ALGOS))
    for i, ni in enumerate(m_names):
        vals = [f"{jac_mat[i][n_m+k]:.3f}({err_mat[i][n_m+k]:.2f})" for k in range(len(ANALYTICAL_ALGOS))]
        print(f"{ni:19s} | " + " | ".join(f"{v:>10s}" for v in vals))

    print("\n3. PRECONDITIONING (kappa=1->100) vs. SHOCK FLUSHING & MULTI-PHYSICS SUMMARY:")
    print(f"{'Model':19s} | {'k1':>6s} {'k5':>6s} {'k20':>6s} {'k100':>6s} | {'neg%':>5s} {'lam':>5s} {'flush':>5s} | {'shC1_L':>6s} {'shC2_L':>6s} {'t1/2':>4s} | {'d16':>6s} {'d32':>6s} {'L96':>6s}")
    for tag in m_names:
        d = models[tag]
        km = d["kappa_mse"]
        jc = d["jacobian"]
        s1 = d["shock_c1a"]
        s2 = d["shock_c2"]
        ds = d["dim_scaling_c1a"]
        print(
            f"{tag:19s} | {km['k1']:6.3f} {km['k5']:6.3f} {km['k20']:6.3f} {km['k100']:6.3f} | "
            f"{100*jc['neg_weight_frac']:4.1f}% {jc['lambda_eff']:5.3f} {s1['shock_flush_ratio_stale_over_fresh']:5.3f} | "
            f"{s1['late_post_mse']:6.3f} {s2['late_post_mse']:6.3f} {s2['recovery_half_life_steps']:4.0f} | "
            f"{ds['d16']['eval_l64']:6.3f} {ds['d32']['eval_l64']:6.3f} {d['lorenz96_d16']['eval_l64']:6.4f}"
        )
    print("\n4. ANALYTICAL C1a & C2-LDS BASELINES:")
    for algo, ad in analytical_c1a.items():
        km = ad["kappa_mse"]
        jc = ad["jacobian"]
        s1 = ad["shock_c1a"]
        print(
            f"  C1a {algo:12s} | k1={km['k1']:.4f} k5={km['k5']:.4f} k20={km['k20']:.4f} k100={km['k100']:.4f} "
            f"| neg={100*jc['neg_weight_frac']:4.1f}% lam={jc['lambda_eff']:.3f} flush={s1['shock_flush_ratio_stale_over_fresh']:.3f} shC1_L={s1['late_post_mse']:.3f}"
        )
    for lalgo, ld in analytical_c2.items():
        print(
            f"  C2  {lalgo:14s} | pre={ld['pre_shock_mse']:.3f} peak={ld['shock_peak_mse']:.3f} "
            f"early={ld['early_post_mse']:.3f} late={ld['late_post_mse']:.3f} t1/2={ld['recovery_half_life_steps']:.0f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
