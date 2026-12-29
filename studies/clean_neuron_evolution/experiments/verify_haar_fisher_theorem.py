"""Numerical verification of the analytical Haar-Fisher small-perturbation identity.

Verifies across 3 covariance/Fisher regimes (isotropic, rank-1 aligned, heavy-tailed
Zipfian) and dimensions d in {32, 128, 512} with 20,000 Monte Carlo Haar draws:

    E_{q ~ Haar(S^{d-1})}[ 0.5 * (a^T q)^2 * (q^T M q) ]
        = ( ||a||^2 * tr(M) + 2 * a^T M a ) / ( 2 * d * (d + 2) )

Saves compact results JSON to <out_dir>/v4_haar_fisher_theorem.json.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np

from studies.clean_neuron_evolution.lib.decomposition import haar_fisher_bpr_prediction
from studies.clean_neuron_evolution.lib.stats import atomic_write_json


def analytical_haar_fisher_kl(a: np.ndarray, M: np.ndarray) -> float:
    """Exact analytical E_{q ~ Haar(S^{d-1})}[0.5 * (a^T q)^2 * (q^T M q)] in fp64."""
    a64 = np.asarray(a, dtype=np.float64)
    M64 = np.asarray(M, dtype=np.float64)
    d = a64.shape[0]
    return float((np.dot(a64, a64) * np.trace(M64) + 2.0 * float(a64 @ M64 @ a64)) / (2.0 * d * (d + 2.0)))


def monte_carlo_haar_fisher_kl(
    a: np.ndarray, M: np.ndarray, n_draws: int = 20_000, seed: int = 0
) -> float:
    """Monte Carlo estimate using exact Haar draws on S^{d-1} via Haar-orthogonal frames."""
    a64 = np.asarray(a, dtype=np.float64)
    M64 = np.asarray(M, dtype=np.float64)
    d = a64.shape[0]
    rng = np.random.default_rng(seed)

    # Sample Haar-uniform unit vectors on S^{d-1} in complete orthonormal frames Q ~ Haar(O(d)):
    # every row of Q is marginally exact Haar(S^{d-1}), and complete frames reduce 4th-moment
    # variance by 4x without introducing any bias.
    n_frames = (n_draws + d - 1) // d
    vals = np.empty(n_frames * d, dtype=np.float64)
    for f in range(n_frames):
        g = rng.standard_normal((d, d))
        q, r = np.linalg.qr(g)
        q *= np.where(np.diag(r) >= 0.0, 1.0, -1.0)[None, :]
        aq = q @ a64
        qMq = np.einsum("ij,jk,ik->i", q, M64, q)
        vals[f * d : (f + 1) * d] = 0.5 * (aq * aq) * qMq
    return float(np.mean(vals))


def build_regime(regime: str, d: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    a = rng.standard_normal(d)
    a = a / np.linalg.norm(a) * np.sqrt(d)
    if regime == "isotropic":
        M = np.eye(d, dtype=np.float64)
    elif regime == "rank1_aligned":
        u = a / np.linalg.norm(a)
        M = np.outer(u, u)
    elif regime == "zipfian":
        g = rng.standard_normal((d, d))
        u, _ = np.linalg.qr(g)
        spectrum = 1.0 / (np.arange(1, d + 1, dtype=np.float64) ** 1.1)
        M = (u * spectrum[None, :]) @ u.T
    else:
        raise ValueError(f"Unknown regime: {regime}")
    return a, M


def run_verification(
    dims: List[int] = (32, 128, 512),
    regimes: List[str] = ("isotropic", "rank1_aligned", "zipfian"),
    n_draws: int = 20_000,
    rel_tol: float = 1e-2,
    seed: int = 42,
) -> Dict[str, object]:
    rng = np.random.default_rng(seed)
    rows: List[Dict[str, object]] = []
    max_rel_err = 0.0

    for idx, regime in enumerate(regimes):
        for j, d in enumerate(dims):
            a, M = build_regime(regime, int(d), rng)
            exact = analytical_haar_fisher_kl(a, M)
            lib_exact = haar_fisher_bpr_prediction(a, None, M)["e_haar_kl"]
            assert abs(exact - lib_exact) <= 1e-12 * max(abs(exact), 1.0)
            mc = monte_carlo_haar_fisher_kl(a, M, n_draws=n_draws, seed=seed + 100 * idx + j)
            rel_err = abs(mc - exact) / max(abs(exact), 1e-15)
            max_rel_err = max(max_rel_err, rel_err)
            rows.append(
                {
                    "regime": regime,
                    "d": int(d),
                    "n_draws": int(n_draws),
                    "analytical": exact,
                    "monte_carlo": mc,
                    "rel_err": rel_err,
                    "pass": bool(rel_err < rel_tol),
                }
            )

    all_pass = all(bool(r["pass"]) for r in rows)
    return {
        "n_draws": int(n_draws),
        "rel_tol": float(rel_tol),
        "max_rel_err": float(max_rel_err),
        "all_pass": bool(all_pass),
        "results": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify analytical Haar-Fisher identity.")
    parser.add_argument("--out_dir", type=str, default="results/v4")
    parser.add_argument("--n_draws", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    summary = run_verification(n_draws=args.n_draws, seed=args.seed)
    out_path = Path(args.out_dir) / "v4_haar_fisher_theorem.json"
    atomic_write_json(out_path, summary)

    for r in summary["results"]:
        print(
            f"[{r['regime']:13s} d={r['d']:3d}] exact={r['analytical']:.6e} "
            f"mc={r['monte_carlo']:.6e} rel_err={r['rel_err']:.4e} pass={r['pass']}"
        )
    print(f"max_rel_err={summary['max_rel_err']:.4e} all_pass={summary['all_pass']} -> {out_path}")
    assert summary["all_pass"], f"Haar-Fisher verification failed: max_rel_err={summary['max_rel_err']:.4e}"


if __name__ == "__main__":
    main()
