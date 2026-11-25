#!/usr/bin/env python3
"""The measurement behind SPEC §13 amendment A10: do the intervals the frozen rules read cover the truth
at their nominal rate on data with a KNOWN answer, shaped like this study's design?

No model, no GPU, no network — it runs on the control plane in about a minute:

    ./.pgvenv/bin/python studies/depthanchor/checks/interval_calibration.py

Design of the synthetic data: 120 frames in four suites of 30, six k-levels per frame, and Δ-like values
(positive, right-skewed, lognormal) with a per-record multiplicative jitter — because that is the shape of
the real primary quantity, and the calibration of a percentile bootstrap of a MEDIAN depends on it.

The numbers this printed on 2026-09-08, which are the ones quoted in A10:

    paired-difference 95% interval covers the true 0 in 187/200 trials (93.5%)
    planted +0.01 detected (interval excludes 0) in 200/200 trials (100.0%)
    Spearman frame-level bootstrap excludes 0 on pure noise in 32/500 (6.4% [4.6, 8.9])
    Spearman within-frame permutation p < 0.05 on pure noise in 29/500 (5.8% [4.1, 8.2])

A first pass at 100 trials put the bootstrap line at 9% and SPEC A10 said, wrongly, that the bootstrap
was anti-conservative. At 500 trials the two tests are indistinguishable and both contain the nominal 5%;
that claim is withdrawn in A10. Rule 2b still decides on the permutation null, because it is exact under
the clustered null by construction, not because the bootstrap was measured to be broken. Run this with
--trials 500 to reproduce the numbers above; the default is 500.
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
from infra.pg import depthanchor_core as core   # noqa: E402  (after the path insert, on purpose)

N_FRAMES = 120
SUITES = 4
K = len(core.K_LEVELS)


def groups() -> list:
    per = N_FRAMES // SUITES
    return [chr(ord("a") + i // per) for i in range(N_FRAMES)]


def paired_coverage(n_trial: int = 200, planted: float = 0.0, seed: int = 7) -> float:
    rng = np.random.default_rng(seed)
    g = groups()
    hits = 0
    for t in range(n_trial):
        base = rng.lognormal(mean=-3.0, sigma=0.6, size=N_FRAMES)
        a = base * np.exp(rng.normal(0, 0.15, N_FRAMES)) + planted
        b = base * np.exp(rng.normal(0, 0.15, N_FRAMES))
        iv = core.bootstrap_paired_difference(a, b, g, "median", n_boot=400, seed_label=f"cal{t}")
        hits += int(iv.lo <= 0.0 <= iv.hi) if planted == 0.0 else int(iv.lo > 0.0)
    return hits / n_trial


def spearman_rates(n_trial: int = 500, seed: int = 2026) -> tuple:
    rng = np.random.default_rng(seed)
    g = groups()
    gbf = {f"f{i}": g[i] for i in range(N_FRAMES)}
    fids = np.array([f"f{i // K}" for i in range(N_FRAMES * K)])
    ks = np.tile(np.array(core.K_LEVELS, dtype=float), N_FRAMES)
    boot_fp = perm_fp = 0
    for t in range(n_trial):
        y = rng.normal(0, 1, N_FRAMES * K)
        ivs, _ = core.spearman_by_frame_bootstrap(fids, gbf, ks, y, n_boot=300, seed_label=f"b{t}")
        boot_fp += int(ivs.excludes(0.0))
        perm = core.spearman_within_frame_permutation(fids, ks, y, n_perm=400, seed_label=f"p{t}")
        perm_fp += int(perm["p_two_sided"] < 0.05)
    return boot_fp / n_trial, perm_fp / n_trial


def main() -> None:
    cov = paired_coverage()
    print(f"paired-difference 95% interval covers the true 0 in {cov:.1%} of trials (nominal 95%)")
    power = paired_coverage(planted=0.01)
    print(f"planted +0.01 detected (interval excludes 0) in {power:.1%} of trials")
    n_trial = 500
    boot_fp, perm_fp = spearman_rates(n_trial=n_trial)
    for name, rate in (("Spearman frame-level bootstrap excludes 0", boot_fp),
                       ("Spearman within-frame permutation p<0.05", perm_fp)):
        k = int(round(rate * n_trial))
        _, lo, hi = core.wilson(k, n_trial)
        print(f"{name} on pure noise: {k}/{n_trial} = {rate:.3f} [{lo:.3f}, {hi:.3f}] (nominal 0.05)")
    assert perm_fp <= 0.10, ("the calibrated test the frozen rules read is not calibrated: "
                             f"{perm_fp:.0%} false positives on pure noise")


if __name__ == "__main__":
    main()
