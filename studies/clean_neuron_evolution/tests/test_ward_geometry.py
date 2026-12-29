"""Unit & synthetic recovery tests for lib/{ward_geometry,stats,banks}.py."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from studies.clean_neuron_evolution.lib.banks import (
    parse_pole_label,
    split_document_disjoint_3way,
)
from studies.clean_neuron_evolution.lib.stats import (
    atomic_write_json,
    atomic_write_npz,
    bh_fdr,
    hierarchical_bootstrap_ci,
)
from studies.clean_neuron_evolution.lib.ward_geometry import (
    adjusted_rand_index,
    assign_nearest_centroid,
    cosine_normalize,
    evaluate_hinge_break_at,
    orthogonalize_residuals,
    partition_active_kl_tiers,
    residual_lineage_regression,
    sample_distinct_token_twins,
    sample_random_twins,
    sup_f_delta_over_twins,
    sup_f_hinge_break,
    ward_cluster_fit,
)


def test_planted_cluster_recovery_and_isotropic_noise():
    """Ward clustering recovers 2 separated modes (ARI > 0.9) and gives ARI ~ 0 on noise."""
    rng = np.random.default_rng(42)
    n_per = 100
    d = 32

    # 2 well-separated modes on the unit sphere
    mu1 = np.zeros(d)
    mu1[0] = 1.0
    mu2 = np.zeros(d)
    mu2[1] = 1.0

    X_train = np.vstack([
        mu1 + 0.15 * rng.standard_normal((n_per, d)),
        mu2 + 0.15 * rng.standard_normal((n_per, d)),
    ])
    y_train = np.array([0] * n_per + [1] * n_per)

    labels_train, centroids = ward_cluster_fit(X_train, n_clusters=2, normalize=True)
    ari_train = adjusted_rand_index(y_train, labels_train)
    assert ari_train > 0.95, f"Expected ARI > 0.95 on separated modes, got {ari_train}"

    # Out-of-sample nearest-centroid assignment
    X_eval = np.vstack([
        mu1 + 0.15 * rng.standard_normal((n_per, d)),
        mu2 + 0.15 * rng.standard_normal((n_per, d)),
    ])
    y_eval = np.array([0] * n_per + [1] * n_per)
    labels_eval = assign_nearest_centroid(X_eval, centroids, normalize=True)
    ari_eval = adjusted_rand_index(y_eval, labels_eval)
    assert ari_eval > 0.95, f"Expected OOS ARI > 0.95 on separated modes, got {ari_eval}"

    # Isotropic Gaussian noise: independent split-half Ward partitions should have ARI ~ 0
    aris_noise = []
    for s in range(20):
        r = np.random.default_rng(100 + s)
        Xn1 = r.standard_normal((80, d))
        Xn2 = r.standard_normal((80, d))
        _, c1 = ward_cluster_fit(Xn1, n_clusters=2, normalize=True)
        l_oos = assign_nearest_centroid(Xn2, c1, normalize=True)
        l_indep, _ = ward_cluster_fit(Xn2, n_clusters=2, normalize=True)
        aris_noise.append(adjusted_rand_index(l_oos, l_indep))
    mean_noise_ari = float(np.mean(aris_noise))
    assert abs(mean_noise_ari) < 0.15, (
        f"Expected ARI ~ 0 on isotropic noise, got {mean_noise_ari}"
    )


def test_sup_f_hinge_break_step_vs_linear_ramp():
    """Sharp step-function birth beats twins (delta_birth > 0); smooth linear ramp gives ~0."""
    rng = np.random.default_rng(7)
    T = 16
    n_each = 25
    t = np.arange(T, dtype=np.float64)

    # Case 1: Two clusters with sharp step-function births at DIFFERENT checkpoints
    # Cluster 0 born sharply at t=4; Cluster 1 born sharply at t=11
    step0 = (t >= 4).astype(np.float64)
    step1 = (t >= 11).astype(np.float64)
    Y_step = np.zeros((T, 2 * n_each), dtype=np.float64)
    Y_step[:, :n_each] = step0[:, None] + 0.03 * rng.standard_normal((T, n_each))
    Y_step[:, n_each:] = step1[:, None] + 0.03 * rng.standard_normal((T, n_each))

    groups = [np.arange(0, n_each), np.arange(n_each, 2 * n_each)]
    # Distinct tokens: 5 tokens per cluster, 5 occurrences each
    toks = [f"A_{i % 5}" for i in range(n_each)] + [f"B_{i % 5}" for i in range(n_each)]

    res_step = sup_f_delta_over_twins(
        Y_step, groups, token_ids=toks, n_draws=40, seed=11
    )
    assert res_step["t_births"][0] == 4
    assert res_step["t_births"][1] == 11
    assert np.mean(res_step["delta_birth_rand"]) > 50.0
    assert np.mean(res_step["delta_birth_dt"]) > 50.0

    # Case 2: Smooth linear ramp across all items -> delta_birth ~ 0
    ramp = 0.1 * t
    Y_ramp = ramp[:, None] + 0.05 * rng.standard_normal((T, 2 * n_each))
    res_ramp = sup_f_delta_over_twins(
        Y_ramp, groups, token_ids=toks, n_draws=40, seed=12
    )
    # Real and twins should have nearly identical low sup-F
    assert abs(float(np.mean(res_ramp["delta_birth_rand"]))) < 5.0
    assert abs(float(np.mean(res_ramp["delta_birth_dt"]))) < 5.0

    # Direct single-trajectory check
    f_step, tb_step = sup_f_hinge_break(step1)
    assert tb_step == 11 and f_step > 1e6
    f_ramp, _ = sup_f_hinge_break(ramp)
    assert f_ramp < 1e-6

    # Fixed breakpoint evaluator matches sup_f at best_t_b
    f_at = evaluate_hinge_break_at(step1, 11)
    assert np.isclose(f_at, f_step, rtol=1e-9)


def test_active_kl_mass_tiering_excludes_inactive():
    """Active-KL-mass tiering strictly excludes inactive tokens and bands cumulative KL."""
    kl = np.array([10.0, 5.0, 0.0, 20.0, 15.0, 30.0, 20.0, 100.0])
    # Last token has huge KL=100 but is marked inactive -> MUST be excluded!
    active = np.array([True, True, False, True, True, True, True, False])

    tiers = partition_active_kl_tiers(kl, active)
    all_tiered = np.concatenate(list(tiers.values()))

    # Inactive indices (2 and 7) must not appear in any tier
    assert 2 not in all_tiered
    assert 7 not in all_tiered
    # Every active index appears exactly once
    assert sorted(all_tiered.tolist()) == [0, 1, 3, 4, 5, 6]
    # Highest active token (idx 5, kl=30 out of 100 total active) is in 0-20%
    assert 5 in tiers["0-20%"]
    # Cumulative KL check: idx 5 (30%) -> entering 0.0 -> 0-20%;
    # next two are 20, 20 (entering 0.30, 0.50) -> 20-50% and 50-80%;
    # then 15 (entering 0.70) -> 50-80%; then 10 (0.85) and 5 (0.95) -> 80-100%
    assert set(tiers["80-100%"].tolist()) == {0, 1}


def test_orthogonalize_residuals_gelu_and_swiglu():
    """orthogonalize_residuals removes w_in (GELU) and span(w_g, w_u) (SwiGLU)."""
    rng = np.random.default_rng(123)
    H = rng.standard_normal((50, 16)).astype(np.float32)

    # GELU: single vector w_in
    w_in = rng.standard_normal(16).astype(np.float32)
    h_perp_gelu = orthogonalize_residuals(H, w_in)
    assert h_perp_gelu.dtype == np.float32
    dots = h_perp_gelu @ w_in
    assert float(np.max(np.abs(dots))) < 1e-5

    # SwiGLU: 2 vectors [w_g, w_u]
    W_swiglu = rng.standard_normal((2, 16)).astype(np.float32)
    h_perp_swiglu = orthogonalize_residuals(H, W_swiglu)
    assert h_perp_swiglu.dtype == np.float32
    proj = h_perp_swiglu @ W_swiglu.T
    assert float(np.max(np.abs(proj))) < 1e-5


def test_structured_twins_and_distinct_token_diversity():
    """Random and distinct-token twins return exact disjoint sizes; DT twins keep types grouped."""
    # 5 token types, 6 occurrences each = 30 items
    toks = [f"tok_{i // 6}" for i in range(30)]
    rand_draws = sample_random_twins(30, [15, 15], n_draws=30, seed=0)
    dt_draws = sample_distinct_token_twins(toks, [15, 15], n_draws=30, seed=0)

    rand_distinct = []
    dt_distinct = []
    for g0, g1 in rand_draws:
        assert len(g0) == 15 and len(g1) == 15
        assert len(set(g0.tolist()) & set(g1.tolist())) == 0
        rand_distinct.append(len({toks[i] for i in g0}))

    for g0, g1 in dt_draws:
        assert len(g0) == 15 and len(g1) == 15
        assert len(set(g0.tolist()) & set(g1.tolist())) == 0
        dt_distinct.append(len({toks[i] for i in g0}))

    # Distinct-token twins pack whole token types (~3 distinct types per half vs ~5 for random)
    assert np.mean(dt_distinct) < np.mean(rand_distinct) - 1.0


def test_residual_lineage_regression_recovery():
    """OLS recovers true beta_0..beta_3 and R^2 with sensible bootstrap SEs."""
    rng = np.random.default_rng(99)
    n = 300
    s_stat = rng.uniform(0.0, 1.0, size=n)
    same_lin = rng.integers(0, 2, size=n).astype(np.float64)
    d_freq = rng.standard_normal(n)
    y = 0.05 + 0.60 * s_stat + 0.15 * same_lin - 0.04 * d_freq + 0.02 * rng.standard_normal(n)

    res = residual_lineage_regression(y, s_stat, same_lin, d_freq, n_boot=200, seed=5)
    assert abs(res["beta_0"] - 0.05) < 0.02
    assert abs(res["beta_1"] - 0.60) < 0.02
    assert abs(res["beta_2"] - 0.15) < 0.02
    assert abs(res["beta_3"] - (-0.04)) < 0.02
    assert res["r2"] > 0.95
    assert res["se_beta_1"] > 0.0 and res["se_beta_2"] > 0.0


def test_stats_and_banks_helpers(tmp_path: Path):
    """Verify hierarchical bootstrap, BH-FDR, atomic writers, and 3-way doc-disjoint split."""
    rng = np.random.default_rng(1)
    n = 400
    neurons = rng.integers(0, 40, size=n)
    docs = rng.integers(0, 80, size=n)
    vals = 2.0 + 0.5 * rng.standard_normal(n)

    lo, hi = hierarchical_bootstrap_ci(vals, neurons, docs, n_boot=300, alpha=0.05, seed=0)
    assert lo < 2.0 < hi
    assert hi - lo < 0.5

    # BH-FDR
    pvals = np.array([1e-5, 1e-4, 0.002, 0.25, 0.80])
    rej = bh_fdr(pvals, q=0.01)
    assert rej.tolist() == [True, True, True, False, False]

    # Atomic JSON & NPZ
    jpath = tmp_path / "sub" / "summary.json"
    atomic_write_json(jpath, {"x": np.float32(1.5), "ok": True})
    assert jpath.is_file()

    npath = tmp_path / "sub" / "arrs.npz"
    atomic_write_npz(npath, a=np.arange(5, dtype=np.float32))
    with np.load(npath) as d:
        assert np.array_equal(d["a"], np.arange(5, dtype=np.float32))

    # 3-way document-disjoint split enforcing <= 1 token per doc
    doc_ids = np.repeat(np.arange(100), 3)  # 300 tokens across 100 docs
    splits = split_document_disjoint_3way(doc_ids, ratios=(0.2, 0.4, 0.4), seed=7)
    d_sel = set(doc_ids[splits["D_select"]].tolist())
    d_clu = set(doc_ids[splits["D_cluster"]].tolist())
    d_eval = set(doc_ids[splits["D_eval"]].tolist())
    assert len(d_sel & d_clu) == 0
    assert len(d_sel & d_eval) == 0
    assert len(d_clu & d_eval) == 0
    assert len(d_sel) == len(splits["D_select"])
    assert len(d_clu) == len(splits["D_cluster"])
    assert len(d_eval) == len(splits["D_eval"])
    assert len(d_sel) + len(d_clu) + len(d_eval) == 100

    # Pole label parser
    p = parse_pole_label("L12N345-")
    assert p.layer == 12 and p.neuron == 345 and p.sign == -1 and p.label == "L12N345-"
