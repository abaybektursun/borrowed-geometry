"""VESALIUS weight-free dry-run gate (spec §9.1): pure logic, tiny tensors, no model.

Proves the LOGIC before any banked byte is read. Distinct from the W1 preflight,
which proves the WIRING against the banked atlas.
"""
import numpy as np
import pytest

from infra.vast.analysis_vesalius import (bh_reject, boot_median_ci, cell_stats,
                                          jaccard, layer_shuffle_null,
                                          participation_ratio, rest_sq, spearman,
                                          topk, topk_share, uniform_null_jaccard)


def test_rest_sq_is_exact_complement():
    rng = np.random.default_rng(0)
    pos0 = rng.random(64) * 3
    other = rng.random(64) * 7
    r = rest_sq(pos0 + other, pos0)
    assert np.allclose(r, other, atol=1e-12)


def test_rest_sq_fails_loud_on_bad_decomposition():
    with pytest.raises(AssertionError):
        rest_sq(np.array([1.0, 1.0]), np.array([1.0, 5.0]))


def test_topk_ranks_and_breaks_ties_by_index():
    v = np.array([5.0, 1.0, 5.0, 5.0, 0.0])
    assert list(topk(v, 2)) == [0, 2]      # ties -> lowest indices
    assert list(topk(v, 3)) == [0, 2, 3]


def test_jaccard_endpoints_and_arithmetic():
    a = np.arange(32)
    assert jaccard(a, a) == 1.0
    assert jaccard(a, np.arange(100, 132)) == 0.0
    # 16 shared of two 32-sets -> 16 / (64 - 16)
    assert jaccard(a, np.arange(16, 48)) == pytest.approx(16 / 48)


def test_uniform_null_matches_random_sets():
    d, k, rng = 4096, 32, np.random.default_rng(7)
    obs = np.mean([jaccard(np.sort(rng.choice(d, k, replace=False)),
                           np.sort(rng.choice(d, k, replace=False)))
                   for _ in range(2000)])
    assert obs == pytest.approx(uniform_null_jaccard(k, d), abs=0.01)


def test_label_permutation_null_is_the_uniform_null():
    """Why the spec replaced it: permuting labels of a vector gives a uniform k-set."""
    d, k, rng = 2048, 32, np.random.default_rng(3)
    v = rng.pareto(1.5, d)
    fixed = topk(rng.pareto(1.5, d), k)
    obs = np.mean([jaccard(topk(rng.permutation(v), k), fixed) for _ in range(1000)])
    assert obs == pytest.approx(uniform_null_jaccard(k, d), abs=0.01)


def test_layer_shuffle_null_separates_shared_from_specific_address():
    d, k = 1024, 16
    rng = np.random.default_rng(11)
    base = rng.random(d)
    shared = topk(base, k)
    # a cell whose pos0 address IS its own layer's rest address, and other layers
    # that share only the global basis
    others = [topk(base + rng.random(d) * 0.5, k) for _ in range(20)]
    null = layer_shuffle_null(shared, others, k)
    assert (null < 1.0).all() and null.mean() > uniform_null_jaccard(k, d)


def test_participation_ratio_counts_effective_coordinates():
    assert participation_ratio(np.ones(100)) * 100 == pytest.approx(100.0)
    v = np.zeros(100)
    v[:4] = 1.0
    assert participation_ratio(v) * 100 == pytest.approx(4.0)


def test_spearman_signs():
    x = np.arange(50.0)
    assert spearman(x, x) == pytest.approx(1.0)
    assert spearman(x, -x) == pytest.approx(-1.0)


def test_topk_share_bounds_and_monotone():
    v = np.abs(np.random.default_rng(1).normal(size=512))
    assert 0 < topk_share(v, 8) <= topk_share(v, 32) <= 1.0


def test_bh_is_monotone_and_matches_hand_case():
    # n=4, a=0.05: sorted p 0.001,0.02 clear thresholds 0.0125,0.025; BH then
    # rejects every hypothesis at or below the largest passing rank -> two rejects
    assert list(bh_reject([0.001, 0.9, 0.5, 0.02], 0.05)) == [True, False, False, True]
    assert bh_reject([0.01] * 10, 0.05).all()
    assert not bh_reject([0.9] * 10, 0.05).any()


def test_boot_ci_brackets_median():
    rng = np.random.default_rng(5)
    med, lo, hi = boot_median_ci(rng.normal(2.0, 0.5, 200), rng, n_boot=2000)
    assert lo < med < hi and lo > 1.0


def test_cell_stats_degenerate_flag_and_conservation():
    d, w = 256, 32
    rng = np.random.default_rng(13)
    pos0 = np.zeros(d)
    pos0[:10] = 100.0                       # a narrow position-0 spike, 10 equal coords
    other = rng.random(d)
    other[200:] = 0.0                       # dead coordinates
    sum_sq = pos0 + other
    pos_energy = np.zeros(w)
    pos_energy[0] = pos0.sum()
    pos_energy[1:] = other.sum() / (w - 1)
    row, _ = cell_stats(sum_sq, sum_sq ** 2, pos_energy, pos0)
    assert row["pos0_share"] == pytest.approx(pos0.sum() / sum_sq.sum())
    assert row["pos0_x_uniform"] == pytest.approx(row["pos0_share"] * w)
    # PR*d is the EFFECTIVE coordinate count: exactly 10 for 10 equal coordinates
    assert row["pr_pos0_eff"] == pytest.approx(10.0, abs=1e-9)
    assert row["degenerate32"] is True      # top-32 of pos0 reaches zero coords
    assert row["degenerate8"] is False      # top-8 stays inside the 10 live ones
