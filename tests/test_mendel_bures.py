"""MENDEL §9 dry-run gate — "the whitened-Bures cost on synthetic heavy-tail streams".

This is one of the four dry-runs the spec names by name. The substrate reproduces the regime the
banked cost failed in (lognormal component scales, so a few components are orders of magnitude
larger than the rest) and the same generator with tail_sigma=0 gives the healthy case, so the gate
can be shown DISCRIMINATING rather than merely passing.
"""
import numpy as np
import pytest

from infra.pg import gestalt_corr as GC
from infra.pg import mendel_bures as MB

K, D, R = 24, 64, 2


def _bands(atlas, variant, seed=0):
    """Split-half band + chance pool for one variant on one synthetic atlas."""
    a = MB.perturb(atlas, seed=seed + 1, rel=0.05)
    b = MB.perturb(atlas, seed=seed + 2, rel=0.05)
    C_self = MB.cost_matrix_variant(a, b, variant)
    _ri, ci, matched = GC.hungarian(C_self)
    chance = GC.shuffle_chance_costs(C_self, assign_cols=ci, n_draws=60)
    return MB.band_statistics(matched, chance, variant)


def test_the_heavy_tail_generator_actually_produces_a_heavy_tail():
    """If the substrate is not heavy-tailed the whole dry-run proves nothing."""
    heavy = MB.heavy_tail_stream(K=K, d=D, r=R, seed=0, tail_sigma=3.0)
    flat = MB.heavy_tail_stream(K=K, d=D, r=R, seed=0, tail_sigma=0.0)
    hs = [MB.component_scale(heavy["S"][i], heavy["mu"][i]) for i in range(K)]
    fs = [MB.component_scale(flat["S"][i], flat["mu"][i]) for i in range(K)]
    assert max(hs) / min(hs) > 100
    assert max(fs) / min(fs) < 3


def test_the_original_cost_has_an_unusable_band_on_a_heavy_tail_stream():
    """The banked symptom, reproduced: width ratio in the hundreds or worse."""
    atlas = MB.heavy_tail_stream(K=K, d=D, r=R, seed=1, tail_sigma=3.0)
    st = _bands(atlas, "original")
    assert st["width_ratio"] > MB.WIDTH_RATIO_BAR, st
    assert not st["tail_ok"]


def test_log1p_repairs_the_band_tail():
    atlas = MB.heavy_tail_stream(K=K, d=D, r=R, seed=2, tail_sigma=3.0)
    assert _bands(atlas, "log1p", seed=2)["width_ratio"] < _bands(atlas, "original",
                                                                  seed=2)["width_ratio"]


def test_a_monotone_transform_does_NOT_preserve_the_hungarian_assignment():
    """The claim this module made until the banked atlases falsified it, now pinned as a
    counterexample. Hungarian minimises a SUM; a monotone map on entries preserves the order of
    entries but not of sums. C = [[1,5],[5,10]] assigns anti-diagonally because 10 < 11, and
    log1p(C) assigns diagonally because 3.091 < 3.584."""
    C = np.array([[1.0, 5.0], [5.0, 10.0]])
    assert not MB.assignment_is_unchanged(C, np.log1p(C))
    assert C[0, 1] + C[1, 0] < C[0, 0] + C[1, 1]
    L = np.log1p(C)
    assert L[0, 0] + L[1, 1] < L[0, 1] + L[1, 0]


def test_whitening_removes_the_scale_heterogeneity_it_targets():
    atlas = MB.heavy_tail_stream(K=K, d=D, r=R, seed=5, tail_sigma=3.0)
    w = MB.whiten(atlas)
    scales = [MB.component_scale(w["S"][i], w["mu"][i]) for i in range(K)]
    assert all(abs(s - 1.0) < 1e-9 for s in scales)


def test_log1p_preserves_the_cost_ORDERING_and_whitening_does_not():
    """The precise difference between the two repairs, stated as the property that is always true
    rather than as one that merely happened on a seed.

    log1p is strictly increasing, so it preserves the rank order of EVERY pair of cost entries
    exactly (Spearman = 1) and therefore cannot change any assignment on any input. Whitening is
    not a monotone function of the original cost, so it reorders entries — which is what makes it
    a different instrument rather than a rescaling."""
    from infra.pg import mendel_critic as CR
    atlas = MB.heavy_tail_stream(K=K, d=D, r=R, seed=6, tail_sigma=3.0)
    a = MB.perturb(atlas, seed=7, rel=0.05)
    b = MB.perturb(atlas, seed=8, rel=0.05)
    C0 = MB.cost_matrix_variant(a, b, "original").ravel()
    C1 = MB.cost_matrix_variant(a, b, "log1p").ravel()
    Cw = MB.cost_matrix_variant(a, b, "whitened").ravel()
    assert CR.spearman(C0, C1) == pytest.approx(1.0)      # monotone: no decision can change
    assert CR.spearman(C0, Cw) < 0.99                     # reorders: a different instrument


def test_the_gate_refuses_a_variant_that_collapses_every_cost():
    """A degenerate 'repair' that makes all costs equal would pass ordering and tail. The
    separation clause is what stops it, and it must actually stop it."""
    flat = np.full(64, 5.0)
    st = MB.band_statistics(flat, np.full(200, 5.0), "original")
    assert st["tail_ok"] and not st["separation_ok"] and not st["passes"]


def test_the_gate_passes_a_healthy_well_separated_band():
    """The gate must be able to say YES, or it is not a gate."""
    rng = np.random.default_rng(0)
    sh = rng.normal(1.0, 0.05, 200)
    ch = rng.normal(20.0, 1.0, 400)
    st = MB.band_statistics(sh, ch, "original")
    assert st["ordering_ok"] and st["tail_ok"] and st["separation_ok"] and st["passes"]
    assert st["median_separates"] and st["median_separation"] > 10


def test_relative_variant_uses_a_median_multiple_not_a_tail_quantile():
    sh = np.concatenate([np.full(90, 1.0), np.full(10, 1e6)])   # a 10% catastrophic tail
    ch = np.full(200, 10.0)
    rel = MB.band_statistics(sh, ch, "relative")
    orig = MB.band_statistics(sh, ch, "original")
    assert rel["tau_move"] == pytest.approx(MB.RELATIVE_TAU_MULT * 1.0)
    assert orig["tau_move"] > 1e4                        # the outlier owns the p97.5
    assert rel["ordering_ok"] and not orig["ordering_ok"]


def test_band_statistics_refuse_degenerate_pools():
    with pytest.raises(AssertionError, match="degenerate pools"):
        MB.band_statistics([1.0, 2.0], np.ones(200), "original")
