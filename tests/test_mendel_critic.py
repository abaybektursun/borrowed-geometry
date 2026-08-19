"""MENDEL §9 dry-run gate — the critic-pass statistics (G1/G2).

A critic pass whose own arithmetic is wrong is worse than no critic pass: it launders an error into
a confirmation. Every statistic here is checked against a value computable by hand or by an
independent identity.
"""
import math

import numpy as np
import pytest

from infra.pg import mendel_critic as CR


# ---------------------------------------------------------------------------
# Ranks and Spearman — the tie case is load-bearing
# ---------------------------------------------------------------------------
def test_average_rank_averages_ties():
    assert CR.average_rank([10, 20, 20, 40]).tolist() == [1.0, 2.5, 2.5, 4.0]


def test_average_rank_on_the_am3_covariate_reproduces_the_tie_structure():
    """|log 0.5| == |log 2| exactly. AM-3's magnitude covariate therefore has a genuine tie, and
    the ranks must average it: 5.5, 5.5 rather than 5, 6."""
    s = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
    r = CR.average_rank([abs(math.log(v)) for v in s])
    assert r.tolist() == [7.0, 5.5, 3.0, 1.0, 2.0, 4.0, 5.5]


def test_spearman_is_one_on_a_monotone_relation_and_minus_one_reversed():
    x = [1, 2, 3, 4, 5]
    assert CR.spearman(x, [2, 4, 6, 8, 10]) == pytest.approx(1.0)
    assert CR.spearman(x, [10, 8, 6, 4, 2]) == pytest.approx(-1.0)


def test_spearman_is_zero_on_a_symmetric_U():
    """The AM-3 situation in miniature: a U-shaped response has no monotone rank signal at all, so
    a signed rank statistic reads 0 no matter how large the effect."""
    assert CR.spearman([-2, -1, 0, 1, 2], [4, 1, 0, 1, 4]) == pytest.approx(0.0)


def test_ignoring_ties_gives_a_different_and_wrong_rho():
    """Pins the exact failure this module was written to avoid. Breaking the AM-3 tie arbitrarily
    yields 0.9643; averaging it yields 0.9370, which is the banked value."""
    s = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
    ppl = [12.974, 12.458, 12.213, 12.130, 12.191, 12.427, 13.644]
    mag = [abs(math.log(v)) for v in s]
    correct = CR.spearman(mag, ppl)

    def naive(x, y):
        rx = np.argsort(np.argsort(np.asarray(x, float))).astype(float)
        ry = np.argsort(np.argsort(np.asarray(y, float))).astype(float)
        rx, ry = rx - rx.mean(), ry - ry.mean()
        return float(rx @ ry / math.sqrt((rx @ rx) * (ry @ ry)))

    assert correct == pytest.approx(0.9370, abs=5e-5)
    assert naive(mag, ppl) == pytest.approx(0.9643, abs=5e-5)
    assert correct != pytest.approx(naive(mag, ppl))


def test_spearman_refuses_a_constant_variable():
    with pytest.raises(AssertionError, match="undefined when either variable is constant"):
        CR.spearman([1, 1, 1], [1, 2, 3])


# ---------------------------------------------------------------------------
# Exact permutation p
# ---------------------------------------------------------------------------
def test_exact_p_enumerates_all_permutations_and_is_never_zero():
    r = CR.spearman_exact_p([1, 2, 3, 4, 5], [1, 2, 3, 4, 5])
    assert r["n_permutations"] == math.factorial(5)
    assert r["rho"] == pytest.approx(1.0)
    assert r["p_exact"] == pytest.approx(2 / 120)      # +1 and -1 are both |rho| = 1


def test_exact_p_refuses_an_enumeration_it_should_not_attempt():
    """The first draft of this pass hung on a 14-row arm. n! is not a computation."""
    with pytest.raises(AssertionError, match="exact enumeration refused"):
        CR.spearman_exact_p(list(range(14)), list(range(14)))


# ---------------------------------------------------------------------------
# Bootstraps
# ---------------------------------------------------------------------------
def test_paired_bootstrap_brackets_a_known_mean():
    rng = np.random.default_rng(0)
    r = CR.paired_bootstrap(rng.normal(5.0, 1.0, 400), n_boot=4000)
    assert r["ci_lo"] < 5.0 < r["ci_hi"] and abs(r["mean"] - 5.0) < 0.2


def test_ratio_bootstrap_recovers_a_planted_ratio():
    rng = np.random.default_rng(1)
    den = rng.uniform(1.0, 2.0, 300)
    r = CR.ratio_bootstrap(den * 5.0, den, n_boot=4000)
    assert r["ratio"] == pytest.approx(5.0)
    assert r["ci_lo"] < 5.0 < r["ci_hi"] or r["ci_lo"] == r["ci_hi"] == pytest.approx(5.0)


def test_ratio_bootstrap_refuses_unpaired_vectors():
    with pytest.raises(AssertionError, match="matched vectors"):
        CR.ratio_bootstrap([1.0, 2.0, 3.0], [1.0, 2.0])


# ---------------------------------------------------------------------------
# Threshold fragility — the AM-2 statistic
# ---------------------------------------------------------------------------
def test_threshold_fragility_is_near_zero_for_a_comfortable_margin():
    r = CR.threshold_fragility([1.50, 1.52, 1.48], 1.10)
    assert r["p_fails_threshold"] == 0.0 and r["margin"] > 0.3


def test_threshold_fragility_is_large_for_a_hairline_crossing():
    """AM-2's actual per-seed ratios. The point estimate clears 1.10 by 0.0035; a bootstrap over
    three seeds fails to clear it a large fraction of the time, and with n=3 there are only 10
    distinct resample means, which is itself worth reporting."""
    r = CR.threshold_fragility([1.1232, 1.0936, 1.0937], 1.10)
    assert r["point_estimate"] == pytest.approx(1.1035, abs=1e-4)
    assert r["margin"] == pytest.approx(0.0035, abs=1e-4)
    assert r["p_fails_threshold"] > 0.2
    assert r["n_distinct_resample_means"] == 10


# ---------------------------------------------------------------------------
# Slopes — the AM-5 statistic
# ---------------------------------------------------------------------------
def test_loglog_slope_recovers_a_power_law():
    x = np.array([1.0, 2.0, 4.0, 8.0, 16.0])
    assert CR.loglog_slope(x, x ** -0.5, window=5) == pytest.approx(0.5)


def test_slope_window_sweep_exposes_window_sensitivity():
    """A series that is steep early and flat late gives different slopes at different windows.
    Reporting the sweep is how an unstated window becomes visible rather than being papered over
    by whichever window agrees with the banked verdict."""
    x = np.arange(1, 21, dtype=float)
    y = np.concatenate([np.linspace(9.0, 2.0, 12), np.full(8, 2.0)])
    s = CR.slope_window_sweep(x, y)
    assert s["last3"] < s["last10"]
    assert set(s) == {"last3", "last5", "last8", "last10"}


def test_slope_window_sweep_skips_windows_longer_than_the_series():
    assert set(CR.slope_window_sweep([1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0])) == {"last3"}


# ---------------------------------------------------------------------------
# Perplexity estimators — the AM-1 distinction
# ---------------------------------------------------------------------------
def test_per_window_and_corpus_perplexity_are_different_objects():
    """exp(mean of per-window rates) != exp(total nll / total tokens) when windows differ. AM-1
    quotes its contrast on one and its positive control on the other; a reproduction must use the
    right one for each."""
    nll = [100.0, 400.0]
    ntok = [100.0, 100.0]
    pw = CR.perplexity_from_window_nll(nll, ntok)
    assert pw.tolist() == [pytest.approx(math.e), pytest.approx(math.e ** 4)]
    assert CR.corpus_perplexity(nll, ntok) == pytest.approx(math.e ** 2.5)
    assert float(pw.mean()) != pytest.approx(CR.corpus_perplexity(nll, ntok))


def test_perplexity_refuses_a_zero_token_window():
    with pytest.raises(AssertionError, match="zero tokens"):
        CR.perplexity_from_window_nll([1.0], [0.0])


def test_reproduction_verdict_reports_the_gap_it_judged():
    ok = CR.reproduction_verdict(1.1035, 1.1035, 0.001)
    assert ok["reproduced"] and ok["abs_diff"] == 0.0
    bad = CR.reproduction_verdict(0.9643, 0.9370, 0.002)
    assert not bad["reproduced"] and bad["abs_diff"] == pytest.approx(0.0273, abs=1e-4)
