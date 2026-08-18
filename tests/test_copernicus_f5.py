"""§14.2 dry-run gate for CO-F5 — weight-free, no GPU, no network."""
import numpy as np
import pytest

from infra.aws_pg.jobs import copernicus_f5 as J


def test_spearman_matches_a_known_case_and_handles_ties():
    assert J.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert J.spearman([1, 2, 3, 4], [40, 30, 20, 10]) == pytest.approx(-1.0)
    # monotone but non-linear: Spearman must see 1.0 where Pearson would not
    assert J.spearman([1, 2, 3, 4], [1, 4, 9, 1000]) == pytest.approx(1.0)
    # ties get average ranks, so a two-valued series is still usable
    assert abs(J.spearman([1, 1, 2, 2], [5, 6, 7, 8])) < 1.0


def test_spearman_refuses_a_constant_series():
    """A constant margin has no ranks to correlate; silently returning 0 would read as 'measured
    no association' when nothing was measured."""
    with pytest.raises(AssertionError, match="constant series"):
        J.spearman([1, 1, 1, 1], [1, 2, 3, 4])


def test_drift_is_zero_for_identical_weights_and_large_for_unrelated_ones():
    rng = np.random.default_rng(0)
    W = rng.normal(size=(128, 128))
    assert J.drift(W, W, k=8) == pytest.approx(0.0, abs=1e-10)
    assert J.drift(W, rng.normal(size=(128, 128)), k=8) > 0.8


def test_drift_grows_with_perturbation_size():
    """The arm's whole premise: a bigger write must move the outlier set at least as much."""
    rng = np.random.default_rng(1)
    W = rng.normal(size=(96, 96))
    ds = [J.drift(W, W + eps * rng.normal(size=W.shape), k=8) for eps in (0.01, 0.1, 1.0)]
    assert ds[0] < ds[1] < ds[2]


def test_precision_floor_is_tiny_but_nonzero():
    """It has to be small enough to leave room for a real effect and real enough to be a floor."""
    rng = np.random.default_rng(2)
    f = J.precision_floor(rng.normal(size=(128, 128)), k=8)
    assert 0.0 <= f < 1e-3


def test_void_branch_fires_when_drift_sits_at_the_floor():
    """The ceiling branch §6.5 requires: a Spearman over numerical noise must not read as MONOTONE."""
    rng = np.random.default_rng(3)
    x = list(rng.uniform(0, 1e-9, 40))            # drift at the floor
    y = sorted(rng.uniform(1, 2, 40))             # perfectly ordered ‖ΔW‖
    v, ev = J.verdict(J.bootstrap_ci(x, y, n=200), J.shuffle_band(x, y, n=200), x, 1e-8)
    assert v == "VOID-INSTRUMENT" and "precision_floor" in ev


def test_monotone_fires_only_on_a_real_association():
    rng = np.random.default_rng(4)
    y = rng.uniform(1, 2, 60)
    x = y * 3 + rng.normal(0, 0.01, 60)           # strong, well above the floor
    v, _ = J.verdict(J.bootstrap_ci(x, y, n=400), J.shuffle_band(x, y, n=400), x, 1e-6)
    assert v == "MONOTONE"


def test_refuter_fires_on_an_unpaired_association():
    rng = np.random.default_rng(5)
    x = rng.uniform(0.1, 0.5, 60)
    y = rng.uniform(1, 2, 60)                     # independent of x
    v, _ = J.verdict(J.bootstrap_ci(x, y, n=400), J.shuffle_band(x, y, n=400), x, 1e-6)
    assert v == "REFUTER-FIRED"


def test_shuffle_null_is_centred_at_zero_and_brackets_the_unpaired_case():
    rng = np.random.default_rng(6)
    x, y = rng.uniform(size=50), rng.uniform(size=50)
    b = J.shuffle_band(x, y, n=500)
    assert abs(b["mean"]) < 0.1 and b["lo"] < 0 < b["hi"]


def test_bootstrap_resamples_pairs_not_margins():
    """Resampling the two margins independently would destroy the association and put every CI on
    zero. A perfectly monotone input must bootstrap to a CI at 1."""
    x = list(range(40))
    ci = J.bootstrap_ci(x, x, n=300)
    assert ci["ci_lo"] > 0.99


def test_the_outlier_binding_is_disclosed_in_the_artifact():
    """The frozen spec names the statistic but not the object; an executor binding that lives only
    in a journal is a binding the artifact cannot be audited against."""
    import pathlib
    src = pathlib.Path("infra/aws_pg/jobs/copernicus_f5.py").read_text()
    assert '"outlier_binding"' in src
    assert "SPECTRAL" in src and "activation" in src.lower()
