"""MENDEL §9 dry-run gate — MN-8's anatomy statistic."""
import numpy as np
import pytest

from infra.aws_pg.jobs import mendel_mn8_magnitude as J


def test_pairwise_spearman_is_one_for_a_shared_ordering():
    x = np.arange(100, dtype=float)
    stats = {"a": x, "b": x * 3.0 + 1.0, "c": np.exp(x / 50.0)}
    r = J.pairwise_spearman(stats)
    assert set(r) == {"a|b", "a|c", "b|c"}
    assert all(v == pytest.approx(1.0) for v in r.values())


def test_pairwise_spearman_takes_absolute_value_so_a_sign_flip_is_still_one_anatomy():
    """A sink coordinate has HIGH leverage and LOW consistency, so two of the six statistics run
    in opposite directions by construction. Shared ordering is the claim; sign is not."""
    x = np.arange(50, dtype=float)
    assert J.pairwise_spearman({"a": x, "b": -x})["a|b"] == pytest.approx(1.0)


def test_pairwise_spearman_is_near_zero_for_independent_orderings():
    rng = np.random.default_rng(0)
    r = J.pairwise_spearman({"a": rng.normal(size=2000), "b": rng.normal(size=2000)})
    assert r["a|b"] < 0.1


def test_a_permutation_destroys_the_agreement():
    """The null that makes the observed value interpretable: permuting one statistic's coordinates
    collapses |rho| to ~0, so a large observed |rho| is shared ordering and not an artifact of the
    rank transform."""
    rng = np.random.default_rng(1)
    x = rng.lognormal(size=3000)
    y = x * 2.0
    assert J.pairwise_spearman({"a": x, "b": y})["a|b"] == pytest.approx(1.0)
    assert J.pairwise_spearman({"a": x, "b": rng.permutation(y)})["a|b"] < 0.1


def test_the_frozen_bars_are_ordered_and_leave_an_ambiguous_band():
    assert 0.0 < J.CATALOG_BAR < J.ONE_OBJECT_BAR < 1.0
