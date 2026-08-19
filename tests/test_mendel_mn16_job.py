"""MENDEL §9 dry-run gate — MN-16's dose→horizon law."""
import math

import pytest

from infra.aws_pg.jobs import mendel_mn16_vseed as J


@pytest.mark.parametrize("beta2", [0.99, 0.999])
@pytest.mark.parametrize("dose", [4, 10, 100, 1000])
def test_the_horizon_law_matches_direct_simulation(beta2, dose):
    pred = J.horizon_law(dose, beta2)
    sim = J.simulate_horizon(dose, beta2)
    assert abs(sim / pred - 1.0) < 0.02, (dose, beta2, pred, sim)


def test_the_horizon_grows_logarithmically_not_linearly():
    """The pre-registerable prediction, and the thing the mutant gets wrong: a 10x dose buys about
    2x horizon, then less."""
    b2 = 0.999
    h = {D: J.horizon_law(D, b2) for D in (10, 100, 1000, 10000)}
    assert 1.9 < h[100] / h[10] < 2.3
    assert 1.4 < h[1000] / h[100] < 1.6
    assert 1.2 < h[10000] / h[1000] < 1.4
    assert h[10000] / h[10] < 5          # four orders of dose, under 5x horizon


def test_the_crossover_is_invariant_under_a_uniform_seed():
    """The correction to the charter. Seeding scales drift by 1/sqrt(v_s) and jitter variance by
    1/v_s, so T* = tauVar/rho^2 cannot move. If this ever fails, item 22's mechanism is right and
    MN-16's whole framing should revert."""
    for D in (2, 10, 1000):
        r = J.crossover_is_invariant(mu=0.3, sigma=1.0, dose=D)
        assert r["ratio"] == pytest.approx(1.0, abs=1e-12)
        assert r["t_star_seeded"] == pytest.approx(1.0 / 0.09, rel=1e-9)


def test_the_mutant_agrees_at_its_anchor_and_diverges_away_from_it():
    """The mutant is calibrated to the law at D = 10 — the error someone would actually make, of
    fitting one rung and assuming proportional scaling. It must be indistinguishable there and
    badly wrong elsewhere, or the resolution gate is testing a straw man."""
    b2 = 0.999
    assert J.horizon_mutant(10, b2) == pytest.approx(J.horizon_law(10, b2))
    assert J.horizon_mutant(100, b2) / J.horizon_law(100, b2) > 4
    assert J.horizon_mutant(1000, b2) / J.horizon_law(1000, b2) > 25


def test_horizon_law_refuses_a_dose_that_is_not_a_seed():
    with pytest.raises(AssertionError, match="not a seed"):
        J.horizon_law(1.0, 0.999)
    with pytest.raises(AssertionError, match="outside"):
        J.horizon_law(10.0, 1.0)
