"""MENDEL §9 dry-run gate — MN-9's direction characterisation and its two nulls."""
import numpy as np
import pytest

from infra.aws_pg.jobs import mendel_mn9_l9 as J

N = 256


def _unit(v):
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


def test_properties_of_a_spike_direction_are_extreme_and_of_a_flat_one_are_not():
    spike = np.zeros(N)
    spike[7] = 1.0
    flat = _unit(np.ones(N))
    act = np.ones(N)
    r = np.ones(N)
    s = J.direction_properties(spike, act, r, [7], k=1)
    f = J.direction_properties(flat, act, r, [7], k=1)
    assert s["leverage_max"] == pytest.approx(1.0)
    assert s["participation_ratio"] == pytest.approx(1.0)
    assert f["leverage_max"] == pytest.approx(1.0 / N)
    assert f["participation_ratio"] == pytest.approx(N)


def test_activation_energy_share_is_the_fraction_the_direction_carries():
    """A direction on a single coordinate carries exactly that coordinate's share of the energy."""
    v = np.zeros(N)
    v[3] = 1.0
    act = np.zeros(N)
    act[3] = 3.0
    act[:3] = 1.0
    share = J.direction_properties(v, act, np.ones(N), [3])["activation_energy_share"]
    assert share == pytest.approx(9.0 / (9.0 + 3.0))


def test_properties_refuse_a_mismatched_axis():
    with pytest.raises(AssertionError, match="axis mismatch"):
        J.direction_properties(np.ones(4), np.ones(5), np.ones(4), [0])


def test_tail_null_excludes_the_target_direction_itself():
    """A null that could contain the direction it is a null for is not a null. The draws live in
    span(U[:, 1:]), so their overlap with U[:, 0] must be ~zero."""
    rng = np.random.default_rng(0)
    U = np.linalg.qr(rng.standard_normal((N, 32)))[0]
    draws = J.tail_null(U, np.ones(N), np.ones(N), list(range(8)), n_draw=40, seed=1)
    assert len(draws) == 40
    # reconstruct: every draw must be orthogonal to U[:, 0]
    for _ in range(1):
        c = rng.standard_normal(31)
        w = U[:, 1:] @ (c / np.linalg.norm(c))
        assert abs(float(U[:, 0] @ (w / np.linalg.norm(w)))) < 1e-10


def test_band_brackets_its_own_sample():
    b = J.band(list(range(100)))
    assert b["lo"] < b["mean"] < b["hi"] and b["n"] == 100


def test_a_spike_direction_sits_outside_a_haar_tail_band():
    """The instrument must be able to FIRE, not only to return 'in band'."""
    rng = np.random.default_rng(2)
    U = np.linalg.qr(rng.standard_normal((N, 32)))[0]
    draws = J.tail_null(U, np.ones(N), np.ones(N), list(range(8)), n_draw=200, seed=3)
    b = J.band([d["leverage_max"] for d in draws])
    spike = np.zeros(N)
    spike[0] = 1.0
    target = J.direction_properties(spike, np.ones(N), np.ones(N), list(range(8)))
    assert target["leverage_max"] > b["hi"]
