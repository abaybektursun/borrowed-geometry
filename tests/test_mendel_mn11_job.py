"""MENDEL §9 dry-run gate — MN-11's flow-field statistics."""
import numpy as np
import pytest

from infra.aws_pg.jobs import mendel_mn11_flowfield as J


def _field(shape=(8, 4, 5, 50, 32), seed=0):
    return np.random.default_rng(seed).standard_normal(shape)


def test_load_v_keeps_only_the_valid_action_dimensions(tmp_path):
    """adim_valid = 7 of 32. Averaging over all 32 would dilute every statistic ~4.6x with padding
    zeros — the silent axis error this guard exists for."""
    p = tmp_path / "b.npz"
    v = _field()
    v[..., 7:] = 0.0
    np.savez(p, v=v.astype(np.float16))
    got = J.load_v(p, 7)
    assert got.shape[-1] == 7
    assert got.dtype == np.float64
    assert np.abs(got).mean() > 0.5                 # real dims, not the zero padding


def test_load_v_refuses_an_out_of_range_valid_count(tmp_path):
    p = tmp_path / "b.npz"
    np.savez(p, v=_field((2, 2, 2, 2, 4)).astype(np.float16))
    with pytest.raises(AssertionError, match="outside"):
        J.load_v(p, 9)


def test_rel_difference_is_zero_for_identical_fields():
    v = _field((4, 2, 5, 10, 7))
    r = J.rel_difference(v, v)
    assert r["overall"] == 0.0
    assert len(r["by_t"]) == 5 and len(r["by_horizon"]) == 10 and len(r["by_adim"]) == 7


def test_rel_difference_is_scale_free():
    """The field's RMS grows across the film (0.518 -> 0.645 for U3), so an absolute difference
    would confound 'the recipes differ' with 'the field got bigger'."""
    v = _field((4, 2, 5, 10, 7))
    d = _field((4, 2, 5, 10, 7), seed=1) * 0.1
    a = J.rel_difference(v + d, v)
    b = J.rel_difference(10 * (v + d), 10 * v)
    assert a["overall"] == pytest.approx(b["overall"])


def test_rel_difference_localises_a_planted_axis():
    """Plant the whole difference on one action dimension and one t index; the profiles must point
    there and nowhere else."""
    v = _field((6, 2, 5, 10, 7), seed=2)
    w = v.copy()
    w[:, :, 3, :, 4] += 5.0                        # t index 3, action dim 4
    r = J.rel_difference(w, v)
    assert int(np.argmax(r["by_t"])) == 3
    assert int(np.argmax(r["by_adim"])) == 4


def test_argmax_profile_reports_the_dynamic_range():
    r = J.argmax_profile([1.0, 4.0, 2.0])
    assert r["argmax"] == 1 and r["max"] == 4.0 and r["ratio_max_over_min"] == 4.0
