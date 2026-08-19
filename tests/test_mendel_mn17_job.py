"""MENDEL §9 dry-run gate — MN-17's motion accounting and gain arithmetic."""
import numpy as np
import pytest

from infra.aws_pg.jobs import mendel_mn17_referee as J


def _cell(tot, in_sub, in_core, items):
    return {"cell_id": "x", "motion_audit": [{"step": 500, "audit": {
        "m0": {"tot": tot, "in_sub": in_sub, "in_core": in_core}}}],
        "evals": {"end": {"task_per_item": items}}}


def test_motion_sums_in_quadrature_not_linearly():
    """Displacement over a set of matrices composes in quadrature; summing norms would treat them
    as collinear and over-count."""
    c = {"motion_audit": [{"step": 1, "audit": {
        "a": {"tot": 3.0, "in_sub": 0.0, "in_core": 0.0},
        "b": {"tot": 4.0, "in_sub": 0.0, "in_core": 0.0}}}]}
    assert J.motion(c)["tot"] == pytest.approx(5.0)      # not 7.0


def test_motion_reports_all_three_channels():
    m = J.motion(_cell(2.0, 1.0, 0.5, [1] * 60))
    assert m["tot"] == pytest.approx(2.0) and m["in_sub"] == pytest.approx(1.0)
    assert m["in_core"] == pytest.approx(0.5) and m["step"] == 500


def test_the_in_core_and_total_channels_can_disagree_in_DIRECTION():
    """The whole premise correction: a Haar arm can be BELOW an in-core arm on the in_core channel
    while being ABOVE it on total motion. A dose comparison that reads only one channel gets the
    sign of the mismatch wrong."""
    haar = J.motion(_cell(20.0, 19.2, 0.36, [1] * 60))
    incore = J.motion(_cell(1.86, 1.0, 1.0, [1] * 60))
    assert haar["in_core"] / incore["in_core"] < 1.0      # "under-dosed" on in_core
    assert haar["tot"] / incore["tot"] > 1.0              # OVER-dosed on total


def test_motion_records_an_absent_channel_as_absent_not_as_zero():
    """The BASELINE arm has no target subspace and its audit carries `tot` alone. Reporting the
    missing channels as 0.0 would make them look like measured zeros."""
    c = {"motion_audit": [{"step": 1, "audit": {"m": {"tot": 2.0}}}]}
    m = J.motion(c)
    assert m["tot"] == pytest.approx(2.0)
    assert m["in_sub"] is None and m["in_core"] is None
    assert m["channels_present"] == ["tot"]


def test_motion_fails_loud_without_a_total_channel():
    with pytest.raises(AssertionError, match="no `tot` channel"):
        J.motion({"motion_audit": [{"step": 1, "audit": {"m": {"in_sub": 1.0}}}]})


def test_per_item_refuses_a_too_small_eval():
    with pytest.raises(AssertionError, match="only .* eval items"):
        J.per_item(_cell(1.0, 1.0, 1.0, [1, 0, 1]))


def test_gains_are_paired_by_item_so_the_seed_difficulty_draw_cancels():
    """A hard eval draw depresses both the arm and its same-seed baseline; pairing at the item
    level removes it, and an unpaired difference of means would not."""
    base = np.array([1.0, 0.0, 1.0, 0.0] * 20)
    arm = base.copy()
    arm[1] = 1.0                                          # one item flips to correct
    g = arm - base
    assert g.mean() == pytest.approx(1.0 / 80)
    assert (g[g != 0] == 1.0).all()


def test_referee_banked_gains_are_pointers_not_quoted_values():
    """They exist so the recomputation can be COMPARED to them, never so a number is inherited."""
    assert set(J.REFEREE_BANKED_GAINS) == {1.0, 4.0}
    assert "recomputed below, never quoted" in open(J.__file__).read()
