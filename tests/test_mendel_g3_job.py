"""MENDEL §9 dry-run gate — G3's pure helpers.

G3 reads banked JSON, so its risk is not numerics but SILENT MISCOUNTING: a cell record whose
shape the counter does not recognise, or a summary field trusted instead of recomputed. Both are
pinned here.
"""
import pytest

from infra.aws_pg.jobs import mendel_g3_plenum as G3


def test_cell_state_reads_both_record_shapes():
    assert G3._cell_state({"verdict": "retained", "scope": "x", "pointer": "p"}) == "retained"
    assert G3._cell_state({"state": "VOID", "gate": "N1_power", "pointer": "p"}) == "VOID"


def test_cell_state_refuses_a_shape_it_does_not_know():
    """Counting an unknown record as 'not pending' is exactly the silent pass the gate exists to
    prevent, so an unrecognised shape must raise rather than fall through."""
    with pytest.raises(AssertionError, match="neither `verdict` nor `state`"):
        G3._cell_state({"pointer": "p", "scope": "x"})


def test_rescore_recomputes_from_rows_and_reports_the_banked_value():
    block = {"hit_rate": 0.5, "n_scored": 4,
             "rows": [{"outcome": "hit"}, {"outcome": "hit"},
                      {"outcome": "miss"}, {"outcome": "miss"},
                      {"outcome": "unmeasured"}]}
    r = G3._rescore(block)
    assert r["hit_rate"] == 0.5 and r["n_scored"] == 4 and r["unmeasured"] == 1
    assert r["n_rows"] == 5 and r["banked_hit_rate"] == 0.5


def test_rescore_surfaces_a_summary_that_drifted_from_its_rows():
    """The whole point of recomputing: a banked hit_rate that no longer matches its own rows must
    be visible, not inherited."""
    block = {"hit_rate": 0.99, "n_scored": 2,
             "rows": [{"outcome": "hit"}, {"outcome": "miss"}]}
    r = G3._rescore(block)
    assert r["hit_rate"] == 0.5 and r["banked_hit_rate"] == 0.99


def test_rescore_refuses_a_predictor_with_nothing_adjudicated():
    with pytest.raises(AssertionError, match="no adjudicated rows"):
        G3._rescore({"hit_rate": 0.0, "n_scored": 0,
                     "rows": [{"outcome": "unmeasured"}, {"outcome": "unmeasured"}]})
