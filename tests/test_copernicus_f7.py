"""§14.2 dry-run gate for CO-F7 — weight-free, no network."""
import pathlib

import numpy as np
import pytest

from infra.aws_pg.jobs import copernicus_f7 as J

SRC = pathlib.Path("infra/aws_pg/jobs/copernicus_f7.py").read_text()

BASE = 2.0
TRUE_MIXED = {"a": 2.004, "b": 2.006, "c": 1.998, "d": 1.997}      # two worse, two better
TRUE_WORSE = {"a": 2.004, "b": 2.006, "c": 2.005, "d": 2.007}      # all worse than base


def _row(losses):
    return {"per_finetune": {k: {"task_loss": v} for k, v in losses.items()}}


def test_f7_is_a_charter_row_and_carries_m6s_void_forward():
    assert "CHARTER" in J.REGISTER
    assert "VOID-INSTRUMENT" in J.PRECONDITION and "cannot rehabilitate" in J.PRECONDITION
    for lit in ("REFUTER-FIRED", "MONOTONE", "MECHANISM-CLEAN"):
        assert lit not in SRC
    assert '"verdict"' not in SRC


def test_denominator_reports_its_own_sign_stability():
    """A relative gap divides by base->fine-tune distance. If that distance changes sign across the
    cohort, the same absolute overshoot enters a pooled mean with opposite signs."""
    mixed = J.denominators(BASE, TRUE_MIXED)
    assert mixed["n_worse_than_base"] == 2 and mixed["n_better_than_base"] == 2
    assert mixed["sign_is_stable"] is False
    stable = J.denominators(BASE, TRUE_WORSE)
    assert stable["sign_is_stable"] is True and stable["n_better_than_base"] == 0


def test_relative_gap_excludes_finetunes_whose_denominator_flips_sign():
    """Only fine-tunes WORSE than base have a meaningfully-signed denominator; pooling the others
    would let a better-than-base fine-tune cancel a real overshoot."""
    r = J.rank_row(_row({k: 2.002 for k in TRUE_MIXED}), 128, BASE, TRUE_MIXED)
    assert r["n_in_relative_gap"] == 2
    assert r["relative_gap_worse_than_base_only"] is not None


def test_relative_gap_is_none_when_no_denominator_is_usable():
    """Returning 0.0 would read as 'no overshoot' when the truth is 'not computable'."""
    all_better = {k: 1.99 for k in TRUE_MIXED}
    r = J.rank_row(_row({k: 1.995 for k in all_better}), 8, BASE, all_better)
    assert r["n_in_relative_gap"] == 0
    assert r["relative_gap_worse_than_base_only"] is None
    assert r["fraction_of_write_recovered"] is None


def test_absolute_overshoot_is_reported_beside_every_relative_one():
    """A ratio whose numerator and denominator are both ~1e-3 is unreadable without its scale."""
    r = J.rank_row(_row({k: 2.001 for k in TRUE_WORSE}), 128, BASE, TRUE_WORSE)
    assert "abs_overshoot_nats_mean" in r and "abs_overshoot_nats_median" in r
    assert r["abs_overshoot_nats_mean"] < 0                  # decoded better than every fine-tune
    assert r["n_beating_their_finetune"] == 4
    assert r["n_beating_base"] == 0                          # but never better than base


def test_account_A_is_killed_only_by_its_named_killer():
    """Regularization predicts the decoded model beats BASE. If it ever does, the account must
    survive — a killer that fires regardless of the data is not a killer."""
    worse_than_base = [J.rank_row(_row({k: 2.001 for k in TRUE_WORSE}), r, BASE, TRUE_WORSE)
                       for r in (8, 128)]
    out = J.assess(worse_than_base, J.denominators(BASE, TRUE_WORSE))
    assert out["A_reconstruction_as_regularization"]["killed_at_its_named_killer"] is True

    beats_base = [J.rank_row(_row({k: 1.990 for k in TRUE_WORSE}), r, BASE, TRUE_WORSE)
                  for r in (8, 128)]
    out2 = J.assess(beats_base, J.denominators(BASE, TRUE_WORSE))
    assert out2["A_reconstruction_as_regularization"]["killed_at_its_named_killer"] is False


def test_both_accounts_are_named_with_their_killers_in_source():
    assert "RECONSTRUCTION AS REGULARIZATION" in SRC
    assert "VANISHING DENOMINATOR" in SRC
    assert SRC.count("Killed by:") >= 2
