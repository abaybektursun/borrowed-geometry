"""MENDEL §9 dry-run gate — the completion report's ledger/artifact audit.

An audit that only ever prints "clean" is decoration. Each defect class it claims to catch is
planted here and must be caught.
"""
import json

import pytest

from infra.pg import mendel_program as MP
from scripts import mendel_report as RP


def test_the_real_ledger_has_the_charter_roster():
    rows = RP.read_ledger()
    assert len(rows) == 23
    assert {r["arm"] for r in rows} == set(MP.ROSTER)


def test_audit_catches_a_banked_arm_with_no_artifact(monkeypatch):
    monkeypatch.setattr(RP, "banked_metrics", lambda arm: None)
    rows = [{"arm": "MN-9", "kind": "ARM", "item": "19", "wave": "W1", "state": "BANKED",
             "verdict": "UNEXCEPTIONAL", "artifact": "mendel/mn9_metrics.json"}]
    d = RP.audit(rows)["defects"]
    assert len(d) == 1 and "no metrics artifact" in d[0]["defect"]


def test_audit_catches_a_ledger_verdict_that_disagrees_with_its_artifact(monkeypatch):
    """The failure mode this exists for: an arm re-run, the artifact updated, the ledger row left
    saying what the old run said."""
    monkeypatch.setattr(RP, "banked_metrics", lambda arm: {"verdict": "EXCEPTIONAL"})
    rows = [{"arm": "MN-9", "kind": "ARM", "item": "19", "wave": "W1", "state": "BANKED",
             "verdict": "UNEXCEPTIONAL", "artifact": "mendel/mn9_metrics.json"}]
    d = RP.audit(rows)["defects"]
    assert any("ledger verdict != artifact verdict" == x["defect"] for x in d), d


def test_audit_catches_a_verdict_outside_the_frozen_set(monkeypatch):
    monkeypatch.setattr(RP, "banked_metrics", lambda arm: {"verdict": "MOSTLY-INHERITED"})
    rows = [{"arm": "MN-1", "kind": "MDE", "item": "26a", "wave": "W1", "state": "BANKED",
             "verdict": "MOSTLY-INHERITED", "artifact": "x"}]
    d = RP.audit(rows)["defects"]
    assert any(x["defect"] == "verdict outside the frozen set" for x in d), d


def test_audit_is_clean_on_a_consistent_row(monkeypatch):
    monkeypatch.setattr(RP, "banked_metrics", lambda arm: {"verdict": "UNEXCEPTIONAL"})
    rows = [{"arm": "MN-9", "kind": "ARM", "item": "19", "wave": "W1", "state": "BANKED",
             "verdict": "UNEXCEPTIONAL", "artifact": "mendel/mn9_metrics.json"}]
    assert RP.audit(rows)["n_defects"] == 0


def test_the_live_tree_passes_its_own_audit():
    """The report is only useful if the tree it describes is actually consistent right now."""
    assert RP.audit(RP.read_ledger())["defects"] == []


# --------------------------------------------------------------------------------------------
# the MN-6 energy-match recompute
# --------------------------------------------------------------------------------------------
def test_sign_test_p_is_the_exact_two_sided_binomial():
    """Pinned against hand-computable values, because the first version of this script used
    `permutation_pvalue` on synthetic group labels — which answers a different question and
    returned 0.73 where the true p is 7.5e-11."""
    from scripts import mendel_energy_match_recompute as R
    assert R.sign_test_p(0, 1) == 1.0                      # 2 * 1/2
    assert R.sign_test_p(1, 2) == 1.0                      # capped at 1
    assert abs(R.sign_test_p(0, 10) - 2 / 1024) < 1e-15
    assert abs(R.sign_test_p(1, 40) - 2 * 41 / 2.0 ** 40) < 1e-18
    assert R.sign_test_p(20, 40) == 1.0                    # a dead heat is not evidence
    assert R.sign_test_p(39, 40) == R.sign_test_p(1, 40)   # symmetric under direction


def test_sign_test_p_refuses_impossible_counts():
    from scripts import mendel_energy_match_recompute as R
    with pytest.raises(AssertionError):
        R.sign_test_p(5, 4)
    with pytest.raises(AssertionError):
        R.sign_test_p(0, 0)
