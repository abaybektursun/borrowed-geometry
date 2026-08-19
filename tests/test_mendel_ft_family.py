"""MENDEL §9 dry-run gate — the FT-family job's pure helpers."""
import numpy as np
import pytest

from infra.aws_pg.jobs import mendel_ft_family as J


def test_plenum_survival_keeps_only_labelled_ft_cells():
    """Three things must be filtered: non-ft units, faculties outside the labelled four, and the
    unadjudicated cells (label=None) — which in PLENUM are the entire grounding faculty."""
    m = {"cells": [
        {"unit": "ft-vqav2", "faculty": "caption", "label": "retained"},
        {"unit": "ft-vqav2", "faculty": "ocr", "label": "consumed"},
        {"unit": "ft-vqav2", "faculty": "grounding", "label": None},
        {"unit": "ft-vqav2", "faculty": "grounding", "label": "retained"},   # wrong faculty
        {"unit": "pi0", "faculty": "caption", "label": "retained"},          # not an ft unit
        {"unit": "ft-gqa", "faculty": "vqa", "label": "partial"},
    ]}
    s = J.plenum_survival(m)
    assert set(s) == {"ft-vqav2", "ft-gqa"}
    assert s["ft-vqav2"] == {"caption": True, "ocr": False}
    assert s["ft-gqa"] == {"vqa": False}          # partial counts as not-retained


def test_survival_rate_is_a_fraction_over_the_faculties_that_were_adjudicated():
    m = {"cells": [{"unit": "ft-x", "faculty": f, "label": lab} for f, lab in
                   (("caption", "retained"), ("ocr", "retained"),
                    ("vqa", "consumed"), ("reading", "retained"))]}
    s = J.plenum_survival(m)["ft-x"]
    assert float(np.mean(list(s.values()))) == pytest.approx(0.75)


def test_energy_matched_control_reports_its_match_quality_and_is_orthonormal():
    """The old version of this test asserted `abs(e - 0.30) < 0.05` — a 17% tolerance on a routine
    that claims 3%. It passed while the control was missing its own tolerance, which is how a
    silently-unmatched control got into MN-2 and MN-6. The contract is now the honest one: the
    subspace is orthonormal, and `matched` says exactly whether tol was met."""
    rng = np.random.default_rng(0)
    act = rng.lognormal(0.0, 1.0, 512)
    Q, m = J.energy_matched(act, 32, 0.30, seed=3)
    assert Q.shape == (512, 32)
    assert np.allclose(Q.T @ Q, np.eye(32), atol=1e-8)
    assert m["matched"] == (m["rel_error"] <= m["tol"])
    assert m["e_achieved"] > 0.0

def test_the_incumbent_this_arm_must_beat_is_named_not_invented():
    """MN-2's functional half is only a co-location finding if it beats total ||dW||. The bar is
    MN-5's banked number, carried as a constant so it cannot drift from the artifact."""
    assert J.MN5_INCUMBENT_RHO == pytest.approx(-0.4734, abs=1e-4)


def test_labelled_faculties_exclude_grounding():
    assert "grounding" not in J.LABELLED_FACULTIES and len(J.LABELLED_FACULTIES) == 4
