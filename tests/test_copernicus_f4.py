"""§14.2 dry-run gate for CO-F4 — weight-free, no network."""
import pathlib

import numpy as np
import pytest

from infra.aws_pg.jobs import copernicus_f4 as J

SRC = pathlib.Path("infra/aws_pg/jobs/copernicus_f4.py").read_text()


def test_f4_is_a_charter_row_and_emits_no_verdict():
    assert "CHARTER" in J.REGISTER
    for lit in ("REFUTER-FIRED", "REFUTER-DID-NOT-FIRE", "MONOTONE", "MECHANISM-CLEAN"):
        assert lit not in SRC, f"a charter dossier must not emit {lit}"
    assert '"verdict"' not in SRC


def test_prose_figures_are_declared_unreproduced_rather_than_quoted():
    """Item 49's 4.4x and 7.6x come from prose. Baseline discipline says a number enters from an
    artifact or not at all, so the dossier must name them as gaps, never restate them as results."""
    assert "not_recomputed" in SRC
    assert "bottom_eigenvalue_separation" in SRC and "position_0_spike" in SRC


def test_every_statistic_is_computed_at_three_depths():
    """A dossier reporting L9 alone cannot show that L9 is special."""
    assert J.LAYERS == (0, 9, 17)
    assert "depth_profile" in SRC


def test_direction_profile_separates_a_spike_from_a_spread():
    d = 2048
    spike = np.zeros(d); spike[7] = 1.0
    flat = np.ones(d) / np.sqrt(d)
    ps, pf = J.direction_profile(spike), J.direction_profile(flat)
    assert ps["max_component"] == pytest.approx(1.0)
    assert ps["argmax_coord"] == 7
    assert ps["participation_ratio"] == pytest.approx(1.0)
    assert pf["participation_ratio"] == pytest.approx(d)
    assert pf["max_component"] < 0.03


def test_direction_profile_normalises_its_input():
    """A bank column arrives unit-norm, but a profile that silently depends on scale would report a
    different concentration for the same direction."""
    v = np.zeros(64); v[3] = 5.0; v[9] = 5.0
    p = J.direction_profile(v)
    assert p["max_component"] == pytest.approx(1 / np.sqrt(2))
    assert p["participation_ratio"] == pytest.approx(2.0)


def test_bank_leverage_sums_to_k_and_finds_the_pinned_coordinate():
    d, k = 512, 32
    A = np.zeros((d, k))
    for j in range(k):
        A[j, j] = 1.0
    lev = J.bank_leverage(A)
    assert lev["max"] == pytest.approx(1.0)
    assert lev["haar_expectation"] == pytest.approx(k / d)
    assert set(lev["topk_coords"]) == set(range(k))


def test_coord_agreement_reports_its_own_chance_level():
    """A shared-coordinate count with no chance level is a number nobody can read."""
    a = {"topk_coords": list(range(32)), "d": 2048}
    b = {"topk_coords": list(range(16, 48)), "d": 2048}
    g = J.coord_agreement(a, b)
    assert g["shared"] == 16 and g["k"] == 32
    assert g["chance_shared"] == pytest.approx(32 * 32 / 2048.0)
    assert g["jaccard"] == pytest.approx(16 / 48)


def test_bank_loader_rejects_a_non_orthonormal_frame(monkeypatch):
    """The banks are orthonormal by construction; one that is not means the wrong object was
    fetched, and every leverage below it would be quietly wrong."""
    import io
    buf = io.BytesIO(); np.save(buf, np.ones((16, 4)))
    monkeypatch.setattr(J, "s3_bytes", lambda uri: buf.getvalue())
    with pytest.raises(AssertionError, match="not orthonormal"):
        J.bank("q_proj", 9)


def test_convergence_record_marks_which_instruments_this_job_recomputes():
    """Five instruments converge at L9; this job re-derives two of them. Listing all five without
    saying which were recomputed would let banked prose read as fresh measurement."""
    assert len(J.CONVERGENCE) == 5
    assert sum(c["recomputed_here"] for c in J.CONVERGENCE) == 2
    for c in J.CONVERGENCE:
        assert c["artifact"] and "instrument" in c


def test_coord_agreement_refuses_frames_from_different_spaces():
    """HUMBOLDT's down_proj bank is a 16384-dim INPUT frame; q_proj's column bank is 2048-dim. A
    coordinate index only means the same thing in both if both index the same space, and comparing
    them returned 0/32 shared at every depth — an arithmetic guarantee wearing a measurement's
    clothes. The output-side frames live in mercator/banks under a __row__ infix."""
    a = {"topk_coords": list(range(32)), "d": 2048}
    b = {"topk_coords": list(range(32)), "d": 16384}
    with pytest.raises(AssertionError, match="different spaces"):
        J.coord_agreement(a, b)


def test_write_side_uses_the_row_banks():
    assert "ROW_BANKS" in SRC and "__row__" in SRC
    assert 'bank(WRITE, L, side="row")' in SRC


def test_chance_level_follows_the_actual_ambient_dimension():
    a = {"topk_coords": list(range(32)), "d": 512}
    g = J.coord_agreement(a, dict(a))
    assert g["shared"] == 32 and g["chance_shared"] == pytest.approx(32 * 32 / 512.0)
