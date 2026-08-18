"""§14.2 dry-run gate for CO-F8 — weight-free, no network."""
import pathlib

import numpy as np
import pytest

from infra.aws_pg.jobs import copernicus_f8 as J

SRC = pathlib.Path("infra/aws_pg/jobs/copernicus_f8.py").read_text()


def test_f8_is_a_charter_row_and_emits_no_verdict():
    assert "CHARTER" in J.REGISTER
    for lit in ("REFUTER-FIRED", "REFUTER-DID-NOT-FIRE", "MONOTONE", "SINK-SPECIFIC"):
        assert lit not in SRC
    assert '"verdict"' not in SRC


def test_only_residual_space_frames_are_admitted():
    """A coordinate index means 'residual axis 1967' only in a 2048-dim frame. down_proj's COLUMN
    frame is 16384-dim (the MLP intermediate) and index 1967 there names something else. CO-F4
    reported a clean 0/32 at every depth by ignoring exactly this (journal D102)."""
    assert J.RESIDUAL_D == 2048
    assert 'A.shape[0] != RESIDUAL_D' in SRC
    assert "not a residual-space frame" in SRC


def test_excluded_cells_are_recorded_with_their_dimension():
    """Silently dropping a cell makes a partial census look complete."""
    assert '"excluded"' in SRC and '"d": int(A.shape[0])' in SRC


def test_cell_record_ranks_the_subject_against_the_frame():
    d, k = 2048, 2
    A = np.zeros((d, k))
    A[J.SUBJECT, 0] = 1.0                       # the subject IS the top direction, strictly
    A[5, 1] = A[9, 1] = 1 / np.sqrt(2)          # two coordinates share the second column
    r = J.cell_record(A)
    assert r["coord_rank"] == 1
    assert r["coord_leverage"] == pytest.approx(1.0)
    assert r["argmax_coord"] == J.SUBJECT
    assert r["haar_expectation"] == pytest.approx(k / d)
    assert r["leverage_over_haar"] == pytest.approx(d / k)


def test_ranks_are_deterministic_under_ties():
    """An unstable tie-break would make the rank, and the leaderboard's argmax, vary between runs
    on byte-identical input."""
    d, k = 64, 4
    A = np.zeros((d, k))
    for j in range(k):
        A[j, j] = 1.0                            # four coordinates tied at leverage 1
    assert J.cell_record(A, coord=0)["argmax_coord"] == 0
    assert J.cell_record(A, coord=3)["coord_rank"] == 4      # stable: ties keep index order


def test_cell_record_refuses_a_coordinate_outside_the_frame():
    """The D102 lesson stated as a precondition: an index is only meaningful in a frame that has
    it. Asking for residual axis 1967 in a 64-dim frame is a category error, not a rank of None."""
    A = np.eye(64)[:, :4]
    with pytest.raises(AssertionError, match="does not exist in a 64-dim frame"):
        J.cell_record(A, coord=J.SUBJECT)


def test_cell_record_reports_a_low_rank_when_the_subject_is_absent():
    d, k = 2048, 32
    A = np.zeros((d, k))
    for j in range(k):
        A[j, j] = 1.0                            # subject 1967 has zero leverage
    r = J.cell_record(A)
    assert r["coord_leverage"] == pytest.approx(0.0)
    assert r["coord_rank"] > k
    assert r["argmax_coord"] != J.SUBJECT


def test_leverage_sums_to_k():
    rng = np.random.default_rng(0)
    Q, _ = np.linalg.qr(rng.normal(size=(256, 16)))
    assert J.leverage(Q).sum() == pytest.approx(16.0)


def test_the_rank1_leaderboard_control_exists():
    """Some coordinate is rank-1 in EVERY cell, so the subject's count is unreadable alone. Without
    the leaderboard this arm would be a victory lap for a number picked in advance — the house
    failure mode is premature unification around exactly this shape of object."""
    assert "rank1_leaderboard" in SRC
    assert "n_distinct_rank1_coords" in SRC
    assert "subject_rank1_share" in SRC


def test_subject_is_a_parameter_not_a_hardcode():
    """A biography that can only be written about one coordinate cannot be run as its own control."""
    assert '"--coord"' in SRC
    assert "def cell_record(A, coord=SUBJECT)" in SRC
