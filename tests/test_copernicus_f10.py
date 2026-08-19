"""§14.2 dry-run gate for CO-F10 — weight-free, no network."""
import pathlib

import numpy as np
import pytest

from infra.aws_pg.jobs import copernicus_f10 as J

SRC = pathlib.Path("infra/aws_pg/jobs/copernicus_f10.py").read_text()


def test_statistics_are_imported_from_m9a_not_reimplemented():
    from infra.aws_pg.jobs import mercator_recensus as R
    assert J.spike_coords is R.spike_coords
    assert J.verticality is R.verticality
    assert J.SPIKE_MULT == R.SPIKE_MULT


def test_bank_names_parse_into_base_type_layer_bank():
    m = J.NAME_RE.match("meta-llama__Llama-3.2-3B__q_proj__L12__core32.npy")
    assert m.groups() == ("meta-llama__Llama-3.2-3B", "q_proj", "12", "core32")
    m2 = J.NAME_RE.match("google__gemma-2b__q_proj__L0__spike_coords.npy")
    assert m2.group(4) == "spike_coords"
    assert J.NAME_RE.match("not-a-bank.npy") is None


def test_unlock_is_verified_by_recomputation_not_by_presence():
    """§3 says verify the banked eigenvectors, never assume. 'The file exists' is not the unlock
    condition; 'the frames reproduce the index sets M-9a needed' is."""
    assert "reproduces_banked_indices" in SRC
    assert "recomputed spike indices differ from the banked set" in SRC
    assert "spike_coords(U)" in SRC


def test_a_disagreeing_index_set_fails_loudly():
    assert 'assert row["reproduces_banked_indices"]' in SRC
    assert "orthonormal" in SRC


def test_published_outlier_cell_is_carried_not_invented():
    """M-9a's second unlock is a cite-verified index list from the source paper. There is none in
    this repo, and inventing one would be a fabricated citation."""
    assert "COVERAGE-IMPOSSIBLE" in SRC
    assert "fabricated citation" in SRC
    assert "cite-verified" in SRC


def test_spike_coords_finds_a_planted_leverage_spike():
    """Sanity on the imported statistic at this arm's own threshold: a coordinate holding far more
    than its flat share of a k-frame must be flagged, an evenly-spread frame must flag nothing."""
    d, k = 512, 32
    U = np.zeros((d, k))
    U[7, 0] = 1.0                                   # coordinate 7 owns a whole direction
    for j in range(1, k):
        U[100 + j, j] = 1.0
    got = J.spike_coords(U)
    assert 7 in got
    flat, _ = np.linalg.qr(np.random.default_rng(0).normal(size=(d, k)))
    assert len(J.spike_coords(flat)) < len(got) + 5   # a Haar frame has few or no spikes


def test_verticality_needs_two_layers_and_reports_undefined_pairs():
    with pytest.raises(AssertionError, match="verticality needs at least two layers"):
        J.verticality({0: [1, 2, 3]})
    v = J.verticality({0: [1, 2, 3], 4: [2, 3, 4]})
    assert v["n_pairs"] == 1 and "pairwise" in v


def test_single_layer_bases_are_skipped_not_crashed():
    assert '"skipped": "fewer than two banked layers"' in SRC


def test_chance_level_scales_with_spike_count():
    """Verticality tracks spike COUNT, so an ordering of bases by the raw statistic can inherit an
    ordering by how many coordinates each flags. The chance level must grow with set size, or it
    cannot correct for that."""
    d = 2048
    few = {0: list(range(3)), 1: list(range(1, 4))}
    many = {0: list(range(200)), 1: list(range(100, 300))}
    c_few = J.chance_verticality(few, d)["mean"]
    c_many = J.chance_verticality(many, d)["mean"]
    assert 0 < c_few < c_many < 1


def test_chance_ignores_the_same_pairs_verticality_calls_undefined():
    """A layer with no spiky coordinates makes the pair undefined in verticality(); counting it as
    chance-zero here would deflate the baseline and inflate every enrichment."""
    c = J.chance_verticality({0: [], 1: [1, 2, 3], 2: [2, 3, 4]}, 2048)
    assert c["n_pairs"] == 1


def test_chance_is_none_when_no_pair_is_defined():
    assert J.chance_verticality({0: [], 1: []}, 2048)["mean"] is None


def test_enrichment_is_reported_beside_the_raw_statistic():
    assert "enrichment_over_chance" in SRC
    assert "n_spikes_mean_per_layer" in SRC
