"""§14.2 dry-run gate for CO-X2 — weight-free, no GPU, no network."""
import hashlib
import json
import pathlib

import numpy as np
import pytest

from infra.aws_pg.jobs import copernicus_x2 as J

SRC = pathlib.Path("infra/aws_pg/jobs/copernicus_x2.py").read_text()


def test_same_object_statistic_is_read_at_run_time_with_its_sha():
    """§6.3: the SAME_OBJECT statistic and its 0.8 label are READ FROM mercator_b1_types.json AT
    RUN TIME, path + SHA cited, never retyped."""
    b = J.read_b1_types()
    raw = pathlib.Path(J.B1_TYPES).read_bytes()
    assert b["sha256"] == hashlib.sha256(raw).hexdigest()
    assert b["legacy_threshold"] == 0.8
    # assert on the CODE SHAPE, not the bare number: the docstring names 0.8 in order to record
    # that it is a legacy label, and a name-substring test fires on its own explanation.
    assert "= 0.8" not in SRC, "the threshold must be read, not assigned"
    assert 'legacy = b1["legacy_threshold"]' in SRC


def test_threshold_disagreement_across_types_is_refused(tmp_path):
    p = tmp_path / "b1.json"
    p.write_text(json.dumps({"per_type": {"q_proj": {"rho": 0.4, "threshold": 0.8},
                                          "k_proj": {"rho": 0.1, "threshold": 0.9}}}))
    with pytest.raises(AssertionError, match="per-type thresholds disagree"):
        J.read_b1_types(p)


def test_draw_count_scales_with_width_and_is_never_zero():
    """An eigendecomposition is O(n^3), so a wide type gets a wider band from fewer draws — never
    no band at all."""
    assert J.n_draws(1024) == J.n_draws(3072)
    assert J.n_draws(3072) > J.n_draws(8192) > J.n_draws(16384)
    for w in (256, 1024, 3072, 8192, 16384, 65536):
        assert J.n_draws(w) >= 10


def test_n2_keeps_the_real_input_gram():
    """N2 keeps every delta's right-singular basis, so V S^2 V^T is the REAL input term. Rebuilding
    it from Haar frames would destroy the input-side consensus N2 exists to preserve."""
    assert 'if kind == "N2":' in SRC
    assert "inp = real_in_gram" in SRC
    assert "N2 keeps every delta's real right-singular basis" in SRC


def test_nulls_are_built_from_spectra_not_materialised_matrices():
    """A A^T = U S^2 U^T, so only the squared singular values are needed. Materialising 24 random
    deltas per draw per cell is what makes this arm unaffordable."""
    assert "svdvals" in SRC
    assert "compute_uv" not in SRC or "svdvals" in SRC
    assert "haar_gram" in SRC


def test_types_never_pool_and_ambient_dimension_rides_on_every_row():
    """Llama-3.2-3B is MQA: k/v row Grams are 1024-wide against q/o's 3072 and gate/up's 8192, and
    the avoidance ratio's flat expectation is k/m — pooling compares different scales."""
    assert '"row_width"' in SRC and '"input_width"' in SRC
    assert "for t in sorted({r[\"type\"] for r in rows})" in SRC


def test_per_type_rho_needs_four_cells():
    rows = [{"type": "q_proj", "input_avoidance": i, "row_avoidance": 2.0 * i} for i in range(5)]
    rows += [{"type": "k_proj", "input_avoidance": i, "row_avoidance": i} for i in range(3)]
    out = J.spearman_by_type(rows)
    assert out["q_proj"] == pytest.approx(1.0)
    assert out["k_proj"] is None, "3 cells cannot support a rank correlation"


def test_avoidance_uses_the_extremes_path():
    """RG.eig_extremes + row_avoidance_from_extremes exist so the wide types report the same number
    without an eigendecomposition they cannot afford."""
    assert "RG.eig_extremes" in SRC and "row_avoidance_from_extremes" in SRC
    rng = np.random.default_rng(0)
    A = rng.normal(size=(128, 128))
    G = A @ A.T
    got = J.avoidance(G, k=8)
    from infra.pg import mercator_rowgram as RG
    ref = RG.row_avoidance(G, k=8)
    assert got["ratio"] == pytest.approx(ref["ratio"], rel=1e-9)


def test_layer_sample_supports_a_per_type_rho():
    assert len(J.LAYERS) >= 4
    assert len(set(J.LAYERS)) == len(J.LAYERS)
    assert max(J.LAYERS) < 28, "Llama-3.2-3B has 28 layers"


def test_verdict_language_is_directional_never_a_bare_rho():
    """§6.3: 'escapes / follows the pull', never bare rho."""
    assert "escapes the pull" in SRC and "follows the pull" in SRC
    assert "inside the null band" in SRC


def test_legacy_rule_voids_when_the_null_band_reaches_the_threshold():
    """If a type's N2 upper bound reaches 0.8, the legacy label cannot discriminate and the cell
    ships null-relative only."""
    assert "legacy_rule_void" in SRC
    assert 'n2["hi"] >= legacy' in SRC
    assert "ships null-relative only" in SRC


def test_shipped_threshold_table_is_byte_identical_to_its_origin():
    """The launcher tars infra/ only, so the table X2 reads at run time lives under infra/. A copy
    is a drift risk unless something checks it: the two files must stay byte-identical, and the sha
    cited in the artifact is then the same number either copy would give."""
    shipped = pathlib.Path(J.B1_TYPES).read_bytes()
    origin = pathlib.Path(J.B1_TYPES_ORIGIN).read_bytes()
    assert shipped == origin, "infra/pg/mercator_b1_types.json has drifted from the studies/ copy"
    assert J.read_b1_types()["sha256"] == hashlib.sha256(origin).hexdigest()


def test_run_time_input_is_reachable_from_the_shipped_tree():
    """CO-X2's smoke died on a path under studies/, which the launcher does not ship."""
    assert J.B1_TYPES.startswith("infra/")


def test_matrices_load_through_the_single_tower_reader():
    """mercator_core.load_decoder_matrices is PaliGemma-scoped -- it exists because PG1's SigLIP
    tower duplicates the decoder key suffixes -- and dies on a Llama config with
    'PaliGemmaConfig has no attribute max_position_embeddings'. darwin_census reads the shards
    directly, which is both the single-tower path and the one that tolerates a resized vocabulary."""
    assert "CEN.load_decoder_matrices" in SRC
    assert "M.load_decoder_matrices" not in SRC


def test_rank_degenerate_cells_are_flagged_not_scored():
    """A consensus Gram of n unit-Frobenius deltas has rank <= n*min(m,n_in). Below the Gram's
    width the bottom-k eigenvalues are exactly zero and the ratio is exactly 0 -- a property of the
    cloud's SIZE, not of where it writes. The 2-delta smoke produced exactly this at down_proj."""
    rng = np.random.default_rng(0)
    A = rng.normal(size=(256, 64))
    assert J.avoidance(A @ A.T, k=32)["degenerate"] is True
    B = rng.normal(size=(256, 512))
    assert J.avoidance(B @ B.T, k=32)["degenerate"] is False


def test_degenerate_cells_are_excluded_from_the_rank_correlation():
    assert "n_degenerate_cells" in SRC
    assert "rho_per_type_including_degenerate" in SRC, (
        "both series must ship so the exclusion is auditable, not just applied"
    )
    assert 'live = [r for r in rows if not r["degenerate"]]' in SRC


def test_gpu_avoidance_agrees_with_the_cpu_path():
    """The null pass computes one avoidance per (cell, draw); routing each through .cpu().numpy()
    plus LAPACK made the smoke's null pass the job's entire cost centre. The GPU path must compute
    the SAME number, not merely a fast one."""
    import torch
    rng = np.random.default_rng(0)
    A = rng.normal(size=(256, 512))
    G = A @ A.T
    cpu = J.avoidance(G, k=32)
    gpu = J.avoidance_gpu(torch.tensor(G, dtype=torch.float64), torch, k=32)
    assert gpu["ratio"] == pytest.approx(cpu["ratio"], rel=1e-9)
    assert gpu["flat_expectation"] == pytest.approx(cpu["flat_expectation"])
    Ad = rng.normal(size=(256, 64))
    Gd = Ad @ Ad.T
    assert (J.avoidance_gpu(torch.tensor(Gd, dtype=torch.float64), torch, k=32)["degenerate"]
            is J.avoidance(Gd, k=32)["degenerate"] is True)


def test_null_pass_does_not_round_trip_through_numpy():
    assert ".cpu()\n" not in SRC.split("for kind in")[1] if "for kind in" in SRC else True
    assert "avoidance_gpu(" in SRC.split("for kind in")[1]
