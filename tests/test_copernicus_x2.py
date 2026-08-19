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


def test_stage_split_exists_and_names_one_file_per_cell():
    """Streaming 24 Llama checkpoints is download-bound (measured 1.4-17 MB/s from the Hub) while
    the null pass is GPU-bound and short. Run as one job on a GPU box the L40S idles for most of a
    day, so the two halves run on different machines. One file per cell because the stream stage
    saves after every checkpoint and a single 7 GB blob would be rewritten whole each time."""
    keys = [("q_proj", 0), ("gate_proj", 13)]
    paths = J.stage_paths(keys)
    assert paths[("q_proj", 0)] == "gram__q_proj__L0.npz"
    assert len(set(paths.values())) == len(keys)
    assert '"--stage"' in SRC and '"--stage-s3"' in SRC
    assert 'choices=("all", "stream", "score")' in SRC


def test_stream_stage_does_not_require_cuda():
    """The whole point of the split is that the download-bound half runs on a cheap CPU box."""
    assert "need_gpu = a.stage in (\"all\", \"score\")" in SRC
    assert "assert not need_gpu or torch.cuda.is_available()" in SRC


def test_score_stage_refuses_a_stage_from_another_cloud_or_an_unfinished_one():
    """A handover through S3 is a place for two runs to be silently crossed. The stage carries the
    manifest hash it was built from and the number of deltas it actually streamed."""
    assert 'meta["manifest_sha256"] == man["sha256"]' in SRC
    assert "stage was built from a different cloud" in SRC
    assert "the stream stage did not finish" in SRC


def test_stage_handover_preserves_the_estimand():
    """The Grams handed over must be the same tensors the single-box path would have held."""
    assert 'gin=gram_in[k].cpu().numpy()' in SRC and 'grow=gram_row[k].cpu().numpy()' in SRC
    assert "spectra=np.stack(" in SRC


def test_a_zero_delta_drops_the_cell_not_the_run():
    """A community fine-tune can leave a matrix bit-identical to the base --
    DevQuasar/llama3.2_3b_chat_brainstorm-v3.3.2 has an untouched down_proj at layer 0 -- and the
    PG1 path this loop was adapted from never sees that, because all 24 official PaliGemma
    fine-tunes move every matrix. Such a delta has no direction and is not unit-Frobenius
    normalisable, so it leaves THAT CELL only."""
    assert "if f2 <= 0.0:" in SRC
    assert "zero_deltas.append(" in SRC
    assert 'assert f2 > 0' not in SRC, "the fail-loud guard must not come back"


def test_n_terms_is_counted_per_cell():
    """With per-cell drops a single global count would normalise some Grams by a divisor larger
    than the number of deltas that actually wrote them."""
    assert "n_terms = {k: 0 for k in keys}" in SRC
    assert "n_terms[k] += 1" in SRC
    assert "n_terms_per_cell" in SRC
    assert "nt = n_terms[k]" in SRC


def test_zero_deltas_are_recorded_rather_than_swallowed():
    """'How many of the 24 actually wrote here' is a fact about the cloud, not an exception."""
    assert '"zero_deltas": zero_deltas' in SRC
    assert 'rep["zero_deltas"] = zero_deltas' in SRC


def test_score_stage_checks_the_term_count_against_the_spectra_it_carries():
    assert "stage says {n_terms[k]} terms but carries {len(spectra[k])} spectra" in SRC


def test_a_degenerate_null_band_voids_the_cell():
    """rho is a Spearman over one point per LAYER, and the avoidance ratio is fixed almost entirely
    by the SPECTRUM, which every null draw holds constant. In the 2026-08-18 run 5 of 7 types had
    all 50 N2 draws return the identical rho — a 2.5-97.5 band of ZERO width, against which a single
    rank swap flips the verdict. That is not a test."""
    assert 'if band_width <= 0.0 or n2.get("n_distinct", 0) < 3:' in SRC
    assert '"n_distinct": len(set(round(x, 9) for x in per_draw))' in SRC
    assert "more draws cannot widen it, only more layers can" in SRC or \
           "only more layers can" in SRC


def test_band_width_and_distinct_count_ride_on_every_verdict_row():
    """A band with no width must be visible in the row, not only in the branch that consumed it."""
    assert '"n2_band_width": band_width' in SRC
    assert '"n2_distinct_values": n2.get("n_distinct")' in SRC


def test_arm_level_summary_says_whether_anything_was_adjudicated():
    """If every type voids, the arm measured rho and adjudicated nothing — and must say so rather
    than shipping seven directional-sounding tokens."""
    assert "adjudication_summary" in SRC
    assert "arm_adjudicable" in SRC
    assert "the arm has measured rho but adjudicated nothing" in SRC


def test_score_stage_never_pins_every_gram_to_the_device():
    """The invariant this has always been about: at 28 layers x 7 types the Grams are ~65 GB in
    fp64, past an L40S's 48 GB. Pinning them all to the device was the first failure; loading them
    all into host RAM was the second (OOM on a 32 GB g6e.xlarge). Only the SPECTRA and term counts
    are resident now."""
    load = SRC.split("if a.stage == \"score\":")[1].split("return _score")[0]
    assert "device=dev" not in load, "the score stage must not pin every Gram to the device"
    assert "_CellGrams(_gram" in load, "Grams must be read on demand, not held"
    assert 'spectra[k] = [torch.tensor(r, dtype=torch.float32) for r in z["spectra"]]' in load


def test_n2_real_input_grams_live_for_one_type_at_a_time():
    """N2 keeps each cell's REAL input Gram, so it must be resident across that type's draws -- but
    only for the type being drawn, and freed before the next one."""
    assert "real_in.get(k)" in SRC and "real_in.clear()" in SRC
    assert 'if kind == "N2" else {})' in SRC


def test_layers_are_overridable_because_the_default_is_what_voided_the_arm():
    """The 7-layer default gives a 7-point Spearman whose null band is degenerate. The fix is more
    POINTS, so the layer set has to be a flag rather than a constant."""
    assert '"--layers"' in SRC
    assert 'layers = [int(x) for x in a.layers.split(",") if x.strip()] or list(LAYERS)' in SRC
    assert "duplicate layers" in SRC


def test_arm_level_verdict_is_about_coverage_never_an_average_of_types():
    """§6.3 forbids pooling types, so the arm-level token states how many types were adjudicable
    rather than averaging seven per-type answers into one."""
    assert 'rep["verdict"] = ("VOID-INSTRUMENT" if n_void == len(verdicts)' in SRC
    assert '"PARTIAL-COVERAGE"' in SRC and '"ADJUDICATED"' in SRC
    assert "types are never pooled" in SRC


def test_grams_are_read_lazily_so_memory_does_not_scale_with_layers():
    """Holding every Gram resident is ~65 GB in fp64 at 28 layers x 7 types -- past an L40S's
    48 GB VRAM and past a g6e.xlarge's 32 GB of host RAM. The first 28-layer score died OOM in six
    minutes doing exactly that."""
    assert "class _CellGrams" in SRC
    assert "gram_in = _CellGrams(_gram" in SRC and "gram_row = _CellGrams(_gram" in SRC


def test_n2_input_grams_are_hoisted_out_of_the_draw_loop():
    """N2 reuses each cell's real input Gram on every draw; reading it per draw under the lazy
    loader would be ~1400 reads of up to 537 MB per type."""
    assert "real_in = ({k: (gram_in[k] / n_terms[k]).to(torch.float32).to(dev) for k in tk}" in SRC
    assert "real_in.get(k)" in SRC
    assert "real_in.clear()" in SRC


def test_null_loop_takes_shapes_from_the_cell_rows_not_from_a_disk_read():
    assert 'dims = {(r["type"], r["layer"]): (r["row_width"], r["input_width"]) for r in rows}' in SRC
    assert "m_row, n_in = dims[k]" in SRC
