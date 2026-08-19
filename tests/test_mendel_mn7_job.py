"""MENDEL §9 dry-run gate — MN-7's span machinery, with no GPU and no network.

The arm's whole content is that an instrument can tell an in-span update from an out-of-span one.
If it cannot separate a SIMULATED SGD update from a simulated Adam one on a synthetic layer, the
GPU run cannot mean anything, so that separation is checked here before any instance is launched.
"""
import numpy as np
import pytest

from infra.aws_pg.jobs import mendel_mn7_span as J


def _basis(d, seed=0):
    """A synthetic activation eigenbasis with a decaying spectrum, descending."""
    rng = np.random.default_rng(seed)
    V = np.linalg.qr(rng.standard_normal((d, d)))[0]
    ev = np.exp(-np.arange(d) / 8.0)
    return V, ev, rng


def _sgd_delta(V, ev, rng, out_dim, n_steps):
    """dW = sum_t delta_t a_t^T with activations drawn from the spectrum — SGD's exact form."""
    d = V.shape[0]
    A = (rng.standard_normal((n_steps, d)) * np.sqrt(ev)) @ V.T
    G = rng.standard_normal((n_steps, out_dim))
    return G.T @ A


def test_a_delta_built_inside_the_span_reads_as_fully_in_span():
    V, ev, rng = _basis(64)
    r = 8
    dW = rng.standard_normal((16, r)) @ V[:, :r].T
    row = J.span_row(dW, V, r, seed=1)
    assert row["in_span"] > 1 - 1e-9 and row["out_of_span"] < 1e-6
    assert row["below_random_band"]


def test_a_delta_orthogonal_to_the_span_reads_as_fully_out():
    V, ev, rng = _basis(64)
    r = 8
    dW = rng.standard_normal((16, 64 - r)) @ V[:, r:].T
    row = J.span_row(dW, V, r, seed=1)
    assert row["in_span"] < 1e-9 and row["out_of_span"] > 1 - 1e-9
    assert not row["below_random_band"]


def test_the_matched_random_band_sits_at_the_analytic_value():
    """The null is sqrt(r/d), not zero. A band that did not land there would mean the arm is
    scoring against the wrong chance level."""
    V, ev, rng = _basis(256, 3)
    dW = rng.standard_normal((32, 256))
    for r in (8, 32, 128):
        row = J.span_row(dW, V, r, seed=r)
        assert abs(row["random_in_span_mean"] - np.sqrt(r / 256)) < 0.02, row


def test_the_instrument_SEPARATES_a_simulated_sgd_delta_from_a_simulated_adam_one():
    """THE RESOLUTION GATE. SGD's update is a sum of outer products with the activations, so it
    inherits their spectrum and concentrates in the top eigendirections. Adam's coordinate-wise
    m/sqrt(v) normalisation flattens that, which is exactly what should push it out of the span.
    Simulated here from the two update FORMS, with no appeal to the real run."""
    d, out_dim, r = 256, 32, 32
    V, ev, rng = _basis(d, 5)
    sgd = _sgd_delta(V, ev, rng, out_dim, 200)
    grads = [_sgd_delta(V, ev, rng, out_dim, 1) for _ in range(200)]
    m = np.mean(grads, axis=0)
    v = np.mean([g ** 2 for g in grads], axis=0)
    adam = m / (np.sqrt(v) + 1e-8)                 # the normalisation, which is the whole point
    s = J.span_row(sgd, V, r, seed=1)
    a = J.span_row(adam, V, r, seed=1)
    assert s["out_of_span"] < a["out_of_span"], (s["out_of_span"], a["out_of_span"])
    # BOTH sit below the random band, and that is the correct expectation rather than a weak
    # result: the program's own banked figure puts Adam ~36% outside, while a random update of
    # this rank is sqrt(1 - r/d) = 87% outside. Adam leaves the span PARTIALLY. An earlier version
    # of this test asserted Adam should read as random, which asserted something neither the
    # mechanism nor the banked number claims — the content of the arm is the ORDERING.
    assert s["below_random_band"] and a["below_random_band"]
    assert a["out_of_span"] < a["random_out_of_span_lo"]


def test_the_mutant_it_must_reject_an_sgd_delta_whose_activations_are_isotropic():
    """The MUTANT. If the activations carry no spectrum, SGD's update inherits no concentration
    and must NOT read as in-span — a gate that passes this one is measuring the outer-product form
    rather than the alignment, and would call any optimizer clean."""
    d, r = 256, 32
    V, _, rng = _basis(d, 7)
    flat = _sgd_delta(V, np.ones(d), rng, 32, 200)
    row = J.span_row(flat, V, r, seed=1)
    assert not row["below_random_band"], row
    assert abs(row["in_span"] - np.sqrt(r / d)) < 0.05, row


def test_out_of_span_is_the_pythagorean_complement_of_in_span():
    V, ev, rng = _basis(64, 9)
    row = J.span_row(rng.standard_normal((8, 64)), V, 16, seed=2)
    assert abs(row["in_span"] ** 2 + row["out_of_span"] ** 2 - 1.0) < 1e-12


def test_only_the_attention_projections_are_trained_and_the_scope_is_stated():
    src = __import__("pathlib").Path(J.__file__).read_text()
    assert J.TRAINABLE == ("q_proj", "k_proj", "v_proj", "o_proj")
    assert "gate/up/down_proj are frozen" in src or "scope_note" in src
    assert J.R_PRIMARY in J.R_LADDER


def test_both_training_jobs_go_online_before_touching_the_hub():
    """run_job.sh exports HF_HUB_OFFLINE=1. Any job that resolves a model sha through HfApi or
    pulls a dataset must call hf_online_setup FIRST, or it dies before its first step. Pinned for
    both training jobs because the failure costs a full weights sync to discover."""
    import pathlib
    from infra.aws_pg.jobs import mendel_mn16b_horizon as M16
    for mod in (J, M16):
        src = pathlib.Path(mod.__file__).read_text()
        assert "hf_online_setup()" in src, mod.__name__
        # anchored on the IMPORT, which appears exactly once — matching "HfApi()" would also
        # match the comment above the shim explaining why the shim is there
        assert src.count("from huggingface_hub import HfApi") == 1
        assert src.index("hf_online_setup()") < src.index("from huggingface_hub import HfApi"), (
            f"{mod.__name__} touches the hub before going online")


def test_mn7s_control_assignment_satisfies_the_section_5_trinity(tmp_path):
    """Replays exactly the control_ids MN-7 registers and runs the real §5 check.

    This job filed BOTH optimizers as `treatment`, leaving no structured member, and
    check_control_trinity would have asserted at the very end — after 400 training steps and a
    48 GB weight sync. Adam IS the structured control: a real optimizer on identical data for
    identical steps, which is what §5 means by structured, as opposed to a random subspace."""
    from infra.pg import mendel_core as MC
    at = MC.Atlas(tmp_path, arm="MN-7", run_id="t", wave="W1", queue_item="15b")
    for o in ("sgd", "adam"):
        at.add("out_of_span_fraction", value=0.4, layer=0, type="q_proj", bank_id=o,
               control_id=MC.TREATMENT if o == "sgd" else MC.STRUCTURED)
        at.add("out_of_span_fraction", value=0.9, layer=0, type="q_proj", bank_id=o,
               control_id=MC.HAAR)
    at.add_ci("out_of_span_fraction", [0.5, 0.6], bank_id="sgd", control_id=MC.SHUFFLE, seed=1)
    report = at.check_control_trinity(["out_of_span_fraction"])
    assert set(report["out_of_span_fraction"]) >= {"treatment", "structured", "haar", "shuffle"}


def test_filing_both_optimizers_as_treatment_would_FAIL_the_trinity(tmp_path):
    """The mutant: the exact mistake this job shipped with must still be rejected."""
    from infra.pg import mendel_core as MC
    at = MC.Atlas(tmp_path, arm="MN-7", run_id="t", wave="W1", queue_item="15b")
    for o in ("sgd", "adam"):
        at.add("out_of_span_fraction", value=0.4, layer=0, type="q_proj", bank_id=o,
               control_id=MC.TREATMENT)
    at.add("out_of_span_fraction", value=0.9, layer=0, type="q_proj", bank_id="sgd",
           control_id=MC.HAAR)
    at.add_ci("out_of_span_fraction", [0.5], bank_id="sgd", control_id=MC.SHUFFLE, seed=1)
    with pytest.raises(AssertionError, match="structured"):
        at.check_control_trinity(["out_of_span_fraction"])
