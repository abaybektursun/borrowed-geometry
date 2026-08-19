"""MENDEL §9 dry-run gate — MN-1's JOB-level scoring path, on synthetic tensors.

The instrument's unit tests live in test_mendel_transport.py. This file exercises the code the job
actually calls — `_score_hop`, the A7 exclusion gate, the atlas rows it writes and the control
trinity it must satisfy — on ΔW matrices with planted answers, with no model, no HF and no S3.

A planted-effect run and a planted-null run both appear, because a scoring path that can only
produce one verdict is not a scoring path.
"""
import json

import numpy as np
import pytest

from infra.aws_pg.jobs import mendel_mn1_transport as J
from infra.pg import mendel_core as MC
from infra.pg import mendel_program as MP
from infra.pg import mendel_transport as MT

N, OUT_DIM, K = 512, 1024, 32


def _atlas(tmp_path, name="MN-1"):
    m = MP.arm(name)
    return MC.Atlas(tmp_path / name, arm=name, run_id="dry", wave=m["wave"], queue_item=m["item"])


def _bank_on(coords):
    U = np.zeros((N, K))
    for j, c in enumerate(list(coords)[:K]):
        U[c, j] = 1.0
    return U


def _quiet_dW(coords, seed, quiet=1e-3, out_dim=OUT_DIM):
    rng = np.random.default_rng(seed)
    D = rng.standard_normal((out_dim, N))
    D[:, list(coords)] *= quiet
    return D


def _synthetic_hop(shared, n_cells=12, seed=0, traffic_knows=0.0):
    """A hop where `shared` of the parent's sink address coincides with the coordinates the hop
    left alone, and `traffic_knows` of it is also where the traffic is loudest."""
    rng = np.random.default_rng(seed)
    deltas, banks, traffic = {}, {}, {}
    for i in range(n_cells):
        cell = ("q_proj", i)
        quiet = rng.choice(N, K, replace=False)
        n_shared = int(round(shared * K))
        rest = rng.choice(np.setdiff1d(np.arange(N), quiet), K - n_shared, replace=False)
        banks[cell] = _bank_on(np.concatenate([quiet[:n_shared], rest]))
        n_traffic = int(round(traffic_knows * K))
        t = np.zeros(N)
        t[quiet[:n_traffic]] = 10.0
        t[rng.choice(np.setdiff1d(np.arange(N), quiet), K - n_traffic, replace=False)] = 9.0
        traffic[cell] = t
        deltas[cell] = _quiet_dW(quiet, seed=1000 + i)
    return deltas, (lambda t_, L: banks[(t_, L)]), (lambda t_, L: traffic[(t_, L)])


# ---------------------------------------------------------------------------
# _score_hop
# ---------------------------------------------------------------------------
def test_score_hop_detects_transport_the_traffic_null_cannot_explain(tmp_path):
    at = _atlas(tmp_path)
    deltas, bank, traffic = _synthetic_hop(shared=0.75, traffic_knows=0.0, seed=1)
    r = J._score_hop(at, "h", deltas, bank, traffic, K, 1337, "m", "sha")
    at.close()
    assert r["n_excluded"] == 0 and r["n_kept"] == 12
    assert not r["void_instrument"]
    assert r["clears_zero"] and r["delta_mean"] > 0.3
    assert r["shuffle_p_value"] < 0.05


def test_score_hop_reports_no_effect_when_the_sink_is_only_traffic(tmp_path):
    """H_inert: the parent's sink address IS the traffic address, so both predictors are equally
    right and delta is ~0. The path must reach 'does not clear zero' — this is the branch the arm
    exists to be able to report."""
    at = _atlas(tmp_path)
    deltas, bank, traffic = _synthetic_hop(shared=0.75, traffic_knows=0.75, seed=2)
    r = J._score_hop(at, "h", deltas, bank, traffic, K, 1337, "m", "sha")
    at.close()
    assert not r["clears_zero"], r
    assert abs(r["delta_mean"]) < 0.05


def test_score_hop_can_go_negative_when_traffic_beats_the_parent_sink(tmp_path):
    at = _atlas(tmp_path)
    deltas, bank, traffic = _synthetic_hop(shared=0.0, traffic_knows=1.0, seed=3)
    r = J._score_hop(at, "h", deltas, bank, traffic, K, 1337, "m", "sha")
    at.close()
    assert r["delta_mean"] < 0 and not r["clears_zero"]


# ---------------------------------------------------------------------------
# The A7 exclusion gate
# ---------------------------------------------------------------------------
def test_unstable_cells_are_excluded_and_counted_not_silently_dropped(tmp_path):
    """A cell whose ΔW carries no column structure has an address that does not survive a row
    split. It must be counted in n_excluded — dropping it silently would manufacture TRAFFIC-ONLY,
    since an unstable cell contributes a near-chance observed overlap.

    The gate's bar is "beat the MAX of N_HAAR random addresses", so a structureless cell slips
    through at ~1/(N_HAAR+1). That is a rate, not a guarantee, and asserting an exact count would
    make this test a coin flip — so the rate is what is asserted, over enough cells to see it."""
    at = _atlas(tmp_path)
    n_noise, n_cells = 16, 40                         # noise stays a MINORITY, so the hop is not VOID
    deltas, bank, traffic = _synthetic_hop(shared=0.75, traffic_knows=0.0, seed=4,
                                           n_cells=n_cells)
    rng = np.random.default_rng(9)
    for i in range(n_noise):
        deltas[("q_proj", i)] = rng.standard_normal((OUT_DIM, N))
    r = J._score_hop(at, "h", deltas, bank, traffic, K, 1337, "m", "sha")
    at.close()
    assert r["n_cells"] == n_cells and r["n_kept"] + r["n_excluded"] == n_cells
    assert r["n_excluded"] >= n_noise - 2, r          # ~1/(N_HAAR+1) escape, N_HAAR = 64
    assert not r["void_instrument"]


def test_the_A7_gate_keeps_every_structured_cell(tmp_path):
    """The other half of the gate's contract: it must not eat real cells. A gate that excluded
    structured cells would shrink every hop toward VOID-INSTRUMENT and look like caution."""
    at = _atlas(tmp_path)
    deltas, bank, traffic = _synthetic_hop(shared=0.75, traffic_knows=0.0, seed=13, n_cells=24)
    r = J._score_hop(at, "h", deltas, bank, traffic, K, 1337, "m", "sha")
    at.close()
    assert r["n_excluded"] == 0 and r["n_kept"] == 24


def test_a_hop_that_loses_more_than_half_its_cells_is_void_instrument(tmp_path):
    at = _atlas(tmp_path)
    deltas, bank, traffic = _synthetic_hop(shared=0.75, seed=5, n_cells=12)
    rng = np.random.default_rng(10)
    for i in range(10):
        deltas[("q_proj", i)] = rng.standard_normal((OUT_DIM, N))
    r = J._score_hop(at, "h", deltas, bank, traffic, K, 1337, "m", "sha")
    at.close()
    assert r["void_instrument"] and r["clears_zero"] is False
    assert "VOID-INSTRUMENT" in r["reason"]


def test_excluded_cells_still_get_their_atlas_rows(tmp_path):
    """An excluded cell is a RESULT. Its rows must be in the atlas carrying excluded=True, so an
    auditor can see what was dropped and why without rerunning the arm."""
    at = _atlas(tmp_path)
    deltas, bank, traffic = _synthetic_hop(shared=0.75, seed=6, n_cells=4)
    deltas[("q_proj", 0)] = np.random.default_rng(11).standard_normal((OUT_DIM, N))
    J._score_hop(at, "h", deltas, bank, traffic, K, 1337, "m", "sha")
    at.close()
    rows = [json.loads(x) for x in (tmp_path / "MN-1" / "atlas.jsonl").read_text().splitlines()]
    excluded = [r for r in rows if json.loads(r["flags"]).get("excluded") is True]
    assert {r["layer"] for r in excluded} == {0}
    assert any(r["statistic"] == "transport_stability_self_jaccard" for r in excluded)


# ---------------------------------------------------------------------------
# §5's control trinity, as the job assembles it
# ---------------------------------------------------------------------------
def test_the_job_writes_all_three_controls_under_one_statistic(tmp_path):
    at = _atlas(tmp_path)
    deltas, bank, traffic = _synthetic_hop(shared=0.5, seed=7, n_cells=6)
    J._score_hop(at, "h", deltas, bank, traffic, K, 1337, "m", "sha")
    assert at.check_control_trinity(["transport_jaccard"])["transport_jaccard"] == \
        sorted(MC.CONTROL_IDS)
    at.close()


def test_a_void_hop_does_not_silently_satisfy_the_trinity(tmp_path):
    """A hop that exits early on VOID-INSTRUMENT never writes its shuffle row, so the trinity check
    must FAIL rather than pass on a partial table. The job reads that as a real signal."""
    at = _atlas(tmp_path)
    deltas, bank, traffic = _synthetic_hop(shared=0.75, seed=8, n_cells=4)
    rng = np.random.default_rng(12)
    for i in range(4):
        deltas[("q_proj", i)] = rng.standard_normal((OUT_DIM, N))
    J._score_hop(at, "h", deltas, bank, traffic, K, 1337, "m", "sha")
    with pytest.raises(AssertionError, match="control trinity incomplete"):
        at.check_control_trinity(["transport_jaccard"])
    at.close()


# ---------------------------------------------------------------------------
# The frozen rule over hops
# ---------------------------------------------------------------------------
def test_two_planted_hops_reach_inherited_and_two_inert_hops_reach_traffic_only(tmp_path):
    at = _atlas(tmp_path)
    got = {}
    for name, shared, knows in (("a", 0.75, 0.0), ("b", 0.75, 0.0)):
        d, bank, traffic = _synthetic_hop(shared=shared, traffic_knows=knows, seed=hash(name) % 99)
        got[name] = J._score_hop(at, name, d, bank, traffic, K, 1337, "m", "sha")
    assert MT.mn1_verdict(got)["verdict"] == "INHERITED-BEYOND-TRAFFIC"

    inert = {}
    for name in ("c", "d"):
        d, bank, traffic = _synthetic_hop(shared=0.75, traffic_knows=0.75, seed=hash(name) % 99)
        inert[name] = J._score_hop(at, name, d, bank, traffic, K, 1337, "m", "sha")
    assert MT.mn1_verdict(inert)["verdict"] == "TRAFFIC-ONLY"
    at.close()


# ---------------------------------------------------------------------------
# The gemma-2b traffic reader
# ---------------------------------------------------------------------------
def test_gemma2b_traffic_reads_summed_squares_and_preserves_the_ranking():
    v = np.array([1.0, 100.0, 9.0, 0.0])
    npz = {"L03_q_proj_in_sum_sq": v}
    got = J._gemma2b_traffic(npz, "q_proj", 3)
    assert np.allclose(got, [1.0, 10.0, 3.0, 0.0])
    assert MT.score_address(got, 2) == MT.score_address(v, 2)     # sqrt cannot move the top-k


def test_gemma2b_traffic_fails_loud_on_a_missing_layer():
    with pytest.raises(AssertionError, match="absent from the g2b actstats bank"):
        J._gemma2b_traffic({"L00_q_proj_in_sum_sq": np.ones(4)}, "q_proj", 7)


def test_gemma2b_traffic_refuses_an_all_zero_profile():
    with pytest.raises(AssertionError, match="not a positive energy profile"):
        J._gemma2b_traffic({"L00_q_proj_in_sum_sq": np.zeros(4)}, "q_proj", 0)
