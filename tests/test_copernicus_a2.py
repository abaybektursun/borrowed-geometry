"""§14.2 dry-run gate for the CO-A2 job's NEW pure code — weight-free, no GPU.

    python3 -m pytest tests/test_copernicus_a2.py -q
"""
import json

import numpy as np
import pytest

from infra.aws_pg.jobs import copernicus_a2 as J
from infra.aws_pg.jobs import copernicus_a1_banks as B


# ---------------------------------------------------------------------------
# arm parsing — the ordering constraint is load-bearing for the blind
# ---------------------------------------------------------------------------
def test_parse_arms_orders_and_validates():
    arms = J.parse_arms("unrotated,hadamard,lr:5e-6,noise:1e-3")
    assert [x["kind"] for x in arms] == ["unrotated", "hadamard", "lr", "noise"]
    assert arms[2]["value"] == pytest.approx(5e-6)
    with pytest.raises(AssertionError, match="unrotated reference must run first"):
        J.parse_arms("hadamard,unrotated")          # would score ladders with no frozen band
    with pytest.raises(AssertionError, match="nothing to adjudicate"):
        J.parse_arms("unrotated,lr:1e-5")
    with pytest.raises(AssertionError, match="unknown ladder"):
        J.parse_arms("unrotated,hadamard,wd:0.1")   # wd is EXCLUDED by design (§2.2)


# ---------------------------------------------------------------------------
# v̂ statistics — planted structure vs a null
# ---------------------------------------------------------------------------
def _bank(n, k, coords):
    Q = np.zeros((n, k))
    for c, j in enumerate(coords):
        Q[j, c] = 1.0
    return Q


def test_vhat_dispersion_is_elementwise_not_column_summed():
    """M-D18: summing columns first hides the dispersion the gate is asking about. A bank whose
    ELEMENTS vary wildly but whose column sums are equal must still read as dispersed."""
    n, m = 8, 6
    v = np.ones((m, n))
    v[:, 0] = np.array([6.0, 0.0, 6.0, 0.0, 6.0, 0.0])     # same column sum as a flat column
    v[:, 1] = np.full(m, 3.0)
    assert v[:, 0].sum() == pytest.approx(v[:, 1].sum())
    U = {0: {"core32": _bank(n, 1, [0])}}
    Uflat = {0: {"core32": _bank(n, 1, [1])}}
    d_var = J.vhat_statistics({0: v}, U)["dispersion"][0]["core32"]
    d_flat = J.vhat_statistics({0: v}, Uflat)["dispersion"][0]["core32"]
    assert d_var > 0.5 and d_flat == pytest.approx(0.0)


def test_vhat_spearman_detects_a_reordered_denominator():
    """The statistic that must break under rotation: a denominator that ranks coordinates
    differently scores low, an identical one scores 1."""
    n, m = 32, 4
    rng = np.random.default_rng(0)
    v = rng.uniform(0.5, 1.5, (m, n))
    ref = {0: v.sum(axis=0)}
    U = {0: {"core32": _bank(n, 4, [0, 1, 2, 3])}}
    same = J.vhat_statistics({0: v}, U, ref_cols=ref)["spearman"][0]
    assert same == pytest.approx(1.0)
    shuffled = v[:, rng.permutation(n)]
    assert J.vhat_statistics({0: shuffled}, U, ref_cols=ref)["spearman"][0] < 0.9


def test_vhat_leverage_share_is_bounded_and_tracks_the_bank():
    n, m = 16, 3
    v = np.ones((m, n))
    v[:, :4] *= 10.0                                    # energy concentrated on coords 0..3
    U_hit = {0: {"core32": _bank(n, 4, [0, 1, 2, 3])}}
    U_miss = {0: {"core32": _bank(n, 4, [8, 9, 10, 11])}}
    hit = J.vhat_statistics({0: v}, U_hit)["leverage_share"][0]["core32"]
    miss = J.vhat_statistics({0: v}, U_miss)["leverage_share"][0]["core32"]
    assert 0.0 <= miss < hit <= 1.0


# ---------------------------------------------------------------------------
# the frozen delta manifest
# ---------------------------------------------------------------------------
def test_delta_manifest_is_24_pinned_repos_and_hash_enforced():
    m = json.loads(B.MANIFEST.read_text())
    loaded = B.load_manifest(B.MANIFEST, m["sha256"])
    assert loaded["n_ft"] == 24 and len(set(loaded["repos"])) == 24
    assert all(len(s) == 40 for s in loaded["shas"].values())     # real git shas, not tags
    assert loaded["base_repo"] == "google/paligemma-3b-pt-224"
    with pytest.raises(AssertionError, match="delta cloud moved"):
        B.load_manifest(B.MANIFEST, "0" * 64)


def test_delta_manifest_detects_a_tampered_roster(tmp_path):
    m = json.loads(B.MANIFEST.read_text())
    m["repos"] = m["repos"][:-1]
    p = tmp_path / "man.json"
    p.write_text(json.dumps(m))
    with pytest.raises(AssertionError, match="self-hash mismatch"):
        B.load_manifest(p, m["sha256"])


# ---------------------------------------------------------------------------
# v0.8 §A2 — calibration mode
# ---------------------------------------------------------------------------
def test_calibration_mode_guards_exist_in_source():
    """A calibration sweep runs 1 seed and must write NO thresholds — one seed cannot form a band,
    and a calibration artifact must not be mistakable for a scored one. Asserted against the
    source because the guards sit inside a GPU main() that a dry-run cannot execute."""
    import pathlib
    s = pathlib.Path("infra/aws_pg/jobs/copernicus_a2.py").read_text()
    assert '"--calibration"' in s
    assert "calibration needs at least one seed" in s
    assert 'kind == "unrotated" and not a.calibration' in s, (
        "the thresholds write must be suppressed under --calibration")


def test_noise_ladder_extrapolation_target_is_above_the_v07_points():
    """The v0.7 noise arms are FLAT in ppl (19.475-19.565 over a 10x magnitude range) against a
    hadamard target of 20.639, so the calibration must probe well ABOVE 1e-2 — extrapolating
    within the old range would spend the sweep where nothing happens."""
    v07 = {1e-3: 19.548, 3e-3: 19.565, 1e-2: 19.475}
    target = 20.639
    assert max(v07.values()) < target
    span = max(v07.values()) - min(v07.values())
    assert span < 0.1, "if this ever shows a real trend, re-derive the sweep from it"
    sweep = [3e-2, 1e-1, 3e-1, 1.0]
    assert len(sweep) <= 4 and min(sweep) > max(v07)
