"""§14.2 dry-run gate for `infra/pg/copernicus_core.py` — weight-free, tiny tensors.

Every routine that a COPERNICUS verdict reads is exercised here with a PLANTED effect and a
matched NULL, because a test that only checks "it returns a number" cannot fail in the way the
science can. Run before any GPU job:

    .pgvenv/bin/python -m pytest tests/test_copernicus_core.py -q
"""
import json
import math
import pathlib

import numpy as np
import pytest

from infra.pg import copernicus_core as C


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _pw(nlls, ntok=100):
    """A per-window table [nll_sum, n_tok] with a fixed token count per window."""
    return np.stack([np.asarray(nlls, dtype=np.float64) * ntok,
                     np.full(len(nlls), ntok, dtype=np.float64)], axis=1)


def _haar(n, k, seed):
    Q, _ = np.linalg.qr(np.random.default_rng(seed).standard_normal((n, k)))
    return Q[:, :k]


# ---------------------------------------------------------------------------
# ΔNLL scale + paired bootstrap
# ---------------------------------------------------------------------------
def test_log_ppl_is_token_weighted():
    pw = np.array([[10.0, 10.0], [30.0, 20.0]])          # 40 nats over 30 tokens
    assert C.log_ppl(pw) == pytest.approx(40.0 / 30.0)
    assert C.ppl(pw) == pytest.approx(math.exp(40.0 / 30.0))


def test_delta_nll_telescopes():
    """ΔNLL(a) − ΔNLL(b) must equal log ppl(a) − log ppl(b): the clean arm cancels EXACTLY.
    This identity is why one routine serves both A1 quantities; if it drifts, every §6.1
    contrast silently acquires the clean arm's noise."""
    rng = np.random.default_rng(0)
    clean = _pw(rng.uniform(2.0, 4.0, 40))
    a = _pw(rng.uniform(3.0, 5.0, 40))
    b = _pw(rng.uniform(2.5, 4.5, 40))
    d_a = C.paired_log_ratio_ci(a, clean, n_boot=200)["point"]
    d_b = C.paired_log_ratio_ci(b, clean, n_boot=200)["point"]
    direct = C.paired_log_ratio_ci(a, b, n_boot=200)["point"]
    assert direct == pytest.approx(d_a - d_b, abs=1e-12)


def test_paired_ci_planted_effect_and_null():
    """PLANTED: a uniformly worse arm separates. NULL: the same arm against itself does not."""
    rng = np.random.default_rng(1)
    base = rng.uniform(2.0, 4.0, 60)
    worse = _pw(base + 0.5)                      # +0.5 nats/token everywhere
    same = _pw(base)
    planted = C.paired_log_ratio_ci(worse, same, n_boot=500)
    assert planted["lo"] > 0 and planted["point"] == pytest.approx(0.5, abs=1e-9)
    null = C.paired_log_ratio_ci(same, same, n_boot=500)
    assert null["point"] == 0.0 and null["lo"] == 0.0 and null["hi"] == 0.0


def test_paired_ci_refuses_unpaired_arms():
    a = _pw([1.0, 2.0], ntok=100)
    b = _pw([1.0, 2.0], ntok=101)                # different token counts => pairing is fiction
    with pytest.raises(AssertionError, match="token counts"):
        C.paired_log_ratio_ci(a, b)


def test_paired_ci_refuses_ragged_shapes():
    with pytest.raises(AssertionError):
        C.paired_log_ratio_ci(_pw([1.0, 2.0]), _pw([1.0, 2.0, 3.0]))


# ---------------------------------------------------------------------------
# bands, margins, separation rules
# ---------------------------------------------------------------------------
def test_band_needs_draws_and_reports_width():
    b = C.band([0.10, 0.11, 0.12, 0.13, 0.20])
    assert b["width"] == pytest.approx(b["hi"] - b["lo"])
    assert b["n_draws"] == 5 and "quantile" in b["construction"]
    with pytest.raises(AssertionError, match=">=3 draws"):
        C.band([0.1, 0.2])


def test_margins_take_the_larger_scale():
    """The proportional scale must dominate when w_rand is tiny — the anchor's w_rand sits ~230x
    below the effect scale, which is exactly what made EXTREMES unfireable on the null floor."""
    m = C.margins(w_rand=0.0045, dnll_core_D=1.054)
    assert m["m_sup"] == pytest.approx(0.1054)          # 0.10 * core, not w_rand
    assert m["m_eq"] == pytest.approx(0.2635)
    # and the floor must win when the null band is wide
    m2 = C.margins(w_rand=0.9, dnll_core_D=1.0)
    assert m2["m_sup"] == pytest.approx(0.9) and m2["m_eq"] == pytest.approx(1.8)


def test_margins_refuse_nonpositive_scale():
    with pytest.raises(AssertionError):
        C.margins(w_rand=0.01, dnll_core_D=0.0)


def test_ci_separated_and_tost():
    ci = {"lo": 0.05, "hi": 0.30, "lo_one_sided": 0.08, "hi_one_sided": 0.28}
    assert C.ci_separated(ci, margin=0.05) is True
    assert C.ci_separated(ci, margin=0.10) is False
    assert C.tost_within({"lo": -0.1, "hi": 0.1}, m_eq=0.25) is True
    assert C.tost_within({"lo": -0.3, "hi": 0.1}, m_eq=0.25) is False


def test_bh_adjust_monotone_and_bounded():
    p = [0.001, 0.01, 0.04, 0.5, 0.9]
    adj = C.bh_adjust(p)
    assert np.all(np.diff(adj[np.argsort(p)]) >= -1e-12)      # monotone in rank
    assert np.all(adj <= 1.0) and np.all(adj >= np.asarray(p) - 1e-12)


# ---------------------------------------------------------------------------
# banks
# ---------------------------------------------------------------------------
def test_nested_random_subspaces_are_nested_and_orthonormal():
    """The property the anchor's `_random_subspace` does NOT have: the k=8 null must be the first
    8 columns of the k=128 null, so a nested treatment meets a nested null."""
    Q = C.nested_random_subspaces(64, 16, seed=7)
    C.orthonormal_or_die(Q, "nested draw")
    assert np.allclose(C.nested_random_subspaces(64, 16, seed=7)[:, :4], Q[:, :4])
    # the anchor's construction, for contrast: an independent QR per k is NOT nested
    def anchor_style(n, k, seed):
        rng = np.random.default_rng(seed)
        A, _ = np.linalg.qr(rng.standard_normal((n, k)))
        return A[:, :k]
    assert not np.allclose(anchor_style(64, 4, 7), anchor_style(64, 16, 7)[:, :4])


def test_topenergy_bank_picks_top_diagonal():
    g = np.diag([1.0, 9.0, 4.0, 0.5])
    Q, idx = C.topenergy_bank(g, 2)
    assert list(idx) == [1, 2]                       # energies 9 and 4
    C.orthonormal_or_die(Q, "topenergy")
    assert Q.shape == (4, 2) and set(np.flatnonzero(Q.sum(1))) == {1, 2}


def test_topenergy_gamma_correction_can_relocate_the_bank():
    """γ = 1 + norm.weight inflates the post-LN diagonal (item 74). The corrected twin must be
    able to name DIFFERENT coordinates, else banking it proves nothing."""
    g = np.diag([1.0, 9.0, 4.0, 0.5])
    gains = np.array([1.0, 3.0, 1.0, 1.0])          # coordinate 1's energy is pure γ²
    _, raw = C.topenergy_bank(g, 2)
    _, corr = C.topenergy_bank(g, 2, gains=gains)
    assert list(raw) == [1, 2] and list(corr) == [0, 2]


def test_set_difference_planted_and_null():
    """PLANTED: B ⊂ A removes exactly dim(B). NULL: B ⊥ A removes nothing."""
    n = 32
    A = _haar(n, 6, seed=3)
    sub = A[:, :2]                                   # genuinely inside A
    D, keep, _ = C.set_difference_bank(A, sub)
    assert keep == 4
    C.orthonormal_or_die(D, "A minus subset")
    assert C.mean_cos2(D, sub) < 1e-12               # the removed part is gone
    ortho = np.zeros((n, 2)); ortho[30, 0] = 1.0; ortho[31, 1] = 1.0
    A2 = np.zeros((n, 3)); A2[0, 0] = A2[1, 1] = A2[2, 2] = 1.0
    _, keep2, _ = C.set_difference_bank(A2, ortho)
    assert keep2 == 3                                # disjoint support: nothing absorbed


def test_set_difference_refuses_full_absorption():
    A = _haar(16, 3, seed=5)
    with pytest.raises(AssertionError, match="absorbed"):
        C.set_difference_bank(A, A)


def test_mean_cos2_endpoints():
    U = _haar(40, 5, seed=11)
    assert C.mean_cos2(U, U) == pytest.approx(1.0)
    V = np.zeros((40, 2)); V[38, 0] = 1.0; V[39, 1] = 1.0
    W = np.zeros((40, 2)); W[0, 0] = 1.0; W[1, 1] = 1.0
    assert C.mean_cos2(V, W) == pytest.approx(0.0, abs=1e-12)


def test_permutation_twin_preserves_width_not_address():
    Q = _haar(50, 6, seed=13)
    T, perm = C.coordinate_permutation_twin(Q, seed=2)
    C.orthonormal_or_die(T, "permutation twin")      # rows permuted => still orthonormal
    assert not np.allclose(np.sort(perm), perm)      # it really permuted
    assert np.allclose(np.linalg.svd(T, compute_uv=False), np.linalg.svd(Q, compute_uv=False))


def test_bank_hash_is_content_addressed():
    Q = _haar(20, 3, seed=17)
    assert C.bank_hash(Q) == C.bank_hash(Q.copy())
    Q2 = Q.copy(); Q2[0, 0] += 1e-9
    assert C.bank_hash(Q) != C.bank_hash(Q2)


# ---------------------------------------------------------------------------
# §2.2 / §6.2 — CO-A2 statistics and decision procedure
# ---------------------------------------------------------------------------
def test_release_signature_is_core_against_the_battery():
    """S must reward 'core rises while the others fall' and IGNORE a uniform rescaling — that is
    the whole reason the outcome is S and not raw core delivery."""
    d = {"core32": 2.0, "anti32": 1.0, "topsigma32": 1.0, "bottomsigma32": 1.0}
    s = C.release_signature(d)
    assert s == pytest.approx(math.log(2.0))
    scaled = {k: 10.0 * v for k, v in d.items()}
    assert C.release_signature(scaled) == pytest.approx(s)      # uniform motion cancels
    flat = {k: 1.0 for k in d}
    assert C.release_signature(flat) == pytest.approx(0.0)


def test_release_signature_refuses_a_degenerate_battery():
    with pytest.raises(AssertionError):
        C.release_signature({"core32": 1.0, "anti32": 1.0})
    with pytest.raises(AssertionError, match="non-positive"):
        C.release_signature({"core32": 1.0, "a": 0.0, "b": 1.0, "c": 1.0})


def test_whole_battery_rose_detects_global_motion():
    ref = {"core32": 1.0, "anti32": 1.0, "topsigma32": 1.0}
    assert C.whole_battery_rose({k: 2.0 for k in ref}, ref) is True
    assert C.whole_battery_rose({"core32": 2.0, "anti32": 0.5, "topsigma32": 0.5}, ref) is False


def test_prediction_interval_planted_and_null():
    """PLANTED: a point far off a tight line falls outside. NULL: a point on the line falls
    inside. The PI must also widen with residual scatter, or the §2.2 precision floor is fake."""
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y = 2.0 * x + 1.0
    tight = C.linear_prediction_interval(x, y, x0=3.0)
    assert tight["slope"] == pytest.approx(2.0) and tight["half_width"] < 1e-6
    noisy = C.linear_prediction_interval(x, y + np.array([0.5, -0.5, 0.5, -0.5, 0.5]), x0=3.0)
    assert noisy["half_width"] > tight["half_width"]
    assert not (noisy["pi_lo"] <= 20.0 <= noisy["pi_hi"])        # a far point is outside
    assert noisy["pi_lo"] <= 7.0 <= noisy["pi_hi"]               # the on-line point is inside


def test_prediction_interval_refuses_degenerate_ladders():
    with pytest.raises(AssertionError, match=">=4 ladder points"):
        C.linear_prediction_interval([1.0, 2.0], [1.0, 2.0], x0=1.0)
    with pytest.raises(AssertionError, match="no spread"):
        C.linear_prediction_interval([2.0] * 5, [1.0, 2.0, 3.0, 4.0, 5.0], x0=2.0)


def test_exact_permutation_floor_is_reachable_and_is_the_floor():
    """3-vs-3 complete separation gives exactly 1/20 = 0.05, the pre-registered floor."""
    r = C.exact_permutation_p([10.0, 11.0, 12.0], [1.0, 2.0, 3.0])
    assert r["n_perm"] == 20 and r["p_one_sided"] == pytest.approx(0.05)
    assert r["complete_separation"] is True and r["floor"] == pytest.approx(0.05)
    overlap = C.exact_permutation_p([1.0, 5.0, 9.0], [2.0, 6.0, 10.0])
    assert overlap["p_one_sided"] > 0.05 and overlap["complete_separation"] is False


def _ladder(**over):
    L = {"admissible": True, "brackets": True, "pi_ok": True,
         "above_net": True, "above_path": True, "inside_net": False, "inside_path": False}
    L.update(over)
    return L


def test_a2_mechanism_clean_needs_both_ladders_and_the_permutation():
    base = {"anchor_ok": True, "ladders": {"lr": _ladder(), "noise": _ladder()},
            "permutation": {"complete_separation": True}}
    assert C.a2_verdict(base)["verdict"] == C.A2_MECHANISM_CLEAN
    no_perm = {**base, "permutation": {"complete_separation": False}}
    assert C.a2_verdict(no_perm)["verdict"] != C.A2_MECHANISM_CLEAN


def test_a2_coverage_impossible_outranks_the_substantive_branches():
    """The v0.6 fix: with no surviving ladder the confirmatory positive must NOT be reachable
    through the permutation test alone."""
    v = C.a2_verdict({"anchor_ok": True,
                      "ladders": {"lr": _ladder(brackets=False), "noise": _ladder(pi_ok=False)},
                      "permutation": {"complete_separation": True}})
    assert v["verdict"] == C.COVERAGE_IMPOSSIBLE and v["surviving"] == []


def test_a2_split_is_checked_before_clean_or_degradation():
    v = C.a2_verdict({"anchor_ok": True, "ladders": {"lr": _ladder(above_path=False)},
                      "permutation": {"complete_separation": True}})
    assert v["verdict"] == C.A2_SPLIT


def test_a2_degradation_and_ambiguous():
    deg = C.a2_verdict({"anchor_ok": True,
                        "ladders": {"lr": _ladder(above_net=False, above_path=False,
                                                  inside_net=True, inside_path=True)},
                        "permutation": {"complete_separation": False}})
    assert deg["verdict"] == C.A2_DEGRADATION_DRIVEN
    amb = C.a2_verdict({"anchor_ok": True,
                        "ladders": {"lr": _ladder(above_net=False, above_path=False)},
                        "permutation": {"complete_separation": False}})
    assert amb["verdict"] == C.A2_AMBIGUOUS


def test_a2_void_on_anchor_failure():
    assert C.a2_verdict({"anchor_ok": False, "ladders": {}, "permutation": {}})["verdict"] \
        == C.VOID_INSTRUMENT


# ---------------------------------------------------------------------------
# §9.1b threshold enforcement
# ---------------------------------------------------------------------------
def test_thresholds_roundtrip_and_tamper_detection(tmp_path):
    p = tmp_path / "thresholds.json"
    h = C.write_thresholds(p, {"m_sup": 0.116, "k": 128})
    assert C.load_thresholds(p, h)["m_sup"] == 0.116
    with pytest.raises(AssertionError, match="threshold hash"):
        C.load_thresholds(p, "0" * 64)
    d = json.loads(p.read_text()); d["thresholds"]["m_sup"] = 0.001
    p.write_text(json.dumps(d))
    with pytest.raises(AssertionError, match="self-hash"):
        C.load_thresholds(p, h)


def test_thresholds_refuse_overwrite(tmp_path):
    p = tmp_path / "thresholds.json"
    C.write_thresholds(p, {"a": 1})
    with pytest.raises(AssertionError, match="frozen once"):
        C.write_thresholds(p, {"a": 2})


def test_thresholds_missing_file_fails_loud(tmp_path):
    with pytest.raises(AssertionError, match="no thresholds"):
        C.load_thresholds(tmp_path / "nope.json", "abc")


# ---------------------------------------------------------------------------
# §9 expectations (the blind)
# ---------------------------------------------------------------------------
def test_expectations_log_once_and_require(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "commit_sha", lambda: "deadbeef")
    e = C.Expectations(tmp_path / "exp.jsonl")
    gid = e.log("CO-A1", "small_k", "fires", confidence="low-mid", basis="§11", family="payload")
    assert gid == "CO-A1::small_k" and e.require("CO-A1") == gid
    with pytest.raises(AssertionError, match="already has a logged expectation"):
        e.log("CO-A1", "small_k", "flips", confidence="low", basis="x", family="payload")
    with pytest.raises(AssertionError, match="no pre-logged expectation"):
        e.require("CO-A2")
    # durable across processes: a fresh reader sees the frozen row
    assert C.Expectations(tmp_path / "exp.jsonl").require("CO-A1", "small_k") == gid


# ---------------------------------------------------------------------------
# atlas identity
# ---------------------------------------------------------------------------
def test_atlas_binds_wave_queue_item_and_expectation(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "commit_sha", lambda: "cafe1234")
    a = C.Atlas(tmp_path, arm="CO-A1", run_id="r", wave="W0", queue_item="27",
                expected_ref="CO-A1::x")
    a.add("dnll", value=1.16, bank_id="core128")
    a.close()
    row = json.loads((tmp_path / "atlas.jsonl").read_text().splitlines()[0])
    flags = json.loads(row["flags"])
    assert row["commit_sha"] == "cafe1234" and row["arm"] == "CO-A1"
    assert flags["program"] == "copernicus" and flags["wave"] == "W0" and flags["queue_item"] == "27"
    for bad in [dict(wave="W9"), dict(queue_item=""), dict(expected_ref="CO-A2::x")]:
        kw = dict(arm="CO-A1", run_id="r", wave="W0", queue_item="27", expected_ref="CO-A1::x")
        kw.update(bad)
        with pytest.raises(AssertionError):
            C.Atlas(tmp_path / "x", **kw)


# ---------------------------------------------------------------------------
# §6.1.5 the CO-A1 decision procedure — every branch and the precedence table
# ---------------------------------------------------------------------------
def _ci(lo, hi, lo1s=None, hw=None):
    return {"point": (lo + hi) / 2, "lo": lo, "hi": hi,
            "lo_one_sided": lo if lo1s is None else lo1s,
            "hi_one_sided": hi, "half_width": (hi - lo) / 2 if hw is None else hw}


def _cells(**over):
    """A SINK-SPECIFIC-shaped baseline; each test perturbs exactly what its branch needs."""
    c = {
        "instrument_ok": True, "unflagged_k": [8, 128], "dec_k": 128,
        "dnll": {"core": {8: 1.05, 128: 1.16}, "anti": {8: 0.50, 128: 0.60},
                 "topenergy": {8: 0.90, 128: 1.00}},
        "bands": {8: {"lo": 0.0, "hi": 0.02}, 128: {"lo": 0.08, "hi": 0.10}},
        "m_sup": 0.116, "m_eq": 0.29,
        "non_adjudicating": False, "anti_non_adjudicating": False,
        "sd_dnll_core": 0.90, "sd_band": {"lo": 0.05, "hi": 0.12}, "sd_m_sup": 0.10,
        "te_sd_outside": False,
        "ci_core_rand": _ci(0.9, 1.2, lo1s=0.95), "ci_core_te": _ci(0.10, 0.30, lo1s=0.15),
        "ci_core_anti": _ci(0.40, 0.70, lo1s=0.45), "ci_anti_core": _ci(-0.70, -0.40),
        "ci_eqE": _ci(0.05, 0.20, lo1s=0.07, hw=0.075),
        "ci_sd_rand": _ci(0.60, 0.90, lo1s=0.65), "ci_sd_vs": _ci(0.20, 0.50, lo1s=0.25),
    }
    c.update(over)
    return c


def test_a1_void_when_instrument_or_saturation_fails():
    assert C.a1_verdict(_cells(instrument_ok=False))["verdict"] == C.VOID_INSTRUMENT
    assert C.a1_verdict(_cells(dec_k=None))["verdict"] == C.VOID_INSTRUMENT


def test_a1_sink_specific_fires_on_the_planted_positive():
    v = C.a1_verdict(_cells())
    assert v["verdict"] == C.A1_SINK_SPECIFIC and C.A1_SINK_SPECIFIC in v["fired"]


def test_a1_sink_specific_needs_every_conjunct():
    """Each conjunct alone must be able to break the branch — an AND that one leg cannot break
    is not really a conjunction."""
    for kill in ({"ci_core_te": _ci(0.0, 0.05, lo1s=0.01)},        # topenergy leg fails
                 {"ci_eqE": _ci(-0.2, 0.1, lo1s=-0.15)},           # equal-energy leg fails
                 {"ci_core_anti": _ci(0.0, 0.2, lo1s=0.05)},       # anti leg below m_eq
                 {"ci_core_rand": _ci(0.0, 0.1, lo1s=0.02)},       # not out of the random band
                 {"ci_sd_rand": _ci(0.0, 0.1, lo1s=0.02)}):        # set difference carries nothing
        assert C.a1_verdict(_cells(**kill))["verdict"] != C.A1_SINK_SPECIFIC, kill


def test_a1_artifact_outranks_traffic():
    """The precedence row that matters: TRAFFIC's clauses require no band exit, so a run where
    nothing left the null must read ARTIFACT, never TRAFFIC."""
    inside = _cells(
        dnll={"core": {8: 0.01, 128: 0.09}, "anti": {8: 0.01, 128: 0.09},
              "topenergy": {8: 0.01, 128: 0.09}},
        ci_core_te=_ci(-0.01, 0.01, lo1s=-0.005), ci_eqE=_ci(-0.01, 0.01, lo1s=-0.005, hw=0.01),
        sd_dnll_core=0.08, ci_core_rand=_ci(-0.01, 0.01, lo1s=-0.005))
    v = C.a1_verdict(inside)
    assert v["verdict"] == C.A1_ARTIFACT
    assert C.A1_TRAFFIC in v["fired"]            # it did fire, and was outranked


def test_a1_traffic_alone():
    v = C.a1_verdict(_cells(ci_core_te=_ci(-0.05, 0.05, lo1s=-0.02),
                            ci_eqE=_ci(-0.05, 0.05, lo1s=-0.02, hw=0.05),
                            sd_dnll_core=0.08, ci_sd_rand=_ci(-0.02, 0.02, lo1s=-0.01)))
    assert v["verdict"] == C.A1_TRAFFIC


def test_a1_traffic_refuses_an_underpowered_cell():
    """§6.1.5 branch 3's absolute half-width cap: a wide equal-energy cell lands AMBIGUOUS, not
    the deflationary verdict."""
    wide = _cells(ci_core_te=_ci(-0.05, 0.05, lo1s=-0.02),
                  ci_eqE=_ci(-0.5, 0.05, lo1s=-0.4, hw=0.275),   # hi < m_sup but far too wide
                  sd_dnll_core=0.08, ci_sd_rand=_ci(-0.02, 0.02, lo1s=-0.01))
    v = C.a1_verdict(wide)
    assert C.A1_TRAFFIC not in v["fired"] and v["verdict"] == C.AMBIGUOUS


def test_a1_extremes_and_compound():
    ext = _cells(dnll={"core": {8: 1.05, 128: 1.16}, "anti": {8: 1.0, 128: 1.15},
                       "topenergy": {8: 0.9, 128: 1.0}},
                 ci_anti_core=_ci(-0.10, 0.10),
                 ci_core_te=_ci(-0.05, 0.05, lo1s=-0.02),
                 ci_eqE=_ci(-0.05, 0.05, lo1s=-0.02, hw=0.05),
                 sd_dnll_core=0.08, ci_sd_rand=_ci(-0.02, 0.02, lo1s=-0.01))
    assert C.a1_verdict(ext)["verdict"] == C.A1_COMPOUND_DEFLATIONARY
    only_ext = dict(ext); only_ext["sd_dnll_core"] = 0.90       # breaks TRAFFIC's sd_inside
    v = C.a1_verdict(only_ext)
    assert v["fired"] == [C.A1_EXTREMES] and v["verdict"] == C.A1_EXTREMES


def test_a1_sink_specific_with_extremes_stays_sink_specific():
    v = C.a1_verdict(_cells(dnll={"core": {8: 1.05, 128: 1.16}, "anti": {8: 1.0, 128: 1.15},
                                  "topenergy": {8: 0.9, 128: 1.0}},
                            ci_anti_core=_ci(-0.10, 0.10)))
    assert set(v["fired"]) == {C.A1_SINK_SPECIFIC, C.A1_EXTREMES}
    assert v["verdict"] == C.A1_SINK_SPECIFIC


def test_a1_ambiguous_when_nothing_fires():
    v = C.a1_verdict(_cells(ci_core_te=_ci(-0.05, 0.05, lo1s=-0.02),
                            ci_eqE=_ci(-0.5, 0.5, lo1s=-0.4, hw=0.5),
                            ci_sd_rand=_ci(-0.02, 0.02, lo1s=-0.01)))
    assert v["fired"] == [] and v["verdict"] == C.AMBIGUOUS


def test_a1_non_adjudicating_fallback_replaces_only_the_topenergy_leg():
    """When bank overlap trips c*, the set-difference cells decide the topenergy leg — but the
    anti leg STANDS (they are orthogonal extremes of one Gram)."""
    fb = _cells(non_adjudicating=True, ci_core_te=_ci(-0.9, -0.5, lo1s=-0.8))  # equal-k useless
    assert C.a1_verdict(fb)["verdict"] == C.A1_SINK_SPECIFIC       # set-difference carries it
    # ... and a failing anti leg still kills it, proving the anti leg was not bypassed
    assert C.a1_verdict(_cells(non_adjudicating=True,
                               ci_core_te=_ci(-0.9, -0.5, lo1s=-0.8),
                               ci_core_anti=_ci(0.0, 0.1, lo1s=0.02))
                        )["verdict"] != C.A1_SINK_SPECIFIC


def test_a1_anti_non_adjudicating_waives_only_the_anti_leg():
    v = C.a1_verdict(_cells(anti_non_adjudicating=True, ci_core_anti=_ci(0.0, 0.01, lo1s=0.0)))
    assert v["verdict"] == C.A1_SINK_SPECIFIC


def test_provenance_rejects_foreign_stamp(tmp_path, monkeypatch):
    f = tmp_path / "copernicus_provenance.json"
    f.write_text(json.dumps({"program": "mercator", "commit_sha": "x"}))
    monkeypatch.setattr(C, "PROVENANCE_FILE", f)
    with pytest.raises(AssertionError, match="foreign stamp"):
        C.provenance()


# ---------------------------------------------------------------------------
# v0.8 §A1 — measurement validity and the twin battery
# ---------------------------------------------------------------------------
def test_measurement_valid_both_clauses_bite():
    """Each clause must be able to invalidate on its own, or the rule is decoration."""
    assert C.measurement_valid(dnll=1.2, ci_half_width=0.02)["valid"] is True
    # precise but past the sanity bound (topenergy at large k)
    v = C.measurement_valid(dnll=20.5, ci_half_width=0.02)
    assert v["valid"] is False and v["sanity_ok"] is False and v["precision_ok"] is True
    # inside the sanity bound but imprecisely measured (anti at k=128 on the v0.7 C half)
    v2 = C.measurement_valid(dnll=4.80, ci_half_width=0.1112)
    assert v2["valid"] is False and v2["precision_ok"] is False and v2["sanity_ok"] is True
    assert C.MEAS_SANITY_NATS == pytest.approx(math.log(1000.0))


def test_measurement_valid_reproduces_the_v07_c_half_verdict_on_k128():
    """The real numbers: k=128 must come out INVALID under v0.8, which is why the decisive k
    falls. If this ever flips, the amendment's feasibility analysis is stale."""
    assert C.measurement_valid(1.2178, 0.0212)["valid"] is True      # core/128
    assert C.measurement_valid(4.7963, 0.1112)["valid"] is False     # anti/128 — precision
    assert C.measurement_valid(20.5357, 1.0420)["valid"] is False    # topenergy/128 — both


def test_twin_battery_passes_on_exchangeable_populations():
    """NULL: twin and reference drawn from the same distribution must NOT separate — this is the
    v0.7 false-failure the battery exists to prevent."""
    rng = np.random.default_rng(0)
    ref = list(rng.lognormal(mean=-2.3, sigma=0.5, size=5))
    twin = list(rng.lognormal(mean=-2.3, sigma=0.5, size=5))
    g = C.twin_battery_gate(twin, ref)
    assert g["passes"] is True and g["twin_displaced"] is False


def test_twin_battery_survives_a_single_hot_draw():
    """THE v0.7 FAILURE, replayed: one twin draw far above the reference band. Under the old rule
    that voided the arm; the battery must survive it when the rest of the twin population is
    ordinary."""
    ref = [0.0686, 0.0937, 0.1144, 0.0990, 0.1050]
    twin_with_one_hot = [0.0900, 0.1984, 0.0950, 0.1010, 0.0880]     # 0.1984 is the v0.7 draw
    g = C.twin_battery_gate(twin_with_one_hot, ref)
    assert g["passes"] is True, g


def test_twin_battery_still_fires_on_a_displaced_population():
    """...and a genuinely displaced twin population must still fire, or the gate cannot fail."""
    ref = [0.0686, 0.0937, 0.1144, 0.0990, 0.1050]
    twin_all_high = [0.31, 0.35, 0.29, 0.40, 0.33]
    g = C.twin_battery_gate(twin_all_high, ref)
    assert g["passes"] is False and g["twin_displaced"] is True and g["p_two_sided"] < 0.05


def test_twin_battery_refuses_too_few_draws():
    with pytest.raises(AssertionError, match=">=3 draws"):
        C.twin_battery_gate([0.1], [0.1, 0.2, 0.3])
