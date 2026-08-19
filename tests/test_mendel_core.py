"""MENDEL §9 weight-free dry-run gate — the decision layer.

Every statistic a frozen rule is written in terms of is exercised here on synthetic objects with a
KNOWN answer, on the control plane, before any compute is spent. The spec names four dry-runs
(transport/overlap logic on tiny tensors, the ladder's out-of-sample splitter, the whitened-Bures
cost on synthetic heavy-tail streams, the planted co-location control); this file covers the
provenance/atlas/statistics layer they all sit on, and test_mendel_transport.py covers the
instrument itself.
"""
import json
import math
import pathlib
import sys

import numpy as np
import pytest

from infra.pg import mendel_core as MC
from infra.pg import mendel_program as MP


# ---------------------------------------------------------------------------
# The registry
# ---------------------------------------------------------------------------
def test_roster_is_the_23_rows_the_charter_counts():
    assert len(MP.ROSTER) == 23, MP.ROSTER
    assert MP.N_GATES == 4 and MP.N_ARMS == 19


def test_every_arm_names_a_wave_a_queue_item_a_kill_and_its_verdicts():
    for name, m in MP.ARMS.items():
        assert m["wave"] in MP.WAVES, (name, m["wave"])
        assert m["item"].strip(), name
        assert m["kill"].strip(), name
        assert len(m["verdicts"]) >= 2, (name, m["verdicts"])
        assert m["kind"] in ("GATE", "MDE", "ARM", "CHART"), (name, m["kind"])


def test_every_gate_an_arm_names_exists_in_the_roster():
    for name, m in MP.ARMS.items():
        for g in m["gates"]:
            assert g in MP.ARMS, f"{name} is gated on unknown {g}"


def test_verdict_outside_the_frozen_set_fails_loud():
    assert MP.check_verdict("MN-1", "TRAFFIC-ONLY") == "TRAFFIC-ONLY"
    assert MP.check_verdict("MN-1", "VOID-INSTRUMENT") == "VOID-INSTRUMENT"
    with pytest.raises(AssertionError, match="frozen set"):
        MP.check_verdict("MN-1", "MOSTLY-INHERITED")


# ---------------------------------------------------------------------------
# Paired CI — the shape MN-1's rule reads
# ---------------------------------------------------------------------------
def test_paired_delta_ci_recovers_a_planted_offset_and_clears_zero():
    rng = np.random.default_rng(0)
    base = rng.normal(0.4, 0.05, 40)                     # the shared per-cell variation
    r = MC.paired_delta_ci(base + 0.10 + rng.normal(0, 0.01, 40), base, seed=7)
    assert r["clears_zero"]
    assert abs(r["delta_mean"] - 0.10) < 0.01
    assert r["ci_lo"] < 0.10 < r["ci_hi"]


def test_paired_delta_ci_on_a_constant_difference_is_a_degenerate_interval():
    """A perfectly constant paired difference has zero bootstrap spread, so the interval collapses
    onto the point estimate. It still clears zero — correctly, since every pair moved the same way
    — but a reader must not mistake the zero-width interval for a precision claim, so the regime is
    pinned by a test rather than discovered in a report."""
    base = np.linspace(0.1, 0.9, 20)
    r = MC.paired_delta_ci(base + 0.10, base, seed=7)
    assert r["ci_lo"] == r["ci_hi"] == pytest.approx(0.10)
    assert r["clears_zero"]


def test_paired_delta_ci_does_not_clear_zero_on_a_null_pair():
    rng = np.random.default_rng(1)
    a, b = rng.normal(0.4, 0.05, 60), rng.normal(0.4, 0.05, 60)
    assert not MC.paired_delta_ci(a, b, seed=7)["clears_zero"]


def test_paired_delta_ci_refuses_a_mis_zipped_pair():
    with pytest.raises(AssertionError, match="differ in length"):
        MC.paired_delta_ci([1.0, 2.0, 3.0], [1.0, 2.0])


def test_paired_delta_ci_refuses_non_finite():
    with pytest.raises(AssertionError, match="non-finite"):
        MC.paired_delta_ci([1.0, float("nan")], [0.0, 0.0])


# ---------------------------------------------------------------------------
# Permutation test
# ---------------------------------------------------------------------------
def test_permutation_is_exact_when_the_enumeration_is_small():
    r = MC.permutation_pvalue([1.0, 2.0, 3.0, 10.0], ["a", "a", "b", "b"], n_perm=10_000)
    assert r["method"] == "exact"
    assert r["n_draws"] == math.comb(4, 2) == 6


def test_permutation_detects_a_planted_group_difference():
    v = list(np.arange(10) * 0.01) + list(np.arange(10) * 0.01 + 5.0)
    lab = ["lo"] * 10 + ["hi"] * 10
    r = MC.permutation_pvalue(v, lab, n_perm=5000, seed=3)
    assert r["p_value"] < 0.01, r


def test_permutation_p_on_an_exchangeable_sample_is_not_small():
    rng = np.random.default_rng(5)
    v = rng.normal(size=30)
    lab = ["a"] * 15 + ["b"] * 15
    assert MC.permutation_pvalue(v, lab, n_perm=4000, seed=11)["p_value"] > 0.05


def test_permutation_p_can_never_be_zero_and_counts_both_tails():
    """The most extreme possible split. Exact enumeration over C(10,5)=252 assignments contains the
    observed one AND its label-swapped mirror, both at |stat| = 100, so the smallest attainable
    two-sided p is 3/253 rather than 1/253. Pinning the exact value here is the cheapest way to
    catch a future one-sided/two-sided mix-up, which would halve every p-value in the program."""
    v = [0.0] * 5 + [100.0] * 5
    r = MC.permutation_pvalue(v, ["a"] * 5 + ["b"] * 5, n_perm=10_000)
    assert r["method"] == "exact" and r["n_draws"] == 252
    assert r["p_value"] == pytest.approx(3.0 / 253.0)
    one = MC.permutation_pvalue(v, ["a"] * 5 + ["b"] * 5, n_perm=10_000, two_sided=False)
    assert one["p_value"] == 1.0        # obs is the MINIMUM, so every draw is >= it


def test_permutation_refuses_more_than_two_groups():
    with pytest.raises(AssertionError, match="two groups"):
        MC.permutation_pvalue([1.0, 2.0, 3.0], ["a", "b", "c"])


# ---------------------------------------------------------------------------
# The rule helpers
# ---------------------------------------------------------------------------
def _ci(clears):
    return {"clears_zero": clears}


def test_clears_at_k_hops_counts_hops_not_cells():
    per_hop = {"h1": _ci(True), "h2": _ci(True), "h3": _ci(False)}
    r = MC.clears_at_k_hops(per_hop, k=2)
    assert r["clears"] and r["n_clearing"] == 2 and r["clearing_hops"] == ["h1", "h2"]
    assert not MC.clears_at_k_hops({"h1": _ci(True), "h2": _ci(False)}, k=2)["clears"]


def test_exceeds_band_requires_above_the_band_not_above_the_mean():
    assert MC.exceeds_band(0.30, 0.10, 0.25)["above_band"]
    r = MC.exceeds_band(0.20, 0.10, 0.25)          # above the band's MEAN (0.175), inside the band
    assert not r["above_band"] and r["in_band"]


def test_bh_fdr_rejects_in_input_order():
    p = [0.001, 0.9, 0.02, 0.5]
    r = MC.bh_fdr(p, q=0.10)
    assert r["reject"] == [True, False, True, False], r
    assert r["n_reject"] == 2


def test_bh_fdr_rejects_nothing_when_everything_is_null():
    r = MC.bh_fdr([0.4, 0.5, 0.6, 0.99], q=0.10)
    assert r["n_reject"] == 0 and not any(r["reject"])


def test_bh_fdr_refuses_a_value_outside_the_unit_interval():
    with pytest.raises(AssertionError, match=r"outside \[0,1\]"):
        MC.bh_fdr([0.1, 1.4])


# ---------------------------------------------------------------------------
# The atlas
# ---------------------------------------------------------------------------
def _atlas(tmp_path, arm="MN-1"):
    m = MP.arm(arm)
    return MC.Atlas(tmp_path / arm, arm=arm, run_id="dry", wave=m["wave"], queue_item=m["item"])


def test_atlas_rows_carry_the_four_mendel_columns(tmp_path):
    at = _atlas(tmp_path)
    at.add("x", value=1.0, hop_id="g2b->pg1", control_id=MC.TREATMENT)
    at.close()
    row = json.loads((tmp_path / "MN-1" / "atlas.jsonl").read_text().strip())
    assert set(row) == set(MC.ATLAS_COLUMNS)
    assert row["hop_id"] == "g2b->pg1" and row["control_id"] == "treatment"
    assert row["wave"] == "W1" and row["queue_item"] == "26a"


def test_atlas_refuses_an_unknown_control_id(tmp_path):
    at = _atlas(tmp_path)
    with pytest.raises(AssertionError, match="unknown control_id"):
        at.add("x", value=1.0, control_id="vibes")
    at.close()


def test_control_trinity_fails_loud_when_the_structured_control_is_missing(tmp_path):
    at = _atlas(tmp_path)
    at.add("t", value=1.0, control_id=MC.TREATMENT)
    at.add("t", value=0.5, control_id=MC.HAAR)
    at.add("t", value=0.5, control_id=MC.SHUFFLE)
    with pytest.raises(AssertionError, match="control trinity incomplete"):
        at.check_control_trinity(["t"])
    at.close()


def test_control_trinity_fails_loud_on_a_statistic_that_was_never_written(tmp_path):
    at = _atlas(tmp_path)
    at.add("t", value=1.0, control_id=MC.TREATMENT)
    for c in MC.TRINITY:
        at.add("t", value=0.1, control_id=c)
    with pytest.raises(AssertionError, match="control trinity incomplete"):
        at.check_control_trinity(["t", "never_written"])
    at.close()


def test_control_trinity_passes_with_all_four_and_reports_them(tmp_path):
    at = _atlas(tmp_path)
    at.add("t", value=1.0, control_id=MC.TREATMENT)
    for c in MC.TRINITY:
        at.add("t", value=0.1, control_id=c)
    assert at.check_control_trinity(["t"])["t"] == sorted(MC.CONTROL_IDS)
    at.close()


def test_atlas_parquet_round_trips_the_schema(tmp_path):
    at = _atlas(tmp_path)
    for c in MC.CONTROL_IDS:
        at.add("t", value=0.2, hop_id="h", control_id=c, layer=3, type="q_proj")
    info = at.to_parquet()
    import pandas as pd
    df = pd.read_parquet(info["path"])
    assert list(df.columns) == list(MC.ATLAS_COLUMNS)
    assert len(df) == 4


def test_atlas_add_ci_records_the_interval_and_the_method(tmp_path):
    at = _atlas(tmp_path)
    s = at.add_ci("t", [0.1, 0.2, 0.3, 0.4], hop_id="h", control_id=MC.TREATMENT, seed=5)
    at.close()
    row = json.loads((tmp_path / "MN-1" / "atlas.jsonl").read_text().strip())
    assert row["n"] == 4 and row["ci_lo"] < s["mean"] < row["ci_hi"]
    assert json.loads(row["flags"])["ci_method"] == "percentile_bootstrap"


def test_atlas_refuses_a_nan_value(tmp_path):
    at = _atlas(tmp_path)
    with pytest.raises(AssertionError, match="NaN value"):
        at.add("t", value=float("nan"))
    at.close()


# ---------------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------------
def test_manifest_hashes_what_it_read_and_refuses_a_key_collision(tmp_path):
    src = tmp_path / "src.json"
    src.write_text('{"a": 1}')
    man = MC.Manifest(tmp_path / "cache", tmp_path / "out")
    man.require("thing", str(src))
    assert man.entries["thing"]["sha256"] == MC.sha256_file(src)
    with pytest.raises(AssertionError, match="key collision"):
        man.require("thing", str(src))


def test_manifest_write_emits_entries_and_provenance(tmp_path):
    src = tmp_path / "a.npy"
    np.save(src, np.arange(4))
    man = MC.Manifest(tmp_path / "cache", tmp_path / "out")
    man.require("a", str(src))
    doc = man.write()
    on_disk = json.loads((tmp_path / "out" / "manifest.json").read_text())
    assert on_disk == doc
    assert "commit_sha" in doc["provenance"] and doc["entries"]["a"]["bytes"] > 0


def test_manifest_hashes_a_prefix_by_contents_and_names(tmp_path):
    d = tmp_path / "dir"
    (d / "sub").mkdir(parents=True)
    (d / "sub" / "x.txt").write_text("hello")
    man = MC.Manifest(tmp_path / "cache", tmp_path / "out")
    first = man.require("d", str(d))
    assert man.entries["d"]["kind"] == "prefix" and man.entries["d"]["n_files"] == 1
    # renaming a file changes the digest: the manifest pins WHICH files were read, not just bytes
    (first / "sub" / "x.txt").rename(first / "sub" / "y.txt")
    man2 = MC.Manifest(tmp_path / "cache2", tmp_path / "out2")
    man2.require("d", str(d))
    assert man2.entries["d"]["sha256"] != man.entries["d"]["sha256"]


def test_manifest_refuses_a_missing_path(tmp_path):
    man = MC.Manifest(tmp_path / "cache", tmp_path / "out")
    with pytest.raises(AssertionError, match="did not resolve"):
        man.require("nope", str(tmp_path / "absent.json"))


# ---------------------------------------------------------------------------
# Provenance program guard — the silent cross-program stamp
# ---------------------------------------------------------------------------
def test_provenance_refuses_another_programs_stamp(tmp_path, monkeypatch):
    """`pg run` ships infra/ with NO .git, so a job reads a stamped file. Four other programs'
    provenance files are committed in the same tree and humboldt_core.provenance() returns whichever
    it finds — so an unstamped MENDEL job would label every atlas row with HUMBOLDT's sha from a
    different branch on a different day, and the rows would look perfectly well-provenanced."""
    foreign = tmp_path / "mendel_provenance.json"
    foreign.write_text(json.dumps({"program": "humboldt", "commit_sha": "b73c2a79"}))
    monkeypatch.setattr(MC, "PROVENANCE_FILE", foreign)
    with pytest.raises(AssertionError, match="belongs to program 'humboldt'"):
        MC.provenance()


def test_provenance_accepts_its_own_stamp(tmp_path, monkeypatch):
    own = tmp_path / "mendel_provenance.json"
    own.write_text(json.dumps({"program": "mendel", "commit_sha": "deadbeef", "dirty": False}))
    monkeypatch.setattr(MC, "PROVENANCE_FILE", own)
    assert MC.commit_sha() == "deadbeef"


def test_stamp_script_writes_a_stamp_the_guard_accepts(tmp_path, monkeypatch):
    """The stamp script and the guard are two halves of one contract; testing them apart would let
    the script write a key the guard rejects and neither test would notice."""
    import subprocess
    root = pathlib.Path(__file__).resolve().parents[1]
    # --out into tmp_path, NEVER the shipped tree: a test that stamps infra/pg/ leaves a file
    # behind that the next launch picks up, which is how a dirty stamp appeared in the worktree
    # during a concurrent G4 launch.
    stamped = tmp_path / "mendel_provenance.json"
    subprocess.run([sys.executable, str(root / "scripts" / "mendel_stamp.py"),
                    "--out", str(stamped)], check=True, capture_output=True, cwd=root)
    monkeypatch.setattr(MC, "PROVENANCE_FILE", stamped)
    rec = MC.provenance()
    # The branch is read from git, NOT hard-coded. Asserting "science/mendel" made this test a
    # statement about where the work happened to live, so it went red the moment the program was
    # merged to main and the branch deleted — a green suite failing on nothing but its own address.
    assert rec["program"] == "mendel"
    assert rec["branch"] == subprocess.run(
        ["git", "rev-parse", "--abbrev-ref", "HEAD"], check=True, capture_output=True, text=True,
        cwd=root).stdout.strip()
    assert rec["commit_sha"] == subprocess.run(
        ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True,
        cwd=root).stdout.strip()


# ---------------------------------------------------------------------------
# The energy-matched control's reachability
# ---------------------------------------------------------------------------
def test_energy_matched_control_reports_the_match_contract_honestly():
    """The contract, not a particular outcome: `matched` is true exactly when the achieved energy
    is within tol of the target. Asserting that a given call MATCHES would be asserting something
    the underlying routine does not guarantee (see the hit-rate test below)."""
    rng = np.random.default_rng(0)
    act = rng.lognormal(0.0, 1.0, 512)
    for target in (0.05, 0.15, 0.30):
        Q, info = MC.energy_matched_control(act, 32, target, seed=1)
        assert Q.shape == (512, 32)
        assert np.allclose(Q.T @ Q, np.eye(32), atol=1e-8)
        assert info["matched"] == (info["rel_error"] <= info["tol"])


def test_the_underlying_routine_often_MISSES_its_stated_tolerance():
    """The defect this wrapper exists for, pinned as a measurement.

    `conserved_core_probes.energy_matched_subspace` takes a `tol` that reads like a guarantee and
    silently returns its closest attempt when it cannot meet it. Measured here, it hits 3% only
    some of the time even for targets well inside the reachable range — because the routine picks
    an INTEGER m and draws Haar frames inside span(top-m), so the achievable energies form a
    discrete ladder whose rungs are further apart than the tolerance at small targets.

    Any caller that does not check the returned energy has an uncontrolled control. On MENDEL's own
    substrate 39.7% of MN-6's cells were unmatched, up to 350x the target."""
    rng = np.random.default_rng(0)
    act = rng.lognormal(0.0, 1.0, 512)
    hits = [MC.energy_matched_control(act, 32, 0.05, seed=s)[1]["matched"] for s in range(12)]
    assert not any(hits), "the low-target miss no longer reproduces — re-check the wrapper's need"


def test_energy_matched_control_flags_an_UNREACHABLE_target_instead_of_hiding_it():
    """The defect this exists for. A k-dim subspace cannot capture arbitrarily little activation
    energy; the underlying routine returns its closest attempt and says so only through the
    returned energy. On MENDEL's own substrate 39.7% of MN-6's cells were in that regime, with the
    'matched' control capturing up to 350x its target."""
    rng = np.random.default_rng(1)
    act = rng.lognormal(0.0, 2.0, 512)
    Q, info = MC.energy_matched_control(act, 32, 1e-6, seed=2)
    assert not info["matched"]
    assert info["e_achieved"] > 100 * info["e_target"]
    assert info["rel_error"] > info["tol"]


def test_energy_match_report_pools_the_quality():
    infos = [{"rel_error": 0.01, "matched": True, "tol": 0.03},
             {"rel_error": 0.5, "matched": False, "tol": 0.03},
             {"rel_error": 0.02, "matched": True, "tol": 0.03}]
    r = MC.energy_match_report(infos)
    assert r["n_matched"] == 2 and r["fraction_matched"] == pytest.approx(2 / 3)
    assert r["max_rel_error"] == 0.5


def test_gram_basis_control_matches_the_diagonal_one_when_the_basis_IS_the_diagonal():
    """The two paths are one function. Handed the coordinate eigenbasis (identity columns ordered
    by energy), the gram path must reproduce the diagonal path exactly — otherwise the refactor
    that made `energy_matched_control` delegate changed behaviour instead of sharing it."""
    rng = np.random.default_rng(0)
    act = rng.lognormal(0.0, 1.0, 256)
    e2 = act ** 2
    order = np.argsort(-e2)
    Qa, ia = MC.energy_matched_control(act, 16, 0.20, seed=5)
    Qb, ib = MC.energy_matched_control_gram(np.eye(256)[:, order], e2[order], 16, 0.20, seed=5)
    assert np.allclose(Qa, Qb)
    assert ia["e_achieved"] == ib["e_achieved"] and ia["matched"] == ib["matched"]
    assert ia["basis"] == "diagonal" and ib["basis"] == "gram"


def test_gram_basis_control_refuses_an_ascending_spectrum():
    """`energy_matched_subspace` grows an m-ladder down the spectrum and assumes it is DESCENDING.
    core32 is banked ASCENDING, so an eigenbank handed over with the house's other convention
    would silently produce a control matched to the FLATTEST directions."""
    V = np.eye(32)
    with pytest.raises(AssertionError, match="DESCENDING"):
        MC.energy_matched_control_gram(V, np.arange(1.0, 33.0), 4, 0.2, seed=1)


def test_sink_energy_share_is_the_trace_ratio_and_hits_known_values():
    d, k = 64, 8
    V = np.linalg.qr(np.random.default_rng(1).standard_normal((d, d)))[0]
    e = np.linspace(10.0, 1.0, d)
    # a sink spanned by the TOP k eigenvectors removes exactly their share of the trace
    got = MC.sink_energy_share(V, e, V[:, :k])
    assert abs(got - e[:k].sum() / e.sum()) < 1e-12
    # and by the BOTTOM k, theirs
    got = MC.sink_energy_share(V, e, V[:, -k:])
    assert abs(got - e[-k:].sum() / e.sum()) < 1e-12


def test_multi_group_permutation_detects_a_real_group_difference():
    """MN-13 has three hops and the two-group test asserts on three labels, so the arm had no
    shuffle member at all until this existed — discovered after its full grid had been computed."""
    rng = np.random.default_rng(0)
    v = np.concatenate([rng.normal(0, 1, 40), rng.normal(0, 1, 40), rng.normal(4, 1, 40)])
    lab = ["a"] * 40 + ["b"] * 40 + ["c"] * 40
    r = MC.permutation_pvalue_multi(v, lab, n_perm=2000, seed=1)
    assert r["p_value"] < 0.01 and r["method"] == "sampled"
    assert sorted(r["groups"]) == ["a", "b", "c"] and len(r["group_means"]) == 3


def test_multi_group_permutation_finds_nothing_when_labels_are_meaningless():
    rng = np.random.default_rng(1)
    v = rng.normal(0, 1, 120)
    lab = (["a", "b", "c"] * 40)
    assert MC.permutation_pvalue_multi(v, lab, n_perm=2000, seed=2)["p_value"] > 0.05


def test_multi_group_p_can_never_be_zero_and_never_exceed_one():
    v = np.concatenate([np.zeros(20), np.ones(20), np.full(20, 99.0)])
    lab = ["a"] * 20 + ["b"] * 20 + ["c"] * 20
    r = MC.permutation_pvalue_multi(v, lab, n_perm=200, seed=3)
    assert 0.0 < r["p_value"] <= 1.0 and r["p_value"] == 1 / 201


def test_multi_group_statistic_is_zero_when_every_group_has_the_same_mean():
    v = np.array([1.0, 3.0, 1.0, 3.0, 1.0, 3.0])
    assert MC.permutation_pvalue_multi(v, ["a", "a", "b", "b", "c", "c"],
                                       n_perm=50, seed=4)["observed"] < 1e-12


def test_multi_group_refuses_a_single_group_or_an_empty_one():
    with pytest.raises(AssertionError, match="at least two groups"):
        MC.permutation_pvalue_multi([1.0, 2.0, 3.0], ["a", "a", "a"], n_perm=10)


def _write_eigenbank(d, t, L, n=64, k_bank=16, descending=True, n_evals=None):
    V = np.linalg.qr(np.random.default_rng(0).standard_normal((n, n)))[0][:, :k_bank]
    e = np.sort(np.random.default_rng(1).random(n_evals or n))[::-1].copy()
    if not descending:
        e = e[::-1].copy()
    np.save(d / f"act_gram_evecs__{t}__L{L}.npy", V.astype(np.float32))
    np.save(d / f"act_gram_evals__{t}__L{L}.npy", e)
    return V, e


def test_the_eigenbank_loader_aligns_g4bs_truncated_vectors_with_its_full_spectrum(tmp_path):
    """The bug that killed two separate arms. G4b truncates the eigenVECTORS to top_k and banks
    the eigenVALUES in full; a consumer that re-sorts by the full spectrum and indexes the
    truncated matrix gets `index 512 is out of bounds for axis 1 with size 512`. MN-7 hit it after
    a 48 GB weight sync and 400 training steps."""
    V, e = _write_eigenbank(tmp_path, "q_proj", 0, n=64, k_bank=16)
    Vg, eg, share = MC.load_activation_eigenbank(tmp_path, "q_proj", 0)
    assert Vg.shape == (64, 16) and eg.shape == (16,)
    assert eg.size == Vg.shape[1], "the whole point: the pair comes back ALIGNED"
    assert abs(share - e[:16].sum() / e.sum()) < 1e-12
    assert 0.0 < share <= 1.0


def test_the_eigenbank_loader_refuses_an_ascending_spectrum(tmp_path):
    _write_eigenbank(tmp_path, "v_proj", 3, descending=False)
    with pytest.raises(AssertionError, match="DESCENDING"):
        MC.load_activation_eigenbank(tmp_path, "v_proj", 3)


def test_the_eigenbank_loader_refuses_fewer_values_than_vectors(tmp_path):
    _write_eigenbank(tmp_path, "k_proj", 5, n=64, k_bank=32, n_evals=16)
    with pytest.raises(AssertionError, match="fewer values than vectors"):
        MC.load_activation_eigenbank(tmp_path, "k_proj", 5)


def test_no_mendel_job_loads_the_eigenbank_by_hand_any_more():
    """The class fix, pinned. I fixed this bug in MN-13 and did not grep for the pattern, so MN-7
    repeated it and cost a full GPU run. Every consumer must go through the shared loader."""
    import pathlib
    import re
    jobs = pathlib.Path(MC.__file__).resolve().parent.parent / "aws_pg" / "jobs"
    for f in sorted(jobs.glob("mendel_*.py")):
        if f.name.startswith("mendel_g4b"):
            continue                      # g4b is the producer, not a consumer
        src = f.read_text()
        hand = re.findall(r'np\.load\([^)]*act_gram_evals__', src)
        assert not hand, f"{f.name} loads act_gram_evals by hand: {hand}"
