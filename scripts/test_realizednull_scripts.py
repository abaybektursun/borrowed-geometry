"""REALIZEDNULL N5 and N6 tests (SPEC §9.2, §9.3 step 5): the analysis script and the figures script on
synthetic run directories in N3's format. No model, no S3.

Run: python3 -m pytest scripts/test_realizednull_scripts.py -q    (the full synthetic table takes a few minutes)
"""
import json
import math
import statistics

import numpy as np
import pytest

from infra.pg import realizednull_core as R
from scripts import realizednull_analyze as A
from scripts import realizednull_figures as N6

LABELS_64 = ("RUN-DOES-NOT-COUNT", "MASK-UNKNOWN", "E-DOES-NOT-COUNT", "H0-WINDOWS", "INCONCLUSIVE-E",
             "UNDERPOWERED-E", "M-DOES-NOT-COUNT", "H0-MEAN", "INCONCLUSIVE-M", "UNDERPOWERED-M", "RT-DOES-NOT-COUNT",
             "DOSE-DOES-NOT-COUNT", "CONTROL-RULE", "LOW-POWER", "INCONCLUSIVE-R (RULE-MISCALIBRATED)",
             "BEYOND-CHEAPER", "BEYOND-COSTLIER", "UNDERPOWERED-R (H2-UNREACHABLE)", "BEYOND-WITHIN-SPREAD",
             "UNDERPOWERED-R (H1-POWER)", "INCONCLUSIVE-R", "T-DOES-NOT-COUNT", "T-QUANTITY", "T-CHEAPER",
             "T-POSITIONS-OR-SCHEME", "T-INCONCLUSIVE", "T-UNDERPOWERED", "SEAL-BROKEN")


def _run(root, name="CONTROL-RULE"):
    d = root / name
    A.build_synthetic(d, A.CASES[name][0])
    return d


@pytest.fixture(scope="module")
def unblinded(tmp_path_factory):
    """One CONTROL-RULE run through both phases, with its thresholds sha256 committed to a synthetic journal."""
    root = tmp_path_factory.mktemp("unblinded")
    d = _run(root)
    sha, _ = A.discovery(d, quiet=True)
    journal = A._journal_repo(root)
    A.commit_sha(journal, "CONTROL-RULE", sha)
    A.unblind(d, sha, journal=journal, quiet=True)
    return d


def test_noleak_script_flags_range(tmp_path):
    """G-NOLEAK (§6.1): a clean run has no leak; a key _w0_120 outside sealed/ is one; the same key inside sealed/
    is not."""
    d = _run(tmp_path)
    assert A.noleak_scan(d) == []
    (d / "compute.json").write_text(json.dumps({"seconds": {"c_w0_120": 0.1}}))
    leaks = A.noleak_scan(d)
    assert leaks == ["compute.json: key seconds.c_w0_120 covers windows 0-120"]
    (d / "compute.json").unlink()
    (d / "sealed" / "stats.json").write_text(json.dumps({"c_w0_120": 0.1}))
    assert A.noleak_scan(d) == []


def test_unblind_refuses_without_committed_sha(tmp_path):
    """G-SEAL (§6.1, §9.7): an uncommitted thresholds sha256, or one that is not thresholds.json's, is refused
    before any sealed file is opened (the sealed NLL is deleted here, so a read would fail differently)."""
    d = _run(tmp_path)
    sha, _ = A.discovery(d, quiet=True)
    journal = A._journal_repo(tmp_path)
    (d / "sealed" / "window_nll_confirm.jsonl").unlink()
    with pytest.raises(RuntimeError, match="G-SEAL: .* is on no line a commit added"):
        A.unblind(d, sha, journal=journal, quiet=True)
    A.commit_sha(journal, "other run", "0" * 64)
    with pytest.raises(RuntimeError, match="G-SEAL: sha256.thresholds.json"):
        A.unblind(d, "0" * 64, journal=journal, quiet=True)


def test_synthetic_all_reaches_every_label(tmp_path):
    """§9.3 step 5: every §6.4 label and note is reached on synthetic run directories through both phases, every
    gate case fails its gate, and every unblinded run banks one right and one wrong example per sampled arm."""
    rows = A.synthetic("all", tmp_path)
    assert all(r["ok"] for r in rows)
    reached = {r["reached"] for r in rows} | {n.split(" (")[0] if "DOES-NOT-COUNT" in n else n
                                              for r in rows for n in r["notes"]}
    reached |= {r["reached"].split(" (")[0] for r in rows if "DOES-NOT-COUNT (" in r["reached"]}
    assert [x for x in LABELS_64 if x not in reached] == []


def test_registry_has_a_row_for_every_number(unblinded):
    """§10.4: every number in verdict.json has a registry row with its value, script, label and input set, and
    every figure has a row pointing at verdict.json's sha256."""
    v = json.loads((unblinded / "verdict.json").read_text())
    reg = json.loads((unblinded / "registry.json").read_text())
    assert [(r["path"], r["value"]) for r in reg["rows"]] == A.numbers(v)
    assert {r["label"] for r in reg["rows"]} <= set(A.LABELS) and all(r["script"] == A.SCRIPT for r in reg["rows"])
    assert "sealed/window_nll_confirm.jsonl" in reg["input_sets"]["CONFIRMATORY"]
    assert "sealed/window_nll_confirm.jsonl" not in reg["input_sets"]["DISCOVERY"]
    assert [f["figure"] for f in reg["figures"]] == list(N6.FIGURES)
    assert reg["verdict.json"] == A.sha256_file(unblinded / "verdict.json")
    row = {r["path"]: r["label"] for r in reg["rows"]}
    assert row["numbers.stats.R.theta"] == "CONFIRMATORY" and row["numbers.delta"] == "DISCOVERY"
    assert row["families.haar.F.c[0]"] == "EXPLORATORY" and row["families.rt.D.c[0]"] == "DISCOVERY"


def test_figures_raise_on_missing_elements(unblinded, tmp_path):
    """N6 draws F1–F5 as PNG and PDF from verdict.json, and raises naming the figure and the element when a
    required element (here F1's null, then the footer's thresholds sha256) is missing."""
    files = N6.render(unblinded / "verdict.json", tmp_path / "ok")
    assert [p.rsplit("/", 1)[1] for p in files] == [f"{f}.{e}" for f in N6.FIGURES for e in ("pdf", "png")]
    v = json.loads((unblinded / "verdict.json").read_text())
    v["figures"]["F1"]["null"] = None
    (tmp_path / "v1.json").write_text(json.dumps(v))
    with pytest.raises(ValueError, match=r"F1: required elements missing from verdict.json: \['null'\]"):
        N6.render(tmp_path / "v1.json", tmp_path / "bad")
    v = json.loads((unblinded / "verdict.json").read_text())
    v["provenance"]["thresholds_sha256"] = None
    (tmp_path / "v2.json").write_text(json.dumps(v))
    with pytest.raises(ValueError, match="thresholds_sha256 is missing"):
        N6.render(tmp_path / "v2.json", tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


def test_figures_q14_selection_and_g14pre(unblinded, tmp_path):
    """Session 2 (§9.6 step 7): with θ_R not formed, F1 raises; `only` checks and draws the named figures alone,
    `prefix` names their files, and F5 draws G14-PRE when verdict.json → preflight carries it."""
    v = json.loads((unblinded / "verdict.json").read_text())
    v["figures"]["F1"].update(claim=None, number=None, interval=None)
    v["preflight"]["G14-PRE"] = {"value": {"ppl_rel_tol": 0.001}, "pass": True}
    v["figures"]["F5"].update(number=6.1854, interval=[6.1808, 6.1931],
                              null={"gb3_ppl_none": 6.1869, "rel_by_arm": {"none": 2.4e-4, "topsigma32": 6.7e-4}})
    (tmp_path / "q14.json").write_text(json.dumps(v))
    with pytest.raises(ValueError, match=r"F1: required elements missing"):
        N6.render(tmp_path / "q14.json", tmp_path / "all")
    files = N6.render(tmp_path / "q14.json", tmp_path / "some", only=("F2", "F5"), prefix="q14_")
    assert [p.rsplit("/", 1)[1] for p in files] == ["q14_F2.pdf", "q14_F2.png", "q14_F5.pdf", "q14_F5.png"]
    assert sorted(x.name for x in (tmp_path / "some").iterdir()) == [p.rsplit("/", 1)[1] for p in files]


def test_topup_pools_draws(tmp_path):
    """§6.5, §9.4 step 7: a top-up run with RT slots 40–59 pools into 60 RT draws and 40 for the other families on
    D and on F, the power figures are rewritten at the pooled D, and G-CROSSJOB passes; each pooled draw's ratio
    is taken against its own run's band (here 0.4% costlier on D than the decision run's), and θ_R and sd(ln r_d)
    are formed from those ratios; a top-up whose band cost on D is 1% off is not pooled and G-CROSSJOB fails."""
    r2 = _run(tmp_path)
    A.discovery(r2, quiet=True)
    alone = json.loads((r2 / "thresholds.json").read_text())
    r4 = tmp_path / "r4"
    A.build_topup(r4, "rt", offset=40, s=0.30, band_scale=1.004)
    sha, disc = A.discovery(r2, [r4], quiet=True)
    th = json.loads((r2 / "thresholds.json").read_text())
    assert {s: th["families"][s]["D"] for s in "EMRT"} == {"E": 40, "M": 40, "R": 60, "T": 40}
    assert disc["gates"]["G-DRAWS:R"]["value"] == {"valid": 60, "planned": 60} and disc["gates"]["G-CROSSJOB"]["pass"]
    rt, cb2, cb4 = disc["families"]["rt"], disc["arms"]["band"]["c"], disc["topups"][0]["c_D_band"]
    assert cb4 / cb2 == pytest.approx(1.004, rel=1e-9)
    assert rt["r"][0] == pytest.approx(rt["c"][0] / cb2, rel=1e-12)
    assert rt["r"][40] == pytest.approx(rt["c"][40] / cb4, rel=1e-12)
    lr = [math.log(rt["r"][i]) for i in rt["used"]]
    assert disc["statistics"]["R"]["theta"] == pytest.approx(math.exp(sum(lr) / len(lr)), rel=1e-12)
    assert rt["s"] == pytest.approx(statistics.stdev(lr), rel=1e-12)
    s = th["families"]["R"]["s"]
    assert s > alone["families"]["R"]["s"]
    assert th["p_control_rule_at_1"] == pytest.approx(R.power_figures(s, 60, R.DELTA0)["p_control_rule_at_1"])
    assert th["p_control_rule_at_1"] != alone["p_control_rule_at_1"] and th["power_E"] == alone["power_E"]
    journal = A._journal_repo(tmp_path)
    A.commit_sha(journal, "pooled", sha)
    v = A.unblind(r2, sha, [r4], journal=journal, quiet=True)
    assert len(v["families"]["rt"]["F"]["used"]) == 60 and len(v["families"]["em"]["F"]["used"]) == 40
    assert v["families"]["rt"]["F"]["arms"][59] == "rt_s59" and v["label"] == "CONTROL-RULE"
    r4b = tmp_path / "r4b"
    A.build_topup(r4b, "rt", offset=40, band_scale=1.01)
    _, disc = A.discovery(r2, [r4b], quiet=True)
    assert not disc["gates"]["G-CROSSJOB"]["pass"] and disc["topups"][0]["counts"] is False
    assert disc["gates"]["G-DRAWS:R"]["value"] == {"valid": 40, "planned": 40}
    assert math.isclose(disc["topups"][0]["crossjob"], math.log(1.01), rel_tol=1e-6)


def test_hash_set_ignores_unsynced_arrays(tmp_path):
    """The §9.4 step 2 and §9.5 step 1 syncs leave out banks.npz and grams_c.npz: the run-file hash set that
    discovery records and unblind checks is the same with or without them; any other new file changes it."""
    d = _run(tmp_path)
    before = A.input_hashes(d)
    for name in ("banks.npz", "grams_c.npz"):
        (d / name).write_bytes(b"array")
    assert A.input_hashes(d) == before
    (d / "other.npz").write_bytes(b"array")
    assert set(A.input_hashes(d)) - set(before) == {"other.npz"}


def test_windows_follow_n_construct(tmp_path):
    """SPEC §0.4 P7: C and D come from env.json → args.n_construct, never a fixed 32. At 64, D is windows 64–97:
    the band's c_D is its mean Y over 64–97, not over 32–97; a top-up built on a different C is refused."""
    d = tmp_path / "c64"
    A.build_synthetic(d, {"edits": [lambda st: st["env"]["args"].update(n_construct=64)]})
    _, disc = A.discovery(d, quiet=True)
    assert disc["windows"] == {"C": "0-63", "D": "64-97", "G-ID1/3": "0-97"}
    y = np.asarray(A.Y_of(A.read_nll(d / "window_nll_rd.jsonl"), A.R_WIN)["band"])
    assert disc["arms"]["band"]["c"] == pytest.approx(float(y[64:].mean()), rel=1e-12)
    assert abs(disc["arms"]["band"]["c"] / float(y[32:].mean()) - 1) > 1e-3
    r4 = tmp_path / "r4"
    A.build_topup(r4, "rt", offset=40)
    with pytest.raises(ValueError, match="n_construct 32 differs from the decision run's 64"):
        A.discovery(d, [r4], quiet=True)


def test_topup_run_alone_is_refused(tmp_path):
    """A top-up directory has no preflight arms, positive controls or other families: as --run-dir it is refused."""
    r4 = tmp_path / "r4"
    A.build_topup(r4, "rt", offset=40)
    with pytest.raises(ValueError, match="is a top-up run .* pass it as --topup-run-dir"):
        A.discovery(r4, quiet=True)


def test_pooled_x_rt_and_delta_m_are_within_run():
    """§6.5: a pooled top-up draw enters x_rt and Δ_M against its own run's comparator, as its ratio does:
    x_rt = ln(c_d · c(band) / c_own(band)) = x_band + ln r_d, and its Δ_M term is c_d − c_own(band_mean); the
    decision run's own draws enter as their costs, unchanged."""
    windows = list(range(32, 44))
    w = np.arange(len(windows))
    shape = 1 + 0.2 * np.sin(w)
    Y = {"band": 0.15 * shape, "band_mean": 0.02 * shape}
    for s in range(4):
        for fam, lvl in (("rt", 0.15), ("em", 0.45), ("emt", 0.45), ("em_mean", 0.03)):
            Y[f"{fam}_s{s}"] = lvl * (1 + 0.05 * s) * shape
    own = {"rt_s3": 0.16 * shape, "em_mean_s3": 0.05 * shape}            # slot 3 is pooled from a top-up run
    rows = {a: {"nll": {x: 1000.0 for x in windows}, "ntok": {x: 511 for x in windows}} for a in Y}
    idx = A.boot_index(len(windows))
    fams = {f: A.family_split(f, Y, rows, windows, [True] * 4, 4, idx, [False] * 4, own if f in ("rt", "em_mean")
                              else {}) for f in ("em", "em_mean", "rt", "emt")}
    arms = {a: {"c": float(Y[a].mean())} for a in ("band", "band_mean")}
    st = A.stats_of(fams, arms, fires=True)
    c = {a: float(Y[a].mean()) for a in Y}
    cb, cm = c["band"], c["band_mean"]
    assert st["x_rt"][:3] == [math.log(c[f"rt_s{s}"]) for s in range(3)]
    assert st["x_rt"][3] == pytest.approx(math.log(cb) + math.log(fams["rt"]["r"][3]), rel=1e-12)
    assert fams["rt"]["r"][3] == pytest.approx(c["rt_s3"] / float(own["rt_s3"].mean()), rel=1e-12)
    d = [c[f"em_mean_s{s}"] - cm for s in range(3)] + [c["em_mean_s3"] - float(own["em_mean_s3"].mean())]
    assert st["Delta_M"]["mean"] == pytest.approx(statistics.mean(d), rel=1e-12)
    half = st["Delta_M"]["hi"] - st["Delta_M"]["mean"]
    assert half == pytest.approx(R._t(R.ALPHA, 4) * statistics.stdev(d) / 2, rel=1e-9)
