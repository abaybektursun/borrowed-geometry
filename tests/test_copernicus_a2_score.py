"""§14.2 dry-run gate for the CO-A2 SCORER — weight-free, with both substantive outcomes planted.

The scorer decides a primary. Its first draft would have raised KeyError at the very last step,
because `a2_verdict` reads `above_net`/`inside_net` at the top level of a ladder entry while the
builder nested them under S_net/S_path. That is exactly the class of bug a synthetic artifact
catches for free and a real run catches after hours of GPU.

    python3 -m pytest tests/test_copernicus_a2_score.py -q
"""
import numpy as np
import pytest

from infra.aws_pg.jobs import copernicus_a2_score as S
from infra.pg import copernicus_core as C

BANKS = ["core32", "anti32", "topsigma32", "bottomsigma32", "complement32",
         "haar32_s0", "haar32_s1", "haar32_s2"]
SEEDS = [1337, 1338, 1339]


def _row(arm, kind, seed, ppl, s_net, s_path, core_delivery=1.0, *, disp=1.0, lev=0.3,
         spear=0.99, others=1.0):
    delivery = {b: (core_delivery if b == "core32" else others) for b in BANKS}
    return {"arm": arm, "kind": kind, "seed": seed, "ppl": ppl, "task_loss": 1.0,
            "S_net": s_net, "S_path": s_path,
            "delivery_net": delivery, "delivery_path": delivery,
            "vhat": {"n_checkpoints": 3, "spearman_mean": spear,
                     "dispersion_core_mean": disp, "leverage_share_core_mean": lev}}


def _thresholds():
    return {"admissibility": {
        "dispersion_band": {"lo": 0.9, "hi": 1.1}, "leverage_share_band": {"lo": 0.25, "hi": 0.35},
        "spearman_band": {"lo": 0.95, "hi": 1.0}}}


def _anchor(unrot=1.0, had=2.0):
    rows = []
    for g, v in (("unrotated", unrot), ("hadamard", had)):
        for i, s in enumerate(SEEDS):
            rows.append({"bank": "core32", "gauge": g, "seed": s,
                         "delivery_ratio": v * (1.0 + 0.01 * i)})
    return rows


def _artifact(*, hadamard_S, ladder_S_at, hadamard_admissible=False):
    """A synthetic A2 artifact. `ladder_S_at(ppl)` places each ladder point's release signature,
    so a test can put hadamard above or inside the relationship the ladders describe."""
    rows = []
    for s in SEEDS:
        rows.append(_row("unrotated", "unrotated", s, 20.0, ladder_S_at(20.0), ladder_S_at(20.0)))
    for s in SEEDS:
        rows.append(_row("hadamard", "hadamard", s, 30.0, hadamard_S, hadamard_S,
                         core_delivery=2.0,
                         disp=(1.0 if hadamard_admissible else 5.0),
                         spear=(0.99 if hadamard_admissible else 0.2)))
    for mech, vals in (("lr", [22.0, 26.0, 34.0, 38.0]), ("noise", [24.0, 28.0, 32.0, 36.0])):
        for v in vals:
            for s in SEEDS:
                rows.append(_row(f"{mech}:{v}", mech, s, v, ladder_S_at(v), ladder_S_at(v)))
    return {"rows": rows, "banks": BANKS}


def test_planted_mechanism_clean():
    """Hadamard sits far ABOVE a tight ladder relationship, on both delivery definitions, and the
    3-vs-3 permutation separates completely."""
    art = _artifact(hadamard_S=5.0, ladder_S_at=lambda p: 0.001 * p)
    res = S.assess(art, _thresholds(), _anchor(had=2.0))
    assert res["anchor"]["ok"] is True
    assert res["admissibility"]["hadamard"]["ok"] is False       # the positive control fails, good
    assert res["verdict"] == C.A2_MECHANISM_CLEAN, res["verdict_detail"]
    assert res["permutation"]["complete_separation"] is True
    for m in ("lr", "noise"):
        assert res["ladders"][m]["brackets"] and res["ladders"][m]["above_net"]


def test_planted_degradation_driven():
    """Hadamard sits ON the ladder relationship: its release is what that much damage predicts."""
    line = lambda p: 0.1 * p
    art = _artifact(hadamard_S=line(30.0), ladder_S_at=line)
    res = S.assess(art, _thresholds(), _anchor(had=2.0))
    assert res["verdict"] == C.A2_DEGRADATION_DRIVEN, res["verdict_detail"]
    assert res["ladders"]["lr"]["inside_net"] is True


def test_void_when_the_validity_gate_cannot_fail():
    """An admissible hadamard means the gate does not discriminate — VOID, never a free pass."""
    art = _artifact(hadamard_S=5.0, ladder_S_at=lambda p: 0.001 * p, hadamard_admissible=True)
    res = S.assess(art, _thresholds(), _anchor(had=2.0))
    assert res["verdict"] == C.VOID_INSTRUMENT and "positive control" in res["verdict_reason"]
    assert "ladders" not in res


def test_coverage_impossible_when_no_ladder_brackets():
    """Every ladder point below hadamard's ppl: nothing brackets, so the contrast cannot decide —
    and COVERAGE-IMPOSSIBLE must outrank the substantive branches even though the permutation
    would have separated."""
    rows = []
    for s in SEEDS:
        rows.append(_row("unrotated", "unrotated", s, 20.0, 0.02, 0.02))
        rows.append(_row("hadamard", "hadamard", s, 99.0, 5.0, 5.0, core_delivery=2.0,
                         disp=5.0, spear=0.2))
    for v in (21.0, 22.0, 23.0, 24.0):
        for s in SEEDS:
            rows.append(_row(f"lr:{v}", "lr", s, v, 0.02, 0.02))
    res = S.assess({"rows": rows, "banks": BANKS}, _thresholds(), _anchor(had=2.0))
    assert res["verdict"] == C.COVERAGE_IMPOSSIBLE
    assert res["ladders"]["lr"]["brackets"] is False


def test_anchor_failure_voids_before_anything_else():
    art = _artifact(hadamard_S=5.0, ladder_S_at=lambda p: 0.001 * p)
    res = S.assess(art, _thresholds(), _anchor(unrot=50.0, had=90.0))   # nothing reproduces
    assert res["anchor"]["ok"] is False and res["verdict"] == C.VOID_INSTRUMENT


def test_ladder_entries_expose_the_keys_the_verdict_reads():
    """The regression that motivated this file: a2_verdict reads these at the TOP level."""
    art = _artifact(hadamard_S=5.0, ladder_S_at=lambda p: 0.001 * p)
    res = S.assess(art, _thresholds(), _anchor(had=2.0))
    for m, L in res["ladders"].items():
        for key in ("admissible", "brackets", "pi_ok", "above_net", "above_path",
                    "inside_net", "inside_path"):
            assert key in L, f"ladder {m} is missing {key}"


def test_void_for_confound_removes_a_whole_battery_riser():
    """An arm whose ENTIRE eight-bank battery rose is a global-motion artifact and must not sit
    on a ladder as if it were a dose point."""
    art = _artifact(hadamard_S=5.0, ladder_S_at=lambda p: 0.001 * p)
    for r in art["rows"]:
        if r["arm"] == "lr:26.0":
            r["delivery_net"] = {b: 9.0 for b in BANKS}
    res = S.assess(art, _thresholds(), _anchor(had=2.0))
    assert "lr:26.0" in res["void_for_confound"]
    assert "lr:26.0" not in res["ladders"]["lr"]["arms"]


def test_depth_gate_planted_and_null():
    """CO-B3: PLANTED interior release fires; a uniform field does not."""
    def rows(interior_release):
        out = []
        for sd in SEEDS:
            for L in range(18):
                rel = interior_release if 1 <= L <= 16 else 0.0
                out.append({"arm": "unrotated", "seed": sd, "bank": "core32", "layer": L,
                            "delivery_ratio": 1.0})
                out.append({"arm": "hadamard", "seed": sd, "bank": "core32", "layer": L,
                            "delivery_ratio": 1.0 + rel})
        return out
    assert S.depth_gate(rows(0.5))["fires"] is True
    assert S.depth_gate(rows(0.0))["fires"] is False
    assert S.depth_gate([])["fires"] is False


def test_by_arm_groups_rows():
    rows = [_row("a", "lr", 1, 1.0, 0.1, 0.1), _row("a", "lr", 2, 1.0, 0.1, 0.1),
            _row("b", "noise", 1, 1.0, 0.1, 0.1)]
    g = S.by_arm(rows)
    assert sorted(g) == ["a", "b"] and len(g["a"]) == 2


# ---------------------------------------------------------------------------
# §2.2's ONE bisection extension
# ---------------------------------------------------------------------------
def _run(arms_ppl, **meta):
    rows = []
    for arm, (kind, ppl, s) in arms_ppl.items():
        for sd in SEEDS:
            rows.append(_row(arm, kind, sd, ppl, s, s))
    return {"rows": rows, "banks": BANKS, "steps": 120, "reference_lr": 1e-5,
            "base_sha": "abc", **meta}


def test_extension_adds_only_the_new_arm_and_never_pools_replicates():
    primary = _run({"unrotated": ("unrotated", 19.5, -3.7), "hadamard": ("hadamard", 20.6, 0.0),
                    "lr:4e-5": ("lr", 19.9, -3.7)})
    ext = _run({"unrotated": ("unrotated", 19.6, -3.6), "hadamard": ("hadamard", 20.7, 0.1),
                "lr:8e-5": ("lr", 20.9, -3.6)})
    m = S.merge_extension(primary, ext)
    assert m["extension"]["added_arms"] == ["lr:8e-5"]
    assert m["extension"]["replicate_arms_not_pooled"] == ["hadamard", "unrotated"]
    # the reference arms keep exactly their original seed count — nothing was pooled in
    assert len([r for r in m["rows"] if r["arm"] == "unrotated"]) == len(SEEDS)
    assert len([r for r in m["rows"] if r["arm"] == "lr:8e-5"]) == len(SEEDS)


def test_extension_refuses_a_different_recipe():
    primary = _run({"unrotated": ("unrotated", 19.5, -3.7)})
    for bad in ({"steps": 200}, {"reference_lr": 3e-5}, {"base_sha": "zzz"}):
        ext = _run({"unrotated": ("unrotated", 19.5, -3.7), "lr:8e-5": ("lr", 20.9, -3.6)}, **bad)
        with pytest.raises(AssertionError, match="not the same recipe|disagrees"):
            S.merge_extension(primary, ext)


def test_extension_that_adds_nothing_fails_loud():
    primary = _run({"unrotated": ("unrotated", 19.5, -3.7), "lr:4e-5": ("lr", 19.9, -3.7)})
    with pytest.raises(AssertionError, match="no new arm"):
        S.merge_extension(primary, dict(primary))


def test_extension_can_turn_a_non_bracketing_ladder_into_a_bracketing_one():
    """The whole point of the frozen extension: one dose point past the endpoint."""
    line = lambda p: 0.001 * p
    primary = _artifact(hadamard_S=5.0, ladder_S_at=line)
    primary.update({"steps": 120, "reference_lr": 1e-5, "base_sha": "abc"})
    # strip the LADDER down to points below hadamard's ppl so nothing brackets — keeping the
    # reference arms, which is what the real CO-A2 run looked like
    primary["rows"] = [r for r in primary["rows"]
                       if r["kind"] in ("unrotated", "hadamard") or r["ppl"] <= 28.0]
    res0 = S.assess(primary, _thresholds(), _anchor(had=2.0))
    assert res0["verdict"] == C.COVERAGE_IMPOSSIBLE
    ext = _run({"unrotated": ("unrotated", 20.0, line(20.0)),
                "hadamard": ("hadamard", 30.0, 5.0),
                "lr:8e-5": ("lr", 40.0, line(40.0))})
    merged = S.merge_extension(primary, ext)
    res1 = S.assess(merged, _thresholds(), _anchor(had=2.0))
    assert res1["ladders"]["lr"]["brackets"] is True
    assert res1["verdict"] != C.COVERAGE_IMPOSSIBLE


def test_admissibility_record_does_not_collide_with_the_gate_api():
    """REGRESSION: Gates.record(name, ok, **evidence) owns the name `ok`, and the admissibility
    record carries its own `ok` key. Splatting it raised
    'got multiple values for argument ok' and killed the scorer AFTER the GPU run."""
    art = _artifact(hadamard_S=5.0, ladder_S_at=lambda p: 0.001 * p)
    adm = S.admissibility(S.by_arm(art["rows"]), _thresholds())
    assert "ok" in adm["hadamard"], "the record is expected to carry its own ok — that is the trap"
    renamed = {("hadamard_admissible" if k == "ok" else k): v for k, v in adm["hadamard"].items()}
    assert "ok" not in renamed

    class _Probe:
        def record(self, name, ok, **evidence):
            return name, ok, evidence
    # must not raise
    _Probe().record("a2_vhat_gate_fails_on_hadamard", not adm["hadamard"]["ok"], **renamed,
                    band="x")


def test_seed_band_contains_its_own_calibration_seeds():
    """THE DEFECT THE FIRST SCORING EXPOSED: a 2.5-97.5 quantile over 3 seeds lies strictly inside
    the observed range, so the reference arm fails its own band. An acceptance region must contain
    every calibration point by construction."""
    seeds = [170.3147, 248.9831, 159.9180]          # the real unrotated dispersion values
    stored = {"lo": 160.4378, "hi": 245.0497}       # the real (degenerate) quantile band
    assert not all(stored["lo"] <= v <= stored["hi"] for v in seeds), "fixture is not the defect"
    b = S.seed_band(seeds, stored)
    assert all(b["lo"] <= v <= b["hi"] for v in seeds)
    assert b["stored_quantile_band"] == [stored["lo"], stored["hi"]]
    assert "widened by its own width" in b["construction"]


def test_seed_band_falls_back_when_raw_values_are_absent():
    stored = {"lo": 1.0, "hi": 2.0}
    b = S.seed_band(None, stored)
    assert b["lo"] == 1.0 and b["hi"] == 2.0 and "no raw seed values" in b["construction"]


def test_reference_arm_is_admissible_under_the_corrected_band():
    """Self-consistency: whatever else the gate does, the arm the band was calibrated ON must pass
    it — otherwise every ladder loses its anchor point and the contrast dies for a reason that has
    nothing to do with the science."""
    art = _artifact(hadamard_S=5.0, ladder_S_at=lambda p: 0.001 * p)
    thr = {**_thresholds(),
           "vhat_dispersion_core": [1.0, 1.05, 0.95],
           "vhat_leverage_share_core": [0.30, 0.31, 0.29],
           "vhat_pairwise_spearman": [0.98, 0.99, 0.97]}
    adm = S.admissibility(S.by_arm(art["rows"]), thr)
    assert adm["unrotated"]["ok"] is True
    assert adm["hadamard"]["ok"] is False          # the positive control still fails
