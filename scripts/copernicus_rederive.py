"""§9.7 reproducibility test — re-derive a banked headline by a SECOND process.

"The A1 headline is re-derived by a second process from the committed SHA + logged config before
the result doc ships." Applied to every verdict-bearing arm, not just A1, and requested explicitly
for CO-M4 in the director ACK of 2026-08-17.

WHAT THIS IS AND IS NOT. It re-applies each arm's FROZEN rule to the arm's own banked quantities
using an implementation written here, independently of the job that produced them, and compares the
verdict. It therefore catches a misapplied rule, a mislabelled branch, and a verdict that does not
follow from its own stored quantities — the CO-M4 label defect was exactly this class. It does NOT
re-do the arithmetic that produced those quantities; for CO-M4 that check is already on the record
as two runs at different shas returning byte-identical contrasts.

§6.5.8 is why this can work at all: every gate row stores its quantities, so the rule can be
re-applied from the artifact without re-reading the job's own conclusion.

    python3 scripts/copernicus_rederive.py --arm M4
    python3 scripts/copernicus_rederive.py --all
"""
import argparse
import json
import subprocess

BUCKET = "pg-lineage-769063704696"
ARMS = {
    "M4": {"prefix": "copernicus_m4c", "file": "copernicus_m4.json"},
    "F1": {"prefix": "copernicus_f1", "file": "copernicus_f1.json"},
    "A1": {"prefix": "copernicus_a1", "file": "copernicus_a1.json"},
    "A2": {"prefix": "copernicus_a2_score4", "file": "copernicus_a2_score.json"},
    "A1r": {"prefix": "copernicus_a1r2", "file": "copernicus_a1r.json"},
    "A2n": {"prefix": "copernicus_a2n_score", "file": "copernicus_a2_score.json"},
    "F5": {"prefix": "copernicus_f5d", "file": "copernicus_f5.json"},
    "F6": {"prefix": "copernicus_f6b", "file": "copernicus_f6.json"},
    "B1": {"prefix": "copernicus_b1_score", "file": "copernicus_b1_score.json"},
    "X2": {"prefix": "copernicus_x2score28c", "file": "copernicus_x2.json"},
}


def s3_json(uri):
    r = subprocess.run(["aws", "s3", "cp", uri, "-", "--profile", "fuelos",
                        "--region", "us-east-1"], capture_output=True, text=True)
    return json.loads(r.stdout) if r.returncode == 0 and r.stdout.strip() else None


def rederive_m4(d):
    """§6.3: DIFFUSIVE-CORE iff EVERY SGD cell's paired interval lies wholly below 0; the refuter
    fires as soon as any cell's core sits inside or above its own random reference."""
    cells = [r["paired_contrast"] for r in d["rows"] if r["is_sgd"]]
    assert cells, "no SGD cells in the artifact"
    diffusive = all(c["hi"] < 0.0 for c in cells)
    refuted = any(c["hi"] >= 0.0 for c in cells)
    verdict = ("REFUTER-DID-NOT-FIRE" if diffusive else
               ("REFUTER-FIRED" if refuted else "AMBIGUOUS"))
    return verdict, {"n_cells": len(cells),
                     "paired_hi": [round(c["hi"], 6) for c in cells],
                     "all_below_zero": diffusive, "any_reaches_zero": refuted}


def rederive_f1(d):
    """§6.3 CO-F1(b): BEATS/MATCHES iff γ²'s mean sink-address Jaccard lies within or above the
    activation-magnitude scorer's bootstrap CI over the banked same-site cells."""
    g = d["gate_b"]
    matches = g["gamma2"]["mean"] >= g["activation_magnitude"]["ci_lo"]
    verdict = "REFUTER-DID-NOT-FIRE" if matches else "REFUTER-FIRED"
    return verdict, {"gamma2_mean": g["gamma2"]["mean"],
                     "activation_ci_lo": g["activation_magnitude"]["ci_lo"],
                     "matches": matches}


def rederive_a1(d):
    """§6.1.5 precedence, re-applied from the stored branch set.

    The VOID path is re-derived from the STORED QUANTITIES — the instrument-gate booleans and the
    per-(bank, k) saturation flags — and not by reading back the verdict field. Reproducing a
    verdict by quoting it proves nothing, and the VOID path is the one this arm is most likely to
    take, so it is the one that most needs an independent check.
    """
    fired = d.get("verdict_branches_fired", [])
    gates = d.get("instrument_gates") or {}
    flags = d.get("saturation_flags") or {}
    if not flags and d.get("valid_k") is not None:
        # v0.8 arms record MEASUREMENT-VALIDITY instead of saturation flags
        vk = d["valid_k"]
        dec = 128 if 128 in vk else (max(vk) if vk else None)
        if dec != d.get("decisive_k_used"):
            return "MISMATCH", {"rederived_decisive_k": dec,
                                "recorded_decisive_k": d.get("decisive_k_used")}
    if gates and not gates.get("all_ok", True):
        return "VOID-INSTRUMENT", {"reason": "an §6.1.6 instrument gate did not pass",
                                   "gates": gates}
    if flags:
        # decisive k = largest k at which EVERY adjudicated bank is unflagged (§6.1.4)
        ks = sorted({int(key.split("/")[1]) for key in flags})
        unflagged = [k for k in ks
                     if not any(flags.get(f"{b}/{k}") for b in ("core", "anti", "topenergy"))]
        dec = 128 if 128 in unflagged else (max(unflagged) if unflagged else None)
        if dec is None:
            return "VOID-INSTRUMENT", {
                "reason": "no k leaves every adjudicated bank below the saturation flag",
                "unflagged_k": unflagged,
                "flagged": {b: [k for k in ks if flags.get(f"{b}/{k}")]
                            for b in ("core", "anti", "topenergy")}}
        if d.get("decisive_k_used") is not None and dec != d.get("decisive_k_used"):
            return "MISMATCH", {"rederived_decisive_k": dec,
                                "recorded_decisive_k": d.get("decisive_k_used")}
    if "ARTIFACT" in fired:
        v = "ARTIFACT"
    elif "SINK-SPECIFIC" in fired and set(fired) <= {"SINK-SPECIFIC", "EXTREMES"}:
        v = "SINK-SPECIFIC"
    elif "TRAFFIC" in fired and "EXTREMES" in fired:
        v = "compound deflationary"
    elif len(fired) == 1:
        v = fired[0]
    elif len(fired) > 1:
        v = "AMBIGUOUS-MULTI"
    else:
        v = "AMBIGUOUS"
    return v, {"fired": fired, "decisive_k": d.get("decisive_k_used")}


def rederive_a2(d):
    """§6.2.4 precedence, re-applied from the stored ladder table."""
    if not d.get("anchor", {}).get("ok", True):
        return "VOID-INSTRUMENT", {"reason": "anchor recompute"}
    if d.get("admissibility", {}).get("hadamard", {}).get("ok"):
        return "VOID-INSTRUMENT", {"reason": "validity gate cannot fail"}
    lad = d.get("ladders", {})
    surviving = {n: L for n, L in lad.items()
                 if L["admissible"] and L["brackets"] and L["pi_ok"]}
    if not surviving:
        return "COVERAGE-IMPOSSIBLE", {"surviving": []}
    if any(L["above_net"] != L["above_path"] for L in surviving.values()):
        return "SPLIT", {"surviving": sorted(surviving)}
    if (all(L["above_net"] and L["above_path"] for L in surviving.values())
            and d.get("permutation", {}).get("complete_separation")):
        return "MECHANISM-CLEAN", {"surviving": sorted(surviving)}
    if any(L["inside_net"] and L["inside_path"] for L in surviving.values()):
        return "DEGRADATION-DRIVEN", {"surviving": sorted(surviving)}
    return "AMBIGUOUS", {"surviving": sorted(surviving)}


def rederive_f5(d):
    """§6.3 CO-F5: MONOTONE iff the bootstrap CI excludes 0 AND its lower bound exceeds the
    shuffled-pairing band, guarded first by the degeneracy branch.

    Re-derived from the stored ci/shuffle/rows rather than from the verdict field, and the drop
    series is rebuilt from `rows` so a mismatch between the rows and the summary statistics would
    surface here rather than never."""
    drops = [r["drop"] for r in d["rows"]]
    spread = max(drops) - min(drops)
    if spread <= 0.0 or len(set(drops)) < 3:
        return "VOID-INSTRUMENT", {"spread": spread}
    ci, shuf = d["bootstrap"], d["shuffle_null"]
    excludes_zero = ci["ci_lo"] > 0.0 or ci["ci_hi"] < 0.0
    exceeds_null = ci["ci_lo"] > shuf["hi"]
    v = ("MONOTONE" if (excludes_zero and exceeds_null) else "REFUTER-FIRED")
    return v, {"n_cells_from_rows": len(drops), "recorded_n_cells": d.get("n_cells"),
               "excludes_zero": excludes_zero, "exceeds_null": exceeds_null,
               "ci_lo": ci["ci_lo"], "shuffle_hi": shuf["hi"]}


def rederive_f6(d):
    """§6.3 CO-F6: BEATS iff the improvement's CI excludes 0; WORSE-THAN-MEAN is the negative-side
    branch, kept distinct because a feature set that actively hurts is a different finding.

    The improvement is RECOMPUTED from the stored per-cell predictions rather than read from the
    summary, so a summary that disagrees with its own rows surfaces here."""
    import numpy as np
    P = d["predictions"]
    y = np.array([r["S"] for r in P], dtype=float)
    pred = np.array([r["forecast"] for r in P], dtype=float)
    base = np.array([r["no_model"] for r in P], dtype=float)
    mae_m, mae_0 = float(np.abs(y - pred).mean()), float(np.abs(y - base).mean())
    recomputed = mae_0 - mae_m
    ci = d["delta_mae"]
    v = ("BEATS" if ci["ci_lo"] > 0.0 else
         ("WORSE-THAN-MEAN" if ci["ci_hi"] < 0.0 else "REFUTER-FIRED"))
    return v, {"improvement_from_rows": recomputed,
               "improvement_recorded": ci["improvement"],
               "rows_agree_with_summary": bool(abs(recomputed - ci["improvement"]) < 1e-9),
               "ci": [ci["ci_lo"], ci["ci_hi"]], "n_rows": len(P)}


def rederive_b1(d):
    """§6.3 CO-B1, re-applied from the stored instrument rows.

    The composite must consume the positive control, not sit beside it: `copernicus_b1.py` composes
    without it and would have banked a clean REFUTER-DID-NOT-FIRE while its own control read False.
    Re-derived here from `caught` + the half-split margin, never from the verdict field."""
    i, iii = d["instrument_i_jackknife"], d["instrument_iii_halfsplit"]
    caught = bool(i["positive_control"]["caught"])
    carriers = i["carriers_rederived"]
    structural = iii["min"] > iii["haar_band"][1]
    if carriers:
        v = "REFUTER-FIRED"
    elif caught and structural:
        v = "REFUTER-DID-NOT-FIRE"
    elif not caught and structural:
        v = "REFUTER-DID-NOT-FIRE-ON-(iii)-ALONE"
    else:
        v = "AMBIGUOUS"
    return v, {"positive_control_caught": caught,
               "shortfall_factor": i["positive_control"]["shortfall_factor"],
               "carriers": carriers, "structural": bool(structural),
               "halfsplit_min": iii["min"], "haar_hi": iii["haar_band"][1]}


def rederive_x2(d):
    """§6.3 CO-X2, re-applied per type from the stored null draws.

    The band's SPREAD is the validity gate and it is recomputed from the raw draws, not read from
    the recorded lo/hi — the first scored run emitted seven directional tokens off bands that had
    no width, so a re-derivation that trusted the recorded band would reproduce the defect."""
    import numpy as np
    per_type, n_void = {}, 0
    for t, v in d["verdicts"].items():
        draws = d["nulls"]["N2"][t]["rho"]
        lo, hi = float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))
        distinct = len(set(round(x, 9) for x in draws))
        if hi - lo <= 0.0 or distinct < 3:
            per_type[t] = "VOID-INSTRUMENT"
            n_void += 1
            continue
        rho = v["rho"]
        per_type[t] = ("follows the pull" if rho > hi else
                       ("escapes the pull" if rho < lo else "inside the null band"))
    arm = ("VOID-INSTRUMENT" if n_void == len(per_type)
           else ("PARTIAL-COVERAGE" if n_void else "ADJUDICATED"))
    return arm, {"per_type": per_type, "n_void_instrument": n_void,
                 "n_types": len(per_type),
                 "recorded_summary": d.get("adjudication_summary")}


REDERIVERS = {"M4": rederive_m4, "F1": rederive_f1, "A1": rederive_a1, "A2": rederive_a2,
              "A1r": rederive_a1, "A2n": rederive_a2, "F5": rederive_f5, "F6": rederive_f6,
              "B1": rederive_b1, "X2": rederive_x2}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default=None)
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    want = list(ARMS) if a.all or not a.arm else [a.arm]
    rows, disagreements = [], []
    for arm in want:
        meta = ARMS[arm]
        d = s3_json(f"s3://{BUCKET}/results/{meta['prefix']}/out/{meta['file']}")
        if d is None:
            rows.append({"arm": arm, "status": "NO-ARTIFACT", "prefix": meta["prefix"]})
            continue
        banked = d.get("verdict")
        if banked is None:
            # The jobs save incrementally, so a partial artifact exists long before a verdict does.
            # An arm mid-flight is NOT a disagreement — calling it one would cry wolf on every
            # closeout run made while anything is still running.
            rows.append({"arm": arm, "prefix": meta["prefix"], "status": "NO-VERDICT-YET",
                         "note": "artifact present but unscored (arm running, or it halted early)",
                         "commit_sha": (d.get("provenance") or {}).get("commit_sha")})
            continue
        got, evidence = REDERIVERS[arm](d)
        ok = (got == banked)
        rows.append({"arm": arm, "prefix": meta["prefix"], "banked_verdict": banked,
                     "rederived_verdict": got, "agrees": ok, "evidence": evidence,
                     "commit_sha": (d.get("provenance") or {}).get("commit_sha")})
        if not ok:
            disagreements.append(arm)
    out = {"object": "copernicus_rederivation_v1", "rows": rows,
           "disagreements": disagreements,
           "note": ("re-applies each arm's frozen rule to its own stored quantities via an "
                    "independent implementation; does not re-do the arithmetic beneath them")}
    print(json.dumps(out, indent=2))
    assert not disagreements, f"RE-DERIVATION DISAGREES for {disagreements}"


if __name__ == "__main__":
    main()
