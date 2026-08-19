"""MENDEL completion report — the 23-row roster, rendered from artifacts.

The charter's contract: "every report's first line = run/unrun/parked over the FULL 23-row roster
(19 arms + 4 gates)". This renders that line and the table beneath it from `mendel_arms.tsv` plus
whatever per-arm `mendel/*_metrics.json` files exist — never from prose, and never from a number
typed into a document by hand.

An arm marked BANKED whose metrics file is missing, or whose banked verdict disagrees with the
ledger row, is a DEFECT and is reported as one rather than rendered smoothly. That check is the
whole reason this is a script and not a markdown file.

Usage:
    python3 scripts/mendel_report.py                       # print the report
    python3 scripts/mendel_report.py --json                # machine-readable
    python3 scripts/mendel_report.py --write               # also write the completion report json
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

R = ROOT / "studies" / "lineage" / "paligemma1-pi0" / "research"
LEDGER = R / "mendel_arms.tsv"
BANKED = R / "mendel"
STATES = ("PLANNED", "BLOCKED", "RUNNING", "BANKED", "VOID", "PARKED")


def read_ledger() -> list:
    rows = []
    for line in LEDGER.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.split("\t")
        assert len(parts) == 7, f"malformed ledger row ({len(parts)} fields): {line!r}"
        arm, kind, item, wave, state, verdict, artifact = parts
        assert state in STATES, f"{arm}: unknown state {state!r}"
        rows.append({"arm": arm, "kind": kind, "item": item, "wave": wave,
                     "state": state, "verdict": verdict, "artifact": artifact})
    return rows


def banked_metrics(arm: str) -> dict | None:
    """The arm's own metrics.json, if it was banked into the research tree."""
    p = BANKED / f"{arm.lower().replace('-', '')}_metrics.json"
    if not p.exists():
        p = BANKED / f"{arm.lower()}_metrics.json"
    return json.loads(p.read_text()) if p.exists() else None


def audit(rows: list) -> dict:
    """Cross-check the ledger against the banked artifacts.

    Three defect classes, each of which has actually bitten a program in this repo:
      * an arm marked BANKED with no metrics file (a verdict with no artifact behind it)
      * a ledger verdict that disagrees with the artifact's own verdict field
      * a verdict token outside the arm's frozen set
    """
    from infra.pg import mendel_program as MP
    defects = []
    for r in rows:
        m = banked_metrics(r["arm"])
        if r["state"] == "BANKED" and m is None and not r["artifact"].startswith("results/"):
            defects.append({"arm": r["arm"], "defect": "BANKED but no metrics artifact banked",
                            "artifact_field": r["artifact"]})
            continue
        if m is None:
            continue
        if r["verdict"] not in ("-", m.get("verdict")):
            defects.append({"arm": r["arm"], "defect": "ledger verdict != artifact verdict",
                            "ledger": r["verdict"], "artifact": m.get("verdict")})
        if m.get("verdict"):
            allowed = tuple(MP.arm(r["arm"])["verdicts"]) + MP.UNIVERSAL_VERDICTS
            if m["verdict"] not in allowed:
                defects.append({"arm": r["arm"], "defect": "verdict outside the frozen set",
                                "verdict": m["verdict"], "allowed": list(allowed)})
    return {"n_defects": len(defects), "defects": defects}


def main():
    ap = argparse.ArgumentParser(description="MENDEL completion report")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()

    from infra.pg import mendel_program as MP
    rows = read_ledger()
    assert len(rows) == len(MP.ROSTER) == 23, \
        f"ledger has {len(rows)} rows, the registry has {len(MP.ROSTER)}, the charter says 23"
    assert {r["arm"] for r in rows} == set(MP.ROSTER), "ledger and registry disagree on the roster"

    counts = {s: sum(1 for r in rows if r["state"] == s) for s in STATES}
    run = counts["BANKED"] + counts["VOID"]
    unrun = counts["PLANNED"] + counts["RUNNING"]
    parked = counts["PARKED"] + counts["BLOCKED"]
    aud = audit(rows)
    doc = {"roster_size": len(rows), "run": run, "unrun": unrun, "parked_or_blocked": parked,
           "counts": counts, "rows": rows, "audit": aud}

    if a.json:
        print(json.dumps(doc, indent=2))
    else:
        print(f"MENDEL roster: {run} run · {unrun} unrun · {parked} blocked/parked "
              f"(of {len(rows)}: {MP.N_ARMS} arms + {MP.N_GATES} gates)")
        print()
        print(f"{'arm':<7}{'kind':<7}{'wave':<6}{'state':<9}verdict")
        for r in rows:
            print(f"{r['arm']:<7}{r['kind']:<7}{r['wave']:<6}{r['state']:<9}{r['verdict']}")
        if aud["defects"]:
            print(f"\nDEFECTS ({aud['n_defects']}):")
            for d in aud["defects"]:
                print("  " + json.dumps(d))
        else:
            print("\nledger/artifact audit: clean")

    if a.write:
        (R / "mendel_completion_report.json").write_text(json.dumps(doc, indent=2, sort_keys=True))
        print(f"\nwrote {R / 'mendel_completion_report.json'}")
    return 1 if aud["defects"] else 0


if __name__ == "__main__":
    sys.exit(main())
