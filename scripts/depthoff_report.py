#!/usr/bin/env python3
"""DEPTHOFF — pool the four suites' banked rollouts and run the frozen rules once.

WHY THIS EXISTS AND THE PER-SUITE SUMMARY DOES NOT DECIDE ANYTHING. Each suite job banks 50 paired
episodes. At 50 pairs, even PERFECT agreement leaves a 7.1-point bound on the difference (the Wilson upper
bound on a 0-of-50 discordance rate), which is wider than the frozen 5-point margin. So a per-suite verdict
is `underpowered` by construction and must never be quoted. The margin is only decidable on the pooled 200.

    .pgvenv/bin/python scripts/depthoff_report.py --results studies/depthoff/results
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Dict, List

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from infra.pg import depthoff_rules as rules      # noqa: E402

CONDITIONS = ("ON", "ON2", "ZERO", "NOGEN")
BROKEN = "BROKEN"


def load_rows(results: pathlib.Path) -> List[Dict[str, object]]:
    """Every banked rollout row, newest run per suite wins. A suite that ran twice keeps only its latest
    prefix — but both are reported, because silently dropping a repeat is how DEPTHOPEN lost a comparison."""
    per_suite: Dict[str, pathlib.Path] = {}
    seen: Dict[str, List[str]] = {}
    for path in sorted(results.glob("loop/*/*/out/rollouts.json")):
        suite = path.parts[-4]
        seen.setdefault(suite, []).append(str(path))
        per_suite[suite] = path              # sorted, so the last is the highest-numbered attempt
    rows: List[Dict[str, object]] = []
    for suite, path in sorted(per_suite.items()):
        payload = json.loads(path.read_text())
        for r in payload:
            r["_source"] = str(path)
            rows.append(r)
    if len(seen) != len(per_suite) or any(len(v) > 1 for v in seen.values()):
        print(json.dumps({"note": "suites with more than one banked attempt", "attempts": seen}, indent=1))
    return rows


def pooled_outcomes(rows: List[Dict[str, object]]) -> Dict[str, object]:
    """Pair on (suite, task, episode) across conditions, keeping only fully-populated episodes."""
    by_cond: Dict[str, Dict[str, int]] = {}
    for r in rows:
        cond = str(r.get("condition") or r.get("arm"))
        pid = str(r.get("pair_id") or f"{r['suite']}/{r['task_id']}/ep{r.get('episode', 0)}")
        by_cond.setdefault(cond, {})[pid] = int(bool(r["success"]))
    present = [c for c in CONDITIONS if c in by_cond]
    common = None
    for c in present:
        keys = set(by_cond[c])
        common = keys if common is None else (common & keys)
    pair_ids = sorted(common or [])
    outcomes = {c: [by_cond[c][p] for p in pair_ids] for c in present}
    if BROKEN in by_cond:
        outcomes[BROKEN] = [by_cond[BROKEN][p] for p in sorted(by_cond[BROKEN])]
    dropped = {c: sorted(set(by_cond[c]) - set(pair_ids)) for c in present}
    return {"outcomes": outcomes, "pair_ids": pair_ids,
            "dropped_unpaired": {c: v for c, v in dropped.items() if v}}


def per_suite_rates(rows: List[Dict[str, object]]) -> Dict[str, object]:
    """Reported for the record and for the figures. NOT a verdict — see this file's docstring."""
    out: Dict[str, object] = {}
    suites = sorted({str(r["suite"]) for r in rows})
    for suite in suites:
        mine = [r for r in rows if r["suite"] == suite]
        out[suite] = {}
        for cond in sorted({str(x.get("condition") or x.get("arm")) for x in mine}):
            hits = [r for r in mine if (r.get("condition") or r.get("arm")) == cond]
            k = sum(1 for r in hits if r["success"])
            out[suite][cond] = rules.wilson(k, len(hits))
    return out


def latency(rows: List[Dict[str, object]]) -> Dict[str, object]:
    import numpy as np
    out: Dict[str, object] = {}
    for cond in sorted({str(r.get("condition") or r.get("arm")) for r in rows}):
        mine = [r for r in rows if (r.get("condition") or r.get("arm")) == cond]
        secs = [float(r["seconds"]) for r in mine]
        calls = [int((r.get("meta") or {}).get("calls") or 0) for r in mine]
        per_call = [s / k for s, k in zip(secs, calls) if k > 0]
        steps = [int(r.get("n_steps") or 0) for r in mine]
        out[cond] = {
            "episodes": len(mine),
            "median_seconds_per_episode": round(float(np.median(secs)), 2) if secs else None,
            "median_seconds_per_call": round(float(np.median(per_call)), 4) if per_call else None,
            "median_calls": int(np.median(calls)) if calls else None,
            "median_steps": int(np.median(steps)) if steps else None,
        }
    on = out.get("ON", {}).get("median_seconds_per_call")
    nogen = out.get("NOGEN", {}).get("median_seconds_per_call")
    if on and nogen:
        out["_depth_cost"] = {"on_seconds_per_call": on, "nogen_seconds_per_call": nogen,
                              "multiple": round(on / nogen, 3),
                              "saving_pct": round(100.0 * (on - nogen) / on, 2),
                              "why": "the inference cost of the depth block, measured. This lineage has "
                                     "quoted a 4.4x figure with no artifact behind it; this is the "
                                     "artifact, and it is a per-call wall-clock ratio on one L40S."}
    return out


def steps_to_success(rows: List[Dict[str, object]]) -> Dict[str, object]:
    """SPEC §3 R5: on pairs BOTH conditions complete, does the removal arm take longer to get there?"""
    import numpy as np
    by: Dict[str, Dict[str, Dict[str, int]]] = {}
    for r in rows:
        cond = str(r.get("condition") or r.get("arm"))
        pid = str(r.get("pair_id") or f"{r['suite']}/{r['task_id']}/ep{r.get('episode', 0)}")
        by.setdefault(cond, {})[pid] = {"success": int(bool(r["success"])),
                                        "steps": int(r.get("n_steps") or 0)}
    out: Dict[str, object] = {}
    on = by.get("ON", {})
    for cond in ("ON2", "ZERO", "NOGEN"):
        arm = by.get(cond, {})
        both = [p for p in on if p in arm and on[p]["success"] and arm[p]["success"]]
        if not both:
            out[cond] = None
            continue
        d = [arm[p]["steps"] - on[p]["steps"] for p in both]
        out[cond] = {"n_both_succeed": len(both),
                     "median_step_delta": float(np.median(d)),
                     "mean_step_delta": round(float(np.mean(d)), 2),
                     "on_median_steps": float(np.median([on[p]["steps"] for p in both])),
                     "arm_median_steps": float(np.median([arm[p]["steps"] for p in both]))}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="studies/depthoff/results")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    results = pathlib.Path(args.results)
    rows = load_rows(results)
    if not rows:
        raise SystemExit(f"no banked rollouts under {results}/loop/*/*/out/rollouts.json")

    paired = pooled_outcomes(rows)
    outcomes = paired["outcomes"]
    report: Dict[str, object] = {
        "n_rows": len(rows),
        "suites": sorted({str(r["suite"]) for r in rows}),
        "n_paired_episodes": len(paired["pair_ids"]),
        "dropped_unpaired": paired["dropped_unpaired"],
        "pooled_rates": {c: rules.wilson(sum(v), len(v)) for c, v in outcomes.items()},
        "per_suite_rates_NOT_A_VERDICT": per_suite_rates(rows),
        "latency": latency(rows),
        "steps_to_success": steps_to_success(rows),
    }
    if "ON" in outcomes and "ON2" in outcomes and paired["pair_ids"]:
        report["decided"] = rules.decide(outcomes)
        report["headline"] = report["decided"]["headline"]
    else:
        report["decided"] = {"verdict": "not_decidable_yet",
                             "why": "pooled ON and ON2 are both needed"}

    out_path = pathlib.Path(args.out) if args.out else results / "verdict.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=1))
    # the console print stays small: the headline, the gates, and the cost
    print(json.dumps({"n_paired_episodes": report["n_paired_episodes"],
                      "pooled_rates": report["pooled_rates"],
                      "headline": report.get("headline"),
                      "gates": {k: v["verdict"] for k, v in
                                (report.get("decided", {}).get("gates") or {}).items()
                                if isinstance(v, dict) and "verdict" in v},
                      "depth_cost": report["latency"].get("_depth_cost"),
                      "written": str(out_path)}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
