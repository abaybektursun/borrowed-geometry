#!/usr/bin/env python3
"""M-B1's row-vs-input distinctness, per matrix type, computed from the banked gates.

WHY THIS IS A SCRIPT. M-B1's answer depends on the matrix type, its evidence is spread across five
prefixes and TWO gate spellings (the unscoped pre-M-D105 name and the scoped `__<types>` one), and
the arm-level boolean it used to carry was a pooled statistic that disagrees with its own per-type
payload. A table assembled by hand from numbers read off a log is exactly what this program forbids
for baselines, and there is no reason the rule should be weaker here.

The threshold is the job's own frozen `SAME_OBJECT` (0.8), read from each gate row rather than
restated here, so this script cannot silently disagree with the instrument that produced the number.

Run:  PYTHONPATH=. python3 scripts/mercator_b1_types.py --research-dir studies/.../research
"""
import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

GATE_STEM = "b1_row_side_is_distinct_from_input_side"
# The decoder's seven matrices. Named here so "how many types were measured" is counted against the
# real denominator: the first version of this script printed "6 of 6 measured" and then listed
# gate_proj as missing, because it counted what it found instead of what exists.
ALL_TYPES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def main():
    ap = argparse.ArgumentParser(description="M-B1 per-type distinctness table")
    ap.add_argument("--research-dir", required=True)
    a = ap.parse_args()
    rd = pathlib.Path(a.research_dir)
    cache = rd / ".mercator_report_cache"

    rows, pooled = {}, []
    for g in sorted(cache.rglob("gates.json")):
        try:
            d = json.loads(g.read_text()) or {}
        except json.JSONDecodeError:
            continue
        for name, v in d.items():
            if not (isinstance(v, dict) and name.startswith(GATE_STEM)):
                continue
            per_type = v.get("per_type") or {}
            thr = v.get("threshold")
            rel = g.relative_to(cache)
            pooled.append({"gate": name, "prefix": rel.parts[0],
                           "ok": v.get("ok"), "spearman": v.get("spearman"),
                           "n_cells": v.get("n_cells"), "types": sorted(per_type)})
            for t, rho in per_type.items():
                # A type measured twice keeps the LAST write; the runs are disjoint by type, so in
                # practice each type appears once and a collision would be a real duplicate worth
                # seeing rather than silently averaging.
                if t in rows and abs(rows[t]["rho"] - float(rho)) > 1e-12:
                    print(f"  NOTE {t} appears twice with different rho: "
                          f"{rows[t]['rho']} and {rho}", file=sys.stderr)
                rows[t] = {"rho": float(rho), "threshold": thr, "gate": name,
                           "path": str(g.relative_to(cache))}

    print(f"M-B1 row-vs-input distinctness, {len(rows)} of {len(ALL_TYPES)} decoder matrix "
          f"types measured\n")
    print(f"  {'type':11s} {'spearman':>9s}  {'threshold':>9s}  verdict")
    for t, r in sorted(rows.items(), key=lambda kv: kv[1]["rho"]):
        thr = r["threshold"]
        verdict = ("distinct" if thr is not None and abs(r["rho"]) < thr else "NOT distinct")
        print(f"  {t:11s} {r['rho']:+9.4f}  {thr if thr is not None else '?':>9}  {verdict}")
    missing = sorted(set(ALL_TYPES) - set(rows))
    if missing:
        print(f"\n  NOT MEASURED: {missing}")

    print("\n  arm-level gate rows as banked (the pooled statistic each run gated on):")
    for p in pooled:
        print(f"    {p['prefix']:22s} {p['gate'][len(GATE_STEM):] or '(unscoped)':12s} "
              f"ok={str(p['ok']):5s} pooled_rho={p['spearman']:+.4f} n_cells={p['n_cells']} "
              f"types={p['types']}")
    print("\n  The pooled row is NOT the per-type story: the attention run gates on a pooled rho "
          "that\n  disagrees in sign with three of the four types it pools (M-D105).")

    (rd / "mercator_b1_types.json").write_text(
        json.dumps({"per_type": rows, "arm_level_rows": pooled}, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
