#!/usr/bin/env python3
"""DEPTHOPEN — the paired per-frame comparison between two arms, which needs no "room".

WHY THIS EXISTS. SPEC §6 rule 1 compares an arm's shuffle against that arm's OWN margin, and both A0 and A3
landed in its `no room` branch: their seed floor is larger than their RGB ceiling, so nothing inside that
frame's dynamic range can be resolved as a fraction of it. That forbids saying "reads" or "does not read".

It does NOT forbid the question the arms were built to answer: **does opening the gate change what the depth
prefix does to the action?** Every arm ran the battery on the SAME 40 frames from POSTCHECK's pack, with the
same seeds and the same edits, so the effects are paired frame by frame and the comparison is a paired
difference rather than two independent ratios. The units are the checkpoint's own normalized pre-clip action
units, absolute — §9 of `CLAUDE.md`: report absolute scores, fractions of a thin margin hide the number.

The interval is a frame-bootstrap on the paired difference, the same resampling DEPTHANCHOR used, so a
difference is called only if resampling the frames keeps it on one side of zero.

    .pgvenv/bin/python scripts/depthopen_paired.py --results studies/depthopen/results --arms A0 A3
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Dict, List, Optional, Sequence

import numpy as np

CELLS = ("shuffle", "const", "remove", "seed", "ceiling", "ident")
N_BOOT = 2000
SEED = 20260910


def load_records(results: pathlib.Path, arm: str) -> List[Dict[str, object]]:
    """The battery's per-call records for one arm, from the newest attempt that has them."""
    hits = sorted(results.glob(f"arm/{arm}/*/out/r2_records_{arm}.json"))
    if not hits:
        raise FileNotFoundError(f"no r2_records_{arm}.json under {results}/arm/{arm}")
    return json.loads(hits[-1].read_text())


def per_frame(records: Sequence[Dict[str, object]], cell: str,
              key: str = "delta_norm_cont") -> Dict[str, float]:
    """Mean over that cell's variants per frame — the battery runs 4 shuffles and 3 seeds per frame."""
    by: Dict[str, List[float]] = {}
    for r in records:
        if r.get("cell") == cell and not r.get("edit_not_completed"):
            by.setdefault(str(r["frame_id"]), []).append(float(r[key]))
    return {f: float(np.mean(v)) for f, v in by.items()}


def paired(a: Dict[str, float], b: Dict[str, float], *, label: str,
           n_boot: int = N_BOOT, seed: int = SEED) -> Dict[str, object]:
    frames = sorted(set(a) & set(b))
    if len(frames) < 3:
        return {"cell": label, "verdict": "CANCELLED", "why": f"{len(frames)} shared frames"}
    x = np.array([a[f] for f in frames], dtype=np.float64)
    y = np.array([b[f] for f in frames], dtype=np.float64)
    d = x - y
    rng = np.random.default_rng([seed, len(frames)])
    idx = rng.integers(0, len(frames), size=(n_boot, len(frames)))
    boot = np.median(d[idx], axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"cell": label, "n_frames": len(frames),
            "arm_a_median": float(np.median(x)), "arm_b_median": float(np.median(y)),
            "paired_difference_median": float(np.median(d)),
            "ci95": [float(lo), float(hi)],
            "excludes_zero": bool(lo > 0 or hi < 0),
            "ratio_a_over_b": (float(np.median(x) / np.median(y))
                               if np.median(y) != 0 else None),
            "n_frames_a_larger": int(np.sum(d > 0))}


def compare(results: pathlib.Path, arm_a: str, arm_b: str) -> Dict[str, object]:
    ra, rb = load_records(results, arm_a), load_records(results, arm_b)
    out: Dict[str, object] = {"arm_a": arm_a, "arm_b": arm_b, "n_boot": N_BOOT, "cells": {}}
    for cell in CELLS:
        a, b = per_frame(ra, cell), per_frame(rb, cell)
        if not a or not b:
            continue
        out["cells"][cell] = paired(a, b, label=cell)
    # the question the arms were built for: does the gate change what REMOVING the prefix does?
    rem = out["cells"].get("remove") or {}
    shuf = out["cells"].get("shuffle") or {}
    out["headline"] = {
        "removing_the_prefix": {
            f"{arm_a}": rem.get("arm_a_median"), f"{arm_b}": rem.get("arm_b_median"),
            "paired_difference": rem.get("paired_difference_median"),
            "ci95": rem.get("ci95"), "excludes_zero": rem.get("excludes_zero")},
        "shuffling_the_grid": {
            f"{arm_a}": shuf.get("arm_a_median"), f"{arm_b}": shuf.get("arm_b_median"),
            "paired_difference": shuf.get("paired_difference_median"),
            "ci95": shuf.get("ci95"), "excludes_zero": shuf.get("excludes_zero")},
    }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="studies/depthopen/results")
    ap.add_argument("--arms", nargs=2, default=["A3", "A0"],
                    help="arm A and arm B; the difference is A minus B")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    results = pathlib.Path(args.results)
    payload = compare(results, args.arms[0], args.arms[1])
    out = pathlib.Path(args.out) if args.out else results / f"paired_{args.arms[0]}_vs_{args.arms[1]}.json"
    out.write_text(json.dumps(payload, indent=1))
    print(json.dumps(payload["headline"], indent=1))
    for cell, row in payload["cells"].items():
        if row.get("verdict") == "CANCELLED":
            print(f"{cell}: CANCELLED ({row['why']})")
            continue
        print(f"{cell:9s} {args.arms[0]}={row['arm_a_median']:.6f} {args.arms[1]}={row['arm_b_median']:.6f} "
              f"diff={row['paired_difference_median']:+.6f} "
              f"[{row['ci95'][0]:+.6f}, {row['ci95'][1]:+.6f}] "
              f"{'excludes 0' if row['excludes_zero'] else 'covers 0'} "
              f"({row['n_frames_a_larger']}/{row['n_frames']} frames larger)")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
