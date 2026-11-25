"""SPEC §8 T9 (amendment A13): per Arm A pole, how many of its harvest top-1000 positions lie inside the 16
collateral windows (global token index < 16 * 2048). Laptop only; banked arrays.

    python3 -I studies/neuronoff/plan/t9_overlap.py --out studies/neuronoff/plan/t9_collateral_overlap.json
"""
import argparse
import json
import pathlib

import numpy as np

HARVEST = pathlib.Path("/Users/abaybektursun/projects/interp_research-neurons-harvest/bank/neurons/w1")
DIRS = {"Q4B": "q4b/1/out/q4b", "G4": "g4/1/out/g4", "O7": "o7_t15/1/out/o7_t15"}
PLAN = pathlib.Path(__file__).parent
LIMIT = 16 * 2048


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = {}
    for m, d in DIRS.items():
        plan = json.loads((PLAN / f"plan_{m}.json").read_text())
        poles = json.loads((HARVEST / d / "poles/poles.json").read_text())
        tok = np.load(HARVEST / d / "poles/top1000.npz")["tok"]
        idx = {p: i for i, p in enumerate(poles)}
        rows = {p: int(((tok[idx[p]] >= 0) & (tok[idx[p]] < LIMIT)).sum())
                for p, v in plan["poles"].items() if v["arm"] == "A"}
        vals = np.array(list(rows.values()))
        out[m] = {"n_poles": len(rows), "n_poles_with_overlap": int((vals > 0).sum()), "max": int(vals.max()),
                  "median": float(np.median(vals)), "per_pole": rows}
        print(m, {k: v for k, v in out[m].items() if k != "per_pole"})
    pathlib.Path(a.out).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
