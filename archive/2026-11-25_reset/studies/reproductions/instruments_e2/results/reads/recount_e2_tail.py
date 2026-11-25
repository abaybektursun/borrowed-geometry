"""READ_e2: does the rep flag mark loops? A line-level check on each answer's last 3,000 characters: tail_loop when one stripped line of
at least 15 non-space characters occurs 3 or more times there. Cross-tabulated against the rep flag and the stop reason (EOS or cap),
per arm; R under tail_loop as a second readout. Own code; writes recount_e2_tail.json beside this file.
Calibration: the same check on the answers' first 3,000 characters (where loops are rare) is reported as its false-positive floor."""
import json
import pathlib
from collections import Counter

import numpy as np

BANK = pathlib.Path("/Users/abaybektursun/projects/interp_research/studies/instruments/results/e2/bank")
OUT = pathlib.Path(__file__).resolve().parent / "recount_e2_tail.json"
ARMS = ["base", "E", "D", "A", "P16", "P64", "P256", "R_norm", "R_KL"]


def line_loop(s):
    ls = [x.strip() for x in s.split("\n")]
    ls = [x for x in ls if len(x.replace(" ", "")) >= 15]
    c = Counter(ls)
    return bool(c) and max(c.values()) >= 3


def main():
    out, tl = {}, {}
    for a in ARMS:
        rows = sorted((json.loads(l) for l in open(BANK / f"gen_{a}/generations/{a}.jsonl")), key=lambda r: r["problem_index"])
        rep = np.array([r["rep"] for r in rows])
        eos = np.array([r["eos"] for r in rows])
        tail = np.array([line_loop(r["text"][-3000:]) for r in rows])
        head = np.array([line_loop(r["text"][:3000]) for r in rows])
        tl[a] = tail.astype(float)
        out[a] = {"rep": int(rep.sum()), "tail_loop": int(tail.sum()), "head_loop_floor": int(head.sum()),
                  "rep_and_eos": int((rep & eos).sum()), "rep_capped_no_tail_loop": int((rep & ~eos & ~tail).sum()),
                  "norep_capped_tail_loop": int((~rep & ~eos & tail).sum()), "norep_capped_no_tail_loop": int((~rep & ~eos & ~tail).sum()),
                  "eos_total": int(eos.sum()), "acc_and_eos": int(sum(r["accuracy"] and r["eos"] for r in rows)), "acc_total": int(sum(r["accuracy"] for r in rows)),
                  "examples_rep_capped_no_tail_loop": [int(rows[i]["problem_index"]) for i in np.flatnonzero(rep & ~eos & ~tail)[:6]],
                  "examples_rep_and_eos": [int(rows[i]["problem_index"]) for i in np.flatnonzero(rep & eos)[:6]],
                  "examples_norep_capped_tail_loop": [int(rows[i]["problem_index"]) for i in np.flatnonzero(~rep & ~eos & tail)[:6]]}
    M = np.random.default_rng(1).integers(0, 300, (2000, 300))
    for a in ARMS[1:]:
        d = tl["base"] - tl[a]
        out[a]["R_tail_loop"] = [round(float(d.mean()), 4), [round(float(np.percentile(d[M].mean(1), q)), 4) for q in (2.5, 97.5)]]
    for name, x, y in (("R4_tail_E_minus_D", "E", "D"), ("R6_tail_KL_minus_norm", "R_KL", "R_norm"), ("R3_tail_P64_minus_D", "P64", "D")):
        d = (tl["base"] - tl[x]) - (tl["base"] - tl[y])
        out[name] = [round(float(d.mean()), 4), [round(float(np.percentile(d[M].mean(1), q)), 4) for q in (2.5, 97.5)]]
    q = (tl["base"] - tl["P64"])[M].mean(1) / (tl["base"] - tl["E"])[M].mean(1)
    out["R2_tail_Q"] = [round(float((tl["base"] - tl["P64"]).mean() / (tl["base"] - tl["E"]).mean()), 3), [round(float(np.percentile(q, p)), 3) for p in (2.5, 97.5)]]
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
