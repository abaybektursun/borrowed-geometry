"""READ_e2 samples: 10 answers each for base, E and P64 (fixed problem indices), and the repetition-run audit of every rep-flagged
answer in those arms. Own code; reads the bank by absolute path; writes recount_e2_samples.json beside this file.

Run length at the onset: with the firing n-gram at p and period d, the number of consecutive positions j >= p with x[j] == x[j + d]
(the periodic run). A run that reaches the end of the answer, or covers at least 10 periods, is read as a loop; a run shorter than
4 periods in an answer whose n-gram does not recur later is a candidate for legitimate repetition (a list, a table), opened by hand.
READER NOTE: the run measure proved too strict (a loop whose lines vary by a token breaks the exact period within one period), so its
"kinds" are not used in READ_e2; the 30 fixed samples are. Onset regions were judged by eye from open_onsets.py (output open_onsets.txt).
"""
import json
import pathlib

import numpy as np

BANK = pathlib.Path("/Users/abaybektursun/projects/interp_research/studies/instruments/results/e2/bank")
OUT = pathlib.Path(__file__).resolve().parent / "recount_e2_samples.json"
PICK = [0, 7, 31, 58, 106, 133, 171, 204, 250, 299]


def load(a):
    rows = [json.loads(l) for l in open(BANK / f"gen_{a}/generations/{a}.jsonl")]
    return {r["problem_index"]: r for r in rows}


def run_audit(r):
    x = np.asarray(r["ids"])
    p, q = r["onset_first"], r["onset_second"]
    d = q - p
    j = p
    while j + d < x.size and x[j] == x[j + d]:
        j += 1
    run = j - p
    g = r["rep_ngram"]
    w = np.lib.stride_tricks.sliding_window_view(x, 10)
    occ = np.flatnonzero((w == np.array(g)).all(1))
    later = int((occ > p + 3 * d + 10).sum())
    to_end = j + d >= x.size
    kind = "loop" if (to_end or run >= 10 * d) else ("short" if run < 4 * d else "middle")
    return {"period": int(d), "run_tokens": int(run), "run_periods": round(run / d, 1), "run_to_end": bool(to_end), "ngram_occurrences": int(occ.size),
            "ngram_occurrences_after_run_start_plus_3d": later, "kind": kind}


def periodic_text(text, frac):
    """Locate the repeated text near the onset: earliest char index i near frac*len with text[i:i+P] repeated three times, P in 15..400."""
    c = int(frac * len(text))
    lo, hi = max(0, c - 1500), min(len(text), c + 1500)
    for i in range(lo, hi):
        for P in range(15, 400):
            if i + 3 * P <= len(text) and text[i:i + P] == text[i + P:i + 2 * P] == text[i + 2 * P:i + 3 * P]:
                return i, text[i:i + P]
    return None, None


def main():
    probs = json.load(open(BANK / "rank/problems.json"))["problems"]
    out = {"samples": {}, "audit": {}}
    for a in ("base", "E", "P64"):
        R = load(a)
        rows = []
        for i in PICK:
            r = R[i]
            row = {"problem_index": i, "problem": probs[i]["problem"][:300], "head": r["text"][:200], "tail": r["text"][-200:], "n_new": r["n_new"],
                   "eos": r["eos"], "think_closed": r["think_closed"], "boxed": r["boxed_content"], "gold": r["answer"], "accuracy": r["accuracy"],
                   "rep": r["rep"], "onset": [r["onset_first"], r["onset_second"]], "cut": r["cut"]}
            if r["rep"]:
                row["run"] = run_audit(r)
                ci, unit = periodic_text(r["text"], r["onset_first"] / r["n_new"])
                row["repeated_text_char"] = ci
                row["repeated_text_unit"] = unit
            rows.append(row)
        out["samples"][a] = rows
        kinds = {"loop": 0, "middle": 0, "short": 0}
        short = []
        for i, r in R.items():
            if r["rep"]:
                au = run_audit(r)
                kinds[au["kind"]] += 1
                if au["kind"] != "loop":
                    ci, unit = periodic_text(r["text"], r["onset_first"] / r["n_new"])
                    short.append({"problem_index": i, **au, "n_new": r["n_new"], "eos": r["eos"], "unit": unit,
                                  "context": None if ci is None else r["text"][max(0, ci - 150):ci + 350]})
        out["audit"][a] = {"n_rep": sum(kinds.values()), "kinds": kinds, "non_loop_cases": short}
    OUT.write_text(json.dumps(out, indent=1))
    for a in out["audit"]:
        print(a, out["audit"][a]["n_rep"], out["audit"][a]["kinds"])


if __name__ == "__main__":
    main()
