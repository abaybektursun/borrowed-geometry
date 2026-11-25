"""Coordinator's exploratory point values for SPEC11 from verdict_sharedbirth.json alone (no rule; intervals are in
studies/reuse/results/sharedbirth/read/explore_reader.json, the Opus read's). Writes explore_fable.json.

    python studies/reuse/scripts/review/explore_sharedbirth.py --verdict studies/reuse/results/sharedbirth/verdict_sharedbirth.json \
        --out studies/reuse/results/sharedbirth/explore_fable.json
"""
import argparse
import json

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verdict", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    v = json.load(open(a.verdict)); C = [c for c in v["cases"] if c["live"]]
    xs, ys, kind = [], [], []
    for c in C:
        xs.append(c["s_JO"]); ys.append(c["I_O"]); kind.append("O")
        for k in c["K"]:
            xs.append(c["s_KJ"][str(k)]); ys.append(c["I_K_each"][str(k)]); kind.append("K")
    xs, ys, kind = np.array(xs), np.array(ys), np.array(kind)
    coef2, *_ = np.linalg.lstsq(np.c_[np.ones_like(xs), xs], ys, rcond=None)
    coef3, *_ = np.linalg.lstsq(np.c_[np.ones_like(xs), xs, (kind == "O").astype(float)], ys, rcond=None)
    out = {"n_live_cases": len(C), "line_one": [float(coef2[0]), float(coef2[1])], "line_with_O_term": [float(x) for x in coef3],
           "pearson_r": float(np.corrcoef(xs, ys)[0, 1]), "n_reads": int(len(xs)),
           "adjusted_d_point": {}, "d_per_load_point": {}, "K_kinds": {}, "sibling_reads": {}, "two_K_null_point": {}, "extremes": []}
    for s in ("primary", "fresh"):
        rows = [c for c in C if c["set"] == s]
        adj = [(c["I_O"] - (coef2[0] + coef2[1] * c["s_JO"])) - np.mean([c["I_K_each"][str(k)] - (coef2[0] + coef2[1] * c["s_KJ"][str(k)]) for k in c["K"]]) for c in rows]
        out["adjusted_d_point"][s] = float(np.median(adj))
        out["d_per_load_point"][s] = {str(t): [float(np.median([c["d"] for c in rows if c["t_b"] == t])), sum(1 for c in rows if c["t_b"] == t)] for t in range(7, 14) if any(c["t_b"] == t for c in rows)}
        out["sibling_reads"][s] = {"sibling": sum(sum(1 for k in c["K"] if c["sibling"][str(k)]) for c in rows), "non_sibling": sum(sum(1 for k in c["K"] if not c["sibling"][str(k)]) for c in rows)}
    dist = [c["t_b"] - c["K_birth"][str(k)] for c in C for k in c["K"] if c["K_birth"][str(k)] is not None]
    out["K_kinds"] = {"own_case_K": len(dist), "only_O_K": sum(1 for c in C for k in c["K"] if c["K_birth"][str(k)] is None),
                      "born_same_load": sum(1 for d in dist if d == 0), "born_earlier": sum(1 for d in dist if d > 0),
                      "loads_earlier_counts": {str(int(k)): int(n) for k, n in zip(*np.unique(dist, return_counts=True))}}
    two = [c for c in C if len(c["K"]) == 2]
    out["two_K_null_point"] = {"n_cases": len(two), "abs_diff_two_K_median": float(np.median([abs(c["I_K_each"][str(c["K"][0])] - c["I_K_each"][str(c["K"][1])]) for c in two])),
                               "abs_diff_O_vs_K_median": float(np.median([abs(c["I_O"] - c["I_K_each"][str(k)]) for c in C for k in c["K"]]))}
    Cs = sorted(C, key=lambda c: c["d"])
    out["extremes"] = [{"job": c["job"], "set": c["set"], "t_b": c["t_b"], "d": c["d"], "I_O": c["I_O"], "I_K": c["I_K"], "own": c["own"], "crossK": c["crossK"]} for c in (Cs[0], Cs[-1])]
    out["own_median_live"] = float(np.median([c["own"] for c in C])); out["Kown_median_live"] = float(np.median([c["Kown_mean"] for c in C]))
    json.dump(out, open(a.out, "w"), indent=1)
    print("EXPLORE_SHAREDBIRTH_OK", json.dumps({k: out[k] for k in ("line_one", "pearson_r", "adjusted_d_point", "K_kinds", "two_K_null_point")}))


if __name__ == "__main__":
    main()
