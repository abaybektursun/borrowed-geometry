"""Checks and exploratory rows beside the J4 verdict, from the banks. A second path to T: raw NumPy on the banked Gram, no analysis code. Decides nothing.

    PYTHONDONTWRITEBYTECODE=1 python3 studies/unite/scripts/j4_extras.py --items <j4c_items.json> --out studies/unite/results/j4/extras.json
"""
import argparse
import collections
import json
import pathlib

import numpy as np

R = pathlib.Path("studies/unite/results")
STEP = {**{t: R / f"j4a/1/t{t:02d}" for t in range(4, 11)}, **{t: R / f"j4b/1/t{t:02d}" for t in range(11, 14)}, 14: R / "j4c/1/t14", 15: R / "j4c/1/t15"}


def raw_T(M, J, O):
    def w(S):
        n = len(S)
        G = M[np.ix_(S, S)]
        return (G.sum() - np.trace(G)) / (n * (n - 1))
    a, b, x = w(J), w(O), M[np.ix_(J, O)].mean()
    return x / np.sqrt(a * b) if a > 0 and b > 0 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    jobs = {j["job"]: j for j in json.loads(pathlib.Path(a.items).read_text())["jobs"]}
    out = {}
    for name, sub in (("gradient", "grams_grad"), ("direct", "grams")):
        v = json.loads((R / f"j4/verdict_{name}.json").read_text())
        rows = v["job_rows"]
        prim = [r for r in rows if r["primary"]]
        live = [r for r in prim if not r["cancelled"]]
        diffs = []
        for r in rows:
            j = jobs[r["job"]]
            z = np.load(STEP[r["birth"]] / sub / f"{r['pole']}.npz")
            o = next(o for o in j["older"] if o["c"] == j["o_star"])
            t = raw_T(z["M"], j["ranks"], o["ranks"])
            diffs.append(abs(t - r["T"]) if np.isfinite(t) else (0.0 if not np.isfinite(r["T"]) else float("inf")))
        by_b = collections.defaultdict(list)
        for r in live:
            by_b[r["birth"]].append(r["T"])
        fin = [r["T_foreign"] for r in live if r["T_foreign"] is not None and np.isfinite(r["T_foreign"])]
        out[name] = {"max_abs_difference_raw_T_vs_verdict": float(max(diffs)), "n_jobs_checked": len(diffs),
                     "median_T_foreign": float(np.median(fin)), "n_T_foreign_finite": len(fin), "n_live": len(live),
                     "median_T_by_birth": {f"T_{b}": [float(np.median(x)), len(x)] for b, x in sorted(by_b.items())},
                     "share_T_above_band_top_by_tercile": {str(t): float(np.mean([r["T"] > v["freeze"]["band_edges"][str(t)][1] for r in live if r["tercile"] == t])) for t in (0, 1, 2)},
                     "cancelled_by_tercile": {str(t): [sum(r["cancelled"] for r in prim if r["tercile"] == t), sum(r["tercile"] == t for r in prim)] for t in (0, 1, 2)}}
    shares, restricted = [], []
    for j in jobs.values():
        if not j["primary"] or int(j["pole"][1:3]) < 1:
            continue
        z = np.load(STEP[j["birth"]] / "grams" / f"{j['pole']}.npz")
        idx = {int(x): i for i, x in enumerate(z["ranks"])}
        i = [idx[x] for x in j["ranks"]]
        L = int(j["pole"][1:3])
        shares.append(float(z["rise"][i, 0].sum() / z["rise"][i].sum()))
        if L >= 8:
            restricted.append(float(z["rise_by_layer"][i, L - 1].sum() / z["rise"][i].sum()))
    out["mlp_share_on_S_at_birth_exploratory"] = {"median": float(np.median(shares)), "p25": float(np.percentile(shares, 25)), "p75": float(np.percentile(shares, 75)), "n": len(shares), "restricted_median": float(np.median(restricted)), "n_restricted": len(restricted)}
    pathlib.Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out)[:2600])


if __name__ == "__main__":
    main()
