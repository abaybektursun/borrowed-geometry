"""Independent recount of the SPEC10 SHAREDINPUTS bank (studies/reuse/SPEC10_sharedinputs.md §2, §5, §6) for the review: job falls from the npz,
I_O = crossO/own and I_K = mean over K of crossK/own per case, d = I_O - I_K, X1 and X1f with a bootstrap over neurons (seed 1 against the verdict's
seed 0), the cancel rule at this load, the share with I_O > I_K, K's own fall, the reverse arm, the sibling split, and the known number against
SPEC6's T_15 free-scale falls. Shares no code with verdict_sharedinputs.py.

    python3 studies/reuse/scripts/review/fable_sharedinputs_recount.py --run <dir holding t15/> --items birth_items.json [--spec6 <SPEC6 t15/falls dir>] [--verdict verdict_sharedinputs.json]
"""
import argparse
import collections
import json
import pathlib

import numpy as np

NB, SEED, LINE, FLOOR = 2000, 1, 0.05, 0.25


def fall_of(z):
    b, a = z["a_before"].astype(np.float64), z["a_after"][0].astype(np.float64)
    pos = b > 0
    return (float(np.mean(1.0 - a[pos] / b[pos])) if pos.sum() else float("nan")), int(pos.sum())


def boot(rows, stat, rng, nb=NB):
    by = collections.defaultdict(list)
    for r in rows:
        by[r["neuron"]].append(r)
    ks = sorted(by)
    vals = np.array([stat([r for i in rng.choice(len(ks), len(ks)) for r in by[ks[i]]]) for _ in range(nb)], float)
    vals = vals[np.isfinite(vals)]
    return {"value": float(stat(rows)), "lo": float(np.percentile(vals, 2.5)), "hi": float(np.percentile(vals, 97.5)), "n": len(rows)}


def fmt(b):
    return f"{b['value']:.3f} [{b['lo']:.3f}, {b['hi']:.3f}] (n {b['n']})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--items", required=True); ap.add_argument("--spec6", default=None); ap.add_argument("--verdict", default=None)
    a = ap.parse_args()
    run = pathlib.Path(a.run) / "t15"; it = json.load(open(a.items)); byjob = {c["job"]: (t, c) for t in ("primary", "fresh") for c in it[t]}
    cases = json.load(open(run / "cases.json"))["cases"]
    rng = np.random.default_rng(SEED)
    rows = []
    for c in cases:
        job = c["job"]; tag, item = byjob[job]; key = f"{item['pole']}__c{item['c']}"
        F = run / "falls"
        own, n_pos = fall_of(np.load(F / f"{key}__own.npz")); crossO, _ = fall_of(np.load(F / f"{key}__crossO.npz")); rnd, _ = fall_of(np.load(F / f"{key}__random.npz"))
        Ks = [k["c"] if isinstance(k, dict) else k for k in c["K"]]
        sib = [bool(k.get("sibling", False)) if isinstance(k, dict) else False for k in c["K"]]
        crossK = [fall_of(np.load(F / f"{key}__crossK_c{k}.npz"))[0] for k in Ks]
        kown = [fall_of(np.load(F / f"{key}__Kown_c{k}.npz"))[0] for k in Ks]
        rev = [fall_of(np.load(F / f"{key}__reverse_c{k}.npz"))[0] for k in Ks]
        cancelled = (own < 2 * abs(rnd)) or (n_pos < 3)
        r = {"job": job, "set": tag, "neuron": item["pole"][:-1], "own": own, "crossO": crossO, "random": rnd, "cancelled": cancelled,
             "I_O": crossO / own, "I_K": float(np.mean([x / own for x in crossK])), "K_own": float(np.mean(kown)), "reverse": float(np.mean(rev)),
             "sibling": sib}
        r["d"] = r["I_O"] - r["I_K"]
        if a.spec6 and tag == "primary" and (pathlib.Path(a.spec6) / f"{key}__own__g1__free.npz").exists():
            z6o = np.load(pathlib.Path(a.spec6) / f"{key}__own__g1__free.npz"); z6c = np.load(pathlib.Path(a.spec6) / f"{key}__cross__g1__free.npz")
            b6, a6 = z6o["a_before"].astype(np.float64), z6o["a_after"].astype(np.float64); p6 = b6 > 0
            r["spec6_own"] = float(np.mean(1 - a6[p6] / b6[p6])); b6, a6 = z6c["a_before"].astype(np.float64), z6c["a_after"].astype(np.float64); p6 = b6 > 0
            r["spec6_cross"] = float(np.mean(1 - a6[p6] / b6[p6]))
        rows.append(r)
    out = {}
    for tag in ("primary", "fresh"):
        rs = [r for r in rows if r["set"] == tag]; live = [r for r in rs if not r["cancelled"]]
        d = boot(live, lambda xs: float(np.median([x["d"] for x in xs])), rng)
        o = {"n_listed": len(rs), "n_live": len(live), "I_O": boot(live, lambda xs: float(np.median([x["I_O"] for x in xs])), rng), "I_K": boot(live, lambda xs: float(np.median([x["I_K"] for x in xs])), rng),
             "d": d, "d_all_listed": float(np.median([x["d"] for x in rs])), "share_I_O_gt_I_K": float(np.mean([x["I_O"] > x["I_K"] for x in live])),
             "own_median": float(np.median([x["own"] for x in live])), "K_own_median": float(np.median([x["K_own"] for x in live])), "reverse_median": float(np.median([x["reverse"] for x in live])),
             "reading": ("H_shared refuted: the dependence names the older task" if d["lo"] > LINE else "H_old refuted: the dependence is shared" if d["hi"] < LINE else "not separated")}
        if a.spec6 and tag == "primary":
            k6 = [r for r in rs if "spec6_own" in r]
            if k6:
                o["known_spec6"] = float(np.median([abs(r["own"] - r["spec6_own"]) for r in k6] + [abs(r["crossO"] - r["spec6_cross"]) for r in k6])); o["known_spec6_n"] = len(k6)
        out[tag] = o
        print(f"{tag}: listed {len(rs)}, live {len(live)} | own' {o['own_median']:.3f} | I_O {fmt(o['I_O'])} | I_K {fmt(o['I_K'])} | d {fmt(d)} (all listed {o['d_all_listed']:.3f}) -> {o['reading']} | I_O > I_K in {o['share_I_O_gt_I_K']:.2f} | K's own fall {o['K_own_median']:.3f} | reverse (D'(J) on K) {o['reverse_median']:.3f}" + (f" | known number vs SPEC6 {o['known_spec6']:.4f}" if "known_spec6" in o else ""))
    if a.verdict:
        V = json.load(open(a.verdict)); print("VERDICT:", {k: (x.get("verdict") if isinstance(x, dict) else x) for k, x in V["rules"].items()})
        for k in ("X1", "X1f"):
            x = V["rules"][k]; print("  ", k, {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in x.items() if kk in ("value", "lo", "hi", "n_rows")})
    json.dump(out, open(pathlib.Path(a.run).parent / "recount_fable_sharedinputs.json" if pathlib.Path(a.run).name == "1" else pathlib.Path(a.run) / "recount_fable_sharedinputs.json", "w"), indent=1)


if __name__ == "__main__":
    main()
