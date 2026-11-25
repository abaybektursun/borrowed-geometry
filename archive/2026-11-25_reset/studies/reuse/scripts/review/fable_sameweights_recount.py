"""Independent recount of the SPEC9 SAMEWEIGHTS bank (studies/reuse/SPEC9_sameweights.md §2, §4, §5, §6) for the review: per case s_O, s_swap and
d from sets/<case>.npz, W2 and W2f with a bootstrap over neurons (seed 1 against the verdict's seed 0), the share with s_O > s_swap, the restricted
read (swaps on which the pole's mean activation is at least a tenth of its mean on J), the known number against SPEC6's T_15 sets, and the room from
ceiling/<split>.npz. Shares no code with verdict_sameweights.py.

    python3 studies/reuse/scripts/review/fable_sameweights_recount.py --run <dir holding t15/> --items birth_items.json --live verdict_birth.json \
        [--spec6 studies/reuse/results/generic/1/generic/t15/prebirth] [--verdict verdict_sameweights.json]
"""
import argparse
import collections
import json
import pathlib

import numpy as np

NB, SEED, LINE, NULL95 = 2000, 1, 0.03, 0.060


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


def setof(z, tag):
    return {(int(l), int(n)) for l, n in zip(z[f"D_layer_{tag}"], z[f"D_neuron_{tag}"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--items", required=True); ap.add_argument("--live", required=True)
    ap.add_argument("--spec6", default=None); ap.add_argument("--verdict", default=None)
    a = ap.parse_args()
    run, it = pathlib.Path(a.run) / "t15", json.load(open(a.items))
    v4 = json.load(open(a.live)); live = {c["job"] for k in ("primary_birth", "fresh_birth") for c in v4["cases"][k] if not c["cancelled"]}
    rng = np.random.default_rng(SEED)
    rows = []
    for tag in ("primary", "fresh"):
        for c in it[tag]:
            z = np.load(run / "sets" / f"{c['pole']}__c{c['c']}.npz")
            assert str(z["job"]) == c["job"] and str(z["t"]) == "T_15"
            J, O = setof(z, "J"), setof(z, "O")
            sw = [setof(z, f"swap_{k}") for k in (1, 2, 3)]
            s_O = len(J & O) / 50.0; s_sw = [len(J & S) / 50.0 for S in sw]
            act = [float(z[f"aP_mean_swap_{k}"]) for k in (1, 2, 3)]; aJ = float(z["aP_mean_J"])
            ok = [i for i in range(3) if act[i] >= 0.1 * aJ]
            r = {"job": c["job"], "set": tag, "neuron": c["pole"][:-1], "layer": c["layer"], "live": c["job"] in live, "s_O": s_O, "s_swap": float(np.mean(s_sw)),
                 "s_swaps": s_sw, "s_swap_restricted": float(np.mean([s_sw[i] for i in ok])) if ok else float("nan"), "n_restricted": len(ok),
                 "s_O_swaps": [len(O & S) / 50.0 for S in sw], "aP_J": aJ, "aP_swaps": act}
            r["d"] = r["s_O"] - r["s_swap"]; r["d_restricted"] = r["s_O"] - r["s_swap_restricted"] if ok else float("nan")
            if a.spec6 and tag == "primary":
                pj = np.load(pathlib.Path(a.spec6) / f"{c['pole']}__c{c['c']}__J.npz"); po = np.load(pathlib.Path(a.spec6) / f"{c['pole']}__c{c['c']}__O.npz")
                r["known_J"] = len(J & {(int(l), int(n)) for l, n in zip(pj["D_layer"], pj["D_neuron"])}) / 50.0
                r["known_O"] = len(O & {(int(l), int(n)) for l, n in zip(po["D_layer"], po["D_neuron"])}) / 50.0
            rows.append(r)
    out = {}
    for tag in ("primary", "fresh"):
        rs = [r for r in rows if r["set"] == tag and r["live"]]
        d = boot(rs, lambda xs: float(np.median([x["d"] for x in xs])), rng)
        o = {"n_live": len(rs), "s_O": boot(rs, lambda xs: float(np.median([x["s_O"] for x in xs])), rng), "s_swap": boot(rs, lambda xs: float(np.median([x["s_swap"] for x in xs])), rng),
             "d": d, "share_sO_gt_swap": float(np.mean([x["s_O"] > x["s_swap"] for x in rs])),
             "d_restricted": boot([x for x in rs if np.isfinite(x["d_restricted"])], lambda xs: float(np.median([x["d_restricted"] for x in xs])), rng),
             "s_swap_per_swap_medians": [float(np.median([x["s_swaps"][k] for x in rs])) for k in range(3)],
             "s_O_with_swaps_median": float(np.median([np.mean(x["s_O_swaps"]) for x in rs])),
             "reading": ("H_weights refuted: the overlap is specific to the two clusters" if d["lo"] > LINE else "H_specific refuted" if d["hi"] < LINE else "not separated")}
        if tag == "primary" and a.spec6:
            o["known_J"] = float(np.median([r["known_J"] for r in rs])); o["known_O"] = float(np.median([r["known_O"] for r in rs]))
        out[tag] = o
        print(f"{tag}: live {len(rs)} | s_O {fmt(o['s_O'])} | s_swap {fmt(o['s_swap'])} (per swap {['%.3f' % x for x in o['s_swap_per_swap_medians']]}; against the two-neuron 95th pct {NULL95}) | d {fmt(d)} -> {o['reading']} | s_O > s_swap in {o['share_sO_gt_swap']:.2f} | restricted d {fmt(o['d_restricted'])}" + (f" | known number J {o['known_J']:.3f} O* {o['known_O']:.3f}" if "known_J" in o else ""))
    # room from the ceiling splits
    halves = []
    for p in sorted((run / "ceiling").glob("*.npz")):
        z = np.load(p); halves.append(len(setof(z, "side1") & setof(z, "side2")) / 50.0)
    out["room"] = {"halves_overlap_median": float(np.median(halves)), "n_splits": len(halves), "room": float(np.median(halves)) - NULL95}
    print(f"room: halves overlap median {out['room']['halves_overlap_median']:.3f} over {len(halves)} splits; room {out['room']['room']:.3f} against 0.20")
    if a.verdict:
        V = json.load(open(a.verdict)); print("VERDICT rules:", {k: (x.get("verdict") if isinstance(x, dict) else x) for k, x in V["rules"].items()})
        for k in ("W2", "W2f"):
            x = V["rules"].get(k, {}); print("  ", k, {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in x.items() if kk in ("value", "lo", "hi", "verdict", "line")})
    json.dump(out, open(pathlib.Path(a.run).parent / "recount_fable_sameweights.json" if pathlib.Path(a.run).name == "1" else pathlib.Path(a.run) / "recount_fable_sameweights.json", "w"), indent=1)


if __name__ == "__main__":
    main()
