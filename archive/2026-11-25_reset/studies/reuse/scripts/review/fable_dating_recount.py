"""Independent recount of the SPEC5 DATING bank (studies/reuse/SPEC5_dating.md §2, §5, §6) for the review: r_J(t), r_O(t), validity, doubling pairs,
b_act, D1–D3 with a bootstrap over neurons (seed 1 against the verdict's seed 0), the anchor check against SPEC4's banked ρ_P, from the per-load
dating/*.npz and the items alone. Shares no code with verdict_dating.py.

    python3 studies/reuse/scripts/review/fable_dating_recount.py --run <dir with t00..t15> --items dating_items.json [--verdict verdict_dating.json]
        [--live studies/reuse/results/birth/verdict_birth.json] [--anchor studies/reuse/results/birth/explore_rhoP_O.json]
        [--scale-run <dir with t00..t15 of the amendment 5b scale pipeline> --tag 5b]

With --scale-run (SPEC5 "Amendment 5b"), s_P(t) per case is the median over the pole's 50 scale contexts of a_P at load t of that run, recomputed here
from the npz's gP and uP as sign * silu(g) * u in float64 and asserted equal to the npz's aP to 1e-9; the items' bank s_P is then only compared
(per checkpoint: median relative difference over the poles and the count over 5%). --tag names the output recount_fable_dating_<tag>.json.
"""
import argparse
import collections
import json
import pathlib

import numpy as np

NB, SEED, EPS_FRAC, FLOOR, DOUBLE = 2000, 1, 0.01, 0.1, 2.0


def boot(rows, stat, seed=SEED):
    by = collections.defaultdict(list)
    for r in rows:
        by[r["neuron"]].append(r)
    ks = sorted(by)
    if not ks:
        return {"value": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0}
    rng = np.random.default_rng(seed)
    vals = np.array([stat([r for i in rng.choice(len(ks), len(ks)) for r in by[ks[i]]]) for _ in range(NB)], float)
    vals = vals[np.isfinite(vals)]
    return {"value": float(stat(rows)), "lo": float(np.percentile(vals, 2.5)), "hi": float(np.percentile(vals, 97.5)), "n": len(rows)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--items", required=True); ap.add_argument("--verdict", default=None)
    ap.add_argument("--live", default=None); ap.add_argument("--anchor", default=None)
    ap.add_argument("--scale-run", default=None); ap.add_argument("--tag", default="")
    a = ap.parse_args()
    run, it = pathlib.Path(a.run), json.load(open(a.items))
    ts = [int(t) for t in it["grid_ts"]] if "grid_ts" in it else list(range(16))
    loads = {t: run / f"t{t:02d}" for t in ts}
    live = None
    if a.live:
        v4 = json.load(open(a.live)); live = {c["job"] for k in ("primary_birth", "fresh_birth") for c in v4["cases"][k] if not c["cancelled"]}
    anchor = {r["job"]: r["rho_P_J"] for r in json.load(open(a.anchor))} if a.anchor else {}
    scale5b = {}
    if a.scale_run:
        sr = pathlib.Path(a.scale_run)
        for c in it["cases"]:
            if c["pole"] in scale5b:
                continue
            sign = 1.0 if c["pole"].endswith("+") else -1.0
            med = {}
            for t in ts:
                z = np.load(sr / f"t{t:02d}" / "scale" / f"{c['pole']}.npz")
                assert str(z["t"]) == f"T_{t}" and str(z["pole"]) == c["pole"] and z["aP"].shape == (50,), (c["pole"], t)
                g, u = z["gP"].astype(np.float64), z["uP"].astype(np.float64)
                rec = sign * (g / (1.0 + np.exp(-g))) * u
                assert np.abs(rec - z["aP"]).max() < 1e-9, (c["pole"], t, float(np.abs(rec - z["aP"]).max()))
                med[t] = float(np.median(rec))
            scale5b[c["pole"]] = med
        cmp = {t: [abs(scale5b[p][t] - b) / abs(b) for p in scale5b for b in [next(c["s_P"][f"T_{t}"] for c in it["cases"] if c["pole"] == p)] if b != 0] for t in ts}
        print("5b scales: " + "; ".join(f"T_{t} median rel diff to the bank {np.median(cmp[t]):.3f}, over 5% {sum(x > 0.05 for x in cmp[t])} of {len(cmp[t])}" for t in ts))
    rows = []
    for c in it["cases"]:
        key = f"{c['pole']}__c{c['c']}"
        mJ, mO = {}, {}
        for t, d in loads.items():
            z = np.load(d / "dating" / f"{key}.npz")
            side = z["side"].astype(str); assert str(z["t"]) == f"T_{t}" and str(z["pole"]) == c["pole"], (key, t)
            mJ[t], mO[t] = float(z["aP"][side == "J"].mean()), float(z["aP"][side == "O"].mean())
        sP = scale5b[c["pole"]] if scale5b else {int(k[2:]): v for k, v in c["s_P"].items()}
        eps = EPS_FRAC * sP[15]
        valid = {t: sP[t] > eps for t in ts}
        rJ = {t: mJ[t] / sP[t] for t in ts if valid[t]}; rO = {t: mO[t] / sP[t] for t in ts if valid[t]}
        pairs = [(t, t + 1) for t in ts if t + 1 in ts and valid[t] and valid[t + 1]]
        dbl = [(t, u) for t, u in pairs if rJ[t] > 0 and rJ[u] >= DOUBLE * rJ[t] and rJ[u] >= FLOOR]
        mx = max(rJ.values()) if rJ else float("nan")
        b_act = min((t for t in sorted(rJ) if rJ[t] >= 0.5 * mx), default=None)
        b, p2 = c["birth"], c["birth"] - 2
        r = {"job": c["job"], "neuron": c["pole"][:-1], "set": c["set"], "birth": b, "tercile": c["tercile"], "rJ": rJ, "rO": rO, "valid": valid,
             "has_double": bool(dbl), "doubles": dbl, "b_act": b_act, "d3_ok": (b_act is not None and abs(b_act - b) <= 1),
             "d2_J": (rJ[b] / rJ[p2]) if (b in rJ and p2 in rJ and rJ[p2] > 0) else float("nan"), "d2_O": (rO[b] / rO[p2]) if (b in rO and p2 in rO and rO[p2] > 0) else float("nan"),
             "largest_adj": max((rJ[u] / rJ[t] for t, u in pairs if rJ[t] > 0), default=float("nan")),
             "anchor_dev": abs(mJ[b - 1] / mJ[b] - anchor[c["job"]]) if c["job"] in anchor and mJ[b] != 0 else float("nan"),
             "live": (c["job"] in live) if live is not None else True}
        rows.append(r)
    L = [r for r in rows if r["live"]]
    out = {}
    for tag in ("primary", "fresh"):
        rs = [r for r in L if r["set"] == tag]
        d1 = boot(rs, lambda xs: float(np.mean([x["has_double"] for x in xs])))
        d2J = boot([x for x in rs if np.isfinite(x["d2_J"])], lambda xs: float(np.median([x["d2_J"] for x in xs])))
        d2O = boot([x for x in rs if np.isfinite(x["d2_O"])], lambda xs: float(np.median([x["d2_O"] for x in xs])))
        d3 = boot(rs, lambda xs: float(np.mean([x["d3_ok"] for x in xs])))
        la = boot([x for x in rs if np.isfinite(x["largest_adj"])], lambda xs: float(np.median([x["largest_adj"] for x in xs])))
        n_no_p2 = sum(not np.isfinite(x["d2_J"]) for x in rs)
        at_tb = sum(1 for x in rs for t, u in x["doubles"] if u == x["birth"]); n_dbl = sum(len(x["doubles"]) for x in rs)
        out[tag] = {"n_live": len(rs), "D1": d1, "D2_J": d2J, "D2_O": d2O, "n_without_tb_minus_2": n_no_p2, "D3": d3, "largest_adjacent": la, "doubles_at_tb": f"{at_tb} of {n_dbl}",
                    "curve_J": {t: round(float(np.median([x["rJ"][t] for x in rs if t in x["rJ"]])), 3) for t in ts if any(t in x["rJ"] for x in rs)},
                    "curve_O": {t: round(float(np.median([x["rO"][t] for x in rs if t in x["rO"]])), 3) for t in ts if any(t in x["rO"] for x in rs)},
                    "valid_share": {t: round(float(np.mean([x["valid"][t] for x in rs])), 3) for t in ts}}
        f = lambda bb: f"{bb['value']:.3f} [{bb['lo']:.3f}, {bb['hi']:.3f}] (n {bb['n']})"
        print(f"{tag}: live {len(rs)} | D1 share with a doubling pair {f(d1)} | D2 r_J(t_b)/r_J(t_b-2) {f(d2J)}, r_O {f(d2O)}, cases without t_b-2 {n_no_p2} | D3 share within one step {f(d3)} | largest adjacent ratio median {f(la)} | doubling pairs at t_b {at_tb} of {n_dbl}")
        print(f"   r_J medians by t: {out[tag]['curve_J']}"); print(f"   r_O medians by t: {out[tag]['curve_O']}"); print(f"   valid share by t: {out[tag]['valid_share']}")
    dev = [r["anchor_dev"] for r in rows if np.isfinite(r["anchor_dev"])]
    print(f"anchor: {len(dev)} cases, median |dev| {np.median(dev) if dev else float('nan'):.2e}, max {max(dev) if dev else float('nan'):.2e}")
    if a.verdict:
        V = json.load(open(a.verdict)); print("VERDICT rules:", {k: (x.get("verdict") if isinstance(x, dict) else x) for k, x in V["rules"].items()})
        for tag in ("primary", "fresh"):
            for k in ("D1", "D2", "D3"):
                x = V["rules"].get(f"{k} {tag}", {}); print(f"  verdict {k} {tag}:", {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in x.items() if kk in ("value", "lo", "hi", "share", "J", "O", "verdict")} if isinstance(x, dict) else x)
    json.dump(out, open(run.parent / f"recount_fable_dating{'_' + a.tag if a.tag else ''}.json", "w"), indent=1, default=lambda x: float(x) if isinstance(x, (np.floating, np.integer)) else str(x))


if __name__ == "__main__":
    main()
