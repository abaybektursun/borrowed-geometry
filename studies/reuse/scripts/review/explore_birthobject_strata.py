"""Exploratory, after SPEC8's verdict (2026-11-03): the rules' quantities by stratum (layers 0 to 3 against 4 to 30; J and O* sharing a document
against not), from the verdict's per-case block and the items' manifest. No rule attaches; SPEC8 §3 promised the strata reported. Seed 1.

    python3 studies/reuse/scripts/review/explore_birthobject_strata.py --verdict studies/reuse/results/birthobject/verdict_birthobject.json \
        --items studies/reuse/inputs/birthobject_items.json --out studies/reuse/results/birthobject
"""
import argparse
import collections
import json
import pathlib

import numpy as np

STEPS = [0, 1000, 2000, 3000, 5000, 8000, 12000, 20000, 35000, 60000, 100000, 180000, 320000, 560000, 1000000, 1413814]


def boot(rows, stat, rng, nb=2000):
    by = collections.defaultdict(list)
    for r in rows:
        by[r["neuron"]].append(r)
    ks = sorted(by)
    vals = np.array([stat([r for i in rng.choice(len(ks), len(ks)) for r in by[ks[i]]]) for _ in range(nb)], float)
    vals = vals[np.isfinite(vals)]
    return {"value": float(stat(rows)), "lo": float(np.percentile(vals, 2.5)), "hi": float(np.percentile(vals, 97.5)), "n": len(rows)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verdict", required=True); ap.add_argument("--items", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    V = json.load(open(a.verdict)); it = json.load(open(a.items))
    shared = {c["job"]: bool(c.get("shared_document", c.get("shares_document", False))) for c in it["cases"]}
    rng = np.random.default_rng(1)
    rows = []
    for c in V["cases"]:
        if not c["live"]:
            continue
        b = c["birth"]; mJ, mO, g, val = c["mean_J"], c["mean_O"], c["g_L"], c["valid"]
        jo = {t: mJ[t] / mO[t] for t in range(16) if val[t] and mO[t] > 0 and mJ[t] > 0}
        f = {t: np.log(jo[t]) for t in jo}
        trip = [t for t in range(1, 15) if t - 1 in f and t in f and t + 1 in f]
        tb = max(trip, key=lambda t: (f[t + 1] - f[t]) - (f[t] - f[t - 1])) if trip else None
        rJ = {t: mJ[t] / g[t] for t in range(16) if val[t]}; rO = {t: mO[t] / g[t] for t in range(16) if val[t]}
        gain = jo[b] / jo[b - 2] if (b in jo and b - 2 in jo) else float("nan")
        others = [jo[t + 2] / jo[t] for t in range(14) if t in jo and t + 2 in jo and t + 2 != b]
        rows.append({"job": c["job"], "neuron": c["neuron"], "layer": c["layer"], "b": b, "low": c["layer"] <= 3, "shared": shared.get(c["job"], False),
                     "e1": (abs(tb - b) <= 1) if tb is not None else float("nan"),
                     "e3J": rJ[b] / rJ[b - 2] if (b in rJ and b - 2 in rJ) else float("nan"), "e3O": rO[b] / rO[b - 2] if (b in rO and b - 2 in rO) else float("nan"),
                     "gain": gain, "gain_rel": gain / np.median(others) if (np.isfinite(gain) and others and np.median(others) > 0) else float("nan"),
                     "jo_tb": jo.get(b, float("nan")), "jo_15": jo.get(15, float("nan"))})
    out = {"rule": "none: exploratory strata, seed 1", "n_live": len(rows)}
    for name, pred in (("layers_0_3", lambda r: r["low"]), ("layers_4_30", lambda r: not r["low"]), ("shared_document", lambda r: r["shared"]), ("separate_documents", lambda r: not r["shared"])):
        rs = [r for r in rows if pred(r)]
        if len(rs) < 5:
            out[name] = {"n": len(rs)}; continue
        o = {"n": len(rs), "n_neurons": len({r["neuron"] for r in rs})}
        o["E1_share_break_within1"] = boot([r for r in rs if np.isfinite(r["e1"])], lambda xs: float(np.mean([x["e1"] for x in xs])), rng)
        o["E3_J_ratio_global"] = boot([r for r in rs if np.isfinite(r["e3J"])], lambda xs: float(np.median([x["e3J"] for x in xs])), rng)
        o["E3_O_ratio_global"] = boot([r for r in rs if np.isfinite(r["e3O"])], lambda xs: float(np.median([x["e3O"] for x in xs])), rng)
        o["gain_into_tb"] = boot([r for r in rs if np.isfinite(r["gain"])], lambda xs: float(np.median([x["gain"] for x in xs])), rng)
        o["gain_over_elsewhere"] = boot([r for r in rs if np.isfinite(r["gain_rel"])], lambda xs: float(np.median([x["gain_rel"] for x in xs])), rng)
        o["JO_at_tb_median"] = float(np.nanmedian([r["jo_tb"] for r in rs])); o["JO_at_T15_median"] = float(np.nanmedian([r["jo_15"] for r in rs]))
        o["tb_dist"] = dict(sorted(collections.Counter(r["b"] for r in rs).items()))
        out[name] = o
        f = lambda b: f"{b['value']:.3f} [{b['lo']:.3f}, {b['hi']:.3f}] (n {b['n']})"
        print(f"{name}: n {o['n']} on {o['n_neurons']} neurons | E1 {f(o['E1_share_break_within1'])} | E3 J {f(o['E3_J_ratio_global'])} O* {f(o['E3_O_ratio_global'])} | gain into t_b {f(o['gain_into_tb'])} over elsewhere {f(o['gain_over_elsewhere'])} | J/O* at t_b {o['JO_at_tb_median']:.2f}, at T_15 {o['JO_at_T15_median']:.2f}")
    out["shared_flag_source"] = "items' shared_document field if present; else all False" if any(shared.values()) else "no shared-document flag in the items; the builder's notes give 76 of 127 by its own count"
    print(out["shared_flag_source"])
    json.dump(out, open(pathlib.Path(a.out) / "explore_strata.json", "w"), indent=1)
    print("EXPLORE_STRATA_OK")


if __name__ == "__main__":
    main()
