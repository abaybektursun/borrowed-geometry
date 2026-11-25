"""Independent recount of the SPEC8 BIRTHOBJECT bank (studies/reuse/SPEC8_birthobject.md §2, §6) for the review: s_P(t) and the global scale g_L(t) from
the scale stage, validity and the live rule, J/O*(t), E1 (Chen et al.'s break against shuffled births), E2 (J's jump-time concentration against the
same case's mixed 3 J + 3 O* set, with O*'s own concentration and the different-cases null reported), E3 (SPEC5's D2 form under the global scale),
E4 (the modal largest log-rate pair against one random pair per case), and the gain into t_b over the case's gain elsewhere. Seed 1 against the
verdict's seed 0; bootstrap over neurons, 2,000 draws. Shares no code with verdict_birthobject.py.

    python3 studies/reuse/scripts/review/fable_birthobject_recount.py --run <dir with t00..t15> --items birthobject_items.json [--verdict verdict_birthobject.json]
"""
import argparse
import collections
import json
import pathlib

import numpy as np

NB, SEED = 2000, 1
STEPS = [0, 1000, 2000, 3000, 5000, 8000, 12000, 20000, 35000, 60000, 100000, 180000, 320000, 560000, 1000000, 1413814]


def silu(g):
    return g / (1.0 + np.exp(-g))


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
    ap.add_argument("--run", required=True); ap.add_argument("--items", required=True); ap.add_argument("--verdict", default=None)
    a = ap.parse_args()
    run, it = pathlib.Path(a.run), json.load(open(a.items))
    ts = list(range(16)); rng = np.random.default_rng(SEED)
    logstep = {t: np.log(STEPS[t]) for t in ts if STEPS[t] > 0}
    scale, gl = {}, {}
    for t in ts:
        ab = np.load(run / f"t{t:02d}" / "scale_stage" / "abar.npz")["abar"]
        gl[t] = np.median(np.abs(ab), axis=1)  # per layer
    for c in it["cases"]:
        p = c["pole"]
        if p in scale:
            continue
        sign = 1.0 if p.endswith("+") else -1.0
        scale[p] = {}
        for t in ts:
            z = np.load(run / f"t{t:02d}" / "scale_stage" / "scale" / f"{p}.npz")
            assert str(z["t"]) == f"T_{t}" and str(z["pole"]) == p
            scale[p][t] = float(np.median(sign * silu(z["gP"].astype(np.float64)) * z["uP"].astype(np.float64)))
    rows = []
    for c in it["cases"]:
        key = f"{c['pole']}__c{c['c']}"; sign = 1.0 if c["pole"].endswith("+") else -1.0; L = c["layer"]
        AJ, AO = [], []
        for t in ts:
            z = np.load(run / f"t{t:02d}" / "dating" / f"{key}.npz"); side = z["side"].astype(str)
            aP = sign * silu(z["gP"].astype(np.float64)) * z["uP"].astype(np.float64)
            assert np.abs(aP - z["aP"]).max() < 1e-9
            AJ.append(aP[side == "J"]); AO.append(aP[side == "O"])
        AJ, AO = np.array(AJ), np.array(AO)
        sP = scale[c["pole"]]; eps = 0.01 * sP[15]; valid = {t: sP[t] > eps for t in ts}
        b = c["birth"]
        mJ, mO = AJ.mean(1), AO.mean(1)
        live = valid[b] and mO[b] > 0
        g = {t: float(gl[t][L]) for t in ts}
        r = {"job": c["job"], "neuron": c["pole"][:-1], "layer": L, "tercile": c["tercile"], "b": b, "live": bool(live), "valid": valid}
        # J/O*
        jo = {t: mJ[t] / mO[t] for t in ts if valid[t] and mO[t] > 0 and mJ[t] > 0}
        f = {t: np.log(jo[t]) for t in jo}
        trip = [t for t in range(1, 15) if t - 1 in f and t in f and t + 1 in f]
        r["t_break"] = max(trip, key=lambda t: (f[t + 1] - f[t]) - (f[t] - f[t - 1])) if trip else None
        pairs = [t for t in range(1, 15) if t in f and t + 1 in f]
        rates = {t: (f[t + 1] - f[t]) / (logstep[t + 1] - logstep[t]) for t in pairs}
        r["t_rate"] = max(rates, key=rates.get) if rates else None; r["pairs"] = pairs
        r["gain"] = jo[b] / jo[b - 2] if (b in jo and b - 2 in jo) else float("nan")
        others = [jo[t + 2] / jo[t] for t in range(14) if t in jo and t + 2 in jo and t + 2 != b]
        r["gain_else"] = float(np.median(others)) if others else float("nan")
        r["gain_rel"] = r["gain"] / r["gain_else"] if np.isfinite(r["gain"]) and np.isfinite(r["gain_else"]) and r["gain_else"] > 0 else float("nan")
        r["jo_aligned"] = {o: jo.get(b + o, float("nan")) for o in range(-8, 4)}
        # E3 under the global scale
        rJg = {t: mJ[t] / g[t] for t in ts if valid[t]}; rOg = {t: mO[t] / g[t] for t in ts if valid[t]}
        r["e3J"] = rJg[b] / rJg[b - 2] if (b in rJg and b - 2 in rJg) else float("nan")
        r["e3O"] = rOg[b] / rOg[b - 2] if (b in rOg and b - 2 in rOg) else float("nan")
        # E2 per-context jump times under the global scale
        def jumps(A):
            out_ = []
            for j in range(A.shape[1]):
                cx = {t: A[t, j] / g[t] for t in ts if valid[t] and A[t, j] > 0}
                pr = [t for t in range(15) if t in cx and t + 1 in cx]
                if pr:
                    out_.append(max(pr, key=lambda t: np.log(cx[t + 1]) - np.log(cx[t])))
            return out_
        r["jJ"], r["jO"] = jumps(AJ), jumps(AO)
        rows.append(r)
    L = [r for r in rows if r["live"]]
    out = {"n_cases": len(rows), "n_live": len(L)}
    # E1
    e1 = [r for r in L if r["t_break"] is not None]
    for r in e1:
        r["e1"] = abs(r["t_break"] - r["b"]) <= 1
    out["E1"] = boot(e1, lambda xs: float(np.mean([x["e1"] for x in xs])), rng)
    tbs = np.array([r["b"] for r in e1]); tbr = np.array([r["t_break"] for r in e1])
    null1 = [float(np.mean(np.abs(tbr - rng.permutation(tbs)) <= 1)) for _ in range(NB)]
    out["E1_null_p95"] = float(np.percentile(null1, 95)); out["E1_null_median"] = float(np.median(null1))
    out["E1_reading"] = "H_signature not refuted" if out["E1"]["lo"] > out["E1_null_p95"] else ("refuted" if out["E1"]["hi"] <= out["E1_null_p95"] else "not separated")
    # E2
    conc = lambda js: float(np.mean(np.abs(np.array(js) - np.median(js)) <= 1))
    e2 = [r for r in L if len(r["jJ"]) >= 6 and len(r["jO"]) >= 6]
    for r in e2:
        mix = [r["jJ"][i] for i in rng.choice(len(r["jJ"]), 3, replace=False)] + [r["jO"][i] for i in rng.choice(len(r["jO"]), 3, replace=False)]
        r["cJ"], r["cO"], r["cMix"] = conc(r["jJ"]), conc(r["jO"]), conc(mix); r["d2"] = r["cJ"] - r["cMix"]
    out["E2_diff"] = boot(e2, lambda xs: float(np.mean([x["d2"] for x in xs])), rng)
    out["E2_concJ"] = boot(e2, lambda xs: float(np.mean([x["cJ"] for x in xs])), rng); out["E2_concO"] = boot(e2, lambda xs: float(np.mean([x["cO"] for x in xs])), rng)
    out["E2_concMix"] = boot(e2, lambda xs: float(np.mean([x["cMix"] for x in xs])), rng)
    out["E2_reading"] = "H_context-event not refuted" if out["E2_diff"]["lo"] > 0 else "refuted"
    # E3
    e3 = [r for r in L if np.isfinite(r["e3J"]) and np.isfinite(r["e3O"])]
    out["E3_J"] = boot(e3, lambda xs: float(np.median([x["e3J"] for x in xs])), rng); out["E3_O"] = boot(e3, lambda xs: float(np.median([x["e3O"] for x in xs])), rng)
    J, O = out["E3_J"], out["E3_O"]
    out["E3_reading"] = ("H_old-decline-global refuted" if (J["lo"] >= 1.2 or O["lo"] >= 0.8) else "not refuted" if (J["hi"] < 1.2 and O["hi"] < 0.8) else "not separated")
    # E4
    e4 = [r for r in L if r["t_rate"] is not None]
    mode = collections.Counter(r["t_rate"] for r in e4).most_common(1)[0][0]
    out["E4_mode"] = f"T_{mode}"; out["E4_share"] = float(np.mean([r["t_rate"] == mode for r in e4]))
    null4 = []
    for _ in range(NB):
        picks = [r["pairs"][rng.integers(len(r["pairs"]))] for r in e4]
        null4.append(collections.Counter(picks).most_common(1)[0][1] / len(e4))
    out["E4_null_p95"] = float(np.percentile(null4, 95)); out["E4_reading"] = "H_drift refuted" if out["E4_share"] > out["E4_null_p95"] else "H_drift not refuted"
    out["E4_rate_dist"] = dict(sorted(collections.Counter(f"T_{r['t_rate']}" for r in e4).items()))
    # reported
    gr = [r for r in L if np.isfinite(r["gain_rel"])]
    out["gain_into_tb"] = boot([r for r in L if np.isfinite(r["gain"])], lambda xs: float(np.median([x["gain"] for x in xs])), rng)
    out["gain_over_elsewhere"] = boot(gr, lambda xs: float(np.median([x["gain_rel"] for x in xs])), rng)
    out["JO_aligned_median"] = {o: float(np.nanmedian([r["jo_aligned"][o] for r in L])) for o in range(-8, 4)}
    out["valid_share"] = {f"T_{t}": float(np.mean([r["valid"][t] for r in rows])) for t in ts}
    out["strata"] = {"layers_0_3": sum(r["layer"] <= 3 for r in L), "tb_dist": dict(sorted(collections.Counter(r["b"] for r in L).items()))}
    print(f"cases {len(rows)}, live {len(L)} | E1 share {fmt(out['E1'])} null p95 {out['E1_null_p95']:.3f} (median {out['E1_null_median']:.3f}) -> {out['E1_reading']}")
    print(f"E2 J conc {fmt(out['E2_concJ'])} mixed {fmt(out['E2_concMix'])} O* {fmt(out['E2_concO'])} diff {fmt(out['E2_diff'])} -> {out['E2_reading']}")
    print(f"E3 under g_L: J ratio {fmt(out['E3_J'])} O* ratio {fmt(out['E3_O'])} -> {out['E3_reading']}")
    print(f"E4 mode {out['E4_mode']} share {out['E4_share']:.3f} null p95 {out['E4_null_p95']:.3f} -> {out['E4_reading']} | rate dist {out['E4_rate_dist']}")
    print(f"gain into t_b {fmt(out['gain_into_tb'])}; over the case's gain elsewhere {fmt(out['gain_over_elsewhere'])} | J/O* aligned medians {{{', '.join(f'{o:+d}: {v:.2f}' for o, v in out['JO_aligned_median'].items())}}}")
    print(f"valid share {{{', '.join(f'{k} {v:.2f}' for k, v in out['valid_share'].items())}}} | live at layers 0-3: {out['strata']['layers_0_3']}; t_b dist {out['strata']['tb_dist']}")
    if a.verdict:
        Vd = json.load(open(a.verdict)); print("VERDICT rules:", {k: (x.get("verdict") if isinstance(x, dict) else x) for k, x in Vd["rules"].items()})
        for k in ("E1", "E2", "E3", "E4"):
            x = Vd["rules"][k]; print("  ", k, {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in x.items() if kk in ("value", "lo", "hi", "null_p95", "share", "verdict", "J", "O")})
    json.dump(out, open(run.parent / "recount_fable_birthobject.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
