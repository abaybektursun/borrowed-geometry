"""Exploratory checks for the different-model read of SPEC5 amendment 5b (no rule attaches; labelled exploratory).

    python3 studies/reuse/results/dating/read/exploratory_read.py

X1  s_P(t) = median of a_P over the pole's 50 scale contexts minus the case's own J and O* contexts (the clusters are 12 to 24 of
    the 50; the 5b median includes them).
X2  the rules' room: the ceiling on D3 given where r_J's maximum falls; the T_9-on b_act variant; b_act at the first valid checkpoint.
X3  the pole's scale relative to its own peak per checkpoint (the "hundredth of its peak" sentence).
X4  the scale-free quantity: (mean J / mean O*) at t_b over that at t_b-2, which no choice of s_P changes.
Bootstrap over neurons, 2,000 draws, seed 2, 95% percentile. Writes read/exploratory_read.json.
"""
import json
import pathlib

import numpy as np

R = pathlib.Path(__file__).resolve().parents[3]
OUT = pathlib.Path(__file__).resolve().parent
items = json.loads((R / "inputs/dating_items.json").read_text())
cases, TS, NT = items["cases"], list(items["grid_ts"]), 16
bv = json.loads((R / "results/birth/verdict_birth.json").read_text())
cancelled = {r["job"]: bool(r["cancelled"]) for k in ("primary_birth", "fresh_birth") for r in bv["cases"][k]}


def a_P(z, pole):
    s = 1.0 if pole[-1] == "+" else -1.0
    g, u = z["gP"].astype(np.float64), z["uP"].astype(np.float64)
    return s * (g / (1.0 + np.exp(-g))) * u


mJ, mO = np.zeros((len(cases), NT)), np.zeros((len(cases), NT))
S, S_oth = np.zeros((len(cases), NT)), np.zeros((len(cases), NT))
scale_cache = {}
for t in TS:
    for i, c in enumerate(cases):
        z = np.load(R / f"results/dating/1/t{t:02d}/dating/{c['pole']}__c{c['c']}.npz")
        a = a_P(z, c["pole"])
        nJ = len(c["J_tok"])
        mJ[i, t], mO[i, t] = a[:nJ].mean(), a[nJ:].mean()
        key = (c["pole"], t)
        if key not in scale_cache:
            zs = np.load(R / f"results/dating/2/t{t:02d}/scale/{c['pole']}.npz")
            scale_cache[key] = (zs["tok"].tolist(), a_P(zs, c["pole"]))
        tok, asc = scale_cache[key]
        own = set(c["J_tok"]) | set(c["O_tok"])
        keep = np.array([x not in own for x in tok])
        S[i, t], S_oth[i, t] = np.median(asc), np.median(asc[keep])

live = [i for i, c in enumerate(cases) if not cancelled[c["job"]]]
sets = {tag: [i for i in live if cases[i]["set"] == tag] for tag in ("primary", "fresh")}
neuron = [c["pole"][:-1] for c in cases]


def boot(ids, stat, n=2000, seed=2):
    by = {}
    for i in ids:
        by.setdefault(neuron[i], []).append(i)
    keys = sorted(by)
    rng = np.random.default_rng(seed)
    v = []
    for _ in range(n):
        pick = rng.integers(0, len(keys), len(keys))
        v.append(stat([i for k in pick for i in by[keys[k]]]))
    v = np.array(v, float)
    f = v[np.isfinite(v)]
    return {"value": float(stat(ids)), "lo": float(np.percentile(f, 2.5)), "hi": float(np.percentile(f, 97.5)), "n": len(ids)}


def case(i, Sx, from_t=0):
    s = Sx[i]
    valid = (s > 0.01 * s[-1]) & (np.arange(NT) >= from_t)
    rJ, rO = np.where(valid, mJ[i] / np.where(valid, s, 1), np.nan), np.where(valid, mO[i] / np.where(valid, s, 1), np.nan)
    b = cases[i]["birth"]
    adj = [t for t in range(NT - 1) if valid[t] and valid[t + 1]]
    pairs = [t for t in adj if rJ[t] > 0 and rJ[t + 1] >= 2 * rJ[t] and rJ[t + 1] >= 0.1]
    vt = np.flatnonzero(valid)
    mx = np.nanmax(rJ[vt])
    b_act = int(vt[np.argmax(rJ[vt] >= 0.5 * mx)])
    ok2 = bool(valid[b] and valid[b - 2])
    return dict(valid=valid, rJ=rJ, rO=rO, pairs=pairs, b_act=b_act, argmax=int(vt[np.nanargmax(rJ[vt])]), first_valid=int(vt[0]), ok2=ok2,
                d2J=rJ[b] / rJ[b - 2] if ok2 else np.nan, d2O=rO[b] / rO[b - 2] if ok2 else np.nan)


def medf(vals):
    return lambda ids: float(np.nanmedian([vals[i] for i in ids]))


def rules(Sx, from_t=0):
    C = {i: case(i, Sx, from_t) for i in live}
    out = {}
    for tag, ids in sets.items():
        ids2 = [i for i in ids if C[i]["ok2"]]
        d2J, d2O = {i: C[i]["d2J"] for i in ids2}, {i: C[i]["d2O"] for i in ids2}
        bJ, bO = boot(ids2, medf(d2J)), boot(ids2, medf(d2O))
        d2 = "H_old-decline refuted" if (bJ["lo"] >= 1.2 or bO["lo"] >= 0.8) else "H_old-decline not refuted" if (bJ["hi"] < 1.2 and bO["hi"] < 0.8) else "not separated"
        d1 = boot(ids, lambda xs: float(np.mean([bool(C[i]["pairs"]) for i in xs])))
        d3 = boot(ids, lambda xs: float(np.mean([abs(C[i]["b_act"] - cases[i]["birth"]) <= 1 for i in xs])))
        side = lambda b, line: "above" if b["lo"] > line else "below" if b["hi"] < line else "contains"
        out[tag] = {"D1": d1, "D1_side": side(d1, 0.5), "D2_J": bJ, "D2_O": bO, "D2": d2, "D3": d3, "D3_side": side(d3, 2 / 3),
                    "n_D2_rows": len(ids2), "n_rJ_tb2_nonpos": sum(1 for i in ids2 if C[i]["rJ"][cases[i]["birth"] - 2] <= 0),
                    "curve_rJ": {t: float(np.nanmedian([C[i]["rJ"][t] for i in ids])) if any(C[i]["valid"][t] for i in ids) else None for t in TS},
                    "curve_rO": {t: float(np.nanmedian([C[i]["rO"][t] for i in ids])) if any(C[i]["valid"][t] for i in ids) else None for t in TS},
                    "valid_share": {t: float(np.mean([C[i]["valid"][t] for i in ids])) for t in TS},
                    "n_b_act_T0_T4": sum(C[i]["b_act"] <= 4 for i in ids),
                    "aligned_rJ": {d: float(np.nanmedian([C[i]["rJ"][cases[i]["birth"] + d] for i in ids if 0 <= cases[i]["birth"] + d < NT])) for d in range(-4, 4)},
                    "aligned_rO": {d: float(np.nanmedian([C[i]["rO"][cases[i]["birth"] + d] for i in ids if 0 <= cases[i]["birth"] + d < NT])) for d in range(-4, 4)}}
    return out, C


RES = {}
# X1: scale without the case's own clusters
RES["X1_scale_without_own_clusters"] = rules(S_oth)[0]
RES["X1_scale_without_own_clusters"]["n_scale_contexts_kept"] = {"min": int(50 - max(len(set(c["J_tok"]) | set(c["O_tok"])) for c in cases)),
                                                                 "median": float(np.median([50 - len(set(c["J_tok"]) | set(c["O_tok"])) for c in cases]))}
# X2: room of D3 under the 5b scales
base, C = rules(S)
x2 = {}
for tag, ids in sets.items():
    imposs = [i for i in ids if C[i]["argmax"] < cases[i]["birth"] - 1]          # b_act <= argmax < t_b - 1: within one step impossible
    x2[tag] = {"n": len(ids), "n_argmax_before_tb_minus_1": len(imposs), "D3_ceiling": 1 - len(imposs) / len(ids),
               "n_b_act_first_valid": sum(C[i]["b_act"] == C[i]["first_valid"] for i in ids),
               "n_argmax_T0_T1": sum(C[i]["argmax"] <= 1 for i in ids), "n_argmax_T0_T4": sum(C[i]["argmax"] <= 4 for i in ids)}
r9, C9 = rules(S, from_t=9)
for tag, ids in sets.items():
    x2[tag]["D3_b_act_from_T9"] = r9[tag]["D3"]
    x2[tag]["D1_pairs_from_T9_only_valid_from_T9"] = r9[tag]["D1"]
RES["X2_room"] = x2
# X3: the pole's scale relative to its own peak over the grid
x3 = {}
for tag, ids in sets.items():
    frac = np.array([S[i] / S[i].max() for i in ids])
    x3[tag] = {t: {"median_s_over_peak": float(np.median(frac[:, t])), "share_below_0.01_peak": float(np.mean(frac[:, t] < 0.01)),
                   "share_below_0.1_peak": float(np.mean(frac[:, t] < 0.1))} for t in TS}
    x3[tag]["peak_t"] = {t: int(sum(int(np.argmax(S[i])) == t for i in ids)) for t in TS}
    x3[tag]["s_tb_over_s_tb2_median"] = float(np.median([S[i, cases[i]["birth"]] / S[i, cases[i]["birth"] - 2] for i in ids]))
    x3[tag]["s_tb_over_peak_median"] = float(np.median([S[i, cases[i]["birth"]] / S[i].max() for i in ids]))
RES["X3_scale_vs_peak"] = x3
# X4: the scale-free ratio of ratios, and the rule's ratios decomposed
x4 = {}
for tag, ids in sets.items():
    ok = [i for i in ids if base and C[i]["ok2"]]
    rr = {i: (mJ[i, cases[i]["birth"]] / mO[i, cases[i]["birth"]]) / (mJ[i, cases[i]["birth"] - 2] / mO[i, cases[i]["birth"] - 2]) for i in ok}
    x4[tag] = {"JO_ratio_of_ratios_tb_over_tb2": boot(ok, medf(rr)), "share_over_1": float(np.mean([rr[i] > 1 for i in ok])),
               "J_over_O_at_tb_median": float(np.median([mJ[i, cases[i]["birth"]] / mO[i, cases[i]["birth"]] for i in ok])),
               "share_J_ge_O_at_tb": float(np.mean([mJ[i, cases[i]["birth"]] >= mO[i, cases[i]["birth"]] for i in ok]))}
RES["X4_scale_free"] = x4
RES["base_5b_check"] = {tag: {k: base[tag][k] for k in ("D1", "D2_J", "D2_O", "D3")} for tag in sets}

(OUT / "exploratory_read.json").write_text(json.dumps(RES, indent=1, default=lambda x: float(x) if isinstance(x, (np.floating, np.integer)) else str(x)))
f = lambda b: f"{b['value']:.3f} [{b['lo']:.3f}, {b['hi']:.3f}] (n {b['n']})"
for tag in sets:
    x = RES["X1_scale_without_own_clusters"][tag]
    print(f"X1 {tag}: D1 {f(x['D1'])} {x['D1_side']}; D2 J {f(x['D2_J'])} O {f(x['D2_O'])} -> {x['D2']} (rJ(tb-2)<=0: {x['n_rJ_tb2_nonpos']}); D3 {f(x['D3'])}")
    print("   rJ", {t: None if v is None else round(v, 2) for t, v in x["curve_rJ"].items()})
    print("   rO", {t: None if v is None else round(v, 2) for t, v in x["curve_rO"].items()})
    print("   valid", {t: round(v, 2) for t, v in x["valid_share"].items()})
    print("   aligned rJ", {d: round(v, 2) for d, v in x["aligned_rJ"].items()}, "rO", {d: round(v, 2) for d, v in x["aligned_rO"].items()}, "b_act<=T4", x["n_b_act_T0_T4"])
print("X1 kept scale contexts", RES["X1_scale_without_own_clusters"]["n_scale_contexts_kept"])
for tag in sets:
    x = RES["X2_room"][tag]
    print(f"X2 {tag}:", {k: (f(v) if isinstance(v, dict) else v) for k, v in x.items()})
    print(f"X3 {tag}:", {t: (round(v['median_s_over_peak'], 4), round(v['share_below_0.01_peak'], 2)) for t, v in RES['X3_scale_vs_peak'][tag].items() if isinstance(t, int)},
          "peak_t", RES["X3_scale_vs_peak"][tag]["peak_t"], "s(tb)/s(tb-2)", round(RES["X3_scale_vs_peak"][tag]["s_tb_over_s_tb2_median"], 3),
          "s(tb)/peak", round(RES["X3_scale_vs_peak"][tag]["s_tb_over_peak_median"], 3))
    x = RES["X4_scale_free"][tag]
    print(f"X4 {tag}: (J/O)(tb)/(J/O)(tb-2) {f(x['JO_ratio_of_ratios_tb_over_tb2'])}, share > 1 {x['share_over_1']:.3f}; J/O at tb median {x['J_over_O_at_tb_median']:.3f}, share J >= O at tb {x['share_J_ge_O_at_tb']:.3f}")
    print("base", {k: f(v) for k, v in RES["base_5b_check"][tag].items()})
