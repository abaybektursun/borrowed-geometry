"""Independent recount of SPEC5 amendment 5b (different-model read). NumPy only, banks and items only.

    python3 studies/reuse/results/dating/read/recount_read.py

Reads: inputs/dating_items.json, results/dating/1/t<nn>/dating/<pole>__c<k>.npz (case captures),
results/dating/2/t<nn>/scale/<pole>.npz (5b scale captures), results/dating/1/t15/scale/<pole>.npz (the dating
run's own T_15 scale capture), results/birth/verdict_birth.json (live = not cancelled), results/birth/explore_rhoP_O.json.
Writes: read/recount_read.json (every per-case quantity and every rule) and prints a summary.
Bootstrap: over neurons (pole without its sign), 2,000 draws, seed 2, 95% percentile.
"""
import json
import pathlib

import numpy as np

R = pathlib.Path(__file__).resolve().parents[3]          # studies/reuse
OUT = pathlib.Path(__file__).resolve().parent
items = json.loads((R / "inputs/dating_items.json").read_text())
cases, TS = items["cases"], list(items["grid_ts"])
NT = len(TS)
assert TS == list(range(16))
bv = json.loads((R / "results/birth/verdict_birth.json").read_text())
cancelled = {r["job"]: bool(r["cancelled"]) for k in ("primary_birth", "fresh_birth") for r in bv["cases"][k]}
explore = json.loads((R / "results/birth/explore_rhoP_O.json").read_text())


def a_P(z, pole):
    s = 1.0 if pole[-1] == "+" else -1.0
    g, u = z["gP"].astype(np.float64), z["uP"].astype(np.float64)
    a = s * (g / (1.0 + np.exp(-g))) * u
    assert np.max(np.abs(a - z["aP"])) <= 1e-12 * max(1.0, np.max(np.abs(a))), pole
    return a


# ---------------------------------------------------------------- raw means on J and O* per case per load
mJ, mO = np.zeros((len(cases), NT)), np.zeros((len(cases), NT))
nJ_all = []
for i, c in enumerate(cases):
    nJ, nO = len(c["J_tok"]), len(c["O_tok"])
    nJ_all.append((nJ, nO))
    for t in TS:
        z = np.load(R / f"results/dating/1/t{t:02d}/dating/{c['pole']}__c{c['c']}.npz")
        assert str(z["t"]) == f"T_{t}" and str(z["pole"]) == c["pole"]
        assert z["tok"].tolist() == c["J_tok"] + c["O_tok"] and z["side"].tolist() == ["J"] * nJ + ["O"] * nO
        a = a_P(z, c["pole"])
        mJ[i, t], mO[i, t] = a[:nJ].mean(), a[nJ:].mean()

# ---------------------------------------------------------------- 5b scales: median (and mean, for E) of a_P over the 50 scale contexts
poles = sorted({c["pole"] for c in cases})
med, mean, scale_tok_ok = {}, {}, True
for p in poles:
    stok = next(c["scale_tok"] for c in cases if c["pole"] == p)
    med[p], mean[p] = np.zeros(NT), np.zeros(NT)
    for t in TS:
        z = np.load(R / f"results/dating/2/t{t:02d}/scale/{p}.npz")
        assert str(z["t"]) == f"T_{t}" and str(z["pole"]) == p
        scale_tok_ok &= z["tok"].tolist() == stok
        a = a_P(z, p)
        assert a.size == 50
        med[p][t], mean[p][t] = np.median(a), a.mean()
assert scale_tok_ok
# the dating run's own T_15 scale capture (the 5b scale gate's comparison)
med15_dating = {}
for p in poles:
    z = np.load(R / f"results/dating/1/t15/scale/{p}.npz")
    med15_dating[p] = float(np.median(a_P(z, p)))
S = np.array([med[c["pole"]] for c in cases])
S_mean = np.array([mean[c["pole"]] for c in cases])
S_bank = np.array([[c["s_P"][f"T_{t}"] for t in TS] for c in cases])


def per_case(mj, mo, s, birth):
    valid = s > 0.01 * s[-1]
    rJ, rO = np.full(NT, np.nan), np.full(NT, np.nan)
    rJ[valid], rO[valid] = mj[valid] / s[valid], mo[valid] / s[valid]
    adj = [t for t in range(NT - 1) if valid[t] and valid[t + 1]]
    pairs = [t for t in adj if rJ[t] > 0 and rJ[t + 1] >= 2 * rJ[t] and rJ[t + 1] >= 0.1]
    ratios = [rJ[t + 1] / rJ[t] for t in adj if rJ[t] > 0]
    vt = np.flatnonzero(valid)
    mx = rJ[vt].max()
    b_act = int(vt[np.argmax(rJ[vt] >= 0.5 * mx)])
    ok2 = bool(valid[birth] and valid[birth - 2])
    return dict(valid=valid, rJ=rJ, rO=rO, pairs=pairs, b_act=b_act, argmax=int(vt[np.argmax(rJ[vt])]), first_valid=int(vt[0]),
                largest=max(ratios) if ratios else np.nan, ok2=ok2,
                d2J=rJ[birth] / rJ[birth - 2] if ok2 else np.nan, d2O=rO[birth] / rO[birth - 2] if ok2 else np.nan,
                rJ_tb2=rJ[birth - 2] if ok2 else np.nan)


def rows_for(Sx):
    out = []
    for i, c in enumerate(cases):
        x = per_case(mJ[i], mO[i], Sx[i], c["birth"])
        x.update(job=c["job"], set=c["set"], pole=c["pole"], neuron=c["pole"][:-1], birth=c["birth"], live=not cancelled[c["job"]], i=i)
        x["has_pair"] = bool(x["pairs"])
        x["within1"] = abs(x["b_act"] - c["birth"]) <= 1
        out.append(x)
    return out


rng_seed = 2


def boot(rs, stat, n=2000, seed=rng_seed):
    """Percentile bootstrap over neurons: draw neurons with replacement, keep all their cases."""
    by = {}
    for r in rs:
        by.setdefault(r["neuron"], []).append(r)
    keys = sorted(by)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        pick = rng.integers(0, len(keys), len(keys))
        vals.append(stat([r for k in pick for r in by[keys[k]]]))
    vals = np.array(vals, float)
    fin = vals[np.isfinite(vals)]
    return {"value": float(stat(rs)), "lo": float(np.percentile(fin, 2.5)), "hi": float(np.percentile(fin, 97.5)), "n": len(rs), "n_neurons": len(keys),
            "n_nonfinite_draws": int((~np.isfinite(vals)).sum())}


share = lambda key: (lambda rs: float(np.mean([bool(r[key]) for r in rs])))


def medf(key):
    def f(rs):
        v = [r[key] for r in rs if np.isfinite(r[key])]
        return float(np.median(v)) if v else np.nan
    return f


def side(b, line):
    return "above" if b["lo"] > line else "below" if b["hi"] < line else "contains"


def d2_read(bJ, bO):
    if bJ["lo"] >= 1.2 or bO["lo"] >= 0.8:
        return "H_old-decline refuted"
    if bJ["hi"] < 1.2 and bO["hi"] < 0.8:
        return "H_old-decline not refuted"
    return "not separated"


def rules(rows):
    res = {}
    for tag in ("primary", "fresh"):
        L = [r for r in rows if r["set"] == tag and r["live"]]
        d1 = boot(L, share("has_pair"))
        d1.update(k=sum(r["has_pair"] for r in L), side=side(d1, 0.5))
        L2 = [r for r in L if r["ok2"]]
        bJ, bO = boot(L2, medf("d2J")), boot(L2, medf("d2O"))
        d3 = boot(L, share("within1"))
        d3.update(k=sum(r["within1"] for r in L), side=side(d3, 2 / 3))
        lar = boot(L, medf("largest"))
        res[tag] = {"n_live": len(L), "D1": d1, "D2_J": bJ, "D2_O": bO, "D2": d2_read(bJ, bO), "D2_n_without_tb2": sum(not r["ok2"] for r in L),
                    "D2_n_rJ_tb2_nonpos": sum(1 for r in L2 if r["rJ_tb2"] <= 0), "D3": d3, "largest_median": lar}
    return res


rows = rows_for(S)
RES = {"seed": rng_seed, "n_boot": 2000, "rules_5b": rules(rows)}

# ---------------------------------------------------------------- gates
RES["scale_gate"] = {"max_abs_diff_T15_5b_vs_dating": max(abs(med[p][15] - med15_dating[p]) for p in poles),
                     "failing_input_next_pole": max(abs(med[p][15] - med15_dating[poles[(k + 1) % len(poles)]]) for k, p in enumerate(poles)),
                     "n_nonpositive_T15": int((S[:, 15] <= 0).sum()),
                     "valid_share_all_cases": {t: float((S[:, t] > 0.01 * S[:, 15]).mean()) for t in TS}}
RES["scale_gate"]["min_valid_share_from_T9"] = min(RES["scale_gate"]["valid_share_all_cases"][t] for t in range(9, 16))
idx = {c["job"]: i for i, c in enumerate(cases)}
dev, dev_other = [], []
for k, r in enumerate(explore):
    i = idx[r["job"]]
    b = cases[i]["birth"]
    ours = mJ[i, b - 1] / mJ[i, b]
    dev.append(abs(ours - r["rho_P_J"]))
    dev_other.append(abs(ours - explore[(k + 1) % len(explore)]["rho_P_J"]))
RES["anchor_gate"] = {"n": len(dev), "median_abs_dev": float(np.median(dev)), "max_abs_dev": float(np.max(dev)), "n_over_1e-2": int(np.sum(np.array(dev) > 1e-2)),
                      "failing_input_median": float(np.median(dev_other)), "explore_jobs_equal_live": sorted(r["job"] for r in explore) == sorted(r["job"] for r in rows if r["live"])}
# bank comparison (reported in the verdict, not gated)
ip = [next(i for i, c in enumerate(cases) if c["pole"] == p) for p in poles]
rb = np.abs(S[ip] - S_bank[ip]) / np.abs(S_bank[ip])
RES["bank_comparison"] = {t: {"median_rel": float(np.median(rb[:, t])), "max_rel": float(rb[:, t].max()), "n_over_5pct": int((rb[:, t] > 0.05).sum())} for t in TS}

# ---------------------------------------------------------------- reported quantities checked in the write-up
live = {tag: [r for r in rows if r["set"] == tag and r["live"]] for tag in ("primary", "fresh")}
rep = {}
for tag, L in live.items():
    pairs = [(r, t) for r in L for t in r["pairs"]]
    tb = lambda r: r["birth"]
    rep[tag] = {
        "n_pairs": len(pairs), "n_pairs_ending_at_tb": sum(t == tb(r) - 1 for r, t in pairs),
        "n_pairs_starting_before_tb_minus_1": sum(t < tb(r) - 1 for r, t in pairs), "n_pairs_after_tb": sum(t >= tb(r) for r, t in pairs),
        "n_cases_with_pair": sum(r["has_pair"] for r in L),
        "n_cases_all_pairs_before_tb_minus_1": sum(1 for r in L if r["pairs"] and all(t < tb(r) - 1 for t in r["pairs"])),
        "pairs_by_first_t": {t: sum(1 for _, x in pairs if x == t) for t in TS[:-1]},
        "n_pairs_first_T1_T4": sum(1 for _, x in pairs if 1 <= x <= 4), "n_pairs_first_T0_T4": sum(1 for _, x in pairs if x <= 4),
        "D1_from_T5": boot(L, lambda rs: float(np.mean([any(t >= 5 for t in r["pairs"]) for r in rs]))),
        "D1_from_T9": boot(L, lambda rs: float(np.mean([any(t >= 9 for t in r["pairs"]) for r in rs]))),
        "b_act_hist": {t: sum(r["b_act"] == t for r in L) for t in TS},
        "n_b_act_T0_T4": sum(r["b_act"] <= 4 for r in L), "n_b_act_T1_T3": sum(1 <= r["b_act"] <= 3 for r in L),
        "n_b_act_eq_first_valid": sum(r["b_act"] == r["first_valid"] for r in L),
        "n_argmax_T0_T4": sum(r["argmax"] <= 4 for r in L), "n_argmax_T0_T1": sum(r["argmax"] <= 1 for r in L),
        "birth_hist": {t: sum(r["birth"] == t for r in L) for t in TS},
        "tb_minus_bact": {"median": float(np.median([r["birth"] - r["b_act"] for r in L])),
                          "q25": float(np.percentile([r["birth"] - r["b_act"] for r in L], 25)), "q75": float(np.percentile([r["birth"] - r["b_act"] for r in L], 75))},
        "curves": {t: {"rJ_med": float(np.nanmedian([r["rJ"][t] for r in L])), "rJ_q25": float(np.nanpercentile([r["rJ"][t] for r in L], 25)),
                       "rJ_q75": float(np.nanpercentile([r["rJ"][t] for r in L], 75)), "rO_med": float(np.nanmedian([r["rO"][t] for r in L])),
                       "n_valid": int(sum(r["valid"][t] for r in L)), "s_med": float(np.median([S[r["i"], t] for r in L])),
                       "share_rJ_in_0.5_2": float(np.mean([0.5 <= r["rJ"][t] <= 2 for r in L if r["valid"][t]])) if any(r["valid"][t] for r in L) else np.nan}
                   for t in TS},
        "valid_share_all": {t: float(np.mean([r["valid"][t] for r in rows if r["set"] == tag])) for t in TS},
        "valid_share_live": {t: float(np.mean([r["valid"][t] for r in L])) for t in TS},
        "rJ_tb2_med": float(np.nanmedian([r["rJ"][r["birth"] - 2] for r in L])), "rJ_tb_med": float(np.nanmedian([r["rJ"][r["birth"]] for r in L])),
        "rO_tb2_med": float(np.nanmedian([r["rO"][r["birth"] - 2] for r in L])), "rO_tb_med": float(np.nanmedian([r["rO"][r["birth"]] for r in L])),
        "aligned_rJ": {d: float(np.nanmedian([r["rJ"][r["birth"] + d] for r in L if 0 <= r["birth"] + d < NT])) for d in range(-8, 4)},
        "aligned_n": {d: int(sum(1 for r in L if 0 <= r["birth"] + d < NT and np.isfinite(r["rJ"][r["birth"] + d]))) for d in range(-8, 4)},
        "aligned_rO": {d: float(np.nanmedian([r["rO"][r["birth"] + d] for r in L if 0 <= r["birth"] + d < NT])) for d in range(-8, 4)},
        "nJ_hist": dict(sorted({n: sum(1 for r in L if nJ_all[r["i"]][0] == n) for n in set(nJ_all[r["i"]][0] for r in L)}.items())),
        "nO_hist": dict(sorted({n: sum(1 for r in L if nJ_all[r["i"]][1] == n) for n in set(nJ_all[r["i"]][1] for r in L)}.items())),
    }
    # D2 variants on the rule's 148/91 rows: drop r_J(t_b-2) <= 0 (seed-1 recount's guard) and set those rows to +inf (a rise from <= 0)
    L2 = [r for r in L if r["ok2"]]
    nonpos = [r for r in L2 if r["rJ_tb2"] <= 0]
    rep[tag]["D2_nonpos_cases"] = [{"job": r["job"], "rJ_tb2": float(r["rJ_tb2"]), "rJ_tb": float(r["rJ"][r["birth"]]), "ratio": float(r["d2J"])} for r in nonpos]
    rep[tag]["D2_J_drop_nonpos"] = boot([r for r in L2 if r["rJ_tb2"] > 0], medf("d2J"))
    rep[tag]["D2_J_nonpos_as_inf"] = boot([dict(r, d2J_inf=(np.inf if r["rJ_tb2"] <= 0 and r["rJ"][r["birth"]] > 0 else r["d2J"])) for r in L2],
                                          lambda rs: float(np.median([r["d2J_inf"] for r in rs])))
    # names/neurons
    rep[tag]["n_neurons"] = len({r["neuron"] for r in L})
    rep[tag]["n_poles"] = len({r["pole"] for r in L})
# the decline at non-birth checkpoints (control for "the birth is the old cluster's decline")
for tag, L in live.items():
    at_tb, off_tb = [], []
    for r in L:
        own = r["d2O"]
        others = [r["rO"][t] / r["rO"][t - 2] for t in range(2, NT) if t != r["birth"] and r["valid"][t] and r["valid"][t - 2]]
        if np.isfinite(own) and others:
            at_tb.append(own)
            off_tb.append(float(np.median(others)))
    rep[tag]["rO_two_step_ratio_at_tb_vs_case_median_elsewhere"] = {"n": len(at_tb), "median_at_tb": float(np.median(at_tb)), "median_elsewhere": float(np.median(off_tb)),
                                                                     "share_tb_lower": float(np.mean(np.array(at_tb) < np.array(off_tb)))}
    # same at the same checkpoint index: for each case, the O* ratio at t_b vs the median O* ratio at that checkpoint over cases born elsewhere
    diffs = []
    for r in L:
        if not np.isfinite(r["d2O"]):
            continue
        t = r["birth"]
        pool = [q["rO"][t] / q["rO"][t - 2] for q in L if q["birth"] != t and q["valid"][t] and q["valid"][t - 2]]
        if pool:
            diffs.append((r["d2O"], float(np.median(pool))))
    rep[tag]["rO_two_step_ratio_at_tb_vs_same_checkpoint_other_births"] = {"n": len(diffs), "median_at_tb": float(np.median([a for a, _ in diffs])),
                                                                           "median_same_t_other_births": float(np.median([b for _, b in diffs])),
                                                                           "share_tb_lower": float(np.mean([a < b for a, b in diffs]))}
    # J/O* crossing: share of cases with r_J < r_O at t_b-1 and r_J >= r_O at t_b; and median r_J/r_O at t_b
    rep[tag]["J_over_O_at_tb_median"] = float(np.nanmedian([r["rJ"][r["birth"]] / r["rO"][r["birth"]] for r in L]))
    rep[tag]["J_over_O_at_tb2_median"] = float(np.nanmedian([r["rJ"][r["birth"] - 2] / r["rO"][r["birth"] - 2] for r in L]))
RES["reported_5b"] = rep

# ---------------------------------------------------------------- exploratory scale variants (E)
def summarise(Sx, label):
    rr = rows_for(Sx)
    ru = rules(rr)
    cur = {}
    for tag in ("primary", "fresh"):
        L = [r for r in rr if r["set"] == tag and r["live"]]
        cur[tag] = {t: float(np.nanmedian([r["rJ"][t] for r in L])) if any(r["valid"][t] for r in L) else np.nan for t in TS}
        cur[tag + "_O"] = {t: float(np.nanmedian([r["rO"][t] for r in L])) if any(r["valid"][t] for r in L) else np.nan for t in TS}
        cur[tag + "_valid"] = {t: float(np.mean([r["valid"][t] for r in L])) for t in TS}
        cur[tag + "_bact_T0_T4"] = sum(r["b_act"] <= 4 for r in L)
        cur[tag + "_pairs_at_tb"] = sum((r["birth"] - 1) in r["pairs"] for r in L)
    return {"label": label, "rules": ru, "curves": cur}


EXP = {}
EXP["E1_mean_scale"] = summarise(S_mean, "s_P(t) = mean of a_P over the 50 scale contexts (5b capture) instead of the median")
EXP["E2_fixed_T15_scale"] = summarise(np.repeat(S[:, 15:16], NT, axis=1), "s_P(t) = s_P(T_15) at every t (raw mean a_P on J over the T_15 5b median); every pair valid")
# E3 as a filter on the D2 rows: cases whose scale at t_b-2 and t_b is at least half the pole's peak scale over the grid
for tag in ("primary", "fresh"):
    L2 = [r for r in rows if r["set"] == tag and r["live"] and r["ok2"]]
    keep = [r for r in L2 if S[r["i"], r["birth"] - 2] >= 0.5 * S[r["i"]].max() and S[r["i"], r["birth"]] >= 0.5 * S[r["i"]].max()]
    keep_tb2 = [r for r in L2 if S[r["i"], r["birth"] - 2] >= 0.5 * S[r["i"]].max()]
    EXP.setdefault("E3_D2_on_cases_with_scale_at_half_peak", {})[tag] = {
        "n_rule_rows": len(L2), "n_kept_both": len(keep), "D2_J": boot(keep, medf("d2J")) if len(keep) > 3 else None,
        "D2_O": boot(keep, medf("d2O")) if len(keep) > 3 else None,
        "n_kept_tb2_only": len(keep_tb2),
        "scale_ratio_tb_over_tb2_median": float(np.median([S[r["i"], r["birth"]] / S[r["i"], r["birth"] - 2] for r in L2])),
        "raw_J_ratio_median": float(np.median([mJ[r["i"], r["birth"]] / mJ[r["i"], r["birth"] - 2] for r in L2])),
        "raw_O_ratio_median": float(np.median([mO[r["i"], r["birth"]] / mO[r["i"], r["birth"] - 2] for r in L2])),
        "raw_J_over_O_ratio_of_ratios_median": boot(L2, lambda rs: float(np.median([(mJ[r["i"], r["birth"]] / mO[r["i"], r["birth"]]) / (mJ[r["i"], r["birth"] - 2] / mO[r["i"], r["birth"] - 2]) for r in rs]))),
    }
    # b_act over checkpoints at or after the pole's peak scale (scale at least half its peak), D3-like
    L = [r for r in rows if r["set"] == tag and r["live"]]
    def bact_half(r):
        i = r["i"]
        ok = (S[i] >= 0.5 * S[i].max())
        vt = np.flatnonzero(ok)
        rJ = mJ[i] / S[i]
        mx = rJ[vt].max()
        return int(vt[np.argmax(rJ[vt] >= 0.5 * mx)])
    for r in L:
        r["b_half"] = bact_half(r)
        r["within1_half"] = abs(r["b_half"] - r["birth"]) <= 1
    EXP["E3_D2_on_cases_with_scale_at_half_peak"][tag]["D3_like_bact_on_checkpoints_with_scale_at_half_peak"] = boot(L, share("within1_half"))
    EXP["E3_D2_on_cases_with_scale_at_half_peak"][tag]["share_cases_scale_half_peak_at_tb"] = float(np.mean([S[r["i"], r["birth"]] >= 0.5 * S[r["i"]].max() for r in L]))
    EXP["E3_D2_on_cases_with_scale_at_half_peak"][tag]["peak_t_hist"] = {t: int(sum(int(np.argmax(S[r["i"]])) == t for r in L)) for t in TS}
RES["exploratory"] = EXP

# ---------------------------------------------------------------- per-case agreement with the verdict and the seed-1 recount
V5 = json.loads((R / "results/dating/amend5b/verdict_dating.json").read_text())
vc = {r["job"]: r for r in V5["cases"]}
mx = {"s_P": 0.0, "r_J": 0.0, "r_O": 0.0, "mean_J": 0.0, "d2J": 0.0, "d2O": 0.0}
mism = {"b_act": 0, "pairs": 0, "valid": 0, "live": 0}
for r in rows:
    v = vc[r["job"]]
    mx["s_P"] = max(mx["s_P"], float(np.max(np.abs(np.array(v["s_P"]) - S[r["i"]]))))
    mx["mean_J"] = max(mx["mean_J"], float(np.max(np.abs(np.array(v["mean_J"]) - mJ[r["i"]]))))
    for k, mine in (("r_J", r["rJ"]), ("r_O", r["rO"])):
        theirs = np.array(v[k], float)
        assert np.array_equal(np.isfinite(theirs), np.isfinite(mine)), r["job"]
        f = np.isfinite(mine)
        mx[k] = max(mx[k], float(np.max(np.abs(theirs[f] - mine[f]))))
    for k in ("d2J", "d2O"):
        if np.isfinite(r[k]):
            mx[k] = max(mx[k], abs(v[k] - r[k]))
    mism["b_act"] += v["b_act"] != r["b_act"]
    mism["pairs"] += v["doubling_pairs"] != r["pairs"]
    mism["valid"] += v["valid"] != r["valid"].tolist()
    mism["live"] += v["live"] != r["live"]
RES["agreement_with_verdict_per_case"] = {"max_abs_diff": mx, "n_mismatch": mism}

(OUT / "recount_read.json").write_text(json.dumps(RES, indent=1, default=lambda x: x.tolist() if isinstance(x, np.ndarray) else float(x) if isinstance(x, (np.floating, np.integer, np.bool_)) else str(x)))

f3 = lambda b: f"{b['value']:.3f} [{b['lo']:.3f}, {b['hi']:.3f}] (n {b['n']}, neurons {b['n_neurons']})"
for tag in ("primary", "fresh"):
    x = RES["rules_5b"][tag]
    print(tag, "live", x["n_live"])
    print("  D1", f3(x["D1"]), "k", x["D1"]["k"], x["D1"]["side"])
    print("  D2 J", f3(x["D2_J"]), " O", f3(x["D2_O"]), x["D2"], "without tb-2", x["D2_n_without_tb2"], "rJ(tb-2)<=0", x["D2_n_rJ_tb2_nonpos"])
    print("  D3", f3(x["D3"]), "k", x["D3"]["k"], x["D3"]["side"])
    print("  largest", f3(x["largest_median"]))
print("scale gate", {k: v for k, v in RES["scale_gate"].items() if k != "valid_share_all_cases"})
print("anchor", RES["anchor_gate"])
print("agreement", RES["agreement_with_verdict_per_case"])
