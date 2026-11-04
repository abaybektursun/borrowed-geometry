"""Independent recount of E6c (READ_e6ac.md). Offline, NumPy. Banks read-only from the main worktree by absolute path.
Own fall rule, own live rule, own bootstrap (over neurons, percentile, seeds 0 and 1), own weighted quantile. Writes recount_e6c.json beside it."""
import json, pathlib, sys
import numpy as np

MAIN = pathlib.Path("/Users/abaybektursun/projects/interp_research/studies/instruments")
RES = MAIN / "results"
E6C = RES / "e6c/1/t15"
E1 = RES / "e1/1/t15"
E5 = RES / "e5/1/t12/e5/pairs"
OUT = pathlib.Path(__file__).resolve().parent
NB = 2000


def fall(b, a):
    b, a = np.asarray(b, np.float64), np.asarray(a, np.float64)
    p = b > 0
    return float(((b[p] - a[p]) / b[p]).mean()) if p.any() else np.nan, int(p.sum())


def arms(z):
    names = [str(x) for x in z["J_arms"]]
    b, A = z["J_a_before"], z["J_a_after"]
    return {n: fall(b, A[i]) for i, n in enumerate(names)}


def boot(groups, stat, seed):
    keys = sorted(groups)
    rng = np.random.default_rng(seed)
    pt = stat([r for k in keys for r in groups[k]])
    d = np.array([stat([r for i in rng.integers(0, len(keys), len(keys)) for r in groups[keys[i]]]) for _ in range(NB)])
    d = d[np.isfinite(d)]
    return {"value": pt, "lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5)), "n": sum(map(len, groups.values())), "n_groups": len(keys)}


def by(rows, key):
    g = {}
    for r in rows:
        g.setdefault(r[key], []).append(r)
    return g


def two_seeds(rows, stat, key="neuron"):
    return {f"seed{s}": boot(by(rows, key), stat, s) for s in (0, 1)}


def med(f):
    return lambda rs: float(np.median([f(r) for r in rs]))


def wq(v, w, q):
    o = np.argsort(v, kind="stable")
    c = np.cumsum(np.asarray(w)[o])
    return float(np.asarray(v)[o][np.searchsorted(c, q * c[-1])])


items = json.loads((MAIN / "inputs/e1_items.json").read_text())
m6 = json.loads((E6C / "metrics.json").read_text())
m1 = json.loads((E1 / "metrics.json").read_text())
out = {}

# ---------------------------------------------------------------- E6c cases, both banks
rows, maxdiff, before_diff, set_diff = [], 0.0, 0, 0
for j in items["primary"]:
    key = f"{j['pole']}__c{j['c']}"
    z6, z1 = np.load(E6C / "e6c/cases" / f"{key}.npz"), np.load(E1 / "e1/cases" / f"{key}.npz")
    f6, f1 = arms(z6), arms(z1)
    for n, (v, _) in f6.items():
        g = m6["cases"][j["job"]]["falls"][n]["mean"]
        if np.isfinite(v):
            maxdiff = max(maxdiff, abs(v - g))
    before_diff += int(not np.array_equal(z6["J_a_before"], z1["J_a_before"]) or not np.array_equal(z6["J_tok"], z1["J_tok"]))
    for x in ("own_u", "cross_u", "random_u", "own_e", "cross_e", "random_e"):
        set_diff += int(not (np.array_equal(z6[f"set_J_{x}_layer"], z1[f"set_J_{x}_layer"]) and np.array_equal(z6[f"set_J_{x}_neuron"], z1[f"set_J_{x}_neuron"])))
    r = {"job": j["job"], "neuron": j["pole"][:-1], "pole": j["pole"], "layer": j["layer"], "tercile": j["tercile"]}
    for tag, f in (("m", f6), ("f", f1)):
        for v in ("mean", "zero"):
            for e in ("u", "e"):
                o, npos = f[f"own_{e}__{v}"]
                c, rd = f[f"cross_{e}__{v}"][0], f[f"random_{e}__{v}"][0]
                r[f"{tag}_own_{e}_{v}"], r[f"{tag}_cross_{e}_{v}"], r[f"{tag}_rand_{e}_{v}"] = o, c, rd
                r[f"{tag}_I_{e}_{v}"] = c / o if o != 0 and np.isfinite(o) else np.nan
                r[f"{tag}_live_{e}_{v}"] = bool(np.isfinite(o) and o >= 2 * abs(rd) and npos >= 3)
    rows.append(r)
out["bank_checks"] = {"max_abs_npz_vs_metrics_fall": maxdiff, "cases_with_a_before_or_tokens_differing_from_E1": before_diff,
                      "sets_differing_from_E1_of_900": set_diff, "n_cases": len(rows), "n_neurons": len({r["neuron"] for r in rows}),
                      "n_poles": len({r["pole"] for r in rows})}

I = {}
for v in ("mean", "zero"):
    for e in ("u", "e"):
        L = [r for r in rows if r[f"m_live_{e}_{v}"] and np.isfinite(r[f"m_I_{e}_{v}"])]
        I[f"{v}__{e}"] = two_seeds(L, med(lambda r, k=f"m_I_{e}_{v}": r[k]))
        I[f"{v}__{e}"]["by_case_seed0"] = boot(by(L, "job"), med(lambda r, k=f"m_I_{e}_{v}": r[k]), 0)
out["I_marked"] = I
out["falls_marked_median_all150"] = {k: float(np.median([r[f"m_{k}"] for r in rows])) for k in
                                     ("own_e_mean", "cross_e_mean", "rand_e_mean", "own_u_mean", "rand_u_mean", "own_e_zero", "rand_e_zero")}
out["falls_free_median_all150"] = {k: float(np.median([r[f"f_{k}"] for r in rows])) for k in ("own_e_mean", "cross_e_mean", "rand_e_mean", "own_u_mean", "rand_u_mean")}
out["own_e_fall_marked"] = two_seeds(rows, med(lambda r: r["m_own_e_mean"]))
out["random_e_fall_marked"] = two_seeds(rows, med(lambda r: r["m_rand_e_mean"]))
out["random_over_own_marked_e_mean"] = {"median": float(np.median([r["m_rand_e_mean"] / r["m_own_e_mean"] for r in rows])),
                                        "share_abs_random_over_0.05": float(np.mean([abs(r["m_rand_e_mean"]) > 0.05 for r in rows])),
                                        "p95_abs_random": float(np.percentile([abs(r["m_rand_e_mean"]) for r in rows], 95))}
# random arm read as if it were the cross arm (a random-set ratio under the marked write)
Lr = [r for r in rows if r["m_live_e_mean"]]
out["random_ratio_marked_e_mean"] = two_seeds(Lr, med(lambda r: r["m_rand_e_mean"] / r["m_own_e_mean"]))
out["random_ratio_free_e_mean"] = two_seeds([r for r in rows if r["f_live_e_mean"]], med(lambda r: r["f_rand_e_mean"] / r["f_own_e_mean"]))

# ---------------------------------------------------------------- paired with E1's free write
canc = lambda r: m1["cases"][r["job"]]["cancel"]["mean__e"]["cancelled"]
P = [r for r in rows if r["m_live_e_mean"] and np.isfinite(r["m_I_e_mean"]) and not canc(r)]
bank_I = max(abs(r["f_I_e_mean"] - m1["cases"][r["job"]]["sides"]["J"]["I"]["mean__e"]) for r in rows if np.isfinite(r["f_I_e_mean"]))
live_agree = sum(r["f_live_e_mean"] == (not canc(r)) for r in rows)
out["paired"] = {"n": len(P), "E1_I_recomputed_vs_banked_maxabs": bank_I, "E1_live_rule_agrees_cases": live_agree,
                 "I_free": two_seeds(P, med(lambda r: r["f_I_e_mean"])),
                 "I_marked_on_paired": two_seeds(P, med(lambda r: r["m_I_e_mean"])),
                 "difference_of_medians": two_seeds(P, lambda rs: float(np.median([r["m_I_e_mean"] for r in rs]) - np.median([r["f_I_e_mean"] for r in rs]))),
                 "median_of_differences": two_seeds(P, med(lambda r: r["m_I_e_mean"] - r["f_I_e_mean"])),
                 "mean_of_differences": two_seeds(P, lambda rs: float(np.mean([r["m_I_e_mean"] - r["f_I_e_mean"] for r in rs]))),
                 "median_ratio_Imarked_over_Ifree_Ifree_gt_0.1": float(np.median([r["m_I_e_mean"] / r["f_I_e_mean"] for r in P if r["f_I_e_mean"] > 0.1])),
                 "share_cases_Imarked_below_half_Ifree_Ifree_gt_0.1": float(np.mean([r["m_I_e_mean"] < 0.5 * r["f_I_e_mean"] for r in P if r["f_I_e_mean"] > 0.1])),
                 "n_Ifree_gt_0.1": sum(r["f_I_e_mean"] > 0.1 for r in P),
                 "n_drop_gt_0.15": sum(r["f_I_e_mean"] - r["m_I_e_mean"] > 0.15 for r in P)}
# falls in units of a_P: free minus marked, cross and own (all 150; excluded, mean)
out["fall_units_cases"] = {k: two_seeds(rows, med(lambda r, k=k: r[f"f_{k}_e_mean"] - r[f"m_{k}_e_mean"])) for k in ("own", "cross")}
out["fall_units_cases"]["cross_marked_over_free_ratio_of_medians"] = float(np.median([r["m_cross_e_mean"] for r in rows]) / np.median([r["f_cross_e_mean"] for r in rows]))
out["fall_units_cases"]["cross_marked_over_free_ratio_of_medians_u"] = float(np.median([r["m_cross_u_mean"] for r in rows]) / np.median([r["f_cross_u_mean"] for r in rows]))
out["fall_units_cases"]["own_marked_over_free_median_per_case"] = float(np.median([r["m_own_e_mean"] / r["f_own_e_mean"] for r in rows]))
out["fall_units_cases"]["cross_marked_over_free_per_case_median_cross_free_gt_0.05"] = float(np.median([r["m_cross_e_mean"] / r["f_cross_e_mean"] for r in rows if r["f_cross_e_mean"] > 0.05]))
out["fall_units_cases"]["n_cross_free_gt_0.05"] = sum(r["f_cross_e_mean"] > 0.05 for r in rows)
# by tercile
out["by_tercile"] = {}
for t in (0, 1, 2):
    R = [r for r in rows if r["tercile"] == t]
    Lt = [r for r in R if r["m_live_e_mean"]]
    out["by_tercile"][t] = {"layers": sorted({r["layer"] for r in R}), "n": len(R), "I_marked_e_mean_median": float(np.median([r["m_I_e_mean"] for r in Lt])),
                            "share_live_above_0.098": float(np.mean([r["m_I_e_mean"] > 0.098 for r in Lt])),
                            "cross_free_minus_marked_median": float(np.median([r["f_cross_e_mean"] - r["m_cross_e_mean"] for r in R])),
                            "cross_marked_median": float(np.median([r["m_cross_e_mean"] for r in R])), "cross_free_median": float(np.median([r["f_cross_e_mean"] for r in R]))}

# ---------------------------------------------------------------- the null from E5's pair banks
pairs = []
for f in sorted(E5.glob("*.npz")):
    z = np.load(f)
    a = arms(z)
    p = {"unit": str(z["unit"]), "layer": int(z["layer"]), "tercile": int(z["tercile"])}
    for w in ("marked", "free"):
        for e in ("u", "e"):
            o, c = a[f"{w}__own_{e}"][0], a[f"{w}__cross_{e}"][0]
            p[f"{w}_own_{e}"], p[f"{w}_cross_{e}"], p[f"{w}_I_{e}"] = o, c, c / o
    pairs.append(p)
nul = {"n": len(pairs), "layers": sorted({p["layer"] for p in pairs})}
for w in ("marked", "free"):
    for e in ("u", "e"):
        v = np.array([p[f"{w}_I_{e}"] for p in pairs])
        t = np.array([p["tercile"] for p in pairs])
        wts = np.array([1 / 3 / (t == x).sum() for x in t])
        rng = np.random.default_rng(0)
        p95d = [np.percentile(v[rng.integers(0, len(v), len(v))], 95) for _ in range(NB)]
        nul[f"{w}_{e}"] = {"median_plain": float(np.median(v)), "p95_plain_linear": float(np.percentile(v, 95)),
                           "median_tercile_weighted": float(sum(wq(v[t == x], np.ones((t == x).sum()), 0.5) / 3 for x in (0, 1, 2))),
                           "p95_tercile_weighted_invcdf": wq(v, wts, 0.95), "p95_boot_over_pairs_seed0": [float(np.percentile(p95d, 2.5)), float(np.percentile(p95d, 97.5))],
                           "by_tercile_p95": {x: float(np.percentile(v[t == x], 95)) for x in (0, 1, 2)},
                           "by_tercile_median": {x: float(np.median(v[t == x])) for x in (0, 1, 2)},
                           "share_above_0.098": float(np.mean(v > 0.098)), "max": float(v.max())}
    nul[f"{w}_median_cross_u"] = float(np.median([p[f"{w}_cross_u"] for p in pairs]))
    nul[f"{w}_median_cross_e"] = float(np.median([p[f"{w}_cross_e"] for p in pairs]))
    nul[f"{w}_median_own_u"] = float(np.median([p[f"{w}_own_u"] for p in pairs]))
    nul[f"{w}_median_own_e"] = float(np.median([p[f"{w}_own_e"] for p in pairs]))
for e in ("u", "e"):
    nul[f"cross_marked_over_free_ratio_of_medians_{e}"] = nul[f"marked_median_cross_{e}"] / nul[f"free_median_cross_{e}"]
    nul[f"cross_free_minus_marked_median_{e}"] = float(np.median([p[f"free_cross_{e}"] - p[f"marked_cross_{e}"] for p in pairs]))
    nul[f"own_free_minus_marked_median_{e}"] = float(np.median([p[f"free_own_{e}"] - p[f"marked_own_{e}"] for p in pairs]))
nul["by_tercile_cross_free_minus_marked_e"] = {x: float(np.median([p["free_cross_e"] - p["marked_cross_e"] for p in pairs if p["tercile"] == x])) for x in (0, 1, 2)}
out["null_E5_pairs"] = nul
# cases against the null, like for like
Lme = [r for r in rows if r["m_live_e_mean"]]
v = np.array([p["marked_I_e"] for p in pairs])
out["cases_vs_null"] = {"share_live_cases_above_0.098": float(np.mean([r["m_I_e_mean"] > 0.098 for r in Lme])), "n_live": len(Lme),
                        "share_live_cases_above_0.146_unexcl_mean": float(np.mean([r["m_I_u_mean"] > 0.146 for r in rows if r["m_live_u_mean"]])),
                        "median_null_on_same_statistic_plain": float(np.median(v)),
                        "case_median_minus_null_median": float(np.median([r["m_I_e_mean"] for r in Lme]) - np.median(v))}
# a case-level ratio built like the null (no live filter)
out["cases_no_live_filter_e_mean"] = float(np.median([r["m_I_e_mean"] for r in rows if np.isfinite(r["m_I_e_mean"])]))

# ---------------------------------------------------------------- samples against the npz
smp = []
for line in (E6C / "samples/e6c.jsonl").read_text().splitlines():
    x = json.loads(line)
    key = x["case"].replace(":", "__")
    z = np.load(E6C / "e6c/cases" / f"{key}.npz")
    names = [str(n) for n in z["J_arms"]]
    am = z["J_a_after"][names.index(f"{x['set']}__mean")]
    af = z["J_a_after"][names.index(f"free__{x['set']}__mean")]
    b = z["J_a_before"]
    sb = np.array([c["a_before"] for c in x["contexts"]]); sm = np.array([c["a_after_marked"] for c in x["contexts"]]); sf = np.array([c["a_after_free"] for c in x["contexts"]])
    mem = np.array([[l, k] for l, k, _ in x["members"]])
    zl, zn = z[f"set_J_{x['set']}_layer"], z[f"set_J_{x['set']}_neuron"]
    smp.append({"case": x["case"], "set": x["set"], "n_ctx": len(sb), "max_abs_before": float(np.abs(sb - b).max()), "max_abs_marked": float(np.abs(sm - am).max()),
                "max_abs_free": float(np.abs(sf - af).max()), "members_equal_npz": bool(np.array_equal(mem[:, 0], zl) and np.array_equal(mem[:, 1], zn)),
                "fall_marked_sample": x["job_fall_marked"], "fall_marked_npz": fall(b, am)[0], "fall_free_npz": fall(b, af)[0],
                "marked_tokens_last_of_prompt": all(c["prompt"].endswith(c["marked_token"]) for c in x["contexts"]),
                "first_ctx": {"marked_token": x["contexts"][0]["marked_token"], "a_before": float(sb[0]), "a_after_marked": float(sm[0]), "a_after_free": float(sf[0])}})
out["samples"] = smp

json.dump(out, open(OUT / "recount_e6c.json", "w"), indent=1, default=float)
print(json.dumps(out, indent=1, default=float))

# ---------------------------------------------------------------- the Decision's three nulls on one statistic (E1's pairs: free mean, free zero; E5's: marked mean)
E1P = E1 / "e1/pairs"
free_pairs = []
for f in sorted(E1P.glob("*.npz")):
    z = np.load(f)
    a = arms(z)
    free_pairs.append({"tercile": int(z["tercile"]), **{f"I_{e}_{v}": a[f"cross_{e}__{v}"][0] / a[f"own_{e}__{v}"][0] for e in ("u", "e") for v in ("mean", "zero")}})


def null_stats(v, t):
    v, t = np.asarray(v, float), np.asarray(t)
    wts = np.array([1 / 3 / (t == x).sum() for x in t])
    res = {"median_plain": float(np.median(v)), "p95_plain": float(np.percentile(v, 95)), "p95_weighted_invcdf": wq(v, wts, 0.95)}
    for s in (0, 1):
        rng = np.random.default_rng(s)
        d = []
        for _ in range(NB):
            i = rng.integers(0, len(v), len(v))
            d.append(np.percentile(v[i], 95))
        res[f"p95_plain_boot_seed{s}"] = [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
    return res


tf = [p["tercile"] for p in free_pairs]
out["decision_nulls_same_statistic"] = {"free_mean_e_E1pairs": null_stats([p["I_e_mean"] for p in free_pairs], tf),
                                        "free_zero_e_E1pairs": null_stats([p["I_e_zero"] for p in free_pairs], tf),
                                        "marked_mean_e_E5pairs": null_stats([p["marked_I_e"] for p in pairs], [p["tercile"] for p in pairs]),
                                        "free_mean_e_E5pairs_equals_E1": float(max(abs(a["free_I_e"] - b["I_e_mean"]) for a, b in zip(pairs, [q for q in free_pairs]))) if len(free_pairs) == len(pairs) else None}
out["fall_units_cases"]["cross_u_free_minus_marked"] = two_seeds(rows, med(lambda r: r["f_cross_u_mean"] - r["m_cross_u_mean"]))
out["fall_units_cases"]["own_u_free_minus_marked"] = two_seeds(rows, med(lambda r: r["f_own_u_mean"] - r["m_own_u_mean"]))
out["fall_units_cases"]["cross_e_marked_median"] = float(np.median([r["m_cross_e_mean"] for r in rows]))
out["fall_units_cases"]["cross_u_marked_median"] = float(np.median([r["m_cross_u_mean"] for r in rows]))
out["fall_units_cases"]["cross_u_free_median"] = float(np.median([r["f_cross_u_mean"] for r in rows]))
for t in (0, 1, 2):
    Lt = [r for r in rows if r["tercile"] == t and r["m_live_e_mean"]]
    out["by_tercile"][t]["I_marked_e_mean_boot_seed0"] = boot(by(Lt, "neuron"), med(lambda r: r["m_I_e_mean"]), 0)
# zero-value reading: E1's free zero null is the only zero-value null; no marked zero null exists
json.dump(out, open(OUT / "recount_e6c.json", "w"), indent=1, default=float)
print(json.dumps({k: out[k] for k in ("decision_nulls_same_statistic",)}, indent=1, default=float))

for t in (0, 1, 2):
    Pt = [r for r in P if r["tercile"] == t]
    out["by_tercile"][t]["I_free_e_mean_paired_boot_seed0"] = boot(by(Pt, "neuron"), med(lambda r: r["f_I_e_mean"]), 0)
    out["by_tercile"][t]["median_of_differences_seed0"] = boot(by(Pt, "neuron"), med(lambda r: r["m_I_e_mean"] - r["f_I_e_mean"]), 0)
out["paired"]["n_Imarked_below_0.03"] = sum(r["m_I_e_mean"] < 0.03 for r in P)
out["paired"]["n_Ifree_below_0.03"] = sum(r["f_I_e_mean"] < 0.03 for r in P)
out["paired"]["n_Imarked_le_0.098_and_Ifree_gt_0.098"] = sum(r["m_I_e_mean"] <= 0.098 < r["f_I_e_mean"] for r in P)
big = sorted(P, key=lambda r: r["m_I_e_mean"] - r["f_I_e_mean"])[:5]
out["paired"]["largest_drops"] = [{k: r[k] for k in ("job", "layer", "f_I_e_mean", "m_I_e_mean", "f_own_e_mean", "m_own_e_mean", "f_cross_e_mean", "m_cross_e_mean")} for r in big]
json.dump(out, open(OUT / "recount_e6c.json", "w"), indent=1, default=float)

out["paired"]["n_Imarked_above_Ifree"] = sum(r["m_I_e_mean"] > r["f_I_e_mean"] for r in P)
out["own_marked_above_own_free_e_mean"] = sum(r["m_own_e_mean"] > r["f_own_e_mean"] for r in rows)
out["own_marked_max_e_mean"] = float(max(r["m_own_e_mean"] for r in rows))
out["zero_value_null_exists_under_marked"] = False
json.dump(out, open(OUT / "recount_e6c.json", "w"), indent=1, default=float)
