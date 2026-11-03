"""Different-model read of SPEC8: exploratory checks on the low-layer lead and on the write-up's scale statements. Reads _rows_cache.npy written by
read_recount.py (run that first) and the bank. Seed 2. No rule attaches to anything here.

    python3 read_checks.py   -> read_checks.json, stdout

1. E2's seed dependence: the frozen rule draws one 3 J + 3 O* set per case with one seed; here 300 seeds of that draw, the bootstrap lower bound of
   the mean difference (2,000 draws over neurons) for each, and the seed-free version (the mixed concentration averaged over 2,000 draws per case).
2. Calendar null for the birth-locked rise: for each case, its own J/O* change into t_b (difference, sign-robust) ranked among the same calendar
   pair's change in the other cases of its stratum whose birth is at least 3 steps away; mean percentile 0.5 under no birth locking.
3. Per-context locking: share of J's contexts whose jump time (c_x = a_P / g_L, the verdict's rule) is within one step of t_b, minus the same share
   for O*'s contexts of the same case (O* shares the pole, the layer scale and the checkpoints).
4. Starting level: the E1 share and the calendar percentile within the low and high layers split at J/O*(t_b - 2) = 0.4.
5. The gain with sign changes handled: J/O*(t_b-2) <= 0 < J/O*(t_b) counted as the largest gains (+inf) instead of negative (spec rule) or dropped.
6. Scale statements: g_L(T_0)/g_L(T_15) per layer; the median over cases of g_L(t_b-2)/g_L(t_b) (the factor E3's layer-scale ratios carry);
   the pole's own s_P and the case contexts' median |a_P| over the same loads.
7. Where E2's jump times fall on the calendar (the pairs where g_L falls fastest).
"""
import collections
import zlib
import json
import pathlib

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
RUN = HERE.parent / "1"
NB = 2000
rng = np.random.default_rng(2)
rows = list(np.load(HERE / "_rows_cache.npy", allow_pickle=True))
live = [r for r in rows if r["live"]]


def conc(js):
    js = np.asarray(js, float)
    return float(np.mean(np.abs(js - np.median(js)) <= 1))


def boot_mean(rs, key, nb=NB, seed=0):
    """Percentile bootstrap over neurons of the mean of r[key] (vectorised)."""
    g = np.random.default_rng(seed)
    by = collections.defaultdict(list)
    for r in rs:
        by[r["neuron"]].append(float(r[key]))
    ks = sorted(by)
    s = np.array([sum(by[k]) for k in ks]); n = np.array([len(by[k]) for k in ks])
    idx = g.integers(0, len(ks), size=(nb, len(ks)))
    v = s[idx].sum(1) / n[idx].sum(1)
    return {"value": float(s.sum() / n.sum()), "lo": float(np.percentile(v, 2.5)), "hi": float(np.percentile(v, 97.5)), "n": len(rs)}


def boot_med(rs, key, nb=NB, seed=0):
    g = np.random.default_rng(seed)
    by = collections.defaultdict(list)
    for r in rs:
        by[r["neuron"]].append(float(r[key]))
    ks = sorted(by)
    vals = []
    for _ in range(nb):
        x = [v for k in g.choice(len(ks), len(ks)) for v in by[ks[k]]]
        vals.append(np.median(x))
    return {"value": float(np.median([float(r[key]) for r in rs])), "lo": float(np.percentile(vals, 2.5)), "hi": float(np.percentile(vals, 97.5)), "n": len(rs)}


f3 = lambda b: f"{b['value']:.3f} [{b['lo']:.3f}, {b['hi']:.3f}] (n {b['n']})"
out = {}
strata = {"whole": lambda r: True, "layers_0_3": lambda r: r["low"], "layers_4_30": lambda r: not r["low"]}

# 1. E2 seed dependence
e2 = [r for r in live if len(r["jJ"]) >= 6 and len(r["jO"]) >= 6]
for r in e2:
    r["cJ"] = conc(r["jJ"])
    g = np.random.default_rng(zlib.crc32(r["job"].encode()))
    r["cM_exp"] = float(np.mean([conc([r["jJ"][x] for x in g.choice(len(r["jJ"]), 3, replace=False)] + [r["jO"][x] for x in g.choice(len(r["jO"]), 3, replace=False)])
                                 for _ in range(2000)]))
    r["d_exp"] = r["cJ"] - r["cM_exp"]
res1 = {}
for nm, pr in strata.items():
    rs = [r for r in e2 if pr(r)]
    los, vals = [], []
    for sd in range(300):
        g = np.random.default_rng(1000 + sd)
        for r in rs:
            mix = [r["jJ"][x] for x in g.choice(len(r["jJ"]), 3, replace=False)] + [r["jO"][x] for x in g.choice(len(r["jO"]), 3, replace=False)]
            r["d_sd"] = r["cJ"] - conc(mix)
        b = boot_mean(rs, "d_sd", seed=sd)
        los.append(b["lo"]); vals.append(b["value"])
    res1[nm] = {"n": len(rs), "share_of_300_seeds_with_lo_above_0": float(np.mean(np.array(los) > 0)), "diff_value_q05_q50_q95": np.percentile(vals, [5, 50, 95]).tolist(),
                "lo_q05_q50_q95": np.percentile(los, [5, 50, 95]).tolist(), "seed_free_diff": boot_mean(rs, "d_exp")}
    print(f"[1] E2 {nm}: share of 300 seeds with lo > 0: {res1[nm]['share_of_300_seeds_with_lo_above_0']:.2f}; diff q05/50/95 {np.round(res1[nm]['diff_value_q05_q50_q95'], 3)}; "
          f"lo q05/50/95 {np.round(res1[nm]['lo_q05_q50_q95'], 3)}; seed-free diff {f3(res1[nm]['seed_free_diff'])}")
out["1_E2_seed"] = res1

# 2. calendar null: own J/O* change into t_b ranked among other cases' change at the same calendar pair (birth >= 3 steps away), same stratum
res2 = {}
for nm, pr in strata.items():
    rs = [r for r in live if pr(r)]
    rows2 = []
    for r in rs:
        b = r["b"]
        if not (b in r["jo"] and b - 2 in r["jo"]):
            continue
        own = r["jo"][b] - r["jo"][b - 2]
        oth = [x["jo"][b] - x["jo"][b - 2] for x in rs if x is not r and abs(x["b"] - b) >= 3 and b in x["jo"] and b - 2 in x["jo"]]
        if len(oth) >= 5:
            rows2.append({"neuron": r["neuron"], "pct": float(np.mean(np.array(oth) < own) + 0.5 * np.mean(np.array(oth) == own)), "n_oth": len(oth)})
    res2[nm] = boot_mean(rows2, "pct") if rows2 else {"n": 0}
    print(f"[2] calendar percentile of own J/O* change into t_b, {nm}: {f3(res2[nm]) if rows2 else 'none'}")
out["2_calendar_percentile"] = res2

# 3. per-context locking: share of J's contexts with jump within 1 of t_b minus O*'s
res3 = {}
for r in e2:
    r["pJ"] = float(np.mean(np.abs(np.array(r["jJ"]) - r["b"]) <= 1)); r["pO"] = float(np.mean(np.abs(np.array(r["jO"]) - r["b"]) <= 1)); r["pd"] = r["pJ"] - r["pO"]
for nm, pr in strata.items():
    rs = [r for r in e2 if pr(r)]
    res3[nm] = {"J_within1_of_tb": boot_mean(rs, "pJ"), "O_within1_of_tb": boot_mean(rs, "pO"), "J_minus_O": boot_mean(rs, "pd")}
    print(f"[3] per-context share jumping within one step of t_b, {nm}: J {f3(res3[nm]['J_within1_of_tb'])}; O* {f3(res3[nm]['O_within1_of_tb'])}; J - O* {f3(res3[nm]['J_minus_O'])}")
out["3_per_context_locking"] = res3

# 4. starting level
res4 = {}
for nm, pr in (("low_start_low_layers", lambda r: r["low"]), ("low_start_high_layers", lambda r: not r["low"])):
    for lvl, q in (("below0.4", lambda v: v < 0.4), ("atabove0.4", lambda v: v >= 0.4)):
        rs = [r for r in live if pr(r) and (r["b"] - 2) in r["jo"] and q(r["jo"][r["b"] - 2]) and r["t_break"] is not None]
        for r in rs:
            r["e1x"] = float(abs(r["t_break"] - r["b"]) <= 1)
        key = f"{nm.split('_', 2)[2]}_{lvl}"
        res4[key] = boot_mean(rs, "e1x") if rs else {"n": 0}
        print(f"[4] E1 share, {key}: {f3(res4[key]) if rs else 'none'}")
out["4_E1_by_start_level"] = res4

# 5. gain with sign changes counted as the largest gains
res5 = {}
for r in live:
    b, j = r["b"], r["jo"]
    if b in j and b - 2 in j:
        if j[b - 2] <= 0 < j[b]:
            gn = np.inf
        elif j[b - 2] > 0:
            gn = j[b] / j[b - 2]
        else:
            gn = np.nan
    else:
        gn = np.nan
    oth = [j[t + 2] / j[t] for t in range(14) if t in j and t + 2 in j and t + 2 != b and j[t] > 0]
    ge = float(np.median(oth)) if oth else np.nan
    r["grel_inf"] = gn / ge if (np.isfinite(ge) and ge > 0 and not np.isnan(gn)) else np.nan
for nm, pr in strata.items():
    rs = [r for r in live if pr(r) and not np.isnan(r["grel_inf"])]
    res5[nm] = {**boot_med(rs, "grel_inf"), "n_sign_change_as_inf": int(sum(np.isinf(r["grel_inf"]) for r in rs))}
    print(f"[5] gain over elsewhere with sign changes as +inf, {nm}: {f3(res5[nm])}; sign changes {res5[nm]['n_sign_change_as_inf']}")
out["5_gain_sign_change_inf"] = res5

# 6. scale statements
G = np.array([np.median(np.abs(np.load(RUN / f"t{t:02d}" / "scale_stage" / "abar.npz")["abar"].astype(np.float64)), axis=1) for t in range(16)])
dec = G[0] / G[15]
res6 = {"g_T0_over_T15_by_layer": dec.tolist(), "g_T0_over_T15_min_median_max": [float(dec.min()), float(np.median(dec)), float(dec.max())],
        "g_T9_over_T15_min_median_max": [float((G[9] / G[15]).min()), float(np.median(G[9] / G[15])), float((G[9] / G[15]).max())],
        "g_T15_layer0_layer30": [float(G[15, 0]), float(G[15, 30])], "g_T0_layer0_layer30": [float(G[0, 0]), float(G[0, 30])]}
fac = [r["g"][r["b"] - 2] / r["g"][r["b"]] for r in live]
facL = [r["g"][r["b"] - 2] / r["g"][r["b"]] for r in live if r["low"]]
facH = [r["g"][r["b"] - 2] / r["g"][r["b"]] for r in live if not r["low"]]
res6["E3_inflation_g_tb2_over_g_tb_median"] = {"whole": float(np.median(fac)), "layers_0_3": float(np.median(facL)), "layers_4_30": float(np.median(facH))}
sP15 = np.array([r["S"][15] for r in live]); sP0 = np.array([r["S"][0] for r in live]); sP9 = np.array([r["S"][9] for r in live])
res6["s_P_abs_T0_over_T15_median"] = float(np.median(np.abs(sP0) / np.abs(sP15)))
res6["s_P_abs_T9_over_T15_median"] = float(np.median(np.abs(sP9) / np.abs(sP15)))
absA = [float(np.median(np.abs(np.concatenate([np.concatenate([r["AJ"][t], r["AO"][t]]) for r in live])))) for t in range(16)]
res6["case_contexts_median_abs_aP_by_t"] = absA
print(f"[6] g_L(T_0)/g_L(T_15) by layer: min {dec.min():.0f}, median {np.median(dec):.0f}, max {dec.max():.0f} (layer {int(dec.argmin())} min, {int(dec.argmax())} max); "
      f"T_9/T_15 median {np.median(G[9] / G[15]):.1f}; g_L(T_15) layer 0 {G[15, 0]:.5f}, layer 30 {G[15, 30]:.4f}; g_L(T_0) layer 0 {G[0, 0]:.3f}, layer 30 {G[0, 30]:.3f}")
print(f"[6] E3 inflation g(t_b-2)/g(t_b), median: whole {np.median(fac):.2f}, layers 0-3 {np.median(facL):.2f}, layers 4-30 {np.median(facH):.2f}")
print(f"[6] pole's own |s_P(T_0)|/|s_P(T_15)| median {res6['s_P_abs_T0_over_T15_median']:.2f}; T_9/T_15 {res6['s_P_abs_T9_over_T15_median']:.2f}; "
      f"case contexts' median |a_P| T_0 {absA[0]:.3f}, T_9 {absA[9]:.3f}, T_15 {absA[15]:.3f}")
print("[6] g_L(T_0)/g_L(T_15) per layer:", " ".join(f"{L}:{d:.0f}" for L, d in enumerate(dec)))
out["6_scale"] = res6

# 7. calendar distribution of E2's jump times
res7 = {}
for nm, pr in strata.items():
    rs = [r for r in e2 if pr(r)]
    cJ = collections.Counter(j for r in rs for j in r["jJ"]); cO = collections.Counter(j for r in rs for j in r["jO"])
    nJ, nO = sum(cJ.values()), sum(cO.values())
    res7[nm] = {"J_share_by_first_t": {f"T_{k}": round(v / nJ, 3) for k, v in sorted(cJ.items())}, "O_share_by_first_t": {f"T_{k}": round(v / nO, 3) for k, v in sorted(cO.items())},
                "J_share_at_T7_T8_T9": round(sum(cJ[k] for k in (7, 8, 9)) / nJ, 3), "O_share_at_T7_T8_T9": round(sum(cO[k] for k in (7, 8, 9)) / nO, 3)}
    print(f"[7] jump times {nm}: J share at pairs starting T_7..T_9 {res7[nm]['J_share_at_T7_T8_T9']}, O* {res7[nm]['O_share_at_T7_T8_T9']}; J by t {res7[nm]['J_share_by_first_t']}")
out["7_jump_calendar"] = res7

# medians of J's median jump minus t_b by stratum
for nm, pr in strata.items():
    rs = [r for r in e2 if pr(r)]
    d = collections.Counter(int(np.floor(np.median(r["jJ"]) - r["b"])) for r in rs)
    print(f"[7b] floor(median J jump - t_b) {nm}: {dict(sorted(d.items()))}")
(HERE / "read_checks.json").write_text(json.dumps(out, indent=1, default=float))
print("READ_CHECKS_OK")
