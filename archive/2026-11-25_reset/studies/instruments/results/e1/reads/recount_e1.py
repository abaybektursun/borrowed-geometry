"""Independent recount of E1 (reader 1). Reads the npz bank by absolute path, writes recount_e1.json beside this script.
Own code for: job fall, I per (value, construction), SPEC4's tercile-weighted null (lower median per tercile, 1/3 each), its weighted p95,
paired bootstraps within tercile; the plain per-pair median; R1, R2, R3, R4 with seed 1 (and seed 0 to compare); own falls by value;
members-alone ratios; a first-order check of the cross_e arm under mean and zero. No import from the study's scripts.
    <harvest venv python> recount_e1.py
"""
import json
import pathlib

import numpy as np

BANK = pathlib.Path("/Users/abaybektursun/projects/interp_research/studies/instruments/results/e1/1/t15")
HERE = pathlib.Path(__file__).resolve().parent
ITEMS = HERE.parents[2] / "inputs/e1_items.json"
VERD = HERE.parent / "verdict_e1.json"
NB = 2000
DRAWS = ("res0", "res1", "res2", "res3")
VALS = ("mean", "zero", "median", "res")


def fall(b, a):
    p = b > 0
    return float(((b[p] - a[p]) / b[p]).mean()) if p.any() else np.nan


def side_falls(z, s):
    names = [str(x) for x in z[f"{s}_arms"]]
    b, A = z[f"{s}_a_before"].astype(np.float64), z[f"{s}_a_after"].astype(np.float64)
    f = {n: fall(b, A[i]) for i, n in enumerate(names)}
    out = {}
    for n in {k.split("__")[0] for k in names if "__" in k}:
        for v in ("mean", "zero", "median"):
            if f"{n}__{v}" in f:
                out[(n, v)] = f[f"{n}__{v}"]
        if f"{n}__res0" in f:
            out[(n, "res")] = float(np.mean([f[f"{n}__{d}"] for d in DRAWS]))
    return out, b, int((b > 0).sum())


def lowmed(x):
    x = np.sort(np.asarray(x, float))
    return float(x[int(np.ceil(0.5 * len(x))) - 1])


def wquant(vals, w, q):
    o = np.argsort(vals, kind="stable")
    c = np.cumsum(np.asarray(w, float)[o])
    return float(np.asarray(vals, float)[o][np.searchsorted(c, q * c[-1])])


items = json.loads(ITEMS.read_text())
units = [p["unit"] for p in items["planted"]]
ter = {p["unit"]: p["tercile"] for p in items["planted"]}
P = {}
for u in units:
    z = np.load(BANK / "e1/pairs" / f"{u}.npz")
    P[u] = {s: side_falls(z, s)[0] for s in ("J", "O")}
    P[u]["z"] = z
I = {(v, e): np.array([P[u]["J"].get((f"cross_{e}", v), np.nan) / P[u]["J"].get((f"own_{e}", v), np.nan) for u in units]) for v in VALS for e in "ue"}
assert all(np.isfinite(a).all() for a in I.values()), "a non-finite pair ratio"
T = np.array([ter[u] for u in units])
tidx = {t: np.where(T == t)[0] for t in (0, 1, 2)}


def N_of(x, idx=None):
    """SPEC4's null: (1/3) sum over terciles of the lower median within tercile; idx: per-tercile resampled indices."""
    return sum(lowmed(x[(idx[t] if idx else tidx[t])]) for t in (0, 1, 2)) / 3


def N_avgmed(x):
    return sum(float(np.median(x[tidx[t]])) for t in (0, 1, 2)) / 3


def p95(x):
    w = np.array([1 / (3 * len(tidx[t])) for t in T])
    return wquant(x, w, 0.95)


def boot_idx(seed):
    rng = np.random.default_rng(seed)
    return [{t: tidx[t][rng.integers(0, len(tidx[t]), len(tidx[t]))] for t in (0, 1, 2)} for _ in range(NB)]


def ci(pt, d):
    d = np.asarray(d, float)
    return {"value": pt, "lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5)), "width": float(np.percentile(d, 97.5) - np.percentile(d, 2.5))}


out = {"bank": str(BANK), "n_pairs": len(units)}
for seed in (0, 1):
    B = boot_idx(seed)
    A1 = {}
    for (v, e), x in I.items():
        A1[f"{v}__{e}"] = {**ci(N_of(x), [N_of(x, b) for b in B]), "p95": p95(x), "avg_median_variant": N_avgmed(x)}
    G = {v: ci(N_of(I[(v, "u")]) - N_of(I[(v, "e")]), [N_of(I[(v, "u")], b) - N_of(I[(v, "e")], b) for b in B]) for v in VALS}
    Gd = {v: np.array([N_of(I[(v, "u")], b) - N_of(I[(v, "e")], b) for b in B]) for v in VALS}
    R1 = {v: ci(G["mean"]["value"] - G[v]["value"], Gd["mean"] - Gd[v]) for v in ("res", "zero", "median")}
    extra = {"Ne_mean_minus_Ne_zero": ci(N_of(I[("mean", "e")]) - N_of(I[("zero", "e")]), [N_of(I[("mean", "e")], b) - N_of(I[("zero", "e")], b) for b in B]),
             "Ne_res_minus_Ne_mean": ci(N_of(I[("res", "e")]) - N_of(I[("mean", "e")]), [N_of(I[("res", "e")], b) - N_of(I[("mean", "e")], b) for b in B])}
    # plain per-pair median, bootstrap over the 56 pairs
    rng = np.random.default_rng(seed)
    bi = [rng.integers(0, len(units), len(units)) for _ in range(NB)]
    plain = {f"{v}__{e}": ci(float(np.median(x)), [np.median(x[i]) for i in bi]) for (v, e), x in I.items()}
    d1pp = (I[("mean", "u")] - I[("mean", "e")]) - (I[("res", "u")] - I[("res", "e")])
    gpp = {v: I[(v, "u")] - I[(v, "e")] for v in VALS}
    plainD1 = {"median_of_per_pair_D1": ci(float(np.median(d1pp)), [np.median(d1pp[i]) for i in bi]),
               "diff_of_median_G": ci(float(np.median(gpp["mean"]) - np.median(gpp["res"])), [np.median(gpp["mean"][i]) - np.median(gpp["res"][i]) for i in bi]),
               "diff_of_medians_N": ci(float(np.median(I[("mean", "u")]) - np.median(I[("mean", "e")]) - np.median(I[("res", "u")]) + np.median(I[("res", "e")])),
                                       [np.median(I[("mean", "u")][i]) - np.median(I[("mean", "e")][i]) - np.median(I[("res", "u")][i]) + np.median(I[("res", "e")][i]) for i in bi]),
               "n_pairs_with_per_pair_D1_exactly_0": int((d1pp == 0).sum())}
    out[f"seed{seed}"] = {"A1": A1, "G": G, "R1": R1, "extra": extra, "plain_median": plain, "plain_D1": plainD1}

# own and cross falls by value, side J
own = {f"{v}__{e}": float(np.median([P[u]["J"][(f"own_{e}", v)] for u in units])) for v in VALS for e in "ue"}
cross = {f"{v}__{e}": float(np.median([P[u]["J"][(f"cross_{e}", v)] for u in units])) for v in VALS for e in "ue"}
own_ter = {f"{v}__e__t{t}": float(np.median([P[units[i]]["J"][("own_e", v)] for i in tidx[t]])) for v in VALS for t in (0, 1, 2)}
d_own = np.array([P[u]["J"][("own_e", "zero")] - P[u]["J"][("own_e", "mean")] for u in units])
d_own_rel = np.array([P[u]["J"][("own_e", "zero")] / P[u]["J"][("own_e", "mean")] for u in units])
# decomposition: zero excluded null with own held at its mean-value fall
Ix = np.array([P[u]["J"][("cross_e", "zero")] / P[u]["J"][("own_e", "mean")] for u in units])
Iy = np.array([P[u]["J"][("cross_e", "mean")] / P[u]["J"][("own_e", "zero")] for u in units])
out["falls_side_J"] = {"own_median": own, "cross_median": cross, "own_e_median_by_tercile": own_ter,
                       "own_e_zero_minus_mean": {"median": float(np.median(d_own)), "q10": float(np.percentile(d_own, 10)), "q90": float(np.percentile(d_own, 90))},
                       "own_e_zero_over_mean_median": float(np.median(d_own_rel)),
                       "N_e_cross_zero_over_own_mean": N_of(Ix), "N_e_cross_mean_over_own_zero": N_of(Iy)}
# members-alone ratios (side J, pairs with members)
mem = [u for u in units if ("members", "mean") in P[u]["J"]]
mr = {v: float(np.median([P[u]["J"][("members", v)] for u in mem]) / np.median([P[u]["J"][("members", "mean")] for u in mem])) for v in ("res", "zero", "median")}
out["members"] = {"n_pairs": len(mem), "ratio_of_medians_over_mean": mr, "median_fall": {v: float(np.median([P[u]["J"][("members", v)] for u in mem])) for v in VALS}}
# R4 recount: x = sum_k (a_k - v_k) c_k / a_P averaged over contexts with a_P > 0; also the cross_e arm (not in R4) for the constant-push reading
pts = []
for u in units:
    z = P[u]["z"]
    col = {(int(l), int(k)): i for i, (l, k) in enumerate(zip(z["U_layer"], z["U_neuron"]))}
    for s in ("J", "O"):
        _, b, _ = side_falls(z, s)
        pos = b > 0
        Ua, Uc = z[f"{s}_U_a"].astype(np.float64), z[f"{s}_U_c"].astype(np.float64)
        for arm, key in (("own_u", f"{s}_own_u"), ("members", f"{s}_members"), ("cross_e", f"{s}_cross_e")):
            if not len(z[f"set_{key}_layer"]) or (arm, "mean") not in P[u][s]:
                continue
            cols = [col[(int(l), int(k))] for l, k in zip(z[f"set_{key}_layer"], z[f"set_{key}_neuron"])]
            a, c = Ua[:, cols], Uc[:, cols]
            tabs = {"mean": z[f"set_{key}_abar"], "zero": np.zeros(len(cols)), "median": z[f"set_{key}_median"]}
            tabs.update({d: z[f"set_{key}_draws"][i] for i, d in enumerate(DRAWS)})
            x = {v: float((((a - np.asarray(t, float)[None]) * c).sum(1)[pos] / b[pos]).mean()) for v, t in tabs.items()}
            x["res"] = float(np.mean([x[d] for d in DRAWS]))
            for v in VALS:
                pts.append({"pair": u, "side": s, "arm": arm, "value": v, "x": x[v], "y": P[u][s][(arm, v)]})


def fitp(ps):
    x, y = np.array([p["x"] for p in ps]), np.array([p["y"] for p in ps])
    xm, ym = x.mean(), y.mean()
    s = float(((x - xm) * (y - ym)).sum() / ((x - xm) ** 2).sum())
    r = float(((x - xm) * (y - ym)).sum() / np.sqrt(((x - xm) ** 2).sum() * ((y - ym) ** 2).sum()))
    return s, r, float(ym - s * xm)


def fit_boot(ps, seed):
    pu = sorted({p["pair"] for p in ps})
    by = {u: [p for p in ps if p["pair"] == u] for u in pu}
    rng = np.random.default_rng(seed)
    S, R = [], []
    for _ in range(NB):
        q = [p for i in rng.integers(0, len(pu), len(pu)) for p in by[pu[i]]]
        s, r, _ = fitp(q)
        S.append(s)
        R.append(r)
    s, r, c = fitp(ps)
    xs, ys = np.array([p["x"] for p in ps]), np.array([p["y"] for p in ps])
    return {"n": len(ps), "n_pairs": len(pu), "slope": ci(s, S), "r": ci(r, R), "intercept": c, "median_x": float(np.median(xs)), "median_y": float(np.median(ys)),
            "median_y_over_x": float(np.median(ys / xs)), "reverse_slope_x_on_y": float(np.polyfit(ys, xs, 1)[0])}


r4 = {}
for seed in (0, 1):
    r4[f"seed{seed}"] = {"pooled": fit_boot([p for p in pts if p["arm"] in ("own_u", "members")], seed), "own": fit_boot([p for p in pts if p["arm"] == "own_u"], seed),
                         "members": fit_boot([p for p in pts if p["arm"] == "members"], seed)}
ce = {v: [p for p in pts if p["arm"] == "cross_e" and p["side"] == "J" and p["value"] == v] for v in VALS}
dx = np.array([a["x"] - b["x"] for a, b in zip(ce["mean"], ce["zero"])])
dy = np.array([a["y"] - b["y"] for a, b in zip(ce["mean"], ce["zero"])])
r4["cross_e_side_J_mean_minus_zero"] = {"n": len(dx), "median_dx_pred": float(np.median(dx)), "median_dy_meas": float(np.median(dy)), "r": float(np.corrcoef(dx, dy)[0, 1]),
                                        "slope_dy_on_dx": float(np.polyfit(dx, dy, 1)[0])}
out["R4"] = r4

# cases
cases = []
for j in items["primary"]:
    z = np.load(BANK / "e1/cases" / f"{j['pole']}__c{j['c']}.npz")
    f, b, npos = side_falls(z, "J")
    Ic = {(v, e): f[(f"cross_{e}", v)] / f[(f"own_{e}", v)] for v in VALS for e in "ue"}
    live = {(v, e): bool(np.isfinite(f[(f"own_{e}", v)]) and f[(f"own_{e}", v)] >= 2 * abs(f[(f"random_{e}", v)]) and npos >= 3) for v in VALS for e in "ue"}
    cases.append({"neuron": j["pole"][:-1], "I": Ic, "live": live})
neur = sorted({c["neuron"] for c in cases})


def cdiff(k1, k2, seed):
    rows = [c for c in cases if c["live"][k1] and c["live"][k2]]
    st = lambda rs: float(np.median([r["I"][k1] for r in rs]) - np.median([r["I"][k2] for r in rs]))
    by = {}
    for r in rows:
        by.setdefault(r["neuron"], []).append(r)
    ks = sorted(by)
    rng = np.random.default_rng(seed)
    d = [st([r for i in rng.integers(0, len(ks), len(ks)) for r in by[ks[i]]]) for _ in range(NB)]
    return {**ci(st(rows), d), "n": len(rows), "n_neurons": len(ks)}


cs = {}
for seed in (0, 1):
    cs[f"seed{seed}"] = {"R2_res_u_minus_mean_e": cdiff(("res", "u"), ("mean", "e"), seed),
                         **{f"R3_{v}_e_minus_mean_e": cdiff((v, "e"), ("mean", "e"), seed) for v in ("res", "zero", "median")}}
cs["I_median_per_value"] = {f"{v}__{e}": float(np.median([c["I"][(v, e)] for c in cases if c["live"][(v, e)]])) for v in VALS for e in "ue"}
cs["n_live"] = {f"{v}__{e}": sum(c["live"][(v, e)] for c in cases) for v in VALS for e in "ue"}
out["cases"] = cs

# compare with the verdict
vd = json.loads(VERD.read_text())
mp = {"res": "res_mean"}
cmp = {}
for v in VALS:
    for e in "ue":
        a = vd["reported"]["A1"][f"{mp.get(v, v)}__{e}"]
        m = out["seed0"]["A1"][f"{v}__{e}"]
        cmp[f"A1_{v}__{e}"] = {"verdict": [a["value"], a["lo"], a["hi"], a["p95"]], "recount_seed0": [m["value"], m["lo"], m["hi"], m["p95"]],
                               "recount_seed1": [out["seed1"]["A1"][f"{v}__{e}"][k] for k in ("value", "lo", "hi", "p95")]}
for name, v in (("R1", "res"), ("R1z", "zero"), ("R1m", "median")):
    r = vd["rules"][name]
    cmp[name] = {"verdict": [r["value"], r["lo"], r["hi"]], "seed0": [out["seed0"]["R1"][v][k] for k in ("value", "lo", "hi")],
                 "seed1": [out["seed1"]["R1"][v][k] for k in ("value", "lo", "hi")]}
r = vd["rules"]["R2"]
cmp["R2"] = {"verdict": [r["value"], r["lo"], r["hi"]], "seed0": [cs["seed0"]["R2_res_u_minus_mean_e"][k] for k in ("value", "lo", "hi")],
             "seed1": [cs["seed1"]["R2_res_u_minus_mean_e"][k] for k in ("value", "lo", "hi")]}
for k in ("pooled", "own", "members"):
    rv = vd["reported"]["R4"][k]
    cmp[f"R4_{k}"] = {"verdict": [rv["slope"], rv["slope_ci"]["lo"], rv["slope_ci"]["hi"], rv["r"]],
                      "seed1": [r4["seed1"][k]["slope"][q] for q in ("value", "lo", "hi")] + [r4["seed1"][k]["r"]["value"]]}
out["compare_with_verdict"] = cmp
(HERE / "recount_e1.json").write_text(json.dumps(out, indent=1))
print(json.dumps(cmp, indent=0))
