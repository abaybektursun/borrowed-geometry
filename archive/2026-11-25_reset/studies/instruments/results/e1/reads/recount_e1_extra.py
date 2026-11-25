"""Reader 1, E1 extras: the p95 line's own bootstrap interval; the share of the 150 cases above each line; the median against the mean on the
B_t members; the planted gate's failing sides; the members-alone x (first-order) distribution. Writes recount_e1_extra.json."""
import json
import pathlib

import numpy as np

BANK = pathlib.Path("/Users/abaybektursun/projects/interp_research/studies/instruments/results/e1/1/t15")
HERE = pathlib.Path(__file__).resolve().parent
items = json.loads((HERE.parents[2] / "inputs/e1_items.json").read_text())
rc = json.loads((HERE / "recount_e1.json").read_text())
m = json.loads((BANK / "metrics.json").read_text())
DR = ("res0", "res1", "res2", "res3")


def fall(b, a):
    p = b > 0
    return float(((b[p] - a[p]) / b[p]).mean())


def falls(z, s):
    n = [str(x) for x in z[f"{s}_arms"]]
    b, A = z[f"{s}_a_before"].astype(np.float64), z[f"{s}_a_after"].astype(np.float64)
    f = {k: fall(b, A[i]) for i, k in enumerate(n)}
    for x in {k.split("__")[0] for k in n if "__" in k}:
        if f"{x}__res0" in f:
            f[f"{x}__res"] = float(np.mean([f[f"{x}__{d}"] for d in DR]))
    return f


units = [p["unit"] for p in items["planted"]]
T = np.array([p["tercile"] for p in items["planted"]])
I = {}
for v in ("mean", "zero", "median", "res"):
    for e in "ue":
        I[(v, e)] = np.array([(lambda f: f[f"cross_{e}__{v}"] / f[f"own_{e}__{v}"])(falls(np.load(BANK / "e1/pairs" / f"{u}.npz"), "J")) for u in units])


def wq(v, w, q):
    o = np.argsort(v, kind="stable")
    c = np.cumsum(w[o])
    return float(v[o][np.searchsorted(c, q * c[-1])])


rng = np.random.default_rng(1)
tid = {t: np.where(T == t)[0] for t in (0, 1, 2)}
p95b = {}
for k in (("mean", "e"), ("zero", "e"), ("mean", "u"), ("zero", "u"), ("res", "e")):
    d = []
    for _ in range(2000):
        idx = np.concatenate([tid[t][rng.integers(0, len(tid[t]), len(tid[t]))] for t in (0, 1, 2)])
        w = np.array([1 / (3 * len(tid[T[i]])) for i in idx])
        d.append(wq(I[k][idx], w, 0.95))
    w = np.array([1 / (3 * len(tid[t])) for t in T])
    p95b[f"{k[0]}__{k[1]}"] = {"value": wq(I[k], w, 0.95), "lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5)),
                               "top5_pair_values": sorted(I[k].tolist())[-5:]}
# cases above the line, each value's own line (side J p95)
lines = {k: v["value"] for k, v in p95b.items()}
cs = []
for j in items["primary"]:
    f = falls(np.load(BANK / "e1/cases" / f"{j['pole']}__c{j['c']}.npz"), "J")
    cs.append(f)
above = {}
for v in ("mean", "zero", "res"):
    live = [f for f in cs if f[f"own_e__{v}"] >= 2 * abs(f[f"random_e__{v}"])]
    Ic = np.array([f[f"cross_e__{v}"] / f[f"own_e__{v}"] for f in live])
    above[v] = {"line_p95_e": lines[f"{v}__e"], "n_live": len(live), "n_above": int((Ic > lines[f"{v}__e"]).sum()), "share_above": float((Ic > lines[f"{v}__e"]).mean())}
# median against mean for B_t members and all neurons
vals = np.load(BANK / "values.npz")
hb = json.loads((BANK / "high_background.json").read_text())["members"]
ab, md = vals["abar"].astype(np.float64), vals["median"].astype(np.float64)
mb = np.array([[ab[l, k], md[l, k]] for l, k, _ in hb])
memJ = set()
for u in units:
    z = np.load(BANK / "e1/pairs" / f"{u}.npz")
    memJ |= {(int(l), int(k)) for l, k in zip(z["set_J_members_layer"], z["set_J_members_neuron"])}
mm = np.array([[ab[l, k], md[l, k]] for l, k in sorted(memJ)])
medmean = {"B_t_n": len(mb), "B_t_median_over_mean_median": float(np.median(mb[:, 1] / mb[:, 0])),
           "B_t_q10_q90": [float(np.percentile(mb[:, 1] / mb[:, 0], 10)), float(np.percentile(mb[:, 1] / mb[:, 0], 90))],
           "members_in_J_sets_n": len(mm), "members_median_over_mean": [float(x) for x in np.percentile(mm[:, 1] / mm[:, 0], [10, 50, 90])],
           "all_neurons_corr_median_mean": float(np.corrcoef(ab.ravel(), md.ravel())[0, 1])}
# planted gate sides
sides = m["gates"]["planted"]["sides"]
fail = [s for s in sides if s["member"] and not (s["planted"] > s["planted_dose1"] > 1e-5)]
# members-alone first-order x
pts = [p for p in json.loads((HERE.parent / "verdict_e1.json").read_text())["reported"]["R4"]["points"] if p["arm"] == "members"]
x, y = np.array([p["x"] for p in pts]), np.array([p["y"] for p in pts])
memx = {"n": len(x), "x_quantiles_10_50_90": [float(q) for q in np.percentile(x, [10, 50, 90])], "y_quantiles_10_50_90": [float(q) for q in np.percentile(y, [10, 50, 90])],
        "share_abs_x_below_0.01": float((np.abs(x) < 0.01).mean()), "fit_without_top5_x": None}
keep = np.argsort(np.abs(x))[:-5]
memx["fit_without_top5_x"] = {"slope": float(np.polyfit(x[keep], y[keep], 1)[0]), "r": float(np.corrcoef(x[keep], y[keep])[0, 1])}
case_own = {v: float(np.median([f[f"own_e__{v}"] for f in cs])) for v in ("mean", "zero", "median", "res")}
case_cross = {v: float(np.median([f[f"cross_e__{v}"] for f in cs])) for v in ("mean", "zero", "median", "res")}
out = {"cases_own_e_median_by_value": case_own, "cases_cross_e_median_by_value": case_cross, "p95_bootstrap_seed1": p95b, "cases_above_line": above, "median_vs_mean": medmean, "planted_failing_sides": fail, "members_first_order": memx}
(HERE / "recount_e1_extra.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=0))
