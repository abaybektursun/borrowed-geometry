"""Coordinator's hand recount of E6b's N_O2 from the pulled pair bank (results/e6/b/1/e1b/e1b/o2/pairs/*.npz):
side J, fall rule reuse_ablate.job_fall(...)["mean"], ratio cross/own per pair, median over pairs, percentile bootstrap over pairs (2,000 draws, seed 0)."""
import numpy as np, glob, json, sys
# reuse_ablate.job_fall inlined (its module imports torch, absent on the laptop): fall per context = (before - after) / before over contexts with a_P > 0, then the mean.
def job_fall_mean(before, after):
    before, after = np.asarray(before, np.float64), np.asarray(after, np.float64); pos = before > 0
    return float(((before[pos] - after[pos]) / before[pos]).mean())
fs = sorted(glob.glob("studies/instruments/results/e6/b/1/e1b/e1b/o2/pairs/*.npz"))
def fall(z, arm):
    i = list(z["J_arms"]).index(arm); return job_fall_mean(z["J_a_before"], z["J_a_after"][i])
out = {}
for name, (c, o) in {"N_O2_unexcluded_mean": ("cross_u__mean", "own_u__mean"), "N_O2_excluded_mean": ("cross_e__mean", "own_e__mean"),
                     "N_O2_unexcluded_zero": ("cross_u__zero", "own_u__zero"), "N_O2_excluded_zero": ("cross_e__zero", "own_e__zero")}.items():
    rs, owns, rnd = [], [], []
    for f in fs:
        z = np.load(f, allow_pickle=True); cf, of = fall(z, c), fall(z, o); rs.append(cf / of); owns.append(of)
        rnd.append(fall(z, c.replace("cross", "random")) / of)
    rs = np.array(rs); rng = np.random.default_rng(0)
    boots = [np.median(rs[rng.integers(0, len(rs), len(rs))]) for _ in range(2000)]
    out[name] = {"median": float(np.median(rs)), "lo": float(np.percentile(boots, 2.5)), "hi": float(np.percentile(boots, 97.5)), "n": int(len(rs)),
                 "own_fall_median": float(np.median(owns)), "random_over_own_median": float(np.median(rnd)), "frac_pairs_above_0.10": float(np.mean(rs > 0.10)),
                 "p95": float(np.percentile(rs, 95))}
print(json.dumps(out, indent=1)); json.dump(out, open("studies/instruments/results/e6/read_fable/recount_e6b_fable.json", "w"), indent=1)

# The verdict's statistic is E1b's R5 statistic: the median within each layer tercile, then the mean over the three terciles (null_mean_job.by_tercile
# in verdict_e6b.json averages to the headline). Recounted here with a bootstrap that resamples pairs within each tercile (2,000 draws, seed 0).
tw = {}
for name, (c, o) in {"mean__u": ("cross_u__mean", "own_u__mean"), "mean__e": ("cross_e__mean", "own_e__mean"), "zero__u": ("cross_u__zero", "own_u__zero"), "zero__e": ("cross_e__zero", "own_e__zero")}.items():
    by = {0: [], 1: [], 2: []}
    for f in fs:
        z = np.load(f, allow_pickle=True); by[int(z["tercile"])].append(fall(z, c) / fall(z, o))
    by = {t: np.array(v) for t, v in by.items()}; rng = np.random.default_rng(0)
    stat = lambda d: float(np.mean([np.median(d[t]) for t in (0, 1, 2)]))
    boots = [stat({t: by[t][rng.integers(0, len(by[t]), len(by[t]))] for t in (0, 1, 2)}) for _ in range(2000)]
    tw[name] = {"tercile_weighted": stat(by), "lo": float(np.percentile(boots, 2.5)), "hi": float(np.percentile(boots, 97.5)), "by_tercile": {t: float(np.median(by[t])) for t in (0, 1, 2)}, "n_by_tercile": {t: int(len(by[t])) for t in (0, 1, 2)}}
print("TERCILE-WEIGHTED (the verdict's statistic):"); print(json.dumps(tw, indent=1)); out["tercile_weighted"] = tw
json.dump(out, open("studies/instruments/results/e6/read_fable/recount_e6b_fable.json", "w"), indent=1)

# The verdict's per-tercile "median" is verdict2.wq's inverted CDF (the smallest value whose cumulative weight reaches one half): for an even count it is the
# lower middle value, where np.median averages the two middle values. Recounted with that convention:
def wq_median(v): v = np.sort(np.asarray(v, float)); c = np.cumsum(np.ones_like(v)); return float(v[np.searchsorted(c, 0.5 * c[-1])])
inv = {}
for name, (c, o) in {"mean__u": ("cross_u__mean", "own_u__mean"), "mean__e": ("cross_e__mean", "own_e__mean"), "zero__u": ("cross_u__zero", "own_u__zero"), "zero__e": ("cross_e__zero", "own_e__zero")}.items():
    by = {0: [], 1: [], 2: []}
    for f in fs:
        z = np.load(f, allow_pickle=True); by[int(z["tercile"])].append(fall(z, c) / fall(z, o))
    inv[name] = {"tercile_weighted_invcdf": float(np.mean([wq_median(by[t]) for t in (0, 1, 2)])), "by_tercile": {t: wq_median(by[t]) for t in (0, 1, 2)}}
print("INVERTED-CDF MEDIANS (verdict2.wq's convention):"); print(json.dumps(inv, indent=1)); out["tercile_weighted_invcdf"] = inv
json.dump(out, open("studies/instruments/results/e6/read_fable/recount_e6b_fable.json", "w"), indent=1)
