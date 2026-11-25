"""Different-model read of SPEC8, two more checks (seed 2; reads _rows_cache.npy from read_recount.py).

A. Does J/O* rise over the run at layers 4 to 30 (the Decision's "rises on its first over the whole run")? Per case, the Spearman correlation of J/O*
   (spec rule: valid, mean O* > 0) with the checkpoint index over the checkpoints before t_b, and over all entering checkpoints; the share of cases
   with J/O*(T_15) > J/O*(t_b - 4); medians of J/O* at fixed checkpoints T_4, T_8, T_12, T_15 by stratum.
B. Positive control for E1: plant break = t_b in k extra cases (chosen at random among those not within one step) and read E1's interval against
   the observed null's 95th percentile (0.283); the smallest k at which the rule fires.
"""
import collections
import pathlib

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
rows = [r for r in np.load(HERE / "_rows_cache.npy", allow_pickle=True) if r["live"]]
rng = np.random.default_rng(2)


def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1]) if len(x) >= 4 and np.std(rx) > 0 and np.std(ry) > 0 else np.nan


def boot_mean(rs, key, nb=2000, seed=0):
    g = np.random.default_rng(seed)
    by = collections.defaultdict(list)
    for r in rs:
        by[r["neuron"]].append(float(r[key]))
    ks = sorted(by)
    s = np.array([sum(by[k]) for k in ks]); n = np.array([len(by[k]) for k in ks])
    idx = g.integers(0, len(ks), size=(nb, len(ks)))
    v = s[idx].sum(1) / n[idx].sum(1)
    return float(s.sum() / n.sum()), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)), len(rs)


for nm, pr in (("whole", lambda r: True), ("layers_0_3", lambda r: r["low"]), ("layers_4_30", lambda r: not r["low"])):
    rs = [r for r in rows if pr(r)]
    for r in rs:
        pre = sorted(t for t in r["jo"] if t < r["b"])
        r["rho_pre"] = spearman(pre, [r["jo"][t] for t in pre]) if len(pre) >= 4 else np.nan
        allt = sorted(r["jo"])
        r["rho_all"] = spearman(allt, [r["jo"][t] for t in allt])
        r["up15"] = float(15 in r["jo"] and (r["b"] - 4) in r["jo"] and r["jo"][15] > r["jo"][r["b"] - 4])
    a = [r for r in rs if np.isfinite(r["rho_pre"])]
    b = [r for r in rs if np.isfinite(r["rho_all"])]
    c = [r for r in rs if 15 in r["jo"] and (r["b"] - 4) in r["jo"]]
    fx = {t: float(np.median([r["jo"][t] for r in rs if t in r["jo"]])) for t in (4, 8, 12, 15)}
    nfx = {t: sum(t in r["jo"] for r in rs) for t in (4, 8, 12, 15)}
    print(f"[A] {nm}: Spearman(J/O*, t) before t_b mean {boot_mean(a, 'rho_pre')}; over all entering t {boot_mean(b, 'rho_all')}; "
          f"share J/O*(T_15) > J/O*(t_b-4) {boot_mean(c, 'up15')}; J/O* median at T_4/T_8/T_12/T_15 {[round(fx[t], 3) for t in fx]} (n {list(nfx.values())})")

e1 = [r for r in rows if r["t_break"] is not None]
hit = [abs(r["t_break"] - r["b"]) <= 1 for r in e1]
miss = [i for i, h in enumerate(hit) if not h]
P95 = 0.28346456692913385
for k in range(0, 40, 2):
    planted = set(rng.choice(miss, k, replace=False).tolist()) if k else set()
    for i, r in enumerate(e1):
        r["e1p"] = float(hit[i] or i in planted)
    v, lo, hi, n = boot_mean(e1, "e1p")
    if lo > P95:
        print(f"[B] E1 fires (interval above 0.283) once {k} breaks are planted at t_b: share {v:.3f} [{lo:.3f}, {hi:.3f}] ({sum(hit) + k} of {n})")
        break
    print(f"[B] planted {k}: share {v:.3f} [{lo:.3f}, {hi:.3f}] -> not above")
print("READ_CHECKS2_OK")
