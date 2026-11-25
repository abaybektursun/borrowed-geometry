"""Different-model read of SPEC6 (task A): an independent recount from the npz, seed 2, 2,000 draws. Shares no code with verdict_generic.py
or fable_generic_recount.py. NumPy only. Writes recount_read.json beside itself and prints a table.

    python3 studies/reuse/results/generic/read/recount_read.py
"""
import collections
import json
import pathlib

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[4]
T15 = REPO / "studies/reuse/results/generic/1/generic/t15"
FALLS = T15 / "falls"
ITEMS = json.loads((REPO / "studies/reuse/inputs/birth_items.json").read_text())
NB, SEED = 2000, 2
EXCL = ("none", "g1", "g3", "pl1")
SC = ("free", "held")


def job_fall(path):
    z = np.load(path)
    b = z["a_before"].astype(np.float64)
    a = z["a_after"].astype(np.float64)
    keep = b > 0
    if keep.sum() == 0:
        return float("nan"), 0
    return float(np.mean((b[keep] - a[keep]) / b[keep])), int(keep.sum())


def lower_median(v):
    """inverted-CDF median of equally weighted values: the smallest value whose cumulative share reaches 1/2."""
    s = np.sort(np.asarray(v, float))
    return float(s[int(np.ceil(0.5 * len(s))) - 1])


def null_stat(by_t):
    """the verdict's construction: sum over terciles of (1/3) x the tercile's inverted-CDF median."""
    return sum(lower_median(v) / 3.0 for v in by_t.values())


def pooled_stat(by_t):
    """the seed-1 recount's construction: one weighted median over all pairs, each tercile's weight 1/3 split equally among its pairs."""
    vals = np.concatenate([np.asarray(v, float) for v in by_t.values()])
    w = np.concatenate([np.full(len(v), 1.0 / (3 * len(v))) for v in by_t.values()])
    o = np.argsort(vals, kind="stable")
    c = np.cumsum(w[o]) / w.sum()
    return float(vals[o][np.searchsorted(c, 0.5)])


def p95_pooled(by_t):
    vals = np.concatenate([np.asarray(v, float) for v in by_t.values()])
    w = np.concatenate([np.full(len(v), 1.0 / (3 * len(v))) for v in by_t.values()])
    o = np.argsort(vals, kind="stable")
    c = np.cumsum(w[o])
    return float(vals[o][np.searchsorted(c, 0.95 * c[-1])])


def tercile_boot(rows, key, stat=null_stat, seed=SEED):
    vals = {}
    bad = 0
    for r in rows:
        x = r[key]
        if not np.isfinite(x):
            bad += 1
            continue
        vals.setdefault(r["tercile"], []).append(x)
    vals = {t: np.asarray(v) for t, v in sorted(vals.items())}
    if len(vals) < 3:
        return {"value": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": sum(len(v) for v in vals.values()), "n_nonfinite": bad,
                "n_by_tercile": {t: len(v) for t, v in vals.items()}}
    rng = np.random.default_rng(seed)
    draws = np.empty(NB)
    for b in range(NB):
        draws[b] = stat({t: v[rng.integers(0, len(v), len(v))] for t, v in vals.items()})
    return {"value": stat(vals), "lo": float(np.percentile(draws, 2.5)), "hi": float(np.percentile(draws, 97.5)), "p95": p95_pooled(vals),
            "n": sum(len(v) for v in vals.values()), "n_nonfinite": bad, "n_by_tercile": {t: len(v) for t, v in vals.items()},
            "tercile_medians": {t: lower_median(v) for t, v in vals.items()}}


def neuron_boot(rows, key, seed=SEED):
    bad = sum(not np.isfinite(r[key]) for r in rows)
    ok = [r for r in rows if np.isfinite(r[key])]
    g = collections.defaultdict(list)
    for r in ok:
        g[r["neuron"]].append(r[key])
    ks = sorted(g)
    rng = np.random.default_rng(seed)
    draws = np.empty(NB)
    for b in range(NB):
        draws[b] = np.median([x for i in rng.integers(0, len(ks), len(ks)) for x in g[ks[i]]])
    return {"value": float(np.median([r[key] for r in ok])), "lo": float(np.percentile(draws, 2.5)), "hi": float(np.percentile(draws, 97.5)),
            "n": len(ok), "n_nonfinite": bad, "n_neurons": len(ks)}


def main():
    mt = json.loads((T15 / "metrics.json").read_text())
    out = {"seed": SEED, "n_boot": NB}
    # ---------------------------------------------------------------- falls against metrics.json
    maxdiff, n_files, nan_both = 0.0, 0, 0
    for rec in list(mt["jobs"].values()) + list(mt["ceiling"].values()) + list(mt["planted"].values()):
        for k, f in rec["falls"].items():
            v, npos = job_fall(T15 / f["path"])
            n_files += 1
            if np.isnan(v) and np.isnan(f["mean"]):
                nan_both += 1
                continue
            assert np.isfinite(v) == np.isfinite(f["mean"]), (f["path"], v, f["mean"])
            maxdiff = max(maxdiff, abs(v - f["mean"]))
            assert npos == f["n_pos"], f["path"]
    out["falls_vs_metrics"] = {"n_files": n_files, "max_abs_diff_finite": maxdiff, "n_nan_in_both": nan_both}
    # ---------------------------------------------------------------- pairs
    pairs = []
    for p in ITEMS["planted"]:
        u = p["unit"]
        r = {"unit": u, "layer": p["layer"], "tercile": p["tercile"]}
        for e in EXCL:
            for s in SC:
                o, _ = job_fall(FALLS / f"{u}__planted__own__{e}__{s}.npz")
                c, _ = job_fall(FALLS / f"{u}__planted__cross__{e}__{s}.npz")
                r[f"own_{e}_{s}"], r[f"cross_{e}_{s}"] = o, c
                r[f"I_{e}_{s}"] = c / o if o != 0 else float("nan")
        for arm in ("members", "single"):
            for s in SC:
                q = FALLS / f"{u}__planted__{arm}__none__{s}.npz"
                r[f"{arm}_{s}"] = job_fall(q)[0] if q.exists() else float("nan")
        r["N1"] = r["I_none_free"] - r["I_none_held"]
        r["N1_g1"] = r["I_g1_free"] - r["I_g1_held"]
        r["N2"] = r["I_g1_free"] - r["I_g3_free"]
        r["N3"] = r["I_pl1_free"] - r["I_g1_free"]
        pairs.append(r)
    out["nulls"] = {f"{e}_{s}": tercile_boot(pairs, f"I_{e}_{s}") for e in EXCL for s in SC}
    out["nulls_pooled_stat"] = {f"{e}_{s}": tercile_boot(pairs, f"I_{e}_{s}", stat=pooled_stat) for e in EXCL for s in SC}
    out["paired"] = {k: tercile_boot(pairs, k) for k in ("N1", "N1_g1", "N2", "N3")}
    out["paired_pooled_stat"] = {k: tercile_boot(pairs, k, stat=pooled_stat) for k in ("N1", "N1_g1", "N2", "N3")}
    fin_none = [r for r in pairs if np.isfinite(r["I_none_held"])]
    fin_g1 = [r for r in pairs if np.isfinite(r["I_g1_held"])]
    out["same_pairs"] = {"none_free_on_30": tercile_boot(fin_none, "I_none_free"), "none_held_on_30": tercile_boot(fin_none, "I_none_held"),
                         "g1_free_on_36": tercile_boot(fin_g1, "I_g1_free"), "g1_held_on_36": tercile_boot(fin_g1, "I_g1_held"),
                         "n_none": len(fin_none), "n_g1": len(fin_g1)}
    # members-alone, single
    mem = [r for r in pairs if np.isfinite(r["members_free"])]
    mf = [r["members_free"] for r in mem]
    mh = [r["members_held"] for r in mem if np.isfinite(r["members_held"])]
    both = [r for r in mem if np.isfinite(r["members_held"])]
    out["members"] = {"n_read": len(mem), "n_held_finite": len(mh), "free_median": float(np.median(mf)), "held_median": float(np.median(mh)),
                      "free_median_on_held_finite": float(np.median([r["members_free"] for r in both])),
                      "norm_share_of_medians": 1 - float(np.median(mh)) / float(np.median(mf)),
                      "per_pair_held_gt_free": int(sum(r["members_held"] > r["members_free"] for r in both)), "n_both": len(both),
                      "per_pair_norm_share_median": float(np.median([1 - r["members_held"] / r["members_free"] for r in both if r["members_free"] != 0]))}
    sf = [r["single_free"] for r in pairs]
    sh = [r["single_held"] for r in pairs if np.isfinite(r["single_held"])]
    out["single"] = {"n": len(sf), "n_held_finite": len(sh), "free_median": float(np.median(sf)), "held_median": float(np.median(sh)),
                     "per_pair_held_gt_free": int(sum(r["single_held"] > r["single_free"] for r in pairs if np.isfinite(r["single_held"])))}
    # ---------------------------------------------------------------- cases
    cases = []
    for j in ITEMS["primary"]:
        key = f"{j['pole']}__c{j['c']}"
        r = {"job": j["job"], "pole": j["pole"], "neuron": j["pole"].rstrip("+-"), "layer": j["layer"], "tercile": j["tercile"]}
        for arm in ("own", "cross", "random", "foreign"):
            for s in SC:
                r[f"{arm}_{s}"], r[f"npos_{arm}_{s}"] = job_fall(FALLS / f"{key}__{arm}__g1__{s}.npz")
        for s in SC:
            r[f"I_{s}"] = r[f"cross_{s}"] / r[f"own_{s}"] if r[f"own_{s}"] != 0 else float("nan")
            r[f"cancel_{s}"] = bool(not (r[f"own_{s}"] >= 2 * abs(r[f"random_{s}"])) or r[f"npos_own_{s}"] < 3)
        r["I_diff"] = r["I_free"] - r["I_held"]
        r["finite_held"] = all(np.isfinite(r[f"{a}_held"]) for a in ("own", "cross", "random", "foreign"))
        cases.append(r)
    live = [r for r in cases if not r["cancel_free"]]
    fin = [r for r in live if np.isfinite(r["I_held"]) and np.isfinite(r["own_held"]) and np.isfinite(r["random_held"])]
    nan_held_cancel = sum(r["cancel_held"] and not (np.isfinite(r["own_held"]) and np.isfinite(r["random_held"])) for r in cases)
    out["cases"] = {"n": len(cases), "live": len(live), "cancel_free": sum(r["cancel_free"] for r in cases), "cancel_held": sum(r["cancel_held"] for r in cases),
                    "cancel_held_with_nonfinite_own_or_random": nan_held_cancel,
                    "cancel_held_finite_cases": sum(r["cancel_held"] for r in cases if np.isfinite(r["own_held"]) and np.isfinite(r["random_held"])),
                    "live_with_any_nonfinite_held_arm": sum(not r["finite_held"] for r in live), "live_finite_I_own_random": len(fin),
                    "I_free_all_live": neuron_boot(live, "I_free"), "I_held_all_live_dropping_nonfinite": neuron_boot(live, "I_held"),
                    "I_free_finite": neuron_boot(fin, "I_free"), "I_held_finite": neuron_boot(fin, "I_held"), "I_diff_finite": neuron_boot(fin, "I_diff")}
    for arm in ("own", "cross", "random", "foreign"):
        for s in SC:
            out["cases"][f"{arm}_{s}_finite_median"] = float(np.median([r[f"{arm}_{s}"] for r in fin]))
        out["cases"][f"{arm}_free_all_live_median"] = float(np.median([r[f"{arm}_free"] for r in live]))
    (HERE / "recount_read.json").write_text(json.dumps({"out": out, "pairs": pairs, "cases": cases}, indent=1, default=float))
    f3 = lambda b: f"{b['value']:.3f} [{b['lo']:.3f}, {b['hi']:.3f}] (n {b['n']}, non-finite {b['n_nonfinite']})"
    print("falls vs metrics:", out["falls_vs_metrics"])
    for k, b in out["nulls"].items():
        print(f"null {k}: {f3(b)} p95 {b.get('p95', float('nan')):.3f} tercile medians {b.get('tercile_medians')} | pooled stat {out['nulls_pooled_stat'][k]['value']:.3f}")
    for k, b in out["paired"].items():
        print(f"paired {k}: {f3(b)} tercile medians {b.get('tercile_medians')} | pooled stat {f3(out['paired_pooled_stat'][k])}")
    for k, b in out["same_pairs"].items():
        print(k, f3(b) if isinstance(b, dict) else b)
    print("members", out["members"])
    print("single", out["single"])
    c = out["cases"]
    print({k: v for k, v in c.items() if not isinstance(v, dict)})
    for k in ("I_free_all_live", "I_held_all_live_dropping_nonfinite", "I_free_finite", "I_held_finite", "I_diff_finite"):
        print(k, f3(c[k]))


if __name__ == "__main__":
    main()
