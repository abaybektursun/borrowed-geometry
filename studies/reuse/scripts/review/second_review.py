"""REUSE amendment 2, offline tasks A1–A3 (SPEC2 §2), on the primary bank. 0 GPU. Read-only on the bank.

    python3 studies/reuse/scripts/review/second_review.py            # from the worktree root; writes studies/reuse/results/primary/offline2.json

The falls, s and I are recomputed from falls/*.npz exactly as the second review's script did (`REVIEW_2026-11-01_second.md`, reviewer's
recompute.py, copied here and extended); nothing is read from verdict.json. Bootstraps: over neurons (pole without sign), 2,000 draws, seed 0,
95% percentile, as SPEC §6; the ceilings' s interval is over splits, as SPEC2 A2 says.

A1  own fall at birth and at T_15 over the jobs live at both (paired), cross fall the same: the correction of "driver concentration grows".
A2  mixture test on the related live jobs, split at I* = (planted median + own-ceiling median at birth) / 2; failing input: the unrelated jobs.
A3  convergence of s over training: s_T15 − s_birth over the jobs live at both, and over the ceiling reads whose split S3 read at T_15.
Every rule prints its inputs and its verdict; the rule text is copied into the output beside the verdict.
"""
import collections
import json
import pathlib

import numpy as np

ROOT = pathlib.Path("studies/reuse")
P = ROOT / "results/primary/1"
S3 = ROOT / "results/sniper/2/t15"
LOADS = {6: "t06", 7: "t07", 8: "t08", 9: "t09", 10: "t10", 11: "t11", 12: "t12", 13: "t13", 15: "t15"}
M = 50
N_BOOT, SEED = 2000, 0
PLANTED_MEDIAN = 0.174          # SPEC §3, frozen at T_15 (results/sniper/S3.json weighted_median, 0.174 [0.116, 0.223])
UNRELATED_S_REF = 0.10          # SPEC2 A2: "s of the 92 unrelated live jobs (median 0.10)"; the computed median is asserted against it


def arm_index(names, x):
    hits = [i for i, n in enumerate(names) if n == x or n == x + f"_direct_m{M}"]
    assert len(hits) == 1, (x, names)
    return hits[0]


def driver_set(z, i):
    s = set(zip(z["set_layer"][i].tolist(), z["set_neuron"][i].tolist()))
    s = {p for p in s if p[0] >= 0 and p[1] >= 0}
    assert len(s) == M, (len(s), i)
    return s


def falls(z):
    names = [str(a) for a in z["arm"]]
    a0 = z["a_before"].astype(np.float64)
    pos = a0 > 0
    out = {"n_pos": int(pos.sum()), "n": int(a0.size)}
    for x in ("identity", "own", "cross", "random", "foreign"):
        if not any(n == x or n.startswith(x) for n in names):
            continue
        a1 = z["a_after"][arm_index(names, x)].astype(np.float64)
        out[x] = float(((a0[pos] - a1[pos]) / a0[pos]).mean())
    own, cross = driver_set(z, arm_index(names, "own")), driver_set(z, arm_index(names, "cross"))
    out["s"] = len(own & cross) / M
    out["own_set"] = own
    out["I"] = out["cross"] / out["own"] if out["own"] != 0 else float("nan")
    return out


def neuron_of(job_or_split: str) -> str:
    return job_or_split.split(":")[0].split("__")[0].rstrip("+-")


def boot(rows, stat, key="neuron", seed=SEED, n=N_BOOT):
    """rows: dicts with a grouping key; stat: list of rows -> float. Percentile interval over resamples of the groups."""
    by = collections.defaultdict(list)
    for r in rows:
        by[r[key]].append(r)
    keys = sorted(by)
    rng = np.random.default_rng(seed)
    point = stat(rows)
    draws = np.array([stat([r for i in rng.integers(0, len(keys), len(keys)) for r in by[keys[i]]]) for _ in range(n)])
    ok = draws[np.isfinite(draws)]
    return {"value": float(point), "lo": float(np.percentile(ok, 2.5)), "hi": float(np.percentile(ok, 97.5)), "n": len(rows), "n_groups": len(keys),
            "group": key, "n_nonfinite_draws": int(n - ok.size), "n_boot": n, "seed": seed}


def med(k):
    return lambda rs: float(np.median([r[k] for r in rs]))


def rankdata(x):
    x = np.asarray(x, float)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(x.size)
    i = 0
    while i < x.size:
        j = i
        while j + 1 < x.size and x[order[j + 1]] == x[order[i]]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def spearman(x, y):
    rx, ry = rankdata(x), rankdata(y)
    return float(np.corrcoef(rx, ry)[0, 1])


def contains(iv, v):
    return iv["lo"] <= v <= iv["hi"]


def main():
    items = json.loads((ROOT / "inputs/primary_items.json").read_text())
    label = {j["job"]: j["label"] for j in items["jobs"]}
    birth = {j["job"]: int(j["birth"]) for j in items["jobs"]}
    assert len(label) == 150
    rows, ceil = {}, {}            # (job, t) -> falls;  (split, t) -> falls
    for t, d in LOADS.items():
        m = json.loads((P / d / "metrics.json").read_text())
        assert m["status"] == "done", (d, m["status"])
        for jid, v in m["jobs"].items():
            rows[(jid, t)] = falls(np.load(P / d / v["falls_path"]))
        for name, v in m["ceiling"].items():
            ceil[(name, t)] = falls(np.load(P / d / v["side2"]["falls_path"]))
    s3 = json.loads((S3 / "metrics.json").read_text())
    ceil15 = {name: falls(np.load(S3 / v["side2"]["falls_path"])) for name, v in s3["ceiling"].items()}

    def rec(jid, t):
        f = rows[(jid, t)]
        return {"job": jid, "neuron": neuron_of(jid), "label": label[jid], "I": f["I"], "s": f["s"], "own": f["own"], "cross": f["cross"],
                "cancelled": (f["own"] < 2 * abs(f["random"])) or (f["n_pos"] < 3)}
    B = {j: rec(j, birth[j]) for j in birth}
    T = {j: rec(j, 15) for j in birth}
    live = [B[j] for j in birth if not B[j]["cancelled"]]
    both = [j for j in birth if not B[j]["cancelled"] and not T[j]["cancelled"]]
    assert len(live) == 148 and len(both) == 147, (len(live), len(both))
    cb = [{"split": n, "neuron": neuron_of(n), "t": t, "I": f["I"], "s": f["s"]} for (n, t), f in ceil.items() if t != 15]
    assert len(cb) == 138, len(cb)
    out = {"inputs": {"primary_run": str(P), "s3_t15": str(S3), "items": str(ROOT / "inputs/primary_items.json"), "n_jobs": 150, "live_at_birth": len(live),
                      "live_at_both": len(both), "ceiling_reads_at_birth": len(cb), "bootstrap": {"n": N_BOOT, "seed": SEED, "groups": "neurons; ceilings' s over splits"}}}

    # ---------------------------------------------------------------- A1
    pair = [{"neuron": B[j]["neuron"], "d_own": T[j]["own"] - B[j]["own"], "d_cross": T[j]["cross"] - B[j]["cross"]} for j in both]
    a1 = {"own_fall_birth_median": float(np.median([B[j]["own"] for j in both])), "own_fall_T15_median": float(np.median([T[j]["own"] for j in both])),
          "own_fall_paired_diff": boot(pair, med("d_own")), "own_fall_rises": int(sum(p["d_own"] > 0 for p in pair)),
          "cross_fall_birth_median": float(np.median([B[j]["cross"] for j in both])), "cross_fall_T15_median": float(np.median([T[j]["cross"] for j in both])),
          "cross_fall_paired_diff": boot(pair, med("d_cross")), "n": len(both),
          "statement": "own fall does not change from birth to T_15; the cross fall rises. 'Driver concentration grows' is retracted; "
                       "'what one context set's drivers do for another context set of the same neuron grows' replaces it (SPEC2 A1, second review F4)."}
    out["A1"] = a1
    print(f"A1  own fall birth {a1['own_fall_birth_median']:.3f} -> T_15 {a1['own_fall_T15_median']:.3f}, paired median {a1['own_fall_paired_diff']['value']:+.3f} "
          f"[{a1['own_fall_paired_diff']['lo']:+.3f}, {a1['own_fall_paired_diff']['hi']:+.3f}], {a1['own_fall_rises']} of {len(both)} rise; "
          f"cross fall {a1['cross_fall_birth_median']:.3f} -> {a1['cross_fall_T15_median']:.3f}, paired {a1['cross_fall_paired_diff']['value']:+.3f} "
          f"[{a1['cross_fall_paired_diff']['lo']:+.3f}, {a1['cross_fall_paired_diff']['hi']:+.3f}]")

    # ---------------------------------------------------------------- A2
    ceil_med = float(np.median([c["I"] for c in cb]))
    I_star = (PLANTED_MEDIAN + ceil_med) / 2
    assert abs(I_star - 0.414) < 0.0015, I_star          # SPEC2 A2: 0.414, set before looking at the related jobs
    ceil_s = boot(cb, med("s"), key="split")
    unrel = [r for r in live if r["label"] == "unrelated"]
    rel = [r for r in live if r["label"] == "related"]
    assert len(rel) == 56 and len(unrel) == 92
    unrel_s_med = float(np.median([r["s"] for r in unrel]))
    assert abs(unrel_s_med - UNRELATED_S_REF) < 0.005, unrel_s_med

    def mixture(rs):
        hi_g, lo_g = [r for r in rs if r["I"] >= I_star], [r for r in rs if r["I"] < I_star]
        hs, ls = boot(hi_g, med("s")), boot(lo_g, med("s"))
        if contains(hs, ceil_s["value"]) and contains(ls, unrel_s_med):
            v = "mixture"
        elif hs["hi"] < ceil_s["lo"]:
            v = "partial reuse"
        else:
            v = "neither"
        return {"n_high": len(hi_g), "n_low": len(lo_g), "s_high": hs, "s_low": ls, "verdict": v,
                "checks": {"high_s_interval_contains_ceiling_s_median": contains(hs, ceil_s["value"]), "low_s_interval_contains_unrelated_s_median": contains(ls, unrel_s_med),
                           "high_s_interval_below_ceiling_s_interval": hs["hi"] < ceil_s["lo"]}}
    a2 = {"I_star": I_star, "I_star_inputs": {"planted_median_T15": PLANTED_MEDIAN, "own_ceiling_median_at_birth": ceil_med},
          "ceiling_s": ceil_s, "unrelated_s_median": unrel_s_med, "related": mixture(rel), "failing_input_unrelated": mixture(unrel),
          "spearman_I_s": {"related": spearman([r["I"] for r in rel], [r["s"] for r in rel]), "unrelated": spearman([r["I"] for r in unrel], [r["s"] for r in unrel]),
                           "ceilings": spearman([c["I"] for c in cb], [c["s"] for c in cb])},
          "rule": "mixture if the high group's s interval contains the ceilings' s median and the low group's s interval contains the unrelated s median; "
                  "partial reuse if the high group's s interval lies below the ceilings' s interval; neither otherwise (SPEC2 A2)"}
    a2["failing_input_ok"] = a2["failing_input_unrelated"]["verdict"] != "mixture"
    a2["verdict"] = a2["related"]["verdict"] if a2["failing_input_ok"] else "BROKEN: the failing input returned mixture"
    out["A2"] = a2
    r = a2["related"]
    print(f"A2  I* {I_star:.3f}; related high n {r['n_high']} s {r['s_high']['value']:.2f} [{r['s_high']['lo']:.2f}, {r['s_high']['hi']:.2f}], "
          f"low n {r['n_low']} s {r['s_low']['value']:.2f} [{r['s_low']['lo']:.2f}, {r['s_low']['hi']:.2f}]; ceilings s {ceil_s['value']:.2f} [{ceil_s['lo']:.2f}, {ceil_s['hi']:.2f}]; "
          f"unrelated s {unrel_s_med:.2f} -> {a2['verdict']}")
    f = a2["failing_input_unrelated"]
    print(f"    failing input (unrelated): high n {f['n_high']} s {f['s_high']['value']:.2f} [{f['s_high']['lo']:.2f}, {f['s_high']['hi']:.2f}] -> {f['verdict']} "
          f"({'fails as it must' if a2['failing_input_ok'] else 'BROKEN'})")
    print(f"    Spearman I~s: related {a2['spearman_I_s']['related']:+.2f}, unrelated {a2['spearman_I_s']['unrelated']:+.2f}, ceilings {a2['spearman_I_s']['ceilings']:+.2f}")

    # ---------------------------------------------------------------- A3
    ds = [{"neuron": B[j]["neuron"], "d": T[j]["s"] - B[j]["s"]} for j in both]
    jobs_ds = boot(ds, med("d"))
    cr = [{"split": n, "neuron": neuron_of(n), "t": t, "d": ceil15[n]["s"] - f["s"], "s_birth": f["s"], "s_T15": ceil15[n]["s"]} for (n, t), f in ceil.items() if t != 15 and n in ceil15]
    assert len(cr) == 17 and len({c["split"] for c in cr}) == 15, (len(cr), len({c["split"] for c in cr}))
    ceil_ds = boot(cr, med("d"))
    if jobs_ds["lo"] > 0 and ceil_ds["lo"] > 0:
        v3 = "converge"
    elif contains(jobs_ds, 0.0) or contains(ceil_ds, 0.0):
        v3 = "no change"
    else:
        v3 = "diverge"
    a3 = {"jobs_s_T15_minus_birth": jobs_ds, "jobs_s_birth_median": float(np.median([B[j]["s"] for j in both])), "jobs_s_T15_median": float(np.median([T[j]["s"] for j in both])),
          "ceilings_s_T15_minus_birth": ceil_ds, "ceilings_s_birth_median": float(np.median([c["s_birth"] for c in cr])), "ceilings_s_T15_median": float(np.median([c["s_T15"] for c in cr])),
          "beside": {"cross_fall_paired_rise": a1["cross_fall_paired_diff"], "own_fall_paired_diff": a1["own_fall_paired_diff"]}, "verdict": v3,
          "rule": "converge if both intervals are above 0; no change if either contains 0; diverge if either is below 0; applied in that order (SPEC2 A3)"}
    out["A3"] = a3
    print(f"A3  jobs s {a3['jobs_s_birth_median']:.2f} -> {a3['jobs_s_T15_median']:.2f}, paired {jobs_ds['value']:+.3f} [{jobs_ds['lo']:+.3f}, {jobs_ds['hi']:+.3f}] (n {len(both)}); "
          f"ceilings s {a3['ceilings_s_birth_median']:.2f} -> {a3['ceilings_s_T15_median']:.2f}, paired {ceil_ds['value']:+.3f} [{ceil_ds['lo']:+.3f}, {ceil_ds['hi']:+.3f}] "
          f"({len(cr)} reads, 15 splits) -> {v3}")

    dst = ROOT / "results/primary/offline2.json"
    dst.write_text(json.dumps(out, indent=1))
    print("OFFLINE2_OK", dst)


if __name__ == "__main__":
    main()
