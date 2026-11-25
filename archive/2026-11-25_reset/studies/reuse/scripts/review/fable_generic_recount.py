"""Independent recount of the SPEC6 GENERIC bank (studies/reuse/SPEC6_generic.md §2, §6) for the review: job falls from the npz, the per-pair
ratios under each (exclusion, scale), the paired differences N1 to N3 with the tercile-weighted median (thirds) and a bootstrap over pairs within
tercile (seed 1 against the verdict's seed 0), the cases' I'_held and I'_free with the cancel rule applied here and a bootstrap over neurons, the
members-alone and single-member falls free and held, and W1 from the prebirth arrays. Shares no code with verdict_generic.py.

    python3 studies/reuse/scripts/review/fable_generic_recount.py --run <dir holding t15/> --items birth_items.json [--verdict verdict_generic.json]
"""
import argparse
import collections
import json
import pathlib

import numpy as np

NB, SEED = 2000, 1


def fall_of(z):
    b, a = z["a_before"].astype(np.float64), z["a_after"].astype(np.float64)
    pos = b > 0
    return float(np.mean(1.0 - a[pos] / b[pos])) if pos.sum() else float("nan"), int(pos.sum())


def wmedian(vals, w):
    o = np.argsort(vals); v, ww = np.asarray(vals)[o], np.asarray(w)[o]; c = np.cumsum(ww) / ww.sum()
    return float(v[np.searchsorted(c, 0.5)])


def tercile_stat(rows, key, rng, nb=NB, pooled=False):
    """The verdict's statistic (SPEC2's planted_ref): the mean over the three terciles of the tercile's median (tercile weights 1/3), bootstrap over
    pairs within tercile. With pooled=True, the first version of this recount: one weighted median over the pooled pairs, each tercile's weight 1/3
    split equally among its pairs (a different statistic; kept for the record, reported as "pooled"). Pairs whose value is not finite (the
    held-scale forward returned NaN for some contexts) are dropped and counted (n_nonfinite). (Corrected 2026-11-02 after the Opus read.)"""
    n_bad = sum(not np.isfinite(r[key]) for r in rows)
    rows = [r for r in rows if np.isfinite(r[key])]
    if not rows:
        return {"value": float("nan"), "lo": float("nan"), "hi": float("nan"), "p95": float("nan"), "n": 0, "n_nonfinite": n_bad}
    by = collections.defaultdict(list)
    for r in rows:
        by[r["tercile"]].append(r[key])
    def stat(groups):
        if not pooled:
            return float(np.mean([np.median(xs) for xs in groups.values()]))
        vals, w = [], []
        for t, xs in groups.items():
            vals += list(xs); w += [1.0 / (3 * len(xs))] * len(xs)
        return wmedian(vals, w)
    v = stat(by); draws = []
    for _ in range(nb):
        g = {t: [xs[i] for i in rng.choice(len(xs), len(xs))] for t, xs in by.items()}
        draws.append(stat(g))
    return {"value": v, "lo": float(np.percentile(draws, 2.5)), "hi": float(np.percentile(draws, 97.5)), "p95": float(np.percentile([x for xs in by.values() for x in xs], 95)), "n": len(rows), "n_nonfinite": n_bad}


def boot_neurons(rows, key, rng, stat=np.median, nb=NB):
    n_bad = sum(not np.isfinite(r[key]) for r in rows)
    rows = [r for r in rows if np.isfinite(r[key])]
    by = collections.defaultdict(list)
    for r in rows:
        by[r["neuron"]].append(r[key])
    ks = sorted(by); vals = [r[key] for r in rows]
    draws = [stat([x for i in rng.choice(len(ks), len(ks)) for x in by[ks[i]]]) for _ in range(nb)]
    return {"value": float(stat(vals)), "lo": float(np.percentile(draws, 2.5)), "hi": float(np.percentile(draws, 97.5)), "n": len(rows), "n_nonfinite": n_bad}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--items", required=True); ap.add_argument("--verdict", default=None)
    a = ap.parse_args()
    run, it = pathlib.Path(a.run) / "t15", json.load(open(a.items))
    F = run / "falls"
    rng = np.random.default_rng(SEED)
    f = lambda p: fall_of(np.load(p))[0]
    # pairs
    pairs = []
    for pl in it["planted"]:
        u = pl["unit"]; r = {"unit": u, "tercile": pl["tercile"], "layer": pl["layer"]}
        for ex in ("none", "g1", "g3", "pl1"):
            for sc in ("free", "held"):
                own, cross = f(F / f"{u}__planted__own__{ex}__{sc}.npz"), f(F / f"{u}__planted__cross__{ex}__{sc}.npz")
                r[f"I_{ex}_{sc}"] = cross / own
        for arm in ("members", "single"):
            for sc in ("free", "held"):
                p = F / f"{u}__planted__{arm}__none__{sc}.npz"
                r[f"{arm}_{sc}"] = f(p) if p.exists() else float("nan")
        r["d_N1"] = r["I_none_free"] - r["I_none_held"]; r["d_N1_g1"] = r["I_g1_free"] - r["I_g1_held"]
        r["d_N2"] = r["I_g1_free"] - r["I_g3_free"]; r["d_N3"] = r["I_pl1_free"] - r["I_g1_free"]
        pairs.append(r)
    out = {}
    for key in ("d_N1", "d_N1_g1", "d_N2", "d_N3", "I_none_free", "I_none_held", "I_g1_free", "I_g1_held", "I_g3_free", "I_g3_held", "I_pl1_free", "I_pl1_held"):
        out[key] = tercile_stat(pairs, key, rng)
        out[key + "_pooled"] = tercile_stat(pairs, key, rng, pooled=True)
    for e in ("none", "g1", "g3", "pl1"):  # like for like: the free value on the pairs whose held value is finite
        sub = [r for r in pairs if np.isfinite(r[f"I_{e}_held"])]
        out[f"I_{e}_free_on_finite_held"] = tercile_stat(sub, f"I_{e}_free", rng)
    ms = [r for r in pairs if np.isfinite(r["members_free"])]
    out["members_free"] = tercile_stat(ms, "members_free", rng) if ms else None; out["members_held"] = tercile_stat(ms, "members_held", rng) if ms else None
    for r in ms:
        r["norm_share"] = 1.0 - r["members_held"] / r["members_free"] if r["members_free"] > 0 else float("nan")
    out["members_norm_share"] = tercile_stat([r for r in ms if np.isfinite(r["norm_share"])], "norm_share", rng) if ms else None
    out["single_free"] = tercile_stat(pairs, "single_free", rng); out["single_held"] = tercile_stat(pairs, "single_held", rng)
    # cases
    hb = json.load(open(run / "high_background.json")); members = {(int(l), int(n)) for l, n, _ in hb["members"]}
    cases = []
    for c in it["primary"]:
        k = f"{c['pole']}__c{c['c']}"
        r = {"job": c["job"], "neuron": c["pole"][:-1], "layer": c["layer"], "tercile": c["tercile"]}
        for arm in ("own", "cross", "random", "foreign"):
            for sc in ("free", "held"):
                z = np.load(F / f"{k}__{arm}__g1__{sc}.npz"); r[f"{arm}_{sc}"], r[f"npos_{arm}_{sc}"] = fall_of(z)
        r["cancelled"] = (r["own_free"] < 2 * abs(r["random_free"])) or (r["npos_own_free"] < 3)
        r["I_free"] = r["cross_free"] / r["own_free"]; r["I_held"] = r["cross_held"] / r["own_held"]
        # W1 from the prebirth arrays
        pb = np.load(run / "prebirth" / f"{k}__J.npz")
        g, u = pb["gP"].astype(np.float64), pb["uP"].astype(np.float64)
        sg = 1.0 / (1.0 + np.exp(-g)); cg = np.mean((sg + g * sg * (1 - sg)) * u); cu = np.mean(g * sg)
        omega = np.abs(cg * pb["loadsG"].astype(np.float64) + cu * pb["loadsU"].astype(np.float64))  # [L, W]
        L, W = omega.shape
        for (l, n) in members:
            if l < L:
                omega[l, n] = -1.0
        flat = np.argsort(-omega.ravel())[:50]; top = {(int(i // W), int(i % W)) for i in flat}
        D = {(int(l), int(n)) for l, n in zip(pb["D_layer"], pb["D_neuron"])}
        r["w1"] = len(top & D) / 50.0
        prox = omega * (pb["a_mean_abs"].astype(np.float64) * pb["s_mean"].astype(np.float64)[:, None])
        for (l, n) in members:
            if l < L:
                prox[l, n] = -1.0
        flatp = np.argsort(-prox.ravel())[:50]; r["proxy"] = len({(int(i // W), int(i % W)) for i in flatp} & D) / 50.0
        cases.append(r)
    live = [r for r in cases if not r["cancelled"]]
    fin = [r for r in live if np.isfinite(r["I_held"]) and np.isfinite(r["own_held"])]
    out["cases"] = {"n": len(cases), "live": len(live), "n_finite_held": len(fin), "I_free": boot_neurons(live, "I_free", rng), "I_held": boot_neurons(live, "I_held", rng),
                    "I_free_on_finite": boot_neurons(fin, "I_free", rng), "own_free_on_finite": boot_neurons(fin, "own_free", rng),
                    "own_free": boot_neurons(live, "own_free", rng), "own_held": boot_neurons(live, "own_held", rng),
                    "I_free_minus_held": boot_neurons([dict(r, d=r["I_free"] - r["I_held"]) for r in live], "d", rng),
                    "W1": boot_neurons(live, "w1", rng), "proxy": boot_neurons(live, "proxy", rng)}
    fmt = lambda b: (f"{b['value']:.3f} [{b['lo']:.3f}, {b['hi']:.3f}]" + (f" (n {b['n']}, non-finite {b['n_nonfinite']})" if b.get("n_nonfinite") else "")) if b else "n/a"
    print(f"pairs {len(pairs)} (the verdict's statistic, mean of tercile medians): null none free {fmt(out['I_none_free'])} held {fmt(out['I_none_held'])} free on the same pairs {fmt(out['I_none_free_on_finite_held'])} | g1 free {fmt(out['I_g1_free'])} held {fmt(out['I_g1_held'])} free on the same {fmt(out['I_g1_free_on_finite_held'])} | g3 free {fmt(out['I_g3_free'])} held {fmt(out['I_g3_held'])} free on the same {fmt(out['I_g3_free_on_finite_held'])} | pl1 free {fmt(out['I_pl1_free'])} held {fmt(out['I_pl1_held'])}")
    print(f"   pooled statistic (first version): none free {fmt(out['I_none_free_pooled'])} | g1 free {fmt(out['I_g1_free_pooled'])} | N1 {fmt(out['d_N1_pooled'])} N2 {fmt(out['d_N2_pooled'])} N3 {fmt(out['d_N3_pooled'])}")
    print(f"N1 d_held (none) {fmt(out['d_N1'])} | d_held (g1) {fmt(out['d_N1_g1'])} | N2 d_cut {fmt(out['d_N2'])} | N3 d_perlayer {fmt(out['d_N3'])}")
    print(f"members-alone free {fmt(out['members_free'])} held {fmt(out['members_held'])} norm share {fmt(out['members_norm_share'])} (n {len(ms)}) | single free {fmt(out['single_free'])} held {fmt(out['single_held'])}")
    cs = out["cases"]; print(f"cases live {cs['live']} of {cs['n']}, finite under held {cs['n_finite_held']}: I'_free {fmt(cs['I_free'])} (on the finite {fmt(cs['I_free_on_finite'])}) I'_held {fmt(cs['I_held'])} diff {fmt(cs['I_free_minus_held'])} | own' free {fmt(cs['own_free'])} (on the finite {fmt(cs['own_free_on_finite'])}) held {fmt(cs['own_held'])} | W1 {fmt(cs['W1'])} proxy {fmt(cs['proxy'])}")
    print(f"N4: I'_held [{cs['I_held']['lo']:.3f}, {cs['I_held']['hi']:.3f}] against null'_g1_held [{out['I_g1_held']['lo']:.3f}, {out['I_g1_held']['hi']:.3f}] -> {'no overlap, I higher' if cs['I_held']['lo'] > out['I_g1_held']['hi'] else 'overlap or lower'}")
    if a.verdict:
        V = json.load(open(a.verdict)); R = V["rules"]
        print("VERDICT:", {k: (round(x["value"], 3) if isinstance(x, dict) and "value" in x else (x.get("verdict") if isinstance(x, dict) else x)) for k, x in R.items()})
    json.dump(out, open(pathlib.Path(a.run).parent / "recount_fable_generic.json" if (pathlib.Path(a.run).name == "generic") else pathlib.Path(a.run) / "recount_fable_generic.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
