"""Independent reader's recount of INSTRUMENTS E6b (OLMo-2) and the like-for-like references, from the pair banks.

Run from the main worktree root (relative paths):
    uv run --no-project --with numpy --with scipy python <this file> <out.json>

Fall rule (infra/pg/reuse_ablate.py job_fall, inlined because that module imports torch): per context with a_before > 0,
fall = (before - after) / before; the mean over those contexts. Every fall is checked against the job's metrics.json (1e-6).
I = fall(cross) / fall(own) on side J (nan when own is 0).
Statistics, each computed three ways on the same pairs:
  wq   verdict2.planted_ref re-implemented: per layer tercile the inverted-CDF median (the smallest value whose cumulative count reaches
       half: the lower middle value for an even count), terciles weighted 1/3, one default_rng(0) drawing pairs within tercile 0, then 1,
       then 2, as an (2000, n_t) integer array per tercile, the same draw indices for every statistic; percentile interval 2.5 / 97.5.
  np   the same with numpy's median (the mean of the two middle values) on the same draw indices.
  plain  numpy's median over all pairs; bootstrap over pairs, default_rng(0), 2000 draws.
"""
import glob
import json
import pathlib
import sys

import numpy as np

R = pathlib.Path("studies/instruments/results")
N_BOOT, SEED = 2000, 0


def job_fall(b, a):
    b, a = np.asarray(b, np.float64), np.asarray(a, np.float64)
    pos = b > 0
    return float(((b[pos] - a[pos]) / b[pos]).mean()) if pos.any() else float("nan")


def wq_median(v):
    v = np.sort(np.asarray(v, float))
    c = np.arange(1, v.size + 1, dtype=float)
    return float(v[np.searchsorted(c, 0.5 * c[-1])])


def wq(v, w, q):
    v, w = np.asarray(v, float), np.asarray(w, float)
    o = np.argsort(v, kind="stable")
    c = np.cumsum(w[o])
    return float(v[o][np.searchsorted(c, q * c[-1])])


def tercile_stat(vals: dict, ter: dict):
    """vals {unit: I}; returns wq and np statistics with intervals (planted_ref's draw order) and the weighted p95."""
    rng = np.random.default_rng(SEED)
    out = {"wq": [0.0, np.zeros(N_BOOT)], "np": [0.0, np.zeros(N_BOOT)]}
    by, allv, allw = {}, [], []
    for t in (0, 1, 2):
        P = sorted(u for u in vals if ter[u] == t)
        V = np.array([vals[u] for u in P], float)
        assert np.isfinite(V).all(), ("non-finite I", t)
        idx = rng.integers(0, len(P), (N_BOOT, len(P)))
        out["wq"][0] += wq_median(V) / 3
        out["np"][0] += float(np.median(V)) / 3
        for b in range(N_BOOT):
            out["wq"][1][b] += wq_median(V[idx[b]]) / 3
            out["np"][1][b] += float(np.median(V[idx[b]])) / 3
        by[t] = {"n": len(P), "wq_median": wq_median(V), "np_median": float(np.median(V)), "n_above_0.10": int((V > 0.10).sum()),
                 "min": float(V.min()), "max": float(V.max())}
        allv.append(V)
        allw.append(np.full(len(P), 1 / 3 / len(P)))
    res = {k: {"value": p, "lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5))} for k, (p, d) in out.items()}
    res["p95_weighted_wq"] = wq(np.concatenate(allv), np.concatenate(allw), 0.95)
    res["by_tercile"] = by
    return res


def plain(vals: dict):
    V = np.array([vals[u] for u in sorted(vals)], float)
    rng = np.random.default_rng(SEED)
    d = [float(np.median(V[rng.integers(0, V.size, V.size)])) for _ in range(N_BOOT)]
    return {"value": float(np.median(V)), "lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5)), "n": int(V.size),
            "share_above_0.10": float(np.mean(V > 0.10)), "p95_plain": float(np.percentile(V, 95))}


BANKS = {
    "o2_e6b": dict(pairs=R / "e6/b/1/e1b/e1b/o2/pairs", metrics=R / "e6/b/1/e1b/metrics.json", hb=R / "e6/b/1/e1b/high_background.json",
                   items=(pathlib.Path("studies/instruments/results/e6/b/1/items/e6b_items.json"), ("models", "o2", "planted"))),
    "o7_e5t4": dict(pairs=R / "e5/1/t4/e1b/o7/pairs", metrics=R / "e5/1/t4/metrics.json", hb=R / "e5/1/t4/high_background.json",
                    items=(pathlib.Path("studies/instruments/inputs/e5_items.json"), ("models", "o7", "planted"))),
    "g4_e1b": dict(pairs=R / "e1b/1/g4/e1b/g4/pairs", metrics=R / "e1b/1/g4/metrics.json", hb=R / "e1b/1/g4/high_background.json",
                   items=(pathlib.Path("studies/instruments/inputs/e1b_items.json"), ("models", "g4", "planted"))),
    "q4b_e1b": dict(pairs=R / "e1b/1/q4b/e1b/q4b/pairs", metrics=R / "e1b/1/q4b/metrics.json", hb=R / "e1b/1/q4b/high_background.json",
                    items=(pathlib.Path("studies/instruments/inputs/e1b_items.json"), ("models", "q4b", "planted"))),
    "o7_e1": dict(pairs=R / "e1/1/t15/e1/pairs", metrics=R / "e1/1/t15/metrics.json", hb=R / "e1/1/t15/high_background.json",
                  items=(pathlib.Path("studies/instruments/inputs/e1_items.json"), ("planted",))),
}
ARMS = {"mean__u": ("cross_u__mean", "own_u__mean"), "mean__e": ("cross_e__mean", "own_e__mean"),
        "zero__u": ("cross_u__zero", "own_u__zero"), "zero__e": ("cross_e__zero", "own_e__zero")}


def items_of(path_keys):
    p, ks = path_keys
    v = json.loads(p.read_text())
    for k in ks:
        v = v[k]
    return v


def read_bank(name, b):
    planted = items_of(b["items"])
    ter = {p["unit"]: int(p["tercile"]) for p in planted}
    layer = {p["unit"]: int(p["layer"]) for p in planted}
    m = json.loads(b["metrics"].read_text())
    hb = json.loads(b["hb"].read_text())
    inB = {(int(l), int(k)) for l, k, _ in hb["members"]}
    I = {k: {} for k in ARMS}
    I_O = {k: {} for k in ARMS}
    own_fall, rnd_over_own, falls_checked, max_dev = {}, {}, 0, 0.0
    shared, shared_B, cross_B, own_B, cross_is_other_own = {}, {}, {}, {}, {}
    npz_ter_mismatch = []
    for u in sorted(ter):
        z = np.load(b["pairs"] / f"{u}.npz")
        if int(z["tercile"]) != ter[u]:
            npz_ter_mismatch.append(u)
        for s in ("J", "O"):
            names = [str(x) for x in z[f"{s}_arms"]]
            bf, A = z[f"{s}_a_before"], z[f"{s}_a_after"]
            rec = m["pairs"][u]["sides"][s]["falls"]
            f = {}
            for i, n in enumerate(names):
                f[n] = job_fall(bf, A[i])
                g = rec[n]["mean"]
                if not (np.isnan(f[n]) and np.isnan(g)):
                    max_dev = max(max_dev, abs(f[n] - g))
                falls_checked += 1
            tgt = I if s == "J" else I_O
            for k, (c, o) in ARMS.items():
                tgt[k][u] = f[c] / f[o] if f[o] != 0 else float("nan")
            if s == "J":
                own_fall[u] = f["own_u__mean"]
                rnd_over_own[u] = f["random_u__mean"] / f["own_u__mean"]
        S = lambda x: {(int(l), int(k)) for l, k in zip(z[f"set_{x}_layer"], z[f"set_{x}_neuron"])}
        so, sc = S("J_own_u"), S("J_cross_u")
        shared[u] = len(so & sc)
        shared_B[u] = len(so & sc & inB)
        cross_B[u] = int(z["set_J_cross_u_in_B"].sum())
        own_B[u] = int(z["set_J_own_u_in_B"].sum())
        assert cross_B[u] == len(sc & inB), (name, u, "in_B flag disagrees with high_background.json")
        cross_is_other_own[u] = sc == S("O_own_u")
    out = {"n_pairs": len(ter), "falls_checked": falls_checked, "max_abs_dev_from_metrics": max_dev, "npz_tercile_mismatch": npz_ter_mismatch,
           "layers": sorted(set(layer.values())), "pairs_by_tercile": [sum(t == x for t in ter.values()) for x in (0, 1, 2)]}
    out["N"] = {k: {**tercile_stat(I[k], ter), "plain": plain(I[k])} for k in ARMS}
    out["N_side_O_mean__u"] = tercile_stat(I_O["mean__u"], ter)["wq"]
    both = {u: 0.5 * (I["mean__u"][u] + I_O["mean__u"][u]) for u in ter}
    out["N_both_sides_mean__u"] = tercile_stat(both, ter)["wq"]
    out["own_u_fall_median"] = float(np.median(list(own_fall.values())))
    out["random_over_own_median"] = float(np.median(list(rnd_over_own.values())))
    cb = np.array([cross_B[u] for u in sorted(ter)])
    out["cross_u_B_members"] = {"median": float(np.median(cb)), "mean": float(cb.mean()), "share_pairs_with_any": float(np.mean(cb > 0)),
                                "by_tercile_median": [float(np.median([cross_B[u] for u in ter if ter[u] == t])) for t in (0, 1, 2)]}
    sh = np.array([shared[u] for u in sorted(ter)])
    shB = np.array([shared_B[u] for u in sorted(ter)])
    out["own_cross_shared_members"] = {"median": float(np.median(sh)), "mean": float(sh.mean()), "share_pairs_with_any": float(np.mean(sh > 0)),
                                       "shared_in_B_mean": float(shB.mean()), "share_pairs_with_shared_B": float(np.mean(shB > 0))}
    out["cross_u_J_equals_own_u_O"] = int(sum(cross_is_other_own.values()))
    out["n_B_t"] = len(inB)
    out["_I"] = {k: I[k] for k in ("mean__u", "mean__e")}
    out["_ter"] = ter
    out["_layer"] = layer
    return out


def main():
    res = {}
    for name, b in BANKS.items():
        r = read_bank(name, b)
        res[name] = r
    o2 = res["o2_e6b"]
    I, ter, layer = o2.pop("_I"), o2.pop("_ter"), o2.pop("_layer")
    # sensitivity of the headline on OLMo-2: leave one tercile out; per-pair list
    Iu = I["mean__u"]
    loo = {}
    for drop in (0, 1, 2):
        keep = [t for t in (0, 1, 2) if t != drop]
        loo[f"without_tercile_{drop}"] = float(np.mean([wq_median([Iu[u] for u in Iu if ter[u] == t]) for t in keep]))
    o2["leave_one_tercile_out_wq"] = loo
    o2["per_pair"] = [{"unit": u, "layer": layer[u], "tercile": ter[u], "I_mean_u": Iu[u], "I_mean_e": I["mean__e"][u]} for u in sorted(Iu, key=lambda x: (ter[x], Iu[x]))]
    # correlation of the unexcluded-minus-excluded gap with the cross set's B_t members, OLMo-2
    for name in res:
        for k in ("_I", "_ter", "_layer"):
            res[name].pop(k, None)
    # verdict comparison
    v = json.loads((R / "e6/verdict_e6b.json").read_text())
    res["verdict_e6b_reading"] = v["reading"]["N_O2"]
    res["verdict_e6b_A1"] = {k: {x: v["reported"]["A1"][k][x] for x in ("value", "lo", "hi", "p95")} for k in ARMS}
    json.dump(res, open(sys.argv[1], "w"), indent=1)
    for name, r in res.items():
        if not name.startswith(("o2", "o7", "g4", "q4b")):
            continue
        print(f"===== {name}: n {r['n_pairs']} by tercile {r['pairs_by_tercile']} layers {r['layers'][0]}..{r['layers'][-1]} ({len(r['layers'])}); falls checked {r['falls_checked']}, max dev {r['max_abs_dev_from_metrics']:.2e}; npz tercile mismatches {r['npz_tercile_mismatch']}")
        for k, d in r["N"].items():
            print(f"  {k:8s} wq {d['wq']['value']:.4f} [{d['wq']['lo']:.4f}, {d['wq']['hi']:.4f}]  np {d['np']['value']:.4f} [{d['np']['lo']:.4f}, {d['np']['hi']:.4f}]  "
                  f"plain {d['plain']['value']:.4f} [{d['plain']['lo']:.4f}, {d['plain']['hi']:.4f}]  p95w {d['p95_weighted_wq']:.3f}  >0.10 {d['plain']['share_above_0.10']:.3f}  "
                  f"terciles wq {[round(d['by_tercile'][t]['wq_median'], 4) for t in (0, 1, 2)]}")
        print(f"  side O mean__u {r['N_side_O_mean__u']['value']:.4f} [{r['N_side_O_mean__u']['lo']:.4f}, {r['N_side_O_mean__u']['hi']:.4f}]; both sides {r['N_both_sides_mean__u']['value']:.4f}")
        print(f"  own_u fall median {r['own_u_fall_median']:.3f}; random/own median {r['random_over_own_median']:.4f}; |B_t| {r['n_B_t']}")
        print(f"  cross_u B_t members {r['cross_u_B_members']}; own/cross shared {r['own_cross_shared_members']}; cross_u(J)==own_u(O) in {r['cross_u_J_equals_own_u_O']} pairs")
    print("o2 leave-one-tercile-out (wq):", res["o2_e6b"]["leave_one_tercile_out_wq"])
    print("verdict reading:", res["verdict_e6b_reading"])


if __name__ == "__main__":
    main()
