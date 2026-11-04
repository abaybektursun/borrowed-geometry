"""Independent recount of INSTRUMENTS E1b (reader 2026-11-03). Own code; no import from the study's scripts.
Reads the npz banks of the main worktree read-only; writes recount_e1b.json beside this file.

    <harvest venv python> recount_e1b.py

Per model (g4, q4b) and, for comparison, Olmo-3 E1 at T_15 (o7), side J of the 56 pairs:
  job fall = mean over contexts with a_P > 0 of (b - a) / b; resample = mean (and median) of the four draws' job falls; I = cross / own.
  N_ter(v, e): mean over terciles of the lower median within the tercile (the verdict's construction); p95: pooled quantile with weight 1/(3 n_t).
  N_plain(v, e): np.median over the 56 pairs; p95 np.percentile 95.
  intervals: bootstrap 2,000 draws, seed 0 and seed 1 (within tercile for N_ter, over pairs for N_plain); G and D1 paired on the same draws.
"""
import json
import pathlib

import numpy as np

MAIN = pathlib.Path("/Users/abaybektursun/projects/interp_research/studies/instruments/results")
HERE = pathlib.Path(__file__).resolve().parent
ITEMS = HERE.parents[2] / "inputs" / "e1b_items.json"
BANK = {"g4": MAIN / "e1b/1/g4", "q4b": MAIN / "e1b/1/q4b", "o7": MAIN / "e1/1/t15"}
PAIRS = {"g4": BANK["g4"] / "e1b/g4/pairs", "q4b": BANK["q4b"] / "e1b/q4b/pairs", "o7": BANK["o7"] / "e1/pairs"}
VALS = ("mean", "zero", "median", "res_mean", "res_median")
DRAWS = ("res0", "res1", "res2", "res3")
NB = 2000


def fall(b, a):
    p = b > 0
    return float(((b[p] - a[p]) / b[p]).mean()) if p.any() else np.nan


def side(z, s):
    names = [str(x) for x in z[f"{s}_arms"]]
    b = z[f"{s}_a_before"].astype(np.float64)
    A = z[f"{s}_a_after"].astype(np.float64)
    f = {n: fall(b, A[i]) for i, n in enumerate(names)}
    out = {}
    for x in {n.split("__")[0] for n in names if "__" in n}:
        for v in ("mean", "zero", "median"):
            if f"{x}__{v}" in f:
                out[(x, v)] = f[f"{x}__{v}"]
        if f"{x}__res0" in f:
            d = [f[f"{x}__{r}"] for r in DRAWS]
            out[(x, "res_mean")], out[(x, "res_median")] = float(np.mean(d)), float(np.median(d))
    return out, f


def lower_median(x):
    x = np.sort(np.asarray(x, float))
    return float(x[int(np.ceil(len(x) / 2)) - 1])


def wquant(vals, w, q):
    o = np.argsort(vals, kind="stable")
    c = np.cumsum(w[o])
    return float(vals[o][np.searchsorted(c, q * c[-1] - 1e-12)])


def load(mk):
    P = {}
    for f in sorted(PAIRS[mk].glob("*.npz")):
        z = np.load(f)
        fJ, rawJ = side(z, "J")
        fO, _ = side(z, "O")
        P[str(z["unit"])] = {"z": z, "ter": int(z["tercile"]), "layer": int(z["layer"]), "J": fJ, "O": fO, "rawJ": rawJ}
    return P


def I_of(P, v, e, s="J"):
    return {u: (p[s][(f"cross_{e}", v)] / p[s][(f"own_{e}", v)]) for u, p in P.items()}


def boot_idx(units, ter, seed, within):
    rng = np.random.default_rng(seed)
    if not within:
        return [rng.integers(0, len(units), len(units)) for _ in range(NB)]
    by = {t: np.array([i for i, u in enumerate(units) if ter[u] == t]) for t in sorted(set(ter.values()))}
    return [np.concatenate([by[t][rng.integers(0, len(by[t]), len(by[t]))] for t in by]) for _ in range(NB)]


def n_ter(x, tt):
    return float(np.mean([lower_median(x[tt == t]) for t in np.unique(tt)]))


def p95_ter(x, tt):
    w = np.array([1 / (len(np.unique(tt)) * (tt == t).sum()) for t in tt])
    return wquant(x, w, 0.95)


def ci(d):
    d = np.asarray(d)
    d = d[np.isfinite(d)]
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def nulls(P, seeds=(0, 1)):
    units = sorted(P)
    ter = {u: P[u]["ter"] for u in units}
    tt = np.array([ter[u] for u in units])
    I = {(v, e): np.array([I_of(P, v, e)[u] for u in units]) for v in VALS for e in ("u", "e")}
    assert all(np.isfinite(x).all() for x in I.values())
    out = {"n": len(units), "terciles": {int(t): int((tt == t).sum()) for t in np.unique(tt)}, "ter": {}, "plain": {}}
    for kind, within in (("ter", True), ("plain", False)):
        stat = (lambda x, t: n_ter(x, t)) if kind == "ter" else (lambda x, t: float(np.median(x)))
        p95 = (lambda x, t: p95_ter(x, t)) if kind == "ter" else (lambda x, t: float(np.percentile(x, 95)))
        res = {}
        for v in VALS:
            for e in ("u", "e"):
                res[f"N_{v}_{e}"] = {"value": stat(I[(v, e)], tt), "p95": p95(I[(v, e)], tt)}
            res[f"G_{v}"] = {"value": res[f"N_{v}_u"]["value"] - res[f"N_{v}_e"]["value"]}
        for v in ("res_mean", "zero", "median", "res_median"):
            res[f"D1_{v}"] = {"value": res["G_mean"]["value"] - res[f"G_{v}"]["value"]}
        for seed in seeds:
            idx = boot_idx(units, ter, seed, within)
            dr = {k: np.array([stat(I[k][ix], tt[ix]) for ix in idx]) for k in I}
            p95d = {k: np.array([p95(I[k][ix], tt[ix]) for ix in idx]) for k in I if k[0] in ("mean", "zero", "res_mean")}
            for v in VALS:
                for e in ("u", "e"):
                    res[f"N_{v}_{e}"][f"ci_seed{seed}"] = ci(dr[(v, e)])
                    if (v, e) in p95d:
                        res[f"N_{v}_{e}"][f"p95_ci_seed{seed}"] = ci(p95d[(v, e)])
                res[f"G_{v}"][f"ci_seed{seed}"] = ci(dr[(v, "u")] - dr[(v, "e")])
            gm = dr[("mean", "u")] - dr[("mean", "e")]
            for v in ("res_mean", "zero", "median", "res_median"):
                res[f"D1_{v}"][f"ci_seed{seed}"] = ci(gm - (dr[(v, "u")] - dr[(v, "e")]))
        out[kind] = res
    gmv = out["ter"]["G_mean"]["value"]
    d1 = out["ter"]["D1_res_mean"]
    out["R5"] = {"G_mean": gmv, "floor": 0.03, "line": 0.5 * gmv, "D1": d1,
                 "reading": "no term to remove" if gmv < 0.03 else ("holds" if d1["ci_seed0"][0] > 0.5 * gmv else ("refuted" if d1["ci_seed0"][1] < 0.5 * gmv else "not separated"))}
    out["by_tercile"] = {f"{v}_{e}": {int(t): lower_median(I[(v, e)][tt == t]) for t in np.unique(tt)} for v in ("mean", "zero") for e in ("u", "e")}
    return out


def abs_falls(P):
    """Side J: medians over pairs (and per tercile) of the own, cross, random and members-alone falls, in units of a_P (the job fall)."""
    units = sorted(P)
    tt = np.array([P[u]["ter"] for u in units])
    out = {}
    for x in ("own_u", "own_e", "cross_u", "cross_e", "random_u", "members"):
        for v in ("mean", "zero", "res_mean"):
            a = np.array([P[u]["J"].get((x, v), np.nan) for u in units])
            ok = np.isfinite(a)
            if not ok.any():
                continue
            out[f"{x}__{v}"] = {"median": float(np.median(a[ok])), "n": int(ok.sum()),
                                "by_tercile": {int(t): float(np.median(a[ok & (tt == t)])) if (ok & (tt == t)).any() else None for t in np.unique(tt)},
                                "abs_p90": float(np.percentile(np.abs(a[ok]), 90))}
    # the cross fall's dependence on the members: cross_u - cross_e per pair
    d = {v: np.array([P[u]["J"][("cross_u", v)] - P[u]["J"][("cross_e", v)] for u in units]) for v in ("mean", "zero")}
    out["cross_u_minus_cross_e"] = {v: {"median": float(np.median(d[v])), "p10": float(np.percentile(d[v], 10)), "p90": float(np.percentile(d[v], 90))} for v in d}
    return out


def members_report(P, Bset):
    """verdict_e1b's definition, own code: B_t members in the unexcluded own sets of both sides; share of set members; share of each set's summed A."""
    seen, nm, na, sh = set(), 0, 0, []
    for p in P.values():
        z = p["z"]
        U = {(int(l), int(k)): i for i, (l, k) in enumerate(zip(z["U_layer"], z["U_neuron"]))}
        for s in ("J", "O"):
            S = [(int(l), int(k)) for l, k in zip(z[f"set_{s}_own_u_layer"], z[f"set_{s}_own_u_neuron"])]
            f = np.array([x in Bset for x in S])
            seen |= {x for x, g in zip(S, f) if g}
            nm += int(f.sum())
            na += len(S)
            c = [U[x] for x in S]
            A = (z[f"{s}_U_a"][:, c].astype(np.float64) * z[f"{s}_U_c"][:, c].astype(np.float64)).sum(0)
            sh.append(float(A[f].sum() / A.sum()))
    return {"n_distinct": len(seen), "share_of_members": nm / na, "n_set_members": na, "attr_share_median": float(np.median(sh)),
            "attr_share_p90": float(np.percentile(sh, 90)), "distinct": sorted(seen)}


def member_scale(P, abar, Bset):
    """|ā_k| over its layer's median |ā| for the B_t members in the pairs' side-J cross_u sets (the members the term would ride on)."""
    med = np.median(np.abs(abar), 1)
    mem = sorted({(int(l), int(k)) for p in P.values() for l, k in zip(p["z"]["set_J_members_layer"], p["z"]["set_J_members_neuron"])})
    r = np.array([abs(abar[l, k]) / med[l] for l, k in mem]) if mem else np.array([])
    q = lambda x: [float(np.percentile(x, s)) for s in (10, 50, 90)] if len(x) else None
    return {"n_distinct_in_J_cross_u": len(mem), "ratio_p10_50_90": q(r), "layers": np.bincount([l for l, _ in mem], minlength=abar.shape[0]).tolist() if mem else [],
            "abs_abar_p10_50_90": q(np.array([abs(abar[l, k]) for l, k in mem])), "global_median_abs_abar": float(np.median(np.abs(abar)))}


def upstream_B(P, Bset, n_up):
    per_layer = np.zeros(n_up, int)
    for l, _ in Bset:
        per_layer[l] += 1
    cum = np.concatenate([[0], np.cumsum(per_layer)])
    by_pair = {u: int(cum[min(p["layer"], n_up)]) for u, p in P.items()}
    with_member = {u: int(len(p["z"]["set_J_members_layer"]) > 0) for u, p in P.items()}
    return {"median_B_upstream_of_pole": float(np.median(list(by_pair.values()))), "pairs_with_J_cross_member": int(sum(with_member.values())),
            "pairs_with_zero_B_upstream": int(sum(v == 0 for v in by_pair.values())),
            "by_tercile_median_B_upstream": {int(t): float(np.median([by_pair[u] for u in P if P[u]["ter"] == t])) for t in sorted({p["ter"] for p in P.values()})},
            "pole_layers": sorted({p["layer"] for p in P.values()})}


def singles(mk):
    d = BANK[mk] / "e1b" / mk / "singles"
    own, rnd, oth = [], [], []
    for f in sorted(d.glob("*.npz")):
        z = np.load(f)
        names = [str(x) for x in z["J_arms"]]
        b, A = z["J_a_before"].astype(np.float64), z["J_a_after"].astype(np.float64)
        g = {n: fall(b, A[i]) for i, n in enumerate(names)}
        own.append(g["own_u__mean"]), rnd.append(g["random_u__mean"]), oth.append(g["other_own_u__mean"])
    return {"n": len(own), "own_u_median": float(np.nanmedian(own)), "random_u_median": float(np.nanmedian(rnd)), "other_own_u_median": float(np.nanmedian(oth)),
            "own_u_min": float(np.nanmin(own)), "n_own_under_0.3": int(np.sum(np.array(own) < 0.3))}


def hb_gate(abar):
    x = np.abs(abar.astype(np.float64))
    k = int(round(0.01 * x.shape[1]))
    r = -np.sort(-x, 1)[:, k - 1] / np.median(x, 1)
    return {"share_layers_ratio_ge_10": float(np.mean(r >= 10)), "ratio_median": float(np.median(r)), "ratio_by_layer": [round(float(v), 2) for v in r]}


def main():
    items = json.loads(ITEMS.read_text())
    out = {"items": str(ITEMS), "models": {}}
    for mk in ("g4", "q4b", "o7"):
        P = load(mk)
        if mk != "o7":
            ter_items = {p["unit"]: p["tercile"] for p in items["models"][mk]["planted"]}
            assert ter_items == {u: p["ter"] for u, p in P.items()}, "npz terciles differ from the items'"
        hb = json.loads((BANK[mk] / "high_background.json").read_text())
        Bset = {(int(m[0]), int(m[1])) for m in hb["members"]} if isinstance(hb["members"], list) else None
        abar_file = BANK[mk] / ("abar.npz" if mk == "o7" else "values.npz")
        abar = np.load(abar_file)["abar"].astype(np.float64)
        if Bset is None:  # E1's high_background.json holds a count; rebuild B_t as the global top 1% of |ā| over the n_up layers
            n_up = hb["n_up"]
            flat = np.abs(abar[:n_up]).ravel()
            top = np.argsort(-flat, kind="stable")[: hb["count"]]
            Bset = {(int(i // abar.shape[1]), int(i % abar.shape[1])) for i in top}
            assert min(abs(abar[l, k]) for l, k in Bset) >= hb["cut"] - 1e-6
        n_up = hb["n_up"]
        r = {"nulls": nulls(P), "abs_falls_J": abs_falls(P), "members_report": members_report(P, Bset), "member_scale": member_scale(P, abar[:n_up], Bset),
             "upstream_B": upstream_B(P, Bset, n_up), "hb_gate": hb_gate(abar[:n_up]), "B_count": len(Bset)}
        mr = r["members_report"]
        mr["distinct"] = len(mr["distinct"])
        if mk != "o7":
            r["singles"] = singles(mk)
        # Olmo's B_t members of layers 27 to 30, in units of their layer's median |ā| (the comparison the task names)
        if mk == "o7":
            med = np.median(np.abs(abar[:n_up]), 1)
            rr = np.array([abs(abar[l, k]) / med[l] for l, k in Bset if 27 <= l <= 30])
            r["B_layers_27_30_ratio_p10_50_90"] = [float(np.percentile(rr, s)) for s in (10, 50, 90)]
        out["models"][mk] = r
    (HERE / "recount_e1b.json").write_text(json.dumps(out, indent=1))
    for mk, r in out["models"].items():
        t = r["nulls"]["ter"]
        print(mk, "N_mean u/e", round(t["N_mean_u"]["value"], 4), round(t["N_mean_e"]["value"], 4), "G", round(t["G_mean"]["value"], 4),
              t["G_mean"]["ci_seed0"], t["G_mean"]["ci_seed1"], "R5", r["nulls"]["R5"]["reading"])


if __name__ == "__main__":
    main()
