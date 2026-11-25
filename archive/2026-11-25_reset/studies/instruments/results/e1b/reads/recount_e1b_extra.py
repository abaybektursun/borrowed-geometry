"""Reader's extra checks for E1b (own code; imports only recount_e1b.py beside this file). Writes recount_e1b_extra.json.

  per tercile: G(mean) = lower median of I(mean, u) - lower median of I(mean, e), bootstrap within the tercile (2,000 draws, seeds 0 and 1);
  per tercile: the members-alone fall under mean and zero (median over pairs with a member, bootstrap over those pairs);
  pairs whose side-J u and e sets are identical (cross and own), per model;
  the weighted p95's knife-edge: whether the inverted-CDF quantile changes when the 0.95 target is moved by 1e-12 (float ties).
"""
import importlib.util
import json
import pathlib

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("rc", HERE / "recount_e1b.py")
rc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rc)


def ci_boot(x, stat, seed):
    rng = np.random.default_rng(seed)
    d = [stat(x[rng.integers(0, len(x), len(x))]) for _ in range(rc.NB)]
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def main():
    out = {}
    for mk in ("g4", "q4b", "o7"):
        P = rc.load(mk)
        units = sorted(P)
        tt = np.array([P[u]["ter"] for u in units])
        Iu = np.array([rc.I_of(P, "mean", "u")[u] for u in units])
        Ie = np.array([rc.I_of(P, "mean", "e")[u] for u in units])
        r = {"G_mean_by_tercile": {}, "members_by_tercile": {}, "identical_sets": 0, "p95_knife_edge": {}}
        for t in np.unique(tt):
            m = tt == t
            pu, pe = Iu[m], Ie[m]
            g = rc.lower_median(pu) - rc.lower_median(pe)
            cis = {}
            for seed in (0, 1):
                rng = np.random.default_rng(seed)
                d = []
                for _ in range(rc.NB):
                    ix = rng.integers(0, m.sum(), m.sum())
                    d.append(rc.lower_median(pu[ix]) - rc.lower_median(pe[ix]))
                cis[f"ci_seed{seed}"] = [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
            r["G_mean_by_tercile"][int(t)] = {"value": g, **cis, "n": int(m.sum()), "pole_layers": sorted({P[u]["layer"] for u, k in zip(units, m) if k})}
            for v in ("mean", "zero"):
                x = np.array([P[u]["J"][("members", v)] for u, k in zip(units, m) if k and ("members", v) in P[u]["J"]])
                if len(x):
                    r["members_by_tercile"][f"{int(t)}_{v}"] = {"median": float(np.median(x)), "ci_seed0": ci_boot(x, np.median, 0), "n": len(x)}
        for u in units:
            z = P[u]["z"]
            same = all(np.array_equal(np.stack([z[f"set_J_{x}_u_layer"], z[f"set_J_{x}_u_neuron"]]), np.stack([z[f"set_J_{x}_e_layer"], z[f"set_J_{x}_e_neuron"]]))
                       for x in ("own", "cross"))
            r["identical_sets"] += int(same)
        w = np.array([1 / (3 * (tt == t).sum()) for t in tt])
        for v in ("mean", "zero", "median", "res_mean"):
            for e in ("u", "e"):
                I = np.array([rc.I_of(P, v, e)[u] for u in units])
                o = np.argsort(I, kind="stable")
                c = np.cumsum(w[o])
                a, b = I[o][np.searchsorted(c, 0.95 * c[-1])], I[o][np.searchsorted(c, 0.95 * c[-1] - 1e-12)]
                r["p95_knife_edge"][f"{v}_{e}"] = {"float_rule": float(a), "exact_rule": float(b), "differs": bool(a != b)}
        out[mk] = r
    (HERE / "recount_e1b_extra.json").write_text(json.dumps(out, indent=1))
    for mk, r in out.items():
        print(mk, "identical u/e side-J sets:", r["identical_sets"])
        for t, g in r["G_mean_by_tercile"].items():
            print("  G(mean) tercile", t, round(g["value"], 4), [round(x, 4) for x in g["ci_seed0"]], [round(x, 4) for x in g["ci_seed1"]])
        for k, g in r["members_by_tercile"].items():
            print("  members", k, round(g["median"], 4), [round(x, 4) for x in g["ci_seed0"]], g["n"])
        print("  p95 knife edges:", {k: (round(x["float_rule"], 4), round(x["exact_rule"], 4)) for k, x in r["p95_knife_edge"].items() if x["differs"]})


if __name__ == "__main__":
    main()
