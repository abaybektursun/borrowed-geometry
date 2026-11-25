"""Different-model read of SPEC9, follow-ups to read_null.py: the exploratory same-pole check split by set and under two seeds; which neurons make up
the J-O* intersections, the J-third-cluster intersections and the J-swap intersections (|ā| rank, recurrence across sets); the across-pole overlap
of single swap sets. Reads read_null.json's rows; NumPy only.

    python3 studies/reuse/results/sameweights/read/read_extra.py      (writes read_extra.json next to this file)
"""
import collections
import itertools
import json
import pathlib

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[4]
REUSE = REPO / "studies/reuse"
BANK = REUSE / "results/sameweights/1/t15"
M, NB = 50, 2000
SW = ("swap_1", "swap_2", "swap_3")


def boot(rows, f, seed):
    g = collections.defaultdict(list)
    for r in rows:
        g[r["neuron"]].append(r)
    ks = sorted(g)
    rng = np.random.default_rng(seed)
    v = np.array([f([r for i in rng.integers(0, len(ks), len(ks)) for r in g[ks[i]]]) for _ in range(NB)])
    return {"value": f(rows), "lo": float(np.percentile(v, 2.5)), "hi": float(np.percentile(v, 97.5)), "n": len(rows), "n_neurons": len(ks)}


med = lambda k: (lambda rs: float(np.median([r[k] for r in rs])))


def main():
    items = json.loads((REUSE / "inputs/birth_items.json").read_text())
    cases = items["primary"] + items["fresh"]
    by = {c["job"]: c for c in cases}
    Z = {c["job"]: np.load(BANK / "sets" / f"{c['pole']}__c{c['c']}.npz") for c in cases}
    D = {j: {x: [(int(l), int(n)) for l, n in zip(z[f"D_layer_{x}"], z[f"D_neuron_{x}"])] for x in ("J", "O") + SW} for j, z in Z.items()}
    E = json.loads((HERE / "read_null.json").read_text())["exploratory_same_pole_third_clusters"]["rows"]
    out = {}

    # the exploratory check by set, seeds 0 and 2
    for s in ("primary", "fresh", "both"):
        rs = [r for r in E if s == "both" or r["set"] == s]
        out[f"third_{s}"] = {f"seed{sd}": {"s_O": boot(rs, med("s_O"), sd), "s_third": boot(rs, med("s_third"), sd), "d_third": boot(rs, med("d_third"), sd)} for sd in (0, 2)}
        out[f"third_{s}"]["n"] = len(rs)
        out[f"third_{s}"]["share_d_third_le_0"] = float(np.mean([r["d_third"] <= 0 for r in rs]))
    # one example each way
    E.sort(key=lambda r: r["d_third"])
    out["third_examples"] = {"most_negative": E[0], "most_positive": E[-1]}

    # what the intersections are made of
    ab = np.load(BANK / "abar.npz")["abar"].astype(np.float64)
    order = np.argsort(-np.abs(ab).ravel(), kind="stable")
    rp = np.empty(ab.size)
    rp[order] = np.arange(ab.size) / ab.size
    rp = rp.reshape(ab.shape)
    freq = collections.Counter()
    for j in D:
        for x in ("J", "O") + SW:
            freq.update(D[j][x])
    nsets = 5 * len(D)
    comp = collections.defaultdict(list)
    erow = {r["job"]: r for r in E}
    for j in D:
        inter = {"J&O": set(D[j]["J"]) & set(D[j]["O"]), "J&swap": set().union(*[set(D[j]["J"]) & set(D[j][x]) for x in SW])}
        if j in erow:
            th = set()
            for bj, x, cl, same, s in erow[j]["third"]:
                th |= set(D[j]["J"]) & set(D[bj][x])
            inter["J&third"] = th
        for k, v in inter.items():
            for p in v:
                comp[k + ":abar_rankpct"].append(rp[p])
                comp[k + ":freq_share"].append(freq[p] / nsets)
            comp[k + ":n_members"].append(len(v))
    for p in set(itertools.chain.from_iterable(D[j]["J"] for j in D)):
        comp["all_DJ_members:abar_rankpct"].append(rp[p])
        comp["all_DJ_members:freq_share"].append(freq[p] / nsets)
    out["intersection_composition"] = {}
    for k, v in sorted(comp.items()):
        v = np.asarray(v, float)
        if k.endswith("n_members"):
            out["intersection_composition"][k] = {"total": int(v.sum()), "median": float(np.median(v))}
        elif k.endswith("abar_rankpct"):
            out["intersection_composition"][k] = {"median": float(np.median(v)), "share_<0.05": float(np.mean(v < 0.05)), "share_<0.02": float(np.mean(v < 0.02))}
        else:
            out["intersection_composition"][k] = {"median": float(np.median(v)), "share_>=0.05": float(np.mean(v >= 0.05))}

    # across poles at the same layer, single sets: J vs J and swap_1 vs swap_1
    xp = {"J": [], "swap_1": []}
    lg = collections.defaultdict(list)
    for c in cases:
        lg[c["layer"]].append(c)
    for cs in lg.values():
        for a, b in itertools.combinations(cs, 2):
            if a["pole"][:-1] == b["pole"][:-1]:
                continue
            for x in xp:
                xp[x].append(len(set(D[a["job"]][x]) & set(D[b["job"]][x])) / M)
    out["across_poles_same_layer_single_sets"] = {x: {"n_pairs": len(v), "mean": float(np.mean(v)), "share>0": float(np.mean(np.array(v) > 0))} for x, v in xp.items()}

    (HERE / "read_extra.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: v for k, v in out.items() if k != "third_examples"}, indent=1, default=float))
    for k, r in out["third_examples"].items():
        print(k, r["job"], "s_O", r["s_O"], "s_third", round(r["s_third"], 3), r["third"], "s_swap", round(r["s_swap"], 3))


if __name__ == "__main__":
    main()
