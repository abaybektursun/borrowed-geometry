"""Task D (Result 41): how many members of the unexcluded pair sets each cut removes, how many candidates each cut removes from a pair's upstream
pool (layers below the pair's layer), whether the 55 B_t members of the unexcluded pair sets are all inside the per-layer 1% cut, and the pairs'
own and cross job falls under each exclusion (free). Reads recount_read.json.

    python3 studies/reuse/results/generic/read/cut_compare.py
"""
import json
import pathlib

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[4]
T15 = REPO / "studies/reuse/results/generic/1/generic/t15"


def main():
    abar = np.abs(np.load(T15 / "abar.npz")["abar"].astype(np.float64))
    n_up, W = abar.shape
    hb = json.loads((T15 / "high_background.json").read_text())
    g1 = np.zeros((n_up, W), bool)
    for l, k, _ in hb["members"]:
        g1[int(l), int(k)] = True
    flat = np.argsort(-abar.ravel(), kind="stable")
    g3 = np.zeros(n_up * W, bool)
    g3[flat[: int(round(0.03 * n_up * W))]] = True
    g3 = g3.reshape(n_up, W)
    pl1 = np.zeros((n_up, W), bool)
    for l in range(n_up):
        pl1[l, np.argsort(-abar[l], kind="stable")[: int(round(0.01 * W))]] = True
    items = json.loads((REPO / "studies/reuse/inputs/birth_items.json").read_text())
    rows = {}
    bmem = set()
    for p in items["planted"]:
        u, L = p["unit"], p["layer"]
        r = {"L": L}
        for arm in ("own", "cross"):
            z = np.load(T15 / "falls" / f"{u}__planted__{arm}__none__free.npz")
            S = list(zip(z["set_layer"].astype(int), z["set_neuron"].astype(int)))
            for name, m in (("g1", g1), ("g3", g3), ("pl1", pl1)):
                r[f"{arm}_in_{name}"] = sum(bool(m[l, k]) for l, k in S)
            bmem |= {(l, k) for l, k in S if g1[l, k]}
        for name, m in (("g1", g1), ("g3", g3), ("pl1", pl1)):
            r[f"pool_{name}"] = int(m[:L].sum())
        rows[u] = r
    print(f"distinct B_t members in the unexcluded pair sets: {len(bmem)}; of them inside the per-layer 1% cut: {sum(pl1[l, k] for l, k in bmem)}; inside the 3% cut: {sum(g3[l, k] for l, k in bmem)}")
    for L in (5, 15, 26):
        rr = [r for r in rows.values() if r["L"] == L]
        print(f"layer {L} pairs ({len(rr)}): candidates removed from the upstream pool g1 {rr[0]['pool_g1']}, g3 {rr[0]['pool_g3']}, pl1 {rr[0]['pool_pl1']} "
              f"(pool {L * W}); members of the unexcluded own set inside each cut, median: g1 {np.median([r['own_in_g1'] for r in rr])}, "
              f"g3 {np.median([r['own_in_g3'] for r in rr])}, pl1 {np.median([r['own_in_pl1'] for r in rr])}; cross: g1 {np.median([r['cross_in_g1'] for r in rr])}, "
              f"g3 {np.median([r['cross_in_g3'] for r in rr])}, pl1 {np.median([r['cross_in_pl1'] for r in rr])}")
    tot = {f"{a}_in_{c}": sum(r[f"{a}_in_{c}"] for r in rows.values()) for a in ("own", "cross") for c in ("g1", "g3", "pl1")}
    print("members of the 56 unexcluded own and cross sets removed by each cut (of 2,800 each):", tot)
    rc = json.loads((HERE / "recount_read.json").read_text())["pairs"]
    for e in ("none", "g1", "g3", "pl1"):
        print(f"exclusion {e}: pair own fall (free) median {np.median([p[f'own_{e}_free'] for p in rc]):.3f}, cross {np.median([p[f'cross_{e}_free'] for p in rc]):.3f}")
    for L in (5, 15, 26):
        print(f"  layer {L}: own " + ", ".join(f"{e} {np.median([p[f'own_{e}_free'] for p in rc if p['layer'] == L]):.3f}" for e in ("none", "g1", "g3", "pl1"))
              + " | cross " + ", ".join(f"{e} {np.median([p[f'cross_{e}_free'] for p in rc if p['layer'] == L]):.3f}" for e in ("none", "g1", "g3", "pl1")))


if __name__ == "__main__":
    main()
