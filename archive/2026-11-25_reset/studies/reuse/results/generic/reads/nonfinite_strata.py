"""Task B, continued: the NaN share of held files stratified by the set's largest within-layer |ā| ratio and by the number of held layers; the
held layers above the largest-ratio member; the per-case clean-RMS proxy at the marked token (prebirth s_mean = mean over the 12 J contexts of
1/rms of post_feedforward_layernorm's input) at the set's layers. Reads nonfinite_read.json (run nonfinite_read.py first).

    python3 studies/reuse/results/generic/read/nonfinite_strata.py
"""
import json
import pathlib

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[4]
T15 = REPO / "studies/reuse/results/generic/1/generic/t15"


def main():
    rows = json.loads((HERE / "nonfinite_read.json").read_text())
    held = [r for r in rows if r["scale"] == "held" and r["set_n"] > 0]
    abar = np.abs(np.load(T15 / "abar.npz")["abar"].astype(np.float64))
    med = np.median(abar, axis=1)
    rb = [0, 50, 100, 200, 400, 1e9]
    hb = [0, 4, 8, 12, 16, 40]
    print("NaN share of held files with a non-empty set: rows = largest within-layer |ā| ratio bin, columns = number of held layers bin")
    print("ratio \\ n_held", ["%d-%d" % (hb[i], hb[i + 1] - 1) for i in range(len(hb) - 1)])
    grid = {}
    for i in range(len(rb) - 1):
        line = []
        for j in range(len(hb) - 1):
            g = [r for r in held if rb[i] <= r["set_max_ratio"] < rb[i + 1] and hb[j] <= r["n_held"] < hb[j + 1]]
            line.append(f"{sum(r['a_nan'] > 0 for r in g)}/{len(g)}")
            grid[f"{rb[i]}-{rb[i+1]}|{hb[j]}-{hb[j+1]}"] = [sum(r['a_nan'] > 0 for r in g), len(g)]
        print(f"  {rb[i]:>5}-{rb[i+1]:<6}", line)
    # held layers above the largest-ratio member
    for r in held:
        z = np.load(T15 / "falls" / r["file"])
        sl, sn = z["set_layer"].astype(int), z["set_neuron"].astype(int)
        q = abar[sl, sn] / med[sl]
        lm = int(sl[np.argmax(q)])
        r["layer_of_max"] = lm
        r["held_above_max"] = sum(l > lm for l in r["held_layers"])
        r["n_over100"] = int((q > 100).sum())
    print("\nNaN share by the number of members with ratio > 100 (held files, non-empty set):")
    for lo, hi in ((0, 1), (1, 2), (2, 3), (3, 5), (5, 100)):
        g = [r for r in held if lo <= r["n_over100"] < hi]
        print(f"  {lo}-{hi - 1}: {sum(r['a_nan'] > 0 for r in g)}/{len(g)}")
    print("\nAmong files whose largest ratio is >= 200: NaN share by held layers above the largest-ratio member's layer")
    for lo, hi in ((0, 1), (1, 3), (3, 6), (6, 10), (10, 40)):
        g = [r for r in held if r["set_max_ratio"] >= 200 and lo <= r["held_above_max"] < hi]
        print(f"  {lo}-{hi - 1}: {sum(r['a_nan'] > 0 for r in g)}/{len(g)}")
    # same pair, same layers: none vs pl1 sets
    print("\nPairs at layers 15 and 26: held layers of the unexcluded own set against the per-layer-1% own set (median), and NaN files")
    for L in (15, 26):
        a = [r for r in held if r["kind"] == "pair" and r["L"] == L and r["excl"] == "none" and r["arm"] in ("own", "cross")]
        b = [r for r in held if r["kind"] == "pair" and r["L"] == L and r["excl"] == "pl1" and r["arm"] in ("own", "cross")]
        print(f"  L{L}: none n_held median {np.median([r['n_held'] for r in a])}, NaN {sum(r['a_nan'] > 0 for r in a)}/{len(a)}, max ratio median "
              f"{np.median([r['set_max_ratio'] for r in a]):.0f} | pl1 n_held median {np.median([r['n_held'] for r in b])}, NaN {sum(r['a_nan'] > 0 for r in b)}/{len(b)}, "
              f"max ratio median {np.median([r['set_max_ratio'] for r in b]):.0f}")
    # the single and members arms: one or a few layers, largest-|ā| members
    for arm in ("single", "members"):
        g = [r for r in held if r["arm"] == arm]
        print(f"{arm}: n {len(g)}, NaN {sum(r['a_nan'] > 0 for r in g)}, median max ratio {np.median([r['set_max_ratio'] for r in g]):.0f}, median n_held {np.median([r['n_held'] for r in g])}")
    # s_mean proxy for case arms
    items = json.loads((REPO / "studies/reuse/inputs/birth_items.json").read_text())
    smax_all = []
    case_rows = []
    for j in items["primary"]:
        key = f"{j['pole']}__c{j['c']}"
        s = np.load(T15 / "prebirth" / f"{key}__J.npz")["s_mean"].astype(np.float64)
        smax_all.append(float(s.max()))
        for arm in ("own", "cross", "random", "foreign"):
            r = next(x for x in held if x["file"] == f"{key}__{arm}__g1__held.npz")
            case_rows.append({"nan": r["a_nan"] > 0, "s_max_set": float(max(s[l] for l in r["held_layers"])), "s_max_layer": int(np.argmax(s)),
                              "ratio": r["set_max_ratio"], "n_held": r["n_held"], "L": j["layer"]})
    print(f"\nprebirth s_mean (1/rms at the marked token, mean over J contexts): max over all cases and layers {max(smax_all):.1f}; "
          f"1/sqrt(eps) would be about 1000 at eps 1e-6")
    a = [r["s_max_set"] for r in case_rows if r["nan"]]
    b = [r["s_max_set"] for r in case_rows if not r["nan"]]
    print(f"case held files: NaN n {len(a)}, median max s over held layers {np.median(a):.1f}; finite n {len(b)}, {np.median(b):.1f}")
    # within cases with L >= 11 only (where NaN occurs)
    a = [r["s_max_set"] for r in case_rows if r["nan"] and r["L"] >= 11]
    b = [r["s_max_set"] for r in case_rows if not r["nan"] and r["L"] >= 11]
    print(f"  poles L >= 11: NaN median {np.median(a):.1f} (n {len(a)}), finite median {np.median(b):.1f} (n {len(b)})")
    (HERE / "nonfinite_strata.json").write_text(json.dumps({"grid_ratio_by_nheld": grid, "s_mean_max_all": max(smax_all)}, indent=1))


if __name__ == "__main__":
    main()
