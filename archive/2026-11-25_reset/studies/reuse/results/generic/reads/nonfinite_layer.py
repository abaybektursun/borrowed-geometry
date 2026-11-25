"""Task B, last step: is the NaN share driven by the layer of the largest-ratio member (low layers have a small clean RMS at the marked token)
or by the run of held layers above it? Cross-tab over held files with a non-empty set whose largest within-layer |ā| ratio is >= 100; and the
case files by the clean-RMS proxy at the marked token (prebirth s_mean) at the largest-ratio member's layer.

    python3 studies/reuse/results/generic/read/nonfinite_layer.py
"""
import json
import pathlib

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[4]
T15 = REPO / "studies/reuse/results/generic/1/generic/t15"


def main():
    rows = [r for r in json.loads((HERE / "nonfinite_read.json").read_text()) if r["scale"] == "held" and r["set_n"] > 0]
    abar = np.abs(np.load(T15 / "abar.npz")["abar"].astype(np.float64))
    med = np.median(abar, axis=1)
    for r in rows:
        z = np.load(T15 / "falls" / r["file"])
        sl, sn = z["set_layer"].astype(int), z["set_neuron"].astype(int)
        q = abar[sl, sn] / med[sl]
        r["lmax"] = int(sl[np.argmax(q)])
        r["above"] = sum(l > r["lmax"] for l in r["held_layers"])
        r["gap"] = r["L"] - r["lmax"]
    sel = [r for r in rows if r["set_max_ratio"] >= 100]
    lb = [(0, 6), (6, 11), (11, 16), (16, 31)]
    ab = [(0, 3), (3, 6), (6, 10), (10, 40)]
    print("largest ratio >= 100: NaN/total; rows = layer of the largest-ratio member, columns = held layers above it")
    print("            ", [f"{a}-{b - 1}" for a, b in ab])
    for a, b in lb:
        print(f"  layer {a:>2}-{b - 1:<2}", [f"{sum(r['a_nan'] > 0 for r in sel if a <= r['lmax'] < b and c <= r['above'] < d)}/"
                                            f"{sum(1 for r in sel if a <= r['lmax'] < b and c <= r['above'] < d)}" for c, d in ab])
    print("same, columns = layers from that member to the pole (gap)")
    gb = [(0, 4), (4, 8), (8, 12), (12, 40)]
    for a, b in lb:
        print(f"  layer {a:>2}-{b - 1:<2}", [f"{sum(r['a_nan'] > 0 for r in sel if a <= r['lmax'] < b and c <= r['gap'] < d)}/"
                                            f"{sum(1 for r in sel if a <= r['lmax'] < b and c <= r['gap'] < d)}" for c, d in gb])
    items = json.loads((REPO / "studies/reuse/inputs/birth_items.json").read_text())
    cr = []
    for j in items["primary"]:
        key = f"{j['pole']}__c{j['c']}"
        s = np.load(T15 / "prebirth" / f"{key}__J.npz")["s_mean"].astype(np.float64)
        for r in rows:
            if r["file"].startswith(key + "__") and r["kind"] == "case":
                cr.append({**r, "s_at_lmax": float(s[r["lmax"]]), "s_max_held": float(max(s[l] for l in r["held_layers"]))})
    cr = [r for r in cr if r["L"] >= 11]
    print("case files, poles L >= 11: NaN share by the clean 1/rms at the marked token (prebirth s_mean, J contexts) at the largest-ratio member's layer")
    for a, b in ((0, 20), (20, 40), (40, 80), (80, 200), (200, 2000)):
        g = [r for r in cr if a <= r["s_at_lmax"] < b]
        print(f"  s {a}-{b}: {sum(r['a_nan'] > 0 for r in g)}/{len(g)}")
    print("  same by the largest s over all held layers")
    for a, b in ((0, 20), (20, 40), (40, 80), (80, 200), (200, 2000)):
        g = [r for r in cr if a <= r["s_max_held"] < b]
        print(f"  s {a}-{b}: {sum(r['a_nan'] > 0 for r in g)}/{len(g)}")


if __name__ == "__main__":
    main()
