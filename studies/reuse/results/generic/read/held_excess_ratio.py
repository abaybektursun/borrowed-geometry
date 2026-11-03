"""Task E, continued: (1) the held excess (held - free job fall) of wholly finite files against the set's largest within-layer |ā| ratio, poles
L >= 11, per arm; (2) Δ_held = I_free - I_held for the per-layer-1% and 3% nulls (no or few non-finite pairs), the verdict's statistic, seed 2,
and on the layer-5 pairs (finite everywhere, no B_t member in any set); (3) the gap (unexcluded minus 1% null) under each scale on the same pairs.
Reads recount_read.json and nonfinite_read.json.

    python3 studies/reuse/results/generic/read/held_excess_ratio.py
"""
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from recount_read import tercile_boot, lower_median  # noqa: E402

REPO = HERE.parents[4]
T15 = REPO / "studies/reuse/results/generic/1/generic/t15"


def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def main():
    nf = {r["file"]: r for r in json.loads((HERE / "nonfinite_read.json").read_text())}
    print("(1) wholly finite held files, poles L >= 11: Spearman(largest ratio, held - free job fall); median excess by ratio < 100 and >= 100")
    for arm, excl in (("own", "g1"), ("cross", "g1"), ("random", "g1"), ("own", "none"), ("cross", "none"), ("own", "g3")):
        xs, ds = [], []
        for f, r in nf.items():
            if r["scale"] != "held" or r["arm"] != arm or r["excl"] != excl or r["L"] < 11 or r["a_nan"] > 0 or r["set_n"] == 0:
                continue
            zh, zf = np.load(T15 / "falls" / f), np.load(T15 / "falls" / f.replace("__held.npz", "__free.npz"))
            b = zh["a_before"].astype(np.float64)
            pos = b > 0
            dh = np.mean((b[pos] - zh["a_after"][pos]) / b[pos]) - np.mean((b[pos] - zf["a_after"][pos]) / b[pos])
            xs.append(r["set_max_ratio"])
            ds.append(float(dh))
        xs, ds = np.asarray(xs), np.asarray(ds)
        print(f"  {arm} {excl}: n {len(xs)}, Spearman {spearman(xs, ds):.2f}; ratio < 100 median {np.median(ds[xs < 100]) if (xs < 100).any() else float('nan'):.3f} "
              f"(n {(xs < 100).sum()}), >= 100 median {np.median(ds[xs >= 100]) if (xs >= 100).any() else float('nan'):.3f} (n {(xs >= 100).sum()})")
    rc = json.loads((HERE / "recount_read.json").read_text())
    pairs = rc["pairs"]
    for e in ("pl1", "g3"):
        for p in pairs:
            p[f"dh_{e}"] = p[f"I_{e}_free"] - p[f"I_{e}_held"]
        b = tercile_boot(pairs, f"dh_{e}")
        print(f"(2) Δ_held for the {e} null (I_free - I_held, paired): {b['value']:.3f} [{b['lo']:.3f}, {b['hi']:.3f}] (n {b['n']}, non-finite {b['n_nonfinite']}); "
              f"tercile medians {({k: round(v, 3) for k, v in b['tercile_medians'].items()})}; pairs with d < 0: "
              f"{sum(p[f'dh_{e}'] < 0 for p in pairs if np.isfinite(p[f'dh_{e}']))}/{sum(np.isfinite(p[f'dh_{e}']) for p in pairs)}")
    l5 = [p for p in pairs if p["layer"] == 5]
    d5 = [p["N1"] for p in l5]
    print(f"(2) layer-5 pairs (18, finite, no B_t member in any set; unexcluded = 1% sets): Δ_held median {lower_median(d5):.3f}; d < 0 in {sum(x < 0 for x in d5)}/18; "
          f"I_free median {lower_median([p['I_none_free'] for p in l5]):.3f}, I_held median {lower_median([p['I_none_held'] for p in l5]):.3f}")
    for p in pairs:
        p["gap_free"] = p["I_none_free"] - p["I_g1_free"]
        p["gap_held"] = p["I_none_held"] - p["I_g1_held"]
        p["gap_change"] = p["gap_held"] - p["gap_free"]
    both = [p for p in pairs if np.isfinite(p["gap_held"]) and p["layer"] != 5]
    print(f"(3) layers 15 and 26, pairs finite in all four conditions: n {len(both)}; per-pair gap (I_none - I_g1) free median {np.median([p['gap_free'] for p in both]):.3f}, "
          f"held median {np.median([p['gap_held'] for p in both]):.3f}; gap_held - gap_free median {np.median([p['gap_change'] for p in both]):.3f}, "
          f"< 0 in {sum(p['gap_change'] < 0 for p in both)}/{len(both)}")
    b = tercile_boot([p for p in pairs if np.isfinite(p["gap_change"])], "gap_change")
    print(f"    the verdict's statistic on gap_held - gap_free (all terciles; layer 5 is 0 by construction): {b['value']:.3f} [{b['lo']:.3f}, {b['hi']:.3f}] (n {b['n']}, non-finite {b['n_nonfinite']})")


if __name__ == "__main__":
    main()
