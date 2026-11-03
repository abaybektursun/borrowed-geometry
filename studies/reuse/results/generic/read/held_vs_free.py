"""Tasks D and E: does holding the scale raise every fall? Per (unit, arm, exclusion), the held job fall against the free job fall over the files
finite under both; per-context differences; the selection of the finite subset (free-scale values of pairs and cases dropped against kept);
and the exploratory check: the held excess against the number of held layers on the arms that are finite everywhere, and on the finite contexts
of files that are partly NaN against files that are wholly finite.

    python3 studies/reuse/results/generic/read/held_vs_free.py
"""
import collections
import json
import pathlib

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[4]
T15 = REPO / "studies/reuse/results/generic/1/generic/t15"
F = T15 / "falls"


def ctx_falls(z):
    b, a = z["a_before"].astype(np.float64), z["a_after"].astype(np.float64)
    return np.where(b > 0, (b - a) / np.where(b > 0, b, 1), np.nan), b > 0


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def main():
    out = {}
    units = collections.defaultdict(dict)
    for p in sorted(F.glob("*__held.npz")):
        stem = p.name[: -len("__held.npz")]
        q = F / f"{stem}__free.npz"
        zh, zf = np.load(p), np.load(q)
        if zh["set_layer"].size == 0:
            continue
        fh, ph = ctx_falls(zh)
        ff, pf = ctx_falls(zf)
        assert np.array_equal(ph, pf)
        fin = np.isfinite(fh) & ph
        unit, arm, excl = stem.rsplit("__", 2)
        kind = "pair" if unit.startswith("PL") else ("split" if "ceiling" in unit else "case")
        armn = arm
        L = int(unit[2:4]) if kind == "pair" else int(unit[1:3])
        units[(kind, armn, excl)][stem] = {"L": L, "n_held": int(zh["held_layers"].size), "all_finite": bool(fin[ph].all()), "n_ctx": int(ph.sum()),
                                           "n_fin": int(fin.sum()), "held_job": float(np.mean(fh[ph])) if fin[ph].all() else float("nan"),
                                           "free_job": float(np.mean(ff[ph])), "held_on_fin": float(np.mean(fh[fin])) if fin.any() else float("nan"),
                                           "free_on_fin": float(np.mean(ff[fin])) if fin.any() else float("nan"),
                                           "free_on_nan_ctx": float(np.mean(ff[ph & ~fin])) if (ph & ~fin).any() else float("nan"),
                                           "ctx_diff": (fh[fin] - ff[fin]).tolist()}
    print("held job fall > free job fall, over units finite under both (count / n; median free -> median held on those units; units dropped)")
    tab = {}
    for k in sorted(units, key=str):
        v = list(units[k].values())
        fin = [x for x in v if x["all_finite"]]
        up = sum(x["held_job"] > x["free_job"] for x in fin)
        tab[str(k)] = {"n_units": len(v), "n_finite": len(fin), "n_held_gt_free": up,
                       "median_free_on_finite": float(np.median([x["free_job"] for x in fin])) if fin else None,
                       "median_held_on_finite": float(np.median([x["held_job"] for x in fin])) if fin else None}
        print(f"  {k}: {up}/{len(fin)} (dropped {len(v) - len(fin)}); median free {tab[str(k)]['median_free_on_finite']:.3f} -> held {tab[str(k)]['median_held_on_finite']:.3f}"
              if fin else f"  {k}: no finite unit")
    out["held_gt_free"] = tab
    # per-context: share of finite contexts where held fall > free fall
    allc = [d for k in units for x in units[k].values() for d in x["ctx_diff"]]
    print(f"per finite context, all arms with a set: held fall > free fall in {np.mean(np.asarray(allc) > 0):.3f} of {len(allc)} contexts; "
          f"median difference {np.median(allc):.4f}")
    # selection: free-scale job falls of units dropped (some NaN context) against kept, same arm
    print("\nselection of the finite subset: the free-scale job fall of units dropped (any NaN context under held) against units kept, same (kind, arm, excl), poles L >= 11")
    for k in sorted(units, key=str):
        v = [x for x in units[k].values() if x["L"] >= 11]
        d = [x["free_job"] for x in v if not x["all_finite"]]
        kk = [x["free_job"] for x in v if x["all_finite"]]
        if d and kk:
            print(f"  {k}: dropped n {len(d)} median free {np.median(d):.3f} | kept n {len(kk)} median free {np.median(kk):.3f}")
    # within partly-NaN units: held - free on finite contexts; free fall on the NaN contexts against the finite ones
    part = [x for k in units for x in units[k].values() if not x["all_finite"] and x["n_fin"] > 0]
    whole = [x for k in units for x in units[k].values() if x["all_finite"] and x["L"] >= 11]
    dp = [d for x in part for d in x["ctx_diff"]]
    dw = [d for x in whole for d in x["ctx_diff"]]
    print(f"\nE: finite contexts of partly-NaN units (n units {len(part)}, contexts {len(dp)}): held - free median {np.median(dp):.4f}, share > 0 {np.mean(np.asarray(dp) > 0):.3f}")
    print(f"E: contexts of wholly finite units, poles L >= 11 (n units {len(whole)}, contexts {len(dw)}): held - free median {np.median(dw):.4f}, share > 0 {np.mean(np.asarray(dw) > 0):.3f}")
    fn = [x["free_on_nan_ctx"] for x in part if np.isfinite(x["free_on_nan_ctx"])]
    ff = [x["free_on_fin"] for x in part]
    print(f"   in partly-NaN units, free fall on the contexts that go NaN under held: median {np.median(fn):.3f}; on the contexts that stay finite: {np.median(ff):.3f}")
    # E: held excess against the number of held layers on arms finite everywhere
    print("\nE: held - free job fall against the number of held layers, arms with no NaN unit")
    for k in (("pair", "own", "pl1"), ("pair", "cross", "pl1"), ("pair", "single", "none"), ("case", "own", "g1"), ("case", "cross", "g1"), ("case", "random", "g1")):
        v = [x for x in units[k].values() if x["all_finite"]]
        if k[0] == "case":
            v = [x for x in v if x["L"] < 11]
        nh = [x["n_held"] for x in v]
        dd = [x["held_job"] - x["free_job"] for x in v]
        by = collections.defaultdict(list)
        for a, b in zip(nh, dd):
            by[min(a // 4, 3)].append(b)
        print(f"  {k}{' tercile 0' if k[0] == 'case' else ''}: n {len(v)}; Spearman(n_held, held - free) {spearman(nh, dd):.2f}; held > free {sum(d > 0 for d in dd)}/{len(dd)}; "
              + "; ".join(f"n_held {4 * b}-{4 * b + 3 if b < 3 else '+'}: median {np.median(by[b]):.3f} (n {len(by[b])})" for b in sorted(by)))
    # selection, at the ratio: pairs dropped from the held unexcluded (and 1%) null, I on the contexts finite in both held arms
    items = json.loads((REPO / "studies/reuse/inputs/birth_items.json").read_text())
    for e in ("none", "g1"):
        rows = []
        for pp in items["planted"]:
            u = pp["unit"]
            z = {(a, s): np.load(F / f"{u}__planted__{a}__{e}__{s}.npz") for a in ("own", "cross") for s in ("free", "held")}
            c = {k: ctx_falls(v)[0] for k, v in z.items()}
            pos = ctx_falls(z[("own", "free")])[1]
            fin = pos & np.isfinite(c[("own", "held")]) & np.isfinite(c[("cross", "held")])
            dropped = not (pos <= (np.isfinite(c[("own", "held")]) & np.isfinite(c[("cross", "held")]))).all()
            if not dropped or fin.sum() < 3:
                if dropped:
                    rows.append({"u": u, "n_fin": int(fin.sum()), "d": float("nan")})
                continue
            If = c[("cross", "free")][fin].mean() / c[("own", "free")][fin].mean()
            Ih = c[("cross", "held")][fin].mean() / c[("own", "held")][fin].mean()
            rows.append({"u": u, "n_fin": int(fin.sum()), "I_free": float(If), "I_held": float(Ih), "d": float(If - Ih)})
        ok = [r for r in rows if np.isfinite(r["d"])]
        print(f"\nselection at the ratio, exclusion {e}: dropped pairs {len(rows)}; with >= 3 contexts finite in both held arms {len(ok)}; "
              f"on those contexts d = I_free - I_held < 0 in {sum(r['d'] < 0 for r in ok)}/{len(ok)}, median d {np.median([r['d'] for r in ok]):.3f}, "
              f"median I_free {np.median([r['I_free'] for r in ok]):.3f}, median I_held {np.median([r['I_held'] for r in ok]):.3f}")
        out[f"dropped_pairs_{e}"] = rows
    (HERE / "held_vs_free.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
