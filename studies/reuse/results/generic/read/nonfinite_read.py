"""Different-model read of SPEC6 (task B): where the held-scale readouts are not finite. Every falls/*.npz is opened; per file the count of
contexts whose a_after, g_after or u_after is NaN or +-inf; the pole layer, the arm, the exclusion, the held layers; the set's members by
their |ā| against their own layer's median |ā| (abar.npz) and by membership of B_t and of the per-layer 1% cut. Writes nonfinite_read.json.

    python3 studies/reuse/results/generic/read/nonfinite_read.py
"""
import collections
import json
import pathlib

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[4]
T15 = REPO / "studies/reuse/results/generic/1/generic/t15"


def main():
    abar = np.load(T15 / "abar.npz")["abar"].astype(np.float64)
    mag = np.abs(abar)
    med = np.median(mag, axis=1)
    W = mag.shape[1]
    k = int(round(0.01 * W))
    pl1 = np.zeros_like(mag, bool)
    for l in range(mag.shape[0]):
        pl1[l, np.argsort(-mag[l], kind="stable")[:k]] = True
    rank_in_layer = np.argsort(np.argsort(-mag, axis=1, kind="stable"), axis=1, kind="stable")  # 0 = largest |ā| in its layer
    rows = []
    for p in sorted((T15 / "falls").glob("*.npz")):
        z = np.load(p)
        a, g, u = z["a_after"], z["g_after"], z["u_after"]
        sl, sn = z["set_layer"].astype(int), z["set_neuron"].astype(int)
        ratio = mag[sl, sn] / med[sl] if sl.size else np.zeros(0)
        pole = str(z["pole"])
        L = int(pole[2:4]) if pole.startswith("PL") else int(pole[1:3])
        rows.append({"file": p.name, "unit": str(z["unit"]), "pole": pole, "L": L, "kind": "pair" if pole.startswith("PL") else ("split" if "ceiling" in str(z["unit"]) or "ceiling" in p.name else "case"),
                     "arm": str(z["arm"]), "excl": str(z["exclusion"]), "scale": str(z["scale"]), "n": int(a.size),
                     "a_nan": int(np.isnan(a).sum()), "a_inf": int(np.isinf(a).sum()),
                     "g_nan_ctx": int(np.isnan(g).any(axis=tuple(range(1, g.ndim))).sum()), "g_inf_ctx": int(np.isinf(g).any(axis=tuple(range(1, g.ndim))).sum()),
                     "u_nan_ctx": int(np.isnan(u).any(axis=tuple(range(1, u.ndim))).sum()), "u_inf_ctx": int(np.isinf(u).any(axis=tuple(range(1, u.ndim))).sum()),
                     "g_nan_only_ctx": int((np.isnan(g).any(axis=tuple(range(1, g.ndim))) & ~np.isnan(u).any(axis=tuple(range(1, u.ndim)))).sum()),
                     "u_nan_only_ctx": int((~np.isnan(g).any(axis=tuple(range(1, g.ndim))) & np.isnan(u).any(axis=tuple(range(1, u.ndim)))).sum()),
                     "a_before_nonfinite": int((~np.isfinite(z["a_before"])).sum()),
                     "max_abs_g_finite": float(np.nanmax(np.abs(np.where(np.isfinite(g), g, np.nan)))) if np.isfinite(g).any() else float("nan"),
                     "max_abs_u_finite": float(np.nanmax(np.abs(np.where(np.isfinite(u), u, np.nan)))) if np.isfinite(u).any() else float("nan"),
                     "max_abs_g_before": float(np.abs(z["g_before"]).max()), "max_abs_u_before": float(np.abs(z["u_before"]).max()),
                     "held_layers": z["held_layers"].astype(int).tolist(), "n_held": int(z["held_layers"].size),
                     "set_n": int(sl.size), "set_n_in_B": int(z["set_in_B"].sum()), "set_n_in_pl1": int(pl1[sl, sn].sum()) if sl.size else 0,
                     "set_max_ratio": float(ratio.max()) if ratio.size else 0.0, "set_min_rank": int(rank_in_layer[sl, sn].min()) if sl.size else -1,
                     "set_layers": sorted(set(sl.tolist())), "set_min_layer": int(sl.min()) if sl.size else -1,
                     "nan_ctx_idx": np.flatnonzero(np.isnan(a)).tolist()})
    (HERE / "nonfinite_read.json").write_text(json.dumps(rows, indent=0))
    held = [r for r in rows if r["scale"] == "held"]
    free = [r for r in rows if r["scale"] == "free"]
    print("files", len(rows), "held", len(held), "free", len(free))
    print("free files with any non-finite a_after:", sum(r["a_nan"] + r["a_inf"] > 0 for r in free))
    print("any inf anywhere (a, g, u):", sum(r["a_inf"] + r["g_inf_ctx"] + r["u_inf_ctx"] for r in rows))
    print("a_before non-finite anywhere:", sum(r["a_before_nonfinite"] for r in rows))
    bad = [r for r in held if r["a_nan"] > 0]
    print("held files with NaN a_after:", len(bad))
    print("contexts: g NaN without u NaN", sum(r["g_nan_only_ctx"] for r in rows), "; u NaN without g NaN", sum(r["u_nan_only_ctx"] for r in rows),
          "; a NaN contexts", sum(r["a_nan"] for r in rows), "; g NaN contexts", sum(r["g_nan_ctx"] for r in rows), "; u NaN contexts", sum(r["u_nan_ctx"] for r in rows))
    tab = collections.Counter((r["kind"], r["L"] if r["kind"] == "pair" else ("t0" if r["L"] < 11 else "t1" if r["L"] < 22 else "t2"), r["arm"], r["excl"]) for r in bad)
    for kk, v in sorted(tab.items(), key=str):
        print("  NaN files", kk, v)
    tot = collections.Counter((r["kind"], r["L"] if r["kind"] == "pair" else ("t0" if r["L"] < 11 else "t1" if r["L"] < 22 else "t2"), r["arm"], r["excl"]) for r in held)
    print("held file totals by (kind, layer/tercile, arm, excl):")
    for kk, v in sorted(tot.items(), key=str):
        print("  ", kk, v, "NaN", tab.get(kk, 0))
    print("NaN contexts per bad file:", collections.Counter(r["a_nan"] for r in bad), "of n:", collections.Counter(r["n"] for r in bad))
    print("case poles with a NaN file, by layer:", collections.Counter(r["L"] for r in bad if r["kind"] == "case"))
    print("case poles total by layer:", collections.Counter(r["L"] for r in held if r["kind"] == "case" and r["arm"] == "own"))
    print("min pole layer with NaN:", min(r["L"] for r in bad), "; min set layer in NaN files:", min(r["set_min_layer"] for r in bad))
    # set composition: NaN vs finite held files with a non-empty set
    for name, grp in (("NaN", bad), ("finite", [r for r in held if r["a_nan"] == 0 and r["set_n"] > 0])):
        print(name, "n", len(grp), "median set_max_ratio", np.median([r["set_max_ratio"] for r in grp]), "share with a pl1 member",
              np.mean([r["set_n_in_pl1"] > 0 for r in grp]), "share with a B_t member", np.mean([r["set_n_in_B"] > 0 for r in grp]),
              "median n_held", np.median([r["n_held"] for r in grp]))
    print("NaN files with no per-layer-1% member:", sum(r["set_n_in_pl1"] == 0 for r in bad))
    # members and single arms
    for arm in ("members", "single"):
        g_ = [r for r in held if r["arm"] == arm]
        print(arm, "held files", len(g_), "with NaN", sum(r["a_nan"] > 0 for r in g_))
    # finite held contexts: how far g, u moved
    fin = [r for r in held if r["set_n"] > 0]
    print("max |g| over finite held contexts:", max(r["max_abs_g_finite"] for r in fin if np.isfinite(r["max_abs_g_finite"])),
          "; max |g| clean:", max(r["max_abs_g_before"] for r in rows), "; max |u| held finite:", max(r["max_abs_u_finite"] for r in fin if np.isfinite(r["max_abs_u_finite"])),
          "; max |u| clean:", max(r["max_abs_u_before"] for r in rows))
    big = sorted(fin, key=lambda r: -np.nan_to_num(r["max_abs_g_finite"]))[:8]
    for r in big:
        print("   large finite held g:", r["file"], r["max_abs_g_finite"], r["max_abs_u_finite"], "NaN ctx", r["a_nan"], "n_held", r["n_held"])


if __name__ == "__main__":
    main()
