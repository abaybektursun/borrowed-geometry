"""S5d critic, step 3: do a few windows set RT/band (0.905 on D = 64-97 against 0.359 on F = 98-195) and the block
variation of θ_E? Per-window band, RT and EM ΔNLL with ranks on each split; the top five windows' share of the summed
band cost; the ratios and the per-unit ordering with those windows removed; every contiguous 34-window block.
EXPLORATORY: the session-2 run does not count and no RT or EM_T draw counts.

Run from the repository root:  python3 studies/realizednull/results/q14_critic/windows.py
Writes studies/realizednull/results/q14_critic/windows.json.
"""
import numpy as np

import critic_lib as L

nll = L.read_nll()
Y = L.per_window_Y(nll)
NC = L.load("arm_stats.json")["per_basis"]["C_w0_63"]
fam_n = {"em": 40, "emt": 40, "spec": 5, "rt": 40, "rthalf": 3, "rt2x": 3, "haar": 5}
arms = {f: L.draws(Y, f, n) for f, n in fam_n.items()}
UNIT = (("EM", "em"), ("EM_T", "emt"), ("spec", "spec"), ("RT", "rt"), ("RT_half", "rthalf"), ("RT2x", "rt2x"),
        ("Haar", "haar"))
Nb = NC["band"]["N_T_sum"]


def mean_draws(fam):
    return np.mean([Y[a] for a in arms[fam]], axis=0)


rt_w, em_w = mean_draws("rt"), mean_draws("em")


def ranks(x):
    """1 = largest."""
    order = np.argsort(-x, kind="stable")
    r = np.empty(x.size, dtype=int)
    r[order] = np.arange(1, x.size + 1)
    return r


def summary(ws):
    """RT/band and EM/band (geometric mean over 40 draws of c(draw)/c(band)), c(band), and cost per unit N relative
    to the band for every family, on the window list ws. A family with a non-positive draw cost reports the ratio of
    arithmetic means and the count of non-positive draws instead of a geometric mean."""
    cb = L.cost(Y, "band", ws)
    out = {"n_windows": len(ws), "c_band": cb, "c_rt_mean": float(np.mean([L.cost(Y, a, ws) for a in arms["rt"]])),
           "c_em_mean": float(np.mean([L.cost(Y, a, ws) for a in arms["em"]]))}
    for name, fam in (("rt_over_band", "rt"), ("em_over_band", "em"), ("emt_over_band", "emt")):
        cs = np.array([L.cost(Y, a, ws) for a in arms[fam]])
        out[name] = L.gm(cs / cb) if np.all(cs > 0) else None
        out[name + "_ratio_of_means"] = float(cs.mean() / cb)
        out[name + "_nonpositive_draws"] = int((cs <= 0).sum())
    pu = {}
    for name, fam in UNIT:
        x = np.array([(L.cost(Y, a, ws) / cb) / (NC[a]["N_T_sum"] / Nb) for a in arms[fam]])
        pu[name] = L.gm(x) if np.all(x > 0) else None
        if pu[name] is None:
            pu[name + "_ratio_of_means"] = float(x.mean())
    out["per_unit_rel_band"] = pu
    vals = [pu[n] if pu[n] is not None else pu[n + "_ratio_of_means"] for n, _ in UNIT]
    out["band_costlier_per_unit_than_every_family"] = bool(all(x < 1 for x in vals))
    out["families_at_or_above_band_per_unit"] = [n for (n, _), x in zip(UNIT, vals) if x >= 1]
    return out


res = {"what": __doc__.split("\n\n")[0], "label": "EXPLORATORY", "splits": {}}
for split, ws in (("D_64_97", L.D), ("F_98_195", L.F)):
    ws = np.array(ws)
    b, r, e = Y["band"][ws], rt_w[ws], em_w[ws]
    rb, rr, re = ranks(b), ranks(r), ranks(e)
    table = [{"window": int(w), "band_dnll": float(b[i]), "band_rank": int(rb[i]), "rt_mean_dnll": float(r[i]),
              "rt_rank": int(rr[i]), "em_mean_dnll": float(e[i]), "em_rank": int(re[i])}
             for i, w in enumerate(ws)]
    table.sort(key=lambda x: x["band_rank"])
    top = {}
    for key, x in (("band", b), ("rt", r), ("em", e)):
        idx = np.argsort(-x, kind="stable")[:5]
        top[key] = {"windows": [int(ws[i]) for i in idx], "values": [float(x[i]) for i in idx],
                    "share_of_summed_band_cost": float(b[idx].sum() / b.sum()),
                    "share_of_own_summed_cost": float(x[idx].sum() / x.sum())}
    sp = {"per_window": table, "spearman_band_vs_rt_over_windows": float(np.corrcoef(rb, rr)[0, 1]),
          "spearman_band_vs_em_over_windows": float(np.corrcoef(rb, re)[0, 1]),
          "band_negative_windows": int((b < 0).sum()), "top5": top, "all": summary(list(ws))}
    for key in ("band", "rt", "em"):
        keep = [int(w) for w in ws if int(w) not in top[key]["windows"]]
        sp[f"without_top5_by_{key}"] = summary(keep)
    res["splits"][split] = sp

# every contiguous block of 34 windows (D's length) over 0-195
slide = []
for s in range(0, 196 - 34 + 1):
    ws = list(range(s, s + 34))
    x = summary(ws)
    hmax = max(L.cost(Y, a, ws) for a in arms["haar"])
    slide.append({"start": s, "rt_over_band": x["rt_over_band"], "rt_over_band_ratio_of_means": x["rt_over_band_ratio_of_means"],
                  "em_over_band": x["em_over_band"], "c_band": x["c_band"], "g_scale_form": x["c_band"] / hmax})


def rng_of(key):
    vals = [z[key] for z in slide if z[key] is not None]
    return {"min": min(vals), "max": max(vals), "n_blocks": len(vals), "n_blocks_undefined": len(slide) - len(vals)}


def within(lo, hi):
    bs = [z for z in slide if z["start"] >= lo and z["start"] + 33 <= hi]
    return {k: {"min": min(z[k] for z in bs), "max": max(z[k] for z in bs), "n_blocks": len(bs)}
            for k in ("rt_over_band_ratio_of_means", "em_over_band", "g_scale_form", "c_band")}


em_b = np.log([z["em_over_band"] for z in slide])
rt_b = np.log([z["rt_over_band_ratio_of_means"] for z in slide])
res["sliding_34_window_blocks_summary"] = {
    "within_0_97": within(0, 97), "within_98_195": within(98, 195),
    "max_em_over_band_block_start": max(slide, key=lambda z: z["em_over_band"])["start"],
    "max_rt_over_band_block_start": max(slide, key=lambda z: z["rt_over_band_ratio_of_means"])["start"],
    "min_em_over_band_block_start": min(slide, key=lambda z: z["em_over_band"])["start"],
    "min_rt_over_band_block_start": min(slide, key=lambda z: z["rt_over_band_ratio_of_means"])["start"],
    "pearson_ln_em_over_band_vs_ln_rt_over_band_ratio_of_means_over_163_overlapping_blocks": float(np.corrcoef(em_b, rt_b)[0, 1])}
res["sliding_34_window_blocks"] = {"rt_over_band": rng_of("rt_over_band"),
                                   "rt_over_band_ratio_of_means": rng_of("rt_over_band_ratio_of_means"),
                                   "em_over_band": rng_of("em_over_band"), "c_band": rng_of("c_band"),
                                   "g_scale_form": rng_of("g_scale_form"),
                                   "g_scale_form_blocks_below_5": sum(z["g_scale_form"] < 5 for z in slide),
                                   "D_rank_of_rt_over_band_among_blocks": 1 + sum(
                                       z["rt_over_band"] is not None and z["rt_over_band"] > slide[64]["rt_over_band"]
                                       for z in slide),
                                   "blocks": slide}
sha = L.write("windows.json", res)
for split, sp in res["splits"].items():
    a = sp["all"]
    print(split, f"RT/band {a['rt_over_band']:.4f} EM/band {a['em_over_band']:.4f} c_band {a['c_band']:.6f}",
          "top5 band", sp["top5"]["band"]["windows"], f"share {sp['top5']['band']['share_of_summed_band_cost']:.3f}")
    for key in ("band", "rt", "em"):
        x = sp[f"without_top5_by_{key}"]
        print(f"  without top5 by {key}: RT/band {x['rt_over_band']} EM/band {x['em_over_band']:.4f} "
              f"per-unit all<1 {x['band_costlier_per_unit_than_every_family']} {x['families_at_or_above_band_per_unit']}")
print("sliding:", {k: v for k, v in res["sliding_34_window_blocks"].items() if k != "blocks"})
print("summary:", res["sliding_34_window_blocks_summary"])
print("windows.json sha256", sha)
