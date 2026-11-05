"""OLMO_DIFFERENCES Part B: bank-derived differences between Olmo-3-1025-7B (T_15), gemma-3-4b-pt and Qwen3-4B-Base.

Offline, no model. Reads (read-only, absolute paths):
  ā           Olmo: main worktree results/e1/1/t15/abar.npz; gemma, Qwen: results/e1b/1/{g4,q4b}/values.npz (200 background positions)
  stats       harvest banks' stats/layer_XX.npz (hist of log10|a| per pole, 400 bins over 1e-6..1e4; pos0_share; max_abs)
  rms         neuron_rw arm0 rms.json per model (residual-stream output of each decoder layer, positions >= 1, same revisions)
  pair sets   E1 / E1b pair npz (side J cross_u sets, in_B flags) for the members that enter the cross sets
Writes olmo_diff_banks.json beside this file. Fail loud: no try/except.
"""
from __future__ import annotations

import glob
import json
import pathlib

import numpy as np

MAIN = pathlib.Path("/Users/abaybektursun/projects/interp_research/studies/instruments/results")
HARV = pathlib.Path("/Users/abaybektursun/projects/interp_research-neurons-harvest/bank/neurons")
RW = pathlib.Path("/Users/abaybektursun/projects/interp_research/.pg_pulls/results/neurons/rw")
OUT = pathlib.Path(__file__).with_name("olmo_diff_banks.json")

MODELS = {
    "olmo": {"abar": MAIN / "e1/1/t15/abar.npz", "stats": HARV / "w3/grid/1/out/t15_step1413814/stats",
             "rms": RW / "arm0_o7/3/arm0/rms.json", "pairs": MAIN / "e1/1/t15/e1/pairs", "hb": MAIN / "e1/1/t15/high_background.json"},
    "gemma": {"abar": MAIN / "e1b/1/g4/values.npz", "stats": HARV / "w1/g4/1/out/g4/stats",
              "rms": RW / "arm0_g4/1/arm0/rms.json", "pairs": MAIN / "e1b/1/g4/e1b/g4/pairs", "hb": MAIN / "e1b/1/g4/high_background.json"},
    "qwen": {"abar": MAIN / "e1b/1/q4b/values.npz", "stats": HARV / "w1/q4b/1/out/q4b/stats",
             "rms": RW / "arm0_q4b/1/arm0/rms.json", "pairs": MAIN / "e1b/1/q4b/e1b/q4b/pairs", "hb": MAIN / "e1b/1/q4b/high_background.json"},
}
D_MODEL = {"olmo": 4096, "gemma": 2560, "qwen": 2560}       # config.json hidden_size (OLMO_DIFFERENCES Part A)
BINS_PER_DECADE = 40
SPARSE_LINE = 0.05


def q(x, p):
    return float(np.quantile(np.asarray(x, float), p))


def abar_profile(abar: np.ndarray) -> dict:
    """Per layer: median |ā|, the within-layer top-1 percent cut (round(0.01 W)-th largest |ā|, reuse_generic.cut's rule), the max."""
    x = np.abs(abar.astype(np.float64))
    L, W = x.shape
    k = int(round(0.01 * W))
    srt = -np.sort(-x, axis=1)
    med = np.median(x, axis=1)
    cut = srt[:, k - 1]
    flat = -np.sort(-x.reshape(-1))
    gcut = flat[int(round(0.01 * x.size)) - 1]
    return {"median_abs_abar": med.tolist(), "cut_1pct": cut.tolist(), "cut_over_median": (cut / med).tolist(),
            "max_over_median": (srt[:, 0] / med).tolist(),
            "share_layers_cut_ge_10x": float(np.mean(cut / med >= 10)),
            "median_over_layers_cut_over_median": float(np.median(cut / med)),
            "median_growth_last_over_first": float(med[-1] / med[0]),
            "global_cut_over_global_median": float(gcut / np.median(x)),
            "global_top1pct_layers": np.bincount(np.argwhere(x >= gcut)[:, 0], minlength=L).tolist()}


def neuron_stats(stats_dir: pathlib.Path, n_layers: int, abar: np.ndarray) -> dict:
    """Per neuron from the harvest hist (both signs merged): density_share (build_items_e1.regime_of's rule), median |a|, q999, an
    approximate kurtosis E a^4 / (E a^2)^2 from bin centres (geometric), pos0_share (max over the two poles), and the typical size of
    a mean-replacement write E|a - ā| (pole 0 at +centre, pole 1 at -centre; ā from the background bank)."""
    out = {"density_share": [], "median_abs": [], "q999": [], "kurt": [], "pos0": [], "max_abs": [], "pert": []}
    for l in range(n_layers):
        z = np.load(stats_dir / f"layer_{l:02d}.npz")
        h = z["hist"].astype(np.int64)                       # [W, 2, 400]
        edges = z["hist_edges"].astype(np.float64)
        centre = np.sqrt(edges[:-1] * edges[1:])
        hm = h.sum(1)                                         # [W, 400]
        n = hm.sum(1)
        cum = np.cumsum(hm, 1)
        b999 = np.minimum((cum < np.maximum(np.ceil(0.999 * n), 1)[:, None]).sum(1), hm.shape[1] - 1)
        b500 = np.minimum((cum < np.maximum(np.ceil(0.5 * n), 1)[:, None]).sum(1), hm.shape[1] - 1)
        thr = np.maximum(b999 + 1 - BINS_PER_DECADE, 0)
        above = np.cumsum(hm[:, ::-1], 1)[:, ::-1]           # count in bins >= b
        dens = above[np.arange(len(thr)), thr] / np.maximum(n, 1)
        m2 = (hm * centre ** 2).sum(1) / np.maximum(n, 1)
        m4 = (hm * centre ** 4).sum(1) / np.maximum(n, 1)
        out["density_share"].append(dens)
        out["median_abs"].append(edges[b500 + 1])
        out["q999"].append(edges[b999 + 1])
        out["kurt"].append(m4 / np.maximum(m2 ** 2, 1e-300))
        out["pos0"].append(np.nanmax(np.where(np.isnan(z["pos0_share"]), -1, z["pos0_share"]), 1))
        out["max_abs"].append(z["max_abs"].max(1))
        ab = abar[l].astype(np.float64)[:, None]
        dev = (h[:, 0] * np.abs(centre[None] - ab)).sum(1) + (h[:, 1] * np.abs(-centre[None] - ab)).sum(1)
        out["pert"].append(dev / np.maximum(n, 1))
    return {k: np.stack(v) for k, v in out.items()}


def outliers(stats_dir: pathlib.Path, n_layers: int, rms_layers: list, d_model: int) -> dict:
    """Super-activation check: per layer the two neurons with the largest max |a| over their layer's median max |a| (top 5 kept, with
    pos0_share and top_same_token_frac); residual-norm outlier positions: rms * sqrt(d) / median ||h|| per layer (1 when every position
    has the same norm; massive-activation positions raise it)."""
    mx = []
    for l in range(n_layers):
        z = np.load(stats_dir / f"layer_{l:02d}.npz")
        ma = z["max_abs"].max(1)
        med = np.median(ma)
        for k in np.argsort(-ma)[:2]:
            mx.append({"ratio": float(ma[k] / med), "layer": l, "neuron": int(k), "max_abs": float(ma[k]),
                       "pos0_share": float(np.nanmax(z["pos0_share"][k])), "top_same_token_frac": float(np.nanmax(z["top_same_token_frac"][k]))})
    mx.sort(key=lambda r: -r["ratio"])
    ratio = [x["rms"] * np.sqrt(d_model) / x["median_norm"] for x in rms_layers]
    return {"top5_max_abs_over_layer_median_max_abs": mx[:5], "residual_rms_sqrt_d_over_median_norm_by_layer": ratio,
            "residual_norm_outlier_max": float(max(ratio)), "residual_norm_outlier_argmax_layer": int(np.argmax(ratio))}


def members(pairs_dir: pathlib.Path) -> dict:
    """Distinct (layer, neuron) of the global-top-1-percent members (in_B) in the side-J cross_u sets, and the non-member cross_u neurons."""
    mem, non = set(), set()
    files = sorted(glob.glob(str(pairs_dir / "*.npz")))
    assert len(files) == 56, (pairs_dir, len(files))
    for f in files:
        z = np.load(f)
        lay, neu, inb = z["set_J_cross_u_layer"], z["set_J_cross_u_neuron"], z["set_J_cross_u_in_B"]
        for a, b, c in zip(lay.tolist(), neu.tolist(), inb.tolist()):
            (mem if c else non).add((a, b))
    return {"members": sorted(mem), "non_members": sorted(non)}


def describe(ix: list, prof_med: np.ndarray, abar: np.ndarray, ns: dict) -> dict:
    if not ix:
        return {"n": 0}
    L = np.array([i[0] for i in ix])
    N = np.array([i[1] for i in ix])
    a = np.abs(abar[L, N].astype(np.float64))
    scale = a / prof_med[L]
    always = a / ns["median_abs"][L, N]
    dens = ns["density_share"][L, N]
    pos0 = ns["pos0"][L, N]
    kurt = ns["kurt"][L, N]
    pert = ns["pert"][L, N]
    pct = lambda v: [q(v, 0.1), q(v, 0.5), q(v, 0.9)]
    return {"n": len(ix), "layers_min_max": [int(L.min()), int(L.max())],
            "abar_over_layer_median_p10_50_90": pct(scale),
            "abar_over_own_median_abs_a_p10_50_90": pct(always),
            "density_share_p10_50_90": pct(dens), "share_dense": float(np.mean(dens >= SPARSE_LINE)),
            "pos0_share_p10_50_90": pct(pos0), "share_pos0_ge_0.5": float(np.mean(pos0 >= 0.5)),
            "kurtosis_p10_50_90": pct(kurt),
            "mean_replacement_write_E|a-abar|_over_layer_median_abar_p10_50_90": pct(pert / prof_med[L]),
            "E|a-abar|_over_|abar|_p10_50_90": pct(pert / a)}


def jf(b, a):
    """The job-fall rule (metrics.json job_fall_rule): mean over contexts with a_P > 0 of (before - after) / before."""
    b, a = np.asarray(b, float), np.asarray(a, float)
    p = b > 0
    return float(((b[p] - a[p]) / b[p]).mean())


def pair_table(pairs_dir: pathlib.Path, med: np.ndarray, abar: np.ndarray, ns: dict) -> dict:
    """Side J, per pair: the largest member scale in cross_u (|ā| / layer median |ā|, 0 if none), the members' share of the set's summed
    mean-replacement write (E|a - ā| in layer-median units), and falls by the job-fall rule for the arms below; grouped by member scale."""
    arms = ("cross_u__mean", "cross_e__mean", "members__mean", "random_u__mean", "cross_u__zero", "cross_e__zero", "own_u__mean")
    rows = []
    for f in sorted(glob.glob(str(pairs_dir / "*.npz"))):
        z = np.load(f)
        L, N, inb = z["set_J_cross_u_layer"].astype(int), z["set_J_cross_u_neuron"].astype(int), z["set_J_cross_u_in_B"]
        scale = np.abs(abar[L, N]) / med[L]
        w = ns["pert"][L, N] / med[L]
        names = [str(x) for x in z["J_arms"]]
        falls = {a: jf(z["J_a_before"], z["J_a_after"][names.index(a)]) for a in arms if a in names}
        rows.append({"pair": pathlib.Path(f).stem, "layer": int(z["layer"]), "max_member_scale": float(scale[inb].max()) if inb.any() else 0.0,
                     "n_members": int(inb.sum()), "member_share_of_write": float(w[inb].sum() / w.sum()), **falls})
    groups = {"none": lambda r: r["n_members"] == 0, "member_lt_100x": lambda r: 0 < r["max_member_scale"] < 100,
              "member_ge_100x": lambda r: r["max_member_scale"] >= 100}
    summ = {}
    for g, fn in groups.items():
        sel = [r for r in rows if fn(r)]
        summ[g] = {"n_pairs": len(sel), **({f"median_{a}": float(np.median([r[a] for r in sel])) for a in arms if sel and a in sel[0]} if sel else {}),
                   "median_member_share_of_write": float(np.median([r["member_share_of_write"] for r in sel])) if sel else None}
    return {"groups": summ, "rows": rows}


def main():
    res = {}
    for m, p in MODELS.items():
        abar = np.load(p["abar"])["abar"]
        n_up = abar.shape[0]
        prof = abar_profile(abar)
        hb = json.load(open(p["hb"]))
        assert hb["n_up"] == n_up and hb["count"] == int(round(0.01 * abar.size)), (m, hb["n_up"], hb["count"])
        assert abs(prof["global_cut_over_global_median"] * np.median(np.abs(abar)) - hb["cut"]) < 1e-6 * max(1, hb["cut"]), (m, hb["cut"])
        ns = neuron_stats(p["stats"], n_up, abar)
        med = np.array(prof["median_abs_abar"])
        # within-layer top-1 percent by |ā| (the per-layer cut) described like a member set
        k = int(round(0.01 * abar.shape[1]))
        top_ix = [(l, int(n)) for l in range(n_up) for n in np.argsort(-np.abs(abar[l]))[:k]]
        mem = members(p["pairs"])
        rms = json.load(open(p["rms"]))
        r = np.array([x["rms"] for x in rms["layers"]])
        layer_rows = []
        for l in range(n_up):
            layer_rows.append({"layer": l, "median_abs_abar": med[l], "cut_over_median": prof["cut_over_median"][l],
                               "max_over_median": prof["max_over_median"][l],
                               "share_dense": float(np.mean(ns["density_share"][l] >= SPARSE_LINE)),
                               "median_kurtosis": float(np.median(ns["kurt"][l])),
                               "median_q999_over_median_abs": float(np.median(ns["q999"][l] / ns["median_abs"][l])),
                               "share_pos0_ge_0.5": float(np.mean(ns["pos0"][l] >= 0.5)),
                               "residual_rms_out": float(r[l])})
        res[m] = {
            "n_upstream_layers": n_up, "width": int(abar.shape[1]),
            "abar": {k2: v for k2, v in prof.items() if k2 not in ("median_abs_abar", "cut_1pct", "cut_over_median", "max_over_median")},
            "residual_rms": {"first": float(r[0]), "last_upstream": float(r[n_up - 1]), "final": float(r[-1]),
                             "growth_last_upstream_over_first": float(r[n_up - 1] / r[0]), "growth_final_over_first": float(r[-1] / r[0]),
                             "rule": rms.get("rule", "neuron_rw_core.residual_rms: per-coordinate RMS of each decoder layer's output, positions >= 1"),
                             "n_positions": rms["n_positions"]},
            "corr_log_median_abar_vs_log_residual_rms_in": float(np.corrcoef(np.log(med[1:]), np.log(r[:n_up - 1]))[0, 1]),
            "slope_log_median_abar_on_log_residual_rms_in": float(np.polyfit(np.log(r[:n_up - 1]), np.log(med[1:]), 1)[0]),
            "summary_over_layers": {
                "share_dense_all_neurons": float(np.mean(ns["density_share"] >= SPARSE_LINE)),
                "median_kurtosis_all_neurons": float(np.median(ns["kurt"])),
                "median_q999_over_median_abs_all": float(np.median(ns["q999"] / ns["median_abs"])),
                "share_pos0_ge_0.5_all": float(np.mean(ns["pos0"] >= 0.5)),
                "max_abs_over_layer_median_max_abs_top": float(np.max(ns["max_abs"] / np.median(ns["max_abs"], 1, keepdims=True))),
            },
            "within_layer_top1pct": describe(top_ix, med, abar, ns),
            "cross_set_members": describe(mem["members"], med, abar, ns),
            "cross_set_non_members": describe(mem["non_members"], med, abar, ns),
            "cross_set_members_ge_100x": describe([ix for ix in mem["members"] if abs(abar[ix]) / med[ix[0]] >= 100], med, abar, ns),
            "outliers": outliers(p["stats"], n_up, rms["layers"], D_MODEL[m]),
            "pairs_side_J": pair_table(p["pairs"], med, abar, ns),
            "per_layer": layer_rows,
        }
    json.dump(res, open(OUT, "w"), indent=1)
    for m, d in res.items():
        print(f"== {m}: layers {d['n_upstream_layers']}, W {d['width']}")
        print("  abar:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in d["abar"].items() if k != "global_top1pct_layers"})
        print("  residual rms:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d["residual_rms"].items() if k != "rule"})
        print("  log|ā| on log rms_in: r", round(d["corr_log_median_abar_vs_log_residual_rms_in"], 3), "slope",
              round(d["slope_log_median_abar_on_log_residual_rms_in"], 3))
        print("  summary:", {k: round(v, 4) for k, v in d["summary_over_layers"].items()})
        for g in ("within_layer_top1pct", "cross_set_members", "cross_set_non_members", "cross_set_members_ge_100x"):
            print(f"  {g}:", json.dumps(d[g], default=lambda o: round(o, 3)))
        print("  outliers:", json.dumps({k: v for k, v in d["outliers"].items() if k != "residual_rms_sqrt_d_over_median_norm_by_layer"},
                                        default=lambda o: round(o, 3)))
        print("  pairs by member scale:", json.dumps(d["pairs_side_J"]["groups"], default=lambda o: round(o, 4)))


if __name__ == "__main__":
    main()
