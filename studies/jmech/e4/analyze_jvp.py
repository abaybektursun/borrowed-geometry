"""JMECH-E4 redirect analysis (Parts 4-8): RUN_DIR/{arrays,part4,part6_scores,part5_L*}.npz + meta.json -> metrics.json.
Spec: SPEC.md, section "2026-11-12 redirect".
  python analyze_jvp.py RUN_DIR [--selftest]
numpy only. Fails loud.
"""
import json
import os
import sys

import numpy as np

N_BOOT, SEED = 2000, 20261112
TOL_SUM, TOL_P8 = 1e-3, 1e-4
LENS_LO, LENS_HI, MIN_COUNTRIES = 0.8, 1.25, 6


def ci(x):
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def count_for(absvals, frac):
    """Number of largest entries needed to reach frac of the sum (absvals 1-D, nonnegative)."""
    s = np.sort(absvals)[::-1]
    c = np.cumsum(s)
    return int(np.searchsorted(c, frac * c[-1]) + 1)


def topk_set(v, k):
    if k >= len(v):                    # dry model: fewer components than k
        return set(range(len(v)))
    return set(np.argpartition(-v, k)[:k].tolist())


def rankdata(x):
    r = np.empty(len(x))
    r[np.argsort(x)] = np.arange(len(x))
    return r


def spearman(a, b):
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def longest_run(flags):
    best = cur = 0
    for f in flags:
        cur = cur + 1 if f else 0
        best = max(best, cur)
    return best


def label_gain(ratio_raw, ratio_cent, run_len):
    raw = ratio_raw >= 3
    both = raw & ((ratio_cent - 1) >= 0.5 * (ratio_raw - 1))
    if longest_run(both) >= run_len:
        return "AMPLIFIED"
    if longest_run(raw) >= run_len:
        return "AMPLIFIED-BUT-SHARED-DIRECTION"
    return "NOT AMPLIFIED"


def label_conc(f50_by_layer):
    if all(f <= 0.01 for f in f50_by_layer):
        return "CONCENTRATED"
    if all(f > 0.10 for f in f50_by_layer):
        return "DIFFUSE"
    return "INTERMEDIATE"


def label_shared(c):
    if c[0] >= 3:
        return "SHARED"
    if c[1] < 1.5:
        return "TOKEN-SPECIFIC"
    return "PARTIAL"


def analyze(run):
    z = dict(np.load(os.path.join(run, "arrays.npz")))
    meta = json.load(open(os.path.join(run, "meta.json")))
    p4 = dict(np.load(os.path.join(run, "part4.npz")))
    p6 = dict(np.load(os.path.join(run, "part6_scores.npz")))
    layers, classes, toks = meta["layers"], np.array(meta["classes"]), meta["tokens"]
    nW, nN, nL, dry = len(toks), meta["nN"], meta["nL"], meta["dry"]
    P5 = {l: dict(np.load(os.path.join(run, f"part5_L{l}.npz"))) for l in layers}
    lab_layers = [1, 2, 3] if dry else [10, 14, 18]
    lab_layers = [l for l in lab_layers if l in layers]
    out = {"meta": {k: meta[k] for k in ["model", "model_sha", "lens", "dry", "gpu", "torch", "transformers", "layers",
                                          "tokens", "classes", "nprompt", "S", "T", "wiki", "wiki_sha256",
                                          "part6_written_utc", "elapsed_s", "attn_implementation"]}}

    # ---------------- gates
    g = {"G_sum": {"pass": bool(meta["gsum_max_rel"] <= TOL_SUM), "max_rel": meta["gsum_max_rel"]}}
    s_by = {l: P5[l]["tot"].mean(0) for l in layers}                 # [nW, 4 dirs, 4 (direct, heads, neurons, full)]
    vnorm = {l: z["vnorm"][i] for i, l in enumerate(layers)}
    lens_dot = {l: z["lens_dot"][i] for i, l in enumerate(layers)}   # [nW, 4] v_w . x
    gl = {}
    for l in layers:
        r = s_by[l][:, 0, 3] / vnorm[l]
        rr = s_by[l][:, 1, 3] / vnorm[l]
        gl[str(l)] = {"pass": bool(LENS_LO <= r.mean() <= LENS_HI), "mean_ratio": float(r.mean()),
                      "ratio_by_class": {c: float(r[classes == c].mean()) for c in np.unique(classes)},
                      "min_ratio": float(r.min()), "max_ratio": float(r.max()),
                      "failing_input_rotated_mean_ratio": float(rr.mean()),
                      "failing_input_fails": bool(not (LENS_LO <= rr.mean() <= LENS_HI)),
                      "measured_vs_lens_all_dirs": {d: {"mean_measured": float(s_by[l][:, k, 3].mean()),
                                                        "mean_lens_v_dot_x": float(lens_dot[l][:, k].mean()),
                                                        "pearson_over_tokens": float(np.corrcoef(s_by[l][:, k, 3], lens_dot[l][:, k])[0, 1])}
                                                    for k, d in enumerate(meta["dirs"])}}
    g["G_lens"] = gl
    nv = int(z["valid_rule"].all(1).sum())
    g["G_valid"] = {"pass": bool(nv >= MIN_COUNTRIES), "n_countries_all4": nv}
    p8rel = float(np.abs(z["ident8"]).max() / np.abs(z["vdy8"]).max())
    g["G_part8"] = {"pass": bool(p8rel <= TOL_P8), "rel": p8rel}
    out["gates"] = g
    d = z["diag"]
    out["G_lens_diagnostic_same_position_share"] = {
        "median": float(np.median(d[..., 0] / d[..., 1])), "by_position": {str(t): float(np.median(d[:, i, :, 0] / d[:, i, :, 1]))
                                                                           for i, t in enumerate(z["tpos"])}}

    # ---------------- part 4
    pops, src = [str(x) for x in p4["pops"]], [int(x) for x in p4["src"]]
    med = np.nanmedian(p4["gnorm"], -1)
    rmed = med[pops.index("random")]
    gain = {p: med[i] / rmed for i, p in enumerate(pops)}
    opt_gain = np.median(p4["opt_norm"], -1) / rmed
    ratio_raw, ratio_cent = gain["J"] / gain["rotated"], gain["centered"] / gain["rotated"]
    win = [i for i, l in enumerate(src) if 10 <= l <= 29] if not dry else list(range(len(src)))
    run_len = 5 if not dry else 2
    reasons4 = []
    if (opt_gain[win] < 3).any():
        reasons4.append(f"optimized median gain < 3 at source layers {[src[i] for i in win if opt_gain[i] < 3]}")
    if ((gain["random2"] < 0.9) | (gain["random2"] > 1.1)).any():
        reasons4.append("random2 median gain outside [0.9, 1.1]")
    lab4 = label_gain(ratio_raw[win], ratio_cent[win], run_len)
    out["part4"] = {"source_layers": src, "a_l_mean_resid_norm": [float(p4["resid_mean_norm"][l]) for l in src],
                    "median_gain": {p: [float(x) for x in gain[p]] for p in pops},
                    "median_gain_optimized": [float(x) for x in opt_gain],
                    "ratio_raw_J_over_rotated": [float(x) for x in ratio_raw],
                    "ratio_cent_over_rotated": [float(x) for x in ratio_cent],
                    "J_population_mean_norm": [float(x) for x in p4["jmean_norm"]],
                    "label_from_ratios": lab4, "label": lab4 if not reasons4 else "DOES NOT COUNT",
                    "does_not_count_reasons": reasons4, "lstar": int(p4["lstar"]),
                    "top1pct_share_median": {"J": float(np.median(p4["share_J"])), "rotated": float(np.median(p4["share_rot"]))},
                    "csum_err": float(p4["csum_err"]), "mlp_recompute_rel": float(p4["mlp_err"])}

    # ---------------- part 5
    rng = np.random.default_rng(SEED)
    pairs = [(i, j) for i in range(nW) for j in range(i + 1, nW)]
    p5, f50, top100, conc_tab = {}, {}, {}, {}
    for l in layers:
        neu, hd = P5[l]["neu"].astype(np.float64), P5[l]["head"].astype(np.float64)   # [nW, 4, nb, nN], [nW, 4, nb, H]
        nb = neu.shape[2]
        rec = {"n_later_neurons": nb * nN, "n_later_heads": nb * hd.shape[3], "by_dir": {}}
        for k, dn in enumerate(meta["dirs"]):
            an = np.abs(neu[:, k]).reshape(nW, -1)
            ah = np.abs(hd[:, k]).reshape(nW, -1)
            n50 = np.array([count_for(an[w], 0.5) for w in range(nW)])
            n90 = np.array([count_for(an[w], 0.9) for w in range(nW)])
            h50 = np.array([count_for(ah[w], 0.5) for w in range(nW)])
            h90 = np.array([count_for(ah[w], 0.9) for w in range(nW)])
            both = np.concatenate([an, ah], 1)
            b50 = np.array([count_for(both[w], 0.5) for w in range(nW)])
            b90 = np.array([count_for(both[w], 0.9) for w in range(nW)])
            f50[(l, dn)] = n50 / (nb * nN)
            top100[(l, dn)] = [topk_set(an[w], 100) for w in range(nW)]
            tophead = [topk_set(ah[w], 32) for w in range(nW)]
            s = s_by[l][:, k]
            cls = {}
            for c in list(np.unique(classes)) + ["all"]:
                m = np.ones(nW, bool) if c == "all" else classes == c
                cls[c] = {"mean_direct": float(s[m, 0].mean()), "mean_heads": float(s[m, 1].mean()),
                          "mean_neurons": float(s[m, 2].mean()), "mean_total": float(s[m, 3].mean()),
                          "share_direct": float(s[m, 0].sum() / s[m, 3].sum()), "share_heads": float(s[m, 1].sum() / s[m, 3].sum()),
                          "share_neurons": float(s[m, 2].sum() / s[m, 3].sum()),
                          "median_neurons_50": float(np.median(n50[m])), "median_neurons_90": float(np.median(n90[m])),
                          "median_f50": float(np.median(n50[m] / (nb * nN))),
                          "median_heads_50": float(np.median(h50[m])), "median_heads_90": float(np.median(h90[m])),
                          "median_components_50_nondirect": float(np.median(b50[m])),
                          "median_components_90_nondirect": float(np.median(b90[m])),
                          "neuron_abs_sum_mean": float(an[m].sum(1).mean()), "neuron_signed_sum_mean": float(neu[m, k].sum((1, 2)).mean()),
                          "head_abs_sum_mean": float(ah[m].sum(1).mean()), "head_signed_sum_mean": float(hd[m, k].sum((1, 2)).mean()),
                          "block_profile_signed": [float(x) for x in neu[m, k].sum(2).mean(0)],
                          "block_profile_abs": [float(x) for x in np.abs(neu[m, k]).sum(2).mean(0)],
                          "block_profile_heads_signed": [float(x) for x in hd[m, k].sum(2).mean(0)]}
            ov = np.array([len(top100[(l, dn)][i] & top100[(l, dn)][j]) / 100 for i, j in pairs])
            ovh = np.array([len(tophead[i] & tophead[j]) / 32 for i, j in pairs])
            same = np.array([classes[i] == classes[j] for i, j in pairs])
            rec["by_dir"][dn] = {"by_class": cls, "top100_overlap_mean": float(ov.mean()),
                                 "top100_overlap_within_class": float(ov[same].mean()),
                                 "top100_overlap_across_class": float(ov[~same].mean()),
                                 "top100_overlap_country_pairs": float(ov[[classes[i] == classes[j] == "country" for i, j in pairs]].mean()),
                                 "top32_head_overlap_mean": float(ovh.mean()),
                                 "top32_head_overlap_within_class": float(ovh[same].mean()),
                                 "top32_head_overlap_across_class": float(ovh[~same].mean())}
            conc_tab[(l, dn)] = ov
        p5[str(l)] = rec
    # labels
    f50_med = [float(np.median(f50[(l, "lens")])) for l in lab_layers]
    lab_conc = label_conc(f50_med)
    ovl = np.stack([conc_tab[(l, "lens")] for l in lab_layers])        # [layers, pairs]
    ovr = np.stack([conc_tab[(l, "rotated")] for l in lab_layers])
    ratio = ovl.mean() / ovr.mean() if ovr.mean() > 0 else np.inf
    idx = rng.integers(0, len(pairs), (N_BOOT, len(pairs)))
    num, den = ovl.mean(0)[idx].mean(1), ovr.mean(0)[idx].mean(1)
    rb = np.where(den > 0, num / np.where(den > 0, den, 1), np.inf)
    lab_sh = label_shared(ci(rb))
    spec = {}
    tix = rng.integers(0, nW, (N_BOOT, nW))
    for l in lab_layers:
        df = f50[(l, "lens")] - f50[(l, "rotated")]
        ds = s_by[l][:, 0, 3] - s_by[l][:, 1, 3]
        cf, cs = ci(df[tix].mean(1)), ci(ds[tix].mean(1))
        spec[str(l)] = {"f50_diff_mean": float(df.mean()), "f50_diff_ci95": cf, "total_diff_mean": float(ds.mean()),
                        "total_diff_ci95": cs, "both_exclude_0": bool((cf[0] > 0 or cf[1] < 0) and (cs[0] > 0 or cs[1] < 0))}
    lab_spec = "LENS-SPECIFIC" if all(v["both_exclude_0"] for v in spec.values()) else "NOT SPECIFIC"
    gate_note = [] if g["G_sum"]["pass"] else ["G_sum failed"]
    lens_fail = [l for l in layers if not gl[str(l)]["pass"]]
    out["part5"] = {"per_layer": p5,
                    "labels": {"concentration": lab_conc if not gate_note else "DOES NOT COUNT",
                               "concentration_median_f50_by_layer": dict(zip(map(str, lab_layers), f50_med)),
                               "sharing": lab_sh if not gate_note else "DOES NOT COUNT",
                               "sharing_overlap_ratio": float(ratio), "sharing_overlap_ratio_ci95": ci(rb),
                               "sharing_overlap_lens": float(ovl.mean()), "sharing_overlap_rotated": float(ovr.mean()),
                               "specificity": lab_spec if not gate_note else "DOES NOT COUNT", "specificity_detail": spec,
                               "stamp": ("does not reproduce the lens at layers " + str(lens_fail)) if lens_fail else "G_lens passed",
                               "does_not_count_reasons": gate_note}}

    # ---------------- part 6
    S6, dists = p6["S6"], [int(x) for x in p6["dists"]]
    p6o = {}
    one_hop = {(t, x): [] for t in range(2) for x in range(2)}            # (score type, lens|rot) -> [layers, nW]
    for li, l in enumerate(layers):
        neu = np.abs(P5[l]["neu"][:, 0])                                  # [nW, nb, nN], lens direction
        rec = {}
        for di, dist in enumerate(dists):
            if np.isnan(S6[li, 0, 0, 0, di, 0]):
                continue
            cell = {}
            for ti, tn in enumerate(["gate", "up"]):
                for xi, xn in enumerate(["lens", "rotated"]):
                    sp = [spearman(S6[li, w, ti, xi, di], neu[w, dist - 1]) for w in range(nW)]
                    kk = nN // 100
                    ov = [len(topk_set(S6[li, w, ti, xi, di], kk) & topk_set(neu[w, dist - 1], kk)) / kk for w in range(nW)]
                    cell[f"{tn}_{xn}"] = {"spearman_mean": float(np.mean(sp)), "top1pct_overlap_mean": float(np.mean(ov))}
                    if dist == 1:
                        one_hop[(ti, xi)].append(ov)
            rec[str(dist)] = cell
        p6o[str(l)] = rec
    lab6 = {}
    for ti, tn in enumerate(["gate", "up"]):
        ol, orr = np.array(one_hop[(ti, 0)]).mean(0), np.array(one_hop[(ti, 1)]).mean(0)   # per token, mean over layers
        c6 = ci((ol - orr)[tix].mean(1))
        lab6[tn] = {"one_hop_overlap_lens": float(ol.mean()), "one_hop_overlap_rotated": float(orr.mean()),
                    "diff_ci95": c6, "pass": bool(ol.mean() >= 0.3 and c6[0] > 0)}
    lab_6 = "WEIGHTS-NAME-NEURONS" if any(v["pass"] for v in lab6.values()) else "NOT"
    out["part6"] = {"per_layer_distance": p6o, "label_detail": lab6,
                    "label": lab_6 if g["G_sum"]["pass"] else "DOES NOT COUNT"}

    # ---------------- part 7
    R, z7, ans_ids = z["rows7"], z["z7"], [int(x) for x in z["ans_ids7"]]
    aidx = {t: i for i, t in enumerate(ans_ids)}
    ans_tok, KS7, ndr = z["ans_tok"], meta["KS7"], meta["n_draw7"]
    key = {tuple(r): i for i, r in enumerate(R.tolist())}
    allv = [int(x) for x in z["allv"]]

    def quantities(kk, dr):
        """mean over countries / relations (and targets for m): d margin, d lens logit, d lens rank, swap m (abl), swap m base."""
        dm, dll, dlr, ms, mb = [], [], [], [], []
        for s in allv:
            for A in range(4):
                b0, i0 = key[(s, -1, -1, -1, A)], key[(s, kk, dr, -1, A)]
                dm.append(z["margin7"][i0] - z["margin7"][b0])
                dll.append(z["lenslogit7"][i0] - z["lenslogit7"][b0])
                dlr.append(float(z["lensrank7"][i0]) - float(z["lensrank7"][b0]))
                for t in allv:
                    if t == s:
                        continue
                    hi, lo = aidx[ans_tok[t, A]], aidx[ans_tok[s, A]]
                    if hi == lo:
                        continue
                    j0, j1 = key[(s, -1, -1, t, A)], key[(s, kk, dr, t, A)]
                    mb.append(z7[j0, hi] - z7[j0, lo] - (z7[b0, hi] - z7[b0, lo]))
                    ms.append(z7[j1, hi] - z7[j1, lo] - (z7[i0, hi] - z7[i0, lo]))
        return np.array([np.mean(dm), np.mean(dll), np.mean(dlr), np.mean(ms), np.mean(mb)])

    base = []
    for s in allv:
        b0 = key[(s, -1, -1, -1, 0)]
        base.append((float(z["lenslogit7"][b0]), int(z["lensrank7"][b0])))
    p7 = {"unablated": {"mean_margin": float(np.mean([z["margin7"][key[(s, -1, -1, -1, A)]] for s in allv for A in range(4)])),
                        "mean_lens_logit_L22": float(np.mean([b[0] for b in base])),
                        "median_lens_rank_L22": float(np.median([b[1] for b in base])),
                        "mean_swap_m": float(quantities(0, -1)[4])}, "by_k": {}}
    names = ["d_margin", "d_lens_logit", "d_lens_rank", "swap_m_ablated", "swap_m_unablated"]
    for kk, k in enumerate(KS7):
        top = quantities(kk, -1)
        rnd = np.stack([quantities(kk, dr) for dr in range(ndr)])
        p7["by_k"][str(k)] = {n: {"top": float(top[i]), "random_mean": float(rnd[:, i].mean()),
                                  "random_p2.5": float(np.percentile(rnd[:, i], 2.5)),
                                  "random_p97.5": float(np.percentile(rnd[:, i], 97.5))} for i, n in enumerate(names)}
    vocab = {int(k): v for k, v in meta["vocab"].items()}
    t5 = lambda i: [[vocab[int(a)], round(float(p), 4)] for a, p in zip(z["ti7"][i], z["tp7"][i])]
    samples = {}
    kk = len(KS7) - 1
    for s in allv:
        for A in range(4):
            i0, b0 = key[(s, kk, -1, -1, A)], key[(s, -1, -1, -1, A)]
            kept = int(z["ti7"][i0, 0]) == int(ans_tok[s, A])
            nm = "answer_kept_top1" if kept else "answer_lost_top1"
            if nm not in samples:
                samples[nm] = {"prompt": meta["prompts_d1"][s * 4 + A], "ablation": f"top-{KS7[kk]} neurons for {meta['countries'][s]}",
                               "clean_top5": t5(b0), "ablated_top5": t5(i0),
                               "margin_clean": float(z["margin7"][b0]), "margin_ablated": float(z["margin7"][i0])}
    p7["samples"] = samples
    out["part7"] = p7 if g["G_valid"]["pass"] or dry else {"label": "DOES NOT COUNT (G_valid)", **p7}

    # ---------------- part 8
    n8 = z["neu8"].astype(np.float64)
    h8 = z["head8"].astype(np.float64)
    pairs8 = z["pairs8"]
    l10 = meta["L7"]
    neu10 = np.abs(P5[l10]["neu"].astype(np.float64)).reshape(nW, 4, -1)
    cidx = {c: meta["tokens"].index(" " + c) for c in meta["countries"]}
    a8 = np.abs(n8).reshape(len(n8), -1)
    c50 = np.array([count_for(r, 0.5) for r in a8])
    c90 = np.array([count_for(r, 0.9) for r in a8])
    hc50 = np.array([count_for(r, 0.5) for r in np.abs(h8).reshape(len(h8), -1)])
    ovs, ovt, ovr8 = [], [], []
    for i, (s, t, A) in enumerate(pairs8):
        top = topk_set(a8[i], 100)
        ovs.append(len(top & topk_set(neu10[cidx[meta["countries"][s]], 0], 100)) / 100)
        ovt.append(len(top & topk_set(neu10[cidx[meta["countries"][t]], 0], 100)) / 100)
        ovr8.append(len(top & topk_set(neu10[cidx[meta["countries"][s]], 1], 100)) / 100)
    act8 = z["actual8"]
    out["part8"] = {"n_swaps": int(len(pairs8)), "n_later_neurons": int(a8.shape[1]),
                    "neurons_50_median": float(np.median(c50)), "neurons_90_median": float(np.median(c90)),
                    "heads_50_median": float(np.median(hc50)),
                    "overlap_top100_with_part5_lens_s": float(np.mean(ovs)),
                    "overlap_top100_with_part5_lens_t": float(np.mean(ovt)),
                    "overlap_top100_with_part5_rotated_s": float(np.mean(ovr8)),
                    "mean_actual_d_logit_diff": float(act8[:, 0].mean()), "mean_frozen_readout_dz": float(act8[:, 1].mean()),
                    "mean_sum_of_terms": float(act8[:, 2].mean()),
                    "sum_terms_vs_frozen_readout_pearson": float(np.corrcoef(act8[:, 2], act8[:, 1])[0, 1]),
                    "exact_block_normed_sum_vs_frozen_readout_max_abs": float(np.abs(z["blockexact8"].sum((1, 2)) - act8[:, 1]).max()),
                    "neuron_share_of_terms": float(n8.sum() / act8[:, 2].sum()),
                    "linearized_vs_exact_mlp_block_mean_abs_gap": float(np.abs(z["vdy8"] - z["blockexact8"][..., 0]).mean()),
                    "block_profile_neurons_mean": [float(x) for x in n8.sum(2).mean(0)],
                    "block_profile_heads_mean": [float(x) for x in h8.sum(2).mean(0)]}
    return out, meta


def selftest(out, meta):
    res = {}
    if meta["dry"]:
        res["G_sum_norm_free_min_rel"] = meta["gsum_naive_min_rel"]
        assert meta["gsum_naive_min_rel"] > TOL_SUM, meta["gsum_naive_min_rel"]
        res["G_lens_random_lens"] = {l: v["mean_ratio"] for l, v in out["gates"]["G_lens"].items()}
        assert not any(v["pass"] for v in out["gates"]["G_lens"].values()), out["gates"]["G_lens"]
        res["G_valid_random_model"] = out["gates"]["G_valid"]
        assert not out["gates"]["G_valid"]["pass"]
        res["G_part8_shuffled"] = meta["part8_broken_identity_rel"]
        assert meta["part8_broken_identity_rel"] > TOL_P8
        res["finite_difference"] = [meta["dry_fd_rel"], meta["dry_fd_broken_rel"]]
    assert all(v["failing_input_fails"] for v in out["gates"]["G_lens"].values()), "rotated direction passed G_lens"
    assert count_for(np.array([5, 3, 1, 1.0]), 0.5) == 1 and count_for(np.ones(100), 0.9) == 90
    assert label_conc([0.005, 0.01, 0.002]) == "CONCENTRATED" and label_conc([0.2, 0.11, 0.5]) == "DIFFUSE"
    assert label_conc([0.005, 0.2, 0.002]) == "INTERMEDIATE"
    assert label_shared([3.1, 5]) == "SHARED" and label_shared([0.5, 1.4]) == "TOKEN-SPECIFIC" and label_shared([1, 4]) == "PARTIAL"
    assert abs(spearman(np.arange(10.0), np.arange(10.0) ** 3) - 1) < 1e-12
    res["labels"] = "count_for, label_conc, label_shared, spearman gave the expected values on hand-built cases"
    print("selftest passed:", json.dumps(res, default=str))
    return res


def main():
    run = sys.argv[1]
    out, meta = analyze(run)
    if "--selftest" in sys.argv:
        out["selftest"] = selftest(out, meta)
    json.dump(out, open(os.path.join(run, "metrics.json"), "w"), indent=1)
    print("gates:", json.dumps({k: v for k, v in out["gates"].items() if k != "G_lens"}),
          {l: (v["pass"], round(v["mean_ratio"], 3), round(v["failing_input_rotated_mean_ratio"], 3)) for l, v in out["gates"]["G_lens"].items()})
    print("G_lens diagnostic:", out["G_lens_diagnostic_same_position_share"])
    p4 = out["part4"]
    print(f"part4 {p4['label']} ({p4['label_from_ratios']}) {p4['does_not_count_reasons']} l*={p4['lstar']} share {p4['top1pct_share_median']}")
    print("part5 labels:", json.dumps(out["part5"]["labels"])[:1500])
    for l, r in out["part5"]["per_layer"].items():
        for dn, v in r["by_dir"].items():
            a = v["by_class"]["all"]
            print(f"  L{l} {dn:8} total {a['mean_total']:+8.3f} direct {a['share_direct']:+.2f} heads {a['share_heads']:+.2f} "
                  f"neurons {a['share_neurons']:+.2f} n50 {a['median_neurons_50']:.0f} n90 {a['median_neurons_90']:.0f} "
                  f"f50 {a['median_f50']:.4f} h50 {a['median_heads_50']:.0f} ov100 {v['top100_overlap_mean']:.3f}")
    print("part6:", out["part6"]["label"], json.dumps(out["part6"]["label_detail"]))
    print("part7:", json.dumps(out["part7"]["unablated"]), json.dumps(out["part7"]["by_k"])[:1200])
    print("part8:", json.dumps(out["part8"])[:1200])


if __name__ == "__main__":
    main()
