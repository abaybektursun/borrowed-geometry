"""JMECH-2 analysis: RUN_DIR/arrays.npz + meta.json -> RUN_DIR/metrics.json and a printed summary.
Spec: studies/jmech/SPEC2.md (frozen). Gates and labels implemented as registered.
  python analyze.py RUN_DIR             writes RUN_DIR/metrics.json
  python analyze.py RUN_DIR --selftest  also feeds each gate and label rule an input that must fail or flip it
numpy only. Fails loud.
"""
import json
import os
import sys

import numpy as np

N_BOOT, SEED, N_DIP_SIM = 2000, 20261112, 2000
SELF_TOL, COMPLETE_MIN, EDGE_TOL, REPRO_TOL, CAT_N, CAT_BAND = 1e-3, 0.7, 0.2, 0.01, 6, 0.5
LOC_F, LOC_RAND, DIFF_F, W_HALF, READ_HI, READ_LO, SHARED_MIN = 0.7, 0.2, 0.5, 0.5, 0.7, 0.3, 0.7
ROUTE_TOL, SKIP_TOL, SAME_TOL = 1e-3, 1e-3, 1e-4
TEXT14_RUN2, N14_RUN2, BAND14_RUN2 = 16.833171844482422, 540, 15.310091018676758   # run2 metrics.json
JMECH1_POOLED_R = 0.57
RUN2_D1 = {  # run2 arrays.npz valid[0], answer[0] decoded: the term set G_repro must reproduce
    "France": ([" Paris", " French", " Europe", " Euro"], [1, 1, 1, 1]),
    "Germany": ([" Berlin", " German", " Europe", " Euro"], [1, 1, 1, 1]),
    "Italy": ([" Rome", " Italian", " Europe", " Euro"], [1, 1, 1, 1]),
    "China": ([" Beijing", " Mandarin", " Asia", " yuan"], [1, 1, 1, 1]),
    "Japan": ([" Tokyo", " Japanese", " Asia", " yen"], [1, 1, 1, 1]),
    "Brazil": ([" Bras", " Portuguese", " South", " real"], [1, 1, 1, 1]),
    "Spain": ([" Madrid", " Spanish", " Europe", " Euro"], [1, 1, 1, 1]),
    "India": ([" New", " Hindi", " Asia", " Indian"], [1, 1, 1, 0]),
    "Russia": ([" Moscow", " Russian", " Asia", " Russian"], [1, 1, 1, 0]),
    "Egypt": ([" Cairo", " Arabic", " Africa", " Egyptian"], [1, 1, 1, 0]),
    "Canada": ([" Ottawa", " English", " North", " Canadian"], [1, 1, 1, 0]),
    "Turkey": ([" Ankara", " Turkish", " Asia", " Turkish"], [1, 1, 1, 0]),
    "Sweden": ([" Stockholm", " Swedish", " Europe", " Swedish"], [1, 1, 1, 0]),
    "Greece": ([" Athens", " Greek", " Europe", " euro"], [1, 1, 1, 1])}


class Cat:
    def __init__(self, z, meta, k):
        d = meta["categories"][k]
        self.key, self.rels, self.names, self.sel = k, d["rels"], d["selected"], np.array(d["sel_idx"])
        self.clean_all, self.valid_all, self.answer_all = z[f"{k}_clean_all"], z[f"{k}_valid_all"], z[f"{k}_answer_all"]
        self.clean, self.valid, self.answer = (x[self.sel] for x in (self.clean_all, self.valid_all, self.answer_all))
        self.disc, self.held = z[f"{k}_disc"], z[f"{k}_held"]
        self.nE = len(self.names)
        self.d = d


# ------------------------------------------------------------------ terms
def terms(delta, items, valid, answer, text=False):
    """delta [..., nI, nT] -> m [..., nI, nRel] = delta[ans(t,B)] - delta[ans(s,B)], in-context and off-context masks.
    A term counts if (s,A), (s,B), (t,B) valid and ans(t,B) != ans(s,B); text terms also need (t,A) valid."""
    s, t, a = items.T
    at, as_ = answer[t], answer[s]
    ar = np.arange(len(s))[:, None]
    m = delta[..., ar, at] - delta[..., ar, as_]
    ok = valid[s, a][:, None] & valid[s] & valid[t] & (at != as_)
    if text:
        ok = ok & valid[t, a][:, None]
    eye = np.arange(at.shape[1])[None] == a[:, None]
    return m, ok & eye, ok & ~eye


def delta_of(lo, items, C):
    return lo - C.clean[items[:, 0], items[:, 2]]


def text_delta(items, clean):
    return clean[items[:, 1], items[:, 2]] - clean[items[:, 0], items[:, 2]]


def masked_mean(m, mask):
    return (m * mask).sum((-1, -2)) / mask.sum()


def pair_sums(m, mask, items, nE):
    """Per unordered pair sums of the masked terms: [..., nU] (both orders of a pair move together)."""
    v = (m * mask).sum(-1)
    uid = np.minimum(items[:, 0], items[:, 1]) * nE + np.maximum(items[:, 0], items[:, 1])
    uniq, u = np.unique(uid, return_inverse=True)
    flat = v.reshape(-1, v.shape[-1])
    return np.stack([np.bincount(u, w, len(uniq)) for w in flat]).reshape(*v.shape[:-1], len(uniq))


def boot_weights(nU):
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, nU, (N_BOOT, nU))
    return np.stack([np.bincount(r, minlength=nU) for r in idx]).astype(float)


def ratio_ci(num, den):
    """num, den: per-pair sums [nU]. Point ratio and 95% bootstrap interval over pairs."""
    W = boot_weights(len(num))
    rb = (W @ num) / (W @ den)
    return float(num.sum() / den.sum()), [float(np.percentile(rb, 2.5)), float(np.percentile(rb, 97.5))]


# ------------------------------------------------------------------ gates
def g_self(max_abs):
    return {"pass": bool(max_abs <= SELF_TOL), "max_abs_logit_change": float(max_abs)}


def g_complete(m_all_in, text_in):
    r = m_all_in / text_in
    return {"pass": bool(r >= COMPLETE_MIN), "m_all_in": float(m_all_in), "text_in": float(text_in), "ratio": float(r)}


def g_edge(m_self, m_later, m_both):
    """Per layer arrays; the gate is read at the layer with the largest |m_both| (most power)."""
    L = int(np.argmax(np.abs(m_both)))
    rel = abs(m_self[L] + m_later[L] - m_both[L]) / abs(m_both[L])
    return {"pass": bool(rel <= EDGE_TOL), "layer": L, "m_self": float(m_self[L]), "m_later": float(m_later[L]),
            "m_both": float(m_both[L]), "rel_err": float(rel)}


def g_repro(text14, n14, same_terms):
    rel = text14 / TEXT14_RUN2 - 1
    return {"pass": bool(abs(rel) <= REPRO_TOL and same_terms), "text_in": float(text14), "n_in": int(n14),
            "run2": TEXT14_RUN2, "rel_diff": float(rel), "same_term_set_as_run2": bool(same_terms)}


def g_cat(n_valid, band_in, text_in):
    r = band_in / text_in
    return {"pass": bool(n_valid >= CAT_N and r >= CAT_BAND), "n_valid_all": int(n_valid), "band_in": float(band_in),
            "text_in": float(text_in), "band_over_text": float(r)}


def verdict(label, gates):
    failed = [k for k, g in gates.items() if not g["pass"]]
    return label if not failed else f"DOES NOT COUNT (failed: {', '.join(failed)}); frozen rule alone gives {label}"


# ------------------------------------------------------------------ labels
def loc_label(F32, rand975_32, F128):
    if F32 >= LOC_F and rand975_32 <= LOC_RAND:
        return "LOCALIZED"
    if F128 < DIFF_F:
        return "DIFFUSE"
    return "INTERMEDIATE"


def w_label(Fw, rand975, F32):
    return "NAMED" if (Fw > rand975 and Fw >= W_HALF * F32) else "NOT NAMED"


def lens_label(fit, ident, rot):
    """each: (point, [lo, hi])"""
    ok = fit[0] > ident[0] and fit[0] > rot[0] and fit[1][0] > ident[1][1] and fit[1][0] > rot[1][1]
    return "LENS ADDS" if ok else "NO ADDITION"


def read_label(r_lens, r_off):
    if r_lens >= READ_HI and r_off <= READ_LO:
        return "IN-PLANE"
    if r_off >= READ_HI and r_lens <= READ_LO:
        return "OFF-PLANE"
    return "BOTH"


def shared_label(F_cty, F_own, rand975):
    if F_cty >= SHARED_MIN * F_own:
        return "SHARED"
    if F_cty <= rand975:
        return "SEPARATE"
    return "PARTIAL"


# ------------------------------------------------------------------ Hartigan's dip (port of AS 217 / R diptest C code)
def dip_stat(x):
    x = np.sort(np.asarray(x, float))
    n = len(x)
    if n < 2 or x[0] == x[-1]:
        return 0.5 / n
    x = np.concatenate([[0.0], x])                                   # 1-indexed
    mn, mj = np.zeros(n + 1, int), np.zeros(n + 1, int)
    mn[1] = 1
    for j in range(2, n + 1):
        mn[j] = j - 1
        while True:
            a, b = mn[j], mn[mn[j]]
            if a == 1 or (x[j] - x[a]) * (a - b) < (x[a] - x[b]) * (j - a):
                break
            mn[j] = b
    mj[n] = n
    for k in range(n - 1, 0, -1):
        mj[k] = k + 1
        while True:
            a, b = mj[k], mj[mj[k]]
            if a == n or (x[k] - x[a]) * (a - b) < (x[a] - x[b]) * (k - a):
                break
            mj[k] = b
    low, high, dip = 1, n, 1.0
    gcm, lcm = np.zeros(n + 2, int), np.zeros(n + 2, int)
    while True:
        ic, gcm[1] = 1, high
        while gcm[ic] > low:
            ic += 1
            gcm[ic] = mn[gcm[ic - 1]]
        l_gcm = ic
        ic, lcm[1] = 1, low
        while lcm[ic] < high:
            ic += 1
            lcm[ic] = mj[lcm[ic - 1]]
        l_lcm = ic
        ig, ih, ix, iv, d = l_gcm, l_lcm, l_gcm - 1, 2, 0.0
        if l_gcm != 2 or l_lcm != 2:
            while True:
                gx, lv = gcm[ix], lcm[iv]
                if gx > lv:
                    g1 = gcm[ix + 1]
                    dx = (lv - g1 + 1) - (x[lv] - x[g1]) * (gx - g1) / (x[gx] - x[g1])
                    iv += 1
                    if dx >= d:
                        d, ig, ih = dx, ix + 1, iv - 1
                else:
                    l1 = lcm[iv - 1]
                    dx = (x[gx] - x[l1]) * (lv - l1) / (x[lv] - x[l1]) - (gx - l1 - 1)
                    ix -= 1
                    if dx >= d:
                        d, ig, ih = dx, ix + 1, iv
                ix, iv = max(ix, 1), min(iv, l_lcm)
                if gcm[ix] == lcm[iv]:
                    break
        else:
            d = 1.0
        if d < dip:
            break
        dip_l = 0.0
        for j in range(ig, l_gcm):
            mt, jb, je = 1.0, gcm[j + 1], gcm[j]
            if je - jb > 1 and x[je] != x[jb]:
                c = (je - jb) / (x[je] - x[jb])
                jj = np.arange(jb, je + 1)
                mt = max(mt, float(((jj - jb + 1) - (x[jj] - x[jb]) * c).max()))
            dip_l = max(dip_l, mt)
        dip_u = 0.0
        for j in range(ih, l_lcm):
            mt, jb, je = 1.0, lcm[j], lcm[j + 1]
            if je - jb > 1 and x[je] != x[jb]:
                c = (je - jb) / (x[je] - x[jb])
                jj = np.arange(jb, je + 1)
                mt = max(mt, float(((x[jj] - x[jb]) * c - (jj - jb - 1)).max()))
            dip_u = max(dip_u, mt)
        dip = max(dip, dip_l, dip_u)
        if low == gcm[ig] and high == lcm[ih]:
            break
        low, high = gcm[ig], lcm[ih]
    return dip / (2 * n)


def dip_test(x):
    """Dip and p-value against uniform samples of the same size (N_DIP_SIM simulations, fixed seed)."""
    d = dip_stat(x)
    rng = np.random.default_rng(SEED)
    sims = np.array([dip_stat(rng.uniform(size=len(x))) for _ in range(N_DIP_SIM)])
    return {"dip": float(d), "p_value": float((sims >= d).mean()), "n": int(len(x)), "n_sim": N_DIP_SIM}


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)).astype(float), np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


# ------------------------------------------------------------------ per-category pieces
def joint_table(z, meta, C):
    names = meta[f"{C.key}_configs"]["names"]
    lo = z[f"{C.key}_joint"]
    m, inm, offm = terms(delta_of(lo, C.held, C), C.held, C.valid, C.answer)
    S = pair_sums(m, inm, C.held, C.nE)                                # [nConf, nU]
    So = pair_sums(m, offm, C.held, C.nE)
    mean_in = masked_mean(m, inm)
    mean_off = masked_mean(m, offm)
    return names, S, So, mean_in, mean_off, inm.sum(), offm.sum()


def F_of(names, S, name, ref="all"):
    return ratio_ci(S[names.index(name)], S[names.index(ref)])


def rand_p975(names, S, prefix, n_rand):
    vals = [S[names.index(f"{prefix}_{i}")].sum() / S[names.index("all")].sum() for i in range(n_rand)]
    return float(np.percentile(vals, 97.5)), [float(v) for v in vals]


def common_gates(z, meta, C, names, S):
    out = {}
    s, a = C.held[:, 0], C.held[:, 2]
    clean = C.clean[s, a]
    lo = z[f"{C.key}_joint"]
    selfs = [n for n in names if n.endswith("_self")]
    mx = max(float(np.abs(lo[names.index(n)] - clean).max()) for n in selfs)
    if C.key == "cty":
        mx = max(mx, float(np.abs(z["cty_gself1"] - C.clean[C.disc[:, 0], C.disc[:, 2]][None]).max()))
    out["G_self"] = g_self(mx)
    out["G_self"]["configs"] = selfs + (["one random head per layer (discovery)"] if C.key == "cty" else [])
    mt, inm, _ = terms(text_delta(C.held, C.clean), C.held, C.valid, C.answer, text=True)
    ma, inm2, _ = terms(delta_of(lo[names.index("all")], C.held, C), C.held, C.valid, C.answer, text=True)
    out["G_complete"] = g_complete(masked_mean(ma, inm2), masked_mean(mt, inm))
    edge = z[f"{C.key}_edge"]                                          # [3, nL, nI, nT]
    me = np.array([[masked_mean(*terms(delta_of(edge[q, L], C.disc, C), C.disc, C.valid, C.answer)[:2])
                    for L in range(edge.shape[1])] for q in range(3)])
    out["G_edge"] = g_edge(*me)
    out["G_edge"]["per_layer"] = {"self": me[0].tolist(), "later": me[1].tolist(), "both": me[2].tolist()}
    return out


def F_curve(meta, names, S, prefix_top, prefix_rand, n_rand):
    out = {}
    for k in meta["K"]:
        F, ci = F_of(names, S, f"{prefix_top}{k}")
        rec = {"F": F, "ci95": ci}
        if prefix_rand is not None:
            p, vals = rand_p975(names, S, f"{prefix_rand}{k}", n_rand)
            rec.update({"rand_p97.5": p, "rand_mean": float(np.mean(vals))})
        out[k] = rec
    return out


# ------------------------------------------------------------------ main analysis
def analyze(z, meta):
    K, kmain, kdiff, nL, nH, n_rand = meta["K"], meta["kmain"], meta["kdiff"], meta["nL"], meta["nH"], meta["n_rand"]
    out = {"meta": {k: meta[k] for k in ["model", "model_sha", "lens", "dry", "fail", "dtype", "attn_implementation",
                                          "gpu", "torch", "transformers", "K", "kmain", "kdiff", "weights_scores"]}}
    C = Cat(z, meta, "cty")

    # ---------------- G_repro on the 14 JMECH-1 countries (all ordered pairs, D1)
    n14 = len(C.d["candidates"])
    it14 = np.array([(s, t, a) for s in range(n14) for t in range(n14) if s != t for a in range(len(C.rels))])
    m14, in14, _ = terms(text_delta(it14, C.clean_all), it14, C.valid_all, C.answer_all, text=True)
    toks = C.d["answer_tokens"]
    got = {c: ([toks[j] for j in C.answer_all[i]], C.valid_all[i].astype(int).tolist())
           for i, c in enumerate(C.d["candidates"])}
    same = got == {c: (v[0], v[1]) for c, v in RUN2_D1.items()}
    gates = {"G_repro": g_repro(masked_mean(m14, in14), in14.sum(), same)}
    # band arm instrument check against run2 (14 countries, D1, text terms)
    bp = z["cty_band_pairs"]
    itb = np.array([(s, t, a) for s, t in bp for a in range(len(C.rels))])
    bd = (z["cty_band"][:, :, 0] - C.clean_all[bp[:, 0]]).reshape(-1, C.clean_all.shape[-1])
    mb, inb, _ = terms(bd, itb, C.valid_all, C.answer_all, text=True)
    out["band_instrument_check"] = {
        "band_in_14_countries": float(masked_mean(mb, inb)), "run2_band_D1_in_on_text_terms": BAND14_RUN2,
        "identity_arm_max_abs": float(np.abs(z["cty_band"][:, :, 1] - C.clean_all[bp[:, 0]]).max())}

    names, S, So, mean_in, mean_off, n_in, n_off = joint_table(z, meta, C)
    gates.update(common_gates(z, meta, C, names, S))
    ck = meta["checks"]
    route = ck["route_i_vs_ii"]
    gates["route_check"] = {"pass": bool(all(r["max_abs_diff_route_i_vs_ii"] <= ROUTE_TOL and
                                             r["max_abs_change_vs_clean"] >= 10 * r["max_abs_diff_route_i_vs_ii"]
                                             for r in route)), "heads": route}
    gates["layer_skip_check"] = {"pass": bool(ck["layer_skip_max_abs_logit_diff"] <= SKIP_TOL),
                                 "max_abs_logit_diff": ck["layer_skip_max_abs_logit_diff"]}
    out["checks"] = {"value_same_across_templates_max_rel": C.d["value_same_max_rel"],
                     "value_same_pass": bool(C.d["value_same_max_rel"] <= SAME_TOL),
                     "donor_recompute_max_abs": C.d["donor_recompute_max_abs"], "partF": meta["partF"]}
    out["gates_countries"] = gates

    # ---------------- part A: screen
    scr = z["cty_screen"]
    m, inm, offm = terms(delta_of(scr, C.disc, C), C.disc, C.valid, C.answer)
    h_in, h_off = masked_mean(m, inm), masked_mean(m, offm)          # [nHT]
    order = np.argsort(-h_in, kind="stable")
    assert order[:max(K)].tolist() == meta["cty_top_order"], "top-k order differs between run and analysis"
    ma, ia, oa = terms(delta_of(z["cty_all_disc"], C.disc, C), C.disc, C.valid, C.answer)
    all_disc_in, all_disc_off = masked_mean(ma, ia), masked_mean(ma, oa)
    out["screen"] = {"n_in_terms": int(inm.sum()), "n_off_terms": int(offm.sum()),
                     "m_all_discovery": {"in": float(all_disc_in), "off": float(all_disc_off)},
                     "sum_of_single_head_in_effects": float(h_in.sum())}
    top = []
    for h in order[:kmain]:
        top.append({"layer": int(h // nH), "head": int(h % nH), "in": float(h_in[h]), "off": float(h_off[h]),
                    "off_over_in": float(h_off[h] / h_in[h])})
    out["top_heads"] = top
    out["top_heads_per_layer"] = np.bincount(order[:kmain] // nH, minlength=nL).tolist()
    att = z["cty_attnE"]                                               # [nE, nCtx, nL, nH, Tmax]
    E = meta["entity_pos"]
    out["top5_attention_to_entity"] = []
    for h in order[:5]:
        L, H = int(h // nH), int(h % nH)
        rec = {"layer": L, "head": H, "by_context": {}}
        for ai, r in enumerate(C.rels):
            tk = C.d["prompt_tokens"][ai]
            w = att[:, ai, L, H, :len(tk)].mean(0)
            rec["by_context"][r] = [[q, tk[q], round(float(w[q]), 4)] for q in range(E, len(tk))]
        out["top5_attention_to_entity"].append(rec)

    # ---------------- part B / H_loc
    curve = F_curve(meta, names, S, "top", "rand", n_rand)
    out["F_curve_top"] = curve
    out["m_all_held"] = {"in": float(mean_in[names.index("all")]), "off": float(mean_off[names.index("all")]),
                         "n_in": int(n_in), "n_off": int(n_off)}
    out["m_joint_held_abs"] = {k: {"in": float(mean_in[names.index(f"top{k}")]),
                                   "off": float(mean_off[names.index(f"top{k}")])} for k in K}
    core = {g: gates[g] for g in ["G_self", "G_complete", "G_edge", "G_repro", "route_check", "layer_skip_check"]}
    lab = loc_label(curve[kmain]["F"], curve[kmain]["rand_p97.5"], curve[kdiff]["F"])
    out["H_loc"] = {"F_kmain": curve[kmain], "F_kdiff": curve[kdiff], "label_rule": lab, "label": verdict(lab, core)}

    # ---------------- part C / H_w, H_lens
    wc = {n: F_curve(meta, names, S, f"w_{n}", None, n_rand) for n in meta["w_names"]}
    pw, vw = rand_p975(names, S, f"randw{kmain}", n_rand)
    Fw = wc["fit"][kmain]["F"]
    lab = w_label(Fw, pw, curve[kmain]["F"])
    sp = {n: spearman(z[f"w_{n}"].ravel(), h_in) for n in meta["w_names"]}
    out["H_w"] = {"F_w_fit_kmain": wc["fit"][kmain], "rand_matched_to_w_fit_p97.5": pw,
                  "rand_matched_to_w_fit_mean": float(np.mean(vw)), "F_top_kmain": curve[kmain]["F"],
                  "rand_matched_to_screen_top_p97.5": curve[kmain]["rand_p97.5"], "spearman_score_vs_screen_in": sp,
                  "F_curves_weights": wc, "label_rule": lab, "label": verdict(lab, core)}
    fit, ide, rot = (tuple(F_of(names, S, f"w_{n}{kmain}")) for n in ["fit", "id", "rot"])
    lab = lens_label(fit, ide, rot)
    out["H_lens"] = {"fit": fit, "identity": ide, "rotated": rot, "paper_criterion": tuple(F_of(names, S, f"w_paper{kmain}")),
                     "label_rule": lab, "label": verdict(lab, core)}
    wtop = {n: np.argsort(-z[f"w_{n}"].ravel(), kind="stable")[:kmain] for n in meta["w_names"]}
    out["H_w"]["overlap_with_screen_top"] = {n: int(len(set(v.tolist()) & set(order[:kmain].tolist()))) for n, v in wtop.items()}

    # ---------------- part D / H_read
    T_ = S[names.index(f"top{kmain}")]
    rl = ratio_ci(S[names.index(f"top{kmain}_lens")], T_)
    ro = ratio_ci(S[names.index(f"top{kmain}_off")], T_)
    rn = ratio_ci(S[names.index(f"top{kmain}_offn")], T_)
    lab = read_label(rl[0], ro[0])
    dn = z["cty_dnorm"]                                                # [4, nE, nE, nL]
    offd = ~np.eye(C.nE, dtype=bool)
    out["H_read"] = {"lens_over_text": rl, "off_over_text": ro, "offn_over_text_exploratory": rn,
                     "m_in_abs": {k: float(mean_in[names.index(f"top{kmain}{s}")]) for k, s in
                                  [("text", ""), ("lens", "_lens"), ("off", "_off"), ("offn", "_offn")]},
                     "donor_distance_median_by_layer": {k: np.median(dn[i][offd], 0).tolist() for i, k in
                                                        enumerate(["text", "lens", "off", "offn"])},
                     "label_rule": lab, "label": verdict(lab, core)}
    Dh = z["cty_Dhead"]                                                # [4 donors, kmain, nI, nT]
    md, idm, _ = terms(delta_of(Dh, C.held, C), C.held, C.valid, C.answer)
    mh = masked_mean(md, idm)                                          # [4, kmain]
    out["H_read"]["per_head"] = [{"layer": int(h // nH), "head": int(h % nH), "text": float(mh[0, i]),
                                  "lens": float(mh[1, i]), "off": float(mh[2, i]), "offn": float(mh[3, i])}
                                 for i, h in enumerate(meta["cty_Dhead"]["heads"])]

    # ---------------- H_split
    F_head = h_in / all_disc_in
    p1, v1 = rand_p975(names, S, "rand1", n_rand)
    above = F_head > p1
    ratios = (h_off / h_in)[above]
    bins = np.round(np.arange(-1.0, 2.01, 0.1), 2)
    hist = np.histogram(np.clip(ratios, -1.0, 2.0), bins=bins)[0].tolist() if len(ratios) else []
    rat_top = (h_off / h_in)[order[:kdiff]]
    out["H_split"] = {"floor_rule": "per-head F on discovery (m_in(head) / m_all_in(discovery)) above the 97.5th "
                                    "percentile of the k=1 layer-matched random heads' F (held-out)",
                      "floor_F": p1, "n_heads_above": int(above.sum()), "ratios_above_floor": ratios.tolist(),
                      "median_ratio_above_floor": float(np.median(ratios)) if len(ratios) else None,
                      "pooled_all_heads_off_over_in_discovery": float(all_disc_off / all_disc_in),
                      "jmech1_pooled": JMECH1_POOLED_R, "hist_bins": bins.tolist(), "hist_counts": hist,
                      "dip_above_floor": dip_test(ratios) if len(ratios) >= 4 else "fewer than 4 heads",
                      "dip_top_kdiff_secondary": dip_test(rat_top), "label": "none (reported, no label)"}

    # ---------------- part E / H_shared
    out["transfer"] = {}
    for key in [k for k in meta["categories"] if k != "cty"]:
        Ck = Cat(z, meta, key)
        nk, Sk, Sok, mik, mok, nik, nok = joint_table(z, meta, Ck)
        gk = common_gates(z, meta, Ck, nk, Sk)
        bp = z[f"{key}_band_pairs"]
        itb = np.array([(s, t, a) for s, t in bp for a in range(len(Ck.rels))])
        bdk = (z[f"{key}_band"][:, :, 0] - Ck.clean_all[bp[:, 0]]).reshape(-1, Ck.clean_all.shape[-1])
        mbk, inbk, _ = terms(bdk, itb, Ck.valid_all, Ck.answer_all, text=True)
        mtk, intk, _ = terms(text_delta(itb, Ck.clean_all), itb, Ck.valid_all, Ck.answer_all, text=True)
        gk["G_cat"] = g_cat(Ck.d["n_valid_all"], masked_mean(mbk, inbk), masked_mean(mtk, intk))
        gk["G_cat"]["band_identity_arm_max_abs"] = float(np.abs(z[f"{key}_band"][:, :, 1] - Ck.clean_all[bp[:, 0]]).max())
        own = F_curve(meta, nk, Sk, "top", "rand", n_rand)
        cty = F_curve(meta, nk, Sk, "cty", None, n_rand)
        pc, vc = rand_p975(nk, Sk, f"randcty{kmain}", n_rand)
        lab = shared_label(cty[kmain]["F"], own[kmain]["F"], pc)
        scr_k = z[f"{key}_screen"]
        mk_, ik_, _ = terms(delta_of(scr_k, Ck.disc, Ck), Ck.disc, Ck.valid, Ck.answer)
        ord_k = np.argsort(-masked_mean(mk_, ik_), kind="stable")
        assert ord_k[:max(K)].tolist() == meta[f"{key}_top_order"]
        ov = len(set(ord_k[:kmain].tolist()) & set(order[:kmain].tolist()))
        gates_k = {**{g: gk[g] for g in ["G_self", "G_complete", "G_edge", "G_cat"]},
                   **{g: core[g] for g in core}}
        out["transfer"][key] = {
            "entities": Ck.names, "gates": gk, "F_own": own, "F_country_set": cty,
            "rand_matched_to_country_set_p97.5": pc, "rand_matched_to_country_set_mean": float(np.mean(vc)),
            "F_country_over_F_own_kmain": float(cty[kmain]["F"] / own[kmain]["F"]),
            "m_all_held": {"in": float(mik[nk.index("all")]), "off": float(mok[nk.index("all")])},
            "top_overlap_with_country_top": ov, "overlap_expected_by_chance": kmain * kmain / (nL * nH),
            "own_top_heads": [[int(h // nH), int(h % nH)] for h in ord_k[:kmain]],
            "label_rule": lab, "label": verdict(lab, gates_k)}
    out["H_shared"] = {k: v["label"] for k, v in out["transfer"].items()}

    # ---------------- part F
    FL = meta["partF"]["lens_layer"]
    parts, coord = z["F_parts"][FL], z["F_coord"][FL]                  # [nE, 1 + 2(FL+1)], [nE]
    lab_parts = ["embedding"] + [f"{kind}{b}" for b in range(FL + 1) for kind in ("attn", "mlp")]
    mean_parts = parts.mean(0)
    orderp = np.argsort(-np.abs(mean_parts))
    neu = z["F_neuron"]                                                # [nE, I]
    mn = neu.mean(0)
    on = np.argsort(-mn)
    tot = parts[:, 2 + 2 * meta["partF"]["top_mlp_block"]].mean()
    cum = np.cumsum(mn[on]) / tot
    out["partF"] = {"lens_layer": FL, "coordinate_mean": float(coord.mean()), "coordinate_per_entity":
                    dict(zip(C.names, coord.tolist())),
                    "top_parts_mean": [[lab_parts[i], float(mean_parts[i])] for i in orderp[:12]],
                    "attn_total_mean": float(parts[:, 1::2].sum(1).mean()), "mlp_total_mean": float(parts[:, 2::2].sum(1).mean()),
                    "embedding_mean": float(mean_parts[0]),
                    "top_mlp_block": meta["partF"]["top_mlp_block"], "top_mlp_contribution_mean": float(tot),
                    "top_neurons_mean": [[int(i), float(mn[i])] for i in on[:10]],
                    "n_neurons_to_50pct": int(np.searchsorted(cum, 0.5) + 1) if cum[-1] >= 0.5 else None,
                    "n_neurons_to_90pct": int(np.searchsorted(cum, 0.9) + 1) if cum[-1] >= 0.9 else None,
                    "identity_max_abs_err": meta["partF"]["identity_max_abs_err"],
                    "identity_max_rel_err": meta["partF"]["identity_max_rel_err"],
                    "neuron_sum_max_abs_err": meta["partF"]["neuron_sum_max_abs_err"]}
    return out


# ------------------------------------------------------------------ selftest
def selftest():
    assert not g_self(2e-3)["pass"] and g_self(1e-4)["pass"]
    assert not g_complete(6.0, 10.0)["pass"] and g_complete(8.0, 10.0)["pass"]
    L = np.zeros(4)
    assert not g_edge(L + 1.0, L + 3.0, L + 3.0)["pass"]                # self + later overshoots both by 33%
    assert g_edge(L + 0.1, L + 3.0, L + 3.0)["pass"]
    assert not g_repro(TEXT14_RUN2 * 1.02, 540, True)["pass"] and not g_repro(TEXT14_RUN2, 540, False)["pass"]
    assert g_repro(TEXT14_RUN2 * 1.005, 540, True)["pass"]
    assert not g_cat(5, 9.0, 10.0)["pass"] and not g_cat(8, 4.0, 10.0)["pass"] and g_cat(6, 5.0, 10.0)["pass"]
    assert loc_label(0.8, 0.1, 0.9) == "LOCALIZED" and loc_label(0.8, 0.3, 0.9) == "INTERMEDIATE"
    assert loc_label(0.3, 0.1, 0.4) == "DIFFUSE" and loc_label(0.6, 0.1, 0.6) == "INTERMEDIATE"
    assert w_label(0.5, 0.3, 0.8) == "NAMED" and w_label(0.35, 0.3, 0.8) == "NOT NAMED" and w_label(0.5, 0.6, 0.8) == "NOT NAMED"
    assert lens_label((0.5, [0.45, 0.55]), (0.3, [0.25, 0.35]), (0.2, [0.1, 0.3])) == "LENS ADDS"
    assert lens_label((0.5, [0.3, 0.6]), (0.3, [0.25, 0.35]), (0.2, [0.1, 0.3])) == "NO ADDITION"
    assert read_label(0.8, 0.2) == "IN-PLANE" and read_label(0.2, 0.8) == "OFF-PLANE" and read_label(0.8, 0.5) == "BOTH"
    assert shared_label(0.6, 0.8, 0.2) == "SHARED" and shared_label(0.1, 0.8, 0.2) == "SEPARATE"
    assert shared_label(0.4, 0.8, 0.2) == "PARTIAL"
    assert verdict("X", {"g": {"pass": False}}).startswith("DOES NOT COUNT")
    # ratio_ci: a joint patch equal to m_all gives F = 1 with a zero-width interval
    num = np.array([1.0, 2.0, 3.0])
    F, ci = ratio_ci(num, num)
    assert F == 1.0 and ci == [1.0, 1.0]
    # terms: an edit that raises only the target's answer for the context relation has zero off-context terms
    items = np.array([(0, 1, a) for a in range(3)])
    valid = np.ones((2, 3), bool)
    answer = np.array([[0, 1, 2], [3, 4, 5]])
    delta = np.zeros((3, 6))
    for a in range(3):
        delta[a, answer[1, a]] = 1.0
    m, i, o = terms(delta, items, valid, answer)
    assert np.allclose(m[i], 1.0) and np.allclose(m[o], 0.0)
    # dip: equally spaced points -> 1/(2n); two separated clusters -> near 1/4; tests separate them
    assert abs(dip_stat(np.arange(20.0)) - 1 / 40) < 1e-12
    two = np.concatenate([np.linspace(0, 0.1, 20), np.linspace(10, 10.1, 20)])
    assert abs(dip_stat(two) - 0.25) < 0.03, dip_stat(two)
    rng = np.random.default_rng(1)
    assert dip_test(np.concatenate([rng.normal(0, 1, 30), rng.normal(6, 1, 30)]))["p_value"] < 0.01
    assert dip_test(rng.normal(0, 1, 60))["p_value"] > 0.05
    print("selftest: every gate failed on its failing input; label rules flip where registered; dip separates "
          "unimodal from bimodal")


# ------------------------------------------------------------------ main
def main():
    run = sys.argv[1]
    if "--selftest" in sys.argv:
        selftest()
    z = dict(np.load(os.path.join(run, "arrays.npz")))
    meta = json.load(open(os.path.join(run, "meta.json")))
    out = analyze(z, meta)
    json.dump(out, open(os.path.join(run, "metrics.json"), "w"), indent=1)
    g = out["gates_countries"]
    print("gates (countries): " + "  ".join(f"{k}={'PASS' if v['pass'] else 'FAIL'}" for k, v in g.items()))
    print(f"  G_repro text {g['G_repro']['text_in']:.4f} vs {TEXT14_RUN2:.4f} ({100 * g['G_repro']['rel_diff']:+.3f}%), "
          f"same terms {g['G_repro']['same_term_set_as_run2']}; G_self max {g['G_self']['max_abs_logit_change']:.2e}; "
          f"G_complete {g['G_complete']['ratio']:.3f}; G_edge L{g['G_edge']['layer']} rel err {g['G_edge']['rel_err']:.3f}")
    print(f"band instrument check: {out['band_instrument_check']}")
    print(f"H_loc: {out['H_loc']['label']}  F(kmain)={out['H_loc']['F_kmain']}")
    print(f"H_w: {out['H_w']['label']}  F_w={out['H_w']['F_w_fit_kmain']}  rand p97.5={out['H_w']['rand_matched_to_w_fit_p97.5']:.3f}")
    print(f"H_lens: {out['H_lens']['label']}  fit {out['H_lens']['fit']} id {out['H_lens']['identity']} rot {out['H_lens']['rotated']}")
    print(f"H_read: {out['H_read']['label']}  lens/text {out['H_read']['lens_over_text']} off/text {out['H_read']['off_over_text']}")
    print(f"H_split: n above floor {out['H_split']['n_heads_above']}, dip {out['H_split']['dip_above_floor']}")
    for k, v in out["transfer"].items():
        print(f"H_shared[{k}]: {v['label']}  F_cty/F_own={v['F_country_over_F_own_kmain']:.3f}  "
              f"G_cat={v['gates']['G_cat']}")
    print(f"part F: {out['partF']['top_parts_mean'][:5]} identity err {out['partF']['identity_max_abs_err']:.2e}")


if __name__ == "__main__":
    main()
