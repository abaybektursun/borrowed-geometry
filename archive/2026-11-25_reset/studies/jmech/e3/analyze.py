"""JMECH-3 (e3) analysis: run_e3.py outputs -> RUN_DIR/metrics.json and printed tables. Spec: studies/jmech/e3/SPEC.md.
  python analyze.py RUN_DIR [--selftest]
numpy only. Fails loud.
"""
import json
import os
import sys

import numpy as np

N_BOOT, SEED = 2000, 20261112
IDENT_TOL, SAME_TOL, MIN_COUNTRIES, PC_MIN = 1e-3, 1e-4, 6, 0.5
REPRO_REF, REPRO_TOL = 16.833171844482422, 0.01            # JMECH-1 run2 metrics.json exploratory text D1 mean in
COMPLETE_MIN, WHERE_MIN = 0.7, 0.2


# ------------------------------------------------------------------ terms
def m_of(delta, s, t, an):
    """delta [N, 3(A), nT] edited minus clean for ordered pairs (s, t) [N]; an [nC, 3] answer index into nT.
    Returns m [N, A, B] = delta[ans_t(B)] - delta[ans_s(B)] and ok [N, A, B] (answers for B differ)."""
    N = delta.shape[0]
    pi, ai = np.arange(N)[:, None, None], np.arange(3)[None, :, None]
    m = delta[pi, ai, an[t][:, None, :]] - delta[pi, ai, an[s][:, None, :]]
    ok = np.broadcast_to((an[t] != an[s])[:, None, :], m.shape).copy()
    return m, ok


def m_rows(delta, s, t, A, an):
    """Row form: delta [N, nT], row source s, target t, context A. Returns m [N, B], in-mask [N, B], off-mask [N, B]."""
    N = len(s)
    m = delta[np.arange(N)[:, None], an[t]] - delta[np.arange(N)[:, None], an[s]]
    ok = an[t] != an[s]
    eye = np.eye(3, dtype=bool)[A]
    return m, ok & eye, ok & ~eye


EYE = np.eye(3, dtype=bool)[None]


def in_off(m, ok):
    i, o = ok & EYE, ok & ~EYE
    return {"in": float(m[i].mean()), "off": float(m[o].mean()), "n_in": int(i.sum()), "n_off": int(o.sum()),
            "R": float(m[o].mean() / m[i].mean())}


def boot_ratio(num, den, uid):
    """Ratio of sums num/den over items grouped by unordered pair uid; 95% bootstrap interval over pairs."""
    uniq, u = np.unique(uid, return_inverse=True)
    a_, b_ = np.bincount(u, num, len(uniq)), np.bincount(u, den, len(uniq))
    rng = np.random.default_rng(SEED)
    W = np.stack([np.bincount(r, minlength=len(uniq)) for r in rng.integers(0, len(uniq), (N_BOOT, len(uniq)))])
    rb = (W @ a_) / (W @ b_)
    return float(a_.sum() / b_.sum()), [float(np.percentile(rb, 2.5)), float(np.percentile(rb, 97.5))]


def g_pc(mean_in, rand_terms):
    p = float(np.percentile(rand_terms, 97.5))
    return {"pass": bool(mean_in >= PC_MIN and mean_in > p), "mean_in": float(mean_in), "rand_p97.5": p,
            "rand_mean_in": float(np.mean(rand_terms))}


def label_inf(f_e, above_rand):
    if f_e >= 0.5 and above_rand:
        return "INFERRED-VARIABLE"
    if f_e <= 0.2:
        return "NOT"
    return "PARTIAL"


def label_loc(F32, r32_p975, F128):
    if F32 >= 0.7 and r32_p975 <= 0.2:
        return "LOCALIZED"
    if F128 < 0.5:
        return "DIFFUSE"
    return "INTERMEDIATE"


def repro_value(z):
    """JMECH-1 exploratory text D1: in-context mean with JMECH-1's term rule plus (t, A) valid."""
    clean, valid, ans = z["clean"], z["valid"], z["answer"]
    n_ = len(valid)
    tot, cnt = 0.0, 0
    for s in range(n_):
        for t in range(n_):
            if s == t:
                continue
            for A in range(4):
                if valid[s, A] and valid[t, A] and ans[s, A] != ans[t, A]:
                    d = clean[t, A] - clean[s, A]
                    tot += d[ans[t, A]] - d[ans[s, A]]
                    cnt += 1
    return tot / cnt, cnt


# ------------------------------------------------------------------ main analysis
def analyze(run):
    L = lambda f: dict(np.load(os.path.join(run, f)))
    meta = json.load(open(os.path.join(run, "meta.json")))
    rep, cl, bd, mp, ck, sc, jt = (L(f) for f in ["repro.npz", "clean.npz", "band.npz", "map.npz", "checks.npz",
                                                   "screen.npz", "joint.npz"])
    he_box = L("head_effects.npz")
    clean_top5 = json.load(open(os.path.join(run, "samples.json")))["clean_top5"]
    countries, rels, arms, swap_arms = meta["countries"], meta["rels"], meta["arms"], meta["swap_arms"]
    nC, nL, nH, cue = len(countries), meta["nL"], meta["nH"], meta["cue"]
    checks = meta["checks"]
    clean, ANS, ans_ids = cl["clean"], cl["ANS"], cl["ans_ids"]
    aidx = {int(t): i for i, t in enumerate(ans_ids)}
    an = np.vectorize(aidx.get)(ANS)                                                   # [nC, 3] answer index
    pairs = cl["pairs"]
    S, Tt = pairs[:, 0], pairs[:, 1]
    uid = np.minimum(S, Tt) * nC + np.maximum(S, Tt)
    dec = {int(k): v for k, v in meta["decode"].items()}
    out = {"meta": {k: meta[k] for k in ["model", "model_sha", "lens", "dry", "countries", "capitals", "candidates",
                                          "valid_all3", "band", "map_layers", "KS", "gpu", "torch", "transformers",
                                          "answer_tokens", "cue", "seq", "templates"]}}

    # ---------------- gates that do not depend on an arm
    rv, rn = repro_value(rep)
    G = {"G_valid": {"pass": len(meta["valid_all3"]) >= MIN_COUNTRIES, "n_countries_valid_all3": len(meta["valid_all3"]),
                     "n_used": nC},
         "G_same": {"pass": checks["G_same_max_rel"] < SAME_TOL, "max_rel": checks["G_same_max_rel"],
                    "donor_value_template_max_rel": checks["donor_value_template_max_rel"]},
         "G_ident": {"pass": max(checks["G_ident_max_abs_ident"], checks["G_ident_max_abs_ident_e"]) <= IDENT_TOL,
                     "ident_max_abs": checks["G_ident_max_abs_ident"], "ident_e_max_abs": checks["G_ident_max_abs_ident_e"]},
         "G_self": {"pass": checks["G_self_max_abs"] <= IDENT_TOL, "max_abs": checks["G_self_max_abs"]},
         "G_patch": {"pass": checks["G_patch_max_abs_main_vs_ref"] <= IDENT_TOL,
                     "max_abs_main_vs_ref": checks["G_patch_max_abs_main_vs_ref"],
                     "probe_effect_max_abs": checks["G_patch_probe_effect_max_abs"]},
         "G_repro": {"pass": abs(rv - REPRO_REF) / REPRO_REF <= REPRO_TOL, "value": rv, "n_terms": rn, "ref": REPRO_REF}}
    out["instrument_checks"] = checks

    # ---------------- text baseline
    m_text, ok = m_of(clean[Tt] - clean[S], S, Tt, an)
    text = in_off(m_text, ok)
    out["text"] = text
    txt_in_pair = (m_text * (ok & EYE)).sum((1, 2))

    # ---------------- swap arms
    cS = clean[S]
    dmb = {arm: m_of(bd["actb"][k] - cS, S, Tt, an)[0] for k, arm in enumerate(arms)}
    ok_f = ok & (an[Tt] != an[S])[:, :, None]                                           # arm f: answers for A differ too
    tgt_ans = ans_ids[an[Tt]]                                                          # [nP, A] vocab id of target answer
    table = {}
    for arm in swap_arms:
        okk = ok_f if arm == "f_ans_all" else ok
        k = arms.index(arm)
        r = in_off(dmb[arm], okk)
        rterms = np.concatenate([dmb[f"{arm}_rand{i}"][okk & EYE] for i in range(meta["n_rand"])])
        g = g_pc(r["in"], rterms)
        frac, ci = boot_ratio((dmb[arm] * (okk & EYE)).sum((1, 2)), (m_text * (okk & EYE)).sum((1, 2)), uid)
        tm = in_off(m_text, okk)
        inmask = (okk & EYE).any(2)
        hit = (bd["topb"][k][:, :, 0] == tgt_ans)[inmask]
        table[arm] = {**r, "frac_text_in": frac, "frac_text_in_ci95": ci, "frac_text_off": r["off"] / tm["off"],
                      "text_in_same_terms": tm["in"], "rand_p97.5_in": g["rand_p97.5"], "rand_mean_in": g["rand_mean_in"],
                      "rand_mean_off": float(np.concatenate([dmb[f"{arm}_rand{i}"][okk & ~EYE]
                                                             for i in range(meta["n_rand"])]).mean()),
                      "flip_rate": float(hit.mean()), "flip_k": int(hit.sum()), "flip_n": int(inmask.sum()),
                      "G_pc": g}
    out["arms"] = table
    f_e = table["e_after_cueheld"]["frac_text_in"]
    out["confound_row"] = {arm: {"frac_text_in": table[arm]["frac_text_in"], "flag_ge_f_e": bool(table[arm]["frac_text_in"] >= f_e)}
                           for arm in ["d_cue_all", "f_ans_all"]}

    # ---------------- readout map
    rc, rq = cl["rank_country"], cl["rank_cue"]                                          # [nC, 3, nLens, seq]
    out["readout_map"] = {"lens_layers": cl["lens_layers"].tolist(),
                          "tokens": meta["template_tokens_first_country"],
                          "median_rank_country": np.median(rc, (0, 1)).tolist(),
                          "median_rank_cue": np.median(rq, (0, 1)).tolist(),
                          "median_rank_country_by_rel": np.median(rc, 0).tolist(),
                          "median_rank_cue_by_rel": np.median(rq, 0).tolist()}

    # ---------------- position x layer map
    actm, top1m, map_pos = mp["actm"], mp["top1m"], mp["map_pos"].tolist()
    nLm, nMP = actm.shape[0], actm.shape[4]
    frac_map = np.zeros((nLm, nMP))
    in_map, rand_p, flip_map = np.zeros((nLm, nMP)), np.zeros((nLm, nMP)), np.zeros((nLm, nMP))
    inmask = (ok & EYE).any(2)
    for li in range(nLm):
        for pj in range(nMP):
            msw = m_of(actm[li, 0, :, :, pj] - cS, S, Tt, an)[0]
            mra = m_of(actm[li, 1, :, :, pj] - cS, S, Tt, an)[0]
            in_map[li, pj] = msw[ok & EYE].mean()
            rand_p[li, pj] = np.percentile(mra[ok & EYE], 97.5)
            frac_map[li, pj] = in_map[li, pj] / text["in"]
            flip_map[li, pj] = (top1m[li, 0, :, :, pj] == tgt_ans)[inmask].mean()
    after = np.array(map_pos) > cue
    hit_cells = [(meta["map_layers"][li], map_pos[pj]) for li in range(nLm) for pj in range(nMP)
                 if after[pj] and frac_map[li, pj] >= WHERE_MIN and in_map[li, pj] > rand_p[li, pj]]
    out["pos_layer_map"] = {"layers": meta["map_layers"], "positions": map_pos, "frac_text_in": frac_map.tolist(),
                            "mean_in": in_map.tolist(), "rand_p97.5_in": rand_p.tolist(), "flip_rate": flip_map.tolist(),
                            "cells_after_cue_ge_0.2_above_rand": hit_cells,
                            "max_frac_after_cue": float(frac_map[:, after].max()),
                            "max_frac_before_cue": float(frac_map[:, np.array(map_pos) < cue].max())}

    # ---------------- head screen
    RD, RH = sc["rows_d"], sc["rows_h"]
    screen = sc["screen"]                                                                # [nL, nH, NRd, nT]
    sD, tD, aD = S[RD[:, 0]], Tt[RD[:, 0]], RD[:, 1]
    cD = clean[sD, aD]
    in_ctx, off_ctx = np.zeros((nL, nH)), np.zeros((nL, nH))
    for Lh in range(nL):
        for Hh in range(nH):
            m, mi, mo = m_rows(screen[Lh, Hh] - cD, sD, tD, aD, an)
            in_ctx[Lh, Hh], off_ctx[Lh, Hh] = m[mi].mean(), m[mo].mean()
    assert np.allclose(in_ctx, he_box["in_ctx"], rtol=1e-4, atol=1e-5) and \
        np.allclose(off_ctx, he_box["off_ctx"], rtol=1e-4, atol=1e-5), "head_effects.npz disagrees with the screen logits"
    order = np.argsort(-in_ctx.flatten(), kind="stable")
    assert (order[:max(meta["KS"])] == jt["order"][:max(meta["KS"])]).all(), "top-k ranking disagrees with the box"
    out["screen"] = {"n_rows_discovery": int(len(RD)), "disc_pairs": sc["disc_u"].tolist(), "held_pairs": sc["held_u"].tolist(),
                     "top32": [{"layer": int(h // nH), "head": int(h % nH), "in": float(in_ctx.flat[h]),
                                "off": float(off_ctx.flat[h]), "off_over_in": float(off_ctx.flat[h] / in_ctx.flat[h])}
                               for h in order[:32]],
                     "sum_in_all_heads": float(in_ctx.sum()), "n_heads_in_gt_0.1": int((in_ctx > 0.1).sum()),
                     "in_by_layer": in_ctx.sum(1).tolist()}

    # ---------------- joint patches
    sH, tH, aH = S[RH[:, 0]], Tt[RH[:, 0]], RH[:, 1]
    cH = clean[sH, aH]
    uH = np.minimum(sH, tH) * nC + np.maximum(sH, tH)
    def inrow(x, s_, t_, a_, c_):
        m, mi, _ = m_rows(x - c_, s_, t_, a_, an)
        return m, mi
    m_all, mi_h = inrow(jt["all_held"], sH, tH, aH, cH)
    all_in_held = float(m_all[mi_h].mean())
    Fk = {}
    for ki, k in enumerate(meta["KS"]):
        mj, _ = inrow(jt["joint_top"][ki], sH, tH, aH, cH)
        F, ci = boot_ratio((mj * mi_h).sum(1), (m_all * mi_h).sum(1), uH)
        Fr = np.array([inrow(jt["joint_rand"][ki, d], sH, tH, aH, cH)[0][mi_h].mean() / all_in_held
                       for d in range(meta["n_rset"])])
        Fk[str(k)] = {"F": F, "F_ci95": ci, "joint_in": float(mj[mi_h].mean()), "rand_F_mean": float(Fr.mean()),
                      "rand_F_p97.5": float(np.percentile(Fr, 97.5))}
    m_alld, mi_d = inrow(jt["all_disc"], sD, tD, aD, cD)
    # text effect on the same rows (all pairs, every context)
    tx_d, ti_d = inrow(clean[tD, aD], sD, tD, aD, cD)
    tx_h, ti_h = inrow(clean[tH, aH], sH, tH, aH, cH)
    all_in_allpairs = float(np.concatenate([m_alld[mi_d], m_all[mi_h]]).mean())
    text_in_allpairs = float(np.concatenate([tx_d[ti_d], tx_h[ti_h]]).mean())
    G["G_complete"] = {"pass": all_in_allpairs >= COMPLETE_MIN * text_in_allpairs, "all_heads_in": all_in_allpairs,
                       "text_in": text_in_allpairs, "ratio": all_in_allpairs / text_in_allpairs}
    _, mo_h = m_rows(jt["all_held"] - cH, sH, tH, aH, an)[1:]
    out["joint"] = {"all_heads_in_held": all_in_held, "all_heads_off_held": float(m_all[mo_h].mean()),
                    "text_in_held": float(tx_h[ti_h].mean()), "F": Fk}
    for arm in swap_arms:
        G[f"G_pc_{arm}"] = table[arm]["G_pc"]
    out["gates"] = G

    # ---------------- labels
    ga = lambda *ks: all(G[k]["pass"] for k in ks)
    e = table["e_after_cueheld"]
    out["labels"] = {
        "H_inf": label_inf(f_e, e["in"] > e["rand_p97.5_in"]) if ga("G_valid", "G_ident", "G_repro", "G_pc_a_all") else "VOID",
        "H_inf_statistic_f_e": f_e,
        "H_where": ("LOCATED" if hit_cells else "NOT LOCATED") if ga("G_valid", "G_ident") else "VOID",
        "H_loc3": (label_loc(Fk["32"]["F"], Fk["32"]["rand_F_p97.5"], Fk["128"]["F"])
                   if ga("G_valid", "G_self", "G_patch") and all_in_held >= PC_MIN and "128" in Fk else "VOID")}

    # ---------------- banked samples: one flipped and one not, arms a and e
    samples = {}
    for arm in ["a_all", "e_after_cueheld", "b_after", "f_ans_all"]:
        k = arms.index(arm)
        okk = ok_f if arm == "f_ans_all" else ok
        for want in [True, False]:
            for p in range(len(pairs)):
                found = False
                for A in range(3):
                    if okk[p, A, A] and (bd["topb"][k][p, A, 0] == tgt_ans[p, A]) == want:
                        s_, t_ = countries[S[p]], countries[Tt[p]]
                        samples[f"{arm}|{'flipped' if want else 'not_flipped'}"] = {
                            "prompt": meta["templates"][rels[A]].format(cap=meta["capitals"][s_]),
                            "source": s_, "target": t_, "target_cue": meta["capitals"][t_], "relation": rels[A],
                            "m_in": float(dmb[arm][p, A, A]), "text_m_in": float(m_text[p, A, A]),
                            "clean_top5": clean_top5[f"{s_}|{rels[A]}"],
                            "clean_top5_of_target_prompt": clean_top5[f"{t_}|{rels[A]}"],
                            "edited_top5": [[dec[int(i)], round(float(q), 4)] for i, q in
                                            zip(bd["topb"][k][p, A], bd["topbp"][k][p, A])]}
                        found = True
                        break
                if found:
                    break
    out["samples"] = samples

    # ---------------- EXPLORATORY 2026-11-12 (added after the band arms and map were seen; not in SPEC.md, no label)
    # per context relation: the country swap direction overlaps the language-answer swap direction (cos ~0.8,
    # overlap_exploratory.json) but not the continent or currency one (cos <= 0.2)
    ex = {"note": "EXPLORATORY 2026-11-12, not part of the frozen labels: in-context means split by context relation A",
          "text_in_by_rel": {}, "arms_frac_text_in_by_rel": {}, "map_frac_text_in_by_rel": {}}
    for A, rA in enumerate(rels):
        mA = ok[:, A, A]
        tA = float(m_text[:, A, A][mA].mean())
        ex["text_in_by_rel"][rA] = {"in": tA, "n": int(mA.sum())}
        for arm in swap_arms:
            okA = (ok_f if arm == "f_ans_all" else ok)[:, A, A]
            ex["arms_frac_text_in_by_rel"].setdefault(arm, {})[rA] = {
                "in": float(dmb[arm][:, A, A][okA].mean()), "frac": float(dmb[arm][:, A, A][okA].mean() / m_text[:, A, A][okA].mean()),
                "n": int(okA.sum())}
        fm = np.zeros((nLm, nMP))
        for li in range(nLm):
            for pj in range(nMP):
                fm[li, pj] = m_of(actm[li, 0, :, :, pj] - cS, S, Tt, an)[0][:, A, A][mA].mean() / tA
        ex["map_frac_text_in_by_rel"][rA] = fm.tolist()
    ov = os.path.join(run, "overlap_exploratory.json")
    if os.path.exists(ov):
        ex["lens_vector_overlap"] = json.load(open(ov))
    out["exploratory_2026-11-12"] = ex
    return out


def selftest():
    """Each analysis gate and label gets an input that must fail it; m_of on a hand-built case."""
    rng = np.random.default_rng(0)
    assert not g_pc(0.05, rng.normal(0, 1, 500))["pass"]               # an edit no better than random
    assert not g_pc(0.4, np.zeros(100))["pass"]                          # below the 0.5-logit floor
    assert g_pc(5.0, rng.normal(0, 0.1, 500))["pass"]
    assert label_inf(0.6, True) == "INFERRED-VARIABLE" and label_inf(0.6, False) == "PARTIAL"
    assert label_inf(0.2, True) == "NOT" and label_inf(0.35, True) == "PARTIAL"
    assert label_loc(0.8, 0.1, 0.9) == "LOCALIZED" and label_loc(0.8, 0.3, 0.9) == "INTERMEDIATE"
    assert label_loc(0.3, 0.1, 0.4) == "DIFFUSE"
    # m_of: an edit raising only the target's answer for the context relation gives off = 0, in = 1
    an = np.arange(12).reshape(4, 3)
    pr = np.array([(s, t) for s in range(4) for t in range(4) if s != t])
    d = np.zeros((len(pr), 3, 12))
    for p, (s, t) in enumerate(pr):
        for A in range(3):
            d[p, A, an[t, A]] = 1.0
    m, ok = m_of(d, pr[:, 0], pr[:, 1], an)
    r = in_off(m, ok)
    assert r["in"] == 1.0 and r["off"] == 0.0, r
    f, ci = boot_ratio(np.ones(12), 2 * np.ones(12), np.arange(12) // 2)
    assert f == 0.5 and ci == [0.5, 0.5]
    print("selftest: every analysis gate and label failed on its failing input; m_of correct on the hand-built case")


def fmt_rank(x):
    return f"{int(x):>6d}" if x < 1e6 else f"{x:6.0e}"


def main():
    run = sys.argv[1]
    if "--selftest" in sys.argv:
        selftest()
    out = analyze(run)
    json.dump(out, open(os.path.join(run, "metrics.json"), "w"), indent=1, ensure_ascii=False, default=lambda o: o.item())
    print("gates:")
    for k, v in out["gates"].items():
        print(f"  {k:22} {'pass' if v['pass'] else 'FAIL'}  " + " ".join(f"{a}={b:.4g}" if isinstance(b, float) else f"{a}={b}"
                                                                      for a, b in v.items() if a != "pass"))
    t = out["text"]
    print(f"text: in {t['in']:+.3f} off {t['off']:+.3f} n {t['n_in']}/{t['n_off']} R {t['R']:.3f}")
    print(f"{'arm':16} {'in':>7} {'off':>7} {'frac':>6} {'frac 95% CI':>15} {'rand97.5':>8} {'flip':>6} {'R':>6} pc")
    for arm, r in out["arms"].items():
        print(f"{arm:16} {r['in']:+7.3f} {r['off']:+7.3f} {r['frac_text_in']:6.3f} [{r['frac_text_in_ci95'][0]:5.3f},"
              f"{r['frac_text_in_ci95'][1]:5.3f}] {r['rand_p97.5_in']:+8.3f} {r['flip_rate']:6.3f} {r['R']:6.3f} "
              f"{'ok' if r['G_pc']['pass'] else 'FAIL'}")
    rm = out["readout_map"]
    toks = rm["tokens"]["language"]
    print("readout map, median lens rank of the country token (rows = lens layer, cols = position; language template tokens):")
    print("      " + " ".join(f"{x[:6]:>6}" for x in toks))
    for li, l in enumerate(rm["lens_layers"]):
        print(f"L{l:<4} " + " ".join(fmt_rank(x) for x in rm["median_rank_country"][li]))
    print("readout map, median lens rank of the cue token:")
    for li, l in enumerate(rm["lens_layers"]):
        print(f"L{l:<4} " + " ".join(fmt_rank(x) for x in rm["median_rank_cue"][li]))
    pm = out["pos_layer_map"]
    print("position x block map, single-block country swap, in-context fraction of text:")
    print("      " + " ".join(f"{toks[p][:6]:>6}" for p in pm["positions"]))
    for li, l in enumerate(pm["layers"]):
        print(f"B{l:<4} " + " ".join(f"{x:6.3f}" for x in pm["frac_text_in"][li]))
    print("top heads (layer, head, in, off):", [(h["layer"], h["head"], round(h["in"], 3), round(h["off"], 3))
                                                for h in out["screen"]["top32"][:12]])
    j = out["joint"]
    print(f"all heads held-out in {j['all_heads_in_held']:+.3f}  text held-out in {j['text_in_held']:+.3f}")
    for k, v in j["F"].items():
        print(f"  F({k}) = {v['F']:.3f} [{v['F_ci95'][0]:.3f},{v['F_ci95'][1]:.3f}]  random mean {v['rand_F_mean']:.3f} "
              f"p97.5 {v['rand_F_p97.5']:.3f}")
    print("labels:", out["labels"])
    print("confound row:", out["confound_row"])


if __name__ == "__main__":
    main()
