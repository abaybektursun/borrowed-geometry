"""JMECH-1 analysis: arrays.npz + meta.json -> metrics.json and a printed table. Spec: studies/jmech/SPEC.md.
  python analyze.py RUN_DIR             writes RUN_DIR/metrics.json
  python analyze.py RUN_DIR --selftest  also feeds each gate the input that must fail it
numpy only. Fails loud.
"""
import json
import os
import sys

import numpy as np

ALPHAS = [0.25, 0.5, 1.0, 2.0]
N_BOOT, SEED = 2000, 20261112
IDENT_TOL, SAME_TOL, MIN_COUNTRIES, PC_MIN = 1e-3, 1e-4, 6, 0.5


# ------------------------------------------------------------------ terms
def term_masks(valid, answer, pairs):
    """For design arrays valid/answer [nC, 4]: per ordered pair p, context A, readout B, whether m[A,B] counts.
    Counts if (s,A), (s,B), (t,B) valid and ans(t,B) != ans(s,B). Returns [nP, 4, 4] bool, ans_s/ans_t [nP, 4]."""
    s, t = pairs[:, 0], pairs[:, 1]
    ans_s, ans_t = answer[s], answer[t]                               # [nP, B]
    ok = valid[s][:, :, None] & valid[s][:, None, :] & valid[t][:, None, :] & (ans_s != ans_t)[:, None, :]
    return ok, ans_s, ans_t


def m_of(delta, ans_s, ans_t):
    """delta [nP, 4(A), nT] edited minus clean -> m [nP, A, B] = delta[ans_t(B)] - delta[ans_s(B)]."""
    nP = delta.shape[0]
    pi = np.arange(nP)[:, None, None]
    ai = np.arange(4)[None, :, None]
    return delta[pi, ai, ans_t[:, None, :]] - delta[pi, ai, ans_s[:, None, :]]


def split(m, ok):
    """In-context (A == B) and off-context (A != B) masks applied to m [nP, 4, 4]."""
    eye = np.eye(4, dtype=bool)[None]
    return ok & eye, ok & ~eye


def r_with_ci(m, ok, pairs, nC):
    """R = mean off / mean in, bootstrap over unordered country pairs (both orders of a pair move together)."""
    inm, offm = split(m, ok)
    si, ni = (m * inm).sum((1, 2)), inm.sum((1, 2))                    # per ordered pair
    so, no = (m * offm).sum((1, 2)), offm.sum((1, 2))
    lo, hi = np.minimum(pairs[:, 0], pairs[:, 1]), np.maximum(pairs[:, 0], pairs[:, 1])
    uid = lo * nC + hi
    uniq, u = np.unique(uid, return_inverse=True)
    agg = [np.bincount(u, w, len(uniq)) for w in (si, ni, so, no)]
    R = (agg[2].sum() / agg[3].sum()) / (agg[0].sum() / agg[1].sum())
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(uniq), (N_BOOT, len(uniq)))
    W = np.stack([np.bincount(row, minlength=len(uniq)) for row in idx]).astype(float)
    Rb = ((W @ agg[2]) / (W @ agg[3])) / ((W @ agg[0]) / (W @ agg[1]))
    return float(R), [float(np.percentile(Rb, 2.5)), float(np.percentile(Rb, 97.5))]


def label(ci):
    if 0.7 <= ci[0] and ci[1] <= 1.3:
        return "CONTEXT-INDEPENDENT"
    if ci[1] < 0.3:
        return "CONTEXT-SPECIFIC"
    if ci[0] > 1.3:
        return "ANOMALOUS"
    return "MIXED"


# ------------------------------------------------------------------ gates
def g_ident(ident_logits, clean_logits):
    v = float(np.abs(ident_logits - clean_logits).max())
    return {"pass": bool(v <= IDENT_TOL), "max_abs_logit_change": v}


def g_same(rel):
    return {"pass": bool(rel < SAME_TOL), "max_rel": float(rel)}


def g_valid(valid):
    n = int(valid.all(1).sum())
    return {"pass": bool(n >= MIN_COUNTRIES), "n_countries_all4": n}


def g_pc(m_swap, m_rands, ok):
    """m_swap [nP,4,4] at alpha 1; m_rands list of same for random arms."""
    inm, _ = split(m_swap, ok)
    mean_in = float(m_swap[inm].mean())
    rand_terms = np.concatenate([mr[inm] for mr in m_rands])
    p975 = float(np.percentile(rand_terms, 97.5))
    return {"pass": bool(mean_in >= PC_MIN and mean_in > p975), "mean_in": mean_in, "rand_p97.5": p975,
            "rand_mean_in": float(rand_terms.mean())}


# ------------------------------------------------------------------ summaries
def mean_in_off(m, ok):
    inm, offm = split(m, ok)
    return {"in": float(m[inm].mean()), "off": float(m[offm].mean()), "n_in": int(inm.sum()), "n_off": int(offm.sum())}


def pred_vs_actual(pred, act, mask):
    p, a = pred[mask], act[mask]
    return {"mean_pred": float(p.mean()), "mean_actual": float(a.mean()), "ratio_of_means": float(p.mean() / a.mean()),
            "pearson_r": float(np.corrcoef(p, a)[0, 1]), "n": int(mask.sum())}


def flip_rate(top_tokens, answer_ids, ans_t, inm):
    """top_tokens [nP, 4(A)] vocab ids; flip = edited top-1 equals the target's answer token for relation A."""
    tgt = answer_ids[ans_t]                                            # [nP, A]
    mask = inm.any(2)                                                  # in-context term counts for (p, A)
    hit = (top_tokens == tgt)[mask]
    return {"rate": float(hit.mean()), "k": int(hit.sum()), "n": int(mask.sum())}


def analyze(z, meta):
    pairs, nC = z["pairs"], len(meta["countries"])
    A1, AB = meta["arms1"], meta["armsb"]
    answer_ids = np.array(meta["answer_ids"])
    s = pairs[:, 0]
    out = {"meta": {k: meta[k] for k in ["model", "model_sha", "lens", "dry", "layers", "band", "countries", "gpu",
                                          "torch", "transformers", "answer_tokens"]}, "d1_layers": {}, "band": {}}
    gv = {d: g_valid(z["valid"][di]) for di, d in enumerate(["D1", "D2"])}
    gs = g_same(meta["g_same_max_rel"])
    out["gates_design"] = {"G_valid": gv, "G_same": gs}

    # ---------------- D1 single-layer edits
    ok, ans_s, ans_t = term_masks(z["valid"][0], z["answer"][0], pairs)
    inm, offm = split(np.zeros(ok.shape), ok)
    clean = z["clean"][0][s]                                           # [nP, 4, nT]
    for li, l in enumerate(meta["layers"]):
        act = z["act1"][li]                                            # [nP, 4, nArms, nT]
        dm = {arm: m_of(act[:, :, k] - clean, ans_s, ans_t) for k, arm in enumerate(A1)}
        rands = [dm[a] for a in A1 if a.startswith("rand")]
        g = {"G_ident": g_ident(act[:, :, A1.index("ident")], clean), "G_same": gs, "G_valid": gv["D1"],
             "G_pc": g_pc(dm["swap1.0"], rands, ok)}
        allpass = all(x["pass"] for x in g.values())
        R, ci = r_with_ci(dm["swap1.0"], ok, pairs, nC)
        rec = {"gates": g, "all_gates_pass": allpass, "swap1.0": mean_in_off(dm["swap1.0"], ok),
               "rand": mean_in_off(np.mean(rands, 0), ok), "R": R, "R_ci95": ci,
               "label": label(ci) if allpass else "DOES NOT COUNT",
               "R_by_alpha_exploratory": {str(al): r_with_ci(dm[f"swap{al}"], ok, pairs, nC) for al in ALPHAS},
               "mean_in_off_by_alpha": {str(al): mean_in_off(dm[f"swap{al}"], ok) for al in ALPHAS},
               "flip": {arm: flip_rate(z["top1"][li][:, :, A1.index(arm)], answer_ids, ans_t, inm)
                        for arm in [f"swap{al}" for al in ALPHAS] + ["rand0", "ans", "orth", "ident"]},
               "dnorm_median": float(np.median(z["dnorm"][li])),
               "entity_lens_rank_median": float(np.median(z["ent_rank"][li])),
               "load_cos_median": float(np.median(z["load_cos"][li]))}
        # (i) first-order g.delta from the same prompt, alpha-scaled
        gd = z["grad_dot"][li]                                         # [nP, C, nT]
        m_grad = m_of(gd, ans_s, ans_t)                                # [nP, C, B]: gradient in context C, readout B
        rec["first_order"] = {str(al): {"in": pred_vs_actual(al * m_grad, dm[f"swap{al}"], inm),
                                        "off": pred_vs_actual(al * m_grad, dm[f"swap{al}"], offm)} for al in ALPHAS}
        # (ii) gradient from another context C != A, same readout B, alpha = 1, averaged over the three C
        cross = np.stack([m_grad[:, [c for c in range(4) if c != a]].mean(1) for a in range(4)], 1)
        rec["cross_context_grad"] = {"own_in": pred_vs_actual(m_grad, dm["swap1.0"], inm),
                                     "cross_in": pred_vs_actual(cross, dm["swap1.0"], inm),
                                     "own_off": pred_vs_actual(m_grad, dm["swap1.0"], offm),
                                     "cross_off": pred_vs_actual(cross, dm["swap1.0"], offm)}
        # (iii) averaged-lens prediction (context-free): same value for every context A
        lp = np.repeat(z["lens_pred"][li][:, None], 4, 1)                # [nP, A, nT]
        m_lens = m_of(lp, ans_s, ans_t)
        rec["lens_pred"] = {"in": pred_vs_actual(m_lens, dm["swap1.0"], inm),
                            "off": pred_vs_actual(m_lens, dm["swap1.0"], offm)}
        # (iv) answer-span / orthogonal split of delta
        rec["span_split"] = {arm: mean_in_off(dm[arm], ok) for arm in ["swap1.0", "ans", "orth"]}
        out["d1_layers"][str(l)] = rec

    # ---------------- band arms, D1 and D2
    for di, d in enumerate(["D1", "D2"]):
        ok, ans_s, ans_t = term_masks(z["valid"][di], z["answer"][di], pairs)
        inm, _ = split(np.zeros(ok.shape), ok)
        clean = z["clean"][di][s]
        act = z["actb"][di]                                            # [nP, 4, nB, nT]
        dm = {arm: m_of(act[:, :, k] - clean, ans_s, ans_t) for k, arm in enumerate(AB)}
        rands = [dm[a] for a in AB if a.startswith("rand")]
        g = {"G_ident": g_ident(act[:, :, AB.index("ident")], clean), "G_valid": gv[d],
             "G_pc": g_pc(dm["swap1.0"], rands, ok)}
        if d == "D1":
            g["G_same"] = gs
        allpass = all(x["pass"] for x in g.values())
        R, ci = r_with_ci(dm["swap1.0"], ok, pairs, nC)
        out["band"][d] = {"gates": g, "all_gates_pass": allpass, "swap1.0": mean_in_off(dm["swap1.0"], ok),
                          "swap2.0": mean_in_off(dm["swap2.0"], ok), "rand": mean_in_off(np.mean(rands, 0), ok),
                          "R": R, "R_ci95": ci, "label": label(ci) if allpass else "DOES NOT COUNT",
                          "R_alpha2_exploratory": r_with_ci(dm["swap2.0"], ok, pairs, nC),
                          "flip": {arm: flip_rate(z["topb"][di][:, :, AB.index(arm), 0], answer_ids, ans_t, inm)
                                   for arm in AB}}
    any_pc = any(r["gates"]["G_pc"]["pass"] for r in list(out["d1_layers"].values()) + list(out["band"].values()))
    out["headline"] = "DOES NOT COUNT (no layer and no band passes G_pc)" if not any_pc else {
        "band_D2": out["band"]["D2"]["label"], "band_D1": out["band"]["D1"]["label"],
        "d1_profile": {l: r["label"] for l, r in out["d1_layers"].items()}}
    return out


def mean_matrix(m, mask):
    """4x4 mean of m over counting terms, rows = context A, cols = readout B (nan where no term)."""
    n = mask.sum(0)
    with np.errstate(invalid="ignore"):
        return ((m * mask).sum(0) / n), n


def per_readout_r(m, mask):
    """For each readout B: mean m[A != B, B] / mean m[B, B]."""
    out = {}
    for b in range(4):
        off = np.delete(m[:, :, b], b, 1)[np.delete(mask[:, :, b], b, 1)]
        ins = m[:, b, b][mask[:, b, b]]
        out[b] = {"R": float(off.mean() / ins.mean()), "off": float(off.mean()), "in": float(ins.mean()),
                  "n_off": int(off.size), "n_in": int(ins.size)}
    return out


def exploratory(z, meta):
    """Added 2026-11-12 after run1, not part of the frozen labels: text-replacement baseline, swap on the same terms,
    per-readout R, dose response."""
    pairs, nC, rels = z["pairs"], len(meta["countries"]), meta["rels"]
    s, t = pairs[:, 0], pairs[:, 1]
    A1, AB = meta["arms1"], meta["armsb"]
    named = lambda r: {rels[b]: v for b, v in r.items()}
    mat = lambda M: [[None if np.isnan(x) else float(x) for x in row] for row in M]
    out = {"note": "EXPLORATORY 2026-11-12, not part of the frozen SPEC labels; matrices are [context A][readout B] "
                   f"in order {rels}", "band_arm": meta.get("band_arm", "reswap-from-current (run1 implementation bug)"),
           "text": {}, "d1_layers": {}, "band": {}}
    for di, d in enumerate(["D1", "D2"]):
        valid, answer, clean = z["valid"][di], z["answer"][di], z["clean"][di]
        ok, ans_s, ans_t = term_masks(valid, answer, pairs)
        tok_ = ok & valid[t][:, :, None]                                 # text terms also need (t, A) valid
        m_text = m_of(clean[t] - clean[s], ans_s, ans_t)                 # clean prompt of t minus clean prompt of s
        M, N = mean_matrix(m_text, tok_)
        R, ci = r_with_ci(m_text, tok_, pairs, nC)
        text = {"mean": mean_in_off(m_text, tok_), "R_text": R, "R_text_ci95": ci, "matrix": mat(M), "n": N.tolist(),
                "per_readout_R": named(per_readout_r(m_text, tok_))}
        out["text"][d] = text

        def vs_text(m_swap):
            Ms, _ = mean_matrix(m_swap, tok_)
            sw = mean_in_off(m_swap, tok_)
            return {"swap_mean_on_text_terms": sw, "ratio_swap_over_text": {
                "in": sw["in"] / text["mean"]["in"], "off": sw["off"] / text["mean"]["off"]}, "swap_matrix": mat(Ms)}

        if d == "D1":
            for li, l in enumerate(meta["layers"]):
                act = z["act1"][li]
                dm = {al: m_of(act[:, :, A1.index(f"swap{al}")] - clean[s], ans_s, ans_t) for al in ALPHAS}
                m_grad = m_of(z["grad_dot"][li], ans_s, ans_t)
                inm, _ = split(m_grad, ok)
                out["d1_layers"][str(l)] = {
                    "vs_text": {str(al): vs_text(dm[al]) for al in ALPHAS},
                    "per_readout_R_swap1.0_frozen_terms": named(per_readout_r(dm[1.0], ok)),
                    "per_readout_R_swap1.0_text_terms": named(per_readout_r(dm[1.0], tok_)),
                    "dose_response_in": {str(al): {"actual": float(dm[al][inm].mean()),
                                                   "first_order_pred": float((al * m_grad)[inm].mean())} for al in ALPHAS}}
        act = z["actb"][di]
        dmb = {arm: m_of(act[:, :, AB.index(arm)] - clean[s], ans_s, ans_t) for arm in ["swap1.0", "swap2.0"]}
        out["band"][d] = {"vs_text": {arm[4:]: vs_text(dmb[arm]) for arm in dmb},
                          "per_readout_R_swap1.0_frozen_terms": named(per_readout_r(dmb["swap1.0"], ok)),
                          "per_readout_R_swap1.0_text_terms": named(per_readout_r(dmb["swap1.0"], tok_))}
    return out


def selftest(z, meta):
    """Each gate gets its registered failing input and must fail; m_of/R get a hand-built case."""
    clean = z["clean"][0][z["pairs"][:, 0]]
    assert not g_ident(clean + 2e-3, clean)["pass"]
    assert not g_same(1e-3)["pass"]
    v = z["valid"][0].copy()
    v[MIN_COUNTRIES - 1:] = False
    assert not g_valid(v)["pass"] and g_valid(np.ones((MIN_COUNTRIES, 4), bool))["pass"]
    ok, ans_s, ans_t = term_masks(z["valid"][0], z["answer"][0], z["pairs"])
    rng = np.random.default_rng(0)
    rand = [rng.normal(0, 1, ok.shape) for _ in range(3)]
    assert not g_pc(rand[0], rand[1:], ok)["pass"]                    # an edit no better than a random one
    assert not g_pc(np.full(ok.shape, 0.4), [np.zeros(ok.shape)] * 2, ok)["pass"]   # below the 0.5-logit floor
    assert g_pc(np.full(ok.shape, 5.0), [np.zeros(ok.shape)] * 2, ok)["pass"]
    # m_of / R on a synthetic table with every answer token distinct: an edit that raises only the target's answer
    # for the context relation gives R = 0; one that raises the target's answers for all relations gives R = 1
    nC = len(meta["countries"])
    pairs = z["pairs"]
    syn_ok, syn_s, syn_t = term_masks(np.ones((nC, 4), bool), np.arange(nC * 4).reshape(nC, 4), pairs)
    nP, nT = len(pairs), nC * 4
    d_in, d_all = np.zeros((nP, 4, nT)), np.zeros((nP, 4, nT))
    for p in range(nP):
        for a in range(4):
            d_in[p, a, syn_t[p, a]] = 1.0
            d_all[p, :, syn_t[p, a]] = 1.0
    m = m_of(d_in, syn_s, syn_t)
    inm, offm = split(m, syn_ok)
    assert np.allclose(m[inm], 1.0) and np.allclose(m[offm], 0.0)
    R, ci = r_with_ci(m, syn_ok, pairs, nC)
    assert abs(R) < 1e-12 and label(ci) == "CONTEXT-SPECIFIC", (R, ci)
    R2, ci2 = r_with_ci(m_of(d_all, syn_s, syn_t), syn_ok, pairs, nC)
    assert abs(R2 - 1) < 1e-12 and label(ci2) == "CONTEXT-INDEPENDENT", (R2, ci2)
    assert label([0.1, 0.25]) == "CONTEXT-SPECIFIC" and label([1.4, 2]) == "ANOMALOUS" and label([0.2, 0.9]) == "MIXED"
    print("selftest: every gate failed on its failing input; R = 1 for an all-relation edit")


def fmt(x):
    return f"{x:+.3f}"


def main():
    run = sys.argv[1]
    z = dict(np.load(os.path.join(run, "arrays.npz")))
    meta = json.load(open(os.path.join(run, "meta.json")))
    if "--selftest" in sys.argv:
        selftest(z, meta)
    out = analyze(z, meta)
    out["exploratory_2026-11-12"] = ex = exploratory(z, meta)
    name = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else "metrics.json"
    json.dump(out, open(os.path.join(run, name), "w"), indent=1)
    print(f"design gates: G_valid D1 {out['gates_design']['G_valid']['D1']}  D2 {out['gates_design']['G_valid']['D2']}  "
          f"G_same {out['gates_design']['G_same']}")
    print(f"{'cell':8} {'ident':>9} {'pc':>4} {'n_in':>5} {'n_off':>5} {'m_in':>7} {'m_off':>7} {'rand_in':>7} "
          f"{'rand97.5':>8} {'R':>7} {'R 95% CI':>17} {'flip':>6}  label")
    rows = [(f"L{l}", r, r["flip"]["swap1.0"]["rate"]) for l, r in out["d1_layers"].items()]
    rows += [(f"band-{d}", r, r["flip"]["swap1.0"]["rate"]) for d, r in out["band"].items()]
    for name, r, fl in rows:
        g = r["gates"]
        print(f"{name:8} {g['G_ident']['max_abs_logit_change']:9.1e} {'ok' if g['G_pc']['pass'] else 'FAIL':>4} "
              f"{r['swap1.0']['n_in']:5d} {r['swap1.0']['n_off']:5d} {fmt(r['swap1.0']['in']):>7} {fmt(r['swap1.0']['off']):>7} "
              f"{fmt(r['rand']['in']):>7} {fmt(g['G_pc']['rand_p97.5']):>8} {r['R']:7.3f} "
              f"[{r['R_ci95'][0]:7.3f},{r['R_ci95'][1]:7.3f}] {fl:6.3f}  {r['label']}")
    print("first-order ratio (pred/actual, in-context) by alpha:")
    for l, r in out["d1_layers"].items():
        print(f"  L{l}: " + "  ".join(f"a={al}: {r['first_order'][al]['in']['ratio_of_means']:.3f}" for al in r["first_order"]))
    print(f"headline: {out['headline']}")
    print(f"\n{ex['note']}\nband arm: {ex['band_arm']}")
    for d, tx in ex["text"].items():
        print(f"text baseline {d}: in {tx['mean']['in']:+.3f} off {tx['mean']['off']:+.3f} (n {tx['mean']['n_in']}/"
              f"{tx['mean']['n_off']})  R_text {tx['R_text']:.3f} [{tx['R_text_ci95'][0]:.3f},{tx['R_text_ci95'][1]:.3f}]  "
              f"per-readout R " + " ".join(f"{k}={v['R']:.3f}" for k, v in tx["per_readout_R"].items()))
    rows = [(f"L{l}", r) for l, r in ex["d1_layers"].items()] + [(f"band-{d}", r) for d, r in ex["band"].items()]
    for name_, r in rows:
        print(f"  {name_:8} swap/text in|off: " + "  ".join(
            f"a={al}: {v['ratio_swap_over_text']['in']:.3f}|{v['ratio_swap_over_text']['off']:.3f}" for al, v in r["vs_text"].items())
              + "  per-readout R (swap1.0, frozen terms) " + " ".join(
            f"{k}={v['R']:.3f}" for k, v in r["per_readout_R_swap1.0_frozen_terms"].items()))


if __name__ == "__main__":
    main()
