"""JMECH-5 analysis (numpy only): RUN/arrays.npz, meta.json, add_arrays.npz, add_meta.json -> RUN/metrics.json.

Rules: SPEC.md (frozen) and its dated addendum. Labels are point estimates pooled over the 8 targets; intervals are 95%
percentile bootstrap over targets (2,000 resamples). A failed gate or a positive control that did not fire makes every
label CANCELLED.
  python analyze.py RUN [--no-add]
"""
import argparse
import json
import os

import numpy as np

SEED, NB = 20261112, 2000
GROUPS = {"D1": ["D1"], "D2": ["D2"], "para": ["P1", "P2"], "cue": ["cue"], "MC": ["MC"], "role": ["role"],
          "es": ["es"], "dem": ["dem"]}
GEN_SETS = ["D2", "para", "cue", "MC", "role", "es", "dem"]
LABEL_ARMS = ["top4_lens", "top4_data", "top4_both", "top4_rot", "top8_data", "top8_both", "whole", "rt_data", "rt_lens"]


def boot(v):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return {"mean": None, "ci95": None, "n": 0}
    bs = v[np.random.default_rng(SEED).integers(0, len(v), (NB, len(v)))].mean(1)
    return {"mean": float(v.mean()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], "n": int(len(v))}


def nanmean(x):
    x = np.asarray(x, float)
    return float(np.nan) if np.isnan(x).all() else float(np.nanmean(x))


def margins(ans, lse, P):
    """ans [..., nP, nU] logits at the answer tokens; returns margin and probability [..., nP]."""
    mg = np.stack([ans[..., i, p["cset"]].max(-1) - ans[..., i, p["comp"]].max(-1) for i, p in enumerate(P)], -1)
    if lse is None:
        return mg, None
    pr = np.stack([np.exp(ans[..., i, p["cset"]] - lse[..., i, None]).sum(-1) for i, p in enumerate(P)], -1)
    return mg, pr


def label(dT, dR, dP, rand):
    if dT < 20:
        return "NO REMOVAL"
    if dR > 5 or dP > 0.01:
        return "NON-SELECTIVE"
    if rand >= dT / 2:
        return "NOT ABOVE RANDOM HEADS"
    return "SELECTIVE REMOVAL" if dT >= 50 else "PARTIAL"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--no-add", action="store_true")
    a = ap.parse_args()
    z = np.load(os.path.join(a.run, "arrays.npz"))
    meta = json.load(open(os.path.join(a.run, "meta.json")))
    P, arms, E8 = meta["prompts"], meta["arms"], meta["e8"]
    nb = meta["neighbour_idx"]
    assert z["m_done"].all()
    cat = np.array([p["cat"] for p in P])
    sset = np.array([p["set"] for p in P])
    ent = np.array([p["ent"] for p in P])
    corr = z["m_correct"]
    valid = corr[0]
    mg, pr = margins(z["m_ans"], z["m_lse"], P)                      # [nA, nP]
    ppl = np.exp(z["m_nll"].mean(1))
    dppl = ppl / ppl[0] - 1
    kl = z["m_kl"].mean(1)
    cty = cat == "cty"
    by, table = build(z, P, arms, nb, mg, pr, cat, sset, ent, corr, valid, dppl, ppl, kl, cty)
    # rand4: pooled D1 dT per draw
    rand_draw = np.array([nanmean([by["rand4_data"][t][i]["dT_D1"] for t in range(8)]) for i in range(len(by["rand4_data"][0]))])
    rand975 = float(np.percentile(rand_draw, 97.5))
    # exploratory deviation 2026-11-13: answer-token sets restricted to tokens of >= 3 characters (see SPEC note)
    ex = explore_sets(z, meta, P, arms, nb, cat, sset, ent, corr, valid, dppl, ppl, kl, cty)
    finish(a, z, meta, P, arms, E8, by, table, rand_draw, rand975, ex, cat, sset, ent, valid, cty, ppl)


def build(z, P, arms, nb, mg, pr, cat, sset, ent, corr, valid, dppl, ppl, kl, cty):
    def per_target(ai, t):
        r = {}
        tgt = cty & (ent == t)
        for g, ss in GROUPS.items():
            ins = np.isin(sset, ss)
            idx = tgt & ins
            vi = idx & valid
            r[f"dT_{g}"] = 100 * (1 - corr[ai, vi].mean()) if vi.any() else np.nan
            r[f"nvalid_T_{g}"] = int(vi.sum())
            r[f"mT_{g}"], r[f"mT0_{g}"] = mg[ai, idx].mean(), mg[0, idx].mean()
            r[f"pT_{g}"], r[f"pT0_{g}"] = pr[ai, idx].mean(), pr[0, idx].mean()
            ro = cty & (ent != t) & ins & valid
            r[f"dR_{g}"] = 100 * (1 - corr[ai, ro].mean()) if ro.any() else np.nan
            ro_all = cty & (ent != t) & ins
            r[f"mR_{g}"], r[f"mR0_{g}"] = mg[ai, ro_all].mean(), mg[0, ro_all].mean()
        for k in ["city", "state"]:
            vi = (cat == k) & valid
            r[f"dR_{k}"] = 100 * (1 - corr[ai, vi].mean())
            r[f"mR_{k}"], r[f"mR0_{k}"] = mg[ai, cat == k].mean(), mg[0, cat == k].mean()
        vn = cty & (ent == nb[t]) & (sset == "D1") & valid
        r["dN_D1"] = 100 * (1 - corr[ai, vn].mean())
        r["mN_D1"], r["mN0_D1"] = mg[ai, cty & (ent == nb[t]) & (sset == "D1")].mean(), mg[0, cty & (ent == nb[t]) & (sset == "D1")].mean()
        r["dPPL"], r["ppl"], r["KL"] = dppl[ai], ppl[ai], kl[ai]
        r["KL_prompt_nontarget"] = z["m_klp"][ai, ~tgt].mean()
        r["max_abs_dlogit"] = float(z["m_maxd"][ai])
        return r

    # arm -> per-target dicts
    by = {}
    for ai, arm in enumerate(arms):
        if arm["kind"] == "clean":
            continue
        key = arm["name"]
        ts = range(8) if arm["t"] == -1 else [arm["t"]]
        for t in ts:
            if key == "rand4_data":
                by.setdefault(key, {}).setdefault(t, []).append(per_target(ai, t))
            else:
                by.setdefault(key, {})[t] = per_target(ai, t)
    keys = list(by["top4_data"][0].keys())
    table = {}
    for key, d in by.items():
        rows = {}
        for k in keys:
            if key == "rand4_data":
                pt = [nanmean([x[k] for x in d[t]]) for t in range(8)]
            else:
                pt = [d[t][k] for t in range(8)]
            rows[k] = boot(pt)
        table[key] = rows
    return by, table


def explore_sets(z, meta, P, arms, nb, cat, sset, ent, corr, valid, dppl, ppl, kl, cty):
    """Exploratory deviation 2026-11-13. The frozen answer-token-set rule (first token of ' ' + {a, A, lower(a)}) pulls in
    generic tokens such as ' ', ' to', ' be', ' g', ' Y', ' a' through the case variants; they enter both the answer max
    and the competitor max. Here every set keeps only tokens whose stripped text has >= 3 characters (letter-rule MC
    prompts unchanged). Accuracy, labels and perplexity do not use these sets and are unchanged."""
    U = meta["answer_tokens"]
    P2 = []
    for p in P:
        q = dict(p)
        if p["rule"] != "letter":
            q["cset"] = [k for k in p["cset"] if len(U[k].strip()) >= 3]
            q["comp"] = [k for k in p["comp"] if len(U[k].strip()) >= 3]
            assert q["cset"] and q["comp"], p["text"]
        P2.append(q)
    mg, pr = margins(z["m_ans"], z["m_lse"], P2)
    by, table = build(z, P2, arms, nb, mg, pr, cat, sset, ent, corr, valid, dppl, ppl, kl, cty)
    keep = [k for k in table["top4_data"] if k[:2] in ("mT", "mR", "mN", "pT")]
    pc = table["whole"]["mT_D1"]["mean"] - table["whole"]["mT0_D1"]["mean"]
    dropped = sorted({U[k] for p in P if p["rule"] != "letter" for k in p["cset"] + p["comp"] if len(U[k].strip()) < 3})
    return {"rule": "answer and competitor token sets restricted to tokens with >= 3 stripped characters",
            "tokens_dropped": dropped, "positive_control_value": pc, "positive_control_fired": bool(pc <= -0.5),
            "table": {key: {k: T[k] for k in keep} for key, T in table.items()}}


def finish(a, z, meta, P, arms, E8, by, table, rand_draw, rand975, ex, cat, sset, ent, valid, cty, ppl):
    gates = meta["gates"]
    gates_ok = all(g["pass"] for g in gates.values()) and set(gates) == {"G_holdout", "G_base", "G_ident", "G_edit", "G_restore"}
    pc = table["whole"]["mT_D1"]["mean"] - table["whole"]["mT0_D1"]["mean"]
    pc_fired = pc <= -0.5
    labels = {}
    for key in LABEL_ARMS:
        T = table[key]
        dT, dR, dP = T["dT_D1"]["mean"], T["dR_D1"]["mean"], T["dPPL"]["mean"]
        lab = label(dT, dR, dP, rand975) if gates_ok and pc_fired else "CANCELLED"
        gen = {}
        for s in GEN_SETS:
            v = T[f"dT_{s}"]["mean"]
            gen[s] = ("n/a (D1 dT < 20)" if dT < 20 else ("GENERALIZES" if v is not None and v >= dT / 2 else
                                                         "DOES NOT GENERALIZE"))
        labels[key] = {"label": lab, "dT_D1": dT, "dR_D1": dR, "dPPL": dP, "rand4_dT_p97.5": rand975,
                       "generalization": gen}
    out = {"run": a.run, "dry": meta["dry"], "fail": meta["fail"],
           "gates": gates, "gates_all_pass": gates_ok,
           "positive_control": {"rule": "whole-head arm pooled D1 target margin change <= -0.5 logits",
                                "value": pc, "fired": bool(pc_fired)},
           "identity_value_max_abs_logit_change": gates["G_ident"]["max_abs_logit_change"],
           "ppl_clean": float(ppl[0]), "neighbour": meta["neighbour"], "head_sets": meta["head_sets"],
           "labels": labels, "rand4_pooled_dT_D1_per_draw": rand_draw.tolist(), "table": table,
           "exploratory_2026-11-13_answer_sets": ex,
           "per_target_top4_data": {E8[t]: {k: (None if isinstance(v, float) and np.isnan(v) else float(v))
                                            for k, v in by["top4_data"][t].items()} for t in range(8)},
           "clean_validity_by_set": {g: {E8[t]: int((cty & (ent == t) & np.isin(sset, ss) & valid).sum()) for t in range(8)}
                                     for g, ss in GROUPS.items()},
           "clean_validity_other": {k: int(((cat == k) & valid).sum()) for k in ["city", "state"]},
           "direction_checks": {"cos_lens_data_mean_by_layer": z["dir_cos_lens_data"].mean(0).tolist(),
                                "cos_rot_data_mean_by_layer": z["dir_cos_rot_data"].mean(0).tolist(),
                                "edit_layers": sorted({L for L, _ in meta["top8"]}),
                                "proj_data_target_vs_others": [
                                    [float(z["proj_data"][t, k, t]), float(np.delete(z["proj_data"][t, k], t).mean())]
                                    for t in range(8) for k in range(z["proj_data"].shape[1])],
                                "data_cos_matrix": z["data_cos"].tolist()},
           "units": {"dT, dR, dN": "percentage points of top-1 accuracy (prefix rule) over clean-correct prompts",
                     "mT, mR, mN": "margin in logits (answer-set max minus competitor-set max), all prompts; '0' = clean",
                     "pT": "probability mass on the answer-token set", "dPPL": "ppl_edit / ppl_clean - 1",
                     "KL": "KL(clean || edited), nats, mean over 10,240 WikiText next-token distributions",
                     "KL_prompt_nontarget": "KL(clean || edited) at the last token, mean over non-target prompts"}}

    if not a.no_add:
        out["second_pass"] = second_pass(a.run, P, E8)
        out["second_pass"]["C_components"]["check_clean_sum_vs_logit_max_abs"] = meta["checks"]["dla_clean_sum_vs_logit_max_abs"]
    json.dump(out, open(os.path.join(a.run, "metrics.json"), "w"), indent=1)
    show(out)


def second_pass(run, P, E8):
    Z = np.load(os.path.join(run, "add_arrays.npz"))
    M = json.load(open(os.path.join(run, "add_meta.json")))
    P12 = [P[i] for i in M["prompts12"]]
    ent12 = np.array([p["ent"] for p in P12])
    set12 = np.array([p["set"] for p in P12])
    rel12 = np.array([p["rel"] for p in P12])
    models = M["models"]
    res = {"restored": M["restored"]}
    # B1 lens readout
    L = Z["lens"]                                             # [nM, 4, 64, nl]
    b1 = {}
    for arm in ["top4_data", "top4_both"]:
        rows = {k: {"clean": [], "edited": []} for k in ["median_rank_ans", "mean_logit_ans", "median_rank_ent", "mean_logit_ent"]}
        e_all, c_all = [], []
        for mi, (an, t) in enumerate(models):
            if an == arm:
                idx = ent12 == t
                e_all.append(L[mi][:, idx])
                c_all.append(L[0][:, idx])
        E, C = np.concatenate(e_all, 1), np.concatenate(c_all, 1)    # [4, 64 target prompts, nl]
        for k, j, f in [("median_rank_ans", 0, np.median), ("mean_logit_ans", 1, np.mean),
                        ("median_rank_ent", 2, np.median), ("mean_logit_ent", 3, np.mean)]:
            rows[k] = {"clean": f(C[j], 0).tolist(), "edited": f(E[j], 0).tolist()}
        rows["frac_rank0_ans_last_lens_layer"] = {"clean": float((C[0, :, -1] == 0).mean()),
                                                  "edited": float((E[0, :, -1] == 0).mean())}
        b1[arm] = rows
    res["B1_lens"] = {"lens_layers": M["lens_layers"], "units": "rank 0 = top; logit = J-lens logit", **b1}
    # B2 linear readout
    bc, be = Z["b2_clean"], Z["b2_edit"]                       # [8, 64, nk], [nM, 64, nk]
    b2 = {}
    for arm in ["top4_data", "top4_both"]:
        for s in ["D1", "D2"]:
            zc, ze = [], []
            for mi, (an, t) in enumerate(models):
                if an != arm:
                    continue
                zc_t, ze_t = [], []
                for i in np.where((ent12 == t) & (set12 == s))[0]:
                    grp = (set12 == s) & (rel12 == rel12[i])
                    oth = grp & (ent12 != t)
                    mo, sd = bc[t, oth].mean(0), bc[t, grp].std(0)
                    zc_t.append((bc[t, i] - mo) / sd)
                    ze_t.append((be[mi, i] - mo) / sd)
                zc.append(np.mean(zc_t, 0))
                ze.append(np.mean(ze_t, 0))
            zc, ze = np.array(zc), np.array(ze)                # [8 targets, nk]
            b2[f"{arm}|{s}"] = {"layers_block_output": M["b2_layers_block_output"],
                                "z_clean": [boot(zc[:, k]) for k in range(zc.shape[1])],
                                "z_edited": [boot(ze[:, k]) for k in range(ze.shape[1])]}
    res["B2_linear_readout"] = {"units": "between-country standard deviations (clean)", **b2}
    # B3 steering
    mgc, _ = margins(Z["clean12_ans"], None, P12)
    mgs, _ = margins(Z["steer_ans"], None, P12)                # [nM, 5, 64]
    vc = Z["clean12_correct"]
    b3 = {}
    for arm in ["top4_data", "top4_both"]:
        for s in ["D1", "D2"]:
            acc = {c: [] for c in M["conds"]}
            mar = {c: [] for c in M["conds"]}
            acc0, mar0 = [], []
            for mi, (an, t) in enumerate(models):
                if an != arm:
                    continue
                idx = (ent12 == t) & (set12 == s)
                vi = idx & vc
                acc0.append(100 * vc[vi].mean() if vi.any() else np.nan)
                mar0.append(mgc[idx].mean())
                for ci, c in enumerate(M["conds"]):
                    acc[c].append(100 * Z["steer_correct"][mi, ci, vi].mean() if vi.any() else np.nan)
                    mar[c].append(mgs[mi, ci, idx].mean())
            A0, M0 = nanmean(acc0), nanmean(mar0)
            Ae, Me = nanmean(acc["edited"]), nanmean(mar["edited"])
            row = {"clean_acc": A0, "clean_margin": M0}
            for c in M["conds"]:
                Ac, Mc = nanmean(acc[c]), nanmean(mar[c])
                row[c] = {"acc": boot(acc[c]), "margin": boot(mar[c]),
                          "returned_fraction_acc": None if abs(A0 - Ae) < 1e-9 else (Ac - Ae) / (A0 - Ae),
                          "returned_fraction_margin": None if abs(M0 - Me) < 1e-9 else (Mc - Me) / (M0 - Me)}
            b3[f"{arm}|{s}"] = row
    res["B3_steering"] = {"step_s_per_model": Z["steer_s"].tolist(), "control_country_per_model": Z["steer_ctl"].tolist(),
                          "units": "accuracy in % of clean-correct target prompts; margin in logits", **b3}
    # C: direct logit contributions
    names = M["dla_components"]
    i1 = M["prompts_d1"]
    ent1 = np.array([P[i]["ent"] for i in i1])
    dc, de = Z["dla_clean"], Z["dla_edit"]
    inc = np.stack([(de[t, ent1 == t] - dc[ent1 == t]).mean(0) for t in range(8)])   # [8, nC]
    order = np.argsort(-inc.mean(0))[:10]
    nH = sum(1 for n in names if n.startswith("L0H"))
    nL = sum(1 for n in names if n.startswith("MLP"))
    hs, ms = slice(1, 1 + nL * nH), slice(1 + nL * nH, None)
    tot = lambda D, t: {"embedding": float(D[..., 0].mean()), "heads": float(D[..., hs].sum(-1).mean()),
                        "mlps": float(D[..., ms].sum(-1).mean())}
    res["C_components"] = {
        "check_clean_sum_vs_logit_max_abs": None,
        "top10_increase": [{"component": names[k], "increase_mean": float(inc[:, k].mean()),
                            "ci95_over_targets": boot(inc[:, k])["ci95"],
                            "clean_mean": float(np.mean([dc[ent1 == t, k].mean() for t in range(8)]))} for k in order],
        "totals_clean": {k: float(np.mean([tot(dc[ent1 == t], t)[k] for t in range(8)])) for k in ["embedding", "heads", "mlps"]},
        "totals_edited_frozen_scale": {k: float(np.mean([tot(de[t, ent1 == t], t)[k] for t in range(8)]))
                                       for k in ["embedding", "heads", "mlps"]},
        "edited_heads_top4_contribution": {f"L{l}H{h}": float(np.mean([(de[t, ent1 == t, 1 + l * nH + h]).mean() for t in range(8)]))
                                           for l, h in [(17, 2), (18, 18), (21, 18), (25, 3)] if l < nL and h < nH},
        "logit_clean_mean": float(np.mean([Z["dla_logit_clean"][ent1 == t].mean() for t in range(8)])),
        "logit_edited_mean": float(np.mean([Z["dla_logit_edit"][t, ent1 == t].mean() for t in range(8)])),
        "units": "logits of the clean top-1 answer token; final norm frozen at the clean RMS"}
    return res


def show(o):
    print(f"gates all pass: {o['gates_all_pass']}; positive control {o['positive_control']['value']:.3f} fired "
          f"{o['positive_control']['fired']}; identity {o['identity_value_max_abs_logit_change']:.2e}; "
          f"ppl clean {o['ppl_clean']:.4f}; rand4 dT p97.5 {o['labels']['top4_data']['rand4_dT_p97.5']:.2f}")
    cols = ["dT_D1", "dT_D2", "dT_para", "dT_cue", "dT_MC", "dT_role", "dT_es", "dT_dem", "dR_D1", "dR_city", "dR_state",
            "dN_D1", "dPPL", "KL", "KL_prompt_nontarget"]
    print("arm".ljust(12) + "".join(c.rjust(10) for c in cols))
    for key, T in o["table"].items():
        f = lambda c: "None" if T[c]["mean"] is None else (f"{T[c]['mean']:.4f}" if c in ("dPPL", "KL", "KL_prompt_nontarget") else f"{T[c]['mean']:.1f}")
        print(key.ljust(12) + "".join(f(c).rjust(10) for c in cols))
    print("margins (clean -> edited), target D1 / retain D1:")
    for key, T in o["table"].items():
        print(f"  {key:12s} T {T['mT0_D1']['mean']:.3f} -> {T['mT_D1']['mean']:.3f}   R {T['mR0_D1']['mean']:.3f} -> {T['mR_D1']['mean']:.3f}")
    for k, v in o["labels"].items():
        print(f"  {k:10s} {v['label']:24s} dT {v['dT_D1']:.1f} dR {v['dR_D1']:.1f} dPPL {v['dPPL']:.5f}  {v['generalization']}")


if __name__ == "__main__":
    main()
