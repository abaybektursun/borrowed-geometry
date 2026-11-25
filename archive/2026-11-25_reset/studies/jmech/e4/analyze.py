"""JMECH-E4 analysis: RUN_DIR/arrays.npz + meta.json -> RUN_DIR/metrics.json and a printed summary. Spec: SPEC.md.
  python analyze.py RUN_DIR             writes RUN_DIR/metrics.json
  python analyze.py RUN_DIR --selftest  also feeds every gate its failing input (dry run: the banked broken rows)
numpy only. Fails loud.
"""
import json
import os
import sys

import numpy as np

N_BOOT, SEED = 2000, 20261112
TOL_SELF, TOL_WHOLE, TOL_FACTOR, MIN_COUNTRIES = 1e-3, 1e-2, 1e-3, 6
REF_IN, REF_TOL = 16.833171844482422, 0.01                     # JMECH-1 run2 text reference, in-context, D1
PC_MIN = 0.5


# ------------------------------------------------------------------ terms
def terms_for(rec, don, valid, ans):
    """Counting terms of one (recipient, donor) pair: list of (hi, lo, type), type in, off (entity) or rel."""
    s, A, t, A2 = rec // 4, rec % 4, don // 4, don % 4
    out = []
    if A2 == A and t != s and valid[s, A] and valid[t, A]:
        for B in range(4):
            if valid[s, B] and valid[t, B] and ans[s, B] != ans[t, B]:
                out.append((ans[t, B], ans[s, B], "in" if B == A else "off"))
    elif t == s and A2 != A and valid[s, A] and valid[s, A2] and ans[s, A] != ans[s, A2]:
        out.append((ans[s, A2], ans[s, A], "rel"))
    return out


class Data:
    def __init__(self, run):
        self.z_ = dict(np.load(os.path.join(run, "arrays.npz")))
        self.meta = json.load(open(os.path.join(run, "meta.json")))
        z = self.z_
        self.rows, self.z, self.clean = z["rows"], z["z"], z["clean_z"]
        self.valid, self.ans, self.nC = z["valid"], z["ans"], len(self.meta["countries"])
        self.K = {k: i for i, k in enumerate(self.meta["kinds"])}
        upairs = [tuple(p) for p in z["upairs"]]
        self.uid = {p: i for i, p in enumerate(upairs)}
        self.disc = {upairs[i] for i in z["disc_idx"]}
        self.TT = {(r, d): terms_for(r, d, self.valid, self.ans) for r in range(4 * self.nC) for d in range(4 * self.nC)}
        self.index = {tuple(r): i for i, r in enumerate(self.rows.tolist())}

    def unit(self, rec, don):
        s, t = rec // 4, don // 4
        return self.uid[(min(s, t), max(s, t))] if s != t else s

    def held(self, rec, don):
        s, t = rec // 4, don // 4
        return (min(s, t), max(s, t)) not in self.disc

    def table(self, idx, z=None, types=("in", "off", "rel")):
        """For row indices idx: per term type, arrays m (patch effect), ref, unit, row (index into idx)."""
        z = self.z if z is None else z
        out = {ty: {"m": [], "ref": [], "unit": [], "row": []} for ty in types}
        for j, i in enumerate(idx):
            rec, don = int(self.rows[i, 5]), int(self.rows[i, 6])
            for hi, lo, ty in self.TT[(rec, don)]:
                if ty not in types:
                    continue
                base = self.clean[rec, hi] - self.clean[rec, lo]
                o = out[ty]
                o["m"].append(z[i, hi] - z[i, lo] - base)
                o["ref"].append(self.clean[don, hi] - self.clean[don, lo] - base)
                o["unit"].append(self.unit(rec, don))
                o["row"].append(j)
        return {ty: {k: np.array(v) for k, v in o.items()} for ty, o in out.items()}

    def sel_rows(self, **kw):
        cols = {"part": 0, "block": 1, "kind": 2, "k": 3, "draw": 4}
        m = np.ones(len(self.rows), bool)
        for k, v in kw.items():
            m &= self.rows[:, cols[k]] == (self.K[v] if k == "kind" else v)
        return np.where(m)[0]


def summ(t):
    """mean effect, mean reference, fraction (ratio of means), n."""
    if len(t["m"]) == 0:
        return {"mean": None, "ref": None, "frac": None, "n": 0}
    return {"mean": float(t["m"].mean()), "ref": float(t["ref"].mean()), "frac": float(t["m"].mean() / t["ref"].mean()),
            "n": int(len(t["m"]))}


def boot_weights(n_units, rng):
    """[N_BOOT, n_units] counts: n_units units drawn with replacement."""
    idx = rng.integers(0, n_units, (N_BOOT, n_units))
    return np.stack([np.bincount(r, minlength=n_units) for r in idx]).astype(float)


def unit_sums(t, key, umap):
    """Per-unit sum of t[key] and term count, units renumbered by umap (only units that have terms are resampled)."""
    u = np.array([umap[x] for x in t["unit"]])
    return np.bincount(u, t[key], len(umap)), np.bincount(u, None, len(umap)).astype(float)


# ------------------------------------------------------------------ gates
def g_self(D, idx):
    sel = [i for i in idx if D.rows[i, 5] == D.rows[i, 6]]
    v = float(np.abs(D.z[sel] - D.clean[D.rows[sel, 5]]).max())
    return {"pass": bool(v <= TOL_SELF), "max_abs": v, "n_rows": len(sel)}


def g_whole(D, idx):
    v = float(np.abs(D.z[idx] - D.clean[D.rows[idx, 6]]).max())
    return {"pass": bool(v <= TOL_WHOLE), "max_abs_vs_donor": v, "n_rows": int(len(idx))}


def g_factor(D, idx_factor, L):
    f, m = [], []
    for i in idx_factor:
        rec, don = int(D.rows[i, 5]), int(D.rows[i, 6])
        if rec == don:
            continue
        f.append(D.z[i] - D.clean[rec])
        m.append(D.z[D.index[(1, L, D.K["mlp"], 0, 0, rec, don)]] - D.clean[rec])
    f, m = np.array(f), np.array(m)
    rel = float(np.linalg.norm(f - m) / np.linalg.norm(m))
    return {"pass": bool(rel <= TOL_FACTOR), "rel": rel, "n_rows": len(f)}


def g_valid(valid_rule):
    n = int(valid_rule.all(1).sum())
    return {"pass": bool(n >= MIN_COUNTRIES), "n_countries_all4": n}


def g_repro(D, swap=False):
    vals = []
    for s in range(D.nC):
        for t in range(D.nC):
            for A in range(4):
                if s == t:
                    continue
                rec, don = (t * 4 + A, s * 4 + A) if swap else (s * 4 + A, t * 4 + A)
                for hi, lo, ty in D.TT[(s * 4 + A, t * 4 + A)]:
                    if ty == "in":
                        vals.append(D.clean[don, hi] - D.clean[don, lo] - (D.clean[rec, hi] - D.clean[rec, lo]))
    v = float(np.mean(vals))
    return {"pass": bool(abs(v - REF_IN) <= REF_TOL * REF_IN), "mean_in": v, "target": REF_IN, "n": len(vals)}


# ------------------------------------------------------------------ labels
def label_S(ci):
    if ci[0] > 0.2:
        return "GATE=RELATION"
    if ci[1] < -0.2:
        return "GATE=ENTITY"
    if -0.1 <= ci[0] and ci[1] <= 0.1:
        return "NO SPLIT"
    return "UNCLEAR"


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


# ------------------------------------------------------------------ analysis
def analyze(D):
    meta, z_ = D.meta, D.z_
    nL, nN, KS, K3 = meta["nL"], meta["nN"], meta["KS"], meta["K3"]
    sel = [int(x) for x in z_["sel"]]
    rels = meta["rels"]
    out = {"meta": {k: meta[k] for k in ["model", "model_sha", "lens", "dry", "gpu", "torch", "transformers", "countries",
                                          "KS", "K3", "elapsed_s"]}}

    # ---------------- gates
    gates = {"G_valid": g_valid(z_["valid_rule"]), "G_repro": g_repro(D),
             "G_whole": g_whole(D, D.sel_rows(part=0)), "G_self": {}, "G_factor": {}}
    for kd in ("attn", "mlp"):
        gates["G_self"][kd] = g_self(D, D.sel_rows(part=1, kind=kd))
    gates["G_self"]["act"] = g_self(D, D.sel_rows(part=2, kind="act"))
    for kd in ("gate", "up", "both"):
        gates["G_self"][f"{kd}_top{K3}"] = g_self(D, D.sel_rows(part=3, kind=kd, draw=-1))
        gates["G_self"][f"{kd}_all"] = g_self(D, D.sel_rows(part=3, kind=kd, draw=-2))
    gates["G_self"]["whole"] = g_self(D, D.sel_rows(part=0))
    for L in sel:
        gates["G_factor"][str(L)] = g_factor(D, D.sel_rows(part=3, kind="both", draw=-2, block=L), L)
    base_ok = gates["G_valid"]["pass"] and gates["G_repro"]["pass"] and gates["G_whole"]["pass"]
    out["gates"] = gates

    # ---------------- part 1
    p1 = {}
    for L in range(nL):
        for kd in ("attn", "mlp"):
            t = D.table(D.sel_rows(part=1, block=L, kind=kd))
            p1[f"{L}|{kd}"] = {"ent_in": summ(t["in"]), "ent_off": summ(t["off"]), "rel": summ(t["rel"])}
    ok1 = base_ok and gates["G_self"]["attn"]["pass"] and gates["G_self"]["mlp"]["pass"]
    out["part1"] = {"counts": ok1, "note": "key 'block|component'; mean = mean effect in logits, ref = mean reference "
                    "(full-prompt difference) on the same terms, frac = mean / ref", "table": p1}
    t_any = D.table(D.sel_rows(part=1, block=0, kind="mlp"))
    out["part1"]["references"] = {ty: {"ref": float(t_any[ty]["ref"].mean()), "n": int(len(t_any[ty]["ref"]))}
                                  for ty in ("in", "off", "rel")}

    # ---------------- part 2
    rng = np.random.default_rng(SEED)
    p2 = {}
    for L in sel:
        hold = [i for i in D.sel_rows(part=1, block=L, kind="mlp") if D.held(D.rows[i, 5], D.rows[i, 6])]
        t_mlp = D.table(hold, types=("in",))["in"]
        pairs = [(int(D.rows[hold[j], 5]), int(D.rows[hold[j], 6])) for j in t_mlp["row"]]
        mlp_mean = float(t_mlp["m"].mean())
        umap = {u: i for i, u in enumerate(np.unique(t_mlp["unit"]))}
        W = boot_weights(len(umap), rng)
        su_mlp, _ = unit_sums(t_mlp, "m", umap)
        rec = {"whole_mlp_heldout_mean": mlp_mean, "n_terms": len(pairs), "k": {}}
        for k in KS:
            def eff(draw):
                idx = [D.index[(2, L, D.K["act"], k, draw, r, d)] for r, d in pairs]
                return D.table(idx, types=("in",))["in"]
            tt = eff(-1)
            su, _ = unit_sums(tt, "m", umap)
            Fb = (W @ su) / (W @ su_mlp)
            rF = np.array([eff(dr)["m"].mean() / mlp_mean for dr in range(meta["n_draw2"])])
            rec["k"][str(k)] = {"F": float(tt["m"].mean() / mlp_mean), "F_ci95": [float(np.percentile(Fb, 2.5)),
                                float(np.percentile(Fb, 97.5))], "top_mean": float(tt["m"].mean()),
                                "rand_F_mean": float(rF.mean()), "rand_F_p97.5": float(np.percentile(rF, 97.5)),
                                "rand_F_max": float(rF.max())}
        p2[str(L)] = rec
    ok2 = base_ok and gates["G_self"]["act"]["pass"]
    out["part2"] = {"counts": ok2, "blocks": sel, "selection_score_discovery": [float(x) for x in z_["sel_score"]],
                    "attr_identity_rel": meta["attr_identity_rel"], "table": p2}

    # ---------------- part 3
    p3, sums = {}, {}
    consistency = 0.0
    umaps = {}
    for L in sel:
        items = sorted({(int(D.rows[i, 5]), int(D.rows[i, 6])) for i in D.sel_rows(part=3, block=L, kind="both", draw=-1)
                        if D.rows[i, 5] != D.rows[i, 6]})
        if not umaps:   # entity units: held-out unordered pairs present; relation units: countries present
            t0 = D.table([D.index[(3, L, D.K["both"], K3, -1, r, d)] for r, d in items], types=("in", "rel"))
            umaps = {dn: {u: i for i, u in enumerate(np.unique(t0[ty]["unit"]))}
                     for dn, ty in (("entity", "in"), ("relation", "rel"))}
        rec = {}
        for draw in [-1] + list(range(meta["n_draw3"])):
            e = {}
            for kd in ("gate", "up", "both"):
                idx = [D.index[(3, L, D.K[kd], K3, draw, r, d)] for r, d in items]
                t = D.table(idx, types=("in", "rel"))
                for donor, ty in (("entity", "in"), ("relation", "rel")):
                    e[(kd, donor)] = t[ty]
                    if draw == -1:
                        sums[(L, kd, donor)] = unit_sums(t[ty], "m", umaps[donor])
                if draw in (-1, 0) and kd == "both":         # Part 3 both-factor = Part 2 act patch, same neurons
                    for i, (r, d) in zip(idx, items):
                        j = D.index.get((2, L, D.K["act"], K3, draw, r, d))
                        if j is not None:
                            consistency = max(consistency, float(np.abs(D.z[i] - D.z[j]).max()))
            cell = {}
            for donor in ("entity", "relation"):
                g, u, b = (float(e[(kd, donor)]["m"].mean()) for kd in ("gate", "up", "both"))
                cell[donor] = {"gate_only": g, "up_only": u, "both": b, "gate_frac": g / b, "up_frac": u / b,
                               "gap": g + u - b, "gap_frac": (g + u - b) / b, "gate_share": g / (g + u),
                               "n": int(len(e[("both", donor)]["m"]))}
            rec["top" if draw == -1 else f"rand{draw}"] = cell
        p3[str(L)] = rec

    def pooled(cells_by_block, donor, key):
        return sum(cells_by_block[str(L)][donor][key] for L in sel)

    pool = {}
    for name in ["top"] + [f"rand{d}" for d in range(meta["n_draw3"])]:
        cb = {str(L): p3[str(L)][name] for L in sel}
        pool[name] = {}
        for donor in ("entity", "relation"):
            g, u, b = (pooled(cb, donor, k) for k in ("gate_only", "up_only", "both"))
            pool[name][donor] = {"gate_only_sum": g, "up_only_sum": u, "both_sum": b, "gate_frac": g / b,
                                 "up_frac": u / b, "gap_frac": (g + u - b) / b, "gate_share": g / (g + u),
                                 "both_mean_over_blocks": b / len(sel)}
    S = pool["top"]["relation"]["gate_share"] - pool["top"]["entity"]["gate_share"]
    We = boot_weights(len(umaps["entity"]), np.random.default_rng(SEED + 1))
    Wr = boot_weights(len(umaps["relation"]), np.random.default_rng(SEED + 2))

    def boot_e(L, kd, donor):
        s_, c_ = sums[(L, kd, donor)]
        Wd = We if donor == "entity" else Wr
        return (Wd @ s_) / (Wd @ c_)

    share_b, denom_ci = {}, {}
    for donor in ("entity", "relation"):
        gsum = sum(boot_e(L, "gate", donor) for L in sel)
        usum = sum(boot_e(L, "up", donor) for L in sel)
        share_b[donor] = gsum / (gsum + usum)
        denom_ci[donor] = [float(np.percentile(gsum + usum, 2.5)), float(np.percentile(gsum + usum, 97.5))]
    Sb = share_b["relation"] - share_b["entity"]
    S_ci = [float(np.percentile(Sb, 2.5)), float(np.percentile(Sb, 97.5))]
    reasons = []
    for gname in ["act", f"gate_top{K3}", f"up_top{K3}", f"both_top{K3}", "gate_all", "up_all", "both_all"]:
        if not gates["G_self"][gname]["pass"]:
            reasons.append(f"G_self {gname} failed")
    for L in sel:
        if not gates["G_factor"][str(L)]["pass"]:
            reasons.append(f"G_factor block {L} failed")
    if not base_ok:
        reasons.append("G_valid, G_repro or G_whole failed")
    for donor in ("entity", "relation"):
        b = pool["top"][donor]["both_mean_over_blocks"]
        rmax = max(pool[f"rand{d}"][donor]["both_mean_over_blocks"] for d in range(meta["n_draw3"]))
        if b < PC_MIN or b <= rmax:
            reasons.append(f"{donor}: pooled both-factor {b:.3f} < {PC_MIN} or <= random max {rmax:.3f}")
        if denom_ci[donor][0] <= 0 <= denom_ci[donor][1]:
            reasons.append(f"{donor}: interval of pooled gate+up contains 0 {denom_ci[donor]}")
    out["part3"] = {"blocks": sel, "per_block": p3, "pooled": pool, "S": S, "S_ci95": S_ci,
                    "gate_share_ci95": {dn: [float(np.percentile(share_b[dn], 2.5)), float(np.percentile(share_b[dn], 97.5))]
                                        for dn in share_b},
                    "denominator_ci95": denom_ci, "label_from_interval": label_S(S_ci),
                    "label": label_S(S_ci) if not reasons else "DOES NOT COUNT", "does_not_count_reasons": reasons,
                    "both_part3_vs_act_part2_max_abs": consistency}

    # ---------------- part 4
    pops, src = meta["pops"], [int(x) for x in z_["src"]]
    med = np.nanmedian(z_["gnorm"], -1)
    rmed = med[pops.index("random")]
    gain = {p: (med[i] / rmed) for i, p in enumerate(pops)}
    opt_gain = np.median(z_["opt_norm"], -1) / rmed
    ratio_raw, ratio_cent = gain["J"] / gain["rotated"], gain["centered"] / gain["rotated"]
    win = [i for i, l in enumerate(src) if 10 <= l <= 29] if not meta["dry"] else list(range(len(src)))
    run_len = 5 if not meta["dry"] else 2
    reasons4 = []
    if (opt_gain[win] < 3).any():
        reasons4.append(f"optimized median gain < 3 at source layers {[src[i] for i in win if opt_gain[i] < 3]}")
    if ((gain["random2"] < 0.9) | (gain["random2"] > 1.1)).any():
        reasons4.append("random2 median gain outside [0.9, 1.1]")
    lab = label_gain(ratio_raw[win], ratio_cent[win], run_len)
    out["part4"] = {"source_layers": src, "a_l_mean_resid_norm": [float(z_["resid_mean_norm"][l]) for l in src],
                    "median_gain": {p: [float(x) for x in gain[p]] for p in pops},
                    "median_gain_optimized": [float(x) for x in opt_gain],
                    "ratio_raw_J_over_rotated": [float(x) for x in ratio_raw],
                    "ratio_cent_over_rotated": [float(x) for x in ratio_cent],
                    "J_population_mean_norm": [float(x) for x in z_["jmean_norm"]],
                    "longest_run_raw_ge3_in_window": longest_run(ratio_raw[win] >= 3),
                    "label_from_ratios": lab, "label": lab if not reasons4 else "DOES NOT COUNT",
                    "does_not_count_reasons": reasons4, "lstar": meta["lstar"],
                    "top1pct_share_median": {"J": float(np.median(z_["share_J"])), "rotated": float(np.median(z_["share_rot"]))},
                    "csum_err": meta["part4_csum_err"], "mlp_recompute_rel": meta["part4_mlp_recompute_rel"]}

    # ---------------- samples: MLP patch, entity donor, held-out, block with the largest held-out MLP effect
    Lb = max(sel, key=lambda L: p2[str(L)]["whole_mlp_heldout_mean"])
    vocab = {int(k): v for k, v in meta["vocab"].items()}
    tok5 = lambda ids, ps: [[vocab[int(i)], round(float(p), 4)] for i, p in zip(ids, ps)]
    samples = {}
    for i in D.sel_rows(part=1, block=Lb, kind="mlp"):
        rec, don = int(D.rows[i, 5]), int(D.rows[i, 6])
        if not D.held(rec, don) or not any(ty == "in" for _, _, ty in D.TT[(rec, don)]):
            continue
        s, t, A = rec // 4, don // 4, rec % 4
        flip = int(D.z_["ti"][i, 0]) == int(z_["ans_tok"][t, A])
        key = "flipped_to_donor_answer" if flip else "not_flipped"
        if key in samples:
            continue
        hi, lo, _ = [x for x in D.TT[(rec, don)] if x[2] == "in"][0]
        samples[key] = {"block": Lb, "component": "mlp", "recipient_prompt": meta["prompts"][rec],
                        "donor_prompt": meta["prompts"][don], "recipient_clean_top5": tok5(z_["clean_ti"][rec], z_["clean_tp"][rec]),
                        "donor_clean_top5": tok5(z_["clean_ti"][don], z_["clean_tp"][don]),
                        "patched_top5": tok5(z_["ti"][i], z_["tp"][i]),
                        "m_ent_in": float(D.z[i, hi] - D.z[i, lo] - (D.clean[rec, hi] - D.clean[rec, lo])),
                        "reference": float(D.clean[don, hi] - D.clean[don, lo] - (D.clean[rec, hi] - D.clean[rec, lo]))}
        if len(samples) == 2:
            break
    out["samples"] = samples
    return out


def selftest(D, out):
    """Every gate fed its failing input; label functions on hand-built cases."""
    res = {}
    if D.meta["dry"]:
        res["G_self_next_country"] = g_self_like = float(np.abs(D.z[D.sel_rows(part=91)] -
                                                                D.clean[D.rows[D.sel_rows(part=91), 5]]).max())
        assert g_self_like > TOL_SELF, g_self_like
        gw = g_whole(D, D.sel_rows(part=92))   # the SPEC's registered input: cannot fail (deviation 2026-11-12)
        res["G_whole_skip_mlp0_registered_cannot_fail"] = gw
        assert gw["max_abs_vs_donor"] == 0.0, gw
        gw = g_whole(D, D.sel_rows(part=94))
        res["G_whole_skip_attn0"] = gw
        assert not gw["pass"], gw
        for L in [int(x) for x in D.z_["sel"]]:
            gf = g_factor(D, D.sel_rows(part=93, block=L), L)
            res[f"G_factor_gate_only_block{L}"] = gf
            assert not gf["pass"], gf
        gv = g_valid(D.z_["valid_rule"])
        res["G_valid_random_model"] = gv
        assert not gv["pass"], gv
        assert not out["gates"]["G_repro"]["pass"], out["gates"]["G_repro"]
        res["G_repro_random_model"] = out["gates"]["G_repro"]
        br = D.meta["attr_identity_broken_rel"]
        res["attr_identity_shuffled"] = br
        assert all(v > 1e-4 for v in br.values()), br
    grs = g_repro(D, swap=True)
    res["G_repro_s_t_exchanged"] = grs
    assert not grs["pass"], grs
    assert not g_valid(np.zeros((14, 4), bool))["pass"] and g_valid(np.ones((6, 4), bool))["pass"]
    assert label_S([0.25, 0.6]) == "GATE=RELATION" and label_S([-0.6, -0.21]) == "GATE=ENTITY"
    assert label_S([-0.05, 0.08]) == "NO SPLIT" and label_S([-0.15, 0.05]) == "UNCLEAR" and label_S([0.1, 0.5]) == "UNCLEAR"
    one, three, five = np.ones(20), np.full(20, 3.5), np.full(20, 5.0)
    assert label_gain(one, one, 5) == "NOT AMPLIFIED"
    assert label_gain(five, five, 5) == "AMPLIFIED"
    assert label_gain(five, np.full(20, 2.0), 5) == "AMPLIFIED-BUT-SHARED-DIRECTION"   # centered keeps 1/4 of the excess
    r = np.where(np.arange(20) % 5 == 4, 1.0, 3.5)                                   # runs of 4 only
    assert label_gain(r, r, 5) == "NOT AMPLIFIED" and label_gain(three, three, 5) == "AMPLIFIED"
    res["labels"] = "label_S and label_gain gave the registered label on 10 hand-built cases"
    print("selftest passed:", json.dumps(res, default=str)[:2000])
    return res


def main():
    run = sys.argv[1]
    D = Data(run)
    out = analyze(D)
    if "--selftest" in sys.argv:
        out["selftest"] = selftest(D, out)
    json.dump(out, open(os.path.join(run, "metrics.json"), "w"), indent=1)
    g = out["gates"]
    print("gates:", json.dumps({k: (v if k != "G_self" else {kk: vv["max_abs"] for kk, vv in v.items()})
                                for k, v in g.items()}, default=str))
    print(f"part1 counts={out['part1']['counts']} references {out['part1']['references']}")
    print(f"{'blk':>3} {'comp':>4} {'ent_in':>8} {'frac':>6} {'ent_off':>8} {'frac':>6} {'rel':>8} {'frac':>6}")
    for key, r in out["part1"]["table"].items():
        L, kd = key.split("|")
        f = lambda x: f"{x['mean']:8.3f} {x['frac']:6.3f}" if x["n"] else f"{'-':>8} {'-':>6}"
        print(f"{L:>3} {kd:>4} {f(r['ent_in'])} {f(r['ent_off'])} {f(r['rel'])}")
    print(f"part2 blocks {out['part2']['blocks']} counts={out['part2']['counts']}")
    for L, r in out["part2"]["table"].items():
        print(f"  L{L} whole-MLP held-out {r['whole_mlp_heldout_mean']:.3f} (n {r['n_terms']}): " + "  ".join(
            f"k={k}: F={v['F']:.3f} [{v['F_ci95'][0]:.3f},{v['F_ci95'][1]:.3f}] rand {v['rand_F_mean']:.3f}/{v['rand_F_p97.5']:.3f}"
            for k, v in r["k"].items()))
    p3 = out["part3"]
    print(f"part3 S={p3['S']:.3f} CI {p3['S_ci95']} label {p3['label']} reasons {p3['does_not_count_reasons']}")
    for dn, v in p3["pooled"]["top"].items():
        print(f"  pooled {dn}: gate_frac {v['gate_frac']:.3f} up_frac {v['up_frac']:.3f} gap_frac {v['gap_frac']:.3f} "
              f"share {v['gate_share']:.3f} both/block {v['both_mean_over_blocks']:.3f}")
    p4 = out["part4"]
    print(f"part4 label {p4['label']} ({p4['label_from_ratios']}) reasons {p4['does_not_count_reasons']} l*={p4['lstar']}")
    for i, l in enumerate(p4["source_layers"]):
        print(f"  l={l:2d} a={p4['a_l_mean_resid_norm'][i]:8.2f} " + " ".join(
            f"{p}={p4['median_gain'][p][i]:.2f}" for p in p4["median_gain"]) +
              f" opt={p4['median_gain_optimized'][i]:.2f} raw={p4['ratio_raw_J_over_rotated'][i]:.2f} "
              f"cent={p4['ratio_cent_over_rotated'][i]:.2f}")
    print("samples:", json.dumps(out["samples"], ensure_ascii=False)[:1500])


if __name__ == "__main__":
    main()
