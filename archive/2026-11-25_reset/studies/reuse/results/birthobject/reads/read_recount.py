"""Different-model read of SPEC8 BIRTHOBJECT: an independent recount from the bank and the items alone (no import of any study script), seed 2.

    python3 read_recount.py   (paths are fixed relative to this file; writes read_recount.json beside it)

Recomputes s_P(t), g_L(t), validity, live, J/O*(t), E1 (with the shuffled-births null), E2 (J, mixed 3+3, O*, different-cases null), E3 under the
layer scale and under the pole's median and mean scales, E4 (with the one-random-pair null), the gain into t_b over the case's gain elsewhere under
the spec's entering rule (valid and mean O* > 0; SPEC5's explore_jo.py) and under the recount's stricter rule (also mean J > 0), the aligned J/O*
medians under both rules, and every quantity by stratum (layers 0-3 / 4-30; shares_document True / False), with within-stratum nulls.
"""
import collections
import json
import pathlib

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[3]                      # studies/reuse -> parents: birthobject, results, reuse, studies
RUN = HERE.parent / "1"
ITEMS = ROOT / "reuse" / "inputs" / "birthobject_items.json"
TOK = ROOT.parent / "infra" / "pg" / "olmo3_tokens.json"
NB, SEED = 2000, 2
TS = list(range(16))


def silu(x):
    return x / (1.0 + np.exp(-x))


def a_P(z, pole):
    s = 1.0 if pole.endswith("+") else -1.0
    a = s * silu(z["gP"].astype(np.float64)) * z["uP"].astype(np.float64)
    assert np.max(np.abs(a - z["aP"])) <= 1e-9 * max(1.0, np.max(np.abs(a))), (pole, "banked aP differs from sign silu(g) u")
    return a


def boot(rows, stat, rng):
    if not rows:
        return {"value": None, "lo": None, "hi": None, "n": 0}
    by = collections.defaultdict(list)
    for r in rows:
        by[r["neuron"]].append(r)
    ks = sorted(by)
    vals = []
    for _ in range(NB):
        pick = [r for k in rng.choice(len(ks), len(ks)) for r in by[ks[k]]]
        vals.append(stat(pick))
    vals = np.array(vals, float)
    vals = vals[np.isfinite(vals)]
    return {"value": float(stat(rows)), "lo": float(np.percentile(vals, 2.5)), "hi": float(np.percentile(vals, 97.5)), "n": len(rows),
            "n_neurons": len(ks)}


def medf(key):
    def f(rs):
        v = [r[key] for r in rs if np.isfinite(r[key])]
        return float(np.median(v)) if v else float("nan")
    return f


def meanf(key):
    return lambda rs: float(np.mean([float(r[key]) for r in rs]))


def conc(js):
    js = np.asarray(js, float)
    return float(np.mean(np.abs(js - np.median(js)) <= 1))


def main():
    it = json.loads(ITEMS.read_text())
    cases = it["cases"]
    tok = json.loads(TOK.read_text())
    steps = [g["step"] for g in tok["grid"]]
    logx = {t: np.log(steps[t]) for t in TS if steps[t] > 0}
    rng = np.random.default_rng(SEED)

    # g_L(t): median over the layer's neurons of |abar|, abar from the scale stage at every load
    G = np.array([np.median(np.abs(np.load(RUN / f"t{t:02d}" / "scale_stage" / "abar.npz")["abar"].astype(np.float64)), axis=1) for t in TS])
    pooled = [float(np.median(np.abs(np.load(RUN / f"t{t:02d}" / "scale_stage" / "abar.npz")["abar"].astype(np.float64)))) for t in TS]

    # s_P(t) median and mean over the 50 scale contexts, scale stage
    smed, smean = {}, {}
    for c in cases:
        p = c["pole"]
        if p in smed:
            continue
        smed[p], smean[p] = np.zeros(16), np.zeros(16)
        for t in TS:
            z = np.load(RUN / f"t{t:02d}" / "scale_stage" / "scale" / f"{p}.npz")
            assert str(z["t"]) == f"T_{t}" and str(z["pole"]) == p and z["tok"].tolist() == c["scale_tok"]
            a = a_P(z, p)
            smed[p][t], smean[p][t] = np.median(a), np.mean(a)

    rows = []
    for c in cases:
        p, L, b = c["pole"], c["layer"], c["birth"]
        nJ, nO = len(c["J_tok"]), len(c["O_tok"])
        AJ, AO = np.zeros((16, nJ)), np.zeros((16, nO))
        for t in TS:
            z = np.load(RUN / f"t{t:02d}" / "dating" / f"{p}__c{c['c']}.npz")
            assert str(z["t"]) == f"T_{t}" and str(z["pole"]) == p
            assert z["tok"].tolist() == c["J_tok"] + c["O_tok"] and z["side"].tolist() == ["J"] * nJ + ["O"] * nO
            a = a_P(z, p)
            AJ[t], AO[t] = a[:nJ], a[nJ:]
        mJ, mO = AJ.mean(1), AO.mean(1)
        S = smed[p]
        valid = S > 0.01 * S[15]
        g = G[:, L]
        live = bool(valid[b] and mO[b] > 0)
        # J/O*: spec rule (valid, mO > 0) and strict rule (also mJ > 0)
        jo = {t: mJ[t] / mO[t] for t in TS if valid[t] and mO[t] > 0}
        jos = {t: v for t, v in jo.items() if mJ[t] > 0}
        f = {t: np.log(v) for t, v in jos.items()}
        trip = [t for t in sorted(f) if t - 1 in f and t + 1 in f]
        t_break = max(trip, key=lambda t: (f[t + 1] - f[t]) - (f[t] - f[t - 1])) if trip else None
        rates = {t: (f[t + 1] - f[t]) / (logx[t + 1] - logx[t]) for t in sorted(f) if t + 1 in f and t in logx}
        t_rate = max(rates, key=rates.get) if rates else None

        def gain_of(j):
            gn = j[b] / j[b - 2] if (b in j and b - 2 in j) else float("nan")
            oth = [j[t + 2] / j[t] for t in range(14) if t in j and t + 2 in j and t + 2 != b and j[t] > 0]
            ge = float(np.median(oth)) if oth else float("nan")
            return gn, ge, (gn / ge if np.isfinite(gn) and np.isfinite(ge) and ge > 0 else float("nan"))
        gain, gelse, grel = gain_of(jo)
        gain_s, gelse_s, grel_s = gain_of(jos)
        # E3 under three scales, validity by s_P (the verdict's E3 form), case valid at b and b-2
        e3 = {}
        for nm, sc in (("g", g), ("med", smed[p]), ("mean", smean[p])):
            if valid[b] and valid[b - 2]:
                e3[nm + "J"] = (mJ[b] / sc[b]) / (mJ[b - 2] / sc[b - 2])
                e3[nm + "O"] = (mO[b] / sc[b]) / (mO[b - 2] / sc[b - 2])
            else:
                e3[nm + "J"] = e3[nm + "O"] = float("nan")

        # E2 jump times under g_L
        def jumps(A):
            out = []
            for j in range(A.shape[1]):
                cx = {t: A[t, j] / g[t] for t in TS if valid[t] and A[t, j] > 0}
                pr = [t for t in sorted(cx) if t + 1 in cx]
                if pr:
                    out.append(max(pr, key=lambda t: np.log(cx[t + 1]) - np.log(cx[t])))
            return out
        rows.append({"job": c["job"], "neuron": p[:-1], "pole": p, "layer": L, "low": L <= 3, "shared": bool(c["shares_document"]), "tercile": c["tercile"],
                     "b": b, "live": live, "valid": valid.tolist(), "mJ": mJ.tolist(), "mO": mO.tolist(), "jo": jo, "jos": jos,
                     "t_break": t_break, "t_rate": t_rate, "pairs": sorted(rates), "gain": gain, "gain_else": gelse, "grel": grel,
                     "gain_s": gain_s, "gelse_s": gelse_s, "grel_s": grel_s, **e3, "jJ": jumps(AJ), "jO": jumps(AO), "nJ": nJ, "nO": nO,
                     "AJ": AJ, "AO": AO, "g": g, "S": S})

    live = [r for r in rows if r["live"]]
    out = {"seed": SEED, "n_draw": NB, "n_cases": len(rows), "n_live": len(live), "n_neurons": len({r["neuron"] for r in rows}),
           "valid_share": {f"T_{t}": float(np.mean([r["valid"][t] for r in rows])) for t in TS},
           "g_pooled_median_by_t": pooled,
           "g_by_layer_T0_T9_T15": {L: [float(G[0, L]), float(G[9, L]), float(G[15, L])] for L in range(G.shape[1])}}

    def read(sub, tag, null_pool=None):
        """Every rule's quantity on the rows `sub`; nulls permute / draw within `null_pool` (default: sub)."""
        o = {"n": len(sub), "n_neurons": len({r["neuron"] for r in sub})}
        e1 = [r for r in sub if r["t_break"] is not None]
        for r in e1:
            r["e1"] = abs(r["t_break"] - r["b"]) <= 1
        o["E1"] = boot(e1, meanf("e1"), rng)
        tb = np.array([r["b"] for r in e1]); br = np.array([r["t_break"] for r in e1])
        n1 = np.array([np.mean(np.abs(br - rng.permutation(tb)) <= 1) for _ in range(NB)])
        o["E1_null_within"] = {"p95": float(np.percentile(n1, 95)), "median": float(np.median(n1))}
        o["E1_before_after_at"] = [int((br < tb).sum()), int((br > tb).sum()), int((br == tb).sum())]
        o["E1_median_break_minus_tb"] = float(np.median(br - tb))
        e2 = [r for r in sub if len(r["jJ"]) >= 6 and len(r["jO"]) >= 6]
        for r in e2:
            mix = [r["jJ"][x] for x in rng.choice(len(r["jJ"]), 3, replace=False)] + [r["jO"][x] for x in rng.choice(len(r["jO"]), 3, replace=False)]
            j6 = [r["jJ"][x] for x in rng.choice(len(r["jJ"]), 6, replace=False)]
            r["cJ"], r["cO"], r["cM"], r["cJ6"] = conc(r["jJ"]), conc(r["jO"]), conc(mix), conc(j6)
            r["d"], r["d6"] = r["cJ"] - r["cM"], r["cJ6"] - r["cM"]
        o["E2_diff"] = boot(e2, meanf("d"), rng)
        o["E2_J"] = boot(e2, meanf("cJ"), rng)
        o["E2_mixed"] = boot(e2, meanf("cM"), rng)
        o["E2_O"] = boot(e2, meanf("cO"), rng)
        o["E2_J6_minus_mixed"] = boot(e2, meanf("d6"), rng)
        o["E2_J_median_jump_before_tb"] = int(sum(np.median(r["jJ"]) < r["b"] for r in e2))
        o["E2_O_median_jump_before_tb"] = int(sum(np.median(r["jO"]) < r["b"] for r in e2))
        # different-cases null, same tercile, 6 cases
        pools = {t: [r for r in e2 if r["tercile"] == t] for t in (0, 1, 2)}
        if all(len(pools[r["tercile"]]) >= 7 for r in e2) and e2:
            nul = []
            for _ in range(NB):
                cs = []
                for r in e2:
                    pool = [x for x in pools[r["tercile"]] if x["job"] != r["job"]]
                    pk = [pool[k]["jJ"][rng.integers(len(pool[k]["jJ"]))] for k in rng.choice(len(pool), 6, replace=False)]
                    cs.append(conc(pk))
                nul.append(np.mean(cs))
            o["E2_diffcases_null"] = {"median": float(np.median(nul)), "p95": float(np.percentile(nul, 95))}
        for nm in ("g", "med", "mean"):
            rs = [r for r in sub if np.isfinite(r[nm + "J"])]
            o[f"E3_{nm}"] = {"J": boot(rs, medf(nm + "J"), rng), "O": boot(rs, medf(nm + "O"), rng)}
        e4 = [r for r in sub if r["t_rate"] is not None]
        cnt = collections.Counter(r["t_rate"] for r in e4)
        mode = cnt.most_common(1)[0][0]
        for r in e4:
            r["e4"] = r["t_rate"] == mode
        o["E4"] = {**boot(e4, meanf("e4"), rng), "mode_first_t": int(mode), "n_at_pair_into_tb": int(sum(r["t_rate"] == r["b"] - 1 for r in e4)),
                   "dist": {f"T_{k}": v for k, v in sorted(cnt.items())}}
        n4 = []
        for _ in range(NB):
            pk = [r["pairs"][rng.integers(len(r["pairs"]))] for r in e4]
            n4.append(collections.Counter(pk).most_common(1)[0][1] / len(e4))
        o["E4_null_within"] = {"p95": float(np.percentile(n4, 95))}
        o["gain_spec"] = {"gain": boot([r for r in sub if np.isfinite(r["gain"])], medf("gain"), rng),
                          "over_elsewhere": boot([r for r in sub if np.isfinite(r["grel"])], medf("grel"), rng),
                          "n_gain_negative": int(sum(np.isfinite(r["gain"]) and r["gain"] < 0 for r in sub)),
                          "n_jo_tb2_negative": int(sum((r["b"] - 2) in r["jo"] and r["jo"][r["b"] - 2] < 0 for r in sub))}
        o["gain_strict"] = {"gain": boot([r for r in sub if np.isfinite(r["gain_s"])], medf("gain_s"), rng),
                            "over_elsewhere": boot([r for r in sub if np.isfinite(r["grel_s"])], medf("grel_s"), rng)}
        o["JO_aligned_spec"] = {o_: (float(np.median(v)) if (v := [r["jo"][r["b"] + o_] for r in sub if (r["b"] + o_) in r["jo"]]) else None, len(v))
                                for o_ in range(-8, 4)}
        o["JO_aligned_strict"] = {o_: (float(np.median(v)) if (v := [r["jos"][r["b"] + o_] for r in sub if (r["b"] + o_) in r["jos"]]) else None, len(v))
                                  for o_ in range(-8, 4)}
        o["JO_tb_spec_median"] = float(np.median([r["jo"][r["b"]] for r in sub]))
        o["JO_tb2_spec_median"] = float(np.median([r["jo"][r["b"] - 2] for r in sub if (r["b"] - 2) in r["jo"]]))
        o["JO_T15_spec_median"] = float(np.median([r["jo"][15] for r in sub if 15 in r["jo"]]))
        o["tb_dist"] = dict(sorted(collections.Counter(r["b"] for r in sub).items()))
        o["share_birth_T12_T13"] = float(np.mean([r["b"] >= 12 for r in sub]))
        o["shared_document_share"] = float(np.mean([r["shared"] for r in sub]))
        o["share_mJ_negative_at_tb2"] = float(np.mean([r["mJ"][r["b"] - 2] <= 0 for r in sub]))
        return o

    out["whole"] = read(live, "whole")
    out["strata"] = {}
    for nm, pr in (("layers_0_3", lambda r: r["low"]), ("layers_4_30", lambda r: not r["low"]), ("shared_document", lambda r: r["shared"]),
                   ("separate_documents", lambda r: not r["shared"]), ("low_shared", lambda r: r["low"] and r["shared"]),
                   ("low_separate", lambda r: r["low"] and not r["shared"]), ("high_shared", lambda r: (not r["low"]) and r["shared"]),
                   ("high_separate", lambda r: (not r["low"]) and not r["shared"])):
        sub = [r for r in live if pr(r)]
        out["strata"][nm] = read(sub, nm) if len(sub) >= 10 else {"n": len(sub)}
    # E1 per stratum against the whole-set null (as the write-up compares) is in whole["E1_null_within"]
    pathlib.Path(HERE / "read_recount.json").write_text(json.dumps(out, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)))
    np.save(HERE / "_rows_cache.npy", np.array([{k: v for k, v in r.items()} for r in rows], dtype=object), allow_pickle=True)

    f3 = lambda b: f"{b['value']:.3f} [{b['lo']:.3f}, {b['hi']:.3f}] (n {b['n']})" if b and b["value"] is not None else "none"
    for nm, o in [("WHOLE", out["whole"])] + list(out["strata"].items()):
        if "E1" not in o:
            print(nm, o); continue
        print(f"== {nm}: n {o['n']} on {o['n_neurons']} neurons; t_b>=12 share {o['share_birth_T12_T13']:.2f}; shared {o['shared_document_share']:.2f}; mJ<=0 at t_b-2 {o['share_mJ_negative_at_tb2']:.2f}")
        print(f"  E1 {f3(o['E1'])}; within-null p95 {o['E1_null_within']['p95']:.3f} median {o['E1_null_within']['median']:.3f}; before/after/at {o['E1_before_after_at']}; median break-tb {o['E1_median_break_minus_tb']}")
        print(f"  E2 diff {f3(o['E2_diff'])}; J {f3(o['E2_J'])}; mixed {f3(o['E2_mixed'])}; O {f3(o['E2_O'])}; J6-mixed {f3(o['E2_J6_minus_mixed'])}; diffcases {o.get('E2_diffcases_null')}; Jmed<tb {o['E2_J_median_jump_before_tb']} Omed<tb {o['E2_O_median_jump_before_tb']}")
        for s in ("g", "med", "mean"):
            print(f"  E3 {s}: J {f3(o['E3_' + s]['J'])}; O {f3(o['E3_' + s]['O'])}")
        print(f"  E4 {f3(o['E4'])} mode T_{o['E4']['mode_first_t']}; null p95 {o['E4_null_within']['p95']:.3f}; at pair into tb {o['E4']['n_at_pair_into_tb']}")
        print(f"  gain spec: {f3(o['gain_spec']['gain'])}; over else {f3(o['gain_spec']['over_elsewhere'])}; n gain<0 {o['gain_spec']['n_gain_negative']}, n jo(tb-2)<0 {o['gain_spec']['n_jo_tb2_negative']}")
        print(f"  gain strict: {f3(o['gain_strict']['gain'])}; over else {f3(o['gain_strict']['over_elsewhere'])}")
        print(f"  JO at tb {o['JO_tb_spec_median']:.3f}, tb-2 {o['JO_tb2_spec_median']:.3f}, T15 {o['JO_T15_spec_median']:.3f}; tb {o['tb_dist']}")
        print("  aligned spec  ", {k: (round(v[0], 3) if v[0] is not None else None, v[1]) for k, v in o["JO_aligned_spec"].items()})
        print("  aligned strict", {k: (round(v[0], 3) if v[0] is not None else None, v[1]) for k, v in o["JO_aligned_strict"].items()})
    print("valid share", {k: round(v, 3) for k, v in out["valid_share"].items()})
    print("g pooled", [f"{x:.4g}" for x in pooled])
    print("READ_RECOUNT_OK")


if __name__ == "__main__":
    main()
