"""READ_e2 recount (independent reader). Own code only: no import from the study's scripts or infra/pg.
Reads the E2 bank in the main worktree by absolute path (read-only) and writes recount_e2.json beside this file.

    /Users/abaybektursun/projects/interp_research-neurons-harvest/.venv/bin/python recount_e2.py
"""
import json
import pathlib
import re

import numpy as np

BANK = pathlib.Path("/Users/abaybektursun/projects/interp_research/studies/instruments/results/e2/bank")
ABAR = pathlib.Path("/Users/abaybektursun/projects/interp_research/studies/alwayson/results/1/abar.npz")
OUT = pathlib.Path(__file__).resolve().parent / "recount_e2.json"
ARMS = ["base", "E", "D", "A", "P16", "P64", "P256", "R_norm", "R_KL"]
CAP = 8192
N_GRAM, D_MAX = 10, 45          # three occurrences at p, p+d, p+2d inside 100 tokens: p+2d+10 <= p+100
BLOCKS = [15, 19]


# ---------------------------------------------------------------- my rep detector (rolling hash, then verified)
def rep_onset(ids):
    x = np.asarray(ids, dtype=np.int64)
    L = x.size
    if L < 3 * N_GRAM:
        return None
    w = np.lib.stride_tricks.sliding_window_view(x, N_GRAM)
    h = (w * np.array([1000003 ** k % (2 ** 31 - 1) for k in range(N_GRAM)], dtype=np.int64)).sum(1)
    best = None
    for d in range(N_GRAM, D_MAX + 1):
        if 2 * d >= h.size:
            break
        m = (h[:-2 * d] == h[d:-d]) & (h[d:-d] == h[2 * d:])
        for p in np.flatnonzero(m):
            if best is not None and p >= best[0]:
                break
            if (w[p] == w[p + d]).all() and (w[p + d] == w[p + 2 * d]).all():
                best = (int(p), d)
                break
    return None if best is None else (best[0], best[0] + best[1])


# ---------------------------------------------------------------- my accuracy (boxed after the first </think>, light normalisation)
def last_boxed(s):
    i = s.rfind("\\boxed{")
    if i < 0:
        return None
    j, depth = i + len("\\boxed{"), 1
    k = j
    while k < len(s) and depth:
        depth += {"{": 1, "}": -1}.get(s[k], 0)
        k += 1
    return s[j:k - 1] if depth == 0 else None


def norm(a):
    a = a.strip()
    a = re.sub(r"\\text\{([^}]*)\}", r"\1", a)
    for t in ("\\left", "\\right", "\\!", "\\,", "\;", "\\ ", "$", " "):
        a = a.replace(t, "")
    a = a.replace("dfrac", "frac").replace("tfrac", "frac").replace("^\\circ", "").replace("^{\\circ}", "")
    a = a.rstrip(".")
    return a


def my_accuracy(text, gold):
    if "</think>" not in text:
        return False, None
    b = last_boxed(text.split("</think>", 1)[1])
    return (b is not None and norm(b) == norm(gold)), b


# ---------------------------------------------------------------- statistics
def draws(n, seed, B=2000):
    return np.random.default_rng(seed).integers(0, n, (B, n))


def iv(x):
    x = x[np.isfinite(x)]
    return [round(float(np.percentile(x, 2.5)), 4), round(float(np.percentile(x, 97.5)), 4)]


def km_median(onsets):
    """All censoring sits at the cap, so the KM median is the empirical one: the first onset at which the share with onset <= t
    reaches 0.5; None when it does not within the cap."""
    t = np.sort(np.array([o for o in onsets if o is not None], dtype=float))
    need = int(np.ceil(0.5 * len(onsets)))
    return float(t[need - 1]) if t.size >= need else None


def first_diff(a, b):
    m = min(len(a), len(b))
    x, y = np.asarray(a[:m]), np.asarray(b[:m])
    d = np.flatnonzero(x != y)
    return int(d[0]) if d.size else (m if len(a) != len(b) else None)


def main():
    out = {}
    recs = {}
    for a in ARMS:
        rows = [json.loads(l) for l in open(BANK / f"gen_{a}/generations/{a}.jsonl")]
        rows.sort(key=lambda r: r["problem_index"])
        assert [r["problem_index"] for r in rows] == list(range(300)), a
        recs[a] = rows
    n = 300

    # 1. flags from my own code against the banked ones
    flags, mism = {}, {}
    for a in ARMS:
        rep, o1, o2, acc, cut, macc = [], [], [], [], [], []
        mm = {"rep": 0, "onset_first": 0, "onset_second": 0, "accuracy": 0, "cut": 0, "accuracy_cases": []}
        for r in recs[a]:
            on = rep_onset(r["ids"])
            fires = on is not None
            ok, b = my_accuracy(r["text"], r["answer"])
            boxed_after = "</think>" in r["text"] and "\\boxed{" in r["text"].split("</think>", 1)[1]
            c = (r["n_new"] >= CAP) and not boxed_after
            rep.append(fires); o1.append(on[0] if fires else None); o2.append(on[1] if fires else None); macc.append(ok); cut.append(c)
            acc.append(bool(r["accuracy"]))
            mm["rep"] += fires != bool(r["rep"])
            mm["onset_first"] += (on[0] if fires else None) != r["onset_first"]
            mm["onset_second"] += (on[1] if fires else None) != r["onset_second"]
            mm["cut"] += c != bool(r["cut"])
            if ok != bool(r["accuracy"]):
                mm["accuracy"] += 1
                mm["accuracy_cases"].append({"problem_index": r["problem_index"], "boxed": b, "gold": r["answer"], "job": r["accuracy"], "mine": ok})
        flags[a] = {"rep": np.array(rep, float), "o1": o1, "o2": o2, "acc": np.array(acc, float), "myacc": np.array(macc, float),
                    "cut": np.array(cut, float), "n_new": np.array([r["n_new"] for r in recs[a]]), "eos": np.array([r["eos"] for r in recs[a]], float)}
        mism[a] = mm
    out["flag_mismatches_mine_vs_job"] = mism

    # 2. shares per arm
    out["per_arm"] = {a: {"rep": round(flags[a]["rep"].mean(), 4), "cut": round(flags[a]["cut"].mean(), 4), "accuracy_job": round(flags[a]["acc"].mean(), 4),
                          "accuracy_mine": round(flags[a]["myacc"].mean(), 4), "n_correct": int(flags[a]["acc"].sum()), "eos_share": round(flags[a]["eos"].mean(), 4),
                          "n_new_median": float(np.median(flags[a]["n_new"])),
                          "km_median_first": km_median(flags[a]["o1"]), "km_median_second": km_median(flags[a]["o2"])} for a in ARMS}

    # 3. paired reductions and rules, seeds 1 and 2 (the verdict used seed 0 through its own draw matrix)
    rep = {a: flags[a]["rep"] for a in ARMS}
    Rp = {a: rep["base"] - rep[a] for a in ARMS[1:]}
    rules = {}
    for seed in (1, 2):
        M = draws(n, seed)
        Rb = {a: Rp[a][M].mean(1) for a in ARMS[1:]}
        s = {f"R_{a}": [round(float(Rp[a].mean()), 4), iv(Rb[a])] for a in ARMS[1:]}
        with np.errstate(divide="ignore", invalid="ignore"):
            q = np.where(Rb["E"] == 0, np.nan, Rb["P64"] / Rb["E"])
        s["R2_Q"] = [round(float(Rp["P64"].mean() / Rp["E"].mean()), 4), iv(q)]
        s["R3_frozen_P64_minus_max_D_A_per_draw"] = [round(float(Rp["P64"].mean() - max(Rp["D"].mean(), Rp["A"].mean())), 4), iv(Rb["P64"] - np.maximum(Rb["D"], Rb["A"]))]
        s["R3_coordinator_P64_minus_D"] = [round(float((Rp["P64"] - Rp["D"]).mean()), 4), iv(Rb["P64"] - Rb["D"])]
        s["R4_E_minus_D"] = [round(float((Rp["E"] - Rp["D"]).mean()), 4), iv(Rb["E"] - Rb["D"])]
        s["R6_KL_minus_norm"] = [round(float((Rp["R_KL"] - Rp["R_norm"]).mean()), 4), iv(Rb["R_KL"] - Rb["R_norm"])]
        for a in ("E", "D", "P64", "A", "P256"):
            s[f"R_{a}_minus_R_KL"] = [round(float((Rp[a] - Rp["R_KL"]).mean()), 4), iv(Rb[a] - Rb["R_KL"])]
            s[f"R_{a}_over_R_KL"] = [round(float(Rp[a].mean() / Rp["R_KL"].mean()), 3), iv(Rb[a] / Rb["R_KL"])]
            s[f"R_{a}_minus_R_norm"] = [round(float((Rp[a] - Rp["R_norm"]).mean()), 4), iv(Rb[a] - Rb["R_norm"])]
        s["R_P256_minus_R_E"] = [round(float((Rp["P256"] - Rp["E"]).mean()), 4), iv(Rb["P256"] - Rb["E"])]
        s["R_P64_minus_R_P16"] = [round(float((Rp["P64"] - Rp["P16"]).mean()), 4), iv(Rb["P64"] - Rb["P16"])]
        s["R_P256_minus_R_P64"] = [round(float((Rp["P256"] - Rp["P64"]).mean()), 4), iv(Rb["P256"] - Rb["P64"])]
        acc = {a: flags[a]["acc"] for a in ARMS}
        s["acc_minus_base"] = {a: [round(float((acc[a] - acc["base"]).mean()), 4), iv((acc[a] - acc["base"])[M].mean(1))] for a in ARMS[1:]}
        # KM median of the onset with a bootstrap over problems
        kmb = {}
        for a in ("base", "E", "D", "P64", "A"):
            o = flags[a]["o1"]
            meds = np.array([np.nan if (m := km_median([o[i] for i in row])) is None else m for row in M[:500]])
            kmb[a] = {"share_not_reached": round(float(np.isnan(meds).mean()), 3),
                      "iv_reached": [float(np.nanpercentile(meds, 2.5)), float(np.nanpercentile(meds, 97.5))] if (~np.isnan(meds)).any() else None}
        s["km_median_first_bootstrap_500"] = kmb
        rules[f"seed{seed}"] = s
    out["rules"] = rules

    # 4. held-out split: A0 (SPEC2's base answers, the ranking contexts) covers problems 0-199; 200-299 are outside the rankings
    M1 = draws(100, 1)
    M2 = draws(200, 1)
    out["in_vs_out_of_ranking_contexts"] = {a: {"R_0_199": [round(float(Rp[a][:200].mean()), 4), iv(Rp[a][:200][M2].mean(1))],
                                                "R_200_299": [round(float(Rp[a][200:].mean()), 4), iv(Rp[a][200:][M1].mean(1))]} for a in ARMS[1:]}

    # 5. divergence of each arm from base, and E from D
    div = {}
    for a in ARMS[1:]:
        fd = [first_diff(recs[a][i]["ids"], recs["base"][i]["ids"]) for i in range(n)]
        same = sum(f is None for f in fd)
        fdv = np.array([CAP if f is None else f for f in fd], float)
        div[a] = {"identical_to_base": same, "first_diff_median": float(np.median(fdv)), "first_diff_q10_q90": [float(np.percentile(fdv, 10)), float(np.percentile(fdv, 90))]}
        o = flags["base"]["o1"]
        after = [i for i in range(n) if o[i] is not None and fdv[i] > o[i]]
        div[a]["base_rep_problems_where_arm_diverges_after_base_onset"] = len(after)
    out["divergence_from_base"] = div
    fdED = np.array([CAP if (f := first_diff(recs["E"][i]["ids"], recs["D"][i]["ids"])) is None else f for i in range(n)], float)
    tab = {f"E{e}_D{d}": int(((rep["E"] == e) & (rep["D"] == d)).sum()) for e in (0, 1) for d in (0, 1)}
    early = fdED <= np.percentile(fdED, 100 / 3)
    late = ~early
    Me, Ml = draws(int(early.sum()), 1), draws(int(late.sum()), 1)
    dED = Rp["E"] - Rp["D"]
    out["E_vs_D"] = {"rep_2x2": tab, "identical_answers": int((fdED == CAP).sum()), "first_diff_median": float(np.median(fdED)),
                     "first_diff_tercile_cut": float(np.percentile(fdED, 100 / 3)),
                     "R_E_minus_R_D_early_divergence_tercile": [int(early.sum()), round(float(dED[early].mean()), 4), iv(dED[early][Me].mean(1)),
                                                                 round(float(Rp["E"][early].mean()), 4), round(float(Rp["D"][early].mean()), 4)],
                     "R_E_minus_R_D_rest": [int(late.sum()), round(float(dED[late].mean()), 4), iv(dED[late][Ml].mean(1))]}
    fdRR = [first_diff(recs["R_norm"][i]["ids"], recs["R_KL"][i]["ids"]) for i in range(n)]
    out["R_norm_vs_R_KL"] = {"identical_answers": sum(f is None for f in fdRR), "rep_agree": int((rep["R_norm"] == rep["R_KL"]).sum()),
                             "rep_2x2": {f"N{e}_K{d}": int(((rep["R_norm"] == e) & (rep["R_KL"] == d)).sum()) for e in (0, 1) for d in (0, 1)}}

    # 6. collateral
    col = np.load(BANK / "collateral/collateral.npz")
    assert [str(x) for x in col["arms"]] == ARMS
    nll, kl = col["nll"], col["kl"]
    Mw = draws(nll.shape[1], 1)
    coll = {}
    for i, a in enumerate(ARMS[1:], start=1):
        dl = nll[i] - nll[0]
        coll[a] = {"delta_loss": round(float(dl.mean()), 5), "delta_loss_iv": iv(dl[Mw].mean(1)), "kl": round(float(kl[i].mean()), 5), "kl_iv": iv(kl[i][Mw].mean(1)),
                   "kl_first200": round(float(kl[i][:200].mean()), 5), "R_per_kl": round(float(Rp[a].mean() / kl[i].mean()), 1),
                   "R_per_delta_loss": round(float(Rp[a].mean() / dl.mean()), 1), "delta_loss_over_kl": round(float(dl.mean() / kl[i].mean()), 3)}
    iK, iP = ARMS.index("R_KL"), ARMS.index("P64")
    coll["kl_ratio_R_KL_over_P64_500"] = round(float(kl[iK].mean() / kl[iP].mean()), 4)
    coll["kl_ratio_R_KL_over_P64_first200"] = round(float(kl[iK][:200].mean() / kl[iP][:200].mean()), 4)
    coll["kl_ratio_R_KL_over_P64_500_iv"] = iv(kl[iK][Mw].mean(1) / kl[iP][Mw].mean(1))
    coll["kl_ratio_R_KL_over_R_norm_500"] = round(float(kl[iK].mean() / kl[ARMS.index("R_norm")].mean()), 3)
    out["collateral"] = coll

    # 7. rankings from the banked delta_a and u_proj, my own top-k
    z = np.load(BANK / "rank/rankings.npz")
    ab = np.load(ABAR)
    up, da, dah = z["u_proj"], z["delta_a"], z["delta_a_half"]
    assert np.allclose(up, ab["u_proj"])
    colnorm = ab["colnorm"][BLOCKS]
    mabs = ab["mabs"][BLOCKS]
    unorm = np.linalg.norm(ab["u"], axis=1)

    def top(score, k):
        return [sorted(np.argsort(-row, kind="stable")[:k].tolist()) for row in score]

    mine = {"D": top(np.abs(up), 64), "A": top(np.abs(da), 64), "P16": top(np.abs(up * da), 16), "P64": top(np.abs(up * da), 64),
            "P256": top(np.abs(up * da), 256), "P64_signed_pos": top(up * da, 64), "P64_signed_neg": top(-up * da, 64), "A_signed": top(da, 64)}
    bank = {a: [sorted(z[f"cols_{a}"][b].tolist()) for b in range(2)] for a in [str(x) for x in z["arms"]]}
    eq = {a: mine[a] == bank[a] for a in ("D", "A", "P16", "P64", "P256")}
    E = bank["E"]

    def ov(s1, s2):
        return [len(set(x) & set(y)) for x, y in zip(s1, s2)]

    rec = {a: ov(mine[a], E) for a in mine}
    sp = []
    for b in range(2):
        x, y = np.abs(up[b] * dah[0, b]), np.abs(up[b] * dah[1, b])
        rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
        sp.append(round(float(np.corrcoef(rx, ry)[0, 1]), 4))
    stab = ov(top(np.abs(up * dah[0]), 64), top(np.abs(up * dah[1]), 64))
    out["rankings"] = {"my_sets_equal_bank": eq, "recovery_per_block": rec, "recovery_total": {a: sum(v) for a, v in rec.items()},
                       "stability_spearman": sp, "stability_top64_overlap": [stab, sum(stab)], "u_norm": unorm.tolist(),
                       "overlaps": {"D_P64": ov(bank["D"], bank["P64"]), "D_A": ov(bank["D"], bank["A"]), "A_P64": ov(bank["A"], bank["P64"]),
                                    "E_shift_E": ov(bank["E_shift"], E), "R_E": ov(bank["R_norm"], E), "P64_P256": ov(bank["P64"], bank["P256"])}}

    # 8. per set: edit size, column norms, alignment, activation, signed push
    sets = {**{a: bank[a] for a in ("E", "D", "A", "P16", "P64", "P256", "R_norm", "E_shift")}, "E_and_D": [sorted(set(x) & set(y)) for x, y in zip(E, bank["D"])]}
    strength = {a: z[f"strength_{a}"] for a in [str(x) for x in z["arms"]]}
    st = {}
    tot2 = (up ** 2)
    for a, S in sets.items():
        row = {}
        for b in range(2):
            c = np.array(S[b])
            s = float(strength[a][b]) if a in strength else 6.0
            row[str(BLOCKS[b])] = {
                "n": int(c.size), "frob_dW": round(s * unorm[b] * float(np.sqrt((up[b, c] ** 2).sum())), 4),
                "share_of_sum_uW2_top64_max": round(float((up[b, c] ** 2).sum() / np.sort(tot2[b])[::-1][:64].sum()), 3),
                "colnorm_median": round(float(np.median(colnorm[b, c])), 4), "colnorm_mean": round(float(colnorm[b, c].mean()), 4),
                "colnorm_pctile_median": round(float(np.median([(colnorm[b] < colnorm[b, j]).mean() for j in c])), 3),
                "abs_uW_median": round(float(np.median(np.abs(up[b, c]))), 4), "cos_median": round(float(np.median(np.abs(up[b, c]) / colnorm[b, c])), 3),
                "mabs_median": round(float(np.median(mabs[b, c])), 4), "abs_da_median": round(float(np.median(np.abs(da[b, c]))), 4),
                "signed_push_sum_s_uW_da": round(s * float((up[b, c] * da[b, c]).sum()), 3),
                "n_negative_product": int((up[b, c] * da[b, c] < 0).sum()),
                "activation_weighted_dW": round(s * float(np.sqrt(((up[b, c] * mabs[b, c]) ** 2).sum())), 4)}
        st[a] = row
    out["per_set"] = st
    # E's u-mass carried by the columns E shares with D
    out["E_mass_in_E_and_D"] = [round(float((up[b, sets["E_and_D"][b]] ** 2).sum() / (up[b, E[b]] ** 2).sum()), 3) for b in range(2)]
    out["D_mass_in_E_and_D"] = [round(float((up[b, sets["E_and_D"][b]] ** 2).sum() / (up[b, bank["D"][b]] ** 2).sum()), 3) for b in range(2)]
    # R_norm strength check: 6 * sqrt(sum_P64 uW^2 / sum_R uW^2)
    out["R_norm_strength_recomputed"] = [round(6 * float(np.sqrt((up[b, bank["P64"][b]] ** 2).sum() / (up[b, bank["R_norm"][b]] ** 2).sum())), 4) for b in range(2)]
    out["R_norm_strength_bank"] = strength["R_norm"].tolist()
    out["R_KL_over_R_norm_strength"] = (strength["R_KL"] / strength["R_norm"]).tolist()
    out["kl_history"] = z["kl_history"].tolist()
    OUT.write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
