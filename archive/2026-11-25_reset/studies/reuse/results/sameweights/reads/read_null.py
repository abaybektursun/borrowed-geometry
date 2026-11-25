"""Different-model read of SPEC9: the null's weakness (the pole's activation on the swapped sets and what D'(swap) looks like) and one exploratory
check (D'(J) against the pole's own other clusters, read on the same pole in the same load). NumPy only, from the bank, the items, SPEC4's live flags,
SPEC6's local T_15 sets (gate and up loadings) and the bank's abar.npz.

    python3 studies/reuse/results/sameweights/read/read_null.py      (writes read_null.json next to this file)
"""
import collections
import itertools
import json
import pathlib

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[4]
REUSE = REPO / "studies/reuse"
BANK = REUSE / "results/sameweights/1/t15"
SPEC6 = REUSE / "results/generic/1/generic/t15/prebirth"
DOCS = pathlib.Path.home() / "projects/interp_research-neurons-harvest/bank/neurons/w1/q4b/1/out/corpus/corpus/tok/olmo3/doc_offsets.npy"
M, CAP, NB, SEED, W, LINE = 50, 12, 2000, 2, 11008, 0.03
SW = ("swap_1", "swap_2", "swap_3")


def key(c):
    return f"{c['pole']}__c{c['c']}"


def dset(z, x):
    return [(int(l), int(n)) for l, n in zip(z[f"D_layer_{x}"], z[f"D_neuron_{x}"])]


def ov(a, b):
    return len(set(a) & set(b)) / M


def boot(rows, f, seed=SEED):
    g = collections.defaultdict(list)
    for r in rows:
        g[r["neuron"]].append(r)
    ks = sorted(g)
    rng = np.random.default_rng(seed)
    v = np.array([f([r for i in rng.integers(0, len(ks), len(ks)) for r in g[ks[i]]]) for _ in range(NB)])
    return {"value": f(rows), "lo": float(np.percentile(v, 2.5)), "hi": float(np.percentile(v, 97.5)), "n": len(rows), "n_neurons": len(ks)}


med = lambda k: (lambda rs: float(np.median([r[k] for r in rs])))
mean = lambda k: (lambda rs: float(np.mean([r[k] for r in rs])))
q = lambda v: {p: float(np.percentile(v, p)) for p in (0, 1, 10, 25, 50, 75, 90, 99, 100)}


def main():
    items = json.loads((REUSE / "inputs/birth_items.json").read_text())
    P, F = items["primary"], items["fresh"]
    cases = P + F
    pj = {c["job"] for c in P}
    bv = json.loads((REUSE / "results/birth/verdict_birth.json").read_text())
    live = {r["job"]: not r["cancelled"] for k in ("primary_birth", "fresh_birth") for r in bv["cases"][k]}
    Z = {c["job"]: np.load(BANK / "sets" / f"{key(c)}.npz") for c in cases}
    D = {j: {x: dset(z, x) for x in ("J", "O") + SW} for j, z in Z.items()}
    ab = np.load(BANK / "abar.npz")["abar"].astype(np.float64)
    order = np.argsort(-np.abs(ab).ravel(), kind="stable")
    rp = np.empty(ab.size)
    rp[order] = np.arange(ab.size) / ab.size
    rp = rp.reshape(ab.shape)
    offs = np.load(DOCS)
    doc = lambda t: set(np.searchsorted(offs, np.asarray(t, np.int64), "right").tolist())
    out = {"seed": SEED}

    # ------------------------------------------------------------ C1, C2: the pole's activation on the swapped sets
    sw = []
    for c in cases:
        z = Z[c["job"]]
        aJ = float(np.mean(z["aP_J"]))
        for k, x in enumerate(SW, 1):
            a = np.asarray(z[f"aP_{x}"], float)
            sw.append({"job": c["job"], "neuron": c["pole"][:-1], "k": k, "live": live[c["job"]], "set": "primary" if c["job"] in pj else "fresh",
                       "aJ": aJ, "a_mean": float(a.mean()), "r": float(a.mean()) / aJ, "n": int(a.size),
                       "n_fire": int((a >= 0.1 * aJ).sum()), "max_r": float(a.max()) / aJ, "s": ov(D[c["job"]]["J"], D[c["job"]][x]),
                       "s_O": ov(D[c["job"]]["J"], D[c["job"]]["O"]), "s_Osw": ov(D[c["job"]]["O"], D[c["job"]][x]),
                       "src": str(z["swap_jobs"][k - 1]), "doc_shared": bool(doc(z[f"tok_{x}"].tolist()) & doc(z["tok_J"].tolist() + z["tok_O"].tolist()))})
    r = np.array([s["r"] for s in sw])
    out["aJ_nonpositive"] = int(sum(float(np.mean(Z[c["job"]]["aP_J"])) <= 0 for c in cases))
    out["aJ_quantiles"] = q([float(np.mean(Z[c["job"]]["aP_J"])) for c in cases])
    out["r_quantiles_all729"] = q(r)
    out["r_counts"] = {"n": int(r.size), "r<0": int((r < 0).sum()), "|r|<0.01": int((np.abs(r) < 0.01).sum()), "r>=0.01": int((r >= 0.01).sum()),
                       "r>=0.05": int((r >= 0.05).sum()), "r>=0.1": int((r >= 0.1).sum()), "r>=0.1_live": int(sum(s["r"] >= 0.1 for s in sw if s["live"])),
                       "live_n": int(sum(s["live"] for s in sw))}
    out["fire"] = {"sets_with_any_context_>=0.1_aJ": int(sum(s["n_fire"] > 0 for s in sw)), "sets_with_half_contexts_>=0.1_aJ": int(sum(s["n_fire"] >= s["n"] / 2 for s in sw)),
                   "contexts_>=0.1_aJ": int(sum(s["n_fire"] for s in sw)), "contexts": int(sum(s["n"] for s in sw)),
                   "max_r_quantiles": q([s["max_r"] for s in sw]), "swap_set_size_quantiles": q([s["n"] for s in sw]),
                   "J_size_quantiles": q([len(Z[c["job"]]["tok_J"]) for c in cases])}
    act = [s for s in sw if s["r"] >= 0.1]
    out["active_swaps"] = [{k: s[k] for k in ("job", "k", "src", "live", "set", "r", "n_fire", "n", "s", "s_O", "s_Osw", "doc_shared")} for s in act]

    # ------------------------------------------------------------ C3: s_swap_k by the pole's activation on the set
    bins = [("r<0", lambda s: s["r"] < 0), ("0<=r<0.01", lambda s: 0 <= s["r"] < 0.01), ("0.01<=r<0.1", lambda s: 0.01 <= s["r"] < 0.1), ("r>=0.1", lambda s: s["r"] >= 0.1),
            ("no context fires", lambda s: s["n_fire"] == 0), ("some context fires", lambda s: s["n_fire"] > 0),
            ("source shares a document", lambda s: s["doc_shared"]), ("no shared document", lambda s: not s["doc_shared"])]
    out["s_by_activation"] = {}
    for name, f in bins:
        v = [s for s in sw if f(s)]
        out["s_by_activation"][name] = {"n_sets": len(v), "s_mean": float(np.mean([s["s"] for s in v])) if v else None,
                                         "s_median": float(np.median([s["s"] for s in v])) if v else None,
                                         "share_s>0": float(np.mean([s["s"] > 0 for s in v])) if v else None,
                                         "s_O_mean_same_cases": float(np.mean([s["s_O"] for s in v])) if v else None}
    rr = np.argsort(np.argsort(r))
    ss = np.array([s["s"] for s in sw])
    rs_ = np.argsort(np.argsort(ss + 1e-9 * np.arange(ss.size)))
    out["spearman_r_vs_s_all729"] = float(np.corrcoef(rr, rs_)[0, 1])
    # within case: the swap with the largest r against the one with the smallest
    hi_lo = []
    for c in cases:
        v = [s for s in sw if s["job"] == c["job"]]
        v.sort(key=lambda s: s["r"])
        hi_lo.append(v[-1]["s"] - v[0]["s"])
    out["within_case_s(max r) - s(min r)"] = {"mean": float(np.mean(hi_lo)), "share_pos": float(np.mean(np.array(hi_lo) > 0)), "share_neg": float(np.mean(np.array(hi_lo) < 0))}

    # ------------------------------------------------------------ C4: what D'(swap) looks like
    def score_of(z, x):
        sc = dict(zip(z[f"top_idx_{x}"].tolist(), z[f"top_A_{x}"].tolist()))
        return [sc[l * W + n] for l, n in dset(z, x)]

    feat = collections.defaultdict(list)
    for c in cases:
        z, L = Z[c["job"]], c["layer"]
        for x in ("J", "O") + SW:
            Dx = D[c["job"]][x]
            s = np.array(score_of(z, x))
            tag = "swap" if x.startswith("swap") else x
            feat[tag + ":share_layer_L-1"].append(np.mean([l == L - 1 for l, _ in Dx]))
            feat[tag + ":share_layer_0"].append(np.mean([l == 0 for l, _ in Dx]))
            feat[tag + ":mean_rel_depth"].append(np.mean([(l + 1) / L for l, _ in Dx]))
            feat[tag + ":median_abar_rankpct"].append(np.median([rp[p] for p in Dx]))
            feat[tag + ":share_Bt_adjacent(1-2%)"].append(np.mean([0.01 <= rp[p] < 0.02 for p in Dx]))
            feat[tag + ":share_top5%_outside_Bt"].append(np.mean([0.01 <= rp[p] < 0.05 for p in Dx]))
            feat[tag + ":share_scores_positive"].append(np.mean(s > 0))
            pos = s[s > 0]
            feat[tag + ":top5_share_of_positive_sum"].append(float(np.sort(pos)[::-1][:5].sum() / pos.sum()) if pos.size else np.nan)
            feat[tag + ":score50_over_score1"].append(float(s[-1] / s[0]) if s[0] > 0 else np.nan)
            feat[tag + ":top_score"].append(float(s[0]))
    out["D_features_median"] = {k: float(np.nanmedian(v)) for k, v in sorted(feat.items())}
    # recurrence: the three swaps of one case against each other (same pole, three unrelated context sets), and across poles at the same layer
    within = [ov(D[c["job"]][a], D[c["job"]][b]) for c in cases for a, b in itertools.combinations(SW, 2)]
    out["swap_vs_swap_same_case"] = {"mean": float(np.mean(within)), "median": float(np.median(within)), "share>0": float(np.mean(np.array(within) > 0)),
                                     "share>=0.1": float(np.mean(np.array(within) >= 0.1))}
    layer_groups = collections.defaultdict(list)
    for c in cases:
        layer_groups[c["layer"]].append(c)
    xp = {"J": [], "swap": []}
    for L, cs in layer_groups.items():
        for a, b in itertools.combinations(cs, 2):
            if a["pole"][:-1] == b["pole"][:-1]:
                continue
            xp["J"].append(ov(D[a["job"]]["J"], D[b["job"]]["J"]))
            xp["swap"].append(np.mean([ov(D[a["job"]][x], D[b["job"]][y]) for x in SW for y in SW]))
    out["across_poles_same_layer"] = {k: {"n_pairs": len(v), "mean": float(np.mean(v)), "share>0": float(np.mean(np.array(v) > 0))} for k, v in xp.items()}
    cnt = {"J": collections.Counter(), "swap": collections.Counter()}
    nset = {"J": 0, "swap": 0}
    for c in cases:
        cnt["J"].update(D[c["job"]]["J"])
        nset["J"] += 1
        for x in SW:
            cnt["swap"].update(D[c["job"]][x])
            nset["swap"] += 1
    out["member_recurrence"] = {k: {"n_sets": nset[k], "distinct_members": len(v), "members_per_set_slot": len(v) / (50 * nset[k]),
                                    "top10": [[list(m), n, round(n / nset[k], 3), round(float(rp[m]), 4)] for m, n in v.most_common(10)]} for k, v in cnt.items()}

    # ------------------------------------------------------------ C6: gate against up loadings of the members (primary cases, SPEC6's loadings of P)
    gu = collections.defaultdict(list)
    coef = {"J": [], "O": []}
    for c in P:
        zg = np.load(SPEC6 / f"{key(c)}__J.npz")
        G, U = np.abs(zg["loadsG"].astype(np.float64)), np.abs(zg["loadsU"].astype(np.float64))
        Gn, Un = G / np.median(G, axis=1, keepdims=True), U / np.median(U, axis=1, keepdims=True)
        for x in ("J", "O") + SW:
            tag = "swap" if x.startswith("swap") else x
            gu[tag].append(float(np.median([np.log(Gn[p] / Un[p]) for p in D[c["job"]][x]])))
        for x in ("J", "O"):
            z6 = np.load(SPEC6 / f"{key(c)}__{x}.npz")
            g, u = z6["gP"].astype(np.float64), z6["uP"].astype(np.float64)
            sig = 1 / (1 + np.exp(-g))
            cg, cu = (sig + g * sig * (1 - sig)) * u, g * sig
            coef[x].append({"g_median": float(np.median(g)), "share_g>0": float(np.mean(g > 0)), "cu_over_cg_abs": float(np.median(np.abs(cu) / np.abs(cg)))})
    out["log_G_over_U_members_median"] = {k: float(np.median(v)) for k, v in gu.items()}
    out["log_G_over_U_swap_minus_J_share_pos"] = float(np.mean(np.array(gu["swap"]).reshape(-1, 3).mean(1) > np.array(gu["J"])))
    out["pole_coefficients_on_own_sets_primary"] = {x: {k: float(np.median([d[k] for d in v])) for k in v[0]} for x, v in coef.items()}

    # ------------------------------------------------------------ E: D'(J) against the pole's own other clusters (same pole, same load)
    bypole = collections.defaultdict(list)
    for c in cases:
        bypole[c["pole"]].append(c)
    erows = []
    for a in cases:
        if not live[a["job"]]:
            continue
        third = {}
        for b in bypole[a["pole"]]:
            if b["job"] == a["job"]:
                continue
            for x, cl in (("J", b["c"]), ("O", b["o_star"])):
                if cl in (a["c"], a["o_star"]) or cl in third:
                    continue
                third[cl] = (b["job"], x, b["o_star"] == a["o_star"])
        if not third:
            continue
        sJ = [ov(D[a["job"]]["J"], D[bj][x]) for bj, x, _ in third.values()]
        sO = [ov(D[a["job"]]["O"], D[bj][x]) for bj, x, _ in third.values()]
        rK = [float(np.mean(Z[bj][f"aP_{x}"])) / float(np.mean(Z[a["job"]]["aP_J"])) for bj, x, _ in third.values()]
        tJ = doc(Z[a["job"]]["tok_J"].tolist())
        dsh = [bool(doc(Z[bj][f"tok_{x}"].tolist()) & tJ) for bj, x, _ in third.values()]
        tsh = [len(set(Z[bj][f"tok_{x}"].tolist()) & set(Z[a["job"]]["tok_J"].tolist())) for bj, x, _ in third.values()]
        s_O = ov(D[a["job"]]["J"], D[a["job"]]["O"])
        sib = [s for s, (_, _, same) in zip(sJ, third.values()) if same]
        erows.append({"job": a["job"], "neuron": a["pole"][:-1], "set": "primary" if a["job"] in pj else "fresh", "n_third": len(third), "s_O": s_O,
                      "s_third": float(np.mean(sJ)), "d_third": s_O - float(np.mean(sJ)), "s_third_vs_O": float(np.mean(sO)), "r_third": float(np.mean(rK)),
                      "gt": s_O > float(np.mean(sJ)), "doc_shared_any": any(dsh), "tok_shared_any": any(t > 0 for t in tsh),
                      "third": [[bj, x, cl, same, round(s, 3)] for (cl, (bj, x, same)), s in zip(third.items(), sJ)],
                      "s_third_sibling": float(np.mean(sib)) if sib else None,
                      "s_swap": float(np.mean([ov(D[a["job"]]["J"], D[a["job"]][x]) for x in SW]))})
    E = {"n_cases": len(erows), "n_neurons": len({e["neuron"] for e in erows}), "n_primary": sum(e["set"] == "primary" for e in erows),
         "s_O": boot(erows, med("s_O")), "s_third": boot(erows, med("s_third")), "d_third": boot(erows, med("d_third")),
         "s_swap_same_cases": boot(erows, med("s_swap")), "s_O_mean": float(np.mean([e["s_O"] for e in erows])), "s_third_mean": float(np.mean([e["s_third"] for e in erows])),
         "d_third_mean": boot(erows, mean("d_third")), "share_s_O_gt_s_third": float(np.mean([e["gt"] for e in erows])),
         "share_s_third_gt_s_O": float(np.mean([e["s_third"] > e["s_O"] for e in erows])),
         "s_third_vs_O*": boot(erows, med("s_third_vs_O")), "r_third_quantiles": q([e["r_third"] for e in erows]),
         "n_doc_shared": sum(e["doc_shared_any"] for e in erows), "n_tok_shared": sum(e["tok_shared_any"] for e in erows)}
    nod = [e for e in erows if not e["doc_shared_any"]]
    E["d_third_no_shared_doc"] = boot(nod, med("d_third")) if nod else None
    sibr = [dict(e, s_sib=e["s_third_sibling"], d_sib=e["s_O"] - e["s_third_sibling"]) for e in erows if e["s_third_sibling"] is not None]
    E["sibling_only"] = {"n": len(sibr), "s_sib": boot(sibr, med("s_sib")), "d_sib": boot(sibr, med("d_sib"))} if sibr else None
    nsr = []
    for e in erows:
        v = [t[4] for t in e["third"] if not t[3]]
        if v:
            nsr.append(dict(e, s_ns=float(np.mean(v)), d_ns=e["s_O"] - float(np.mean(v))))
    E["non_sibling_only"] = {"n": len(nsr), "s_ns": boot(nsr, med("s_ns")), "d_ns": boot(nsr, med("d_ns"))} if nsr else None
    E["rows"] = erows
    out["exploratory_same_pole_third_clusters"] = E

    # E2 (reference): D'(J) against each ceiling half of O* singly, live primary cases with a split
    e2 = []
    for c in P:
        if c["ceiling"] is None or not live[c["job"]]:
            continue
        zc = np.load(BANK / "ceiling" / f"{c['pole']}__c{c['ceiling']['c']}.npz")
        h1, h2 = dset(zc, "side1"), dset(zc, "side2")
        e2.append({"neuron": c["pole"][:-1], "s_O": ov(D[c["job"]]["J"], D[c["job"]]["O"]), "s_h1": ov(D[c["job"]]["J"], h1), "s_h2": ov(D[c["job"]]["J"], h2),
                   "s_h": (ov(D[c["job"]]["J"], h1) + ov(D[c["job"]]["J"], h2)) / 2, "n_h2": len(zc["tok_side2"])})
    out["reference_J_vs_ceiling_halves"] = {"n": len(e2), "s_O": boot(e2, med("s_O")), "s_half_mean_of_two": boot(e2, med("s_h")),
                                            "s_side1": float(np.median([e["s_h1"] for e in e2])), "s_side2": float(np.median([e["s_h2"] for e in e2])),
                                            "side2_size_quantiles": q([e["n_h2"] for e in e2])}

    (HERE / "read_null.json").write_text(json.dumps(out, indent=1, default=float))
    pr = {k: v for k, v in out.items() if k not in ("exploratory_same_pole_third_clusters",)}
    print(json.dumps(pr, indent=1, default=float))
    print(json.dumps({k: v for k, v in E.items() if k != "rows"}, indent=1, default=float))


if __name__ == "__main__":
    main()
