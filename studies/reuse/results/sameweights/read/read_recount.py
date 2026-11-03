"""Different-model read of SPEC9 (SAMEWEIGHTS): an independent recount (seed 2) and the gate tests, from the bank, the items, SPEC4's live flags
and SPEC6's local T_15 sets. Shares no code with verdict_sameweights.py or fable_sameweights_recount.py. NumPy only, no model.

    python3 studies/reuse/results/sameweights/read/read_recount.py      (writes read_recount.json next to this file)
"""
import collections
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[4]
REUSE = REPO / "studies/reuse"
BANK = REUSE / "results/sameweights/1/t15"
SPEC6 = REUSE / "results/generic/1/generic/t15/prebirth"
DOCS = pathlib.Path.home() / "projects/interp_research-neurons-harvest/bank/neurons/w1/q4b/1/out/corpus/corpus/tok/olmo3/doc_offsets.npy"
M, CAP, NB, LINE, NULL95, W = 50, 12, 2000, 0.03, 0.060, 11008
SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 2
SETS = ("J", "O", "swap_1", "swap_2", "swap_3")


def key(c):
    return f"{c['pole']}__c{c['c']}"


def neuron(pole):
    return pole[:-1]


def dset(z, x, pre="D_"):
    return [(int(l), int(n)) for l, n in zip(z[f"{pre}layer_{x}" if pre == "D_" else f"D_layer"], z[f"{pre}neuron_{x}" if pre == "D_" else f"D_neuron"])]


def ov(a, b):
    return len(set(a) & set(b)) / M


def boot(rows, f, seed=SEED):
    """Percentile bootstrap over neurons: resample neurons with replacement, pool their cases, f(pooled)."""
    g = collections.defaultdict(list)
    for r in rows:
        g[r["neuron"]].append(r)
    ks = sorted(g)
    rng = np.random.default_rng(seed)
    v = np.empty(NB)
    for b in range(NB):
        pick = rng.integers(0, len(ks), len(ks))
        v[b] = f([r for i in pick for r in g[ks[i]]])
    return {"value": f(rows), "lo": float(np.percentile(v, 2.5)), "hi": float(np.percentile(v, 97.5)), "n": len(rows), "n_neurons": len(ks)}


med = lambda k: (lambda rs: float(np.median([r[k] for r in rs])))
shr = lambda k: (lambda rs: float(np.mean([bool(r[k]) for r in rs])))


def main():
    items = json.loads((REUSE / "inputs/birth_items.json").read_text())
    P, F = items["primary"], items["fresh"]
    cases = P + F
    by = {c["job"]: c for c in cases}
    pjobs = {c["job"] for c in P}
    bv = json.loads((REUSE / "results/birth/verdict_birth.json").read_text())
    live = {r["job"]: not r["cancelled"] for k in ("primary_birth", "fresh_birth") for r in bv["cases"][k]}
    assert set(live) >= set(by), "a case lacks a live flag"
    swaps_json = json.loads((BANK / "swaps.json").read_text())["swaps"]
    out = {"seed": SEED, "n_boot": NB}

    # ---------------------------------------------------------------- B_t rebuilt from abar.npz (my own cut), against high_background.json
    ab = np.load(BANK / "abar.npz")["abar"].astype(np.float64)
    n_up = ab.shape[0]
    cnt = int(round(0.01 * ab.size))
    order = np.argsort(-np.abs(ab).ravel(), kind="stable")
    mine = np.zeros(ab.size, bool)
    mine[order[:cnt]] = True
    mine = mine.reshape(ab.shape)
    hb = json.loads((BANK / "high_background.json").read_text())
    theirs = np.zeros_like(mine)
    for l, k, _ in hb["members"]:
        theirs[int(l), int(k)] = True
    gap = float(np.abs(ab).ravel()[order[cnt - 1]] - np.abs(ab).ravel()[order[cnt]])
    out["B_t"] = {"count_mine": cnt, "count_theirs": int(theirs.sum()), "equal": bool((mine == theirs).all()), "n_up": n_up,
                  "cut_gap_abs_abar": gap, "cut": float(np.abs(ab).ravel()[order[cnt - 1]])}
    Bt = mine
    # |ā| rank percentile per upstream neuron (0 = largest |ā| of all 341,248 entries)
    rankpct = np.empty(ab.size)
    rankpct[order] = np.arange(ab.size) / ab.size
    rankpct = rankpct.reshape(ab.shape)

    # ---------------------------------------------------------------- per case
    rows, D, Z = [], {}, {}
    ex = {"in_B": 0, "flag": 0, "rebuild_differs": 0, "unexcl_in_B": 0, "sets": 0, "short": 0}

    def rebuild(z, x):
        idx = z[f"top_idx_{x}"]
        lk = [(int(i // W), int(i % W)) for i in idx]
        outside = [p for p in lk if not Bt[p]][:M]
        return outside, lk[:M]

    for c in cases:
        p = BANK / "sets" / f"{key(c)}.npz"
        z = np.load(p)
        assert str(z["job"]) == c["job"] and str(z["pole"]) == c["pole"], p
        assert z["tok_J"].tolist() == [int(t) for t in c["J_tok"][:CAP]] and z["tok_O"].tolist() == [int(t) for t in c["O_tok"][:CAP]], p
        Dc = {}
        for x in SETS:
            Dx = dset(z, x)
            r_, top50 = rebuild(z, x)
            ex["sets"] += 1
            ex["short"] += int(len(r_) < M)
            ex["rebuild_differs"] += int(r_ != Dx)
            ex["in_B"] += int(sum(Bt[q] for q in Dx))
            ex["flag"] += int(z[f"D_in_B_{x}"].sum())
            ex["unexcl_in_B"] += int(sum(Bt[q] for q in top50))
            Dc[x] = Dx
        D[c["job"]], Z[c["job"]] = Dc, z
        sk = [ov(Dc["J"], Dc[f"swap_{k}"]) for k in (1, 2, 3)]
        so = [ov(Dc["O"], Dc[f"swap_{k}"]) for k in (1, 2, 3)]
        aJ = float(np.mean(z["aP_J"]))
        aS = [float(np.mean(z[f"aP_swap_{k}"])) for k in (1, 2, 3)]
        keep = [s for s, a in zip(sk, aS) if a >= 0.1 * aJ]
        rows.append({"job": c["job"], "pole": c["pole"], "neuron": neuron(c["pole"]), "layer": c["layer"], "set": "primary" if c["job"] in pjobs else "fresh",
                     "live": live[c["job"]], "s_O": ov(Dc["J"], Dc["O"]), "s_k": sk, "s_swap": float(np.mean(sk)), "d": ov(Dc["J"], Dc["O"]) - float(np.mean(sk)),
                     "s_O_swap": float(np.mean(so)), "gt": ov(Dc["J"], Dc["O"]) > float(np.mean(sk)), "aJ": aJ, "aO": float(np.mean(z["aP_O"])), "aS": aS,
                     "r": [a / aJ for a in aS], "n_keep": len(keep), "d_r": (ov(Dc["J"], Dc["O"]) - float(np.mean(keep))) if keep else None,
                     "swaps": [str(s) for s in z["swap_jobs"]]})
    R = {r["job"]: r for r in rows}
    out["exclusion"] = ex

    # ---------------------------------------------------------------- A: recount
    rec = {}
    for s in ("primary", "fresh"):
        rs = [r for r in rows if r["set"] == s and r["live"]]
        rr = [r for r in rs if r["d_r"] is not None]
        rec[s] = {"n_live": len(rs), "s_O": boot(rs, med("s_O")), "s_swap": boot(rs, med("s_swap")), "d": boot(rs, med("d")),
                  "share_gt": boot(rs, shr("gt")), "s_O_swap": boot(rs, med("s_O_swap")),
                  "per_swap_median": [float(np.median([r["s_k"][k] for r in rs])) for k in range(3)],
                  "restricted": {**(boot(rr, med("d_r")) if rr else {}), "n_cases": len(rr), "n_swaps_kept": sum(r["n_keep"] for r in rs), "n_swaps": 3 * len(rs)},
                  "mean_d": float(np.mean([r["d"] for r in rs])), "mean_s_O": float(np.mean([r["s_O"] for r in rs])), "mean_s_swap": float(np.mean([r["s_swap"] for r in rs]))}
    out["recount"] = rec

    # known number against SPEC6
    kn = {"J": [], "O": []}
    kn_fi = {"J": [], "O": []}
    topA_diff = []
    pl = [c for c in P]
    S6 = {}
    for c in pl:
        S6[c["job"]] = {}
        for x in ("J", "O"):
            z6 = np.load(SPEC6 / f"{key(c)}__{x}.npz")
            assert str(z6["pole"]) == c["pole"] and str(z6["t"]) == "T_15" and z6["tok"].tolist() == [int(t) for t in c[f"{x}_tok"][:CAP]]
            S6[c["job"]][x] = (list(zip(z6["D_layer"].astype(int).tolist(), z6["D_neuron"].astype(int).tolist())), z6)
            kn[x].append(ov(D[c["job"]][x], S6[c["job"]][x][0]))
            z = Z[c["job"]]
            same_idx = np.array_equal(z[f"top_idx_{x}"], z6["top_idx"])
            topA_diff.append((same_idx, float(np.max(np.abs(z[f"top_A_{x}"] - z6["top_A"]))), float(np.max(np.abs(z[f"top_A_{x}"])))))
    for i, c in enumerate(pl):
        n = pl[(i + 1) % len(pl)]
        for x in ("J", "O"):
            kn_fi[x].append(ov(D[c["job"]][x], S6[n["job"]][x][0]))
    same_pole_next = sum(pl[i]["pole"] == pl[(i + 1) % len(pl)]["pole"] for i in range(len(pl)))
    out["known_spec6"] = {x: {"median": float(np.median(kn[x])), "min": float(np.min(kn[x])), "n_below_1": int(sum(v < 1 for v in kn[x])),
                              "fi_median": float(np.median(kn_fi[x])), "fi_max": float(np.max(kn_fi[x])), "fi_mean": float(np.mean(kn_fi[x]))} for x in kn}
    out["known_spec6"]["top200_idx_identical_sets"] = int(sum(t[0] for t in topA_diff))
    out["known_spec6"]["top200_A_max_abs_diff"] = float(max(t[1] for t in topA_diff))
    out["known_spec6"]["n_sets"] = len(topA_diff)
    out["known_spec6"]["next_case_same_pole"] = int(same_pole_next)

    # room
    splits = sorted({f"{c['pole']}__c{c['ceiling']['c']}" for c in P if c["ceiling"] is not None})
    side = {}
    for k in splits:
        z = np.load(BANK / "ceiling" / f"{k}.npz")
        cc = next(c for c in P if c["ceiling"] is not None and f"{c['pole']}__c{c['ceiling']['c']}" == k)
        assert [z["tok_side1"].tolist(), z["tok_side2"].tolist()] == [[int(t) for t in s[:CAP]] for s in cc["ceiling"]["sides_tok"]], k
        assert cc["ceiling"]["c"] == cc["o_star"], (k, "the split is not of O*")
        side[k] = {s: dset(z, s) for s in ("side1", "side2")}
        for s in ("side1", "side2"):
            r_, _ = rebuild(z, s)
            assert r_ == side[k][s], (k, s, "ceiling D' differs from the first 50 outside B_t")
    sc = [ov(side[k]["side1"], side[k]["side2"]) for k in splits]
    perm = np.random.default_rng(0).permutation(len(splits))
    sh = [ov(side[splits[i]]["side1"], side[splits[int(perm[i])]]["side2"]) for i in range(len(splits))]
    my_perm = np.random.default_rng(SEED).permutation(len(splits))
    sh2 = [ov(side[splits[i]]["side1"], side[splits[int(my_perm[i])]]["side2"]) for i in range(len(splits))]
    out["room"] = {"n_splits": len(splits), "halves_median": float(np.median(sc)), "room": float(np.median(sc)) - NULL95,
                   "halves_q10_q90": [float(np.percentile(sc, 10)), float(np.percentile(sc, 90))],
                   "shuffled_seed0_median": float(np.median(sh)), "shuffled_seed0_room": float(np.median(sh)) - NULL95,
                   "shuffled_seed0_fixed_points": int((perm == np.arange(len(splits))).sum()),
                   f"shuffled_seed{SEED}_median": float(np.median(sh2)), "shuffled_max": float(max(sh)),
                   "share_splits_at_least_0.26": float(np.mean(np.array(sc) >= 0.26))}

    # ---------------------------------------------------------------- B: swap validity
    rng = np.random.default_rng(9)
    draw = {}
    for c in cases:
        pool = [q["job"] for q in cases if neuron(q["pole"]) != neuron(c["pole"])]
        draw[c["job"]] = [pool[int(i)] for i in rng.choice(len(pool), 3, replace=False)]
    offs = np.load(DOCS)
    doc = lambda t: set(np.searchsorted(offs, np.asarray(t, np.int64), "right").tolist())
    sv = {"draw_equal_swaps_json": 0, "draw_equal_npz": 0, "same_neuron": 0, "self": 0, "dup": 0, "tok_not_source_J": 0,
          "tok_shared_with_J_or_O": 0, "doc_shared_with_J_or_O": 0, "doc_shared_cases": [], "tok_shared_cases": [], "swap_same_layer_as_P": 0,
          "fewer_than_3_neurons": 0}
    use = collections.Counter()
    for c in cases:
        z = Z[c["job"]]
        srcs = [str(s) for s in z["swap_jobs"]]
        sv["draw_equal_swaps_json"] += int(draw[c["job"]] == swaps_json[c["job"]])
        sv["draw_equal_npz"] += int(draw[c["job"]] == srcs)
        sv["dup"] += int(len(set(srcs)) < 3)
        sv["fewer_than_3_neurons"] += int(len({neuron(by[s]["pole"]) for s in srcs}) < 3)
        own_t = set(z["tok_J"].tolist()) | set(z["tok_O"].tolist())
        own_d = doc(z["tok_J"].tolist() + z["tok_O"].tolist())
        for k, s in enumerate(srcs, 1):
            use[s] += 1
            sv["self"] += int(s == c["job"])
            sv["same_neuron"] += int(neuron(by[s]["pole"]) == neuron(c["pole"]))
            sv["swap_same_layer_as_P"] += int(by[s]["layer"] == c["layer"])
            t = z[f"tok_swap_{k}"].tolist()
            sv["tok_not_source_J"] += int(t != [int(v) for v in by[s]["J_tok"][:CAP]])
            if set(t) & own_t:
                sv["tok_shared_with_J_or_O"] += 1
                sv["tok_shared_cases"].append([c["job"], k, s, len(set(t) & own_t)])
            if doc(t) & own_d:
                sv["doc_shared_with_J_or_O"] += 1
                sv["doc_shared_cases"].append([c["job"], k, s, R[c["job"]]["s_k"][k - 1], R[c["job"]]["r"][k - 1]])
    sv["n_sources_distinct"] = len(use)
    sv["max_use"] = max(use.values())
    sv["n_swaps"] = 3 * len(cases)
    nodoc = sum(1 for c in cases if not (doc(c["J_tok"][:CAP]) & doc(c["O_tok"][:CAP])))
    sv["cases_J_O_no_shared_doc"] = nodoc
    # the same-neuron failing input: how many cases have another case on their neuron at all (else the substitution is the case itself)
    sv["cases_with_other_case_on_neuron"] = sum(1 for c in cases if any(q["job"] != c["job"] and neuron(q["pole"]) == neuron(c["pole"]) for q in cases))
    out["swap_validity"] = sv

    # ---------------------------------------------------------------- job records of the parent gates
    mt = json.loads((BANK / "metrics.json").read_text())
    out["job_records"] = {k: {kk: mt[k][kk] for kk in mt[k] if kk not in ("per_pole", "sources", "problems")} for k in ("known_number", "completeness", "capture_identity")}
    out["job_records"]["wall_s"] = mt["download_and_corpus_s"] + mt["load_s"] + mt["timing_s"]["wall_after_load"]
    out["job_records"]["n_bank_files"] = sum(1 for _ in BANK.rglob("*") if _.is_file())

    (HERE / f"read_recount_seed{SEED}.json").write_text(json.dumps(out, indent=1, default=float))
    f3 = lambda b: f"{b['value']:.3f} [{b['lo']:.3f}, {b['hi']:.3f}]"
    for s, x in rec.items():
        print(s, "live", x["n_live"], "| s_O", f3(x["s_O"]), "| s_swap", f3(x["s_swap"]), "| d", f3(x["d"]), "| share", f3(x["share_gt"]), "| s_O_swap", f3(x["s_O_swap"]),
              "| per swap", x["per_swap_median"], "| restricted", (f3(x["restricted"]) if x["restricted"].get("value") is not None else None), x["restricted"]["n_cases"],
              x["restricted"]["n_swaps_kept"], "of", x["restricted"]["n_swaps"], "| means d s_O s_swap", round(x["mean_d"], 4), round(x["mean_s_O"], 4), round(x["mean_s_swap"], 4))
    print("known", json.dumps(out["known_spec6"]))
    print("room", json.dumps(out["room"]))
    print("B_t", json.dumps(out["B_t"]))
    print("exclusion", json.dumps(ex))
    print("swap_validity", json.dumps({k: v for k, v in sv.items() if not isinstance(v, list)}), "tok_shared", sv["tok_shared_cases"][:10], "doc_shared", sv["doc_shared_cases"][:20])
    print("job_records", json.dumps(out["job_records"]))


if __name__ == "__main__":
    main()
