"""Independent recount of SPEC10 (sharedinputs) from the banked npz. Shares no code with verdict_sharedinputs.py or the recount.

    python3 read_recount.py <seed>      writes read_recount_seed<seed>.json beside this script

Falls: mean over contexts with a_before > 0 of 1 - a_after/a_before. Case list rebuilt from SPEC10 §3/§5 words. Bootstrap over neurons
(the pole without its sign), 2,000 draws, 95% percentile, numpy default_rng(seed).
"""
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
R = HERE.parents[2]                      # studies/reuse
BANK = R / "results/sharedinputs/1/t15"
S6 = R / "results/generic/1/generic/t15/falls"
DOCS = pathlib.Path.home() / "projects/interp_research-neurons-harvest/bank/neurons/w1/q4b/1/out/corpus/corpus/tok/olmo3/doc_offsets.npy"
CAP, M, NB, WIN = 12, 50, 2000, 256
SEED = int(sys.argv[1])

items = json.loads((R / "inputs/birth_items.json").read_text())
bv = json.loads((R / "results/birth/verdict_birth.json").read_text())
alive = {r["job"]: not r["cancelled"] for k in ("primary_birth", "fresh_birth") for r in bv["cases"][k]}
allc = [dict(x, set="primary") for x in items["primary"]] + [dict(x, set="fresh") for x in items["fresh"]]
by = {x["job"]: x for x in allc}
ctx = {}
for x in allc:
    ctx[(x["pole"], x["c"])] = [int(t) for t in x["J_tok"][:CAP]]
    ctx[(x["pole"], x["o_star"])] = [int(t) for t in x["O_tok"][:CAP]]


def fall(z):
    b = z["a_before"].astype(np.float64)
    a = z["a_after"][0].astype(np.float64)
    p = b > 0
    return float(np.mean((b[p] - a[p]) / b[p])), int(p.sum())


def members(z):
    return {(int(l), int(n)) for l, n in zip(z["set_layer"][0], z["set_neuron"][0]) if l >= 0}


def boot(rows, f):
    groups = {}
    for r in rows:
        groups.setdefault(r["neuron"], []).append(r)
    keys = sorted(groups)
    rng = np.random.default_rng(SEED)
    pt = f(rows)
    dr = []
    for _ in range(NB):
        pick = rng.integers(0, len(keys), len(keys))
        dr.append(f([r for i in pick for r in groups[keys[i]]]))
    dr = np.asarray(dr)
    dr = dr[np.isfinite(dr)]
    return {"value": pt, "lo": float(np.percentile(dr, 2.5)), "hi": float(np.percentile(dr, 97.5)), "n": len(rows), "neurons": len(keys)}


med = lambda k: (lambda rs: float(np.median([r[k] for r in rs])))
share = lambda k: (lambda rs: float(np.mean([r[k] for r in rs])))

# ---- case list from §3 and §5
cases = []
for a in allc:
    if not alive[a["job"]]:
        continue
    K = set()
    for b in allc:
        if b["pole"] == a["pole"] and b["job"] != a["job"] and alive[b["job"]]:
            K |= {b["c"], b["o_star"]}
    K -= {a["c"], a["o_star"]}
    if K:
        cases.append((a["job"], sorted(K)))
cj = json.loads((BANK / "cases.json").read_text())["cases"]
banked = [(x["job"], [k["c"] for k in x["K"]]) for x in cj]
list_equal = sorted(banked) == sorted(cases)

mt = json.loads((BANK / "metrics.json").read_text())
offs = np.load(DOCS)
doc = lambda ts: set(np.searchsorted(offs, np.asarray(ts, np.int64), "right").tolist())

rows, krows = [], []
maxdiff_metrics = 0.0
n_tok_problem = 0
for job, Ks in cases:
    c = by[job]
    key = f"{c['pole']}__c{c['c']}"
    L = lambda n: np.load(BANK / "falls" / f"{key}__{n}.npz")
    Z = {n: L(n) for n in ["identity", "own", "crossO", "random"] + [f"crossK_c{k}" for k in Ks] + [f"Kown_c{k}" for k in Ks] + [f"reverse_c{k}" for k in Ks]}
    F = {n: fall(z) for n, z in Z.items()}
    for n in Z:
        maxdiff_metrics = max(maxdiff_metrics, abs(F[n][0] - mt["cases"][job]["falls"][n]["mean"]))
    Jt = ctx[(c["pole"], c["c"])]
    for n in ["identity", "own", "crossO", "random"] + [f"crossK_c{k}" for k in Ks]:
        n_tok_problem += Z[n]["tok"].tolist() != Jt
    for k in Ks:
        for n in (f"Kown_c{k}", f"reverse_c{k}"):
            n_tok_problem += Z[n]["tok"].tolist() != ctx[(c["pole"], k)]
    own, npos = F["own"]
    rnd = F["random"][0]
    DJ, DO = members(Z["own"]), members(Z["crossO"])
    IK, kk = {}, []
    for k in Ks:
        DK = members(Z[f"crossK_c{k}"])
        assert DK == members(Z[f"Kown_c{k}"]) and members(Z[f"reverse_c{k}"]) == DJ
        Kt = ctx[(c["pole"], k)]
        Ot = ctx[(c["pole"], c["o_star"])]
        sib = any(b["pole"] == c["pole"] and b["c"] == k and alive[b["job"]] and b["o_star"] == c["o_star"] for b in allc)
        child_of_J = any(b["pole"] == c["pole"] and b["c"] == k and alive[b["job"]] and b["o_star"] == c["c"] for b in allc)
        parent_of_J = any(b["pole"] == c["pole"] and b["o_star"] == k and alive[b["job"]] and b["c"] == c["c"] for b in allc)  # impossible (one O* per J)
        o_of_O = any(b["pole"] == c["pole"] and b["o_star"] == k and alive[b["job"]] and b["c"] == c["o_star"] for b in allc)
        as_J = any(b["pole"] == c["pole"] and b["c"] == k and alive[b["job"]] for b in allc)
        as_O = any(b["pole"] == c["pole"] and b["o_star"] == k and alive[b["job"]] for b in allc)
        # windows overlap: same document and marked tokens within WIN of each other
        def win_overlap(A, B):
            dA, dB = np.searchsorted(offs, np.asarray(A, np.int64), "right"), np.searchsorted(offs, np.asarray(B, np.int64), "right")
            return int(sum(1 for i, a in enumerate(A) for j, b in enumerate(B) if dA[i] == dB[j] and abs(a - b) < WIN))
        kr = {"job": job, "set": c["set"], "neuron": c["pole"][:-1], "k": k, "I_K": F[f"crossK_c{k}"][0] / own, "crossK": F[f"crossK_c{k}"][0],
              "Kown": F[f"Kown_c{k}"][0], "rev": F[f"reverse_c{k}"][0], "rev_ratio": F[f"reverse_c{k}"][0] / F[f"Kown_c{k}"][0],
              "sib": sib, "child_of_J": child_of_J, "O_of_O": o_of_O, "as_J": as_J, "as_O": as_O, "parent_of_J": parent_of_J,
              "ov_KJ": len(DK & DJ) / M, "ov_KO": len(DK & DO) / M, "ov_JO": len(DJ & DO) / M, "ov_KJO": len(DK & DJ & DO) / M,
              "tok_KJ": len(set(Kt) & set(Jt)), "tok_KO": len(set(Kt) & set(Ot)), "doc_KJ": bool(doc(Kt) & doc(Jt)), "doc_KO": bool(doc(Kt) & doc(Ot)),
              "win_KJ": win_overlap(Kt, Jt), "win_KO": win_overlap(Kt, Ot)}
        IK[k] = kr["I_K"]
        krows.append(kr)
        kk.append(kr)
    I_O = F["crossO"][0] / own
    I_K = float(np.mean(list(IK.values())))
    ks = [r["I_K"] for r in kk if r["sib"]]
    kn = [r["I_K"] for r in kk if not r["sib"]]
    rows.append({"job": job, "set": c["set"], "neuron": c["pole"][:-1], "pole": c["pole"], "nK": len(Ks), "own": own, "crossO": F["crossO"][0], "random": rnd,
                 "identity": F["identity"][0], "I_O": I_O, "I_K": I_K, "d": I_O - I_K, "o_gt_k": float(I_O > I_K),
                 "Kown": float(np.mean([r["Kown"] for r in kk])), "rev": float(np.mean([r["rev"] for r in kk])), "rev_ratio": float(np.mean([r["rev_ratio"] for r in kk])),
                 "d_sib": I_O - float(np.mean(ks)) if ks else None, "d_non": I_O - float(np.mean(kn)) if kn else None,
                 "cancel": bool((not own >= 2 * abs(rnd)) or npos < 3), "cancel_sw": bool((not rnd >= 2 * abs(own)) or npos < 3),
                 "ov_JO": len(DJ & DO) / M, "ov_KJ": float(np.mean([r["ov_KJ"] for r in kk])), "ov_KO": float(np.mean([r["ov_KO"] for r in kk])),
                 "doc_JO": bool(doc(Jt) & doc(ctx[(c["pole"], c["o_star"])]))})

out = {"seed": SEED, "case_list_equals_bank": list_equal, "n_cases": len(cases), "n_K": sum(len(k) for _, k in cases),
       "falls_max_abs_diff_vs_metrics": maxdiff_metrics, "reads_not_on_own_contexts": n_tok_problem}
for s in ("primary", "fresh"):
    rs = [r for r in rows if r["set"] == s]
    lv = [r for r in rs if not r["cancel"]]
    o = {"n_listed": len(rs), "n_live": len(lv), "neurons": len({r["neuron"] for r in lv}),
         "own_median": float(np.median([r["own"] for r in rs])), "random_median": float(np.median([r["random"] for r in rs])),
         "identity_median": float(np.median([r["identity"] for r in rs])), "cancel_share": float(np.mean([r["cancel"] for r in rs])),
         "cancel_share_swapped": float(np.mean([r["cancel_sw"] for r in rs]))}
    for k in ("I_O", "I_K", "d", "Kown", "rev", "rev_ratio"):
        o[k] = boot(lv, med(k))
    o["share_O_gt_K"] = boot(lv, share("o_gt_k"))
    o["d_sib"] = boot([r for r in lv if r["d_sib"] is not None], med("d_sib"))
    o["d_non"] = boot([r for r in lv if r["d_non"] is not None], med("d_non"))
    ks = [r for r in krows if r["set"] == s]
    o["n_K"] = len(ks)
    o["n_K_sib"] = sum(r["sib"] for r in ks)
    o["n_cases_with_sib"] = sum(1 for r in lv if r["d_sib"] is not None)
    o["n_cases_with_non"] = sum(1 for r in lv if r["d_non"] is not None)
    o["crossK_median_per_K"] = float(np.median([r["crossK"] for r in ks]))
    o["falls_median"] = {f: float(np.median([r[f] for r in lv])) for f in ("own", "crossO", "random", "identity")}
    out[s] = o

# known number against SPEC6
diffs, nxt = [], []
pr = [r for r in rows if r["set"] == "primary"]
s6 = {}
for r in pr:
    c = by[r["job"]]
    key = f"{c['pole']}__c{c['c']}"
    s6[r["job"]] = {}
    for arm in ("own", "cross"):
        z = np.load(S6 / f"{key}__{arm}__g1__free.npz")
        assert z["tok"].tolist() == ctx[(c["pole"], c["c"])]
        b, a = z["a_before"].astype(np.float64), np.asarray(z["a_after"], np.float64).reshape(-1)
        p = b > 0
        s6[r["job"]][arm] = float(np.mean((b[p] - a[p]) / b[p]))
for i, r in enumerate(pr):
    q = pr[(i + 1) % len(pr)]
    diffs += [abs(r["own"] - s6[r["job"]]["own"]), abs(r["crossO"] - s6[r["job"]]["cross"])]
    nxt += [abs(r["own"] - s6[q["job"]]["own"]), abs(r["crossO"] - s6[q["job"]]["cross"])]
out["known_spec6"] = {"median": float(np.median(diffs)), "max": float(np.max(diffs)), "next_case_median": float(np.median(nxt)), "n": len(pr)}

# K list facts
out["K_facts"] = {
    "n_K": len(krows), "sibling": sum(r["sib"] for r in krows), "child_of_J": sum(r["child_of_J"] for r in krows), "O_of_O": sum(r["O_of_O"] for r in krows),
    "carried_only_as_O": sum(r["as_O"] and not r["as_J"] for r in krows), "carried_as_J": sum(r["as_J"] for r in krows),
    "non_sib_not_child": sum((not r["sib"]) and (not r["child_of_J"]) for r in krows),
    "tok_shared_with_J": sum(r["tok_KJ"] > 0 for r in krows), "tok_shared_with_O": sum(r["tok_KO"] > 0 for r in krows),
    "doc_shared_with_J": sum(r["doc_KJ"] for r in krows), "doc_shared_with_O": sum(r["doc_KO"] for r in krows),
    "window_overlap_with_J": sum(r["win_KJ"] > 0 for r in krows), "window_overlap_with_O": sum(r["win_KO"] > 0 for r in krows),
    "cases_doc_JO": sum(r["doc_JO"] for r in rows),
    "K_is_J_or_O_by_index": sum(1 for job, Ks in cases for k in Ks if k in (by[job]["c"], by[job]["o_star"])),
    "K_not_live_cluster": sum(1 for job, Ks in cases for k in Ks if not any(b["pole"] == by[job]["pole"] and alive[b["job"]] and k in (b["c"], b["o_star"]) for b in allc)),
    "neurons_total": len({r["neuron"] for r in rows}),
    "neurons_in_both_sets": len({r["neuron"] for r in rows if r["set"] == "primary"} & {r["neuron"] for r in rows if r["set"] == "fresh"}),
}
(HERE / f"read_recount_seed{SEED}.json").write_text(json.dumps({"summary": out, "cases": rows, "K": krows}, indent=1))
f3 = lambda b: f"{b['value']:.3f} [{b['lo']:.3f}, {b['hi']:.3f}]"
print(json.dumps({k: v for k, v in out.items() if k not in ("primary", "fresh")}, indent=1))
for s in ("primary", "fresh"):
    o = out[s]
    print(s, {k: (f3(v) if isinstance(v, dict) and "lo" in v else v) for k, v in o.items()})
