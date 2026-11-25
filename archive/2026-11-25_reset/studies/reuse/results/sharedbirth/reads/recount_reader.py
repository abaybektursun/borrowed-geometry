"""SPEC11 sharedbirth: the different-model reader's recount (Opus 5.5, 2026-11-02). Read-only on the bank; shares no code with
scripts/verdict_sharedbirth.py or scripts/review/fable_sharedbirth_recount.py. Fails loud: no try/except.

    python recount_reader.py <seed>     -> recount_reader_seed<seed>.json beside this file

Rebuilds the case list from the items, SPEC4's live flags, SPEC10's K rule and SPEC11 §2's existence rule; reads every arm's npz; computes
own', cross_O, cross_K, random', identity, I_O, I_K, d, the cancel rule, K's own fall, the reverse arm, the sibling split, the K-own-fall >= 0.25
restriction; Y1 and Y1f by a bootstrap over neurons (2,000 draws, the seed given); the known number against SPEC4's birth-load falls.
"""
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
R = HERE.parents[2]                     # studies/reuse
RUN = R / "results/sharedbirth/1"
SEED = int(sys.argv[1])
NB, LINE, FLOOR, CAP, M = 2000, 0.05, 0.25, 12, 50

items = json.loads((R / "inputs/birth_items.json").read_text())
bv = json.loads((R / "results/birth/verdict_birth.json").read_text())
allc = [dict(x, set="primary") for x in items["primary"]] + [dict(x, set="fresh") for x in items["fresh"]]
byjob = {x["job"]: x for x in allc}
live4 = {r["job"]: (not r["cancelled"]) for k in ("primary_birth", "fresh_birth") for r in bv["cases"][k]}
I4 = {r["job"]: r["I"] for k in ("primary_birth", "fresh_birth") for r in bv["cases"][k]}
assert set(live4) >= set(byjob), "SPEC4 verdict lacks a case"
birth_of_J = {(x["pole"], x["c"]): x["birth"] for x in allc}          # every case whose J it is (live or not)


def fall(z):
    b = z["a_before"].astype(np.float64)
    a = z["a_after"].astype(np.float64)
    a = a[0] if a.ndim == 2 else a
    p = b > 0
    return float(np.mean((b[p] - a[p]) / b[p])), int(p.sum()), b, a


# ---------------------------------------------------------------- the case list from the words of SPEC10 §3/§5 and SPEC11 §2
cases = []
for A in allc:
    if not live4[A["job"]]:
        continue
    Ks = set()
    for B in allc:
        if B["pole"] == A["pole"] and B["job"] != A["job"] and live4[B["job"]]:
            Ks |= {B["c"], B["o_star"]}
    Ks -= {A["c"], A["o_star"]}
    Ks = sorted(Ks)
    if not Ks:
        continue
    keep = [k for k in Ks if not ((A["pole"], k) in birth_of_J and birth_of_J[(A["pole"], k)] > A["birth"])]
    drop = [k for k in Ks if k not in keep]
    cases.append({"job": A["job"], "t_b": A["birth"], "K": keep, "K_dropped": drop})
listed = [c for c in cases if c["K"]]
n_spec10 = len(cases)

# compare against the bank's cases.json
bank = {}
for d in sorted(RUN.glob("t*")):
    cj = json.loads((d / "cases.json").read_text())
    for c in cj["cases"]:
        bank[c["job"]] = (int(d.name[1:]), [k["c"] for k in c["K"]], [k["c"] for k in c["K_dropped"]])
mine = {c["job"]: (c["t_b"], c["K"], c["K_dropped"]) for c in listed}
list_equal = mine == bank

# ---------------------------------------------------------------- per case falls
rows, dup_check = [], []
maxdiff_metrics = 0.0
for c in listed:
    A = byjob[c["job"]]
    s = f"t{c['t_b']:02d}"
    key = f"{A['pole']}__c{A['c']}"
    F = RUN / s / "falls"
    mt = json.loads((RUN / s / "metrics.json").read_text())["cases"][c["job"]]
    Z = {}
    names = ["identity", "own", "crossO", "random"] + [f"crossK_c{k}" for k in c["K"]] + [n for k in c["K"] for n in (f"Kown_c{k}", f"reverse_c{k}")]
    for n in names:
        z = np.load(F / f"{key}__{n}.npz")
        f, npos, b, a = fall(z)
        Z[n] = {"fall": f, "n_pos": npos, "tok": z["tok"].tolist(), "b": b, "a": a,
                "set": sorted((int(l), int(k)) for l, k in zip(z["set_layer"][0], z["set_neuron"][0]) if l >= 0)}
        maxdiff_metrics = max(maxdiff_metrics, abs(f - mt["falls"][n]["mean"]))
    J_tok = [int(t) for t in A["J_tok"][:CAP]]
    for n in ("identity", "own", "crossO", "random") + tuple(f"crossK_c{k}" for k in c["K"]):
        assert Z[n]["tok"] == J_tok, (c["job"], n, "not read on J's contexts")
    own, rnd = Z["own"]["fall"], Z["random"]["fall"]
    IKe = {k: Z[f"crossK_c{k}"]["fall"] / own for k in c["K"]}
    sib = {k: any(B["pole"] == A["pole"] and B["c"] == k and live4[B["job"]] and B["o_star"] == A["o_star"] for B in allc) for k in c["K"]}
    kown = {k: Z[f"Kown_c{k}"]["fall"] for k in c["K"]}
    rev = {k: Z[f"reverse_c{k}"]["fall"] for k in c["K"]}
    kt = {k: Z[f"Kown_c{k}"]["tok"] for k in c["K"]}
    ov = lambda X, Y: len(set(X) & set(Y)) / M
    row = {"job": c["job"], "set": A["set"], "neuron": A["pole"][:-1], "pole": A["pole"], "t_b": c["t_b"], "K": c["K"], "K_dropped": c["K_dropped"],
           "own": own, "crossO": Z["crossO"]["fall"], "random": rnd, "identity": Z["identity"]["fall"], "n_pos": Z["own"]["n_pos"],
           "crossK": {k: Z[f"crossK_c{k}"]["fall"] for k in c["K"]},
           "I_O": Z["crossO"]["fall"] / own, "I_K_each": IKe, "I_K": float(np.mean(list(IKe.values()))),
           "Kown": kown, "reverse": rev, "rev_ratio_each": {k: rev[k] / kown[k] for k in c["K"]},
           "sibling": sib, "K_birth": {k: birth_of_J.get((A["pole"], k)) for k in c["K"]},
           "K_tok_differs_from_J": {k: kt[k] != J_tok for k in c["K"]},
           "K_tok_overlap_J": {k: len(set(kt[k]) & set(J_tok)) for k in c["K"]},
           "s_JO": ov(Z["own"]["set"], Z["crossO"]["set"]), "s_KJ": {k: ov(Z[f"crossK_c{k}"]["set"], Z["own"]["set"]) for k in c["K"]},
           "s_KO": {k: ov(Z[f"crossK_c{k}"]["set"], Z["crossO"]["set"]) for k in c["K"]},
           "rev_set_is_own": all(Z[f"reverse_c{k}"]["set"] == Z["own"]["set"] for k in c["K"]),
           "kown_set_is_crossK": all(Z[f"Kown_c{k}"]["set"] == Z[f"crossK_c{k}"]["set"] for k in c["K"]),
           "I_spec4": I4[c["job"]], "a_before_same_J": max(float(np.abs(Z[n]["b"] - Z["own"]["b"]).max()) for n in ("identity", "crossO", "random") + tuple(f"crossK_c{k}" for k in c["K"]))}
    row["d"] = row["I_O"] - row["I_K"]
    row["Kown_mean"] = float(np.mean(list(kown.values())))
    row["reverse_mean"] = float(np.mean(list(rev.values())))
    row["rev_ratio"] = float(np.mean(list(row["rev_ratio_each"].values())))
    row["cancelled"] = bool(own < 2 * abs(rnd) or row["n_pos"] < 3)
    row["cancelled_swapped"] = bool(rnd < 2 * abs(own) or row["n_pos"] < 3)
    ks = [IKe[k] for k in c["K"] if sib[k]]
    kn = [IKe[k] for k in c["K"] if not sib[k]]
    kg = [IKe[k] for k in c["K"] if kown[k] >= FLOOR]
    row["d_sib"] = row["I_O"] - float(np.mean(ks)) if ks else None
    row["d_non"] = row["I_O"] - float(np.mean(kn)) if kn else None
    row["d_strong"] = row["I_O"] - float(np.mean(kg)) if kg else None
    row["n_K_strong"] = len(kg)
    rows.append(row)


def boot(rs, stat, seed=SEED):
    by = {}
    for r in rs:
        by.setdefault(r["neuron"], []).append(r)
    keys = sorted(by)
    rng = np.random.default_rng(seed)
    pt = stat(rs)
    dr = np.array([stat([r for i in rng.integers(0, len(keys), len(keys)) for r in by[keys[i]]]) for _ in range(NB)])
    dr = dr[np.isfinite(dr)]
    return {"value": float(pt), "lo": float(np.percentile(dr, 2.5)), "hi": float(np.percentile(dr, 97.5)), "n": len(rs), "n_neurons": len(keys)}


med = lambda key: (lambda rs: float(np.median([r[key] for r in rs])))
out = {"seed": SEED, "n_spec10_cases": n_spec10, "n_listed": len(listed), "list_equal_bank": list_equal,
       "n_K": sum(len(c["K"]) for c in listed), "n_K_dropped": sum(len(c["K_dropped"]) for c in cases),
       "n_cases_left_without_K": sum(not c["K"] for c in cases), "max_abs_fall_minus_metrics": maxdiff_metrics,
       "max_abs_a_before_diff_on_J": max(r["a_before_same_J"] for r in rows),
       "all_reverse_ablate_own": all(r["rev_set_is_own"] for r in rows), "all_Kown_ablate_crossK": all(r["kown_set_is_crossK"] for r in rows),
       "K_contexts_differ_from_J_all": all(v for r in rows for v in r["K_tok_differs_from_J"].values()),
       "K_tok_overlap_J_max": max(v for r in rows for v in r["K_tok_overlap_J"].values()),
       "births_by_load": {t: sum(r["t_b"] == t for r in rows) for t in range(7, 14)}}
for st in ("primary", "fresh"):
    ls = [r for r in rows if r["set"] == st]
    lv = [r for r in ls if not r["cancelled"]]
    kall = [(r, k) for r in lv for k in r["K"]]
    o = {"n_listed": len(ls), "n_live": len(lv), "n_cancelled": len(ls) - len(lv), "n_cancelled_swapped": sum(r["cancelled_swapped"] for r in ls),
         "n_neurons": len({r["neuron"] for r in lv}),
         "own": med("own")(lv), "crossO": med("crossO")(lv), "random": med("random")(lv), "identity": med("identity")(lv),
         "identity_max_abs": max(abs(r["identity"]) for r in ls),
         "I_O": boot(lv, med("I_O")), "I_K": boot(lv, med("I_K")), "d": boot(lv, med("d")),
         "share_IO_gt_IK": boot(lv, lambda rs: float(np.mean([r["I_O"] > r["I_K"] for r in rs]))),
         "Kown_per_case": boot(lv, med("Kown_mean")), "Kown_per_K": float(np.median([r["Kown"][k] for r, k in kall])),
         "n_K_under_025": sum(r["Kown"][k] < FLOOR for r, k in kall),
         "d_strong": boot([r for r in lv if r["d_strong"] is not None], med("d_strong")),
         "n_K_strong": sum(r["n_K_strong"] for r in lv),
         "reverse": boot(lv, med("reverse_mean")), "rev_ratio": boot(lv, med("rev_ratio")),
         "d_sib": boot([r for r in lv if r["d_sib"] is not None], med("d_sib")), "n_K_sib": sum(r["sibling"][k] for r, k in kall),
         "d_non": boot([r for r in lv if r["d_non"] is not None], med("d_non")), "n_K_non": sum(not r["sibling"][k] for r, k in kall),
         "I_spec4": boot(lv, med("I_spec4")), "abs_IO_minus_I4_median": float(np.median([abs(r["I_O"] - r["I_spec4"]) for r in lv])),
         "abs_IO_minus_I4_max": float(np.max([abs(r["I_O"] - r["I_spec4"]) for r in lv]))}
    o["Y_reading"] = ("H_shared-at-birth refuted" if o["d"]["lo"] > LINE else "H_old-at-birth refuted" if o["d"]["hi"] < LINE else "not separated")
    out[st] = o
both = [r for r in rows if not r["cancelled"]]
out["pooled"] = {"d": boot(both, med("d")), "Kown": boot(both, med("Kown_mean"))}

# ---------------------------------------------------------------- the known number against SPEC4's birth-load falls
B4 = R / "results/birth/1"
ours, theirs, nxt_ = [], [], []
k4 = {}
for r in rows:
    A = byjob[r["job"]]
    p = B4 / f"t{r['t_b']:02d}" / "falls" / f"{A['pole']}__c{A['c']}.npz"
    if not p.exists():
        k4[r["job"]] = None
        continue
    z = np.load(p)
    arms = [str(x) for x in z["arm"]]
    b = z["a_before"].astype(np.float64)
    pos = b > 0
    f4 = {}
    for nm in ("own", "cross", "random"):
        a = z["a_after"][arms.index(f"{nm}_direct_m50")].astype(np.float64)
        f4[nm] = float(np.mean((b[pos] - a[pos]) / b[pos]))
    same_tok = z["tok"].tolist() == [int(t) for t in A["J_tok"][:CAP]]
    k4[r["job"]] = {"set": r["set"], "own4": f4["own"], "cross4": f4["cross"], "own": r["own"], "crossO": r["crossO"], "same_tok": same_tok,
                    "I4_npz": f4["cross"] / f4["own"], "I4_verdict": r["I_spec4"],
                    "a_before_maxdiff": float(np.abs(b - np.load(RUN / f"t{r['t_b']:02d}" / "falls" / f"{A['pole']}__c{A['c']}__own.npz")["a_before"].astype(np.float64)).max()) if same_tok else None}
pr = [r for r in rows if r["set"] == "primary"]
assert all(k4[r["job"]] is not None for r in pr), "a primary case lacks SPEC4's birth-load falls"
ours = [x for r in pr for x in (r["own"], r["crossO"])]
theirs = [x for r in pr for x in (k4[r["job"]]["own4"], k4[r["job"]]["cross4"])]
nxt_ = [x for i in range(len(pr)) for x in (k4[pr[(i + 1) % len(pr)]["job"]]["own4"], k4[pr[(i + 1) % len(pr)]["job"]]["cross4"])]
out["known_spec4"] = {"n_primary": len(pr), "median_abs_diff": float(np.median(np.abs(np.subtract(ours, theirs)))),
                      "max_abs_diff": float(np.max(np.abs(np.subtract(ours, theirs)))),
                      "failing_next_case": float(np.median(np.abs(np.subtract(ours, nxt_)))),
                      "all_same_tok": all(k4[r["job"]]["same_tok"] for r in pr),
                      "a_before_maxdiff_max": max(k4[r["job"]]["a_before_maxdiff"] for r in pr),
                      "I4_npz_vs_verdict_maxdiff": max(abs(k4[r["job"]]["I4_npz"] - k4[r["job"]]["I4_verdict"]) for r in pr)}
fr = [r for r in rows if r["set"] == "fresh" and k4[r["job"]] is not None and k4[r["job"]]["same_tok"]]
out["known_spec4_fresh_extra"] = {"n_fresh_with_spec4_npz": len(fr),
                                  "median_abs_diff": float(np.median([abs(a - b) for r in fr for a, b in ((r["own"], k4[r["job"]]["own4"]), (r["crossO"], k4[r["job"]]["cross4"]))])) if fr else None}

(HERE / f"recount_reader_seed{SEED}.json").write_text(json.dumps({"summary": out, "rows": rows}, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)))
f3 = lambda b: f"{b['value']:.3f} [{b['lo']:.3f}, {b['hi']:.3f}] (n {b['n']}, {b['n_neurons']} neurons)"
print(json.dumps({k: v for k, v in out.items() if k not in ("primary", "fresh", "pooled")}, indent=1))
for st in ("primary", "fresh"):
    o = out[st]
    print(st, {k: (f3(v) if isinstance(v, dict) and "lo" in v else v) for k, v in o.items()})
print("pooled", f3(out["pooled"]["d"]), f3(out["pooled"]["Kown"]))
