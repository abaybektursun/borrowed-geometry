"""SPEC11 sharedbirth: the reader's checks of the write-up's exploratory numbers and its own exploratory checks (Opus 5.5, 2026-11-02).
Input: recount_reader_seed2.json (rows recomputed from the npz by recount_reader.py), the items, the bank. Output: explore_reader.json.
Everything here is exploratory (no frozen rule)."""
import json
import pathlib

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
R = HERE.parents[2]
RUN = R / "results/sharedbirth/1"
NB = 2000
rows = json.loads((HERE / "recount_reader_seed2.json").read_text())["rows"]
items = json.loads((R / "inputs/birth_items.json").read_text())
bv = json.loads((R / "results/birth/verdict_birth.json").read_text())
allc = items["primary"] + items["fresh"]
live4 = {r["job"]: (not r["cancelled"]) for k in ("primary_birth", "fresh_birth") for r in bv["cases"][k]}
byjob = {x["job"]: x for x in allc}
GRID = [6, 7, 8, 9, 10, 11, 12, 13]           # grid loads around the births (indices are T_n)
out = {}
for r in rows:
    r["K"] = [int(k) for k in r["K"]]
    for f in ("I_K_each", "s_KJ", "s_KO", "sibling", "K_birth", "Kown", "reverse", "crossK", "rev_ratio_each"):
        r[f] = {int(k): v for k, v in r[f].items()}


def boot(rs, stat, seed=2):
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
sets = {"primary": [r for r in rows if r["set"] == "primary"], "fresh": [r for r in rows if r["set"] == "fresh"], "pooled": rows}

# ---------------------------------------------------------------- D(i): the K kinds
kinds = {"only_O": 0, "same_load": 0, "earlier": 0, "later": 0}
gaps = []
for r in rows:
    for k in r["K"]:
        b = r["K_birth"][k]
        if b is None:
            kinds["only_O"] += 1
        elif b == r["t_b"]:
            kinds["same_load"] += 1
        elif b < r["t_b"]:
            kinds["earlier"] += 1
            gaps.append(r["t_b"] - b)
        else:
            kinds["later"] += 1
out["K_kinds"] = {**kinds, "earlier_gap_in_grid_loads": {int(g): gaps.count(g) for g in sorted(set(gaps))},
                  "by_set": {st: {kk: sum(1 for r in rs for k in r["K"] if (kk == "only_O" and r["K_birth"][k] is None) or (kk == "same_load" and r["K_birth"][k] == r["t_b"])
                                      or (kk == "earlier" and r["K_birth"][k] is not None and r["K_birth"][k] < r["t_b"])) for kk in ("only_O", "same_load", "earlier")}
                             for st, rs in sets.items() if st != "pooled"},
                  "n_cases_with_at_least_one_older_K": sum(any(r["K_birth"][k] is None or r["K_birth"][k] < r["t_b"] for k in r["K"]) for r in rows),
                  "n_cases_all_K_same_load": sum(all(r["K_birth"][k] == r["t_b"] for k in r["K"]) for r in rows)}

# only-O* K: whose O* they are and when that case was born, relative to t_b(J)
oo = []
for r in rows:
    for k in r["K"]:
        if r["K_birth"][k] is None:
            owners = [x for x in allc if x["pole"] == r["pole"] and x["o_star"] == k]
            oo.append({"job": r["job"], "t_b": r["t_b"], "K": k, "O_of": [(x["job"], x["birth"], live4[x["job"]]) for x in owners],
                       "earliest_owner_birth": min(x["birth"] for x in owners),
                       "is_O_of_O": any(x["c"] == byjob[r["job"]]["o_star"] for x in owners), "Kown": r["Kown"][k], "aP_ratio": None})
out["only_O_K"] = {"n": len(oo), "n_owner_born_at_or_before_t_b": sum(o["earliest_owner_birth"] <= o["t_b"] for o in oo),
                   "n_is_O_of_J_O": sum(o["is_O_of_O"] for o in oo), "list": oo}

# lineage of every K read
lin = {"sibling": 0, "O_of_O": 0, "child_of_J": 0, "other": 0}
for r in rows:
    A = byjob[r["job"]]
    for k in r["K"]:
        if r["sibling"][k]:
            lin["sibling"] += 1
        elif any(x["pole"] == r["pole"] and x["c"] == A["o_star"] and x["o_star"] == k for x in allc):
            lin["O_of_O"] += 1
        elif any(x["pole"] == r["pole"] and x["c"] == k and x["o_star"] == A["c"] for x in allc):
            lin["child_of_J"] += 1
        else:
            lin["other"] += 1
out["K_lineage"] = lin

# ---------------------------------------------------------------- d by K kind (exploratory)
def d_kind(pred):
    rs = []
    for r in rows:
        ks = [k for k in r["K"] if pred(r, k)]
        if ks:
            rs.append({**r, "dk": r["I_O"] - float(np.mean([r["I_K_each"][k] for k in ks])), "nk": len(ks)})
    return rs


kpred = {"same_load": lambda r, k: r["K_birth"][k] == r["t_b"], "earlier": lambda r, k: r["K_birth"][k] is not None and r["K_birth"][k] < r["t_b"],
         "only_O": lambda r, k: r["K_birth"][k] is None, "older_any": lambda r, k: r["K_birth"][k] is None or r["K_birth"][k] < r["t_b"]}
out["d_by_K_kind"] = {}
for nm, p in kpred.items():
    rs = d_kind(p)
    out["d_by_K_kind"][nm] = {st: (boot([x for x in rs if st == "pooled" or x["set"] == st], med("dk")) if [x for x in rs if st == "pooled" or x["set"] == st] else None)
                              for st in ("primary", "fresh", "pooled")}
    out["d_by_K_kind"][nm]["n_K"] = sum(x["nk"] for x in rs)
    out["d_by_K_kind"][nm]["I_K_median_per_read"] = float(np.median([r["I_K_each"][k] for r in rows for k in r["K"] if p(r, k)]))
    out["d_by_K_kind"][nm]["Kown_median_per_read"] = float(np.median([r["Kown"][k] for r in rows for k in r["K"] if p(r, k)]))
    out["d_by_K_kind"][nm]["s_KJ_median_per_read"] = float(np.median([r["s_KJ"][k] for r in rows for k in r["K"] if p(r, k)]))

# ---------------------------------------------------------------- D(ii): the line I = a + b s over reads
I_, s_, isO = [], [], []
for r in rows:
    I_.append(r["I_O"]); s_.append(r["s_JO"]); isO.append(1.0)
    for k in r["K"]:
        I_.append(r["I_K_each"][k]); s_.append(r["s_KJ"][k]); isO.append(0.0)
I_, s_, isO = map(np.array, (I_, s_, isO))
X1 = np.c_[np.ones_like(s_), s_]
b1 = np.linalg.lstsq(X1, I_, rcond=None)[0]
X2 = np.c_[np.ones_like(s_), s_, isO]
b2 = np.linalg.lstsq(X2, I_, rcond=None)[0]
rr = float(np.corrcoef(s_, I_)[0, 1])
rank = lambda v: np.argsort(np.argsort(v)).astype(float)
out["line"] = {"n_reads": int(I_.size), "intercept": float(b1[0]), "slope": float(b1[1]), "pearson_r": rr, "spearman": float(np.corrcoef(rank(s_), rank(I_))[0, 1]),
               "with_O_term": [float(x) for x in b2],
               "n_reads_I_above_1": int((I_ > 1).sum()), "n_reads_I_below_0": int((I_ < 0).sum())}
# the same line without the reads whose I exceeds 1 or falls below 0, and without neuron L14N5001
keep = (I_ >= 0) & (I_ <= 1)
b1k = np.linalg.lstsq(X1[keep], I_[keep], rcond=None)[0]
out["line"]["within_0_1"] = {"n": int(keep.sum()), "intercept": float(b1k[0]), "slope": float(b1k[1]), "pearson_r": float(np.corrcoef(s_[keep], I_[keep])[0, 1])}
nm_ = np.array([r["neuron"] for r in rows for _ in [None] + r["K"]])
k2 = nm_ != "L14N5001"
b1n = np.linalg.lstsq(X1[k2], I_[k2], rcond=None)[0]
out["line"]["without_L14N5001"] = {"n": int(k2.sum()), "intercept": float(b1n[0]), "slope": float(b1n[1]), "pearson_r": float(np.corrcoef(s_[k2], I_[k2])[0, 1])}
# the overlap s alone for O* and for K
out["line"]["s_JO_median"] = float(np.median([r["s_JO"] for r in rows]))
out["line"]["s_KJ_median"] = float(np.median([r["s_KJ"][k] for r in rows for k in r["K"]]))
out["line"]["n_s_zero"] = {"O": int(((s_ == 0) & (isO == 1)).sum()), "K": int(((s_ == 0) & (isO == 0)).sum())}
out["line"]["I_at_s_zero_median"] = {"O": float(np.median(I_[(s_ == 0) & (isO == 1)])), "K": float(np.median(I_[(s_ == 0) & (isO == 0)]))}

# ---------------------------------------------------------------- D(iii): overlap-adjusted d, several definitions
a, b = b1
for r in rows:
    r["res_O"] = r["I_O"] - (a + b * r["s_JO"])
    r["res_K"] = float(np.mean([r["I_K_each"][k] - (a + b * r["s_KJ"][k]) for k in r["K"]]))
    r["d_adj"] = r["res_O"] - r["res_K"]
    r["ds"] = r["s_JO"] - float(np.mean([r["s_KJ"][k] for k in r["K"]]))
out["d_adj"] = {st: {"residual_difference_median": boot(rs, med("d_adj")),
                     "d_minus_b_times_ds_median": float(np.median([x["d"] - b * x["ds"] for x in rs])),
                     "d_minus_b2_times_ds_median": float(np.median([x["d"] - b2[1] * x["ds"] for x in rs])),
                     "with_O_term_per_set": None} for st, rs in sets.items()}
for st, rs in sets.items():
    Ii, ss, oo_ = [], [], []
    for r in rs:
        Ii.append(r["I_O"]); ss.append(r["s_JO"]); oo_.append(1.0)
        for k in r["K"]:
            Ii.append(r["I_K_each"][k]); ss.append(r["s_KJ"][k]); oo_.append(0.0)
    bb = np.linalg.lstsq(np.c_[np.ones(len(ss)), ss, oo_], np.array(Ii), rcond=None)[0]
    out["d_adj"][st]["with_O_term_per_set"] = [float(x) for x in bb]
# correlation of d with the overlap difference
out["d_vs_ds"] = {st: {"pearson": float(np.corrcoef([x["d"] for x in rs], [x["ds"] for x in rs])[0, 1]),
                       "spearman": float(np.corrcoef(rank(np.array([x["d"] for x in rs])), rank(np.array([x["ds"] for x in rs])))[0, 1]),
                       "ds_median": float(np.median([x["ds"] for x in rs]))} for st, rs in sets.items()}

# ---------------------------------------------------------------- D(v): symmetry, the reverse ratio against I_K, paired
for r in rows:
    r["sym"] = r["rev_ratio"] - r["I_K"]
out["symmetry"] = {}
for st, rs in sets.items():
    x = np.array([r["rev_ratio"] for r in rs]); y = np.array([r["I_K"] for r in rs])
    out["symmetry"][st] = {"rev_ratio_median": float(np.median(x)), "I_K_median": float(np.median(y)), "paired_diff": boot(rs, med("sym")),
                           "spearman": float(np.corrcoef(rank(x), rank(y))[0, 1]), "pearson": float(np.corrcoef(x, y)[0, 1]),
                           "median_abs_paired_diff": float(np.median(np.abs(x - y)))}

# ---------------------------------------------------------------- re-paired readouts: is a K-own or reverse readout another case's arm, bitwise?
arrs = {}
for r in rows:
    A = byjob[r["job"]]
    key = f"{A['pole']}__c{A['c']}"
    for n in ["own", "crossO"] + [f"crossK_c{k}" for k in r["K"]]:
        z = np.load(RUN / f"t{r['t_b']:02d}" / "falls" / f"{key}__{n}.npz")
        arrs.setdefault((r["t_b"], A["pole"], tuple(z["tok"].tolist())), []).append((r["job"], n, z["a_after"][0].tobytes(), z["a_before"].tobytes()))
dup = {"Kown": 0, "reverse": 0, "Kown_n": 0, "reverse_n": 0, "Kown_is_other_case_own": 0, "reverse_is_other_case_crossK": 0}
pairs_rev = []
for r in rows:
    A = byjob[r["job"]]
    key = f"{A['pole']}__c{A['c']}"
    for k in r["K"]:
        for arm, nm in (("Kown", f"Kown_c{k}"), ("reverse", f"reverse_c{k}")):
            z = np.load(RUN / f"t{r['t_b']:02d}" / "falls" / f"{key}__{nm}.npz")
            cand = arrs.get((r["t_b"], A["pole"], tuple(z["tok"].tolist())), [])
            hit = [c for c in cand if c[2] == z["a_after"][0].tobytes() and c[3] == z["a_before"].tobytes()]
            dup[arm + "_n"] += 1
            dup[arm] += int(bool(hit))
            if arm == "Kown":
                dup["Kown_is_other_case_own"] += int(any(c[1] == "own" for c in hit))
            else:
                dup["reverse_is_other_case_crossK"] += int(any(c[1].startswith("crossK") for c in hit))
                if hit:
                    pairs_rev.append((r["job"], k, [c[0] for c in hit]))
out["repaired_readouts"] = dup
# K-own readouts that are another case's own' readout, by K kind
kk = {"same_load": [0, 0], "earlier": [0, 0], "only_O": [0, 0]}
for r in rows:
    A = byjob[r["job"]]
    key = f"{A['pole']}__c{A['c']}"
    for k in r["K"]:
        kind = "only_O" if r["K_birth"][k] is None else "same_load" if r["K_birth"][k] == r["t_b"] else "earlier"
        z = np.load(RUN / f"t{r['t_b']:02d}" / "falls" / f"{key}__Kown_c{k}.npz")
        cand = arrs.get((r["t_b"], A["pole"], tuple(z["tok"].tolist())), [])
        kk[kind][1] += 1
        kk[kind][0] += int(any(c[1] == "own" and c[2] == z["a_after"][0].tobytes() for c in cand))
out["repaired_readouts"]["Kown_is_other_case_own_by_kind"] = kk
# own' and K's own fall over the 83 cases, pooled
out["own_pooled_median"] = float(np.median([r["own"] for r in rows]))
out["Kown_pooled_median_per_case"] = float(np.median([r["Kown_mean"] for r in rows]))

# ---------------------------------------------------------------- D(c): the per-case null on the cases with two K
two = [r for r in rows if len(r["K"]) == 2]
kk_diff = [abs(r["I_K_each"][r["K"][0]] - r["I_K_each"][r["K"][1]]) for r in two]
ok_mean = [float(np.mean([abs(r["I_O"] - r["I_K_each"][k]) for k in r["K"]])) for r in two]
ok_each = [abs(r["I_O"] - r["I_K_each"][k]) for r in two for k in r["K"]]
ok_meanK = [abs(r["I_O"] - r["I_K"]) for r in two]
out["two_K_null"] = {"n_cases": len(two), "n_by_set": {st: sum(r["set"] == st for r in two) for st in ("primary", "fresh")},
                     "median_abs_K1_minus_K2": float(np.median(kk_diff)), "median_of_case_mean_abs_IO_minus_IKeach": float(np.median(ok_mean)),
                     "median_abs_IO_minus_IKeach_over_reads": float(np.median(ok_each)), "median_abs_IO_minus_IK_mean": float(np.median(ok_meanK)),
                     "n_neurons": len({r["neuron"] for r in two})}

# ---------------------------------------------------------------- D(d): per load median d
out["per_load"] = {st: {t: {"n": sum(r["t_b"] == t for r in rs), "median_d": float(np.median([r["d"] for r in rs if r["t_b"] == t])) if any(r["t_b"] == t for r in rs) else None}
                        for t in range(7, 14)} for st, rs in sets.items()}

# ---------------------------------------------------------------- D(e) and E: the extremes, the per-neuron structure
ext = sorted(rows, key=lambda r: r["d"])
out["extremes"] = [{"job": r["job"], "set": r["set"], "t_b": r["t_b"], "d": r["d"], "I_O": r["I_O"], "I_K_each": r["I_K_each"], "own": r["own"], "crossK": r["crossK"]}
                   for r in ext[:3] + ext[-3:]]
pern = {}
for st in ("primary", "fresh"):
    rs = sets[st]
    ns = sorted({r["neuron"] for r in rs})
    per = {n: {"n_cases": sum(r["neuron"] == n for r in rs), "median_d": float(np.median([r["d"] for r in rs if r["neuron"] == n]))} for n in ns}
    loo = {n: float(np.median([r["d"] for r in rs if r["neuron"] != n])) for n in ns}
    loo_iv = {}
    for n in ns:
        bb = boot([r for r in rs if r["neuron"] != n], med("d"))
        loo_iv[n] = [bb["lo"], bb["hi"]]
    pern[st] = {"per_neuron": per, "leave_one_neuron_out_median": loo, "leave_one_neuron_out_interval": loo_iv,
                "max_cases_on_one_neuron": max(v["n_cases"] for v in per.values()),
                "loo_hi_max": max(v[1] for v in loo_iv.values()), "loo_hi_max_neuron": max(loo_iv, key=lambda n: loo_iv[n][1])}
out["per_neuron"] = pern

# ---------------------------------------------------------------- B: room of the rule
for st in ("primary", "fresh"):
    rs = sets[st]
    bd = boot(rs, med("d"))
    by = {}
    for r in rs:
        by.setdefault(r["neuron"], []).append(r)
    keys = sorted(by)
    rng = np.random.default_rng(2)
    draws = np.array([np.median([r["d"] for i in rng.integers(0, len(keys), len(keys)) for r in by[keys[i]]]) for _ in range(NB)])
    out.setdefault("room", {})[st] = {"d": bd, "shift_needed_for_lo_above_0.05": 0.05 - bd["lo"], "point_d_then": bd["value"] + 0.05 - bd["lo"],
                                     "share_of_draws_with_median_d_above_0.05": float(np.mean(draws > 0.05)),
                                     "n_cases_d_above_0.05": sum(r["d"] > 0.05 for r in rs), "n_cases_d_below_minus_0.05": sum(r["d"] < -0.05 for r in rs),
                                     "n_neurons_median_d_above_0.05": sum(np.median([r["d"] for r in by[n]]) > 0.05 for n in keys),
                                     "half_width": (bd["hi"] - bd["lo"]) / 2}
# seeds 0..9 for Y1, Y1f
out["seeds"] = {st: {s: [round(boot(sets[st], med("d"), s)["lo"], 4), round(boot(sets[st], med("d"), s)["hi"], 4)] for s in range(10)} for st in ("primary", "fresh")}
# an unrelated-neuron positive control for the rule's room: if I_K were the two-neuron level (SPEC4: 0.012 at birth), d = I_O - 0.012
for st in ("primary", "fresh"):
    rs = [{**r, "d_null": r["I_O"] - 0.012} for r in sets[st]]
    out["room"][st]["d_if_I_K_were_two_neuron_null_0.012"] = boot(rs, med("d_null"))

(HERE / "explore_reader.json").write_text(json.dumps(out, indent=1, default=str))
for k, v in out.items():
    if k in ("only_O_K",):
        print(k, {kk: vv for kk, vv in v.items() if kk != "list"})
        for o in v["list"]:
            print("   ", o)
    elif k == "per_neuron":
        for st, x in v.items():
            print(k, st, "max cases/neuron", x["max_cases_on_one_neuron"], "LOO hi max", round(x["loo_hi_max"], 3), x["loo_hi_max_neuron"])
            print("    ", {n: (y["n_cases"], round(y["median_d"], 3)) for n, y in x["per_neuron"].items()})
    else:
        print(k, json.dumps(v, default=str)[:1500])

# ---------------------------------------------------------------- the older-cluster term and the overlap-adjusted d, line refit in each bootstrap draw
def fit_O(rs):
    Ii, ss, oo_ = [], [], []
    for r in rs:
        Ii.append(r["I_O"]); ss.append(r["s_JO"]); oo_.append(1.0)
        for k in r["K"]:
            Ii.append(r["I_K_each"][k]); ss.append(r["s_KJ"][k]); oo_.append(0.0)
    return np.linalg.lstsq(np.c_[np.ones(len(ss)), ss, oo_], np.array(Ii), rcond=None)[0]


def adj_refit(rs):
    Ii, ss = [], []
    for r in rs:
        Ii.append(r["I_O"]); ss.append(r["s_JO"])
        for k in r["K"]:
            Ii.append(r["I_K_each"][k]); ss.append(r["s_KJ"][k])
    a_, b_ = np.linalg.lstsq(np.c_[np.ones(len(ss)), ss], np.array(Ii), rcond=None)[0]
    return float(np.median([(r["I_O"] - a_ - b_ * r["s_JO"]) - np.mean([r["I_K_each"][k] - a_ - b_ * r["s_KJ"][k] for k in r["K"]]) for r in rs]))


out["O_term_boot"] = {st: boot(rs, lambda q: float(fit_O(q)[2])) for st, rs in sets.items()}
out["d_adj_refit_boot"] = {st: boot(rs, adj_refit) for st, rs in sets.items()}
out["symmetry_fresh_seeds"] = {s: [round(v, 4) for v in (lambda b: (b["lo"], b["hi"]))(boot(sets["fresh"], med("sym"), s))] for s in range(10)}
(HERE / "explore_reader.json").write_text(json.dumps(out, indent=1, default=str))
for k in ("O_term_boot", "d_adj_refit_boot", "symmetry_fresh_seeds"):
    print(k, json.dumps(out[k]))
