"""Exploratory checks on SPEC10 from read_recount_seed2.json (run read_recount.py 2 first). Bootstrap over neurons, 2,000 draws, seed 2.

    python3 read_explore.py        writes read_explore.json beside this script
"""
import json
import pathlib

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
D = json.loads((HERE / "read_recount_seed2.json").read_text())
rows, K = D["cases"], D["K"]
NB, SEED = 2000, 2


def boot(rs, f):
    g = {}
    for r in rs:
        g.setdefault(r["neuron"], []).append(r)
    keys = sorted(g)
    rng = np.random.default_rng(SEED)
    dr = np.asarray([f([r for i in rng.integers(0, len(keys), len(keys)) for r in g[keys[i]]]) for _ in range(NB)])
    dr = dr[np.isfinite(dr)]
    return {"value": f(rs), "lo": float(np.percentile(dr, 2.5)), "hi": float(np.percentile(dr, 97.5)), "n": len(rs), "neurons": len(keys)}


med = lambda k: (lambda rs: float(np.median([r[k] for r in rs])))
f3 = lambda b: f"{b['value']:.3f} [{b['lo']:.3f}, {b['hi']:.3f}] (n {b['n']}, {b['neurons']} neurons)"


def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


R = {r["job"]: r for r in rows}
out = {}
for k in K:
    k["kind"] = "sibling" if k["sib"] else "child_of_J" if k["child_of_J"] else "O_of_O*" if k["O_of_O"] else "other"
    k["I_O"] = R[k["job"]]["I_O"]
    k["d_k"] = k["I_O"] - k["I_K"]

# 1. K kinds and driver overlaps
kinds = {}
for s in ("primary", "fresh", "all"):
    ks = [k for k in K if s == "all" or k["set"] == s]
    kinds[s] = {}
    for kind in ("sibling", "child_of_J", "O_of_O*", "other", "any"):
        kk = [k for k in ks if kind == "any" or k["kind"] == kind]
        if not kk:
            continue
        kinds[s][kind] = {"n_K": len(kk), "ov_KJ": float(np.median([k["ov_KJ"] for k in kk])), "ov_KO": float(np.median([k["ov_KO"] for k in kk])),
                          "ov_JO": float(np.median([k["ov_JO"] for k in kk])), "ov_KJO": float(np.median([k["ov_KJO"] for k in kk])),
                          "mean_ov_KJ": float(np.mean([k["ov_KJ"] for k in kk])), "mean_ov_KO": float(np.mean([k["ov_KO"] for k in kk])),
                          "mean_ov_JO": float(np.mean([k["ov_JO"] for k in kk])), "mean_ov_KJO": float(np.mean([k["ov_KJO"] for k in kk])),
                          "I_K_median": float(np.median([k["I_K"] for k in kk])), "d_k_median": float(np.median([k["d_k"] for k in kk])),
                          "share_dk_pos": float(np.mean([k["d_k"] > 0 for k in kk]))}
out["kinds"] = kinds
# share of D'(K) ∩ D'(J) that is also in D'(O*)
kj = sum(k["ov_KJ"] for k in K)
out["share_of_KJ_overlap_inside_DO"] = float(sum(k["ov_KJO"] for k in K) / kj) if kj else None
out["K_with_ov_KO_gt_0"] = int(sum(k["ov_KO"] > 0 for k in K))

# 2. per-K d by kind, bootstrap over neurons (per-K rows)
out["d_by_kind"] = {}
for s in ("primary", "fresh", "all"):
    for kind in ("sibling", "child_of_J", "O_of_O*", "other", "not_child_not_sib"):
        kk = [k for k in K if (s == "all" or k["set"] == s) and (k["kind"] == kind or (kind == "not_child_not_sib" and k["kind"] in ("O_of_O*", "other")))]
        if len(kk) >= 3 and len({k["neuron"] for k in kk}) >= 2:
            out["d_by_kind"][f"{s} {kind}"] = boot(kk, med("d_k"))

# 3. case-level d with I_K restricted to K that are neither siblings nor children of J; and excluding child_of_J only
for label, keep in (("no_child_of_J", lambda k: k["kind"] != "child_of_J"), ("sib_only", lambda k: k["kind"] == "sibling"),
                    ("ov_KO_le_median", None), ("no_doc_shared_with_J", lambda k: not k["doc_KJ"])):
    if keep is None:
        mko = float(np.median([k["ov_KO"] for k in K]))
        keep = (lambda m: (lambda k: k["ov_KO"] <= m))(mko)
        out["ov_KO_median_all"] = mko
    for s in ("primary", "fresh"):
        rs = []
        for r in rows:
            if r["set"] != s:
                continue
            kk = [k for k in K if k["job"] == r["job"] and keep(k)]
            if kk:
                rs.append({"neuron": r["neuron"], "d": r["I_O"] - float(np.mean([k["I_K"] for k in kk]))})
        out[f"d_case_{label} {s}"] = boot(rs, med("d")) if len({x["neuron"] for x in rs}) >= 2 else {"n": len(rs)}

# 4. per-case null: two K on the same case
two = [r for r in rows if r["nK"] == 2]
null_rows, obs_rows = [], []
for r in two:
    kk = [k for k in K if k["job"] == r["job"]]
    null_rows.append({"neuron": r["neuron"], "absdiff": abs(kk[0]["I_K"] - kk[1]["I_K"]), "set": r["set"]})
    obs_rows.append({"neuron": r["neuron"], "absdiff": float(np.mean([abs(r["I_O"] - k["I_K"]) for k in kk])), "set": r["set"]})
out["two_K"] = {"n_cases": len(two), "primary": sum(r["set"] == "primary" for r in two), "fresh": sum(r["set"] == "fresh" for r in two),
                "abs_IK1_minus_IK2": boot(null_rows, med("absdiff")), "abs_IO_minus_IK_same_cases": boot(obs_rows, med("absdiff")),
                "paired_obs_minus_null": boot([{"neuron": a["neuron"], "x": b["absdiff"] - a["absdiff"]} for a, b in zip(null_rows, obs_rows)], med("x"))}
# the two-K spread as a reference for the d line: half-width of |IK1-IK2| distribution
out["two_K"]["abs_IK1_minus_IK2_p95"] = float(np.percentile([x["absdiff"] for x in null_rows], 95))

# 5. reverse arm against I_K, paired per K
for s in ("primary", "fresh", "all"):
    kk = [k for k in K if s == "all" or k["set"] == s]
    for k in kk:
        k["rev_minus_IK"] = k["rev_ratio"] - k["I_K"]
    out[f"reverse {s}"] = {"rev_ratio_median": float(np.median([k["rev_ratio"] for k in kk])), "I_K_median": float(np.median([k["I_K"] for k in kk])),
                           "paired_rev_minus_IK": boot(kk, med("rev_minus_IK")), "spearman_rev_IK": spearman([k["rev_ratio"] for k in kk], [k["I_K"] for k in kk]),
                           "share_within_0.1": float(np.mean([abs(k["rev_minus_IK"]) <= 0.1 for k in kk])), "n_K": len(kk)}

# 6. dependence against driver overlap with J (both arms): does one line fit O* and K?
pts = [{"I": r["I_O"], "ov": r["ov_JO"], "arm": "O", "neuron": r["neuron"], "set": r["set"]} for r in rows] + \
      [{"I": k["I_K"], "ov": k["ov_KJ"], "arm": "K", "neuron": k["neuron"], "set": k["set"]} for k in K]
for s in ("primary", "fresh", "all"):
    ps = [p for p in pts if s == "all" or p["set"] == s]
    x = np.asarray([p["ov"] for p in ps]); y = np.asarray([p["I"] for p in ps]); a = np.asarray([p["arm"] == "O" for p in ps], float)
    X = np.column_stack([np.ones_like(x), x, a])
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    X0 = np.column_stack([np.ones_like(x), x])
    b0 = np.linalg.lstsq(X0, y, rcond=None)[0]
    out[f"I_vs_overlap {s}"] = {"n_points": len(ps), "spearman_I_ov_O": spearman([p["ov"] for p in ps if p["arm"] == "O"], [p["I"] for p in ps if p["arm"] == "O"]),
                                "spearman_I_ov_K": spearman([p["ov"] for p in ps if p["arm"] == "K"], [p["I"] for p in ps if p["arm"] == "K"]),
                                "ols_I_on_ov": {"intercept": float(b0[0]), "slope": float(b0[1])},
                                "ols_I_on_ov_plus_armO": {"intercept": float(beta[0]), "slope": float(beta[1]), "armO": float(beta[2])},
                                "ov_median_O": float(np.median([p["ov"] for p in ps if p["arm"] == "O"])), "ov_median_K": float(np.median([p["ov"] for p in ps if p["arm"] == "K"])),
                                "I_at_ov0_O": float(np.median([p["I"] for p in ps if p["arm"] == "O" and p["ov"] == 0])) if any(p["arm"] == "O" and p["ov"] == 0 for p in ps) else None,
                                "n_ov0_O": int(sum(p["arm"] == "O" and p["ov"] == 0 for p in ps)),
                                "I_at_ov0_K": float(np.median([p["I"] for p in ps if p["arm"] == "K" and p["ov"] == 0])) if any(p["arm"] == "K" and p["ov"] == 0 for p in ps) else None,
                                "n_ov0_K": int(sum(p["arm"] == "K" and p["ov"] == 0 for p in ps))}
# overlap-adjusted d per case: residual of I_O minus residual of mean I_K under the pooled line, bootstrap over neurons
for s in ("primary", "fresh"):
    b = out[f"I_vs_overlap {s}"]["ols_I_on_ov"]
    rs = []
    for r in rows:
        if r["set"] != s:
            continue
        kk = [k for k in K if k["job"] == r["job"]]
        res_O = r["I_O"] - (b["intercept"] + b["slope"] * r["ov_JO"])
        res_K = float(np.mean([k["I_K"] - (b["intercept"] + b["slope"] * k["ov_KJ"]) for k in kk]))
        rs.append({"neuron": r["neuron"], "d_adj": res_O - res_K, "dov": r["ov_JO"] - float(np.mean([k["ov_KJ"] for k in kk]))})
    out[f"d_overlap_adjusted {s}"] = boot(rs, med("d_adj"))
    out[f"d_overlap {s} (ov_JO - mean ov_KJ)"] = boot(rs, med("dov"))
    out[f"spearman d vs d_overlap {s}"] = spearman([x["dov"] for x in rs], [r["d"] for r in rows if r["set"] == s])

# 7. pooled d over every case (both sets), exploratory
out["d_pooled_107"] = boot(rows, med("d"))
out["I_O_pooled"] = boot(rows, med("I_O"))
out["I_K_pooled"] = boot(rows, med("I_K"))
# 8. I_K distribution per K
ik = np.asarray([k["I_K"] for k in K])
out["I_K_per_K"] = {"p10": float(np.percentile(ik, 10)), "p25": float(np.percentile(ik, 25)), "median": float(np.median(ik)), "p75": float(np.percentile(ik, 75)),
                    "p90": float(np.percentile(ik, 90)), "share_below_0.065": float(np.mean(ik < 0.065)), "share_below_0.10": float(np.mean(ik < 0.10)),
                    "share_above_0.5": float(np.mean(ik > 0.5))}
io = np.asarray([r["I_O"] for r in rows])
out["I_O_per_case"] = {"p10": float(np.percentile(io, 10)), "median": float(np.median(io)), "p90": float(np.percentile(io, 90)), "share_below_0.065": float(np.mean(io < 0.065))}

(HERE / "read_explore.json").write_text(json.dumps(out, indent=1))
for k, v in out.items():
    if isinstance(v, dict) and "lo" in v:
        print(k, f3(v))
    else:
        print(k, json.dumps(v, default=str)[:900])
