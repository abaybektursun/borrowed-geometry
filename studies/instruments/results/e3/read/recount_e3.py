"""Reader 1: independent recount of E3 from the npz bank and the items (not from partitions.json, which is only compared at the end).
Own ARI (Hubert-Arabie pair counts) checked against scikit-learn; V rebuilt (cosine on L2-normalized rows of A_U with B_t columns removed, average
linkage cut at k = |C|); null with seed 1; R1, R2 (seed-0 split as frozen, and a seed-1 split), the ceiling, by band, ARI(V, K), V's largest
cluster; exploratory: a Ward clustering of the same rows (balanced variant). Bootstrap over poles, 2,000 draws, seeds 0 and 1.
    uv run --no-project --with numpy --with scipy --with scikit-learn python recount_e3.py
"""
import json
import pathlib
from math import comb

import numpy as np
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.spatial.distance import squareform
from sklearn.metrics import adjusted_rand_score

BANK = pathlib.Path("/Users/abaybektursun/projects/interp_research/studies/instruments/results/e3/1/t15/e3")
HERE = pathlib.Path(__file__).resolve().parent
items = json.loads((HERE.parents[2] / "inputs/e3_items.json").read_text())
parts = json.loads((HERE.parent / "partitions.json").read_text())["poles"]
verd = json.loads((HERE.parent / "verdict_e3.json").read_text())


def my_ari(a, b):
    a, b = np.asarray(a), np.asarray(b)
    n = len(a)
    _, ia = np.unique(a, return_inverse=True)
    _, ib = np.unique(b, return_inverse=True)
    M = np.zeros((ia.max() + 1, ib.max() + 1), int)
    np.add.at(M, (ia, ib), 1)
    s = sum(comb(int(x), 2) for x in M.ravel())
    sa = sum(comb(int(x), 2) for x in M.sum(1))
    sb = sum(comb(int(x), 2) for x in M.sum(0))
    e = sa * sb / comb(n, 2)
    mx = 0.5 * (sa + sb)
    return 1.0 if mx == e else float((s - e) / (mx - e))


def labels(cl):
    lab = np.full(50, -1)
    for j, c in enumerate(sorted(cl, key=lambda c: c["c"])):
        lab[c["ranks"]] = j
    assert (lab >= 0).all()
    return lab


def cosd(X):
    Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
    D = np.clip(1 - Xn @ Xn.T, 0, 2)
    D = (D + D.T) / 2
    np.fill_diagonal(D, 0)
    return D


def avg_cut(X, k):
    return cut_tree(linkage(squareform(cosd(X), checks=False), "average"), n_clusters=k).ravel()


def ward_cut(X, k):
    Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
    return cut_tree(linkage(Xn, "ward"), n_clusters=k).ravel()


def mode(x):
    return int(np.argmax(np.bincount(x)))


def heldout(X, C, K, k, seed, cutter):
    held = np.sort(np.random.default_rng(seed).choice(50, 10, replace=False))
    tr = np.setdiff1d(np.arange(50), held)
    Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
    lab = cutter(X[tr], k)
    cent = np.stack([Xn[tr][lab == j].mean(0) for j in range(k)])
    cent /= np.linalg.norm(cent, axis=1, keepdims=True)
    maj = np.array([mode(C[tr][lab == j]) for j in range(k)])
    pd = maj[np.argmax(Xn[held] @ cent.T, 1)]
    ov = mode(C[tr])
    pt = np.array([mode(C[tr][K[tr] == K[h]]) if (K[tr] == K[h]).any() else ov for h in held])
    return float((pd == C[held]).mean()), float((pt == C[held]).mean()), float((C[held] == ov).mean())


rows, sk_diff, v_match = [], 0.0, []
for p in items["poles"]:
    C = labels(p["C"])
    K = np.unique([c["token_string"] for c in p["contexts"]], return_inverse=True)[1]
    k = len(p["C"])
    C1 = labels(p["C1"]) if p["C1"] else None
    r = {"pole": p["pole"], "layer": p["layer"], "band": p["band"], "k": k, "cluster_bank": p["cluster_bank"]}
    if C1 is not None:
        r["ceil"] = my_ari(C, C1)
        rng = np.random.default_rng(1)
        r["ceil_null_p95"] = float(np.percentile([my_ari(C, rng.permutation(C1)) for _ in range(500)], 95))
    if k < 2:
        r["excluded"] = True
        rows.append(r)
        continue
    with np.load(BANK / f"{p['pole']}.npz") as z:
        A = z["A_U"].astype(np.float64) * z["A_U_scale"].astype(np.float64)[:, None]
        B = z["U_in_B"].astype(bool)
    X = A[:, ~B]
    V = avg_cut(X, k)
    W = ward_cut(X, k)
    r["excluded"] = False
    Dc = np.unique([c["doc"] for c in p["contexts"]], return_inverse=True)[1]
    r["ari_VC"], r["ari_KC"], r["ari_VK"], r["ari_WC"] = my_ari(V, C), my_ari(K, C), my_ari(V, K), my_ari(W, C)
    r["ari_WK"], r["ari_DocC"], r["ari_WDoc"], r["ari_VDoc"], r["k_doc"] = my_ari(W, K), my_ari(Dc, C), my_ari(W, Dc), my_ari(V, Dc), int(Dc.max() + 1)
    rngw = np.random.default_rng(1)
    r["ward_null_p95"] = float(np.percentile([my_ari(C, rngw.permutation(W)) for _ in range(500)], 95))
    for a, b in ((V, C), (K, C), (V, K)):
        sk_diff = max(sk_diff, abs(my_ari(a, b) - adjusted_rand_score(a, b)))
    v_match.append(my_ari(V, parts[p["pole"]]["masked"]["V"]))
    rng = np.random.default_rng(1)
    nul = [my_ari(C, rng.permutation(V)) for _ in range(2000)]
    r["null_p95"] = float(np.percentile(nul, 95))
    r["above_null"] = r["ari_VC"] > r["null_p95"]
    r["largest_V_share"] = float(np.bincount(V).max() / 50)
    r["largest_W_share"] = float(np.bincount(W).max() / 50)
    r["largest_C_share"] = float(np.bincount(C).max() / 50)
    r["ho0"] = heldout(X, C, K, k, 0, avg_cut)
    r["ho1"] = heldout(X, C, K, k, 1, avg_cut)
    r["ho0_ward"] = heldout(X, C, K, k, 0, ward_cut)
    rows.append(r)

inc = [r for r in rows if not r["excluded"]]


def boot(x, stat, seed):
    x = np.asarray(x, float)
    idx = np.random.default_rng(seed).integers(len(x), size=(2000, len(x)))
    b = stat(x[idx], axis=1)
    return {"value": float(stat(x)), "lo": float(np.percentile(b, 2.5)), "hi": float(np.percentile(b, 97.5)), "n": len(x)}


out = {"n_poles": len(rows), "n_included": len(inc), "excluded": [r["pole"] for r in rows if r["excluded"]], "my_ari_vs_sklearn_max_abs": sk_diff,
       "V_rebuilt_vs_partitions_json": {"min_ari": float(min(v_match)), "n_identical": int(sum(x == 1.0 for x in v_match))}}
for seed in (0, 1):
    s = {}
    D = [r["ari_VC"] - r["ari_KC"] for r in inc]
    s["R1_D_median"] = boot(D, np.median, seed)
    s["ari_VC_median"] = boot([r["ari_VC"] for r in inc], np.median, seed)
    s["ari_KC_median"] = boot([r["ari_KC"] for r in inc], np.median, seed)
    s["ari_VK_median"] = boot([r["ari_VK"] for r in inc], np.median, seed)
    s["share_above_null"] = boot([r["above_null"] for r in inc], np.mean, seed)
    s["R2_mean_frozen_split"] = boot([r["ho0"][0] - r["ho0"][1] for r in inc], np.mean, seed)
    s["R2_mean_seed1_split"] = boot([r["ho1"][0] - r["ho1"][1] for r in inc], np.mean, seed)
    s["R2_mean_ward_frozen_split"] = boot([r["ho0_ward"][0] - r["ho0_ward"][1] for r in inc], np.mean, seed)
    s["by_band"] = {}
    for band, rs in (("layers 1-3", [r for r in inc if r["layer"] <= 3]), ("layers 4-31", [r for r in inc if r["layer"] >= 4])):
        s["by_band"][band] = {"n": len(rs), "D": boot([r["ari_VC"] - r["ari_KC"] for r in rs], np.median, seed),
                              "ari_VC": float(np.median([r["ari_VC"] for r in rs])), "ari_KC": float(np.median([r["ari_KC"] for r in rs])),
                              "D_ward": boot([r["ari_WC"] - r["ari_KC"] for r in rs], np.median, seed)}
    s["ward_exploratory"] = {"ari_WC_median": boot([r["ari_WC"] for r in inc], np.median, seed),
                             "D_ward_median": boot([r["ari_WC"] - r["ari_KC"] for r in inc], np.median, seed)}
    s["ward_exploratory"]["ari_WK_median"] = float(np.median([r["ari_WK"] for r in inc]))
    s["ward_exploratory"]["share_above_own_null"] = float(np.mean([r["ari_WC"] > r["ward_null_p95"] for r in inc]))
    s["doc_partition"] = {"ari_DocC_median": boot([r["ari_DocC"] for r in inc], np.median, seed), "ari_WDoc_median": float(np.median([r["ari_WDoc"] for r in inc])),
                          "ari_VDoc_median": float(np.median([r["ari_VDoc"] for r in inc])), "k_doc_median": float(np.median([r["k_doc"] for r in inc])),
                          "D_ward_minus_doc_median": boot([r["ari_WC"] - r["ari_DocC"] for r in inc], np.median, seed)}
    out[f"seed{seed}"] = s
out["null_p95_median"] = float(np.median([r["null_p95"] for r in inc]))
out["heldout_means_frozen_split"] = {k: float(np.mean([r["ho0"][i] for r in inc])) for i, k in enumerate(("driver", "token", "majority"))}
out["heldout_means_seed1_split"] = {k: float(np.mean([r["ho1"][i] for r in inc])) for i, k in enumerate(("driver", "token", "majority"))}
out["heldout_means_ward"] = {k: float(np.mean([r["ho0_ward"][i] for r in inc])) for i, k in enumerate(("driver", "token", "majority"))}
low = [r for r in rows if r["cluster_bank"] == "lowlayer" and "ceil" in r]
out["ceiling"] = {"lowlayer_n": len(low), "lowlayer_median": float(np.median([r["ceil"] for r in low])),
                  "all_n": sum("ceil" in r for r in rows), "all": boot([r["ceil"] for r in rows if "ceil" in r], np.median, 1),
                  "null_p95_median_all": float(np.median([r["ceil_null_p95"] for r in rows if "ceil" in r]))}
out["V_largest_cluster_share"] = {"median": float(np.median([r["largest_V_share"] for r in inc])), "share_poles_ge_0.60": float(np.mean([r["largest_V_share"] >= 0.6 for r in inc])),
                                  "ward_median": float(np.median([r["largest_W_share"] for r in inc])), "C_median": float(np.median([r["largest_C_share"] for r in inc]))}
out["k_C_median"] = float(np.median([r["k"] for r in inc]))
vm = verd["reported"]["masked"]
out["compare_with_verdict"] = {"R1": [verd["R1"]["value"], verd["R1"]["lo"], verd["R1"]["hi"]], "ari_VC": [vm["ari_VC"]["value"], vm["ari_VC"]["lo"], vm["ari_VC"]["hi"]],
                               "ari_KC": [verd["reported"]["ari_KC"]["value"]], "null_p95_median": vm["null_ari_p95_median"],
                               "share_above_null": vm["share_above_null_ari"]["value"], "R2": [verd["R2"]["value"], verd["R2"]["lo"], verd["R2"]["hi"]],
                               "heldout_mean": {k: vm["heldout_mean"][k]["value"] for k in ("driver", "token", "majority")},
                               "ceiling_low": verd["gates"]["ceiling"]["median_ari_s0_s1"], "ceiling_all": verd["reported"]["ceiling_all_poles"]["ari"]["value"]}
(HERE / "recount_e3.json").write_text(json.dumps({"summary": out, "poles": rows}, indent=1))
print(json.dumps(out, indent=1))
