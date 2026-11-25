"""READ_e4 recount (independent reader; EXPLORATORY stage, amendment 40). Own code: no import from the study's scripts or infra.
Reads by absolute path (read-only): the E4 bank (e4/<pole>.npz, samples), e4_items.json, results/e3/partitions_ward.json and the E3 bank
(e3/<pole>.npz) for the Ward check. Writes recount_e4.json beside this file.

    uv run --no-project --with numpy --with scipy python recount_e4.py
"""
import json
import pathlib

import numpy as np
from scipy.cluster.hierarchy import cut_tree, linkage

MAIN = pathlib.Path("/Users/abaybektursun/projects/interp_research/studies/instruments")
RUN = MAIN / "results/e4/1/t15"
E3 = MAIN / "results/e3/1/t15/e3"
OUT = pathlib.Path(__file__).resolve().parent / "recount_e4.json"
M = 50


def job_fall(b, a):
    pos = b > 0
    return (float(((b[pos] - a[pos]) / b[pos]).mean()) if pos.any() else np.nan), int(pos.sum())


def canon(lab):
    m, out = {}, []
    for x in lab:
        m.setdefault(int(x), len(m))
        out.append(m[int(x)])
    return out


def sides(W, rank_doc):
    lab = np.asarray(W)
    q = []
    for j in np.unique(lab):
        rs = np.flatnonzero(lab == j).tolist()
        seen, keep = set(), []
        for r in rs:
            if rank_doc[r] not in seen:
                seen.add(rank_doc[r])
                keep.append(r)
        if len(keep) >= 6:
            q.append((-len(rs), rs[0], keep[:12]))
    q.sort()
    return [x[2] for x in q[:2]] if len(q) >= 2 else None


def boot_neuron(rows, stat, seed, B=2000):
    neurons = sorted({r["neuron"] for r in rows})
    by = {n: [r for r in rows if r["neuron"] == n] for n in neurons}
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(B):
        pick = rng.integers(0, len(neurons), len(neurons))
        rs = [r for i in pick for r in by[neurons[i]]]
        vals.append(stat(rs))
    v = np.array(vals, float)
    v = v[np.isfinite(v)]
    return [round(float(stat(rows)), 4), round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]


def pr(rs, x, y):
    return float(np.corrcoef([r[x] for r in rs], [r[y] for r in rs])[0, 1])


def fit(rs, y):
    s, i = np.polyfit([r["s_true"] for r in rs], [r[y] for r in rs], 1)
    return float(s), float(i)


def main():
    items = json.load(open(MAIN / "inputs/e4_items.json"))
    ward = json.load(open(MAIN / "results/e3/partitions_ward.json"))["poles"]
    out = {}

    # 1. Ward partition from the E3 bank (masked, L2-normalised, Ward, k = |C|) and the sides rebuilt from it
    wd, sd, n = 0, 0, 0
    bad = []
    for c in items["cases"]:
        p = c["pole"]
        z = np.load(E3 / f"{p}.npz")
        X = z["A_U"].astype(np.float64) * z["A_U_scale"][:, None]
        X = X[:, ~z["U_in_B"]]
        Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
        k = ward[p]["k_C"]
        W = cut_tree(linkage(Xn, "ward"), n_clusters=k).ravel()
        same = canon(W) == canon(ward[p]["W"])
        wd += same
        rank_doc = [int(d) for d in z["doc"]]
        sA_B = sides(ward[p]["W"], rank_doc)
        ok = sA_B is not None and sA_B[0] == c["A"]["ranks"] and sA_B[1] == c["B"]["ranks"]
        sd += ok
        n += 1
        if not (same and ok):
            bad.append(p)
    out["ward_check"] = {"cases": n, "my_ward_equals_partitions_ward": wd, "sides_rebuilt_equal_items": sd, "mismatches": bad[:10]}

    # 2. cases from the E4 bank
    rows = []
    for c in items["cases"]:
        z = np.load(RUN / "e4" / f"{c['pole']}.npz")
        names = [str(x) for x in z["arms"]]
        b, A = z["a_before"].astype(np.float64), z["a_after"].astype(np.float64)
        F = {nm: job_fall(b, A[i]) for i, nm in enumerate(names)}
        S = {k[4:-6]: [(int(l), int(q)) for l, q in zip(z[k], z[k.replace("_layer", "_neuron")])] for k in z.files if k.startswith("set_") and k.endswith("_layer")}
        ov = lambda x, y: len(set(S[x]) & set(S[y])) / M
        r = {"pole": c["pole"], "neuron": c["pole"][:-1], "layer": c["layer"], "band": c["band"],
             "shared_doc": bool(set(c["A"]["doc"]) & set(c["B"]["doc"])),
             "s_true": ov("own", "cross"), "s_proxy": ov("proxy_A", "proxy_B"), "s_abar": ov("proxy_abar_A", "proxy_abar_B"),
             "proxy_ov": 0.5 * (ov("proxy_A", "own") + ov("proxy_B", "cross")), "abar_ov_true": 0.5 * (ov("proxy_abar_A", "own") + ov("proxy_abar_B", "cross")),
             "top10_shared": len(set(S["own"][:10]) & set(S["cross"])) / 10}
        for v in ("zero", "mean"):
            fo, npos = F[f"own__{v}"]
            fc, _ = F[f"cross__{v}"]
            fr, _ = F[f"random__{v}"]
            r[f"I_{v}"] = fc / fo if fo != 0 else np.nan
            r[f"live_{v}"] = bool(np.isfinite(r[f"I_{v}"]) and fo >= 2 * abs(fr) and npos >= 3)
            r[f"own_{v}"] = fo
        # banked s values agree with mine
        assert abs(r["s_true"] - float(z["s_true"])) < 1e-12 and abs(r["s_proxy"] - float(z["s_proxy"])) < 1e-12 and abs(r["s_abar"] - float(z["s_proxy_abar"])) < 1e-12
        rows.append(r)
    lz = [r for r in rows if r["live_zero"]]
    lm = [r for r in rows if r["live_mean"]]
    out["counts"] = {"cases": len(rows), "neurons": len({r["neuron"] for r in rows}), "live_zero": len(lz), "live_mean": len(lm),
                     "shared_doc": sum(r["shared_doc"] for r in rows)}
    for seed in (1, 2):
        s = {}
        s["R1_r_Izero_sproxy"] = boot_neuron(lz, lambda q: pr(q, "I_zero", "s_proxy"), seed)
        s["r_Izero_strue"] = boot_neuron(lz, lambda q: pr(q, "I_zero", "s_true"), seed)
        s["R2_slope_zero"] = boot_neuron(lz, lambda q: fit(q, "I_zero")[0], seed)
        s["R2_intercept_zero"] = boot_neuron(lz, lambda q: fit(q, "I_zero")[1], seed)
        s["slope_mean"] = boot_neuron(lm, lambda q: fit(q, "I_mean")[0], seed)
        s["intercept_mean"] = boot_neuron(lm, lambda q: fit(q, "I_mean")[1], seed)
        s["r_Imean_sproxy"] = boot_neuron(lm, lambda q: pr(q, "I_mean", "s_proxy"), seed)
        s["r_Imean_strue"] = boot_neuron(lm, lambda q: pr(q, "I_mean", "s_true"), seed)
        clean = [r for r in lz if not r["shared_doc"]]
        s["R1_clean"] = boot_neuron(clean, lambda q: pr(q, "I_zero", "s_proxy"), seed) + [len(clean)]
        s["r_Izero_sabar"] = boot_neuron(lz, lambda q: pr(q, "I_zero", "s_abar"), seed)
        s["median_I_zero"] = boot_neuron(lz, lambda q: float(np.median([r["I_zero"] for r in q])), seed)
        s["median_s_true"] = boot_neuron(rows, lambda q: float(np.median([r["s_true"] for r in q])), seed)
        s["median_proxy_overlap"] = boot_neuron(rows, lambda q: float(np.median([r["proxy_ov"] for r in q])), seed)
        out[f"seed{seed}"] = s
    out["abar_variant"] = {"median_s_abar_between_sides": float(np.median([r["s_abar"] for r in rows])),
                           "median_abar_proxy_overlap_with_true_set": float(np.median([r["abar_ov_true"] for r in rows]))}
    # 3. confound checks: within band, and the top-ranked shared drivers
    for band in ("low", "deep"):
        q = [r for r in lz if r["band"] == band]
        out[f"band_{band}"] = {"n": len(q), "r_Izero_sproxy": boot_neuron(q, lambda x: pr(x, "I_zero", "s_proxy"), 1),
                               "r_Izero_strue": round(pr(q, "I_zero", "s_true"), 4), "median_s_true": float(np.median([r["s_true"] for r in q])),
                               "median_I_zero": float(np.median([r["I_zero"] for r in q])), "fit_zero": [round(x, 4) for x in fit(q, "I_zero")]}
    out["r_Izero_top10_shared"] = round(pr(lz, "I_zero", "top10_shared"), 4)
    lay = np.array([r["layer"] for r in lz], float)
    I = np.array([r["I_zero"] for r in lz])
    sp = np.array([r["s_proxy"] for r in lz])
    res = lambda y: y - np.polyval(np.polyfit(lay, y, 1), lay)
    out["partial_r_Izero_sproxy_given_layer"] = round(float(np.corrcoef(res(I), res(sp))[0, 1]), 4)
    # 4. samples against the E3 bank
    sm = []
    for l in open(RUN / "samples/e4.jsonl"):
        x = json.loads(l)
        z = np.load(E3 / f"{x['pole']}.npz")
        rk = list(z["rank"])
        chk = []
        for q in x["A"]["contexts"]:
            i = rk.index(q["rank"])
            chk.append({"rank": q["rank"], "tok_equal": int(z["tok"][i]) == q["tok"], "doc_equal": int(z["doc"][i]) == q["doc"],
                        "marked": q["marked_token"], "e3_token": json.loads(str(z["token_json"][i])) if str(z["token_json"][i]).startswith('"') else str(z["token_json"][i]),
                        "a_before": round(q["a_before"], 4), "e3_aP": round(float(z["aP"][i]), 4)})
        sm.append({"pole": x["pole"], "I": x["I"], "s_true": x["s_true"], "s_proxy": x["s_proxy"], "contexts": chk[:12],
                   "prompt_tail_first": x["A"]["contexts"][0]["prompt"][-160:]})
    out["samples"] = sm
    OUT.write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: v for k, v in out.items() if k != "samples"}, indent=1, default=float))


if __name__ == "__main__":
    main()
