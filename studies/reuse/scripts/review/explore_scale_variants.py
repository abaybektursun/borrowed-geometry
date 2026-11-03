"""Exploratory, after the Opus read and the process check of SPEC5 (2026-11-02): the readings of D1, D2 and D3 under variants of the scale and
of the b_act definition, banked so that every number the write-up cites resolves to a file. No rule attaches. Seed 1, 2,000 draws over neurons.

    python3 studies/reuse/scripts/review/explore_scale_variants.py --run studies/reuse/results/dating/1 --scale-run studies/reuse/results/dating/2 \
        --items studies/reuse/inputs/dating_items.json --live studies/reuse/results/birth/verdict_birth.json --out studies/reuse/results/dating

Variants: (a) the pre-registered scale, the median of the pole's 50 scale contexts at each load; (b) the mean of the same 50; (c) the median of the
scale contexts outside J and O*. Under each: D1, D2 (J and O* ratios), D3. Under (a) also: D3 with b_act defined by half the T_15 value (SPEC5 §1's
wording) instead of half the maximum (§2's); D1-like and D3-like shares restricted to checkpoints from T_5 and from T_9; the b_act ceiling counts
(argmax of r_J more than one step before t_b; argmax in T_0..T_4; b_act at T_0; b_act equal to the first valid checkpoint); the T_1 and T_2
spread of r_J (valid count, interquartile range, share in [0.5, 2]); the two-step O* ratio away from the birth. Also §9.4's five-case curve
print (the first five live primary cases by job name) for the record.
"""
import argparse
import collections
import json
import pathlib

import numpy as np

NB, SEED = 2000, 1


def silu(g):
    return g / (1.0 + np.exp(-g))


def boot(rows, stat):
    by = collections.defaultdict(list)
    for r in rows:
        by[r["neuron"]].append(r)
    ks = sorted(by)
    rng = np.random.default_rng(SEED)
    vals = np.array([stat([r for i in rng.choice(len(ks), len(ks)) for r in by[ks[i]]]) for _ in range(NB)], float)
    vals = vals[np.isfinite(vals)]
    return {"value": float(stat(rows)), "lo": float(np.percentile(vals, 2.5)), "hi": float(np.percentile(vals, 97.5)), "n": len(rows)}


def fmt(b):
    return f"{b['value']:.3f} [{b['lo']:.3f}, {b['hi']:.3f}] (n {b['n']})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--scale-run", required=True); ap.add_argument("--items", required=True)
    ap.add_argument("--live", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    R1, R2, out = pathlib.Path(a.run), pathlib.Path(a.scale_run), pathlib.Path(a.out)
    it = json.load(open(a.items)); v4 = json.load(open(a.live))
    live = {c["job"] for k in ("primary_birth", "fresh_birth") for c in v4["cases"][k] if not c["cancelled"]}
    ts = list(range(16))
    scales = {}
    for c in it["cases"]:
        p = c["pole"]
        if p in scales:
            continue
        sign = 1.0 if p.endswith("+") else -1.0
        med, mean, outside = {}, {}, {}
        jo_tok = set(int(x) for x in c["J_tok"]) | set(int(x) for x in c["O_tok"])
        for t in ts:
            z = np.load(R2 / f"t{t:02d}" / "scale" / f"{p}.npz")
            aP = sign * silu(z["gP"].astype(np.float64)) * z["uP"].astype(np.float64)
            assert np.abs(aP - z["aP"]).max() < 1e-9
            med[t], mean[t] = float(np.median(aP)), float(np.mean(aP))
            mask = np.array([int(x) not in jo_tok for x in z["tok"]])
            outside[t] = float(np.median(aP[mask])) if mask.sum() >= 5 else float("nan")
        scales[p] = {"median": med, "mean": mean, "outside": outside}
    rows = []
    for c in it["cases"]:
        if c["job"] not in live:
            continue
        key = f"{c['pole']}__c{c['c']}"; mJ, mO = {}, {}
        for t in ts:
            z = np.load(R1 / f"t{t:02d}" / "dating" / f"{key}.npz"); side = z["side"].astype(str)
            mJ[t], mO[t] = float(z["aP"][side == "J"].mean()), float(z["aP"][side == "O"].mean())
        rows.append({"job": c["job"], "pole": c["pole"], "neuron": c["pole"][:-1], "set": c["set"], "b": c["birth"], "mJ": mJ, "mO": mO})

    def derive(r, sP, t_from=0, bact_final=False):
        eps = 0.01 * sP[15]
        valid = {t: (t >= t_from) and np.isfinite(sP[t]) and sP[t] > eps for t in ts}
        rJ = {t: r["mJ"][t] / sP[t] for t in ts if valid[t]}; rO = {t: r["mO"][t] / sP[t] for t in ts if valid[t]}
        pairs = [(t, t + 1) for t in ts[:-1] if valid[t] and valid[t + 1]]
        dbl = [(t, u) for t, u in pairs if rJ[t] > 0 and rJ[u] >= 2 * rJ[t] and rJ[u] >= 0.1]
        ref = rJ[15] if bact_final else max(rJ.values())
        cand = [t for t in sorted(rJ) if rJ[t] >= 0.5 * ref]
        b_act = min(cand) if cand else None
        b, p2 = r["b"], r["b"] - 2
        d2J = rJ[b] / rJ[p2] if (b in rJ and p2 in rJ) else float("nan")
        d2O = rO[b] / rO[p2] if (b in rO and p2 in rO) else float("nan")
        argmax = max(rJ, key=rJ.get)
        return {"valid": valid, "rJ": rJ, "rO": rO, "dbl": dbl, "b_act": b_act, "d2J": d2J, "d2O": d2O, "argmax": argmax,
                "within1": (b_act is not None and abs(b_act - b) <= 1), "first_valid": min(t for t in ts if valid[t])}

    res = {"rule": "none: exploratory, after the read; seed 1", "variants": {}}
    lines = []
    for which in ("median", "mean", "outside"):
        res["variants"][which] = {}
        for tag in ("primary", "fresh"):
            rs = [r for r in rows if r["set"] == tag]
            D = {r["job"]: derive(r, scales[r["pole"]][which]) for r in rs}
            for r in rs:
                r["_d"] = D[r["job"]]
            d1 = boot(rs, lambda xs: float(np.mean([bool(x["_d"]["dbl"]) for x in xs])))
            d2J = boot([x for x in rs if np.isfinite(x["_d"]["d2J"])], lambda xs: float(np.median([x["_d"]["d2J"] for x in xs])))
            d2O = boot([x for x in rs if np.isfinite(x["_d"]["d2O"])], lambda xs: float(np.median([x["_d"]["d2O"] for x in xs])))
            d3 = boot(rs, lambda xs: float(np.mean([x["_d"]["within1"] for x in xs])))
            curve = {t: round(float(np.median([x["_d"]["rJ"][t] for x in rs if t in x["_d"]["rJ"]])), 3) for t in ts if any(t in x["_d"]["rJ"] for x in rs)}
            res["variants"][which][tag] = {"D1": d1, "D2_J": d2J, "D2_O": d2O, "D3": d3, "rJ_median_by_t": curve}
            lines.append(f"[{which} scale] {tag}: D1 {fmt(d1)} | D2 J {fmt(d2J)} O {fmt(d2O)} | D3 {fmt(d3)}")
            lines.append(f"   r_J median by t: {curve}")
            if which == "median":
                extra = {}
                # D3 with b_act by half the T_15 value (SPEC5 §1 wording)
                Df = {r["job"]: derive(r, scales[r["pole"]]["median"], bact_final=True) for r in rs}
                extra["D3_half_final_value"] = boot(rs, lambda xs: float(np.mean([Df[x["job"]]["within1"] for x in xs])))
                extra["D3_half_final_value_b_act_dist"] = dict(sorted(collections.Counter(Df[r["job"]]["b_act"] for r in rs).items()))
                for t0 in (5, 9):
                    Dt = {r["job"]: derive(r, scales[r["pole"]]["median"], t_from=t0) for r in rs}
                    extra[f"D1_like_from_T{t0}"] = boot(rs, lambda xs: float(np.mean([bool(Dt[x["job"]]["dbl"]) for x in xs])))
                    extra[f"D3_like_from_T{t0}"] = boot(rs, lambda xs: float(np.mean([Dt[x["job"]]["within1"] for x in xs])))
                extra["argmax_before_tb_minus_1"] = sum(D[r["job"]]["argmax"] < r["b"] - 1 for r in rs)
                extra["argmax_in_T0_T4"] = sum(D[r["job"]]["argmax"] <= 4 for r in rs)
                extra["b_act_at_T0"] = sum(D[r["job"]]["b_act"] == 0 for r in rs)
                extra["b_act_is_first_valid"] = sum(D[r["job"]]["b_act"] == D[r["job"]]["first_valid"] for r in rs)
                extra["b_act_dist"] = dict(sorted(collections.Counter(D[r["job"]]["b_act"] for r in rs).items()))
                extra["tb_dist"] = dict(sorted(collections.Counter(r["b"] for r in rs).items()))
                for t in (1, 2):
                    vals = [D[r["job"]]["rJ"][t] for r in rs if t in D[r["job"]]["rJ"]]
                    extra[f"rJ_T{t}"] = {"n_valid": len(vals), "q25": float(np.percentile(vals, 25)), "q75": float(np.percentile(vals, 75)),
                                         "share_in_0.5_2": float(np.mean([(0.5 <= x <= 2) for x in vals])), "max": float(max(vals))}
                away = [D[r["job"]]["rO"][t + 2] / D[r["job"]]["rO"][t] for r in rs for t in ts[:-2]
                        if t in D[r["job"]]["rO"] and t + 2 in D[r["job"]]["rO"] and t + 2 != r["b"] and D[r["job"]]["rO"][t] > 0]
                extra["O_two_step_ratio_away_from_birth_median"] = float(np.median(away))
                extra["n_rJ_tb_minus_2_nonpositive"] = sum(1 for r in rs if (r["b"] - 2) in D[r["job"]]["rJ"] and D[r["job"]]["rJ"][r["b"] - 2] <= 0)
                extra["scale_over_own_peak_median_by_t"] = {t: round(float(np.median([scales[r["pole"]]["median"][t] / max(scales[r["pole"]]["median"].values()) for r in rs])), 4) for t in ts}
                res["variants"]["median"][tag].update(extra)
                lines.append(f"   D3 with b_act by half the T_15 value: {fmt(extra['D3_half_final_value'])}; b_act dist {extra['D3_half_final_value_b_act_dist']}")
                lines.append(f"   from T_5: D1-like {fmt(extra['D1_like_from_T5'])}, D3-like {fmt(extra['D3_like_from_T5'])}; from T_9: D1-like {fmt(extra['D1_like_from_T9'])}, D3-like {fmt(extra['D3_like_from_T9'])}")
                lines.append(f"   argmax before t_b-1 {extra['argmax_before_tb_minus_1']}, argmax in T_0..T_4 {extra['argmax_in_T0_T4']}, b_act at T_0 {extra['b_act_at_T0']}, b_act = first valid {extra['b_act_is_first_valid']}, r_J(t_b-2) <= 0: {extra['n_rJ_tb_minus_2_nonpositive']}")
                lines.append(f"   r_J at T_1 {extra['rJ_T1']}; at T_2 {extra['rJ_T2']}; O* two-step ratio away from the birth {extra['O_two_step_ratio_away_from_birth_median']:.3f}")
                lines.append(f"   scale over own peak, median by t: {extra['scale_over_own_peak_median_by_t']}")
    # §9.4 five-case curve print, pre-registered scale
    five = sorted([r for r in rows if r["set"] == "primary"], key=lambda r: r["job"])[:5]
    res["five_case_curves"] = {}
    lines.append("five-case curve check (first five live primary jobs by name; r_J and r_O under the pre-registered scale, NaN where invalid):")
    for r in five:
        D = derive(r, scales[r["pole"]]["median"])
        cj = [round(D["rJ"][t], 2) if t in D["rJ"] else None for t in ts]; co = [round(D["rO"][t], 2) if t in D["rO"] else None for t in ts]
        res["five_case_curves"][r["job"]] = {"t_b": r["b"], "r_J": cj, "r_O": co, "s_P": [round(scales[r["pole"]]["median"][t], 3) for t in ts]}
        lines.append(f"   {r['job']} t_b T_{r['b']}: r_J {cj}; r_O {co}")
    txt = "\n".join(lines)
    print(txt)
    (out / "explore_scale_variants.txt").write_text(txt + "\n")
    json.dump(res, open(out / "explore_scale_variants.json", "w"), indent=1, default=lambda x: None if x is None else str(x))
    print("EXPLORE_SCALE_VARIANTS_OK")


if __name__ == "__main__":
    main()
