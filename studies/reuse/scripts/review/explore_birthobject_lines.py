"""SPEC8's §6 statistics computed on SPEC5's 240 live cases (control data for the lines, 2026-11-02): E1 (Chen et al.'s break on log J/O*
against shuffled births), E2 (within-case dispersion of per-context jump times against contexts drawn from different cases; the pole's own
scale s_P stands in for the global scale, which the bank lacks before T_15), E4 (the modal checkpoint of the largest log-rate of J/O* per
log-step against shuffled pair labels). Seed 1; 2,000 draws. No rule reads these numbers on these cases; SPEC8 reads them on a third set.

    python3 studies/reuse/scripts/review/explore_birthobject_lines.py --verdict studies/reuse/results/dating/amend5b/verdict_dating.json \
        --run studies/reuse/results/dating/1 --scale-run studies/reuse/results/dating/2 --items studies/reuse/inputs/dating_items.json --out studies/reuse/results/dating
"""
import argparse
import collections
import json
import pathlib

import numpy as np

STEPS = [0, 1000, 2000, 3000, 5000, 8000, 12000, 20000, 35000, 60000, 100000, 180000, 320000, 560000, 1000000, 1413814]


def boot_share(rows, key, rng, nb=2000):
    by = collections.defaultdict(list)
    for r in rows:
        by[r["neuron"]].append(r)
    ks = sorted(by)
    vals = [np.mean([r[key] for i in rng.choice(len(ks), len(ks)) for r in by[ks[i]]]) for _ in range(nb)]
    return {"value": float(np.mean([r[key] for r in rows])), "lo": float(np.percentile(vals, 2.5)), "hi": float(np.percentile(vals, 97.5)), "n": len(rows)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verdict", required=True); ap.add_argument("--run", required=True); ap.add_argument("--scale-run", required=True)
    ap.add_argument("--items", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    V = json.load(open(a.verdict)); cases = [c for c in V["cases"] if c["live"]]
    rng = np.random.default_rng(1)
    logtok = np.log(np.array(STEPS[1:], float))  # T_0 has no log-token; pairs from T_1 on
    out = {"rule": "none: SPEC8 §6 statistics on SPEC5's cases, control data for the lines; seed 1"}
    # E1 and E4 from J/O*
    for c in cases:
        jo = {t: c["mean_J"][t] / c["mean_O"][t] for t in range(16) if c["valid"][t] and c["mean_O"][t] > 0 and c["mean_J"][t] > 0}
        f = {t: np.log(jo[t]) for t in jo}
        trip = [t for t in range(1, 15) if t - 1 in f and t in f and t + 1 in f]
        c["t_break"] = max(trip, key=lambda t: (f[t + 1] - f[t]) - (f[t] - f[t - 1])) if trip else None
        pairs = [t for t in range(1, 15) if t in f and t + 1 in f]
        rates = {t: (f[t + 1] - f[t]) / (logtok[t] - logtok[t - 1]) for t in pairs}
        c["t_rate"] = max(rates, key=rates.get) if rates else None
        c["pairs"] = pairs
    for tag in ("primary", "fresh", "both"):
        rs = [c for c in cases if (tag == "both" or c["set"] == tag) and c["t_break"] is not None]
        for r in rs:
            r["e1"] = abs(r["t_break"] - r["birth"]) <= 1
        obs = boot_share(rs, "e1", rng)
        tbs = np.array([r["birth"] for r in rs]); tbr = np.array([r["t_break"] for r in rs])
        null = [np.mean(np.abs(tbr - rng.permutation(tbs)) <= 1) for _ in range(2000)]
        # E4: modal checkpoint of the largest rate; null: random pair per case
        rr = [c for c in cases if (tag == "both" or c["set"] == tag) and c["t_rate"] is not None]
        mode = collections.Counter(r["t_rate"] for r in rr).most_common(1)[0]
        for r in rr:
            r["e4"] = r["t_rate"] == mode[0]
        obs4 = boot_share(rr, "e4", rng)
        null4 = []
        for _ in range(2000):
            picks = [r["pairs"][rng.integers(len(r["pairs"]))] for r in rr]
            null4.append(collections.Counter(picks).most_common(1)[0][1] / len(rr))
        out[tag] = {"E1_share_break_within1": obs, "E1_null_p95": float(np.percentile(null, 95)), "E1_null_median": float(np.median(null)),
                    "break_dist_minus_tb": dict(sorted(collections.Counter(r["t_break"] - r["birth"] for r in rs).items())),
                    "E4_mode_checkpoint": f"T_{mode[0]}", "E4_share_at_mode": obs4, "E4_null_p95_share_at_mode": float(np.percentile(null4, 95)),
                    "E4_rate_dist": dict(sorted(collections.Counter(f"T_{r['t_rate']}" for r in rr).items())), "n": len(rs)}
        print(f"{tag}: E1 share {obs['value']:.3f} [{obs['lo']:.3f}, {obs['hi']:.3f}] (n {obs['n']}), shuffled-dates null p95 {np.percentile(null, 95):.3f} (median {np.median(null):.3f}) | E4 mode T_{mode[0]} share {obs4['value']:.3f} [{obs4['lo']:.3f}, {obs4['hi']:.3f}], null p95 {np.percentile(null4, 95):.3f}")
    # E2 from per-context trajectories, s_P as the scale
    R1, R2 = pathlib.Path(a.run), pathlib.Path(a.scale_run)
    it = json.load(open(a.items)); bycase = {c["job"]: c for c in it["cases"]}
    def silu(g): return g / (1.0 + np.exp(-g))
    scale = {}
    for c in cases:
        p = c["pole"]
        if p in scale: continue
        sign = 1.0 if p.endswith("+") else -1.0
        scale[p] = {t: float(np.median(sign * silu(np.load(R2 / f"t{t:02d}" / "scale" / f"{p}.npz")["gP"].astype(np.float64)) * np.load(R2 / f"t{t:02d}" / "scale" / f"{p}.npz")["uP"].astype(np.float64))) for t in range(16)}
    rows = []
    for c in cases:
        key = f"{c['pole']}__c{bycase[c['job']]['c']}"; sP = scale[c["pole"]]; eps = 0.01 * sP[15]
        aJ, aO = [], []
        for t in range(16):
            z = np.load(R1 / f"t{t:02d}" / "dating" / f"{key}.npz"); side = z["side"].astype(str); aJ.append(z["aP"][side == "J"]); aO.append(z["aP"][side == "O"])
        aJ, aO = np.array(aJ), np.array(aO)  # [16, n]
        def jump_times(A):
            out_ = []
            for j in range(A.shape[1]):
                cx = {t: A[t, j] / sP[t] for t in range(16) if sP[t] > eps and A[t, j] > 0}
                pr = [t for t in range(15) if t in cx and t + 1 in cx]
                if pr:
                    out_.append(max(pr, key=lambda t: np.log(cx[t + 1]) - np.log(cx[t])))
            return out_
        jumps, jumpsO = jump_times(aJ), jump_times(aO)
        def conc_of(js):
            js = np.array(js); med = np.median(js); return float(np.mean(np.abs(js - med) <= 1))
        if len(jumps) >= 6 and len(jumpsO) >= 6:
            mix = [jumps[i] for i in rng.choice(len(jumps), 3, replace=False)] + [jumpsO[i] for i in rng.choice(len(jumpsO), 3, replace=False)]
            rows.append({"job": c["job"], "set": c["set"], "neuron": c["neuron"], "tercile": c["tercile"], "jumps": jumps, "jumpsO": jumpsO,
                         "mad": float(np.median(np.abs(np.array(jumps) - np.median(jumps)))),
                         "conc": conc_of(jumps), "concO": conc_of(jumpsO), "concMix": conc_of(mix),
                         "tJ": float(np.median(jumps)), "tO": float(np.median(jumpsO))})
    for tag in ("primary", "fresh", "both"):
        rs = [r for r in rows if tag == "both" or r["set"] == tag]
        obs = float(np.median([r["mad"] for r in rs]))
        null = []
        for _ in range(2000):
            mads = []
            for r in rs:
                pool = [x for x in rs if x["tercile"] == r["tercile"] and x["job"] != r["job"]]
                picks = [pool[i]["jumps"][rng.integers(len(pool[i]["jumps"]))] for i in rng.choice(len(pool), 6, replace=False)]
                mads.append(np.median(np.abs(np.array(picks) - np.median(picks))))
            null.append(np.median(mads))
        out[tag]["E2_median_within_case_MAD"] = obs; out[tag]["E2_n_cases"] = len(rs)
        out[tag]["E2_null_p5"] = float(np.percentile(null, 5)); out[tag]["E2_null_median"] = float(np.median(null))
        # concentration: the share of a case's contexts whose jump time is within one grid step of the case's median jump time
        conc = boot_share(rs, "conc", rng)
        nullc = []
        for _ in range(2000):
            cs = []
            for r in rs:
                pool = [x for x in rs if x["tercile"] == r["tercile"] and x["job"] != r["job"]]
                picks = np.array([pool[i]["jumps"][rng.integers(len(pool[i]["jumps"]))] for i in rng.choice(len(pool), 6, replace=False)])
                cs.append(np.mean(np.abs(picks - np.median(picks)) <= 1))
            nullc.append(np.mean(cs))
        out[tag]["E2_concentration"] = conc; out[tag]["E2_concentration_null_p95"] = float(np.percentile(nullc, 95)); out[tag]["E2_concentration_null_median"] = float(np.median(nullc))
        concO = boot_share(rs, "concO", rng); concM = boot_share(rs, "concMix", rng)
        out[tag]["E2_concentration_old_cluster_same_pole"] = concO; out[tag]["E2_concentration_mixed_clusters_same_pole"] = concM
        out[tag]["median_jump_time_J_minus_tb"] = float(np.median([r["tJ"] - 0 for r in rs]))
        out[tag]["jump_time_J_minus_tb_dist"] = dict(sorted(collections.Counter(int(round(r["tJ"])) - next(c["birth"] for c in cases if c["job"] == r["job"]) for r in rs).items()))
        out[tag]["jump_time_O_minus_tb_dist"] = dict(sorted(collections.Counter(int(round(r["tO"])) - next(c["birth"] for c in cases if c["job"] == r["job"]) for r in rs).items()))
        print(f"   same-pole controls: old cluster's contexts {concO['value']:.3f} [{concO['lo']:.3f}, {concO['hi']:.3f}]; mixed 3 J + 3 O* {concM['value']:.3f} [{concM['lo']:.3f}, {concM['hi']:.3f}] | J's median jump time minus t_b: {out[tag]['jump_time_J_minus_tb_dist']} | O*'s: {out[tag]['jump_time_O_minus_tb_dist']}")
        print(f"{tag}: E2 within-case MAD of context jump times {obs:.2f} grid steps (n {len(rs)}); null (contexts from 6 different cases) p5 {np.percentile(null, 5):.2f}, median {np.median(null):.2f} | concentration (share of contexts within one step of the case's median jump time) {conc['value']:.3f} [{conc['lo']:.3f}, {conc['hi']:.3f}], null p95 {np.percentile(nullc, 95):.3f} (median {np.median(nullc):.3f})")
    json.dump(out, open(pathlib.Path(a.out) / "explore_birthobject_lines.json", "w"), indent=1)
    print("EXPLORE_BIRTHOBJECT_LINES_OK")


if __name__ == "__main__":
    main()
