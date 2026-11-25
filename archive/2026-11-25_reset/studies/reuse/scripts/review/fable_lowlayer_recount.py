"""Coordinator's independent recount for SPEC12 LOWLAYER (seed 1 against the verdict's seed 0), from the capture bank, the items and
SPEC8's global scale alone; no study code imported.

    python studies/reuse/scripts/review/fable_lowlayer_recount.py --run studies/reuse/results/lowlayer/1 --items studies/reuse/inputs/lowlayer_items.json \
        [--verdict studies/reuse/results/lowlayer/verdict_lowlayer.json] [--seed 1]

Per case and load: mean a_P over J and over O* (the capped sides, from lowlayer/<pole>.npz aP by rank), s_P from the items; a (case, t) is
valid when s_P(t) > 0.01 s_P(T_15) (SPEC5's rule); f(t) = log(mean_J / mean_O) on valid t with both means positive. E1: the break of f
(the largest second difference over consecutive valid triples), the share within one step of t_b, bootstrap over neurons, the
within-set shuffled-dates null's 95th percentile. Gain: exp(f(t_b) - f(t_b - 2) minus the median of the case's other two-step
differences), cases without f at t_b - 2 or at t_b, or with no other difference, excluded and counted; median with a bootstrap over
neurons. E2 seed-free: c_x(t) = a_P(x, t) / g_l(t) with g_l from SPEC8's background.json (abar_abs_median_by_layer[L]); a
context's jump = the valid adjacent pair with the largest log increase (both c > 0); J's concentration = the share of J's contexts
within one step of J's median jump; the mixed set 3 J + 3 O* averaged over 2,000 draws; the paired difference, mean with a bootstrap
over neurons. Calendar-matched percentile: the case's f(t_b) - f(t_b - 2) ranked among the same pair's differences of other cases
whose birth is at least 3 steps away. Prints every number beside the verdict's where given.
"""
import argparse
import json
import pathlib

import numpy as np

TS = list(range(16))


def boot(vals, neurons, seed, n_boot=2000, stat=np.mean):
    rng = np.random.default_rng(seed); vals = np.asarray(vals, float); neurons = np.asarray(neurons)
    groups = {n: np.where(neurons == n)[0] for n in np.unique(neurons)}; keys = list(groups)
    out = []
    for _ in range(n_boot):
        pick = rng.choice(len(keys), len(keys), replace=True)
        idx = np.concatenate([groups[keys[i]] for i in pick]); out.append(stat(vals[idx]))
    return float(stat(vals)), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--items", required=True); ap.add_argument("--verdict"); ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args(); run = pathlib.Path(a.run); seed = a.seed
    items = json.load(open(a.items)); cases = items["cases"]
    V = json.load(open(a.verdict)) if a.verdict else None
    bo = pathlib.Path("studies/reuse/results/birthobject/1")
    g = {t: json.load(open(bo / f"t{t:02d}/scale_stage/background.json"))["abar_abs_median_by_layer"] for t in TS}
    for t in TS:
        assert json.load(open(bo / f"t{t:02d}/scale_stage/background.json"))["t_index"] == t
    npz = {}
    def ap_of(pole, t):
        k = (pole, t)
        if k not in npz:
            z = np.load(run / f"t{t:02d}/lowlayer/{pole}.npz"); npz[k] = (z["aP"].astype(float), z["tok"])
        return npz[k]
    rows = []
    for c in cases:
        pole, L, tb = c["pole"], c["layer"], c["birth"]; J, O = c["J_ranks"], c["O_ranks"]
        s15 = c["s_P"]["T_15"]; assert s15 > 0, c["job"]
        f, aJ, aO, valid = {}, {}, {}, {}
        for t in TS:
            ap_, tok = ap_of(pole, t); assert tok[J[0]] == c["J_tok"][0] and tok[O[0]] == c["O_tok"][0], c["job"]
            mJ, mO = float(ap_[J].mean()), float(ap_[O].mean()); aJ[t], aO[t] = ap_[J], ap_[O]
            valid[t] = c["s_P"][f"T_{t}"] > 0.01 * s15          # SPEC5's validity, which c_x(t) uses
            if valid[t] and mO > 0 and mJ > 0:                   # J/O* needs both means positive
                f[t] = np.log(mJ / mO)
        # break: largest second difference over consecutive triples present in f
        best, tbr = -np.inf, None
        for t in TS[1:-1]:
            if t - 1 in f and t in f and t + 1 in f:
                d2 = (f[t + 1] - f[t]) - (f[t] - f[t - 1])
                if d2 > best:
                    best, tbr = d2, t
        # gain on logs with the sign rule
        gain, excl = None, None
        if tb - 2 < 0 or tb not in f and tb - 2 not in f:
            excl = "t_b or t_b-2 not entering"
        elif tb - 2 not in f or tb not in f:
            excl = "J/O*(t_b-2) <= 0 or f(t_b) missing"
        else:
            others = [f[t] - f[t - 2] for t in TS[2:] if t != tb and t in f and t - 2 in f]
            if not others:
                excl = "no other gain"
            else:
                gain = float(np.exp((f[tb] - f[tb - 2]) - np.median(others)))
        # E2: jumps under g_l
        def jump(x_series):
            c_ = [x_series[t] / g[t][L] for t in TS]
            best_, tj = -np.inf, None
            for t in TS[:-1]:
                if valid[t] and valid[t + 1] and c_[t] > 0 and c_[t + 1] > 0:
                    v = np.log(c_[t + 1]) - np.log(c_[t])
                    if v > best_:
                        best_, tj = v, t                          # labelled by the first checkpoint of the pair, as SPEC8's verdict
            return tj
        jJ = [jump({t: aJ[t][i] for t in TS}) for i in range(len(J))]; jO = [jump({t: aO[t][i] for t in TS}) for i in range(len(O))]
        jJ = [x for x in jJ if x is not None]; jO = [x for x in jO if x is not None]
        def conc(js):
            m = np.median(js); return float(np.mean([abs(x - m) <= 1 for x in js]))
        concJ = conc(jJ) if len(jJ) >= 6 else None
        mix = None
        if len(jJ) >= 6 and len(jO) >= 6:
            rng = np.random.default_rng(seed + 1000 + len(rows)); vals = []
            for _ in range(2000):
                s = list(rng.choice(jJ, 3, replace=False)) + list(rng.choice(jO, 3, replace=False)); vals.append(conc(s))
            mix = float(np.mean(vals))
        lockJ = float(np.mean([abs(x - tb) <= 1 for x in jJ])) if jJ else None; lockO = float(np.mean([abs(x - tb) <= 1 for x in jO])) if jO else None
        rows.append(dict(job=c["job"], neuron=c["pole"][:-1], tb=tb, tbr=tbr, gain=gain, excl=excl, concJ=concJ, mix=mix, lockJ=lockJ, lockO=lockO, f=f))
    live = [r for r in rows if r["tbr"] is not None]
    n = len(rows); neurons = [r["neuron"] for r in rows]
    # E1
    within = [abs(r["tbr"] - r["tb"]) <= 1 for r in rows]; e1 = boot(within, neurons, seed)
    rng = np.random.default_rng(seed); tbs = np.array([r["tb"] for r in rows]); tbrs = np.array([r["tbr"] for r in rows]); null = []
    for _ in range(2000):
        p = rng.permutation(n); null.append(np.mean(np.abs(tbrs - tbs[p]) <= 1))
    p95 = float(np.percentile(null, 95))
    print(f"cases {n}; E1 {e1[0]:.3f} [{e1[1]:.3f}, {e1[2]:.3f}] ({sum(within)} within one step); within-set null p95 {p95:.3f} -> {'holds' if e1[1] > p95 else 'refuted' if e1[2] <= p95 else 'not separated'}")
    gr = [r for r in rows if r["gain"] is not None]; gb = boot([r["gain"] for r in gr], [r["neuron"] for r in gr], seed, stat=np.median)
    ex = {}
    for r in rows:
        if r["excl"]: ex[r["excl"]] = ex.get(r["excl"], 0) + 1
    print(f"gain {gb[0]:.3f} [{gb[1]:.3f}, {gb[2]:.3f}] on {len(gr)} cases; excluded {ex} -> {'holds' if gb[1] > 1 else 'refuted' if gb[2] < 1 else 'not separated'}")
    er = [r for r in rows if r["concJ"] is not None and r["mix"] is not None]; eb = boot([r["concJ"] - r["mix"] for r in er], [r["neuron"] for r in er], seed)
    cj = boot([r["concJ"] for r in er], [r["neuron"] for r in er], seed); cm = boot([r["mix"] for r in er], [r["neuron"] for r in er], seed)
    print(f"E2 seed-free {eb[0]:.3f} [{eb[1]:.3f}, {eb[2]:.3f}] on {len(er)} cases; J {cj[0]:.3f} [{cj[1]:.3f}, {cj[2]:.3f}], mixed {cm[0]:.3f} [{cm[1]:.3f}, {cm[2]:.3f}] -> {'H_context-event not refuted' if eb[1] > 0 else 'refuted'}")
    lr = [r for r in rows if r["lockJ"] is not None and r["lockO"] is not None]; lb = boot([r["lockJ"] - r["lockO"] for r in lr], [r["neuron"] for r in lr], seed)
    print(f"per-context locking J minus O* {lb[0]:.3f} [{lb[1]:.3f}, {lb[2]:.3f}] on {len(lr)} cases")
    # calendar-matched percentile
    pct = []
    for r in rows:
        tb = r["tb"]
        if tb - 2 < 0 or tb not in r["f"] or tb - 2 not in r["f"]:
            continue
        own = r["f"][tb] - r["f"][tb - 2]
        others = [q["f"][tb] - q["f"][tb - 2] for q in rows if q is not r and abs(q["tb"] - tb) >= 3 and tb in q["f"] and tb - 2 in q["f"]]
        if len(others) >= 5:
            pct.append((float(np.mean([o < own for o in others])), r["neuron"]))
    cb = boot([p for p, _ in pct], [nn for _, nn in pct], seed)
    print(f"calendar-matched percentile {cb[0]:.3f} [{cb[1]:.3f}, {cb[2]:.3f}] on {len(pct)} cases (0.5 under no locking)")
    if V:
        R = V["rules"]; rep = V["reported"]
        print(f"verdict (seed 0): E1 {R['E1']['value']:.3f} [{R['E1']['lo']:.3f}, {R['E1']['hi']:.3f}] p95 {R['E1']['null_p95']:.3f}; gain {R['gain']['value']:.3f} [{R['gain']['lo']:.3f}, {R['gain']['hi']:.3f}] n {R['gain']['n_rows']}; "
              f"E2 {R['E2']['value']:.3f} [{R['E2']['lo']:.3f}, {R['E2']['hi']:.3f}]; locking {rep['per_context_locking']['J_minus_O']['value']:.3f}; calendar {json.dumps(rep['calendar_percentile'])[:120]}")
    print("RECOUNT_LOWLAYER_OK")


if __name__ == "__main__":
    main()
