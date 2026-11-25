"""Different-model reader's recount for SPEC12 LOWLAYER (seed 2). No study code imported; the bank, the items, the poles file,
SPEC8's background.json and SPEC5's bank only.

    .venv/bin/python -I studies/reuse/results/lowlayer/read/recount_reader.py   (run from the worktree root)

Writes studies/reuse/results/lowlayer/read/recount_reader.json.
Definitions as SPEC12 §2/§6 with the amendments before freeze 12b:
  aP(x, t) = sign * silu(gP) * uP in float64 from the npz (checked against the banked aP); s_P(t) = median aP over the 50 positions;
  valid(t): s_P(t) > 0.01 s_P(T_15); live: valid(t_b) and mean aP over O* at t_b > 0.
  f(t) = log(mJ/mO) on valid t with mJ > 0 and mO > 0 (entering). Break: argmax over t with t-1, t, t+1 entering of the second difference.
  E1: share |break - t_b| <= 1; null: t_b permuted among cases with a break, 2,000 permutations, 95th percentile.
  Gain: on t valid with mO > 0, j = mJ/mO; excluded if t_b or t_b-2 not there, or j(t_b-2) <= 0, or j(t_b) <= 0; else
        exp(log j(t_b)/j(t_b-2) - median of the other two-step log gains with both ends positive).
  E2: per-context c_x(t) = aP/g_L(t) on valid t with aP > 0; jump = first t of the adjacent pair with the largest log increase;
      concentration = share within 1 of the median jump; mixed = 3 J + 3 O* averaged over 2,000 draws; cases with >= 6 jumps a side.
  Locking: share of J jumps within 1 of t_b minus O*'s.  Calendar: verdict form (ratio change j(t_b) - j(t_b-2)) and log form.
  E3: median of (mJ/g)(t_b)/(mJ/g)(t_b-2), and the same for O*, live cases valid at t_b and t_b-2.
  E4: argmax over adjacent entering pairs of (f(t+1)-f(t))/(log step(t+1) - log step(t)), t >= 1; modal share; null: a uniform pair per case.
Bootstrap: neurons resampled with replacement, 2,000 draws, default_rng(2) per statistic, 2.5/97.5 percentiles.
"""
import collections
import json
import pathlib

import numpy as np

ROOT = pathlib.Path.cwd()
R = ROOT / "studies/reuse/results"
RUN = R / "lowlayer/1"
OUT = R / "lowlayer/read/recount_reader.json"
TS = list(range(16))
SEED, NB = 2, 2000
STEPS = [0, 1000, 2000, 3000, 5000, 8000, 12000, 20000, 35000, 60000, 100000, 180000, 320000, 560000, 1000000, 1413814]


def silu(x):
    return x / (1.0 + np.exp(-x))


def boot(rows, key, stat=np.mean):
    vals = [r[key] for r in rows]
    by = collections.defaultdict(list)
    for r in rows:
        by[r["neuron"]].append(r[key])
    ks = sorted(by)
    rng = np.random.default_rng(SEED)
    d = np.array([stat([x for i in rng.integers(0, len(ks), len(ks)) for x in by[ks[i]]]) for _ in range(NB)])
    assert np.all(np.isfinite(d)), key
    return {"value": float(stat(vals)), "lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5)), "n": len(rows), "n_neurons": len(ks)}


def G():
    g = []
    for t in TS:
        b = json.loads((R / f"birthobject/1/t{t:02d}/scale_stage/background.json").read_text())
        assert b["t_index"] == t
        g.append(b["abar_abs_median_by_layer"])
    return np.array(g)


def jumps(A, g, valid, extra_valid=None):
    out = []
    for j in range(A.shape[1]):
        ok = [t for t in TS if valid[t] and A[t, j] > 0 and (extra_valid is None or extra_valid[t])]
        best, tj = -np.inf, None
        for t in ok:
            if t + 1 in ok:
                v = np.log(A[t + 1, j] / g[t + 1]) - np.log(A[t, j] / g[t])
                if v > best:
                    best, tj = v, t
        if tj is not None:
            out.append(tj)
    return out


def conc(js):
    js = np.asarray(js, float)
    return float(np.mean(np.abs(js - np.median(js)) <= 1))


def per_case(c, rng_mix, extra_o_pos=False):
    """c: dict with job, neuron, birth, layer, AJ [16, nJ], AO [16, nO], valid [16], g [16] or None."""
    mJ, mO, valid, b = c["AJ"].mean(1), c["AO"].mean(1), c["valid"], c["birth"]
    f = {t: float(np.log(mJ[t] / mO[t])) for t in TS if valid[t] and mJ[t] > 0 and mO[t] > 0}
    trip = [t for t in sorted(f) if t - 1 in f and t + 1 in f]
    brk = max(trip, key=lambda t: (f[t + 1] - f[t]) - (f[t] - f[t - 1])) if trip else None
    j = {t: mJ[t] / mO[t] for t in TS if valid[t] and mO[t] > 0}
    row = {"job": c["job"], "neuron": c["neuron"], "birth": b, "layer": c["layer"], "break": brk, "f": f, "j": j}
    if b not in j or b - 2 not in j:
        row["gain_excl"] = "t_b or t_b-2 not entering"
    elif j[b - 2] <= 0:
        row["gain_excl"] = "J/O*(t_b-2) <= 0"
    elif j[b] <= 0:
        row["gain_excl"] = "J/O*(t_b) <= 0"
    else:
        oth = [np.log(j[t + 2] / j[t]) for t in range(14) if t in j and t + 2 in j and t + 2 != b and j[t] > 0 and j[t + 2] > 0]
        if not oth:
            row["gain_excl"] = "no other"
        else:
            row["gain"] = float(np.exp(np.log(j[b] / j[b - 2]) - np.median(oth)))
    if c["g"] is not None:
        ev = (mO > 0) if extra_o_pos else None
        jJ, jO = jumps(c["AJ"], c["g"], valid, ev), jumps(c["AO"], c["g"], valid, ev)
        row["nJj"], row["nOj"] = len(jJ), len(jO)
        if len(jJ) >= 6 and len(jO) >= 6:
            mix = [conc([jJ[x] for x in rng_mix.choice(len(jJ), 3, replace=False)] + [jO[x] for x in rng_mix.choice(len(jO), 3, replace=False)])
                   for _ in range(2000)]
            row.update(concJ=conc(jJ), concMix=float(np.mean(mix)), diff=conc(jJ) - float(np.mean(mix)),
                       pJ=float(np.mean(np.abs(np.array(jJ) - b) <= 1)), pO=float(np.mean(np.abs(np.array(jO) - b) <= 1)))
            row["lock"] = row["pJ"] - row["pO"]
            row["jJ"], row["jO"] = jJ, jO
        if valid[b] and valid[b - 2]:
            g = c["g"]
            row["d2J"] = float((mJ[b] / g[b]) / (mJ[b - 2] / g[b - 2]))
            row["d2O"] = float((mO[b] / g[b]) / (mO[b - 2] / g[b - 2]))
    logx = {t: np.log(STEPS[t]) for t in TS if STEPS[t] > 0}
    rates = {t: (f[t + 1] - f[t]) / (logx[t + 1] - logx[t]) for t in sorted(f) if t + 1 in f and t in logx}
    if rates:
        row["t_rate"], row["pairs"] = max(rates, key=rates.get), sorted(rates)
    return row


def e1(rows, births=None, seed=SEED):
    rs = [dict(r, w=abs(r["break"] - (births or {}).get(r["job"], r["birth"])) <= 1) for r in rows if r["break"] is not None]
    b = boot(rs, "w")
    rng = np.random.default_rng(seed)
    tb, br = np.array([r["birth"] for r in rs]), np.array([r["break"] for r in rs])
    null = np.array([np.mean(np.abs(br - rng.permutation(tb)) <= 1) for _ in range(NB)])
    p95 = float(np.percentile(null, 95))
    reading = "holds" if b["lo"] > p95 else "refuted" if b["hi"] <= p95 else "not separated"
    return {**b, "n_within1": int(sum(r["w"] for r in rs)), "null_p95": p95, "null_median": float(np.median(null)), "reading": reading,
            "break_minus_tb": dict(sorted(collections.Counter(int(r["break"] - r["birth"]) for r in rs).items()))}


def calendar(rows, form):
    out = []
    for r in rows:
        b, d = r["birth"], (r["j"] if form == "ratio" else r["f"])
        if not (b in d and b - 2 in d):
            continue
        own = d[b] - d[b - 2]
        oth = np.array([q[form_key(form)][b] - q[form_key(form)][b - 2] for q in rows if q is not r and abs(q["birth"] - b) >= 3
                        and b in q[form_key(form)] and b - 2 in q[form_key(form)]])
        if len(oth) >= 5:
            out.append({"neuron": r["neuron"], "pct": float(np.mean(oth < own) + 0.5 * np.mean(oth == own))})
    return boot(out, "pct")


def form_key(form):
    return "j" if form == "ratio" else "f"


def e4(rows):
    rs = [r for r in rows if "t_rate" in r]
    mode = collections.Counter(r["t_rate"] for r in rs).most_common(1)[0][0]
    b = boot([dict(r, m=r["t_rate"] == mode) for r in rs], "m")
    rng = np.random.default_rng(SEED)
    null = [collections.Counter([r["pairs"][rng.integers(len(r["pairs"]))] for r in rs]).most_common(1)[0][1] / len(rs) for _ in range(NB)]
    return {**b, "mode_pair_first": int(mode), "null_p95": float(np.percentile(null, 95))}


def summarize(rows):
    gr = [r for r in rows if "gain" in r]
    er = [r for r in rows if "diff" in r]
    e3 = [r for r in rows if "d2J" in r]
    return {"n": len(rows), "n_neurons": len({r["neuron"] for r in rows}), "E1": e1(rows),
            "gain": {**boot(gr, "gain", np.median), "excluded": dict(collections.Counter(r["gain_excl"] for r in rows if "gain_excl" in r))},
            "E2": {**boot(er, "diff"), "J": boot(er, "concJ"), "mixed": boot(er, "concMix")},
            "locking": {**boot(er, "lock"), "J": boot(er, "pJ"), "O": boot(er, "pO")},
            "calendar_ratio": calendar(rows, "ratio"), "calendar_log": calendar(rows, "log"),
            "E3": {"rJ": boot(e3, "d2J", np.median), "rO": boot(e3, "d2O", np.median)} if e3 else None, "E4": e4(rows)}


def lowlayer_cases(g):
    items = json.loads((ROOT / "studies/reuse/inputs/lowlayer_items.json").read_text())
    poles = {p["pole"]: p for p in json.loads((ROOT / "studies/reuse/inputs/lowlayer_poles.json").read_text())["poles"]}
    cache, tokcheck = {}, {"checked": 0, "mismatch": 0}
    for p in {c["pole"] for c in items["cases"]}:
        A = np.zeros((16, 50))
        for t in TS:
            z = np.load(RUN / f"t{t:02d}/lowlayer/{p}.npz")
            assert str(z["t"]) == f"T_{t}" and str(z["pole"]) == p
            assert np.array_equal(z["tok"], poles[p]["tok"]), (p, t)
            s = 1.0 if p.endswith("+") else -1.0
            a = s * silu(z["gP"].astype(np.float64)) * z["uP"].astype(np.float64)
            assert np.allclose(a, z["aP"], rtol=1e-12, atol=0), (p, t)
            A[t] = a
            cache[(p, t, "tok")] = z["tok"]
        cache[p] = A
    cs = []
    for c in items["cases"]:
        A = cache[c["pole"]]
        for t in TS:
            tk = cache[(c["pole"], t, "tok")]
            tokcheck["checked"] += 1
            tokcheck["mismatch"] += int(not (np.array_equal(tk[c["J_ranks"]], c["J_tok"]) and np.array_equal(tk[c["O_ranks"]], c["O_tok"])))
        S = np.median(A, axis=1)
        assert np.allclose(S, [c["s_P"][f"T_{t}"] for t in TS], rtol=0, atol=0), c["job"]
        valid = S > 0.01 * S[15]
        cs.append({"job": c["job"], "neuron": c["pole"][:-1], "pole": c["pole"], "layer": c["layer"], "birth": c["birth"], "AJ": A[:, c["J_ranks"]],
                   "AO": A[:, c["O_ranks"]], "valid": valid, "g": g[:, c["layer"]], "S": S})
    return cs, tokcheck


def spec5_cases(g):
    v = json.loads((R / "dating/amend5b/verdict_dating.json").read_text())
    run = R / "dating/1"
    M = {t: json.loads((run / f"t{t:02d}/metrics.json").read_text()) for t in TS}
    cs = []
    for c in v["cases"]:
        if not c["live"]:
            continue
        AJ, AO = [], []
        for t in TS:
            z = np.load(run / f"t{t:02d}" / M[t]["cases"][c["job"]]["path"])
            s = 1.0 if c["pole"].endswith("+") else -1.0
            a, side = s * silu(z["gP"].astype(np.float64)) * z["uP"].astype(np.float64), z["side"]
            AJ.append(a[side == "J"])
            AO.append(a[side == "O"])
        L = int(c["layer"])
        cs.append({"job": c["job"], "neuron": c["pole"][:-1], "pole": c["pole"], "layer": L, "birth": int(c["birth"]), "AJ": np.array(AJ), "AO": np.array(AO),
                   "valid": np.array(c["valid"], bool), "g": g[:, L] if L < g.shape[1] else None, "set": c["set"]})
    return cs


def main():
    g = G()
    cs, tokcheck = lowlayer_cases(g)
    rng_mix = np.random.default_rng(SEED)
    rows = [per_case(c, rng_mix) for c in cs]
    live = [r for r, c in zip(rows, cs) if c["valid"][c["birth"]] and c["AO"].mean(1)[c["birth"]] > 0]
    S = np.array([c["S"] for c in cs])
    valid = S > 0.01 * S[:, 15:16]
    out = {"seed": SEED, "n_draws": NB, "cases": len(cs), "live": len(live), "neurons_live": len({r["neuron"] for r in live}),
           "tok_check": tokcheck, "valid_share_by_t": {f"T_{t}": float(valid[:, t].mean()) for t in TS},
           "min_valid_share_from_T9": float(valid[:, 9:].mean(0).min()),
           "births": dict(sorted(collections.Counter(int(r["birth"]) for r in live).items())),
           "share_T12_T13": float(np.mean([r["birth"] >= 12 for r in live])),
           "lowlayer": summarize(live)}
    rng_mix = np.random.default_rng(SEED)
    rows_v = [per_case(c, rng_mix, extra_o_pos=True) for c in cs]
    live_v = [r for r, c in zip(rows_v, cs) if c["valid"][c["birth"]] and c["AO"].mean(1)[c["birth"]] > 0]
    er = [r for r in live_v if "diff" in r]
    out["E2_variant_O_positive"] = {**boot(er, "diff"), "lock": boot(er, "lock")}
    offs = range(-8, 4)
    out["JO_aligned"] = {o: (float(np.median(v)) if (v := [r["j"][r["birth"] + o] for r in live if r["birth"] + o in r["j"]]) else None, len(v)) for o in offs}
    c5 = spec5_cases(g)
    rng_mix = np.random.default_rng(SEED)
    r5 = [per_case(c, rng_mix) for c in c5]
    out["deeper_SPEC5"] = {**summarize(r5), "n_without_g": sum(c["g"] is None for c in c5)}
    out["rows"] = [{k: v for k, v in r.items() if k not in ("f", "j", "pairs")} for r in live]
    OUT.write_text(json.dumps(out, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x)))
    L, D = out["lowlayer"], out["deeper_SPEC5"]
    f = lambda b: f"{b['value']:.3f} [{b['lo']:.3f}, {b['hi']:.3f}] (n {b['n']}, {b['n_neurons']} neurons)"
    print("cases", out["cases"], "live", out["live"], "neurons", out["neurons_live"], "tok_check", tokcheck, "min valid share T9+", round(out["min_valid_share_from_T9"], 4))
    for name, X in (("lowlayer", L), ("SPEC5", D)):
        print(f"[{name}] E1 {f(X['E1'])} within1 {X['E1']['n_within1']} p95 {X['E1']['null_p95']:.3f} -> {X['E1']['reading']}; break-tb {X['E1']['break_minus_tb']}")
        print(f"[{name}] gain {f(X['gain'])} excluded {X['gain']['excluded']}")
        print(f"[{name}] E2 {f(X['E2'])}; J {f(X['E2']['J'])}; mixed {f(X['E2']['mixed'])}")
        print(f"[{name}] locking {f(X['locking'])}; J {X['locking']['J']['value']:.3f} O {X['locking']['O']['value']:.3f}")
        print(f"[{name}] calendar ratio {f(X['calendar_ratio'])}; log {f(X['calendar_log'])}")
        if X["E3"]:
            print(f"[{name}] E3 rJ {f(X['E3']['rJ'])} rO {f(X['E3']['rO'])}")
        print(f"[{name}] E4 {f(X['E4'])} mode T_{X['E4']['mode_pair_first']} p95 {X['E4']['null_p95']:.3f}")
    print("E2 variant (O* mean > 0 also required per context):", f(out["E2_variant_O_positive"]))
    print("births", out["births"], "share T12/T13", round(out["share_T12_T13"], 3))
    print("JO aligned", {k: (round(v[0], 3), v[1]) for k, v in out["JO_aligned"].items()})
    print("RECOUNT_READER_OK", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
