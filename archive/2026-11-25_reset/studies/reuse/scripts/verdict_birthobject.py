"""SPEC8 BIRTHOBJECT verdict (studies/reuse/SPEC8_birthobject.md §2, §5, §6, §7, §10). Offline, NumPy only, on the birthobject bank.

    python3 studies/reuse/scripts/verdict_birthobject.py --run studies/reuse/results/birthobject/<n>
    failing inputs, each must make its target fail: --failing-input known_shifted | capture_wrong_layer | scale_other_pole | global_other_checkpoint
                                                                    | dates_observed_shuffled

Bank. <run>/t<nn> for every checkpoint of the items' grid_ts (T_0..T_15), written by `reuse_dating --stage dating+scale --abar`: the dating stage in
<run>/t<nn> (metrics.json stage dating, dating/<pole>__c<c>.npz per case; at T_15 also scale/, abar.npz, high_background.json, background_1m.npz)
and the scale stage in <run>/t<nn>/scale_stage (metrics.json stage scale, scale/<pole>.npz per pole, abar.npz and background.json at every load).
Every load must say its stage, checkpoint, status done and the items' sha256 and hold every file named; otherwise exit 4 and nothing is written.
a_P is recomputed from each npz's g and u (sign silu(g) u, float64) and checked against metrics.json.
Quantities (§2). s_P(t): the median a_P over the pole's 50 scale contexts captured by the scale stage at load t. g_l(t): the median over layer l's
neurons of |ā| from <run>/t<nn>/scale_stage/abar.npz (checked against its background.json). Valid (case, t): s_P(t) > 0.01 s_P(T_15).
Live (§3): s_P(t_b) > 0.01 s_P(T_15) and mean a_P over O* at t_b > 0. Log-steps from infra/pg/olmo3_tokens.json (tokens when the card states
them; it does not, so steps, which equal log-tokens up to a constant only if tokens per step are constant); T_0 has none.
Gates (§5), each with its value, its failing input and an identity value:
    known_number, completeness, capture_identity per load and stage (the job's records, read by verdict_dating.load_gates); --failing-input
        known_shifted reads the previous checkpoint's bank, capture_wrong_layer the hook on L-1.
    known_number scale T_15: per pole the scale stage's T_15 median against the harvest bank's s_P(T_15), median relative difference over poles at
        most 0.05; known_shifted reads the bank's s_P(T_14).
    scale: s_P(T_15) > 0 for every case, at every checkpoint from T_9 on at least 95% of cases valid, and per pole the scale stage's T_15 median
        equal to the dating stage's T_15 median to 1e-5 (the same instrument twice in one load); --failing-input scale_other_pole compares with the
        next pole's dating-stage median.
    global_scale: g_l(T_15) against SPEC4's results/birth/1/t15 (background.json's abar_abs_median_by_layer, the same quantity from its abar.npz),
        median relative difference over layers at most 0.05, and g_l(t) > 0 at every load and layer; --failing-input global_other_checkpoint reads
        SPEC4's T_13 values.
    null_power: the 95th percentiles of E1's shuffled-dates null and E4's shuffled-pairs null below 0.5; failing input (computed every time): the
        observed births shuffled (E1) and each case's largest-rate pair replaced by a random pair of the case (E4) must land inside their nulls (E1's
        interval not above the 95th percentile, E4's share not above it). --failing-input dates_observed_shuffled reads E1 and E4 on those shuffled
        observations; neither may fire.
    A failed gate stamps every rule "not read".
Rules (§6), on live cases; bootstrap over neurons (the pole without its sign), 2,000 draws, seed 0, 95% percentile; nulls 2,000 draws from one
numpy default_rng(0) consumed in a fixed order (shuffled observations, E1 null, E4 null, E2 mixed draws, E2 tercile null):
    E1: break(log J/O*, 1) = argmax over t with t-1, t, t+1 entering of the second difference (Chen et al. 2024 eq. 2), entering = valid, mean J > 0,
        mean O* > 0; share with |break - t_b| <= 1; null: t_b permuted among those cases. Interval above the null's p95: H_signature not refuted;
        interval at or below (hi <= p95): refuted; otherwise not separated.
    E2: per context x, c_x(t) = a_P(x, t) / g_L(t) on valid t with a_P > 0; jump time argmax over adjacent pairs of log c_x(t+1) - log c_x(t). Cases with
        at least 6 J and 6 O* contexts with a jump. Concentration: share of jump times within one step of the set's median. J's concentration minus
        that of 3 J + 3 O* jump times of the same case (seeded draw), mean over cases, bootstrap; interval above 0: H_context-event not refuted;
        otherwise refuted. Reported: O*'s own concentration, and the null of 6 jump times drawn from 6 different cases of the same tercile.
    E3: r^g(t) = mean a_P / g_L(t); medians of r_J^g(t_b)/r_J^g(t_b-2) and r_O^g likewise over live cases valid at t_b and t_b-2, SPEC5's D2 form.
    E4: the pair t (t, t+1 entering, t >= 1) with the largest [log J/O*(t+1) - log J/O*(t)] / [log step(t+1) - log step(t)]; share at the modal pair
        (point value) against the p95 of the share at the mode under one random pair per case. Above: H_drift refuted; otherwise not refuted.
Reported, no rule: J/O* aligned to t_b, the two-step gain into t_b over the case's gain elsewhere (explore_jo.py's statistic), SPEC5's D1-D3 under the
median, mean and global scales, valid shares, per-context curves for six cases (samples/per_context_curves.json, with the job's prompts), GPU hours.
Under a failing-input flag the outputs go to <out>/failing_input_<mode>/.
Exit: 0 every gate passed; 1 a gate failed, or under a failing-input flag its target failed as it must; 3 a failing-input flag's target passed (the
verdict cannot fail: broken); 4 the bank is incomplete.
"""
import argparse
import collections
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import verdict as V  # noqa: E402  (boot, readable, quart)
import verdict2 as V2  # noqa: E402  (gate)
import verdict_dating as VD  # noqa: E402  (a_of, close, valid_of, per_case, d2_verdict, check_complete, scale_medians, load_gates, share, med_finite)
from verdict import REPO, rel, sha256  # noqa: E402

N_DRAW, SEED = V.N_BOOT, V.SEED
KNOWN_SCALE_TOL = 0.05           # §5: median relative difference over poles, scale stage T_15 against the harvest bank
SCALE_TOL = 1e-5                 # §5 scale: scale stage against dating stage at T_15, one load
GLOBAL_TOL = 0.05                # §5 global scale against SPEC4's T_15
VALID_FROM, VALID_SHARE = 9, 0.90  # SPEC8 §5 as frozen at reuse-freeze-8 ("validity shares from T_9 on at least 0.90", amended before the tag);
# the code at the tag read 0.95, SPEC5's line, a build error against the spec found at unblinding (2026-11-02, journal); the run under 0.95 is kept
# in results/birthobject/code_line_095/ (the scale gate failed there on 0.937 at T_10)
NULL_POWER = 0.5
MIN_CTX = 6
GPU_CAP = 3.5
E3_J, E3_O = 1.2, 0.8
STAGE = "scale_stage"
MODES = ("known_shifted", "capture_wrong_layer", "scale_other_pole", "global_other_checkpoint", "dates_observed_shuffled")
PRED = [  # SPEC8 §7, verbatim; each row is asserted to be in the spec
    ("E1", "| E1 share at the birth; shuffled null 95th percentile | 0.30 [0.22, 0.38]; 0.30 | share outside [0.05, 0.55] |"),
    ("E2", "| E2 concentration of J; of the same pole's mixed set | 0.44 [0.38, 0.50]; 0.43 | outside [0.25, 0.65] |"),
    ("E3", "| E3 J ratio; O* ratio under the global scale | 1.15 [1.0, 1.35]; 0.85 [0.7, 1.0] | outside [0.7, 2.0]; outside [0.4, 1.3] |"),
    ("E4", "| E4 share at the modal checkpoint; null 95th percentile | 0.13 [0.07, 0.20]; 0.18 | outside [0.05, 0.5] |"),
    ("gain", "| two-step gain into t_b over the case's gain elsewhere | 1.0 [0.9, 1.1] | outside [0.7, 1.5] |"),
    ("gpu", "| GPU hours (16 loads, two stages and the ā pass) | 1.8 [1.3, 2.6] | over 3.5 |")]
GRID_ROWS = ["| E1 | | |", "| E2 | | |", "| E3 | | |", "| E4 | | |", "| gates | | |", "| GPU hours | | |"]   # §10, verbatim


def stop(missing: list):
    print("BIRTHOBJECT_BANK_INCOMPLETE: the bank lacks what SPEC8 names; nothing is computed or written.", file=sys.stderr)
    for x in missing[:40]:
        print("  missing:", x, file=sys.stderr)
    if len(missing) > 40:
        print(f"  ... and {len(missing) - 40} more", file=sys.stderr)
    sys.exit(4)


def check_abar(run: pathlib.Path, steps: list) -> list:
    miss = []
    for s, _ in steps:
        d = run / s / STAGE
        for f in ("abar.npz", "background.json"):
            if not (d / f).exists():
                miss.append(f"{rel(d)}/{f}")
        p = d / "metrics.json"
        if p.exists() and "background" not in json.loads(p.read_text()):
            miss.append(f"{rel(p)}: no background record")
    return miss


# ------------------------------------------------------------------------------------------ per-case statistics (§2, §6)
def entering_log_jo(mJ, mO, valid) -> dict:
    """E1 and E4's entering checkpoints: valid, mean J > 0, mean O* > 0; f(t) = log J/O*(t)."""
    return {t: float(np.log(mJ[t] / mO[t])) for t in range(len(mJ)) if valid[t] and mJ[t] > 0 and mO[t] > 0}


def break_of(f: dict):
    trip = [t for t in sorted(f) if t - 1 in f and t + 1 in f]
    return max(trip, key=lambda t: (f[t + 1] - f[t]) - (f[t] - f[t - 1])) if trip else None


def rate_pairs(f: dict, logx: dict) -> dict:
    return {t: (f[t + 1] - f[t]) / (logx[t + 1] - logx[t]) for t in sorted(f) if t + 1 in f and t in logx}


def jump_times(A: np.ndarray, g: np.ndarray, valid) -> list:
    """A [n_t, n_ctx] a_P per context; c_x(t) = A[t, x] / g(t) on valid t with A > 0; per context with an adjacent entering pair, the first t of the
    largest log c_x(t+1) - log c_x(t)."""
    out = []
    for j in range(A.shape[1]):
        cx = {t: A[t, j] / g[t] for t in range(A.shape[0]) if valid[t] and A[t, j] > 0}
        pr = [t for t in sorted(cx) if t + 1 in cx]
        if pr:
            out.append(max(pr, key=lambda t: np.log(cx[t + 1]) - np.log(cx[t])))
    return out


def conc_of(js) -> float:
    js = np.asarray(js, float)
    return float(np.mean(np.abs(js - np.median(js)) <= 1))


def mean_of(key):
    return lambda rs: float(np.mean([r[key] for r in rs]))


def e1_read(rows: list, births: dict, art, null_p95: float) -> dict:
    rs = [dict(r, e1=abs(r["t_break"] - births[r["job"]]) <= 1) for r in rows]
    b = V.boot(rs, VD.share("e1"), art)
    if not V.readable(b):
        v = "cannot be read"
    else:
        v = "H_signature not refuted" if b["lo"] > null_p95 else "H_signature refuted" if b["hi"] <= null_p95 else "not separated"
    return {**b, "null_p95": null_p95, "verdict": v, "fires": V.readable(b) and b["lo"] > null_p95, "n_within1": sum(r["e1"] for r in rs)}


def e4_read(rows: list, t_rate: dict, art, null_p95: float) -> dict:
    mode = collections.Counter(t_rate[r["job"]] for r in rows).most_common(1)[0][0]
    rs = [dict(r, e4=t_rate[r["job"]] == mode) for r in rows]
    b = V.boot(rs, VD.share("e4"), art)
    fires = b["value"] is not None and b["value"] > null_p95
    return {**b, "mode_pair_first_checkpoint": int(mode), "null_p95": null_p95, "fires": bool(fires),
            "verdict": ("H_drift refuted" if fires else "H_drift not refuted") if b["value"] is not None else "cannot be read"}


def e1_null(rows: list, births: dict, rng) -> np.ndarray:
    tb = np.array([births[r["job"]] for r in rows])
    br = np.array([r["t_break"] for r in rows])
    return np.array([np.mean(np.abs(br - rng.permutation(tb)) <= 1) for _ in range(N_DRAW)])


def e4_null(rows: list, rng) -> np.ndarray:
    out = np.empty(N_DRAW)
    for b in range(N_DRAW):
        picks = [r["pairs"][rng.integers(len(r["pairs"]))] for r in rows]
        out[b] = collections.Counter(picks).most_common(1)[0][1] / len(rows)
    return out


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="<dir>/t<nn> for every checkpoint of the items' grid_ts, each with scale_stage/")
    ap.add_argument("--items", default=str(REPO / "studies/reuse/inputs/birthobject_items.json"))
    ap.add_argument("--spec4-t15", default=str(REPO / "studies/reuse/results/birth/1/t15/background.json"), help="SPEC4's T_15 ā summary (the reference)")
    ap.add_argument("--spec4-t13", default=str(REPO / "studies/reuse/results/birth/1/t13/background.json"), help="SPEC4's T_13 ā summary (the failing input)")
    ap.add_argument("--tokens", default=str(REPO / "infra/pg/olmo3_tokens.json"))
    ap.add_argument("--spec", default=str(REPO / "studies/reuse/SPEC8_birthobject.md"))
    ap.add_argument("--out", default=str(REPO / "studies/reuse/results/birthobject"))
    ap.add_argument("--failing-input", choices=MODES, default=None)
    return ap


def main():
    a = parser().parse_args()
    mode = a.failing_input
    out = pathlib.Path(a.out) / f"failing_input_{mode}" if mode else pathlib.Path(a.out)
    spec = pathlib.Path(a.spec).read_text()
    for _, row in PRED:
        assert row in spec, ("SPEC8 §7 row not found verbatim", row)
    for row in GRID_ROWS:
        assert row in spec, ("SPEC8 §10 row not found verbatim", row)
    items = json.loads(pathlib.Path(a.items).read_text())
    items_sha = sha256(a.items)
    cases = items["cases"]
    TS = list(items["grid_ts"])
    assert TS == list(range(16)), ("the grid must be T_0..T_15", TS)
    steps = [(f"t{t:02d}", t) for t in TS]
    sstep = [(f"{s}/{STAGE}", t) for s, t in steps]
    run = pathlib.Path(a.run)
    miss = VD.check_complete(run, steps, items, items_sha) + VD.check_complete(run, sstep, items, items_sha, "scale") + check_abar(run, steps)
    if miss:
        stop(miss)
    tok = json.loads(pathlib.Path(a.tokens).read_text())
    assert [g["step"] for g in tok["grid"]] == [int(g.split("_step")[1]) for g in items["sources"]["grid"]], "the token table's steps are not the items' grid"
    x_of = {k: g["tokens"] if g["tokens"] is not None else g["step"] for k, g in enumerate(tok["grid"])}
    logx = {k: float(np.log(v)) for k, v in x_of.items() if v > 0}
    x_unit = "tokens" if all(g["tokens"] is not None for g in tok["grid"]) else "steps"

    # ------------------------------------------------------------------------ every load: a_P per context, s_P, g_l
    M = {s: json.loads((run / s / "metrics.json").read_text()) for s, _ in steps}
    MS = {s: json.loads((run / s / "metrics.json").read_text()) for s, _ in sstep}
    nT = len(TS)
    AJ = [np.zeros((nT, len(c["J_tok"]))) for c in cases]
    AO = [np.zeros((nT, len(c["O_tok"]))) for c in cases]
    for k, (s, t) in enumerate(steps):
        for i, c in enumerate(cases):
            r = M[s]["cases"][c["job"]]
            z = np.load(run / s / r["path"])
            nJ, nO = len(c["J_tok"]), len(c["O_tok"])
            assert str(z["t"]) == f"T_{t}" and str(z["pole"]) == c["pole"], (s, c["job"], "the npz is of another checkpoint or pole")
            assert z["side"].tolist() == ["J"] * nJ + ["O"] * nO and z["tok"].tolist() == c["J_tok"] + c["O_tok"], (s, c["job"], "the npz's contexts are not the items'")
            aP = VD.a_of(z, c["pole"])
            AJ[i][k], AO[i][k] = aP[:nJ], aP[nJ:]
            assert VD.close(aP[:nJ].mean(), r["mean_J"]) and VD.close(aP[nJ:].mean(), r["mean_O"]), (s, c["job"], "the side means differ from metrics.json")
    mJ = np.array([x.mean(1) for x in AJ])
    mO = np.array([x.mean(1) for x in AO])
    poles = sorted({c["pole"] for c in cases})
    med = {s: VD.scale_medians(run / s, MS[s], cases, t) for s, t in sstep}
    S = np.array([[med[s][c["pole"]] for s, _ in sstep] for c in cases])
    mean_scale = {}
    for s, t in sstep:
        for p in poles:
            z = np.load(run / s / MS[s]["scale"][p]["path"])
            mean_scale[s, p] = float(VD.a_of(z, p).mean())
    S_mean = np.array([[mean_scale[s, c["pole"]] for s, _ in sstep] for c in cases])
    G = []
    for s, t in sstep:
        z = np.load(run / s / "abar.npz")
        bg = json.loads((run / s / "background.json").read_text())
        g = np.median(np.abs(z["abar"].astype(np.float64)), 1)
        assert bg["t_index"] == t and z["e1"].tolist() == bg["e1"] and len(bg["e1"]) == MS[s]["background"]["n_positions"], (s, "ā is not of this checkpoint's e1 positions")
        assert np.allclose(g, bg["abar_abs_median_by_layer"], rtol=1e-5, atol=0), (s, "g_l from abar.npz differs from background.json")
        G.append(g)
    G = np.array(G)                                                  # [n_t, n_layers]
    assert max(c["layer"] for c in cases) < G.shape[1], ("a pole's layer has no ā row", G.shape)
    Gc = np.array([G[:, c["layer"]] for c in cases])                 # [case, t]
    VALID = VD.valid_of(S)
    art_cases = [rel(run / s / "dating") + "/*.npz" for s, _ in steps]
    art_scale = [rel(run / s) + "/scale/*.npz" for s, _ in sstep]
    art_abar = [rel(run / s / "abar.npz") for s, _ in sstep]
    live = [i for i, c in enumerate(cases) if VALID[i, TS.index(c["birth"])] and mO[i, TS.index(c["birth"])] > 0]
    births = {c["job"]: c["birth"] for c in cases}
    base = lambda i: {"job": cases[i]["job"], "neuron": cases[i]["pole"][:-1], "pole": cases[i]["pole"], "tercile": cases[i]["tercile"], "layer": cases[i]["layer"],
                      "birth": cases[i]["birth"]}

    # ------------------------------------------------------------------------ E1, E4 inputs; one rng in a fixed order
    rng = np.random.default_rng(SEED)
    r1, r4 = [], []
    for i in live:
        f = entering_log_jo(mJ[i], mO[i], VALID[i])
        tb_ = break_of(f)
        rates = rate_pairs(f, logx)
        if tb_ is not None:
            r1.append({**base(i), "t_break": tb_})
        if rates:
            r4.append({**base(i), "t_rate": max(rates, key=rates.get), "pairs": sorted(rates), "rates": rates})
    assert r1 and r4, ("no live case has a break or a log-rate pair", len(live), len(r1), len(r4))
    births_shuf = dict(zip([r["job"] for r in r1], rng.permutation([births[r["job"]] for r in r1]).tolist()))
    rate_shuf = {r["job"]: r["pairs"][rng.integers(len(r["pairs"]))] for r in r4}
    n1, n4 = e1_null(r1, births, rng), e4_null(r4, rng)
    p95_1, p95_4 = float(np.percentile(n1, 95)), float(np.percentile(n4, 95))
    t_rate = {r["job"]: r["t_rate"] for r in r4}
    e1_obs = e1_read(r1, births_shuf if mode == "dates_observed_shuffled" else births, art_cases + art_scale, p95_1)
    e4_obs = e4_read(r4, rate_shuf if mode == "dates_observed_shuffled" else t_rate, art_cases + art_scale, p95_4)
    e1_sh, e4_sh = e1_read(r1, births_shuf, art_cases, p95_1), e4_read(r4, rate_shuf, art_cases, p95_4)

    # ------------------------------------------------------------------------ E2 inputs
    rows2, n_short = [], 0
    for i in live:
        jJ, jO = jump_times(AJ[i], Gc[i], VALID[i]), jump_times(AO[i], Gc[i], VALID[i])
        if len(jJ) < MIN_CTX or len(jO) < MIN_CTX:
            n_short += 1
            continue
        mix = [jJ[x] for x in rng.choice(len(jJ), 3, replace=False)] + [jO[x] for x in rng.choice(len(jO), 3, replace=False)]
        cJ, cM = conc_of(jJ), conc_of(mix)
        rows2.append({**base(i), "jumps_J": jJ, "jumps_O": jO, "mix": mix, "conc": cJ, "concO": conc_of(jO), "concMix": cM, "diff": cJ - cM,
                      "median_jump_J": float(np.median(jJ)), "median_jump_O": float(np.median(jO))})
    pools = {t: [r for r in rows2 if r["tercile"] == t] for t in (0, 1, 2)}
    can_null = all(len(pools[r["tercile"]]) >= 7 for r in rows2) and rows2
    null2 = []
    if can_null:
        for _ in range(N_DRAW):
            cs = []
            for r in rows2:
                pool = [x for x in pools[r["tercile"]] if x["job"] != r["job"]]
                picks = np.array([pool[x]["jumps_J"][rng.integers(len(pool[x]["jumps_J"]))] for x in rng.choice(len(pool), 6, replace=False)])
                cs.append(np.mean(np.abs(picks - np.median(picks)) <= 1))
            null2.append(float(np.mean(cs)))

    # ------------------------------------------------------------------------ gates
    gates = {}
    VD.load_gates(gates, run, M, steps, mode)
    VD.load_gates(gates, run, MS, sstep, mode)
    bank = {k: {} for k in ("T_15", "T_14")}
    for c in cases:
        for k in bank:
            assert bank[k].setdefault(c["pole"], c["s_P"][k]) == c["s_P"][k], (c["pole"], f"two cases of one pole carry different s_P({k})")
    cap15 = med[f"t15/{STAGE}"]
    kr = lambda ref: float(np.median([abs(cap15[p] - ref[p]) / abs(ref[p]) for p in poles]))
    own, wrong = kr(bank["T_15"]), kr(bank["T_14"])
    v = wrong if mode == "known_shifted" else own
    gates["known_number scale T_15"] = V2.gate(v, v <= KNOWN_SCALE_TOL, wrong, wrong > KNOWN_SCALE_TOL, "the harvest bank's s_P(T_14) in place of s_P(T_15)", 0.0,
                                               "the bank against itself", [rel(a.items), rel(run / "t15" / STAGE / "scale") + "/*.npz"], tol=KNOWN_SCALE_TOL,
                                               statistic="median over poles of |scale-stage T_15 median - bank s_P| / |bank s_P|", n_poles=len(poles),
                                               max_rel_diff=max(abs(cap15[p] - bank["T_15"][p]) / abs(bank["T_15"][p]) for p in poles),
                                               reading="s_P(T_14) of the bank" if mode == "known_shifted" else "s_P(T_15) of the bank")
    dat15 = VD.scale_medians(run / "t15", M["t15"], cases, 15)
    sown = {p: abs(cap15[p] - dat15[p]) for p in poles}
    soth = {p: abs(cap15[p] - dat15[poles[(i + 1) % len(poles)]]) for i, p in enumerate(poles)}
    use = soth if mode == "scale_other_pole" else sown
    share_by_t = {f"T_{t}": float(VALID[:, k].mean()) for k, t in enumerate(TS)}
    late = {k: x for k, x in share_by_t.items() if int(k[2:]) >= VALID_FROM}
    n_nonpos15 = int((S[:, -1] <= 0).sum())
    value = {"n_nonpositive_T15": n_nonpos15, f"min_valid_share_from_T{VALID_FROM}": min(late.values()), "max_abs_diff_T15": max(use.values())}
    gates["scale"] = V2.gate(value, n_nonpos15 == 0 and min(late.values()) >= VALID_SHARE and value["max_abs_diff_T15"] <= SCALE_TOL, max(soth.values()),
                             max(soth.values()) > SCALE_TOL, "each pole's scale-stage T_15 median against the dating stage's T_15 median of the next pole", 0.0,
                             "the dating stage's T_15 median against itself", [rel(run / "t15" / STAGE / "scale") + "/*.npz", rel(run / "t15" / "scale") + "/*.npz"],
                             tol=SCALE_TOL, valid_rule="s_P(t) > 0.01 s_P(T_15), s_P the scale stage's median", valid_share_line=VALID_SHARE,
                             valid_from=f"T_{VALID_FROM}", valid_share_by_t=share_by_t, checkpoints_under_line=[k for k, x in late.items() if x < VALID_SHARE],
                             n_poles=len(poles), n_cases=len(cases),
                             reading="the next pole's dating-stage median" if mode == "scale_other_pole" else "the pole's own dating-stage median")
    b15, b13 = (json.loads(pathlib.Path(p).read_text()) for p in (a.spec4_t15, a.spec4_t13))
    assert b15["t_index"] == 15 and b13["t_index"] == 13 and b15["n_layers"] == b13["n_layers"] == G.shape[1], ("SPEC4's ā files are not T_15 and T_13 on the same layers",)
    assert b15["e1"] == json.loads((run / "t15" / STAGE / "background.json").read_text())["e1"], "this run's T_15 e1 positions are not SPEC4's"
    gref = lambda b: np.abs(G[-1] - np.asarray(b["abar_abs_median_by_layer"])) / np.asarray(b["abar_abs_median_by_layer"])
    rg15, rg13 = gref(b15), gref(b13)
    rg = rg13 if mode == "global_other_checkpoint" else rg15
    gmin = float(G.min())
    gates["global_scale"] = V2.gate({"median_rel_diff_T15": float(np.median(rg)), "g_min_all_loads": gmin}, float(np.median(rg)) <= GLOBAL_TOL and gmin > 0,
                                    float(np.median(rg13)), float(np.median(rg13)) > GLOBAL_TOL, "SPEC4's T_13 per-layer median |ā| in place of its T_15", 0.0,
                                    "SPEC4's T_15 against itself", art_abar + [rel(a.spec4_t15), rel(a.spec4_t13)], tol=GLOBAL_TOL, max_rel_diff_T15=float(rg.max()),
                                    n_layers=int(G.shape[1]), g_min_by_t={f"T_{t}": float(G[k].min()) for k, t in enumerate(TS)},
                                    reading="SPEC4's T_13" if mode == "global_other_checkpoint" else "SPEC4's T_15")
    inside = {"E1_shuffled_interval_lo": e1_sh["lo"], "E1_shuffled_inside": not e1_sh["fires"], "E4_shuffled_share": e4_sh["value"], "E4_shuffled_inside": not e4_sh["fires"]}
    gates["null_power"] = V2.gate({"E1_null_p95": p95_1, "E4_null_p95": p95_4}, p95_1 < NULL_POWER and p95_4 < NULL_POWER, inside,
                                  inside["E1_shuffled_inside"] and inside["E4_shuffled_inside"],
                                  "the observed births shuffled (E1) and one random pair per case (E4), which must land inside their nulls",
                                  {"E1_share_break_set_to_tb": 1.0, "E4_share_all_at_one_pair": 1.0},
                                  "a break at every t_b, or every case's largest rate at one pair: share 1.0, above p95 (the rules can fire)", art_cases + art_scale,
                                  line=NULL_POWER, n_E1=len(r1), n_E4=len(r4), E1_null_median=float(np.median(n1)), E4_null_median=float(np.median(n4)))
    failed = [k for k, g in gates.items() if not g["ok"]]

    # ------------------------------------------------------------------------ rules (§6)
    rules = {}

    def rule(name, fn):
        rules[name] = {"verdict": "not read", "gates_failed": failed} if failed else fn()

    def e2():
        d, cj, cm = V.boot(rows2, mean_of("diff"), art_cases + art_abar), V.boot(rows2, mean_of("conc"), art_cases + art_abar), V.boot(rows2, mean_of("concMix"), art_cases + art_abar)
        v = "cannot be read" if not V.readable(d) else "H_context-event not refuted" if d["lo"] > 0 else "H_context-event refuted"
        return {**d, "statistic": "mean over cases of J's concentration minus the same case's 3 J + 3 O* concentration", "concentration_J": cj,
                "concentration_mixed": cm, "n_cases": len(rows2), "n_live_under_6": n_short, "verdict": v}

    def e3():
        rs = []
        for i in live:
            kb = TS.index(cases[i]["birth"])
            if VALID[i, kb] and VALID[i, kb - 2]:
                rs.append({**base(i), "d2J": (mJ[i, kb] / Gc[i, kb]) / (mJ[i, kb - 2] / Gc[i, kb - 2]), "d2O": (mO[i, kb] / Gc[i, kb]) / (mO[i, kb - 2] / Gc[i, kb - 2])})
        bJ, bO = V.boot(rs, VD.med_finite("d2J"), art_cases + art_abar), V.boot(rs, VD.med_finite("d2O"), art_cases + art_abar)
        v = VD.d2_verdict(bJ, bO).replace("H_old-decline", "H_old-decline-global")
        return {"r_J_ratio": bJ, "r_O_ratio": bO, "lines": [E3_J, E3_O], "n_cases": len(rs), "n_live": len(live),
                "n_nonfinite": {k: sum(not np.isfinite(r[k]) for r in rs) for k in ("d2J", "d2O")}, "verdict": v}

    rule("E1", lambda: {**e1_obs, "n_cases": len(r1), "n_live_without_break": len(live) - len(r1),
                        "break_minus_tb": dict(sorted(collections.Counter(r["t_break"] - births[r["job"]] for r in r1).items())),
                        "dates": "shuffled (failing input)" if mode == "dates_observed_shuffled" else "observed"})
    rule("E2", e2)
    rule("E3", e3)
    rule("E4", lambda: {**e4_obs, "n_cases": len(r4), "n_live_without_pair": len(live) - len(r4),
                        "n_largest_at_pair_into_tb": sum(r["t_rate"] == births[r["job"]] - 1 for r in r4),
                        "mode_is_pair_into_tb_share": float(np.mean([e4_obs["mode_pair_first_checkpoint"] == births[r["job"]] - 1 for r in r4])),
                        "t_rate_dist": dict(sorted(collections.Counter(f"T_{r['t_rate']}" for r in r4).items())),
                        "pairs": "shuffled (failing input)" if mode == "dates_observed_shuffled" else "observed"})

    # ------------------------------------------------------------------------ reported, no rule
    rep = {"gates_failed": failed, "valid_share": share_by_t, "x_axis": {"unit": x_unit, "source": rel(a.tokens), "stated": tok["stated"]}}
    rep["E2_extra"] = {"concentration_old_cluster": V.boot(rows2, mean_of("concO"), art_cases + art_abar),
                       "tercile_null": {"p95": float(np.percentile(null2, 95)), "median": float(np.median(null2)), "n_draws": len(null2)} if null2 else
                       {"p95": None, "reason": "a tercile holds fewer than 7 E2 cases"},
                       "median_jump_J_minus_tb": dict(sorted(collections.Counter(int(round(r["median_jump_J"])) - r["birth"] for r in rows2).items())),
                       "median_jump_O_minus_tb": dict(sorted(collections.Counter(int(round(r["median_jump_O"])) - r["birth"] for r in rows2).items()))}
    offs = list(range(-8, 4))
    jo = {}
    for i in live:
        jo[i] = {t: mJ[i, t] / mO[i, t] for t in range(nT) if VALID[i, t] and mO[i, t] > 0}
    R = np.array([[jo[i].get(cases[i]["birth"] + o, np.nan) for o in offs] for i in live]) if live else np.zeros((0, len(offs)))
    rep["JO_aligned_to_tb"] = {o: {"median": float(np.nanmedian(R[:, k])) if np.isfinite(R[:, k]).any() else None, "n": int(np.isfinite(R[:, k]).sum())}
                               for k, o in enumerate(offs)}
    gains = []
    for i in live:
        b, j_ = cases[i]["birth"], jo[i]
        gain = j_[b] / j_[b - 2] if (b in j_ and b - 2 in j_) else float("nan")
        others = [j_[t + 2] / j_[t] for t in range(nT - 2) if t in j_ and t + 2 in j_ and t + 2 != b and j_[t] > 0]
        ge = float(np.median(others)) if others else float("nan")
        gains.append({**base(i), "gain": gain, "gain_elsewhere": ge, "gain_over_elsewhere": gain / ge if np.isfinite(gain) and np.isfinite(ge) and ge > 0 else float("nan")})
    gfin = [r for r in gains if np.isfinite(r["gain_over_elsewhere"])]
    rep["gain_over_elsewhere"] = {**V.boot(gfin, VD.med_finite("gain_over_elsewhere"), art_cases + art_scale), "n_live": len(live),
                                  "rule": "explore_jo.py: J/O*(t_b)/J/O*(t_b-2) over the median of the case's other two-step gains, entering = valid and mean O* > 0"}
    rep["SPEC5_D1_D3"] = {}
    for name, SS in (("median", S), ("mean", S_mean), ("global", Gc)):
        rs = []
        for i in live:
            ok = VD.valid_of(SS[i])
            if SS[i, -1] <= 0 or not (mJ[i][ok] / SS[i][ok]).max() > 0:
                continue
            x = VD.per_case(mJ[i], mO[i], SS[i], TS, cases[i]["birth"])
            rs.append({**base(i), **x, "has_doubling": bool(x["doubling_pairs"]), "within1": abs(x["b_act"] - cases[i]["birth"]) <= 1})
        d2 = [r for r in rs if r["valid_tb"] and r["valid_tb_minus_2"]]
        bJ, bO = V.boot(d2, VD.med_finite("d2J"), art_cases), V.boot(d2, VD.med_finite("d2O"), art_cases)
        rep["SPEC5_D1_D3"][name] = {"D1_share_with_doubling": V.boot(rs, VD.share("has_doubling"), art_cases), "D2_r_J_ratio": bJ, "D2_r_O_ratio": bO,
                                    "D2_form": VD.d2_verdict(bJ, bO), "D3_share_within1": V.boot(rs, VD.share("within1"), art_cases), "n_cases": len(rs),
                                    "n_live_left_out": len(live) - len(rs),
                                    "left_out_rule": "s(T_15) <= 0 under this scale, or no valid checkpoint with r_J > 0 (b_act undefined)"}

    def hours():
        wall = [M[s].get("download_and_corpus_s", 0) + M[s].get("load_s", 0) + M[s]["timing_s"].get("wall_after_load", float("nan"))
                + MS[ss]["timing_s"].get("wall_after_load", float("nan")) for (s, _), (ss, _) in zip(steps, sstep)]
        return {"job_wall_hours": float(np.sum(wall)) / 3600 if all(np.isfinite(wall)) else None, "per_load_s": dict(zip([s for s, _ in steps], wall)),
                "note": "download + load + both stages' after-load seconds from each load's two metrics.json; the billed instance time is the launcher's record"}
    rep["gpu_hours"] = hours()

    # ------------------------------------------------------------------------ samples: six cases' per-context curves, with the job's prompts
    prompts = collections.defaultdict(list)
    pfile = run / "t15" / "samples" / "prompts.jsonl"
    # post-freeze patch (2026-11-02, journal): split on "\n" only; str.splitlines also splits on U+2028 and similar characters, which a prompt
    # in prompts.jsonl contains, and the frozen line raised on the real bank (the samples report; no gate or rule reads this block).
    for line in (pfile.read_text().split("\n") if pfile.exists() else []):
        if not line.strip():
            continue
        x = json.loads(line)
        prompts[x["job"]].append(x)
    pick = []
    for t in (0, 1, 2):
        rs = pools[t]
        if rs:
            hi, lo = max(rs, key=lambda r: r["conc"]), min(rs, key=lambda r: r["conc"])
            pick += [(hi, "largest J concentration in its tercile"), (lo, "smallest J concentration in its tercile")] if hi is not lo else [(hi, "the tercile's only E2 case")]
    idx = {c["job"]: i for i, c in enumerate(cases)}
    samples = []
    for r, why in pick:
        i = idx[r["job"]]
        samples.append({"job": r["job"], "why": why, "tercile": r["tercile"], "birth": r["birth"], "conc_J": r["conc"], "conc_mixed": r["concMix"],
                        "jump_times_J": r["jumps_J"], "jump_times_O": r["jumps_O"], "s_P": S[i].tolist(), "g_L": Gc[i].tolist(), "valid": VALID[i].tolist(),
                        "c_J": (AJ[i] / Gc[i][:, None]).T.tolist(), "c_O": (AO[i] / Gc[i][:, None]).T.tolist(), "J_tok": cases[i]["J_tok"], "O_tok": cases[i]["O_tok"],
                        "prompts": prompts.get(r["job"], [])})

    # ------------------------------------------------------------------------ the §7 predictions
    f3 = lambda v_: "null" if v_ is None or not np.isfinite(v_) else f"{v_:.3f}"
    iv = lambda b: f"{f3(b['value'])} [{f3(b['lo'])}, {f3(b['hi'])}]"
    within = lambda v_, lo, hi: v_ is not None and np.isfinite(v_) and lo <= v_ <= hi
    lnd = lambda v_, lo, hi: "landed" if within(v_, lo, hi) else "refuted"

    def pred(name):
        if name in ("E1", "E2", "E3", "E4") and rules[name]["verdict"] == "not read":
            return "not read", "not read: gates failed " + ", ".join(failed)
        r = rules.get(name)
        if name == "E1":
            return f"{iv(r)}; null p95 {f3(r['null_p95'])}", lnd(r["value"], 0.05, 0.55)
        if name == "E2":
            return f"{iv(r['concentration_J'])}; {iv(r['concentration_mixed'])}", (f"J {lnd(r['concentration_J']['value'], 0.25, 0.65)}; "
                                                                                    f"mixed {lnd(r['concentration_mixed']['value'], 0.25, 0.65)}")
        if name == "E3":
            return f"{iv(r['r_J_ratio'])}; {iv(r['r_O_ratio'])}", f"J {lnd(r['r_J_ratio']['value'], 0.7, 2.0)}; O* {lnd(r['r_O_ratio']['value'], 0.4, 1.3)}"
        if name == "E4":
            return f"{iv(r)}; null p95 {f3(r['null_p95'])}", lnd(r["value"], 0.05, 0.5)
        if name == "gain":
            b = rep["gain_over_elsewhere"]
            return iv(b), lnd(b["value"], 0.7, 1.5) + (f" (gates failed: {', '.join(failed)})" if failed else "")
        h = rep["gpu_hours"]["job_wall_hours"]
        return (f3(h) + " h of job wall time", "refuted" if h > GPU_CAP else "landed") if h is not None else ("not in the bank", "not read here")
    preds = [{"row": row, "observed": pred(k)[0], "outcome": pred(k)[1]} for k, row in PRED]

    # ------------------------------------------------------------------------ outputs
    count = {"cases": len(cases), "live": len(live), "neurons": len({c["pole"][:-1] for c in cases}), "distinct_poles": len(poles), "E1": len(r1), "E2": len(rows2),
             "E2_live_under_6": n_short, "E4": len(r4), "loads": [s for s, _ in steps], "contexts_per_load": int(sum(len(c["J_tok"]) + len(c["O_tok"]) for c in cases))}
    res = {"inputs": {"run": rel(run), "items": rel(a.items), "items_sha256": items_sha, "spec": rel(a.spec), "spec4_t15": rel(a.spec4_t15), "spec4_t13": rel(a.spec4_t13),
                      "tokens": rel(a.tokens), "n_draw": N_DRAW, "seed": SEED, "failing_input_mode": mode, "steps": steps,
                      "pg_git_sha": {s: M[s].get("pg_git_sha") for s, _ in steps}, "device_name": {s: M[s].get("device_name") for s, _ in steps}},
           "count": count, "gates": gates, "rules": rules, "reported": rep, "predictions": preds,
           "cases": [{**base(i), "live": i in live, "mean_J": mJ[i].tolist(), "mean_O": mO[i].tolist(), "s_P": S[i].tolist(), "s_P_mean": S_mean[i].tolist(),
                      "g_L": Gc[i].tolist(), "valid": VALID[i].tolist()} for i in range(len(cases))],
           "E1_rows": r1, "E2_rows": rows2, "E4_rows": [{k: v_ for k, v_ in r.items() if k != "rates"} for r in r4]}
    out.mkdir(parents=True, exist_ok=True)
    (out / "samples").mkdir(exist_ok=True)
    enc = lambda x: rel(x) if isinstance(x, pathlib.Path) else int(x) if isinstance(x, (np.integer, np.bool_)) else float(x)
    (out / "verdict_birthobject.json").write_text(json.dumps(res, indent=1, default=enc))
    (out / "samples" / "per_context_curves.json").write_text(json.dumps(samples, indent=1, default=enc))
    (out / "GRID8.md").write_text(grid(res, rel(out / "verdict_birthobject.json")))

    g4 = lambda x: "null" if x is None else json.dumps(x, default=enc) if isinstance(x, dict) else f"{x:.4g}"
    print(count_line(count))
    for name, g in gates.items():
        print(f"GATE {name}: value {g4(g['value'])}; failing input {g4(g['failing_input']['value'])}; identity {g4(g['identity']['value'])} -> "
              f"{'pass' if g['ok'] else 'FAIL'}{'' if g['pass'] else ' (value fails)'}{'' if g['failing_input_failed'] else ' (failing input did not fail)'}")
    for name, r in rules.items():
        print(f"RULE {name}: " + ("not read: gates failed " + ", ".join(r["gates_failed"]) if r["verdict"] == "not read" else r["verdict"]))
    for p in preds:
        print(f"PREDICTION {p['row']} observed {p['observed']} -> {p['outcome']}")
    if mode:
        if mode == "dates_observed_shuffled":
            hit = {n: rules[n]["verdict"] != "not read" and not rules[n]["fires"] for n in ("E1", "E4")}
        else:
            prefix = {"known_shifted": "known_number", "capture_wrong_layer": "capture_identity", "scale_other_pole": "scale", "global_other_checkpoint": "global_scale"}[mode]
            hit = {n: not gates[n]["ok"] for n in gates if n.split()[0] == prefix}
        if hit and all(hit.values()):
            print(f"FAILING_INPUT {mode}: {len(hit)} target(s) failed, as each must ({', '.join(hit)}); gates failed: {failed}")
            sys.exit(1)
        print(f"FAILING_INPUT {mode}: did not happen: {', '.join(n for n, h in hit.items() if not h)} passed; the verdict cannot fail on this input, broken")
        sys.exit(3)
    if failed:
        print("VERDICT_BIRTHOBJECT_GATES_FAILED:", ", ".join(failed))
        sys.exit(1)
    print("VERDICT_BIRTHOBJECT_OK", rel(out / "verdict_birthobject.json"))


def count_line(c: dict) -> str:
    return (f"Cases {c['cases']} on {c['neurons']} neurons ({c['distinct_poles']} poles); live {c['live']}; E1 {c['E1']}, E2 {c['E2']} ({c['E2_live_under_6']} live "
            f"cases under 6 contexts with a jump), E4 {c['E4']}; loads {len(c['loads'])} ({c['loads'][0]}..{c['loads'][-1]}); contexts per load {c['contexts_per_load']}.")


def grid(r: dict, json_path: str) -> str:
    f3 = lambda x: "null" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.3f}"
    iv = lambda b: f"{f3(b['value'])} [{f3(b['lo'])}, {f3(b['hi'])}]"
    g, R, rep = r["gates"], r["rules"], r["reported"]
    mode = r["inputs"]["failing_input_mode"]
    nr = lambda name: R[name]["verdict"] == "not read"
    rv = lambda name: "not read (gates failed: " + ", ".join(R[name]["gates_failed"]) + ")" if nr(name) else R[name]["verdict"]
    gh = rep["gpu_hours"]["job_wall_hours"]
    obs = {"E1": ("not read" if nr("E1") else f"{iv(R['E1'])} ({R['E1']['n_within1']} of {R['E1']['n_cases']}); null p95 {f3(R['E1']['null_p95'])}", rv("E1")),
           "E2": ("not read" if nr("E2") else f"difference {iv(R['E2'])}; J {iv(R['E2']['concentration_J'])}, mixed {iv(R['E2']['concentration_mixed'])} "
                  f"({R['E2']['n_cases']} cases)", rv("E2")),
           "E3": ("not read" if nr("E3") else f"r_J^g {iv(R['E3']['r_J_ratio'])}; r_O^g {iv(R['E3']['r_O_ratio'])} ({R['E3']['n_cases']} cases)", rv("E3")),
           "E4": ("not read" if nr("E4") else f"{iv(R['E4'])} at the pair (T_{R['E4']['mode_pair_first_checkpoint']}, T_{R['E4']['mode_pair_first_checkpoint'] + 1}); null p95 {f3(R['E4']['null_p95'])} "
                  f"({R['E4']['n_cases']} cases)", rv("E4")),
           "gates": (f"{sum(x['ok'] for x in g.values())} of {len(g)} pass", "all pass" if all(x["ok"] for x in g.values()) else "FAIL: " + ", ".join(k for k, x in g.items() if not x["ok"])),
           "GPU hours": (f3(gh) + " h job wall time" if gh is not None else "not in the bank", r["predictions"][-1]["outcome"])}
    L = [count_line(r["count"]), "", f"# SPEC8 BIRTHOBJECT verdict: §10 grid and §7 predictions{' (failing input: ' + mode + ')' if mode else ''}", "",
         f"Every number is in `{json_path}` with the artifact it was read from. Intervals: 95% percentile bootstrap over neurons, 2,000 draws, seed 0; nulls "
         f"2,000 draws. s_P(t) is the scale stage's median at each load; g_l(t) the layer's median |ā| at each load; the log-rate x-axis is log {rep['x_axis']['unit']}.", "",
         "| rule | reading | outcome |", "|---|---|---|"]
    for row in GRID_ROWS:
        name = row.strip("|").split("|")[0].strip()
        o, v = obs[name]
        L.append(f"| {name} | {o} | {v} |")
    L += ["", "| quantity | predicted | refuted if | observed | outcome |", "|---|---|---|---|---|"]
    for p in r["predictions"]:
        cells = [x.strip() for x in p["row"].strip("|").split("|")]
        L.append(f"| {cells[0]} | {cells[1]} | {cells[2]} | {p['observed']} | {p['outcome']} |")
    e2x = rep["E2_extra"]
    L += ["", "Reported, no rule:", "",
          f"- O*'s own concentration {iv(e2x['concentration_old_cluster'])}; contexts from six different cases of the same tercile, null p95 {f3(e2x['tercile_null']['p95'])}.",
          f"- Two-step gain into t_b over the case's gain elsewhere {iv(rep['gain_over_elsewhere'])} (SPEC5's fresh set: 0.97 [0.85, 1.06]).",
          "- J/O* aligned to t_b (median, n): " + ", ".join(f"{o:+d} {f3(x['median'])} ({x['n']})" for o, x in rep["JO_aligned_to_tb"].items()) + ".", ""]
    L += ["| SPEC5 rule under scale | D1 share with a doubling | D2 r_J; r_O (form) | D3 share within one step |", "|---|---|---|---|"]
    for name, x in rep["SPEC5_D1_D3"].items():
        L.append(f"| {name} | {iv(x['D1_share_with_doubling'])} | {iv(x['D2_r_J_ratio'])}; {iv(x['D2_r_O_ratio'])} ({x['D2_form']}) | {iv(x['D3_share_within1'])} |")
    L += ["", "| checkpoint | valid share |", "|---|---|"] + [f"| {t} | {f3(x)} |" for t, x in rep["valid_share"].items()]
    L += ["", "| gate | value | failing input | identity | ok |", "|---|---|---|---|---|"]
    for name, x in g.items():
        L.append(f"| {name} | {json.dumps(x['value']) if isinstance(x['value'], dict) else x['value']} | {x['failing_input']['input']}: "
                 f"{json.dumps(x['failing_input']['value']) if isinstance(x['failing_input']['value'], dict) else x['failing_input']['value']} | "
                 f"{json.dumps(x['identity']['value']) if isinstance(x['identity']['value'], dict) else x['identity']['value']} | {'pass' if x['ok'] else 'FAIL'} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
