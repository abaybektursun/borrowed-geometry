"""SPEC12 LOWLAYER verdict (studies/reuse/SPEC12_lowlayer.md §1, §2, §5, §6, §7, §10 and the amendments before the freeze 12a). Offline, NumPy only.

    python3 studies/reuse/scripts/verdict_lowlayer.py --run studies/reuse/results/lowlayer/1 --items studies/reuse/inputs/lowlayer_items.json \
        --out studies/reuse/results/lowlayer [--gpu-hours H] [--failing-input <mode>]

Bank. <run>/t<nn> for every load T_0..T_15, written by infra/aws_pg/jobs/reuse_lowlayer.py: metrics.json (status done, its checkpoint, the poles
file's sha256) and lowlayer/<pole>.npz for every pole of the poles file (known and new). Anything missing: exit 5, nothing written.
Per pole and load: a_h (harvest condition) and aP (recomputed from gP, uP as sign silu(g) u, verdict_dating.a_of) at the 50 positions in rank order.
s_P(t) = median aP over the 50 positions (asserted equal to the items' s_P). g_l(t) = SPEC8's banked abar_abs_median_by_layer at load t
(results/birthobject/1/t<nn>/scale_stage/background.json, sha256 against the items' record). Valid (case, t): s_P(t) > 0.01 s_P(T_15). Live: valid at
t_b and mean aP over O* at t_b > 0 (SPEC8 §3).
Gates (§5 and amendment 2), each with value, failing input and identity; a failed gate stamps every rule "not read":
    known_harvest t<nn>: the known poles' a_h against their banked exemplar_a, median over contexts of |x - b| / |b| <= 0.02 (recomputed from the npz,
        asserted equal to the job's record); failing input the previous load's bank (T_0: T_1). known_harvest_new T_15: the new poles' a_h against
        topk.a, the same line; failing input the bank in reversed rank order. Mode known_prev_load.
    known_instrument t<nn>: the job's record (SPEC8's banked dating captures of L03N1487+, <= 0.05); failing input the next load's bank. Mode known_next_load.
    capture_identity t<nn>: the job's record (a_h exactly 0, aP under 1e-5); failing input the hook on L + 1 (> 1e-5). Mode identity_layer_above.
    completeness t<nn>: every pole x 50 positions present, finite, tok and doc equal to the poles file; and the job's record. Mode completeness_minus_one
        (the first new pole's npz left out at T_0).
    routes: at every load, on the positions whose harvest-window prefix fits the instrument window (tok mod harvest_window <= window - 1, where both
        routes see the same tokens), median over contexts of |aP - sign a_h| / |sign a_h| <= 0.02 (amendment 2); value the largest over loads;
        failing input aP scaled by 1.1 there (every load must fail); identity aP against itself. Mode routes_disagree.
    clusterer: every new pole has samples 0 and 1 in clusters.jsonl or is declined; every answer numbers its clusters 0..m-1 and partitions ranks
        0..49; at most one echo cluster, holding exactly the double-negative ranks (T_15 g < 0 and u < 0 in the poles file), none without them.
        Failing input: the first answered pole's sample 1 left out. Mode clusterer_missing_sample.
    dating_known: build_items_lowlayer.known_record re-run, asserted equal to the items' record; 0 birth and 0 late_primary mismatches; failing input
        q999 of the next checkpoint (>= 1 birth changed). Mode dating_next_q999.
    global_scale: g_l(t) > 0 for l in 0..3 at every load, each file's sha256 equal to the items' record and its t_index equal to the load; failing input
        T_0's file replaced by T_1's. Mode scale_other_load_sha.
    scale_validity: s_P(T_15) > 0 for every case and the valid share at every load from T_9 on >= 0.90 (SPEC8's line); failing input the first
        case's s_P(T_15) set to 0. Mode validity_zeroed.
    null_power: E1's within-set shuffled-dates null 95th percentile in (0.1, 0.5); failing input (computed every time) the observed dates shuffled,
        which must land inside the null. Mode nullpower_dates_observed_shuffled reads E1 on those dates; it must not fire.
    case_count: >= 40 live cases on >= 20 neurons; failing input the first 39 live cases. Mode cases_under_floor.
Rules (§6), on live cases; bootstrap over neurons 2,000 draws seed 0 (verdict.boot); one numpy default_rng(0) consumed in this order: the shuffled
births, the shuffled rate pairs, E1's null (2,000 permutations of t_b among the cases with a break), E4's null.
    E1: break(log J/O*, 1) as verdict_birthobject.break_of on its entering checkpoints; share with |break - t_b| <= 1. Three readings, as SPEC8's
        verdict (verdict_birthobject.e1_read): interval wholly above the null's p95 (lo > p95) -> "holds"; wholly below (hi <= p95, SPEC8's "at or
        below") -> "refuted"; containing p95 -> "not separated".
    gain (§2's sign rule): on the entering checkpoints (valid, mean O* > 0), two-step gains on pairs where both J/O* values are positive;
        log gain into t_b (t_b - 2 to t_b) minus the median of the case's other two-step log gains, reported as its exp; cases with J/O*(t_b - 2) <= 0
        excluded and counted (also counted: J/O*(t_b) <= 0, t_b or t_b - 2 not entering, no other gain). Median over cases; interval wholly above 1
        (lo > 1) -> "holds"; wholly below 1 (hi < 1) -> "refuted"; containing 1 -> "not separated".
    H_token-event (the hypothesis reading): "not refuted" only when E1 holds and the gain's interval lies wholly above 1; "refuted" when E1 is
        refuted or the gain's interval lies wholly below 1; "cannot be read" when E1 or the gain cannot be read and neither refutes; otherwise "not
        separated". H_context-event, H_same and H_artifact read the rules' `fires` (lo above the line) as before.
    E2 (seed-free): jump times as verdict_birthobject.jump_times (c_x = aP / g_l); cases with >= 6 J and >= 6 O* contexts with a jump; J's concentration
        minus the mean over 2,000 draws of the concentration of 3 J + 3 O* jump times (per case default_rng(crc32(job)), the read's construction,
        read_checks.py item 1); mean over cases; interval above 0: H_context-event not refuted; otherwise refuted.
Reported, no rule: E3 and E4 as SPEC8; the deeper comparison (E1 with its own within-set null, gain and E2 of SPEC5's 240 live cases by the same
functions from SPEC5's bank results/dating/1 with amend5b's scales and SPEC8's g_l; layer-31 cases have no g_l and leave E2, counted); the
per-context locking share (J's contexts jumping within one step of t_b minus O*'s, read_checks.py item 3); the calendar-matched percentile
(read_checks.py item 2); the birth distribution against the third set's low-layer stratum; J/O* aligned to t_b; the clusterer's calls; the yield.
The clusterer's re-ask rate (the §7 row): (rows of <clusterer-dir>/explain/responses/llc-clusterer-s0.rejected.jsonl + rows of ...-s1.rejected.jsonl
+ the integer `withheld` of <clusterer-dir>/reasks.json) / the requests (2 per pole of the poles file: 256 on the real poles file). A missing
rejected file counts 0; a missing reasks.json is an error. Only the rejected files' non-empty lines are counted; their contents are not parsed.
Under a failing-input flag the outputs go to <out>/failing_input_<mode>/ and the deeper comparison is skipped.
Exit: 0 every gate passed; 4 a gate failed (rules "not read"); 5 the bank is incomplete; under a failing-input flag 1 when its target fails as it
must, 3 when it does not (the verdict cannot fail on that input: broken).
"""
import argparse
import collections
import json
import pathlib
import sys
import zlib

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import build_items_lowlayer as BL  # noqa: E402  (known_record)
import verdict as V  # noqa: E402  (boot, readable)
import verdict2 as V2  # noqa: E402  (gate)
import verdict_birthobject as VB  # noqa: E402  (entering_log_jo, break_of, rate_pairs, jump_times, conc_of, e1_null, e4_null, e4_read, mean_of)
import verdict_dating as VD  # noqa: E402  (a_of, valid_of, share, med_finite, d2_verdict)
from verdict import REPO, rel, sha256  # noqa: E402

TS = list(range(16))
N_DRAW, SEED = V.N_BOOT, V.SEED
KNOWN_H_TOL, ROUTE_TOL, ID_P_TOL, ID_FAIL = 0.02, 0.02, 1e-5, 1e-5
VALID_FROM, VALID_SHARE = 9, 0.90
NULL_LO, NULL_HI = 0.1, 0.5
MIN_CASES, MIN_NEURONS, MIN_CTX, N_MIX = 40, 20, 6, 2000
MODES = ("known_prev_load", "known_next_load", "identity_layer_above", "completeness_minus_one", "routes_disagree", "clusterer_missing_sample",
         "dating_next_q999", "scale_other_load_sha", "validity_zeroed", "nullpower_dates_observed_shuffled", "cases_under_floor")
TARGET = {"known_prev_load": "known_harvest", "known_next_load": "known_instrument", "identity_layer_above": "capture_identity",
          "completeness_minus_one": "completeness t00", "routes_disagree": "routes", "clusterer_missing_sample": "clusterer", "dating_next_q999": "dating_known",
          "scale_other_load_sha": "global_scale", "validity_zeroed": "scale_validity", "cases_under_floor": "case_count"}
TABLE7 = """| quantity | predicted | refuted if |
|---|---|---|
| qualifying cases; neurons | 85 [60, 115]; 45 [30, 58] | under 40 cases (the floor) |
| births at T_12 or T_13, share | 0.55 [0.40, 0.70] | outside [0.2, 0.9] |
| E1 share; within-set null 95th percentile | 0.40 [0.28, 0.52]; 0.36 | share outside [0.1, 0.7] |
| gain into t_b over elsewhere (sign rule) | 1.10 [0.90, 1.40] | outside [0.6, 2.5] |
| E2 seed-free difference | 0.07 [0.00, 0.14] | outside [−0.1, 0.3] |
| per-context locking share | 0.22 [0.14, 0.32] | outside [0.05, 0.6] |
| clusterer re-asks per request | 0.17 [0.05, 0.35] | over 0.6 |
| GPU hours (16 loads) | 2.5 [1.5, 4.0] | over 6 |"""                                   # SPEC12 §7, verbatim (asserted)
PRED_KEYS = ("yield", "late_births", "E1", "gain", "E2", "locking", "reasks", "gpu")
GRID_ROWS = ["| E1 | | |", "| gain | | |", "| E2 | | |", "| gates | | |", "| yield | | |", "| GPU hours | | |"]   # §10, verbatim (asserted)


def stop(missing: list):
    print("LOWLAYER_BANK_INCOMPLETE: the bank lacks what SPEC12 names; nothing is computed or written.", file=sys.stderr)
    for x in missing[:40]:
        print("  missing:", x, file=sys.stderr)
    sys.exit(5)


def rel_diff(x, b) -> float:
    x, b = np.asarray(x, np.float64), np.asarray(b, np.float64)
    return float(np.median(np.abs(x - b) / np.abs(b)))


# ------------------------------------------------------------------------------------------ per-case readouts, one code for both sets
def base(c: dict) -> dict:
    return {"job": c["job"], "neuron": c["pole"][:-1], "pole": c["pole"], "layer": c["layer"], "birth": c["birth"]}


def jo_of(c: dict) -> dict:
    """J/O* on SPEC8's entering checkpoints for the gain and the calendar: valid and mean O* > 0."""
    return {t: c["mJ"][t] / c["mO"][t] for t in TS if c["valid"][t] and c["mO"][t] > 0}


def gain_row(c: dict) -> dict:
    """§2's sign rule on log J/O*; returns the row with `ratio` or with `excluded` naming why."""
    j, b = jo_of(c), c["birth"]
    if b not in j or b - 2 not in j:
        return {**base(c), "excluded": "t_b or t_b - 2 not entering"}
    if j[b - 2] <= 0:
        return {**base(c), "excluded": "J/O*(t_b - 2) <= 0"}
    if j[b] <= 0:
        return {**base(c), "excluded": "J/O*(t_b) <= 0"}
    other = [np.log(j[t + 2] / j[t]) for t in range(14) if t in j and t + 2 in j and t + 2 != b and j[t] > 0 and j[t + 2] > 0]
    if not other:
        return {**base(c), "excluded": "no other two-step gain"}
    lg = float(np.log(j[b] / j[b - 2]))
    return {**base(c), "gain": float(np.exp(lg)), "gain_elsewhere": float(np.exp(np.median(other))), "ratio": float(np.exp(lg - np.median(other)))}


def e2_row(c: dict):
    jJ, jO = VB.jump_times(c["AJ"], c["g"], c["valid"]), VB.jump_times(c["AO"], c["g"], c["valid"])
    if len(jJ) < MIN_CTX or len(jO) < MIN_CTX:
        return None
    g = np.random.default_rng(zlib.crc32(c["job"].encode()))
    mix = [VB.conc_of([jJ[x] for x in g.choice(len(jJ), 3, replace=False)] + [jO[x] for x in g.choice(len(jO), 3, replace=False)]) for _ in range(N_MIX)]
    cJ, cM = VB.conc_of(jJ), float(np.mean(mix))
    pJ, pO = float(np.mean(np.abs(np.array(jJ) - c["birth"]) <= 1)), float(np.mean(np.abs(np.array(jO) - c["birth"]) <= 1))
    return {**base(c), "jumps_J": jJ, "jumps_O": jO, "conc": cJ, "concMix": cM, "concO": VB.conc_of(jO), "diff": cJ - cM, "pJ": pJ, "pO": pO, "lock": pJ - pO}


def readouts(cs: list, logx: dict) -> dict:
    r1, r4 = [], []
    for c in cs:
        f = VB.entering_log_jo(c["mJ"], c["mO"], c["valid"])
        tb_ = VB.break_of(f)
        if tb_ is not None:
            r1.append({**base(c), "t_break": tb_})
        rates = VB.rate_pairs(f, logx)
        if rates:
            r4.append({**base(c), "t_rate": max(rates, key=rates.get), "pairs": sorted(rates)})
    gains = [gain_row(c) for c in cs]
    e2 = [r for r in (e2_row(c) for c in cs if c["g"] is not None) if r is not None]
    return {"r1": r1, "r4": r4, "gains": gains, "e2": e2, "n_no_g": sum(c["g"] is None for c in cs)}


def e1_read(r1: list, births: dict, null_p95: float, art) -> dict:
    rs = [dict(r, e1=abs(r["t_break"] - births[r["job"]]) <= 1) for r in r1]
    b = V.boot(rs, VD.share("e1"), art)
    if not V.readable(b):
        return {**b, "null_p95": null_p95, "fires": False, "reading": "cannot be read", "verdict": "cannot be read"}
    fires = b["lo"] > null_p95
    reading = "holds" if fires else "refuted" if b["hi"] <= null_p95 else "not separated"
    v = {"holds": "holds: H_token-event's first clause (interval wholly above the null's p95)",
         "refuted": "refuted: H_token-event refuted (interval at or below the null's p95)",
         "not separated": "not separated (interval contains the null's p95)"}[reading]
    return {**b, "null_p95": null_p95, "fires": bool(fires), "reading": reading, "verdict": v, "n_within1": int(sum(r["e1"] for r in rs))}


def gain_read(gains: list, art) -> dict:
    ok = [r for r in gains if "ratio" in r]
    b = V.boot(ok, VD.med_finite("ratio"), art)
    fires = V.readable(b) and b["lo"] > 1
    reading = "cannot be read" if not V.readable(b) else "holds" if fires else "refuted" if b["hi"] < 1 else "not separated"
    v = {"cannot be read": "cannot be read", "holds": "holds: H_token-event's second clause (interval wholly above 1)",
         "refuted": "refuted: H_token-event refuted (interval wholly below 1)", "not separated": "not separated (interval contains 1)"}[reading]
    return {**b, "fires": bool(fires), "reading": reading, "verdict": v, "n_entered": len(ok),
            "excluded": dict(collections.Counter(r["excluded"] for r in gains if "excluded" in r))}


def e2_read(rows: list, art) -> dict:
    d = V.boot(rows, VB.mean_of("diff"), art)
    fires = V.readable(d) and d["lo"] > 0
    return {**d, "concentration_J": V.boot(rows, VB.mean_of("conc"), art), "concentration_mixed_seed_free": V.boot(rows, VB.mean_of("concMix"), art),
            "fires": bool(fires), "n_cases": len(rows), "verdict": "cannot be read" if not V.readable(d) else
            "H_context-event not refuted" if fires else "H_context-event refuted"}


def calendar(cs: list, art) -> dict:
    """read_checks.py item 2: each case's J/O* change into t_b ranked among the same calendar pair's change in cases born at least 3 steps away."""
    jo = {c["job"]: jo_of(c) for c in cs}
    rows = []
    for c in cs:
        b, j = c["birth"], jo[c["job"]]
        if not (b in j and b - 2 in j):
            continue
        own = j[b] - j[b - 2]
        oth = np.array([jo[x["job"]][b] - jo[x["job"]][b - 2] for x in cs if x is not c and abs(x["birth"] - b) >= 3 and b in jo[x["job"]] and b - 2 in jo[x["job"]]])
        if len(oth) >= 5:
            rows.append({**base(c), "pct": float(np.mean(oth < own) + 0.5 * np.mean(oth == own))})
    return V.boot(rows, VB.mean_of("pct"), art)


# ------------------------------------------------------------------------------------------ the SPEC5 comparison
def spec5_cases(a, G: np.ndarray) -> list:
    v = json.loads(pathlib.Path(a.spec5_verdict).read_text())
    run = pathlib.Path(a.spec5_run)
    M = {t: json.loads((run / f"t{t:02d}" / "metrics.json").read_text()) for t in TS}
    cs = []
    for c in v["cases"]:
        if not c["live"]:
            continue
        AJ, AO = [], []
        for t in TS:
            r = M[t]["cases"][c["job"]]
            z = np.load(run / f"t{t:02d}" / r["path"])
            assert str(z["t"]) == f"T_{t}" and str(z["pole"]) == c["pole"], (c["job"], t)
            aP, side = VD.a_of(z, c["pole"]), np.asarray(z["side"])
            AJ.append(aP[side == "J"])
            AO.append(aP[side == "O"])
            assert VD.close(AJ[-1].mean(), c["mean_J"][t]) and VD.close(AO[-1].mean(), c["mean_O"][t]), (c["job"], t, "side means differ from SPEC5's verdict")
        L = int(c["layer"])
        cs.append({"job": c["job"], "pole": c["pole"], "layer": L, "birth": int(c["birth"]), "mJ": np.array(c["mean_J"]), "mO": np.array(c["mean_O"]),
                   "valid": np.array(c["valid"], bool), "AJ": np.array(AJ), "AO": np.array(AO), "g": G[:, L] if L < G.shape[1] else None, "set": c["set"]})
    return cs


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--poles", default=str(BL.POLES))
    ap.add_argument("--clusters", default=None, help="default: the items' record")
    ap.add_argument("--calls", default=None, help="calls.jsonl of the clusterer (default: beside clusters.jsonl, if present)")
    ap.add_argument("--clusterer-dir", default=str(REPO / "studies/reuse/results/lowlayer/clusters"),
                    help="explain/responses/llc-clusterer-s{0,1}.rejected.jsonl (missing: 0) and reasks.json (required) for the re-ask rate")
    ap.add_argument("--spec", default=str(REPO / "studies/reuse/SPEC12_lowlayer.md"))
    ap.add_argument("--spec8-items", default=str(REPO / "studies/reuse/inputs/birthobject_items.json"))
    ap.add_argument("--spec5-verdict", default=str(REPO / "studies/reuse/results/dating/amend5b/verdict_dating.json"))
    ap.add_argument("--spec5-run", default=str(REPO / "studies/reuse/results/dating/1"))
    ap.add_argument("--tokens", default=str(REPO / "infra/pg/olmo3_tokens.json"))
    ap.add_argument("--gpu-hours", type=float, default=None, help="billed GPU hours of the capture (else the job's wall time)")
    ap.add_argument("--failing-input", choices=MODES, default=None)
    return ap


def main():
    a = parser().parse_args()
    mode = a.failing_input
    out = pathlib.Path(a.out) / f"failing_input_{mode}" if mode else pathlib.Path(a.out)
    spec = pathlib.Path(a.spec).read_text()
    assert TABLE7 in spec, "SPEC12 §7 table not found verbatim"
    for row in GRID_ROWS:
        assert row in spec, ("SPEC12 §10 row not found verbatim", row)
    items = json.loads(pathlib.Path(a.items).read_text())
    poles_file = json.loads(pathlib.Path(a.poles).read_text())
    poles_sha = sha256(a.poles)
    assert items["sources"]["poles_file"]["sha256"] == poles_sha, "the items were built from another poles file"
    run = pathlib.Path(a.run)
    allp = poles_file["known"] + poles_file["poles"]

    # ------------------------------------------------------------------------ the bank (exit 5)
    miss, M = [], {}
    for t in TS:
        d = run / f"t{t:02d}"
        if not (d / "metrics.json").exists():
            miss.append(f"{rel(d)}/metrics.json")
            continue
        m = json.loads((d / "metrics.json").read_text())
        if m.get("status") != "done" or m.get("t") != f"T_{t}" or m.get("items_sha256") != poles_sha:
            miss.append(f"{rel(d)}/metrics.json: status {m.get('status')}, t {m.get('t')}, items_sha256 {str(m.get('items_sha256'))[:12]}")
        M[t] = m
        miss += [f"{rel(d)}/lowlayer/{p['pole']}.npz" for p in allp if not (d / "lowlayer" / f"{p['pole']}.npz").exists()]
    if miss:
        stop(miss)
    hw, win = M[15]["harvest_window"], M[15]["window"]
    assert all(M[t]["harvest_window"] == hw and M[t]["window"] == win for t in TS), "the windows differ between loads"
    AH, AP, bad = {}, {}, collections.defaultdict(list)
    for p in allp:
        AH[p["pole"]], AP[p["pole"]] = np.zeros((16, len(p["tok"]))), np.zeros((16, len(p["tok"])))
        for t in TS:
            z = np.load(run / f"t{t:02d}" / "lowlayer" / f"{p['pole']}.npz")
            ok = str(z["t"]) == f"T_{t}" and str(z["pole"]) == p["pole"] and np.array_equal(z["tok"], p["tok"]) and np.array_equal(z["doc"], p["doc"])
            AH[p["pole"]][t], AP[p["pole"]][t] = z["a_h"].astype(np.float64), VD.a_of(z, p["pole"])
            if not (ok and np.isfinite(AH[p["pole"]][t]).all() and np.isfinite(AP[p["pole"]][t]).all()):
                bad[t].append(p["pole"])
    art_npz = [rel(run) + "/t<nn>/lowlayer/*.npz"]
    art_m = [rel(run) + "/t<nn>/metrics.json"]

    # ------------------------------------------------------------------------ cases
    cases = items["cases"]
    pole_rec = {p["pole"]: p for p in poles_file["poles"]}
    bg_rec = items["sources"]["spec8_background"]
    G = np.array([json.loads((REPO / bg_rec[f"T_{t}"]["path"]).read_text())["abar_abs_median_by_layer"] for t in TS])      # [16, n_layers]
    S = np.array([[float(np.median(AP[c["pole"]][t])) for t in TS] for c in cases]) if cases else np.zeros((0, 16))
    for i, c in enumerate(cases):
        assert [c["s_P"][f"T_{t}"] for t in TS] == S[i].tolist(), (c["job"], "the items' s_P is not the bank's median aP")
        assert c["scale_tok"] == pole_rec[c["pole"]]["tok"], c["job"]
    if mode == "validity_zeroed":
        S[0, 15] = 0.0
    VALID = VD.valid_of(S) if cases else np.zeros((0, 16), bool)
    cs = []
    for i, c in enumerate(cases):
        A = AP[c["pole"]]
        AJ, AO = A[:, c["J_ranks"]], A[:, c["O_ranks"]]
        cs.append({**{k: c[k] for k in ("job", "pole", "layer", "birth")}, "mJ": AJ.mean(1), "mO": AO.mean(1), "valid": VALID[i], "AJ": AJ, "AO": AO,
                   "g": G[:, c["layer"]], "S": S[i]})
    live = [c for c in cs if c["valid"][c["birth"]] and c["mO"][c["birth"]] > 0]
    tok = json.loads(pathlib.Path(a.tokens).read_text())
    logx = {k: float(np.log(g["step"])) for k, g in enumerate(tok["grid"]) if g["step"] > 0}
    if mode == "cases_under_floor":
        live = live[:MIN_CASES - 1]
    births = {c["job"]: c["birth"] for c in cs}
    R = readouts(live, logx)
    r1, r4 = R["r1"], R["r4"]
    rng = np.random.default_rng(SEED)
    births_shuf = dict(zip([r["job"] for r in r1], rng.permutation([births[r["job"]] for r in r1]).tolist())) if r1 else {}
    rate_shuf = {r["job"]: r["pairs"][rng.integers(len(r["pairs"]))] for r in r4}
    n1 = VB.e1_null(r1, births, rng) if r1 else np.array([np.nan])
    n4 = VB.e4_null(r4, rng) if r4 else np.array([np.nan])
    p95_1, p95_4 = float(np.percentile(n1, 95)), float(np.percentile(n4, 95))

    # ------------------------------------------------------------------------ gates
    gates = {}
    for t in TS:
        nn, m = f"t{t:02d}", M[t]
        ks = poles_file["known"]
        x = np.concatenate([AH[k["pole"]][t] for k in ks])
        wrong = f"T_{t - 1}" if t > 0 else "T_1"
        own, fi = rel_diff(x, np.concatenate([k["a_bank"][f"T_{t}"] for k in ks])), rel_diff(x, np.concatenate([k["a_bank"][wrong] for k in ks]))
        assert np.isclose(own, m["known_harvest"]["median_rel_diff"], rtol=1e-6, atol=1e-12), (nn, own, m["known_harvest"]["median_rel_diff"])
        v = fi if mode == "known_prev_load" else own
        gates[f"known_harvest {nn}"] = V2.gate(v, v <= KNOWN_H_TOL and m["known_harvest"]["pass"], fi, fi > KNOWN_H_TOL, f"exemplar_a at {wrong}", 0.0,
                                               "the bank against itself", art_npz, tol=KNOWN_H_TOL, n_contexts=int(len(x)))
        if t == 15:
            ps = poles_file["poles"]
            x = np.concatenate([AH[p["pole"]][15] for p in ps])
            own, fi = rel_diff(x, np.concatenate([p["a"] for p in ps])), rel_diff(x, np.concatenate([p["a"][::-1] for p in ps]))
            assert np.isclose(own, m["known_harvest_new_T15"]["median_rel_diff"], rtol=1e-6, atol=1e-12), (own, m["known_harvest_new_T15"])
            v = fi if mode == "known_prev_load" else own
            gates["known_harvest_new t15"] = V2.gate(v, v <= KNOWN_H_TOL, fi, fi > KNOWN_H_TOL, "topk.a in reversed rank order", 0.0, "the bank against itself",
                                                     art_npz, tol=KNOWN_H_TOL, n_contexts=int(len(x)))
        ki = m["known_instrument"]
        if ki.get("n_cases", 0) == 0:
            gates[f"known_instrument {nn}"] = V2.gate(None, False, None, False, "the next load's bank", 0.0, "no case", art_m, note="no known pole with a SPEC8 case")
        else:
            v = ki["failing_input_median_rel_diff"] if mode == "known_next_load" else ki["median_rel_diff"]
            gates[f"known_instrument {nn}"] = V2.gate(v, v <= ki["tol"], ki["failing_input_median_rel_diff"], ki["failing_input_failed"], ki["failing_input"], 0.0,
                                                      "the bank against itself", art_m, tol=ki["tol"], n_cases=ki["n_cases"])
        ci = m["capture_identity"]
        vh, vp = ((ci["a_h"]["failing_input_max_abs_diff"], ci["a_P"]["failing_input_max_abs_diff"]) if mode == "identity_layer_above"
                  else (ci["a_h"]["max_abs_diff"], ci["a_P"]["max_abs_diff"]))
        fih, fip = ci["a_h"]["failing_input_max_abs_diff"], ci["a_P"]["failing_input_max_abs_diff"]
        gates[f"capture_identity {nn}"] = V2.gate({"a_h": vh, "a_P": vp}, vh == 0.0 and vp < ID_P_TOL, {"a_h": fih, "a_P": fip}, fih > ID_FAIL and fip > ID_FAIL,
                                                  ci["failing_input"], 0.0, "a capture against itself", art_m, pole=ci["pole"])
        drop = [poles_file["poles"][0]["pole"]] if t == 0 else []
        n_bad = len(bad[t]) + (len(drop) if mode == "completeness_minus_one" else 0)
        gates[f"completeness {nn}"] = V2.gate({"poles_expected": len(allp), "poles_bad_or_missing": n_bad}, n_bad == 0 and m["completeness"]["pass"],
                                              {"poles_bad_or_missing": len(bad[t]) + 1}, True, "the first new pole's npz left out", 0, "the bank as read",
                                              art_npz, job_record_pass=m["completeness"]["pass"])
    same = {}
    med_r, med_f, med_far = {}, {}, {}
    for t in TS:
        x, xf, far = [], [], []
        for p in allp:
            sg = 1.0 if p["sign"] == "+" else -1.0
            m_ = np.asarray(p["tok"]) % hw <= win - 1
            ah, ap = sg * AH[p["pole"]][t], AP[p["pole"]][t]
            x.append((ap[m_], ah[m_]))
            far.append(np.abs(ap[~m_] - ah[~m_]) / np.abs(ah[~m_]))
        xa, ha = np.concatenate([u for u, _ in x]), np.concatenate([h for _, h in x])
        med_r[f"T_{t}"], med_f[f"T_{t}"] = rel_diff(xa, ha), rel_diff(1.1 * xa, ha)
        far = np.concatenate(far)
        med_far[f"T_{t}"] = float(np.median(far)) if len(far) else None
        same[t] = int(len(xa))
    v = max(med_f.values()) if mode == "routes_disagree" else max(med_r.values())
    gates["routes"] = V2.gate(v, v <= ROUTE_TOL, min(med_f.values()), min(med_f.values()) > ROUTE_TOL, "aP scaled by 1.1 on those positions (smallest over loads)",
                              0.0, "aP against itself", art_npz, tol=ROUTE_TOL, per_load=med_r, n_positions_per_load=same[15],
                              rule=f"tok mod {hw} <= {win - 1}: both routes see the same tokens", reported_far_positions_median=med_far)
    clusters_path = pathlib.Path(a.clusters) if a.clusters else REPO / items["sources"]["clusters"]["path"]
    crow = [json.loads(x) for x in clusters_path.read_text().split("\n") if x.strip()]

    def clusterer_check(rows):
        viol, by = [], collections.defaultdict(dict)
        for r in rows:
            by[r["pole"]][r["sample"]] = r
        declined = sorted(p for p, s in by.items() if any("declined" in x for x in s.values()))
        for p in poles_file["poles"]:
            pid = p["pole"]
            if pid in declined:
                continue
            if set(by.get(pid, {})) != {0, 1}:
                viol.append(f"{pid}: samples {sorted(by.get(pid, {}))}")
                continue
            dn = {r for r in range(len(p["tok"])) if p["g"][r] < 0 and p["u"][r] < 0}
            for s, r in by[pid].items():
                cl = r["clusters"]
                ranks = sorted(x for c in cl for x in c["exemplar_ranks"])
                echo = [set(c["exemplar_ranks"]) for c in cl if c["echo"]]
                if [c["c"] for c in cl] != list(range(len(cl))) or ranks != list(range(len(p["tok"]))):
                    viol.append(f"{pid} s{s}: not a partition of ranks 0..{len(p['tok']) - 1}")
                if (echo != [dn]) if dn else echo:
                    viol.append(f"{pid} s{s}: echo cluster is not the double-negative ranks")
        return {"poles_answered": len(poles_file["poles"]) - len(declined), "poles_declined": len(declined), "violations": viol}
    cc = clusterer_check(crow)
    first = next(p["pole"] for p in poles_file["poles"] if not any("declined" in r for r in crow if r["pole"] == p["pole"]))
    cfi = clusterer_check([r for r in crow if not (r["pole"] == first and r["sample"] == 1)])
    cv = cfi if mode == "clusterer_missing_sample" else cc
    gates["clusterer"] = V2.gate({"violations": len(cv["violations"]), "poles_declined": cv["poles_declined"]}, not cv["violations"], {"violations": len(cfi["violations"])},
                                 bool(cfi["violations"]), f"{first}'s sample 1 left out", 0, "the answers as collected", [rel(clusters_path)],
                                 violations=cv["violations"][:20], poles_answered=cv["poles_answered"])
    krec = items["dating_known"]
    k = BL.known_record()
    for key in ("mismatch_birth", "mismatch_late_primary", "n_clusters_compared"):
        assert k["own"][key] == krec["own"][key], ("the dating known number re-run differs from the items' record", key)
    assert k["failing_input"]["mismatch_birth"] == krec["failing_input"]["mismatch_birth"], "the known number's failing input differs from the record"
    kf = k["failing_input"]["mismatch_birth"] + k["failing_input"]["mismatch_late_primary"]
    kv = kf if mode == "dating_next_q999" else k["own"]["mismatch_birth"] + k["own"]["mismatch_late_primary"]
    gates["dating_known"] = V2.gate(kv, kv == 0, k["failing_input"]["mismatch_birth"], k["failing_input"]["mismatch_birth"] >= 1, "q999 of the next checkpoint (T_15: T_14)",
                                    0, "q2_clusters.jsonl against itself", [k["sources"][x]["path"] for x in k["sources"]], n_clusters=k["own"]["n_clusters_compared"],
                                    n_poles=k["own"]["n_dated_poles"], heads=k["heads"])

    def scale_check(sub: dict) -> dict:
        ok_sha, ok_t, gpos = [], [], []
        for t in TS:
            pth = REPO / bg_rec[sub.get(f"T_{t}", f"T_{t}")]["path"]
            ok_sha.append(sha256(pth) == bg_rec[f"T_{t}"]["sha256"])
            b = json.loads(pth.read_text())
            ok_t.append(b["t_index"] == t)
            gpos.append(min(b["abar_abs_median_by_layer"][:4]) > 0)
        return {"sha_mismatch": [f"T_{t}" for t in TS if not ok_sha[t]], "t_index_mismatch": [f"T_{t}" for t in TS if not ok_t[t]], "g_nonpositive": [f"T_{t}" for t in TS if not gpos[t]]}
    sc, scf = scale_check({}), scale_check({"T_0": "T_1"})
    sv = scf if mode == "scale_other_load_sha" else sc
    gates["global_scale"] = V2.gate(sv, not any(sv.values()), scf, bool(scf["sha_mismatch"]), "T_0's background.json replaced by T_1's", sc if not any(sc.values()) else None,
                                    "each file against its own record", [bg_rec[f"T_{t}"]["path"] for t in TS], g_min_layers_0_3=float(G[:, :4].min()))
    share_by_t = {f"T_{t}": float(VALID[:, t].mean()) if len(cases) else None for t in TS}
    late = [share_by_t[f"T_{t}"] for t in TS if t >= VALID_FROM]
    npos = int((S[:, 15] <= 0).sum()) if len(cases) else 0
    S0 = S.copy()
    if len(cases):
        S0[0, 15] = 0.0
    sval = {"n_nonpositive_T15": npos, f"min_valid_share_from_T{VALID_FROM}": min(late) if len(cases) else None}
    gates["scale_validity"] = V2.gate(sval, len(cases) > 0 and npos == 0 and min(late) >= VALID_SHARE, {"n_nonpositive_T15": int((S0[:, 15] <= 0).sum())},
                                      bool(len(cases)) and int((S0[:, 15] <= 0).sum()) > 0, "the first case's s_P(T_15) set to 0", None, "no identity value",
                                      art_npz, valid_share_by_t=share_by_t, line=VALID_SHARE)
    e1_sh = e1_read(r1, births_shuf, p95_1, art_npz)
    gates["null_power"] = V2.gate({"E1_null_p95": p95_1}, NULL_LO < p95_1 < NULL_HI, {"E1_shuffled_lo": e1_sh["lo"], "inside": not e1_sh["fires"]},
                                  not e1_sh["fires"], "the observed births shuffled, which must land inside the null", {"E1_share_break_at_every_tb": 1.0},
                                  "a break at every t_b gives share 1.0, above p95", art_npz, line=[NULL_LO, NULL_HI], n_E1=len(r1), E1_null_median=float(np.median(n1)))
    nn_live = len({c["pole"][:-1] for c in live})
    gates["case_count"] = V2.gate({"live": len(live), "neurons": nn_live}, len(live) >= MIN_CASES and nn_live >= MIN_NEURONS,
                                  {"live": min(len(live), MIN_CASES - 1)}, True, "the first 39 live cases", None, "no identity value", [rel(a.items)],
                                  line={"cases": MIN_CASES, "neurons": MIN_NEURONS}, n_cases=len(cases))
    failed = [k_ for k_, g in gates.items() if not g["ok"]]

    # ------------------------------------------------------------------------ rules (§6)
    art = art_npz + [bg_rec["T_15"]["path"]]
    rules = {}

    def rule(name, fn):
        rules[name] = {"verdict": "not read", "gates_failed": failed} if failed else fn()
    rule("E1", lambda: {**e1_read(r1, births_shuf if mode == "nullpower_dates_observed_shuffled" else births, p95_1, art), "n_cases": len(r1),
                        "n_live_without_break": len(live) - len(r1),
                        "break_minus_tb": dict(sorted(collections.Counter(r["t_break"] - births[r["job"]] for r in r1).items()))})
    rule("gain", lambda: gain_read(R["gains"], art))
    rule("E2", lambda: {**e2_read(R["e2"], art), "n_live_under_6": len(live) - len(R["e2"])})
    nr = lambda n: rules[n]["verdict"] == "not read"
    f_ = lambda n: (not nr(n)) and rules[n]["fires"]
    def token_event() -> str:
        e1, gn = rules["E1"]["reading"], rules["gain"]["reading"]
        if e1 == "holds" and gn == "holds":
            return "not refuted"
        if e1 == "refuted" or gn == "refuted":
            return "refuted"
        return "cannot be read" if "cannot be read" in (e1, gn) else "not separated"
    readings = ({"not read": failed} if failed else
                {"H_token-event": token_event(),
                 "H_context-event": "not refuted" if f_("E2") else "refuted",
                 "H_same": "refuted" if (f_("E1") or f_("gain") or f_("E2")) else "not refuted",
                 "H_artifact": "refuted" if (f_("E1") and f_("gain")) else "not refuted"})

    # ------------------------------------------------------------------------ reported, no rule
    rep = {"gates_failed": failed, "valid_share": share_by_t}
    if not failed or mode:
        e3 = []
        for c in live:
            b = c["birth"]
            if c["valid"][b] and c["valid"][b - 2]:
                e3.append({**base(c), "d2J": (c["mJ"][b] / c["g"][b]) / (c["mJ"][b - 2] / c["g"][b - 2]), "d2O": (c["mO"][b] / c["g"][b]) / (c["mO"][b - 2] / c["g"][b - 2])})
        bJ, bO = V.boot(e3, VD.med_finite("d2J"), art), V.boot(e3, VD.med_finite("d2O"), art)
        rep["E3"] = {"r_J_ratio": bJ, "r_O_ratio": bO, "form": VD.d2_verdict(bJ, bO).replace("H_old-decline", "H_old-decline-global"), "n_cases": len(e3)}
        rep["E4"] = {**VB.e4_read(r4, {r["job"]: r["t_rate"] for r in r4}, art, p95_4), "n_cases": len(r4)} if r4 else {"n_cases": 0}
        rep["per_context_locking"] = {"J_minus_O": V.boot(R["e2"], VB.mean_of("lock"), art), "J": V.boot(R["e2"], VB.mean_of("pJ"), art),
                                      "O": V.boot(R["e2"], VB.mean_of("pO"), art)}
        rep["calendar_percentile"] = calendar(live, art)
    third = [c for c in json.loads(pathlib.Path(a.spec8_items).read_text())["cases"] if c["layer"] <= 3]
    rep["births"] = {"new_live": {f"T_{t}": v for t, v in sorted(collections.Counter(c["birth"] for c in live).items())},
                     "new_all": {f"T_{t}": v for t, v in sorted(collections.Counter(c["birth"] for c in cases).items())},
                     "third_set_layers_0_3": {f"T_{t}": v for t, v in sorted(collections.Counter(c["birth"] for c in third).items())},
                     "share_T12_T13_new_live": float(np.mean([c["birth"] >= 12 for c in live])) if live else None,
                     "share_T12_T13_third_layers_0_3": float(np.mean([c["birth"] >= 12 for c in third]))}
    offs = list(range(-8, 4))
    rep["JO_aligned_to_tb"] = {o: {"median": float(np.median(v)) if (v := [jo_of(c)[c["birth"] + o] for c in live if c["birth"] + o in jo_of(c)]) else None, "n": len(v)}
                               for o in offs}
    calls = pathlib.Path(a.calls) if a.calls else clusters_path.parent / "calls.jsonl"
    if calls.exists():
        cl = [json.loads(x) for x in calls.read_text().split("\n") if x.strip()]
        ids = collections.Counter(x["id"] for x in cl)
        rep["clusterer_calls"] = {"path": rel(calls), "n_calls": len(cl), "n_requests": len(ids),
                                  "note": "calls.jsonl lists the accepted answers; the §7 re-ask row reads clusterer_reasks"}
    else:
        rep["clusterer_calls"] = {"path": rel(calls), "present": False}
    cdir = pathlib.Path(a.clusterer_dir)
    rj = {f"s{s_}": cdir / "explain" / "responses" / f"llc-clusterer-s{s_}.rejected.jsonl" for s_ in (0, 1)}
    n_rej = {k_: sum(1 for x in p_.read_text().split("\n") if x.strip()) if p_.exists() else 0 for k_, p_ in rj.items()}
    ra = cdir / "reasks.json"
    assert ra.exists(), f"{ra} is missing: the clusterer's withheld count is required for the re-ask rate"
    withheld = json.loads(ra.read_text())["withheld"]
    assert type(withheld) is int and withheld >= 0, ("reasks.json withheld must be a non-negative integer", withheld)
    n_req = 2 * len(poles_file["poles"])
    rep["clusterer_reasks"] = {"rejected_rows": n_rej, "rejected_present": {k_: p_.exists() for k_, p_ in rj.items()}, "withheld": withheld,
                               "n_requests": n_req, "reasks_per_request": (sum(n_rej.values()) + withheld) / n_req,
                               "paths": {**{k_: rel(p_) for k_, p_ in rj.items()}, "reasks": rel(ra)},
                               "rule": "(rows of the s0 and s1 rejected files + reasks.json withheld) / (2 requests per pole); a missing rejected file counts 0"}
    rep["yield"] = {k_: items["counts"][k_] for k_ in ("cases", "neurons_with_cases", "neurons_drawn", "yield_per_layer", "yield_per_neuron_distribution",
                                                       "poles_declined", "dropped_by_filter_overlapping")}
    wall = [M[t].get("download_and_corpus_s", 0) + M[t].get("load_s", 0) + M[t]["timing_s"].get("wall_after_load", float("nan")) for t in TS]
    rep["gpu_hours"] = {"billed": a.gpu_hours, "job_wall_hours": float(np.sum(wall)) / 3600 if all(np.isfinite(wall)) else None}
    if mode is None:
        cs5 = spec5_cases(a, G)
        R5 = readouts(cs5, logx)
        rng5 = np.random.default_rng(SEED)
        b5 = {c["job"]: c["birth"] for c in cs5}
        p5 = float(np.percentile(VB.e1_null(R5["r1"], b5, rng5), 95))
        art5 = [rel(a.spec5_run) + "/t<nn>/dating/*.npz", rel(a.spec5_verdict)]
        rep["deeper_SPEC5"] = {"E1": e1_read(R5["r1"], b5, p5, art5), "gain": gain_read(R5["gains"], art5), "E2": e2_read(R5["e2"], art5),
                               "per_context_locking": V.boot(R5["e2"], VB.mean_of("lock"), art5), "calendar_percentile": calendar(cs5, art5),
                               "n_live": len(cs5), "n_without_layer_scale": R5["n_no_g"], "n_neurons": len({c["pole"][:-1] for c in cs5})}

    # ------------------------------------------------------------------------ §7
    f3 = lambda x: "null" if x is None or not np.isfinite(x) else f"{x:.3f}"
    iv = lambda b: f"{f3(b['value'])} [{f3(b['lo'])}, {f3(b['hi'])}]"
    inside = lambda x, lo, hi: x is not None and np.isfinite(x) and lo <= x <= hi
    lnd = lambda x, lo, hi: "landed" if inside(x, lo, hi) else "refuted"
    rowsT = TABLE7.split("\n")[2:]

    def pred(key):
        if key in ("E1", "gain", "E2") and nr(key):
            return "not read", "not read: gates failed " + ", ".join(failed)
        if key == "yield":
            nc = items["counts"]["cases"]
            return f"{nc}; {items['counts']['neurons_with_cases']}", "refuted" if nc < MIN_CASES else "landed"
        if key == "late_births":
            x = rep["births"]["share_T12_T13_new_live"]
            return f3(x) + " (live cases)", lnd(x, 0.2, 0.9)
        if key == "E1":
            return f"{iv(rules['E1'])}; {f3(rules['E1']['null_p95'])}", lnd(rules["E1"]["value"], 0.1, 0.7)
        if key == "gain":
            return iv(rules["gain"]), lnd(rules["gain"]["value"], 0.6, 2.5)
        if key == "E2":
            return iv(rules["E2"]), lnd(rules["E2"]["value"], -0.1, 0.3)
        if key == "locking":
            if "per_context_locking" not in rep:
                return "not computed", "not read"
            b = rep["per_context_locking"]["J_minus_O"]
            return iv(b), lnd(b["value"], 0.05, 0.6)
        if key == "reasks":
            x = rep["clusterer_reasks"]["reasks_per_request"]
            return f3(x), "refuted" if x > 0.6 else "landed"
        h = a.gpu_hours if a.gpu_hours is not None else rep["gpu_hours"]["job_wall_hours"]
        return (f3(h) + (" billed" if a.gpu_hours is not None else " job wall"), "refuted" if h > 6 else "landed") if h is not None else ("absent", "not read")
    preds = [{"row": r, "observed": pred(k_)[0], "outcome": pred(k_)[1]} for k_, r in zip(PRED_KEYS, rowsT)]

    # ------------------------------------------------------------------------ outputs
    count = {"cases": len(cases), "live": len(live), "neurons_live": nn_live, "E1": len(r1), "E2": len(R["e2"]), "E4": len(r4),
             "gain_entered": sum("ratio" in r for r in R["gains"]), "loads": len(TS), "poles": len(allp)}
    res = {"inputs": {"run": rel(run), "items": rel(a.items), "items_sha256": sha256(a.items), "poles": rel(a.poles), "poles_sha256": poles_sha,
                      "spec": rel(a.spec), "failing_input_mode": mode, "n_draw": N_DRAW, "seed": SEED, "pg_git_sha": {f"T_{t}": M[t].get("pg_git_sha") for t in TS},
                      "device_name": {f"T_{t}": M[t].get("device_name") for t in TS}},
           "count": count, "gates": gates, "rules": rules, "readings": readings, "reported": rep, "predictions": preds,
           "cases": [{**base(c), "live": any(c is x for x in live), "mean_J": c["mJ"].tolist(), "mean_O": c["mO"].tolist(), "s_P": c["S"].tolist(),
                      "g_L": c["g"].tolist(), "valid": c["valid"].tolist()} for c in cs],
           "E1_rows": r1, "E2_rows": R["e2"], "gain_rows": R["gains"], "E4_rows": r4}
    out.mkdir(parents=True, exist_ok=True)
    enc = lambda x: int(x) if isinstance(x, (np.integer, np.bool_)) else float(x) if isinstance(x, np.floating) else x.tolist() if hasattr(x, "tolist") else str(x)
    (out / "verdict_lowlayer.json").write_text(json.dumps(res, indent=1, default=enc))
    (out / "GRID12.md").write_text(grid(res, rel(out / "verdict_lowlayer.json")))
    print(f"Cases {count['cases']}; live {count['live']} on {nn_live} neurons; E1 {count['E1']}, gain {count['gain_entered']}, E2 {count['E2']}, E4 {count['E4']}.")
    for name, g in gates.items():
        if not g["ok"] or not name.split()[0] in ("known_harvest", "known_instrument", "capture_identity", "completeness"):
            print(f"GATE {name}: value {json.dumps(g['value'], default=enc)}; failing input {json.dumps(g['failing_input']['value'], default=enc)} -> "
                  f"{'pass' if g['ok'] else 'FAIL'}{'' if g['pass'] else ' (value fails)'}{'' if g['failing_input_failed'] else ' (failing input did not fail)'}")
    print(f"GATES per load (known_harvest, known_instrument, capture_identity, completeness x 16 + known_harvest_new): "
          f"{sum(g['ok'] for n, g in gates.items() if n.split()[0] in ('known_harvest', 'known_harvest_new', 'known_instrument', 'capture_identity', 'completeness'))} pass")
    for name, r in rules.items():
        print(f"RULE {name}: " + ("not read: gates failed " + ", ".join(r["gates_failed"]) if r["verdict"] == "not read" else f"{iv(r)} -> {r['verdict']}"))
    print("READINGS", json.dumps(readings))
    for p in preds:
        print(f"PREDICTION {p['row']} observed {p['observed']} -> {p['outcome']}")
    if mode:
        if mode == "nullpower_dates_observed_shuffled":
            hit = {"E1": rules["E1"]["verdict"] != "not read" and not rules["E1"]["fires"]}
        else:
            tg = TARGET[mode]
            hit = {n: not g["ok"] for n, g in gates.items() if n == tg or n.startswith(tg + " ") or n.startswith(tg + "_new ")}
        if hit and all(hit.values()):
            print(f"FAILING_INPUT {mode}: {len(hit)} target(s) failed, as each must; gates failed: {failed}")
            sys.exit(1)
        print(f"FAILING_INPUT {mode}: did not happen: {', '.join(n for n, h in hit.items() if not h) or 'no target'}; the verdict cannot fail on this input, broken")
        sys.exit(3)
    if failed:
        print("VERDICT_LOWLAYER_GATES_FAILED:", ", ".join(failed))
        sys.exit(4)
    print("VERDICT_LOWLAYER_OK", rel(out / "verdict_lowlayer.json"))


def grid(r: dict, json_path: str) -> str:
    f3 = lambda x: "null" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.3f}"
    iv = lambda b: f"{f3(b['value'])} [{f3(b['lo'])}, {f3(b['hi'])}]"
    g, R, rep, mode = r["gates"], r["rules"], r["reported"], r["inputs"]["failing_input_mode"]
    nr = lambda n: R[n]["verdict"] == "not read"
    rv = lambda n: "not read (gates failed: " + ", ".join(R[n]["gates_failed"]) + ")" if nr(n) else R[n]["verdict"]
    y, gh = rep["yield"], rep["gpu_hours"]
    obs = {"E1": ("not read" if nr("E1") else f"{iv(R['E1'])} ({R['E1']['n_within1']} of {R['E1']['n_cases']}); within-set null p95 {f3(R['E1']['null_p95'])}", rv("E1")),
           "gain": ("not read" if nr("gain") else f"{iv(R['gain'])} ({R['gain']['n_entered']} cases; excluded {json.dumps(R['gain']['excluded'])})", rv("gain")),
           "E2": ("not read" if nr("E2") else f"{iv(R['E2'])}; J {iv(R['E2']['concentration_J'])}, mixed {iv(R['E2']['concentration_mixed_seed_free'])} ({R['E2']['n_cases']} cases)", rv("E2")),
           "gates": (f"{sum(x['ok'] for x in g.values())} of {len(g)} pass", "all pass" if all(x["ok"] for x in g.values()) else "FAIL: " + ", ".join(k for k, x in g.items() if not x["ok"])),
           "yield": (f"{y['cases']} cases on {y['neurons_with_cases']} of {y['neurons_drawn']} neurons; per layer {json.dumps(y['yield_per_layer'])}; {y['poles_declined']} poles declined",
                     r["predictions"][0]["outcome"]),
           "GPU hours": (f"{f3(gh['billed'])} billed" if gh["billed"] is not None else f"{f3(gh['job_wall_hours'])} job wall", r["predictions"][-1]["outcome"])}
    L = [f"# SPEC12 LOWLAYER verdict: §10 grid and §7 predictions{' (failing input: ' + mode + ')' if mode else ''}", "",
         f"Every number is in `{json_path}` with the artifact it was read from. Intervals: 95% percentile bootstrap over neurons, 2,000 draws, seed 0; "
         "the E1 null 2,000 permutations of t_b among this set's live cases.", "",
         "Rules. E1 reads three ways, as SPEC8's verdict: the interval wholly above the within-set null's p95 (lo > p95) -> holds; wholly below "
         "(hi <= p95) -> refuted; containing p95 -> not separated. The gain: wholly above 1 (lo > 1) -> holds; wholly below 1 (hi < 1) -> refuted; "
         "containing 1 -> not separated. H_token-event: not refuted only when E1 holds and the gain's interval lies wholly above 1; refuted when E1 "
         "is refuted or the gain's interval lies wholly below 1; cannot be read when E1 or the gain cannot be read and neither refutes; otherwise "
         "not separated.", "",
         f"Readings (§1): {json.dumps(r['readings'])}", "",
         "| rule | reading | outcome |", "|---|---|---|"]
    for row in GRID_ROWS:
        n = row.strip("|").split("|")[0].strip()
        L.append(f"| {n} | {obs[n][0]} | {obs[n][1]} |")
    L += ["", "| quantity | predicted | refuted if | observed | outcome |", "|---|---|---|---|---|"]
    for p in r["predictions"]:
        cells = [x.strip() for x in p["row"].strip("|").split("|")]
        L.append(f"| {cells[0]} | {cells[1]} | {cells[2]} | {p['observed']} | {p['outcome']} |")
    L += ["", "Reported, no rule:", ""]
    if "E3" in rep:
        L += [f"- E3 under g_l: r_J^g {iv(rep['E3']['r_J_ratio'])}, r_O^g {iv(rep['E3']['r_O_ratio'])} ({rep['E3']['form']}, {rep['E3']['n_cases']} cases).",
              f"- E4: {iv(rep['E4']) if rep['E4'].get('n_cases') else 'no case'}" + (f" at the pair from T_{rep['E4']['mode_pair_first_checkpoint']}; null p95 {f3(rep['E4']['null_p95'])}." if rep['E4'].get('n_cases') else "."),
              f"- Per-context locking (J within one step of t_b minus O*): {iv(rep['per_context_locking']['J_minus_O'])}; J {iv(rep['per_context_locking']['J'])}, O* {iv(rep['per_context_locking']['O'])}.",
              f"- Calendar-matched percentile of the change into t_b: {iv(rep['calendar_percentile'])} (0.5 under no birth locking)."]
    if "deeper_SPEC5" in rep:
        d = rep["deeper_SPEC5"]
        L += [f"- SPEC5's {d['n_live']} live cases (layers 4 to 31; {d['n_without_layer_scale']} without g_l leave E2): E1 {iv(d['E1'])} against its within-set p95 {f3(d['E1']['null_p95'])}; "
              f"gain {iv(d['gain'])}; E2 seed-free {iv(d['E2'])}; locking {iv(d['per_context_locking'])}; calendar {iv(d['calendar_percentile'])}."]
    b = rep["births"]
    L += [f"- Births, new live cases: {json.dumps(b['new_live'])}; third set layers 0 to 3: {json.dumps(b['third_set_layers_0_3'])}; share at T_12 or T_13 "
          f"{f3(b['share_T12_T13_new_live'])} against {f3(b['share_T12_T13_third_layers_0_3'])}.",
          "- J/O* aligned to t_b (median, n): " + ", ".join(f"{o:+d} {f3(x['median'])} ({x['n']})" for o, x in rep["JO_aligned_to_tb"].items()) + ".",
          f"- Clusterer calls: {json.dumps(rep['clusterer_calls'])}.",
          f"- Clusterer re-asks per request (§7 row): {f3(rep['clusterer_reasks']['reasks_per_request'])} = (rejected rows "
          f"{json.dumps(rep['clusterer_reasks']['rejected_rows'])} + withheld {rep['clusterer_reasks']['withheld']}) / {rep['clusterer_reasks']['n_requests']} requests.",
          f"- Yield per neuron (cases: neurons): {json.dumps(y['yield_per_neuron_distribution'])}; "
          f"dropped by filter: {json.dumps(y['dropped_by_filter_overlapping'])}.", ""]
    L += ["| gate | value | failing input | identity | ok |", "|---|---|---|---|---|"]
    js = lambda v: json.dumps(v) if isinstance(v, (dict, list)) else str(v)
    for n, x in g.items():
        L.append(f"| {n} | {js(x['value'])} | {x['failing_input']['input']}: {js(x['failing_input']['value'])} | {js(x['identity']['value'])} | {'pass' if x['ok'] else 'FAIL'} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
