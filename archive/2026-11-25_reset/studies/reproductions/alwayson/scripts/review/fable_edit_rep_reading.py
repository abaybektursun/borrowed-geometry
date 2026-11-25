"""ALWAYSON SPEC2, post-freeze amendment 2b: the exploratory rep-only reading (coordinator's script, no code shared with the job).

    python studies/reproductions/alwayson/scripts/review/fable_edit_rep_reading.py --run <job out dir> --out <json>

rep_a = the share of arm a's 200 answers whose generated ids contain a 10-gram at three equal-interval positions within
100 tokens (the banked flag, recomputed here and asserted equal). R_a^rep = rep_0 - rep_a, paired per problem. The gates of
the amendment: positive control R_1^rep >= 0.15 (failing input: A1's flags replaced by A0's, R = 0); room rep_0 >= 0.50
(failing input: every flag set to 0). Lines: E1 rho^rep = R_2^rep / R_1^rep against 0.5; E2 R_2^rep - R_3^rep against 0.05;
95% percentile bootstrap over problems, 2,000 draws, draws with R_1^rep = 0 dropped and counted; seeds 0 and 1 both reported.
Exploratory descriptives: the onset position of the first repeated 10-gram, the paired per-problem flag changes against A0,
and the rep share among cap-hit answers. Decides nothing pre-registered.
"""
import argparse
import json
import pathlib

import numpy as np

ARMS = ("A0", "A1", "A2", "A3", "A4")
PRED = {  # amendment 2b, written 09:10Z before any full-run number
    "rep_0": {"point": 0.70, "range": [0.50, 0.90]},
    "R_1_rep": {"point": 0.10, "range": [-0.10, 0.30]},
    "rho_rep": {"point": 0.1, "range": [-0.5, 0.6]},
}
PC_FLOOR, ROOM_FLOOR, E1_LINE, E2_LINE = 0.15, 0.50, 0.5, 0.05


def rep_onset(ids, n=10, times=3, window=100):
    """The first position p at which a 10-gram at p repeats at p + d and p + 2d with d < 100 inside the window; None if never."""
    L = len(ids)
    for p in range(L):
        for d in range(n, window):
            if p + (times - 1) * d + n > min(L, p + window):
                break
            g = ids[p:p + n]
            if all(ids[p + k * d:p + k * d + n] == g for k in range(1, times)):
                return p
    return None


def boot(rep, seed, n_boot):
    rng = np.random.default_rng(seed)
    n = len(rep["A0"])
    rho, e2, r, d24, q41, sh = [], [], {a: [] for a in ARMS[1:]}, [], [], {a: [] for a in ARMS}
    dropped = 0
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        s = {a: rep[a][idx].mean() for a in ARMS}
        for a in ARMS:
            sh[a].append(s[a])
        for a in ARMS[1:]:
            r[a].append(s["A0"] - s[a])
        r1, r2, r3, r4 = s["A0"] - s["A1"], s["A0"] - s["A2"], s["A0"] - s["A3"], s["A0"] - s["A4"]
        e2.append(r2 - r3); d24.append(r2 - r4)
        if r1 == 0:
            dropped += 1
            continue
        rho.append(r2 / r1); q41.append(r4 / r1)
    pct = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
    return {"seed": seed, "n_boot": n_boot, "rho_interval": pct(rho), "rho_draws_dropped_R1_zero": dropped,
            "e2_interval": pct(e2), "R_intervals": {a: pct(v) for a, v in r.items()}, "share_intervals": {a: pct(v) for a, v in sh.items()},
            "descriptive_R2_minus_R4_interval": pct(d24), "descriptive_R4_over_R1_interval": pct(q41)}


def line(point, lo, hi, cut):
    return "above" if lo > cut else "below" if hi < cut else "containing"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--out", required=True); ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    run = pathlib.Path(a.run)
    cap = json.load(open(run / "items_edit.json"))["decoding"]["max_new_tokens"]
    rows = {}
    for arm in ARMS:
        rows[arm] = sorted((json.loads(l) for l in open(run / "generations" / f"{arm}.jsonl")), key=lambda r: r["problem_index"])
        assert len(rows[arm]) == 200, (arm, len(rows[arm]))
        assert [r["problem_index"] for r in rows[arm]] == list(range(200)), arm
    uids = [r["unique_id"] for r in rows["A0"]]
    for arm in ARMS[1:]:
        assert [r["unique_id"] for r in rows[arm]] == uids, arm
    onset = {arm: [rep_onset(list(r["ids"])) for r in rows[arm]] for arm in ARMS}
    for arm in ARMS:
        mine = [o is not None for o in onset[arm]]
        bank = [bool(r["rep"]) for r in rows[arm]]
        assert mine == bank, f"{arm}: {sum(m != b for m, b in zip(mine, bank))} rep flags disagree with the bank"
    rep = {arm: np.array([r["rep"] for r in rows[arm]], float) for arm in ARMS}
    cap_hit = {arm: np.array([r["cap_hit"] for r in rows[arm]], bool) for arm in ARMS}
    share = {arm: float(rep[arm].mean()) for arm in ARMS}
    R = {arm: share["A0"] - share[arm] for arm in ARMS[1:]}
    rho = R["A2"] / R["A1"] if R["A1"] != 0 else None
    e2 = R["A2"] - R["A3"]
    boots = [boot(rep, s, a.n_boot) for s in (0, 1)]
    gates = {
        "positive_control": {"value": R["A1"], "floor": PC_FLOOR, "pass": R["A1"] >= PC_FLOOR,
                             "failing_input": "A1's flags replaced by A0's", "failing_input_value": 0.0, "failing_input_failed": not (0.0 >= PC_FLOOR)},
        "room": {"value": share["A0"], "floor": ROOM_FLOOR, "pass": share["A0"] >= ROOM_FLOOR,
                 "failing_input": "every flag set to 0", "failing_input_value": 0.0, "failing_input_failed": not (0.0 >= ROOM_FLOOR)},
    }
    gates_ok = all(g["pass"] and g["failing_input_failed"] for g in gates.values())
    rules = {}
    for b in boots:
        pos = line(rho, *b["rho_interval"], E1_LINE)
        e1 = {"rho": rho, "interval": b["rho_interval"], "line": E1_LINE, "position": pos,
              "reading": {"above": "H_contrast refuted (the always-on set carries the edit)", "below": "H_const refuted (it does not)", "containing": "not separated"}[pos]}
        pos2 = line(e2, *b["e2_interval"], E2_LINE)
        e2r = {"value": e2, "interval": b["e2_interval"], "line": E2_LINE, "position": pos2,
               "reading": {"above": "the always-on columns act beyond a random set of the same edit size", "below": "they do not", "containing": "not separated"}[pos2]}
        if not gates_ok:
            e1["reading"] = e2r["reading"] = "not read (a gate failed)"
        rules[f"seed{b['seed']}"] = {"E1": e1, "E2": e2r}
    inside = lambda v, k: bool(PRED[k]["range"][0] <= v <= PRED[k]["range"][1])
    predictions = {"rep_0": {**PRED["rep_0"], "observed": share["A0"], "inside_range": inside(share["A0"], "rep_0")},
                   "R_1_rep": {**PRED["R_1_rep"], "observed": R["A1"], "inside_range": inside(R["A1"], "R_1_rep")},
                   "rho_rep": {**PRED["rho_rep"], "observed": rho, "inside_range": inside(rho, "rho_rep") if rho is not None else None}}
    paired = {}
    for arm in ARMS[1:]:
        a0, aa = rep["A0"].astype(bool), rep[arm].astype(bool)
        paired[arm] = {"rep_in_A0_not_in_arm": int((a0 & ~aa).sum()), "rep_in_arm_not_in_A0": int((~a0 & aa).sum()),
                       "rep_in_both": int((a0 & aa).sum()), "rep_in_neither": int((~a0 & ~aa).sum())}
    descr = {}
    for arm in ARMS:
        on = np.array([o for o in onset[arm] if o is not None], float)
        descr[arm] = {"rep_share": share[arm], "n_rep": int(rep[arm].sum()),
                      "onset_median": float(np.median(on)) if len(on) else None,
                      "onset_quartiles": [float(np.percentile(on, 25)), float(np.percentile(on, 75))] if len(on) else None,
                      "onset_under_2048_share_of_all": float((on < 2048).sum() / 200),
                      "rep_share_among_cap_hit": float(rep[arm][cap_hit[arm]].mean()), "n_cap_hit": int(cap_hit[arm].sum())}
    out = {"status": "exploratory (post-freeze amendment 2b); decides nothing pre-registered", "run": str(run), "cap": cap,
           "rep_share": share, "R_rep": R, "rho_rep": rho, "e2_rep": e2, "gates": gates, "gates_ok": gates_ok,
           "descriptive_R2_minus_R4": R["A2"] - R["A4"], "descriptive_R4_over_R1": R["A4"] / R["A1"] if R["A1"] != 0 else None,
           "bootstraps": boots, "rules": rules, "predictions_amendment_2b": predictions, "paired_vs_A0": paired, "descriptives": descr}
    pathlib.Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("rep_share", "R_rep", "rho_rep", "e2_rep", "gates_ok")}, indent=None))
    for b in boots:
        print(f"seed {b['seed']}: rho {rho:.3f} {b['rho_interval']} (dropped {b['rho_draws_dropped_R1_zero']}); E2 {e2:.3f} {b['e2_interval']}; R {{{', '.join(f'{k}: {v[0]:.3f}..{v[1]:.3f}' for k, v in b['R_intervals'].items())}}}; "
              f"R2-R4 {out['descriptive_R2_minus_R4']:.3f} {b['descriptive_R2_minus_R4_interval']}; R4/R1 {out['descriptive_R4_over_R1']:.3f} {b['descriptive_R4_over_R1_interval']}")
    for s, r in rules.items():
        print(f"{s}: E1 {r['E1']['position']} -> {r['E1']['reading']}; E2 {r['E2']['position']} -> {r['E2']['reading']}")
    print("predictions:", json.dumps(predictions))
    print("paired:", json.dumps(paired))
    print("descriptives:", json.dumps(descr))
    print("REP_READING_OK", a.out)


if __name__ == "__main__":
    main()
