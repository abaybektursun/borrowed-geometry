"""ALWAYSON SPEC2 verdict (studies/reproductions/alwayson/SPEC2_edit.md §5-§7, §10). Offline, NumPy only; reads the job's output directory.

    python3 studies/reproductions/alwayson/scripts/verdict_edit.py --run <job out dir> --out studies/reproductions/alwayson/results/edit/1 [--gpu-hours H]
    failing inputs, each must make its gate fail (output under <out>/failing_input_<name>/):
        --failing-input known_swapped (known_number) | restore_edited (restore) | identity_editor (identity_forward) |
                        positive_base (positive_control) | room_zeroed (room) | detector_shuffled (detector) | completeness_199 (completeness)

Bank: metrics.json, items_edit.json (sha256 equal to metrics.items_sha256), problems.json; generations/<arm>.jsonl per arm, pilot/generations.jsonl,
samples/pilot.jsonl and identity_logits.npz when written. Without the first three: exit 5, nothing written. Every flag of every answer (arms
and pilot) is recomputed from the banked ids and text by studies/reproductions/alwayson/code/pg/alwayson_edit.answer_flags and asserted equal to the job's; each answer's
unique_id and answer are asserted equal to problems.json at its problem index; a generation without a stop token must have max_new_tokens
ids and one with a stop token fewer. Hashes, restores and logit differences come from metrics.json (the verdict has no model); every pass is
recomputed here from them and the items' references.

Gates (§5). Each has a value, a failing input that must fail it, and an identity value where one exists; a gate is ok when its value passes
and its failing input fails.
  known_number      base hashes = base_sha256 and A1 hashes = edited_sha256 per block. Failing input: the A1 tensor with its first two edited
                    columns swapped (hash banked by the job). Identity: the base CPU copy against the loaded parameter.
  restore           every restore record read back bitwise equal to the base and hashing to base_sha256. Failing input: A2's hashes as the
                    readback. Identity: the loaded parameter before any arm against base_sha256.
  identity_forward  the largest max |logit diff| over the base forwards after every restore against the one before any arm <= identity_tol.
                    Failing input: A1's logits against the base's. Identity: two base forwards before any arm. identity_logits.npz must be
                    present, and its last-position differences must not exceed the job's whole-prompt values.
  positive_control  R_1 = L_0 - L_1 >= pc_floor, A0 and A1 complete. Failing input: A0's flags in A1's place. Identity: R of A0 against itself.
  room              L_0 >= room_floor, A0 complete. Failing input: A0's flags with every loop set to 0 (L = 0; data-independent).
  detector          on the pilot, rep fires on at least one A0 generation; the planted sequence fires; its shuffled copy does not. Failing
                    input: the shuffled copy in the planted sequence's place. Identity: the planted sequence.
  completeness      per arm alwayson_edit.completeness (n answers, indices 0..n-1 in order, no empty text, seeds) and the unique_ids in
                    problems.json's order; passes when all five arms are complete. Failing input: A0 with its last answer dropped.
  samples           samples/pilot.jsonl: one row per arm and pilot problem with the templated prompt (ending in the opened thinking block),
                    the first and last 200 characters, n_new, cap_hit, boxed, rep and rep_ngram equal to the pilot generations. Failing input
                    (internal): the file without its last row.
Rules (§6), read only when every gate but completeness is ok; completeness is read per rule on the arms the rule needs (§8: the verdict stamps
missing arms; E1 needs A0, A1, A2 complete; E2 needs A0, A2, A3):
  E1  rho = R_2 / R_1; bootstrap over problems (n_boot draws, boot_seed; each draw resamples the problems jointly for every arm), the 2.5 and
      97.5 percentiles of the finite draws (a draw with R_1 = 0 is not finite; their count is reported): interval above e1_line -> H_contrast
      refuted; below -> H_const refuted; containing -> not separated.
  E2  R_2 - R_3 with the same draws: above e2_line -> the always-on columns act beyond a random set of the same edit size; below -> they do
      not; containing -> not separated.
Reported, no rule: L_a with intervals for every complete arm; rep, cut, boxed, cap-hit and exploratory exact-match shares; mean and median
new tokens; R_a for a = 1..4 with intervals (R_4 beside R_2); each arm's ||dW||_F (intended and realized) and strength per block.
The §7 table and the §10 grid are read from the spec, asserted equal to the rows below, and filled into GRID2.md.

Exit 0 every gate ok; 4 a gate not ok (rules stamped "not read", except as above for completeness); under --failing-input 1 when the
target gate failed as it must, 3 when it passed (broken); 5 the bank lacks metrics.json, items_edit.json or problems.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
from studies.reproductions.alwayson.code.pg import alwayson_edit as E  # noqa: E402

SPEC = REPO / "studies" / "reproductions" / "alwayson" / "SPEC2_edit.md"
ARMS = ("A0", "A1", "A2", "A3", "A4")
GATES = ("known_number", "restore", "identity_forward", "positive_control", "room", "detector", "completeness", "samples")
MODES = {"known_swapped": "known_number", "restore_edited": "restore", "identity_editor": "identity_forward", "positive_base": "positive_control",
         "room_zeroed": "room", "detector_shuffled": "detector", "completeness_199": "completeness"}
SAMPLE_KEYS = ("arm", "problem_index", "unique_id", "prompt", "head", "tail", "n_new", "cap_hit", "boxed", "rep", "rep_ngram")
SPEC7 = [
    "| quantity | predicted | refuted if |",
    "|---|---|---|",
    "| L_0 (base loop share, 4,096 cap, no presence penalty) | 0.80 [0.55, 0.95] | under 0.50 (the room gate) |",
    "| L_1 (editor's edit) | 0.45 [0.25, 0.65] | R_1 under 0.15 (the positive control) |",
    "| R_2 (always-on edit) | 0.02 [−0.08, 0.12] | outside [−0.20, 0.30] |",
    "| ρ = R_2/R_1 (E1) | 0.05 [−0.20, 0.35] | above 0.5 |",
    "| R_2 − R_3 (E2) | 0.01 [−0.08, 0.10] | outside [−0.20, 0.25] |",
    "| R_4 (editor's columns at a quarter of the norm) | 0.12 [0.00, 0.30] | outside [−0.10, 0.45] |",
    "| GPU hours (launch to STATUS) | 1.0 [0.5, 2.0] | over 2.5 |",
]
SPEC10 = ["| rule | reading | outcome |", "|---|---|---|", "| E1 | | |", "| E2 | | |", "| gates | | |", "| GPU hours | | |"]


def spec_table(spec: pathlib.Path, head: str) -> list:
    s = spec.read_text().splitlines()
    i = next(k for k, line in enumerate(s) if line.startswith(head))
    rows = []
    for line in s[i + 1:]:
        if line.startswith("## "):
            break
        if line.startswith("|"):
            rows.append(line)
    return rows


def sha256_file(p) -> str:
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


def jsonl(p: pathlib.Path) -> list:
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


def jsonable(x):
    return json.loads(json.dumps(x, default=lambda o: o.tolist() if hasattr(o, "tolist") else bool(o) if isinstance(o, np.bool_) else int(o)))


def gate(value, ok_value: bool, failing_value, failing_failed: bool, identity, **extra) -> dict:
    return {"value": value, "pass": bool(ok_value), "failing_input_value": failing_value, "failing_input_failed": bool(failing_failed),
            "identity": identity, **extra}


def check_records(recs: list, problems: list, cap: int, rep: dict) -> list:
    bad = []
    for r in recs:
        f = E.answer_flags(r["ids"], r["text"], cap, r["answer"], rep)
        bad += [f"{r['arm']} {r['problem_index']} {k}: job {r[k]!r}, recomputed {f[k]!r}" for k in E.FLAG_KEYS if r[k] != f[k]]
        p = problems[r["problem_index"]]
        bad += [f"{r['arm']} {r['problem_index']}: {k} differs from problems.json" for k in ("unique_id", "answer", "row") if r[k] != p[k]]
        if r["eos"] == (r["n_new"] >= cap):
            bad.append(f"{r['arm']} {r['problem_index']}: eos {r['eos']} with n_new {r['n_new']} and cap {cap}")
    return bad


def fmt(x, d=3):
    return "n/a" if x is None else f"{x:.{d}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--failing-input", choices=sorted(MODES), default=None)
    ap.add_argument("--gpu-hours", type=float, default=None, help="launch to STATUS, read by the coordinator from pg; absent: the job's wall time")
    ap.add_argument("--spec", default=str(SPEC))
    a = ap.parse_args()
    mode = a.failing_input
    rows7, rows10 = spec_table(pathlib.Path(a.spec), "## 7."), spec_table(pathlib.Path(a.spec), "## 10.")
    assert rows7 == SPEC7, ("the spec's §7 table is not the one this verdict fills", rows7)
    assert rows10 == SPEC10, ("the spec's §10 grid is not the one this verdict fills", rows10)

    # ---------------------------------------------------------------------------------------- the bank
    run = pathlib.Path(a.run)
    missing = [str(run / f) for f in ("metrics.json", "items_edit.json", "problems.json") if not (run / f).exists()]
    if not missing and json.loads((run / "metrics.json").read_text()).get("items_sha256") != sha256_file(run / "items_edit.json"):
        missing.append("metrics.items_sha256 equal to the sha256 of items_edit.json")
    if missing:
        print("ALWAYSON_EDIT_BANK_INCOMPLETE: nothing is computed or written.", *[f"  missing: {x}" for x in missing], sep="\n", file=sys.stderr)
        sys.exit(5)
    m = json.loads((run / "metrics.json").read_text())
    items = json.loads((run / "items_edit.json").read_text())
    problems = json.loads((run / "problems.json").read_text())["problems"]
    R, D, Dr, blocks = items["rules"], items["decoding"], items["draw"], [str(b) for b in items["blocks"]]
    n, n_pilot, cap, bs, rep = Dr["n_problems"], Dr["n_pilot"], D["max_new_tokens"], D["batch"], R["rep"]
    assert len(problems) == n and [p["problem_index"] for p in problems] == list(range(n))
    recs = {arm: jsonl(run / "generations" / f"{arm}.jsonl") for arm in ARMS}
    pilot = jsonl(run / "pilot" / "generations.jsonl")
    bad = check_records([r for arm in ARMS for r in recs[arm]] + pilot, problems, cap, rep)
    assert all(r["arm"] == arm for arm in ARMS for r in recs[arm]), "a record sits in another arm's file"
    assert not bad, ("the job's flags disagree with the recomputation from the banked ids and text", bad[:20])
    G = m.get("gates", {})
    MB = items["manifest"]["blocks"]
    gates = {}

    # ---------------------------------------------------------------------------------------- gates
    kn = G.get("known_number")
    if kn is None:
        gates["known_number"] = gate(None, False, None, False, None, reason="not in metrics.json")
    else:
        a1 = kn["failing_input"]["value"] if mode == "known_swapped" else kn["value"]["A1"]
        per = {k: {"base": kn["value"]["base"][k] == MB[k]["base_sha256"], "A1": a1[k] == MB[k]["edited_sha256"]} for k in blocks}
        gates["known_number"] = gate(per, all(v["base"] and v["A1"] for v in per.values()), kn["failing_input"]["value"],
                                     all(kn["failing_input"]["value"][k] != MB[k]["edited_sha256"] for k in blocks), kn["identity"]["pass"])
    rs = m.get("restore", [])
    a2 = {k: m["arms"]["A2"][k]["sha256"] for k in blocks} if "arms" in m else None
    readback = [a2 if mode == "restore_edited" else x["readback"] for x in rs]
    rpass = [x["equal_bitwise"] and all(h[k] == MB[k]["base_sha256"] for k in blocks) for x, h in zip(rs, readback)]
    gates["restore"] = gate(rpass, len(rs) > 0 and all(rpass), a2, a2 is not None and any(a2[k] != MB[k]["base_sha256"] for k in blocks),
                            None if kn is None else kn["identity"]["value"] == {k: MB[k]["base_sha256"] for k in blocks}, n=len(rs),
                            arms_restored=[f"{x['phase']}:{x['arm']}" for x in rs])
    IF = m.get("identity_forward", {})
    npz = run / "identity_logits.npz"
    if not IF.get("after") or "A1" not in IF or not npz.exists():
        gates["identity_forward"] = gate(None, False, IF.get("A1"), False, IF.get("before_repeat"), reason="after-forwards, A1 or identity_logits.npz missing")
    else:
        z = np.load(npz)
        last = {x: float(np.abs(z[x].astype(np.float64) - z["before"]).max()) for x in z.files if x != "before"}
        whole = {**{f"after_{x['phase']}_{x['arm']}": x["max_abs_diff"] for x in IF["after"]}, "A1": IF["A1"], "before_repeat": IF["before_repeat"]}
        consistent = set(last) == set(whole) and all(last[x] <= whole[x] + 1e-6 for x in last)
        v = IF["A1"] if mode == "identity_editor" else max(x["max_abs_diff"] for x in IF["after"])
        gates["identity_forward"] = gate(v, v <= R["identity_tol"] and consistent, IF["A1"], IF["A1"] > R["identity_tol"], IF["before_repeat"],
                                         tol=R["identity_tol"], n_after=len(IF["after"]), last_position=last, last_position_within_whole_prompt=consistent)
    comp = {arm: E.completeness(recs[arm], n, bs, D["seed_base"]) for arm in ARMS}
    for arm in ARMS:
        comp[arm]["unique_ids_in_order"] = [r["unique_id"] for r in recs[arm]] == [p["unique_id"] for p in problems[:len(recs[arm])]]
        comp[arm]["pass"] = comp[arm]["pass"] and comp[arm]["unique_ids_in_order"]
    done = {arm: comp[arm]["pass"] for arm in ARMS}
    loop = {arm: np.array([r["loop"] for r in recs[arm]], dtype=np.float64) for arm in ARMS if done[arm]}
    L = {arm: float(v.mean()) for arm, v in loop.items()}
    if done["A0"] and done["A1"]:
        r1 = L["A0"] - (L["A0"] if mode == "positive_base" else L["A1"])
        gates["positive_control"] = gate(r1, r1 >= R["pc_floor"], 0.0, 0.0 < R["pc_floor"], L["A0"] - L["A0"], floor=R["pc_floor"])
    else:
        gates["positive_control"] = gate(None, False, None, False, None, reason="A0 or A1 incomplete")
    if done["A0"]:
        l0 = 0.0 if mode == "room_zeroed" else L["A0"]
        gates["room"] = gate(l0, l0 >= R["room_floor"], 0.0, 0.0 < R["room_floor"], None, floor=R["room_floor"])
    else:
        gates["room"] = gate(None, False, None, False, None, reason="A0 incomplete")
    pl = E.planted_sequence(rep["n"], rep["times"])
    sh = E.shuffled_copy(pl, R["shuffle_seed"])
    p0 = [r for r in pilot if r["arm"] == "A0"]
    fires = sum(r["rep"] for r in p0)
    planted_fires = E.rep_flag(sh if mode == "detector_shuffled" else pl, rep["n"], rep["times"], rep["window"])[0]
    shuffled_fires = E.rep_flag(sh, rep["n"], rep["times"], rep["window"])[0]
    gates["detector"] = gate({"pilot_A0_rep_fires": fires, "pilot_A0_n": len(p0), "planted_fires": planted_fires, "shuffled_fires": shuffled_fires},
                             len(p0) == n_pilot and fires >= 1 and planted_fires and not shuffled_fires, shuffled_fires, not shuffled_fires,
                             E.rep_flag(pl, rep["n"], rep["times"], rep["window"])[0])
    c0 = E.completeness(recs["A0"][:-1], n, bs, D["seed_base"])
    cval = {**comp, "A0": c0} if mode == "completeness_199" else comp
    gates["completeness"] = gate({arm: v["pass"] for arm, v in cval.items()}, all(v["pass"] for v in cval.values()), c0, not c0["pass"], None,
                                 per_arm=cval)
    samp = jsonl(run / "samples" / "pilot.jsonl")
    by = {(r["arm"], r["problem_index"]): r for r in pilot}

    def samples_ok(rows):
        need = {(arm, i) for arm in ARMS for i in range(n_pilot)}
        got = {(s.get("arm"), s.get("problem_index")) for s in rows}
        if got != need or len(rows) != len(need) or set(by) != need:
            return False
        for s in rows:
            r = by[(s["arm"], s["problem_index"])]
            if not all(k in s for k in SAMPLE_KEYS) or not s["prompt"].endswith("<think>\n") or problems[s["problem_index"]]["problem"].strip() not in s["prompt"]:
                return False
            if s["head"] != r["text"][:200] or s["tail"] != r["text"][-200:] or any(s[k] != r[k] for k in ("unique_id", "n_new", "cap_hit", "boxed", "rep", "rep_ngram")):
                return False
        return True
    sv, sf = samples_ok(samp), samples_ok(samp[:-1])
    gates["samples"] = gate({"rows": len(samp), "expected": len(ARMS) * n_pilot, "ok": sv}, sv, len(samp) - 1, not sf, None)
    for g in GATES:
        gates[g]["ok"] = bool(gates[g]["pass"] and gates[g]["failing_input_failed"])

    # ---------------------------------------------------------------------------------------- rules
    core_failed = [g for g in GATES if g != "completeness" and not gates[g]["ok"]]
    failed = core_failed + ([] if gates["completeness"]["ok"] else ["completeness"])
    M = E.draw_matrix(n, R["n_boot"], R["boot_seed"])
    Lb = {arm: v[M].mean(1) for arm, v in loop.items()}
    q = tuple(R["interval"])
    rules = {}
    needs = {"E1": ("A0", "A1", "A2"), "E2": ("A0", "A2", "A3")}
    for rule, arms in needs.items():
        lacking = [x for x in arms if not done[x]]
        if core_failed:
            rules[rule] = {"verdict": "not read", "gates_failed": core_failed}
        elif lacking:
            rules[rule] = {"verdict": "not read", "arms_incomplete": lacking}
        elif rule == "E1":
            r1, r2 = L["A0"] - L["A1"], L["A0"] - L["A2"]
            with np.errstate(divide="ignore", invalid="ignore"):
                draws = np.where(Lb["A0"] - Lb["A1"] == 0, np.nan, (Lb["A0"] - Lb["A2"]) / (Lb["A0"] - Lb["A1"]))
            iv = E.interval(draws, q)
            s = E.side(iv, R["e1_line"])
            rules[rule] = {"verdict": {"above": "H_contrast refuted (the always-on set carries the edit)", "below": "H_const refuted",
                                       "contains": "not separated"}[s], "rho": r2 / r1, "R_1": r1, "R_2": r2, "interval": iv, "line": R["e1_line"], "side": s}
        else:
            d = (L["A0"] - L["A2"]) - (L["A0"] - L["A3"])
            iv = E.interval((Lb["A0"] - Lb["A2"]) - (Lb["A0"] - Lb["A3"]), q)
            s = E.side(iv, R["e2_line"])
            rules[rule] = {"verdict": {"above": "the always-on columns act beyond a random set of the same edit size (the boring hypothesis refuted)",
                                       "below": "the always-on columns do not act beyond a random set of the same edit size",
                                       "contains": "not separated"}[s], "R2_minus_R3": d, "interval": iv, "line": R["e2_line"], "side": s}
        missing_arms = [x for x in ARMS if not done[x]]
        if missing_arms:
            rules[rule]["arms_missing_or_incomplete"] = missing_arms

    # ---------------------------------------------------------------------------------------- reported
    reported = {"arms": {}, "R": {}, "weights": m.get("arms"), "job_status": m.get("status")}
    for arm in ARMS:
        rr = recs[arm]
        nn = [r["n_new"] for r in rr]
        row = {"n": len(rr), "complete": done[arm], **{f"{k}_share": (float(np.mean([r[k] for r in rr])) if rr else None)
                                                       for k in ("loop", "rep", "cut", "boxed", "cap_hit", "exact")},
               "n_new_mean": float(np.mean(nn)) if nn else None, "n_new_median": float(np.median(nn)) if nn else None}
        if done[arm]:
            row["L"], row["L_interval"] = L[arm], E.interval(Lb[arm], q)
        reported["arms"][arm] = row
        if arm != "A0" and done["A0"] and done[arm]:
            reported["R"][arm] = {"R": L["A0"] - L[arm], "interval": E.interval(Lb["A0"] - Lb[arm], q)}

    # ---------------------------------------------------------------------------------------- §7 and §10
    hours = a.gpu_hours if a.gpu_hours is not None else (m["timing_s"].get("wall_total") or m["timing_s"].get("wall_so_far", 0)) / 3600
    hours_what = "launch to STATUS (given)" if a.gpu_hours is not None else "job wall time, not launch to STATUS"
    Rv = {x: reported["R"].get(x, {}).get("R") for x in ("A1", "A2", "A3", "A4")}
    rho = Rv["A2"] / Rv["A1"] if Rv["A1"] and Rv["A2"] is not None else None
    d23 = Rv["A2"] - Rv["A3"] if Rv["A2"] is not None and Rv["A3"] is not None else None
    pred = [(fmt(L.get("A0")), None if "A0" not in L else L["A0"] < 0.50),
            (f"{fmt(L.get('A1'))} (R_1 {fmt(Rv['A1'])})", None if Rv["A1"] is None else Rv["A1"] < 0.15),
            (fmt(Rv["A2"]), None if Rv["A2"] is None else not -0.20 <= Rv["A2"] <= 0.30),
            (fmt(rho), None if rho is None else rho > 0.5),
            (fmt(d23), None if d23 is None else not -0.20 <= d23 <= 0.25),
            (fmt(Rv["A4"]), None if Rv["A4"] is None else not -0.10 <= Rv["A4"] <= 0.45),
            (f"{hours:.3f} ({hours_what})", hours > 2.5)]
    preds = [{"row": SPEC7[2 + i].split("|")[1].strip(), "observed": o, "outcome": "not available" if bad is None else "refuted" if bad else "not refuted"}
             for i, (o, bad) in enumerate(pred)]
    t7 = [SPEC7[0] + " observed | outcome |", "|---|---|---|---|---|"] + [row + f" {p['observed']} | {p['outcome']} |" for row, p in zip(SPEC7[2:], preds)]

    def reading(rule):
        x = rules[rule]
        if x["verdict"] == "not read":
            return "not read: " + ", ".join(x.get("gates_failed", []) + [f"arm {y} incomplete" for y in x.get("arms_incomplete", [])])
        v, iv = (x["rho"], x["interval"]) if rule == "E1" else (x["R2_minus_R3"], x["interval"])
        return f"{'ρ' if rule == 'E1' else 'R_2 − R_3'} = {v:.3f} [{iv['lo']:.3f}, {iv['hi']:.3f}] against {x['line']}"
    gate_obs = ", ".join(f"{g} {'pass' if gates[g]['ok'] else 'FAIL'}" for g in GATES)
    obs10 = [(reading("E1"), rules["E1"]["verdict"]), (reading("E2"), rules["E2"]["verdict"]),
             (gate_obs, "pass" if not failed else "FAIL: " + ", ".join(failed)), (f"{hours:.3f} ({hours_what})", "over 2.5" if hours > 2.5 else "within 2.5")]
    t10 = SPEC10[:2] + [row[:-len("| | |")] + f"| {o} | {v} |" for row, (o, v) in zip(SPEC10[2:], obs10)]
    arm_rows = ["| arm | n | complete | L [95%] | R = L_0 − L_a [95%] | rep | cut | boxed | cap hit | exact (exploratory) | new tokens mean / median |",
                "|---|---|---|---|---|---|---|---|---|---|---|"]
    for arm in ARMS:
        x = reported["arms"][arm]
        Lc = f"{x['L']:.3f} [{x['L_interval']['lo']:.3f}, {x['L_interval']['hi']:.3f}]" if "L" in x else "n/a"
        Rc = f"{reported['R'][arm]['R']:.3f} [{reported['R'][arm]['interval']['lo']:.3f}, {reported['R'][arm]['interval']['hi']:.3f}]" if arm in reported["R"] else "n/a"
        arm_rows.append(f"| {arm} | {x['n']} | {x['complete']} | {Lc} | {Rc} | {fmt(x['rep_share'])} | {fmt(x['cut_share'])} | {fmt(x['boxed_share'])} | "
                        f"{fmt(x['cap_hit_share'])} | {fmt(x['exact_share'])} | {fmt(x['n_new_mean'], 1)} / {fmt(x['n_new_median'], 1)} |")
    w_rows = ["| arm | block | columns | strength | ‖ΔW‖_F intended | ‖ΔW‖_F realized (bf16) | sha256 |", "|---|---|---|---|---|---|---|"]
    for arm in ARMS:
        for k in blocks:
            x = (m.get("arms") or {}).get(arm, {}).get(k)
            if x:
                w_rows.append(f"| {arm} | {k} | {x['columns']} | {fmt(x['strength'], 4)} | {fmt(x['frobenius_intended'], 4)} | {x['frobenius_realized_bf16']:.4f} | `{x['sha256'][:12]}` |")
    g_rows = ["| gate | value | failing input | identity | ok |", "|---|---|---|---|---|"]
    for g in GATES:
        x = gates[g]
        g_rows.append(f"| {g} | {json.dumps(jsonable(x['value']))[:120]} | {json.dumps(jsonable(x['failing_input_value']))[:60]} "
                      f"({'failed' if x['failing_input_failed'] else 'DID NOT FAIL'}) | {json.dumps(jsonable(x['identity']))[:40]} | {'pass' if x['ok'] else 'FAIL'} |")

    out = pathlib.Path(a.out) / (f"failing_input_{mode}" if mode else "")
    out.mkdir(parents=True, exist_ok=True)
    verdict = {"mode": mode or "normal", "run": str(run), "items_sha256": m["items_sha256"], "job_status": m.get("status"), "gates": gates,
               "gates_failed": failed, "rules": rules, "reported": reported, "predictions": preds, "gpu_hours": hours, "gpu_hours_what": hours_what,
               "flags_recomputed_equal_to_job": True}
    (out / "verdict_edit.json").write_text(json.dumps(jsonable(verdict), indent=1))
    (out / "GRID2.md").write_text("\n".join(
        ["# ALWAYSON SPEC2 grid" + (f" (failing input {mode})" if mode else ""), "", f"Bank `{run}` (job status {m.get('status')}); verdict `{out / 'verdict_edit.json'}`.",
         "", "## §10 grid", ""] + t10 + ["", "## §7 point predictions", ""] + t7 + ["", "## Gates (§5)", ""] + g_rows +
        ["", "## Arms, reported (§6, no rule)", ""] + arm_rows + ["", "## Weights per arm", ""] + w_rows) + "\n")

    for g in GATES:
        x = gates[g]
        print(f"GATE {g}: value {json.dumps(jsonable(x['value']))[:160]}; failing input {'failed' if x['failing_input_failed'] else 'DID NOT FAIL'}; "
              f"identity {json.dumps(jsonable(x['identity']))[:60]} -> {'pass' if x['ok'] else 'FAIL'}")
    for r, x in rules.items():
        print(f"RULE {r}: {x['verdict']}" + (f" ({reading(r)})" if x["verdict"] != "not read" else f" ({reading(r)[len('not read: '):]})"))
    for arm in ARMS:
        x = reported["arms"][arm]
        print(f"REPORTED {arm}: n {x['n']}, complete {x['complete']}, loop {fmt(x['loop_share'])}, rep {fmt(x['rep_share'])}, cut {fmt(x['cut_share'])}, "
              f"boxed {fmt(x['boxed_share'])}, exact {fmt(x['exact_share'])}")
    if mode:
        target = MODES[mode]
        if not gates[target]["pass"]:
            print(f"FAILING_INPUT {mode}: gate {target} failed, as it must")
            sys.exit(1)
        print(f"FAILING_INPUT {mode}: gate {target} passed; the verdict cannot fail on this input, broken")
        sys.exit(3)
    if failed:
        print("VERDICT_EDIT_GATES_FAILED:", ", ".join(failed))
        sys.exit(4)
    print("VERDICT_EDIT_OK", out / "verdict_edit.json")


if __name__ == "__main__":
    main()
