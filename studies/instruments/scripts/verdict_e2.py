"""INSTRUMENTS E2 verdict (studies/instruments/SPEC_instruments.md §4.3-§4.5, §8, §14; amendments 10, 11, 13, 30-32). Offline, on the merged
bank of the three manifests; NumPy and studies/reproductions/instruments_e2/code/pg/instruments_e2 (no model).

    <harvest venv python> studies/instruments/scripts/verdict_e2.py --bank <dir> [--out studies/reproductions/instruments_e2/results] [--failing-input <name>]
    the bank: <dir>/rank, <dir>/collateral, <dir>/pilot, <dir>/gen_<arm> for the nine arms (each manifest's out/ synced into one directory)
    failing inputs, each must make its target gate fail: known_logits_E (known_number) | weights_blocks_below (known_weights) | identity_E
        (identity_restore) | penalty_prompt_ids (penalty) | detector_shuffled (detector) | onset_shift7 (onset) | room_rep1 (room) |
        positive_shift (positive_control) | kl_target12 (kl_match) | completeness_drop (completeness) | samples_drop (samples)

Bank. rank (metrics.json, rankings.npz, e2_items.json, problems.json), collateral (metrics.json, collateral.npz), pilot (metrics.json,
generations/{base,E,E_shift}.jsonl, samples/pilot.jsonl): without them exit 5 and nothing is written. Every step's metrics.json names the
same items sha256 and status done. Every record (pilot and gen) is re-scored from its banked ids and text: alwayson_edit.answer_flags,
instruments_e2.onset and accuracy, asserted equal to the job's; unique_id, row and answer equal problems.json; eos iff n_new < cap.
Gates (§4.3), each with its value, its failing input and its identity value, recomputed here from the records and banks where they can be:
  known_number      on every step the last-position logits of the first pilot prompt reproduce SPEC2's (top-20 ids, 1e-3); the rank stage's
                    A0 rep count (134), its looping/productive position counts and u . W against abar.npz (1e-5). Failing input: each step's
                    logits under E. A failure exits 3.
  known_weights     every step: down_proj hashes of blocks 15 and 19 = the manifest's; failing input blocks 14 and 18.
  identity_restore  every step: the largest max |diff| after every restore <= 1e-3; failing input E's logits.
  penalty, detector, onset: every step's unit gates with their failing inputs and the penalty's identity (penalty 0).
  room              pilot base: rep in [0.50, 0.95] and cut <= 0.90. Failing input (the builder's): every base rep set to 1.
  positive_control  pilot R_E >= 0.10 and full-run R_E's interval above 0.15 (R1). Failing input: E_shift (E's columns + 1) in E's place on
                    the pilot, and the pilot's E_shift against the pilot's base under the full-run rule.
  kl_match          |mean KL_R_KL / mean KL_P64 - 1| <= 0.05 on the first 200 windows, from rankings.npz. Failing input: against 1.2 x KL_P64.
  completeness      per arm 300 answers, indices in order, the seeds, unique_ids in order (alwayson_edit.completeness). Failing input: the
                    base arm without its last answer.
  samples           samples/pilot.jsonl (per pilot arm the first 8 problems) and each gen step's samples/full.jsonl (8), every row equal to its
                    record. Failing input: each file without its last row. Missing -> every rule cancelled.
  recovery          reported (sanity): |P64 and E| over the two blocks against the index-matched null 8.7 [4, 13] of 128.
A failed gate cancels every rule, except kl_match (R6 only) and completeness (the rules whose arms are incomplete).
Rules (§4.4). rep_a = the mean rep flag over the 300 problems; R_a = rep_base - rep_a; one bootstrap matrix over problems (2,000 draws, seed
0) shared by every arm, so differences and ratios are paired; 2.5 and 97.5 percentiles of the finite draws.
  R1 R_E's interval above 0.15 -> the rules below are read; otherwise every rule is cancelled.
  R2 Q = R_P64 / R_E (draws with R_E = 0 dropped, counted): above 0.8 holds; entirely below refuted; else not separated.
  R3 R_P64 - max(R_D, R_A), the max taken per draw; the better single factor (larger point R) is named beside it: above 0.05 holds;
     entirely below 0 refuted; else not separated.
  R4 R_E - R_D: entirely below 0.05 the direction suffices; entirely above 0.10 refuted; else not separated.
  R5 R_P16, R_P64, R_P256 and delta loss: refuted when R_P256 <= R_P64 or dloss_P256 <= dloss_P64 (points).
  R6 R_KL - R_norm: above 0 holds; entirely below 0 refuted; else not separated.
  H_boring: R2 refuted while |P64 and E| > 64 -> "cancelled as unexplained".
Reported: the power rule (pilot paired SD of base and E rep flags, projected half-width at n = 300 against 0.08); stability (amendment 10,
recomputed from rankings.npz: Spearman over all columns per block of P on the two halves, top-64 overlap of 128); recovery per sign (amendment
30); A3/A4 per arm: R, delta loss and KL (bootstrap over windows), R / delta loss, accuracy (censored at 8,192, amendment 13), the
Kaplan-Meier onset median for both definitions (amendment 11) with the curves; the median is the first event time whose survival, computed
in exact fractions (fractions.Fraction, instruments_e2.kaplan_meier_median), is <= 1/2: the float product lands at 0.5000000000000012 where
the survival is exactly 1/2 and took the next onset (READ_e2 item 5); per arm the share of the shared bootstrap matrix's draws in which the
first-onset median is not reached (READ_e2 item 6); the pilot's base and E batches against the full run's first batch (same seed and problems).
Exit: 5 incomplete bank (nothing written when rank, collateral or pilot is missing; written with the rules that can be read when a gen arm
is missing or incomplete); 1 a failing input that does not fail; 3 the known number does not reproduce; 4 a cancelled rule or a failed gate;
0 a full read. Under --failing-input the outputs go to <out>/failing_input_<name>/.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from studies.reproductions.alwayson.code.pg import alwayson as A  # noqa: E402
from studies.reproductions.alwayson.code.pg import alwayson_edit as E  # noqa: E402
from studies.reproductions.instruments_e2.code.pg import instruments_e2 as IE  # noqa: E402

SPEC = REPO / "studies/instruments/SPEC_instruments.md"
ARMS = ("base", "E", "D", "A", "P16", "P64", "P256", "R_norm", "R_KL")
PILOT = ("base", "E", "E_shift")
MODES = {"known_logits_E": "known_number", "weights_blocks_below": "known_weights", "identity_E": "identity_restore", "penalty_prompt_ids": "penalty",
         "detector_shuffled": "detector", "onset_shift7": "onset", "room_rep1": "room", "positive_shift": "positive_control", "kl_target12": "kl_match",
         "completeness_drop": "completeness", "samples_drop": "samples"}
STEP_GATES = {"known_weights": "weights_blocks_below", "identity_restore": "identity_E", "penalty": "penalty_prompt_ids", "detector": "detector_shuffled",
              "onset": "onset_shift7"}
SAMPLE_KEYS = ("arm", "problem_index", "unique_id", "prompt", "head", "tail", "n_new", "cap_hit", "boxed_content", "gold", "accuracy", "rep", "rep_ngram",
               "onset_first", "onset_second")
PRED_45 = [  # §4.5, verbatim rows (asserted present in the spec)
    "| rep_base at 8,192 with penalty 1.5 | 0.70 [0.50, 0.90] | room fails outside [0.50, 0.95] |",
    "| R_E | 0.30 [0.15, 0.45] | under 0.15 (cancelled) |",
    "| size of P64 ∩ E, of 128 | 70 [40, 110] | none |",
    "| R_P64 | 0.25 [0.10, 0.40]; Q 0.85 [0.5, 1.2] | Q below 0.8 |",
    "| R_D | 0.15 [0.00, 0.30] | none |",
    "| R_A | 0.10 [−0.05, 0.25] | none |",
    "| R_P16, R_P256 | 0.12 [0.0, 0.25], 0.35 [0.2, 0.5] | non-monotone |",
    "| Δloss (nats per token) P16, P64, P256, E | 0.005, 0.02, 0.08, 0.02 | none |",
    "| R_norm, R_KL | 0.05 [−0.05, 0.15], 0.10 [0.0, 0.20] | R_KL ≤ R_norm |",
    "| accuracy base, E, P64 | 0.10, 0.30, 0.25 | none |",
    "| onset median (tokens) base, E, P64 | 600, 2,500 (censored), 2,000 | none |",
]
GRID_14 = ["| E2 R1 (positive control) | R_E 0.30 → read | | |", "| E2 R2 (recipe) | Q 0.85 → not separated at 0.8 | | |", "| E2 R3 (product) | D 0.10 → holds | | |",
           "| E2 R4 (direction) | D 0.15 → refuted | | |", "| E2 R5 (dose) | monotone | | |", "| E2 R6 (match) | 0.05 → not separated | | |"]


def jsonl(p: pathlib.Path) -> list:
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


def jsonable(x):
    return json.loads(json.dumps(x, default=lambda o: o.tolist() if hasattr(o, "tolist") else bool(o) if isinstance(o, np.bool_) else str(o)))


def gate(value, ok: bool, fi_what, fi_value, fi_failed: bool, identity=None, **extra) -> dict:
    return {"value": value, "pass": bool(ok), "failing_input": {"input": fi_what, "value": fi_value}, "failing_input_failed": bool(fi_failed),
            "identity": identity, **extra}


def check_records(recs: list, problems: list, cap: int, rep: dict) -> list:
    bad = []
    for r in recs:
        f = E.answer_flags(r["ids"], r["text"], cap, r["answer"], rep)
        bad += [f"{r['arm']} {r['problem_index']} {k}: job {r[k]!r}, recomputed {f[k]!r}" for k in E.FLAG_KEYS if r[k] != f[k]]
        o = IE.onset(r["ids"], rep)
        if [r["onset_first"], r["onset_second"]] != list(o) or r["accuracy"] != IE.accuracy(r["text"], r["answer"]):
            bad.append(f"{r['arm']} {r['problem_index']}: onset or accuracy differs")
        p = problems[r["problem_index"]]
        bad += [f"{r['arm']} {r['problem_index']}: {k} differs from problems.json" for k in ("unique_id", "answer", "row") if r[k] != p[k]]
        if r["eos"] == (r["n_new"] >= cap):
            bad.append(f"{r['arm']} {r['problem_index']}: eos {r['eos']} with n_new {r['n_new']} and cap {cap}")
    return bad


def samples_ok(rows: list, recs: dict, arms, n: int) -> bool:
    by = {(a, r["problem_index"]): r for a in arms for r in recs.get(a, [])[:n]}
    need = {(a, i) for a in arms for i in range(n)}
    if {(s.get("arm"), s.get("problem_index")) for s in rows} != need or len(rows) != len(need) or set(by) != need:
        return False
    for s in rows:
        r = by[(s["arm"], s["problem_index"])]
        if not all(k in s for k in SAMPLE_KEYS) or not s["prompt"].endswith("<think>\n"):
            return False
        if s["head"] != r["text"][:200] or s["tail"] != r["text"][-200:] or s["gold"] != r["answer"] or \
                any(s[k] != r[k] for k in ("unique_id", "n_new", "cap_hit", "boxed_content", "accuracy", "rep", "rep_ngram", "onset_first", "onset_second")):
            return False
    return True


def side3(iv: dict, hi_line: float, lo_line: float, labels: tuple) -> str:
    """labels (above hi_line, entirely below lo_line, otherwise)."""
    return labels[0] if iv["lo"] > hi_line else labels[1] if iv["hi"] < lo_line else labels[2]


def fmt(x, d=3):
    return "n/a" if x is None else f"{x:.{d}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", required=True)
    ap.add_argument("--out", default=str(REPO / "studies/reproductions/instruments_e2/results"))
    ap.add_argument("--failing-input", choices=sorted(MODES), default=None)
    ap.add_argument("--spec", default=str(SPEC))
    a = ap.parse_args()
    fi = a.failing_input
    spec = pathlib.Path(a.spec).read_text()
    assert all(r in spec for r in PRED_45 + GRID_14), [r for r in PRED_45 + GRID_14 if r not in spec]

    # ---------------------------------------------------------------------------------------- the bank
    bank = pathlib.Path(a.bank)
    need = [bank / p for p in ("rank/metrics.json", "rank/rankings.npz", "rank/e2_items.json", "rank/problems.json", "collateral/metrics.json",
                               "collateral/collateral.npz", "pilot/metrics.json", *[f"pilot/generations/{x}.jsonl" for x in PILOT], "pilot/samples/pilot.jsonl")]
    missing = [str(p) for p in need if not p.exists()]
    if missing:
        print("E2_BANK_INCOMPLETE: nothing is computed or written.", *[f"  missing: {x}" for x in missing], sep="\n", file=sys.stderr)
        sys.exit(5)
    items = json.loads((bank / "rank/e2_items.json").read_text())
    isha = A.sha256_file(bank / "rank/e2_items.json")
    steps = {"rank": bank / "rank", "collateral": bank / "collateral", "pilot": bank / "pilot", **{f"gen_{x}": bank / f"gen_{x}" for x in ARMS}}
    M_ = {k: json.loads((p / "metrics.json").read_text()) for k, p in steps.items() if (p / "metrics.json").exists()}
    for k, m in M_.items():
        assert m["items_sha256"] == isha, f"{k}: metrics name another items file"
    not_done = [k for k, m in M_.items() if m.get("status") != "done"]
    missing_steps = [k for k in steps if k not in M_]
    R, Dd, blocks = items["rules"], items["decoding"], items["blocks"]
    n, n_pilot, cap, bs, rep = items["draw"]["n_problems"], items["draw"]["n_pilot"], Dd["max_new_tokens"], Dd["batch"], R["rep"]
    problems = json.loads((bank / "rank/problems.json").read_text())["problems"]
    assert len(problems) == n and [p["problem_index"] for p in problems] == list(range(n))
    for k in M_:
        assert json.loads((steps[k] / "problems.json").read_text())["problems"] == problems, f"{k}: problems.json differs"
    precs = {x: jsonl(bank / "pilot/generations" / f"{x}.jsonl") for x in PILOT}
    recs = {x: jsonl(bank / f"gen_{x}/generations/{x}.jsonl") for x in ARMS}
    bad = check_records([r for x in PILOT for r in precs[x]] + [r for x in ARMS for r in recs[x]], problems, cap, rep)
    assert all(r["arm"] == x for x in ARMS for r in recs[x]) and all(r["arm"] == x for x in PILOT for r in precs[x]), "a record sits in another arm's file"
    assert not bad, ("the job's records disagree with the re-scoring from the banked ids and text", bad[:20])
    z = np.load(bank / "rank/rankings.npz")
    col = np.load(bank / "collateral/collateral.npz")
    q = tuple(R["interval"])
    G = {}

    # ---------------------------------------------------------------------------------------- gates
    rk = M_["rank"]
    kl_ = {k: m["gates"]["known_logits"] for k, m in M_.items()}
    use = {k: (g["failing_input"]["value"] if fi == "known_logits_E" else g["value"]) for k, g in kl_.items()}
    kn = {"logits_per_step": {k: v["pass"] for k, v in use.items()}, "a0_rep": [rk["a0"]["rep"], rk["a0"]["rep_known"]],
          "positions": [rk["contexts"]["looping_positions"], rk["contexts"]["productive_positions"], rk["contexts"]["known"]],
          "u_proj_max_abs_diff": rk["u_proj_max_abs_diff_vs_bank"]}
    kn_ok = all(kn["logits_per_step"].values()) and rk["a0"]["pass"] and rk["contexts"]["pass"] and max(kn["u_proj_max_abs_diff"]) < R["proj_tol"]
    G["known_number"] = gate(kn, kn_ok, "each step's logits under E", {k: g["failing_input"]["value"]["pass"] for k, g in kl_.items()},
                             all(not g["failing_input"]["value"]["pass"] for g in kl_.values()))
    for g, mode in STEP_GATES.items():
        per = {k: m["gates"][g] for k, m in M_.items()}
        v = {k: (not x["failing_input"]["failed"] if fi == mode else x["pass"]) for k, x in per.items()}
        if g == "identity_restore":
            v = {k: (x["failing_input"]["value"] <= R["identity_tol"] if fi == mode else x["value"] <= R["identity_tol"] and x["pass"]) for k, x in per.items()}
        idv = {k: x["identity"]["value"] for k, x in per.items() if x.get("identity")}
        G[g] = gate({"per_step": v, "values": {k: x["value"] if not isinstance(x["value"], dict) else x["value"].get("pass", x["value"]) for k, x in per.items()}},
                    all(v.values()), per[next(iter(per))]["failing_input"]["what"], {k: x["failing_input"]["failed"] for k, x in per.items()},
                    all(x["failing_input"]["failed"] for x in per.values()), idv or None)
    # room and the positive control (pilot), recomputed from the records
    prep = {x: np.array([r["rep"] for r in precs[x]], dtype=np.float64) for x in PILOT}
    assert all(len(precs[x]) == n_pilot for x in PILOT), {x: len(precs[x]) for x in PILOT}
    ro = R["room"]
    r0 = 1.0 if fi == "room_rep1" else float(prep["base"].mean())
    cut0 = float(np.mean([r["cut"] for r in precs["base"]]))
    G["room"] = gate({"rep_base": r0, "cut_base": cut0}, ro["rep_lo"] <= r0 <= ro["rep_hi"] and cut0 <= ro["cut_max"], "every base rep set to 1", 1.0,
                     not (ro["rep_lo"] <= 1.0 <= ro["rep_hi"]), rule=ro)
    done = {x: E.completeness(recs[x], n, bs, Dd["seed_base"])["pass"] and [r["unique_id"] for r in recs[x]] == [p["unique_id"] for p in problems] for x in ARMS}
    Mb = E.draw_matrix(n, R["n_boot"], R["boot_seed"])
    repv = {x: np.array([r["rep"] for r in recs[x]], dtype=np.float64) for x in ARMS if done[x]}
    rb = {x: v[Mb].mean(1) for x, v in repv.items()}
    Mp = E.draw_matrix(n_pilot, R["n_boot"], R["boot_seed"])
    pd = prep["base"] - prep["E_shift"]
    shift_full_iv = E.interval(pd[Mp].mean(1), q)
    pe = prep["E_shift"] if fi == "positive_shift" else prep["E"]
    RE_p = float(prep["base"].mean() - pe.mean())
    full = None
    if done["base"] and done["E"]:
        full = {"R_E": float(repv["base"].mean() - repv["E"].mean()), "interval": E.interval(rb["base"] - rb["E"], q)}
    full_ok = shift_full_iv["lo"] > R["pc_full"] if fi == "positive_shift" else (full is not None and full["interval"]["lo"] > R["pc_full"])
    G["positive_control"] = gate({"pilot_R_E": RE_p, "full": full}, RE_p >= R["pc_pilot"] and full_ok, "E_shift in E's place (pilot; and its pilot interval under the "
                                 "full-run rule)", {"pilot_R": float(pd.mean()), "pilot_interval": shift_full_iv},
                                 float(pd.mean()) < R["pc_pilot"] and not shift_full_iv["lo"] > R["pc_full"], 0.0, lines=[R["pc_pilot"], R["pc_full"]])
    # KL match from the bank
    klP, klR = float(z["kl_window_P64"].mean()), float(z["kl_window_R_KL"].mean())
    tgt = R["kl"]["failing_target_factor"] * klP if fi == "kl_target12" else klP
    G["kl_match"] = gate({"kl_R_KL": klR, "kl_P64": klP, "rel_err": abs(klR / tgt - 1), "converged_in_job": bool(z["kl_converged"]),
                          "steps": int(len(z["kl_history"]))}, abs(klR / tgt - 1) <= R["kl"]["tol"], f"against {R['kl']['failing_target_factor']} x KL_P64",
                         abs(klR / (R["kl"]["failing_target_factor"] * klP) - 1), abs(klR / (R["kl"]["failing_target_factor"] * klP) - 1) > R["kl"]["tol"])
    # completeness
    c0 = E.completeness(recs["base"][:-1], n, bs, Dd["seed_base"])
    comp = {**done, "base": False} if fi == "completeness_drop" else done
    G["completeness"] = gate({"per_arm": comp, "steps_missing": missing_steps, "steps_not_done": not_done}, all(comp.values()) and not not_done,
                             "the base arm without its last answer", c0["pass"], not c0["pass"])
    # samples
    sp = jsonl(bank / "pilot/samples/pilot.jsonl")
    sfull = {x: jsonl(bank / f"gen_{x}/samples/full.jsonl") for x in ARMS}
    k8 = R["samples_per_arm"]
    s_ok = {"pilot": samples_ok(sp, precs, PILOT, k8), **{x: samples_ok(sfull[x], {x: recs[x]}, (x,), k8) for x in ARMS if done[x]}}
    s_fail = {"pilot": samples_ok(sp[:-1], precs, PILOT, k8), **{x: samples_ok(sfull[x][:-1], {x: recs[x]}, (x,), k8) for x in ARMS if done[x]}}
    sv = {k: (s_fail[k] if fi == "samples_drop" else v) for k, v in s_ok.items()}
    G["samples"] = gate(sv, all(sv.values()), "each file without its last row", s_fail, not any(s_fail.values()))
    # recovery (reported)
    cols = {x: [z[f"cols_{x}"][i].tolist() for i in range(len(blocks))] for x in [str(s) for s in z["arms"]]}
    Ecols = [items["sets"]["E"][str(b)] for b in blocks]
    assert cols["E"] == Ecols, "the bank's E is not the items'"
    rec_n = IE.overlap(cols["P64"], Ecols)["total"]
    G["recovery"] = {"value": rec_n, "null": items["known"]["recovery_null"], "pass": True, "reported": True, "failing_input": None, "failing_input_failed": True}

    # ---------------------------------------------------------------------------------------- rules
    core = [g for g in ("known_weights", "identity_restore", "penalty", "detector", "onset", "samples", "room", "positive_control") if not G[g]["pass"]]
    rules = {}
    Rv = {x: float(repv["base"].mean() - repv[x].mean()) for x in ARMS if x in repv and "base" in repv}
    Rb = {x: rb["base"] - rb[x] for x in ARMS if x in rb and "base" in rb}

    def lacking(arms):
        return [x for x in arms if not done[x]]

    def read(name, arms, fn, extra_gate=None):
        if core:
            rules[name] = {"reading": "cancelled", "why": f"gates failed: {core}"}
        elif extra_gate and not G[extra_gate]["pass"]:
            rules[name] = {"reading": "cancelled", "why": f"gate {extra_gate} failed"}
        elif lacking(arms):
            rules[name] = {"reading": "not read", "why": f"arms incomplete: {lacking(arms)}"}
        else:
            rules[name] = fn()

    others = [g for g in core if g != "positive_control"]
    if lacking(("base", "E")):
        rules["R1"] = {"reading": "not read", "why": f"arms incomplete: {lacking(('base', 'E'))}"}
    else:
        iv = E.interval(Rb["E"], q)
        ok1 = iv["lo"] > R["pc_full"] and not others and RE_p >= R["pc_pilot"]
        rules["R1"] = {"value": Rv["E"], **iv, "line": R["pc_full"], "reading": "read (R_E's interval above 0.15)" if ok1 else "cancelled",
                       **({} if ok1 else {"why": "R_E's interval not above 0.15" if iv["lo"] <= R["pc_full"] else f"gates failed: {core}"})}
    r1_ok = rules["R1"]["reading"].startswith("read")
    L = R["lines"]

    def gated(fn):
        def f():
            return fn() if r1_ok else {"reading": "cancelled", "why": "R1: the positive control's interval is not above 0.15"}
        return f

    def r2():
        with np.errstate(divide="ignore", invalid="ignore"):
            d = np.where(Rb["E"] == 0, np.nan, Rb["P64"] / Rb["E"])
        iv = E.interval(d, q)
        return {"value": Rv["P64"] / Rv["E"], **iv, "line": L["R2"], "reading": side3(iv, L["R2"], L["R2"], ("H_recipe holds", "H_recipe refuted", "not separated"))}

    def r3():
        d = Rb["P64"] - np.maximum(Rb["D"], Rb["A"])
        iv = E.interval(d, q)
        return {"expr": "R_P64 − max(R_D, R_A)", "better_single_factor": "D" if Rv["D"] >= Rv["A"] else "A",
                "value": Rv["P64"] - max(Rv["D"], Rv["A"]), **iv, "lines": [L["R3_holds"], L["R3_refuted"]],
                "reading": side3(iv, L["R3_holds"], L["R3_refuted"], ("H_product holds", "H_product refuted", "not separated"))}

    def r4():
        iv = E.interval(Rb["E"] - Rb["D"], q)
        s = "the direction suffices" if iv["hi"] < L["R4_suffices"] else "H_direction refuted" if iv["lo"] > L["R4_refuted"] else "not separated"
        return {"value": Rv["E"] - Rv["D"], **iv, "lines": [L["R4_suffices"], L["R4_refuted"]], "reading": s}

    cs = col["nll"]
    carms = [str(x) for x in col["arms"]]
    assert carms == list(ARMS), carms
    Mw = E.draw_matrix(cs.shape[1], R["n_boot"], R["boot_seed"])
    coll = {}
    for i, x in enumerate(ARMS[1:], start=1):
        dl = cs[i] - cs[0]
        coll[x] = {"delta_loss": float(dl.mean()), "delta_loss_interval": E.interval(dl[Mw].mean(1), q), "kl": float(col["kl"][i].mean()),
                   "kl_interval": E.interval(col["kl"][i][Mw].mean(1), q)}

    def r5():
        Rp = {k: Rv[k] for k in ("P16", "P64", "P256")}
        dl = {k: coll[k]["delta_loss"] for k in ("P16", "P64", "P256")}
        refuted = Rp["P256"] <= Rp["P64"] or dl["P256"] <= dl["P64"]
        return {"R": Rp, "delta_loss": dl, "effect_per_loss": {k: Rp[k] / dl[k] if dl[k] else None for k in Rp}, "P16_below_P64": Rp["P16"] < Rp["P64"],
                "reading": "H_dose refuted" if refuted else "H_dose not refuted (monotone)"}

    def r6():
        iv = E.interval(Rb["R_KL"] - Rb["R_norm"], q)
        return {"value": Rv["R_KL"] - Rv["R_norm"], **iv, "line": L["R6"], "reading": side3(iv, L["R6"], L["R6"], ("H_match holds", "H_match refuted", "not separated"))}

    read("R2", ("base", "E", "P64"), gated(r2))
    read("R3", ("base", "P64", "D", "A"), gated(r3))
    read("R4", ("base", "E", "D"), gated(r4))
    read("R5", ("base", "P16", "P64", "P256"), gated(r5))
    read("R6", ("base", "R_norm", "R_KL"), gated(r6), extra_gate="kl_match")
    boring = ("cancelled as unexplained (H_recipe refuted with the recovery count above 64)"
              if rules["R2"].get("reading") == "H_recipe refuted" and rec_n > L["boring_recovery"] else "not triggered")

    # ---------------------------------------------------------------------------------------- reported
    pw = IE.power_halfwidth(prep["base"] - prep["E"], R["power"]["n_target"], R["power"]["z"])
    da_h = z["delta_a_half"]
    stab = IE.stability(da_h[0], da_h[1], z["u_proj"], items["per_block"])
    rk_signed = IE.rankings(z["delta_a"], z["u_proj"], items["ks"], items["per_block"])
    assert all(rk_signed[k] == cols[k] for k in ("D", "A", *items["ks"])), "the bank's sets are not the rankings of its own delta_a"
    recov = {f"{k}_and_E": IE.overlap(rk_signed[k], Ecols)["total"] for k in ("D", "A", *items["ks"], "P64_signed_pos", "P64_signed_neg", "A_signed")}
    per_arm = {}
    for x in ARMS:
        rr = recs[x]
        row = {"n": len(rr), "complete": done[x]}
        if done[x]:
            acc = np.array([r["accuracy"] for r in rr], dtype=np.float64)
            row.update({"rep": float(repv[x].mean()), "rep_interval": E.interval(rb[x], q), "accuracy": float(acc.mean()), "accuracy_interval": E.interval(acc[Mb].mean(1), q),
                        "cut": float(np.mean([r["cut"] for r in rr])), "cap_hit": float(np.mean([r["cap_hit"] for r in rr])),
                        "boxed": float(np.mean([r["boxed"] for r in rr])), "n_new_median": float(np.median([r["n_new"] for r in rr])),
                        "onset_first_km": IE.kaplan_meier_median([r["onset_first"] for r in rr], cap),
                        "onset_second_km": IE.kaplan_meier_median([r["onset_second"] for r in rr], cap),
                        "onset_first_km_boot_not_reached": float(np.mean([IE.kaplan_meier_median([rr[i]["onset_first"] for i in row], cap)["median"] is None
                                                                          for row in Mb])),
                        "km_first": IE.kaplan_meier([r["onset_first"] for r in rr], cap)})
            if x != "base" and done["base"]:
                row.update({"R": Rv[x], "R_interval": E.interval(Rb[x], q)})
            if x != "base":
                row.update(coll[x])
                if "R" in row:
                    row["R_per_delta_loss"] = row["R"] / row["delta_loss"] if row["delta_loss"] else None
        per_arm[x] = row
    repro = {}
    for x in ("base", "E"):
        if done[x]:
            g0 = recs[x][:n_pilot]
            repro[x] = {"ids_equal": sum(p["ids"] == g["ids"] for p, g in zip(precs[x], g0)), "of": n_pilot}
    tps = {k: [round(b["tokens_per_second"]) for b in m.get("batches", [])] for k, m in M_.items() if m.get("batches")}
    gpu_s = sum(m["timing_s"].get("wall_total", m["timing_s"].get("wall_so_far", 0)) for m in M_.values())

    # ---------------------------------------------------------------------------------------- exit code
    gates_failed = [g for g, x in G.items() if not x["pass"]]
    fi_not_failing = [g for g, x in G.items() if not x["failing_input_failed"]]
    incomplete = bool(missing_steps or not_done or not all(done.values()))
    code = 1 if fi_not_failing else 3 if not G["known_number"]["pass"] else 5 if incomplete else \
        4 if gates_failed or any(r.get("reading") == "cancelled" for r in rules.values()) else 0
    why = {1: f"failing inputs that did not fail: {fi_not_failing}", 3: "the known number did not reproduce", 5: f"incomplete: missing {missing_steps}, "
           f"not done {not_done}, arms incomplete {[x for x in ARMS if not done[x]]}", 4: f"gates failed {gates_failed} or a rule cancelled", 0: "full read"}[code]
    git = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    one = {s: next((r for r in recs[s] if r["rep"]), None) for s in ("base",)} if done["base"] else {}
    verdict = {"inputs": {"bank": str(bank), "items_sha256": isha, "failing_input": fi, "n_boot": R["n_boot"], "seed": R["boot_seed"], "git": git,
                          "spec": "studies/instruments/SPEC_instruments.md §4; amendments 10-14, 30-32"},
               "exit": code, "exit_reason": why, "gates": G, "gates_failed": gates_failed, "rules": rules, "H_boring": boring,
               "reported": {"per_arm": per_arm, "power": {**pw, "line": R["power"]["line"], "above_line": pw["halfwidth"] > R["power"]["line"]},
                            "stability": {**stab, "prediction_top_overlap": [80, 60, 110]}, "recovery": {**recov, "null": items["known"]["recovery_null"]},
                            "kl": {"P64": klP, "R_KL": klR, "history": z["kl_history"].tolist()}, "pilot_rep": {x: float(v.mean()) for x, v in prep.items()},
                            "pilot_vs_full_first_batch": repro, "tokens_per_second": tps, "step_wall_seconds_sum": gpu_s,
                            "E_formula_vs_released": rk.get("E_formula_vs_released")},
               "predictions_45": PRED_45, "grid_14": GRID_14,
               "sample_rep_answer": None if not one or one.get("base") is None else {k: one["base"][k] for k in ("problem_index", "rep_ngram", "onset_first", "onset_second", "n_new")}}
    out = pathlib.Path(a.out) / (f"failing_input_{fi}" if fi else "")
    out.mkdir(parents=True, exist_ok=True)
    (out / "verdict_e2.json").write_text(json.dumps(jsonable(verdict), indent=1))
    rows = [f"# E2 grid{' (failing input ' + fi + ')' if fi else ''}", "", f"Bank `{bank}`; verdict `{out / 'verdict_e2.json'}`; exit {code} ({why}).", "",
            "| rule | prediction | outcome | reading |", "|---|---|---|---|"]
    for g14, k in zip(GRID_14, ("R1", "R2", "R3", "R4", "R5", "R6")):
        x = rules[k]
        o = f"{fmt(x.get('value'))} [{fmt(x.get('lo'))}, {fmt(x.get('hi'))}]" if "lo" in x else json.dumps(jsonable(x.get("R", x.get("why", ""))))
        o = f"{x['expr']} (better single factor {x['better_single_factor']}) {o}" if "expr" in x else o
        rows.append(g14[:-len("| | |")] + f"| {o} | {x['reading']} |")
    rows += ["", "| arm | rep [95%] | R [95%] | Δloss | KL | accuracy | onset median (first; second) | first-onset median not reached, share of draws |",
             "|---|---|---|---|---|---|---|---|"]
    for x in ARMS:
        r = per_arm[x]
        if r["complete"]:
            rows.append(f"| {x} | {fmt(r['rep'])} [{fmt(r['rep_interval']['lo'])}, {fmt(r['rep_interval']['hi'])}] | "
                        f"{fmt(r.get('R'))} [{fmt(r.get('R_interval', {}).get('lo'))}, {fmt(r.get('R_interval', {}).get('hi'))}] | {fmt(r.get('delta_loss'), 4)} | "
                        f"{fmt(r.get('kl'), 4)} | {fmt(r['accuracy'])} | {r['onset_first_km']['median']}; {r['onset_second_km']['median']} | "
                        f"{fmt(r['onset_first_km_boot_not_reached'])} |")
    (out / "GRID_e2.md").write_text("\n".join(rows) + "\n")

    for g, x in G.items():
        fs = "none" if x["failing_input"] is None else ("fails" if x["failing_input_failed"] else "DOES NOT FAIL")
        print(f"GATE {g}: {'pass' if x['pass'] else 'FAIL'} (failing input {fs})")
    for k, x in rules.items():
        val = (f"{fmt(x['value'])} [{fmt(x['lo'])}, {fmt(x['hi'])}]" if "lo" in x else
               f"R {json.dumps({a: round(v, 3) for a, v in x['R'].items()})}, dloss {json.dumps({a: round(v, 5) for a, v in x['delta_loss'].items()})}" if "R" in x else "")
        val = f"{x['expr']} (better single factor {x['better_single_factor']}) {val}" if "expr" in x else val
        print(f"RULE {k}: {val} -> {x['reading']}" + (f" ({x['why']})" if "why" in x else ""))
    print("ONSET first-occurrence Kaplan-Meier median (exact), share of draws not reached: " +
          "; ".join(f"{x} {per_arm[x]['onset_first_km']['median']} ({per_arm[x]['onset_first_km_boot_not_reached']:.3f})" for x in ARMS if per_arm[x]["complete"]))
    print(f"H_boring: {boring}; recovery P64 and E {rec_n} of 128 (null 8.7 [4, 13]); stability top-64 overlap {stab['top_overlap']['total']}, "
          f"Spearman {[round(s, 3) for s in stab['spearman_per_block']]}; power half-width {pw['halfwidth']:.3f} (line {R['power']['line']})")
    print(why)
    if fi:
        tg = MODES[fi]
        if G[tg]["pass"]:
            print(f"BROKEN: the failing input {fi} passed gate {tg}")
            sys.exit(1)
        print(f"FAILING_INPUT {fi}: gate {tg} failed, as it must; exit {code}")
    print(f"VERDICT_E2 exit {code}")
    sys.exit(code)


if __name__ == "__main__":
    main()
