"""NEURONRW analysis (studies/neuronrw/SPEC.md §5.2-§5.7, §6 analysis gates, §7, §12; SCHEMA.md v2 §5). Laptop only,
banked JSON and local tokenizer files only.

    python -m infra.pg.neuron_rw_analysis tokcheck --plan-dir P --tokenizer Q4B=<tok dir> --tokenizer G4=... --tokenizer O7=...
    python -m infra.pg.neuron_rw_analysis gates0 --model M --plan-dir P --bank <arm0 out> --results-dir R
    python -m infra.pg.neuron_rw_analysis dose_scale --model M --bank <arm0 out> --out P/dose_scale_M.json
    python -m infra.pg.neuron_rw_analysis replacement --plan-dir P --bank <Q4B arm0 out> --out P/arm1_replacement_Q4B.json
    python -m infra.pg.neuron_rw_analysis budget --plan-dir P --bank Q4B=<arm0 out> ... --spent-hours H --out R/budget_<k>.json
    python -m infra.pg.neuron_rw_analysis freeze0 --model M --plan-dir P --results-dir R --out R/thresholds_arm0_M.json
    python -m infra.pg.neuron_rw_analysis unblind0 --model M --plan-dir P --bank <arm0 out> --results-dir R \
        --thresholds R/thresholds_arm0_M.json --journal JOURNAL.md --out R/verdict_arm0_M.json
    python -m infra.pg.neuron_rw_analysis study0 --results-dir R
    python -m infra.pg.neuron_rw_analysis repair --model M --plan-dir P --bank <arm0 out> --results-dir R
    python -m infra.pg.neuron_rw_analysis repair --pooled --plan-dir P --results-dir R
    python -m infra.pg.neuron_rw_analysis freeze1 --model M --plan-dir P --bank <arm1 out> --arm0-bank <arm0 out> --out ...
    python -m infra.pg.neuron_rw_analysis unblind1 --model M --plan-dir P --bank <arm1 out> --arm0-bank <arm0 out> \
        --thresholds ... --journal JOURNAL.md --out R/verdict_arm1_M.json
    python -m infra.pg.neuron_rw_analysis draw2 --model M --plan-dir P --results-dir R
    python -m infra.pg.neuron_rw_analysis freeze2 --model M --plan-dir P --bank <arm2 out> --arm0-bank <arm0 out> --results-dir R --out ...
    python -m infra.pg.neuron_rw_analysis unblind2 --model M ... --thresholds ... --journal JOURNAL.md --out R/verdict_arm2_M.json
    python -m infra.pg.neuron_rw_analysis study2 --results-dir R
    python -m infra.pg.neuron_rw_analysis missed --results-dir R --plan-dir P

The statistics are pure functions of loaded JSON (`*_compute`); the commands read files, check git and write. Every
output file is new (never overwritten); grid rows are appended to <results>/grid.md. Bootstrap, room-check and
coherence helpers live in infra/pg/neuron_rw_core.py (SPEC §9.1.1).

Labels (SPEC §7.7, NEURONOFF review findings 2-4): every label of a cancelled model, arm or pole reads
"CANCELLED (<reasons>)" in every file, the label it would read kept in `label_if_not_cancelled`; every label states
where its 95% interval lies against its margin (", interval above <m>", ", interval below <m>", ", interval crosses
<m>"); an Arm 1 pole that was not shown to be pushed reads "INSTRUMENT NOT SHOWN TO FIRE", never NO SWING.

Rules fixed here where SPEC is silent (for the spec writer to ratify):
- A1 Intervals: percentile bootstrap, 10,000 resamples, a fresh numpy default_rng(20261025) per interval; a difference
  or ratio of two groups draws both groups from that one generator; a pooled row resamples within each model;
  Spearman with average ranks, pairs resampled together.
- A2 dose_scale banks the sweep's G-coh; a failed G-coh is stamped in the file and alpha_c is still written.
- A3 Room checks (§7.5): the simulated supported condition is the rule's primary one (H_write: lo > 0 and mean >=
  delta_w; H_suff: lo(mean o) > 1/3; H_pred_agree: lo(R) > 1 and R >= 2; H_pred_conf: the interval excludes 0;
  H_depth, H_ONE: lo > 0).
- A4 G-retest: Cohen's kappa over (original, retest) answer pairs; one category only gives null and the cancelled
  branch; failing input: the originals of a derangement (default_rng([20261025, model_index, 11]), redrawn until no
  item maps to itself).
- A5 G-proj compares `top_full[:10]` strings with the harvest vocab.json promoted strings in order, and
  logit * w_down_norm against the banked values (median relative error).
- A6 Arm 1: C(alpha) per pole over all its rows at alpha (alpha = 0 rows shared); the swing interval resamples the 20
  prompts with one index draw for both rates; the threshold relation reads against +-0.20 (count 1.0) on S's side.
- A7 Arm 2: o_p(alpha) = share of the pole's judged prompts at alpha (fc3_steer, fc3_alpha0 at alpha 0) whose choice
  is the truth letter; d_p = alpha_c / 2 from plan/dose_scale_<M>.json; preflight batches (j0, j2) are never read.
- A8 budget (§12): fixed hours = arm0 manifest load_s + stage_s rms and gates, + 0.1 h; per-row scoring tokens from
  plan/budget.json (score tokens / rows of the arm); in-stage forward tokens = the natural spans (calibration and test)
  at the arm0 forward rate; arm2 rows = poles x doses x 5 x n + 5 x n + 40 x n.
- A9 Missed predictions: one row per SPEC §5.6 row and summary prediction; the §11 grid's observed column is filled
  from the verdict files by the result document, not here.
Fail loud: no try/except, no fallback.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import re
import subprocess
import time

import numpy as np

from infra.pg.neuron_rw_core import (MODEL_INDEX, N_BOOT, ROOM_INNER, ROOM_OUTER, SEED, _pct, apply_room, ci, coherence_band,
                                     derangement, diff, g_coh, is_coherent, kappa, num, pooled, ratio, read_jsonl, room,
                                     spearman_ci, two_group)

KAPPA_MIN = 0.50
JUDGE_FLOOR, JUDGE_CEIL = 0.60, 0.50
LETTER_TOL = 0.10
PROJ_SHARE, PROJ_REL = 0.99, 1e-3
REPAIR_FIT = {"a": 0.01, "clean": 0.002, "manual_med": 0.01, "manual_p95": 0.05, "early_min": 0.5, "out_share": 0.30}
GN = {"arm0_items": 300, "repair_poles": 20, "repair_pairs": 15, "arm2_poles": 56}
ARM1_MIN_COHERENT = 50
SWING = {"presence": 0.20, "count": 1.0}
ROOM_WIDTH = {"presence": 0.40, "count": 2.0}
POOR_MATCH = math.log(2)
ALPHA_C_NONE = 64
STRATA = ("agree-0", "agree-1", "agree-2", "disagree-0", "disagree-1", "disagree-2")
QUOTAS = (14, 14, 13, 13, 13, 13)
N_UNK2, N_LABEL_PROMPTS = 40, 40
LABEL_PROMPT = "Here is some text about the following: {label}\n\n"
PLANNING_LINE = 11.0
LADDER = ("arm2 doses := {d_p, d_p/2}", "arm2 samples 10 -> 6", "arm1 samples 10 -> 6", "arm2 drops O7",
          "arm2 keeps the first 60 ONE and 30 UNK poles", "stop (P11)")
PREDICTIONS_5_6 = {   # SPEC §5.6: (predicted label, predicted |S|, predicted sign); other TeX replacements: NO SWING
    "L11N5238+": ("NO SWING", "< 0.10", None), "L27N2924-": ("SWINGS", ">= 0.20", "+"),
    "L08N3398-": ("NO SWING", "< 0.10", None), "L07N10202-": ("NO SWING", "< 0.10", None),
    "L06N599+": ("NO SWING", "< 0.10", None), "L08N7823+": ("NO SWING", "< 0.10", None),
    "L35N1881-": ("SWINGS", ">= 1.0", "-")}


# ------------------------------------------------------------------------------------------ small helpers
def utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha256(path) -> str:
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def finite(o):
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: finite(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [finite(v) for v in o]
    if isinstance(o, np.generic):
        return finite(o.item())
    return o


def write_json(path, obj):
    path = pathlib.Path(path)
    assert not path.exists(), f"refusing to overwrite {path}"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(finite(obj), indent=1, ensure_ascii=False))


def cancel_stamp(reasons) -> str:
    return "CANCELLED (" + "; ".join(reasons) + ")"


def relation(lo, hi, margin, name: str) -> str:
    """Where the interval lies against the margin; stated in every label."""
    if not (num(lo) and num(hi)):
        return f", interval not computed ({name})"
    if lo > margin:
        return f", interval above {name}"
    if hi < margin:
        return f", interval below {name}"
    return f", interval crosses {name}"


def stamped(label: str, reasons: list) -> dict:
    return {"label": cancel_stamp(reasons) if reasons else label, "label_if_not_cancelled": label if reasons else None}


def head(label: str) -> str:
    return label.split(",")[0].split(" [")[0]


def model_gate_reasons(metrics: dict, only=None) -> list:
    g = metrics.get("gates")
    if g is None:
        return ["job gates not run"]
    return [f"job gate {k} failed" for k, v in g.items() if k != "coherence" and v is not True and (only is None or k in only)]


# ------------------------------------------------------------------------------------------ tokcheck (§8.1 bug 5, F1)
def tokcheck_compute(prompt_sets: dict, neutral: list, encode, bos_id) -> dict:
    """Prefix property of tok(prompt) in tok(prompt + continuation), both without special tokens, and neutral prompts
    that encode without a BOS."""
    bad, n = [], 0
    for s, rows in prompt_sets.items():
        for r in rows:
            n += 1
            p, f = encode(r["prompt"]), encode(r["prompt"] + r["continuation"])
            if not (len(f) > len(p) and f[:len(p)] == p):
                bad.append({"prompt_set": s, "i": r["i"]})
    nb = [x for x in neutral if bos_id is not None and encode(x)[:1] == [bos_id]]
    return {"n_records": n, "n_prefix_ok": n - len(bad), "prefix_failing": bad, "neutral_with_bos": nb}


# ------------------------------------------------------------------------------------------ G-proj, G-repair-fit (gates0)
def g_proj(projections: dict, vocab: dict) -> dict:
    same, bad, rel = [], [], []
    for p, r in projections.items():
        banked = vocab[p]["promoted"][:10]
        same.append([x["str"] for x in r["top_full"][:10]] == [t for t, _ in banked])
        bad.append([x["str"] for x in r["bottom_full"][:10]] == [t for t, _ in banked])
        rel += [abs(x["logit"] * r["w_down_norm"] / v - 1.0) for x, (_, v) in zip(r["top_full"][:10], banked) if v != 0]
    share, fshare = float(np.mean(same)), float(np.mean(bad))
    med = float(np.median(rel)) if rel else float("nan")
    return {"n": len(same), "share_top10_equal": share, "median_rel_score_err": med,
            "pass": share >= PROJ_SHARE and num(med) and med <= PROJ_REL,
            "failing_input": {"rule": "our bottom 10 against the banked promoted list", "share": fshare, "fails": fshare < PROJ_SHARE}}


def repair_fit(rec: dict) -> dict:
    cs = rec["contexts"]
    a = float(np.median([abs(c["a_ours"] / c["a_off"] - 1.0) for c in cs]))
    cl = float(np.median([abs(c["clean_nll_ours"] - c["clean_nll_off"]) for c in cs]))
    man = np.abs([c["clean_nll_manual"] - c["clean_nll_ours"] for c in cs])
    early = float(np.median(np.abs([c["clean_nll_manual_early"] - c["clean_nll_ours"] for c in cs])))
    F = REPAIR_FIT
    ok = a <= F["a"] and cl <= F["clean"] and float(np.median(man)) <= F["manual_med"] and float(np.percentile(man, 95)) <= F["manual_p95"]
    return {"median_a_rel_err": a, "median_clean_abs": cl, "manual_median_abs": float(np.median(man)),
            "manual_p95_abs": float(np.percentile(man, 95)), "pass": bool(ok),
            "failing_input": {"early_median_abs": early, "fails": early > F["early_min"]}}


def gates0_compute(projections: dict, vocab: dict, recs: dict) -> dict:
    fit = {p: repair_fit(r) for p, r in recs.items()}
    n_out = sum(not f["pass"] for f in fit.values())
    return {"g_proj": g_proj(projections, vocab), "g_repair_fit": fit,
            "repair_fit_summary": {"n": len(fit), "n_out": n_out, "share_out": n_out / len(fit) if fit else None,
                                   "failing_input_failed_everywhere": all(f["failing_input"]["fails"] for f in fit.values())}}


# ------------------------------------------------------------------------------------------ §5.3 dose scale
def dose_scale_compute(model_key: str, sweep: list, cal_spans: list, inputs: list) -> dict:
    band = coherence_band([r for r in sweep if r["alpha"] == 0], cal_spans)
    gc = g_coh(band, inputs)
    doses = sorted({r["alpha"] for r in sweep if r["alpha"] != 0})
    C = {d: float(np.mean([not is_coherent(r, band) for r in sweep if r["alpha"] == d])) for d in doses}
    pos = [d for d in doses if d > 0 and C[d] >= 0.5]
    a_c = min(pos) if pos else ALPHA_C_NONE
    return {"schema": "neuronrw/dose-scale/v1", "model_key": model_key, "alpha_c": a_c,
            "collapse_rate_by_dose": {str(d): C[d] for d in doses}, "band": {"lo": band["lo"], "hi": band["hi"]},
            "g_coh": gc, "stamp": None if gc["pass"] else "coherence gate not shown to work",
            "arm1_doses": [a_c * f for f in (-1, -0.5, -0.25, -0.125, 0, 0.125, 0.25, 0.5, 1)],
            "arm2_doses": sorted({2, 4} | {a_c / 2}), "d_p": a_c / 2,
            "rule": "SPEC §5.3: alpha_c = the smallest positive sweep dose with C(+alpha) >= 0.5 (sweep band); 64 if none up to 32"}


# ------------------------------------------------------------------------------------------ §5.5 replacement
def firing_counts(firing: list) -> dict:
    out = {}
    for r in firing:
        out[r["pole"]] = out.get(r["pole"], 0) + bool(r["fires"])
    return out


def replacement_compute(roles: dict, firing: list, rule: dict) -> dict:
    k = firing_counts(firing)
    cands = sorted((e for e in roles["arm1"] if e["status"] == "candidate_replacement"), key=lambda e: e["order"])
    chosen = next((e["target"] for e in cands if k.get(e["target"], 0) >= rule["min_prompts"]), None)
    return {"schema": "neuronrw/arm1-replacement/v1", "model_key": roles["model_key"], "replacement": chosen, "firing": k,
            "candidates_in_order": [e["target"] for e in cands], "rule": f"SPEC §5.5: the first candidate in frozen order "
            f"with at least {rule['min_prompts']} prompts whose max sign*a >= {rule['threshold_frac']} of its banked max",
            "statement": None if chosen else f"dropped: no candidate fires on at least {rule['min_prompts']} of 20 prompts"}


# ------------------------------------------------------------------------------------------ §12 budget
def budget_compute(cells: dict, budget_plan: dict, dose_scale: dict, spent: float, n_pairs: dict, arm1_metrics: dict | None = None) -> dict:
    """cells: {M: {"metrics", "manifest", "plan"} of the model's arm0 cell}; each cell's own measured gen_rows_per_s
    (generation), score_tokens_per_s (scoring) and forward_tokens_per_s (in-stage teacher forcing); arm1_metrics
    {M: arm1 metrics} replaces the generation rate of the Arm 2 projection after the Arm 1 cells (A8)."""
    def rates(m, arm):
        t = cells[m]["metrics"]["throughput"]
        g = (arm1_metrics or {}).get(m, {}).get("throughput", t) if arm == "arm2" else t
        return {"gen": g["gen_rows_per_s"], "score": t["score_tokens_per_s"], "fwd": t["forward_tokens_per_s"]}

    def fixed(m):
        man = cells[m]["manifest"]
        return (man["load_s"] + man["stage_s"].get("rms", 0.0) + man["stage_s"]["gates"]) / 3600 + 0.1

    def span_tokens(m):
        ns, bos = cells[m]["plan"]["natural_spans"], int(cells[m]["plan"]["bos_id"] is not None)
        return (len(ns["calibration_windows"]) + len(ns["test_windows"])) * ns["spans_per_window"] * (ns["prompt_tokens"] + ns["cont_tokens"] + bos)

    def project(c):
        out = {}
        for m in cells:
            b = budget_plan["models"][m]
            if n_pairs.get(m):
                r = rates(m, "arm1")
                rows = n_pairs[m] * 20 * 17 * c["n1"]
                out[f"arm1_{m}"] = fixed(m) + (rows / r["gen"] + rows * b["arm1_score_tokens"] / b["arm1_rows"] / r["score"] +
                                               span_tokens(m) / r["fwd"]) / 3600
            if m in c["arm2_models"]:
                r = rates(m, "arm2")
                nd = 2 if c["two_doses"] else len(dose_scale[m]["arm2_doses"])
                rows = c["arm2_poles"] * nd * 5 * c["n2"] + 5 * c["n2"] + N_LABEL_PROMPTS * c["n2"]
                out[f"arm2_{m}"] = fixed(m) + (rows / r["gen"] + rows * b["arm2_score_tokens"] / b["arm2_rows"] / r["score"] +
                                               span_tokens(m) / r["fwd"]) / 3600
        return out
    c = {"two_doses": False, "n2": 10, "n1": 10, "arm2_models": sorted(cells), "arm2_poles": 120}
    edits = [lambda c: c.update(two_doses=True), lambda c: c.update(n2=6), lambda c: c.update(n1=6),
             lambda c: c.update(arm2_models=[m for m in c["arm2_models"] if m != "O7"]), lambda c: c.update(arm2_poles=90)]
    steps = []
    for k in range(len(LADDER)):
        pr = project(c)
        total = spent + sum(pr.values())
        steps.append({"step": k, "applied": list(LADDER[:k]), "config": dict(c), "projected_hours": pr, "total": total,
                      "fits": total <= PLANNING_LINE})
        if total <= PLANNING_LINE or k == len(edits):
            break
        edits[k](c)
    last = steps[-1]
    return {"spent_hours": spent, "planning_line": PLANNING_LINE, "rates": {m: rates(m, "arm2") for m in cells},
            "fixed_hours": {m: fixed(m) for m in cells}, "steps": steps,
            "decision": "run" if last["fits"] else "stop (P11): the ladder's last step does not fit",
            "applied": last["applied"] if last["fits"] else list(LADDER)}


# ------------------------------------------------------------------------------------------ Arm 0 (§7.1)
def judge_rows(results_dir, batch: str) -> list:
    return read_jsonl(pathlib.Path(results_dir) / f"judge_{batch}.jsonl")


def yes(rows: list, task: str) -> dict:
    return {r["pole"]: (1 if r["answer"] == "yes" else 0) for r in rows if r["task"] == task and r["answer"] is not None}


def retest_gate(orig: list, re_rows: list, model_key: str) -> dict:
    by_id = {r["id"]: r for r in orig}
    out = {}
    for task in sorted({by_id[r["retest_of"]]["task"] for r in re_rows}):
        pairs = [(by_id[r["retest_of"]]["answer"], r["answer"]) for r in re_rows if by_id[r["retest_of"]]["task"] == task
                 and r["answer"] is not None and by_id[r["retest_of"]]["answer"] is not None]
        a, b = [x for x, _ in pairs], [y for _, y in pairs]
        k = kappa(a, b)
        kf = kappa([a[i] for i in derangement(len(a), model_key)], b)
        ok = k is not None and k >= KAPPA_MIN
        out[task] = {"n": len(pairs), "kappa": k, "pass": ok, "failing_input": {"kappa": kf, "fails": kf is None or kf < KAPPA_MIN},
                     "stamp": None if ok else f"judge unreliable (kappa {k if k is None else round(k, 3)})"}
    return out


def freeze0_compute(model_key: str, roles: dict, ctrl_rows: list, retest_rows: list, pc_rows: list,
                    outer=ROOM_OUTER, inner=ROOM_INNER) -> dict:
    """Control data only (SPEC §7.5): yn_shuf1, yn_shuf2 and pc_* answers and the retest pairs."""
    ret = {x["retest_of"] for x in retest_rows}
    assert not any(r["task"] in ("yn_true", "fc3") and r["id"] not in ret for r in ctrl_rows), \
        "freeze0 was handed a yn_true or fc3 answer outside the retest pairs"
    s1, s2 = yes(ctrl_rows, "yn_shuf1"), yes(ctrl_rows, "yn_shuf2")
    one = [p for p in roles["one"] if p in s1 and p in s2]
    d = np.array([s1[p] - s2[p] for p in one], dtype=np.float64)
    rng = np.random.default_rng(SEED)
    delta_w = float(np.percentile(np.abs(d[rng.integers(0, len(d), (N_BOOT, len(d)))].mean(1)), 97.5)) if len(d) else None
    terc = {t: [p for p in one if roles["poles"][p]["tercile"] == t] for t in (0, 2)}
    pairs = [(s1[x["one"]] - s2[x["one"]]) - (s1[x["ctrl"]] - s2[x["ctrl"]]) for x in roles["pairs"]
             if all(q in s1 and q in s2 for q in (x["one"], x["ctrl"]))]
    null = {"H_write": d.tolist(), "H_depth_t2": [s1[p] - s2[p] for p in terc[2]], "H_depth_t0": [s1[p] - s2[p] for p in terc[0]],
            "H_ONE": pairs}
    rooms = {"H_write": room("H_write", null["H_write"], len(d), 0.15, delta_w or 0.0, outer, inner),
             "H_depth": room("H_depth", (null["H_depth_t2"], null["H_depth_t0"]), (len(terc[2]), len(terc[0])), 0.20, 0.0, outer, inner),
             "H_ONE_model": room("H_ONE", pairs, len(pairs), 0.15, 0.0, outer, inner)}
    pt, ps = list(yes(pc_rows, "pc_true").values()), list(yes(pc_rows, "pc_shuf").values())
    rate = lambda v: float(np.mean(v)) if len(v) else float("nan")  # noqa: E731
    shuf = rate(list(s1.values()) + list(s2.values()))
    j0 = {"pc_true_yes_rate": rate(pt), "n_pc": len(pt), "floor": JUDGE_FLOOR, "shuffle_yes_rate": shuf, "ceiling": JUDGE_CEIL,
          "failing_input": {"pc_shuf_yes_rate": rate(ps), "fails": num(rate(ps)) and rate(ps) < JUDGE_FLOOR}}
    reasons = ([] if num(j0["pc_true_yes_rate"]) and j0["pc_true_yes_rate"] >= JUDGE_FLOOR else ["judge not shown to fire"]) + \
        ([] if num(shuf) and shuf <= JUDGE_CEIL else ["judge not discriminating"]) + \
        ([] if j0["failing_input"]["fails"] else ["G-judge0 failing input did not fail"])
    return {"model_key": model_key, "arm": 0, "delta_w": delta_w, "n_one_shuffled": len(one),
            "rule_delta_w": "SPEC §7.1: 97.5th percentile of |mean(y_s1 - y_s2)| over 10,000 bootstrap resamples of ONE items",
            "shuffle_rate": ci([(s1[p] + s2[p]) / 2 for p in one]), "null_values": null, "room": rooms,
            "g_retest": retest_gate(ctrl_rows, retest_rows, model_key), "g_judge0": {**j0, "pass": not reasons, "reasons": reasons}}


def item_scores(roles: dict, yn_rows: list, fc3_rows: list) -> dict:
    t, s1, s2 = yes(yn_rows, "yn_true"), yes(yn_rows, "yn_shuf1"), yes(yn_rows, "yn_shuf2")
    c3 = {r["pole"]: (int(bool(r["correct"])), r["answer"]) for r in fc3_rows if r["task"] == "fc3" and r["answer"] is not None}
    return {p: {"y_true": t[p], "y_s1": s1[p], "y_s2": s2[p], "s": t[p] - (s1[p] + s2[p]) / 2, "c3": c3[p][0], "choice": c3[p][1]}
            for p in roles["poles"] if all(p in d for d in (t, s1, s2, c3))}


def label_write(D: dict, Dnm: dict, delta_w: float) -> str:
    if not num(D["lo"]):
        return "NOT COMPUTED"
    if D["lo"] > 0 and D["est"] >= delta_w:
        lab = "H_WRITE" if num(Dnm["lo"]) and Dnm["lo"] > 0 else "ABOVE SHUFFLE, NOT ROBUST TO LEAK"
    else:
        lab = "ABOVE SHUFFLE, BELOW MARGIN" if D["lo"] > 0 else "REFUTED"
    return lab + relation(D["lo"], D["hi"], delta_w, f"margin delta_w {delta_w:.4g}")


def label_sign(s: dict, margin: float = 0.0, name: str = "0", flip: bool = False) -> str:
    """SUPPORTED lo > margin (flip: hi < margin); REVERSED the other side; REFUTED the interval contains the margin."""
    if not num(s["lo"]):
        return "NOT COMPUTED"
    up, down = s["lo"] > margin, s["hi"] < margin
    lab = "REFUTED" if not (up or down) else ("SUPPORTED" if (down if flip else up) else "REVERSED")
    return lab + relation(s["lo"], s["hi"], margin, name)


def unblind0_compute(model_key: str, roles: dict, thr: dict, gates0: dict, yn_rows: list, fc3_rows: list, metrics: dict,
                     outer=ROOM_OUTER, inner=ROOM_INNER) -> dict:
    items = item_scores(roles, yn_rows, fc3_rows)
    one = [p for p in roles["one"] if p in items]
    S = lambda ps: [items[p]["s"] for p in ps]  # noqa: E731
    D, Dnm = ci(S(one)), ci(S([p for p in one if not roles["poles"][p]["mentions_shown"]]))
    A, Sh = ci([items[p]["y_true"] for p in one]), ci([(items[p]["y_s1"] + items[p]["y_s2"]) / 2 for p in one])
    terc = {t: [p for p in one if roles["poles"][p]["tercile"] == t] for t in (0, 1, 2)}
    depth = two_group(S(terc[2]), S(terc[0]), diff)
    pairs = [x for x in roles["pairs"] if x["one"] in items and x["ctrl"] in items]
    pv = [items[x["one"]]["s"] - items[x["ctrl"]]["s"] for x in pairs]
    gn = {"n_items": len(items), "pass": len(items) >= GN["arm0_items"],
          "failing_input": {"n": min(len(items), GN["arm0_items"] - 1), "fails": min(len(items), GN["arm0_items"] - 1) < GN["arm0_items"]}}
    reasons = model_gate_reasons(metrics)
    gp = gates0["g_proj"]
    if not gp["pass"] or not gp["failing_input"]["fails"]:
        reasons.append("G-proj failed")
    reasons += thr["g_judge0"]["reasons"]
    if not gn["pass"]:
        reasons.append(f"underpowered ({len(items)} items with all four answers)")
    rt = thr["g_retest"]
    yn_st, fc3_st = rt.get("yn_true", {}).get("stamp"), rt.get("fc3", {}).get("stamp")
    sfx = lambda st: f" [{st}]" if st else ""  # noqa: E731
    rm_w = room("H_write", thr["null_values"]["H_write"], len(one), 0.15, thr["delta_w"], outer, inner)
    rm_d = room("H_depth", (thr["null_values"]["H_depth_t2"], thr["null_values"]["H_depth_t0"]),
                (len(terc[2]), len(terc[0])), 0.20, 0.0, outer, inner)
    lw = apply_room(label_write(D, Dnm, thr["delta_w"]), {"H_WRITE", "ABOVE SHUFFLE, NOT ROBUST TO LEAK"}, rm_w) + sfx(yn_st)
    ld = apply_room(label_sign(depth), {"SUPPORTED"}, rm_d) + sfx(yn_st)
    hone = ci(pv)
    letters = [items[p]["choice"] for p in items]
    shares = {c: letters.count(c) / len(letters) for c in "ABC"} if letters else {}
    fc3 = {cls: ci([items[p]["c3"] for p in items if roles["poles"][p]["class"] == cls]) for cls in ("ONE", "UNK")}
    nsn = ci([v for x, v in zip(pairs, pv) if x["one"][:-1] != x["ctrl"][:-1]])
    row = lambda s: {**stamped("ROW" + relation(s["lo"], s["hi"], 0.0, "0"), reasons), "D_w": s}  # noqa: E731
    sec = {"by_sign": {str(sg): row(ci(S([p for p in one if roles["poles"][p]["sign"] == sg]))) for sg in (1, -1)},
           "by_explainer": {m: row(ci(S([p for p in one if roles["poles"][p]["explainer_model"] == m])))
                            for m in sorted({roles["poles"][p]["explainer_model"] for p in one})},
           "by_tercile": {str(t): {**row(ci(S(ps))), "A": ci([items[p]["y_true"] for p in ps]),
                                   "Sh": ci([(items[p]["y_s1"] + items[p]["y_s2"]) / 2 for p in ps])} for t, ps in terc.items()},
           "A_one_vs_unk": {"ONE": A, "UNK": ci([items[p]["y_true"] for p in roles["unk"] if p in items])},
           "H_ONE_without_same_neuron": {**stamped(label_sign(nsn), reasons), "d": nsn}}
    rows = {"H_write": {**stamped(lw, reasons), "D_w": D, "D_w_no_mention": Dnm, "delta_w": thr["delta_w"], "room": rm_w},
            "H_depth": {**stamped(ld, reasons), "diff_t2_minus_t0": depth, "room": rm_d},
            "H_ONE_model": {**stamped(label_sign(hone) + sfx(yn_st), reasons), "d": hone, "n_pairs": len(pairs)},
            "fc3": {**stamped("ACCURACY" + relation(fc3["ONE"]["lo"], fc3["ONE"]["hi"], 1 / 3, "chance 1/3") + sfx(fc3_st), reasons),
                    "by_class": fc3, "letter_shares": shares,
                    "B3_letters_ok": bool(shares) and all(abs(v - 1 / 3) <= LETTER_TOL for v in shares.values())}}
    return {"model_key": model_key, "arm": 0, "model_reasons": reasons, "n_items": len(items), "n_one": len(one),
            "A": A, "Sh": Sh, "rows": rows, "secondary": sec, "g_proj": gp, "g_n": gn, "g_retest": rt,
            "g_judge0": thr["g_judge0"], "pair_values_H_ONE": pv}


def study_label(labels: list, supported: str) -> str:
    """§7.1 study rule; cancelled labels never count; "N counted models" when it is not decided (§7.7)."""
    heads = [head(l) for l in labels if not l.startswith("CANCELLED")]
    n = len(heads)
    n_sup = sum(h == supported for h in heads)
    n_ref, n_bad = sum(h == "REFUTED" for h in heads), sum(h in ("REFUTED", "REVERSED") for h in heads)
    if n < 2:
        return f"MIXED ({n} counted models)"
    if n == 2:
        return supported if n_sup == 2 else "REFUTED" if n_ref == 2 else "MIXED (2 counted models)"
    if n_sup >= 2 and n_bad == 0:
        return supported
    return "REFUTED" if n_ref >= 2 else f"MIXED ({n} counted models)"


# ------------------------------------------------------------------------------------------ self-repair (§7.2)
def label_repair(s: dict) -> str:
    if not num(s["lo"]):
        return "NOT COMPUTED"
    if s["hi"] < 0.5:
        lab = "H_REPAIR"
    elif s["lo"] > 1:
        lab = "REFUTED: AMPLIFIED"
    elif s["hi"] >= 1:
        lab = "REFUTED: NO REPAIR SHOWN"
    else:
        lab = "REPAIR, NOT BELOW 0.5"
    return lab + relation(s["lo"], s["hi"], 0.5, "0.5") + relation(s["lo"], s["hi"], 1.0, "1") + f" (interval width {s['hi'] - s['lo']:.3g})"


def repair_compute(roles: dict, recs: dict, metrics: dict, key: str = "direct_dnll_frozen") -> dict:
    fit = {p: repair_fit(r) for p, r in recs.items()}
    good = [p for p in recs if fit[p]["pass"]]
    out_share = 1 - len(good) / len(recs) if recs else 1.0
    T = {p: float(np.mean([c["dnll_off"] for c in recs[p]["contexts"]])) for p in good}
    Dp = {p: ci([c[key] for c in recs[p]["contexts"]]) for p in good}
    qual = [p for p in good if num(Dp[p]["lo"]) and Dp[p]["lo"] > 0]
    r = {p: T[p] / Dp[p]["est"] for p in qual}
    M = ci([r[p] for p in qual], np.median)
    reasons = model_gate_reasons(metrics)
    if out_share > REPAIR_FIT["out_share"]:
        reasons.append(f"G-repair-fit removes {out_share:.0%} of poles (more than 30%)")
    if not all(f["failing_input"]["fails"] for f in fit.values()):
        reasons.append("G-repair-fit failing input did not fail on every pole")
    gn = {"n_qualifying": len(qual), "pass": len(qual) >= GN["repair_poles"],
          "failing_input": {"n": min(len(qual), GN["repair_poles"] - 1), "fails": True}}
    if not gn["pass"]:
        reasons.append(f"underpowered ({len(qual)} qualifying poles)")
    cls = {c: {"T": ci([T[p] for p in good if roles["poles"][p]["class"] == c], np.median),
               "D": ci([Dp[p]["est"] for p in good if roles["poles"][p]["class"] == c], np.median)} for c in ("ONE", "UNK")}
    ctx = [c for p in good if recs[p]["layer"] in (10, 11) for c in recs[p]["contexts"]]
    return {"model_key": roles["model_key"], "direct_key": key, "n_measured": len(recs), "n_fit": len(good),
            "n_qualifying": len(qual), "ratios": r, "T": T, "D": {p: Dp[p]["est"] for p in good}, "M_r": M,
            "model_reasons": reasons, "H_repair": stamped(label_repair(M), reasons), "by_class": cls, "g_n": gn,
            "F42_share_pos1_layers_10_11": (sum(c["tok"] % 2048 == 1 for c in ctx) / len(ctx)) if ctx else None}


def repair_pooled(per_model: dict, roles: dict) -> dict:
    counted = [m for m, r in per_model.items() if not r["model_reasons"]]
    M = pooled([list(per_model[m]["ratios"].values()) for m in counted], np.median)
    pd = {m: [r["ratios"][x["one"]] - r["ratios"][x["ctrl"]] for x in roles[m]["pairs"]
              if x["one"] in r["ratios"] and x["ctrl"] in r["ratios"]] for m, r in per_model.items()}
    pp = pooled([pd[m] for m in counted], np.median)
    gn = {"n_pairs": pp["n"], "pass": pp["n"] >= GN["repair_pairs"], "failing_input": {"n": min(pp["n"], GN["repair_pairs"] - 1), "fails": True}}
    reasons = [] if len(counted) == len(per_model) else [f"models cancelled: {sorted(set(per_model) - set(counted))}"]
    return {"models": sorted(per_model), "counted": counted, "M_r": M, "H_repair": stamped(label_repair(M), reasons),
            "H_repair_ONE": stamped(label_sign(pp, flip=True), reasons + ([] if gn["pass"] else [f"underpowered ({pp['n']} pairs)"])),
            "paired_ratio_diff": pp, "per_model_paired": {m: ci(v, np.median) for m, v in pd.items()}, "g_n": gn}


# ------------------------------------------------------------------------------------------ Arm 1 (§5.4, §7.3)
def construct_count(pattern: str, prompt: str, completion: str) -> int:
    """NEURONOFF §5.4: matches on prompt[-200:] + completion that end inside the completion."""
    pre = prompt[-200:]
    return sum(1 for m in re.finditer(pattern, pre + completion) if m.end() > len(pre))


def arm1_rows(samples: list, target: str, ctrl: str) -> dict:
    """{pole: {alpha: [rows]}}; the alpha = 0 rows (pole null) belong to both poles."""
    out = {target: {}, ctrl: {}}
    for r in samples:
        for p in ((target, ctrl) if r["pole"] is None else (r["pole"],) if r["pole"] in out else ()):
            out[p].setdefault(r["alpha"], []).append(r)
    return out


def d_star(rows: dict, band: dict, doses: list):
    C = {p: {a: float(np.mean([not is_coherent(r, band) for r in v])) for a, v in d.items()} for p, d in rows.items()}
    ok = [d for d in doses if d > 0 and all(C[p].get(d, 1.0) <= 0.5 and C[p].get(-d, 1.0) <= 0.5 for p in rows)]
    return (max(ok) if ok else None), C


def rate_fn(readout: str, pattern: str, prompts: dict):
    def f(rows):
        v = [construct_count(pattern, prompts[r["prompt_i"]], r["completion"]) for r in rows]
        if not v:
            return float("nan")
        return float(np.mean(v)) if readout == "count" else float(np.mean([x > 0 for x in v]))
    return f


def swing_ci(rows_by_alpha: dict, d: float, band: dict, rate, prompt_ids: list) -> dict:
    coh = {a: [r for r in rows_by_alpha.get(a, []) if is_coherent(r, band)] for a in (d, -d)}
    by = {a: {i: [r for r in coh[a] if r["prompt_i"] == i] for i in prompt_ids} for a in (d, -d)}
    rng = np.random.default_rng(SEED)
    v = np.asarray([rate([r for j in idx for r in by[d][prompt_ids[j]]]) - rate([r for j in idx for r in by[-d][prompt_ids[j]]])
                    for idx in rng.integers(0, len(prompt_ids), (N_BOOT, len(prompt_ids)))])
    lo, hi = _pct(v[np.isfinite(v)]) if np.isfinite(v).any() else (None, None)
    return {"est": rate(coh[d]) - rate(coh[-d]), "lo": lo, "hi": hi, "n_coherent": {"+": len(coh[d]), "-": len(coh[-d])}}


def arm1_pairs_of(roles: dict, replacement) -> list:
    return [e for e in roles["arm1"] if e["status"] == "kept" or e["target"] == replacement]


def freeze1_compute(model_key: str, roles: dict, plan: dict, samples_by_set: dict, alpha0: list, cal_spans: list,
                    inputs: list, replacement) -> dict:
    """Control data only (SPEC §7.5): alpha = 0 rows, natural spans, control-pole rows, both poles' coherence flags."""
    band = coherence_band(alpha0, cal_spans)
    gc = g_coh(band, inputs)
    pairs = {}
    for e in arm1_pairs_of(roles, replacement):
        rows = arm1_rows(samples_by_set[e["prompt_set"]], e["target"], e["ctrl"])
        prompts = {p["i"]: p["prompt"] for p in plan["prompt_sets"][e["prompt_set"]]}
        ds, C = d_star(rows, band, [d for d in plan["doses"] if d > 0])
        out = {"target": e["target"], "ctrl": e["ctrl"], "readout": e["readout"], "d_star": ds,
               "collapse": {p: {str(a): c for a, c in sorted(v.items())} for p, v in C.items()}, "control_swing": None, "room": None}
        if ds is not None:
            rate = rate_fn(e["readout"], e["regex"], prompts)
            ids = sorted(prompts)
            cs, cs2 = swing_ci(rows[e["ctrl"]], ds, band, rate, ids), swing_ci(rows[e["ctrl"]], ds, band, rate, ids[:2])
            W = ROOM_WIDTH[e["readout"]]
            w1 = cs["hi"] - cs["lo"] if num(cs["lo"]) else None
            w2 = cs2["hi"] - cs2["lo"] if num(cs2["lo"]) else None
            out.update(control_swing=cs, control_R0=rate([r for r in rows[e["ctrl"]].get(0.0, []) if is_coherent(r, band)]),
                       room={"width": w1, "limit": W, "room": num(w1) and w1 < W,
                             "failing_input": {"rule": "the control interval from its first 2 prompts", "width": w2,
                                               "fails": not (num(w2) and w2 < W)}})
        pairs[e["target"]] = out
    return {"model_key": model_key, "arm": 1, "band": band, "g_coh": gc, "replacement": replacement, "pairs": pairs}


def label_arm1(S: dict, ctrl: dict, readout: str) -> str:
    thr = SWING[readout]
    if not (num(S["lo"]) and num(ctrl["lo"])):
        return "NOT COMPUTED"
    lab = "NO SWING" if ctrl["lo"] <= S["est"] <= ctrl["hi"] else "SWINGS" if abs(S["est"]) >= thr else "SWING, BELOW THRESHOLD"
    m = thr if S["est"] >= 0 else -thr
    return lab + relation(S["lo"], S["hi"], m, f"threshold {m:+g}") + relation(S["lo"], S["hi"], ctrl["est"], f"control S {ctrl['est']:+.3g}")


def unblind1_compute(model_key: str, roles: dict, plan: dict, thr: dict, samples_by_set: dict, metrics: dict, firing: list) -> dict:
    band, gc = thr["band"], thr["g_coh"]
    instrument = model_gate_reasons(metrics, {"place", "pc"})
    model_reasons = [r for r in model_gate_reasons(metrics) if r not in instrument]
    if not gc["pass"]:
        model_reasons.append("coherence gate not shown to work")
    k = firing_counts(firing)
    out = {}
    for t, fz in thr["pairs"].items():
        e = next(x for x in roles["arm1"] if x["target"] == t)
        rows = arm1_rows(samples_by_set[e["prompt_set"]], t, e["ctrl"])
        prompts = {p["i"]: p["prompt"] for p in plan["prompt_sets"][e["prompt_set"]]}
        rate = rate_fn(e["readout"], e["regex"], prompts)
        curves = {p: {str(a): {"R": rate([r for r in v if is_coherent(r, band)]), "C": float(np.mean([not is_coherent(r, band) for r in v])),
                               "coherent": sum(is_coherent(r, band) for r in v), "n": len(v)} for a, v in sorted(rows[p].items())}
                  for p in rows}
        ds = fz["d_star"]
        info = {"firing_count": k.get(t), "d_star": ds, "control": e["ctrl"], "control_d": e["d"],
                "poor_control_match": e["d"] > POOR_MATCH, "curves": curves, "R0": curves[t].get("0.0", {}).get("R")}
        S, why = None, list(instrument)
        if ds is None:
            why.append("no coherent range")
        else:
            S = swing_ci(rows[t], ds, band, rate, sorted(prompts))
            low = sorted({p for p in rows for a in (ds, -ds) if sum(is_coherent(r, band) for r in rows[p].get(a, [])) < ARM1_MIN_COHERENT})
            if low:
                why.append(f"fewer than {ARM1_MIN_COHERENT} coherent samples at +-d* ({low})")
        if why:
            lab = "INSTRUMENT NOT SHOWN TO FIRE (" + "; ".join(why) + ")"
        else:
            lab = label_arm1(S, fz["control_swing"], e["readout"])
            if not fz["room"]["room"] or not fz["room"]["failing_input"]["fails"]:
                lab += " [no room]"
        if info["poor_control_match"]:
            lab += " [poor control match]"
        out[t] = {**stamped(lab, model_reasons), "S_target": S, "control_swing": fz["control_swing"], **info}
    return {"model_key": model_key, "arm": 1, "model_reasons": model_reasons, "g_coh": gc, "targets": out}


# ------------------------------------------------------------------------------------------ Arm 2 (§5.7, §7.4)
def draw2_compute(model_key: str, roles: dict, arm0_plan: dict, yn_true: dict) -> dict:
    """SPEC §5.7 / plan/arm2_rule.json."""
    mi = MODEL_INDEX[model_key]
    excl = {q["pole"] for q in arm0_plan["sweep"]["poles"]} | {e["target"] for e in roles["arm1"]}
    pop = [p for p in roles["one"] if p not in excl]
    miss = [p for p in pop if p not in yn_true]
    assert not miss, f"{len(miss)} population poles lack a yn_true answer: {miss[:5]}"
    rows = roles["poles"]
    strata = {s: sorted(p for p in pop if f"{'agree' if yn_true[p] else 'disagree'}-{rows[p]['tercile']}" == s) for s in STRATA}
    g7 = np.random.default_rng([SEED, mi, 7])
    perm = {s: [strata[s][i] for i in g7.permutation(len(strata[s]))] for s in STRATA}
    quota = dict(zip(STRATA, QUOTAS))
    for j, s in enumerate(STRATA):                                     # shortfall passes on, one pole at a time, cycling
        short = quota[s] - min(quota[s], len(perm[s]))
        quota[s] -= short
        while short:
            t = next((STRATA[(j + k) % 6] for k in range(1, 7) if quota[STRATA[(j + k) % 6]] < len(perm[STRATA[(j + k) % 6]])), None)
            assert t is not None, "the population is smaller than the quota total"
            quota[t] += 1
            short -= 1
    order, ptr = [], {s: 0 for s in STRATA}
    while any(ptr[s] < quota[s] for s in STRATA):
        for s in STRATA:
            if ptr[s] < quota[s]:
                order.append((perm[s][ptr[s]], s))
                ptr[s] += 1

    def dist(a, b):
        return max(abs(math.log(rows[a]["match_vars"][k] / rows[b]["match_vars"][k])) for k in ("density", "meanabs", "ho_med"))
    ents = [{"pole": p, "role": "ONE", "stratum": s, "matched_one": None, "draw_index": i} for i, (p, s) in enumerate(order)]
    used = set()
    for p, _ in order:
        if len(used) == N_UNK2:
            break
        cands = [q for q in roles["unk"] if rows[q]["layer"] == rows[p]["layer"] and rows[q].get("eligible") and q not in used
                 and q[:-1] != p[:-1]]
        if cands:
            c = min(cands, key=lambda q: (dist(p, q), q))
            used.add(c)
            ents.append({"pole": c, "role": "UNK", "stratum": None, "matched_one": p, "draw_index": len(ents)})
    poles2 = [e["pole"] for e in ents]
    partner = {e["pole"]: e["matched_one"] for e in ents if e["matched_one"]}
    partner |= {v: k for k, v in list(partner.items())}
    g8, g9 = np.random.default_rng([SEED, mi, 8]), np.random.default_rng([SEED, mi, 9])
    letters = (["A", "B", "C"] * (len(ents) // 3 + 1))[:len(ents)]
    lp = g9.permutation(len(ents))
    for k, e in enumerate(ents):
        p = e["pole"]
        others = [q for q in poles2 if q != p and q != partner.get(p) and rows[q]["tercile"] == rows[p]["tercile"]]
        assert len(others) >= 2, f"{p}: fewer than two distractors in its tercile"
        d1, d2 = g8.choice(others, 2, replace=False).tolist()
        e["truth"] = letters[lp[k]]
        e["candidates"] = {"A": [p, d1, d2], "B": [d1, p, d2], "C": [d1, d2, p]}[e["truth"]]
    label_prompts = [{"pole": p, "layer": rows[p]["layer"], "neuron": rows[p]["neuron"], "sign": rows[p]["sign"],
                      "prompt": LABEL_PROMPT.format(label=rows[p]["label"])} for p, _ in order[:N_LABEL_PROMPTS]]
    return {"entries": ents, "label_prompts": label_prompts, "quotas": quota, "stratum_sizes": {s: len(v) for s, v in strata.items()}}


def o_by_pole(rows: list, tasks=("fc3_steer", "fc3_alpha0")) -> dict:
    acc = {}
    for r in rows:
        if r["task"] in tasks and r["answer"] is not None:
            acc.setdefault(r["pole"], {}).setdefault(r["alpha"], []).append(bool(r["correct"]))
    return {p: {a: float(np.mean(v)) for a, v in d.items()} for p, d in acc.items()}


def freeze2_compute(model_key: str, roles: dict, ctrl_rows: list, retest_rows: list, alpha0: list, cal_spans: list, inputs: list,
                    outer=ROOM_OUTER, inner=ROOM_INNER) -> dict:
    """Control data only (SPEC §7.5): alpha = 0 samples and answers, natural spans, label-prompted answers."""
    ret = {x["retest_of"] for x in retest_rows}
    assert all(r["task"] in ("fc3_alpha0", "fc3_label_prompt") or r["id"] in ret for r in ctrl_rows), \
        "freeze2 was handed a steered answer outside the retest pairs"
    gc = g_coh(coherence_band(alpha0, cal_spans), inputs)
    o0 = {p: v[0.0] for p, v in o_by_pole(ctrl_rows, ("fc3_alpha0",)).items() if 0.0 in v}
    lab = {p: v[0.0] for p, v in o_by_pole(ctrl_rows, ("fc3_label_prompt",)).items()}
    rate = lambda v: float(np.mean(v)) if len(v) else float("nan")  # noqa: E731
    lab_rate, a0_rate = rate(list(lab.values())), rate(list(o0.values()))
    fail_rate = rate([o0[p] for p in lab if p in o0])
    reasons = ([] if num(lab_rate) and lab_rate >= JUDGE_FLOOR else ["judge not shown to fire"]) + \
        ([] if num(a0_rate) and a0_rate <= JUDGE_CEIL else ["judge not discriminating"]) + \
        ([] if num(fail_rate) and fail_rate < JUDGE_FLOOR else ["G-judge2 failing input did not fail"])
    letters = [r["answer"] for r in ctrl_rows if r["task"] == "fc3_alpha0" and r["answer"] is not None]
    shares = {c: letters.count(c) / len(letters) for c in "ABC"} if letters else {}
    ent = {e["pole"]: e for e in roles["arm2"]}
    one = [p for p in o0 if ent[p]["role"] == "ONE"]
    v0 = np.array([o0[p] for p in one])
    ag = [o0[p] for p in one if ent[p]["stratum"].startswith("agree")]
    dg = [o0[p] for p in one if ent[p]["stratum"].startswith("disagree")]
    t = {k: [o0[p] for p in one if roles["poles"][p]["tercile"] == k] for k in (0, 2)}
    rooms = {"H_suff": room("H_suff", (v0 - v0.mean() + 1 / 3).tolist() if len(v0) else [], len(v0), 0.15, 0.0, outer, inner),
             "H_pred_agree": room("H_pred_agree", (ag, dg), (len(ag), len(dg)), 2.0, 0.0, outer, inner),
             "H_pred_conf": room("H_pred_conf", ([o0[p] for p in one], [roles["poles"][p]["confidence"] for p in one]), len(one),
                                 0.3, 0.0, outer, inner),
             "H_depth": room("H_depth", (t[2], t[0]), (len(t[2]), len(t[0])), 0.20, 0.0, outer, inner)}
    return {"model_key": model_key, "arm": 2, "band": gc["band"], "g_coh": gc,
            "g_judge2": {"label_prompted_rate": lab_rate, "n_label_poles": len(lab), "floor": JUDGE_FLOOR, "alpha0_rate": a0_rate,
                         "ceiling": JUDGE_CEIL, "failing_input": {"alpha0_rate_same_poles": fail_rate,
                                                                   "fails": num(fail_rate) and fail_rate < JUDGE_FLOOR},
                         "pass": not reasons, "reasons": reasons},
            "letter_shares_alpha0": shares, "B3_letters_ok": bool(shares) and all(abs(v - 1 / 3) <= LETTER_TOL for v in shares.values()),
            "g_retest": retest_gate(ctrl_rows, retest_rows, model_key), "o_alpha0": o0, "room": rooms}


def label_suff(o: dict, paired: dict) -> str:
    if not num(o["lo"]):
        return "NOT COMPUTED"
    lab = ("SUPPORTED" if num(paired["lo"]) and paired["lo"] > 0 else "ABOVE CHANCE, NOT ABOVE ALPHA = 0") if o["lo"] > 1 / 3 else "REFUTED"
    return lab + relation(o["lo"], o["hi"], 1 / 3, "chance 1/3") + relation(paired["lo"], paired["hi"], 0.0, "alpha = 0 (paired)")


def label_agree(R: dict) -> str:
    if not num(R["lo"]):
        return "NOT COMPUTED"
    lab = ("SUPPORTED" if R["est"] >= 2 else "AGREE ABOVE DISAGREE, BELOW 2X") if R["lo"] > 1 else "REFUTED"
    return lab + relation(R["lo"], R["hi"], 1.0, "ratio 1") + relation(R["lo"], R["hi"], 2.0, "ratio 2")


def label_conf(s: dict) -> str:
    if not num(s["lo"]):
        return "NOT COMPUTED"
    lab = "NOT REFUTED" if s["lo"] <= 0 <= s["hi"] else f"REFUTED ({'positive' if s['est'] > 0 else 'negative'})"
    return lab + relation(s["lo"], s["hi"], 0.0, "0")


def unblind2_compute(model_key: str, roles: dict, thr: dict, fc3_rows: list, guess_rows: list, metrics: dict, d_p: float) -> dict:
    o = o_by_pole(fc3_rows)
    ent = {e["pole"]: e for e in roles["arm2"]}
    one = [p for p in ent if ent[p]["role"] == "ONE" and p in o and d_p in o[p]]
    reasons = model_gate_reasons(metrics) + thr["g_judge2"]["reasons"] + ([] if thr["g_coh"]["pass"] else ["coherence gate not shown to work"])
    gn = {"n_contributing": len(one), "pass": len(one) >= GN["arm2_poles"],
          "failing_input": {"n": min(len(one), GN["arm2_poles"] - 1), "fails": True}}
    od = ci([o[p][d_p] for p in one])
    paired = ci([o[p][d_p] - o[p][0.0] for p in one if 0.0 in o[p]])
    ag = [o[p][d_p] for p in one if ent[p]["stratum"].startswith("agree")]
    dg = [o[p][d_p] for p in one if ent[p]["stratum"].startswith("disagree")]
    R = two_group(ag, dg, ratio)
    sp = spearman_ci([o[p][d_p] for p in one], [roles["poles"][p]["confidence"] for p in one])
    depth = two_group([o[p][d_p] for p in one if roles["poles"][p]["tercile"] == 2],
                      [o[p][d_p] for p in one if roles["poles"][p]["tercile"] == 0], diff)
    st = thr["g_retest"].get("fc3_steer", {}).get("stamp")
    rm = thr["room"]
    ls = apply_room(label_suff(od, paired), {"SUPPORTED", "ABOVE CHANCE, NOT ABOVE ALPHA = 0"}, rm["H_suff"]) + (f" [{st}]" if st else "")
    if not gn["pass"]:
        ls = f"CANCELLED: NO COHERENT DOSE ({len(one)} of 80 ONE poles contributing at d_p)" + relation(od["lo"], od["hi"], 1 / 3, "chance 1/3")
    rows = {"H_suff": {**stamped(ls, reasons), "o_dp": od, "paired_minus_alpha0": paired},
            "H_pred_agree": {**stamped(apply_room(label_agree(R), {"SUPPORTED", "AGREE ABOVE DISAGREE, BELOW 2X"}, rm["H_pred_agree"]), reasons),
                             "R": R, "difference": two_group(ag, dg, diff)},
            "H_pred_conf": {**stamped(label_conf(sp), reasons), "spearman": sp, "room": rm["H_pred_conf"]},
            "H_depth": {**stamped(apply_room(label_sign(depth), {"SUPPORTED"}, rm["H_depth"]), reasons), "diff_t2_minus_t0": depth}}
    pairs = [(e["matched_one"], p) for p, e in ent.items() if e["role"] == "UNK" and e["matched_one"] in o and p in o
             and d_p in o[e["matched_one"]] and d_p in o[p]]
    sec = {"other_doses": {str(a): ci([o[p][a] for p in ent if ent[p]["role"] == "ONE" and p in o and a in o[p]])
                           for a in sorted({a for p in o for a in o[p]} - {d_p})},
           "one_minus_matched_unk_dp": ci([o[a][d_p] - o[b][d_p] for a, b in pairs]),
           "by_explainer": {m: ci([o[p][d_p] for p in one if roles["poles"][p]["explainer_model"] == m])
                            for m in sorted({roles["poles"][p]["explainer_model"] for p in one})},
           "guesses": [{"pole": r["pole"], "prompt_i": r["prompt_i"], "guess": r["answer"], "label": roles["poles"][r["pole"]]["label"]}
                       for r in sorted(guess_rows, key=lambda r: (r["pole"], r["prompt_i"])) if r["answer"] is not None][:10]}
    return {"model_key": model_key, "arm": 2, "d_p": d_p, "model_reasons": reasons, "g_n": gn, "rows": rows, "secondary": sec,
            "g_judge2": thr["g_judge2"], "g_coh": thr["g_coh"]}


# ------------------------------------------------------------------------------------------ missed predictions (§5.6, A9)
def missed_compute(verdicts1: dict, dose_scales: dict) -> list:
    rows = []
    for m, v in verdicts1.items():
        for t, r in v["targets"].items():
            pred = PREDICTIONS_5_6.get(t, ("NO SWING", "< 0.5", None))
            S = r["S_target"]["est"] if r["S_target"] else None
            rows.append({"prediction": f"SPEC §5.6 {m} {t}", "predicted": f"{pred[0]}, |S| {pred[1]}, sign {pred[2]}",
                         "observed": f"{head(r['label'])}, S {S}", "artifact": f"results/verdict_arm1_{m}.json targets.{t}.label",
                         "missed": head(r["label"]) != pred[0]})
            cs = r["control_swing"]["est"] if r["control_swing"] else None
            rows.append({"prediction": f"SPEC §5.6 {m} {t} control", "predicted": "|S_control| < 0.10", "observed": f"S_control {cs}",
                         "artifact": f"results/verdict_arm1_{m}.json targets.{t}.control_swing.est",
                         "missed": not (cs is not None and abs(cs) < 0.10)})
    n_sw = sum(head(r["label"]) == "SWINGS" for v in verdicts1.values() for r in v["targets"].values())
    rows.append({"prediction": "SPEC §5.6 summary: at most 2 of 7 targets SWING", "predicted": "<= 2", "observed": str(n_sw),
                 "artifact": "results/verdict_arm1_*.json", "missed": n_sw > 2})
    for m, d in dose_scales.items():
        rows.append({"prediction": f"SPEC §5.6 summary: alpha_c >= 16 ({m})", "predicted": ">= 16", "observed": str(d["alpha_c"]),
                     "artifact": f"plan/dose_scale_{m}.json alpha_c", "missed": not d["alpha_c"] >= 16})
    return rows


# ------------------------------------------------------------------------------------------ git, grid
def git(cwd, *args) -> str:
    return subprocess.run(["git", "-C", str(cwd), *args], check=True, capture_output=True, text=True).stdout.strip()


def unblind_refusals(thresholds, journal):
    """SCHEMA §5: the thresholds file is committed with no working-tree change, and the journal's PREDICTIONS heading was
    committed strictly before it (earliest commit adding each)."""
    thresholds, journal = pathlib.Path(thresholds).resolve(), pathlib.Path(journal).resolve()
    if not thresholds.exists():
        raise PermissionError(f"{thresholds} is missing: run freeze first")
    top = git(thresholds.parent, "rev-parse", "--show-toplevel")
    if git(top, "status", "--porcelain", "--", str(thresholds)) or not git(top, "ls-files", "--", str(thresholds)):
        raise PermissionError(f"{thresholds} is not committed or has a working-tree change")
    heads = [x for x in journal.read_text().split("\n") if x.startswith("## ") and "PREDICTIONS" in x]
    if not heads:
        raise PermissionError(f"{journal} has no PREDICTIONS heading")
    p = git(top, "log", "--format=%H", "-S", heads[0], "--", str(journal)).split("\n")
    t = git(top, "log", "--diff-filter=A", "--format=%H", "--", str(thresholds)).split("\n")
    if not p[0] or not t[0]:
        raise PermissionError("the PREDICTIONS heading or the thresholds file is not in git history")
    ok = p[-1] != t[-1] and subprocess.run(["git", "-C", top, "merge-base", "--is-ancestor", p[-1], t[-1]]).returncode == 0
    if not ok:
        raise PermissionError(f"PREDICTIONS commit {p[-1][:8]} is not strictly before thresholds commit {t[-1][:8]}")


def fmt(s) -> str:
    f = lambda x: "—" if x is None else f"{x:.4g}"  # noqa: E731
    return "—" if not s else f"{f(s.get('est'))} [{f(s.get('lo'))}, {f(s.get('hi'))}]"


def append_grid(path, rows: list):
    path = pathlib.Path(path)
    top = "" if path.exists() else "| model | arm | readout | label | estimate [95% interval] | n |\n|---|---|---|---|---|---|\n"
    with open(path, "a") as fh:
        fh.write(top + "\n".join(rows) + "\n")


def grid0(v):
    r = v["rows"]
    return [f"| {v['model_key']} | 0 | H_write D_w | {r['H_write']['label']} | {fmt(r['H_write']['D_w'])} | {v['n_one']} ONE |",
            f"| {v['model_key']} | 0 | H_depth | {r['H_depth']['label']} | {fmt(r['H_depth']['diff_t2_minus_t0'])} | |",
            f"| {v['model_key']} | 0 | H_ONE (per model, secondary) | {r['H_ONE_model']['label']} | {fmt(r['H_ONE_model']['d'])} | {r['H_ONE_model']['n_pairs']} pairs |",
            f"| {v['model_key']} | 0 | fc3 ONE | {r['fc3']['label']} | {fmt(r['fc3']['by_class']['ONE'])} | |"]


def grid1(v):
    return [f"| {v['model_key']} | 1 | {t} S | {r['label']} | {fmt(r['S_target'])} | firing {r['firing_count']} of 20, d* {r['d_star']} |"
            for t, r in v["targets"].items()]


def grid2(v):
    r = v["rows"]
    return [f"| {v['model_key']} | 2 | H_suff o(d_p) | {r['H_suff']['label']} | {fmt(r['H_suff']['o_dp'])} | {v['g_n']['n_contributing']} poles |",
            f"| {v['model_key']} | 2 | H_pred_agree R | {r['H_pred_agree']['label']} | {fmt(r['H_pred_agree']['R'])} | |",
            f"| {v['model_key']} | 2 | H_pred_conf rho | {r['H_pred_conf']['label']} | {fmt(r['H_pred_conf']['spearman'])} | |",
            f"| {v['model_key']} | 2 | H_depth | {r['H_depth']['label']} | {fmt(r['H_depth']['diff_t2_minus_t0'])} | |"]


def study_grid(arm: int, rows: dict, counted: list, models: list) -> list:
    return [f"| study | {arm} | {k} | {lab} | | {len(counted)} counted models {counted} of {models} |" for k, lab in rows.items()]


# ------------------------------------------------------------------------------------------ commands
def roles_of(a, m=None) -> tuple:
    pd = pathlib.Path(a.plan_dir)
    return pd, json.loads((pd / f"roles_{m or a.model}.json").read_text())


def cmd_tokcheck(a):
    from tokenizers import Tokenizer
    pd, out = pathlib.Path(a.plan_dir), {}
    for spec in a.tokenizer:
        m, d = spec.split("=", 1)
        plan = json.loads((pd / f"arm0_{m}.json").read_text())
        path = pathlib.Path(d) / "tokenizer.json" if pathlib.Path(d).is_dir() else pathlib.Path(d)
        tk = Tokenizer.from_file(str(path))
        out[m] = {"tokenizer": str(path), "sha256": sha256(path),
                  **tokcheck_compute(plan["prompt_sets"], plan["neutral_prompts"], lambda t: tk.encode(t, add_special_tokens=False).ids,
                                     plan["bos_id"])}
    print("TOKCHECK", json.dumps(out))


def cmd_gates0(a):
    _, roles = roles_of(a)
    b = pathlib.Path(a.bank)
    hv = roles["inputs"]["harvest_vocab"]
    assert sha256(hv["path"]) == hv["sha256"], f"{hv['path']} changed since the roles file was built"
    proj = {r["pole"]: r for r in read_jsonl(b / "arm0" / "projections.jsonl")}
    recs = {json.loads(p.read_text())["pole"]: json.loads(p.read_text()) for p in sorted((b / "arm0" / "repair").glob("*.json"))}
    out = {"model_key": a.model, "created_utc": utc(), **gates0_compute(proj, json.loads(pathlib.Path(hv["path"]).read_text()), recs),
           "inputs": {hv["path"]: hv["sha256"], str(b / "arm0" / "projections.jsonl"): sha256(b / "arm0" / "projections.jsonl")}}
    write_json(pathlib.Path(a.results_dir) / f"gates0_{a.model}.json", out)
    print("GATES0_OK", json.dumps(finite({"g_proj": out["g_proj"], "repair_fit": out["repair_fit_summary"]})))


def cmd_dose_scale(a):
    b = pathlib.Path(a.bank)
    out = dose_scale_compute(a.model, read_jsonl(b / "sweep" / "samples.jsonl"),
                             [r for r in read_jsonl(b / "arm0" / "natural_spans.jsonl") if r["set"] == "calibration"],
                             read_jsonl(b / "samples" / "coherence_inputs.jsonl"))
    out["inputs"] = {str(b / f): sha256(b / f) for f in ("sweep/samples.jsonl", "arm0/natural_spans.jsonl", "samples/coherence_inputs.jsonl")}
    write_json(a.out, out)
    print("DOSE_SCALE_OK", json.dumps(finite({k: out[k] for k in ("model_key", "alpha_c", "collapse_rate_by_dose", "stamp")})))


def cmd_replacement(a):
    pd, roles = roles_of(a, "Q4B")
    f = pathlib.Path(a.bank) / "arm0" / "firing.jsonl"
    out = {**replacement_compute(roles, read_jsonl(f), json.loads((pd / "arm0_Q4B.json").read_text())["firing_rule"]),
           "inputs": {str(f): sha256(f)}}
    write_json(a.out, out)
    print("REPLACEMENT_OK", json.dumps({k: out[k] for k in ("replacement", "firing", "statement")}))


def cmd_budget(a):
    pd, cells = pathlib.Path(a.plan_dir), {}
    for spec in a.bank:
        m, d = spec.split("=", 1)
        cells[m] = {"metrics": json.loads((pathlib.Path(d) / "metrics.json").read_text()),
                    "manifest": json.loads((pathlib.Path(d) / "manifest.json").read_text()),
                    "plan": json.loads((pd / f"arm0_{m}.json").read_text())}
    ds = {m: json.loads((pd / f"dose_scale_{m}.json").read_text()) for m in cells}
    n_pairs = {m: len(json.loads((pd / f"arm1_{m}.json").read_text())["poles"]) // 2 for m in cells if (pd / f"arm1_{m}.json").exists()}
    arm1 = {s.split("=", 1)[0]: json.loads((pathlib.Path(s.split("=", 1)[1]) / "metrics.json").read_text()) for s in (a.arm1_bank or [])}
    out = budget_compute(cells, json.loads((pd / "budget.json").read_text()), ds, a.spent_hours, n_pairs, arm1 or None)
    write_json(a.out, out)
    print("BUDGET_OK", json.dumps(finite({"decision": out["decision"], "applied": out["applied"], "total": out["steps"][-1]["total"]})))


def cmd_freeze0(a):
    _, roles = roles_of(a)
    rd = pathlib.Path(a.results_dir)
    retest = judge_rows(rd, f"a0-retest-{a.model}")
    ret = {r["retest_of"] for r in retest}
    ctrl = [r for r in judge_rows(rd, f"a0-yn-{a.model}") if r["task"] in ("yn_shuf1", "yn_shuf2") or r["id"] in ret] + \
        [r for r in judge_rows(rd, f"a0-fc3-{a.model}") if r["id"] in ret]               # filtered by role before use
    out = {**freeze0_compute(a.model, roles, ctrl, retest, judge_rows(rd, f"a0-pc-{a.model}")), "created_utc": utc()}
    write_json(a.out, out)
    print("FREEZE0_OK", json.dumps(finite({"delta_w": out["delta_w"], "g_judge0": out["g_judge0"]["pass"],
                                           "room": {k: v["stamps"] for k, v in out["room"].items()}})))


def cmd_unblind0(a):
    assert not pathlib.Path(a.out).exists(), f"refusing to overwrite {a.out}"
    unblind_refusals(a.thresholds, a.journal)
    _, roles = roles_of(a)
    rd, b = pathlib.Path(a.results_dir), pathlib.Path(a.bank)
    v = unblind0_compute(a.model, roles, json.loads(pathlib.Path(a.thresholds).read_text()),
                         json.loads((rd / f"gates0_{a.model}.json").read_text()), judge_rows(rd, f"a0-yn-{a.model}"),
                         judge_rows(rd, f"a0-fc3-{a.model}"), json.loads((b / "metrics.json").read_text()))
    write_json(a.out, {**v, "created_utc": utc()})
    append_grid(rd / "grid.md", grid0(v))
    print("UNBLIND0_OK", json.dumps(finite({k: r["label"] for k, r in v["rows"].items()}), ensure_ascii=False))


def verdicts(rd, arm: int) -> dict:
    return {json.loads(p.read_text())["model_key"]: json.loads(p.read_text()) for p in sorted(pathlib.Path(rd).glob(f"verdict_arm{arm}_*.json"))
            if re.fullmatch(rf"verdict_arm{arm}_[A-Za-z0-9]+\.json", p.name)}


def cmd_study0(a):
    rd = pathlib.Path(a.results_dir)
    vs = verdicts(rd, 0)
    counted = [m for m, v in vs.items() if not v["model_reasons"]]
    hone = pooled([vs[m]["pair_values_H_ONE"] for m in counted])
    out = {"models": sorted(vs), "counted": counted,
           "H_write": study_label([v["rows"]["H_write"]["label"] for v in vs.values()], "H_WRITE"),
           "H_depth": study_label([v["rows"]["H_depth"]["label"] for v in vs.values()], "SUPPORTED"),
           "H_ONE_pooled": {**stamped(label_sign(hone), [] if len(counted) == len(vs) else [f"models cancelled: {sorted(set(vs) - set(counted))}"]),
                            "d": hone}}
    write_json(rd / "study_arm0.json", out)
    append_grid(rd / "grid.md", study_grid(0, {"H_write": out["H_write"], "H_depth": out["H_depth"]}, counted, sorted(vs)) +
                [f"| pooled | 0 | H_ONE | {out['H_ONE_pooled']['label']} | {fmt(hone)} | {hone['n']} pairs, {len(counted)} counted models |"])
    print("STUDY0_OK", json.dumps({k: out[k] for k in ("H_write", "H_depth", "counted")}))


def cmd_repair(a):
    rd = pathlib.Path(a.results_dir)
    if a.pooled:
        res = {m: json.loads((rd / f"repair_{m}.json").read_text()) for m in ("Q4B", "G4")}
        out = repair_pooled(res, {m: roles_of(a, m)[1] for m in res})
        write_json(rd / "repair_pooled.json", out)
        append_grid(rd / "grid.md", [f"| pooled | repair | H_repair M_r | {out['H_repair']['label']} | {fmt(out['M_r'])} | {len(out['counted'])} counted models |",
                                     f"| pooled | repair | H_repair_ONE | {out['H_repair_ONE']['label']} | {fmt(out['paired_ratio_diff'])} | |"])
        print("REPAIR_POOLED_OK", json.dumps(finite({"H_repair": out["H_repair"]["label"], "H_repair_ONE": out["H_repair_ONE"]["label"]}),
                                             ensure_ascii=False))
        return
    _, roles = roles_of(a)
    b = pathlib.Path(a.bank)
    recs = {json.loads(p.read_text())["pole"]: json.loads(p.read_text()) for p in sorted((b / "arm0" / "repair").glob("*.json"))}
    metrics = json.loads((b / "metrics.json").read_text())
    res = repair_compute(roles, recs, metrics)
    ren = repair_compute(roles, recs, metrics, "direct_dnll_renorm")
    res["renormalized_variant"] = {k: ren[k] for k in ("M_r", "H_repair", "n_qualifying")}
    write_json(rd / f"repair_{a.model}.json", res)
    append_grid(rd / "grid.md", [f"| {a.model} | repair | H_repair M_r | {res['H_repair']['label']} | {fmt(res['M_r'])} | "
                                 f"{res['n_qualifying']}/{res['n_measured']} poles qualify |"])
    print("REPAIR_OK", json.dumps(finite({"H_repair": res["H_repair"]["label"], "n_qualifying": res["n_qualifying"]}), ensure_ascii=False))


def arm1_inputs(a):
    pd, roles = roles_of(a)
    plan = json.loads((pd / f"arm1_{a.model}.json").read_text())
    b, b0 = pathlib.Path(a.bank), pathlib.Path(a.arm0_bank)
    sets = {s: read_jsonl(b / "arm1" / "samples" / f"{s}.jsonl") for s in plan["prompt_sets"]}
    cal = [r for r in read_jsonl(b0 / "arm0" / "natural_spans.jsonl") if r["set"] == "calibration"]
    rep = pd / "arm1_replacement_Q4B.json"
    replacement = json.loads(rep.read_text())["replacement"] if a.model == "Q4B" and rep.exists() else None
    return pd, roles, plan, sets, cal, b, b0, replacement


def cmd_freeze1(a):
    _, roles, plan, sets, cal, b, _, replacement = arm1_inputs(a)
    alpha0 = [r for s in sets.values() for r in s if r["pole"] is None]
    controls = {e["ctrl"] for e in roles["arm1"]}
    for s in sets:                                    # targets keep only their coherence fields (SPEC §7.5)
        sets[s] = [r if r["pole"] in controls or r["pole"] is None else
                   {k: r[k] for k in ("pole", "alpha", "prompt_i", "k", "n_new_tokens", "nll_clean_mean")} for r in sets[s]]
    out = {**freeze1_compute(a.model, roles, plan, sets, alpha0, cal, read_jsonl(b / "samples" / "coherence_inputs.jsonl"),
                             replacement), "created_utc": utc()}
    write_json(a.out, out)
    print("FREEZE1_OK", json.dumps(finite({"g_coh": out["g_coh"]["pass"], "pairs": {t: {"d_star": p["d_star"], "room": p["room"]}
                                                                                    for t, p in out["pairs"].items()}})))


def cmd_unblind1(a):
    assert not pathlib.Path(a.out).exists(), f"refusing to overwrite {a.out}"
    unblind_refusals(a.thresholds, a.journal)
    _, roles, plan, sets, _, b, b0, _ = arm1_inputs(a)
    f = b0 / "arm0" / "firing.jsonl"
    v = unblind1_compute(a.model, roles, plan, json.loads(pathlib.Path(a.thresholds).read_text()), sets,
                         json.loads((b / "metrics.json").read_text()), read_jsonl(f) if f.exists() else [])
    write_json(a.out, {**v, "created_utc": utc()})
    append_grid(pathlib.Path(a.out).parent / "grid.md", grid1(v))
    print("UNBLIND1_OK", json.dumps(finite({t: r["label"] for t, r in v["targets"].items()}), ensure_ascii=False))


def cmd_draw2(a):
    pd, roles = roles_of(a)
    assert "arm2" not in roles, f"roles_{a.model}.json already holds an Arm 2 draw"
    yn_path = pathlib.Path(a.results_dir) / f"judge_a0-yn-{a.model}.jsonl"
    arm0 = json.loads((pd / f"arm0_{a.model}.json").read_text())
    ds = json.loads((pd / f"dose_scale_{a.model}.json").read_text())
    rule = pd / "arm2_rule.json"
    roles_sha = sha256(pd / f"roles_{a.model}.json")
    d = draw2_compute(a.model, roles, arm0, yes(read_jsonl(yn_path), "yn_true"))
    rows, a_c, top = roles["poles"], ds["alpha_c"], max(ds["arm2_doses"])
    plan = {"schema": "neuronrw/plan-arm2/v1", **{k: arm0[k] for k in ("model_key", "repo", "revision_expected", "branch", "tokname",
                                                                       "window", "bos_id", "corpus", "corpus_tokens_sha256", "d_model")},
            "dose_scale": {"alpha_c": a_c, "source": f"plan/dose_scale_{a.model}.json"}, "doses": ds["arm2_doses"],
            "poles": [{"pole": e["pole"], "layer": rows[e["pole"]]["layer"], "neuron": rows[e["pole"]]["neuron"],
                       "sign": rows[e["pole"]]["sign"]} for e in d["entries"]],
            "neutral_prompts": json.loads(rule.read_text())["neutral_prompts"], "label_prompts": d["label_prompts"],
            "known": arm0["known"] | {"contexts": arm0["known"]["contexts"][:20]},
            "pc": arm0["pc"] | {"alpha": a_c}, "place": arm0["place"] | {"alphas": [1, top]},
            "floor": arm0["floor"] | {"alpha_fail": top}, "natural_spans": arm0["natural_spans"],
            "rms_source": f"arm0_{a.model.lower()} out/arm0/rms.json", "sampling": arm0["sampling"] | {"n_samples": 10},
            "draw": {"rule_sha256": sha256(rule), "judge_a0_yn_sha256": sha256(yn_path), "roles_sha256": roles_sha}}
    write_json(pd / f"arm2_{a.model}.json", plan)
    roles["arm2"] = d["entries"]
    (pd / f"roles_{a.model}.json").write_text(json.dumps(roles, indent=1, ensure_ascii=False) + "\n")
    print("DRAW2_OK", json.dumps({"n": len(d["entries"]), "quotas": d["quotas"], "stratum_sizes": d["stratum_sizes"]}))


def arm2_inputs(a):
    pd, roles = roles_of(a)
    b, b0, rd = pathlib.Path(a.bank), pathlib.Path(a.arm0_bank), pathlib.Path(a.results_dir)
    alpha0 = [r for r in read_jsonl(b0 / "sweep" / "samples.jsonl") if r["alpha"] == 0] + \
        [r for r in read_jsonl(b / "arm2" / "samples.jsonl") if r["condition"] == "steer" and r["pole"] is None]
    cal = [r for r in read_jsonl(b0 / "arm0" / "natural_spans.jsonl") if r["set"] == "calibration"]
    return pd, roles, b, rd, alpha0, cal


def cmd_freeze2(a):
    _, roles, b, rd, alpha0, cal = arm2_inputs(a)
    retest = judge_rows(rd, f"a2-retest-{a.model}")
    ret = {r["retest_of"] for r in retest}
    ctrl = [r for r in judge_rows(rd, f"a2-fc3-{a.model}") if r["task"] in ("fc3_alpha0", "fc3_label_prompt") or r["id"] in ret]
    out = {**freeze2_compute(a.model, roles, ctrl, retest, alpha0, cal, read_jsonl(b / "samples" / "coherence_inputs.jsonl")),
           "created_utc": utc()}
    write_json(a.out, out)
    print("FREEZE2_OK", json.dumps(finite({"g_coh": out["g_coh"]["pass"], "g_judge2": out["g_judge2"]})))


def cmd_unblind2(a):
    assert not pathlib.Path(a.out).exists(), f"refusing to overwrite {a.out}"
    unblind_refusals(a.thresholds, a.journal)
    pd, roles, b, rd, _, _ = arm2_inputs(a)
    v = unblind2_compute(a.model, roles, json.loads(pathlib.Path(a.thresholds).read_text()), judge_rows(rd, f"a2-fc3-{a.model}"),
                         judge_rows(rd, f"a2-guess-{a.model}"), json.loads((b / "metrics.json").read_text()),
                         json.loads((pd / f"dose_scale_{a.model}.json").read_text())["alpha_c"] / 2)
    write_json(a.out, {**v, "created_utc": utc()})
    append_grid(rd / "grid.md", grid2(v))
    print("UNBLIND2_OK", json.dumps(finite({k: r["label"] for k, r in v["rows"].items()}), ensure_ascii=False))


def cmd_study2(a):
    rd = pathlib.Path(a.results_dir)
    vs = verdicts(rd, 2)
    counted = [m for m, v in vs.items() if not v["rows"]["H_suff"]["label"].startswith("CANCELLED")]
    out = {"models": sorted(vs), "counted": counted,
           "H_suff": study_label([v["rows"]["H_suff"]["label"] for v in vs.values()], "SUPPORTED"),
           "H_depth": study_label([v["rows"]["H_depth"]["label"] for v in vs.values()], "SUPPORTED")}
    write_json(rd / "study_arm2.json", out)
    append_grid(rd / "grid.md", study_grid(2, {"H_suff": out["H_suff"], "H_depth": out["H_depth"]}, counted, sorted(vs)))
    print("STUDY2_OK", json.dumps(out))


def cmd_missed(a):
    rd, pd = pathlib.Path(a.results_dir), pathlib.Path(a.plan_dir)
    ds = {json.loads(p.read_text())["model_key"]: json.loads(p.read_text()) for p in sorted(pd.glob("dose_scale_*.json"))}
    rows = missed_compute(verdicts(rd, 1), ds)
    out = rd / "missed_predictions.md"
    assert not out.exists(), f"refusing to overwrite {out}"
    out.write_text("# Missed predictions (SPEC §5.6)\n\n| prediction | predicted | observed | artifact | result |\n|---|---|---|---|---|\n" +
                   "\n".join(f"| {r['prediction']} | {r['predicted']} | {r['observed']} | {r['artifact']} | {'MISSED' if r['missed'] else 'hit'} |"
                             for r in rows) + "\n")
    print("MISSED_OK", json.dumps({"n": len(rows), "missed": sum(r["missed"] for r in rows)}))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="neuron_rw_analysis")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def p(name, *req, multi=()):
        s = sub.add_parser(name)
        for k in req:
            s.add_argument(k, required=True)
        for k in multi:
            s.add_argument(k, action="append", required=True)
        return s
    p("tokcheck", "--plan-dir", multi=("--tokenizer",))
    p("gates0", "--model", "--plan-dir", "--bank", "--results-dir")
    p("dose_scale", "--model", "--bank", "--out")
    p("replacement", "--plan-dir", "--bank", "--out")
    b = p("budget", "--plan-dir", "--out", multi=("--bank",))
    b.add_argument("--spent-hours", type=float, required=True)
    b.add_argument("--arm1-bank", action="append", default=None)
    p("freeze0", "--model", "--plan-dir", "--results-dir", "--out")
    p("unblind0", "--model", "--plan-dir", "--bank", "--results-dir", "--thresholds", "--journal", "--out")
    p("study0", "--results-dir")
    r = p("repair", "--plan-dir", "--results-dir")
    r.add_argument("--model")
    r.add_argument("--bank")
    r.add_argument("--pooled", action="store_true")
    p("freeze1", "--model", "--plan-dir", "--bank", "--arm0-bank", "--out")
    p("unblind1", "--model", "--plan-dir", "--bank", "--arm0-bank", "--thresholds", "--journal", "--out")
    p("draw2", "--model", "--plan-dir", "--results-dir")
    p("freeze2", "--model", "--plan-dir", "--bank", "--arm0-bank", "--results-dir", "--out")
    p("unblind2", "--model", "--plan-dir", "--bank", "--arm0-bank", "--results-dir", "--thresholds", "--journal", "--out")
    p("study2", "--results-dir")
    p("missed", "--results-dir", "--plan-dir")
    a = ap.parse_args(argv)
    if a.cmd == "repair":
        assert a.pooled or (a.model and a.bank), "repair needs --model and --bank, or --pooled"
    globals()[f"cmd_{a.cmd}"](a)


if __name__ == "__main__":
    main()
