"""NEURONOFF analysis (SPEC.md §5.4-5.5, §6, §7, §9.3, §9.6; SCHEMA.md v3 §4): freeze, unblind, armb_counts.

    python -m infra.pg.neuron_off_analysis freeze --model M --bank <cell>/out --pairs plan/pairs_M.json \
        --out results/thresholds_M.json
    python -m infra.pg.neuron_off_analysis unblind --model M --bank <cell>/out --pairs plan/pairs_M.json \
        --plan plan/plan_M.json --thresholds results/thresholds_M.json --journal JOURNAL.md --out results/verdict_M.json
    python -m infra.pg.neuron_off_analysis unblind --study --results results/
    python -m infra.pg.neuron_off_analysis armb_counts --bank <cell>/out --plan plan/plan_M.json \
        --out results/armb_counts_M.json [--patterns <json>]
`python -m infra.pg.neuron_off_core <command> ...` runs the same commands (the module SPEC §9.6 names).

The statistics are pure functions of loaded JSON (freeze_compute, unblind_compute, study_rows, armb_counts_compute);
the command wrappers do the reads (through the blind guard `Bank`), the git checks and the writes.

Rules fixed here where SPEC is silent (assumptions, for the spec writer to ratify):
 B1 Random signs s_j = numpy default_rng(20261025).choice([-1, 1], size=len(d)); every bootstrap draws from its own
    fresh default_rng(20261025); intervals are 2.5th and 97.5th percentiles (numpy linear).
 B2 R-c: 2,000 outer draws of size n from s_j·d_j + 1.5·δ; in each, M = median and lo = 2.5th percentile of 1,000
    inner bootstrap medians (SPEC gives no inner count); the rule fires when lo > 0 and M >= δ. Collateral and energy
    use the same positive-direction rule with δ_c, δ_e (by symmetry it is the power of H_spec too).
 B3 EQUIVALENT (collateral) and H_morcos on the energy row also require their own R-b.
 B4 Per-pole gates are recomputed from the per-pole file (G-ident: identity <= clean repeat; G-fit from the contexts
    with the tolerances banked in the file; G-pc: mean of the banked contexts against the banked floor and ceiling)
    and must equal the job's booleans. A registered per-pole failing input that did not fail is counted and
    reported (fit_failing_input_not_failed, pc_failing_input_not_failed); it does not cancel the pole.
 B5 freeze reads Arm B teacher lines of conditions clean, identity, ablate_ctrl1, ablate_ctrl2 and ablate_layer and
    never ablate_pole; m_B from D0_j = Δ_ctrl1,j - Δ_ctrl2,j on R1; pc_mean_drop = mean Δ_layer on R1; room as §5.5.
 B6 Arm B prompt validity: prefix_property true on the clean line. Arm B G-ident: every valid prompt's identity line
    has max_abs_dlogit_vs_clean <= controls.determinism.max_abs_dlogit_clean_repeat, else the pole is cancelled.
 B7 unblind takes --plan (banked_max_abs for R3).
 B8 A pair whose per-pole file is missing is cancelled ("not measured"). The model's labels are cancelled when
    metrics.gates has a false entry or G-floor's 80% constructible rule fails.
 B9 Git: the thresholds file is tracked with no working-tree change, and the earliest commit adding the journal's
    "## ... PREDICTIONS" heading is a strict ancestor of the earliest commit adding the thresholds file.
 B10 F42 row: held-out contexts only (share at window position 1, poles of layers 10-11, G4).
 B11 Study rule: a model counts when its own-context headline label (collateral label) is not cancelled.
 B12 freeze, like unblind, refuses an existing output file.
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

SEED = 20261025
N_BOOT = 10_000
N_PLANNED = 100
RC_OUTER, RC_INNER, RC_SHIFT, RC_SHARE = 2_000, 1_000, 1.5, 0.8
BAL = math.log(1.5)
GN_PAIRS, GN_NULL = 60, 20
PC_SHARE = 0.30
FLOOR_SHARE = 0.8
ARMB_MAX_EXCLUDED = 2
ROOM_X, ROOM_MIN = 5.0, 0.1
R3_FRAC = 0.3
BEHAVIOUR_MIN, TEX_POLE, TEX_MIN = 0.10, "L04N5165+", 1.0
FREEZE_CONDITIONS = ("clean", "identity", "ablate_ctrl1", "ablate_ctrl2", "ablate_layer")
COUNT_CONDITIONS = ("clean", "ablate_pole", "ablate_ctrl1")
OPPOSITE = {"H_cause": "H_readout", "H_readout": "H_cause", "H_spec": "REVERSED", "REVERSED": "H_spec"}
PATTERNS = {                                  # SPEC §5.4, byte for byte
    "L07N10202-": r"\buseEffect\b",
    "L06N599+": r"\bimport\s+[\w.]+\s+as\s+\w+|\bfrom\s+[\w.]+\s+import\s+\w+\s+as\s+\w+",
    "L08N7823+": r'(?i)\breferences\s+[\w.`"\[\]]+\s*\(',
    "L11N5238+": r"(?i)\bforeign\s+key\b",
    "L27N2924-": r"\bAngular(JS)?\b|@angular/",
    "L08N3398-": r'''\stitle\s*=\s*["']|\btitle\s+attribute\b|attr\(\s*['"]title''',
    "L04N5165+": r"\\[A-Za-z]+|\\[%&$#_{}]",
}


def stem(pole: str) -> str:
    return pole.replace("+", "p").replace("-", "m")


def utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha256(path) -> str:
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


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
    path.write_text(json.dumps(finite(obj), indent=1))


# ------------------------------------------------------------------------------------------ statistics
def boot(x, stat, size=None, n_boot=N_BOOT) -> tuple[float, float]:
    x = np.asarray(x, dtype=np.float64)
    rng = np.random.default_rng(SEED)
    vals = stat(x[rng.integers(0, len(x), (n_boot, len(x) if size is None else size))], axis=1)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def median_ci(x) -> dict:
    if not len(x):
        return {"n": 0, "M": None, "lo": None, "hi": None}
    lo, hi = boot(x, np.median)
    return {"n": len(x), "M": float(np.median(x)), "lo": lo, "hi": hi}


def mean_ci(x) -> dict:
    if not len(x):
        return {"n": 0, "mean": None, "lo": None, "hi": None}
    lo, hi = boot(x, np.mean)
    return {"n": len(x), "mean": float(np.mean(x)), "lo": lo, "hi": hi}


def signs(n: int) -> np.ndarray:
    return np.random.default_rng(SEED).choice([-1.0, 1.0], size=n)


def room(d, delta, n: int) -> dict:
    """R-a, R-b, R-c of SPEC §7.2 on null differences d at pair count n (B1, B2)."""
    out = {"n": n, "R_a": num(delta) and delta > 0, "hw95": None, "morcos_room": False, "power": None,
           "direction_room": False}
    if not out["R_a"] or len(d) == 0 or n < 1:
        return out
    x = signs(len(d)) * np.asarray(d, dtype=np.float64)
    lo, hi = boot(x, np.median, size=n)
    y = x + RC_SHIFT * delta
    rng = np.random.default_rng(SEED)
    fires = 0
    for _ in range(RC_OUTER):
        s = y[rng.integers(0, len(y), n)]
        inner = np.median(s[rng.integers(0, n, (RC_INNER, n))], axis=1)
        fires += bool(np.percentile(inner, 2.5) > 0 and np.median(s) >= delta)
    out.update(hw95=(hi - lo) / 2, morcos_room=(hi - lo) / 2 < delta, power=fires / RC_OUTER,
               direction_room=fires / RC_OUTER >= RC_SHARE)
    return out


def label_own(s: dict, delta: float, rm: dict) -> str:
    M, lo, hi = s["M"], s["lo"], s["hi"]
    if lo > 0 and M >= delta:
        return "H_cause"
    if hi < 0 and M <= -delta:
        return "H_readout"
    if -delta < lo and hi < delta and rm["morcos_room"]:
        return "H_morcos"
    return "INCONCLUSIVE directional" if lo > 0 or hi < 0 else "INCONCLUSIVE"


def label_coll(s: dict, delta: float, rm: dict) -> str:
    M, lo, hi = s["M"], s["lo"], s["hi"]
    if hi < 0 and M <= -delta:
        return "H_spec"
    if lo > 0 and M >= delta:
        return "REVERSED"
    if -delta < lo and hi < delta and rm["morcos_room"]:
        return "EQUIVALENT"
    return "INCONCLUSIVE"


# ------------------------------------------------------------------------------------------ per pole
def own(rec) -> float:
    return float(np.mean([c["dnll"] for c in rec["own"]["contexts"]]))


def coll(rec) -> float:
    return rec["collateral"]["dnll"]


def energy(rec) -> float:
    return float(np.mean([c["removed_norm"] for c in rec["own"]["contexts"]]))


def own_e(rec) -> float:
    return own(rec) / energy(rec)


def pole_gates(rec) -> dict:
    """G-ident, G-fit, G-pc recomputed from the per-pole file (B4)."""
    idn, rp, pc = rec["identity"], rec["reproduction"], rec["positive_control"]
    ia, ib = idn["max_abs_dlogit_identity"], idn["max_abs_dlogit_clean_repeat"]
    g_ident = num(ia) and num(ib) and ia <= ib
    ctx = rec["own"]["contexts"]
    rel = [abs(c["a_ours"] / c["a_banked"] - 1.0) for c in ctx]
    mism = sum(not (c["a_ours"] > 0 if rec["sign"] == 1 else c["a_ours"] < 0) for c in ctx)
    g_fit = bool(rel) and float(np.percentile(rel, 50)) <= rp["median_rel_tol"] and \
        float(np.percentile(rel, 95)) <= rp["p95_rel_tol"] and mism == 0
    pm = float(np.mean([x["dnll"] for x in pc["contexts"]]))
    g_pc = num(pm) and pc["floor_nats"] <= pm <= pc["ceiling_nats"]
    assert (g_ident, g_fit, g_pc) == (idn["pass"], rp["pass"], pc["pass"]), \
        f"{rec['pole']}: recomputed gates {(g_ident, g_fit, g_pc)} differ from the job's"
    reasons = [n for n, g in (("G-ident", g_ident), ("G-fit", g_fit), ("G-pc", g_pc)) if not g]
    return {"valid": not reasons, "reasons": reasons, "fit_failing_input_failed": not rp["failing_input"]["pass"],
            "pc_failing_input_failed": not pc["failing_input"]["pass"]}


def pair_status(ids: tuple, poles: dict, gates: dict) -> list:
    reasons = []
    for q in ids:
        if poles.get(q) is None:
            reasons.append(f"{q}: not measured")
        else:
            reasons += [f"{q}: {r}" for r in gates[q]["reasons"]]
    return reasons


def null_ids(pairs: dict) -> set:
    return {x["ctrl"] for x in pairs["null_pairs"]} | {x["extra"] for x in pairs["null_pairs"]}


# ------------------------------------------------------------------------------------------ Arm B
def armb_prompts(lines: dict) -> tuple[list, list]:
    """(valid prompt ids, excluded prompt ids) by the prefix property of the clean line."""
    clean = lines["clean"]
    return sorted(i for i in clean if clean[i]["prefix_property"]), sorted(i for i in clean if not clean[i]["prefix_property"])


def delta(lines: dict, cond: str, i: int, key: str = "logp_sum") -> float:
    """Δ_x,j = logp_clean,j - logp_x,j (positive = the continuation became less likely)."""
    return lines["clean"][i][key] - lines[cond][i][key]


def m_b(lines: dict, valid: list) -> tuple[float, list]:
    d0 = np.array([delta(lines, "ablate_ctrl1", i) - delta(lines, "ablate_ctrl2", i) for i in valid])
    x = signs(len(d0)) * d0
    rng = np.random.default_rng(SEED)
    draws = np.abs(x[rng.integers(0, len(x), (N_BOOT, len(x)))].mean(axis=1))
    return float(np.percentile(draws, 97.5)), d0.tolist()


# ------------------------------------------------------------------------------------------ freeze
def freeze_compute(pairs: dict, poles: dict, teacher: dict, n_planned: int = N_PLANNED) -> dict:
    """Thresholds from control data only. poles: {control pole id: per-pole file or None}; teacher: {Arm B target:
    {condition: {prompt i: line}}} with FREEZE_CONDITIONS only."""
    allowed = null_ids(pairs)
    forbidden = {x["one"] for x in pairs["pairs"]} | {e["pole"] for e in pairs["arm_b"]}
    assert set(poles) <= allowed and not (set(poles) & forbidden), "freeze was handed a pole outside the null pairs"
    assert all(set(t) <= set(FREEZE_CONDITIONS) for t in teacher.values()), "freeze was handed an ablate_pole line"
    gates = {q: pole_gates(r) for q, r in poles.items() if r is not None}
    valid, cancelled = [], []
    for x in pairs["null_pairs"]:
        reasons = pair_status((x["ctrl"], x["extra"]), poles, gates)
        (cancelled.append({"pair_id": x["pair_id"], "reasons": reasons}) if reasons else valid.append(x))
    d = [own(poles[x["ctrl"]]) - own(poles[x["extra"]]) for x in valid]
    dc = [coll(poles[x["ctrl"]]) - coll(poles[x["extra"]]) for x in valid]
    de = [own_e(poles[x["ctrl"]]) - own_e(poles[x["extra"]]) for x in valid]
    dl = {k: (float(np.median(np.abs(v))) if v else float("nan")) for k, v in (("own", d), ("coll", dc), ("e", de))}
    arm_b = {}
    for e in pairs["arm_b"]:
        lines = teacher[e["pole"]]
        ok, excluded = armb_prompts(lines)
        mB, d0 = m_b(lines, ok)
        drop = float(np.mean([delta(lines, "ablate_layer", i) for i in ok]))
        arm_b[e["pole"]] = {"ctrl1": e["ctrl1"], "ctrl2": e["ctrl2"], "n_prompts_valid": len(ok),
                            "excluded_prompts": excluded, "cancelled": len(excluded) > ARMB_MAX_EXCLUDED,
                            "m_B": mB, "null_diffs": d0, "pc_mean_drop": drop,
                            "room": drop >= ROOM_X * mB and drop >= ROOM_MIN}
    return {"arm_a": {"n_null_pairs": len(pairs["null_pairs"]), "n_null_valid": len(valid), "cancelled": cancelled,
                      "delta_own": dl["own"], "delta_coll": dl["coll"], "delta_e": dl["e"],
                      "rule": "delta = median_j |d_j| over valid null pairs (SPEC §7.2)",
                      "room": {"own": room(d, dl["own"], n_planned), "coll": room(dc, dl["coll"], n_planned),
                               "energy": room(de, dl["e"], n_planned)},
                      "null_diffs_own": d, "null_diffs_coll": dc, "null_diffs_e": de,
                      "fit_failing_input_not_failed": sum(not g["fit_failing_input_failed"] for g in gates.values()),
                      "pc_failing_input_not_failed": sum(not g["pc_failing_input_failed"] for g in gates.values())},
            "arm_b": arm_b}


# ------------------------------------------------------------------------------------------ unblind
def model_gate_reasons(metrics: dict, controls: dict) -> list:
    g = metrics.get("gates")
    if g is None:
        return ["gates not run"]
    reasons = [k for k in ("known_number_pass", "determinism_pass", "identity_failing_input_fails") if g.get(k) is not True]
    f = g["floor"]
    built = f["n_layers"] - f["n_not_constructible"]
    if f["n_pass"] != built:
        reasons.append("G-floor: a constructible layer failed")
    if built < FLOOR_SHARE * f["n_layers"]:
        reasons.append("G-floor: fewer than 80% of layers constructible")
    return reasons


def armb_verdict(e: dict, lines: dict, thr: dict, banked_max_abs: float, sign: int, det_bound: float) -> dict:
    ok, excluded = armb_prompts(lines)
    out = {"pole": e["pole"], "ctrl1": e["ctrl1"], "ctrl2": e["ctrl2"], "n_prompts_valid": len(ok),
           "excluded_prompts": excluded, "m_B": thr["m_B"], "pc_mean_drop": thr["pc_mean_drop"]}
    bad_ident = [i for i in ok if not lines["identity"][i]["max_abs_dlogit_vs_clean"] <= det_bound]
    rows = {}
    for key, name in (("logp_sum", "R1"), ("logp_first", "R2")):
        dp = [delta(lines, "ablate_pole", i, key) for i in ok]
        dc1 = [delta(lines, "ablate_ctrl1", i, key) for i in ok]
        rows[name] = {"delta_pole_mean": float(np.mean(dp)), "delta_ctrl1_mean": float(np.mean(dc1)),
                      "D": mean_ci([a - b for a, b in zip(dp, dc1)])}
    r3, n3 = [], 0
    for i in ok:
        a = lines["clean"][i]["pole_a_inputs"]
        ks = [k for k, x in enumerate(a) if (x > 0 if sign == 1 else x < 0) and abs(x) >= R3_FRAC * banked_max_abs]
        if not ks:
            n3 += 1
            continue
        lp = {c: lines[c][i]["logp_per_token"] for c in ("clean", "ablate_pole", "ablate_ctrl1")}
        r3.append([float(np.mean([lp["clean"][k] - lp[c][k] for k in ks])) for c in ("ablate_pole", "ablate_ctrl1")])
    rows["R3"] = {"n_prompts": len(r3), "n_excluded_no_position": n3,
                  "delta_pole_mean": float(np.mean([x[0] for x in r3])) if r3 else None,
                  "delta_ctrl1_mean": float(np.mean([x[1] for x in r3])) if r3 else None,
                  "D": mean_ci([x[0] - x[1] for x in r3])}
    out["readouts"] = rows
    D = rows["R1"]["D"]
    if len(excluded) > ARMB_MAX_EXCLUDED:
        v = "CANCELLED: prefix property fails on more than 2 prompts"
    elif bad_ident:
        v = f"CANCELLED: G-ident fails on prompts {bad_ident}"
    elif not thr["room"]:
        v = "instrument not shown to fire"
    elif D["mean"] > thr["m_B"] and D["lo"] > 0:
        v = "SPECIAL"
    elif D["mean"] <= thr["m_B"]:
        v = "NOT-SPECIAL"
    else:
        v = "UNRESOLVED"
    out["verdict"] = v
    return out


def unblind_compute(pairs: dict, poles: dict, metrics: dict, controls: dict, thresholds: dict, verdict_rows: dict,
                    teacher: dict, plan_poles: dict) -> dict:
    model = pairs["model_key"]
    ta = thresholds["arm_a"]
    gates = {q: pole_gates(r) for q, r in poles.items() if r is not None}
    valid, cancelled = [], []
    for x in pairs["pairs"]:
        reasons = pair_status((x["one"], x["ctrl"]), poles, gates)
        (cancelled.append({"pair_id": x["pair_id"], "reasons": reasons}) if reasons else valid.append(x))
    measured = [q for q in poles if poles[q] is not None]
    pc_cancel_share = sum("G-pc" in gates[q]["reasons"] for q in measured) / max(len(measured), 1)
    D = [own(poles[x["one"]]) - own(poles[x["ctrl"]]) for x in valid]
    Dc = [coll(poles[x["one"]]) - coll(poles[x["ctrl"]]) for x in valid]
    De = [own_e(poles[x["one"]]) - own_e(poles[x["ctrl"]]) for x in valid]
    n = len(valid)
    st = {"own": median_ci(D), "coll": median_ci(Dc), "energy": median_ci(De)}
    dl = {"own": ta["delta_own"], "coll": ta["delta_coll"], "energy": ta["delta_e"]}
    rm = {"own": room(ta["null_diffs_own"], dl["own"], n), "coll": room(ta["null_diffs_coll"], dl["coll"], n),
          "energy": room(ta["null_diffs_e"], dl["energy"], n)}
    logs = [math.log(energy(poles[x["one"]]) / energy(poles[x["ctrl"]])) for x in valid]
    B = float(np.median(logs)) if logs else float("nan")
    bal = num(B) and -BAL <= B <= BAL

    model_reasons = model_gate_reasons(metrics, controls)
    if not num(B):
        model_reasons.append("G-bal: B is not a number")
    if pc_cancel_share > PC_SHARE:
        model_reasons.append("instrument not shown to fire (G-pc cancels more than 30% of poles)")
    if n < GN_PAIRS or ta["n_null_valid"] < GN_NULL:
        model_reasons.append(f"underpowered after gates ({n} valid pairs, {ta['n_null_valid']} valid null pairs)")

    def lab(kind, fn):
        if model_reasons:
            return "CANCELLED: " + "; ".join(model_reasons)
        if not rm[kind]["R_a"]:
            return "CANCELLED: no range"
        return fn(st[kind], dl[kind], rm[kind])
    labels = {"own": lab("own", label_own), "coll": lab("coll", label_coll), "energy": lab("energy", label_own)}
    stamps = {k: {"morcos": "room" if rm[k]["morcos_room"] else "no room",
                  "direction": "powered" if rm[k]["direction_room"] else "underpowered for a direction"} for k in rm}

    def side(fn, role):
        return median_ci([fn(poles[x[role]]) for x in valid])
    clean_nll = lambda r: float(np.mean([c["clean_nll"] for c in r["own"]["contexts"]]))  # noqa: E731
    strata = {}
    for name, key in (("explainer", lambda x: verdict_rows[x["one"]]["explainer_model"]),
                      ("tercile", lambda x: verdict_rows[x["one"]]["tercile"]),
                      ("sign", lambda x: poles[x["one"]]["sign"])):
        groups = {}
        for x, d in zip(valid, D):
            groups.setdefault(str(key(x)), []).append(d)
        strata[name] = {k: median_ci(v) for k, v in sorted(groups.items())}
    ms = [s["M"] for s in strata["explainer"].values() if s["M"] is not None]
    secondary = {"energy_normalized": {"stats": st["energy"], "delta_e": dl["energy"], "room": rm["energy"],
                                       "label": labels["energy"]},
                 "strata": strata, "B3_explainer_same_sign": len(ms) == 2 and (ms[0] > 0) == (ms[1] > 0),
                 "selectivity_own_over_coll": {r: {**median_ci([own(poles[x[r]]) / coll(poles[x[r]]) for x in valid
                                                                if coll(poles[x[r]]) != 0]),
                                                   "n_zero_coll_excluded": sum(coll(poles[x[r]]) == 0 for x in valid)}
                                               for r in ("one", "ctrl")}}
    if model == "G4":
        ctx = [c for x in valid for r in ("one", "ctrl") if poles[x[r]]["layer"] in (10, 11)
               for c in poles[x[r]]["own"]["contexts"]]
        secondary["F42_heldout_share_pos1_layers_10_11"] = (sum(c["pos"] == 1 for c in ctx) / len(ctx)) if ctx else None
    det_bound = controls["determinism"]["max_abs_dlogit_clean_repeat"]
    arm_b = {e["pole"]: armb_verdict(e, teacher[e["pole"]], thresholds["arm_b"][e["pole"]],
                                     plan_poles[e["pole"]]["banked_max_abs"], plan_poles[e["pole"]]["sign"], det_bound)
             for e in pairs["arm_b"]}
    b_reasons = [k for k in ("known_number_pass", "determinism_pass", "identity_failing_input_fails")
                 if (metrics.get("gates") or {}).get(k) is not True]           # SPEC §6: these also cancel Arm B
    if b_reasons:
        arm_b = {k: {**b, "verdict": "CANCELLED: " + "; ".join(b_reasons)} for k, b in arm_b.items()}
    return {"model_key": model, "n_pairs": len(pairs["pairs"]), "n_valid": n, "cancelled": cancelled,
            "n_null_valid": ta["n_null_valid"], "model_reasons": model_reasons,
            "M": st["own"]["M"], "lo": st["own"]["lo"], "hi": st["own"]["hi"], "stats": st,
            "delta": dl["own"], "delta_c": dl["coll"], "delta_e": dl["energy"], "room": rm, "stamps": stamps,
            "label_own": labels["own"], "label_coll": labels["coll"], "label_energy": labels["energy"],
            "headline_own": labels["own"] if bal else labels["energy"], "headline_rule": "raw" if bal else "energy (G-bal failed)",
            "B": B, "G_bal_pass": bal,
            "absolute": {"own_one": side(own, "one"), "own_ctrl": side(own, "ctrl"), "coll_one": side(coll, "one"),
                         "coll_ctrl": side(coll, "ctrl"), "clean_nll_one": side(clean_nll, "one"),
                         "clean_nll_ctrl": side(clean_nll, "ctrl")},
            "pc_cancel_share": pc_cancel_share,
            "fit_failing_input_not_failed": sum(not g["fit_failing_input_failed"] for g in gates.values()),
            "pc_failing_input_not_failed": sum(not g["pc_failing_input_failed"] for g in gates.values()),
            "secondary": secondary, "arm_b": arm_b}


def study_label(labels: list) -> str:
    if len(labels) == 2:
        return labels[0] if labels[0] == labels[1] else "MIXED"
    if len(labels) >= 3:
        for x in sorted(set(labels)):
            if labels.count(x) >= 2 and OPPOSITE.get(x) not in labels:
                return x
    return "MIXED"


def study_rows(verdicts: list) -> dict:
    own_l = [v["headline_own"] for v in verdicts if not v["headline_own"].startswith("CANCELLED")]
    coll_l = [v["label_coll"] for v in verdicts if not v["label_coll"].startswith("CANCELLED")]
    return {"models": [v["model_key"] for v in verdicts], "own": study_label(own_l), "coll": study_label(coll_l),
            "own_labels": own_l, "coll_labels": coll_l}


# ------------------------------------------------------------------------------------------ Arm B counts
def armb_counts_compute(entries: list, samples: dict, patterns: dict) -> dict:
    """SPEC §5.4 on every completion. entries: plan.arm_b; samples: {pole: [sample lines]}."""
    out = {}
    for e in entries:
        pid = e["pole"]
        pat = re.compile(patterns[pid])
        prompts = {p["i"]: p["prompt"] for p in e["prompts"]}
        per = {}
        for s in samples[pid]:
            if s["condition"] not in COUNT_CONDITIONS:
                continue
            pre = prompts[s["i"]][-200:]
            per.setdefault(s["condition"], {}).setdefault(s["i"], []).append(
                sum(1 for m in pat.finditer(pre + s["completion"]) if m.end() > len(pre)))
        table = {c: {str(i): {"n": len(v), "presence": sum(x > 0 for x in v), "mean_matches": float(np.mean(v))}
                     for i, v in sorted(per[c].items())} for c in COUNT_CONDITIONS}
        tex = pid == TEX_POLE
        rate = lambda c, i: table[c][i]["mean_matches"] if tex else table[c][i]["presence"] / table[c][i]["n"]  # noqa: E731
        ids = sorted(set.intersection(*(set(table[c]) for c in COUNT_CONDITIONS)), key=int)
        diff = [rate("ablate_ctrl1", i) - rate("ablate_pole", i) for i in ids]
        s = mean_ci(diff)
        thr = TEX_MIN if tex else BEHAVIOUR_MIN
        out[pid] = {"pattern": patterns[pid], "readout": "mean matches per completion" if tex else "presence rate",
                    "table": table, "difference": s, "threshold": thr,
                    "behaviour_changed": s["mean"] is not None and s["mean"] >= thr and s["lo"] > 0}
    return out


# ------------------------------------------------------------------------------------------ files and guards
class Bank:
    """Reads a cell's out/ directory; with `allowed`, refuses any other pole id (SPEC §9.3 blind protocol)."""

    def __init__(self, root, allowed: set | None = None):
        self.root, self.allowed, self.read = pathlib.Path(root), allowed, {}

    def _load(self, path):
        self.read[str(path)] = sha256(path)
        return path.read_text()

    def json(self, name):
        return json.loads(self._load(self.root / name))

    def pole(self, pid):
        if self.allowed is not None and pid not in self.allowed:
            raise PermissionError(f"blind protocol: {pid} is not a null-pair control pole")
        path = self.root / "poles" / f"{stem(pid)}.json"
        return json.loads(self._load(path)) if path.exists() else None

    def teacher(self, target, conditions):
        out = {c: {} for c in conditions}
        for line in self._load(self.root / "arm_b" / f"{stem(target)}_teacher.jsonl").splitlines():
            r = json.loads(line)
            if r["condition"] in conditions:
                out[r["condition"]][r["i"]] = r
        return out

    def samples(self, target):
        return [json.loads(x) for x in self._load(self.root / "arm_b" / f"{stem(target)}_samples.jsonl").splitlines()]


def git(cwd, *args) -> str:
    return subprocess.run(["git", "-C", str(cwd), *args], check=True, capture_output=True, text=True).stdout.strip()


def unblind_refusals(thresholds, journal):
    """B9: raises unless the thresholds file is committed and clean and the PREDICTIONS heading came strictly before."""
    thresholds, journal = pathlib.Path(thresholds).resolve(), pathlib.Path(journal).resolve()
    top = git(thresholds.parent, "rev-parse", "--show-toplevel")
    if git(top, "status", "--porcelain", "--", str(thresholds)) or not git(top, "ls-files", "--", str(thresholds)):
        raise PermissionError(f"{thresholds} is not committed or has a working-tree change")
    heads = [x for x in journal.read_text().splitlines() if x.startswith("## ") and "PREDICTIONS" in x]
    if not heads:
        raise PermissionError(f"{journal} has no PREDICTIONS heading")
    p = git(top, "log", "--format=%H", "-S", heads[0], "--", str(journal)).splitlines()
    t = git(top, "log", "--diff-filter=A", "--format=%H", "--", str(thresholds)).splitlines()
    if not p or not t:
        raise PermissionError("the PREDICTIONS heading or the thresholds file is not in git history")
    p0, t0 = p[-1], t[-1]
    ok = p0 != t0 and subprocess.run(["git", "-C", top, "merge-base", "--is-ancestor", p0, t0]).returncode == 0
    if not ok:
        raise PermissionError(f"PREDICTIONS commit {p0[:8]} is not strictly before thresholds commit {t0[:8]}")


def cmd_freeze(a):
    pairs = json.loads(pathlib.Path(a.pairs).read_text())
    assert pairs["model_key"] == a.model, f"pairs file is for {pairs['model_key']}"
    allowed = null_ids(pairs)
    bank = Bank(a.bank, allowed)
    poles = {q: bank.pole(q) for q in sorted(allowed)}
    teacher = {e["pole"]: bank.teacher(e["pole"], FREEZE_CONDITIONS) for e in pairs["arm_b"]}
    thr = freeze_compute(pairs, poles, teacher)
    write_json(a.out, {"model_key": a.model, "created_utc": utc(),
                       "inputs": {a.pairs: sha256(a.pairs), **bank.read}, **thr})
    print("FREEZE_OK", json.dumps(finite({"delta_own": thr["arm_a"]["delta_own"], "delta_coll": thr["arm_a"]["delta_coll"],
                                          "n_null_valid": thr["arm_a"]["n_null_valid"],
                                          "room_own": thr["arm_a"]["room"]["own"]})))


def grid_lines(v: dict) -> list:
    f = lambda x: "—" if x is None else f"{x:.4g}"  # noqa: E731
    s, c = v["stats"]["own"], v["stats"]["coll"]
    rows = [f"| {v['model_key']} | own | {v['headline_own']} ({v['headline_rule']}; raw {v['label_own']}) | "
            f"{f(s['M'])} [{f(s['lo'])}, {f(s['hi'])}] | δ {f(v['delta'])} | {v['n_valid']}/{v['n_pairs']} pairs |",
            f"| {v['model_key']} | collateral | {v['label_coll']} | {f(c['M'])} [{f(c['lo'])}, {f(c['hi'])}] | "
            f"δ_c {f(v['delta_c'])} | B {f(v['B'])} |"]
    for p, b in v["arm_b"].items():
        D = b["readouts"]["R1"]["D"]
        rows.append(f"| {v['model_key']} | Arm B {p} | {b['verdict']} | mean D {f(D['mean'])} [{f(D['lo'])}, "
                    f"{f(D['hi'])}] | m_B {f(b['m_B'])} | {b['n_prompts_valid']} prompts |")
    return rows


def append_grid(path, rows):
    path = pathlib.Path(path)
    head = "" if path.exists() else "| model | readout | label | estimate | threshold | n |\n|---|---|---|---|---|---|\n"
    with open(path, "a") as fh:
        fh.write(head + "\n".join(rows) + "\n")


def cmd_unblind(a):
    if a.study:
        res = pathlib.Path(a.results)
        verdicts = [json.loads(p.read_text()) for p in sorted(res.glob("verdict_*.json"))]
        rows = study_rows(verdicts)
        append_grid(res / "grid.md", [f"| study | own | {rows['own']} | {rows['own_labels']} | | {rows['models']} |",
                                      f"| study | collateral | {rows['coll']} | {rows['coll_labels']} | | |"])
        print("STUDY", json.dumps(rows))
        return
    assert not pathlib.Path(a.out).exists(), f"refusing to overwrite {a.out}"
    unblind_refusals(a.thresholds, a.journal)
    pairs = json.loads(pathlib.Path(a.pairs).read_text())
    plan = json.loads(pathlib.Path(a.plan).read_text())
    thresholds = json.loads(pathlib.Path(a.thresholds).read_text())
    assert pairs["model_key"] == plan["model_key"] == thresholds["model_key"] == a.model, "files name different models"
    vp = pairs["inputs"]["verdict_poles"]
    assert sha256(vp["path"]) == vp["sha256"], f"{vp['path']} changed since the pairs were built"
    verdict_rows = {r["pole"]: r for r in map(json.loads, pathlib.Path(vp["path"]).read_text().splitlines())}
    bank = Bank(a.bank)
    ids = sorted({q for x in pairs["pairs"] for q in (x["one"], x["ctrl"])} | null_ids(pairs))
    poles = {q: bank.pole(q) for q in ids}
    teacher = {e["pole"]: bank.teacher(e["pole"], ("clean", "identity", "ablate_pole", "ablate_ctrl1", "ablate_ctrl2",
                                                   "ablate_layer")) for e in pairs["arm_b"]}
    v = unblind_compute(pairs, poles, bank.json("metrics.json"), bank.json("controls.json"), thresholds, verdict_rows,
                        teacher, plan["poles"])
    v = {"created_utc": utc(), "inputs": {a.pairs: sha256(a.pairs), a.plan: sha256(a.plan),
                                          a.thresholds: sha256(a.thresholds), vp["path"]: vp["sha256"], **bank.read}, **v}
    write_json(a.out, v)
    append_grid(pathlib.Path(a.out).parent / "grid.md", grid_lines(v))
    print("UNBLIND_OK", json.dumps(finite({k: v[k] for k in ("model_key", "n_valid", "M", "lo", "hi", "delta",
                                                             "headline_own", "label_coll", "B")})))


def cmd_armb_counts(a):
    plan = json.loads(pathlib.Path(a.plan).read_text())
    patterns = json.loads(pathlib.Path(a.patterns).read_text()) if a.patterns else PATTERNS
    bank = Bank(a.bank)
    samples = {e["pole"]: bank.samples(e["pole"]) for e in plan["arm_b"]}
    out = armb_counts_compute(plan["arm_b"], samples, patterns)
    write_json(a.out, {"model_key": plan["model_key"], "created_utc": utc(),
                       "inputs": {a.plan: sha256(a.plan), **bank.read}, "poles": out})
    print("ARMB_COUNTS_OK", json.dumps({p: {"behaviour_changed": r["behaviour_changed"],
                                            "difference": finite(r["difference"])} for p, r in out.items()}))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="neuron_off_analysis")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze")
    for k in ("--model", "--bank", "--pairs", "--out"):
        f.add_argument(k, required=True)
    u = sub.add_parser("unblind")
    u.add_argument("--study", action="store_true")
    u.add_argument("--results")
    for k in ("--model", "--bank", "--pairs", "--plan", "--thresholds", "--journal", "--out"):
        u.add_argument(k)
    c = sub.add_parser("armb_counts")
    for k in ("--bank", "--plan", "--out"):
        c.add_argument(k, required=True)
    c.add_argument("--patterns", default=None, help="JSON {pole: regex}; default the frozen SPEC §5.4 table")
    a = ap.parse_args(argv)
    if a.cmd == "unblind" and not a.study:
        missing = [k for k in ("model", "bank", "pairs", "plan", "thresholds", "journal", "out") if getattr(a, k) is None]
        assert not missing, f"unblind needs --{', --'.join(missing)}"
    {"freeze": cmd_freeze, "unblind": cmd_unblind, "armb_counts": cmd_armb_counts}[a.cmd](a)


if __name__ == "__main__":
    main()
