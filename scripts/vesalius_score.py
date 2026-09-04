#!/usr/bin/env python3
"""Apply the frozen VESALIUS §6 decision rules to vesalius_cells.csv. Unblind once.

Every threshold here is quoted from the spec frozen at 2458f585; none was chosen
after seeing a cell. FAIL LOUD.

Usage: python3 scripts/vesalius_score.py <cells.csv> --out <metrics.json>
"""
import argparse
import csv
import json

import numpy as np

from infra.vast.analysis_vesalius import bh_reject, boot_median_ci

DISCOVERY = {"gemma-2b", "Qwen2.5-7B", "Llama-3.1-70B/a"}
CONFIRM = {"Qwen2.5-14B", "Qwen2.5-32B", "Qwen2.5-72B", "Llama-3.1-70B/b"}
SPIKE_BAR = 20.0
NUM = ("pos0_share", "pos0_x_uniform", "pos_share_tail_mean", "top32_share_sum",
       "top32_share_rest", "pos_ref_median", "pr_pos0_eff", "pr_rest_eff",
       "pr_sum_eff", "spearman_pos0_rest", "pos0_top_coord_share", "depth_frac",
       "median_kurtosis", "pos1_rel", "pos2_rel", "pos3_rel")


def load(path):
    rows = []
    for r in csv.DictReader(open(path)):
        for c in NUM:
            r[c] = float(r[c])
        for c in ("layer", "n_layers", "d", "window", "n_zero_coord"):
            r[c] = int(r[c])
        for k in (8, 32, 128):
            for c in (f"J{k}", f"J{k}_uniform_null", f"J{k}_layer_null_med",
                      f"J{k}_layer_null_p90", f"J{k}_p"):
                r[c] = float(r[c])
            r[f"degenerate{k}"] = r[f"degenerate{k}"] == "True"
        r["spike"] = r["pos0_x_uniform"] >= SPIKE_BAR
        rows.append(r)
    return rows


def q1(rows, half, spike, rng, k=32):
    sel = [r for r in rows if r["rung"] in half and r["spike"] is spike]
    live = [r for r in sel if not r[f"degenerate{k}"]]
    if not live:
        return {"n_cells": len(sel), "n_degenerate": len(sel), "verdict": "NO-CELLS"}
    J = np.array([r[f"J{k}"] for r in live])
    null = np.array([r[f"J{k}_layer_null_med"] for r in live])
    unif = np.array([r[f"J{k}_uniform_null"] for r in live])
    rej = bh_reject([r[f"J{k}_p"] for r in live], 0.05)
    med, lo, hi = boot_median_ci(J - null, rng)
    frac = float(rej.mean())
    mJ = float(np.median(J))
    if lo > 0 and frac >= 2 / 3 and mJ >= 0.25:
        v = "IDENTITY"
    elif hi < 0 or (mJ < 0.05 and frac < 1 / 3):
        v = "DISTINCT"
    elif mJ >= 0.25 and lo <= 0 <= hi:
        v = "GLOBAL-BASIS"
    else:
        v = "AMBIGUOUS"
    width = float(np.median([r["pr_pos0_eff"] for r in live]))
    if v == "IDENTITY" and width <= 8:
        v = "IDENTITY (narrow)"
    return {"k": k, "n_cells": len(sel), "n_degenerate": len(sel) - len(live),
            "median_J": mJ, "median_J_minus_layer_null": med, "ci95": [lo, hi],
            "median_layer_null": float(np.median(null)),
            "median_uniform_null": float(np.median(unif)),
            "frac_bh_significant": frac, "median_eff_width_pos0": width,
            "median_spearman": float(np.median(
                [r["spearman_pos0_rest"] for r in live])),
            "verdict": v}


def q2(rows, half):
    sel = [r for r in rows if r["rung"] in half and r["spike"]]
    if not sel:
        return {"n_cells": 0, "verdict": "NO-CELLS"}
    m = {p: float(np.median([r[f"pos{p}_rel"] for r in sel])) for p in (1, 2, 3)}
    mono = float(np.mean([r["pos1_rel"] > r["pos2_rel"] > r["pos3_rel"]
                          for r in sel]))
    if all(0.5 <= m[p] <= 2.0 for p in (1, 2, 3)):
        v = "SINK"
    elif m[1] >= 2.0 and mono >= 2 / 3:
        v = "CONTEXT"
    else:
        v = "AMBIGUOUS"
    return {"n_cells": len(sel), "median_pos_rel": m,
            "frac_monotone_decay": mono, "verdict": v}


def q3(rows, half):
    out = {}
    for name, spike in (("SPIKE", True), ("LOW", False)):
        sel = [r for r in rows if r["rung"] in half and r["spike"] is spike]
        d = np.array([r["top32_share_rest"] - r["top32_share_sum"] for r in sel])
        worst = sel[int(np.argmax(np.abs(d)))] if sel else None
        out[name] = {"n_cells": len(sel),
                     "max_abs_delta32": float(np.abs(d).max()) if sel else None,
                     "median_abs_delta32": float(np.median(np.abs(d))) if sel else None,
                     "worst_cell": worst["cell"] if worst else None,
                     "worst_delta32": float(d[np.argmax(np.abs(d))]) if sel else None,
                     "worst_pos0_x_uniform": worst["pos0_x_uniform"] if worst else None}
    v = "CONTAMINATED" if out["SPIKE"]["max_abs_delta32"] > 0.05 else (
        "INDEPENDENT" if out["LOW"]["max_abs_delta32"] <= 0.05 else "AMBIGUOUS")
    out["verdict"] = v
    return out


def q4(rows):
    out = {}
    for rung in sorted({r["rung"] for r in rows}):
        per = {}
        for site in ("q_proj_in", "o_proj_in", "gate_proj_in"):
            sel = [r for r in rows if r["rung"] == rung and r["site"] == site]
            b = max(sel, key=lambda r: r["pos0_x_uniform"])
            per[site] = {"argmax_layer": b["layer"], "n_layers": b["n_layers"],
                         "depth_frac": round(b["depth_frac"], 4),
                         "max_x_uniform": b["pos0_x_uniform"],
                         "median_x_uniform": float(np.median(
                             [r["pos0_x_uniform"] for r in sel])),
                         "eff_width_pos0_at_argmax": b["pr_pos0_eff"]}
        out[rung] = per
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cells")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    rows = load(a.cells)
    rng = np.random.default_rng(1337)

    m = {"n_cells": len(rows), "freeze_sha": "2458f5857604f1b4d0f974df656cab137046c43b",
         "rule_source": "2026-08-20_vesalius_program_spec.md §6",
         "n_spike_cells": sum(r["spike"] for r in rows),
         "spike_by_rung": {g: sum(r["spike"] for r in rows if r["rung"] == g)
                           for g in sorted({r["rung"] for r in rows})},
         "Q1_confirmation_SPIKE": q1(rows, CONFIRM, True, rng),
         "Q1_confirmation_LOW": q1(rows, CONFIRM, False, rng),
         "Q1_discovery_SPIKE": q1(rows, DISCOVERY, True, rng),
         "Q1_ladder_confirmation_SPIKE": {f"k{k}": q1(rows, CONFIRM, True, rng, k)
                                          for k in (8, 128)},
         "Q2_confirmation": q2(rows, CONFIRM),
         "Q2_discovery": q2(rows, DISCOVERY),
         "Q3_confirmation": q3(rows, CONFIRM),
         "Q3_discovery": q3(rows, DISCOVERY),
         "Q4_verification": q4(rows)}
    json.dump(m, open(a.out, "w"), indent=2)
    print(json.dumps({k: v for k, v in m.items() if k.startswith(("Q1_conf", "Q2_conf",
                                                                 "Q3_conf", "n_"))},
                     indent=2))


if __name__ == "__main__":
    main()
