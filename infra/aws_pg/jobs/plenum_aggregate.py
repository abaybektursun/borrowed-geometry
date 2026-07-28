"""PLENUM aggregation — banks → S → labels → the law → BH families → the MAP records registry.

Everything here is recomputed from banked PER-ITEM scores. No number is read from a job's log, a
prior report, or a summary (§0: verify from the artifact). The label rules are LACUNA's v2 objects
imported unchanged — this job does not own a decision rule, it applies frozen ones.

Outputs:
  metrics.json                 every gate, band, label, contrast and family, with CIs
  cells.json                   {map_cell_id: {verdict, scope, pointer}} for the renderer
  plenum_prediction_score.json the §11 row-3 deliverable

  python -m infra.aws_pg.jobs.plenum_aggregate --out <dir> --fc <fc_banks.json> \
      --census <census metrics.json> --predictions <plenum_predictions.json>
"""
from __future__ import annotations

import argparse
import json
import pathlib

FLOOR_UNIT = "matched_dw"       # the achievable-damage FLOOR (§2.1)
CEIL_UNIT = "pg1"               # PG1-in-shell CEILING (§2.1)
FACULTY_OF_TASK = {"vqav2": "vqa", "textvqa": "ocr", "refcoco": "grounding",
                   "coco_captions": "caption"}


def _load(p):
    p = str(p)
    if p.startswith("s3://"):
        import subprocess
        return json.loads(subprocess.run(["aws", "s3", "cp", p, "-"], check=True,
                                         capture_output=True, text=True).stdout)
    return json.loads(pathlib.Path(p).read_text())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--fc", nargs="+", required=True, help="one or more fc_banks.json")
    ap.add_argument("--census", default=None)
    ap.add_argument("--predictions", default=None)
    ap.add_argument("--half", default="confirmation",
                    choices=("discovery", "confirmation", "full"))
    ap.add_argument("--pointer", default="s3://pg-lineage-769063704696/results/plenum_fc")
    a = ap.parse_args()
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)

    import numpy as np
    from infra.pg import lacuna_core as LC
    from infra.pg import plenum_core as PC
    from infra.pg import plenum_map as PM

    banks, hashes, gold = {}, {}, {}
    for f in a.fc:
        b = _load(f)
        for k, v in b.items():
            if k == "item_hashes":
                # Shards are only poolable if they drew the SAME items in the SAME order. The
                # frozen sample + choice seed should guarantee it; asserting it means a shard that
                # silently drew a different sample (a changed --n, a dataset revision) cannot be
                # merged into one grid as though it were the same population.
                for task, hs in v.items():
                    if task in hashes:
                        assert hashes[task] == hs, (
                            f"{f}: shard item sample for {task!r} differs from an earlier shard "
                            f"(n={len(hs)} vs {len(hashes[task])}, first diff at "
                            f"{next((i for i, (x, y) in enumerate(zip(hashes[task], hs)) if x != y), 'len')}) "
                            f"— these shards are not poolable")
                    else:
                        hashes[task] = hs
            elif k == "gold_idx":
                for task, g in v.items():
                    if task in gold:
                        assert gold[task] == g, f"{f}: gold indices for {task!r} differ across shards"
                    else:
                        gold[task] = g
            else:
                assert k not in banks, f"duplicate bank key {k} across shards"
                banks[k] = v
    rep = {"object": "plenum_aggregate_v1", "half": a.half, "n_banks": len(banks),
           "readout": "forced_choice (PRIMARY, §2.1)"}
    cells_out, records = [], {}

    # ---- discovery / confirmation split on the FULL content hashes (§2.1, REUSED) -----------
    masks = {}
    for task, h in hashes.items():
        disc, conf = LC.parity_split(h)
        masks[task] = np.asarray(LC.mask_of(a.half, disc, conf), dtype=bool)
        rep.setdefault("split", {})[task] = {"n_total": len(h), "n_discovery": int(sum(disc)),
                                             "n_confirmation": int(sum(conf)),
                                             "n_used": int(masks[task].sum())}

    def items(unit, task, cond):
        k = f"{unit}|{task}|{cond}"
        if k not in banks:
            return None
        v = np.asarray(banks[k]["per_item"], dtype=float)
        m = masks[task]
        assert v.size == m.size, f"{k}: {v.size} items vs {m.size} hashes"
        return v[m]

    # ---- per-cell S, labels, Δ_perception ---------------------------------------------------
    tasks = sorted({k.split("|")[1] for k in banks})
    units = sorted({k.split("|")[0] for k in banks})
    bands, power = {}, {}
    for task in tasks:
        fl, ce = items(FLOOR_UNIT, task, "real"), items(CEIL_UNIT, task, "real")
        if fl is None or ce is None:
            rep.setdefault("missing_band", []).append(task)
            continue
        power[task] = LC.power_gate(fl, ce)
        bands[task] = LC.theta_null(fl, ce)
    rep["N1_power_gate"] = power
    rep["null_bands"] = bands

    for unit in units:
        for task in tasks:
            if task not in bands:
                continue
            real, gray = items(unit, task, "real"), items(unit, task, "gray")
            if real is None:
                continue
            fl, ce = items(FLOOR_UNIT, task, "real"), items(CEIL_UNIT, task, "real")
            s_ci = LC.boot_S_paired(real, fl, ce)
            dperc = LC.delta_perception(real, gray) if gray is not None else None
            lab = LC.label_row(s_ci, bands[task]["theta_null"], dperc)
            draws = LC.boot_S_draws(real, fl, ce)
            lab["p_above_band"] = LC.p_above_band(draws, bands[task]["theta_null"])
            lab.update({"unit": unit, "task": task, "faculty": FACULTY_OF_TASK[task],
                        "acc_real": float(real.mean()), "n": int(real.size),
                        "band_saturated": bands[task]["saturated"],
                        "power_passes": power[task]["passes"]})
            cells_out.append(lab)
            cell_id = PM.cell_id(unit, f"behavior/{FACULTY_OF_TASK[task]}/forced_choice")
            if bands[task]["saturated"] or not power[task]["passes"]:
                records[cell_id] = {"state": "VOID", "scope": f"{a.half} half, forced choice",
                                    "gate": ("null_band_saturated" if bands[task]["saturated"]
                                             else "N1_power_gate"),
                                    "pointer": a.pointer}
            else:
                # A CEILING or FLOOR row scores S = 1 or 0 BY CONSTRUCTION — it defines the band it
                # is scored against. Its raw accuracy is a real measurement, but its LABEL is not an
                # independent finding, and the map must say so or a reader will count the band as
                # evidence for itself.
                band_role = ("defines the CEILING" if unit == CEIL_UNIT else
                             "defines the FLOOR" if unit == FLOOR_UNIT else None)
                scope = f"{a.half} half, forced choice, n={lab['n']}"
                records[cell_id] = {
                    "verdict": lab["label"] + (" (band row)" if band_role else ""),
                    "scope": scope + (f" — {band_role}; S is definitional, not a finding"
                                      if band_role else ""),
                    "pointer": a.pointer}
    rep["cells"] = cells_out

    # ---- the MDE (§3.1): the 2×2 cross-survival pattern, classified mechanically -------------
    MDE_UNITS = ("ft-vqav2", "ft-refcoco-seg")
    MDE_FACS = ("vqa", "grounding")
    grid = {(c["unit"], c["faculty"]): c["S"] for c in cells_out
            if c["unit"] in MDE_UNITS and c["faculty"] in MDE_FACS}
    if len(grid) == 4:
        rep["MDE"] = PC.mde_pattern(grid)
        rep["MDE"]["grid_S"] = {f"{u}|{f}": v for (u, f), v in sorted(grid.items())}
        rep["MDE"]["labels"] = {f"{c['unit']}|{c['faculty']}": c["label"] for c in cells_out
                                if c["unit"] in MDE_UNITS and c["faculty"] in MDE_FACS}
        rep["MDE"]["registered_prediction"] = "anti_diagonal (H_recipe) — journalled pre-unblind"
        rep["MDE"]["prediction_hit"] = bool(rep["MDE"]["pattern"] == "anti_diagonal")
    elif grid:
        rep["MDE"] = {"incomplete": True, "n_cells": len(grid),
                      "note": "the 2×2 is not complete; no pattern is claimed"}

    # ---- the law (§2.1, §6): ΔLOO over the 26 hop-children only -----------------------------
    if a.census and a.predictions:
        cen = _load(a.census)
        sealed = _load(a.predictions)
        dw = {c["unit"]: c["dw_norm_lm"] for c in cen["cells"]}
        sim = sealed["similarity"]
        ub = PM.unit_by_id()
        S_by = {}
        for c in cells_out:
            S_by.setdefault(c["unit"], {})[c["faculty"]] = c["S"]
        fit_ids = [u["id"] for u in PM.units() if u["role"] == "fit"]
        rows, excluded = [], []
        for uid in fit_ids:
            if uid not in S_by or uid not in dw or uid not in sim:
                excluded.append({"unit": uid, "why": "no measured grid row / no census / no sim"})
                continue
            rows.append({"unit": uid, "dw_norm": dw[uid],
                         "recipe_faculties": set(ub[uid]["recipe_faculties"]),
                         "similarity": sim[uid], "S": S_by[uid]})
        facs = [f for f in PM.LAW_FACULTIES if any(f in r["S"] for r in rows)]
        mem, dwv, simv, y, grp, info = PC.predictor_matrix(rows, facs)
        law = {"n_units_fit": len(rows), "faculties": facs, "excluded": excluded, **info}
        if len(rows) >= 4 and y.size > 0:
            base_other = np.column_stack([dwv, simv])
            law["delta_loo_membership"] = PC.delta_loo_grouped(base_other, mem, y, grp)
            law["delta_loo_membership_ci"] = PC.boot_delta_loo(base_other, mem, y, grp)
            law["delta_loo_dw"] = PC.delta_loo_grouped(np.column_stack([mem, simv]), dwv, y, grp)
            law["delta_loo_similarity"] = PC.delta_loo_grouped(np.column_stack([mem, dwv]), simv,
                                                               y, grp)
            d, ci = law["delta_loo_membership"], law["delta_loo_membership_ci"]
            law["H_recipe_supported"] = bool(d["delta"] > 0 and ci["lo95"] > 0)
            law["note"] = ("§6: H_recipe is supported iff ΔLOO(membership | ‖ΔW‖, similarity) > 0 "
                           "with a bootstrap CI excluding 0 AND the MDE anti-diagonal holds "
                           "(the MDE is adjudicated in its own job).")
        rep["law"] = law

        # ---- prediction scoring (§11 row 3) --------------------------------------------
        obs = {f"{c['unit']}|{c['faculty']}": c["label"] for c in cells_out}
        for h in ("H_recipe", "H_fragility", "H_similarity", "PROGRAM"):
            pred = {k: v[h] for k, v in sealed["predictions"].items() if v.get(h)}
            rep.setdefault("prediction_score", {})[h] = PC.score_predictions(pred, obs)
        (out / "plenum_prediction_score.json").write_text(
            json.dumps(rep["prediction_score"], indent=2, default=str))

    # ---- BH family A (§7) --------------------------------------------------------------
    famA = {}
    if "law" in rep and "delta_loo_membership" in rep.get("law", {}):
        famA["law_membership"] = rep["law"]["delta_loo_membership"]["p_perm"]
        famA["law_dw"] = rep["law"]["delta_loo_dw"]["p_perm"]
        famA["law_similarity"] = rep["law"]["delta_loo_similarity"]["p_perm"]
    rep["BH_family_A"] = LC.bh_reject(famA, q=0.05) if famA else {"m": 0, "note": "no A tests yet"}

    (out / "metrics.json").write_text(json.dumps(rep, indent=2, default=str))
    (out / "cells.json").write_text(json.dumps(records, indent=2))
    print(f"PLENUM_AGGREGATE_OK cells={len(cells_out)} map_records={len(records)}", flush=True)
    if "law" in rep and "H_recipe_supported" in rep["law"]:
        print(f"  law: ΔLOO(membership)={rep['law']['delta_loo_membership']['delta']:.4f} "
              f"p={rep['law']['delta_loo_membership']['p_perm']:.4f} "
              f"supported={rep['law']['H_recipe_supported']}", flush=True)


if __name__ == "__main__":
    main()
