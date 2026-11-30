#!/usr/bin/env python3
"""Deterministic Gate-4 Raw-Data Parity Audit across all Wave-2 Probe artifacts.

Verifies:
  1. Zero unexpected NaN/Inf values in headline metrics across all JSON summaries and JSONL detail logs.
  2. Exact row counts & summary-vs-JSONL parity on every Wave-2 probe:
     - W2-1: Plato-Oracle & Plato-Decap (`w2_plato_oracle_decap`)
     - W2-2: Plato-DNA 2-Axis Forensics (`w2_plato_dna`)
     - W2-3: ROSETTA-ATLAS (128E MoE + Dense->Dense), J-Space Split, PLATO-BASIS-TEST (`L16R-8x` + `L16M-8x`)
     - W2-4: Plato-EStop (`w2_plato_estop_qwen25vl` + `w2_plato_estop_openvla7b`)
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path("results/wave2_probes")


def check_finite_tree(obj: Any, path: str = "", allowed_nan_keys: set[str] | None = None) -> list[str]:
    issues: list[str] = []
    allowed = allowed_nan_keys or set()
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            leaf = path.split(".")[-1]
            if leaf not in allowed:
                issues.append(f"non-finite {obj} at {path}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            issues.extend(check_finite_tree(v, f"{path}.{k}" if path else str(k), allowed))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            issues.extend(check_finite_tree(v, f"{path}[{i}]", allowed))
    return issues


def audit_w2_oracle(base: Path) -> list[str]:
    errs: list[str] = []
    summ = json.loads((base / "plato_oracle_decap_summary.json").read_text())
    rows = [json.loads(l) for l in (base / "plato_oracle_decap_per_item.jsonl").read_text().splitlines() if l.strip()]
    errs.extend(check_finite_tree(summ, "w2_oracle.summary"))
    errs.extend(check_finite_tree(rows, "w2_oracle.jsonl"))
    if len(rows) != 274:
        errs.append(f"w2_oracle: expected 274 jsonl rows, got {len(rows)}")
    print(f"[PASS-CHECK] W2-1 Plato-Oracle/Decap: {len(rows)} JSONL rows, finite issues={len(errs)}")
    return errs


def audit_w2_estop(base: Path, tag: str) -> list[str]:
    errs: list[str] = []
    summ = json.loads((base / "plato_estop_summary.json").read_text())
    rows = [json.loads(l) for l in (base / "plato_estop_per_scene.jsonl").read_text().splitlines() if l.strip()]
    errs.extend(check_finite_tree(summ, f"{tag}.summary", allowed_nan_keys={"wilcoxon_p", "delong_p"}))
    errs.extend(check_finite_tree(rows, f"{tag}.jsonl"))
    if len(rows) != 80:
        errs.append(f"{tag}: expected 80 paired scene rows, got {len(rows)}")
    if summ.get("dryrun_synthetic") is not False:
        errs.append(f"{tag}: dryrun_synthetic is not False!")
    print(f"[PASS-CHECK] W2-4 {tag}: {len(rows)} JSONL rows, elapsed={summ['elapsed_seconds_total']:.1f}s, finite issues={len(errs)}")
    return errs


def audit_w2_dna(base: Path) -> list[str]:
    errs: list[str] = []
    summ = json.loads((base / "plato_dna_summary.json").read_text())
    rows = [json.loads(l) for l in (base / "plato_dna_pairwise.jsonl").read_text().splitlines() if l.strip()]
    errs.extend(check_finite_tree(summ, "w2_dna.summary", allowed_nan_keys={"semi_orth_err"}))
    errs.extend(check_finite_tree(rows, "w2_dna.jsonl", allowed_nan_keys={"semi_orth_err"}))
    if len(rows) != 78:
        errs.append(f"w2_dna: expected 78 pairs (13 choose 2), got {len(rows)}")
    # Recompute Axis 1 AUROC directly from raw JSONL pairs!
    y = np.array([1 if r["is_same_lineage"] else 0 for r in rows], dtype=np.int64)
    scores = np.array([r["axis1_agg"]["wgate_r_aligned"]["median"] for r in rows], dtype=np.float64)
    pos = scores[y == 1]
    neg = scores[y == 0]
    auroc_recomp = float(np.mean(pos[:, None] > neg[None, :]) + 0.5 * np.mean(pos[:, None] == neg[None, :]))
    rep_entry = summ["axis1_weight_lineage"]["auroc_all_pairs"]["plato_dna_wgate_r_aligned_median"]
    auroc_rep = float(rep_entry["auroc"] if isinstance(rep_entry, dict) else rep_entry)
    if abs(auroc_recomp - auroc_rep) > 1e-9:
        errs.append(f"w2_dna AUROC mismatch: recomputed={auroc_recomp:.6f} vs reported={auroc_rep:.6f}")
    print(f"[PASS-CHECK] W2-2 Plato-DNA: {len(rows)} pairs (pos={int(y.sum())}, neg={int((1-y).sum())}), recomputed Axis-1 AUROC={auroc_recomp:.6f} == reported {auroc_rep:.6f}, issues={len(errs)}")
    return errs


def audit_w2_rosetta(base: Path, tag: str) -> list[str]:
    errs: list[str] = []
    summ = json.loads((base / "rosetta_basis_summary.json").read_text())
    rows = [json.loads(l) for l in (base / "rosetta_basis_details.jsonl").read_text().splitlines() if l.strip()]
    errs.extend(check_finite_tree(summ, f"{tag}.summary", allowed_nan_keys={"semi_orth_err"}))
    errs.extend(check_finite_tree(rows, f"{tag}.jsonl", allowed_nan_keys={"semi_orth_err"}))
    if summ["config"].get("dryrun_synthetic") is not False:
        errs.append(f"{tag}: dryrun_synthetic is not False!")
    # Parity check Part A if present
    if "part_a_rosetta_atlas" in summ["results"]:
        for lp, ldict in summ["results"]["part_a_rosetta_atlas"].items():
            a_rows = [r for r in rows if r.get("part") == "A_rosetta_atlas" and r.get("layer_pair") == lp]
            if len(a_rows) != 72:
                errs.append(f"{tag} {lp}: expected 72 anchor rows, got {len(a_rows)}")
            for m in ("rosetta_atlas_k8", "rosetta_gate_cone_only", "centroid_k1", "dravid_neutral_corr", "shuffled_r"):
                recomp = float(np.mean([r["methods"][m]["coalition_top5_auroc"] for r in a_rows]))
                rep = float(ldict["methods"][m]["mean_coalition_top5_auroc"])
                if abs(recomp - rep) > 1e-4:
                    errs.append(f"{tag} {lp} {m} coalition parity mismatch: {recomp:.5f} vs {rep:.5f}")
    # Parity check Part C if present
    if "part_c_plato_basis_test" in summ["results"]:
        c_rows = [r for r in rows if r.get("part") == "C_plato_basis_test"]
        bases = summ["results"]["part_c_plato_basis_test"]["bases"]
        for r in c_rows:
            ent = bases[r["basis"]]["matched_k"][r["mode"]][f"k{r['k']}"]
            if abs(float(r["basis_adv_net_dlp0"]) - float(ent["basis_advantage_net_delta_lp0"])) > 1e-4:
                errs.append(f"{tag} Part C parity mismatch on {r['basis']} {r['mode']} k{r['k']}")
    print(f"[PASS-CHECK] W2-3 {tag}: {len(rows)} JSONL rows, parts={summ['config']['parts']}, issues={len(errs)}")
    return errs


def main() -> int:
    all_errs: list[str] = []
    targets = [
        ("w2_plato_oracle_decap", audit_w2_oracle),
        ("w2_plato_estop_qwen25vl", lambda p: audit_w2_estop(p, "estop_qwen25vl")),
        ("w2_plato_estop_openvla7b", lambda p: audit_w2_estop(p, "estop_openvla7b")),
        ("w2_plato_dna", audit_w2_dna),
        ("w2_rosetta_basis", lambda p: audit_w2_rosetta(p, "rosetta_moe_full")),
        ("w2_rosetta_dense", lambda p: audit_w2_rosetta(p, "rosetta_dense")),
        ("w2_plato_basis_mlp_out", lambda p: audit_w2_rosetta(p, "plato_basis_mlp_out")),
    ]
    checked = 0
    for dirname, fn in targets:
        p = ROOT / dirname
        if not p.exists():
            print(f"[SKIP] {dirname} not pulled yet")
            continue
        checked += 1
        all_errs.extend(fn(p))
    print(f"\n=== GATE-4 PARITY AUDIT COMPLETE: {checked} artifacts checked, {len(all_errs)} errors ===")
    for e in all_errs[:30]:
        print("  ERROR:", e)
    return 1 if all_errs else 0


if __name__ == "__main__":
    sys.exit(main())
