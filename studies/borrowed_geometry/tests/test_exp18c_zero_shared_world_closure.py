"""Gate-2 CPU unit tests for Pillar 3 (Exp 18C v2: Zero-Shared-World 6-Way-Bypass O(d) & O(r) Closure)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from studies.borrowed_geometry.experiments.exp18c_zero_shared_world_closure import (
    find_topological_split_balanced,
    main as exp18c_main,
)


def test_find_topological_split_balanced_parses_heads_schema() -> None:
    sp_f = find_topological_split_balanced("feynman_v2", None, [0, 1, 2, 3])
    assert sp_f["split_local"] == 1

    # Exact probe_heads_with_entropy ["heads"] schema: PrevToken in L11..13, Induction in L14..17 -> cut at split=4!
    heads = []
    for gL in range(10, 18):
        prev_s = 0.85 if gL in (12, 13) else 0.05
        ind_s = 0.90 if gL in (14, 15, 16) else 0.02
        heads.append({"layer": gL, "head": 0, "prev_token": prev_s, "induction": ind_s})
    sp = find_topological_split_balanced("qwen25_7b", {"heads": heads}, list(range(10, 18)))
    assert sp["split_local"] == 4, f"Expected exact Prev|Ind cut at 4, got {sp}"
    assert sp["ind_h1_frac"] <= 0.35
    assert sp["prev_h1_frac"] >= 0.70
    assert sp["method"] == "balanced_topological"

    # Flat/zero probe must NOT silently cut at split=2 on 12-layer model!
    flat_heads = [{"layer": gL, "head": 0, "prev_token": 0.0, "induction": 0.0} for gL in range(12)]
    sp_flat = find_topological_split_balanced("english_1000M", {"heads": flat_heads}, list(range(12)))
    assert sp_flat["split_local"] == 6
    assert sp_flat["method"] == "flat_probe_midpoint"


def test_exp18c_v2_dry_end_to_end(tmp_path: Path) -> None:
    rc = exp18c_main(
        [
            "--out-dir", str(tmp_path),
            "--nodes", "feynman_v2,proteins_1000M,progen2_large",
            "--null-donors", "rowshuffle_feynman_v2",
            "--tasks", "c1a,c2",
            "--seeds", "42",
            "--order", "core_first",
            "--device", "cpu",
            "--dry",
        ]
    )
    assert rc == 0
    s = json.loads((tmp_path / "summary.json").read_text())
    assert s["experiment"] == "exp18c_v2_zero_shared_world_closure"
    assert s["verdict"] in ("PASS_OD", "PASS_OR", "PARTIAL", "KILL")
    assert s["null_total_evals"] == 6
    assert len(s["pairs"]) == 12
    assert "c1a" in s["lag1_by_task"] and "c2" in s["lag1_by_task"]
    # Verify per-item O(r), 6-way bypass, and cross-task transfer keys!
    sample_item = json.loads((tmp_path / "items" / "feynman_v2__to__progen2_large__c1a__s42.json").read_text())
    assert "subspace_O_r" in sample_item and "O_r8" in sample_item["subspace_O_r"]
    assert "min_all6_bypass" in sample_item["procrustes"]
    assert sample_item["cross_task_transfer"] is not None
    assert "O_d_fixedR_recal_r2" in sample_item["cross_task_transfer"]
