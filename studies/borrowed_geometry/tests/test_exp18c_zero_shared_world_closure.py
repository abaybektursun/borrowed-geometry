"""Gate-2 CPU unit tests for Pillar 3 (Exp 18C: Zero-Shared-World 5-Way-Bypass Isometry Closure)."""
from __future__ import annotations

import json
from pathlib import Path

from studies.borrowed_geometry.experiments.exp18c_zero_shared_world_closure import (
    find_topological_split_balanced,
    main as exp18c_main,
)


def test_find_topological_split_balanced_enforces_constraints() -> None:
    # Feynman hard split == 1
    sp_f = find_topological_split_balanced("feynman_v2", None, [0, 1, 2, 3])
    assert sp_f["split_local"] == 1

    # 8-layer model where induction lives in layers 4..7 -> cut must keep half1>=2, half2>=3, ind_h1<=0.35
    probe = {
        "per_layer": [
            {"max_prev_score": 0.1, "max_ind_score": 0.01},
            {"max_prev_score": 0.8, "max_ind_score": 0.02},
            {"max_prev_score": 0.7, "max_ind_score": 0.05},
            {"max_prev_score": 0.2, "max_ind_score": 0.10},
            {"max_prev_score": 0.1, "max_ind_score": 0.85},
            {"max_prev_score": 0.1, "max_ind_score": 0.90},
            {"max_prev_score": 0.05, "max_ind_score": 0.70},
            {"max_prev_score": 0.05, "max_ind_score": 0.30},
        ]
    }
    sp = find_topological_split_balanced("qwen25_7b", probe, list(range(10, 18)))
    assert 2 <= sp["split_local"] <= 5
    assert sp["ind_h1_frac"] <= 0.35
    assert sp["method"] == "balanced_topological"


def test_exp18c_dry_end_to_end(tmp_path: Path) -> None:
    rc = exp18c_main(
        [
            "--out-dir", str(tmp_path),
            "--nodes", "feynman_v2,proteins_1000M,progen2_large",
            "--null-donors", "rowshuffle_feynman_v2",
            "--tasks", "c1a",
            "--seeds", "42",
            "--device", "cpu",
            "--dry",
        ]
    )
    assert rc == 0
    s = json.loads((tmp_path / "summary.json").read_text())
    assert s["experiment"] == "exp18c_zero_shared_world_closure"
    assert s["verdict"] in ("PASS", "PARTIAL", "KILL", "FAIL_NULL_FP")
    assert s["null_total_evals"] == 3
    assert len(s["pairs"]) == 6
    for pk, pdata in s["pairs"].items():
        assert "byp2_sup_mean" in pdata
        assert "min_all5_bypass_mean" in pdata
        assert "null_r2_ceiling" in pdata
