"""Fast CPU synthetic dry-run smoke tests for Exp 10A master runner."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import pytest

from studies.borrowed_geometry.experiments.exp10a_algorithmic_crystal import (
    STITCH_CONDITIONS,
    STITCH_TASKS,
    TOMOGRAPHY_CONDITIONS,
    TOMOGRAPHY_TASKS,
    TRANSFER_CONDITIONS,
    VALID_TASKS,
    parse_args,
)


def test_cli_parsing_defaults_and_flags() -> None:
    args_default = parse_args([])
    assert args_default.model_id == "Qwen/Qwen3-30B-A3B"
    assert args_default.start_layer == 16
    assert args_default.end_layer == 24
    assert args_default.keep_frac == pytest.approx(0.03)
    assert args_default.out_dir == "studies/borrowed_geometry/results/exp10a"
    assert args_default.device == "cuda"
    assert args_default.dtype == "bfloat16"
    assert args_default.phases == "gate0,carve,transfer,stitch,tomography"
    assert args_default.tasks == "p2,l4b,c1a"
    assert args_default.resume is False
    assert args_default.dry is False
    assert args_default.calib_tokens == 65536

    args_custom = parse_args([
        "--model-id", "Qwen/Qwen3-30B-A3B",
        "--start-layer", "12",
        "--end-layer", "20",
        "--keep-frac", "0.05",
        "--out-dir", "/tmp/exp10a_test",
        "--device", "cpu",
        "--dtype", "float32",
        "--phases", "gate0,carve",
        "--tasks", "p2,c1a",
        "--resume",
        "--dry",
        "--calib-tokens", "1024",
    ])
    assert args_custom.start_layer == 12
    assert args_custom.end_layer == 20
    assert args_custom.keep_frac == pytest.approx(0.05)
    assert args_custom.out_dir == "/tmp/exp10a_test"
    assert args_custom.device == "cpu"
    assert args_custom.dtype == "float32"
    assert args_custom.phases == "gate0,carve"
    assert args_custom.tasks == "p2,c1a"
    assert args_custom.resume is True
    assert args_custom.dry is True
    assert args_custom.calib_tokens == 1024


def test_exp10a_runner_cpu_dry_and_resume(tmp_path: Path) -> None:
    out_dir = tmp_path / "exp10a_dry"
    script_path = (
        Path(_REPO_ROOT)
        / "studies"
        / "borrowed_geometry"
        / "experiments"
        / "exp10a_algorithmic_crystal.py"
    )

    t0 = time.time()
    proc = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--dry",
            "--device",
            "cpu",
            "--out-dir",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    elapsed = time.time() - t0
    assert proc.returncode == 0, f"Dry run failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert elapsed < 30.0, f"CPU dry run took too long: {elapsed:.2f}s"

    # 1. Phase 0: gate0_kill_test.json
    gate0_path = out_dir / "gate0_kill_test.json"
    assert gate0_path.is_file()
    gate0 = json.loads(gate0_path.read_text(encoding="utf-8"))
    assert set(gate0["verdicts"].keys()) == {"p2", "l4b"}
    for tk in ("p2", "l4b"):
        assert "intact_max_len_mse" in gate0["verdicts"][tk]
        assert "attn_only_max_len_mse" in gate0["verdicts"][tk]
        assert "degradation_ratio" in gate0["verdicts"][tk]

    # 2. Phase 1: carve/carving_audit.json + ckpts/carving_artifacts.pt
    carve_path = out_dir / "carve" / "carving_audit.json"
    artifacts_path = out_dir / "ckpts" / "carving_artifacts.pt"
    assert carve_path.is_file()
    assert artifacts_path.is_file()
    carve = json.loads(carve_path.read_text(encoding="utf-8"))
    assert "global_jaccard" in carve
    assert carve["global_jaccard"]["core_vs_complement"] == pytest.approx(0.0)
    assert len(carve["layers"]) == 2
    for layer_rec in carve["layers"].values():
        assert "rel_raw" in layer_rec["core_chol"]
        assert "rel_chol" in layer_rec["core_chol"]
        assert "best_lambda" in layer_rec["core_chol"]
        assert "expert_survival" in layer_rec
        assert "counts_per_expert" in layer_rec["expert_survival"]["core"]

    # 3. Phase 2: transfer/transfer_{cond}_{task}.json + ckpts/adapter_{cond}_{task}.pt
    for cond in TRANSFER_CONDITIONS:
        for tk in VALID_TASKS:
            t_path = out_dir / "transfer" / f"transfer_{cond}_{tk}.json"
            c_path = out_dir / "ckpts" / f"adapter_{cond}_{tk}.pt"
            assert t_path.is_file(), f"Missing {t_path}"
            assert c_path.is_file(), f"Missing {c_path}"
            rec = json.loads(t_path.read_text(encoding="utf-8"))
            assert rec["condition"] == cond
            assert rec["task"] == tk
            assert len(rec["final_eval"]) > 0

    # 4. Phase 3: stitch/crystal_to_qwen7b.json
    stitch_path = out_dir / "stitch" / "crystal_to_qwen7b.json"
    assert stitch_path.is_file()
    stitch = json.loads(stitch_path.read_text(encoding="utf-8"))
    assert set(stitch["results"].keys()) == set(STITCH_CONDITIONS)
    for cond in STITCH_CONDITIONS:
        assert set(stitch["results"][cond].keys()) == set(STITCH_TASKS)
        for tk in STITCH_TASKS:
            entry = stitch["results"][cond][tk]
            for direction in ("a_to_b", "b_to_a"):
                assert "normalized_skill" in entry[direction]
                ctrls = entry[direction]["controls"]
                assert set(ctrls.keys()) == {
                    "bypass_first_half",
                    "bypass_second_half",
                    "episode_shuffled",
                }

    # 5. Phase 4: tomography/crystal_tomography.json
    tomo_path = out_dir / "tomography" / "crystal_tomography.json"
    assert tomo_path.is_file()
    tomo = json.loads(tomo_path.read_text(encoding="utf-8"))
    assert set(tomo["results"].keys()) == set(TOMOGRAPHY_CONDITIONS)
    for cond in TOMOGRAPHY_CONDITIONS:
        assert set(tomo["results"][cond].keys()) == set(TOMOGRAPHY_TASKS)
        for tk in TOMOGRAPHY_TASKS:
            for direction in ("moe_to_qwen7b", "qwen7b_to_moe"):
                d_rec = tomo["results"][cond][tk][direction]
                assert "erank" in d_rec["svd_stitch_curve"]
                assert "r_95" in d_rec["svd_stitch_curve"]
                assert "subspaces" in d_rec["sufficient_stats_tomography"]
                assert "summary" in d_rec["sufficient_stats_tomography"]
                sub_targets = d_rec["sufficient_stats_tomography"]["subspaces"]["top_r_stitched"]
                assert "lag1_pair" in sub_targets
                assert "gram_vech" in sub_targets
                assert "hebbian" in sub_targets

    # Record mtimes and snapshots before --resume
    snapshot_files = [gate0_path, carve_path, stitch_path, tomo_path]
    before_bytes = {p: p.read_bytes() for p in snapshot_files}
    before_mtimes = {p: p.stat().st_mtime_ns for p in snapshot_files}

    # 6. Re-run with --resume and verify idempotency (files untouched & clean exit)
    proc_resume = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--dry",
            "--device",
            "cpu",
            "--out-dir",
            str(out_dir),
            "--resume",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_resume.returncode == 0, (
        f"Resume run failed:\nSTDOUT:\n{proc_resume.stdout}\nSTDERR:\n{proc_resume.stderr}"
    )
    for p in snapshot_files:
        assert p.read_bytes() == before_bytes[p], f"{p.name} was modified on --resume"
        assert p.stat().st_mtime_ns == before_mtimes[p], f"{p.name} was rewritten on --resume"
