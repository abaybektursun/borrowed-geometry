"""Fast CPU smoke tests for Experiment 7 master runner & Plate X trajectory serializer."""
from __future__ import annotations

import json
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import pytest

from studies.borrowed_geometry.experiments.exp7_borrowed_physics import (
    parse_args,
    run_exp7,
    serialize_plate_x_arm_trajectories,
    serialize_plate_x_lorenz_trajectories,
)

PLATE_X_CIRCUITS = (
    "intact",
    "keep_eng",
    "ko_2",
    "stitch",
    "zero_bp",
    "row_shuffle",
    "online_rls",
)


def test_cli_parsing_defaults_and_flags() -> None:
    args_default = parse_args([])
    assert args_default.out_dir == "studies/borrowed_geometry/results/exp7_full"
    assert args_default.phase == "all"
    assert args_default.resume is False
    assert args_default.device == "cuda"

    for phase in ("7a_referee", "7b_physics_scale", "7c_autopsy_demos", "all"):
        args = parse_args(["--out-dir", "/tmp/x", "--phase", phase, "--resume", "--device", "cpu"])
        assert args.out_dir == "/tmp/x"
        assert args.phase == phase
        assert args.resume is True
        assert args.device == "cpu"

    with pytest.raises(SystemExit):
        parse_args(["--phase", "invalid_phase"])


def test_plate_x_serializers_schema_and_size_under_40kb() -> None:
    rng = np.random.default_rng(0)
    T = 96
    q_true = rng.uniform(-1.5, 1.5, size=(T, 2))
    ee_true = rng.uniform(-1.6, 1.6, size=(T, 2))
    arm_circuits = {
        name: {
            "q_actual": q_true + rng.normal(0.0, 0.05, size=(T, 2)),
            "ee_actual": ee_true + rng.normal(0.0, 0.05, size=(T, 2)),
            "ee_err": np.abs(rng.normal(0.05, 0.02, size=(T,))),
            "rmse_pre": 0.0212,
            "rmse_post": 0.0487,
            "torque_mse_post": 0.3125,
        }
        for name in PLATE_X_CIRCUITS
    }
    arm_payload = serialize_plate_x_arm_trajectories(arm_circuits, q_true, ee_true, t_shift=48)
    assert arm_payload["schema_version"] == "exp7_demo_v1"
    assert arm_payload["T"] == 96
    assert arm_payload["t_shift"] == 48
    assert len(arm_payload["q_true"]) == 2 * T
    assert set(arm_payload["circuits"].keys()) == set(PLATE_X_CIRCUITS)
    for name in PLATE_X_CIRCUITS:
        c = arm_payload["circuits"][name]
        assert len(c["q"]) == 2 * T
        assert len(c["err"]) == T
        # Verify 3-decimal rounding
        assert all(round(v, 3) == v for v in c["q"][:10])

    xz_true = rng.uniform(-20.0, 45.0, size=(T, 2))
    lor_circuits = {
        name: {
            "xz_pred": xz_true + rng.normal(0.0, 0.2, size=(T, 2)),
            "err": np.abs(rng.normal(0.1, 0.05, size=(T,))),
            "vpt_lyapunov": 2.345,
            "diverged": False,
        }
        for name in PLATE_X_CIRCUITS
    }
    lor_payload = serialize_plate_x_lorenz_trajectories(lor_circuits, xz_true, dt_frame=0.05)
    assert lor_payload["schema_version"] == "exp7_demo_v1"
    assert lor_payload["T"] == 96
    assert len(lor_payload["xz_true"]) == 2 * T
    assert set(lor_payload["circuits"].keys()) == set(PLATE_X_CIRCUITS)

    arm_bytes = len(json.dumps(arm_payload, separators=(",", ":")).encode("utf-8"))
    lor_bytes = len(json.dumps(lor_payload, separators=(",", ":")).encode("utf-8"))
    assert arm_bytes < 40_000, f"arm_bytes={arm_bytes}"
    assert lor_bytes < 40_000, f"lor_bytes={lor_bytes}"
    assert (arm_bytes + lor_bytes) < 40_000, f"combined_bytes={arm_bytes + lor_bytes}"


def test_exp7_runner_cpu_dryrun_all_phases_and_resume(tmp_path: Path) -> None:
    out_dir = tmp_path / "exp7_out"
    ckpt_dir = tmp_path / "exp7_ckpts"
    args = parse_args(
        [
            "--out-dir",
            str(out_dir),
            "--ckpt-dir",
            str(ckpt_dir),
            "--phase",
            "all",
            "--device",
            "cpu",
            "--dryrun-synthetic",
        ]
    )
    summary = run_exp7(args)
    assert set(summary["results"].keys()) == {"7a_referee", "7b_physics_scale", "7c_autopsy_demos"}

    expected_files = [
        out_dir / "referee" / "protgpt2_control.json",
        out_dir / "referee" / "mamba_qwen_stitch.json",
        out_dir / "baselines" / "physics_baselines.json",
        out_dir / "physics" / "scale_qwen_0p5b.json",
        out_dir / "physics" / "scale_qwen_7b.json",
        out_dir / "autopsy" / "autopsy_qwen_7b_p1_id.json",
        out_dir / "autopsy" / "autopsy_qwen_7b_p2.json",
        out_dir / "stitch" / "physics_stitch.json",
        out_dir / "demos" / "arm_trajectories.json",
        out_dir / "demos" / "lorenz_trajectories.json",
        out_dir / "summary.json",
    ]
    for p in expected_files:
        assert p.is_file(), f"Missing expected output: {p}"
        data = json.loads(p.read_text(encoding="utf-8"))
        assert isinstance(data, dict) and len(data) > 0

    # Verify key schema contents
    mamba_st = json.loads((out_dir / "referee" / "mamba_qwen_stitch.json").read_text(encoding="utf-8"))
    assert set(mamba_st["tasks"].keys()) == {"c1a", "c2", "l4b"}
    assert "mamba_random_init" in mamba_st["tasks"]["c1a"]["adapters"]
    assert "row_shuffle_stitch_at_best_cut" in mamba_st["tasks"]["c1a"]

    q7b = json.loads((out_dir / "physics" / "scale_qwen_7b.json").read_text(encoding="utf-8"))
    assert "zero_backprop_ridge_joint" in q7b
    assert "zero_backprop_ridge_c1a_only" in q7b
    assert "zero_backprop_ridge_row_shuffle" in q7b
    assert "task_specific_linear" in q7b
    assert set(q7b["zero_backprop_ridge_joint"].keys()) == {"p1_id", "p2", "p3"}

    arm_p = out_dir / "demos" / "arm_trajectories.json"
    lor_p = out_dir / "demos" / "lorenz_trajectories.json"
    assert arm_p.stat().st_size + lor_p.stat().st_size < 40_000
    arm_data = json.loads(arm_p.read_text(encoding="utf-8"))
    lor_data = json.loads(lor_p.read_text(encoding="utf-8"))
    assert arm_data["schema_version"] == "exp7_demo_v1"
    assert lor_data["schema_version"] == "exp7_demo_v1"
    assert set(arm_data["circuits"].keys()) == set(PLATE_X_CIRCUITS)
    assert set(lor_data["circuits"].keys()) == set(PLATE_X_CIRCUITS)

    # Verify --resume skips existing files cleanly
    args_resume = parse_args(
        [
            "--out-dir",
            str(out_dir),
            "--ckpt-dir",
            str(ckpt_dir),
            "--phase",
            "7a_referee",
            "--device",
            "cpu",
            "--dryrun-synthetic",
            "--resume",
        ]
    )
    res_resume = run_exp7(args_resume)
    assert "7a_referee" in res_resume["results"]
