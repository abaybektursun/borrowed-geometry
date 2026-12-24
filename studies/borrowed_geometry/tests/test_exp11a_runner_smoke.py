"""Fast CPU synthetic dry-run smoke tests for Exp 11A master runner."""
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

from studies.borrowed_geometry.experiments.exp11a_attn_crystal import (
    OLMOE_8L_TASKS,
    OLMOE_16L_TASKS,
    OLMOE_CONDITIONS,
    PPL_ENTRIES,
    PROTGPT2_CONDITIONS,
    PROTGPT2_TASKS,
    QWEN7B_CONDITIONS,
    QWEN7B_TASKS,
    ROBOTICS_CONDITIONS,
    STITCH_PAIRS,
    STITCH_TASKS,
    VALID_PHASES,
    parse_args,
)


def test_cli_parsing_defaults_and_flags() -> None:
    args_default = parse_args([])
    assert args_default.out_dir == "studies/borrowed_geometry/results/exp11a"
    assert args_default.device == "cuda"
    assert args_default.dtype == "bfloat16"
    assert args_default.phases == ",".join(VALID_PHASES)
    assert args_default.resume is False
    assert args_default.dry is False
    assert args_default.max_minutes == pytest.approx(175.0)
    assert args_default.no_evict is False

    args_custom = parse_args([
        "--out-dir", "/tmp/exp11a_test",
        "--device", "cpu",
        "--dtype", "float32",
        "--phases", "dense_vs_moe,ppl",
        "--resume",
        "--dry",
        "--max-minutes", "90",
        "--no-evict",
    ])
    assert args_custom.out_dir == "/tmp/exp11a_test"
    assert args_custom.device == "cpu"
    assert args_custom.dtype == "float32"
    assert args_custom.phases == "dense_vs_moe,ppl"
    assert args_custom.resume is True
    assert args_custom.dry is True
    assert args_custom.max_minutes == pytest.approx(90.0)
    assert args_custom.no_evict is True


def test_exp11a_runner_cpu_dry_and_resume(tmp_path: Path) -> None:
    out_dir = tmp_path / "exp11a_dry"
    script_path = (
        Path(_REPO_ROOT)
        / "studies"
        / "borrowed_geometry"
        / "experiments"
        / "exp11a_attn_crystal.py"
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

    # 1. Phase 1 (dense_vs_moe): Qwen2.5-7B + ProtGPT2
    for cond in QWEN7B_CONDITIONS:
        for tk in QWEN7B_TASKS:
            t_path = out_dir / "transfer" / f"transfer_qwen25_7b_{cond}_{tk}.json"
            assert t_path.is_file(), f"Missing {t_path}"
            rec = json.loads(t_path.read_text(encoding="utf-8"))
            assert rec["mtag"] == "qwen25_7b"
            assert rec["condition"] == cond
            assert rec["task"] == tk
            assert rec["frozen_total_params"] > rec["frozen_attn_params"] > 0
            assert len(rec["final_eval"]) > 0
            if cond == "zero_shot_mlp_abl":
                assert rec["eval_only"] is True
                assert "zero_shot_ablation" in rec
                assert "delta_eval" in rec
            else:
                c_path = out_dir / "ckpts" / f"adapter_qwen25_7b_{cond}_{tk}.pt"
                assert c_path.is_file(), f"Missing {c_path}"

    for cond in PROTGPT2_CONDITIONS:
        for tk in PROTGPT2_TASKS:
            t_path = out_dir / "transfer" / f"transfer_protgpt2_{cond}_{tk}.json"
            c_path = out_dir / "ckpts" / f"adapter_protgpt2_{cond}_{tk}.pt"
            assert t_path.is_file(), f"Missing {t_path}"
            assert c_path.is_file(), f"Missing {c_path}"
            rec = json.loads(t_path.read_text(encoding="utf-8"))
            assert rec["pre_readout_rmsnorm"] is True
            assert rec["scalar_rms_matcher"] is True
            assert rec["frozen_total_params"] > rec["frozen_attn_params"] > 0

    # 2. Phase 2 (olmoe): 8L mid-slice + gated 16L full depth
    olmoe_summary_path = out_dir / "olmoe" / "olmoe_summary.json"
    assert olmoe_summary_path.is_file()
    olmoe_summary = json.loads(olmoe_summary_path.read_text(encoding="utf-8"))
    assert olmoe_summary["run_full_16l"] is True
    assert set(olmoe_summary["gate_details"].keys()) == set(OLMOE_8L_TASKS)

    for cond in OLMOE_CONDITIONS:
        for tk in OLMOE_8L_TASKS:
            assert (out_dir / "transfer" / f"transfer_olmoe_8l_{cond}_{tk}.json").is_file()
            assert (out_dir / "ckpts" / f"adapter_olmoe_8l_{cond}_{tk}.pt").is_file()
        for tk in OLMOE_16L_TASKS:
            assert (out_dir / "transfer" / f"transfer_olmoe_16l_{cond}_{tk}.json").is_file()
            assert (out_dir / "ckpts" / f"adapter_olmoe_16l_{cond}_{tk}.pt").is_file()

    # 3. Phase 3 (stitch): Zero-MLP cross-family + self-family stitches with controls & erank
    stitch_path = out_dir / "stitch" / "attn_crystal_stitches.json"
    assert stitch_path.is_file()
    stitch = json.loads(stitch_path.read_text(encoding="utf-8"))
    expected_pairs = [p["pair_key"] for p in STITCH_PAIRS]
    assert set(stitch["results"].keys()) == set(expected_pairs)
    for pkey in expected_pairs:
        assert set(stitch["results"][pkey].keys()) == set(STITCH_TASKS)
        for tk in STITCH_TASKS:
            entry = stitch["results"][pkey][tk]
            for direction in ("a_to_b", "b_to_a"):
                assert "normalized_skill" in entry[direction]
                assert entry[direction]["svd_erank"] > 0.0
                ctrls = entry[direction]["controls"]
                assert set(ctrls.keys()) == {
                    "bypass_first_half",
                    "bypass_second_half",
                    "episode_shuffled",
                }

    # 4. Phase 4 (ppl): Symmetric slice WikiText-2 PPL
    ppl_path = out_dir / "ppl" / "symmetric_wikitext_ppl.json"
    assert ppl_path.is_file()
    ppl = json.loads(ppl_path.read_text(encoding="utf-8"))
    assert set(ppl["results"].keys()) == set(PPL_ENTRIES)
    for ekey in PPL_ENTRIES:
        rec = ppl["results"][ekey]
        assert rec["intact_ppl"] > 1.0
        assert rec["ablated_ppl"] > 1.0
        assert rec["removed_mlp_params"] > 0
        assert rec["num_eval_tokens"] > 0

    # 5. Phase 5 (robotics): CL-Arm2Link Attn-Only skeleton + B=1 Hz & state_dict_mb
    rob_path = out_dir / "robotics" / "arm2link_attn_crystal.json"
    assert rob_path.is_file()
    rob = json.loads(rob_path.read_text(encoding="utf-8"))
    assert set(rob["baselines"].keys()) == {"nominal_pd", "oracle"}
    expected_rob_conds = [c["cond_key"] for c in ROBOTICS_CONDITIONS]
    assert set(rob["conditions"].keys()) == set(expected_rob_conds)
    for ckey in expected_rob_conds:
        rec = rob["conditions"][ckey]
        assert rec["zero_mlp"] is True
        assert rec["state_dict_mb"] > 0.0
        assert rec["throughput_hz"] > 0.0
        assert "post_shock_rmse" in rec["closed_loop_metrics"]
        assert "crash_rate" in rec["closed_loop_metrics"]

    # Record bytes & mtimes before --resume
    snapshot_files = [
        out_dir / "transfer" / "transfer_qwen25_7b_intact_c1a.json",
        out_dir / "transfer" / "transfer_qwen25_7b_zero_shot_mlp_abl_p3.json",
        out_dir / "transfer" / "transfer_protgpt2_attn_only_c1a.json",
        olmoe_summary_path,
        stitch_path,
        ppl_path,
        rob_path,
    ]
    before_bytes = {p: p.read_bytes() for p in snapshot_files}
    before_mtimes = {p: p.stat().st_mtime_ns for p in snapshot_files}

    # 6. Re-run with --resume and verify instant idempotency (zero rewrites!)
    t_res = time.time()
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
    resume_elapsed = time.time() - t_res
    assert proc_resume.returncode == 0, (
        f"Resume run failed:\nSTDOUT:\n{proc_resume.stdout}\nSTDERR:\n{proc_resume.stderr}"
    )
    assert resume_elapsed < 10.0, f"--resume was not instant: {resume_elapsed:.2f}s"
    for p in snapshot_files:
        assert p.read_bytes() == before_bytes[p], f"{p.name} was modified on --resume"
        assert p.stat().st_mtime_ns == before_mtimes[p], f"{p.name} was rewritten on --resume"
