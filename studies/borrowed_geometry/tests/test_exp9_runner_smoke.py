"""End-to-end CPU dry smoke & resume-idempotence test for Exp 9 Master Runner."""
from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from studies.borrowed_geometry.experiments import exp9_compiler_robotics as exp9


def _assert_all_finite(obj: Any, path_str: str) -> None:
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float {obj!r} in {path_str}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite(v, f"{path_str}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_all_finite(v, f"{path_str}[{i}]")


def test_exp9_runner_dry_end_to_end_and_resume(tmp_path: Path) -> None:
    out_dir = tmp_path / "exp9_dry"
    script_path = Path(exp9.__file__).resolve()

    # 1. Run full CLI end-to-end via subprocess
    cmd = [
        sys.executable,
        str(script_path),
        "--phase",
        "all",
        "--dry",
        "--device",
        "cpu",
        "--dtype",
        "float32",
        "--out-dir",
        str(out_dir),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, (
        f"Exp 9 dry run failed (rc={proc.returncode})\n"
        f"STDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}"
    )

    # 2. Verify summary.json and all phase artifacts exist
    summary_path = out_dir / "summary.json"
    assert summary_path.is_file()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["status"] == "completed"
    assert summary["completed_phases"] == list(exp9.ALL_PHASES)

    # 9a_pretrain: 8 models + checkpoints + suggested_cut_layer
    for name, _, _, _ in exp9.COMPILER_GRID:
        p_json = out_dir / "compiler" / f"pretrain_{name}.json"
        p_ckpt = out_dir / "ckpts" / f"compiler_{name}.pt"
        assert p_json.is_file(), f"Missing {p_json}"
        assert p_ckpt.is_file(), f"Missing {p_ckpt}"
        d = json.loads(p_json.read_text(encoding="utf-8"))
        assert "suggested_cut_layer" in d
        assert "head_probe" in d

    # 9a_transfer: 8 pretrained + rand_init + 2 row_shuffle; MLM gets bidir_c1a & bidir_l4b
    expected_transfer = [n for n, _, _, _ in exp9.COMPILER_GRID] + ["rand_init", "ar_bursty_rs", "ar_hmm_rs"]
    for m_name in expected_transfer:
        t_json = out_dir / "compiler" / f"transfer_{m_name}.json"
        assert t_json.is_file(), f"Missing {t_json}"
        d = json.loads(t_json.read_text(encoding="utf-8"))
        for tk in exp9.TRANSFER_TASKS:
            assert tk in d["tasks"], f"Missing task {tk} in {t_json}"
            assert (out_dir / "ckpts" / f"adapter_{m_name}_{tk}.pt").is_file()
        if m_name in exp9.MLM_BIDIR_MODELS:
            assert "bidir_c1a" in d["tasks"]
            assert "bidir_l4b" in d["tasks"]
            assert d["tasks"]["bidir_c1a"]["bidirectional"] is True
            assert d["tasks"]["bidir_l4b"]["bidirectional"] is True

    # 9a_stitch + tomography
    for fname in ("synth_to_qwen.json", "synth_to_protgpt2.json"):
        s_json = out_dir / "stitch" / fname
        assert s_json.is_file(), f"Missing {s_json}"
        d = json.loads(s_json.read_text(encoding="utf-8"))
        for s_name in exp9.STITCH_SYNTH_MODELS:
            assert s_name in d["pretrained_pairs"]
        for base in exp9.STITCH_RS_WINNERS:
            assert f"{base}_rs" in d["rs_controls"]

    for s_name in exp9.STITCH_RS_WINNERS:
        for target_tag in ("qwen_7b", "protgpt2"):
            for tk in exp9.STITCH_TASKS:
                tomo_json = out_dir / "tomography" / f"tomo_{s_name}_to_{target_tag}_{tk}.json"
                assert tomo_json.is_file(), f"Missing {tomo_json}"

    # 9b_robotics: baselines, frozen brains, and compact demo JSONs (<60 KB)
    for env_name in exp9.ROBOTICS_ENV_NAMES:
        b_json = out_dir / "robotics" / f"baselines_{env_name}.json"
        assert b_json.is_file(), f"Missing {b_json}"
        for brain_tag in ("qwen_7b", "protgpt2", "mamba_7b"):
            e_json = out_dir / "robotics" / f"eval_{env_name}_{brain_tag}.json"
            assert e_json.is_file(), f"Missing {e_json}"

        demo_json = out_dir / "robotics" / f"demo_{env_name}.json"
        assert demo_json.is_file(), f"Missing {demo_json}"
        size_bytes = demo_json.stat().st_size
        assert size_bytes < 60 * 1024, f"{demo_json} too large: {size_bytes} bytes (>= 60 KB)"
        demo_data = json.loads(demo_json.read_text(encoding="utf-8"))
        assert len(demo_data["episodes"]) == 2
        ctrls = demo_data["episodes"][0]["controllers"]
        for expected_ctrl in ("NominalPD", "Qwen2.5-7B", "ProtGPT2", "Falcon-Mamba-7B", "Oracle"):
            assert expected_ctrl in ctrls, f"Missing {expected_ctrl} in {demo_json}"
        assert any(k.startswith("FF_RLS_") for k in ctrls), f"Missing FF_RLS_* in {demo_json}"

    # 3. Validate EVERY JSON file under out_dir is valid and has zero NaN/Inf
    all_jsons = sorted(out_dir.rglob("*.json"))
    assert len(all_jsons) >= 35, f"Expected >= 35 JSON outputs, found {len(all_jsons)}"
    for jp in all_jsons:
        parsed = json.loads(jp.read_text(encoding="utf-8"))
        _assert_all_finite(parsed, str(jp.relative_to(out_dir)))

    # 4. Verify --resume idempotence skips all stages in < 2.0s
    t0 = time.perf_counter()
    rc_resume = exp9.main(
        [
            "--phase",
            "all",
            "--dry",
            "--resume",
            "--device",
            "cpu",
            "--dtype",
            "float32",
            "--out-dir",
            str(out_dir),
        ]
    )
    elapsed_resume = time.perf_counter() - t0
    assert rc_resume == 0
    assert elapsed_resume < 2.0, f"--resume took {elapsed_resume:.2f}s (expected < 2.0s)"
