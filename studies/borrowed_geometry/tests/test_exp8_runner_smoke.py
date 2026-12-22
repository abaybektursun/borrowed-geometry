"""Fast CPU synthetic dry-run smoke tests for Experiment 8 master runner."""
from __future__ import annotations

import json
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import pytest

from studies.borrowed_geometry.experiments.exp8_rosetta_triangle import (
    parse_args,
    run_exp8,
)


def test_cli_parsing_defaults_and_flags() -> None:
    args_default = parse_args([])
    assert args_default.out_dir == "studies/borrowed_geometry/results/exp8_full"
    assert args_default.phase == "all"
    assert args_default.resume is False
    assert args_default.device == "cuda"
    assert args_default.dtype == "bfloat16"
    assert args_default.ckpt_dir is None
    assert args_default.cache_dir is None
    assert args_default.corpus_path == "studies/borrowed_geometry/data/rosetta_wikitext_320.jsonl"
    assert args_default.max_minutes == 175.0
    assert args_default.dryrun_synthetic is False
    assert args_default.no_evict is False

    for phase in ("8a_rosetta", "8b_triangle_tomography", "all"):
        args = parse_args([
            "--out-dir", "/tmp/e8",
            "--ckpt-dir", "/tmp/e8_ck",
            "--cache-dir", "/tmp/e8_cache",
            "--phase", phase,
            "--resume",
            "--device", "cpu",
            "--max-minutes", "120",
            "--dryrun-synthetic",
            "--no-evict",
        ])
        assert args.out_dir == "/tmp/e8"
        assert args.ckpt_dir == "/tmp/e8_ck"
        assert args.cache_dir == "/tmp/e8_cache"
        assert args.phase == phase
        assert args.resume is True
        assert args.device == "cpu"
        assert args.max_minutes == 120.0
        assert args.dryrun_synthetic is True
        assert args.no_evict is True

    with pytest.raises(SystemExit):
        parse_args(["--phase", "invalid_phase"])


def test_exp8_runner_cpu_dryrun_all_phases_and_resume(tmp_path: Path) -> None:
    out_dir = tmp_path / "exp8_out"
    ckpt_dir = tmp_path / "exp8_ckpts"
    cache_dir = tmp_path / "exp8_cache"

    args = parse_args([
        "--out-dir", str(out_dir),
        "--ckpt-dir", str(ckpt_dir),
        "--cache-dir", str(cache_dir),
        "--phase", "all",
        "--device", "cpu",
        "--dryrun-synthetic",
    ])
    summary = run_exp8(args)
    assert summary["stopped_by_watchdog"] is False
    assert set(summary["results"].keys()) == {"8a_rosetta", "8b_triangle_tomography"}

    expected_files = [
        # Phase 8a Rosetta outputs
        out_dir / "rosetta" / "adapters_llama_8b.json",
        out_dir / "rosetta" / "adapters_qwen_7b.json",
        out_dir / "rosetta" / "adapters_mistral_7b.json",
        out_dir / "rosetta" / "adapters_mamba_7b.json",
        out_dir / "rosetta" / "rosetta_llama_8b__qwen_7b.json",
        out_dir / "rosetta" / "rosetta_qwen_7b__mistral_7b.json",
        out_dir / "rosetta" / "rosetta_qwen_7b__mamba_7b.json",
        out_dir / "rosetta" / "rosetta_qwen_7b__olmo2_genesis.json",
        out_dir / "tomography" / "tomo_rosetta_llama_8b_to_qwen_7b_c1a.json",
        out_dir / "tomography" / "tomo_rosetta_llama_8b_to_qwen_7b_p2.json",
        out_dir / "tomography" / "tomo_rosetta_qwen_7b_to_llama_8b_c1a.json",
        out_dir / "tomography" / "tomo_rosetta_qwen_7b_to_llama_8b_p2.json",
        # Phase 8b Triangle & Tomography outputs
        out_dir / "triangle" / "edge_1.json",
        out_dir / "triangle" / "edge_2a.json",
        out_dir / "triangle" / "edge_2b.json",
        out_dir / "triangle" / "edge_3.json",
        out_dir / "tomography" / "tomo_edge_1_c1a.json",
        out_dir / "tomography" / "tomo_edge_1_c2.json",
        out_dir / "tomography" / "tomo_edge_1_p2.json",
        out_dir / "tomography" / "tomo_edge_2a_c1a.json",
        out_dir / "tomography" / "tomo_edge_2b_c1a.json",
        out_dir / "tomography" / "tomo_edge_3_c1a.json",
        out_dir / "summary.json",
    ]
    for p in expected_files:
        assert p.is_file(), f"Missing expected output: {p}"
        data = json.loads(p.read_text(encoding="utf-8"))
        assert isinstance(data, dict) and len(data) > 0

    # Verify Phase 8a schema details
    lq = json.loads((out_dir / "rosetta" / "rosetta_llama_8b__qwen_7b.json").read_text(encoding="utf-8"))
    assert set(lq["directions"].keys()) == {"llama_8b_to_qwen_7b", "qwen_7b_to_llama_8b"}
    d_lq = lq["directions"]["llama_8b_to_qwen_7b"]
    assert set(d_lq["evaluations"].keys()) == {"natural", "repeated"}
    assert set(d_lq["evaluations"]["natural"].keys()) == {"unconstrained", "engpca512"}
    assert set(d_lq["evaluations"]["natural"]["unconstrained"].keys()) == {"c1a", "l4b", "p2", "real_cal"}
    c1a_eval = d_lq["evaluations"]["natural"]["unconstrained"]["c1a"]
    assert "mode1a" in c1a_eval["modes"]
    assert "mode2_affine_none" in c1a_eval["modes"]
    assert "mode2_row_shuffle_B" in c1a_eval["modes"]
    assert c1a_eval["head_knockout_in_B"] is not None

    # Verify Mamba target skips attention head knockout while Qwen target includes it
    qm = json.loads((out_dir / "rosetta" / "rosetta_qwen_7b__mamba_7b.json").read_text(encoding="utf-8"))
    assert qm["directions"]["qwen_7b_to_mamba_7b"]["evaluations"]["natural"]["unconstrained"]["c1a"]["head_knockout_in_B"] is None
    assert qm["directions"]["mamba_7b_to_qwen_7b"]["evaluations"]["natural"]["unconstrained"]["c1a"]["head_knockout_in_B"] is not None

    # Verify Phase 8b Edge 1 & Edge 3 schema details
    e1 = json.loads((out_dir / "triangle" / "edge_1.json").read_text(encoding="utf-8"))
    assert set(e1["tasks"].keys()) == {"c1a", "c2", "p2"}
    assert "random_init_mamba_stitch" in e1["tasks"]["c1a"]
    assert "row_shuffle_stitch" in e1["tasks"]["c1a"]

    e3 = json.loads((out_dir / "triangle" / "edge_3.json").read_text(encoding="utf-8"))
    assert set(e3["tasks"].keys()) == {"c1a", "c2"}
    assert "random_init_mamba_stitch" in e3["tasks"]["c1a"]
    assert "row_shuffle_stitch" in e3["tasks"]["c1a"]

    # Verify tomography output schema
    tomo1 = json.loads((out_dir / "tomography" / "tomo_edge_1_c1a.json").read_text(encoding="utf-8"))
    assert "svd_stitch_curve" in tomo1
    assert "sufficient_stats_tomography" in tomo1
    assert "erank" in tomo1["svd_stitch_curve"]
    assert "summary" in tomo1["sufficient_stats_tomography"]

    # Verify --resume skips cleanly across both phases
    args_resume = parse_args([
        "--out-dir", str(out_dir),
        "--ckpt-dir", str(ckpt_dir),
        "--cache-dir", str(cache_dir),
        "--phase", "all",
        "--device", "cpu",
        "--dryrun-synthetic",
        "--resume",
    ])
    res_resume = run_exp8(args_resume)
    assert res_resume["stopped_by_watchdog"] is False
    assert set(res_resume["results"].keys()) == {"8a_rosetta", "8b_triangle_tomography"}
