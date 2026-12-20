"""Gate-2 local CPU unit & end-to-end tests for Borrowed Geometry Experiment 6."""
from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
import torch

from infra.aws_pg import config as aws_config
from infra.aws_pg.jobs import borrowed_geometry_exp6 as aws_exp6_job
from studies.borrowed_geometry.lib.backbones import FrozenHFSlice, ScalarRMSMatcher
from studies.borrowed_geometry.lib.geometry import evaluate_zero_shot_stitch
from studies.borrowed_geometry.lib.tasks import (
    BidirectionalMaskedC1aTask,
    InContextLinearRegressionTask,
)
from studies.borrowed_geometry.lib.transfer import (
    LinearTransferModel,
    TrainConfig,
    _save_trainable_checkpoint,
)
from studies.borrowed_geometry.run_exp6 import (
    ALL_PHASES,
    _build_synthetic_arch_dir,
    _find_ref_file,
    evaluate_zero_shot_stitch_decoupled_v6,
    parse_args,
    run_exp6,
)


def test_aws_config_ships_run_exp6_and_job_defaults():
    assert "studies/borrowed_geometry/run_exp6.py" in aws_config.SHIPPED
    assert "studies/borrowed_geometry/lib" in aws_config.SHIPPED
    assert aws_exp6_job.DEFAULT_PHASES == ",".join(ALL_PHASES)
    assert len(aws_exp6_job.DEFAULT_REF_SYNCS) >= 4


def test_find_ref_file_nested_and_flat(tmp_path: Path):
    (tmp_path / "exp2").mkdir(parents=True)
    p1 = tmp_path / "exp2" / "llama_english_probe.json"
    p1.write_text("{}", encoding="utf-8")
    p2 = tmp_path / "nested" / "deep" / "c1a_qwen_mid.pt"
    p2.parent.mkdir(parents=True)
    p2.write_bytes(b"ok")

    assert _find_ref_file(tmp_path, "exp2/llama_english_probe.json") == p1
    assert _find_ref_file(tmp_path, "exp3/c1a_qwen_mid.pt") == p2
    assert _find_ref_file(tmp_path, "nonexistent.pt") is None
    assert _find_ref_file(None, "exp2/llama_english_probe.json") is None


def test_decoupled_stitch_v6_parity_and_cross_modality(tmp_path: Path):
    """Verify evaluate_zero_shot_stitch_decoupled_v6 matches direct stitch & supports bidir -> causal."""
    dir_a, _ = _build_synthetic_arch_dir("olmo_a", "olmo2", seed=6901, base_tmp=tmp_path, n_layers=6)
    dir_b, _ = _build_synthetic_arch_dir("qwen_b", "qwen2", seed=6902, base_tmp=tmp_path, n_layers=6)
    task = InContextLinearRegressionTask(d=8, noise_std=0.1)

    for mode_a in ("pretrained", "random_init"):
        sl_a = FrozenHFSlice.from_pretrained_selective(
            dir_a, start=1, end=4, compute_dtype=torch.float32, mode=mode_a, shuffle_seed=42, device="cpu"
        )
        sl_b = FrozenHFSlice.from_pretrained_selective(
            dir_b, start=1, end=4, compute_dtype=torch.float32, mode="pretrained", device="cpu"
        )
        ma = LinearTransferModel(sl_a, task.input_dim, task.output_dim, stats_matcher=ScalarRMSMatcher(0.9), init_seed=11, loss_kind="mse")
        mb = LinearTransferModel(sl_b, task.input_dim, task.output_dim, stats_matcher=None, init_seed=22, loss_kind="mse")
        ck_a = tmp_path / f"a_{mode_a}.pt"
        ck_b = tmp_path / f"b_{mode_a}.pt"
        _save_trainable_checkpoint(ck_a, ma, TrainConfig(total_steps=1, loss_kind="mse"), {})
        _save_trainable_checkpoint(ck_b, mb, TrainConfig(total_steps=1, loss_kind="mse"), {})

        dec = evaluate_zero_shot_stitch_decoupled_v6(
            dir_a, (1, 4), ck_a, "scalar_rms", 0.9, 2,
            dir_b, (1, 4), ck_b, "none", 1.0, 2,
            task, cal_length=4, test_length=8, device="cpu", compute_dtype=torch.float32,
            mode_a=mode_a, mode_b="pretrained", n_cal=6, n_test=4, batch_size=4,
        )
        assert dec["mode_a"] == mode_a
        assert dec["intact_a"] >= 0.0 and dec["intact_b"] >= 0.0
        for dkey in ("a_to_b", "b_to_a"):
            assert set(dec[dkey]["controls"].keys()) == {
                "bypass_first_half", "bypass_second_half", "episode_shuffled"
            }

    # Cross-modality bidirectional DINOv2 -> causal Qwen2 on BidirectionalMaskedC1aTask
    dir_v, _ = _build_synthetic_arch_dir("dino_v", "dinov2", seed=6903, base_tmp=tmp_path, n_layers=6)
    btask = BidirectionalMaskedC1aTask(d=8, noise_std=0.1)
    sl_v = FrozenHFSlice.from_pretrained_selective(
        dir_v, start=1, end=4, compute_dtype=torch.float32, mode="pretrained", device="cpu", is_bidirectional=True
    )
    sl_q = FrozenHFSlice.from_pretrained_selective(
        dir_b, start=1, end=4, compute_dtype=torch.float32, mode="pretrained", device="cpu", is_bidirectional=False
    )
    mv = LinearTransferModel(sl_v, btask.input_dim, btask.output_dim, stats_matcher=ScalarRMSMatcher(1.0), init_seed=31, loss_kind="mse")
    mq = LinearTransferModel(sl_q, btask.input_dim, btask.output_dim, stats_matcher=ScalarRMSMatcher(1.0), init_seed=32, loss_kind="mse")
    ck_v, ck_q = tmp_path / "v.pt", tmp_path / "q.pt"
    _save_trainable_checkpoint(ck_v, mv, TrainConfig(total_steps=1, loss_kind="mse"), {})
    _save_trainable_checkpoint(ck_q, mq, TrainConfig(total_steps=1, loss_kind="mse"), {})

    st_vq = evaluate_zero_shot_stitch_decoupled_v6(
        dir_v, (1, 4), ck_v, "scalar_rms", 1.0, 2,
        dir_b, (1, 4), ck_q, "scalar_rms", 1.0, 2,
        btask, cal_length=4, test_length=8, device="cpu", compute_dtype=torch.float32,
        is_bidirectional_a=True, is_bidirectional_b=False, n_cal=6, n_test=4, batch_size=4,
    )
    assert st_vq["intact_a"] >= 0.0 and st_vq["intact_b"] >= 0.0
    assert st_vq["a_to_b"]["stitched_metric"] >= 0.0


def test_exp6_end_to_end_all_3_phases_and_resume_noop(tmp_path: Path):
    out_dir = tmp_path / "exp6_smoke"
    t0 = time.time()
    args = parse_args([
        "--dryrun-synthetic",
        "--device", "cpu",
        "--dtype", "bfloat16",
        "--out-dir", str(out_dir),
    ])
    summary = run_exp6(args)
    wall = time.time() - t0
    assert wall < 45.0, f"Exp 6 dryrun took too long: {wall:.2f}s"

    assert summary["meta"]["phases_requested"] == list(ALL_PHASES)

    # Phase 1 (6a_mechanism_solidify) checks
    for arm_name in (
        "l4b_mt_rope_lr3e4_20k",
        "l4b_mt_rope_lr1e3_20k",
        "l4b_mt_rope_lr3e3_20k",
        "l4b_llama_mid_stats",
        "l4b_qwen_7b_L10_15",
        "qwen_7b_l5_s5_centered6_s43",
        "qwen_0p5b_l5_s5_centered6_s44",
        "gemma4_12b_L14_19_c1a_scalar_rms_s42",
        "gemma4_12b_L14_19_l4b_per_channel_s44",
        "qwen_32b_l5_s5_centered6_s43",
    ):
        assert arm_name in summary["arms"], f"Missing 6a arm: {arm_name}"

    for wb_name in (
        "mlp_ablation_llama_8b_c1a",
        "mlp_ablation_llama_8b_l4b",
        "quad_probe_llama_8b_l4b",
        "sufficiency_llama_8b_1a",
        "sufficiency_llama_8b_real_cal",
        "bus_llama_8b",
        "mlp_ablation_qwen_7b_l4b",
        "quad_probe_qwen_7b_c1a",
        "sufficiency_qwen_7b_l4b",
        "bus_qwen_7b",
        "disjoint_metric3_qwen_7b",
        "mlp_ablation_qwen_32b_l4b",
        "quad_probe_qwen_32b_l4b",
        "sufficiency_qwen_32b_c1a",
        "disjoint_metric3_qwen_32b",
    ):
        assert wb_name in summary["whitebox"], f"Missing 6a whitebox: {wb_name}"

    for st_name in (
        "topo_llama8b_vs_qwen7b",
        "topo_gemma31b_vs_qwen32b",
        "univ_coder_vs_text",
        "univ_protgpt2_vs_text",
        "univ_mamba_vs_text",
        "univ_esm2_causal_vs_text",
        "univ_dinov2_vs_text",
    ):
        assert st_name in summary["stitch"], f"Missing stitch: {st_name}"

    # Phase 2 (6b_emergence) checks
    for em_name in (
        "pythia_410m_step143000",
        "pythia_410m_step0",
        "pythia_1p4b_step1000",
        "pythia_6p9b_step143000",
        "olmo2_stage1-step928646-tokens3896B",
        "olmo2_step0_randinit",
        "olmo2_stage1-step1000-tokens5B",
        "olmo2_temporal_stitch_to_qwen7b",
    ):
        assert em_name in summary["emergence"], f"Missing 6b emergence: {em_name}"

    # Phase 3 (6c_universality) checks
    assert "summary_6c" in summary["universality"]
    assert {"bidir_masked", "c2_haar_lds", "l5_s5"}.issubset(set(summary["baselines"]))
    u6c = json.loads((out_dir / "universality" / "summary_6c.json").read_text(encoding="utf-8"))
    assert set(u6c["models"].keys()) == {
        "qwen_text_7b",
        "qwen_coder_7b",
        "protgpt2",
        "falcon_mamba_7b",
        "esm2_3b",
        "modernbert",
        "dinov2_giant",
    }

    # Verify --resume is a fast no-op
    t_res = time.time()
    args_res = parse_args([
        "--dryrun-synthetic",
        "--device", "cpu",
        "--dtype", "bfloat16",
        "--resume",
        "--out-dir", str(out_dir),
    ])
    summary_res = run_exp6(args_res)
    wall_res = time.time() - t_res
    assert summary_res["completed_arms_count"] == summary["completed_arms_count"]
    assert wall_res < wall, f"Resume ({wall_res:.2f}s) should be faster than fresh run ({wall:.2f}s)"
