"""Gate-2 local CPU unit & end-to-end tests for Borrowed Geometry Experiment 5."""
from __future__ import annotations

import json
import math
import shutil
import time
from pathlib import Path

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from infra.aws_pg import config as aws_config
from infra.aws_pg.jobs import borrowed_geometry_exp5 as aws_exp5_job
from studies.borrowed_geometry.lib.backbones import FrozenHFSlice, ScalarRMSMatcher
from studies.borrowed_geometry.lib.geometry import evaluate_zero_shot_stitch
from studies.borrowed_geometry.lib.tasks import (
    InContextLinearRegressionTask,
    InContextSwitchingLDSTask,
    eval_l4_slds_model_regimes,
)
from studies.borrowed_geometry.lib.transfer import (
    DeepSoftRegModel,
    LinearTransferModel,
    LoopedFrozenControllerModel,
    TrainConfig,
    _save_trainable_checkpoint,
    evaluate_lengths,
)
from studies.borrowed_geometry.run_exp4 import _build_synthetic_model_dir
from studies.borrowed_geometry.run_exp5 import (
    ALL_PHASES,
    evaluate_zero_shot_stitch_decoupled,
    parse_args,
    run_exp5,
)


def test_l4a_regime_eval_parity_deep_and_looped():
    """Verify eval_l4_slds_model_regimes has exact forward parity on DeepSoftRegModel & LoopedFrozenControllerModel."""
    torch.manual_seed(17)
    cfg = Qwen2Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
    )
    hf_model = Qwen2ForCausalLM(cfg).eval()
    sl = FrozenHFSlice.from_hf_model(hf_model, start=0, end=3, compute_dtype=torch.float32)
    task = InContextSwitchingLDSTask(d=4, rho=0.98, p_sw=0.10)

    for model in (
        DeepSoftRegModel(sl, task.input_dim, task.output_dim, num_registers=4, init_rms=0.8, init_seed=42, loss_kind="mse"),
        LoopedFrozenControllerModel(
            sl, task.input_dim, task.output_dim, num_registers=4, num_passes=2, bridge_rank=4, init_rms=0.8, init_seed=42, loss_kind="mse"
        ),
    ):
        reg = eval_l4_slds_model_regimes(
            model=model, task=task, lengths=(16,), samples_per_length=8, device="cpu", batch_size=4
        )
        ev = evaluate_lengths(
            model=model, task=task, lengths=(16,), batch_size=4, samples_per_length=8, device="cpu"
        )
        r16 = reg["16"]
        assert abs(r16["mse_second_half"] - ev["16"]) < 1e-5, (
            f"{type(model).__name__} regime mse_second_half={r16['mse_second_half']} != eval={ev['16']}"
        )
        for k in ("mse_all", "mse_second_half", "mse_stay"):
            assert math.isfinite(r16[k]) and r16[k] >= 0.0


def test_decoupled_stitch_exact_parity_with_direct_stitch(tmp_path: Path):
    """Verify OOM-safe decoupled 2-step stitch matches geometry.evaluate_zero_shot_stitch to < 1e-5."""
    dir_a, _ = _build_synthetic_model_dir("m_a", "gemma4", seed=5901, base_tmp=tmp_path)
    dir_b, _ = _build_synthetic_model_dir("m_b", "qwen2", seed=5902, base_tmp=tmp_path)
    task = InContextLinearRegressionTask(d=8, noise_std=0.1)

    for iface, bounds_a, bounds_b, split_a, split_b in (
        ("centered6", (1, 4), (1, 4), 2, 2),
        ("deep_softreg", (1, 4), (1, 4), 2, 2),
    ):
        for mode in ("pretrained", "row_shuffle"):
            sl_a = FrozenHFSlice.from_pretrained_selective(
                dir_a, start=bounds_a[0], end=bounds_a[1], compute_dtype=torch.float32,
                mode=mode, shuffle_seed=42, device="cpu",
            )
            sl_b = FrozenHFSlice.from_pretrained_selective(
                dir_b, start=bounds_b[0], end=bounds_b[1], compute_dtype=torch.float32,
                mode=mode, shuffle_seed=42, device="cpu",
            )
            if iface == "centered6":
                ma = LinearTransferModel(sl_a, task.input_dim, task.output_dim, stats_matcher=ScalarRMSMatcher(0.9), init_seed=11, loss_kind="mse")
                mb = LinearTransferModel(sl_b, task.input_dim, task.output_dim, stats_matcher=ScalarRMSMatcher(1.1), init_seed=22, loss_kind="mse")
            else:
                ma = DeepSoftRegModel(sl_a, task.input_dim, task.output_dim, num_registers=4, init_rms=0.9, init_seed=11, loss_kind="mse")
                mb = DeepSoftRegModel(sl_b, task.input_dim, task.output_dim, num_registers=4, init_rms=1.1, init_seed=22, loss_kind="mse")

            ckpt_a = tmp_path / f"a_{iface}_{mode}.pt"
            ckpt_b = tmp_path / f"b_{iface}_{mode}.pt"
            dummy_cfg = TrainConfig(total_steps=1, loss_kind="mse")
            _save_trainable_checkpoint(ckpt_a, ma, dummy_cfg, {})
            _save_trainable_checkpoint(ckpt_b, mb, dummy_cfg, {})

            direct = evaluate_zero_shot_stitch(
                model_a=ma,
                model_b=mb,
                split_a=split_a,
                split_b=split_b,
                task=task,
                cal_length=4,
                test_length=8,
                device="cpu",
                n_cal=6,
                n_test=4,
                batch_size=4,
                trivial_metric=1.0,
            )
            decoupled = evaluate_zero_shot_stitch_decoupled(
                snapshot_dir_a=dir_a,
                slice_bounds_a=bounds_a,
                ckpt_path_a=ckpt_a,
                interface_a=iface,
                calib_rms_a=0.9,
                split_a=split_a,
                snapshot_dir_b=dir_b,
                slice_bounds_b=bounds_b,
                ckpt_path_b=ckpt_b,
                interface_b=iface,
                calib_rms_b=1.1,
                split_b=split_b,
                task=task,
                cal_length=4,
                test_length=8,
                device="cpu",
                compute_dtype=torch.float32,
                mode=mode,
                shuffle_seed=42,
                n_cal=6,
                n_test=4,
                batch_size=4,
                trivial_metric=1.0,
            )

            assert abs(direct["intact_a"] - decoupled["intact_a"]) < 1e-5
            assert abs(direct["intact_b"] - decoupled["intact_b"]) < 1e-5
            for dkey in ("a_to_b", "b_to_a"):
                assert abs(direct[dkey]["stitched_metric"] - decoupled[dkey]["stitched_metric"]) < 1e-5
                assert abs(direct[dkey]["val_hidden_r2"] - decoupled[dkey]["val_hidden_r2"]) < 1e-5
                assert direct[dkey]["best_alpha"] == decoupled[dkey]["best_alpha"]
                for ckey in ("bypass_first_half", "bypass_second_half", "episode_shuffled"):
                    assert abs(
                        direct[dkey]["controls"][ckey]["metric"] - decoupled[dkey]["controls"][ckey]["metric"]
                    ) < 1e-5


def test_exp5_end_to_end_all_phases_resume_partial_and_probe_reuse(tmp_path: Path):
    out_dir = tmp_path / "exp5_smoke"
    t0 = time.time()
    args = parse_args([
        "--dryrun-synthetic",
        "--device", "cpu",
        "--dtype", "bfloat16",
        "--out-dir", str(out_dir),
    ])
    summary = run_exp5(args)
    wall = time.time() - t0
    assert wall < 35.0, f"Exp 5 dryrun took too long: {wall:.2f}s"

    # All 3 phases, S5 baseline, all 6 probes, both 72B mech suites, all geometry outputs
    assert summary["meta"]["phases_requested"] == list(ALL_PHASES)
    assert set(summary["baselines"]) == {"l5_s5"}
    assert set(summary["probes"]) == {
        "qwen_0p5b_english_probe",
        "qwen_7b_english_probe",
        "gemma4_12b_english_probe",
        "gemma4_31b_english_probe",
        "qwen_32b_english_probe",
        "qwen_72b_english_probe",
    }
    assert set(summary["completed_mech"]) == {"c1a_qwen_72b_mech", "l4b_qwen_72b_mech"}
    assert set(summary["completed_geometry"]) == {
        "metric3_qwen_0p5b",
        "metric3_qwen_7b",
        "metric3_gemma4_12b",
        "metric3_gemma4_31b",
        "metric3_qwen_32b",
        "metric3_qwen_72b",
        "cka_qwen_7b_vs_gemma4_12b",
        "stitch_qwen_7b_vs_gemma4_12b",
        "cka_gemma4_31b_vs_qwen_32b",
        "stitch_gemma4_31b_vs_qwen_32b",
    }

    # Verify per-model parity, universal RMS calibration, and slice selection
    for tag in ("qwen_0p5b", "qwen_7b", "gemma4_12b", "gemma4_31b", "qwen_32b", "qwen_72b"):
        mmeta = summary["meta"][tag]
        assert mmeta["model_complete"] is True
        assert mmeta["parity_max_abs_diff"] < 1e-4
        assert len(mmeta["parity_layers"]) == 2
        assert len(mmeta["core_slice"]) == 2
        assert len(mmeta["deep_slice"]) == 2
        assert len(mmeta["loop_slice"]) == 2
        assert mmeta["core_calib_stats"]["std_median"] > 0.0
        assert mmeta["deep_calib_stats"]["std_median"] > 0.0

    # Verify automatic rich evals: S5 details, L4-A regimes, and ZS real tabular
    for arm_name in (
        "l5_s5_mt_rope_randpos",
        "qwen_0p5b_l5_s5_centered6",
        "qwen_0p5b_l5_s5_deep_softreg",
        "qwen_0p5b_l5_s5_looped_ntm",
        "gemma4_31b_l5_s5_deep_softreg",
        "qwen_72b_l5_s5_looped_ntm",
    ):
        s5d = summary["arms"][arm_name]["s5_details"]
        assert "8" in s5d
        for k in ("slot_err_second_half", "exact_state_acc_second_half", "horizon_t50"):
            assert k in s5d["8"]

    for arm_name in (
        "qwen_0p5b_l4a_centered6",
        "gemma4_12b_l4a_deep_softreg",
        "gemma4_31b_l4a_looped_ntm",
        "qwen_72b_l4a_deep_softreg",
    ):
        reg = summary["arms"][arm_name]["regime_eval"]
        assert "16" in reg
        for rk in ("mse_second_half", "mse_stay", "mse_switch", "mse_reentry_1_3"):
            assert rk in reg["16"]

    for zs_name in (
        "zs_qwen_0p5b_c1a_centered6_real_tabular",
        "zs_qwen_0p5b_c1a_deep_softreg_real_tabular",
        "zs_gemma4_31b_c1a_centered6_real_tabular",
        "zs_gemma4_31b_c1a_deep_softreg_real_tabular",
        "zs_qwen_32b_c1a_deep_softreg_real_tabular",
        "zs_qwen_72b_c1a_centered6_real_tabular",
        "zs_qwen_72b_c1a_deep_softreg_real_tabular",
    ):
        assert zs_name in summary["evals"]
        assert set(summary["evals"][zs_name]["datasets"].keys()) == {"cal_housing", "diabetes", "breast_cancer"}

    # Verify Metric 3, CKA, Stitch, and compact fp16 caches
    m3_72 = json.loads((out_dir / "geometry" / "metric3_qwen_72b.json").read_text(encoding="utf-8"))
    assert len(m3_72["subspace_enrichment"]["input_enc"]) == 6
    assert len(m3_72["subspace_enrichment"]["decoder"]) == 6
    assert "c1a_centered6" in m3_72["effective_rank"]
    assert "c1a_deep_softreg" in m3_72["effective_rank"]
    assert "kendall_w" in m3_72 and 0.0 <= m3_72["kendall_w"]["W"] <= 1.0

    st_frontier = json.loads((out_dir / "geometry" / "stitch_gemma4_31b_vs_qwen_32b.json").read_text(encoding="utf-8"))
    for tk in ("c1a", "l4b"):
        assert "centered6_pretrained" in st_frontier["tasks"][tk]
        assert "centered6_row_shuffle" in st_frontier["tasks"][tk]
        assert "deep_softreg_pretrained" in st_frontier["tasks"][tk]
        for ctrl in ("bypass_first_half", "bypass_second_half", "episode_shuffled"):
            assert ctrl in st_frontier["tasks"][tk]["deep_softreg_pretrained"]["a_to_b"]["controls"]
    assert "deep_softreg_row_shuffle" in st_frontier["tasks"]["c1a"]

    cache_blob = torch.load(out_dir / "geometry" / "caches" / "qwen_72b_c1a.pt", map_location="cpu", weights_only=False)
    assert cache_blob["storage_dtype"] in ("float16", "bfloat16")
    assert cache_blob["depths"]["0.00"].dtype in (torch.float16, torch.bfloat16)

    # 1. Full --resume is an instant no-op (zero files rewritten!)
    dirs = {
        "arms": out_dir / "arms",
        "evals": out_dir / "evals",
        "mech": out_dir / "mech",
        "probes": out_dir / "probes",
        "geom": out_dir / "geometry",
        "caches": out_dir / "geometry" / "caches",
    }
    mtimes_before = {
        k: {p.name: p.stat().st_mtime_ns for p in d.iterdir() if p.is_file()}
        for k, d in dirs.items()
    }

    t_res = time.time()
    resume_args = parse_args([
        "--dryrun-synthetic",
        "--device", "cpu",
        "--dtype", "bfloat16",
        "--out-dir", str(out_dir),
        "--resume",
    ])
    summary2 = run_exp5(resume_args)
    assert time.time() - t_res < 2.0
    assert summary2["completed_arms_count"] == summary["completed_arms_count"]
    for k, d in dirs.items():
        mtimes_after = {p.name: p.stat().st_mtime_ns for p in d.iterdir() if p.is_file()}
        assert mtimes_after == mtimes_before[k], f"--resume unexpectedly rewrote files in {k}"

    # 2. Partial --resume regenerates ONLY deleted artifacts
    del_arm = dirs["arms"] / "qwen_0p5b_2hop_centered6.json"
    del_eval = dirs["evals"] / "zs_qwen_0p5b_c1a_centered6_real_tabular.json"
    del_mech = dirs["mech"] / "l4b_qwen_72b_mech.json"
    del_m3 = dirs["geom"] / "metric3_qwen_0p5b.json"
    del_cka = dirs["geom"] / "cka_qwen_7b_vs_gemma4_12b.json"
    del_st = dirs["geom"] / "stitch_qwen_7b_vs_gemma4_12b.json"
    del_cache = dirs["caches"] / "qwen_0p5b_c1a.pt"
    for p in (del_arm, del_eval, del_mech, del_m3, del_cka, del_st, del_cache):
        p.unlink()

    summary3 = run_exp5(resume_args)
    assert summary3["completed_arms_count"] == summary["completed_arms_count"]
    for p in (del_arm, del_eval, del_mech, del_m3, del_cka, del_st, del_cache):
        assert p.exists(), f"Partial --resume failed to regenerate {p}"
    # Unrelated files untouched!
    assert (dirs["arms"] / "qwen_7b_2hop_centered6.json").stat().st_mtime_ns == mtimes_before["arms"]["qwen_7b_2hop_centered6.json"]
    assert (dirs["geom"] / "stitch_gemma4_31b_vs_qwen_32b.json").stat().st_mtime_ns == mtimes_before["geom"]["stitch_gemma4_31b_vs_qwen_32b.json"]

    # 3. Verify --exp4-probes-dir reuse: full-depth reused, partial-depth rejected & re-probed!
    exp4_probes = tmp_path / "exp4_probes"
    exp4_probes.mkdir(parents=True)
    q05_src = dirs["probes"] / "qwen_0p5b_english_probe.json"
    shutil.copy2(q05_src, exp4_probes / "qwen_0p5b_english_probe.json")

    # Plant a partial-depth probe for qwen_7b (only 2 layers, mimicking Exp 4's 6L L10-15)
    q7_full = json.loads((dirs["probes"] / "qwen_7b_english_probe.json").read_text(encoding="utf-8"))
    q7_partial = {
        **q7_full,
        "layer_indices": [2, 3],
        "heads": [h for h in q7_full["heads"] if int(h["layer"]) in (2, 3)],
    }
    (exp4_probes / "qwen_7b_english_probe.json").write_text(json.dumps(q7_partial), encoding="utf-8")

    out_reuse = tmp_path / "exp5_reuse"
    reuse_args = parse_args([
        "--dryrun-synthetic",
        "--phases", "5a_small_mid",
        "--exp4-probes-dir", str(exp4_probes),
        "--device", "cpu",
        "--dtype", "bfloat16",
        "--out-dir", str(out_reuse),
    ])
    run_exp5(reuse_args)
    assert (out_reuse / "probes" / "qwen_0p5b_english_probe.json").read_text(encoding="utf-8") == q05_src.read_text(encoding="utf-8")
    q7_reprobed = json.loads((out_reuse / "probes" / "qwen_7b_english_probe.json").read_text(encoding="utf-8"))
    assert set(q7_reprobed["layer_indices"]) == set(range(7))


def test_exp5_config_shipped_and_aws_wrapper():
    assert "studies/borrowed_geometry/run_exp5.py" in aws_config.SHIPPED
    assert "studies/borrowed_geometry/lib" in aws_config.SHIPPED
    assert aws_exp5_job.DEFAULT_PHASES == ",".join(ALL_PHASES)
    assert len(aws_exp5_job.DEFAULT_EXP4_PROBES_S3_URIS) == 3
    for box in ("exp4_box1", "exp4_box2", "exp4_box3"):
        assert any(box in uri for uri in aws_exp5_job.DEFAULT_EXP4_PROBES_S3_URIS)
    for pf in (
        "qwen_0p5b_english_probe.json",
        "qwen_7b_english_probe.json",
        "gemma4_12b_english_probe.json",
        "gemma4_31b_english_probe.json",
        "qwen_32b_english_probe.json",
    ):
        assert pf in aws_exp5_job.EXP4_PROBE_FILES
