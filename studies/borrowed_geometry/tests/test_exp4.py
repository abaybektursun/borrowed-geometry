"""Gate-2 local CPU unit & end-to-end tests for Borrowed Geometry Experiment 4."""
from __future__ import annotations

import json
import math
import shutil
import time
from pathlib import Path

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from infra.aws_pg import config as aws_config
from infra.aws_pg.jobs import borrowed_geometry_exp4 as aws_exp4_job
from studies.borrowed_geometry.lib.backbones import FrozenHFSlice
from studies.borrowed_geometry.lib.tasks import (
    InContextSwitchingLDSTask,
    eval_l4_slds_model_regimes,
)
from studies.borrowed_geometry.lib.transfer import LinearTransferModel, evaluate_lengths
from studies.borrowed_geometry.run_exp4 import (
    ALL_PHASES,
    compute_auto_docking,
    parse_args,
    run_exp4,
)


def test_auto_docking_rule_boundaries():
    mean = torch.zeros(16)

    # Low std_median (< 0.25) and low outlier ratio (<= 15.0) -> True
    std_ok = torch.full((16,), 0.10)
    std_ok[0] = 1.50  # r_out = 15.0 exactly
    stats_ok, use_ok = compute_auto_docking(mean, std_ok, layer_idx=12)
    assert stats_ok["layer_idx"] == 12
    assert abs(stats_ok["std_median"] - 0.10) < 1e-6
    assert abs(stats_ok["r_out"] - 15.0) < 1e-5
    assert use_ok is True

    # Outlier spike (r_out > 15.0, e.g. Qwen residual spikes) -> False
    std_out = torch.full((16,), 0.10)
    std_out[0] = 1.60  # r_out = 16.0
    stats_out, use_out = compute_auto_docking(mean, std_out, layer_idx=10)
    assert stats_out["r_out"] > 15.0
    assert use_out is False

    # Boundary std_median == 0.25 -> False (strict < 0.25)
    std_edge = torch.full((16,), 0.25)
    _, use_edge = compute_auto_docking(mean, std_edge, layer_idx=8)
    assert use_edge is False

    # High std_median (> 0.25) -> False
    std_hi = torch.full((16,), 0.80)
    _, use_hi = compute_auto_docking(mean, std_hi, layer_idx=6)
    assert use_hi is False


def test_l4_slds_model_regimes_with_qproj():
    torch.manual_seed(7)
    cfg = Qwen2Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
    )
    hf_model = Qwen2ForCausalLM(cfg).eval()
    sl = FrozenHFSlice.from_hf_model(hf_model, start=0, end=1, compute_dtype=torch.float32)
    task = InContextSwitchingLDSTask(d=4, rho=0.98, p_sw=0.10)
    model = LinearTransferModel(
        backbone=sl,
        input_dim=task.input_dim,
        output_dim=task.output_dim,
        init_seed=42,
        loss_kind="mse",
        proj_dim=16,
    )

    reg = eval_l4_slds_model_regimes(
        model=model,
        task=task,
        lengths=(16,),
        samples_per_length=16,
        device="cpu",
        batch_size=8,
    )
    ev = evaluate_lengths(
        model=model,
        task=task,
        lengths=(16,),
        batch_size=8,
        samples_per_length=16,
        device="cpu",
    )
    r16 = reg["16"]
    assert abs(r16["mse_second_half"] - ev["16"]) < 1e-5
    for k in ("mse_all", "mse_second_half", "mse_stay"):
        assert math.isfinite(r16[k]) and r16[k] >= 0.0
    assert "mse_switch" in r16 and "mse_reentry_1_3" in r16 and "counts" in r16


def test_exp4_end_to_end_all_phases_resume_partial_and_probe_reuse(tmp_path: Path):
    out_dir = tmp_path / "exp4_smoke"
    t0 = time.time()
    args = parse_args([
        "--dryrun-synthetic",
        "--device", "cpu",
        "--dtype", "bfloat16",
        "--out-dir", str(out_dir),
    ])
    summary = run_exp4(args)
    wall = time.time() - t0
    assert wall < 30.0, f"Exp 4 dryrun took too long: {wall:.2f}s"

    # All 6 phases recorded, all 8 probes, both L4 baselines, all 6 mech suites
    assert summary["meta"]["phases_requested"] == list(ALL_PHASES)
    assert set(summary["baselines"]) == {"l4_slds", "l4_bilinear"}
    assert set(summary["probes"]) == {
        "qwen_0p5b_english_probe",
        "qwen_1p5b_english_probe",
        "qwen_7b_english_probe",
        "qwen_14b_english_probe",
        "qwen_32b_english_probe",
        "gemma4_12b_english_probe",
        "gemma4_31b_english_probe",
        "mistral_shift_english_probe",
    }
    assert set(summary["completed_mech"]) == {
        "c1a_qwen_1p5b_mech",
        "c1a_qwen_32b_mech",
        "l4b_qwen_32b_mech",
        "gemma4_31b_1a_mech",
        "c1a_gemma4_31b_mech",
        "mistral_L15_20_1a_mech",
    }

    # Verify per-model parity, calib_stats, auto_use_stats, and heterogeneous Gemma 4 head_dims
    for tag in ("qwen_0p5b", "qwen_1p5b", "qwen_7b", "qwen_14b", "qwen_32b", "gemma4_12b", "gemma4_31b", "mistral_shift"):
        mmeta = summary["meta"][tag]
        assert mmeta["model_complete"] is True
        assert mmeta["parity_max_abs_diff"] < 1e-4
        assert "calib_stats" in mmeta and "auto_use_stats" in mmeta
        if tag.startswith("gemma4"):
            assert mmeta["parity_layers"] == [4, 5]
        else:
            assert mmeta["parity_layers"] == [0, 1]

    # Explicit docking overrides respected
    assert summary["arms"]["qwen_7b_2hop"]["use_stats_matcher"] is False
    assert summary["arms"]["mistral_L15_20_1a_mid_stats"]["use_stats_matcher"] is True

    # Heterogeneous head_dim=16/32 exercised in Gemma-4-31B mech suites
    for mname in ("gemma4_31b_1a_mech", "c1a_gemma4_31b_mech"):
        hd_list = summary["mech"][mname]["head_dims_per_layer"]
        assert set(hd_list) == {16, 32}, f"Expected heterogeneous head_dims for {mname}, got {hd_list}"

    # Verify Q-proj reduces trainable params relative to full-H adapter
    assert summary["arms"]["qwen_32b_c1a_qproj"]["trainable_params"] < summary["arms"]["qwen_32b_c1a"]["trainable_params"]
    assert summary["arms"]["gemma4_31b_c1a_qproj"]["trainable_params"] < summary["arms"]["gemma4_31b_c1a"]["trainable_params"]

    # Verify automatic regime_eval on ALL L4-A arms (including mt_rope, qproj, row_shuffle, 16L, 15L)
    for arm_name in (
        "l4a_mt_rope_randpos",
        "qwen_0p5b_l4a_slds",
        "qwen_7b_l4a_slds",
        "qwen_32b_l4a_slds",
        "qwen_32b_l4a_qproj",
        "qwen_32b_l4a_row_shuffle",
        "qwen_32b_l4a_16L",
        "gemma4_31b_l4a_15L",
    ):
        reg = summary["arms"][arm_name]["regime_eval"]
        assert "16" in reg
        for rk in ("mse_second_half", "mse_stay", "mse_switch", "mse_reentry_1_3"):
            assert rk in reg["16"]

    # Verify automatic ZS tabular evals saved under evals/zs_{arm_name}_real_tabular.json
    for zs_name in (
        "zs_qwen_0p5b_c1a_real_tabular",
        "zs_qwen_1p5b_c1a_real_tabular",
        "zs_qwen_14b_c1a_real_tabular",
        "zs_qwen_32b_c1a_real_tabular",
        "zs_qwen_32b_c1a_qproj_real_tabular",
        "zs_gemma4_12b_c1a_real_tabular",
        "zs_gemma4_31b_c1a_real_tabular",
        "zs_gemma4_31b_c1a_qproj_real_tabular",
    ):
        assert zs_name in summary["evals"]
        assert set(summary["evals"][zs_name]["datasets"].keys()) == {"cal_housing", "diabetes", "breast_cancer"}

    # 1. Full --resume is a fast no-op (zero files rewritten!)
    arms_dir, evals_dir, mech_dir, probes_dir = (
        out_dir / "arms", out_dir / "evals", out_dir / "mech", out_dir / "probes"
    )
    mt_arms = {p.name: p.stat().st_mtime_ns for p in arms_dir.glob("*.json")}
    mt_evals = {p.name: p.stat().st_mtime_ns for p in evals_dir.glob("*.json")}
    mt_mech = {p.name: p.stat().st_mtime_ns for p in mech_dir.glob("*.json")}
    mt_probes = {p.name: p.stat().st_mtime_ns for p in probes_dir.glob("*.json")}

    t_res = time.time()
    resume_args = parse_args([
        "--dryrun-synthetic",
        "--device", "cpu",
        "--dtype", "bfloat16",
        "--out-dir", str(out_dir),
        "--resume",
    ])
    summary2 = run_exp4(resume_args)
    assert time.time() - t_res < 2.0
    assert summary2["completed_arms_count"] == summary["completed_arms_count"]
    assert {p.name: p.stat().st_mtime_ns for p in arms_dir.glob("*.json")} == mt_arms
    assert {p.name: p.stat().st_mtime_ns for p in evals_dir.glob("*.json")} == mt_evals
    assert {p.name: p.stat().st_mtime_ns for p in mech_dir.glob("*.json")} == mt_mech
    assert {p.name: p.stat().st_mtime_ns for p in probes_dir.glob("*.json")} == mt_probes

    # 2. Partial --resume regenerates ONLY deleted artifacts
    del_arm = arms_dir / "qwen_1p5b_c1c.json"
    del_eval = evals_dir / "zs_qwen_1p5b_c1a_real_tabular.json"
    del_mech = mech_dir / "l4b_qwen_32b_mech.json"
    del_deep = arms_dir / "gemma4_31b_l4b_15L.json"
    for p in (del_arm, del_eval, del_mech, del_deep):
        p.unlink()

    summary3 = run_exp4(resume_args)
    assert summary3["completed_arms_count"] == summary["completed_arms_count"]
    assert del_arm.exists() and del_eval.exists() and del_mech.exists() and del_deep.exists()
    for name, mt in mt_arms.items():
        if name not in (del_arm.name, del_deep.name):
            assert (arms_dir / name).stat().st_mtime_ns == mt
    for name, mt in mt_evals.items():
        if name != del_eval.name:
            assert (evals_dir / name).stat().st_mtime_ns == mt
    for name, mt in mt_mech.items():
        if name != del_mech.name:
            assert (mech_dir / name).stat().st_mtime_ns == mt

    # 3. Verify --exp3-dir probe reuse for qwen_7b and mistral_shift
    exp3_ref = tmp_path / "exp3_ref"
    (exp3_ref / "probes").mkdir(parents=True)
    q7_probe_src = probes_dir / "qwen_7b_english_probe.json"
    ms_probe_src = probes_dir / "mistral_shift_english_probe.json"
    shutil.copy2(q7_probe_src, exp3_ref / "probes" / "qwen_english_probe.json")
    shutil.copy2(ms_probe_src, exp3_ref / "probes" / "mistral_english_probe.json")

    out_reuse = tmp_path / "exp4_reuse"
    reuse_args = parse_args([
        "--dryrun-synthetic",
        "--phases", "4b_qwen_7b_14b,4f_mistral_shift",
        "--exp3-dir", str(exp3_ref),
        "--device", "cpu",
        "--dtype", "bfloat16",
        "--out-dir", str(out_reuse),
    ])
    run_exp4(reuse_args)
    assert (out_reuse / "probes" / "qwen_7b_english_probe.json").read_text() == q7_probe_src.read_text()
    assert (out_reuse / "probes" / "mistral_shift_english_probe.json").read_text() == ms_probe_src.read_text()


def test_exp4_gemma4_31b_archive_bridge_trigger(tmp_path: Path):
    out_dir = tmp_path / "exp4_bridge"
    probes_dir = out_dir / "probes"
    probes_dir.mkdir(parents=True)

    # Plant a synthetic 6L x 4H English probe peaking sharply at L1 (prev) -> L2 (ind),
    # so select_circuit_slice selects core_slice = [1, 2], which does NOT overlap bridge [4, 5]!
    heads = []
    for L in range(6):
        for h in range(4):
            prev_v = 0.90 if (L == 1 and h == 0) else 0.05
            ind_v = 0.90 if (L == 2 and h in (0, 1)) else 0.05
            heads.append({
                "layer": L,
                "head": h,
                "prev_token": prev_v,
                "induction": ind_v,
                "dup_token": 0.05,
                "entropy": 1.0,
            })
    probe_payload = {
        "anchor_id": 1,
        "n_passages_used": 4,
        "repeat_len": 8,
        "layer_indices": list(range(6)),
        "n_heads": 4,
        "num_hidden_layers": 6,
        "heads": heads,
    }
    (probes_dir / "gemma4_31b_english_probe.json").write_text(json.dumps(probe_payload), encoding="utf-8")

    args = parse_args([
        "--dryrun-synthetic",
        "--phases", "4e_gemma4_31b",
        "--device", "cpu",
        "--dtype", "bfloat16",
        "--out-dir", str(out_dir),
    ])
    summary = run_exp4(args)
    gmeta = summary["meta"]["gemma4_31b"]
    assert gmeta["core_slice"] == [1, 2]
    assert gmeta["bridge_triggered"] is True
    assert gmeta["bridge_slice"] == [4, 5]
    assert "gemma4_31b_L25_30_1a" in summary["arms"]
    assert "gemma4_31b_L25_30_c1a" in summary["arms"]
    assert "zs_gemma4_31b_L25_30_c1a_real_tabular" in summary["evals"]


def test_exp4_config_shipped_and_aws_wrapper():
    assert "studies/borrowed_geometry/run_exp4.py" in aws_config.SHIPPED
    assert "mistral_english_probe.json" in aws_exp4_job.EXP3_PROBE_FILES
    assert "qwen_english_probe.json" in aws_exp4_job.EXP3_PROBE_FILES
    assert aws_exp4_job.DEFAULT_PHASES == ",".join(ALL_PHASES)
