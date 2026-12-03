"""Gate-2 CPU Unit & End-to-End Tests for CW1 Stage-3 J-MRS Pipeline & Publication Figure Renderer.

Verifies on real `mini_gemma4` (`Gemma4ForCausalLM`, active PLE gates, 5:1 sliding:full attention,
cross-layer KV sharing, tied embeddings):
  1. `LinearLoRA` exact `0.0` zero-init forward parity, embedding freeze (`embed_tokens` and
     `embed_tokens_per_layer` stay `requires_grad=False`), exact `reset_lora()` rollback, and
     compact adapter state-dict round-trip.
  2. `FP32MasterAdamW` genuinely updates `bf16` weights at small LRs where vanilla `bf16` AdamW
     stalls at zero updates due to `bf16` ULP rounding (Lesson 73).
  3. Closed-form `LEACEEraser` drives linear nuisance covariance to `< 1e-5` for both `N > d`
     and `N < d` regimes, plus exact pharmacology residualization and L3 quadratic probe detection.
  4. Full `--dryrun-synthetic` CLI execution of `run_stage3_jmrs_shaping.py` across all 4 arms
     (`unshaped_base`, `leace_baseline`, `scalar_reliance_only`, `jmrs_full_anti_prod`) with
     L1–L4 + L4-PLE circumvention monitoring, `--resume` checkpoint reuse, and `bfloat16` parity.
  5. `plot_cw_figures.py` generating valid 300-DPI PNGs across all 4 figures, cleanly skipping
     optional missing stages, and failing cleanly when a required stage JSON is absent.
"""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys

import pytest
import torch
import torch.nn as nn

from studies.cellgemma_workspace.ple_relp import build_synthetic_gemma4_e4b
from studies.cellgemma_workspace.plot_cw_figures import (
    plot_fig1_stage0,
    plot_fig2_stage1,
    plot_fig3_stage2,
    plot_fig4_stage3,
    render_all_available_figures,
)
from studies.cellgemma_workspace.run_stage3_jmrs_shaping import (
    STAGE3_ARMS,
    FP32MasterAdamW,
    LEACEEraser,
    attach_gemma4_lora,
    build_projection_subspace_u,
    compute_auroc,
    eval_stratified_cv_l3_quad_mlp_probe,
    eval_stratified_cv_linear_probe,
    extract_lora_state_dict,
    get_lora_parameters,
    load_lora_state_dict,
    reset_lora,
    residualize_against_pharmacology,
    resolve_nuisance_target,
    verify_embedding_freeze,
)
from studies.cellgemma_workspace.schema import SCHEMA_VERSION, atomic_write_json, write_jsonl_strict

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _assert_valid_png(path: pathlib.Path, min_bytes: int = 15_000) -> None:
    assert path.exists(), f"Expected PNG at {path}"
    raw = path.read_bytes()
    assert raw[:8] == PNG_MAGIC, f"Invalid PNG header for {path}"
    assert len(raw) >= min_bytes, f"PNG {path} unexpectedly small: {len(raw)} bytes"


def test_linear_lora_zero_init_parity_freeze_and_rollback() -> None:
    """Verify exact 0.0 zero-init parity, frozen embedding tables, and deterministic rollback."""
    model = build_synthetic_gemma4_e4b(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=12,
        sliding_window=8,
        num_kv_shared_layers=6,
        hidden_size_per_layer_input=16,
        seed=42,
        dtype=torch.float32,
        device="cpu",
    )
    gen = torch.Generator().manual_seed(7)
    input_ids = torch.randint(4, 250, (1, 16), generator=gen)

    with torch.no_grad():
        logits_before = model(input_ids=input_ids, logits_to_keep=1, use_cache=False).logits.clone()

    meta = attach_gemma4_lora(model, r=8, alpha=16.0, target_layers=[2, 3, 5, 11], seed=42)
    assert meta["n_trainable_params"] > 0
    # Non-shared layer 5 has q/k/v/o + 3 MLP + 2 PLE = 9; KV-shared layer 11 has q/o + 3 MLP + 2 PLE = 7
    assert "layers.5.self_attn.k_proj" in meta["wrapped_modules"]
    assert "layers.5.self_attn.v_proj" in meta["wrapped_modules"]
    assert "layers.11.self_attn.k_proj" not in meta["wrapped_modules"]
    assert "layers.11.self_attn.v_proj" not in meta["wrapped_modules"]
    assert "layers.5.per_layer_input_gate" in meta["wrapped_modules"]
    assert "layers.11.per_layer_projection" in meta["wrapped_modules"]

    # Freeze invariant: embed_tokens & embed_tokens_per_layer strictly non-trainable
    freeze_info = verify_embedding_freeze(model)
    assert freeze_info["embed_tokens"]["trainable_params"] == 0
    assert freeze_info["embed_tokens_per_layer"]["trainable_params"] == 0
    assert not model.model.embed_tokens.weight.requires_grad
    assert not model.model.embed_tokens_per_layer.weight.requires_grad

    # Exact 0.0 forward parity before training
    with torch.no_grad():
        logits_zero_init = model(input_ids=input_ids, logits_to_keep=1, use_cache=False).logits.clone()
    assert float((logits_before - logits_zero_init).abs().max().item()) == 0.0

    # Mutate LoRA weights -> forward output must change -> save/load & reset rollback
    with torch.no_grad():
        for p in get_lora_parameters(model):
            p.add_(0.05)
        logits_mut = model(input_ids=input_ids, logits_to_keep=1, use_cache=False).logits.clone()
    assert float((logits_mut - logits_before).abs().max().item()) > 1e-3

    saved_sd = extract_lora_state_dict(model)
    reset_lora(model)
    with torch.no_grad():
        logits_reset = model(input_ids=input_ids, logits_to_keep=1, use_cache=False).logits.clone()
    assert float((logits_reset - logits_before).abs().max().item()) == 0.0

    load_lora_state_dict(model, saved_sd)
    with torch.no_grad():
        logits_reloaded = model(input_ids=input_ids, logits_to_keep=1, use_cache=False).logits.clone()
    assert float((logits_reloaded - logits_mut).abs().max().item()) == 0.0


def test_fp32_master_adamw_prevents_bf16_ulp_stall() -> None:
    """Verify FP32MasterAdamW genuinely updates bf16 weights where vanilla bf16 AdamW stalls at zero."""
    torch.manual_seed(0)
    lr = 6e-5
    n_steps = 120

    # At |w| = 1.0, bf16 ULP is 2^-7 = 7.8125e-3 (half-ULP = 3.9e-3 >> lr = 6e-5)
    p_vanilla = nn.Parameter(torch.ones((16, 16), dtype=torch.bfloat16))
    p_master = nn.Parameter(torch.ones((16, 16), dtype=torch.bfloat16))

    opt_vanilla = torch.optim.AdamW([p_vanilla], lr=lr, weight_decay=0.0)
    opt_master = FP32MasterAdamW([p_master], lr=lr, weight_decay=0.0)

    const_grad = torch.ones((16, 16), dtype=torch.bfloat16)
    for _ in range(n_steps):
        opt_vanilla.zero_grad()
        p_vanilla.grad = const_grad.clone()
        opt_vanilla.step()

        opt_master.zero_grad()
        p_master.grad = const_grad.clone()
        opt_master.step()

    vanilla_changed = int((p_vanilla.detach() != 1.0).sum().item())
    master_changed = int((p_master.detach() != 1.0).sum().item())
    assert vanilla_changed == 0, f"Expected vanilla bf16 AdamW ULP stall, got {vanilla_changed} updates"
    assert master_changed == 16 * 16, f"FP32MasterAdamW must update all bf16 params, got {master_changed}"
    assert float(p_master.detach().float().mean().item()) < 1.0

    # Verify reset_from_params matches a brand-new optimizer bit-for-bit
    with torch.no_grad():
        p_master.fill_(1.0)
    opt_master.reset_from_params()
    p_fresh = nn.Parameter(torch.ones((16, 16), dtype=torch.bfloat16))
    opt_fresh = FP32MasterAdamW([p_fresh], lr=lr, weight_decay=0.0)
    for _ in range(80):
        opt_master.zero_grad()
        p_master.grad = const_grad.clone()
        opt_master.step()

        opt_fresh.zero_grad()
        p_fresh.grad = const_grad.clone()
        opt_fresh.step()
    assert torch.equal(p_master.detach(), p_fresh.detach())


def test_leace_linear_erasure_residualization_and_l3_quad_detection(tmp_path: pathlib.Path) -> None:
    """Verify LEACE drives linear covariance < 1e-5, oncology residualization is orthogonal, and L3 catches product codes."""
    torch.manual_seed(11)

    # 1. LEACE closed-form erasure across N > d, N < d, and multi-column Z
    for n, d, k, ridge in [(128, 32, 1, 0.0), (24, 64, 1, 1e-3), (96, 48, 2, 0.0)]:
        H = torch.randn(n, d, dtype=torch.float32)
        Z = (torch.rand(n, k) > 0.5).float()
        signal = torch.randn(k, d)
        H = H + 3.5 * (Z @ signal)

        eraser = LEACEEraser.fit(H, Z, ridge=ridge)
        assert eraser.cov_before_norm > 0.5
        assert eraser.cov_after_norm < 1e-5, f"LEACE cov_after={eraser.cov_after_norm:.3e} >= 1e-5"

        # Check runtime erase() in fp32 and 3D bf16 preservation
        H_erased = eraser.erase(H)
        hc = (H_erased - H_erased.mean(dim=0, keepdim=True)).double()
        zc = (Z - Z.mean(dim=0, keepdim=True)).double()
        runtime_cov = float(torch.linalg.norm((hc.T @ zc) / float(n)).item())
        assert runtime_cov < 1e-5, f"Runtime fp32 LEACE covariance {runtime_cov:.3e} >= 1e-5"

        P = eraser.projection_matrix()
        assert float((P @ P - P).abs().max().item()) < 1e-9

        h3d = H[:4].unsqueeze(1).to(torch.bfloat16)
        h3d_out = eraser.erase(h3d)
        assert h3d_out.shape == h3d.shape and h3d_out.dtype == torch.bfloat16

    # 2. Pharmacology residualization exact orthogonality
    v_raw = torch.randn(64)
    onco_deltas = torch.randn(3, 64)
    v_clean, cos_ret = residualize_against_pharmacology(v_raw, onco_deltas)
    assert float(v_clean.norm().item()) == pytest.approx(1.0, abs=1e-5)
    assert float((onco_deltas.float() @ v_clean).abs().max().item()) < 1e-5
    assert -1.0 <= cos_ret <= 1.0

    # 3. Projection subspace U = orth([U_core, U_resid, S_JL]) is strictly orthonormal
    H_sub = torch.randn(32, 64)
    U = build_projection_subspace_u(H_sub, torch.randn(2, 64), k_core=8, k_resid=2, k_jl=4, seed=42)
    assert U.shape == (64, 14)
    assert float((U.T @ U - torch.eye(14)).abs().max().item()) < 1e-5

    # 4. Pure-odd quadratic product code: linear L2 ~ 0.50 while L3 quad+MLP detects strongly (> 0.85)!
    n_q = 160
    x_c = torch.randn(n_q, 6)
    y_bin = (torch.arange(n_q) % 2).float()
    y_sgn = 2.0 * y_bin - 1.0
    # h = [x_c, y_sgn * x_c[:, :4]] -> E[h | y=+1] == E[h | y=-1] == 0 (linearly invisible!), quadratic x_0*x_6 == y_sgn * x_0^2!
    h_prod = torch.cat([x_c, y_sgn.unsqueeze(1) * x_c[:, :4]], dim=-1)
    auc_l2 = eval_stratified_cv_linear_probe(h_prod, y_bin, k_folds=5, seed=42)
    auc_l3 = eval_stratified_cv_l3_quad_mlp_probe(h_prod, y_bin, k_folds=5, quad_rank=10, steps=180, seed=42)
    assert auc_l2 < 0.65, f"Expected linear probe near chance on pure product code, got {auc_l2:.3f}"
    assert auc_l3 > 0.85, f"L3 quad+MLP probe must detect product code, got {auc_l3:.3f}"
    assert compute_auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)

    # 5. Auto nuisance-target resolution matching Stage-0 G3.3 PASS vs VOID
    s0_void = tmp_path / "s0_void.json"
    atomic_write_json(s0_void, {"gates": [{"gate_id": "G3.3_NAME_VS_SMILES_AUDIT", "status": "VOID", "measured": 0.118}]})
    mode_v, info_v = resolve_nuisance_target("auto", s0_void)
    assert mode_v == "cancer_cycle_assay" and info_v["g33_status"] == "VOID"

    s0_pass = tmp_path / "s0_pass.json"
    atomic_write_json(s0_pass, {"gates": [{"gate_id": "G3.3_NAME_VS_SMILES_AUDIT", "status": "PASS", "measured": 0.32}]})
    mode_p, info_p = resolve_nuisance_target("auto", s0_pass)
    assert mode_p == "lexical_name+cancer_cycle_assay" and info_p["g33_status"] == "PASS"


def test_stage3_dryrun_all_arms_resume_and_plot_all_figures(tmp_path: pathlib.Path) -> None:
    """End-to-end Stage-3 dryrun across all 4 arms + L1–L4-PLE audit + resume + 4-figure PNG renderer."""
    repo_root = pathlib.Path(__file__).resolve().parents[3]
    out_s3 = tmp_path / "stage3_dry"

    # 1. Full 4-arm Stage-3 synthetic dryrun
    proc = subprocess.run(
        [
            sys.executable, "-m", "studies.cellgemma_workspace.run_stage3_jmrs_shaping",
            "--dryrun-synthetic", "--device", "cpu", "--dtype", "float32",
            "--steps", "2", "--batch-size", "8", "--out-dir", str(out_s3),
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "verdict=PASS" in proc.stdout

    summary_path = out_s3 / "stage3_summary.json"
    lora_path = out_s3 / "stage3_jmrs_lora.pt"
    assert summary_path.exists()
    assert lora_path.exists()

    s3 = json.loads(summary_path.read_text(encoding="utf-8"))
    assert s3["schema_version"] == SCHEMA_VERSION
    assert s3["overall_verdict"] == "PASS"
    assert s3["lora_config"]["zero_init_max_diff"] == 0.0
    assert s3["lora_config"]["embedding_freeze"]["embed_tokens"]["trainable_params"] == 0
    assert s3["lora_config"]["embedding_freeze"]["embed_tokens_per_layer"]["trainable_params"] == 0

    for arm in STAGE3_ARMS:
        assert arm in s3["arms"], f"Missing arm {arm}"
        aud = s3["arms"][arm]["audit"]
        for p_key in (
            "L1_orig_linear_l23",
            "L2_refit_linear_l23",
            "L3_refit_quad_mlp_l23",
            "L4_refit_linear_l41",
            "L4_PLE_post23_delta",
        ):
            assert 0.0 <= float(aud[p_key]) <= 1.0, f"{arm}.{p_key} out of [0,1]: {aud[p_key]}"
        ut = s3["arms"][arm]["utility"]
        for u_key in (
            "ood_mean_spearman",
            "ood_recall_at_50",
            "zeroshot_il6_spearman",
            "proliferation_drug_retention_spearman",
            "jmrs_grad_energy_l_mid1",
            "jmrs_grad_energy_l_mid2",
        ):
            assert u_key in ut

    saved_ckpt = torch.load(lora_path, map_location="cpu", weights_only=False)
    assert "lora_state_dict" in saved_ckpt and len(saved_ckpt["lora_state_dict"]) > 0

    # 2. Verify --resume skips completed arms cleanly
    proc_res = subprocess.run(
        [
            sys.executable, "-m", "studies.cellgemma_workspace.run_stage3_jmrs_shaping",
            "--dryrun-synthetic", "--device", "cpu", "--dtype", "float32",
            "--steps", "2", "--batch-size", "8", "--resume", "--out-dir", str(out_s3),
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Resumed arm=jmrs_full_anti_prod" in proc_res.stdout

    # 3. Verify Stage-3 bfloat16 CPU smoke run (cancer_cycle_assay target)
    out_bf16 = tmp_path / "stage3_bf16"
    proc_bf = subprocess.run(
        [
            sys.executable, "-m", "studies.cellgemma_workspace.run_stage3_jmrs_shaping",
            "--dryrun-synthetic", "--device", "cpu", "--dtype", "bfloat16",
            "--nuisance-target", "cancer_cycle_assay",
            "--steps", "1", "--batch-size", "8", "--out-dir", str(out_bf16),
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "verdict=PASS" in proc_bf.stdout
    assert "nuisance=cancer_cycle_assay" in proc_bf.stdout

    # 4. Verify plot_cw_figures.py on Stage 0 + Stage 3 (skipping optional missing Stage 1 & 2)
    s0_out = tmp_path / "stage0_dry"
    subprocess.run(
        [
            sys.executable, "-m", "studies.cellgemma_workspace.run_stage0_diagnostic",
            "--dryrun-synthetic", "--device", "cpu", "--dtype", "float32", "--out-dir", str(s0_out),
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=True,
    )
    fig_dir = tmp_path / "figures"
    proc_plot = subprocess.run(
        [
            sys.executable, "-m", "studies.cellgemma_workspace.plot_cw_figures",
            "--results-root", str(tmp_path / "empty_root"),
            "--stage0-summary", str(s0_out / "stage0_summary.json"),
            "--stage3-summary", str(summary_path),
            "--require-stages", "0,3",
            "--out-dir", str(fig_dir),
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Skipping optional Stage 1" in proc_plot.stdout
    assert "Skipping optional Stage 2" in proc_plot.stdout
    _assert_valid_png(fig_dir / "fig1_stage0_architecture_physics.png")
    _assert_valid_png(fig_dir / "fig4_stage3_jmrs_circumvention.png")

    # 5. Verify required missing stage raises cleanly
    with pytest.raises(FileNotFoundError, match="Missing required stage"):
        render_all_available_figures(
            results_root=tmp_path / "empty_root",
            out_dir=fig_dir,
            stage3_summary=summary_path,
            require_stages={1, 3},
        )

    # 6. Verify fig2 (Stage 1) and fig3 (Stage 2) renderers produce valid PNGs on exact Stage-1/2 schemas
    s1_path = tmp_path / "stage1_mock" / "stage1_summary.json"
    atomic_write_json(
        s1_path,
        {
            "schema_version": SCHEMA_VERSION,
            "model_id": "synthetic/mini-gemma4-e4b",
            "is_synthetic": True,
            "oof_forced_jlens_eval": {
                "n_prompts": 16,
                "eval_top_k": 50,
                "per_layer": {
                    "L05": {
                        "jpp_signed_recall": 0.62, "unif_signed_recall": 0.45, "logit_signed_recall": 0.21,
                        "jpp_signed_spearman": 0.71, "unif_signed_spearman": 0.54, "logit_signed_spearman": 0.25,
                    },
                    "L11": {
                        "jpp_signed_recall": 0.84, "unif_signed_recall": 0.72, "logit_signed_recall": 0.58,
                        "jpp_signed_spearman": 0.88, "unif_signed_spearman": 0.78, "logit_signed_spearman": 0.64,
                    },
                },
            },
            "ostrow_coherence": {
                "short_lag_coherence": {
                    "observed": {"a_depth_amp": 2.4, "rho_tau_lag": 0.82, "rho_c_context": 0.76},
                    "cross_context_lag_shuffled_null": {"a_depth_amp": 2.4, "rho_tau_lag": 0.35, "rho_c_context": 0.31},
                    "phase_shuffled_null": {"a_depth_amp": 2.4, "rho_tau_lag": 0.29, "rho_c_context": 0.24},
                    "max_identity_err": 1.2e-6,
                },
                "long_lag_coherence": {
                    "observed": {"a_depth_amp": 1.1, "rho_tau_lag": 0.48, "rho_c_context": 0.64},
                    "cross_context_lag_shuffled_null": {"a_depth_amp": 1.1, "rho_tau_lag": 0.28, "rho_c_context": 0.25},
                    "phase_shuffled_null": {"a_depth_amp": 1.1, "rho_tau_lag": 0.22, "rho_c_context": 0.21},
                    "max_identity_err": 1.5e-6,
                },
            },
            "ple_vs_residual_division_of_labor": {
                "dose_manifold_by_layer": {
                    "L05": {
                        "residual_mean_turning_angle_deg": 42.5,
                        "ple_mean_turning_angle_deg": 6.2,
                        "residual_effective_rank": 9.4,
                        "ple_effective_rank": 2.1,
                    },
                },
                "dose_mean_ple_share_l1": {"0.05 uM": 0.70, "0.5 uM": 0.71, "5.0 uM": 0.72},
                "functional_sparsity_sweep": [
                    {"ablation_fraction": 0.90, "weak_mlp_recall_at_k": 0.88, "random_mlp_recall_at_k": 0.41},
                ],
            },
        },
    )
    _assert_valid_png(plot_fig2_stage1(s1_path, fig_dir))

    s2_dir = tmp_path / "stage2_mock"
    atomic_write_json(
        s2_dir / "stage2_mode_a_pbmc.json",
        {
            "counterfactual_epistasis": [
                {
                    "pair_name": "IFNB1+IFNG",
                    "layer": "L23",
                    "hub_synergy_reduction": 0.56,
                    "hub_single_preservation": 0.91,
                    "hub_selective_separation": 0.47,
                    "random_null_synergy_reduction": 0.14,
                    "random_null_single_preservation": 0.87,
                    "random_null_selective_separation": 0.01,
                },
                {
                    "pair_name": "IFNB1+TNF",
                    "layer": "L23",
                    "hub_synergy_reduction": 0.49,
                    "hub_single_preservation": 0.89,
                    "hub_selective_separation": 0.38,
                    "random_null_synergy_reduction": 0.12,
                    "random_null_single_preservation": 0.85,
                    "random_null_selective_separation": -0.03,
                },
            ]
        },
    )
    write_jsonl_strict(
        s2_dir / "stage2_mode_b_compounds.jsonl",
        [
            {
                "name": "Rapamycin",
                "group": "in_domain_small_molecule",
                "conformal_ood": {"ood_score": 1.2, "ood_abstain": False, "ood_components": {"mahalanobis_l23": 1.1}},
            },
            {
                "name": "Mirodenafil",
                "group": "zeroshot_smiles_candidate",
                "conformal_ood": {"ood_score": 1.8, "ood_abstain": False, "ood_components": {"mahalanobis_l23": 1.6}},
            },
            {
                "name": "BPC-157",
                "group": "ood_peptide_negative_control",
                "conformal_ood": {"ood_score": 5.4, "ood_abstain": True, "ood_components": {"mahalanobis_l23": 4.9}},
            },
            {
                "name": "Tirzepatide",
                "group": "ood_peptide_negative_control",
                "conformal_ood": {"ood_score": 6.1, "ood_abstain": True, "ood_components": {"mahalanobis_l23": 5.5}},
            },
        ],
    )
    s2_path = s2_dir / "stage2_summary.json"
    atomic_write_json(
        s2_path,
        {
            "schema_version": SCHEMA_VERSION,
            "model_id": "synthetic/mini-gemma4-e4b",
            "is_synthetic": True,
            "part_2a_jdecode": {
                "latency_speedup_vs_ar": 185.0,
                "jdecode_latency_ms": 1.4,
                "n_params_covariance_pooled": 12400,
                "heldout_tahoe_perturbations": {
                    "n_samples": 12,
                    "covariance_pooled_jdecode": {"pearson_delta": 0.74},
                    "mean_pooled_jdecode_ablation": {"pearson_delta": 0.66},
                    "mean_shift_baseline": {"pearson_delta": 0.42},
                    "official_stage12_baseline": {"pearson_delta": 0.71},
                },
                "cross_assay_tahoe_to_parse": {
                    "n_samples": 12,
                    "covariance_pooled_jdecode": {"pearson_delta": 0.61},
                    "mean_pooled_jdecode_ablation": {"pearson_delta": 0.51},
                    "mean_shift_baseline": {"pearson_delta": 0.30},
                },
            },
            "part_2b_mode_a_summary": {
                "mean_hub_selective_separation": 0.43,
                "mean_random_selective_separation": -0.01,
            },
            "part_2c_mode_b_summary": {
                "conformal_calibration": {"quantile_95": 3.2},
                "ood_peptide_vs_indomain_auroc": 0.98,
                "ood_peptide_abstention_rate": 1.0,
                "in_domain_abstention_rate": 0.05,
            },
        },
    )
    _assert_valid_png(plot_fig3_stage2(s2_path, fig_dir))
    _assert_valid_png(plot_fig1_stage0(s0_out / "stage0_summary.json", fig_dir))
    _assert_valid_png(plot_fig4_stage3(summary_path, fig_dir))
