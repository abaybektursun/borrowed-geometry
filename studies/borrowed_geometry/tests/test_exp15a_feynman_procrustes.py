"""Unit and smoke tests for Experiment 15A (Feynman v2, Plato's Key Procrustes, & Lie-Trotter Contact Switch)."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import pytest
import torch

from studies.borrowed_geometry.experiments.exp15a_feynman_procrustes import main as exp15a_main
from studies.borrowed_geometry.lib.backbones import ScalarRMSMatcher
from studies.borrowed_geometry.lib.exp13_depth_tropical import (
    ElasticBilliardsTask,
    StickSlipFrictionTask,
)
from studies.borrowed_geometry.lib.exp15a_feynman_procrustes import (
    FEYNMAN_V2_SLOTS,
    LieTrotterContactSwitchModel,
    build_feynman_v2_operator,
    build_row_shuffle_feynman_v2,
    evaluate_procrustes_vs_ridge_stitch,
    fit_platos_key_procrustes_gauge,
    measure_contact_gate_selectivity,
    verify_feynman_v2_lag1_sharpness,
)
from studies.borrowed_geometry.lib.tasks import InContextLinearRegressionTask
from studies.borrowed_geometry.lib.transfer import LinearTransferModel, TrainConfig, train_transfer


# ---------------------------------------------------------------------------
# 1. Feynman v2 Structural, Lag-1 Sharpness, Slot Orthogonality & C1a Signal
# ---------------------------------------------------------------------------

def test_feynman_v2_size_zero_mlp_and_lag1_sharpness() -> None:
    op = build_feynman_v2_operator(
        d_model=256, n_layers=4, n_heads=8, head_dim=32, compute_dtype=torch.bfloat16
    )
    assert op.mlp_param_count() == 0
    assert op.state_dict_mb() < 2.1, f"Expected < 2.1 MB in bf16, got {op.state_dict_mb():.4f} MB"
    assert op.layer_rope_thetas == (16.0, 1e6, 1e6, 1e6)

    # Verify crisp Dirac lag-1 shift at L=64
    lag1 = verify_feynman_v2_lag1_sharpness(op, seq_len=64)
    assert lag1["mean_p_prev"] > 0.95, f"Expected mean_p_prev > 0.95, got {lag1['mean_p_prev']:.4f}"
    assert lag1["min_p_prev"] > 0.90, f"Expected min_p_prev > 0.90, got {lag1['min_p_prev']:.4f}"

    # Verify input-invariance through an UNTRAINED LinearTransferModel on C1a!
    from studies.borrowed_geometry.lib.backbones import _build_rope_from_positions

    task_c1a = InContextLinearRegressionTask(d=4, noise_std=0.05)
    m_untrained = LinearTransferModel(
        op,
        task_c1a.input_dim,
        task_c1a.output_dim,
        loss_kind="mse",
        stats_matcher=ScalarRMSMatcher(1.0),
        init_seed=123,
        pre_readout_rmsnorm=True,
    ).eval()
    batch_c1a = task_c1a.sample(batch_size=8, length=32, seed=404)
    with torch.no_grad():
        h_in = m_untrained.input_enc(batch_c1a.inputs.float())
        if m_untrained.stats_matcher is not None:
            h_in = m_untrained.stats_matcher(h_in)
        h_in = h_in.to(dtype=op.compute_dtype)
        B, T, _ = h_in.shape
        pos_ids = torch.arange(T).unsqueeze(0).expand(B, -1)
        cos, sin = _build_rope_from_positions(pos_ids, op.head_dim, op.layer_rope_thetas[0])
        _, attn_w = op.layers[0](h_in, cos, sin, is_causal=True, return_attn_weights=True)
        t_idx = torch.arange(1, T)
        p_prev_c1a = attn_w[:, 0, t_idx, t_idx - 1].float()
        mean_p_prev_c1a = float(p_prev_c1a.mean().item())
        assert mean_p_prev_c1a > 0.95, (
            f"Expected untrained LinearTransferModel C1a mean_p_prev > 0.95, got {mean_p_prev_c1a:.4f}"
        )

    # Verify sub_slice preserves per-layer rope_theta
    s0 = op.sub_slice(0, 1)
    s1 = op.sub_slice(2, 3)
    assert s0.layer_rope_thetas == (16.0, 1e6)
    assert s1.layer_rope_thetas == (1e6, 1e6)


def test_feynman_v2_zero_slot_aliasing() -> None:
    op = build_feynman_v2_operator(
        d_model=256, n_layers=4, n_heads=8, head_dim=32, compute_dtype=torch.float32
    )
    U = op._slot_basis
    assert U is not None
    hd = op.head_dim
    slots = [U[:, s * hd : (s + 1) * hd].double() for s in range(8)]

    expected_writes = {
        0: {FEYNMAN_V2_SLOTS["lag1_key_slot"], FEYNMAN_V2_SLOTS["ema_slot"]},
        1: {FEYNMAN_V2_SLOTS["fock_l1_slot"]},
        2: {FEYNMAN_V2_SLOTS["fock_l2_slot"]},
        3: {FEYNMAN_V2_SLOTS["fock_l3_slot"]},
    }
    read_only = {
        FEYNMAN_V2_SLOTS["key_slot"],
        FEYNMAN_V2_SLOTS["val_slot"],
        FEYNMAN_V2_SLOTS["anchor_slot"],
    }

    for li, layer in enumerate(op.layers):
        Wo = layer.o_proj.weight.detach().double()  # [d_model, d_model]
        for s_idx, S in enumerate(slots):
            proj_norm = float((S.T @ Wo).abs().max().item())
            if s_idx in expected_writes[li]:
                assert proj_norm > 1e-3, f"Layer {li} should write to slot {s_idx}, got {proj_norm}"
            else:
                assert proj_norm < 1e-6, (
                    f"Slot aliasing detected: Layer {li} wrote {proj_norm:.2e} into slot {s_idx}"
                )
            if s_idx in read_only:
                assert proj_norm < 1e-6, f"Layer {li} polluted read-only slot {s_idx}: {proj_norm:.2e}"


def test_feynman_v2_beats_row_shuffle_on_c1a_cpu() -> None:
    op = build_feynman_v2_operator(
        d_model=128, n_layers=4, n_heads=8, head_dim=16, compute_dtype=torch.float32, seed=42
    )
    rs = build_row_shuffle_feynman_v2(op, seed=43)
    task = InContextLinearRegressionTask(d=4, noise_std=0.05)

    cfg = TrainConfig(
        seed=15001,
        total_steps=120,
        batch_size=32,
        lr=3e-3,
        warmup_steps=10,
        train_min_len=8,
        train_max_len=16,
        eval_lengths=(16,),
        eval_every=60,
        eval_samples_per_length=32,
        eval_batch_size=32,
        log_every=120,
        loss_kind="mse",
    )

    m_feyn = LinearTransferModel(
        op, task.input_dim, task.output_dim, loss_kind="mse",
        stats_matcher=ScalarRMSMatcher(1.0), init_seed=42, pre_readout_rmsnorm=True,
    )
    m_rs = LinearTransferModel(
        rs, task.input_dim, task.output_dim, loss_kind="mse",
        stats_matcher=ScalarRMSMatcher(1.0), init_seed=42, pre_readout_rmsnorm=True,
    )

    out_feyn = train_transfer(m_feyn, task, cfg, device="cpu", verbose=False)
    out_rs = train_transfer(m_rs, task, cfg, device="cpu", verbose=False)

    mse_feyn = out_feyn["final_eval"]["16"]
    mse_rs = out_rs["final_eval"]["16"]
    assert mse_feyn < mse_rs, f"Expected Feynman v2 ({mse_feyn:.4f}) < RowShuffle ({mse_rs:.4f}) on C1a"


# ---------------------------------------------------------------------------
# 2. Plato's Key Orthogonal Procrustes + Uniform Scale & Stitching
# ---------------------------------------------------------------------------

def test_platos_key_procrustes_recovers_exact_rotation_and_scale() -> None:
    gen = torch.Generator().manual_seed(15002)
    N, D = 256, 32
    H_src = torch.randn((N, D), generator=gen, dtype=torch.float64) + 1.7

    # Construct exact orthogonal matrix R_true in O(D), uniform scale s_true, and shift
    Q, _ = torch.linalg.qr(torch.randn((D, D), generator=gen, dtype=torch.float64))
    s_true = 2.75
    shift_true = torch.randn((D,), generator=gen, dtype=torch.float64) * 3.0
    H_tgt = s_true * (H_src @ Q) + shift_true

    fit = fit_platos_key_procrustes_gauge(H_src.float(), H_tgt.float())
    assert abs(fit["scale"] - s_true) < 1e-5, f"Scale error: {fit['scale']} vs {s_true}"
    r_err = float((fit["R"] - Q).abs().max().item())
    assert r_err < 1e-5, f"Rotation recovery error {r_err:.2e} >= 1e-5"

    # Check orthogonality R^T R = I
    orth_err = float((fit["R"].T @ fit["R"] - torch.eye(D, dtype=torch.float64)).abs().max().item())
    assert orth_err < 1e-5

    # Check exact reconstruction via S, b
    pred = torch.nn.functional.linear(H_src.float(), fit["S"], fit["b"])
    rec_err = float((pred - H_tgt.float()).abs().max().item())
    assert rec_err < 1e-4, f"Reconstruction error {rec_err:.2e} >= 1e-4"

    # Also test unequal dimensions D_src < D_tgt (32 -> 48, exact isometric embedding)
    D_big = 48
    Q_big, _ = torch.linalg.qr(torch.randn((D_big, D_big), generator=gen, dtype=torch.float64))
    R_iso = Q_big[:D, :]  # [D, D_big], R_iso @ R_iso^T = I_D
    H_tgt_big = s_true * (H_src @ R_iso) + 0.5
    fit_big = fit_platos_key_procrustes_gauge(H_src.float(), H_tgt_big.float())
    assert abs(fit_big["scale"] - s_true) < 1e-5
    pred_big = torch.nn.functional.linear(H_src.float(), fit_big["S"], fit_big["b"])
    assert float((pred_big - H_tgt_big.float()).abs().max().item()) < 1e-4

    # Also test unequal dimensions D_src > D_tgt (48 -> 32, exact partial isometry without scale shrinkage!)
    # Use full-rank isotropic centered H_src_big (X_c^T X_c = I_48) so all 16 discarded dims carry
    # full unit variance (where the old ||X_c||_F^2 denominator would shrink scale to 32/48 = 0.667,
    # while ||X_c @ R||_F^2 recovers exact scale == 1.0 and max_err < 1e-5!).
    raw_big = torch.randn((N, D_big), generator=gen, dtype=torch.float64)
    raw_big = raw_big - raw_big.mean(dim=0, keepdim=True)
    Q_data, _ = torch.linalg.qr(raw_big)  # [N, D_big], orthonormal columns with zero mean
    Q_data = Q_data - Q_data.mean(dim=0, keepdim=True)
    Q_data, _ = torch.linalg.qr(Q_data)
    H_src_big = Q_data * math.sqrt(float(N)) - 0.8
    R_proj = Q_big[:, :D]  # [D_big, D], R_proj^T @ R_proj = I_D
    H_tgt_proj = 1.0 * (H_src_big @ R_proj) + shift_true
    fit_proj = fit_platos_key_procrustes_gauge(H_src_big.float(), H_tgt_proj.float())
    assert abs(fit_proj["scale"] - 1.0) < 1e-5, f"D_src > D_tgt scale shrinkage: {fit_proj['scale']}"
    pred_proj = torch.nn.functional.linear(H_src_big.float(), fit_proj["S"], fit_proj["b"])
    proj_err = float((pred_proj - H_tgt_proj.float()).abs().max().item())
    assert proj_err < 1e-5, f"D_src > D_tgt reconstruction error {proj_err:.2e} >= 1e-5"


def test_evaluate_procrustes_vs_ridge_stitch_smoke() -> None:
    op_a = build_feynman_v2_operator(
        d_model=64, n_layers=4, n_heads=8, head_dim=8, compute_dtype=torch.float32, seed=10
    )
    op_b = build_feynman_v2_operator(
        d_model=64, n_layers=4, n_heads=8, head_dim=8, compute_dtype=torch.float32, seed=20
    )
    task = InContextLinearRegressionTask(d=4, noise_std=0.05)
    m_a = LinearTransferModel(op_a, task.input_dim, task.output_dim, loss_kind="mse", init_seed=1)
    m_b = LinearTransferModel(op_b, task.input_dim, task.output_dim, loss_kind="mse", init_seed=2)

    res = evaluate_procrustes_vs_ridge_stitch(
        model_a=m_a,
        model_b=m_b,
        task=task,
        split_a=2,
        split_b=2,
        cal_length=8,
        test_length=16,
        n_cal=8,
        n_test=8,
        n_perm=3,
        device="cpu",
        batch_size=4,
    )
    for dkey in ("a_to_b", "b_to_a"):
        for mkey in ("ridge", "procrustes"):
            blk = res[dkey][mkey]
            assert math.isfinite(blk["stitched"]["metric"])
            assert len(blk["permutation_null"]["metrics"]) == 3
            assert math.isfinite(blk["permutation_null"]["mean"])
            assert math.isfinite(blk["permutation_null"]["std"])
            assert math.isfinite(blk["permutation_null"]["z_score"])


# ---------------------------------------------------------------------------
# 3. Lie-Trotter Sparse-Gated Contact Switch & Gate Selectivity
# ---------------------------------------------------------------------------

def test_lie_trotter_zero_backbone_grad_and_gate_selectivity() -> None:
    bb = build_feynman_v2_operator(
        d_model=64, n_layers=4, n_heads=8, head_dim=8, compute_dtype=torch.float32, seed=7
    )
    task_b = ElasticBilliardsTask(aux_points=32, pool_size=0)
    model = LieTrotterContactSwitchModel(
        bb,
        input_dim=task_b.input_dim,
        output_dim=task_b.output_dim,
        loss_kind="mse",
        d_ff=16,
        lambda_gate=0.02,
        gate_init_bias=-3.0,
        init_seed=15003,
    )

    batch = task_b.sample(batch_size=4, length=12, seed=99)
    loss, metrics = model.compute_loss(batch)
    assert math.isfinite(float(loss.item()))
    # Initial gate should be sigmoid(-3.0) ~= 0.04742587
    expected_g0 = 1.0 / (1.0 + math.exp(3.0))
    assert abs(metrics["mean_gate"] - expected_g0) < 1e-4

    loss.backward()
    # Strictly 0 gradients on frozen attention backbone
    for p in model.backbone.parameters():
        assert not p.requires_grad
        assert p.grad is None

    # Non-zero gradients on gate and SwiGLU parameters
    gate_grads = [sw.gate_linear.bias.grad for sw in model.contact_switches]
    assert all(g is not None and float(g.abs().sum().item()) > 0.0 for g in gate_grads)
    mlp_grads = [sw.down_proj.weight.grad for sw in model.contact_switches]
    assert all(g is not None and float(g.abs().sum().item()) > 0.0 for g in mlp_grads)

    # Measure contact gate selectivity on both t1_billiards and t2_friction
    sel_b = measure_contact_gate_selectivity(
        model, task_b, length=24, n_episodes=16, device="cpu", batch_size=8
    )
    assert sel_b["contact_selectivity_ratio"] is not None
    assert math.isfinite(sel_b["contact_selectivity_ratio"])
    assert sel_b["n_discontinuity_steps"] > 0 and sel_b["n_smooth_steps"] > 0

    task_f = StickSlipFrictionTask(aux_points=32, pool_size=0)
    model_f = LieTrotterContactSwitchModel(
        bb,
        input_dim=task_f.input_dim,
        output_dim=task_f.output_dim,
        loss_kind="mse",
        d_ff=16,
        lambda_gate=0.02,
        gate_init_bias=-3.0,
        init_seed=15004,
    )
    sel_f = measure_contact_gate_selectivity(
        model_f, task_f, length=24, n_episodes=16, device="cpu", batch_size=8
    )
    assert sel_f["contact_selectivity_ratio"] is not None
    assert math.isfinite(sel_f["contact_selectivity_ratio"])


# ---------------------------------------------------------------------------
# 4. End-to-End Dry Run of exp15a_feynman_procrustes.py
# ---------------------------------------------------------------------------

def test_exp15a_cli_dry_end_to_end(tmp_path: Path) -> None:
    out_dir = tmp_path / "exp15a_dry"
    rc = exp15a_main(
        [
            "--out-dir",
            str(out_dir),
            "--device",
            "cpu",
            "--dtype",
            "float32",
            "--phases",
            "feynman_v2",
            "procrustes",
            "lie_trotter",
            "--dry",
            "--no-evict",
        ]
    )
    assert rc == 0
    summary_path = out_dir / "summary.json"
    assert summary_path.is_file()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["status"] == "completed"
    assert set(summary["phases"].keys()) == {"feynman_v2", "procrustes", "lie_trotter"}
    assert summary["phases"]["feynman_v2"]["operator"]["lag1_sharpness"]["mean_p_prev"] > 0.95
    assert set(summary["phases"]["procrustes"]["pairs"].keys()) == {
        "feynman_v2_vs_qwen25_7b",
        "feynman_v2_vs_qwen3_30b",
        "qwen3_30b_vs_qwen25_7b",
    }
    assert set(summary["phases"]["lie_trotter"]["tasks"].keys()) == {
        "p2",
        "t1_billiards",
        "t2_friction",
    }
