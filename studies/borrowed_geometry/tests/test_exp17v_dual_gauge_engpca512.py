"""Gate-2 CPU unit tests for Exp 17V v2 (Confound-Free Within-Subspace End-to-End Dual-Gauge Flight)."""
from __future__ import annotations

import json
from pathlib import Path

import torch

from studies.borrowed_geometry.experiments.exp17v_dual_gauge_engpca512 import (
    compute_top_k_pca_basis,
    fit_o_k_procrustes_map,
    main as exp17v_main,
    orth_rotation_similarity_by_k,
    subspace_energy_fraction,
    train_both_sides_subspace_bus,
)
from studies.borrowed_geometry.lib.exp9_compiler import CompilerConfig, FrozenCompilerSlice, TinyCompilerLM


def test_pca_basis_orthonormality_and_both_sides_subspace_lock() -> None:
    torch.manual_seed(0)
    H = torch.randn(32, 16, 48)
    U, mu, var_exp = compute_top_k_pca_basis(H, k=16)
    assert U.shape == (48, 16)
    assert torch.allclose(U.T @ U, torch.eye(16, dtype=torch.float64), atol=1e-10)
    assert 0.0 < var_exp <= 1.0

    Z_in = torch.randn(64, 16) @ U.float().T
    assert abs(subspace_energy_fraction(Z_in, U) - 1.0) < 1e-6

    cfg = CompilerConfig(
        n_layers=2, hidden_size=48, n_heads=4, head_dim=12, ffn_size=96,
        vocab_size=64, max_seq_len=64, rope_theta=10000.0, tie_word_embeddings=True,
    )
    sl = FrozenCompilerSlice(TinyCompilerLM(cfg), start=0, end=1, compute_dtype=torch.float32, zero_mlp=True)
    w_bus, meta = train_both_sides_subspace_bus(
        sl, U, U, steps=4, batch_size=8, seq_len=16, device=torch.device("cpu"), seed=42, label="unit",
    )
    assert meta["entry_orth_leak"] < 1e-5
    x = w_bus(torch.randn(16, 32))
    proj = (x @ U.float()) @ U.float().T
    assert float((x - proj).norm() / x.norm()) < 1e-5


def test_ok_procrustes_exact_recovery_and_rotation_similarity() -> None:
    torch.manual_seed(7)
    d_t, d_s, k = 32, 24, 10
    Ut, _ = torch.linalg.qr(torch.randn(d_t, k, dtype=torch.float64))
    Us, _ = torch.linalg.qr(torch.randn(d_s, k, dtype=torch.float64))
    R_true, _ = torch.linalg.qr(torch.randn(k, k, dtype=torch.float64))
    C_tr = torch.randn(200, k, dtype=torch.float64)
    C_te = torch.randn(80, k, dtype=torch.float64)
    H_t_tr, H_s_tr = C_tr @ Ut.T, (C_tr @ R_true) @ Us.T
    H_t_te, H_s_te = C_te @ Ut.T, (C_te @ R_true) @ Us.T

    g = fit_o_k_procrustes_map(H_t_tr, H_s_tr, Ut, Us, X_test=H_t_te, Y_test=H_s_te)
    assert g["test_r2_ols"] > 0.99999
    assert g["test_r2_iso"] > 0.99999
    assert abs(g["s_ols"] - 1.0) < 1e-5
    assert abs(g["s_iso"] - 1.0) < 1e-5

    sim_same = orth_rotation_similarity_by_k(g["R_k"], g["R_k"], k_list=(4, 10))
    assert abs(sim_same["k10"]["trace_cos"] - 1.0) < 1e-6


def test_exp17v_v2_dry_end_to_end(tmp_path: Path) -> None:
    rc = exp17v_main(["--out-dir", str(tmp_path), "--device", "cpu", "--dry"])
    assert rc == 0
    s = json.loads((tmp_path / "summary.json").read_text())
    assert s["experiment"] == "exp17v_v2_dual_gauge_engpca512_e2e"
    assert s["subspace_containment"]["bus_src_entry_leak"] < 1e-5
    assert s["subspace_containment"]["decoder_src_exit_leak"] < 1e-5
    assert "arm0_self_twin" in s["arms_quad2d"]
    for aname in (
        "arm1_R_PK_attn_e2e",
        "arm2_R_PK_intact_e2e",
        "arm3_hybrid_R_PK_in_plus_R_TT_out",
        "arm4_R_TT_e2e",
    ):
        assert aname in s["arms_quad2d"]
        for smode in ("ols", "iso"):
            assert "post_shock_rmse" in s["arms_quad2d"][aname][smode]
            assert "torque_mse_post" in s["arms_quad2d"][aname][smode]
    assert "arm5_haar_rand_e2e" in s
    assert "arm6_rowshuffle_tgt_e2e" in s
    assert s["verdict"] in (
        "VOID",
        "OUTCOME_A_SINGLE_UNIFIED_GAUGE",
        "OUTCOME_B_OUTPUT_DUAL_GAUGE",
        "OUTCOME_C_INPUT_DUAL_GAUGE",
        "PARTIAL_INTERMEDIATE",
    )
