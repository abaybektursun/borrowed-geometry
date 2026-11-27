"""Comprehensive fast CPU unit tests for KEYGRAFT v4 EXP-8 (1-Bit & Rank-64 Micro-Router Cascade + Energy-Weighted Holonomy).

Covers all core invariants AND all 5 Gate-2 audit fixes:
  1. Energy-weighted cross-layer holonomy exact planted identities (`1.0` on shared top-r
     highway, exact `1.0` diagonal & `0.0` off-diag on `rank_gt_256_tail_and_nullspace` for
     BOTH square `d_A == d_B` AND rectangular `d_A > d_B` on BOTH donor & recipient sides!)
     plus exact 3-way split (`rank_257_to_Nfit_sampled_tail` vs `exact_zero_variance_nullspace`)
     verified against brute-force fp64 reference.
  2. Odd-even SiLU 1-bit sign cancellation (`< 1e-6` in fp32), exact `0.0`/`-0.0` sign handling,
     and 1-Bit Linearized Contraction Theorem check (`cos > 0.54` at `kappa = 0`, `>= 0.55 * kappa`).
  3. 4-Fold Out-of-Fold `R_joint` eliminating in-sample Procrustes leakage in overparameterized
     regime (`N_fit < d`) + closed-form RRR (`A2`) exact planted recovery (`MSE < 1e-5`), exact
     rank bound (`<= r`), zero-target edge case, and strict zero-leakage from `POOL_TEST`.
  4. Fail-loudly `MicroRouterCascadeHook` (`RuntimeError` on missing `_pending_in`/`_pending_out`),
     hardened `G_EXP8_PARITY` in `float32` & `bfloat16` (A4 non-zero `d_attn` liveness + `0.0`
     off-pos drift, non-vacuous perturbed-`R_noisy` checks for `A1 > A0`, `s_push_override` exact
     half-scaling, `A2` beating `A0` & degrading when `dg` flipped).
  5. Edge-case hygiene (`_stratified_shuffle_cap(..., 0) == []`, donor cache invalidation on
     `n_fit`/`seed`/`absent_screening_mode`), `report_v4` `exp5_dual_pos_2x2` `C01_ans_only`
     rendering, and full 12-arm + 8-viability-arm synthetic dryrun + `--resume` + `--donor-cache`
     + `schema_v4` + `report_v4 --validate` (`native=PASS | envelope=PASS`) round-trip!
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from studies.keygraft import report_v4
from studies.keygraft import run_v4_exp8_micro_router as exp8
from studies.keygraft.dryrun import SyntheticCausalLM
from studies.keygraft.lib.schema_v4 import (
    detect_runner_type,
    normalize_v4_summary_to_envelope,
    validate_envelope,
)
from studies.keygraft.run_phase0 import build_synthetic_tokenizer


# ---------------------------------------------------------------------------
# 1. Fast Energy-Weighted Holonomy: Planted Identities, Rectangular Diag=1.0 & 3-Way Rank Split
# ---------------------------------------------------------------------------


def _make_trace_zero_orth(m: int) -> torch.Tensor:
    """Deterministic orthogonal `m x m` block 90-degree rotation with exact `tr(Q) == 0` (even `m`)."""
    assert m % 2 == 0
    q = torch.zeros((m, m), dtype=torch.float64)
    for i in range(0, m, 2):
        q[i, i + 1] = -1.0
        q[i + 1, i] = 1.0
    return q


def test_energy_weighted_holonomy_planted_highway_rect_diag_one_and_3way_split() -> None:
    """Verify exact `1.0` highway, exact `1.0` diag & `0.0` off-diag on `rank > 256` (square & rect),
    exact 3-way split (`sampled_tail` vs `exact_zero_variance_nullspace`), and exact brute-force match!
    """
    gen = torch.Generator(device="cpu").manual_seed(42)

    # Case A: Square d_A = d_B = 300, r_highway = 256, d_null = 44 (N = 400 > d -> full sampled rank)
    d = 300
    r_cut = 256
    d_null = d - r_cut
    n_samples = 400

    U_basis, _ = torch.linalg.qr(torch.randn((d, d), generator=gen, dtype=torch.float64))
    Q_null = _make_trace_zero_orth(d_null)
    D_rot = torch.eye(d, dtype=torch.float64)
    D_rot[r_cut:, r_cut:] = Q_null
    R0 = torch.eye(d, dtype=torch.float64).float()
    R1 = (U_basis @ D_rot @ U_basis.T).float()

    Z = torch.randn((n_samples, d), generator=gen, dtype=torch.float64)
    Q_z, _ = torch.linalg.qr(Z - Z.mean(dim=0, keepdim=True))
    sigs = torch.cat(
        [
            torch.linspace(20.0, 5.0, r_cut, dtype=torch.float64),
            torch.full((d_null,), 0.05, dtype=torch.float64),
        ]
    )
    X_highway = (Q_z * sigs.unsqueeze(0)) @ U_basis.T
    X_A_f = X_highway.float()
    X_B_0 = (X_highway @ R0.double().T).float()
    X_B_1 = (X_highway @ R1.double().T).float()

    fit_A = [{"h_mid": X_A_f, "d_mlp": X_A_f}, {"h_mid": X_A_f, "d_mlp": X_A_f}]
    fit_B = [{"h_mid": X_B_0, "d_mlp": X_B_0}, {"h_mid": X_B_1, "d_mlp": X_B_1}]

    hol, npz_h = exp8.compute_energy_weighted_holonomy(
        [R0, R1], fit_A, fit_B, R_global=R0, pca_ranks=(64, 256), nullspace_cutoff=256, linalg_device="cpu"
    )
    assert math.isclose(hol["unweighted"]["matrix"][0][1], 256.0 / 300.0, abs_tol=1e-5)

    for sname in ("h_mid", "d_mlp"):
        for side in ("donor_side", "recipient_side"):
            sd = hol["streams"][sname][side]
            assert math.isclose(sd["top_pca"]["64"]["matrix"][0][1], 1.0, abs_tol=1e-5)
            assert math.isclose(sd["top_pca"]["256"]["matrix"][0][1], 1.0, abs_tol=1e-5)
            gt = sd["rank_gt_256_tail_and_nullspace"]
            assert gt["available"] is True
            assert math.isclose(gt["matrix"][0][0], 1.0, abs_tol=1e-6)
            assert math.isclose(gt["matrix"][1][1], 1.0, abs_tol=1e-6)
            assert math.isclose(gt["matrix"][0][1], 0.0, abs_tol=1e-5)
            assert math.isclose(sd["tail_energy_weighted"]["matrix"][0][1], 0.0, abs_tol=1e-5)
            assert sd["energy_weighted"]["matrix"][0][1] > 0.999
            assert sd["exact_zero_variance_nullspace"]["available"] is False

    assert "hol_h_mid_donor_gt256" in npz_h and npz_h["hol_unweighted"].shape == (2, 2)

    # Case B: Rectangular d_A = 320 -> d_B = 280 AND N = 272 < d_B (BOTH sampled_tail & exact_zero_var_nullspace!)
    d_A_r, d_B_r = 320, 280
    r_cut_r = 256
    n_sub = 273  # centered rank = 272 -> sampled_tail = 257..272 (16 dims), exact_zero_var_null = 273..280 (8 dims on B, 48 on A)!
    d_tail_B = d_B_r - r_cut_r  # 24 (16 sampled + 8 exact zero-var, both even!)
    U_A, _ = torch.linalg.qr(torch.randn((d_A_r, d_A_r), generator=gen, dtype=torch.float64))
    U_B, _ = torch.linalg.qr(torch.randn((d_B_r, d_B_r), generator=gen, dtype=torch.float64))
    Q_tail16 = _make_trace_zero_orth(16)
    Q_znull8 = _make_trace_zero_orth(8)

    M0 = torch.zeros((d_B_r, d_A_r), dtype=torch.float64)
    M0[:d_B_r, :d_B_r] = torch.eye(d_B_r, dtype=torch.float64)
    M1 = M0.clone()
    M1[r_cut_r : r_cut_r + 16, r_cut_r : r_cut_r + 16] = Q_tail16
    M1[r_cut_r + 16 : d_B_r, r_cut_r + 16 : d_B_r] = Q_znull8
    R0_r = (U_B @ M0 @ U_A.T).float()
    R1_r = (U_B @ M1 @ U_A.T).float()

    # Construct centered data of exact rank 272 = 256 highway + 16 sampled tail (strictly 0 variance on 273..320!)
    Z_r = torch.randn((n_sub, 272), generator=gen, dtype=torch.float64)
    Z_rc = Z_r - Z_r.mean(dim=0, keepdim=True)
    Q_zr, _ = torch.linalg.qr(Z_rc)  # [273, 272], rank 272
    sigs_r = torch.cat(
        [torch.linspace(15.0, 4.0, r_cut_r, dtype=torch.float64), torch.full((16,), 0.05, dtype=torch.float64)]
    )
    X_A_r = ((Q_zr * sigs_r.unsqueeze(0)) @ U_A[:, :272].T).float()
    X_B_r0 = ((Q_zr * sigs_r.unsqueeze(0)) @ U_B[:, :272].T).float()
    X_B_r1 = ((Q_zr * sigs_r.unsqueeze(0)) @ (U_B @ M1[:, :272]).T).float()

    hol_r, _ = exp8.compute_energy_weighted_holonomy(
        [R0_r, R1_r],
        [{"h_mid": X_A_r, "d_mlp": X_A_r}, {"h_mid": X_A_r, "d_mlp": X_A_r}],
        [{"h_mid": X_B_r0, "d_mlp": X_B_r0}, {"h_mid": X_B_r1, "d_mlp": X_B_r1}],
        pca_ranks=(64, 256),
        nullspace_cutoff=256,
        linalg_device="cpu",
    )
    assert hol_r["d_A"] == d_A_r and hol_r["d_B"] == d_B_r and hol_r["d_min"] == d_B_r
    assert math.isclose(hol_r["unweighted"]["matrix"][0][1], 256.0 / 280.0, abs_tol=1e-5)

    # CRITICAL AUDIT CHECK: BOTH donor-side (d_A=320 > d_B=280) AND recipient-side MUST have diagonal == 1.0000!
    for side in ("donor_side", "recipient_side"):
        sd = hol_r["streams"]["h_mid"][side]
        assert math.isclose(sd["top_pca"]["256"]["matrix"][0][1], 1.0, abs_tol=1e-5)
        assert sd["energy_weighted"]["matrix"][0][1] > 0.999

        gt = sd["rank_gt_256_tail_and_nullspace"]
        assert gt["available"] is True
        assert math.isclose(gt["matrix"][0][0], 1.0, abs_tol=1e-6), f"{side} gt256 diag != 1.0: {gt['matrix'][0][0]}"
        assert math.isclose(gt["matrix"][1][1], 1.0, abs_tol=1e-6), f"{side} gt256 diag != 1.0: {gt['matrix'][1][1]}"
        assert math.isclose(gt["matrix"][0][1], 0.0, abs_tol=1e-5)

        stail = sd["rank_257_to_Nfit_sampled_tail"]
        assert stail["available"] is True
        assert math.isclose(stail["unweighted"]["matrix"][0][0], 1.0, abs_tol=1e-6)
        assert math.isclose(stail["unweighted"]["matrix"][0][1], 0.0, abs_tol=1e-5)
        assert math.isclose(stail["energy_weighted"]["matrix"][0][1], 0.0, abs_tol=1e-5)

        znull = sd["exact_zero_variance_nullspace"]
        assert znull["available"] is True
        assert math.isclose(znull["matrix"][0][0], 1.0, abs_tol=1e-6), f"{side} zero-null diag != 1.0"
        assert math.isclose(znull["matrix"][1][1], 1.0, abs_tol=1e-6)
        assert math.isclose(znull["matrix"][0][1], 0.0, abs_tol=1e-5)

    # Verify Frobenius shortcut matches direct Sigma_A / Sigma_B trace to < 1e-10!
    xc_a = X_A_r.double() - X_A_r.double().mean(dim=0, keepdim=True)
    sig_a = xc_a.T @ xc_a
    direct_a = float(torch.trace(sig_a @ R0_r.double().T @ R1_r.double()).item() / torch.trace(sig_a).item())
    assert math.isclose(hol_r["streams"]["h_mid"]["donor_side"]["energy_weighted"]["matrix"][0][1], direct_a, abs_tol=1e-10)


# ---------------------------------------------------------------------------
# 2. Odd-Even SiLU Sign Cancellation & 1-Bit Linearized Contraction Theorem
# ---------------------------------------------------------------------------


def test_odd_even_silu_sign_cancellation_and_1bit_linearized_contraction() -> None:
    res = exp8.verify_odd_even_silu_sign_cancellation(seed=7)
    assert res["passed"] is True
    assert res["odd_part_max_abs_err_fp32"] < 1e-6
    assert res["even_part_max_abs_err_fp32"] < 1e-6
    assert res["decomp_max_abs_err_fp32"] < 1e-6
    assert res["sign_mag_identity_max_abs_err_fp32"] == 0.0
    assert res["cos_1bit_silu_kappa0_emp"] > 0.54
    assert abs(res["cos_1bit_silu_kappa0_emp"] - 0.5673) < 0.01

    z_edge = torch.tensor([0.0, -0.0, 1e-7, -1e-7], dtype=torch.float32)
    sgn = exp8.sign_1bit_ge0(z_edge)
    assert torch.equal(sgn, torch.tensor([1.0, 1.0, 1.0, -1.0], dtype=torch.float32))

    gen = torch.Generator(device="cpu").manual_seed(99)
    n_mc = 100_000
    for kappa in (0.3, 0.5):
        s_k = math.sqrt(1.0 - kappa * kappa)
        g_o = torch.randn((n_mc,), generator=gen)
        g_h = kappa * g_o + s_k * torch.randn((n_mc,), generator=gen)
        u_o = torch.randn((n_mc,), generator=gen)
        u_h = kappa * u_o + s_k * torch.randn((n_mc,), generator=gen)

        m_ora = F.silu(g_o) * u_o
        m_a0 = F.silu(g_h) * u_h
        m_a1 = F.silu(exp8.apply_1bit_sign_gate(g_h, g_o)) * u_h
        cos_a0 = float(F.cosine_similarity(m_a0.unsqueeze(0), m_ora.unsqueeze(0), dim=-1).item())
        cos_a1 = float(F.cosine_similarity(m_a1.unsqueeze(0), m_ora.unsqueeze(0), dim=-1).item())
        assert abs(cos_a0 - kappa * kappa) < 0.03
        assert cos_a1 >= 0.55 * kappa
        assert cos_a1 > cos_a0 + 0.06


# ---------------------------------------------------------------------------
# 3. 4-Fold OOF `R_joint` Anti-Leakage + Closed-Form RRR (`A2`) Recovery & Rank Bound
# ---------------------------------------------------------------------------


def test_oof_rjoint_eliminates_insample_procrustes_leakage() -> None:
    """In an overparameterized noisy regime (`N_fit=80 < d=96`), in-sample `R_joint` massively
    overfits `kappa_eff` while 4-fold OOF `R_joint` stays unbiased & close to true test correlation!
    """
    gen = torch.Generator(device="cpu").manual_seed(777)
    d = 96
    d_act = 128
    n_fit, n_test = 80, 40
    n_tot = n_fit + n_test

    # Independent random Gaussian Donor & Recipient activations (TRUE out-of-sample alignment == 0!)
    h_in_0_A = torch.randn((n_tot, d), generator=gen)
    h_mid_A = torch.randn((1, n_tot, d), generator=gen)
    w_mlp = {
        "W_gate": torch.randn((d_act, d), generator=gen) / math.sqrt(d),
        "W_up": torch.randn((d_act, d), generator=gen) / math.sqrt(d),
        "W_down": torch.randn((d, d_act), generator=gen) / math.sqrt(d_act),
        "norm_weight": torch.ones(d, dtype=torch.float32),
        "norm_eps": 1e-6,
        "act_name": "silu",
        "b_gate": None,
        "b_up": None,
        "b_down": None,
        "post_ffn_norm_weight": None,
        "post_ffn_norm_eps": None,
    }
    _, _, _, d_mlp_A = exp8.compute_donor_mlp_parts_fp32(h_mid_A[0], w_mlp)
    h_out_A = h_mid_A + d_mlp_A.unsqueeze(0)

    # Recipient B is 100% independent noise (true test correlation == 0!)
    h_in_0_B = torch.randn((n_tot, d), generator=gen)
    h_mid_B = torch.randn((1, n_tot, d), generator=gen)
    d_mlp_B = torch.randn((1, n_tot, d), generator=gen)
    h_out_B = h_mid_B + d_mlp_B

    facts = exp8.make_mixed_len_synthetic_popqa_fixture(n_per_relation=8)[:n_tot]
    fit_f, test_f = facts[:n_fit], facts[n_fit:]
    fmap = {f.fact_id: i for i, f in enumerate(facts)}
    ext_A = {"l_end": 0, "n_layers": 1, "d_model": d, "fid_to_row": fmap, "h_in_0": h_in_0_A, "h_mid": h_mid_A, "h_out": h_out_A}
    ext_B = {"l_end": 0, "n_layers": 1, "d_model": d, "fid_to_row": fmap, "h_in_0": h_in_0_B, "h_mid": h_mid_B, "h_out": h_out_B}

    gp = exp8.compute_exp8_geometry_and_adapters(
        ext_A, ext_B, {0: w_mlp}, fit_f, test_f, l_end=0, adapter_rank=8, n_oof_folds=4, seed=0
    )

    # Naive in-sample Procrustes kappa_eff (leaked!)
    pm_mid_full = gp["maps_by_layer"][0]["R_joint_views"]["h_mid"]
    pm_del_full = gp["maps_by_layer"][0]["R_joint_views"]["d_mlp"]
    x_a_in = pm_mid_full.mu_A + pm_mid_full.s_pull * ((h_mid_B[0, :n_fit] - pm_mid_full.mu_B) @ pm_mid_full.R)
    _, _, _, d_live_in = exp8.compute_donor_mlp_parts_fp32(x_a_in, w_mlp)
    sh_insample = exp8.fit_mmse_shrinkage_scale_fp64(d_live_in, d_mlp_B[0, :n_fit], pm_del_full, d_A_oracle=d_mlp_A[:n_fit])

    sh_oof_live = gp["shrinkage_live_by_layer"][0]
    sh_oof_1bit = gp["shrinkage_1bit_by_layer"][0]
    sh_oof_adp = gp["shrinkage_adapter_by_layer"][0]

    # On independent noise with N=80 < d=96: in-sample Procrustes spuriously inflates kappa_eff (>> 0.15),
    # whereas 4-fold OOF stays honestly near 0 (~0.0) and strictly below in-sample!
    assert sh_insample["kappa_eff"] > 0.15, f"Expected strong in-sample Procrustes overfitting, got {sh_insample['kappa_eff']:.4f}"
    assert sh_oof_live["kappa_eff"] < sh_insample["kappa_eff"] - 0.10
    assert abs(sh_oof_live["kappa_eff"]) < 0.15
    assert math.isfinite(sh_oof_1bit["s_mmse_to_oracle_dA"])
    assert math.isfinite(sh_oof_adp["s_mmse_to_oracle_dA"])


def test_reduced_rank_ridge_planted_recovery_rank_bound_and_zero_leakage() -> None:
    gen = torch.Generator(device="cpu").manual_seed(123)
    n_fit, n_test, d_in, d_out, true_r = 256, 64, 48, 128, 8

    X_fit = torch.randn((n_fit, d_in), generator=gen, dtype=torch.float32)
    X_fit = X_fit - X_fit.mean(dim=0, keepdim=True)
    X_test = torch.randn((n_test, d_in), generator=gen, dtype=torch.float32)

    V_true = torch.randn((d_in, true_r), generator=gen, dtype=torch.float32) * 0.5
    U_true = torch.randn((d_out, true_r), generator=gen, dtype=torch.float32) * 0.5
    b_true = torch.randn((d_out,), generator=gen, dtype=torch.float32) * 0.1
    Y_fit = (X_fit @ V_true) @ U_true.T + b_true.unsqueeze(0)
    Y_test = (X_test @ V_true) @ U_true.T + b_true.unsqueeze(0)

    rrr = exp8.fit_reduced_rank_ridge_adapter(X_fit, Y_fit, rank=16, seed=0, linalg_device="cpu")
    assert rrr["rank_effective"] <= 16
    pred_fit = (X_fit @ rrr["V_r"]) @ rrr["U_r"].T + rrr["bias_g"].unsqueeze(0)
    pred_test = (X_test @ rrr["V_r"]) @ rrr["U_r"].T + rrr["bias_g"].unsqueeze(0)
    assert float(((Y_fit - pred_fit) ** 2).mean().item()) < 1e-5
    assert float(((Y_test - pred_test) ** 2).mean().item()) < 1e-5

    # Exact rank <= r bound on full-rank noisy target
    Y_full = X_fit @ torch.randn((d_in, d_out), generator=gen, dtype=torch.float32) + 0.2 * torch.randn(
        (n_fit, d_out), generator=gen, dtype=torch.float32
    )
    r_cap = 6
    rrr_cap = exp8.fit_reduced_rank_ridge_adapter(X_fit, Y_full, rank=r_cap, seed=1, linalg_device="cpu")
    assert rrr_cap["rank_effective"] <= r_cap
    svals = torch.linalg.svdvals(rrr_cap["V_r"].double() @ rrr_cap["U_r"].double().T)
    assert int((svals > 1e-8 * svals[0]).sum().item()) <= r_cap

    # Zero-target edge case
    rrr_zero = exp8.fit_reduced_rank_ridge_adapter(X_fit, torch.zeros_like(Y_fit), rank=8, seed=0, linalg_device="cpu")
    assert rrr_zero["rank_effective"] == 0 and rrr_zero["V_r"].shape == (d_in, 0)

    # Zero leakage from POOL_TEST into OOF adapters & shrinkage scales
    tok_A = build_synthetic_tokenizer(add_bos=True, vocab_size=2048)
    tok_B = build_synthetic_tokenizer(add_bos=False, vocab_size=2048)
    data_pack = exp8.load_popqa_filtered_exp6(tok_A, tok_B, dryrun_synthetic=True)
    tok_A.vocab_size = max(256, tok_A._next_id + 16)
    tok_B.vocab_size = max(256, tok_B._next_id + 16)
    fit_f = [f for f in data_pack["facts"] if f.split == "POOL_FIT"][:64]
    test_f = [f for f in data_pack["facts"] if f.split == "POOL_TEST"][:16]
    mA = SyntheticCausalLM(vocab_size=tok_A.vocab_size, hidden_size=24, intermediate_size=48, num_layers=3, num_heads=4, seed_tag="leak_A")
    mB = SyntheticCausalLM(vocab_size=tok_B.vocab_size, hidden_size=20, intermediate_size=40, num_layers=3, num_heads=4, seed_tag="leak_B")
    adpA = exp8.inspect_model(mA, warn_on_post_norm=False)
    d_mlps = {l: exp8.extract_dense_mlp_weights_full_fp32(adpA, l) for l in range(2)}
    extA = exp8.extract_multilayer_states_single_pass(mA, tok_A, fit_f + test_f, l_end=1, device=torch.device("cpu"))
    extB = exp8.extract_multilayer_states_single_pass(mB, tok_B, fit_f + test_f, l_end=1, device=torch.device("cpu"))

    gp1 = exp8.compute_exp8_geometry_and_adapters(extA, extB, d_mlps, fit_f, test_f, l_end=1, adapter_rank=8, seed=0)
    extA_p = {**extA, "h_mid": extA["h_mid"].clone(), "h_out": extA["h_out"].clone()}
    extB_p = {**extB, "h_mid": extB["h_mid"].clone(), "h_out": extB["h_out"].clone()}
    for f in test_f:
        extA_p["h_mid"][:, extA_p["fid_to_row"][f.fact_id]] += 50.0
        extB_p["h_out"][:, extB_p["fid_to_row"][f.fact_id]] -= 50.0
    gp2 = exp8.compute_exp8_geometry_and_adapters(extA_p, extB_p, d_mlps, fit_f, test_f, l_end=1, adapter_rank=8, seed=0)

    for l in range(2):
        assert torch.equal(gp1["adapters_by_layer"][l]["V_r"], gp2["adapters_by_layer"][l]["V_r"])
        assert torch.equal(gp1["adapters_by_layer"][l]["U_r"], gp2["adapters_by_layer"][l]["U_r"])
        assert torch.equal(gp1["adapters_by_layer"][l]["bias_g"], gp2["adapters_by_layer"][l]["bias_g"])
        assert torch.equal(gp1["adapters_full3_by_layer"][l]["V_r"], gp2["adapters_full3_by_layer"][l]["V_r"])
        assert torch.equal(gp1["adapters_full3_by_layer"][l]["U_r"], gp2["adapters_full3_by_layer"][l]["U_r"])
        assert torch.equal(gp1["adapters_full3_by_layer"][l]["bias_g"], gp2["adapters_full3_by_layer"][l]["bias_g"])
        assert gp1["shrinkage_live_by_layer"][l]["s_shrink"] == gp2["shrinkage_live_by_layer"][l]["s_shrink"]
        assert gp1["shrinkage_1bit_by_layer"][l]["s_shrink"] == gp2["shrinkage_1bit_by_layer"][l]["s_shrink"]
        assert gp1["shrinkage_adapter_by_layer"][l]["s_shrink"] == gp2["shrinkage_adapter_by_layer"][l]["s_shrink"]


def test_rfull3_eliminates_rjoint_dattn_blindness_for_a4_a5() -> None:
    """Verify Carbon High's physics fix: when `d_attn` lives in a subspace orthogonal to `[h_mid; d_mlp]`
    (or under a shared orthogonal gauge with small `d_attn` variance inside `h_mid`), `R_joint` is blind
    to `d_attn` (`rho_dattn(R_joint) ~ 0`), while `R_full3` retains >= 95% across ALL 3 streams
    (`h_in`, `d_attn`, `d_mlp`) AND `_prepare_donor_oracle_pack` routes `h0_f3`/`da_f3` through `R_full3`!
    """
    gen = torch.Generator(device="cpu").manual_seed(2026)
    d = 32
    d_act = 64
    n_fit, n_test = 160, 48
    n_tot = n_fit + n_test

    # Shared ground-truth orthogonal map Q_true across ALL streams; put aligned h_in/d_mlp energy in dims 0..15,
    # put unaligned h_in residual noise (std=0.25) in dims 16..31 that drowns out d_attn (std=0.05) inside h_mid,
    # while clean d_attn = h_mid - h_in lives cleanly in dims 16..31. Thus R_joint (seeing only [h_mid; d_mlp]) is
    # blind to d_attn (rho_dattn ~ 0), while R_full3 (equal-Frobenius normalized [h_in; d_attn; d_mlp]) locks BOTH!
    Q_true = exp8.sample_haar_orthogonal(d, d, seed="rfull3_Q_true").float()

    h_in_A = torch.zeros((n_tot, d), dtype=torch.float32)
    h_in_A[:, :16] = torch.randn((n_tot, 16), generator=gen) * 2.0
    h_in_A[:, 16:] = torch.randn((n_tot, 16), generator=gen) * 0.25  # unaligned noise in d_attn subspace
    d_attn_A = torch.zeros((n_tot, d), dtype=torch.float32)
    d_attn_A[:, 16:] = torch.randn((n_tot, 16), generator=gen) * 0.05
    h_mid_A = h_in_A + d_attn_A
    d_mlp_A = torch.zeros((n_tot, d), dtype=torch.float32)
    d_mlp_A[:, :16] = torch.randn((n_tot, 16), generator=gen) * 2.0
    h_out_A = h_mid_A + d_mlp_A

    # Recipient B: dims 0..15 of h_in & d_mlp + dims 16..31 of d_attn are aligned by Q_true; dims 16..31 of h_in are independent!
    h_in_B_aligned = torch.zeros((n_tot, d), dtype=torch.float32)
    h_in_B_aligned[:, :16] = h_in_A[:, :16]
    h_in_B_unaligned = torch.zeros((n_tot, d), dtype=torch.float32)
    h_in_B_unaligned[:, 16:] = torch.randn((n_tot, 16), generator=gen) * 0.25
    h_in_B = (h_in_B_aligned + h_in_B_unaligned) @ Q_true.T + 0.02 * torch.randn((n_tot, d), generator=gen)
    d_attn_B = d_attn_A @ Q_true.T + 0.002 * torch.randn((n_tot, d), generator=gen)
    h_mid_B = h_in_B + d_attn_B
    d_mlp_B = d_mlp_A @ Q_true.T + 0.02 * torch.randn((n_tot, d), generator=gen)
    h_out_B = h_mid_B + d_mlp_B

    w_mlp = {
        "W_gate": torch.randn((d_act, d), generator=gen) / math.sqrt(d),
        "W_up": torch.randn((d_act, d), generator=gen) / math.sqrt(d),
        "W_down": torch.randn((d, d_act), generator=gen) / math.sqrt(d_act),
        "norm_weight": torch.ones(d, dtype=torch.float32),
        "norm_eps": 1e-6,
        "act_name": "silu",
        "b_gate": None,
        "b_up": None,
        "b_down": None,
        "post_ffn_norm_weight": None,
        "post_ffn_norm_eps": None,
    }
    facts = exp8.make_mixed_len_synthetic_popqa_fixture(n_per_relation=14)[:n_tot]
    fit_f, test_f = facts[:n_fit], facts[n_fit:]
    fmap = {f.fact_id: i for i, f in enumerate(facts)}
    ext_A = {
        "l_end": 0, "n_layers": 1, "d_model": d, "fid_to_row": fmap,
        "h_in_0": h_in_A, "h_mid": h_mid_A.unsqueeze(0), "h_out": h_out_A.unsqueeze(0),
    }
    ext_B = {
        "l_end": 0, "n_layers": 1, "d_model": d, "fid_to_row": fmap,
        "h_in_0": h_in_B, "h_mid": h_mid_B.unsqueeze(0), "h_out": h_out_B.unsqueeze(0),
    }

    gp = exp8.compute_exp8_geometry_and_adapters(
        ext_A, ext_B, {0: w_mlp}, fit_f, test_f, l_end=0, adapter_rank=8, n_oof_folds=4, seed=0
    )
    l0 = gp["geom_summary"]["by_layer"]["0"]
    rho_j = l0["heldout_centered_cos_R_joint"]["rho_dattn"]
    rho_f3 = l0["heldout_centered_cos_R_full3"]["rho_dattn"]
    ret_f3 = l0["retention_vs_dedicated"]["R_full3"]

    # R_joint is blind to the low-energy orthogonal d_attn subspace, whereas R_full3 recovers >= 95% on ALL 3 streams!
    assert rho_j < 0.35, f"Expected R_joint d_attn blindness (<0.35), got {rho_j:.4f}"
    assert rho_f3 > 0.95, f"Expected R_full3 to recover d_attn (>0.95), got {rho_f3:.4f}"
    for ck in ("kappa_in", "rho_dattn", "kappa_mid", "rho_dmlp"):
        assert ret_f3[ck] is not None and ret_f3[ck] >= 0.95, f"R_full3 retention failed on {ck}: {ret_f3[ck]}"

    # Verify `_prepare_donor_oracle_pack` routes `h0_f3` & `da_f3` strictly via `R_full3_views` (NOT `R_joint_views`!)
    pk = exp8._prepare_donor_oracle_pack(
        ext_A, test_f[:4], {0: w_mlp}, gp["maps_by_layer"], l_end=0, exec_device=torch.device("cpu")
    )
    r_idx = exp8._row_indices_for_facts(ext_A, test_f[:4])
    s0 = exp8.derive_layer_streams(ext_A, 0, r_idx)
    expected_da_f3 = exp8.map_key(s0["d_attn"], gp["maps_by_layer"][0]["R_full3_views"]["d_attn"], mode="push")
    expected_h0_f3 = exp8.map_key(s0["h_in"], gp["maps_by_layer"][0]["R_full3_views"]["h_in"], mode="push")
    wrong_da_j = exp8.map_key(s0["d_attn"], gp["maps_by_layer"][0]["R_joint_views"]["d_attn"], mode="push")
    assert torch.allclose(pk["da_f3"][0], expected_da_f3, atol=1e-6)
    assert torch.allclose(pk["h0_f3"], expected_h0_f3, atol=1e-6)
    assert not torch.allclose(pk["da_f3"][0], wrong_da_j, atol=1e-4)


# ---------------------------------------------------------------------------
# 4. Fail-Loudly Hook Checks & Hardened `G_EXP8_PARITY` (`float32` & `bfloat16`)
# ---------------------------------------------------------------------------


def test_hook_fail_loudly_on_missing_pending_state() -> None:
    """Verify `MicroRouterCascadeHook` NEVER silently no-ops when `_pending_in` or `_pending_out` is missing."""
    model = SyntheticCausalLM(vocab_size=128, hidden_size=16, intermediate_size=32, num_layers=3, num_heads=4, seed_tag="fl")
    adapter = exp8.inspect_model(model, warn_on_post_norm=False)
    self_mlps = {0: exp8.extract_dense_mlp_weights_full_fp32(adapter, 0)}
    eye_pm = exp8.ProcrustesMap(
        R=torch.eye(16), mu_A=torch.zeros(16), mu_B=torch.zeros(16),
        s_pk=1.0, s_pull=1.0, s_push=1.0, d_A=16, d_B=16, n_train=1, rank=16, kind="identity",
    )
    hk = exp8.MicroRouterCascadeHook(
        adapter, [0], mode="live_a0", positions=[1],
        donor_mlps_by_layer=self_mlps, map_mid_by_layer={0: eye_pm}, map_dmlp_by_layer={0: eye_pm},
        inject_donor_attn=True, h_in_0_hat=torch.zeros(1, 16), d_attn_hat_by_layer={0: torch.zeros(1, 16)},
        kv_cache_safe=False,
    )
    # Directly invoking pre_mlp without layer_pre populating _pending_in MUST raise RuntimeError!
    spec0 = adapter.get_layer(0)
    pre_mod = spec0.pre_mlp_norm if spec0.pre_mlp_norm is not None else spec0.mlp_block
    with hk:
        with pytest.raises(RuntimeError, match="missing _pending_in"):
            pre_mod(torch.zeros((1, 4, 16), dtype=torch.float32))
        # Directly invoking layer post-hook with empty _pending_out MUST raise RuntimeError!
        hk._pending_out.clear()
        hk._last_was_kv_skip[0] = False
        with pytest.raises(RuntimeError, match="missing _pending_out"):
            # Trigger only post-hook by calling layer._forward_hooks directly
            for fn in spec0.layer._forward_hooks.values():
                fn(spec0.layer, (), torch.zeros((1, 4, 16), dtype=torch.float32))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_g_exp8_parity_gate_fp32_and_bf16(dtype: torch.dtype) -> None:
    tok = build_synthetic_tokenizer(add_bos=False, vocab_size=2048)
    facts = exp8.make_mixed_len_synthetic_popqa_fixture(n_per_relation=4)[:8]
    for f in facts:
        tok(f.prompts["T0"])
    tok.vocab_size = max(256, tok._next_id + 16)

    model = SyntheticCausalLM(
        vocab_size=tok.vocab_size,
        hidden_size=32,
        intermediate_size=64,
        num_layers=5,
        num_heads=4,
        seed_tag=f"exp8_parity_{dtype}",
    ).to(device="cpu", dtype=dtype)

    rep = exp8.run_g_exp8_parity_gate(
        model,
        tok,
        facts,
        l_end=2,
        device=torch.device("cpu"),
        seed=0,
        run_planted_twin=(dtype == torch.float32),
        linalg_device="cpu",
    )
    assert rep["passed"] is True
    assert rep["observe_only_max_abs_logit_diff"] == 0.0
    assert rep["odd_even_silu_check"]["passed"] is True
    assert rep["a1_eq_a0_matching_signs_max_logit_diff"] < 1e-6
    assert rep["single_layer_off_pos_max_drift"] == 0.0
    assert rep["cascade_pre_subj_off_pos_max_drift"] == 0.0
    # Hardened A4 d_attn liveness + 0.0 off-position drift checks!
    assert rep["a4_dattn_pert_single_liveness_diff"] > 1e-4
    assert rep["a4_dattn_pert_cascade_liveness_diff"] > 1e-4
    assert rep["a4_single_layer_off_pos_max_drift"] == 0.0
    assert rep["a4_cascade_pre_subj_off_pos_max_drift"] == 0.0
    if dtype == torch.float32:
        assert rep["a3_oracle_mlp_ident_max_logit_diff"] < 1e-4
        assert rep["a0_live_self_max_logit_diff"] < 1e-4
        pt = rep["planted_haar_twin"]
        assert pt["passed"] is True
        for aname in ("A0", "A0b", "A1", "A1b", "A2", "A2b", "A3", "A4", "A5"):
            assert pt["arm_max_logit_diffs"][aname] < 2e-3
        # Non-vacuous perturbed R_noisy checks!
        nv = pt["non_vacuous_noisy_R"]
        assert nv["passed"] is True
        assert nv["cos_m_A1"] > nv["cos_m_A0"] + 0.02
        assert nv["gate_mse_A2"] < nv["gate_mse_A0"]
        assert nv["gate_mse_A2_flipped_dg"] > nv["gate_mse_A2"]
        assert nv["live_A2_vs_flipped_max_logit_diff"] > 1e-4
        assert nv["s_push_override_half_scale_max_err"] < 1e-5
    else:
        expected_tol = max(0.15, 0.04 * 3)
        expected_mean_tol = max(0.05, 0.012 * 3)
        assert math.isclose(rep["max_logit_tol"], expected_tol, abs_tol=1e-12)
        assert rep["a0_live_self_max_logit_diff"] < expected_tol
        assert rep["a0_live_self_mean_logit_diff"] < expected_mean_tol


# ---------------------------------------------------------------------------
# 5. Edge Cases (`cap <= 0`, Cache Invalidation, `exp5_dual_pos_2x2`) + End-to-End Dryrun
# ---------------------------------------------------------------------------


def test_edge_case_hygiene_and_exp5_dual_pos_c01_ans_only_report(tmp_path: Path) -> None:
    # (a) _stratified_shuffle_cap with limit <= 0 MUST return [] (never 1 item!)
    facts = exp8.make_mixed_len_synthetic_popqa_fixture(n_per_relation=3)
    assert exp8._stratified_shuffle_cap(facts, 0, "zero_cap") == []
    assert exp8._stratified_shuffle_cap(facts, -3, "neg_cap") == []
    assert len(exp8._stratified_shuffle_cap(facts, 5, "pos_cap")) == 5

    # (b) report_v4 renders `exp5_dual_pos_2x2` including `C01_ans_only` from `arms_all`!
    mock_exp5 = {
        "schema_version": "keygraft_v4_exp5_moe_v1",
        "device": "cpu",
        "dryrun_synthetic": True,
        "elapsed_sec": 1.0,
        "config": {"donor": "A", "recipient": "B", "l_A": 1, "l_B": 1, "n_fit_actual": 10, "n_pairs_evaluated": 4},
        "G_MOE_PARITY": {"passed": True, "max_abs_logit_diff": 0.0},
        "exp5_causal_moe_2x2": {
            "n_pairs": 4,
            "statistics": {
                "all_pairs__clean_no_bcd": {"arms": {"C00": {"mean": 0.25, "n_hits": 1}}},
                "all_pairs__raw": {"arms": {"C00": {"mean": 0.25}}},
                "all_pairs__obj_only": {"arms": {"C00": {"mean": 0.25}}},
            },
        },
        "exp5_dual_pos_2x2": {
            "n_pairs": 4,
            "positions": "[p_subj, t_ans]",
            "statistics": {
                "all_pairs__clean_no_bcd": {
                    "arms": {"C00": {"mean": 0.25, "n_hits": 1}},
                    "arms_all": {
                        "C00": {"mean": 0.25, "n_hits": 1},
                        "C01_dual": {"mean": 0.75, "n_hits": 3},
                        "C01_ans_only": {"mean": 0.50, "n_hits": 2},
                    },
                },
                "all_pairs__raw": {"arms_all": {"C00": {"mean": 0.25}, "C01_dual": {"mean": 0.75}, "C01_ans_only": {"mean": 0.50}}},
                "all_pairs__obj_only": {"arms_all": {"C00": {"mean": 0.25}, "C01_dual": {"mean": 0.75}, "C01_ans_only": {"mean": 0.50}}},
                "continuous_all__delta_logp_step0": {"arms_all": {"C00": {"mean": 0.1}, "C01_dual": {"mean": 1.2}, "C01_ans_only": {"mean": 0.8}}},
            },
        },
        "moe_barrier3_frame_geometry": {},
    }
    md_exp5 = report_v4.render_exp5_moe_report(mock_exp5, tmp_path, top_samples=0)
    assert "EXP-5b: Dual-Position MoE Clamp" in md_exp5
    assert "C01_ans_only" in md_exp5
    assert "C01_dual" in md_exp5


def test_end_to_end_synthetic_dryrun_12arm_cache_invalidation_schema_and_report(tmp_path: Path) -> None:
    out_dir = tmp_path / "exp8_syn_run"
    t0 = time.perf_counter()
    args1 = exp8.parse_args(
        [
            "--dryrun-synthetic",
            "--device",
            "cpu",
            "--dtype",
            "float32",
            "--adapter-rank",
            "16",
            "--out-dir",
            str(out_dir),
        ]
    )
    s1 = exp8.run_exp8_micro_router(args1)
    assert time.perf_counter() - t0 < 30.0

    assert s1["runner_type"] == "exp8_micro_router"
    assert s1["G_EXP8_PARITY"]["passed"] is True
    assert s1["config"]["n_oof_folds"] == 4
    assert s1["viability_h_kg7"]["applicable"] is True
    assert set(s1["viability_h_kg7"]["arms"].keys()) == set(exp8.VIABILITY_ARM_ORDER)

    sum_path = out_dir / "v4_exp8_micro_router_summary.json"
    npz_path = out_dir / "exp8_micro_router_per_fact.npz"
    jsonl_path = out_dir / "samples" / "exp8_micro_router_samples.jsonl"
    prog_path = out_dir / "arms_progress.json"
    donor_pt = out_dir / "stage_donor.pt"
    geom_pt = out_dir / "stage_geom.pt"
    for p in (sum_path, npz_path, jsonl_path, prog_path, donor_pt, geom_pt):
        assert p.is_file(), f"Missing artifact: {p}"

    # Strict `\n`-only JSONL & ALL 12 unconfounded causal arms present
    raw_jsonl = jsonl_path.read_text(encoding="utf-8")
    assert "\r" not in raw_jsonl and "\u2028" not in raw_jsonl and "\u2029" not in raw_jsonl
    rows = [json.loads(ln) for ln in raw_jsonl.split("\n") if ln.strip()]
    assert {r["arm"] for r in rows} == set(exp8.CAUSAL_ARM_ORDER)

    # Verify exact 6-contrast Holm primary family
    hb_fam = s1["exp8_causal_cascade"]["by_template"]["T0"]["holm_bonferroni_primary_family"]["overall"]["family"]
    assert tuple(hb_fam) == exp8.HOLM_PRIMARY_FAMILY

    # Verify strict donor-cache signature invalidation on n_fit, seed, absent_screening_mode!
    cached_d = exp8.load_torch(donor_pt, map_location="cpu")
    base_sig = dict(cached_d["signature"])
    req_t0 = set(list(cached_d["donor_ext_t0"]["fid_to_row"].keys())[:2])
    req_t1 = set(list(cached_d["donor_ext_t1"]["fid_to_row"].keys())[:2])
    hit, why = exp8._try_load_donor_stage_cache(donor_pt, donor_sig=base_sig, required_t0_fids=req_t0, required_t1_fids=req_t1)
    assert hit is not None and why == "ok"
    for bad_k, bad_v in (("n_fit", base_sig["n_fit"] + 1), ("seed", base_sig["seed"] + 99), ("absent_screening_mode", "other_mode")):
        bad_sig = dict(base_sig, **{bad_k: bad_v})
        miss, m_why = exp8._try_load_donor_stage_cache(donor_pt, donor_sig=bad_sig, required_t0_fids=req_t0, required_t1_fids=req_t1)
        assert miss is None and f"{bad_k} mismatch" in m_why

    # Schema & report_v4 --validate
    assert detect_runner_type(s1) == "exp8_micro_router"
    ok_nat, errs_nat = validate_envelope(s1, strict=False)
    assert ok_nat, f"Native schema errors: {errs_nat}"
    env = normalize_v4_summary_to_envelope(s1)
    ok_env, errs_env = validate_envelope(env, strict=False)
    assert ok_env, f"Envelope schema errors: {errs_env}"
    assert "T0::A0b_M2a_live_shrink" in env["arms"]
    assert "T0::A2b_M2a_rank64_shrink" in env["arms"]
    assert "T0::A1b_minus_A0b" in env["contrasts"]
    assert "T0::A2b_minus_A0b" in env["contrasts"]

    md = report_v4.render_report_for_target(out_dir, top_samples=4, validate=True)
    assert "native=`PASS`" in md and "envelope=`PASS`" in md
    assert "12-Arm Unconfounded Micro-Router Cascade" in md
    assert "R_full3^(ℓ)" in md
    assert "A0b_M2a_live_shrink" in md and "A2b_M2a_rank64_shrink" in md

    # `--resume` hits BOTH stage_donor.pt and stage_geom.pt and reproduces exact numbers
    args2 = exp8.parse_args(
        [
            "--dryrun-synthetic",
            "--device",
            "cpu",
            "--dtype",
            "float32",
            "--adapter-rank",
            "16",
            "--resume",
            "--out-dir",
            str(out_dir),
        ]
    )
    s2 = exp8.run_exp8_micro_router(args2)
    assert s2["config"]["donor_cache_hit"] is True
    assert s2["config"]["geom_cache_hit"] is True
    assert math.isclose(
        s2["exp8_causal_cascade"]["by_template"]["T0"]["arms"]["A2_M2a_rank64_gate_adapter"]["overall"]["mean_dlogp"],
        s1["exp8_causal_cascade"]["by_template"]["T0"]["arms"]["A2_M2a_rank64_gate_adapter"]["overall"]["mean_dlogp"],
        abs_tol=1e-6,
    )
