"""Comprehensive CPU unit & end-to-end tests for KEYGRAFT Wave v8 EXP-9B (`run_v8_exp9b_pareto.py`).

Covers every mathematical invariant and confound guard:
  1. Bidirectional holonomy self-trace `== 1.0000` on rectangular (`d_A > d_B` AND `d_A < d_B`)
     and square matrices across EVERY matrix (`unweighted`, `energy_weighted`, `top64`, `top256`,
     `rank_gt_256_tail_and_nullspace`, `rank_257_to_Nfit_sampled_tail`, `exact_zero_variance_nullspace`)
     on BOTH `donor_side` & `recipient_side`, plus planted directional forward/backward time-arrow
     asymmetry and exact persistence of all 8 required summary keys.
  2. `alpha = 0.0` bit-exact `0.00e+00` parity (`blend` & `add`) on Dense & MoE, `parse_alpha_grid`
     deduplication of `0.0` to `base`, and bit-exact `(blend, alpha=1.0)` parity with `EXP-8`
     `MicroRouterCascadeHook` (`A0`/`A1`) & `OracleMultiLayerMlpCascadeHook` (`A3`) for BOTH
     `s_push` and `s_shrink` (confirming `mu_b_d` is never scaled by `s_shrink` and `add` never
     double-multiplies `s_push` or double-adds `mu_b_d`).
  3. Exact `add` vs `blend` `s_shrink` Double-Reversal Theorem check on calibrated synthetic
     Anisotropic-Fisher loss (exact quadratic + softmax KL check: `KL(blend, shrink) > KL(blend, push)`,
     `KL(add, shrink) <= 0.33 * KL(add, push)`, `KL(add, 0.50) <= 0.50 * KL(blend, 0.50)`, and `16x`
     `alpha^2` scaling).
  4. Strict 4-fold OOF anti-leakage for `shrinkage_live`, `shrinkage_1bit`, `shrinkage_oracle`,
     1-pass layerwise write-novelty `tau_l`, and 2-pass base-entropy `tau_H` (zero leakage from
     `POOL_TEST`), plus live 1-pass & 2-pass selective gate parity (`0.00e+00` diff).
  5. Paired sign-flip permutation p-values (exact & 10,000-draw MC + cluster anti-duplication) and
     Durkalski (2003) answer-clustered McNemar (exact reduction to standard McNemar at size-1
     clusters + anti-inflation on 50-duplicate single cluster).
  6. Hardened `G_EXP9B_PARITY` gate on Dense `fp32` AND MoE `bf16` (confirming Confound #6 fix:
     no crash on `spec.dense_mlp is None`!).
  7. Full end-to-end synthetic CLI runs for Dense `fp32` (including `--resume`, `--donor-cache`,
     strict JSON with zero NaN/Inf, complete viability NPZ arrays, and absent+viability JSONL)
     AND MoE `bf16`!
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from studies.keygraft import run_v4_exp6_cascade as exp6
from studies.keygraft import run_v4_exp8_micro_router as exp8
from studies.keygraft import run_v8_exp9b_pareto as exp9b
from studies.keygraft.dryrun import SyntheticCausalLM
from studies.keygraft.lib.align import ProcrustesMap
from studies.keygraft.lib.models import inspect_model
from studies.keygraft.run_phase0 import build_synthetic_tokenizer


# ---------------------------------------------------------------------------
# 1. Bidirectional Holonomy: Rectangular & Square Diag == 1.0000 + Time-Arrow
# ---------------------------------------------------------------------------


def _make_trace_zero_orth(m: int) -> torch.Tensor:
    assert m % 2 == 0
    q = torch.zeros((m, m), dtype=torch.float64)
    for i in range(0, m, 2):
        q[i, i + 1] = -1.0
        q[i + 1, i] = 1.0
    return q


@pytest.mark.parametrize(
    "d_A,d_B,n_sub",
    [
        (300, 300, 273),  # Square with 0-var nullspace (272 sampled rank -> 28 0-var dims)
        (320, 280, 273),  # Rectangular d_A > d_B (like Llama->Qwen2.5 & Qwen2.5->OLMoE!)
        (280, 320, 273),  # Rectangular d_A < d_B (expansion case)
    ],
)
def test_bidirectional_holonomy_exact_diag_one_and_asymmetric_time_arrow(
    d_A: int, d_B: int, n_sub: int
) -> None:
    """Verify exact `1.0000` diagonal self-trace normalization on EVERY matrix (square & both
    rectangular orientations, donor & recipient sides), plus planted forward/backward asymmetry!
    """
    gen = torch.Generator(device="cpu").manual_seed(1000 + d_A + d_B)
    r_cut = 256
    k_samp = n_sub - 1  # 272 -> 16 sampled tail dims + >= 8 zero-var nullspace dims

    U_A, _ = torch.linalg.qr(torch.randn((d_A, d_A), generator=gen, dtype=torch.float64))
    U_B, _ = torch.linalg.qr(torch.randn((d_B, d_B), generator=gen, dtype=torch.float64))
    d_min = min(d_A, d_B)

    # Layer 0 -> Layer 1: keep dims 0..63 aligned, rotate dims 64..127 by 90 deg (trace 0)
    M0 = torch.zeros((d_B, d_A), dtype=torch.float64)
    M0[:d_min, :d_min] = torch.eye(d_min, dtype=torch.float64)
    M1 = M0.clone()
    M1[64:128, 64:128] = _make_trace_zero_orth(64)
    M1[r_cut:k_samp, r_cut:k_samp] = _make_trace_zero_orth(k_samp - r_cut)
    R0 = (U_B @ M0 @ U_A.T).float()
    R1 = (U_B @ M1 @ U_A.T).float()

    # Construct asymmetric layer covariances to create deliberate forward != backward holonomy!
    # At Layer 0: top-64 lives strictly in the ALIGNED dims 0..63 -> H[0, 1] (forward) ~= 1.0!
    # At Layer 1: top-64 lives strictly in the ROTATED dims 64..127 -> H[1, 0] (backward) ~= 0.0!
    Z = torch.randn((n_sub, k_samp), generator=gen, dtype=torch.float64)
    Zc = Z - Z.mean(dim=0, keepdim=True)
    Qz, _ = torch.linalg.qr(Zc)  # [n_sub, k_samp]

    sigs_l0 = torch.full((k_samp,), 0.2, dtype=torch.float64)
    sigs_l0[:64] = torch.linspace(20.0, 10.0, 64, dtype=torch.float64)
    sigs_l0[64:r_cut] = torch.linspace(2.0, 1.0, r_cut - 64, dtype=torch.float64)

    sigs_l1 = torch.full((k_samp,), 0.2, dtype=torch.float64)
    sigs_l1[64:128] = torch.linspace(20.0, 10.0, 64, dtype=torch.float64)
    sigs_l1[:64] = torch.linspace(2.0, 1.0, 64, dtype=torch.float64)
    sigs_l1[128:r_cut] = torch.linspace(1.5, 0.8, r_cut - 128, dtype=torch.float64)

    X_A_0 = ((Qz * sigs_l0.unsqueeze(0)) @ U_A[:, :k_samp].T).float()
    X_A_1 = ((Qz * sigs_l1.unsqueeze(0)) @ U_A[:, :k_samp].T).float()
    X_B_0 = ((Qz * sigs_l0.unsqueeze(0)) @ (U_B @ M0[:, :k_samp]).T).float()
    X_B_1 = ((Qz * sigs_l1.unsqueeze(0)) @ (U_B @ M1[:, :k_samp]).T).float()

    hol, npz_h = exp9b.compute_bidirectional_holonomy(
        [R0, R1],
        [{"h_mid": X_A_0, "d_mlp": X_A_0}, {"h_mid": X_A_1, "d_mlp": X_A_1}],
        [{"h_mid": X_B_0, "d_mlp": X_B_0}, {"h_mid": X_B_1, "d_mlp": X_B_1}],
        R_global=R0,
        pca_ranks=(64, 256),
        nullspace_cutoff=256,
        linalg_device="cpu",
    )

    req_keys = (
        "mean_adjacent_forward",
        "mean_adjacent_backward",
        "fwd_minus_bwd_adjacent",
        "fwd_over_bwd_adjacent_ratio",
        "l0_to_lend",
        "lend_to_l0",
        "zero_var_dim",
        "sampled_rank",
    )
    for k in req_keys:
        assert k in hol["unweighted"], f"Missing key {k} in unweighted holonomy"
    assert math.isclose(hol["unweighted"]["diag_mean"], 1.0, abs_tol=1e-6)

    for sname in ("h_mid", "d_mlp"):
        for side, d_side in (("donor_side", d_A), ("recipient_side", d_B)):
            sd = hol["streams"][sname][side]
            assert sd["sampled_rank"] == k_samp
            assert sd["zero_var_dim"] == d_side - k_samp

            blocks = [
                sd["energy_weighted"],
                sd["top_pca"]["64"],
                sd["top_pca"]["256"],
                sd["rank_gt_256_tail_and_nullspace"],
                sd["rank_257_to_Nfit_sampled_tail"]["unweighted"],
                sd["rank_257_to_Nfit_sampled_tail"]["energy_weighted"],
                sd["exact_zero_variance_nullspace"],
            ]
            for blk in blocks:
                assert blk is not None
                for k in req_keys:
                    assert k in blk, f"Missing key {k} in {sname}/{side}"
                assert blk["sampled_rank"] == k_samp
                assert blk["zero_var_dim"] == d_side - k_samp
                mat = blk["matrix"]
                assert math.isclose(mat[0][0], 1.0, abs_tol=1e-6), f"{sname}/{side} diag[0] != 1.0: {mat[0][0]}"
                assert math.isclose(mat[1][1], 1.0, abs_tol=1e-6), f"{sname}/{side} diag[1] != 1.0: {mat[1][1]}"

            # Planted forward vs backward directional time-arrow asymmetry on top-64!
            t64 = sd["top_pca"]["64"]
            assert t64["mean_adjacent_forward"] > 0.99
            assert abs(t64["mean_adjacent_backward"]) < 1e-4
            assert t64["fwd_minus_bwd_adjacent"] > 0.99
            assert t64["fwd_over_bwd_adjacent_ratio"] > 5000.0
            assert math.isclose(t64["l0_to_lend"], t64["mean_adjacent_forward"], abs_tol=1e-12)
            assert math.isclose(t64["lend_to_l0"], t64["mean_adjacent_backward"], abs_tol=1e-12)

    assert "hol_h_mid_donor_energy" in npz_h and npz_h["hol_h_mid_donor_energy"].shape == (2, 2)


# ---------------------------------------------------------------------------
# 2. Alpha Grid Deduplication, `alpha=0.0` Exact `0.0` & `(blend, 1.0)` == EXP-8 Parity
# ---------------------------------------------------------------------------


def test_alpha_grid_deduplication_and_hook_exact_exp8_parity() -> None:
    alphas = exp9b.parse_alpha_grid("0.0, 0.10, 0.25, 0.50, 1.00, 0.25, 0.00")
    assert alphas == (0.10, 0.25, 0.50, 1.00)
    causal_arms, viab_arms, meta = exp9b.build_exp9b_arm_catalog(alphas)
    assert len(causal_arms) == 3 + 24 + 15 + 5  # 47 exact deduplicated arms
    assert len(viab_arms) == 1 + 24 + 15 + 5  # 45 exact viability arms
    assert "base" in causal_arms and "A0_blend_push_000" not in causal_arms
    assert "A3_gate_sel_ent_a100" in causal_arms and "A3_gate_sel_ent_a100" in viab_arms
    assert meta["A3_gate_sel_ent_a100"]["source_arm"] == "A3_blend_push_100"

    # Build tiny Dense donor + Dense recipient to test exact bit-for-bit parity vs EXP-8 hooks
    d_A, d_B = 24, 20
    mA = SyntheticCausalLM(vocab_size=64, hidden_size=d_A, intermediate_size=48, num_layers=3, num_heads=4, seed_tag="p_A").float()
    mB = SyntheticCausalLM(vocab_size=64, hidden_size=d_B, intermediate_size=40, num_layers=3, num_heads=4, seed_tag="p_B").float()
    adpA = inspect_model(mA, warn_on_post_norm=False)
    adpB = inspect_model(mB, warn_on_post_norm=False)
    donor_mlps = {l: exp8.extract_dense_mlp_weights_full_fp32(adpA, l) for l in range(2)}

    gen = torch.Generator(device="cpu").manual_seed(11)
    u, _, vh = torch.linalg.svd(torch.randn((d_B, d_A), generator=gen), full_matrices=False)
    R_mat = (u @ vh).float()
    pm_mid = ProcrustesMap(
        R=R_mat, mu_A=torch.randn((d_A,), generator=gen) * 0.2, mu_B=torch.randn((d_B,), generator=gen) * 0.2,
        s_pk=1.1, s_pull=0.93, s_push=1.18, d_A=d_A, d_B=d_B, n_train=10, rank=d_B, kind="test_mid",
    )
    pm_del = ProcrustesMap(
        R=R_mat, mu_A=torch.randn((d_A,), generator=gen) * 0.3, mu_B=torch.randn((d_B,), generator=gen) * 0.3,
        s_pk=1.2, s_pull=0.88, s_push=1.27, d_A=d_A, d_B=d_B, n_train=10, rank=d_B, kind="test_del",
    )
    map_mid_l = {0: pm_mid, 1: pm_mid}
    map_del_l = {0: pm_del, 1: pm_del}
    s_sh = {0: 0.31, 1: 0.24}

    inp = torch.tensor([[3, 7, 11, 15, 19]], dtype=torch.long)
    p_subj = 2
    lg_base = mB(input_ids=inp).logits[0, -1].float()

    # 1. Exact `alpha = 0.0` == `0.0` diff for `blend` & `add` across `A0`, `A1`, `A3`
    d_mlp_A = {0: torch.randn((1, d_A), generator=gen), 1: torch.randn((1, d_A), generator=gen)}
    g_signs = {
        0: exp8.sign_1bit_ge0(torch.randn((1, 48), generator=gen)),
        1: exp8.sign_1bit_ge0(torch.randn((1, 48), generator=gen)),
    }
    for op in ("blend", "add"):
        for mode, extra in (
            ("live_a0", {"donor_mlps_by_layer": donor_mlps, "map_mid_by_layer": map_mid_l}),
            ("1bit_sign", {"donor_mlps_by_layer": donor_mlps, "map_mid_by_layer": map_mid_l, "oracle_gate_sign_by_layer": g_signs}),
            ("oracle_a3", {"oracle_d_mlp_A_by_layer": d_mlp_A}),
        ):
            with exp9b.ParetoGraftCascadeHook(
                adpB, [0, 1], mode=mode, graft_op=op, alpha=0.0, positions=[p_subj],
                map_dmlp_by_layer=map_del_l, kv_cache_safe=False, **extra,
            ):
                lg_z = mB(input_ids=inp).logits[0, -1].float()
            assert float((lg_z - lg_base).abs().max().item()) == 0.0

    # 2. Bit-exact `(blend, alpha=1.0)` parity vs EXP-8 hooks for BOTH `s_push` AND `s_shrink`!
    for s_ov in (None, s_sh):
        # A0
        with exp9b.ParetoGraftCascadeHook(
            adpB, [0, 1], mode="live_a0", graft_op="blend", alpha=1.0, positions=[p_subj],
            donor_mlps_by_layer=donor_mlps, map_mid_by_layer=map_mid_l, map_dmlp_by_layer=map_del_l,
            s_eff_override_by_layer=s_ov, kv_cache_safe=False,
        ):
            lg_9b_a0 = mB(input_ids=inp).logits[0, -1].float()
        with exp8.MicroRouterCascadeHook(
            adpB, [0, 1], mode="live_a0", positions=[p_subj],
            donor_mlps_by_layer=donor_mlps, map_mid_by_layer=map_mid_l, map_dmlp_by_layer=map_del_l,
            s_push_override_by_layer=s_ov, kv_cache_safe=False,
        ):
            lg_8_a0 = mB(input_ids=inp).logits[0, -1].float()
        assert float((lg_9b_a0 - lg_8_a0).abs().max().item()) == 0.0

        # A1
        with exp9b.ParetoGraftCascadeHook(
            adpB, [0, 1], mode="1bit_sign", graft_op="blend", alpha=1.0, positions=[p_subj],
            donor_mlps_by_layer=donor_mlps, map_mid_by_layer=map_mid_l, map_dmlp_by_layer=map_del_l,
            oracle_gate_sign_by_layer=g_signs, s_eff_override_by_layer=s_ov, kv_cache_safe=False,
        ):
            lg_9b_a1 = mB(input_ids=inp).logits[0, -1].float()
        with exp8.MicroRouterCascadeHook(
            adpB, [0, 1], mode="1bit_sign", positions=[p_subj],
            donor_mlps_by_layer=donor_mlps, map_mid_by_layer=map_mid_l, map_dmlp_by_layer=map_del_l,
            oracle_gate_sign_by_layer=g_signs, s_push_override_by_layer=s_ov, kv_cache_safe=False,
        ):
            lg_8_a1 = mB(input_ids=inp).logits[0, -1].float()
        assert float((lg_9b_a1 - lg_8_a1).abs().max().item()) == 0.0

    # A3 (s_push) vs EXP-8 `OracleMultiLayerMlpCascadeHook`
    dm_pushed = {l: exp9b.map_key(d_mlp_A[l], pm_del, mode="push") for l in (0, 1)}
    with exp9b.ParetoGraftCascadeHook(
        adpB, [0, 1], mode="oracle_a3", graft_op="blend", alpha=1.0, positions=[p_subj],
        map_dmlp_by_layer=map_del_l, oracle_d_mlp_A_by_layer=d_mlp_A, kv_cache_safe=False,
    ):
        lg_9b_a3 = mB(input_ids=inp).logits[0, -1].float()
    with exp6.OracleMultiLayerMlpCascadeHook(
        adpB, [0, 1], d_mlp_hat_by_layer=dm_pushed, positions=[p_subj], kv_cache_safe=False,
    ):
        lg_8_a3 = mB(input_ids=inp).logits[0, -1].float()
    assert float((lg_9b_a3 - lg_8_a3).abs().max().item()) < 1e-6


# ---------------------------------------------------------------------------
# 3. Exact `add` vs `blend` `s_shrink` Double-Reversal on Calibrated Synthetic Fisher Loss
# ---------------------------------------------------------------------------


def test_add_vs_blend_s_shrink_double_reversal_on_anisotropic_fisher() -> None:
    """Verify §1.2.2 Double-Reversal Theorem on BOTH exact anisotropic Fisher quadratic AND
    finite-vocab softmax KL(p_base || p_alpha) using the exact canonical `blend` vs `add` hook math!
    """
    gen = torch.Generator(device="cpu").manual_seed(2026)
    d = 64
    n_samples = 400
    kappa = 0.28
    gamma_perp = 0.15  # < 1 - (1 + kappa)^(-2) ~= 0.39 -> shrinkage MUST worsen `blend` & slash `add`!
    assert gamma_perp < 1.0 - (1.0 + kappa) ** (-2)

    # Generate recipient centered writes `y_B` and correlated donor writes `v` with exact cosine `kappa`
    # and unit norm ratio `beta_push = 1.0` (`s_push = 1.0`, so OOF MMSE `s_shrink ~= kappa`)
    y_B = torch.randn((n_samples, d), generator=gen, dtype=torch.float64)
    y_B = y_B / torch.linalg.norm(y_B, dim=-1, keepdim=True)
    e_raw = torch.randn((n_samples, d), generator=gen, dtype=torch.float64)
    e_perp = e_raw - (e_raw * y_B).sum(dim=-1, keepdim=True) * y_B
    e_perp = e_perp / torch.linalg.norm(e_perp, dim=-1, keepdim=True)
    v = kappa * y_B + math.sqrt(1.0 - kappa * kappa) * e_perp
    mu_B = torch.randn((d,), generator=gen, dtype=torch.float64) * 0.5
    d_B_live = mu_B + y_B

    sh = exp8.fit_mmse_shrinkage_from_centered_fp64(v, y_B, s_push_dmlp=1.0)
    s_push = 1.0
    s_shrink = sh["s_shrink"]
    assert abs(s_shrink - kappa) < 0.03

    # Exact anisotropic Fisher KL per fact: factual curvature along `y_B` = lambda_par, orthogonal = gamma_perp * lambda_par
    lam_par = 3.0

    def _fisher_kl(op: str, alpha: float, s_eff: float) -> np.ndarray:
        if op == "blend":
            d_new = (1.0 - alpha) * d_B_live + alpha * (mu_B + s_eff * v)
        else:
            d_new = d_B_live + (alpha * s_eff) * v
        delta = d_new - d_B_live
        par_comp = (delta * y_B).sum(dim=-1)
        perp_sq = (delta * delta).sum(dim=-1) - par_comp * par_comp
        return (0.5 * lam_par * (par_comp * par_comp + gamma_perp * perp_sq)).numpy()

    kl_blend_push_100 = _fisher_kl("blend", 1.00, s_push)
    kl_blend_sh_100 = _fisher_kl("blend", 1.00, s_shrink)
    kl_blend_push_050 = _fisher_kl("blend", 0.50, s_push)
    kl_add_push_100 = _fisher_kl("add", 1.00, s_push)
    kl_add_sh_100 = _fisher_kl("add", 1.00, s_shrink)
    kl_add_push_050 = _fisher_kl("add", 0.50, s_push)
    kl_add_sh_050 = _fisher_kl("add", 0.50, s_shrink)
    kl_add_push_025 = _fisher_kl("add", 0.25, s_push)

    # 1. Exact 16x alpha^2 scaling (`0.25^2 / 1.00^2 == 1/16`)
    assert math.isclose(kl_add_push_025.mean() / kl_add_push_100.mean(), 1.0 / 16.0, rel_tol=1e-6)

    # 2. Pure-Additive Dominance at matched alpha (`KL(add) <= 0.50 * KL(blend)`)
    assert kl_add_push_050.mean() <= 0.50 * kl_blend_push_050.mean()
    pm_dom = exp9b.paired_sign_flip_permutation_test(kl_add_push_050, kl_blend_push_050, n_perm=5000, seed=1)
    assert pm_dom["diff"] < 0.0 and pm_dom["p_value"] < 0.001

    # 3. EXACT DOUBLE-REVERSAL THEOREM:
    #    (a) In `blend`: `s_shrink` WORSENS KL (`KL_shrink > KL_push`)!
    assert kl_blend_sh_100.mean() > kl_blend_push_100.mean() + 0.05
    #    (b) In `add`: `s_shrink` SLASHES KL by `kappa^2` (`<= 0.15x`, well below `0.33x`)!
    ratio_add_100 = kl_add_sh_100.mean() / kl_add_push_100.mean()
    ratio_add_050 = kl_add_sh_050.mean() / kl_add_push_050.mean()
    assert math.isclose(ratio_add_100, s_shrink * s_shrink, rel_tol=1e-6)
    assert ratio_add_100 < 0.15 and ratio_add_050 < 0.15
    pm_rev = exp9b.paired_sign_flip_permutation_test(kl_add_sh_100, kl_add_push_100, n_perm=5000, seed=2)
    assert pm_rev["diff"] < 0.0 and pm_rev["p_value"] < 0.001


# ---------------------------------------------------------------------------
# 4. Zero-Leakage 4-Fold OOF Calibration (`s_shrink_ora`, 1-Pass & 2-Pass `A_gate_sel`)
# ---------------------------------------------------------------------------


def test_oof_oracle_shrinkage_and_selective_gates_zero_test_leakage() -> None:
    # (a) Overparameterized noisy regime (`N_fit=64 < d=80`): OOF `s_shrink_oracle` avoids in-sample inflation!
    gen = torch.Generator(device="cpu").manual_seed(321)
    d, d_act = 80, 96
    n_fit, n_test = 64, 24
    n_tot = n_fit + n_test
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
    h_mid_A = torch.randn((1, n_tot, d), generator=gen)
    _, _, _, d_mlp_A = exp8.compute_donor_mlp_parts_fp32(h_mid_A[0], w_mlp)
    ext_A = {
        "l_end": 0, "n_layers": 1, "d_model": d,
        "h_in_0": torch.randn((n_tot, d), generator=gen),
        "h_mid": h_mid_A, "h_out": h_mid_A + d_mlp_A.unsqueeze(0),
    }
    h_mid_B = torch.randn((1, n_tot, d), generator=gen)
    d_mlp_B = torch.randn((1, n_tot, d), generator=gen)
    ext_B = {
        "l_end": 0, "n_layers": 1, "d_model": d,
        "h_in_0": torch.randn((n_tot, d), generator=gen),
        "h_mid": h_mid_B, "h_out": h_mid_B + d_mlp_B,
    }
    facts = exp6.make_mixed_len_synthetic_popqa_fixture(n_per_relation=6)[:n_tot]
    fit_f, test_f = facts[:n_fit], facts[n_fit:]
    fmap = {f.fact_id: i for i, f in enumerate(facts)}
    ext_A["fid_to_row"] = fmap
    ext_B["fid_to_row"] = fmap

    gp1 = exp9b.compute_exp9b_geometry_and_calibration(
        ext_A, ext_B, {0: w_mlp}, fit_f, test_f, l_end=0, gate_sel_quantile=0.80, n_oof_folds=4, seed=0
    )
    # In-sample Procrustes leaks strongly when N_fit < d, whereas 4-fold OOF `shrinkage_oracle` stays near 0!
    pm_del = gp1["maps_by_layer"][0]["R_joint_views"]["d_mlp"]
    sh_in_ora = exp8.fit_mmse_shrinkage_scale_fp64(d_mlp_A[:n_fit], d_mlp_B[0, :n_fit], pm_del)
    sh_oof_ora = gp1["shrinkage_oracle_by_layer"][0]
    assert sh_in_ora["kappa_eff"] > 0.20
    assert sh_oof_ora["kappa_eff"] < sh_in_ora["kappa_eff"] - 0.15
    assert abs(sh_oof_ora["kappa_eff"]) < 0.15

    # (b) Massive perturbation on `POOL_TEST` MUST leave ALL OOF scales & `tau_l` BIT-IDENTICAL!
    ext_A_p = {**ext_A, "h_mid": ext_A["h_mid"].clone(), "h_out": ext_A["h_out"].clone()}
    ext_B_p = {**ext_B, "h_mid": ext_B["h_mid"].clone(), "h_out": ext_B["h_out"].clone()}
    for f in test_f:
        ext_A_p["h_mid"][:, fmap[f.fact_id]] += 100.0
        ext_B_p["h_out"][:, fmap[f.fact_id]] -= 100.0
    gp2 = exp9b.compute_exp9b_geometry_and_calibration(
        ext_A_p, ext_B_p, {0: w_mlp}, fit_f, test_f, l_end=0, gate_sel_quantile=0.80, n_oof_folds=4, seed=0
    )
    assert gp1["shrinkage_live_by_layer"][0]["s_shrink"] == gp2["shrinkage_live_by_layer"][0]["s_shrink"]
    assert gp1["shrinkage_1bit_by_layer"][0]["s_shrink"] == gp2["shrinkage_1bit_by_layer"][0]["s_shrink"]
    assert gp1["shrinkage_oracle_by_layer"][0]["s_shrink"] == gp2["shrinkage_oracle_by_layer"][0]["s_shrink"]
    assert gp1["novelty_gate_cal"]["tau_live_by_layer"][0] == gp2["novelty_gate_cal"]["tau_live_by_layer"][0]
    assert gp1["novelty_gate_cal"]["tau_oracle_by_layer"][0] == gp2["novelty_gate_cal"]["tau_oracle_by_layer"][0]

    # (c) 2-pass base-entropy gate composition exact masking (`KL=0` on skipped rows, `source` on fired rows!)
    base_rows = [{"fact_id": f"f{i}", "arm": "base", "clean_no_bcd": 1, "logp_norm": -1.0} for i in range(4)]
    src_rows = [{"fact_id": f"f{i}", "arm": "A3_add_push_050", "clean_no_bcd": 0, "logp_norm": -0.2} for i in range(4)]
    h_base = np.array([0.5, 1.5, 2.5, 0.8], dtype=np.float64)
    base_lp = F.log_softmax(torch.zeros((4, 8)), dim=-1)
    src_lp = F.log_softmax(torch.arange(8, dtype=torch.float32).unsqueeze(0).expand(4, -1), dim=-1)
    g_rows, g_lp, g_tel = exp9b.compose_2pass_entropy_gate_arm(
        "A3_gate_sel_ent", "A3_add_push_050", base_rows, src_rows, h_base, tau_H=1.0,
        base_step0_lp=base_lp, source_step0_lp=src_lp,
    )
    assert g_lp is not None
    assert g_tel["n_fired"] == 2 and math.isclose(g_tel["fire_rate"], 0.5)
    assert [r["gate_fired"] for r in g_rows] == [False, True, True, False]
    assert [r["clean_no_bcd"] for r in g_rows] == [1, 0, 0, 1]
    assert torch.equal(g_lp[0], base_lp[0]) and torch.equal(g_lp[1], src_lp[1])


# ---------------------------------------------------------------------------
# 5. Paired Sign-Flip Permutation & Durkalski Clustered McNemar Invariants
# ---------------------------------------------------------------------------


def test_paired_sign_flip_permutation_and_durkalski_clustered_mcnemar() -> None:
    # 1. Exact small-K enumeration: 8 positive differences -> exact p = 2 / 2^8 = 1 / 128!
    x_pos = np.array([1.0, 2.0, 1.5, 0.8, 3.0, 1.2, 2.2, 0.9], dtype=np.float64)
    y_zero = np.zeros_like(x_pos)
    res_ex = exp9b.paired_sign_flip_permutation_test(x_pos, y_zero, n_perm=10000, seed=0)
    assert res_ex["exact"] is True
    assert math.isclose(res_ex["p_value"], 2.0 / 256.0, abs_tol=1e-12)

    # 2. Vectorized MC (`n=60`): strong signal -> p < 0.001; symmetric null -> p > 0.2
    rng = np.random.default_rng(1234)
    d_sig = rng.normal(loc=0.5, scale=0.3, size=60)
    res_sig = exp9b.paired_sign_flip_permutation_test(d_sig, np.zeros(60), n_perm=10000, seed=42)
    assert res_sig["exact"] is False and res_sig["p_value"] < 0.001

    d_null = np.concatenate([np.ones(30), -np.ones(30)])
    res_null = exp9b.paired_sign_flip_permutation_test(d_null, np.zeros(60), n_perm=2000, seed=42)
    assert res_null["p_value"] > 0.8

    # 3. Cluster anti-inflation: 50 duplicated items in ONE cluster -> exact p == 1.0 (only 1 cluster unit!)
    res_dup = exp9b.paired_sign_flip_permutation_test(
        np.ones(50), np.zeros(50), clusters=["SAME_CLUSTER"] * 50, n_perm=10000, seed=7
    )
    assert res_dup["n_nonzero_units"] == 1 and res_dup["p_value"] == 1.0

    # 4. Durkalski clustered McNemar:
    #    (a) Singleton clusters -> EXACT reduction to standard McNemar chi2 = (n10 - n01)^2 / (n10 + n01)!
    a_bin = np.array([1] * 18 + [0] * 4 + [1] * 10 + [0] * 10, dtype=np.int64)
    b_bin = np.array([0] * 18 + [1] * 4 + [1] * 10 + [0] * 10, dtype=np.int64)
    dk_single = exp9b.durkalski_clustered_mcnemar(a_bin, b_bin, clusters=[f"c{i}" for i in range(len(a_bin))])
    expected_chi2 = ((18 - 4) ** 2) / (18 + 4)
    assert math.isclose(dk_single["chi2_stat"], expected_chi2, rel_tol=1e-12)
    assert dk_single["n_discordant_clusters"] == 22

    #    (b) Single duplicated cluster of 50 discordant pairs -> chi2 == 1.0 (NOT 50.0!), p == erfc(1/sqrt(2)) ~= 0.3173!
    dk_dup = exp9b.durkalski_clustered_mcnemar(np.ones(50, dtype=np.int64), np.zeros(50, dtype=np.int64), ["DUP"] * 50)
    assert dk_dup["n_discordant_clusters"] == 1
    assert math.isclose(dk_dup["chi2_stat"], 1.0, abs_tol=1e-12)
    assert math.isclose(dk_dup["p_value"], math.erfc(math.sqrt(0.5)), abs_tol=1e-12)


# ---------------------------------------------------------------------------
# 6. `G_EXP9B_PARITY` Gate on Dense `fp32` AND MoE `bf16` (Confound #6 Guard!)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "is_moe,dtype",
    [
        (False, torch.float32),
        (True, torch.bfloat16),
    ],
)
def test_g_exp9b_parity_gate_dense_fp32_and_moe_bf16(is_moe: bool, dtype: torch.dtype) -> None:
    tok = build_synthetic_tokenizer(add_bos=False, vocab_size=2048)
    facts = exp6.make_mixed_len_synthetic_popqa_fixture(n_per_relation=4)[:8]
    for f in facts:
        tok(f.prompts["T0"])
    tok.vocab_size = max(256, tok._next_id + 16)

    model = SyntheticCausalLM(
        vocab_size=tok.vocab_size,
        hidden_size=32,
        intermediate_size=64,
        num_layers=5,
        num_heads=4,
        is_moe=is_moe,
        num_experts=4,
        top_k=2,
        expert_intermediate_size=24,
        seed_tag=f"exp9b_parity_{is_moe}_{dtype}",
    ).to(device="cpu", dtype=dtype)

    rep = exp9b.run_g_exp9b_parity_gate(
        model, tok, facts, l_end=2, device=torch.device("cpu"), seed=0, run_planted_twin=True, linalg_device="cpu"
    )
    assert rep["passed"] is True
    assert rep["recipient_is_moe"] is is_moe
    assert rep["observe_only_max_abs_logit_diff"] == 0.0
    assert rep["alpha0_blend_max_abs_logit_diff"] == 0.0
    assert rep["alpha0_add_max_abs_logit_diff"] == 0.0
    assert rep["a3_blend100_vs_exp8_max_logit_diff"] < 1e-6
    assert rep["single_layer_off_pos_blend_max_drift"] == 0.0
    assert rep["single_layer_off_pos_add_max_drift"] == 0.0
    assert rep["cascade_pre_subj_off_pos_max_drift"] == 0.0
    assert rep["gate_1pass_fire_parity_diff"] == 0.0
    assert rep["gate_1pass_skip_parity_diff"] == 0.0
    assert rep["gate_2pass_ent_fire_parity_diff"] == 0.0
    assert rep["gate_2pass_ent_skip_parity_diff"] == 0.0
    assert rep["dense_self_mlp_checks"]["skipped_moe_recipient"] is is_moe
    assert rep["planted_haar_twin"]["passed"] is True
    if not is_moe:
        assert rep["dense_self_mlp_checks"]["a0_blend100_vs_exp8_max_logit_diff"] == 0.0


# ---------------------------------------------------------------------------
# 7. Full End-to-End Synthetic CLI Dryruns (Dense `fp32` + `--resume` AND MoE `bf16`)
# ---------------------------------------------------------------------------


def test_end_to_end_dense_fp32_resume_and_artifacts(tmp_path: Path) -> None:
    out_dir = tmp_path / "exp9b_dense_fp32"
    t0 = time.perf_counter()
    args1 = exp9b.parse_args(
        [
            "--dryrun-synthetic",
            "--device",
            "cpu",
            "--dryrun-dtype",
            "float32",
            "--out-dir",
            str(out_dir),
        ]
    )
    s1 = exp9b.run_exp9b_pareto(args1)
    assert time.perf_counter() - t0 < 60.0

    assert s1["runner_type"] == "exp9b_pareto"
    assert s1["schema_version"] == "keygraft_v8_exp9b_v1"
    assert s1["G_EXP9B_PARITY"]["passed"] is True
    assert s1["recipient_meta"]["is_moe"] is False
    assert s1["viability_h_kg7"]["applicable"] is True
    assert s1["pareto_frontier"]["applicable"] is True
    assert set(s1["hypothesis_checks"].keys()) == {
        "H9B_1_bidirectional_holonomy_time_arrow",
        "H9B_2_alpha2_viability_and_add_dominance",
        "H9B_3_oof_shrink_double_reversal",
        "H9B_4_oracle_A3_viable_breakthrough",
        "H9B_5_live_A0_A1_split_and_gate_sel_convexity",
    }

    sum_path = out_dir / "v8_exp9b_pareto_summary.json"
    npz_path = out_dir / "exp9b_pareto_per_fact.npz"
    jsonl_path = out_dir / "samples" / "exp9b_pareto_samples.jsonl"
    prog_path = out_dir / "arms_progress.json"
    donor_pt = out_dir / "stage_donor.pt"
    geom_pt = out_dir / "stage_geom.pt"
    for p in (sum_path, npz_path, jsonl_path, prog_path, donor_pt, geom_pt):
        assert p.is_file(), f"Missing artifact: {p}"

    # Strict JSON check (allow_nan=False!)
    raw_json_txt = sum_path.read_text(encoding="utf-8")
    parsed_json = json.loads(raw_json_txt, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"Non-JSON constant: {c}")))
    assert parsed_json["runner_type"] == "exp9b_pareto"

    # Per-fact NPZ completeness for EVERY viability arm (fixes EXP-8 D3 gap!)
    npz_data = np.load(npz_path, allow_pickle=False)
    for v_arm in s1["viability_h_kg7"]["arms"]:
        for suffix in ("kl_known", "clean_no_bcd", "raw", "dlogp"):
            key = f"viab_{v_arm}_{suffix}"
            assert key in npz_data.files, f"Missing viability NPZ key: {key}"
            assert np.all(np.isfinite(npz_data[key])), f"Non-finite values in {key}"

    # Viability paired contrasts must carry perm_p, mcnemar_p, durkalski_p!
    v_cons = s1["viability_h_kg7"]["contrasts"]
    for req_c in (
        "A0_add_minus_blend_push_025",
        "A0_add_minus_blend_push_050",
        "A3_add_minus_blend_push_100",
        "A0_blend_shrink_minus_push_100",
        "A3_add_shrink_minus_push_050",
        "A3_add_shrink_minus_push_100",
        "A1_minus_A0_add_push_050",
        "A3_minus_A0_add_push_050",
    ):
        assert req_c in v_cons, f"Missing viability contrast: {req_c}"
        assert math.isfinite(v_cons[req_c]["kl_known"]["perm_p"])
        assert math.isfinite(v_cons[req_c]["clean_no_bcd"]["mcnemar_p"])
        assert math.isfinite(v_cons[req_c]["clean_no_bcd"]["durkalski_p"])

    # JSONL contains BOTH absent (`T0`, `T1`) AND viability (`T0`) samples, strict `\n`-only!
    raw_jsonl = jsonl_path.read_text(encoding="utf-8")
    assert "\r" not in raw_jsonl and "\u2028" not in raw_jsonl and "\u2029" not in raw_jsonl
    rows = [json.loads(ln) for ln in raw_jsonl.split("\n") if ln.strip()]
    assert {r["cohort"] for r in rows} == {"absent", "viability"}

    # `--resume` hits BOTH stage_donor.pt and stage_geom.pt and reproduces exact metrics!
    args2 = exp9b.parse_args(
        [
            "--dryrun-synthetic",
            "--device",
            "cpu",
            "--dryrun-dtype",
            "float32",
            "--resume",
            "--out-dir",
            str(out_dir),
        ]
    )
    s2 = exp9b.run_exp9b_pareto(args2)
    assert s2["config"]["donor_cache_hit"] is True
    assert s2["config"]["geom_cache_hit"] is True
    assert math.isclose(
        s2["viability_h_kg7"]["arms"]["A3_add_push_050"]["overall"]["kl_known_mean"],
        s1["viability_h_kg7"]["arms"]["A3_add_push_050"]["overall"]["kl_known_mean"],
        abs_tol=1e-6,
    )


def test_end_to_end_moe_bf16_synthetic_dryrun(tmp_path: Path) -> None:
    """Critical Confound #6 end-to-end test: MoE `bfloat16` recipient runs cleanly end-to-end!"""
    out_dir = tmp_path / "exp9b_moe_bf16"
    t0 = time.perf_counter()
    args = exp9b.parse_args(
        [
            "--dryrun-synthetic",
            "--synthetic-moe",
            "--dryrun-dtype",
            "bfloat16",
            "--device",
            "cpu",
            "--out-dir",
            str(out_dir),
        ]
    )
    s = exp9b.run_exp9b_pareto(args)
    assert time.perf_counter() - t0 < 60.0

    assert s["runner_type"] == "exp9b_pareto"
    assert s["schema_version"] == "keygraft_v8_exp9b_v1"
    assert s["config"]["synthetic_moe"] is True
    assert s["recipient_meta"]["is_moe"] is True
    assert s["G_EXP9B_PARITY"]["passed"] is True
    assert s["G_EXP9B_PARITY"]["recipient_is_moe"] is True
    assert s["G_EXP9B_PARITY"]["dense_self_mlp_checks"]["skipped_moe_recipient"] is True
    assert (out_dir / "v8_exp9b_pareto_summary.json").is_file()
    assert (out_dir / "exp9b_pareto_per_fact.npz").is_file()
    assert (out_dir / "samples" / "exp9b_pareto_samples.jsonl").is_file()

    # Check bidirectional holonomy keys & exact 1.0 diagonals on MoE run too!
    hol = s["exp9b_holonomy"]
    for side in ("donor_side", "recipient_side"):
        hm_e = hol["streams"]["h_mid"][side]["energy_weighted"]
        assert math.isclose(hm_e["diag_mean"], 1.0, abs_tol=1e-5)
        for req_k in (
            "mean_adjacent_forward",
            "mean_adjacent_backward",
            "fwd_minus_bwd_adjacent",
            "fwd_over_bwd_adjacent_ratio",
            "l0_to_lend",
            "lend_to_l0",
            "zero_var_dim",
            "sampled_rank",
        ):
            assert req_k in hm_e
