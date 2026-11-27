"""Comprehensive fast CPU unit & end-to-end tests for KEYGRAFT Wave v8 EXP-9A.

Covers:
  1. Pointwise SiLU odd-even decomposition (Theorem 1.1) & all 4 exact MC-10 algebraic identities,
     plus exact Theorem 1.2 closed-form vs 2D Gauss-Hermite quadrature (`< 1e-3`) for
     `G10_sign_only` and `G10_full_flat_rms` (plus heterogeneous scale-mixture `alpha_tau < 1` MC check).
  2. Bit-exact `0.0` monotone amplitude invariance on `G10_sign_only`, `G10_full_flat_rms`,
     `G10_topk_sign_only`, and `G10_topk_bin` (plus bit-identical regression parity of `G10_topk_bin`
     against `run_v4_exp7_swiglu` & non-zeroing of `D - k` complement).
  3. Exact `< 1e-5` fp32 write-norm parity for `G01_norm_matched`, `S_rand_write_matched_k`,
     `S_q2pi_exp_write_k`, and `S_q2pi_band_jlens_write_k` across Dense & MoE, plus exact
     down-projection adjoint identity `<W_down a, g> == <a, W_down^T g>`.
  4. `C11_self_swap_dual` (`DualPosResidualSwapHook`) distinct `p_subj` vs `t_ans` patching,
     `0.0` off-position drift, `p_subj == t_ans` dedup (`B=1` & mixed `B=2`), and multi-token
     teacher-forced `ans_pos_tf = p_len - 1` suffix invariance.
  5. Simultaneous 5-layer 1-backward `J-Lens` gradient extraction on Dense & MoE: finite,
     strictly non-zero, matching standalone single-layer backward at every layer, and zero
     leftover model parameter `.grad`.
  6. Durkalski (2003) object-clustered McNemar & unique-target / unique-object dedup McNemar
     mathematical sanity (exact singleton reduction, exact cluster-duplication invariance, edge cases).
  7. End-to-end Dense `fp32` AND MoE `bf16` synthetic `EXP-9A` runs verifying ALL Block A/B/C arms,
     strict JSON (zero NaN/Inf), NPZ, JSONL, incremental `arms_progress.json`, `write_energy_audit`,
     `G_EXP9A_PARITY` (including transformers-5.x `fused_3d`), `hypothesis_checks` (`H9A_1`–`H9A_5`),
     and strict donor cache reuse + invalidation.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import pytest
import torch
import torch.nn as nn

from studies.keygraft import run_v4_exp7_swiglu as exp7
from studies.keygraft import run_v8_exp9a_swiglu as exp9a
from studies.keygraft.dryrun import SyntheticCausalLM
from studies.keygraft.lib.cache import load_torch
from studies.keygraft.lib.data import locate_subject_last_token, make_synthetic_popqa_fixture
from studies.keygraft.lib.hooks import ResidualCaptureHook, ResidualKeySwapHook
from studies.keygraft.lib.models import apply_activation_fp32, inspect_model
from studies.keygraft.run_phase0 import build_synthetic_tokenizer


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_model(
    *,
    is_moe: bool,
    dtype: torch.dtype = torch.float32,
    hidden_size: int = 32,
    num_layers: int = 7,
    seed_tag: str = "test_exp9a",
) -> SyntheticCausalLM:
    return SyntheticCausalLM(
        vocab_size=256,
        hidden_size=hidden_size,
        intermediate_size=64,
        num_layers=num_layers,
        is_moe=is_moe,
        num_experts=4,
        top_k=2,
        expert_intermediate_size=24,
        seed_tag=seed_tag,
    ).to(device="cpu", dtype=dtype)


def _capture_layer_out(model: nn.Module, spec: Any, inp: torch.Tensor) -> torch.Tensor:
    buf: dict[str, torch.Tensor] = {}

    def _post(mod: nn.Module, i_a: Any, o_a: Any) -> None:
        buf["val"] = (o_a[0] if isinstance(o_a, tuple) else o_a).detach().clone()

    h = spec.layer.register_forward_hook(_post)
    try:
        with torch.no_grad():
            model(inp)
    finally:
        h.remove()
    return buf["val"]


def _capture_mlp_out(model: nn.Module, spec: Any, inp: torch.Tensor) -> torch.Tensor:
    buf: dict[str, torch.Tensor] = {}

    def _post(mod: nn.Module, i_a: Any, o_a: Any) -> None:
        buf["val"] = (o_a[0] if isinstance(o_a, tuple) else o_a).detach().clone()

    h = spec.mlp_block.register_forward_hook(_post)
    try:
        with torch.no_grad():
            model(inp)
    finally:
        h.remove()
    return buf["val"]


# ---------------------------------------------------------------------------
# 1. Theorem 1.1 Odd-Even Identities & Theorem 1.2 Closed-Form vs Quadrature
# ---------------------------------------------------------------------------


def test_silu_odd_even_and_mc10_gaussian_quadrature_vs_closed_form() -> None:
    torch.manual_seed(42)
    g_self = torch.randn((8, 128), dtype=torch.float32) * 1.3
    g_live = torch.randn((8, 128), dtype=torch.float32) * 1.3
    u_live = torch.randn((8, 128), dtype=torch.float32)

    # Pointwise odd-even identity: SiLU(g) == 0.5*g + 0.5*|g|*tanh(|g|/2)
    odd, even = exp9a.silu_odd_even_decomp_fp32(g_self)
    assert torch.allclose(odd + even, apply_activation_fp32(g_self, "silu"), atol=1e-6, rtol=1e-6)
    assert float((even < 0.0).sum().item()) == 0.0
    # Even part is strictly sign-invariant
    _, even_neg = exp9a.silu_odd_even_decomp_fp32(-g_self)
    assert torch.allclose(even, even_neg, atol=1e-7)

    # Exact Theorem 1.1 Identity (1): E(|g_live|) cancels identically in G10_sign_only - G00
    s_o = torch.where(g_self >= 0.0, torch.ones_like(g_self), -torch.ones_like(g_self))
    s_l = torch.where(g_live >= 0.0, torch.ones_like(g_live), -torch.ones_like(g_live))
    phi_live = apply_activation_fp32(g_live, "silu")
    phi_sign = apply_activation_fp32(s_o * g_live.abs(), "silu")
    expected_dphi_sign = 0.5 * (s_o - s_l) * g_live.abs()
    assert torch.allclose(phi_sign - phi_live, expected_dphi_sign, atol=1e-6)

    # Exact Theorem 1.1 Identity (2): G10_full_flat_rms splits into pure 1-bit sign + scalar pass-through
    a_bar = torch.sqrt((g_live * g_live).mean(dim=-1, keepdim=True))
    m_flat, _ = exp9a._apply_exp9a_swiglu_intervention_fp32(
        "gate_full_flat_rms", g_live, u_live, g_self, u_live, act_name="silu", k=16, layer_idx=2
    )
    e_abar = 0.5 * a_bar * torch.tanh(0.5 * a_bar)
    m_flat_expected = (0.5 * a_bar * s_o + e_abar) * u_live
    assert torch.allclose(m_flat, m_flat_expected, atol=1e-6)

    # Exact Theorem 1.1 Identity (4): Bilinear interaction I_Sk on S_k = topk(|g_self|, k)
    k = 16
    m_00 = phi_live * u_live
    m_tsign, _ = exp9a._apply_exp9a_swiglu_intervention_fp32(
        "gate_topk_sign_only", g_live, u_live, g_self, u_live, act_name="silu", k=k, layer_idx=2
    )
    m_tmag, _ = exp9a._apply_exp9a_swiglu_intervention_fp32(
        "gate_topk_mag_only", g_live, u_live, g_self, u_live, act_name="silu", k=k, layer_idx=2
    )
    m_tabs, _ = exp9a._apply_exp9a_swiglu_intervention_fp32(
        "gate_topk_abs_full", g_live, u_live, g_self, u_live, act_name="silu", k=k, layer_idx=2
    )
    top_idx = torch.topk(g_self.abs(), k=k, dim=-1, largest=True, sorted=False).indices
    mask_sk = torch.zeros_like(g_self)
    mask_sk.scatter_(-1, top_idx, 1.0)
    i_sk_expected = mask_sk * 0.5 * (s_o - s_l) * (g_self.abs() - g_live.abs()) * u_live
    i_sk_actual = (m_tabs - m_00) - (m_tsign - m_00) - (m_tmag - m_00)
    assert torch.allclose(i_sk_actual, i_sk_expected, atol=1e-5)

    # Theorem 1.2 Closed-Form vs Direct 4-Quadrant 2D Gauss-Legendre Quadrature (< 1e-6!)
    for rho_g in (0.35, 0.50, 0.65, 0.80):
        for sigma_g in (0.8, 1.0, 1.5):
            th = exp9a.compute_mc10_silu_sign_theory(rho_g=rho_g, sigma_g=sigma_g, alpha_tau=1.0, n_nodes=100)
            qd = exp9a.compute_mc10_silu_quadrature(rho_g=rho_g, sigma_g=sigma_g, n_nodes=100)
            for key in ("R_mse_sign_only", "R_proj_sign_only", "R_mse_full_flat_rms", "R_proj_full_flat_rms"):
                assert abs(th[key] - qd[key]) < 1e-6, (
                    f"Mismatch at rho={rho_g}, sig={sigma_g}, key={key}: closed={th[key]:.8f} vs quad={qd[key]:.8f}"
                )

    # Check exact Theorem 1.2 numerical benchmarks at rho=0.50, sigma_g=1.0, alpha_tau=1.0
    th_50 = exp9a.compute_mc10_silu_sign_theory(rho_g=0.50, sigma_g=1.0, alpha_tau=1.0, n_nodes=100)
    assert math.isclose(th_50["R_mse_sign_only"], 0.315, abs_tol=2e-3)
    assert math.isclose(th_50["R_proj_sign_only"], 0.440, abs_tol=2e-3)
    assert math.isclose(th_50["R_mse_full_flat_rms"], 0.522, abs_tol=2e-3)
    assert math.isclose(th_50["R_proj_full_flat_rms"], 0.7889, abs_tol=2e-3)

    # Check heterogeneous scale-mixture alpha_tau < 1 reduces R_proj(full_flat_rms) monotonically
    th_a90 = exp9a.compute_mc10_silu_sign_theory(rho_g=0.50, sigma_g=1.0, alpha_tau=0.90)
    th_a80 = exp9a.compute_mc10_silu_sign_theory(rho_g=0.50, sigma_g=1.0, alpha_tau=0.80)
    assert th_a80["R_proj_full_flat_rms"] < th_a90["R_proj_full_flat_rms"] < th_50["R_proj_full_flat_rms"]
    assert th_a80["R_mse_full_flat_rms"] < th_a90["R_mse_full_flat_rms"] < th_50["R_mse_full_flat_rms"]


# ---------------------------------------------------------------------------
# 2. Monotone Amplitude Invariance (0.0 Diff) & G10_topk_bin EXP-7 Bit Parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("is_moe", [False, True])
def test_monotone_amplitude_invariance_and_topk_bin_exp7_bit_parity(is_moe: bool) -> None:
    model = _make_model(is_moe=is_moe, dtype=torch.float32, num_layers=4, seed_tag=f"mono_{is_moe}")
    adapter = inspect_model(model, warn_on_post_norm=False)
    layer_idx = 2
    spec = adapter.get_layer(layer_idx)
    inp = torch.tensor([[11, 22, 33, 44, 55, 66]], dtype=torch.long)
    p_subj = 3
    k_val = 6 if is_moe else 12

    ref0 = exp9a.capture_swiglu_targets_for_prompts(
        adapter, [inp[0].tolist()], [p_subj], [layer_idx], batch_size=1, device=torch.device("cpu"), capture_ans=False
    )[0]
    pert = exp9a._make_perturbed_ref(ref0, layer_idx)
    mono = exp9a._apply_strict_monotone_gate_transform(pert, layer_idx)

    # ALL 4 amplitude-free modes MUST have bit-exact 0.0 diff under strict monotone transform of g_self!
    for mode in ("gate_sign_only", "gate_full_flat_rms", "gate_topk_sign_only", "gate_topk_bin"):
        with exp9a.CausalExp9aSwiGLUClampHook(
            adapter, [layer_idx], mode=mode, positions=[p_subj], target_refs=[pert], k=k_val, kv_cache_safe=False
        ):
            out_a = _capture_mlp_out(model, spec, inp)
        with exp9a.CausalExp9aSwiGLUClampHook(
            adapter, [layer_idx], mode=mode, positions=[p_subj], target_refs=[mono], k=k_val, kv_cache_safe=False
        ):
            out_b = _capture_mlp_out(model, spec, inp)
        assert float((out_a - out_b).abs().max().item()) == 0.0, f"{mode} broke monotone invariance!"

    # Verify G10_topk_bin is BIT-IDENTICAL to EXP-7 and does NOT zero out D - k complement!
    torch.manual_seed(99)
    gl = torch.randn((4, 64))
    ul = torch.randn((4, 64))
    gs = torch.randn((4, 64))
    us = torch.randn((4, 64))
    m_exp7, _ = exp7._apply_swiglu_intervention_fp32("gate_topk_bin", gl, ul, gs, us, act_name="silu", k=8)
    m_exp9a, _ = exp9a._apply_exp9a_swiglu_intervention_fp32(
        "gate_topk_bin", gl, ul, gs, us, act_name="silu", k=8, layer_idx=2
    )
    assert torch.equal(m_exp7, m_exp9a)
    # Complement coordinates remain non-zero (matching phi_live * u_live!)
    top_idx = torch.topk(gs, k=8, dim=-1, largest=True, sorted=False).indices
    comp_mask = torch.ones_like(gl, dtype=torch.bool)
    comp_mask.scatter_(-1, top_idx, False)
    m_live = apply_activation_fp32(gl, "silu") * ul
    assert torch.equal(m_exp9a[comp_mask], m_live[comp_mask])
    assert float(m_exp9a[comp_mask].abs().mean().item()) > 0.1


# ---------------------------------------------------------------------------
# 3. Exact < 1e-5 fp32 Write-Norm Parity & Down-Projection Adjoint Identity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("is_moe", [False, True])
def test_write_norm_matching_and_down_adjoint_identity(is_moe: bool) -> None:
    model = _make_model(is_moe=is_moe, dtype=torch.float32, num_layers=4, seed_tag=f"wnorm_{is_moe}")
    adapter = inspect_model(model, warn_on_post_norm=False)
    layer_idx = 2
    spec = adapter.get_layer(layer_idx)
    inp = torch.tensor([[12, 24, 36, 48, 60]], dtype=torch.long)
    p_subj = 2
    k_val = 6 if is_moe else 12

    # Verify exact linear adjoint identity: <W_down @ a, g> == <a, W_down^T @ g>
    torch.manual_seed(7)
    d_fiber = int(spec.d_exp if is_moe else spec.d_act)
    a_rand = torch.randn((5, d_fiber), dtype=torch.float32)
    g_rand = torch.randn((5, spec.d_model), dtype=torch.float32)
    if not is_moe:
        lhs = float((exp9a._compute_dense_down_batch_fp32(spec, a_rand, include_bias=False) * g_rand).sum().item())
        rhs = float((a_rand * exp9a._compute_dense_down_adjoint_fp32(spec, g_rand)).sum().item())
        assert math.isclose(lhs, rhs, rel_tol=1e-5, abs_tol=1e-5)
    else:
        for e in range(int(spec.num_experts or 0)):
            lhs = float((exp9a._compute_experts_down_no_bias_fp32(spec, e, a_rand) * g_rand).sum().item())
            rhs = float((a_rand * exp9a._compute_experts_down_adjoint_fp32(spec, e, g_rand)).sum().item())
            assert math.isclose(lhs, rhs, rel_tol=1e-5, abs_tol=1e-5)

    # Verify < 1e-5 write-norm matching for ALL 4 write-matched modes
    ref0 = exp9a.capture_swiglu_targets_for_prompts(
        adapter, [inp[0].tolist()], [p_subj], [layer_idx], batch_size=1, device=torch.device("cpu"), capture_ans=False
    )[0]
    pert = exp9a._make_perturbed_ref(ref0, layer_idx)
    jlens_g = {layer_idx: torch.randn((1, spec.d_model), dtype=torch.float32)}

    for mode in (
        "swiglu_up_only_norm_matched",
        "sparse_q2pi_exp_write",
        "sparse_rand_write_matched",
        "sparse_jlens_q2pi_write",
    ):
        with exp9a.CausalExp9aSwiGLUClampHook(
            adapter,
            [layer_idx],
            mode=mode,
            positions=[p_subj],
            target_refs=[pert],
            k=k_val,
            jlens_grads_by_layer=jlens_g if "jlens" in mode else None,
            kv_cache_safe=False,
        ) as hk:
            with torch.no_grad():
                model(inp)
            assert len(hk.write_norm_rel_errs) > 0, f"{mode} recorded 0 write-norm checks!"
            assert max(hk.write_norm_rel_errs) < 1e-5, f"{mode} rel err {max(hk.write_norm_rel_errs):.2e} >= 1e-5"


# ---------------------------------------------------------------------------
# 4. C11_self_swap_dual Distinct p_subj vs t_ans, Dedup & Teacher-Forced ans_pos_tf
# ---------------------------------------------------------------------------


def test_c11_self_swap_dual_distinct_vectors_dedup_and_tf_ans_pos() -> None:
    model = _make_model(is_moe=False, dtype=torch.float32, num_layers=4, seed_tag="c11_dual")
    adapter = inspect_model(model, warn_on_post_norm=False)
    l_B = 1
    spec = adapter.get_layer(l_B)

    seq0 = [10, 20, 30, 40, 50, 60]
    seq1 = [15, 25, 35, 45, 55, 65]
    inp_b2 = torch.tensor([seq0, seq1], dtype=torch.long)
    orig_b2 = _capture_layer_out(model, spec, inp_b2)

    torch.manual_seed(123)
    z_subj = torch.randn((2, adapter.d_model), dtype=torch.float32) * 3.0 + 5.0
    z_ans = torch.randn((2, adapter.d_model), dtype=torch.float32) * 3.0 - 5.0

    # Mixed B=2: item 0 has p_subj=2 != t_ans=5; item 1 has p_subj == t_ans == 5!
    with exp9a.DualPosResidualSwapHook(
        adapter,
        l_B,
        z_subj=z_subj,
        z_ans=z_ans,
        subj_positions=[2, 5],
        ans_positions=[5, 5],
        site="layer_output",
        kv_cache_safe=False,
        record_off_pos_drift=True,
    ) as dhk:
        mod_b2 = _capture_layer_out(model, spec, inp_b2)
        assert dhk.max_off_pos_drift == 0.0

    # Item 0: distinct vectors at pos 2 and pos 5, exact 0.0 drift at [0, 1, 3, 4]
    assert torch.allclose(mod_b2[0, 2], z_subj[0], atol=1e-6)
    assert torch.allclose(mod_b2[0, 5], z_ans[0], atol=1e-6)
    assert float((mod_b2[0, 2] - mod_b2[0, 5]).abs().max().item()) > 1.0
    assert float((mod_b2[0, [0, 1, 3, 4]] - orig_b2[0, [0, 1, 3, 4]]).abs().max().item()) == 0.0

    # Item 1 (p_subj == t_ans == 5): deduplicated -> preserves z_subj[1], NOT overwritten by z_ans[1]!
    assert torch.allclose(mod_b2[1, 5], z_subj[1], atol=1e-6)
    assert float((mod_b2[1, :5] - orig_b2[1, :5]).abs().max().item()) == 0.0

    # Teacher-forced multi-token extension: seq0 + 2 gold suffix tokens -> ans_pos_tf = 5, suffix [6, 7] untouched!
    inp_ext = torch.tensor([seq0 + [70, 80]], dtype=torch.long)
    orig_ext = _capture_layer_out(model, spec, inp_ext)
    with exp9a.DualPosResidualSwapHook(
        adapter,
        l_B,
        z_subj=z_subj[:1],
        z_ans=z_ans[:1],
        subj_positions=[2],
        ans_positions=[5],  # explicit p_len - 1, NEVER -1!
        site="layer_output",
        kv_cache_safe=False,
        record_off_pos_drift=True,
    ) as dhk_tf:
        mod_ext = _capture_layer_out(model, spec, inp_ext)
        assert dhk_tf.max_off_pos_drift == 0.0
    assert torch.allclose(mod_ext[0, 2], z_subj[0], atol=1e-6)
    assert torch.allclose(mod_ext[0, 5], z_ans[0], atol=1e-6)
    assert float((mod_ext[0, [6, 7]] - orig_ext[0, [6, 7]]).abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# 5. Simultaneous 5-Layer 1-Backward J-Lens Gradient Check (Dense & MoE)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("is_moe", [False, True])
def test_simultaneous_5layer_jlens_grad_matches_single_layer_and_no_weight_grads(is_moe: bool) -> None:
    model = _make_model(is_moe=is_moe, dtype=torch.float32, num_layers=8, seed_tag=f"jl5_{is_moe}")
    adapter = inspect_model(model, warn_on_post_norm=False)
    tok = build_synthetic_tokenizer(add_bos=False, vocab_size=256)
    facts = make_synthetic_popqa_fixture(n_per_relation=8)
    pairs = [(facts[0], facts[1]), (facts[2], facts[3])]
    l_B = 1
    band_layers = [2, 3, 4, 5, 6]

    uniq_ids, uniq_pos, uniq_fids = [], [], []
    for _, tf in pairs:
        pr, sp = tf.get_prompt_and_span("T0")
        uniq_ids.append(list(tok(pr, add_special_tokens=True)["input_ids"]))
        uniq_pos.append(locate_subject_last_token(tok, pr, tf.subj, char_span=sp))
        uniq_fids.append(tf.fact_id)

    refs = exp9a.capture_swiglu_targets_for_prompts(
        adapter, uniq_ids, uniq_pos, band_layers, batch_size=2, device=torch.device("cpu"), capture_ans=False
    )
    refs_by_id = dict(zip(uniq_fids, refs))
    z_swap = torch.randn((len(pairs), adapter.d_model), dtype=torch.float32) * 0.2

    g_sim, diag = exp9a.extract_jlens_band_grads(
        adapter,
        tok,
        pairs,
        l_B=l_B,
        band_layers=band_layers,
        z_swap_all=z_swap,
        target_refs_by_id=refs_by_id,
        primary_k=6 if is_moe else 12,
        device=torch.device("cpu"),
    )
    assert diag["applicable"] is True
    assert diag["all_finite_nonzero"] is True
    assert set(g_sim.keys()) == set(band_layers)

    # Verify exact match against standalone single-layer backward at EVERY layer in the 5-layer band!
    for li in band_layers:
        assert g_sim[li].shape == (len(pairs), adapter.d_model)
        assert bool(torch.isfinite(g_sim[li]).all().item())
        assert float(torch.linalg.norm(g_sim[li]).item()) > 0.0
        g_one, _ = exp9a.extract_jlens_band_grads(
            adapter,
            tok,
            pairs,
            l_B=l_B,
            band_layers=[li],
            z_swap_all=z_swap,
            target_refs_by_id=refs_by_id,
            primary_k=6 if is_moe else 12,
            device=torch.device("cpu"),
        )
        assert float((g_sim[li] - g_one[li]).abs().max().item()) < 1e-6, f"Layer {li} simultaneous != single!"

    # Verify ZERO parameter gradients were allocated/left behind
    for p in model.parameters():
        assert p.grad is None


# ---------------------------------------------------------------------------
# 6. Durkalski (2003) Clustered McNemar & Dedup McNemar Sanity
# ---------------------------------------------------------------------------


def test_durkalski_clustered_mcnemar_and_dedup_sanity() -> None:
    # 1. Singleton clusters (n_k == 1) MUST match standard McNemar chi2 = (n10 - n01)^2 / (n10 + n01) identically!
    a = np.array([1, 1, 1, 1, 1, 1, 0, 0, 1, 0], dtype=np.int64)
    b = np.array([0, 0, 0, 0, 0, 1, 1, 0, 0, 0], dtype=np.int64)
    # n10 = 6, n01 = 1 -> chi2 = 25 / 7
    single_clusters = [f"c{i}" for i in range(len(a))]
    dk = exp9a.durkalski_clustered_mcnemar(a, b, single_clusters)
    assert math.isclose(dk["chi2_stat"], 25.0 / 7.0, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(dk["z_stat"], 5.0 / math.sqrt(7.0), rel_tol=1e-12, abs_tol=1e-12)
    assert dk["n_clusters"] == len(a)
    assert dk["n_discordant_clusters"] == 7

    # 2. Strict cluster-duplication invariance: replicating one discordant cluster 50x MUST NOT inflate chi2 or p!
    a_dup = np.concatenate([a, np.ones(49, dtype=np.int64)])
    b_dup = np.concatenate([b, np.zeros(49, dtype=np.int64)])
    c_dup = single_clusters + ["c0"] * 49  # all 49 duplicates belong to cluster "c0" (which is already (1,0))
    dk_dup = exp9a.durkalski_clustered_mcnemar(a_dup, b_dup, c_dup)
    assert math.isclose(dk_dup["chi2_stat"], dk["chi2_stat"], rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(dk_dup["p_value"], dk["p_value"], rel_tol=1e-12, abs_tol=1e-12)
    # Meanwhile, Dedup-O also collapses those 49 repeated observations cleanly back to exact singleton McNemar!
    do = exp9a.dedup_mcnemar_exact(a_dup, b_dup, c_dup)
    mc_ref = exp9a.mcnemar_exact(a, b)
    assert do["n_unique"] == len(a)
    assert do["n10"] == mc_ref["n10"] and do["n01"] == mc_ref["n01"]
    assert math.isclose(do["p_value"], mc_ref["p_value"], abs_tol=1e-12)

    # 3. Zero-discordance & balanced within-cluster cancellation -> z=0, p=1
    a_bal = np.array([1, 0, 1, 0], dtype=np.int64)
    b_bal = np.array([0, 1, 0, 1], dtype=np.int64)
    dk_bal = exp9a.durkalski_clustered_mcnemar(a_bal, b_bal, ["g1", "g1", "g2", "g2"])
    assert dk_bal["z_stat"] == 0.0 and dk_bal["chi2_stat"] == 0.0 and dk_bal["p_value"] == 1.0


# ---------------------------------------------------------------------------
# 7. End-to-End Dense fp32 & MoE bf16 Synthetic Suite + Donor Cache Reuse
# ---------------------------------------------------------------------------


def test_end_to_end_dense_fp32_synthetic(tmp_path: Path) -> None:
    out_dir = tmp_path / "exp9a_dense_fp32"
    args = exp9a.parse_args(
        [
            "--dryrun-synthetic",
            "--device",
            "cpu",
            "--dryrun-dtype",
            "float32",
            "--eval-jlens-band",
            "5",
            "--out-dir",
            str(out_dir),
        ]
    )
    assert args.also_eval_dual_pos is True  # Default True for EXP-9A!
    s = exp9a.run_exp9a_swiglu(args)

    assert s["runner_type"] == "exp9a_swiglu"
    assert s["schema_version"] == "keygraft_v8_exp9a_v1"
    assert s["G_EXP9A_PARITY"]["passed"] is True
    assert s["G_EXP9A_PARITY"]["observe_only_max_abs_logit_diff"] == 0.0
    assert s["G_EXP9A_PARITY"]["monotone_gate_invariance_ok"] is True
    assert s["G_EXP9A_PARITY"]["write_energy_match_ok"] is True
    assert s["G_EXP9A_PARITY"]["jlens_band_parity"]["passed"] is True
    assert s["G_EXP9A_PARITY"]["dual_pos_passed"] is True

    # Strict JSON (zero NaN/Inf!)
    json.dumps(s, allow_nan=False)

    # Verify 5-layer rescue band is strictly smaller than 6 post-layers
    assert len(s["config"]["post_layers"]) == 6
    assert len(s["config"]["band_layers"]) == 5
    assert s["jlens_band_extraction"]["all_finite_nonzero"] is True

    # Verify ALL Block A, B, C arms were evaluated & saved in arms_progress.json, NPZ, and JSONL
    expected_arms = {
        # Block A
        "base", "C_shuf", "G00", "G10", "G01", "G01_norm_matched", "G11", "C11_self_swap",
        "G10_sign_only", "G10_full_flat_rms", "G10_topk_sign_only", "G10_topk_mag_only",
        "G10_topk_abs_full", "G10_topk_bin",
        # Block B
        "S_nat_k", "S_q2pi_exp_write_k", "S_rand_write_matched_k",
        "S_nat_band_k", "S_q2pi_band_fwd_write_k", "S_jlens_band_k", "S_q2pi_band_jlens_write_k",
        # Block C
        "G00_dual", "C11_self_swap_dual", "G10_dual", "G01_dual", "G11_dual",
        "G10_ans_only", "G01_ans_only", "G11_ans_only", "G10_ans_only_no_key",
    }
    eval_arms = set(s["exp9a_swiglu_causal"]["arms_evaluated"])
    assert expected_arms == eval_arms

    # Verify ALL 5 write-matched arms passed runtime fp32 write-norm audit (< 1e-5)
    wea = s["exp9a_swiglu_causal"]["write_energy_audit"]
    for wm in (
        "G01_norm_matched",
        "S_q2pi_exp_write_k",
        "S_rand_write_matched_k",
        "S_q2pi_band_fwd_write_k",
        "S_q2pi_band_jlens_write_k",
    ):
        assert wm in wea and wea[wm]["passed"] is True and wea[wm]["max_rel_err_fp32"] < 1e-5

    # Verify ALL required contrasts + Durkalski + Dedup-T + Dedup-O + Holm + I_Sk + H9A_1..H9A_5
    bcd = s["exp9a_swiglu_causal"]["statistics"]["all_pairs__clean_no_bcd"]
    cons = bcd["contrasts"]
    for ck in (
        "G10_full_flat_rms_minus_G00",
        "G10_full_flat_rms_minus_G10_sign_only",
        "G10_sign_only_minus_G10_topk_sign_only",
        "G10_topk_sign_only_minus_G00",
        "G10_topk_mag_only_minus_G00",
        "G10_full_flat_rms_minus_G10_topk_mag_only",
        "G01_norm_matched_minus_G00",
        "G01_norm_matched_minus_G01",
        "G10_minus_G01_norm_matched",
        "S_nat_k_minus_S_rand_write_matched_k",
        "S_jlens_band_k_minus_S_nat_band_k",
        "S_jlens_band_k_minus_S_q2pi_band_jlens_write_k",
        "S_nat_band_k_minus_S_q2pi_band_fwd_write_k",
        "C11_self_swap_dual_minus_C11_self_swap",
        "G10_ans_only_minus_G10_ans_only_no_key",
        "G10_ans_only_minus_G01_ans_only",
        "G10_dual_minus_G01_dual",
        "G10_dual_minus_G11_dual",
    ):
        assert ck in cons, f"Missing contrast {ck}"
        assert "mcnemar_p" in cons[ck]
        assert "dedup_target_mcnemar_p" in cons[ck]
        assert "dedup_object_mcnemar_p" in cons[ck]
        assert "durkalski_p" in cons[ck]
    assert "topk_2x2_interaction_I_Sk" in bcd
    assert "holm_bonferroni_primary_family" in bcd
    assert "holm_bonferroni_durkalski_family" in bcd
    for hk in (
        "H9A_1_zero_amp_full_1bit_sign",
        "H9A_2_bulk_tail_sign_and_topk_factorial",
        "H9A_3_g01_norm_matched_law_iv",
        "H9A_4_rand_native_and_5layer_jlens",
        "H9A_5_dual_pos_ceiling_and_t_ans_isolation",
    ):
        assert hk in s["hypothesis_checks"]

    # Verify persisted files
    prog = json.loads((out_dir / "arms_progress.json").read_text(encoding="utf-8"))
    assert set(prog.keys()) == expected_arms
    z_npz = np.load(out_dir / "exp9a_swiglu_per_pair.npz", allow_pickle=False)
    for arm in expected_arms:
        assert f"{arm}_acc_clean_no_bcd" in z_npz and f"{arm}_delta_logp_step0" in z_npz
    raw_jsonl = (out_dir / "samples" / "exp9a_swiglu_samples.jsonl").read_text(encoding="utf-8")
    assert "\r" not in raw_jsonl and "\u2028" not in raw_jsonl and "\u2029" not in raw_jsonl
    rows = [json.loads(ln) for ln in raw_jsonl.split("\n") if ln.strip()]
    assert len(rows) == len(expected_arms) * s["config"]["n_pairs_evaluated"]


def test_end_to_end_moe_bf16_synthetic_and_donor_cache_reuse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out_dir = tmp_path / "exp9a_moe_bf16"
    args1 = exp9a.parse_args(
        [
            "--dryrun-synthetic",
            "--synthetic-moe",
            "--dryrun-dtype",
            "bfloat16",
            "--eval-jlens-band",
            "5",
            "--device",
            "cpu",
            "--out-dir",
            str(out_dir),
        ]
    )
    s1 = exp9a.run_exp9a_swiglu(args1)
    assert s1["config"]["recipient_is_moe"] is True
    assert s1["G_EXP9A_PARITY"]["passed"] is True
    assert s1["G_EXP9A_PARITY_synthetic_fused3d"] is not None
    for tag, rep in s1["G_EXP9A_PARITY_synthetic_fused3d"].items():
        assert rep["passed"] is True and rep["dual_pos_passed"] is True and rep["jlens_passed"] is True, tag
    json.dumps(s1, allow_nan=False)

    # Verify MoE router arms & contrasts exist
    eval_arms = set(s1["exp9a_swiglu_causal"]["arms_evaluated"])
    for m_arm in ("C10_router", "C10_router_ans_only", "C10_router_dual"):
        assert m_arm in eval_arms
    cons = s1["exp9a_swiglu_causal"]["statistics"]["all_pairs__clean_no_bcd"]["contrasts"]
    for ck in (
        "C10_router_ans_only_minus_G00",
        "C10_router_dual_minus_G00",
        "G10_ans_only_minus_C10_router_ans_only",
        "G10_dual_minus_C10_router_dual",
    ):
        assert ck in cons

    # Verify strict donor cache reuse (--donor-cache) skips Donor A completely + invalidates on mismatch
    cache_path = out_dir / "stage_donor.pt"
    cached = load_torch(cache_path, map_location="cpu")
    ck = cached["cache_key"]
    miss, why = exp9a._try_load_donor_stage_cache(
        cache_path,
        donor_name=ck["donor"],
        l_A=ck["l_A"] + 1,
        n_fit=ck["n_fit"],
        dataset_manifest_sha256=cached["dataset_manifest_sha256"],
        fit_fact_ids=ck["fit_fact_ids"],
        test_fact_ids=ck["test_fact_ids"],
        max_new_tokens=ck["max_new_tokens"],
        is_syn=True,
        dryrun_dtype="bfloat16",
    )
    assert miss is None and "l_A mismatch" in why

    orig_screen = exp9a.screen_t0_recall_batched

    def _guard_screen(*a: Any, **kw: Any) -> Any:
        if str(kw.get("label", "")).startswith("donor"):
            raise AssertionError("Donor A should NOT be screened on donor-cache hit!")
        return orig_screen(*a, **kw)

    monkeypatch.setattr(exp9a, "screen_t0_recall_batched", _guard_screen)
    out_dir2 = tmp_path / "exp9a_moe_bf16_resumed"
    args2 = exp9a.parse_args(
        [
            "--dryrun-synthetic",
            "--synthetic-moe",
            "--dryrun-dtype",
            "bfloat16",
            "--donor-cache",
            str(cache_path),
            "--device",
            "cpu",
            "--out-dir",
            str(out_dir2),
        ]
    )
    s2 = exp9a.run_exp9a_swiglu(args2)
    assert s2["config"]["donor_cache_hit"] is True
    assert math.isclose(
        s2["exp9a_swiglu_causal"]["statistics"]["continuous_all__delta_logp_step0"]["arms"]["G10_full_flat_rms"]["mean"],
        s1["exp9a_swiglu_causal"]["statistics"]["continuous_all__delta_logp_step0"]["arms"]["G10_full_flat_rms"]["mean"],
        abs_tol=1e-6,
    )
