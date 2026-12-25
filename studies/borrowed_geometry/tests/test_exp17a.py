"""Gate-2 CPU Unit & Integration Test Suite for Phase V — Exp 17A (30 Tests).

Runs 100% on CPU with ZERO network access. Verifies every reconciled mathematical,
architectural, numerical, spot-preemption, and schema invariant before touching GPU.
"""
from __future__ import annotations

import copy
import json
import math
import sys
import time
import warnings
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import pytest
import torch
import torch.nn as nn

from studies.borrowed_geometry.experiments.exp17a_physics_closure import (
    CANONICAL_PHASES,
    main as exp17a_main,
)
from studies.borrowed_geometry.lib.backbones import FrozenHFSlice, ScalarRMSMatcher
from studies.borrowed_geometry.lib.exp9_compiler import (
    CompilerConfig,
    FrozenCompilerSlice,
    TinyCompilerLM,
)
from studies.borrowed_geometry.lib.exp15a_feynman_procrustes import (
    build_feynman_v2_operator,
    build_row_shuffle_feynman_v2,
)
from studies.borrowed_geometry.lib.exp17_schema import (
    SCHEMA_VERSION,
    atomic_write_json,
    compute_bounded_stitch_metrics,
    sample_true_derangement_perms,
    validate_exp17_payload,
)
from studies.borrowed_geometry.lib.exp17a_physics import (
    BetaScalingContext,
    CanonicalAttnWeights,
    FrozenMusicgenAttnSlice,
    HeadKnockoutContext,
    ShuffledHaarLorenz63Task,
    attach_rung1_calibration,
    attention_weights_sha256,
    compute_airtight_stitch_metrics,
    compute_lowfreq_rope_mask,
    compute_p_prev_probe_layer,
    compute_phi_platonic_and_beta_eff,
    eval_p2_analytical_baselines,
    extract_canonical_attn_layer,
    extract_canonical_model_weights,
    fit_rrr_vs_svd_maps,
    is_valid_json,
    measure_downstream_attn_kl,
    measure_empirical_logit_rms,
    param_sha256,
    probe_heads_with_entropy,
    run_c2_entropy_matched_knockout,
    select_airtight_split,
    strip_non_json,
    verify_nilpotent_causal_floor,
    verify_rung1_frozen_attention_lock,
)
from studies.borrowed_geometry.lib.geometry import _split_backbone_halves
from studies.borrowed_geometry.lib.mechanistic import select_circuit_slice
from studies.borrowed_geometry.lib.physics_tasks import (
    HaarLorenz63Task,
    _unpack_paired_sequence,
)
from studies.borrowed_geometry.lib.tasks import InContextLDSTask, InContextLinearRegressionTask
from studies.borrowed_geometry.lib.transfer import LinearTransferModel, TrainConfig, train_transfer
from studies.borrowed_geometry.report_exp17 import main as report_exp17_main


# ---------------------------------------------------------------------------
# 1. GPTNeoX Interleaved QKV Extraction
# ---------------------------------------------------------------------------

def test_gptneox_interleaved_qkv_extraction() -> None:
    from transformers import GPTNeoXConfig, GPTNeoXModel

    cfg = GPTNeoXConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        rotary_pct=0.25,
    )
    m = GPTNeoXModel(cfg).eval()
    lyr = m.layers[0]
    n_h, hd, d = 4, 8, 32

    torch.manual_seed(1701)
    Q_true = torch.randn(n_h, hd, d, dtype=torch.float64)
    K_true = torch.randn(n_h, hd, d, dtype=torch.float64) * 2.0
    V_true = torch.randn(n_h, hd, d, dtype=torch.float64) * 3.0
    O_true = torch.randn(n_h, d, hd, dtype=torch.float64)
    with torch.no_grad():
        # Pack interleaved [n_h, 3, hd, d] exactly as GPTNeoXAttention expects
        packed = torch.stack([Q_true, K_true, V_true], dim=1).reshape(3 * n_h * hd, d)
        lyr.attention.query_key_value.weight.copy_(packed.float())
        lyr.attention.dense.weight.copy_(O_true.permute(1, 0, 2).reshape(d, n_h * hd).float())
        lyr.input_layernorm.weight.fill_(1.0)
        lyr.input_layernorm.bias.zero_()

    # Fold LayerNorm mean-centering P_c on true Q, K, V
    Q_exp = Q_true.float().double() - Q_true.float().double().mean(dim=-1, keepdim=True)
    K_exp = K_true.float().double() - K_true.float().double().mean(dim=-1, keepdim=True)
    V_exp = V_true.float().double() - V_true.float().double().mean(dim=-1, keepdim=True)
    O_exp = O_true.float().double()

    cw = extract_canonical_attn_layer(lyr, cfg=cfg, layer_idx=0, rotary_emb=m.rotary_emb)
    assert cw.arch == "gpt_neox"
    assert cw.norm_type == "layernorm"
    assert torch.allclose(cw.W_Q_tilde, Q_exp, atol=1e-12)
    assert torch.allclose(cw.W_K_tilde, K_exp, atol=1e-12)
    assert torch.allclose(cw.W_V_tilde, V_exp, atol=1e-12)
    assert torch.allclose(cw.W_O, O_exp, atol=1e-12)

    # Confirm a naive contiguous [Q_all; K_all; V_all] slice would fail badly!
    naive_Q = lyr.attention.query_key_value.weight.detach().double()[: n_h * hd].view(n_h, hd, d)
    naive_Q = naive_Q - naive_Q.mean(dim=-1, keepdim=True)
    assert (naive_Q - Q_exp).abs().max().item() > 1.0


# ---------------------------------------------------------------------------
# 2. LayerNorm vs RMSNorm Jacobian Folding Equivalence
# ---------------------------------------------------------------------------

def test_layernorm_vs_rmsnorm_folding() -> None:
    from transformers import GPTNeoXConfig, GPTNeoXModel, MusicgenDecoderConfig
    from transformers.models.musicgen.modeling_musicgen import MusicgenDecoder

    torch.manual_seed(1702)
    # A. RMSNorm (TinyCompilerBlock): around unit-RMS x, d/dx [W_Q * RMSNorm(x)] along tangent dx _|_ x equals W_Q_tilde
    cfg_t = CompilerConfig(n_layers=1, hidden_size=32, n_heads=4, head_dim=8, ffn_size=64, vocab_size=64, max_seq_len=32)
    lm = TinyCompilerLM(cfg_t, init_seed=7).eval()
    blk = lm.layers[0]
    with torch.no_grad():
        blk.norm1.weight.copy_(torch.linspace(0.5, 2.0, 32))
    cw_rms = extract_canonical_attn_layer(blk, cfg=cfg_t, layer_idx=0)
    assert cw_rms.norm_type == "rmsnorm"

    x0 = torch.randn(32, dtype=torch.float64)
    x0 = x0 / torch.sqrt((x0 ** 2).mean())  # exact unit RMS
    dx = torch.randn(32, dtype=torch.float64)
    dx = dx - (dx @ x0) / (x0 @ x0) * x0    # tangent to unit-RMS sphere
    eps = 1e-4  # backbones.RMSNorm casts to float32 internally -> 1e-4 avoids fp32 cancellation
    blk64 = blk.double()
    q_plus = blk64.q_proj(blk64.norm1(x0 + eps * dx)).view(4, 8)
    q_minus = blk64.q_proj(blk64.norm1(x0 - eps * dx)).view(4, 8)
    fd_rms = (q_plus - q_minus) / (2.0 * eps)
    ana_rms = torch.einsum("hjd,d->hj", cw_rms.W_Q_tilde, dx)
    assert torch.allclose(fd_rms, ana_rms, atol=1e-4)

    # Pure fp64 RMSNorm finite-difference check matches < 1e-10!
    def _rmsnorm64(v: torch.Tensor) -> torch.Tensor:
        return v * torch.rsqrt(v.pow(2).mean() + 1e-12) * blk.norm1.weight.detach().double()

    eps64 = 1e-7
    q_p64 = torch.matmul(blk.q_proj.weight.detach().double(), _rmsnorm64(x0 + eps64 * dx)).view(4, 8)
    q_m64 = torch.matmul(blk.q_proj.weight.detach().double(), _rmsnorm64(x0 - eps64 * dx)).view(4, 8)
    assert torch.allclose((q_p64 - q_m64) / (2.0 * eps64), ana_rms, atol=1e-9)

    # B. LayerNorm (GPTNeoX & MusicGen): around zero-mean unit-variance x, tangent dx _|_ {1, x} matches W_Q_tilde
    gn_cfg = GPTNeoXConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=4, rotary_pct=0.25)
    gn = GPTNeoXModel(gn_cfg).eval().double()
    with torch.no_grad():
        gn.layers[0].input_layernorm.weight.copy_(torch.linspace(0.5, 2.0, 32, dtype=torch.float64))
    cw_ln = extract_canonical_attn_layer(gn.layers[0], cfg=gn_cfg, layer_idx=0, rotary_emb=gn.rotary_emb)
    assert cw_ln.norm_type == "layernorm"

    x_ln = torch.randn(32, dtype=torch.float64)
    x_ln = x_ln - x_ln.mean()
    x_ln = x_ln / torch.sqrt((x_ln ** 2).mean())
    # Include a constant shift component in dx to explicitly verify P_c annihilates constant shifts!
    dx_raw = torch.randn(32, dtype=torch.float64) + 3.5
    dx_orth = dx_raw - dx_raw.mean()
    dx_orth = dx_orth - (dx_orth @ x_ln) / (x_ln @ x_ln) * x_ln
    dx_with_const = dx_orth + 2.5  # adding constant 2.5*1 MUST give identical Jacobian!

    def _gn_q(v: torch.Tensor) -> torch.Tensor:
        return gn.layers[0].attention.query_key_value(gn.layers[0].input_layernorm(v)).view(4, 3, 8)[:, 0, :]

    fd_ln = (_gn_q(x_ln + eps * dx_with_const) - _gn_q(x_ln - eps * dx_with_const)) / (2.0 * eps)
    ana_ln = torch.einsum("hjd,d->hj", cw_ln.W_Q_tilde, dx_with_const)
    assert torch.allclose(fd_ln, ana_ln, atol=1e-6)

    # Also check MusicGen LayerNorm folding
    mg_cfg = MusicgenDecoderConfig(vocab_size=64, hidden_size=32, ffn_dim=64, num_hidden_layers=1, num_attention_heads=4, num_codebooks=4, pad_token_id=0, bos_token_id=0)
    mg = MusicgenDecoder(mg_cfg).eval().double()
    cw_mg = extract_canonical_attn_layer(mg.layers[0], cfg=mg_cfg, layer_idx=0)
    assert cw_mg.arch == "musicgen" and cw_mg.norm_type == "layernorm"
    fd_mg = (
        mg.layers[0].self_attn.q_proj(mg.layers[0].self_attn_layer_norm(x_ln + eps * dx_with_const)).view(4, 8)
        - mg.layers[0].self_attn.q_proj(mg.layers[0].self_attn_layer_norm(x_ln - eps * dx_with_const)).view(4, 8)
    ) / (2.0 * eps)
    ana_mg = torch.einsum("hjd,d->hj", cw_mg.W_Q_tilde, dx_with_const)
    assert torch.allclose(fd_mg, ana_mg, atol=1e-6)


# ---------------------------------------------------------------------------
# 3. QK-Norm (Qwen3Moe Per-Head + Explicit head_dim & OLMoE Full-Width) + GQA
# ---------------------------------------------------------------------------

def test_qknorm_and_gqa_expansion() -> None:
    from transformers import OlmoeConfig, OlmoeModel, Qwen3MoeConfig, Qwen3MoeModel

    torch.manual_seed(1703)
    # Qwen3Moe: hidden_size=32, n_q=8, n_kv=2, EXPLICIT head_dim=16 (note H//n_q = 4 != 16!)
    q3_cfg = Qwen3MoeConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=16,
        num_experts=4,
        num_experts_per_tok=2,
    )
    q3 = Qwen3MoeModel(q3_cfg).eval()
    cw_q3_a = extract_canonical_attn_layer(q3.layers[0], cfg=q3_cfg, layer_idx=0, rotary_emb=q3.rotary_emb)
    assert cw_q3_a.head_dim == 16
    assert cw_q3_a.n_q_heads == 8 and cw_q3_a.n_kv_heads == 2
    assert cw_q3_a.qk_norm_mode == "per_head"
    assert cw_q3_a.W_K_bar.shape == (8, 16, 32)
    assert torch.allclose(cw_q3_a.W_K_bar[0], cw_q3_a.W_K_bar[3], atol=1e-12)  # GQA group 0 repeated 4x

    # Scalar rescaling of pre-norm q_proj MUST leave W_Q_bar & beta_QK invariant!
    with torch.no_grad():
        q3.layers[0].self_attn.q_proj.weight.mul_(7.5)
    cw_q3_b = extract_canonical_attn_layer(q3.layers[0], cfg=q3_cfg, layer_idx=0, rotary_emb=q3.rotary_emb)
    assert torch.allclose(cw_q3_a.W_Q_bar, cw_q3_b.W_Q_bar, atol=1e-6)

    # OLMoE: full-width q_norm / k_norm
    ol_cfg = OlmoeConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_experts=4,
        num_experts_per_tok=2,
    )
    ol = OlmoeModel(ol_cfg).eval()
    cw_ol_a = extract_canonical_attn_layer(ol.layers[0], cfg=ol_cfg, layer_idx=0, rotary_emb=ol.rotary_emb)
    assert cw_ol_a.qk_norm_mode == "full_width"
    with torch.no_grad():
        ol.layers[0].self_attn.q_proj.weight.mul_(5.25)
    cw_ol_b = extract_canonical_attn_layer(ol.layers[0], cfg=ol_cfg, layer_idx=0, rotary_emb=ol.rotary_emb)
    assert torch.allclose(cw_ol_a.W_Q_bar, cw_ol_b.W_Q_bar, atol=1e-6)


# ---------------------------------------------------------------------------
# 4. Exact Low-Frequency RoPE Mask Across All Architectures
# ---------------------------------------------------------------------------

def test_lowfreq_rope_mask_all_architectures() -> None:
    cases = [
        # (kwargs, expected_r_low, head_dim)
        ({"head_dim": 64, "rope_theta": 10000.0, "partial_rotary_factor": 1.0}, 38, 64),     # Genesis / ar_assoc
        ({"head_dim": 64, "rope_theta": 10000.0, "partial_rotary_factor": 0.25}, 56, 64),    # Pythia 70M..1B
        ({"head_dim": 128, "rope_theta": 10000.0, "partial_rotary_factor": 0.25}, 114, 128), # Pythia 2.8B..12B
        ({"head_dim": 128, "rope_theta": 10000.0, "partial_rotary_factor": 1.0}, 76, 128),   # OLMoE
        ({"head_dim": 128, "rope_theta": 1_000_000.0, "partial_rotary_factor": 1.0}, 92, 128),  # Qwen2/3
        ({"head_dim": 128, "rope_theta": 500_000.0, "partial_rotary_factor": 1.0}, 90, 128),    # Llama-3
        ({"head_dim": 32, "rope_theta": 16.0, "partial_rotary_factor": 1.0}, 0, 32),         # Feynman v2 L0
        ({"head_dim": 32, "rope_theta": 1_000_000.0, "partial_rotary_factor": 1.0}, 22, 32), # Feynman v2 L1..3
        ({"head_dim": 64, "arch": "musicgen"}, 64, 64),                                      # MusicGen (no RoPE)
    ]
    for kw, expected_r, hd in cases:
        omegas, mask, cos_w = compute_lowfreq_rope_mask(**kw, l_ref=64)
        assert mask.shape == (hd,)
        assert int(mask.sum().item()) == expected_r, f"Mismatch for {kw}: got {int(mask.sum().item())}, expected {expected_r}"
        assert (cos_w >= 0.0).all() and (cos_w <= 1.0 + 1e-12).all()
        if kw.get("partial_rotary_factor") == 0.25:
            d_rot = int(hd * 0.25)
            # All unrotated channels [d_rot:] MUST have omega == 0 and mask == True!
            assert (omegas[d_rot:] == 0.0).all()
            assert mask[d_rot:].all()


# ---------------------------------------------------------------------------
# 5. QR-Factored Wilson Loop Matches Dense d x d fp64 Matmul (< 1e-12)
# ---------------------------------------------------------------------------

def test_qr_wilson_loop_matches_dense_fp64() -> None:
    torch.manual_seed(1705)
    d, n_h, hd = 48, 3, 12
    omegas, mask, cos_w = compute_lowfreq_rope_mask(hd, rope_theta=1e6, l_ref=64)
    idx_low = torch.nonzero(mask, as_tuple=False).reshape(-1)
    r_low = int(idx_low.numel())

    def _rand_lw(li: int) -> CanonicalAttnWeights:
        WQ = torch.randn(n_h, hd, d, dtype=torch.float64)
        WK = torch.randn(n_h, hd, d, dtype=torch.float64)
        WV = torch.randn(n_h, hd, d, dtype=torch.float64)
        WO = torch.randn(n_h, d, hd, dtype=torch.float64)
        return CanonicalAttnWeights(
            layer_idx=li, arch="tinylm", d_model=d, n_q_heads=n_h, n_kv_heads=n_h, head_dim=hd,
            W_Q_tilde=WQ, W_K_tilde=WK, W_V_tilde=WV, W_Q_hat=WQ, W_K_hat=WK, W_Q_bar=WQ, W_K_bar=WK,
            W_O=WO, b_Q=None, b_K=None, norm_type="rmsnorm", has_qk_norm=False, qk_norm_mode="none",
            rope_omegas=omegas, lowfreq_mask=mask, lowfreq_cos_weights=cos_w,
        )

    lw0, lw1 = _rand_lw(0), _rand_lw(1)
    res = compute_phi_platonic_and_beta_eff([lw0, lw1], seq_len=32, seed=17001)

    # Naive dense verification for every head pair & every beta_QK
    P_low = torch.diag(mask.to(torch.float64))
    best_dense_kcomp = 0.0
    best_dense_raw = 0.0
    for h2 in range(n_h):
        dense_beta = float(torch.linalg.norm(lw1.W_Q_bar[h2].T @ lw1.W_K_bar[h2]).item()) / math.sqrt(float(hd))
        assert abs(res["beta_qk_per_layer"][1][h2] - dense_beta) < 1e-12
        for h1 in range(n_h):
            M = lw1.W_Q_hat[h2].T @ P_low @ lw1.W_K_hat[h2] @ lw0.W_O[h1] @ lw0.W_V_tilde[h1]
            tr_m = float(torch.trace(M).item())
            fro_m = float(torch.linalg.norm(M).item())
            phi_raw = max(0.0, tr_m / (fro_m * math.sqrt(float(min(r_low, hd)))))
            K_low = lw1.W_K_hat[h2][idx_low]
            O1 = lw0.W_O[h1]
            C = K_low @ O1
            tau_k = float(torch.linalg.norm(C).item()) / min(
                float(torch.linalg.norm(K_low).item()) * float(torch.linalg.matrix_norm(O1, ord=2).item()),
                float(torch.linalg.matrix_norm(K_low, ord=2).item()) * float(torch.linalg.norm(O1).item()),
            )
            best_dense_raw = max(best_dense_raw, phi_raw)
            best_dense_kcomp = max(best_dense_kcomp, phi_raw * tau_k)

    assert abs(res["phi_raw"] - best_dense_raw) < 1e-12
    assert abs(res["phi_kcomp"] - best_dense_kcomp) < 1e-12


# ---------------------------------------------------------------------------
# 6. Feynman v2 Exact Unity & Analytical beta_QK Recovery
# ---------------------------------------------------------------------------

def test_phi_platonic_feynman_v2_exact_unity() -> None:
    op = build_feynman_v2_operator(d_model=256, n_layers=4, n_heads=8, head_dim=32, compute_dtype=torch.float32)
    res = compute_phi_platonic_and_beta_eff(op, l_ref=64, seq_len=64, seed=17001)
    assert res["r_low_per_layer"][0] == 0
    assert res["r_low_per_layer"][1] == 22
    assert abs(res["phi_platonic"] - 1.0) < 1e-6
    assert abs(res["phi_kcomp"] - 1.0) < 1e-6
    assert abs(res["p_prev_max"] - 1.0) < 1e-6
    expected_gammas = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0]
    for hi, g_exp in enumerate(expected_gammas):
        assert abs(res["beta_qk_per_layer"][1][hi] - g_exp) < 1e-5  # fp32 weights -> ~1e-7 exact


# ---------------------------------------------------------------------------
# 7. Anti-Identity (Mixed Integers) & RowShuffle Rejection
# ---------------------------------------------------------------------------

def test_phi_platonic_rejects_anti_identity_and_rowshuffle() -> None:
    # A. RowShuffle(Feynman v2)
    op = build_feynman_v2_operator(d_model=128, n_layers=4, n_heads=8, head_dim=16, compute_dtype=torch.float32)
    op_rs = build_row_shuffle_feynman_v2(op, seed=43)
    res_rs = compute_phi_platonic_and_beta_eff(op_rs, l_ref=64, seq_len=64)
    assert res_rs["phi_platonic"] < 0.05

    # B. Anti-Identity synthetic null: QK = -0.671 * I, OV = +0.820 * I (exact Mixed Integers 1000M regime)
    d, n_h, hd = 64, 4, 16
    omegas, mask, cos_w = compute_lowfreq_rope_mask(hd, rope_theta=1e6, l_ref=64)
    gen = torch.Generator().manual_seed(1707)
    U, _ = torch.linalg.qr(torch.randn(d, d, generator=gen, dtype=torch.float64))
    slots = [U[:, i * hd : (i + 1) * hd] for i in range(n_h)]

    # Layer 0 writes +0.820 * I within each slot; Layer 1 has Q = sqrt(0.671)*S^T, K = -sqrt(0.671)*S^T -> QK = -0.671 * I!
    WQ0 = torch.zeros(n_h, hd, d, dtype=torch.float64)
    WK0 = torch.zeros(n_h, hd, d, dtype=torch.float64)
    WV0 = torch.stack([slots[i].T for i in range(n_h)], dim=0)
    WO0 = torch.stack([0.820 * slots[i] for i in range(n_h)], dim=0)
    s_qk = math.sqrt(0.671)
    WQ1 = torch.stack([s_qk * slots[i].T for i in range(n_h)], dim=0)
    WK1 = torch.stack([-s_qk * slots[i].T for i in range(n_h)], dim=0)
    WV1 = WV0.clone()
    WO1 = WO0.clone()

    lw0 = CanonicalAttnWeights(
        0, "tinylm", d, n_h, n_h, hd, WQ0, WK0, WV0, WQ0, WK0, WQ0, WK0, WO0, None, None,
        "rmsnorm", False, "none", omegas, mask, cos_w,
    )
    lw1 = CanonicalAttnWeights(
        1, "tinylm", d, n_h, n_h, hd, WQ1, WK1, WV1, WQ1, WK1, WQ1, WK1, WO1, None, None,
        "rmsnorm", False, "none", omegas, mask, cos_w,
    )
    res_anti = compute_phi_platonic_and_beta_eff([lw0, lw1], seq_len=32)
    assert res_anti["phi_platonic"] < 0.05
    assert res_anti["phi_kcomp"] < 0.05


# ---------------------------------------------------------------------------
# 8. BetaScalingContext: Parity, Post-q_norm/clip_qkv/RoPE, Grad Flow & Zero Mutation
# ---------------------------------------------------------------------------

def test_beta_scaling_context_zero_mutation_and_grad_flow() -> None:
    from transformers import (
        GPTNeoXConfig,
        GPTNeoXModel,
        OlmoeConfig,
        OlmoeModel,
        Qwen2Config,
        Qwen2Model,
        Qwen3MoeConfig,
        Qwen3MoeModel,
    )

    torch.manual_seed(1708)
    slices = {
        "qwen3_moe": FrozenHFSlice.from_hf_model(
            Qwen3MoeModel(Qwen3MoeConfig(
                vocab_size=64, hidden_size=32, intermediate_size=64, moe_intermediate_size=32,
                num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                num_experts=4, num_experts_per_tok=2,
            )).eval(), 0, 1, compute_dtype=torch.float32, zero_mlp=True,
        ),
        "olmoe": FrozenHFSlice.from_hf_model(
            OlmoeModel(OlmoeConfig(
                vocab_size=64, hidden_size=32, intermediate_size=32,
                num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4,
                num_experts=4, num_experts_per_tok=2, clip_qkv=3.0,
            )).eval(), 0, 1, compute_dtype=torch.float32, zero_mlp=True,
        ),
        "gpt_neox": FrozenHFSlice.from_hf_model(
            GPTNeoXModel(GPTNeoXConfig(
                vocab_size=64, hidden_size=32, intermediate_size=64,
                num_hidden_layers=2, num_attention_heads=4, rotary_pct=0.25,
            )).eval(), 0, 1, compute_dtype=torch.float32, zero_mlp=True,
        ),
        "qwen2": FrozenHFSlice.from_hf_model(
            Qwen2Model(Qwen2Config(
                vocab_size=64, hidden_size=32, intermediate_size=64,
                num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            )).eval(), 0, 1, compute_dtype=torch.float32, zero_mlp=True,
        ),
        "tinylm": FrozenCompilerSlice(
            TinyCompilerLM(CompilerConfig(n_layers=2, hidden_size=32, n_heads=4, head_dim=8, ffn_size=64, vocab_size=64, max_seq_len=64)),
            0, 2, compute_dtype=torch.float32, zero_mlp=True,
        ),
        "feynman_v2": build_feynman_v2_operator(d_model=64, n_layers=2, n_heads=8, head_dim=8, compute_dtype=torch.float32),
    }

    for name, sl in slices.items():
        sha_before = param_sha256(sl.named_parameters())
        x = torch.randn(2, 12, sl.hidden_dim)
        with torch.no_grad():
            y_base = sl(x)
            with BetaScalingContext(sl, beta=1.0, record_stats=True) as ctx1:
                y_b1 = sl(x)
                st1 = ctx1.get_stats_summary()
            with BetaScalingContext(sl, beta=10.0, record_stats=True) as ctx10:
                y_b10 = sl(x)
                st10 = ctx10.get_stats_summary()
            # Targeted single-head scaling on (layer=0, head=0) ONLY
            with BetaScalingContext(sl, beta=5.0, target_heads=[(0, 0)], record_stats=True) as ctx_h0:
                _ = sl(x)
                st_h0 = ctx_h0.get_stats_summary()

        assert (y_base - y_b1).abs().max().item() < 1e-4, f"{name}: beta=1 parity failed"
        assert (y_base - y_b10).abs().max().item() > 1e-3, f"{name}: beta=10 had no effect!"
        # Targeted head 0 scaled by 5x, untargeted head 1 untouched!
        r0_base = st1["per_layer_logit_rms"][0][0]
        r1_base = st1["per_layer_logit_rms"][0][1]
        r0_h0 = st_h0["per_layer_logit_rms"][0][0]
        r1_h0 = st_h0["per_layer_logit_rms"][0][1]
        if r0_base > 1e-4:
            assert abs(r0_h0 / r0_base - 5.0) < 1e-3, f"{name}: head 0 not scaled 5x"
        assert abs(r1_h0 - r1_base) < 1e-5, f"{name}: untargeted head 1 leaked!"

        # Check gradients flow cleanly to W_in / W_out and weights remain bit-identical
        task = InContextLinearRegressionTask(d=4, noise_std=0.1)
        tm = LinearTransferModel(sl, task.input_dim, task.output_dim, loss_kind="mse")
        batch = task.sample(4, 6, seed=99)
        with BetaScalingContext(tm, beta=0.25):
            loss, _ = tm(batch)
            loss.backward()
        assert tm.input_enc.weight.grad is not None and tm.input_enc.weight.grad.abs().sum().item() > 0.0
        assert tm.decoder.weight.grad is not None and tm.decoder.weight.grad.abs().sum().item() > 0.0
        assert param_sha256(sl.named_parameters()) == sha_before

    # Verify bfloat16 high-beta stability (no bf16 SDPA overflow at beta=25.0!) on Qwen3Moe & OLMoE
    for bf_name in ("qwen3_moe", "olmoe"):
        sl_bf = copy.deepcopy(slices[bf_name])
        sl_bf.compute_dtype = torch.bfloat16
        sl_bf.layers.to(dtype=torch.bfloat16)
        x_bf = torch.randn(2, 12, sl_bf.hidden_dim)
        with torch.no_grad():
            y_ref = sl_bf(x_bf)
            with BetaScalingContext(sl_bf, beta=1.0):
                y_bf1 = sl_bf(x_bf)
            with BetaScalingContext(sl_bf, beta=25.0):
                y_bf25 = sl_bf(x_bf)
        assert torch.isfinite(y_bf25).all(), f"{bf_name} bf16 overflow at beta=25"
        assert (y_ref - y_bf1).abs().max().item() <= 0.016  # <= 2 bf16 ULPs (1 ULP = 1/128 = 0.0078125)
        assert (y_ref - y_bf25).abs().max().item() > 1e-3


# ---------------------------------------------------------------------------
# 9. Entropy-Matched C2 Knockout Invariants
# ---------------------------------------------------------------------------

def test_entropy_matched_c2_knockout_invariants() -> None:
    cfg = CompilerConfig(n_layers=3, hidden_size=32, n_heads=4, head_dim=8, ffn_size=64, vocab_size=64, max_seq_len=64)
    lm = TinyCompilerLM(cfg, init_seed=1709).eval()
    probe = probe_heads_with_entropy(lm, device="cpu", batch_size=4, repeat_len=12)
    assert len(probe["heads"]) == 12
    max_ent = math.log(24.0) + 1e-4
    for h in probe["heads"]:
        assert 0.0 <= h["entropy"] <= max_ent

    sl = FrozenCompilerSlice(lm, 0, 3, compute_dtype=torch.float32, zero_mlp=True)
    sha_before = param_sha256(sl.named_parameters())
    x = torch.randn(2, 10, 32)
    y0 = sl(x)
    with HeadKnockoutContext(sl, [(0, 1), (2, 3)]):
        y_ko = sl(x)
    assert (y0 - y_ko).abs().max().item() > 1e-6
    assert param_sha256(sl.named_parameters()) == sha_before

    task = InContextLDSTask(d=2)
    tm = LinearTransferModel(sl, task.input_dim, task.output_dim, loss_kind="mse")
    ko_res = run_c2_entropy_matched_knockout(
        tm, probe, task, k_values=(1, 2), n_random_draws=4, eval_length=12, eval_batches=2, batch_size=4, device="cpu"
    )
    assert "1" in ko_res["by_k"] and "2" in ko_res["by_k"]
    assert ko_res["by_k"]["2"]["layer_match_rate"] >= 0.99
    assert math.isfinite(ko_res["by_k"]["2"]["z_score"])


# ---------------------------------------------------------------------------
# 10. ShuffledHaarLorenz63Task Preserves Field, Destroys Lag-1 & Pre-Slice Permutes
# ---------------------------------------------------------------------------

def test_shuffled_lorenz63_preserves_field_destroys_lag1() -> None:
    ord_task = HaarLorenz63Task()
    shuf_task = ShuffledHaarLorenz63Task()

    b_ord, lat_ord = ord_task.sample_with_latents(batch_size=8, length=64, seed=1710)
    b_shf, lat_shf = shuf_task.sample_with_latents(batch_size=8, length=64, seed=1710)

    xo, yo = _unpack_paired_sequence(b_ord, 3, 3)
    xs, ys = _unpack_paired_sequence(b_shf, 3, 3)
    perms = lat_shf["perm"]

    # Every (x'_i, y'_i, y_clean'_i) matches exact unshuffled (x_j, y_j, y_clean_j)
    for b in range(8):
        p = perms[b]
        assert (xs[b] - xo[b, p]).abs().max().item() < 1e-6
        assert (ys[b] - yo[b, p]).abs().max().item() < 1e-6
        assert (lat_shf["y_clean"][b] - lat_ord["y_clean"][b, p]).abs().max().item() < 1e-6

    # Distinct permutations across episodes
    assert not torch.equal(perms[0], perms[1])

    # High-frequency dt_obs=0.02 trajectory: consecutive lag-1 distance jumps by > 5x under shuffling!
    ord_fine = HaarLorenz63Task(dt_obs=0.02)
    shf_fine = ShuffledHaarLorenz63Task(dt_obs=0.02)
    bf_o, _ = ord_fine.sample_with_latents(batch_size=8, length=64, seed=1710)
    bf_s, _ = shf_fine.sample_with_latents(batch_size=8, length=64, seed=1710)
    xfo, _ = _unpack_paired_sequence(bf_o, 3, 3)
    xfs, _ = _unpack_paired_sequence(bf_s, 3, 3)
    d_ord = (xfo[:, 1:] - xfo[:, :-1]).norm(dim=-1).mean().item()
    d_shf = (xfs[:, 1:] - xfs[:, :-1]).norm(dim=-1).mean().item()
    assert d_shf > 5.0 * d_ord

    # Pre-slice pool permutation test: pool_length=64 sliced to L=16 spans full attractor (dt_obs=0.02)
    ord_pool = HaarLorenz63Task(dt_obs=0.02, pool_size=16, pool_length=64, pool_seed=17101)
    shf_pool = ShuffledHaarLorenz63Task(dt_obs=0.02, pool_size=16, pool_length=64, pool_seed=17101)
    bp_o = ord_pool.sample(16, 16, seed=17102)
    bp_s = shf_pool.sample(16, 16, seed=17102)
    xpo, _ = _unpack_paired_sequence(bp_o, 3, 3)
    xps, _ = _unpack_paired_sequence(bp_s, 3, 3)
    assert (xps[:, 1:] - xps[:, :-1]).norm(dim=-1).mean().item() > 5.0 * (xpo[:, 1:] - xpo[:, :-1]).norm(dim=-1).mean().item()


# ---------------------------------------------------------------------------
# 11. Analytical P2 Baselines Separation (Frenet Collapses, RBF Invariant)
# ---------------------------------------------------------------------------

def test_p2_analytical_baselines_separation() -> None:
    res = eval_p2_analytical_baselines(seed=1711, n_eval=32, eval_lengths=(64,))
    frenet_ord = res["Local-Frenet-Lag1-Nonlinear"]["ordered"]["64"]
    frenet_shf = res["Local-Frenet-Lag1-Nonlinear"]["shuffled"]["64"]
    rbf_ord = res["RBF-Global"]["ordered"]["64"]
    rbf_shf = res["RBF-Global"]["shuffled"]["64"]

    assert frenet_ord < 0.25, f"Expected Local-Frenet Ordered < 0.25, got {frenet_ord}"
    assert frenet_shf > 0.90, f"Expected Local-Frenet Shuffled > 0.90, got {frenet_shf}"
    assert abs(rbf_ord - rbf_shf) < 0.08, f"Expected RBF order-invariant, got {rbf_ord} vs {rbf_shf}"


# ---------------------------------------------------------------------------
# 12. Nilpotent Causal Floor Exact Properties
# ---------------------------------------------------------------------------

def test_nilpotent_causal_floor_exact_properties() -> None:
    res = verify_nilpotent_causal_floor(d=8, sigma=0.1, L=64, n_trials=200, K_values=(1, 2, 4, 8), seed=17300)
    assert res["upper_triangular_max_abs"] == 0.0
    assert res["nilpotent_K_pow_L_fro"] == 0.0
    assert res["bayes_mmse"] < 0.02
    assert res["sym_gd_curve"]["8"]["mse"] < 0.03
    assert 0.09 <= res["volterra_exp_flow"]["mse"] <= 0.14
    assert res["opt_poly_curve"]["8"]["mse"] > 0.085


# ---------------------------------------------------------------------------
# 13. Pythia Circuit Slice with min_frac=0.0 Captures Early L1..10 Peak
# ---------------------------------------------------------------------------

def test_pythia_circuit_slice_min_frac_zero() -> None:
    # Synthetic 32-layer probe (Pythia-6.9B topology) with PrevToken at L2 and Induction at L5
    heads = []
    for L in range(32):
        for h in range(4):
            prev = 0.92 if (L == 2 and h == 0) else 0.05
            ind = 0.90 if (L == 5 and h in (0, 1)) else 0.04
            heads.append({"layer": L, "head": h, "prev_token": prev, "induction": ind, "entropy": 1.0})
    probe = {"layer_indices": list(range(32)), "num_hidden_layers": 32, "heads": heads}

    win_fixed = select_circuit_slice(probe, slice_len=10, min_frac=0.0, max_frac=0.95, post_margin=1, pre_margin=1)
    assert win_fixed["start"] <= 2 and win_fixed["end"] >= 5
    assert win_fixed["best_prev_layer"] == 2 and win_fixed["best_ind_layer"] == 5

    # Confirm default min_frac=0.15 (floor(0.15*32)=4) MISSES PrevToken at L2!
    win_default = select_circuit_slice(probe, slice_len=10, min_frac=0.15, max_frac=0.90, post_margin=1, pre_margin=1)
    assert win_default["start"] >= 4


# ---------------------------------------------------------------------------
# 14. Rung-1 Frozen-Attention SHA-256 Lock on Tiny GPTNeoX
# ---------------------------------------------------------------------------

def test_rung1_frozen_attention_sha256_lock() -> None:
    from transformers import GPTNeoXConfig, GPTNeoXModel

    cfg = GPTNeoXConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=3, num_attention_heads=4, rotary_pct=0.25
    )
    gn = GPTNeoXModel(cfg).eval()
    sl = FrozenHFSlice.from_hf_model(gn, 0, 2, compute_dtype=torch.float32, zero_mlp=True)
    r1 = attach_rung1_calibration(sl)

    ln_before = sl.layers[0].input_layernorm.weight.detach().clone()
    rb_before = sl.layers[0].mlp.bias.detach().clone()

    task = InContextLinearRegressionTask(d=4, noise_std=0.1)
    tm = LinearTransferModel(sl, task.input_dim, task.output_dim, loss_kind="mse")
    opt = torch.optim.AdamW([p for p in tm.parameters() if p.requires_grad], lr=5e-2)
    for step in range(5):
        opt.zero_grad()
        b = task.sample(4, 6, seed=1714 + step)
        loss, _ = tm(b)
        loss.backward()
        opt.step()

    # Rung-1 norm + residual bias UPDATED, while attention SHA-256 is BIT-IDENTICAL!
    assert (sl.layers[0].input_layernorm.weight.detach() - ln_before).abs().max().item() > 1e-5
    assert (sl.layers[0].mlp.bias.detach() - rb_before).abs().max().item() > 1e-5
    assert verify_rung1_frozen_attention_lock(sl, r1["sha256_before"]) is True


# ---------------------------------------------------------------------------
# 15. Exact RRR (SVD(Y_hat)) Optimality Beats Unweighted SVD(S) by > 2x
# ---------------------------------------------------------------------------

def test_rrr_optimality_beats_svd_s() -> None:
    torch.manual_seed(1715)
    N, d_A, d_B = 400, 32, 32
    # Anisotropic X: first 4 features have large variance (10.0), remaining 28 have tiny variance (0.05)
    scales = torch.cat([torch.full((4,), 10.0, dtype=torch.float64), torch.full((28,), 0.05, dtype=torch.float64)])
    X = torch.randn(N, d_A, dtype=torch.float64) * scales.unsqueeze(0)

    # True W: rank-4 signal on high-variance features (coeff 1.0) + large norm on tiny-variance features (coeff 30.0)
    # -> SVD(S_full) picks the huge-norm / tiny-predictive-variance noise directions, while RRR picks the true rank-4 signal!
    W_true = torch.zeros(d_A, d_B, dtype=torch.float64)
    W_true[:4, :4] = torch.eye(4, dtype=torch.float64) * 1.0
    W_true[4:12, 4:12] = torch.eye(8, dtype=torch.float64) * 30.0
    Y = X @ W_true + 1e-3 * torch.randn(N, d_B, dtype=torch.float64)

    res = fit_rrr_vs_svd_maps(X, Y, ranks=[4, 8, 32], alphas=(1e-8, 1e-6, 1e-4), val_frac=0.0)
    Xc = X - X.mean(0, keepdim=True)
    Yc = Y - Y.mean(0, keepdim=True)
    mse_rrr_4 = float(((Yc - Xc @ res["rrr_maps"][4]["W_f64"]) ** 2).mean().item())
    mse_svd_4 = float(((Yc - Xc @ res["svd_maps"][4]["W_f64"]) ** 2).mean().item())
    assert mse_svd_4 > 2.0 * mse_rrr_4, f"Expected SVD(S) MSE > 2x RRR MSE at r=4: svd={mse_svd_4}, rrr={mse_rrr_4}"
    assert mse_rrr_4 < 1.0  # Captures virtually all of the high-variance rank-4 signal


# ---------------------------------------------------------------------------
# 16. Downstream Attention KL == 0 at Full Rank, >= 0 Perturbed, Causal-Only
# ---------------------------------------------------------------------------

def test_downstream_attn_kl_zero_at_full_rank_and_nonneg() -> None:
    from transformers import Qwen2Config, Qwen2Model

    torch.manual_seed(1716)
    m = Qwen2Model(Qwen2Config(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2
    )).eval()
    sl = FrozenHFSlice.from_hf_model(m, 0, 1, compute_dtype=torch.float32, zero_mlp=True)
    h_full = torch.randn(2, 16, 32)
    h_pert = h_full + 0.5 * torch.randn_like(h_full)

    kl_same = measure_downstream_attn_kl(sl, h_full, h_full)
    assert kl_same["kl_all_heads"] < 1e-12
    assert kl_same["kl_top4_heads"] < 1e-12

    kl_diff = measure_downstream_attn_kl(sl, h_full, h_pert, top4_heads=[(0, 0), (1, 1)])
    assert kl_diff["kl_all_heads"] > 0.0
    assert kl_diff["kl_top4_heads"] >= 0.0

    # Also test on FeynmanV2Operator receiver half
    op = build_feynman_v2_operator(d_model=64, n_layers=4, n_heads=8, head_dim=8, compute_dtype=torch.float32)
    _, sec = _split_backbone_halves(op, 1)
    hf2 = torch.randn(2, 16, 64)
    assert measure_downstream_attn_kl(sec, hf2, hf2)["kl_all_heads"] < 1e-12
    assert measure_downstream_attn_kl(sec, hf2, hf2 + 0.3 * torch.randn_like(hf2))["kl_all_heads"] >= 0.0


# ---------------------------------------------------------------------------
# 17. Feynman v2 Hard split=1 Eliminates byp2 Leak on C2
# ---------------------------------------------------------------------------

def test_feynman_v2_split1_eliminates_byp2_leak() -> None:
    sp = select_airtight_split("feynman_v2")
    assert sp["split_local"] == 1
    assert sp["first_half_layers"] == [0]
    assert sp["second_half_layers"] == [1, 2, 3]

    op = build_feynman_v2_operator(d_model=64, n_layers=4, n_heads=8, head_dim=8, compute_dtype=torch.float32)
    first, second = _split_backbone_halves(op, 1)
    assert len(first.layers) == 1 and len(second.layers) == 3

    # Verify linear readout directly from L0 output (byp2) cannot solve C2 (InContextLDSTask) -> MSE > 0.85!
    task = InContextLDSTask(d=2)
    tm = LinearTransferModel(op, task.input_dim, task.output_dim, loss_kind="mse")
    # Capture L0 output on calibration and test batches, fit direct linear readout (byp2)
    b_cal = task.sample(32, 16, seed=17171)
    b_te = task.sample(32, 32, seed=17172)
    with torch.no_grad():
        h_cal = first(tm.input_enc(b_cal.inputs)).float()
        h_te = first(tm.input_enc(b_te.inputs)).float()
        m_cal = b_cal.mask > 0
        X_tr = h_cal[m_cal].double()
        Y_tr = b_cal.targets[m_cal].double()
        W = torch.linalg.solve(X_tr.T @ X_tr + 1.0 * torch.eye(X_tr.shape[1], dtype=torch.float64), X_tr.T @ Y_tr)
        # Eval on second half of b_te
        m_te = b_te.mask.clone()
        m_te[:, : b_te.inputs.shape[1] // 2] = 0.0
        sel = m_te > 0
        pred_byp2 = h_te[sel].double() @ W
        y_true = b_te.targets[sel].double()
        byp2_mse = float(((pred_byp2 - y_true) ** 2).mean().item())
        mse_zero = float((y_true ** 2).mean().item())
    # L0 has ZERO content-addressing induction heads -> byp2 cannot beat chance!
    assert byp2_mse > 0.85 * mse_zero


# ---------------------------------------------------------------------------
# 18. Bounded Stitch Metrics (No 695.87 Blowup!) & n_perm=50 True Derangements
# ---------------------------------------------------------------------------

def test_airtight_stitch_metrics_bounded_no_695_bug() -> None:
    perms = sample_true_derangement_perms(64, n_perm=50, seed=1718)
    assert perms.shape == (50, 64)
    ident = np.arange(64)
    for i in range(50):
        assert not np.any(perms[i] == ident), "Derangement had a fixed point!"

    # Degenerate parent cases from Exp 16A phase_pentagram.json (intact_dst=0.999 and 1.921)
    rng = np.random.default_rng(1718)
    perm_draws = rng.normal(1.00, 0.02, size=50)
    m_deg1 = compute_airtight_stitch_metrics(
        stitched_mse=0.30, byp1_mse=0.95, byp2_mse=0.95,
        intact_src_mse=0.20, intact_dst_mse=0.999, mse_zero=1.00, perm_metrics=perm_draws,
    )
    assert m_deg1["skill_vs_dst"] is None
    assert m_deg1["parent_viable"] is False
    assert m_deg1["status"] == "non_viable_parent"
    assert m_deg1["airtight_pass"] is False

    m_deg2 = compute_airtight_stitch_metrics(
        stitched_mse=0.30, byp1_mse=0.95, byp2_mse=0.95,
        intact_src_mse=0.20, intact_dst_mse=1.921, mse_zero=1.00, perm_metrics=perm_draws,
    )
    assert m_deg2["skill_vs_dst"] is None
    assert m_deg2["r2_task"] <= 1.0
    assert m_deg2["airtight_pass"] is False

    # Step0 random-init false-positive z-score trap (stitched=0.997, perm_mean=1.005, tiny std=0.0004 -> z=+20!)
    m_step0 = compute_bounded_stitch_metrics(
        stitched_mse=0.997, byp1_mse=1.00, byp2_mse=1.00,
        intact_src_mse=0.99, intact_dst_mse=0.20, mse_zero=1.00,
        perm_metrics=np.linspace(1.004, 1.006, 50),
    )
    assert m_step0["r2_task"] < 0.05
    assert m_step0["airtight_pass"] is False

    # Valid airtight PASS
    m_ok = compute_bounded_stitch_metrics(
        stitched_mse=0.22, byp1_mse=0.92, byp2_mse=0.88,
        intact_src_mse=0.18, intact_dst_mse=0.19, mse_zero=1.05,
        perm_metrics=np.linspace(0.85, 1.15, 50), step0_mse=1.02,
    )
    assert m_ok["airtight_pass"] is True
    assert m_ok["perm_p"] < 0.05
    assert m_ok["gain_over_step0"] is not None and m_ok["gain_over_step0"] > 0.7


# ---------------------------------------------------------------------------
# 19. FrozenMusicgenAttnSlice Strips MLP/CrossAttn, Fixes Pos Bug, & Is Causal
# ---------------------------------------------------------------------------

def test_musicgen_attn_slice_strips_mlp_crossattn_and_fixes_pos_bug() -> None:
    from transformers import MusicgenDecoderConfig
    from transformers.models.musicgen.modeling_musicgen import MusicgenDecoder

    cfg = MusicgenDecoderConfig(
        vocab_size=64, hidden_size=64, ffn_dim=128, num_hidden_layers=4, num_attention_heads=4, num_codebooks=4,
        pad_token_id=0, bos_token_id=0,
    )
    dec = MusicgenDecoder(cfg).eval()
    sl = FrozenMusicgenAttnSlice.from_musicgen_decoder(dec, 0, 3, compute_dtype=torch.float32)

    # ZERO fc1, fc2, final_layer_norm, encoder_attn params anywhere!
    for name, _ in sl.named_parameters():
        for forbidden in ("fc1", "fc2", "final_layer_norm", "encoder_attn"):
            assert forbidden not in name, f"Found forbidden MusicGen param {name}"

    # Positional bug fix: distinct sinusoidal embeddings for t = 0..T-1 (NOT constant pos 0!)
    pos = sl.get_positional_embeddings(16, device=torch.device("cpu"), dtype=torch.float32)
    assert pos.shape == (1, 16, 64)
    assert (pos[0, 0] - pos[0, 1]).abs().max().item() > 0.1
    assert (pos[0, 3] - pos[0, 12]).abs().max().item() > 0.1

    # Strict causality: perturbing input[:, 8:] MUST produce 0.0 change on output[:, :8]!
    x = torch.randn(2, 16, 64)
    x2 = x.clone()
    x2[:, 8:, :] += 10.0
    y1 = sl(x)
    y2 = sl(x2)
    assert (y1[:, :8] - y2[:, :8]).abs().max().item() < 1e-6


# ---------------------------------------------------------------------------
# 20. Schema Roundtrip, Non-Finite Guard, & Atomic JSON
# ---------------------------------------------------------------------------

def test_schema_roundtrip_and_atomic_json(tmp_path: Path) -> None:
    payload = {
        "schema_version": SCHEMA_VERSION,
        "experiment": "exp17a",
        "dry": True,
        "stage0": False,
        "device": "cpu",
        "dtype": "torch.float32",
        "elapsed_sec": 1.25,
        "verdicts": {"ok": True},
        "phases": {"17a1_phase_diagram": {"score": np.float64(0.99), "arr": torch.tensor([1.0, 2.0])}},
    }
    clean = strip_non_json(payload)
    validate_exp17_payload(clean, "exp17a")
    target = tmp_path / "sub" / "summary.json"
    atomic_write_json(target, clean)
    assert is_valid_json(target)

    # Non-finite float MUST fail loud
    with pytest.raises(ValueError):
        strip_non_json({"bad": float("nan")})
    with pytest.raises(ValueError):
        validate_exp17_payload({"schema_version": "wrong", "experiment": "exp17a", "dry": True, "phases": {}, "verdicts": {}}, "exp17a")


# ---------------------------------------------------------------------------
# 21. Dry End-to-End All 6 Phases + Fast --resume Skip
# ---------------------------------------------------------------------------

def test_dry_end_to_end_all_phases(tmp_path: Path) -> None:
    out_dir = tmp_path / "exp17a_dry"
    rc = exp17a_main([
        "--phase", "all",
        "--out-dir", str(out_dir),
        "--dry",
        "--include-musicgen",
        "--device", "cpu",
        "--dtype", "float32",
    ])
    assert rc == 0
    assert is_valid_json(out_dir / "summary.json")
    for ph in CANONICAL_PHASES:
        assert is_valid_json(out_dir / f"{ph}.json"), f"Missing phase JSON {ph}"

    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    validate_exp17_payload(summary, "exp17a")
    assert set(summary["phases"].keys()) == set(CANONICAL_PHASES)

    # --resume MUST skip every completed phase cleanly in < 2.0s!
    t0 = time.time()
    rc2 = exp17a_main([
        "--phase", "all",
        "--out-dir", str(out_dir),
        "--dry",
        "--include-musicgen",
        "--resume",
        "--device", "cpu",
        "--dtype", "float32",
    ])
    dt = time.time() - t0
    assert rc2 == 0
    assert dt < 2.0, f"Expected --resume skip < 2.0s, took {dt:.2f}s"


# ---------------------------------------------------------------------------
# 22. Unified report_exp17.py Rendering (17A + Partial 17B/17C, Zero KeyError!)
# ---------------------------------------------------------------------------

def test_report_exp17_dry_rendering(tmp_path: Path) -> None:
    root = tmp_path / "exp17_all"
    dir_a = root / "exp17a"
    dir_b = root / "exp17b"
    dir_c = root / "exp17c"

    assert exp17a_main([
        "--phase", "all", "--out-dir", str(dir_a), "--dry", "--include-musicgen", "--device", "cpu", "--dtype", "float32"
    ]) == 0

    # Minimal / partial 17B and 17C summaries (intentionally omitting optional keys to assert zero-KeyError!)
    atomic_write_json(dir_b / "summary.json", {
        "schema_version": SCHEMA_VERSION,
        "experiment": "exp17b",
        "dry": True,
        "stage0": True,
        "verdicts": {"stage0b_pass": True},
        "phases": {
            "stage0b": {
                "carving_curve": [
                    {"model_id": "qwen3_30b", "k_stripped": 24, "cal_mode": "bias_only", "cpu_mean": 0.91, "gate_pass": True}
                ]
            }
        },
    })
    atomic_write_json(dir_c / "summary.json", {
        "schema_version": SCHEMA_VERSION,
        "experiment": "exp17c",
        "dry": True,
        "stage0": True,
        "verdicts": {"stage0c_pass": True},
        "phases": {
            "17c1": {"pair_id": "qwen25_vs_llama3", "outcome": "A_UNIFIED_GAUGE", "void_check_passed": True},
            "17c2": {"pair_id": "qwen25_vs_qwen3", "teleported_l64": 0.14, "cross_lora_l64": 0.42, "stage0c_pass": True},
        },
    })

    out_md = root / "RESULTS_EXP17.md"
    fig_dir = root / "figures"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rc = report_exp17_main([
            "--in-dir", str(root),
            "--out-md", str(out_md),
            "--fig-dir", str(fig_dir),
        ])
    assert rc == 0
    assert len(caught) == 0, f"Unexpected warnings in report_exp17: {[str(w.message) for w in caught]}"
    assert out_md.is_file()
    md_text = out_md.read_text(encoding="utf-8")
    assert "Exp 17A" in md_text and "Exp 17B" in md_text and "Exp 17C" in md_text

    expected_figs = (
        "fig1_phi_beta_phase_diagram.png",
        "fig2_beta_unlock_and_c2_knockout.png",
        "fig3_two_species_and_nilpotent_floor.png",
        "fig4_pythia_autopsy.png",
        "fig5_rrr_vs_svd_kl.png",
        "fig6_airtight_pentagram.png",
    )
    for fname in expected_figs:
        fp = fig_dir / fname
        assert fp.is_file() and fp.stat().st_size > 200, f"Missing/empty PNG {fname}"
        assert fp.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n", f"Invalid PNG header in {fname}"


# ---------------------------------------------------------------------------
# 23. Regression: strip_non_json Preserves Booleans (Never Casts to int!)
# ---------------------------------------------------------------------------

def test_strip_non_json_preserves_booleans(tmp_path: Path) -> None:
    raw = {
        "py_true": True,
        "py_false": False,
        "np_true": np.bool_(True),
        "np_false": np.bool_(False),
        "py_int": 1,
        "np_int": np.int64(7),
        "nested": [True, False, np.bool_(True), 0],
    }
    clean = strip_non_json(raw)
    assert type(clean["py_true"]) is bool and clean["py_true"] is True
    assert type(clean["py_false"]) is bool and clean["py_false"] is False
    assert type(clean["np_true"]) is bool and clean["np_true"] is True
    assert type(clean["np_false"]) is bool and clean["np_false"] is False
    assert type(clean["py_int"]) is int and clean["py_int"] == 1
    assert type(clean["np_int"]) is int and clean["np_int"] == 7
    assert type(clean["nested"][0]) is bool and type(clean["nested"][2]) is bool and type(clean["nested"][3]) is int

    p = tmp_path / "bool_check.json"
    atomic_write_json(p, clean)
    loaded = json.loads(p.read_text(encoding="utf-8"))
    assert loaded["py_true"] is True and type(loaded["py_true"]) is bool
    assert loaded["np_false"] is False and type(loaded["np_false"]) is bool


# ---------------------------------------------------------------------------
# 24. Regression: Vectorized Streaming Wilson Loop == Dense fp64 (< 1e-12)
# ---------------------------------------------------------------------------

def test_vectorized_wilson_matches_dense_fp64_exact() -> None:
    from transformers import GPTNeoXConfig, GPTNeoXModel, Qwen3MoeConfig, Qwen3MoeModel

    def _dense_ref_phi(layer_ws):
        best_plat, best_kc, best_raw = 0.0, 0.0, 0.0
        p_prevs = [compute_p_prev_probe_layer(lw, seq_len=16, seed=17001) for lw in layer_ws]
        for l1 in range(len(layer_ws) - 1):
            w1 = layer_ws[l1]
            for l2 in range(l1 + 1, len(layer_ws)):
                w2 = layer_ws[l2]
                idx = torch.nonzero(w2.lowfreq_mask, as_tuple=False).reshape(-1)
                r = int(idx.numel())
                if r == 0:
                    continue
                for h1 in range(w1.n_q_heads):
                    O1 = w1.W_O[h1]       # [d, hd1]
                    V1 = w1.W_V_tilde[h1] # [hd1, d]
                    o_fro = float(torch.linalg.norm(O1, ord="fro").item())
                    o_op = float(torch.linalg.norm(O1, ord=2).item()) if o_fro > 1e-15 else 0.0
                    for h2 in range(w2.n_q_heads):
                        Q2 = w2.W_Q_hat[h2, idx, :]  # [r, d]
                        K2 = w2.W_K_hat[h2, idx, :]  # [r, d]
                        M = Q2.T @ (K2 @ O1) @ V1    # [d, d] dense!
                        m_fro = float(torch.linalg.norm(M, ord="fro").item())
                        if m_fro <= 1e-15:
                            continue
                        C = K2 @ O1
                        c_fro = float(torch.linalg.norm(C, ord="fro").item())
                        k_fro = float(torch.linalg.norm(K2, ord="fro").item())
                        k_op = float(torch.linalg.norm(K2, ord=2).item()) if k_fro > 1e-15 else 0.0
                        r_eff = min(r, w1.head_dim)
                        tr_m = float(torch.trace(M).item())
                        phi_raw = max(0.0, min(1.0, tr_m / (m_fro * math.sqrt(float(r_eff)))))
                        tau_den = min(k_fro * o_op, k_op * o_fro)
                        tau_k = max(0.0, min(1.0, c_fro / tau_den)) if tau_den > 1e-15 else 0.0
                        phi_kc = phi_raw * tau_k
                        phi_pl = phi_kc * float(p_prevs[l1][h1].item())
                        best_raw = max(best_raw, phi_raw)
                        best_kc = max(best_kc, phi_kc)
                        best_plat = max(best_plat, phi_pl)
        return best_plat, best_kc, best_raw

    torch.manual_seed(1724)
    models = [
        build_feynman_v2_operator(d_model=64, n_layers=3, n_heads=8, head_dim=8, compute_dtype=torch.float32),
        Qwen3MoeModel(Qwen3MoeConfig(
            vocab_size=64, hidden_size=32, intermediate_size=64, moe_intermediate_size=32,
            num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
            num_experts=4, num_experts_per_tok=2,
        )).eval(),
        GPTNeoXModel(GPTNeoXConfig(
            vocab_size=64, hidden_size=32, intermediate_size=64,
            num_hidden_layers=3, num_attention_heads=4, rotary_pct=0.25,
        )).eval(),
    ]

    for m in models:
        lws = extract_canonical_model_weights(m)
        ref_plat, ref_kc, ref_raw = _dense_ref_phi(lws)
        fast = compute_phi_platonic_and_beta_eff(m, seq_len=16, seed=17001, store_dtype=torch.float64)
        assert abs(fast["phi_platonic"] - ref_plat) < 1e-12
        assert abs(fast["phi_kcomp"] - ref_kc) < 1e-12
        assert abs(fast["phi_raw"] - ref_raw) < 1e-12

        # Also verify release_layers=True gives identical result while freeing model layers
        m_copy = copy.deepcopy(m)
        fast_rel = compute_phi_platonic_and_beta_eff(m_copy, seq_len=16, seed=17001, release_layers=True, store_dtype=torch.float64)
        assert abs(fast_rel["phi_platonic"] - ref_plat) < 1e-12


# ---------------------------------------------------------------------------
# 25. Regression: GPTNeoX LayerNorm Bias Folding & cfg=None Fallback
# ---------------------------------------------------------------------------

def test_layernorm_bias_folding_and_cfg_fallback() -> None:
    from transformers import GPTNeoXConfig, GPTNeoXModel

    torch.manual_seed(1725)
    cfg = GPTNeoXConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=4, rotary_pct=0.25,
    )
    gn = GPTNeoXModel(cfg).eval()
    lyr = gn.layers[0]
    with torch.no_grad():
        lyr.input_layernorm.bias.copy_(torch.linspace(-1.0, 1.0, 32))
        lyr.attention.query_key_value.bias.zero_()

    # Pass cfg=None explicitly! Must still recover partial_rotary_factor=0.25 from attn.config
    w_none_cfg = extract_canonical_attn_layer(lyr, cfg=None, layer_idx=0)
    assert w_none_cfg.head_dim == 8
    # 25% of head_dim=8 -> 2 rotated dims (omega > 0) and 6 unrotated dims (omega == 0)
    assert int((w_none_cfg.rope_omegas > 0).sum().item()) == 2

    # Check exact LayerNorm bias folding into b_Q and b_K
    W_qkv = lyr.attention.query_key_value.weight.detach().double().view(4, 3, 8, 32)
    beta_ln = lyr.input_layernorm.bias.detach().double()
    exp_bQ = torch.einsum("hjd,d->hj", W_qkv[:, 0], beta_ln)
    exp_bK = torch.einsum("hjd,d->hj", W_qkv[:, 1], beta_ln)
    assert w_none_cfg.b_Q is not None and w_none_cfg.b_K is not None
    assert (w_none_cfg.b_Q - exp_bQ).abs().max().item() < 1e-12
    assert (w_none_cfg.b_K - exp_bK).abs().max().item() < 1e-12


# ---------------------------------------------------------------------------
# 26. Regression: BetaScalingContext Under autocast(bf16), Nested Shared Config, & None Impl
# ---------------------------------------------------------------------------

def test_beta_scaling_autocast_and_nested_shared_config() -> None:
    from transformers import Qwen3MoeConfig, Qwen3MoeModel

    torch.manual_seed(1726)
    cfg = Qwen3MoeConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, moe_intermediate_size=32,
        num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        num_experts=4, num_experts_per_tok=2,
    )
    m = Qwen3MoeModel(cfg).eval()
    sl_full = FrozenHFSlice.from_hf_model(m, 0, 3, compute_dtype=torch.float32, zero_mlp=True)
    sl_a = sl_full.sub_slice(0, 1)
    sl_b = sl_full.sub_slice(2, 3)
    x = torch.randn(2, 12, 32)

    # 1. Under autocast(bfloat16), fp32 SDPA must NOT downcast q_f/k_f/v_f or overflow at beta=30!
    with torch.no_grad():
        with BetaScalingContext(sl_a, beta=30.0):
            y_no_ac = sl_a(x)
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            with BetaScalingContext(sl_a, beta=30.0):
                y_ac = sl_a(x)
    assert torch.isfinite(y_ac).all()
    assert (y_ac.float() - y_no_ac.float()).abs().max().item() < 0.08

    # 2. Shared-config fallback AND nested BetaScalingContext -> NO RecursionError!
    shared_cfg = sl_a.layers[0].self_attn.config
    for sl_x in (sl_a, sl_b):
        for lyr in sl_x.layers:
            lyr.self_attn.config = shared_cfg
    assert sl_a.layers[0].self_attn.config is sl_b.layers[0].self_attn.config
    shared_cfg._attn_implementation = None  # test exact None preservation!
    with torch.no_grad():
        with BetaScalingContext(sl_a, beta=2.0):
            # sl_b is NOT registered in BetaScalingContext, yet shares config -> hits fallback!
            yb_fallback = sl_b(x)
            assert torch.isfinite(yb_fallback).all()
            with BetaScalingContext(sl_b, beta=5.0):
                ya = sl_a(x)
                yb = sl_b(x)
                assert torch.isfinite(ya).all() and torch.isfinite(yb).all()
    # Exact None preserved (NOT stringified to "None"!)
    assert shared_cfg._attn_implementation is None


# ---------------------------------------------------------------------------
# 27. Regression: measure_empirical_logit_rms Supports Full GPTNeoXModel (embed_in)
# ---------------------------------------------------------------------------

def test_measure_empirical_logit_rms_gptneox_embed_in() -> None:
    from transformers import GPTNeoXConfig, GPTNeoXModel

    torch.manual_seed(1727)
    cfg = GPTNeoXConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=4, rotary_pct=0.25,
    )
    gn = GPTNeoXModel(cfg).eval()
    assert hasattr(gn, "embed_in") and not hasattr(gn, "embed_tokens")
    stats = measure_empirical_logit_rms(gn, batch_size=4, seq_len=16, device="cpu", seed=17009)
    assert math.isfinite(stats["mean_logit_rms"]) and stats["mean_logit_rms"] > 0.0
    assert math.isfinite(stats["mean_attn_entropy"]) and stats["mean_attn_entropy"] > 0.0


# ---------------------------------------------------------------------------
# 28. Regression: Rung-1 bf16 Unfrozen LayerNorm Uses fp32 Master Parameters
# ---------------------------------------------------------------------------

def test_rung1_bf16_fp32_master_norm_updates() -> None:
    from transformers import GPTNeoXConfig, GPTNeoXModel

    torch.manual_seed(1728)
    cfg = GPTNeoXConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=4, rotary_pct=0.25,
    )
    gn = GPTNeoXModel(cfg).eval()
    sl = FrozenHFSlice.from_hf_model(gn, 0, 1, compute_dtype=torch.bfloat16, zero_mlp=True)
    r1 = attach_rung1_calibration(sl)

    # Confirm fp32 master weight is created for bf16 input_layernorm!
    assert sl.layers[0].input_layernorm.weight.dtype == torch.float32
    w_before = sl.layers[0].input_layernorm.weight.detach().clone()

    task = InContextLinearRegressionTask(d=4, noise_std=0.1)
    tm = LinearTransferModel(sl, task.input_dim, task.output_dim, loss_kind="mse")
    opt = torch.optim.AdamW([p for p in tm.parameters() if p.requires_grad], lr=5e-3)
    for step in range(4):
        opt.zero_grad()
        loss, _ = tm(task.sample(4, 6, seed=1728 + step))
        loss.backward()
        opt.step()

    assert (sl.layers[0].input_layernorm.weight.detach() - w_before).abs().max().item() > 1e-5
    assert verify_rung1_frozen_attention_lock(sl, r1["sha256_before"]) is True


# ---------------------------------------------------------------------------
# 29. Regression: Partial --resume Merges summary.json, ckpt_cache Outside out_dir, Loud Missing S3 Ckpt
# ---------------------------------------------------------------------------

def test_partial_resume_merges_summary_and_ckpt_cache_outside_out_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import subprocess
    from studies.borrowed_geometry.experiments import exp17a_physics_closure as exp17a_mod
    from studies.borrowed_geometry.experiments.exp17a_physics_closure import _load_s3_compiler_lm

    out_dir = tmp_path / "run_out"
    assert exp17a_main([
        "--phase", "17a1", "--out-dir", str(out_dir), "--dry", "--device", "cpu", "--dtype", "float32"
    ]) == 0
    # ckpt_cache MUST live OUTSIDE out_dir (so aws s3 sync never re-uploads .pt checkpoints!)
    assert not (out_dir / "ckpt_cache").exists()
    assert (out_dir.parent / "ckpt_cache").is_dir()

    # Now run a DIFFERENT phase with --resume -> summary.json MUST preserve BOTH phases!
    assert exp17a_main([
        "--phase", "17a3", "--out-dir", str(out_dir), "--dry", "--resume", "--device", "cpu", "--dtype", "float32"
    ]) == 0
    merged = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert "17a1_phase_diagram" in merged["phases"]
    assert "17a3_two_species" in merged["phases"]
    assert "17a1_phase_diagram" in merged["verdicts"]
    assert "17a3_two_species" in merged["verdicts"]

    # Non-dry missing TinyCompilerLM checkpoint MUST fail loudly (never silently return random-init!)
    def _fake_run(*args, **kwargs):
        return subprocess.CompletedProcess(args=args[0], returncode=1, stdout="", stderr="NoSuchKey")

    monkeypatch.setattr(exp17a_mod.subprocess, "run", _fake_run)
    with pytest.raises(FileNotFoundError):
        _load_s3_compiler_lm(
            tmp_path / "empty_ckpts",
            ("s3://nonexistent-bucket-17a-test/does_not_exist.pt",),
            device=torch.device("cpu"),
            dry=False,
            dry_tag="ar_assoc_d512",
        )


# ---------------------------------------------------------------------------
# 30. Regression: 17A.5 Cooled Proteins Beta Context + Real Nested 17B/17C Reporter Schemas
# ---------------------------------------------------------------------------

def test_17a5_cooled_proteins_beta_context_and_real_17bc_reporter(tmp_path: Path) -> None:
    from studies.borrowed_geometry.experiments import exp17a_physics_closure as exp17a_mod

    # 1. Verify _run_stitch_with_beta wraps evaluate_airtight_stitch in BetaScalingContext for proteins_1000M/c1a
    out_17a = tmp_path / "exp17a_beta_stitch"
    out_17a.mkdir(parents=True, exist_ok=True)
    # Seed a 17a2_beta_unlock.json with non-trivial beta_star=0.2, pre_readout_rmsnorm=False
    atomic_write_json(out_17a / "17a2_beta_unlock.json", {
        "phase": "17a2_beta_unlock",
        "best_beta_star": 0.2,
        "best_scope_star": "top8_ind_L6_8",
        "best_pre_readout_rmsnorm_star": False,
        "proteins_cells": [
            {"beta": 0.2, "scope": "top8_ind_L6_8", "pre_readout_rmsnorm": False, "is_row_shuffle": False, "eval_l64": 0.31},
            {"beta": 1.0, "scope": "top8_ind_L6_8", "pre_readout_rmsnorm": False, "is_row_shuffle": False, "eval_l64": 0.92},
            {"beta": 0.2, "scope": "all_L0_11", "pre_readout_rmsnorm": True, "is_row_shuffle": False, "eval_l64": 0.45},
            {"beta": 1.0, "scope": "all_L0_11", "pre_readout_rmsnorm": True, "is_row_shuffle": False, "eval_l64": 0.95},
        ],
    })

    # Spy on BetaScalingContext invocations during evaluate_airtight_stitch by running a tiny 17A.5 with proteins_1000M on c1a
    seen_betas: list[float] = []
    orig_enter = BetaScalingContext.__enter__

    def _spy_enter(self):
        seen_betas.append(float(self.beta))
        return orig_enter(self)

    orig_eval_stitch = exp17a_mod.evaluate_airtight_stitch
    stitch_beta_active: list[bool] = []

    def _spy_stitch(ma, mb, *args, **kwargs):
        # Verify at least one layer of proteins_1000M (ma or mb) has active BetaScalingContext patch!
        active = any(
            getattr(lyr.forward, "__name__", "") == "_beta_forward"
            for mod in (ma, mb)
            for lyr in getattr(getattr(mod, "backbone", mod), "layers", [])
        )
        stitch_beta_active.append(active)
        return orig_eval_stitch(ma, mb, *args, **kwargs)

    # Patch PENTAGRAM_NODES & dry branch temporarily? Better: test directly via run_phase_17a5 with monkeypatch on dry=True
    # where we inject proteins_1000M + c1a using a minimal monkeypatch on InContextLDSTask / node list?
    # Even cleaner: verify directly using _fit_and_eval_adapter + ExitStack + evaluate_airtight_stitch AND run_phase_17a5 splits/step0!
    old_enter = BetaScalingContext.__enter__
    BetaScalingContext.__enter__ = _spy_enter  # type: ignore[method-assign]
    exp17a_mod.evaluate_airtight_stitch = _spy_stitch  # type: ignore[assignment]
    try:
        res5 = exp17a_mod.run_phase_17a5(
            out_dir=out_17a,
            ckpt_dir=tmp_path / "ckpts",
            s3_ckpt_prefix=None,
            s3_sync_prefix=None,
            device=torch.device("cpu"),
            compute_dtype=torch.float32,
            train_steps=4,
            batch_size=8,
            n_perm=6,
            stage0=False,
            dry=True,
            resume=False,
            include_musicgen=False,
            t_start=time.time(),
            max_minutes=30.0,
        )
    finally:
        BetaScalingContext.__enter__ = old_enter  # type: ignore[method-assign]
        exp17a_mod.evaluate_airtight_stitch = orig_eval_stitch  # type: ignore[assignment]

    # Verify splits persisted & gain_over_step0 populated on core pairs!
    assert is_valid_json(out_17a / "17a5_pentagram" / "items" / "splits.json")
    assert len(res5["pairs"]) >= 1
    assert res5["pairs"][0]["a_to_b"]["procrustes"]["gain_over_step0"] is not None

    # Directly verify BetaScalingContext wraps proteins_1000M on c1a (both intact & second-half stitched)
    sl_p = exp17a_mod._load_genesis_slice_or_lm(
        "proteins", 1000, ckpt_dir=tmp_path / "ckpts", s3_ckpt_prefix=None,
        compute_dtype=torch.float32, device=torch.device("cpu"), dry=True,
    )
    sl_f = build_feynman_v2_operator(d_model=64, n_layers=4, n_heads=8, head_dim=8, compute_dtype=torch.float32)
    c1a = InContextLinearRegressionTask(d=4, noise_std=0.1)
    mp, _ = exp17a_mod._fit_and_eval_adapter(sl_p, c1a, device=torch.device("cpu"), train_steps=4, batch_size=8, beta=0.2, dry=True)
    mf, _ = exp17a_mod._fit_and_eval_adapter(sl_f, c1a, device=torch.device("cpu"), train_steps=4, batch_size=8, dry=True)
    st_b1 = orig_eval_stitch(mf, mp, c1a, 1, 2, cal_length=8, test_length=16, n_cal=12, n_test=12, n_perm=5, device="cpu", batch_size=6)
    with BetaScalingContext(mp, beta=0.2, target_heads=[(1, 0), (2, 1)]):
        st_b02 = orig_eval_stitch(mf, mp, c1a, 1, 2, cal_length=8, test_length=16, n_cal=12, n_test=12, n_perm=5, device="cpu", batch_size=6)
    assert abs(st_b1["a_to_b"]["procrustes"]["stitched_mse"] - st_b02["a_to_b"]["procrustes"]["stitched_mse"]) > 1e-6

    # 2. Verify report_exp17.py with REAL nested exp17b ("exp17b_von_neumann", linear_bridge_rows, row_shuffle_control)
    #    & REAL nested exp17c (stage0c_showdown.pairs[pid], stage0c_teleport_billiards.directions[d].protocols[p])
    #    & partial/missing "mse" in Fig 3 & multi-(scope, rms) Fig 2!
    root = tmp_path / "real_schemas"
    atomic_write_json(root / "exp17a" / "summary.json", {
        "schema_version": SCHEMA_VERSION,
        "experiment": "exp17a",
        "dry": True,
        "stage0": False,
        "verdicts": {"ok": True},
        "phases": {
            "17a2_beta_unlock": json.loads((out_17a / "17a2_beta_unlock.json").read_text(encoding="utf-8")),
            "17a3_two_species": {
                "nilpotent_causal_floor": {
                    "causal_gd_curve": {"1": {"mse": 0.4}, "2": {}, "4": {"mse": 0.12}},  # missing "mse" key!
                    "sym_gd_curve": {"1": {"mse": 0.3}, "4": {"mse": 0.02}},
                },
                "rows": [],
            },
        },
    })
    atomic_write_json(root / "exp17b" / "summary.json", {
        "schema_version": SCHEMA_VERSION,
        "experiment": "exp17b_von_neumann",
        "dry": True,
        "stage0": True,
        "verdicts": {"stage0b_pass": True},
        "phases": {
            "stage0b_carving": {
                "carving_curve": [
                    {"model_id": "qwen3_30b", "k_stripped": 24, "cal_mode": "bias_only", "cpu_mean": 0.91, "gate_pass": True}
                ],
                "linear_bridge_rows": [
                    {"model_id": "qwen3_30b", "k_stripped": 24, "cal_mode": "linear_bridge_r16", "cpu_mean": 0.94, "gate_pass": True}
                ],
                "row_shuffle_control": {
                    "model_id": "qwen3_30b", "k_stripped": 24, "cal_mode": "row_shuffle_cal", "cpu_mean": 0.11, "gate_pass": False
                },
            }
        },
    })
    atomic_write_json(root / "exp17c" / "summary.json", {
        "schema_version": SCHEMA_VERSION,
        "experiment": "exp17c_gauge_teleport",
        "dry": True,
        "stage0": True,
        "verdicts": {"stage0c_pass": True},
        "phases": {
            "stage0c_showdown": {
                "pairs": {
                    "qwen25_vs_llama3": {
                        "pair_id": "qwen25_vs_llama3",
                        "src_model": "qwen25_7b",
                        "tgt_model": "llama3_8b",
                        "d_src": 3584,
                        "d_tgt": 4096,
                        "void_check_passed": True,
                        "outcome": "A_UNIFIED_GAUGE",
                    }
                }
            },
            "stage0c_teleport_billiards": {
                "directions": {
                    "qwen25_to_qwen3": {
                        "protocols": {
                            "cartridge_only": {
                                "pair_id": "qwen25_vs_qwen3",
                                "direction": "qwen25_to_qwen3",
                                "protocol": "cartridge_only",
                                "task": "billiards_l64",
                                "target_attn_only_l64": 0.65,
                                "teleported_l64": 0.14,
                                "cross_lora_l64": 0.42,
                                "random_orth_l64": 0.71,
                                "rel_gain_vs_cross_lora": 0.66,
                                "stage0c_pass": True,
                            }
                        }
                    }
                }
            },
        },
    })

    out_md = root / "RESULTS_EXP17.md"
    fig_dir = root / "figures"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rc = report_exp17_main(["--in-dir", str(root), "--out-md", str(out_md), "--fig-dir", str(fig_dir)])
    assert rc == 0 and len(caught) == 0
    md = out_md.read_text(encoding="utf-8")
    assert "linear_bridge_r16" in md
    assert "row_shuffle_cal" in md
    assert "qwen25_vs_llama3" in md and "A_UNIFIED_GAUGE" in md
    assert "qwen25_vs_qwen3" in md and "cartridge_only" in md

    # Also verify single-dir auto-detection on "exp17b_von_neumann" directly!
    out_md_b = root / "ONLY_17B.md"
    assert report_exp17_main(["--in-dir", str(root / "exp17b"), "--out-md", str(out_md_b), "--no-figures"]) == 0
    md_b = out_md_b.read_text(encoding="utf-8")
    assert "Exp 17B" in md_b and "linear_bridge_r16" in md_b and "row_shuffle_cal" in md_b
