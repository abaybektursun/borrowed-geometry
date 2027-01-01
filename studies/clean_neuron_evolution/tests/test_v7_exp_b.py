"""Comprehensive CPU unit test suite for V7 Kill-Test B (`v7_exp_b_curvature_mechanism.py`).

Covers every Gate-0 P0 & P1 contract without any GPU or model weight downloads:
  1. Pure fp32/fp64 precision (`allow_tf32=False`) & zero `scipy` dependency.
  2. Fail-loudly `ZeroNativeWriteError` guard & invalid-cell exclusion in per-layer RoM factorization.
  3. Stage B0 8-regime synthetic calibration (`R1, R2, R3a, R3b, R4, R5, R6, R7`) + Post-RMSNorm check.
  4. Exhaustive 6-ordering triplet classifier & all branches of `classify_curvature_mechanism`.
  5. Rank-aware tangent projector (`collinear span`, `< 1e-4` exclusion, 3D LayerNorm span).
  6. Bit-exact HF `Qwen2MoeSparseMoeBlock` parity (`norm_topk_prob=False` & `True`, fused & unfused,
     single `sigmoid(shared_expert_gate(x))` application).
  7. Standalone `InterleavedKronRademacher` validation at exact `Qwen1.5-MoE` dimensions `(60, 1408)`
     plus small-scale `(8, 32)` dense Haar comparison.
  8. MoE calibration coverage gate (`min_tokens_per_expert` exclusion without zero-mean fallback).
  9. End-to-end CPU runs on tiny Post-RMSNorm OLMo-like, Pre-LN Parallel GELU Pythia-like,
     Pre-RMSNorm SwiGLU Qwen2.5-like, AND real HF `Qwen2MoeForCausalLM` (`93.75% > 92.2%` zeros,
     `1L` + simultaneous multi-layer + downstream router-flip Jaccard).
 10. CLI + atomic shard persistence check (no leftover `.tmp` files).
"""

from __future__ import annotations

import ast
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from studies.clean_neuron_evolution.v7_findings import v7_exp_b_curvature_mechanism as exp_b


# ---------------------------------------------------------------------------
# Tiny Synthetic Transformer Helpers for End-to-End CPU Tests
# ---------------------------------------------------------------------------

class _TinyRMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x32 = x.to(torch.float32)
        return (x32 * torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight).to(x.dtype)


class _TinySwiGLUMLP(nn.Module):
    def __init__(self, d_model: int, d_mlp: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_mlp, bias=False)
        self.up_proj = nn.Linear(d_model, d_mlp, bias=False)
        self.down_proj = nn.Linear(d_mlp, d_model, bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class _TinyGELUMLP(nn.Module):
    def __init__(self, d_model: int, d_mlp: int) -> None:
        super().__init__()
        self.dense_h_to_4h = nn.Linear(d_model, d_mlp, bias=True)
        self.dense_4h_to_h = nn.Linear(d_mlp, d_model, bias=True)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dense_4h_to_h(self.act(self.dense_h_to_4h(x)))


class _TinyCausalAttn(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.q = nn.Linear(d_model, d_model, bias=False)
        self.k = nn.Linear(d_model, d_model, bias=False)
        self.v = nn.Linear(d_model, d_model, bias=False)
        self.o = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, t, d = x.shape
        q, k, v = self.q(x), self.k(x), self.v(x)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(float(d))
        mask = torch.triu(torch.ones((t, t), dtype=torch.bool, device=x.device), diagonal=1)
        scores = scores.masked_fill(mask.unsqueeze(0), -1e9)
        w = F.softmax(scores, dim=-1)
        return self.o(torch.matmul(w, v))


class _TinyDecoderLayer(nn.Module):
    def __init__(self, d_model: int, d_mlp: int, variant: str) -> None:
        super().__init__()
        self.variant = variant
        self.attn = _TinyCausalAttn(d_model)
        if variant == "olmo3_postnorm":
            self.post_attention_layernorm = _TinyRMSNorm(d_model)
            self.mlp = _TinySwiGLUMLP(d_model, d_mlp)
            self.post_feedforward_layernorm = _TinyRMSNorm(d_model)
        elif variant == "qwen2_prenorm":
            self.input_layernorm = _TinyRMSNorm(d_model)
            self.post_attention_layernorm = _TinyRMSNorm(d_model)
            self.mlp = _TinySwiGLUMLP(d_model, d_mlp)
        elif variant == "pythia_parallel_ln":
            self.input_layernorm = nn.LayerNorm(d_model)
            self.post_attention_layernorm = nn.LayerNorm(d_model)
            self.mlp = _TinyGELUMLP(d_model, d_mlp)
        else:
            raise ValueError(variant)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        if self.variant == "olmo3_postnorm":
            h = h + self.post_attention_layernorm(self.attn(h))
            h = h + self.post_feedforward_layernorm(self.mlp(h))
            return h
        if self.variant == "qwen2_prenorm":
            h = h + self.attn(self.input_layernorm(h))
            h = h + self.mlp(self.post_attention_layernorm(h))
            return h
        # pythia_parallel_ln
        return h + self.attn(self.input_layernorm(h)) + self.mlp(self.post_attention_layernorm(h))


class _TinyDenseLM(nn.Module):
    def __init__(self, variant: str, vocab: int = 48, d_model: int = 16, d_mlp: int = 32, n_layers: int = 3) -> None:
        super().__init__()
        self.config = SimpleNamespace(model_type={"olmo3_postnorm": "olmo3", "qwen2_prenorm": "qwen2", "pythia_parallel_ln": "gpt_neox"}[variant])
        layers = nn.ModuleList([_TinyDecoderLayer(d_model, d_mlp, variant) for _ in range(n_layers)])
        emb = nn.Embedding(vocab, d_model)
        if variant == "pythia_parallel_ln":
            self.gpt_neox = nn.Module()
            self.gpt_neox.embed_in = emb
            self.gpt_neox.layers = layers
            self.gpt_neox.final_layer_norm = nn.LayerNorm(d_model)
            self.embed_out = nn.Linear(d_model, vocab, bias=False)
        else:
            self.model = nn.Module()
            self.model.embed_tokens = emb
            self.model.layers = layers
            self.model.norm = _TinyRMSNorm(d_model)
            self.lm_head = nn.Linear(d_model, vocab, bias=False)
        self.variant = variant

    def forward(self, input_ids: torch.Tensor):
        if self.variant == "pythia_parallel_ln":
            h = self.gpt_neox.embed_in(input_ids)
            for lyr in self.gpt_neox.layers:
                h = lyr(h)
            logits = self.embed_out(self.gpt_neox.final_layer_norm(h))
        else:
            h = self.model.embed_tokens(input_ids)
            for lyr in self.model.layers:
                h = lyr(h)
            logits = self.lm_head(self.model.norm(h))
        return SimpleNamespace(logits=logits)


# ---------------------------------------------------------------------------
# 1. Zero-Scipy & Precision Contract Tests
# ---------------------------------------------------------------------------

def test_zero_scipy_dependency_and_fp32_hygiene():
    src = Path(exp_b.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert "scipy" not in imported, f"Unexpected scipy import found in {exp_b.__file__}"

    info = exp_b.enforce_pure_fp32_no_tf32()
    assert info["allow_tf32_matmul"] is False
    assert info["allow_tf32_cudnn"] is False
    assert info["float32_matmul_precision"] == "highest"


# ---------------------------------------------------------------------------
# 2. Fail-Loudly ZeroNativeWriteError & Per-Layer RoM Factorization Tests
# ---------------------------------------------------------------------------

def test_zero_native_write_guard_and_safe_ratio():
    with pytest.raises(exp_b.ZeroNativeWriteError):
        exp_b.check_native_write_nonzero(0.0, label="test_zero")
    with pytest.raises(exp_b.ZeroNativeWriteError):
        exp_b.check_native_write_nonzero(1e-13, label="test_tiny")
    with pytest.raises(exp_b.ZeroNativeWriteError):
        exp_b.check_native_write_nonzero(1.0, kl_nat=0.0, label="test_zero_kl")
    with pytest.raises(exp_b.ZeroNativeWriteError):
        exp_b.safe_ratio_strict(0.5, 0.0, label="test_ratio_zero")

    # Diagnostic mode must NEVER return 0.0 ratio
    diag_w = exp_b.check_native_write_nonzero(0.0, kl_nat=0.0, diagnostic_mode=True)
    assert diag_w["valid"] is False
    assert diag_w["status"] == "invalid_zero_native_write"

    diag_r = exp_b.safe_ratio_strict(0.5, 0.0, diagnostic_mode=True)
    assert diag_r["valid"] is False
    assert diag_r["ratio"] is None
    assert diag_r["status"] == "invalid_zero_native_write"

    # Valid path
    ok_r = exp_b.safe_ratio_strict(0.7, 1.0)
    assert ok_r["valid"] is True
    assert abs(ok_r["ratio"] - 0.7) < 1e-15


def test_per_layer_rom_factorization_identity_and_invalid_exclusion():
    # Valid case: exact algebraic identity R_global == cov_factor * R_PerTok
    fac = exp_b.compute_per_layer_rom_factorization(
        kl_nat_mean=0.25,
        kl_rot_global_mean=0.17,
        kl_rot_pertok_mean=0.21,
        valid_global=True,
        valid_pertok=True,
        layer_label="L12",
    )
    assert fac["valid"] is True
    assert fac["aggregation_unit"] == "per_layer_RoM_only_never_pooled_MoL"
    assert abs(fac["R_global"] - 0.17 / 0.25) < 1e-15
    assert abs(fac["R_PerTok"] - 0.21 / 0.25) < 1e-15
    assert abs(fac["cov_factor"] * fac["R_PerTok"] - fac["R_global"]) < 1e-14

    # Invalid / no_bracket cell MUST NEVER be aggregated into ratios!
    inv = exp_b.compute_per_layer_rom_factorization(
        kl_nat_mean=0.25,
        kl_rot_global_mean=0.17,
        kl_rot_pertok_mean=0.21,
        valid_global=True,
        valid_pertok=False,
        layer_label="L12_no_bracket",
    )
    assert inv["valid"] is False
    assert inv["status"] == "invalid_no_bracket_excluded"
    assert inv["R_global"] is None
    assert inv["R_PerTok"] is None
    assert inv["cov_factor"] is None


# ---------------------------------------------------------------------------
# 3. Stage B0 — All 8 Synthetic Regimes + Post-RMSNorm Synthetic Verification
# ---------------------------------------------------------------------------

def test_stage_b0_all_8_regimes_pass():
    res = exp_b.run_stage_b0_synthetic_calibration(seed=42)
    assert res["all_passed"] is True
    assert res["elapsed_sec"] < 30.0
    expected_regimes = {"R1", "R2", "R3a", "R3b", "R4", "R5", "R6", "R7"}
    assert set(res["regimes"].keys()) == expected_regimes

    expected_verdicts = {
        "R1": "ISOTROPIC_QUADRATIC_NULL",
        "R2": "TOKEN_NORM_CURVATURE_COVARIANCE",
        "R3a": "RADIAL_DAMPING_ALIGNMENT",
        "R3b": "ANISOTROPIC_SUBSPACE_CURVATURE",
        "R4": "NON_QUADRATIC_FINITE_DOSE",
        "R5": "MIXED_RADIAL_AND_SUBSPACE",
        "R6": "CROSS_TOKEN_DOMINATED",
    }
    for key, exp_v in expected_verdicts.items():
        reg = res["regimes"][key]
        assert reg["pass"] is True, f"Regime {key} failed: {reg.get('verdict')}"
        assert reg["verdict"]["primary_verdict"] == exp_v
        assert reg["plateau_nat"]["jvp_consistency"]["method"] == "fwAD"

    # Explicit R6 < 5% cross-token isolation check
    r6_ex = res["regimes"]["R6"]["exact_cross_token_verification"]
    assert r6_ex["signflip_rel_err"] < 0.05
    assert r6_ex["single_token_rel_err"] < 0.05

    # Explicit R7 zero-denominator guard check
    r7 = res["regimes"]["R7"]
    assert r7["pass"] is True
    assert r7["global_q0922_E_write"] == 0.0
    assert r7["global_q0922_raised_ZeroNativeWriteError"] is True
    assert r7["active_q0922_E_write"] > 0.0
    assert r7["active_q0922_KL_nat"] > 0.0


def test_b0_synthetic_with_post_rmsnorm():
    g = torch.Generator(device="cpu").manual_seed(123)
    bsz, seq_len, d_model, d_mlp, vocab = 4, 8, 12, 32, 24
    a = torch.randn((bsz, seq_len, d_mlp), generator=g)
    a[:, :, :2] *= 4.0
    w = torch.randn((d_model, d_mlp), generator=g) / math.sqrt(d_mlp)
    x = torch.randn((bsz, seq_len, d_model), generator=g)
    q_v = exp_b._orthonormal_zero_sum_readout(vocab, d_model, seed=123)
    post_norm = _TinyRMSNorm(d_model, eps=1e-5)
    with torch.no_grad():
        post_norm.weight.copy_(0.5 + torch.rand(d_model, generator=g))
    res = exp_b._eval_synthetic_regime_common(
        regime_name="R1_post_rmsnorm",
        logits_fn=lambda dp: F.linear(dp * math.sqrt(0.2), math.sqrt(vocab) * q_v),
        a_eval=a,
        w_down=w,
        x_resid=x,
        post_norm=post_norm,
        seed=123,
    )
    assert res["rom_010"]["valid"] is True
    assert abs(res["rom_010"]["R_PerTok"] - 1.0) <= 0.05
    assert res["verdict"]["primary_verdict"] == "ISOTROPIC_QUADRATIC_NULL"


# ---------------------------------------------------------------------------
# 4. Complete 6-Ordering Verdict Classifier Exhaustiveness
# ---------------------------------------------------------------------------

def test_all_six_triplet_orderings_and_unresolved_branch():
    cases = [
        ((3.0, 1.0, 2.0), "ROT < ISO < NAT"),
        ((2.0, 1.0, 3.0), "ROT < NAT < ISO"),
        ((3.0, 2.0, 1.0), "ISO < ROT < NAT"),
        ((2.0, 3.0, 1.0), "ISO < NAT < ROT"),
        ((1.0, 2.0, 3.0), "NAT < ROT < ISO"),
        ((1.0, 3.0, 2.0), "NAT < ISO < ROT"),
    ]
    seen = set()
    for (kn, kr, ki), expected in cases:
        out = exp_b.classify_triplet_ordering(kn, kr, ki, tie_tol=0.05)
        assert out["strict_ordering"] == expected
        assert out["all_tied"] is False
        seen.add(out["strict_ordering"])
    assert len(seen) == 6

    tied = exp_b.classify_triplet_ordering(1.00, 1.01, 0.99, tie_tol=0.05)
    assert tied["all_tied"] is True

    # Test INVALID_ZERO_NATIVE_WRITE and UNRESOLVED branches explicitly
    inv_v = exp_b.classify_curvature_mechanism(
        plateau_nat={"valid": False},
        cross_token_nat={},
        cross_token_rot={},
        controls={},
        rom_factorization_010={"valid": False},
    )
    assert inv_v["primary_verdict"] == "INVALID_ZERO_NATIVE_WRITE"

    # Synthetic UNRESOLVED branch: R_PerTok=0.80, no radial contrast, R_tan=1.00, tan_nat/iso=1.00
    stub_controls = {
        "radial_fractions_nat": {"rad_joint_span_frac": 0.10},
        "radial_fractions_rot": {"rad_joint_span_frac": 0.10},
        "per_alpha": {
            "0.10": {
                "kl_nat": 1.0,
                "kl_rot_pertok": 0.80,
                "R_PerTok": 0.80,
                "ctrl_iso_pertok": {"kl_mean": 1.0},
                "ctrl_iso_shared": {"kl_mean": 1.0},
                "ctrl_rad_resid": {"kl": 1.0},
                "ctrl_rad_mlp_post": {"kl": 1.0},
                "ctrl_tan": {"kl_tan_iso": 1.0, "kl_tan_nat": 1.0, "R_tan_rot_over_nat": 1.0, "tan_nat_over_tan_iso": 1.0},
                "sign_flip": {"nat_pos_over_neg": 1.0},
            }
        },
    }
    stub_ct = {"sign_flip": {"0.10": {"cross_token_frac": 0.0, "kl_signflip_mean": 1.0}}}
    unres = exp_b.classify_curvature_mechanism(
        plateau_nat={"valid": True, "plateau_passed": True, "sign_sym_005_passed": True, "finite_dose_ratio_100_over_005": 1.0},
        cross_token_nat=stub_ct,
        cross_token_rot={"sign_flip": {"0.10": {"cross_token_frac": 0.0, "kl_signflip_mean": 0.80}}},
        controls=stub_controls,
        rom_factorization_010={"valid": True, "R_global": 0.80, "R_PerTok": 0.80},
    )
    assert unres["primary_verdict"] == "UNRESOLVED"


# ---------------------------------------------------------------------------
# 5. Rank-Aware Tangent Projector Edge Cases
# ---------------------------------------------------------------------------

def test_rank_aware_tangent_projector_collinear_and_exclusion():
    d = 8
    v = torch.zeros((1, 3, d), dtype=torch.float32)
    # Token 0: strictly orthogonal to e0 -> survives
    v[0, 0, 1] = 2.0
    # Token 1: strictly parallel to e0 -> excluded (< 1e-4 relative projected norm!)
    v[0, 1, 0] = 3.0
    # Token 2: almost parallel to e0 (orthogonal component 1e-6) -> excluded!
    v[0, 2, 0] = 1.0
    v[0, 2, 1] = 1e-6

    e0 = torch.zeros((1, 3, d), dtype=torch.float32)
    e0[:, :, 0] = 1.0
    # Pass TWO collinear basis vectors [e0, 5*e0] to test rank awareness!
    tan_u, excl, meta = exp_b._rank_aware_tangent_project(v, [e0, 5.0 * e0], min_rel_norm=1e-4)
    assert torch.isfinite(tan_u).all()
    assert abs(meta["mean_effective_rank"] - 1.0) < 1e-9
    assert excl[0, 0].item() is False
    assert excl[0, 1].item() is True
    assert excl[0, 2].item() is True
    assert meta["excluded_tan_count"] == 2
    assert abs(meta["excluded_tan_frac"] - 2.0 / 3.0) < 1e-12
    assert abs(float(torch.linalg.norm(tan_u[0, 0]).item()) - 1.0) < 1e-6
    assert float(torch.linalg.norm(tan_u[0, 1]).item()) == 0.0
    assert float(torch.linalg.norm(tan_u[0, 2]).item()) == 0.0


# ---------------------------------------------------------------------------
# 6. Exact HF Qwen2MoeSparseMoeBlock Parity (norm_topk_prob=False & True)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("norm_topk_prob", [False, True])
def test_qwen2_moe_hf_block_exact_parity(norm_topk_prob: bool):
    from transformers.models.qwen2_moe.configuration_qwen2_moe import Qwen2MoeConfig
    from transformers.models.qwen2_moe.modeling_qwen2_moe import Qwen2MoeForCausalLM

    torch.manual_seed(7)
    cfg = Qwen2MoeConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=32,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_experts=8,
        num_experts_per_tok=2,
        norm_topk_prob=norm_topk_prob,
        decoder_sparse_step=1,
    )
    model = Qwen2MoeForCausalLM(cfg).to(torch.float32).eval()
    # Initialize router & shared_expert_gate weights with non-zero values (HF defaults gate to 0!)
    with torch.no_grad():
        for lyr in model.model.layers:
            nn.init.normal_(lyr.mlp.gate.weight, std=0.2)
            nn.init.normal_(lyr.mlp.shared_expert_gate.weight, std=0.2)
            if hasattr(lyr.mlp.experts, "gate_up_proj"):
                nn.init.normal_(lyr.mlp.experts.gate_up_proj, std=0.1)
                nn.init.normal_(lyr.mlp.experts.down_proj, std=0.1)

    adapter = exp_b.UnifiedMoEAdapter(model)
    assert adapter.norm_topk_prob is norm_topk_prob
    assert adapter.has_shared_expert is True
    assert adapter.num_experts == 8
    assert adapter.top_k == 2
    assert adapter.d_exp == 16
    assert adapter.d_shared == 32

    h_in = torch.randn((2, 6, 32), dtype=torch.float32)
    for lyr_i in range(2):
        rep = adapter.verify_block_parity(lyr_i, h_in, tol=1e-5)
        assert rep["passed"] is True
        assert rep["max_abs_err"] < 1e-5

    # Verify router weights sum != 1 when norm_topk_prob=False, and == 1 when True
    tk_w, _ = adapter.route_fp32(0, h_in)
    row_sums = tk_w.sum(dim=-1)
    if norm_topk_prob:
        assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-6)
    else:
        assert float(row_sums.max().item()) < 0.99


# ---------------------------------------------------------------------------
# 7. InterleavedKronRademacher Validation at Exact Qwen1.5-MoE (60, 1408)
# ---------------------------------------------------------------------------

def test_interleaved_kron_rademacher_exact_qwen15moe_dimensions():
    rep = exp_b.validate_interleaved_kron_rademacher(
        num_experts=60,
        d_exp=1408,
        seed=42,
        n_probes=4,
        compare_dense_haar_small=True,
        device="cpu",
    )
    assert rep["all_passed"] is True, f"Kron validation failed: {rep}"
    assert rep["ortho_pass"] is True
    assert rep["max_factor_ortho_err_fp64"] < 1e-12
    assert rep["rel_roundtrip_err_fp64"] < 1e-12
    assert rep["rel_roundtrip_err"] < 5e-6
    assert rep["rel_norm_err"] < 5e-6
    assert rep["non_separability_pass"] is True
    assert rep["separable_single_kron_s2_over_s1"] < 1e-5
    assert rep["interleaved_s2_over_s1"] > 0.5
    assert rep["tail_distribution_pass"] is True
    assert rep["small_dense_haar_comparison"]["pass"] is True


# ---------------------------------------------------------------------------
# 8. MoE Calibration Coverage Gate Test
# ---------------------------------------------------------------------------

def test_moe_calibration_coverage_gate_excludes_rare_experts():
    num_experts, top_k, d_exp, n_tok = 6, 2, 8, 500
    g = torch.Generator(device="cpu").manual_seed(99)
    # Route almost all tokens to experts 0..3; experts 4 & 5 get < 20 tokens!
    tk_idx = torch.randint(0, 4, (n_tok, top_k), generator=g)
    tk_idx[:10, 0] = 4
    tk_idx[:5, 1] = 5
    a_cal = torch.randn((n_tok, top_k, d_exp), generator=g) + 1.5
    mask_cal = torch.ones_like(a_cal, dtype=torch.bool)

    mu, excl, meta = exp_b.calibrate_moe_ie_means_with_coverage_gate(
        a_cal, mask_cal, tk_idx, num_experts=num_experts, min_tokens_per_expert=100
    )
    assert meta["n_excluded_experts"] == 2
    assert set(meta["excluded_experts"]) == {4, 5}
    assert excl[4].item() is True and excl[5].item() is True
    assert excl[0].item() is False and excl[3].item() is False
    # Check exact mean for expert 0
    expected_e0 = a_cal[tk_idx == 0].to(torch.float64).mean(dim=0).to(torch.float32)
    assert torch.allclose(mu[0], expected_e0, atol=1e-6)


# ---------------------------------------------------------------------------
# 9. End-to-End CPU Model Runs (Dense OLMo/Pythia/Qwen2.5 + HF Qwen2MoE)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("variant", ["olmo3_postnorm", "pythia_parallel_ln", "qwen2_prenorm"])
def test_dense_end_to_end_cpu(variant: str):
    torch.manual_seed(11)
    model = _TinyDenseLM(variant=variant, vocab=48, d_model=16, d_mlp=32, n_layers=3).eval()
    cal_ids = torch.randint(0, 48, (4, 10))
    eval_ids = torch.randint(0, 48, (4, 10))

    res = exp_b.run_dense_curvature_mechanism_eval(
        model=model,
        cal_ids=cal_ids,
        eval_ids=eval_ids,
        model_key=f"tiny_{variant}",
        layers=[0, 1],
        device=torch.device("cpu"),
        q=0.80,
        k_rot=2,
        batch_size=2,
        seed=42,
        modes=("zero", "cond_mean"),
        n_signflip_seeds=3,
        n_single_tokens=6,
    )
    assert res["has_post_mlp_norm"] is (variant == "olmo3_postnorm")
    assert res["has_ln_mean_nullspace"] is (variant == "pythia_parallel_ln")

    for lyr_str in ("0", "1"):
        lrec = res["per_layer"][lyr_str]
        assert lrec["suffix_parity"]["passed"] is True
        for mode in ("zero", "cond_mean"):
            mrec = lrec["modes"][mode]
            assert mrec["rom_factorization_010"]["valid"] is True
            assert mrec["plateau_nat"]["jvp_consistency"]["method"] == "centered_fd_jvp_all"
            assert mrec["plateau_nat"]["jvp_consistency"]["passed"] is True
            assert mrec["plateau_rot"]["valid"] is True
            assert mrec["cross_token_nat"]["single_token_subset"]["scope"] == "seq0_fast_bs1"
            c010 = mrec["controls"]["per_alpha"]["0.10"]
            assert c010["ctrl_Wdown_pushforward"]["pushforward_anisotropic"] is True
            assert c010["sign_flip"]["finite_dose_odd_diagnostic"] is True
            assert c010["direct_logit_lens"]["surrogate_no_suffix_jacobian"] is True
            assert c010["polarization"] is not None
            if variant == "pythia_parallel_ln":
                assert c010["ctrl_rad_resid"]["ctrl_ln_mean_kl"] is not None
                assert c010["ctrl_tan"]["tan_3d_ln"] is not None
                assert c010["ctrl_tan"]["tan_3d_ln"]["tan_nat_over_tan_iso"] is not None
            assert mrec["verdict"]["valid"] is True
            assert mrec["verdict"]["quadratic_regime_status"] in ("QUADRATIC_VERIFIED", "FINITE_DOSE_DRIFT")
            assert set(mrec["verdict"]["mechanism_shares"].keys()) == {
                "token_norm_share",
                "cross_token_share",
                "radial_or_ln_share",
                "subspace_share",
            }


def test_qwen2_moe_end_to_end_cpu_with_zero_ablation_trap_and_4l_jaccard():
    from transformers.models.qwen2_moe.configuration_qwen2_moe import Qwen2MoeConfig
    from transformers.models.qwen2_moe.modeling_qwen2_moe import Qwen2MoeForCausalLM

    torch.manual_seed(21)
    # num_experts=16, top_k=1 -> 15/16 = 93.75% structural zeros > q=0.922!
    # Triggers BOTH global_q0922_guard_check trap verification AND active-support success!
    cfg = Qwen2MoeConfig(
        vocab_size=48,
        hidden_size=16,
        intermediate_size=16,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=32,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_experts=16,
        num_experts_per_tok=1,
        norm_topk_prob=False,
        decoder_sparse_step=1,
    )
    model = Qwen2MoeForCausalLM(cfg).to(torch.float32).eval()
    with torch.no_grad():
        for lyr in model.model.layers:
            nn.init.normal_(lyr.mlp.gate.weight, std=0.25)
            nn.init.normal_(lyr.mlp.shared_expert_gate.weight, std=0.25)
            if hasattr(lyr.mlp.experts, "gate_up_proj"):
                nn.init.normal_(lyr.mlp.experts.gate_up_proj, std=0.15)
                nn.init.normal_(lyr.mlp.experts.down_proj, std=0.15)

    cal_ids = torch.randint(0, 48, (8, 12))
    eval_ids = torch.randint(0, 48, (4, 10))
    res = exp_b.run_moe_curvature_mechanism_eval(
        model=model,
        cal_ids=cal_ids,
        eval_ids=eval_ids,
        model_key="tiny_qwen2_moe",
        layers=[0, 1],
        device=torch.device("cpu"),
        q_active=0.922,
        q_global_secondary=0.980,
        k_rot=2,
        batch_size=2,
        min_tokens_per_expert=1,
        seed=42,
        modes=("zero", "cond_mean"),
        run_fwht_parity=True,  # 16 * 16 = 256 (power of 2) -> exercises LW_fwht parity too!
        n_signflip_seeds=2,
        n_single_tokens=6,
    )
    assert res["norm_topk_prob"] is False
    assert res["has_shared_expert"] is True
    assert res["kron_validation"]["all_passed"] is True
    assert res["global_q0922_guard_check"]["trap_verified"] is True
    assert res["other_branch_mode"] == "unchanged_weights_live_recompute"
    assert res["comparison_framing"] == "routed_vs_shared_within_layer"

    l0_zero = res["per_layer_1l"]["0"]["modes"]["zero"]
    for br in (
        "routed_IE_haar",
        "routed_LW_active_kron",
        "routed_LW_kron_q_global_0980",
        "routed_LW_active_fwht_parity",
        "shared_only_haar",
    ):
        assert br in l0_zero
        assert l0_zero[br]["rom_factorization_010"]["valid"] is True
        assert l0_zero[br]["plateau_nat"]["valid"] is True
        assert l0_zero[br]["plateau_rot"]["valid"] is True
    for full_br in (
        "routed_IE_haar",
        "routed_LW_active_kron",
        "routed_LW_active_fwht_parity",
        "shared_only_haar",
    ):
        c010 = l0_zero[full_br]["controls"]["per_alpha"]["0.10"]
        assert c010["ctrl_Wdown_pushforward"]["available"] is True
        assert c010["polarization"] is not None
        assert "1" in l0_zero[full_br]["downstream_router_jaccard_nat"]
        assert l0_zero[full_br]["verdict"]["valid"] is True
    assert "2" in l0_zero["shared_only_haar"]["downstream_router_jaccard_nat"]

    sim4l = res["simultaneous_4l"]
    assert sim4l["other_branch_mode"] == "unchanged_weights_live_recompute"
    assert sim4l["comparison_framing"] == "routed_vs_shared_within_layer"
    assert set(sim4l["branches"].keys()) == {"routed_IE_haar", "routed_LW_active_kron", "shared_only_haar"}
    ie4 = sim4l["branches"]["routed_IE_haar"]["zero"]
    assert ie4["valid_global"] is True
    assert ie4["valid_pertok"] is True
    assert ie4["n_no_bracket_total"] == 0
    assert ie4["rom_factorization_4l"]["valid"] is True
    assert "2" in sim4l["branches"]["shared_only_haar"]["zero"]["downstream_router_jaccard_nat"]
    assert "2" in sim4l["branches"]["shared_only_haar"]["zero"]["downstream_router_jaccard_rot0_pertok"]


# ---------------------------------------------------------------------------
# 10. CLI & Atomic Shard Persistence Test
# ---------------------------------------------------------------------------

def test_cli_b0_synth_atomic_shard_write(tmp_path: Path):
    exp_b.main(["--stages", "b0_synth", "--out-dir", str(tmp_path), "--seed", "42"])
    b0_file = tmp_path / "v7_exp_b_b0_synth.json"
    manifest_file = tmp_path / "v7_exp_b_manifest.json"
    assert b0_file.exists()
    assert manifest_file.exists()
    # No leftover .tmp files
    assert not list(tmp_path.glob("*.tmp.*"))
    b0_data = json.loads(b0_file.read_text(encoding="utf-8"))
    assert b0_data["all_passed"] is True
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert manifest["b0_all_passed"] is True


# ---------------------------------------------------------------------------
# 11. Gate-1 P0 Regression & Sabotage-Cleanup Unit Tests
# ---------------------------------------------------------------------------

def test_chunked_fp64_parity_and_jvp_fisher_equivalence():
    torch.manual_seed(31)
    a = torch.randn((4, 7, 53), dtype=torch.float32)
    b = a + 1e-4 * torch.randn_like(a)
    rms_chunked, max_chunked = exp_b.chunked_logit_diff_stats_fp64(a, b, chunk_size=3)
    diff = a.to(torch.float64) - b.to(torch.float64)
    rms_ref = float(torch.sqrt(torch.mean(diff * diff)).item())
    max_ref = float(torch.max(torch.abs(diff)).item())
    assert abs(rms_chunked - rms_ref) < 1e-14
    assert abs(max_chunked - max_ref) < 1e-14

    # Verify chunked vs unchunked eval_jvp_fisher & eval_direct_logit_lens_kl on a tiny model
    model = _TinyDenseLM(variant="qwen2_prenorm", vocab=48, d_model=16, d_mlp=32, n_layers=3).eval()
    adapter = exp_b.UnifiedDenseMLPAdapter(model)
    eval_ids = torch.randint(0, 48, (4, 10))
    ctx = exp_b.PostNormSuffixContext(
        model=model,
        layers_all=adapter.layers,
        final_norm=adapter.final_norm,
        lm_head=adapter.lm_head,
        target_layers=[0],
        eval_ids=eval_ids,
        batch_size=2,
        device=torch.device("cpu"),
        down_proj_fn=adapter.down_proj_module,
        post_norm_fn=adapter.post_mlp_norm,
    )
    dp = torch.randn((4, 9, 16), dtype=torch.float32) * 0.05
    par = ctx.verify_suffix_parity(0, dp, chunk_size=3)
    assert par["passed"] is True
    q_c3, m_c3 = ctx.eval_jvp_fisher(0, dp, chunk_size=3)
    q_c999, m_c999 = ctx.eval_jvp_fisher(0, dp, chunk_size=10000)
    assert m_c3 == "centered_fd_jvp_all" and m_c999 == "centered_fd_jvp_all"
    assert abs(q_c3 - q_c999) < 1e-10
    dll_c3 = ctx.eval_direct_logit_lens_kl(dp, chunk_size=3)
    dll_c999 = ctx.eval_direct_logit_lens_kl(dp, chunk_size=10000)
    # F.linear fp32 BLAS SGEMM blocking (M=3 vs M=18) + fp64 sum associativity can differ by ~6e-12
    assert abs(dll_c3 - dll_c999) < 1e-10


def test_4l_invalid_match_counterexample_and_no_bracket_verdict_label():
    # Codex P0 #3 exact reproduction: dd=[1, 0], target=[1, 1] -> n_no_bracket=1, valid_match=False!
    scalars = {
        "yy": np.array([1.0, 1.0]),
        "yd": np.array([0.0, 0.0]),
        "dd": np.array([1.0, 0.0]),
        "uu": np.array([1.0, 1.0]),
        "uv": np.array([0.0, 0.0]),
        "vv": np.array([1.0, 0.0]),
    }
    target = np.array([1.0, 1.0])
    _, pt_meta = exp_b.solve_pertok_postnorm_scales(
        scalars, target, d_model=4, eps=1e-5, is_identity_norm=True
    )
    assert pt_meta["n_no_bracket"] == 1
    assert pt_meta["valid_match"] is False

    rom = exp_b.compute_per_layer_rom_factorization(
        kl_nat_mean=0.25,
        kl_rot_global_mean=0.20,
        kl_rot_pertok_mean=0.18,
        valid_global=True,
        valid_pertok=bool(pt_meta["valid_match"]),
        layer_label="codex_4l_counterexample",
    )
    assert rom["valid"] is False
    assert rom["status"] == "invalid_no_bracket_excluded"
    assert rom["R_PerTok"] is None

    # Neon P0-4: classifier must distinguish INVALID_NO_BRACKET_EXCLUDED from INVALID_ZERO_NATIVE_WRITE
    v_nb = exp_b.classify_curvature_mechanism(
        plateau_nat={"valid": True, "status": "valid"},
        cross_token_nat={},
        cross_token_rot={},
        controls={},
        rom_factorization_010=rom,
    )
    assert v_nb["primary_verdict"] == "INVALID_NO_BRACKET_EXCLUDED"
    assert v_nb["valid"] is False


def test_lw_cond_mean_excluded_expert_zero_rotated_write_and_streaming_budget():
    # Self-contained 2-expert MoE module testing Codex P0 #4 ([200, 1] counts, threshold 200)
    # AND full streaming > 4096 tokens without capping!
    class _TinyExpert(nn.Module):
        def __init__(self, d_model: int, d_exp: int) -> None:
            super().__init__()
            self.gate_proj = nn.Linear(d_model, d_exp, bias=False)
            self.up_proj = nn.Linear(d_model, d_exp, bias=False)
            self.down_proj = nn.Linear(d_exp, d_model, bias=False)

    class _TinyMoEBlock(nn.Module):
        def __init__(self, d_model: int, d_exp: int, n_experts: int = 8) -> None:
            super().__init__()
            self.gate = nn.Linear(d_model, n_experts, bias=False)
            self.top_k = 1
            self.norm_topk_prob = True
            self.experts = nn.ModuleList([_TinyExpert(d_model, d_exp) for _ in range(n_experts)])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            orig = x.shape
            xf = x.reshape(-1, orig[-1])
            probs = F.softmax(self.gate(xf), dim=-1, dtype=torch.float32)
            tk_w, tk_idx = torch.topk(probs, 1, dim=-1)
            tk_w = tk_w / tk_w.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            out = torch.zeros_like(xf)
            for e_i, exp_m in enumerate(self.experts):
                hit = (tk_idx[:, 0] == e_i)
                if hit.any():
                    h_e = xf[hit]
                    u_e = F.silu(exp_m.gate_proj(h_e)) * exp_m.up_proj(h_e)
                    out[hit] = exp_m.down_proj(u_e * tk_w[hit])
            return out.reshape(orig)

    class _TinyMoELayer(nn.Module):
        def __init__(self, d_model: int, d_exp: int, n_experts: int = 8) -> None:
            super().__init__()
            self.post_attention_layernorm = _TinyRMSNorm(d_model)
            self.mlp = _TinyMoEBlock(d_model, d_exp, n_experts=n_experts)

        def forward(self, h: torch.Tensor) -> torch.Tensor:
            return h + self.mlp(self.post_attention_layernorm(h))

    class _TinyMoELM(nn.Module):
        def __init__(self, vocab: int = 32, d_model: int = 8, d_exp: int = 32, n_experts: int = 8) -> None:
            super().__init__()
            self.config = SimpleNamespace(model_type="olmoe", num_experts_per_tok=1, norm_topk_prob=True)
            self.model = nn.Module()
            self.model.embed_tokens = nn.Embedding(vocab, d_model)
            self.model.layers = nn.ModuleList([_TinyMoELayer(d_model, d_exp, n_experts=n_experts) for _ in range(2)])
            self.model.norm = _TinyRMSNorm(d_model)
            self.lm_head = nn.Linear(d_model, vocab, bias=False)

        def forward(self, input_ids: torch.Tensor):
            h = self.model.embed_tokens(input_ids)
            for lyr in self.model.layers:
                h = lyr(h)
            return SimpleNamespace(logits=self.lm_head(self.model.norm(h)))

    torch.manual_seed(55)
    model = _TinyMoELM(vocab=32, d_model=8, d_exp=32, n_experts=8).eval()
    # Bias router so expert 0 gets nearly all tokens (>= 200), while experts 1..7 get < 200 (expert 1 gets 1)!
    with torch.no_grad():
        for lyr in model.model.layers:
            lyr.mlp.gate.weight.zero_()
            lyr.mlp.gate.weight[0, 0] = 10.0
            lyr.mlp.gate.weight[1, 0] = -10.0
            for e_j in range(2, 8):
                lyr.mlp.gate.weight[e_j, 0] = -20.0
        model.model.embed_tokens.weight[:, 0] = 2.0
        model.model.embed_tokens.weight[31, 0] = -5.0

    # 25 sequences x 10 tokens -> 225 scored tokens; only 1 scored token has ID 31 -> expert 0 has 224, expert 1 has 1!
    cal_ids = torch.randint(0, 30, (25, 10))
    cal_ids[0, 0] = 31
    eval_ids = torch.randint(0, 30, (4, 10))
    eval_ids[0, 0] = 31

    res = exp_b.run_moe_curvature_mechanism_eval(
        model=model,
        cal_ids=cal_ids,
        eval_ids=eval_ids,
        model_key="tiny_excl_exp_moe",
        layers=[0],
        device=torch.device("cpu"),
        q_active=0.75,
        q_global_secondary=0.95,
        k_rot=1,
        batch_size=4,
        min_tokens_per_expert=200,
        seed=42,
        modes=("cond_mean",),
        n_signflip_seeds=2,
        n_single_tokens=4,
    )
    lw_cov = res["per_layer_1l"]["0"]["modes"]["cond_mean"]["routed_LW_active_kron"]["cal_coverage"]
    assert 0 not in lw_cov["excluded_experts"]
    assert 1 in lw_cov["excluded_experts"]
    assert lw_cov["da_rot_excluded_norm_max"] == 0.0
    assert lw_cov["n_cal_tokens_rot_lw"] == 25 * 9

    # Also verify streaming rotated LW calibration honors > 4096 tokens cleanly (e.g. 5,000 tokens)!
    adapter = exp_b.UnifiedMoEAdapter(model)
    w_c = adapter.get_all_expert_weights_fp32(0, torch.device("cpu"))
    h_big = torch.randn((5000, 1, 8), dtype=torch.float32)
    op_kr = exp_b.InterleavedKronRademacher(8, 32, seed=42, device="cpu")
    excl_vec = torch.tensor([False] + [True] * 7)
    mu_r, n_proc = exp_b.stream_rotated_lw_cond_means_fp32(
        adapter, 0, h_big, w_c, op_kr,
        use_fwht=False, q_rot_eff=0.96875, tie_seed=42,
        excl_exp=excl_vec, cal_chunk_tokens=512,
    )
    assert n_proc == 5000
    assert mu_r.shape == (1, 8, 32)
    assert torch.isfinite(mu_r).all()


def test_pythia_ln_mean_only_quadratic_classifies_radial_or_ln_not_subspace():
    # Codex P0 #6 exact reproduction: pure LN-mean-nullspace quadratic F = I - (1/d) 1 1^T
    # Native perturbation is zero-mean (orthogonal to 1/sqrt(d)) -> full curvature 1.0.
    # Rotated perturbation has 50% energy along 1/sqrt(d) -> damped curvature 0.50!
    torch.manual_seed(77)
    bsz, seq_len, d_model, vocab = 4, 8, 16, 32
    q_v = exp_b._orthonormal_zero_sum_readout(vocab, d_model, seed=77)
    sqrt_v = math.sqrt(float(vocab))
    ones_u = torch.ones((d_model,), dtype=torch.float32) / math.sqrt(float(d_model))

    def _ln_null_logits(dp: torch.Tensor) -> torch.Tensor:
        proj_1 = torch.sum(dp * ones_u, dim=-1, keepdim=True) * ones_u
        dp_zero_mean = dp - proj_1
        return F.linear(dp_zero_mean * math.sqrt(0.2), sqrt_v * q_v)

    base_l = _ln_null_logits(torch.zeros((bsz, seq_len, d_model)))

    def _ev_kl(dp: torch.Tensor) -> float:
        return float(exp_b.kl_div_from_logits_fp64(base_l, _ln_null_logits(dp)).mean().item())

    # Build native (strictly orthogonal to ones_u) and rotated (50% energy along ones_u, 50% orthogonal)
    raw = torch.randn((bsz, seq_len, d_model), dtype=torch.float32)
    raw = raw - torch.sum(raw * ones_u, dim=-1, keepdim=True) * ones_u
    dp_nat = raw / torch.linalg.norm(raw, dim=-1, keepdim=True).clamp_min(1e-12)

    orth_r = torch.randn((bsz, seq_len, d_model), dtype=torch.float32)
    orth_r = orth_r - torch.sum(orth_r * ones_u, dim=-1, keepdim=True) * ones_u
    orth_r = orth_r / torch.linalg.norm(orth_r, dim=-1, keepdim=True).clamp_min(1e-12)
    dp_rot = math.sqrt(0.5) * ones_u.view(1, 1, -1) + math.sqrt(0.5) * orth_r

    # x_resid and y_mlp_post orthogonal to ones_u so 2D tangent misses ones_u while 3D tangent captures it!
    x_res = torch.randn((bsz, seq_len, d_model), dtype=torch.float32)
    x_res = x_res - torch.sum(x_res * ones_u, dim=-1, keepdim=True) * ones_u
    y_mlp = torch.randn((bsz, seq_len, d_model), dtype=torch.float32)
    y_mlp = y_mlp - torch.sum(y_mlp * ones_u, dim=-1, keepdim=True) * ones_u

    kl_n = _ev_kl(dp_nat * 0.10)
    kl_r = _ev_kl(dp_rot * 0.10)
    rom = exp_b.compute_per_layer_rom_factorization(kl_n, kl_r, kl_r, layer_label="pythia_ln_null")
    plat_n = exp_b.run_quadratic_plateau_gate(_ev_kl, dp_nat, label="ln_nat")
    plat_r = exp_b.run_quadratic_plateau_gate(_ev_kl, dp_rot, label="ln_rot")
    ct_n = exp_b.run_cross_token_coherence_battery(_ev_kl, dp_nat, seed=77, n_signflip_seeds=3, n_single_tokens=6)
    ct_r = exp_b.run_cross_token_coherence_battery(_ev_kl, dp_rot, seed=77, n_signflip_seeds=3, n_single_tokens=6)
    ctrls = exp_b.eval_seven_controls(
        _ev_kl, dp_nat, dp_rot, x_res, y_mlp,
        has_ln_mean_nullspace=True, alphas=(0.10, 1.00), k_seeds=2, seed=77, label="pythia_ln",
    )
    # 2D tangent ratio is ~0.50, while 3D LN-aware tangent ratio is ~1.000!
    assert abs(ctrls["per_alpha"]["0.10"]["ctrl_tan"]["R_tan_rot_over_nat"] - 0.5) < 0.05
    assert abs(ctrls["per_alpha"]["0.10"]["ctrl_tan"]["tan_3d_ln"]["R_tan_rot_over_nat"] - 1.0) < 1e-2

    verdict = exp_b.classify_curvature_mechanism(
        plateau_nat=plat_n,
        plateau_rot=plat_r,
        cross_token_nat=ct_n,
        cross_token_rot=ct_r,
        controls=ctrls,
        rom_factorization_010=rom,
    )
    assert verdict["diagnostics"]["tan_control_used"] == "tan_3d_ln"
    assert verdict["primary_verdict"] == "RADIAL_OR_LN_NULLSPACE_DAMPING"
    assert verdict["primary_verdict"] != "ANISOTROPIC_SUBSPACE_CURVATURE"


def test_stream_rotated_lw_chunk_invariance_and_cal_budget():
    # Gate-1 Round-2 #4:
    # 1. Default MoE calibration budget must yield >= 32,768 scored tokens after dropping final position!
    assert exp_b.DEFAULT_MOE_CAL_SEQS * (exp_b.DEFAULT_MOE_CAL_SEQ_LEN - 1) >= 32768

    # 2. Exact Codex counterexample: [[1, 2], [3, 4], [100, 200], [300, 400]], identity rotation, q=0.5.
    #    chunk_size=1, 2, 3, 4 must ALL return exact means [2.0, 3.0] (never [50.5, 101.0])!
    class _IdentityRot:
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    class _ExactActAdapter:
        def __init__(self, d_model: int, num_experts: int, d_exp: int, top_k: int) -> None:
            self.d_model = d_model
            self.num_experts = num_experts
            self.d_exp = d_exp
            self.d_total = num_experts * d_exp
            self.top_k = top_k

        def route_fp32(self, layer: int, h_flat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            n = int(h_flat.shape[0])
            tk_w = torch.ones((n, self.top_k), dtype=torch.float32, device=h_flat.device)
            tk_idx = torch.zeros((n, self.top_k), dtype=torch.long, device=h_flat.device)
            return tk_w, tk_idx

    # Build exact SwiGLU weights where silu(W_g h) * (W_u h) reproduces exact rows [[1,2],[3,4],[100,200],[300,400]]
    # Use h = [val0, val1, 1.0]: W_g selects constant 10.0 so silu(10.0) = c, W_u scales by 1/c!
    c_silu = float(F.silu(torch.tensor(10.0, dtype=torch.float64)).item())
    w_g = torch.tensor([[0.0, 0.0, 10.0], [0.0, 0.0, 10.0]], dtype=torch.float32)
    w_u = torch.tensor([[1.0 / c_silu, 0.0, 0.0], [0.0, 1.0 / c_silu, 0.0]], dtype=torch.float32)
    w_cache = [{"W_g": w_g, "W_u": w_u}]
    h_codex = torch.tensor(
        [[[1.0, 2.0, 1.0], [3.0, 4.0, 1.0], [100.0, 200.0, 1.0], [300.0, 400.0, 1.0]]],
        dtype=torch.float32,
    )
    stub_adapter = _ExactActAdapter(d_model=3, num_experts=1, d_exp=2, top_k=1)

    for cs in (1, 2, 3, 4):
        mu_cs, n_tok = exp_b.stream_rotated_lw_cond_means_fp32(
            stub_adapter,
            0,
            h_codex,
            w_cache,
            _IdentityRot(),
            use_fwht=False,
            q_rot_eff=0.5,
            tie_seed=42,
            cal_chunk_tokens=cs,
        )
        assert n_tok == 4
        assert torch.allclose(mu_cs.reshape(-1), torch.tensor([2.0, 3.0], dtype=torch.float32), atol=1e-5)

    # 3. Continuous multi-expert InterleavedKronRademacher: streaming across chunk sizes must match unchunked reference!
    torch.manual_seed(123)
    e_cnt, d_e, d_m = 4, 16, 8
    w_cache_rand = [
        {"W_g": torch.randn((d_e, d_m)), "W_u": torch.randn((d_e, d_m))}
        for _ in range(e_cnt)
    ]

    class _RandRouteAdapter:
        def __init__(self) -> None:
            self.d_model = d_m
            self.num_experts = e_cnt
            self.d_exp = d_e
            self.d_total = e_cnt * d_e
            self.top_k = 2
            self.gate_w = torch.randn((e_cnt, d_m))

        def route_fp32(self, layer: int, h_flat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            probs = F.softmax(F.linear(h_flat, self.gate_w), dim=-1)
            tk_w, tk_idx = torch.topk(probs, self.top_k, dim=-1)
            return tk_w / tk_w.sum(dim=-1, keepdim=True), tk_idx

    ra = _RandRouteAdapter()
    h_rand = torch.randn((37, 1, d_m), dtype=torch.float32)
    op_kr = exp_b.InterleavedKronRademacher(e_cnt, d_e, seed=99, device="cpu")
    excl_m = torch.tensor([False, False, True, False])

    # Unchunked ground truth via build_exact_rank_mask
    a_all, _, tk_all = exp_b.compute_moe_active_activations(ra, 0, h_rand, w_cache_rand)
    a_full = torch.zeros((37, e_cnt, d_e), dtype=torch.float32)
    ri = torch.arange(37).unsqueeze(1).expand_as(tk_all)
    a_full[ri, tk_all, :] = a_all
    a_full[:, excl_m, :] = 0.0
    z_all = op_kr.forward(a_full)
    m_ref, _, _, _ = exp_b.build_exact_rank_mask(z_all.abs(), q=0.73, tie_seed=777)
    mu_ref, _ = exp_b.compute_cond_bulk_mean_fp32(z_all.reshape(1, 37, -1), m_ref.reshape(1, 37, -1))
    mu_ref = mu_ref.reshape(1, e_cnt, d_e)

    for cs in (1, 3, 7, 16, 37):
        mu_s, n_p = exp_b.stream_rotated_lw_cond_means_fp32(
            ra, 0, h_rand, w_cache_rand, op_kr,
            use_fwht=False, q_rot_eff=0.73, tie_seed=777,
            excl_exp=excl_m, cal_chunk_tokens=cs,
        )
        assert n_p == 37
        assert torch.allclose(mu_s, mu_ref, atol=1e-6, rtol=1e-6)


def test_rotated_only_quartic_plateau_and_non_short_circuit_decomposition():
    # Codex P0 #5 (Round-1 & Round-2):
    # 1. Rotated-only quartic term gives rotated plateau ratio ~1.60 while native plateau is 1.00.
    #    Must report quadratic_regime_status == "FINITE_DOSE_DRIFT", quadratic_curvature_certified == False,
    #    rot_plateau_passed == False, AND STILL emit complete mechanism_shares & ordering (NO short-circuit!).
    # 2. Invalid (`valid=False`) OR missing (`None`) rotated gates MUST yield quadratic_curvature_certified == False!
    # 3. Complete certification checks BOTH Global AND PerTok across ALL rotated draws (not just rot0 PerTok!).
    # 4. Locked 5% primary tolerance + dual 10% sensitivity reporting: a 7% wobble fails locked 5%
    #    (`quadratic_curvature_certified is False`) while passing `quadratic_curvature_certified_10pct is True`!
    stub_ct = {"sign_flip": {"0.10": {"cross_token_frac": 0.0, "kl_signflip_mean": 1.0}}}
    stub_controls = {
        "has_ln_mean_nullspace": False,
        "radial_fractions_nat": {"rad_joint_span_frac": 0.05},
        "radial_fractions_rot": {"rad_joint_span_frac": 0.05},
        "per_alpha": {
            "0.10": {
                "kl_nat": 1.0,
                "kl_rot_pertok": 0.65,
                "R_PerTok": 0.65,
                "ctrl_iso_pertok": {"kl_mean": 0.65},
                "ctrl_iso_shared": {"kl_mean": 0.65},
                "ctrl_rad_resid": {"kl": 0.65},
                "ctrl_rad_mlp_post": {"kl": 0.65},
                "ctrl_tan": {
                    "kl_tan_iso": 0.65,
                    "kl_tan_nat": 1.0,
                    "R_tan_rot_over_nat": 0.65,
                    "tan_nat_over_tan_iso": 1.0 / 0.65,
                },
                "sign_flip": {"nat_pos_over_neg": 1.0, "rot_pos_over_neg": 1.0},
            }
        },
    }
    rom = exp_b.compute_per_layer_rom_factorization(1.0, 0.65, 0.65, layer_label="rot_quartic")
    plat_nat_ok = {
        "valid": True,
        "plateau_passed": True,
        "plateau_passed_5pct": True,
        "plateau_passed_10pct": True,
        "sign_sym_005_passed": True,
        "sign_sym_005_passed_5pct": True,
        "sign_sym_005_passed_10pct": True,
        "finite_dose_ratio_100_over_005": 1.0,
    }
    plat_rot_quartic = {
        "valid": True,
        "plateau_passed": False,
        "plateau_passed_5pct": False,
        "plateau_passed_10pct": False,
        "sign_sym_005_passed": True,
        "sign_sym_005_passed_5pct": True,
        "sign_sym_005_passed_10pct": True,
        "finite_dose_ratio_100_over_005": 1.60,
    }
    rot_ct = {"sign_flip": {"0.10": {"cross_token_frac": 0.0, "kl_signflip_mean": 0.65}}}

    v_drift = exp_b.classify_curvature_mechanism(
        plateau_nat=plat_nat_ok,
        plateau_rot=plat_rot_quartic,
        cross_token_nat=stub_ct,
        cross_token_rot=rot_ct,
        controls=stub_controls,
        rom_factorization_010=rom,
    )
    assert v_drift["quadratic_regime_status"] == "FINITE_DOSE_DRIFT"
    assert v_drift["quadratic_curvature_certified"] is False
    assert v_drift["quadratic_curvature_certified_10pct"] is False
    assert v_drift["diagnostics"]["plateau_passed"] is False
    assert v_drift["diagnostics"]["nat_plateau_passed"] is True
    assert v_drift["diagnostics"]["rot_plateau_passed"] is False
    # NEVER short-circuited: complete mechanism decomposition & primary verdict preserved!
    assert v_drift["primary_verdict"] == "ANISOTROPIC_SUBSPACE_CURVATURE"
    assert v_drift["mechanism_shares"]["subspace_share"] > 0.9

    # Exact Codex reproduction: valid=False rotated gate MUST yield quadratic_curvature_certified == False!
    v_invalid_rot = exp_b.classify_curvature_mechanism(
        plateau_nat=plat_nat_ok,
        plateau_rot={"valid": False, "status": "invalid_zero_native_write", "plateau_passed": False},
        cross_token_nat=stub_ct,
        cross_token_rot=rot_ct,
        controls=stub_controls,
        rom_factorization_010=rom,
    )
    assert v_invalid_rot["quadratic_curvature_certified"] is False
    assert v_invalid_rot["quadratic_curvature_certified_10pct"] is False
    assert v_invalid_rot["diagnostics"]["rot_plateau_passed"] is False

    # Missing (None) rotated gate MUST also yield quadratic_curvature_certified == False!
    v_missing_rot = exp_b.classify_curvature_mechanism(
        plateau_nat=plat_nat_ok,
        plateau_rot=None,
        cross_token_nat=stub_ct,
        cross_token_rot=rot_ct,
        controls=stub_controls,
        rom_factorization_010=rom,
    )
    assert v_missing_rot["quadratic_curvature_certified"] is False
    assert v_missing_rot["quadratic_curvature_certified_10pct"] is False

    # Global + multi-rotation summary: rot0 PerTok passes, but rot1 Global fails -> MUST NOT certify!
    rot_summary_fail = exp_b.summarize_rotated_plateau_gates(
        plateau_rot_global=[plat_nat_ok, plat_rot_quartic],
        plateau_rot_pertok=[plat_nat_ok, plat_nat_ok],
        label="global_rot1_fail",
    )
    assert rot_summary_fail["valid"] is True
    assert rot_summary_fail["all_pertok_passed_5pct"] is True
    assert rot_summary_fail["all_global_passed_5pct"] is False
    v_glob_fail = exp_b.classify_curvature_mechanism(
        plateau_nat=plat_nat_ok,
        plateau_rot=rot_summary_fail,
        cross_token_nat=stub_ct,
        cross_token_rot=rot_ct,
        controls=stub_controls,
        rom_factorization_010=rom,
    )
    assert v_glob_fail["quadratic_curvature_certified"] is False
    assert v_glob_fail["primary_verdict"] == "ANISOTROPIC_SUBSPACE_CURVATURE"

    # Locked 5% primary + dual 10% sensitivity: 7% drift fails locked 5% and passes 10% sensitivity!
    def _eval_7pct(dp: torch.Tensor) -> float:
        a = float(torch.linalg.norm(dp).item())
        return (a * a) * (1.0 + 9.333 * (a * a))  # at a=0.05 -> 1.0233; at a=0.10 -> 1.0933 (~6.8% drift!)

    dp_unit = torch.zeros((1, 1, 4), dtype=torch.float32)
    dp_unit[0, 0, 0] = 1.0
    p7 = exp_b.run_quadratic_plateau_gate(_eval_7pct, dp_unit, label="wobble_7pct")
    assert 0.05 < p7["plateau_rel_err"] < 0.10
    assert p7["plateau_passed"] is False
    assert p7["plateau_passed_5pct"] is False
    assert p7["plateau_passed_10pct"] is True

    v_dual = exp_b.classify_curvature_mechanism(
        plateau_nat=p7,
        plateau_rot=plat_nat_ok,
        cross_token_nat=stub_ct,
        cross_token_rot=rot_ct,
        controls=stub_controls,
        rom_factorization_010=rom,
    )
    assert v_dual["quadratic_curvature_certified"] is False
    assert v_dual["quadratic_curvature_certified_10pct"] is True
    assert v_dual["primary_verdict"] == "ANISOTROPIC_SUBSPACE_CURVATURE"
    assert v_dual["mechanism_shares"]["subspace_share"] > 0.9


def test_smoke_isolation_and_verified_cache_resume(tmp_path: Path):
    # Full run writes to tmp_path/v7_exp_b_b0_synth.json
    m_full = exp_b.run_stages(["b0_synth"], tmp_path, smoke=False, seed=42)
    full_shard = tmp_path / "v7_exp_b_b0_synth.json"
    assert full_shard.exists()
    assert m_full["resumed_stages"] == []
    full_bytes_before = full_shard.read_bytes()

    # Smoke run writes strictly to tmp_path/smoke/v7_exp_b_b0_synth.json without touching full shard!
    m_smoke = exp_b.run_stages(["b0_synth"], tmp_path, smoke=True, seed=42)
    smoke_shard = tmp_path / "smoke" / "v7_exp_b_b0_synth.json"
    assert smoke_shard.exists()
    assert full_shard.read_bytes() == full_bytes_before
    assert m_smoke["smoke"] is True

    # Identical full re-run hits verified cache resume!
    m_resume = exp_b.run_stages(["b0_synth"], tmp_path, smoke=False, seed=42)
    assert "b0_synth" in m_resume["resumed_stages"]

    # Changed hyperparameter (seed=99) without --force fails loudly on fingerprint mismatch!
    with pytest.raises(ValueError, match="Stale/mismatched cache"):
        exp_b.run_stages(["b0_synth"], tmp_path, smoke=False, seed=99, force=False)

    # With force=True it cleanly recomputes and updates the shard
    m_force = exp_b.run_stages(["b0_synth"], tmp_path, smoke=False, seed=99, force=True)
    assert m_force["resumed_stages"] == []
    assert json.loads(full_shard.read_text(encoding="utf-8"))["seed"] == 99

    # Tampering with saved backend metadata on disk must fail loudly on cache resume!
    tampered = json.loads(full_shard.read_text(encoding="utf-8"))
    tampered["backend"]["device_name"] = "tampered-gpu-xyz"
    full_shard.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="backend mismatch"):
        exp_b.run_stages(["b0_synth"], tmp_path, smoke=False, seed=99, force=False)
