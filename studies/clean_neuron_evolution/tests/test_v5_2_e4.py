"""Pure-CPU unit tests for V5.2 E4 (C3-Hardened bf16 nulls & Gram SVD + C4-Hardened pure fp32 Fisher).

Covers all Audit Gate 0 numerical & mechanical invariants:
  1. Gram-matrix `eigh` vs `torch.linalg.svd` singular values & top-16 neuron-axis kurtosis (< 1e-5).
  2. Native safetensors raw-header dtype inspection (F32 vs BF16 before cast) & transition policy.
  3. Exact bit-level bf16 ULP forensics & exact tie-handled torch Spearman (< 1e-12 vs scipy).
  4. Model A (global 25-step adaptive bisection), Model B (vectorized per-neuron 25-step bisection),
     Model C (low-rank bf16 rank-inflation check), K-draw summaries (mean/sd/min/max only),
     and end-to-end dtype-gated `analyze_transition_v5_2` with transparent kurtosis reporting.
  5. 2-layer causal-attention + SwiGLU toy model (B=2, with and without `use_reentrant=False`
     gradient checkpointing):
       - `F_exact_tok` prefix-sliced B=1 vs brute-force full-sequence single-token backward (< 1e-6)
       - `F_true_sampled_tok` vs manual sampled-target backward (< 1e-6)
       - `F_pos_local_diag` single-GEMM `(G_y^2)^T @ (X^2)` vs naive explicit loop (< 1e-6)
       - `F_seq_mean` vs manual `reduction="mean"` squared autograd (< 1e-6)
       - End-to-end `evaluate_fisher_estimator_full` with Model A stratified baseline
  6. Split-half Spearman-Brown math & `|W_A|` bf16 exponent-stratified Spearman (confound removal).
  7. E3 CoT rollouts loader (capping & `n_capped_seqs`), `config_hash` shard verification, and CLI flags.
"""
from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from studies.clean_neuron_evolution.lib.mlp_adapter import MLPAdapter
from studies.clean_neuron_evolution.v5_physics.run_p3_posttraining_physics import (
    analyze_delta_w_spectrum,
    compute_fisher_valley_metrics,
)
from studies.clean_neuron_evolution.v5_physics.v5_2_e4_bf16_null_and_fp32_fisher import (
    LINEAGE_REGISTRY,
    OLMO2_TRANSITIONS,
    OLMO3_TRANSITIONS,
    PROJECTIONS,
    SeqSpec,
    analyze_delta_w_spectrum_gram,
    analyze_transition_v5_2,
    bf16_ordered_int,
    build_part1_config,
    build_part2_config,
    build_part2_model_a_bf16_nulls,
    capture_activations_corpus_fp32,
    classify_dtype_transition,
    compute_bf16_exponent_bins,
    compute_bf16_ulp_forensics,
    compute_config_hash,
    compute_continuous_isotropic_null_k_draws,
    compute_continuous_isotropic_null_spectrum_k_draws,
    compute_f_exact_tok_fp32,
    compute_f_pos_local_diag_fp32,
    compute_f_seq_mean_fp32,
    compute_f_true_sampled_tok_fp32,
    compute_file_sha256,
    compute_fisher_valley_metrics_cached,
    compute_spearman_exact_torch,
    compute_spearman_with_precomputed_x,
    compute_stratified_param_spearman,
    compute_stratified_param_spearman_from_cache,
    configure_checkpointed_eval_mode,
    evaluate_fisher_estimator_full,
    evaluate_model_c_lowrank_bf16_inflation,
    fit_model_a_global_bf16_null,
    fit_model_b_per_neuron_bf16_null,
    inspect_safetensors_header_dtypes,
    load_e3_cot_rollouts,
    load_verified_json_shard,
    load_verified_pt_shard,
    param_fisher_to_neuron_fisher,
    parse_args,
    precompute_f1_valley_cache,
    precompute_spearman_ranks_torch,
    precompute_stratified_param_spearman_cache,
    run_part1_c3_hardened,
    run_part2_c4_hardened,
    save_verified_json_shard,
    save_verified_pt_shard,
    spearman_brown,
    summarize_k_draws,
    validate_and_hash_cot_rollouts_file,
)


# ---------------------------------------------------------------------------
# Helpers: Synthetic Safetensors Writer & 2-Layer Causal SwiGLU Toy Model
# ---------------------------------------------------------------------------

def _write_minimal_safetensors(path: Path, tensors: Dict[str, Tuple[str, Tuple[int, ...], bytes]]) -> Path:
    """Write a valid binary .safetensors file directly without external deps."""
    header: Dict[str, object] = {}
    offset = 0
    chunks: List[bytes] = []
    for name, (dtype_str, shape, raw_bytes) in tensors.items():
        end = offset + len(raw_bytes)
        header[name] = {"dtype": dtype_str, "shape": list(shape), "data_offsets": [offset, end]}
        chunks.append(raw_bytes)
        offset = end
    hdr_bytes = json.dumps(header).encode("utf-8")
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for c in chunks:
            f.write(c)
    return path


class _TinyRMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


class _TinyCausalSelfAttention(nn.Module):
    """Real multi-head causal self-attention exercising cross-position t <= s gradient paths."""

    def __init__(self, d_model: int, n_heads: int = 2):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.attn_drop = nn.Dropout(p=0.5)  # Non-zero p verifies eval mode stays deterministic!

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, d_model = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        causal_mask = torch.triu(
            torch.full((seq_len, seq_len), float("-inf"), dtype=x.dtype, device=x.device),
            diagonal=1,
        )
        attn = F.softmax(scores + causal_mask.unsqueeze(0).unsqueeze(0), dim=-1)
        attn = self.attn_drop(attn)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
        return self.o_proj(out)


class _TinySwiGLUMLP(nn.Module):
    def __init__(self, d_model: int, d_mlp: int):
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_mlp, bias=False)
        self.up_proj = nn.Linear(d_model, d_mlp, bias=False)
        self.down_proj = nn.Linear(d_mlp, d_model, bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class _TinyCausalOLMo3Layer(nn.Module):
    """Post-Norm OLMo-3-like layer with causal self-attention, SwiGLU MLP, & HF-style checkpointing."""

    def __init__(self, d_model: int, d_mlp: int, n_heads: int = 2):
        super().__init__()
        self.self_attn = _TinyCausalSelfAttention(d_model, n_heads=n_heads)
        self.post_attention_layernorm = _TinyRMSNorm(d_model)
        self.mlp = _TinySwiGLUMLP(d_model, d_mlp)
        self.post_feedforward_layernorm = _TinyRMSNorm(d_model)
        self.gradient_checkpointing = False
        self.ckpt_calls = 0

    def _forward_impl(self, x: torch.Tensor) -> torch.Tensor:
        h = x + self.post_attention_layernorm(self.self_attn(x))
        return h + self.post_feedforward_layernorm(self.mlp(h))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
            self.ckpt_calls += 1
            return torch_checkpoint(self._forward_impl, x, use_reentrant=False)
        return self._forward_impl(x)


class _TinyCausalOLMo3Base(nn.Module):
    def __init__(self, vocab: int, d_model: int, d_mlp: int, n_layers: int):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, d_model)
        self.layers = nn.ModuleList([_TinyCausalOLMo3Layer(d_model, d_mlp) for _ in range(n_layers)])
        self.norm = _TinyRMSNorm(d_model)

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
        h = self.embed_tokens(input_ids)
        for layer in self.layers:
            h = layer(h)
        return SimpleNamespace(last_hidden_state=self.norm(h))


class _TinyCausalOLMo3ForCausalLM(nn.Module):
    def __init__(self, vocab: int = 40, d_model: int = 16, d_mlp: int = 24, n_layers: int = 2):
        super().__init__()
        self.config = SimpleNamespace(model_type="olmo3", use_cache=False)
        self.model = _TinyCausalOLMo3Base(vocab=vocab, d_model=d_model, d_mlp=d_mlp, n_layers=n_layers)
        self.lm_head = nn.Linear(d_model, vocab, bias=False)

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        for layer in self.model.layers:
            layer.gradient_checkpointing = True

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False, logits_to_keep: int = 0):
        h = self.model(input_ids=input_ids, use_cache=use_cache).last_hidden_state
        if isinstance(logits_to_keep, int) and logits_to_keep > 0:
            h = h[:, -logits_to_keep:, :]
        return SimpleNamespace(logits=self.lm_head(h))


# ---------------------------------------------------------------------------
# 1. Fast Gram-Matrix `eigh` vs `torch.linalg.svd` Exactness (< 1e-5)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("shape,neuron_axis", [((256, 64), 0), ((64, 256), 1)])
@pytest.mark.parametrize("scale", [1.0, 1e-5])
def test_gram_eigh_matches_svd_singular_values_and_top16_kurtosis(shape, neuron_axis, scale):
    """Verify fast Gram-matrix eigh matches full torch.linalg.svd to < 1e-5 on SVs & top-16 kurtosis."""
    gen = torch.Generator().manual_seed(101 + shape[0] + neuron_axis)
    m, n = shape
    r = min(m, n)
    # Build well-conditioned heavy-spectrum matrix with distinct leading SVs + realistic noise tail
    q_u, _ = torch.linalg.qr(torch.randn(m, r, generator=gen, dtype=torch.float32))
    q_v, _ = torch.linalg.qr(torch.randn(n, r, generator=gen, dtype=torch.float32))
    # Exponentially decaying top-20 singular values + tail
    svs = torch.exp(-torch.linspace(0.0, 3.0, r)) * float(scale)
    dw = (q_u * svs.unsqueeze(0)) @ q_v.t()

    ref = analyze_delta_w_spectrum(dw, neuron_axis=neuron_axis, top_k_sv=16)
    got = analyze_delta_w_spectrum_gram(dw, neuron_axis=neuron_axis, top_k_sv=16)

    # Frobenius norm, PR, entropy
    assert abs(got["frob_norm"] - ref["frob_norm"]) / max(ref["frob_norm"], 1e-30) < 1e-6
    assert abs(got["eff_rank_pr"] - ref["eff_rank_pr"]) / max(ref["eff_rank_pr"], 1e-12) < 1e-5
    assert abs(got["eff_rank_entropy"] - ref["eff_rank_entropy"]) / max(ref["eff_rank_entropy"], 1e-12) < 1e-5

    # All top-16 singular values
    s_ref = np.asarray(ref["top_singular_values"], dtype=np.float64)
    s_got = np.asarray(got["top_singular_values"], dtype=np.float64)
    rel_sv_err = np.max(np.abs(s_got - s_ref) / np.maximum(s_ref, 1e-30))
    assert rel_sv_err < 1e-5, f"max rel SV error={rel_sv_err:.2e}"

    # All top-16 neuron-axis singular vector excess kurtoses & aggregates
    k_ref = np.asarray(ref["per_sv_excess_kurtosis"], dtype=np.float64)
    k_got = np.asarray(got["per_sv_excess_kurtosis"], dtype=np.float64)
    max_kurt_err = float(np.max(np.abs(k_got - k_ref)))
    assert max_kurt_err < 1e-5, f"max top-16 kurtosis abs error={max_kurt_err:.2e}"
    assert abs(got["mean_excess_kurtosis"] - ref["mean_excess_kurtosis"]) < 1e-5
    assert abs(got["median_excess_kurtosis"] - ref["median_excess_kurtosis"]) < 1e-5
    assert abs(got["mean_ipr"] - ref["mean_ipr"]) < 1e-5


@pytest.mark.parametrize("shape,neuron_axis", [((256, 64), 0), ((64, 256), 1)])
@pytest.mark.parametrize("input_dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("scale", [1.0, 1e-5])
def test_gram_fp64_rank1_reports_exactly_one_valid_mode(shape, neuron_axis, input_dtype, scale):
    """P0-3 (Codex exact rank-1 reproduction test):
    A rank-1 matrix MUST report EXACTLY 1 valid mode (`n_valid_top_sv == 1`,
    `len(per_sv_excess_kurtosis) == 1`) — NOT 16 invented fp32 Gram roundoff modes!
    """
    gen = torch.Generator().manual_seed(31415 + shape[0] + neuron_axis)
    m, n = shape
    n_neurons = m if neuron_axis == 0 else n
    d_other = n if neuron_axis == 0 else m

    # Build a distinct heavy-tailed neuron-axis vector so its excess kurtosis is unmistakably non-zero
    u_n = torch.randn(n_neurons, generator=gen, dtype=torch.float64)
    u_n[0] = 12.0  # strong spike -> huge known excess kurtosis
    u_n = u_n / torch.linalg.norm(u_n)
    v_o = torch.randn(d_other, generator=gen, dtype=torch.float64)
    v_o = v_o / torch.linalg.norm(v_o)

    u_np = u_n.numpy()
    uc = u_np - np.mean(u_np)
    true_kurt = float(np.mean(uc ** 4) / (np.mean(uc ** 2) ** 2) - 3.0)
    assert true_kurt > 20.0

    dw64 = (torch.outer(u_n, v_o) if neuron_axis == 0 else torch.outer(v_o, u_n)) * float(scale)
    dw = dw64.to(dtype=input_dtype)

    got = analyze_delta_w_spectrum_gram(dw, neuron_axis=neuron_axis, top_k_sv=16)

    assert got["n_valid_top_sv"] == 1, f"Expected EXACTLY 1 valid mode, got {got['n_valid_top_sv']}"
    assert len(got["per_sv_excess_kurtosis"]) == 1
    assert abs(got["eff_rank_pr"] - 1.0) < 1e-10
    assert abs(got["eff_rank_entropy"] - 1.0) < 1e-9
    kurt_tol = 1e-5 if input_dtype == torch.float32 else 1e-11
    assert abs(got["per_sv_excess_kurtosis"][0] - true_kurt) < kurt_tol
    assert abs(got["median_excess_kurtosis"] - true_kurt) < kurt_tol
    assert abs(got["mean_excess_kurtosis"] - true_kurt) < kurt_tol

    # Also verify an exact rank-3 matrix reports EXACTLY 3 valid modes
    q_m, _ = torch.linalg.qr(torch.randn(m, 3, generator=gen, dtype=torch.float64))
    q_n, _ = torch.linalg.qr(torch.randn(n, 3, generator=gen, dtype=torch.float64))
    sv3 = torch.tensor([1.0, 0.4, 0.1], dtype=torch.float64) * float(scale)
    dw_r3 = ((q_m * sv3.unsqueeze(0)) @ q_n.t()).to(dtype=input_dtype)
    got3 = analyze_delta_w_spectrum_gram(dw_r3, neuron_axis=neuron_axis, top_k_sv=16)
    assert got3["n_valid_top_sv"] == 3
    assert len(got3["per_sv_excess_kurtosis"]) == 3


# ---------------------------------------------------------------------------
# 2. Native Safetensors Raw-Header Dtype Inspection & Transition Policy
# ---------------------------------------------------------------------------

def test_safetensors_raw_header_dtype_inspection_and_classification(tmp_path: Path):
    f32_path = _write_minimal_safetensors(
        tmp_path / "olmo2_stage1.safetensors",
        {
            "model.layers.4.mlp.gate_proj.weight": ("F32", (4, 4), bytes(4 * 4 * 4)),
            "model.layers.4.mlp.down_proj.weight": ("F32", (4, 4), bytes(4 * 4 * 4)),
        },
    )
    bf16_path = _write_minimal_safetensors(
        tmp_path / "olmo2_sft.safetensors",
        {
            "model.layers.4.mlp.gate_proj.weight": ("BF16", (4, 4), bytes(4 * 4 * 2)),
            "model.layers.4.mlp.down_proj.weight": ("BF16", (4, 4), bytes(4 * 4 * 2)),
        },
    )

    d_f32 = inspect_safetensors_header_dtypes(f32_path)
    d_bf16 = inspect_safetensors_header_dtypes(bf16_path, keys=["model.layers.4.mlp.gate_proj.weight"])
    assert d_f32 == {
        "model.layers.4.mlp.gate_proj.weight": "F32",
        "model.layers.4.mlp.down_proj.weight": "F32",
    }
    assert d_bf16 == {"model.layers.4.mlp.gate_proj.weight": "BF16"}

    c_ff = classify_dtype_transition("F32", "F32")
    assert c_ff["is_f32_to_f32"] and not c_ff["bf16_forensics_applicable"] and not c_ff["is_dtype_cast_transition"]

    c_fb = classify_dtype_transition("F32", "BF16")
    assert c_fb["is_f32_to_bf16_cast"] and c_fb["is_dtype_cast_transition"] and not c_fb["bf16_forensics_applicable"]

    c_bb = classify_dtype_transition("BF16", "BF16")
    assert c_bb["is_bf16_to_bf16"] and c_bb["bf16_forensics_applicable"] and not c_bb["is_dtype_cast_transition"]

    # Confirm all 9 transitions are registered (including OLMo-3 sft->dpo)
    assert len(OLMO2_TRANSITIONS) == 5
    assert len(OLMO3_TRANSITIONS) == 4
    assert ("sft", "dpo") in OLMO3_TRANSITIONS


# ---------------------------------------------------------------------------
# 3. Exact bf16 ULP Forensics & Exact Tie-Handled Torch Spearman
# ---------------------------------------------------------------------------

def test_bf16_ulp_forensics_exact_steps_and_boundaries():
    # Construct known bf16 values including power-of-2 boundary (1.0) and zero crossing
    base_vals = torch.tensor(
        [1.0, 1.0, 1.0, 1.0, -0.5, 0.0, 0.25, 2.0],
        dtype=torch.bfloat16,
    )
    pos_inf = torch.tensor(float("inf"), dtype=torch.bfloat16)
    neg_inf = torch.tensor(float("-inf"), dtype=torch.bfloat16)

    def _step(v: torch.Tensor, k: int) -> torch.Tensor:
        out = v.clone()
        direction = pos_inf if k > 0 else neg_inf
        for _ in range(abs(k)):
            out = torch.nextafter(out, direction)
        return out

    # Planned exact ULP shifts: [0, +1, -1 (across 2^0 boundary!), +2, +3, +1 (from 0), -5, 0]
    shifts = [0, 1, -1, 2, 3, 1, -5, 0]
    target_vals = torch.stack([_step(base_vals[i], shifts[i]) for i in range(len(shifts))])

    # Check ordered int distances directly
    diffs = (bf16_ordered_int(target_vals) - bf16_ordered_int(base_vals)).tolist()
    assert diffs == shifts

    ulp = compute_bf16_ulp_forensics(base_vals.to(torch.float32), target_vals.to(torch.float32))
    assert ulp["n_params"] == 8
    assert ulp["n_changed"] == 6
    assert abs(ulp["frac_changed"] - 6.0 / 8.0) < 1e-12
    assert abs(ulp["frac_1_ulp"] - 3.0 / 8.0) < 1e-12  # +1, -1, +1
    assert abs(ulp["frac_2_ulp"] - 1.0 / 8.0) < 1e-12  # +2
    assert abs(ulp["frac_ge3_ulp"] - 2.0 / 8.0) < 1e-12  # +3, -5
    assert abs(ulp["frac_1_ulp_among_changed"] - 3.0 / 6.0) < 1e-12
    assert ulp["max_abs_bf16_roundtrip_err_a"] == 0.0
    assert ulp["max_abs_bf16_roundtrip_err_b"] == 0.0


def test_compute_spearman_exact_torch_matches_scipy_with_heavy_ties():
    rng = np.random.default_rng(77)
    # Heavy ties: 60% zeros + discrete bf16 magnitudes
    x_np = rng.choice([0.0, 0.0, 0.0, 1.0, 1.0, 2.0, 4.0, 8.0], size=4096).astype(np.float32)
    y_np = (0.3 * x_np + rng.choice([0.0, 0.0, 0.5, 1.0, 2.0], size=4096)).astype(np.float32)

    ref = spearmanr(x_np, y_np)
    got = compute_spearman_exact_torch(torch.from_numpy(x_np), torch.from_numpy(y_np))

    assert got["n_valid"] == 4096
    assert abs(got["rho"] - float(ref.statistic)) < 1e-12
    assert abs(got["pval"] - float(ref.pvalue)) < 1e-10


# ---------------------------------------------------------------------------
# 4. Models A, B, C bf16-Rounded Nulls, K-Draw Stats, & End-to-End Part 1
# ---------------------------------------------------------------------------

def test_model_a_and_model_b_bf16_bisection_nulls_and_model_c():
    gen = torch.Generator().manual_seed(2025)
    n_neurons, d_model = 128, 64
    w_a = (torch.randn(n_neurons, d_model, generator=gen, dtype=torch.float32) * 0.05).to(torch.bfloat16).to(torch.float32)

    # Plant a realistic small bf16-quantized update (like RLVR/DPO)
    raw_step = torch.randn(n_neurons, d_model, generator=gen, dtype=torch.float32) * 0.0004
    w_b = (w_a + raw_step).to(torch.bfloat16).to(torch.float32)
    dw_obs = w_b - w_a
    target_frob = float(torch.linalg.norm(dw_obs).item())
    assert target_frob > 0.0

    # --- Model A: global 25-step adaptive bisection ---
    z_a = torch.randn(n_neurons, d_model, generator=gen, dtype=torch.float32)
    dw_a, meta_a = fit_model_a_global_bf16_null(w_a, target_frob=target_frob, z=z_a, n_steps=25)
    # Result must lie strictly on the bf16 lattice
    w_a_plus_null = w_a + dw_a
    assert float((w_a_plus_null - w_a_plus_null.to(torch.bfloat16).to(torch.float32)).abs().max().item()) == 0.0
    assert meta_a["achieved_rel_frob_err"] < 0.02, f"Model A rel err too high: {meta_a}"
    assert meta_a["sigma_star"] > 0.0

    # --- Model B: per-neuron vectorized 25-step adaptive bisection (both neuron_axis=0 and 1) ---
    target_row_norms = torch.linalg.norm(dw_obs, dim=1)
    # Explicitly test zero-target neuron handling too
    target_row_norms[0] = 0.0
    z_b = torch.randn(n_neurons, d_model, generator=gen, dtype=torch.float32)
    dw_b, meta_b = fit_model_b_per_neuron_bf16_null(w_a, target_row_norms, z=z_b, neuron_axis=0, n_steps=25)
    assert float(torch.linalg.norm(dw_b[0]).item()) == 0.0
    assert meta_b["n_zero_target_neurons"] >= 1
    assert meta_b["median_achieved_rel_err"] < 0.05
    assert math.isfinite(meta_b["p95_achieved_rel_err"])
    # Check bf16 lattice exactness
    wb_b = w_a + dw_b
    assert float((wb_b - wb_b.to(torch.bfloat16).to(torch.float32)).abs().max().item()) == 0.0

    # Also test down_proj orientation (neuron_axis=1)
    w_a_t = w_a.t().contiguous()  # [d_model, n_neurons]
    z_bt = z_b.t().contiguous()
    dw_bt, meta_bt = fit_model_b_per_neuron_bf16_null(w_a_t, target_row_norms, z=z_bt, neuron_axis=1, n_steps=25)
    assert dw_bt.shape == w_a_t.shape
    assert float(torch.linalg.norm(dw_bt[:, 0]).item()) == 0.0
    assert abs(meta_bt["median_achieved_rel_err"] - meta_b["median_achieved_rel_err"]) < 1e-6

    # --- Model C: low-rank bf16 rank-inflation check ---
    # Plant a truly low-rank (rank=4) tiny perturbation on top of bf16 W_A
    u_lr = torch.randn(n_neurons, 4, generator=gen, dtype=torch.float32)
    v_lr = torch.randn(4, d_model, generator=gen, dtype=torch.float32)
    dw_lr = (u_lr @ v_lr) * 1.5e-4
    mc = evaluate_model_c_lowrank_bf16_inflation(w_a, dw_lr, neuron_axis=0, fixed_ranks=(16, 64), top_k_sv=8)
    assert "r16" in mc["ranks"] and "r64" in mc["ranks"] and "r_pr_obs" in mc["ranks"]
    assert mc["ranks"]["r16"]["PR_before_bf16_round"] <= 4.1
    # Rounding a small rank-4 delta onto bf16 W_A inflates effective rank PR > PR_before
    assert mc["ranks"]["r16"]["PR_after_bf16_round"] > mc["ranks"]["r16"]["PR_before_bf16_round"]


def test_summarize_k_draws_reports_mean_sd_min_max_not_95pct_mc():
    vals = [10.0, 12.0, 14.0, 11.0, 13.0, 15.0, 9.0, 12.5, 11.5, 12.0]
    s = summarize_k_draws(vals)
    assert s["k"] == 10
    assert abs(s["mean"] - float(np.mean(vals))) < 1e-12
    assert abs(s["sd"] - float(np.std(vals, ddof=1))) < 1e-12
    assert s["min"] == 9.0 and s["max"] == 15.0
    # Must NOT invent 95% MC percentiles from K=10 draws
    for forbidden in ("p2_5", "p97_5", "p025", "p975", "ci_lo", "ci_hi", "ci95"):
        assert forbidden not in s


def test_analyze_transition_v5_2_dtype_gating_and_transparent_kurtosis():
    gen = torch.Generator().manual_seed(99)
    d_model, d_mlp = 32, 64
    layers = [4, 12]

    w_a_f32: Dict[int, Dict[str, torch.Tensor]] = {}
    w_a_bf16: Dict[int, Dict[str, torch.Tensor]] = {}
    w_b_bf16: Dict[int, Dict[str, torch.Tensor]] = {}
    f1_map: Dict[int, np.ndarray] = {}
    etok_map: Dict[int, np.ndarray] = {}

    for l in layers:
        ga = torch.randn(d_mlp, d_model, generator=gen) * 0.05
        ua = torch.randn(d_mlp, d_model, generator=gen) * 0.05
        da = torch.randn(d_model, d_mlp, generator=gen) * 0.05
        w_a_f32[l] = {"gate_proj": ga, "up_proj": ua, "down_proj": da}
        w_a_bf16[l] = {k: v.to(torch.bfloat16).to(torch.float32) for k, v in w_a_f32[l].items()}
        w_b_bf16[l] = {
            k: (v + torch.randn(v.shape, generator=gen) * 0.0008).to(torch.bfloat16).to(torch.float32)
            for k, v in w_a_bf16[l].items()
        }
        f1_map[l] = np.linspace(1.0, 20.0, d_mlp)
        etok_map[l] = np.where(np.arange(d_mlp) % 2 == 0, 0.90, 0.60)

    # 1. F32->F32 must SKIP bf16 ULP forensics & bf16-rounded nulls
    res_ff = analyze_transition_v5_2(
        w_a_f32, w_b_bf16, "F32", "F32", f1_map, etok_map,
        probe_layers=layers, top_k_sv=8, k_null=2, bisect_steps=15, seed=42, device=torch.device("cpu"),
    )
    assert res_ff["dtype_audit"]["is_f32_to_f32"]
    assert res_ff["bf16_ulp_forensics_overall"] is None
    assert res_ff["model_a_global_bf16_null"] is None
    assert res_ff["model_b_per_neuron_bf16_null"] is None
    assert res_ff["model_c_lowrank_bf16_inflation"] is None
    assert res_ff["continuous_isotropic_null"]["k_draws"] == 2
    assert "d_ang_geodesic_mean_deg" in res_ff["summary_across_layers"]
    assert "d_ang_chordal_mean" in res_ff["summary_across_layers"]
    # P0-7: Continuous isotropic null spectral baseline MUST be populated even on F32->F32!
    for cont_key in (
        "mean_eff_rank_pr",
        "mean_eff_rank_entropy",
        "median_of_matrix_median_kurtosis",
        "mean_of_matrix_median_kurtosis",
        "mean_of_matrix_mean_kurtosis",
        "by_projection",
    ):
        assert cont_key in res_ff["continuous_isotropic_null"]
    assert res_ff["continuous_isotropic_null"]["mean_eff_rank_pr"]["k"] == 2
    assert res_ff["continuous_isotropic_null"]["mean_eff_rank_pr"]["mean"] > 1.0
    for p_name in PROJECTIONS:
        assert res_ff["continuous_isotropic_null"]["by_projection"][p_name]["eff_rank_pr"]["k"] == 2
        assert res_ff["continuous_isotropic_null"]["by_projection"][p_name]["median_excess_kurtosis"]["k"] == 2

    # 2. F32->BF16 must flag cast and report cast residual ratio while skipping BF16->BF16 nulls
    res_fb = analyze_transition_v5_2(
        w_a_f32, w_b_bf16, "F32", "BF16", f1_map, etok_map,
        probe_layers=layers, top_k_sv=8, k_null=2, bisect_steps=15, seed=42, device=torch.device("cpu"),
    )
    assert res_fb["dtype_audit"]["is_f32_to_bf16_cast"]
    assert res_fb["summary_across_layers"]["f32_to_bf16_cast_residual_frob_ratio_mean"] is not None
    assert res_fb["model_a_global_bf16_null"] is None
    assert res_fb["continuous_isotropic_null"]["mean_eff_rank_pr"]["k"] == 2

    # 3. BF16->BF16 must run full ULP forensics + Models A, B, C + continuous null spectral + transparent kurtosis
    res_bb = analyze_transition_v5_2(
        w_a_bf16, w_b_bf16, "BF16", "BF16", f1_map, etok_map,
        probe_layers=layers, top_k_sv=8, k_null=2, bisect_steps=15, seed=42, device=torch.device("cpu"),
    )
    assert res_bb["dtype_audit"]["is_bf16_to_bf16"]
    assert res_bb["bf16_ulp_forensics_overall"] is not None
    assert res_bb["model_a_global_bf16_null"] is not None
    assert res_bb["model_b_per_neuron_bf16_null"] is not None
    assert res_bb["model_c_lowrank_bf16_inflation"] is not None
    assert res_bb["continuous_isotropic_null"]["mean_eff_rank_pr"]["k"] == 2
    assert res_bb["continuous_isotropic_null"]["median_of_matrix_median_kurtosis"]["k"] == 2
    for l in layers:
        assert res_bb["layers"][f"L{l}"]["continuous_isotropic_null_spectral"]["eff_rank_pr"]["k"] == 2
        for p_name in PROJECTIONS:
            p_rec = res_bb["layers"][f"L{l}"]["projections"][p_name]
            assert p_rec["continuous_isotropic_null_spectral"]["eff_rank_pr"]["k"] == 2
            assert p_rec["continuous_isotropic_null_spectral"]["median_excess_kurtosis"]["k"] == 2
    sp = res_bb["spectral_overall"]
    for key in (
        "median_of_matrix_median_kurtosis",
        "mean_of_matrix_median_kurtosis",
        "mean_of_matrix_mean_kurtosis",
        "n_matrices_median_kurt_lt_3",
    ):
        assert key in sp
    assert len(res_bb["all_12_matrices"]) == len(layers) * 3


def test_continuous_isotropic_null_spectrum_k_draws_standalone():
    """P0-7: Standalone continuous isotropic null spectral baseline populates PR & kurtosis keys."""
    gen = torch.Generator().manual_seed(4242)
    wa = torch.randn(128, 32, generator=gen, dtype=torch.float32) * 0.05
    dw = torch.randn(128, 32, generator=gen, dtype=torch.float32) * 0.002

    spec_null = compute_continuous_isotropic_null_spectrum_k_draws(
        dw, neuron_axis=0, k_draws=3, top_k_sv=8, seed=11, device=torch.device("cpu")
    )
    assert spec_null["k_draws"] == 3
    for k_name in ("eff_rank_pr", "eff_rank_entropy", "median_excess_kurtosis", "mean_excess_kurtosis", "mean_ipr"):
        assert spec_null[k_name]["k"] == 3
        assert math.isfinite(spec_null[k_name]["mean"])
    # Isotropic Gaussian matrix has high PR and near-Gaussian (~0) excess kurtosis
    assert spec_null["eff_rank_pr"]["mean"] > 15.0
    assert abs(spec_null["median_excess_kurtosis"]["mean"]) < 1.5

    # Also check down_proj orientation (neuron_axis=1)
    spec_null_t = compute_continuous_isotropic_null_spectrum_k_draws(
        dw.t().contiguous(), neuron_axis=1, k_draws=3, top_k_sv=8, seed=11, device=torch.device("cpu")
    )
    assert spec_null_t["eff_rank_pr"]["k"] == 3
    assert spec_null_t["eff_rank_pr"]["mean"] > 15.0

    # Also verify compute_continuous_isotropic_null_k_draws(..., compute_spectrum=True)
    kin_and_spec = compute_continuous_isotropic_null_k_draws(
        wa, wa + dw, k_draws=3, seed=11, compute_spectrum=True, neuron_axis=0, top_k_sv=8
    )
    assert "spectral" in kin_and_spec
    assert kin_and_spec["spectral"]["eff_rank_pr"]["k"] == 3
    assert kin_and_spec["spectral"]["median_excess_kurtosis"]["k"] == 3


# ---------------------------------------------------------------------------
# 5. Part 2 Exactness Gates on 2-Layer Causal Attention + SwiGLU Toy Model (B=2)
# ---------------------------------------------------------------------------

def _bruteforce_single_token_fisher_full_seq(
    model: nn.Module,
    seq_specs: List[SeqSpec],
    positions: List[Tuple[int, int]],
    probe_layers: List[int],
    override_targets: Optional[List[int]] = None,
) -> Dict[str, Dict[int, Dict[str, torch.Tensor]]]:
    """Brute-force reference: full-sequence forward (NO prefix slicing) + single-token NLL backward,
    accumulated in fp64 (matching production accumulators and preserving model weight dtype)."""
    model.eval()
    for p in model.parameters():
        p.requires_grad_(True)

    target_params = []
    for l in probe_layers:
        mlp = model.model.layers[l].mlp
        target_params.extend([mlp.gate_proj.weight, mlp.up_proj.weight, mlp.down_proj.weight])
    out_dtype = torch.float64 if target_params[0].dtype == torch.float64 else torch.float32

    half_a = {
        l: {p: torch.zeros_like(getattr(model.model.layers[l].mlp, p).weight, dtype=torch.float64) for p in PROJECTIONS}
        for l in probe_layers
    }
    half_b = {
        l: {p: torch.zeros_like(getattr(model.model.layers[l].mlp, p).weight, dtype=torch.float64) for p in PROJECTIONS}
        for l in probe_layers
    }
    ca = 0
    cb = 0

    for idx, (seq_idx, s) in enumerate(positions):
        spec = seq_specs[seq_idx]
        full_ids = torch.tensor([spec.token_ids], dtype=torch.long)  # FULL sequence [1, T]
        out = model(input_ids=full_ids)
        logits_at_s_minus_1 = out.logits[:, s - 1, :]
        if logits_at_s_minus_1.dtype != torch.float64:
            logits_at_s_minus_1 = logits_at_s_minus_1.to(torch.float32)
        tgt_id = spec.token_ids[s] if override_targets is None else override_targets[idx]
        loss = F.cross_entropy(logits_at_s_minus_1, torch.tensor([tgt_id], dtype=torch.long), reduction="sum")
        grads = torch.autograd.grad(loss, target_params, retain_graph=False)

        acc = half_a if (seq_idx % 2 == 0) else half_b
        if seq_idx % 2 == 0:
            ca += 1
        else:
            cb += 1

        for l_i, l in enumerate(probe_layers):
            for p_i, p_name in enumerate(PROJECTIONS):
                acc[l][p_name] += grads[3 * l_i + p_i].detach().to(torch.float64).pow(2)

    for p in model.parameters():
        p.requires_grad_(False)

    out_full = {l: {p: ((half_a[l][p] + half_b[l][p]) / (ca + cb)).to(out_dtype) for p in PROJECTIONS} for l in probe_layers}
    out_a = {l: {p: (half_a[l][p] / max(ca, 1)).to(out_dtype) for p in PROJECTIONS} for l in probe_layers}
    out_b = {l: {p: (half_b[l][p] / max(cb, 1)).to(out_dtype) for p in PROJECTIONS} for l in probe_layers}
    return {"full": out_full, "half_A": out_a, "half_B": out_b}


@pytest.mark.parametrize("use_ckpt,probe_layers", [(False, [0, 1]), (True, [0, 1]), (True, [1])])
def test_f_exact_tok_prefix_sliced_matches_bruteforce_causal_swiglu_lt_1e6(use_ckpt, probe_layers):
    """Exactness gate: prefix-sliced B=1 `F_exact_tok` matches brute-force full-seq backward on a
    2-layer causal-attention SwiGLU model (B=2), both uncheckpointed & use_reentrant=False!

    Verifies BOTH:
      1. Pure fp32 execution within CPU BLAS tiling margin (< 5e-6 matrix frob_rel, < 1e-5 max_scaled), AND
      2. Exact fp64 execution through `compute_f_exact_tok_fp32` (< 1e-12 across all CPU BLAS backends!).
    """
    torch.manual_seed(1234)
    model = _TinyCausalOLMo3ForCausalLM(vocab=36, d_model=16, d_mlp=24, n_layers=2)
    adapter = MLPAdapter.from_model(model)

    # B=2 sequences with different completion_start (tests both all-token & CoT completion-only!)
    seq_specs = [
        SeqSpec(seq_id=0, token_ids=tuple(torch.randint(0, 36, (10,)).tolist()), completion_start=1),
        SeqSpec(seq_id=1, token_ids=tuple(torch.randint(0, 36, (12,)).tolist()), completion_start=4),
    ]
    positions = [(0, 2), (0, 8), (1, 5), (1, 11)]

    # --- (A) fp32 end-to-end check ---
    ref = _bruteforce_single_token_fisher_full_seq(model, seq_specs, positions, probe_layers=probe_layers)

    if use_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    got, meta = compute_f_exact_tok_fp32(
        model=model,
        adapter=adapter,
        seq_specs=seq_specs,
        probe_layers=probe_layers,
        device=torch.device("cpu"),
        selected_positions=positions,
    )

    assert meta["batch_size"] == 1
    assert meta["n_tokens_total"] == 4
    assert meta["n_tokens_half_A"] == 2 and meta["n_tokens_half_B"] == 2
    assert all(not p.requires_grad for p in model.parameters())

    if use_ckpt:
        # Confirm gradient checkpointing ACTUALLY ran while attention dropout stayed strictly in eval mode!
        assert any(layer.ckpt_calls > 0 for layer in model.model.layers)
        for layer in model.model.layers:
            assert not layer.self_attn.training
            assert not layer.self_attn.attn_drop.training

    for split in ("full", "half_A", "half_B"):
        n_got = param_fisher_to_neuron_fisher(got[split])
        n_ref = param_fisher_to_neuron_fisher(ref[split])
        for l in probe_layers:
            ng = n_got[l]["F_jj_total"]
            nr = n_ref[l]["F_jj_total"]
            neuron_l2_rel = float(np.linalg.norm(ng - nr) / max(float(np.linalg.norm(nr)), 1e-12))
            neuron_max_rel = float(np.max(np.abs(ng - nr)) / max(float(np.max(np.abs(nr))), 1e-12))
            assert neuron_l2_rel < 2e-6, f"Neuron L2 F_exact_tok mismatch ({split} L{l}, ckpt={use_ckpt}): {neuron_l2_rel:.2e}"
            assert neuron_max_rel < 5e-6, f"Neuron max F_exact_tok mismatch ({split} L{l}, ckpt={use_ckpt}): {neuron_max_rel:.2e}"
            for p_name in PROJECTIONS:
                g = got[split][l][p_name]
                r = ref[split][l][p_name]
                assert g.dtype == torch.float32
                frob_rel = float(torch.linalg.norm(g - r) / torch.linalg.norm(r).clamp_min(1e-12))
                max_scaled = float((g - r).abs().max() / r.abs().max().clamp_min(1e-12))
                # fp32 BLAS sgemm tiling on [1, s] vs [1, T] can vary up to ~1-2e-6 across OpenBLAS/MKL/Accelerate
                assert frob_rel < 5e-6, f"F_exact_tok frob_rel ({split} L{l}.{p_name}, ckpt={use_ckpt}): {frob_rel:.2e}"
                assert max_scaled < 1e-5, f"F_exact_tok max_scaled ({split} L{l}.{p_name}, ckpt={use_ckpt}): {max_scaled:.2e}"

    # --- (B) Exact fp64 check through the exact same compute_f_exact_tok_fp32 codepath (< 1e-12 everywhere) ---
    torch.manual_seed(1234)
    model64 = _TinyCausalOLMo3ForCausalLM(vocab=36, d_model=16, d_mlp=24, n_layers=2).double()
    adapter64 = MLPAdapter.from_model(model64)
    ref64 = _bruteforce_single_token_fisher_full_seq(model64, seq_specs, positions, probe_layers=probe_layers)
    if use_ckpt:
        model64.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    got64, _ = compute_f_exact_tok_fp32(
        model=model64,
        adapter=adapter64,
        seq_specs=seq_specs,
        probe_layers=probe_layers,
        device=torch.device("cpu"),
        selected_positions=positions,
    )
    for split in ("full", "half_A", "half_B"):
        n_got64 = param_fisher_to_neuron_fisher(got64[split])
        n_ref64 = param_fisher_to_neuron_fisher(ref64[split])
        for l in probe_layers:
            ng = n_got64[l]["F_jj_total"]
            nr = n_ref64[l]["F_jj_total"]
            assert float(np.linalg.norm(ng - nr) / max(float(np.linalg.norm(nr)), 1e-24)) < 1e-12
            assert float(np.max(np.abs(ng - nr)) / max(float(np.max(np.abs(nr))), 1e-24)) < 1e-12
            for p_name in PROJECTIONS:
                g = got64[split][l][p_name]
                r = ref64[split][l][p_name]
                assert g.dtype == torch.float64
                assert float(torch.linalg.norm(g - r) / torch.linalg.norm(r).clamp_min(1e-24)) < 1e-12
                assert float((g - r).abs().max() / r.abs().max().clamp_min(1e-24)) < 1e-12


def test_f_exact_tok_causal_prefix_algebraic_exactness_fp64():
    """Verify prefix slicing + last-token lm_head is algebraically identical to full-sequence
    single-token backward to < 1e-12 in fp64 across all CPU BLAS backends (zero causal leakage)."""
    torch.manual_seed(777)
    model = _TinyCausalOLMo3ForCausalLM(vocab=24, d_model=12, d_mlp=16, n_layers=2).double()
    model.eval()
    for p in model.parameters():
        p.requires_grad_(True)

    ids_full = torch.randint(0, 24, (1, 10), dtype=torch.long)
    s = 6  # predict ids_full[0, 6] from prefix ids_full[:, :6] (logits at index 5)
    target = ids_full[0, s : s + 1]

    probe_weights = [
        getattr(model.model.layers[l].mlp, p).weight
        for l in (0, 1)
        for p in PROJECTIONS
    ]

    # Full sequence forward + index s-1
    logits_full = model(input_ids=ids_full).logits[:, s - 1, :]
    loss_full = F.cross_entropy(logits_full, target, reduction="sum")
    grads_full = torch.autograd.grad(loss_full, probe_weights)

    # Prefix-sliced forward [:s] + last-token lm_head (logits_to_keep=1)
    logits_pref = model(input_ids=ids_full[:, :s], logits_to_keep=1).logits[:, -1, :]
    loss_pref = F.cross_entropy(logits_pref, target, reduction="sum")
    grads_pref = torch.autograd.grad(loss_pref, probe_weights)

    assert float((logits_full - logits_pref).abs().max().item()) < 1e-13
    for gf, gp in zip(grads_full, grads_pref):
        g2_f = gf.pow(2)
        g2_p = gp.pow(2)
        frob_rel = float(torch.linalg.norm(g2_f - g2_p) / torch.linalg.norm(g2_f).clamp_min(1e-24))
        max_scaled = float((g2_f - g2_p).abs().max() / g2_f.abs().max().clamp_min(1e-24))
        # Relative error with matrix-scale floor (avoids dividing ~1e-15 BLAS ULP diff by ~1e-8 near-zero entries)
        floor = 1e-14 * g2_f.abs().max().clamp_min(1e-24)
        rel_floored = float(((g2_f - g2_p).abs() / (g2_f.abs() + floor)).max().item())
        assert frob_rel < 1e-12, f"fp64 causal prefix frob_rel mismatch: {frob_rel:.2e}"
        assert max_scaled < 1e-12, f"fp64 causal prefix max_scaled mismatch: {max_scaled:.2e}"
        assert rel_floored < 1e-11, f"fp64 causal prefix floored entry mismatch: {rel_floored:.2e}"


def test_f_true_sampled_tok_matches_bruteforce_lt_1e6():
    torch.manual_seed(2026)
    model = _TinyCausalOLMo3ForCausalLM(vocab=36, d_model=16, d_mlp=24, n_layers=2)
    adapter = MLPAdapter.from_model(model)
    probe_layers = [0, 1]
    seq_specs = [
        SeqSpec(seq_id=0, token_ids=tuple(torch.randint(0, 36, (9,)).tolist()), completion_start=1),
        SeqSpec(seq_id=1, token_ids=tuple(torch.randint(0, 36, (9,)).tolist()), completion_start=3),
    ]
    positions = [(0, 4), (1, 7)]
    sampled_targets = [5, 19]

    ref = _bruteforce_single_token_fisher_full_seq(
        model, seq_specs, positions, probe_layers=probe_layers, override_targets=sampled_targets
    )
    got, meta = compute_f_true_sampled_tok_fp32(
        model=model,
        adapter=adapter,
        seq_specs=seq_specs,
        probe_layers=probe_layers,
        device=torch.device("cpu"),
        selected_positions=positions,
        fixed_sampled_targets=sampled_targets,
    )
    assert meta["n_tokens_total"] == 2
    n_got = param_fisher_to_neuron_fisher(got["full"])
    n_ref = param_fisher_to_neuron_fisher(ref["full"])
    for l in probe_layers:
        ng = n_got[l]["F_jj_total"]
        nr = n_ref[l]["F_jj_total"]
        neuron_l2_rel = float(np.linalg.norm(ng - nr) / max(float(np.linalg.norm(nr)), 1e-12))
        neuron_max_rel = float(np.max(np.abs(ng - nr)) / max(float(np.max(np.abs(nr))), 1e-12))
        assert neuron_l2_rel < 2e-6, f"Neuron L2 F_true_sampled_tok mismatch at L{l}: {neuron_l2_rel:.2e}"
        assert neuron_max_rel < 5e-6, f"Neuron max F_true_sampled_tok mismatch at L{l}: {neuron_max_rel:.2e}"
        for p_name in PROJECTIONS:
            g = got["full"][l][p_name]
            r = ref["full"][l][p_name]
            frob_rel = float(torch.linalg.norm(g - r) / torch.linalg.norm(r).clamp_min(1e-12))
            max_scaled = float((g - r).abs().max() / r.abs().max().clamp_min(1e-12))
            assert frob_rel < 5e-6, f"F_true_sampled_tok frob_rel at L{l}.{p_name}: {frob_rel:.2e}"
            assert max_scaled < 1e-5, f"F_true_sampled_tok max_scaled at L{l}.{p_name}: {max_scaled:.2e}"

    # Exact fp64 verification (< 1e-12 across all CPU BLAS backends)
    torch.manual_seed(2026)
    m64 = _TinyCausalOLMo3ForCausalLM(vocab=36, d_model=16, d_mlp=24, n_layers=2).double()
    a64 = MLPAdapter.from_model(m64)
    ref64 = _bruteforce_single_token_fisher_full_seq(
        m64, seq_specs, positions, probe_layers=probe_layers, override_targets=sampled_targets
    )
    got64, _ = compute_f_true_sampled_tok_fp32(
        model=m64,
        adapter=a64,
        seq_specs=seq_specs,
        probe_layers=probe_layers,
        device=torch.device("cpu"),
        selected_positions=positions,
        fixed_sampled_targets=sampled_targets,
    )
    for l in probe_layers:
        for p_name in PROJECTIONS:
            g = got64["full"][l][p_name]
            r = ref64["full"][l][p_name]
            assert float(torch.linalg.norm(g - r) / torch.linalg.norm(r).clamp_min(1e-24)) < 1e-12
            assert float((g - r).abs().max() / r.abs().max().clamp_min(1e-24)) < 1e-12


@pytest.mark.parametrize("use_ckpt", [False, True])
def test_f_pos_local_diag_gemm_matches_naive_loop_lt_1e6_and_differs_from_exact_tok(use_ckpt):
    """Verify `F_pos_local_diag` single-GEMM `(G_y^2)^T @ (X^2)` (accumulated in fp64) matches
    explicit Python per-position loop to < 1e-6 (both uncheckpointed and use_reentrant=False
    checkpointed), and confirm it is distinct from exact causal `F_exact_tok`."""
    torch.manual_seed(4321)
    model = _TinyCausalOLMo3ForCausalLM(vocab=32, d_model=12, d_mlp=20, n_layers=2)
    adapter = MLPAdapter.from_model(model)
    probe_layers = [0, 1]
    seq_specs = [
        SeqSpec(seq_id=0, token_ids=tuple(torch.randint(0, 32, (8,)).tolist()), completion_start=1),
        SeqSpec(seq_id=1, token_ids=tuple(torch.randint(0, 32, (10,)).tolist()), completion_start=4),
    ]

    # --- Naive explicit Python loop reference (fp64 accumulation, explicit sum_t (g_y[t] outer x[t])^2) ---
    model.eval()
    for p in model.parameters():
        p.requires_grad_(True)

    naive_full = {
        l: {p: torch.zeros_like(getattr(model.model.layers[l].mlp, p).weight, dtype=torch.float64) for p in PROJECTIONS}
        for l in probe_layers
    }
    total_scored = 0

    for spec in seq_specs:
        cap_x: Dict[Tuple[int, str], torch.Tensor] = {}
        cap_y: Dict[Tuple[int, str], torch.Tensor] = {}
        hooks = []
        for l in probe_layers:
            mlp = model.model.layers[l].mlp
            for p_name in PROJECTIONS:
                mod = getattr(mlp, p_name)
                def _mk(li, pn):
                    def _fh(_m, inp, out):
                        cap_x[(li, pn)] = inp[0].detach().to(torch.float64)
                        out.retain_grad()
                        cap_y[(li, pn)] = out
                    return _fh
                hooks.append(mod.register_forward_hook(_mk(l, p_name)))

        ids = torch.tensor([spec.token_ids], dtype=torch.long)
        seq_len = len(spec.token_ids)
        logits = model(input_ids=ids).logits[:, spec.completion_start - 1 : seq_len - 1, :].to(torch.float32)
        targets = ids[:, spec.completion_start : seq_len]
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="sum")
        loss.backward()
        total_scored += int(targets.numel())

        # Explicit position-by-position outer-product loop in fp64
        for l in probe_layers:
            for p_name in PROJECTIONS:
                x = cap_x[(l, p_name)][0]                                    # [T, in_dim] fp64
                gy = cap_y[(l, p_name)].grad[0].detach().to(torch.float64)   # [T, out_dim] fp64
                for t in range(x.shape[0]):
                    outer = torch.outer(gy[t], x[t])
                    naive_full[l][p_name] += outer.pow(2)

        for h in hooks:
            h.remove()
        model.zero_grad(set_to_none=True)

    for l in probe_layers:
        for p_name in PROJECTIONS:
            naive_full[l][p_name] = (naive_full[l][p_name] / float(total_scored)).to(torch.float32)
    for p in model.parameters():
        p.requires_grad_(False)

    # --- Implementation under test (with or without use_reentrant=False checkpointing) ---
    if use_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    got, meta = compute_f_pos_local_diag_fp32(
        model=model,
        adapter=adapter,
        seq_specs=seq_specs,
        probe_layers=probe_layers,
        device=torch.device("cpu"),
    )
    assert meta["total_scored_tokens"] == total_scored
    assert "diagnostic" in meta["estimator_role"]

    for l in probe_layers:
        for p_name in PROJECTIONS:
            g = got["full"][l][p_name]
            r = naive_full[l][p_name]
            frob_rel = float(torch.linalg.norm(g - r) / torch.linalg.norm(r).clamp_min(1e-12))
            max_scaled = float((g - r).abs().max() / r.abs().max().clamp_min(1e-12))
            assert frob_rel < 1e-6, f"F_pos_local_diag frob_rel (ckpt={use_ckpt} L{l}.{p_name}): {frob_rel:.2e}"
            assert max_scaled < 1e-6, f"F_pos_local_diag max_scaled (ckpt={use_ckpt} L{l}.{p_name}): {max_scaled:.2e}"

    # Verify F_pos_local_diag != F_exact_tok over ALL exact target positions (diagnostic caveat holds!)
    all_positions = [
        (si, s)
        for si, sp in enumerate(seq_specs)
        for s in range(sp.completion_start, len(sp.token_ids))
    ]
    exact_all, _ = compute_f_exact_tok_fp32(
        model=model,
        adapter=adapter,
        seq_specs=seq_specs,
        probe_layers=probe_layers,
        device=torch.device("cpu"),
        selected_positions=all_positions,
    )
    # Layer 0 has multi-position causal paths feeding Layer 1 attention -> pos_local differs strictly from exact_tok!
    diff_l0 = float((got["full"][0]["gate_proj"] - exact_all["full"][0]["gate_proj"]).abs().max().item())
    assert diff_l0 > 1e-5, "Expected F_pos_local_diag to differ from causal F_exact_tok on Layer 0"


def test_f_seq_mean_matches_manual_autograd_and_end_to_end_evaluator():
    torch.manual_seed(555)
    model = _TinyCausalOLMo3ForCausalLM(vocab=32, d_model=12, d_mlp=20, n_layers=2)
    adapter = MLPAdapter.from_model(model)
    probe_layers = [0, 1]
    seq_specs = [
        SeqSpec(seq_id=0, token_ids=tuple(torch.randint(0, 32, (8,)).tolist()), completion_start=2),
        SeqSpec(seq_id=1, token_ids=tuple(torch.randint(0, 32, (9,)).tolist()), completion_start=3),
    ]

    got, act_stats, meta = compute_f_seq_mean_fp32(
        model=model,
        adapter=adapter,
        seq_specs=seq_specs,
        probe_layers=probe_layers,
        device=torch.device("cpu"),
        capture_act_stats=True,
    )
    assert act_stats is not None
    assert meta["n_seqs_total"] == 2

    # Reference manual reduction="mean" backward (accumulated in fp64)
    for p in model.parameters():
        p.requires_grad_(True)
    ref = {
        l: {p: torch.zeros_like(getattr(model.model.layers[l].mlp, p).weight, dtype=torch.float64) for p in PROJECTIONS}
        for l in probe_layers
    }
    for spec in seq_specs:
        ids = torch.tensor([spec.token_ids], dtype=torch.long)
        logits = model(input_ids=ids).logits[:, spec.completion_start - 1 : len(spec.token_ids) - 1, :]
        targets = ids[:, spec.completion_start :]
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="mean")
        loss.backward()
        for l in probe_layers:
            for p_name in PROJECTIONS:
                ref[l][p_name] += getattr(model.model.layers[l].mlp, p_name).weight.grad.detach().to(torch.float64).pow(2)
        model.zero_grad(set_to_none=True)
    for l in probe_layers:
        for p_name in PROJECTIONS:
            r = (ref[l][p_name] / float(len(seq_specs))).to(torch.float32)
            g = got["full"][l][p_name]
            frob_rel = float(torch.linalg.norm(g - r) / torch.linalg.norm(r).clamp_min(1e-12))
            max_scaled = float((g - r).abs().max() / r.abs().max().clamp_min(1e-12))
            assert frob_rel < 1e-6
            assert max_scaled < 1e-6

    # Smoke-test end-to-end evaluate_fisher_estimator_full with Model A null comparison
    w_base = {
        l: {p: getattr(model.model.layers[l].mlp, p).weight.detach().to(torch.bfloat16).to(torch.float32) for p in PROJECTIONS}
        for l in probe_layers
    }
    dw_trans = {
        "base_to_think_sft": {
            l: {p: (w_base[l][p] + 0.01 * torch.randn_like(w_base[l][p])).to(torch.bfloat16).to(torch.float32) - w_base[l][p] for p in PROJECTIONS}
            for l in probe_layers
        }
    }
    model_a_null = {
        "base_to_think_sft": {
            l: {p: [dw_trans["base_to_think_sft"][l][p].clone()] for p in PROJECTIONS}
            for l in probe_layers
        }
    }
    ev = evaluate_fisher_estimator_full(
        est_name="F_seq_mean",
        est_halves=got,
        est_meta=meta,
        act_stats_by_layer=act_stats,
        w_base=w_base,
        dw_by_transition=dw_trans,
        model_a_null_dw_by_transition=model_a_null,
        reference_f_exact=got["full"],
        min_bin_count=16,
        device=torch.device("cpu"),
    )
    assert "split_half_reliability" in ev
    assert "layer_macro_means" in ev and "pooled" in ev
    assert abs(ev["cross_estimator_vs_F_exact_tok"]["mean_neuron_spearman_vs_F_exact_tok"] - 1.0) < 1e-6
    assert ev["pooled"]["n_neurons"] == 2 * 20


# ---------------------------------------------------------------------------
# 6. Split-Half Spearman-Brown Math & `|W_A|` Exponent-Stratified Spearman
# ---------------------------------------------------------------------------

def test_spearman_brown_exact_formula():
    assert abs(spearman_brown(0.0) - 0.0) < 1e-12
    assert abs(spearman_brown(0.5) - (2.0 / 3.0)) < 1e-12
    assert abs(spearman_brown(0.8) - (8.0 / 9.0)) < 1e-12
    assert abs(spearman_brown(1.0) - 1.0) < 1e-12
    assert spearman_brown(-1.0) is None
    assert spearman_brown(float("nan")) is None
    assert spearman_brown(None) is None


def test_exponent_stratified_spearman_removes_abs_w_confound_and_recovers_true_signal():
    """Key C4 methodological test:
      (a) Pure |W_A|-scale confounding (F ~ |W_A|^2 and dW^2 ~ |W_A|^2 with independent
          noise inside each exponent bin): overall Spearman is strongly positive (> 0.8),
          while within every |W_A| bf16 exponent bin, Spearman collapses to ~0.0!
      (b) Genuine within-bin inverse-Fisher signal (dW^2 ~ 1 / F inside each bin):
          within-bin stratified Spearman cleanly recovers < -0.8!
    """
    rng = np.random.default_rng(2026)
    exponents = [-7, -6, -5, -4, -3]
    per_bin = 2000
    w_parts = []
    f_parts = []
    dw2_confounded_parts = []
    dw2_true_inv_parts = []

    for e in exponents:
        # Uniformly sample |w| in [2^e, 2^(e+1)) with random signs
        u = rng.uniform(1.0, 2.0 - 1e-3, size=per_bin)
        signs = rng.choice([-1.0, 1.0], size=per_bin)
        w_e = (signs * u * (2.0 ** e)).astype(np.float32)

        # Verify exact exponent bin assignment
        bins_e = compute_bf16_exponent_bins(torch.from_numpy(w_e))
        assert bool((bins_e == e).all().item())

        scale = (2.0 ** e) ** 2
        f_noise = rng.uniform(0.5, 1.5, size=per_bin)
        dw_noise = rng.uniform(0.5, 1.5, size=per_bin)
        f_e = (scale * f_noise).astype(np.float32)
        dw2_conf = (scale * dw_noise).astype(np.float32)  # Independent of f_noise inside bin e!
        dw2_inv = (scale / f_noise).astype(np.float32)    # Strictly inverse-F inside bin e!

        w_parts.append(w_e)
        f_parts.append(f_e)
        dw2_confounded_parts.append(dw2_conf)
        dw2_true_inv_parts.append(dw2_inv)

    w_t = torch.from_numpy(np.concatenate(w_parts))
    f_t = torch.from_numpy(np.concatenate(f_parts))
    dw2_conf_t = torch.from_numpy(np.concatenate(dw2_confounded_parts))
    dw2_inv_t = torch.from_numpy(np.concatenate(dw2_true_inv_parts))

    # Case (a): Confounded update
    res_conf = compute_stratified_param_spearman(f_t, dw2_conf_t, w_t, min_bin_count=500)
    assert res_conf["n_qualifying_nonzero_bins"] == len(exponents)
    assert res_conf["overall_spearman_F_vs_dw2"]["rho"] > 0.85, "Expected strong spurious overall correlation"
    assert abs(res_conf["within_bin_weighted_mean_rho"]) < 0.05, (
        f"Expected within-bin Spearman ~ 0.0 after conditioning on |W_A| exponent bin, "
        f"got {res_conf['within_bin_weighted_mean_rho']:.4f}"
    )

    # Case (b): Genuine within-bin inverse-Fisher update
    res_inv = compute_stratified_param_spearman(f_t, dw2_inv_t, w_t, min_bin_count=500)
    assert res_inv["within_bin_weighted_mean_rho"] < -0.95


# ---------------------------------------------------------------------------
# 7. E3 CoT Rollouts Loader, Config-Hash Provenance, & CLI Flags
# ---------------------------------------------------------------------------

def test_load_e3_cot_rollouts_capping_and_logging(tmp_path: Path):
    rollouts = [
        {"prompt_token_ids": [1, 2, 3, 4], "generated_token_ids": [10, 11, 12, 13, 14]},  # len=9 (uncapped)
        {"prompt_token_ids": [1, 2, 3], "generated_token_ids": list(range(20, 40))},       # len=23 -> capped to 12!
        {"prompt_token_ids": [5, 6], "generated_token_ids": [99]},                         # len gen=1 -> skipped
        {"prompt_token_ids": [7, 8, 9], "generated_token_ids": [30, 31, 32]},              # len=6 (uncapped)
    ]
    p = tmp_path / "v5_2_e3_clean_cot_rollouts.json"
    p.write_text(json.dumps({"rollouts": rollouts}), encoding="utf-8")

    specs, meta = load_e3_cot_rollouts(p, tokenizer=None, n_seqs=3, max_cot_len=12)
    assert len(specs) == 3
    assert meta["n_capped_seqs"] == 1
    assert meta["n_skipped_short"] == 1
    assert meta["max_seq_len"] == 12
    assert specs[0].completion_start == 4 and len(specs[0].token_ids) == 9
    assert specs[1].completion_start == 3 and len(specs[1].token_ids) == 12
    assert specs[2].completion_start == 3 and len(specs[2].token_ids) == 6


def test_config_hash_shard_provenance_and_cli_flags(tmp_path: Path):
    h1 = compute_config_hash({"seed": 42, "k_null": 10})
    h2 = compute_config_hash({"seed": 42, "k_null": 5})
    assert len(h1) == 16 and h1 != h2

    jp = tmp_path / f"shard_{h1}.json"
    save_verified_json_shard(jp, {"val": 123}, h1)
    assert load_verified_json_shard(jp, h1)["val"] == 123
    with pytest.raises(ValueError, match="Config-hash mismatch"):
        load_verified_json_shard(jp, h2)

    pp = tmp_path / f"shard_{h1}.pt"
    save_verified_pt_shard(pp, {"t": torch.ones(2)}, h1)
    assert float(load_verified_pt_shard(pp, h1)["t"].sum().item()) == 2.0
    with pytest.raises(ValueError, match="Config-hash mismatch"):
        load_verified_pt_shard(pp, h2)

    # Verify CLI flags & defaults
    a_def = parse_args([])
    assert a_def.evict_cache is True
    assert a_def.run_part1 is False and a_def.run_part2 is False and a_def.smoke is False

    a_custom = parse_args([
        "--run_part1", "--run_part2", "--smoke",
        "--cot_rollouts_path", str(tmp_path / "cot.json"),
        "--evict_cache", "false",
    ])
    assert a_custom.run_part1 is True
    assert a_custom.run_part2 is True
    assert a_custom.smoke is True
    assert a_custom.evict_cache is False
    assert a_custom.cot_rollouts_path == tmp_path / "cot.json"

    a_no_evict = parse_args(["--no_evict_cache"])
    assert a_no_evict.evict_cache is False


# ---------------------------------------------------------------------------
# 8. Audit Gate 1 P0-4 & P1 Tests (CoT SHA-256 Validation, Pure-fp32 Anchor,
#    Cached Bins/Ranks, Base Dtype Gating in Part 2, & Pinned HF Commit SHAs)
# ---------------------------------------------------------------------------

def _make_valid_rollout_list(n: int, token_offset: int = 10) -> List[Dict[str, object]]:
    return [
        {
            "problem_id": i,
            "prompt_token_ids": [1, 2, 3, 4],
            "generated_token_ids": [token_offset + i, token_offset + i + 1, token_offset + i + 2],
        }
        for i in range(n)
    ]


def test_part2_cot_rollouts_strict_validation_and_content_sha256_cache_invalidation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """P0-4: Full Part 2 requires `--cot_rollouts_path`, explicit `smoke == False`,
    `len(rollouts) >= n_cot_seqs`, embeds exact file content SHA-256 in `part2_cfg`/`config_hash`,
    and modifying the rollout file contents at the same path invalidates the Part 2 shard cache!"""
    fake_shas = {
        "base": "a" * 40,
        "sft": "b" * 40,
        "rl_zero": "c" * 40,
    }
    monkeypatch.setattr(
        "studies.clean_neuron_evolution.v5_physics.v5_2_e4_bf16_null_and_fp32_fisher.resolve_part2_commit_shas",
        lambda: dict(fake_shas),
    )

    # 1. Full Part 2 WITHOUT --cot_rollouts_path must fail loudly (never silently skip GSM8K!)
    with pytest.raises(ValueError, match="--cot_rollouts_path is required"):
        run_part2_c4_hardened(out_dir=tmp_path / "out1", cot_rollouts_path=None, smoke=False)

    # 2. Full Part 2 with smoke=True rollouts must fail loudly BEFORE any shard lookup
    smoke_cot = tmp_path / "smoke_cot.json"
    smoke_cot.write_text(
        json.dumps({"smoke": True, "rollouts": _make_valid_rollout_list(64)}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="smoke == False"):
        run_part2_c4_hardened(out_dir=tmp_path / "out2", cot_rollouts_path=smoke_cot, smoke=False)

    # 3. Full Part 2 with missing `smoke` key must fail loudly
    missing_smoke_cot = tmp_path / "missing_smoke_cot.json"
    missing_smoke_cot.write_text(
        json.dumps({"rollouts": _make_valid_rollout_list(64)}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="smoke == False"):
        run_part2_c4_hardened(out_dir=tmp_path / "out3", cot_rollouts_path=missing_smoke_cot, smoke=False)

    # 4. Full Part 2 with smoke=False but too few rollouts (< 64) must fail loudly
    short_cot = tmp_path / "short_cot.json"
    short_cot.write_text(
        json.dumps({"smoke": False, "rollouts": _make_valid_rollout_list(16)}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="len\\(rollouts\\) >= 64"):
        run_part2_c4_hardened(out_dir=tmp_path / "out4", cot_rollouts_path=short_cot, smoke=False)

    # 5. Modifying rollout file contents at the EXACT SAME PATH changes content SHA-256 & invalidates shard cache!
    cot_path = tmp_path / "v5_2_e3_clean_cot_rollouts.json"
    cot_path.write_text(
        json.dumps({"smoke": False, "rollouts": _make_valid_rollout_list(64, token_offset=10)}),
        encoding="utf-8",
    )
    val1 = validate_and_hash_cot_rollouts_file(cot_path, n_cot_seqs=64, smoke=False)
    assert val1["cot_rollouts_sha256"] == compute_file_sha256(cot_path)
    assert len(val1["cot_rollouts_sha256"]) == 64

    cfg1 = build_part2_config(
        probe_layers=[4, 12, 20, 28],
        n_wt_seqs=128,
        n_cot_seqs=64,
        max_cot_len=1024,
        cot_validation=val1,
        k_null_model_a=5,
        bisect_steps=25,
        min_bin_count=1000,
        seed=42,
        smoke=False,
        resolved_shas=fake_shas,
    )
    h1 = compute_config_hash(cfg1)

    # Pre-populate a verified Part 2 shard at h1 and confirm cache HIT before modification
    out_dir = tmp_path / "out_cache"
    shard_dir = out_dir / "_e4_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    save_verified_json_shard(
        shard_dir / f"part2_c4_{h1}.json",
        {"marker": "cached_v1", "config": cfg1},
        h1,
    )
    hit = run_part2_c4_hardened(out_dir=out_dir, cot_rollouts_path=cot_path, smoke=False)
    assert hit["marker"] == "cached_v1"

    # Now mutate ONE token inside the rollout file at the EXACT SAME PATH
    cot_path.write_text(
        json.dumps({"smoke": False, "rollouts": _make_valid_rollout_list(64, token_offset=99)}),
        encoding="utf-8",
    )
    val2 = validate_and_hash_cot_rollouts_file(cot_path, n_cot_seqs=64, smoke=False)
    assert val2["cot_rollouts_sha256"] != val1["cot_rollouts_sha256"]
    cfg2 = build_part2_config(
        probe_layers=[4, 12, 20, 28],
        n_wt_seqs=128,
        n_cot_seqs=64,
        max_cot_len=1024,
        cot_validation=val2,
        k_null_model_a=5,
        bisect_steps=25,
        min_bin_count=1000,
        seed=42,
        smoke=False,
        resolved_shas=fake_shas,
    )
    h2 = compute_config_hash(cfg2)
    assert h2 != h1

    # Confirm run_part2_c4_hardened MISSES the old shard at h1 and attempts fresh weight extraction!
    def _fail_on_extract(*_args, **_kwargs):
        raise RuntimeError("CACHE_MISS_CONFIRMED")

    monkeypatch.setattr(
        "studies.clean_neuron_evolution.v5_physics.v5_2_e4_bf16_null_and_fp32_fisher.inspect_and_extract_probe_weights_hf",
        _fail_on_extract,
    )
    with pytest.raises(RuntimeError, match="CACHE_MISS_CONFIRMED"):
        run_part2_c4_hardened(out_dir=out_dir, cot_rollouts_path=cot_path, smoke=False)


def test_capture_activations_corpus_fp32_zero_fp16_rounding():
    """P1-a: Direct pure-fp32 anchor activation capture returns exact torch.float32 (zero fp16 cast)."""
    torch.manual_seed(909)
    model = _TinyCausalOLMo3ForCausalLM(vocab=32, d_model=12, d_mlp=20, n_layers=2)
    model.eval()
    adapter = MLPAdapter.from_model(model)
    input_ids = torch.randint(0, 32, (6, 8), dtype=torch.long)

    acts = capture_activations_corpus_fp32(
        adapter=adapter, input_ids=input_ids, layers=[0, 1], batch_size=2, device=torch.device("cpu")
    )

    # Compare against manual fp32 down_proj pre-input capture
    ref_acts: Dict[int, torch.Tensor] = {}
    handles = []
    for l in (0, 1):
        def _mk(li):
            def _h(_m, args):
                ref_acts[li] = args[0].detach().to(torch.float32).clone()
            return _h
        handles.append(model.model.layers[l].mlp.down_proj.register_forward_pre_hook(_mk(l)))
    with torch.inference_mode():
        _ = model(input_ids=input_ids)
    for h in handles:
        h.remove()

    for l in (0, 1):
        assert acts[l].dtype == torch.float32
        assert acts[l].shape == (6, 8, 20)
        max_err = float((acts[l] - ref_acts[l]).abs().max().item())
        fp16_err = float((ref_acts[l].to(torch.float16).to(torch.float32) - ref_acts[l]).abs().max().item())
        assert max_err < 1e-6, f"Expected pure-fp32 parity, got {max_err:.2e}"
        assert fp16_err > 1e-4, "Test sanity check: fp16 rounding should visibly perturb activations"
        assert max_err < fp16_err * 1e-2


def test_cached_stratified_spearman_and_f1_valley_exact_match():
    """P1-b: Precomputed |W_A| exponent bins, F_ij ranks, and F1 ranks match uncached exact calls to < 1e-15."""
    rng = np.random.default_rng(1337)
    w_a = torch.from_numpy(
        (rng.choice([-1.0, 1.0], size=4000) * rng.uniform(0.01, 0.5, size=4000)).astype(np.float32)
    ).to(torch.bfloat16).to(torch.float32)
    f_ij = torch.from_numpy(rng.exponential(scale=1.0, size=4000).astype(np.float32))
    dw2_1 = torch.from_numpy(rng.choice([0.0, 0.0, 1e-6, 4e-6, 9e-6], size=4000).astype(np.float32))
    dw2_2 = torch.from_numpy(rng.choice([0.0, 1e-6, 2e-6, 8e-6], size=4000).astype(np.float32))

    # 1. Precomputed single-vector Spearman
    w_ranks = precompute_spearman_ranks_torch(w_a.abs())
    for d in (dw2_1, dw2_2):
        ref_sp = compute_spearman_exact_torch(w_a.abs(), d)
        got_sp = compute_spearman_with_precomputed_x(w_ranks, d)
        assert abs(got_sp["rho"] - ref_sp["rho"]) < 1e-15
        assert abs(got_sp["pval"] - ref_sp["pval"]) < 1e-15

    # 2. Precomputed stratified param Spearman cache reused across multiple draws
    cache = precompute_stratified_param_spearman_cache(f_ij, w_a, min_bin_count=200)
    assert len(cache.qualifying_bins) >= 2
    for d in (dw2_1, dw2_2):
        got_c = compute_stratified_param_spearman_from_cache(cache, d, include_w_dw2=True)
        # Verify against uncached bin-by-bin compute_spearman_exact_torch
        exp_bins = compute_bf16_exponent_bins(w_a)
        assert abs(got_c["overall_spearman_F_vs_dw2"]["rho"] - compute_spearman_exact_torch(f_ij, d)["rho"]) < 1e-15
        assert abs(got_c["overall_spearman_abs_w_vs_dw2"]["rho"] - compute_spearman_exact_torch(w_a.abs(), d)["rho"]) < 1e-15
        for b_lbl, b_entry in got_c["by_exponent_bin"].items():
            e_val = -999 if b_entry["exponent"] is None else b_entry["exponent"]
            mask = exp_bins == e_val
            ref_b = compute_spearman_exact_torch(f_ij[mask], d[mask])
            assert abs(b_entry["spearman_F_vs_dw2"]["rho"] - ref_b["rho"]) < 1e-15

    # 3. Precomputed F1 valley cache
    f1 = rng.uniform(1.0, 25.0, size=512)
    dw2_n = rng.exponential(scale=0.1, size=512)
    f1_cache = precompute_f1_valley_cache(f1, top_frac=0.08)
    ref_fv = compute_fisher_valley_metrics(f1, dw2_n, top_frac=0.08)
    got_fv = compute_fisher_valley_metrics_cached(f1_cache, dw2_n)
    assert abs(got_fv["pi_loc"] - ref_fv["pi_loc"]) < 1e-15
    assert abs(got_fv["spearman_f1_dw2"] - ref_fv["spearman_f1_dw2"]) < 1e-15
    assert abs(got_fv["spearman_pval"] - ref_fv["spearman_pval"]) < 1e-15


def test_part2_model_a_null_dtype_gating():
    """P1-c: Part 2 checks Base & destination native dtypes before constructing Model A bf16 nulls."""
    gen = torch.Generator().manual_seed(5150)
    layers = [4]
    w_base = {
        4: {
            "gate_proj": (torch.randn(32, 16, generator=gen) * 0.05).to(torch.bfloat16).to(torch.float32),
            "up_proj": (torch.randn(32, 16, generator=gen) * 0.05).to(torch.bfloat16).to(torch.float32),
            "down_proj": (torch.randn(16, 32, generator=gen) * 0.05).to(torch.bfloat16).to(torch.float32),
        }
    }
    dw_by_trans = {
        "base_to_think_sft": {
            4: {p: (w_base[4][p] + 0.002 * torch.randn(w_base[4][p].shape, generator=gen)).to(torch.bfloat16).to(torch.float32) - w_base[4][p] for p in PROJECTIONS}
        },
        "base_to_rl_zero_math": {
            4: {p: (w_base[4][p] + 0.002 * torch.randn(w_base[4][p].shape, generator=gen)).to(torch.bfloat16).to(torch.float32) - w_base[4][p] for p in PROJECTIONS}
        },
    }

    # Case 1: BF16 -> BF16 builds nulls for both transitions
    nulls_bb, audits_bb = build_part2_model_a_bf16_nulls(
        w_base=w_base,
        dw_by_transition=dw_by_trans,
        base_native_dtype="BF16",
        dst_native_dtypes={"base_to_think_sft": "BF16", "base_to_rl_zero_math": "BF16"},
        probe_layers=layers,
        k_null_model_a=2,
        bisect_steps=10,
        seed=42,
        device=torch.device("cpu"),
    )
    assert set(nulls_bb.keys()) == {"base_to_think_sft", "base_to_rl_zero_math"}
    assert len(nulls_bb["base_to_think_sft"][4]["gate_proj"]) == 2
    assert audits_bb["base_to_think_sft"]["bf16_forensics_applicable"] is True

    # Case 2: F32 Base -> BF16 dst MUST skip Model A bf16 null and record explicit cast audit
    nulls_fb, audits_fb = build_part2_model_a_bf16_nulls(
        w_base=w_base,
        dw_by_transition=dw_by_trans,
        base_native_dtype="F32",
        dst_native_dtypes={"base_to_think_sft": "BF16", "base_to_rl_zero_math": "F32"},
        probe_layers=layers,
        k_null_model_a=2,
        bisect_steps=10,
        seed=42,
        device=torch.device("cpu"),
    )
    assert nulls_fb == {}
    assert audits_fb["base_to_think_sft"]["is_f32_to_bf16_cast"] is True
    assert audits_fb["base_to_think_sft"]["bf16_forensics_applicable"] is False
    assert audits_fb["base_to_rl_zero_math"]["is_f32_to_f32"] is True
    assert audits_fb["base_to_rl_zero_math"]["bf16_forensics_applicable"] is False


def test_pinned_hf_commit_shas_affect_config_hash_before_shard_lookup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """P1-d: Pinned HF commit SHAs are resolved & embedded in config_hash BEFORE shard lookup."""
    # Part 1 config_hash sensitivity to pinned commit SHAs
    shas_v1: Dict[Tuple[str, str], str] = {}
    for lin_spec in LINEAGE_REGISTRY.values():
        for idx, st in enumerate(lin_spec["stages"]):
            shas_v1[(st.repo_id, st.revision)] = f"{idx:040x}"
    shas_v2 = dict(shas_v1)
    first_key = next(iter(shas_v2.keys()))
    shas_v2[first_key] = "f" * 40

    p1_cfg1 = build_part1_config([4, 12, 20, 28], 10, 25, 128, 42, False, shas_v1)
    p1_cfg2 = build_part1_config([4, 12, 20, 28], 10, 25, 128, 42, False, shas_v2)
    h1 = compute_config_hash(p1_cfg1)
    h2 = compute_config_hash(p1_cfg2)
    assert h1 != h2

    # Confirm run_part1_c3_hardened hits shard at shas_v1 and misses when commit SHA advances to shas_v2
    out_dir = tmp_path / "p1_out"
    shard_dir = out_dir / "_e4_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    save_verified_json_shard(shard_dir / f"part1_c3_{h1}.json", {"marker": "p1_v1"}, h1)

    monkeypatch.setattr(
        "studies.clean_neuron_evolution.v5_physics.v5_2_e4_bf16_null_and_fp32_fisher.resolve_part1_stage_commit_shas",
        lambda: dict(shas_v1),
    )
    assert run_part1_c3_hardened(out_dir=out_dir, smoke=False)["marker"] == "p1_v1"

    monkeypatch.setattr(
        "studies.clean_neuron_evolution.v5_physics.v5_2_e4_bf16_null_and_fp32_fisher.resolve_part1_stage_commit_shas",
        lambda: dict(shas_v2),
    )
    monkeypatch.setattr(
        "studies.clean_neuron_evolution.v5_physics.v5_2_e4_bf16_null_and_fp32_fisher.inspect_and_extract_probe_weights_hf",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("P1_SHA_CACHE_INVALIDATED")),
    )
    with pytest.raises(RuntimeError, match="P1_SHA_CACHE_INVALIDATED"):
        run_part1_c3_hardened(out_dir=out_dir, smoke=False)

    # Part 2 config_hash sensitivity to pinned commit SHAs
    cot_val = {"cot_rollouts_path": None, "cot_rollouts_sha256": None}
    p2_a = build_part2_config(
        [4, 12, 20, 28], 16, 8, 1024, cot_val, 2, 25, 100, 42, True,
        {"base": "1" * 40, "sft": "2" * 40, "rl_zero": "3" * 40},
    )
    p2_b = build_part2_config(
        [4, 12, 20, 28], 16, 8, 1024, cot_val, 2, 25, 100, 42, True,
        {"base": "9" * 40, "sft": "2" * 40, "rl_zero": "3" * 40},
    )
    assert compute_config_hash(p2_a) != compute_config_hash(p2_b)
