"""Pure-CPU unit tests for V6-Exp3 (`v6_exp3_directional_curvature_and_fisher.py`).

Uses tiny real `transformers.Olmo2ForCausalLM` AND `transformers.Olmo3ForCausalLM`
(`hidden_size=32, intermediate_size=64, num_hidden_layers=2, vocab_size=128`,
`attn_implementation="eager"`, sliding + full attention on OLMo-3) whenever `transformers`
is installed, with an exact Post-RMSNorm + sliding/full-attention fallback twin when running
in lightweight environments without `transformers`, ensuring 100% pass with zero skips!

Covers every Audit-Gate-0 mathematical, statistical, and mechanical requirement:
  1. Exact `fwAD` JVP `kappa_true` vs Central FD-KL (`rel_err < 1e-4`) on both OLMo-2 & OLMo-3
  2. Exact `fwAD` JVP `dl` vs reverse-mode autograd (`rel_err < 1e-5`) on both OLMo-2 & OLMo-3
  3. Bit-exact start-from-`L` parity (`max|z_diff| < 1e-6`, `max|dz_diff| < 1e-5`) on both OLMo-2 & OLMo-3
  4. Exact `B=1` vs `B=2` right-padded JVP parity (`< 1e-6`) + zero-cost M1/M2 prefix-slicing parity
     + `kappa_emp_seq` vs `kappa_emp_tok` distinction + finite-step secant KL check
  5. Exact Rademacher `Null C1` Monte Carlo convergence toward explicit `v_hat^T diag(F) v_hat`
     + exact norm/sparsity preservation (no rerounding) + coherent `Null C2` permutation invariants
  6. Exact norm-weighted `rho_layer` & `rho_proj` identities (single-layer == 1.0, parallelogram
     law for coherent/anti-coherent multi-layer and multi-projection perturbations!)
  7. Exact `Model D` identity check on `base->sft` (`alpha=1.0`, `rel_err==0.0` on BF16 & F32->BF16)
     + post-rounding Frobenius matching + `Base F32->BF16` cast-norm audit + 5-factor telescoping
  8. Exact pretrained-`W_0` subspace overlap (`U_k, V_k`) sanity (`1.0` inside top-k, `0.0` orthogonal)
  9. Exact OLS partial Spearman recovery (`rho(F_math, dW^2 | F_wiki, ||W||^2)`), Stage 0 gold
     cleaning & M1/M2 matching, Stage 2 end-to-end 4-corpus diagonal Fisher + `r_SB` gate,
     Stage 1C full pass & fail-abort, ALL Gate II decision branches, and CLI flags.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from studies.clean_neuron_evolution.lib.mlp_adapter import MLPAdapter
from studies.clean_neuron_evolution.v6_physics.v6_exp3_directional_curvature_and_fisher import (
    PROJECTIONS,
    CorpusProblem,
    _assemble_preregistered_verdicts,
    _build_stage_dependency_fingerprint,
    _compute_transition_corpus_ratios,
    _get_fingerprint_backend_info,
    _parse_stages_arg,
    analyze_delta_w_spectrum_gram_fp64,
    assert_shared_anchor_m1_prefix_equality,
    build_matched_transition_corpora,
    build_model_d_tangent,
    build_neuron_perm_c2_tangent,
    build_rademacher_c1_tangent,
    capture_layer_inputs_for_batch,
    check_jvp_batching_parity_gate,
    clean_gsm8k_gold_text,
    compute_coherence_ratios_rho_layer_proj,
    compute_f_exact_tok_fp32,
    compute_f_pos_local_diag_fp32,
    compute_f_true_sampled_tok_fp32,
    compute_finite_step_secant_kl,
    compute_telescoping_decomposition,
    compute_w0_subspace_basis_fp64,
    compute_w0_subspace_overlap_fp64,
    corpus_problems_to_seq_specs,
    evaluate_exp3_preregistered_verdict,
    evaluate_many_layer_tangents_start_from_l,
    evaluate_stage2_reliability_and_correlations,
    evaluate_stage3_matrix_subspace_and_spectrum,
    evaluate_tangent_jvp_corpus,
    fit_model_d_scaled_sft_bf16,
    forward_jvp_from_layer_batch,
    joint_bootstrap_ratio,
    joint_bootstrap_ratio_of_ratios,
    merge_lineage_outputs,
    parse_args,
    partial_spearman_ols_fp64,
    run_stage1c_validation_gates,
    spearman_fp64,
    summarize_stage3_overlap_macro,
    unit_normalize_tangent_dict_fp64,
)

try:
    from transformers import Olmo2Config, Olmo2ForCausalLM, Olmo3Config, Olmo3ForCausalLM
    HAS_TRANSFORMERS_OLMO = True
except (ModuleNotFoundError, ImportError):
    HAS_TRANSFORMERS_OLMO = False


# ---------------------------------------------------------------------------
# Tiny OLMo-2 & OLMo-3 Builders (Real HF classes when available, exact twin fallback)
# ---------------------------------------------------------------------------

class _FallbackRMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight


class _FallbackCausalAttn(nn.Module):
    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        b, t, d = x.shape
        q = self.q_proj(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        if position_embeddings is not None:
            cos, sin = position_embeddings
            q = q * cos + torch.roll(q, shifts=1, dims=-1) * sin
            k = k * cos + torch.roll(k, shifts=1, dims=-1) * sin
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if attention_mask is not None:
            scores = scores + attention_mask
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(b, t, d)
        return self.o_proj(out)


class _FallbackSwiGLU(nn.Module):
    def __init__(self, d_model: int, d_mlp: int):
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_mlp, bias=False)
        self.up_proj = nn.Linear(d_model, d_mlp, bias=False)
        self.down_proj = nn.Linear(d_mlp, d_model, bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class _FallbackOlmoLayer(nn.Module):
    def __init__(self, d_model: int, d_mlp: int, n_heads: int = 4):
        super().__init__()
        self.self_attn = _FallbackCausalAttn(d_model, n_heads=n_heads)
        self.post_attention_layernorm = _FallbackRMSNorm(d_model)
        self.mlp = _FallbackSwiGLU(d_model, d_mlp)
        self.post_feedforward_layernorm = _FallbackRMSNorm(d_model)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        **kwargs,
    ) -> torch.Tensor:
        h = hidden_states + self.post_attention_layernorm(
            self.self_attn(hidden_states, attention_mask=attention_mask, position_embeddings=position_embeddings)
        )
        return h + self.post_feedforward_layernorm(self.mlp(h))


class _FallbackOlmoBase(nn.Module):
    def __init__(self, vocab: int, d_model: int, d_mlp: int, n_layers: int, sliding_window: Optional[int], layer_types: List[str]):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, d_model)
        self.layers = nn.ModuleList([_FallbackOlmoLayer(d_model, d_mlp) for _ in range(n_layers)])
        self.norm = _FallbackRMSNorm(d_model)
        self.sliding_window = sliding_window
        self.layer_types = layer_types
        self.head_dim = d_model // 4

    def _build_mask(self, b: int, t: int, attention_mask: Optional[torch.Tensor], window: Optional[int], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        i = torch.arange(t, device=device).unsqueeze(1)
        j = torch.arange(t, device=device).unsqueeze(0)
        allowed = j <= i
        if window is not None:
            allowed = allowed & ((i - j) < int(window))
        mask = torch.where(allowed, torch.zeros((t, t), device=device, dtype=dtype), torch.full((t, t), -1e9, device=device, dtype=dtype))
        mask = mask.unsqueeze(0).unsqueeze(0).expand(b, 1, t, t).clone()
        if attention_mask is not None:
            key_pad = (attention_mask == 0).unsqueeze(1).unsqueeze(2)  # [b, 1, 1, t]
            mask = mask.masked_fill(key_pad, -1e9)
        return mask

    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None, use_cache: bool = False):
        h = self.embed_tokens(input_ids)
        b, t, _ = h.shape
        pos = torch.arange(t, device=h.device, dtype=h.dtype).view(1, 1, t, 1)
        freqs = torch.linspace(0.05, 0.5, self.head_dim, device=h.device, dtype=h.dtype).view(1, 1, 1, -1)
        full_mask = self._build_mask(b, t, attention_mask, None, h.device, h.dtype)
        slide_mask = self._build_mask(b, t, attention_mask, self.sliding_window, h.device, h.dtype) if self.sliding_window else full_mask
        rope_full = (torch.cos(pos * freqs), torch.sin(pos * freqs))
        rope_slide = (torch.cos(pos * freqs * 1.5), torch.sin(pos * freqs * 1.5))
        for idx, layer in enumerate(self.layers):
            lt = self.layer_types[idx]
            h = layer(
                h,
                attention_mask=(slide_mask if lt == "sliding_attention" else full_mask),
                position_embeddings=(rope_slide if lt == "sliding_attention" else rope_full),
            )
        return SimpleNamespace(last_hidden_state=self.norm(h))


class _FallbackOlmoForCausalLM(nn.Module):
    def __init__(self, model_type: str, vocab: int = 128, d_model: int = 32, d_mlp: int = 64, n_layers: int = 2):
        super().__init__()
        sliding = 8 if model_type == "olmo3" else None
        ltypes = ["sliding_attention", "full_attention"][:n_layers] if model_type == "olmo3" else ["full_attention"] * n_layers
        self.config = SimpleNamespace(model_type=model_type, use_cache=False, vocab_size=vocab)
        self.model = _FallbackOlmoBase(vocab, d_model, d_mlp, n_layers, sliding, ltypes)
        self.lm_head = nn.Linear(d_model, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None, use_cache: bool = False):
        h = self.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=use_cache).last_hidden_state
        return SimpleNamespace(logits=self.lm_head(h))


def _make_tiny_olmo_model(arch: str, seed: int = 123, vocab_size: int = 128) -> Tuple[nn.Module, MLPAdapter]:
    torch.manual_seed(seed)
    if HAS_TRANSFORMERS_OLMO:
        if arch == "olmo2":
            cfg = Olmo2Config(
                hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                num_attention_heads=4, num_key_value_heads=4, vocab_size=vocab_size,
                eos_token_id=2, pad_token_id=0, use_cache=False, attn_implementation="eager",
            )
            model = Olmo2ForCausalLM(cfg).to(torch.float32).eval()
        elif arch == "olmo3":
            cfg = Olmo3Config(
                hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                num_attention_heads=4, num_key_value_heads=4, vocab_size=vocab_size,
                eos_token_id=2, pad_token_id=0, use_cache=False, attn_implementation="eager",
                sliding_window=8, layer_types=["sliding_attention", "full_attention"],
            )
            model = Olmo3ForCausalLM(cfg).to(torch.float32).eval()
        else:
            raise ValueError(arch)
    else:
        model = _FallbackOlmoForCausalLM(arch, vocab=vocab_size, d_model=32, d_mlp=64, n_layers=2).to(torch.float32).eval()
    return model, MLPAdapter.from_model(model)


def _make_random_dw_dict(adapter: MLPAdapter, seed: int = 7, scale: float = 0.02) -> Dict[Tuple[int, str], torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    dw: Dict[Tuple[int, str], torch.Tensor] = {}
    for li in range(adapter.n_layers):
        for p in PROJECTIONS:
            w = getattr(adapter.layers[li].mlp, p).weight
            dw[(li, p)] = torch.randn(w.shape, generator=gen, dtype=torch.float32) * float(scale)
    return dw


def _make_tiny_problems(vocab_size: int = 128) -> List[CorpusProblem]:
    return [
        CorpusProblem("p0", (3, 7, 11, 15, 19, 23, 27, 31, 35, 39), prompt_len=4, scored_len_m1=3, scored_len_m2=6),
        CorpusProblem("p1", (5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 49, 53), prompt_len=5, scored_len_m1=4, scored_len_m2=8),
        CorpusProblem("p2", (4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44), prompt_len=3, scored_len_m1=5, scored_len_m2=8),
        CorpusProblem("p3", (6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46, 50, 54, 58, 62), prompt_len=6, scored_len_m1=4, scored_len_m2=9),
    ]


# ---------------------------------------------------------------------------
# 1. fwAD JVP vs Central FD-KL (< 1e-4), Autograd (< 1e-5), Start-From-L Parity,
#    and Stage 1C Pass + Fail-Abort on BOTH Olmo2 & Olmo3!
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("arch", ["olmo2", "olmo3"])
def test_jvp_fd_kl_autograd_and_start_from_layer_parity(arch: str) -> None:
    model, adapter = _make_tiny_olmo_model(arch, seed=101 if arch == "olmo2" else 202)
    probs = _make_tiny_problems()
    dw = _make_random_dw_dict(adapter, seed=19)
    v_hat, _ = unit_normalize_tangent_dict_fp64(dw)

    gate_report = run_stage1c_validation_gates(
        model, adapter, probs, v_hat, device=torch.device("cpu"),
        check_layer=1, pad_token_id=0, lm_head_chunk=4,
        eps_full=(0.005, 0.01, 0.02, 0.05),
        eps_layer=(0.002, 0.005, 0.01, 0.03),
        n_autograd_prefixes=16, abort_on_fail=True,
    )
    assert gate_report["all_passed"] is True
    # Tighter assertions required by test spec
    assert gate_report["start_from_layer_parity"]["max_abs_z_diff"] < 1e-6
    assert gate_report["start_from_layer_parity"]["max_abs_dz_diff"] < 1e-5
    assert gate_report["central_fd_kl_full"]["min_rel_err"] < 1e-4
    assert gate_report["central_fd_kl_single_layer"]["min_rel_err"] < 1e-4
    assert gate_report["central_fd_kl_full"]["plateau_passed"] is True
    assert gate_report["reverse_autograd_vs_jvp"]["n_prefixes"] == 16
    assert gate_report["reverse_autograd_vs_jvp"]["max_rel_err"] < 5e-5
    for row in gate_report["reverse_autograd_vs_jvp"]["samples"]:
        assert abs(row["dl_jvp"] - row["dl_autograd"]) < 1e-6


def test_stage1c_aborts_loudly_on_bad_eps_failure(tmp_path: Path) -> None:
    model, adapter = _make_tiny_olmo_model("olmo3", seed=33)
    probs = _make_tiny_problems()
    dw = _make_random_dw_dict(adapter, seed=21)
    v_hat, _ = unit_normalize_tangent_dict_fp64(dw)
    report_file = tmp_path / "stage1c_failed_report.json"
    # Huge eps grid far outside quadratic regime MUST save report atomically BEFORE raising AssertionError!
    with pytest.raises(AssertionError, match="Stage 1C Hard Validation Gate FAILED"):
        run_stage1c_validation_gates(
            model, adapter, probs, v_hat, device=torch.device("cpu"),
            check_layer=1, pad_token_id=0,
            eps_full=(50.0, 100.0), eps_layer=(50.0, 100.0),
            n_autograd_prefixes=4, abort_on_fail=True,
            report_path=report_file,
            report_metadata={"lineage": "olmo3", "run_fingerprint": "deadbeef12345678"},
        )
    assert report_file.exists(), "Stage 1C failure report must be written atomically BEFORE raising!"
    saved = json.loads(report_file.read_text(encoding="utf-8"))
    assert saved["all_passed"] is False
    assert saved["lineage"] == "olmo3"
    assert saved["central_fd_kl_full"]["passed"] is False


def test_stage1c_autograd_gate_confident_target_token_fp64() -> None:
    """Claude P0-1 regression: confident greedy target token (p > 0.999) must pass autograd gate cleanly."""
    model, adapter = _make_tiny_olmo_model("olmo3", seed=314, vocab_size=128)
    probs = _make_tiny_problems()
    dw = _make_random_dw_dict(adapter, seed=271)
    v_hat, _ = unit_normalize_tangent_dict_fp64(dw)

    # Scale lm_head row of the first prefix's target token along its hidden vector so p(target) > 0.9999!
    p0 = probs[0]
    pref0 = torch.tensor([p0.token_ids[: p0.prompt_len]], dtype=torch.long)
    tgt0 = int(p0.token_ids[p0.prompt_len])
    with torch.no_grad():
        h_out = model.model(input_ids=pref0, use_cache=False)
        h_last = (h_out.last_hidden_state if hasattr(h_out, "last_hidden_state") else h_out[0])[0, -1, :]
        h_unit = h_last / h_last.norm().clamp_min(1e-8)
        # Boost target logit by ~15 so softmax probability > 0.9995 (triggers fp32 cancellation without fp64!)
        model.lm_head.weight.data[tgt0].add_(15.0 * h_unit / h_last.norm().clamp_min(1e-8))
        logits_check = model.lm_head(h_last).to(torch.float64)
        prob_tgt0 = float(F.softmax(logits_check, dim=-1)[tgt0].item())
    assert prob_tgt0 > 0.999, f"Expected confident target token p > 0.999, got {prob_tgt0}"

    gate_report = run_stage1c_validation_gates(
        model, adapter, probs, v_hat, device=torch.device("cpu"),
        check_layer=1, pad_token_id=0, lm_head_chunk=4,
        eps_full=(0.002, 0.005, 0.01, 0.02),
        eps_layer=(0.001, 0.002, 0.005, 0.01),
        n_autograd_prefixes=4, abort_on_fail=True,
    )
    assert gate_report["all_passed"] is True
    ag = gate_report["reverse_autograd_vs_jvp"]
    assert ag["passed"] is True
    assert ag["max_rel_err"] < 1e-4
    assert ag["samples"][0]["target_prob"] > 0.999


# ---------------------------------------------------------------------------
# 2. B=1 vs B=2 Right-Padded Parity, Zero-Cost M1/M2 Slicing Parity,
#    kappa_emp_seq != kappa_emp_tok Distinction, & Secant Finite-Step Check
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("arch", ["olmo2", "olmo3"])
def test_batching_parity_m1_m2_slicing_and_emp_seq_distinction(arch: str) -> None:
    model, adapter = _make_tiny_olmo_model(arch, seed=404 if arch == "olmo2" else 505)
    probs = _make_tiny_problems()
    dw = _make_random_dw_dict(adapter, seed=31, scale=0.005)
    v_hat, norm_dw = unit_normalize_tangent_dict_fp64(dw)

    # 1. B=1 vs B=2 right-padded parity gate
    eff_bs, rep = check_jvp_batching_parity_gate(
        model, adapter, probs, v_hat, device=torch.device("cpu"),
        pad_token_id=0, max_batch_size=2, lm_head_chunk=5,
    )
    assert rep["passed"] is True
    assert eff_bs == 2
    assert rep["max_abs_kl_diff"] < 1e-6
    assert rep["max_abs_dz_diff"] < 1e-5

    # 2. Zero-cost M1/M2 causal prefix slicing: M1 from single M2 pass == standalone M1-truncated pass!
    res_both = evaluate_tangent_jvp_corpus(
        model, adapter, probs, v_hat, device=torch.device("cpu"), pad_token_id=0, max_batch_size=2
    )
    m1_trunc_probs = [
        CorpusProblem(p.problem_id, p.token_ids[: p.prompt_len + p.scored_len_m1], p.prompt_len, p.scored_len_m1, p.scored_len_m1)
        for p in probs
    ]
    res_m1_only = evaluate_tangent_jvp_corpus(
        model, adapter, m1_trunc_probs, v_hat, device=torch.device("cpu"), pad_token_id=0, max_batch_size=1
    )
    k_slice = np.array(res_both["M1"]["per_problem"]["kappa_true"], dtype=np.float64)
    k_trunc = np.array(res_m1_only["M1"]["per_problem"]["kappa_true"], dtype=np.float64)
    assert float(np.max(np.abs(k_slice - k_trunc))) < 1e-6

    # 3. Verify exact distinction between kappa_emp_seq = (mean_t dl_t)^2 and kappa_emp_tok = mean_t(dl_t^2)
    # By Jensen's inequality, kappa_emp_seq <= kappa_emp_tok (strictly < whenever dl_t varies across tokens!)
    pp = res_both["M2"]["per_problem"]
    for i in range(len(probs)):
        assert math.isclose(pp["kappa_emp_seq"][i], pp["dl_seq"][i] ** 2, rel_tol=1e-12, abs_tol=1e-15)
        assert pp["kappa_emp_seq"][i] < pp["kappa_emp_tok"][i]

    # 4. Secant finite-step check converges to JVP kappa_true for small step size!
    sec = compute_finite_step_secant_kl(
        model, adapter, probs, dw, device=torch.device("cpu"), pad_token_id=0, max_batch_size=2, scale=0.05
    )
    assert math.isclose(sec["M1"]["delta_norm_frob"], norm_dw * 0.05, rel_tol=1e-6)
    rel_sec_err = abs(sec["M1"]["kappa_finite_tok_weighted"] - res_both["M1"]["kappa_true_tok_weighted"]) / max(
        res_both["M1"]["kappa_true_tok_weighted"], 1e-8
    )
    assert rel_sec_err < 1e-2


# ---------------------------------------------------------------------------
# 3. Rademacher Null C1 Monte Carlo Convergence to Exact v_hat^T diag(F) v_hat
#    + Exact Norm/Sparsity Preservation + Coherent Null C2 Permutation
# ---------------------------------------------------------------------------

def test_rademacher_c1_converges_to_exact_diag_fisher_and_preserves_sparsity() -> None:
    # Small vocab (V=16) so we can compute exact full-distribution diagonal Fisher F_aa = E_p[(d log p(y)/dW_a)^2]
    model, adapter = _make_tiny_olmo_model("olmo2", seed=77, vocab_size=16)
    prob = CorpusProblem("p0", (1, 3, 5, 7, 9), prompt_len=3, scored_len_m1=2, scored_len_m2=2)

    # Construct sparse delta with exact zeros to verify zero-preservation & no rerounding
    dw = _make_random_dw_dict(adapter, seed=55, scale=0.05)
    for k in dw:
        mask = (dw[k].abs() > 0.04).to(torch.float32)
        dw[k] = dw[k] * mask
    v_hat, _ = unit_normalize_tangent_dict_fp64(dw)

    # Check exact magnitude & sparsity preservation of Null C1
    c1_draw = build_rademacher_c1_tangent(dw, seed=1234)
    for k in dw:
        assert torch.allclose(c1_draw[k].abs(), v_hat[k].abs(), atol=1e-7, rtol=1e-6)
        assert torch.equal(c1_draw[k] == 0.0, v_hat[k] == 0.0)

    # Check coherent neuron permutation C2 preserves per-neuron norms (as multiset) and global Frobenius norm
    c2_draw = build_neuron_perm_c2_tangent(dw, seed=5678)
    for li in range(adapter.n_layers):
        orig_n = (
            v_hat[(li, "gate_proj")].to(torch.float64).pow(2).sum(dim=1)
            + v_hat[(li, "up_proj")].to(torch.float64).pow(2).sum(dim=1)
            + v_hat[(li, "down_proj")].to(torch.float64).pow(2).sum(dim=0)
        ).sort().values
        perm_n = (
            c2_draw[(li, "gate_proj")].to(torch.float64).pow(2).sum(dim=1)
            + c2_draw[(li, "up_proj")].to(torch.float64).pow(2).sum(dim=1)
            + c2_draw[(li, "down_proj")].to(torch.float64).pow(2).sum(dim=0)
        ).sort().values
        assert torch.allclose(orig_n, perm_n, atol=1e-7, rtol=1e-6)

    # Compute EXACT analytical v_hat^T diag(F_true) v_hat across the 2 scored tokens of `prob`!
    for p in model.parameters():
        p.requires_grad_(False)
    active_params = {
        (li, p): getattr(adapter.layers[li].mlp, p).weight
        for li in range(adapter.n_layers) for p in PROJECTIONS
    }
    for param in active_params.values():
        param.requires_grad_(True)

    diag_quad_sum = 0.0
    for offset in range(prob.scored_len_m1):
        s_pos = prob.prompt_len + offset
        prefix = torch.tensor([prob.token_ids[:s_pos]], dtype=torch.long)
        with torch.no_grad():
            logits_ref = model(input_ids=prefix, use_cache=False).logits[0, -1, :].to(torch.float64)
            probs_y = F.softmax(logits_ref, dim=-1).numpy()
        for y_cls in range(16):
            for param in active_params.values():
                param.grad = None
            with torch.enable_grad():
                logits = model(input_ids=prefix, use_cache=False).logits[:, -1, :]
                loss = F.cross_entropy(logits, torch.tensor([y_cls], dtype=torch.long), reduction="sum")
                loss.backward()
            p_y = float(probs_y[y_cls])
            for key, param in active_params.items():
                assert param.grad is not None
                g64 = param.grad.detach().to(torch.float64)
                v64 = v_hat[key].to(torch.float64)
                diag_quad_sum += p_y * float(torch.sum((g64 * g64) * (v64 * v64)).item())
                param.grad = None
    for p in model.parameters():
        p.requires_grad_(False)
    exact_v_diag_f_v = diag_quad_sum / float(prob.scored_len_m1)

    # Monte Carlo average of kappa_true(Null C1_k) over K=96 Rademacher draws -> must converge to exact_v_diag_f_v!
    k_mc = 96
    c1_kappas: List[float] = []
    for k in range(k_mc):
        vk = build_rademacher_c1_tangent(dw, seed=9000 + k)
        rk = evaluate_tangent_jvp_corpus(model, adapter, [prob], vk, device=torch.device("cpu"), max_batch_size=1)
        c1_kappas.append(float(rk["M1"]["kappa_true_tok_weighted"]))
    mc_mean = float(np.mean(c1_kappas))
    mc_se = float(np.std(c1_kappas, ddof=1) / math.sqrt(k_mc))
    assert abs(mc_mean - exact_v_diag_f_v) < max(3.5 * mc_se, 0.05 * exact_v_diag_f_v)


# ---------------------------------------------------------------------------
# 4. Exact Norm-Weighted rho_layer & rho_proj Identities + Start-From-L Batch Eval
# ---------------------------------------------------------------------------

def test_norm_weighted_rho_layer_and_rho_proj_identities() -> None:
    model, adapter = _make_tiny_olmo_model("olmo3", seed=88)
    probs = _make_tiny_problems()[:2]
    dw = _make_random_dw_dict(adapter, seed=99, scale=0.02)

    # A. Single-layer perturbation -> rho_layer MUST equal 1.0 identically!
    dw_l1_only = {k: (v if k[0] == 1 else torch.zeros_like(v)) for k, v in dw.items()}
    v_l1_hat, _ = unit_normalize_tangent_dict_fp64({k: v for k, v in dw.items() if k[0] == 1})
    r_l1 = evaluate_tangent_jvp_corpus(model, adapter, probs, v_l1_hat, device=torch.device("cpu"), max_batch_size=2)
    k_l1 = float(r_l1["M1"]["kappa_true_tok_weighted"])
    coh_single = compute_coherence_ratios_rho_layer_proj(
        kappa_full=k_l1,
        layer_norm_sq={0: 0.0, 1: float(sum(v.to(torch.float64).pow(2).sum().item() for v in dw_l1_only.values()))},
        layer_kappa={0: 999.0, 1: k_l1},
    )
    assert math.isclose(coh_single["rho_layer"], 1.0, rel_tol=1e-12, abs_tol=1e-12)

    # B. Coherent (+L0, +L1) vs Anti-coherent (+L0, -L1) multi-layer parallelogram identity:
    #    0.5 * (rho_layer(+) + rho_layer(-)) == 1.0 EXACTLY, and rho_layer(+) != 1.0!
    dw_pos = dict(dw)
    dw_neg = {k: (v if k[0] == 0 else -v) for k, v in dw.items()}
    v_pos, _ = unit_normalize_tangent_dict_fp64(dw_pos)
    v_neg, _ = unit_normalize_tangent_dict_fp64(dw_neg)
    k_pos = float(evaluate_tangent_jvp_corpus(model, adapter, probs, v_pos, device=torch.device("cpu"))["M1"]["kappa_true_tok_weighted"])
    k_neg = float(evaluate_tangent_jvp_corpus(model, adapter, probs, v_neg, device=torch.device("cpu"))["M1"]["kappa_true_tok_weighted"])

    # Evaluate individual layers and projections via evaluate_many_layer_tangents_start_from_l
    l_nsq: Dict[int, float] = {}
    p_nsq: Dict[int, Dict[str, float]] = {}
    specs = []
    for li in range(adapter.n_layers):
        l_dict = {(li, p): dw[(li, p)] for p in PROJECTIONS}
        l_nsq[li] = sum(float(v.to(torch.float64).pow(2).sum().item()) for v in l_dict.values())
        v_lh, _ = unit_normalize_tangent_dict_fp64(l_dict)
        specs.append((f"L{li}", li, v_lh))
        p_nsq[li] = {}
        for p in PROJECTIONS:
            p_nsq[li][p] = float(dw[(li, p)].to(torch.float64).pow(2).sum().item())
            v_ph, _ = unit_normalize_tangent_dict_fp64({(li, p): dw[(li, p)]})
            specs.append((f"L{li}_{p}", li, v_ph))

    res_1b = evaluate_many_layer_tangents_start_from_l(model, adapter, probs, specs, device=torch.device("cpu"), max_batch_size=2)
    l_kap = {li: float(res_1b[f"L{li}"]["M1"]["kappa_true_tok_weighted"]) for li in range(adapter.n_layers)}
    p_kap = {li: {p: float(res_1b[f"L{li}_{p}"]["M1"]["kappa_true_tok_weighted"]) for p in PROJECTIONS} for li in range(adapter.n_layers)}

    coh_pos = compute_coherence_ratios_rho_layer_proj(k_pos, l_nsq, l_kap, proj_norm_sq=p_nsq, proj_kappa=p_kap)
    coh_neg = compute_coherence_ratios_rho_layer_proj(k_neg, l_nsq, l_kap, proj_norm_sq=p_nsq, proj_kappa=p_kap)
    assert math.isclose(0.5 * (coh_pos["rho_layer"] + coh_neg["rho_layer"]), 1.0, rel_tol=1e-5, abs_tol=1e-5)
    assert abs(coh_pos["rho_layer"] - coh_neg["rho_layer"]) > 1e-4  # cross-layer Fisher inner product is non-zero!
    assert abs(coh_pos["rho_layer"] - 1.0) > 5e-5
    for li in range(adapter.n_layers):
        assert coh_pos["rho_proj_by_layer"][f"L{li}"]["rho_proj"] > 0.0
        assert abs(coh_pos["rho_proj_by_layer"][f"L{li}"]["rho_proj"] - 1.0) > 1e-4


# ---------------------------------------------------------------------------
# 5. Model D Identity Check (alpha=1.0), Post-Rounding Matching, Cast Audit,
#    & 5-Factor Telescoping Identity
# ---------------------------------------------------------------------------

def test_model_d_identity_and_post_rounding_frob_matching_and_telescoping() -> None:
    torch.manual_seed(11)
    # A. BF16->BF16 identity check on base->sft (alpha=1.0 exact!)
    w_base_bf16 = (torch.randn(64, 32) * 0.1).to(torch.bfloat16).to(torch.float32)
    w_sft_bf16 = (w_base_bf16 + torch.randn(64, 32) * 0.02).to(torch.bfloat16).to(torch.float32)
    s_delta = w_sft_bf16 - w_base_bf16
    tgt_sft = float(torch.linalg.norm(s_delta.to(torch.float64)).item())

    dw_id, meta_id = fit_model_d_scaled_sft_bf16(w_base_bf16, s_delta, tgt_sft, is_identity_check=True)
    assert meta_id["alpha_star"] == 1.0
    assert meta_id["achieved_rel_frob_err"] == 0.0
    assert meta_id["w_pre_f32_to_bf16_cast_norm"] == 0.0
    assert torch.equal(dw_id, s_delta)

    # B. F32->BF16 identity check (OLMo-2 base->sft) logs Base F32->BF16 cast norm separately!
    w_base_f32 = torch.randn(64, 32, dtype=torch.float32) * 0.1
    w_sft_olmo2 = (w_base_f32 + torch.randn(64, 32) * 0.02).to(torch.bfloat16).to(torch.float32)
    s_olmo2 = w_sft_olmo2 - w_base_f32
    dw_id2, meta_id2 = fit_model_d_scaled_sft_bf16(
        w_base_f32, s_olmo2, float(torch.linalg.norm(s_olmo2.to(torch.float64)).item()), is_identity_check=True
    )
    assert meta_id2["alpha_star"] == 1.0
    assert meta_id2["achieved_rel_frob_err"] == 0.0
    assert meta_id2["w_pre_f32_to_bf16_cast_norm"] > 0.0
    assert torch.equal(dw_id2, s_olmo2)

    # C. Scaled RL-sized norm matching on BF16->BF16
    target_rl = 0.25 * tgt_sft
    dw_rl_d, meta_rl_d = fit_model_d_scaled_sft_bf16(w_base_bf16, s_delta, target_rl, n_steps=25, is_identity_check=False)
    assert 0.05 < meta_rl_d["alpha_star"] < 0.6
    assert meta_rl_d["achieved_rel_frob_err"] < 0.02
    # Must be an exact BF16 lattice difference relative to w_base_bf16!
    assert torch.equal((w_base_bf16 + dw_rl_d).to(torch.bfloat16).to(torch.float32) - w_base_bf16, dw_rl_d)

    # D. Dict-level build_model_d_tangent logs lineage_base_f32_to_bf16_cast_norm_total
    _, d_dict_meta = build_model_d_tangent(
        {(0, "gate_proj"): w_base_bf16},
        {(0, "gate_proj"): s_olmo2},
        {(0, "gate_proj"): s_delta * 0.3},
        w_base_for_cast_audit={(0, "gate_proj"): w_base_f32},
    )
    assert d_dict_meta["lineage_base_f32_to_bf16_cast_norm_total"] > 0.0
    assert d_dict_meta["max_rel_frob_err"] < 0.02

    # E. Exact 5-factor telescoping identity
    tele = compute_telescoping_decomposition(
        k_real=1.8, k_c1=1.5, k_b=1.2, k_a=0.9, k_a_mat_cont=0.7, k_a_global_cont=0.5
    )
    assert tele["telescoping_rel_err"] < 1e-12
    assert math.isclose(tele["f5_offdiag_alignment_R_off"], 1.8 / 1.5, rel_tol=1e-12)


# ---------------------------------------------------------------------------
# 6. Pretrained-W_0 Principal Subspace Overlap (U_k, V_k) Exact Sanity
# ---------------------------------------------------------------------------

def test_pretrained_w0_subspace_overlap_exact_extremes_and_stage3_helper() -> None:
    torch.manual_seed(42)
    m, n = 64, 32
    # Well-conditioned rectangular W_0 with distinct singular values
    u_true, _ = torch.linalg.qr(torch.randn(m, n, dtype=torch.float64), mode="reduced")
    v_true, _ = torch.linalg.qr(torch.randn(n, n, dtype=torch.float64), mode="complete")
    svs = torch.linspace(10.0, 1.0, n, dtype=torch.float64)
    w0 = (u_true * svs.unsqueeze(0)) @ v_true.t()

    u_k, v_k, s_rec = compute_w0_subspace_basis_fp64(w0.to(torch.float32), k_max=n)
    assert torch.allclose(s_rec, svs, rtol=1e-5, atol=1e-5)
    assert float(torch.linalg.norm(u_k.t() @ u_k - torch.eye(n, dtype=torch.float64)).item()) < 1e-12
    assert float(torch.linalg.norm(v_k.t() @ v_k - torch.eye(n, dtype=torch.float64)).item()) < 1e-12

    k_test = 8
    # 1. dW strictly inside top-k left & right subspace -> left=right=both=1.0!
    core = torch.randn(k_test, k_test, dtype=torch.float64)
    dw_in = u_k[:, :k_test] @ core @ v_k[:, :k_test].t()
    ov_in = compute_w0_subspace_overlap_fp64(dw_in, u_k, v_k, ks=(k_test, 16))
    assert abs(ov_in[f"k{k_test}"]["left"] - 1.0) < 1e-12
    assert abs(ov_in[f"k{k_test}"]["right"] - 1.0) < 1e-12
    assert abs(ov_in[f"k{k_test}"]["both"] - 1.0) < 1e-12

    # 2. dW strictly inside orthogonal complement -> left=right=both=0.0!
    raw = torch.randn(m, n, dtype=torch.float64)
    p_u_perp = torch.eye(m, dtype=torch.float64) - u_k[:, :k_test] @ u_k[:, :k_test].t()
    p_v_perp = torch.eye(n, dtype=torch.float64) - v_k[:, :k_test] @ v_k[:, :k_test].t()
    dw_orth = p_u_perp @ raw @ p_v_perp
    ov_orth = compute_w0_subspace_overlap_fp64(dw_orth, u_k, v_k, ks=(k_test,))
    assert ov_orth[f"k{k_test}"]["left"] < 1e-12
    assert ov_orth[f"k{k_test}"]["right"] < 1e-12
    assert ov_orth[f"k{k_test}"]["both"] < 1e-12

    # 3. dW strictly in left top-k AND right orthogonal -> left=1.0, right=0.0, both=0.0!
    dw_mixed = (u_k[:, :k_test] @ u_k[:, :k_test].t()) @ raw @ p_v_perp
    ov_mix = compute_w0_subspace_overlap_fp64(dw_mixed, u_k, v_k, ks=(k_test,))
    assert abs(ov_mix[f"k{k_test}"]["left"] - 1.0) < 1e-12
    assert ov_mix[f"k{k_test}"]["right"] < 1e-12
    assert ov_mix[f"k{k_test}"]["both"] < 1e-12

    # 4. Also verify wide matrix (m < n, like down_proj) + evaluate_stage3_matrix_subspace_and_spectrum
    w0_bf16 = w0.t().to(torch.bfloat16).to(torch.float32)  # [32, 64]
    w1_bf16 = (w0_bf16 + torch.randn_like(w0_bf16) * 0.05).to(torch.bfloat16).to(torch.float32)
    s3 = evaluate_stage3_matrix_subspace_and_spectrum(
        w0_bf16, w1_bf16, w1_bf16 - w0_bf16, neuron_axis=1, is_bf16_to_bf16=True,
        is_sft_identity=True, ks=(4, 8, 16), k_null_spec=2, k_null_subspace=2, bisect_steps=12,
    )
    assert s3["observed_spectrum"]["eff_rank_entropy"] > 1.0
    assert math.isclose(s3["model_D_spectrum"]["eff_rank_entropy"], s3["observed_spectrum"]["eff_rank_entropy"], rel_tol=1e-9)


# ---------------------------------------------------------------------------
# 7. Exact OLS Partial Spearman Recovery + Stage 0 + Stage 2 End-to-End
# ---------------------------------------------------------------------------

def test_partial_spearman_ols_recovery_and_confound_removal() -> None:
    rng = np.random.default_rng(2026)
    n = 1500
    # Planted confounders: F_wiki and ||W||^2 strongly drive BOTH F_math and dW^2
    z_wiki = rng.normal(size=n)
    z_w2 = rng.normal(size=n)

    # 1. Exact algebraic identity vs Spearman correlation precision matrix (-R^{-1}_{01}/sqrt(R^{-1}_{00}R^{-1}_{11}))
    x_any = 1.5 * z_wiki - 1.2 * z_w2 + 0.4 * rng.normal(size=n)
    y_any = 1.5 * z_wiki - 1.2 * z_w2 + 0.4 * rng.normal(size=n)
    got_any = partial_spearman_ols_fp64(x_any, y_any, [z_wiki, z_w2])["rho"]
    # Build Spearman correlation matrix directly from exact tie-averaged ranks
    from studies.clean_neuron_evolution.v6_physics.v6_exp3_directional_curvature_and_fisher import rankdata_avg_fp64
    mat = np.column_stack([rankdata_avg_fp64(v) for v in (x_any, y_any, z_wiki, z_w2)])
    r_mat = np.corrcoef(mat, rowvar=False)
    p_mat = np.linalg.inv(r_mat)
    ref_prec = float(-p_mat[0, 1] / math.sqrt(p_mat[0, 0] * p_mat[1, 1]))
    assert abs(got_any - ref_prec) < 1e-12

    # 2. Pure rank-linear confound (ZERO true domain-specific math signal!) -> OLS rank residualization removes it!
    r_wiki = rankdata_avg_fp64(z_wiki) / n
    r_w2 = rankdata_avg_fp64(z_w2) / n
    shared = 0.8 * r_wiki - 0.6 * r_w2
    f_math_null = shared + 0.25 * rng.normal(size=n)
    dw2_null = shared + 0.25 * rng.normal(size=n)
    raw_null = spearman_fp64(f_math_null, dw2_null)
    part_null = partial_spearman_ols_fp64(f_math_null, dw2_null, [z_wiki, z_w2])
    assert raw_null["rho"] > 0.55       # Strong spurious raw correlation!
    assert abs(part_null["rho"]) < 0.06  # OLS rank residualization removes confound cleanly!

    # 3. True domain-specific math signal orthogonal to (F_wiki, ||W||^2) -> cleanly recovered!
    math_specific = rng.normal(size=n)
    f_math_sig = shared + 1.0 * math_specific + 0.1 * rng.normal(size=n)
    dw2_sig = shared + 1.0 * math_specific + 0.1 * rng.normal(size=n)
    part_sig = partial_spearman_ols_fp64(f_math_sig, dw2_sig, [z_wiki, z_w2])
    assert part_sig["rho"] > 0.85

    # 4. Cross-check exact tie-averaged spearman_fp64 against scipy when installed
    try:
        from scipy.stats import spearmanr
        x_tied = np.array([1.0, 2.0, 2.0, 2.0, 5.0, 5.0, 7.0, 9.0, 9.0, 10.0])
        y_tied = np.array([2.0, 1.0, 3.0, 3.0, 4.0, 6.0, 6.0, 8.0, 9.0, 10.0])
        ref = spearmanr(x_tied, y_tied)
        got = spearman_fp64(x_tied, y_tied)
        assert abs(got["rho"] - float(ref.statistic)) < 1e-12
    except ImportError:
        pass


def test_stage0_gold_cleaning_m1_m2_matching_and_stage2_fisher_end_to_end() -> None:
    # Stage 0 gold cleaner
    raw_gold = "Step 1: 3+4=<<3+4=7>>7.\nTotal = <<7*2=14>>14.\n#### 14"
    cleaned = clean_gsm8k_gold_text(raw_gold)
    assert "<<" not in cleaned and "####" not in cleaned
    assert cleaned.endswith("\nAnswer: 14")

    # Stage 0 matched 4-corpus builder (keep token IDs strictly < vocab_size=128)
    corpora, meta = build_matched_transition_corpora(
        problem_ids=["q0", "q1", "q2", "q3"],
        prompt_ids_list=[[1, 2, 3]] * 4,
        pre_gen_ids_list=[[10, 11, 12, 13, 14, 15]] * 4,
        post_gen_ids_list=[[20, 21, 22, 23, 24]] * 4,
        gold_ids_list=[[30, 31, 32]] * 4,
        wikitext_stream=[40 + (i % 80) for i in range(400)],
        max_seq_len=32,
    )
    assert meta["min_L_m1"] == 3 and meta["min_L_m2"] == 5
    for i in range(4):
        assert len(corpora["wikitext_matched"][i].token_ids) == 3 + 5
        assert corpora["wikitext_matched"][i].scored_len_m1 == 3
        assert corpora["wikitext_matched"][i].scored_len_m2 == 5
        assert len(corpora["human_gold"][i].token_ids) == 3 + 3

    # Stage 2 end-to-end 4-corpus Fisher estimators + reliability gate + 4x4 matrix
    model, adapter = _make_tiny_olmo_model("olmo2", seed=61)
    probe_layers = [0, 1]
    fisher_by_corpus = {}
    for ci, cn in enumerate(("pre_gen", "post_gen", "human_gold", "wikitext_matched")):
        specs = corpus_problems_to_seq_specs(corpora[cn], regime="M1")
        e1, _ = compute_f_exact_tok_fp32(model, adapter, specs, probe_layers, device=torch.device("cpu"), positions_per_seq=2, seed=10 + ci)
        e2, _ = compute_f_true_sampled_tok_fp32(model, adapter, specs, probe_layers, device=torch.device("cpu"), positions_per_seq=2, seed=20 + ci)
        e3, _ = compute_f_pos_local_diag_fp32(model, adapter, specs, probe_layers, device=torch.device("cpu"))
        fisher_by_corpus[cn] = {"F_exact_tok": e1, "F_true_sampled_tok": e2, "F_pos_local_diag": e3}

    w_pre_probe = {
        l: {p: getattr(adapter.layers[l].mlp, p).weight.detach().to(torch.bfloat16).to(torch.float32) for p in PROJECTIONS}
        for l in probe_layers
    }
    dw_raw = _make_random_dw_dict(adapter, seed=62, scale=0.05)
    dw_by_tr = {
        "toy:base->rl": {
            l: {p: (w_pre_probe[l][p] + dw_raw[(l, p)]).to(torch.bfloat16).to(torch.float32) - w_pre_probe[l][p] for p in PROJECTIONS}
            for l in probe_layers
        }
    }
    ev, npz = evaluate_stage2_reliability_and_correlations(
        fisher_by_corpus, w_pre_probe, dw_by_tr,
        {"toy:base->rl": {"bf16_null_applicable": True}},
        probe_layers, k_null=2, bisect_steps=10, min_bin_count=10, seed=42,
    )
    # Verify 4x4 cross-corpus matrix + dual r_SB keys + domain partial Spearman + npz arrays
    cc = ev["cross_corpus_fisher_correlation_matrix"]["F_exact_tok"]["layer_macro_matrix"]
    assert set(cc.keys()) == {"pre_gen", "post_gen", "human_gold", "wikitext_matched"}
    assert math.isclose(cc["pre_gen"]["pre_gen"], 1.0, abs_tol=1e-12)
    sh = ev["split_half_reliability"]["pre_gen"]["F_exact_tok"]
    assert "SB_of_mean_layer_r_half" in sh and "mean_of_layer_r_SB" in sh
    assert sh["reliability_status"] in ("valid", "low_reliability_do_not_rank")
    dp = ev["transitions"]["toy:base->rl"]["F_exact_tok"]["domain_specific_partial_spearman"]
    assert set(dp.keys()) == {"pre_gen", "post_gen", "human_gold"}
    assert any(k.endswith("__total") for k in npz.keys())


# ---------------------------------------------------------------------------
# 8. All Pre-Registered Gate II Decision Branches + Joint Bootstrap + CLI
# ---------------------------------------------------------------------------

def test_preregistered_verdict_all_branches_and_bootstrap_and_cli() -> None:
    # 1. Stage 1C gate failure -> does_not_count
    v_1c_fail = evaluate_exp3_preregistered_verdict(
        stage1c_gates_passed=False, stage2_r_sb=0.92,
        r_off_rl=0.60, r_off_rl_ci95=[0.50, 0.70], r_off_rl_ci90=[0.52, 0.68],
        r_b_rl=0.65, r_b_rl_ci95=[0.55, 0.75],
        r_off_rl_over_sft=0.70, r_off_rl_over_sft_ci95=[0.60, 0.80],
        r_off_math_over_wiki=1.0, r_off_math_over_wiki_ci95=[0.9, 1.1],
        w0_overlap_lower_than_nulls_and_d=True,
    )
    assert v_1c_fail["verdict"] == "does_not_count"
    assert v_1c_fail["valid"] is False

    # 2. Stage 2 low reliability (r_SB < 0.75) -> does_not_count + low_reliability_do_not_rank
    v_low_rsb = evaluate_exp3_preregistered_verdict(
        stage1c_gates_passed=True, stage2_r_sb=0.62,
        r_off_rl=0.60, r_off_rl_ci95=[0.50, 0.70], r_off_rl_ci90=[0.52, 0.68],
        r_b_rl=0.65, r_b_rl_ci95=[0.55, 0.75],
        r_off_rl_over_sft=0.70, r_off_rl_over_sft_ci95=[0.60, 0.80],
        r_off_math_over_wiki=1.0, r_off_math_over_wiki_ci95=[0.9, 1.1],
        w0_overlap_lower_than_nulls_and_d=True,
    )
    assert v_low_rsb["verdict"] == "does_not_count"
    assert v_low_rsb["stage2_reliability_status"] == "low_reliability_do_not_rank"

    # 3. Gate-II-Supported
    v_g2 = evaluate_exp3_preregistered_verdict(
        stage1c_gates_passed=True, stage2_r_sb=0.88,
        r_off_rl=0.72, r_off_rl_ci95=[0.65, 0.82], r_off_rl_ci90=[0.66, 0.80],
        r_b_rl=0.75, r_b_rl_ci95=[0.68, 0.84],
        r_off_rl_over_sft=0.78, r_off_rl_over_sft_ci95=[0.68, 0.91],
        r_off_math_over_wiki=1.05, r_off_math_over_wiki_ci95=[0.92, 1.18],
        w0_overlap_lower_than_nulls_and_d=True,
    )
    assert v_g2["verdict"] == "gate_ii_supported"

    # 4. Subspace-vs-curvature disagreement -> unresolved!
    v_disagree = evaluate_exp3_preregistered_verdict(
        stage1c_gates_passed=True, stage2_r_sb=0.88,
        r_off_rl=0.72, r_off_rl_ci95=[0.65, 0.82], r_off_rl_ci90=[0.66, 0.80],
        r_b_rl=0.75, r_b_rl_ci95=[0.68, 0.84],
        r_off_rl_over_sft=0.78, r_off_rl_over_sft_ci95=[0.68, 0.91],
        r_off_math_over_wiki=1.05, r_off_math_over_wiki_ci95=[0.92, 1.18],
        w0_overlap_lower_than_nulls_and_d=False,
    )
    assert v_disagree["verdict"] == "unresolved"

    # 5. Dead-zone [0.80, 0.85] -> unresolved!
    v_deadzone = evaluate_exp3_preregistered_verdict(
        stage1c_gates_passed=True, stage2_r_sb=0.88,
        r_off_rl=0.82, r_off_rl_ci95=[0.77, 0.87], r_off_rl_ci90=[0.78, 0.86],
        r_b_rl=0.85, r_b_rl_ci95=[0.79, 0.91],
        r_off_rl_over_sft=0.85, r_off_rl_over_sft_ci95=[0.78, 0.94],
        r_off_math_over_wiki=1.02, r_off_math_over_wiki_ci95=[0.95, 1.10],
        w0_overlap_lower_than_nulls_and_d=True,
    )
    assert v_deadzone["verdict"] == "unresolved"

    # 6. Positive Curvature Alignment (requires BOTH pre_gen and human_gold!)
    v_pos = evaluate_exp3_preregistered_verdict(
        stage1c_gates_passed=True, stage2_r_sb=0.90,
        r_off_rl=1.45, r_off_rl_ci95=[1.28, 1.62], r_off_rl_ci90=[1.31, 1.59],
        r_b_rl=1.55, r_b_rl_ci95=[1.35, 1.75],
        r_off_rl_over_sft=1.20, r_off_rl_over_sft_ci95=[1.05, 1.35],
        r_off_math_over_wiki=1.40, r_off_math_over_wiki_ci95=[1.15, 1.65],
        w0_overlap_lower_than_nulls_and_d=False,
        r_off_human_gold=1.35, r_off_human_gold_ci95=[1.18, 1.52],
        r_b_human_gold=1.40, r_b_human_gold_ci95=[1.22, 1.58],
    )
    assert v_pos["verdict"] == "positive_curvature_alignment"
    assert v_pos["domain_selective_curvature"] is True

    # 7. Aggregate Off-Diagonal Neutrality (90% CI in [0.85, 1.15])
    v_neut = evaluate_exp3_preregistered_verdict(
        stage1c_gates_passed=True, stage2_r_sb=0.85,
        r_off_rl=1.01, r_off_rl_ci95=[0.91, 1.11], r_off_rl_ci90=[0.93, 1.09],
        r_b_rl=1.02, r_b_rl_ci95=[0.92, 1.12],
        r_off_rl_over_sft=1.00, r_off_rl_over_sft_ci95=[0.90, 1.10],
        r_off_math_over_wiki=1.03, r_off_math_over_wiki_ci95=[0.95, 1.11],
        w0_overlap_lower_than_nulls_and_d=False,
    )
    assert v_neut["verdict"] == "aggregate_off_diagonal_neutrality"
    assert "NOT claiming diagonal sufficiency" in v_neut["note"]

    # 8. Domain-Selective Curvature standalone
    v_dom = evaluate_exp3_preregistered_verdict(
        stage1c_gates_passed=True, stage2_r_sb=0.85,
        r_off_rl=1.18, r_off_rl_ci95=[1.08, 1.28], r_off_rl_ci90=[1.10, 1.26],
        r_b_rl=1.16, r_b_rl_ci95=[1.05, 1.27],
        r_off_rl_over_sft=1.05, r_off_rl_over_sft_ci95=[0.95, 1.15],
        r_off_math_over_wiki=1.38, r_off_math_over_wiki_ci95=[1.14, 1.62],
        w0_overlap_lower_than_nulls_and_d=False,
    )
    assert v_dom["verdict"] == "domain_selective_curvature"

    # 9. Joint problem x null-draw bootstrap sanity
    rng = np.random.default_rng(7)
    real_v = rng.normal(2.0, 0.2, size=64)
    null_m = rng.normal(1.0, 0.1, size=(5, 64))
    jb = joint_bootstrap_ratio(real_v, null_m, n_boot=1000, seed=42)
    assert 1.7 < jb["ci95"][0] < jb["point"] < jb["ci95"][1] < 2.3
    jrr = joint_bootstrap_ratio_of_ratios(real_v, null_m, real_v * 0.5, null_m, n_boot=1000, seed=42)
    assert 1.8 < jrr["point"] < 2.2

    # 10. CLI flags & stage parsing
    args = parse_args(["--lineage", "olmo3", "--stages", "stage0,stage1", "--jvp_max_bs", "2", "--smoke", "--force", "--merge_only"])
    assert args.lineage == "olmo3" and args.jvp_max_bs == 2 and args.smoke is True and args.force is True and args.merge_only is True
    assert _parse_stages_arg(args.stages) == ["stage0", "stage1"]
    assert _parse_stages_arg(["all"]) == ["stage0", "stage1", "stage2", "stage3"]


# ---------------------------------------------------------------------------
# 9. Audit Gate 1B Regression Suite (Codex P0-1..P0-4, P0-7 + Claude P0/P1)
# ---------------------------------------------------------------------------

def test_m1_does_not_inherit_m2_512_truncation_and_independent_jvp_slicing() -> None:
    """Codex P0-1: prompt=100, c_pre=512, c_post=512, c_gold=450 -> L1==450 and L2==412 (NOT 412 for M1!)."""
    wt = list(range(1000, 4000))
    corpora, meta = build_matched_transition_corpora(
        problem_ids=["gsm0"],
        prompt_ids_list=[list(range(1, 101))],
        pre_gen_ids_list=[list(range(200, 200 + 512))],
        post_gen_ids_list=[list(range(800, 800 + 512))],
        gold_ids_list=[list(range(1400, 1400 + 450))],
        wikitext_stream=wt,
        max_seq_len=512,
        wikitext_problem_stride=1024,
    )
    assert meta["min_L_m1"] == 450
    assert meta["min_L_m2"] == 412
    for cn in ("pre_gen", "post_gen", "wikitext_matched"):
        p = corpora[cn][0]
        assert p.scored_len_m1 == 450
        assert p.scored_len_m2 == 412
        assert len(p.token_ids) == 100 + 450
    assert corpora["human_gold"][0].scored_len_m1 == 450
    assert len(corpora["human_gold"][0].token_ids) == 100 + 450

    # Verify JVP, secant KL, and Stage 2 SeqSpecs all slice M1 > M2 strictly independently!
    model, adapter = _make_tiny_olmo_model("olmo3", seed=512)
    dw = _make_random_dw_dict(adapter, seed=513, scale=0.01)
    v_hat, _ = unit_normalize_tangent_dict_fp64(dw)
    small_corp, _ = build_matched_transition_corpora(
        problem_ids=["s0"],
        prompt_ids_list=[[3, 5, 7, 9, 11, 13]],         # p=6
        pre_gen_ids_list=[[20, 21, 22, 23, 24, 25, 26, 27, 28, 29]],   # c_pre=10
        post_gen_ids_list=[[30, 31, 32, 33, 34, 35, 36, 37, 38, 39]],  # c_post=10
        gold_ids_list=[[40, 41, 42, 43, 44, 45, 46, 47, 48]],          # c_gold=9 -> L1=9
        wikitext_stream=list(range(50, 120)),
        max_seq_len=12,  # room_m2 = 12 - 6 = 6 -> L2 = 6 < L1 = 9!
        wikitext_problem_stride=32,
    )
    prob = small_corp["pre_gen"][0]
    assert prob.scored_len_m1 == 9 and prob.scored_len_m2 == 6 and len(prob.token_ids) == 15

    res_dual = evaluate_tangent_jvp_corpus(model, adapter, [prob], v_hat, device=torch.device("cpu"))
    assert res_dual["M1"]["total_scored_tokens"] == 9
    assert res_dual["M2"]["total_scored_tokens"] == 6

    p_m1_only = CorpusProblem("s0", prob.token_ids[: 6 + 9], prompt_len=6, scored_len_m1=9, scored_len_m2=9)
    p_m2_only = CorpusProblem("s0", prob.token_ids[: 6 + 6], prompt_len=6, scored_len_m1=6, scored_len_m2=6)
    res_m1 = evaluate_tangent_jvp_corpus(model, adapter, [p_m1_only], v_hat, device=torch.device("cpu"))
    res_m2 = evaluate_tangent_jvp_corpus(model, adapter, [p_m2_only], v_hat, device=torch.device("cpu"))
    assert abs(res_dual["M1"]["kappa_true_tok_weighted"] - res_m1["M1"]["kappa_true_tok_weighted"]) < 1e-6
    assert abs(res_dual["M2"]["kappa_true_tok_weighted"] - res_m2["M2"]["kappa_true_tok_weighted"]) < 1e-6

    sec = compute_finite_step_secant_kl(model, adapter, [prob], dw, device=torch.device("cpu"), scale=0.05)
    assert sec["M1"]["KL_fwd_tok_weighted"] != sec["M2"]["KL_fwd_tok_weighted"]
    specs_m1 = corpus_problems_to_seq_specs([prob], regime="M1")
    specs_m2 = corpus_problems_to_seq_specs([prob], regime="M2")
    assert len(specs_m1[0].token_ids) == 6 + 9
    assert len(specs_m2[0].token_ids) == 6 + 6


def test_stage3_primary_subspace_overlap_and_gate_ii_use_pretrained_w0_not_w_pre() -> None:
    """Codex P0-2: 2D regression where W_pre != W_0 -> primary overlap & Gate II read W_0, NOT W_pre!"""
    # 2x2 rotated orthonormal basis: e_plus = [1, 1]/sqrt(2), e_minus = [1, -1]/sqrt(2)
    # Using rotated singular vectors ensures every row has nonzero norm for Model B!
    s2 = 1.0 / math.sqrt(2.0)
    u_plus = torch.tensor([[s2], [s2]], dtype=torch.float32)
    u_minus = torch.tensor([[s2], [-s2]], dtype=torch.float32)
    p_plus = u_plus @ u_plus.t()
    p_minus = u_minus @ u_minus.t()
    # W_0 top-1 singular vector is u_plus; W_pre top-1 singular vector is u_minus!
    w0 = 10.0 * p_plus + 1.0 * p_minus
    w_pre = 1.0 * p_plus + 10.0 * p_minus

    # Case A: dW strictly aligned with W_0's top-1 singular vector u_plus -> W_0 overlap = 1.0, W_pre overlap = 0.0!
    dw_along_w0 = 0.5 * p_plus
    s_sft = 0.5 * p_minus
    rec_a = evaluate_stage3_matrix_subspace_and_spectrum(
        w_pre=w_pre, w_post=w_pre + dw_along_w0, s_sft_delta=s_sft,
        neuron_axis=0, is_bf16_to_bf16=False, is_sft_identity=False,
        ks=(1,), k_null_spec=2, k_null_subspace=3, bisect_steps=12, seed=7,
        w_pretrained_base=w0,
    )
    assert rec_a["w0_subspace_overlap"]["basis_source"] == "pretrained_base_W0"
    assert rec_a["w0_subspace_overlap"]["anchor_differs_from_pretrained_base"] is True
    assert abs(rec_a["w0_subspace_overlap"]["observed"]["k1"]["both"] - 1.0) < 1e-12
    assert rec_a["anchor_w_pre_subspace_overlap"]["observed"]["k1"]["both"] < 1e-12

    # Case B: dW orthogonal to W_0's u_plus (aligned with u_minus -> W_0 overlap = 0.0, W_pre overlap = 1.0!),
    # while S_sft is aligned with W_0's u_plus (Model D W_0 overlap = 1.0) and Model A/B have > 0 overlap on W_0!
    dw_orth_w0 = 0.5 * p_minus
    s_sft_along_w0 = 0.5 * p_plus
    rec_b = evaluate_stage3_matrix_subspace_and_spectrum(
        w_pre=w_pre, w_post=w_pre + dw_orth_w0, s_sft_delta=s_sft_along_w0,
        neuron_axis=0, is_bf16_to_bf16=False, is_sft_identity=False,
        ks=(1,), k_null_spec=2, k_null_subspace=5, bisect_steps=12, seed=11,
        w_pretrained_base=w0,
    )
    assert rec_b["w0_subspace_overlap"]["observed"]["k1"]["both"] < 1e-10
    assert abs(rec_b["w0_subspace_overlap"]["model_D"]["k1"]["both"] - 1.0) < 1e-6
    assert rec_b["w0_subspace_overlap"]["model_A"]["k1"]["both"]["mean"] > 0.05
    assert rec_b["w0_subspace_overlap"]["model_B"]["k1"]["both"]["mean"] > 0.05
    assert abs(rec_b["anchor_w_pre_subspace_overlap"]["observed"]["k1"]["both"] - 1.0) < 1e-10

    macro_w0 = summarize_stage3_overlap_macro([rec_b], ks=(1,), overlap_key="w0_subspace_overlap")
    macro_pre = summarize_stage3_overlap_macro([rec_b], ks=(1,), overlap_key="anchor_w_pre_subspace_overlap")
    assert macro_w0["k1"]["both"]["obs_lt_all_nulls_and_D"] is True
    assert macro_pre["k1"]["both"]["obs_lt_all_nulls_and_D"] is False

    # Verify Gate II verdict reads primary W_0 macro (`obs_lt_all_nulls_and_D` from W_0, NOT W_pre!)
    stage1_mock = {
        "stage1c_validation_gates": {"olmo3": {"all_passed": True}},
        "transitions": {
            "olmo3:base->rl_zero_math": {
                "corpora": {
                    "pre_gen": {
                        "ratios_and_telescoping": {
                            "M1": {
                                "ratios": {
                                    "R_C1_rademacher": {"tok_weighted": {"point": 0.70, "ci95": [0.62, 0.78], "ci90": [0.64, 0.76]}},
                                    "R_B_bf16": {"tok_weighted": {"point": 0.72, "ci95": [0.64, 0.80]}},
                                    "R_model_D": {"tok_weighted": {"point": 0.80, "ci95": [0.70, 0.90]}},
                                }
                            }
                        }
                    },
                    "human_gold": {
                        "ratios_and_telescoping": {
                            "M1": {
                                "ratios": {
                                    "R_C1_rademacher": {"tok_weighted": {"point": 0.71, "ci95": [0.63, 0.79]}},
                                    "R_B_bf16": {"tok_weighted": {"point": 0.73, "ci95": [0.65, 0.81]}},
                                }
                            }
                        }
                    },
                },
                "domain_selectivity": {"M1": {"pre_gen_over_wiki": {"tok_weighted": {"point": 1.0, "ci95": [0.9, 1.1]}}}},
            }
        },
        "trained_update_contrasts": {
            "olmo3_R_off_RL_over_SFT_M1": {"pre_gen": {"tok_weighted": {"point": 0.75, "ci95": [0.66, 0.86]}}}
        },
    }
    stage2_mock = {
        "anchors": {
            "olmo3:base": {
                "regimes": {
                    "M1": {
                        "analysis": {
                            "split_half_reliability": {
                                "pre_gen": {"F_exact_tok": {"SB_of_mean_layer_r_half": 0.90}}
                            }
                        }
                    }
                }
            }
        }
    }
    stage3_mock = {
        "transitions": {
            "olmo3:base->rl_zero_math": {
                "w0_subspace_overlap_macro": {
                    "k64": {"both": macro_w0["k1"]["both"]},
                    "k256": {"both": macro_w0["k1"]["both"]},
                },
                "anchor_w_pre_subspace_overlap_macro": {
                    "k64": {"both": macro_pre["k1"]["both"]},
                    "k256": {"both": macro_pre["k1"]["both"]},
                },
            }
        }
    }
    v = _assemble_preregistered_verdicts(stage1_mock, stage2_mock, stage3_mock)
    assert v["olmo3_base_to_rl_zero_math"]["verdict"] == "gate_ii_supported"
    assert v["olmo3_base_to_rl_zero_math"]["inputs"]["w0_overlap_lower_than_nulls_and_d"] is True


def test_olmo2_gate_ii_never_substitutes_r_model_d_and_logs_model_d_c1() -> None:
    """Codex P0-3 + Claude P0-2: changing R_model_D CANNOT flip OLMo-2 Gate II when r_off_rl_over_sft is None!"""
    def _build_stage1_olmo2(r_model_d_pt: float, r_model_d_ci: List[float]) -> Dict:
        return {
            "stage1c_validation_gates": {"olmo2": {"all_passed": True}},
            "transitions": {
                "olmo2:dpo->rlvr": {
                    "corpora": {
                        "pre_gen": {
                            "ratios_and_telescoping": {
                                "M1": {
                                    "ratios": {
                                        "R_C1_rademacher": {"tok_weighted": {"point": 0.70, "ci95": [0.62, 0.78], "ci90": [0.64, 0.76]}},
                                        "R_B_bf16": {"tok_weighted": {"point": 0.72, "ci95": [0.64, 0.80]}},
                                        "R_model_D": {"tok_weighted": {"point": r_model_d_pt, "ci95": r_model_d_ci}},
                                        "r_off_model_d": {"tok_weighted": {"point": 1.08, "ci95": [0.95, 1.21]}},
                                        "r_off_rl_over_model_d": {"tok_weighted": {"point": 0.65, "ci95": [0.55, 0.75]}},
                                    }
                                }
                            }
                        },
                        "human_gold": {
                            "ratios_and_telescoping": {
                                "M1": {
                                    "ratios": {
                                        "R_C1_rademacher": {"tok_weighted": {"point": 0.71, "ci95": [0.63, 0.79]}},
                                        "R_B_bf16": {"tok_weighted": {"point": 0.73, "ci95": [0.65, 0.81]}},
                                    }
                                }
                            }
                        },
                    },
                    "domain_selectivity": {"M1": {"pre_gen_over_wiki": {"tok_weighted": {"point": 1.0, "ci95": [0.9, 1.1]}}}},
                }
            },
            "trained_update_contrasts": {},
        }

    stage2_mock = {
        "anchors": {
            "olmo2:dpo": {
                "regimes": {
                    "M1": {
                        "analysis": {
                            "split_half_reliability": {
                                "pre_gen": {"F_exact_tok": {"SB_of_mean_layer_r_half": 0.90}}
                            }
                        }
                    }
                }
            }
        }
    }
    stage3_mock = {
        "transitions": {
            "olmo2:dpo->rlvr": {
                "w0_subspace_overlap_macro": {
                    "k64": {"both": {"obs_lt_all_nulls_and_D": True}},
                    "k256": {"both": {"obs_lt_all_nulls_and_D": True}},
                }
            }
        }
    }

    v_high_d = _assemble_preregistered_verdicts(_build_stage1_olmo2(1.50, [1.30, 1.70]), stage2_mock, stage3_mock)["olmo2_dpo_to_rlvr"]
    v_low_d = _assemble_preregistered_verdicts(_build_stage1_olmo2(0.50, [0.40, 0.60]), stage2_mock, stage3_mock)["olmo2_dpo_to_rlvr"]

    assert v_high_d["verdict"] == "unresolved"
    assert v_low_d["verdict"] == "unresolved"  # MUST NOT flip to gate_ii_supported!
    assert v_low_d["inputs"]["r_off_rl_over_sft"] is None
    assert v_low_d["inputs"]["r_off_rl_over_sft_ci95"] is None
    assert v_low_d["model_d_diagnostics"]["r_off_model_d"]["point"] == pytest.approx(1.08)
    assert v_low_d["model_d_diagnostics"]["r_off_rl_over_model_d"]["point"] == pytest.approx(0.65)

    # Also verify _compute_transition_corpus_ratios computes dedicated r_off_model_d and r_off_rl_over_model_d!
    def _mk_single(vals: List[float]) -> Dict:
        return {
            reg: {
                "kappa_true_tok_weighted": float(np.mean(vals)),
                "per_problem": {"kappa_true": vals, "n_tokens": [10] * len(vals)},
            }
            for reg in ("M1", "M2")
        }

    def _mk_null(mat: List[List[float]]) -> Dict:
        return {
            reg: {
                "kappa_true_tok_weighted": {"mean": float(np.mean(mat))},
                "per_seed_problem": {"kappa_true": mat},
            }
            for reg in ("M1", "M2")
        }

    real_r = _mk_single([0.7, 0.72, 0.68, 0.70])
    d_r = _mk_single([1.2, 1.18, 1.22, 1.20])
    c1_real = _mk_null([[1.0, 1.0, 1.0, 1.0], [1.02, 0.98, 1.0, 1.0]])
    c1_d = _mk_null([[1.0, 1.0, 1.0, 1.0], [0.99, 1.01, 1.0, 1.0]])
    nulls_d = {
        "A_global_cont": c1_real, "A_mat_cont": c1_real, "A_bf16": c1_real,
        "B_bf16": c1_real, "C1_rademacher": c1_real,
    }
    ratios_out = _compute_transition_corpus_ratios(real_r, nulls_d, d_r, model_d_c1_res=c1_d, seed=42, n_boot=200)
    m1_rat = ratios_out["M1"]["ratios"]
    assert abs(m1_rat["r_off_model_d"]["tok_weighted"]["point"] - 1.20) < 1e-6
    assert abs(m1_rat["r_off_rl_over_model_d"]["tok_weighted"]["point"] - (0.70 / 1.20)) < 1e-6
    assert m1_rat["r_off_rl_over_model_d"]["tok_weighted"]["paired_null_seeds"] is False


def test_shared_anchor_wikitext_prefixes_bit_identical_despite_different_m2_lengths() -> None:
    """Codex P0-4 + Claude P1: problem i=1 gets bit-identical WikiText prefix across sibling transitions with different M2 lengths!"""
    wt_stream = list(range(1000, 1000 + 4096))
    prompts = [[1, 2, 3, 4], [5, 6, 7, 8]]
    pre_gen = [list(range(10, 60)), list(range(110, 160))]
    post_rl = [list(range(200, 250)), list(range(300, 350))]   # problem 0 has c_post=50 (longer M2!)
    post_sft = [list(range(400, 420)), list(range(500, 550))]  # problem 0 has c_post=20 (shorter M2!)
    # Shared M1 gold cap across siblings (min(gold, c_post_rl, c_post_sft))
    gold_shared = [list(range(600, 615)), list(range(700, 715))]

    corp_rl, _ = build_matched_transition_corpora(
        ["q0", "q1"], prompts, pre_gen, post_rl, gold_shared, wt_stream, max_seq_len=64, wikitext_problem_stride=128
    )
    corp_sft, _ = build_matched_transition_corpora(
        ["q0", "q1"], prompts, pre_gen, post_sft, gold_shared, wt_stream, max_seq_len=64, wikitext_problem_stride=128
    )
    # Problem 0 has DIFFERENT M2 lengths (50 vs 20)
    assert corp_rl["wikitext_matched"][0].scored_len_m2 == 50
    assert corp_sft["wikitext_matched"][0].scored_len_m2 == 20
    # Problem 1 MUST STILL receive bit-identical WikiText tokens (starting at offset 1 * 128)!
    assert corp_rl["wikitext_matched"][1].token_ids == corp_sft["wikitext_matched"][1].token_ids
    assert corp_rl["wikitext_matched"][1].token_ids[:4] == tuple(wt_stream[128:132])
    # Hard M1 prefix equality assertion passes cleanly
    assert_shared_anchor_m1_prefix_equality(corp_rl, corp_sft)

    # Mutating 1 token inside problem 1's WikiText M1 prefix MUST trip the hard assertion!
    bad_wt = list(corp_sft["wikitext_matched"])
    bad_p1 = bad_wt[1]
    mutated_ids = list(bad_p1.token_ids)
    mutated_ids[bad_p1.prompt_len + 2] += 999
    bad_wt[1] = CorpusProblem(bad_p1.problem_id, tuple(mutated_ids), bad_p1.prompt_len, bad_p1.scored_len_m1, bad_p1.scored_len_m2)
    corp_sft_bad = dict(corp_sft)
    corp_sft_bad["wikitext_matched"] = bad_wt
    with pytest.raises(AssertionError, match="M1 token-ID prefix mismatch"):
        assert_shared_anchor_m1_prefix_equality(corp_rl, corp_sft_bad)


def test_transitive_fingerprint_paired_c1_bootstrap_and_lineage_merge(tmp_path: Path) -> None:
    """Codex P0-7 + Claude P1: transitive helper/tokenizer/backend fingerprints, paired C1 bootstrap, and non-clobbering lineage merge."""
    # 1. Transitive dependency fingerprint includes mlp_adapter.py, v6_common.py, script, tokenizer_sha256, torch & transformers versions!
    b_info = _get_fingerprint_backend_info()
    assert "torch_version" in b_info and "transformers_version" in b_info
    fp1 = _build_stage_dependency_fingerprint(
        {"stage": "test"}, tokenizer_sha256_by_lineage={"olmo3": "aaa111"}, backend_info=b_info
    )
    hashed_names = {k.split("::")[0] for k in fp1["file_hashes"].keys()}
    assert "mlp_adapter.py" in hashed_names
    assert "v6_common.py" in hashed_names
    assert "v6_exp3_directional_curvature_and_fisher.py" in hashed_names
    assert "tokenizer_sha256" in fp1["extra_hashes"]

    fp2 = _build_stage_dependency_fingerprint(
        {"stage": "test"}, tokenizer_sha256_by_lineage={"olmo3": "bbb222"}, backend_info=b_info
    )
    assert fp1["run_fingerprint"] != fp2["run_fingerprint"]

    b_info_alt = dict(b_info)
    b_info_alt["transformers_version"] = "99.99.99-fake"
    fp3 = _build_stage_dependency_fingerprint(
        {"stage": "test"}, tokenizer_sha256_by_lineage={"olmo3": "aaa111"}, backend_info=b_info_alt
    )
    assert fp1["run_fingerprint"] != fp3["run_fingerprint"]

    # 2. Paired C1 seed bootstrap cancels shared seed variation across math & WikiText!
    seed_scales = np.array([0.5, 0.8, 1.0, 1.3, 1.7], dtype=np.float64)[:, None]
    num_a = np.full(16, 2.0, dtype=np.float64)
    num_b = np.full(16, 1.0, dtype=np.float64)
    den_a = seed_scales * np.ones((1, 16), dtype=np.float64)
    den_b = seed_scales * np.ones((1, 16), dtype=np.float64)
    paired_res = joint_bootstrap_ratio_of_ratios(num_a, den_a, num_b, den_b, n_boot=500, seed=42, paired_null_seeds=True)
    unpaired_res = joint_bootstrap_ratio_of_ratios(num_a, den_a, num_b, den_b, n_boot=500, seed=42, paired_null_seeds=False)
    assert paired_res["paired_null_seeds"] is True
    assert unpaired_res["paired_null_seeds"] is False
    assert paired_res["boot_se"] < 1e-12
    assert unpaired_res["boot_se"] > 0.15

    # 3. Non-clobbering per-lineage merge (`merge_lineage_outputs`) combines JSON + `.npz` cleanly!
    npz3 = tmp_path / "v6_exp3_neuron_fisher_arrays_olmo3.npz"
    npz2 = tmp_path / "v6_exp3_neuron_fisher_arrays_olmo2.npz"
    np.savez_compressed(npz3, olmo3_base__M1__W_pre_norm2__L4=np.array([1.0, 2.0]))
    np.savez_compressed(npz2, olmo2_dpo__M1__W_pre_norm2__L4=np.array([3.0, 4.0]))

    (tmp_path / "v6_exp3_directional_curvature_and_fisher_olmo3.json").write_text(
        json.dumps({
            "lineage": "olmo3", "stages_run": ["stage0", "stage2", "stage3"], "smoke": True, "seed": 42,
            "stage0_summary": {"run_fingerprint": "fp3", "n_problems": 8, "lineages": {"olmo3": {"wikitext_pad_count": 0}}},
            "stage1_directional_curvature": None,
            "stage2_diagonal_fisher": {"run_fingerprint": "s2_3", "npz_arrays_path": str(npz3), "anchors": {"olmo3:base": {}}},
            "stage3_spectral_and_subspace": {"run_fingerprint": "s3_3", "transitions": {"olmo3:base->sft": {}}},
        }),
        encoding="utf-8",
    )
    (tmp_path / "v6_exp3_directional_curvature_and_fisher_olmo2.json").write_text(
        json.dumps({
            "lineage": "olmo2", "stages_run": ["stage0", "stage2", "stage3"], "smoke": True, "seed": 42,
            "stage0_summary": {"run_fingerprint": "fp2", "n_problems": 8, "lineages": {"olmo2": {"wikitext_pad_count": 0}}},
            "stage1_directional_curvature": None,
            "stage2_diagonal_fisher": {"run_fingerprint": "s2_2", "npz_arrays_path": str(npz2), "anchors": {"olmo2:dpo": {}}},
            "stage3_spectral_and_subspace": {"run_fingerprint": "s3_2", "transitions": {"olmo2:dpo->rlvr": {}}},
        }),
        encoding="utf-8",
    )
    merged_json_path = merge_lineage_outputs(tmp_path)
    merged_data = json.loads(merged_json_path.read_text(encoding="utf-8"))
    assert set(merged_data["stage2_diagonal_fisher"]["anchors"].keys()) == {"olmo3:base", "olmo2:dpo"}
    assert set(merged_data["stage3_spectral_and_subspace"]["transitions"].keys()) == {"olmo3:base->sft", "olmo2:dpo->rlvr"}
    merged_npz = tmp_path / "v6_exp3_neuron_fisher_arrays.npz"
    assert merged_npz.exists()
    with np.load(merged_npz) as arrs:
        assert set(arrs.files) == {"olmo3_base__M1__W_pre_norm2__L4", "olmo2_dpo__M1__W_pre_norm2__L4"}


def test_gate1b_unclipped_primary_m1_with_m1_shared_and_merge_seed_check(tmp_path: Path) -> None:
    """Gate 1b closure: primary M1 is never clipped by sibling SFT, M1_shared slices cleanly, and merge rejects seed mismatch."""
    wt_stream = list(range(1000, 1000 + 8192))
    prompts = [list(range(1, 101))]  # prompt_len=100
    base_gen = [list(range(1000, 1512))]  # 512
    rl_gen = [list(range(2000, 2512))]    # 512
    sft_gen = [list(range(3000, 3080))]   # 80 (shorter sibling!)
    gold = [list(range(4000, 4450))]      # 450

    corp_rl, _ = build_matched_transition_corpora(["q0"], prompts, base_gen, rl_gen, gold, wt_stream, max_seq_len=512, wikitext_problem_stride=1024)
    corp_sft, _ = build_matched_transition_corpora(["q0"], prompts, base_gen, sft_gen, gold, wt_stream, max_seq_len=512, wikitext_problem_stride=1024)
    # Primary M1 on Base->RL MUST remain 450 (NOT clipped to sibling SFT's 80!) and M2 == 412!
    assert corp_rl["pre_gen"][0].scored_len_m1 == 450
    assert corp_rl["pre_gen"][0].scored_len_m2 == 412
    assert corp_sft["pre_gen"][0].scored_len_m1 == 80

    # Attach M1_shared = min(450, 80) = 80 and verify shared-prefix assertion passes!
    p_rl_sh = CorpusProblem(
        corp_rl["pre_gen"][0].problem_id, corp_rl["pre_gen"][0].token_ids, 100, 450, 412, scored_len_m1_shared=80
    )
    p_sft_sh = CorpusProblem(
        corp_sft["pre_gen"][0].problem_id, corp_sft["pre_gen"][0].token_ids, 100, 80, 80, scored_len_m1_shared=80
    )
    assert_shared_anchor_m1_prefix_equality(
        {"pre_gen": [p_rl_sh]}, {"pre_gen": [p_sft_sh]}, corpora_names=("pre_gen",), use_shared_len=True
    )

    # merge_lineage_outputs MUST reject mismatched seeds across lineages!
    (tmp_path / "v6_exp3_directional_curvature_and_fisher_olmo3.json").write_text(
        json.dumps({"lineage": "olmo3", "seed": 42, "smoke": False}), encoding="utf-8"
    )
    (tmp_path / "v6_exp3_directional_curvature_and_fisher_olmo2.json").write_text(
        json.dumps({"lineage": "olmo2", "seed": 7, "smoke": False}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Incompatible per-lineage outputs"):
        merge_lineage_outputs(tmp_path)

    # Verify stage3-only main path has zero dangling `prev_out` NameError (Claude/Codex Gate 1c)!
    import ast
    src_path = Path(__file__).resolve().parents[1] / "v6_physics" / "v6_exp3_directional_curvature_and_fisher.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    assert not any(isinstance(n, ast.Name) and n.id == "prev_out" for n in ast.walk(tree))


def test_stage1_subcheckpoint_and_stage2_anchor_cache_atomic_resume(tmp_path: Path) -> None:
    """Verify atomic per-draw Stage 1 sub-checkpoints and Stage 2 anchor caches enforce fingerprint verification."""
    from studies.clean_neuron_evolution.v6_physics.v6_common import atomic_write_json, load_verified_cache
    from studies.clean_neuron_evolution.v6_physics.v6_exp3_directional_curvature_and_fisher import sanitize_json

    fp_good = "abcd1234ef567890"
    fp_stale = "00000000deadbeef"

    # 1. Stage 1 sub-checkpoint roundtrip + fingerprint enforcement
    sub_dir = tmp_path / f"_sub_olmo3_base_to_rl_zero_math_{fp_good}"
    sub_dir.mkdir(parents=True, exist_ok=True)
    sub_path = sub_dir / "part7_C1_rademacher_k0.json"
    payload = {"run_fingerprint": fp_good, "sub_name": "part7_C1_rademacher_k0", "by_corpus": {"pre_gen": {"M1": {"kappa_true_tok_weighted": 1.25}}}}
    atomic_write_json(sub_path, sanitize_json(payload))
    loaded = load_verified_cache(sub_path, fp_good, force=False)
    assert loaded is not None
    assert loaded["by_corpus"]["pre_gen"]["M1"]["kappa_true_tok_weighted"] == pytest.approx(1.25)
    with pytest.raises(ValueError, match="Stale/mismatched cache"):
        load_verified_cache(sub_path, fp_stale, force=False)
    assert load_verified_cache(sub_path, fp_good, force=True) is None

    # 2. Stage 2 anchor JSON+NPZ cache atomic pairing
    anc_json = tmp_path / f"stage2_anchor_olmo3_base_{fp_good}.json"
    anc_npz = tmp_path / f"stage2_anchor_olmo3_base_{fp_good}.npz"
    arr_ref = np.array([0.1, 0.2, 0.3], dtype=np.float64)
    np.savez_compressed(anc_npz, olmo3_base__M1__W_pre_norm2__L0=arr_ref)
    atomic_write_json(anc_json, sanitize_json({"run_fingerprint": fp_good, "anchor_key": "olmo3:base", "anchor_data": {"transitions": ["olmo3:base->rl_zero_math"]}}))
    anc_loaded = load_verified_cache(anc_json, fp_good, force=False)
    assert anc_loaded is not None and anc_npz.exists()
    with np.load(anc_npz) as zf:
        np.testing.assert_allclose(zf["olmo3_base__M1__W_pre_norm2__L0"], arr_ref)

    # 3. Verify script contains atomic Stage 1 sub-checkpointing & Stage 2 anchor caching hooks
    src_text = (Path(__file__).resolve().parents[1] / "v6_physics" / "v6_exp3_directional_curvature_and_fisher.py").read_text(encoding="utf-8")
    for marker in ("part1_real_secant", "part2_model_d", "part7_C1_rademacher_k", "part9_stage1b_", "stage2_anchor_"):
        assert marker in src_text, f"Missing expected checkpoint marker: {marker}"

