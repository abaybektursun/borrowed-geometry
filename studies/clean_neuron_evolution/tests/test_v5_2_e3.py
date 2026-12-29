"""Comprehensive CPU unit tests for V5.2 E3 (`v5_2_e3_causal_transplants_clean.py`).

Tests every Audit Gate 0 invariant at the metal without requiring GPU or HF downloads:
  1. Official RL-Zero-Math prompt invariant verification.
  2. Answer parser (primary standalone `Answer:`, secondary `\\boxed{}` / `####` ONLY if no
     `Answer:` line, NO blind last-number fallback, first-vs-last match logging) & contamination detector.
  3. Greedy decode raw token ID preservation (truncation at & including first EOS, `use_cache=True`
     override, `100265` logging) & mechanical pilot gates.
  4. `delta_zero_identity` & `mask_zero_identity`: exact bit-for-bit `0.0` logit diff & KL.
  5. `full_mlp_hooked` vs `full_mlp_weight_swap`: `< 1e-6` parity on layer outputs, logits, and KL
     on a toy Post-Norm SwiGLU model WITH `post_feedforward_layernorm` (plus identity fallback without it).
  6. Exhaustive disjoint state-dict partition (`mlp`, `non_mlp_only`, `attn_only`), `post_feedforward_layernorm`
     placement, cloned rollback bit-for-bit restoration, and `full_model_roundtrip` `kl_to_rl < 1e-10`.
  7. Exact per-token active count `k_t` matching (`random_7.8`, `random_92.2`, `zone2_sub7.8_rand`,
     `zone2_sub7.8_top_band`), strict `overlap_with_zone1 == 0`, and top-band ranking exactness.
  8. Deterministic `(problem_id, token_idx, layer_idx, seed)` keyed mask reproducibility.
  9. Quadratic thinning solver (`p*A + p^2*(S-A) = E_target`) exactness across all regimes + Monte Carlo check.
 10. Exact 6-scalar post-RMSNorm residual-write formula & 1D bisection calibration accuracy.
 11. Chunked `lm_head` KL exactness vs dense KL & exact completion alignment (`t-1 -> t = P..P+G-1`).
 12. Full dry run of dev calibration + all 24 KL arms + statistical inference + config_hash shard guard.
"""
from __future__ import annotations

import copy
import json
import math
import weakref
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from studies.clean_neuron_evolution.lib.mlp_adapter import MLPAdapter
from studies.clean_neuron_evolution.v5_physics.v5_2_e3_causal_transplants_clean import (
    AdditiveResidualMLPTransplantContext,
    FrozenBaseSupportCache,
    IM_END_TOKEN_ID,
    OFFICIAL_EOS_TOKEN_ID,
    OFFICIAL_PAD_TOKEN_ID,
    PostFeedforwardNormDeltaContext,
    StateDictSwapContext,
    _precompute_mlp_dw_bf16_gpu,
    _run_phase1_dev_pilot_and_test_bf16,
    _run_phase2_fp32_calib_and_kl,
    _run_phase3_headline_pass1_bf16,
    aggregate_multiseed_kl_runs,
    apply_post_norm_fp32,
    build_exact_count_zone_mask_fp32,
    build_run_config_dict,
    build_scored_cot_mask,
    calibrate_dev_parameters_fp32,
    capture_base_states_and_frozen_support_fp32,
    capture_hidden_states_per_seq_cpu,
    chunked_lm_head_kl_fp32,
    cleanup_gpu_memory,
    compute_config_hash,
    compute_kl_bootstrap_stats,
    compute_paired_kl_comparison,
    detect_contamination,
    deterministic_static_indices,
    deterministic_uniform_fp32,
    enforce_pilot_mechanical_gates,
    evaluate_arm_kl_fp32,
    evaluate_gsm8k_greedy_bf16,
    exact_mcnemar_test,
    extract_gsm8k_gold,
    extract_post_rmsnorm_6scalars,
    is_numeric_equal,
    kl_div_from_logits_fp32,
    load_shard_verified,
    pack_bool_mask_lastdim,
    paired_bootstrap_mean_diff_ci,
    parse_answer_candidate_numeric,
    parse_gsm8k_completion,
    partition_model_state_dict_keys,
    post_rmsnorm_write_sq_from_scalars,
    render_official_rlzero_prompt,
    resolve_output_paths,
    resolve_pinned_revision,
    solve_post_rmsnorm_scale,
    solve_quadratic_thinning_prob,
    unpack_bool_mask_lastdim,
    verify_backbone_lm_head_parity,
    verify_full_mlp_hook_vs_swap_parity_fp32,
    verify_prompt_invariants,
    wilson_ci,
)


# ---------------------------------------------------------------------------
# Toy Post-Norm OLMo-3-like Causal Transformer (with self_attn + post_feedforward_layernorm)
# ---------------------------------------------------------------------------

class _TinyRMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x32 = x.to(torch.float32)
        rms = torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + self.variance_epsilon)
        return (x32 * rms * self.weight.to(torch.float32)).to(x.dtype)


class _TinyCausalSelfAttn(nn.Module):
    def __init__(self, d_model: int, n_heads: int = 2):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.q_norm = _TinyRMSNorm(d_model)
        self.k_norm = _TinyRMSNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, d = x.shape
        q = self.q_norm(self.q_proj(x)).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_norm(self.k_proj(x)).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        causal = torch.triu(torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(causal, float("-inf"))
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, seq_len, d)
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


class _TinyPostNormOLMo3Layer(nn.Module):
    def __init__(self, d_model: int, d_mlp: int, use_post_norm: bool = True):
        super().__init__()
        self.self_attn = _TinyCausalSelfAttn(d_model, n_heads=2)
        self.post_attention_layernorm = _TinyRMSNorm(d_model)
        self.mlp = _TinySwiGLUMLP(d_model, d_mlp)
        if use_post_norm:
            self.post_feedforward_layernorm = _TinyRMSNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.post_attention_layernorm(self.self_attn(x))
        mlp_out = self.mlp(x)
        if hasattr(self, "post_feedforward_layernorm"):
            mlp_out = self.post_feedforward_layernorm(mlp_out)
        return x + mlp_out


class _TinyOLMo3Backbone(nn.Module):
    def __init__(self, vocab: int, d_model: int, d_mlp: int, n_layers: int, use_post_norm: bool = True):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, d_model)
        self.layers = nn.ModuleList([_TinyPostNormOLMo3Layer(d_model, d_mlp, use_post_norm) for _ in range(n_layers)])
        self.norm = _TinyRMSNorm(d_model)

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
        h = self.embed_tokens(input_ids)
        for layer in self.layers:
            h = layer(h)
        h = self.norm(h)
        return SimpleNamespace(last_hidden_state=h)


class _TinyOLMo3ForCausalLM(nn.Module):
    def __init__(self, vocab: int = 96, d_model: int = 16, d_mlp: int = 40, n_layers: int = 2, use_post_norm: bool = True):
        super().__init__()
        self.config = SimpleNamespace(
            model_type="olmo3",
            vocab_size=vocab,
            use_cache=False,  # Matches real OLMo-3 default!
            eos_token_id=OFFICIAL_EOS_TOKEN_ID,
        )
        self.model = _TinyOLMo3Backbone(vocab, d_model, d_mlp, n_layers, use_post_norm=use_post_norm)
        self.lm_head = nn.Linear(d_model, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
        h = self.model(input_ids=input_ids, use_cache=use_cache).last_hidden_state
        return SimpleNamespace(logits=self.lm_head(h))


def _make_base_and_rl_pair(
    seed: int = 123,
    vocab: int = 96,
    d_model: int = 16,
    d_mlp: int = 40,
    n_layers: int = 2,
    use_post_norm: bool = True,
):
    torch.manual_seed(seed)
    base = _TinyOLMo3ForCausalLM(
        vocab=vocab, d_model=d_model, d_mlp=d_mlp, n_layers=n_layers, use_post_norm=use_post_norm
    ).eval()
    # Non-trivial RMSNorm gains so Post-Norm scaling isn't degenerate 1s
    with torch.no_grad():
        for l in range(n_layers):
            if hasattr(base.model.layers[l], "post_feedforward_layernorm"):
                base.model.layers[l].post_feedforward_layernorm.weight.copy_(
                    0.5 + torch.rand(d_model)
                )
    rl = copy.deepcopy(base).eval()
    with torch.no_grad():
        for name, p in rl.named_parameters():
            if "mlp." in name:
                p.add_(0.08 * torch.randn_like(p))
            else:
                p.add_(0.03 * torch.randn_like(p))
    return base, rl


# ---------------------------------------------------------------------------
# 1. Official Prompt Invariant Tests
# ---------------------------------------------------------------------------

def test_official_prompt_invariants_pass_and_fail_loud():
    class _MockRLTok:
        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
            assert tokenize is False and add_generation_prompt is True
            q = messages[0]["content"]
            return (
                "<|im_start|>user\nSolve the following problem step by step and finish with "
                f"'Answer: <number>'.\n\n{q}<|im_end|>\n<|im_start|>assistant\n"
            )

    rendered = render_official_rlzero_prompt(_MockRLTok(), "  What is 6 * 7?  ")
    assert "What is 6 * 7?" in rendered
    verify_prompt_invariants(rendered)

    # Negative tests: each forbidden/missing invariant must raise AssertionError
    with pytest.raises(AssertionError, match="Solve the following problem step by step"):
        verify_prompt_invariants("Please solve this. Answer:")
    with pytest.raises(AssertionError, match="Answer:"):
        verify_prompt_invariants("Solve the following problem step by step.")
    with pytest.raises(AssertionError, match="<think>"):
        verify_prompt_invariants("Solve the following problem step by step. Answer:\n<think>")
    with pytest.raises(AssertionError, match="boxed"):
        verify_prompt_invariants("Solve the following problem step by step. Put in \\boxed{}. Answer:")


# ---------------------------------------------------------------------------
# 2. Answer Parser & Contamination Detector Tests
# ---------------------------------------------------------------------------

def test_answer_parser_primary_fallbacks_and_no_blind_last_number():
    # Primary Answer: line with $, quotes, punctuation, \boxed{}, commas, EOS special token
    assert parse_answer_candidate_numeric("$1,250.50.") == pytest.approx(1250.5)
    assert parse_answer_candidate_numeric('"$42."') == pytest.approx(42.0)
    assert parse_answer_candidate_numeric("\\boxed{$18.}<|endoftext|>") == pytest.approx(18.0)
    assert parse_answer_candidate_numeric("\\frac{3}{4}") == pytest.approx(0.75)
    assert parse_answer_candidate_numeric("-\\dfrac{6}{4}") == pytest.approx(-1.5)
    assert parse_answer_candidate_numeric("3 / 8") == pytest.approx(0.375)
    assert parse_answer_candidate_numeric("x = 42 apples") == pytest.approx(42.0)

    # Clean single Answer: line
    p1 = parse_gsm8k_completion("Step 1: 6 * 7 = 42.\nAnswer: $42.<|endoftext|>")
    assert p1["pred"] == pytest.approx(42.0)
    assert p1["parse_source"] == "answer_line"
    assert p1["first_vs_last_answer_agree"] is True

    # Multiple Answer: lines — agreeing vs disagreeing
    p2 = parse_gsm8k_completion("Answer: 18\nChecking again...\nAnswer: 18.0")
    assert p2["pred"] == pytest.approx(18.0)
    assert p2["first_vs_last_answer_agree"] is True

    p3 = parse_gsm8k_completion("Answer: 18\nOops, wait...\nAnswer: 24")
    assert p3["pred"] == pytest.approx(24.0)
    assert p3["pred_first"] == pytest.approx(18.0)
    assert p3["pred_last"] == pytest.approx(24.0)
    assert p3["first_vs_last_answer_agree"] is False

    # Secondary fallback: \boxed{} ONLY when no Answer: line
    p_box = parse_gsm8k_completion("Therefore the result is \\boxed{1,024}.")
    assert p_box["pred"] == pytest.approx(1024.0)
    assert p_box["parse_source"] == "boxed_fallback"

    # Secondary fallback: #### ONLY when no Answer: line and no \boxed{}
    p_hash = parse_gsm8k_completion("So 10 + 5 = 15.\n#### 15")
    assert p_hash["pred"] == pytest.approx(15.0)
    assert p_hash["parse_source"] == "hash_fallback"

    # When an unparseable Answer: line exists, MUST NOT silently fall back to \boxed{} or ####
    p_unp = parse_gsm8k_completion("Maybe \\boxed{99}\nAnswer: impossible to determine\n#### 99")
    assert p_unp["pred"] is None
    assert p_unp["parse_source"] == "answer_line_unparseable"

    # NEVER blind last-number fallback!
    p_blind = parse_gsm8k_completion("First we add 12 and 30 to get 42 apples in total.")
    assert p_blind["pred"] is None
    assert p_blind["parse_source"] == "none"

    # GSM8K gold extraction
    assert extract_gsm8k_gold("Alice has 3 apples... #### 1,234\n") == pytest.approx(1234.0)


def test_contamination_detector():
    clean, flags = detect_contamination("Step 1: 3 + 4 = 7.\nAnswer: 7<|endoftext|>")
    assert clean is False and flags == []

    c1, f1 = detect_contamination("Answer: 5\nimport java.util.Scanner;")
    assert c1 is True and "import_java" in f1

    c2, f2 = detect_contamination("Answer: 5\nStudent 1: I think the answer is 6.")
    assert c2 is True and "student_1" in f2

    c3, f3 = detect_contamination("Answer: 5\nSolve the following problem step by step: ...")
    assert c3 is True and "repeated_solve_prompt" in f3


# ---------------------------------------------------------------------------
# 3. Greedy Decode Raw Token Preservation & Mechanical Pilot Gates
# ---------------------------------------------------------------------------

def test_greedy_decode_raw_ids_eos_truncation_and_pilot_gates():
    class _MockDecodeTok:
        def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
            assert add_special_tokens is False
            return [10, 11] if "short" in text else [10, 11, 12, 13]

        def decode(self, ids: List[int], skip_special_tokens: bool = False) -> str:
            assert skip_special_tokens is False
            if 50 in ids:
                return "Step 1.\nAnswer: 42<|endoftext|>"
            if IM_END_TOKEN_ID in ids:
                return "Step 1.\nAnswer: 99<|im_end|>"
            return "Runaway reasoning without answer"

    class _MockGenModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(use_cache=False)
            self.generation_config = SimpleNamespace(use_cache=False)
            self.saw_use_cache = None

        def generate(self, input_ids, attention_mask, max_new_tokens, do_sample, use_cache, eos_token_id, pad_token_id):
            assert do_sample is False
            assert use_cache is True
            assert self.config.use_cache is True
            self.saw_use_cache = use_cache
            bsz, p_len = input_ids.shape
            assert bsz == 3
            # Row 0: emits EOS at index 1 followed by pad tokens
            r0 = [50, eos_token_id, pad_token_id, pad_token_id]
            # Row 1: emits IM_END (100265) then EOS
            r1 = [IM_END_TOKEN_ID, 60, eos_token_id, pad_token_id]
            # Row 2: never emits EOS -> max_new_tokens
            r2 = [70, 71, 72, 73]
            gen = torch.tensor([r0[:max_new_tokens], r1[:max_new_tokens], r2[:max_new_tokens]], dtype=torch.long)
            return torch.cat([input_ids, gen], dim=1)

    model = _MockGenModel()
    probs = [
        {"problem_id": "train_0", "dataset_index": 0, "gold": 42.0},
        {"problem_id": "train_1", "dataset_index": 1, "gold": 99.0},
        {"problem_id": "train_2", "dataset_index": 2, "gold": 7.0},
    ]
    prompts = ["short", "longer prompt", "short"]
    res = evaluate_gsm8k_greedy_bf16(
        model=model,
        tokenizer=_MockDecodeTok(),
        problems=probs,
        rendered_prompts=prompts,
        device=torch.device("cpu"),
        max_new_tokens=4,
        gen_batch_size=3,
        eos_token_id=OFFICIAL_EOS_TOKEN_ID,
        pad_token_id=OFFICIAL_PAD_TOKEN_ID,
        im_end_token_id=IM_END_TOKEN_ID,
        arm_name="mock_rl",
    )
    assert model.saw_use_cache is True
    assert model.config.use_cache is False  # Restored cleanly!

    recs = res["records"]
    # Row 0 truncated AT & INCLUDING first EOS (no trailing pad!)
    assert recs[0]["generated_token_ids"] == [50, OFFICIAL_EOS_TOKEN_ID]
    assert recs[0]["finish_reason"] == "eos"
    assert recs[0]["correct"] is True
    assert recs[0]["n_gen_tokens"] == 2
    assert recs[0]["has_im_end_100265"] is False

    # Row 1 logs im_end_100265
    assert recs[1]["generated_token_ids"] == [IM_END_TOKEN_ID, 60, OFFICIAL_EOS_TOKEN_ID]
    assert recs[1]["has_im_end_100265"] is True
    assert recs[1]["finish_reason"] == "eos"
    assert recs[1]["correct"] is True

    # Row 2 hits max_new_tokens
    assert recs[2]["generated_token_ids"] == [70, 71, 72, 73]
    assert recs[2]["finish_reason"] == "max_new_tokens"
    assert recs[2]["pred"] is None and recs[2]["parse_source"] == "none"
    assert res["summary"]["n_im_end_100265"] == 1

    # Pilot mechanical gate pass & hard-fail checks
    good_rl = {"eos_rate": 0.94, "contamination_rate": 0.0, "parse_rate": 0.97, "pass_at_1": 0.75, "n_correct": 24, "n_total": 32, "n_im_end_100265": 0}
    good_base = {"eos_rate": 0.80, "contamination_rate": 0.05, "parse_rate": 0.80, "pass_at_1": 0.3125, "n_correct": 10, "n_total": 32, "n_im_end_100265": 0}
    rep = enforce_pilot_mechanical_gates(good_rl, good_base)
    assert all(rep["gates"].values())

    with pytest.raises(AssertionError, match="eos_rate"):
        enforce_pilot_mechanical_gates({**good_rl, "eos_rate": 0.70}, good_base)
    with pytest.raises(AssertionError, match="contamination_rate"):
        enforce_pilot_mechanical_gates({**good_rl, "contamination_rate": 0.06}, good_base)
    with pytest.raises(AssertionError, match="parse_rate"):
        enforce_pilot_mechanical_gates({**good_rl, "parse_rate": 0.75}, good_base)
    with pytest.raises(AssertionError, match="pilot_rl_pass"):
        enforce_pilot_mechanical_gates({**good_rl, "pass_at_1": 0.65}, good_base)


# ---------------------------------------------------------------------------
# 4. Pure fp32 Identity Controls & full_mlp_hooked vs full_mlp_weight_swap Parity
# ---------------------------------------------------------------------------

def test_identity_controls_bit_exact_zero_and_full_mlp_hook_vs_swap_parity():
    for use_post_norm in (True, False):
        base, rl = _make_base_and_rl_pair(seed=101 + int(use_post_norm), use_post_norm=use_post_norm)
        base_ad = MLPAdapter.from_model(base)
        rl_ad = MLPAdapter.from_model(rl)
        part = partition_model_state_dict_keys(base, base_ad)

        rollouts = [
            {"problem_id": "test_0", "prompt_token_ids": [2, 5, 8, 11], "generated_token_ids": [14, 17, 20, 23, 26, 29], "finish_reason": "eos"},
            {"problem_id": "test_1", "prompt_token_ids": [3, 6, 9, 12, 15], "generated_token_ids": [18, 21, 24, 27, 30], "finish_reason": "eos"},
        ]
        dev = torch.device("cpu")
        rl_h, n_tr_rl, _ = capture_hidden_states_per_seq_cpu(rl, rollouts, dev)
        base_h, n_tr_b, _ = capture_hidden_states_per_seq_cpu(base, rollouts, dev)
        assert n_tr_rl == 0 and n_tr_b == 0

        # delta_zero_identity (using cloned base as rl_model so dW == 0 verified)
        base_clone = copy.deepcopy(base).eval()
        ctx_dz = AdditiveResidualMLPTransplantContext(
            base_adapter=base_ad, rl_adapter=MLPAdapter.from_model(base_clone),
            arm_mode="delta_zero_identity", log_perturbations=True,
        )
        with ctx_dz:
            res_dz = evaluate_arm_kl_fp32(
                base, rl.lm_head, rl_h, rollouts, dev, chunk_size=3, hook_ctx=ctx_dz,
                base_h_pred_cpu=base_h, base_lm_head=base.lm_head,
            )
        assert res_dz["max_abs_logit_diff_to_base"] == 0.0
        assert res_dz["kl_to_base_micro"] == 0.0
        assert res_dz["perturbation_stats"]["macro_mean_pre_norm_dy_rms"] == 0.0
        assert res_dz["perturbation_stats"]["macro_mean_post_rmsnorm_write_rms"] == 0.0

        # mask_zero_identity (with non-zero live dW from rl)
        ctx_mz = AdditiveResidualMLPTransplantContext(
            base_adapter=base_ad, rl_adapter=rl_ad,
            arm_mode="mask_zero_identity", log_perturbations=True,
        )
        with ctx_mz:
            res_mz = evaluate_arm_kl_fp32(
                base, rl.lm_head, rl_h, rollouts, dev, chunk_size=3, hook_ctx=ctx_mz,
                base_h_pred_cpu=base_h, base_lm_head=base.lm_head,
            )
        assert res_mz["max_abs_logit_diff_to_base"] == 0.0
        assert res_mz["kl_to_base_micro"] == 0.0
        assert res_mz["perturbation_stats"]["macro_mean_pre_norm_dy_rms"] == 0.0
        assert res_mz["perturbation_stats"]["macro_mean_post_rmsnorm_write_rms"] == 0.0

        # full_mlp_hooked vs full_mlp_weight_swap parity (< 1e-6 on MLP/layer outputs, logits, and KL!)
        sample_ids = torch.tensor([rollouts[0]["prompt_token_ids"] + rollouts[0]["generated_token_ids"]], dtype=torch.long)
        parity = verify_full_mlp_hook_vs_swap_parity_fp32(
            base, rl, base_ad, rl_ad, part["mlp_keys"], sample_ids, rel_tol=1e-6, kl_tol=1e-6
        )
        assert parity["max_mlp_output_abs_diff"] < 1e-6
        assert parity["max_layer_output_rel_diff"] < 1e-6
        assert parity["max_logit_abs_diff"] < 1e-6
        assert parity["mean_kl_hook_vs_swap"] < 1e-6

        ctx_full = AdditiveResidualMLPTransplantContext(
            base_adapter=base_ad, rl_adapter=rl_ad, arm_mode="full_mlp_hooked", log_perturbations=True,
        )
        with ctx_full:
            res_hooked = evaluate_arm_kl_fp32(base, rl.lm_head, rl_h, rollouts, dev, chunk_size=3, hook_ctx=ctx_full)
        with StateDictSwapContext(base, rl, part["mlp_keys"], verify_restore=True):
            res_swap = evaluate_arm_kl_fp32(base, rl.lm_head, rl_h, rollouts, dev, chunk_size=3)

        assert abs(res_hooked["macro_kl"] - res_swap["macro_kl"]) < 1e-6
        assert abs(res_hooked["micro_kl"] - res_swap["micro_kl"]) < 1e-6
        # Verify post-norm presence matches model structure
        assert res_hooked["perturbation_stats"]["per_layer"]["0"]["has_post_feedforward_layernorm"] is use_post_norm
        if not use_post_norm:
            # Identity fallback: post_rmsnorm_write_rms == pre_norm_dy_rms
            assert abs(
                res_hooked["perturbation_stats"]["macro_mean_post_rmsnorm_write_rms"]
                - res_hooked["perturbation_stats"]["macro_mean_pre_norm_dy_rms"]
            ) < 1e-6


# ---------------------------------------------------------------------------
# 5. Exhaustive State-Dict Partition, Cloned Rollback & < 1e-10 Roundtrip
# ---------------------------------------------------------------------------

def test_state_dict_partition_and_full_model_roundtrip():
    base, rl = _make_base_and_rl_pair(seed=202, use_post_norm=True)
    base_ad = MLPAdapter.from_model(base)
    part = partition_model_state_dict_keys(base, base_ad)

    mlp_set = set(part["mlp_keys"])
    non_mlp_set = set(part["non_mlp_keys"])
    attn_set = set(part["attn_keys"])
    all_set = set(part["all_keys"])

    assert len(mlp_set) == 3 * base_ad.n_layers
    assert len(mlp_set & non_mlp_set) == 0
    assert (mlp_set | non_mlp_set) == all_set
    assert len(attn_set) > 0 and attn_set.issubset(non_mlp_set)
    # Explicitly verify post_feedforward_layernorm belongs to non_mlp_only
    assert len(part["post_feedforward_layernorm_keys"]) == base_ad.n_layers
    for k in part["post_feedforward_layernorm_keys"]:
        assert k in non_mlp_set and k not in mlp_set

    rollouts = [
        {"problem_id": "test_10", "prompt_token_ids": [1, 4, 7, 10], "generated_token_ids": [13, 16, 19, 22, 25], "finish_reason": "eos"},
    ]
    dev = torch.device("cpu")
    rl_h, _, _ = capture_hidden_states_per_seq_cpu(rl, rollouts, dev)
    base_h, _, _ = capture_hidden_states_per_seq_cpu(base, rollouts, dev)

    # Full-model roundtrip (mlp_keys | non_mlp_keys) must yield kl_to_rl < 1e-10
    with StateDictSwapContext(base, rl, part["all_keys"], verify_restore=True):
        rt = evaluate_arm_kl_fp32(base, rl.lm_head, rl_h, rollouts, dev, chunk_size=4)
    assert rt["macro_kl"] < 1e-10
    assert rt["micro_kl"] < 1e-10
    assert rt["max_abs_logit_diff_to_rl"] == 0.0

    # After context exit, base must be restored bit-for-bit
    after = evaluate_arm_kl_fp32(
        base, rl.lm_head, rl_h, rollouts, dev, chunk_size=4,
        base_h_pred_cpu=base_h, base_lm_head=base.lm_head,
    )
    assert after["max_abs_logit_diff_to_base"] == 0.0
    assert after["kl_to_base_micro"] == 0.0

    # non_mlp_only alters logits vs base and rolls back cleanly
    with StateDictSwapContext(base, rl, part["non_mlp_keys"], verify_restore=True):
        nm = evaluate_arm_kl_fp32(
            base, rl.lm_head, rl_h, rollouts, dev, chunk_size=4,
            base_h_pred_cpu=base_h, base_lm_head=base.lm_head,
        )
    assert nm["max_abs_logit_diff_to_base"] > 1e-4
    after2 = evaluate_arm_kl_fp32(
        base, rl.lm_head, rl_h, rollouts, dev, chunk_size=4,
        base_h_pred_cpu=base_h, base_lm_head=base.lm_head,
    )
    assert after2["max_abs_logit_diff_to_base"] == 0.0


# ---------------------------------------------------------------------------
# 6. Exact Per-Token Active Count k_t Matching, Disjointness & Determinism
# ---------------------------------------------------------------------------

def test_exact_per_token_count_matching_top_band_and_zero_overlap():
    torch.manual_seed(303)
    seq_len, d_mlp = 12, 100
    a_base = torch.randn(1, seq_len, d_mlp, dtype=torch.float32)
    tau = torch.full((d_mlp,), 1.4, dtype=torch.float32)
    # Force token 0 to have k_t == 0 (all |a| <= tau), token 1 to have exactly k_t == 13,
    # and token 2 to test exact boundary ties (|a| == tau MUST belong to Zone 2, strictly |a| > tau is Zone 1)
    a_base[0, 0, :] = 0.1
    a_base[0, 1, :] = 0.5
    a_base[0, 1, :13] = 2.5
    a_base[0, 2, :] = 0.2
    a_base[0, 2, 0] = 1.4
    a_base[0, 2, 1] = -1.4
    a_base[0, 2, 2] = 1.4001
    a_base[0, 2, 3] = -1.4001

    m_z1, s_z1 = build_exact_count_zone_mask_fp32(a_base, tau, "zone1_top7.8")
    k_t = m_z1[0].sum(dim=-1).to(torch.long)  # [T]
    assert int(k_t[0].item()) == 0
    assert int(k_t[1].item()) == 13
    assert int(k_t[2].item()) == 2
    assert float(m_z1[0, 2, 0].item()) == 0.0 and float(m_z1[0, 2, 1].item()) == 0.0
    assert float(m_z1[0, 2, 2].item()) == 1.0 and float(m_z1[0, 2, 3].item()) == 1.0

    m_r78, _ = build_exact_count_zone_mask_fp32(a_base, tau, "random_7.8", problem_id="p_1", layer_idx=2, seed=42)
    m_r92, _ = build_exact_count_zone_mask_fp32(a_base, tau, "random_92.2", problem_id="p_1", layer_idx=2, seed=42)
    m_z2r, s_z2r = build_exact_count_zone_mask_fp32(a_base, tau, "zone2_sub7.8_rand", problem_id="p_1", layer_idx=2, seed=42)
    m_z2top, s_z2top = build_exact_count_zone_mask_fp32(a_base, tau, "zone2_sub7.8_top_band")
    m_z2all, s_z2all = build_exact_count_zone_mask_fp32(a_base, tau, "zone2_all92.2")

    # Exact per-token count match!
    assert torch.equal(m_r78[0].sum(dim=-1).to(torch.long), k_t)
    assert torch.equal(m_r92[0].sum(dim=-1).to(torch.long), d_mlp - k_t)
    assert torch.equal(m_z2r[0].sum(dim=-1).to(torch.long), k_t)
    assert torch.equal(m_z2top[0].sum(dim=-1).to(torch.long), k_t)

    # Strict Zone-1 disjointness (overlap == 0)
    assert s_z2r["overlap_with_zone1"] == 0
    assert s_z2top["overlap_with_zone1"] == 0
    assert s_z2all["overlap_with_zone1"] == 0
    assert torch.equal(m_z1 + m_z2all, torch.ones_like(a_base))

    # Verify zone2_sub7.8_top_band selects literally the highest-|a| Zone-2 neurons at every token
    for t in range(seq_len):
        kt = int(k_t[t].item())
        if kt == 0:
            continue
        z2_vals = a_base[0, t].abs()[m_z2all[0, t] > 0.5]
        picked_vals = a_base[0, t].abs()[m_z2top[0, t] > 0.5]
        expected_top = torch.topk(z2_vals, k=kt).values
        assert torch.allclose(torch.sort(picked_vals).values, torch.sort(expected_top).values, atol=0.0)


def test_deterministic_keyed_prng_order_and_length_invariance():
    u_short = deterministic_uniform_fp32("test_42", layer_idx=5, seed=100, seq_len=10, d_mlp=64, device=torch.device("cpu"))
    u_long = deterministic_uniform_fp32("test_42", layer_idx=5, seed=100, seq_len=25, d_mlp=64, device=torch.device("cpu"))
    # Exact token-level invariance regardless of sequence length!
    assert torch.equal(u_short, u_long[:10])
    # Strictly in [0, 1)
    assert float(u_long.min().item()) >= 0.0 and float(u_long.max().item()) < 1.0

    # Changing problem_id, layer_idx, or seed produces distinct draws
    u_diff_p = deterministic_uniform_fp32("test_43", layer_idx=5, seed=100, seq_len=10, d_mlp=64, device=torch.device("cpu"))
    u_diff_l = deterministic_uniform_fp32("test_42", layer_idx=6, seed=100, seq_len=10, d_mlp=64, device=torch.device("cpu"))
    u_diff_s = deterministic_uniform_fp32("test_42", layer_idx=5, seed=101, seq_len=10, d_mlp=64, device=torch.device("cpu"))
    assert not torch.equal(u_short, u_diff_p)
    assert not torch.equal(u_short, u_diff_l)
    assert not torch.equal(u_short, u_diff_s)

    # Uniformity sanity check on large sample
    u_big = deterministic_uniform_fp32("stat_check", layer_idx=0, seed=7, seq_len=256, d_mlp=256, device=torch.device("cpu"))
    assert abs(float(u_big.mean().item()) - 0.5) < 0.01
    assert abs(float(u_big.var().item()) - (1.0 / 12.0)) < 0.005

    # Stochastic arm MUST fail loudly if problem_id is omitted
    a = torch.randn(1, 4, 16)
    tau = torch.ones(16)
    with pytest.raises(RuntimeError, match="problem_id"):
        build_exact_count_zone_mask_fp32(a, tau, "random_7.8", problem_id=None, layer_idx=0, seed=42)

    # Order-invariance test across full model forward passes
    base, rl = _make_base_and_rl_pair(seed=404, use_post_norm=True)
    base_ad, rl_ad = MLPAdapter.from_model(base), MLPAdapter.from_model(rl)
    tau_map = {l: torch.full((base_ad.d_mlp,), 0.8) for l in range(base_ad.n_layers)}
    r_a = {"problem_id": "test_A", "prompt_token_ids": [2, 3, 4], "generated_token_ids": [5, 6, 7, 8], "finish_reason": "eos"}
    r_b = {"problem_id": "test_B", "prompt_token_ids": [9, 10, 11], "generated_token_ids": [12, 13, 14, 15], "finish_reason": "eos"}
    dev = torch.device("cpu")
    rl_h_ab, _, _ = capture_hidden_states_per_seq_cpu(rl, [r_a, r_b], dev)
    rl_h_ba = [rl_h_ab[1], rl_h_ab[0]]

    ctx1 = AdditiveResidualMLPTransplantContext(base_ad, rl_ad, "random_7.8", tau_map=tau_map, seed=77)
    with ctx1:
        res_ab = evaluate_arm_kl_fp32(base, rl.lm_head, rl_h_ab, [r_a, r_b], dev, hook_ctx=ctx1)

    ctx2 = AdditiveResidualMLPTransplantContext(base_ad, rl_ad, "random_7.8", tau_map=tau_map, seed=77)
    with ctx2:
        res_ba = evaluate_arm_kl_fp32(base, rl.lm_head, rl_h_ba, [r_b, r_a], dev, hook_ctx=ctx2)

    assert res_ab["kl_per_seq"][0] == pytest.approx(res_ba["kl_per_seq"][1], abs=0.0)
    assert res_ab["kl_per_seq"][1] == pytest.approx(res_ba["kl_per_seq"][0], abs=0.0)


# ---------------------------------------------------------------------------
# 7. Quadratic Thinning Solver Exactness & Monte Carlo Convergence
# ---------------------------------------------------------------------------

def test_quadratic_thinning_solver_all_regimes_and_monte_carlo():
    # Positive coherence (S > A)
    s1 = solve_quadratic_thinning_prob(A=4.0, S=10.0, E_target=3.5)
    assert s1["p"] == pytest.approx(0.5, abs=1e-12)
    assert s1["predicted_energy"] == pytest.approx(3.5, abs=1e-12)
    assert s1["clamped"] is False

    # Linear (S == A)
    s2 = solve_quadratic_thinning_prob(A=10.0, S=10.0, E_target=3.0)
    assert s2["p"] == pytest.approx(0.3, abs=1e-12)
    assert s2["predicted_energy"] == pytest.approx(3.0, abs=1e-12)

    # Mild negative interference (S < A, 2S >= A)
    s3 = solve_quadratic_thinning_prob(A=10.0, S=7.0, E_target=4.25)
    p3 = s3["p"]
    assert 0.0 < p3 < 1.0
    assert (p3 * 10.0 + p3 * p3 * (7.0 - 10.0)) == pytest.approx(4.25, abs=1e-12)

    # Strong negative interference (2S < A, peak at p* = A / (2*(A-S)) = 5/6)
    s4 = solve_quadratic_thinning_prob(A=10.0, S=4.0, E_target=4.0)
    assert s4["p"] == pytest.approx(2.0 / 3.0, abs=1e-12)
    assert s4["clamped"] is False

    # Clamped above max achievable energy
    s5 = solve_quadratic_thinning_prob(A=4.0, S=10.0, E_target=15.0)
    assert s5["p"] == pytest.approx(1.0)
    assert s5["clamped"] is True and s5["attainable"] is False

    # Empirical Monte Carlo check: E[||sum_{j} B_j v_j||_2^2] matches E_target!
    rng = np.random.default_rng(505)
    # Construct correlated vectors v_j in R^32 so S > A strongly
    shared = rng.normal(size=(1, 32)) * 0.5
    v = shared + rng.normal(size=(24, 32)) * 0.3  # [24, 32]
    A_emp = float(np.sum(np.sum(v ** 2, axis=-1)))
    S_emp = float(np.sum(np.sum(v, axis=0) ** 2))
    assert S_emp > A_emp * 2.0
    E_target = 0.35 * S_emp
    sol = solve_quadratic_thinning_prob(A_emp, S_emp, E_target)
    p = sol["p"]

    n_mc = 40000
    B = (rng.random((n_mc, v.shape[0])) < p).astype(np.float64)
    sums = B @ v
    mc_energy = float(np.mean(np.sum(sums ** 2, axis=-1)))
    assert abs(mc_energy - E_target) / E_target < 0.015


# ---------------------------------------------------------------------------
# 8. Exact 6-Scalar Post-RMSNorm Formula & Bisection Scale Calibration
# ---------------------------------------------------------------------------

def test_post_rmsnorm_6scalar_exactness_and_bisection_calibration():
    torch.manual_seed(606)
    n_tok, d_model = 128, 32
    norm = _TinyRMSNorm(d_model, eps=1e-6)
    with torch.no_grad():
        norm.weight.copy_(0.4 + 1.5 * torch.rand(d_model))

    y = torch.randn(n_tok, d_model, dtype=torch.float32) * 1.5
    dy = torch.randn(n_tok, d_model, dtype=torch.float32) * 0.4
    scalars = extract_post_rmsnorm_6scalars(y, dy, norm.weight)

    for s in (0.0, 1e-4, 0.25, 1.0, 3.7, 15.0):
        sq_formula = post_rmsnorm_write_sq_from_scalars(scalars, s, d_model=d_model, eps=1e-6, is_identity_norm=False)
        z0 = apply_post_norm_fp32(norm, y)
        zs = apply_post_norm_fp32(norm, y + s * dy)
        sq_direct = (zs - z0).pow(2).sum(dim=-1).numpy().astype(np.float64)
        np.testing.assert_allclose(sq_formula, sq_direct, rtol=1e-5, atol=1e-6)

    # Bisection accuracy test
    target_s = 2.345
    z_base = apply_post_norm_fp32(norm, y)
    z_target = apply_post_norm_fp32(norm, y + target_s * dy)
    target_rms = float(math.sqrt(float((z_target - z_base).pow(2).sum(dim=-1).mean().item())))
    sol = solve_post_rmsnorm_scale(scalars, target_rms=target_rms, d_model=d_model, eps=1e-6, is_identity_norm=False)
    assert sol["clamped"] is False
    assert sol["rel_err"] < 1e-6
    assert sol["scale"] == pytest.approx(target_s, rel=1e-5)

    # Identity fallback bisection
    sol_id = solve_post_rmsnorm_scale(scalars, target_rms=target_rms, d_model=d_model, eps=0.0, is_identity_norm=True)
    assert sol_id["rel_err"] < 1e-10


# ---------------------------------------------------------------------------
# 9. Chunked lm_head KL Exactness vs Dense KL & Completion Alignment
# ---------------------------------------------------------------------------

def test_chunked_lm_head_kl_exactness_and_completion_alignment():
    base, rl = _make_base_and_rl_pair(seed=707, vocab=96, d_model=16, d_mlp=32, n_layers=2)
    dev = torch.device("cpu")

    # Sequence with prompt length P=4 and generated length G=7 (total T=11)
    p_ids = [2, 5, 9, 13]
    g_ids = [17, 21, 25, 29, 33, 37, 41]
    rollout = {"problem_id": "align_0", "prompt_token_ids": p_ids, "generated_token_ids": g_ids, "finish_reason": "eos"}
    full = torch.tensor([p_ids + g_ids], dtype=torch.long)

    assert verify_backbone_lm_head_parity(base, full) < 1e-6
    assert verify_backbone_lm_head_parity(rl, full) < 1e-6

    with torch.inference_mode():
        logits_rl = rl(full).logits[0]   # [11, V]
        logits_base = base(full).logits[0]  # [11, V]
        # Exact completion alignment: positions t-1 = 3..9 predicting tokens t = 4..10 (len 7)
        dense_kl_vec = kl_div_from_logits_fp32(logits_rl[3:10], logits_base[3:10])
        dense_kl_sum = float(dense_kl_vec.sum().item())
        dense_kl_mean = float(dense_kl_vec.mean().item())

    rl_h, _, _ = capture_hidden_states_per_seq_cpu(rl, [rollout], dev)
    base_h, _, _ = capture_hidden_states_per_seq_cpu(base, [rollout], dev)
    assert rl_h[0].shape == (len(g_ids), 16)

    # Check chunked_lm_head_kl_fp32 across prime & large chunk sizes
    for cs in (1, 2, 3, 5, 7, 256):
        c_sum, _, c_n = chunked_lm_head_kl_fp32(rl_h[0], base_h[0], rl.lm_head, base.lm_head, chunk_size=cs)
        assert c_n == len(g_ids)
        assert abs(c_sum - dense_kl_sum) < 1e-6

        res = evaluate_arm_kl_fp32(base, rl.lm_head, rl_h, [rollout], dev, chunk_size=cs)
        assert res["n_cot_tokens_per_seq"] == [len(g_ids)]
        assert abs(res["macro_kl"] - dense_kl_mean) < 1e-6
        assert abs(res["micro_kl"] - dense_kl_mean) < 1e-6

    # Verify exact boundary alignment: modifying ONLY the last token g_ids[-1] (EOS at index 10)
    # CANNOT change logits at positions 3..9 (causal attention!) -> KL MUST be unchanged!
    rollout_diff_eos = {
        "problem_id": "align_0",
        "prompt_token_ids": p_ids,
        "generated_token_ids": g_ids[:-1] + [88],  # Change only token at index 10
        "finish_reason": "eos",
    }
    rl_h2, _, _ = capture_hidden_states_per_seq_cpu(rl, [rollout_diff_eos], dev)
    res2 = evaluate_arm_kl_fp32(base, rl.lm_head, rl_h2, [rollout_diff_eos], dev, chunk_size=3)
    assert abs(res2["macro_kl"] - dense_kl_mean) < 1e-6

    # Whereas modifying p_ids[-1] (index 3, which predicts the FIRST completion token at index 4) MUST change KL!
    rollout_diff_last_prompt = {
        "problem_id": "align_0",
        "prompt_token_ids": p_ids[:-1] + [88],
        "generated_token_ids": g_ids,
        "finish_reason": "eos",
    }
    rl_h3, _, _ = capture_hidden_states_per_seq_cpu(rl, [rollout_diff_last_prompt], dev)
    res3 = evaluate_arm_kl_fp32(base, rl.lm_head, rl_h3, [rollout_diff_last_prompt], dev, chunk_size=3)
    assert abs(res3["macro_kl"] - dense_kl_mean) > 1e-4

    # P1: Perturbation logging token indices MUST align identically to [p_len - 1 : p_len + g_len - 1]!
    base_ad, rl_ad = MLPAdapter.from_model(base), MLPAdapter.from_model(rl)
    ctx_a = AdditiveResidualMLPTransplantContext(base_ad, rl_ad, "full_mlp_hooked", log_perturbations=True)
    with ctx_a:
        res_p1 = evaluate_arm_kl_fp32(base, rl.lm_head, rl_h, [rollout], dev, chunk_size=3, hook_ctx=ctx_a)
    ctx_b = AdditiveResidualMLPTransplantContext(base_ad, rl_ad, "full_mlp_hooked", log_perturbations=True)
    with ctx_b:
        res_p2 = evaluate_arm_kl_fp32(base, rl.lm_head, rl_h2, [rollout_diff_eos], dev, chunk_size=3, hook_ctx=ctx_b)
    ctx_c = AdditiveResidualMLPTransplantContext(base_ad, rl_ad, "full_mlp_hooked", log_perturbations=True)
    with ctx_c:
        res_p3 = evaluate_arm_kl_fp32(base, rl.lm_head, rl_h3, [rollout_diff_last_prompt], dev, chunk_size=3, hook_ctx=ctx_c)
    # Changing ONLY final EOS (index 10, outside 3..9) MUST NOT alter logged perturbation stats!
    assert (
        res_p1["perturbation_stats"]["macro_mean_post_rmsnorm_write_rms"]
        == pytest.approx(res_p2["perturbation_stats"]["macro_mean_post_rmsnorm_write_rms"], abs=1e-7)
    )
    # Changing p_ids[-1] (index 3, inside 3..9) MUST alter logged perturbation stats!
    assert abs(
        res_p1["perturbation_stats"]["macro_mean_post_rmsnorm_write_rms"]
        - res_p3["perturbation_stats"]["macro_mean_post_rmsnorm_write_rms"]
    ) > 1e-5


# ---------------------------------------------------------------------------
# 10. End-to-End Dry Run: Dev Calibration + All 24 KL Arms + Stats + Shard Hash
# ---------------------------------------------------------------------------

def test_end_to_end_calibration_all_arms_stats_and_shard_guard(tmp_path: Path):
    base, rl = _make_base_and_rl_pair(seed=808, vocab=96, d_model=16, d_mlp=50, n_layers=2, use_post_norm=True)
    base_ad = MLPAdapter.from_model(base)
    rl_ad = MLPAdapter.from_model(rl)
    part = partition_model_state_dict_keys(base, base_ad)
    dev = torch.device("cpu")

    dev_rollouts = [
        {"problem_id": f"train_{i}", "prompt_token_ids": [2 + i, 5 + i, 8 + i], "generated_token_ids": [12 + i, 15 + i, 18 + i, 21 + i, 24 + i, 27 + i], "finish_reason": "eos"}
        for i in range(6)
    ]
    test_rollouts = [
        {"problem_id": f"test_{i}", "prompt_token_ids": [3 + i, 7 + i, 11 + i], "generated_token_ids": [19 + i, 23 + i, 27 + i, 31 + i, 35 + i], "finish_reason": "eos"}
        for i in range(4)
    ]

    # Calibrate strictly on dev_rollouts
    calib = calibrate_dev_parameters_fp32(
        base_model=base, rl_model=rl, base_adapter=base_ad, rl_adapter=rl_ad,
        dev_rollouts=dev_rollouts, device=dev, q_zone2=0.80,
    )
    tau_map = calib["tau_map"]
    assert len(tau_map) == 2
    assert calib["total_dev_cot_tokens"] == 36

    # Verify layer-0 post-RMSNorm calibration accuracy directly on dev_rollouts!
    rl_h_dev, _, _ = capture_hidden_states_per_seq_cpu(rl, dev_rollouts, dev)
    ctx_down = AdditiveResidualMLPTransplantContext(base_ad, rl_ad, "down_only", tau_map=tau_map, log_perturbations=True)
    with ctx_down:
        res_down_dev = evaluate_arm_kl_fp32(base, rl.lm_head, rl_h_dev, dev_rollouts, dev, hook_ctx=ctx_down)

    ctx_gate_pm = AdditiveResidualMLPTransplantContext(
        base_ad, rl_ad, "gate_postnorm_matched", tau_map=tau_map,
        alpha_map=calib["scale_gate_postnorm"], log_perturbations=True,
    )
    with ctx_gate_pm:
        res_gate_pm_dev = evaluate_arm_kl_fp32(base, rl.lm_head, rl_h_dev, dev_rollouts, dev, hook_ctx=ctx_gate_pm)

    # Layer 0 receives identical unperturbed input x_base, so realized post-RMSNorm write MUST match dev target tightly!
    down_l0_rms = res_down_dev["perturbation_stats"]["per_layer"]["0"]["post_rmsnorm_write_rms"]
    gate_pm_l0_rms = res_gate_pm_dev["perturbation_stats"]["per_layer"]["0"]["post_rmsnorm_write_rms"]
    if not calib["postnorm_calib_details"]["0"]["scale_gate_postnorm"]["clamped"]:
        assert abs(gate_pm_l0_rms - down_l0_rms) / max(down_l0_rms, 1e-12) < 1e-4

    # Verify zone2_all_postnorm_matched matches zone1_top7.8 at layer 0 on dev!
    ctx_z1_dev = AdditiveResidualMLPTransplantContext(base_ad, rl_ad, "zone1_top7.8", tau_map=tau_map, log_perturbations=True)
    with ctx_z1_dev:
        res_z1_dev = evaluate_arm_kl_fp32(base, rl.lm_head, rl_h_dev, dev_rollouts, dev, hook_ctx=ctx_z1_dev)
    ctx_z2_pm_dev = AdditiveResidualMLPTransplantContext(
        base_ad, rl_ad, "zone2_all_postnorm_matched", tau_map=tau_map,
        alpha_map=calib["beta_zone2_postnorm"], log_perturbations=True,
    )
    with ctx_z2_pm_dev:
        res_z2_pm_dev = evaluate_arm_kl_fp32(base, rl.lm_head, rl_h_dev, dev_rollouts, dev, hook_ctx=ctx_z2_pm_dev)
    z1_l0_rms = res_z1_dev["perturbation_stats"]["per_layer"]["0"]["post_rmsnorm_write_rms"]
    z2_pm_l0_rms = res_z2_pm_dev["perturbation_stats"]["per_layer"]["0"]["post_rmsnorm_write_rms"]
    if not calib["postnorm_calib_details"]["0"]["beta_zone2_postnorm"]["clamped"]:
        assert abs(z2_pm_l0_rms - z1_l0_rms) / max(z1_l0_rms, 1e-12) < 1e-4

    # Execute ALL 20 hooked KL arm modes on test_rollouts
    rl_h_test, _, _ = capture_hidden_states_per_seq_cpu(rl, test_rollouts, dev)
    base_res = evaluate_arm_kl_fp32(base, rl.lm_head, rl_h_test, test_rollouts, dev)

    static_f1_masks = {}
    for l, idxs in calib["static_top7.8_f1_indices"].items():
        m = torch.zeros(base_ad.d_mlp, dtype=torch.float32)
        m[idxs] = 1.0
        static_f1_masks[l] = m
    static_rand_masks = {}
    for l in range(base_ad.n_layers):
        m = torch.zeros(base_ad.d_mlp, dtype=torch.float32)
        m[deterministic_static_indices(base_ad.d_mlp, calib["k_static"], l, 42)] = 1.0
        static_rand_masks[l] = m

    arm_configs = [
        ("delta_zero_identity", {"rl_adapter": MLPAdapter.from_model(copy.deepcopy(base))}),
        ("mask_zero_identity", {}),
        ("full_mlp_hooked", {}),
        ("zone1_top7.8", {}),
        ("zone1_alpha0.5", {"alpha_map": {0: 0.5, 1: 0.5}}),
        ("zone1_pthin_to_zone2", {"p_thin_map": calib["p_zone1_to_zone2"]}),
        ("zone2_sub7.8_top_band", {}),
        ("zone2_sub7.8_rand", {}),
        ("random_7.8", {}),
        ("zone2_all92.2", {}),
        ("zone2_all_postnorm_matched", {"alpha_map": calib["beta_zone2_postnorm"]}),
        ("random_92.2", {}),
        ("static_top7.8_f1", {"static_mask_map": static_f1_masks}),
        ("static_rand7.8", {"static_mask_map": static_rand_masks}),
        ("gate_only", {}),
        ("up_only", {}),
        ("down_only", {}),
        ("gate_and_down", {}),
        ("gate_postnorm_matched", {"alpha_map": calib["scale_gate_postnorm"]}),
        ("up_postnorm_matched", {"alpha_map": calib["scale_up_postnorm"]}),
    ]
    results: Dict[str, Dict] = {}
    for mode, extra in arm_configs:
        rl_arg = extra.pop("rl_adapter", rl_ad)
        ctx = AdditiveResidualMLPTransplantContext(
            base_ad, rl_arg, arm_mode=mode, tau_map=tau_map, seed=42, log_perturbations=True, **extra  # type: ignore[arg-type]
        )
        with ctx:
            r = evaluate_arm_kl_fp32(base, rl.lm_head, rl_h_test, test_rollouts, dev, chunk_size=3, hook_ctx=ctx)
        assert "perturbation_stats" in r
        assert r["n_kl_truncated"] == 0
        if mode in ("zone2_sub7.8_top_band", "zone2_sub7.8_rand", "zone2_all92.2", "zone2_all_postnorm_matched"):
            assert r["perturbation_stats"]["total_overlap_with_zone1_cot"] == 0
        results[mode] = r

    # Multi-seed aggregation & paired stats
    seed_runs = []
    for sd in (42, 142):
        ctx = AdditiveResidualMLPTransplantContext(base_ad, rl_ad, "random_7.8", tau_map=tau_map, seed=sd)
        with ctx:
            r = evaluate_arm_kl_fp32(base, rl.lm_head, rl_h_test, test_rollouts, dev, hook_ctx=ctx)
        r["seed"] = sd
        seed_runs.append(r)

    agg = aggregate_multiseed_kl_runs(
        seed_runs, base_res["kl_per_seq"], base_res["kl_sum_per_seq"], base_res["n_cot_tokens_per_seq"], n_boot=200
    )
    assert agg["n_seeds"] == 2
    assert agg["macro_kl_minmax"][0] <= agg["macro_kl_mean"] <= agg["macro_kl_minmax"][1]

    boot = compute_kl_bootstrap_stats(
        results["zone1_top7.8"]["kl_per_seq"],
        results["zone1_top7.8"]["kl_sum_per_seq"],
        base_res["n_cot_tokens_per_seq"],
        base_res["kl_per_seq"],
        base_res["kl_sum_per_seq"],
        n_boot=200,
    )
    assert boot["macro_kl_95ci"][0] <= boot["macro_kl"] <= boot["macro_kl_95ci"][1]

    comp = compute_paired_kl_comparison(
        results["zone1_top7.8"]["kl_per_seq"],
        results["zone2_all92.2"]["kl_per_seq"],
        base_res["kl_per_seq"],
        n_boot=200,
    )
    assert 0.0 <= comp["wilcoxon_p"] <= 1.0

    # Wilson CI & Exact McNemar
    lo, hi = wilson_ci(180, 256)
    assert 0.64 < lo < 180 / 256 < hi < 0.76
    mc = exact_mcnemar_test([True, True, True, False, True, False], [False, True, False, False, False, False])
    assert mc["n10_a_only"] == 3 and mc["n01_b_only"] == 0
    assert mc["exact_mcnemar_p"] == pytest.approx(0.25, abs=1e-12)
    b_lo, b_hi = paired_bootstrap_mean_diff_ci([1, 1, 1, 0, 1, 0], [0, 1, 0, 0, 0, 0], n_boot=200)
    assert b_lo <= mc["diff_a_minus_b"] <= b_hi

    # Shard config_hash guard rejects stale cache loudly
    h1 = compute_config_hash({"a": 1, "b": 2})
    h2 = compute_config_hash({"a": 1, "b": 3})
    assert len(h1) == 16 and h1 != h2
    shard_p = tmp_path / f"shard_{h1}.json"
    shard_p.write_text(json.dumps({"config_hash": h1, "val": 123}), encoding="utf-8")
    assert load_shard_verified(shard_p, h1)["val"] == 123
    with pytest.raises(AssertionError, match="Stale or mismatched shard"):
        load_shard_verified(shard_p, h2)


def test_dev_calibration_A_l_matches_bruteforce_and_phase3_precomputed_dw_parity():
    base, rl = _make_base_and_rl_pair(seed=909, vocab=96, d_model=16, d_mlp=32, n_layers=2, use_post_norm=True)
    base_ad, rl_ad = MLPAdapter.from_model(base), MLPAdapter.from_model(rl)
    dev = torch.device("cpu")

    dev_rollouts = [
        {"problem_id": f"train_{i}", "prompt_token_ids": [2 + i, 4 + i, 6 + i], "generated_token_ids": [10 + i, 12 + i, 14 + i, 16 + i], "finish_reason": "eos"}
        for i in range(4)
    ]
    calib = calibrate_dev_parameters_fp32(base, rl, base_ad, rl_ad, dev_rollouts, dev, q_zone2=0.75)

    # Brute-force check of layer-0 A_l = mean_t sum_{j in Z1(t)} ||v_{t,j}||_2^2
    tau0 = calib["tau_map"][0]
    m_b0, m_r0 = base_ad.layers[0].mlp, rl_ad.layers[0].mlp
    wg_b, wu_b, wd_b = m_b0.gate_proj.weight.detach(), m_b0.up_proj.weight.detach(), m_b0.down_proj.weight.detach()
    wg_r, wu_r, wd_r = m_r0.gate_proj.weight.detach(), m_r0.up_proj.weight.detach(), m_r0.down_proj.weight.detach()
    dwd = wd_r - wd_b

    captured_x: List[torch.Tensor] = []
    captured_a_b: List[torch.Tensor] = []

    def _cap_x(_mod, args):
        captured_x.append(args[0].detach().clone())

    def _cap_a(_mod, args):
        captured_a_b.append(args[0].detach().clone())

    hx = m_b0.register_forward_pre_hook(_cap_x)
    ha = m_b0.down_proj.register_forward_pre_hook(_cap_a)
    try:
        with torch.inference_mode():
            for r in dev_rollouts:
                ids = torch.tensor([r["prompt_token_ids"] + r["generated_token_ids"]], dtype=torch.long)
                base(ids)
    finally:
        hx.remove()
        ha.remove()

    A_bf_sum = 0.0
    S_bf_sum = 0.0
    n_cot_bf = 0
    for r, x_full, a_b_full in zip(dev_rollouts, captured_x, captured_a_b):
        p_len = len(r["prompt_token_ids"])
        g_len = len(r["generated_token_ids"])
        cm = build_scored_cot_mask(p_len + g_len, p_len, g_len, dev)
        x_cot = x_full[0, cm, :]  # [G, d_model] at exact scored positions [p_len - 1 : p_len + g_len - 1]
        # Use native full-sequence a_b sliced by cm so boundary thresholding at tau0 is bit-exact!
        a_b = a_b_full[0, cm, :]
        a_r = F.silu(F.linear(x_cot, wg_r)) * F.linear(x_cot, wu_r)
        m_z1 = (a_b.abs() > tau0.unsqueeze(0))
        for t in range(x_cot.shape[0]):
            v_sum = torch.zeros_like(x_cot[0])
            for j in range(a_b.shape[-1]):
                if bool(m_z1[t, j].item()):
                    vj = (a_r[t, j] - a_b[t, j]) * wd_b[:, j] + a_r[t, j] * dwd[:, j]
                    A_bf_sum += float(vj.pow(2).sum().item())
                    v_sum = v_sum + vj
            S_bf_sum += float(v_sum.pow(2).sum().item())
            n_cot_bf += 1

    A_bf = A_bf_sum / n_cot_bf
    S_bf = S_bf_sum / n_cot_bf
    assert calib["quadratic_details"]["0"]["A_l"] == pytest.approx(A_bf, rel=1e-5)
    assert calib["quadratic_details"]["0"]["S_l"] == pytest.approx(S_bf, rel=1e-5)

    # Phase 3 precomputed_dw hook path (batched prefill B=4,T=6 and single-token decode B=4,T=1)
    dw = _precompute_mlp_dw_bf16_gpu(base_ad, rl_ad)
    for shape in ((4, 6), (4, 1)):
        x_batch = torch.randint(2, 90, shape, dtype=torch.long)
        for z_arm in ("zone1_top7.8", "zone2_all92.2"):
            with torch.inference_mode():
                with AdditiveResidualMLPTransplantContext(
                    base_ad, rl_ad, arm_mode=z_arm, tau_map=calib["tau_map"], log_perturbations=False, log_diagnostics=False  # type: ignore[arg-type]
                ):
                    logits_live = base(x_batch).logits
                with AdditiveResidualMLPTransplantContext(
                    base_ad, None, arm_mode=z_arm, tau_map=calib["tau_map"], precomputed_dw=dw, log_perturbations=False, log_diagnostics=False  # type: ignore[arg-type]
                ):
                    logits_pre = base(x_batch).logits
            assert torch.equal(logits_live, logits_pre)


# ---------------------------------------------------------------------------
# 11. Audit Gate 1 P0 & P1 Hardening Tests
# ---------------------------------------------------------------------------

def test_is_numeric_equal_exact_integer_grading():
    # Exact integer comparisons — NEVER accept 10001 == 10000!
    assert is_numeric_equal("10001", "10000") is False
    assert is_numeric_equal(10001, 10000) is False
    assert is_numeric_equal(10001.0, 10000.0) is False
    assert is_numeric_equal("10000", "10000.0") is True
    assert is_numeric_equal("10,000", 10000) is True
    assert is_numeric_equal("$10,000.00", "10000") is True
    assert is_numeric_equal("-42.0", -42) is True
    # Arbitrary-precision huge integers stay exact without float64 rounding collisions
    assert is_numeric_equal("1000000000000000001", "1000000000000000000") is False
    assert is_numeric_equal("1000000000000000001", "1000000000000000001.0") is True
    # Non-integer float tolerance (abs_tol=1e-6, rel_tol=1e-6)
    assert is_numeric_equal(1.0 / 3.0, 0.3333333) is True
    assert is_numeric_equal(0.5, 0.5000001) is True
    assert is_numeric_equal(0.5, 0.5001) is False
    assert is_numeric_equal(10000.5, 10000) is False
    assert is_numeric_equal(None, 42) is False
    assert is_numeric_equal(float("nan"), float("nan")) is False
    assert is_numeric_equal(float("inf"), float("inf")) is False


def test_multilayer_frozen_base_exact_count_matching_32_tokens_and_z2_cap_guard():
    # P0-2: 2-layer multi-layer test verifying layer-1 counts match on 32/32 scored tokens
    # across zone1_top7.8, random_7.8, zone2_sub7.8_rand, zone2_sub7.8_top_band,
    # and complement counts match on 32/32 tokens for zone2_all92.2 and random_92.2!
    base, rl = _make_base_and_rl_pair(seed=1234, vocab=96, d_model=16, d_mlp=64, n_layers=2, use_post_norm=True)
    base_ad, rl_ad = MLPAdapter.from_model(base), MLPAdapter.from_model(rl)
    dev = torch.device("cpu")

    # Verify bitpack/unpack roundtrip on non-multiple-of-8 widths too
    for width in (1, 7, 8, 9, 64, 101):
        raw = torch.rand(5, width) > 0.7
        packed, orig_d = pack_bool_mask_lastdim(raw)
        assert orig_d == width
        assert torch.equal(unpack_bool_mask_lastdim(packed, orig_d), raw)

    # Sequence with P=8 prompt tokens and G=32 scored completion tokens
    rollout = {
        "problem_id": "ml_32tok",
        "prompt_token_ids": [2, 5, 8, 11, 14, 17, 20, 23],
        "generated_token_ids": [int(25 + (i * 3) % 65) for i in range(32)],
        "finish_reason": "eos",
    }
    calib = calibrate_dev_parameters_fp32(base, rl, base_ad, rl_ad, [rollout], dev, q_zone2=0.80)
    tau_map = calib["tau_map"]
    rl_h, _, _ = capture_hidden_states_per_seq_cpu(rl, [rollout], dev)

    # Test BOTH in-RAM cache and forced disk-spill cache (max_ram_bytes=1)
    for max_ram in (4 * 1024 ** 3, 1):
        base_h, frozen_cache, n_tr, _ = capture_base_states_and_frozen_support_fp32(
            base, base_ad, tau_map, [rollout], dev, capture_top_band=True, max_ram_bytes=max_ram
        )
        assert n_tr == 0
        assert frozen_cache.z2_cap_report()["spilled_to_disk"] is (max_ram == 1)

        with frozen_cache:
            # Capture layer-1 MLP inputs under zone1_top7.8 vs random_7.8 to prove upstream layer-0 truly perturbed x_1!
            layer1_inputs: Dict[str, torch.Tensor] = {}
            arm_counts: Dict[str, Dict[int, np.ndarray]] = {}
            arm_results: Dict[str, Dict] = {}

            for mode in (
                "zone1_top7.8",
                "random_7.8",
                "zone2_sub7.8_rand",
                "zone2_sub7.8_top_band",
                "zone2_all92.2",
                "random_92.2",
            ):
                ctx = AdditiveResidualMLPTransplantContext(
                    base_ad, rl_ad, arm_mode=mode, tau_map=tau_map, seed=77, log_perturbations=True  # type: ignore[arg-type]
                )
                l1_cap: List[torch.Tensor] = []

                def _cap_l1(_mod, args):
                    l1_cap.append(args[0].detach().clone())

                h_l1 = base_ad.layers[1].mlp.register_forward_pre_hook(_cap_l1)
                try:
                    with ctx:
                        res = evaluate_arm_kl_fp32(
                            base, rl.lm_head, rl_h, [rollout], dev,
                            chunk_size=8, hook_ctx=ctx, frozen_base_cache=frozen_cache,
                        )
                        arm_counts[mode] = ctx.get_per_token_active_counts()
                finally:
                    h_l1.remove()
                layer1_inputs[mode] = l1_cap[0]
                arm_results[mode] = res

            # Confirm Layer 1 genuinely received DIFFERENT upstream hidden states across arms!
            assert (layer1_inputs["zone1_top7.8"] - layer1_inputs["random_7.8"]).abs().max().item() > 1e-4
            assert (layer1_inputs["zone1_top7.8"] - layer1_inputs["zone2_sub7.8_rand"]).abs().max().item() > 1e-4

            # Exact 32/32 token count match on BOTH layer 0 AND layer 1 (and non-trivial varying k_t)!
            for lyr in (0, 1):
                z1_k = arm_counts["zone1_top7.8"][lyr]
                assert z1_k.shape == (32,)
                assert int(z1_k.sum()) > 0 and len(set(z1_k.tolist())) > 1
                assert np.array_equal(arm_counts["random_7.8"][lyr], z1_k)
                assert np.array_equal(arm_counts["zone2_sub7.8_rand"][lyr], z1_k)
                assert np.array_equal(arm_counts["zone2_sub7.8_top_band"][lyr], z1_k)
                assert np.array_equal(arm_counts["zone2_all92.2"][lyr], 64 - z1_k)
                assert np.array_equal(arm_counts["random_92.2"][lyr], 64 - z1_k)

            # Verify exact cross-arm SHA-256 digests and strict zero overlap with frozen Zone 1
            ref_sha = arm_results["zone1_top7.8"]["perturbation_stats"]["per_token_k_sha256"]
            comp_sha = arm_results["zone1_top7.8"]["perturbation_stats"]["per_token_complement_k_sha256"]
            for m_same in ("random_7.8", "zone2_sub7.8_rand", "zone2_sub7.8_top_band"):
                assert arm_results[m_same]["perturbation_stats"]["per_token_k_sha256"] == ref_sha
            for m_comp in ("zone2_all92.2", "random_92.2"):
                assert arm_results[m_comp]["perturbation_stats"]["per_token_k_sha256"] == comp_sha
            for m_z2 in ("zone2_sub7.8_rand", "zone2_sub7.8_top_band", "zone2_all92.2"):
                assert arm_results[m_z2]["perturbation_stats"]["total_overlap_with_zone1_cot"] == 0

    # Guard on :967 when k_t > n_zone2_avail: must raise loudly by default rather than silently capping!
    a_over = torch.zeros(1, 4, 20, dtype=torch.float32)
    tau_small = torch.full((20,), 1.0, dtype=torch.float32)
    a_over[0, 2, :12] = 2.0  # Token 2 has k_t = 12 > n_zone2_avail = 8 (shortfall = 4)
    with pytest.raises(ValueError, match="Zone-2 count shortfall"):
        build_exact_count_zone_mask_fp32(a_over, tau_small, "zone2_sub7.8_top_band", layer_idx=0)
    with pytest.raises(ValueError, match="Zone-2 count shortfall"):
        build_exact_count_zone_mask_fp32(a_over, tau_small, "zone2_sub7.8_rand", problem_id="p_over", layer_idx=0, seed=1)

    # Even with allow_z2_cap=True, scored tokens in strict_mask MUST still raise ValueError!
    strict_scored = torch.tensor([False, False, True, True], dtype=torch.bool)
    with pytest.raises(ValueError, match="SCORED tokens"):
        build_exact_count_zone_mask_fp32(
            a_over, tau_small, "zone2_sub7.8_top_band", allow_z2_cap=True, strict_mask=strict_scored
        )
    # Non-strict prompt token shortfall with allow_z2_cap=True logs & reports exact shortfall
    strict_prompt_only = torch.tensor([False, False, False, True], dtype=torch.bool)
    m_cap, st_cap = build_exact_count_zone_mask_fp32(
        a_over, tau_small, "zone2_sub7.8_top_band", allow_z2_cap=True, strict_mask=strict_prompt_only
    )
    assert st_cap["n_tokens_z2_capped"] == 1
    assert st_cap["z2_cap_total_shortfall"] == 4
    assert st_cap["z2_cap_max_shortfall"] == 4
    assert st_cap["overlap_with_zone1"] == 0
    assert int(m_cap[0, 2].sum().item()) == 8


def test_non_mlp_only_measures_real_post_rmsnorm_write_delta():
    # P0-5: non_mlp_only MUST measure real ||rl_norm(y_base) - base_norm(y_base)||_2 (nonzero!)
    base, rl = _make_base_and_rl_pair(seed=515, vocab=96, d_model=16, d_mlp=32, n_layers=2, use_post_norm=True)
    base_ad = MLPAdapter.from_model(base)
    part = partition_model_state_dict_keys(base, base_ad)
    dev = torch.device("cpu")

    rollouts = [
        {"problem_id": "nm_0", "prompt_token_ids": [2, 6, 10], "generated_token_ids": [14, 18, 22, 26, 30], "finish_reason": "eos"},
        {"problem_id": "nm_1", "prompt_token_ids": [3, 7, 11, 15], "generated_token_ids": [19, 23, 27, 31], "finish_reason": "eos"},
    ]
    rl_h, _, _ = capture_hidden_states_per_seq_cpu(rl, rollouts, dev)

    # Keep untouched clone of Base layer-0 post_feedforward_layernorm for exact manual verification
    orig_base_pn0 = copy.deepcopy(base.model.layers[0].post_feedforward_layernorm)
    rl_pn0 = copy.deepcopy(rl.model.layers[0].post_feedforward_layernorm)

    # Snapshot BEFORE StateDictSwapContext mutates base!
    norm_ctx = PostFeedforwardNormDeltaContext(base_ad, source_label="non_mlp_only_post_feedforward_layernorm_delta")
    captured_y0: List[torch.Tensor] = []

    def _cap_y0(_mod, inp, _out):
        captured_y0.append(inp[0].detach().clone())

    with StateDictSwapContext(base, rl, part["non_mlp_keys"], verify_restore=True):
        h0 = base.model.layers[0].post_feedforward_layernorm.register_forward_hook(_cap_y0)
        try:
            with norm_ctx:
                res_nm = evaluate_arm_kl_fp32(
                    base, rl.lm_head, rl_h, rollouts, dev, chunk_size=4, hook_ctx=norm_ctx
                )
        finally:
            h0.remove()

    ps = res_nm["perturbation_stats"]
    assert ps["macro_mean_pre_norm_dy_rms"] == 0.0
    assert ps["macro_mean_post_rmsnorm_write_rms"] > 1e-4

    # Manual exact calculation on Layer 0 scored tokens [p_len - 1 : p_len + g_len - 1]
    manual_l2s = []
    for r, y0_full in zip(rollouts, captured_y0):
        p_len = len(r["prompt_token_ids"])
        g_len = len(r["generated_token_ids"])
        cm = build_scored_cot_mask(p_len + g_len, p_len, g_len, dev)
        y_cot = y0_full[0, cm, :].to(torch.float32)
        z_rl = apply_post_norm_fp32(rl_pn0, y_cot)
        z_base = apply_post_norm_fp32(orig_base_pn0, y_cot)
        manual_l2s.append(torch.linalg.norm(z_rl - z_base, dim=-1).numpy().astype(np.float64))
    all_l2 = np.concatenate(manual_l2s)
    expected_rms = float(math.sqrt(float(np.mean(all_l2 ** 2))))
    expected_med = float(np.median(all_l2))
    assert ps["per_layer"]["0"]["post_rmsnorm_write_rms"] == pytest.approx(expected_rms, rel=1e-6, abs=1e-7)
    assert ps["per_layer"]["0"]["post_rmsnorm_write_median"] == pytest.approx(expected_med, rel=1e-6, abs=1e-7)

    # Contrast: attn_only does NOT swap post_feedforward_layernorm -> exact 0.0 post-RMSNorm delta!
    attn_ctx = PostFeedforwardNormDeltaContext(base_ad, source_label="attn_only_post_feedforward_layernorm_delta")
    with StateDictSwapContext(base, rl, part["attn_keys"], verify_restore=True):
        with attn_ctx:
            res_attn = evaluate_arm_kl_fp32(
                base, rl.lm_head, rl_h, rollouts, dev, chunk_size=4, hook_ctx=attn_ctx
            )
    assert res_attn["perturbation_stats"]["macro_mean_post_rmsnorm_write_rms"] == 0.0


def test_log_diagnostics_false_disables_gpu_sync_item_calls(monkeypatch):
    # P1: log_diagnostics=False skips .item() GPU-syncing diagnostics in Phase 3 decode
    torch.manual_seed(616)
    a = torch.randn(4, 1, 48, dtype=torch.float32)
    tau = torch.full((48,), 1.1, dtype=torch.float32)
    m_z1_ref, _ = build_exact_count_zone_mask_fp32(a, tau, "zone1_top7.8", log_diagnostics=True)
    m_z2_ref, _ = build_exact_count_zone_mask_fp32(a, tau, "zone2_all92.2", log_diagnostics=True)

    base, rl = _make_base_and_rl_pair(seed=617, vocab=96, d_model=16, d_mlp=32, n_layers=2)
    base_ad, rl_ad = MLPAdapter.from_model(base), MLPAdapter.from_model(rl)
    dw = _precompute_mlp_dw_bf16_gpu(base_ad, rl_ad)
    tau_map = {l: torch.full((32,), 0.8) for l in range(2)}
    x_step = torch.randint(2, 90, (4, 1), dtype=torch.long)

    def _forbid_item(self):
        raise AssertionError("Unexpected Tensor.item() sync call when log_diagnostics=False!")

    monkeypatch.setattr(torch.Tensor, "item", _forbid_item)
    m_z1_fast, stats_z1 = build_exact_count_zone_mask_fp32(a, tau, "zone1_top7.8", log_diagnostics=False)
    m_z2_fast, stats_z2 = build_exact_count_zone_mask_fp32(a, tau, "zone2_all92.2", log_diagnostics=False)
    assert stats_z1 == {} and stats_z2 == {}
    assert torch.equal(m_z1_fast, m_z1_ref)
    assert torch.equal(m_z2_fast, m_z2_ref)

    with torch.inference_mode():
        for z_arm in ("zone1_top7.8", "zone2_all92.2"):
            ctx = AdditiveResidualMLPTransplantContext(
                base_ad, None, arm_mode=z_arm, tau_map=tau_map, precomputed_dw=dw,  # type: ignore[arg-type]
                log_perturbations=False, log_diagnostics=False,
            )
            with ctx:
                out = base(x_step).logits
            assert out.shape == (4, 1, 96)


def test_smoke_output_paths_and_config_hash_pinning(tmp_path: Path):
    # P1: smoke runs MUST write distinct CoT/pilot/final filenames and NEVER overwrite full outputs!
    p_full = resolve_output_paths(tmp_path, "0123456789abcdef", smoke=False)
    p_smoke = resolve_output_paths(tmp_path, "0123456789abcdef", smoke=True)
    assert p_full["clean_cot_path"].name == "v5_2_e3_clean_cot_rollouts.json"
    assert p_smoke["clean_cot_path"].name == "v5_2_e3_clean_cot_rollouts_smoke.json"
    assert p_full["final_path"] != p_smoke["final_path"]
    assert p_full["pilot_out"] != p_smoke["pilot_out"]

    # P1: resolved HF SHAs & n_boot MUST be included in config_hash and pinning
    assert resolve_pinned_revision({"repo_id": "r", "resolved_commit_sha": "abc123def"}, "main") == "abc123def"
    assert resolve_pinned_revision({"repo_id": "r", "resolved_commit_sha": "unknown"}, "main") == "main"

    base_cfg = build_run_config_dict(
        base_repo="org/base",
        base_rev="sha_base_1",
        base_resolved_commit_sha="sha_base_1",
        rl_repo="org/rl",
        rl_rev="sha_rl_1",
        rl_resolved_commit_sha="sha_rl_1",
        n_dev=32,
        dev_seed=12345,
        n_kl=128,
        n_pass=256,
        test_seed=42,
        max_new_tokens=2048,
        gen_batch_size=8,
        k_seeds=3,
        kl_chunk_size=256,
        n_boot=10000,
        smoke=False,
    )
    h_base = compute_config_hash(base_cfg)
    h_diff_boot = compute_config_hash({**base_cfg, "n_boot": 5000})
    h_diff_base_sha = compute_config_hash({**base_cfg, "base_resolved_commit_sha": "sha_base_2"})
    h_diff_rl_sha = compute_config_hash({**base_cfg, "rl_resolved_commit_sha": "sha_rl_2"})
    assert len({h_base, h_diff_boot, h_diff_base_sha, h_diff_rl_sha}) == 4


def test_phase_isolation_weakref_cleanup_and_pilot_gate_ordering(tmp_path: Path):
    # P0-1 & P1: Prove via weakref.ref that EVERY model loaded in Phase 1, Phase 2, and Phase 3
    # has ref() is None after phase cleanup, AND that Phase 1 enforces all 4 pilot gates BEFORE
    # generating any test rollouts!
    class _PhaseMockTok:
        def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
            return [4, 7, 10]

        def decode(self, ids: List[int], skip_special_tokens: bool = False) -> str:
            if 51 in ids:
                return "Step 1.\nAnswer: 42<|endoftext|>"
            if 52 in ids:
                return "Step 1.\nAnswer: 0<|endoftext|>"
            return "Runaway output without answer"

    class _PhaseMockGenModel(nn.Module):
        def __init__(self, tok_id: int, emit_eos: bool = True):
            super().__init__()
            self.config = SimpleNamespace(use_cache=False, eos_token_id=OFFICIAL_EOS_TOKEN_ID)
            self.generation_config = SimpleNamespace(use_cache=False)
            self.tok_id = int(tok_id)
            self.emit_eos = bool(emit_eos)

        def generate(self, input_ids, attention_mask, max_new_tokens, do_sample, use_cache, eos_token_id, pad_token_id):
            bsz = input_ids.shape[0]
            row = [self.tok_id, eos_token_id] if self.emit_eos else [self.tok_id, self.tok_id]
            gen = torch.tensor([row for _ in range(bsz)], dtype=torch.long, device=input_ids.device)
            return torch.cat([input_ids, gen], dim=1)

    dev_probs = [{"problem_id": f"train_{i}", "dataset_index": i, "gold": 42.0} for i in range(4)]
    dev_prompts = ["q"] * 4
    pass_probs = [{"problem_id": f"test_{i}", "dataset_index": i, "gold": 42.0} for i in range(4)]
    pass_prompts = ["q"] * 4
    dev = torch.device("cpu")
    tok = _PhaseMockTok()

    # Sub-test A: Pilot gate FAILS -> exits immediately BEFORE any test decode, and refs are None!
    fail_refs: List[weakref.ref] = []
    fail_loads: List[str] = []

    def _failing_loader(repo_id, revision, device, dtype):
        fail_loads.append(repo_id)
        # Both RL and Base emit wrong answer (52 -> 0 != 42), so pilot_rl_pass <= pilot_base_pass!
        m = _PhaseMockGenModel(tok_id=52, emit_eos=True)
        fail_refs.append(weakref.ref(m))
        return m

    with pytest.raises(AssertionError, match="pilot_rl_pass"):
        _run_phase1_dev_pilot_and_test_bf16(
            dev_data=None,
            pass_data={"config_hash": "hfail", "arms": {}},
            shard_dev=tmp_path / "fail_dev.json",
            shard_pass=tmp_path / "fail_pass.json",
            config_hash="hfail",
            rl_repo="rl",
            rl_rev="r1",
            base_repo="base",
            base_rev="b1",
            rl_tokenizer=tok,
            dev_problems=dev_probs,
            dev_prompts=dev_prompts,
            pass_problems=pass_probs,
            pass_prompts=pass_prompts,
            device=dev,
            decode_dtype=torch.float32,
            max_new_tokens=4,
            gen_batch_size=2,
            pilot_only=False,
            model_loader=_failing_loader,
        )
    cleanup_gpu_memory()
    # ONLY dev models loaded (2 loads: RL dev + Base dev), ZERO test rollouts generated!
    assert fail_loads == ["rl", "base"]
    assert not (tmp_path / "fail_pass.json").exists()
    assert all(r() is None for r in fail_refs)

    # Sub-test B: Pilot gate PASSES -> RL dev freed BEFORE Base dev loads, all Phase 1 refs None!
    p1_refs: List[weakref.ref] = []
    p1_loads: List[str] = []

    def _passing_p1_loader(repo_id, revision, device, dtype):
        # Every previously loaded Phase 1 model MUST already be collected before next model loads!
        for prev_ref in p1_refs:
            assert prev_ref() is None, "Previous Phase 1 model leaked into VRAM before next load!"
        p1_loads.append(repo_id)
        m = _PhaseMockGenModel(tok_id=51 if repo_id == "rl" else 52, emit_eos=True)
        p1_refs.append(weakref.ref(m))
        return m

    dev_data, pass_data, gate_rep = _run_phase1_dev_pilot_and_test_bf16(
        dev_data=None,
        pass_data={"config_hash": "hpass", "arms": {}},
        shard_dev=tmp_path / "p1_dev.json",
        shard_pass=tmp_path / "p1_pass.json",
        config_hash="hpass",
        rl_repo="rl",
        rl_rev="r1",
        base_repo="base",
        base_rev="b1",
        rl_tokenizer=tok,
        dev_problems=dev_probs,
        dev_prompts=dev_prompts,
        pass_problems=pass_probs,
        pass_prompts=pass_prompts,
        device=dev,
        decode_dtype=torch.float32,
        max_new_tokens=4,
        gen_batch_size=2,
        pilot_only=False,
        model_loader=_passing_p1_loader,
    )
    cleanup_gpu_memory()
    assert p1_loads == ["rl", "base", "rl", "base"]
    assert all(gate_rep["gates"].values())
    assert all(r() is None for r in p1_refs)

    # Sub-test C: Phase 2 (pure fp32) -> ALL 24 KL arms + BOTH fp32 model refs are None after exit!
    p2_refs: List[weakref.ref] = []

    def _p2_loader(repo_id, revision, device, dtype):
        b_m, r_m = _make_base_and_rl_pair(seed=1717, vocab=96, d_model=16, d_mlp=40, n_layers=2, use_post_norm=True)
        chosen = b_m if repo_id == "base" else r_m
        p2_refs.append(weakref.ref(chosen))
        return chosen

    p2_dev_rollouts = [
        {
            "problem_id": f"train_{i}",
            "prompt_token_ids": [2 + i, 5 + i, 8 + i],
            "generated_token_ids": [12 + i, 15 + i, 18 + i, 21 + i, 24 + i, 27 + i],
            "finish_reason": "eos",
        }
        for i in range(8)
    ]
    p2_kl_rollouts = [
        {"problem_id": f"test_{i}", "prompt_token_ids": [3 + i, 7 + i, 11 + i], "generated_token_ids": [19 + i, 23 + i, 27 + i, 31 + i], "finish_reason": "eos"}
        for i in range(3)
    ]
    shard_calib_pt = tmp_path / "p2_calib.pt"
    calib_json, kl_data = _run_phase2_fp32_calib_and_kl(
        calib_json=None,
        kl_data={"config_hash": "hp2", "arms": {}, "checks": {}},
        shard_calib_json=tmp_path / "p2_calib.json",
        shard_calib_pt=shard_calib_pt,
        shard_kl=tmp_path / "p2_kl.json",
        config_hash="hp2",
        base_repo="base",
        base_rev="b1",
        rl_repo="rl",
        rl_rev="r1",
        dev_rollouts=p2_dev_rollouts,
        rl_kl_rollouts=p2_kl_rollouts,
        device=dev,
        seed_list=[42, 142],
        test_seed=42,
        kl_chunk_size=4,
        n_boot=100,
        force=True,
        q_zone2=0.922,
        model_loader=_p2_loader,
    )
    cleanup_gpu_memory()
    assert len(p2_refs) == 2
    assert all(r() is None for r in p2_refs), "Phase 2 fp32 model reference leaked after phase exit!"
    assert len(kl_data["arms"]) == 24
    assert kl_data["checks"]["exact_cross_arm_per_token_kt_match"]["passed"] is True
    assert kl_data["arms"]["non_mlp_only"]["perturbation_stats"]["macro_mean_post_rmsnorm_write_rms"] > 1e-4
    assert kl_data["arms"]["attn_only"]["perturbation_stats"]["macro_mean_post_rmsnorm_write_rms"] == 0.0

    # Sub-test D: Phase 3 (bf16 headline decode) -> rl_bf16 freed BEFORE zone decode, BOTH bf16 refs None after exit!
    p3_refs: List[weakref.ref] = []
    rl_freed_before_zone_decode: List[bool] = []

    class _Phase3TinyGen(_TinyOLMo3ForCausalLM):
        def generate(self, input_ids, attention_mask, max_new_tokens, do_sample, use_cache, eos_token_id, pad_token_id):
            # Run a real forward pass through layers (triggering hooks!) then emit EOS
            _ = self.forward(input_ids, use_cache=False)
            if len(p3_refs) == 2 and p3_refs[1]() is None:
                rl_freed_before_zone_decode.append(True)
            bsz = input_ids.shape[0]
            gen = torch.tensor([[51, eos_token_id] for _ in range(bsz)], dtype=torch.long, device=input_ids.device)
            return torch.cat([input_ids, gen], dim=1)

    def _p3_loader(repo_id, revision, device, dtype):
        torch.manual_seed(1717)
        m = _Phase3TinyGen(vocab=96, d_model=16, d_mlp=40, n_layers=2, use_post_norm=True).eval()
        if repo_id == "rl":
            with torch.no_grad():
                for p in m.parameters():
                    p.add_(0.05)
        p3_refs.append(weakref.ref(m))
        return m

    loaded_pt = torch.load(shard_calib_pt, map_location="cpu", weights_only=True)
    tau_map_p3 = {int(l): t.to(torch.float32) for l, t in loaded_pt["tau_map"].items()}
    pass_data_p3 = _run_phase3_headline_pass1_bf16(
        pass_data=pass_data,
        shard_pass=tmp_path / "p3_pass.json",
        base_repo="base",
        base_rev="b1",
        rl_repo="rl",
        rl_rev="r1",
        rl_tokenizer=tok,
        pass_problems=pass_probs,
        pass_prompts=pass_prompts,
        tau_map=tau_map_p3,
        device=dev,
        decode_dtype=torch.float32,
        max_new_tokens=4,
        gen_batch_size=2,
        model_loader=_p3_loader,
    )
    cleanup_gpu_memory()
    assert len(p3_refs) == 2
    assert len(rl_freed_before_zone_decode) > 0, "rl_bf16 should be collected before Phase 3 zone decode!"
    assert all(r() is None for r in p3_refs), "Phase 3 bf16 model reference leaked after phase exit!"
    assert set(pass_data_p3["arms"].keys()) == {
        "base",
        "rl_zero_math",
        "full_mlp_weight_swap",
        "non_mlp_only",
        "zone1_top7.8",
        "zone2_all92.2",
    }

