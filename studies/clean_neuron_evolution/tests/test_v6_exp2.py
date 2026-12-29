"""Comprehensive CPU unit tests for V6-Exp2 (`v6_exp2_olmo2_replication_and_capability.py`).

Tests every Audit Gate 0 requirement on CPU with a synthetic 2-layer Post-RMSNorm SwiGLU
OLMo-2-style model (`d_model=16, d_ff=32, vocab=64`):
  1. Pinned OLMo-2-1124-7B SHAs & architecture constants.
  2. Exact contamination-free disjointness of `dev` `[1287:1319]`, `kl` `[0:128]`, and `pass`
     `[0:1287]` (`dev ∩ pass == ∅`), plus V5.2 `v5_2_e3_clean_cot_rollouts.json` SHA-256 parity.
  3. `use_cache=False` override & restore guard (`UseCacheOverrideContext`) under normal & error exit,
     plus `max_position_embeddings` context-limit guard.
  4. Exact multi-EOS `[100257, 100265]` truncation, cap-hit detection, special-token verification,
     identical cross-checkpoint prompt tokenization, and incremental batch checkpoint resume.
  5. Right-padded batching vs `bs=1` parity gate, `InterpolatedStateDictSwapContext`, and rotated
     algebraic gates (`M=I`, `M=0`, partition additivity) in `fp32`.
  6. Full synthetic Stage 1B (all 20 arms) & Stage 1C (all 11 arms) with common clean-Parent
     eligibility, bounded 2-stage coupled dev calibration, dual-component write logging,
     nonlinear SwiGLU `weight_interp` vs `output_scale`, and dependency-hashed cache rejection.
  7. Exact Stage 1D 4-cell `{frozen, live} x {fp32, bf16}` estimand & precision bridge verifying
     `layer0_hamming == 0.0` (frozen == live on layer 0), quantifying `layer1_hamming > 0.0`,
     and verifying the `rot(M=1)` algebraic identity gate in `bf16`.
  8. Pre-registered behavioral validity gate (`donor_margin_ci95_lo <= 0.05` or `cap_hit > 0.03`
     triggers `donor_gate_failed_does_not_count`!), exact McNemar & paired bootstrap comparisons,
     Stage 2A/2B smoke execution, and CLI argument parsing.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from studies.clean_neuron_evolution.lib.mlp_adapter import MLPAdapter
from studies.clean_neuron_evolution.v6_physics.v6_common import (
    atomic_write_json,
    compute_dependency_fingerprint,
    exact_mcnemar_pvalue,
    load_verified_cache,
)
from studies.clean_neuron_evolution.v6_physics.v6_exp2_olmo2_replication_and_capability import (
    DEFAULT_MAX_NEW_TOKENS,
    OLMO2_CHECKPOINTS,
    OLMO2_EOS_TOKEN_IDS,
    OLMO2_MAX_POSITION_EMBEDDINGS,
    OLMO2_PAD_TOKEN_ID,
    STAGE1AB_ARMS,
    STAGE1C_ARMS,
    STAGE1D_ARMS,
    STAGE2A_ARMS,
    STAGE2B_ARMS,
    FrozenParentSeqSupport,
    InterpolatedStateDictSwapContext,
    StateDictSwapContext,
    UnifiedV6TransplantContext,
    UseCacheOverrideContext,
    aggregate_rotated_seed_arms,
    atomic_save_verified_calib_pt,
    build_disjoint_gsm8k_test_splits,
    build_layer_rotations_fp32,
    build_scored_cot_mask,
    build_stage1_comparisons_and_verdicts,
    evaluate_behavioral_validity_and_comparisons,
    evaluate_gsm8k_greedy_checkpointed,
    evaluate_rotated_basis_verdict,
    extract_final_hidden_states_batched_fp32,
    load_verified_calib_pt,
    pack_bool_mask_lastdim,
    paired_closure_comparison,
    parse_args,
    parse_stages_arg,
    partition_model_state_dict_keys,
    precompute_mlp_dw_for_decode,
    render_neutral_zero_shot_prompt,
    render_tulu3_chat_prompt,
    resolve_and_verify_olmo2_special_tokens,
    run_batched_vs_bs1_parity_gate,
    run_kl_transition_stage,
    run_stage1d_estimand_and_precision_bridge,
    run_stage2a_full_gsm8k_behavioral,
    run_stage2b_neutral_prompt_diagnostic,
    truncate_at_first_eos,
    verify_identical_prompt_tokenization,
    verify_rotated_basis_algebraic_gates,
)


# ---------------------------------------------------------------------------
# Tiny 2-Layer Synthetic OLMo-2-Style Post-RMSNorm SwiGLU Model (d=16, d_ff=32, V=64)
# ---------------------------------------------------------------------------

class _TinyRMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x32 = x.to(torch.float32)
        inv = torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + self.variance_epsilon)
        return (x32 * inv * self.weight.to(torch.float32)).to(x.dtype)


class _TinyAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int = 2):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.q_norm = _TinyRMSNorm(d_model)
        self.k_norm = _TinyRMSNorm(d_model)

    def forward(self, x: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        b, t, d = x.shape
        q = self.q_norm(self.q_proj(x)).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_norm(self.k_proj(x)).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        causal = torch.triu(torch.ones(t, t, device=x.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(causal.unsqueeze(0).unsqueeze(0), float("-inf"))
        if attention_mask is not None:
            # Mask pad keys; keep self-position finite so pad query rows never produce NaN
            key_pad = (attention_mask == 0).unsqueeze(1).unsqueeze(2)  # [B, 1, 1, T]
            eye = torch.eye(t, device=x.device, dtype=torch.bool).unsqueeze(0).unsqueeze(0)
            scores = scores.masked_fill(key_pad & (~eye), float("-inf"))
        attn = F.softmax(scores.to(torch.float32), dim=-1).to(x.dtype)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(b, t, d)
        return self.o_proj(out)


class _TinySwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class _TinyOLMo2Layer(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.self_attn = _TinyAttention(d_model, n_heads=2)
        self.post_attention_layernorm = _TinyRMSNorm(d_model)
        self.mlp = _TinySwiGLU(d_model, d_ff)
        self.post_feedforward_layernorm = _TinyRMSNorm(d_model)

    def forward(self, x: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = x + self.post_attention_layernorm(self.self_attn(x, attention_mask=attention_mask))
        x = x + self.post_feedforward_layernorm(self.mlp(x))
        return x


class _TinyOLMo2Backbone(nn.Module):
    def __init__(self, vocab: int, d_model: int, d_ff: int, n_layers: int):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, d_model)
        self.layers = nn.ModuleList([_TinyOLMo2Layer(d_model, d_ff) for _ in range(n_layers)])
        self.norm = _TinyRMSNorm(d_model)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        use_cache: bool = False,
    ):
        del use_cache
        h = self.embed_tokens(input_ids)
        for layer in self.layers:
            h = layer(h, attention_mask=attention_mask)
        return SimpleNamespace(last_hidden_state=self.norm(h))


class _TinyOLMo2ForCausalLM(nn.Module):
    """Synthetic 2-layer Post-RMSNorm SwiGLU OLMo-2 model supporting greedy `generate`."""

    def __init__(
        self,
        vocab: int = 64,
        d_model: int = 16,
        d_ff: int = 32,
        n_layers: int = 2,
        max_position_embeddings: int = 128,
        use_cache: bool = False,
    ):
        super().__init__()
        self.config = SimpleNamespace(
            model_type="olmo2",
            vocab_size=vocab,
            max_position_embeddings=max_position_embeddings,
            use_cache=use_cache,
            eos_token_id=62,
            pad_token_id=63,
        )
        self.generation_config = SimpleNamespace(use_cache=use_cache)
        self.model = _TinyOLMo2Backbone(vocab, d_model, d_ff, n_layers)
        self.lm_head = nn.Linear(d_model, vocab, bias=False)
        self.seen_use_cache_during_generate: List[Tuple[Any, Any]] = []

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        use_cache: bool = False,
    ):
        h = self.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=use_cache).last_hidden_state
        return SimpleNamespace(logits=self.lm_head(h))

    @torch.inference_mode()
    def generate(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        max_new_tokens: int = 8,
        do_sample: bool = False,
        use_cache: bool = True,
        eos_token_id: Any = 62,
        pad_token_id: int = 63,
    ) -> torch.Tensor:
        del do_sample
        self.seen_use_cache_during_generate.append((self.config.use_cache, self.generation_config.use_cache))
        assert self.config.use_cache is True, "Expected config.use_cache == True inside generate!"
        assert self.generation_config.use_cache is True, "Expected generation_config.use_cache == True inside generate!"
        eos_set = set(eos_token_id) if isinstance(eos_token_id, (list, tuple)) else {int(eos_token_id)}
        cur_ids = input_ids.clone()
        cur_mask = attention_mask.clone() if attention_mask is not None else torch.ones_like(cur_ids)
        finished = torch.zeros(cur_ids.shape[0], dtype=torch.bool, device=cur_ids.device)
        for _ in range(int(max_new_tokens)):
            logits = self.forward(cur_ids, attention_mask=cur_mask, use_cache=use_cache).logits
            next_tok = torch.argmax(logits[:, -1, :], dim=-1)
            next_tok = torch.where(finished, torch.full_like(next_tok, int(pad_token_id)), next_tok)
            cur_ids = torch.cat([cur_ids, next_tok.unsqueeze(1)], dim=1)
            cur_mask = torch.cat([cur_mask, (~finished).long().unsqueeze(1)], dim=1)
            for b in range(cur_ids.shape[0]):
                if int(next_tok[b].item()) in eos_set:
                    finished[b] = True
            if bool(finished.all().item()):
                break
        return cur_ids


class _TinyTokenizer:
    """Deterministic tiny tokenizer with vocab=64 (pad=63, eos=[61, 62])."""

    def __init__(self, eos_ids: Sequence[int] = (61, 62), pad_id: int = 63):
        self.eos_token_id = int(eos_ids[0])
        self.eos_ids = list(eos_ids)
        self.pad_token_id = int(pad_id)
        self.vocab_size = 64

    def apply_chat_template(self, messages, tokenize: bool = False, add_generation_prompt: bool = True) -> str:
        assert tokenize is False and add_generation_prompt is True
        return f"<|user|>\n{messages[0]['content']}\n<|assistant|>\n"

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        assert add_special_tokens is False
        # Deterministic short prompt token sequence (5..9 tokens in [1..55])
        n_tok = 5 + (sum(ord(c) for c in text) % 5)
        return [1 + ((ord(text[i % len(text)]) + 7 * i) % 55) for i in range(n_tok)]

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        del skip_special_tokens
        if not ids:
            return ""
        # Deterministic numeric output for end-to-end synthetic stage tests
        val = int(ids[0]) % 5
        return f"Step 1.\nAnswer: {val}"


def _make_synthetic_olmo2_pair(seed: int = 7, d_model: int = 16, d_ff: int = 32, vocab: int = 64):
    torch.manual_seed(seed)
    parent = _TinyOLMo2ForCausalLM(vocab=vocab, d_model=d_model, d_ff=d_ff, n_layers=2, use_cache=False).eval()
    with torch.no_grad():
        for l in range(2):
            parent.model.layers[l].post_feedforward_layernorm.weight.copy_(0.6 + 0.8 * torch.rand(d_model))
    donor = copy.deepcopy(parent).eval()
    with torch.no_grad():
        for name, p in donor.named_parameters():
            if "mlp." in name:
                p.add_(0.22 * torch.randn_like(p))
            else:
                p.add_(0.04 * torch.randn_like(p))
    return parent, donor


def _make_synthetic_rollouts(n: int, vocab: int = 64, seed: int = 11) -> List[Dict[str, Any]]:
    rng = np.random.default_rng(seed)
    out: List[Dict[str, Any]] = []
    for i in range(n):
        p_len = int(rng.integers(5, 10))
        g_len = int(rng.integers(8, 16))
        p_ids = rng.integers(1, min(55, vocab - 3), size=p_len).tolist()
        g_ids = rng.integers(1, min(55, vocab - 3), size=g_len).tolist()
        out.append({
            "problem_id": f"test_{i}",
            "dataset_index": i,
            "prompt_token_ids": [int(t) for t in p_ids],
            "generated_token_ids": [int(t) for t in g_ids],
            "gold": float(i % 5),
        })
    return out


# ---------------------------------------------------------------------------
# 1. Pinned Checkpoints & Architecture Constants
# ---------------------------------------------------------------------------

def test_pinned_olmo2_checkpoints_and_constants() -> None:
    assert OLMO2_CHECKPOINTS["base"]["revision"] == "7df9a82518afdecae4e8c026b27adccc8c1f0032"
    assert OLMO2_CHECKPOINTS["sft"]["revision"] == "1de02c0175118a9de5854aec80a1f970e701e928"
    assert OLMO2_CHECKPOINTS["dpo"]["revision"] == "e34ea60adff2e575f4fe7569eaffd1b28509b6fd"
    assert OLMO2_CHECKPOINTS["instruct"]["revision"] == "470b1fba1ae01581f270116362ee4aa1b97f4c84"
    for info in OLMO2_CHECKPOINTS.values():
        assert len(info["revision"]) == 40
    assert OLMO2_MAX_POSITION_EMBEDDINGS == 4096
    assert DEFAULT_MAX_NEW_TOKENS == 1536
    assert OLMO2_EOS_TOKEN_IDS == (100257, 100265)
    assert OLMO2_PAD_TOKEN_ID == 100277


# ---------------------------------------------------------------------------
# 2. Contamination-Free Disjoint GSM8K Test Splits (`dev ∩ pass == ∅`)
# ---------------------------------------------------------------------------

def test_disjoint_gsm8k_test_splits_and_v5_2_sha_parity() -> None:
    rows = [
        {"question": f"GSM8K question #{i}: what is {i} + 1?", "answer": f"Work.\n#### {i + 1}"}
        for i in range(1319)
    ]
    # If V5.2 rollouts exist on disk, inject exact real questions on its 128 indices to verify SHA-256 check!
    v5_path = Path("studies/clean_neuron_evolution/results/v5_2/v5_2_e3_clean_cot_rollouts.json")
    if v5_path.exists():
        v5_data = json.loads(v5_path.read_text(encoding="utf-8"))
        for r in v5_data["rollouts"]:
            rows[int(r["dataset_index"])]["question"] = str(r["question"])

    splits = build_disjoint_gsm8k_test_splits(
        rows,
        seed=42,
        n_dev=32,
        n_kl=128,
        n_pass=1287,
        n_stage2b=200,
        v5_2_rollouts_path=v5_path if v5_path.exists() else None,
    )
    meta = splits["metadata"]
    assert meta["dev_slice"] == [1287, 1319]
    assert meta["kl_slice"] == [0, 128]
    assert meta["pass_slice"] == [0, 1287]
    assert meta["dev_disjoint_from_pass"] is True

    dev_ids = {p["problem_id"] for p in splits["dev_problems"]}
    kl_ids = {p["problem_id"] for p in splits["kl_problems"]}
    pass_ids = {p["problem_id"] for p in splits["pass_problems"]}
    s2b_ids = {p["problem_id"] for p in splits["stage2b_problems"]}

    assert len(dev_ids) == 32
    assert len(kl_ids) == 128
    assert len(pass_ids) == 1287
    assert len(s2b_ids) == 200
    assert dev_ids.isdisjoint(pass_ids)
    assert dev_ids.isdisjoint(kl_ids)
    assert dev_ids.isdisjoint(s2b_ids)
    assert len(dev_ids | pass_ids) == 1319
    assert [p["problem_id"] for p in splits["kl_problems"]] == [p["problem_id"] for p in splits["pass_problems"][:128]]
    if v5_path.exists():
        assert meta["v5_2_e3_sha256_verification"]["checked"] is True
        assert meta["v5_2_e3_sha256_verification"]["matched"] is True

    # Failure branch: impossible overlapping request MUST fail loudly!
    with pytest.raises(ValueError, match="Disjoint split impossible"):
        build_disjoint_gsm8k_test_splits(rows, seed=42, n_dev=32, n_kl=128, n_pass=1288)


# ---------------------------------------------------------------------------
# 3. `use_cache=False` Override & Restore Guard + Context-Length Guard
# ---------------------------------------------------------------------------

def test_use_cache_override_and_restore_and_context_guard() -> None:
    model = _TinyOLMo2ForCausalLM(use_cache=False, max_position_embeddings=32)
    assert model.config.use_cache is False
    assert model.generation_config.use_cache is False

    # Normal exit restores False
    with UseCacheOverrideContext(model, use_cache=True):
        assert model.config.use_cache is True
        assert model.generation_config.use_cache is True
    assert model.config.use_cache is False
    assert model.generation_config.use_cache is False

    # Exception inside block STILL restores False
    with pytest.raises(RuntimeError, match="boom"):
        with UseCacheOverrideContext(model, use_cache=True):
            assert model.config.use_cache is True
            raise RuntimeError("boom")
    assert model.config.use_cache is False
    assert model.generation_config.use_cache is False

    # Context-length guard fails loudly when prompt_len + max_new_tokens > max_position_embeddings
    tok = _TinyTokenizer()
    probs = [{"problem_id": "test_0", "dataset_index": 0, "question": "1+1?", "gold": 2.0}]
    prompts = [render_tulu3_chat_prompt(tok, probs[0]["question"])]
    with pytest.raises(AssertionError, match="Context limit exceeded"):
        evaluate_gsm8k_greedy_checkpointed(
            model, tok, probs, prompts, torch.device("cpu"),
            arm_name="ctx_fail", max_new_tokens=30, decode_bs=1,
            eos_token_ids=(61, 62), pad_token_id=63,
        )
    assert model.config.use_cache is False


# ---------------------------------------------------------------------------
# 4. Multi-EOS `[100257, 100265]` Truncation, Special Tokens & Checkpointing
# ---------------------------------------------------------------------------

def test_multi_eos_truncation_cap_detection_and_special_tokens(tmp_path: Path) -> None:
    # Stops at 100257 first
    ids1, r1, st1, cap1 = truncate_at_first_eos([10, 20, 100257, 30, 100265], (100257, 100265), 1536)
    assert ids1 == [10, 20, 100257] and r1 == "eos" and st1 == 100257 and cap1 is False

    # Stops at 100265 first
    ids2, r2, st2, cap2 = truncate_at_first_eos([10, 100265, 100257, 40], (100257, 100265), 1536)
    assert ids2 == [10, 100265] and r2 == "eos" and st2 == 100265 and cap2 is False

    # Hits max_new_tokens cap (no EOS before cap)
    ids3, r3, st3, cap3 = truncate_at_first_eos([1, 2, 3, 4, 100257], (100257, 100265), 4)
    assert ids3 == [1, 2, 3, 4] and r3 == "max_new_tokens" and st3 is None and cap3 is True

    # Real OLMo-2 special-token verification pass & fail
    class _MockOLMo2Tok:
        eos_token_id = 100257
        pad_token_id = 100277
        vocab_size = 100352
        def convert_tokens_to_ids(self, tok_str: str) -> int:
            return {"<|endoftext|>": 100257, "<|im_end|>": 100265, "<|pad|>": 100277}[tok_str]
        def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
            assert add_special_tokens is False
            return [ord(c) % 100 for c in text[:8]]

    spec = resolve_and_verify_olmo2_special_tokens(_MockOLMo2Tok())
    assert spec["eos_token_ids"] == [100257, 100265] and spec["pad_token_id"] == 100277

    class _BadPadTok(_MockOLMo2Tok):
        pad_token_id = 999999
    with pytest.raises(AssertionError, match="pad_token_id mismatch"):
        resolve_and_verify_olmo2_special_tokens(_BadPadTok())

    # Identical prompt tokenization verification pass & fail
    t1, t2 = _MockOLMo2Tok(), _MockOLMo2Tok()
    rep = verify_identical_prompt_tokenization(["hello world"], {"instruct": t1, "sft": t2})
    assert rep["n_prompts_verified"] == 1

    class _DiffTok(_MockOLMo2Tok):
        def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
            return [999]
    with pytest.raises(AssertionError, match="Prompt tokenization mismatch"):
        verify_identical_prompt_tokenization(["hello world"], {"instruct": t1, "sft": _DiffTok()})

    # Incremental checkpointing & exact resume in evaluate_gsm8k_greedy_checkpointed
    model = _TinyOLMo2ForCausalLM(use_cache=False, max_position_embeddings=64).eval()
    tok = _TinyTokenizer()
    probs = [
        {"problem_id": f"test_{i}", "dataset_index": i, "question": f"Q {i}?", "gold": float(i % 5)}
        for i in range(6)
    ]
    prompts = [render_tulu3_chat_prompt(tok, p["question"]) for p in probs]
    ckpt_file = tmp_path / "arm.ckpt.json"
    res_full = evaluate_gsm8k_greedy_checkpointed(
        model, tok, probs, prompts, torch.device("cpu"),
        arm_name="test_arm", max_new_tokens=6, decode_bs=2,
        eos_token_ids=(61, 62), pad_token_id=63,
        checkpoint_path=ckpt_file, checkpoint_every=2,
        run_fingerprint="fp123", run_fingerprint_full="fp123_full",
    )
    assert model.config.use_cache is False
    assert model.generation_config.use_cache is False
    assert all(pair == (True, True) for pair in model.seen_use_cache_during_generate)
    assert ckpt_file.exists()

    # Simulate interruption after 2 items, resume, and verify exact match
    ckpt_data = json.loads(ckpt_file.read_text(encoding="utf-8"))
    ckpt_data["records"] = ckpt_data["records"][:2]
    ckpt_data["n_completed"] = 2
    atomic_write_json(ckpt_file, ckpt_data)

    res_resumed = evaluate_gsm8k_greedy_checkpointed(
        model, tok, probs, prompts, torch.device("cpu"),
        arm_name="test_arm", max_new_tokens=6, decode_bs=2,
        eos_token_ids=(61, 62), pad_token_id=63,
        checkpoint_path=ckpt_file, checkpoint_every=2,
        run_fingerprint="fp123", run_fingerprint_full="fp123_full",
    )
    assert [r["generated_token_ids"] for r in res_resumed["records"]] == [
        r["generated_token_ids"] for r in res_full["records"]
    ]


# ---------------------------------------------------------------------------
# 5. Parity Gate, Interpolated Swap & Rotated Algebraic Gates
# ---------------------------------------------------------------------------

def test_batch_parity_gate_interpolated_swap_and_rotated_gates() -> None:
    parent, donor = _make_synthetic_olmo2_pair(seed=17)
    p_ad = MLPAdapter.from_model(parent)
    d_ad = MLPAdapter.from_model(donor)
    part = partition_model_state_dict_keys(parent, p_ad)
    rollouts = _make_synthetic_rollouts(6, seed=19)

    # Right-padded dynamic batching vs bs=1 parity gate
    rep = run_batched_vs_bs1_parity_gate(
        parent, rollouts, pad_token_id=63, device=torch.device("cpu"),
        max_batch_tokens=256, max_bs=4, max_position_embeddings=128,
    )
    assert rep["passed"] is True
    assert rep["effective_max_bs"] == 4

    # InterpolatedStateDictSwapContext: alpha=0, alpha=1, rollback
    orig_w = parent.model.layers[0].mlp.gate_proj.weight.detach().clone()
    donor_w = donor.model.layers[0].mlp.gate_proj.weight.detach().clone()
    with InterpolatedStateDictSwapContext(parent, donor, part["mlp_keys"], alpha=0.0):
        assert torch.equal(parent.model.layers[0].mlp.gate_proj.weight, orig_w)
    with InterpolatedStateDictSwapContext(parent, donor, part["mlp_keys"], alpha=1.0):
        assert torch.allclose(parent.model.layers[0].mlp.gate_proj.weight, donor_w, atol=1e-7)
    with InterpolatedStateDictSwapContext(parent, donor, part["mlp_keys"], alpha=0.5):
        assert torch.allclose(parent.model.layers[0].mlp.gate_proj.weight, 0.5 * (orig_w + donor_w), atol=1e-7)
    assert torch.equal(parent.model.layers[0].mlp.gate_proj.weight, orig_w)

    # Rotated algebraic gates in fp32 (M=1, M=0, partition additivity)
    q_map, q_diag = build_layer_rotations_fp32(p_ad.n_layers, p_ad.d_mlp, rot_seed=101, device=torch.device("cpu"))
    assert q_diag["max_ortho_err_fp64"] < 1e-12
    assert q_diag["max_ortho_err_fp32"] < 1e-5
    sample_ids = torch.tensor([rollouts[0]["prompt_token_ids"] + rollouts[0]["generated_token_ids"]], dtype=torch.long)
    gate = verify_rotated_basis_algebraic_gates(
        parent, donor, p_ad, d_ad, q_map, sample_ids, mlp_keys=part["mlp_keys"], precision_label="fp32"
    )
    assert gate["passed"] is True
    assert gate["rot_m1_mean_kl_fp64"] < 1e-10
    assert gate["rot_m0_mean_kl_fp64"] == 0.0
    assert gate["partition_additivity_rel_err"] < 1e-6


# ---------------------------------------------------------------------------
# 6. End-to-End Synthetic Stage 1B (20 Arms), Stage 1C (11 Arms), Stage 1D (4-Cell)
# ---------------------------------------------------------------------------

def test_stage1b_stage1c_and_stage1d_4cell_bridge_and_cache_guard(tmp_path: Path) -> None:
    parent, donor = _make_synthetic_olmo2_pair(seed=23)
    dev_rollouts = _make_synthetic_rollouts(4, seed=31)
    kl_rollouts = _make_synthetic_rollouts(6, seed=37)
    shards_dir = tmp_path / "shards_v6_exp2"
    shards_dir.mkdir(parents=True, exist_ok=True)
    base_cfg = {"test_mode": True, "d_model": 16, "d_ff": 32}

    # --- Stage 1B: full 20-arm core matrix ---
    st1b = run_kl_transition_stage(
        stage_name="stage1b",
        parent_key="sft",
        donor_key="instruct",
        arm_list=STAGE1AB_ARMS,
        shards_dir=shards_dir,
        dev_rollouts=dev_rollouts,
        kl_rollouts=kl_rollouts,
        rollouts_sha256="synth_rollouts_sha",
        pad_token_id=63,
        device=torch.device("cpu"),
        base_config=base_cfg,
        rot_seeds=(101, 102),
        max_batch_tokens=256,
        max_kl_bs=3,
        n_boot=200,
        parent_model_override=parent,
        donor_model_override=donor,
    )
    for arm in STAGE1AB_ARMS:
        assert arm in st1b["arms"], f"Missing Stage 1B arm {arm!r}"
    # Exact hook vs weight-swap parity
    assert abs(st1b["arms"]["full_mlp_hooked"]["macro_kl"] - st1b["arms"]["full_mlp_weight_swap"]["macro_kl"]) < 1e-6
    # Common eligibility & zero Zone-1 leakage on Zone-2
    for z2_arm in ("sym_excl__zone2_all", "sym_excl__zone2_postnorm_matched", "sym_excl__zone2_uniform_z1match"):
        ws = st1b["arms"][z2_arm]["write_stats"]
        assert ws["total_overlap_with_orig_z1_cot"] == 0
        assert ws["total_ineligible_mask_ones_cot"] == 0
    # Dual-component writes logged
    z1_ws = st1b["arms"]["sym_excl__zone1"]["write_stats"]
    assert z1_ws["macro_component_act_shift_post_rms"] > 0.0
    assert z1_ws["macro_component_down_delta_post_rms"] > 0.0
    # Nonlinear SwiGLU outscale vs wtinterp & Rotated DiD computed
    assert st1b["swiglu_nonlinearity_outscale_vs_wtinterp"] is not None
    assert st1b["rotated_basis_did"] is not None

    # Dependency-hashed cache verification: exact reload works, tampered fingerprint fails loudly!
    shard_1b = shards_dir / f"stage1b_sft_to_instruct_{st1b['run_fingerprint']}.json"
    loaded = load_verified_cache(shard_1b, st1b["run_fingerprint"], st1b["run_fingerprint_full"])
    assert loaded is not None
    with pytest.raises(ValueError, match="Stale/mismatched cache"):
        load_verified_cache(shard_1b, "deadbeef00000000")

    # --- Stage 1C: 11-arm Base -> Instruct stress test ---
    st1c = run_kl_transition_stage(
        stage_name="stage1c",
        parent_key="base",
        donor_key="instruct",
        arm_list=STAGE1C_ARMS,
        shards_dir=shards_dir,
        dev_rollouts=dev_rollouts,
        kl_rollouts=kl_rollouts,
        rollouts_sha256="synth_rollouts_sha",
        pad_token_id=63,
        device=torch.device("cpu"),
        base_config=base_cfg,
        rot_seeds=(101, 102),
        max_batch_tokens=256,
        max_kl_bs=3,
        n_boot=200,
        parent_model_override=parent,
        donor_model_override=donor,
    )
    for arm in STAGE1C_ARMS:
        assert arm in st1c["arms"], f"Missing Stage 1C arm {arm!r}"
    assert st1c["swiglu_nonlinearity_outscale_vs_wtinterp"] is not None

    # --- Stage 1D: 4-cell {frozen, live} x {fp32, bf16} bridge + rot(M=1) in bf16 ---
    cal_pt = torch.load(st1b["calib_pt_path"], map_location="cpu", weights_only=True)
    parent_bf16 = copy.deepcopy(parent).to(dtype=torch.bfloat16).eval()
    donor_bf16 = copy.deepcopy(donor).to(dtype=torch.bfloat16).eval()
    st1d = run_stage1d_estimand_and_precision_bridge(
        transition_name="sft_to_instruct",
        parent_key="sft",
        donor_key="instruct",
        calib_json=st1b["calibration"],
        calib_tensors=cal_pt,
        bridge_rollouts=kl_rollouts[:4],
        shards_dir=shards_dir,
        pad_token_id=63,
        device=torch.device("cpu"),
        base_config=base_cfg,
        rot_seed=101,
        max_batch_tokens=256,
        max_kl_bs=2,
        parent_fp32_override=parent,
        donor_fp32_override=donor,
        parent_bf16_override=parent_bf16,
        donor_bf16_override=donor_bf16,
    )
    expected_cells = {
        "frozen_clean_parent_mask__fp32",
        "live_mask__fp32",
        "frozen_clean_parent_mask__bf16_decode_weights",
        "live_mask__bf16_decode_weights",
    }
    assert set(st1d["cells"].keys()) == expected_cells
    for cname in expected_cells:
        assert set(st1d["cells"][cname].keys()) == set(STAGE1D_ARMS)

    # CRITICAL Stage 1D invariant: in live_mask__fp32, Layer 0 MUST match frozen bit-for-bit (Hamming == 0.0)
    # while Layer 1 has non-zero divergence due to Layer-0 upstream perturbation!
    live_fp32 = st1d["cells"]["live_mask__fp32"]
    for masked_arm in ("zone1", "zone2_postnorm_matched", "rotated_zone1_global_z1match"):
        ws = live_fp32[masked_arm]["write_stats"]
        assert ws["layer0_mask_hamming_rate_vs_frozen"] == 0.0, (
            f"Layer 0 frozen==live violated for {masked_arm}: {ws['layer0_mask_hamming_rate_vs_frozen']}"
        )
        assert ws["per_layer"]["1"]["mask_hamming_rate_vs_frozen"] > 0.0, (
            f"Expected non-zero Layer 1 frozen-vs-live divergence for {masked_arm}"
        )

    # rot(M=1) algebraic identity gate in bf16 passed!
    assert st1d["rot_m1_gate_bf16"]["passed"] is True
    assert st1d["rot_m1_gate_bf16"]["rot_m0_mean_kl_fp64"] == 0.0

    # --- Synthetic Stage 2A (7 arms) & Stage 2B (5 arms, format_diagnostic_only) smoke ---
    tok = _TinyTokenizer()
    probs_2 = [
        {"problem_id": f"test_{i}", "dataset_index": i, "question": f"What is {i}+0?", "gold": float(i % 5)}
        for i in range(4)
    ]

    def _mock_loader(repo_id: str, revision: str, device: torch.device, dtype: torch.dtype) -> nn.Module:
        del revision, device
        m = copy.deepcopy(donor if "Instruct" in repo_id else parent)
        return m.to(dtype=dtype).eval()

    st2a = run_stage2a_full_gsm8k_behavioral(
        shards_dir=shards_dir,
        pass_problems=probs_2,
        instruct_tokenizer=tok,
        calib_1b_json=st1b["calibration"],
        calib_1b_tensors=cal_pt,
        device=torch.device("cpu"),
        decode_dtype=torch.float32,
        max_new_tokens=6,
        decode_bs=2,
        eos_token_ids=(61, 62),
        pad_token_id=63,
        checkpoint_every=2,
        n_boot=200,
        base_config=base_cfg,
        rot_seed=101,
        model_loader=_mock_loader,
    )
    assert set(st2a["arms_summary_only"].keys()) == set(STAGE2A_ARMS)

    cal_1c_pt = torch.load(st1c["calib_pt_path"], map_location="cpu", weights_only=True)
    st2b = run_stage2b_neutral_prompt_diagnostic(
        shards_dir=shards_dir,
        stage2b_problems=probs_2,
        instruct_tokenizer=tok,
        calib_1c_json=st1c["calibration"],
        calib_1c_tensors=cal_1c_pt,
        device=torch.device("cpu"),
        decode_dtype=torch.float32,
        max_new_tokens=6,
        decode_bs=2,
        eos_token_ids=(61, 62),
        pad_token_id=63,
        n_boot=200,
        base_config=base_cfg,
        model_loader=_mock_loader,
    )
    assert st2b["diagnostic_label"] == "format_diagnostic_only"
    assert st2b["behavioral_analysis"]["diagnostic_label"] == "format_diagnostic_only"
    assert set(st2b["arms"].keys()) == set(STAGE2B_ARMS)
    assert "Question:" in render_neutral_zero_shot_prompt("2+2?")


# ---------------------------------------------------------------------------
# 7. Pre-Registered Behavioral Validity Gate, Exact McNemar & Paired Bootstrap
# ---------------------------------------------------------------------------

def _make_fake_arm_records(correct_flags: Sequence[bool], cap_flags: Sequence[bool]) -> Dict[str, Any]:
    recs = []
    for i, (ok, cap) in enumerate(zip(correct_flags, cap_flags)):
        recs.append({
            "problem_id": f"test_{i}",
            "dataset_index": i,
            "n_gen_tokens": 1536 if cap else 120,
            "finish_reason": "max_new_tokens" if cap else "eos",
            "stop_token_id": None if cap else 100257,
            "hit_cap": bool(cap),
            "pred": 42.0 if ok else (None if cap else 0.0),
            "pred_markdown_diag": 42.0 if ok else (None if cap else 0.0),
            "correct": bool(ok),
            "correct_markdown_diag": bool(ok),
            "parse_source": "answer_line" if (ok or not cap) else "none",
        })
    return {"records": recs}


def test_behavioral_validity_gate_pass_and_both_fail_branches_and_mcnemar() -> None:
    n = 200
    no_caps = [False] * n

    # --- Case 1: PASS (donor margin +15 pp, 95% CI lo > +5 pp, cap_hit = 0.0 <= 0.03) ---
    parent_ok = [i < 130 for i in range(n)]        # 65.0%
    donor_ok = [i < 160 for i in range(n)]         # 80.0% (margin +15.0 pp, n10=30, n01=0)
    z1_ok = [i < 145 for i in range(n)]            # 72.5% -> 50% normalized recovery
    res_pass = evaluate_behavioral_validity_and_comparisons(
        {
            "sft_parent": _make_fake_arm_records(parent_ok, no_caps),
            "instruct_donor": _make_fake_arm_records(donor_ok, no_caps),
            "zone1_top7.8": _make_fake_arm_records(z1_ok, no_caps),
        },
        parent_arm="sft_parent",
        donor_arm="instruct_donor",
        n_boot=2000,
        seed=42,
    )
    vg = res_pass["validity_gate"]
    assert vg["passed"] is True
    assert vg["normalized_recovery_status"] == "valid"
    assert res_pass["normalized_recovery"]["zone1_top7.8"]["status"] == "valid"
    assert res_pass["normalized_recovery"]["zone1_top7.8"]["normalized_recovery"] == pytest.approx(0.5, abs=1e-9)
    assert res_pass["arm_summaries"]["sft_parent"]["pass_at_1_given_parsed_label"] == (
        "diagnostic_only_conditioned_on_arm_dependent_outcome"
    )
    # Exact McNemar verification on discordant (n10=30, n01=0)
    assert res_pass["donor_vs_parent"]["n10_a_only"] == 30
    assert res_pass["donor_vs_parent"]["n01_b_only"] == 0
    assert res_pass["donor_vs_parent"]["exact_mcnemar_p"] == pytest.approx(
        exact_mcnemar_pvalue(30, 0), rel=1e-12
    )

    # --- Case 2: FAIL on narrow donor margin (ci95_lo <= 0.05 -> donor_gate_failed_does_not_count!) ---
    donor_narrow = [i < 138 for i in range(n)]  # +4.0 pp margin -> ci95_lo <= 0.05!
    res_narrow = evaluate_behavioral_validity_and_comparisons(
        {
            "sft_parent": _make_fake_arm_records(parent_ok, no_caps),
            "instruct_donor": _make_fake_arm_records(donor_narrow, no_caps),
            "zone1_top7.8": _make_fake_arm_records(z1_ok, no_caps),
        },
        parent_arm="sft_parent",
        donor_arm="instruct_donor",
        n_boot=2000,
        seed=42,
    )
    assert res_narrow["validity_gate"]["passed"] is False
    assert res_narrow["validity_gate"]["normalized_recovery_status"] == "donor_gate_failed_does_not_count"
    assert res_narrow["normalized_recovery"]["zone1_top7.8"]["status"] == "donor_gate_failed_does_not_count"
    assert res_narrow["normalized_recovery"]["zone1_top7.8"]["normalized_recovery"] is None

    # --- Case 3: FAIL on cap_hit_rate > 0.03 (even with +15 pp donor margin -> does_not_count!) ---
    high_caps = [i < 10 for i in range(n)]  # 5% cap hit rate > 3%!
    res_cap = evaluate_behavioral_validity_and_comparisons(
        {
            "sft_parent": _make_fake_arm_records(parent_ok, high_caps),
            "instruct_donor": _make_fake_arm_records(donor_ok, no_caps),
            "zone1_top7.8": _make_fake_arm_records(z1_ok, no_caps),
        },
        parent_arm="sft_parent",
        donor_arm="instruct_donor",
        n_boot=2000,
        seed=42,
    )
    assert res_cap["validity_gate"]["passed"] is False
    assert res_cap["validity_gate"]["normalized_recovery_status"] == "donor_gate_failed_does_not_count"
    assert res_cap["normalized_recovery"]["zone1_top7.8"]["normalized_recovery"] is None
    # Verify capped items ARE retained in raw_pass@1 denominator (n_total == 200)
    assert res_cap["arm_summaries"]["sft_parent"]["n_total"] == n
    assert res_cap["arm_summaries"]["sft_parent"]["cap_hit_rate"] == pytest.approx(0.05)


# ---------------------------------------------------------------------------
# 8. Common Eligibility (Codex P0-1) & Completion-Only Scope Tests
# ---------------------------------------------------------------------------

def test_common_eligibility_and_completion_only_scope() -> None:
    parent, donor = _make_synthetic_olmo2_pair(seed=41)
    p_ad = MLPAdapter.from_model(parent)
    d_ad = MLPAdapter.from_model(donor)
    d_mlp = p_ad.d_mlp
    n_layers = p_ad.n_layers

    # Sequence of length 10: p_len=5, g_len=5 -> cot_mask = [4..8], prompt-only = [0..3]
    ids = torch.tensor([[2, 5, 9, 11, 14, 18, 22, 25, 29, 31]], dtype=torch.long)
    cm = build_scored_cot_mask(10, 5, 5, device=torch.device("cpu")).unsqueeze(0)
    h_clean = extract_final_hidden_states_batched_fp32(parent, ids)

    # Completion-only hook MUST leave prompt tokens [0..3] bit-exact untouched and modify [4..8]
    with UnifiedV6TransplantContext(
        p_ad, d_ad, "full_mlp_outscale",
        policy="unfiltered_partition", hook_scope="completion_only", log_writes=True,
    ) as ctx_co:
        ctx_co.set_batch_context(["test_0"], cot_mask=cm)
        h_co = extract_final_hidden_states_batched_fp32(parent, ids)
    assert torch.equal(h_co[0, :4, :], h_clean[0, :4, :]), "Prompt tokens were modified under completion_only!"
    assert not torch.equal(h_co[0, 4:9, :], h_clean[0, 4:9, :]), "Completion tokens should be modified!"

    # Forced ineligible token at position 6 (`k_orig > d_mlp // 2`, i.e. eligible_parent[6] = False)
    m_nat_bool = torch.zeros((10, d_mlp), dtype=torch.bool)
    m_nat_bool[:, :2] = True           # normal tokens: 2 active neurons (<= 16)
    m_nat_bool[6, :20] = True          # token 6: 20 > 16 -> INELIGIBLE!
    elig = m_nat_bool.sum(dim=-1) <= (d_mlp // 2)
    assert bool(elig[6].item()) is False and bool(elig[5].item()) is True

    pk_nat, _ = pack_bool_mask_lastdim(m_nat_bool)
    m_rot_bool = torch.zeros((10, d_mlp), dtype=torch.bool)
    m_rot_bool[:, :3] = True           # rotated mask has 3 active even at token 6!
    pk_rot, _ = pack_bool_mask_lastdim(m_rot_bool)
    fseq = FrozenParentSeqSupport(
        problem_id="test_0",
        seq_len=10,
        d_mlp=d_mlp,
        n_layers=n_layers,
        m_z1_orig_packed={l: pk_nat.clone() for l in range(n_layers)},
        eligible_parent={l: elig.clone() for l in range(n_layers)},
    )
    frot = [{l: pk_rot.clone() for l in range(n_layers)}]
    q_map, _ = build_layer_rotations_fp32(n_layers, d_mlp, rot_seed=101, device=torch.device("cpu"))

    # Under Policy 1 (symmetric_exclusion), EVERY arm (including full_mlp_outscale & full_mlp_wtinterp!)
    # must have 0 ones and 0.0 write energy on token 6!
    for arm_kind in (
        "zone1",
        "zone2_all",
        "full_mlp_outscale",
        "full_mlp_wtinterp",
        "rotated_zone1_raw",
        "native_rand7.8",
        "rotated_rand7.8",
    ):
        with UnifiedV6TransplantContext(
            p_ad, d_ad, arm_kind,  # type: ignore[arg-type]
            policy="symmetric_exclusion",
            mask_mode="frozen_clean_parent",
            q_map=q_map if "rotated" in arm_kind else None,
            alpha_map={l: 0.5 for l in range(n_layers)} if "full_mlp_" in arm_kind else None,
            log_writes=True,
        ) as ctx_p1:
            ctx_p1.set_batch_context(["test_0"], cot_mask=cm, frozen_seqs=[fseq], frozen_rot_masks=frot)
            _ = extract_final_hidden_states_batched_fp32(parent, ids)
            s_p1 = ctx_p1.get_summary()
        assert s_p1["total_ineligible_mask_ones_cot"] == 0, f"Policy 1 violated on ineligible token for {arm_kind}!"
        assert s_p1["total_ineligible_pre_write_sq_cot"] == 0.0
        assert s_p1["total_ineligible_post_write_sq_cot"] == 0.0

    # Under Policy 2 (unfiltered_partition), token 6 remains active (more mask ones than Policy 1!)
    with UnifiedV6TransplantContext(
        p_ad, d_ad, "rotated_zone1_raw",
        policy="symmetric_exclusion", mask_mode="frozen_clean_parent", q_map=q_map, log_writes=True,
    ) as ctx_rot_p1:
        ctx_rot_p1.set_batch_context(["test_0"], cot_mask=cm, frozen_seqs=[fseq], frozen_rot_masks=frot)
        _ = extract_final_hidden_states_batched_fp32(parent, ids)
        ones_p1 = ctx_rot_p1.get_summary()["total_mask_ones_cot"]

    with UnifiedV6TransplantContext(
        p_ad, d_ad, "rotated_zone1_raw",
        policy="unfiltered_partition", mask_mode="frozen_clean_parent", q_map=q_map, log_writes=True,
    ) as ctx_rot_p2:
        ctx_rot_p2.set_batch_context(["test_0"], cot_mask=cm, frozen_seqs=[fseq], frozen_rot_masks=frot)
        _ = extract_final_hidden_states_batched_fp32(parent, ids)
        ones_p2 = ctx_rot_p2.get_summary()["total_mask_ones_cot"]

    # 2 layers * 3 active rotated coords at token 6 -> Policy 2 has exactly 6 more ones!
    assert ones_p2 - ones_p1 == n_layers * 3


# ---------------------------------------------------------------------------
# 9. CLI Flags & Stage Parsing
# ---------------------------------------------------------------------------

def test_cli_flags_and_stage_parsing() -> None:
    ns = parse_args([
        "--out_dir", "/tmp/v6_exp2_test",
        "--stages", "stage0,stage1b,stage1d,stage2a",
        "--n_pass", "1287",
        "--decode_bs", "64",
        "--max_batch_tokens", "8192",
        "--smoke",
        "--force",
    ])
    assert ns.out_dir == Path("/tmp/v6_exp2_test")
    assert ns.n_pass == 1287
    assert ns.decode_bs == 64
    assert ns.max_batch_tokens == 8192
    assert ns.smoke is True
    assert ns.force is True
    assert parse_stages_arg(ns.stages) == ["stage0", "stage1b", "stage1d", "stage2a"]
    assert parse_stages_arg("all") == ["stage0", "stage1a", "stage1b", "stage1c", "stage1d", "stage2a", "stage2b"]
    with pytest.raises(ValueError, match="Unknown stage"):
        parse_stages_arg("stage0,bogus")


# ---------------------------------------------------------------------------
# 10. Audit Gate 1A P0-1 (Claude): Synthetic 1-ULP BF16 Weight-Interpolation Parity
# ---------------------------------------------------------------------------

def test_bf16_1ulp_wtinterp_hook_delivers_exact_dose_and_direction() -> None:
    """Reproduce OLMo-2's 62.9%-1-ULP BF16 weight-delta distribution and verify
    `UnifiedV6TransplantContext(..., 'full_mlp_wtinterp')` delivers exact intended
    write ratio `1.000 ± 1e-3` and cosine `>= 0.9999` across `alpha in {0.3, 0.4, 0.5, 0.6}`,
    while `InterpolatedStateDictSwapContext` on BF16 fails catastrophically."""
    torch.manual_seed(123)
    d_model, d_ff = 64, 256
    parent = _TinyOLMo2ForCausalLM(vocab=64, d_model=d_model, d_ff=d_ff, n_layers=1).to(torch.bfloat16).eval()
    donor = copy.deepcopy(parent).eval()

    # Construct BF16 donor MLP weights where 62.9% of changed weights move by exactly 1 ULP
    # and the remaining 37.1% move by 2 ULPs (matching v5_2_e4 SFT->DPO ULP distribution).
    rng_gen = torch.Generator().manual_seed(456)
    with torch.no_grad():
        p_mlp = parent.model.layers[0].mlp
        d_mlp = donor.model.layers[0].mlp
        total_changed = 0
        total_one_ulp = 0
        for proj_name in ("gate_proj", "up_proj", "down_proj"):
            wp = getattr(p_mlp, proj_name).weight.detach()
            ulp = (torch.nextafter(wp, torch.full_like(wp, float("inf"))).float() - wp.float()).abs()
            u_chg = torch.rand(wp.shape, generator=rng_gen)
            u_one = torch.rand(wp.shape, generator=rng_gen)
            signs = torch.where(torch.rand(wp.shape, generator=rng_gen) < 0.5, -1.0, 1.0)
            chg = u_chg < 0.85
            one_ulp = chg & (u_one < 0.629)
            two_ulp = chg & (~one_ulp)
            steps = torch.zeros_like(wp, dtype=torch.float32)
            steps[one_ulp] = 1.0
            steps[two_ulp] = 2.0
            wd = (wp.float() + signs * steps * ulp).to(torch.bfloat16)
            getattr(d_mlp, proj_name).weight.copy_(wd)
            total_changed += int(chg.sum().item())
            total_one_ulp += int(one_ulp.sum().item())

    frac_1ulp = total_one_ulp / max(1, total_changed)
    assert 0.61 <= frac_1ulp <= 0.65, f"Expected ~62.9% 1-ULP weights, got {frac_1ulp:.4f}"

    p_ad = MLPAdapter.from_model(parent)
    d_ad = MLPAdapter.from_model(donor)
    part = partition_model_state_dict_keys(parent, p_ad)
    dw_fp32 = precompute_mlp_dw_for_decode(p_ad, d_ad)

    x_bf16 = torch.randn(1, 24, d_model, dtype=torch.bfloat16)
    x32 = x_bf16.to(torch.float32)
    p_mlp = parent.model.layers[0].mlp
    d_mlp = donor.model.layers[0].mlp
    wg_p, wu_p, wd_p = (
        p_mlp.gate_proj.weight.detach().to(torch.float32),
        p_mlp.up_proj.weight.detach().to(torch.float32),
        p_mlp.down_proj.weight.detach().to(torch.float32),
    )
    dw_g = d_mlp.gate_proj.weight.detach().to(torch.float32) - wg_p
    dw_u = d_mlp.up_proj.weight.detach().to(torch.float32) - wu_p
    dw_d = d_mlp.down_proj.weight.detach().to(torch.float32) - wd_p
    y_p32 = F.linear(F.silu(F.linear(x32, wg_p)) * F.linear(x32, wu_p), wd_p)
    y_p_bf16 = p_mlp(x_bf16).detach()

    swap_failed_somewhere = False
    for alpha in (0.3, 0.4, 0.5, 0.6):
        # Exact mathematical intended FP32 weight-interpolation delta
        g_int = F.linear(x32, wg_p + alpha * dw_g)
        u_int = F.linear(x32, wu_p + alpha * dw_u)
        a_int = F.silu(g_int) * u_int
        dy_intended = F.linear(a_int, wd_p + alpha * dw_d) - y_p32
        intended_rms = float(torch.sqrt(dy_intended.to(torch.float64).pow(2).sum(dim=-1).mean()).item())

        # 1. Confirm old BF16 weight swap fails on 1-ULP distribution
        with InterpolatedStateDictSwapContext(parent, donor, part["mlp_keys"], alpha=alpha):
            y_swap_bf16 = p_mlp(x_bf16).detach()
        dy_swap = y_swap_bf16.to(torch.float32) - y_p_bf16.to(torch.float32)
        swap_ratio = float(dy_swap.norm().item() / max(dy_intended.norm().item(), 1e-30))
        swap_cos = float(F.cosine_similarity(dy_swap.reshape(-1), dy_intended.reshape(-1), dim=0).item())
        if abs(swap_ratio - 1.0) > 0.15 or swap_cos < 0.90:
            swap_failed_somewhere = True

        # 2. Verify hooked `full_mlp_wtinterp` (both donor_adapter & precomputed_dw) delivers exact FP32 write
        #    and exact cast of `y_p + dy_intended`!
        for use_precomp in (False, True):
            captured_dy: List[torch.Tensor] = []

            with UnifiedV6TransplantContext(
                p_ad,
                None if use_precomp else d_ad,
                "full_mlp_wtinterp",
                policy="unfiltered_partition",
                alpha_map={0: alpha},
                precomputed_dw=dw_fp32 if use_precomp else None,
                log_writes=True,
            ) as ctx_wt:
                # Directly compare hook output on FP32 copy of y_nat + exact write_stats RMS
                # plus exact bit parity against `(y_p_bf16.float() + dy_intended).to(bfloat16)`!
                y_hook_bf16 = p_mlp(x_bf16).detach()
                wsum = ctx_wt.get_summary()

            # Check logged FP32 delivered write RMS vs intended RMS -> exact 1.000 ± 1e-3
            delivered_rms = float(wsum["macro_pre_norm_dy_rms"])
            rms_ratio = delivered_rms / max(intended_rms, 1e-30)
            assert abs(rms_ratio - 1.0) <= 1e-3, (
                f"alpha={alpha} (precomp={use_precomp}): rms_ratio={rms_ratio:.6f} outside 1.000 ± 1e-3"
            )

            # Check actual BF16 MLP output matches `(y_p_bf16.float() + dy_intended).to(bfloat16)`
            # up to at most 1 BF16 ULP on rare FP32-midpoint ties (cosine >= 0.99999)!
            y_ideal_bf16 = (y_p_bf16.to(torch.float32) + dy_intended).to(torch.bfloat16)
            out_cos = float(
                F.cosine_similarity(y_hook_bf16.float().reshape(-1), y_ideal_bf16.float().reshape(-1), dim=0).item()
            )
            exact_frac = float((y_hook_bf16 == y_ideal_bf16).float().mean().item())
            assert out_cos >= 0.99999, f"alpha={alpha} (precomp={use_precomp}): out_cos={out_cos:.6f}"
            assert exact_frac >= 0.99, f"alpha={alpha} (precomp={use_precomp}): exact_bf16_frac={exact_frac:.4f}"

            # Also verify FP32-input cosine & norm ratio directly on the exact same 1-ULP BF16-cast weights!
            p_fp32 = copy.deepcopy(parent).to(torch.float32).eval()
            d_fp32 = copy.deepcopy(donor).to(torch.float32).eval()
            p_ad32 = MLPAdapter.from_model(p_fp32)
            d_ad32 = MLPAdapter.from_model(d_fp32)
            dw32 = precompute_mlp_dw_for_decode(p_ad32, d_ad32)
            with UnifiedV6TransplantContext(
                p_ad32,
                None if use_precomp else d_ad32,
                "full_mlp_wtinterp",
                policy="unfiltered_partition",
                alpha_map={0: alpha},
                precomputed_dw=dw32 if use_precomp else None,
                log_writes=True,
            ):
                y_hook_32 = p_fp32.model.layers[0].mlp(x32).detach()
            dy_hook = y_hook_32 - y_p32
            captured_dy.append(dy_hook)
            ratio = float(dy_hook.norm().item() / max(dy_intended.norm().item(), 1e-30))
            cos = float(F.cosine_similarity(dy_hook.reshape(-1), dy_intended.reshape(-1), dim=0).item())
            assert abs(ratio - 1.0) <= 1e-3, f"alpha={alpha}: ratio={ratio:.6f}"
            assert cos >= 0.9999, f"alpha={alpha}: cosine={cos:.6f}"

    assert swap_failed_somewhere, "Expected BF16 InterpolatedStateDictSwapContext to fail on 62.9% 1-ULP weights!"


# ---------------------------------------------------------------------------
# 11. Audit Gate 1A P0-3 (Codex): BF16 Native vs Rotated (`Q = I`) Arithmetic Parity
# ---------------------------------------------------------------------------

def test_bf16_native_vs_rotated_identity_arithmetic_parity() -> None:
    """With `Q = I`, identical inputs & masks in BF16, native and rotated paths MUST produce
    exact `0.0` difference (`< 1e-6`) across all MLP outputs, hidden states, and logits."""
    parent_f32, donor_f32 = _make_synthetic_olmo2_pair(seed=53)
    parent = parent_f32.to(torch.bfloat16).eval()
    donor = donor_f32.to(torch.bfloat16).eval()
    p_ad = MLPAdapter.from_model(parent)
    d_ad = MLPAdapter.from_model(donor)
    dw_decode = precompute_mlp_dw_for_decode(p_ad, d_ad)

    n_layers, d_mlp = p_ad.n_layers, p_ad.d_mlp
    q_eye = {l: torch.eye(d_mlp, dtype=torch.float32) for l in range(n_layers)}
    ids = torch.tensor([[3, 7, 11, 15, 19, 23, 27, 31, 35, 39]], dtype=torch.long)
    cm = build_scored_cot_mask(10, 4, 6, device=torch.device("cpu")).unsqueeze(0)

    # 1. Full mask parity: full_mlp_hooked vs rotated_identity_m1 in BF16
    for precomp in (dw_decode, None):
        with UnifiedV6TransplantContext(
            p_ad, None if precomp is not None else d_ad, "full_mlp_hooked",
            precomputed_dw=precomp, log_writes=True,
        ):
            out_nat = parent(ids).logits.to(torch.float32)
        with UnifiedV6TransplantContext(
            p_ad, None if precomp is not None else d_ad, "rotated_identity_m1",
            q_map=q_eye, precomputed_dw=precomp, log_writes=True,
        ):
            out_rot = parent(ids).logits.to(torch.float32)
        max_diff = float((out_nat - out_rot).abs().max().item())
        assert max_diff == 0.0, f"BF16 full-mask Q=I parity violated: max_diff={max_diff:.6e}"

    # 2. Masked Zone-1 parity (live AND frozen) with Q = I and identical tau in BF16
    tau_map = {l: torch.full((d_mlp,), 0.05, dtype=torch.float32) for l in range(n_layers)}
    m_bool = torch.zeros((10, d_mlp), dtype=torch.bool)
    m_bool[:, :5] = True
    elig = torch.ones(10, dtype=torch.bool)
    pk, _ = pack_bool_mask_lastdim(m_bool)
    fseq = FrozenParentSeqSupport(
        problem_id="test_0", seq_len=10, d_mlp=d_mlp, n_layers=n_layers,
        m_z1_orig_packed={l: pk.clone() for l in range(n_layers)},
        eligible_parent={l: elig.clone() for l in range(n_layers)},
    )
    frot = [{l: pk.clone() for l in range(n_layers)}]

    for mask_mode in ("frozen_clean_parent", "live"):
        with UnifiedV6TransplantContext(
            p_ad, None, "zone1", policy="symmetric_exclusion", mask_mode=mask_mode,  # type: ignore[arg-type]
            tau_map=tau_map, precomputed_dw=dw_decode, log_writes=True,
        ) as ctx_n:
            ctx_n.set_batch_context(["test_0"], cot_mask=cm, frozen_seqs=[fseq])
            logits_n = parent(ids).logits.to(torch.float32)
        with UnifiedV6TransplantContext(
            p_ad, None, "rotated_zone1_raw", policy="symmetric_exclusion", mask_mode=mask_mode,  # type: ignore[arg-type]
            tau_map=tau_map, tau_tilde_map=tau_map, q_map=q_eye, precomputed_dw=dw_decode, log_writes=True,
        ) as ctx_r:
            ctx_r.set_batch_context(["test_0"], cot_mask=cm, frozen_seqs=[fseq], frozen_rot_masks=frot)
            logits_r = parent(ids).logits.to(torch.float32)
        max_diff = float((logits_n - logits_r).abs().max().item())
        assert max_diff == 0.0, f"BF16 Zone-1 ({mask_mode}) Q=I parity violated: max_diff={max_diff:.6e}"


# ---------------------------------------------------------------------------
# 12. Audit Gate 1A P0-1 (Codex): 100%-Ineligible-Token Common Eligibility Test
# ---------------------------------------------------------------------------

def test_100_percent_ineligible_tokens_zero_write_for_zone1_outscale_and_wtinterp() -> None:
    """When 100% of tokens violate `k_orig <= d_mlp // 2`, Policy-1 MUST yield EXACT 0.0 write
    and bit-exact clean Parent outputs for `zone1`, `full_mlp_outscale`, AND `full_mlp_wtinterp`
    in BOTH `frozen_clean_parent` AND `live` mask modes."""
    parent, donor = _make_synthetic_olmo2_pair(seed=61)
    p_ad = MLPAdapter.from_model(parent)
    d_ad = MLPAdapter.from_model(donor)
    n_layers, d_mlp = p_ad.n_layers, p_ad.d_mlp

    ids = torch.tensor([[2, 4, 6, 8, 10, 12, 14, 16]], dtype=torch.long)
    cm = build_scored_cot_mask(8, 3, 5, device=torch.device("cpu")).unsqueeze(0)
    h_clean = extract_final_hidden_states_batched_fp32(parent, ids)

    # Frozen: every token has 24 > 16 active neurons -> 100% ineligible!
    m_all_inelig = torch.zeros((8, d_mlp), dtype=torch.bool)
    m_all_inelig[:, : (d_mlp // 2) + 8] = True
    elig_all_false = m_all_inelig.sum(dim=-1) <= (d_mlp // 2)
    assert not bool(elig_all_false.any().item())
    pk, _ = pack_bool_mask_lastdim(m_all_inelig)
    fseq = FrozenParentSeqSupport(
        problem_id="test_inelig", seq_len=8, d_mlp=d_mlp, n_layers=n_layers,
        m_z1_orig_packed={l: pk.clone() for l in range(n_layers)},
        eligible_parent={l: elig_all_false.clone() for l in range(n_layers)},
    )
    # Live: tau = -1.0 -> |a_p| > -1.0 is ALL True -> k_orig == d_mlp > d_mlp // 2 -> 100% ineligible!
    tau_all_inelig = {l: torch.full((d_mlp,), -1.0, dtype=torch.float32) for l in range(n_layers)}

    for mask_mode in ("frozen_clean_parent", "live"):
        for arm_kind in ("zone1", "full_mlp_outscale", "full_mlp_wtinterp"):
            with UnifiedV6TransplantContext(
                p_ad,
                d_ad,
                arm_kind,  # type: ignore[arg-type]
                policy="symmetric_exclusion",
                mask_mode=mask_mode,  # type: ignore[arg-type]
                tau_map=tau_all_inelig if mask_mode == "live" else None,
                alpha_map={l: 0.65 for l in range(n_layers)} if arm_kind != "zone1" else None,
                log_writes=True,
            ) as ctx:
                ctx.set_batch_context(
                    ["test_inelig"],
                    cot_mask=cm,
                    frozen_seqs=[fseq] if mask_mode == "frozen_clean_parent" else None,
                )
                h_arm = extract_final_hidden_states_batched_fp32(parent, ids)
                wsum = ctx.get_summary()

            assert wsum["macro_pre_norm_dy_rms"] == 0.0, f"{arm_kind} ({mask_mode}) non-zero pre write!"
            assert wsum["macro_post_rmsnorm_write_rms"] == 0.0, f"{arm_kind} ({mask_mode}) non-zero post write!"
            assert wsum["total_ineligible_mask_ones_cot"] == 0
            assert wsum["total_ineligible_pre_write_sq_cot"] == 0.0
            assert wsum["total_ineligible_post_write_sq_cot"] == 0.0
            assert torch.equal(h_arm, h_clean), f"{arm_kind} ({mask_mode}) altered hidden states on 100%-ineligible tokens!"


# ---------------------------------------------------------------------------
# 13. Audit Gate 1A P0-4 (Codex) & P0-2 (Claude): Per-Seed Write Gates & Verdict Propagation
# ---------------------------------------------------------------------------

def test_per_seed_write_gate_and_verdict_propagation() -> None:
    """Verify:
      (a) `[0.5, 1.5]` seed writes fail `valid=False` (mean 1.0 NEVER masks seed misses!).
      (b) 2-scale arm independently gates `act_pre`, `down_pre`, and `total_post` per seed.
      (c) Any failed write gate (non-rotated, rotated, 2-scale, or DiD rand7.8 control) forces
          `paired_comparisons` and rotated verdicts to `write_match_miss_does_not_count`.
      (d) Joint prompt x rotation Satterthwaite CI + `t_{K-1}` 1-draw test blocks false
          `native_basis_privileged` verdicts when rotation variance is large, and passes when valid.
    """
    n = 32
    p_seq = [1.0] * n
    p_sum = [10.0] * n
    ntok = [10] * n

    def _mk_seed_res(kl_val: float, post_w: float, act_pre: float = 1.0, down_pre: float = 1.0) -> Dict[str, Any]:
        return {
            "macro_kl": kl_val,
            "kl_per_seq": [kl_val] * n,
            "kl_sum_per_seq": [kl_val * 10.0] * n,
            "n_cot_tokens_per_seq": ntok,
            "write_stats": {
                "macro_post_rmsnorm_write_rms": post_w,
                "macro_component_act_shift_pre_rms": act_pre,
                "macro_component_down_delta_pre_rms": down_pre,
            },
        }

    # (a) `[0.5, 1.5]` seed writes against target 1.0 -> mean is 1.0, MUST STILL FAIL!
    agg_bad = aggregate_rotated_seed_arms(
        {101: _mk_seed_res(0.6, post_w=0.5), 102: _mk_seed_res(0.6, post_w=1.5)},
        p_seq, p_sum, ntok, target_z1_macro_rms=1.0, n_boot=200,
    )
    assert agg_bad["write_match_gate"]["mean_gate_valid"] is True
    assert agg_bad["write_match_gate"]["all_seeds_valid"] is False
    assert agg_bad["write_match_gate"]["valid"] is False
    assert agg_bad["write_match_gate"]["status"] == "write_match_miss_does_not_count"

    # (b) 2-scale component miss (`down_pre = 1.12` even though total_post == 1.0) -> MUST FAIL!
    agg_2s_comp_miss = aggregate_rotated_seed_arms(
        {101: _mk_seed_res(0.5, post_w=1.0, act_pre=1.0, down_pre=1.12),
         102: _mk_seed_res(0.5, post_w=1.0, act_pre=1.0, down_pre=1.0)},
        p_seq, p_sum, ntok, target_z1_macro_rms=1.0,
        target_z1_act_macro_pre_rms=1.0, target_z1_down_macro_pre_rms=1.0, n_boot=200,
    )
    assert agg_2s_comp_miss["write_match_gate"]["valid"] is False
    assert agg_2s_comp_miss["write_match_gate"]["status"] == "write_match_miss_does_not_count"

    # 2-scale total post-RMSNorm miss (both pre-norm components match 1.0, total post == 0.90) -> MUST FAIL!
    agg_2s_tot_miss = aggregate_rotated_seed_arms(
        {101: _mk_seed_res(0.5, post_w=0.90, act_pre=1.0, down_pre=1.0),
         102: _mk_seed_res(0.5, post_w=1.00, act_pre=1.0, down_pre=1.0)},
        p_seq, p_sum, ntok, target_z1_macro_rms=1.0,
        target_z1_act_macro_pre_rms=1.0, target_z1_down_macro_pre_rms=1.0, n_boot=200,
    )
    assert agg_2s_tot_miss["write_match_gate"]["valid"] is False
    assert agg_2s_tot_miss["write_match_gate"]["status"] == "write_match_miss_does_not_count"

    # (c) Failed write gate forces `paired_comparisons` & rotated verdicts to `write_match_miss_does_not_count`!
    rng = np.random.default_rng(77)
    nat_kl = (0.20 + 0.01 * rng.standard_normal(n)).tolist()
    full_kl = (0.10 + 0.01 * rng.standard_normal(n)).tolist()  # strongly superior KL, but write ratio 0.84!
    comp_fail = paired_closure_comparison(
        full_kl, nat_kl, p_seq, n_boot=200,
        required_write_gates={"full_mlp_outscale": {"ratio": 0.84, "valid": False, "status": "write_match_miss_does_not_count"}},
    )
    assert comp_fail["valid_write_match"] is False
    assert comp_fail["verdict"] == "write_match_miss_does_not_count"

    # Build full Stage-1 arms dict and test build_stage1_comparisons_and_verdicts
    rot_ok_seed = lambda val: {
        "macro_kl": float(np.mean(val)),
        "kl_per_seq": list(val),
        "kl_sum_per_seq": [x * 10.0 for x in val],
        "n_cot_tokens_per_seq": ntok,
        "write_stats": {
            "macro_post_rmsnorm_write_rms": 1.0,
            "macro_component_act_shift_pre_rms": 1.0,
            "macro_component_down_delta_pre_rms": 1.0,
        },
    }
    rot_kl_s1 = (0.60 + 0.01 * rng.standard_normal(n)).tolist()
    rot_kl_s2 = (0.61 + 0.01 * rng.standard_normal(n)).tolist()
    rot_kl_s3 = (0.59 + 0.01 * rng.standard_normal(n)).tolist()
    agg_ok = aggregate_rotated_seed_arms(
        {101: rot_ok_seed(rot_kl_s1), 102: rot_ok_seed(rot_kl_s2), 103: rot_ok_seed(rot_kl_s3)},
        p_seq, p_sum, ntok, target_z1_macro_rms=1.0, n_boot=200,
    )
    agg_2s_ok = aggregate_rotated_seed_arms(
        {101: rot_ok_seed(rot_kl_s1), 102: rot_ok_seed(rot_kl_s2), 103: rot_ok_seed(rot_kl_s3)},
        p_seq, p_sum, ntok, target_z1_macro_rms=1.0,
        target_z1_act_macro_pre_rms=1.0, target_z1_down_macro_pre_rms=1.0, n_boot=200,
    )
    nat_r78 = (0.75 + 0.01 * rng.standard_normal(n)).tolist()
    rot_r78 = (0.70 + 0.01 * rng.standard_normal(n)).tolist()

    arms_base: Dict[str, Any] = {
        "sym_excl__zone1": {"kl_per_seq": nat_kl},
        "full_mlp_outscale_global_z1match": {"kl_per_seq": full_kl},
        "rotated_zone1_global_z1match": agg_ok,
        "rotated_zone1_2scale_z1match": agg_2s_ok,
        "native_rand7.8_z1match": {"kl_per_seq": nat_r78},
        "rotated_rand7.8_z1match": {"kl_per_seq": rot_r78},
    }
    gates_all_ok: Dict[str, Any] = {
        "full_mlp_outscale_global_z1match": {"ratio": 0.84, "valid": False, "status": "write_match_miss_does_not_count"},
        "rotated_zone1_global_z1match": agg_ok["write_match_gate"],
        "rotated_zone1_2scale_z1match": agg_2s_ok["write_match_gate"],
        "native_rand7.8_z1match": {"ratio": 1.00, "valid": True, "status": "valid"},
        "rotated_rand7.8_z1match": {"ratio": 1.00, "valid": True, "status": "valid"},
    }

    pc_1, did_1 = build_stage1_comparisons_and_verdicts(arms_base, gates_all_ok, p_seq, (101, 102, 103), n_boot=500)
    # Full MLP outscale missed write match (0.84) -> MUST be write_match_miss_does_not_count!
    assert pc_1["full_mlp_outscale_global_z1match__vs__sym_excl__zone1"]["verdict"] == "write_match_miss_does_not_count"
    # Valid rotated comparison with strong signal across all 3 seeds + 2-scale + DiD -> native_basis_privileged!
    assert pc_1["sym_excl__zone1__vs__rotated_zone1_global_z1match"]["verdict"] == "native_basis_privileged"
    assert did_1 is not None and did_1["valid_write_match"] is True

    # Break ONLY `native_rand7.8_z1match` write gate -> headline rotated verdict AND rot_did MUST fail!
    gates_did_bad = dict(gates_all_ok)
    gates_did_bad["native_rand7.8_z1match"] = {"ratio": 0.85, "valid": False, "status": "write_match_miss_does_not_count"}
    pc_2, did_2 = build_stage1_comparisons_and_verdicts(arms_base, gates_did_bad, p_seq, (101, 102, 103), n_boot=500)
    assert pc_2["sym_excl__zone1__vs__rotated_zone1_global_z1match"]["verdict"] == "write_match_miss_does_not_count"
    assert did_2 is not None and did_2["verdict"] == "write_match_miss_does_not_count"

    # Break ONLY 2-scale component write gate -> headline rotated verdict MUST fail!
    arms_2s_bad = dict(arms_base)
    arms_2s_bad["rotated_zone1_2scale_z1match"] = agg_2s_comp_miss
    gates_2s_bad = dict(gates_all_ok)
    gates_2s_bad["rotated_zone1_2scale_z1match"] = agg_2s_comp_miss["write_match_gate"]
    pc_3, _ = build_stage1_comparisons_and_verdicts(arms_2s_bad, gates_2s_bad, p_seq, (101, 102, 103), n_boot=500)
    assert pc_3["sym_excl__zone1__vs__rotated_zone1_2scale_z1match"]["verdict"] == "write_match_miss_does_not_count"
    assert pc_3["sym_excl__zone1__vs__rotated_zone1_global_z1match"]["verdict"] == "write_match_miss_does_not_count"

    # (d) Huge rotation variance across K=3 seeds (despite narrow prompt noise) -> NOT native_basis_privileged!
    v_high_rot_sd = evaluate_rotated_basis_verdict(
        nat_kl_per_seq=[0.40] * n,
        rot_kl_per_seed_per_seq=[[0.20] * n, [0.50] * n, [0.80] * n],  # mean 0.50 > 0.40, huge rot SD!
        parent_kl_per_seq=p_seq,
        rot_write_gates_per_seed=[{"ratio": 1.0, "valid": True}] * 3,
        n_boot=500,
    )
    assert v_high_rot_sd["valid_write_match"] is True
    assert v_high_rot_sd["one_draw_t_test"]["passes_05"] is False
    assert v_high_rot_sd["verdict"] == "unresolved"


# ---------------------------------------------------------------------------
# 14. Audit Gate 1A P0-3 & P1/P2 Guards: Tolerances, Stage 1D bs=1 Fallback & Rollback
# ---------------------------------------------------------------------------

def test_tolerances_stage1d_bs1_propagation_and_context_rollback(tmp_path: Path) -> None:
    parent, donor = _make_synthetic_olmo2_pair(seed=71)
    p_ad = MLPAdapter.from_model(parent)
    d_ad = MLPAdapter.from_model(donor)
    part = partition_model_state_dict_keys(parent, p_ad)

    # 1. Default FP32 rotation gate tolerances are rel_tol=1e-4, kl_tol=1e-6
    q_map, _ = build_layer_rotations_fp32(p_ad.n_layers, p_ad.d_mlp, rot_seed=101, device=torch.device("cpu"))
    ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=torch.long)
    gate32 = verify_rotated_basis_algebraic_gates(parent, donor, p_ad, d_ad, q_map, ids, mlp_keys=part["mlp_keys"])
    assert gate32["rel_tol"] == pytest.approx(1e-4)
    assert gate32["kl_tol"] == pytest.approx(1e-6)

    # 2. Partial `__enter__` failure rollback in StateDictSwapContext, InterpolatedStateDictSwapContext & hooks
    orig_w0 = parent.model.layers[0].mlp.gate_proj.weight.detach().clone()
    bad_keys = [part["mlp_keys"][0], "nonexistent.key.that.fails"]
    with pytest.raises(KeyError):
        with StateDictSwapContext(parent, donor, bad_keys, verify_restore=True):
            pass
    assert torch.equal(parent.model.layers[0].mlp.gate_proj.weight, orig_w0)

    with pytest.raises(KeyError):
        with InterpolatedStateDictSwapContext(parent, donor, bad_keys, alpha=0.5, verify_restore=True):
            pass
    assert torch.equal(parent.model.layers[0].mlp.gate_proj.weight, orig_w0)

    # UnifiedV6TransplantContext rollback if q_map is missing layer 1 (fails midway after registering layer 0 hooks!)
    hooks_before = len(parent.model.layers[0].mlp._forward_hooks)
    with pytest.raises(KeyError):
        with UnifiedV6TransplantContext(p_ad, d_ad, "rotated_identity_m1", q_map={0: q_map[0]}):
            pass
    assert len(parent.model.layers[0].mlp._forward_hooks) == hooks_before

    # 3. Stage 1D propagates `effective_max_bs_override=1` AND enforces tightened bf16 `kl_tol=0.005`!
    dev_rollouts = _make_synthetic_rollouts(4, seed=73)
    kl_rollouts = _make_synthetic_rollouts(4, seed=79)
    shards_dir = tmp_path / "shards"
    st1b = run_kl_transition_stage(
        stage_name="stage1b", parent_key="sft", donor_key="instruct", arm_list=STAGE1AB_ARMS,
        shards_dir=shards_dir, dev_rollouts=dev_rollouts, kl_rollouts=kl_rollouts,
        rollouts_sha256="sha_bs1_test", pad_token_id=63, device=torch.device("cpu"),
        base_config={"test": "bs1_prop"}, rot_seeds=(101,), max_batch_tokens=256, max_kl_bs=4,
        n_boot=100, parent_model_override=parent, donor_model_override=donor,
    )
    parent_bf16 = copy.deepcopy(parent).to(torch.bfloat16).eval()
    donor_bf16 = copy.deepcopy(donor).to(torch.bfloat16).eval()
    st1d = run_stage1d_estimand_and_precision_bridge(
        transition_name="sft_to_instruct", parent_key="sft", donor_key="instruct",
        calib_json=st1b["calibration"], calib_pt_path=st1b["calib_pt_path"],
        bridge_rollouts=kl_rollouts[:4], shards_dir=shards_dir, pad_token_id=63,
        device=torch.device("cpu"), base_config={"test": "bs1_prop"}, rot_seed=101,
        max_batch_tokens=256, max_kl_bs=4, effective_max_bs_override=1,
        parent_fp32_override=parent, donor_fp32_override=donor,
        parent_bf16_override=parent_bf16, donor_bf16_override=donor_bf16,
    )
    assert st1d["effective_max_bs"] == 1
    assert st1d["rot_m1_gate_bf16"]["kl_tol"] == pytest.approx(0.005)
    assert st1d["rot_m1_gate_bf16"]["passed"] is True


# ---------------------------------------------------------------------------
# 15. Audit Gate 1A P0-5 & P0-6 (Codex): Transitive Fingerprints & Tampered `.pt` Guard
# ---------------------------------------------------------------------------

def test_transitive_fingerprints_and_tampered_calib_pt_raises(tmp_path: Path) -> None:
    parent, donor = _make_synthetic_olmo2_pair(seed=83)
    dev_rollouts = _make_synthetic_rollouts(4, seed=89)
    kl_rollouts = _make_synthetic_rollouts(4, seed=97)
    shards_dir = tmp_path / "shards"

    st1b = run_kl_transition_stage(
        stage_name="stage1b", parent_key="sft", donor_key="instruct", arm_list=STAGE1C_ARMS,
        shards_dir=shards_dir, dev_rollouts=dev_rollouts, kl_rollouts=kl_rollouts,
        rollouts_sha256="sha_fp_test", pad_token_id=63, device=torch.device("cpu"),
        base_config={"test": "fp_pt"}, rot_seeds=(101,), max_batch_tokens=256, max_kl_bs=2,
        n_boot=100, parent_model_override=parent, donor_model_override=donor,
    )

    # Transitive dependency files: v6_common.py, mlp_adapter.py, AND v6_exp2 script MUST be hashed!
    fhash_keys = list(st1b["fingerprint_details"]["file_hashes"].keys())
    assert any(k.startswith("v6_common.py::") for k in fhash_keys)
    assert any(k.startswith("mlp_adapter.py::") for k in fhash_keys)
    assert any(k.startswith("v6_exp2_olmo2_replication_and_capability.py::") for k in fhash_keys)

    # Verified load succeeds on authentic `.pt`
    pt_path = Path(st1b["calib_pt_path"])
    loaded, fsha, tsha = load_verified_calib_pt(
        pt_path,
        expected_fingerprint=st1b["run_fingerprint"],
        expected_full=st1b["run_fingerprint_full"],
        expected_file_sha256=st1b["calib_pt_sha256"],
    )
    assert fsha == st1b["calib_pt_sha256"]
    assert tsha == st1b["calib_tensors_content_sha256"]
    assert loaded["run_fingerprint"] == st1b["run_fingerprint"]
    assert loaded["run_fingerprint_full"] == st1b["run_fingerprint_full"]

    # 1. Stale fingerprint mismatch MUST raise ValueError!
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        load_verified_calib_pt(pt_path, expected_fingerprint="0000deadbeef0000")

    # 2. Tampering a single tensor value inside `.pt` (even keeping run_fingerprint!) MUST raise ValueError!
    tampered_path = tmp_path / "tampered.pt"
    bad_payload = copy.deepcopy(loaded)
    bad_payload["tau_map"][0] = bad_payload["tau_map"][0] + 1.0
    torch.save(bad_payload, tampered_path)
    with pytest.raises(ValueError, match="Tampered calibration tensors"):
        load_verified_calib_pt(
            tampered_path,
            expected_fingerprint=st1b["run_fingerprint"],
            expected_full=st1b["run_fingerprint_full"],
        )

    # 3. Replacing `.pt` with a DIFFERENT valid-fingerprint `.pt` MUST raise ValueError via file SHA check
    #    in downstream Stage 1D, and if JSON SHA were cleared, downstream Stage 1D fingerprint MUST STILL change!
    alt_pt_path = tmp_path / "alt_calib.pt"
    alt_payload = {
        "tau_map": {k: v + 0.25 for k, v in loaded["tau_map"].items()},
        "tau_tilde_by_seed": loaded["tau_tilde_by_seed"],
    }
    atomic_save_verified_calib_pt(
        alt_pt_path, alt_payload,
        run_fingerprint=st1b["run_fingerprint"],
        run_fingerprint_full=st1b["run_fingerprint_full"],
    )
    parent_bf16 = copy.deepcopy(parent).to(torch.bfloat16).eval()
    donor_bf16 = copy.deepcopy(donor).to(torch.bfloat16).eval()
    with pytest.raises(ValueError, match="file SHA-256 mismatch"):
        run_stage1d_estimand_and_precision_bridge(
            transition_name="sft_to_instruct", parent_key="sft", donor_key="instruct",
            calib_json=st1b["calibration"], calib_pt_path=alt_pt_path,
            bridge_rollouts=kl_rollouts[:2], shards_dir=shards_dir, pad_token_id=63,
            device=torch.device("cpu"), base_config={"test": "fp_pt"}, rot_seed=101,
            max_batch_tokens=256, max_kl_bs=2,
            parent_fp32_override=parent, donor_fp32_override=donor,
            parent_bf16_override=parent_bf16, donor_bf16_override=donor_bf16,
        )

    # Even if calib_pt_sha256 were omitted from JSON, hashing actual `.pt` content changes downstream rfp!
    cal_no_fsha = dict(st1b["calibration"])
    cal_no_fsha.pop("calib_pt_sha256", None)
    r_orig = run_stage1d_estimand_and_precision_bridge(
        transition_name="sft_to_instruct", parent_key="sft", donor_key="instruct",
        calib_json=cal_no_fsha, calib_pt_path=pt_path,
        bridge_rollouts=kl_rollouts[:2], shards_dir=shards_dir, pad_token_id=63,
        device=torch.device("cpu"), base_config={"test": "fp_pt_diff"}, rot_seed=101,
        max_batch_tokens=256, max_kl_bs=2,
        parent_fp32_override=parent, donor_fp32_override=donor,
        parent_bf16_override=parent_bf16, donor_bf16_override=donor_bf16,
    )
    r_alt = run_stage1d_estimand_and_precision_bridge(
        transition_name="sft_to_instruct", parent_key="sft", donor_key="instruct",
        calib_json=cal_no_fsha, calib_pt_path=alt_pt_path,
        bridge_rollouts=kl_rollouts[:2], shards_dir=shards_dir, pad_token_id=63,
        device=torch.device("cpu"), base_config={"test": "fp_pt_diff"}, rot_seed=101,
        max_batch_tokens=256, max_kl_bs=2,
        parent_fp32_override=parent, donor_fp32_override=donor,
        parent_bf16_override=parent_bf16, donor_bf16_override=donor_bf16,
    )
    assert r_orig["run_fingerprint"] != r_alt["run_fingerprint"]


def test_gate1b_fail_closed_single_rotation_and_missing_subcontrols() -> None:
    """Gate 1b closure: K=1, standalone DiD, and missing DiD/2-scale MUST fail closed (never emit native_basis_privileged)."""
    n = 16
    p_seq = np.full(n, 1.0, dtype=np.float64)
    nat_seq = np.full(n, 0.5, dtype=np.float64)
    rot_k1 = [np.full(n, 0.8, dtype=np.float64)]
    rot_k3 = [np.full(n, 0.80, dtype=np.float64), np.full(n, 0.81, dtype=np.float64), np.full(n, 0.79, dtype=np.float64)]
    good_g = {"ratio": 1.0, "valid": True, "status": "valid", "bounds": [0.97, 1.03]}

    # 1. K=1 MUST return single_rotation_does_not_count (even with strong gap & valid write)
    v_k1 = evaluate_rotated_basis_verdict(
        nat_seq, rot_k1, p_seq, [good_g], n_boot=200, seed=42, require_subcontrols=False
    )
    assert v_k1["verdict"] == "single_rotation_does_not_count"

    # 2. K=3 with missing DiD/2-scale (e.g. Stage 1C) MUST return unresolved (NOT native_basis_privileged or basis_invariant!)
    v_no_sub = evaluate_rotated_basis_verdict(
        nat_seq, rot_k3, p_seq, [good_g, good_g, good_g], n_boot=200, seed=42, require_subcontrols=True
    )
    assert v_no_sub["verdict"] == "unresolved"
    # Even when native == rotated (equivalent 2-scale!), missing DiD MUST return unresolved when require_subcontrols=True
    ts_eq = evaluate_rotated_basis_verdict(
        nat_seq, [nat_seq, nat_seq, nat_seq], p_seq, [good_g, good_g, good_g],
        n_boot=200, seed=42, require_subcontrols=False
    )
    assert ts_eq["verdict"] == "basis_invariant"
    v_eq_no_did = evaluate_rotated_basis_verdict(
        nat_seq, [nat_seq, nat_seq, nat_seq], p_seq, [good_g, good_g, good_g],
        n_boot=200, seed=42, two_scale_subverdict=ts_eq, require_subcontrols=True
    )
    assert v_eq_no_did["verdict"] == "unresolved"

    # 3. build_stage1_comparisons_and_verdicts: unfiltered K=1 & standalone DiD MUST return single_rotation_does_not_count
    arms_out = {
        "sym_excl__zone1": {"kl_per_seq": nat_seq.tolist(), "write_stats": {"macro_post_rmsnorm_write_rms": 0.05}},
        "unfiltered__zone1": {"kl_per_seq": nat_seq.tolist(), "write_stats": {"macro_post_rmsnorm_write_rms": 0.05}},
        "unfiltered__rotated_zone1_global_z1match": {"kl_per_seq": rot_k1[0].tolist(), "write_stats": {"macro_post_rmsnorm_write_rms": 0.05}},
        "native_rand7.8_z1match": {"kl_per_seq": np.full(n, 0.9, dtype=np.float64).tolist(), "write_stats": {"macro_post_rmsnorm_write_rms": 0.05}},
        "rotated_rand7.8_z1match": {"kl_per_seq": np.full(n, 0.9, dtype=np.float64).tolist(), "write_stats": {"macro_post_rmsnorm_write_rms": 0.05}},
        "rotated_zone1_global_z1match": {
            "seeds": [101, 102, 103],
            "per_seed": {str(s): {"kl_per_seq": rot_k3[i].tolist()} for i, s in enumerate([101, 102, 103])},
            "write_match_gate": {"valid": True, "per_seed_gates": {str(s): good_g for s in [101, 102, 103]}},
        },
    }
    w_gates = {
        "unfiltered__rotated_zone1_global_z1match": good_g,
        "native_rand7.8_z1match": good_g,
        "rotated_rand7.8_z1match": good_g,
        "rotated_zone1_global_z1match": {"valid": True, "per_seed_gates": {str(s): good_g for s in [101, 102, 103]}},
    }
    pc, rot_did = build_stage1_comparisons_and_verdicts(
        arms_out, w_gates, p_seq.tolist(), (101, 102, 103), n_boot=200, seed=42
    )
    assert pc["unfiltered__zone1__vs__unfiltered__rotated_zone1_global_z1match"]["verdict"] == "single_rotation_does_not_count"
    assert rot_did is not None and rot_did["verdict"] == "single_rotation_does_not_count"
    # Headline without 2-scale subverdict ALSO fails closed to unresolved!
    assert pc["sym_excl__zone1__vs__rotated_zone1_global_z1match"]["verdict"] == "unresolved"
