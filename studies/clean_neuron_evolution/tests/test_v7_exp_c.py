"""Comprehensive CPU unit test suite for V7 Kill-Test C (`v7_exp_c_fulldose_gsm8k.py`).

Tests every Gate 0 requirement on fast CPU synthetic tiny-OLMo models with ZERO network downloads:
  1. Exhaustive parameter partition for `non_mlp_only` (both untied & tied `embed_tokens`/`lm_head`).
  2. Canonical `dare_weight_7.8` unbiasedness & Frobenius inflation (~1/sqrt(0.078) ≈ 3.58x),
     plus `dare_weight_7.8_wmatch` live coupled per-layer calibration & rollback.
  3. `zone1` / `zone2` / `static_rand_neuron_7.8` unfiltered Policy-2 vs `sym_excl`, exact
     additive decomposition `zone1 + zone2 == full_mlp` at s=1.0, and static neuron count `k=859/11008`.
  4. Live-mask coupled calibration + RMSNorm sphere-ceiling infeasibility (`dose_infeasible_unresolved=True`)
     + held-out `dev_val` undershoot (`<0.97`) and overshoot (`>1.03`) detection.
  5. `full_mlp_overscale` hook matches `zone1(all_ones)` bit-for-bit at s in {1.5, 2.0, 2.7}.
  6. True BF16-delivered vs FP32-ideal replay audit (fixing V6:2407 bug), exact `[p-1 : p+g-1]`
     slicing, `sft_parent` cosine = `None`, and Replay Fidelity Gate catching injected position & mask bugs.
  7. 4-tier parser parity against `audit_exp2_stage2a_parser.py` + exact McNemar + Holm correction +
     all 3 verdict branches (`SUFFICIENCY`, `FAILURE`, `INFEASIBLE/INCONCLUSIVE`) + 4-cell additivity.
  8. Exact `n=256` fixed random index set reproducibility, `dev=[1287:1319]` disjointness from
     `pass=[0:1287]`, Stage C0 bit-exact parity gate (pass & loud failure on 1-token diff),
     repetition-loop detector, CLI parsing, and end-to-end synthetic Stage C1->C2->C3->C4 smoke.
"""

from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from studies.clean_neuron_evolution.lib.mlp_adapter import MLPAdapter
from studies.clean_neuron_evolution.v6_physics.audit_exp2_stage2a_parser import (
    _extract_inline_answer as audit_extract_inline_answer,
)
from studies.clean_neuron_evolution.v6_physics.v6_common import (
    atomic_write_json,
    exact_mcnemar_pvalue,
    parse_gsm8k_completion,
)
from studies.clean_neuron_evolution.v6_physics.v6_exp2_olmo2_replication_and_capability import (
    build_layer_rotations_fp32,
    precompute_mlp_dw_for_decode,
)
from studies.clean_neuron_evolution.v7_findings.v7_exp_c_fulldose_gsm8k import (
    DARE_P,
    FIXED_SUBSET_N,
    FIXED_SUBSET_SEED,
    PRIMARY_FOCAL_HOLM_ARMS,
    STATIC_RAND_P,
    TIER_NAMES,
    V6_CALIB_STAGE1B_FINGERPRINT,
    V6_RECORDED_GPU_NAME_SUBSTR,
    V6_STAGE2A_FINGERPRINT,
    V6_STAGE2A_SHARD_NAMES,
    DAREMLPWeightContext,
    TiedAwareStateDictSwapContext,
    UnifiedV7HookContext,
    WeightSpaceReplayAuditContext,
    _evaluate_c0_parity_status,
    _evaluate_heldout_write_validation,
    audit_arm_on_policy_replay,
    build_dare_mlp_deltas_fp32,
    build_static_rand_neuron_masks,
    build_v6_layer_rotations_on_device_offload_cpu,
    build_v7_exp_c_splits,
    calibrate_dare_wmatch_live_coupled,
    calibrate_live_coupled_perlayer_scales,
    classify_arm_verdict,
    compute_4cell_additivity_interaction,
    compute_c1_calib_hash,
    compute_c3_fingerprint,
    detect_repetition_loop,
    evaluate_dev_collapse_screen,
    evaluate_dual_kl_on_rollouts_fp64,
    evaluate_overscale_damage_control_integrity,
    extract_donor_mlp_weights_native,
    extract_mlp_weights_cpu_fp32,
    extract_mlp_weights_cpu_native,
    extract_post_norms_cpu,
    holm_bonferroni_adjust,
    is_eligible_full_dose_focal_arm,
    load_v6_stage1b_calibration,
    load_verified_c1_artifact,
    load_verified_c2_manifest,
    load_verified_c3_artifact,
    measure_full_mlp_target_writes,
    paired_contrast_stats,
    parse_args,
    parse_gsm8k_4tier,
    parse_stages_arg,
    partition_model_state_dict_with_ties,
    resolve_effective_out_dir,
    run_replay_fidelity_gate,
    run_stage_c0_parity_gate,
    run_stage_c1_calib_and_dev_screen,
    run_stage_c2_generate,
    run_stage_c3_replay_audit,
    run_stage_c4_score_and_decide,
    score_records_4tier,
    select_dose_matched_overscale_control,
    select_fixed_random_subset_indices,
)


# ---------------------------------------------------------------------------
# Synthetic Tiny 2-Layer Post-RMSNorm SwiGLU OLMo-2 Model (CPU, zero network)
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
            key_pad = (attention_mask == 0).unsqueeze(1).unsqueeze(2)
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
    def __init__(
        self,
        vocab: int = 64,
        d_model: int = 16,
        d_ff: int = 32,
        n_layers: int = 2,
        max_position_embeddings: int = 128,
        tie_embeddings: bool = False,
    ):
        super().__init__()
        self.config = SimpleNamespace(
            model_type="olmo2",
            vocab_size=vocab,
            max_position_embeddings=max_position_embeddings,
            use_cache=False,
            eos_token_id=62,
            pad_token_id=63,
        )
        self.generation_config = SimpleNamespace(use_cache=False)
        self.model = _TinyOLMo2Backbone(vocab, d_model, d_ff, n_layers)
        self.lm_head = nn.Linear(d_model, vocab, bias=False)
        if tie_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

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
        # Hash the full prompt so distinct questions produce distinct token sequences
        h = sum((idx + 1) * ord(c) for idx, c in enumerate(text))
        n_tok = 5 + (h % 5)
        return [1 + ((h + 13 * i + ord(text[(h + i) % len(text)])) % 55) for i in range(n_tok)]

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        del skip_special_tokens
        if not ids:
            return ""
        val = int(ids[0]) % 5
        return f"Step 1.\nAnswer: {val}"


def _make_tiny_pair(
    seed: int = 17,
    d_model: int = 16,
    d_ff: int = 64,
    vocab: int = 64,
    n_layers: int = 2,
    tie_embeddings: bool = False,
    delta_scale: float = 0.08,
    dtype: torch.dtype = torch.float32,
) -> Tuple[_TinyOLMo2ForCausalLM, _TinyOLMo2ForCausalLM]:
    torch.manual_seed(seed)
    sft = _TinyOLMo2ForCausalLM(
        vocab=vocab, d_model=d_model, d_ff=d_ff, n_layers=n_layers, tie_embeddings=tie_embeddings
    ).eval()
    with torch.no_grad():
        for l in range(n_layers):
            sft.model.layers[l].post_feedforward_layernorm.weight.copy_(0.7 + 0.6 * torch.rand(d_model))
    donor = copy.deepcopy(sft).eval()
    if tie_embeddings:
        donor.lm_head.weight = donor.model.embed_tokens.weight
    with torch.no_grad():
        seen_ptrs = set()
        for p in donor.parameters():
            if p.data_ptr() in seen_ptrs:
                continue
            seen_ptrs.add(p.data_ptr())
            p.add_(delta_scale * torch.randn_like(p))
    return sft.to(dtype=dtype), donor.to(dtype=dtype)


def _make_synthetic_rows(n: int = 40) -> List[Dict[str, Any]]:
    return [
        {"question": f"What is {i} + {i + 1}?", "answer": f"Compute.\n#### {2 * i + 1}"}
        for i in range(n)
    ]


def _make_synthetic_rollouts(n: int = 8, p_len: int = 6, g_len: int = 6, seed: int = 5) -> List[Dict[str, Any]]:
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        pl = p_len + (i % 3)
        gl = g_len + (i % 2)
        p_ids = [int(x) for x in rng.integers(1, 55, size=pl)]
        g_ids = [int(x) for x in rng.integers(1, 55, size=gl - 1)] + [62]
        out.append({
            "problem_id": f"test_{100 + i}",
            "dataset_index": 100 + i,
            "prompt_token_ids": p_ids,
            "generated_token_ids": g_ids,
            "n_prompt_tokens": pl,
            "n_gen_tokens": gl,
            "finish_reason": "eos",
            "stop_token_id": 62,
            "hit_cap": False,
            "raw_text": f"Step.\nAnswer: {i % 5}",
            "gold": float(i % 5),
        })
    return out


# ---------------------------------------------------------------------------
# Test 1: Exhaustive Parameter Partition & Tied Alias Handling (`non_mlp_only`)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("tie_embeddings", [False, True])
def test_non_mlp_only_exhaustive_partition_and_tied_aliases(tie_embeddings: bool):
    sft, donor = _make_tiny_pair(seed=11, tie_embeddings=tie_embeddings)
    sft_ad = MLPAdapter.from_model(sft)
    part = partition_model_state_dict_with_ties(sft, sft_ad)

    mlp_set = set(part["mlp_keys"])
    non_set = set(part["non_mlp_keys"])
    all_set = set(sft.state_dict().keys())

    assert mlp_set.isdisjoint(non_set)
    assert (mlp_set | non_set) == all_set
    assert any("post_feedforward_layernorm" in k for k in non_set)
    assert not any("post_feedforward_layernorm" in k for k in mlp_set)
    assert "model.embed_tokens.weight" in non_set
    assert "lm_head.weight" in non_set
    assert "model.norm.weight" in non_set

    if tie_embeddings:
        assert part["n_tied_groups"] == 1
        assert ["lm_head.weight", "model.embed_tokens.weight"] in part["tied_groups"]
    else:
        assert part["n_tied_groups"] == 0

    sft_orig_sd = {k: v.clone() for k, v in sft.state_dict().items()}
    donor_sd = {k: v.clone() for k, v in donor.state_dict().items()}

    with TiedAwareStateDictSwapContext(
        sft, donor, part["non_mlp_keys"], verify_partition_untouched=part["mlp_keys"], verify_restore=True
    ):
        cur_sd = sft.state_dict()
        for k in part["non_mlp_keys"]:
            assert torch.equal(cur_sd[k], donor_sd[k]), f"non_mlp key {k} not copied from donor"
        for k in part["mlp_keys"]:
            assert torch.equal(cur_sd[k], sft_orig_sd[k]), f"mlp key {k} unexpectedly modified"
        if tie_embeddings:
            assert sft.lm_head.weight.data_ptr() == sft.model.embed_tokens.weight.data_ptr()

    # Exact rollback after exit
    for k, v in sft.state_dict().items():
        assert torch.equal(v, sft_orig_sd[k]), f"Key {k} failed to restore on exit"


# ---------------------------------------------------------------------------
# Test 2: Canonical `dare_weight_7.8` & Write-Matched `dare_weight_7.8_wmatch`
# ---------------------------------------------------------------------------

def test_dare_weight_unbiasedness_frobenius_inflation_and_wmatch():
    sft, donor = _make_tiny_pair(seed=21, d_model=32, d_ff=128, n_layers=2, delta_scale=0.06)
    sft_ad = MLPAdapter.from_model(sft)
    donor_ad = MLPAdapter.from_model(donor)

    # 1. Single-seed Frobenius norm inflation ≈ 1 / sqrt(0.078) ≈ 3.5806x
    deltas, stats = build_dare_mlp_deltas_fp32(sft_ad, donor_ad, p=DARE_P, seed=101)
    expected_ratio = 1.0 / math.sqrt(DARE_P)
    assert abs(stats["theoretical_frobenius_ratio"] - expected_ratio) < 1e-9
    assert 0.06 < stats["empirical_keep_frac"] < 0.095
    assert 3.0 < stats["realized_frobenius_ratio_fp32"] < 4.2

    # 2. Monte Carlo unbiasedness across 60 seeds: E[dW'] == dW
    accum = torch.zeros_like(deltas[0]["gate_proj.weight"])
    n_mc = 60
    for s in range(1000, 1000 + n_mc):
        d_s, _ = build_dare_mlp_deltas_fp32(sft_ad, donor_ad, p=DARE_P, seed=s)
        accum += d_s[0]["gate_proj.weight"]
    mc_mean = accum / n_mc
    true_dw = donor_ad.layers[0].mlp.gate_proj.weight.detach() - sft_ad.layers[0].mlp.gate_proj.weight.detach()
    rel_bias = float((mc_mean - true_dw).norm().item() / true_dw.norm().item())
    # Standard error of MC mean for p=0.078 over 60 seeds is ~sqrt((1/0.078 - 1)/60) ≈ 0.44
    assert rel_bias < 0.70

    # 3. DAREMLPWeightContext applies & restores bit-for-bit
    orig_w0 = sft_ad.layers[0].mlp.down_proj.weight.detach().clone()
    with DAREMLPWeightContext(sft_ad, deltas, gamma_map={0: 0.5, 1: 0.5}, verify_restore=True):
        expected_w0 = orig_w0 + 0.5 * deltas[0]["down_proj.weight"]
        assert torch.allclose(sft_ad.layers[0].mlp.down_proj.weight, expected_w0, atol=1e-6)
    assert torch.equal(sft_ad.layers[0].mlp.down_proj.weight, orig_w0)

    # 4. Write-matched DARE calibration converges close to full_mlp target
    precomp_dw = precompute_mlp_dw_for_decode(sft_ad, donor_ad)
    rollouts = _make_synthetic_rollouts(n=12, p_len=6, g_len=6, seed=31)
    cal_r, val_r = rollouts[:6], rollouts[6:]
    dev = torch.device("cpu")
    tgt_cal = measure_full_mlp_target_writes(sft, sft_ad, precomp_dw, cal_r, 63, dev, max_position_embeddings=128)
    tgt_val = measure_full_mlp_target_writes(sft, sft_ad, precomp_dw, val_r, 63, dev, max_position_embeddings=128)

    wmatch = calibrate_dare_wmatch_live_coupled(
        sft, sft_ad, deltas, cal_r, val_r,
        tgt_cal["per_layer_ideal_fp32"], tgt_val["per_layer_ideal_fp32"],
        63, dev, gamma_max=4.0, max_coupled_iters=3, max_position_embeddings=128,
    )
    assert not wmatch["dose_infeasible_unresolved"]
    # Calibrated gamma should shrink canonical DARE (~3.58x norm) down toward < 1.0
    assert all(0.05 < float(g) < 1.5 for g in wmatch["per_layer_gammas"].values())
    assert 0.90 <= wmatch["coupled_history"][-1]["dev_cal_macro_ratio"] <= 1.10


# ---------------------------------------------------------------------------
# Test 3: `zone1` / `zone2` / `static_rand_neuron_7.8` Additive Decomposition & Policies
# ---------------------------------------------------------------------------

def test_zone1_zone2_additive_decomposition_and_static_rand_masks():
    # Verify OLMo-2 exact k = round(0.078 * 11008) == 859
    olmo_masks, olmo_meta = build_static_rand_neuron_masks(n_layers=2, d_mlp=11008, p=STATIC_RAND_P, seed=201)
    assert olmo_meta["k_per_layer"] == 859
    assert int(olmo_masks[0].sum().item()) == 859
    olmo_masks_b, _ = build_static_rand_neuron_masks(n_layers=2, d_mlp=11008, p=STATIC_RAND_P, seed=202)
    assert not torch.equal(olmo_masks[0], olmo_masks_b[0])

    # Verify additive decomposition: dy_zone1(unfiltered, s=1) + dy_zone2(unfiltered, s=1) == dy_full_mlp(s=1)
    sft, donor = _make_tiny_pair(seed=41, d_model=16, d_ff=32, n_layers=1)
    sft_ad = MLPAdapter.from_model(sft)
    donor_ad = MLPAdapter.from_model(donor)
    precomp_dw = precompute_mlp_dw_for_decode(sft_ad, donor_ad)

    x_ids = torch.randint(1, 55, (2, 8))
    tau_map = {0: torch.full((32,), 0.15, dtype=torch.float32)}

    def _capture_mlp_out(ctx: Optional[UnifiedV7HookContext]) -> torch.Tensor:
        holder: List[torch.Tensor] = []
        if ctx is not None:
            with ctx:
                # Register recorder AFTER intervention hook so we capture the ACTUAL modified output!
                h = sft_ad.layers[0].mlp.register_forward_hook(
                    lambda _m, _i, o: holder.append(o.detach().clone())
                )
                try:
                    _ = sft(x_ids)
                finally:
                    h.remove()
        else:
            h = sft_ad.layers[0].mlp.register_forward_hook(
                lambda _m, _i, o: holder.append(o.detach().clone())
            )
            try:
                _ = sft(x_ids)
            finally:
                h.remove()
        return holder[0]

    y_sft = _capture_mlp_out(None)
    y_full = _capture_mlp_out(
        UnifiedV7HookContext(sft_ad, precomp_dw, "full_mlp_overscale", scale_map={0: 1.0})
    )
    y_z1 = _capture_mlp_out(
        UnifiedV7HookContext(sft_ad, precomp_dw, "zone1", policy="unfiltered_partition", tau_map=tau_map, scale_map={0: 1.0})
    )
    y_z2 = _capture_mlp_out(
        UnifiedV7HookContext(sft_ad, precomp_dw, "zone2", policy="unfiltered_partition", tau_map=tau_map, scale_map={0: 1.0})
    )

    dy_full = y_full - y_sft
    dy_z1 = y_z1 - y_sft
    dy_z2 = y_z2 - y_sft
    # Non-vacuity guards: prove hooks actually modified the returned MLP output!
    assert float(dy_full.abs().max().item()) > 1e-3, "Vacuous test: dy_full is zero!"
    assert float(dy_z1.abs().max().item()) > 1e-3, "Vacuous test: dy_z1 is zero!"
    assert float(dy_z2.abs().max().item()) > 1e-3, "Vacuous test: dy_z2 is zero!"
    dy_sum = dy_z1 + dy_z2
    assert torch.allclose(dy_sum, dy_full, atol=1e-5, rtol=1e-5)

    # Verify symmetric_exclusion zeros tokens when > d_mlp // 2 neurons exceed threshold (tau = -1.0 -> all 32 > -1.0)
    tau_all_exceed = {0: torch.full((32,), -1.0, dtype=torch.float32)}
    y_z1_sym = _capture_mlp_out(
        UnifiedV7HookContext(sft_ad, precomp_dw, "zone1", policy="symmetric_exclusion", tau_map=tau_all_exceed, scale_map={0: 1.0})
    )
    y_z1_unf = _capture_mlp_out(
        UnifiedV7HookContext(sft_ad, precomp_dw, "zone1", policy="unfiltered_partition", tau_map=tau_all_exceed, scale_map={0: 1.0})
    )
    assert torch.allclose(y_z1_sym, y_sft, atol=1e-7), "sym_excl must zero tokens where >50% exceed tau"
    assert torch.allclose(y_z1_unf, y_full, atol=1e-5), "unfiltered zone1 with tau=-1 must equal full_mlp"


# ---------------------------------------------------------------------------
# Test 4: Live-Mask Coupled Calibration, RMSNorm Ceiling Infeasibility & Overshoot
# ---------------------------------------------------------------------------

def test_live_coupled_calibration_rmsnorm_infeasibility_and_overshoot():
    sft, donor = _make_tiny_pair(seed=51, d_model=16, d_ff=32, n_layers=2, delta_scale=0.10)
    sft_ad = MLPAdapter.from_model(sft)
    donor_ad = MLPAdapter.from_model(donor)
    precomp_dw = precompute_mlp_dw_for_decode(sft_ad, donor_ad)
    rollouts = _make_synthetic_rollouts(n=10, p_len=6, g_len=6, seed=52)
    cal_r, val_r = rollouts[:5], rollouts[5:]
    dev = torch.device("cpu")

    tau_map = {l: torch.full((32,), 0.25, dtype=torch.float32) for l in range(2)}
    tgt_cal = measure_full_mlp_target_writes(sft, sft_ad, precomp_dw, cal_r, 63, dev, max_position_embeddings=128)
    tgt_val = measure_full_mlp_target_writes(sft, sft_ad, precomp_dw, val_r, 63, dev, max_position_embeddings=128)

    # 1. Feasible live-mask calibration on zone2
    cal_ok = calibrate_live_coupled_perlayer_scales(
        sft, sft_ad, precomp_dw, "zone2", cal_r, val_r,
        tgt_cal["per_layer_ideal_fp32"], tgt_val["per_layer_ideal_fp32"],
        63, dev, policy="unfiltered_partition", tau_map=tau_map,
        max_coupled_iters=4, max_position_embeddings=128,
    )
    assert cal_ok["mask_mode"] == "live"
    assert cal_ok["dose_infeasible_unresolved"] is False
    assert 0.98 <= cal_ok["coupled_history"][-1]["dev_cal_macro_ratio"] <= 1.02

    # 2. Unreachable target above RMSNorm sphere ceiling -> dose_infeasible_unresolved=True!
    huge_target = {l: 500.0 for l in range(2)}
    cal_infeas = calibrate_live_coupled_perlayer_scales(
        sft, sft_ad, precomp_dw, "zone1", cal_r, val_r,
        huge_target, huge_target, 63, dev,
        policy="unfiltered_partition", tau_map=tau_map,
        max_coupled_iters=2, max_position_embeddings=128,
    )
    assert cal_infeas["dose_infeasible_unresolved"] is True
    assert cal_infeas["infeasible_layers"] == [0, 1]
    assert cal_infeas["write_match_valid"] is False
    for l in range(2):
        rec = cal_infeas["per_layer_records"][str(l)]
        assert rec["dose_infeasible_unresolved"] is True
        assert rec["solver_status"] == "no_bracket_in_search"

    # 3. Held-out validation detects BOTH undershoot (<0.97) AND overshoot (>1.03)
    val_over = _evaluate_heldout_write_validation(
        achieved_per_layer={0: 1.00, 1: 1.08},
        target_per_layer={0: 1.00, 1: 1.00},
        infeasible_layers=[],
    )
    assert val_over["overshoot_layers"] == [1]
    assert val_over["undershoot_layers"] == []
    assert val_over["write_match_valid"] is False

    val_under = _evaluate_heldout_write_validation(
        achieved_per_layer={0: 0.92, 1: 1.00},
        target_per_layer={0: 1.00, 1: 1.00},
        infeasible_layers=[],
    )
    assert val_under["undershoot_layers"] == [0]
    assert val_under["overshoot_layers"] == []
    assert val_under["write_match_valid"] is False

    val_pass = _evaluate_heldout_write_validation(
        achieved_per_layer={0: 0.99, 1: 1.02},
        target_per_layer={0: 1.00, 1: 1.00},
        infeasible_layers=[],
    )
    assert val_pass["write_match_valid"] is True


# ---------------------------------------------------------------------------
# Test 5: `full_mlp_overscale` Matches `zone1(all_ones)` Bit-For-Bit
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("scale_s", [1.5, 2.0, 2.7])
def test_full_mlp_overscale_matches_zone1_all_ones_bit_for_bit(scale_s: float):
    sft, donor = _make_tiny_pair(seed=61, d_model=16, d_ff=32, n_layers=2)
    sft_ad = MLPAdapter.from_model(sft)
    donor_ad = MLPAdapter.from_model(donor)
    precomp_dw = precompute_mlp_dw_for_decode(sft_ad, donor_ad)
    x_ids = torch.randint(1, 55, (2, 10))
    tau_neg_inf = {l: torch.full((32,), float("-inf"), dtype=torch.float32) for l in range(2)}
    s_map = {l: float(scale_s) for l in range(2)}

    with UnifiedV7HookContext(sft_ad, precomp_dw, "full_mlp_overscale", scale_map=s_map):
        logits_ov = sft(x_ids).logits.detach().clone()

    with UnifiedV7HookContext(
        sft_ad, precomp_dw, "zone1", policy="unfiltered_partition", tau_map=tau_neg_inf, scale_map=s_map
    ):
        logits_z1_all = sft(x_ids).logits.detach().clone()

    assert torch.equal(logits_ov, logits_z1_all), f"Bit-exact mismatch at scale={scale_s}"


# ---------------------------------------------------------------------------
# Test 6: BF16-Delivered Replay Audit, Exact Slicing, Zero Cosine & Fidelity Gate
# ---------------------------------------------------------------------------

def test_replay_audit_bf16_delivered_vs_fp32_ideal_slicing_and_sft_cosine():
    # Use BF16 tiny model with tiny perturbation so FP32 write > 0 while BF16 cast absorbs/differs!
    sft_bf16, donor_bf16 = _make_tiny_pair(
        seed=71, d_model=16, d_ff=32, n_layers=2, delta_scale=1e-4, dtype=torch.bfloat16
    )
    sft_ad = MLPAdapter.from_model(sft_bf16)
    donor_ad = MLPAdapter.from_model(donor_bf16)
    precomp_dw = precompute_mlp_dw_for_decode(sft_ad, donor_ad)
    rollouts = _make_synthetic_rollouts(n=4, p_len=6, g_len=5, seed=72)
    expected_total_cot = sum(r["n_gen_tokens"] for r in rollouts)
    dev = torch.device("cpu")

    # 1. Hooked audit on tiny delta in bf16: delivered BF16 write differs from ideal FP32 write!
    hctx = UnifiedV7HookContext(
        sft_ad, precomp_dw, "full_mlp_overscale",
        scale_map={0: 0.01, 1: 0.01},
        apply_perturbation=True, log_writes=True, collect_distributions=True, collect_cosine=True,
    )
    res_tiny = audit_arm_on_policy_replay(
        sft_bf16, rollouts, pad_token_id=63, device=dev, hook_ctx=hctx, max_position_embeddings=128
    )
    assert res_tiny["per_layer"]["0"]["n_cot_tokens"] == expected_total_cot
    assert res_tiny["macro_ideal_fp32_write_rms"] > 0.0
    # Because delta_scale=1e-4 * scale=0.01 = 1e-6 is far below BF16 ULP (~1e-2), delivered BF16 write collapses to 0!
    assert res_tiny["macro_delivered_bf16_write_rms"] < res_tiny["macro_ideal_fp32_write_rms"]
    assert res_tiny["local_same_input_cosine"]["descriptive_only"] is True
    assert res_tiny["per_problem_delivered_bf16_write_dist"]["n"] == len(rollouts)

    # 2. sft_parent weight-space audit: write == 0.0 and local_same_input_cosine == None!
    sft_mlp_cpu = extract_mlp_weights_cpu_fp32(sft_ad)
    wctx_sft = WeightSpaceReplayAuditContext(
        sft_ad, None, donor_ad, arm_name="sft_parent", sft_mlp_weights_cpu=sft_mlp_cpu, is_zero_mlp_delta=True
    )
    res_sft = audit_arm_on_policy_replay(
        sft_bf16, rollouts, pad_token_id=63, device=dev, weight_audit_ctx=wctx_sft, max_position_embeddings=128
    )
    assert res_sft["macro_delivered_bf16_write_rms"] == 0.0
    assert res_sft["macro_ideal_fp32_write_rms"] == 0.0
    assert res_sft["local_same_input_cosine"]["descriptive_only"] is True
    assert res_sft["local_same_input_cosine"]["macro_mean_across_layers"] is None
    assert res_sft["per_layer"]["0"]["local_same_input_cosine_mean"] is None


def test_replay_fidelity_gate_passes_and_catches_injected_bugs():
    sft, donor = _make_tiny_pair(seed=81, d_model=16, d_ff=32, n_layers=2, delta_scale=0.08)
    sft_ad = MLPAdapter.from_model(sft)
    donor_ad = MLPAdapter.from_model(donor)
    precomp_dw = precompute_mlp_dw_for_decode(sft_ad, donor_ad)
    tau_map = {l: torch.full((32,), 0.2, dtype=torch.float32) for l in range(2)}
    scale_map = {0: 1.4, 1: 1.3}
    prompts = [[1 + ((i * 7 + j) % 50) for j in range(6 + (i % 3))] for i in range(6)]
    dev = torch.device("cpu")

    def _factory():
        return UnifiedV7HookContext(
            sft_ad, precomp_dw, "zone1",
            policy="unfiltered_partition", tau_map=tau_map, scale_map=scale_map,
            apply_perturbation=True, decode_mode=False, capture_trace=True,
        )

    # 1. Clean run PASSES with exact agreement
    rep = run_replay_fidelity_gate(
        sft, prompts, pad_token_id=63, eos_token_ids=(61, 62), device=dev,
        hook_ctx_factory=_factory, max_new_tokens=6, label="clean_zone1",
    )
    assert rep["passed"] is True
    assert rep["min_live_mask_jaccard"] == 1.0
    assert rep["top1_agreement"] == 1.0
    assert rep["max_layer_norm_rel_err"] < 1e-4

    # 2. Injected position shift bug -> MUST fail loudly!
    with pytest.raises(AssertionError, match="Replay Fidelity Gate FAILED"):
        run_replay_fidelity_gate(
            sft, prompts, pad_token_id=63, eos_token_ids=(61, 62), device=dev,
            hook_ctx_factory=_factory, max_new_tokens=6, label="bad_pos",
            inject_position_shift_for_test=-1,
        )

    # 3. Injected live mask bug -> MUST fail loudly!
    with pytest.raises(AssertionError, match="Replay Fidelity Gate FAILED"):
        run_replay_fidelity_gate(
            sft, prompts, pad_token_id=63, eos_token_ids=(61, 62), device=dev,
            hook_ctx_factory=_factory, max_new_tokens=6, label="bad_mask",
            inject_mask_flip_for_test=True,
        )


# ---------------------------------------------------------------------------
# Test 7: 4-Tier Parser Parity, Exact McNemar, Holm, All 3 Verdicts & 4-Cell
# ---------------------------------------------------------------------------

def test_4tier_parser_parity_and_edge_cases():
    cases = [
        ("Step 1.\nAnswer: 42", 42.0, 42.0, 42.0, 42.0),
        ("Compute.\nFinal Answer: Answer: 1,234", None, 1234.0, 1234.0, 1234.0),
        ("Work.\n**Answer:** 7", None, None, 7.0, 7.0),
        ("Work. **Answer:** 7", None, None, 7.0, 7.0),
        ("Work.\nThe answer is $19.", None, None, 19.0, 19.0),
        ("Therefore we have 55 apples left.", None, None, None, 55.0),
        ("Reasoning \\boxed{88}", 88.0, 88.0, 88.0, 88.0),
        ("Reasoning\n#### 99", 99.0, 99.0, 99.0, 99.0),
        ("No numbers at all here.", None, None, None, None),
    ]
    for raw, e1, e2, e3, e4 in cases:
        p4 = parse_gsm8k_4tier(raw)
        assert p4["tier1_strict_anchored"]["pred"] == e1
        assert p4["tier2_inline_primary"]["pred"] == e2
        assert p4["tier3_boxed_hash_inline"]["pred"] == e3
        assert p4["tier4_last_number_sensitivity"]["pred"] == e4
        assert p4["tier4_last_number_sensitivity"]["sensitivity_only_not_oracle"] is True

        # Exact parity with v6_common + audit_exp2_stage2a_parser
        v6_strict = parse_gsm8k_completion(raw)["pred"]
        assert p4["tier1_strict_anchored"]["pred"] == v6_strict
        expected_audit_t2 = v6_strict if v6_strict is not None else audit_extract_inline_answer(raw)
        assert p4["tier2_inline_primary"]["pred"] == expected_audit_t2

    # If saved V6 Stage 2A shard is present locally, verify bit-exact parity on first 50 records!
    v6_shard = (
        Path(__file__).resolve().parents[1]
        / "results" / "v6" / "shards_v6_exp2"
        / "stage2a_arm_full_mlp_weight_swap_193c5660c198ca6b.json"
    )
    if v6_shard.exists():
        recs = json.loads(v6_shard.read_text(encoding="utf-8"))["result"]["records"][:50]
        for r in recs:
            p4 = parse_gsm8k_4tier(r.get("raw_text", ""))
            assert p4["tier1_strict_anchored"]["pred"] == r.get("pred")


def test_holm_correction_verdicts_and_4cell_additivity():
    # 1. Exact Holm-Bonferroni step-down check
    raw_p = {"h1": 0.004, "h2": 0.012, "h3": 0.020, "h4": 0.045}
    adj = holm_bonferroni_adjust(raw_p)
    assert math.isclose(adj["h1"], 0.004 * 4, rel_tol=1e-12)   # 0.016
    assert math.isclose(adj["h2"], 0.012 * 3, rel_tol=1e-12)   # 0.036
    assert math.isclose(adj["h3"], 0.020 * 2, rel_tol=1e-12)   # 0.040
    assert math.isclose(adj["h4"], 0.045 * 1, rel_tol=1e-12)   # 0.045

    # Monotonicity clamp test
    adj2 = holm_bonferroni_adjust({"a": 0.03, "b": 0.035, "c": 0.5})
    assert math.isclose(adj2["a"], 0.09, rel_tol=1e-12)
    assert math.isclose(adj2["b"], 0.09, rel_tol=1e-12)  # max(0.09, 0.07)
    assert math.isclose(adj2["c"], 0.50, rel_tol=1e-12)

    # 2. All 3 pre-registered verdict branches (with affirmative replay_write_valid=True)
    # Branch A: FULL_DOSE_LOCALIZED_SUFFICIENCY
    v_suf = classify_arm_verdict(
        arm_vs_sft={"point_diff_pp": 14.5, "holm_p": 1e-12, "exact_mcnemar_p": 1e-12},
        arm_vs_full_mlp={"point_diff_pp": -0.4, "ci90_pp": [-1.8, 1.0], "holm_p": 0.60, "exact_mcnemar_p": 0.60},
        write_match_valid=True,
        dose_infeasible_unresolved=False,
        full_mlp_overscale_intact=True,
        replay_write_valid=True,
    )
    assert v_suf["verdict"] == "FULL_DOSE_LOCALIZED_SUFFICIENCY"

    # Branch B: FULL_DOSE_LOCALIZED_FAILURE (when overscale intact)
    v_fail = classify_arm_verdict(
        arm_vs_sft={"point_diff_pp": 4.0, "holm_p": 0.01, "exact_mcnemar_p": 0.01},
        arm_vs_full_mlp={"point_diff_pp": -10.5, "ci90_pp": [-12.5, -8.5], "holm_p": 1e-10, "exact_mcnemar_p": 1e-10},
        write_match_valid=True,
        dose_infeasible_unresolved=False,
        full_mlp_overscale_intact=True,
        replay_write_valid=True,
    )
    assert v_fail["verdict"] == "FULL_DOSE_LOCALIZED_FAILURE"

    # Branch C1: DOSE_INFEASIBLE_OR_INCONCLUSIVE due to RMSNorm infeasibility
    v_inf = classify_arm_verdict(
        arm_vs_sft={"point_diff_pp": 14.5, "holm_p": 1e-12, "exact_mcnemar_p": 1e-12},
        arm_vs_full_mlp={"point_diff_pp": 0.0, "ci90_pp": [-1.0, 1.0], "holm_p": 1.0, "exact_mcnemar_p": 1.0},
        write_match_valid=False,
        dose_infeasible_unresolved=True,
        full_mlp_overscale_intact=True,
        replay_write_valid=True,
    )
    assert v_inf["verdict"] == "DOSE_INFEASIBLE_OR_INCONCLUSIVE"
    assert "infeasible" in v_inf["reason"]

    # Branch C2: DOSE_INFEASIBLE_OR_INCONCLUSIVE due to overscale damage control collapse
    v_conf = classify_arm_verdict(
        arm_vs_sft={"point_diff_pp": -5.0, "holm_p": 0.02, "exact_mcnemar_p": 0.02},
        arm_vs_full_mlp={"point_diff_pp": -20.0, "ci90_pp": [-24.0, -16.0], "holm_p": 1e-15, "exact_mcnemar_p": 1e-15},
        write_match_valid=True,
        dose_infeasible_unresolved=False,
        full_mlp_overscale_intact=False,
        replay_write_valid=True,
    )
    assert v_conf["verdict"] == "DOSE_INFEASIBLE_OR_INCONCLUSIVE"
    assert "damage" in v_conf["reason"]

    # Branch C3: DOSE_INFEASIBLE_OR_INCONCLUSIVE due to CI straddling margin
    v_inc = classify_arm_verdict(
        arm_vs_sft={"point_diff_pp": 12.0, "holm_p": 1e-8, "exact_mcnemar_p": 1e-8},
        arm_vs_full_mlp={"point_diff_pp": -2.2, "ci90_pp": [-4.1, -0.3], "holm_p": 0.08, "exact_mcnemar_p": 0.08},
        write_match_valid=True,
        dose_infeasible_unresolved=False,
        full_mlp_overscale_intact=True,
        replay_write_valid=True,
    )
    assert v_inc["verdict"] == "DOSE_INFEASIBLE_OR_INCONCLUSIVE"

    # 3. 4-Cell Additivity Interaction: sub-additive / redundant vs super-additive vs additive
    n = 200
    sft = np.zeros(n)
    # Redundant: both full_mlp and non_mlp solve items 0..99, instruct also solves 0..99 -> interaction = -50 pp
    mlp = np.zeros(n); mlp[:100] = 1
    non_mlp = np.zeros(n); non_mlp[:100] = 1
    instruct = np.zeros(n); instruct[:100] = 1
    c_red = compute_4cell_additivity_interaction(sft, mlp, non_mlp, instruct, n_boot=1000, seed=7001)
    assert math.isclose(c_red["interaction_pp"], -50.0, abs_tol=1e-9)
    assert c_red["regime"] == "sub_additive_redundancy"

    # Super-additive: neither alone solves 0..99, instruct solves 0..99 -> interaction = +50 pp
    c_sup = compute_4cell_additivity_interaction(sft, np.zeros(n), np.zeros(n), instruct, n_boot=1000, seed=7001)
    assert math.isclose(c_sup["interaction_pp"], +50.0, abs_tol=1e-9)
    assert c_sup["regime"] == "super_additive_synergy"

    # Exact additive: mlp solves 0..49, non_mlp solves 50..99, instruct solves 0..99 -> interaction = 0.0 pp
    mlp_a = np.zeros(n); mlp_a[:50] = 1
    nm_a = np.zeros(n); nm_a[50:100] = 1
    c_add = compute_4cell_additivity_interaction(sft, mlp_a, nm_a, instruct, n_boot=1000, seed=7001)
    assert math.isclose(c_add["interaction_pp"], 0.0, abs_tol=1e-9)
    assert c_add["regime"] == "additive_within_ci95"


# ---------------------------------------------------------------------------
# Test 8: Splits, Fixed n=256 Subset, C0 Parity Gate, Collapse Screen & E2E Smoke
# ---------------------------------------------------------------------------

def test_splits_disjointness_and_fixed_256_reproducibility():
    rows = _make_synthetic_rows(n=1319)
    sp1 = build_v7_exp_c_splits(rows, seed=42, n_dev=32, n_kl=128, n_pass=1287)
    sp2 = build_v7_exp_c_splits(rows, seed=42, n_dev=32, n_kl=128, n_pass=1287)

    assert len(sp1["dev_problems"]) == 32
    assert len(sp1["dev_cal_problems"]) == 16
    assert len(sp1["dev_val_problems"]) == 16
    assert len(sp1["pass_problems"]) == 1287
    assert len(sp1["subset_256_problems"]) == FIXED_SUBSET_N

    dev_ids = {p["problem_id"] for p in sp1["dev_problems"]}
    pass_ids = {p["problem_id"] for p in sp1["pass_problems"]}
    sub_ids = {p["problem_id"] for p in sp1["subset_256_problems"]}
    assert dev_ids.isdisjoint(pass_ids)
    assert dev_ids.isdisjoint(sub_ids)
    assert sub_ids.issubset(pass_ids)

    # Exact reproducibility & canonical order preservation
    assert sp1["subset_256_pass_positions"] == sp2["subset_256_pass_positions"]
    assert sp1["subset_256_pass_positions"] == sorted(sp1["subset_256_pass_positions"])
    assert sp1["metadata"]["kl_split_descriptive_overlaps_test"] is True

    idx_a = select_fixed_random_subset_indices(1287, FIXED_SUBSET_N, FIXED_SUBSET_SEED)
    idx_b = select_fixed_random_subset_indices(1287, FIXED_SUBSET_N, FIXED_SUBSET_SEED)
    assert idx_a == idx_b and len(idx_a) == 256


def test_repetition_loop_and_dev_collapse_reconciliation():
    assert detect_repetition_loop([1, 2, 3, 4] * 4) is True  # period-4 x 4 cycles >= 12 tokens
    assert detect_repetition_loop(list(range(1, 50))) is False

    recs_ok = [{"hit_cap": False, "generated_token_ids": [1, 2, 3, 4, 5, 62]} for _ in range(32)]
    sc_ok = evaluate_dev_collapse_screen(recs_ok, kl_donor_to_arm_dev=0.05, kl_donor_to_sft_dev=0.10)
    assert sc_ok["catastrophic_collapse_flagged"] is False
    assert sc_ok["threshold_reconciliation"]["v6_n1287_behavioral_validity_cap_hit_max"] == 0.03
    assert sc_ok["threshold_reconciliation"]["v7_dev32_catastrophic_collapse_cap_hit_max"] == 0.15

    recs_bad = [{"hit_cap": True, "generated_token_ids": [1, 2, 3, 4] * 5} for _ in range(10)] + recs_ok[:22]
    sc_bad = evaluate_dev_collapse_screen(recs_bad, kl_donor_to_arm_dev=0.25, kl_donor_to_sft_dev=0.10)
    assert sc_bad["catastrophic_collapse_flagged"] is True
    assert len(sc_bad["collapse_reasons"]) == 3


def test_stage_c0_parity_gate_pass_and_loud_fail(tmp_path: Path):
    sft, donor = _make_tiny_pair(seed=91, d_model=16, d_ff=32, n_layers=2)
    tok = _TinyTokenizer()
    rows = _make_synthetic_rows(n=20)
    splits = build_v7_exp_c_splits(rows, seed=42, n_dev=4, n_kl=8, n_pass=16, n_subset=8)
    dev = torch.device("cpu")

    # Generate reference shard under exact full_mlp_weight_swap
    sft_ad = MLPAdapter.from_model(sft)
    part = partition_model_state_dict_with_ties(sft, sft_ad)
    prompts = [f"<|user|>\nSolve the following math problem step by step and put your final numeric answer on the last line in the exact format: Answer: <number>\n\n{p['question']}\n<|assistant|>\n" for p in splits["pass_problems"][:8]]

    from studies.clean_neuron_evolution.v6_physics.v6_exp2_olmo2_replication_and_capability import (
        evaluate_gsm8k_greedy_checkpointed,
    )
    with TiedAwareStateDictSwapContext(sft, donor, part["mlp_keys"]):
        ref = evaluate_gsm8k_greedy_checkpointed(
            sft, tok, splits["pass_problems"][:8], prompts, dev,
            arm_name="full_mlp_weight_swap", max_new_tokens=6, decode_bs=8,
            eos_token_ids=(61, 62), pad_token_id=63,
        )

    ref_path = tmp_path / "stage2a_arm_full_mlp_weight_swap_193c5660c198ca6b.json"
    atomic_write_json(ref_path, {"arm_name": "full_mlp_weight_swap", "result": ref})

    # 1. Bit-exact replay PASSES
    c0_ok = run_stage_c0_parity_gate(
        sft, donor, tok, splits["pass_problems"], ref_path, dev,
        n_parity=8, decode_bs=8, max_new_tokens=6, eos_token_ids=(61, 62), pad_token_id=63,
    )
    assert c0_ok["passed"] is True
    assert c0_ok["n_gen_diffs"] == 0

    # 2. Mutate 1 single token in reference shard -> MUST fail loudly!
    bad_ref = copy.deepcopy(ref)
    bad_ref["records"][3]["generated_token_ids"][0] ^= 1
    bad_path = tmp_path / "stage2a_arm_full_mlp_weight_swap_bad.json"
    atomic_write_json(bad_path, {"arm_name": "full_mlp_weight_swap", "result": bad_ref})

    with pytest.raises(AssertionError, match="Stage C0 Parity Gate FAILED"):
        run_stage_c0_parity_gate(
            sft, donor, tok, splits["pass_problems"], bad_path, dev,
            n_parity=8, decode_bs=8, max_new_tokens=6, eos_token_ids=(61, 62), pad_token_id=63,
        )


def test_end_to_end_synthetic_c1_c2_c3_c4_and_cli(tmp_path: Path):
    # CLI parsing check
    args = parse_args(["--stages", "c0_parity,c4_score_decide", "--dare-full-all-seeds", "--smoke"])
    assert parse_stages_arg(args.stages) == ["c0_parity", "c4_score_decide"]
    assert args.dare_full_all_seeds is True and args.smoke is True
    assert len(parse_stages_arg("all")) == 5

    # Full synthetic E2E pipeline on tiny OLMo-2
    sft, donor = _make_tiny_pair(seed=105, d_model=16, d_ff=32, n_layers=2, delta_scale=0.06)
    tok = _TinyTokenizer()
    rows = _make_synthetic_rows(n=20)
    splits = build_v7_exp_c_splits(rows, seed=42, n_dev=4, n_kl=6, n_pass=16, n_subset=8, decode_bs=8)
    dev = torch.device("cpu")
    out_dir = tmp_path / "exp_c_out"
    v6_dir = tmp_path / "v6_shards"
    v6_dir.mkdir(parents=True, exist_ok=True)

    # Seed ALL 7 synthetic V6 shards + synthetic V6 calib_stage1b artifacts
    from studies.clean_neuron_evolution.v6_physics.v6_exp2_olmo2_replication_and_capability import (
        evaluate_gsm8k_greedy_checkpointed,
        render_tulu3_chat_prompt,
    )
    pass_prompts = [render_tulu3_chat_prompt(tok, p["question"]) for p in splits["pass_problems"]]
    sft_ad = MLPAdapter.from_model(sft)
    part = partition_model_state_dict_with_ties(sft, sft_ad)

    # Write synthetic V6 calib_stage1b json + pt matching tiny 2-layer d_ff=32 model
    v6_tau = {l: torch.full((32,), 0.25, dtype=torch.float32) for l in range(2)}
    v6_tau_tilde = {l: torch.full((32,), 0.25, dtype=torch.float32) for l in range(2)}
    torch.save(
        {"tau_map": v6_tau, "tau_tilde_by_seed": {101: v6_tau_tilde}},
        v6_dir / f"calib_tensors_stage1b_{V6_CALIB_STAGE1B_FINGERPRINT}.pt",
    )
    atomic_write_json(
        v6_dir / f"calib_stage1b_{V6_CALIB_STAGE1B_FINGERPRINT}.json",
        {
            "run_fingerprint": V6_CALIB_STAGE1B_FINGERPRINT,
            "scales": {
                "sym_excl__zone2_postnorm_matched": {"per_layer_scales": {"0": 0.55, "1": 0.60}},
                "full_mlp_wtinterp_global_z1match": {"alpha_wt_star": 0.36328125},
            },
            "rotated_calibration": {
                "101": {"rotated_zone1_global_z1match": {"per_layer_scales": {"0": 0.92, "1": 0.94}}}
            },
        },
    )

    base_rec_map: Dict[str, Any] = {}
    for name, mdl, swap in (
        ("sft_parent", sft, None),
        ("instruct_donor", donor, None),
        ("full_mlp_weight_swap", sft, part["mlp_keys"]),
    ):
        if swap is not None:
            with TiedAwareStateDictSwapContext(sft, donor, swap):
                r = evaluate_gsm8k_greedy_checkpointed(
                    mdl, tok, splits["pass_problems"], pass_prompts, dev,
                    arm_name=name, max_new_tokens=5, decode_bs=8, eos_token_ids=(61, 62), pad_token_id=63,
                )
        else:
            r = evaluate_gsm8k_greedy_checkpointed(
                mdl, tok, splits["pass_problems"], pass_prompts, dev,
                arm_name=name, max_new_tokens=5, decode_bs=8, eos_token_ids=(61, 62), pad_token_id=63,
            )
        base_rec_map[name] = r
        atomic_write_json(v6_dir / f"stage2a_arm_{name}_{V6_STAGE2A_FINGERPRINT}.json", {"arm_name": name, "result": r})

    # Seed remaining 4 V6 Stage 2A shards cleanly so C3 exercises all 7 true V6 operators
    for extra_v6 in (
        "zone1_top7.8",
        "zone2_postnorm_matched",
        "full_mlp_wtinterp_global_z1match",
        "rotated_zone1_global_z1match",
    ):
        atomic_write_json(
            v6_dir / f"stage2a_arm_{extra_v6}_{V6_STAGE2A_FINGERPRINT}.json",
            {"arm_name": extra_v6, "result": copy.deepcopy(base_rec_map["sft_parent"])},
        )

    # C1 (with pre-C2 replay fidelity gate!)
    c1 = run_stage_c1_calib_and_dev_screen(
        sft, donor, tok, splits, out_dir, dev,
        decode_bs=4, max_new_tokens=5, eos_token_ids=(61, 62), pad_token_id=63,
        dare_seeds=(101,), static_rand_seeds=(201,),
        n_fidelity_prompts=2, fidelity_max_new_tokens=5,
    )
    assert c1["kl128_used_for_selection"] is False
    assert c1["tau_fit_split"] == "dev_cal_only_1287_1303"
    assert c1["pre_c2_replay_fidelity_gate"]["passed"] is True
    assert c1["pre_c2_replay_fidelity_gate"]["production_cached_generate_verified"] is True
    assert c1["dev_screens"]["sft_parent"]["collapse_screen"]["n_dev"] == 4
    assert "zone1_sym_excl_sensitivity" in c1["dev_screens"]

    # C2 (subset of arms covering weight-space, DARE, static_rand, zone1, zone2, overscale)
    selected_arms = {
        "non_mlp_only",
        "dare_weight_7.8_s101",
        "dare_weight_7.8_wmatch_s101",
        "static_rand_neuron_7.8_s201",
        "zone1_full_dose",
        "zone2_full_dose",
        "full_mlp_overscale_s2.0",
    }
    c2 = run_stage_c2_generate(
        sft, donor, tok, splits, c1, out_dir, dev,
        decode_bs=8, max_new_tokens=5, eos_token_ids=(61, 62), pad_token_id=63,
        dare_seeds=(101,), static_rand_seeds=(201,), arms_filter=selected_arms,
    )
    assert set(c2["arms"].keys()) == selected_arms

    # C3 (verifies all 7 true V6 operators + all V7 arms!)
    c3 = run_stage_c3_replay_audit(
        sft, donor, c1, c2, v6_dir, out_dir, dev,
        pad_token_id=63, eos_token_ids=(61, 62), n_fidelity_prompts=2, fidelity_max_new_tokens=5,
    )
    assert c3["replay_fidelity_gate"]["passed"] is True
    assert set(c3["v6_existing_shard_audits"].keys()) == set(V6_STAGE2A_SHARD_NAMES)
    assert c3["v6_existing_shard_audits"]["sft_parent"]["local_same_input_cosine"]["macro_mean_across_layers"] is None
    assert c3["v6_existing_shard_audits"]["full_mlp_weight_swap"]["v6_replay_operator"] == "actual_bf16_full_mlp_weight_swap"
    assert c3["v6_existing_shard_audits"]["zone2_postnorm_matched"]["v6_replay_operator"] == "v6_zone2_sym_excl_exact_tau_beta_z2"
    assert "v6_full_mlp_wtinterp" in c3["v6_existing_shard_audits"]["full_mlp_wtinterp_global_z1match"]["v6_replay_operator"]
    assert "v6_rotated_zone1_global" in c3["v6_existing_shard_audits"]["rotated_zone1_global_z1match"]["v6_replay_operator"]
    assert "non_mlp_only" in c3["v7_arm_audits"]
    # non_mlp_only actually logs post_feedforward_layernorm write delta (non-zero when pn differs!)
    assert c3["v7_arm_audits"]["non_mlp_only"]["includes_post_feedforward_layernorm_shift"] is True
    assert c3["v7_arm_audits"]["non_mlp_only"]["macro_delivered_bf16_write_rms"] > 0.0

    # C4
    arm_recs: Dict[str, Any] = {}
    existing_v6 = {"sft_parent", "instruct_donor", "full_mlp_weight_swap", "zone1_top7.8"}
    for name in existing_v6:
        arm_recs[name] = json.loads((v6_dir / f"stage2a_arm_{name}_{V6_STAGE2A_FINGERPRINT}.json").read_text())["result"]["records"]
    for name, info in c2["arms"].items():
        arm_recs[name] = json.loads(Path(info["shard_path"]).read_text())["result"]["records"]

    c4 = run_stage_c4_score_and_decide(
        arm_recs,
        existing_v6_arm_names=existing_v6,
        calibration_meta_by_arm=c1["calibrations"],
        replay_audit_by_arm={**c3["v6_existing_shard_audits"], **c3["v7_arm_audits"]},
        n_boot=200,
        out_path=out_dir / "stage_c4_decision_report.json",
    )
    assert set(c4["arm_4tier_summaries"]["non_mlp_only"].keys()) == set(TIER_NAMES)
    # Trap 3 fix: brand-new V7 arms MUST be confirmatory (is_expl == False), ONLY legacy V6 arms are exploratory!
    assert c4["contrasts_by_tier"]["tier2_inline_primary"]["vs_sft_parent"]["non_mlp_only"]["existing_shard_comparison_exploratory"] is False
    assert c4["contrasts_by_tier"]["tier2_inline_primary"]["vs_sft_parent"]["zone1_full_dose"]["existing_shard_comparison_exploratory"] is False
    assert c4["contrasts_by_tier"]["tier2_inline_primary"]["vs_sft_parent"]["zone1_top7.8"]["existing_shard_comparison_exploratory"] is True
    assert "tier2_inline_primary" in c4["four_cell_additivity_by_tier"]
    assert c4["verdicts"]["dare_weight_7.8_s101"]["arm_category"] == "canonical_parameter_retention_baseline_unmatched_write"
    assert c4["verdicts"]["dare_weight_7.8_s101"]["verdict_primary_tier"]["verdict"] == "NOT_APPLICABLE_NON_FOCAL_OR_BASELINE"
    assert (out_dir / "stage_c4_decision_report.json").exists()


# ---------------------------------------------------------------------------
# Gate 1 P0 & Sabotage-Trap Regression Tests (a through j)
# ---------------------------------------------------------------------------

def test_a_donor_mlp_bf16_onthefly_bit_exact_vs_precomputed_fp32_dw():
    """Verify on-the-fly `wd.float() - wp.float()` from BF16 donor weights is 0.0-diff bit-exact vs FP32 precomp_dw."""
    sft, donor = _make_tiny_pair(seed=201, d_model=16, d_ff=32, n_layers=2, delta_scale=0.09, dtype=torch.bfloat16)
    sft_ad = MLPAdapter.from_model(sft)
    donor_ad = MLPAdapter.from_model(donor)

    precomp_dw = precompute_mlp_dw_for_decode(sft_ad, donor_ad)
    donor_bf16 = extract_donor_mlp_weights_native(donor_ad, device="cpu")
    assert donor_bf16[0]["gate_proj"].dtype == torch.bfloat16

    x_ids = torch.randint(1, 55, (3, 9))
    tau_map = {l: torch.full((32,), 0.15, dtype=torch.float32) for l in range(2)}
    sm, _ = build_static_rand_neuron_masks(2, 32, p=0.25, seed=201)
    scales = {0: 1.7, 1: 1.3}

    for kind, extra in (
        ("full_mlp_overscale", {}),
        ("zone1", {"tau_map": tau_map}),
        ("zone2", {"tau_map": tau_map}),
        ("static_rand_neuron", {"static_mask_map": sm}),
    ):
        with UnifiedV7HookContext(sft_ad, precomp_dw, kind, scale_map=scales, **extra):
            logits_pre = sft(x_ids).logits.detach().clone()
        with UnifiedV7HookContext(sft_ad, None, kind, donor_mlp_weights=donor_bf16, scale_map=scales, **extra):
            logits_otf = sft(x_ids).logits.detach().clone()
        assert torch.equal(logits_pre, logits_otf), f"Bit-exact parity failed for {kind}"


def test_b_subset_256_preserves_exact_v6_bs64_batch_composition():
    """Verify n=256 subset selects 4 COMPLETE V6 bs=64 batches with 100% identical batch members & order."""
    rows = _make_synthetic_rows(n=1319)
    sp = build_v7_exp_c_splits(rows, seed=42, n_dev=32, n_kl=128, n_pass=1287, n_subset=256, decode_bs=64)
    assert sp["metadata"]["fixed_subset_complete_v6_batches"] is True
    chosen_b = sp["subset_256_batch_indices"]
    assert len(chosen_b) == 4 and len(set(chosen_b)) == 4
    assert chosen_b == sorted(chosen_b)
    assert all(0 <= b < 20 for b in chosen_b)

    pass_probs = sp["pass_problems"]
    sub_probs = sp["subset_256_problems"]
    assert len(sub_probs) == 256

    # Chunking sub_probs in strides of 64 MUST match exact full-pass V6 batches!
    for chunk_i, orig_b in enumerate(chosen_b):
        sub_batch = sub_probs[chunk_i * 64 : (chunk_i + 1) * 64]
        v6_batch = pass_probs[orig_b * 64 : (orig_b + 1) * 64]
        assert [p["problem_id"] for p in sub_batch] == [p["problem_id"] for p in v6_batch]
        assert [p["question"] for p in sub_batch] == [p["question"] for p in v6_batch]


def test_c_bf16_dare_calibration_deployed_vs_actual_weight_swap():
    """Codex P0 #3 regression: 1-layer BF16 fixture ensuring a BF16 rounding gap cannot slip past validation."""
    sft, donor = _make_tiny_pair(
        seed=301, d_model=16, d_ff=32, n_layers=1, delta_scale=0.04, dtype=torch.bfloat16
    )
    sft_ad = MLPAdapter.from_model(sft)
    donor_ad = MLPAdapter.from_model(donor)
    rollouts = _make_synthetic_rollouts(n=10, p_len=6, g_len=6, seed=302)
    cal_r, val_r = rollouts[:5], rollouts[5:]
    dev = torch.device("cpu")

    # 1. Target measured via actual BF16 full_mlp_weight_swap
    tgt_cal = measure_full_mlp_target_writes(
        sft, sft_ad, None, cal_r, 63, dev, donor_model=donor, max_position_embeddings=128
    )
    tgt_val = measure_full_mlp_target_writes(
        sft, sft_ad, None, val_r, 63, dev, donor_model=donor, max_position_embeddings=128
    )
    assert tgt_cal["reference_operator"] == "actual_deployed_full_mlp_weight_swap"

    # Independent audit of actual installed full_mlp_weight_swap on val_r must match tgt_val bit-for-bit!
    sft_mlp_cpu = extract_mlp_weights_cpu_native(sft_ad)
    part = partition_model_state_dict_with_ties(sft, sft_ad)
    with TiedAwareStateDictSwapContext(sft, donor, part["mlp_keys"]):
        wctx_ref = WeightSpaceReplayAuditContext(
            sft_ad, None, donor_ad, arm_name="ref", sft_mlp_weights_cpu=sft_mlp_cpu, is_zero_mlp_delta=False
        )
        ref_audit = audit_arm_on_policy_replay(
            sft, val_r, pad_token_id=63, device=dev, weight_audit_ctx=wctx_ref, max_position_embeddings=128
        )
    assert math.isclose(
        tgt_val["per_layer_delivered_bf16"][0],
        ref_audit["per_layer"]["0"]["delivered_bf16_write_rms"],
        rel_tol=1e-7,
    )

    # 2. Calibrate BF16 DARE and independently audit the ACTUALLY INSTALLED BF16 weights on val_r!
    deltas, _ = build_dare_mlp_deltas_fp32(sft_ad, donor_ad, p=0.25, seed=101)
    cal = calibrate_dare_wmatch_live_coupled(
        sft, sft_ad, deltas, cal_r, val_r,
        tgt_cal["per_layer_ideal_fp32"], tgt_val["per_layer_ideal_fp32"],
        63, dev,
        target_cal_per_layer_delivered=tgt_cal["per_layer_delivered_bf16"],
        target_val_per_layer_delivered=tgt_val["per_layer_delivered_bf16"],
        gamma_max=4.0, max_coupled_iters=3, max_position_embeddings=128,
    )
    gm = {0: float(cal["per_layer_gammas"]["0"])}
    with DAREMLPWeightContext(sft_ad, deltas, gamma_map=gm):
        wctx_d = WeightSpaceReplayAuditContext(
            sft_ad, None, donor_ad, arm_name="dare", sft_mlp_weights_cpu=sft_mlp_cpu, is_zero_mlp_delta=False
        )
        dare_audit = audit_arm_on_policy_replay(
            sft, val_r, pad_token_id=63, device=dev, weight_audit_ctx=wctx_d, max_position_embeddings=128
        )
    indep_ratio = (
        dare_audit["per_layer"]["0"]["delivered_bf16_write_rms"]
        / tgt_val["per_layer_delivered_bf16"][0]
    )
    reported_ratio = float(cal["dev_val_delivered_bf16"]["per_layer_ratios"]["0"])
    # Reported delivered ratio MUST match independent installed BF16 audit!
    assert math.isclose(indep_ratio, reported_ratio, rel_tol=1e-5)
    # Authoritative write_match_valid MUST match delivered_bf16 (never ideal_fp32!)
    assert cal["write_match_valid"] == cal["dev_val_delivered_bf16"]["write_match_valid"]
    if cal["write_match_valid"]:
        assert 0.97 <= indep_ratio <= 1.03

    # 3. Tiny sub-ULP BF16 delta where FP32 ideal could match but BF16 weights quantize away -> MUST fail valid!
    tiny_sft, tiny_donor = _make_tiny_pair(
        seed=309, d_model=16, d_ff=32, n_layers=1, delta_scale=1e-4, dtype=torch.bfloat16
    )
    ts_ad = MLPAdapter.from_model(tiny_sft)
    td_ad = MLPAdapter.from_model(tiny_donor)
    tiny_deltas, _ = build_dare_mlp_deltas_fp32(ts_ad, td_ad, p=0.25, seed=101)
    # Set a non-zero target that tiny BF16 quantized weights cannot smoothly match
    cal_tiny = calibrate_dare_wmatch_live_coupled(
        tiny_sft, ts_ad, tiny_deltas, cal_r, val_r,
        {0: 0.05}, {0: 0.05}, 63, dev,
        target_cal_per_layer_delivered={0: 0.05}, target_val_per_layer_delivered={0: 0.05},
        gamma_max=2.0, max_coupled_iters=2, max_position_embeddings=128,
    )
    assert cal_tiny["write_match_valid"] is False


def _make_scored_records(correct_flags: Sequence[int]) -> List[Dict[str, Any]]:
    return [
        {
            "problem_id": f"p_{i}",
            "gold": 1.0,
            "raw_text": "Step.\nAnswer: 1" if int(c) else "Step.\nAnswer: 0",
            "hit_cap": False,
            "generated_token_ids": [1, 2, 3, 62],
        }
        for i, c in enumerate(correct_flags)
    ]


def test_d_and_e_is_expl_and_margin_aware_codex_800_40_0_447():
    """Verify Trap 3 fix (brand-new V7 arms confirmatory) AND Codex P0 #6 (800/40/0/447 rejected)."""
    # Codex exact counterexample: n=1287, 800 jointly correct, 40 Full-only, 0 Arm-only, 447 jointly incorrect
    full_vec = np.array([1] * 800 + [1] * 40 + [0] * 0 + [0] * 447, dtype=np.int8)
    arm_vec = np.array([1] * 800 + [0] * 40 + [1] * 0 + [0] * 447, dtype=np.int8)
    sft_vec = np.array([1] * 700 + [0] * 587, dtype=np.int8)

    cf = paired_contrast_stats(arm_vec, full_vec, n_boot=2000, seed=7001, margin_pp=3.0)
    assert math.isclose(cf["point_diff_pp"], -100.0 * 40 / 1287, abs_tol=1e-6)  # -3.1080 pp
    assert cf["exact_mcnemar_p"] < 1e-10  # Ordinary McNemar rejects H0: diff=0!
    assert cf["margin_deficit_p"] > 0.35  # Margin-aware test properly does NOT reject H0: deficit <= 3 pp!
    assert cf["ci90_pp"][1] > -3.0        # 90% CI upper bound ≈ -2.33 > -3.0!

    cs = paired_contrast_stats(arm_vec, sft_vec, n_boot=2000, seed=7002, margin_pp=3.0)
    v_codex = classify_arm_verdict(
        arm_vs_sft=cs,
        arm_vs_full_mlp=cf,
        write_match_valid=True,
        dose_infeasible_unresolved=False,
        full_mlp_overscale_intact=True,
        replay_write_valid=True,
    )
    assert v_codex["verdict"] == "DOSE_INFEASIBLE_OR_INCONCLUSIVE"

    # Genuine -8.5 pp failure (115 Full-only, 5 Arm-only) -> MUST return FULL_DOSE_LOCALIZED_FAILURE!
    arm_fail = np.array([1] * 725 + [0] * 115 + [1] * 5 + [0] * 442, dtype=np.int8)
    cf_fail = paired_contrast_stats(arm_fail, full_vec, n_boot=2000, seed=7003, margin_pp=3.0)
    assert cf_fail["margin_deficit_p"] < 1e-6
    assert cf_fail["ci90_pp"][1] < -3.0
    v_fail = classify_arm_verdict(
        arm_vs_sft=cs,
        arm_vs_full_mlp=cf_fail,
        write_match_valid=True,
        dose_infeasible_unresolved=False,
        full_mlp_overscale_intact=True,
        replay_write_valid=True,
    )
    assert v_fail["verdict"] == "FULL_DOSE_LOCALIZED_FAILURE"

    # Verify C4 `is_expl` fix: brand-new V7 arm vs locked V6 reference is confirmatory (False)!
    arm_recs = {
        "sft_parent": _make_scored_records(sft_vec),
        "full_mlp_weight_swap": _make_scored_records(full_vec),
        "zone1_top7.8": _make_scored_records(arm_vec),         # legacy V6 arm
        "zone1_full_dose": _make_scored_records(arm_vec),      # brand-new V7 arm
        "zone2_full_dose": _make_scored_records(arm_fail),     # brand-new V7 arm
        "non_mlp_only": _make_scored_records(sft_vec),         # brand-new V7 arm
    }
    c4 = run_stage_c4_score_and_decide(
        arm_recs,
        existing_v6_arm_names={"sft_parent", "full_mlp_weight_swap", "zone1_top7.8"},
        calibration_meta_by_arm={},
        n_boot=200,
    )
    t2_sft = c4["contrasts_by_tier"]["tier2_inline_primary"]["vs_sft_parent"]
    assert t2_sft["zone1_full_dose"]["existing_shard_comparison_exploratory"] is False
    assert t2_sft["zone2_full_dose"]["existing_shard_comparison_exploratory"] is False
    assert t2_sft["non_mlp_only"]["existing_shard_comparison_exploratory"] is False
    assert t2_sft["zone1_top7.8"]["existing_shard_comparison_exploratory"] is True


def test_f_missing_evidence_dose_matched_overscale_narrow_holm_and_replay_gate():
    """Verify Codex P0 #7 + Traps 5 & 6: missing defaults, dose-matched overscale, narrow Holm, replay gate."""
    n = 400
    sft_v = [1] * 240 + [0] * 160
    full_v = [1] * 320 + [0] * 80
    fail_v = [1] * 260 + [0] * 140  # -15 pp vs full_mlp (strong genuine failure)
    ov_intact_v = [1] * 318 + [0] * 82
    ov_collapsed_v = [1] * 150 + [0] * 250  # -42.5 pp collapse

    # 1. Missing calibration -> write_match_valid=False; non-focal arm -> NOT_APPLICABLE; missing overscale -> INCONCLUSIVE!
    arm_recs_no_ctrl = {
        "sft_parent": _make_scored_records(sft_v),
        "full_mlp_weight_swap": _make_scored_records(full_v),
        "zone1_s1.0": _make_scored_records(full_v),        # non-focal intermediate!
        "zone2_full_dose": _make_scored_records(fail_v),   # focal arm WITH valid calib, NO overscale control!
        "zone1_full_dose": _make_scored_records(full_v),   # focal arm with MISSING calib!
    }
    calib_partial = {
        "zone2_full_dose": {"write_match_valid": True, "dose_infeasible_unresolved": False, "per_layer_scales": {"0": 1.3}},
    }
    c4_no_ctrl = run_stage_c4_score_and_decide(
        arm_recs_no_ctrl,
        existing_v6_arm_names={"sft_parent", "full_mlp_weight_swap"},
        calibration_meta_by_arm=calib_partial,
        replay_audit_by_arm={
            "full_mlp_weight_swap": {"macro_delivered_bf16_write_rms": 1.0},
            "zone1_full_dose": {"macro_delivered_bf16_write_rms": 1.0},
            "zone2_full_dose": {"macro_delivered_bf16_write_rms": 1.0},
        },
        n_boot=300,
    )
    assert c4_no_ctrl["verdicts"]["zone1_s1.0"]["verdict_primary_tier"]["verdict"] == "NOT_APPLICABLE_NON_FOCAL_OR_BASELINE"
    assert c4_no_ctrl["verdicts"]["zone1_full_dose"]["write_match_valid"] is False
    assert c4_no_ctrl["verdicts"]["zone1_full_dose"]["verdict_primary_tier"]["verdict"] == "DOSE_INFEASIBLE_OR_INCONCLUSIVE"
    assert c4_no_ctrl["verdicts"]["zone2_full_dose"]["matched_overscale_control"] == "full_mlp_overscale_s1.5"
    assert c4_no_ctrl["verdicts"]["zone2_full_dose"]["matched_overscale_control_intact"] is None
    assert c4_no_ctrl["verdicts"]["zone2_full_dose"]["verdict_primary_tier"]["verdict"] == "DOSE_INFEASIBLE_OR_INCONCLUSIVE"
    assert "missing" in c4_no_ctrl["verdicts"]["zone2_full_dose"]["verdict_primary_tier"]["reason"]

    # 2. Dose-matched overscale: 2.7x collapse does NOT veto 1.3x zone2_full_dose when 1.5x is intact!
    arm_recs_dm = {
        "sft_parent": _make_scored_records(sft_v),
        "full_mlp_weight_swap": _make_scored_records(full_v),
        "zone1_full_dose": _make_scored_records(fail_v),
        "zone2_full_dose": _make_scored_records(fail_v),
        "full_mlp_overscale_s1.5": _make_scored_records(ov_intact_v),
        "full_mlp_overscale_s2.7": _make_scored_records(ov_collapsed_v),
    }
    calib_dm = {
        "zone1_full_dose": {"write_match_valid": True, "dose_infeasible_unresolved": False, "per_layer_scales": {"0": 2.6}},
        "zone2_full_dose": {"write_match_valid": True, "dose_infeasible_unresolved": False, "per_layer_scales": {"0": 1.3}},
    }
    replay_ok = {
        "full_mlp_weight_swap": {"macro_delivered_bf16_write_rms": 1.0},
        "zone1_full_dose": {"macro_delivered_bf16_write_rms": 1.01},
        "zone2_full_dose": {"macro_delivered_bf16_write_rms": 0.99},
    }
    c4_dm = run_stage_c4_score_and_decide(
        arm_recs_dm,
        existing_v6_arm_names={"sft_parent", "full_mlp_weight_swap"},
        calibration_meta_by_arm=calib_dm,
        replay_audit_by_arm=replay_ok,
        n_boot=300,
    )
    assert c4_dm["verdicts"]["zone2_full_dose"]["matched_overscale_control"] == "full_mlp_overscale_s1.5"
    assert c4_dm["verdicts"]["zone2_full_dose"]["matched_overscale_control_intact"] is True
    assert c4_dm["verdicts"]["zone2_full_dose"]["verdict_primary_tier"]["verdict"] == "FULL_DOSE_LOCALIZED_FAILURE"
    assert c4_dm["verdicts"]["zone1_full_dose"]["matched_overscale_control"] == "full_mlp_overscale_s2.7"
    assert c4_dm["verdicts"]["zone1_full_dose"]["matched_overscale_control_intact"] is False
    assert c4_dm["verdicts"]["zone1_full_dose"]["verdict_primary_tier"]["verdict"] == "DOSE_INFEASIBLE_OR_INCONCLUSIVE"

    # 3. Replay ratio outside [0.95, 1.05] blocks full-dose verdict!
    replay_bad = {
        "full_mlp_weight_swap": {"macro_delivered_bf16_write_rms": 1.0},
        "zone2_full_dose": {"macro_delivered_bf16_write_rms": 0.85},
    }
    c4_rbad = run_stage_c4_score_and_decide(
        arm_recs_dm,
        existing_v6_arm_names={"sft_parent", "full_mlp_weight_swap"},
        calibration_meta_by_arm=calib_dm,
        replay_audit_by_arm=replay_bad,
        n_boot=300,
    )
    assert c4_rbad["verdicts"]["zone2_full_dose"]["replay_write_valid"] is False
    assert c4_rbad["verdicts"]["zone2_full_dose"]["verdict_primary_tier"]["verdict"] == "DOSE_INFEASIBLE_OR_INCONCLUSIVE"

    # 4. Noisy -3.1 pp point estimate on n=256 with ci90_hi > -3.0 keeps overscale control intact!
    ov_noisy = evaluate_overscale_damage_control_integrity(
        {"point_diff_pp": -3.1, "ci90_pp": [-6.5, +0.3]},
        _make_scored_records([1] * 256),
    )
    assert ov_noisy["intact"] is True

    # 5. Narrow Primary Holm Family: adding 6 descriptive/intermediate/V6 arms does NOT dilute focal Holm p-values!
    arm_recs_extra = dict(arm_recs_dm)
    for k in ("zone1_s1.0", "zone1_s1.5", "zone1_s2.0", "zone1_top7.8", "dare_weight_7.8_s101", "dare_weight_7.8_s102"):
        arm_recs_extra[k] = _make_scored_records(sft_v)
    c4_extra = run_stage_c4_score_and_decide(
        arm_recs_extra,
        existing_v6_arm_names={"sft_parent", "full_mlp_weight_swap", "zone1_top7.8"},
        calibration_meta_by_arm=calib_dm,
        replay_audit_by_arm=replay_ok,
        n_boot=300,
    )
    p_before = c4_dm["contrasts_by_tier"]["tier2_inline_primary"]["vs_full_mlp_weight_swap"]["zone2_full_dose"]["holm_margin_p"]
    p_after = c4_extra["contrasts_by_tier"]["tier2_inline_primary"]["vs_full_mlp_weight_swap"]["zone2_full_dose"]["holm_margin_p"]
    assert math.isclose(p_before, p_after, rel_tol=1e-12)


def test_g_tiered_32layer_write_match_robust_vs_ceiling():
    """Trap 4 regression: 32-layer write-match allows 1 noisy layer at 0.962 while failing >=3 ceiling layers."""
    tgt = {l: 1.0 for l in range(32)}
    ach_1_noisy = {l: 1.0 for l in range(32)}
    ach_1_noisy[17] = 0.962
    r_ok = _evaluate_heldout_write_validation(ach_1_noisy, tgt, infeasible_layers=[])
    assert r_ok["write_match_valid"] is True
    assert r_ok["macro_valid"] is True and r_ok["median_valid"] is True and r_ok["layer_coverage_valid"] is True
    assert r_ok["undershoot_layers"] == [17]

    # 3 layers hitting RMSNorm ceiling -> MUST fail as dose_infeasible_unresolved!
    r_fail = _evaluate_heldout_write_validation(ach_1_noisy, tgt, infeasible_layers=[29, 30, 31])
    assert r_fail["dose_infeasible_unresolved"] is True
    assert r_fail["write_match_valid"] is False
    assert r_fail["n_infeasible_layers"] == 3

    # 4 layers outside [0.95, 1.05] (28/32 = 87.5% < 90%) -> MUST fail layer_coverage_valid!
    ach_4_bad = {l: 1.0 for l in range(32)}
    ach_4_bad[0] = 0.93; ach_4_bad[1] = 0.93; ach_4_bad[2] = 1.07; ach_4_bad[3] = 1.07
    r_cov = _evaluate_heldout_write_validation(ach_4_bad, tgt, infeasible_layers=[])
    assert r_cov["layer_coverage_valid"] is False
    assert r_cov["write_match_valid"] is False


def test_h_smoke_isolation_stale_cache_rejection_and_arms_manifest_merge(tmp_path: Path):
    """Codex P0 #8 & Neon P0-3 regression: --smoke dir isolation, loud stale cache rejection, --arms merge."""
    assert resolve_effective_out_dir(tmp_path / "exp_c", smoke=True) == tmp_path / "exp_c" / "smoke"
    assert resolve_effective_out_dir(tmp_path / "exp_c" / "smoke", smoke=True) == tmp_path / "exp_c" / "smoke"
    assert resolve_effective_out_dir(tmp_path / "exp_c", smoke=False) == tmp_path / "exp_c"

    sft, donor = _make_tiny_pair(seed=401, d_model=16, d_ff=32, n_layers=2, delta_scale=0.06)
    tok = _TinyTokenizer()
    rows = _make_synthetic_rows(n=20)
    splits = build_v7_exp_c_splits(rows, seed=42, n_dev=4, n_kl=6, n_pass=16, n_subset=8, decode_bs=8)
    dev = torch.device("cpu")
    out_dir = tmp_path / "cache_test"

    c1 = run_stage_c1_calib_and_dev_screen(
        sft, donor, tok, splits, out_dir, dev,
        decode_bs=4, max_new_tokens=5, eos_token_ids=(61, 62), pad_token_id=63,
        dare_seeds=(101,), static_rand_seeds=(201,), n_fidelity_prompts=2, fidelity_max_new_tokens=5,
    )
    # Tamper C1 fingerprint -> MUST raise ValueError loudly (never silently reuse stale smoke/full cache!)
    c1_p = out_dir / "stage_c1_calib_and_dev_screen.json"
    tampered = json.loads(c1_p.read_text(encoding="utf-8"))
    tampered["run_fingerprint"] = "deadbeef00000000"
    atomic_write_json(c1_p, tampered)
    with pytest.raises(ValueError, match="Stale/mismatched cache"):
        run_stage_c1_calib_and_dev_screen(
            sft, donor, tok, splits, out_dir, dev,
            decode_bs=4, max_new_tokens=5, eos_token_ids=(61, 62), pad_token_id=63,
            dare_seeds=(101,), static_rand_seeds=(201,), n_fidelity_prompts=2, fidelity_max_new_tokens=5,
        )
    # Restore valid C1 cache
    atomic_write_json(c1_p, c1)

    # --arms manifest merge: run non_mlp_only, then zone1_full_dose -> BOTH must be in manifest!
    m1 = run_stage_c2_generate(
        sft, donor, tok, splits, c1, out_dir, dev,
        decode_bs=8, max_new_tokens=5, eos_token_ids=(61, 62), pad_token_id=63,
        dare_seeds=(101,), static_rand_seeds=(201,), arms_filter={"non_mlp_only"},
    )
    assert set(m1["arms"].keys()) == {"non_mlp_only"}

    m2 = run_stage_c2_generate(
        sft, donor, tok, splits, c1, out_dir, dev,
        decode_bs=8, max_new_tokens=5, eos_token_ids=(61, 62), pad_token_id=63,
        dare_seeds=(101,), static_rand_seeds=(201,), arms_filter={"zone1_full_dose"},
    )
    assert set(m2["arms"].keys()) == {"non_mlp_only", "zone1_full_dose"}

    # Stale C2 shard fingerprint -> MUST fail loudly!
    shard_nm = Path(m2["arms"]["non_mlp_only"]["shard_path"])
    bad_s = json.loads(shard_nm.read_text(encoding="utf-8"))
    bad_s["run_fingerprint"] = "stale_fp_1234"
    atomic_write_json(shard_nm, bad_s)
    with pytest.raises(ValueError, match="Stale/mismatched cache"):
        run_stage_c2_generate(
            sft, donor, tok, splits, c1, out_dir, dev,
            decode_bs=8, max_new_tokens=5, eos_token_ids=(61, 62), pad_token_id=63,
            dare_seeds=(101,), static_rand_seeds=(201,), arms_filter={"non_mlp_only"},
        )


def test_i_production_cached_generate_replay_gate_bf16_and_c0_modes(tmp_path: Path):
    """Verify BF16 Replay Fidelity Gate with production generate(use_cache=True) AND C0 smoke/cross-GPU modes."""
    sft_bf16, donor_bf16 = _make_tiny_pair(
        seed=501, d_model=16, d_ff=32, n_layers=2, delta_scale=0.06, dtype=torch.bfloat16
    )
    sft_ad = MLPAdapter.from_model(sft_bf16)
    donor_ad = MLPAdapter.from_model(donor_bf16)
    donor_bf16_w = extract_donor_mlp_weights_native(donor_ad, device="cpu")
    tau_map = {l: torch.full((32,), 0.25, dtype=torch.float32) for l in range(2)}
    prompts = [[1 + ((i * 5 + j) % 50) for j in range(6 + (i % 4))] for i in range(4)]

    rep = run_replay_fidelity_gate(
        sft_bf16, prompts, pad_token_id=63, eos_token_ids=(61, 62), device=torch.device("cpu"),
        hook_ctx_factory=lambda: UnifiedV7HookContext(
            sft_ad, None, "zone1", donor_mlp_weights=donor_bf16_w,
            tau_map=tau_map, scale_map={0: 1.4, 1: 1.2}, decode_mode=True, capture_trace=True,
        ),
        max_new_tokens=8, label="bf16_cached_gate",
    )
    assert rep["passed"] is True
    assert rep["production_cached_generate_verified"] is True
    assert rep["logit_max_abs_tol"] == 0.50
    assert rep["norm_rel_tol"] == 2e-2
    assert rep["mask_jaccard_min"] == 0.99
    assert rep["top1_agreement_min"] == 0.995
    assert rep["identity_baseline"] is not None

    # C0 locked parity default (strict 0/64) vs explicit cross-GPU opt-in on a DIFFERENT CUDA GPU!
    # Default allow_cross_gpu_bf16_parity=False MUST reject 3/64 mismatches on CUDA (even on A100)!
    bad_default, mode_default = _evaluate_c0_parity_status(
        n_check=64, n_prompt_diffs=0, n_gen_diffs=3, parsed_acc_diff=1,
        device_type="cuda", smoke_prefix_mode=False,
        device_name="NVIDIA A100-SXM4-80GB",
    )
    assert bad_default is False and mode_default == "token_parity_failed"

    # Explicit opt-in STILL rejects 3/64 on V6's recorded GPU (RTX PRO 6000) or unknown GPU!
    bad_same_gpu, mode_same_gpu = _evaluate_c0_parity_status(
        n_check=64, n_prompt_diffs=0, n_gen_diffs=3, parsed_acc_diff=1,
        device_type="cuda", smoke_prefix_mode=False, allow_cross_gpu_bf16_parity=True,
        device_name="NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition",
    )
    assert bad_same_gpu is False and mode_same_gpu == "same_gpu_requires_bit_exact_0_of_n"

    bad_unk_gpu, mode_unk_gpu = _evaluate_c0_parity_status(
        n_check=64, n_prompt_diffs=0, n_gen_diffs=2, parsed_acc_diff=0,
        device_type="cuda", smoke_prefix_mode=False, allow_cross_gpu_bf16_parity=True,
        device_name=None,
    )
    assert bad_unk_gpu is False and mode_unk_gpu == "unknown_gpu_requires_bit_exact_0_of_n"

    # Explicit opt-in on a genuinely different CUDA GPU (e.g. A100) passes <=3/64 & acc_diff<=1!
    ok_cg, mode_cg = _evaluate_c0_parity_status(
        n_check=64, n_prompt_diffs=0, n_gen_diffs=3, parsed_acc_diff=1,
        device_type="cuda", smoke_prefix_mode=False, allow_cross_gpu_bf16_parity=True,
        device_name="NVIDIA A100-SXM4-80GB",
    )
    assert ok_cg is True and mode_cg == "cross_gpu_bf16_parity_pass"
    bad_cg, _ = _evaluate_c0_parity_status(
        n_check=64, n_prompt_diffs=0, n_gen_diffs=5, parsed_acc_diff=0,  # 59/64 = 92.2% < 95%
        device_type="cuda", smoke_prefix_mode=False, allow_cross_gpu_bf16_parity=True,
        device_name="NVIDIA A100-SXM4-80GB",
    )
    assert bad_cg is False
    bad_acc, _ = _evaluate_c0_parity_status(
        n_check=64, n_prompt_diffs=0, n_gen_diffs=2, parsed_acc_diff=2,  # acc diff 2 > 1
        device_type="cuda", smoke_prefix_mode=False, allow_cross_gpu_bf16_parity=True,
        device_name="NVIDIA A100-SXM4-80GB",
    )
    assert bad_acc is False

    # C0 --smoke prefix parity passes even when V6 reference completion is longer than smoke max_new_tokens!
    sft, donor = _make_tiny_pair(seed=505, d_model=16, d_ff=32, n_layers=2)
    tok = _TinyTokenizer()
    rows = _make_synthetic_rows(n=20)
    splits = build_v7_exp_c_splits(rows, seed=42, n_dev=4, n_kl=6, n_pass=16, n_subset=8, decode_bs=8)
    from studies.clean_neuron_evolution.v6_physics.v6_exp2_olmo2_replication_and_capability import (
        evaluate_gsm8k_greedy_checkpointed,
        render_tulu3_chat_prompt,
    )
    prompts_c0 = [render_tulu3_chat_prompt(tok, p["question"]) for p in splits["pass_problems"][:4]]
    s_ad = MLPAdapter.from_model(sft)
    part = partition_model_state_dict_with_ties(sft, s_ad)
    with TiedAwareStateDictSwapContext(sft, donor, part["mlp_keys"]):
        long_ref = evaluate_gsm8k_greedy_checkpointed(
            sft, tok, splits["pass_problems"][:4], prompts_c0, torch.device("cpu"),
            arm_name="full_mlp_weight_swap", max_new_tokens=10, decode_bs=4, eos_token_ids=(61, 62), pad_token_id=63,
        )
    ref_p = tmp_path / "v6_long.json"
    atomic_write_json(ref_p, {"arm_name": "full_mlp_weight_swap", "result": long_ref})
    c0_smoke = run_stage_c0_parity_gate(
        sft, donor, tok, splits["pass_problems"], ref_p, torch.device("cpu"),
        n_parity=4, decode_bs=4, max_new_tokens=4, eos_token_ids=(61, 62), pad_token_id=63,
        smoke_prefix_mode=True,
    )
    assert c0_smoke["passed"] is True and c0_smoke["parity_mode"] == "smoke_prefix_bit_exact"


def test_j_v6_calib_loader_non_mlp_kl_and_kl128(tmp_path: Path):
    """Verify real V6 calib_stage1b loader (plus loud FileNotFoundError), non_mlp_only KL fix, and --include-descriptive-kl128."""
    # 1. Fail loud on missing V6 calib files
    with pytest.raises(FileNotFoundError):
        load_v6_stage1b_calibration(tmp_path / "does_not_exist")

    # 2. If real V6 shards dir exists locally, verify exact 32-layer V6 calib loading!
    real_v6_dir = Path(__file__).resolve().parents[1] / "results" / "v6" / "shards_v6_exp2"
    if (real_v6_dir / f"calib_stage1b_{V6_CALIB_STAGE1B_FINGERPRINT}.json").exists():
        vc = load_v6_stage1b_calibration(real_v6_dir, rot_seed=101)
        assert len(vc["tau_map"]) == 32 and len(vc["tau_tilde"]) == 32
        assert len(vc["beta_z2"]) == 32 and len(vc["alpha_rot"]) == 32
        assert 0.30 < vc["alpha_wt"] < 0.45

    # 3. Verify non_mlp_only C1 KL(p_sft || p_arm) is strictly non-zero when ONLY lm_head differs!
    sft, _ = _make_tiny_pair(seed=601, d_model=16, d_ff=32, n_layers=2)
    donor_lm_only = copy.deepcopy(sft)
    with torch.no_grad():
        donor_lm_only.lm_head.weight.add_(0.5 * torch.randn_like(donor_lm_only.lm_head.weight))
    tok = _TinyTokenizer()
    rows = _make_synthetic_rows(n=20)
    splits = build_v7_exp_c_splits(rows, seed=42, n_dev=4, n_kl=4, n_pass=16, n_subset=8, decode_bs=8)
    c1_kl = run_stage_c1_calib_and_dev_screen(
        sft, donor_lm_only, tok, splits, tmp_path / "kl_test", torch.device("cpu"),
        decode_bs=4, max_new_tokens=5, eos_token_ids=(61, 62), pad_token_id=63,
        dare_seeds=(101,), static_rand_seeds=(201,),
        include_descriptive_kl128=True, n_fidelity_prompts=2, fidelity_max_new_tokens=5,
    )
    # Previously, swapping lm_head in-place caused kl_sft_to_arm_macro == 0.0 when only lm_head changed!
    assert c1_kl["dev_screens"]["non_mlp_only"]["kl_dev"]["kl_sft_to_arm_macro"] > 1e-3
    # Verify --include-descriptive-kl128 actually computed numeric FP64 KL (not a stub!)
    assert c1_kl["descriptive_kl128_diagnostic"]["descriptive_overlaps_test"] is True
    assert "non_mlp_only" in c1_kl["descriptive_kl128_diagnostic"]["kl_by_arm"]
    assert c1_kl["descriptive_kl128_diagnostic"]["kl_by_arm"]["non_mlp_only"]["kl_sft_to_arm_macro"] > 1e-3

    # 4. Stage C3 fails loudly (FileNotFoundError) if required V6 shards are missing!
    with pytest.raises(FileNotFoundError, match="Required V6 Stage 2A shards missing"):
        run_stage_c3_replay_audit(
            sft, donor_lm_only, c1_kl, {"arms": {}, "run_fingerprint": "x"},
            tmp_path / "empty_v6", tmp_path / "c3_fail", torch.device("cpu"),
            pad_token_id=63, eos_token_ids=(61, 62), require_all_v6_shards=True,
        )


# ---------------------------------------------------------------------------
# Gate-1 Round-2 Surgical Micro-Fix Regression Tests (#4, #7, #8, C0 Locked)
# ---------------------------------------------------------------------------

def test_r2_fix4_rotated_v6_replay_uses_device_rng_and_matches_v6_bit_exact():
    """Fix #4: Q_101 is generated on `device` (matching v6_exp2:5527) and offloaded to CPU."""
    dev = torch.device("cpu")
    q_ref, meta_ref = build_layer_rotations_fp32(n_layers=2, d_mlp=32, rot_seed=101, device=dev)
    q_v7, meta_v7 = build_v6_layer_rotations_on_device_offload_cpu(
        n_layers=2, d_mlp=32, rot_seed=101, device=dev
    )
    assert meta_v7["rng_device"] == str(dev)
    assert meta_v7["storage_device"] == "cpu"
    assert meta_v7["rot_seed"] == 101
    for l in range(2):
        assert q_v7[l].device.type == "cpu"
        assert torch.equal(q_v7[l], q_ref[l].cpu())


def test_r2_fix7_missing_replay_audit_blocks_both_sufficiency_and_failure():
    """Fix #7: Missing replay audit (None) MUST force DOSE_INFEASIBLE_OR_INCONCLUSIVE for both
    SUFFICIENCY and FAILURE candidates, while affirmative replay_write_valid=True unlocks them."""
    # 1. Direct classify_arm_verdict checks with replay_write_valid=None
    v_suf_norep = classify_arm_verdict(
        arm_vs_sft={"point_diff_pp": 14.5, "holm_p": 1e-12, "exact_mcnemar_p": 1e-12},
        arm_vs_full_mlp={"point_diff_pp": -0.4, "ci90_pp": [-1.8, 1.0], "holm_p": 0.60, "exact_mcnemar_p": 0.60},
        write_match_valid=True,
        dose_infeasible_unresolved=False,
        full_mlp_overscale_intact=True,
        replay_write_valid=None,
    )
    assert v_suf_norep["verdict"] == "DOSE_INFEASIBLE_OR_INCONCLUSIVE"
    assert v_suf_norep["reason"] == "missing_on_policy_replay_write_audit"

    v_fail_norep = classify_arm_verdict(
        arm_vs_sft={"point_diff_pp": 4.0, "holm_p": 0.01, "exact_mcnemar_p": 0.01},
        arm_vs_full_mlp={"point_diff_pp": -10.5, "ci90_pp": [-12.5, -8.5], "holm_p": 1e-10, "exact_mcnemar_p": 1e-10},
        write_match_valid=True,
        dose_infeasible_unresolved=False,
        full_mlp_overscale_intact=True,
        replay_write_valid=None,
    )
    assert v_fail_norep["verdict"] == "DOSE_INFEASIBLE_OR_INCONCLUSIVE"
    assert v_fail_norep["reason"] == "missing_on_policy_replay_write_audit"

    # 2. End-to-end Stage C4 check with replay_audit_by_arm=None vs valid replay_audit_by_arm
    sft_v = [1] * 240 + [0] * 160
    full_v = [1] * 320 + [0] * 80
    suf_v = [1] * 319 + [0] * 81   # matches full_mlp (-0.25 pp) & beats sft (+19.75 pp)
    fail_v = [1] * 260 + [0] * 140  # -15 pp below full_mlp
    ov_intact_v = [1] * 318 + [0] * 82

    arm_recs = {
        "sft_parent": _make_scored_records(sft_v),
        "full_mlp_weight_swap": _make_scored_records(full_v),
        "zone1_full_dose": _make_scored_records(suf_v),
        "zone2_full_dose": _make_scored_records(fail_v),
        "full_mlp_overscale_s1.5": _make_scored_records(ov_intact_v),
    }
    calib_ok = {
        "zone1_full_dose": {"write_match_valid": True, "dose_infeasible_unresolved": False, "per_layer_scales": {"0": 1.4}},
        "zone2_full_dose": {"write_match_valid": True, "dose_infeasible_unresolved": False, "per_layer_scales": {"0": 1.3}},
    }

    # With replay_audit_by_arm=None -> BOTH focal arms MUST be INCONCLUSIVE!
    c4_none = run_stage_c4_score_and_decide(
        arm_recs,
        existing_v6_arm_names={"sft_parent", "full_mlp_weight_swap"},
        calibration_meta_by_arm=calib_ok,
        replay_audit_by_arm=None,
        n_boot=300,
    )
    for focal in ("zone1_full_dose", "zone2_full_dose"):
        assert c4_none["verdicts"][focal]["replay_write_valid"] is None
        assert c4_none["verdicts"][focal]["verdict_primary_tier"]["verdict"] == "DOSE_INFEASIBLE_OR_INCONCLUSIVE"
        assert c4_none["verdicts"][focal]["verdict_primary_tier"]["reason"] == "missing_on_policy_replay_write_audit"

    # With valid replay_audit_by_arm -> exact same data yields SUFFICIENCY & FAILURE!
    c4_valid = run_stage_c4_score_and_decide(
        arm_recs,
        existing_v6_arm_names={"sft_parent", "full_mlp_weight_swap"},
        calibration_meta_by_arm=calib_ok,
        replay_audit_by_arm={
            "full_mlp_weight_swap": {"macro_delivered_bf16_write_rms": 1.0},
            "zone1_full_dose": {"macro_delivered_bf16_write_rms": 1.01},
            "zone2_full_dose": {"macro_delivered_bf16_write_rms": 0.99},
        },
        n_boot=300,
    )
    assert c4_valid["verdicts"]["zone1_full_dose"]["verdict_primary_tier"]["verdict"] == "FULL_DOSE_LOCALIZED_SUFFICIENCY"
    assert c4_valid["verdicts"]["zone2_full_dose"]["verdict_primary_tier"]["verdict"] == "FULL_DOSE_LOCALIZED_FAILURE"


def test_r2_fix8_c3_calib_hash_and_resume_provenance_verification(tmp_path: Path):
    """Fix #8: C3 fingerprint binds full C1 calibrations & tau (`c1_calib_hash`), AND resumed
    stages cryptographically verify upstream C1/C2/C3 artifacts (rejecting stale/tampered files)."""
    sft, donor = _make_tiny_pair(seed=701, d_model=16, d_ff=32, n_layers=2, delta_scale=0.06)
    tok = _TinyTokenizer()
    rows = _make_synthetic_rows(n=20)
    splits = build_v7_exp_c_splits(rows, seed=42, n_dev=4, n_kl=6, n_pass=16, n_subset=8, decode_bs=8)
    dev = torch.device("cpu")
    out_dir = tmp_path / "prov_out"
    v6_dir = tmp_path / "v6_prov"
    v6_dir.mkdir(parents=True, exist_ok=True)

    # Seed minimal valid V6 shards + calib for C3
    from studies.clean_neuron_evolution.v6_physics.v6_exp2_olmo2_replication_and_capability import (
        evaluate_gsm8k_greedy_checkpointed,
        render_tulu3_chat_prompt,
    )
    pass_prompts = [render_tulu3_chat_prompt(tok, p["question"]) for p in splits["pass_problems"]]
    sft_r = evaluate_gsm8k_greedy_checkpointed(
        sft, tok, splits["pass_problems"], pass_prompts, dev,
        arm_name="sft_parent", max_new_tokens=5, decode_bs=8, eos_token_ids=(61, 62), pad_token_id=63,
    )
    for v6_arm in V6_STAGE2A_SHARD_NAMES:
        atomic_write_json(
            v6_dir / f"stage2a_arm_{v6_arm}_{V6_STAGE2A_FINGERPRINT}.json",
            {"arm_name": v6_arm, "result": copy.deepcopy(sft_r)},
        )
    v6_tau = {l: torch.full((32,), 0.25, dtype=torch.float32) for l in range(2)}
    torch.save(
        {"tau_map": v6_tau, "tau_tilde_by_seed": {101: v6_tau}},
        v6_dir / f"calib_tensors_stage1b_{V6_CALIB_STAGE1B_FINGERPRINT}.pt",
    )
    atomic_write_json(
        v6_dir / f"calib_stage1b_{V6_CALIB_STAGE1B_FINGERPRINT}.json",
        {
            "run_fingerprint": V6_CALIB_STAGE1B_FINGERPRINT,
            "scales": {
                "sym_excl__zone2_postnorm_matched": {"per_layer_scales": {"0": 0.55, "1": 0.60}},
                "full_mlp_wtinterp_global_z1match": {"alpha_wt_star": 0.36328125},
            },
            "rotated_calibration": {
                "101": {"rotated_zone1_global_z1match": {"per_layer_scales": {"0": 0.92, "1": 0.94}}}
            },
        },
    )

    c1 = run_stage_c1_calib_and_dev_screen(
        sft, donor, tok, splits, out_dir, dev,
        decode_bs=4, max_new_tokens=5, eos_token_ids=(61, 62), pad_token_id=63,
        dare_seeds=(101,), static_rand_seeds=(201,), n_fidelity_prompts=2, fidelity_max_new_tokens=5,
    )
    c2 = run_stage_c2_generate(
        sft, donor, tok, splits, c1, out_dir, dev,
        decode_bs=8, max_new_tokens=5, eos_token_ids=(61, 62), pad_token_id=63,
        dare_seeds=(101,), static_rand_seeds=(201,), arms_filter={"zone1_full_dose"},
    )
    c3 = run_stage_c3_replay_audit(
        sft, donor, c1, c2, v6_dir, out_dir, dev,
        pad_token_id=63, eos_token_ids=(61, 62), n_fidelity_prompts=2, fidelity_max_new_tokens=5,
    )
    assert c3["c1_calib_hash"] == c1["c1_calib_hash"]

    # 1. Exact Codex repro: changing a C1 calibration scale 1 -> 99 MUST change C3 fingerprint & reject stale cache!
    c1_mut = copy.deepcopy(c1)
    c1_mut["calibrations"]["zone1_full_dose"]["per_layer_scales"]["0"] = 99.0
    fp_orig = compute_c3_fingerprint(
        c1_data=c1, c2_manifest=c2, tau_sha256=c1["tau_sha256"],
        v6_calib_sha256="abc", present_v6_arms=list(V6_STAGE2A_SHARD_NAMES), smoke=False,
    )
    fp_mut = compute_c3_fingerprint(
        c1_data=c1_mut, c2_manifest=c2, tau_sha256=c1["tau_sha256"],
        v6_calib_sha256="abc", present_v6_arms=list(V6_STAGE2A_SHARD_NAMES), smoke=False,
    )
    assert fp_orig["run_fingerprint"] != fp_mut["run_fingerprint"]
    with pytest.raises(ValueError, match="Stale/mismatched cache"):
        run_stage_c3_replay_audit(
            sft, donor, c1_mut, c2, v6_dir, out_dir, dev,
            pad_token_id=63, eos_token_ids=(61, 62), n_fidelity_prompts=2, fidelity_max_new_tokens=5,
        )

    # 2. Clean resume loaders succeed on matching artifacts
    c1_resumed = load_verified_c1_artifact(
        out_dir, splits=splits, max_new_tokens=5, dare_seeds=(101,), static_rand_seeds=(201,),
        sft_model=sft,
    )
    c2_resumed = load_verified_c2_manifest(
        out_dir, splits=splits, c1_data=c1_resumed, decode_bs=8, max_new_tokens=5,
    )
    c3_resumed = load_verified_c3_artifact(
        out_dir, c1_data=c1_resumed, c2_manifest=c2_resumed, v6_shards_dir=v6_dir,
    )
    assert c3_resumed["run_fingerprint"] == c3["run_fingerprint"]

    # 3. Tampering C1 calibration scale on disk (keeping run_fingerprint untouched!) fails C1 resume!
    c1_path = out_dir / "stage_c1_calib_and_dev_screen.json"
    atomic_write_json(c1_path, c1_mut)
    with pytest.raises(ValueError, match="c1_calib_hash integrity mismatch"):
        load_verified_c1_artifact(
            out_dir, splits=splits, max_new_tokens=5, dare_seeds=(101,), static_rand_seeds=(201,),
            sft_model=sft,
        )
    # Restore clean C1
    atomic_write_json(c1_path, c1)

    # 4. Pairing new C1 calibration with stale C2 manifest fails C2 resume!
    with pytest.raises(ValueError, match="Stale/mismatched cache"):
        load_verified_c2_manifest(
            out_dir, splits=splits, c1_data=c1_mut, decode_bs=8, max_new_tokens=5,
        )

    # 5. Pairing new C1 calibration with stale C3 audit fails C3 resume!
    with pytest.raises(ValueError, match="Stale/mismatched cache"):
        load_verified_c3_artifact(
            out_dir, c1_data=c1_mut, c2_manifest=c2_resumed, v6_shards_dir=v6_dir,
        )


def test_r2_c0_locked_parity_default_and_cli_flag():
    """Fix 4 (C0 locked parity): default allow_cross_gpu_bf16_parity=False everywhere; rejects 3/64 on CUDA."""
    import inspect

    sig_gate = inspect.signature(run_stage_c0_parity_gate)
    assert sig_gate.parameters["allow_cross_gpu_bf16_parity"].default is False

    sig_eval = inspect.signature(_evaluate_c0_parity_status)
    assert sig_eval.parameters["allow_cross_gpu_bf16_parity"].default is False

    assert parse_args([]).allow_cross_gpu_parity is False
    assert parse_args(["--allow-cross-gpu-parity"]).allow_cross_gpu_parity is True

    # Default C0 strictly rejects 3/64 mismatches on CUDA regardless of GPU model!
    for gpu in (
        "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition",
        "NVIDIA A100-SXM4-80GB",
        "NVIDIA H100 80GB HBM3",
    ):
        passed, mode = _evaluate_c0_parity_status(
            n_check=64,
            n_prompt_diffs=0,
            n_gen_diffs=3,
            parsed_acc_diff=1,
            device_type="cuda",
            smoke_prefix_mode=False,
            device_name=gpu,
        )
        assert passed is False, f"Default C0 must reject 3/64 on {gpu}"
        assert mode == "token_parity_failed"

    # Explicit opt-in ONLY allows cross-GPU parity when CUDA GPU name differs from RTX PRO 6000!
    assert V6_RECORDED_GPU_NAME_SUBSTR == "RTX PRO 6000"
    p_rtx, m_rtx = _evaluate_c0_parity_status(
        n_check=64, n_prompt_diffs=0, n_gen_diffs=3, parsed_acc_diff=1,
        device_type="cuda", smoke_prefix_mode=False, allow_cross_gpu_bf16_parity=True,
        device_name="NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition",
    )
    assert p_rtx is False and m_rtx == "same_gpu_requires_bit_exact_0_of_n"

    p_h100, m_h100 = _evaluate_c0_parity_status(
        n_check=64, n_prompt_diffs=0, n_gen_diffs=3, parsed_acc_diff=1,
        device_type="cuda", smoke_prefix_mode=False, allow_cross_gpu_bf16_parity=True,
        device_name="NVIDIA H100 80GB HBM3",
    )
    assert p_h100 is True and m_h100 == "cross_gpu_bf16_parity_pass"
