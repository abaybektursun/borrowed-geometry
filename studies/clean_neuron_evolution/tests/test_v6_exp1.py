"""Comprehensive synthetic CPU tests for `v6_exp1_e3_dose_and_controls.py`.

Uses a tiny 2-layer synthetic Post-RMSNorm SwiGLU transformer (`d_model=16, d_ff=32, vocab=64`)
with causal + right-padded `attention_mask` and position-dependent embeddings to verify:
  1. Exact `bs=1` vs dynamic right-padded batch parity (`< 1e-6` KL, `< 1e-5` RMS logit)
     PLUS explicit failure-branch trigger (loud fallback to `bs=1`).
  2. Exact rotated algebraic identity gates (`M=I` == full MLP, `M=0` == 0, `M + (I-M) == I`)
     PLUS corrupted-Q failure-branch check.
  3. Exact common clean-Base eligibility zero-mask assertion (`total_mask_ones_on_ineligible_cot == 0`
     across ALL Policy-1 native & rotated arms) & Zone-2 zero-overlap assertion, contrasted
     with Policy-2 `unfiltered__zone1`.
  4. Exact sparse-slice static hook vs full-tensor static hook bit-parity (`< 1e-6`).
  5. Exact 2-scale rotated component matching (`rms(W_B P Δa)` & `rms(ΔW_d P a_R)` matched accurately).
  6. Exact nonlinear `weight_interp` dev calibration vs `output_scale` divergence when `ΔW` is large,
     plus exact parity against explicit weight interpolation `W_B + alpha * (W_R - W_B)`.
  7. Exact `completion_only` hook leaving prompt logits `[0..p-2]` bit-identical (`0.0` diff)
     while modifying completion logits `[p-1..p+g-2]`.
  8. Decision-rule `a_superior`, `b_superior`, `equivalent`, `unresolved`, and
     `write_match_miss_does_not_count` triggers for BOTH dose-match (§3.1) and rotated-basis
     (§3.2, including `K=5` `|t|` vs `3.0414` 1-draw test, 2-scale, and DiD).
  9. End-to-end 6-block smoke run + logit-shift additivity + dependency-hashed cache resume &
     stale-cache rejection.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from studies.clean_neuron_evolution.lib.mlp_adapter import MLPAdapter
from studies.clean_neuron_evolution.v6_physics.v6_common import (
    enforce_pure_fp32_no_tf32,
    load_verified_cache,
)
from studies.clean_neuron_evolution.v6_physics.v6_exp1_e3_dose_and_controls import (
    V6MLPInterventionContext,
    _pure_student_t_ppf,
    _pure_student_t_sf,
    _pure_wilcoxon_pvalue,
    build_length_sorted_batches,
    build_rotated_seed_pack_fp32,
    calibrate_fixed_dy_arm_dev_fp32,
    calibrate_rotated_dev_tau_fp32,
    calibrate_wtinterp_global_dev_fp32,
    capture_clean_base_native_support_fp32,
    capture_clean_base_rotated_support_fp32,
    capture_rl_hidden_states_fp32,
    classify_2scale_write_match_gate,
    collate_right_padded_batch,
    compute_logit_additivity_diagnostic,
    evaluate_arm_kl_fp64,
    evaluate_arm_write_only_fp32,
    evaluate_dose_match_verdict,
    evaluate_rotated_basis_verdict,
    parse_blocks_arg,
    run_startup_batch_parity_gate,
    run_v6_exp1,
    verify_rotated_algebraic_identity_gates_fp32,
)


# ---------------------------------------------------------------------------
# Tiny 2-Layer Post-RMSNorm SwiGLU Transformer (d_model=16, d_ff=32, vocab=64)
# ---------------------------------------------------------------------------

class _TinyRMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x32 = x.to(torch.float32)
        inv_rms = torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + self.variance_epsilon)
        return (x32 * inv_rms * self.weight.to(torch.float32)).to(x.dtype)


class _TinyCausalSelfAttn(nn.Module):
    def __init__(self, d_model: int, n_heads: int = 2, ignore_attention_mask: bool = False):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.ignore_attention_mask = bool(ignore_attention_mask)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.q_norm = _TinyRMSNorm(d_model)
        self.k_norm = _TinyRMSNorm(d_model)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, seq_len, d = x.shape
        q = self.q_norm(self.q_proj(x)).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_norm(self.k_proj(x)).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        causal = torch.triu(torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(causal.unsqueeze(0).unsqueeze(0), -1e9)
        if attention_mask is not None and not self.ignore_attention_mask:
            # Mask out padded key positions (attention_mask == 0)
            key_pad = (attention_mask == 0).unsqueeze(1).unsqueeze(2)  # [B, 1, 1, T]
            scores = scores.masked_fill(key_pad, -1e9)
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, seq_len, d)
        return self.o_proj(out)


class _TinySwiGLUMLP(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class _TinyPostNormSwiGLULayer(nn.Module):
    def __init__(self, d_model: int, d_ff: int, use_post_norm: bool = True, ignore_attention_mask: bool = False):
        super().__init__()
        self.self_attn = _TinyCausalSelfAttn(d_model, n_heads=2, ignore_attention_mask=ignore_attention_mask)
        self.post_attention_layernorm = _TinyRMSNorm(d_model)
        self.mlp = _TinySwiGLUMLP(d_model, d_ff)
        if use_post_norm:
            self.post_feedforward_layernorm = _TinyRMSNorm(d_model)

    def forward(self, x: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = x + self.post_attention_layernorm(self.self_attn(x, attention_mask=attention_mask))
        mlp_out = self.mlp(x)
        if hasattr(self, "post_feedforward_layernorm"):
            mlp_out = self.post_feedforward_layernorm(mlp_out)
        return x + mlp_out


class _TinyBackbone(nn.Module):
    def __init__(
        self,
        vocab: int,
        d_model: int,
        d_ff: int,
        n_layers: int,
        use_post_norm: bool = True,
        ignore_attention_mask: bool = False,
        max_pos: int = 128,
    ):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, d_model)
        self.pos_embed = nn.Embedding(max_pos, d_model)
        self.layers = nn.ModuleList(
            [_TinyPostNormSwiGLULayer(d_model, d_ff, use_post_norm, ignore_attention_mask) for _ in range(n_layers)]
        )
        self.norm = _TinyRMSNorm(d_model)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        use_cache: bool = False,
    ):
        del use_cache
        bsz, seq_len = input_ids.shape
        if position_ids is None:
            position_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(bsz, seq_len)
        h = self.embed_tokens(input_ids) + 0.1 * self.pos_embed(position_ids)
        for layer in self.layers:
            h = layer(h, attention_mask=attention_mask)
        h = self.norm(h)
        return SimpleNamespace(last_hidden_state=h)


class _TinySwiGLUForCausalLM(nn.Module):
    def __init__(
        self,
        vocab: int = 64,
        d_model: int = 16,
        d_ff: int = 32,
        n_layers: int = 2,
        use_post_norm: bool = True,
        ignore_attention_mask: bool = False,
    ):
        super().__init__()
        self.config = SimpleNamespace(model_type="olmo3", vocab_size=vocab, use_cache=False)
        self.model = _TinyBackbone(
            vocab, d_model, d_ff, n_layers,
            use_post_norm=use_post_norm,
            ignore_attention_mask=ignore_attention_mask,
        )
        self.lm_head = nn.Linear(d_model, vocab, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        use_cache: bool = False,
    ):
        h = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=use_cache,
        ).last_hidden_state
        return SimpleNamespace(logits=self.lm_head(h))


def _make_synthetic_pair(
    seed: int = 7,
    vocab: int = 64,
    d_model: int = 16,
    d_ff: int = 32,
    n_layers: int = 2,
    delta_gate_scale: float = 0.08,
    delta_up_scale: float = 0.08,
    delta_down_scale: float = 0.08,
    use_post_norm: bool = True,
) -> Tuple[_TinySwiGLUForCausalLM, _TinySwiGLUForCausalLM]:
    torch.manual_seed(seed)
    base = _TinySwiGLUForCausalLM(
        vocab=vocab, d_model=d_model, d_ff=d_ff, n_layers=n_layers, use_post_norm=use_post_norm
    ).to(torch.float32).eval()
    # Non-trivial post-RMSNorm weights so RMSNorm nonlinearity is genuinely exercised
    for layer in base.model.layers:
        if hasattr(layer, "post_feedforward_layernorm"):
            with torch.no_grad():
                layer.post_feedforward_layernorm.weight.copy_(
                    0.7 + 0.6 * torch.rand(d_model, dtype=torch.float32)
                )
    rl = copy.deepcopy(base).eval()
    gen = torch.Generator().manual_seed(seed + 999)
    with torch.no_grad():
        for layer in rl.model.layers:
            layer.mlp.gate_proj.weight.add_(
                delta_gate_scale * torch.randn(layer.mlp.gate_proj.weight.shape, generator=gen)
            )
            layer.mlp.up_proj.weight.add_(
                delta_up_scale * torch.randn(layer.mlp.up_proj.weight.shape, generator=gen)
            )
            layer.mlp.down_proj.weight.add_(
                delta_down_scale * torch.randn(layer.mlp.down_proj.weight.shape, generator=gen)
            )
    return base, rl


def _make_synthetic_rollouts(
    prefix: str,
    lengths: Sequence[Tuple[int, int]],
    vocab: int = 64,
    seed: int = 11,
) -> List[Dict[str, Any]]:
    rng = np.random.default_rng(seed)
    out: List[Dict[str, Any]] = []
    for i, (p_len, g_len) in enumerate(lengths):
        p_ids = rng.integers(1, vocab, size=p_len).tolist()
        g_ids = rng.integers(1, vocab, size=g_len).tolist()
        out.append({
            "problem_id": f"{prefix}_{i}",
            "prompt_token_ids": [int(x) for x in p_ids],
            "generated_token_ids": [int(x) for x in g_ids],
            "finish_reason": "eos",
        })
    return out


def _calibrate_synthetic_tau_and_static(
    base: _TinySwiGLUForCausalLM,
    dev_rollouts: Sequence[Dict[str, Any]],
    q: float = 0.85,
    k_static: int = 4,
) -> Tuple[Dict[int, torch.Tensor], Dict[int, List[int]]]:
    ad = MLPAdapter.from_model(base)
    acts: Dict[int, List[torch.Tensor]] = {l: [] for l in range(ad.n_layers)}
    cur_cm: List[Optional[torch.Tensor]] = [None]
    handles = []
    for l in range(ad.n_layers):
        def _mk(lyr: int):
            def _pre(_m, args):
                acts[lyr].append(args[0][0, cur_cm[0], :].detach().cpu().to(torch.float32))
            return _pre
        handles.append(ad.layers[l].mlp.down_proj.register_forward_pre_hook(_mk(l)))
    try:
        with torch.inference_mode():
            for r in dev_rollouts:
                full_ids = r["prompt_token_ids"] + r["generated_token_ids"]
                p_len, g_len = len(r["prompt_token_ids"]), len(r["generated_token_ids"])
                cm = torch.zeros(len(full_ids), dtype=torch.bool)
                cm[p_len - 1 : p_len + g_len - 1] = True
                cur_cm[0] = cm
                _ = base.model(input_ids=torch.tensor([full_ids], dtype=torch.long))
    finally:
        for h in handles:
            h.remove()

    tau_map: Dict[int, torch.Tensor] = {}
    static_idx: Dict[int, List[int]] = {}
    for l in range(ad.n_layers):
        a = torch.cat(acts[l], dim=0).abs()
        k_q = max(1, min(a.shape[0], int(math.floor(q * a.shape[0]))))
        tau_map[l] = torch.kthvalue(a, k=k_q, dim=0).values
        # Pick top k_static neurons by mean |a|^2
        _, top_i = torch.topk(a.pow(2).mean(dim=0), k=k_static)
        static_idx[l] = sorted(int(x) for x in top_i.tolist())
    return tau_map, static_idx


# ---------------------------------------------------------------------------
# Test 1: Exact bs=1 vs Dynamic Right-Padded Batch Parity (< 1e-6) + Fallback
# ---------------------------------------------------------------------------

def test_dynamic_right_padded_batch_parity_and_fallback() -> None:
    enforce_pure_fp32_no_tf32()
    device = torch.device("cpu")
    base, rl = _make_synthetic_pair(seed=10)
    base_ad, rl_ad = MLPAdapter.from_model(base), MLPAdapter.from_model(rl)
    dev_r = _make_synthetic_rollouts("dev", [(6, 5), (7, 6), (5, 7), (8, 5)], seed=1)
    # 4 distinctly different lengths so right-padding is strongly exercised!
    test_r = _make_synthetic_rollouts("test", [(5, 5), (7, 8), (9, 12), (11, 16)], seed=2)
    tau_map, _ = _calibrate_synthetic_tau_and_static(base, dev_r)

    rl_h = capture_rl_hidden_states_fp32(rl, test_r, device, pad_token_id=0, max_bs=1)
    _, nat_cache, _ = capture_clean_base_native_support_fp32(
        base, base_ad, tau_map, test_r, device, pad_token_id=0, max_bs=1
    )
    try:
        # Confirm length-sorted batching packs all 4 into 1 right-padded batch when max_batch_tokens=256
        batches = build_length_sorted_batches(test_r, max_batch_tokens=256, max_bs=4)
        assert len(batches) == 1 and len(batches[0]) == 4

        eff_bs, rep = run_startup_batch_parity_gate(
            base_model=base, rl_model=rl, base_adapter=base_ad, rl_adapter=rl_ad,
            rollouts=test_r, rl_h_pred_cpu=rl_h, nat_support_cache=nat_cache,
            device=device, pad_token_id=0, max_batch_tokens=256, max_bs=4,
            kl_tol=1e-6, rms_logit_tol=1e-5, max_logit_tol=5e-5,
        )
        assert eff_bs == 4
        assert rep["all_passed"] is True
        assert rep["fallback_to_bs1"] is False
        for arm_name in ("base", "sym_excl__zone1", "sym_excl__random_92.2_s42"):
            assert rep["arms"][arm_name]["passed"] is True
            assert rep["arms"][arm_name]["max_abs_kl_diff"] < 1e-6
            assert rep["arms"][arm_name]["rms_logit_diff"] < 1e-5

        # Failure branch: inject a batch-dependent perturbation in layer 0 when B > 1 -> MUST fall back to bs=1!
        def _corrupt_if_batched(_mod, _inp, out):
            if out.shape[0] > 1:
                return out + 0.05
            return out

        h_bad = base.model.layers[0].mlp.register_forward_hook(_corrupt_if_batched)
        try:
            eff_bad, rep_bad = run_startup_batch_parity_gate(
                base_model=base, rl_model=rl, base_adapter=base_ad, rl_adapter=rl_ad,
                rollouts=test_r, rl_h_pred_cpu=rl_h, nat_support_cache=nat_cache,
                device=device, pad_token_id=0, max_batch_tokens=256, max_bs=4,
            )
        finally:
            h_bad.remove()
        assert eff_bad == 1
        assert rep_bad["all_passed"] is False
        assert rep_bad["fallback_to_bs1"] is True
    finally:
        nat_cache.close()


# ---------------------------------------------------------------------------
# Test 2: Exact Rotated Algebraic Identity Gates (M=I, M=0, M + (I-M) == I)
# ---------------------------------------------------------------------------

def test_rotated_algebraic_identity_gates_pass_and_corrupted_fail() -> None:
    device = torch.device("cpu")
    base, rl = _make_synthetic_pair(seed=21)
    base_ad, rl_ad = MLPAdapter.from_model(base), MLPAdapter.from_model(rl)
    dev_r = _make_synthetic_rollouts("dev", [(6, 6), (7, 7), (8, 5), (5, 8)], seed=3)
    test_r = _make_synthetic_rollouts("test", [(6, 7), (8, 9)], seed=4)
    rl_h = capture_rl_hidden_states_fp32(rl, test_r, device, pad_token_id=0, max_bs=1)

    rot_pack = build_rotated_seed_pack_fp32(base_ad, rl_ad, seed=101, device=device)
    try:
        tau_tilde = calibrate_rotated_dev_tau_fp32(
            base, base_ad, rot_pack, dev_r, device, q_zone2=0.85, pad_token_id=0, max_bs=4
        )
        rep = verify_rotated_algebraic_identity_gates_fp32(
            base_model=base, rl_model=rl, base_adapter=base_ad, rl_adapter=rl_ad,
            rot_pack=rot_pack, tau_tilde=tau_tilde, rollouts=test_r, rl_h_pred_cpu=rl_h,
            device=device, pad_token_id=0,
        )
        assert rep["passed"] is True
        assert rep["ortho_err_fp64_max"] < 1e-12
        assert rep["ortho_err_fp32_max"] < 1e-5
        assert rep["identity_M1_max_rel_inf"] < 1e-4
        assert rep["identity_M1_kl_max_seq_diff"] < 1e-6
        assert rep["zero_M0_max_abs_inf"] == 0.0
        assert rep["partition_additivity_max_rel_inf"] < 1e-4

        # Failure branch: corrupt W_d_B_tilde slightly -> gate MUST fail loudly!
        rot_pack.W_d_B_tilde[0] = rot_pack.W_d_B_tilde[0] * 1.15
        with pytest.raises(AssertionError, match="Rotated M=I"):
            verify_rotated_algebraic_identity_gates_fp32(
                base_model=base, rl_model=rl, base_adapter=base_ad, rl_adapter=rl_ad,
                rot_pack=rot_pack, tau_tilde=tau_tilde, rollouts=test_r, rl_h_pred_cpu=rl_h,
                device=device, pad_token_id=0,
            )
    finally:
        rot_pack.free()


# ---------------------------------------------------------------------------
# Test 3: Common Clean-Base Eligibility Zero-Mask & Zone-2 Zero-Overlap
# ---------------------------------------------------------------------------

def test_common_eligibility_zero_mask_and_zone2_zero_overlap() -> None:
    device = torch.device("cpu")
    base, rl = _make_synthetic_pair(seed=33)
    base_ad, rl_ad = MLPAdapter.from_model(base), MLPAdapter.from_model(rl)
    test_r = _make_synthetic_rollouts("test", [(6, 8), (7, 9), (5, 7)], seed=5)
    rl_h = capture_rl_hidden_states_fp32(rl, test_r, device, pad_token_id=0, max_bs=1)

    # Set low tau on half the layers/neurons so a genuine non-zero fraction of tokens has k_orig > d_ff // 2!
    tau_low = {l: torch.full((base_ad.d_mlp,), 0.02, dtype=torch.float32) for l in range(base_ad.n_layers)}
    # Make a few neurons higher so not every token is ineligible
    for l in range(base_ad.n_layers):
        tau_low[l][:10] = 0.25

    _, nat_cache, elig_stats = capture_clean_base_native_support_fp32(
        base, base_ad, tau_low, test_r, device, pad_token_id=0, max_bs=4
    )
    assert elig_stats["total_ineligible_cot_layer_tokens"] > 0, (
        "Synthetic tau_low must create genuine ineligible CoT tokens to test exclusion!"
    )
    assert 0.0 < elig_stats["frac_ineligible_cot"] <= 1.0

    rot_pack = build_rotated_seed_pack_fp32(base_ad, rl_ad, seed=101, device=device)
    tau_tilde = {l: torch.full((base_ad.d_mlp,), 0.05, dtype=torch.float32) for l in range(base_ad.n_layers)}
    rot_cache = capture_clean_base_rotated_support_fp32(
        base, base_ad, rot_pack, tau_tilde, test_r, device, pad_token_id=0, max_bs=4
    )
    try:
        # ALL Policy-1 arms (native, scaled-full, wtinterp, AND rotated!) MUST have strictly 0 ones
        # AND exact 0.0 write energy on ineligible CoT tokens!
        p1_arms = [
            ("zone1", None, 1.0),
            ("zone2_all", None, 1.0),
            ("random_92.2", None, 1.0),
            ("native_rand7.8", None, 1.0),
            ("full_mlp_outscale", None, 0.6),
            ("full_mlp_wtinterp", None, 0.5),
            ("rotated_zone1", rot_pack, 1.0),
            ("rotated_rand7.8", rot_pack, 1.0),
        ]
        for kind, rpk, alpha_v in p1_arms:
            ctx = V6MLPInterventionContext(
                base_ad, rl_ad, arm_kind=kind, policy="symmetric_exclusion",
                alpha_scalar=alpha_v, seed=101, rot_pack=rpk, log_perturbations=True,
            )
            with ctx:
                res = evaluate_arm_kl_fp64(
                    base, rl.lm_head, rl_h, test_r, device, hook_ctx=ctx,
                    nat_support_cache=nat_cache, rot_support_cache=rot_cache,
                    pad_token_id=0, max_bs=4,
                )
            ps = res["perturbation_stats"]
            assert ps["total_ineligible_cot_layer_tokens"] == elig_stats["total_ineligible_cot_layer_tokens"]
            assert ps["total_mask_ones_on_ineligible_cot"] == 0, f"{kind} leaked onto ineligible tokens!"
            assert ps["total_ineligible_write_energy"] == 0.0, f"{kind} wrote onto ineligible tokens!"
            if kind == "zone2_all":
                assert ps["total_overlap_with_orig_z1_cot"] == 0, "Zone-2 overlapped original Zone-1!"

        # Policy-2 unfiltered MUST include those ineligible tokens (proving Policy-1 != Policy-2!)
        for unf_kind in ("zone1", "full_mlp_outscale", "full_mlp_wtinterp"):
            ctx_unf = V6MLPInterventionContext(
                base_ad, rl_ad, arm_kind=unf_kind, policy="unfiltered_partition",
                alpha_scalar=0.5, log_perturbations=True,
            )
            with ctx_unf:
                res_unf = evaluate_arm_kl_fp64(
                    base, rl.lm_head, rl_h, test_r, device, hook_ctx=ctx_unf,
                    nat_support_cache=nat_cache, pad_token_id=0, max_bs=4,
                )
            assert res_unf["perturbation_stats"]["total_mask_ones_on_ineligible_cot"] > 0
            assert res_unf["perturbation_stats"]["total_ineligible_write_energy"] > 0.0

        # Verify hard assertions fire if invariants were ever violated
        ctx_check = V6MLPInterventionContext(
            base_ad, rl_ad, arm_kind="zone1", policy="symmetric_exclusion"
        )
        ctx_check._ones_on_inelig_cot[0] = 1
        with pytest.raises(AssertionError, match="Policy-1 symmetric_exclusion VIOLATED"):
            ctx_check.get_perturbation_summary()

        ctx_we_check = V6MLPInterventionContext(
            base_ad, rl_ad, arm_kind="full_mlp_outscale", policy="symmetric_exclusion"
        )
        ctx_we_check._inelig_post_sq_sum[0] = 1e-4
        with pytest.raises(AssertionError, match="total_ineligible_write_energy"):
            ctx_we_check.get_perturbation_summary()

        ctx_z2_check = V6MLPInterventionContext(
            base_ad, rl_ad, arm_kind="zone2_all", policy="symmetric_exclusion"
        )
        ctx_z2_check._ov_orig_z1_cot[0] = 1
        with pytest.raises(AssertionError, match="Zone-2 zero-overlap VIOLATED"):
            ctx_z2_check.get_perturbation_summary()
    finally:
        nat_cache.close()
        rot_cache.close()
        rot_pack.free()


# ---------------------------------------------------------------------------
# Test 3B: Codex P0-1 — 100% Ineligible Tokens Produce Exact 0.0 Write & 0.0 KL
# ---------------------------------------------------------------------------

def test_100pct_ineligible_tokens_zero_write_and_kl() -> None:
    device = torch.device("cpu")
    base, rl = _make_synthetic_pair(
        seed=37, delta_gate_scale=0.30, delta_up_scale=0.30, delta_down_scale=0.30
    )
    base_ad, rl_ad = MLPAdapter.from_model(base), MLPAdapter.from_model(rl)
    test_r = _make_synthetic_rollouts("inelig", [(6, 8), (7, 9), (5, 7)], seed=15)

    # Set tau = -1.0 so |a_B| > -1.0 for ALL neurons -> k_orig == d_mlp > d_mlp // 2 -> 100% ineligible!
    tau_all_inelig = {l: torch.full((base_ad.d_mlp,), -1.0, dtype=torch.float32) for l in range(base_ad.n_layers)}
    base_h_cpu, nat_cache, elig_stats = capture_clean_base_native_support_fp32(
        base, base_ad, tau_all_inelig, test_r, device, pad_token_id=0, max_bs=4, capture_hidden=True
    )
    assert base_h_cpu is not None
    assert elig_stats["frac_ineligible_cot"] == 1.0
    assert elig_stats["total_ineligible_cot_layer_tokens"] == elig_stats["total_cot_layer_tokens"]

    rl_h_cpu = capture_rl_hidden_states_fp32(rl, test_r, device, pad_token_id=0, max_bs=4)
    res_base_to_rl = evaluate_arm_kl_fp64(
        base, rl.lm_head, rl_h_cpu, test_r, device, hook_ctx=None, pad_token_id=0, max_bs=4
    )

    try:
        for arm_kind, alpha_val in (
            ("zone1", 1.0),
            ("full_mlp_outscale", 0.5),
            ("full_mlp_outscale", 1.0),
            ("full_mlp_wtinterp", 0.5),
            ("full_mlp_wtinterp", 1.0),
        ):
            # 1. Exact 0.0 write and 0.0 KL shift from clean Base!
            ctx_to_base = V6MLPInterventionContext(
                base_ad, rl_ad, arm_kind=arm_kind, policy="symmetric_exclusion",
                alpha_scalar=alpha_val, log_perturbations=True,
            )
            with ctx_to_base:
                res_b = evaluate_arm_kl_fp64(
                    base, base.lm_head, base_h_cpu, test_r, device,
                    hook_ctx=ctx_to_base, nat_support_cache=nat_cache, pad_token_id=0, max_bs=4,
                )
            ps = res_b["perturbation_stats"]
            assert ps["macro_post_rmsnorm_write_rms"] == 0.0, f"{arm_kind}({alpha_val}) non-zero post write!"
            assert ps["macro_pre_norm_dy_rms"] == 0.0, f"{arm_kind}({alpha_val}) non-zero pre write!"
            assert ps["macro_dy_act_rms"] == 0.0
            assert ps["macro_dy_down_rms"] == 0.0
            assert ps["total_ineligible_write_energy"] == 0.0
            assert ps["total_mask_ones_on_ineligible_cot"] == 0
            assert res_b["macro_kl"] == 0.0, f"{arm_kind}({alpha_val}) shifted logits from Base!"
            assert res_b["max_abs_logit_diff_to_rl"] == 0.0

            # 2. Identical KL to RL as unperturbed Base (zero closure!)
            ctx_to_rl = V6MLPInterventionContext(
                base_ad, rl_ad, arm_kind=arm_kind, policy="symmetric_exclusion",
                alpha_scalar=alpha_val, log_perturbations=True,
            )
            with ctx_to_rl:
                res_r = evaluate_arm_kl_fp64(
                    base, rl.lm_head, rl_h_cpu, test_r, device,
                    hook_ctx=ctx_to_rl, nat_support_cache=nat_cache, pad_token_id=0, max_bs=4,
                )
            assert res_r["macro_kl"] == res_base_to_rl["macro_kl"]

        # Contrast: unfiltered full_mlp_outscale & full_mlp_wtinterp MUST have non-zero write & KL shift!
        for arm_kind in ("full_mlp_outscale", "full_mlp_wtinterp"):
            ctx_u = V6MLPInterventionContext(
                base_ad, rl_ad, arm_kind=arm_kind, policy="unfiltered_partition",
                alpha_scalar=0.5, log_perturbations=True,
            )
            with ctx_u:
                res_u = evaluate_arm_kl_fp64(
                    base, base.lm_head, base_h_cpu, test_r, device,
                    hook_ctx=ctx_u, nat_support_cache=nat_cache, pad_token_id=0, max_bs=4,
                )
            assert res_u["perturbation_stats"]["macro_post_rmsnorm_write_rms"] > 1e-4
            assert res_u["perturbation_stats"]["total_ineligible_write_energy"] > 1e-6
            assert res_u["macro_kl"] > 1e-5
    finally:
        nat_cache.close()


# ---------------------------------------------------------------------------
# Test 4: Exact Sparse-Slice Static Hook vs Full-Tensor Static Hook (< 1e-6)
# ---------------------------------------------------------------------------

def test_sparse_slice_static_vs_full_tensor_static_bit_parity() -> None:
    device = torch.device("cpu")
    base, rl = _make_synthetic_pair(seed=44)
    base_ad, rl_ad = MLPAdapter.from_model(base), MLPAdapter.from_model(rl)
    test_r = _make_synthetic_rollouts("test", [(5, 6), (8, 9), (6, 7), (7, 5)], seed=6)
    rl_h = capture_rl_hidden_states_fp32(rl, test_r, device, pad_token_id=0, max_bs=1)

    static_idx = {0: [1, 5, 12, 19, 27], 1: [0, 3, 14, 22, 31]}
    scales = {0: 1.75, 1: 0.65}
    cap_all = set(range(len(test_r)))

    ctx_sp = V6MLPInterventionContext(
        base_ad, rl_ad, arm_kind="static_sparse", s_act_map=scales, s_down_map=scales,
        static_indices_map=static_idx, log_perturbations=True,
    )
    with ctx_sp:
        r_sp = evaluate_arm_kl_fp64(
            base, rl.lm_head, rl_h, test_r, device, hook_ctx=ctx_sp,
            pad_token_id=0, max_bs=4, capture_h_indices=cap_all,
        )

    ctx_fl = V6MLPInterventionContext(
        base_ad, rl_ad, arm_kind="static_full", s_act_map=scales, s_down_map=scales,
        static_indices_map=static_idx, log_perturbations=True,
    )
    with ctx_fl:
        r_fl = evaluate_arm_kl_fp64(
            base, rl.lm_head, rl_h, test_r, device, hook_ctx=ctx_fl,
            pad_token_id=0, max_bs=4, capture_h_indices=cap_all,
        )

    assert abs(r_sp["macro_kl"] - r_fl["macro_kl"]) < 1e-6
    assert max(abs(a - b) for a, b in zip(r_sp["kl_per_seq"], r_fl["kl_per_seq"])) < 1e-6
    for i in cap_all:
        diff_h = float((r_sp["_captured_h_cpu"][i] - r_fl["_captured_h_cpu"][i]).abs().max().item())
        assert diff_h < 1e-5
    ps_sp, ps_fl = r_sp["perturbation_stats"], r_fl["perturbation_stats"]
    assert abs(ps_sp["macro_post_rmsnorm_write_rms"] - ps_fl["macro_post_rmsnorm_write_rms"]) < 1e-6
    assert abs(ps_sp["macro_dy_act_rms"] - ps_fl["macro_dy_act_rms"]) < 1e-6
    assert abs(ps_sp["macro_dy_down_rms"] - ps_fl["macro_dy_down_rms"]) < 1e-6


# ---------------------------------------------------------------------------
# Test 5: Exact 2-Scale Rotated Component Matching (W_B P Δa & ΔW_d P a_R)
# ---------------------------------------------------------------------------

def test_2scale_rotated_component_matching() -> None:
    device = torch.device("cpu")
    # Deliberately asymmetric gate/up vs down updates so dy_act & dy_down have distinct scales!
    base, rl = _make_synthetic_pair(
        seed=55, delta_gate_scale=0.14, delta_up_scale=0.14, delta_down_scale=0.03, use_post_norm=True
    )
    base_ad, rl_ad = MLPAdapter.from_model(base), MLPAdapter.from_model(rl)
    dev_r = _make_synthetic_rollouts("dev", [(6, 7), (7, 8), (5, 9), (8, 6)], seed=7)
    tau_map, _ = _calibrate_synthetic_tau_and_static(base, dev_r, q=0.80)

    _, dev_nat_cache, _ = capture_clean_base_native_support_fp32(
        base, base_ad, tau_map, dev_r, device, pad_token_id=0, max_bs=4, capture_hidden=False
    )
    rot_pack = build_rotated_seed_pack_fp32(base_ad, rl_ad, seed=101, device=device)
    tau_tilde = calibrate_rotated_dev_tau_fp32(
        base, base_ad, rot_pack, dev_r, device, q_zone2=0.80, pad_token_id=0, max_bs=4
    )
    rot_dev_cache = capture_clean_base_rotated_support_fp32(
        base, base_ad, rot_pack, tau_tilde, dev_r, device, pad_token_id=0, max_bs=4
    )
    try:
        # Measure native Zone-1 coupled dev anchor
        ctx_nat = V6MLPInterventionContext(
            base_ad, rl_ad, arm_kind="zone1", policy="symmetric_exclusion", log_perturbations=True
        )
        with ctx_nat:
            nat_dev = evaluate_arm_write_only_fp32(
                base, dev_r, device, ctx_nat, nat_support_cache=dev_nat_cache, pad_token_id=0, max_bs=4
            )

        cal_2s = calibrate_fixed_dy_arm_dev_fp32(
            label="rot_2scale_test",
            base_model=base, base_adapter=base_ad, rl_adapter=rl_ad,
            dev_rollouts=dev_r, device=device,
            arm_kind="rotated_zone1", policy="symmetric_exclusion", seed=101,
            rot_pack=rot_pack, nat_support_cache=dev_nat_cache, rot_support_cache=rot_dev_cache,
            target_macro=nat_dev["macro_post_rmsnorm_write_rms"],
            target_per_layer=nat_dev["per_layer_post_rmsnorm_write_rms"],
            target_act_per_layer=nat_dev["per_layer_dy_act_rms"],
            target_down_per_layer=nat_dev["per_layer_dy_down_rms"],
            match_mode="2scale_global",
            pad_token_id=0, max_bs=4, max_coupled_iters=3,
        )

        # 1. Verify NO outer scalar distorts component matching (outer_global_scale == 1.0)
        assert cal_2s["outer_global_scale"] == 1.0
        assert 0.97 <= cal_2s["dev_act_comp_ratio"] <= 1.03
        assert 0.97 <= cal_2s["dev_down_comp_ratio"] <= 1.03

        # 2. Evaluate realized coupled component writes with calibrated (s_act_map, s_down_map)
        ctx_2s = V6MLPInterventionContext(
            base_ad, rl_ad, arm_kind="rotated_zone1", policy="symmetric_exclusion", seed=101,
            rot_pack=rot_pack, s_act_map=cal_2s["s_act_map"], s_down_map=cal_2s["s_down_map"],
            log_perturbations=True,
        )
        with ctx_2s:
            st_2s = evaluate_arm_write_only_fp32(
                base, dev_r, device, ctx_2s,
                nat_support_cache=dev_nat_cache, rot_support_cache=rot_dev_cache,
                pad_token_id=0, max_bs=4,
            )

        # Codex P0-2: Assert ACTUAL APPLIED component ratios (act_applied / act_target,
        # down_applied / down_target) lie tightly within [0.97, 1.03] at EVERY layer
        # WITHOUT dividing out any outer scalar!
        for l in range(base_ad.n_layers):
            act_applied_ratio = st_2s["per_layer_dy_act_rms"][str(l)] / nat_dev["per_layer_dy_act_rms"][str(l)]
            down_applied_ratio = st_2s["per_layer_dy_down_rms"][str(l)] / nat_dev["per_layer_dy_down_rms"][str(l)]
            assert 0.97 <= act_applied_ratio <= 1.03, (
                f"Layer {l} actual applied dy_act ratio out of [0.97, 1.03]: {act_applied_ratio:.4f}"
            )
            assert 0.97 <= down_applied_ratio <= 1.03, (
                f"Layer {l} actual applied dy_down ratio out of [0.97, 1.03]: {down_applied_ratio:.4f}"
            )

        macro_act_ratio = st_2s["macro_dy_act_rms"] / nat_dev["macro_dy_act_rms"]
        macro_down_ratio = st_2s["macro_dy_down_rms"] / nat_dev["macro_dy_down_rms"]
        assert 0.97 <= macro_act_ratio <= 1.03
        assert 0.97 <= macro_down_ratio <= 1.03

        # 3. Verify independent 2-scale validation gate across all 3 outcome branches
        g_real = classify_2scale_write_match_gate(
            st_2s["macro_dy_act_rms"], nat_dev["macro_dy_act_rms"],
            st_2s["macro_dy_down_rms"], nat_dev["macro_dy_down_rms"],
            st_2s["macro_post_rmsnorm_write_rms"], nat_dev["macro_post_rmsnorm_write_rms"],
        )
        assert g_real["component_match_valid"] is True

        g_ok = classify_2scale_write_match_gate(1.01, 1.00, 0.99, 1.00, 1.00, 1.00)
        assert g_ok["valid"] is True and g_ok["component_match_valid"] is True
        assert g_ok["total_write_match_valid"] is True and g_ok["status"] == "valid"

        g_incompat = classify_2scale_write_match_gate(1.00, 1.00, 1.00, 1.00, 1.09, 1.00)
        assert g_incompat["component_match_valid"] is True
        assert g_incompat["total_write_match_valid"] is False
        assert g_incompat["valid"] is False
        assert g_incompat["status"] == "component_matched_total_write_incompatible_does_not_count"

        # Never hide a component mismatch (like the old 1.116/1.117 outer-scalar bug!) even if total == 1.00!
        g_comp_miss = classify_2scale_write_match_gate(1.116, 1.00, 1.117, 1.00, 1.00, 1.00)
        assert g_comp_miss["component_match_valid"] is False
        assert g_comp_miss["total_write_match_valid"] is True
        assert g_comp_miss["valid"] is False
        assert g_comp_miss["status"] == "component_write_match_miss_does_not_count"
    finally:
        dev_nat_cache.close()
        rot_dev_cache.close()
        rot_pack.free()


# ---------------------------------------------------------------------------
# Test 6: Exact Nonlinear `weight_interp` vs `output_scale` Divergence + Weight Parity
# ---------------------------------------------------------------------------

def test_nonlinear_weight_interp_calibration_and_outscale_divergence() -> None:
    device = torch.device("cpu")
    # Large ΔW across gate, up, AND down so SwiGLU cubic/quadratic cross-terms are huge!
    base, rl = _make_synthetic_pair(
        seed=66, delta_gate_scale=0.65, delta_up_scale=0.65, delta_down_scale=0.65, use_post_norm=True
    )
    base_ad, rl_ad = MLPAdapter.from_model(base), MLPAdapter.from_model(rl)
    dev_r = _make_synthetic_rollouts("dev", [(6, 7), (7, 8), (5, 9), (8, 6)], seed=8)
    tau_map, _ = _calibrate_synthetic_tau_and_static(base, dev_r, q=0.80)

    # 1. Exact parity check: hook `full_mlp_wtinterp` at alpha=0.35 == explicit W_B + 0.35*(W_R - W_B)!
    alpha_test = 0.35
    interp_model = copy.deepcopy(base).eval()
    with torch.no_grad():
        for l in range(base_ad.n_layers):
            mb = base.model.layers[l].mlp
            mr = rl.model.layers[l].mlp
            mi = interp_model.model.layers[l].mlp
            for pname in ("gate_proj", "up_proj", "down_proj"):
                wb = getattr(mb, pname).weight
                wr = getattr(mr, pname).weight
                getattr(mi, pname).weight.copy_(wb + alpha_test * (wr - wb))

    cb = collate_right_padded_batch(dev_r, [0, 1], pad_token_id=0, device=device)
    with torch.inference_mode():
        logits_explicit = interp_model(cb.input_ids, attention_mask=cb.attention_mask, position_ids=cb.position_ids).logits
    ctx_wt = V6MLPInterventionContext(base_ad, rl_ad, arm_kind="full_mlp_wtinterp", alpha_scalar=alpha_test)
    with ctx_wt:
        ctx_wt.set_batch_context(cb)
        with torch.inference_mode():
            logits_hook = base(cb.input_ids, attention_mask=cb.attention_mask, position_ids=cb.position_ids).logits
    assert float((logits_explicit[cb.valid_mask] - logits_hook[cb.valid_mask]).abs().max().item()) < 1e-5

    # 2. Calibrate BOTH `full_mlp_outscale` and `full_mlp_wtinterp` to the same target write (40% of full MLP)
    ctx_full = V6MLPInterventionContext(base_ad, rl_ad, arm_kind="full_mlp_outscale", alpha_scalar=1.0)
    with ctx_full:
        full_st = evaluate_arm_write_only_fp32(base, dev_r, device, ctx_full, pad_token_id=0, max_bs=4)
    target_macro = 0.40 * float(full_st["macro_post_rmsnorm_write_rms"])
    target_per_l = {k: 0.40 * float(v) for k, v in full_st["per_layer_post_rmsnorm_write_rms"].items()}

    cal_out = calibrate_fixed_dy_arm_dev_fp32(
        label="outscale_large_dw",
        base_model=base, base_adapter=base_ad, rl_adapter=rl_ad,
        dev_rollouts=dev_r, device=device,
        arm_kind="full_mlp_outscale", policy=None,
        target_macro=target_macro, target_per_layer=target_per_l,
        match_mode="global", pad_token_id=0, max_bs=4, max_coupled_iters=3,
    )
    cal_wt = calibrate_wtinterp_global_dev_fp32(
        label="wtinterp_large_dw",
        base_model=base, base_adapter=base_ad, rl_adapter=rl_ad,
        dev_rollouts=dev_r, device=device,
        target_macro=target_macro, target_per_layer=target_per_l,
        pad_token_id=0, max_bs=4,
    )

    # Both achieve accurate write matching on dev
    assert abs(cal_out["dev_ratio"] - 1.0) < 0.015
    assert abs(cal_wt["dev_ratio"] - 1.0) < 0.015

    # And with large ΔW, `alpha_wt_star` genuinely diverges from `alpha_outscale_star`!
    a_out = float(cal_out["outer_global_scale"])
    a_wt = float(cal_wt["alpha_wt_star"])
    assert abs(a_wt - a_out) > 0.03, (
        f"Expected clear nonlinear divergence between wtinterp ({a_wt:.4f}) and outscale ({a_out:.4f}) at large ΔW"
    )


# ---------------------------------------------------------------------------
# Test 7: Exact `completion_only` Leaves Prompt Logits `[0..p-2]` Bit-Identical
# ---------------------------------------------------------------------------

def test_completion_only_leaves_prompt_logits_bit_identical() -> None:
    device = torch.device("cpu")
    base, rl = _make_synthetic_pair(seed=77)
    base_ad, rl_ad = MLPAdapter.from_model(base), MLPAdapter.from_model(rl)
    test_r = _make_synthetic_rollouts("test", [(7, 6), (9, 8), (6, 5)], seed=9)
    tau_map, _ = _calibrate_synthetic_tau_and_static(base, test_r, q=0.70)

    _, nat_cache, _ = capture_clean_base_native_support_fp32(
        base, base_ad, tau_map, test_r, device, pad_token_id=0, max_bs=4, capture_hidden=False
    )
    rot_pack = build_rotated_seed_pack_fp32(base_ad, rl_ad, seed=101, device=device)
    tau_tilde = calibrate_rotated_dev_tau_fp32(
        base, base_ad, rot_pack, test_r, device, q_zone2=0.70, pad_token_id=0, max_bs=4
    )
    rot_cache = capture_clean_base_rotated_support_fp32(
        base, base_ad, rot_pack, tau_tilde, test_r, device, pad_token_id=0, max_bs=4
    )
    cb = collate_right_padded_batch(test_r, [0, 1, 2], pad_token_id=0, device=device)

    try:
        with torch.inference_mode():
            logits_base = base(cb.input_ids, attention_mask=cb.attention_mask, position_ids=cb.position_ids).logits

        for kind, pol, rpk, rc in (
            ("full_mlp_outscale", None, None, None),
            ("zone1", "symmetric_exclusion", None, None),
            ("rotated_zone1", "symmetric_exclusion", rot_pack, rot_cache),
        ):
            ctx = V6MLPInterventionContext(
                base_ad, rl_ad, arm_kind=kind, policy=pol, seed=101,
                rot_pack=rpk, completion_only=True, log_perturbations=True,
            )
            with ctx:
                ctx.set_batch_context(cb, nat_support_cache=nat_cache, rot_support_cache=rc)
                with torch.inference_mode():
                    logits_arm = base(cb.input_ids, attention_mask=cb.attention_mask, position_ids=cb.position_ids).logits

            for b in range(len(cb.seq_indices)):
                p_len = cb.p_lens[b]
                g_len = cb.g_lens[b]
                # Prompt positions [0 .. p_len - 2] MUST be bit-for-bit identical (0.0 diff)!
                prompt_diff = float((logits_arm[b, : p_len - 1, :] - logits_base[b, : p_len - 1, :]).abs().max().item())
                assert prompt_diff == 0.0, f"{kind} leaked into prompt logits [0..p-2]: max_diff={prompt_diff}"
                assert torch.equal(logits_arm[b, : p_len - 1, :], logits_base[b, : p_len - 1, :])

                # Scored completion positions [p_len - 1 .. p_len + g_len - 2] MUST actually differ!
                comp_diff = float(
                    (logits_arm[b, p_len - 1 : p_len + g_len - 1, :] - logits_base[b, p_len - 1 : p_len + g_len - 1, :])
                    .abs().max().item()
                )
                assert comp_diff > 1e-5, f"{kind} completion_only failed to perturb completion positions!"
    finally:
        nat_cache.close()
        rot_cache.close()
        rot_pack.free()


# ---------------------------------------------------------------------------
# Test 8: Decision-Rule Pass, Equivalence, Unresolved & Write-Match Miss
# ---------------------------------------------------------------------------

def test_decision_rules_all_branches_dose_and_rotated() -> None:
    rng = np.random.default_rng(123)
    N = 128
    base_kl = np.full(N, 1.0, dtype=np.float64)

    # 8A. Dose-match §3.1: a_superior, b_superior, equivalent, unresolved, write_match_miss_does_not_count
    kl_z1 = 0.50 + rng.normal(0.0, 0.03, size=N)
    # A has lower KL -> higher closure by +6 pp -> a_superior
    kl_a_better = kl_z1 - 0.06 + rng.normal(0.0, 0.01, size=N)
    v_a_sup = evaluate_dose_match_verdict(kl_a_better, kl_z1, base_kl, 0.0500, 0.0505, n_boot=2000, seed=1)
    assert v_a_sup["valid_write_match"] is True
    assert v_a_sup["verdict"] == "a_superior"

    # A has higher KL -> lower closure by -6 pp -> b_superior
    kl_b_better = kl_z1 + 0.06 + rng.normal(0.0, 0.01, size=N)
    v_b_sup = evaluate_dose_match_verdict(kl_b_better, kl_z1, base_kl, 0.0495, 0.0500, n_boot=2000, seed=1)
    assert v_b_sup["valid_write_match"] is True
    assert v_b_sup["verdict"] == "b_superior"

    # Equivalent: tight noise within ±2.0 pp
    kl_eq = kl_z1 + rng.normal(0.0, 0.004, size=N)
    v_eq = evaluate_dose_match_verdict(kl_eq, kl_z1, base_kl, 0.0502, 0.0500, n_boot=2000, seed=1)
    assert v_eq["valid_write_match"] is True
    assert v_eq["verdict"] == "equivalent"

    # Unresolved: wide noisy CI crossing 0 and extending beyond ±2.0 pp
    kl_unres = kl_z1 + rng.normal(0.005, 0.25, size=N)
    v_unres = evaluate_dose_match_verdict(kl_unres, kl_z1, base_kl, 0.0500, 0.0500, n_boot=2000, seed=1)
    assert v_unres["valid_write_match"] is True
    assert v_unres["verdict"] == "unresolved"

    # Write-match miss MUST override even a massive +10 pp signal!
    kl_huge = kl_z1 - 0.10
    v_miss = evaluate_dose_match_verdict(kl_huge, kl_z1, base_kl, 0.0525, 0.0500, n_boot=2000, seed=1)
    assert v_miss["valid_write_match"] is False
    assert v_miss["verdict"] == "write_match_miss_does_not_count"

    # Codex P0-4: Multi-seed [0.5, 1.5] has mean 1.0 but MUST be rejected per seed!
    v_seed_cancel = evaluate_dose_match_verdict(
        kl_huge, kl_z1, base_kl, 0.0500, 0.0500,
        achieved_write_per_seed=[0.0250, 0.0750], n_boot=2000, seed=1,
    )
    assert v_seed_cancel["valid_write_match"] is False
    assert v_seed_cancel["verdict"] == "write_match_miss_does_not_count"

    # 8B. Rotated-basis §3.2 (K=5): verify exact t_crit_raw_05 == 3.0414 + all branches!
    K = 5
    nat_kl = 0.40 + rng.normal(0.0, 0.02, size=N)
    # 5 rotations all ~8 pp worse than native with tight seed SD ~0.5 pp -> |t_raw| ~ 16 >> 3.0414
    rot_worse = np.stack([nat_kl + 0.08 + rng.normal(0.0, 0.005, size=N) for _ in range(K)], axis=0)
    # DiD: native Z1 beats native rand7.8 by +12 pp; rotated Z1 beats rotated rand7.8 by only +3 pp
    nat_rand78 = np.stack([nat_kl + 0.12 + rng.normal(0.0, 0.005, size=N) for _ in range(3)], axis=0)
    rot_rand78 = np.stack([rot_worse[k] + 0.03 + rng.normal(0.0, 0.005, size=N) for k in range(3)], axis=0)

    v_2s_ok = evaluate_rotated_basis_verdict(
        nat_kl, rot_worse, base_kl, [1.00, 0.99, 1.01, 1.00, 0.98],
        rot_act_comp_ratio_per_seed=[1.00, 0.99, 1.01, 1.00, 0.99],
        rot_down_comp_ratio_per_seed=[0.99, 1.01, 1.00, 0.99, 1.00],
        n_boot=1000, seed=2,
    )
    assert abs(v_2s_ok["one_draw_t_test"]["t_crit_raw_05"] - 3.0414) < 1e-3
    assert v_2s_ok["one_draw_t_test"]["passes_05"] is True
    assert v_2s_ok["component_match_valid"] is True
    assert v_2s_ok["total_write_match_valid"] is True
    assert v_2s_ok["verdict"] == "native_basis_privileged"

    v_rot_priv = evaluate_rotated_basis_verdict(
        nat_kl, rot_worse, base_kl, [1.00, 0.99, 1.01, 1.00, 0.98],
        n_boot=1000, seed=2,
        nat_rand78_kl_per_seed=nat_rand78,
        rot_rand78_kl_per_seed=rot_rand78,
        nat_rand78_write_ratio_per_seed=[1.00, 0.99, 1.01],
        rot_rand78_write_ratio_per_seed=[1.01, 0.98, 1.00],
        two_scale_subverdict=v_2s_ok,
    )
    assert v_rot_priv["valid_write_match"] is True
    assert v_rot_priv["verdict"] == "native_basis_privileged"
    assert v_rot_priv["did_report"]["did_excludes_zero_pos"] is True
    assert v_rot_priv["did_report"]["did_valid_write_match"] is True

    # Basis-invariant: rotations within ±0.3 pp of native
    rot_same = np.stack([nat_kl + rng.normal(0.0, 0.003, size=N) for _ in range(K)], axis=0)
    v_inv = evaluate_rotated_basis_verdict(
        nat_kl, rot_same, base_kl, [1.0, 1.0, 1.0, 1.0, 1.0], n_boot=1000, seed=3
    )
    assert v_inv["verdict"] == "basis_invariant"

    # Unresolved: large rotation-to-rotation variance so |t_raw| < 3.0414 even if mean > 0!
    offsets = [-0.04, 0.01, 0.06, 0.10, -0.01]  # mean +2.4 pp, SD ~5.5 pp -> |t_raw| ~ 0.44 << 3.04
    rot_noisy = np.stack([nat_kl + off + rng.normal(0.0, 0.01, size=N) for off in offsets], axis=0)
    v_rot_unres = evaluate_rotated_basis_verdict(
        nat_kl, rot_noisy, base_kl, [1.0, 1.0, 1.0, 1.0, 1.0], n_boot=1000, seed=4
    )
    assert v_rot_unres["one_draw_t_test"]["passes_05"] is False
    assert v_rot_unres["verdict"] == "unresolved"

    # Write-match miss on ONE rotated seed -> MUST trigger write_match_miss_does_not_count!
    v_rot_miss = evaluate_rotated_basis_verdict(
        nat_kl, rot_worse, base_kl, [1.00, 0.99, 0.95, 1.00, 1.01], n_boot=1000, seed=5
    )
    assert v_rot_miss["valid_write_match"] is False
    assert v_rot_miss["verdict"] == "write_match_miss_does_not_count"

    # Codex P0-4: [0.5, 1.5] has mean 1.00 -> MUST reject with write_match_miss_does_not_count!
    v_rot_05_15 = evaluate_rotated_basis_verdict(
        nat_kl, rot_worse[:2], base_kl, [0.5, 1.5], n_boot=1000, seed=6
    )
    assert v_rot_05_15["valid_write_match"] is False
    assert v_rot_05_15["verdict"] == "write_match_miss_does_not_count"

    # Codex P0-4 + Claude P1: Bad native_rand7.8 control write forces headline to does_not_count!
    v_bad_nat_r78 = evaluate_rotated_basis_verdict(
        nat_kl, rot_worse, base_kl, [1.00, 0.99, 1.01, 1.00, 0.98],
        n_boot=1000, seed=7,
        nat_rand78_kl_per_seed=nat_rand78,
        rot_rand78_kl_per_seed=rot_rand78,
        nat_rand78_write_ratio_per_seed=[0.5, 1.5, 1.0],
        rot_rand78_write_ratio_per_seed=[1.00, 1.00, 1.00],
        two_scale_subverdict=v_2s_ok,
    )
    assert v_bad_nat_r78["valid_write_match"] is False
    assert v_bad_nat_r78["did_writes_valid"] is False
    assert v_bad_nat_r78["verdict"] == "write_match_miss_does_not_count"

    # Bad rotated_rand7.8 control write forces headline to does_not_count!
    v_bad_rot_r78 = evaluate_rotated_basis_verdict(
        nat_kl, rot_worse, base_kl, [1.00, 0.99, 1.01, 1.00, 0.98],
        n_boot=1000, seed=8,
        nat_rand78_kl_per_seed=nat_rand78,
        rot_rand78_kl_per_seed=rot_rand78,
        nat_rand78_write_ratio_per_seed=[1.00, 1.00, 1.00],
        rot_rand78_write_ratio_per_seed=[1.00, 1.07, 1.00],
        two_scale_subverdict=v_2s_ok,
    )
    assert v_bad_rot_r78["valid_write_match"] is False
    assert v_bad_rot_r78["did_writes_valid"] is False
    assert v_bad_rot_r78["verdict"] == "write_match_miss_does_not_count"

    # Omitting DiD write ratios when passing DiD KL matrices MUST NOT silently pass!
    v_missing_did_w = evaluate_rotated_basis_verdict(
        nat_kl, rot_worse, base_kl, [1.00, 0.99, 1.01, 1.00, 0.98],
        n_boot=1000, seed=9,
        nat_rand78_kl_per_seed=nat_rand78,
        rot_rand78_kl_per_seed=rot_rand78,
        two_scale_subverdict=v_2s_ok,
    )
    assert v_missing_did_w["valid_write_match"] is False
    assert v_missing_did_w["verdict"] == "write_match_miss_does_not_count"

    # Codex P0-2 + P0-4: 2-scale component-matched but total-write incompatible -> explicit status + propagates!
    v_2s_incompat = evaluate_rotated_basis_verdict(
        nat_kl, rot_worse, base_kl, [1.09, 1.08, 1.10, 1.07, 1.08],
        rot_act_comp_ratio_per_seed=[1.00, 0.99, 1.01, 1.00, 0.99],
        rot_down_comp_ratio_per_seed=[1.00, 1.01, 0.99, 1.00, 1.00],
        n_boot=1000, seed=10,
    )
    assert v_2s_incompat["component_match_valid"] is True
    assert v_2s_incompat["total_write_match_valid"] is False
    assert v_2s_incompat["valid_write_match"] is False
    assert v_2s_incompat["verdict"] == "component_matched_total_write_incompatible_does_not_count"

    v_hl_incompat = evaluate_rotated_basis_verdict(
        nat_kl, rot_worse, base_kl, [1.00, 0.99, 1.01, 1.00, 0.98],
        n_boot=1000, seed=10,
        nat_rand78_kl_per_seed=nat_rand78,
        rot_rand78_kl_per_seed=rot_rand78,
        nat_rand78_write_ratio_per_seed=[1.00, 0.99, 1.01],
        rot_rand78_write_ratio_per_seed=[1.01, 0.98, 1.00],
        two_scale_subverdict=v_2s_incompat,
    )
    assert v_hl_incompat["valid_write_match"] is False
    assert v_hl_incompat["verdict"] == "component_matched_total_write_incompatible_does_not_count"

    # 2-scale component miss (1.12) even with total write == 1.00 -> MUST propagate to headline does_not_count!
    v_2s_comp_miss = evaluate_rotated_basis_verdict(
        nat_kl, rot_worse, base_kl, [1.00, 1.00, 1.00, 1.00, 1.00],
        rot_act_comp_ratio_per_seed=[1.12, 1.12, 1.12, 1.12, 1.12],
        rot_down_comp_ratio_per_seed=[1.12, 1.12, 1.12, 1.12, 1.12],
        n_boot=1000, seed=11,
    )
    assert v_2s_comp_miss["component_match_valid"] is False
    assert v_2s_comp_miss["valid_write_match"] is False
    assert v_2s_comp_miss["verdict"] == "write_match_miss_does_not_count"

    v_hl_comp_miss = evaluate_rotated_basis_verdict(
        nat_kl, rot_worse, base_kl, [1.00, 0.99, 1.01, 1.00, 0.98],
        n_boot=1000, seed=11,
        nat_rand78_kl_per_seed=nat_rand78,
        rot_rand78_kl_per_seed=rot_rand78,
        nat_rand78_write_ratio_per_seed=[1.00, 0.99, 1.01],
        rot_rand78_write_ratio_per_seed=[1.01, 0.98, 1.00],
        two_scale_subverdict=v_2s_comp_miss,
    )
    assert v_hl_comp_miss["valid_write_match"] is False
    assert v_hl_comp_miss["verdict"] == "write_match_miss_does_not_count"


# ---------------------------------------------------------------------------
# Test 9: End-to-End 6-Block Smoke Run + Logit Additivity + Cache Resume/Reject
# ---------------------------------------------------------------------------

def test_end_to_end_6block_smoke_cache_resume_and_stale_reject(tmp_path: Path) -> None:
    assert parse_blocks_arg(["all"]) == {0, 1, 2, 3, 4, 5}
    assert parse_blocks_arg(["0,2", "4"]) == {0, 2, 4}

    base, rl = _make_synthetic_pair(seed=88)
    dev_r = _make_synthetic_rollouts("dev", [(5, 5), (6, 6), (7, 5), (5, 7)], seed=10)
    test_r = _make_synthetic_rollouts("test", [(5, 6), (7, 7), (6, 8), (8, 5)], seed=11)
    tau_map, static_f1 = _calibrate_synthetic_tau_and_static(base, dev_r, q=0.80, k_static=4)

    # Create a real dummy dependency file so compute_dependency_fingerprint hashes it
    dep_stub = tmp_path / "frozen_stub.json"
    dep_stub.write_text(json.dumps({"stub": 1}), encoding="utf-8")
    injected_inputs = {
        "v5_2_config_hash": "synthetic_test",
        "dependency_paths": [dep_stub],
        "dev_rollouts": dev_r,
        "test_rollouts": test_r,
        "tau_map": tau_map,
        "static_top7.8_f1_indices": static_f1,
        "k_static": 4,
    }
    out_dir = tmp_path / "exp1_out"

    res1 = run_v6_exp1(
        out_dir=out_dir,
        blocks={0, 1, 2, 3, 4, 5},
        max_batch_tokens=256,
        max_bs=4,
        kl_chunk_size=16,
        max_coupled_iters=2,
        n_boot=100,
        n_logit_diag=4,
        smoke=True,
        force=False,
        device_str="cpu",
        injected_models=(base, rl),
        injected_inputs=injected_inputs,
        pad_token_id=0,
    )

    # Verify all startup checks & diagnostics
    assert res1["checks"]["startup_batch_parity_gate"]["all_passed"] is True
    assert res1["checks"]["rotated_algebraic_identity_gates"]["passed"] is True
    assert "fp64_vs_fp32_kl_audit" in res1["checks"]
    assert res1["checks"]["fp64_vs_fp32_kl_audit"]["abs_macro_diff"] < 1e-4

    # Verify logit additivity diagnostic
    lad = res1["logit_additivity_diagnostic"]
    assert lad is not None and lad["n_problems"] == 4
    assert "additivity_residual_rel" in lad["raw_logits"]
    assert "cosine_dz_Z1_dz_Z2" in lad["centered_logits"]

    # Verify transitive scientific dependency hashing (Codex P0-5 + Claude P1)
    fh_names = [k.split("::")[0] for k in res1["fingerprint_details"]["file_hashes"].keys()]
    for req_file in (
        "v6_common.py",
        "mlp_adapter.py",
        "schema.py",
        "stats.py",
        "v5_2_e3_causal_transplants_clean.py",
        "v6_exp1_e3_dose_and_controls.py",
    ):
        assert req_file in fh_names, f"Missing transitive scientific dependency {req_file!r} in fingerprint: {fh_names}"
    eh = res1["fingerprint_details"]["extra_hashes"]
    assert "torch_version" in eh and "transformers_version" in eh and "backend_flags" in eh

    # Verify all key arms across all 6 blocks exist and pass Policy-1 / Zone-2 invariants
    expected_arms = [
        "base", "sym_excl__zone1", "sym_excl__zone2_all",
        "sym_excl__zone2_postnorm_matched", "sym_excl__zone2_uniform_z1match",
        "sym_excl__full_mlp_outscale_0.125", "sym_excl__full_mlp_outscale_0.25",
        "sym_excl__full_mlp_outscale_global_z1match",
        "sym_excl__full_mlp_outscale_0.75", "sym_excl__full_mlp_outscale_1.00",
        "unfiltered__full_mlp_outscale_1.00",
        "sym_excl__full_mlp_outscale_perlayer_z1match",
        "sym_excl__full_mlp_wtinterp_0.25", "sym_excl__full_mlp_wtinterp_global_z1match",
        "sym_excl__full_mlp_wtinterp_0.75",
        "sym_excl__random_92.2_global_z1match_s42", "sym_excl__random_92.2_global_z1match_s43",
        "static_rand7.8_raw_s42", "static_top7.8_f1_to_sr", "static_top7.8_f1_raw",
        "static_rand7.8_to_sf1_s42", "static_top7.8_f1_to_z1", "static_rand7.8_to_z1_s42",
        "down_only_raw", "gate_only_raw", "down_scaled_to_gate",
        "gate_scaled_to_down", "gate_scaled_to_down_0.97", "up_scaled_to_down",
        "unfiltered__zone1", "sym_excl__native_rand7.8_z1match_s101",
        "sym_excl__rotated_zone1_raw_s101", "sym_excl__rotated_zone1_global_z1match_s101",
        "sym_excl__rotated_zone1_2scale_z1match_s101", "sym_excl__rotated_zone1_perlayer_z1match_s101",
        "sym_excl__rotated_rand7.8_z1match_s101", "unfiltered__rotated_zone1_global_z1match_s101",
        "comp_only__full_mlp_hooked", "comp_only__sym_excl__full_mlp_outscale_global_z1match",
        "comp_only__sym_excl__zone1", "comp_only__sym_excl__zone2_all",
        "comp_only__sym_excl__zone2_postnorm_matched", "comp_only__rotated_zone1_global_z1match_s101",
    ]
    for an in expected_arms:
        assert an in res1["arms"], f"Missing expected arm {an!r}"
        ps = res1["arms"][an]["perturbation_stats"]
        assert "macro_dy_act_rms" in ps and "macro_dy_down_rms" in ps
        if res1["arms"][an]["policy"] == "symmetric_exclusion":
            assert ps["total_mask_ones_on_ineligible_cot"] == 0
            assert ps["total_ineligible_write_energy"] == 0.0
        if res1["arms"][an]["arm_kind"] == "zone2_all":
            assert ps["total_overlap_with_orig_z1_cot"] == 0

    # Verify 2-scale arm logs independent component + total post-RMSNorm gates
    wm_2s = res1["arms"]["sym_excl__rotated_zone1_2scale_z1match_s101"]["write_match"]
    assert "act_comp_ratio" in wm_2s and "down_comp_ratio" in wm_2s and "total_postnorm_ratio" in wm_2s
    assert "component_match_valid" in wm_2s and "total_write_match_valid" in wm_2s

    assert res1["arms"]["static_top7.8_f1_to_z1"]["extrapolation"] is True
    assert res1["arms"]["static_top7.8_f1_to_sr"]["extrapolation"] is False

    # Resume run: MUST hit verified cache and match bit-identically!
    res2 = run_v6_exp1(
        out_dir=out_dir,
        blocks={0, 1, 2, 3, 4, 5},
        max_batch_tokens=256,
        max_bs=4,
        kl_chunk_size=16,
        max_coupled_iters=2,
        n_boot=100,
        n_logit_diag=4,
        smoke=True,
        force=False,
        device_str="cpu",
        injected_models=(base, rl),
        injected_inputs=injected_inputs,
        pad_token_id=0,
    )
    assert res2["run_fingerprint"] == res1["run_fingerprint"]
    for an in expected_arms:
        assert res2["arms"][an]["macro_kl"] == res1["arms"][an]["macro_kl"]

    # Stale cache rejection: tamper with a shard's embedded fingerprint -> MUST fail loudly!
    fp = res1["run_fingerprint"]
    shard_p = out_dir / "shards_v6_exp1" / f"sym_excl__zone1_{fp}.json"
    tampered = json.loads(shard_p.read_text(encoding="utf-8"))
    tampered["run_fingerprint"] = "0000000000000000"
    shard_p.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="Stale/mismatched cache"):
        load_verified_cache(shard_p, expected_fingerprint=fp)


# ---------------------------------------------------------------------------
# Test 10: Pure-Python Optional `scipy` Fallbacks Precision
# ---------------------------------------------------------------------------

def test_pure_python_scipy_fallbacks_precision() -> None:
    # Exact K=5 1-draw critical value: t_{0.975, 4} * sqrt(1 + 1/5) = 3.041443227583...
    t_crit_4 = _pure_student_t_ppf(0.975, df=4.0)
    assert abs(t_crit_4 - 2.7764451051977987) < 1e-10
    assert abs(t_crit_4 * math.sqrt(1.2) - 2.7764451051977987 * math.sqrt(1.2)) < 1e-10
    assert abs(t_crit_4 * math.sqrt(1.2) - 3.041443227583) < 1e-9
    assert abs(2.0 * _pure_student_t_sf(t_crit_4, df=4.0) - 0.05) < 1e-10

    # Symmetry & continuous Satterthwaite df round-trip
    for df in (1.0, 1.75, 4.0, 12.3, 127.0):
        for q in (0.90, 0.95, 0.975):
            x = _pure_student_t_ppf(q, df=df)
            assert abs(_pure_student_t_sf(x, df=df) - (1.0 - q)) < 1e-10
            assert abs(_pure_student_t_ppf(1.0 - q, df=df) + x) < 1e-10

    # Wilcoxon pure fallback sanity (exact for small n, tie-safe, monotonic)
    p_all_pos = _pure_wilcoxon_pvalue(np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]))
    assert abs(p_all_pos - (2.0 / 256.0)) < 1e-12
    assert _pure_wilcoxon_pvalue(np.zeros(10)) == 1.0

    # If scipy is installed, verify exact agreement across continuous dfs and Wilcoxon!
    try:
        from scipy.stats import t as sp_t
        from scipy.stats import wilcoxon as sp_wilcoxon
    except ModuleNotFoundError:
        return

    for df in (1.0, 2.5, 4.0, 15.7, 127.0):
        for q in (0.05, 0.95, 0.975):
            assert abs(_pure_student_t_ppf(q, df) - float(sp_t.ppf(q, df))) < 1e-9
        for x in (0.0, 0.5, 2.7764, 5.0):
            assert abs(_pure_student_t_sf(x, df) - float(sp_t.sf(x, df))) < 1e-9

    d_small = np.array([0.1, -0.3, 0.5, 0.8, 1.2, 1.9, -0.2, 2.5, 3.1, 4.0])
    assert abs(_pure_wilcoxon_pvalue(d_small) - float(sp_wilcoxon(d_small).pvalue)) < 1e-12
