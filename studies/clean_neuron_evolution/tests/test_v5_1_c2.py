"""Pure-CPU unit tests for V5.1 Control C2 (`v5_1_clean_domain_and_gsm8k.py`).

Verifies:
  1. Zero-pad packing (`pack_unpadded_token_blocks`): exact `[n_docs, seq_len]` shape,
     `pad_count == 0`, `eos_token_id` separators, stripping stray `pad_token_id`, and loud
     failure on insufficient tokens.
  2. `TrackedQuantileAblationContext` + `evaluate_unpadded_domain_ablation`: exact in-domain
     calibration, `gate_pad_zero`, `gate_frac_pass`, and `zero` & `mean` ablation tracking
     in both `native` and `rotated` bases.
  3. `build_zone_mask_fp32` & `MatchedCountZoneDeltaContext`:
     - `zone2_sub7.8` strict disjointness from `zone1_top7.8` (`overlap == 0` on every token)
     - Exact `7.8%` density for `zone2_sub7.8` and `random_7.8`, exact `92.2%` for `random_92.2`
     - `full_mlp` matches exact RL model output to fp32 precision.
  4. `calibrate_swiglu_output_norms` & `OutputNormMatchedMLPContext`:
     - Exact per-layer `||Δy_gate||_2`, `||Δy_up||_2`, `||Δy_down||_2`
     - `scale_gate[l] = ||Δy_down||_2 / ||Δy_gate||_2`, `scale_up[l] = ||Δy_down||_2 / ||Δy_up||_2`
     - Under `OutputNormMatchedMLPContext`, resulting `||y_out - y_base||_2` matches
       `||Δy_down||_2` identically per layer.
  5. Prompt formatting & `build_on_policy_cot_tensors`: `cot_mask` is strictly False on prompt
     and pad tokens and True only on CoT completion tokens.
"""
from __future__ import annotations

import copy
from types import SimpleNamespace
from typing import List

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from studies.clean_neuron_evolution.lib.mlp_adapter import MLPAdapter
from studies.clean_neuron_evolution.v5_physics.run_p3_posttraining_physics import (
    _fast_haar_orthogonal_fp32,
    compute_mlp_deltas_fp32,
    extract_mlp_weights_cpu,
)
from studies.clean_neuron_evolution.v5_physics.v5_1_clean_domain_and_gsm8k import (
    MatchedCountZoneDeltaContext,
    OutputNormMatchedMLPContext,
    TrackedQuantileAblationContext,
    build_on_policy_cot_tensors,
    build_zone_mask_fp32,
    calibrate_swiglu_output_norms,
    evaluate_unpadded_domain_ablation,
    format_gsm8k_prompt,
    pack_unpadded_token_blocks,
)


# ---------------------------------------------------------------------------
# Synthetic Tiny OLMo-3 SwiGLU Model & Mock Tokenizer
# ---------------------------------------------------------------------------

class _TinyRMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


class _TinySwiGLUMLP(nn.Module):
    def __init__(self, d_model: int, d_mlp: int):
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_mlp, bias=False)
        self.up_proj = nn.Linear(d_model, d_mlp, bias=False)
        self.down_proj = nn.Linear(d_mlp, d_model, bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class _TinyOLMo3Layer(nn.Module):
    def __init__(self, d_model: int, d_mlp: int):
        super().__init__()
        self.mlp = _TinySwiGLUMLP(d_model, d_mlp)
        self.post_feedforward_layernorm = _TinyRMSNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.post_feedforward_layernorm(self.mlp(x))


class _TinyOLMo3Model(nn.Module):
    def __init__(self, vocab: int = 128, d_model: int = 24, d_mlp: int = 100, n_layers: int = 2):
        super().__init__()
        self.config = SimpleNamespace(model_type="olmo3", vocab_size=vocab)
        self.embed = nn.Embedding(vocab, d_model)
        self.model = SimpleNamespace(layers=nn.ModuleList([_TinyOLMo3Layer(d_model, d_mlp) for _ in range(n_layers)]))
        self.layers = self.model.layers
        self.lm_head = nn.Linear(d_model, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None):
        h = self.embed(input_ids)
        for layer in self.layers:
            h = layer(h)
        return SimpleNamespace(logits=self.lm_head(h))


class _MockTokenizer:
    pad_token_id = 0
    eos_token_id = 1

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        # Map each whitespace-delimited token to an id in [2, 127], except literal "<pad>" -> 0
        out: List[int] = []
        for tok in text.split():
            if tok == "<pad>":
                out.append(self.pad_token_id)
            else:
                out.append(2 + (sum(ord(c) for c in tok) % 120))
        return out


# ---------------------------------------------------------------------------
# 1. Zero-Pad Packing Tests
# ---------------------------------------------------------------------------

def test_pack_unpadded_token_blocks_zero_pad_and_eos_sep():
    tok = _MockTokenizer()
    docs = [f"doc {i} alpha beta <pad> gamma delta epsilon zeta" for i in range(40)]
    tokens, pad_count = pack_unpadded_token_blocks(docs, tok, n_docs=8, seq_len=16, seed=42)

    assert tokens.shape == (8, 16)
    assert pad_count == 0
    assert int((tokens == tok.pad_token_id).sum().item()) == 0
    # Verify eos_token_id separators were actually inserted between documents
    assert int((tokens == tok.eos_token_id).sum().item()) > 0


def test_pack_unpadded_token_blocks_insufficient_raises():
    tok = _MockTokenizer()
    docs = ["short doc one", "short doc two"]
    with pytest.raises(RuntimeError, match="Insufficient tokens"):
        pack_unpadded_token_blocks(docs, tok, n_docs=10, seq_len=32, seed=42)


# ---------------------------------------------------------------------------
# 2. Clean Unpadded In-Domain Ablation & Frac Tracking
# ---------------------------------------------------------------------------

def test_evaluate_unpadded_domain_ablation_single_layer_exact_frac():
    torch.manual_seed(0)
    # Large vocab avoids artificial identical-embedding ties in a no-attention toy model
    model = _TinyOLMo3Model(vocab=4096, d_model=16, d_mlp=64, n_layers=2).eval()
    adapter = MLPAdapter.from_model(model)
    input_ids = torch.arange(2, 2 + 12 * 20, dtype=torch.long).reshape(12, 20)
    rot_map = {0: _fast_haar_orthogonal_fp32(64, seed=123, device=torch.device("cpu"))}

    res = evaluate_unpadded_domain_ablation(
        model=model,
        adapter=adapter,
        input_ids=input_ids,
        pad_count=0,
        layers=[0],
        q=0.922,
        batch_size=4,
        device=torch.device("cpu"),
        rot_map_gpu=rot_map,
    )

    assert res["gate_pad_zero"] is True
    for mode in ("zero", "mean"):
        m = res[mode]
        assert m["gate_pad_zero"] is True
        # Single-layer in-domain calibration guarantees exact frac matching (within 1/N_tok)
        assert m["frac_diff"] < 0.002
        assert m["gate_frac_pass"] is True
        assert abs(m["actual_frac_nat"] - 0.922) < 0.01
        assert abs(m["actual_frac_rot"] - 0.922) < 0.01
        assert m["kl_nat"] >= 0.0 and m["kl_rot"] >= 0.0


# ---------------------------------------------------------------------------
# 3. Matched-Count Zone Mask Disjointness & Exact 7.8% Density
# ---------------------------------------------------------------------------

def test_zone2_sub78_strict_disjointness_and_exact_density():
    torch.manual_seed(7)
    d_mlp = 1000
    a_base = torch.randn(4, 16, d_mlp, dtype=torch.float32)
    # Calibrate exact 92.2% threshold per neuron
    flat_abs = a_base.abs().reshape(-1, d_mlp)
    k_q = int(0.922 * flat_abs.shape[0])
    tau = torch.kthvalue(flat_abs, k=k_q, dim=0).values

    m_z1_bool = a_base.abs() > tau
    expected_k_small = round((1.0 - 0.922) * d_mlp)  # 78
    expected_density_small = expected_k_small / d_mlp  # 0.078
    expected_density_large = (d_mlp - expected_k_small) / d_mlp  # 0.922

    gen = torch.Generator().manual_seed(42)
    mask_z1, ov_z1 = build_zone_mask_fp32(a_base, tau, "zone1_top7.8", q_zone2=0.922, generator=gen)
    mask_z2_sub, ov_z2_sub = build_zone_mask_fp32(a_base, tau, "zone2_sub7.8", q_zone2=0.922, generator=gen)
    mask_rand78, _ = build_zone_mask_fp32(a_base, tau, "random_7.8", q_zone2=0.922, generator=gen)
    mask_z2_all, ov_z2_all = build_zone_mask_fp32(a_base, tau, "zone2_all92.2", q_zone2=0.922, generator=gen)
    mask_rand922, _ = build_zone_mask_fp32(a_base, tau, "random_92.2", q_zone2=0.922, generator=gen)

    # Strict disjointness of zone2_sub7.8 and zone2_all92.2 from zone1_top7.8
    assert ov_z2_sub == 0
    assert ov_z2_all == 0
    assert int(((mask_z2_sub > 0.5) & (mask_z1 > 0.5)).sum().item()) == 0
    assert torch.equal((mask_z1 + mask_z2_all), torch.ones_like(a_base))

    # Exact matched 7.8% neuron count per token for zone2_sub7.8 and random_7.8
    assert torch.all(mask_z2_sub.sum(dim=-1) == expected_k_small)
    assert torch.all(mask_rand78.sum(dim=-1) == expected_k_small)
    assert abs(float(mask_z2_sub.mean().item()) - expected_density_small) < 1e-6
    assert abs(float(mask_rand78.mean().item()) - expected_density_small) < 1e-6
    assert abs(float(mask_rand922.mean().item()) - expected_density_large) < 1e-6


def test_matched_count_zone_context_full_matches_rl_and_tracks_zero_overlap():
    torch.manual_seed(11)
    base_model = _TinyOLMo3Model(vocab=64, d_model=16, d_mlp=100, n_layers=2).eval()
    rl_model = copy.deepcopy(base_model).eval()
    with torch.no_grad():
        for l in range(2):
            rl_model.layers[l].mlp.gate_proj.weight.add_(0.05 * torch.randn_like(rl_model.layers[l].mlp.gate_proj.weight))
            rl_model.layers[l].mlp.up_proj.weight.add_(0.05 * torch.randn_like(rl_model.layers[l].mlp.up_proj.weight))
            rl_model.layers[l].mlp.down_proj.weight.add_(0.05 * torch.randn_like(rl_model.layers[l].mlp.down_proj.weight))

    base_adapter = MLPAdapter.from_model(base_model)
    rl_adapter = MLPAdapter.from_model(rl_model)
    w_base = extract_mlp_weights_cpu(base_adapter, [0, 1], dtype=torch.float32)
    w_rl = extract_mlp_weights_cpu(rl_adapter, [0, 1], dtype=torch.float32)
    deltas = compute_mlp_deltas_fp32(w_base, w_rl)

    x_ids = torch.randint(2, 60, (4, 12), dtype=torch.long)
    io = base_adapter.capture_mlp_io_fp32(x_ids, layers=[0, 1], token_positions=None, fold_pre_ln=True)
    tau_map = {
        l: torch.quantile(io[l]["a"].abs().reshape(-1, 100), 0.922, dim=0)
        for l in (0, 1)
    }

    with torch.inference_mode():
        logits_rl = rl_model(x_ids).logits
        with MatchedCountZoneDeltaContext(base_adapter, deltas, tau_map, condition="full_mlp", seed=42):
            logits_full = base_model(x_ids).logits
        assert torch.allclose(logits_full, logits_rl, atol=1e-4)

        ctx_z2sub = MatchedCountZoneDeltaContext(base_adapter, deltas, tau_map, condition="zone2_sub7.8", seed=42)
        with ctx_z2sub:
            _ = base_model(x_ids).logits
        stats = ctx_z2sub.get_stats()
        assert stats["overlap_with_zone1"] == 0
        assert abs(stats["mean_mask_density"] - 0.08) < 1e-6  # round(0.078 * 100) = 8 / 100


# ---------------------------------------------------------------------------
# 4. Output-Norm-Matched SwiGLU Scaling Verification
# ---------------------------------------------------------------------------

def test_output_norm_matched_swiglu_exact_l2_matching():
    torch.manual_seed(21)
    base_model = _TinyOLMo3Model(vocab=64, d_model=16, d_mlp=64, n_layers=2).eval()
    rl_model = copy.deepcopy(base_model).eval()
    with torch.no_grad():
        for l in range(2):
            # Intentionally make down_proj delta 5x larger than gate_proj and 0.3x of up_proj
            rl_model.layers[l].mlp.gate_proj.weight.add_(0.02 * torch.randn_like(rl_model.layers[l].mlp.gate_proj.weight))
            rl_model.layers[l].mlp.up_proj.weight.add_(0.15 * torch.randn_like(rl_model.layers[l].mlp.up_proj.weight))
            rl_model.layers[l].mlp.down_proj.weight.add_(0.10 * torch.randn_like(rl_model.layers[l].mlp.down_proj.weight))

    base_adapter = MLPAdapter.from_model(base_model)
    rl_adapter = MLPAdapter.from_model(rl_model)
    w_base = extract_mlp_weights_cpu(base_adapter, [0, 1], dtype=torch.float32)
    w_rl = extract_mlp_weights_cpu(rl_adapter, [0, 1], dtype=torch.float32)
    deltas = compute_mlp_deltas_fp32(w_base, w_rl)

    x_ids = torch.randint(2, 60, (6, 10), dtype=torch.long)
    attn_mask = torch.ones_like(x_ids)

    calib = calibrate_swiglu_output_norms(
        base_model, base_adapter, deltas, x_ids, attn_mask, batch_size=3, device=torch.device("cpu")
    )

    # Verify scale formulas
    for l in (0, 1):
        n_down = calib["per_layer_l2"]["down_only"][str(l)]
        n_gate = calib["per_layer_l2"]["gate_only"][str(l)]
        n_up = calib["per_layer_l2"]["up_only"][str(l)]
        assert abs(calib["scale_gate"][l] - n_down / n_gate) < 1e-6
        assert abs(calib["scale_up"][l] - n_down / n_up) < 1e-6

    # Verify actual layer-0 MLP output delta ||y_out - y_base||_2 under OutputNormMatchedMLPContext
    # matches ||Δy_down||_2 to < 1e-4 relative error!
    # Hook post_feedforward_layernorm pre-input so it observes the final output of mlp AFTER its forward hooks.
    captured: dict[str, torch.Tensor] = {}

    def _capture_l0_post(_mod, args):
        captured["y"] = args[0].detach().clone()

    h = base_model.layers[0].post_feedforward_layernorm.register_forward_pre_hook(_capture_l0_post)
    try:
        with torch.inference_mode():
            base_model(x_ids)
            y_base_l0 = captured["y"].clone()

            # Check gate_norm_matched
            with OutputNormMatchedMLPContext(base_adapter, deltas, "gate_proj", calib["scale_gate"]):
                base_model(x_ids)
                y_gate_scaled_l0 = captured["y"].clone()
            dy_gate_scaled_norm = float(torch.linalg.norm(y_gate_scaled_l0 - y_base_l0).item())
            target_down_norm = calib["per_layer_l2"]["down_only"]["0"]
            assert abs(dy_gate_scaled_norm - target_down_norm) / target_down_norm < 1e-4

            # Check up_norm_matched
            with OutputNormMatchedMLPContext(base_adapter, deltas, "up_proj", calib["scale_up"]):
                base_model(x_ids)
                y_up_scaled_l0 = captured["y"].clone()
            dy_up_scaled_norm = float(torch.linalg.norm(y_up_scaled_l0 - y_base_l0).item())
            assert abs(dy_up_scaled_norm - target_down_norm) / target_down_norm < 1e-4
    finally:
        h.remove()


# ---------------------------------------------------------------------------
# 5. Prompt Formatting & On-Policy CoT Mask Construction
# ---------------------------------------------------------------------------

def test_prompt_formatting_and_cot_mask():
    pa = format_gsm8k_prompt("What is 2+2?", "prompt_a")
    pb = format_gsm8k_prompt("What is 2+2?", "prompt_b")
    assert "\\boxed{}" in pa and "Question: What is 2+2?" in pa
    assert "<|user|>" in pb and "<|assistant|>" in pb and "<think>" in pb

    tok = _MockTokenizer()
    rollouts = [
        {"prompt": "Question two plus two", "completion": "Step one four"},
        {"prompt": "Question three plus five", "completion": "Step one eight final answer eight"},
    ]
    ids, attn, cot_mask = build_on_policy_cot_tensors(tok, rollouts, max_seq_len=32)

    assert ids.shape == attn.shape == cot_mask.shape
    # Prompt tokens (first 4 tokens) must have cot_mask == False
    assert not cot_mask[0, :4].any()
    assert not cot_mask[1, :4].any()
    # Completion tokens must have cot_mask == True
    assert cot_mask[0, 4:7].all()
    # Pad tokens on shorter row 0 must have attn == 0 and cot_mask == False
    assert (attn[0, 7:] == 0).all()
    assert not cot_mask[0, 7:].any()
    assert (ids[0, 7:] == tok.pad_token_id).all()
