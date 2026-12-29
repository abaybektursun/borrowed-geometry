"""Pure-CPU synthetic unit tests for V6-Exp4 (`v6_exp4_e1_intervention_identification.py`).

Tests all Audit-Gate-0 invariants across three realistic synthetic mock architectures
with genuine causal self-attention mixing across sequence positions:
  (a) Post-RMSNorm SwiGLU (`OLMo-3` mock: `d_model=16, d_mlp=32, n_layers=4`)
  (b) Pre-LN Biased-GELU with parallel residual & non-zero `dense_4h_to_h.bias`
      (`Pythia` mock: `d_model=16, d_mlp=32, n_layers=4`)
  (c) 4-expert top-2 Sparse MoE (`OLMoE` mock: `d_model=16, d_exp=16, num_experts=4, top_k=2, n_layers=4`)

Verifies:
  1. Exact 191-style `T-1` scored support (position `T-1` bit-exact untouched in every hook),
     zero-cost `no_pos0` & `pos0_energy_share` diagnostics, and `191-vs-192` parity audit.
  2. Suffix-layer vs full-pass bitwise parity (`max_abs_kl < 1e-6`, `rms_logit < 1e-5`,
     `max_abs_logit < 5e-5`) across OLMo-3, Pythia, and OLMoE + loud fallback on forced fail.
  3. Exact `FS_ActEM`, `FS_WriteEM`, `FS_PostNormEM` (including `alpha > 1.0` AND explicit
     `no_bracket_in_search` trigger!), Pythia `alpha_post == alpha_write` identity &
     `rot_FS_WriteEM_PerTok`, plus vectorized `rot_FS_PostNormEM_PerTok` parity with scalar solver.
  4. Exact 3-term DC bias identity (`< 1e-9`), 5-fold article-cross-fitted mean (strict zero
     article leakage across all folds), `nat_zero_plus_perm_mu_write_matched` (`K=3` seeds `{7,8,9}`),
     dose curves (`alpha in {0.25, 0.50, 1.00}`), `chi_cross`, radial/tangential split,
     cal-vs-eval drift, and `Q1..Q5` quintiles.
  5. Exact two-way crossed ANOVA variance component recovery on synthetic `(G=31, K=5)` known-variance
     data, Satterthwaite CI, AND mathematical distinction between layer-aware `MoL` pigeonhole
     bootstrap vs tuple-aware `4L` bootstrap + fixed-peak/reselected-peak trajectory curves.
  6. Exact `OLMoE` summed-routed-expert write matching (proving cross-expert interference
     `chi_cross_expert != 1.0` differs from separate expert sum!), `IE_haar`, `IE_fwht`,
     `LW_fwht` identity controls (`< 1e-7` KL), `LW_fwht` non-Haar labeling, and `1L` & `4L`
     bridges across OLMoE, Pythia-160M (`zero`, `cond_mean`, `uncond_mean`), OLMo-3, and Pythia-6.9B.
  7. Dependency-hashed atomic shard caching (stale-cache rejection + `--force`) and CLI parsing.
"""

from __future__ import annotations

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
from studies.clean_neuron_evolution.v6_physics import (
    v6_exp4_e1_intervention_identification as exp4,
)
from studies.clean_neuron_evolution.v6_physics.v6_common import (
    atomic_write_json,
    load_verified_cache,
    post_rmsnorm_write_sq_from_6scalars,
    solve_scale_nonmonotone,
)

OlmoeAdapter = exp4.OlmoeAdapter


# ---------------------------------------------------------------------------
# Realistic Tiny Synthetic Mock Architectures (Causal Attention + MLP / MoE)
# ---------------------------------------------------------------------------

class _TinyRMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x32 = x.to(torch.float32)
        rms = torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x32 * rms * self.weight).to(x.dtype)


class _TinyCausalSelfAttn(nn.Module):
    """Lightweight single-head causal self-attention so downstream layers mix tokens causally."""

    def __init__(self, d_model: int):
        super().__init__()
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.scale = 1.0 / math.sqrt(float(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        causal = torch.triu(torch.ones((T, T), dtype=torch.bool, device=x.device), diagonal=1)
        scores = scores.masked_fill(causal.unsqueeze(0), -1e9)
        attn = F.softmax(scores, dim=-1)
        return self.out_proj(torch.matmul(attn, v))


class _TinySwiGLUMLP(nn.Module):
    def __init__(self, d_model: int, d_mlp: int):
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_mlp, bias=False)
        self.up_proj = nn.Linear(d_model, d_mlp, bias=False)
        self.down_proj = nn.Linear(d_mlp, d_model, bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class _TinyOlmo3Layer(nn.Module):
    """Post-RMSNorm SwiGLU decoder layer matching Olmo3DecoderLayer exact residual topology."""

    def __init__(self, d_model: int, d_mlp: int):
        super().__init__()
        self.self_attn = _TinyCausalSelfAttn(d_model)
        self.post_attention_layernorm = _TinyRMSNorm(d_model)
        self.mlp = _TinySwiGLUMLP(d_model, d_mlp)
        self.post_feedforward_layernorm = _TinyRMSNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.post_attention_layernorm(self.self_attn(x))
        x = residual + x
        residual = x
        x = self.post_feedforward_layernorm(self.mlp(x))
        return residual + x


class MockOlmo3Model(nn.Module):
    def __init__(self, vocab: int = 48, d_model: int = 16, d_mlp: int = 32, n_layers: int = 4, seed: int = 11):
        super().__init__()
        torch.manual_seed(seed)
        self.config = SimpleNamespace(model_type="olmo3", vocab_size=vocab, hidden_size=d_model)
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab, d_model)
        self.model.layers = nn.ModuleList([_TinyOlmo3Layer(d_model, d_mlp) for _ in range(n_layers)])
        self.model.norm = _TinyRMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab, bias=False)
        # Non-unit RMSNorm weights to ensure gamma is properly exercised
        with torch.no_grad():
            for lyr in self.model.layers:
                lyr.post_feedforward_layernorm.weight.uniform_(0.7, 1.5)
            self.model.norm.weight.uniform_(0.8, 1.3)

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
        h = self.model.embed_tokens(input_ids)
        for lyr in self.model.layers:
            h = lyr(h)
        h = self.model.norm(h)
        return SimpleNamespace(logits=self.lm_head(h))


class _TinyBiasedGELUMLP(nn.Module):
    def __init__(self, d_model: int, d_mlp: int):
        super().__init__()
        self.dense_h_to_4h = nn.Linear(d_model, d_mlp, bias=True)
        self.dense_4h_to_h = nn.Linear(d_mlp, d_model, bias=True)
        self.act = nn.GELU(approximate="none")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dense_4h_to_h(self.act(self.dense_h_to_4h(x)))


class _TinyPythiaLayer(nn.Module):
    """Pre-LN Biased-GELU decoder layer with parallel residual & large non-zero down bias."""

    def __init__(self, d_model: int, d_mlp: int):
        super().__init__()
        self.use_parallel_residual = True
        self.input_layernorm = nn.LayerNorm(d_model)
        self.attention = _TinyCausalSelfAttn(d_model)
        self.post_attention_layernorm = nn.LayerNorm(d_model)
        self.mlp = _TinyBiasedGELUMLP(d_model, d_mlp)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn_out = self.attention(self.input_layernorm(x))
        mlp_out = self.mlp(self.post_attention_layernorm(x))
        return mlp_out + attn_out + x


class MockPythiaModel(nn.Module):
    def __init__(self, vocab: int = 48, d_model: int = 16, d_mlp: int = 32, n_layers: int = 4, seed: int = 23):
        super().__init__()
        torch.manual_seed(seed)
        self.config = SimpleNamespace(model_type="gpt_neox", vocab_size=vocab, hidden_size=d_model, hidden_act="gelu")
        self.gpt_neox = nn.Module()
        self.gpt_neox.embed_in = nn.Embedding(vocab, d_model)
        self.gpt_neox.layers = nn.ModuleList([_TinyPythiaLayer(d_model, d_mlp) for _ in range(n_layers)])
        self.gpt_neox.final_layer_norm = nn.LayerNorm(d_model)
        self.embed_out = nn.Linear(d_model, vocab, bias=False)
        # Deliberately inject large biases to test bias preservation and DC shift
        with torch.no_grad():
            for lyr in self.gpt_neox.layers:
                lyr.mlp.dense_h_to_4h.bias.normal_(mean=-0.6, std=0.4)
                lyr.mlp.dense_4h_to_h.bias.normal_(mean=0.5, std=1.2)

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
        h = self.gpt_neox.embed_in(input_ids)
        for lyr in self.gpt_neox.layers:
            h = lyr(h)
        h = self.gpt_neox.final_layer_norm(h)
        return SimpleNamespace(logits=self.embed_out(h))


class _TinyOlmoeRouter(nn.Module):
    def __init__(self, d_model: int, num_experts: int, top_k: int, norm_topk_prob: bool = False):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.norm_topk_prob = norm_topk_prob
        self.weight = nn.Parameter(torch.randn(num_experts, d_model) * 0.3)

    def forward(self, h: torch.Tensor):
        logits = F.linear(h, self.weight)
        probs = F.softmax(logits, dim=-1, dtype=torch.float32)
        w, idx = torch.topk(probs, self.top_k, dim=-1)
        if self.norm_topk_prob:
            w = w / w.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        return logits, w.to(h.dtype), idx


class _TinyOlmoeFusedExperts(nn.Module):
    def __init__(self, num_experts: int, d_model: int, d_exp: int):
        super().__init__()
        self.num_experts = num_experts
        self.gate_up_proj = nn.Parameter(torch.randn(num_experts, 2 * d_exp, d_model) * 0.25)
        self.down_proj = nn.Parameter(torch.randn(num_experts, d_model, d_exp) * 0.25)

    def forward(self, h: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(h)
        for e in range(self.num_experts):
            hm = (top_k_index == e)
            if not bool(hm.any().item()):
                continue
            tok_idx, k_pos = torch.where(hm)
            g, u = F.linear(h[tok_idx], self.gate_up_proj[e]).chunk(2, dim=-1)
            a = F.silu(g) * u * top_k_weights[tok_idx, k_pos].unsqueeze(-1)
            out.index_add_(0, tok_idx, F.linear(a, self.down_proj[e]))
        return out


class _TinyOlmoeMLP(nn.Module):
    def __init__(self, d_model: int, d_exp: int, num_experts: int, top_k: int):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.norm_topk_prob = False
        self.gate = _TinyOlmoeRouter(d_model, num_experts, top_k, norm_topk_prob=False)
        self.experts = _TinyOlmoeFusedExperts(num_experts, d_model, d_exp)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        x_flat = x.reshape(-1, D)
        _, w, idx = self.gate(x_flat)
        y_flat = self.experts(x_flat, idx, w)
        return y_flat.reshape(B, T, D)


class _TinyOlmoeLayer(nn.Module):
    def __init__(self, d_model: int, d_exp: int, num_experts: int, top_k: int):
        super().__init__()
        self.input_layernorm = _TinyRMSNorm(d_model)
        self.self_attn = _TinyCausalSelfAttn(d_model)
        self.post_attention_layernorm = _TinyRMSNorm(d_model)
        self.mlp = _TinyOlmoeMLP(d_model, d_exp, num_experts, top_k)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x))
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class MockOlmoeModel(nn.Module):
    def __init__(
        self,
        vocab: int = 48,
        d_model: int = 16,
        d_exp: int = 16,
        num_experts: int = 4,
        top_k: int = 2,
        n_layers: int = 4,
        seed: int = 37,
    ):
        super().__init__()
        torch.manual_seed(seed)
        self.config = SimpleNamespace(
            model_type="olmoe",
            vocab_size=vocab,
            hidden_size=d_model,
            num_experts=num_experts,
            num_experts_per_tok=top_k,
            norm_topk_prob=False,
        )
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab, d_model)
        self.model.layers = nn.ModuleList(
            [_TinyOlmoeLayer(d_model, d_exp, num_experts, top_k) for _ in range(n_layers)]
        )
        self.model.norm = _TinyRMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
        h = self.model.embed_tokens(input_ids)
        for lyr in self.model.layers:
            h = lyr(h)
        h = self.model.norm(h)
        return SimpleNamespace(logits=self.lm_head(h))


def _make_synthetic_data(
    n_cal: int = 10,
    n_eval: int = 10,
    seq_len: int = 8,
    vocab: int = 48,
    seed: int = 7,
) -> Tuple[torch.Tensor, torch.Tensor, List[int]]:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    cal_ids = torch.randint(0, vocab, (n_cal, seq_len), generator=gen, dtype=torch.long)
    eval_ids = torch.randint(0, vocab, (n_eval, seq_len), generator=gen, dtype=torch.long)
    # 5 distinct articles with unequal block counts (2, 2, 2, 2, 2 or varying)
    eval_article_ids = [100 + (i % 5) for i in range(n_eval)]
    return cal_ids, eval_ids, eval_article_ids


# ---------------------------------------------------------------------------
# Test 1: Scored Support (T-1 untouched), no_pos0, Suffix Parity & Fallback
# ---------------------------------------------------------------------------

def test_scored_support_t_minus_1_untouched_and_suffix_parity_olmo3_and_pythia() -> None:
    cal_ids, eval_ids, art_ids = _make_synthetic_data(n_cal=8, n_eval=8, seq_len=9, seed=101)

    for model_cls, name in [(MockOlmo3Model, "olmo3"), (MockPythiaModel, "pythia")]:
        model = model_cls(d_model=16, d_mlp=32, n_layers=4, seed=11 if name == "olmo3" else 23).eval()
        adapter = MLPAdapter.from_model(model)
        ctx = exp4.SuffixExecutionContext(
            model=model,
            layers_all=adapter.layers,
            target_layers=[0, 1, 2, 3],
            eval_ids=eval_ids,
            batch_size=4,  # multi-batch to test batching too!
            device=torch.device("cpu"),
            capture_down_pre_fn=adapter._down_proj_module,
            post_norm_fn=adapter._post_mlp_norm,
        )

        # Verify suffix vs full parity on EVERY layer with a non-trivial perturbation on 0..T-2 ONLY
        for lyr in [0, 1, 2, 3]:
            torch.manual_seed(50 + lyr)
            W_down = adapter._down_proj_module(lyr).weight.detach().to(torch.float32)
            da = torch.randn(eval_ids.shape[0], eval_ids.shape[1] - 1, adapter.d_mlp) * 0.4
            dy = F.linear(da, W_down)
            rep = ctx.verify_suffix_parity(lyr, delta_y_full_tensor=dy, delta_a_full_tensor=da, scored_only=True)
            assert rep["passed"] is True, f"Suffix parity failed on {name} L={lyr}: {rep}"
            assert rep["max_abs_kl_diff"] < 1e-6
            assert rep["rms_logit_diff"] < 1e-5
            assert rep["max_abs_logit_diff"] < 5e-5
            assert rep["using_suffix"] is True

            # Verify position T-1 is BIT-EXACT untouched in _run_full_batch_delta_y (while 0..T-2 is modified!)
            end0 = 4
            y_base0 = ctx.y_base_cpu[lyr][:end0]
            captured_y: List[torch.Tensor] = []

            def _cap_y(_m, _i, out):
                y = out[0] if isinstance(out, tuple) else out
                captured_y.append(y.detach().clone())

            # Note: register_forward_hook runs in registration order, so attach our perturbation
            # via _run_full_batch_delta_y and verify its effect on layer output at T-1!
            h_after_base0 = ctx.h_after_L_base_cpu[lyr][:end0]
            captured_h_after: List[torch.Tensor] = []

            def _cap_ha(_m, _i, out):
                ho = out[0] if isinstance(out, tuple) else out
                captured_h_after.append(ho.detach().clone())

            h_cap = adapter.layers[lyr].register_forward_hook(_cap_ha)
            try:
                logits_full = ctx._run_full_batch_delta_y(lyr, 0, end0, dy[:end0], scored_only=True)
            finally:
                h_cap.remove()
            assert len(captured_h_after) == 1
            # Position T-1 must be BIT-EXACT equal to baseline, while 0..T-2 is modified!
            assert torch.equal(captured_h_after[0][:, -1, :], h_after_base0[:, -1, :]), (
                f"Position T-1 was modified on {name} L={lyr}!"
            )
            assert not torch.equal(captured_h_after[0][:, :-1, :], h_after_base0[:, :-1, :])

            logits_suf = ctx._run_suffix_batch(lyr, 0, 0, end0, dy[:end0], scored_only=True)
            assert torch.max(torch.abs(logits_suf - logits_full)).item() < 5e-5

            # Verify exact no_pos0 math against direct per-token KL slice [:, 1:]
            res_ev = ctx.eval_delta_y(lyr, dy, scored_only=True, return_per_tok_kl=True)
            kl_tok = res_ev.pop("_kl_per_tok")  # [N_eval, T-1]
            assert kl_tok.shape == (eval_ids.shape[0], eval_ids.shape[1] - 1)
            assert math.isclose(res_ev["kl_mean"], float(np.mean(kl_tok)), rel_tol=1e-12, abs_tol=1e-15)
            assert math.isclose(res_ev["kl_no_pos0_mean"], float(np.mean(kl_tok[:, 1:])), rel_tol=1e-12, abs_tol=1e-15)
            assert math.isclose(
                res_ev["pos0_kl_share"],
                float(np.sum(kl_tok[:, 0]) / max(np.sum(kl_tok), 1e-30)),
                rel_tol=1e-12,
                abs_tol=1e-15,
            )

        # Verify loud fallback when parity fails (corrupt with non-constant random vector outside LN nullspace)
        torch.manual_seed(999)
        ctx.y_base_cpu[1] = ctx.y_base_cpu[1] + torch.randn_like(ctx.y_base_cpu[1]) * 5.0
        ctx.h_after_L_base_cpu[1] = ctx.h_after_L_base_cpu[1] + torch.randn_like(ctx.h_after_L_base_cpu[1]) * 5.0
        W1 = adapter._down_proj_module(1).weight.detach().to(torch.float32)
        da1 = torch.randn(eval_ids.shape[0], eval_ids.shape[1] - 1, adapter.d_mlp) * 0.2
        dy1 = F.linear(da1, W1)
        rep_fail = ctx.verify_suffix_parity(1, delta_y_full_tensor=dy1, delta_a_full_tensor=da1, scored_only=True)
        assert rep_fail["passed"] is False
        assert rep_fail["using_suffix"] is False
        assert ctx.use_suffix[1] is False


# ---------------------------------------------------------------------------
# Test 2: Exact FS_ActEM, FS_WriteEM, FS_PostNormEM (alpha>1 & no_bracket),
#         PerTok, 3-term DC Identity, 5-fold Cross-Fit, Perm-Mu, Dose Curves
# ---------------------------------------------------------------------------

def test_nonmonotone_postnorm_alpha_gt_1_no_bracket_and_pertok_parity() -> None:
    rng = np.random.default_rng(123)
    N, S, D = 4, 6, 16
    y = rng.normal(size=(N, S, D))
    dy = rng.normal(size=(N, S, D)) * 0.15  # small perturbation -> needs alpha > 1 for larger target
    gamma = rng.uniform(0.7, 1.5, size=(D,))
    eps = 1e-6

    scalars = {
        "yy": np.sum(y * y, axis=-1),
        "yd": np.sum(y * dy, axis=-1),
        "dd": np.sum(dy * dy, axis=-1),
        "uu": np.sum((gamma * y) ** 2, axis=-1),
        "uv": np.sum((gamma * y) * (gamma * dy), axis=-1),
        "vv": np.sum((gamma * dy) ** 2, axis=-1),
    }

    # Case A: target requiring alpha > 1.0 (e.g. true alpha = 2.75)
    e_at_275_tok = post_rmsnorm_write_sq_from_6scalars(**scalars, scale=2.75, d_model=D, eps=eps)
    target_gt1 = float(np.sum(e_at_275_tok))
    sol_gt1 = exp4.solve_global_postnorm_scale(scalars, target_gt1, d_model=D, eps=eps, is_identity_norm=False)
    assert sol_gt1["status"] == "matched"
    assert sol_gt1["valid_match"] is True
    assert sol_gt1["scale"] > 1.0
    assert sol_gt1["rel_err"] < 1e-7

    # Case B: unreachable target above Post-RMSNorm saturation ceiling -> MUST trigger no_bracket_in_search!
    huge_target = float(100.0 * N * S * D * np.max(gamma ** 2))
    sol_nb = exp4.solve_global_postnorm_scale(scalars, huge_target, d_model=D, eps=eps, is_identity_norm=False)
    assert sol_nb["status"] == "no_bracket_in_search"
    assert sol_nb["valid_match"] is False
    assert sol_nb["validity_status"] == "no_bracket_in_search_does_not_count"
    assert sol_nb["bracket"] is None

    # Case C: vectorized per-token solver matches scalar solve_scale_nonmonotone to < 1e-10!
    pt_scales, pt_meta = exp4.solve_pertok_postnorm_scales(
        scalars, target_e_post_tok=e_at_275_tok, d_model=D, eps=eps, is_identity_norm=False
    )
    assert pt_meta["valid_match"] is True
    assert pt_meta["n_no_bracket_tokens"] == 0
    assert pt_meta["rel_err_total"] < 1e-8
    for b in range(N):
        for t in range(S):
            sc_bt = {k: v[b : b + 1, t : t + 1] for k, v in scalars.items()}
            sol_scalar = solve_scale_nonmonotone(
                lambda s: float(post_rmsnorm_write_sq_from_6scalars(**sc_bt, scale=s, d_model=D, eps=eps).sum()),
                target=float(e_at_275_tok[b, t]),
                alpha_max=exp4.POSTNORM_ALPHA_MAX,
                n_bisect=exp4.POSTNORM_N_BISECT,
            )
            assert abs(pt_scales[b, t] - sol_scalar["scale"]) < 1e-10


def test_full_olmo3_and_pythia_dense_eval_contrasts_dose_audit_and_4l() -> None:
    cal_ids, eval_ids, art_ids = _make_synthetic_data(n_cal=10, n_eval=10, seq_len=8, seed=42)

    # --- A. OLMo-3 mock (Post-RMSNorm SwiGLU) with final extras + 191-vs-192 audit + 4L bridge ---
    m_olmo = MockOlmo3Model(d_model=16, d_mlp=32, n_layers=4, seed=11).eval()
    ad_olmo = MLPAdapter.from_model(m_olmo)
    res_olmo = exp4.evaluate_dense_checkpoint_v6_exp4(
        adapter=ad_olmo,
        cal_ids=cal_ids,
        eval_ids=eval_ids,
        eval_article_ids=art_ids,
        layers=[0, 2],
        model_key="olmo3-mock",
        modes=["zero", "cond_mean"],
        q=0.75,
        k_rotations=3,
        batch_size=5,
        n_boot=200,
        seed=42,
        device=torch.device("cpu"),
        run_final_extras=True,
        run_191_vs_192_audit=True,
        run_4l_bridge=True,
    )

    assert res_olmo["scored_len"] == 7
    assert res_olmo["checkpoint_summary"]["all_suffix_parity_passed"] is True
    assert res_olmo["checkpoint_summary"]["max_identity_kl"] < 1e-7

    for lyr_str in ("0", "2"):
        ld = res_olmo["layers"][lyr_str]
        assert ld["postnorm_is_identity"] is False
        # Exact 3-term DC identity (< 1e-9!)
        dc_id = ld["nat_dc_bias_3term_identity"]
        assert dc_id["identity_gate_pass"] is True
        assert dc_id["rel_residual"] < 1e-9
        # Q1..Q5 quintiles present
        assert set(ld["nat_quintiles_Q1_Q5"]["quintiles"].keys()) == {"Q1", "Q2", "Q3", "Q4", "Q5"}
        # Cal-vs-eval drift present
        assert "mu_drift_rel" in ld["cal_eval_drift_nat"]

        for mode in ("zero", "cond_mean"):
            md = ld["modes"][mode]
            nat = md["native"]
            # Radial + tangential energy fractions sum to 1.0
            assert math.isclose(nat["radial_energy_frac"] + nat["tangential_energy_frac"], 1.0, abs_tol=1e-9)
            assert 0.0 <= nat["pos0_act_energy_share"] <= 1.0
            assert 0.0 <= nat["pos0_write_energy_share"] <= 1.0
            assert 0.0 <= nat["pos0_post_energy_share"] <= 1.0
            assert nat["chi_cross_diag"]["chi_cross"] > 0.0

            for r in md["rotations"]:
                arms = r["arms"]
                # Exact count match on rot_raw
                assert arms["rot_raw"]["frac_diff_vs_nat"] == 0.0
                # Exact FS_ActEM & FS_WriteEM matching
                assert arms["rot_FS_ActEM"]["E_act_rel_err"] < 1e-6
                assert arms["rot_FS_WriteEM"]["E_write_rel_err"] < 1e-6
                # OLMo-3 PostNormEM + PerTok present
                assert "rot_FS_PostNormEM" in arms
                if arms["rot_FS_PostNormEM"]["valid_match"]:
                    assert arms["rot_FS_PostNormEM"]["E_post_rel_err"] < 1e-5
                assert "rot_FS_PostNormEM_PerTok" in arms
                assert "rot_EM_prefix" in arms
                assert 0.0 < arms["rot_EM_prefix"]["rot_frac_ablated"] <= 1.0

        # Write-matched dose curves (Codex P0-5): exact achieved Post-RMSNorm energy equality < 1e-6!
        for mode in ("zero", "cond_mean"):
            dc_m = ld["dose_curves"][mode]
            assert dc_m["primary_rotated_key"] == "rot_write_matched_dose"
            assert dc_m["matching_mode"] == "postnorm_write_energy_matched"
            assert dc_m["valid_match"] is True
            assert dc_m["validity_status"] == "valid"
            assert set(dc_m["native"].keys()) == {"0.25", "0.50", "1.00"}
            assert set(dc_m["rot_write_matched_dose"].keys()) == {"0.25", "0.50", "1.00"}
            assert set(dc_m["rot_pre_write_matched_dose"].keys()) == {"0.25", "0.50", "1.00"}
            assert set(dc_m["rot_raw_alpha"].keys()) == {"0.25", "0.50", "1.00"}
            assert math.isclose(
                dc_m["native"]["1.00"]["kl_mean"],
                ld["modes"][mode]["native"]["kl_mean"],
                rel_tol=1e-12,
                abs_tol=1e-15,
            )
            assert math.isclose(
                dc_m["rot_write_matched_dose"]["1.00"]["per_rotation"][0]["kl_mean"],
                ld["modes"][mode]["rotations"][0]["arms"]["rot_FS_PostNormEM"]["kl_mean"],
                rel_tol=1e-12,
                abs_tol=1e-15,
            )
            assert math.isclose(
                dc_m["rot_raw_alpha"]["1.00"]["per_rotation"][0]["kl_mean"],
                ld["modes"][mode]["rotations"][0]["arms"]["rot_raw"]["kl_mean"],
                rel_tol=1e-12,
                abs_tol=1e-15,
            )
            for a_key in ("0.25", "0.50", "1.00"):
                nat_d = dc_m["native"][a_key]
                assert 0.0 <= nat_d["pos0_write_energy_share"] <= 1.0
                assert 0.0 <= nat_d["pos0_post_energy_share"] <= 1.0
                rot_blk = dc_m["rot_write_matched_dose"][a_key]
                assert rot_blk["valid_match"] is True
                assert rot_blk["validity_status"] == "valid"
                for ent in rot_blk["per_rotation"]:
                    assert ent["valid_match"] is True
                    assert ent["match_status"] == "matched"
                    assert ent["rel_err"] < 1e-6
                    assert math.isclose(ent["E_post"], nat_d["E_post"], rel_tol=1e-6, abs_tol=1e-12)
                    assert 0.0 <= ent["pos0_write_energy_share"] <= 1.0
                    assert 0.0 <= ent["pos0_post_energy_share"] <= 1.0
                # Confirm matching strictly improves energy parity vs unmatched rot_raw_alpha
                raw_errs = [
                    abs(e["E_post"] - nat_d["E_post"]) / max(nat_d["E_post"], 1e-30)
                    for e in dc_m["rot_raw_alpha"][a_key]["per_rotation"]
                ]
                assert max(raw_errs) > 1e-4, "Expected non-trivial energy gap on unmatched rot_raw_alpha!"
                for ent_pw in dc_m["rot_pre_write_matched_dose"][a_key]["per_rotation"]:
                    assert ent_pw["valid_match"] is True
                    assert math.isclose(ent_pw["E_write"], nat_d["E_write"], rel_tol=1e-6, abs_tol=1e-12)

        # Controlled sensitivity contrasts on OLMo-3 final
        sc = ld["sensitivity_contrasts"]
        for req_key in (
            "nat_cond_xfit_mu",
            "nat_cond_oracle_eval_mu",
            "nat_cond_scaled_to_zero_write",
            "nat_cond_scaled_to_zero_postnorm",
            "nat_cond_pertok_to_zero_postnorm",
            "nat_zero_plus_perm_mu_write_matched",
            "nat_dc_only",
        ):
            assert req_key in sc, f"Missing sensitivity contrast {req_key}"
        assert len(sc["nat_cond_xfit_mu"]["folds"]) == 5
        # Verify scaled_to_zero_write matches nat_zero E_write to < 1e-6
        assert math.isclose(
            sc["nat_cond_scaled_to_zero_write"]["E_write"],
            ld["modes"]["zero"]["native"]["E_write"],
            rel_tol=1e-6,
        )
        # Verify permuted-mu control runs K=3 seeds {7,8,9} and matches nat_cond E_write & E_post!
        pm = sc["nat_zero_plus_perm_mu_write_matched"]
        assert pm["seeds"] == [7, 8, 9]
        assert len(pm["per_seed"]) == 3
        for ent in pm["per_seed"]:
            assert math.isclose(
                ent["pre_write_matched"]["E_write"],
                ld["modes"]["cond_mean"]["native"]["E_write"],
                rel_tol=1e-6,
            )
            if ent["postnorm_matched"]["scale_info"]["valid_match"]:
                assert math.isclose(
                    ent["postnorm_matched"]["E_post"],
                    ld["modes"]["cond_mean"]["native"]["E_post"],
                    rel_tol=1e-5,
                )
    assert res_olmo["checkpoint_summary"]["dose_curves_validity"]["valid_match"] is True

    # 191-vs-192 audit present
    assert res_olmo["audit_191_vs_192"] is not None
    assert res_olmo["audit_191_vs_192"]["scored_len_new"] == 7
    assert res_olmo["audit_191_vs_192"]["legacy_len_old"] == 8

    # Simultaneous 4L bridge present with tuple-aware bootstrap & identity < 1e-7
    b4_olmo = res_olmo["bridge_4l"]
    assert b4_olmo is not None
    assert b4_olmo["identity_control_4l"]["gate_pass"] is True
    assert "rot_FS_PostNormEM" in b4_olmo["modes"]["zero"]["arms"]
    assert "pct_loss_increase_nat" in b4_olmo["modes"]["zero"]["native"]
    assert (
        b4_olmo["modes"]["zero"]["arms"]["rot_raw"]["bootstrap_4l"]["tuple_aware_pigeonhole"]["method"]
        == "approximate_tuple_aware_4L_bootstrap"
    )

    # --- B. Pythia mock (Pre-LN Biased-GELU) with zero, cond_mean, uncond_mean + 4L ---
    m_pythia = MockPythiaModel(d_model=16, d_mlp=32, n_layers=4, seed=23).eval()
    ad_pythia = MLPAdapter.from_model(m_pythia)
    res_pythia = exp4.evaluate_dense_checkpoint_v6_exp4(
        adapter=ad_pythia,
        cal_ids=cal_ids,
        eval_ids=eval_ids,
        eval_article_ids=art_ids,
        layers=[0, 2],
        model_key="pythia-mock",
        modes=["zero", "cond_mean", "uncond_mean"],
        q=0.75,
        k_rotations=3,
        batch_size=5,
        n_boot=200,
        seed=42,
        device=torch.device("cpu"),
        run_final_extras=True,
        run_191_vs_192_audit=False,
        run_4l_bridge=True,
    )
    assert res_pythia["checkpoint_summary"]["all_suffix_parity_passed"] is True
    assert res_pythia["checkpoint_summary"]["max_identity_kl"] < 1e-7
    for lyr_str in ("0", "2"):
        ld = res_pythia["layers"][lyr_str]
        assert ld["postnorm_is_identity"] is True
        assert ld["nat_dc_bias_3term_identity"]["rel_residual"] < 1e-9
        # Arm 6 on Pythia is rot_FS_WriteEM_PerTok & alpha_post == alpha_write asserted!
        r0 = ld["modes"]["zero"]["rotations"][0]["arms"]
        assert r0["rot_FS_WriteEM"]["alpha_post_equals_alpha_write_verified"] is True
        assert "rot_FS_WriteEM_PerTok" in r0
        assert r0["rot_FS_WriteEM_PerTok"]["pertok_meta"]["rel_err_total"] < 1e-6
        # Pythia write-matched dose curves (Codex P0-5): exact achieved E_write & E_post equality < 1e-6!
        for mode in ("zero", "cond_mean"):
            dc_p = ld["dose_curves"][mode]
            assert dc_p["primary_rotated_key"] == "rot_write_matched_dose"
            assert dc_p["matching_mode"] == "pre_norm_write_energy_matched"
            assert dc_p["valid_match"] is True
            assert math.isclose(
                dc_p["rot_write_matched_dose"]["1.00"]["per_rotation"][0]["kl_mean"],
                ld["modes"][mode]["rotations"][0]["arms"]["rot_FS_WriteEM"]["kl_mean"],
                rel_tol=1e-12,
                abs_tol=1e-15,
            )
            for a_key in ("0.25", "0.50", "1.00"):
                nat_dp = dc_p["native"][a_key]
                assert 0.0 <= nat_dp["pos0_write_energy_share"] <= 1.0
                for ent in dc_p["rot_write_matched_dose"][a_key]["per_rotation"]:
                    assert ent["valid_match"] is True
                    assert ent["match_status"] == "matched"
                    assert ent["rel_err"] < 1e-6
                    assert math.isclose(ent["E_write"], nat_dp["E_write"], rel_tol=1e-6, abs_tol=1e-12)
                    assert math.isclose(ent["E_post"], nat_dp["E_post"], rel_tol=1e-6, abs_tol=1e-12)
                    assert 0.0 <= ent["pos0_write_energy_share"] <= 1.0
                    assert 0.0 <= ent["pos0_post_energy_share"] <= 1.0
                raw_errs_p = [
                    abs(e["E_write"] - nat_dp["E_write"]) / max(nat_dp["E_write"], 1e-30)
                    for e in dc_p["rot_raw_alpha"][a_key]["per_rotation"]
                ]
                assert max(raw_errs_p) > 1e-4, "Expected non-trivial energy gap on unmatched Pythia rot_raw_alpha!"
        # Pythia sensitivity contrast uses pertok_to_zero_write & perm_mu
        sc_p = ld["sensitivity_contrasts"]
        assert "nat_cond_pertok_to_zero_write" in sc_p
        assert "nat_cond_scaled_to_zero_postnorm" not in sc_p
        assert "nat_zero_plus_perm_mu_write_matched" in sc_p
        assert "uncond_mean" in ld["modes"]
    assert res_pythia["checkpoint_summary"]["dose_curves_validity"]["valid_match"] is True
    # 4L Pythia bridge logs live downstream write norms across all hooked layers
    b4_p = res_pythia["bridge_4l"]
    assert b4_p is not None
    assert "uncond_mean" in b4_p["modes"]
    assert set(b4_p["modes"]["zero"]["native"]["live_by_layer"].keys()) == {"0", "2"}

    # Verify batch-size invariance (batch_size=5 vs batch_size=10) on BOTH 1L and 4L!
    res_olmo_bs10 = exp4.evaluate_dense_checkpoint_v6_exp4(
        adapter=ad_olmo,
        cal_ids=cal_ids,
        eval_ids=eval_ids,
        eval_article_ids=art_ids,
        layers=[0, 2],
        model_key="olmo3-mock",
        modes=["zero", "cond_mean"],
        q=0.75,
        k_rotations=2,
        batch_size=10,
        n_boot=200,
        seed=42,
        device=torch.device("cpu"),
        run_final_extras=False,
        run_191_vs_192_audit=False,
        run_4l_bridge=True,
    )
    assert math.isclose(
        res_olmo["layers"]["0"]["modes"]["zero"]["native"]["kl_mean"],
        res_olmo_bs10["layers"]["0"]["modes"]["zero"]["native"]["kl_mean"],
        rel_tol=1e-6,
        abs_tol=1e-7,
    )
    assert math.isclose(
        res_olmo["bridge_4l"]["modes"]["cond_mean"]["arms"]["rot_FS_PostNormEM"]["per_rotation"][0]["kl_mean"],
        res_olmo_bs10["bridge_4l"]["modes"]["cond_mean"]["arms"]["rot_FS_PostNormEM"]["per_rotation"][0]["kl_mean"],
        rel_tol=1e-6,
        abs_tol=1e-7,
    )


def test_5fold_article_xfit_zero_leakage() -> None:
    # 31 unique articles with unequal block counts summing to 64 (matching real WikiText!)
    rng = np.random.default_rng(17)
    art_ids: List[int] = []
    for a in range(31):
        art_ids.extend([a] * (3 if a < 2 else 2))
    assert len(art_ids) == 64
    rng.shuffle(art_ids)

    folds = exp4.build_5fold_article_xfit_folds(art_ids, n_folds=5, seed=42)
    assert len(folds) == 5
    all_val_blocks: List[int] = []
    all_val_arts: List[int] = []
    for f in folds:
        va = set(f["val_articles"])
        ta = set(f["train_articles"])
        assert va.isdisjoint(ta)
        assert len(va) + len(ta) == 31
        for bi in f["val_blocks"]:
            assert art_ids[bi] in va
        for bi in f["train_blocks"]:
            assert art_ids[bi] in ta
        all_val_blocks.extend(f["val_blocks"])
        all_val_arts.extend(f["val_articles"])
    assert sorted(all_val_blocks) == list(range(64))
    assert sorted(all_val_arts) == list(range(31))


# ---------------------------------------------------------------------------
# Test 3: Two-Way Crossed ANOVA Recovery + Layer-Aware vs Tuple-Aware Bootstrap
# ---------------------------------------------------------------------------

def test_two_way_crossed_anova_variance_recovery_on_g31_k5() -> None:
    """Verify unbiased variance component recovery on Monte Carlo (G=31, K=5) synthetic tables."""
    rng = np.random.default_rng(2026)
    G, K = 31, 5
    true_mu = 2.0
    true_s2_art = 0.04
    true_s2_rot = 0.09
    true_s2_int = 0.02

    n_mc = 400
    est_art, est_rot, est_int, covered = [], [], [], []
    for _ in range(n_mc):
        a = rng.normal(0.0, math.sqrt(true_s2_art), size=(G, 1))
        r = rng.normal(0.0, math.sqrt(true_s2_rot), size=(1, K))
        e = rng.normal(0.0, math.sqrt(true_s2_int), size=(G, K))
        Z = true_mu + a + r + e
        res = exp4.two_way_crossed_anova_from_table(Z)
        est_art.append(res["sigma2_art"])
        est_rot.append(res["sigma2_rot"])
        est_int.append(res["sigma2_int"])
        assert math.isclose(res["f_art"] + res["f_rot"] + res["f_int"], 1.0, abs_tol=1e-12)
        assert res["uncertainty_label"] == "approximate"
        lo, hi = res["ci95_satt"]
        covered.append(lo <= true_mu <= hi)

    assert abs(float(np.mean(est_art)) - true_s2_art) < 0.008
    assert abs(float(np.mean(est_rot)) - true_s2_rot) < 0.020
    assert abs(float(np.mean(est_int)) - true_s2_int) < 0.004
    # Satterthwaite 95% t-CI empirical coverage should sit comfortably near 0.95
    assert 0.90 <= float(np.mean(covered)) <= 0.99


def test_layer_aware_mol_vs_tuple_aware_4l_bootstrap_distinction() -> None:
    """Prove layer-aware MoL resamples rotations independently per layer while tuple-aware 4L does not."""
    L, K, G = 4, 5, 31
    # Build 64 blocks across 31 articles
    art_ids = [a for a in range(G) for _ in range(3 if a < 2 else 2)]
    N = len(art_ids)
    nat_l_n = np.ones((L, N), dtype=np.float64)

    # Plant a strong deterministic rotation shift identical across indices k=0..4 on all 4 layers:
    # r_{l, k} = 1.0 + 0.4 * (k - 2) -> sd_k = 0.4 * sqrt(2.5) = 0.6324555, se_1L = 0.28284
    rot_offsets = np.array([1.0 + 0.4 * (k - 2) for k in range(K)], dtype=np.float64)
    rot_l_k_n = np.broadcast_to(rot_offsets[None, :, None], (L, K, N)).copy()

    # 1. Layer-aware MoL bootstrap (independent across L=4 layers) -> SE shrinks by 1/sqrt(4) = 0.5x!
    boot_mol = exp4.bootstrap_layer_aware_mol(rot_l_k_n, nat_l_n, art_ids, n_boot=4000, seed=42)
    anova_mol = exp4.two_way_crossed_anova_mol(rot_l_k_n, nat_l_n, art_ids)

    # 2. Tuple-aware 4L bootstrap on the layer-averaged simultaneous 4L tensor (preserves tuple k!)
    rot_4l_k_n = np.mean(rot_l_k_n, axis=0)  # [K, N]
    nat_4l_n = np.mean(nat_l_n, axis=0)  # [N]
    boot_4l = exp4.bootstrap_tuple_aware_4l(rot_4l_k_n, nat_4l_n, art_ids, n_boot=4000, seed=42)

    se_mol = boot_mol["layer_aware_pigeonhole"]["MoL"]["se"]
    se_4l = boot_4l["tuple_aware_pigeonhole"]["se"]
    # Exact ratio se_4l / se_mol should be ~sqrt(L) = 2.0!
    ratio_se = se_4l / max(se_mol, 1e-12)
    assert 1.75 <= ratio_se <= 2.25, f"Expected tuple-aware 4L SE ~ 2x layer-aware MoL SE, got {ratio_se:.3f}"

    # Verify independent-layer MoL rotation SE formula sqrt(sum s_l^2 / K) / L
    expected_se_mol_indep = float(np.std(rot_offsets, ddof=1) / math.sqrt(K * L))
    assert math.isclose(anova_mol["MoL"]["se_rot_mol_indep"], expected_se_mol_indep, rel_tol=1e-12)
    # Article-conditional SE should be ~0 here since all blocks have constant ratio across articles
    assert boot_mol["article_conditional"]["MoL"]["se"] < 1e-10
    assert boot_4l["article_conditional"]["se"] < 1e-10

    # Verify trajectory curve bootstrap reports both fixed-peak & reselected-peak with approximate label
    rng = np.random.default_rng(7)
    ck_rot = {
        "step0": 1.0 + 0.05 * rng.normal(size=(L, K, N)),
        "step500": 2.2 + 0.05 * rng.normal(size=(L, K, N)),
        "step1000": 1.5 + 0.05 * rng.normal(size=(L, K, N)),
    }
    ck_nat = {ck: np.ones((L, N), dtype=np.float64) for ck in ck_rot}
    traj = exp4.bootstrap_trajectory_curves(
        ["step0", "step500", "step1000"], art_ids, ck_rot, ck_nat, n_boot=500, seed=42
    )
    mol_pig = traj["layer_aware_pigeonhole"]["MoL"]
    assert mol_pig["uncertainty_label"] == "approximate"
    assert mol_pig["observed_peak_ckpt"] == "step500"
    assert mol_pig["peak_ckpt_boot_freq"]["step500"] > 0.95
    assert "fixed_observed_peak_over_step0" in mol_pig
    assert "reselected_peak_over_step0" in mol_pig


# ---------------------------------------------------------------------------
# Test 4: OLMoE Summed-Routed-Expert Write Matching + Cross-Expert Interference
#         + IE_haar, IE_fwht, LW_fwht Identity Controls (< 1e-7) + 1L & 4L
# ---------------------------------------------------------------------------

def test_olmoe_summed_routed_write_cross_expert_and_3scopes_1l_4l() -> None:
    cal_ids, eval_ids, art_ids = _make_synthetic_data(n_cal=8, n_eval=8, seq_len=8, seed=99)
    model = MockOlmoeModel(vocab=48, d_model=16, d_exp=16, num_experts=4, top_k=2, n_layers=4, seed=37).eval()
    adapter = OlmoeAdapter.from_model(model)

    # First directly test cross-expert interference: construct correlated W_down across experts so
    # summed routed write ||sum_{e in TopK} W_down,e da_e||_F^2 != sum_{e in TopK} ||W_down,e da_e||_F^2!
    w_cache = [adapter.get_expert_weights_fp32(0, e, fold_pre_ln=False) for e in range(4)]
    torch.manual_seed(5)
    n_tok = 8 * 7
    da_active = torch.randn(n_tok, 2, 16)
    tk_idx = torch.tensor([[0, 1]] * n_tok, dtype=torch.long)
    wr_test = exp4._moe_summed_write_from_ie_delta(adapter, da_active, tk_idx, w_cache, n_eval=8, scored_len=7)
    # Verify cross-expert interference term is strictly non-zero and captured in E_write!
    assert abs(wr_test["E_write"] - wr_test["S_write_expert_sep"]) > 1e-3
    assert abs(wr_test["chi_cross_expert"] - 1.0) > 1e-3

    # Verify 3-stage randomized FWHT round-trip orthogonality on d_exp=16 and d_total=64
    for d_fw in (16, 64):
        fw = exp4.RandomizedFWHT3Stage(d_fw, seed=1234, device="cpu")
        assert fw.check_roundtrip_ortho(n_probes=8) < 1e-5

    # Run full OLMoE Bridge B1 evaluator (1L & 4L across IE_haar, IE_fwht, LW_fwht)
    res = exp4.evaluate_olmoe_bridge_v6_exp4(
        adapter=adapter,
        cal_ids=cal_ids,
        eval_ids=eval_ids,
        eval_article_ids=art_ids,
        layers=[0, 2],
        model_key="olmoe-mock",
        modes=["zero", "cond_mean"],
        q=0.75,
        k_haar=2,
        k_fwht=2,
        batch_size=4,
        n_boot=200,
        seed=42,
        device=torch.device("cpu"),
    )

    # Gate-0 MoE parity < 1e-4 & suffix parity passed
    assert res["gate0_moe_parity"]["max_rel_err"] < 1e-4
    assert all(rep["passed"] for rep in res["suffix_parity_by_layer"].values())
    assert res["scored_len"] == 7

    # Check all 3 scopes on BOTH 1L and 4L + peak GPU VRAM logging on LW_fwht
    assert set(res["scopes_1l"].keys()) == {"IE_haar", "IE_fwht", "LW_fwht"}
    assert set(res["scopes_4l"].keys()) == {"IE_haar", "IE_fwht", "LW_fwht"}
    assert "lw_fwht_peak_gpu_vram" in res
    assert "peak_memory_allocated_bytes" in res["lw_fwht_peak_gpu_vram"]
    assert "gpu_vram_peak" in res["scopes_1l"]["LW_fwht"]
    assert "gpu_vram_peak" in res["scopes_4l"]["LW_fwht"]

    # Explicit non-Haar labeling on FWHT scopes!
    assert res["scopes_1l"]["IE_haar"]["is_haar"] is True
    assert res["scopes_1l"]["IE_fwht"]["is_haar"] is False
    assert res["scopes_1l"]["LW_fwht"]["is_haar"] is False
    assert "not_haar" in res["scopes_1l"]["LW_fwht"]["transform_ensemble"]
    assert "not_haar" in res["scopes_1l"]["IE_fwht"]["transform_ensemble"]

    for scope in ("IE_haar", "IE_fwht", "LW_fwht"):
        sc1 = res["scopes_1l"][scope]
        for lyr_str in ("0", "2"):
            ld = sc1["layers"][lyr_str]
            # Identity control < 1e-7 KL for every scope & rotation!
            assert len(ld["identity_controls"]) == 2
            for ic in ld["identity_controls"]:
                assert ic["gate_pass"] is True
                assert ic["kl_identity_control"] < 1e-7
            for mode in ("zero", "cond_mean"):
                nat = ld["modes"][mode]["native"]
                r0 = ld["modes"][mode]["rotations"][0]["arms"]
                assert r0["rot_FS_ActEM"]["E_act_rel_err"] < 1e-6
                assert 0.0 <= r0["rot_FS_ActEM"]["pos0_act_energy_share"] <= 1.0
                assert 0.0 <= r0["rot_FS_ActEM"]["pos0_write_energy_share"] <= 1.0
                # Exact summed routed expert write match (< 1e-6) — NOT separate expert energy!
                assert r0["rot_FS_WriteEM"]["E_write_rel_err"] < 1e-6
                assert 0.0 <= r0["rot_FS_WriteEM"]["pos0_act_energy_share"] <= 1.0
                assert 0.0 <= r0["rot_FS_WriteEM"]["pos0_write_energy_share"] <= 1.0
                assert r0["rot_FS_WriteEM"]["matched_quantity"] == "summed_routed_expert_write_with_cross_expert_terms"
                assert abs(nat["E_write"] - nat["S_write_expert_sep"]) > 1e-4

        # Simultaneous 4L checks
        sc4 = res["scopes_4l"][scope]
        for mode in ("zero", "cond_mean"):
            m4 = sc4["modes"][mode]
            assert "pct_loss_increase_nat" in m4["native"]
            assert set(m4["native"]["live_by_layer"].keys()) == {"0", "2"}
            assert (
                m4["arms"]["rot_FS_WriteEM"]["bootstrap_4l"]["tuple_aware_pigeonhole"]["method"]
                == "approximate_tuple_aware_4L_bootstrap"
            )
            lbl0 = m4["arms"]["rot_FS_WriteEM"]["per_rotation"][0]["live_by_layer"]["0"]
            assert 0.0 <= lbl0["pos0_write_energy_share"] <= 1.0


# ---------------------------------------------------------------------------
# Test 5: Trajectory Validity Propagation (Codex P0-6), Paired Checkpoint
#         Bootstrap (Codex P1-1), and Pure-Python Student-t PPF Fallback
# ---------------------------------------------------------------------------

def test_trajectory_validity_propagation_and_paired_checkpoint_bootstrap() -> None:
    L, K, G = 2, 5, 10
    art_ids = [a for a in range(G) for _ in range(2)]
    N = len(art_ids)
    layers = [4, 12]

    def _make_fake_shard(scale_by_rot: Sequence[float], valid_flags_l_k: List[List[bool]], dose_valid: bool = True, pertok_valid: bool = True) -> Dict:
        layers_d = {}
        ck_arms = {}
        for l_idx, lyr in enumerate(layers):
            rots = []
            for k_idx in range(K):
                s_k = float(scale_by_rot[k_idx])
                is_ok = bool(valid_flags_l_k[l_idx][k_idx])
                arms = {
                    "rot_FS_WriteEM": {
                        "kl_per_seq": [s_k] * N,
                        "valid_match": True,
                        "validity_status": "valid",
                    },
                    "rot_FS_PostNormEM": {
                        "kl_per_seq": [s_k] * N,
                        "valid_match": is_ok,
                        "validity_status": "valid" if is_ok else "no_bracket_in_search_does_not_count",
                        "solver": {"status": "matched" if is_ok else "no_bracket_in_search", "valid_match": is_ok},
                    },
                    "rot_FS_PostNormEM_PerTok": {
                        "kl_per_seq": [s_k] * N,
                        "valid_match": bool(pertok_valid),
                        "validity_status": "valid" if pertok_valid else "no_bracket_in_search_does_not_count",
                        "pertok_meta": {"valid_match": bool(pertok_valid), "n_no_bracket_tokens": 0 if pertok_valid else 3},
                    },
                }
                rots.append({"rot_k": k_idx, "arms": arms})
            all_post_ok = all(valid_flags_l_k[l_idx])
            layers_d[str(lyr)] = {
                "modes": {
                    "zero": {
                        "native": {"kl_per_seq": [1.0] * N},
                        "rotations": rots,
                        "arm_summaries": {
                            "rot_FS_WriteEM": {"valid_match": True, "validity_status": "valid"},
                            "rot_FS_PostNormEM": {
                                "valid_match": all_post_ok,
                                "validity_status": "valid" if all_post_ok else "no_bracket_in_search_does_not_count",
                            },
                            "rot_FS_PostNormEM_PerTok": {
                                "valid_match": bool(pertok_valid),
                                "validity_status": "valid" if pertok_valid else "no_bracket_in_search_does_not_count",
                            },
                        },
                    }
                },
                "dose_curves": {
                    "zero": {
                        "rot_write_matched_dose": {
                            "0.50": {
                                "per_rotation": [
                                    {
                                        "rot_k": 0,
                                        "valid_match": bool(dose_valid),
                                        "match_status": "matched" if dose_valid else "no_bracket_in_search",
                                        "validity_status": "valid" if dose_valid else "no_bracket_in_search_does_not_count",
                                    }
                                ]
                            }
                        }
                    }
                },
            }
        all_ck_post_ok = all(all(row) for row in valid_flags_l_k)
        ck_arms["rot_FS_WriteEM"] = {"valid_match": True, "validity_status": "valid"}
        ck_arms["rot_FS_PostNormEM"] = {
            "valid_match": all_ck_post_ok,
            "validity_status": "valid" if all_ck_post_ok else "no_bracket_in_search_does_not_count",
        }
        ck_arms["rot_FS_PostNormEM_PerTok"] = {
            "valid_match": bool(pertok_valid),
            "validity_status": "valid" if pertok_valid else "no_bracket_in_search_does_not_count",
        }
        return {"layers": layers_d, "checkpoint_summary": {"modes": {"zero": {"arms": ck_arms}}}}

    # Case 1: ALL PostNormEM fits invalid (reproducing Codex P0-6 exact failure mode)
    rot_vals_s0 = [2.0, 2.25, 2.5, 2.75, 3.0]
    rot_vals_s1 = [2.0 * v for v in rot_vals_s0]  # Exact 2.0x scaling with paired rotation k!
    sh_s0 = _make_fake_shard(rot_vals_s0, [[False] * K for _ in range(L)], dose_valid=True, pertok_valid=True)
    sh_s1 = _make_fake_shard(rot_vals_s1, [[False] * K for _ in range(L)], dose_valid=False, pertok_valid=False)

    traj = exp4._build_module_trajectory_bootstrap(
        checkpoints=["step0", "step500"],
        eval_article_ids=art_ids,
        ckpt_shards={"step0": sh_s0, "step500": sh_s1},
        layers=layers,
        modes=["zero"],
        n_boot=1000,
        seed=42,
    )

    # Valid arm stays valid
    tr_wr = traj["zero"]["rot_FS_WriteEM"]
    assert tr_wr["valid_match"] is True
    assert tr_wr["validity_status"] == "valid"
    assert tr_wr["rotation_pairing_across_checkpoints"] == "paired_by_k_within_layer"

    # Invalid PostNormEM arm MUST be flagged invalid at trajectory, curve, AND checkpoint levels
    # while retaining diagnostic point/CI without dropping failed rotations!
    tr_pn = traj["zero"]["rot_FS_PostNormEM"]
    assert tr_pn["valid_match"] is False
    assert tr_pn["all_valid_match"] is False
    assert tr_pn["validity_status"] == "no_bracket_in_search_does_not_count"
    assert tr_pn["n_invalid_cells"] >= 2 * L * K
    mol_pig = tr_pn["layer_aware_pigeonhole"]["MoL"]
    assert mol_pig["valid_match"] is False
    assert mol_pig["validity_status"] == "no_bracket_in_search_does_not_count"
    assert math.isclose(mol_pig["by_checkpoint"]["step0"]["point"], 2.5, abs_tol=1e-12)
    assert mol_pig["by_checkpoint"]["step0"]["valid_match"] is False
    assert mol_pig["by_checkpoint"]["step0"]["validity_status"] == "no_bracket_in_search_does_not_count"
    assert mol_pig["fixed_observed_peak_over_step0"]["valid_match"] is False
    assert mol_pig["fixed_observed_peak_over_step0"]["validity_status"] == "no_bracket_in_search_does_not_count"

    # Single-cell failure on PerTok also propagates!
    tr_pt = traj["zero"]["rot_FS_PostNormEM_PerTok"]
    assert tr_pt["valid_match"] is False
    assert tr_pt["validity_status"] == "no_bracket_in_search_does_not_count"
    assert tr_pt["by_checkpoint_validity"]["step0"]["valid_match"] is True
    assert tr_pt["by_checkpoint_validity"]["step500"]["valid_match"] is False

    # Module-level validity summary catches invalid matched dose curves AND PerTok!
    val_sum = exp4._build_module_validity_summary(
        checkpoints=["step0", "step500"],
        ckpt_shards={"step0": sh_s0, "step500": sh_s1},
        layers=layers,
        modes=["zero"],
    )
    assert val_sum["valid_match"] is False
    assert val_sum["validity_status"] == "no_bracket_in_search_does_not_count"
    assert val_sum["by_checkpoint"]["step500"]["matched_dose_curves"]["zero"]["valid_match"] is False
    assert val_sum["by_checkpoint"]["step500"]["matched_dose_curves"]["zero"]["validity_status"] == "no_bracket_in_search_does_not_count"

    # Paired cross-checkpoint rotation bootstrap verification (Codex P1-1):
    # Each checkpoint individually has substantial rotation variance (rot_vals_s0 in [2.0, 3.0]),
    # yet because rot_vals_s1[k] == 2.0 * rot_vals_s0[k] for every paired rotation k, the ratio
    # step500 / step0 MUST have exact point == 2.0 and SE ~ 0 (canceling paired rotation shift)!
    mol_wr = tr_wr["layer_aware_pigeonhole"]["MoL"]
    assert mol_wr["by_checkpoint"]["step0"]["se"] > 0.05
    assert mol_wr["by_checkpoint"]["step500"]["se"] > 0.10
    assert math.isclose(mol_wr["fixed_observed_peak_over_step0"]["point"], 2.0, abs_tol=1e-12)
    assert mol_wr["fixed_observed_peak_over_step0"]["se"] < 1e-10


def test_pure_python_student_t_ppf_accuracy() -> None:
    # Exact analytical checks (no scipy needed)
    assert math.isclose(exp4._student_t_ppf_pure(0.5, 5.0), 0.0, abs_tol=1e-15)
    assert math.isclose(exp4._student_t_ppf_pure(0.975, 1.0), math.tan(math.pi * 0.475), rel_tol=1e-12)
    assert math.isclose(exp4._student_t_ppf_pure(0.975, 2.0), 4.302652729749462, rel_tol=1e-12)
    assert math.isclose(exp4._student_t_ppf_pure(0.975, 10.0), 2.228138851986274, rel_tol=1e-12)
    assert math.isclose(exp4._student_t_ppf_pure(0.975, 1e7), 1.9599642217672046, rel_tol=1e-12)
    assert math.isclose(exp4._student_t_ppf_pure(0.025, 10.0), -exp4._student_t_ppf_pure(0.975, 10.0), rel_tol=1e-14)

    # When scipy is installed, verify pure-Python fallback matches scipy.stats.t.ppf to < 1e-11!
    if exp4._scipy_student_t is not None:
        for df in (1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 10.0, 30.0, 100.0, 1000.0, 1e6, 1e7):
            for p in (0.025, 0.5, 0.90, 0.95, 0.975, 0.995):
                ref = float(exp4._scipy_student_t.ppf(p, df=df))
                got = exp4._student_t_ppf_pure(p, df)
                assert abs(got - ref) <= 1e-11 * max(1.0, abs(ref)), f"Mismatch at p={p}, df={df}: {got} vs {ref}"


# ---------------------------------------------------------------------------
# Test 6: Transitive Fingerprints, Multi-GPU Non-Clobbering, --merge_only & CLI
# ---------------------------------------------------------------------------

def test_dependency_hashed_caching_and_cli_flags(tmp_path: Path) -> None:
    backend = {
        "torch_version": "2.16.0",
        "transformers_version": "5.27.1",
        "cuda_version": "12.8",
        "allow_tf32_matmul": False,
        "allow_tf32_cudnn": False,
        "allow_fp16_reduced_precision_reduction": False,
        "allow_bf16_reduced_precision_reduction": False,
        "float32_matmul_precision": "highest",
    }
    art_hash_1 = exp4.compute_article_ids_sha256([10, 10, 20, 20], cal_article_ids=[1, 1, 2, 2])
    art_hash_2 = exp4.compute_article_ids_sha256([10, 20, 10, 20], cal_article_ids=[1, 1, 2, 2])
    assert art_hash_1 != art_hash_2

    cfg1, fp1 = exp4._build_shard_fingerprint(
        module_name="olmo3",
        model_id="allenai/Olmo-3-1025-7B",
        ckpt="stage1-step0",
        resolved_commit_sha="deadbeef",
        layers=[4, 12, 20, 28],
        modes=["zero", "cond_mean"],
        q=0.922,
        k_rotations=5,
        k_fwht=3,
        n_cal=64,
        n_eval=64,
        seq_len=192,
        batch_size=64,
        n_boot=10000,
        seed=42,
        smoke=False,
        cal_ids_sha256="aaa",
        eval_ids_sha256="bbb",
        article_ids_sha256=art_hash_1,
        backend_flags=backend,
    )
    # Transitive scientific helpers MUST all be hashed!
    hashed_names = {k.split("::")[0] for k in fp1["file_hashes"].keys()}
    for req_file in (
        "v6_common.py",
        "mlp_adapter.py",
        "v6_exp4_e1_intervention_identification.py",
        "v5_2_e1_law1_hardened.py",
        "run_p2_arch_scale_moe.py",
    ):
        assert req_file in hashed_names, f"Missing transitive scientific helper {req_file} in fingerprint!"

    shard_path = tmp_path / f"olmo3_stage1-step0_{fp1['run_fingerprint']}.json"
    atomic_write_json(
        shard_path,
        {
            "run_fingerprint": fp1["run_fingerprint"],
            "run_fingerprint_full": fp1["run_fingerprint_full"],
            "shard_config": cfg1,
        },
    )
    loaded = load_verified_cache(shard_path, fp1["run_fingerprint"], fp1["run_fingerprint_full"])
    assert loaded is not None

    # Change article_ids_sha256 -> fingerprint MUST change!
    _, fp_art = exp4._build_shard_fingerprint(
        module_name="olmo3",
        model_id="allenai/Olmo-3-1025-7B",
        ckpt="stage1-step0",
        resolved_commit_sha="deadbeef",
        layers=[4, 12, 20, 28],
        modes=["zero", "cond_mean"],
        q=0.922,
        k_rotations=5,
        k_fwht=3,
        n_cal=64,
        n_eval=64,
        seq_len=192,
        batch_size=64,
        n_boot=10000,
        seed=42,
        smoke=False,
        cal_ids_sha256="aaa",
        eval_ids_sha256="bbb",
        article_ids_sha256=art_hash_2,
        backend_flags=backend,
    )
    assert fp_art["run_fingerprint"] != fp1["run_fingerprint"]

    # Change transformers_version -> fingerprint MUST change!
    backend_tf2 = {**backend, "transformers_version": "5.28.0"}
    _, fp_tf = exp4._build_shard_fingerprint(
        module_name="olmo3",
        model_id="allenai/Olmo-3-1025-7B",
        ckpt="stage1-step0",
        resolved_commit_sha="deadbeef",
        layers=[4, 12, 20, 28],
        modes=["zero", "cond_mean"],
        q=0.922,
        k_rotations=5,
        k_fwht=3,
        n_cal=64,
        n_eval=64,
        seq_len=192,
        batch_size=64,
        n_boot=10000,
        seed=42,
        smoke=False,
        cal_ids_sha256="aaa",
        eval_ids_sha256="bbb",
        article_ids_sha256=art_hash_1,
        backend_flags=backend_tf2,
    )
    assert fp_tf["run_fingerprint"] != fp1["run_fingerprint"]

    # Change config (e.g. k_rotations=3) -> fingerprint changes -> MUST reject stale cache loudly!
    _, fp2 = exp4._build_shard_fingerprint(
        module_name="olmo3",
        model_id="allenai/Olmo-3-1025-7B",
        ckpt="stage1-step0",
        resolved_commit_sha="deadbeef",
        layers=[4, 12, 20, 28],
        modes=["zero", "cond_mean"],
        q=0.922,
        k_rotations=3,
        k_fwht=3,
        n_cal=64,
        n_eval=64,
        seq_len=192,
        batch_size=64,
        n_boot=10000,
        seed=42,
        smoke=False,
        cal_ids_sha256="aaa",
        eval_ids_sha256="bbb",
        article_ids_sha256=art_hash_1,
        backend_flags=backend,
    )
    assert fp2["run_fingerprint"] != fp1["run_fingerprint"]
    with pytest.raises(ValueError, match="Stale/mismatched cache"):
        load_verified_cache(shard_path, fp2["run_fingerprint"], fp2["run_fingerprint_full"])
    assert load_verified_cache(shard_path, fp2["run_fingerprint"], force=True) is None

    # Non-clobbering subset output filenames + --merge_only verification
    assert exp4._suite_output_filename(["olmo3"]) == "v6_exp4_e1_subset_olmo3.json"
    assert (
        exp4._suite_output_filename(["pythia6.9b", "pythia160m_bridge", "olmoe_bridge"])
        == "v6_exp4_e1_subset_pythia6.9b_pythia160m_bridge_olmoe_bridge.json"
    )
    assert exp4._suite_output_filename(exp4.ALL_MODULES) == "v6_exp4_e1_intervention_identification.json"

    merge_dir = tmp_path / "merge_test"
    merge_dir.mkdir()
    # Missing module shard MUST raise FileNotFoundError!
    with pytest.raises(FileNotFoundError):
        exp4.merge_v6_exp4_module_outputs(merge_dir)

    for m in exp4.ALL_MODULES:
        atomic_write_json(
            merge_dir / f"v6_exp4_{m}.json",
            {
                "module": m,
                "model_key": exp4.V6_EXP4_SPECS[m]["model_key"],
                "by_checkpoint": {
                    "ckpt0": {
                        "shard_config": {
                            "schema_version": exp4.SCHEMA_VERSION,
                            "q": 0.922,
                            "seq_len": 192,
                            "seed": 42,
                            "smoke": False,
                        }
                    }
                },
            },
        )
    exp4.main(["--out_dir", str(merge_dir), "--merge_only"])
    unified_path = merge_dir / "v6_exp4_e1_intervention_identification.json"
    assert unified_path.exists()
    import json as _json
    unified_data = _json.loads(unified_path.read_text(encoding="utf-8"))
    assert unified_data["merged_only"] is True
    assert unified_data["complete_all_modules"] is True
    assert set(unified_data["modules"].keys()) == set(exp4.ALL_MODULES)

    # Verify all required CLI flags parse cleanly
    args = exp4.parse_args([
        "--out_dir", str(tmp_path),
        "--modules", "olmo3,pythia6.9b", "olmoe_bridge",
        "--olmo3_ckpts", "stage1-step0", "stage1-step1413814",
        "--pythia69b_ckpts", "step0", "step143000",
        "--k_rotations", "5",
        "--n_cal", "64",
        "--n_eval", "64",
        "--seq_len", "192",
        "--batch_size", "64",
        "--n_boot", "10000",
        "--smoke",
        "--no-evict_cache",
        "--force",
        "--merge_only",
    ])
    assert exp4._expand_modules_arg(args.modules) == ["olmo3", "pythia6.9b", "olmoe_bridge"]
    assert args.olmo3_ckpts == ["stage1-step0", "stage1-step1413814"]
    assert args.pythia69b_ckpts == ["step0", "step143000"]
    assert args.k_rotations == 5
    assert args.n_cal == 64
    assert args.n_eval == 64
    assert args.seq_len == 192
    assert args.batch_size == 64
    assert args.n_boot == 10000
    assert args.smoke is True
    assert args.evict_cache is False
    assert args.force is True
    assert args.merge_only is True
    assert exp4._expand_modules_arg(["all"]) == list(exp4.ALL_MODULES)
