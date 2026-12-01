"""Mandatory Pre-GPU Gate-2 CPU Test Suite for U1 (`studies/attribution_leakage/`).

Covers all five locked Gate-2 verification tests:
  1. `test_theorem1_star_bessel_mc`: Exact Bessel-K0 formula at d=4096, D=32768,
     k=(16, 64, 256) (`0.1544, 0.2690, 0.4379` within 1e-3) + finite-D Monte Carlo
     (d=64, D/d in (4, 16, 32)) + zero bias for `blind`, `unsup_jlens`, and `odd_component`.
  2. `test_relp_conservation_and_half_rule`: Bit-exact forward (< 1e-6), exact Euler
     degree-1 conservation (< 1e-5), half-rule ablation, and exception-safe hook teardown
     on SwiGLU, Gemma-2 GeGLU (+ post_ffn_ln + softcap), and `fused_3d` MoE synthetic models.
  3. `test_ig10_completeness`: Gauss-Legendre completeness (< 1e-4), basis-vs-residual
     identity (< 1e-6), and midpoint O(M^-2) convergence.
  4. `test_rademacher_odd_even_c8_cure`: Toy nonlinear Transformer with dominant
     `z_corrupt >> z_gold` proving `even_lp0 > 0` under blind noise while `odd_z_tilde_gold`
     stays centered at 0 (`|mean| < 3*SE`) vs strictly positive under `atp_signed` and
     `relp_1bwd_ah`.
  5. `test_end_to_end_dryrun_and_gate4_parity`: End-to-end `run_u1.py --stage both
     --dryrun-synthetic --device cpu --dtype float32 --n-eval 8 --k-grid 4,8` + strict
     Gate-4 `audit_u1_parity.py` (`passed=True, n_errors=0`) + `report_u1.py` + `--resume`.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from studies.keygraft.dryrun import (
    SyntheticCausalLM,
    SyntheticCausalSelfAttention,
    SyntheticRMSNorm,
)
from studies.keygraft.lib.hooks import make_q2pi_transform
from studies.keygraft.lib.models import inspect_model
from studies.keygraft.lib.stats import sha256_seed
from studies.wave3_frontier.run_plato_basis_v2 import (
    PrecomputedPromptGrade,
    SyntheticGemma2CausalLM,
    _PlatoV2SyntheticTokenizer,
)

from studies.attribution_leakage import audit_u1_parity, report_u1, run_u1
from studies.attribution_leakage.attribution_selectors import (
    SelectorSignals,
    compute_selector_arms,
)
from studies.attribution_leakage.basis_algebra import (
    U1BasisContext,
    materialize_orthogonal_matrix,
    solve_min_norm_dict_coords,
)
from studies.attribution_leakage.relp_autograd import (
    relp_context,
    verify_relp_euler_conservation,
)
from studies.attribution_leakage.schema import (
    bessel_alpha_k,
    compute_empirical_frame_metrics,
    paired_odd_even,
    predict_theorem1_star_cosine,
)
from studies.attribution_leakage.suffix_engine import U1SuffixEvaluator


# ===========================================================================
# Helper: Synthetic `fused_3d` MoE CausalLM (Qwen3-MoE Parameter Layout)
# ===========================================================================


class _SyntheticFused3DMoEExperts(nn.Module):
    """Exact Qwen3-MoE `fused_3d` 3D parameter layout (`gate_up_proj`, `down_proj`, `act_fn`)."""

    def __init__(self, num_experts: int, hidden_size: int, expert_dim: int) -> None:
        super().__init__()
        self.num_experts = int(num_experts)
        self.hidden_size = int(hidden_size)
        self.expert_dim = int(expert_dim)
        self.gate_up_proj = nn.Parameter(torch.empty(num_experts, 2 * expert_dim, hidden_size))
        self.down_proj = nn.Parameter(torch.empty(num_experts, hidden_size, expert_dim))
        self.act_fn = nn.SiLU()

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        out = torch.zeros_like(hidden_states)
        for e in range(self.num_experts):
            mask = top_k_index == e
            if not bool(mask.any().item()):
                continue
            tok_idx, k_pos = torch.where(mask)
            x_e = hidden_states[tok_idx]
            gate, up = F.linear(x_e, self.gate_up_proj[e]).chunk(2, dim=-1)
            h_mid = self.act_fn(gate) * up
            y_e = F.linear(h_mid, self.down_proj[e]) * top_k_weights[tok_idx, k_pos].unsqueeze(-1)
            out.index_add_(0, tok_idx, y_e.to(out.dtype))
        return out


class _SyntheticFused3DMoEBlock(nn.Module):
    def __init__(self, hidden_size: int, num_experts: int = 4, top_k: int = 2, expert_dim: int = 24) -> None:
        super().__init__()
        self.top_k = int(top_k)
        self.gate = nn.Linear(hidden_size, num_experts, bias=False)
        self.experts = _SyntheticFused3DMoEExperts(num_experts, hidden_size, expert_dim)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        b, t, d = hidden_states.shape
        flat = hidden_states.reshape(-1, d)
        probs = F.softmax(self.gate(flat).float(), dim=-1)
        topk_w, topk_idx = torch.topk(probs, k=self.top_k, dim=-1)
        topk_w = (topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-12)).to(hidden_states.dtype)
        return self.experts(flat, topk_idx, topk_w).reshape(b, t, d)


class _SyntheticFused3DMoEDecoderLayer(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int = 4, num_experts: int = 4, top_k: int = 2, expert_dim: int = 24) -> None:
        super().__init__()
        self.input_layernorm = SyntheticRMSNorm(hidden_size)
        self.self_attn = SyntheticCausalSelfAttention(hidden_size, num_heads=num_heads)
        self.post_attention_layernorm = SyntheticRMSNorm(hidden_size)
        self.mlp = _SyntheticFused3DMoEBlock(hidden_size, num_experts=num_experts, top_k=top_k, expert_dim=expert_dim)

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor | None = None, **kwargs: Any) -> torch.Tensor:
        h = hidden_states + self.self_attn(self.input_layernorm(hidden_states), attention_mask=attention_mask)
        h = h + self.mlp(self.post_attention_layernorm(h))
        return h


class SyntheticFused3DMoECausalLM(nn.Module):
    """Minimal `fused_3d` MoE CausalLM recognized by `inspect_model` and `relp_context`."""

    def __init__(
        self,
        vocab_size: int = 64,
        hidden_size: int = 32,
        num_layers: int = 3,
        num_heads: int = 4,
        num_experts: int = 4,
        top_k: int = 2,
        expert_dim: int = 24,
        seed: int = 123,
    ) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_hidden_layers=num_layers,
            num_attention_heads=num_heads,
            num_experts_per_tok=top_k,
            rms_norm_eps=1e-6,
            model_type="qwen3_moe",
        )
        backbone = nn.Module()
        backbone.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        backbone.layers = nn.ModuleList(
            [
                _SyntheticFused3DMoEDecoderLayer(
                    hidden_size, num_heads=num_heads, num_experts=num_experts, top_k=top_k, expert_dim=expert_dim
                )
                for _ in range(num_layers)
            ]
        )
        backbone.norm = SyntheticRMSNorm(hidden_size)
        self.model = backbone
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

        gen = torch.Generator(device="cpu").manual_seed(sha256_seed("u1_syn_fused3d_moe", seed))
        with torch.no_grad():
            for name, p in self.named_parameters():
                if "layernorm" in name or name.endswith(".norm.weight"):
                    p.fill_(1.0)
                else:
                    p.copy_(torch.randn(p.shape, generator=gen, dtype=torch.float32) * (0.5 / math.sqrt(p.shape[-1])))
        self.eval()

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, **kwargs: Any) -> Any:
        h = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            h = layer(h, attention_mask=attention_mask)
        logits = self.lm_head(self.model.norm(h))
        return SimpleNamespace(logits=logits)


# ===========================================================================
# Test 1: Exact Theorem 1* Bessel-K0 Law + Finite-D Monte Carlo + Zero-Bias Nulls
# ===========================================================================


def test_theorem1_star_bessel_mc() -> None:
    # 1. Exact analytical checkpoints for d=4096, D=32768, k=(16, 64, 256)
    expected = {16: 0.1544, 64: 0.2690, 256: 0.4379}
    for k_val, target_cos in expected.items():
        res = predict_theorem1_star_cosine(d=4096, D_eff=32768.0, k=k_val, cos_sg_grad=1.0)
        assert abs(res["pred_cos"] - target_cos) < 1e-3, (
            f"Bessel-K0 mismatch at k={k_val}: got {res['pred_cos']:.6f}, expected {target_cos:.4f}"
        )

    # Orthonormal boundary (D_eff = d): sat_coeff == 0, pred_cos == alpha_k(d)
    orth_pred = predict_theorem1_star_cosine(d=64, D_eff=64.0, k=8, cos_sg_grad=1.0)
    assert orth_pred["sat_coeff"] == 0.0
    assert abs(orth_pred["pred_cos"] - bessel_alpha_k(64.0, 8)["alpha_k"]) < 1e-12

    # 2. Finite-D Monte Carlo verification at d=64, D/d in (4, 16, 32)
    d = 64
    n_mc = 400
    gen = torch.Generator(device="cpu").manual_seed(202601)

    for ratio in (4, 16, 32):
        D = d * ratio
        W_raw = torch.randn((d, D), generator=gen, dtype=torch.float32)
        W_unit = F.normalize(W_raw, dim=0, eps=1e-12)
        g = F.normalize(torch.randn((n_mc, d), generator=gen, dtype=torch.float32), dim=-1, eps=1e-12)
        eps = torch.randn((n_mc, D), generator=gen, dtype=torch.float32)

        fm = compute_empirical_frame_metrics(W_unit, g, g)
        u = g @ W_unit  # [n_mc, D]
        signed_scores = u * eps

        for k_val in (8, 32):
            pred = predict_theorem1_star_cosine(
                d=d,
                D_eff=float(D),
                k=k_val,
                cos_sg_grad=fm["cos_sg_grad"],
                lam_eff=fm["lam_eff"],
            )["pred_cos"]

            _, idx = torch.topk(signed_scores, k=k_val, dim=-1, largest=True)
            sel_vals = eps.gather(-1, idx)
            c_sparse = torch.zeros_like(eps)
            c_sparse.scatter_(-1, idx, sel_vals)
            dx = c_sparse @ W_unit.transpose(0, 1)  # [n_mc, d]
            cos_emp = float(F.cosine_similarity(dx, g, dim=-1).mean().item())
            assert abs(cos_emp - pred) < 0.03, (
                f"Finite-D MC mismatch at D/d={ratio}, k={k_val}: emp={cos_emp:.4f}, pred={pred:.4f}"
            )
            assert cos_emp > 0.10

    # 3. Zero-bias check for `blind`, `unsup_jlens`, and paired Rademacher `odd` component
    D_null = 512
    W_unit = F.normalize(torch.randn((d, D_null), generator=gen, dtype=torch.float32), dim=0, eps=1e-12)
    g_eval = F.normalize(torch.randn((n_mc, d), generator=gen, dtype=torch.float32), dim=-1, eps=1e-12)
    jac_topm = torch.randn((n_mc, 8, d), generator=gen, dtype=torch.float32)
    jac_topm = jac_topm - jac_topm.mean(dim=1, keepdim=True)
    dc_dummy = torch.randn((n_mc, D_null), generator=gen, dtype=torch.float32)
    q_res_tr = make_q2pi_transform(layer_idx=1, d_act=d, seed=7, tag="t1_qres", device="cpu")
    q_res_mat = materialize_orthogonal_matrix(q_res_tr, device="cpu")
    q2pi_tr = make_q2pi_transform(layer_idx=1, d_act=D_null, seed=7, tag="t1_q2pi", device="cpu")

    bctx = U1BasisContext(
        name="mc_null_dict",
        W_unit=W_unit,
        delta_c=dc_dummy,
        delta_c_qresid=dc_dummy,
        Q_2pi_transform=q2pi_tr,
        Q_resid_mat=q_res_mat,
        compute_device="cpu",
    )
    sigs = SelectorSignals(grad_atp=g_eval, jac_topm=jac_topm)
    noise_dc = torch.randn((n_mc, D_null), generator=gen, dtype=torch.float32)

    for sel_name in ("blind", "unsup_jlens"):
        arms = compute_selector_arms(
            bctx,
            sigs,
            sel_name,
            k=16,
            include_nulls=False,
            include_pure_noise=True,
            pure_noise_delta_c=noise_dc,
        )
        dx_noise = arms["pure_noise_norm_matched"][0]
        cos_arr = F.cosine_similarity(dx_noise, g_eval, dim=-1).numpy()
        mean_c = float(np.mean(cos_arr))
        se_c = float(np.std(cos_arr, ddof=1) / math.sqrt(len(cos_arr)))
        assert abs(mean_c) < 3.5 * se_c and abs(mean_c) < 0.03, (
            f"Selector {sel_name} showed nonzero bias on pure noise: mean={mean_c:.4f}, se={se_c:.4f}"
        )

        # Quadratic-biased scalar f(h) = <g, h> + 0.5 * ||h||^2: even > 0, odd centered at 0!
        h0 = torch.zeros_like(dx_noise)
        f_0 = (g_eval * h0).sum(dim=-1) + 0.5 * h0.pow(2).sum(dim=-1)
        f_p = (g_eval * (h0 + dx_noise)).sum(dim=-1) + 0.5 * (h0 + dx_noise).pow(2).sum(dim=-1)
        f_m = (g_eval * (h0 - dx_noise)).sum(dim=-1) + 0.5 * (h0 - dx_noise).pow(2).sum(dim=-1)
        oe = paired_odd_even(f_p.numpy(), f_m.numpy(), f_0.numpy())
        odd_mean = float(np.mean(oe["odd"]))
        odd_se = float(np.std(oe["odd"], ddof=1) / math.sqrt(n_mc))
        even_mean = float(np.mean(oe["even"]))
        assert abs(odd_mean) < 3.5 * odd_se, f"Odd component biased for {sel_name}: {odd_mean} +/- {odd_se}"
        assert even_mean > 0.1, f"Expected strictly positive even curvature term, got {even_mean}"


# ===========================================================================
# Test 2: RelP Bit-Exact Forward, Euler Conservation, Half-Rule, & Hook Teardown
# ===========================================================================


def _count_all_forward_hooks(model: nn.Module) -> int:
    total = 0
    for m in model.modules():
        total += len(getattr(m, "_forward_hooks", {}))
        total += len(getattr(m, "_forward_pre_hooks", {}))
    return total


def test_relp_conservation_and_half_rule() -> None:
    input_ids = torch.tensor([[1, 7, 13, 21, 5, 9]], dtype=torch.long)

    models: list[tuple[str, nn.Module]] = [
        (
            "swiglu_dense",
            SyntheticCausalLM(
                vocab_size=64, hidden_size=32, intermediate_size=64, num_layers=3, num_heads=4, is_moe=False, seed_tag="relp_swi"
            ),
        ),
        (
            "gemma2_geglu_postnorm_softcap",
            SyntheticGemma2CausalLM(
                vocab_size=64,
                hidden_size=32,
                intermediate_size=64,
                num_layers=3,
                num_heads=4,
                final_logit_softcapping=30.0,
                seed_tag="relp_g2",
            ),
        ),
        (
            "fused_3d_moe",
            SyntheticFused3DMoECausalLM(
                vocab_size=64, hidden_size=32, num_layers=3, num_heads=4, num_experts=4, top_k=2, expert_dim=24, seed=42
            ),
        ),
    ]

    # Sanity-check fused_3d MoE is detected as fused_3d by inspect_model
    moe_adapter = inspect_model(models[2][1], warn_on_post_norm=False)
    assert moe_adapter.is_moe and all(spec.experts_format == "fused_3d" for spec in moe_adapter.layers)

    for label, model in models:
        model.eval()
        # 1. Exact forward parity (< 1e-6) and Euler degree-1 conservation (< 1e-5)
        res = verify_relp_euler_conservation(model, input_ids, target_token_id=5, readout_pos=-1, tol=1e-5)
        assert res["fwd_max_diff"] < 1e-6, f"{label}: forward diff {res['fwd_max_diff']:.3e} >= 1e-6"
        assert res["rel_err"] < 1e-5, f"{label}: Euler rel_err {res['rel_err']:.3e} >= 1e-5"
        assert res["passed"] is True, f"{label}: verify_relp_euler_conservation failed: {res}"

        # 2. Verify half_rule=False genuinely breaks Euler degree-1 conservation on SwiGLU/GeGLU/MoE
        adapter = inspect_model(model, warn_on_post_norm=False)
        leaf_box: list[torch.Tensor | None] = [None]

        def _cap_leaf(mod: nn.Module, inp: tuple[Any, ...], out: torch.Tensor) -> torch.Tensor:
            leaf = out.detach().clone().requires_grad_(True)
            leaf_box[0] = leaf
            return leaf

        h_emb = adapter.embed_tokens.register_forward_hook(_cap_leaf)
        try:
            with relp_context(model, attn_mode="freeze_qk", half_rule=False, norm_rule=True, act_rule=True):
                with torch.enable_grad():
                    logits_nh = model(input_ids).logits
                    y_nh = logits_nh[0, -1, 5]
                    assert leaf_box[0] is not None
                    g_nh = torch.autograd.grad(y_nh, leaf_box[0])[0]
                    euler_nh = float((leaf_box[0].detach().float() * g_nh.detach().float()).sum().item())
                    rel_err_nh = abs(euler_nh - float(y_nh.item())) / max(abs(float(y_nh.item())), 1e-8)
                    assert rel_err_nh > 1e-2, (
                        f"{label}: expected half_rule=False to violate Euler conservation, got rel_err={rel_err_nh:.3e}"
                    )
        finally:
            h_emb.remove()

        # 3. Verify exception-safe hook & wrapper teardown + identical post-crash standard backward
        hooks_before = _count_all_forward_hooks(model)
        assert hooks_before == 0

        def _std_grad() -> torch.Tensor:
            box: list[torch.Tensor | None] = [None]

            def _c(mod: nn.Module, inp: tuple[Any, ...], out: torch.Tensor) -> torch.Tensor:
                lf = out.detach().clone().requires_grad_(True)
                box[0] = lf
                return lf

            hh = adapter.embed_tokens.register_forward_hook(_c)
            try:
                with torch.enable_grad():
                    y = model(input_ids).logits[0, -1, 5]
                    assert box[0] is not None
                    return torch.autograd.grad(y, box[0])[0].detach().clone()
            finally:
                hh.remove()

        g_before = _std_grad()
        with pytest.raises(RuntimeError, match="intentional_relp_crash"):
            with relp_context(model, attn_mode="freeze_qk", half_rule=True, norm_rule=True, act_rule=True):
                _ = model(input_ids)
                raise RuntimeError("intentional_relp_crash")

        assert _count_all_forward_hooks(model) == 0, f"{label}: leaked forward hooks after exception!"
        if label == "fused_3d_moe":
            for spec in adapter.layers:
                assert spec.experts is not None
                assert "forward" not in spec.experts.__dict__, "fused_3d experts.forward wrapper leaked!"
        g_after = _std_grad()
        assert float((g_before - g_after).abs().max().item()) < 1e-6, (
            f"{label}: standard gradient changed after crashed relp_context!"
        )


# ===========================================================================
# Test 3: IG-10 Completeness, Basis-vs-Residual Identity, & Midpoint O(M^-2)
# ===========================================================================


def test_ig10_completeness() -> None:
    torch.manual_seed(17)
    d = 32
    model = SyntheticCausalLM(
        vocab_size=96, hidden_size=d, intermediate_size=64, num_layers=4, num_heads=4, is_moe=False, seed_tag="ig10_test"
    )
    model.eval()
    tok = _PlatoV2SyntheticTokenizer(add_bos=True, vocab_size=96)

    prompts = [
        "The capital of Alpha is",
        "The founder of Beta is",
        "The color of Gamma is",
        "The river in Delta is",
    ]
    positions = [3, 3, 3, 3]
    gold_tids = [10, 11, 12, 13]
    corrupt_tids = [20, 21, 22, 23]
    pool_cands = [[20, 24, 25], [21, 26, 27], [22, 28, 29], [23, 30, 31]]
    grades = [
        PrecomputedPromptGrade(gold_first_tid=g, valid_top1_ids=frozenset({g}), valid_norm_full=frozenset())
        for g in gold_tids
    ]

    evaluator = U1SuffixEvaluator(
        model,
        tok,
        layer_idx=1,
        prompts=prompts,
        positions=positions,
        grades=grades,
        gold_tids=gold_tids,
        corrupt_tids=corrupt_tids,
        pool_cands_per_item=pool_cands,
        batch_size=4,
        grad_batch_size=4,
    )

    # Smooth perturbation dx at layer 1
    gen = torch.Generator(device="cpu").manual_seed(99)
    dx = 0.25 * torch.randn((len(prompts), d), generator=gen, dtype=torch.float32)

    def _eval_margin_values(delta: torch.Tensor | None) -> torch.Tensor:
        out = torch.empty(len(prompts), dtype=torch.float64)
        for ch in evaluator._suffix.chunks:
            dx_mb = delta[ch.orig_indices] if delta is not None else None
            h_leaf, sub_cache, _, sub_readout = evaluator._make_suffix_leaf(
                ch, 0, len(ch.orig_indices), dx_mb=dx_mb
            )
            with torch.no_grad():
                logits = evaluator._forward_suffix_logits_fp32(h_leaf, sub_cache, sub_readout)
                for bi, oi in enumerate(ch.orig_indices):
                    gid = gold_tids[oi]
                    idx_o = torch.tensor([c for c in pool_cands[oi] if c != gid], dtype=torch.long)
                    m_val = logits[bi, gid] - torch.logsumexp(logits[bi].index_select(0, idx_o), dim=0)
                    out[oi] = float(m_val.item())
        return out

    f_pert = _eval_margin_values(None)
    f_clean = _eval_margin_values(dx)
    df_exact = f_clean - f_pert

    # 1. Gauss-Legendre 10-point completeness < 1e-4
    g_gl10 = evaluator.compute_ig10(dx, n_steps=10, quadrature="gauss_legendre", objective="margin")
    ig_gl10 = (g_gl10.double() * dx.double()).sum(dim=-1)
    rel_err_gl10 = float(
        ((ig_gl10 - df_exact).abs() / df_exact.abs().clamp_min(1e-6)).max().item()
    )
    assert rel_err_gl10 < 1e-4, f"IG-10 Gauss-Legendre completeness failed: rel_err={rel_err_gl10:.3e}"

    # 2. Basis-vs-residual identity < 1e-6 (both orthonormal W and overcomplete dictionary W_dict)
    q_tr = make_q2pi_transform(layer_idx=1, d_act=d, seed=5, tag="ig_orth", device="cpu")
    W_orth = materialize_orthogonal_matrix(q_tr, device="cpu")
    dc_orth = dx @ W_orth
    basis_sum_orth = ((g_gl10 @ W_orth) * dc_orth).sum(dim=-1)
    resid_sum = (g_gl10 * dx).sum(dim=-1)
    assert float((basis_sum_orth - resid_sum).abs().max().item()) < 1e-6

    W_over = F.normalize(torch.randn((d, 4 * d), generator=gen, dtype=torch.float32), dim=0, eps=1e-12)
    dc_over = solve_min_norm_dict_coords(W_over, dx, is_orthonormal=False, ridge_rel=1e-10)
    basis_sum_over = ((g_gl10 @ W_over) * dc_over).sum(dim=-1)
    assert float((basis_sum_over - resid_sum).abs().max().item()) < 1e-6

    # 3. Midpoint O(M^-2) convergence rate
    errs: dict[int, float] = {}
    for m_steps in (4, 8, 16, 32):
        g_mid = evaluator.compute_ig10(dx, n_steps=m_steps, quadrature="midpoint", objective="margin")
        ig_mid = (g_mid.double() * dx.double()).sum(dim=-1)
        errs[m_steps] = float((ig_mid - df_exact).abs().mean().item())

    assert errs[8] < errs[4] and errs[16] < errs[8] and errs[32] < errs[16], (
        f"Midpoint quadrature error not monotonically decreasing: {errs}"
    )
    rate_4_8 = math.log2(errs[4] / max(errs[8], 1e-15))
    rate_8_16 = math.log2(errs[8] / max(errs[16], 1e-15))
    assert rate_4_8 >= 1.7 and rate_8_16 >= 1.7, (
        f"Midpoint convergence rate slower than O(M^-2): rate_4_8={rate_4_8:.2f}, rate_8_16={rate_8_16:.2f}, errs={errs}"
    )


# ===========================================================================
# Test 4: Toy Nonlinear Transformer C8 Rademacher Odd/Even Cure
# ===========================================================================


def test_rademacher_odd_even_c8_cure() -> None:
    d = 48
    D = 256
    vocab_size = 128
    n_items = 48

    model = SyntheticCausalLM(
        vocab_size=vocab_size,
        hidden_size=d,
        intermediate_size=96,
        num_layers=3,
        num_heads=4,
        is_moe=False,
        seed_tag="c8_cure_test",
    )
    model.eval()
    tok = _PlatoV2SyntheticTokenizer(add_bos=True, vocab_size=vocab_size)

    prompts = [f"Fact {i} entity subj{i} is located in" for i in range(n_items)]
    positions = [3] * n_items
    gold_tid = 10
    corrupt_tid = 11
    gold_tids = [gold_tid] * n_items
    corrupt_tids = [corrupt_tid] * n_items
    pool_cands = [[corrupt_tid, 12, 13, 14] for _ in range(n_items)]
    grades = [
        PrecomputedPromptGrade(gold_first_tid=gold_tid, valid_top1_ids=frozenset({gold_tid}), valid_norm_full=frozenset())
        for _ in range(n_items)
    ]

    # Calibrate lm_head so z_corrupt >> z_gold at the perturbed state (exact C8 softmax dominance!)
    with torch.no_grad():
        captured: list[torch.Tensor] = []

        def _cap_pre(mod: nn.Module, inp: tuple[Any, ...]) -> None:
            captured.append(inp[0][:, -1, :].detach().float().cpu())

        h = model.lm_head.register_forward_pre_hook(_cap_pre)
        try:
            for p in prompts:
                ids = torch.tensor([tok(p, add_special_tokens=True)["input_ids"]], dtype=torch.long)
                model(ids)
        finally:
            h.remove()

        h_mean = F.normalize(torch.cat(captured, dim=0).mean(dim=0), dim=0, eps=1e-12)
        # Strong positive direction on corrupt_tid along h_mean, orthogonal moderate direction on gold_tid
        w_new = model.lm_head.weight.detach().float().clone()
        w_new[corrupt_tid] = 14.0 * h_mean
        w_gold_dir = F.normalize(w_new[gold_tid] - torch.dot(w_new[gold_tid], h_mean) * h_mean, dim=0, eps=1e-12)
        w_new[gold_tid] = 2.0 * w_gold_dir - 2.0 * h_mean
        model.lm_head.weight.copy_(w_new)

    evaluator = U1SuffixEvaluator(
        model,
        tok,
        layer_idx=1,
        prompts=prompts,
        positions=positions,
        grades=grades,
        gold_tids=gold_tids,
        corrupt_tids=corrupt_tids,
        pool_cands_per_item=pool_cands,
        batch_size=16,
        grad_batch_size=16,
    )

    # Verify z_corrupt >> z_gold holds on baseline perturbed state!
    # neg_z_tilde_corrupt = -z_tilde_corrupt, so z_tilde_corrupt - z_tilde_gold = -neg_z_tilde_corrupt - z_tilde_gold
    z_corr_minus_gold = -evaluator.pert_metrics["neg_z_tilde_corrupt"] - evaluator.pert_metrics["z_tilde_gold"]
    assert float(np.mean(z_corr_minus_gold)) > 8.0, (
        f"Expected strong C8 regime z_corrupt >> z_gold, got gap={np.mean(z_corr_minus_gold):.2f}"
    )

    atp_sigs = evaluator.compute_atp_and_topm_jacobian(top_m=8, grad_batch_size=16)
    g_relp_ah = evaluator.compute_relp_1bwd(attn_mode="freeze_qk", objective="margin", grad_batch_size=16)

    gen = torch.Generator(device="cpu").manual_seed(777)
    W_unit = F.normalize(torch.randn((d, D), generator=gen, dtype=torch.float32), dim=0, eps=1e-12)
    # Match pure-noise norm to ~0.65 * ||h_pert|| so RMSNorm norm inflation drives strong even_lp0 > 0
    h_pert_norm = float(
        torch.linalg.norm(
            evaluator._suffix.chunks[0].prefix_cache.hidden_states_in[evaluator.start_layer][:, 3, :].float(), dim=-1
        ).mean().item()
    )
    target_norm = torch.full((n_items,), 0.65 * h_pert_norm, dtype=torch.float32)
    noise_dc = torch.randn((n_items, D), generator=gen, dtype=torch.float32)
    q_res_mat = materialize_orthogonal_matrix(
        make_q2pi_transform(layer_idx=1, d_act=d, seed=3, tag="c8_qres", device="cpu"), device="cpu"
    )
    bctx = U1BasisContext(
        name="c8_dict",
        W_unit=W_unit,
        delta_c=noise_dc,
        delta_c_qresid=noise_dc,
        Q_2pi_transform=make_q2pi_transform(layer_idx=1, d_act=D, seed=3, tag="c8_q2pi", device="cpu"),
        Q_resid_mat=q_res_mat,
        compute_device="cpu",
    )
    sigs = SelectorSignals(
        grad_atp=atp_sigs["grad_margin"],
        grad_relp_ah=g_relp_ah,
        jac_topm=atp_sigs["jac_topm"],
    )

    # 1. Blind pure noise: even_lp0 > 0 strictly, while odd_z_tilde_gold stays centered at 0!
    blind_arms = compute_selector_arms(
        bctx,
        sigs,
        "blind",
        k=16,
        include_nulls=False,
        include_pure_noise=True,
        pure_noise_delta_c=noise_dc,
        norm_match_target_override=target_norm,
    )
    ev_blind = evaluator.eval_delta_paired(blind_arms["pure_noise_norm_matched"][0], eval_minus=True)
    sb = ev_blind["summary"]
    assert sb["even_lp0"] > 0.05 and sb["even_lp0"] > 3.0 * sb["even_lp0_se"], (
        f"Expected blind noise even_lp0 > 0 in C8 regime, got {sb['even_lp0']} +/- {sb['even_lp0_se']}"
    )
    assert abs(sb["odd_z_tilde_gold"]) < 3.0 * sb["odd_z_tilde_gold_se"], (
        f"Blind noise odd_z_tilde_gold should stay centered at 0, got "
        f"{sb['odd_z_tilde_gold']} +/- {sb['odd_z_tilde_gold_se']}"
    )

    # 2. Signed attribution selectors (`atp_signed` and `relp_1bwd_ah`): strictly positive odd_z_tilde_gold!
    for sel_name in ("atp_signed", "relp_1bwd_ah"):
        arms = compute_selector_arms(
            bctx,
            sigs,
            sel_name,
            k=16,
            include_nulls=False,
            include_pure_noise=True,
            pure_noise_delta_c=noise_dc,
            norm_match_target_override=target_norm,
        )
        ev_sel = evaluator.eval_delta_paired(arms["pure_noise_norm_matched"][0], eval_minus=True)
        ss = ev_sel["summary"]
        assert ss["odd_z_tilde_gold"] > 0.05 and ss["odd_z_tilde_gold"] > 3.0 * ss["odd_z_tilde_gold_se"], (
            f"Expected strictly positive odd_z_tilde_gold under {sel_name} pure noise, "
            f"got {ss['odd_z_tilde_gold']} +/- {ss['odd_z_tilde_gold_se']}"
        )


# ===========================================================================
# Test 5: End-to-End Dry-Run + Gate-4 Parity Audit + Reporter + Resume
# ===========================================================================


def test_end_to_end_dryrun_and_gate4_parity(tmp_path: Path) -> None:
    # 1. Run full Stage-0A + Stage-0B synthetic dry-run
    args = run_u1.parse_args(
        [
            "--stage",
            "both",
            "--dryrun-synthetic",
            "--device",
            "cpu",
            "--dtype",
            "float32",
            "--n-eval",
            "8",
            "--k-grid",
            "4,8",
            "--out-dir",
            str(tmp_path),
        ]
    )
    summary = run_u1.run_u1(args)

    summary_path = tmp_path / "summary.json"
    per_item_path = tmp_path / "per_item.jsonl"
    assert summary_path.is_file()
    assert per_item_path.is_file()
    assert len(summary["cells"]) > 0
    assert summary["resume_stats"]["n_computed_units"] == 18  # 12 Gemma2 + 2 Llama C8 + 4 Stage0B
    assert summary["resume_stats"]["n_skipped_units"] == 0
    assert "sae_8x" in summary["case_b_relp_per_pert"]
    assert "sae_32x" in summary["case_b_relp_per_pert"]
    assert summary["theorem1_star"]["n_entries"] == 4 * 4 * 2  # 4 bases * 4 signed selectors * 2 k values

    # 2. Strict Gate-4 Parity Audit (WITHOUT --allow-synthetic so corrupt_own_known_frac >= 0.95 is verified!)
    audit_report = audit_u1_parity.audit_u1_dir(tmp_path, allow_synthetic_accuracy=False)
    assert audit_report["passed"] is True, f"Gate-4 parity failed: {audit_report['errors'][:10]}"
    assert audit_report["n_errors"] == 0
    audit_u1_parity.main(["--results-dir", str(tmp_path)])
    assert (tmp_path / "gate4_u1_parity_report.json").is_file()

    # 3. Zero-KeyError markdown reporter
    out_md = tmp_path / "u1_report.md"
    report_u1.main(["--results-dir", str(tmp_path), "--out-md", str(out_md)])
    md_text = out_md.read_text(encoding="utf-8")
    assert "## 1. Stage-0A `C8` Rademacher Cure Table" in md_text
    assert "## 2. Stage-0A Gemma-2 `131k` Two-Site Scaling Table" in md_text
    assert "## 3. Stage-0B `RelP` / `IG-10` / `AtP` / `prompt_split` Leakage & Bessel-$K_0$ Fit" in md_text
    assert "### 3C. Case-B `relp_per_pert` Midpoint Check" in md_text

    # 4. Atomic `--resume` skips 100% of completed units and preserves Gate-4 parity
    resume_args = run_u1.parse_args(
        [
            "--stage",
            "both",
            "--dryrun-synthetic",
            "--device",
            "cpu",
            "--dtype",
            "float32",
            "--n-eval",
            "8",
            "--k-grid",
            "4,8",
            "--out-dir",
            str(tmp_path),
            "--resume",
        ]
    )
    summary_resumed = run_u1.run_u1(resume_args)
    assert summary_resumed["resume_stats"]["n_computed_units"] == 0
    assert summary_resumed["resume_stats"]["n_skipped_units"] == 18
    assert len(summary_resumed["cells"]) == len(summary["cells"])

    audit_report_2 = audit_u1_parity.audit_u1_dir(tmp_path, allow_synthetic_accuracy=False)
    assert audit_report_2["passed"] is True, f"Post-resume Gate-4 parity failed: {audit_report_2['errors'][:10]}"
    assert audit_report_2["n_errors"] == 0
