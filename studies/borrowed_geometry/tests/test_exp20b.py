"""Unit tests for Exp 20B — Track B Equal-Runtime SOTA Head-to-Head Tribunal."""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from studies.borrowed_geometry.experiments.exp20b_track_b_sota_head_to_head import (
    DEFAULT_REGIMES,
    INPLACE_REGIMES,
    _kivi_resid_quant_key_per_channel,
    _kivi_resid_quant_value_per_token,
    _score_next_token_candidates_batched,
    apply_exp20b_regime,
    build_wt2_reference_cache,
    compute_frozen_mchi,
    compute_stratified_analysis,
    eval_ruler_lite,
    eval_wt2_diagnostic_suite,
    fit_margin_shrinkage_ols,
    main as exp20b_main,
    make_dry_model,
    run_mchi_v2_battery,
)
from studies.borrowed_geometry.lib.circuit_health import _score_next_token_candidates
from studies.borrowed_geometry.run_exp20b_aws import main as aws_runner_main


def _dummy_wt2_ids(tok, n_toks: int = 128) -> list[int]:
    txt = (
        "The transformer processes tokens sequentially using attention heads and projections. "
        "Quantization compresses weights and caches across layers while preserving syntax. "
    ) * 16
    ids = tok.encode(txt, add_special_tokens=False)
    return ids[:n_toks]


def test_wt2_suite_exact_zero_on_identical_parent() -> None:
    dev = torch.device("cpu")
    model, tok = make_dry_model(dev, seed=20211)
    wt2_ids = _dummy_wt2_ids(tok, n_toks=128)

    ref_cache = build_wt2_reference_cache(model, wt2_ids, device=dev, chunk_len=32, n_chunks=3)
    res = eval_wt2_diagnostic_suite(model, ref_cache, device=dev)

    assert res["n_tokens"] == 3 * 31
    assert res["token_kld"] == 0.0
    assert res["token_kld_p95"] == 0.0
    assert res["token_kld_max"] == 0.0
    assert res["top1_flip_rate"] == 0.0
    assert res["margin_slope_c"] == 1.0
    assert res["margin_intercept_b"] == 0.0
    assert res["margin_shrinkage_1_minus_c"] == 0.0
    assert res["mean_margin_drop"] == 0.0
    assert res["margin_r2"] == 1.0
    assert res["pairwise_top2_flip_rate"] == 0.0
    assert res["ppl_ratio"] == pytest.approx(1.0, abs=1e-12)
    assert res["delta_log_wt2_ppl"] == pytest.approx(0.0, abs=1e-12)


def test_signed_wu_b4_negative_slope_under_top2_swap_and_zero_margin_filter() -> None:
    """Verify exact signed Wu, Dhiman & Koshiyama (arXiv:2608.06564 §2.1 & §3) decision-margin shrinkage.

    Catches the legacy unsigned candidate-margin bug: when a degraded candidate swaps the
    reference top-1 and top-2 logits (`c1 - c2 = -m_ref < 0`), unsigned `cand_top1 - cand_top2`
    falsely reported `+m_ref` (`c = +1.0`, `1 - c = 0.0`), whereas exact signed fixed-pair Wu B4
    yields `margin_slope_c < 0.0`, `margin_shrinkage_1_minus_c > 1.0`, and `pairwise_top2_flip_rate == 1.0`.
    """
    # 1) Direct fp64 OLS check: zero/non-positive reference margins & non-finite entries filtered out (§2.1),
    #    and negative slope c < 0 -> shrinkage 1 - c > 1.0 preserved without clamping.
    m_ref_pos = np.linspace(0.25, 4.5, 120, dtype=np.float64)
    m_cand_inv = -0.65 * m_ref_pos - 0.12
    # Prepend m_ref == 0.0 and NaN items with adversarial candidate values that MUST be excluded by mask
    m_ref_with_zeros = np.concatenate([[0.0, 0.0, -1e-9, float("nan")], m_ref_pos])
    m_cand_with_outliers = np.concatenate([[999.0, -999.0, 500.0, 1.0], m_cand_inv])

    ols_inv = fit_margin_shrinkage_ols(m_ref_with_zeros, m_cand_with_outliers)
    assert ols_inv["margin_slope_c"] == pytest.approx(-0.65, abs=1e-12)
    assert ols_inv["margin_slope_c"] < 0.0
    assert ols_inv["margin_shrinkage_1_minus_c"] == pytest.approx(1.65, abs=1e-12)
    assert ols_inv["margin_shrinkage_1_minus_c"] > 1.0
    assert ols_inv["margin_intercept_b"] == pytest.approx(-0.12, abs=1e-12)
    assert ols_inv["margin_r2"] == pytest.approx(1.0, abs=1e-12)
    assert ols_inv["pairwise_top2_flip_rate"] == pytest.approx(1.0, abs=1e-12)

    # 2) Full end-to-end `eval_wt2_diagnostic_suite` test with a candidate wrapper that swaps ONLY
    #    each position's reference top-1 and top-2 logits (the exact failure mode of unsigned B4!).
    dev = torch.device("cpu")
    parent_model, tok = make_dry_model(dev, seed=20219)
    wt2_ids = _dummy_wt2_ids(tok, n_toks=128)
    ref_cache = build_wt2_reference_cache(parent_model, wt2_ids, device=dev, chunk_len=32, n_chunks=3)

    class _Top2SwapCandidate(torch.nn.Module):
        def __init__(self, base: torch.nn.Module, scale: float = 0.80) -> None:
            super().__init__()
            self.base = base
            self.scale = float(scale)

        def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
            out = self.base(input_ids=input_ids, use_cache=use_cache)
            lg = out.logits.clone()
            top2_v, top2_i = torch.topk(lg, k=2, dim=-1)
            # Swap top-1 and top-2 with attenuation `scale`:
            # new_c1 = mean - 0.5*scale*m_ref, new_c2 = mean + 0.5*scale*m_ref -> m_cand = -scale * m_ref!
            mid = 0.5 * (top2_v[..., 0] + top2_v[..., 1])
            half_m = 0.5 * self.scale * (top2_v[..., 0] - top2_v[..., 1])
            lg.scatter_(-1, top2_i[..., 0:1], (mid - half_m).unsqueeze(-1))
            lg.scatter_(-1, top2_i[..., 1:2], (mid + half_m).unsqueeze(-1))
            out.logits = lg
            return out

    swap_cand = _Top2SwapCandidate(parent_model, scale=0.80).eval()
    res_swap = eval_wt2_diagnostic_suite(swap_cand, ref_cache, device=dev)

    assert res_swap["top1_flip_rate"] == pytest.approx(1.0, abs=1e-9)
    assert res_swap["pairwise_top2_flip_rate"] == pytest.approx(1.0, abs=1e-9)
    assert res_swap["margin_slope_c"] == pytest.approx(-0.80, abs=1e-5)
    assert res_swap["margin_slope_c"] < 0.0
    assert res_swap["margin_shrinkage_1_minus_c"] == pytest.approx(1.80, abs=1e-5)
    assert res_swap["margin_shrinkage_1_minus_c"] > 1.0
    assert res_swap["margin_intercept_b"] == pytest.approx(0.0, abs=1e-5)
    assert res_swap["margin_r2"] == pytest.approx(1.0, abs=1e-5)
    assert res_swap["mean_margin_cand"] < 0.0


def test_wt2_suite_positive_divergence_and_margin_shrinkage_on_perturbed() -> None:
    dev = torch.device("cpu")
    model, tok = make_dry_model(dev, seed=20212)
    wt2_ids = _dummy_wt2_ids(tok, n_toks=160)
    ref_cache = build_wt2_reference_cache(model, wt2_ids, device=dev, chunk_len=32, n_chunks=4)

    # 1) Exact closed-form OLS verification
    m_ref = np.linspace(0.5, 5.0, 200)
    m_cand = 0.72 * m_ref + 0.15
    ols = fit_margin_shrinkage_ols(m_ref, m_cand)
    assert ols["margin_slope_c"] == pytest.approx(0.72, abs=1e-9)
    assert ols["margin_intercept_b"] == pytest.approx(0.15, abs=1e-9)
    assert ols["margin_shrinkage_1_minus_c"] == pytest.approx(0.28, abs=1e-9)
    assert ols["margin_r2"] == pytest.approx(1.0, abs=1e-9)

    # 2) Perturbed model (weight attenuation + realistic quant-scale noise -> logit shrinkage, flips, KLD>0)
    pert_model = copy.deepcopy(model).eval()
    g = torch.Generator().manual_seed(777)
    with torch.no_grad():
        pert_model.lm_head.weight.mul_(0.70)
        pert_model.lm_head.weight.add_(0.006 * torch.randn(pert_model.lm_head.weight.shape, generator=g))

    res_pert = eval_wt2_diagnostic_suite(pert_model, ref_cache, device=dev)
    assert res_pert["token_kld"] > 1e-4
    assert res_pert["top1_flip_rate"] > 0.0
    assert res_pert["margin_slope_c"] < 1.0
    assert res_pert["margin_shrinkage_1_minus_c"] > 0.0
    assert res_pert["mean_margin_drop"] > 0.0

    # 3) Realistic in-place compression regimes also trigger positive KLD & flip rate
    for reg in ("w3a16_g128", "kivi_kv_q2", "shortgpt_25"):
        with apply_exp20b_regime(model, reg):
            res_reg = eval_wt2_diagnostic_suite(model, ref_cache, device=dev)
        assert res_reg["token_kld"] > 0.0, f"{reg} had zero KLD"
        assert res_reg["top1_flip_rate"] > 0.0, f"{reg} had zero flip rate"
        assert res_reg["margin_slope_c"] < 1.0, f"{reg} did not attenuate margin slope c"


def test_all_inplace_regimes_perturb_and_restore_exact_state() -> None:
    dev = torch.device("cpu")
    model, tok = make_dry_model(dev, seed=20213)
    x_prefill = torch.randint(3, 250, (1, 16))
    x_step = torch.randint(3, 250, (1, 1))
    attn_mask = torch.ones_like(x_prefill)

    with torch.no_grad():
        base_out = model(input_ids=x_prefill, use_cache=True)
        base_logits = base_out.logits.clone()
        # Exercise both cached streaming decode (KIVI S=1 path) and full prefill
        base_step_logits = model(
            input_ids=x_step, past_key_values=base_out.past_key_values, use_cache=True
        ).logits.clone()

    for reg in INPLACE_REGIMES:
        with apply_exp20b_regime(model, reg):
            with torch.no_grad():
                cur_out = model(input_ids=x_prefill, use_cache=True)
                cur_logits = cur_out.logits.clone()
                cur_step_logits = model(
                    input_ids=x_step, past_key_values=cur_out.past_key_values, use_cache=True
                ).logits.clone()
            if reg == "bf16_intact" or reg.startswith("kivi_resid128_"):
                # Short prefill (S=16 < 192) & first decode step stay in FP16/BF16 residual buffer
                assert float((cur_logits - base_logits).abs().max().item()) == 0.0, f"{reg} perturbed short prefill!"
                assert float((cur_step_logits - base_step_logits).abs().max().item()) == 0.0, (
                    f"{reg} perturbed residual-buffer decode!"
                )
            else:
                assert float((cur_logits - base_logits).abs().max().item()) > 1e-6, f"{reg} had zero prefill effect!"
                assert float((cur_step_logits - base_step_logits).abs().max().item()) > 1e-6, (
                    f"{reg} had zero cached-decode effect!"
                )

        # Verify bit-for-bit exact restoration after exiting context manager
        with torch.no_grad():
            restored_out = model(input_ids=x_prefill, use_cache=True)
            restored_logits = restored_out.logits.clone()
            restored_step = model(
                input_ids=x_step, past_key_values=restored_out.past_key_values, use_cache=True
            ).logits.clone()
        assert float((restored_logits - base_logits).abs().max().item()) == 0.0, f"{reg} leaked state on prefill!"
        assert float((restored_step - base_step_logits).abs().max().item()) == 0.0, f"{reg} leaked state on decode!"

    # Also verify held-out target architectures (Qwen3 w/ head_dim*nH != hidden_size, OLMo-2, SmolLM3)
    from transformers import (
        Olmo2Config, Olmo2ForCausalLM,
        Qwen3Config, Qwen3ForCausalLM,
        SmolLM3Config, SmolLM3ForCausalLM,
    )

    arch_models = [
        Qwen3ForCausalLM(Qwen3Config(vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=32, pad_token_id=0, bos_token_id=1, eos_token_id=2)).eval(),
        Olmo2ForCausalLM(Olmo2Config(vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, pad_token_id=0, bos_token_id=1, eos_token_id=2)).eval(),
        SmolLM3ForCausalLM(SmolLM3Config(vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, pad_token_id=0, bos_token_id=1, eos_token_id=2)).eval(),
    ]
    for am in arch_models:
        with torch.no_grad():
            b_lg = am(input_ids=x_prefill, attention_mask=attn_mask, use_cache=False).logits.clone()
        for reg in ("kivi_kv_q2", "w4a4_blk32", "shortgpt_25", "attn_head_prune_15"):
            with apply_exp20b_regime(am, reg):
                with torch.no_grad():
                    c_lg = am(input_ids=x_prefill, attention_mask=attn_mask, use_cache=False).logits.clone()
                assert float((c_lg - b_lg).abs().max().item()) > 1e-6
        with torch.no_grad():
            r_lg = am(input_ids=x_prefill, attention_mask=attn_mask, use_cache=False).logits.clone()
        assert float((r_lg - b_lg).abs().max().item()) == 0.0
    _ = tok


def test_kivi_resid128_faithful_residual_buffer_and_restoration() -> None:
    """Verify Liu et al. (ICML 2024) KIVI R=128, G=64 residual-buffer regimes."""
    resid_regimes = ("kivi_resid128_q4", "kivi_resid128_q3", "kivi_resid128_q2")
    for reg in resid_regimes:
        assert reg in INPLACE_REGIMES
        assert reg not in DEFAULT_REGIMES

    # 1) Direct kernel verification: prefix ((S - 128) // 64) * 64 quantized, trailing >=128 exact,
    #    left-padded mask respected, and S==1 decode steps 1..128 exact without stale prefill clamping.
    g = torch.Generator().manual_seed(202407)
    for bits in (4, 3, 2):
        # Short prefills (S < 192) -> n_q = 0 (exact identity)
        for s_short in (16, 128, 191):
            x_short = torch.randn((2, s_short, 64), generator=g)
            k_state: dict = {}
            v_state: dict = {}
            assert torch.equal(
                _kivi_resid_quant_key_per_channel(x_short, bits=bits, state=k_state), x_short
            )
            assert torch.equal(
                _kivi_resid_quant_value_per_token(x_short, bits=bits, state=v_state), x_short
            )

        # Long prefills (S >= 192) -> ONLY prefix n_q = ((S - 128) // 64) * 64 quantized
        for s_long in (192, 200, 256, 512):
            n_q = ((s_long - 128) // 64) * 64
            x_long = torch.randn((2, s_long, 64), generator=g)
            k_state = {}
            v_state = {}
            k_out = _kivi_resid_quant_key_per_channel(x_long, bits=bits, state=k_state)
            v_out = _kivi_resid_quant_value_per_token(x_long, bits=bits, state=v_state)

            assert float((k_out[:, :n_q, :] - x_long[:, :n_q, :]).abs().max().item()) > 1e-3
            assert float((v_out[:, :n_q, :] - x_long[:, :n_q, :]).abs().max().item()) > 1e-3
            assert torch.equal(k_out[:, n_q:, :], x_long[:, n_q:, :])
            assert torch.equal(v_out[:, n_q:, :], x_long[:, n_q:, :])

        # Left-padded mask: row 0 has 156 valid (<192 -> untouched), row 1 has 236 valid (n_q=64 -> [20:84] quantized)
        x_pad = torch.randn((2, 256, 64), generator=g)
        vm = torch.zeros((2, 256), dtype=torch.long)
        vm[0, 100:] = 1
        vm[1, 20:] = 1
        k_pad = _kivi_resid_quant_key_per_channel(x_pad, bits=bits, valid_mask=vm, state={})
        v_pad = _kivi_resid_quant_value_per_token(x_pad, bits=bits, valid_mask=vm, state={})
        assert torch.equal(k_pad[0], x_pad[0])
        assert torch.equal(v_pad[0], x_pad[0])
        assert torch.equal(k_pad[1, :20, :], x_pad[1, :20, :])
        assert torch.equal(v_pad[1, :20, :], x_pad[1, :20, :])
        assert float((k_pad[1, 20:84, :] - x_pad[1, 20:84, :]).abs().max().item()) > 1e-3
        assert float((v_pad[1, 20:84, :] - x_pad[1, 20:84, :]).abs().max().item()) > 1e-3
        assert torch.equal(k_pad[1, 84:, :], x_pad[1, 84:, :])
        assert torch.equal(v_pad[1, 84:, :], x_pad[1, 84:, :])

        # Streaming S==1 decode: adversarial distribution shift from prefill [-0.1, 0.1] to decode [10.0, 20.0]
        # Steps 1..128 stay bit-for-bit exact FP16/BF16 (zero stale-bound clamping!);
        # Step 129 quantizes using fresh decode-buffer bounds [10.0, 20.0], NOT stale prefill [-0.1, 0.1]!
        k_state = {}
        v_state = {}
        prefill_tiny = torch.empty((1, 256, 64)).uniform_(-0.1, 0.1, generator=g)
        _ = _kivi_resid_quant_key_per_channel(prefill_tiny, bits=bits, state=k_state)
        _ = _kivi_resid_quant_value_per_token(prefill_tiny, bits=bits, state=v_state)

        for step in range(1, 129):
            tok_hi = torch.empty((1, 1, 64)).uniform_(10.0, 20.0, generator=g)
            assert torch.equal(
                _kivi_resid_quant_key_per_channel(tok_hi, bits=bits, state=k_state), tok_hi
            ), f"K decode step {step} was perturbed inside R=128 residual buffer"
            assert torch.equal(
                _kivi_resid_quant_value_per_token(tok_hi, bits=bits, state=v_state), tok_hi
            ), f"V decode step {step} was perturbed inside R=128 residual buffer"

        tok_129 = torch.empty((1, 1, 64)).uniform_(12.0, 18.0, generator=g)
        k_129 = _kivi_resid_quant_key_per_channel(tok_129, bits=bits, state=k_state)
        v_129 = _kivi_resid_quant_value_per_token(tok_129, bits=bits, state=v_state)
        # Must stay in the decode distribution [10, 20], NOT clamped to stale prefill max 0.1!
        assert float(k_129.min().item()) > 9.5
        assert float(k_129.max().item()) < 20.5
        assert float((k_129 - tok_129).abs().max().item()) > 1e-4
        assert float((v_129 - tok_129).abs().max().item()) > 1e-4

        # Subsequent prefill resets decode counter so step 1 is exact again
        _ = _kivi_resid_quant_key_per_channel(prefill_tiny, bits=bits, state=k_state)
        _ = _kivi_resid_quant_value_per_token(prefill_tiny, bits=bits, state=v_state)
        assert torch.equal(_kivi_resid_quant_key_per_channel(tok_129, bits=bits, state=k_state), tok_129)
        assert torch.equal(_kivi_resid_quant_value_per_token(tok_129, bits=bits, state=v_state), tok_129)

    # 2) End-to-end model check on long prefill (S=200 -> n_q=64) + S==1 cached decode + exact restoration
    dev = torch.device("cpu")
    model, _ = make_dry_model(dev, seed=20249)
    base_layers = list(model.model.layers)
    orig_params = {name: p.detach().clone() for name, p in model.named_parameters()}

    x_long = torch.randint(3, 250, (1, 200))
    x_step = torch.randint(3, 250, (1, 1))
    with torch.no_grad():
        base_out = model(input_ids=x_long, use_cache=True)
        base_prefill_lg = base_out.logits.clone()
        base_step_lg = model(
            input_ids=x_step, past_key_values=base_out.past_key_values, use_cache=True
        ).logits.clone()

        # Record intact layer-0 k_proj / v_proj outputs on S==1 decode step (feeding identical hidden state)
        h_probe = torch.randn((1, 1, model.config.hidden_size), generator=g)
        intact_k0_step = base_layers[0].self_attn.k_proj(h_probe).clone()
        intact_v0_step = base_layers[0].self_attn.v_proj(h_probe).clone()

    for reg in resid_regimes:
        with apply_exp20b_regime(model, reg):
            with torch.no_grad():
                cur_out = model(input_ids=x_long, use_cache=True)
                cur_prefill_lg = cur_out.logits.clone()
                # Prefix 0..63 is quantized on S=200 -> prefill logits MUST differ
                assert float((cur_prefill_lg - base_prefill_lg).abs().max().item()) > 1e-6, (
                    f"{reg} had zero effect on S=200 prefill!"
                )
                # First S==1 decode call on k_proj / v_proj MUST be bit-for-bit identical (zero clamping!)
                step_k0 = base_layers[0].self_attn.k_proj(h_probe)
                step_v0 = base_layers[0].self_attn.v_proj(h_probe)
                assert torch.equal(step_k0, intact_k0_step), f"{reg} clamped S==1 decode K inside residual buffer!"
                assert torch.equal(step_v0, intact_v0_step), f"{reg} quantized S==1 decode V inside residual buffer!"

        # Exact hook & parameter restoration after context exit
        for layer in base_layers:
            assert len(layer.self_attn.k_proj._forward_hooks) == 0, f"{reg} leaked k_proj forward hook!"
            assert len(layer.self_attn.v_proj._forward_hooks) == 0, f"{reg} leaked v_proj forward hook!"
        for name, p in model.named_parameters():
            assert torch.equal(p, orig_params[name]), f"{reg} mutated parameter {name}!"

        with torch.no_grad():
            rest_out = model(input_ids=x_long, use_cache=True)
            rest_step_lg = model(
                input_ids=x_step, past_key_values=rest_out.past_key_values, use_cache=True
            ).logits.clone()
        assert float((rest_out.logits - base_prefill_lg).abs().max().item()) == 0.0
        assert float((rest_step_lg - base_step_lg).abs().max().item()) == 0.0


def test_frozen_mchi_v2_formula_and_batched_scoring_equivalence() -> None:
    # 1) Verify exact equivalence to lib/circuit_health.py frozen weights (0.35, 0.35, 0.30) & sigmoid -0.5
    p1 = {"mean_top1_acc": 0.92, "mean_signed_margin": 4.2}
    p2 = {"mean_cand_acc": 0.78, "mean_cand_margin": 1.6}
    p4 = {"final_state_cand_acc": 0.90, "greedy_rep4_loop_rate": 0.12}
    expected = round(
        100.0 * (
            0.35 * (0.5 * 0.92 + 0.5 * (1.0 / (1.0 + math.exp(-0.5 * 4.2))))
            + 0.35 * (0.5 * 0.78 + 0.5 * (1.0 / (1.0 + math.exp(-0.5 * 1.6))))
            + 0.30 * (0.90 * (1.0 - 0.12))
        ),
        2,
    )
    assert compute_frozen_mchi(p1, p2, p4) == expected

    # Overflow safety on extreme negative margins (e.g. collapsed W2/Q2 checkpoint)
    extreme = compute_frozen_mchi(
        {"mean_top1_acc": 0.0, "mean_signed_margin": -500.0},
        {"mean_cand_acc": 0.0, "mean_cand_margin": -500.0},
        {"final_state_cand_acc": 0.0, "greedy_rep4_loop_rate": 1.0},
    )
    assert 0.0 <= extreme <= 1.0

    # 2) Verify batched left-padded next-token scoring matches single-item lib/circuit_health.py scoring
    dev = torch.device("cpu")
    model, tok = make_dry_model(dev, seed=20214)
    prompts = [
        ("alpha beta gamma", 20, [20, 21, 22, 23], 21),
        ("short one", 25, [24, 25, 26, 27], 24),
        ("a much longer synthetic prompt with several extra tokens here", 30, [29, 30, 31, 32], 29),
        ("medium length test prompt", 35, [34, 35, 36, 37], 36),
    ]
    ref = _score_next_token_candidates(model, tok, prompts, device=dev)
    batched = _score_next_token_candidates_batched(model, tok, prompts, device=dev, batch_size=2)
    for k in ("top1_acc", "cand_acc", "cand_logit_margin", "mean_entropy", "prior_fallback_rate"):
        assert batched[k] == pytest.approx(ref[k], abs=1e-5), f"Mismatch in {k}: {batched[k]} vs {ref[k]}"

    # 3) Run full M-CHI-v2 battery on dry model
    mchi_out = run_mchi_v2_battery(
        model, tok, device=dev, audit_seed=101, lags=(8, 16), n_seqs_per_lag=2, n_items_per_probe=4, n_rollouts_p4=4, batch_size=2
    )
    assert 0.0 <= mchi_out["mchi_v2_100"] <= 100.0
    assert mchi_out["n_rollouts_p4"] == 4


def test_ruler_lite_reference_free_and_stratified_analysis() -> None:
    dev = torch.device("cpu")
    model, tok = make_dry_model(dev, seed=20215)
    r_out = eval_ruler_lite(model, tok, device=dev, seed=42, dry=True)
    assert 0.0 <= r_out["ruler_lite_score_100"] <= 100.0
    assert r_out["n_mk_niah"] == 4
    assert r_out["n_vt"] == 4
    assert r_out["elapsed_sec"] >= 0.0

    # Synthetic multi-architecture records exercising all 4 required strata + silent cliffs
    synth_records = []
    for mk_i, (mk, base_down, base_mchi, base_ruler, base_ppl) in enumerate([
        ("qwen3_4b_inst", 0.80, 78.0, 85.0, 7.5),
        ("olmo2_7b_inst", 0.72, 72.0, 76.0, 8.2),
        ("smollm3_3b", 0.66, 67.0, 70.0, 9.4),
    ]):
        # BF16 parent
        synth_records.append({
            "model_key": mk, "regime": "bf16_intact",
            "mchi_v2": base_mchi, "ruler_lite_score_100": base_ruler,
            "wt2_ppl": base_ppl, "log_wt2_ppl": math.log(base_ppl), "ppl_ratio": 1.0,
            "delta_log_wt2_ppl": 0.0, "token_kld": 0.0, "top1_flip_rate": 0.0,
            "margin_shrinkage_1_minus_c": 0.0, "mean_margin_drop": 0.0,
            "delta_mchi_v2_drop": 0.0, "delta_ruler_lite_drop": 0.0,
            "heldout_downstream_mean": base_down, "delta_downstream_drop_pp": 0.0,
            "mchi_v2_elapsed_sec": 25.0, "wt2_suite_elapsed_sec": 3.0,
            "ruler_lite_elapsed_sec": 18.0, "heldout_elapsed_sec": 45.0,
        })
        # Perturbed checkpoints: mild, silent-cliff (PPL<=1.25x, Down>=10pp), loud-cliff
        cases = [
            ("bnb_int8", 0.5, 1.01, 0.8, 0.005, 0.02, 0.01, 0.02, 1.0),
            ("bnb_nf4", 2.5, 1.04, 3.0, 0.03, 0.07, 0.04, 0.08, 3.5),
            ("kivi_kv_q2", 16.0, 1.08, 15.0, 0.05, 0.09, 0.06, 0.12, 18.0),  # silent cliff!
            ("shortgpt_25", 28.0, 1.65, 29.0, 0.45, 0.38, 0.35, 0.80, 32.0),  # loud cliff!
        ]
        for reg, d_down, ppl_r, d_mchi, kld, flip, one_mc, dm, d_rul in cases:
            ppl = base_ppl * ppl_r
            synth_records.append({
                "model_key": mk, "regime": reg,
                "mchi_v2": base_mchi - d_mchi, "ruler_lite_score_100": base_ruler - d_rul,
                "wt2_ppl": ppl, "log_wt2_ppl": math.log(ppl), "ppl_ratio": ppl_r,
                "delta_log_wt2_ppl": math.log(ppl_r), "token_kld": kld, "top1_flip_rate": flip,
                "margin_shrinkage_1_minus_c": one_mc, "mean_margin_drop": dm,
                "delta_mchi_v2_drop": d_mchi, "delta_ruler_lite_drop": d_rul,
                "heldout_downstream_mean": base_down - d_down / 100.0,
                "delta_downstream_drop_pp": d_down,
                "mchi_v2_elapsed_sec": 26.0, "wt2_suite_elapsed_sec": 3.2,
                "ruler_lite_elapsed_sec": 19.0, "heldout_elapsed_sec": 46.0,
            })

    st = compute_stratified_analysis(synth_records)
    assert st["n_valid_checkpoints"] == 15
    assert st["n_perturbed_checkpoints"] == 12
    assert st["n_cliff_zone"] == 6
    assert len(st["silent_cliff_cases"]) == 3  # 1 silent cliff per architecture
    assert st["reference_available"]["all_perturbed"]["diagnostics"]["mchi_v2"]["spearman_rho"] > 0.95
    assert st["reference_available"]["all_perturbed"]["diagnostics"]["mchi_v2"]["auroc_cliff_10pp"] == 1.0
    assert "near_baseline_silent_zone" in st["reference_available"]
    assert "ppl_blind_silent_zone_le_1p25x" in st["reference_available"]
    assert "cliff_zone_ge_10pp" in st["reference_available"]
    rf = st["reference_free_cross_model"]
    assert set(rf["unavailable_baselines"]) == {"b2_token_kld", "b3_top1_flip", "b4_margin_shrinkage_1mc"}
    assert set(rf["all_checkpoints_pooled"]["diagnostics"].keys()) == {"mchi_v2", "b5_ruler_lite", "b1_neg_log_wt2_ppl"}
    assert len(st["per_model_breakdown"]) == 3


def test_exp20b_dry_cli_and_aws_runner_end_to_end(tmp_path: Path) -> None:
    # 1) Direct CLI dry execution
    out_cli = tmp_path / "exp20b_cli_dry"
    rc = exp20b_main(["--out-dir", str(out_cli), "--device", "cpu", "--dtype", "float32", "--dry"])
    assert rc == 0
    assert (out_cli / "summary.json").exists()
    assert (out_cli / "summary.md").exists()
    assert (out_cli / "stability_5seed.json").exists()

    summ = json.loads((out_cli / "summary.json").read_text())
    assert summ["experiment"] == "exp20b_track_b_sota_head_to_head"
    assert summ["mchi_v2_frozen_config"]["weights"] == [0.35, 0.35, 0.30]
    assert summ["mchi_v2_frozen_config"]["margin_sigmoid_scale"] == -0.5
    assert len(summ["records"]) == 10  # 2 dry held-out models x 5 dry regimes

    # Verify exact 0.0 reference divergence on both BF16 parents
    bf16_recs = [r for r in summ["records"] if r["regime"] == "bf16_intact"]
    assert len(bf16_recs) == 2
    for r in bf16_recs:
        assert r["token_kld"] == 0.0
        assert r["top1_flip_rate"] == 0.0
        assert r["margin_slope_c"] == 1.0
        assert r["margin_intercept_b"] == 0.0
        assert r["margin_shrinkage_1_minus_c"] == 0.0

    # Verify --resume reloads cleanly without duplicating or crashing
    rc_res = exp20b_main(["--out-dir", str(out_cli), "--device", "cpu", "--dtype", "float32", "--resume", "--skip-stability", "--dry"])
    assert rc_res == 0

    # 2) AWS runner wrapper dry execution
    out_aws = tmp_path / "exp20b_aws_dry"
    rc_aws = aws_runner_main(["--out", str(out_aws), "--skip-stability", "--dry"])
    assert rc_aws == 0
    assert (out_aws / "summary.json").exists()
    assert (out_aws / "summary.md").exists()
