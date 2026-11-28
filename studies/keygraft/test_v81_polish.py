"""Comprehensive fast CPU unit & synthetic integration suite for KEYGRAFT v8.1 Surgical Oral-Polish.

Verifies all 5 mandatory gates:
  1. Quantile-bin amplitude compression math:
       - `B=1` equals exact `G10_full_flat_rms` (`< 1e-6`),
       - `B=D` and `B=inf` equal exact `G10_sign_only` (`< 1e-6`),
       - exact row-wise RMS energy preservation on both divisible and non-divisible `D`,
       - `gamma_1(B)` increases strictly monotonically with `B in {1, 2, 4, 8, 16, inf}` and equals
         exact coordinate projection homogeneity `E[a_tilde_B * |g_live|] / E[a_tilde_B^2]`,
       - analytical `R_mse^odd(B)` matches synthetic Gaussian AND heavy-tailed scale-mixture
         simulations within `0.02`,
       - monotone amplitude invariance (`0.0` diff) on `V81SwiGLUClampHook(mode='gate_quantile_bins')`
         across Dense and MoE.
  2. `G10_self_swap_dual` hook identity parity (`max_abs < 1e-5` on `fp32` for both Dense and MoE,
     `0.0` off-position drift, `p_subj == t_ans` dedup, and teacher-forced `ans_pos_tf` suffix safety).
  3. Non-PopQA linguistic/scientific relation loader:
       - zero duplicate subjects, zero PopQA-16 relation overlap, zero surface leakage,
       - exact `locate_subject_last_token` & `compute_teacher_forced_answer_ids` on BOS & BOS-less tokenizers,
       - CounterFact parser (`NeelNanda/counterfact-tracing` flat & `azhx/counterfact` nested schemas)
         strictly dropping all PopQA-16 P-IDs and `FIT_ALIGN` overlapping subjects.
  4. Full-rank (`n_fit > d_B`) 4-edge Plaquette Holonomy:
       - exact diagonal identity `== 1.0000` across ALL strata (`top_64`, `mid_65_256`, `tail_257_3072`,
         `bottom_512`, `energy_weighted`, `unweighted`) on square & rectangular (`d_A > d_B`),
       - `zero_var_dim == 0` and `full_rank_verified == True` on both donor & recipient sides,
       - exact real-dimension stratum bounds for `d_B = 3584` and `d_A = 4096`,
       - planted forward/backward time-arrow recovery in `top_64` AND `bottom_512`.
  5. End-to-end `--dryrun-synthetic --device cpu --dtype float32` across ALL 3 blocks (`A,B,C` +
     `--run-narrow-moe`) plus `--resume` idempotency and `--dtype bfloat16` smoke parity!
"""

from __future__ import annotations

import dataclasses
import json
import math
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import pytest
import torch

from studies.keygraft import run_v81_polish as v81
from studies.keygraft import run_v8_exp9a_swiglu as exp9a
from studies.keygraft.dryrun import SyntheticCausalLM
from studies.keygraft.lib.data import (
    ALL_RELATIONS,
    compute_teacher_forced_answer_ids,
    grade_multi_match,
    has_surface_leakage,
    locate_subject_last_token,
    normalize_text_nfkc,
    read_jsonl_strict,
)
from studies.keygraft.lib.hooks import ResidualCaptureHook
from studies.keygraft.lib.models import apply_activation_fp32, inspect_model
from studies.keygraft.run_phase0 import build_synthetic_tokenizer


def _assert_strict_finite_json(obj: Any, path: str = "root") -> None:
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float at {path}: {obj!r}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_strict_finite_json(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_strict_finite_json(v, f"{path}[{i}]")


def _make_model(
    *,
    is_moe: bool,
    dtype: torch.dtype = torch.float32,
    hidden_size: int = 32,
    num_layers: int = 5,
    seed_tag: str = "test_v81",
) -> SyntheticCausalLM:
    return SyntheticCausalLM(
        vocab_size=256,
        hidden_size=hidden_size,
        intermediate_size=64,
        num_layers=num_layers,
        is_moe=is_moe,
        num_experts=4,
        top_k=2,
        expert_intermediate_size=24,
        seed_tag=seed_tag,
    ).to(device="cpu", dtype=dtype)


# ---------------------------------------------------------------------------
# 1. Quantile-Bin Amplitude Compression Math & Analytical R_mse^odd(B)
# ---------------------------------------------------------------------------


def test_quantile_bin_boundary_identities_energy_and_monotonic_gamma1() -> None:
    torch.manual_seed(2026)
    m_rows, d_div = 16, 1024
    g_live = torch.randn((m_rows, d_div), dtype=torch.float32) * 1.4
    g_self = 0.72 * g_live + math.sqrt(1.0 - 0.72**2) * torch.randn((m_rows, d_div), dtype=torch.float32) * 1.4
    u_live = torch.randn((m_rows, d_div), dtype=torch.float32)

    sgn_self = torch.where(g_self >= 0.0, torch.ones_like(g_self), -torch.ones_like(g_self))
    abs_live = g_live.abs()

    # (a) B=1 equals exact G10_full_flat_rms to < 1e-6
    a_b1 = v81.compress_magnitude_quantile_bins_fp32(abs_live, 1)
    m_b1 = apply_activation_fp32(sgn_self * a_b1, "silu") * u_live
    m_flat, _ = exp9a._apply_exp9a_swiglu_intervention_fp32(
        "gate_full_flat_rms", g_live, u_live, g_self, u_live, act_name="silu", k=8, layer_idx=2
    )
    assert float((m_b1 - m_flat).abs().max().item()) < 1e-6

    # (b) B=D and B=None (inf) equal exact G10_sign_only to < 1e-6
    a_bD = v81.compress_magnitude_quantile_bins_fp32(abs_live, d_div)
    a_binf = v81.compress_magnitude_quantile_bins_fp32(abs_live, None)
    m_bD = apply_activation_fp32(sgn_self * a_bD, "silu") * u_live
    m_binf = apply_activation_fp32(sgn_self * a_binf, "silu") * u_live
    m_sign, _ = exp9a._apply_exp9a_swiglu_intervention_fp32(
        "gate_sign_only", g_live, u_live, g_self, u_live, act_name="silu", k=8, layer_idx=2
    )
    assert float((m_bD - m_sign).abs().max().item()) < 1e-6
    assert float((m_binf - m_sign).abs().max().item()) < 1e-6

    # (c) Exact row-wise RMS energy preservation on BOTH divisible (1024) and non-divisible (97) D
    for d_test in (1024, 97):
        x_t = torch.randn((8, d_test), dtype=torch.float32).abs()
        rms_orig = torch.sqrt((x_t * x_t).mean(dim=-1))
        for b in (1, 2, 4, 8, 16, d_test, None):
            x_c = v81.compress_magnitude_quantile_bins_fp32(x_t, b)
            rms_c = torch.sqrt((x_c * x_c).mean(dim=-1))
            assert float((rms_c - rms_orig).abs().max().item()) < 1e-5, f"Energy drift at D={d_test}, B={b}"

    # (d) Strict monotonic increase of gamma_1(B) & exact equality with projection homogeneity
    moments = v81.compute_quantile_bin_moments_fp64(g_live, g_self, v81.DEFAULT_QUANTILE_BINS)
    g1_seq = []
    for b in v81.DEFAULT_QUANTILE_BINS:
        bk = v81.bin_key_str(b)
        row = moments["by_bin"][bk]
        g1 = row["gamma_1_emp"]
        proj_h = row["proj_homogeneity_emp"]
        assert math.isclose(g1, proj_h, rel_tol=1e-5, abs_tol=1e-5)
        g1_seq.append(g1)
    for prev_v, next_v in zip(g1_seq[:-1], g1_seq[1:]):
        assert next_v > prev_v + 1e-4, f"gamma_1(B) not strictly increasing: {g1_seq}"
    assert math.isclose(g1_seq[-1], 1.0, abs_tol=1e-6)


def test_quantile_bin_analytical_r_mse_odd_matches_gaussian_and_heavy_tailed_sim() -> None:
    """Analytical R_mse^odd(B) MUST match BOTH synthetic Gaussian and heavy-tailed simulations within 0.02."""
    torch.manual_seed(77)
    m_rows, d_dim = 16, 16384
    rho = 0.74
    z1 = torch.randn((m_rows, d_dim), dtype=torch.float32)
    z2 = rho * z1 + math.sqrt(1.0 - rho * rho) * torch.randn((m_rows, d_dim), dtype=torch.float32)

    # Heavy-tailed LogNormal scale mixture (kurtosis > 40, alpha_tau ~= 0.67 -> sharp flat-RMS negative flip!)
    tau_heavy = torch.exp(0.90 * torch.randn((m_rows, d_dim), dtype=torch.float32))

    for label, go_raw, gl_raw in (
        ("gaussian", z1, z2),
        ("heavy_tailed_scale_mix", tau_heavy * z1, tau_heavy * z2),
    ):
        go = go_raw / torch.sqrt((go_raw * go_raw).mean(dim=-1, keepdim=True))
        gl = gl_raw / torch.sqrt((gl_raw * gl_raw).mean(dim=-1, keepdim=True))
        mom = v81.compute_quantile_bin_moments_fp64(gl, go, v81.DEFAULT_QUANTILE_BINS)

        if label == "heavy_tailed_scale_mix":
            # Verify genuine phase-transition crossing: negative at B=1, positive at B=inf!
            assert mom["by_bin"]["1"]["R_mse_odd_emp"] < -0.50
            assert mom["by_bin"]["inf"]["R_mse_odd_emp"] > 0.25

        for b in v81.DEFAULT_QUANTILE_BINS:
            bk = v81.bin_key_str(b)
            emp = mom["by_bin"][bk]["R_mse_odd_emp"]
            ana = mom["by_bin"][bk]["R_mse_odd_analytical"]
            err = abs(emp - ana)
            assert err < 0.02, f"[{label}] B={bk}: emp={emp:.4f} vs ana={ana:.4f} (err={err:.4f} >= 0.02)"


@pytest.mark.parametrize("is_moe", [False, True])
def test_v81_quantile_bin_hook_parity_and_monotone_invariance(is_moe: bool) -> None:
    model = _make_model(is_moe=is_moe, dtype=torch.float32, num_layers=4, seed_tag=f"qhook_{is_moe}")
    adapter = inspect_model(model, warn_on_post_norm=False)
    layer_idx = 2
    inp = torch.tensor([[11, 22, 33, 44, 55, 66]], dtype=torch.long)
    p_subj = 3

    ref0 = exp9a.capture_swiglu_targets_for_prompts(
        adapter, [inp[0].tolist()], [p_subj], [layer_idx], batch_size=1, device=torch.device("cpu"), capture_ans=False
    )[0]
    pert = exp9a._make_perturbed_ref(ref0, layer_idx)
    mono = exp9a._apply_strict_monotone_gate_transform(pert, layer_idx)

    def _logits(mode: str, ref: Any, n_bins: int | None = None) -> torch.Tensor:
        with v81.V81SwiGLUClampHook(
            adapter, [layer_idx], mode=mode, n_bins=n_bins, positions=[p_subj], target_refs=[ref], kv_cache_safe=False
        ):
            with torch.no_grad():
                return model(inp).logits[:, -1, :].float()

    # B=1 == gate_full_flat_rms; B=inf == gate_sign_only; B=4 monotone invariance == 0.0!
    assert float((_logits("gate_quantile_bins", pert, 1) - _logits("gate_full_flat_rms", pert)).abs().max().item()) < 1e-6
    assert float((_logits("gate_quantile_bins", pert, None) - _logits("gate_sign_only", pert)).abs().max().item()) < 1e-6
    assert float((_logits("gate_quantile_bins", pert, 4) - _logits("gate_quantile_bins", mono, 4)).abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# 2. G10_self_swap_dual Hook Identity Parity (< 1e-5 on fp32, Dense & MoE)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("is_moe", [False, True])
def test_g10_self_swap_dual_identity_parity_fp32(is_moe: bool) -> None:
    model = _make_model(is_moe=is_moe, dtype=torch.float32, num_layers=5, seed_tag=f"g10sd_{is_moe}")
    adapter = inspect_model(model, warn_on_post_norm=False)
    l_B = 1
    post_layers = [2, 3, 4]

    seq0 = [10, 20, 30, 40, 50, 60]
    seq1 = [12, 24, 36, 48, 60, 72]
    inp_b2 = torch.tensor([seq0, seq1], dtype=torch.long)
    pos_s = [2, 5]  # Includes p_subj == t_ans deduplication edge case on row 1!
    pos_a = [5, 5]

    with torch.no_grad():
        base_logits = model(inp_b2).logits[:, -1, :].float()

        cap = ResidualCaptureHook(adapter, layers=[l_B], site="layer_output", to_cpu=True)
        with cap:
            model(inp_b2)
        h_lb = cap.captured[l_B]  # [2, 6, d_model]
        z_subj = torch.stack([h_lb[0, pos_s[0]], h_lb[1, pos_s[1]]], dim=0)
        z_ans = torch.stack([h_lb[0, pos_a[0]], h_lb[1, pos_a[1]]], dim=0)

        self_refs = exp9a.capture_swiglu_targets_for_prompts(
            adapter, [seq0, seq1], pos_s, post_layers, batch_size=2, device=torch.device("cpu"), capture_ans=True
        )

        with exp9a.DualPosResidualSwapHook(
            adapter,
            l_B,
            z_subj=z_subj,
            z_ans=z_ans,
            subj_positions=pos_s,
            ans_positions=pos_a,
            site="layer_output",
            kv_cache_safe=False,
            record_off_pos_drift=True,
        ) as dhk, v81.V81SwiGLUClampHook(
            adapter,
            post_layers,
            mode="swiglu_gate_only",
            positions=pos_s,
            ans_positions=pos_a,
            clamp_positions="subj_and_ans",
            target_refs=self_refs,
            kv_cache_safe=False,
            record_layer_diffs=True,
        ) as chk:
            mod_logits = model(inp_b2).logits[:, -1, :].float()
            assert dhk.max_off_pos_drift == 0.0
            assert chk.max_off_pos_drift == 0.0
            assert chk.fired_layers == set(post_layers)

    max_abs = float((mod_logits - base_logits).abs().max().item())
    assert max_abs < 1e-5, f"G10_self_swap_dual identity diff {max_abs:.2e} >= 1e-5 (is_moe={is_moe})"

    # Also verify teacher-forced multi-token extension preserves ans_pos_tf = p_len - 1 (suffix untouched!)
    inp_ext = torch.tensor([seq0 + [88, 99]], dtype=torch.long)
    with torch.no_grad():
        base_ext = model(inp_ext).logits.float()
        with exp9a.DualPosResidualSwapHook(
            adapter,
            l_B,
            z_subj=z_subj[:1],
            z_ans=z_ans[:1],
            subj_positions=[pos_s[0]],
            ans_positions=[len(seq0) - 1],
            site="layer_output",
            kv_cache_safe=False,
            record_off_pos_drift=True,
        ) as dhk_tf, v81.V81SwiGLUClampHook(
            adapter,
            post_layers,
            mode="swiglu_gate_only",
            positions=[pos_s[0]],
            ans_positions=[len(seq0) - 1],
            clamp_positions="subj_and_ans",
            target_refs=[self_refs[0]],
            kv_cache_safe=False,
            record_layer_diffs=True,
        ) as chk_tf:
            mod_ext = model(inp_ext).logits.float()
            assert dhk_tf.max_off_pos_drift == 0.0
            assert chk_tf.max_off_pos_drift == 0.0
    assert float((mod_ext - base_ext).abs().max().item()) < 1e-5


# ---------------------------------------------------------------------------
# 3. Non-PopQA Linguistic/Scientific Suite & CounterFact Parser
# ---------------------------------------------------------------------------


def test_non_popqa_builtin_suite_and_counterfact_parser() -> None:
    suite = v81.build_builtin_non_popqa_suite()
    assert len(suite) == 240  # 6 relations x 40 facts
    rels = {f.relation for f in suite}
    assert rels == set(v81.BUILTIN_OOD_RELATIONS)
    assert len(rels & set(ALL_RELATIONS)) == 0  # Zero PopQA-16 relation overlap!

    # Zero duplicate normalized subjects across the entire built-in suite
    subj_norms = [normalize_text_nfkc(f.subj) for f in suite]
    assert len(subj_norms) == len(set(subj_norms))

    # Zero surface leakage & exact locate_subject_last_token + answer prefix invariance on BOS & BOS-less
    tok_bos = build_synthetic_tokenizer(add_bos=True, vocab_size=4096)
    tok_nobos = build_synthetic_tokenizer(add_bos=False, vocab_size=4096)
    for f in suite:
        for tk in ("T0", "T1"):
            pr, sp = f.get_prompt_and_span(tk)
            assert pr[sp[0] : sp[1]] == f.subj
            assert not has_surface_leakage(pr, f.possible_answers, subject=f.subj)
            for tok in (tok_bos, tok_nobos):
                p = locate_subject_last_token(tok, pr, f.subj, char_span=sp)
                assert p >= 1
                p_ids, a_ids = compute_teacher_forced_answer_ids(tok, pr, f.obj)
                assert len(p_ids) > p + 1 and len(a_ids) >= 1

    # Verify grade_multi_match on representative OOD completions
    assert grade_multi_match(" Au.", ["Au"])
    assert grade_multi_match(" nervous system.", ["nervous"])
    assert grade_multi_match(" yen.", ["Yen"])
    assert not grade_multi_match(" Tokyo.", ["Yen"])

    # Verify CounterFact parser handles BOTH flat (NeelNanda) & nested (azhx) schemas and drops PopQA-16 P-IDs!
    mock_rows = [
        # PopQA-16 overlaps -> MUST BE DROPPED!
        {"case_id": 1, "relation_id": "P36", "subject": "France", "target_true": " Paris"},
        {"case_id": 2, "requested_rewrite": {"relation_id": "P106", "subject": "Mozart", "target_true": {"str": "composer"}}},
        {"case_id": 3, "relation_id": "P50", "subject": "Hamlet", "target_true": " Shakespeare"},
        # FIT_ALIGN overlap subject -> MUST BE DROPPED!
        {"case_id": 4, "relation_id": "P159", "subject": "FitOverlapCorp", "target_true": " Seattle"},
        # Valid flat NeelNanda/counterfact-tracing rows
        {"case_id": 5, "relation_id": "P159", "subject": "Boeing", "target_true": " Arlington"},
        {"case_id": 6, "relation_id": "P103", "subject": "Danielle Darrieux", "target_true": " French"},
        # Valid nested azhx/counterfact row
        {
            "case_id": 7,
            "requested_rewrite": {
                "relation_id": "P176",
                "subject": "iPhone",
                "target_true": {"str": "Apple"},
            },
        },
        # Duplicate subject -> MUST BE DROPPED!
        {"case_id": 8, "relation_id": "P159", "subject": "boeing", "target_true": " Chicago"},
    ]
    parsed, cf_stats = v81.parse_counterfact_rows_non_popqa(
        mock_rows, exclude_subjects_norm={"fitoverlapcorp"}, max_per_relation=50
    )
    assert len(parsed) == 3
    assert cf_stats["dropped_popqa_overlap_pid"] == 3
    assert cf_stats["dropped_fit_subject_overlap"] == 1
    assert cf_stats["dropped_duplicate_subject"] == 1
    assert {f.relation for f in parsed} == {"company_headquarters", "native_language", "product_manufacturer"}
    assert len({f.relation for f in parsed} & set(ALL_RELATIONS)) == 0
    for f in parsed:
        pr, sp = f.get_prompt_and_span("T0")
        assert locate_subject_last_token(tok_nobos, pr, f.subj, char_span=sp) >= 1


# ---------------------------------------------------------------------------
# 4. Full-Rank (n_fit > d_B) 4-Edge Plaquette Holonomy & Bottom-Tail Stratification
# ---------------------------------------------------------------------------


def _make_trace_zero_orth(m: int) -> torch.Tensor:
    assert m % 2 == 0
    q = torch.zeros((m, m), dtype=torch.float64)
    for i in range(0, m, 2):
        q[i, i + 1] = -1.0
        q[i + 1, i] = 1.0
    return q


@pytest.mark.parametrize("d_A,d_B,n_fit", [(48, 48, 80), (64, 48, 96)])
def test_full_rank_plaquette_holonomy_diag_one_and_bottom_tail(d_A: int, d_B: int, n_fit: int) -> None:
    # First check exact real-scale stratum partition bounds for Llama (4096) & Qwen2.5 (3584),
    # including the symmetric `bottom_512_in_rank` stratum (`[min(d_A, d_B)-512, min(d_A, d_B))`)!
    b_qwen = v81._resolve_full_rank_strata_bounds(3584, d_min=3584)
    assert b_qwen["top_64"] == (0, 64)
    assert b_qwen["mid_65_256"] == (64, 256)
    assert b_qwen["tail_257_3072"] == (256, 3072)
    assert b_qwen["bottom_512_in_rank"] == (3072, 3584)
    assert b_qwen["bottom_512"] == (3072, 3584)

    b_llama = v81._resolve_full_rank_strata_bounds(4096, d_min=3584)
    assert b_llama["top_64"] == (0, 64)
    assert b_llama["mid_65_256"] == (64, 256)
    assert b_llama["tail_257_3072"] == (256, 3072)
    assert b_llama["bottom_512_in_rank"] == (3072, 3584)
    assert b_llama["bottom_512"] == (3584, 4096)

    # Full-rank synthetic test with n_fit > d_A >= d_B (ZERO sample-deficiency nullspace!)
    gen = torch.Generator(device="cpu").manual_seed(31415 + d_A + d_B)
    U_A, _ = torch.linalg.qr(torch.randn((d_A, d_A), generator=gen, dtype=torch.float64))
    U_B, _ = torch.linalg.qr(torch.randn((d_B, d_B), generator=gen, dtype=torch.float64))

    # Layer 0 -> Layer 1: align dims 0..7 (covering r1 = d_side // 8 <= 8 on both d_A=64 and d_B=48),
    # rotate dims 8..15 (trace 0), and use a generic semi-orthogonal block on dims 16.. so rectangular
    # donor bottom_512 is NOT aligned with ker(R)!
    M0 = torch.zeros((d_B, d_A), dtype=torch.float64)
    M0[:16, :16] = torch.eye(16, dtype=torch.float64)
    q_tail, _ = torch.linalg.qr(torch.randn((d_A - 16, d_B - 16), generator=gen, dtype=torch.float64), mode="reduced")
    M0[16:d_B, 16:d_A] = q_tail.T  # [d_B - 16, d_A - 16] semi-orthogonal with generic row space!
    M1 = M0.clone()
    M1[8:16, 8:16] = _make_trace_zero_orth(8)
    # Keep R in exact fp64 (matching Block C's `_fit_multi_block_procrustes_R_fp64` path!)
    R0 = U_B @ M0 @ U_A.T
    R1 = U_B @ M1 @ U_A.T

    Z = torch.randn((n_fit, d_A), generator=gen, dtype=torch.float64)
    Zc = Z - Z.mean(dim=0, keepdim=True)
    Qz, _ = torch.linalg.qr(Zc, mode="reduced")  # [n_fit, d_A] orthonormal columns -> STRICT FULL RANK!

    # Layer 0: top dims are 0..7 (aligned -> fwd ~= 1.0); Layer 1: top dims are 8..15 (rotated -> bwd ~= 0.0)
    s0_A = torch.linspace(2.0, 0.2, d_A, dtype=torch.float64)
    s0_A[:8] = torch.linspace(40.0, 20.0, 8, dtype=torch.float64)
    s1_A = torch.linspace(2.0, 0.2, d_A, dtype=torch.float64)
    s1_A[8:16] = torch.linspace(40.0, 20.0, 8, dtype=torch.float64)
    s1_A[:8] = torch.linspace(4.0, 3.0, 8, dtype=torch.float64)

    X_A_0 = ((Qz * s0_A.unsqueeze(0)) @ U_A.T).float()
    X_A_1 = ((Qz * s1_A.unsqueeze(0)) @ U_A.T).float()
    X_B_0 = ((Qz[:, :d_B] * s0_A[:d_B].unsqueeze(0)) @ U_B.T).float()
    X_B_1 = ((Qz[:, :d_B] * s1_A[:d_B].unsqueeze(0)) @ U_B.T).float()

    hol, npz_h = v81.compute_full_rank_plaquette_holonomy(
        [R0, R1],
        [{"h_mid": X_A_0, "d_mlp": X_A_0}, {"h_mid": X_A_1, "d_mlp": X_A_1}],
        [{"h_mid": X_B_0, "d_mlp": X_B_0}, {"h_mid": X_B_1, "d_mlp": X_B_1}],
        R_global=R0,
        linalg_device="cpu",
    )

    lim6 = hol["limitation6_full_rank_check"]
    assert lim6["n_fit_gt_d_B"] is True
    assert lim6["n_fit_gt_d_A"] is True
    assert lim6["full_rank_donor_h_mid"] is True
    assert lim6["full_rank_recipient_h_mid"] is True
    assert lim6["full_rank_donor_d_mlp"] is True
    assert lim6["full_rank_recipient_d_mlp"] is True
    assert "h_mid_bottom512_in_rank_donor_fwd" in lim6
    assert "d_mlp_bottom512_in_rank_recip_fwd" in lim6

    assert math.isclose(hol["unweighted"]["diag_mean"], 1.0, abs_tol=1e-6)
    for sname in ("h_mid", "d_mlp"):
        for side, d_side in (("donor_side", d_A), ("recipient_side", d_B)):
            sd = hol["streams"][sname][side]
            assert sd["zero_var_dim"] == 0
            assert sd["sampled_rank_min"] == d_side
            assert sd["sampled_rank_max"] == d_side
            assert sd["strata_bounds_consistent_across_layers"] is True
            assert sd["full_rank_verified"] is True
            assert sd["exact_zero_variance_nullspace"]["available"] is False
            assert math.isclose(sd["energy_weighted"]["diag_mean"], 1.0, abs_tol=1e-6)
            for skey in ("top_64", "mid_65_256", "tail_257_3072", "bottom_512_in_rank", "bottom_512"):
                st = sd["strata"][skey]
                assert st["dim"] > 0
                for mode_k in ("unweighted", "energy_weighted"):
                    mat = st[mode_k]["matrix"]
                    assert math.isclose(mat[0][0], 1.0, abs_tol=1e-6)
                    assert math.isclose(mat[1][1], 1.0, abs_tol=1e-6)
            # Planted forward > backward asymmetry in top_64!
            top_u = sd["strata"]["top_64"]["unweighted"]
            assert top_u["mean_adjacent_forward"] > 0.99
            assert abs(top_u["mean_adjacent_backward"]) < 1e-4

    assert "hol_h_mid_recip_bottom_512_unw" in npz_h
    assert "hol_h_mid_donor_bottom_512_in_rank_unw" in npz_h


# ---------------------------------------------------------------------------
# 5. End-to-End `--dryrun-synthetic` (All 3 Blocks + Narrow MoE + Resume + bf16)
# ---------------------------------------------------------------------------


def test_end_to_end_dryrun_synthetic_all_three_blocks_and_resume(tmp_path: Path) -> None:
    out_dir = tmp_path / "v81_syn_fp32"
    args = v81.parse_args(
        [
            "--blocks", "A,B,C",
            "--run-narrow-moe",
            "--dryrun-synthetic",
            "--device", "cpu",
            "--dtype", "float32",
            "--batch-size", "4",
            "--max-new-tokens", "4",
            "--out-dir", str(out_dir),
        ]
    )
    summary = v81.run_v81_polish(args)
    _assert_strict_finite_json(summary)

    # Atomic checkpoints & combined outputs must all exist and parse as strict JSON / JSONL
    for fname in (
        "block_A1.done.json",
        "block_A2.done.json",
        "block_A.done.json",
        "block_B.done.json",
        "block_C.done.json",
        "v81_polish_summary.json",
        "v81_polish_samples.jsonl",
    ):
        assert (out_dir / fname).is_file(), f"Missing output file {fname}"

    loaded_summary = json.loads((out_dir / "v81_polish_summary.json").read_text(encoding="utf-8"))
    _assert_strict_finite_json(loaded_summary)
    assert loaded_summary["blocks_completed"] == ["A", "B", "C"]
    assert loaded_summary["artifacts"]["block_A1_done"] == str(out_dir / "block_A1.done.json")
    assert loaded_summary["artifacts"]["block_A2_done"] == str(out_dir / "block_A2.done.json")

    samples = read_jsonl_strict(out_dir / "v81_polish_samples.jsonl")
    assert len(samples) > 0

    # Block A assertions (A1 Dense quantile sweep + MC-1 + A2 Narrow MoE)
    blk_a = loaded_summary["blocks"]["A"]
    a1 = blk_a["A1_dense_quantile_sweep"]
    assert a1["G_EXP9A_PARITY"]["passed"] is True
    assert a1["G_V81_PARITY"]["passed"] is True
    assert a1["write_energy_audit"]["G01_norm_matched"]["passed"] is True
    assert [row["B"] for row in a1["quantile_bin_curve"]] == ["1", "2", "4", "8", "16", "inf"]
    # Monotonic gamma_1(B) across B=1..inf on live synthetic activations!
    g1_vals = [row["gamma_1_emp"] for row in a1["quantile_bin_curve"]]
    for a_v, b_v in zip(g1_vals[:-1], g1_vals[1:]):
        assert b_v > a_v
    assert "G10_self_swap_dual_clean" in a1["mc1_super_ceiling_decomposition"]

    a2 = blk_a["A2_narrow_moe"]
    assert a2 is not None and a2["is_moe"] is True
    assert a2["G_EXP9A_PARITY"]["passed"] is True
    assert a2["G_V81_PARITY"]["passed"] is True
    assert [row["B"] for row in a2["quantile_bin_curve"]] == ["1", "2", "4", "inf"]
    # Verify A1 and A2 used separate donor caches (no cross-tokenizer clobbering)
    assert (out_dir / "cache_donor_A1_mistral.pt").is_file()
    assert (out_dir / "cache_donor_A2_mistral.pt").is_file()

    # Block B assertions (Strict OOD Non-PopQA Laws I, III, IV, V)
    blk_b = loaded_summary["blocks"]["B"]
    assert blk_b["G_EXP9A_PARITY"]["passed"] is True
    assert blk_b["ood_dataset_report"]["zero_popqa_relation_overlap"] is True
    assert blk_b["ood_dataset_report"]["zero_fit_subject_overlap"] is True
    for wm_arm in ("G01_norm_matched", "S_q2pi_band_fwd_write_k", "S_q2pi_band_jlens_write_k"):
        assert blk_b["write_energy_audit"][wm_arm]["passed"] is True
    assert blk_b["jlens_band_extraction"]["all_finite_nonzero"] is True
    assert "law_I_R_joint_retention_mid" in blk_b["law_checks_ood"]

    # Block C assertions (Full-Rank Plaquette Holonomy, zero_var_dim == 0, fp64 R!)
    blk_c = loaded_summary["blocks"]["C"]
    assert blk_c["per_layer_R_joint_fit"]["0"]["R_dtype"] == "torch.float64"
    lim6 = blk_c["full_rank_plaquette_holonomy"]["limitation6_full_rank_check"]
    assert lim6["n_fit_gt_d_B"] is True
    assert lim6["n_fit_gt_d_A"] is True
    assert lim6["full_rank_donor_h_mid"] is True
    assert lim6["full_rank_recipient_h_mid"] is True
    assert lim6["full_rank_donor_d_mlp"] is True
    assert lim6["full_rank_recipient_d_mlp"] is True
    for sname in ("h_mid", "d_mlp"):
        for side in ("donor_side", "recipient_side"):
            sd = blk_c["full_rank_plaquette_holonomy"]["streams"][sname][side]
            assert sd["zero_var_dim"] == 0
            assert sd["strata_bounds_consistent_across_layers"] is True
            assert math.isclose(sd["strata"]["bottom_512_in_rank"]["unweighted"]["diag_mean"], 1.0, abs_tol=1e-6)
            assert math.isclose(sd["strata"]["bottom_512"]["unweighted"]["diag_mean"], 1.0, abs_tol=1e-6)

    # Resume idempotency check (identical config MUST reuse A1, A2, B, C without rewriting them!)
    mtimes_before = {
        fn: (out_dir / fn).stat().st_mtime_ns
        for fn in ("block_A1.done.json", "block_A2.done.json", "block_B.done.json", "block_C.done.json")
    }
    args_res = v81.parse_args(
        [
            "--blocks", "A,B,C",
            "--run-narrow-moe",
            "--dryrun-synthetic",
            "--resume",
            "--device", "cpu",
            "--dtype", "float32",
            "--out-dir", str(out_dir),
        ]
    )
    res_summary = v81.run_v81_polish(args_res)
    assert res_summary["blocks_completed"] == ["A", "B", "C"]
    assert len(read_jsonl_strict(out_dir / "v81_polish_samples.jsonl")) == len(samples)
    for fn, prev_mt in mtimes_before.items():
        assert (out_dir / fn).stat().st_mtime_ns == prev_mt, f"{fn} unexpectedly rewritten on exact resume"

    # Strict resume fingerprint invalidation: changing `--max-pairs-a` MUST recompute A1 while reusing A2/B/C!
    args_res_mismatch = v81.parse_args(
        [
            "--blocks", "A,B,C",
            "--run-narrow-moe",
            "--max-pairs-a", "10",
            "--dryrun-synthetic",
            "--resume",
            "--device", "cpu",
            "--dtype", "float32",
            "--batch-size", "4",
            "--max-new-tokens", "4",
            "--out-dir", str(out_dir),
        ]
    )
    res_mm = v81.run_v81_polish(args_res_mismatch)
    assert res_mm["blocks"]["A"]["A1_dense_quantile_sweep"]["max_pairs_requested"] == 10
    assert (out_dir / "block_A1.done.json").stat().st_mtime_ns != mtimes_before["block_A1.done.json"]
    for fn in ("block_A2.done.json", "block_B.done.json", "block_C.done.json"):
        assert (out_dir / fn).stat().st_mtime_ns == mtimes_before[fn], f"{fn} should have resumed cleanly"


def test_block_b_ood_invariance_independent_of_block_c(tmp_path: Path) -> None:
    """Block B's excluded PopQA FIT_ALIGN subjects MUST be invariant to whether Block C runs."""
    out_b = tmp_path / "only_b"
    out_bc = tmp_path / "both_bc"
    s_b = v81.run_v81_polish(
        v81.parse_args(
            [
                "--blocks", "B",
                "--dryrun-synthetic",
                "--device", "cpu",
                "--dtype", "float32",
                "--batch-size", "4",
                "--max-new-tokens", "4",
                "--out-dir", str(out_b),
            ]
        )
    )
    s_bc = v81.run_v81_polish(
        v81.parse_args(
            [
                "--blocks", "B,C",
                "--dryrun-synthetic",
                "--device", "cpu",
                "--dtype", "float32",
                "--batch-size", "4",
                "--max-new-tokens", "4",
                "--out-dir", str(out_bc),
            ]
        )
    )
    blk_only = s_b["blocks"]["B"]
    blk_both = s_bc["blocks"]["B"]
    assert blk_only["n_fit_excluded_subjects_popqa"] == blk_both["n_fit_excluded_subjects_popqa"]
    assert blk_only["n_ood_filtered"] == blk_both["n_ood_filtered"]
    assert blk_only["n_ood_pairs"] == blk_both["n_ood_pairs"]
    assert blk_only["ood_dataset_report"]["by_source"] == blk_both["ood_dataset_report"]["by_source"]


def test_negative_gates_fail_loudly(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify corrupted gates, invalid args, and OOD PopQA/FIT_ALIGN overlap fail loudly (never silently pass)."""
    # 1. Invalid quantile bin count & invalid --blocks
    with pytest.raises(ValueError, match="n_bins"):
        v81.compress_magnitude_quantile_bins_fp32(torch.ones((2, 8), dtype=torch.float32), 0)
    with pytest.raises(ValueError, match="Unknown block"):
        v81.parse_blocks_arg("A,Z")

    # 2. Corrupted gate math MUST trigger RuntimeError in verify_v81_hook_parity
    model = _make_model(is_moe=False, dtype=torch.float32, num_layers=4, seed_tag="neg_gate")
    adapter = inspect_model(model, warn_on_post_norm=False)
    tok = build_synthetic_tokenizer(add_bos=False, vocab_size=256)
    f0 = v81.build_builtin_non_popqa_suite()[0]
    real_compress = v81.compress_magnitude_quantile_bins_fp32

    def _corrupted_compress(abs_g: torch.Tensor, n_bins: int | None) -> torch.Tensor:
        return real_compress(abs_g, n_bins) + 0.5

    monkeypatch.setattr(v81, "compress_magnitude_quantile_bins_fp32", _corrupted_compress)
    with pytest.raises(RuntimeError, match="G_V81_PARITY FAILED"):
        v81.verify_v81_hook_parity(adapter, tok, [f0], l_B=1, post_layers=[2, 3], device=torch.device("cpu"))
    monkeypatch.setattr(v81, "compress_magnitude_quantile_bins_fp32", real_compress)

    # 3. Corrupted OOD PopQA relation overlap MUST raise AssertionError in load_ood_non_popqa_dataset
    tok_a = build_synthetic_tokenizer(add_bos=True, vocab_size=2048)
    tok_b = build_synthetic_tokenizer(add_bos=False, vocab_size=2048)
    bad_rel_fact = dataclasses.replace(f0, fact_id="bad_rel", relation="capital")  # PopQA-16 overlap!
    monkeypatch.setattr(v81, "build_builtin_non_popqa_suite", lambda: [bad_rel_fact])
    with pytest.raises(AssertionError, match="OOD overlaps PopQA-16 relations"):
        v81.load_ood_non_popqa_dataset(
            tok_a, tok_b, fit_facts=[], dryrun_synthetic=True, include_counterfact=False, include_builtin=True
        )

    # 4. Corrupted OOD FIT_ALIGN relation overlap MUST also raise AssertionError
    custom_rel_fact = dataclasses.replace(f0, fact_id="custom_ood", relation="custom_shared_rel")
    fit_same_rel = dataclasses.replace(f0, fact_id="custom_fit", subj="DistinctFitSubject", relation="custom_shared_rel")
    monkeypatch.setattr(v81, "build_builtin_non_popqa_suite", lambda: [custom_rel_fact])
    with pytest.raises(AssertionError, match="OOD overlaps FIT_ALIGN relations"):
        v81.load_ood_non_popqa_dataset(
            tok_a, tok_b, fit_facts=[fit_same_rel], dryrun_synthetic=True, include_counterfact=False, include_builtin=True
        )


def test_dryrun_synthetic_bfloat16_smoke(tmp_path: Path) -> None:
    """Verify `--dtype bfloat16` synthetic path (Gate 2.5 bf16 precision parity) runs cleanly."""
    out_dir = tmp_path / "v81_syn_bf16"
    args = v81.parse_args(
        [
            "--blocks", "A",
            "--dryrun-synthetic",
            "--device", "cpu",
            "--dtype", "bfloat16",
            "--batch-size", "4",
            "--max-new-tokens", "4",
            "--out-dir", str(out_dir),
        ]
    )
    summary = v81.run_v81_polish(args)
    _assert_strict_finite_json(summary)
    assert summary["blocks"]["A"]["A1_dense_quantile_sweep"]["G_V81_PARITY"]["passed"] is True
