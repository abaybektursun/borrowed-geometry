"""Comprehensive CPU unit & end-to-end verification tests for Wave-3 Track A (`run_rosetta_v2.py`).

Covers every Track A invariant without touching cloud GPUs or downloading model weights:
  1. `mixed_60_20_20` corpus counts (>=40 code & >=40 math), strict zero overlap (exact, substring,
     8-word shingle) with 24-concept corpus + negative leak-detection checks + exact 60/20/20 ratios.
  2. FP64-rate-aware SVD routing (`resolve_rosetta_linalg_device`) & canonical target layer mapping
     (`Qwen2.5-7B -> [14,18]`, `OLMoE-64E -> [8,10]`, `Qwen3-128E -> [24,30]`).
  3. `rosetta_z_standardized` cleanly suppresses high-variance hub neurons on Dense (and MoE)
     where raw `rosetta_atlas_k8` gets fooled by raw magnitude.
  4. MoE expert-routing overlap (`top8_expert_jaccard`, `top1_expert_hit_rate`,
     `frac_ported_in_prose_hub_experts`) & `routed_hit_count` vs `hook_fired_count` separation.
  5. Exact identical-batch causal ablation & Gate-3 self-check (`empty_set_ablation_max_abs_diff == 0.0`)
     on Dense, `module_list` MoE (OLMoE-4.x style), AND `fused_3d` MoE (both `norm_topk_prob=True`
     Qwen3-MoE style and `norm_topk_prob=False` OLMoE-5.x style), PLUS full-ablation zero-write parity.
  6. Safe paired Wilcoxon signed-rank tests + bounded `pct_of_oracle_margin` (None when oracle <= 1e-3).
  7. End-to-end `--dryrun-synthetic` across Dense + `module_list` MoE + `fused_3d` MoE across BOTH
     `prose_only` and `mixed_60_20_20`, plus `--source-a-cache` roundtrip parity, asserting zero
     NaN/Inf (`allow_nan=False`), valid per-target atomic JSON/JSONL checkpoints, and schema parity.
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from studies.keygraft.lib.align import ProcrustesMap
from studies.keygraft.lib.models import inspect_model, sample_haar_orthogonal
from studies.wave2_probes.probe_rosetta_basis import CONCEPT_NAMES, build_24_concept_corpus
from studies.wave3_frontier.run_rosetta_v2 import (
    CAUSAL_ABLATION_METHODS,
    CODE_MATH_INVERTED_SUBSET,
    ROSETTA_V2_METHODS,
    ZeroAblateNeuronsHookV2,
    align_calibration_regime,
    assert_zero_corpus_overlap_v2,
    build_calibration_pools,
    build_canonical_padded_batches,
    build_generic_code_calibration_corpus,
    build_generic_math_calibration_corpus,
    build_synthetic_rosetta_models,
    compute_mean_next_token_logprob_from_batches,
    compute_moe_expert_overlap,
    compute_prose_hub_experts,
    eval_mlp_on_pre_mlp_residuals_fp32_v2,
    extract_mlp_spec_weights_fp32_v2,
    parse_args,
    resolve_rosetta_linalg_device,
    resolve_target_layers,
    run_gate3_empty_ablation_self_check,
    run_rosetta_v2,
    safe_wilcoxon_signed_rank,
    score_rosetta_v2_methods,
)


def _assert_no_nan_or_inf_recursive(obj: object, path: str = "root") -> None:
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float {obj!r} at {path}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_no_nan_or_inf_recursive(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _assert_no_nan_or_inf_recursive(v, f"{path}[{i}]")


# ---------------------------------------------------------------------------
# 1. Calibration Corpus Disjointness & Exact 60/20/20 Token Mix Ratios
# ---------------------------------------------------------------------------


def test_mixed_60_20_20_zero_overlap_and_token_ratios() -> None:
    corpus = build_24_concept_corpus(seed=42)
    code_passages = build_generic_code_calibration_corpus()
    math_passages = build_generic_math_calibration_corpus()

    assert len(code_passages) >= 40
    assert len(math_passages) >= 40
    # Ensure ample whitespace-delimited tokens (>= 1,000 each) so real BPE tokenizers easily hit 720
    code_words = sum(max(0, len(p.split()) - 1) for p in code_passages)
    math_words = sum(max(0, len(p.split()) - 1) for p in math_passages)
    assert code_words >= 1000, f"Code corpus too short ({code_words} words)"
    assert math_words >= 1000, f"Math corpus too short ({math_words} words)"

    cal = build_calibration_pools(
        regimes=("prose_only", "mixed_60_20_20"),
        n_fit=3600,
        dryrun_synthetic=True,
        seed=42,
        concept_corpus=corpus,
    )
    assert cal["overlap_report"]["passed"] is True
    assert set(cal["pools"].keys()) == {"prose", "code", "math"}

    # Verify exact 60/20/20 aligned token mix ratios at N_fit=1,000 and N_fit=3,000!
    _, tok_a, _, tok_b = build_synthetic_rosetta_models(
        device=torch.device("cpu"), dtype=torch.float32, target_mode="dense", seed=42
    )
    for n_fit in (200, 1000):
        al_mixed = align_calibration_regime(
            "mixed_60_20_20", cal["pools"], tok_a, tok_b, n_fit=n_fit
        )
        assert al_mixed["n_pairs"] == n_fit
        assert al_mixed["pool_counts"]["prose"] == int(round(0.60 * n_fit))
        assert al_mixed["pool_counts"]["code"] == int(round(0.20 * n_fit))
        assert al_mixed["pool_counts"]["math"] == n_fit - al_mixed["pool_counts"]["prose"] - al_mixed["pool_counts"]["code"]
        assert abs(al_mixed["pool_fracs"]["prose"] - 0.60) < 1e-6
        assert abs(al_mixed["pool_fracs"]["code"] - 0.20) < 1e-6
        assert abs(al_mixed["pool_fracs"]["math"] - 0.20) < 1e-6

    al_prose = align_calibration_regime("prose_only", cal["pools"], tok_a, tok_b, n_fit=400)
    assert al_prose["n_pairs"] == 400
    assert al_prose["pool_counts"] == {"prose": 400}
    assert al_prose["pool_fracs"] == {"prose": 1.0}


def test_zero_overlap_gate_catches_exact_substring_and_shingle_leaks() -> None:
    corpus = build_24_concept_corpus(seed=42)
    code_passages = build_generic_code_calibration_corpus()
    math_passages = build_generic_math_calibration_corpus()
    prose_passages = ["Clear winter streams wind quietly across granite valleys carved by ancient ice."]

    # Clean baseline passes
    res = assert_zero_corpus_overlap_v2(corpus, prose_passages, code_passages, math_passages)
    assert res["passed"] is True

    # 1. Exact duplicate leak
    leaked_exact = code_passages + [corpus["B_eval_texts"][0]]
    with pytest.raises(AssertionError, match="Exact corpus overlap"):
        assert_zero_corpus_overlap_v2(corpus, prose_passages, leaked_exact, math_passages)

    # 2. Substring containment leak
    b_snip = corpus["B_eval_texts"][100]
    leaked_sub = math_passages + [f"Prefix context here. {b_snip} Trailing context here."]
    with pytest.raises(AssertionError, match="Substring overlap"):
        assert_zero_corpus_overlap_v2(corpus, prose_passages, code_passages, leaked_sub)

    # 3. 8-word shingle leak (not full substring, but shares 8 consecutive normalized words!)
    words = corpus["A_discover_texts"][0].split()
    shingle_8 = " ".join(words[:9])
    leaked_shingle = prose_passages + [f"Totally unrelated intro text {shingle_8} completely different ending words."]
    with pytest.raises(AssertionError, match="shingle overlap"):
        assert_zero_corpus_overlap_v2(corpus, leaked_shingle, code_passages, math_passages)


# ---------------------------------------------------------------------------
# 2. FP64-Rate-Aware SVD Routing & Canonical Target Layer Resolution
# ---------------------------------------------------------------------------


def test_fp64_rate_aware_svd_routing_and_blas_threads() -> None:
    assert os.environ.get("OPENBLAS_NUM_THREADS") == "8"
    assert os.environ.get("OMP_NUM_THREADS") == "8"

    # Full-rate datacenter FP64 GPUs -> CUDA
    for gpu_name in (
        "NVIDIA A100-SXM4-80GB",
        "NVIDIA H100 80GB HBM3",
        "NVIDIA H200",
        "NVIDIA B200",
        "Tesla V100-SXM2-32GB",
    ):
        assert resolve_rosetta_linalg_device(gpu_name_override=gpu_name) == torch.device("cuda")

    # 1:64 workstation/inference FP64 GPUs & Apple MPS -> CPU
    for gpu_name in (
        "NVIDIA RTX PRO 6000 Blackwell Workstation Edition",
        "NVIDIA RTX A1000",
        "NVIDIA L4",
        "NVIDIA L40S",
        "Tesla T4",
        "NVIDIA GeForce RTX 4090",
    ):
        assert resolve_rosetta_linalg_device(gpu_name_override=gpu_name) == torch.device("cpu")

    assert resolve_rosetta_linalg_device(torch.device("cpu")) == torch.device("cpu")


def test_canonical_target_layers_auto_resolution() -> None:
    fake_28 = SimpleNamespace(n_layers=28)
    fake_16 = SimpleNamespace(n_layers=16)
    fake_48 = SimpleNamespace(n_layers=48)

    assert resolve_target_layers("Qwen/Qwen2.5-7B", fake_28, [16, 20], 32, "auto") == [14, 18]
    assert resolve_target_layers("allenai/OLMoE-1B-7B-0924", fake_16, [16, 20], 32, "auto") == [8, 10]
    assert resolve_target_layers("Qwen/Qwen3-30B-A3B", fake_48, [16, 20], 32, "auto") == [24, 30]
    assert resolve_target_layers("Qwen/Qwen2.5-7B", fake_28, [16, 20], 32, "10,22") == [10, 22]


# ---------------------------------------------------------------------------
# 3. `rosetta_z_standardized` Suppresses High-Variance Hub Neurons Cleanly
# ---------------------------------------------------------------------------


def test_rosetta_z_standardized_suppresses_high_variance_hub_neuron() -> None:
    """Verify `rosetta_z_standardized` rescues a clean concept neuron swamped by a high-variance hub neuron."""
    d_a, d_b, d_act = 16, 16, 4
    proc_map = ProcrustesMap(
        R=torch.eye(d_b, d_a, dtype=torch.float32),
        mu_A=torch.zeros(d_a),
        mu_B=torch.zeros(d_b),
        s_pk=1.0,
        s_pull=1.0,
        s_push=1.0,
        d_A=d_a,
        d_B=d_b,
        n_train=100,
        rank=d_a,
    )
    rand_R = sample_haar_orthogonal(d_b, d_a, seed=123)

    # 8 prototypes activating dim 0 = +2.5 consistently (with small orthogonal diversity on dims 4..11)
    protos = torch.zeros((8, d_a), dtype=torch.float32)
    protos[:, 0] = 2.5
    for i in range(8):
        protos[i, 4 + i] = 0.2

    w_gate = torch.zeros((d_act, d_b), dtype=torch.float32)
    w_up = torch.zeros((d_act, d_b), dtype=torch.float32)
    w_down = torch.zeros((d_b, d_act), dtype=torch.float32)

    # Neuron 0 (TRUE CLEAN CONCEPT NEURON): moderate activation (~2.0), tiny background std (0.15), aligned w_down
    w_gate[0, 0] = 1.5
    w_up[0, 0] = 1.5
    w_down[12, 0] = 1.0

    # Neuron 1 (HIGH-VARIANCE HUB NEURON): HUGE raw activation (~12.0 > 2.0!), HUGE background std (6.0), aligned w_down
    w_gate[1, 0] = 3.5
    w_up[1, 0] = 3.5
    w_down[12, 1] = 1.0

    # Neuron 2 (DEAD NEURON): near-zero activation, std_bg=0 -> clamp_min(1e-2) prevents division blowup
    w_gate[2, 1] = 0.01
    w_up[2, 1] = 0.01
    w_down[12, 2] = 1.0

    # Neuron 3 (ANTI-ALIGNED): same cone as clean neuron, anti-aligned w_down (-e_12)
    w_gate[3, 0] = 1.5
    w_up[3, 0] = 1.5
    w_down[12, 3] = -1.0

    b_weights = {
        "kind": "dense",
        "d_model": d_b,
        "d_total": d_act,
        "act_name": "silu",
        "norm_w": torch.ones(d_b),
        "norm_eps": 1e-6,
        "W_gate": w_gate,
        "W_up": w_up,
        "W_down": w_down,
        "W_gate_eff": w_gate,
    }

    mu_bg = torch.zeros(d_act)
    std_bg = torch.tensor([0.15, 6.0, 0.0, 0.15], dtype=torch.float32)

    w_down_a = torch.zeros(d_a)
    w_down_a[12] = 1.0
    w_gate_a = torch.zeros(d_a)
    w_gate_a[0] = 1.0

    scores = score_rosetta_v2_methods(
        prototypes_A=protos,
        w_down_A_unit=w_down_a,
        w_gate_eff_A_unit=w_gate_a,
        anchor_neutral_act_A=torch.randn(32),
        proc_map=proc_map,
        rand_R=rand_R,
        b_weights=b_weights,
        b_neutral_mean=mu_bg,
        b_neutral_std=std_bg,
        b_neutral_acts_centered_norm=F.normalize(torch.randn(32, d_act), dim=0),
        b_w_down_unit=F.normalize(w_down, dim=0, eps=1e-12),
        b_w_gate_eff_unit=F.normalize(w_gate, dim=-1, eps=1e-12),
    )

    # Raw `rosetta_atlas_k8` gets swamped by the high-variance hub Neuron 1!
    assert int(torch.argmax(scores["rosetta_atlas_k8"]).item()) == 1

    # Standardized `rosetta_z_standardized` cleanly suppresses Hub Neuron 1 and picks Clean Neuron 0 #1!
    s_z = scores["rosetta_z_standardized"]
    assert int(torch.argmax(s_z).item()) == 0
    assert float(s_z[0]) > 3.0 * float(s_z[1])
    assert float(s_z[2]) < 1e-4  # dead neuron safely clamped at 1e-2
    assert float(s_z[3]) < 1e-5  # anti-aligned write still rejected
    assert torch.isfinite(s_z).all()


# ---------------------------------------------------------------------------
# 4. Exact Identical-Batch Causal Ablation & Gate-3 Self-Check (Dense + ModuleList MoE + Fused-3D MoE)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "target_mode",
    ["dense", "moe_modulelist", "moe_fused3d", "moe_fused3d_unnorm"],
)
def test_identical_batch_causal_ablation_and_gate3_zero_diff(target_mode: str) -> None:
    """Verify Gate-3 `empty_set_ablation_max_abs_diff == 0.0`, full ablation parity, and `routed_hit_count`."""
    _, _, model_b, tok_b = build_synthetic_rosetta_models(
        device=torch.device("cpu"), dtype=torch.float32, target_mode=target_mode, seed=19
    )
    adapter_b = inspect_model(model_b, warn_on_post_norm=False)
    layer_idx = 4
    w_b = extract_mlp_spec_weights_fp32_v2(adapter_b, layer_idx, device="cpu")

    if target_mode == "moe_fused3d_unnorm":
        assert w_b["norm_topk_prob"] is False
        assert w_b["experts_format"] == "fused_3d"
    elif target_mode == "moe_fused3d":
        assert w_b["norm_topk_prob"] is True
        assert w_b["experts_format"] == "fused_3d"
    elif target_mode == "moe_modulelist":
        assert w_b["experts_format"] == "module_list"
    else:
        assert w_b["kind"] == "dense"

    texts = [
        "The wooden footbridge crosses a shallow river near alpine meadows.",
        "SELECT id, title FROM archive_items WHERE active = 1;",
        "Factor x^2 - 9 into (x - 3)(x + 3) over the real numbers.",
        "Short text.",
    ]
    batches = build_canonical_padded_batches(tok_b, texts, device=torch.device("cpu"), batch_size=4)
    clean_lps = compute_mean_next_token_logprob_from_batches(model_b, batches, hook=None)

    # 1. Gate-3 runtime self-check: empty-set ablation on IDENTICAL batch must have exact 0.0 diff!
    g3 = run_gate3_empty_ablation_self_check(
        model_b, adapter_b, layer_idx, batches, b_weights=w_b, clean_lps=clean_lps, tol=1e-5
    )
    assert g3["passed"] is True
    assert g3["max_abs_diff"] == 0.0
    assert g3["hook_fired_count"] == len(batches)
    assert g3["routed_hit_count"] == 0

    # 2. Non-empty partial ablation alters log-probs cleanly & tracks `routed_hit_count` > 0!
    ablate_half = torch.arange(0, w_b["d_total"], 2, dtype=torch.long)
    hook_half = ZeroAblateNeuronsHookV2(adapter_b, layer_idx, ablate_half, mlp_weights=w_b, require_fired=True)
    abl_lps = compute_mean_next_token_logprob_from_batches(model_b, batches, hook=hook_half)
    assert hook_half.fired_count == len(batches)
    assert hook_half.routed_hit_count > 0
    assert max(abs(a - b) for a, b in zip(clean_lps, abl_lps)) > 1e-5

    # 3. Full-set ablation (all `d_total` neurons) must match zeroing the MLP/MoE block output EXACTLY!
    all_idx = torch.arange(0, w_b["d_total"], dtype=torch.long)
    hook_all = ZeroAblateNeuronsHookV2(adapter_b, layer_idx, all_idx, mlp_weights=w_b, require_fired=True)
    full_abl_lps = compute_mean_next_token_logprob_from_batches(model_b, batches, hook=hook_all)

    spec = adapter_b.get_layer(layer_idx)
    zero_handle = spec.mlp_block.register_forward_hook(lambda mod, inp, out: torch.zeros_like(out))
    try:
        ref_zero_lps = compute_mean_next_token_logprob_from_batches(model_b, batches, hook=None)
    finally:
        zero_handle.remove()

    max_full_err = max(abs(a - b) for a, b in zip(full_abl_lps, ref_zero_lps))
    assert max_full_err < 1e-5, f"Full-ablation parity failed for {target_mode}: err={max_full_err:.3e}"

    # 4. Verify `eval_mlp_on_pre_mlp_residuals_fp32_v2` write output matches `mlp_block(norm(h))` bit-exact!
    h_rand = torch.randn(6, w_b["d_model"], dtype=torch.float32)
    acts_v2 = eval_mlp_on_pre_mlp_residuals_fp32_v2(w_b, h_rand)
    write_v2 = acts_v2 @ w_b["W_down"].transpose(0, 1)
    with torch.no_grad():
        u_ref = spec.pre_mlp_norm(h_rand.unsqueeze(0))
        write_ref = spec.mlp_block(u_ref).squeeze(0)
    assert float((write_v2 - write_ref).abs().max().item()) < 1e-5

    # 5. Clean hook removal: post-hook forward matches original clean_lps bit-for-bit!
    post_lps = compute_mean_next_token_logprob_from_batches(model_b, batches, hook=None)
    assert max(abs(a - b) for a, b in zip(clean_lps, post_lps)) == 0.0


def test_moe_unrouted_expert_ablation_tracks_fired_vs_routed_hits_separately() -> None:
    """When an ablated MoE expert receives 0 routed tokens, `fired_count > 0` and `routed_hit_count == 0`."""
    for target_mode in ("moe_modulelist", "moe_fused3d"):
        _, _, model_b, tok_b = build_synthetic_rosetta_models(
            device=torch.device("cpu"), dtype=torch.float32, target_mode=target_mode, seed=7
        )
        adapter_b = inspect_model(model_b, warn_on_post_norm=False)
        layer_idx = 3
        spec = adapter_b.get_layer(layer_idx)
        # Force expert 7 to never be routed (no-bias router: make paired +/- directions on experts 0..3
        # so at least 2 experts always have strictly positive logits while expert 7 stays identically 0.0).
        with torch.no_grad():
            spec.router.weight.zero_()
            d_m = spec.router.weight.shape[1]
            v = torch.linspace(1.0, 2.0, d_m)
            spec.router.weight[0].copy_(10.0 * v)
            spec.router.weight[1].copy_(-10.0 * v)
            spec.router.weight[2].copy_(5.0 * v)
            spec.router.weight[3].copy_(-5.0 * v)
            # Expert 7 weight stays 0.0 -> logit == 0.0, always strictly below top-2 (> 0)!

        w_b = extract_mlp_spec_weights_fp32_v2(adapter_b, layer_idx, device="cpu")
        d_exp = int(w_b["d_exp"])
        # Ablate neurons ONLY in never-routed Expert 7
        exp7_neurons = list(range(7 * d_exp, 7 * d_exp + 4))
        batches = build_canonical_padded_batches(
            tok_b, ["Simple deterministic sentence for routing check."], device=torch.device("cpu"), batch_size=2
        )
        clean_lps = compute_mean_next_token_logprob_from_batches(model_b, batches, hook=None)
        hook = ZeroAblateNeuronsHookV2(adapter_b, layer_idx, exp7_neurons, mlp_weights=w_b, require_fired=True)
        abl_lps = compute_mean_next_token_logprob_from_batches(model_b, batches, hook=hook)

        assert hook.fired_count == 1
        assert hook.routed_hit_count == 0
        assert max(abs(a - b) for a, b in zip(clean_lps, abl_lps)) == 0.0


@pytest.mark.parametrize(
    "target_mode",
    ["dense", "moe_modulelist", "moe_fused3d", "moe_fused3d_unnorm"],
)
def test_bf16_identical_batch_gate3_empty_ablation_zero_diff(target_mode: str) -> None:
    """Verify Gate-3 identical-batch empty-ablation check holds in bfloat16 (`max_abs_diff <= 1e-5`, exact 0.0!)."""
    _, _, model_b, tok_b = build_synthetic_rosetta_models(
        device=torch.device("cpu"), dtype=torch.bfloat16, target_mode=target_mode, seed=23
    )
    adapter_b = inspect_model(model_b, warn_on_post_norm=False)
    w_b = extract_mlp_spec_weights_fp32_v2(adapter_b, 4, device="cpu")
    texts = [
        "Alluvial valleys gather silt deposited along broad river terraces.",
        "SELECT route_id, COUNT(*) FROM transit_legs GROUP BY route_id;",
        "Factor x^2 - 16 = (x - 4)(x + 4).",
    ]
    batches = build_canonical_padded_batches(tok_b, texts, device=torch.device("cpu"), batch_size=3)
    g3 = run_gate3_empty_ablation_self_check(model_b, adapter_b, 4, batches, b_weights=w_b, tol=1e-5)
    assert g3["passed"] is True
    assert g3["max_abs_diff"] == 0.0
    assert g3["routed_hit_count"] == 0


def test_rosetta_z_standardized_moe_unrouted_masking_and_hub_suppression() -> None:
    """Verify `rosetta_z_standardized` masks unrouted MoE experts and suppresses high-std hubs inside routed experts."""
    d_a, d_b = 16, 16
    n_exp, d_exp = 2, 3
    d_total = n_exp * d_exp
    proc_map = ProcrustesMap(
        R=torch.eye(d_b, d_a, dtype=torch.float32),
        mu_A=torch.zeros(d_a),
        mu_B=torch.zeros(d_b),
        s_pk=1.0,
        s_pull=1.0,
        s_push=1.0,
        d_A=d_a,
        d_B=d_b,
        n_train=100,
        rank=d_a,
    )
    rand_R = sample_haar_orthogonal(d_b, d_a, seed=321)

    # 8 prototypes: 5 route to Expert 0 (dim 0), 3 route to Expert 1 (dim 1)
    protos = torch.zeros((8, d_a), dtype=torch.float32)
    protos[:5, 0] = 3.0
    protos[5:, 1] = 3.0
    for i in range(8):
        protos[i, 4 + i] = 0.2

    router_w = torch.zeros((n_exp, d_b), dtype=torch.float32)
    router_w[0, 0] = 5.0
    router_w[1, 1] = 5.0

    w_gate_e = torch.zeros((n_exp, d_exp, d_b), dtype=torch.float32)
    w_up_e = torch.zeros((n_exp, d_exp, d_b), dtype=torch.float32)
    w_down_e = torch.zeros((n_exp, d_b, d_exp), dtype=torch.float32)

    # Expert 0 neuron 0 (flat 0): CLEAN concept neuron (moderate act, tiny std_bg=0.1)
    w_gate_e[0, 0, 0] = 1.5
    w_up_e[0, 0, 0] = 1.5
    w_down_e[0, 14, 0] = 1.0
    # Expert 0 neuron 1 (flat 1): HUB neuron (huge raw act, huge std_bg=8.0)
    w_gate_e[0, 1, 0] = 4.0
    w_up_e[0, 1, 0] = 4.0
    w_down_e[0, 14, 1] = 1.0
    # Expert 1 neuron 0 (flat 3): unrouted on 5/8 prototypes -> MUST be rejected by order_4 even with negative mu_bg!
    w_gate_e[1, 0, 1] = 3.0
    w_up_e[1, 0, 1] = 3.0
    w_down_e[1, 14, 0] = 1.0
    w_down_e[0, 15, 2] = 1.0
    w_down_e[1, 15, 1] = 1.0
    w_down_e[1, 15, 2] = 1.0

    w_down_flat = w_down_e.permute(1, 0, 2).reshape(d_b, d_total).contiguous()
    w_gate_flat = w_gate_e.reshape(d_total, d_b).contiguous()
    b_weights = {
        "kind": "moe",
        "d_model": d_b,
        "d_total": d_total,
        "num_experts": n_exp,
        "d_exp": d_exp,
        "top_k": 1,
        "norm_topk_prob": True,
        "act_name": "silu",
        "norm_w": torch.ones(d_b),
        "norm_eps": 1e-6,
        "W_gate_e": w_gate_e,
        "W_up_e": w_up_e,
        "W_down_e": w_down_e,
        "W_down": w_down_flat,
        "W_gate_eff": w_gate_flat,
        "router_w": router_w,
        "router_b": None,
        "router_mod": None,
    }
    mu_bg = torch.tensor([0.0, 0.0, 0.0, -5.0, 0.0, 0.0], dtype=torch.float32)
    std_bg = torch.tensor([0.1, 8.0, 1.0, 0.1, 1.0, 1.0], dtype=torch.float32)
    w_down_a = torch.zeros(d_a)
    w_down_a[14] = 1.0
    w_gate_a = torch.zeros(d_a)
    w_gate_a[0] = 1.0

    scores = score_rosetta_v2_methods(
        prototypes_A=protos,
        w_down_A_unit=w_down_a,
        w_gate_eff_A_unit=w_gate_a,
        anchor_neutral_act_A=torch.randn(32),
        proc_map=proc_map,
        rand_R=rand_R,
        b_weights=b_weights,
        b_neutral_mean=mu_bg,
        b_neutral_std=std_bg,
        b_neutral_acts_centered_norm=F.normalize(torch.randn(32, d_total), dim=0),
        b_w_down_unit=F.normalize(w_down_flat, dim=0, eps=1e-12),
        b_w_gate_eff_unit=F.normalize(w_gate_flat, dim=-1, eps=1e-12),
    )
    assert int(torch.argmax(scores["rosetta_atlas_k8"]).item()) == 1  # hub fools raw score
    assert int(torch.argmax(scores["rosetta_z_standardized"]).item()) == 0  # standardized picks clean neuron 0!
    assert float(scores["rosetta_z_standardized"][3]) <= 1e-6  # unrouted negative-mean neuron masked cleanly!


# ---------------------------------------------------------------------------
# 5. MoE Expert-Routing Overlap & Prose Hub Experts
# ---------------------------------------------------------------------------


def test_moe_expert_routing_overlap_and_prose_hub_metrics() -> None:
    n_exp, d_exp = 16, 4
    d_total = n_exp * d_exp

    # Oracle top-8 experts = {0, 1, 2, 3, 4, 5, 6, 7} with top-1 = Expert 0
    oracle_scores = torch.zeros(d_total, dtype=torch.float32)
    for rank, e in enumerate(range(8)):
        oracle_scores[e * d_exp] = 10.0 - float(rank)

    # Method A matches 4 of 8 oracle experts ({0, 1, 2, 3, 8, 9, 10, 11}) & exact top-1 = Expert 0
    # Jaccard = 4 / (8 + 8 - 4) = 4 / 12 = 1/3
    method_scores = torch.zeros(d_total, dtype=torch.float32)
    for rank, e in enumerate([0, 1, 2, 3, 8, 9, 10, 11]):
        method_scores[e * d_exp] = 10.0 - float(rank)

    top5_neurons = [0 * d_exp, 1 * d_exp, 2 * d_exp, 8 * d_exp, 9 * d_exp]
    # Suppose Experts 8 and 9 are prose hub experts -> 2/5 = 0.40 in prose hub experts!
    ov = compute_moe_expert_overlap(
        method_scores,
        oracle_scores,
        top5_neurons,
        num_experts=n_exp,
        d_exp=d_exp,
        prose_hub_experts=[8, 9],
        k_exp=8,
    )
    assert abs(ov["top8_expert_jaccard"] - (4.0 / 12.0)) < 1e-6
    assert ov["top1_expert_hit_rate"] == 1.0
    assert ov["top1_in_oracle_top8_rate"] == 1.0
    assert abs(ov["frac_ported_in_prose_hub_experts"] - 0.40) < 1e-6
    assert ov["top5_experts_B"] == [0, 1, 2, 8, 9]
    assert ov["top5_local_neurons_B"] == [0, 0, 0, 0, 0]

    # Oracle vs itself -> exact 1.0 Jaccard & 1.0 hit rate
    ov_self = compute_moe_expert_overlap(
        oracle_scores,
        oracle_scores,
        [0 * d_exp, 1 * d_exp, 2 * d_exp, 3 * d_exp, 4 * d_exp],
        num_experts=n_exp,
        d_exp=d_exp,
        prose_hub_experts=[8, 9],
        k_exp=8,
    )
    assert ov_self["top8_expert_jaccard"] == 1.0
    assert ov_self["top1_expert_hit_rate"] == 1.0
    assert ov_self["frac_ported_in_prose_hub_experts"] == 0.0

    # Verify compute_prose_hub_experts identifies dominant router experts cleanly
    _, _, model_moe, _ = build_synthetic_rosetta_models(
        device=torch.device("cpu"), dtype=torch.float32, target_mode="moe_fused3d", seed=5
    )
    adapter_moe = inspect_model(model_moe, warn_on_post_norm=False)
    w_moe = extract_mlp_spec_weights_fp32_v2(adapter_moe, 3, device="cpu")
    hubs = compute_prose_hub_experts(w_moe, torch.randn(32, w_moe["d_model"]))
    assert hubs["is_moe"] is True
    assert len(hubs["hub_expert_ids"]) == hubs["k_hub"] >= 1
    assert abs(sum(hubs["routing_freq"]) - float(w_moe["top_k"])) < 1e-4


# ---------------------------------------------------------------------------
# 6. Safe Wilcoxon Helper
# ---------------------------------------------------------------------------


def test_safe_wilcoxon_signed_rank_handles_signal_and_zero_ties() -> None:
    # Strong positive signal across 24 concepts -> p < 1e-4
    x = np.linspace(0.65, 0.95, 24)
    y = np.linspace(0.45, 0.55, 24)
    res = safe_wilcoxon_signed_rank(x, y)
    assert res["n_pairs"] == 24
    assert res["n_nonzero"] == 24
    assert res["p_two_sided"] is not None and res["p_two_sided"] < 1e-4
    assert res["p_greater"] is not None and res["p_greater"] < 1e-4
    assert res["mean_diff"] > 0.25

    # Exact all-zero difference does NOT raise ValueError and returns p=1.0
    res_zero = safe_wilcoxon_signed_rank(x, x)
    assert res_zero["n_nonzero"] == 0
    assert res_zero["p_two_sided"] == 1.0
    assert res_zero["p_greater"] == 1.0
    json.dumps(res_zero, allow_nan=False)


# ---------------------------------------------------------------------------
# 7. Full End-to-End `--dryrun-synthetic` (Dense + ModuleList MoE + Fused-3D MoE, Both Regimes + Cache!)
# ---------------------------------------------------------------------------


def test_end_to_end_dryrun_synthetic_dense_and_moe_both_regimes(tmp_path: Path) -> None:
    out_dir = tmp_path / "rosetta_v2_e2e"
    cache_path = tmp_path / "source_a_cache.pt"
    argv = [
        "--dryrun-synthetic",
        "--target-models",
        "synthetic_dense,synthetic_moe_modulelist,synthetic_moe_fused3d",
        "--calibration-regimes",
        "prose_only,mixed_60_20_20",
        "--n-fit",
        "100",
        "--causal-ks",
        "8,16",
        "--batch-size",
        "16",
        "--seed",
        "42",
        "--source-a-cache",
        str(cache_path),
        "--output-dir",
        str(out_dir),
    ]
    args = parse_args(argv)
    summary = run_rosetta_v2(args)

    # 1. Strict finiteness & strict JSON serialization (zero NaN/Inf!)
    _assert_no_nan_or_inf_recursive(summary)
    json.dumps(summary, allow_nan=False)
    assert cache_path.exists()

    # 2. Verify combined + atomic per-target JSON & JSONL files exist and parse strictly
    assert (out_dir / "rosetta_v2_summary.json").exists()
    assert (out_dir / "rosetta_v2_details.jsonl").exists()
    raw_combined = json.loads((out_dir / "rosetta_v2_summary.json").read_text(encoding="utf-8"))
    assert set(raw_combined["targets"].keys()) == {
        "synthetic_dense",
        "synthetic_moe_modulelist",
        "synthetic_moe_fused3d",
    }

    for tgt_id, expected_kind, expected_fmt in (
        ("synthetic_dense", "dense", "none"),
        ("synthetic_moe_modulelist", "moe", "module_list"),
        ("synthetic_moe_fused3d", "moe", "fused_3d"),
    ):
        tgt = raw_combined["targets"][tgt_id]
        assert tgt["target_kind"] == expected_kind
        assert tgt["experts_format"] == expected_fmt
        assert set(tgt["regimes"].keys()) == {"prose_only", "mixed_60_20_20"}

        slug = tgt["target_slug"]
        tgt_json = out_dir / f"target_{slug}_summary.json"
        tgt_jsonl = out_dir / f"target_{slug}_details.jsonl"
        assert tgt_json.exists()
        assert tgt_jsonl.exists()
        json.loads(tgt_json.read_text(encoding="utf-8"))
        detail_lines = [json.loads(ln) for ln in tgt_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(detail_lines) > 0

        # Verify calibration regime token ratios
        mixed_al = tgt["regimes"]["mixed_60_20_20"]["alignment"]
        assert abs(mixed_al["pool_fracs"]["prose"] - 0.60) < 1e-6
        assert abs(mixed_al["pool_fracs"]["code"] - 0.20) < 1e-6
        assert abs(mixed_al["pool_fracs"]["math"] - 0.20) < 1e-6

        for reg in ("prose_only", "mixed_60_20_20"):
            lp_dict = tgt["regimes"][reg]["layer_pairs"]
            assert set(lp_dict.keys()) == {"L3->L3", "L4->L4"}
            for pkey, pdata in lp_dict.items():
                # Gate-3 identical-batch empty-ablation check passed with exact 0.0 diff!
                g3 = pdata["gate3_empty_ablation_check"]
                assert g3["passed"] is True
                assert g3["max_abs_diff"] == 0.0
                assert g3["routed_hit_count"] == 0

                # All 9 methods present with code_math_5_subset, n_concepts_inverted_lt_050, & Wilcoxon!
                assert set(pdata["methods"].keys()) == set(ROSETTA_V2_METHODS)
                for mname, mdata in pdata["methods"].items():
                    assert isinstance(mdata["n_concepts_inverted_lt_050"], int)
                    cm = mdata["code_math_5_subset"]
                    assert len(cm["concepts_present"]) == 3  # python_code, math_equations, json_objects in dryrun slice
                    assert cm["mean_coalition_top5_auroc"] is not None
                    assert "p_two_sided" in mdata["wilcoxon_auroc_vs_shuffled_r"]
                    assert "p_two_sided" in mdata["wilcoxon_auroc_vs_dravid"]
                    if expected_kind == "moe":
                        ov = mdata["moe_expert_overlap"]
                        assert 0.0 <= ov["mean_top8_expert_jaccard"] <= 1.0
                        assert 0.0 <= ov["top1_expert_hit_rate"] <= 1.0
                        assert 0.0 <= ov["frac_ported_in_prose_hub_experts"] <= 1.0

                # Causal ablation at BOTH k8 and k16 with exact methods + routed_hit_count + bounded pct_of_oracle!
                assert set(pdata["causal_ablation"].keys()) == {"k8", "k16"}
                for k_key, kdata in pdata["causal_ablation"].items():
                    assert set(kdata["methods"].keys()) == set(CAUSAL_ABLATION_METHODS)
                    for mname, cm_data in kdata["methods"].items():
                        assert cm_data["total_hook_fired_count"] > 0
                        assert "total_routed_hit_count" in cm_data
                        assert "wilcoxon_vs_random_k" in cm_data
                        assert "wilcoxon_vs_shuffled_r" in cm_data
                        if not kdata["oracle_margin_ratio_valid"]:
                            assert cm_data["pct_of_oracle_margin"] is None

        # Verify anchor detail rows include top5_experts_B for MoE targets
        anchor_rows = [r for r in detail_lines if r["record_type"] == "anchor_port"]
        causal_rows = [r for r in detail_lines if r["record_type"] == "causal_ablation"]
        assert len(anchor_rows) > 0 and len(causal_rows) > 0
        if expected_kind == "moe":
            sample_m = anchor_rows[0]["methods"]["rosetta_atlas_k8"]
            assert "top5_experts_B" in sample_m
            assert "top5_local_neurons_B" in sample_m
            assert len(sample_m["top5_experts_B"]) == len(sample_m["top5_neurons_B"])
            assert "top8_expert_jaccard" in sample_m
            assert "frac_ported_in_prose_hub_experts" in sample_m

        # Verify regime-invariant evaluation readout: oracle_b_native is bit-exact across regimes!
        ora_prose = tgt["regimes"]["prose_only"]["layer_pairs"]["L3->L3"]["methods"]["oracle_b_native"][
            "mean_coalition_top5_auroc"
        ]
        ora_mixed = tgt["regimes"]["mixed_60_20_20"]["layer_pairs"]["L3->L3"]["methods"]["oracle_b_native"][
            "mean_coalition_top5_auroc"
        ]
        assert abs(ora_prose - ora_mixed) < 1e-12, f"oracle_b_native drifted across regimes: {ora_prose} vs {ora_mixed}"

    # 3. Verify reloading `--source-a-cache` reproduces IDENTICAL metrics for `synthetic_dense`!
    out_dir_reload = tmp_path / "rosetta_v2_reload"
    args_reload = parse_args(
        [
            "--dryrun-synthetic",
            "--target-model",
            "synthetic_dense",
            "--calibration-regimes",
            "prose_only,mixed_60_20_20",
            "--n-fit",
            "100",
            "--causal-ks",
            "8,16",
            "--batch-size",
            "16",
            "--seed",
            "42",
            "--source-a-cache",
            str(cache_path),
            "--output-dir",
            str(out_dir_reload),
        ]
    )
    summary_reload = run_rosetta_v2(args_reload)
    orig_auroc = summary["targets"]["synthetic_dense"]["regimes"]["mixed_60_20_20"]["layer_pairs"]["L3->L3"][
        "methods"
    ]["rosetta_z_standardized"]["mean_coalition_top5_auroc"]
    rel_auroc = summary_reload["targets"]["synthetic_dense"]["regimes"]["mixed_60_20_20"]["layer_pairs"]["L3->L3"][
        "methods"
    ]["rosetta_z_standardized"]["mean_coalition_top5_auroc"]
    assert abs(orig_auroc - rel_auroc) < 1e-12
