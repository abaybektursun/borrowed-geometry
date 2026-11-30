"""Unit & end-to-end verification tests for Wave-2 Probe 2 (`Plato-DNA`, v2 audit-hardened).

Verifies:
  1. Full N=4,500 neutral anchors + 3 x 120 batteries: zero exact & 6-gram overlap,
     diverse last content words (killing boilerplate pseudo-replication), matched
     prompt lengths across all 3 batteries, and loud failure on injected leaks/boilerplate.
  2. Canonical `Llama -> Qwen` ordering for ALL cross-family pairs (including `qwen_inst` vs
     `tulu_llama`, `r1_qwen` vs `openmath_llama`, `qwen_inst` vs `r1_llama`), exact
     `reverse_procrustes_map` (`R_BA = R_AB^T`) parity, and exact order-invariance of
     symmetrized Axis-2 metrics.
  3. Exact RMSNorm-folded `(Q, Pi, D)` adversarial laundering functional invariance
     (`max_abs_logit_diff < 1e-4` & `mean_kl < 1e-8` in fp32; tight parity in bf16) with
     non-trivial `gamma != 1`, tied embeddings, and linear biases.
  4. Axis 1 exact `pre_mlp` (`h_mid`) capture site for `W_gate`, `layer_output` for `W_down`,
     exact invariance under `(Q, Pi, D)` in BOTH full-rank (`N > d`) and rank-deficient
     (`N < d`) regimes, plus Haar-random and `shuffled_r` null controls.
  5. High-rank Post-Platonic spectral tail orthogonality (`k = 64` and `k = 256`) and
     invariance to `+100x` top-64 Platonic perturbations.
  6. Uniform BOS-free tokenization (`add_special_tokens=False`) parity across BOS vs
     BOS-less tokenizers, plus strict cache fingerprinting (`dtype`, `launder_seed`,
     `noise_rel_std`, `add_special_tokens`, `anchor_source`, `manifest_sha256`).
  7. Right-padded batched extraction parity (`layer_output` + `pre_mlp`), full-vocab
     causal next-token transfer parity on laundered twin, and exact 4-edge plaquette
     holonomy gauge invariance.
  8. Full `--dryrun-synthetic` CLI execution verifying all 13 models (including
     `qwen_math_base`), 78 pairs, disjoint synthetic distillation train vs test prompts,
     and valid `plato_dna_summary.json` + strict `\\n`-only `plato_dna_pairwise.jsonl`.
"""

from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import pytest
import torch
import torch.nn as nn

from studies.keygraft.dryrun import SyntheticCausalLM, SyntheticSpaceTokenizer
from studies.keygraft.lib.data import read_jsonl_strict
from studies.keygraft.lib.models import inspect_model
from studies.wave2_probes.probe_plato_dna import (
    AXIS1_DEPTH_FRACS,
    BATTERY_NAMES,
    DEFAULT_N_ANCHORS,
    DEFAULT_N_BATTERY,
    ROSTER_BY_KEY,
    ModelSpec,
    _cache_is_valid,
    _extract_batched_states_and_probs,
    assert_no_nan_inf,
    assert_zero_prompt_overlap,
    build_adversarially_laundered_twin,
    build_cache_fingerprint,
    build_prompt_suites,
    canonicalize_pair_order,
    classify_model_pair,
    collect_sanity_logits,
    compute_axis1_layer_metrics,
    compute_axis2_battery_vectors,
    compute_causal_next_token_transfer_for_recipient,
    compute_cross_tokenizer_output_divergence,
    compute_plaquette_holonomy,
    depth_key,
    extract_model_cache_from_loaded,
    fit_platonic_pca_basis_fp64,
    fit_procrustes_single_svd_fp64,
    fit_shuffled_procrustes_single_svd_fp64,
    main as plato_dna_main,
    project_to_post_platonic_tail,
    resolve_depth_layer_map,
    reverse_procrustes_map,
    sample_haar_orthogonal_fp64,
    verify_laundering_functional_invariance,
)


class _TestTokenizer(SyntheticSpaceTokenizer):
    def __init__(self, *, add_bos: bool = True, vocab_size: int = 512) -> None:
        super().__init__(add_bos=add_bos, supports_offsets=True, vocab_size=vocab_size)
        self.bos_token = "<bos>" if add_bos else None
        if not add_bos:
            self.bos_token_id = None  # type: ignore[assignment]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return list(self(text, add_special_tokens=add_special_tokens)["input_ids"])


def _build_nontrivial_synthetic_lm(
    *,
    vocab_size: int = 256,
    hidden_size: int = 48,
    intermediate_size: int = 96,
    num_layers: int = 4,
    tie_embeddings: bool = True,
    add_biases: bool = True,
    seed_tag: str = "test_lm",
) -> SyntheticCausalLM:
    m = SyntheticCausalLM(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_layers=num_layers,
        num_heads=4,
        is_moe=False,
        seed_tag=seed_tag,
    )
    gen = torch.Generator(device="cpu")
    gen.manual_seed(12345)
    adapter = inspect_model(m, warn_on_post_norm=False)
    with torch.no_grad():
        for spec in adapter.layers:
            for nm in (spec.pre_attn_norm, spec.pre_mlp_norm):
                if nm is not None:
                    nm.weight.copy_(0.5 + 1.2 * torch.rand(nm.weight.shape, generator=gen))
            if add_biases:
                for proj_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    lin = getattr(spec.self_attn, proj_name)
                    lin.bias = nn.Parameter(0.1 * torch.randn(lin.out_features, generator=gen))
                for proj_name in ("gate_proj", "up_proj", "down_proj"):
                    lin = getattr(spec.dense_mlp, proj_name)
                    lin.bias = nn.Parameter(0.1 * torch.randn(lin.out_features, generator=gen))
        if adapter.final_norm is not None:
            adapter.final_norm.weight.copy_(0.5 + 1.2 * torch.rand(adapter.final_norm.weight.shape, generator=gen))
        if tie_embeddings and adapter.embed_tokens is not None and adapter.lm_head is not None:
            adapter.lm_head.weight = adapter.embed_tokens.weight
    m.eval()
    return m


# ---------------------------------------------------------------------------
# 1. Full N=4,500 Zero Overlap, Diverse Endings & Matched Battery Lengths
# ---------------------------------------------------------------------------


def test_prompt_suites_full_4500_hygiene_and_negative_leaks() -> None:
    anchors, batteries, audit = build_prompt_suites(
        n_anchors=DEFAULT_N_ANCHORS,
        n_battery=DEFAULT_N_BATTERY,
        anchor_source="curated",
    )
    assert len(anchors) == 4500
    assert audit["zero_overlap_verified"] is True
    assert audit["battery_length_ratio"] < 1.25
    for b_name in BATTERY_NAMES:
        assert len(batteries[b_name]) == 120
        assert len(set(batteries[b_name])) == 120
        assert audit["battery_stats"][b_name]["unique_last_word_frac"] >= 0.90

    # Deterministic manifest check
    _, _, audit_2 = build_prompt_suites(
        n_anchors=DEFAULT_N_ANCHORS, n_battery=DEFAULT_N_BATTERY, anchor_source="curated"
    )
    assert audit["manifest_sha256"] == audit_2["manifest_sha256"]

    # Negative check 1: exact prompt leak MUST fail loudly
    bad_bats = copy.deepcopy(batteries)
    bad_bats["reasoning_cot"][0] = anchors[42]
    with pytest.raises(AssertionError, match="PROMPT OVERLAP VIOLATION"):
        assert_zero_prompt_overlap(anchors, bad_bats)

    # Negative check 2: 6-gram substring leak MUST fail loudly
    leaked_6gram = " ".join(anchors[100].split()[:6])
    bad_bats_2 = copy.deepcopy(batteries)
    bad_bats_2["factual_control"][0] = f"Unrelated prefix before {leaked_6gram} extra tail"
    with pytest.raises(AssertionError, match="PROMPT OVERLAP VIOLATION"):
        assert_zero_prompt_overlap(anchors, bad_bats_2)

    # Negative check 3: boilerplate trailing suffix pseudo-replication MUST fail loudly!
    bad_bats_3 = copy.deepcopy(batteries)
    bad_bats_3["reasoning_cot"] = [f"{p} step by step" for p in bad_bats_3["reasoning_cot"]]
    with pytest.raises(AssertionError, match="PSEUDO-REPLICATION VIOLATION"):
        assert_zero_prompt_overlap(anchors, bad_bats_3)


# ---------------------------------------------------------------------------
# 2. Canonical `Llama -> Qwen` Direction & Exact Axis-2 Symmetrization
# ---------------------------------------------------------------------------


def test_canonical_direction_and_symmetrized_axis2() -> None:
    # Previously reversed pairs MUST all resolve canonically to llama -> qwen!
    for a_key, b_key in (
        ("qwen_inst", "tulu_llama"),
        ("r1_qwen", "openmath_llama"),
        ("qwen_inst", "r1_llama"),
        ("r1_llama", "r1_qwen"),
        ("qwen_math_base", "llama_base"),
    ):
        info = classify_model_pair(ROSTER_BY_KEY[a_key], ROSTER_BY_KEY[b_key])
        assert info["direction"] == "llama->qwen", f"{a_key}/{b_key} resolved to {info['direction']}"
        assert info["family_a"] == "llama" and info["family_b"] == "qwen"

    # Reverse Procrustes map R_BA = R_AB^T MUST match independent fit_procrustes(Z_B, Z_A)!
    gen = torch.Generator(device="cpu")
    gen.manual_seed(999)
    z_a = torch.randn((140, 64), generator=gen)
    z_b = torch.randn((140, 48), generator=gen)
    h_a = torch.randn((24, 64), generator=gen)
    h_b = torch.randn((24, 48), generator=gen)

    pm_ab, _, _, _, _ = fit_procrustes_single_svd_fp64(z_a, z_b)
    pm_ba_rev = reverse_procrustes_map(pm_ab)
    pm_ba_fit, _, _, _, _ = fit_procrustes_single_svd_fp64(z_b, z_a)
    assert float((pm_ba_rev.R - pm_ba_fit.R).abs().max().item()) < 1e-5
    assert abs(pm_ba_rev.s_pk - pm_ba_fit.s_pk) < 1e-6

    # Symmetrized Axis 2 metrics MUST be strictly identical for (A, B) vs (B, A)!
    mu_a, va = fit_platonic_pca_basis_fp64(z_a, max_k=16)
    mu_b, vb = fit_platonic_pca_basis_fp64(z_b, max_k=16)
    ev_ab = compute_axis2_battery_vectors(h_a, h_b, pm_ab, mu_a, va, mu_b, vb, tail_ks=(8, 16))
    ev_ba = compute_axis2_battery_vectors(h_b, h_a, pm_ba_fit, mu_b, vb, mu_a, va, tail_ks=(8, 16))
    assert np.allclose(ev_ab["cos_vec_sym"], ev_ba["cos_vec_sym"], atol=1e-5)
    assert np.allclose(ev_ab["norm_err_score_vec_sym"], ev_ba["norm_err_score_vec_sym"], atol=1e-5)
    assert np.allclose(ev_ab["tail_cos_vecs_sym"]["k8"], ev_ba["tail_cos_vecs_sym"]["k8"], atol=1e-5)
    assert np.allclose(ev_ab["tail_cos_vecs_sym"]["k16"], ev_ba["tail_cos_vecs_sym"]["k16"], atol=1e-5)


# ---------------------------------------------------------------------------
# 3. Exact RMSNorm-Folded (Q, Pi, D) Adversarial Laundering Functional Invariance
# ---------------------------------------------------------------------------


def test_exact_rmsnorm_folded_laundering_invariance() -> None:
    tok = _TestTokenizer(add_bos=True, vocab_size=256)
    model = _build_nontrivial_synthetic_lm(
        vocab_size=256,
        hidden_size=48,
        intermediate_size=96,
        num_layers=4,
        tie_embeddings=True,
        add_biases=True,
        seed_tag="launder_exact_test_v2",
    )
    assert inspect_model(model, warn_on_post_norm=False).tied_embeddings is True

    twin, meta = build_adversarially_laundered_twin(
        model, seed="unit_test_QPiD", noise_rel_std=0.0, keep_fp32=True, inplace=False
    )
    assert meta["q_orth_err_fp64"] < 1e-12
    adapter_twin = inspect_model(twin, warn_on_post_norm=False)
    assert adapter_twin.tied_embeddings is False
    for spec in adapter_twin.layers:
        assert torch.allclose(spec.pre_attn_norm.weight, torch.ones_like(spec.pre_attn_norm.weight))
        assert torch.allclose(spec.pre_mlp_norm.weight, torch.ones_like(spec.pre_mlp_norm.weight))
    assert torch.allclose(adapter_twin.final_norm.weight, torch.ones_like(adapter_twin.final_norm.weight))

    test_prompts = [
        "Renowned globally for its commuter rail network the capital of Japan",
        "Three irrigation pumps fill a stone cistern together in 4 hours",
        "Inside the brass observatory suspended above the white salt flats",
        "Tidal salt marshes buffer coastal communities against storm surges",
    ]
    orig_logits = collect_sanity_logits(model, tok, test_prompts, device=torch.device("cpu"), add_special_tokens=False)
    twin_logits = collect_sanity_logits(twin, tok, test_prompts, device=torch.device("cpu"), add_special_tokens=False)
    parity = verify_laundering_functional_invariance(
        orig_logits, twin_logits, is_fp32=True, fp32_max_abs_tol=1e-4, raise_on_fail=True
    )
    assert parity["max_abs_logit_diff"] < 1e-4
    assert parity["top1_agreement"] == 1.0
    assert parity["mean_kl_div"] < 1e-8

    model_bf16 = copy.deepcopy(model).to(torch.bfloat16)
    twin_bf16, _ = build_adversarially_laundered_twin(
        model_bf16, seed="unit_test_QPiD_bf16", noise_rel_std=0.0, keep_fp32=False, inplace=False
    )
    lg_orig_bf16 = collect_sanity_logits(model_bf16, tok, test_prompts, device=torch.device("cpu"), add_special_tokens=False)
    lg_twin_bf16 = collect_sanity_logits(twin_bf16, tok, test_prompts, device=torch.device("cpu"), add_special_tokens=False)
    bf16_parity = verify_laundering_functional_invariance(
        lg_orig_bf16, lg_twin_bf16, is_fp32=False, raise_on_fail=True
    )
    assert bf16_parity["mean_abs_logit_diff"] < 1e-2
    assert bf16_parity["max_abs_logit_diff"] <= 0.05
    assert bf16_parity["mean_kl_div"] < 1e-3
    assert bf16_parity["top1_agreement"] == 1.0


# ---------------------------------------------------------------------------
# 4. Axis 1 Exact `pre_mlp` (h_mid) Site + (Q, Pi, D) Invariance + Null Controls
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("d_model,n_anchors", [(48, 120), (96, 40)])
def test_axis1_exact_site_h_mid_and_nulls(d_model: int, n_anchors: int) -> None:
    tok = _TestTokenizer(add_bos=True, vocab_size=256)
    model_a = _build_nontrivial_synthetic_lm(
        vocab_size=256, hidden_size=d_model, intermediate_size=d_model * 2, num_layers=4, tie_embeddings=False, add_biases=False, seed_tag=f"axis1_a_{d_model}"
    )
    model_twin, _ = build_adversarially_laundered_twin(
        model_a, seed=f"axis1_qpid_{d_model}", noise_rel_std=0.0, keep_fp32=True, inplace=False
    )
    model_indep = _build_nontrivial_synthetic_lm(
        vocab_size=256, hidden_size=d_model, intermediate_size=d_model * 2, num_layers=4, tie_embeddings=False, add_biases=False, seed_tag=f"axis1_indep_{d_model}"
    )

    anchors, _, _ = build_prompt_suites(n_anchors=n_anchors, n_battery=12, anchor_source="curated")
    lmap = {"d0.5": 2}
    ad_a = inspect_model(model_a, warn_on_post_norm=False)
    ad_t = inspect_model(model_twin, warn_on_post_norm=False)
    ad_i = inspect_model(model_indep, warn_on_post_norm=False)

    z_a_out, z_a_pre, _, _ = _extract_batched_states_and_probs(
        model_a, ad_a, tok, anchors, lmap, batch_size=32, capture_pre_mlp=True
    )
    z_t_out, z_t_pre, _, _ = _extract_batched_states_and_probs(
        model_twin, ad_t, tok, anchors, lmap, batch_size=32, capture_pre_mlp=True
    )
    z_i_out, z_i_pre, _, _ = _extract_batched_states_and_probs(
        model_indep, ad_i, tok, anchors, lmap, batch_size=32, capture_pre_mlp=True
    )
    assert z_a_pre is not None and z_t_pre is not None and z_i_pre is not None

    # Confirm pre_mlp (h_mid) and layer_output are genuinely distinct residual sites!
    assert float((z_a_pre["d0.5"] - z_a_out["d0.5"]).abs().max().item()) > 1e-2

    mlp_a = ad_a.extract_dense_mlp_weights_fp32(2)
    mlp_t = ad_t.extract_dense_mlp_weights_fp32(2)
    mlp_i = ad_i.extract_dense_mlp_weights_fp32(2)
    wg_a = mlp_a["W_gate"] * mlp_a["norm_weight"].unsqueeze(0)
    wg_t = mlp_t["W_gate"] * mlp_t["norm_weight"].unsqueeze(0)
    wg_i = mlp_i["W_gate"] * mlp_i["norm_weight"].unsqueeze(0)

    pm_s_pre, us_pre, _, vhs_pre, _ = fit_procrustes_single_svd_fp64(z_a_pre["d0.5"], z_a_pre["d0.5"])
    pm_s_out, us_out, _, vhs_out, _ = fit_procrustes_single_svd_fp64(z_a_out["d0.5"], z_a_out["d0.5"])
    res_self = compute_axis1_layer_metrics(
        wg_a, wg_a, mlp_a["W_down"], mlp_a["W_down"], pm_s_pre.R, us_pre, vhs_pre, pm_s_out.R, us_out, vhs_out
    )

    pm_t_pre, ut_pre, _, vht_pre, _ = fit_procrustes_single_svd_fp64(z_a_pre["d0.5"], z_t_pre["d0.5"])
    pm_t_out, ut_out, _, vht_out, _ = fit_procrustes_single_svd_fp64(z_a_out["d0.5"], z_t_out["d0.5"])
    pm_t_shuf = fit_shuffled_procrustes_single_svd_fp64(z_a_pre["d0.5"], z_t_pre["d0.5"], seed="t_shuf")
    res_twin = compute_axis1_layer_metrics(
        wg_a, wg_t, mlp_a["W_down"], mlp_t["W_down"], pm_t_pre.R, ut_pre, vht_pre, pm_t_out.R, ut_out, vht_out,
        R_shuffled_null=pm_t_shuf.R,
    )

    pm_i_pre, ui_pre, _, vhi_pre, _ = fit_procrustes_single_svd_fp64(z_a_pre["d0.5"], z_i_pre["d0.5"])
    pm_i_out, ui_out, _, vhi_out, _ = fit_procrustes_single_svd_fp64(z_a_out["d0.5"], z_i_out["d0.5"])
    res_ind = compute_axis1_layer_metrics(
        wg_a, wg_i, mlp_a["W_down"], mlp_i["W_down"], pm_i_pre.R, ui_pre, vhi_pre, pm_i_out.R, ui_out, vhi_out
    )

    assert res_twin["wgate_site"] == "pre_mlp" and res_twin["wdown_site"] == "layer_output"
    assert abs(res_twin["raw_wgate_direct_cos"]) < 0.10
    assert res_twin["wgate_subspace"]["median"] > 0.9999
    assert res_twin["wdown_subspace"]["median"] > 0.9999
    assert abs(res_twin["wgate_r_aligned"]["median"] - res_self["wgate_r_aligned"]["median"]) < 1e-4
    assert abs(res_twin["wdown_r_aligned"]["median"] - res_self["wdown_r_aligned"]["median"]) < 1e-4
    # Both Haar null and shuffled_r null collapse to random chance while laundered twin recovers lineage!
    assert res_twin["null_haar_wgate"]["median"] < 0.45
    assert res_twin["null_shuffled_r_wgate"]["median"] < 0.45
    assert res_twin["wgate_excess_over_haar_null"] > 0.30
    assert res_twin["wgate_r_aligned"]["median"] - res_ind["wgate_r_aligned"]["median"] > 0.30


# ---------------------------------------------------------------------------
# 5. Post-Platonic Spectral Tail Orthogonality (Exact k = 64 & k = 256!)
# ---------------------------------------------------------------------------


def test_spectral_tail_orthogonality_k64_k256() -> None:
    d_a, d_b = 320, 300
    n_anc, n_test = 400, 48
    gen = torch.Generator(device="cpu")
    gen.manual_seed(777)

    z_latent = torch.randn((n_anc, 280), generator=gen, dtype=torch.float64)
    scales = torch.cat([torch.linspace(20.0, 5.0, 64), torch.linspace(2.0, 0.5, 216)]).to(torch.float64)
    z_latent = z_latent * scales.unsqueeze(0)

    q_a = sample_haar_orthogonal_fp64(d_a, seed="tail_qa")[:, :280]
    q_b = sample_haar_orthogonal_fp64(d_b, seed="tail_qb")[:, :280]
    anc_a = (z_latent @ q_a.T + 0.05 * torch.randn((n_anc, d_a), generator=gen, dtype=torch.float64)).float()
    anc_b = (z_latent @ q_b.T + 0.05 * torch.randn((n_anc, d_b), generator=gen, dtype=torch.float64)).float()

    mu_a, va_256 = fit_platonic_pca_basis_fp64(anc_a, max_k=256)
    mu_b, vb_256 = fit_platonic_pca_basis_fp64(anc_b, max_k=256)
    assert va_256.shape == (d_a, 256)
    assert vb_256.shape == (d_b, 256)

    pmap, _, _, _, _ = fit_procrustes_single_svd_fp64(anc_a, anc_b)

    t_lat = torch.randn((n_test, 280), generator=gen, dtype=torch.float64)
    h_a = (t_lat @ q_a.T).float()
    h_b = (t_lat @ q_b.T).float()

    for k in (64, 256):
        ht_a = project_to_post_platonic_tail(h_a, mu_a, va_256[:, :k])
        ht_b = project_to_post_platonic_tail(h_b, mu_b, vb_256[:, :k])
        assert float((ht_a @ va_256[:, :k]).abs().max().item()) < 1e-10
        assert float((ht_b @ vb_256[:, :k]).abs().max().item()) < 1e-10

    ev_base = compute_axis2_battery_vectors(
        h_a, h_b, pmap, mu_a, va_256, mu_b, vb_256, tail_ks=(64, 256)
    )
    assert ev_base["tail_k_eff"] == {"k64": 64, "k256": 256}
    assert float(ev_base["tail_cos_vecs"]["k64"].mean()) > 0.90

    # +100x perturbation purely inside top-64 Platonic PCs MUST leave cos_tail_k64 & k256 invariant!
    plat_pert_a = (100.0 * torch.randn((n_test, 64), generator=gen, dtype=torch.float64) @ va_256[:, :64].T).float()
    plat_pert_b = (100.0 * torch.randn((n_test, 64), generator=gen, dtype=torch.float64) @ vb_256[:, :64].T).float()
    ev_pert = compute_axis2_battery_vectors(
        h_a + plat_pert_a, h_b + plat_pert_b, pmap, mu_a, va_256, mu_b, vb_256, tail_ks=(64, 256)
    )
    assert np.allclose(ev_base["tail_cos_vecs"]["k64"], ev_pert["tail_cos_vecs"]["k64"], atol=1e-5)
    assert np.allclose(ev_base["tail_cos_vecs"]["k256"], ev_pert["tail_cos_vecs"]["k256"], atol=1e-5)
    assert abs(float(ev_base["cos_vec"].mean()) - float(ev_pert["cos_vec"].mean())) > 0.50


# ---------------------------------------------------------------------------
# 6. Uniform BOS-Free Tokenization & Strict Cache Fingerprinting
# ---------------------------------------------------------------------------


def test_bos_free_parity_and_cache_fingerprinting(tmp_path: Path) -> None:
    tok_bos = _TestTokenizer(add_bos=True, vocab_size=256)
    tok_nobos = _TestTokenizer(add_bos=False, vocab_size=256)
    sample = "Tidal salt marshes buffer coastal communities"
    # With add_special_tokens=False, BOS vs BOS-less tokenizers produce IDENTICAL token sequences!
    assert tok_bos.encode(sample, add_special_tokens=False) == tok_nobos.encode(sample, add_special_tokens=False)

    model = _build_nontrivial_synthetic_lm(
        vocab_size=256, hidden_size=32, intermediate_size=64, num_layers=8, tie_embeddings=False, add_biases=False, seed_tag="fp_test"
    )
    anchors, batteries, audit = build_prompt_suites(n_anchors=40, n_battery=8, anchor_source="curated")
    spec = ModelSpec("m_fp", "syn://fp", "llama", "l1", "laundered_noisy", laundered_from="m_p", noise_rel_std=0.02)
    fp_orig = build_cache_fingerprint(
        spec,
        manifest_sha256=audit["manifest_sha256"],
        anchor_source="curated_offline",
        dtype=torch.float32,
        add_special_tokens=False,
        launder_seed=2026,
    )
    c_path, _ = extract_model_cache_from_loaded(
        model, tok_bos, spec, anchors, batteries, fp_orig, cache_dir=tmp_path, add_special_tokens=False
    )
    assert _cache_is_valid(c_path, fp_orig, require_lm_head=True) is True

    # Changing ANY single cache parameter MUST invalidate the cache!
    for key, bad_val in (
        ("dtype", str(torch.bfloat16)),
        ("launder_seed", 9999),
        ("noise_rel_std", 0.05),
        ("add_special_tokens", True),
        ("anchor_source", "wikitext-2-raw-v1"),
        ("manifest_sha256", "0" * 64),
    ):
        fp_bad = dict(fp_orig)
        fp_bad[key] = bad_val
        assert _cache_is_valid(c_path, fp_bad, require_lm_head=True) is False, f"Failed to invalidate on {key}"


# ---------------------------------------------------------------------------
# 7. Batched Extraction Parity (Dual-Site), Causal Transfer & Holonomy
# ---------------------------------------------------------------------------


def test_batched_extraction_causal_transfer_and_holonomy(tmp_path: Path) -> None:
    tok = _TestTokenizer(add_bos=True, vocab_size=256)
    model_a = _build_nontrivial_synthetic_lm(
        vocab_size=256, hidden_size=48, intermediate_size=96, num_layers=8, tie_embeddings=False, add_biases=False, seed_tag="b_a"
    )
    model_twin, _ = build_adversarially_laundered_twin(
        model_a, seed="b_twin", noise_rel_std=0.0, keep_fp32=True, inplace=False
    )
    model_b = _build_nontrivial_synthetic_lm(
        vocab_size=256, hidden_size=56, intermediate_size=112, num_layers=8, tie_embeddings=False, add_biases=False, seed_tag="b_b"
    )

    prompts_varlen = [
        "Short prompt",
        "A slightly longer medium prompt with seven words here",
        "One",
        "This is a much longer variable length sentence used to test exact right padding position indexing",
        "Two words",
    ]
    ad_a = inspect_model(model_a, warn_on_post_norm=False)
    lmap = resolve_depth_layer_map(ad_a.n_layers, AXIS1_DEPTH_FRACS)

    out_1, pre_1, probs_1, _ = _extract_batched_states_and_probs(
        model_a, ad_a, tok, prompts_varlen, lmap, batch_size=1, capture_pre_mlp=True, capture_output_probs=True
    )
    out_3, pre_3, probs_3, _ = _extract_batched_states_and_probs(
        model_a, ad_a, tok, prompts_varlen, lmap, batch_size=3, capture_pre_mlp=True, capture_output_probs=True
    )
    assert pre_1 is not None and pre_3 is not None
    for dk in lmap:
        assert float((out_1[dk] - out_3[dk]).abs().max().item()) < 1e-5
    for dk in pre_1:
        assert float((pre_1[dk] - pre_3[dk]).abs().max().item()) < 1e-5

    assert probs_1 is not None and probs_3 is not None
    jsd_self = compute_cross_tokenizer_output_divergence(probs_1, probs_3)
    assert float(jsd_self["output_jsd"].max()) < 1e-6
    assert float(jsd_self["output_top1_agree"].min()) == 1.0

    anchors, batteries, audit = build_prompt_suites(n_anchors=80, n_battery=10, anchor_source="curated")
    spec_a = ModelSpec("m_a", "syn://a", "llama", "l1", "inst")
    spec_t = ModelSpec("m_twin", "syn://t", "llama", "l1", "laundered_exact", laundered_from="m_a")
    spec_b = ModelSpec("m_b", "syn://b", "qwen", "q1", "inst")

    cache_dir = tmp_path / "cache"
    fp = {"manifest_sha256": audit["manifest_sha256"]}
    p_a, lm_a = extract_model_cache_from_loaded(model_a, tok, spec_a, anchors, batteries, fp, cache_dir=cache_dir)
    p_t, lm_t = extract_model_cache_from_loaded(model_twin, tok, spec_t, anchors, batteries, fp, cache_dir=cache_dir)
    p_b, lm_b = extract_model_cache_from_loaded(model_b, tok, spec_b, anchors, batteries, fp, cache_dir=cache_dir)
    assert lm_a is not None and lm_t is not None and lm_b is not None

    caches = {
        "m_a": torch.load(p_a, map_location="cpu", weights_only=False),
        "m_twin": torch.load(p_t, map_location="cpu", weights_only=False),
        "m_b": torch.load(p_b, map_location="cpu", weights_only=False),
    }
    lm_payload_t = torch.load(lm_t, map_location="cpu", weights_only=False)
    causal_into_twin = compute_causal_next_token_transfer_for_recipient(
        "m_twin", lm_payload_t, caches["m_twin"], caches, device="cpu"
    )
    for b_name in BATTERY_NAMES:
        assert float(causal_into_twin["m_a"][b_name]["causal_kl"].max()) < 1e-4
        assert float(causal_into_twin["m_a"][b_name]["causal_top1_agree"].min()) == 1.0

    holo_orig = compute_plaquette_holonomy(
        ("m_b", "m_a", "m_b", "m_a"), caches, depth_key(0.625), tail_ks=(8, 16), n_boot=50
    )
    holo_laun = compute_plaquette_holonomy(
        ("m_b", "m_twin", "m_b", "m_twin"), caches, depth_key(0.625), tail_ks=(8, 16), n_boot=50
    )
    assert abs(holo_orig["spectral_fidelity"] - holo_laun["spectral_fidelity"]) < 1e-5
    for b_name in BATTERY_NAMES:
        assert (
            abs(
                holo_orig["batteries"][b_name]["loop_fidelity"]["mean"]
                - holo_laun["batteries"][b_name]["loop_fidelity"]["mean"]
            )
            < 1e-5
        )


# ---------------------------------------------------------------------------
# 8. Full End-to-End `--dryrun-synthetic` Verification (13 Models, 78 Pairs)
# ---------------------------------------------------------------------------


def test_end_to_end_dryrun_synthetic(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    cache_dir = tmp_path / "cache"
    summary = plato_dna_main(
        [
            "--dryrun-synthetic",
            "--device",
            "cpu",
            "--out-dir",
            str(out_dir),
            "--cache-dir",
            str(cache_dir),
            "--seed",
            "42",
        ]
    )
    assert_no_nan_inf(summary, "e2e_summary")

    summary_path = out_dir / "plato_dna_summary.json"
    pairwise_path = out_dir / "plato_dna_pairwise.jsonl"
    assert summary_path.exists() and pairwise_path.exists()

    loaded_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    pairs = read_jsonl_strict(pairwise_path)
    assert loaded_summary["n_models"] == 13
    assert loaded_summary["n_pairs"] == 78
    assert len(pairs) == 78
    assert loaded_summary["add_special_tokens"] is False

    # Verify disjoint synthetic distillation & exact laundering functional invariance (< 1e-4)
    sdiag = loaded_summary["stage1"]["synthetic_diag"]
    assert sdiag["distill_train_test_disjoint_verified"] is True
    assert sdiag["launder_parity"]["passed"] is True
    assert sdiag["launder_parity"]["max_abs_logit_diff"] < 1e-4

    # Verify Axis 1 uses exact pre_mlp site, achieves AUROC = 1.0, and includes Haar/shuffled_r nulls
    a1 = loaded_summary["axis1_weight_lineage"]
    assert a1["auroc_all_pairs"]["plato_dna_wgate_r_aligned_median"]["auroc"] == 1.0
    assert a1["auroc_all_pairs"]["plato_dna_wgate_subspace_median"]["auroc"] == 1.0
    assert a1["auroc_all_pairs"]["plato_dna_wgate_excess_over_haar"]["auroc"] == 1.0
    assert a1["auroc_all_pairs"]["plato_dna_wdown_r_aligned_median"]["auroc"] == 1.0
    assert a1["auroc_same_dim_pairs"]["plato_dna_wgate_r_aligned_median"]["auroc"] == 1.0
    assert a1["auroc_same_dim_pairs"]["baseline_raw_wgate_max_cos_median"]["auroc"] < 0.90

    spot = a1["laundering_spotlight"]
    assert spot["llama_inst_vs_laundered_exact"]["wgate_r_aligned"]["median"] > 0.999
    assert spot["llama_inst_vs_laundered_exact"]["null_haar_wgate"]["median"] < 0.45
    assert spot["llama_inst_vs_laundered_exact"]["null_shuffled_r_wgate"]["median"] < 0.45
    assert spot["llama_inst_vs_laundered_exact"]["raw_wgate_max_cos"]["median"] < 0.45
    assert spot["qwen_math_base_vs_r1_qwen"]["wgate_r_aligned"]["median"] > 0.80
    assert spot["r1_llama_vs_r1_qwen"]["wgate_r_aligned"]["median"] < 0.45

    # Verify ALL Axis-2 Delta_Distill controls are strictly canonical `llama->qwen` + symmetrized
    a2 = loaded_summary["axis2_cross_family_distillation"]
    dd = a2["delta_distill_comparisons"]
    assert "vs_parent_math_base_pair" in dd
    for cmp_name, blk in dd.items():
        assert blk["target_direction"] == "llama->qwen"
        assert blk["control_direction"] == "llama->qwen", f"{cmp_name} wrong direction"
        assert "cos_sym" in blk["depth_avg_raw"]["reasoning_cot"]

    # Out-of-sample synthetic distillation generalization beats math control & cross-mismatch controls!
    assert dd["vs_math_control_pair"]["depth_avg_raw"]["reasoning_cot"]["cos"]["delta"] > 0.0
    assert dd["vs_math_control_pair"]["depth_avg_excess_did"]["reasoning_cot_minus_factual"]["cos"]["did_delta"] > 0.0
    assert dd["vs_mismatch_r1llama_qmath"]["depth_avg_raw"]["reasoning_cot"]["cos"]["delta"] > 0.0
    assert dd["vs_mismatch_omllama_r1qwen"]["depth_avg_raw"]["reasoning_cot"]["cos"]["delta"] > 0.0

    # Verify exact parent-matched plaquettes exist AND gauge invariance < 1e-6!
    assert "r1_distill_parent_matched" in a2["plaquette_holonomy"]
    assert "math_control_parent_matched" in a2["plaquette_holonomy"]
    gi = a2["plaquette_gauge_invariance"]
    assert gi["abs_diff_spectral_fidelity"] < 1e-6
    assert gi["max_abs_diff_loop_fidelity"] < 1e-6
