"""Unit & end-to-end verification tests for Wave-2 Probe 3 (`probe_rosetta_basis.py`).

Verifies:
  1. 24-concept corpus structure (40 pos + 120 neg per concept, 50/50 split) & strict zero-overlap
     across A_discover, B_eval, neutral Wikipedia corpus, and 120 non-verbalized paired sentences.
  2. Vectorized tie-averaged AUROC exact parity against `auroc_score`.
  3. Part A `ROSETTA-ATLAS` `order_2` prototype intersection rejecting polysemantic spikes &
     anti-aligned write vectors, greedy diverse prototype selection, and Dense/MoE zero-ablation hooks.
  4. Part B exact layer-to-final Jacobian SVD subspace orthonormality, exact orthogonal J-space
     decomposition (`||delta_j + delta_non_j - delta|| < 1e-5`, `<delta_j, delta_non_j> ~= 0`),
     norm-matched random k-D splits, matched-norm transfer, and 5-fold pair-grouped CV linear probes.
  5. Part C `LlamaScopeJumpReLUSAE` exact equivalence to SAELens `dataset-wise` +
     `sparsity_include_decoder_norm=True` JumpReLU forward, safetensors reader fallback, and
     `Q_{2Pi}` write-norm invariance (both `k < D` and exact `k == D` identity).
  6. End-to-end `--dryrun-synthetic` CLI run (Parts A, B, C in <5s + Dense->MoE Part A).
"""

from __future__ import annotations

import json
import math
import struct
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from studies.keygraft.lib.align import ProcrustesMap, fit_procrustes
from studies.keygraft.lib.hooks import make_q2pi_transform
from studies.keygraft.lib.models import inspect_model, sample_haar_orthogonal
from studies.keygraft.lib.stats import auroc_score
from studies.wave2_probes.probe_rosetta_basis import (
    CONCEPT_NAMES,
    PART_A_METHODS,
    LlamaScopeJumpReLUSAE,
    ZeroAblateNeuronsHook,
    _extract_mlp_spec_weights_fp32,
    _load_safetensors_tensors,
    align_word_end_tokens_across_tokenizers,
    assert_zero_corpus_overlap,
    build_24_concept_corpus,
    build_neutral_wiki_corpus,
    build_nonverbalized_state_corpus,
    build_part_c_facts_and_fit_pool,
    build_synthetic_jumprelu_sae,
    build_synthetic_probe3_models,
    compute_basis_sparse_delta,
    compute_exact_layer_jacobian_subspace,
    decompose_j_space_split,
    eval_probe_cv_on_transferred,
    evaluate_procrustes_calibration_diagnostics,
    fit_l2_logistic_probe_cv,
    load_neutral_calibration_corpus,
    parse_args,
    run_part_c_basis_test_stage,
    run_part_c_donor_qwen_stage,
    run_probe_rosetta_basis,
    score_rosetta_atlas_methods,
    select_diverse_prototypes_greedy,
    split_b_eval_disjoint_and_stratified,
    transfer_component_matched_norm,
    vectorized_auroc_fp32,
)


# ---------------------------------------------------------------------------
# 1. Corpus Structure & Strict Disjointness
# ---------------------------------------------------------------------------


def test_corpora_structure_and_zero_overlap() -> None:
    corpus = build_24_concept_corpus(seed=42)
    neutral = build_neutral_wiki_corpus()
    nonverbal = build_nonverbalized_state_corpus()

    assert len(corpus["concepts"]) == 24
    assert tuple(corpus["concepts"]) == CONCEPT_NAMES
    assert len(corpus["A_discover_texts"]) == 24 * 20
    assert len(corpus["B_eval_texts"]) == 24 * 20

    for cname in CONCEPT_NAMES:
        a_spec = corpus["A_discover_indices"][cname]
        b_spec = corpus["B_eval_indices"][cname]
        assert len(a_spec["pos"]) == 20
        assert len(a_spec["neg"]) == 60
        assert len(b_spec["pos"]) == 20
        assert len(b_spec["neg"]) == 60
        assert set(a_spec["pos"]).isdisjoint(set(a_spec["neg"]))
        assert set(b_spec["pos"]).isdisjoint(set(b_spec["neg"]))

    # Non-verbalized corpus: 3 attributes x 20 pairs = 120 items, identical neutral suffix per pair
    assert len(nonverbal) == 120
    by_attr = {}
    for nv in nonverbal:
        by_attr.setdefault(nv.attribute, []).append(nv)
    assert set(by_attr.keys()) == {"real_vs_negated", "past_vs_future_tense", "formal_vs_casual_tone"}
    for attr, items in by_attr.items():
        assert len(items) == 40
        for p in range(20):
            pair = [it for it in items if it.pair_id == p]
            assert len(pair) == 2
            assert {pair[0].label, pair[1].label} == {0, 1}
            assert pair[0].shared_suffix == pair[1].shared_suffix
            assert pair[0].text.endswith(pair[0].shared_suffix)
            assert pair[1].text.endswith(pair[1].shared_suffix)
            assert pair[0].host_prompt == pair[1].host_prompt

    # Neutral corpus has all 108 passages and >3,100 non-initial words
    assert len(neutral) == 108
    total_words = sum(max(0, len(p.split()) - 1) for p in neutral)
    assert total_words >= 3100

    neutral_loaded, neutral_src = load_neutral_calibration_corpus(target_tokens=3600, dryrun_synthetic=True, seed=42)
    assert len(neutral_loaded) == 108
    assert "builtin_108" in neutral_src

    assert_zero_corpus_overlap(corpus, neutral, nonverbal)


def test_procrustes_rank_truncation_and_calibration_diagnostics() -> None:
    """BUG #4: Verify rank-truncated Procrustes eliminates nullspace completion and logs 80/20 + OOS metrics."""
    torch.manual_seed(101)
    n_fit, d_a, d_b = 24, 48, 40  # strictly rank-deficient: n_fit - 1 = 23 < min(48, 40)
    z_a = torch.randn(n_fit, d_a, dtype=torch.float32)
    true_R = sample_haar_orthogonal(d_b, d_a, seed=55)
    z_b = z_a @ true_R.T + 0.05 * torch.randn(n_fit, d_b, dtype=torch.float32)
    z_a_eval = torch.randn(10, d_a, dtype=torch.float32)

    pm = fit_procrustes(z_a, z_b, device="cpu", truncate_to_sample_rank=True)
    assert pm.metadata["truncated_to_sample_rank"] is True
    assert pm.rank == n_fit - 1
    assert abs(float((pm.R * pm.R).sum().item()) - float(n_fit - 1)) < 1e-3

    diag = evaluate_procrustes_calibration_diagnostics(
        z_a, z_b, pm, z_a_eval=z_a_eval, seed=42, device="cpu"
    )
    assert diag["truncated_to_sample_rank"] is True
    assert diag["semi_orth_err"] is None  # NaN cleanly mapped to JSON-safe None!
    assert diag["heldout_80_20_cos_mean"] is not None and math.isfinite(diag["heldout_80_20_cos_mean"])
    assert diag["eval_out_of_span_energy_A"] is not None and 0.0 <= diag["eval_out_of_span_energy_A"] <= 1.0
    # Strict JSON serialization must succeed with allow_nan=False
    json.dumps(diag, allow_nan=False)


def test_vectorized_auroc_exact_parity() -> None:
    torch.manual_seed(7)
    labels = np.array([1] * 15 + [0] * 45, dtype=np.int64)
    scores = torch.randn((60, 12), dtype=torch.float32)
    # Inject exact ties in two columns to test average-rank tie handling
    scores[:, 3] = torch.round(scores[:, 3] * 2.0) / 2.0
    scores[:, 7] = 1.0  # constant -> exact 0.5
    vec_auc = vectorized_auroc_fp32(scores, labels)
    for col in range(12):
        ref = auroc_score(labels, scores[:, col].numpy())
        assert abs(float(vec_auc[col].item()) - float(ref)) < 1e-6
    assert abs(float(vec_auc[7].item()) - 0.5) < 1e-6


# ---------------------------------------------------------------------------
# 2. Part A: ROSETTA-ATLAS order_2 Intersection & Hooks (Dense + MoE)
# ---------------------------------------------------------------------------


def test_rosetta_atlas_order2_intersection_and_wdown_gate() -> None:
    """Verify `order_2` accepts 7/8-active clean neuron, rejects 3/8-spike polysemantic neuron & anti-aligned write."""
    d_a, d_b, d_act = 16, 16, 5
    # Identity rotation R = I so geometry is transparent
    R = torch.eye(d_b, d_a, dtype=torch.float32)
    proc_map = ProcrustesMap(
        R=R,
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
    rand_R = sample_haar_orthogonal(d_b, d_a, seed=99)

    # Construct 8 prototypes with unit norm:
    #   dim 0 = +3 on 7 prototypes, 0 on prototype #7 (1 noisy outlier!) -> Neuron 0 fires on 7/8!
    #   dim 1 = +8 on first 3 prototypes, 0 on remaining 5 -> Neuron 1 fires strongly on only 3/8 (high centroid!)
    protos = torch.zeros((8, d_a), dtype=torch.float32)
    protos[:7, 0] = 3.0
    protos[7, 0] = 0.0
    protos[:3, 1] = 8.0
    protos[3:, 1] = 0.0
    # Add small orthogonal diversity dims 2..9 so RMSNorm stays well-behaved
    for i in range(8):
        protos[i, 2 + i] = 0.5

    # Build B's dense MLP weights:
    #   Neuron 0: reads dim 0 (fires on 7/8), w_down aligned (+e_10) -> TRUE CLEAN MATCH!
    #   Neuron 1: reads dim 1 (fires hugely on 3/8 only -> huge centroid, order_2 <= 0!) -> POLYSEMANTIC!
    #   Neuron 2: reads dim 0 (fires on 7/8), w_down ANTI-aligned (-e_10) -> REJECTED by max(0, cos)!
    #   Neuron 3: reads dim 0 (fires on 7/8), w_down orthogonal (e_11) -> REJECTED by max(0, cos)!
    #   Neuron 4: silent distractor
    w_gate = torch.zeros((d_act, d_b), dtype=torch.float32)
    w_up = torch.zeros((d_act, d_b), dtype=torch.float32)
    w_down = torch.zeros((d_b, d_act), dtype=torch.float32)

    for m, read_dim in ((0, 0), (1, 1), (2, 0), (3, 0), (4, 15)):
        w_gate[m, read_dim] = 2.0
        w_up[m, read_dim] = 2.0

    w_down[10, 0] = 1.0  # aligned with A's w_down (+e_10)
    w_down[10, 1] = 1.0  # aligned with A's w_down (+e_10)
    w_down[10, 2] = -1.0  # anti-aligned (-e_10)
    w_down[11, 3] = 1.0  # orthogonal (+e_11)
    w_down[12, 4] = 1.0

    w_down_a = torch.zeros(d_a)
    w_down_a[10] = 1.0
    w_gate_a = torch.zeros(d_a)
    w_gate_a[0] = 1.0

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
    b_w_down_u = F.normalize(w_down, dim=0)
    b_w_gate_u = F.normalize(w_gate, dim=-1)
    neut_a = torch.randn(64)
    neut_b_u = F.normalize(torch.randn(64, d_act), dim=0)

    scores = score_rosetta_atlas_methods(
        prototypes_A=protos,
        w_down_A_unit=w_down_a,
        w_gate_eff_A_unit=w_gate_a,
        anchor_neutral_act_A=neut_a,
        proc_map=proc_map,
        rand_R=rand_R,
        b_weights=b_weights,
        b_neutral_mean=torch.zeros(d_act),
        b_neutral_acts_centered_norm=neut_b_u,
        b_w_down_unit=b_w_down_u,
        b_w_gate_eff_unit=b_w_gate_u,
    )

    s_ros = scores["rosetta_atlas_k8"]
    s_cone = scores["rosetta_gate_cone_only"]
    s_cent = scores["centroid_k1"]

    # Neuron 0 MUST be #1 under rosetta_atlas_k8, strictly beating polysemantic Neuron 1 & anti-aligned Neuron 2!
    assert int(torch.argmax(s_ros).item()) == 0
    assert float(s_ros[0]) > 1.0
    assert float(s_ros[1]) < 0.05  # rejected by order_2 despite massive 3/8 burst!
    assert float(s_ros[2]) < 1e-5  # rejected by max(0, cos) despite identical gate cone!
    assert float(s_ros[3]) < 1e-5  # rejected by orthogonal w_down!

    # Under rosetta_gate_cone_only, Neurons 0, 2, 3 all pass order_2 while polysemantic Neuron 1 fails!
    assert float(s_cone[0]) > 1.0 and float(s_cone[2]) > 1.0
    assert float(s_cone[1]) < 0.05

    # Meanwhile centroid_k1 gets FOOLED by polysemantic Neuron 1's massive 3/8 spike!
    assert float(s_cent[1]) > float(s_cent[0])


def test_greedy_diverse_prototypes_selects_distinct_spread() -> None:
    torch.manual_seed(0)
    # Create 12 duplicates of e_0 + 7 orthogonal basis directions e_1..e_7
    d = 16
    cands = torch.zeros((19, d), dtype=torch.float32)
    acts = torch.ones(19, dtype=torch.float32) * 5.0
    for i in range(12):
        cands[i, 0] = 1.0
        acts[i] = 10.0 - 0.01 * i  # slightly higher activations on identical duplicates
    for j in range(7):
        cands[12 + j, 1 + j] = 1.0
        acts[12 + j] = 8.0 - 0.01 * j

    protos, sel_idx = select_diverse_prototypes_greedy(cands, acts, mu_A=torch.zeros(d), k=8)
    assert protos.shape == (8, d)
    assert len(set(sel_idx)) == 8
    # Must pick 1 from the duplicate cluster + all 7 orthogonal directions (pairwise cos near 0)!
    off_diag_cos = (F.normalize(protos, dim=-1) @ F.normalize(protos, dim=-1).T) - torch.eye(8)
    assert float(off_diag_cos.abs().max().item()) < 0.25


def test_rosetta_atlas_moe_unrouted_masking_and_order4() -> None:
    """BUG #6/#7: MoE masks unrouted experts to delta=0 (blocking negative-mean false positives) and uses order_4."""
    d_a, d_b = 16, 16
    n_exp, d_exp = 3, 2
    d_total = n_exp * d_exp
    R = torch.eye(d_b, d_a, dtype=torch.float32)
    proc_map = ProcrustesMap(
        R=R,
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
    rand_R = sample_haar_orthogonal(d_b, d_a, seed=77)

    # 8 prototypes with top_k=1 routing:
    #   - Expert 0 gets routed on prototypes 0..3 (4/8 = top-half -> MUST PASS order_4!)
    #   - Expert 1 gets routed on prototypes 4..6 (3/8 < top-half -> MUST FAIL order_4 despite huge spike!)
    #   - Expert 2 gets routed on prototype 7 ONLY (1/8) AND has huge negative mu_bg = -10.0!
    #     Without unrouted masking, 7/8 unrouted prototypes had delta = 0 - (-10) = +10 -> FALSE #1!
    protos = torch.zeros((8, d_a), dtype=torch.float32)
    protos[0:4, 0] = 4.0  # routes to expert 0
    protos[4:7, 1] = 8.0  # routes to expert 1
    protos[7:8, 2] = 4.0  # routes to expert 2
    for i in range(8):
        protos[i, 4 + i] = 0.25

    router_w = torch.zeros((n_exp, d_b), dtype=torch.float32)
    router_w[0, 0] = 5.0
    router_w[1, 1] = 5.0
    router_w[2, 2] = 5.0

    w_gate_e = torch.zeros((n_exp, d_exp, d_b), dtype=torch.float32)
    w_up_e = torch.zeros((n_exp, d_exp, d_b), dtype=torch.float32)
    w_down_e = torch.zeros((n_exp, d_b, d_exp), dtype=torch.float32)

    # Expert 0, neuron 0 (flat id 0): fires on 4/8 prototypes with aligned w_down (+e_13) -> TRUE MATCH!
    w_gate_e[0, 0, 0] = 2.0
    w_up_e[0, 0, 0] = 2.0
    w_down_e[0, 13, 0] = 1.0
    # Expert 0, neuron 1 (flat id 1): anti-aligned w_down (-e_13) -> rejected
    w_gate_e[0, 1, 0] = 2.0
    w_up_e[0, 1, 0] = 2.0
    w_down_e[0, 13, 1] = -1.0
    # Expert 1, neuron 0 (flat id 2): huge 3/8 burst, aligned w_down (+e_13) -> rejected by order_4!
    w_gate_e[1, 0, 1] = 3.0
    w_up_e[1, 0, 1] = 3.0
    w_down_e[1, 13, 0] = 1.0
    w_down_e[1, 14, 1] = 1.0
    # Expert 2, neuron 0 (flat id 4): unrouted on 7/8 prototypes, negative mu_bg=-10, aligned w_down (+e_13)!
    w_gate_e[2, 0, 2] = 0.1
    w_up_e[2, 0, 2] = 0.1
    w_down_e[2, 13, 0] = 1.0
    w_down_e[2, 14, 1] = 1.0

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
    mu_bg = torch.zeros(d_total)
    mu_bg[4] = -10.0  # negative-mean neuron in unrouted Expert 2!

    w_down_a = torch.zeros(d_a)
    w_down_a[13] = 1.0
    w_gate_a = torch.zeros(d_a)
    w_gate_a[0] = 1.0

    scores = score_rosetta_atlas_methods(
        prototypes_A=protos,
        w_down_A_unit=w_down_a,
        w_gate_eff_A_unit=w_gate_a,
        anchor_neutral_act_A=torch.randn(32),
        proc_map=proc_map,
        rand_R=rand_R,
        b_weights=b_weights,
        b_neutral_mean=mu_bg,
        b_neutral_acts_centered_norm=F.normalize(torch.randn(32, d_total), dim=0),
        b_w_down_unit=F.normalize(w_down_flat, dim=0, eps=1e-12),
        b_w_gate_eff_unit=F.normalize(w_gate_flat, dim=-1, eps=1e-12),
    )

    s_ros = scores["rosetta_atlas_k8"]
    s_cone = scores["rosetta_gate_cone_only"]
    # Neuron 0 (4/8 routed, aligned) MUST beat BOTH 3/8-spike Neuron 2 AND unrouted negative-mean Neuron 4!
    assert int(torch.argmax(s_ros).item()) == 0
    assert float(s_ros[0]) > 1.0
    assert float(s_ros[2]) <= 1e-6  # 3/8-routed burst rejected by order_4!
    assert float(s_ros[4]) <= 1e-6  # unrouted negative-mean neuron masked to delta=0!
    assert float(s_cone[4]) <= 1e-6


def test_part_a_disjoint_oracle_split_and_stratified_causal_negatives() -> None:
    """BUG #10/#11: Verify 50/50 disjoint B_oracle_sel/B_oracle_test AND 23/23 stratified causal negatives."""
    corpus = build_24_concept_corpus(seed=42)
    b_idx = corpus["B_eval_indices"]
    concepts = corpus["concepts"]
    snippet_to_c = {int(i): c for c in concepts for i in b_idx[c]["pos"]}

    for cname in concepts:
        sp = split_b_eval_disjoint_and_stratified(b_idx, concepts, cname, seed=42)
        assert len(sp["pos_sel"]) == 10
        assert len(sp["neg_sel"]) == 30
        assert len(sp["pos_test"]) == 10
        assert len(sp["neg_test"]) == 30
        sel_all = set(sp["pos_sel"]) | set(sp["neg_sel"])
        test_all = set(sp["pos_test"]) | set(sp["neg_test"])
        assert sel_all.isdisjoint(test_all)
        assert set(sp["pos_sel"]) | set(sp["pos_test"]) == set(b_idx[cname]["pos"])
        assert set(sp["neg_sel"]) | set(sp["neg_test"]) == set(b_idx[cname]["neg"])

        # Causal eval is strictly inside B_oracle_test and covers ALL 23 non-target concepts evenly (1 each)!
        assert sp["causal_pos"] == sp["pos_test"]
        assert set(sp["causal_neg"]).issubset(set(sp["neg_test"]))
        assert len(sp["causal_neg"]) == 23
        neg_concepts = [snippet_to_c[i] for i in sp["causal_neg"]]
        assert set(neg_concepts) == set(concepts) - {cname}
        assert len(neg_concepts) == len(set(neg_concepts)) == 23


def test_zero_ablate_neurons_hook_dense_and_moe() -> None:
    for target_moe in (False, True):
        _, _, model_b, tok_b, _ = build_synthetic_probe3_models(
            device=torch.device("cpu"), dtype=torch.float32, target_moe=target_moe, seed=11
        )
        adapter_b = inspect_model(model_b, warn_on_post_norm=False)
        ids = torch.tensor([tok_b("The bridge spans the quiet river valley.", add_special_tokens=True)["input_ids"]])
        with torch.no_grad():
            logits_clean = model_b(input_ids=ids).logits.clone()
            w_b = _extract_mlp_spec_weights_fp32(adapter_b, layer_idx=4, device="cpu")
            # Strided ablation hits active neurons across experts in MoE and across hidden units in Dense
            ablate_idx = torch.arange(0, w_b["d_total"], 2, dtype=torch.long)
            with ZeroAblateNeuronsHook(adapter_b, layer_idx=4, neuron_indices=ablate_idx, mlp_weights=w_b) as hook:
                logits_abl = model_b(input_ids=ids).logits.clone()
            assert hook.fired_count > 0
            logits_after = model_b(input_ids=ids).logits.clone()

            # Non-firing hook MUST raise AssertionError loudly!
            with pytest.raises(AssertionError, match="never fired"):
                with ZeroAblateNeuronsHook(adapter_b, layer_idx=4, neuron_indices=ablate_idx, mlp_weights=w_b):
                    pass

            # Full-layer ablation MUST zero the entire MLP block output to <1e-5 on BOTH Dense and MoE!
            all_idx = torch.arange(w_b["d_total"], dtype=torch.long)
            mlp_outs: list[torch.Tensor] = []

            def _cap_mlp_out(mod: torch.nn.Module, inp: object, out: object) -> None:
                t = out[0] if isinstance(out, tuple) else out
                mlp_outs.append(t.detach().float().clone())  # type: ignore[union-attr]

            with ZeroAblateNeuronsHook(adapter_b, layer_idx=4, neuron_indices=all_idx, mlp_weights=w_b) as hook_all:
                h_cap = adapter_b.get_layer(4).mlp_block.register_forward_hook(_cap_mlp_out)
                try:
                    model_b(input_ids=ids)
                finally:
                    h_cap.remove()
            assert hook_all.fired_count > 0
            assert float(mlp_outs[0].abs().max().item()) < 1e-5

        # Ablation must strictly change logits, and removal must restore bit-exact clean logits!
        assert float((logits_clean - logits_abl).abs().max().item()) > 1e-5
        assert float((logits_clean - logits_after).abs().max().item()) == 0.0


def test_zero_ablate_hook_fused3d_moe_args_and_kwargs() -> None:
    """BUG #9: Verify fused_3d MoE ZeroAblateNeuronsHook handles positional, swapped, and kwargs calls + fired_count."""
    torch.manual_seed(19)
    d_model, n_exp, d_exp, top_k = 16, 4, 8, 2

    class _Fused3DExperts(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate_up_proj = torch.nn.Parameter(torch.randn(n_exp, 2 * d_exp, d_model) * 0.2)
            self.down_proj = torch.nn.Parameter(torch.randn(n_exp, d_model, d_exp) * 0.2)
            self.act_fn = torch.nn.SiLU()

        def forward(
            self,
            hidden_states: torch.Tensor,
            top_k_index: torch.Tensor,
            top_k_weights: torch.Tensor,
        ) -> torch.Tensor:
            out = torch.zeros_like(hidden_states)
            for e in range(n_exp):
                mask = top_k_index == e
                if not bool(mask.any().item()):
                    continue
                rows, cols = torch.nonzero(mask, as_tuple=True)
                u = hidden_states[rows]
                gu = F.linear(u, self.gate_up_proj[e])
                g, up = gu[:, :d_exp], gu[:, d_exp:]
                a = self.act_fn(g) * up * top_k_weights[rows, cols].unsqueeze(-1)
                out.index_add_(0, rows, a @ self.down_proj[e].T)
            return out

    class _MiniFusedMoeBlock(torch.nn.Module):
        def __init__(self, call_style: str) -> None:
            super().__init__()
            self.call_style = call_style
            self.gate = torch.nn.Linear(d_model, n_exp, bias=False)
            self.experts = _Fused3DExperts()
            self.top_k = top_k
            self.norm_topk_prob = True

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            b, t, d = x.shape
            flat = x.reshape(-1, d)
            probs = F.softmax(self.gate(flat), dim=-1)
            w, idx = torch.topk(probs, k=top_k, dim=-1)
            w = w / w.sum(dim=-1, keepdim=True)
            if self.call_style == "positional":
                y = self.experts(flat, idx, w)
            elif self.call_style == "kwargs":
                y = self.experts(hidden_states=flat, top_k_index=idx, top_k_weights=w)
            else:
                y = self.experts(flat, top_k_index=idx, top_k_weights=w)
            return y.reshape(b, t, d)

    class _MiniLayer(torch.nn.Module):
        def __init__(self, call_style: str) -> None:
            super().__init__()
            self.mlp = _MiniFusedMoeBlock(call_style)
            self.post_attention_layernorm = torch.nn.LayerNorm(d_model)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.mlp(x)

    class _MiniModel(torch.nn.Module):
        def __init__(self, call_style: str) -> None:
            super().__init__()
            self.layers = torch.nn.ModuleList([_MiniLayer(call_style)])
            self.embed_tokens = torch.nn.Embedding(32, d_model)

    class _MiniWrapper(torch.nn.Module):
        def __init__(self, call_style: str) -> None:
            super().__init__()
            self.model = _MiniModel(call_style)
            self.lm_head = torch.nn.Linear(d_model, 32, bias=False)

    for style in ("positional", "kwargs", "mixed"):
        wrapper = _MiniWrapper(style)
        adapter = inspect_model(wrapper, warn_on_post_norm=False)
        assert adapter.get_layer(0).experts_format == "fused_3d"
        x = torch.randn(2, 5, d_model)
        all_idx = torch.arange(n_exp * d_exp, dtype=torch.long)
        with torch.no_grad():
            with ZeroAblateNeuronsHook(adapter, layer_idx=0, neuron_indices=all_idx) as hook:
                out_abl = wrapper.model.layers[0].mlp(x)
        assert hook.fired_count == 1
        assert float(out_abl.abs().max().item()) < 1e-5


# ---------------------------------------------------------------------------
# 3. Part B: Exact Jacobian Subspace & Orthogonal J-Space Decomposition
# ---------------------------------------------------------------------------


def test_exact_jacobian_subspace_and_orthogonal_split() -> None:
    model_a, tok_a, _, _, _ = build_synthetic_probe3_models(
        device=torch.device("cpu"), dtype=torch.float32, target_moe=False, seed=13
    )
    ids = torch.tensor(tok_a("The capital of France is Paris and the capital of Japan is", add_special_tokens=True)["input_ids"])
    j_info = compute_exact_layer_jacobian_subspace(
        model_a, ids, layer_idx=3, target_pos=-1, ans_pos=-1, top_m_logits=32, max_k=32
    )
    P_J = j_info["P_J"]
    # BUG #15: Mean-centering top-32 logit rows yields exact max contrast rank 31 (no zero-SV null vector!)
    assert j_info["jacobian_row_centered"] is True
    assert 0.0 <= j_info["common_shift_energy_frac"] <= 1.0
    assert P_J.shape == (48, 31)
    gram_err = float(torch.linalg.norm(P_J.T @ P_J - torch.eye(31)).item())
    assert gram_err < 1e-4

    # Verify mean-centering kills a massive uniform logit-shift direction completely!
    torch.manual_seed(5)
    u_shift = F.normalize(torch.randn(1, 48, dtype=torch.float64), dim=-1)
    j_contrast = torch.randn(32, 48, dtype=torch.float64)
    j_contrast = j_contrast - (j_contrast @ u_shift.T) * u_shift  # orthogonal to u_shift
    j_raw = 100.0 * u_shift.expand(32, 48) + j_contrast
    j_centered = j_raw - j_raw.mean(dim=0, keepdim=True)
    _, _, vh_c = torch.linalg.svd(j_centered, full_matrices=False)
    p_c = vh_c[:31, :].T
    assert float((p_c.T @ u_shift.T).abs().max().item()) < 1e-10

    # Verify exact orthogonal decomposition for k in {8, 16, 32} + raw unrescaled random split controls!
    mu_a = torch.randn(48) * 0.2
    for k in (8, 16, 32):
        sp = decompose_j_space_split(j_info["h_target"], mu_a, P_J, k=k, seed=k)
        assert sp["recon_err"] < 1e-5
        assert sp["orth_cos"] < 1e-5
        assert abs((sp["j_energy_frac"] + sp["non_j_energy_frac"]) - 1.0) < 1e-5
        # Norm-matched random split MUST match J-space norms, while raw random split reconstructs delta exactly!
        assert abs(float(torch.linalg.norm(sp["delta_rand_k"]).item()) - sp["norm_j"]) < 1e-5
        assert abs(float(torch.linalg.norm(sp["delta_rand_rem"]).item()) - sp["norm_non_j"]) < 1e-5
        assert float(torch.linalg.norm((sp["delta_rand_k_raw"] + sp["delta_rand_rem_raw"]) - sp["delta_full"]).item()) < 1e-5

    # Verify matched-norm transfer across dimensions (48 -> 40) AND returned rescale factor!
    R = sample_haar_orthogonal(40, 48, seed=17)
    pmap = ProcrustesMap(
        R=R, mu_A=mu_a, mu_B=torch.randn(40) * 0.3, s_pk=1.35, s_pull=1.0, s_push=1.0, d_A=48, d_B=40, n_train=64, rank=40
    )
    sp16 = decompose_j_space_split(j_info["h_target"], mu_a, P_J, k=16, seed=16)
    h_full, sc_full = transfer_component_matched_norm(
        sp16["delta_full"], sp16["delta_full"], pmap, match_norm=False, return_scale=True
    )
    h_j, sc_j = transfer_component_matched_norm(
        sp16["delta_j"], sp16["delta_full"], pmap, match_norm=True, return_scale=True
    )
    h_non_j, sc_non_j = transfer_component_matched_norm(
        sp16["delta_non_j"], sp16["delta_full"], pmap, match_norm=True, return_scale=True
    )
    assert sc_full == 1.0
    assert sc_j > 1.0 and sc_non_j >= 1.0
    n_full = float(torch.linalg.norm(h_full - pmap.mu_B).item())
    assert abs(float(torch.linalg.norm(h_j - pmap.mu_B).item()) - n_full) < 1e-5
    assert abs(float(torch.linalg.norm(h_non_j - pmap.mu_B).item()) - n_full) < 1e-5


def test_l2_logistic_probe_cv_separable_and_null() -> None:
    rng = np.random.default_rng(123)
    n_pairs = 20
    d = 64
    signal_dir = rng.normal(size=d)
    signal_dir /= np.linalg.norm(signal_dir)

    X_rows, y_rows, p_rows = [], [], []
    for pid in range(n_pairs):
        base = rng.normal(scale=0.5, size=d)
        X_rows.append(base - 2.0 * signal_dir)
        y_rows.append(0)
        p_rows.append(pid)
        X_rows.append(base + 2.0 * signal_dir)
        y_rows.append(1)
        p_rows.append(pid)

    X = np.stack(X_rows, axis=0)
    pb = fit_l2_logistic_probe_cv(X, y_rows, p_rows, n_folds=5, reg_lambda=10.0)
    assert pb["native_acc"] >= 0.95
    assert pb["native_auroc"] >= 0.98

    # Transferred states preserving the signal direction score high; pure noise scores ~0.5
    X_good = X + rng.normal(scale=0.3, size=X.shape)
    X_noise = rng.normal(scale=1.0, size=X.shape)
    res_good = eval_probe_cv_on_transferred(pb, X_good, y_rows)
    res_noise = eval_probe_cv_on_transferred(pb, X_noise, y_rows)
    assert res_good["auroc"] >= 0.95
    assert 0.25 <= res_noise["auroc"] <= 0.75


# ---------------------------------------------------------------------------
# 4. Part C: Llama-Scope JumpReLU SAE Exact Parity & Q_{2Pi} Write-Norm Invariance
# ---------------------------------------------------------------------------


def test_llama_scope_jumprelu_sae_exact_saelens_parity_and_safetensors_fallback(tmp_path: Path) -> None:
    """Verify unit-norm folded LlamaScopeJumpReLUSAE matches SAELens raw formula bit-for-bit."""
    torch.manual_seed(21)
    d_model, d_sae = 32, 128
    theta = 0.38671875
    avg_norm = 12.125
    s = math.sqrt(d_model) / avg_norm

    w_dec_raw = torch.randn(d_model, d_sae, dtype=torch.float32)  # [d_model, d_sae]
    # Non-unit decoder norms matching real Llama-Scope checkpoints!
    col_norms = torch.linspace(0.3, 2.5, d_sae)
    w_dec_raw = F.normalize(w_dec_raw, dim=0) * col_norms.unsqueeze(0)
    w_enc_raw = torch.randn(d_sae, d_model, dtype=torch.float32) * 0.25
    b_enc_raw = torch.randn(d_sae, dtype=torch.float32) * 0.2
    b_dec_raw = torch.randn(d_model, dtype=torch.float32) * 0.1

    sae = LlamaScopeJumpReLUSAE(
        encoder_weight=w_enc_raw,
        encoder_bias=b_enc_raw,
        decoder_weight=w_dec_raw,
        decoder_bias=b_dec_raw,
        jump_relu_threshold=theta,
        dataset_avg_norm_in=avg_norm,
        dataset_avg_norm_out=avg_norm,
        apply_decoder_bias_to_pre_encoder=False,
        sparsity_include_decoder_norm=True,
    )

    # Every decoder atom in W_dec_unit must have exact unit L2 norm!
    unit_norms = torch.linalg.norm(sae.W_dec_unit, dim=-1)
    assert float((unit_norms - 1.0).abs().max().item()) < 1e-6

    # Compare against explicit SAELens reference implementation!
    x = torch.randn(16, d_model, dtype=torch.float32) * 2.5
    x_hat_ours, c_ours, metrics = sae.forward_with_metrics(x)

    # Reference SAELens equations (verified from pretrained_sae_loaders.py):
    W_enc_ref = w_enc_raw.T * s
    W_dec_ref = w_dec_raw.T / s
    b_dec_ref = b_dec_raw / s
    thresh_ref = (theta * s) / torch.linalg.norm(w_dec_raw.T, dim=-1)  # == theta / ||W_dec_ref||
    h_pre_ref = x @ W_enc_ref + b_enc_raw
    f_ref = F.relu(h_pre_ref) * (h_pre_ref > thresh_ref).float()
    x_hat_ref = f_ref @ W_dec_ref + b_dec_ref

    assert float((x_hat_ours - x_hat_ref).abs().max().item()) < 1e-5
    assert bool(torch.equal((c_ours > 0.0), (f_ref > 0.0)))
    assert math.isfinite(metrics["mean_l0"]) and math.isfinite(metrics["r2"])

    # Also verify pure-PyTorch safetensors reader roundtrip!
    st_file = tmp_path / "mini.safetensors"
    t1 = torch.randn(4, 8, dtype=torch.float32)
    t2 = torch.randn(8, dtype=torch.bfloat16)
    b1 = t1.contiguous().view(torch.uint8).numpy().tobytes()
    b2 = t2.contiguous().view(torch.uint8).numpy().tobytes()
    hdr = json.dumps(
        {
            "a": {"dtype": "F32", "shape": [4, 8], "data_offsets": [0, len(b1)]},
            "b": {"dtype": "BF16", "shape": [8], "data_offsets": [len(b1), len(b1) + len(b2)]},
        }
    ).encode("utf-8")
    st_file.write_bytes(struct.pack("<Q", len(hdr)) + hdr + b1 + b2)
    loaded = _load_safetensors_tensors(st_file)
    assert torch.allclose(loaded["a"], t1)
    assert torch.equal(loaded["b"], t2)


def test_q2pi_write_norm_invariance_across_bases_and_modes() -> None:
    """Verify exact fp32 write-norm invariance ||dx_q2pi|| == ||dx_native|| and exact k == D identity."""
    torch.manual_seed(33)
    d_model = 48
    grad_x = torch.randn(6, d_model, dtype=torch.float32)

    for bname, d_basis in (("swiglu", 96), ("sae", 192), ("svd", 48)):
        w_raw = torch.randn(d_model, d_basis, dtype=torch.float32)
        W_unit = F.normalize(w_raw, dim=0)
        delta_c = torch.randn(6, d_basis, dtype=torch.float32)
        tr = make_q2pi_transform(layer_idx=16, d_act=d_basis, seed=42, tag=f"test_{bname}")

        for mode in ("blind", "jlens"):
            for k in (4, 16, 32):
                dx_nat, norm_nat, _ = compute_basis_sparse_delta(
                    delta_c, W_unit, grad_x, k=k, mode=mode, use_q2pi=False, q2pi_transform=tr
                )
                dx_rot, norm_rot, stats = compute_basis_sparse_delta(
                    delta_c, W_unit, grad_x, k=k, mode=mode, use_q2pi=True, q2pi_transform=tr
                )
                # Exact per-row write-norm matching!
                actual_rot_norm = torch.linalg.norm(dx_rot, dim=-1)
                assert float((actual_rot_norm - norm_nat).abs().max().item()) < 1e-4
                assert stats["max_norm_mismatch"] < 1e-4
                # At k < D, Q_{2Pi} must actually select a different write direction than native!
                cos_nat_rot = F.cosine_similarity(dx_nat, dx_rot, dim=-1).mean().item()
                assert cos_nat_rot < 0.99

            # At k == D, Q_{2Pi} must reconstruct the EXACT native full write delta!
            dx_full_nat, _, _ = compute_basis_sparse_delta(
                delta_c, W_unit, grad_x, k=d_basis, mode=mode, use_q2pi=False, q2pi_transform=tr
            )
            dx_full_rot, _, _ = compute_basis_sparse_delta(
                delta_c, W_unit, grad_x, k=d_basis, mode=mode, use_q2pi=True, q2pi_transform=tr
            )
            assert float((dx_full_nat - dx_full_rot).abs().max().item()) < 1e-4


def test_part_c_effective_nonzero_delta_c_and_empty_alias_skip() -> None:
    """BUG #25/#26: Verify SAE effective-nonzero logging (binding vs L0 saturation) and clean empty-alias skipping."""
    torch.manual_seed(41)
    d_model, d_sae = 32, 128
    W_unit = F.normalize(torch.randn(d_model, d_sae), dim=0)
    grad_x = torch.randn(4, d_model)
    # Construct sparse delta_c with exact L0=12 nonzero coords per row!
    delta_c = torch.zeros(4, d_sae)
    delta_c[:, :12] = torch.randn(4, 12).sign() * (1.0 + torch.rand(4, 12))
    tr = make_q2pi_transform(layer_idx=16, d_act=d_sae, seed=7, tag="sae_l0_test")

    _, _, st_bind = compute_basis_sparse_delta(delta_c, W_unit, grad_x, k=8, mode="blind", use_q2pi=False, q2pi_transform=tr)
    _, _, st_sat = compute_basis_sparse_delta(delta_c, W_unit, grad_x, k=32, mode="blind", use_q2pi=False, q2pi_transform=tr)
    _, _, st_rot = compute_basis_sparse_delta(delta_c, W_unit, grad_x, k=32, mode="blind", use_q2pi=True, q2pi_transform=tr)
    assert abs(st_bind["mean_effective_nonzero_delta_c"] - 8.0) < 1e-6
    assert st_bind["frac_items_k_saturated"] == 0.0
    assert abs(st_sat["mean_effective_nonzero_delta_c"] - 12.0) < 1e-6
    assert st_sat["frac_items_k_saturated"] == 1.0
    assert st_rot["mean_effective_nonzero_delta_c"] > st_sat["mean_effective_nonzero_delta_c"]

    # Inject a FactRecord with empty possible_answers into Part C and confirm clean skip (never gold_tid = 0!)
    model_a, tok_a, model_b, tok_b, sae_a = build_synthetic_probe3_models(
        device=torch.device("cpu"), dtype=torch.float32, target_moe=False, seed=42
    )
    c_data = build_part_c_facts_and_fit_pool(dryrun_synthetic=True, n_test_pool=6, n_fit=56, seed=42)
    base_rec = c_data["test_candidates"][0]
    bad_rec = replace(
        base_rec,
        fact_id="bad_empty_alias_fact",
        obj="",
        possible_answers=[],
    )
    c_data_bad = {
        "fit_records": c_data["fit_records"],
        "test_candidates": [bad_rec] + list(c_data["test_candidates"]),
    }
    c_donor = run_part_c_donor_qwen_stage(model_b, tok_b, c_data=c_data_bad, donor_layer=2, batch_size=8)
    res_c = run_part_c_basis_test_stage(
        model_a,
        tok_a,
        sae_a,
        c_data=c_data_bad,
        c_donor=c_donor,
        layer_perturb=3,
        layer_basis=4,
        n_eval_target=4,
        k_grid=(4, 16),
        seed=42,
        batch_size=8,
        max_new_tokens=2,
    )
    summ_c = res_c["summary"]
    assert summ_c["n_skipped_empty_alias_tokenization"] >= 1
    assert "bad_empty_alias_fact" in summ_c["skipped_fact_ids"]
    assert summ_c["n_eval"] == 4


# ---------------------------------------------------------------------------
# 5. End-to-End `--dryrun-synthetic` Verification (Dense->Dense & Dense->MoE)
# ---------------------------------------------------------------------------


def test_dryrun_synthetic_end_to_end_dense_all_parts(tmp_path: Path) -> None:
    out_dir = tmp_path / "dryrun_dense"
    t0 = time.perf_counter()
    args = parse_args(["--dryrun-synthetic", "--output-dir", str(out_dir), "--seed", "42"])
    summary = run_probe_rosetta_basis(args)
    elapsed = time.perf_counter() - t0

    assert elapsed < 5.0, f"Synthetic dryrun took {elapsed:.2f}s (expected <5s CPU execution)"
    summary_file = out_dir / "rosetta_basis_summary.json"
    details_file = out_dir / "rosetta_basis_details.jsonl"
    assert summary_file.exists()
    assert details_file.exists()

    # BUG #28: Incremental checkpoint JSONs written after each part!
    for ckpt_name in ("part_a.json", "part_b.json", "part_c.json"):
        ckpt_p = out_dir / ckpt_name
        assert ckpt_p.exists(), f"Missing incremental checkpoint {ckpt_name}"
        ckpt_data = json.loads(ckpt_p.read_text(encoding="utf-8"))
        assert "summary" in ckpt_data and "details" in ckpt_data

    loaded = json.loads(summary_file.read_text(encoding="utf-8"))
    detail_lines = [json.loads(line) for line in details_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(detail_lines) > 0

    # Part A assertions
    res_a = loaded["results"]["part_a_rosetta_atlas"]
    assert "L3->L3" in res_a and "L4->L4" in res_a
    for pair_data in res_a.values():
        assert pair_data["target_kind"] == "dense"
        assert pair_data["rosetta_order_stat"] == "order_2"
        assert pair_data["oracle_split"] == "disjoint_50_50_B_oracle_sel_vs_B_oracle_test"
        assert pair_data["min_causal_neg_concepts_covered"] == 3
        assert math.isfinite(pair_data["procrustes_heldout_cos"])
        assert 0.0 <= pair_data["procrustes_out_of_span_energy_A"] <= 1.0
        for m in PART_A_METHODS:
            assert m in pair_data["methods"]
            auc = pair_data["methods"][m]["mean_coalition_top5_auroc"]
            assert 0.0 <= auc <= 1.0
            assert math.isfinite(pair_data["methods"][m]["causal_concept_margin_drop"])
        assert "random_16" in pair_data["methods"]

    # Part B assertions
    res_b = loaded["results"]["part_b_j_space_split"]
    b1 = res_b["B1_factual_2hop"]
    assert "L3->L2" in b1["by_donor_layer"] and "L4->L2" in b1["by_donor_layer"]
    for ld in b1["by_donor_layer"].values():
        assert ld["jacobian_row_centered"] is True
        assert math.isfinite(ld["procrustes_heldout_cos"])
        for k_tag in ("k8", "k16", "k32"):
            assert ld["j_subspace_diagnostics"][k_tag]["max_recon_err"] < 1e-4
            assert ld["j_subspace_diagnostics"][k_tag]["max_orth_cos"] < 1e-4
        for arm in (
            "full",
            "j_space_only_k16",
            "non_j_remainder_k16",
            "rand_k16",
            "rand_remainder_k16",
            "j_space_only_k16_raw",
            "non_j_remainder_k16_raw",
            "rand_k16_raw",
            "rand_rem_k16_raw",
            "shuffled_r",
        ):
            assert arm in ld["arms"]
            assert math.isfinite(ld["arms"][arm]["net_delta_lp0"])
            assert math.isfinite(ld["arms"][arm]["mean_transfer_rescale_factor"])
            assert math.isfinite(ld["arms"][arm]["mean_total_rescale_from_raw"])
        assert ld["arms"]["rand_k16_raw"]["mean_transfer_rescale_factor"] == 1.0
        assert ld["arms"]["rand_rem_k16_raw"]["mean_transfer_rescale_factor"] == 1.0

    b2 = res_b["B2_nonverbal_probe"]
    assert set(b2["qwen_native_5fold_cv"]["per_attribute"].keys()) == {
        "real_vs_negated",
        "past_vs_future_tense",
        "formal_vs_casual_tone",
    }
    assert "qwen_self_swap_ceiling" in b2
    assert 0.0 <= b2["qwen_self_swap_ceiling"]["mean_auroc"] <= 1.0
    for ld in b2["by_donor_layer"].values():
        assert ld["jacobian_row_centered"] is True
        for arm in (
            "full",
            "j_space_only_k16",
            "non_j_remainder_k16",
            "rand_k16",
            "j_space_only_k16_raw",
            "non_j_remainder_k16_raw",
            "rand_k16_raw",
            "rand_rem_k16_raw",
            "shuffled_r",
        ):
            assert 0.0 <= ld["arms"][arm]["mean_auroc"] <= 1.0
            assert math.isfinite(ld["arms"][arm]["mean_transfer_rescale_factor"])

    # Part C assertions
    res_c = loaded["results"]["part_c_plato_basis_test"]
    assert math.isfinite(res_c["procrustes_heldout_cos"])
    assert math.isfinite(res_c["sae_diagnostics"]["clean"]["mean_l0"])
    assert math.isfinite(res_c["sae_diagnostics"]["clean"]["r2"])
    assert "effective_nonzero_delta_c_by_k" in res_c["sae_diagnostics"]
    assert "sparsity_binding_note" in res_c["sae_diagnostics"]
    assert res_c["n_skipped_empty_alias_tokenization"] == 0
    for bname in ("swiglu_mlp", "llama_scope_sae", "w_down_svd", "w_down_svd_resid"):
        assert bname in res_c["bases"]
        for mode in ("blind", "jlens"):
            for k_val in res_c["k_grid"]:
                ent = res_c["bases"][bname]["matched_k"][mode][f"k{k_val}"]
                assert ent["q2pi_null"]["max_q2pi_norm_mismatch"] < 1e-4
                assert math.isfinite(ent["basis_advantage_net_delta_lp0"])
                assert math.isfinite(ent["native"]["mean_effective_nonzero_delta_c"])


def test_dryrun_synthetic_part_a_target_moe(tmp_path: Path) -> None:
    out_dir = tmp_path / "dryrun_moe"
    args = parse_args(
        [
            "--dryrun-synthetic",
            "--dryrun-target-moe",
            "--parts",
            "A",
            "--output-dir",
            str(out_dir),
            "--seed",
            "42",
        ]
    )
    summary = run_probe_rosetta_basis(args)
    assert (out_dir / "part_a.json").exists()
    res_a = summary["results"]["part_a_rosetta_atlas"]
    assert "L3->L3" in res_a
    assert res_a["L3->L3"]["target_kind"] == "moe"
    assert res_a["L3->L3"]["rosetta_order_stat"] == "order_4_top_half_routed"
    assert res_a["L3->L3"]["d_total_B"] == 6 * 16
    assert 0.0 <= res_a["L3->L3"]["methods"]["rosetta_atlas_k8"]["mean_coalition_top5_auroc"] <= 1.0
    assert math.isfinite(res_a["L3->L3"]["methods"]["rosetta_atlas_k8"]["causal_concept_margin_drop"])
