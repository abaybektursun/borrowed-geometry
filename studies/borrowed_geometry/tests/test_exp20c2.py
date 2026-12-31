"""Unit tests for Exp 20C-2 — Zero-Data Circuit-Preserving Layer Pruning."""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.nn as nn
from transformers import (
    GenerationConfig,
    LlamaConfig,
    LlamaForCausalLM,
    Olmo2Config,
    Olmo2ForCausalLM,
    Qwen3Config,
    Qwen3ForCausalLM,
)

from studies.borrowed_geometry.experiments.exp19c_health_card_calibration import (
    compute_shortgpt_layer_order,
)
from studies.borrowed_geometry.experiments.exp20b_track_b_sota_head_to_head import (
    _score_next_token_candidates_batched,
)
from studies.borrowed_geometry.experiments.exp20c_circuit_pruning import (
    DEFAULT_PRUNING_MODELS,
    SELECTION_METHODS,
    _BypassLayer,
    _get_decoder_layers,
    _pack_candidate_batch,
    _score_packed_candidate_batch,
    build_fast_mchi_det_inputs,
    build_fast_wt2_ref_cache,
    bypass_layers_ctx,
    compute_mchi_det_from_components,
    compute_prune_counts,
    eval_heldout_multikey_passkey_3k,
    fast_mchi_det_score,
    fast_wt2_kld_score,
    main as exp20c_main,
    make_dry_pruning_model,
    phi_sym,
    release_fast_wt2_ref_cache,
    run_pass0_and_all_selections,
)
from studies.borrowed_geometry.experiments.run_exp20c2_aws import (
    DEFAULT_INSTANCE_TYPE,
    DEFAULT_MAX_HOURS,
    DEFAULT_S3_PREFIX,
    build_pg_launch_command,
    main as aws_runner_main,
)


def _dummy_wt2_data(tok, n_toks: int = 192) -> tuple[list[str], list[int], str]:
    txt = (
        "The transformer processes tokens sequentially using attention heads and feed-forward blocks. "
        "Algorithmic induction and multi-hop pointer circuits occupy sparse layers across depth. "
    ) * 20
    ids = tok.encode(txt, add_special_tokens=False)[:n_toks]
    return [txt[:300]] * 6, ids, txt


def test_bypass_layers_ctx_identity_equivalence_and_reversibility() -> None:
    """Verify exact identity skipping (use_cache=False & model.generate use_cache=True) and full restoration."""
    torch.manual_seed(20311)
    arch_models: list[tuple[str, nn.Module]] = [
        (
            "Llama",
            LlamaForCausalLM(
                LlamaConfig(
                    vocab_size=128,
                    hidden_size=32,
                    intermediate_size=64,
                    num_hidden_layers=6,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    pad_token_id=0,
                    bos_token_id=1,
                    eos_token_id=2,
                )
            ).eval(),
        ),
        (
            "Qwen3",
            Qwen3ForCausalLM(
                Qwen3Config(
                    vocab_size=128,
                    hidden_size=32,
                    intermediate_size=64,
                    num_hidden_layers=6,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    head_dim=16,
                    pad_token_id=0,
                    bos_token_id=1,
                    eos_token_id=2,
                )
            ).eval(),
        ),
        (
            "OLMo2",
            Olmo2ForCausalLM(
                Olmo2Config(
                    vocab_size=128,
                    hidden_size=32,
                    intermediate_size=64,
                    num_hidden_layers=6,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    pad_token_id=0,
                    bos_token_id=1,
                    eos_token_id=2,
                )
            ).eval(),
        ),
    ]

    x = torch.tensor([[1, 5, 10, 15, 20, 25], [0, 0, 1, 7, 14, 21]], dtype=torch.long)
    mask = torch.tensor([[1, 1, 1, 1, 1, 1], [0, 0, 1, 1, 1, 1]], dtype=torch.long)
    gen_cfg = GenerationConfig(
        do_sample=False, max_new_tokens=6, pad_token_id=0, eos_token_id=2, use_cache=True
    )
    drop_indices = [1, 3, 4]

    for arch_name, model in arch_models:
        layers = _get_decoder_layers(model)
        orig_layer_ids = [id(layer) for layer in layers]
        with torch.no_grad():
            base_logits = model(input_ids=x, attention_mask=mask, use_cache=False).logits.clone()
            base_gen = model.generate(input_ids=x, attention_mask=mask, generation_config=gen_cfg)

        # Ground-truth reference: zero o_proj and down_proj on a deep copy
        ref_model = copy.deepcopy(model).eval()
        ref_layers = _get_decoder_layers(ref_model)
        with torch.no_grad():
            for li in drop_indices:
                ref_layers[li].self_attn.o_proj.weight.zero_()
                ref_layers[li].mlp.down_proj.weight.zero_()
            ref_logits = ref_model(input_ids=x, attention_mask=mask, use_cache=False).logits.clone()
            ref_gen = ref_model.generate(input_ids=x, attention_mask=mask, generation_config=gen_cfg)

        # Verify bypass_layers_ctx matches zeroed-residual reference identically & actually changes output
        with bypass_layers_ctx(model, drop_indices):
            for li in drop_indices:
                assert isinstance(layers[li], _BypassLayer), f"{arch_name} L{li} not bypassed"
            with torch.no_grad():
                byp_logits = model(input_ids=x, attention_mask=mask, use_cache=False).logits.clone()
                byp_gen = model.generate(input_ids=x, attention_mask=mask, generation_config=gen_cfg)

        assert float((byp_logits - base_logits).abs().max().item()) > 1e-5, f"{arch_name} bypass had no effect"
        assert float((byp_logits - ref_logits).abs().max().item()) == 0.0, f"{arch_name} forward mismatch"
        assert torch.equal(byp_gen, ref_gen), f"{arch_name} generate(use_cache=True) mismatch"

        # Verify exact module & logit restoration on normal exit
        assert [id(layer) for layer in layers] == orig_layer_ids
        with torch.no_grad():
            restored_logits = model(input_ids=x, attention_mask=mask, use_cache=False).logits.clone()
            restored_gen = model.generate(input_ids=x, attention_mask=mask, generation_config=gen_cfg)
        assert float((restored_logits - base_logits).abs().max().item()) == 0.0
        assert torch.equal(restored_gen, base_gen)

        # Verify exact restoration even when an exception fires inside the context manager
        with pytest.raises(RuntimeError, match="boom"):
            with bypass_layers_ctx(model, [2]):
                assert isinstance(layers[2], _BypassLayer)
                raise RuntimeError("boom")
        assert [id(layer) for layer in layers] == orig_layer_ids

    # Verify empty list is no-op and out-of-range raises IndexError
    m0 = arch_models[0][1]
    with bypass_layers_ctx(m0, []):
        pass
    with pytest.raises(IndexError):
        with bypass_layers_ctx(m0, [99]):
            pass

    # Verify tuple-returning decoder layer compatibility (transformers 4.x style)
    class _TupleLayer(nn.Module):
        def forward(self, hidden_states: torch.Tensor, *args, **kwargs) -> tuple[torch.Tensor]:
            return (hidden_states * 2.0,)

    class _TupleModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_TupleLayer(), _TupleLayer(), _TupleLayer()])

        def forward(self, h: torch.Tensor) -> torch.Tensor:
            for lyr in self.layers:
                out = lyr(h)
                assert isinstance(out, tuple)
                h = out[0]
            return h

    tm = _TupleModel()
    h0 = torch.ones(2, 4)
    assert torch.allclose(tm(h0), h0 * 8.0)
    with bypass_layers_ctx(tm, [1]):
        assert torch.allclose(tm(h0), h0 * 4.0)
    assert torch.allclose(tm(h0), h0 * 8.0)


def test_fast_mchi_det_determinism_formula_and_fast_kld() -> None:
    """Verify bit-for-bit determinism of fast_mchi_det_score, exact phi_sym formula, and fast_wt2_kld_score."""
    # Exact closed-form check for phi_sym(m) = sigmoid(m / 6.0) and M-CHI-det
    assert phi_sym(0.0) == pytest.approx(0.5, abs=1e-12)
    assert phi_sym(6.0) == pytest.approx(1.0 / (1.0 + math.exp(-1.0)), abs=1e-12)
    assert 0.0 <= phi_sym(-500.0) <= 1e-12
    assert 1.0 - 1e-12 <= phi_sym(500.0) <= 1.0

    det = compute_mchi_det_from_components(0.90, 6.0, 0.70, 3.0, 0.80, 0.0)
    exp_c1 = 0.5 * 0.90 + 0.5 * (1.0 / (1.0 + math.exp(-1.0)))
    exp_c2 = 0.5 * 0.70 + 0.5 * (1.0 / (1.0 + math.exp(-0.5)))
    exp_c4 = 0.5 * 0.80 + 0.5 * 0.5
    assert det["mchi_det"] == pytest.approx(100.0 * (exp_c1 + exp_c2 + exp_c4) / 3.0, abs=1e-12)

    dev = torch.device("cpu")
    model, tok = make_dry_pruning_model(dev, num_layers=8, seed=20312)
    prebuilt = build_fast_mchi_det_inputs(tok, seed=20260701, dry=True)

    # Bit-for-bit determinism across repeated calls
    s1 = fast_mchi_det_score(model, tok, prebuilt, dev)
    s2 = fast_mchi_det_score(model, tok, prebuilt, dev)
    assert s1 == s2
    assert 0.0 <= s1["mchi_det"] <= 100.0

    # Verify bypassing layers produces a different score and restores cleanly
    with bypass_layers_ctx(model, [2, 4]):
        s_byp = fast_mchi_det_score(model, tok, prebuilt, dev)
    assert s_byp["mchi_det"] != s1["mchi_det"]
    s3 = fast_mchi_det_score(model, tok, prebuilt, dev)
    assert s3 == s1

    # Verify vectorized packed scorer matches Exp 20B batched scorer
    prompts = [
        ("alpha beta gamma", 20, [20, 21, 22, 23]),
        ("short one", 25, [24, 25, 26, 27, 28]),
        ("a much longer synthetic prompt with several extra tokens", 30, [29, 30, 31]),
    ]
    ref_sc = _score_next_token_candidates_batched(model, tok, prompts, device=dev, batch_size=4)
    packed = _pack_candidate_batch(tok, prompts)
    vec_acc, vec_margin = _score_packed_candidate_batch(model, packed, dev)
    assert vec_acc == pytest.approx(ref_sc["cand_acc"], abs=1e-5)
    assert vec_margin == pytest.approx(ref_sc["cand_logit_margin"], abs=1e-5)

    # Verify fast_wt2_kld_score is exact 0.0 on intact and strictly > 0.0 on bypassed layers
    _, wt2_ids, _ = _dummy_wt2_data(tok)
    fast_ref = build_fast_wt2_ref_cache(model, wt2_ids, device=dev, chunk_len=32, n_chunks=2, batch_size=2)
    k0 = fast_wt2_kld_score(model, fast_ref, dev)
    assert k0["fast_wt2_kld"] == 0.0
    assert k0["n_tokens"] == 2 * 31
    with bypass_layers_ctx(model, [2, 5]):
        k1 = fast_wt2_kld_score(model, fast_ref, dev)
    assert k1["fast_wt2_kld"] > 1e-6
    release_fast_wt2_ref_cache(fast_ref)
    assert fast_ref["batches"] == []


def test_prune_counts_and_all_six_selection_methods() -> None:
    """Verify exact k_15/k_25 counts, Pass 0 anatomy table, candidate pool 1..L-2, and all 6 methods."""
    assert compute_prune_counts(36) == (5, 9)  # Qwen3-4B & Qwen3-8B
    assert compute_prune_counts(32) == (5, 8)  # Llama-3.1-8B & OLMo-2-7B
    assert compute_prune_counts(8) == (1, 2)   # Dry model

    dev = torch.device("cpu")
    model, tok = make_dry_pruning_model(dev, num_layers=8, seed=20313)
    wt2_texts, wt2_ids, _ = _dummy_wt2_data(tok)
    fast_ref = build_fast_wt2_ref_cache(model, wt2_ids, device=dev, chunk_len=32, n_chunks=2, batch_size=2)
    prebuilt = build_fast_mchi_det_inputs(tok, seed=20260701, dry=True)

    sel = run_pass0_and_all_selections(
        model,
        tok,
        wt2_texts=wt2_texts,
        fast_ref_cache=fast_ref,
        prebuilt_mchi_inputs=prebuilt,
        device=dev,
    )

    assert sel["n_layers"] == 8
    assert sel["candidate_layers"] == [1, 2, 3, 4, 5, 6]
    assert sel["k_15"] == 1
    assert sel["k_25"] == 2

    # Pass 0 anatomy table completeness
    anatomy = sel["layer_anatomy"]
    assert len(anatomy) == 6
    assert [r["layer"] for r in anatomy] == [1, 2, 3, 4, 5, 6]
    for r in anatomy:
        for req_k in (
            "shortgpt_bi",
            "loo_wt2_kld",
            "loo_wt2_ppl",
            "loo_delta_mchi_det",
            "loo_delta_c1",
            "loo_delta_c2",
            "loo_delta_c4",
        ):
            assert req_k in r and math.isfinite(float(r[req_k]))

    # ShortGPT order must exactly match Exp 19C compute_shortgpt_layer_order!
    exp19_order = compute_shortgpt_layer_order(model, tok, wt2_texts, device=dev)
    assert sel["selections"]["shortgpt_bi"]["order_k25"] == exp19_order[:2]

    # All 6 methods: exact counts, valid candidate pool (never 0 or L-1), prefix consistency
    assert set(sel["selections"].keys()) == set(SELECTION_METHODS)
    for m in SELECTION_METHODS:
        sm = sel["selections"][m]
        assert len(sm["order_k25"]) == 2
        assert len(set(sm["order_k25"])) == 2
        assert len(sm["layers_15"]) == 1
        assert len(sm["layers_25"]) == 2
        assert sm["layers_15"] == sm["order_k25"][:1]
        assert sm["layers_25"] == sm["order_k25"][:2]
        assert all(1 <= li <= 6 for li in sm["order_k25"])
        assert 0 not in sm["order_k25"] and 7 not in sm["order_k25"]

    # Step 1 of greedy methods MUST match Pass 0 LOO winner!
    assert sel["selections"]["wt2_kld_greedy"]["order_k25"][0] == sel["selections"]["wt2_kld_loo"]["order_k25"][0]
    assert sel["selections"]["mchi_det_greedy"]["order_k25"][0] == sel["selections"]["mchi_det_loo"]["order_k25"][0]

    # Greedy traces must log step-by-step cumulative metrics
    for gm in ("wt2_kld_greedy", "mchi_det_greedy", "two_axis_greedy"):
        tr = sel["selections"][gm]["greedy_trace"]
        assert isinstance(tr, list) and len(tr) == 2
        for st_idx, entry in enumerate(tr, start=1):
            assert entry["step"] == st_idx
            assert entry["chosen_layer"] == sel["selections"][gm]["order_k25"][st_idx - 1]
            assert "cum_fast_wt2_kld" in entry
            assert "cum_fast_mchi_det" in entry
            assert "step_elapsed_sec" in entry
            if gm == "two_axis_greedy":
                assert "chosen_rank_kld" in entry
                assert "chosen_rank_mchi" in entry
                assert "chosen_rank_sum" in entry


def test_two_axis_greedy_exact_min_sum_rank_and_mchi_tiebreak() -> None:
    """Verify two_axis_greedy minimizes rank_kld + rank_mchi and tie-breaks strictly by rank_mchi."""
    dev = torch.device("cpu")
    model, tok = make_dry_pruning_model(dev, num_layers=6, seed=20314)  # candidates = [1, 2, 3, 4], k_25 = 2
    wt2_texts, wt2_ids, _ = _dummy_wt2_data(tok)
    fast_ref = build_fast_wt2_ref_cache(model, wt2_ids, device=dev, chunk_len=32, n_chunks=2, batch_size=2)
    prebuilt = build_fast_mchi_det_inputs(tok, seed=20260701, dry=True)

    # Craft deterministic layer scores on step 1:
    #   L1: KLD=0.10 (rank 1), M-CHI drop=0.40 (rank 4) -> sum = 5
    #   L2: KLD=0.30 (rank 3), M-CHI drop=0.10 (rank 1) -> sum = 4  <-- TIE sum=4, rank_mchi=1 (MUST WIN!)
    #   L3: KLD=0.20 (rank 2), M-CHI drop=0.20 (rank 2) -> sum = 4  <-- TIE sum=4, rank_mchi=2
    #   L4: KLD=0.40 (rank 4), M-CHI drop=0.30 (rank 3) -> sum = 7
    kld_table = {1: 0.10, 2: 0.30, 3: 0.20, 4: 0.40}
    mchi_drop_table = {1: 0.40, 2: 0.10, 3: 0.20, 4: 0.30}

    def _active_bypassed(m: nn.Module) -> frozenset[int]:
        layers = _get_decoder_layers(m)
        return frozenset(i for i, lyr in enumerate(layers) if isinstance(lyr, _BypassLayer))

    def _fake_kld(m: nn.Module, _ref, _dev) -> dict[str, float]:
        byp = _active_bypassed(m)
        val = sum(kld_table.get(i, 0.0) for i in byp)
        return {"fast_wt2_kld": float(val), "fast_wt2_ppl": float(10.0 + val), "n_tokens": 62}

    def _fake_mchi(m: nn.Module, _tok, _pre, _dev) -> dict[str, float]:
        byp = _active_bypassed(m)
        drop = sum(mchi_drop_table.get(i, 0.0) for i in byp)
        score = 80.0 - drop
        return {
            "mchi_det": float(score),
            "c1_sym": score / 100.0,
            "c2_sym": score / 100.0,
            "c4_det": score / 100.0,
            "c1_acc": 0.8,
            "c1_margin": 1.0,
            "c2_acc": 0.8,
            "c2_margin": 1.0,
            "c4_acc": 0.8,
            "c4_margin": 1.0,
        }

    with (
        patch("studies.borrowed_geometry.experiments.exp20c_circuit_pruning.fast_wt2_kld_score", side_effect=_fake_kld),
        patch("studies.borrowed_geometry.experiments.exp20c_circuit_pruning.fast_mchi_det_score", side_effect=_fake_mchi),
    ):
        sel = run_pass0_and_all_selections(
            model, tok, wt2_texts=wt2_texts, fast_ref_cache=fast_ref, prebuilt_mchi_inputs=prebuilt, device=dev
        )

    assert sel["selections"]["wt2_kld_greedy"]["order_k25"][0] == 1
    assert sel["selections"]["mchi_det_greedy"]["order_k25"][0] == 2
    # Two-axis tiebreak between L2 (sum=4, rank_mchi=1) and L3 (sum=4, rank_mchi=2) -> MUST pick L2!
    assert sel["selections"]["two_axis_greedy"]["order_k25"][0] == 2
    tr0 = sel["selections"]["two_axis_greedy"]["greedy_trace"][0]
    assert tr0["chosen_rank_kld"] == 3.0
    assert tr0["chosen_rank_mchi"] == 1.0
    assert tr0["chosen_rank_sum"] == 4.0


def test_multikey_passkey_3k_and_full_dry_pipeline_and_aws_runner(tmp_path: Path) -> None:
    """End-to-end verification of MultiKey-Passkey-3K, exp20c_circuit_pruning --dry, --resume, and run_exp20c2_aws --dry-run."""
    # 1) Direct test of MultiKey-Passkey-3K probe
    dev = torch.device("cpu")
    model, tok = make_dry_pruning_model(dev, num_layers=6, seed=20315)
    _, _, haystack = _dummy_wt2_data(tok)
    mk_res = eval_heldout_multikey_passkey_3k(model, tok, haystack, device=dev, n_items=4, dry=True)
    assert mk_res["n_items"] == 2
    assert mk_res["n_keys"] == 4
    assert 0.0 <= mk_res["heldout_multikey_3k_acc"] <= 1.0

    # 2) Full exp20c_circuit_pruning.py --dry end-to-end
    out_cli = tmp_path / "exp20c_cli_dry"
    rc = exp20c_main(["--out-dir", str(out_cli), "--device", "cpu", "--dtype", "float32", "--dry"])
    assert rc == 0
    assert (out_cli / "summary.json").exists()
    assert (out_cli / "summary.md").exists()
    assert (out_cli / "model_dry_pruning_8l.json").exists()
    assert (out_cli / "anatomy_dry_pruning_8l.json").exists()

    summ = json.loads((out_cli / "summary.json").read_text())
    assert summ["experiment"] == "exp20c_circuit_pruning"
    assert summ["selection_methods"] == list(SELECTION_METHODS)
    assert len(summ["records"]) == 13  # 1 intact + 6 methods x 2 prune pcts

    mdata = summ["per_model"]["dry_pruning_8l"]
    assert mdata["n_layers"] == 8
    assert mdata["k_15"] == 1
    assert mdata["k_25"] == 2
    assert len(mdata["layer_anatomy"]) == 6
    assert mdata["n_unique_checkpoints_evaluated"] + mdata["n_deduplicated_reused"] == 13
    assert mdata["n_deduplicated_reused"] >= 2  # step-1 greedy equals LOO for wt2 & mchi -> guaranteed dedup at 15%!

    # Check intact baseline exact 0.0 divergence & deltas
    intact_recs = [r for r in summ["records"] if r["method"] == "intact"]
    assert len(intact_recs) == 1
    assert intact_recs[0]["token_kld"] == 0.0
    assert intact_recs[0]["n_pruned_layers"] == 0
    assert intact_recs[0]["delta_downstream_pp"] == 0.0

    # Check candidate pool invariant across every single pruned record
    for rec in summ["records"]:
        if rec["method"] != "intact":
            expected_k = 1 if rec["prune_pct"] == 15 else 2
            assert rec["n_pruned_layers"] == expected_k
            assert 0 not in rec["pruned_layers_sorted"]
            assert 7 not in rec["pruned_layers_sorted"]
            assert all(k in rec for k in ("mchi_v2", "mchi_sym", "mchi_det", "wt2_ppl", "token_kld"))

    # Check method_comparison structure for both 15% and 25%
    for pct_key in ("15pct", "25pct"):
        tbl = summ["method_comparison"]["by_prune_pct"][pct_key]
        assert set(tbl.keys()) == set(SELECTION_METHODS)
        for m in SELECTION_METHODS:
            assert tbl[m]["n_models"] == 1
            assert "gain_vs_shortgpt_downstream_pp" in tbl[m]

    md_text = (out_cli / "summary.md").read_text()
    assert "15% Layer Pruning Head-to-Head" in md_text
    assert "25% Layer Pruning Head-to-Head" in md_text
    assert "Pass 0 Layer-Wise Anatomy Dissociation" in md_text

    # 3) Verify --resume reloads completed model cleanly
    rc_resume = exp20c_main(
        ["--out-dir", str(out_cli), "--device", "cpu", "--dtype", "float32", "--resume", "--dry"]
    )
    assert rc_resume == 0

    # 4) Verify AWS runner defaults, pg launch command, and --dry-run execution
    assert DEFAULT_INSTANCE_TYPE == "g6e.xlarge"
    assert DEFAULT_MAX_HOURS == 3.0
    assert DEFAULT_S3_PREFIX == "results/exp20c_circuit_pruning"
    assert len(DEFAULT_PRUNING_MODELS) == 4
    pg_cmd = build_pg_launch_command()
    assert "--type" in pg_cmd and "g6e.xlarge" in pg_cmd
    assert "--budget-min" in pg_cmd and "180" in pg_cmd
    assert "--s3-prefix" in pg_cmd and "results/exp20c_circuit_pruning" in pg_cmd

    out_aws = tmp_path / "exp20c_aws_dry"
    rc_aws = aws_runner_main(["--out", str(out_aws), "--dry-run"])
    assert rc_aws == 0
    assert (out_aws / "summary.json").exists()
    assert (out_aws / "summary.md").exists()
