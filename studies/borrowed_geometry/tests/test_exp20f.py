"""Unit tests for Exp 20F — SOTA Head-to-Head & Confound-Closure Kill-Tests (Stages A–E) + AWS Orchestrator."""
from __future__ import annotations

import json
import math
import sys
import types
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from studies.borrowed_geometry.experiments.exp20b_track_b_sota_head_to_head import (
    _load_exp20b_corpora,
)
from studies.borrowed_geometry.experiments.exp20c_circuit_pruning import (
    _BypassLayer,
    _get_decoder_layers,
    bypass_layers_ctx,
    make_dry_pruning_model,
)
from studies.borrowed_geometry.experiments.exp20d_pruning_ablations_and_repair import (
    build_heal_train_chunks,
)
from studies.borrowed_geometry.experiments.exp20f_sota_and_confound_closure import (
    HARVESTED_MCHI_MASKS,
    _LinearReplaceLayer,
    compute_longppl_reference_cache,
    compute_mean_depth,
    compute_stage_e_correlations,
    eval_longppl_candidate,
    fit_and_apply_linear_replacement,
    fit_linear_replacements,
    group_contiguous_segments,
    linear_replace_layers_ctx,
    main as exp20f_main,
    run_stage_e_longppl,
    sample_depth_matched_random_mask,
    sample_uniform_random_mask,
    select_gdpruner_greedy,
    select_replaceme_contiguous_block,
    select_sleb_full_train,
)
from studies.borrowed_geometry.experiments.run_exp20f_aws import (
    build_pg_launch_command,
    main as run_exp20f_aws_main,
)


# ---------------------------------------------------------------------------
# 1. Disjoint Haystack Split (`disjoint_haystack=True` vs legacy `False`)
# ---------------------------------------------------------------------------

def test_disjoint_haystack_zero_paragraph_overlap_and_legacy_preservation() -> None:
    """Verify `disjoint_haystack=True` slices `wt2_texts[240:]` with zero overlap and guards `len <= 240`."""
    dev = torch.device("cpu")
    _model, tok = make_dry_pruning_model(dev, num_layers=8, seed=20601)

    # Dry mode disjointness
    corp_dry = _load_exp20b_corpora(tok, n_gsm=2, n_arc=2, dry=True, disjoint_haystack=True)
    assert corp_dry["disjoint_haystack"] is True
    assert set(corp_dry["wt2_texts"]).isdisjoint(set(corp_dry["haystack_texts"]))

    # Mocked non-dry WT2 validation with 300 unique paragraphs (>120 chars each)
    wt2_rows = [
        {"text": f"Paragraph {i:04d}: " + ("unique prose sentence about computational geometry " * 4)}
        for i in range(300)
    ]
    gsm_rows = [{"question": "What is 2 + 2?", "answer": "2 + 2 = 4. #### 4"} for _ in range(4)]
    arc_rows = [
        {"question": "Sky color?", "choices": {"text": ["Blue", "Green", "Red", "Black"]}, "answerKey": "A"}
        for _ in range(4)
    ]

    def _fake_load(path: str, name: str, split: str):
        if path == "Salesforce/wikitext":
            assert split == "validation"
            return wt2_rows
        if path == "openai/gsm8k":
            return gsm_rows
        if path == "allenai/ai2_arc":
            return arc_rows
        raise AssertionError(f"Unexpected dataset {(path, name, split)}")

    fake_ds = types.ModuleType("datasets")
    fake_ds.load_dataset = _fake_load  # type: ignore[attr-defined]
    with patch.dict(sys.modules, {"datasets": fake_ds}):
        corp_disjoint = _load_exp20b_corpora(tok, n_gsm=2, n_arc=2, dry=False, disjoint_haystack=True)
        corp_legacy = _load_exp20b_corpora(tok, n_gsm=2, n_arc=2, dry=False, disjoint_haystack=False)

    eval_240 = set(corp_disjoint["wt2_texts"][:240])
    hay_disjoint = corp_disjoint["haystack_texts"]
    assert len(hay_disjoint) == 60
    assert eval_240.isdisjoint(hay_disjoint), "Disjoint haystack overlapped wt2_texts[:240]!"
    assert corp_disjoint["disjoint_haystack"] is True
    # Legacy default still slices wt2_texts[40:] (260 paragraphs) for rescore reproducibility
    assert len(corp_legacy["haystack_texts"]) == 260
    assert corp_legacy["disjoint_haystack"] is False

    # Guard: len(wt2_texts) <= 240 must raise AssertionError under disjoint_haystack=True
    wt2_short = wt2_rows[:200]
    def _fake_load_short(path: str, name: str, split: str):
        if path == "Salesforce/wikitext":
            return wt2_short
        return _fake_load(path, name, split)

    fake_ds_short = types.ModuleType("datasets")
    fake_ds_short.load_dataset = _fake_load_short  # type: ignore[attr-defined]
    with patch.dict(sys.modules, {"datasets": fake_ds_short}):
        with pytest.raises(AssertionError, match="len\\(wt2_texts\\) > 240"):
            _load_exp20b_corpora(tok, n_gsm=2, n_arc=2, dry=False, disjoint_haystack=True)


# ---------------------------------------------------------------------------
# 2. `gsm8k_clean_wt2` Prompt Masking & Zero `"Answer:"` Sanity
# ---------------------------------------------------------------------------

def test_gsm8k_clean_wt2_masked_prompt_and_format_neutral() -> None:
    """Verify `gsm8k_clean_wt2` produces `(input_ids, labels)` pairs with `-100` prompt masks."""
    dev = torch.device("cpu")
    _model, tok = make_dry_pruning_model(dev, num_layers=8, seed=20602)
    chunks, meta = build_heal_train_chunks(tok, heal_mix="gsm8k_clean_wt2", seq_len=32, n_chunks_needed=6, dry=True)
    assert meta["prompt_masked"] is True
    for idx in range(0, len(chunks), 2):
        g_ids, g_lbl = chunks[idx]
        w_ids, w_lbl = chunks[idx + 1]
        assert -100 in g_lbl
        assert any(x != -100 for x in g_lbl[1:])
        assert w_lbl == w_ids


# ---------------------------------------------------------------------------
# 3. Stage A — Full-Calibration `SLEB` (`select_sleb_full_train`) on `WT2-train`
# ---------------------------------------------------------------------------

def test_select_sleb_full_train_uses_train_split_and_logs_geometry() -> None:
    """Verify `select_sleb_full_train` strictly loads `Salesforce/wikitext` `split='train'` and runs cleanly."""
    dev = torch.device("cpu")
    model, tok = make_dry_pruning_model(dev, num_layers=8, seed=20603)

    load_calls: list[tuple[str, str, str]] = []

    def _fake_load(path: str, name: str, split: str):
        load_calls.append((path, name, split))
        assert path == "Salesforce/wikitext" and name == "wikitext-2-raw-v1" and split == "train"
        return [
            {"text": "The transformer decoder processes language tokens through multi-head attention. " * 6}
            for _ in range(32)
        ]

    fake_ds = types.ModuleType("datasets")
    fake_ds.load_dataset = _fake_load  # type: ignore[attr-defined]
    with patch.dict(sys.modules, {"datasets": fake_ds}):
        res = select_sleb_full_train(
            model,
            tok,
            device=dev,
            k_15=1,
            k_25=2,
            n_chunks=4,
            seq_len=32,
            batch_size=2,
            old_sleb_val_15=[3],
            old_sleb_val_25=[3, 4],
            dry=False,
        )

    assert load_calls == [("Salesforce/wikitext", "wikitext-2-raw-v1", "train")]
    assert res["method"] == "sleb_full_train"
    assert res["calibration_split"] == "Salesforce/wikitext:wikitext-2-raw-v1:train"
    assert res["n_calibration_chunks"] == 4
    assert res["n_calibration_tokens"] == 4 * 31
    assert len(res["layers_15"]) == 1 and len(res["layers_25"]) == 2
    assert {0, 7}.isdisjoint(res["pruned_25"])
    assert 0.0 <= res["jaccard_vs_old_val_sleb_25"] <= 1.0
    assert 0.0 <= res["middle_core_share_25"] <= 1.0
    assert "step0_endpoint_nll" in res


# ---------------------------------------------------------------------------
# 4. Stage B — Depth-Matched Random Masks (`sample_depth_matched_random_mask`)
# ---------------------------------------------------------------------------

def test_sample_depth_matched_random_mask_tolerance_and_exclusion() -> None:
    """Verify depth-matched masks hit `<= 0.02` depth tolerance across real L=32 & L=36 models and exclude mchi."""
    for mkey, n_L in (
        ("qwen25_3b_inst", 36),
        ("olmo2_7b_inst", 32),
        ("llama31_8b_inst", 32),
        ("qwen3_8b", 36),
    ):
        for pct_key in ("layers_15", "layers_25"):
            mchi_mask = HARVESTED_MCHI_MASKS[mkey][pct_key]
            k = len(mchi_mask)
            target_d = compute_mean_depth(mchi_mask, n_L)
            excluded = [mchi_mask]
            sampled_sets = []
            for s_idx in range(3):
                out = sample_depth_matched_random_mask(
                    n_L, k, target_d, seed=20260710 + s_idx * 97, exclude_masks=excluded, tol=0.015
                )
                layers = out["layers"]
                assert len(layers) == k and len(set(layers)) == k
                assert {0, n_L - 1}.isdisjoint(layers)
                assert frozenset(layers) != frozenset(mchi_mask)
                assert out["abs_depth_diff"] <= 0.02, f"Depth mismatch for {mkey}/{pct_key}: {out}"
                assert abs(compute_mean_depth(layers, n_L) - target_d) <= 0.02
                excluded.append(layers)
                sampled_sets.append(frozenset(layers))
            # All 3 depth-matched seeds are pairwise distinct
            assert len(set(sampled_sets)) == 3

        u_out = sample_uniform_random_mask(n_L, len(HARVESTED_MCHI_MASKS[mkey]["layers_25"]), seed=20260799)
        assert {0, n_L - 1}.isdisjoint(u_out["layers"])


# ---------------------------------------------------------------------------
# 5. Stage C — `ReplaceMe` Training-Free Closed-Form Linear Replacement
# ---------------------------------------------------------------------------

def test_replaceme_linear_replacement_r2_on_synthetic_linear_and_zero_drift() -> None:
    """Verify closed-form Ridge `T` achieves `R^2 > 0.9` on a synthetic linear layer and restores `0.0` drift."""
    dev = torch.device("cpu")
    model, tok = make_dry_pruning_model(dev, num_layers=8, seed=20605)
    orig_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # Grouping helper sanity
    assert group_contiguous_segments([6, 2, 3, 5, 4]) == [[2, 3, 4, 5, 6]]
    assert group_contiguous_segments([13, 6, 29, 34, 28, 9, 23, 22, 30]) == [
        [6], [9], [13], [22, 23], [28, 29, 30], [34]
    ]

    # Build synthetic calibration chunks
    cal_chunks = [[1 + ((i * 7 + j * 13) % 250) for j in range(32)] for i in range(6)]
    eval_inp = torch.tensor([cal_chunks[0]], dtype=torch.long)
    with torch.no_grad():
        intact_logits_before = model(input_ids=eval_inp, use_cache=False).logits.clone()

    # 1. Exact synthetic linear layer test -> closed-form T must achieve R^2 > 0.99!
    class _PureLinearBlock(nn.Module):
        def __init__(self, d: int, seed: int) -> None:
            super().__init__()
            g = torch.Generator().manual_seed(seed)
            self.W = nn.Parameter(torch.eye(d) + 0.15 * torch.randn(d, d, generator=g))

        def forward(self, hidden_states: torch.Tensor, *args, **kwargs):
            return hidden_states @ self.W

    layers = _get_decoder_layers(model)
    orig_l3 = layers[3]
    try:
        layers[3] = _PureLinearBlock(64, seed=42)
        with torch.no_grad():
            target_logits_lin = model(input_ids=eval_inp, use_cache=False).logits.clone()

        ctx, fit_info = fit_and_apply_linear_replacement(
            model, tok, pruned_layers=[3], cal_chunks=cal_chunks, ridge_lambda=1e-4, device=dev, batch_size=2
        )
        assert fit_info["segments"] == [[3]]
        assert fit_info["mean_r2"] > 0.99, f"Expected R^2 > 0.99 on exact linear layer, got {fit_info}"
        assert fit_info["segment_stats"][0]["mse"] < 0.01 * fit_info["segment_stats"][0]["baseline_var_mse"]

        with ctx, torch.no_grad():
            assert isinstance(layers[3], _LinearReplaceLayer)
            replaced_logits = model(input_ids=eval_inp, use_cache=False).logits.clone()
        # Replaced logits closely match exact linear layer logits!
        assert float((replaced_logits - target_logits_lin).abs().max().item()) < 0.2
        assert layers[3] is not None and not isinstance(layers[3], _LinearReplaceLayer)
    finally:
        layers[3] = orig_l3

    # 1b. Identity-centered residual Ridge preserves exact identity skip (T u = u) on unseen OOD directions
    fit_id = fit_linear_replacements(
        model, pruned_layers=[3], cal_chunks=cal_chunks[:1], ridge_lambda=1e-2, device=dev, batch_size=1
    )
    T_id = fit_id["segment_transforms"][0][1].float()
    # With 32 tokens in d=64, there is an exact >=32-D nullspace where T_id must act as identity (||T||_F >= sqrt(32))
    assert float(torch.linalg.norm(T_id).item()) > math.sqrt(32.0)

    # 2. Canonical contiguous selector + multi-segment replacement on intact Llama(L=8) with exact 0.0 drift!
    sel_rep = select_replaceme_contiguous_block(model, cal_chunks, k=2, device=dev, batch_size=2)
    assert len(sel_rep["pruned_layers"]) == 2
    assert sel_rep["pruned_layers"][1] == sel_rep["pruned_layers"][0] + 1
    assert {0, 7}.isdisjoint(sel_rep["pruned_layers"])

    fit_multi = fit_linear_replacements(
        model, pruned_layers=[2, 3, 5], cal_chunks=cal_chunks, ridge_lambda=1e-2, device=dev, batch_size=2
    )
    assert fit_multi["segments"] == [[2, 3], [5]]
    assert len(fit_multi["segment_transforms"]) == 2
    with linear_replace_layers_ctx(model, fit_multi["segment_transforms"]), torch.no_grad():
        assert isinstance(layers[2], _LinearReplaceLayer)
        assert isinstance(layers[3], _BypassLayer)
        assert isinstance(layers[5], _LinearReplaceLayer)
        out_multi = model(input_ids=eval_inp, use_cache=False).logits
        assert torch.isfinite(out_multi).all()

    # Exact 0.0 weight & logit drift on context exit
    assert not any(isinstance(l, (_LinearReplaceLayer, _BypassLayer)) for l in layers)
    for k, v in model.state_dict().items():
        assert float((v.detach().cpu() - orig_state[k]).abs().max().item()) == 0.0
    with torch.no_grad():
        intact_logits_after = model(input_ids=eval_inp, use_cache=False).logits
    assert float((intact_logits_after - intact_logits_before).abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# 6. Stage D — `GDPruner` Self-Generated Rollout Tail-Drift Pruning
# ---------------------------------------------------------------------------

def test_select_gdpruner_greedy_self_rollout_and_tail_kl() -> None:
    """Verify `select_gdpruner_greedy` generates self-rollouts with 0 external data and computes tail KL."""
    dev = torch.device("cpu")
    model, tok = make_dry_pruning_model(dev, num_layers=8, seed=20606)

    res = select_gdpruner_greedy(
        model, tok, device=dev, k_15=1, k_25=2, n_prompts=4, gen_tokens=16, tail_tokens=8, batch_size=2, dry=True
    )
    assert res["method"] == "gdpruner_greedy"
    assert res["n_seed_prompts"] == 4
    assert res["gen_tokens"] == 16 and res["tail_tokens"] == 8
    assert res["total_tail_positions"] == 32
    assert res["intact_self_kl"] == pytest.approx(0.0, abs=1e-5)
    assert len(res["layers_15"]) == 1 and len(res["layers_25"]) == 2
    assert len(set(res["layers_25"])) == 2
    assert {0, 7}.isdisjoint(res["layers_25"])
    assert res["selection_elapsed_sec"] >= 0.0
    assert res["rollout_gen_elapsed_sec"] >= 0.0
    assert len(res["greedy_trace"]) == 2
    # Every pruned step incurs non-negative finite KL
    for tr in res["greedy_trace"]:
        assert tr["chosen_tail_kl"] >= 0.0 and math.isfinite(tr["chosen_tail_kl"])


# ---------------------------------------------------------------------------
# 7. Stage E — `LongPPL` Exact LSD / LCL & Identical-Model Identity Check
# ---------------------------------------------------------------------------

def test_longppl_exact_lsd_identity_and_stage_e_correlations(tmp_path: Path) -> None:
    """Verify `LongPPL` computes exact LSD/LCL, matches intact PPL identically on self, and correlates cleanly."""
    dev = torch.device("cpu")
    model, tok = make_dry_pruning_model(dev, num_layers=8, seed=20607)
    long_texts = [
        ("The transformer model predicts repeating token structures across extended context windows. " * 25)
    ]

    ref_cache = compute_longppl_reference_cache(
        model,
        tok,
        long_texts,
        device=dev,
        long_len=64,
        short_len=16,
        n_windows=2,
        alpha=2.0,
        beta=-2.0,
        dry=True,
    )
    assert ref_cache["n_windows"] == 2
    assert ref_cache["n_key_tokens"] >= 1
    assert ref_cache["n_valid_tokens"] > 0

    # Identical model MUST match ref_longppl with delta_log_longppl == 0.0!
    self_eval = eval_longppl_candidate(model, ref_cache, device=dev)
    assert self_eval["longppl"] == pytest.approx(ref_cache["ref_longppl"], rel=1e-5)
    assert self_eval["delta_log_longppl"] == pytest.approx(0.0, abs=1e-5)
    assert self_eval["longppl_ratio"] == pytest.approx(1.0, rel=1e-5)
    assert self_eval["full_long_ppl"] == pytest.approx(ref_cache["ref_full_long_ppl"], rel=1e-5)

    # Pruned model has finite LongPPL differing from intact
    with bypass_layers_ctx(model, [2, 5]):
        pruned_eval = eval_longppl_candidate(model, ref_cache, device=dev)
    assert math.isfinite(pruned_eval["longppl"]) and pruned_eval["longppl"] > 0.0
    assert abs(pruned_eval["longppl"] - self_eval["longppl"]) > 1e-4

    # Synthetic correlation check (pooled & parent-FE Spearman)
    synth_entries = []
    for p_idx, p_name in enumerate(("p1", "p2")):
        for step in range(4):
            lp = 10.0 + step * 5.0 + p_idx * 3.0
            down = 0.875 - step * 0.125 - p_idx * 0.0625
            synth_entries.append({
                "experiment": "exp20b",
                "parent_repo": p_name,
                "error": None,
                "longppl_eval": {
                    "longppl": lp,
                    "delta_log_longppl": math.log(lp / (10.0 + p_idx * 3.0)),
                    "longppl_weighted": lp * 1.05,
                    "full_long_ppl": lp * 0.9,
                },
                "saved_metrics": {
                    "heldout_downstream_mean": down,
                    "mchi_det": 90.0 - step * 12.0,
                    "wt2_ppl": lp,
                    "token_kld": 0.01 + step * 0.2,
                },
            })
    corrs = compute_stage_e_correlations(synth_entries)
    assert corrs["n_joined"] == 8
    assert corrs["overall"]["neg_longppl"]["parent_fe"]["rho"] == pytest.approx(1.0, abs=1e-6)
    assert corrs["overall"]["mchi_det"]["parent_fe"]["rho"] == pytest.approx(1.0, abs=1e-6)
    assert corrs["overall"]["two_axis_n1"]["parent_fe"]["rho"] == pytest.approx(1.0, abs=1e-6)

    # Dry Stage E runner smoke test
    se_doc = run_stage_e_longppl(
        tmp_path / "stage_e_dry",
        stage_e_models=(),
        collections_filter=None,
        results_root=None,
        manifest_path=None,
        long_len=64,
        short_len=16,
        n_windows=2,
        alpha=2.0,
        beta=-2.0,
        prune_hf_cache=False,
        device=dev,
        compute_dtype=torch.float32,
        resume=False,
        s3_sync_prefix=None,
        dry=True,
    )
    assert se_doc["n_targets"] == 6
    assert se_doc["n_valid"] == 6 and se_doc["n_errors"] == 0


# ---------------------------------------------------------------------------
# 8. Full End-to-End `--dry-run` of `exp20f` (Stages A–E + `--resume`) & `run_exp20f_aws`
# ---------------------------------------------------------------------------

def test_exp20f_full_dry_run_all_stages_resume_and_aws_orchestrator(tmp_path: Path) -> None:
    """Verify full `--dry-run` of all 5 stages A–E, `--resume`, and `run_exp20f_aws.py`."""
    out_dir = tmp_path / "exp20f_dry_all"
    rc = exp20f_main(
        [
            "--out-dir", str(out_dir),
            "--stages", "A,B,C,D,E",
            "--device", "cpu",
            "--dtype", "float32",
            "--dry-run",
        ]
    )
    assert rc == 0
    assert (out_dir / "summary.json").exists()
    assert (out_dir / "summary.md").exists()
    assert (out_dir / "model_dry_pruning_8l.json").exists()
    assert (out_dir / "stage_a_sleb_selection_dry_pruning_8l.json").exists()
    assert (out_dir / "stage_b_depth_matched_masks_dry_pruning_8l.json").exists()
    assert (out_dir / "stage_c_replaceme_selection_dry_pruning_8l.json").exists()
    assert (out_dir / "stage_d_gdpruner_selection_dry_pruning_8l.json").exists()
    assert (out_dir / "stage_e_longppl" / "stage_e_longppl_ledger.json").exists()

    summ = json.loads((out_dir / "summary.json").read_text())
    assert summ["disjoint_haystack"] is True
    assert summ["stages"] == ["A", "B", "C", "D", "E"]
    mdoc = summ["per_model"]["dry_pruning_8l"]
    # Zero-repair: A(2) + B(5*2=10) + C(4) + D(2) = 18 checkpoints
    assert len(mdoc["zero_repair_checkpoints"]) == 18
    assert all(r["disjoint_haystack"] is True for r in mdoc["zero_repair_checkpoints"])
    # Healed: A(1) + B(4) + D(1) = 6 healed checkpoints, all 0.0 restore drift
    assert len(mdoc["healed_checkpoints"]) == 6
    assert all(h["training"]["restore_max_abs_drift"] == 0.0 for h in mdoc["healed_checkpoints"])

    # Verify `--resume` succeeds cleanly on already-completed out_dir
    rc_res = exp20f_main(
        [
            "--out-dir", str(out_dir),
            "--stages", "A,B,C,D,E",
            "--resume",
            "--device", "cpu",
            "--dtype", "float32",
            "--dry-run",
        ]
    )
    assert rc_res == 0

    # Verify `run_exp20f_aws.py` launch command builder and `--dry-run`
    cmd = build_pg_launch_command(stages="A,B", models="qwen25_3b_inst", sleb_n_chunks=128)
    assert "studies.borrowed_geometry.experiments.run_exp20f_aws" in cmd
    assert "--no-weights" in cmd

    rc_print = run_exp20f_aws_main(["--print-launch-cmd"])
    assert rc_print == 0

    aws_dry_out = tmp_path / "exp20f_aws_dry"
    rc_aws = run_exp20f_aws_main(["--out-dir", str(aws_dry_out), "--stages", "A,C,E", "--dry-run"])
    assert rc_aws == 0
    orch = json.loads((aws_dry_out / "exp20f_aws_orchestrator_summary.json").read_text())
    assert orch["hf_hub_disable_xet"] == "1"
    assert orch["return_code"] == 0
    assert orch["stages"] == ["A", "C", "E"]
