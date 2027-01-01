"""Unit tests for Exp 20D — Iterative BI (`sleb_bi_greedy`), Penultimate-Protected Zero-Data
`mchi_det_greedy_prot_l2`, and Post-Pruning Pure-PyTorch LoRA Recovery Healing.
"""
from __future__ import annotations

import copy
import json
import math
import sys
import types
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from studies.borrowed_geometry.experiments.exp20c_circuit_pruning import (
    _BypassLayer,
    _get_decoder_layers,
    build_fast_mchi_det_inputs,
    bypass_layers_ctx,
    compute_shortgpt_bi_scores,
    make_dry_pruning_model,
)
from studies.borrowed_geometry.experiments.exp20d_pruning_ablations_and_repair import (
    ALL_PART_A_METHODS,
    DEFAULT_EXISTING_PRUNING_DIR,
    DEFAULT_HEAL_METHODS,
    HARVESTED_EXP20C_25PCT_MASKS,
    HEAL_DATA_SEED,
    HEAL_MIX_CHOICES,
    LORA_TARGET_MODULES,
    LoRALinear,
    PartialFTWeightSnapshot,
    WeightSnapshot,
    _format_gsm8k_clean_example,
    build_gsm8k_clean_train_chunks,
    build_gsm8k_train_chunks,
    build_heal_train_chunks,
    build_wt2_train_chunks,
    canonicalize_pruning_method,
    discover_existing_exp20c_artifacts,
    inject_lora_adapters,
    main as exp20d_main,
    merge_and_unwrap_lora,
    run_lora_recovery_healing,
    run_lu_partial_ft_healing,
    select_iter_bi_greedy,
    select_mchi_det_greedy_prot_l2,
    select_reverse_last_k,
    select_reverse_penult_k,
    select_sleb_bi_greedy,
    select_sleb_ppl_greedy,
)


def _dummy_wt2_texts() -> list[str]:
    base = (
        "The transformer residual stream routes signals across attention heads and feed-forward layers. "
        "Removing an upstream layer shifts hidden states entering every downstream block in the stack. "
    ) * 12
    return [base[:320]] * 6


def _active_bypassed_layers(model: nn.Module) -> frozenset[int]:
    layers = _get_decoder_layers(model)
    return frozenset(i for i, lyr in enumerate(layers) if isinstance(lyr, _BypassLayer))


# ---------------------------------------------------------------------------
# (a) Iterative Greedy BI (`sleb_bi_greedy`) vs One-Shot BI
# ---------------------------------------------------------------------------

def test_sleb_bi_greedy_recomputes_iteratively_and_differs_from_oneshot() -> None:
    """Verify `sleb_bi_greedy` recomputes BI under active pruning and diverges when removal shifts downstream BI."""
    dev = torch.device("cpu")
    model, tok = make_dry_pruning_model(dev, num_layers=8, seed=20411)
    wt2_texts = _dummy_wt2_texts()

    # 1. Real unmocked synthetic Llama(L=8, d=64): verify iterative recomputation shifts downstream BI
    oneshot_bi = compute_shortgpt_bi_scores(model, tok, wt2_texts, device=dev)
    res_real = select_sleb_bi_greedy(
        model,
        tok,
        wt2_texts=wt2_texts,
        device=dev,
        k_15=1,
        k_25=3,
    )

    assert res_real["candidate_layers"] == [1, 2, 3, 4, 5, 6]
    assert len(res_real["order_k25"]) == 3
    assert len(set(res_real["order_k25"])) == 3
    assert 0 not in res_real["order_k25"] and 7 not in res_real["order_k25"]

    # Step 1 MUST match one-shot Pass 0 lowest BI exactly
    expected_step1 = min(range(1, 7), key=lambda l: (oneshot_bi[l], l))
    assert res_real["order_k25"][0] == expected_step1
    assert res_real["oneshot_bi_order_k25"][0] == expected_step1

    # Verify step 2 actually recomputed BI under bypass_layers_ctx([step1]) -> downstream BI shifts!
    tr = res_real["greedy_trace"]
    assert len(tr) == 3
    bi_step1 = tr[0]["remaining_bi_scores"]
    bi_step2 = tr[1]["remaining_bi_scores"]
    assert str(expected_step1) not in bi_step2
    downstream_layers = [l for l in range(expected_step1 + 1, 7)]
    if downstream_layers:
        max_downstream_shift = max(abs(bi_step2[str(l)] - bi_step1[str(l)]) for l in downstream_layers)
        assert max_downstream_shift > 1e-6, "Downstream BI did not change after bypassing step-1 layer!"

    # 2. Controlled representation-shift scenario: removing step-1 layer L2 flips L3 vs L4 downstream BI
    #    Pass 0 (pruned={}):  L2=0.05 (min), L4=0.10 (2nd), L3=0.40 -> one-shot picks [2, 4]
    #    Step 2 (pruned={2}): L3 drops to 0.08 while L4 jumps to 0.55 -> sleb_bi_greedy picks [2, 3]!
    calls: list[frozenset[int]] = []

    def _state_dependent_bi(m: nn.Module, _tok, _texts, device) -> list[float]:
        byp = _active_bypassed_layers(m)
        calls.append(byp)
        if not byp:
            return [0.99, 0.30, 0.05, 0.40, 0.10, 0.50, 0.60, 0.99]
        if byp == frozenset({2}):
            return [0.99, 0.30, 0.00, 0.08, 0.55, 0.50, 0.60, 0.99]
        return [0.99, 0.30, 0.00, 0.00, 0.55, 0.50, 0.60, 0.99]

    with patch(
        "studies.borrowed_geometry.experiments.exp20d_pruning_ablations_and_repair.compute_shortgpt_bi_scores",
        side_effect=_state_dependent_bi,
    ):
        res_shift = select_sleb_bi_greedy(model, tok, wt2_texts=wt2_texts, device=dev, k_15=1, k_25=2)

    assert calls == [frozenset(), frozenset({2})]
    assert res_shift["oneshot_bi_order_k25"] == [2, 4]
    assert res_shift["order_k25"] == [2, 3]
    assert res_shift["layers_25"] == [2, 3]
    assert res_shift["differs_from_oneshot_25"] is True
    assert res_shift["differs_from_oneshot_order"] is True
    assert res_shift["jaccard_vs_oneshot_25"] == pytest.approx(1.0 / 3.0, abs=1e-4)


# ---------------------------------------------------------------------------
# (b) Penultimate-Protected Zero-Data `mchi_det_greedy_prot_l2`
# ---------------------------------------------------------------------------

def test_mchi_det_greedy_prot_l2_never_selects_0_l2_or_l1() -> None:
    """Verify `mchi_det_greedy_prot_l2` strictly protects {0, L-2, L-1} even under adversarial temptation."""
    dev = torch.device("cpu")
    model, tok = make_dry_pruning_model(dev, num_layers=8, seed=20412)
    prebuilt = build_fast_mchi_det_inputs(tok, seed=20260701, dry=True)

    # 1. Natural run: standard k_15=1, k_25=2 + exhaustive k_25=5 (all legal candidates 1..L-3)
    sel_a = select_mchi_det_greedy_prot_l2(model, tok, prebuilt_mchi_inputs=prebuilt, device=dev)
    sel_b = select_mchi_det_greedy_prot_l2(model, tok, prebuilt_mchi_inputs=prebuilt, device=dev)
    assert sel_a["order_k25"] == sel_b["order_k25"]  # bit-for-bit deterministic
    assert sel_a["protected_layers"] == [0, 6, 7]
    assert sel_a["candidate_layers"] == [1, 2, 3, 4, 5]
    assert len(sel_a["layers_15"]) == 1
    assert len(sel_a["layers_25"]) == 2
    assert {0, 6, 7}.isdisjoint(sel_a["order_k25"])

    sel_all = select_mchi_det_greedy_prot_l2(
        model, tok, prebuilt_mchi_inputs=prebuilt, device=dev, k_15=2, k_25=5
    )
    assert set(sel_all["order_k25"]) == {1, 2, 3, 4, 5}
    assert {0, 6, 7}.isdisjoint(sel_all["order_k25"])

    # 2. Adversarial temptation test: make L-2 (layer 6) look artificially optimal (0 drop)
    #    while every legal layer 1..5 has a large positive drop. Protected selector MUST NEVER touch 0, 6, or 7!
    queried_sets: list[frozenset[int]] = []

    def _adversarial_mchi(m: nn.Module, _tok, _pre, _dev) -> dict[str, float]:
        byp = _active_bypassed_layers(m)
        queried_sets.append(byp)
        # If 0, 6, or 7 were ever queried, give huge reward (score=99.0); legal layers incur large drops
        if byp & {0, 6, 7}:
            score = 99.0
        else:
            drop_map = {1: 20.0, 2: 5.0, 3: 15.0, 4: 8.0, 5: 30.0}
            score = 80.0 - sum(drop_map.get(i, 0.0) for i in byp)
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

    with patch(
        "studies.borrowed_geometry.experiments.exp20d_pruning_ablations_and_repair.fast_mchi_det_score",
        side_effect=_adversarial_mchi,
    ):
        sel_adv = select_mchi_det_greedy_prot_l2(model, tok, prebuilt_mchi_inputs=prebuilt, device=dev)

    # Protected layers {0, 6, 7} must NEVER even be queried, let alone chosen!
    assert all(q.isdisjoint({0, 6, 7}) for q in queried_sets)
    assert sel_adv["order_k25"] == [2, 4]
    assert {0, 6, 7}.isdisjoint(sel_adv["order_k25"])


# ---------------------------------------------------------------------------
# (c) Pure-PyTorch `LoRALinear` (fp16 Base / fp32 Adapters), Merge & Exact `0.0` Restore
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("snapshot_mode", ["memory", "disk"])
def test_lora_fp16_base_fp32_adapters_monotonic_loss_merge_and_zero_drift_restore(
    snapshot_mode: str,
) -> None:
    """Verify fp16 base + fp32 LoRA healing descends monotonically with 0 NaNs, merges cleanly, and restores exact 0.0 drift."""
    dev = torch.device("cpu")
    model, tok = make_dry_pruning_model(dev, num_layers=8, seed=20413)
    # Cast entire base model to float16 (mirroring Colab T4!)
    model = model.to(dtype=torch.float16).eval()

    # Full pre-healing ground-truth state dict & intact logits
    full_orig_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    eval_inp = torch.tensor([[1, 5, 12, 19, 25, 31, 42, 55, 63, 77, 88, 99]], dtype=torch.long)
    with torch.no_grad():
        intact_logits_before = model(input_ids=eval_inp, use_cache=False).logits.clone()

    # Verify standalone LoRALinear dtype & merge equivalence in float16 base / float32 adapters
    lin_fp16 = nn.Linear(32, 48, bias=True, dtype=torch.float16)
    lora_unit = LoRALinear(lin_fp16, r=8, alpha=16.0)
    assert lora_unit.base.weight.dtype == torch.float16
    assert lora_unit.base.weight.requires_grad is False
    assert lora_unit.lora_A.dtype == torch.float32 and lora_unit.lora_A.requires_grad is True
    assert lora_unit.lora_B.dtype == torch.float32 and lora_unit.lora_B.requires_grad is True
    # Zero-init B => exact identity at init
    x_unit = torch.randn(2, 5, 32, dtype=torch.float16)
    with torch.no_grad():
        assert torch.equal(lora_unit(x_unit), lin_fp16(x_unit))
    # Set non-zero B and verify unmerged vs merged output matches closely in fp16
    with torch.no_grad():
        lora_unit.lora_B.normal_(0.0, 0.05)
        y_unmerged = lora_unit(x_unit).clone()
        merged_lin = lora_unit.merge_into_base()
        y_merged = merged_lin(x_unit)
    assert merged_lin is lin_fp16
    assert merged_lin.weight.dtype == torch.float16
    assert float((y_unmerged - y_merged).abs().max().item()) < 5e-3

    # Build a single fixed repeating token sequence so every optimizer step trains on the exact same batch
    # -> guarantees strictly monotonic causal-LM loss descent on CPU float16 base + float32 LoRA!
    fixed_seq = [1, 18, 22, 35, 41, 52, 64, 73, 81, 95, 102, 117, 128, 139, 145, 151,
                 162, 173, 184, 195, 201, 212, 223, 234, 240, 245, 250, 19, 27, 39, 48, 59]
    train_chunks = [fixed_seq] * 4
    pruned_layers = [2, 5]

    # Measure unhealed pruned loss on fixed_seq
    inp_train = torch.tensor([fixed_seq], dtype=torch.long)
    with bypass_layers_ctx(model, pruned_layers), torch.no_grad():
        logits_unhealed = model(input_ids=inp_train, use_cache=False).logits
        loss_unhealed = float(
            F.cross_entropy(logits_unhealed[:, :-1, :].float().reshape(-1, 256), inp_train[:, 1:].reshape(-1)).item()
        )

    ram_thresh = 10**9 if snapshot_mode == "memory" else 0
    with WeightSnapshot(model, target_modules=LORA_TARGET_MODULES, ram_threshold_bytes=ram_thresh) as snap:
        assert snap.mode == snapshot_mode
        assert snap.n_tensors == 8 * 7  # 8 layers x 7 target linear projections

        stats = run_lora_recovery_healing(
            model,
            pruned_layers=pruned_layers,
            train_chunks=train_chunks,
            device=dev,
            steps=8,
            grad_accum=1,
            batch_size=1,
            lr=3e-3,
            weight_decay=0.0,
            grad_clip=1.0,
            lora_r=16,
            lora_alpha=32.0,
            init_seed=20414,
        )

        # Verify zero NaNs / skipped steps and strictly monotonic causal-LM loss decrease!
        assert stats["n_nan_steps"] == 0
        assert stats["n_skipped_steps"] == 0
        assert stats["n_lora_modules"] == 6 * 7  # 2 bypassed layers skipped -> 6 active layers x 7 linears
        lc = stats["loss_curve"]
        assert len(lc) == 8
        assert all(math.isfinite(v) for v in lc)
        for i in range(len(lc) - 1):
            assert lc[i + 1] < lc[i], f"Loss did not decrease monotonically at step {i}: {lc}"
        assert lc[-1] < lc[0] - 0.5

        # Verify model is completely unwrapped (no LoRALinear, no _BypassLayer) and weights changed via merge!
        assert not any(isinstance(m, LoRALinear) for m in model.modules())
        assert not any(isinstance(lyr, _BypassLayer) for lyr in _get_decoder_layers(model))
        assert snap.max_abs_diff(model) > 1e-4

        # Verify merged pruned model has strictly lower loss than unhealed pruned model
        with bypass_layers_ctx(model, pruned_layers), torch.no_grad():
            logits_healed = model(input_ids=inp_train, use_cache=False).logits
            loss_healed = float(
                F.cross_entropy(logits_healed[:, :-1, :].float().reshape(-1, 256), inp_train[:, 1:].reshape(-1)).item()
            )
        assert loss_healed < loss_unhealed - 0.5

        # Restore intact weights and assert EXACT 0.0 drift across the ENTIRE model!
        restore_drift = snap.restore(model)
        assert restore_drift == 0.0
        assert snap.max_abs_diff(model) == 0.0

    for name, cur_tensor in model.state_dict().items():
        orig_tensor = full_orig_state[name]
        assert cur_tensor.dtype == orig_tensor.dtype, f"Dtype drift on {name}"
        diff = float((cur_tensor.detach().cpu() - orig_tensor).abs().max().item())
        assert diff == 0.0, f"Non-zero restoration drift on {name}: {diff}"

    with torch.no_grad():
        intact_logits_after = model(input_ids=eval_inp, use_cache=False).logits
    assert float((intact_logits_after - intact_logits_before).abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# (d) End-to-End `--dry-run` Smoke Test + `--resume` + Harvested Mask Verification
# ---------------------------------------------------------------------------

def test_exp20d_dry_run_end_to_end_resume_and_harvested_masks(tmp_path: Path) -> None:
    """Verify full Exp 20D CLI `--dry-run` (Part A + Part B), `--resume`, and harvested mask discovery."""
    out_dir = tmp_path / "exp20d_dry_run"
    rc = exp20d_main(
        [
            "--out-dir", str(out_dir),
            "--device", "cpu",
            "--dtype", "float32",
            "--dry-run",
        ]
    )
    assert rc == 0

    # Top-level summary & markdown
    assert (out_dir / "summary.json").exists()
    assert (out_dir / "summary.md").exists()
    assert (out_dir / "model_dry_pruning_8l.json").exists()
    assert (out_dir / "part_a_selection_dry_pruning_8l.json").exists()

    # Part A checkpoints (2 default methods x {15%, 25%}; canonical iter_bi_greedy)
    assert select_sleb_bi_greedy is select_iter_bi_greedy
    assert canonicalize_pruning_method("sleb_bi_greedy") == "iter_bi_greedy"
    for meth in ("iter_bi_greedy", "mchi_det_greedy_prot_l2"):
        for pct in (15, 25):
            p = out_dir / f"ckpt_parta_dry_pruning_8l__{meth}_{pct}pct.json"
            assert p.exists(), f"Missing Part A checkpoint {p.name}"
            ck = json.loads(p.read_text())
            assert ck["prune_pct"] == pct
            assert "pairwise_top2_flip_rate" in ck
            assert "margin_slope_c" in ck
            if meth == "mchi_det_greedy_prot_l2":
                assert {0, 6, 7}.isdisjoint(ck["pruned_layers_sorted"])
            else:
                assert {0, 7}.isdisjoint(ck["pruned_layers_sorted"])

    # Part B healed checkpoints (`ckpt_healed_{model}__{method}_p25.json`)
    for hm in DEFAULT_HEAL_METHODS:
        hp = out_dir / f"ckpt_healed_dry_pruning_8l__{hm}_p25.json"
        assert hp.exists(), f"Missing Part B healed checkpoint {hp.name}"
        hd = json.loads(hp.read_text())
        assert hd["method"] == hm
        assert hd["prune_pct"] == 25
        assert hd["n_pruned_layers"] == 2
        assert "before" in hd and "after" in hd and "healing_deltas" in hd and "training" in hd
        assert hd["training"]["n_nan_steps"] == 0
        assert hd["training"]["restore_max_abs_drift"] == 0.0
        for req_delta in (
            "delta_gsm8k_pp",
            "delta_arc_pp",
            "delta_passkey_2k_pp",
            "delta_multikey_3k_pp",
            "delta_downstream_pp",
            "delta_wt2_ppl",
            "delta_token_kld",
            "delta_mchi_det",
        ):
            assert req_delta in hd["healing_deltas"]
            assert math.isfinite(float(hd["healing_deltas"][req_delta]))

    summ = json.loads((out_dir / "summary.json").read_text())
    assert summ["experiment"] == "exp20d_pruning_ablations_and_repair"
    assert summ["dry"] is True
    assert summ["seeds"]["selection_probe_seed"] == 20260701
    assert summ["seeds"]["final_mchi_eval_seed"] == 20261230
    assert len(summ["part_a_records"]) == 4
    assert len(summ["healed_records"]) == 4

    md = (out_dir / "summary.md").read_text()
    assert "iter_bi_greedy" in md
    assert "mchi_det_greedy_prot_l2" in md
    assert "Part B" in md

    # Verify `--resume` succeeds cleanly on completed directory
    rc_resume = exp20d_main(
        [
            "--out-dir", str(out_dir),
            "--device", "cpu",
            "--dtype", "float32",
            "--resume",
            "--dry-run",
        ]
    )
    assert rc_resume == 0

    # Verify explicit `--masks-json` loading path
    masks_file = tmp_path / "custom_masks.json"
    masks_file.write_text(json.dumps({"dry_pruning_8l": {"shortgpt_bi": [1, 4]}}))
    out_custom = tmp_path / "exp20d_custom_masks"
    rc_custom = exp20d_main(
        [
            "--out-dir", str(out_custom),
            "--skip-part-a",
            "--heal-methods", "shortgpt_bi",
            "--masks-json", str(masks_file),
            "--device", "cpu",
            "--dtype", "float32",
            "--dry-run",
        ]
    )
    assert rc_custom == 0
    custom_hd = json.loads((out_custom / "ckpt_healed_dry_pruning_8l__shortgpt_bi_p25.json").read_text())
    assert custom_hd["pruned_layers_ordered"] == [1, 4]
    assert custom_hd["mask_source"] == "masks_json"

    # Verify harvested Exp 20C-2 artifact auto-discovery matches embedded registry on this checkout
    if DEFAULT_EXISTING_PRUNING_DIR.exists():
        for mk in ("llama32_3b_inst", "falcon3_3b_inst", "qwen25_3b_inst", "smollm3_3b"):
            art = discover_existing_exp20c_artifacts(DEFAULT_EXISTING_PRUNING_DIR, mk)
            if art["masks_25"]:
                for m in ("shortgpt_bi", "wt2_kld_greedy", "mchi_det_greedy"):
                    assert art["masks_25"][m] == HARVESTED_EXP20C_25PCT_MASKS[mk][m]


# ---------------------------------------------------------------------------
# (e) `--heal-mix gsm8k_wt2`: Exact 50/50 Interleaving, Monotonic Loss, Zero Drift & JSON
# ---------------------------------------------------------------------------

def test_gsm8k_wt2_heal_mix_50_50_interleaving_monotonic_zero_drift_and_cli_json(
    tmp_path: Path,
) -> None:
    """Verify `--heal-mix gsm8k_wt2` builds an exact 50/50 stream, trains monotonically with 0 NaNs, restores 0.0 drift, and logs heal_mix."""
    dev = torch.device("cpu")
    model, tok = make_dry_pruning_model(dev, num_layers=8, seed=20419)
    digit_token_ids = set(range(3, 13))  # _DryWordTokenizer reserves IDs 3..12 for digits "0".."9"

    # 1. Verify default `wt2` mix is 100% bit-for-bit identical to `build_wt2_train_chunks`
    wt2_ref = build_wt2_train_chunks(tok, seq_len=32, n_chunks_needed=12, seed=HEAL_DATA_SEED, dry=True)
    wt2_mix, wt2_meta = build_heal_train_chunks(
        tok, heal_mix="wt2", seq_len=32, n_chunks_needed=12, seed=HEAL_DATA_SEED, dry=True
    )
    assert wt2_mix == wt2_ref
    assert wt2_meta["heal_mix"] == "wt2"
    assert wt2_meta["gsm8k_chunk_fraction"] == 0.0
    assert wt2_meta["wt2_chunk_fraction"] == 1.0

    # 2. Verify `gsm8k_wt2` produces an exact 50/50 alternating chunk stream in dry mode
    gsm_pool = build_gsm8k_train_chunks(tok, seq_len=32, n_chunks_needed=6, seed=HEAL_DATA_SEED, dry=True)
    wt2_pool = build_wt2_train_chunks(tok, seq_len=32, n_chunks_needed=6, seed=HEAL_DATA_SEED, dry=True)
    mix_chunks, mix_meta = build_heal_train_chunks(
        tok, heal_mix="gsm8k_wt2", seq_len=32, n_chunks_needed=12, seed=HEAL_DATA_SEED, dry=True
    )

    assert mix_meta["heal_mix"] == "gsm8k_wt2"
    assert mix_meta["interleave_pattern"] == "alternating_gsm8k_wt2_50_50"
    assert mix_meta["gsm8k_chunk_fraction"] == 0.5
    assert mix_meta["wt2_chunk_fraction"] == 0.5
    assert mix_meta["n_gsm8k_stream_chunks"] == mix_meta["n_wt2_stream_chunks"]
    assert len(mix_chunks) >= 12 and len(mix_chunks) % 2 == 0
    assert all(len(c) == 32 for c in mix_chunks)

    for pair_idx in range(len(mix_chunks) // 2):
        even_c = mix_chunks[2 * pair_idx]
        odd_c = mix_chunks[2 * pair_idx + 1]
        assert even_c == gsm_pool[pair_idx % len(gsm_pool)]
        assert odd_c == wt2_pool[pair_idx % len(wt2_pool)]
        assert set(even_c) & digit_token_ids, "Even chunk must come from GSM8K math stream"
        assert not (set(odd_c) & digit_token_ids), "Odd chunk must come from WT2 prose stream"

    # 3. Verify non-dry loader strictly requests `train` splits of `openai/gsm8k` and `Salesforce/wikitext`
    load_calls: list[tuple[str, str, str]] = []

    def _fake_load_dataset(path: str, name: str, split: str):
        load_calls.append((path, name, split))
        if path == "openai/gsm8k":
            assert name == "main" and split == "train"
            return [
                {
                    "question": f"Store has {i % 9 + 1} crates with 2 apples each. Total apples?",
                    "answer": f"Multiply {i % 9 + 1} * 2 = {(i % 9 + 1) * 2} apples. #### {(i % 9 + 1) * 2}",
                }
                for i in range(40)
            ]
        if path == "Salesforce/wikitext":
            assert name == "wikitext-2-raw-v1" and split == "train"
            return [
                {
                    "text": (
                        "Natural language prose describes historical architectures and neural "
                        "networks operating across deep residual streams without numeric digits."
                    )
                }
                for _ in range(40)
            ]
        raise AssertionError(f"Unexpected dataset request: {(path, name, split)}")

    fake_datasets_mod = types.ModuleType("datasets")
    fake_datasets_mod.load_dataset = _fake_load_dataset  # type: ignore[attr-defined]
    with patch.dict(sys.modules, {"datasets": fake_datasets_mod}):
        real_mix, real_meta = build_heal_train_chunks(
            tok, heal_mix="gsm8k_wt2", seq_len=32, n_chunks_needed=8, seed=HEAL_DATA_SEED, dry=False
        )

    assert ("openai/gsm8k", "main", "train") in load_calls
    assert ("Salesforce/wikitext", "wikitext-2-raw-v1", "train") in load_calls
    assert all(sp == "train" for _, _, sp in load_calls)
    assert real_meta["dataset"] == "50% openai/gsm8k:main:train + 50% Salesforce/wikitext:wikitext-2-raw-v1:train"
    assert len(real_mix) >= 8 and len(real_mix) % 2 == 0
    for pair_idx in range(len(real_mix) // 2):
        assert set(real_mix[2 * pair_idx]) & digit_token_ids
        assert not (set(real_mix[2 * pair_idx + 1]) & digit_token_ids)

    # 4. Verify fp16 base + fp32 LoRA monotonic training (0 NaNs) & exact 0.0 weight drift restore on 50/50 pair
    model_fp16 = model.to(dtype=torch.float16).eval()
    full_orig_state = {k: v.detach().cpu().clone() for k, v in model_fp16.state_dict().items()}
    paired_50_50 = [mix_chunks[0], mix_chunks[1]] * 4

    with WeightSnapshot(model_fp16, target_modules=LORA_TARGET_MODULES) as snap:
        stats = run_lora_recovery_healing(
            model_fp16,
            pruned_layers=[2, 5],
            train_chunks=paired_50_50,
            device=dev,
            steps=8,
            grad_accum=2,
            batch_size=1,
            lr=3e-3,
            weight_decay=0.0,
            grad_clip=1.0,
            lora_r=16,
            lora_alpha=32.0,
            init_seed=20420,
            heal_mix="gsm8k_wt2",
        )
        assert stats["heal_mix"] == "gsm8k_wt2"
        assert stats["n_nan_steps"] == 0
        assert stats["n_skipped_steps"] == 0
        assert stats["train_tokens"] == 8 * 2 * 1 * 31
        lc = stats["loss_curve"]
        assert len(lc) == 8 and all(math.isfinite(v) for v in lc)
        for i in range(len(lc) - 1):
            assert lc[i + 1] < lc[i], f"50/50 GSM8K+WT2 loss did not decrease monotonically: {lc}"
        assert lc[-1] < lc[0] - 0.3
        assert not any(isinstance(m, LoRALinear) for m in model_fp16.modules())
        assert snap.max_abs_diff(model_fp16) > 1e-4

        restore_drift = snap.restore(model_fp16)
        assert restore_drift == 0.0
        assert snap.max_abs_diff(model_fp16) == 0.0

    for name, cur_tensor in model_fp16.state_dict().items():
        assert float((cur_tensor.detach().cpu() - full_orig_state[name]).abs().max().item()) == 0.0

    # 5. End-to-end CLI `--dry-run --skip-part-a --heal-mix gsm8k_wt2` JSON & Markdown verification
    out_dir = tmp_path / "exp20d_gsm8k_wt2_dry"
    rc = exp20d_main(
        [
            "--out-dir", str(out_dir),
            "--skip-part-a",
            "--heal-methods", "shortgpt_bi,mchi_det_greedy",
            "--heal-mix", "gsm8k_wt2",
            "--device", "cpu",
            "--dtype", "float32",
            "--dry-run",
        ]
    )
    assert rc == 0

    for hm in ("shortgpt_bi", "mchi_det_greedy"):
        hp = out_dir / f"ckpt_healed_dry_pruning_8l__{hm}_p25.json"
        assert hp.exists()
        hd = json.loads(hp.read_text())
        assert hd["heal_mix"] == "gsm8k_wt2"
        assert hd["training"]["heal_mix"] == "gsm8k_wt2"
        assert hd["training"]["n_nan_steps"] == 0
        assert hd["training"]["restore_max_abs_drift"] == 0.0
        assert hd["training"]["gsm8k_chunk_fraction"] == 0.5
        assert hd["training"]["wt2_chunk_fraction"] == 0.5
        assert hd["training"]["train_tokens"] == 6 * 2 * 1 * 31
        assert "gsm8k" in hd["training"]["dataset"]

    summ = json.loads((out_dir / "summary.json").read_text())
    assert summ["heal_mix"] == "gsm8k_wt2"
    assert summ["heal_config"]["heal_mix"] == "gsm8k_wt2"
    assert len(summ["healed_records"]) == 2
    assert all(r["heal_mix"] == "gsm8k_wt2" for r in summ["healed_records"])

    md = (out_dir / "summary.md").read_text()
    assert "heal_mix=gsm8k_wt2" in md
    assert "50% GSM8K" in md


# ---------------------------------------------------------------------------
# (f) True `SLEB` (`sleb_ppl_greedy`), `reverse_last_k`, `reverse_penult_k`, & Legacy `sleb_bi_greedy` Alias
# ---------------------------------------------------------------------------

def test_sleb_ppl_greedy_reverse_last_k_reverse_penult_k_and_legacy_alias(tmp_path: Path) -> None:
    """Verify Song et al. ICML 2024 `sleb_ppl_greedy`, Lu `reverse_last_k`, Gromov `reverse_penult_k`, and legacy JSON aliasing."""
    # 1. Exact analytical layer sets for Lu `reverse_last_k` vs Gromov `reverse_penult_k`
    rev_last_32 = select_reverse_last_k(32, k_15=5, k_25=8)
    assert rev_last_32["method"] == "reverse_last_k"
    assert rev_last_32["selection_elapsed_sec"] == 0.0
    assert rev_last_32["pruned_15"] == [27, 28, 29, 30, 31]  # includes L-1 = 31!
    assert rev_last_32["pruned_25"] == [24, 25, 26, 27, 28, 29, 30, 31]
    assert 31 in rev_last_32["pruned_15"] and 31 in rev_last_32["pruned_25"]

    rev_pen_32 = select_reverse_penult_k(32, k_15=5, k_25=8)
    assert rev_pen_32["method"] == "reverse_penult_k"
    assert rev_pen_32["selection_elapsed_sec"] == 0.0
    assert rev_pen_32["pruned_15"] == [26, 27, 28, 29, 30]  # preserves L-1 = 31!
    assert rev_pen_32["pruned_25"] == [23, 24, 25, 26, 27, 28, 29, 30]
    assert 31 not in rev_pen_32["pruned_15"] and 31 not in rev_pen_32["pruned_25"]
    assert 0 not in rev_pen_32["pruned_25"]

    # 2. Unmocked `select_sleb_ppl_greedy`: interior candidate pool {1..L-2}, step-0 endpoint NLL logged,
    #    float32 teacher-forced NLL minimization, sorted pruned_15/pruned_25 + ordered layers_15/layers_25.
    dev = torch.device("cpu")
    model, tok = make_dry_pruning_model(dev, num_layers=8, seed=20431)
    wt2_texts = _dummy_wt2_texts()

    sleb_out = select_sleb_ppl_greedy(model, tok, wt2_texts, dev, k_15=1, k_25=3, dry=True)
    assert sleb_out["method"] == "sleb_ppl_greedy"
    assert sleb_out["early_barrier"] == 1 and sleb_out["latter_barrier"] == 1
    assert sleb_out["candidate_layers"] == [1, 2, 3, 4, 5, 6]
    assert len(sleb_out["order_k25"]) == 3
    assert len(set(sleb_out["order_k25"])) == 3
    assert {0, 7}.isdisjoint(sleb_out["order_k25"])
    assert sleb_out["pruned_15"] == sorted(sleb_out["order_k25"][:1])
    assert sleb_out["pruned_25"] == sorted(sleb_out["order_k25"][:3])

    ep = sleb_out["step0_endpoint_nll"]
    assert ep["layer_last_idx"] == 7
    assert math.isfinite(ep["layer_0_nll"]) and math.isfinite(ep["layer_last_nll"])
    assert ep["min_interior_layer"] == sleb_out["order_k25"][0]
    assert isinstance(ep["neither_endpoint_is_global_min"], bool)

    # Verify step-1 winner equals argmin_j NLL across remaining_nll_scores[1..6]
    tr0 = sleb_out["greedy_trace"][0]
    rem0 = {int(k): float(v) for k, v in tr0["remaining_nll_scores"].items()}
    assert set(rem0.keys()) == {1, 2, 3, 4, 5, 6}
    assert tr0["chosen_layer"] == min(rem0, key=lambda j: (rem0[j], j))

    # Controlled iterative NLL state-shift check: bypassing step-1 winner L3 flips L5 vs L2 at step 2
    # while endpoints L0 & L7 have artificially tiny NLL (0.01) that MUST be ignored due to barriers!
    def _state_nll(m: nn.Module, _batches, _dev) -> float:
        byp = _active_bypassed_layers(m)
        if byp in (frozenset({0}), frozenset({7})):
            return 0.01  # tempting endpoints — barriers MUST prevent selecting 0 or 7!
        if len(byp) == 0:
            return 2.0
        if len(byp) == 1:
            only = next(iter(byp))
            return {1: 3.5, 2: 2.4, 3: 2.1, 4: 3.2, 5: 2.9, 6: 3.8}[only]
        if 3 in byp:
            other = next(iter(byp - {3}))
            return {1: 3.9, 2: 3.4, 4: 3.6, 5: 2.2, 6: 4.1}[other]
        return 5.0

    with patch(
        "studies.borrowed_geometry.experiments.exp20d_pruning_ablations_and_repair._eval_sleb_calibration_nll",
        side_effect=_state_nll,
    ):
        sleb_ctrl = select_sleb_ppl_greedy(model, tok, wt2_texts, dev, k_15=1, k_25=2, dry=True)

    assert sleb_ctrl["order_k25"] == [3, 5]  # one-shot NLL would have picked [3, 2]!
    assert sleb_ctrl["pruned_25"] == [3, 5]
    assert sleb_ctrl["step0_endpoint_nll"]["layer_0_nll"] == pytest.approx(0.01)
    assert sleb_ctrl["step0_endpoint_nll"]["layer_last_nll"] == pytest.approx(0.01)
    assert sleb_ctrl["step0_endpoint_nll"]["neither_endpoint_is_global_min"] is False

    # 3. Verify `--part-a-methods sleb_ppl_greedy,reverse_last_k,reverse_penult_k` runs ONLY the 3 new selectors
    #    and legacy `sleb_bi_greedy` saved JSONs are recognized under `iter_bi_greedy`!
    legacy_dir = tmp_path / "legacy_pruning"
    legacy_dir.mkdir()
    (legacy_dir / "part_a_selection_dry_pruning_8l.json").write_text(
        json.dumps({"selections": {"sleb_bi_greedy": {"layers_15": [2], "layers_25": [2, 4]}}})
    )
    art = discover_existing_exp20c_artifacts(legacy_dir, "dry_pruning_8l")
    assert art["masks_25"]["iter_bi_greedy"] == [2, 4]
    assert art["masks_25"]["sleb_bi_greedy"] == [2, 4]

    out_new_a = tmp_path / "exp20d_new_part_a"
    rc = exp20d_main(
        [
            "--out-dir", str(out_new_a),
            "--part-a-methods", "sleb_ppl_greedy,reverse_last_k,reverse_penult_k",
            "--skip-part-b",
            "--device", "cpu",
            "--dtype", "float32",
            "--dry-run",
        ]
    )
    assert rc == 0
    for meth in ("sleb_ppl_greedy", "reverse_last_k", "reverse_penult_k"):
        for pct in (15, 25):
            assert (out_new_a / f"ckpt_parta_dry_pruning_8l__{meth}_{pct}pct.json").exists()
    assert not (out_new_a / "ckpt_parta_dry_pruning_8l__iter_bi_greedy_25pct.json").exists()
    assert len(ALL_PART_A_METHODS) == 5


# ---------------------------------------------------------------------------
# (g) Lu et al. Partial Fine-Tuning (`--heal-mode lu_partial_last3`) + Weight-Tying Safeguard
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("tie_weights", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_lu_partial_last3_tied_and_untied_fp16_fp32_zero_drift_restore_and_cli(
    tie_weights: bool,
    dtype: torch.dtype,
    tmp_path: Path,
) -> None:
    """Verify `--heal-mode lu_partial_last3` freezes non-last3 & embed_tokens, unties lm_head safely, descends without GradScaler crash on CPU fp16, and restores 0.0 drift."""
    from transformers import LlamaConfig, LlamaForCausalLM

    dev = torch.device("cpu")
    cfg = LlamaConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        tie_word_embeddings=tie_weights,
    )
    torch.manual_seed(20441)
    model = LlamaForCausalLM(cfg).to(device=dev, dtype=dtype).eval()

    if tie_weights:
        assert model.lm_head.weight is model.get_input_embeddings().weight
        assert model.lm_head.weight.data_ptr() == model.get_input_embeddings().weight.data_ptr()
    orig_embed_ptr = model.get_input_embeddings().weight.data_ptr()

    full_orig_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    eval_inp = torch.tensor([[1, 8, 15, 23, 31, 47, 56, 68, 79, 84]], dtype=torch.long)
    with torch.no_grad():
        intact_logits_before = model(input_ids=eval_inp, use_cache=False).logits.clone()

    fixed_seq = [1, 14, 22, 35, 41, 52, 64, 73, 81, 95, 102, 117, 128, 139, 145, 151,
                 162, 173, 184, 195, 201, 212, 223, 234, 240, 245, 250, 19, 27, 39, 48, 59]
    train_chunks = [fixed_seq] * 4

    # Prune tail layers [6, 7] (`reverse_last_k` on L=8, k_25=2) -> active=[0..5], last3=[3, 4, 5]!
    pruned_layers = [6, 7]
    expected_last3 = [3, 4, 5]
    frozen_active_layers = [0, 1, 2]

    with PartialFTWeightSnapshot(model, layer_indices=expected_last3) as snap:
        assert snap.was_tied is tie_weights
        stats = run_lu_partial_ft_healing(
            model,
            pruned_layers=pruned_layers,
            train_chunks=train_chunks,
            device=dev,
            steps=6,
            grad_accum=1,
            batch_size=1,
            lr=2e-3,
            weight_decay=0.0,
            grad_clip=1.0,
            grad_checkpointing=True,
        )

        assert stats["heal_mode"] == "lu_partial_last3"
        assert stats["trained_last3_layers"] == expected_last3
        assert stats["was_weight_tied"] is tie_weights
        assert stats["embed_tokens_drift_during_train"] == 0.0
        assert stats["n_nan_steps"] == 0
        assert stats["n_skipped_steps"] == 0
        lc = stats["loss_curve"]
        assert len(lc) == 6 and lc[-1] < lc[0]

        # Crucial checks BEFORE restore:
        # 1) embed_tokens.weight suffered strictly 0.0 drift even when tie_word_embeddings=True!
        assert snap.embed_max_abs_diff(model) == 0.0
        assert float(
            (model.get_input_embeddings().weight.detach().cpu() - full_orig_state["model.embed_tokens.weight"]).abs().max().item()
        ) == 0.0
        # 2) Frozen upstream layers 0, 1, 2 suffered strictly 0.0 drift!
        for fli in frozen_active_layers:
            for pname, p in model.model.layers[fli].named_parameters():
                orig_t = full_orig_state[f"model.layers.{fli}.{pname}"]
                assert float((p.detach().cpu() - orig_t).abs().max().item()) == 0.0
        # 3) Active last3 + norm + lm_head genuinely updated!
        assert snap.max_abs_diff(model) > 1e-4

        # Restore and verify strictly 0.0 drift + exact re-tying of lm_head.weight!
        drift = snap.restore(model)
        assert drift == 0.0
        assert snap.max_abs_diff(model) == 0.0

    if tie_weights:
        assert model.lm_head.weight is model.get_input_embeddings().weight
        assert model.lm_head.weight.data_ptr() == orig_embed_ptr

    for name, cur_tensor in model.state_dict().items():
        orig_tensor = full_orig_state[name]
        assert cur_tensor.dtype == orig_tensor.dtype
        assert float((cur_tensor.detach().cpu() - orig_tensor).abs().max().item()) == 0.0, (
            f"Non-zero drift after lu_partial_last3 restore on {name}"
        )

    with torch.no_grad():
        intact_logits_after = model(input_ids=eval_inp, use_cache=False).logits
    assert float((intact_logits_after - intact_logits_before).abs().max().item()) == 0.0

    # End-to-end CLI verification (run once on tie_weights=True, fp32): non-colliding filenames vs lora!
    if tie_weights and dtype == torch.float32:
        shared_out = tmp_path / "exp20d_shared_lora_and_pft"
        rc_lora = exp20d_main(
            [
                "--out-dir", str(shared_out),
                "--skip-part-a",
                "--heal-mode", "lora",
                "--heal-methods", "reverse_last_k,sleb_ppl_greedy",
                "--device", "cpu",
                "--dtype", "float32",
                "--dry-run",
            ]
        )
        assert rc_lora == 0
        lora_p = shared_out / "ckpt_healed_dry_pruning_8l__reverse_last_k_p25.json"
        assert lora_p.exists()

        rc_pft = exp20d_main(
            [
                "--out-dir", str(shared_out),
                "--skip-part-a",
                "--heal-mode", "lu_partial_last3",
                "--partial-ft-lr", "1e-5",
                "--heal-methods", "reverse_last_k,sleb_ppl_greedy",
                "--device", "cpu",
                "--dtype", "float32",
                "--dry-run",
            ]
        )
        assert rc_pft == 0
        pft_p = shared_out / "ckpt_partb_dry_pruning_8l__reverse_last_k_25pct_healed_lu_partial_last3.json"
        assert pft_p.exists()
        assert lora_p.exists()  # LoRA checkpoint NOT overwritten!
        assert (shared_out / "summary.json").exists()
        assert (shared_out / "summary_lu_partial_last3.json").exists()

        pft_doc = json.loads(pft_p.read_text())
        assert pft_doc["heal_mode"] == "lu_partial_last3"
        assert pft_doc["training"]["heal_mode"] == "lu_partial_last3"
        assert pft_doc["training"]["restore_max_abs_drift"] == 0.0
        assert pft_doc["training"]["trained_last3_layers"] == [3, 4, 5]


# ---------------------------------------------------------------------------
# (h) Prompt-Masked, Format-Neutral `--heal-mix gsm8k_clean_wt2`
# ---------------------------------------------------------------------------

def test_gsm8k_clean_wt2_prompt_masking_zero_prompt_grad_and_no_answer_cue(
    tmp_path: Path,
) -> None:
    """Verify `gsm8k_clean_wt2` never emits `'Answer:'`, masks prompt tokens with `-100` (0.0 prompt grad),
    and runs cleanly through both LoRA and Lu partial-FT healing with 0.0 restore drift.
    """
    dev = torch.device("cpu")
    model, tok = make_dry_pruning_model(dev, num_layers=8, seed=20455)

    assert "gsm8k_clean_wt2" in HEAL_MIX_CHOICES

    # 1. Verify format-neutral template strictly excludes "Answer:"
    p_txt, t_txt = _format_gsm8k_clean_example("What is 2 + 3?", "2 + 3 = 5. #### 5")
    assert "Answer:" not in p_txt
    assert p_txt.startswith("Math Problem:\n")
    assert "Step-by-step Solution:\n" in p_txt
    assert t_txt == "2 + 3 = 5. #### 5\n"

    # 2. Verify dry `gsm8k_clean_wt2` returns (input_ids, labels) with masked prompts (-100) on even chunks
    #    and unmasked next-token labels (labels == input_ids) on odd WT2 chunks
    clean_mix, meta = build_heal_train_chunks(
        tok, heal_mix="gsm8k_clean_wt2", seq_len=32, n_chunks_needed=8, seed=HEAL_DATA_SEED, dry=True
    )
    assert meta["heal_mix"] == "gsm8k_clean_wt2"
    assert meta["prompt_masked"] is True
    assert meta["gsm8k_chunk_fraction"] == 0.5
    assert meta["wt2_chunk_fraction"] == 0.5
    assert len(clean_mix) >= 8 and len(clean_mix) % 2 == 0

    for pair_idx in range(len(clean_mix) // 2):
        g_ids, g_lbl = clean_mix[2 * pair_idx]
        w_ids, w_lbl = clean_mix[2 * pair_idx + 1]
        assert len(g_ids) == 32 and len(g_lbl) == 32
        assert len(w_ids) == 32 and len(w_lbl) == 32
        # GSM8K clean chunks MUST have both masked prompt tokens (-100) and supervised solution tokens
        assert any(lb == -100 for lb in g_lbl), "Expected masked prompt tokens (-100) in gsm8k_clean chunk"
        assert any(lb != -100 for lb in g_lbl[1:]), "Expected supervised solution tokens in gsm8k_clean chunk"
        for tok_id, lb in zip(g_ids, g_lbl):
            assert lb == -100 or lb == tok_id
        # WT2 chunks MUST have standard unmasked labels == input_ids
        assert w_lbl == w_ids

    # 3. Direct gradient verification: prompt tokens with label=-100 contribute STRICTLY 0.0 gradient!
    g_ids0, g_lbl0 = clean_mix[0]
    inp = torch.tensor([g_ids0], dtype=torch.long)
    lbl = torch.tensor([g_lbl0], dtype=torch.long)
    targets = lbl[:, 1:].contiguous()
    logits = model(input_ids=inp, use_cache=False).logits
    shift_logits = logits[:, :-1, :].float().detach().requires_grad_(True)
    loss = F.cross_entropy(
        shift_logits.reshape(-1, shift_logits.shape[-1]),
        targets.reshape(-1),
        ignore_index=-100,
    )
    loss.backward()
    assert shift_logits.grad is not None
    masked_pos = targets[0] == -100
    unmasked_pos = targets[0] != -100
    assert bool(masked_pos.any().item()) and bool(unmasked_pos.any().item())
    assert float(shift_logits.grad[0, masked_pos, :].abs().max().item()) == 0.0
    assert float(shift_logits.grad[0, unmasked_pos, :].abs().max().item()) > 0.0

    # 4. Verify non-dry loader mocks `openai/gsm8k:main:train` with zero "Answer:" strings
    seen_prompts: list[str] = []
    orig_encode = tok.encode

    def _spy_encode(text: str, *args, **kwargs):
        seen_prompts.append(text)
        return orig_encode(text, *args, **kwargs)

    def _fake_load(path: str, name: str, split: str):
        if path == "openai/gsm8k":
            assert name == "main" and split == "train"
            return [
                {"question": f"Box has {i + 2} pens.", "answer": f"Total is {i + 2}. #### {i + 2}"}
                for i in range(30)
            ]
        if path == "Salesforce/wikitext":
            assert name == "wikitext-2-raw-v1" and split == "train"
            return [{"text": "Historical prose without numeric digits across deep layers. " * 6} for _ in range(30)]
        raise AssertionError(f"Unexpected dataset {(path, name, split)}")

    fake_ds_mod = types.ModuleType("datasets")
    fake_ds_mod.load_dataset = _fake_load  # type: ignore[attr-defined]
    with patch.dict(sys.modules, {"datasets": fake_ds_mod}), patch.object(tok, "encode", side_effect=_spy_encode):
        real_clean, real_meta = build_heal_train_chunks(
            tok, heal_mix="gsm8k_clean_wt2", seq_len=32, n_chunks_needed=6, seed=HEAL_DATA_SEED, dry=False
        )
    assert real_meta["prompt_masked"] is True
    assert all("Answer:" not in s for s in seen_prompts)
    assert len(real_clean) >= 6

    # 5. Verify both LoRA and Lu partial-FT healing run monotonically with 0 NaNs & 0.0 restore drift
    paired = [clean_mix[0], clean_mix[1]] * 4
    with WeightSnapshot(model, target_modules=LORA_TARGET_MODULES) as snap:
        st_lora = run_lora_recovery_healing(
            model,
            pruned_layers=[2, 5],
            train_chunks=paired,
            device=dev,
            steps=6,
            grad_accum=2,
            batch_size=1,
            lr=3e-3,
            heal_mix="gsm8k_clean_wt2",
        )
        assert st_lora["heal_mix"] == "gsm8k_clean_wt2"
        assert st_lora["n_nan_steps"] == 0
        assert st_lora["loss_curve"][-1] < st_lora["loss_curve"][0]
        assert snap.restore(model) == 0.0

    with PartialFTWeightSnapshot(model, layer_indices=[4, 6, 7]) as psnap:
        st_pft = run_lu_partial_ft_healing(
            model,
            pruned_layers=[2, 5],
            train_chunks=paired,
            device=dev,
            steps=5,
            grad_accum=2,
            batch_size=1,
            lr=2e-3,
            heal_mix="gsm8k_clean_wt2",
        )
        assert st_pft["heal_mix"] == "gsm8k_clean_wt2"
        assert st_pft["n_nan_steps"] == 0
        assert st_pft["loss_curve"][-1] < st_pft["loss_curve"][0]
        assert psnap.restore(model) == 0.0

    # 6. CLI dry-run smoke test with `--heal-mix gsm8k_clean_wt2 --disjoint-haystack`
    out_clean = tmp_path / "exp20d_gsm8k_clean_dry"
    rc = exp20d_main(
        [
            "--out-dir", str(out_clean),
            "--skip-part-a",
            "--heal-methods", "mchi_det_greedy",
            "--heal-mix", "gsm8k_clean_wt2",
            "--disjoint-haystack",
            "--device", "cpu",
            "--dtype", "float32",
            "--dry-run",
        ]
    )
    assert rc == 0
    hd = json.loads((out_clean / "ckpt_healed_dry_pruning_8l__mchi_det_greedy_p25.json").read_text())
    assert hd["heal_mix"] == "gsm8k_clean_wt2"
    assert hd["training"]["prompt_masked"] is True
    assert hd["training"]["restore_max_abs_drift"] == 0.0
