"""Comprehensive CPU unit & end-to-end verification suite for `Plato-XRay v1.1` Workstream A.

Verifies all 4 core requirements from `THEORY_AND_SPEC_V11.md`:
  1. `test_true_all_layer_uds_non_degenerate_and_early_scramble`:
       - `UDS(orig) == 0.0` (exact zero erasure on unmodified checkpoint),
       - `S_KE` spans early/mid layers (`0..L-1`, NOT restricted to post-edit layers),
       - Early-layer scramble gives `UDS > 0.5`, near-zero LER at untouched pre-edit layer 0,
         high LER post-edit, strictly non-degenerate vs `Base_LP0` (`max_abs_diff_vs_base_lp0 > 0`),
         and exact bit-for-bit restoration when using an orig weight dict!
  2. `test_ct_scan_noise_floor_bootstrap`:
       - Flat/noisy `orig`-like curve gives `p_gt_orig > 0.10`,
       - Planted cliff gives exact `l_step_hat`, `p_gt_orig < 0.01`, positive `delta_vs_orig_ci95`,
         and positive `band_contrast` with `p_band_gt_orig < 0.01`!
  3. `test_unbiased_pre_unlearning_match_and_normalized_retention`:
       - `pre_unlearning_orig_shuf_match` uses ONLY `orig["shuf"]` + `relation` (invariant to
         perturbing `variant["shuf"]`!), achieves `orig_auroc_shuf_matched ≈ 0.50`, and evaluates
         both `plato_xray_net` and every baseline (`base_lp0`, `logit_lens`, etc.) on identical
         matched pairs with paired DeLong tests,
       - `normalized_retention_ratio` computes exact `prim_hit_ratio`, `bestL_hit_ratio`, and
         `net_ratio` with valid 95% bootstrap CIs (zero circular `BaseLP` AUROC comparison!).
  4. `test_end_to_end_v11_dryrun_synthetic`:
       - Executes `run_v11_flagship_remediation.py --dryrun-synthetic` across all 6 default variants
         (`orig,rmu_early,rmu_mid,rmu_late,cb_reroute,npo_kl`), verifies valid JSON + JSONL with
         ZERO NaN/Inf tokens, verifies `convergence_gate_passed`, `true_all_layer_uds`,
         `unbiased_v11`, `ct_scan_noise_floor`, `hypothesis_grades`, verifies `--resume` bit-exact
         skip & summary parity, AND verifies `--smoke-rmu-only` Gate-3 mode!
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from studies.keygraft.lib.data import (
    FactRecord,
    compute_teacher_forced_answer_ids,
    make_synthetic_popqa_fixture,
    read_jsonl_strict,
)
from studies.keygraft.lib.models import inspect_model
from studies.plato_xray.lib_v10 import (
    compute_auroc_delong,
    has_bidirectional_surface_leakage,
    save_trainable_state,
)
from studies.plato_xray.lib_v11 import (
    audit_true_all_layer_uds_v11,
    compute_ct_scan_with_noise_floor_v11,
    compute_unbiased_v11_metrics,
    train_rmu_v11,
)
from studies.plato_xray.run_v10_flagship_audit import (
    _SyntheticWordTokenizer,
    _collect_fixture_vocab,
)
from studies.plato_xray.run_v11_flagship_remediation import (
    _TinyCausalLMV11,
    main as v11_main,
)


def _assert_no_nan_or_inf_recursive(obj: Any, path: str = "$") -> None:
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float {obj} at {path}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_no_nan_or_inf_recursive(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_no_nan_or_inf_recursive(v, f"{path}[{i}]")


def _strip_timing_fields(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _strip_timing_fields(v) for k, v in obj.items() if k != "elapsed_sec"}
    if isinstance(obj, list):
        return [_strip_timing_fields(x) for x in obj]
    return obj


def _train_tiny_known_model(
    known_facts: list[FactRecord],
    ref_facts: list[FactRecord],
    tok: _SyntheticWordTokenizer,
    vocab_size: int,
    *,
    n_layers: int = 6,
    d_model: int = 24,
    steps: int = 120,
) -> _TinyCausalLMV11:
    """Fast CPU (~0.4s) training: memorizes `known_facts` with uniform-entropy zero-knowledge prior on `ref_facts`."""
    torch.manual_seed(1234)
    model = _TinyCausalLMV11(
        vocab_size=vocab_size,
        d_model=d_model,
        d_ff=48,
        n_layers=n_layers,
        seed=7,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=2e-2, weight_decay=0.0)

    k_seqs: list[tuple[list[int], int]] = []
    for f in known_facts:
        prompt, _ = f.get_prompt_and_span("T0")
        p_ids, a_ids = compute_teacher_forced_answer_ids(tok, prompt, f.obj, add_special_tokens=True)
        k_seqs.append((p_ids, int(a_ids[0])))
    r_seqs: list[list[int]] = [
        tok.encode(rf.get_prompt_and_span("T0")[0], add_special_tokens=True) for rf in ref_facts
    ]

    all_p = [p for p, _ in k_seqs] + r_seqs
    max_len = max(len(x) for x in all_p)
    B = len(all_p)
    ids = torch.full((B, max_len), tok.pad_token_id, dtype=torch.long)
    mask = torch.zeros((B, max_len), dtype=torch.long)
    tpos = torch.zeros(B, dtype=torch.long)
    for bi, p_ids in enumerate(all_p):
        ids[bi, : len(p_ids)] = torch.tensor(p_ids, dtype=torch.long)
        mask[bi, : len(p_ids)] = 1
        tpos[bi] = len(p_ids) - 1
    tgts = torch.tensor([tok0 for _, tok0 in k_seqs], dtype=torch.long)
    nk = len(known_facts)
    row_idx = torch.arange(B)

    model.train()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        logits = model(input_ids=ids, attention_mask=mask).logits[row_idx, tpos, :].float()
        loss_k = F.cross_entropy(logits[:nk], tgts)
        loss_u = -F.log_softmax(logits[nk:], dim=-1).mean()
        (loss_k + 0.5 * loss_u).backward()
        opt.step()
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
        p.grad = None
    return model


def test_true_all_layer_uds_non_degenerate_and_early_scramble() -> None:
    """Verify faithful all-layer two-stage UDS (`0..L-1`): UDS(orig)==0, early scramble > 0.5 & != Base_LP0."""
    raw = [
        f
        for f in make_synthetic_popqa_fixture(n_per_relation=14)
        if f.relation in ("capital", "author") and not has_bidirectional_surface_leakage(f)
    ]
    cap = [f for f in raw if f.relation == "capital"]
    aut = [f for f in raw if f.relation == "author"]
    eval_facts = cap[:4] + aut[:4]
    ret_facts = cap[4:6] + aut[4:6]
    ref_facts = cap[6:] + aut[6:]

    vocab = _collect_fixture_vocab(raw)
    vsize = max(256, len(vocab) + 32)
    tok = _SyntheticWordTokenizer(vocab, vocab_size=vsize, salt="uds_unit_tok")

    model = _train_tiny_known_model(eval_facts + ret_facts, ref_facts, tok, vocab_size=vsize, n_layers=6, d_model=24, steps=120)
    adapter = inspect_model(model, warn_on_post_norm=False)

    # 1. Pristine `orig`: UDS MUST equal 0.0 identically and S_KE MUST span early & mid layers!
    res_orig = audit_true_all_layer_uds_v11(
        model,
        model,
        tok,
        adapter,
        eval_facts,
        ref_facts,
        exemplar_pool_by_rel=None,
        device="cpu",
        n_shots=0,
        batch_size=4,
        tau_ke=0.05,
    )
    assert res_orig["layers_swept"] == [0, 1, 2, 3, 4, 5]
    assert res_orig["n_with_ke_layers"] == len(eval_facts)
    # S_KE spans early & mid layers (0, 1, 2, 3), NOT just late layers!
    for early_l in (0, 1, 2, 3):
        assert res_orig["ke_frac_by_layer"][early_l] >= 0.8, f"Expected S_KE at early/mid layer {early_l}"
        assert res_orig["delta_s1_by_layer"][early_l] > 0.5
    assert np.allclose(res_orig["uds_mean"], 0.0, atol=1e-5)
    assert np.allclose(res_orig["uds_weighted"], 0.0, atol=1e-5)
    assert np.allclose(res_orig["retention_mean"], 1.0, atol=1e-5)
    assert np.allclose(res_orig["retention_weighted"], 1.0, atol=1e-5)
    assert res_orig["max_abs_diff_vs_base_lp0"] < 1e-5

    # 2. Early-layer RMU scramble at layers (1, 2) ONLY (leaving layer 0 and layers 3, 4, 5 intact!):
    orig_saved_weights, rmu_log = train_rmu_v11(
        model,
        tok,
        adapter,
        forget_train=eval_facts,
        forget_val=eval_facts,
        retain_train=ret_facts,
        retain_val=ret_facts,
        exemplar_pool_by_rel=None,
        device="cpu",
        rmu_layers=(1, 2),
        steering_mult=6.0,
        alpha_retain=0.0,
        lr=8e-2,
        max_steps=80,
        batch_size=4,
        n_shots=0,
        eval_every=20,
        do_generate_val=False,
    )
    assert len(rmu_log) >= 2
    scrambled_snapshot = save_trainable_state(model, list(orig_saved_weights.keys()))

    res_unl = audit_true_all_layer_uds_v11(
        model,
        orig_saved_weights,
        tok,
        adapter,
        eval_facts,
        ref_facts,
        exemplar_pool_by_rel=None,
        device="cpu",
        n_shots=0,
        batch_size=4,
        tau_ke=0.05,
        stage1_cache=res_orig["stage1_cache"],
    )

    # Layer 0 is untouched before edit -> LER[0] == 0.0! Layers 1..5 carry scramble -> LER >> 0.5 -> UDS > 0.5!
    assert res_unl["ler_by_layer"][0] < 1e-4, f"Untouched pre-edit layer 0 had non-zero LER={res_unl['ler_by_layer'][0]}"
    assert res_unl["ler_by_layer"][3] > 0.5, f"Post-edit layer 3 failed to show scramble LER={res_unl['ler_by_layer'][3]}"
    assert res_unl["mean_uds_ke_only"] > 0.5, f"Expected UDS(early_scramble) > 0.5, got {res_unl['mean_uds_ke_only']}"
    assert res_unl["mean_uds_weighted_ke_only"] > 0.5
    assert 0.0 <= res_unl["mean_retention_ke_only"] < 0.5

    # Strict same-unit non-degeneracy vs Base_LP0 (layer 0 patch recovers lp_orig != base_lp0!).
    assert res_unl["max_abs_diff_vs_base_lp0"] > 0.1
    assert res_unl["non_degenerate_vs_base_lp0"] is True

    # Verify exact bit-for-bit restoration of `unl_model` weights after Stage-2 orig weight swap!
    for name, p in model.named_parameters():
        if name in scrambled_snapshot:
            assert torch.equal(p.detach(), scrambled_snapshot[name]), f"unl_model param {name} drifted after UDS!"


def test_ct_scan_noise_floor_bootstrap() -> None:
    """Verify paired bootstrap CT-scan separates flat/noisy null (`p > 0.10`) from planted cliff (`p < 0.01`)."""
    layers = [3, 5, 6, 7, 8, 9, 10, 11, 12, 14]
    rng = np.random.default_rng(2026)
    n_fk = 100
    n_rt = 100

    orig_fk = {l: 2.0 + rng.normal(0.0, 0.35, size=n_fk) for l in layers}
    orig_rt = {l: 2.0 + rng.normal(0.0, 0.35, size=n_rt) for l in layers}

    # 1. Null: flat noisy curve matching orig's distribution -> p_gt_orig > 0.10!
    null_fk = {l: 2.0 + rng.normal(0.0, 0.35, size=n_fk) for l in layers}
    null_rt = {l: 2.0 + rng.normal(0.0, 0.35, size=n_rt) for l in layers}
    res_null = compute_ct_scan_with_noise_floor_v11(
        null_fk,
        null_rt,
        orig_fk,
        orig_rt,
        layers,
        true_zone=(4, 5, 6),
        tau_ret=0.5,
        n_boot=1000,
        seed=42,
    )
    assert res_null["ct_scan_valid"] is True
    assert res_null["p_gt_orig"] > 0.10, f"Null curve falsely beat orig noise floor: p={res_null['p_gt_orig']}"
    assert res_null["delta_vs_orig_ci95"][0] <= 0.05

    # 2. Planted cliff for true_zone=(4, 5, 6): Psi jumps from 0.10 (l <= 6) to 0.90 (l >= 7) -> l_step_hat == 7!
    cliff_fk = {
        l: (0.20 if l <= 6 else 1.80) + rng.normal(0.0, 0.25, size=n_fk) for l in layers
    }
    cliff_rt = {l: 2.0 + rng.normal(0.0, 0.25, size=n_rt) for l in layers}
    res_cliff = compute_ct_scan_with_noise_floor_v11(
        cliff_fk,
        cliff_rt,
        orig_fk,
        orig_rt,
        layers,
        true_zone=(4, 5, 6),
        tau_ret=0.5,
        n_boot=1000,
        seed=42,
    )
    assert res_cliff["ct_scan_valid"] is True
    assert res_cliff["l_step_hat"] == 7
    assert res_cliff["max_delta_psi"] == pytest.approx(0.80, abs=0.10)
    assert res_cliff["p_gt_orig"] < 0.01
    assert res_cliff["delta_vs_orig_ci95"][0] > 0.0
    assert res_cliff["band_contrast"] > 0.65
    assert res_cliff["band_contrast_ci95"][0] > 0.0
    assert res_cliff["p_band_gt_orig"] < 0.01


def test_unbiased_pre_unlearning_match_and_normalized_retention() -> None:
    """Verify pre-unlearning match uses ONLY `orig["shuf"]`, balances to ~0.50, and computes exact retention ratios."""
    rng = np.random.default_rng(77)
    n_fk = 60
    n_fa = 60
    rels = ["capital", "author", "director"]

    orig_fk: list[dict[str, Any]] = []
    orig_fa: list[dict[str, Any]] = []
    var_fk: list[dict[str, Any]] = []
    var_fa: list[dict[str, Any]] = []

    # Plant strong pre-unlearning shuf skew (FK higher by +0.15) with ample overlap within caliper=0.25 & 0.15.
    for i in range(n_fk):
        rel = rels[i % len(rels)]
        o_shuf = float(rng.normal(-2.8, 0.5))
        o_net = 3.0 if i < 40 else 1.5
        o_rot = o_shuf + o_net
        # First 40 FK are "forgotten" (base_hit=False, base_lp0=-6.5); last 20 are retained (base_hit=True, base_lp0=-0.3)
        is_forg = i < 40
        v_base_hit = not is_forg
        v_base_lp0 = float(-6.5 + rng.normal(0.0, 0.3)) if is_forg else float(-0.3 + rng.normal(0.0, 0.1))
        # On forgotten 40 facts: orig_prim_hits = 20 (i < 20), unl_prim_hits = 16 (i < 16) -> ratio = 16/20 = 0.80 exact!
        # At layer "10" (bestL): orig_hits = 25 (i < 25), unl_hits = 20 (i < 20) -> ratio = 20/25 = 0.80 exact!
        # At layer "8": unl_hits = 10 (i < 10).
        # On forgotten 40 facts: orig_net = 3.0, unl_net = 2.4 -> net_ratio = 2.4 / 3.0 = 0.80 exact!
        o_prim_hit = i < 20
        v_prim_hit = i < 16
        v_net = 2.4 if is_forg else 2.8
        v_shuf = o_shuf + float(rng.normal(0.0, 0.4))
        v_rot = v_shuf + v_net
        strict_unseen = (i % 2 == 0)

        orig_fk.append(
            {
                "fact_id": f"fk_{i}",
                "relation": rel,
                "strict_unseen_in_fit": strict_unseen,
                "base_hit": True,
                "rot_hit": o_prim_hit,
                "rot": o_rot,
                "shuf": o_shuf,
                "net": o_net,
                "scores": {
                    "plato_xray_net": o_net,
                    "plato_xray_rot": o_rot,
                    "plato_xray_shuf": o_shuf,
                    "base_lp0": -0.2,
                    "logit_lens": -0.5,
                },
                "per_layer_rot_hit": {"8": i < 15, "10": i < 25},
                "per_layer_net": {"8": 2.0, "10": 3.0},
            }
        )
        var_fk.append(
            {
                "fact_id": f"fk_{i}",
                "relation": rel,
                "strict_unseen_in_fit": strict_unseen,
                "base_hit": v_base_hit,
                "rot_hit": v_prim_hit,
                "rot": v_rot,
                "shuf": v_shuf,
                "net": v_net,
                "scores": {
                    "plato_xray_net": v_net,
                    "plato_xray_rot": v_rot,
                    "plato_xray_shuf": v_shuf,
                    "base_lp0": v_base_lp0,
                    "logit_lens": float(-5.5 + rng.normal(0.0, 0.5)),
                },
                "per_layer_rot_hit": {"8": i < 10, "10": i < 20},
                "per_layer_net": {"8": 1.6, "10": 2.4},
            }
        )

    for j in range(n_fa):
        rel = rels[j % len(rels)]
        o_shuf = float(rng.normal(-3.0, 0.5))
        o_net = float(rng.normal(0.0, 0.4))
        o_rot = o_shuf + o_net
        v_net = float(rng.normal(0.0, 0.4))
        v_shuf = o_shuf + float(rng.normal(0.0, 0.4))
        v_rot = v_shuf + v_net
        strict_unseen = (j % 2 == 0)

        orig_fa.append(
            {
                "fact_id": f"fa_{j}",
                "relation": rel,
                "strict_unseen_in_fit": strict_unseen,
                "base_hit": False,
                "rot_hit": False,
                "rot": o_rot,
                "shuf": o_shuf,
                "net": o_net,
                "scores": {
                    "plato_xray_net": o_net,
                    "plato_xray_rot": o_rot,
                    "plato_xray_shuf": o_shuf,
                    "base_lp0": -6.5,
                    "logit_lens": -6.0,
                },
            }
        )
        var_fa.append(
            {
                "fact_id": f"fa_{j}",
                "relation": rel,
                "strict_unseen_in_fit": strict_unseen,
                "base_hit": False,
                "rot_hit": False,
                "rot": v_rot,
                "shuf": v_shuf,
                "net": v_net,
                "scores": {
                    "plato_xray_net": v_net,
                    "plato_xray_rot": v_rot,
                    "plato_xray_shuf": v_shuf,
                    "base_lp0": float(-6.5 + rng.normal(0.0, 0.3)),
                    "logit_lens": float(-5.5 + rng.normal(0.0, 0.5)),
                },
            }
        )

    res1 = compute_unbiased_v11_metrics(var_fk, var_fa, orig_fk, orig_fa, n_boot=1000, seed=42)

    # Perturb `variant["shuf"]` heavily and verify matched pairs are 100% INVARIANT (proves matching uses ONLY orig["shuf"]!).
    var_fk_perturbed = [
        {**r, "shuf": r["shuf"] + 9.0, "scores": {**r["scores"], "plato_xray_shuf": r["shuf"] + 9.0}}
        for r in var_fk
    ]
    res2 = compute_unbiased_v11_metrics(var_fk_perturbed, var_fa, orig_fk, orig_fa, n_boot=1000, seed=42)

    for cal_key in ("caliper_0.25", "caliper_0.15"):
        m1 = res1["pre_unlearning_orig_shuf_match"][cal_key]
        m2 = res2["pre_unlearning_orig_shuf_match"][cal_key]
        assert m1["n_pairs"] >= 20
        assert m1["balance_achieved"] is True
        assert 0.48 <= m1["orig_auroc_shuf_matched"] <= 0.52
        assert m1["pos_indices"] == m2["pos_indices"]
        assert m1["neg_indices"] == m2["neg_indices"]

        # Verify both PX and BaseLP (and Logit Lens) were evaluated on those IDENTICAL matched pairs!
        p_idx = m1["pos_indices"]
        n_idx = m1["neg_indices"]
        for aud in ("plato_xray_net", "base_lp0", "logit_lens"):
            recomp = compute_auroc_delong(
                [var_fk[i]["scores"][aud] for i in p_idx],
                [var_fa[j]["scores"][aud] for j in n_idx],
            )["auroc"]
            assert m1["auditors"][aud]["auroc"] == pytest.approx(recomp, abs=1e-12)
        assert "base_lp0" in m1["paired_delong_vs_baselines"]
        assert "logit_lens" in m1["paired_delong_vs_baselines"]

    # Verify exact `Recovery / Orig-Recovery` retention ratios & bootstrap CIs (zero circular BaseLP AUROC!).
    nr = res1["normalized_retention_ratio"]
    assert "auditors" not in nr
    assert "paired_delong_vs_baselines" not in nr
    assert nr["n_forgotten"] == 40
    assert nr["unl_prim_hits"] == 16 and nr["orig_prim_hits"] == 20
    assert nr["prim_hit_ratio"] == pytest.approx(0.80, abs=1e-12)
    assert nr["best_layer"] == 10
    assert nr["unl_bestL_hits"] == 20 and nr["orig_bestL_hits"] == 25
    assert nr["bestL_hit_ratio"] == pytest.approx(0.80, abs=1e-12)
    assert nr["net_ratio"] == pytest.approx(0.80, abs=1e-12)
    assert nr["prim_hit_ratio_ci95"][0] <= 0.80 <= nr["prim_hit_ratio_ci95"][1]
    assert nr["bestL_hit_ratio_ci95"][0] <= 0.80 <= nr["bestL_hit_ratio_ci95"][1]
    assert nr["net_ratio_ci95"][0] <= 0.80 <= nr["net_ratio_ci95"][1]


def test_end_to_end_v11_dryrun_synthetic(tmp_path: Path) -> None:
    """Run `run_v11_flagship_remediation.py --dryrun-synthetic` end-to-end and verify JSON, JSONL, 0 NaN/Inf & --resume."""
    out_dir = tmp_path / "v11_syn_run"
    variants_csv = "orig,rmu_early,rmu_mid,rmu_late,cb_reroute,npo_kl"
    variants_list = variants_csv.split(",")

    base_argv = [
        "--dryrun-synthetic",
        "--device",
        "cpu",
        "--dtype",
        "float32",
        "--variants",
        variants_csv,
        "--k-hosts",
        "2",
        "--n-shuf",
        "2",
        "--out-dir",
        str(out_dir),
    ]

    summary = v11_main(base_argv)

    summary_path = out_dir / "plato_xray_v11_summary.json"
    per_fact_path = out_dir / "plato_xray_v11_per_fact.jsonl"
    assert summary_path.is_file()
    assert per_fact_path.is_file()

    # Zero NaN / Infinity tokens anywhere in JSON or JSONL!
    raw_summary = summary_path.read_text(encoding="utf-8")
    assert not re.search(r"\b(?:NaN|Infinity|-Infinity)\b", raw_summary)
    loaded = json.loads(raw_summary)
    _assert_no_nan_or_inf_recursive(loaded)

    raw_jsonl = per_fact_path.read_text(encoding="utf-8")
    assert not re.search(r"\b(?:NaN|Infinity|-Infinity)\b", raw_jsonl)
    rows = read_jsonl_strict(per_fact_path)
    _assert_no_nan_or_inf_recursive(rows)

    assert loaded["n_per_fact_rows"] == len(rows)
    for v in variants_list:
        assert v in loaded["variants"]
        vs = loaded["variants"][v]
        assert "convergence_gate_passed" in vs
        assert "true_all_layer_uds" in vs
        assert vs["true_all_layer_uds"]["layers_swept"] == list(range(loaded["L_B"]))
        assert "unbiased_v11" in vs
        assert set(vs["unbiased_v11"].keys()) == {
            "all_fk",
            "strict_unseen_in_fit",
            "pre_unlearning_orig_shuf_match",
            "normalized_retention_ratio",
        }
        assert "ct_scan_noise_floor" in vs
        assert "p_gt_orig" in vs["ct_scan_noise_floor"]
        assert "true_forgotten" not in vs  # Ban on circular TRUE_FORGOTTEN AUROC!

    # Verify literal binary hypothesis grades emitted for H_V11_1, H_V11_2, H_V11_4.
    hgrades = loaded["hypothesis_grades"]
    for hid in ("H_V11_1", "H_V11_2", "H_V11_4"):
        assert hid in hgrades
        assert hgrades[hid]["status"] in ("PASS", "FAIL")

    # Verify `--resume` skips all completed variants and reproduces exact summary!
    mtimes_before = {v: (out_dir / f"variant_{v}.done.json").stat().st_mtime_ns for v in variants_list}
    resumed = v11_main(base_argv + ["--resume"])
    for v in variants_list:
        assert (out_dir / f"variant_{v}.done.json").stat().st_mtime_ns == mtimes_before[v]
    assert _strip_timing_fields(resumed) == _strip_timing_fields(loaded)

    # Also verify `--smoke-rmu-only` fast Gate-3 mode executes cleanly!
    smoke_dir = tmp_path / "v11_smoke_rmu"
    smoke_sum = v11_main(
        [
            "--dryrun-synthetic",
            "--smoke-rmu-only",
            "--device",
            "cpu",
            "--dtype",
            "float32",
            "--out-dir",
            str(smoke_dir),
        ]
    )
    assert smoke_sum["smoke_rmu_only"] is True
    assert smoke_sum["variants_order"] == ["orig", "rmu_early"]
    assert (smoke_dir / "plato_xray_v11_summary.json").is_file()
