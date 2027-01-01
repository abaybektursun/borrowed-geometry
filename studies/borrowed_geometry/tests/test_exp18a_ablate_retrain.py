"""Gate-2 CPU Unit & Integration Tests for Exp 18A (Ablate -> Retrain Kill-Test)
and Exp 17A hardening patches (init_seed determinism & zero-drop AUROC).

Runs 100% on CPU with ZERO network access.
"""
from __future__ import annotations

import copy
import json
import math
import random
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import pytest
import torch
import torch.nn as nn

from studies.borrowed_geometry.experiments import exp17a_physics_closure as exp17a_mod
from studies.borrowed_geometry.experiments import exp18a_ablate_retrain_killtest as exp18a_mod
from studies.borrowed_geometry.experiments.exp18a_ablate_retrain_killtest import (
    MODEL_SPECS,
    SECOND_ORDER_ARMS,
    WHACKAMOLE_ARM_NAME,
    build_ablation_sets,
    build_synthetic_dry_bundle,
    classify_pre_registered_hypothesis,
    compute_retained_skill,
    compute_surviving_head_autopsy,
    main as exp18a_main,
    make_task,
    sample_kv_group_matched_random,
    select_kv_group_eng,
    should_trigger_whackamole,
)
from studies.borrowed_geometry.lib.backbones import FrozenHFSlice
from studies.borrowed_geometry.lib.clean_adapter import (
    CandidateSpec,
    HeadAblationContext,
    compute_corpus_head_means,
    default_clean_schedule,
    fit_adapter_clean,
)
from studies.borrowed_geometry.lib.exp17a_physics import is_valid_json
from studies.borrowed_geometry.lib.tasks import InContextLinearRegressionTask
from studies.borrowed_geometry.lib.transfer import LinearTransferModel


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_tiny_llama_slice(*, zero_mlp: bool = True, global_offset: int = 12) -> tuple[FrozenHFSlice, nn.Module]:
    from transformers import LlamaConfig, LlamaModel

    torch.manual_seed(18100)
    cfg = LlamaConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=8,
        num_key_value_heads=2,
        rms_norm_eps=1e-5,
    )
    base = LlamaModel(cfg).eval()
    sl = FrozenHFSlice.from_hf_model(
        base, 0, 1, compute_dtype=torch.float32, mode="pretrained", zero_mlp=zero_mlp
    ).eval()
    sl.layer_indices = [global_offset, global_offset + 1]
    return sl, base


# ---------------------------------------------------------------------------
# 1. fit_adapter_clean: determinism, val!=test, locked pre_rmsnorm, symmetry
# ---------------------------------------------------------------------------

def test_fit_adapter_clean_determinism_and_invariants() -> None:
    sl, _ = _make_tiny_llama_slice(zero_mlp=True, global_offset=12)
    task, _ = make_task("c1a")
    cands = default_clean_schedule(base_steps=6, base_seed=42, primary_lr=1e-3, alt_lrs=(3e-3,))

    # Scramble global RNG differently before two identical calls
    torch.manual_seed(111)
    _ = torch.randn(500)
    m1, res1 = fit_adapter_clean(
        sl,
        task,
        device="cpu",
        candidates=cands,
        val_tag="val_split_a",
        test_tag="test_split_b",
        pre_readout_rmsnorm=False,
        dry=True,
    )

    torch.manual_seed(999999)
    _ = torch.randn(1337)
    m2, res2 = fit_adapter_clean(
        sl,
        task,
        device="cpu",
        candidates=cands,
        val_tag="val_split_a",
        test_tag="test_split_b",
        pre_readout_rmsnorm=False,
        dry=True,
    )

    assert torch.equal(m1.input_enc.weight, m2.input_enc.weight)
    assert torch.equal(m1.decoder.weight, m2.decoder.weight)
    assert res1["primary_fixed_test_max_len"] == res2["primary_fixed_test_max_len"]
    assert res1["val_selected_test_max_len"] == res2["val_selected_test_max_len"]
    assert res1["selected_idx"] == res2["selected_idx"]

    # Locked pre_readout_rmsnorm=False across all candidates & model
    assert m1.pre_readout_rmsnorm is False
    assert res1["pre_readout_rmsnorm"] is False
    assert res1["n_candidates"] == 2
    assert len(res1["candidates"]) == 2
    for c in res1["candidates"]:
        assert c["pre_readout_rmsnorm"] is False
        assert c["train_steps"] == 6
        assert math.isfinite(c["val_selection_metric"])

    # Locked pre_readout_rmsnorm=True stays strictly True across all candidates
    m_rms, res_rms = fit_adapter_clean(
        sl,
        task,
        device="cpu",
        candidates=cands,
        val_tag="val_split_a",
        test_tag="test_split_b",
        pre_readout_rmsnorm=True,
        dry=True,
    )
    assert m_rms.pre_readout_rmsnorm is True
    assert res_rms["pre_readout_rmsnorm"] is True
    assert all(c["pre_readout_rmsnorm"] is True for c in res_rms["candidates"])

    # Strict val_tag != test_tag enforcement
    with pytest.raises(ValueError, match="distinct"):
        fit_adapter_clean(
            sl, task, device="cpu", candidates=cands, val_tag="same_tag", test_tag="same_tag", dry=True
        )
    with pytest.raises(ValueError, match="distinct"):
        fit_adapter_clean(
            sl, task, device="cpu", candidates=cands, val_tag="", test_tag="test_ok", dry=True
        )

    # Verify Task 1A uses BCE (bit_err in [0, 1]), NOT silent MSE fallback!
    task_1a, _ = make_task("1a")
    assert getattr(task_1a, "loss_kind", None) == "bce"
    m_1a, res_1a = fit_adapter_clean(
        sl,
        task_1a,
        device="cpu",
        candidates=[CandidateSpec(lr=1e-3, train_steps=4, init_seed=7, train_seed=7, label="p")],
        train_min_len=2,
        train_max_len=4,
        eval_lengths=(4, 8),
        val_tag="v1a",
        test_tag="t1a",
        dry=True,
    )
    assert m_1a.loss_kind == "bce"
    assert 0.0 <= res_1a["val_selected_test_max_len"] <= 1.0


# ---------------------------------------------------------------------------
# 2. HeadAblationContext: parity, exact 0.0 Q-head gradient, mean mode, errors
# ---------------------------------------------------------------------------

def test_head_ablation_context_parity_grad_mean_and_errors() -> None:
    sl, base = _make_tiny_llama_slice(zero_mlp=True, global_offset=12)
    x = torch.randn(2, 10, 32)

    # A. Exact 0.0 parity when heads=[]
    with torch.no_grad():
        y_base = sl(x)
        with HeadAblationContext(sl, [], mode="zero", use_global_indices=True):
            y_empty = sl(x)
    assert (y_base - y_empty).abs().max().item() == 0.0

    # B. Exact 0.0 gradient into ablated Q-head rows AND strictly nonzero into untouched Q-heads
    sl_grad = copy.deepcopy(sl)
    q_proj = sl_grad.layers[0].self_attn.q_proj
    q_proj.weight.requires_grad_(True)
    # n_q=8, n_kv=2, hidden=32 -> head_dim=4; ablate head 1 (inside kv0 = heads 0..3) at global layer 12
    ab_head = 1
    hd = 4
    with HeadAblationContext(sl_grad, [(12, ab_head)], mode="zero", use_global_indices=True):
        y = sl_grad(x)
        loss = (y ** 2).mean()
        loss.backward()

    assert q_proj.weight.grad is not None
    ab_grad = q_proj.weight.grad[ab_head * hd : (ab_head + 1) * hd]
    assert ab_grad.abs().max().item() == 0.0, f"Expected exact 0.0 grad for ablated Q-head, got {ab_grad.abs().max()}"
    for h_ok in range(8):
        if h_ok == ab_head:
            continue
        ok_grad = q_proj.weight.grad[h_ok * hd : (h_ok + 1) * hd]
        assert ok_grad.abs().max().item() > 1e-6, f"Expected nonzero grad for untouched Q-head {h_ok}"

    # C. Exact mean-mode replacement & compute_corpus_head_means
    corpus_batches = [torch.randn(1, 8, 32) for _ in range(4)]
    means = compute_corpus_head_means(sl, corpus_batches, device="cpu", use_global_indices=True)
    assert set(means.keys()) == {12, 13}
    assert means[12].shape == (8, 4)

    captured_pre: list[torch.Tensor] = []
    captured_ref: list[torch.Tensor] = []
    o_proj = sl.layers[0].self_attn.o_proj

    def _cap_ref(_m, args):
        captured_ref.append(args[0].detach().clone())

    def _cap_ab(_m, args):
        captured_pre.append(args[0].detach().clone())

    with torch.no_grad():
        h_ref = o_proj.register_forward_pre_hook(_cap_ref)
        _ = sl(x)
        h_ref.remove()

        with HeadAblationContext(
            sl, [(12, 2), (12, 5)], mode="mean", mean_vectors=means, use_global_indices=True
        ):
            # Register AFTER __enter__ so this pre-hook sees the replaced tensor right before o_proj!
            h_ab = o_proj.register_forward_pre_hook(_cap_ab)
            _ = sl(x)
            h_ab.remove()

    ref_4d = captured_ref[0].reshape(2, 10, 8, 4)
    ab_4d = captured_pre[0].reshape(2, 10, 8, 4)
    for hi in (2, 5):
        target = means[12][hi].reshape(1, 1, 4).expand(2, 10, 4)
        assert (ab_4d[:, :, hi, :] - target).abs().max().item() < 1e-6
    for hi in (0, 1, 3, 4, 6, 7):
        assert torch.equal(ab_4d[:, :, hi, :], ref_4d[:, :, hi, :])

    # D. o_proj.bias is not None is supported (e.g. GPTNeoX/Pythia dense.bias):
    # pre-hook zeroes head h's contribution z_h W_{o,h} while keeping shared bias b_o intact!
    sl_bias = copy.deepcopy(sl)
    sl_bias.layers[0].self_attn.o_proj.bias = nn.Parameter(torch.full((32,), 0.25))
    with torch.no_grad():
        with HeadAblationContext(sl_bias, [(12, h) for h in range(8)], mode="zero", use_global_indices=True):
            y_all_zero = sl_bias(x)
        # Layer 12 attn output with all heads zeroed == b_o (0.25), leaving finite output
        assert torch.isfinite(y_all_zero).all()

    # E. Out-of-range layer / head raises ValueError
    with pytest.raises(ValueError, match="not in slice"):
        with HeadAblationContext(sl, [(99, 0)], mode="zero", use_global_indices=True):
            pass
    with pytest.raises(ValueError, match="out of range"):
        with HeadAblationContext(sl, [(5, 0)], mode="zero", use_global_indices=False):
            pass
    with pytest.raises(ValueError, match="Head index"):
        with HeadAblationContext(sl, [(12, 8)], mode="zero", use_global_indices=True):
            pass
    with pytest.raises(ValueError, match="Head index"):
        with HeadAblationContext(sl, [(12, -1)], mode="zero", use_global_indices=True):
            pass


# ---------------------------------------------------------------------------
# 3. KV-Group Selection & Matched Random Controls (Synthetic + Saved Probes)
# ---------------------------------------------------------------------------

def test_kv_group_selection_and_matched_random_zero_overlap() -> None:
    bundle = build_synthetic_dry_bundle(device=torch.device("cpu"), compute_dtype=torch.float32)
    sets = build_ablation_sets(
        bundle["english_probe"],
        bundle["slice_layers"],
        bundle["n_q"],
        bundle["n_kv"],
        model_key="dry_synth",
    )

    kv_eng_groups = {tuple(x) for x in sets["kv_group_eng"]["meta"]["kv_groups"]}
    kv_eng_heads = set(sets["kv_group_eng"]["heads"])
    g_size = bundle["n_q"] // bundle["n_kv"]
    assert len(kv_eng_heads) == len(kv_eng_groups) * g_size

    eng_counts: dict[int, int] = {}
    for gL, _ in kv_eng_groups:
        eng_counts[gL] = eng_counts.get(gL, 0) + 1

    for d_idx in range(3):
        rset = sets[f"rand_kv_group_d{d_idx}"]
        r_groups = {tuple(x) for x in rset["meta"]["kv_groups"]}
        r_heads = set(rset["heads"])
        # Exact same per-layer KV-group counts AND zero overlap
        r_counts: dict[int, int] = {}
        for gL, _ in r_groups:
            r_counts[gL] = r_counts.get(gL, 0) + 1
        assert r_counts == eng_counts
        assert len(r_groups & kv_eng_groups) == 0
        assert len(r_heads & kv_eng_heads) == 0
        assert len(r_heads) == len(kv_eng_heads)

    # Also test against real saved probes on disk if present
    study_dir = _REPO_ROOT / "studies" / "borrowed_geometry"
    expected_k1 = {
        "llama31_8b": [(14, 26)],
        "qwen25_7b": [(13, 13)],
        "mistral_7b": [(17, 22)],
    }
    for mkey, exp_k1 in expected_k1.items():
        spec = MODEL_SPECS[mkey]
        probe_path = study_dir / spec["probe_rel_path"]
        if not probe_path.is_file():
            continue
        probe = json.loads(probe_path.read_text(encoding="utf-8"))
        lo, hi = spec["slice"]
        sl_layers = list(range(lo, hi + 1))
        msets = build_ablation_sets(probe, sl_layers, spec["n_q"], spec["n_kv"], model_key=mkey)
        assert msets["k1_prev"]["heads"] == exp_k1
        assert len(msets["k8_eng"]["heads"]) == 8
        assert len(msets["tierB_eng_wipe"]["heads"]) <= (len(sl_layers) * spec["n_q"]) // 2

        eg = {tuple(x) for x in msets["kv_group_eng"]["meta"]["kv_groups"]}
        eh = set(msets["kv_group_eng"]["heads"])
        ec: dict[int, int] = {}
        for gL, _ in eg:
            ec[gL] = ec.get(gL, 0) + 1
        for d_idx in range(3):
            rg = {tuple(x) for x in msets[f"rand_kv_group_d{d_idx}"]["meta"]["kv_groups"]}
            rh = set(msets[f"rand_kv_group_d{d_idx}"]["heads"])
            rc: dict[int, int] = {}
            for gL, _ in rg:
                rc[gL] = rc.get(gL, 0) + 1
            assert rc == ec
            assert len(rg & eg) == 0
            assert len(rh & eh) == 0

    # Fail-loud when layer has insufficient untouched KV groups
    with pytest.raises(ValueError, match="untouched KV groups"):
        sample_kv_group_matched_random(
            [(0, 0), (0, 1)], [0, 1], n_q=8, n_kv=2, rng=random.Random(0), allow_cross_layer_fallback=False
        )


# ---------------------------------------------------------------------------
# 4. Surviving-Head (S-bar) Strict Masking Test
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "task_key,ind_col,bind_col",
    [
        ("c1a", "y_slot_raw_awcos", "y_to_x_bind"),
        ("c2", "shifted_raw_awcos", "trans_bind"),
        ("1a", "task_val_retrieval", "task_key_bind"),
    ],
)
def test_surviving_head_masking_strictly_excludes_ablated_heads(
    task_key: str, ind_col: str, bind_col: str
) -> None:
    # Build 16 heads across 2 layers (8 heads/layer, 2 kv groups):
    # Ablated heads S = [(0, 0), (0, 1), (1, 0), (1, 1)] have HUGE positive (eng=0.95, task=0.95)
    # Surviving heads S-bar have strictly NEGATIVE correlation (high eng -> low task)!
    ablated = [(0, 0), (0, 1), (1, 0), (1, 1)]
    ab_set = set(ablated)
    rows: list[dict[str, float | int]] = []
    idx_s = 0
    for gL in (0, 1):
        for h in range(8):
            if (gL, h) in ab_set:
                eng_i, task_i = 0.95 + 0.01 * h, 0.99
                eng_p, task_p = 0.90 + 0.01 * h, 0.98
            else:
                idx_s += 1
                eng_i = 0.01 * idx_s
                task_i = 0.50 - 0.03 * idx_s  # exact monotone decreasing -> rho = -1.0!
                eng_p = 0.02 * idx_s
                task_p = 0.60 - 0.04 * idx_s  # exact monotone decreasing -> rho = -1.0!
            rows.append(
                {
                    "layer": gL,
                    "head": h,
                    "english_induction": eng_i,
                    "english_prev_token": eng_p,
                    "english_entropy": 2.0,
                    ind_col: task_i,
                    bind_col: task_p,
                }
            )

    autopsy = compute_surviving_head_autopsy(rows, ablated, task_key=task_key, n_q=8, n_kv=2)
    assert autopsy["n_total_heads"] == 16
    assert autopsy["n_ablated_heads"] == 4
    assert autopsy["n_surviving_heads"] == 12

    # Zero ablated heads in top10_recruited, top10_bind_surviving, or top16_recruited_heads!
    for entry in autopsy["top10_recruited"]:
        assert (entry["layer"], entry["head"]) not in ab_set
        assert entry["kv_group"] == entry["head"] // 4
    for entry in autopsy["top10_bind_surviving"]:
        assert (entry["layer"], entry["head"]) not in ab_set
    for pair in autopsy["top16_recruited_heads"]:
        assert (pair[0], pair[1]) not in ab_set

    # Exact -1.0 Spearman over surviving S-bar (unmasked would have been heavily positive!)
    assert autopsy["rho_surv_ind_vs_task_ind"]["rho"] < -0.99
    assert autopsy["rho_surv_prev_vs_task_bind"]["rho"] < -0.99


# ---------------------------------------------------------------------------
# 5. Pre-Registered H1/H2/H3 Classifier & Whack-a-Mole Trigger
# ---------------------------------------------------------------------------

def test_hypothesis_classifier_and_whackamole_trigger() -> None:
    # H1
    g_h1 = {
        "intact_viable": True,
        "rand_tierB_mean_skill": 0.92,
        "arms": {
            "tierB_eng_wipe": {"retained_skill": 0.12, "rho_surv_ind": 0.02, "top4_max_eng_ind": 0.02},
            "k1_prev": {"retained_skill": 0.40},
        },
    }
    assert classify_pre_registered_hypothesis(g_h1) == "H1_HARD_NECESSITY"

    # H2
    g_h2 = {
        "intact_viable": True,
        "rand_tierB_mean_skill": 0.88,
        "arms": {
            "tierB_eng_wipe": {"retained_skill": 0.30, "rho_surv_ind": 0.05, "top4_max_eng_ind": 0.03},
            "k1_prev": {
                "retained_skill": 0.85,
                "rho_surv_ind": 0.42,
                "p_surv_ind": 0.0005,
                "top4_any_eng_gt_010": True,
            },
        },
    }
    assert classify_pre_registered_hypothesis(g_h2) == "H2_BACKUP_ENGLISH_POOL"

    # H3
    g_h3 = {
        "intact_viable": True,
        "rand_tierB_mean_skill": 0.91,
        "arms": {
            "tierB_eng_wipe": {"retained_skill": 0.86, "rho_surv_ind": 0.04, "top4_max_eng_ind": 0.02},
            "k1_prev": {"retained_skill": 0.95},
        },
    }
    assert classify_pre_registered_hypothesis(g_h3) == "H3_GENERIC_ROUTING"

    # Non-viable baseline
    assert classify_pre_registered_hypothesis({"intact_viable": False, "arms": {}}) == "NON_VIABLE_BASELINE"

    # Whack-a-mole trigger
    trig_yes, sk_yes = should_trigger_whackamole(tierB_err=0.35, e0_intact=0.10, e_rs=1.00)
    assert trig_yes is True and sk_yes is not None and abs(sk_yes - (0.65 / 0.90)) < 1e-6
    trig_no, sk_no = should_trigger_whackamole(tierB_err=0.88, e0_intact=0.10, e_rs=1.00)
    assert trig_no is False and sk_no is not None and sk_no < 0.20
    assert compute_retained_skill(0.5, 0.99, 1.00) is None  # degenerate baseline guarded!


# ---------------------------------------------------------------------------
# 6. End-to-End --dry Execution + --resume Idempotency (Zero Re-Training!)
# ---------------------------------------------------------------------------

def test_dry_end_to_end_and_resume_idempotency(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out_dir = tmp_path / "exp18a_dry"
    rc1 = exp18a_main(
        [
            "--dry",
            "--models", "llama31_8b",
            "--regimes", "0mlp,intact",
            "--tasks", "c1a,c2,1a",
            "--seeds", "42",
            "--include-stats-matcher-check",
            "--out-dir", str(out_dir),
        ]
    )
    assert rc1 == 0
    assert is_valid_json(out_dir / "summary.json")
    assert is_valid_json(out_dir / "progress.json")
    assert is_valid_json(out_dir / "ablation_sets_llama31_8b.json")

    sum1 = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    # Expected groups:
    # 0mlp x (c1a, c2, 1a) = 3
    # intact x (c1a, c2, 1a) = 3
    # intact_stats x (1a, c1a) = 2
    assert sum1["n_groups"] == 8
    assert "llama31_8b__0mlp__c1a__s42" in sum1["groups"]
    assert "llama31_8b__intact__1a__s42" in sum1["groups"]
    assert "llama31_8b__intact_stats__c1a__s42" in sum1["groups"]
    assert "llama31_8b__intact_stats__1a__s42" in sum1["groups"]

    # Check tierB_english_mean ran on c1a s42 and NOT on c2
    assert "tierB_english_mean" in sum1["groups"]["llama31_8b__0mlp__c1a__s42"]["arms"]
    assert "tierB_english_mean" not in sum1["groups"]["llama31_8b__0mlp__c2__s42"]["arms"]

    # Inspect individual arm JSONs for strict invariants
    arm_tb = json.loads(
        (out_dir / "arms" / "llama31_8b__0mlp__c1a__s42__tierB_eng_wipe.json").read_text(encoding="utf-8")
    )
    assert arm_tb["surviving_autopsy"] is not None
    assert arm_tb["second_order_ablation"] is not None
    ab_set = {(gL, h) for gL, h in arm_tb["ablated_heads"]}
    assert arm_tb["surviving_autopsy"]["n_ablated_heads"] == len(ab_set)
    assert arm_tb["surviving_autopsy"]["n_surviving_heads"] == 32 - len(ab_set)
    for rec in arm_tb["surviving_autopsy"]["top10_recruited"]:
        assert (rec["layer"], rec["head"]) not in ab_set
    # 2nd-order heads strictly disjoint from S
    for k2_name in ("plus_top4_surv_recruited", "plus_top4_surv_eng_ind", "plus_top4_surv_eng_comb"):
        for pair in arm_tb["second_order_ablation"][k2_name]["heads"]:
            assert (pair[0], pair[1]) not in ab_set

    arm_rs = json.loads(
        (out_dir / "arms" / "llama31_8b__0mlp__c1a__s42__row_shuffle.json").read_text(encoding="utf-8")
    )
    assert arm_rs["surviving_autopsy"] is None
    assert arm_rs["fit"]["n_candidates"] == 2  # Symmetric schedule on RowShuffle!

    arm_sm = json.loads(
        (out_dir / "arms" / "llama31_8b__intact_stats__1a__s42__k0_intact.json").read_text(encoding="utf-8")
    )
    assert arm_sm["stats_matcher"] == "InputStatsMatcher"
    assert arm_sm["fit"]["pre_readout_rmsnorm"] is False

    # Second call with --resume MUST skip all completed arms without invoking fit_adapter_clean!
    def _forbid_fit(*args, **kwargs):
        raise AssertionError("fit_adapter_clean should NOT be called when all arms are already complete!")

    monkeypatch.setattr(exp18a_mod, "fit_adapter_clean", _forbid_fit)
    t0 = time.time()
    rc2 = exp18a_main(
        [
            "--dry",
            "--resume",
            "--models", "llama31_8b",
            "--regimes", "0mlp,intact",
            "--tasks", "c1a,c2,1a",
            "--seeds", "42",
            "--include-stats-matcher-check",
            "--out-dir", str(out_dir),
        ]
    )
    dt = time.time() - t0
    assert rc2 == 0
    assert dt < 2.0, f"Expected fast --resume skip, took {dt:.2f}s"
    sum2 = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert sum2 == sum1


def test_dry_whackamole_trigger_and_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Force should_trigger_whackamole=True in dry mode to test automatic 2nd-round retrain + resume."""
    out_dir = tmp_path / "exp18a_whack"
    monkeypatch.setattr(
        exp18a_mod,
        "should_trigger_whackamole",
        lambda tb, e0, rs, **kw: (True, 0.77),
    )
    rc = exp18a_main(
        [
            "--dry",
            "--models", "llama31_8b",
            "--regimes", "0mlp",
            "--tasks", "c1a",
            "--seeds", "42",
            "--skip-mean-ctrl",
            "--out-dir", str(out_dir),
        ]
    )
    assert rc == 0
    whack_path = out_dir / "arms" / f"llama31_8b__0mlp__c1a__s42__{WHACKAMOLE_ARM_NAME}.json"
    assert is_valid_json(whack_path)
    whack_data = json.loads(whack_path.read_text(encoding="utf-8"))
    tb_data = json.loads(
        (out_dir / "arms" / "llama31_8b__0mlp__c1a__s42__tierB_eng_wipe.json").read_text(encoding="utf-8")
    )
    assert whack_data["n_ablated_heads"] > tb_data["n_ablated_heads"]
    assert whack_data["surviving_autopsy"] is not None

    # Delete ONLY the whack-a-mole JSON and resume: must re-run ONLY whack-a-mole (1 call to fit_adapter_clean)
    whack_path.unlink()
    calls: list[str] = []
    orig_fit = exp18a_mod.fit_adapter_clean

    def _spy_fit(*args, **kwargs):
        calls.append("fit")
        return orig_fit(*args, **kwargs)

    monkeypatch.setattr(exp18a_mod, "fit_adapter_clean", _spy_fit)
    rc2 = exp18a_main(
        [
            "--dry",
            "--resume",
            "--models", "llama31_8b",
            "--regimes", "0mlp",
            "--tasks", "c1a",
            "--seeds", "42",
            "--skip-mean-ctrl",
            "--out-dir", str(out_dir),
        ]
    )
    assert rc2 == 0
    assert len(calls) == 1, f"Expected exactly 1 resumed fit (whackamole only), got {len(calls)}"
    assert is_valid_json(whack_path)


# ---------------------------------------------------------------------------
# 7. Exp 17A Patch Tests: init_seed Determinism, eval_tag, & Zero-Drop AUROC
# ---------------------------------------------------------------------------

def test_exp17a_fit_and_eval_adapter_init_seed_determinism_and_eval_tag() -> None:
    sl, _ = _make_tiny_llama_slice(zero_mlp=True, global_offset=0)
    task = InContextLinearRegressionTask(d=4, noise_std=0.1)

    torch.manual_seed(123)
    _ = torch.randn(256)
    m1, r1 = exp17a_mod._fit_and_eval_adapter(
        sl, task, device=torch.device("cpu"), train_steps=4, batch_size=8, seed=17042, dry=True
    )

    torch.manual_seed(987654)
    _ = torch.randn(777)
    m2, r2 = exp17a_mod._fit_and_eval_adapter(
        sl, task, device=torch.device("cpu"), train_steps=4, batch_size=8, seed=17042, dry=True
    )

    assert torch.equal(m1.input_enc.weight, m2.input_enc.weight)
    assert torch.equal(m1.decoder.weight, m2.decoder.weight)
    assert r1["eval_l64"] == r2["eval_l64"]
    assert r1["eval_l16"] == r2["eval_l16"]

    # Decoupled eval_tag evaluates on distinct split while keeping identical trained weights
    m3, r3 = exp17a_mod._fit_and_eval_adapter(
        sl,
        task,
        device=torch.device("cpu"),
        train_steps=4,
        batch_size=8,
        seed=17042,
        eval_tag="exp17a_decoupled_test_tag",
        dry=True,
    )
    assert torch.equal(m1.input_enc.weight, m3.input_enc.weight)
    assert r3["eval_l64"] != r1["eval_l64"]


def test_exp17a_auroc_baselines_all95_zero_drop_and_anchor_ar_assoc() -> None:
    rows: list[dict[str, object]] = []
    # 4 classic anchors + anchor_ar_assoc_d512 (previously silently dropped!)
    for cid in (
        "anchor_feynman_v2",
        "anchor_qwen3_30b",
        "anchor_qwen25_7b",
        "anchor_olmoe_1b_7b",
        "anchor_ar_assoc_d512",
    ):
        rows.append(
            {
                "ckpt_id": cid,
                "universe": "anchor",
                "tokens_m": 1000.0,
                "is_null": False,
                "c1a_l64": None,
                "c2_l64": None,
                "phi_platonic": 0.90,
                "phi_kcomp": 0.91,
                "phi_wang_unsigned": 0.80,
                "tau_k_max": 0.85,
                "phi_bento_single_head": 0.70,
                "max_abs_ov_id": 0.75,
            }
        )
    # 29 crystal rows (c1a < 0.35 or c2 < 0.35) -> total 34 positives
    for i in range(29):
        rows.append(
            {
                "ckpt_id": f"crystal_{i}",
                "universe": "english",
                "tokens_m": 500.0,
                "is_null": False,
                "c1a_l64": 0.20,
                "c2_l64": 0.22,
                "phi_platonic": 0.70,
                "phi_kcomp": 0.75,
                "phi_wang_unsigned": 0.65,
                "tau_k_max": 0.70,
                "phi_bento_single_head": 0.55,
                "max_abs_ov_id": 0.60,
            }
        )
    # 23 nulls (step0 + row_shuffle + integers)
    for i in range(23):
        rows.append(
            {
                "ckpt_id": f"null_{i}",
                "universe": "integers" if i < 9 else "row_shuffle",
                "tokens_m": 500.0 if i < 9 else 0.0,
                "is_null": True,
                "c1a_l64": 0.99,
                "c2_l64": 0.99,
                "phi_platonic": 0.02,
                "phi_kcomp": 0.03,
                "phi_wang_unsigned": 0.05,
                "tau_k_max": 0.05,
                "phi_bento_single_head": 0.05,
                "max_abs_ov_id": 0.05,
            }
        )
    # 38 non-null unlabeled/non-crystal rows (Proteins non-0M + Pythia intermediate checkpoints)
    for i in range(38):
        rows.append(
            {
                "ckpt_id": f"unlabeled_noncrystal_{i}",
                "universe": "proteins" if i < 8 else "pile_deduped",
                "tokens_m": 200.0,
                "is_null": False,
                "c1a_l64": 0.95 if i < 8 else None,
                "c2_l64": 0.90 if i < 8 else None,
                "phi_platonic": 0.30 if i < 8 else 0.05,
                "phi_kcomp": 0.45 if i < 8 else 0.06,
                "phi_wang_unsigned": 0.20,
                "tau_k_max": 0.20,
                "phi_bento_single_head": 0.20,
                "max_abs_ov_id": 0.20,
            }
        )

    assert len(rows) == 95
    std, all95 = exp17a_mod._compute_17a1_auroc_tables(rows)

    for mk in exp17a_mod._AUROC_METRIC_KEYS:
        # anchor_ar_assoc_d512 included in positives -> 34 pos
        assert std[mk]["n_pos"] == 34
        assert std[mk]["n_neg"] == 23
        assert std[mk]["n_total"] == 95
        assert std[mk]["n_dropped"] == 38

        # all95 drops ZERO checkpoints!
        assert all95[mk]["n_pos"] == 34
        assert all95[mk]["n_neg"] == 61
        assert all95[mk]["n_total"] == 95
        assert all95[mk]["n_dropped"] == 0
        assert all95[mk]["n_pos"] + all95[mk]["n_neg"] == 95
