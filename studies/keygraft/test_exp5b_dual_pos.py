"""Fast CPU unit tests for KEYGRAFT v4 EXP-5b (Dual-Position MoE Clamp, Resume Cache & Multi-Donor).

Covers:
  1. Single-pass `TargetMoERef` capture at both `p_subj` and `t_ans` + backwards compatibility.
  2. Multi-position `CausalMoEClampHook` (`subj`, `ans`, `subj_and_ans`, `observe_only`)
     and bit-for-bit zero off-position drift (`0.0`).
  3. `p_subj == t_ans` deduplication (zero double-clamping) for both `B=1` and mixed `B=2` batches.
  4. `G_MOE_PARITY` dual-pos verification in fp32 & bf16 across `module_list` and transformers-5.x
     `fused_3d` (OLMoE `norm_topk_prob=False` and Qwen3-MoE `norm_topk_prob=True` + `shared_expert`).
  5. Stage-level `--resume` donor checkpoint (`stage_donor.pt`) hit (skipping Donor Pass 1) and
     invalidation on `(donor, l_A, n_fit, manifest_sha256, skip_e15)` mismatches.
  6. Exact paired dual-pos statistics (`_compute_dual_pos_stats_block`) and multi-token teacher-forced
     `t_ans = p_len - 1` indexing.
  7. `MistralForCausalLM` (SentencePiece BOS, `pad_token=None`, `d_A > d_B`) and `Qwen2ForCausalLM`
     (BOS-less, biased QKV, `d_A != d_B`) donor adapter/tokenizer/Procrustes/E1.5 compatibility.
"""

from __future__ import annotations

import math
import re
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import pytest
import torch
import torch.nn as nn

from studies.keygraft import run_v4_exp5_moe as exp5
from studies.keygraft.dryrun import (
    SyntheticCausalLM,
    SyntheticCausalSelfAttention,
    SyntheticRMSNorm,
    SyntheticSwiGLUMLP,
)
from studies.keygraft.lib.align import fit_procrustes, fit_shuffled_procrustes
from studies.keygraft.lib.cache import load_torch
from studies.keygraft.lib.data import (
    filter_facts_for_tokenizers,
    locate_subject_last_token,
    make_synthetic_popqa_fixture,
)
from studies.keygraft.lib.models import inspect_model, run_startup_sanity
from studies.keygraft.run_phase0 import build_synthetic_tokenizer


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_moe_model(
    *,
    dtype: torch.dtype = torch.float32,
    hidden_size: int = 32,
    num_layers: int = 4,
    num_experts: int = 4,
    top_k: int = 2,
    seed_tag: str = "test_exp5b_moe",
) -> SyntheticCausalLM:
    return SyntheticCausalLM(
        vocab_size=256,
        hidden_size=hidden_size,
        intermediate_size=64,
        num_layers=num_layers,
        is_moe=True,
        num_experts=num_experts,
        top_k=top_k,
        expert_intermediate_size=16,
        seed_tag=seed_tag,
    ).to(device="cpu", dtype=dtype)


def _capture_mlp_out(model: nn.Module, spec: Any, inp: torch.Tensor) -> torch.Tensor:
    buf: dict[str, torch.Tensor] = {}

    def _post(mod: nn.Module, inp_a: Any, out_a: Any) -> None:
        hs = out_a[0] if isinstance(out_a, tuple) else out_a
        buf["val"] = hs.detach().clone()

    h = spec.mlp_block.register_forward_hook(_post)
    try:
        with torch.no_grad():
            model(inp)
    finally:
        h.remove()
    return buf["val"]


# ---------------------------------------------------------------------------
# 1. TargetMoERef Backwards Compatibility & Single-Pass Dual Capture
# ---------------------------------------------------------------------------


def test_target_moe_ref_backwards_compat_and_single_pass_capture() -> None:
    # Backwards-compatible instantiation without ans_* kwargs
    legacy_ref = exp5.TargetMoERef(
        top_idx_by_layer={1: torch.tensor([0, 1])},
        top_w_by_layer={1: torch.tensor([0.6, 0.4])},
        top1_by_layer={1: 0},
        expert_acts_by_layer={1: {0: torch.ones(4), 1: torch.zeros(4)}},
        shared_out_by_layer={},
    )
    assert legacy_ref.ans_top_idx_by_layer == {}
    assert legacy_ref.ans_expert_acts_by_layer == {}

    model = _make_moe_model()
    adapter = inspect_model(model, warn_on_post_norm=False)
    tok = build_synthetic_tokenizer(add_bos=False, vocab_size=256)
    facts = make_synthetic_popqa_fixture(n_per_relation=8)[:3]
    prompt_ids = []
    subj_pos = []
    for f in facts:
        pr, sp = f.get_prompt_and_span("T0")
        subj_pos.append(locate_subject_last_token(tok, pr, f.subj, char_span=sp))
        prompt_ids.append(list(tok(pr, add_special_tokens=True)["input_ids"]))

    # Equal-length single prompt -> verify EXACTLY ONE forward pass captures BOTH p_subj and t_ans!
    fwd_calls = 0

    def _count_pre(mod: nn.Module, args: Any) -> None:
        nonlocal fwd_calls
        fwd_calls += 1

    h = adapter.model.register_forward_pre_hook(_count_pre)
    try:
        refs = exp5.capture_moe_targets_for_prompts(
            adapter,
            [prompt_ids[0]],
            [subj_pos[0]],
            layers=[2, 3],
            batch_size=1,
            device=torch.device("cpu"),
            capture_ans=True,
        )
    finally:
        h.remove()

    assert fwd_calls == 1, f"Expected single forward pass for dual capture, got {fwd_calls}"
    ref = refs[0]
    t_ans = len(prompt_ids[0]) - 1
    assert subj_pos[0] != t_ans

    # Cross-check against standalone capture with subj_pos=[t_ans]
    ans_only_ref = exp5.capture_moe_targets_for_prompts(
        adapter,
        [prompt_ids[0]],
        [t_ans],
        layers=[2, 3],
        batch_size=1,
        device=torch.device("cpu"),
        capture_ans=False,
    )[0]
    for li in (2, 3):
        assert torch.equal(ref.ans_top_idx_by_layer[li], ans_only_ref.top_idx_by_layer[li])
        assert torch.allclose(ref.ans_top_w_by_layer[li], ans_only_ref.top_w_by_layer[li], atol=1e-7)
        assert ref.ans_top1_by_layer[li] == ans_only_ref.top1_by_layer[li]
        assert set(ref.ans_expert_acts_by_layer[li].keys()) == set(ans_only_ref.expert_acts_by_layer[li].keys())
        for e in ref.ans_expert_acts_by_layer[li]:
            assert torch.allclose(
                ref.ans_expert_acts_by_layer[li][e],
                ans_only_ref.expert_acts_by_layer[li][e],
                atol=1e-6,
            )


# ---------------------------------------------------------------------------
# 2. Multi-Position Clamping & Exact Zero Off-Position Drift
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["oracle_router_only", "oracle_shared_expert_acts_only", "oracle_both"])
def test_multi_position_clamping_subj_ans_and_subj_and_ans_zero_off_pos_drift(mode: str) -> None:
    model = _make_moe_model(seed_tag="test_multipos")
    adapter = inspect_model(model, warn_on_post_norm=False)
    layer_idx = 2
    spec = adapter.get_layer(layer_idx)

    # Distinct prompts of length 7: p_subj=2, t_ans=6
    host_ids = [10, 21, 32, 43, 54, 65, 76]
    target_ids = [11, 22, 99, 44, 55, 66, 88]
    p_subj = 2
    t_ans = 6

    tgt_ref = exp5.capture_moe_targets_for_prompts(
        adapter, [target_ids], [p_subj], [layer_idx], batch_size=1, device=torch.device("cpu"), capture_ans=True
    )[0]
    # Perturb target acts slightly so even shared-expert mode produces strictly non-zero deltas
    for e in list(tgt_ref.expert_acts_by_layer[layer_idx].keys()):
        tgt_ref.expert_acts_by_layer[layer_idx][e] = tgt_ref.expert_acts_by_layer[layer_idx][e] * 1.4 + 0.3
    for e in list(tgt_ref.ans_expert_acts_by_layer[layer_idx].keys()):
        tgt_ref.ans_expert_acts_by_layer[layer_idx][e] = tgt_ref.ans_expert_acts_by_layer[layer_idx][e] * 1.4 - 0.3

    inp = torch.tensor([host_ids], dtype=torch.long)
    orig_out = _capture_mlp_out(model, spec, inp)

    def _run_clamp(clamp_pos: str, positions_arg: Any = [p_subj]) -> tuple[torch.Tensor, exp5.CausalMoEClampHook]:
        mod_buf: dict[str, torch.Tensor] = {}

        def _obs(m: nn.Module, i: Any, o: Any) -> None:
            hs = o[0] if isinstance(o, tuple) else o
            mod_buf["val"] = hs.detach().clone()

        with exp5.CausalMoEClampHook(
            adapter,
            [layer_idx],
            mode=mode,
            positions=positions_arg,
            ans_positions=[t_ans],
            clamp_positions=clamp_pos,
            target_refs=[tgt_ref],
            kv_cache_safe=False,
            use_delta_clamp=True,
            record_layer_diffs=True,
        ) as hk:
            h = spec.mlp_block.register_forward_hook(_obs)
            try:
                with torch.no_grad():
                    model(inp)
            finally:
                h.remove()
        return mod_buf["val"], hk

    out_subj, hk_subj = _run_clamp("subj")
    out_ans, hk_ans = _run_clamp("ans", positions_arg=None)  # also verifies positions=None works for "ans"!
    out_dual, hk_dual = _run_clamp("subj_and_ans")

    # 1. `subj` modifies ONLY p_subj; t_ans and all other tokens are bit-for-bit 0.0 drift
    off_subj = [t for t in range(len(host_ids)) if t != p_subj]
    assert float((out_subj[0, off_subj] - orig_out[0, off_subj]).abs().max().item()) == 0.0
    assert hk_subj.max_off_pos_drift == 0.0

    # 2. `ans` modifies ONLY t_ans; p_subj and all other tokens are bit-for-bit 0.0 drift
    off_ans = [t for t in range(len(host_ids)) if t != t_ans]
    assert float((out_ans[0, off_ans] - orig_out[0, off_ans]).abs().max().item()) == 0.0
    assert hk_ans.max_off_pos_drift == 0.0

    # 3. `subj_and_ans` matches `out_subj` at p_subj, `out_ans` at t_ans, and EXACT 0.0 drift everywhere else!
    off_dual = [t for t in range(len(host_ids)) if t not in (p_subj, t_ans)]
    assert float((out_dual[0, off_dual] - orig_out[0, off_dual]).abs().max().item()) == 0.0
    assert torch.equal(out_dual[0, p_subj], out_subj[0, p_subj])
    assert torch.equal(out_dual[0, t_ans], out_ans[0, t_ans])
    assert hk_dual.max_off_pos_drift == 0.0
    assert layer_idx in hk_dual.observed_routing
    assert layer_idx in hk_dual.observed_routing_ans

    # 4. `observe_only` touches ZERO tokens and populates BOTH observed_routing & observed_routing_ans
    obs_buf: dict[str, torch.Tensor] = {}

    def _obs_only(m: nn.Module, i: Any, o: Any) -> None:
        obs_buf["val"] = (o[0] if isinstance(o, tuple) else o).detach().clone()

    with exp5.CausalMoEClampHook(
        adapter,
        [layer_idx],
        mode="observe_only",
        positions=[p_subj],
        ans_positions=[t_ans],
        clamp_positions="subj",
        kv_cache_safe=False,
    ) as hk_obs:
        h = spec.mlp_block.register_forward_hook(_obs_only)
        try:
            with torch.no_grad():
                model(inp)
        finally:
            h.remove()
    assert torch.equal(obs_buf["val"], orig_out)
    assert layer_idx in hk_obs.observed_routing
    assert layer_idx in hk_obs.observed_routing_ans


# ---------------------------------------------------------------------------
# 3. p_subj == t_ans Deduplication (Zero Double-Clamping)
# ---------------------------------------------------------------------------


def test_p_subj_equals_t_ans_deduplication_zero_double_clamping() -> None:
    model = _make_moe_model(seed_tag="test_dedup")
    adapter = inspect_model(model, warn_on_post_norm=False)
    layer_idx = 2
    spec = adapter.get_layer(layer_idx)

    seq0 = [10, 20, 30, 40, 50, 60]
    seq1 = [15, 25, 35, 45, 55, 65]
    seq_len = len(seq0)
    last_pos = seq_len - 1  # 5

    # Build a TargetMoERef where `subj` and `ans` have INTENTIONALLY DISTINCT huge perturbations:
    # if double-clamping happened or if `ans` overwrote `subj`, outputs would diverge immediately!
    base_ref0 = exp5.capture_moe_targets_for_prompts(
        adapter, [seq0], [last_pos], [layer_idx], batch_size=1, device=torch.device("cpu"), capture_ans=True
    )[0]
    base_ref1 = exp5.capture_moe_targets_for_prompts(
        adapter, [seq1], [2], [layer_idx], batch_size=1, device=torch.device("cpu"), capture_ans=True
    )[0]

    def _perturb_ref(ref: exp5.TargetMoERef, subj_shift: float, ans_shift: float) -> exp5.TargetMoERef:
        return exp5.TargetMoERef(
            top_idx_by_layer={layer_idx: ref.top_idx_by_layer[layer_idx].clone()},
            top_w_by_layer={layer_idx: ref.top_w_by_layer[layer_idx].clone()},
            top1_by_layer={layer_idx: ref.top1_by_layer[layer_idx]},
            expert_acts_by_layer={
                layer_idx: {e: a + subj_shift for e, a in ref.expert_acts_by_layer[layer_idx].items()}
            },
            shared_out_by_layer={},
            ans_top_idx_by_layer={layer_idx: ref.ans_top_idx_by_layer[layer_idx].clone()},
            ans_top_w_by_layer={layer_idx: ref.ans_top_w_by_layer[layer_idx].clone()},
            ans_top1_by_layer={layer_idx: ref.ans_top1_by_layer[layer_idx]},
            ans_expert_acts_by_layer={
                layer_idx: {e: a + ans_shift for e, a in ref.ans_expert_acts_by_layer[layer_idx].items()}
            },
            ans_shared_out_by_layer={},
        )

    pert_ref0 = _perturb_ref(base_ref0, subj_shift=2.5, ans_shift=-9.0)
    pert_ref1 = _perturb_ref(base_ref1, subj_shift=1.75, ans_shift=-3.25)

    def _run_hooked(
        inp_t: torch.Tensor,
        pos_subj: list[int],
        pos_ans: list[int],
        clamp_pos: str,
        refs: list[exp5.TargetMoERef],
    ) -> torch.Tensor:
        buf: dict[str, torch.Tensor] = {}

        def _obs(m: nn.Module, i: Any, o: Any) -> None:
            buf["val"] = (o[0] if isinstance(o, tuple) else o).detach().clone()

        with exp5.CausalMoEClampHook(
            adapter,
            [layer_idx],
            mode="oracle_both",
            positions=pos_subj,
            ans_positions=pos_ans,
            clamp_positions=clamp_pos,
            target_refs=refs,
            kv_cache_safe=False,
            use_delta_clamp=True,
            record_layer_diffs=True,
        ) as hk:
            h = spec.mlp_block.register_forward_hook(_obs)
            try:
                with torch.no_grad():
                    model(inp_t)
            finally:
                h.remove()
            assert hk.max_off_pos_drift == 0.0
        return buf["val"]

    # Case A: B=1 with p_subj == t_ans == 5 -> subj_and_ans MUST match subj BIT-FOR-BIT!
    inp_b1 = torch.tensor([seq0], dtype=torch.long)
    orig_b1 = _capture_mlp_out(model, spec, inp_b1)
    out_b1_subj = _run_hooked(inp_b1, [last_pos], [last_pos], "subj", [pert_ref0])
    out_b1_dual = _run_hooked(inp_b1, [last_pos], [last_pos], "subj_and_ans", [pert_ref0])
    assert float((out_b1_subj[0, last_pos] - orig_b1[0, last_pos]).abs().max().item()) > 1e-2
    assert torch.equal(out_b1_dual, out_b1_subj), "p_subj == t_ans MUST clamp ONCE using subj slot!"
    assert float((out_b1_dual[0, :last_pos] - orig_b1[0, :last_pos]).abs().max().item()) == 0.0

    # Case B: Mixed B=2 batch: item 0 has p_subj==t_ans==5; item 1 has p_subj=2 != t_ans=5!
    inp_b2 = torch.tensor([seq0, seq1], dtype=torch.long)
    orig_b2 = _capture_mlp_out(model, spec, inp_b2)
    out_b2_subj = _run_hooked(inp_b2, [last_pos, 2], [last_pos, last_pos], "subj", [pert_ref0, pert_ref1])
    out_b2_ans = _run_hooked(inp_b2, [last_pos, 2], [last_pos, last_pos], "ans", [pert_ref0, pert_ref1])
    out_b2_dual = _run_hooked(inp_b2, [last_pos, 2], [last_pos, last_pos], "subj_and_ans", [pert_ref0, pert_ref1])

    # Batch item 0 (p_subj == t_ans == 5): bit-exact match with single-clamp subj; pos 0..4 untouched!
    assert torch.equal(out_b2_dual[0], out_b2_subj[0])
    assert float((out_b2_dual[0, :last_pos] - orig_b2[0, :last_pos]).abs().max().item()) == 0.0

    # Batch item 1 (p_subj=2, t_ans=5): pos 2 matches subj bit-exact, pos 5 matches ans (modulo BLAS M=1 vs M=2 ULP), pos {0,1,3,4} untouched!
    assert torch.equal(out_b2_dual[1, 2], out_b2_subj[1, 2])
    assert torch.allclose(out_b2_dual[1, last_pos], out_b2_ans[1, last_pos], atol=1e-6, rtol=1e-6)
    assert float((out_b2_dual[1, [0, 1, 3, 4]] - orig_b2[1, [0, 1, 3, 4]]).abs().max().item()) == 0.0
    assert float((out_b2_dual[1, 2] - orig_b2[1, 2]).abs().max().item()) > 1e-2
    assert float((out_b2_dual[1, last_pos] - orig_b2[1, last_pos]).abs().max().item()) > 1e-2


# ---------------------------------------------------------------------------
# 4. G_MOE_PARITY Dual-Pos (fp32, bf16, module_list & fused_3d)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_g_moe_parity_dual_pos_module_list_and_fused3d(dtype: torch.dtype) -> None:
    model = _make_moe_model(dtype=dtype, seed_tag=f"parity_{dtype}")
    adapter = inspect_model(model, warn_on_post_norm=False)
    tok = build_synthetic_tokenizer(add_bos=False, vocab_size=256)
    facts = make_synthetic_popqa_fixture(n_per_relation=8)[:3]
    tol = 1e-4 if dtype == torch.float32 else 1e-3

    rep = exp5.run_g_moe_parity_check(
        adapter,
        tok,
        facts,
        post_layers=[2, 3],
        device=torch.device("cpu"),
        n_prompts=3,
        check_dual_pos=True,
    )
    assert rep["passed"] is True
    assert rep["dual_pos_passed"] is True
    assert rep["all_layers_fired"] is True
    assert "dual_pos" in rep
    dp = rep["dual_pos"]
    assert dp["passed"] is True
    assert dp["all_layers_fired"] is True
    assert dp["delta_max_abs_logit_diff"] < tol
    assert dp["batched_b2_max_abs_logit_diff"] < tol
    assert dp["internal_off_pos_max_drift"] == 0.0
    assert dp["external_off_pos_max_drift"] == 0.0
    assert dp["external_perturb_subj_max_delta"] > 0.0
    assert dp["external_perturb_ans_max_delta"] > 0.0
    assert set(dp["modes"].keys()) == {"oracle_both", "oracle_router_only", "oracle_shared_expert_acts_only"}
    for mrep in dp["modes"].values():
        assert mrep["b1_max_abs_logit_diff"] < tol
        assert mrep["b2_max_abs_logit_diff"] < tol
        assert mrep["max_off_pos_drift"] == 0.0

    # Also verify transformers-5.x fused_3d OLMoE (norm_topk=False) & Qwen3-MoE (norm_topk=True + shared_expert)
    f3d = exp5._verify_synthetic_fused3d_moe_parity(torch.device("cpu"), dtype=dtype, check_dual_pos=True)
    for tag, frep in f3d.items():
        assert frep["passed"] is True, f"{tag} failed"
        assert frep["dual_pos_passed"] is True, f"{tag} dual_pos failed"
        assert frep["dual_pos_max_abs_logit_diff"] < tol


# ---------------------------------------------------------------------------
# 5. Stage-Level --resume Donor Checkpoint (`stage_donor.pt`)
# ---------------------------------------------------------------------------


def test_resume_donor_checkpoint_hit_and_invalidation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out_dir = tmp_path / "exp5b_resume_test"

    # Pass 1: fresh synthetic run with --also-eval-dual-pos (populates stage_donor.pt)
    args1 = exp5.parse_args(
        [
            "--dryrun-synthetic",
            "--dryrun-dtype",
            "float32",
            "--also-eval-dual-pos",
            "--n-boot",
            "100",
            "--out-dir",
            str(out_dir),
        ]
    )
    sum1 = exp5.run_exp5_moe(args1)
    assert sum1["config"]["donor_cache_hit"] is False
    cache_path = out_dir / "stage_donor.pt"
    assert cache_path.is_file()

    cached = load_torch(cache_path, map_location="cpu")
    for req_k in (
        "donor_pass_t0",
        "donor_fit_ext",
        "donor_test_ext",
        "w_down_A_cpu",
        "donor_active_energy_cpu",
        "donor_meta",
        "dataset_manifest_sha256",
    ):
        assert req_k in cached, f"stage_donor.pt missing {req_k}"

    # Verify cache invalidation guards on mismatched fields
    ck = cached["cache_key"]
    ok_hit, reason_ok = exp5._try_load_donor_stage_cache(
        cache_path,
        donor_name=ck["donor"],
        l_A=ck["l_A"],
        n_fit=ck["n_fit"],
        dataset_manifest_sha256=cached["dataset_manifest_sha256"],
        fit_fact_ids=ck["fit_fact_ids"],
        test_fact_ids=ck["test_fact_ids"],
        max_new_tokens=ck["max_new_tokens"],
        skip_e15=False,
        is_syn=True,
        dryrun_dtype="float32",
    )
    assert ok_hit is not None and reason_ok == "ok"

    for bad_kwargs, expected_sub in (
        ({"donor_name": "other_donor"}, "donor mismatch"),
        ({"l_A": ck["l_A"] + 1}, "l_A mismatch"),
        ({"n_fit": ck["n_fit"] + 1}, "n_fit mismatch"),
        ({"dataset_manifest_sha256": "0" * 64}, "manifest_sha256 mismatch"),
        ({"dryrun_dtype": "bfloat16"}, "dryrun_dtype mismatch"),
    ):
        kw = dict(
            donor_name=ck["donor"],
            l_A=ck["l_A"],
            n_fit=ck["n_fit"],
            dataset_manifest_sha256=cached["dataset_manifest_sha256"],
            fit_fact_ids=ck["fit_fact_ids"],
            test_fact_ids=ck["test_fact_ids"],
            max_new_tokens=ck["max_new_tokens"],
            skip_e15=False,
            is_syn=True,
            dryrun_dtype="float32",
        )
        kw.update(bad_kwargs)
        miss, why = exp5._try_load_donor_stage_cache(cache_path, **kw)
        assert miss is None and expected_sub in why

    # Pass 2: --resume MUST skip Donor loading, screening, and extraction completely!
    orig_screen = exp5.screen_t0_recall_batched
    orig_extract = exp5.extract_layer_states_and_active_energy

    def _guard_screen(*a: Any, **kw: Any) -> Any:
        if str(kw.get("label", "")).startswith("donor"):
            raise AssertionError("Donor screening should NOT run on --resume cache hit!")
        return orig_screen(*a, **kw)

    def _guard_extract(*a: Any, **kw: Any) -> Any:
        if str(kw.get("label", "")).startswith("donor"):
            raise AssertionError("Donor extraction should NOT run on --resume cache hit!")
        return orig_extract(*a, **kw)

    monkeypatch.setattr(exp5, "screen_t0_recall_batched", _guard_screen)
    monkeypatch.setattr(exp5, "extract_layer_states_and_active_energy", _guard_extract)

    args2 = exp5.parse_args(
        [
            "--dryrun-synthetic",
            "--dryrun-dtype",
            "float32",
            "--also-eval-dual-pos",
            "--resume",
            "--n-boot",
            "100",
            "--out-dir",
            str(out_dir),
        ]
    )
    sum2 = exp5.run_exp5_moe(args2)
    assert sum2["config"]["donor_cache_hit"] is True

    # Outputs across fresh vs resumed runs MUST match identically!
    assert math.isclose(sum2["procrustes_scales"]["R_out"]["s_push"], sum1["procrustes_scales"]["R_out"]["s_push"], rel_tol=1e-7)
    for arm in ("C00", "C01", "C10", "C11_clamp_both", "C11_self_swap"):
        m1 = sum1["exp5_causal_moe_2x2"]["statistics"]["continuous_all__delta_logp_step0"]["arms"][arm]["mean"]
        m2 = sum2["exp5_causal_moe_2x2"]["statistics"]["continuous_all__delta_logp_step0"]["arms"][arm]["mean"]
        assert math.isclose(m1, m2, abs_tol=1e-6), f"Arm {arm} diverged after resume: {m1} vs {m2}"
    for arm in ("C10_dual", "C01_dual", "C11_clamp_both_dual", "C01_ans_only"):
        m1 = sum1["exp5_dual_pos_2x2"]["statistics"]["continuous_all__delta_logp_step0"]["arms_all"][arm]["mean"]
        m2 = sum2["exp5_dual_pos_2x2"]["statistics"]["continuous_all__delta_logp_step0"]["arms_all"][arm]["mean"]
        assert math.isclose(m1, m2, abs_tol=1e-6), f"Dual arm {arm} diverged after resume: {m1} vs {m2}"


# ---------------------------------------------------------------------------
# 6. Dual-Pos Statistics & Multi-Token Teacher-Forced `t_ans = p_len - 1`
# ---------------------------------------------------------------------------


def test_dual_pos_stats_block_exact_ceiling_closure_and_mcnemar() -> None:
    # 20 pairs: C00=2/20 (0.10), C01=8/20 (0.40), C01_ans=6/20 (0.30),
    # C01_dual=14/20 (0.70), C11_clamp_both=10/20 (0.50), C11_dual=16/20 (0.80), C11_self=18/20 (0.90)
    n = 20
    c00 = np.array([1] * 2 + [0] * 18, dtype=np.float64)
    c01 = np.array([1] * 8 + [0] * 12, dtype=np.float64)
    c01_ans = np.array([1] * 6 + [0] * 14, dtype=np.float64)
    c01_dual = np.array([1] * 14 + [0] * 6, dtype=np.float64)
    c10 = np.array([1] * 4 + [0] * 16, dtype=np.float64)
    c10_dual = np.array([1] * 5 + [0] * 15, dtype=np.float64)
    c11 = np.array([1] * 10 + [0] * 10, dtype=np.float64)
    c11_dual = np.array([1] * 16 + [0] * 4, dtype=np.float64)
    c_self = np.array([1] * 18 + [0] * 2, dtype=np.float64)
    vals = {
        "base": np.zeros(n),
        "C_shuf": np.zeros(n),
        "C00": c00,
        "C10": c10,
        "C01": c01,
        "C11_clamp_both": c11,
        "C10_dual": c10_dual,
        "C01_dual": c01_dual,
        "C11_clamp_both_dual": c11_dual,
        "C01_ans_only": c01_ans,
        "C11_self_swap": c_self,
    }
    blk = exp5._compute_dual_pos_stats_block(
        vals,
        clusters=[f"obj_{i}" for i in range(n)],
        strata=["capital"] * 10 + ["country"] * 10,
        is_binary=True,
        n_boot=200,
        seed_prefix="unit_dual",
    )
    assert blk["status"] == "ok"
    # Total ceiling gap = 0.90 - 0.10 = 0.80
    cgc = blk["ceiling_gap_closure"]
    assert math.isclose(cgc["total_ceiling_gap_C11_self_swap_minus_C00"], 0.80, abs_tol=1e-9)
    assert math.isclose(cgc["C01_dual_gap_closure_share"], 0.60 / 0.80, abs_tol=1e-9)
    assert math.isclose(cgc["C11_clamp_both_dual_gap_closure_share"], 0.70 / 0.80, abs_tol=1e-9)
    assert math.isclose(cgc["remaining_non_moe_dual_gap_share"], 0.10 / 0.80, abs_tol=1e-9)
    assert math.isclose(cgc["C01_ans_only_gap_closure_share"], 0.20 / 0.80, abs_tol=1e-9)

    # Paired comparisons have exact diffs + McNemar p-values
    pc = blk["paired_comparisons"]
    assert math.isclose(pc["C01_dual_minus_C01"]["diff"], 0.30, abs_tol=1e-9)
    assert pc["C01_dual_minus_C01"]["mcnemar_p"] < 0.05
    assert math.isclose(pc["C11_clamp_both_dual_minus_C11_clamp_both"]["diff"], 0.30, abs_tol=1e-9)
    assert math.isclose(pc["C11_self_swap_minus_C11_clamp_both_dual"]["diff"], 0.10, abs_tol=1e-9)


def test_multitoken_teacher_forced_uses_prompt_t_ans_not_seq_end(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _make_moe_model(seed_tag="test_tf_pos")
    adapter = inspect_model(model, warn_on_post_norm=False)
    tok = build_synthetic_tokenizer(add_bos=False, vocab_size=256)
    facts = make_synthetic_popqa_fixture(n_per_relation=8)
    # Multi-word obj ("Alpha Val0") produces >= 2 tokens in SyntheticSpaceTokenizer
    pair = (facts[0], facts[1])
    prompt_h, _ = pair[0].get_prompt_and_span("T0")
    p_len = len(tok(prompt_h, add_special_tokens=True)["input_ids"])
    gold_ids = exp5._resolve_target_gold_ids(tok, prompt_h, pair[1].obj)
    assert len(gold_ids) >= 2, f"Expected multi-token target obj, got {gold_ids}"

    pr_t, sp_t = pair[1].get_prompt_and_span("T0")
    t_subj = locate_subject_last_token(tok, pr_t, pair[1].subj, char_span=sp_t)
    t_ids = list(tok(pr_t, add_special_tokens=True)["input_ids"])
    t_ref = exp5.capture_moe_targets_for_prompts(
        adapter, [t_ids], [t_subj], [2, 3], batch_size=1, device=torch.device("cpu"), capture_ans=True
    )[0]

    recorded_ans_positions: list[list[int]] = []
    orig_init = exp5.CausalMoEClampHook.__init__

    def _spy_init(self: Any, *a: Any, **kw: Any) -> None:
        ap = kw.get("ans_positions")
        if ap is not None:
            recorded_ans_positions.append(ap.detach().cpu().tolist() if isinstance(ap, torch.Tensor) else list(ap))
        orig_init(self, *a, **kw)

    monkeypatch.setattr(exp5.CausalMoEClampHook, "__init__", _spy_init)
    res = exp5.evaluate_exp5_arm(
        adapter,
        tok,
        [pair],
        [0],
        arm_name="C01_dual",
        l_B=1,
        moe_post_layers=[2, 3],
        z_swap_all=torch.zeros((1, adapter.d_model), dtype=torch.float32),
        moe_clamp_mode="oracle_shared_expert_acts_only",
        target_refs_by_id={pair[1].fact_id: t_ref},
        max_new_tokens=4,
        batch_size=1,
        device=torch.device("cpu"),
        use_kv_cache=False,
        clamp_positions="subj_and_ans",
    )
    assert len(recorded_ans_positions) == 2, "Expected 1 greedy hook + 1 multi-token TF hook"
    assert recorded_ans_positions[0] == [p_len - 1]
    assert recorded_ans_positions[1] == [p_len - 1], "TF hook must clamp prompt t_ans=p_len-1, NOT seq_len-1!"
    assert math.isfinite(float(res["logp_obj_mean"][0]))


# ---------------------------------------------------------------------------
# 7. MistralForCausalLM & Qwen2ForCausalLM Donor Compatibility
# ---------------------------------------------------------------------------


class _MockMistralTokenizer:
    """SentencePiece-style mock tokenizer matching `mistralai/Mistral-7B-v0.1` quirks.

    Key Mistral traits exercised:
      - Prepends BOS `<s>` (id=1) when `add_special_tokens=True`
      - `pad_token=None`, `pad_token_id=None`, `eos_token="</s>"`, `eos_token_id=2`
      - Fast offset mapping includes leading space on word tokens (like `▁France` -> `(c_space, c_end)`)
    """

    def __init__(self, vocab_size: int = 512) -> None:
        self.vocab_size = vocab_size
        self.bos_token = "<s>"
        self.bos_token_id = 1
        self.eos_token = "</s>"
        self.eos_token_id = 2
        self.pad_token = None
        self.pad_token_id = None
        self._tok2id: dict[str, int] = {"<unk>": 0, "<s>": 1, "</s>": 2}
        self._id2tok: dict[int, str] = {0: "<unk>", 1: "<s>", 2: "</s>"}

    def _get_id(self, piece: str) -> int:
        if piece not in self._tok2id:
            tid = 3 + (sum(ord(c) * (i + 7) for i, c in enumerate(piece)) % (self.vocab_size - 3))
            while tid in self._id2tok and self._id2tok[tid] != piece:
                tid = 3 + ((tid - 2) % (self.vocab_size - 3))
            self._tok2id[piece] = tid
            self._id2tok[tid] = piece
        return self._tok2id[piece]

    def __call__(
        self,
        text: str,
        *,
        add_special_tokens: bool = True,
        return_offsets_mapping: bool = False,
    ) -> dict[str, Any]:
        ids: list[int] = []
        offsets: list[tuple[int, int]] = []
        if add_special_tokens:
            ids.append(self.bos_token_id)
            offsets.append((0, 0))
        # Match optional leading space + non-space token (mirrors SentencePiece `▁word` spans)
        for m in re.finditer(r" ?\S+", text):
            piece = m.group(0)
            ids.append(self._get_id(piece))
            offsets.append((m.start(), m.end()))
        out: dict[str, Any] = {"input_ids": ids}
        if return_offsets_mapping:
            out["offset_mapping"] = offsets
        return out

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return list(self(text, add_special_tokens=add_special_tokens)["input_ids"])

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        parts = []
        for tid in token_ids:
            if skip_special_tokens and tid in (self.bos_token_id, self.eos_token_id, self.pad_token_id):
                continue
            parts.append(self._id2tok.get(int(tid), ""))
        return "".join(parts)


class MistralRMSNorm(SyntheticRMSNorm):
    pass


class MistralMLP(SyntheticSwiGLUMLP):
    pass


class MistralDecoderLayer(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, num_heads: int = 4) -> None:
        super().__init__()
        self.input_layernorm = MistralRMSNorm(hidden_size)
        self.self_attn = SyntheticCausalSelfAttention(hidden_size, num_heads=num_heads)
        self.post_attention_layernorm = MistralRMSNorm(hidden_size)
        self.mlp = MistralMLP(hidden_size, intermediate_size)

    def forward(self, hidden_states: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        hidden_states = hidden_states + self.self_attn(self.input_layernorm(hidden_states))
        hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))
        return hidden_states


class MistralForCausalLM(nn.Module):
    """Minimal HF-exact `MistralForCausalLM` structure (`d_A=64`, `sliding_window=4096`)."""

    def __init__(self, vocab_size: int = 512, hidden_size: int = 64, intermediate_size: int = 128, num_layers: int = 4) -> None:
        super().__init__()
        torch.manual_seed(777)
        self.config = SimpleNamespace(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_hidden_layers=num_layers,
            num_attention_heads=4,
            sliding_window=4096,
            model_type="mistral",
        )
        bb = nn.Module()
        bb.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        bb.layers = nn.ModuleList([MistralDecoderLayer(hidden_size, intermediate_size) for _ in range(num_layers)])
        bb.norm = MistralRMSNorm(hidden_size)
        self.model = bb
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        self.eval()

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False, **kwargs: Any) -> SimpleNamespace:
        x = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            x = layer(x)
        return SimpleNamespace(logits=self.lm_head(self.model.norm(x)), past_key_values=None)


def test_mistral_and_qwen25_donor_adapter_tokenizer_and_rectangular_procrustes() -> None:
    # 1. Verify Mistral SentencePiece pad_token fallback & cross-tokenizer filtering
    tok_mistral = _MockMistralTokenizer(vocab_size=512)
    assert tok_mistral.pad_token is None and tok_mistral.pad_token_id is None
    exp5._ensure_tokenizer_pad_token(tok_mistral)
    assert tok_mistral.pad_token == "</s>"
    assert tok_mistral.pad_token_id == 2

    tok_qwen_or_olmoe = build_synthetic_tokenizer(add_bos=False, vocab_size=512)
    raw_facts = make_synthetic_popqa_fixture(n_per_relation=8)
    facts, drop_rep = filter_facts_for_tokenizers(
        raw_facts,
        {"donor": tok_mistral, "recipient": tok_qwen_or_olmoe},
        templates=("T0", "T1"),
        drop_surface_leakage=True,
        check_answer_prefix_invariance=True,
    )
    assert len(facts) >= 40, f"Too many facts dropped for Mistral+BOS-less pair: {drop_rep}"

    # 2. Inspect MistralForCausalLM (d_A=64) -> MoE Recipient (d_B=32, i.e. d_A > d_B like 4096->2048 & 3584->2048!)
    donor_mistral = MistralForCausalLM(vocab_size=512, hidden_size=64, intermediate_size=128, num_layers=4)
    donor_adapter = inspect_model(donor_mistral, warn_on_post_norm=False)
    assert donor_adapter.arch == "MistralForCausalLM"
    assert donor_adapter.d_model == 64
    assert donor_adapter.is_moe is False
    assert donor_adapter.has_post_ffn_norm is False
    sanity = run_startup_sanity(donor_mistral, tok_mistral, device="cpu")
    assert sanity["passed"] is True
    assert sanity["bos_info"]["prepends_bos_with_special_tokens"] is True

    recip_moe = _make_moe_model(hidden_size=32, num_layers=4, num_experts=4, top_k=2, seed_tag="recip_d32")
    # Expand vocab of recip_moe to match 512 tokenizer ids
    recip_moe = SyntheticCausalLM(
        vocab_size=512,
        hidden_size=32,
        intermediate_size=64,
        num_layers=4,
        is_moe=True,
        num_experts=4,
        top_k=2,
        expert_intermediate_size=16,
        seed_tag="recip_d32_v512",
    )
    recip_adapter = inspect_model(recip_moe, warn_on_post_norm=False)

    fit_facts = [f for f in facts if f.split == "POOL_FIT"][:24]
    test_facts = [f for f in facts if f.split == "POOL_TEST"][:16]

    d_fit = exp5.extract_layer_states_and_active_energy(
        donor_adapter, tok_mistral, fit_facts, layer_idx=1, batch_size=8, device=torch.device("cpu")
    )
    d_test = exp5.extract_layer_states_and_active_energy(
        donor_adapter,
        tok_mistral,
        test_facts,
        layer_idx=1,
        batch_size=8,
        device=torch.device("cpu"),
        accumulate_active_energy=True,
    )
    r_fit = exp5.extract_layer_states_and_active_energy(
        recip_adapter, tok_qwen_or_olmoe, fit_facts, layer_idx=1, batch_size=8, device=torch.device("cpu")
    )
    r_test = exp5.extract_layer_states_and_active_energy(
        recip_adapter,
        tok_qwen_or_olmoe,
        test_facts,
        layer_idx=1,
        batch_size=8,
        device=torch.device("cpu"),
        accumulate_active_energy=True,
    )
    assert d_fit["h_out"].shape == (len(fit_facts), 64)
    assert r_fit["h_out"].shape == (len(fit_facts), 32)
    assert d_test["resid_decomp_max_rel_err"] < 1e-4

    # Rectangular Procrustes (d_A=64 -> d_B=32, mirrors Mistral 4096->2048 & Qwen2.5 3584->2048!)
    map_out = fit_procrustes(d_fit["h_out"], r_fit["h_out"], device="cpu")
    map_mid = fit_procrustes(d_fit["h_mid"], r_fit["h_mid"], device="cpu")
    map_delta = fit_procrustes(d_fit["d_mlp"], r_fit["d_mlp"], device="cpu")
    map_joint = exp5._fit_joint_procrustes_fp64(
        d_fit["h_mid"], r_fit["h_mid"], d_fit["d_mlp"], r_fit["d_mlp"], device="cpu"
    )
    map_shuf = fit_shuffled_procrustes(d_fit["h_out"], r_fit["h_out"], seed="mistral_test", device="cpu")
    assert tuple(map_out.R.shape) == (32, 64)
    assert tuple(map_joint.R.shape) == (32, 64)

    geom = exp5.compute_moe_frame_geometry(
        h_mid_A_fit=d_fit["h_mid"],
        d_mlp_A_fit=d_fit["d_mlp"],
        h_out_A_fit=d_fit["h_out"],
        h_mid_B_fit=r_fit["h_mid"],
        d_mlp_B_fit=r_fit["d_mlp"],
        h_out_B_fit=r_fit["h_out"],
        h_mid_A_test=d_test["h_mid"],
        d_mlp_A_test=d_test["d_mlp"],
        h_out_A_test=d_test["h_out"],
        h_mid_B_test=r_test["h_mid"],
        d_mlp_B_test=r_test["d_mlp"],
        h_out_B_test=r_test["h_out"],
        map_mid=map_mid,
        map_delta=map_delta,
        map_out=map_out,
        map_joint=map_joint,
        map_shuf=map_shuf,
        device="cpu",
    )
    assert geom["d_A"] == 64 and geom["d_B"] == 32

    w_down_A = donor_adapter.get_layer(1).dense_mlp.down_proj.weight.detach().float().cpu()  # [64, 128]
    w_down_B = exp5._extract_moe_wdown_flat_fp32(recip_adapter.get_layer(1))  # [32, 64]
    e15 = exp5.run_v4_e15_moe_dictionary(
        w_down_A,
        w_down_B,
        d_test["active_energy"],
        r_test["active_energy"],
        map_out,
        map_label="R_out",
        l_A=1,
        l_B=1,
        z_a_fit=d_fit["h_out"],
        z_b_fit=r_fit["h_out"],
        top_n=32,
        n_q_draws=2,
        n_boot=100,
    )
    assert math.isfinite(e15["col_demeaned"]["R_Wdown_A"]["hungarian_mean_cos_topN"])
