"""Comprehensive pure-CPU unit & Gate-1 P0 regression test suite for V7 Kill-Test A-Controlled
(`studies/clean_neuron_evolution/v7_findings/v7_exp_a_controlled_train.py`).

Runs strictly on CPU with fast tiny `Olmo3ForCausalLM` models, ZERO network downloads,
and ZERO `scipy` dependency.

Dedicated regression coverage for EVERY Gate-1 Codex & Neon P0/P1 fix:
  1. Startup signatures (`gate0_parity_check(..., layers=...)`, `generate_bf16_rollouts_greedy`
     with stop strings & EOS, zero-dropout assertion, free-disk guard).
  2. Codex's exact 2-token EOS counterexample (`P(EOS)=0.5`, else length-2) verifying our
     constant-denominator `score_noise_nll` gives `< 1e-12` expected gradient (vs biased
     `-0.029910714` under random-length division).
  3. Codex's exact `0.4 vs 0.0` combined-vs-microbatch regression test + exact full-batch vs
     multi-microbatch (`grad_accum=2`) gradient equivalence for `nll`, `weighted_nll`,
     `grpo_clip`, and `score_noise_nll` + true CPU `fp32` grad accumulation.
  4. Prompt-level `PromptUnit` matching (`off_policy_pos` vs `on_policy_pos_reweighted` exact
     same ordered prompt list, intact `n_correct` & GRPO groups, non-destructive length matching,
     and seamless continuation past `fixed_budget`).
  5. Codex's `\\sqrt{2}` & `2^3` verifier rejections + `"Answer: 42 apples"` trailing units +
     Base `\\nQuestion:` multi-question truncation + `MetaMathQA` pre-dedup cap (`GSM_AnsAug`
     prefix) + loud `ValueError` on undersized pool.
  6. Zero-advantage GRPO step skip (zero `step_count` bump, zero WD, zero `m`/`v` mutation) +
     missing `old_log_probs` loud `ValueError` + active PPO clipping (`surr2 < surr1`) for BOTH
     `adv > 0` and `adv < 0` + live RFT advancing past zero-correct refresh chunks + exact
     `fixed_budget` token stopping.
  7. Calibrated SGD LR (`calibrate_sgd_lr_for_target_step_norm`) reaching target radius cleanly +
     1D RMSNorm WD exclusion + exact `tau*`-interpolated H4 attribution
     (`DeltaW_interp == DeltaW_grad_interp + DeltaW_wd_interp` & `delta_total_frob == target_radius`).
  8. `domain_selectivity` non-None & finite (`math_over_wiki_kappa_ratio`, `math_over_wiki_R_off_ratio`) +
     precomputed Base `h0` secant KL bit-equivalence + batched `compute_old_logprobs_batched` parity +
     `--include-v6-bridge` diagnostic.
  9. Verdict classifier strictness: NO unmatched `fixed_budget` fallback, missing comparator arms ->
     `UNRESOLVED` with `missing_arms`, `CONFIRM_DEFAULT_ARMS` includes `opt_sgd_mom00` & `live_rft`,
     and zero WikiText `r_SB` veto.
  10. Stale-cache fingerprint rejection (`base_diagonal_fisher_cache`, `static_rollout_buffer_cache`,
      arm shards) + mid-arm checkpoint discovery & `--resume-state` step resume!
"""

from __future__ import annotations

import itertools
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import sys

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Olmo3Config, Olmo3ForCausalLM

from studies.clean_neuron_evolution.lib.mlp_adapter import MLPAdapter
from studies.clean_neuron_evolution.v7_findings import v7_exp_a_controlled_train as ct
from studies.clean_neuron_evolution.v7_findings import v7_exp_a_crossfam_fisher as cf


# ---------------------------------------------------------------------------
# Helpers: Tiny CPU Olmo3 Model & Mock Tokenizer (Zero Downloads)
# ---------------------------------------------------------------------------

def _make_tiny_olmo3(seed: int = 17, n_layers: int = 4) -> Tuple[Olmo3ForCausalLM, MLPAdapter]:
    torch.manual_seed(seed)
    cfg = Olmo3Config(
        vocab_size=64,
        hidden_size=24,
        intermediate_size=36,
        num_hidden_layers=n_layers,
        num_attention_heads=4,
        num_key_value_heads=4,
        layer_types=["full_attention"] * n_layers,
        eos_token_id=2,
        pad_token_id=0,
        attn_implementation="eager",
    )
    model = Olmo3ForCausalLM(cfg).to(torch.float32)
    model.config.use_cache = False
    model.eval()
    return model, MLPAdapter.from_model(model)


class _DummyTokenizer:
    padding_side = "right"
    pad_token_id = 0
    eos_token_id = 2

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        return [3 + (ord(c) % 55) for c in text[:32]] or [3]

    def decode(self, ids: List[int], skip_special_tokens: bool = False) -> str:
        return " ".join(str(int(i)) for i in ids if not (skip_special_tokens and int(i) in (0, 2)))


def _make_random_batches(n_batches: int = 3, bsz: int = 4, seed: int = 23) -> List[List[ct.RolloutSample]]:
    rng = np.random.default_rng(seed)
    batches: List[List[ct.RolloutSample]] = []
    for b in range(n_batches):
        batch: List[ct.RolloutSample] = []
        for i in range(bsz):
            batch.append(
                ct.RolloutSample(
                    problem_id=f"p_{b}_{i}",
                    prompt_ids=tuple(rng.integers(3, 60, size=5).tolist()),
                    response_ids=tuple(rng.integers(3, 60, size=6).tolist()),
                    reward=1.0,
                    weight=1.0,
                    advantage=1.0,
                )
            )
        batches.append(batch)
    return batches


# ---------------------------------------------------------------------------
# 1. Startup Signatures, CLI, Zero Scipy, Confirm Defaults & Disk Guard
# ---------------------------------------------------------------------------

def test_zero_scipy_cli_arm_registry_and_startup_signatures(tmp_path: Path):
    src = Path(ct.__file__).read_text(encoding="utf-8")
    assert "import scipy" not in src and "from scipy" not in src
    # Verify broken legacy startup calls are completely gone!
    assert "layer=anchor.probe_layers" not in src
    assert "cf.generate_anchor_rollouts_bf16" not in src

    required_arms = {
        "score_noise_null",
        "off_policy_pos",
        "on_policy_pos_reweighted",
        "samebuf_grpo",
        "live_grpo",
        "live_rft",
        "opt_adamw_wd01",
        "opt_adamw_wd00",
        "opt_sgd_mom09",
        "opt_sgd_mom00",
    }
    assert required_arms.issubset(set(ct.ARM_SPECS.keys()))
    assert ct.ARM_SPECS["score_noise_null"].objective == "score_noise_nll"
    # Confirm defaults MUST include plain SGD (`opt_sgd_mom00`) and `live_rft`!
    assert "opt_sgd_mom00" in ct.CONFIRM_DEFAULT_ARMS
    assert "live_rft" in ct.CONFIRM_DEFAULT_ARMS

    args = ct.parse_args([
        "--mode", "confirm",
        "--arms", "score_noise_null,off_policy_pos,samebuf_grpo",
        "--out-dir", str(tmp_path),
        "--max-prompt-pool", "16384",
        "--token-budget", "131072",
        "--include-v6-bridge",
        "--resume-state",
        "--smoke",
        "--force",
    ])
    assert args.include_v6_bridge is True
    assert args.resume_state is True
    assert ct._resolve_arm_list(args.arms, mode="confirm") == [
        "score_noise_null",
        "off_policy_pos",
        "samebuf_grpo",
    ]

    # Startup gate0_parity_check uses `layers=` and `generate_bf16_rollouts_greedy` runs cleanly!
    model, adapter = _make_tiny_olmo3(seed=13, n_layers=4)
    ct.assert_zero_active_dropout(model)
    adapter.gate0_parity_check(torch.randint(3, 60, (1, 12)), layers=(0, 2))
    gens = ct.generate_bf16_rollouts_greedy(
        model=model,
        tokenizer=_DummyTokenizer(),
        prompt_ids_list=[[4, 5, 6, 7], [8, 9, 10]],
        eos_token_ids=(2,),
        pad_token_id=0,
        device=torch.device("cpu"),
        max_new_tokens=6,
        min_new_tokens=2,
        batch_size=2,
        stop_strings=(),
        use_sdpa=False,
    )
    assert len(gens) == 2
    assert all(len(g) >= 1 for g in gens)

    # Free-disk check passes on small threshold and fails loudly on impossible threshold
    di = ct.check_free_disk_space(tmp_path, min_free_gb=0.001)
    assert di["free_gib"] > 0.0
    with pytest.raises(RuntimeError, match="Insufficient free disk space"):
        ct.check_free_disk_space(tmp_path, min_free_gb=1e9)


# ---------------------------------------------------------------------------
# 2. Codex P0 #3: Exact 2-Token EOS Counterexample for `score_noise_null`
# ---------------------------------------------------------------------------

def test_score_noise_null_codex_2token_eos_counterexample_zero_bias():
    """Codex P0 #3 exact 2-token EOS counterexample (`P(EOS)=0.5`, else length-2):
      - Old random-token-count denominator yields biased expected grad `≈ -0.029910714` at B=4!
      - Our constant-denominator `score_noise_nll` yields EXACT `0.000000` (`< 1e-12`) for B=1 AND B=4!
    """
    # Step 1 distribution: EOS (id=0) prob 1/2, non-EOS (id=1) prob 1/2 -> logits [0.0, 0.0]
    # Step 2 (if non-EOS at step 1): EOS prob 1/2, non-EOS prob 1/2 -> exact length-2 sequence
    # Outcomes: y=(EOS,) len=1 prob=0.5; y=(1, EOS) len=2 prob=0.25; y=(1, 1) len=2 prob=0.25
    # With shared single parameter theta controlling log-odds of EOS: p_eos = sigmoid(theta)
    theta_val = 0.0  # sigmoid(0) = 0.5
    outcomes = [
        ([0], 0.5),      # len 1
        ([1, 0], 0.25),  # len 2
        ([1, 1], 0.25),  # len 2
    ]

    def _seq_nll(theta_p: torch.Tensor, seq: List[int]) -> torch.Tensor:
        lp_eos = F.logsigmoid(theta_p)
        lp_non = F.logsigmoid(-theta_p)
        return sum((-lp_eos if tok == 0 else -lp_non) for tok in seq)

    # 1. Verify Codex's exact B=4 biased result under random realized token count denominator!
    biased_exp_grad = 0.0
    const_exp_grad = 0.0
    const_scale = ct.DEFAULT_SCORE_NOISE_TOKEN_SCALE
    for combo in itertools.product(outcomes, repeat=4):
        prob_batch = 1.0
        total_len = 0
        for seq, p_s in combo:
            prob_batch *= p_s
            total_len += len(seq)

        # Old biased random-token-count loss
        th1 = torch.tensor(theta_val, dtype=torch.float64, requires_grad=True)
        loss_old = sum(_seq_nll(th1, seq) for seq, _ in combo) / float(total_len)
        loss_old.backward()
        biased_exp_grad += prob_batch * float(th1.grad.item())

        # Fixed constant-denominator `score_noise_nll` loss (`N_seq * CONST_TOKEN_SCALE`)
        th2 = torch.tensor(theta_val, dtype=torch.float64, requires_grad=True)
        loss_fixed = sum(_seq_nll(th2, seq) for seq, _ in combo) / (4.0 * const_scale)
        loss_fixed.backward()
        const_exp_grad += prob_batch * float(th2.grad.item())

    # Codex exact analytical bias magnitude for B=4 is 0.029910714... (sign depends on +theta vs -theta)
    assert abs(abs(biased_exp_grad) - 0.029910714285714285) < 1e-10
    # Fixed constant-denominator expected gradient is IDENTICALLY ZERO!
    assert abs(const_exp_grad) < 1e-12

    # 2. Verify `compute_batch_loss_fp32(..., objective="score_noise_nll")` on a tiny Olmo3 model
    # has exact zero expectation across ALL variable-length EOS sequences of length <= 2!
    torch.manual_seed(7)
    cfg = Olmo3Config(
        vocab_size=4,
        hidden_size=8,
        intermediate_size=12,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        layer_types=["full_attention"],
        eos_token_id=2,
        pad_token_id=0,
        attn_implementation="eager",
    )
    tiny = Olmo3ForCausalLM(cfg).to(torch.float64)
    tiny.eval()
    prompt = (1, 3)
    eos_id = 2

    # Enumerate exact ancestral tree up to max_new_tokens=2 under tiny's exact probabilities
    with torch.no_grad():
        logits1 = tiny(input_ids=torch.tensor([list(prompt)], dtype=torch.long)).logits[0, -1, :]
        p1 = F.softmax(logits1, dim=-1)
    tree: List[Tuple[Tuple[int, ...], float]] = []
    for y1 in range(4):
        py1 = float(p1[y1].item())
        if y1 == eos_id:
            tree.append(((y1,), py1))
        else:
            with torch.no_grad():
                logits2 = tiny(input_ids=torch.tensor([list(prompt) + [y1]], dtype=torch.long)).logits[0, -1, :]
                p2 = F.softmax(logits2, dim=-1)
            for y2 in range(4):
                tree.append(((y1, y2), py1 * float(p2[y2].item())))

    assert abs(sum(p for _, p in tree) - 1.0) < 1e-12

    # Verify our actual `score_noise_nll` denominator in `compute_batch_loss_fp32` gives zero expected gradient!
    # Cast tiny to float32 for compute_batch_loss_fp32 and compute probabilities in float32 consistently
    tiny32 = tiny.to(torch.float32)
    with torch.no_grad():
        p1_32 = F.softmax(tiny32(input_ids=torch.tensor([list(prompt)])).logits[0, -1, :].to(torch.float64), dim=-1)
    tree32: List[Tuple[Tuple[int, ...], float]] = []
    for y1 in range(4):
        py1 = float(p1_32[y1].item())
        if y1 == eos_id:
            tree32.append(((y1,), py1))
        else:
            with torch.no_grad():
                p2_32 = F.softmax(tiny32(input_ids=torch.tensor([list(prompt) + [y1]])).logits[0, -1, :].to(torch.float64), dim=-1)
            for y2 in range(4):
                tree32.append(((y1, y2), py1 * float(p2_32[y2].item())))

    exp_grad = {n: torch.zeros_like(p, dtype=torch.float64) for n, p in tiny32.named_parameters()}
    for seq, prob in tree32:
        for p in tiny32.parameters():
            p.grad = None
        samp = ct.RolloutSample(problem_id="t", prompt_ids=prompt, response_ids=seq)
        denom = ct.compute_step_loss_denominator([samp], "score_noise_nll", score_noise_token_scale=10.0)
        assert denom == pytest.approx(10.0)  # Constant regardless of len=1 vs len=2!
        loss, _ = ct.compute_batch_loss_fp32(
            tiny32, [samp], "score_noise_nll", pad_token_id=0, device=torch.device("cpu"),
            denom_override=denom, score_noise_token_scale=10.0,
        )
        loss.backward()
        for n, p in tiny32.named_parameters():
            if p.grad is not None:
                exp_grad[n] += prob * p.grad.detach().to(torch.float64)

    max_exp_g = max(float(g.abs().max().item()) for g in exp_grad.values())
    assert max_exp_g < 1e-6  # Exact up to fp32 forward precision!


# ---------------------------------------------------------------------------
# 3. Codex P0 #4 & Neon P0 #6: `0.4 vs 0.0` Combined-vs-Microbatch Norm & FP32 Accum
# ---------------------------------------------------------------------------

def test_combined_step_denominator_codex_0p4_vs_0p0_and_microbatch_equivalence():
    """Codex P0 #4 exact `0.4 vs 0.0` combined-vs-microbatch regression test AND exact
    multi-microbatch (`grad_accum=2`) vs full-batch parity for `weighted_nll`, `grpo_clip`, `nll`, `score_noise_nll`!
    """
    # Part A: Codex's exact scalar counterexample:
    # Microbatch 0 has 1 token with per-token grad +1.0 (length 1); microbatch 1 has 4 tokens with per-token grad -0.25?
    # Or MB0: 4 tokens of grad +1.0 (mean=+1.0), MB1: 1 token of grad -1.0?Wait: (4*1 + 1*(-1))/5 = 3/5;
    # Specifically: MB0 has 3 tokens grad +1, MB1 has 2 tokens grad -1? (3-2)/5 = 0.2;
    # MB0 has 4 tokens grad +1, MB1 has 1 token grad -2 -> mean of means = (1 + (-2))/2 = -0.5;
    # Exact 0.4 vs 0.0: MB0 has 3 tokens grad +1.0 (mean +1.0), MB1 has 1 token grad -1.0 (mean -1.0) ->
    #   avg of microbatch means = (1.0 + (-1.0))/2 = 0.0!
    #   Wait with lengths 7 and 3 (or 3.5 and 1.5 -> 7 and 3): (7*1 + 3*(-1))/10 = +0.4 vs avg_of_means = 0.0!
    w = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    # 7 tokens with grad +1.0 in MB0, 3 tokens with grad -1.0 in MB1
    mb0_loss_sum = 7.0 * (+1.0) * w
    mb1_loss_sum = 3.0 * (-1.0) * w
    # Naive average of microbatch means: ( (7*w)/7 + (-3*w)/3 ) / 2 = 0.0
    naive_loss = 0.5 * (mb0_loss_sum / 7.0 + mb1_loss_sum / 3.0)
    naive_grad = float(torch.autograd.grad(naive_loss, w, retain_graph=True)[0].item())
    assert naive_grad == pytest.approx(0.0, abs=1e-12)
    # Exact combined-step denominator (`step_denom = 7 + 3 = 10`): (7*w)/10 + (-3*w)/10 = 0.4
    combined_loss = (mb0_loss_sum / 10.0) + (mb1_loss_sum / 10.0)
    combined_grad = float(torch.autograd.grad(combined_loss, w)[0].item())
    assert combined_grad == pytest.approx(0.4, abs=1e-12)

    # Part B: Verify our actual `compute_step_loss_denominator` + `compute_batch_loss_fp32(denom_override=...)`
    # + `opt.accumulate_microbatch_grads_fp32()` matches single full-batch gradients to `< 1e-6`
    # even with heterogeneous lengths AND heterogeneous `1/n_correct` weights across micro-batches!
    model, adapter = _make_tiny_olmo3(seed=21, n_layers=2)
    dev = torch.device("cpu")
    # Heterogeneous lengths (2, 8, 3, 9) and heterogeneous weights (1.0, 1.0, 0.125, 0.125)
    raw_specs = [
        ("p0", (4, 5, 6), (10, 11), 1.0, 1.0),
        ("p1", (4, 5, 7), (12, 13, 14, 15, 16, 17, 18, 2), 1.0, -1.0),
        ("p2", (4, 6, 8), (20, 21, 2), 0.125, 0.5),
        ("p2", (4, 6, 8), (22, 23, 24, 25, 26, 27, 28, 29, 2), 0.125, -0.5),
    ]
    samples: List[ct.RolloutSample] = []
    for idx, (pid, p_ids, r_ids, w_i, adv_i) in enumerate(raw_specs):
        lp = ct.compute_sequence_log_probs_fp32(model, p_ids, r_ids, dev)
        samples.append(
            ct.RolloutSample(
                problem_id=pid,
                prompt_ids=p_ids,
                response_ids=r_ids,
                reward=1.0 if adv_i > 0 else 0.0,
                weight=w_i,
                advantage=adv_i,
                old_log_probs=tuple(float(v) - 0.05 for v in lp.tolist()),
                rollout_idx=idx,
            )
        )

    for obj in ("nll", "weighted_nll", "grpo_clip", "score_noise_nll"):
        # Full-batch reference
        for p in model.parameters():
            p.requires_grad_(True)
            p.grad = None
        denom = ct.compute_step_loss_denominator(samples, obj, score_noise_token_scale=16.0)
        loss_full, _ = ct.compute_batch_loss_fp32(
            model, samples, obj, pad_token_id=0, device=dev,
            denom_override=denom, score_noise_token_scale=16.0,
        )
        loss_full.backward()
        ref_grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}

        # 2 micro-batches accumulated in TRUE fp32 via `FP32MasterOptimizer.accumulate_microbatch_grads_fp32()`!
        opt = ct.FP32MasterOptimizer(model, adapter, optimizer_kind="adamw", offload_states_to_cpu=True)
        opt.zero_grad()
        for mb in (samples[0:2], samples[2:4]):
            loss_mb, _ = ct.compute_batch_loss_fp32(
                model, mb, obj, pad_token_id=0, device=dev,
                denom_override=denom, score_noise_token_scale=16.0,
            )
            loss_mb.backward()
            assert opt.accumulate_microbatch_grads_fp32() is True
            # GPU/model `.grad` MUST be freed immediately after each micro-batch!
            assert all(p.grad is None for p in model.parameters())

        for n, rg in ref_grads.items():
            diff = float(torch.linalg.norm((opt.accum_grad_fp32[n] - rg).to(torch.float64)).item())
            base = max(float(torch.linalg.norm(rg.to(torch.float64)).item()), 1e-12)
            assert diff / base < 1e-5, f"Mismatch on objective={obj}, param={n}: rel_err={diff / base}"


# ---------------------------------------------------------------------------
# 4. Codex P0 #4 & Neon P0 #4/#5: Prompt-Level Matching, Length Match & Continuation
# ---------------------------------------------------------------------------

def test_prompt_matched_static_streams_intact_groups_length_match_and_continuation():
    """Verify exact same ordered prompt list for off_policy vs on_policy, intact GRPO groups,
    zero mid-solution gold truncation, length-ratio filtering, AND continuation past fixed_budget!
    """
    problems: Dict[str, ct.MathProblem] = {}
    grouped_static: Dict[str, List[ct.RolloutSample]] = {}
    for i in range(6):
        pid = f"p{i}"
        # p5 has an intentionally huge gold answer -> filtered out by length ratio (NOT truncated!)
        sol_body = ("step " * 120) if i == 5 else "step 1 + 1 = 2"
        problems[pid] = ct.MathProblem(
            problem_id=pid,
            source="test",
            question=f"Q{i}?",
            gold_solution_clean=f"{sol_body}\nAnswer: {i + 1}",
            gold_answer=str(i + 1),
            normalized_question=f"q{i}?",
        )
        grp = []
        n_corr = 0 if i == 0 else (i % 3) + 1  # p0 has 0 correct; p1..p5 have 1..3 correct
        for g in range(4):
            grp.append(
                ct.RolloutSample(
                    problem_id=pid,
                    prompt_ids=(4, 5, 6),
                    response_ids=tuple([10 + g] * 10 + [2]),
                    reward=1.0 if g < n_corr else 0.0,
                    old_log_probs=tuple([-1.0] * 11),
                    rollout_idx=g,
                )
            )
        grouped_static[pid] = grp

    cont_probs = [
        ct.MathProblem(
            problem_id=f"cont_{j}",
            source="cont",
            question=f"Cont Q{j}?",
            gold_solution_clean=f"work\nAnswer: {j}",
            gold_answer=str(j),
            normalized_question=f"cont q{j}?",
        )
        for j in range(5)
    ]

    def _enc(txt: str) -> List[int]:
        return [3 + (ord(tok[0]) % 50) for tok in txt.split()]

    streams, full_order, meta = ct.build_prompt_matched_static_streams(
        problems_by_id=problems,
        grouped_static=grouped_static,
        encode_fn=_enc,
        eos_token_id=2,
        seed=101,
        max_seq_len=512,
        min_len_ratio=0.5,
        max_len_ratio=2.0,
        min_matched_prompts=2,
        continuation_problems=cont_probs,
    )
    # p5 dropped by length ratio (NOT truncated mid-solution!), p0 ineligible (0 correct)
    assert meta["n_dropped_length_ratio"] == 1
    assert meta["n_matched_eligible_prompts"] == 4
    assert meta["n_off_policy_continuation_gold"] == 5

    # Exact same ordered prompt list in matched prefix of off_policy_gold & on_policy_pos_reweighted!
    off_matched_pids = [s.problem_id for s in streams["off_policy_gold"][: meta["n_off_policy_matched_prefix"]]]
    on_unique_ordered_pids: List[str] = []
    for s in streams["on_policy_pos_reweighted"]:
        if not on_unique_ordered_pids or on_unique_ordered_pids[-1] != s.problem_id:
            on_unique_ordered_pids.append(s.problem_id)
    assert off_matched_pids == on_unique_ordered_pids
    assert set(off_matched_pids) == {"p1", "p2", "p3", "p4"}

    # Every prompt in on_policy_pos_reweighted has contiguous intact rollouts summing to EXACT 1.0!
    w_by_pid: Dict[str, float] = {}
    for s in streams["on_policy_pos_reweighted"]:
        w_by_pid[s.problem_id] = w_by_pid.get(s.problem_id, 0.0) + s.weight
    for pid in off_matched_pids:
        assert w_by_pid[pid] == pytest.approx(1.0, abs=1e-12)

    # Every 4-rollout GRPO group in samebuf_grpo is intact & contiguous with zero-sum advantages!
    grpo_s = streams["samebuf_grpo"]
    assert len(grpo_s) == 6 * 4
    for gi in range(0, len(grpo_s), 4):
        grp_slice = grpo_s[gi : gi + 4]
        assert len({s.problem_id for s in grp_slice}) == 1
        assert abs(sum(s.advantage for s in grp_slice)) < 1e-10

    # Off-policy continuation stream extends seamlessly beyond matched prefix!
    assert len(streams["off_policy_gold"]) == 4 + 5
    assert [s.problem_id for s in streams["off_policy_gold"][4:]] == [f"cont_{j}" for j in range(5)]


# ---------------------------------------------------------------------------
# 5. Codex P0 #6 & Neon P0 #7/#11: Verifier Rejections, Base Stop-Strings, MetaMathQA Dedup & Pool Cap
# ---------------------------------------------------------------------------

def test_numeric_verifier_rejections_base_truncation_metamath_dedup_and_pool_enforcement():
    # Codex's exact symbolic counterexamples MUST return None / False (NEVER 2 or 3!)
    assert ct.extract_numeric_answer("Answer: \\sqrt{2}") is None
    assert ct.extract_numeric_answer("Answer: 2^3") is None
    assert ct.extract_numeric_answer("\\boxed{\\sqrt{2}}") is None
    assert ct.extract_numeric_answer("\\boxed{2^3}") is None
    assert ct.extract_numeric_answer("Therefore \\sqrt{2}") is None
    assert ct.extract_numeric_answer("Answer: \\frac{x}{2}") is None
    assert not ct.verify_math_answer("Answer: \\sqrt{2}", "2")
    assert not ct.verify_math_answer("Answer: 2^3", "3")

    # Valid numeric edge cases INCLUDING trailing units & Base multi-question truncation!
    assert ct.verify_math_answer("Answer: 42 apples", "42")
    assert ct.verify_math_answer("We get 1,200.\nAnswer: $1,200.00 dollars", "1200")
    assert ct.verify_math_answer("Therefore \\boxed{\\frac{3}{4}}", "0.75")
    assert ct.verify_math_answer("Step 1...\n#### -42", "-42.0")
    # Base rollout answers first question correctly (42), then hallucinates a 2nd question (Answer: 99)!
    base_halluc = "6 * 7 = 42.\nAnswer: 42\n\nQuestion: What is 50 + 49?\nAnswer: 99"
    assert ct.extract_numeric_answer(base_halluc) == "42"
    assert ct.verify_math_answer(base_halluc, "42")
    assert not ct.verify_math_answer(base_halluc, "99")

    # MetaMathQA pre-dedup cap test: 200 GSM_AnsAug duplicates BEFORE 10 unique rewrites!
    existing_norm = {ct.normalize_prompt_text(f"GSM train Q{i}") for i in range(10)}
    eval_norm = {ct.normalize_prompt_text("GSM test leaked Q")}
    mm_rows = []
    # 200 GSM_AnsAug duplicates of existing GSM8K train questions
    for i in range(200):
        mm_rows.append({
            "type": "GSM_AnsAug",
            "query": f"GSM train Q{i % 10}",
            "response": "The answer is: 5",
            "original_question": f"GSM train Q{i % 10}",
        })
    # 1 leaked rewrite whose original_question is in eval_norm
    mm_rows.append({
        "type": "GSM_Rephrased",
        "query": "Rewritten leaked question",
        "response": "The answer is: 7",
        "original_question": "GSM test leaked Q",
    })
    # 1 symbolic non-numeric row -> rejected!
    mm_rows.append({
        "type": "MATH_AnsAug",
        "query": "Find sqrt(2)",
        "response": "The answer is: \\sqrt{2}",
        "original_question": "",
    })
    # 10 genuinely unique numeric GSM_Rephrased rows AFTER the 200 duplicates
    for j in range(10):
        mm_rows.append({
            "type": "GSM_Rephrased",
            "query": f"Unique MetaMath rewrite {j}?",
            "response": f"Work...\nThe answer is: {j + 10}",
            "original_question": f"GSM train Q{j}",
        })

    selected = ct.select_deduped_metamath_candidates(
        metamath_rows=mm_rows,
        existing_norm_queries=existing_norm,
        eval_norm_queries=eval_norm,
        target_unique_needed=10,
    )
    assert len(selected) == 10
    assert all("Unique MetaMath rewrite" in r["question"] for r in selected)

    # Loud ValueError when pool falls below `min_pool_size`!
    with pytest.raises(ValueError, match="Undersized disjoint math prompt pool"):
        ct.build_disjoint_math_prompt_pool_from_records(
            train_records=selected[:5],
            eval_questions=[],
            max_pool_size=100,
            min_pool_size=10,
            seed=101,
        )


# ---------------------------------------------------------------------------
# 6. Codex P0 #7 & P1, Neon P0 #6 & P1-1: Zero-Adv GRPO Skip, Missing old_lp, Active Clipping & Live RFT
# ---------------------------------------------------------------------------

def test_grpo_zero_adv_step_skip_missing_old_lp_and_active_clipping(tmp_path: Path):
    model, adapter = _make_tiny_olmo3(seed=33, n_layers=2)
    dev = torch.device("cpu")
    p_ids = (4, 5, 6, 7)
    r_ids = (12, 13, 2)
    lp = ct.compute_sequence_log_probs_fp32(model, p_ids, r_ids, dev)

    # 1. Missing `old_log_probs` on nonzero-advantage GRPO sample MUST raise ValueError loudly!
    bad_sample = ct.RolloutSample(
        problem_id="p_bad", prompt_ids=p_ids, response_ids=r_ids,
        reward=1.0, advantage=1.0, old_log_probs=None,
    )
    with pytest.raises(ValueError, match="missing valid old_log_probs"):
        ct.compute_batch_loss_fp32(model, [bad_sample], "grpo_clip", pad_token_id=0, device=dev)

    # 2. Active PPO clipping (`surr2 < surr1`) vs inactive clipping!
    # ratio = exp(tok_lp - old_lp). If old_lp = lp - 2.0 => ratio = exp(+2) > 1.2:
    #   - With adv = +1.0: surr1 = +7.39, surr2 = +1.2 => surr2 < surr1 => ACTIVE CLIPPING (clip_frac = 1.0)!
    #   - With adv = -1.0: surr1 = -7.39, surr2 = -1.2 => surr2 > surr1 => NOT CLIPPED (clip_frac = 0.0)!
    s_pos_clip = ct.RolloutSample("p1", p_ids, r_ids, reward=1.0, advantage=+1.0, old_log_probs=tuple(float(v) - 2.0 for v in lp.tolist()))
    s_neg_noclip = ct.RolloutSample("p2", p_ids, r_ids, reward=0.0, advantage=-1.0, old_log_probs=tuple(float(v) - 2.0 for v in lp.tolist()))
    s_neg_clip = ct.RolloutSample("p3", p_ids, r_ids, reward=0.0, advantage=-1.0, old_log_probs=tuple(float(v) + 2.0 for v in lp.tolist()))

    _, st_pc = ct.compute_batch_loss_fp32(model, [s_pos_clip], "grpo_clip", pad_token_id=0, device=dev)
    _, st_nn = ct.compute_batch_loss_fp32(model, [s_neg_noclip], "grpo_clip", pad_token_id=0, device=dev)
    _, st_nc = ct.compute_batch_loss_fp32(model, [s_neg_clip], "grpo_clip", pad_token_id=0, device=dev)
    assert st_pc["grpo_clip_frac"] == pytest.approx(1.0)
    assert st_nn["grpo_clip_frac"] == pytest.approx(0.0)  # Old buggy code returned 1.0 here!
    assert st_nc["grpo_clip_frac"] == pytest.approx(1.0)

    # 3. Entire zero-advantage GRPO step MUST skip optimizer completely (zero step_count, zero WD, zero m/v)!
    base_params = {n: p.detach().clone() for n, p in model.named_parameters()}
    zero_samples = [
        ct.RolloutSample("pz", p_ids, r_ids, reward=0.0, advantage=0.0, old_log_probs=tuple(float(v) for v in lp.tolist()), rollout_idx=g)
        for g in range(4)
    ]
    # Minimal corpora + fisher to run run_single_arm_controlled_train
    rng = np.random.default_rng(1)
    corpora, _ = cf.build_frozen_anchor_corpora(
        ["e0", "e1"], [[4, 5, 6, 7], [5, 6, 7, 8]], [[10, 11, 12, 13, 2], [13, 14, 15, 16, 2]],
        [[10, 11, 12, 2], [13, 14, 15, 2]], rng.integers(3, 60, size=1024).tolist(),
        max_seq_len=32, wikitext_problem_stride=32, wikitext_fisher_n_seqs=4,
        wikitext_fisher_prompt_len=4, wikitext_fisher_scored_len=8,
    )
    f_ex, _ = cf.compute_f_exact_tok_fp32(model, adapter, corpora["math_anchor_gen"], (0,), dev, target_tokens=8, seed=1)
    f_sm, _ = cf.compute_f_true_sampled_tok_fp32(model, adapter, corpora["math_anchor_gen"], (0,), dev, target_tokens=8, seed=2)
    fisher = {"math_anchor_gen": {"F_exact_tok": f_ex, "F_true_sampled_tok": f_sm}}

    res_z = ct.run_single_arm_controlled_train(
        arm_spec=ct.ARM_SPECS["samebuf_grpo"],
        train_model=model,
        train_adapter=adapter,
        eval_model_fp32=model,
        eval_adapter=adapter,
        base_params_cpu=base_params,
        arm_samples=zero_samples,
        corpora=corpora,
        fisher_by_corpus=fisher,
        probe_layers=(0,),
        arm_dir=tmp_path / "zero_adv_grpo",
        config_fingerprint="fp_zero_adv",
        lr=1e-2,
        target_radii=(0.5,),
        token_budget=12,
        pad_token_id=0,
        train_device=dev,
        eval_device=dev,
        micro_batch_size=2,
        grad_accum_steps=2,
        k_null=2,
        n_boot=50,
        eval_batch_size=2,
        seed=101,
    )
    assert res_z["n_steps_completed"] == 0
    assert res_z["n_zero_adv_skipped_steps"] == 1
    assert res_z["final_mlp_frob"] == 0.0  # ZERO weight decay / ZERO parameter movement!

    # 4. Live RFT advances past zero-correct refresh chunks instead of prematurely terminating!
    calls = {"n": 0}

    def _rft_refresh_with_empty_first_chunk(cur_m: nn.Module, r_idx: int) -> Tuple[List[ct.RolloutSample], bool]:
        calls["n"] += 1
        if r_idx == 0:
            return [], True  # Zero correct rollouts on chunk 0, more prompts remain!
        chunk_samples = [
            ct.RolloutSample(
                f"pg_{r_idx}_{j}", p_ids, r_ids, reward=1.0, weight=1.0, advantage=1.0,
                old_log_probs=tuple(float(v) for v in lp.tolist()),
            )
            for j in range(4)
        ]
        return chunk_samples, (r_idx < 3)

    res_rft = ct.run_single_arm_controlled_train(
        arm_spec=ct.ARM_SPECS["live_rft"],
        train_model=model,
        train_adapter=adapter,
        eval_model_fp32=model,
        eval_adapter=adapter,
        base_params_cpu=base_params,
        arm_samples=[],
        corpora=corpora,
        fisher_by_corpus=fisher,
        probe_layers=(0,),
        arm_dir=tmp_path / "live_rft_empty_chunk",
        config_fingerprint="fp_rft_empty",
        lr=5e-3,
        target_radii=(),
        token_budget=9,  # Exact prompt-unit boundary stopping (`9` tokens across 3 intact 3-token prompts!)
        pad_token_id=0,
        train_device=dev,
        eval_device=dev,
        micro_batch_size=2,
        grad_accum_steps=2,
        prompts_per_step=4,
        refresh_interval=1,
        max_live_refreshes=5,
        live_refresh_fn=_rft_refresh_with_empty_first_chunk,
        k_null=2,
        n_boot=50,
        eval_batch_size=2,
        seed=101,
    )
    assert calls["n"] >= 2  # Advanced past empty chunk 0!
    assert res_rft["n_steps_completed"] >= 1
    assert res_rft["tokens_consumed"] == 9  # Exact prompt-unit boundary (3 intact prompts x 3 tokens)!


# ---------------------------------------------------------------------------
# 7. FP32 Master Parity, 1D WD Exclusion, Multi-Microbatch Parity Gate & Calibrated SGD
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "opt_kind,wd,mom",
    [
        ("adamw", 0.1, 0.0),
        ("adamw", 0.0, 0.0),
        ("sgd", 0.0, 0.9),
        ("sgd", 0.0, 0.0),
    ],
)
def test_fp32_master_optimizer_exact_parity_vs_pytorch_with_1d_wd_exclusion(opt_kind: str, wd: float, mom: float):
    """Identical fp32 gradients -> < 1e-6 relative error vs torch.optim.AdamW (1D norms excluded from WD!) & SGD."""
    model, adapter = _make_tiny_olmo3(seed=11, n_layers=2)
    init_state = {n: p.detach().clone() for n, p in model.named_parameters()}
    lr = 2e-3 if opt_kind == "adamw" else 5e-2

    custom_opt = ct.FP32MasterOptimizer(
        model, adapter, optimizer_kind=opt_kind, beta1=0.9, beta2=0.95, eps=1e-8,
        weight_decay=wd, momentum=mom, exclude_1d_from_wd=True,
        offload_states_to_cpu=True, base_master_params=init_state,
    )
    names = list(custom_opt.param_refs.keys())
    ref_map = {n: nn.Parameter(init_state[n].clone()) for n in names}
    decay_ps = [ref_map[n] for n in names if ref_map[n].ndim >= 2]
    nodecay_ps = [ref_map[n] for n in names if ref_map[n].ndim < 2]
    assert len(nodecay_ps) > 0  # Ensure Olmo3 1D RMSNorm params are actually tested!
    pgs = [{"params": decay_ps, "weight_decay": wd}, {"params": nodecay_ps, "weight_decay": 0.0}]
    if opt_kind == "adamw":
        ref_opt: torch.optim.Optimizer = torch.optim.AdamW(pgs, lr=lr, betas=(0.9, 0.95), eps=1e-8)
    else:
        ref_opt = torch.optim.SGD(pgs, lr=lr, momentum=mom)

    for s in range(5):
        gen = torch.Generator(device="cpu").manual_seed(400 + s * 13)
        grads = {n: torch.randn(init_state[n].shape, generator=gen, dtype=torch.float32) * 0.02 for n in names}
        custom_opt.clip_and_step(lr=lr, max_grad_norm=0.0, explicit_grads=grads)
        ref_opt.zero_grad()
        for n in names:
            ref_map[n].grad = grads[n].clone()
        ref_opt.step()

    max_rel_err = 0.0
    for n in names:
        rp = ref_map[n]
        diff = custom_opt.master_params[n].to(torch.float64) - rp.detach().to(torch.float64)
        denom = max(float(torch.linalg.norm(rp.detach().to(torch.float64)).item()), 1e-12)
        max_rel_err = max(max_rel_err, float(torch.linalg.norm(diff).item()) / denom)
    assert max_rel_err < 1e-6


def test_end_to_end_3step_multi_microbatch_mixed_vs_fp32_parity_gate():
    """Verify REAL multi-microbatch (`grad_accum_steps=2`) parity gate checks BOTH per-step grads AND 3-step update."""
    model, adapter = _make_tiny_olmo3(seed=19, n_layers=4)
    before_weights = {n: p.detach().clone() for n, p in model.named_parameters()}
    batches = _make_random_batches(n_batches=3, bsz=4, seed=29)

    rep = ct.run_mixed_vs_fp32_parity_gate(
        model_fp32=model,
        adapter=adapter,
        pilot_batches=batches,
        pad_token_id=0,
        device=torch.device("cpu"),
        base_params_cpu=before_weights,
        lr=1e-3,
        weight_decay=0.1,
        n_steps=3,
        grad_accum_steps=2,
        opt_rel_tol=1e-6,
        step_grad_cos_min=0.99,
        step_grad_rel_norm_tol=0.05,
        update_cos_min=0.985,
        update_rel_norm_tol=0.05,
        offload_states_to_cpu=True,
        abort_on_fail=True,
    )
    assert rep["all_passed"] is True
    assert rep["grad_accum_steps"] == 2
    assert rep["end_to_end_mixed_vs_fp32"]["step_grads_passed"] is True
    assert rep["end_to_end_mixed_vs_fp32"]["min_step_grad_cos"] >= 0.99
    assert rep["end_to_end_mixed_vs_fp32"]["max_step_grad_rel_norm_err"] <= 0.05
    assert rep["end_to_end_mixed_vs_fp32"]["total_update_cos"] >= 0.985
    assert rep["end_to_end_mixed_vs_fp32"]["total_update_rel_norm_err"] <= 0.05

    for n, p in model.named_parameters():
        assert p.dtype == torch.float32
        assert torch.equal(p.detach(), before_weights[n])


def test_calibrated_sgd_reaches_target_radius_cleanly():
    """Verify deterministic SGD LR calibration matches AdamW step norm so plain SGD & mom=0.9 hit target radius!"""
    model, adapter = _make_tiny_olmo3(seed=41, n_layers=2)
    base_params = {n: p.detach().clone() for n, p in model.named_parameters()}
    batches = _make_random_batches(n_batches=8, bsz=4, seed=43)
    flat_samples = [s for b in batches for s in b]

    cal = ct.calibrate_sgd_lr_for_target_step_norm(
        model=model,
        adapter=adapter,
        base_params_cpu=base_params,
        probe_samples=flat_samples,
        pad_token_id=0,
        device=torch.device("cpu"),
        adam_lr=5e-3,
        micro_batch_size=2,
        grad_accum_steps=2,
        n_probe_steps=3,
    )
    assert cal["adam_mean_step_frob"] > 0.0
    assert cal["calibrated_sgd_mom00_lr"] > 0.0
    assert cal["calibrated_sgd_mom09_lr"] > 0.0

    # Target radius = 3.0x single AdamW step norm (analogous to 3.34 on 7B!) -> BOTH SGD arms reach it cleanly!
    target_r = 3.0 * cal["adam_mean_step_frob"]
    for mom, cal_lr in ((0.0, cal["calibrated_sgd_mom00_lr"]), (0.9, cal["calibrated_sgd_mom09_lr"])):
        opt = ct.FP32MasterOptimizer(
            model, adapter, optimizer_kind="sgd", momentum=mom, weight_decay=0.0,
            base_master_params=base_params, offload_states_to_cpu=True,
        )
        captured = {}
        for batch in batches:
            denom = ct.compute_step_loss_denominator(batch, "nll")
            opt.zero_grad()
            for mb in (batch[0:2], batch[2:4]):
                loss, _ = ct.compute_batch_loss_fp32(model, mb, "nll", pad_token_id=0, device=torch.device("cpu"), denom_override=denom)
                loss.backward()
                opt.accumulate_microbatch_grads_fp32()
            _, cap = opt.clip_and_step(
                lr=cal_lr, max_grad_norm=ct.DEFAULT_SGD_GRAD_CLIP_NORM, capture_radius_targets=[target_r]
            )
            captured.update(cap)
            if target_r in captured:
                break
        assert target_r in captured, f"Calibrated SGD(mom={mom}, lr={cal_lr}) failed to reach target_r={target_r}!"
        assert captured[target_r][1]["rel_err"] < 1e-4


# ---------------------------------------------------------------------------
# 8. Exact tau*-Interpolated H4 Attribution, BF16 Shadow, Batched Logprobs, Cached h0 & domain_selectivity
# ---------------------------------------------------------------------------

def test_matched_radius_tau_interpolated_h4_zero_state_mutation_and_bf16_shadow():
    """Verify exact tau*-interpolated H4 identity `DeltaW_interp == DeltaW_grad + DeltaW_wd`
    AND zero continuation-state mutation AND BF16 shadow staircase/underflow handling!
    """
    model_a, adapter_a = _make_tiny_olmo3(seed=31, n_layers=2)
    init_state = {n: p.detach().clone() for n, p in model_a.named_parameters()}
    mlp_map = ct._map_mlp_param_names(model_a, adapter_a)
    model_b, adapter_b = _make_tiny_olmo3(seed=31, n_layers=2)
    opt_a = ct.FP32MasterOptimizer(model_a, adapter_a, optimizer_kind="adamw", weight_decay=0.1, base_master_params=init_state)
    opt_b = ct.FP32MasterOptimizer(model_b, adapter_b, optimizer_kind="adamw", weight_decay=0.1, base_master_params=init_state)

    batches = _make_random_batches(n_batches=4, bsz=2, seed=41)
    radii_seq = []
    for batch in batches:
        opt_b.zero_grad()
        loss, _ = ct.compute_batch_loss_fp32(model_b, batch, "nll", pad_token_id=0, device=torch.device("cpu"))
        loss.backward()
        info, _ = opt_b.clip_and_step(lr=3e-3, capture_radius_targets=None)
        radii_seq.append(info["mlp_delta_frob_after"])

    target_r = 0.5 * (radii_seq[1] + radii_seq[2])
    captured_all = {}
    for batch in batches:
        opt_a.zero_grad()
        loss, _ = ct.compute_batch_loss_fp32(model_a, batch, "nll", pad_token_id=0, device=torch.device("cpu"))
        loss.backward()
        _, cap = opt_a.clip_and_step(lr=3e-3, capture_radius_targets=[target_r], probe_layers=(0, 1))
        captured_all.update(cap)

    assert target_r in captured_all
    cap_delta, cap_meta, h4_interp = captured_all[target_r]
    assert cap_meta["rel_err"] < 1e-4
    # Exact tau*-interpolated H4 attribution matches `target_r` (NOT post-step endpoint!)
    assert h4_interp["attribution_mode"] == "exact_tau_interpolated"
    assert h4_interp["delta_total_frob"] == pytest.approx(target_r, rel=1e-4)
    assert h4_interp["identity_rel_err"] < 1e-5
    lhs = h4_interp["delta_total_frob"] ** 2
    rhs = (h4_interp["delta_grad_frob"] ** 2) + (h4_interp["delta_wd_frob"] ** 2) + h4_interp["cross_term_2_dot_grad_wd"]
    assert abs(lhs - rhs) / max(lhs, 1e-12) < 1e-5

    # Exact continuation invariance
    for n in opt_a.master_params.keys():
        assert torch.allclose(opt_a.master_params[n], opt_b.master_params[n], atol=0.0, rtol=0.0)
        assert torch.allclose(opt_a.exp_avg[n], opt_b.exp_avg[n], atol=0.0, rtol=0.0)
        assert torch.allclose(opt_a.exp_avg_sq[n], opt_b.exp_avg_sq[n], atol=0.0, rtol=0.0)

    # BF16 shadow underflow & staircase handling using single CPU base snapshot
    unit_base_params = {n: torch.ones_like(t, dtype=torch.bfloat16) for n, t in init_state.items()}
    tiny_delta = {k: torch.full_like(init_state[n], 1e-5) for n, k in mlp_map.items()}
    _, meta_zero = ct.evaluate_bf16_shadow_attainability(unit_base_params, mlp_map, tiny_delta, target_radius=1e-3)
    assert meta_zero["bf16_target_status"] == "bf16_zero_underflow"

    stair_delta = {k: torch.full_like(init_state[n], 0.004) for n, k in mlp_map.items()}
    stair_r = cf.compute_delta_frob_norm_fp64(stair_delta)
    _, meta_stair = ct.evaluate_bf16_shadow_attainability(unit_base_params, mlp_map, stair_delta, target_radius=stair_r, rel_tol=0.02)
    assert meta_stair["bf16_target_status"] == "bf16_staircase_mismatch"


def test_batched_logprobs_and_cached_h0_secant_kl_exact_parity():
    """Verify `compute_old_logprobs_batched` matches single-seq & `compute_finite_step_secant_kl_cached_h0` matches uncached."""
    model, adapter = _make_tiny_olmo3(seed=55, n_layers=2)
    dev = torch.device("cpu")
    pairs = [
        ([4, 5, 6], [10, 11, 2]),
        ([4, 5, 6, 7, 8], [12, 13, 14, 15, 16, 2]),
        ([9, 10], [20, 2]),
    ]
    batched = ct.compute_old_logprobs_batched(model, pairs, pad_token_id=0, device=dev, batch_size=2)
    for i, (p_ids, r_ids) in enumerate(pairs):
        single = ct.compute_sequence_log_probs_fp32(model, p_ids, r_ids, dev)
        assert torch.allclose(batched[i], single, atol=1e-5, rtol=1e-5)

    # Cached Base h0 secant KL exact parity against `cf.compute_finite_step_secant_kl`
    rng = np.random.default_rng(12)
    corpora, _ = cf.build_frozen_anchor_corpora(
        ["e0", "e1", "e2"],
        [[4, 5, 6, 7], [5, 6, 7, 8], [8, 9, 10, 11, 12]],
        [[10, 11, 12, 13, 2], [13, 14, 15, 16, 2], [15, 16, 17, 18, 2]],
        [[10, 11, 12, 2], [13, 14, 15, 2], [15, 16, 17, 2]],
        rng.integers(3, 60, size=1024).tolist(),
        max_seq_len=32, wikitext_problem_stride=32, wikitext_fisher_n_seqs=4,
        wikitext_fisher_prompt_len=4, wikitext_fisher_scored_len=8,
    )
    h0_cache = ct.precompute_base_hidden_states_fp32(model, corpora, device=dev, pad_token_id=0, max_batch_size=2)
    mlp_w = ct.extract_all_mlp_weights_fp32(adapter, to_cpu=True)
    delta = {k: torch.randn_like(v) * 0.02 for k, v in mlp_w.items()}

    ref_kl = cf.compute_finite_step_secant_kl(model, adapter, corpora["math_anchor_gen"], delta, device=dev, pad_token_id=0, max_batch_size=2, scale=0.5)
    fast_kl = ct.compute_finite_step_secant_kl_cached_h0(
        model, adapter, corpora["math_anchor_gen"], delta, device=dev, pad_token_id=0, max_batch_size=2, scale=0.5,
        cached_h0=h0_cache["math_anchor_gen"],
    )
    assert fast_kl["KL_fwd_tok_weighted"] == pytest.approx(ref_kl["KL_fwd_tok_weighted"], rel=1e-6, abs=1e-8)
    assert fast_kl["KL_rev_tok_weighted"] == pytest.approx(ref_kl["KL_rev_tok_weighted"], rel=1e-6, abs=1e-8)
    assert fast_kl["kappa_secant_tok_weighted"] == pytest.approx(ref_kl["kappa_secant_tok_weighted"], rel=1e-6, abs=1e-8)


# ---------------------------------------------------------------------------
# 9. End-to-End Smoke, `domain_selectivity` Non-None, `--include-v6-bridge`, Resume & Stale Cache Rejection
# ---------------------------------------------------------------------------

def test_end_to_end_smoke_domain_selectivity_v6_bridge_and_resumable_shards(tmp_path: Path):
    """Run core arms end-to-end, assert `math_over_wiki_*` ratios are NOT None, verify `--include-v6-bridge`,
    mid-arm checkpoint discovery, and stale-cache fingerprint rejection!
    """
    core_subset = [
        "score_noise_null",
        "off_policy_pos",
        "on_policy_pos_reweighted",
        "samebuf_grpo",
        "live_grpo",
        "live_rft",
        "opt_adamw_wd00",
        "opt_sgd_mom09",
        "opt_sgd_mom00",
    ]
    res1 = ct._build_synthetic_smoke_bundle(
        out_dir=tmp_path,
        arms=core_subset,
        seed=101,
        token_budget=48,
        target_radii=(0.03, 0.06),
        include_v6_bridge=True,
        resume_state=True,
        force=False,
    )
    assert res1["gates"]["mixed_vs_fp32_parity"]["all_passed"] is True
    assert res1["gates"]["stage1c_precision"]["all_passed"] is True

    smoke_root = tmp_path / "smoke"
    mtimes_before: Dict[str, int] = {}
    for arm_name in core_subset:
        arm_res = res1["arm_results"][arm_name]
        summary_p = smoke_root / "seed101" / arm_name / "arm_summary.json"
        assert summary_p.exists()
        # No lingering temp `.tmp_delta_*.pt` or `resume_state.pt` after completion!
        assert list((smoke_root / "seed101" / arm_name).glob(".tmp_delta_*.pt*")) == []
        assert not (smoke_root / "seed101" / arm_name / "resume_state.pt").exists()
        mtimes_before[arm_name] = summary_p.stat().st_mtime_ns

        fb = arm_res["checkpoints"]["fixed_budget"]
        assert fb["fp32_primary"]["status"] == "ok"
        hl = fb["fp32_primary"]["headline"]
        # Neon P0 #8 regression: `math_over_wiki_kappa_ratio` and `math_over_wiki_R_off_ratio` MUST NOT BE None!
        assert hl["math_over_wiki_kappa_ratio"] is not None and math.isfinite(hl["math_over_wiki_kappa_ratio"])
        assert hl["math_over_wiki_R_off_ratio"] is not None and math.isfinite(hl["math_over_wiki_R_off_ratio"])
        # `--include-v6-bridge` diagnostic populated cleanly!
        assert "v6_bridge" in fb and fb["v6_bridge"]["status"] == "ok"

    # Mid-arm checkpoint discovery test: delete `arm_summary.json` of `off_policy_pos` while keeping `ckpt_*.json`!
    # Re-running MUST discover completed checkpoints and NEVER re-evaluate `ckpt_fixed_budget.json`!
    off_dir = smoke_root / "seed101" / "off_policy_pos"
    ckpt_fb_path = off_dir / "ckpt_fixed_budget.json"
    fb_mtime_before = ckpt_fb_path.stat().st_mtime_ns
    (off_dir / "arm_summary.json").unlink()
    time.sleep(0.02)
    ct._build_synthetic_smoke_bundle(
        out_dir=tmp_path,
        arms=["off_policy_pos"],
        seed=101,
        token_budget=48,
        target_radii=(0.03, 0.06),
        include_v6_bridge=True,
        force=False,
    )
    assert ckpt_fb_path.stat().st_mtime_ns == fb_mtime_before  # Never re-evaluated!
    assert (off_dir / "arm_summary.json").exists()

    # Stale-cache fingerprint rejection tests!
    # 1. Tamper `config_fingerprint` inside `arm_summary.json` -> MUST NOT reuse stale shard!
    bad_summary = json.loads((off_dir / "arm_summary.json").read_text(encoding="utf-8"))
    bad_summary["config_fingerprint"] = "stale_wrong_fp_12345"
    (off_dir / "arm_summary.json").write_text(json.dumps(bad_summary), encoding="utf-8")
    assert ct._load_valid_shard(off_dir / "arm_summary.json", expected_fingerprint="real_fp", force=False) is None

    # 2. Tamper `base_diagonal_fisher_cache.pt` with unfingerprinted / stale payload -> MUST recompute!
    model, adapter = _make_tiny_olmo3(seed=9, n_layers=2)
    rng = np.random.default_rng(9)
    corpora, _ = cf.build_frozen_anchor_corpora(
        ["e0", "e1"], [[4, 5, 6, 7], [5, 6, 7, 8]], [[10, 11, 12, 13, 2], [13, 14, 15, 16, 2]],
        [[10, 11, 12, 2], [13, 14, 15, 2]], rng.integers(3, 60, size=1024).tolist(),
        max_seq_len=32, wikitext_problem_stride=32, wikitext_fisher_n_seqs=4,
        wikitext_fisher_prompt_len=4, wikitext_fisher_scored_len=8,
    )
    stale_fisher_path = tmp_path / "stale_fisher.pt"
    torch.save({"math_anchor_gen": "corrupt_unfingerprinted_cache"}, stale_fisher_path)
    recomputed_f = ct._load_or_compute_base_fisher_cache(
        cache_path=stale_fisher_path,
        expected_fp="new_strict_fp",
        model_fp32=model,
        adapter_fp32=adapter,
        corpora={"math_anchor_gen": corpora["math_anchor_gen"]},
        probe_layers=(0,),
        device=torch.device("cpu"),
        force=False,
    )
    assert isinstance(recomputed_f["math_anchor_gen"], dict)
    assert "F_exact_tok" in recomputed_f["math_anchor_gen"]
    saved_blob = torch.load(stale_fisher_path, map_location="cpu", weights_only=False)
    assert saved_blob["config_fingerprint"] == "new_strict_fp"


# ---------------------------------------------------------------------------
# 10. Verdict Classifier Strictness (NO Fixed-Budget Fallback, Missing Arms -> UNRESOLVED, No Wiki Veto)
# ---------------------------------------------------------------------------

def test_causal_verdict_classifier_strict_matched_radius_and_no_wiki_veto():
    """Verify:
      - Missing comparator arms NEVER produce `OPTIMIZER_INVARIANT` or `NO_RL_OBJECTIVE_EFFECT` -> `UNRESOLVED`!
      - H4 NEVER falls back to unmatched `fixed_budget`!
      - Low WikiText `r_SB` NEVER vetoes primary verdicts!
    """
    def _mk_arm(ckpts: Dict[str, Tuple[float, float]]) -> Dict[str, Any]:
        return {
            "checkpoints": {
                tag: {
                    "checkpoint_label": tag,
                    "fp32_primary": {
                        "status": "ok",
                        "headline": {"R_off_math": float(r_off), "delta_rho_math": float(drho)},
                    },
                    "bf16_shadow": {
                        "status": "ok",
                        "headline": {"R_off_math": float(r_off) * 0.98, "delta_rho_math": float(drho)},
                        "cast_meta": {"bf16_target_status": "attained_within_tol"},
                    },
                }
                for tag, (r_off, drho) in ckpts.items()
            }
        }

    # Regression 1: SGD arms ONLY have `fixed_budget` (failed to reach r3p34) -> H4 MUST be `UNRESOLVED` (NEVER `fixed_budget` fallback!)
    arms_unmatched_sgd = {
        "off_policy_pos": _mk_arm({"r3p34": (5.0, -0.05), "fixed_budget": (5.0, -0.05)}),
        "opt_adamw_wd00": _mk_arm({"r3p34": (5.1, -0.05), "fixed_budget": (5.1, -0.05)}),
        "opt_sgd_mom09": _mk_arm({"fixed_budget": (5.2, -0.05)}),
        "opt_sgd_mom00": _mk_arm({"fixed_budget": (5.3, -0.05)}),
    }
    v_unm = ct.classify_controlled_causal_verdicts(arms_unmatched_sgd, stage1c_passed=True, parity_gate_passed=True)
    h4 = v_unm["hypotheses"]["H4_optimizer_preconditioning_and_wd"]
    assert h4["verdict"] == "UNRESOLVED"
    assert h4["eval_checkpoint"] != "fixed_budget"
    assert any("opt_sgd_mom09" in m for m in h4["missing_arms"])
    assert any("opt_sgd_mom00" in m for m in h4["missing_arms"])

    # Regression 2: Missing `live_rft` or `live_grpo` -> H3 MUST be `UNRESOLVED` (NEVER `NO_RL_OBJECTIVE_EFFECT`!)
    arms_missing_h3 = {
        "on_policy_pos_reweighted": _mk_arm({"r3p34": (10.0, 0.0)}),
        "samebuf_grpo": _mk_arm({"r3p34": (11.0, 0.0)}),
    }
    v_h3_miss = ct.classify_controlled_causal_verdicts(arms_missing_h3, stage1c_passed=True, parity_gate_passed=True)
    assert v_h3_miss["hypotheses"]["H3_signed_advantage_and_refresh"]["verdict"] == "UNRESOLVED"
    assert any("live_grpo" in m for m in v_h3_miss["hypotheses"]["H3_signed_advantage_and_refresh"]["missing_arms"])

    # Regression 3: Full complete arms with H2 dominance & LOW WikiText r_SB (0.40) -> ZERO VETO!
    arms_h2 = {
        "score_noise_null": _mk_arm({"r3p34": (2.0, 0.01), "fixed_budget": (2.0, 0.01)}),
        "off_policy_pos": _mk_arm({"r3p34": (5.0, -0.05), "r15p00": (4.5, -0.06), "r50p00": (4.0, -0.07), "fixed_budget": (5.0, -0.05)}),
        "on_policy_pos_reweighted": _mk_arm({"r3p34": (80.0, +0.18), "fixed_budget": (75.0, +0.17)}),
        "samebuf_grpo": _mk_arm({"r3p34": (85.0, +0.19)}),
        "live_grpo": _mk_arm({"r3p34": (90.0, +0.20)}),
        "live_rft": _mk_arm({"r3p34": (82.0, +0.18)}),
        "opt_adamw_wd00": _mk_arm({"r3p34": (5.2, -0.04), "r50p00": (4.1, -0.06)}),
        "opt_sgd_mom09": _mk_arm({"r3p34": (5.5, -0.03), "r50p00": (4.2, -0.05)}),
        "opt_sgd_mom00": _mk_arm({"r3p34": (5.4, -0.03), "r50p00": (4.3, -0.05)}),
    }
    v_h2 = ct.classify_controlled_causal_verdicts(
        arms_h2, stage1c_passed=True, parity_gate_passed=True, math_r_sb=0.88, wiki_r_sb=0.40
    )
    assert v_h2["gating"]["wiki_vetoes_primary"] is False
    assert v_h2["hypotheses"]["H2_on_policy_vs_off_policy"]["verdict"] == "ON_POLICY_DOMINANT"
    assert v_h2["hypotheses"]["H3_signed_advantage_and_refresh"]["verdict"] == "NO_RL_OBJECTIVE_EFFECT"
    assert v_h2["hypotheses"]["H4_optimizer_preconditioning_and_wd"]["verdict"] == "OPTIMIZER_INVARIANT"
    assert v_h2["overall_primary_mechanism"] == "H2_ON_POLICY"

    # Regression 4: Clean all-null across ALL complete matched arms -> `NO_EFFECT_IN_TESTED_AXES` (distinct from `UNRESOLVED`!)
    arms_null = {
        "score_noise_null": _mk_arm({"r3p34": (5.0, 0.0)}),
        "off_policy_pos": _mk_arm({"r3p34": (5.0, 0.0), "r50p00": (4.8, 0.0)}),
        "on_policy_pos_reweighted": _mk_arm({"r3p34": (5.2, 0.0)}),
        "samebuf_grpo": _mk_arm({"r3p34": (5.3, 0.0)}),
        "live_grpo": _mk_arm({"r3p34": (5.1, 0.0)}),
        "live_rft": _mk_arm({"r3p34": (5.0, 0.0)}),
        "opt_adamw_wd00": _mk_arm({"r3p34": (5.0, 0.0), "r50p00": (4.9, 0.0)}),
        "opt_sgd_mom09": _mk_arm({"r3p34": (5.1, 0.0), "r50p00": (5.0, 0.0)}),
        "opt_sgd_mom00": _mk_arm({"r3p34": (5.2, 0.0), "r50p00": (5.1, 0.0)}),
    }
    v_null = ct.classify_controlled_causal_verdicts(arms_null, stage1c_passed=True, parity_gate_passed=True)
    assert v_null["overall_primary_mechanism"] == "NO_EFFECT_IN_TESTED_AXES"


def test_7b_parity_shim_mid_arm_resume_state_and_stale_static_buffer_cache(tmp_path: Path):
    """Exercise:
      1. `_Layer0MLPParityShim` + `_ShimAdapter` directly through `FP32MasterOptimizer` (7B Part 1 parity path!).
      2. True mid-arm `--resume-state` step restoration (`resume_state.pt` recovers exact master weights & step count!).
      3. Stale `static_rollout_buffer_cache.pt` fingerprint rejection -> clean regeneration!
    """
    # 1. 7B layer-0 parity shim tested directly with FP32MasterOptimizer (including 1D RMSNorm WD exclusion!)
    torch.manual_seed(71)
    shim = ct._Layer0MLPParityShim(
        gate_w=torch.randn(12, 8) * 0.05,
        up_w=torch.randn(12, 8) * 0.05,
        down_w=torch.randn(8, 12) * 0.05,
        norm_w=torch.ones(8),
    )
    ad = ct._ShimAdapter(shim)
    base_s = {n: p.detach().clone() for n, p in shim.named_parameters()}
    opt = ct.FP32MasterOptimizer(
        shim, ad, optimizer_kind="adamw", weight_decay=0.1, exclude_1d_from_wd=True,
        offload_states_to_cpu=True, base_master_params=base_s, track_h4=False,
    )
    # Zero grad on norm_w with weight_decay=0.1 -> 1D norm_w MUST remain unchanged!
    grads = {n: (torch.zeros_like(p) if p.ndim == 1 else torch.randn_like(p) * 0.01) for n, p in shim.named_parameters()}
    opt.clip_and_step(lr=1e-2, max_grad_norm=0.0, explicit_grads=grads)
    assert torch.equal(opt.master_params["norm_weight"], base_s["norm_weight"])

    # 2. True mid-arm `--resume-state`: save at step 2 (`max_steps=2`), then resume (`max_steps=4`) and match uninterrupted run!
    model, adapter = _make_tiny_olmo3(seed=73, n_layers=2)
    dev = torch.device("cpu")
    base_params = {n: p.detach().clone() for n, p in model.named_parameters()}
    rng = np.random.default_rng(73)
    corpora, _ = cf.build_frozen_anchor_corpora(
        ["e0", "e1"], [[4, 5, 6, 7], [5, 6, 7, 8]], [[10, 11, 12, 13, 2], [13, 14, 15, 16, 2]],
        [[10, 11, 12, 2], [13, 14, 15, 2]], rng.integers(3, 60, size=1024).tolist(),
        max_seq_len=32, wikitext_problem_stride=32, wikitext_fisher_n_seqs=4,
        wikitext_fisher_prompt_len=4, wikitext_fisher_scored_len=8,
    )
    f_ex, _ = cf.compute_f_exact_tok_fp32(model, adapter, corpora["math_anchor_gen"], (0,), dev, target_tokens=8, seed=1)
    f_sm, _ = cf.compute_f_true_sampled_tok_fp32(model, adapter, corpora["math_anchor_gen"], (0,), dev, target_tokens=8, seed=2)
    fisher = {"math_anchor_gen": {"F_exact_tok": f_ex, "F_true_sampled_tok": f_sm}}
    samples = [s for b in _make_random_batches(n_batches=4, bsz=4, seed=79) for s in b]

    # Uninterrupted 4-step run
    res_full = ct.run_single_arm_controlled_train(
        arm_spec=ct.ARM_SPECS["off_policy_pos"],
        train_model=model, train_adapter=adapter, eval_model_fp32=model, eval_adapter=adapter,
        base_params_cpu=base_params, arm_samples=samples, corpora=corpora, fisher_by_corpus=fisher,
        probe_layers=(0,), arm_dir=tmp_path / "uninterrupted", config_fingerprint="fp_resume_test",
        lr=3e-3, target_radii=(), token_budget=200, pad_token_id=0, train_device=dev, eval_device=dev,
        micro_batch_size=2, grad_accum_steps=2, warmup_steps=2, max_steps=4, k_null=2, n_boot=50,
        eval_batch_size=2, seed=101,
    )

    # Interrupted run: simulate preemption after step 2 by persisting `resume_state.pt` directly!
    res_dir = tmp_path / "interrupted"
    res_dir.mkdir(parents=True, exist_ok=True)
    for p in model.parameters():
        p.requires_grad_(True)
    model.train()
    opt_half = ct.FP32MasterOptimizer(
        model, adapter, optimizer_kind="adamw", weight_decay=0.1, base_master_params=base_params,
    )
    for s_i in range(2):
        step_s = samples[s_i * 4 : (s_i + 1) * 4]
        denom = ct.compute_step_loss_denominator(step_s, "nll")
        opt_half.zero_grad()
        for mb in (step_s[0:2], step_s[2:4]):
            loss, _ = ct.compute_batch_loss_fp32(model, mb, "nll", pad_token_id=0, device=dev, denom_override=denom)
            loss.backward()
            opt_half.accumulate_microbatch_grads_fp32()
        opt_half.clip_and_step(lr=ct.compute_scheduled_lr(3e-3, s_i, warmup_steps=2))
    torch.save(
        {
            "config_fingerprint": "fp_resume_test",
            "step_idx": 2,
            "sample_cursor": 8,
            "tokens_consumed": sum(s.n_response_tokens for s in samples[:8]),
            "tokens_seen_including_skipped": sum(s.n_response_tokens for s in samples[:8]),
            "refresh_count": 0,
            "n_zero_adv_skipped_steps": 0,
            "fixed_budget_captured": False,
            "remaining_targets": [],
            "step_trajectory": [],
            "init_loss_ref": None,
            "live_state_dict": None,
            "active_samples": None,
            "opt_state": opt_half.state_dict_cpu(),
        },
        res_dir / "resume_state.pt",
    )
    res_resumed = ct.run_single_arm_controlled_train(
        arm_spec=ct.ARM_SPECS["off_policy_pos"],
        train_model=model, train_adapter=adapter, eval_model_fp32=model, eval_adapter=adapter,
        base_params_cpu=base_params, arm_samples=samples, corpora=corpora, fisher_by_corpus=fisher,
        probe_layers=(0,), arm_dir=res_dir, config_fingerprint="fp_resume_test",
        lr=3e-3, target_radii=(), token_budget=200, pad_token_id=0, train_device=dev, eval_device=dev,
        micro_batch_size=2, grad_accum_steps=2, warmup_steps=2, max_steps=4, k_null=2, n_boot=50,
        eval_batch_size=2, resume_state=True, seed=101,
    )
    assert res_resumed["n_steps_completed"] == res_full["n_steps_completed"] == 4
    assert res_resumed["final_mlp_frob"] == pytest.approx(res_full["final_mlp_frob"], rel=1e-5, abs=1e-6)
    assert not (res_dir / "resume_state.pt").exists()  # Cleaned up on completion!

    # 3. Stale `static_rollout_buffer_cache.pt` fingerprint rejection -> clean regeneration!
    buf_p = tmp_path / "stale_buf.pt"
    torch.save({"config_fingerprint": "wrong_old_fp", "grouped_static": {}, "static_rollout_meta": {}}, buf_p)
    probs = [
        ct.MathProblem("pr0", "t", "What is 2+2?", "2+2=4\nAnswer: 4", "4", "what is 2+2?"),
    ]
    grp, meta = ct._load_or_generate_static_buffer_cache(
        cache_path=buf_p,
        expected_fp="fresh_fp_999",
        model=model,
        tokenizer=_DummyTokenizer(),
        static_problems=probs,
        group_size=2,
        max_new_tokens=4,
        eos_token_ids=(2,),
        pad_token_id=0,
        device=dev,
        seed=101,
        gen_batch_size=2,
        force=False,
    )
    assert meta["n_rollouts_total"] == 2
    assert len(grp["pr0"]) == 2
    reloaded = torch.load(buf_p, map_location="cpu", weights_only=False)
    assert reloaded["config_fingerprint"] == "fresh_fp_999"


# ---------------------------------------------------------------------------
# 11. Gate-1 Round-2 Surgical Regression Suite (#2, #3, #4, #5, #6, #8, #10, #11)
# ---------------------------------------------------------------------------

def test_r2_fix2_parity_single_step_temp_disk_streaming_and_disk_check(tmp_path: Path):
    """Fix #2: parity gate interleaves pure & mixed step-by-step, deletes each step's temp `.pt`
    immediately after step t (max 1 temp file at a time, ZERO `pure_delta.pt`), and checks temp-dir free disk!
    """
    model, adapter = _make_tiny_olmo3(seed=81, n_layers=2)
    base_weights = {n: p.detach().clone() for n, p in model.named_parameters()}
    batches = _make_random_batches(n_batches=3, bsz=4, seed=83)

    rep = ct.run_mixed_vs_fp32_parity_gate(
        model_fp32=model,
        adapter=adapter,
        pilot_batches=batches,
        pad_token_id=0,
        device=torch.device("cpu"),
        base_params_cpu=base_weights,
        lr=1e-3,
        n_steps=3,
        grad_accum_steps=2,
        min_free_disk_gb=0.001,
        temp_dir_root=tmp_path,
        force_disk_streaming=True,
        abort_on_fail=True,
    )
    assert rep["all_passed"] is True
    assert rep["use_disk_streaming"] is True
    assert rep["max_simultaneous_temp_files"] == 1
    assert rep["temp_disk_check"] is not None and rep["temp_disk_check"]["free_gib"] > 0.0

    # Impossible disk requirement on temp dir MUST fail loudly!
    with pytest.raises(RuntimeError, match="Insufficient free disk space"):
        ct.run_mixed_vs_fp32_parity_gate(
            model_fp32=model,
            adapter=adapter,
            pilot_batches=batches,
            pad_token_id=0,
            device=torch.device("cpu"),
            base_params_cpu=base_weights,
            lr=1e-3,
            n_steps=1,
            grad_accum_steps=2,
            min_free_disk_gb=1e9,
            temp_dir_root=tmp_path,
            force_disk_streaming=True,
            abort_on_fail=True,
        )


def test_r2_fix3_score_noise_null_order_invariant_to_realized_correctness():
    """Fix #3: `score_noise_null` MUST stay in unconditioned original prompt order,
    completely invariant to realized correctness rewards and response lengths!
    """
    orig_order = ["p_z", "p_a", "p_m", "p_b", "p_k"]
    problems = {
        pid: ct.MathProblem(pid, "t", f"Q {pid}?", "step 1 + 1 = 2\nAnswer: 2", "2", f"q {pid}?")
        for pid in orig_order
    }

    def _make_grouped(correct_pids: set) -> Dict[str, List[ct.RolloutSample]]:
        out: Dict[str, List[ct.RolloutSample]] = {}
        for pid in orig_order:
            is_corr = pid in correct_pids
            out[pid] = [
                ct.RolloutSample(
                    problem_id=pid,
                    prompt_ids=(4, 5, 6),
                    response_ids=tuple([10 + g] * (10 if is_corr else 25) + [2]),
                    reward=1.0 if (is_corr and g == 0) else 0.0,
                    old_log_probs=tuple([-1.0] * (11 if is_corr else 26)),
                    rollout_idx=g,
                )
                for g in range(4)
            ]
        return out

    def _enc(txt: str) -> List[int]:
        return [3 + (ord(tok[0]) % 50) for tok in txt.split()]

    s1, _, m1 = ct.build_prompt_matched_static_streams(
        problems, _make_grouped({"p_b", "p_k"}), _enc, eos_token_id=2, seed=101, smoke=False
    )
    s2, _, m2 = ct.build_prompt_matched_static_streams(
        problems, _make_grouped({"p_z", "p_m"}), _enc, eos_token_id=2, seed=101, smoke=False
    )

    def _unique_pid_order(stream: List[ct.RolloutSample]) -> List[str]:
        return [pid for pid, _ in ct.group_contiguous_samples_by_prompt(stream)]

    assert _unique_pid_order(s1["score_noise_unfiltered"]) == orig_order
    assert _unique_pid_order(s2["score_noise_unfiltered"]) == orig_order
    assert m1["score_noise_pids_sha"] == m2["score_noise_pids_sha"]
    assert m1["score_noise_prompt_order_mode"] == "unconditioned_original_order"


def test_r2_fix4_and_fix5_strict_prod_length_filter_matched_prompt_units_and_live_sync(tmp_path: Path):
    """Fix #4 & #5:
      1. `smoke=False` STRICTLY rejects a 12.625x length ratio (never relaxes `[0.5, 2.0]`).
      2. Matched prompt-unit batching produces IDENTICAL step-by-step prompt prefixes across
         `off_policy_pos`, `on_policy_pos_reweighted`, and `samebuf_grpo`, keeping every prompt's
         correct rollouts intact inside each step (`sum_i w == 1.0`) and never consuming
         continuation gold before `fixed_budget`.
      3. `live_grpo` and `live_rft` stay locked to the EXACT same prompt-chunk schedule!
    """
    # Part 1: 12.625x length ratio MUST be rejected when `smoke=False`!
    prob_extreme = {
        "p_ext": ct.MathProblem(
            "p_ext", "t", "Q?", ("word " * 100) + "\nAnswer: 5", "5", "q?"
        )
    }
    grp_extreme = {
        "p_ext": [
            ct.RolloutSample("p_ext", (4, 5, 6), tuple([10] * 7 + [2]), reward=1.0, old_log_probs=tuple([-1.0] * 8), rollout_idx=0),
            ct.RolloutSample("p_ext", (4, 5, 6), tuple([11] * 7 + [2]), reward=0.0, old_log_probs=tuple([-1.0] * 8), rollout_idx=1),
        ]
    }
    enc_ws = lambda txt: [3 + (ord(tok[0]) % 50) for tok in txt.split()]
    s_prod, _, m_prod = ct.build_prompt_matched_static_streams(
        prob_extreme, grp_extreme, enc_ws, eos_token_id=2, seed=101,
        min_len_ratio=0.5, max_len_ratio=2.0, min_matched_prompts=1, smoke=False,
    )
    assert m_prod["length_filter_relaxed"] is False
    assert m_prod["n_matched_eligible_prompts"] == 0
    assert m_prod["n_dropped_length_ratio"] == 1
    assert s_prod["off_policy_gold"] == []
    assert s_prod["on_policy_pos_reweighted"] == []

    # Same extreme probe with `smoke=True` ONLY falls back when 0 matched
    s_smoke, _, m_smoke = ct.build_prompt_matched_static_streams(
        prob_extreme, grp_extreme, enc_ws, eos_token_id=2, seed=101,
        min_len_ratio=0.5, max_len_ratio=2.0, min_matched_prompts=1, smoke=True,
    )
    assert m_smoke["length_filter_relaxed"] is True
    assert m_smoke["n_matched_eligible_prompts"] == 1

    # Part 2: Step-by-step matched prompt-unit prefixes across off_policy / on_policy / samebuf_grpo + no continuation before fixed_budget!
    model, adapter = _make_tiny_olmo3(seed=85, n_layers=2)
    dev = torch.device("cpu")
    base_params = {n: p.detach().clone() for n, p in model.named_parameters()}
    rng = np.random.default_rng(85)
    corpora, _ = cf.build_frozen_anchor_corpora(
        ["e0", "e1"], [[4, 5, 6, 7], [5, 6, 7, 8]], [[10, 11, 12, 13, 2], [13, 14, 15, 16, 2]],
        [[10, 11, 12, 2], [13, 14, 15, 2]], rng.integers(3, 60, size=1024).tolist(),
        max_seq_len=32, wikitext_problem_stride=32, wikitext_fisher_n_seqs=4,
        wikitext_fisher_prompt_len=4, wikitext_fisher_scored_len=8,
    )
    f_ex, _ = cf.compute_f_exact_tok_fp32(model, adapter, corpora["math_anchor_gen"], (0,), dev, target_tokens=8, seed=1)
    f_sm, _ = cf.compute_f_true_sampled_tok_fp32(model, adapter, corpora["math_anchor_gen"], (0,), dev, target_tokens=8, seed=2)
    fisher = {"math_anchor_gen": {"F_exact_tok": f_ex, "F_true_sampled_tok": f_sm}}

    problems: Dict[str, ct.MathProblem] = {}
    grouped_static: Dict[str, List[ct.RolloutSample]] = {}
    for i in range(6):
        pid = f"mp_{i}"
        problems[pid] = ct.MathProblem(pid, "t", f"Q{i}?", "a b c d e\nAnswer: 1", "1", f"q{i}?")
        p_ids = (4, 5, 6)
        n_corr = (i % 3) + 1  # Varying n_correct = 1, 2, 3 across prompts!
        grp = []
        for g in range(4):
            r_ids = tuple([10 + g] * 6 + [2])
            lp = ct.compute_sequence_log_probs_fp32(model, p_ids, r_ids, dev)
            grp.append(
                ct.RolloutSample(
                    pid, p_ids, r_ids, reward=1.0 if g < n_corr else 0.0,
                    old_log_probs=tuple(float(x) for x in lp.tolist()), rollout_idx=g,
                )
            )
        grouped_static[pid] = grp

    cont_probs = [
        ct.MathProblem(f"cont_{j}", "c", f"CQ{j}?", "a b c d e\nAnswer: 1", "1", f"cq{j}?")
        for j in range(4)
    ]
    streams, full_order, smeta = ct.build_prompt_matched_static_streams(
        problems, grouped_static, enc_ws, eos_token_id=2, seed=101,
        continuation_problems=cont_probs, smoke=False,
    )
    assert smeta["n_matched_eligible_prompts"] == 6
    fb_limit, _ = ct.compute_matched_fixed_budget_prompt_limit(streams["on_policy_pos_reweighted"], token_budget=50)
    assert 1 <= fb_limit <= 6

    res_trio: Dict[str, Any] = {}
    for arm_name in ("off_policy_pos", "on_policy_pos_reweighted", "samebuf_grpo"):
        spec = ct.ARM_SPECS[arm_name]
        res_trio[arm_name] = ct.run_single_arm_controlled_train(
            arm_spec=spec,
            train_model=model, train_adapter=adapter, eval_model_fp32=model, eval_adapter=adapter,
            base_params_cpu=base_params,
            arm_samples=streams[spec.data_source],
            corpora=corpora, fisher_by_corpus=fisher, probe_layers=(0,),
            arm_dir=tmp_path / f"trio_{arm_name}", config_fingerprint=f"fp_{arm_name}",
            lr=2e-3, target_radii=(), token_budget=50, pad_token_id=0,
            train_device=dev, eval_device=dev,
            micro_batch_size=2, grad_accum_steps=2, prompts_per_step=2,
            fixed_budget_prompt_limit=fb_limit,
            matched_prefix_prompt_count=smeta["n_off_policy_matched_prefix"] if arm_name == "off_policy_pos" else None,
            k_null=2, n_boot=50, eval_batch_size=2, seed=101,
        )

    assert res_trio["off_policy_pos"]["step_prompt_ids"] == res_trio["on_policy_pos_reweighted"]["step_prompt_ids"]
    assert res_trio["off_policy_pos"]["step_prompt_ids"] == res_trio["samebuf_grpo"]["step_prompt_ids"]
    assert res_trio["off_policy_pos"]["fixed_budget_prompt_ids"] == res_trio["on_policy_pos_reweighted"]["fixed_budget_prompt_ids"]
    assert res_trio["off_policy_pos"]["fixed_budget_prompt_ids"] == res_trio["samebuf_grpo"]["fixed_budget_prompt_ids"]
    # Zero continuation gold consumed before fixed_budget!
    assert all(not pid.startswith("cont_") for pid in res_trio["off_policy_pos"]["fixed_budget_prompt_ids"])

    # Verify `_select_prompt_units_for_budget` NEVER truncates mid-sequence!
    units_4tok = [
        ("u0", [ct.RolloutSample("u0", (4, 5), (10, 11, 12, 2))]),
        ("u1", [ct.RolloutSample("u1", (4, 5), (13, 14, 15, 2))]),
    ]
    sel, used_tok, n_u, crossed = ct._select_prompt_units_for_budget(units_4tok, remaining_budget=5)
    assert n_u == 2 and used_tok == 8 and crossed is True
    assert all(s.n_response_tokens == 4 for _, grp in sel for s in grp)  # ZERO mid-sequence truncation!

    # Part 3: Synchronized `live_grpo` and `live_rft` prompt-chunk schedule!
    live_chunks_seen: Dict[str, List[List[str]]] = {"live_grpo": [], "live_rft": []}
    # Prompts: 8 prompts across 2 refresh chunks of R = 4 prompts (pps=2, refresh_interval=2);
    # make slot 0 (prompts 0,1) have ZERO correct rollouts so live_rft skips slot 0 while staying synced!
    live_pool_pids = [f"lp_{i}" for i in range(8)]
    live_grp_map: Dict[str, List[ct.RolloutSample]] = {}
    for i, pid in enumerate(live_pool_pids):
        p_ids = (4, 5, 6)
        n_corr = 0 if i < 2 else 2
        grp = []
        for g in range(4):
            r_ids = tuple([10 + g] * 4 + [2])
            lp = ct.compute_sequence_log_probs_fp32(model, p_ids, r_ids, dev)
            grp.append(
                ct.RolloutSample(
                    pid, p_ids, r_ids, reward=1.0 if g < n_corr else 0.0,
                    old_log_probs=tuple(float(x) for x in lp.tolist()), rollout_idx=g,
                )
            )
        live_grp_map[pid] = grp

    for arm_name in ("live_grpo", "live_rft"):
        spec = ct.ARM_SPECS[arm_name]
        lstate: Dict[str, Any] = {"cursor": 0}
        is_grpo = spec.objective == "grpo_clip"

        def _sync_refresh(cur_m: nn.Module, r_idx: int, _is_grpo: bool = is_grpo, _ls: Dict[str, Any] = lstate, _an: str = arm_name):
            c0 = int(_ls["cursor"])
            chunk_pids = live_pool_pids[c0 : c0 + 4]
            _ls["cursor"] = c0 + len(chunk_pids)
            _ls["last_chunk_prompt_ids"] = list(chunk_pids)
            if chunk_pids:
                live_chunks_seen[_an].append(list(chunk_pids))
            sub = {pid: live_grp_map[pid] for pid in chunk_pids}
            if _is_grpo:
                return ct.compute_grpo_group_advantages(sub, prompt_order=chunk_pids)[0], (_ls["cursor"] < len(live_pool_pids))
            return ct.compute_on_policy_reweighted_samples(sub, prompt_order=chunk_pids)[0], (_ls["cursor"] < len(live_pool_pids))

        ct.run_single_arm_controlled_train(
            arm_spec=spec,
            train_model=model, train_adapter=adapter, eval_model_fp32=model, eval_adapter=adapter,
            base_params_cpu=base_params, arm_samples=[],
            corpora=corpora, fisher_by_corpus=fisher, probe_layers=(0,),
            arm_dir=tmp_path / f"sync_{arm_name}", config_fingerprint=f"fp_sync_{arm_name}",
            lr=2e-3, target_radii=(), token_budget=500, pad_token_id=0,
            train_device=dev, eval_device=dev,
            micro_batch_size=2, grad_accum_steps=2, prompts_per_step=2,
            refresh_interval=2, max_live_refreshes=2,
            live_refresh_fn=_sync_refresh, live_state_dict=lstate,
            k_null=2, n_boot=50, eval_batch_size=2, seed=101,
        )

    assert live_chunks_seen["live_grpo"] == [["lp_0", "lp_1", "lp_2", "lp_3"], ["lp_4", "lp_5", "lp_6", "lp_7"]]
    assert live_chunks_seen["live_rft"] == live_chunks_seen["live_grpo"]


def test_r2_fix6_numeric_verifier_rejects_compound_and_conjunctive_expressions():
    """Fix #6: Codex's exact compound expressions MUST return None / False (never mangled to 3 or 2!)."""
    bad_cases = [
        "The answer is 2 + 3",
        "Answer: 2 or 3",
        "The answer is 2 or 3",
        "The answer is 2 and 3",
        "Answer: 2 and 3",
        "Answer: 2 * 3",
        "The answer is 2 * 3",
        "Answer: 2 - 3",
        "#### 2 + 3",
        "#### 2 or 3",
        "\\boxed{2 + 3}",
        "\\boxed{2 or 3}",
        "2 + 3",
        "2 or 3",
        "2 and 3",
        "2 * 3",
    ]
    for txt in bad_cases:
        assert ct.extract_numeric_answer(txt) is None, f"Failed to reject compound expression: {txt!r}"
    assert not ct.verify_math_answer("The answer is 2 + 3", "3")
    assert not ct.verify_math_answer("The answer is 2 + 3", "5")
    assert not ct.verify_math_answer("Answer: 2 or 3", "2")
    assert not ct.verify_math_answer("Answer: 2 or 3", "3")
    assert ct.parse_numeric_value("2 + 3") is None
    assert ct.parse_numeric_value("2 or 3") is None
    assert ct.parse_numeric_value("2 and 3") is None
    assert ct.parse_numeric_value("2 * 3") is None
    assert ct.parse_numeric_value("2 3") is None

    # Legitimate single answers still pass cleanly!
    assert ct.extract_numeric_answer("The answer is 42.") == "42"
    assert ct.verify_math_answer("The answer is 42 apples.", "42")
    assert ct.verify_math_answer("6 * 7 = 42", "42")


def test_r2_fix8_missing_score_noise_null_forces_h2_unresolved():
    """Fix #8: Missing `score_noise_null` MUST produce `UNRESOLVED` with `"score_noise_null"` in `missing_arms`!"""
    def _mk_arm(r_off: float, drho: float) -> Dict[str, Any]:
        return {
            "checkpoints": {
                "r3p34": {
                    "checkpoint_label": "r3p34",
                    "fp32_primary": {"status": "ok", "headline": {"R_off_math": r_off, "delta_rho_math": drho}},
                    "bf16_shadow": {
                        "status": "ok",
                        "headline": {"R_off_math": r_off, "delta_rho_math": drho},
                        "cast_meta": {"bf16_target_status": "attained_within_tol"},
                    },
                }
            }
        }

    # Only off_policy_pos and on_policy_pos_reweighted (NO score_noise_null!) -> MUST be UNRESOLVED!
    v_missing_null = ct.classify_controlled_causal_verdicts(
        arm_results={
            "off_policy_pos": _mk_arm(5.0, -0.05),
            "on_policy_pos_reweighted": _mk_arm(80.0, +0.18),
        },
        stage1c_passed=True,
        parity_gate_passed=True,
        math_r_sb=0.90,
    )
    h2 = v_missing_null["hypotheses"]["H2_on_policy_vs_off_policy"]
    assert h2["verdict"] == "UNRESOLVED"
    assert any("score_noise_null" in m for m in h2["missing_arms"])


def test_r2_fix10_complete_arm_fingerprint_sensitivity():
    """Fix #10: Mutating `max_steps`, `max_live_refreshes`, `gold_solutions_sha256`, or
    `continuation_stream_sha256` MUST change `compute_arm_shard_fingerprint`!
    """
    base_kw: Dict[str, Any] = dict(
        anchor_sha="abc123",
        mode="pilot",
        arm_name="off_policy_pos",
        arm_spec=ct.ARM_SPECS["off_policy_pos"],
        seed=101,
        lr=5e-5,
        max_grad_norm=1.0,
        radii=(3.34, 15.0, 50.0),
        token_budget=262144,
        micro_batch_size=4,
        grad_accum_steps=4,
        prompts_per_step=4,
        refresh_interval=16,
        group_size=8,
        max_steps=1200,
        max_live_refreshes=48,
        k_null=10,
        max_new_tokens=384,
        max_seq_len=768,
        include_v6_bridge=False,
        buf_fp="buf_sha_1",
        corpora_sha="corp_sha_1",
        gold_solutions_sha256="gold_sha_1",
        continuation_stream_sha256="cont_sha_1",
    )
    fp0 = ct.compute_arm_shard_fingerprint(**base_kw)
    for field, alt_val in (
        ("max_steps", 2400),
        ("max_live_refreshes", 96),
        ("gold_solutions_sha256", "gold_sha_2"),
        ("continuation_stream_sha256", "cont_sha_2"),
    ):
        mut = dict(base_kw)
        mut[field] = alt_val
        assert ct.compute_arm_shard_fingerprint(**mut) != fp0, f"Fingerprint ignored mutation to {field}!"


def test_r2_fix11_interrupted_checkpoint_atomic_resume_pairing(tmp_path: Path):
    """Fix #11: If a crash writes `ckpt_fixed_budget.json` at step 3 (`saved_at_step=3`) BEFORE
    `resume_state.pt` (still at step 2, `step=2`), resuming MUST ignore & overwrite the step-3
    checkpoint cleanly so replay matches an uninterrupted trajectory identically!
    """
    model, adapter = _make_tiny_olmo3(seed=91, n_layers=2)
    dev = torch.device("cpu")
    base_params = {n: p.detach().clone() for n, p in model.named_parameters()}
    rng = np.random.default_rng(91)
    corpora, _ = cf.build_frozen_anchor_corpora(
        ["e0", "e1"], [[4, 5, 6, 7], [5, 6, 7, 8]], [[10, 11, 12, 13, 2], [13, 14, 15, 16, 2]],
        [[10, 11, 12, 2], [13, 14, 15, 2]], rng.integers(3, 60, size=1024).tolist(),
        max_seq_len=32, wikitext_problem_stride=32, wikitext_fisher_n_seqs=4,
        wikitext_fisher_prompt_len=4, wikitext_fisher_scored_len=8,
    )
    f_ex, _ = cf.compute_f_exact_tok_fp32(model, adapter, corpora["math_anchor_gen"], (0,), dev, target_tokens=8, seed=1)
    f_sm, _ = cf.compute_f_true_sampled_tok_fp32(model, adapter, corpora["math_anchor_gen"], (0,), dev, target_tokens=8, seed=2)
    fisher = {"math_anchor_gen": {"F_exact_tok": f_ex, "F_true_sampled_tok": f_sm}}
    samples = [s for b in _make_random_batches(n_batches=4, bsz=4, seed=93) for s in b]

    # Uninterrupted reference run (token_budget=72 hits cleanly at step 3 = 12 prompts x 6 tokens!)
    res_ref = ct.run_single_arm_controlled_train(
        arm_spec=ct.ARM_SPECS["off_policy_pos"],
        train_model=model, train_adapter=adapter, eval_model_fp32=model, eval_adapter=adapter,
        base_params_cpu=base_params, arm_samples=samples, corpora=corpora, fisher_by_corpus=fisher,
        probe_layers=(0,), arm_dir=tmp_path / "ref_uninterrupted", config_fingerprint="fp_r2_atomic",
        lr=3e-3, target_radii=(), token_budget=72, pad_token_id=0, train_device=dev, eval_device=dev,
        micro_batch_size=2, grad_accum_steps=2, prompts_per_step=4, warmup_steps=2, max_steps=4,
        k_null=2, n_boot=50, eval_batch_size=2, seed=101,
    )
    assert res_ref["checkpoints"]["fixed_budget"]["saved_at_step"] == 3
    assert res_ref["n_steps_completed"] == 3

    # Simulate interrupted write: `resume_state.pt` is at step 2, while a bogus/ahead `ckpt_fixed_budget.json`
    # sits on disk with `saved_at_step=3` and sentinel corrupted metric (`R_off_math = -9999.0`)!
    crash_dir = tmp_path / "crashed_between_ckpt_and_resume"
    crash_dir.mkdir(parents=True, exist_ok=True)
    for p in model.parameters():
        p.requires_grad_(True)
    model.train()
    opt_s2 = ct.FP32MasterOptimizer(
        model, adapter, optimizer_kind="adamw", weight_decay=0.1, base_master_params=base_params,
    )
    for s_i in range(2):
        step_s = samples[s_i * 4 : (s_i + 1) * 4]
        denom = ct.compute_step_loss_denominator(step_s, "nll")
        opt_s2.zero_grad()
        for mb in (step_s[0:2], step_s[2:4]):
            loss, _ = ct.compute_batch_loss_fp32(model, mb, "nll", pad_token_id=0, device=dev, denom_override=denom)
            loss.backward()
            opt_s2.accumulate_microbatch_grads_fp32()
        opt_s2.clip_and_step(lr=ct.compute_scheduled_lr(3e-3, s_i, warmup_steps=2))

    torch.save(
        {
            "config_fingerprint": "fp_r2_atomic",
            "step": 2,
            "step_idx": 2,
            "prompt_cursor": 8,
            "sample_cursor": 8,
            "tokens_consumed": 48,
            "tokens_seen_including_skipped": 48,
            "prompts_consumed": 8,
            "consumed_prompt_ids": [s.problem_id for s in samples[:8]],
            "fixed_budget_prompt_ids": [],
            "step_prompt_ids": [[s.problem_id for s in samples[0:4]], [s.problem_id for s in samples[4:8]]],
            "refresh_count": 0,
            "n_zero_adv_skipped_steps": 0,
            "n_empty_live_slots_skipped": 0,
            "fixed_budget_captured": False,
            "remaining_targets": [],
            "step_trajectory": [],
            "init_loss_ref": None,
            "live_chunk_slots": [],
            "live_slot_cursor": 0,
            "live_state_dict": None,
            "active_samples": None,
            "opt_state": opt_s2.state_dict_cpu(),
        },
        crash_dir / "resume_state.pt",
    )
    # Write newer-than-resume checkpoint JSON (`saved_at_step=3 > step=2`) with sentinel marker!
    stale_ahead_ckpt = {
        "config_fingerprint": "fp_r2_atomic",
        "saved_at_step": 3,
        "checkpoint_label": "fixed_budget",
        "corrupted_sentinel": True,
        "fp32_primary": {"status": "ok", "headline": {"R_off_math": -9999.0}},
    }
    (crash_dir / "ckpt_fixed_budget.json").write_text(json.dumps(stale_ahead_ckpt), encoding="utf-8")

    # Resume MUST ignore the ahead step-3 shard, replay step 3 cleanly, and overwrite `ckpt_fixed_budget.json`!
    res_rec = ct.run_single_arm_controlled_train(
        arm_spec=ct.ARM_SPECS["off_policy_pos"],
        train_model=model, train_adapter=adapter, eval_model_fp32=model, eval_adapter=adapter,
        base_params_cpu=base_params, arm_samples=samples, corpora=corpora, fisher_by_corpus=fisher,
        probe_layers=(0,), arm_dir=crash_dir, config_fingerprint="fp_r2_atomic",
        lr=3e-3, target_radii=(), token_budget=72, pad_token_id=0, train_device=dev, eval_device=dev,
        micro_batch_size=2, grad_accum_steps=2, prompts_per_step=4, warmup_steps=2, max_steps=4,
        k_null=2, n_boot=50, eval_batch_size=2, resume_state=True, seed=101,
    )
    fb_rec = res_rec["checkpoints"]["fixed_budget"]
    assert "corrupted_sentinel" not in fb_rec
    assert fb_rec["saved_at_step"] == 3
    assert res_rec["n_steps_completed"] == res_ref["n_steps_completed"] == 3
    assert res_rec["final_mlp_frob"] == pytest.approx(res_ref["final_mlp_frob"], rel=1e-5, abs=1e-6)
    assert fb_rec["fp32_primary"]["headline"]["R_off_math"] == pytest.approx(
        res_ref["checkpoints"]["fixed_budget"]["fp32_primary"]["headline"]["R_off_math"], rel=1e-4, abs=1e-6
    )

