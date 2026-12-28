#!/usr/bin/env python3
"""Phase VI — Exp 17F: Goodfire (arXiv:2510.24256) Math vs. Symbolic Logic vs. Open-Book QA
vs. Closed-Book Trivia 0%-MLP Dissociation & Hot-Swappable SwiGLU Carry Cartridge Rescue.

Tests two coupled mechanistic hypotheses across BOTH a Dense 7B Transformer
(``Qwen/Qwen2.5-7B``) and a 30B Sparse MoE (``Qwen/Qwen3-30B-A3B-Base``, reusing exact
verified S3 ``bias_only`` calibration states with ZERO recalibration):

  1. **Goodfire (2510.24256) pushed to 0% MLP + Tropical Carry Boundary (Exp 13B/15A):**
     Across 4 strictly disjoint cognitive regimes (10 zero-overlap multi-token benchmarks):
       - **Pure Symbolic Logic (0% ROM):** ``logic_assoc_copy``, ``logic_sub_cipher``,
         ``logic_syllogism_2hop``, ``logic_boolean_mp``
       - **Open-Book Counterfactual QA (0% ROM):** ``openbook_counterfactual_qa``
       - **Multi-Digit Arithmetic Stratified by Carry Kinks (output-length matched!):**
         ``arith_add2_nocarry`` vs ``arith_add2_carry`` (both 2-digit outputs),
         ``arith_add3_nocarry`` vs ``arith_add3_multicarry`` (both 3-digit outputs),
         and ``arith_mul_1d_table`` (memorized times-table ROM lookup)
       - **Closed-Book Parametric Trivia:** ``trivia_2shot_100`` (``CURATED_ROM_TRIVIA_100``)
     *Prediction:* Under middle-shell 0%-MLP carving, Pure Symbolic Logic and Open-Book QA
     survive near-intact (collapsing only under ``RowShuffle(Attn)``), Closed-Book Trivia
     collapses/erodes sharply, and Arithmetic splits along the Tropical Polytope carry-kink
     boundary (``with_carry`` & ``mul_table`` drop dramatically more than ``no_carry`` & Logic).

  2. **Causal Carry-Cartridge Rescue & Bit-Exact Unplug (Qwen2.5-7B L10..17):**
     Plugs a tiny hot-swappable ``SparseGatedRomCartridge`` (``d_ff=256``, zero-init
     ``down_proj``, scalar trigger gate) into the frozen ``0%``-MLP ``L10..17`` shell,
     trained strictly on 400 disjoint synthetic carry-add & mul-table examples + WikiText-2
     background-silence regularization, then unplugs with bit-exact ``max_abs_logit_diff == 0.0``.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from studies.borrowed_geometry.experiments.exp17b_shell_pivot import (
    QWEN3_30B_REPO,
    S3_REGION,
    TRIVIA_2SHOT_PREFIX,
    _load_model_and_tokenizer,
    _stream_variable_length_sequences,
    is_blank_prediction,
)
from studies.borrowed_geometry.lib.backbones import (
    _ZeroMLP,
    _get_decoder_layers,
    _get_layer_mlp_attr,
    _layer_mlp_expects_tuple,
    evict_hf_model_cache,
)
from studies.borrowed_geometry.lib.exp15c_language_vonneumann import (
    _get_final_norm,
    _get_layer_residual_norms,
    _get_lm_head,
    _param_sha256,
    _temporary_row_shuffle_attention,
)
from studies.borrowed_geometry.lib.exp17_schema import SCHEMA_VERSION, atomic_write_json
from studies.borrowed_geometry.lib.exp17a_physics import is_valid_json, strip_non_json, sync_dir_to_s3
from studies.borrowed_geometry.lib.exp17b_von_neumann import (
    CURATED_ROM_TRIVIA_100,
    DryCausalLM,
    MultiTokenBenchmarkItem,
    SparseGatedRomCartridge,
    _encode_prompt,
    _forward_logits_17b,
    _get_boundary_entry_norm,
    apply_calibration_state,
    cache_intact_teacher_targets,
    calibrate_carved_cpu_task_agnostic,
    extract_5way_bpe_clean_pools,
    install_cartridge_slots,
    load_wikitext_passages,
    make_wikitext_token_chunks,
    sparse_topk_kl_loss,
)

__all__ = [
    "VALID_PHASES",
    "QWEN25_7B_REPO",
    "QWEN3_30B_REPO",
    "BENCHMARK_GROUPS",
    "build_goodfire_benchmark_suite",
    "build_disjoint_carry_cartridge_train_items",
    "score_multitoken_items_in_memory",
    "score_multitoken_items_streaming",
    "calibrate_rmsnorm_only_task_agnostic",
    "train_arithmetic_carry_cartridge",
    "build_parser",
    "main",
]

VALID_PHASES: tuple[str, ...] = ("qwen25_goodfire", "qwen3_30b_goodfire")
QWEN25_7B_REPO = "Qwen/Qwen2.5-7B"

# Fixed zero-overlap 2-shot arithmetic demos (excluded explicitly from BOTH eval & cartridge train!)
_DEMO_ADD2: tuple[tuple[int, int], ...] = ((12, 13), (31, 24))
_DEMO_ADD3: tuple[tuple[int, int], ...] = ((123, 234), (412, 165))
_DEMO_MUL1: tuple[tuple[int, int], ...] = ((6, 7), (4, 9))

_PREFIX_ADD2 = "12 + 13 = 25\n31 + 24 = 55\n"
_PREFIX_ADD3 = "123 + 234 = 357\n412 + 165 = 577\n"
_PREFIX_MUL1 = "6 * 7 = 42\n4 * 9 = 36\n"

BENCHMARK_GROUPS: dict[str, tuple[str, ...]] = {
    "pure_logic": (
        "logic_assoc_copy",
        "logic_sub_cipher",
        "logic_syllogism_2hop",
        "logic_boolean_mp",
    ),
    "open_book_qa": ("openbook_counterfactual_qa",),
    "arith_no_carry": ("arith_add2_nocarry", "arith_add3_nocarry"),
    "arith_with_carry": ("arith_add2_carry", "arith_add3_multicarry"),
    "arith_mul_table": ("arith_mul_1d_table",),
    "closed_book_trivia": ("trivia_2shot_100",),
}

# Saved verified S3 cal_states for Qwen3-30B-A3B (ZERO recalibration!)
QWEN3_CARVE_SPECS: tuple[dict[str, Any], ...] = (
    {"name": "K0_intact", "strip": None, "s3_cal": None, "row_shuffle": False, "stream_k0": True},
    {
        "name": "K16_sym",
        "strip": (16, 31),
        "s3_cal": "s3://pg-lineage-769063704696/results/exp17b_stage0_q3/stage0b_qwen3/cal_state_K16_bias_only.pt",
        "row_shuffle": False,
    },
    {
        "name": "K24_sym",
        "strip": (12, 35),
        "s3_cal": "s3://pg-lineage-769063704696/results/exp17b_stage0_q3/stage0b_qwen3/cal_state_K24_bias_only.pt",
        "row_shuffle": False,
    },
    {
        "name": "K32_sym",
        "strip": (8, 39),
        "s3_cal": "s3://pg-lineage-769063704696/results/exp17b_stage0_q3/stage0b_qwen3/cal_state_K32_bias_only.pt",
        "row_shuffle": False,
    },
    {
        "name": "K40_sym",
        "strip": (4, 43),
        "s3_cal": "s3://pg-lineage-769063704696/results/exp17b_stage0_q3/stage0b_qwen3/cal_state_K40_bias_only.pt",
        "row_shuffle": False,
    },
    {
        "name": "asym_L8_35",
        "strip": (8, 35),
        "s3_cal": "s3://pg-lineage-769063704696/results/exp17b_shell_pivot/asymmetric_carves/cal_state_asym_L8_35_bias_only.pt",
        "row_shuffle": False,
    },
    {
        "name": "asym_L12_39",
        "strip": (12, 39),
        "s3_cal": "s3://pg-lineage-769063704696/results/exp17b_shell_pivot/asymmetric_carves/cal_state_asym_L12_39_bias_only.pt",
        "row_shuffle": False,
    },
    {
        "name": "asym_L4_39",
        "strip": (4, 39),
        "s3_cal": "s3://pg-lineage-769063704696/results/exp17b_shell_pivot/asymmetric_carves/cal_state_asym_L4_39_bias_only.pt",
        "row_shuffle": False,
    },
    {
        "name": "asym_L8_43",
        "strip": (8, 43),
        "s3_cal": "s3://pg-lineage-769063704696/results/exp17b_shell_pivot/asymmetric_carves/cal_state_asym_L8_43_bias_only.pt",
        "row_shuffle": False,
    },
    {
        "name": "row_shuffle_K24",
        "strip": (12, 35),
        "s3_cal": "s3://pg-lineage-769063704696/results/exp17b_stage0_q3/stage0b_qwen3/cal_state_K24_bias_only.pt",
        "row_shuffle": True,
    },
)


def _cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _encode_item_exact(
    tokenizer: Any | None,
    prompt: str,
    target: str,
    *,
    vocab_size: int = 256,
) -> MultiTokenBenchmarkItem:
    """Encode ``(prompt, target)`` guaranteeing exact suffix token alignment for ANY tokenizer."""
    if tokenizer is None:
        # Deterministic byte-hash tokenization for DryCausalLM CPU unit tests
        p_ids = [10 + (b % max(vocab_size - 12, 1)) for b in prompt.encode("utf-8")][-64:]
        t_ids = tuple(10 + (b % max(vocab_size - 12, 1)) for b in target.encode("utf-8"))
        if not p_ids:
            p_ids = [10]
        if not t_ids:
            t_ids = (11,)
        return MultiTokenBenchmarkItem(
            prefix_ids=torch.tensor(p_ids, dtype=torch.long),
            target_ids=t_ids,
            prompt_text=prompt,
            target_text=target,
        )

    p_ids = _encode_prompt(tokenizer, prompt)
    full_ids = _encode_prompt(tokenizer, prompt + target)
    if len(full_ids) > len(p_ids) and full_ids[: len(p_ids)] == p_ids:
        t_ids = tuple(int(x) for x in full_ids[len(p_ids) :])
    else:
        # Fallback if BPE merges across boundary: strip common prefix cleanly
        common = 0
        lim = min(len(p_ids), len(full_ids) - 1)
        while common < lim and p_ids[common] == full_ids[common]:
            common += 1
        p_ids = full_ids[:common] if common > 0 else p_ids
        t_ids = tuple(int(x) for x in full_ids[len(p_ids) :])
        if not t_ids:
            t_ids = (int(full_ids[-1]),)
    return MultiTokenBenchmarkItem(
        prefix_ids=torch.tensor(p_ids, dtype=torch.long),
        target_ids=t_ids,
        prompt_text=prompt,
        target_text=target,
    )


def _count_base10_carries(a: int, b: int) -> int:
    carries = 0
    c = 0
    while a > 0 or b > 0:
        s = (a % 10) + (b % 10) + c
        if s >= 10:
            carries += 1
            c = 1
        else:
            c = 0
        a //= 10
        b //= 10
    return carries


def _sample_arith_pairs(seed: int) -> dict[str, list[tuple[int, int]]]:
    """Deterministically enumerate & sample disjoint 2-digit, 3-digit, and 1-digit arithmetic pools."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed))

    def _pick(cands: list[tuple[int, int]], k: int) -> list[tuple[int, int]]:
        perm = torch.randperm(len(cands), generator=gen).tolist()
        return [cands[i] for i in perm[:k]]

    demo2 = set(_DEMO_ADD2)
    demo3 = set(_DEMO_ADD3)
    demom = set(_DEMO_MUL1)

    add2_nc = [
        (a, b)
        for a in range(11, 89)
        for b in range(11, 89)
        if (a, b) not in demo2 and (a + b) <= 99 and _count_base10_carries(a, b) == 0
    ]
    add2_c = [
        (a, b)
        for a in range(15, 85)
        for b in range(15, 85)
        if (a, b) not in demo2 and (a + b) <= 99 and _count_base10_carries(a, b) == 1
    ]
    add3_nc = [
        (a, b)
        for a in range(111, 888, 3)
        for b in range(111, 888, 3)
        if (a, b) not in demo3 and (a + b) <= 999 and _count_base10_carries(a, b) == 0
    ]
    add3_mc = [
        (a, b)
        for a in range(155, 799, 3)
        for b in range(155, 799, 3)
        if (a, b) not in demo3 and (a + b) <= 999 and _count_base10_carries(a, b) >= 2
    ]
    mul1 = [
        (a, b)
        for a in range(2, 10)
        for b in range(2, 10)
        if (a, b) not in demom
    ]

    return {
        "arith_add2_nocarry": _pick(add2_nc, 50),
        "arith_add2_carry": _pick(add2_c, 50),
        "arith_add3_nocarry": _pick(add3_nc, 50),
        "arith_add3_multicarry": _pick(add3_mc, 50),
        "arith_mul_1d_table": _pick(mul1, 50),
    }


def build_goodfire_benchmark_suite(
    tokenizer: Any | None,
    vocab_size: int,
    *,
    n_logic: int = 48,
    n_openbook: int = 60,
    n_arith: int = 50,
    n_trivia: int = 100,
    seed: int = 17600,
) -> dict[str, Any]:
    """Build all 10 zero-overlap multi-token benchmarks across the 4 Goodfire regimes."""
    pools = extract_5way_bpe_clean_pools(
        tokenizer,
        vocab_size,
        n_cal=48,
        n_eval=96,
        n_world=64,
        seed=seed,
    )
    cal_words = [w for w, _ in pools["cal_pool"]]
    eval_words = [w for w, _ in pools["eval_pool"]]
    e1_words = [w for w, _ in pools["world_E1"]]
    e2_words = [w for w, _ in pools["world_E2"]]
    e3_words = [w for w, _ in pools["world_E3"]]
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 17)

    def _sample_words(pool: list[str], k: int) -> list[str]:
        perm = torch.randperm(len(pool), generator=gen).tolist()
        return [pool[i % len(pool)] for i in perm[:k]]

    # 1a) logic_assoc_copy (demos from cal_pool, eval from eval_pool -> strictly disjoint)
    d_c = cal_words[:16]
    assoc_demo = (
        f"Map: {d_c[0]} -> {d_c[1]}, {d_c[2]} -> {d_c[3]}, {d_c[4]} -> {d_c[5]}.\n"
        f"Query: {d_c[2]} -> {d_c[3]}\n"
        f"Map: {d_c[6]} -> {d_c[7]}, {d_c[8]} -> {d_c[9]}, {d_c[10]} -> {d_c[11]}.\n"
        f"Query: {d_c[10]} -> {d_c[11]}\n"
    )
    logic_assoc_items: list[MultiTokenBenchmarkItem] = []
    for _ in range(int(n_logic)):
        ws = _sample_words(eval_words, 10)
        pairs = [(ws[2 * i], ws[2 * i + 1]) for i in range(5)]
        qi = int(torch.randint(0, 5, (1,), generator=gen).item())
        p_str = ", ".join(f"{k} -> {v}" for k, v in pairs)
        prompt = assoc_demo + f"Map: {p_str}.\nQuery: {pairs[qi][0]} ->"
        logic_assoc_items.append(_encode_item_exact(tokenizer, prompt, " " + pairs[qi][1], vocab_size=vocab_size))

    # 1b) logic_sub_cipher (2-shot word substitution rule application)
    cipher_demo = (
        f"Cipher: {d_c[0]} => {d_c[1]}, {d_c[2]} => {d_c[3]}, {d_c[4]} => {d_c[5]}.\n"
        f"Encode: {d_c[4]} {d_c[0]} => {d_c[5]} {d_c[1]}\n"
        f"Cipher: {d_c[6]} => {d_c[7]}, {d_c[8]} => {d_c[9]}, {d_c[10]} => {d_c[11]}.\n"
        f"Encode: {d_c[8]} {d_c[6]} => {d_c[9]} {d_c[7]}\n"
    )
    logic_cipher_items: list[MultiTokenBenchmarkItem] = []
    for _ in range(int(n_logic)):
        ws = _sample_words(eval_words, 8)
        pairs = [(ws[2 * i], ws[2 * i + 1]) for i in range(4)]
        idx = torch.randperm(4, generator=gen).tolist()[:2]
        c_str = ", ".join(f"{k} => {v}" for k, v in pairs)
        prompt = (
            cipher_demo
            + f"Cipher: {c_str}.\n"
            + f"Encode: {pairs[idx[0]][0]} {pairs[idx[1]][0]} => {pairs[idx[0]][1]}"
        )
        logic_cipher_items.append(
            _encode_item_exact(tokenizer, prompt, " " + pairs[idx[1]][1], vocab_size=vocab_size)
        )

    # 1c) logic_syllogism_2hop (2-hop transitive deduction strictly in context)
    syl_demo = (
        f"Facts: {d_c[0]} connects to {d_c[1]}. {d_c[2]} connects to {d_c[3]}. {d_c[1]} connects to {d_c[4]}.\n"
        f"Question: Starting at {d_c[0]}, two steps lead to {d_c[4]}.\n"
        f"Facts: {d_c[5]} connects to {d_c[6]}. {d_c[6]} connects to {d_c[7]}. {d_c[8]} connects to {d_c[9]}.\n"
        f"Question: Starting at {d_c[5]}, two steps lead to {d_c[7]}.\n"
    )
    logic_syl_items: list[MultiTokenBenchmarkItem] = []
    for _ in range(int(n_logic)):
        ws = _sample_words(eval_words, 7)
        a, b, c, d1, d2, d3, d4 = ws
        facts = [
            f"{a} connects to {b}.",
            f"{d1} connects to {d2}.",
            f"{b} connects to {c}.",
            f"{d3} connects to {d4}.",
        ]
        order = torch.randperm(4, generator=gen).tolist()
        f_str = " ".join(facts[i] for i in order)
        prompt = syl_demo + f"Facts: {f_str}\nQuestion: Starting at {a}, two steps lead to"
        logic_syl_items.append(_encode_item_exact(tokenizer, prompt, " " + c, vocab_size=vocab_size))

    # 1d) logic_boolean_mp (balanced 50/50 Modus Ponens / Negated Premise contradiction check)
    bool_demo = (
        f"Rule: If {d_c[0]} is active, then {d_c[1]} is active. Fact: {d_c[0]} is active.\n"
        f"Question: Is {d_c[1]} active? Answer: Yes\n"
        f"Rule: If {d_c[2]} is active, then {d_c[3]} is active. Fact: {d_c[3]} is not active.\n"
        f"Question: Is {d_c[2]} active? Answer: No\n"
    )
    logic_bool_items: list[MultiTokenBenchmarkItem] = []
    for i in range(int(n_logic)):
        ws = _sample_words(eval_words, 4)
        a, b, dist1, dist2 = ws
        if i % 2 == 0:
            prompt = (
                bool_demo
                + f"Rule: If {a} is active, then {b} is active. If {dist1} is active, then {dist2} is active. "
                + f"Fact: {a} is active.\nQuestion: Is {b} active? Answer:"
            )
            ans = " Yes"
        else:
            prompt = (
                bool_demo
                + f"Rule: If {a} is active, then {b} is active. If {dist1} is active, then {dist2} is active. "
                + f"Fact: {b} is not active.\nQuestion: Is {a} active? Answer:"
            )
            ans = " No"
        logic_bool_items.append(_encode_item_exact(tokenizer, prompt, ans, vocab_size=vocab_size))

    # 2) Open-Book Counterfactual QA (novel counterfactual passage retrieval with distractors)
    ob_demo = (
        f"Passage: In the northern ledger, the capital of {d_c[0]} is {d_c[1]}, "
        f"while the port of {d_c[2]} is {d_c[3]}.\n"
        f"Question: What is the capital of {d_c[0]}?\nAnswer: {d_c[1]}\n\n"
        f"Passage: According to the studio log, the inventor of the {d_c[4]} was {d_c[5]}, "
        f"assisted by {d_c[6]}.\n"
        f"Question: Who invented the {d_c[4]}?\nAnswer: {d_c[5]}\n\n"
    )
    openbook_items: list[MultiTokenBenchmarkItem] = []
    ob_pool = eval_words + e1_words + e2_words + e3_words
    for i in range(int(n_openbook)):
        ws = _sample_words(ob_pool, 6)
        s1, v1, s2, v2, s3, v3 = ws
        kind = i % 3
        if kind == 0:
            prompt = (
                ob_demo
                + f"Passage: In the archive, the capital of {s1} is {v1}, the capital of {s2} is {v2}, "
                + f"and the river of {s3} is {v3}.\nQuestion: What is the capital of {s1}?\nAnswer:"
            )
            ans = " " + v1
        elif kind == 1:
            prompt = (
                ob_demo
                + f"Passage: Records show that the inventor of the {s1} was {v1}, "
                + f"whereas the founder of {s2} was {v2} and the patron of {s3} was {v3}.\n"
                + f"Question: Who invented the {s1}?\nAnswer:"
            )
            ans = " " + v1
        else:
            prompt = (
                ob_demo
                + f"Passage: Security codes assign {v2} to {s2}, {v1} to {s1}, and {v3} to {s3}.\n"
                + f"Question: What code is assigned to {s1}?\nAnswer:"
            )
            ans = " " + v1
        openbook_items.append(_encode_item_exact(tokenizer, prompt, ans, vocab_size=vocab_size))

    # 3) Multi-digit Arithmetic stratified by base-10 carry kinks (output-length matched!)
    arith_pairs = _sample_arith_pairs(seed + 101)
    arith_items: dict[str, list[MultiTokenBenchmarkItem]] = {}
    for bname, pairs in arith_pairs.items():
        pairs_lim = pairs[: int(n_arith)]
        items: list[MultiTokenBenchmarkItem] = []
        for a, b in pairs_lim:
            if bname.startswith("arith_add2"):
                prompt = _PREFIX_ADD2 + f"{a} + {b} ="
                ans = f" {a + b}"
            elif bname.startswith("arith_add3"):
                prompt = _PREFIX_ADD3 + f"{a} + {b} ="
                ans = f" {a + b}"
            else:
                prompt = _PREFIX_MUL1 + f"{a} * {b} ="
                ans = f" {a * b}"
            items.append(_encode_item_exact(tokenizer, prompt, ans, vocab_size=vocab_size))
        arith_items[bname] = items

    # 4) Closed-Book Parametric Trivia (CURATED_ROM_TRIVIA_100, exact zero-overlap 2-shot)
    trivia_items: list[MultiTokenBenchmarkItem] = []
    for raw_p, raw_a in CURATED_ROM_TRIVIA_100[: int(n_trivia)]:
        prompt = TRIVIA_2SHOT_PREFIX + raw_p
        trivia_items.append(_encode_item_exact(tokenizer, prompt, raw_a, vocab_size=vocab_size))

    benchmarks: dict[str, list[MultiTokenBenchmarkItem]] = {
        "logic_assoc_copy": logic_assoc_items,
        "logic_sub_cipher": logic_cipher_items,
        "logic_syllogism_2hop": logic_syl_items,
        "logic_boolean_mp": logic_bool_items,
        "openbook_counterfactual_qa": openbook_items,
        **arith_items,
        "trivia_2shot_100": trivia_items,
    }
    return {
        "benchmarks": benchmarks,
        "arith_eval_pairs": {k: v[: int(n_arith)] for k, v in arith_pairs.items()},
        "pools_meta": {
            "cal": len(cal_words),
            "eval": len(eval_words),
            "bpe_verified": bool(pools["bpe_verified"]),
        },
    }


def build_disjoint_carry_cartridge_train_items(
    tokenizer: Any | None,
    vocab_size: int,
    eval_arith_pairs: dict[str, list[tuple[int, int]]],
    *,
    n_add2_carry: int = 160,
    n_add3_multicarry: int = 160,
    n_add2_nocarry: int = 80,
    seed: int = 17699,
) -> list[MultiTokenBenchmarkItem]:
    """Build strictly disjoint arithmetic training items for the hot-swappable SwiGLU Carry Cartridge.

    Guarantees ZERO pair overlap with demos AND ZERO pair overlap with all 250 eval items!
    Note: deliberately excludes ``arith_mul_1d_table`` pairs from training OR keeps eval
    pairs disjoint so we test genuine carry-algorithm generalization on unseen pairs!
    """
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    forbidden_add2 = set(_DEMO_ADD2) | set(eval_arith_pairs.get("arith_add2_nocarry", [])) | set(
        eval_arith_pairs.get("arith_add2_carry", [])
    )
    forbidden_add3 = set(_DEMO_ADD3) | set(eval_arith_pairs.get("arith_add3_nocarry", [])) | set(
        eval_arith_pairs.get("arith_add3_multicarry", [])
    )

    def _pick(cands: list[tuple[int, int]], k: int) -> list[tuple[int, int]]:
        perm = torch.randperm(len(cands), generator=gen).tolist()
        return [cands[i] for i in perm[:k]]

    c_add2_c = [
        (a, b)
        for a in range(15, 85)
        for b in range(15, 85)
        if (a, b) not in forbidden_add2 and (a + b) <= 99 and _count_base10_carries(a, b) == 1
    ]
    c_add2_nc = [
        (a, b)
        for a in range(11, 89)
        for b in range(11, 89)
        if (a, b) not in forbidden_add2 and (a + b) <= 99 and _count_base10_carries(a, b) == 0
    ]
    c_add3_mc = [
        (a, b)
        for a in range(155, 799, 2)
        for b in range(155, 799, 2)
        if (a, b) not in forbidden_add3 and (a + b) <= 999 and _count_base10_carries(a, b) >= 2
    ]

    items: list[MultiTokenBenchmarkItem] = []
    for a, b in _pick(c_add2_c, int(n_add2_carry)):
        assert (a, b) not in forbidden_add2
        items.append(_encode_item_exact(tokenizer, _PREFIX_ADD2 + f"{a} + {b} =", f" {a + b}", vocab_size=vocab_size))
    for a, b in _pick(c_add2_nc, int(n_add2_nocarry)):
        assert (a, b) not in forbidden_add2
        items.append(_encode_item_exact(tokenizer, _PREFIX_ADD2 + f"{a} + {b} =", f" {a + b}", vocab_size=vocab_size))
    for a, b in _pick(c_add3_mc, int(n_add3_multicarry)):
        assert (a, b) not in forbidden_add3
        items.append(_encode_item_exact(tokenizer, _PREFIX_ADD3 + f"{a} + {b} =", f" {a + b}", vocab_size=vocab_size))
    return items


def _summarize_regime_scores(per_bench: dict[str, dict[str, Any]]) -> dict[str, float]:
    out: dict[str, float] = {}
    for gname, keys in BENCHMARK_GROUPS.items():
        vals = [float(per_bench[k]["exact_match"]) for k in keys if k in per_bench]
        if vals:
            out[gname] = float(statistics.mean(vals))
    if "arith_no_carry" in out and "arith_with_carry" in out:
        out["carry_penalty_pp"] = float((out["arith_no_carry"] - out["arith_with_carry"]) * 100.0)
    if "pure_logic" in out and "arith_with_carry" in out:
        out["logic_minus_carry_pp"] = float((out["pure_logic"] - out["arith_with_carry"]) * 100.0)
    return out


def _score_item_logits(
    logits_tail: Tensor,
    target_ids: tuple[int, ...],
    tokenizer: Any | None,
) -> tuple[bool, bool, float, bool]:
    """Score exact multi-token teacher-forced greedy match on ``logits_tail [M, V]``."""
    M = len(target_ids)
    assert logits_tail.shape[0] == M
    lp = F.log_softmax(logits_tail.float(), dim=-1)
    preds = logits_tail.argmax(dim=-1).tolist()
    exact = all(int(preds[j]) == int(target_ids[j]) for j in range(M))
    first_ok = int(preds[0]) == int(target_ids[0])
    mean_lp = sum(float(lp[j, int(target_ids[j])].item()) for j in range(M)) / float(max(M, 1))
    is_blank = bool(is_blank_prediction(tokenizer, int(preds[0]))) if tokenizer is not None else False
    return exact, first_ok, mean_lp, is_blank


@torch.no_grad()
def score_multitoken_items_in_memory(
    hf_model: nn.Module,
    benchmarks: dict[str, list[MultiTokenBenchmarkItem]],
    tokenizer: Any | None,
    *,
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate all 10 multi-token benchmarks in VRAM."""
    was_training = hf_model.training
    hf_model.eval()
    per_bench: dict[str, dict[str, Any]] = {}
    try:
        for bname, items in benchmarks.items():
            n_exact = 0
            n_first = 0
            n_blank = 0
            lps: list[float] = []
            for it in items:
                M = len(it.target_ids)
                if M > 1:
                    seq = torch.cat(
                        [it.prefix_ids, torch.tensor(it.target_ids[:-1], dtype=torch.long)], dim=0
                    )
                else:
                    seq = it.prefix_ids
                inp = seq.unsqueeze(0).to(device=device, dtype=torch.long)
                logits_tail = _forward_logits_17b(hf_model, inp, logits_to_keep=M)[0]  # [M, V]
                exact, first_ok, mean_lp, is_blank = _score_item_logits(logits_tail, it.target_ids, tokenizer)
                n_exact += int(exact)
                n_first += int(first_ok)
                n_blank += int(is_blank)
                lps.append(mean_lp)
            n = max(len(items), 1)
            per_bench[bname] = {
                "n": len(items),
                "exact_match": float(n_exact / n),
                "first_tok_acc": float(n_first / n),
                "mean_tok_logprob": float(statistics.mean(lps)) if lps else 0.0,
                "blank_token_rate": float(n_blank / n),
            }
    finally:
        if was_training:
            hf_model.train()
    return {
        "per_benchmark": per_bench,
        "regime_summary": _summarize_regime_scores(per_bench),
    }


@torch.no_grad()
def score_multitoken_items_streaming(
    model_or_path: nn.Module | str | Path,
    benchmarks: dict[str, list[MultiTokenBenchmarkItem]],
    tokenizer: Any | None,
    *,
    device: torch.device,
    compute_dtype: torch.dtype,
    cal_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate all 10 multi-token benchmarks layer-by-layer (<4 GB peak VRAM on 30B-A3B K=0!)."""
    flat_meta: list[tuple[str, MultiTokenBenchmarkItem]] = []
    flat_seqs: list[Tensor] = []
    for bname, items in benchmarks.items():
        for it in items:
            M = len(it.target_ids)
            if M > 1:
                seq = torch.cat([it.prefix_ids, torch.tensor(it.target_ids[:-1], dtype=torch.long)], dim=0)
            else:
                seq = it.prefix_ids
            flat_meta.append((bname, it))
            flat_seqs.append(seq)

    hidden_list, final_norm, lm_head, _ = _stream_variable_length_sequences(
        model_or_path,
        flat_seqs,
        device=device,
        compute_dtype=compute_dtype,
        cal_state=cal_state,
    )
    per_bench_counts: dict[str, dict[str, Any]] = {
        b: {"n": 0, "exact": 0, "first": 0, "blank": 0, "lps": []} for b in benchmarks
    }
    try:
        lm_dtype = next(lm_head.parameters()).dtype
        for (bname, it), h_cpu in zip(flat_meta, hidden_list):
            M = len(it.target_ids)
            h_tail = h_cpu[0, -M:, :].to(device=device, dtype=lm_dtype)  # [M, H]
            if final_norm is not None:
                h_tail = final_norm(h_tail)
            logits_tail = lm_head(h_tail)  # [M, V]
            exact, first_ok, mean_lp, is_blank = _score_item_logits(logits_tail, it.target_ids, tokenizer)
            rec = per_bench_counts[bname]
            rec["n"] += 1
            rec["exact"] += int(exact)
            rec["first"] += int(first_ok)
            rec["blank"] += int(is_blank)
            rec["lps"].append(mean_lp)
    finally:
        if not isinstance(model_or_path, nn.Module):
            del final_norm, lm_head
            _cleanup_cuda()

    per_bench: dict[str, dict[str, Any]] = {}
    for bname, rec in per_bench_counts.items():
        n = max(rec["n"], 1)
        per_bench[bname] = {
            "n": int(rec["n"]),
            "exact_match": float(rec["exact"] / n),
            "first_tok_acc": float(rec["first"] / n),
            "mean_tok_logprob": float(statistics.mean(rec["lps"])) if rec["lps"] else 0.0,
            "blank_token_rate": float(rec["blank"] / n),
        }
    return {
        "per_benchmark": per_bench,
        "regime_summary": _summarize_regime_scores(per_bench),
    }


def calibrate_rmsnorm_only_task_agnostic(
    hf_model: nn.Module,
    teacher_cache: dict[str, Any],
    *,
    strip_layer_range: tuple[int, int],
    steps: int = 200,
    batch_size: int = 4,
    lr: float = 3e-3,
    device: torch.device,
    seed: int = 17642,
) -> dict[str, Any]:
    """Rung-1 task-agnostic WikiText-2 calibration: trains ONLY carved/boundary/final RMSNorm gains (~0.001% params!)."""
    layers = _get_decoder_layers(hf_model)
    l_start, l_end = int(strip_layer_range[0]), int(strip_layer_range[1])

    for p in hf_model.parameters():
        p.requires_grad_(False)

    trainable_norms: list[nn.Parameter] = []
    seen_ids: set[int] = set()
    for li in range(l_start, l_end + 1):
        for nmod in _get_layer_residual_norms(layers[li]):
            for p in nmod.parameters():
                if id(p) not in seen_ids:
                    p.requires_grad_(True)
                    trainable_norms.append(p)
                    seen_ids.add(id(p))
    if l_end + 1 < len(layers):
        bn = _get_boundary_entry_norm(layers[l_end + 1])
        if bn is not None:
            for p in bn.parameters():
                if id(p) not in seen_ids:
                    p.requires_grad_(True)
                    trainable_norms.append(p)
                    seen_ids.add(id(p))
    fn = _get_final_norm(hf_model)
    if fn is not None:
        for p in fn.parameters():
            if id(p) not in seen_ids:
                p.requires_grad_(True)
                trainable_norms.append(p)
                seen_ids.add(id(p))

    frozen_before = _param_sha256([p for p in hf_model.parameters() if not p.requires_grad])
    n_trainable = sum(p.numel() for p in trainable_norms)
    n_total = sum(p.numel() for p in hf_model.parameters())

    # fp32 master copies for bf16 RMSNorms
    masters = [p.detach().float().clone().requires_grad_(True) for p in trainable_norms]
    opt = torch.optim.AdamW(masters, lr=float(lr), weight_decay=0.0)

    cache_dir = Path(teacher_cache["out_dir"])
    input_ids_all = torch.load(cache_dir / teacher_cache["input_ids_path"], map_location="cpu", weights_only=True)
    sp = torch.load(cache_dir / teacher_cache["sparse_logits_path"], map_location="cpu", weights_only=True)
    topk_ids_all = sp["topk_ids"]
    topk_lp_all = sp["topk_logprobs"]
    tail_all = sp["tail_prob"]

    N = int(input_ids_all.shape[0])
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    hf_model.eval()
    last_loss = 0.0
    for step in range(1, int(steps) + 1):
        prog = float(step - 1) / float(max(steps - 1, 1))
        cur_lr = 3e-4 + 0.5 * (float(lr) - 3e-4) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        idx = torch.randint(0, N, (min(int(batch_size), N),), generator=gen)
        inp = input_ids_all[idx].to(device=device, dtype=torch.long)
        tk_ids = topk_ids_all[idx].to(device=device)
        tk_lp = topk_lp_all[idx].to(device=device)
        tail_p = tail_all[idx].to(device=device)

        opt.zero_grad(set_to_none=True)
        for p in trainable_norms:
            p.grad = None
        logits = _forward_logits_17b(hf_model, inp)
        kl = sparse_topk_kl_loss(logits, tk_ids, tk_lp, tail_p)
        ce = F.cross_entropy(logits[:, :-1, :].float().reshape(-1, logits.shape[-1]), inp[:, 1:].reshape(-1))
        loss = kl + 0.2 * ce
        loss.backward()
        for m, p in zip(masters, trainable_norms):
            m.grad = p.grad.detach().float() if p.grad is not None else torch.zeros_like(m)
        torch.nn.utils.clip_grad_norm_(masters, 1.0)
        opt.step()
        with torch.no_grad():
            for m, p in zip(masters, trainable_norms):
                p.data.copy_(m.data.to(dtype=p.dtype))
        last_loss = float(loss.item())

    for p in hf_model.parameters():
        p.requires_grad_(False)
    frozen_after = _param_sha256([p for p in hf_model.parameters() if not p.requires_grad and p not in set(trainable_norms)])
    # Compare exact non-trainable subset
    assert frozen_before == _param_sha256([p for p in hf_model.parameters() if id(p) not in seen_ids])
    return {
        "n_trainable_params": int(n_trainable),
        "trainable_pct": float(100.0 * n_trainable / max(n_total, 1)),
        "final_loss": float(last_loss),
        "steps": int(steps),
    }


def train_arithmetic_carry_cartridge(
    hf_model: nn.Module,
    slots: dict[int, Any],
    train_items: list[MultiTokenBenchmarkItem],
    bg_chunks: Tensor,
    *,
    d_ff: int = 256,
    steps: int = 240,
    batch_size: int = 8,
    lr: float = 2e-3,
    device: torch.device,
    seed: int = 17688,
) -> dict[str, Any]:
    """Train a hot-swappable ``SparseGatedRomCartridge`` strictly on disjoint carry-arithmetic items
    + WikiText-2 background-silence regularizer, keeping 100% of CPU weights frozen!
    """
    for p in hf_model.parameters():
        p.requires_grad_(False)
    frozen_before = _param_sha256(list(hf_model.parameters()))

    hidden_size = int(getattr(hf_model.config, "hidden_size", 48))
    carts: dict[int, SparseGatedRomCartridge] = {}
    cart_params: list[nn.Parameter] = []
    for li, slot in slots.items():
        cart = SparseGatedRomCartridge(hidden_size, d_ff=int(d_ff), gate_init_bias=-2.5).to(device=device)
        slot.plug_in("arith_carry", cart)
        carts[li] = cart
        cart_params.extend(list(cart.parameters()))

    n_cart_params = sum(p.numel() for p in cart_params)
    opt = torch.optim.AdamW(cart_params, lr=float(lr), weight_decay=0.01)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    hf_model.eval()
    for c in carts.values():
        c.train()
        c.set_capture_stats(True)

    # Pre-cache unplugged background logits on a tiny WikiText slice for silence regularization
    n_bg = min(int(bg_chunks.shape[0]), 16)
    bg_x = bg_chunks[:n_bg, : min(int(bg_chunks.shape[1]), 64)].to(device=device, dtype=torch.long)
    with torch.no_grad():
        for slot in slots.values():
            slot.unplug("arith_carry")
        bg_base_logits = _forward_logits_17b(hf_model, bg_x).detach().float()
        for li, slot in slots.items():
            slot.plug_in("arith_carry", carts[li])

    last_ce = 0.0
    last_bg = 0.0
    for step in range(1, int(steps) + 1):
        prog = float(step - 1) / float(max(steps - 1, 1))
        cur_lr = float(lr) * (0.1 + 0.45 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        opt.zero_grad(set_to_none=True)
        # Arithmetic CE loss over mini-batch of exact multi-token completions
        ce_sum = torch.zeros((), device=device, dtype=torch.float32)
        b_idx = torch.randint(0, len(train_items), (min(int(batch_size), len(train_items)),), generator=gen).tolist()
        for ii in b_idx:
            it = train_items[ii]
            M = len(it.target_ids)
            seq = (
                torch.cat([it.prefix_ids, torch.tensor(it.target_ids[:-1], dtype=torch.long)], dim=0)
                if M > 1
                else it.prefix_ids
            )
            inp = seq.unsqueeze(0).to(device=device, dtype=torch.long)
            tgt = torch.tensor(it.target_ids, dtype=torch.long, device=device)
            logits_tail = _forward_logits_17b(hf_model, inp, logits_to_keep=M)[0].float()
            ce_sum = ce_sum + F.cross_entropy(logits_tail, tgt)
        loss_ce = ce_sum / float(max(len(b_idx), 1))

        # Background silence KL on WikiText-2 (every 2 steps)
        if step % 2 == 0 and n_bg > 0:
            bi = int(torch.randint(0, n_bg, (1,), generator=gen).item())
            cur_bg = _forward_logits_17b(hf_model, bg_x[bi : bi + 1]).float().reshape(-1, bg_base_logits.shape[-1])
            ref_bg = bg_base_logits[bi : bi + 1].reshape(-1, bg_base_logits.shape[-1])
            p_ref = F.softmax(ref_bg, dim=-1)
            loss_bg = F.kl_div(F.log_softmax(cur_bg, dim=-1), p_ref, reduction="batchmean")
            gate_terms = [c.last_gate.mean() for c in carts.values() if c.last_gate is not None]
            gate_pen = (sum(gate_terms) / float(len(gate_terms))) if gate_terms else torch.zeros((), device=device)
            loss = loss_ce + 0.5 * loss_bg + 0.1 * gate_pen
            last_bg = float(loss_bg.item())
        else:
            loss = loss_ce

        loss.backward()
        torch.nn.utils.clip_grad_norm_(cart_params, 1.0)
        opt.step()
        last_ce = float(loss_ce.item())
        if step == 1 or step % 60 == 0 or step == steps:
            print(f"[Exp17F CarryCart] step {step}/{steps} arith_ce={last_ce:.4f} bg_kl={last_bg:.4f}", flush=True)

    for c in carts.values():
        c.set_capture_stats(False)
        c.eval()
        for p in c.parameters():
            p.requires_grad_(False)

    # Verify 100% CPU weights remained bit-identical
    for slot in slots.values():
        slot.unplug("arith_carry")
    frozen_after = _param_sha256(list(hf_model.parameters()))
    assert frozen_before == frozen_after, "CPU weights mutated during carry cartridge training!"
    for li, slot in slots.items():
        slot.plug_in("arith_carry", carts[li])

    return {
        "n_cartridge_params": int(n_cart_params),
        "d_ff": int(d_ff),
        "n_slot_layers": len(slots),
        "n_train_items": len(train_items),
        "steps": int(steps),
        "final_arith_ce": float(last_ce),
        "final_bg_kl": float(last_bg),
    }


def _pull_s3_file(s3_uri: str, dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and dst.stat().st_size > 0:
        return dst
    cmd = ["aws", "s3", "cp", s3_uri, str(dst), "--region", S3_REGION]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Failed aws s3 cp {s3_uri} -> {dst}: {res.stderr.strip()}")
    return dst


def run_qwen25_goodfire(
    out_dir: Path,
    *,
    device: torch.device,
    dtype: torch.dtype,
    s3_sync_prefix: str | None,
    dry: bool,
    resume: bool,
    no_evict: bool,
    seed: int,
) -> dict[str, Any]:
    out_json = out_dir / "qwen25_goodfire.json"
    if resume and is_valid_json(out_json):
        print("[Exp17F] Skipping completed qwen25_goodfire (--resume)", flush=True)
        return json.loads(out_json.read_text(encoding="utf-8"))

    t0 = time.time()
    n_layers_dry = 6
    strip_range = (2, 3) if dry else (10, 17)

    # 1) Load intact model & build benchmark suite + WikiText-2 teacher cache
    model, tokenizer, _ = _load_model_and_tokenizer(
        QWEN25_7B_REPO, strip_layer_range=None, device=device, dtype=dtype, dry=dry, seed=seed, dry_n_layers=n_layers_dry
    )
    vocab_size = int(getattr(model.config, "vocab_size", 256))
    suite = build_goodfire_benchmark_suite(
        tokenizer,
        vocab_size,
        n_logic=4 if dry else 48,
        n_openbook=4 if dry else 60,
        n_arith=4 if dry else 50,
        n_trivia=6 if dry else 100,
        seed=seed + 100,
    )
    benchmarks = suite["benchmarks"]
    results: dict[str, Any] = {}

    print("[Exp17F Qwen2.5-7B] Evaluating intact ...", flush=True)
    results["intact"] = score_multitoken_items_in_memory(model, benchmarks, tokenizer, device=device)

    # Cache WikiText-2 teacher targets for task-agnostic Rung-1 & Rung-2 calibration
    passages = load_wikitext_passages()[:256]
    wt_chunks = make_wikitext_token_chunks(
        passages, tokenizer, vocab_size=vocab_size, n_chunks=8 if dry else 128, seq_len=32 if dry else 128, seed=seed + 150
    )
    tcache_dir = out_dir / "_tmp_qwen25_teacher_cache"
    tcache = cache_intact_teacher_targets(
        model,
        wt_chunks,
        exit_layers=[strip_range[1]],
        out_dir=tcache_dir,
        top_k=32 if dry else 128,
        batch_size=2 if dry else 4,
        device=device,
    )
    del model
    _cleanup_cuda()

    # 2) Load carved L10..17 0%-MLP model -> Raw, Rung 1 (RMSNorm), Rung 2 (Bias), Carry Cartridge, Unplug, RowShuffle
    model, _, _ = _load_model_and_tokenizer(
        QWEN25_7B_REPO, strip_layer_range=strip_range, device=device, dtype=dtype, dry=dry, seed=seed, dry_n_layers=n_layers_dry
    )
    print(f"[Exp17F Qwen2.5-7B] Evaluating L{strip_range[0]}..{strip_range[1]} 0%-MLP raw ...", flush=True)
    results["L10_17_raw"] = score_multitoken_items_in_memory(model, benchmarks, tokenizer, device=device)

    print("[Exp17F Qwen2.5-7B] Running Rung-1 (0.001% RMSNorm-only task-agnostic WikiText-2 cal) ...", flush=True)
    r1_meta = calibrate_rmsnorm_only_task_agnostic(
        model,
        tcache,
        strip_layer_range=strip_range,
        steps=4 if dry else 180,
        batch_size=2 if dry else 4,
        lr=3e-3,
        device=device,
        seed=seed + 201,
    )
    results["L10_17_rung1_rmsnorm"] = {
        "cal_meta": r1_meta,
        **score_multitoken_items_in_memory(model, benchmarks, tokenizer, device=device),
    }

    # Reload clean carved model for Rung 2 (bias_only) + Carry Cartridge + Unplug + RowShuffle
    del model
    _cleanup_cuda()
    model, _, _ = _load_model_and_tokenizer(
        QWEN25_7B_REPO, strip_layer_range=strip_range, device=device, dtype=dtype, dry=dry, seed=seed, dry_n_layers=n_layers_dry
    )
    print("[Exp17F Qwen2.5-7B] Running Rung-2 (bias_only task-agnostic WikiText-2 cal) ...", flush=True)
    _, r2_meta = calibrate_carved_cpu_task_agnostic(
        model,
        tcache,
        strip_layer_range=strip_range,
        cal_mode="bias_only",
        steps=4 if dry else 200,
        batch_size=2 if dry else 4,
        micro_batch=2,
        lr=3e-3,
        device=device,
        seed=seed + 301,
    )
    results["L10_17_rung2_bias"] = {
        "cal_meta": r2_meta,
        **score_multitoken_items_in_memory(model, benchmarks, tokenizer, device=device),
    }

    # Reference logits BEFORE plugging carry cartridge for exact 0.0 unplug verification
    probe_seq = benchmarks["arith_add3_multicarry"][0].prefix_ids.unsqueeze(0).to(device=device, dtype=torch.long)
    with torch.no_grad():
        logits_before_plug = _forward_logits_17b(model, probe_seq, logits_to_keep=1).detach().clone()

    # 3) Plug & train hot-swappable SwiGLU Carry Cartridge strictly on disjoint synthetic carry items
    slot_layers = list(range(strip_range[0], strip_range[1] + 1))
    slots = install_cartridge_slots(model, slot_layers)
    cart_train_items = build_disjoint_carry_cartridge_train_items(
        tokenizer,
        vocab_size,
        suite["arith_eval_pairs"],
        n_add2_carry=6 if dry else 160,
        n_add3_multicarry=6 if dry else 160,
        n_add2_nocarry=4 if dry else 80,
        seed=seed + 401,
    )
    print("[Exp17F Qwen2.5-7B] Training hot-swappable SwiGLU Carry Cartridge (disjoint pairs) ...", flush=True)
    cart_meta = train_arithmetic_carry_cartridge(
        model,
        slots,
        cart_train_items,
        wt_chunks,
        d_ff=16 if dry else 256,
        steps=4 if dry else 240,
        batch_size=2 if dry else 8,
        lr=2e-3,
        device=device,
        seed=seed + 402,
    )
    results["L10_17_carry_cartridge_plugged"] = {
        "cartridge_meta": cart_meta,
        **score_multitoken_items_in_memory(model, benchmarks, tokenizer, device=device),
    }

    # 4) Unplug cartridge -> assert exact 0.0 max_abs_logit_diff!
    for slot in slots.values():
        slot.unplug_all()
    with torch.no_grad():
        logits_after_unplug = _forward_logits_17b(model, probe_seq, logits_to_keep=1).detach()
    max_unplug_diff = float((logits_before_plug.float() - logits_after_unplug.float()).abs().max().item())
    assert max_unplug_diff == 0.0, f"Carry cartridge unplug not bit-exact: {max_unplug_diff}"
    results["L10_17_carry_cartridge_unplugged"] = {
        "max_abs_logit_diff": max_unplug_diff,
        "exact_zero_diff": bool(max_unplug_diff == 0.0),
    }

    # 5) RowShuffle(Attn) kill-switch on L10..17
    print("[Exp17F Qwen2.5-7B] Evaluating L10..17 RowShuffle(Attn) kill-switch ...", flush=True)
    with _temporary_row_shuffle_attention(model, strip_range, seed=seed + 501):
        results["L10_17_rowshuffle"] = score_multitoken_items_in_memory(model, benchmarks, tokenizer, device=device)

    del model
    _cleanup_cuda()
    if not dry and not no_evict:
        evict_hf_model_cache(QWEN25_7B_REPO)

    payload = {
        "schema_version": SCHEMA_VERSION,
        "phase": "qwen25_goodfire",
        "repo_id": QWEN25_7B_REPO,
        "strip_layer_range": list(strip_range),
        "dry": bool(dry),
        "elapsed_min": float((time.time() - t0) / 60.0),
        "pools_meta": suite["pools_meta"],
        "configs": results,
    }
    atomic_write_json(out_json, strip_non_json(payload))
    sync_dir_to_s3(out_dir, s3_sync_prefix)
    return payload


def run_qwen3_30b_goodfire(
    out_dir: Path,
    *,
    device: torch.device,
    dtype: torch.dtype,
    s3_sync_prefix: str | None,
    dry: bool,
    resume: bool,
    no_evict: bool,
    seed: int,
) -> dict[str, Any]:
    out_json = out_dir / "qwen3_30b_goodfire.json"
    if resume and is_valid_json(out_json):
        print("[Exp17F] Skipping completed qwen3_30b_goodfire (--resume)", flush=True)
        return json.loads(out_json.read_text(encoding="utf-8"))

    t0 = time.time()
    n_layers_dry = 6
    if dry:
        tokenizer = None
        vocab_size = 256
    else:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(QWEN3_30B_REPO)
        vocab_size = len(tokenizer)

    suite = build_goodfire_benchmark_suite(
        tokenizer,
        vocab_size,
        n_logic=4 if dry else 48,
        n_openbook=4 if dry else 60,
        n_arith=4 if dry else 50,
        n_trivia=6 if dry else 100,
        seed=seed + 200,
    )
    benchmarks = suite["benchmarks"]
    cal_dir = out_dir / "_s3_cal_states"
    cal_dir.mkdir(parents=True, exist_ok=True)
    items_dir = out_dir / "qwen3_items"
    items_dir.mkdir(parents=True, exist_ok=True)

    specs = (
        [
            {"name": "K0_intact", "strip": None, "s3_cal": None, "row_shuffle": False, "stream_k0": True},
            {"name": "K32_sym", "strip": (1, 4), "s3_cal": None, "row_shuffle": False},
            {"name": "row_shuffle_K24", "strip": (1, 3), "s3_cal": None, "row_shuffle": True},
        ]
        if dry
        else list(QWEN3_CARVE_SPECS)
    )

    configs_out: dict[str, Any] = {}
    for spec in specs:
        cname = str(spec["name"])
        item_path = items_dir / f"{cname}.json"
        if resume and is_valid_json(item_path):
            print(f"[Exp17F Qwen3-30B] Skipping completed {cname} (--resume)", flush=True)
            configs_out[cname] = json.loads(item_path.read_text(encoding="utf-8"))
            continue

        c_t0 = time.time()
        strip_r = tuple(spec["strip"]) if spec["strip"] is not None else None
        print(f"[Exp17F Qwen3-30B] Evaluating {cname} (strip={strip_r}, row_shuffle={spec['row_shuffle']}) ...", flush=True)

        if spec.get("stream_k0", False):
            if dry:
                m_dry, _, _ = _load_model_and_tokenizer(
                    QWEN3_30B_REPO, strip_layer_range=None, device=device, dtype=dtype, dry=True, seed=seed, dry_n_layers=n_layers_dry
                )
                ev = score_multitoken_items_streaming(m_dry, benchmarks, tokenizer, device=device, compute_dtype=dtype)
                del m_dry
            else:
                ev = score_multitoken_items_streaming(
                    QWEN3_30B_REPO, benchmarks, tokenizer, device=device, compute_dtype=dtype
                )
            rec = {
                "name": cname,
                "strip_layer_range": None,
                "k_stripped": 0,
                "row_shuffle": False,
                "streamed": True,
                "elapsed_sec": float(time.time() - c_t0),
                **ev,
            }
        else:
            model, _, meta = _load_model_and_tokenizer(
                QWEN3_30B_REPO,
                strip_layer_range=strip_r,
                device=device,
                dtype=dtype,
                dry=dry,
                seed=seed,
                dry_n_layers=n_layers_dry,
            )
            cal_loaded = False
            if spec.get("s3_cal") and not dry:
                cal_local = _pull_s3_file(str(spec["s3_cal"]), cal_dir / Path(str(spec["s3_cal"])).name)
                cal_state = torch.load(cal_local, map_location="cpu", weights_only=True)
                apply_calibration_state(model, cal_state, device=device)
                cal_loaded = True

            if spec["row_shuffle"] and strip_r is not None:
                with _temporary_row_shuffle_attention(model, strip_r, seed=seed + 777):
                    ev = score_multitoken_items_in_memory(model, benchmarks, tokenizer, device=device)
            else:
                ev = score_multitoken_items_in_memory(model, benchmarks, tokenizer, device=device)

            rec = {
                "name": cname,
                "strip_layer_range": list(strip_r) if strip_r is not None else None,
                "k_stripped": int(meta["k_stripped"]),
                "deleted_params_b": float(meta.get("deleted_params_b", 0.0)),
                "cal_state_reused": bool(cal_loaded),
                "row_shuffle": bool(spec["row_shuffle"]),
                "elapsed_sec": float(time.time() - c_t0),
                **ev,
            }
            del model
            _cleanup_cuda()

        configs_out[cname] = rec
        atomic_write_json(item_path, strip_non_json(rec))
        sync_dir_to_s3(out_dir, s3_sync_prefix)

    if not dry and not no_evict:
        evict_hf_model_cache(QWEN3_30B_REPO)

    payload = {
        "schema_version": SCHEMA_VERSION,
        "phase": "qwen3_30b_goodfire",
        "repo_id": QWEN3_30B_REPO,
        "dry": bool(dry),
        "elapsed_min": float((time.time() - t0) / 60.0),
        "pools_meta": suite["pools_meta"],
        "configs": configs_out,
    }
    atomic_write_json(out_json, strip_non_json(payload))
    sync_dir_to_s3(out_dir, s3_sync_prefix)
    return payload


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Exp 17F: Goodfire Math vs Logic 0%-MLP Dissociation & Carry Cartridge.")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--phases", nargs="+", default=list(VALID_PHASES))
    p.add_argument("--s3-sync-prefix", default=None)
    p.add_argument("--device", default="auto")
    p.add_argument("--dtype", default="auto")
    p.add_argument("--seed", type=int, default=17600)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry", action="store_true")
    p.add_argument("--no-evict", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    t_start = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    if args.dtype == "auto":
        dtype = torch.float32 if (args.dry or device.type == "cpu") else torch.bfloat16
    else:
        dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float32

    phases_out: dict[str, Any] = {}
    for ph in args.phases:
        if ph == "qwen25_goodfire":
            phases_out[ph] = run_qwen25_goodfire(
                out_dir, device=device, dtype=dtype, s3_sync_prefix=args.s3_sync_prefix,
                dry=args.dry, resume=args.resume, no_evict=args.no_evict, seed=int(args.seed),
            )
        elif ph == "qwen3_30b_goodfire":
            phases_out[ph] = run_qwen3_30b_goodfire(
                out_dir, device=device, dtype=dtype, s3_sync_prefix=args.s3_sync_prefix,
                dry=args.dry, resume=args.resume, no_evict=args.no_evict, seed=int(args.seed),
            )
        else:
            raise ValueError(f"Unknown phase {ph!r}; expected in {VALID_PHASES}")

    summary = {
        "schema_version": SCHEMA_VERSION,
        "experiment": "exp17f_goodfire_math_logic",
        "dry": bool(args.dry),
        "elapsed_min": float((time.time() - t_start) / 60.0),
        "phases": phases_out,
    }
    atomic_write_json(out_dir / "summary.json", strip_non_json(summary))
    sync_dir_to_s3(out_dir, args.s3_sync_prefix)
    print(f"[Exp17F] ALL DONE in {(time.time() - t_start)/60.0:.2f} min", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
