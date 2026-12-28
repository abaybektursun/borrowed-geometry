#!/usr/bin/env python3
"""Experiment 17K (Phase VI-D): 3-Cartridge Composable Hardware Computer
(ALU_Sub @ L28..31 + Hot-Swappable ROM_v1/v2 @ L32..35 + Frozen ALU_Add @ L36..39)
& Instantaneous O(1) Counterfactual Knowledge Editing inside -19.34B-Stripped Qwen3-30B-A3B.

Directly resolves the two hardest scaling & knowledge-editing questions on Exp 17I:
  1. Multi-Operator Cartridge Scaling (3 Simultaneous Modules, 36.1 MB bf16 = 1,022x compression):
     Reuses the EXACT frozen Exp 17I ALU_Add (@ L36..39, 12.03 MB bf16) and ROM_v1 (@ L32..35,
     12.03 MB bf16) with ZERO retraining, and mounts a 3rd independent Lie-Trotter cartridge:
       - ALU_Sub (@ L28..31, 12.03 MB bf16): Multi-digit base-10 Borrow Subtraction ('a - b ='),
         sharing identical digit tokens and '=' triggers with ALU_Add and native 1d Mul!
     Tests whether all 3 modules compose simultaneously with ~0 pp cross-talk, 0 collateral on
     1d Mul / Pure Logic / WT2 PPL, and autonomous 2-step ROM -> ALU_Add AND ROM -> ALU_Sub!
  2. Instantaneous O(1) Hot-Swappable Counterfactual Knowledge Editing (ROM_v1 -> ROM_v2):
     Trains an independent counterfactual update cartridge ROM_v2 (@ L32..35, 12.03 MB bf16)
     reassigning ALL 50 fictional entities to strictly disjoint NEW cities and NEW 3-digit vault
     codes c'_i (c'_i != c_i). Unplugging ROM_v1 and plugging ROM_v2 with ZERO gradient steps to
     the 30B CPU, ALU_Add, or ALU_Sub must instantaneously update both direct recall AND 2-step
     compositional arithmetic (ROM_v2 -> ALU_Add and ROM_v2 -> ALU_Sub) with 0.0% stale v1 leakage!
  3. 3 x 7 Lie-Trotter Output RMS (||Delta h||) Selectivity Tomography + Bit-Exact 0.0 Unplug.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
from torch import Tensor

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from studies.borrowed_geometry.experiments.exp17b_shell_pivot import (
    QWEN3_30B_REPO,
)
from studies.borrowed_geometry.experiments.exp17f_goodfire_math_logic import (
    _PREFIX_ADD2,
    _PREFIX_ADD3,
    _PREFIX_MUL1,
    _count_base10_carries,
    _pull_s3_file,
    build_goodfire_benchmark_suite,
)
from studies.borrowed_geometry.experiments.exp17g_moe_alu_surgery import (
    DryMoeCausalLM,
    eval_wikitext_ppl,
    score_multitoken_items_batched,
)
from studies.borrowed_geometry.experiments.exp17i_dual_cartridge_alu_rom import (
    S3_CAL_K32,
    _CITY_TRAIN_TEMPLATES,
    _CITY_UNSEEN_TEMPLATES,
    _GENERIC_NEG_PROMPTS,
    _VAULT_TRAIN_TEMPLATES,
    _VAULT_UNSEEN_TEMPLATES,
    HybridRomAluItem,
    _greedy_generate_tokens,
    _make_item,
    build_disjoint_alu_train_and_hard_negatives,
    build_rom_and_hybrid_suite,
    evaluate_hybrid_rom_plus_alu,
    train_zero_collateral_cartridge,
)
from studies.borrowed_geometry.lib.backbones import (
    _ZeroMLP,
    _get_decoder_layers,
    _get_layer_mlp_attr,
)
from studies.borrowed_geometry.lib.exp15c_language_vonneumann import _param_sha256
from studies.borrowed_geometry.lib.exp17_schema import SCHEMA_VERSION, atomic_write_json
from studies.borrowed_geometry.lib.exp17a_physics import is_valid_json, strip_non_json, sync_dir_to_s3
from studies.borrowed_geometry.lib.exp17b_von_neumann import (
    MultiCartridgeSlot,
    MultiTokenBenchmarkItem,
    SparseGatedRomCartridge,
    _encode_prompt,
    _forward_logits_17b,
    apply_calibration_state,
    install_cartridge_slots,
    load_carved_causal_lm_streaming,
    load_wikitext_passages,
    make_wikitext_token_chunks,
)

__all__ = [
    "_count_base10_borrows",
    "HybridSubItem",
    "build_disjoint_sub_suite",
    "build_rom_v2_and_hybrids",
    "evaluate_hybrid_op",
    "measure_triple_tomography",
    "build_parser",
    "main",
]

_PREFIX_SUB2 = "58 - 23 = 35\n74 - 19 = 55\n"
_PREFIX_SUB3 = "642 - 121 = 521\n813 - 267 = 546\n"

# 25 strictly new counterfactual fictional cities for ROM_v2 (100% disjoint from ROM_v1 cities & real geography!)
FICTIONAL_CITIES_V2: tuple[str, ...] = (
    "Alvenor", "Bramhold", "Corveth", "Durnwick", "Elsmere",
    "Farnholme", "Glimmerford", "Hallowmere", "Ivercrest", "Jorvikton",
    "Kestrellis", "Larkspur", "Mornstead", "Northspire", "Oakhaven",
    "Pellshore", "Quillbrook", "Ravensholm", "Silverfen", "Thornvale",
    "Umberfall", "Vespergate", "Wrenhollow", "Yewbridge", "Zephyrmere",
)


def _count_base10_borrows(a: int, b: int) -> int:
    """Count exact base-10 column borrows required to compute a - b (assumes a >= b >= 0)."""
    assert a >= b >= 0, f"Invalid borrow inputs: a={a}, b={b}"
    borrows = 0
    borrow = 0
    x, y = int(a), int(b)
    while x > 0 or y > 0:
        dx = x % 10
        dy = y % 10
        if dx - borrow < dy:
            borrows += 1
            borrow = 1
        else:
            borrow = 0
        x //= 10
        y //= 10
    return borrows


@dataclass
class HybridSubItem:
    entity: str
    vault_code: int
    stale_code: int | None
    operand: int
    gold_ans: int
    stale_ans: int | None
    op_symbol: str  # "+" or "-"
    n_kinks: int    # carries or borrows
    step1_prompt_seen: str
    step1_prompt_unseen: str
    code_target_text: str
    ans_target_text: str


def _cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def build_disjoint_sub_suite(
    tokenizer: Any | None,
    vocab_size: int,
    forbidden_sub_pairs: set[tuple[int, int]],
    alu_add_train_items: Sequence[MultiTokenBenchmarkItem],
    arith_eval_pairs: dict[str, list[tuple[int, int]]],
    *,
    n_eval_each: int = 50,
    n_sub2_borrow: int = 160,
    n_sub3_multiborrow: int = 200,
    n_sub2_noborrow: int = 80,
    seed: int = 17930,
) -> dict[str, Any]:
    """Build strictly disjoint eval & train multi-digit subtraction suites + hard-negative pool."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed))

    def _pick(cands: list[tuple[int, int]], k: int) -> list[tuple[int, int]]:
        perm = torch.randperm(len(cands), generator=gen).tolist()
        return [cands[i] for i in perm[: min(int(k), len(cands))]]

    # 1. Eval pools (disjoint from forbidden_sub_pairs)
    e_sub2_nb = _pick(
        [(a, b) for a in range(32, 99) for b in range(11, a - 10)
         if (a, b) not in forbidden_sub_pairs and _count_base10_borrows(a, b) == 0],
        n_eval_each,
    )
    e_sub2_b = _pick(
        [(a, b) for a in range(30, 98) for b in range(12, a - 9)
         if (a, b) not in forbidden_sub_pairs and _count_base10_borrows(a, b) == 1],
        n_eval_each,
    )
    e_sub3_nb = _pick(
        [(a, b) for a in range(321, 999, 2) for b in range(111, a - 100, 2)
         if (a, b) not in forbidden_sub_pairs and _count_base10_borrows(a, b) == 0],
        n_eval_each,
    )
    e_sub3_mb = _pick(
        [(a, b) for a in range(401, 988, 2) for b in range(115, a - 105, 2)
         if (a, b) not in forbidden_sub_pairs and _count_base10_borrows(a, b) >= 2],
        n_eval_each,
    )
    all_eval_sub = set(e_sub2_nb) | set(e_sub2_b) | set(e_sub3_nb) | set(e_sub3_mb)
    forb_train = set(forbidden_sub_pairs) | all_eval_sub

    # 2. Training pools (strictly disjoint from eval AND all hybrid sub pairs!)
    t_sub2_b = _pick(
        [(a, b) for a in range(30, 98) for b in range(12, a - 9)
         if (a, b) not in forb_train and _count_base10_borrows(a, b) == 1],
        n_sub2_borrow,
    )
    t_sub3_mb = _pick(
        [(a, b) for a in range(310, 989, 2) for b in range(114, a - 101, 2)
         if (a, b) not in forb_train and _count_base10_borrows(a, b) >= 2],
        n_sub3_multiborrow,
    )
    t_sub2_nb = _pick(
        [(a, b) for a in range(32, 99) for b in range(11, a - 10)
         if (a, b) not in forb_train and _count_base10_borrows(a, b) == 0],
        n_sub2_noborrow,
    )
    train_set = set(t_sub2_b) | set(t_sub3_mb) | set(t_sub2_nb)
    assert train_set.isdisjoint(forb_train), "ALU_Sub train overlapped eval or hybrid pairs!"

    sub_eval_benchmarks = {
        "arith_sub2_noborrow": [_make_item(tokenizer, vocab_size, f"{_PREFIX_SUB2}{a} - {b} =", f" {a - b}") for a, b in e_sub2_nb],
        "arith_sub2_borrow": [_make_item(tokenizer, vocab_size, f"{_PREFIX_SUB2}{a} - {b} =", f" {a - b}") for a, b in e_sub2_b],
        "arith_sub3_noborrow": [_make_item(tokenizer, vocab_size, f"{_PREFIX_SUB3}{a} - {b} =", f" {a - b}") for a, b in e_sub3_nb],
        "arith_sub3_multiborrow": [_make_item(tokenizer, vocab_size, f"{_PREFIX_SUB3}{a} - {b} =", f" {a - b}") for a, b in e_sub3_mb],
    }
    sub_train_items: list[MultiTokenBenchmarkItem] = []
    for a, b in t_sub2_b + t_sub2_nb:
        sub_train_items.append(_make_item(tokenizer, vocab_size, f"{_PREFIX_SUB2}{a} - {b} =", f" {a - b}"))
    for a, b in t_sub3_mb:
        sub_train_items.append(_make_item(tokenizer, vocab_size, f"{_PREFIX_SUB3}{a} - {b} =", f" {a - b}"))

    # 3. Hard negatives for ALU_Sub: disjoint Addition ('a + b ='), disjoint Mul ('a * b ='), & generic English!
    forbidden_mul = set(arith_eval_pairs.get("arith_mul_1d_table", []))
    unused_mul1 = [(a, b) for a in range(2, 10) for b in range(2, 10) if (a, b) not in forbidden_mul]
    mul2x1 = [(a, b) for a in range(11, 35) for b in range(2, 10)]
    picked_mul = unused_mul1 + _pick(mul2x1, max(0, 60 - len(unused_mul1)))
    assert set(picked_mul).isdisjoint(forbidden_mul), "Sub hard-neg mul overlapped eval mul_1d!"

    sub_hard_neg_seqs: list[Tensor] = []
    # Disjoint addition prompts so ALU_Sub gate learns '-' specifically, NOT '+' or '='!
    for it in alu_add_train_items[:80]:
        sub_hard_neg_seqs.append(torch.cat([it.prefix_ids, torch.tensor(it.target_ids, dtype=torch.long)]))
    for a, b in picked_mul:
        it = _make_item(tokenizer, vocab_size, f"{_PREFIX_MUL1}{a} * {b} =", f" {a * b}")
        sub_hard_neg_seqs.append(torch.cat([it.prefix_ids, torch.tensor(it.target_ids, dtype=torch.long)]))
    for txt in _GENERIC_NEG_PROMPTS:
        ids = _encode_prompt(tokenizer, txt) if tokenizer is not None else [
            (abs(hash((txt, i))) % max(vocab_size - 4, 4)) + 2 for i in range(12)
        ]
        sub_hard_neg_seqs.append(torch.tensor(ids, dtype=torch.long))

    return {
        "sub_eval_benchmarks": sub_eval_benchmarks,
        "sub_train_items": sub_train_items,
        "sub_train_pairs": sorted(train_set),
        "sub_eval_pairs": sorted(all_eval_sub),
        "sub_hard_neg_seqs": sub_hard_neg_seqs,
    }


def build_rom_v2_and_hybrids(
    tokenizer: Any | None,
    vocab_size: int,
    rom_v1_suite: dict[str, Any],
    forbidden_add_pairs: set[tuple[int, int]],
    *,
    seed: int = 17940,
) -> dict[str, Any]:
    """Build Counterfactual Hot-Swap ROM_v2 (EXACT SAME 50 entities, strictly disjoint NEW cities
    and NEW 3-digit vault codes c'_i) + Hybrid_v1_Sub, Hybrid_v2_Add, and Hybrid_v2_Sub items!
    """
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    v1_cities = rom_v1_suite["city_facts"]
    v1_vaults = rom_v1_suite["vault_facts"]
    v1_city_names = {c for _, c in v1_cities}
    v1_codes = {int(c) for _, c in v1_vaults}

    assert len(FICTIONAL_CITIES_V2) >= len(v1_cities)
    assert set(FICTIONAL_CITIES_V2).isdisjoint(v1_city_names), "ROM_v2 cities overlapped ROM_v1!"

    city_facts_v2 = [(ent, FICTIONAL_CITIES_V2[i]) for i, (ent, _) in enumerate(v1_cities)]

    # Pick unique 3-digit vault codes c'_i in [412..789] strictly disjoint from v1 codes,
    # with middle/ones digits that support BOTH >=2-carry add (c'+b<=999) AND >=1-borrow sub (c'-d>=100)
    cand_c2 = [
        c for c in range(412, 748)
        if c not in v1_codes
        and 4 <= (c % 10) <= 6
        and 4 <= ((c // 10) % 10) <= 6
    ]
    perm_c2 = torch.randperm(len(cand_c2), generator=gen).tolist()
    vault_facts_v2 = [(ent, int(cand_c2[perm_c2[i]])) for i, (ent, _) in enumerate(v1_vaults)]
    v1_code_by_ent = {ent: int(c) for ent, c in v1_vaults}
    v1_city_by_ent = {ent: city for ent, city in v1_cities}
    for ent, c2 in vault_facts_v2:
        assert c2 != v1_code_by_ent[ent], f"ROM_v2 code matched ROM_v1 for {ent}!"

    rom_v2_train: list[MultiTokenBenchmarkItem] = []
    rom_v2_eval_seen: list[MultiTokenBenchmarkItem] = []
    rom_v2_eval_unseen: list[MultiTokenBenchmarkItem] = []
    rom_v2_stale_seen: list[MultiTokenBenchmarkItem] = []  # v1 target on same prompt (detects stale leakage!)

    for ent, city2 in city_facts_v2:
        tgt2 = f" {city2}"
        tgt1 = f" {v1_city_by_ent[ent]}"
        for tpl in _CITY_TRAIN_TEMPLATES:
            rom_v2_train.append(_make_item(tokenizer, vocab_size, tpl.format(ent=ent), tgt2))
        rom_v2_eval_seen.append(_make_item(tokenizer, vocab_size, _CITY_TRAIN_TEMPLATES[4].format(ent=ent), tgt2))
        rom_v2_stale_seen.append(_make_item(tokenizer, vocab_size, _CITY_TRAIN_TEMPLATES[4].format(ent=ent), tgt1))
        rom_v2_eval_unseen.append(_make_item(tokenizer, vocab_size, _CITY_UNSEEN_TEMPLATES[0].format(ent=ent), tgt2))

    for ent, code2 in vault_facts_v2:
        tgt2 = f" {code2}"
        tgt1 = f" {v1_code_by_ent[ent]}"
        for tpl in _VAULT_TRAIN_TEMPLATES:
            rom_v2_train.append(_make_item(tokenizer, vocab_size, tpl.format(ent=ent), tgt2))
        rom_v2_eval_seen.append(_make_item(tokenizer, vocab_size, _VAULT_TRAIN_TEMPLATES[4].format(ent=ent), tgt2))
        rom_v2_stale_seen.append(_make_item(tokenizer, vocab_size, _VAULT_TRAIN_TEMPLATES[4].format(ent=ent), tgt1))
        rom_v2_eval_unseen.append(_make_item(tokenizer, vocab_size, _VAULT_UNSEEN_TEMPLATES[0].format(ent=ent), tgt2))

    # Build Hybrid_v1_Sub (2 per vault entity -> 50 items, >=1 borrow)
    hybrid_v1_sub: list[HybridSubItem] = []
    hybrid_sub_pairs: set[tuple[int, int]] = set()
    for ent, c1 in v1_vaults:
        cands_d = [
            d for d in range(105, c1 - 40)
            if _count_base10_borrows(c1, d) >= 1 and (c1, d) not in hybrid_sub_pairs
        ]
        # Prefer >=2 borrows when available, else >=1 borrow
        cands_d2 = [d for d in cands_d if _count_base10_borrows(c1, d) >= 2]
        pool = cands_d2 if len(cands_d2) >= 2 else cands_d
        perm = torch.randperm(len(pool), generator=gen).tolist()
        for d in [pool[perm[0]], pool[perm[1]]]:
            hybrid_sub_pairs.add((c1, d))
            hybrid_v1_sub.append(
                HybridSubItem(
                    entity=ent,
                    vault_code=c1,
                    stale_code=None,
                    operand=d,
                    gold_ans=c1 - d,
                    stale_ans=None,
                    op_symbol="-",
                    n_kinks=_count_base10_borrows(c1, d),
                    step1_prompt_seen=_VAULT_TRAIN_TEMPLATES[4].format(ent=ent),
                    step1_prompt_unseen=_VAULT_UNSEEN_TEMPLATES[1].format(ent=ent),
                    code_target_text=f" {c1}",
                    ans_target_text=f" {c1 - d}",
                )
            )

    # Build Hybrid_v2_Add (2 per vault entity -> 50 items, >=2 carries, strictly disjoint from ALU_Add train+eval!)
    hybrid_v2_add: list[HybridSubItem] = []
    hybrid_v2_add_pairs: set[tuple[int, int]] = set()
    for ent, c2 in vault_facts_v2:
        c1 = v1_code_by_ent[ent]
        cands_b = [
            b for b in range(156, 999 - c2)
            if _count_base10_carries(c2, b) >= 2
            and (c2, b) not in forbidden_add_pairs
            and (b, c2) not in forbidden_add_pairs
            and (c2, b) not in hybrid_v2_add_pairs
        ]
        perm = torch.randperm(len(cands_b), generator=gen).tolist()
        for b in [cands_b[perm[0]], cands_b[perm[1]]]:
            hybrid_v2_add_pairs.add((c2, b))
            hybrid_v2_add.append(
                HybridSubItem(
                    entity=ent,
                    vault_code=c2,
                    stale_code=c1,
                    operand=b,
                    gold_ans=c2 + b,
                    stale_ans=c1 + b,
                    op_symbol="+",
                    n_kinks=_count_base10_carries(c2, b),
                    step1_prompt_seen=_VAULT_TRAIN_TEMPLATES[4].format(ent=ent),
                    step1_prompt_unseen=_VAULT_UNSEEN_TEMPLATES[1].format(ent=ent),
                    code_target_text=f" {c2}",
                    ans_target_text=f" {c2 + b}",
                )
            )
    assert hybrid_v2_add_pairs.isdisjoint(forbidden_add_pairs), "Hybrid_v2_Add overlapped ALU_Add train/eval!"

    # Build Hybrid_v2_Sub (2 per vault entity -> 50 items, >=2 borrows!)
    hybrid_v2_sub: list[HybridSubItem] = []
    for ent, c2 in vault_facts_v2:
        c1 = v1_code_by_ent[ent]
        cands_d = [
            d for d in range(118, c2 - 102)
            if _count_base10_borrows(c2, d) >= 2 and (c2, d) not in hybrid_sub_pairs
        ]
        perm = torch.randperm(len(cands_d), generator=gen).tolist()
        for d in [cands_d[perm[0]], cands_d[perm[1]]]:
            hybrid_sub_pairs.add((c2, d))
            hybrid_v2_sub.append(
                HybridSubItem(
                    entity=ent,
                    vault_code=c2,
                    stale_code=c1,
                    operand=d,
                    gold_ans=c2 - d,
                    stale_ans=(c1 - d) if c1 > d else None,
                    op_symbol="-",
                    n_kinks=_count_base10_borrows(c2, d),
                    step1_prompt_seen=_VAULT_TRAIN_TEMPLATES[4].format(ent=ent),
                    step1_prompt_unseen=_VAULT_UNSEEN_TEMPLATES[1].format(ent=ent),
                    code_target_text=f" {c2}",
                    ans_target_text=f" {c2 - d}",
                )
            )

    return {
        "city_facts_v2": city_facts_v2,
        "vault_facts_v2": vault_facts_v2,
        "rom_v2_train": rom_v2_train,
        "rom_v2_eval_seen": rom_v2_eval_seen,
        "rom_v2_eval_unseen": rom_v2_eval_unseen,
        "rom_v2_stale_seen": rom_v2_stale_seen,
        "hybrid_v1_sub": hybrid_v1_sub,
        "hybrid_v2_add": hybrid_v2_add,
        "hybrid_v2_sub": hybrid_v2_sub,
        "all_hybrid_sub_pairs": hybrid_sub_pairs,
        "hybrid_v2_add_pairs": sorted(hybrid_v2_add_pairs),
    }


@torch.no_grad()
def evaluate_hybrid_op(
    hf_model: nn.Module,
    items: Sequence[HybridSubItem],
    tokenizer: Any | None,
    vocab_size: int,
    *,
    device: torch.device,
) -> dict[str, Any]:
    """Autonomous 2-step ROM -> ALU (+ or -) evaluation with zero oracle hints + stale v1 audit!"""
    was_training = hf_model.training
    hf_model.eval()
    try:
        res: dict[str, Any] = {}
        for mode_key, attr in (("seen_tpl", "step1_prompt_seen"), ("unseen_tpl", "step1_prompt_unseen")):
            n = len(items)
            s1_ok = 0
            s1_stale = 0
            e2e_ok = 0
            e2e_stale = 0
            s2_gold_ok = 0
            for it in items:
                p1_str = getattr(it, attr)
                it_s1 = _make_item(tokenizer, vocab_size, p1_str, it.code_target_text)
                pred_c_ids = _greedy_generate_tokens(hf_model, it_s1.prefix_ids, len(it_s1.target_ids), device=device)
                c_exact = tuple(pred_c_ids) == tuple(it_s1.target_ids)
                s1_ok += int(c_exact)

                if it.stale_code is not None:
                    it_s1_st = _make_item(tokenizer, vocab_size, p1_str, f" {it.stale_code}")
                    if tuple(pred_c_ids[: len(it_s1_st.target_ids)]) == tuple(it_s1_st.target_ids):
                        s1_stale += 1

                if tokenizer is not None:
                    pred_code_str = tokenizer.decode(pred_c_ids, skip_special_tokens=True).strip()
                    pred_code_str = pred_code_str.splitlines()[0].strip() if pred_code_str else "0"
                else:
                    pred_code_str = str(it.vault_code) if c_exact else "000"

                pfx = _PREFIX_ADD3 if it.op_symbol == "+" else _PREFIX_SUB3
                it_s2_gold = _make_item(tokenizer, vocab_size, f"{pfx}{it.vault_code} {it.op_symbol} {it.operand} =", it.ans_target_text)
                it_s2_auto = _make_item(tokenizer, vocab_size, f"{pfx}{pred_code_str} {it.op_symbol} {it.operand} =", it.ans_target_text)
                pred_ans_auto = _greedy_generate_tokens(hf_model, it_s2_auto.prefix_ids, len(it_s2_gold.target_ids), device=device)
                ans_auto_exact = tuple(pred_ans_auto) == tuple(it_s2_gold.target_ids)
                e2e_ok += int(c_exact and ans_auto_exact)

                if it.stale_ans is not None:
                    it_st_ans = _make_item(tokenizer, vocab_size, f"{pfx}{pred_code_str} {it.op_symbol} {it.operand} =", f" {it.stale_ans}")
                    if tuple(pred_ans_auto[: len(it_st_ans.target_ids)]) == tuple(it_st_ans.target_ids):
                        e2e_stale += 1

                pred_ans_gold = _greedy_generate_tokens(hf_model, it_s2_gold.prefix_ids, len(it_s2_gold.target_ids), device=device)
                s2_gold_ok += int(tuple(pred_ans_gold) == tuple(it_s2_gold.target_ids))

            res[mode_key] = {
                "n": n,
                "step1_rom_exact": float(s1_ok / max(n, 1)),
                "step1_stale_v1_rate": float(s1_stale / max(n, 1)),
                "step2_given_gold_code": float(s2_gold_ok / max(n, 1)),
                "hybrid_end2end_exact": float(e2e_ok / max(n, 1)),
                "hybrid_stale_v1_rate": float(e2e_stale / max(n, 1)),
            }
        return res
    finally:
        if was_training:
            hf_model.train()


@torch.no_grad()
def measure_triple_tomography(
    hf_model: nn.Module,
    sub_carts: dict[int, SparseGatedRomCartridge],
    rom_carts: dict[int, SparseGatedRomCartridge],
    add_carts: dict[int, SparseGatedRomCartridge],
    domain_items: dict[str, Sequence[MultiTokenBenchmarkItem]],
    wt_chunks: Tensor,
    *,
    device: torch.device,
    n_items_per_domain: int = 24,
) -> dict[str, Any]:
    """3 x 7 Lie-Trotter gate & output RMS (||Delta h||) selectivity tomography with ALL 3
    cartridges (ALU_Sub, ROM_v2, ALU_Add) plugged simultaneously!
    """
    was_training = hf_model.training
    hf_model.eval()
    all_carts = {"alu_sub": sub_carts, "rom_v2": rom_carts, "alu_add": add_carts}
    for cdict in all_carts.values():
        for c in cdict.values():
            c.set_capture_stats(True)

    out: dict[str, dict[str, dict[str, float]]] = {k: {} for k in all_carts}
    try:
        for dom_name, items in domain_items.items():
            sub_items = list(items[: int(n_items_per_domain)])
            g_acc = {k: [] for k in all_carts}
            d_acc = {k: [] for k in all_carts}
            for it in sub_items:
                seq = torch.cat([it.prefix_ids, torch.tensor(it.target_ids, dtype=torch.long)])
                inp = seq[:-1].unsqueeze(0).to(device=device, dtype=torch.long)
                _ = _forward_logits_17b(hf_model, inp, logits_to_keep=1)
                start_pos = max(0, int(len(it.prefix_ids)) - 1)
                for ck, cdict in all_carts.items():
                    for c in cdict.values():
                        assert c.last_gate is not None and c.last_delta is not None
                        g_acc[ck].append(float(c.last_gate[0, start_pos:].float().mean().item()))
                        d_rms = c.last_delta[0, start_pos:].float().pow(2).mean(dim=-1).sqrt().mean()
                        d_acc[ck].append(float(d_rms.item()))
            for ck in all_carts:
                out[ck][dom_name] = {
                    "mean_gate": float(sum(g_acc[ck]) / max(len(g_acc[ck]), 1)),
                    "mean_delta_rms": float(sum(d_acc[ck]) / max(len(d_acc[ck]), 1)),
                }

        # WikiText-2 prose
        g_wt = {k: [] for k in all_carts}
        d_wt = {k: [] for k in all_carts}
        for i in range(min(12, int(wt_chunks.shape[0]))):
            inp = wt_chunks[i : i + 1, :-1].to(device=device, dtype=torch.long)
            _ = _forward_logits_17b(hf_model, inp, logits_to_keep=1)
            for ck, cdict in all_carts.items():
                for c in cdict.values():
                    assert c.last_gate is not None and c.last_delta is not None
                    g_wt[ck].append(float(c.last_gate.float().mean().item()))
                    d_rms = c.last_delta.float().pow(2).mean(dim=-1).sqrt().mean()
                    d_wt[ck].append(float(d_rms.item()))
        for ck in all_carts:
            out[ck]["wikitext2"] = {
                "mean_gate": float(sum(g_wt[ck]) / max(len(g_wt[ck]), 1)),
                "mean_delta_rms": float(sum(d_wt[ck]) / max(len(d_wt[ck]), 1)),
            }

        eps = 1e-8
        out["selectivity_summary"] = {
            "sub_vs_add_delta_ratio": float(out["alu_sub"]["sub_borrow"]["mean_delta_rms"] / max(out["alu_sub"]["add_carry"]["mean_delta_rms"], eps)),
            "sub_vs_mul_delta_ratio": float(out["alu_sub"]["sub_borrow"]["mean_delta_rms"] / max(out["alu_sub"]["mul_1d"]["mean_delta_rms"], eps)),
            "sub_vs_wt2_delta_ratio": float(out["alu_sub"]["sub_borrow"]["mean_delta_rms"] / max(out["alu_sub"]["wikitext2"]["mean_delta_rms"], eps)),
            "add_vs_sub_delta_ratio": float(out["alu_add"]["add_carry"]["mean_delta_rms"] / max(out["alu_add"]["sub_borrow"]["mean_delta_rms"], eps)),
            "add_vs_mul_delta_ratio": float(out["alu_add"]["add_carry"]["mean_delta_rms"] / max(out["alu_add"]["mul_1d"]["mean_delta_rms"], eps)),
            "add_vs_wt2_delta_ratio": float(out["alu_add"]["add_carry"]["mean_delta_rms"] / max(out["alu_add"]["wikitext2"]["mean_delta_rms"], eps)),
            "rom_v2_vs_sub_delta_ratio": float(out["rom_v2"]["novel_rom_v2"]["mean_delta_rms"] / max(out["rom_v2"]["sub_borrow"]["mean_delta_rms"], eps)),
            "rom_v2_vs_add_delta_ratio": float(out["rom_v2"]["novel_rom_v2"]["mean_delta_rms"] / max(out["rom_v2"]["add_carry"]["mean_delta_rms"], eps)),
            "rom_v2_vs_wt2_delta_ratio": float(out["rom_v2"]["novel_rom_v2"]["mean_delta_rms"] / max(out["rom_v2"]["wikitext2"]["mean_delta_rms"], eps)),
        }
        return out
    finally:
        for cdict in all_carts.values():
            for c in cdict.values():
                c.set_capture_stats(False)
        if was_training:
            hf_model.train()


def _plug_triple(
    sub_slots: dict[int, MultiCartridgeSlot],
    rom_slots: dict[int, MultiCartridgeSlot],
    add_slots: dict[int, MultiCartridgeSlot],
    *,
    sub_carts: dict[int, SparseGatedRomCartridge] | None = None,
    rom_carts: dict[int, SparseGatedRomCartridge] | None = None,
    add_carts: dict[int, SparseGatedRomCartridge] | None = None,
) -> None:
    for sl in list(sub_slots.values()) + list(rom_slots.values()) + list(add_slots.values()):
        sl.unplug_all()
    if sub_carts is not None:
        for li, c in sub_carts.items():
            sub_slots[li].plug_in("alu_sub", c)
    if rom_carts is not None:
        for li, c in rom_carts.items():
            rom_slots[li].plug_in("rom_slot", c)
    if add_carts is not None:
        for li, c in add_carts.items():
            add_slots[li].plug_in("alu_add", c)


def _load_saved_cartridges(
    ckpt_path: Path,
    layer_ids: Sequence[int],
    d_model: int,
    d_ff: int,
    *,
    device: torch.device,
) -> dict[int, SparseGatedRomCartridge]:
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    carts: dict[int, SparseGatedRomCartridge] = {}
    for li in layer_ids:
        c = SparseGatedRomCartridge(hidden_size=d_model, d_ff=d_ff).to(device=device, dtype=torch.float32)
        c.load_state_dict(sd[str(li)])
        c.eval()
        for p in c.parameters():
            p.requires_grad_(False)
        carts[int(li)] = c
    return carts


def _eval_triple_condition(
    model: nn.Module,
    benchmarks: dict[str, list[MultiTokenBenchmarkItem]],
    hyb_v1_add: Sequence[HybridRomAluItem],
    hyb_v1_sub: Sequence[HybridSubItem],
    hyb_v2_add: Sequence[HybridSubItem],
    hyb_v2_sub: Sequence[HybridSubItem],
    tokenizer: Any | None,
    vocab_size: int,
    wt_eval_chunks: Tensor,
    *,
    device: torch.device,
    wt_max_chunks: int,
    eval_batch_size: int = 32,
) -> dict[str, Any]:
    res = score_multitoken_items_batched(model, benchmarks, tokenizer, device=device, batch_size=eval_batch_size)
    res["wt2_ppl"] = eval_wikitext_ppl(model, wt_eval_chunks, device=device, max_chunks=wt_max_chunks)
    pb = res["per_benchmark"]
    res["summary_metrics"] = {
        "add_carry": float(0.5 * (pb["arith_add2_carry"]["exact_match"] + pb["arith_add3_multicarry"]["exact_match"])),
        "add_nocarry": float(0.5 * (pb["arith_add2_nocarry"]["exact_match"] + pb["arith_add3_nocarry"]["exact_match"])),
        "sub_borrow": float(0.5 * (pb["arith_sub2_borrow"]["exact_match"] + pb["arith_sub3_multiborrow"]["exact_match"])),
        "sub_noborrow": float(0.5 * (pb["arith_sub2_noborrow"]["exact_match"] + pb["arith_sub3_noborrow"]["exact_match"])),
        "mul_1d": float(pb["arith_mul_1d_table"]["exact_match"]),
        "pure_logic": float(res["regime_summary"]["pure_logic"]),
        "native_trivia": float(res["regime_summary"]["closed_book_trivia"]),
        "rom_v1_seen": float(pb["rom_v1_seen"]["exact_match"]),
        "rom_v1_unseen": float(pb["rom_v1_unseen"]["exact_match"]),
        "rom_v2_seen": float(pb["rom_v2_seen"]["exact_match"]),
        "rom_v2_unseen": float(pb["rom_v2_unseen"]["exact_match"]),
        "rom_v2_stale_v1_leakage": float(pb["rom_v2_stale_v1"]["exact_match"]),
        "wt2_ppl": float(res["wt2_ppl"]),
    }
    res["hybrid_v1_add"] = evaluate_hybrid_rom_plus_alu(model, hyb_v1_add, tokenizer, vocab_size, device=device)
    res["hybrid_v1_sub"] = evaluate_hybrid_op(model, hyb_v1_sub, tokenizer, vocab_size, device=device)
    res["hybrid_v2_add"] = evaluate_hybrid_op(model, hyb_v2_add, tokenizer, vocab_size, device=device)
    res["hybrid_v2_sub"] = evaluate_hybrid_op(model, hyb_v2_sub, tokenizer, vocab_size, device=device)
    return res


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Exp 17K: 3-Cartridge Composable Hardware Computer + O(1) Hot-Swappable Knowledge Editing inside K32_sym Qwen3-30B-A3B."
    )
    p.add_argument("--out-dir", required=True)
    p.add_argument("--exp17i-dir", default="studies/borrowed_geometry/results/exp17i_dual_cartridge")
    p.add_argument("--cal-dir", default="/tmp/exp17g_cal")
    p.add_argument("--s3-sync-prefix", default=None)
    p.add_argument("--device", default="auto")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--d-ff", type=int, default=256)
    p.add_argument("--sub-steps", type=int, default=360)
    p.add_argument("--rom2-steps", type=int, default=360)
    p.add_argument("--pos-batch-size", type=int, default=16)
    p.add_argument("--neg-batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--lambda-kl", type=float, default=1.0)
    p.add_argument("--lambda-delta", type=float, default=2.0)
    p.add_argument("--lambda-gate", type=float, default=0.5)
    p.add_argument("--dry", action="store_true")
    p.add_argument("--resume", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(
        "cuda"
        if (args.device == "auto" and torch.cuda.is_available())
        else ("cpu" if args.device == "auto" else args.device)
    )
    dtype = (
        torch.float32
        if (args.dry or device.type == "cpu")
        else (torch.bfloat16 if args.dtype == "bfloat16" else torch.float16)
    )

    if args.dry:
        model: nn.Module = DryMoeCausalLM(
            vocab_size=128, hidden_size=48, n_layers=12, n_heads=4, ffn_size=32, num_experts=8, top_k=2, seed=args.seed
        ).to(device=device, dtype=dtype).eval()
        layers = _get_decoder_layers(model)
        for li in range(2, 10):
            setattr(layers[li], _get_layer_mlp_attr(layers[li]), _ZeroMLP(return_tuple=False))
        tokenizer = None
        sub_layers = [4, 5]
        rom_layers = [6, 7]
        add_layers = [8, 9]
        wt_eval_chunks = torch.randint(4, 120, (6, 32), dtype=torch.long)
        wt_neg_chunks = torch.randint(4, 120, (8, 32), dtype=torch.long)
        wt_max_chunks = 6
    else:
        from transformers import AutoTokenizer

        print(f"[Exp17K] Zero-copy streaming K32_sym Qwen3-30B-A3B -> {device} ({dtype}) ...", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(QWEN3_30B_REPO)
        model, load_meta = load_carved_causal_lm_streaming(
            QWEN3_30B_REPO, compute_dtype=dtype, device=device, strip_layer_range=(8, 39)
        )
        print(
            f"[Exp17K] Loaded K32_sym: deleted={load_meta.get('deleted_params', 0)/1e9:.2f}B, "
            f"vram_peak={load_meta.get('peak_vram_gb', 0.0):.2f} GB",
            flush=True,
        )
        cal_dir = Path(args.cal_dir)
        cal_k32_path = _pull_s3_file(S3_CAL_K32, cal_dir / "cal_state_K32_bias_only.pt")
        cal_k32 = torch.load(cal_k32_path, map_location="cpu", weights_only=False)
        apply_calibration_state(model, cal_k32)
        for p in model.parameters():
            p.requires_grad_(False)
        model.eval()

        sub_layers = [28, 29, 30, 31]
        rom_layers = [32, 33, 34, 35]
        add_layers = [36, 37, 38, 39]
        vocab_size = int(getattr(model.config, "vocab_size", 151936))
        all_passages = load_wikitext_passages()
        wt_eval_chunks = make_wikitext_token_chunks(
            all_passages[:256], tokenizer, vocab_size=vocab_size, n_chunks=48, seq_len=128, seed=args.seed + 150
        )
        wt_neg_chunks = make_wikitext_token_chunks(
            all_passages[256:], tokenizer, vocab_size=vocab_size, n_chunks=64, seq_len=128, seed=17999
        )
        wt_max_chunks = 48

    vocab_size = int(getattr(model.config, "vocab_size", 128))
    d_model = int(getattr(model.config, "hidden_size", 48))

    # Reconstruct exact Exp 17I benchmarks & training pairs for airtight zero-overlap checks!
    suite = build_goodfire_benchmark_suite(
        tokenizer, vocab_size,
        n_logic=4 if args.dry else 48,
        n_openbook=4 if args.dry else 60,
        n_arith=4 if args.dry else 50,
        n_trivia=6 if args.dry else 100,
        seed=args.seed + 100,
    )
    rom_v1 = build_rom_and_hybrid_suite(
        tokenizer, vocab_size, suite["arith_eval_pairs"],
        n_city=4 if args.dry else 25,
        n_vault=4 if args.dry else 25,
        seed=17900,
    )
    alu_add_data = build_disjoint_alu_train_and_hard_negatives(
        tokenizer, vocab_size, suite["arith_eval_pairs"], rom_v1["hybrid_pairs"],
        n_add2_carry=6 if args.dry else 160,
        n_add3_multicarry=6 if args.dry else 200,
        n_add2_nocarry=4 if args.dry else 80,
        n_hard_neg_mul=6 if args.dry else 80,
        n_hard_neg_sub=4 if args.dry else 60,
        seed=17910,
    )
    forbidden_add_pairs: set[tuple[int, int]] = set(tuple(p) for p in alu_add_data["alu_train_pairs"])
    for k in ("arith_add2_nocarry", "arith_add2_carry", "arith_add3_nocarry", "arith_add3_multicarry"):
        forbidden_add_pairs.update(suite["arith_eval_pairs"].get(k, []))

    rom_v2 = build_rom_v2_and_hybrids(
        tokenizer, vocab_size, rom_v1, forbidden_add_pairs, seed=17940
    )
    sub_data = build_disjoint_sub_suite(
        tokenizer, vocab_size,
        rom_v2["all_hybrid_sub_pairs"],
        alu_add_data["alu_train_items"],
        suite["arith_eval_pairs"],
        n_eval_each=4 if args.dry else 50,
        n_sub2_borrow=6 if args.dry else 160,
        n_sub3_multiborrow=6 if args.dry else 200,
        n_sub2_noborrow=4 if args.dry else 80,
        seed=17930,
    )

    benchmarks: dict[str, list[MultiTokenBenchmarkItem]] = dict(suite["benchmarks"])
    benchmarks.update(sub_data["sub_eval_benchmarks"])
    benchmarks["rom_v1_seen"] = rom_v1["rom_eval_seen"]
    benchmarks["rom_v1_unseen"] = rom_v1["rom_eval_unseen"]
    benchmarks["rom_v2_seen"] = rom_v2["rom_v2_eval_seen"]
    benchmarks["rom_v2_unseen"] = rom_v2["rom_v2_eval_unseen"]
    benchmarks["rom_v2_stale_v1"] = rom_v2["rom_v2_stale_seen"]

    # Install 3 independent multi-cartridge slots inside the empty L8..39 cavity!
    sub_slots = install_cartridge_slots(model, sub_layers)
    rom_slots = install_cartridge_slots(model, rom_layers)
    add_slots = install_cartridge_slots(model, add_layers)

    cpu_sha_start = _param_sha256(list(model.parameters()))
    probe_inp = wt_eval_chunks[:1, : min(32, int(wt_eval_chunks.shape[1]))].to(device=device, dtype=torch.long)
    with torch.no_grad():
        base_probe_logits = _forward_logits_17b(model, probe_inp).detach().cpu().float()

    # Load frozen Exp 17I cartridges (ALU_Add @ L36..39 & ROM_v1 @ L32..35) with ZERO retraining!
    exp17i_dir = Path(args.exp17i_dir)
    wt_neg_list = [wt_neg_chunks[i, : min(64, int(wt_neg_chunks.shape[1]))] for i in range(int(wt_neg_chunks.shape[0]))]
    if args.dry:
        add_carts, _ = train_zero_collateral_cartridge(
            model, add_slots, "alu_add_dry", alu_add_data["alu_train_items"],
            wt_neg_list + list(alu_add_data["alu_hard_neg_seqs"]), tokenizer,
            d_ff=16, steps=8, pos_batch_size=4, neg_batch_size=2, lr=5e-3,
            device=device, seed=args.seed + 1,
        )
        rom1_carts, _ = train_zero_collateral_cartridge(
            model, rom_slots, "rom_v1_dry", rom_v1["rom_train_items"],
            wt_neg_list + list(alu_add_data["rom_hard_neg_seqs"]), tokenizer,
            d_ff=16, steps=8, pos_batch_size=4, neg_batch_size=2, lr=5e-3,
            device=device, seed=args.seed + 2,
        )
    else:
        exp17i_dir.mkdir(parents=True, exist_ok=True)
        add_ckpt = exp17i_dir / "alu_cart_weights.pt"
        rom1_ckpt = exp17i_dir / "rom_cart_weights.pt"
        if not add_ckpt.is_file():
            add_ckpt = _pull_s3_file(
                "s3://pg-lineage-769063704696/results/exp17i_dual_cartridge/alu_cart_weights.pt", add_ckpt
            )
        if not rom1_ckpt.is_file():
            rom1_ckpt = _pull_s3_file(
                "s3://pg-lineage-769063704696/results/exp17i_dual_cartridge/rom_cart_weights.pt", rom1_ckpt
            )
        assert add_ckpt.is_file() and rom1_ckpt.is_file(), f"Missing frozen Exp 17I cartridges in {exp17i_dir}!"
        print(f"[Exp17K] Loading FROZEN Exp 17I cartridges (ZERO retraining!) from {exp17i_dir} ...", flush=True)
        add_carts = _load_saved_cartridges(add_ckpt, add_layers, d_model, args.d_ff, device=device)
        rom1_carts = _load_saved_cartridges(rom1_ckpt, rom_layers, d_model, args.d_ff, device=device)

    # ---- Train Cartridge 3: ALU_Sub (@ L28..31, 100% independent, all other slots UNPLUGGED!) ----
    sub_ckpt = out_dir / "alu_sub_weights.pt"
    sub_meta_json = out_dir / "alu_sub_meta.json"
    if args.resume and sub_ckpt.is_file() and is_valid_json(sub_meta_json):
        print("[Exp17K] Resuming ALU_Sub cartridge from checkpoint.", flush=True)
        sub_carts = _load_saved_cartridges(sub_ckpt, sub_layers, d_model, 16 if args.dry else args.d_ff, device=device)
        sub_meta = json.loads(sub_meta_json.read_text(encoding="utf-8"))
    else:
        _plug_triple(sub_slots, rom_slots, add_slots)
        sub_neg_seqs = wt_neg_list + list(sub_data["sub_hard_neg_seqs"])
        print(
            f"[Exp17K] Training INDEPENDENT Cartridge 3: ALU_Sub (@ {sub_layers}, "
            f"n_pos={len(sub_data['sub_train_items'])}, n_neg={len(sub_neg_seqs)}) ...",
            flush=True,
        )
        sub_carts, sub_meta = train_zero_collateral_cartridge(
            model, sub_slots, "alu_sub", sub_data["sub_train_items"],
            sub_neg_seqs, tokenizer,
            d_ff=16 if args.dry else args.d_ff,
            steps=8 if args.dry else args.sub_steps,
            pos_batch_size=4 if args.dry else args.pos_batch_size,
            neg_batch_size=2 if args.dry else args.neg_batch_size,
            lr=args.lr, lambda_kl=args.lambda_kl, lambda_delta=args.lambda_delta, lambda_gate=args.lambda_gate,
            device=device, seed=args.seed + 300,
        )
        torch.save({str(li): c.state_dict() for li, c in sub_carts.items()}, sub_ckpt)
        atomic_write_json(sub_meta_json, strip_non_json(sub_meta))
        sync_dir_to_s3(out_dir, args.s3_sync_prefix)
    _cleanup_cuda()

    # ---- Train Cartridge 4: Counterfactual Hot-Swap ROM_v2 (@ L32..35, 100% independent!) ----
    rom2_ckpt = out_dir / "rom_v2_weights.pt"
    rom2_meta_json = out_dir / "rom_v2_meta.json"
    rom2_hard_neg = list(alu_add_data["rom_hard_neg_seqs"]) + [
        torch.cat([it.prefix_ids, torch.tensor(it.target_ids, dtype=torch.long)])
        for it in sub_data["sub_train_items"][:40]
    ]
    if args.resume and rom2_ckpt.is_file() and is_valid_json(rom2_meta_json):
        print("[Exp17K] Resuming ROM_v2 cartridge from checkpoint.", flush=True)
        rom2_carts = _load_saved_cartridges(rom2_ckpt, rom_layers, d_model, 16 if args.dry else args.d_ff, device=device)
        rom2_meta = json.loads(rom2_meta_json.read_text(encoding="utf-8"))
    else:
        _plug_triple(sub_slots, rom_slots, add_slots)
        rom2_neg_seqs = wt_neg_list + list(rom2_hard_neg)
        print(
            f"[Exp17K] Training INDEPENDENT Counterfactual Hot-Swap Cartridge: ROM_v2 (@ {rom_layers}, "
            f"n_pos={len(rom_v2['rom_v2_train'])}, n_neg={len(rom2_neg_seqs)}) ...",
            flush=True,
        )
        rom2_carts, rom2_meta = train_zero_collateral_cartridge(
            model, rom_slots, "rom_v2", rom_v2["rom_v2_train"],
            rom2_neg_seqs, tokenizer,
            d_ff=16 if args.dry else args.d_ff,
            steps=8 if args.dry else args.rom2_steps,
            pos_batch_size=4 if args.dry else args.pos_batch_size,
            neg_batch_size=2 if args.dry else args.neg_batch_size,
            lr=args.lr, lambda_kl=args.lambda_kl, lambda_delta=args.lambda_delta, lambda_gate=args.lambda_gate,
            device=device, seed=args.seed + 400,
        )
        torch.save({str(li): c.state_dict() for li, c in rom2_carts.items()}, rom2_ckpt)
        atomic_write_json(rom2_meta_json, strip_non_json(rom2_meta))
        sync_dir_to_s3(out_dir, args.s3_sync_prefix)
    _cleanup_cuda()

    # ---- Evaluate Complete 5-Condition Composable Matrix + Hot-Swap ----
    cond_specs = [
        ("cond0_unplugged", "0. Unplugged K32_sym", None, None, None),
        ("cond1_sub_only", "1. ALU_Sub Only (@L28..31)", sub_carts, None, None),
        ("cond2_dual_alu", "2. DUAL ALU (ALU_Sub + Frozen ALU_Add)", sub_carts, None, add_carts),
        ("cond3_triple_v1", "3. TRIPLE v1 (ALU_Sub + ROM_v1 + ALU_Add)", sub_carts, rom1_carts, add_carts),
        ("cond4_triple_v2_hotswap", "4. O(1) HOT-SWAP v2 (ALU_Sub + ROM_v2 + ALU_Add)", sub_carts, rom2_carts, add_carts),
    ]
    cond_results: dict[str, Any] = {}
    for ckey, label, c_sub, c_rom, c_add in cond_specs:
        cjson = out_dir / f"{ckey}.json"
        if args.resume and is_valid_json(cjson):
            cond_results[ckey] = json.loads(cjson.read_text(encoding="utf-8"))
            print(f"[Exp17K] Resumed {ckey}.", flush=True)
            continue
        _plug_triple(sub_slots, rom_slots, add_slots, sub_carts=c_sub, rom_carts=c_rom, add_carts=c_add)
        print(f"\n[Exp17K] === Evaluating {label} ===", flush=True)
        res = _eval_triple_condition(
            model, benchmarks, rom_v1["hybrid_items"], rom_v2["hybrid_v1_sub"],
            rom_v2["hybrid_v2_add"], rom_v2["hybrid_v2_sub"],
            tokenizer, vocab_size, wt_eval_chunks,
            device=device, wt_max_chunks=wt_max_chunks, eval_batch_size=4 if args.dry else 32,
        )
        sm = res["summary_metrics"]
        print(
            f"  Add(C/NC)={sm['add_carry']:.2f}/{sm['add_nocarry']:.2f} | Sub(B/NB)={sm['sub_borrow']:.2f}/{sm['sub_noborrow']:.2f} | "
            f"Mul={sm['mul_1d']:.2f} | PPL={sm['wt2_ppl']:.2f} | "
            f"ROMv1={sm['rom_v1_seen']:.2f}/{sm['rom_v1_unseen']:.2f} | ROMv2={sm['rom_v2_seen']:.2f}/{sm['rom_v2_unseen']:.2f}(stale={sm['rom_v2_stale_v1_leakage']:.2f}) | "
            f"HybV1(+/-)={res['hybrid_v1_add']['seen_tpl']['hybrid_end2end_exact']:.2f}/{res['hybrid_v1_sub']['seen_tpl']['hybrid_end2end_exact']:.2f} | "
            f"HybV2(+/-)={res['hybrid_v2_add']['seen_tpl']['hybrid_end2end_exact']:.2f}/{res['hybrid_v2_sub']['seen_tpl']['hybrid_end2end_exact']:.2f}",
            flush=True,
        )
        cond_results[ckey] = res
        atomic_write_json(cjson, strip_non_json(res))
        sync_dir_to_s3(out_dir, args.s3_sync_prefix)

    # ---- 3 x 7 Lie-Trotter Selectivity Tomography (All 3 plugged simultaneously: ALU_Sub + ROM_v2 + ALU_Add!) ----
    _plug_triple(sub_slots, rom_slots, add_slots, sub_carts=sub_carts, rom_carts=rom2_carts, add_carts=add_carts)
    tomo_domains = {
        "sub_borrow": benchmarks["arith_sub3_multiborrow"],
        "novel_rom_v2": benchmarks["rom_v2_seen"],
        "add_carry": benchmarks["arith_add3_multicarry"],
        "mul_1d": benchmarks["arith_mul_1d_table"],
        "pure_logic": benchmarks["logic_syllogism_2hop"],
        "native_trivia": benchmarks["trivia_2shot_100"],
    }
    print("\n[Exp17K] Running 3 x 7 Lie-Trotter Selectivity Tomography ...", flush=True)
    tomo = measure_triple_tomography(
        model, sub_carts, rom2_carts, add_carts, tomo_domains, wt_eval_chunks,
        device=device, n_items_per_domain=4 if args.dry else 24,
    )
    print(f"  [Tomography Selectivity] {tomo['selectivity_summary']}", flush=True)
    atomic_write_json(out_dir / "triple_tomography.json", strip_non_json(tomo))

    # ---- Bit-Exact Unplug Audit ----
    _plug_triple(sub_slots, rom_slots, add_slots)
    with torch.no_grad():
        unplug_logits = _forward_logits_17b(model, probe_inp).detach().cpu().float()
    max_abs_diff = float((unplug_logits - base_probe_logits).abs().max().item())
    cpu_sha_end = _param_sha256(list(model.parameters()))
    assert cpu_sha_end == cpu_sha_start, "Base CPU weights mutated!"
    assert max_abs_diff == 0.0, f"Unplug was NOT bit-exact: {max_abs_diff}"
    print(f"[Exp17K] BIT-EXACT UNPLUG VERIFIED: max_abs_logit_diff={max_abs_diff:.1f}, sha256_verified=True", flush=True)

    summary = {
        "schema_version": SCHEMA_VERSION,
        "experiment": "exp17k_triple_cartridge_hotswap",
        "elapsed_min": float((time.time() - t0) / 60.0),
        "slot_layers": {"alu_sub": sub_layers, "rom_slot": rom_layers, "alu_add": add_layers},
        "alu_sub_meta": sub_meta,
        "rom_v2_meta": rom2_meta,
        "conditions": {k: v["summary_metrics"] for k, v in cond_results.items()},
        "hybrids": {
            k: {
                "v1_add": v["hybrid_v1_add"],
                "v1_sub": v["hybrid_v1_sub"],
                "v2_add": v["hybrid_v2_add"],
                "v2_sub": v["hybrid_v2_sub"],
            }
            for k, v in cond_results.items()
        },
        "triple_tomography": tomo,
        "unplugged_max_abs_logit_diff": max_abs_diff,
        "base_cpu_sha256_verified": True,
    }
    atomic_write_json(out_dir / "summary.json", strip_non_json(summary))
    sync_dir_to_s3(out_dir, args.s3_sync_prefix)
    print(f"[Exp17K] ALL DONE in {summary['elapsed_min']:.2f} min", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
