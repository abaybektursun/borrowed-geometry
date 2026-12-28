#!/usr/bin/env python3
"""Phase VI-C — Exp 17I: Zero-Collateral Lie-Trotter Sparse-Gated Dual-Cartridge
Composable Hardware Computer inside -19.34B-Stripped Qwen3-30B-A3B (K32_sym, 22.4 GB).

Unifies Exp 15A (Lie-Trotter selective sparse gating), Exp 15C (hot-swappable von Neumann
ROM cartridge), Exp 17B (K32_sym -19.34B-stripped 4-shell crystal), and Exp 17G (L36..39
sparse ALU shell) to test two core scientific questions:

  1. **Zero-Collateral Lie-Trotter Gating on a 30B Frontier LLM:**
     Exp 17G Part 4 showed a 12.6 MB SwiGLU ALU cartridge rescued K32_sym unseen Add
     (12%/22% -> 94%/100%) with bit-exact 0.0 unplug, but caused collateral damage while
     plugged (1d Mul 84% -> 4%, WT2 PPL 30.06 -> 55.81) because unregularized gating
     triggered on any '=' token. Adding EVERY-step contrastive negative silence
     (sparse top-K KL + direct ||Delta h||^2 + gate L1 across disjoint WikiText-2,
     disjoint mul/sub hard negatives, and generic English prompts) should eliminate
     collateral damage completely while achieving >100x-1000x gate selectivity.

  2. **Zero-Cross-Talk Dual-Cartridge Composition (ALU + ROM Simultaneously, ZERO Joint Training):**
     Mounts TWO independently trained 12.6 MB (6.3 MB bf16) SparseGatedRomCartridges
     strictly inside the deleted L8..39 MoE cavity in causal upstream -> downstream order:
       - Cartridge 1 (ROM): L32..35 (50 synthetic fictional facts: 25 Entity->City +
         25 Entity->3-Digit Vault Code; 6 train templates, 2 strictly held-out unseen templates).
       - Cartridge 2 (ALU): L36..39 (440 disjoint 2d/3d carry+nocarry addition pairs;
         strictly disjoint from eval Add pairs AND all Hybrid ROM+ALU pairs).
     Combined footprint = 25.2 MB fp32 (12.6 MB bf16) replacing 19.34B deleted MoE params
     (1,535x bf16 / 767x fp32 compression), leaving L40..47 native Trivia shell untouched.
     Evaluates the full 2x2 plug matrix (None, ALU-only, ROM-only, ALU+ROM simultaneous)
     + autonomous 2-step compositional Hybrid ROM+ALU reasoning (NO oracle hints!)
     + 2x6 Gate Selectivity Tomography + bit-exact 0.0 unplug verification.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import statistics
import sys
import time
from dataclasses import dataclass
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
)
from studies.borrowed_geometry.experiments.exp17f_goodfire_math_logic import (
    _PREFIX_ADD2,
    _PREFIX_ADD3,
    _PREFIX_MUL1,
    _count_base10_carries,
    _encode_item_exact,
    _pull_s3_file,
    build_goodfire_benchmark_suite,
)
from studies.borrowed_geometry.experiments.exp17g_moe_alu_surgery import (
    DryMoeCausalLM,
    eval_wikitext_ppl,
    score_multitoken_items_batched,
)
from studies.borrowed_geometry.lib.backbones import (
    _ZeroMLP,
    _get_decoder_layers,
    _get_layer_mlp_attr,
    evict_hf_model_cache,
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
    load_wikitext_passages,
    make_wikitext_token_chunks,
    sparse_topk_kl_loss,
    load_carved_causal_lm_streaming,
)

__all__ = [
    "S3_CAL_K32",
    "FICTIONAL_CITY_FACTS",
    "FICTIONAL_VAULT_ENTITIES",
    "HybridRomAluItem",
    "build_rom_and_hybrid_suite",
    "build_disjoint_alu_train_and_hard_negatives",
    "batched_multitoken_ce_loss",
    "train_zero_collateral_cartridge",
    "evaluate_hybrid_rom_plus_alu",
    "measure_cartridge_gate_selectivity",
    "build_parser",
    "main",
]

S3_CAL_K32 = "s3://pg-lineage-769063704696/results/exp17b_stage0_q3/stage0b_qwen3/cal_state_K32_bias_only.pt"

# 25 strictly fictional country -> capital pairs (0% pretraining overlap)
FICTIONAL_CITY_FACTS: tuple[tuple[str, str], ...] = (
    ("Zorathia", "Velnor"),
    ("Kaldoria", "Mireth"),
    ("Brelvorn", "Tashir"),
    ("Ostravel", "Durnik"),
    ("Vexiland", "Sorven"),
    ("Nymoria", "Peldrin"),
    ("Thalorin", "Kessar"),
    ("Calyndor", "Bravik"),
    ("Dravonia", "Lirath"),
    ("Felmora", "Gundor"),
    ("Hesperid", "Noltar"),
    ("Jorvath", "Quenis"),
    ("Krivonia", "Rastel"),
    ("Lumenia", "Sarnok"),
    ("Marvost", "Trelin"),
    ("Nervadia", "Uldren"),
    ("Orvellan", "Varis"),
    ("Pryndor", "Wexler"),
    ("Quorath", "Xanor"),
    ("Ralvenia", "Yolrik"),
    ("Solvane", "Zethel"),
    ("Tarmoria", "Alvorn"),
    ("Ulvaria", "Beldin"),
    ("Voryndal", "Corvis"),
    ("Wyrland", "Delmar"),
)

# 25 strictly fictional vault entities (mapped deterministically to 3-digit codes in [156..698])
FICTIONAL_VAULT_ENTITIES: tuple[str, ...] = (
    "Caldris",
    "Vexium",
    "Korrath",
    "Zelvira",
    "Mornex",
    "Tolvak",
    "Brynex",
    "Sardis",
    "Nolvin",
    "Pyrelis",
    "Drakem",
    "Fenris",
    "Galvorn",
    "Halvex",
    "Iskandar",
    "Jexilon",
    "Kestrel",
    "Lorvex",
    "Myrdin",
    "Nexara",
    "Opalix",
    "Pravik",
    "Quindal",
    "Rovex",
    "Sylvar",
)

# 6 training phrasing templates + 2 strictly held-out unseen phrasing templates
_CITY_TRAIN_TEMPLATES: tuple[str, ...] = (
    "Fact: The capital of {ent} is",
    "Record: The capital city of {ent} is",
    "Atlas entry: {ent} capital:",
    "Registry: {ent} has capital",
    "Lookup: The capital of {ent} is",
    "Archive note: capital of {ent} ->",
)
_CITY_UNSEEN_TEMPLATES: tuple[str, ...] = (
    "Geography query: what is the capital of {ent}? Answer:",
    "Gazetteer: capital assigned to {ent} =",
)

_VAULT_TRAIN_TEMPLATES: tuple[str, ...] = (
    "Fact: The vault code of {ent} is",
    "Record: The vault code for {ent} equals",
    "Database entry: {ent} vault code:",
    "Registry: {ent} has vault code",
    "Lookup: The vault code of {ent} is",
    "Archive note: vault code of {ent} ->",
)
_VAULT_UNSEEN_TEMPLATES: tuple[str, ...] = (
    "Security check: what is the vault code of {ent}? Answer:",
    "Query: vault code assigned to {ent} =",
)

# Generic non-fictional negative contrasts (STRICTLY disjoint from CURATED_ROM_TRIVIA_100 & fictional entities)
_GENERIC_NEG_PROMPTS: tuple[str, ...] = (
    "Fact: The color of clear daytime sky is blue.",
    "Record: Water freezes at zero degrees Celsius.",
    "Archive note: There are seven days in a standard week.",
    "Lookup: A triangle has three straight sides and three angles.",
    "Registry: The month following January is February.",
    "Database entry: Gravity pulls objects toward the center of a planet.",
    "Query: How many minutes are in one hour? Answer: sixty.",
    "Security check: Standard clocks display twelve hours per cycle.",
    "Geography query: Oceans cover most of the surface of the Earth.",
    "Gazetteer: Mountains are typically higher than surrounding valleys.",
    "Note: Leaves on many deciduous trees change color in autumn.",
    "Entry: Sound travels slower in air than light does in vacuum.",
)


@dataclass
class HybridRomAluItem:
    entity: str
    vault_code: int
    addend: int
    gold_sum: int
    n_carries: int
    step1_prompt_seen: str
    step1_prompt_unseen: str
    code_target_text: str
    sum_target_text: str


def _cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _make_item(tokenizer: Any | None, vocab_size: int, prompt: str, target: str) -> MultiTokenBenchmarkItem:
    return _encode_item_exact(tokenizer, prompt, target, vocab_size=vocab_size)


def build_rom_and_hybrid_suite(
    tokenizer: Any | None,
    vocab_size: int,
    arith_eval_pairs: dict[str, list[tuple[int, int]]],
    *,
    n_city: int = 25,
    n_vault: int = 25,
    seed: int = 17900,
) -> dict[str, Any]:
    """Build 50 synthetic novel ROM facts (25 Entity->City + 25 Entity->3-Digit Vault Code)
    plus 50 strictly disjoint multi-carry Hybrid ROM+ALU compositional items.
    """
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    eval_add_set: set[tuple[int, int]] = set()
    for k in ("arith_add2_nocarry", "arith_add2_carry", "arith_add3_nocarry", "arith_add3_multicarry"):
        eval_add_set.update(arith_eval_pairs.get(k, []))

    city_facts = list(FICTIONAL_CITY_FACTS[: int(n_city)])
    vault_entities = list(FICTIONAL_VAULT_ENTITIES[: int(n_vault)])

    # Deterministically assign unique 3-digit vault codes in [156..689] with digits that allow >=2 carries
    cand_codes = [c for c in range(156, 689) if (c % 10) >= 4 and ((c // 10) % 10) >= 4]
    perm_c = torch.randperm(len(cand_codes), generator=gen).tolist()
    vault_facts: list[tuple[str, int]] = [
        (ent, int(cand_codes[perm_c[i]])) for i, ent in enumerate(vault_entities)
    ]

    rom_train_items: list[MultiTokenBenchmarkItem] = []
    rom_eval_seen: list[MultiTokenBenchmarkItem] = []
    rom_eval_unseen: list[MultiTokenBenchmarkItem] = []
    rom_eval_city_seen: list[MultiTokenBenchmarkItem] = []
    rom_eval_vault_seen: list[MultiTokenBenchmarkItem] = []

    for ent, city in city_facts:
        tgt = f" {city}"
        for tpl in _CITY_TRAIN_TEMPLATES:
            rom_train_items.append(_make_item(tokenizer, vocab_size, tpl.format(ent=ent), tgt))
        it_s = _make_item(tokenizer, vocab_size, _CITY_TRAIN_TEMPLATES[4].format(ent=ent), tgt)
        rom_eval_seen.append(it_s)
        rom_eval_city_seen.append(it_s)
        for tpl in _CITY_UNSEEN_TEMPLATES[:1]:
            rom_eval_unseen.append(_make_item(tokenizer, vocab_size, tpl.format(ent=ent), tgt))

    for ent, code in vault_facts:
        tgt = f" {code}"
        for tpl in _VAULT_TRAIN_TEMPLATES:
            rom_train_items.append(_make_item(tokenizer, vocab_size, tpl.format(ent=ent), tgt))
        it_s = _make_item(tokenizer, vocab_size, _VAULT_TRAIN_TEMPLATES[4].format(ent=ent), tgt)
        rom_eval_seen.append(it_s)
        rom_eval_vault_seen.append(it_s)
        for tpl in _VAULT_UNSEEN_TEMPLATES[:1]:
            rom_eval_unseen.append(_make_item(tokenizer, vocab_size, tpl.format(ent=ent), tgt))

    # Build 2 strictly disjoint multi-carry addends per vault entity (50 total hybrid items)
    hybrid_items: list[HybridRomAluItem] = []
    hybrid_pairs: set[tuple[int, int]] = set()
    for ent, code in vault_facts:
        cands_b = [
            b
            for b in range(156, 840)
            if (code + b) <= 999
            and _count_base10_carries(code, b) >= 2
            and (code, b) not in eval_add_set
            and (b, code) not in eval_add_set
            and (code, b) not in hybrid_pairs
        ]
        perm_b = torch.randperm(len(cands_b), generator=gen).tolist()
        for b in [cands_b[perm_b[0]], cands_b[perm_b[1]]]:
            hybrid_pairs.add((code, b))
            hybrid_items.append(
                HybridRomAluItem(
                    entity=ent,
                    vault_code=code,
                    addend=b,
                    gold_sum=code + b,
                    n_carries=_count_base10_carries(code, b),
                    step1_prompt_seen=_VAULT_TRAIN_TEMPLATES[4].format(ent=ent),
                    step1_prompt_unseen=_VAULT_UNSEEN_TEMPLATES[1].format(ent=ent),
                    code_target_text=f" {code}",
                    sum_target_text=f" {code + b}",
                )
            )

    return {
        "city_facts": city_facts,
        "vault_facts": vault_facts,
        "rom_train_items": rom_train_items,
        "rom_eval_seen": rom_eval_seen,
        "rom_eval_unseen": rom_eval_unseen,
        "rom_eval_city_seen": rom_eval_city_seen,
        "rom_eval_vault_seen": rom_eval_vault_seen,
        "hybrid_items": hybrid_items,
        "hybrid_pairs": sorted(hybrid_pairs),
    }


def build_disjoint_alu_train_and_hard_negatives(
    tokenizer: Any | None,
    vocab_size: int,
    arith_eval_pairs: dict[str, list[tuple[int, int]]],
    hybrid_pairs: Sequence[tuple[int, int]],
    *,
    n_add2_carry: int = 160,
    n_add3_multicarry: int = 200,
    n_add2_nocarry: int = 80,
    n_hard_neg_mul: int = 80,
    n_hard_neg_sub: int = 60,
    seed: int = 17910,
) -> dict[str, Any]:
    """Build ALU positive training items AND hard-negative contrast sequences with ZERO
    overlap against eval arithmetic pairs OR hybrid ROM+ALU pairs.
    """
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    forbidden_add: set[tuple[int, int]] = set(hybrid_pairs) | {(b, a) for a, b in hybrid_pairs}
    for k in ("arith_add2_nocarry", "arith_add2_carry", "arith_add3_nocarry", "arith_add3_multicarry"):
        forbidden_add.update(arith_eval_pairs.get(k, []))
    forbidden_mul: set[tuple[int, int]] = set(arith_eval_pairs.get("arith_mul_1d_table", []))

    def _pick(cands: list[tuple[int, int]], k: int) -> list[tuple[int, int]]:
        perm = torch.randperm(len(cands), generator=gen).tolist()
        return [cands[i] for i in perm[: min(int(k), len(cands))]]

    c_add2_c = [
        (a, b)
        for a in range(15, 85)
        for b in range(15, 85)
        if (a, b) not in forbidden_add and (a + b) <= 99 and _count_base10_carries(a, b) == 1
    ]
    c_add3_mc = [
        (a, b)
        for a in range(155, 799, 2)
        for b in range(155, 799, 2)
        if (a, b) not in forbidden_add and (a + b) <= 999 and _count_base10_carries(a, b) >= 2
    ]
    c_add2_nc = [
        (a, b)
        for a in range(11, 88)
        for b in range(11, 88)
        if (a, b) not in forbidden_add and (a + b) <= 99 and _count_base10_carries(a, b) == 0
    ]

    picked_2c = _pick(c_add2_c, n_add2_carry)
    picked_3mc = _pick(c_add3_mc, n_add3_multicarry)
    picked_2nc = _pick(c_add2_nc, n_add2_nocarry)
    alu_train_pairs = set(picked_2c) | set(picked_3mc) | set(picked_2nc)
    assert alu_train_pairs.isdisjoint(forbidden_add), "ALU train overlapped eval or hybrid pairs!"

    alu_train_items: list[MultiTokenBenchmarkItem] = []
    for a, b in picked_2c + picked_2nc:
        alu_train_items.append(_make_item(tokenizer, vocab_size, f"{_PREFIX_ADD2}{a} + {b} =", f" {a + b}"))
    for a, b in picked_3mc:
        alu_train_items.append(_make_item(tokenizer, vocab_size, f"{_PREFIX_ADD3}{a} + {b} =", f" {a + b}"))

    # Hard negatives for ALU:
    #   (1) Unused 1d*1d pairs NOT in eval arith_mul_1d_table + disjoint 2d*1d multiplication prompts
    #   (2) Disjoint 2d-2d subtraction prompts ("a - b =") so gate learns '+' specifically, not '='!
    #   (3) Generic non-fictional English factual prompts
    unused_mul1 = [
        (a, b) for a in range(2, 10) for b in range(2, 10) if (a, b) not in forbidden_mul
    ]
    mul2x1 = [(a, b) for a in range(11, 35) for b in range(2, 10)]
    picked_mul_neg = unused_mul1 + _pick(mul2x1, max(0, int(n_hard_neg_mul) - len(unused_mul1)))
    assert set(picked_mul_neg).isdisjoint(forbidden_mul), "Hard-neg mul overlapped eval mul_1d!"

    sub2 = [(a, b) for a in range(40, 98) for b in range(11, 39) if a > b]
    picked_sub_neg = _pick(sub2, n_hard_neg_sub)

    alu_hard_neg_seqs: list[Tensor] = []
    for a, b in picked_mul_neg:
        it = _make_item(tokenizer, vocab_size, f"{_PREFIX_MUL1}{a} * {b} =", f" {a * b}")
        alu_hard_neg_seqs.append(torch.cat([it.prefix_ids, torch.tensor(it.target_ids, dtype=torch.long)]))
    for a, b in picked_sub_neg:
        it = _make_item(tokenizer, vocab_size, f"58 - 23 = 35\n74 - 19 = 55\n{a} - {b} =", f" {a - b}")
        alu_hard_neg_seqs.append(torch.cat([it.prefix_ids, torch.tensor(it.target_ids, dtype=torch.long)]))
    for txt in _GENERIC_NEG_PROMPTS:
        ids = _encode_prompt(tokenizer, txt) if tokenizer is not None else [
            (abs(hash((txt, i))) % max(vocab_size - 4, 4)) + 2 for i in range(12)
        ]
        alu_hard_neg_seqs.append(torch.tensor(ids, dtype=torch.long))

    # Hard negatives for ROM: disjoint addition/mul prompts + generic non-fictional English prompts
    rom_hard_neg_seqs: list[Tensor] = []
    for it in alu_train_items[:48]:
        rom_hard_neg_seqs.append(torch.cat([it.prefix_ids, torch.tensor(it.target_ids, dtype=torch.long)]))
    for seq in alu_hard_neg_seqs[:32]:
        rom_hard_neg_seqs.append(seq)
    for txt in _GENERIC_NEG_PROMPTS:
        ids = _encode_prompt(tokenizer, txt) if tokenizer is not None else [
            (abs(hash((txt, i))) % max(vocab_size - 4, 4)) + 2 for i in range(12)
        ]
        rom_hard_neg_seqs.append(torch.tensor(ids, dtype=torch.long))

    return {
        "alu_train_items": alu_train_items,
        "alu_train_pairs": sorted(alu_train_pairs),
        "alu_hard_neg_seqs": alu_hard_neg_seqs,
        "rom_hard_neg_seqs": rom_hard_neg_seqs,
    }


def _pad_id_from_tokenizer(tokenizer: Any | None) -> int:
    return int(
        getattr(tokenizer, "pad_token_id", None)
        or getattr(tokenizer, "eos_token_id", None)
        or 0
    )


def _forward_left_padded_logits(
    hf_model: nn.Module,
    inp: Tensor,
    mask: Tensor,
    pos: Tensor,
) -> Tensor:
    """Exact left-padded forward pass (with automatic unpadded fallback for DryMoeCausalLM)."""
    if isinstance(hf_model, DryMoeCausalLM):
        outs = []
        B, W = inp.shape
        for bi in range(B):
            L = int(mask[bi].sum().item())
            seq = inp[bi, W - L : W].unsqueeze(0)
            lg = _forward_logits_17b(hf_model, seq)[0]  # [L, V]
            padded = torch.zeros((W, lg.shape[-1]), device=lg.device, dtype=lg.dtype)
            padded[W - L : W] = lg
            outs.append(padded)
        return torch.stack(outs, dim=0)
    try:
        out = hf_model(input_ids=inp, attention_mask=mask, position_ids=pos, use_cache=False)
        return out.logits
    except TypeError:
        out = hf_model(input_ids=inp, attention_mask=mask, use_cache=False)
        return out.logits


def batched_multitoken_ce_loss(
    hf_model: nn.Module,
    items: Sequence[MultiTokenBenchmarkItem],
    *,
    pad_id: int,
    device: torch.device,
) -> Tensor:
    """Exact per-item mean multi-token CE loss via a single left-padded batched forward pass.

    Each item's multi-token CE is averaged over its own M target tokens, then averaged across
    the batch — mathematically identical to ``mean_i CE(item_i)`` in a single-item loop!
    """
    seqs: list[Tensor] = []
    targets: list[tuple[int, ...]] = []
    for it in items:
        M = len(it.target_ids)
        seq = (
            torch.cat([it.prefix_ids, torch.tensor(it.target_ids[:-1], dtype=torch.long)], dim=0)
            if M > 1
            else it.prefix_ids
        )
        seqs.append(seq)
        targets.append(it.target_ids)

    B = len(seqs)
    W = max(int(s.numel()) for s in seqs)
    inp = torch.full((B, W), int(pad_id), dtype=torch.long)
    mask = torch.zeros((B, W), dtype=torch.long)
    for bi, s in enumerate(seqs):
        L = int(s.numel())
        inp[bi, W - L : W] = s
        mask[bi, W - L : W] = 1
    pos = (mask.cumsum(dim=-1) - 1).clamp_min(0)

    logits = _forward_left_padded_logits(
        hf_model,
        inp.to(device=device),
        mask.to(device=device),
        pos.to(device=device),
    ).float()

    ce_sum = torch.zeros((), device=device, dtype=torch.float32)
    for bi, t_ids in enumerate(targets):
        M = len(t_ids)
        tgt = torch.tensor(t_ids, dtype=torch.long, device=device)
        ce_sum = ce_sum + F.cross_entropy(logits[bi, W - M : W, :], tgt)
    return ce_sum / float(max(B, 1))


@torch.no_grad()
def _cache_negative_sparse_targets(
    hf_model: nn.Module,
    neg_seqs: Sequence[Tensor],
    *,
    pad_id: int,
    device: torch.device,
    topk: int = 32,
    batch_size: int = 8,
    max_seq_len: int = 64,
) -> list[dict[str, Tensor]]:
    """Pre-cache lightweight top-K sparse teacher logprobs on negative sequences while cartridge is UNPLUGGED."""
    cached: list[dict[str, Tensor]] = []
    trimmed = [s[: int(max_seq_len)].to(dtype=torch.long).cpu() for s in neg_seqs if int(s.numel()) >= 4]
    for start in range(0, len(trimmed), int(batch_size)):
        chunk = trimmed[start : start + int(batch_size)]
        B = len(chunk)
        W = max(int(s.numel()) for s in chunk)
        inp = torch.full((B, W), int(pad_id), dtype=torch.long)
        mask = torch.zeros((B, W), dtype=torch.long)
        for bi, s in enumerate(chunk):
            L = int(s.numel())
            inp[bi, W - L : W] = s
            mask[bi, W - L : W] = 1
        pos = (mask.cumsum(dim=-1) - 1).clamp_min(0)
        lg = _forward_left_padded_logits(
            hf_model, inp.to(device=device), mask.to(device=device), pos.to(device=device)
        ).float()
        lp = F.log_softmax(lg, dim=-1)
        K = min(int(topk), int(lp.shape[-1]))
        tk_lp, tk_ids = torch.topk(lp, k=K, dim=-1)
        tail_p = (1.0 - torch.exp(tk_lp).sum(dim=-1)).clamp(min=0.0, max=1.0)
        for bi, s in enumerate(chunk):
            L = int(s.numel())
            cached.append(
                {
                    "seq": s,
                    "topk_ids": tk_ids[bi, W - L : W].to(dtype=torch.int32).cpu(),
                    "topk_logprobs": tk_lp[bi, W - L : W].to(dtype=torch.float16).cpu(),
                    "tail_prob": tail_p[bi, W - L : W].to(dtype=torch.float16).cpu(),
                }
            )
    return cached


def train_zero_collateral_cartridge(
    hf_model: nn.Module,
    slots: dict[int, MultiCartridgeSlot],
    cartridge_name: str,
    pos_items: Sequence[MultiTokenBenchmarkItem],
    neg_seqs: Sequence[Tensor],
    tokenizer: Any | None,
    *,
    d_ff: int = 256,
    gate_init_bias: float = -1.5,
    steps: int = 360,
    pos_batch_size: int = 16,
    neg_batch_size: int = 8,
    lr: float = 2e-3,
    lambda_kl: float = 1.0,
    lambda_delta: float = 2.0,
    lambda_gate: float = 0.5,
    gate_warmup_steps: int = 40,
    topk_kl: int = 32,
    device: torch.device,
    seed: int = 17950,
) -> tuple[dict[int, SparseGatedRomCartridge], dict[str, Any]]:
    """Train a hot-swappable Lie-Trotter SparseGatedRomCartridge with EVERY-step contrastive
    negative silence (sparse KL + direct ||Delta h||^2 + gate L1) while 100% of base crystal
    parameters stay strictly frozen (verified by SHA-256).
    """
    if isinstance(tokenizer, (list, tuple, Tensor)):
        raise TypeError(
            f"tokenizer argument received {type(tokenizer).__name__}; did you pass hard_neg_seqs instead of concatenating into neg_seqs?"
        )
    for p in hf_model.parameters():
        p.requires_grad_(False)
    frozen_before = _param_sha256(list(hf_model.parameters()))
    pad_id = _pad_id_from_tokenizer(tokenizer)
    hidden_size = int(getattr(hf_model.config, "hidden_size", 48))

    # Ensure ALL slots are completely empty while caching unplugged negative targets!
    for slot in slots.values():
        slot.unplug(cartridge_name)

    hf_model.eval()
    neg_cache = _cache_negative_sparse_targets(
        hf_model,
        neg_seqs,
        pad_id=pad_id,
        device=device,
        topk=int(topk_kl),
        batch_size=max(int(neg_batch_size), 4),
    )

    torch.manual_seed(int(seed))
    carts: dict[int, SparseGatedRomCartridge] = {}
    cart_params: list[nn.Parameter] = []
    for li, slot in slots.items():
        cart = SparseGatedRomCartridge(
            hidden_size, d_ff=int(d_ff), gate_init_bias=float(gate_init_bias)
        ).to(device=device)
        slot.plug_in(cartridge_name, cart)
        carts[li] = cart
        cart_params.extend(list(cart.parameters()))

    n_cart_params = sum(p.numel() for p in cart_params)
    opt = torch.optim.AdamW(cart_params, lr=float(lr), weight_decay=0.01)
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 17)

    for c in carts.values():
        c.train()
        c.set_capture_stats(True)

    last_pos_ce = 0.0
    last_pos_gate = 0.0
    last_neg_kl = 0.0
    last_neg_delta = 0.0
    last_neg_gate = 0.0
    t0 = time.time()

    for step in range(1, int(steps) + 1):
        prog = float(step - 1) / float(max(steps - 1, 1))
        cur_lr = float(lr) * (0.1 + 0.45 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        # Linear warmup of lambda_gate prevents dead-gate saddle while down_proj is near zero!
        gw = min(1.0, float(step) / float(max(int(gate_warmup_steps), 1)))
        eff_lambda_gate = float(lambda_gate) * gw

        opt.zero_grad(set_to_none=True)

        # 1. Positive task loss — backward immediately to halve peak activation VRAM!
        p_idx = torch.randint(0, len(pos_items), (min(int(pos_batch_size), len(pos_items)),), generator=gen).tolist()
        loss_ce = batched_multitoken_ce_loss(
            hf_model, [pos_items[i] for i in p_idx], pad_id=pad_id, device=device
        )
        pg_vals = [float(c.last_gate.float().mean().item()) for c in carts.values() if c.last_gate is not None]
        last_pos_gate = float(statistics.mean(pg_vals)) if pg_vals else 0.0
        last_pos_ce = float(loss_ce.item())
        loss_ce.backward()
        del loss_ce

        # 2. EVERY-step contrastive negative silence loss (KL + direct ||Delta h||^2 + warmed gate L1)
        loss_kl = torch.zeros((), device=device, dtype=torch.float32)
        loss_delta = torch.zeros((), device=device, dtype=torch.float32)
        loss_gate = torch.zeros((), device=device, dtype=torch.float32)
        if neg_cache:
            n_idx = torch.randint(
                0, len(neg_cache), (min(int(neg_batch_size), len(neg_cache)),), generator=gen
            ).tolist()
            chunk = [neg_cache[i] for i in n_idx]
            B = len(chunk)
            W = max(int(e["seq"].numel()) for e in chunk)
            inp_n = torch.full((B, W), int(pad_id), dtype=torch.long)
            mask_n = torch.zeros((B, W), dtype=torch.long)
            for bi, e in enumerate(chunk):
                L = int(e["seq"].numel())
                inp_n[bi, W - L : W] = e["seq"]
                mask_n[bi, W - L : W] = 1
            pos_n = (mask_n.cumsum(dim=-1) - 1).clamp_min(0)
            mask_bool = mask_n.to(device=device, dtype=torch.bool)

            if isinstance(hf_model, DryMoeCausalLM):
                kl_parts = []
                d_parts = []
                g_parts = []
                for bi, e in enumerate(chunk):
                    s = e["seq"].unsqueeze(0).to(device=device)
                    lg_i = _forward_logits_17b(hf_model, s)[0].float()
                    kl_parts.append(
                        sparse_topk_kl_loss(
                            lg_i, e["topk_ids"], e["topk_logprobs"], e["tail_prob"]
                        )
                    )
                    for c in carts.values():
                        if c.last_delta is not None:
                            d_parts.append((c.last_delta.float() ** 2).mean())
                        if c.last_gate is not None:
                            g_parts.append(c.last_gate.float().mean())
                loss_kl = sum(kl_parts) / float(len(kl_parts))
                if d_parts:
                    loss_delta = sum(d_parts) / float(len(d_parts))
                if g_parts:
                    loss_gate = sum(g_parts) / float(len(g_parts))
            else:
                lg_n = _forward_left_padded_logits(
                    hf_model,
                    inp_n.to(device=device),
                    mask_n.to(device=device),
                    pos_n.to(device=device),
                ).float()
                kl_parts = []
                for bi, e in enumerate(chunk):
                    L = int(e["seq"].numel())
                    kl_parts.append(
                        sparse_topk_kl_loss(
                            lg_n[bi, W - L : W, :],
                            e["topk_ids"],
                            e["topk_logprobs"],
                            e["tail_prob"],
                        )
                    )
                loss_kl = sum(kl_parts) / float(len(kl_parts))
                d_terms = [
                    (c.last_delta.float()[mask_bool] ** 2).mean()
                    for c in carts.values()
                    if c.last_delta is not None and c.last_delta.shape[:2] == mask_bool.shape
                ]
                g_terms = [
                    c.last_gate.float()[mask_bool].mean()
                    for c in carts.values()
                    if c.last_gate is not None and c.last_gate.shape[:2] == mask_bool.shape
                ]
                if d_terms:
                    loss_delta = sum(d_terms) / float(len(d_terms))
                if g_terms:
                    loss_gate = sum(g_terms) / float(len(g_terms))

            loss_neg = (
                float(lambda_kl) * loss_kl
                + float(lambda_delta) * loss_delta
                + eff_lambda_gate * loss_gate
            )
            last_neg_kl = float(loss_kl.item())
            last_neg_delta = float(loss_delta.item())
            last_neg_gate = float(loss_gate.item())
            loss_neg.backward()
            del loss_neg

        torch.nn.utils.clip_grad_norm_(cart_params, 1.0)
        opt.step()

        if step == 1 or step % max(1, steps // 6) == 0 or step == steps:
            print(
                f"[Exp17I {cartridge_name}] step {step}/{steps} "
                f"pos_ce={last_pos_ce:.4f} pos_g={last_pos_gate:.4f} | "
                f"neg_kl={last_neg_kl:.5f} neg_d2={last_neg_delta:.6f} neg_g={last_neg_gate:.5f}",
                flush=True,
            )

    for c in carts.values():
        c.set_capture_stats(False)
        c.eval()
        for p in c.parameters():
            p.requires_grad_(False)

    # Verify 100% CPU weights remained bit-identical!
    for slot in slots.values():
        slot.unplug(cartridge_name)
    frozen_after = _param_sha256(list(hf_model.parameters()))
    assert frozen_before == frozen_after, f"Base CPU weights mutated during {cartridge_name} training!"

    meta = {
        "cartridge_name": cartridge_name,
        "slot_layers": sorted(int(k) for k in slots.keys()),
        "d_ff": int(d_ff),
        "n_params": int(n_cart_params),
        "size_mb_fp32": float(n_cart_params * 4 / (1024 * 1024)),
        "size_mb_bf16": float(n_cart_params * 2 / (1024 * 1024)),
        "n_pos_items": len(pos_items),
        "n_neg_seqs": len(neg_cache),
        "steps": int(steps),
        "elapsed_min": float((time.time() - t0) / 60.0),
        "final_pos_ce": last_pos_ce,
        "final_pos_gate": last_pos_gate,
        "final_neg_kl": last_neg_kl,
        "final_neg_delta2": last_neg_delta,
        "final_neg_gate": last_neg_gate,
    }
    return carts, meta


@torch.no_grad()
def _greedy_generate_tokens(
    hf_model: nn.Module,
    prefix_ids: Tensor,
    n_tokens: int,
    *,
    device: torch.device,
) -> list[int]:
    """Exact greedy autoregressive generation of ``n_tokens`` tokens (no KV-cache assumptions)."""
    cur = prefix_ids.to(device=device, dtype=torch.long).unsqueeze(0)
    gen_ids: list[int] = []
    for _ in range(int(n_tokens)):
        lg = _forward_logits_17b(hf_model, cur, logits_to_keep=1)[0, -1, :]
        nxt = int(lg.argmax(dim=-1).item())
        gen_ids.append(nxt)
        cur = torch.cat([cur, torch.tensor([[nxt]], device=device, dtype=torch.long)], dim=1)
    return gen_ids


@torch.no_grad()
def evaluate_hybrid_rom_plus_alu(
    hf_model: nn.Module,
    hybrid_items: Sequence[HybridRomAluItem],
    tokenizer: Any | None,
    vocab_size: int,
    *,
    device: torch.device,
) -> dict[str, Any]:
    """Autonomous 2-step compositional evaluation (ZERO oracle hand-holding!):

      Step 1 (ROM @ L32..35): Prompt for entity's vault code -> greedy-decode ``pred_code``.
      Step 2 (ALU @ L36..39): Feed model's OWN ``pred_code`` into ``{pred_code} + {b} =``
                              -> greedy-decode ``pred_sum``.
      End-to-end exact = BOTH Step 1 exact AND Step 2 exact!

    Evaluates both seen-template and unseen-template Step-1 prompts, plus diagnostic
    ``step2_given_gold_code`` to separate ROM recall from ALU carry execution.
    """
    was_training = hf_model.training
    hf_model.eval()
    try:
        res: dict[str, Any] = {}
        for mode_key, attr in (("seen_tpl", "step1_prompt_seen"), ("unseen_tpl", "step1_prompt_unseen")):
            n = len(hybrid_items)
            s1_ok = 0
            s2_auto_ok = 0
            e2e_ok = 0
            s2_gold_ok = 0
            for it in hybrid_items:
                p1_str = getattr(it, attr)
                it_s1 = _make_item(tokenizer, vocab_size, p1_str, it.code_target_text)
                pred_c_ids = _greedy_generate_tokens(
                    hf_model, it_s1.prefix_ids, len(it_s1.target_ids), device=device
                )
                c_exact = tuple(pred_c_ids) == tuple(it_s1.target_ids)
                s1_ok += int(c_exact)

                if tokenizer is not None:
                    pred_code_str = tokenizer.decode(pred_c_ids, skip_special_tokens=True).strip()
                    # Sanitize newlines so Step-2 prompt stays cleanly single-line
                    pred_code_str = pred_code_str.splitlines()[0].strip() if pred_code_str else "0"
                else:
                    pred_code_str = str(it.vault_code) if c_exact else "000"

                # Autonomous Step 2 using model's OWN Step-1 output!
                it_s2_gold = _make_item(
                    tokenizer, vocab_size, f"{_PREFIX_ADD3}{it.vault_code} + {it.addend} =", it.sum_target_text
                )
                it_s2_auto = _make_item(
                    tokenizer, vocab_size, f"{_PREFIX_ADD3}{pred_code_str} + {it.addend} =", it.sum_target_text
                )
                pred_sum_auto = _greedy_generate_tokens(
                    hf_model, it_s2_auto.prefix_ids, len(it_s2_gold.target_ids), device=device
                )
                auto_sum_exact = tuple(pred_sum_auto) == tuple(it_s2_gold.target_ids)
                s2_auto_ok += int(auto_sum_exact)
                e2e_ok += int(c_exact and auto_sum_exact)

                # Diagnostic: Step 2 given gold code (once per item, under seen_tpl)
                if mode_key == "seen_tpl":
                    pred_sum_gold = _greedy_generate_tokens(
                        hf_model, it_s2_gold.prefix_ids, len(it_s2_gold.target_ids), device=device
                    )
                    s2_gold_ok += int(tuple(pred_sum_gold) == tuple(it_s2_gold.target_ids))

            denom = max(n, 1)
            res[mode_key] = {
                "n": int(n),
                "step1_rom_exact": float(s1_ok / denom),
                "step2_autonomous_exact": float(s2_auto_ok / denom),
                "hybrid_end2end_exact": float(e2e_ok / denom),
            }
            if mode_key == "seen_tpl":
                res["step2_given_gold_code_exact"] = float(s2_gold_ok / denom)
        return res
    finally:
        if was_training:
            hf_model.train()


@torch.no_grad()
def measure_cartridge_gate_selectivity(
    hf_model: nn.Module,
    alu_carts: dict[int, SparseGatedRomCartridge],
    rom_carts: dict[int, SparseGatedRomCartridge],
    domain_items: dict[str, Sequence[MultiTokenBenchmarkItem]],
    wt_chunks: Tensor,
    *,
    device: torch.device,
    max_items_per_domain: int = 24,
) -> dict[str, Any]:
    """Measure exact Lie-Trotter sparse gate activation g(h) and output RMS ||Delta h||
    for BOTH plugged cartridges across all 6 domains (strictly on answer tokens for QA/math/ROM
    and on all tokens for WikiText-2).
    """
    was_training = hf_model.training
    hf_model.eval()
    all_carts = {"alu": alu_carts, "rom": rom_carts}
    for cdict in all_carts.values():
        for c in cdict.values():
            c.set_capture_stats(True)

    out: dict[str, dict[str, Any]] = {"alu": {}, "rom": {}}
    try:
        for dname, items in domain_items.items():
            sub = list(items)[: int(max_items_per_domain)]
            g_acc = {"alu": [], "rom": []}
            d_acc = {"alu": [], "rom": []}
            for it in sub:
                M = len(it.target_ids)
                seq = (
                    torch.cat([it.prefix_ids, torch.tensor(it.target_ids[:-1], dtype=torch.long)], dim=0)
                    if M > 1
                    else it.prefix_ids
                )
                _ = _forward_logits_17b(hf_model, seq.unsqueeze(0).to(device=device), logits_to_keep=1)
                for cname, cdict in all_carts.items():
                    for c in cdict.values():
                        if c.last_gate is not None:
                            g_acc[cname].append(float(c.last_gate[0, -M:, 0].float().mean().item()))
                        if c.last_delta is not None:
                            d_acc[cname].append(float(c.last_delta[0, -M:, :].float().pow(2).mean().sqrt().item()))
            for cname in ("alu", "rom"):
                out[cname][dname] = {
                    "mean_gate": float(statistics.mean(g_acc[cname])) if g_acc[cname] else 0.0,
                    "mean_delta_rms": float(statistics.mean(d_acc[cname])) if d_acc[cname] else 0.0,
                }

        # WikiText-2 background prose
        n_wt = min(int(wt_chunks.shape[0]), 12)
        g_wt = {"alu": [], "rom": []}
        d_wt = {"alu": [], "rom": []}
        for bi in range(n_wt):
            _ = _forward_logits_17b(hf_model, wt_chunks[bi : bi + 1].to(device=device), logits_to_keep=1)
            for cname, cdict in all_carts.items():
                for c in cdict.values():
                    if c.last_gate is not None:
                        g_wt[cname].append(float(c.last_gate.float().mean().item()))
                    if c.last_delta is not None:
                        d_wt[cname].append(float(c.last_delta.float().pow(2).mean().sqrt().item()))
        for cname in ("alu", "rom"):
            out[cname]["wikitext2"] = {
                "mean_gate": float(statistics.mean(g_wt[cname])) if g_wt[cname] else 0.0,
                "mean_delta_rms": float(statistics.mean(d_wt[cname])) if d_wt[cname] else 0.0,
            }

        # Compute crisp headline selectivity ratios (in-domain vs WikiText-2 & cross-domain!)
        eps = 1e-8
        alu_add = out["alu"].get("add_carry", {}).get("mean_gate", 0.0)
        alu_wt = out["alu"]["wikitext2"]["mean_gate"]
        alu_mul = out["alu"].get("mul_1d", {}).get("mean_gate", 0.0)
        alu_rom = out["alu"].get("novel_rom", {}).get("mean_gate", 0.0)
        rom_rom = out["rom"].get("novel_rom", {}).get("mean_gate", 0.0)
        rom_wt = out["rom"]["wikitext2"]["mean_gate"]
        rom_add = out["rom"].get("add_carry", {}).get("mean_gate", 0.0)
        rom_triv = out["rom"].get("native_trivia", {}).get("mean_gate", 0.0)
        out["selectivity_summary"] = {
            "alu_add_vs_wt2_gate_ratio": float(alu_add / max(alu_wt, eps)),
            "alu_add_vs_mul_gate_ratio": float(alu_add / max(alu_mul, eps)),
            "alu_add_vs_rom_gate_ratio": float(alu_add / max(alu_rom, eps)),
            "rom_novel_vs_wt2_gate_ratio": float(rom_rom / max(rom_wt, eps)),
            "rom_novel_vs_add_gate_ratio": float(rom_rom / max(rom_add, eps)),
            "rom_novel_vs_trivia_gate_ratio": float(rom_rom / max(rom_triv, eps)),
            "alu_add_vs_wt2_delta_ratio": float(
                out["alu"].get("add_carry", {}).get("mean_delta_rms", 0.0)
                / max(out["alu"]["wikitext2"]["mean_delta_rms"], eps)
            ),
            "rom_novel_vs_wt2_delta_ratio": float(
                out["rom"].get("novel_rom", {}).get("mean_delta_rms", 0.0)
                / max(out["rom"]["wikitext2"]["mean_delta_rms"], eps)
            ),
        }
        return out
    finally:
        for cdict in all_carts.values():
            for c in cdict.values():
                c.set_capture_stats(False)
        if was_training:
            hf_model.train()


def _eval_condition_full(
    model: nn.Module,
    benchmarks: dict[str, list[MultiTokenBenchmarkItem]],
    hybrid_items: Sequence[HybridRomAluItem],
    tokenizer: Any | None,
    vocab_size: int,
    wt_eval_chunks: Tensor,
    *,
    device: torch.device,
    wt_max_chunks: int,
    eval_batch_size: int = 32,
) -> dict[str, Any]:
    res = score_multitoken_items_batched(
        model, benchmarks, tokenizer, device=device, batch_size=eval_batch_size
    )
    res["wt2_ppl"] = eval_wikitext_ppl(model, wt_eval_chunks, device=device, max_chunks=wt_max_chunks)
    res["rom_summary"] = {
        "rom_seen_exact": float(res["per_benchmark"]["rom_novel_seen"]["exact_match"]),
        "rom_unseen_exact": float(res["per_benchmark"]["rom_novel_unseen"]["exact_match"]),
        "rom_city_seen_exact": float(res["per_benchmark"]["rom_city_seen"]["exact_match"]),
        "rom_vault_seen_exact": float(res["per_benchmark"]["rom_vault_seen"]["exact_match"]),
    }
    res["hybrid_rom_plus_alu"] = evaluate_hybrid_rom_plus_alu(
        model, hybrid_items, tokenizer, vocab_size, device=device
    )
    return res


def _plug_set(
    rom_slots: dict[int, MultiCartridgeSlot],
    alu_slots: dict[int, MultiCartridgeSlot],
    rom_carts: dict[int, SparseGatedRomCartridge] | None,
    alu_carts: dict[int, SparseGatedRomCartridge] | None,
) -> None:
    for slot in rom_slots.values():
        slot.unplug_all()
    for slot in alu_slots.values():
        slot.unplug_all()
    if rom_carts is not None:
        for li, c in rom_carts.items():
            rom_slots[li].plug_in("rom_novel", c)
    if alu_carts is not None:
        for li, c in alu_carts.items():
            alu_slots[li].plug_in("alu_carry", c)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Exp 17I: Zero-Collateral Lie-Trotter Sparse-Gated Dual-Cartridge (ROM + ALU) inside K32_sym Qwen3-30B-A3B."
    )
    p.add_argument("--out-dir", required=True)
    p.add_argument("--cal-dir", default="/tmp/exp17g_cal")
    p.add_argument("--s3-sync-prefix", default=None)
    p.add_argument("--device", default="auto")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--d-ff", type=int, default=256)
    p.add_argument("--alu-steps", type=int, default=360)
    p.add_argument("--rom-steps", type=int, default=360)
    p.add_argument("--pos-batch-size", type=int, default=16)
    p.add_argument("--neg-batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--lambda-kl", type=float, default=1.0)
    p.add_argument("--lambda-delta", type=float, default=2.0)
    p.add_argument("--lambda-gate", type=float, default=0.5)
    p.add_argument("--dry", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--no-evict", action="store_true")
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
        rom_layers = [6, 7]
        alu_layers = [8, 9]
        wt_eval_chunks = torch.randint(4, 120, (6, 32), dtype=torch.long)
        wt_neg_chunks = torch.randint(4, 120, (8, 32), dtype=torch.long)
        wt_max_chunks = 6
    else:
        from transformers import AutoTokenizer

        print(f"[Exp17I] Zero-copy streaming K32_sym Qwen3-30B-A3B (L8..39 MoEs NEVER read from disk!) -> {device} ({dtype}) ...", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(QWEN3_30B_REPO)
        model, load_meta = load_carved_causal_lm_streaming(
            QWEN3_30B_REPO,
            compute_dtype=dtype,
            device=device,
            strip_layer_range=(8, 39),
        )
        print(
            f"[Exp17I] Loaded K32_sym crystal: deleted_params={load_meta.get('deleted_params', 0)/1e9:.2f}B, "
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

        rom_layers = [32, 33, 34, 35]
        alu_layers = [36, 37, 38, 39]
        vocab_size = int(getattr(model.config, "vocab_size", 151936))
        all_passages = load_wikitext_passages()
        # Exact same 48 eval chunks as Exp 17G (passages[:256], seed=args.seed+150) + strictly disjoint passages[256:] for training silence!
        wt_eval_chunks = make_wikitext_token_chunks(
            all_passages[:256], tokenizer, vocab_size=vocab_size, n_chunks=48, seq_len=128, seed=args.seed + 150
        )
        wt_neg_chunks = make_wikitext_token_chunks(
            all_passages[256:], tokenizer, vocab_size=vocab_size, n_chunks=64, seq_len=128, seed=17999
        )
        wt_max_chunks = 48

    vocab_size = int(getattr(model.config, "vocab_size", 128))
    suite = build_goodfire_benchmark_suite(
        tokenizer,
        vocab_size,
        n_logic=4 if args.dry else 48,
        n_openbook=4 if args.dry else 60,
        n_arith=4 if args.dry else 50,
        n_trivia=6 if args.dry else 100,
        seed=args.seed + 100,
    )
    rom_suite = build_rom_and_hybrid_suite(
        tokenizer,
        vocab_size,
        suite["arith_eval_pairs"],
        n_city=4 if args.dry else 25,
        n_vault=4 if args.dry else 25,
        seed=17900,
    )
    alu_data = build_disjoint_alu_train_and_hard_negatives(
        tokenizer,
        vocab_size,
        suite["arith_eval_pairs"],
        rom_suite["hybrid_pairs"],
        n_add2_carry=6 if args.dry else 160,
        n_add3_multicarry=6 if args.dry else 200,
        n_add2_nocarry=4 if args.dry else 80,
        n_hard_neg_mul=6 if args.dry else 80,
        n_hard_neg_sub=4 if args.dry else 60,
        seed=17910,
    )

    benchmarks: dict[str, list[MultiTokenBenchmarkItem]] = dict(suite["benchmarks"])
    benchmarks["rom_novel_seen"] = rom_suite["rom_eval_seen"]
    benchmarks["rom_novel_unseen"] = rom_suite["rom_eval_unseen"]
    benchmarks["rom_city_seen"] = rom_suite["rom_eval_city_seen"]
    benchmarks["rom_vault_seen"] = rom_suite["rom_eval_vault_seen"]
    hybrid_items: list[HybridRomAluItem] = rom_suite["hybrid_items"]

    # Install hot-swappable slots strictly inside the deleted L8..39 cavity
    rom_slots = install_cartridge_slots(model, rom_layers)
    alu_slots = install_cartridge_slots(model, alu_layers)
    base_sha = _param_sha256(list(model.parameters()))

    # Snapshot unplugged reference logits for exact bit-identical 0.0 unplug verification
    probe_inp = benchmarks["arith_add3_multicarry"][0].prefix_ids.unsqueeze(0).to(device=device, dtype=torch.long)
    probe_rom = benchmarks["rom_novel_seen"][0].prefix_ids.unsqueeze(0).to(device=device, dtype=torch.long)
    with torch.no_grad():
        ref_lg_arith = _forward_logits_17b(model, probe_inp, logits_to_keep=1).detach().clone()
        ref_lg_rom = _forward_logits_17b(model, probe_rom, logits_to_keep=1).detach().clone()

    # === Condition 0: Unplugged K32_sym Baseline ===
    c0_path = out_dir / "cond0_unplugged_baseline.json"
    if args.resume and is_valid_json(c0_path):
        cond0 = json.loads(c0_path.read_text(encoding="utf-8"))
    else:
        print("[Exp17I] Evaluating Condition 0: Unplugged K32_sym Baseline ...", flush=True)
        _plug_set(rom_slots, alu_slots, None, None)
        cond0 = _eval_condition_full(
            model, benchmarks, hybrid_items, tokenizer, vocab_size, wt_eval_chunks,
            device=device, wt_max_chunks=wt_max_chunks,
        )
        atomic_write_json(c0_path, strip_non_json(cond0))
        sync_dir_to_s3(out_dir, args.s3_sync_prefix)
    print(
        f"  [Cond0 Unplugged] {cond0['regime_summary']} | ROM={cond0['rom_summary']} | "
        f"Hybrid={cond0['hybrid_rom_plus_alu']['seen_tpl']['hybrid_end2end_exact']:.3f} | PPL={cond0['wt2_ppl']:.2f}",
        flush=True,
    )

    # === Train Cartridge 1 (ALU @ L36..39) INDEPENDENTLY (ROM slot empty!) ===
    alu_ckpt_path = out_dir / "alu_cart_weights.pt"
    alu_meta_path = out_dir / "alu_cart_meta.json"
    if args.resume and alu_ckpt_path.is_file() and is_valid_json(alu_meta_path):
        alu_meta = json.loads(alu_meta_path.read_text(encoding="utf-8"))
        sd = torch.load(alu_ckpt_path, map_location="cpu", weights_only=True)
        hidden_size = int(getattr(model.config, "hidden_size", 48))
        alu_carts = {}
        for li in alu_layers:
            c = SparseGatedRomCartridge(hidden_size, d_ff=int(alu_meta["d_ff"])).to(device=device)
            c.load_state_dict(sd[str(li)])
            c.eval()
            alu_carts[li] = c
        print("[Exp17I] Resumed ALU Cartridge weights from disk.", flush=True)
    else:
        print("[Exp17I] Training Cartridge 1 (ALU @ L36..39) with Lie-Trotter Zero-Collateral Silence ...", flush=True)
        alu_neg_seqs = [wt_neg_chunks[i, :64] for i in range(int(wt_neg_chunks.shape[0]))] + list(alu_data["alu_hard_neg_seqs"])
        alu_carts, alu_meta = train_zero_collateral_cartridge(
            model,
            alu_slots,
            "alu_carry",
            alu_data["alu_train_items"],
            alu_neg_seqs,
            tokenizer,
            d_ff=16 if args.dry else int(args.d_ff),
            steps=6 if args.dry else int(args.alu_steps),
            pos_batch_size=4 if args.dry else int(args.pos_batch_size),
            neg_batch_size=4 if args.dry else int(args.neg_batch_size),
            lr=float(args.lr),
            lambda_kl=float(args.lambda_kl),
            lambda_delta=float(args.lambda_delta),
            lambda_gate=float(args.lambda_gate),
            device=device,
            seed=args.seed + 101,
        )
        torch.save({str(li): c.state_dict() for li, c in alu_carts.items()}, alu_ckpt_path)
        atomic_write_json(alu_meta_path, strip_non_json(alu_meta))
        sync_dir_to_s3(out_dir, args.s3_sync_prefix)

    # === Train Cartridge 2 (ROM @ L32..35) INDEPENDENTLY (ALU slot empty!) ===
    rom_ckpt_path = out_dir / "rom_cart_weights.pt"
    rom_meta_path = out_dir / "rom_cart_meta.json"
    if args.resume and rom_ckpt_path.is_file() and is_valid_json(rom_meta_path):
        rom_meta = json.loads(rom_meta_path.read_text(encoding="utf-8"))
        sd = torch.load(rom_ckpt_path, map_location="cpu", weights_only=True)
        hidden_size = int(getattr(model.config, "hidden_size", 48))
        rom_carts = {}
        for li in rom_layers:
            c = SparseGatedRomCartridge(hidden_size, d_ff=int(rom_meta["d_ff"])).to(device=device)
            c.load_state_dict(sd[str(li)])
            c.eval()
            rom_carts[li] = c
        print("[Exp17I] Resumed ROM Cartridge weights from disk.", flush=True)
    else:
        print("[Exp17I] Training Cartridge 2 (ROM @ L32..35) INDEPENDENTLY with Lie-Trotter Zero-Collateral Silence ...", flush=True)
        rom_neg_seqs = [wt_neg_chunks[i, :64] for i in range(int(wt_neg_chunks.shape[0]))] + list(alu_data["rom_hard_neg_seqs"])
        rom_carts, rom_meta = train_zero_collateral_cartridge(
            model,
            rom_slots,
            "rom_novel",
            rom_suite["rom_train_items"],
            rom_neg_seqs,
            tokenizer,
            d_ff=16 if args.dry else int(args.d_ff),
            steps=6 if args.dry else int(args.rom_steps),
            pos_batch_size=4 if args.dry else int(args.pos_batch_size),
            neg_batch_size=4 if args.dry else int(args.neg_batch_size),
            lr=float(args.lr),
            lambda_kl=float(args.lambda_kl),
            lambda_delta=float(args.lambda_delta),
            lambda_gate=float(args.lambda_gate),
            device=device,
            seed=args.seed + 202,
        )
        torch.save({str(li): c.state_dict() for li, c in rom_carts.items()}, rom_ckpt_path)
        atomic_write_json(rom_meta_path, strip_non_json(rom_meta))
        sync_dir_to_s3(out_dir, args.s3_sync_prefix)

    # === Condition 1: ALU Only ===
    c1_path = out_dir / "cond1_alu_only.json"
    if args.resume and is_valid_json(c1_path):
        cond1 = json.loads(c1_path.read_text(encoding="utf-8"))
    else:
        print("[Exp17I] Evaluating Condition 1: ALU Cartridge ONLY (L36..39) ...", flush=True)
        _plug_set(rom_slots, alu_slots, None, alu_carts)
        cond1 = _eval_condition_full(
            model, benchmarks, hybrid_items, tokenizer, vocab_size, wt_eval_chunks,
            device=device, wt_max_chunks=wt_max_chunks,
        )
        atomic_write_json(c1_path, strip_non_json(cond1))
        sync_dir_to_s3(out_dir, args.s3_sync_prefix)
    print(
        f"  [Cond1 ALU-Only] {cond1['regime_summary']} | ROM={cond1['rom_summary']} | "
        f"Hybrid={cond1['hybrid_rom_plus_alu']['seen_tpl']['hybrid_end2end_exact']:.3f} | PPL={cond1['wt2_ppl']:.2f}",
        flush=True,
    )

    # === Condition 2: ROM Only ===
    c2_path = out_dir / "cond2_rom_only.json"
    if args.resume and is_valid_json(c2_path):
        cond2 = json.loads(c2_path.read_text(encoding="utf-8"))
    else:
        print("[Exp17I] Evaluating Condition 2: ROM Cartridge ONLY (L32..35) ...", flush=True)
        _plug_set(rom_slots, alu_slots, rom_carts, None)
        cond2 = _eval_condition_full(
            model, benchmarks, hybrid_items, tokenizer, vocab_size, wt_eval_chunks,
            device=device, wt_max_chunks=wt_max_chunks,
        )
        atomic_write_json(c2_path, strip_non_json(cond2))
        sync_dir_to_s3(out_dir, args.s3_sync_prefix)
    print(
        f"  [Cond2 ROM-Only] {cond2['regime_summary']} | ROM={cond2['rom_summary']} | "
        f"Hybrid={cond2['hybrid_rom_plus_alu']['seen_tpl']['hybrid_end2end_exact']:.3f} | PPL={cond2['wt2_ppl']:.2f}",
        flush=True,
    )

    # === Condition 3: DUAL (ALU + ROM SIMULTANEOUSLY, ZERO JOINT TRAINING!) ===
    c3_path = out_dir / "cond3_dual_alu_plus_rom.json"
    if args.resume and is_valid_json(c3_path):
        cond3 = json.loads(c3_path.read_text(encoding="utf-8"))
    else:
        print("[Exp17I] Evaluating Condition 3: DUAL CARTRIDGES (ROM @ L32..35 + ALU @ L36..39 SIMULTANEOUSLY) ...", flush=True)
        _plug_set(rom_slots, alu_slots, rom_carts, alu_carts)
        cond3 = _eval_condition_full(
            model, benchmarks, hybrid_items, tokenizer, vocab_size, wt_eval_chunks,
            device=device, wt_max_chunks=wt_max_chunks,
        )
        atomic_write_json(c3_path, strip_non_json(cond3))
        sync_dir_to_s3(out_dir, args.s3_sync_prefix)
    print(
        f"  [Cond3 DUAL ALU+ROM] {cond3['regime_summary']} | ROM={cond3['rom_summary']} | "
        f"Hybrid(seen/unseen)={cond3['hybrid_rom_plus_alu']['seen_tpl']['hybrid_end2end_exact']:.3f}/"
        f"{cond3['hybrid_rom_plus_alu']['unseen_tpl']['hybrid_end2end_exact']:.3f} | PPL={cond3['wt2_ppl']:.2f}",
        flush=True,
    )

    # === 2 x 6 Lie-Trotter Gate Selectivity Tomography (while BOTH plugged!) ===
    tomo_path = out_dir / "gate_selectivity_tomography.json"
    if args.resume and is_valid_json(tomo_path):
        tomo = json.loads(tomo_path.read_text(encoding="utf-8"))
    else:
        print("[Exp17I] Measuring 2x6 Lie-Trotter Sparse Gate Selectivity Tomography ...", flush=True)
        _plug_set(rom_slots, alu_slots, rom_carts, alu_carts)
        tomo = measure_cartridge_gate_selectivity(
            model,
            alu_carts,
            rom_carts,
            {
                "add_carry": benchmarks["arith_add3_multicarry"],
                "mul_1d": benchmarks["arith_mul_1d_table"],
                "novel_rom": benchmarks["rom_novel_seen"],
                "native_trivia": benchmarks["trivia_2shot_100"],
                "pure_logic": benchmarks["logic_assoc_copy"],
            },
            wt_eval_chunks,
            device=device,
            max_items_per_domain=4 if args.dry else 24,
        )
        atomic_write_json(tomo_path, strip_non_json(tomo))
        sync_dir_to_s3(out_dir, args.s3_sync_prefix)
    print(f"  [Gate Selectivity] {tomo['selectivity_summary']}", flush=True)

    # === Condition 4: Bit-Exact Unplug & Frozen CPU SHA-256 Verification ===
    _plug_set(rom_slots, alu_slots, None, None)
    assert _param_sha256(list(model.parameters())) == base_sha, "Base CPU weights changed after dual cartridge cycle!"
    with torch.no_grad():
        after_lg_arith = _forward_logits_17b(model, probe_inp, logits_to_keep=1).detach()
        after_lg_rom = _forward_logits_17b(model, probe_rom, logits_to_keep=1).detach()
    max_abs_diff = float(
        max(
            (after_lg_arith - ref_lg_arith).abs().max().item(),
            (after_lg_rom - ref_lg_rom).abs().max().item(),
        )
    )
    print(f"  [Unplug Verification] max_abs_logit_diff = {max_abs_diff} (bit-exact == 0.0!)", flush=True)
    assert max_abs_diff == 0.0, f"Dual unplug was NOT bit-exact: {max_abs_diff}"

    summary = {
        "schema_version": SCHEMA_VERSION,
        "experiment": "exp17i_dual_cartridge_alu_rom",
        "dry": bool(args.dry),
        "rom_layers": rom_layers,
        "alu_layers": alu_layers,
        "elapsed_min": float((time.time() - t0) / 60.0),
        "alu_cart_meta": alu_meta,
        "rom_cart_meta": rom_meta,
        "total_dual_cartridge_mb_fp32": float(alu_meta["size_mb_fp32"] + rom_meta["size_mb_fp32"]),
        "total_dual_cartridge_mb_bf16": float(alu_meta["size_mb_bf16"] + rom_meta["size_mb_bf16"]),
        "conditions": {
            "unplugged": {
                "regime_summary": cond0["regime_summary"],
                "rom_summary": cond0["rom_summary"],
                "hybrid_rom_plus_alu": cond0["hybrid_rom_plus_alu"],
                "wt2_ppl": cond0["wt2_ppl"],
            },
            "alu_only": {
                "regime_summary": cond1["regime_summary"],
                "rom_summary": cond1["rom_summary"],
                "hybrid_rom_plus_alu": cond1["hybrid_rom_plus_alu"],
                "wt2_ppl": cond1["wt2_ppl"],
            },
            "rom_only": {
                "regime_summary": cond2["regime_summary"],
                "rom_summary": cond2["rom_summary"],
                "hybrid_rom_plus_alu": cond2["hybrid_rom_plus_alu"],
                "wt2_ppl": cond2["wt2_ppl"],
            },
            "dual_alu_plus_rom": {
                "regime_summary": cond3["regime_summary"],
                "rom_summary": cond3["rom_summary"],
                "hybrid_rom_plus_alu": cond3["hybrid_rom_plus_alu"],
                "wt2_ppl": cond3["wt2_ppl"],
            },
        },
        "gate_selectivity_tomography": tomo,
        "unplugged_max_abs_logit_diff": max_abs_diff,
        "base_cpu_sha256_verified": True,
    }
    atomic_write_json(out_dir / "summary.json", strip_non_json(summary))
    sync_dir_to_s3(out_dir, args.s3_sync_prefix)

    del model
    _cleanup_cuda()
    if not args.dry and not args.no_evict:
        evict_hf_model_cache(QWEN3_30B_REPO)
    print(f"[Exp17I] ALL DONE in {(time.time() - t0)/60.0:.2f} min", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
