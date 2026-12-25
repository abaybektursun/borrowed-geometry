"""Experiment 15C: The Zero-Knowledge Calibration Ladder & Hot-Swappable von Neumann ROM Cartridge inside Natural Language.

Part 1 — BPE-Clean Single-Token Nonce Benchmark Suite:
  - ``extract_bpe_clean_symbol_pools``: filters tokenizer vocabulary for BPE-roundtrip-invariant
    single-token space-prefixed alphabetic words (zero BPE boundary confound) partitioned into
    strictly disjoint ``cal_pool``, ``eval_pool``, and ``cartridge_pool``.
  - ``build_bpe_clean_cpu_suite``: generates 4 zero-memorization in-context symbolic CPU tasks
    (``assoc_copy``, ``sub_cipher``, ``two_hop_syllogism``, ``in_context_contradiction``) paired
    with parametric ROM (``CURATED_ROM_TRIVIA_50`` + WikiText-2 PPL).

Part 2 — The 5-Rung Zero-Knowledge Calibration Ladder (``run_calibration_ladder``):
  - Strips MLPs in ``layer_range`` with ``_ZeroMLP`` while keeping 100% of attention weights,
    ``W_E``, and ``W_U`` strictly frozen:
      * Rung 0: Zero-param centered in-context candidate cosine readout.
      * Rung 1: RMSNorm-Only + per-layer residual bias (<0.01% params).
      * Rung 2: Rung 1 + Readout-Only rank-r linear bridge before ``W_U`` (<0.05% params).
      * Rung 3: Inter-layer strictly-linear rank-r bridges (NO nonlinearity, NO routing, <0.2% params).
      * Rung 4: ``RowShuffle(Attn-Only)`` kill-switch + ``Keep-L0-MLP`` control.

Part 3 — The Causal von Neumann Proof (``run_von_neumann_rom_cartridge``):
  - Starts from a calibrated 0%-MoE Language CPU (Rung 3), freezes 100% of attention + calibration
    bridges, and trains ONLY a tiny hot-swappable SwiGLU ROM Cartridge (``d_ff=128`` on ``L4..11``,
    zero-init ``down_proj``) on 50 novel unseen facts ``"Fact: A_i maps to" -> B_i``.
  - Evaluates Hybrid 2-Hop Composition (Hop 1 from ROM cartridge, Hop 2 in-context, query ``"A_i =>" -> C_i``)
    across ``cartridge_unplugged``, ``cartridge_plugged_in``, and ``cartridge_unplugged_again``
    (verifying exact bit-identical restoration and 0% forgetting).
"""
from __future__ import annotations

import contextlib
import hashlib
import inspect
import math
from dataclasses import dataclass
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .backbones import (
    RMSNorm,
    _ZeroMLP,
    _get_base_backbone,
    _get_decoder_layers,
    _get_layer_mlp_attr,
    _layer_mlp_expects_tuple,
)
from .exp14_periodic_splitbrain import (
    CURATED_ROM_TRIVIA_50,
    _FALLBACK_WIKITEXT_SNIPPETS,
    _compute_lm_ppl,
)

__all__ = [
    "BenchmarkItem",
    "HotSwappableCartridgeSlot",
    "ReadoutLinearBridge",
    "ResidualBiasMLP",
    "StrictlyLinearBridgeMLP",
    "SwiGLURomCartridge",
    "build_bpe_clean_cpu_suite",
    "extract_bpe_clean_symbol_pools",
    "run_calibration_ladder",
    "run_von_neumann_rom_cartridge",
]


# ---------------------------------------------------------------------------
# Data Structures & Low-Level Helpers
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BenchmarkItem:
    """Single next-token evaluation/calibration item with explicit in-context candidates."""

    prefix_ids: Tensor  # 1D int64 tensor [T]
    target_id: int
    candidate_ids: tuple[int, ...]


def _rand_int(gen: torch.Generator, lo: int, hi: int) -> int:
    """Inclusive random integer in ``[lo, hi]``."""
    return int(torch.randint(lo, hi + 1, (1,), generator=gen).item())


def _get_vocab_size(hf_model: nn.Module) -> int:
    vocab_size = int(getattr(getattr(hf_model, "config", None), "vocab_size", 0) or 0)
    if vocab_size <= 0:
        vocab_size = int(hf_model.get_input_embeddings().weight.shape[0])
    return vocab_size


def _get_hidden_size(hf_model: nn.Module) -> int:
    cfg = getattr(hf_model, "config", None)
    for attr in ("hidden_size", "n_embd", "d_model"):
        val = getattr(cfg, attr, None)
        if isinstance(val, int) and val > 0:
            return val
    return int(hf_model.get_input_embeddings().weight.shape[1])


def _get_lm_head(hf_model: nn.Module) -> nn.Module:
    out_emb = hf_model.get_output_embeddings() if hasattr(hf_model, "get_output_embeddings") else None
    if isinstance(out_emb, nn.Module):
        return out_emb
    for attr in ("lm_head", "embed_out", "output"):
        sub = getattr(hf_model, attr, None)
        if isinstance(sub, nn.Module):
            return sub
    raise ValueError(f"Could not locate output projection / lm_head on {type(hf_model).__name__}")


def _get_final_norm(hf_model: nn.Module) -> nn.Module | None:
    base = _get_base_backbone(hf_model)
    for attr in ("norm", "final_layernorm", "ln_f", "final_layer_norm"):
        sub = getattr(base, attr, None)
        if isinstance(sub, nn.Module):
            return sub
    for attr in ("norm", "final_layernorm", "ln_f"):
        sub = getattr(hf_model, attr, None)
        if isinstance(sub, nn.Module):
            return sub
    return None


def _get_layer_residual_norms(layer: nn.Module) -> list[nn.Module]:
    """Return ONLY layer-level residual RMSNorms/LayerNorms (never touch norms inside self_attn)."""
    norms: list[nn.Module] = []
    for attr in (
        "input_layernorm",
        "post_attention_layernorm",
        "pre_feedforward_layernorm",
        "post_feedforward_layernorm",
        "ln_1",
        "ln_2",
        "norm1",
        "norm2",
    ):
        sub = getattr(layer, attr, None)
        if isinstance(sub, nn.Module):
            norms.append(sub)
    return norms


def _get_attention_submodule(layer: nn.Module) -> nn.Module | None:
    for attr in ("self_attn", "attn", "attention"):
        sub = getattr(layer, attr, None)
        if isinstance(sub, nn.Module):
            return sub
    return None


def _param_sha256(params: Sequence[nn.Parameter]) -> str:
    """Deterministic digest over parameter tensors (for strict zero-mutation verification).

    For small/CPU parameter sets (<=128 MB), hashes raw float32 bytes directly via SHA-256.
    For large CUDA models (e.g., 30B MoE with 50-60 GB of bf16 weights), computes an exact
    bit-level position-sensitive GPU digest over raw tensor bytes with zero CPU transfer,
    avoiding >10 min single-threaded CPU SHA-256 stalls while still detecting any 1-bit ULP flip.
    """
    h = hashlib.sha256()
    total_cuda_bytes = sum(
        p.numel() * p.element_size() for p in params if p.device.type == "cuda"
    )
    use_gpu_fast = total_cuda_bytes > (128 * 1024 * 1024)
    col_weights_cache: dict[torch.device, Tensor] = {}
    with torch.no_grad():
        for p in params:
            if use_gpu_fast and p.device.type == "cuda":
                raw = p.detach().contiguous().view(torch.uint8).reshape(-1)
                n_bytes = int(raw.numel())
                rem = n_bytes % 8
                if rem:
                    raw = F.pad(raw, (0, 8 - rem))
                words = raw.view(torch.int64)
                n_w = int(words.numel())
                # Pad to multiple of 1024 for O(sqrt(N)) position-sensitive hashing on GPU
                cols = 1024
                pad_w = (cols - (n_w % cols)) % cols
                if pad_w:
                    words = F.pad(words, (0, pad_w))
                mat = words.view(-1, cols)
                rows = int(mat.shape[0])
                dev = p.device
                cw = col_weights_cache.get(dev)
                if cw is None:
                    cw = (
                        torch.arange(1, cols + 1, device=dev, dtype=torch.int64)
                        * 6364136223846793005
                        + 1442695040888963407
                    )
                    col_weights_cache[dev] = cw
                rw = (
                    torch.arange(1, rows + 1, device=dev, dtype=torch.int64)
                    * 2862933555777941757
                    + 3037000493
                )
                s1 = int(words.sum().item())
                s2 = int((mat * cw.unsqueeze(0)).sum(dim=1).mul(rw).sum().item())
                s3 = int((words ^ (words >> 17)).sum().item())
                h.update(f"{tuple(p.shape)}:{p.dtype}:{s1}:{s2}:{s3};".encode("ascii"))
            else:
                arr = p.detach().float().cpu().contiguous().numpy().tobytes()
                h.update(arr)
    return h.hexdigest()


def _collect_frozen_core_params(hf_model: nn.Module, layer_range: tuple[int, int]) -> list[nn.Parameter]:
    """Collect all parameters that must NEVER change during calibration:
    W_E, W_U, and all attention parameters in ``layer_range`` (and all layers outside ``layer_range``).
    """
    params: list[nn.Parameter] = []
    seen: set[int] = set()

    def _add(mod: nn.Module | None) -> None:
        if mod is None:
            return
        for p in mod.parameters():
            if id(p) not in seen:
                seen.add(id(p))
                params.append(p)

    _add(hf_model.get_input_embeddings())
    _add(_get_lm_head(hf_model))
    layers = _get_decoder_layers(hf_model)
    l_start, l_end = layer_range
    for li, layer in enumerate(layers):
        if l_start <= li <= l_end:
            _add(_get_attention_submodule(layer))
        else:
            _add(layer)
    return params


def _forward_logits(hf_model: nn.Module, input_ids: Tensor) -> Tensor:
    fwd_params = inspect.signature(hf_model.forward).parameters
    extra: dict[str, Any] = {"use_cache": False} if "use_cache" in fwd_params else {}
    out = hf_model(input_ids=input_ids, **extra)
    return out.logits if hasattr(out, "logits") else out[0]


def _encode_no_special(tokenizer: Any, text: str) -> list[int]:
    if hasattr(tokenizer, "encode"):
        try:
            return [int(x) for x in tokenizer.encode(text, add_special_tokens=False)]
        except TypeError:
            return [int(x) for x in tokenizer.encode(text)]
    out = tokenizer(text, add_special_tokens=False)
    ids = out["input_ids"]
    if isinstance(ids, Tensor):
        ids = ids.reshape(-1).tolist()
    return [int(x) for x in ids]


def _decode_single(tokenizer: Any, tok_id: int) -> str:
    try:
        return str(tokenizer.decode([int(tok_id)], clean_up_tokenization_spaces=False))
    except TypeError:
        return str(tokenizer.decode([int(tok_id)]))


# ---------------------------------------------------------------------------
# Part 1: BPE-Clean Single-Token Nonce Benchmark Suite
# ---------------------------------------------------------------------------

_EXCLUDED_NONCE_WORDS: frozenset[str] = frozenset(
    {
        "yes",
        "no",
        "true",
        "false",
        "rule",
        "fact",
        "maps",
        "implies",
        "answer",
        "contradiction",
        *(ans.strip().lower() for _, ans in CURATED_ROM_TRIVIA_50),
    }
)


def extract_bpe_clean_symbol_pools(
    tokenizer: Any | None,
    vocab_size: int,
    *,
    n_cal: int = 96,
    n_eval: int = 96,
    n_cartridge: int = 160,
    seed: int = 15042,
) -> dict[str, Any]:
    """Filter tokenizer vocabulary for BPE-roundtrip-invariant single-token symbols,
    partitioned into strictly disjoint ``cal_pool``, ``eval_pool``, and ``cartridge_pool``.

    A space-prefixed alphabetic token ``raw = " " + word`` with ID ``tok_id`` is accepted iff:
      1. ``raw.startswith(" ")``, ``word`` is ASCII alphabetic (len >= 3), not a reserved word.
      2. ``decode([tok_id]) == raw`` (exact roundtrip).
      3. ``encode(" ->" + raw) == encode(" ->") + [tok_id]`` (clean BPE boundary after ``" ->"``).
      4. ``encode(" =>" + raw) == encode(" =>") + [tok_id]`` (clean BPE boundary after ``" =>"``).
      5. ``encode("maps to" + raw) == encode("maps to") + [tok_id]`` (clean BPE boundary for ROM facts).
      6. ``encode("Rule:" + raw) == encode("Rule:") + [tok_id]`` & ``encode("Fact:" + raw) == encode("Fact:") + [tok_id]``.
      7. ``encode("Rule:" + raw + raw) == encode("Rule:") + [tok_id, tok_id]`` (clean space-after-word boundary for ``sub_cipher``).
    """
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    total_needed = int(n_cal) + int(n_eval) + int(n_cartridge)

    if tokenizer is None:
        # Tokenizer-free synthetic fallback (unit tests / dummy LM)
        # Reserve [0..7] for structural tokens (arrow, darrow, nl, space, yes, no, etc.)
        usable_start = min(8, max(0, vocab_size - 1))
        usable = list(range(usable_start, vocab_size))
        if len(usable) < 6:
            raise ValueError(f"vocab_size={vocab_size} too small for disjoint symbol pools")
        perm = torch.randperm(len(usable), generator=gen).tolist()
        shuffled = [(f"sym{usable[i]}", usable[i]) for i in perm]

        # Proportionally split if vocab is small
        if len(shuffled) < total_needed:
            c1 = max(2, len(shuffled) // 3)
            c2 = max(2, len(shuffled) // 3)
            cal_pool = shuffled[:c1]
            eval_pool = shuffled[c1 : c1 + c2]
            cart_pool = shuffled[c1 + c2 :]
            if not cart_pool:
                cart_pool = eval_pool[:0]
        else:
            cal_pool = shuffled[:n_cal]
            eval_pool = shuffled[n_cal : n_cal + n_eval]
            cart_pool = shuffled[n_cal + n_eval : total_needed]

        yes_id = 4 if vocab_size > 6 else 0
        no_id = 5 if vocab_size > 6 else 1
        cal_ids = [t for _, t in cal_pool]
        eval_ids = [t for _, t in eval_pool]
        cart_ids = [t for _, t in cart_pool]
        assert set(cal_ids).isdisjoint(eval_ids)
        assert set(cal_ids).isdisjoint(cart_ids)
        assert set(eval_ids).isdisjoint(cart_ids)
        return {
            "cal_pool": cal_pool,
            "eval_pool": eval_pool,
            "cartridge_pool": cart_pool,
            "cal_ids": cal_ids,
            "eval_ids": eval_ids,
            "cartridge_ids": cart_ids,
            "yes_id": int(yes_id),
            "no_id": int(no_id),
            "bpe_verified": False,
        }

    # Real tokenizer path
    eff_vocab = int(vocab_size)
    try:
        tok_len = int(len(tokenizer))
        if tok_len > 0:
            eff_vocab = min(eff_vocab, tok_len)
    except TypeError:
        pass

    special_ids: set[int] = set()
    for attr in ("bos_token_id", "eos_token_id", "pad_token_id", "unk_token_id"):
        val = getattr(tokenizer, attr, None)
        if isinstance(val, int) and val >= 0:
            special_ids.add(val)
    all_spec = getattr(tokenizer, "all_special_ids", None)
    if all_spec is not None:
        special_ids.update(int(x) for x in all_spec if isinstance(x, int))

    arrow_prefix = _encode_no_special(tokenizer, " ->")
    darrow_prefix = _encode_no_special(tokenizer, " =>")
    maps_prefix = _encode_no_special(tokenizer, "maps to")
    rule_prefix = _encode_no_special(tokenizer, "Rule:")
    fact_prefix = _encode_no_special(tokenizer, "Fact:")

    # Resolve single-token Yes / No IDs cleanly
    yes_enc = _encode_no_special(tokenizer, "Answer: Yes")
    ans_enc = _encode_no_special(tokenizer, "Answer:")
    no_enc = _encode_no_special(tokenizer, "Answer: No")
    if len(yes_enc) == len(ans_enc) + 1 and yes_enc[:-1] == ans_enc:
        yes_id = yes_enc[-1]
    else:
        y_fallback = _encode_no_special(tokenizer, " Yes")
        yes_id = y_fallback[-1] if y_fallback else 1
    if len(no_enc) == len(ans_enc) + 1 and no_enc[:-1] == ans_enc:
        no_id = no_enc[-1]
    else:
        n_fallback = _encode_no_special(tokenizer, " No")
        no_id = n_fallback[-1] if n_fallback else 2
    special_ids.update({int(yes_id), int(no_id)})

    # Deterministic scan order across vocabulary
    order = torch.randperm(eff_vocab, generator=gen).tolist()
    accepted: list[tuple[str, int]] = []
    seen_words: set[str] = set()

    for tok_id in order:
        if tok_id in special_ids:
            continue
        raw = _decode_single(tokenizer, tok_id)
        if not raw.startswith(" "):
            continue
        word = raw[1:]
        if len(word) < 3 or len(word) > 14:
            continue
        if not (word.isascii() and word.isalpha()):
            continue
        w_low = word.lower()
        if w_low in _EXCLUDED_NONCE_WORDS or w_low in seen_words:
            continue
        # Require clean lowercase or Titlecase alphabetic word
        if not (word.islower() or (word[0].isupper() and word[1:].islower())):
            continue

        # Exact BPE boundary & roundtrip invariance checks across ALL task prefixes
        if _encode_no_special(tokenizer, " ->" + raw) != [*arrow_prefix, tok_id]:
            continue
        if _encode_no_special(tokenizer, " =>" + raw) != [*darrow_prefix, tok_id]:
            continue
        if _encode_no_special(tokenizer, "maps to" + raw) != [*maps_prefix, tok_id]:
            continue
        if _encode_no_special(tokenizer, "Rule:" + raw) != [*rule_prefix, tok_id]:
            continue
        if _encode_no_special(tokenizer, "Fact:" + raw) != [*fact_prefix, tok_id]:
            continue
        if _encode_no_special(tokenizer, "Rule:" + raw + raw) != [*rule_prefix, tok_id, tok_id]:
            continue
        if _decode_single(tokenizer, tok_id) != raw:
            continue

        seen_words.add(w_low)
        accepted.append((word, int(tok_id)))
        if len(accepted) >= total_needed:
            break

    if len(accepted) < 6:
        raise RuntimeError(
            f"Found only {len(accepted)} BPE-clean single-token symbols in vocab_size={eff_vocab}; "
            "need at least 6 for disjoint cal/eval/cartridge pools."
        )

    if len(accepted) >= total_needed:
        cal_pool = accepted[:n_cal]
        eval_pool = accepted[n_cal : n_cal + n_eval]
        cart_pool = accepted[n_cal + n_eval : total_needed]
    else:
        c1 = max(2, len(accepted) // 3)
        c2 = max(2, len(accepted) // 3)
        cal_pool = accepted[:c1]
        eval_pool = accepted[c1 : c1 + c2]
        cart_pool = accepted[c1 + c2 :]

    cal_ids = [t for _, t in cal_pool]
    eval_ids = [t for _, t in eval_pool]
    cart_ids = [t for _, t in cart_pool]
    if not (set(cal_ids).isdisjoint(eval_ids) and set(cal_ids).isdisjoint(cart_ids) and set(eval_ids).isdisjoint(cart_ids)):
        raise RuntimeError("Symbol pool disjointness invariant violated")

    return {
        "cal_pool": cal_pool,
        "eval_pool": eval_pool,
        "cartridge_pool": cart_pool,
        "cal_ids": cal_ids,
        "eval_ids": eval_ids,
        "cartridge_ids": cart_ids,
        "yes_id": int(yes_id),
        "no_id": int(no_id),
        "bpe_verified": True,
    }


def _generate_cpu_tasks_from_pool(
    pool_entries: Sequence[tuple[str, int]],
    tokenizer: Any | None,
    *,
    yes_id: int,
    no_id: int,
    n_items: int,
    seed: int,
) -> dict[str, list[BenchmarkItem]]:
    """Generate the 4 BPE-clean zero-memorization in-context symbolic CPU tasks from ``pool_entries``."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    n_pool = len(pool_entries)
    if n_pool < 4:
        raise ValueError(f"Pool too small ({n_pool}) to build symbolic CPU tasks")

    assoc_items: list[BenchmarkItem] = []
    cipher_items: list[BenchmarkItem] = []
    twohop_items: list[BenchmarkItem] = []
    contra_items: list[BenchmarkItem] = []

    use_text = tokenizer is not None

    def _pick(k: int) -> list[tuple[str, int]]:
        idx = torch.randperm(n_pool, generator=gen)[:k].tolist()
        return [pool_entries[i] for i in idx]

    for item_idx in range(int(n_items)):
        # ---------------------------------------------------------------
        # 1. assoc_copy: k_i -> v_i \n ... k_q -> [v_q]
        # ---------------------------------------------------------------
        n_pairs = min(6, max(2, n_pool // 2))
        chosen = _pick(2 * n_pairs)
        keys = chosen[:n_pairs]
        vals = chosen[n_pairs : 2 * n_pairs]
        q_idx = _rand_int(gen, 0, n_pairs - 1)
        if use_text:
            lines = [f"Rule: {kw} -> {vw}" for (kw, _), (vw, _) in zip(keys, vals)]
            prompt = "\n".join(lines) + f"\nRule: {keys[q_idx][0]} ->"
            prefix = torch.tensor(_encode_no_special(tokenizer, prompt), dtype=torch.long)
        else:
            seq: list[int] = []
            for (_, kid), (_, vid) in zip(keys, vals):
                seq.extend([kid, 1, vid, 2])
            seq.extend([keys[q_idx][1], 1])
            prefix = torch.tensor(seq, dtype=torch.long)
        cands = tuple(dict.fromkeys([vid for _, vid in vals] + [kid for _, kid in keys]))
        assoc_items.append(BenchmarkItem(prefix_ids=prefix, target_id=int(vals[q_idx][1]), candidate_ids=cands))

        # ---------------------------------------------------------------
        # 2. sub_cipher: codebook + 2 distinct 2-sym demos + query
        # ---------------------------------------------------------------
        n_sym = min(6, max(3, n_pool // 2))
        chosen_c = _pick(2 * n_sym)
        c_syms = chosen_c[:n_sym]
        p_syms = chosen_c[n_sym : 2 * n_sym]
        demos: list[tuple[int, int]] = []
        for _ in range(2):
            pair = torch.randperm(n_sym, generator=gen)[:2].tolist()
            demos.append((pair[0], pair[1]))
        qpair = torch.randperm(n_sym, generator=gen)[:2].tolist()
        qa, qb = qpair[0], qpair[1]
        if use_text:
            lines_c = [f"Rule: {cw} -> {pw}" for (cw, _), (pw, _) in zip(c_syms, p_syms)]
            for d0, d1 in demos:
                lines_c.append(f"Rule: {c_syms[d0][0]} {c_syms[d1][0]} => {p_syms[d0][0]} {p_syms[d1][0]}")
            prompt_c = "\n".join(lines_c) + f"\nRule: {c_syms[qa][0]} {c_syms[qb][0]} => {p_syms[qa][0]}"
            prefix_c = torch.tensor(_encode_no_special(tokenizer, prompt_c), dtype=torch.long)
        else:
            seq_c: list[int] = []
            for (_, cid), (_, pid) in zip(c_syms, p_syms):
                seq_c.extend([cid, 1, pid, 2])
            for d0, d1 in demos:
                seq_c.extend([c_syms[d0][1], c_syms[d1][1], 3, p_syms[d0][1], p_syms[d1][1], 2])
            seq_c.extend([c_syms[qa][1], c_syms[qb][1], 3, p_syms[qa][1]])
            prefix_c = torch.tensor(seq_c, dtype=torch.long)
        cands_c = tuple(dict.fromkeys([pid for _, pid in p_syms] + [cid for _, cid in c_syms]))
        cipher_items.append(BenchmarkItem(prefix_ids=prefix_c, target_id=int(p_syms[qb][1]), candidate_ids=cands_c))

        # ---------------------------------------------------------------
        # 3. two_hop_syllogism: A -> B, B -> C (shuffled) + 2 demos A => C + query
        # ---------------------------------------------------------------
        n_ch = min(5, max(3, n_pool // 3))
        chosen_h = _pick(3 * n_ch)
        xs = chosen_h[:n_ch]
        ys = chosen_h[n_ch : 2 * n_ch]
        zs = chosen_h[2 * n_ch : 3 * n_ch]
        facts_h: list[tuple[tuple[str, int], tuple[str, int]]] = []
        for i in range(n_ch):
            facts_h.append((xs[i], ys[i]))
            facts_h.append((ys[i], zs[i]))
        f_perm = torch.randperm(len(facts_h), generator=gen).tolist()
        n_demos = min(2, n_ch - 1)
        qh = _rand_int(gen, n_demos, n_ch - 1)
        if use_text:
            lines_h = [f"Rule: {facts_h[fi][0][0]} -> {facts_h[fi][1][0]}" for fi in f_perm]
            for di in range(n_demos):
                lines_h.append(f"Rule: {xs[di][0]} => {zs[di][0]}")
            prompt_h = "\n".join(lines_h) + f"\nRule: {xs[qh][0]} =>"
            prefix_h = torch.tensor(_encode_no_special(tokenizer, prompt_h), dtype=torch.long)
        else:
            seq_h: list[int] = []
            for fi in f_perm:
                seq_h.extend([facts_h[fi][0][1], 1, facts_h[fi][1][1], 2])
            for di in range(n_demos):
                seq_h.extend([xs[di][1], 3, zs[di][1], 2])
            seq_h.extend([xs[qh][1], 3])
            prefix_h = torch.tensor(seq_h, dtype=torch.long)
        cands_h = tuple(dict.fromkeys([zid for _, zid in zs] + [yid for _, yid in ys] + [xid for _, xid in xs]))
        twohop_items.append(BenchmarkItem(prefix_ids=prefix_h, target_id=int(zs[qh][1]), candidate_ids=cands_h))

        # ---------------------------------------------------------------
        # 4. in_context_contradiction: balanced 50/50 Yes vs No
        # ---------------------------------------------------------------
        is_contradiction = (item_idx % 2 == 0)
        n_sym_logic = min(6, n_pool)
        syms_l = _pick(n_sym_logic)
        # Use distinct nonce symbols for 2 demos (1 Yes, 1 No) + query
        d_yes_x, d_yes_y = syms_l[0], syms_l[1]
        d_no_x, d_no_y = syms_l[2 % n_sym_logic], syms_l[3 % n_sym_logic]
        q_x, q_y = syms_l[4 % n_sym_logic], syms_l[5 % n_sym_logic]
        target_l = int(yes_id if is_contradiction else no_id)
        if use_text:
            demo1 = (
                f"Rule: {d_yes_x[0]} implies {d_yes_y[0]}. "
                f"Fact: {d_yes_x[0]} is true. Fact: {d_yes_y[0]} is false. "
                f"Contradiction? Answer: Yes"
            )
            demo2 = (
                f"Rule: {d_no_x[0]} implies {d_no_y[0]}. "
                f"Fact: {d_no_x[0]} is true. Fact: {d_no_y[0]} is true. "
                f"Contradiction? Answer: No"
            )
            y_truth = "false" if is_contradiction else "true"
            query_l = (
                f"Rule: {q_x[0]} implies {q_y[0]}. "
                f"Fact: {q_x[0]} is true. Fact: {q_y[0]} is {y_truth}. "
                f"Contradiction? Answer:"
            )
            # Alternate demo order to prevent recency bias
            if (item_idx // 2) % 2 == 0:
                prompt_l = f"{demo1}\n{demo2}\n{query_l}"
            else:
                prompt_l = f"{demo2}\n{demo1}\n{query_l}"
            prefix_l = torch.tensor(_encode_no_special(tokenizer, prompt_l), dtype=torch.long)
        else:
            # Synthetic token representation: [rule_x, 1, rule_y, 6(true), 7(false)/6(true), 3, yes/no]
            t_flag = 6
            f_flag = 7
            seq_l = [
                d_yes_x[1], 1, d_yes_y[1], t_flag, f_flag, 3, int(yes_id), 2,
                d_no_x[1], 1, d_no_y[1], t_flag, t_flag, 3, int(no_id), 2,
                q_x[1], 1, q_y[1], t_flag, (f_flag if is_contradiction else t_flag), 3,
            ]
            prefix_l = torch.tensor(seq_l, dtype=torch.long)
        contra_items.append(
            BenchmarkItem(prefix_ids=prefix_l, target_id=target_l, candidate_ids=(int(yes_id), int(no_id)))
        )

    return {
        "assoc_copy": assoc_items,
        "sub_cipher": cipher_items,
        "two_hop_syllogism": twohop_items,
        "in_context_contradiction": contra_items,
    }


def _tokenize_rom_trivia(
    tokenizer: Any | None,
    vocab_size: int,
    trivia_items: Sequence[tuple[str, str]] | None = None,
    seed: int = 15042,
) -> list[BenchmarkItem]:
    raw_trivia = CURATED_ROM_TRIVIA_50 if trivia_items is None else trivia_items
    tokenized: list[BenchmarkItem] = []
    if tokenizer is not None:
        all_targets: list[int] = []
        raw_pairs: list[tuple[Tensor, int]] = []
        for prompt, answer in raw_trivia:
            p_ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=True)["input_ids"][0].long()
            a_ids = tokenizer(answer, return_tensors="pt", add_special_tokens=False)["input_ids"][0].long()
            if a_ids.numel() >= 1:
                first_str = _decode_single(tokenizer, int(a_ids[0].item()))
                if first_str.strip() == "" and answer.startswith(" "):
                    p_ids = tokenizer(prompt + " ", return_tensors="pt", add_special_tokens=True)["input_ids"][0].long()
                    a_ids = tokenizer(answer.lstrip(), return_tensors="pt", add_special_tokens=False)["input_ids"][0].long()
            if p_ids.numel() >= 1 and a_ids.numel() >= 1:
                tid = int(a_ids[0].item())
                raw_pairs.append((p_ids, tid))
                all_targets.append(tid)
        cand_tuple = tuple(dict.fromkeys(all_targets))
        for p_ids, tid in raw_pairs:
            tokenized.append(BenchmarkItem(prefix_ids=p_ids, target_id=tid, candidate_ids=cand_tuple))
    else:
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + 77)
        n_syn = min(16, len(raw_trivia))
        tids = [int(torch.randint(0, vocab_size, (1,), generator=gen).item()) for _ in range(n_syn)]
        cand_tuple = tuple(dict.fromkeys(tids))
        for tid in tids:
            p_ids = torch.randint(0, vocab_size, (8,), generator=gen, dtype=torch.long)
            tokenized.append(BenchmarkItem(prefix_ids=p_ids, target_id=tid, candidate_ids=cand_tuple))
    return tokenized


def _prepare_ppl_chunks(
    tokenizer: Any | None,
    vocab_size: int,
    ppl_texts: Sequence[str | Tensor] | None = None,
    seed: int = 15042,
) -> list[Tensor]:
    chunks: list[Tensor] = []
    if ppl_texts is not None:
        for item in ppl_texts:
            if isinstance(item, Tensor):
                t = item.detach().long().cpu()
                if t.numel() >= 2:
                    chunks.append(t)
            elif tokenizer is not None:
                ids = tokenizer(str(item), return_tensors="pt", add_special_tokens=True)["input_ids"][0].long()
                if ids.numel() >= 2:
                    chunks.append(ids)
    elif tokenizer is not None:
        for snip in _FALLBACK_WIKITEXT_SNIPPETS:
            ids = tokenizer(snip, return_tensors="pt", add_special_tokens=True)["input_ids"][0].long()
            if ids.numel() >= 2:
                chunks.append(ids)
    else:
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + 99)
        for _ in range(4):
            chunks.append(torch.randint(0, vocab_size, (24,), generator=gen, dtype=torch.long))
    return chunks


def build_bpe_clean_cpu_suite(
    tokenizer: Any | None,
    vocab_size: int,
    *,
    n_items: int = 64,
    n_cal_pool: int = 96,
    n_eval_pool: int = 96,
    n_cartridge_pool: int = 160,
    trivia_items: Sequence[tuple[str, str]] | None = None,
    ppl_texts: Sequence[str | Tensor] | None = None,
    seed: int = 15042,
) -> dict[str, Any]:
    """Build the complete BPE-clean zero-memorization CPU + Parametric ROM benchmark suite."""
    pools = extract_bpe_clean_symbol_pools(
        tokenizer,
        vocab_size,
        n_cal=n_cal_pool,
        n_eval=n_eval_pool,
        n_cartridge=n_cartridge_pool,
        seed=seed,
    )
    cal_tasks = _generate_cpu_tasks_from_pool(
        pools["cal_pool"],
        tokenizer,
        yes_id=pools["yes_id"],
        no_id=pools["no_id"],
        n_items=n_items,
        seed=seed + 101,
    )
    eval_tasks = _generate_cpu_tasks_from_pool(
        pools["eval_pool"],
        tokenizer,
        yes_id=pools["yes_id"],
        no_id=pools["no_id"],
        n_items=n_items,
        seed=seed + 202,
    )
    rom_trivia = _tokenize_rom_trivia(tokenizer, vocab_size, trivia_items=trivia_items, seed=seed)
    ppl_chunks = _prepare_ppl_chunks(tokenizer, vocab_size, ppl_texts=ppl_texts, seed=seed)

    return {
        "pools": pools,
        "cal_tasks": cal_tasks,
        "eval_tasks": eval_tasks,
        "rom_trivia": rom_trivia,
        "ppl_chunks": ppl_chunks,
    }


# ---------------------------------------------------------------------------
# Calibration & Cartridge Modules
# ---------------------------------------------------------------------------

class ResidualBiasMLP(nn.Module):
    """Rung 1: Zero-initialized per-layer residual bias replacing ``_ZeroMLP``."""

    def __init__(self, hidden_size: int, return_tuple: bool = False):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.return_tuple = bool(return_tuple)
        self.bias = nn.Parameter(torch.zeros(self.hidden_size, dtype=torch.float32))

    def forward(self, *args: Any, **kwargs: Any) -> Tensor | tuple[Tensor, None]:
        x = args[0] if args else kwargs["hidden_states"]
        out = self.bias.to(device=x.device, dtype=x.dtype).view(1, 1, -1).expand_as(x)
        if self.return_tuple:
            return out, None
        return out


class ReadoutLinearBridge(nn.Module):
    """Rung 2: Single rank-r linear bridge immediately before ``W_U``: ``h -> h + B(A h) + b``."""

    def __init__(self, hidden_size: int, rank: int = 16):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.rank = int(rank)
        self.down = nn.Linear(self.hidden_size, self.rank, bias=False)
        self.up = nn.Linear(self.rank, self.hidden_size, bias=True)
        nn.init.normal_(self.down.weight, std=1.0 / math.sqrt(float(self.hidden_size)))
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, h: Tensor) -> Tensor:
        delta = self.up(self.down(h.float()))
        return (h.float() + delta).to(dtype=h.dtype)


class StrictlyLinearBridgeMLP(nn.Module):
    """Rung 3: Strictly linear rank-r inter-layer bridge (NO nonlinearity, NO SwiGLU, NO routing).

    Zero-initialized ``up`` projection & bias so at step 0 it computes the exact zero residual.
    """

    def __init__(self, hidden_size: int, rank: int = 16, return_tuple: bool = False):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.rank = int(rank)
        self.return_tuple = bool(return_tuple)
        self.down = nn.Linear(self.hidden_size, self.rank, bias=False)
        self.up = nn.Linear(self.rank, self.hidden_size, bias=True)
        nn.init.normal_(self.down.weight, std=1.0 / math.sqrt(float(self.hidden_size)))
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, *args: Any, **kwargs: Any) -> Tensor | tuple[Tensor, None]:
        x = args[0] if args else kwargs["hidden_states"]
        out = self.up(self.down(x.float())).to(dtype=x.dtype)
        if self.return_tuple:
            return out, None
        return out


class SwiGLURomCartridge(nn.Module):
    """Part 3: Tiny hot-swappable SwiGLU ROM Cartridge (``d_ff=128``, zero-init ``down_proj``)."""

    def __init__(self, hidden_size: int, d_ff: int = 128, rms_eps: float = 1e-6):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.d_ff = int(d_ff)
        self.norm = RMSNorm(self.hidden_size, eps=rms_eps)
        self.gate_proj = nn.Linear(self.hidden_size, self.d_ff, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.d_ff, bias=False)
        self.down_proj = nn.Linear(self.d_ff, self.hidden_size, bias=False)
        nn.init.zeros_(self.down_proj.weight)

    def forward(self, x: Tensor) -> Tensor:
        h = self.norm(x.float())
        return self.down_proj(F.silu(self.gate_proj(h)) * self.up_proj(h)).to(dtype=x.dtype)


class HotSwappableCartridgeSlot(nn.Module):
    """Wraps a frozen base MLP/bridge with an optional hot-swappable ``SwiGLURomCartridge``.

    When ``cartridge is None``, delegates directly to ``base_mlp`` with zero numerical perturbation
    (exact bit-identical restoration on unplug).
    """

    def __init__(self, base_mlp: nn.Module, cartridge: SwiGLURomCartridge | None = None, return_tuple: bool = False):
        super().__init__()
        self.base_mlp = base_mlp
        self.cartridge = cartridge
        self.return_tuple = bool(return_tuple)

    def plug_in(self, cartridge: SwiGLURomCartridge) -> None:
        self.cartridge = cartridge

    def unplug(self) -> SwiGLURomCartridge | None:
        old = self.cartridge
        self.cartridge = None
        return old

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        base_out = self.base_mlp(*args, **kwargs)
        if self.cartridge is None:
            return base_out
        x = args[0] if args else kwargs["hidden_states"]
        delta = self.cartridge(x)
        if isinstance(base_out, tuple):
            h_out = (base_out[0].float() + delta.float()).to(dtype=base_out[0].dtype)
            return (h_out, *base_out[1:])
        return (base_out.float() + delta.float()).to(dtype=base_out.dtype)


# ---------------------------------------------------------------------------
# Evaluation Helpers (Standard Logits + Rung 0 Centered Candidate Cosine)
# ---------------------------------------------------------------------------

@torch.no_grad()
def _score_benchmark_items(
    hf_model: nn.Module,
    items: Sequence[BenchmarkItem],
    device: torch.device,
) -> dict[str, float]:
    if not items:
        return {
            "top1_acc": 0.0,
            "cand_acc": 0.0,
            "mean_nll": float("nan"),
            "mean_logprob": float("nan"),
            "n_items": 0,
        }
    correct = 0
    cand_correct = 0
    nll_sum = 0.0
    for item in items:
        inp = item.prefix_ids.to(device=device, dtype=torch.long).unsqueeze(0)
        logits = _forward_logits(hf_model, inp)[0, -1, :].float()
        if not torch.isfinite(logits).all():
            raise RuntimeError("Non-finite logits encountered during evaluation")
        log_probs = F.log_softmax(logits, dim=-1)
        lp = float(log_probs[int(item.target_id)].item())
        pred = int(logits.argmax(dim=-1).item())
        if pred == int(item.target_id):
            correct += 1
        if item.candidate_ids:
            c_idx = torch.tensor(item.candidate_ids, device=device, dtype=torch.long)
            c_pred = int(item.candidate_ids[int(logits.index_select(0, c_idx).argmax().item())])
            if c_pred == int(item.target_id):
                cand_correct += 1
        nll_sum += -lp
    n = len(items)
    mean_nll = nll_sum / float(n)
    return {
        "top1_acc": float(correct / float(n)),
        "cand_acc": float(cand_correct / float(n)),
        "mean_nll": float(mean_nll),
        "mean_logprob": float(-mean_nll),
        "n_items": int(n),
    }


@torch.no_grad()
def _evaluate_suite(
    hf_model: nn.Module,
    suite: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    was_training = hf_model.training
    hf_model.eval()
    try:
        cpu_res: dict[str, Any] = {}
        accs: list[float] = []
        cand_accs: list[float] = []
        nlls: list[float] = []
        for task_name, items in suite["eval_tasks"].items():
            sc = _score_benchmark_items(hf_model, items, device)
            cpu_res[task_name] = sc
            accs.append(sc["top1_acc"])
            cand_accs.append(sc["cand_acc"])
            nlls.append(sc["mean_nll"])
        rom_trivia = _score_benchmark_items(hf_model, suite["rom_trivia"], device)
        ppl = _compute_lm_ppl(hf_model, suite["ppl_chunks"], device)
        return {
            "cpu": {
                **cpu_res,
                "mean_top1_acc": float(sum(accs) / max(len(accs), 1)),
                "mean_cand_acc": float(sum(cand_accs) / max(len(cand_accs), 1)),
                "mean_nll": float(sum(nlls) / max(len(nlls), 1)),
            },
            "rom": {
                "trivia": rom_trivia,
                "wikitext_ppl": float(ppl),
            },
        }
    finally:
        if was_training:
            hf_model.train()


@torch.no_grad()
def _evaluate_rung0_centered_cosine(
    hf_model: nn.Module,
    suite: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    """Rung 0 (Zero-Param Diagnostic): centered in-context candidate cosine readout
    ``argmax_{c in ctx} cos(h_L - mean(h_L), W_E[c])`` (also reports uncentered & ``W_U``).
    """
    lm_head = _get_lm_head(hf_model)
    w_e = hf_model.get_input_embeddings().weight.detach().float().to(device)
    w_u = lm_head.weight.detach().float().to(device) if hasattr(lm_head, "weight") else w_e

    captured: list[Tensor] = []

    def _pre_hook(_mod: nn.Module, args: tuple[Any, ...]) -> None:
        h = args[0]
        captured.append(h[:, -1, :].detach().float())

    handle = lm_head.register_forward_pre_hook(_pre_hook)
    was_training = hf_model.training
    hf_model.eval()

    def _eval_group(items: Sequence[BenchmarkItem]) -> dict[str, float]:
        captured.clear()
        for item in items:
            inp = item.prefix_ids.to(device=device, dtype=torch.long).unsqueeze(0)
            _forward_logits(hf_model, inp)
        H = torch.cat(captured, dim=0)  # [N, D]
        H_centered = H - H.mean(dim=0, keepdim=True)

        def _acc_for(vecs: Tensor, table: Tensor) -> float:
            vecs_n = F.normalize(vecs, dim=-1, eps=1e-8)
            corr = 0
            for i, item in enumerate(items):
                c_ids = torch.tensor(item.candidate_ids, device=device, dtype=torch.long)
                c_vecs = F.normalize(table.index_select(0, c_ids), dim=-1, eps=1e-8)
                sims = torch.matmul(c_vecs, vecs_n[i])
                pred = int(item.candidate_ids[int(sims.argmax().item())])
                if pred == int(item.target_id):
                    corr += 1
            return float(corr / max(len(items), 1))

        mean_chance = sum(1.0 / max(len(it.candidate_ids), 1) for it in items) / max(len(items), 1)
        return {
            "centered_cos_WE_acc": _acc_for(H_centered, w_e),
            "uncentered_cos_WE_acc": _acc_for(H, w_e),
            "centered_cos_WU_acc": _acc_for(H_centered, w_u),
            "chance_acc": float(mean_chance),
            "n_items": int(len(items)),
        }

    try:
        cpu_cos: dict[str, Any] = {}
        we_accs: list[float] = []
        for task_name, items in suite["eval_tasks"].items():
            res = _eval_group(items)
            cpu_cos[task_name] = res
            we_accs.append(res["centered_cos_WE_acc"])
        rom_cos = _eval_group(suite["rom_trivia"])
        return {
            "cpu": {
                **cpu_cos,
                "mean_centered_cos_WE_acc": float(sum(we_accs) / max(len(we_accs), 1)),
            },
            "rom_trivia": rom_cos,
        }
    finally:
        handle.remove()
        if was_training:
            hf_model.train()


# ---------------------------------------------------------------------------
# Calibration Training Loop (fp32 loss, strict frozen-core verification)
# ---------------------------------------------------------------------------

def _train_on_items(
    hf_model: nn.Module,
    trainable_params: list[nn.Parameter],
    train_items: Sequence[BenchmarkItem],
    *,
    device: torch.device,
    steps: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    seed: int,
) -> dict[str, Any]:
    if not trainable_params:
        raise ValueError("No trainable parameters provided to _train_on_items")
    if not train_items:
        raise ValueError("No training items provided to _train_on_items")

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    # Maintain fp32 master copies for any low-precision (e.g. bfloat16) trainable parameters
    # so small AdamW steps (e.g. lr=3e-3 on RMSNorm weights ~1.0, bf16 ULP=0.0078) never underflow to 0.
    master_params: list[nn.Parameter] = []
    lowp_pairs: list[tuple[nn.Parameter, nn.Parameter]] = []
    for p in trainable_params:
        if p.dtype != torch.float32:
            mp = nn.Parameter(p.detach().float().clone())
            master_params.append(mp)
            lowp_pairs.append((p, mp))
        else:
            master_params.append(p)

    optimizer = torch.optim.AdamW(master_params, lr=float(lr), weight_decay=float(weight_decay))
    n_pool = len(train_items)
    bs = max(1, min(int(batch_size), n_pool))

    hf_model.eval()  # keep frozen dropout/norm stats deterministic; gradients flow to trainable_params
    loss_first: float | None = None
    loss_last = float("nan")
    n_steps = max(1, int(steps))

    for step in range(n_steps):
        optimizer.zero_grad(set_to_none=True)
        for p, _ in lowp_pairs:
            p.grad = None
        idxs = torch.randint(0, n_pool, (bs,), generator=gen).tolist()
        step_loss_val = 0.0
        for idx in idxs:
            item = train_items[idx]
            inp = item.prefix_ids.to(device=device, dtype=torch.long).unsqueeze(0)
            logits = _forward_logits(hf_model, inp)[0, -1, :].float()
            target = torch.tensor(int(item.target_id), device=device, dtype=torch.long)
            loss = F.cross_entropy(logits.unsqueeze(0), target.unsqueeze(0)) / float(bs)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss at step {step}: {loss.item()}")
            loss.backward()
            step_loss_val += float(loss.item())
        for p, mp in lowp_pairs:
            if p.grad is not None:
                mp.grad = p.grad.detach().float()
        torch.nn.utils.clip_grad_norm_(master_params, max_norm=1.0)
        optimizer.step()
        if lowp_pairs:
            with torch.no_grad():
                for p, mp in lowp_pairs:
                    p.data.copy_(mp.data.to(dtype=p.dtype))
                    p.grad = None
        if loss_first is None:
            loss_first = step_loss_val
        loss_last = step_loss_val

    return {
        "steps": int(n_steps),
        "batch_size": int(bs),
        "lr": float(lr),
        "loss_first": float(loss_first if loss_first is not None else float("nan")),
        "loss_last": float(loss_last),
    }


@contextlib.contextmanager
def _temporary_row_shuffle_attention(
    hf_model: nn.Module,
    layer_range: tuple[int, int],
    seed: int = 15099,
):
    """Temporarily row-shuffle all attention Linear projection weights in ``layer_range``
    using exact inverse permutations for zero-memory bit-identical restoration on exit.
    """
    layers = _get_decoder_layers(hf_model)
    l_start, l_end = layer_range
    applied: list[tuple[nn.Linear, Tensor]] = []
    try:
        with torch.no_grad():
            for li in range(l_start, l_end + 1):
                attn = _get_attention_submodule(layers[li])
                if attn is None:
                    continue
                for qname, mod in attn.named_modules():
                    if not isinstance(mod, nn.Linear):
                        continue
                    digest = hashlib.sha256(f"{seed}::L{li}::{qname}".encode()).digest()
                    m_seed = int.from_bytes(digest[:8], "little", signed=False) % (2**63 - 1)
                    gen = torch.Generator(device="cpu").manual_seed(m_seed)
                    perm = torch.randperm(mod.weight.shape[0], generator=gen).to(mod.weight.device)
                    inv_perm = torch.argsort(perm)
                    mod.weight.data = mod.weight.data[perm].contiguous()
                    if mod.bias is not None:
                        mod.bias.data = mod.bias.data[perm].contiguous()
                    applied.append((mod, inv_perm))
        if not applied:
            raise RuntimeError("RowShuffle(Attn-Only) shuffled 0 attention Linear layers")
        yield len(applied)
    finally:
        with torch.no_grad():
            for mod, inv_perm in reversed(applied):
                mod.weight.data = mod.weight.data[inv_perm].contiguous()
                if mod.bias is not None:
                    mod.bias.data = mod.bias.data[inv_perm].contiguous()


# ---------------------------------------------------------------------------
# Part 2: The 5-Rung Zero-Knowledge Calibration Ladder
# ---------------------------------------------------------------------------

def run_calibration_ladder(
    hf_model: nn.Module,
    tokenizer: Any | None,
    suite: dict[str, Any],
    *,
    device: torch.device | str | None = None,
    layer_range: tuple[int, int] | None = None,
    steps: int = 400,
    batch_size: int = 8,
    lr: float = 3e-3,
    weight_decay: float = 0.0,
    rank: int = 16,
    cal_task_names: Sequence[str] = ("assoc_copy", "sub_cipher"),
    seed: int = 15042,
    return_rung3_state: bool = False,
) -> dict[str, Any]:
    """Run the 5-Rung Zero-Knowledge Calibration Ladder (Rungs 0–4) on ``hf_model``.

    Strictly freezes 100% of attention weights, ``W_E``, and ``W_U`` across all rungs,
    trains ONLY on ``cal_pool`` synthetic nonce tasks (ZERO trivia, ZERO ``eval_pool``),
    and restores ``hf_model`` to its exact original intact state before returning.
    """
    dev = torch.device(device) if device is not None else next(hf_model.parameters()).device
    layers = _get_decoder_layers(hf_model)
    n_layers = len(layers)
    hidden_size = _get_hidden_size(hf_model)
    total_model_params = sum(p.numel() for p in hf_model.parameters())

    if layer_range is None:
        l_start, l_end = 0, n_layers - 1
    else:
        l_start, l_end = int(layer_range[0]), int(layer_range[1])
        if not (0 <= l_start <= l_end < n_layers):
            raise ValueError(f"Invalid layer_range [{l_start}, {l_end}] for {n_layers} layers")

    # Assemble calibration items ONLY from cal_pool (ZERO trivia, ZERO eval_pool)
    cal_items: list[BenchmarkItem] = []
    for tname in cal_task_names:
        if tname not in suite["cal_tasks"]:
            raise ValueError(f"Unknown cal_task_name {tname!r}")
        cal_items.extend(suite["cal_tasks"][tname])

    # Freeze everything first and record checksum of frozen core (attn + W_E + W_U)
    for p in hf_model.parameters():
        p.requires_grad_(False)
    frozen_core = _collect_frozen_core_params(hf_model, (l_start, l_end))
    core_digest_before = _param_sha256(frozen_core)

    # Save original MLPs and original layer-level RMSNorm weights for clean reset/restore
    saved_mlps: list[tuple[int, nn.Module, str, nn.Module, bool]] = []
    for li in range(l_start, l_end + 1):
        layer = layers[li]
        mlp_attr = _get_layer_mlp_attr(layer)
        if mlp_attr is None:
            continue
        orig_mlp = getattr(layer, mlp_attr)
        ret_tuple = _layer_mlp_expects_tuple(layer, mlp_attr)
        saved_mlps.append((li, layer, mlp_attr, orig_mlp, ret_tuple))

    norm_modules: list[nn.Module] = []
    for li in range(l_start, l_end + 1):
        norm_modules.extend(_get_layer_residual_norms(layers[li]))
    final_norm = _get_final_norm(hf_model)
    if final_norm is not None:
        norm_modules.append(final_norm)

    saved_norm_params: list[tuple[nn.Parameter, Tensor]] = [
        (p, p.detach().clone().cpu())
        for mod in norm_modules
        for p in mod.parameters()
    ]

    def _reset_norms_and_freeze_all() -> None:
        with torch.no_grad():
            for p, orig_cpu in saved_norm_params:
                p.copy_(orig_cpu.to(device=p.device, dtype=p.dtype))
        for p in hf_model.parameters():
            p.requires_grad_(False)
            p.grad = None

    def _unfreeze_norms() -> list[nn.Parameter]:
        norm_ps: list[nn.Parameter] = []
        for p, _ in saved_norm_params:
            p.requires_grad_(True)
            norm_ps.append(p)
        return norm_ps

    def _verify_frozen_core(tag: str) -> None:
        for p in frozen_core:
            if p.requires_grad:
                raise RuntimeError(f"[{tag}] Frozen core parameter had requires_grad=True")
            if p.grad is not None:
                raise RuntimeError(f"[{tag}] Frozen core parameter received non-None gradient")
        digest_now = _param_sha256(frozen_core)
        if digest_now != core_digest_before:
            raise RuntimeError(f"[{tag}] Frozen core weights mutated during calibration!")

    rung3_exported_state: dict[str, Any] | None = None

    try:
        # ------------------------------------------------------------------
        # Baselines: Intact vs Raw Attn-Only
        # ------------------------------------------------------------------
        intact_eval = _evaluate_suite(hf_model, suite, dev)

        for _, layer, mlp_attr, _, ret_tuple in saved_mlps:
            setattr(layer, mlp_attr, _ZeroMLP(return_tuple=ret_tuple))

        raw_attn_only_eval = _evaluate_suite(hf_model, suite, dev)

        # ------------------------------------------------------------------
        # Rung 0: Zero-Param Centered Candidate Cosine Diagnostic
        # ------------------------------------------------------------------
        rung0_eval = _evaluate_rung0_centered_cosine(hf_model, suite, dev)
        rung0_result = {
            "trainable_params": 0,
            "trainable_pct": 0.0,
            "diagnostic": rung0_eval,
            "eval": raw_attn_only_eval,
        }

        # ------------------------------------------------------------------
        # Rung 1: RMSNorm-Only + Per-Layer Residual Bias (<0.01% params)
        # ------------------------------------------------------------------
        _reset_norms_and_freeze_all()
        bias_mods: list[ResidualBiasMLP] = []
        for _, layer, mlp_attr, _, ret_tuple in saved_mlps:
            bm = ResidualBiasMLP(hidden_size, return_tuple=ret_tuple).to(device=dev)
            setattr(layer, mlp_attr, bm)
            bias_mods.append(bm)
        r1_params = _unfreeze_norms() + [p for bm in bias_mods for p in bm.parameters()]
        r1_train = _train_on_items(
            hf_model, r1_params, cal_items, device=dev,
            steps=steps, batch_size=batch_size, lr=lr, weight_decay=weight_decay, seed=seed + 1,
        )
        _verify_frozen_core("rung1")
        r1_eval = _evaluate_suite(hf_model, suite, dev)
        r1_nparams = sum(p.numel() for p in r1_params)
        rung1_result = {
            "trainable_params": int(r1_nparams),
            "trainable_pct": float(100.0 * r1_nparams / max(total_model_params, 1)),
            "train": r1_train,
            "eval": r1_eval,
        }

        # ------------------------------------------------------------------
        # Rung 2: Rung 1 + Readout-Only Rank-r Linear Bridge (<0.05% params)
        # ------------------------------------------------------------------
        _reset_norms_and_freeze_all()
        bias_mods_r2: list[ResidualBiasMLP] = []
        for _, layer, mlp_attr, _, ret_tuple in saved_mlps:
            bm = ResidualBiasMLP(hidden_size, return_tuple=ret_tuple).to(device=dev)
            setattr(layer, mlp_attr, bm)
            bias_mods_r2.append(bm)
        readout_bridge = ReadoutLinearBridge(hidden_size, rank=rank).to(device=dev)
        lm_head = _get_lm_head(hf_model)

        def _readout_hook(_mod: nn.Module, args: tuple[Any, ...]) -> tuple[Any, ...]:
            return (readout_bridge(args[0]), *args[1:])

        rh_handle = lm_head.register_forward_pre_hook(_readout_hook)
        try:
            r2_params = (
                _unfreeze_norms()
                + [p for bm in bias_mods_r2 for p in bm.parameters()]
                + list(readout_bridge.parameters())
            )
            r2_train = _train_on_items(
                hf_model, r2_params, cal_items, device=dev,
                steps=steps, batch_size=batch_size, lr=lr, weight_decay=weight_decay, seed=seed + 2,
            )
            _verify_frozen_core("rung2")
            r2_eval = _evaluate_suite(hf_model, suite, dev)
            r2_nparams = sum(p.numel() for p in r2_params)
            rung2_result = {
                "trainable_params": int(r2_nparams),
                "trainable_pct": float(100.0 * r2_nparams / max(total_model_params, 1)),
                "rank": int(rank),
                "train": r2_train,
                "eval": r2_eval,
            }
        finally:
            rh_handle.remove()

        # ------------------------------------------------------------------
        # Rung 3: Inter-Layer Strictly-Linear Bridges (<0.2% params)
        # ------------------------------------------------------------------
        _reset_norms_and_freeze_all()
        r3_bridges: dict[int, StrictlyLinearBridgeMLP] = {}
        for li, layer, mlp_attr, _, ret_tuple in saved_mlps:
            br = StrictlyLinearBridgeMLP(hidden_size, rank=rank, return_tuple=ret_tuple).to(device=dev)
            setattr(layer, mlp_attr, br)
            r3_bridges[li] = br
        r3_params = _unfreeze_norms() + [p for br in r3_bridges.values() for p in br.parameters()]
        r3_train = _train_on_items(
            hf_model, r3_params, cal_items, device=dev,
            steps=steps, batch_size=batch_size, lr=lr, weight_decay=weight_decay, seed=seed + 3,
        )
        _verify_frozen_core("rung3")
        r3_eval = _evaluate_suite(hf_model, suite, dev)
        r3_nparams = sum(p.numel() for p in r3_params)
        rung3_result = {
            "trainable_params": int(r3_nparams),
            "trainable_pct": float(100.0 * r3_nparams / max(total_model_params, 1)),
            "rank": int(rank),
            "train": r3_train,
            "eval": r3_eval,
        }
        if return_rung3_state:
            rung3_exported_state = {
                "layer_range": [int(l_start), int(l_end)],
                "rank": int(rank),
                "hidden_size": int(hidden_size),
                "bridges": {
                    int(li): {k: v.detach().cpu().clone() for k, v in br.state_dict().items()}
                    for li, br in r3_bridges.items()
                },
                "norms": [p.detach().cpu().clone() for p, _ in saved_norm_params],
            }

        # ------------------------------------------------------------------
        # Rung 4a: RowShuffle(Attn-Only) Kill-Switch
        # ------------------------------------------------------------------
        _reset_norms_and_freeze_all()
        with _temporary_row_shuffle_attention(hf_model, (l_start, l_end), seed=seed + 40) as n_shuf:
            r4a_bridges: list[StrictlyLinearBridgeMLP] = []
            for _, layer, mlp_attr, _, ret_tuple in saved_mlps:
                br = StrictlyLinearBridgeMLP(hidden_size, rank=rank, return_tuple=ret_tuple).to(device=dev)
                setattr(layer, mlp_attr, br)
                r4a_bridges.append(br)
            r4a_params = _unfreeze_norms() + [p for br in r4a_bridges for p in br.parameters()]
            r4a_train = _train_on_items(
                hf_model, r4a_params, cal_items, device=dev,
                steps=steps, batch_size=batch_size, lr=lr, weight_decay=weight_decay, seed=seed + 4,
            )
            r4a_eval = _evaluate_suite(hf_model, suite, dev)
            r4a_nparams = sum(p.numel() for p in r4a_params)
        # Verify exact bit-identical un-shuffling of attention weights
        _verify_frozen_core("rung4a_post_restore")
        rung4a_result = {
            "trainable_params": int(r4a_nparams),
            "trainable_pct": float(100.0 * r4a_nparams / max(total_model_params, 1)),
            "n_attn_linears_shuffled": int(n_shuf),
            "train": r4a_train,
            "eval": r4a_eval,
        }

        # ------------------------------------------------------------------
        # Rung 4b: Keep-L0-MLP Control (keep first layer's MLP intact & frozen)
        # ------------------------------------------------------------------
        _reset_norms_and_freeze_all()
        kept_layer_idx = int(l_start)
        r4b_bridges: list[StrictlyLinearBridgeMLP] = []
        for li, layer, mlp_attr, orig_mlp, ret_tuple in saved_mlps:
            if li == kept_layer_idx:
                setattr(layer, mlp_attr, orig_mlp)
                for p in orig_mlp.parameters():
                    p.requires_grad_(False)
            else:
                br = StrictlyLinearBridgeMLP(hidden_size, rank=rank, return_tuple=ret_tuple).to(device=dev)
                setattr(layer, mlp_attr, br)
                r4b_bridges.append(br)
        r4b_params = _unfreeze_norms() + [p for br in r4b_bridges for p in br.parameters()]
        r4b_train = _train_on_items(
            hf_model, r4b_params, cal_items, device=dev,
            steps=steps, batch_size=batch_size, lr=lr, weight_decay=weight_decay, seed=seed + 5,
        )
        _verify_frozen_core("rung4b")
        r4b_eval = _evaluate_suite(hf_model, suite, dev)
        r4b_nparams = sum(p.numel() for p in r4b_params)
        rung4b_result = {
            "kept_mlp_layer": int(kept_layer_idx),
            "trainable_params": int(r4b_nparams),
            "trainable_pct": float(100.0 * r4b_nparams / max(total_model_params, 1)),
            "train": r4b_train,
            "eval": r4b_eval,
        }

        result: dict[str, Any] = {
            "layer_range": [int(l_start), int(l_end)],
            "n_layers_total": int(n_layers),
            "total_model_params": int(total_model_params),
            "cal_task_names": list(cal_task_names),
            "n_cal_items": int(len(cal_items)),
            "frozen_core_verified": True,
            "intact": intact_eval,
            "raw_attn_only": raw_attn_only_eval,
            "rung0_zero_param_cosine": rung0_result,
            "rung1_rmsnorm_bias": rung1_result,
            "rung2_readout_bridge": rung2_result,
            "rung3_linear_bridges": rung3_result,
            "rung4a_row_shuffle_kill_switch": rung4a_result,
            "rung4b_keep_l0_mlp_control": rung4b_result,
        }
        if return_rung3_state:
            result["_rung3_state"] = rung3_exported_state
        return result
    finally:
        # Always restore exact original intact model state
        _reset_norms_and_freeze_all()
        for _, layer, mlp_attr, orig_mlp, _ in saved_mlps:
            setattr(layer, mlp_attr, orig_mlp)


# ---------------------------------------------------------------------------
# Part 3: The Causal von Neumann Proof (Hot-Swappable SwiGLU ROM Cartridge)
# ---------------------------------------------------------------------------

def _build_novel_rom_facts_and_hybrid_2hop(
    cartridge_pool: Sequence[tuple[str, int]],
    tokenizer: Any | None,
    *,
    n_facts: int = 50,
    seed: int = 15300,
) -> dict[str, Any]:
    """Build ``n_facts`` novel synthetic facts ``A_i -> B_i`` and paired Hybrid 2-Hop
    Composition items where Hop 1 (``A_i -> B_i``) is NOT in the prompt (must come from
    the plugged-in ROM cartridge) and Hop 2 (``B_i -> C_i``) is given ONLY in-context!
    """
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    n_pool = len(cartridge_pool)
    if n_pool < 6:
        raise ValueError(f"cartridge_pool too small ({n_pool}); need at least 6 symbols")

    eff_facts = min(int(n_facts), max(3, n_pool // 3))
    perm = torch.randperm(n_pool, generator=gen).tolist()
    a_syms = [cartridge_pool[perm[i]] for i in range(eff_facts)]
    b_syms = [cartridge_pool[perm[eff_facts + i]] for i in range(eff_facts)]
    c_syms = [cartridge_pool[perm[2 * eff_facts + i]] for i in range(eff_facts)]

    use_text = tokenizer is not None
    all_b_ids = tuple(dict.fromkeys(bid for _, bid in b_syms))

    # 1. Direct ROM fact training/eval items: "Fact: A_i maps to" -> B_i
    fact_items: list[BenchmarkItem] = []
    for (aw, aid), (_, bid) in zip(a_syms, b_syms):
        if use_text:
            prompt = f"Fact: {aw} maps to"
            prefix = torch.tensor(_encode_no_special(tokenizer, prompt), dtype=torch.long)
        else:
            prefix = torch.tensor([1, aid, 3], dtype=torch.long)
        fact_items.append(BenchmarkItem(prefix_ids=prefix, target_id=int(bid), candidate_ids=all_b_ids))

    # 2. Hybrid 2-Hop Composition items:
    #    In-context Hop 2: B_j -> C_j (target + distractors, NO A_i -> B_i anywhere in prompt!)
    #    Demos: 2 other ROM facts A_d0 => C_d0, A_d1 => C_d1
    #    Query: " A_q =>" -> C_q
    hybrid_items: list[BenchmarkItem] = []
    hybrid_fact_cued_items: list[BenchmarkItem] = []
    n_ctx = min(5, eff_facts)
    n_demos = min(2, n_ctx - 1)

    for q_idx in range(eff_facts):
        # Pick (n_ctx - 1) distinct distractor indices != q_idx
        others = [i for i in range(eff_facts) if i != q_idx]
        o_perm = torch.randperm(len(others), generator=gen)[: n_ctx - 1].tolist()
        ctx_indices = [q_idx] + [others[j] for j in o_perm]
        demo_indices = ctx_indices[1 : 1 + n_demos]
        # Shuffle Hop-2 lines in prompt
        line_order = torch.randperm(len(ctx_indices), generator=gen).tolist()

        cands = tuple(dict.fromkeys([c_syms[i][1] for i in ctx_indices] + [b_syms[i][1] for i in ctx_indices]))
        if use_text:
            hop2_lines = [f"Rule: {b_syms[ctx_indices[k]][0]} -> {c_syms[ctx_indices[k]][0]}" for k in line_order]
            demo_lines = [f"Rule: {a_syms[di][0]} => {c_syms[di][0]}" for di in demo_indices]
            prompt = "\n".join(hop2_lines + demo_lines) + f"\nRule: {a_syms[q_idx][0]} =>"
            prefix = torch.tensor(_encode_no_special(tokenizer, prompt), dtype=torch.long)

            demo_lines_cued = [f"Fact: {a_syms[di][0]} maps to => {c_syms[di][0]}" for di in demo_indices]
            prompt_cued = "\n".join(hop2_lines + demo_lines_cued) + f"\nFact: {a_syms[q_idx][0]} maps to =>"
            prefix_cued = torch.tensor(_encode_no_special(tokenizer, prompt_cued), dtype=torch.long)
        else:
            seq: list[int] = []
            for k in line_order:
                ci = ctx_indices[k]
                seq.extend([b_syms[ci][1], 1, c_syms[ci][1], 2])
            for di in demo_indices:
                seq.extend([a_syms[di][1], 3, c_syms[di][1], 2])
            seq.extend([a_syms[q_idx][1], 3])
            prefix = torch.tensor(seq, dtype=torch.long)
            prefix_cued = prefix.clone()

        hybrid_items.append(BenchmarkItem(prefix_ids=prefix, target_id=int(c_syms[q_idx][1]), candidate_ids=cands))
        hybrid_fact_cued_items.append(
            BenchmarkItem(prefix_ids=prefix_cued, target_id=int(c_syms[q_idx][1]), candidate_ids=cands)
        )

    return {
        "n_facts": int(eff_facts),
        "fact_items": fact_items,
        "hybrid_2hop_items": hybrid_items,
        "hybrid_2hop_fact_cued_items": hybrid_fact_cued_items,
    }


def run_von_neumann_rom_cartridge(
    hf_model: nn.Module,
    tokenizer: Any | None,
    suite: dict[str, Any],
    rung3_state: dict[str, Any],
    *,
    device: torch.device | str | None = None,
    cartridge_layers: tuple[int, int] = (4, 11),
    d_ff: int = 128,
    n_facts: int = 50,
    steps: int = 300,
    batch_size: int = 10,
    lr: float = 5e-3,
    weight_decay: float = 0.0,
    seed: int = 15300,
) -> dict[str, Any]:
    """Part 3: Causal von Neumann Proof — Hot-Swappable SwiGLU ROM Cartridge on a frozen 0%-MoE CPU.

    Installs the calibrated Rung 3 ``StrictlyLinearBridgeMLP``s & RMSNorms from ``rung3_state``,
    freezes 100% of attention + calibration bridges + norms + ``W_E`` + ``W_U``, trains ONLY
    tiny ``SwiGLURomCartridge`` modules (``d_ff=128``, zero-init ``down_proj``) on ``cartridge_layers``
    using ``n_facts`` novel unseen facts ``"Fact: A_i maps to" -> B_i``, and evaluates:
      1. ``cartridge_unplugged``
      2. ``cartridge_plugged_in``
      3. ``cartridge_unplugged_again`` (asserting exact bit-identical restoration!)
    """
    dev = torch.device(device) if device is not None else next(hf_model.parameters()).device
    layers = _get_decoder_layers(hf_model)
    n_layers = len(layers)
    hidden_size = _get_hidden_size(hf_model)

    l_start, l_end = int(rung3_state["layer_range"][0]), int(rung3_state["layer_range"][1])
    rank = int(rung3_state["rank"])

    # Clamp cartridge_layers cleanly if running on a small dummy model (e.g. 4 layers)
    c_start = max(l_start, min(int(cartridge_layers[0]), l_end))
    c_end = max(c_start, min(int(cartridge_layers[1]), l_end))

    # Build novel facts + hybrid 2-hop composition benchmarks from disjoint cartridge_pool
    vn_data = _build_novel_rom_facts_and_hybrid_2hop(
        suite["pools"]["cartridge_pool"],
        tokenizer,
        n_facts=n_facts,
        seed=seed,
    )

    # Save original MLPs & norms for clean restoration on exit
    saved_mlps: list[tuple[int, nn.Module, str, nn.Module, bool]] = []
    for li in range(l_start, l_end + 1):
        layer = layers[li]
        mlp_attr = _get_layer_mlp_attr(layer)
        if mlp_attr is None:
            continue
        orig_mlp = getattr(layer, mlp_attr)
        ret_tuple = _layer_mlp_expects_tuple(layer, mlp_attr)
        saved_mlps.append((li, layer, mlp_attr, orig_mlp, ret_tuple))

    norm_modules: list[nn.Module] = []
    for li in range(l_start, l_end + 1):
        norm_modules.extend(_get_layer_residual_norms(layers[li]))
    final_norm = _get_final_norm(hf_model)
    if final_norm is not None:
        norm_modules.append(final_norm)
    saved_norm_params: list[tuple[nn.Parameter, Tensor]] = [
        (p, p.detach().clone().cpu())
        for mod in norm_modules
        for p in mod.parameters()
    ]

    try:
        # 1. Install calibrated Rung 3 state (bridges + norms) and freeze 100% of CPU
        if len(rung3_state["norms"]) != len(saved_norm_params):
            raise ValueError(
                f"rung3_state norm count mismatch: {len(rung3_state['norms'])} vs {len(saved_norm_params)}"
            )
        with torch.no_grad():
            for (p, _), saved_t in zip(saved_norm_params, rung3_state["norms"]):
                p.copy_(saved_t.to(device=p.device, dtype=p.dtype))

        slots: dict[int, HotSwappableCartridgeSlot] = {}
        for li, layer, mlp_attr, _, ret_tuple in saved_mlps:
            br = StrictlyLinearBridgeMLP(hidden_size, rank=rank, return_tuple=ret_tuple).to(device=dev)
            br_sd = rung3_state["bridges"][li] if li in rung3_state["bridges"] else rung3_state["bridges"][str(li)]
            br.load_state_dict(br_sd)
            if c_start <= li <= c_end:
                slot = HotSwappableCartridgeSlot(br, cartridge=None, return_tuple=ret_tuple)
                slots[li] = slot
                setattr(layer, mlp_attr, slot)
            else:
                setattr(layer, mlp_attr, br)

        for p in hf_model.parameters():
            p.requires_grad_(False)
            p.grad = None

        frozen_cpu_params = list(hf_model.parameters())
        cpu_digest_before = _param_sha256(frozen_cpu_params)

        def _eval_state() -> dict[str, Any]:
            base_eval = _evaluate_suite(hf_model, suite, dev)
            direct_rom = _score_benchmark_items(hf_model, vn_data["fact_items"], dev)
            hybrid_2hop = _score_benchmark_items(hf_model, vn_data["hybrid_2hop_items"], dev)
            hybrid_cued = _score_benchmark_items(hf_model, vn_data["hybrid_2hop_fact_cued_items"], dev)
            return {
                "direct_rom_facts": direct_rom,
                "hybrid_2hop": hybrid_2hop,
                "hybrid_2hop_fact_cued": hybrid_cued,
                "pure_in_context_cpu": base_eval["cpu"],
                "parametric_rom": base_eval["rom"],
            }

        # Probe logits BEFORE plugging in cartridge (for exact bit-identical restoration check)
        probe_inp = vn_data["hybrid_2hop_items"][0].prefix_ids.to(device=dev, dtype=torch.long).unsqueeze(0)
        with torch.no_grad():
            hf_model.eval()
            logits_unplugged_before = _forward_logits(hf_model, probe_inp).detach().clone()

        # State 1: cartridge_unplugged
        state_unplugged = _eval_state()

        # 2. Plug in fresh zero-init SwiGLU ROM Cartridge on c_start..c_end & train ONLY cartridge
        cartridges: dict[int, SwiGLURomCartridge] = {}
        cartridge_params: list[nn.Parameter] = []
        for li, slot in slots.items():
            cart = SwiGLURomCartridge(hidden_size, d_ff=d_ff).to(device=dev)
            slot.plug_in(cart)
            cartridges[li] = cart
            cartridge_params.extend(cart.parameters())

        cart_train = _train_on_items(
            hf_model,
            cartridge_params,
            vn_data["fact_items"],
            device=dev,
            steps=steps,
            batch_size=batch_size,
            lr=lr,
            weight_decay=weight_decay,
            seed=seed + 1,
        )

        # Verify 100% of CPU (attn + bridges + norms + W_E + W_U) stayed strictly frozen
        for p in frozen_cpu_params:
            if p.requires_grad:
                raise RuntimeError("[von_neumann] Frozen CPU parameter had requires_grad=True")
            if p.grad is not None:
                raise RuntimeError("[von_neumann] Frozen CPU parameter received non-None gradient")
        if _param_sha256(frozen_cpu_params) != cpu_digest_before:
            raise RuntimeError("[von_neumann] Frozen CPU weights mutated during cartridge training!")

        # State 2: cartridge_plugged_in
        state_plugged = _eval_state()

        # State 3: cartridge_unplugged_again (exact bit-identical restoration)
        for slot in slots.values():
            slot.unplug()

        with torch.no_grad():
            hf_model.eval()
            logits_unplugged_after = _forward_logits(hf_model, probe_inp).detach().clone()
            max_abs_logit_diff = float((logits_unplugged_before - logits_unplugged_after).abs().max().item())
            exact_bit_identical = bool(torch.equal(logits_unplugged_before, logits_unplugged_after))

        state_unplugged_again = _eval_state()

        cart_nparams = sum(p.numel() for p in cartridge_params)
        return {
            "cartridge_layers": [int(c_start), int(c_end)],
            "d_ff": int(d_ff),
            "n_facts": int(vn_data["n_facts"]),
            "cartridge_params": int(cart_nparams),
            "frozen_cpu_verified": True,
            "exact_bit_identical_unplug": exact_bit_identical,
            "unplug_max_abs_logit_diff": max_abs_logit_diff,
            "train": cart_train,
            "cartridge_unplugged": state_unplugged,
            "cartridge_plugged_in": state_plugged,
            "cartridge_unplugged_again": state_unplugged_again,
            "deltas": {
                "direct_rom_top1_gain": float(
                    state_plugged["direct_rom_facts"]["top1_acc"]
                    - state_unplugged["direct_rom_facts"]["top1_acc"]
                ),
                "hybrid_2hop_top1_gain": float(
                    state_plugged["hybrid_2hop"]["top1_acc"]
                    - state_unplugged["hybrid_2hop"]["top1_acc"]
                ),
                "hybrid_2hop_cand_gain": float(
                    state_plugged["hybrid_2hop"]["cand_acc"]
                    - state_unplugged["hybrid_2hop"]["cand_acc"]
                ),
                "cpu_forgetting_after_unplug": float(
                    abs(
                        state_unplugged_again["pure_in_context_cpu"]["mean_top1_acc"]
                        - state_unplugged["pure_in_context_cpu"]["mean_top1_acc"]
                    )
                ),
            },
        }
    finally:
        # Restore exact original intact model state
        with torch.no_grad():
            for p, orig_cpu in saved_norm_params:
                p.copy_(orig_cpu.to(device=p.device, dtype=p.dtype))
        for p in hf_model.parameters():
            p.requires_grad_(False)
            p.grad = None
        for _, layer, mlp_attr, orig_mlp, _ in saved_mlps:
            setattr(layer, mlp_attr, orig_mlp)
