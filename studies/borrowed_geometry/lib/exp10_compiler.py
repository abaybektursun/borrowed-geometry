"""Exp 10B: Completing the Universal Compiler (Stage-2 Induction & Stage-3 State Tracking Without Language).

Strict domain-alien discrete integer streams (tokens in ``0..vocab_size-2``,
``vocab_size=256``, ``mask_id=255``), upgraded multi-P coprime induction +
causal OV ablation + Stage-3 overwrite circuit probes, interrupt-safe
pretraining with atomic checkpointing and live JSONL phase-transition curves,
and full-depth ``FrozenCompilerSlice`` wrapping (preserving L0).
"""
from __future__ import annotations

import contextlib
import json
import math
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .backbones import _apply_rope, _build_rope_from_positions
from .exp9_compiler import (
    CompilerConfig,
    FrozenCompilerSlice,
    TinyCompilerLM,
    _compute_objective_loss,
    _effective_vocab,
    _resolve_attention_mode,
    _sparse_simplex,
    sample_dyck,
)


def default_exp10_config() -> CompilerConfig:
    """Default 25.3M non-embedding ``TinyCompilerLM`` config with ``V=256, T=256``."""
    return CompilerConfig(
        n_layers=8,
        hidden_size=512,
        n_heads=8,
        head_dim=64,
        ffn_size=1376,
        vocab_size=256,
        max_seq_len=256,
    )


def _as_generator(rng: int | torch.Generator | None) -> torch.Generator:
    """Accept an ``int`` seed, a ``torch.Generator``, or ``None`` (seed=0)."""
    if isinstance(rng, torch.Generator):
        return rng
    seed = 0 if rng is None else int(rng)
    return torch.Generator(device="cpu").manual_seed(seed)


def _rand_int(gen: torch.Generator, low: int, high_inclusive: int) -> int:
    """Draw a uniform Python int in ``[low, high_inclusive]`` from ``gen``."""
    if high_inclusive <= low:
        return int(low)
    return int(torch.randint(low, high_inclusive + 1, (1,), generator=gen).item())


def _rand_float(gen: torch.Generator) -> float:
    return float(torch.rand((1,), generator=gen, dtype=torch.float64).item())


def _fill_distinct_uniform(seq_len: int, v_eff: int, gen: torch.Generator) -> list[int]:
    """Generate ``seq_len`` uniform distinct tokens in ``[0, v_eff)`` (chunked if ``seq_len > v_eff``)."""
    out: list[int] = []
    while len(out) < seq_len:
        need = min(v_eff, seq_len - len(out))
        perm = torch.randperm(v_eff, generator=gen)[:need].tolist()
        out.extend(perm)
    return out


# ---------------------------------------------------------------------------
# 1. Strict Domain-Alien Discrete Data Streams (0..254, mask_id=255)
# ---------------------------------------------------------------------------

def sample_uniform_iid(
    batch_size: int,
    seq_len: int,
    vocab_size: int = 256,
    rng: int | torch.Generator = 0,
) -> Tensor:
    """Pure uniform IID discrete integers in ``[0, vocab_size - 1)`` (negative control)."""
    if batch_size < 1 or seq_len < 1:
        raise ValueError(f"batch_size ({batch_size}) and seq_len ({seq_len}) must be >= 1")
    v_eff = _effective_vocab(vocab_size)
    gen = _as_generator(rng)
    return torch.randint(0, v_eff, (batch_size, seq_len), generator=gen, dtype=torch.long)


def sample_uniform_span_copy(
    batch_size: int,
    seq_len: int,
    vocab_size: int = 256,
    rng: int | torch.Generator = 0,
    min_span: int = 8,
    max_span: int = 24,
    target_copy_frac: float = 0.36,
) -> Tensor:
    """Primary Referee-proof Stage-2 stream: fresh uniform distinct tokens with non-recursive span copies.

    Each sequence starts from fresh uniform distinct tokens in ``0..vocab_size-2``.
    Contiguous spans ``[A_0..A_{L-1}]`` (``L in [8, 24]``, clamped for short ``seq_len``)
    are copied once from earlier uncopied, unused source regions at variable lags.
    Because copying is strictly non-recursive and source spans are disjoint, there is
    zero Pólya-urn collapse (``uniq_toks/seq > 100`` for ``T=256, V=256`` and 100% of
    repeated tokens have a unique prior occurrence) and zero delimiters/schemas.
    """
    if batch_size < 1 or seq_len < 1:
        raise ValueError(f"batch_size ({batch_size}) and seq_len ({seq_len}) must be >= 1")
    if min_span < 1 or max_span < min_span:
        raise ValueError(f"Expected 1 <= min_span <= max_span, got ({min_span}, {max_span})")
    v_eff = _effective_vocab(vocab_size)
    gen = _as_generator(rng)

    eff_min = min(int(min_span), max(2, seq_len // 8))
    eff_max = min(int(max_span), max(eff_min, seq_len // 3))
    target_copied = max(eff_min, int(round(seq_len * float(target_copy_frac))))

    rows: list[list[int]] = []
    for _ in range(batch_size):
        seq = _fill_distinct_uniform(seq_len, v_eff, gen)
        is_copy = [False] * seq_len
        used_as_src = [False] * seq_len

        # Random initial offset so copy spans begin at variable positions
        max_init = min(max(eff_min, seq_len // 4), max(eff_min, seq_len - eff_min))
        t = _rand_int(gen, eff_min, max_init)
        copied = 0

        while t + eff_min <= seq_len and copied < target_copied:
            hi_L = min(eff_max, seq_len - t, t)
            if hi_L < eff_min:
                break
            L = _rand_int(gen, eff_min, hi_L)

            # Find all valid non-recursive, disjoint source spans [s, s + L) before t
            valid_starts: list[int] = []
            run = 0
            for idx in range(t):
                if not is_copy[idx] and not used_as_src[idx]:
                    run += 1
                    if run >= L:
                        valid_starts.append(idx - L + 1)
                else:
                    run = 0

            if valid_starts:
                s = valid_starts[_rand_int(gen, 0, len(valid_starts) - 1)]
                seq[t : t + L] = seq[s : s + L]
                for k in range(L):
                    is_copy[t + k] = True
                    used_as_src[s + k] = True
                copied += L
                max_gap = min(16, max(2, (seq_len - (t + L)) // 4))
                gap = _rand_int(gen, 1, max_gap)
                t += L + gap
            else:
                t += 1

        rows.append(seq)

    return torch.tensor(rows, dtype=torch.long)


def _sample_assoc_recall_episodes(
    n_seqs: int,
    seq_len: int,
    v_eff: int,
    gen: torch.Generator,
    min_keys: int = 12,
    max_keys: int = 32,
) -> Tensor:
    """Pure fresh uniform bijection ``[k_i][v_i]`` queried at variable lags with uniform distractors."""
    if n_seqs == 0:
        return torch.empty((0, seq_len), dtype=torch.long)

    max_k_cap = max(2, min(int(max_keys), v_eff // 2, max(2, seq_len // 5)))
    min_k_cap = min(int(min_keys), max_k_cap)

    rows: list[list[int]] = []
    for _ in range(n_seqs):
        K = _rand_int(gen, min_k_cap, max_k_cap)
        perm = torch.randperm(v_eff, generator=gen).tolist()
        keys = perm[:K]
        distractor_pool = perm[K:] if len(perm) > K else perm
        n_dist = len(distractor_pool)

        # Uniform random values strictly disjoint from keys
        val_idx = torch.randint(0, n_dist, (K,), generator=gen, dtype=torch.long).tolist()
        vals = [distractor_pool[i] for i in val_idx]

        seq: list[int] = []
        defined: list[tuple[int, int, int]] = []  # (key, val, def_pos)
        next_key_idx = 0

        # Interleave definitions, distractors, and queries at variable lags Delta in [4, 220]
        while len(seq) < seq_len:
            rem = seq_len - len(seq)
            if rem == 1:
                seq.append(distractor_pool[_rand_int(gen, 0, n_dist - 1)])
                break

            pos = len(seq)
            # Determine eligible queries with lag >= 4 (up to 220)
            eligible = [
                item for item in defined if 4 <= (pos - item[2]) <= 220
            ]
            # Keep enough room to finish defining remaining keys
            remaining_defs = K - next_key_idx
            must_define = remaining_defs > 0 and (rem <= 2 * remaining_defs + 2)

            if must_define:
                action = "define"
            elif remaining_defs > 0:
                u = _rand_float(gen)
                if len(defined) < 2:
                    action = "define" if u < 0.80 else "distractor"
                elif eligible and u < 0.25:
                    action = "query"
                elif u < 0.75:
                    action = "define"
                else:
                    action = "distractor"
            else:
                # All K keys defined: interleave queries (~70%) and distractors (~30%)
                u = _rand_float(gen)
                if eligible and u < 0.72:
                    action = "query"
                elif defined and u < 0.72:
                    action = "query_any"
                else:
                    action = "distractor"

            if action == "define":
                k_tok = keys[next_key_idx]
                v_tok = vals[next_key_idx]
                defined.append((k_tok, v_tok, pos))
                seq.append(k_tok)
                seq.append(v_tok)
                next_key_idx += 1
            elif action == "query":
                k_tok, v_tok, _ = eligible[_rand_int(gen, 0, len(eligible) - 1)]
                seq.append(k_tok)
                seq.append(v_tok)
            elif action == "query_any":
                k_tok, v_tok, _ = defined[_rand_int(gen, 0, len(defined) - 1)]
                seq.append(k_tok)
                seq.append(v_tok)
            else:
                seq.append(distractor_pool[_rand_int(gen, 0, n_dist - 1)])

        rows.append(seq)

    return torch.tensor(rows, dtype=torch.long)


def sample_assoc_recall(
    batch_size: int,
    seq_len: int,
    vocab_size: int = 256,
    rng: int | torch.Generator = 0,
) -> Tensor:
    """75% fresh uniform bijection ``[k_i][v_i]`` (``K in [12, 32]``) + 25% ``uniform_span_copy``."""
    if batch_size < 1 or seq_len < 1:
        raise ValueError(f"batch_size ({batch_size}) and seq_len ({seq_len}) must be >= 1")
    v_eff = _effective_vocab(vocab_size)
    gen = _as_generator(rng)

    u = torch.rand((batch_size,), generator=gen, dtype=torch.float64)
    n_copy = int((u < 0.25).sum().item())
    n_ar = batch_size - n_copy

    parts: list[Tensor] = []
    if n_ar > 0:
        parts.append(_sample_assoc_recall_episodes(n_ar, seq_len, v_eff, gen))
    if n_copy > 0:
        parts.append(sample_uniform_span_copy(n_copy, seq_len, vocab_size=vocab_size, rng=gen))

    out = torch.cat(parts, dim=0)
    perm = torch.randperm(batch_size, generator=gen)
    return out[perm]


def _sample_register_overwrite_episodes(
    n_seqs: int,
    seq_len: int,
    v_eff: int,
    gen: torch.Generator,
    min_regs: int = 4,
    max_regs: int = 8,
) -> Tensor:
    """Mutable multi-register overwrite: ``[r_i][v_new]`` writes and ``[r_i]->[v_latest]`` queries."""
    if n_seqs == 0:
        return torch.empty((0, seq_len), dtype=torch.long)

    max_r = max(2, min(int(max_regs), v_eff // 3, max(2, seq_len // 6)))
    min_r = min(int(min_regs), max_r)

    rows: list[list[int]] = []
    for _ in range(n_seqs):
        R = _rand_int(gen, min_r, max_r)
        perm = torch.randperm(v_eff, generator=gen).tolist()
        reg_keys = perm[:R]
        distractor_pool = perm[R:] if len(perm) > R else perm
        n_dist = len(distractor_pool)

        reg_val_idx = torch.randint(0, n_dist, (R,), generator=gen, dtype=torch.long).tolist()
        reg_vals = [distractor_pool[i] for i in reg_val_idx]
        seq: list[int] = []

        # Initialize all R registers with occasional distractors
        for r_idx in range(R):
            if len(seq) + 2 > seq_len:
                break
            seq.append(reg_keys[r_idx])
            seq.append(reg_vals[r_idx])
            if len(seq) + 2 * (R - r_idx - 1) + 1 < seq_len and _rand_float(gen) < 0.35:
                seq.append(distractor_pool[_rand_int(gen, 0, n_dist - 1)])

        # Interleave overwrites, recency queries, and uniform distractors
        while len(seq) < seq_len:
            rem = seq_len - len(seq)
            if rem == 1:
                seq.append(distractor_pool[_rand_int(gen, 0, n_dist - 1)])
                break

            u = _rand_float(gen)
            if u < 0.45:
                # Query current value of a register: [r_i, v_latest]
                r_idx = _rand_int(gen, 0, R - 1)
                seq.append(reg_keys[r_idx])
                seq.append(reg_vals[r_idx])
            elif u < 0.75:
                # Overwrite a register with a fresh distinct value (disjoint from register keys): [r_i, v_new]
                r_idx = _rand_int(gen, 0, R - 1)
                old_v = reg_vals[r_idx]
                new_idx = _rand_int(gen, 0, n_dist - 1)
                new_v = distractor_pool[new_idx]
                if n_dist > 1 and new_v == old_v:
                    new_v = distractor_pool[(new_idx + 1) % n_dist]
                reg_vals[r_idx] = new_v
                seq.append(reg_keys[r_idx])
                seq.append(new_v)
            else:
                seq.append(distractor_pool[_rand_int(gen, 0, n_dist - 1)])

        rows.append(seq)

    return torch.tensor(rows, dtype=torch.long)


def _sample_sparse_fsm_episodes(
    n_seqs: int,
    seq_len: int,
    v_eff: int,
    gen: torch.Generator,
    n_states: int = 12,
    emit_k: int = 4,
) -> Tensor:
    """Per-episode random sparse FSM transition law over ``[0, v_eff)``."""
    if n_seqs == 0:
        return torch.empty((0, seq_len), dtype=torch.long)

    ek = min(int(emit_k), v_eff)
    trans_probs = _sparse_simplex((n_seqs, n_states, n_states), 0.25, gen)
    trans_cdfs = torch.cumsum(trans_probs, dim=-1)
    trans_cdfs[:, :, -1] = 1.0

    emit_tokens = torch.randint(0, v_eff, (n_seqs, n_states, ek), generator=gen, dtype=torch.long)
    emit_probs = _sparse_simplex((n_seqs, n_states, ek), 0.35, gen)
    emit_cdfs = torch.cumsum(emit_probs, dim=-1)
    emit_cdfs[:, :, -1] = 1.0

    state = torch.randint(0, n_states, (n_seqs,), generator=gen, dtype=torch.long)
    u_emit = torch.rand((n_seqs, seq_len), generator=gen, dtype=torch.float64)
    u_trans = torch.rand((n_seqs, seq_len), generator=gen, dtype=torch.float64)

    batch_idx = torch.arange(n_seqs, dtype=torch.long)
    out = torch.empty((n_seqs, seq_len), dtype=torch.long)

    for t in range(seq_len):
        ec = emit_cdfs[batch_idx, state]
        e_idx = (u_emit[:, t : t + 1] >= ec).sum(dim=-1).clamp(max=ek - 1)
        out[:, t] = emit_tokens[batch_idx, state, e_idx]

        tc = trans_cdfs[batch_idx, state]
        state = (u_trans[:, t : t + 1] >= tc).sum(dim=-1).clamp(max=n_states - 1)

    return out


def sample_state_machine(
    batch_size: int,
    seq_len: int,
    vocab_size: int = 256,
    rng: int | torch.Generator = 0,
) -> Tensor:
    """50% mutable multi-register overwrite + 25% per-episode sparse FSM + 25% Dyck-(32, 6)."""
    if batch_size < 1 or seq_len < 1:
        raise ValueError(f"batch_size ({batch_size}) and seq_len ({seq_len}) must be >= 1")
    v_eff = _effective_vocab(vocab_size)
    gen = _as_generator(rng)

    u = torch.rand((batch_size,), generator=gen, dtype=torch.float64)
    n_reg = int((u < 0.50).sum().item())
    n_fsm = int(((u >= 0.50) & (u < 0.75)).sum().item())
    n_dyck = batch_size - n_reg - n_fsm

    parts: list[Tensor] = []
    if n_reg > 0:
        parts.append(_sample_register_overwrite_episodes(n_reg, seq_len, v_eff, gen))
    if n_fsm > 0:
        parts.append(_sample_sparse_fsm_episodes(n_fsm, seq_len, v_eff, gen))
    if n_dyck > 0:
        dyck_seed = _rand_int(gen, 0, 2**31 - 1)
        parts.append(
            sample_dyck(
                n_dyck,
                seq_len,
                vocab_size=vocab_size,
                seed=dyck_seed,
                n_types=32,
                max_depth=6,
            )
        )

    out = torch.cat(parts, dim=0)
    perm = torch.randperm(batch_size, generator=gen)
    return out[perm]


def sample_hybrid_compiler(
    batch_size: int,
    seq_len: int,
    vocab_size: int = 256,
    rng: int | torch.Generator = 0,
) -> Tensor:
    """40% ``uniform_span_copy`` + 30% ``assoc_recall`` + 30% ``state_machine``."""
    if batch_size < 1 or seq_len < 1:
        raise ValueError(f"batch_size ({batch_size}) and seq_len ({seq_len}) must be >= 1")
    gen = _as_generator(rng)

    u = torch.rand((batch_size,), generator=gen, dtype=torch.float64)
    n_copy = int((u < 0.40).sum().item())
    n_ar = int(((u >= 0.40) & (u < 0.70)).sum().item())
    n_sm = batch_size - n_copy - n_ar

    parts: list[Tensor] = []
    if n_copy > 0:
        parts.append(sample_uniform_span_copy(n_copy, seq_len, vocab_size=vocab_size, rng=gen))
    if n_ar > 0:
        parts.append(sample_assoc_recall(n_ar, seq_len, vocab_size=vocab_size, rng=gen))
    if n_sm > 0:
        parts.append(sample_state_machine(n_sm, seq_len, vocab_size=vocab_size, rng=gen))

    out = torch.cat(parts, dim=0)
    perm = torch.randperm(batch_size, generator=gen)
    return out[perm]


STREAM_GENERATORS_V2: dict[str, Callable[..., Tensor]] = {
    "uniform_span_copy": sample_uniform_span_copy,
    "assoc_recall": sample_assoc_recall,
    "state_machine": sample_state_machine,
    "hybrid_compiler": sample_hybrid_compiler,
    "uniform_iid": sample_uniform_iid,
}


# ---------------------------------------------------------------------------
# 2. Upgraded Mechanistic Circuit Probes (Stage-2 & Stage-3)
# ---------------------------------------------------------------------------

def _forward_with_head_ov_ablation(
    model: TinyCompilerLM,
    input_ids: Tensor,
    ablate_layer: int,
    ablate_head: int,
    mode: str = "causal",
) -> Tensor:
    """Run ``TinyCompilerLM`` forward while zeroing head ``(ablate_layer, ablate_head)`` pre-``o_proj``."""
    B, T = input_ids.shape
    device = input_ids.device
    cfg = model.cfg

    h = model.embed_tokens(input_ids)
    position_ids = torch.arange(T, device=device).unsqueeze(0).expand(B, -1)
    cos, sin = _build_rope_from_positions(position_ids, cfg.head_dim, cfg.rope_theta)
    attn_mask, is_causal = _resolve_attention_mode(mode, B, T, None, device)

    for li, layer in enumerate(model.layers):
        if li != ablate_layer:
            h = layer(h, cos, sin, attn_mask=attn_mask, is_causal=is_causal)
        else:
            # Explicit block forward with head output zeroed before o_proj (zero weight mutation)
            h_norm = layer.norm1(h)
            q = layer.q_proj(h_norm).view(B, T, layer.n_heads, layer.head_dim).transpose(1, 2)
            k = layer.k_proj(h_norm).view(B, T, layer.n_heads, layer.head_dim).transpose(1, 2)
            v = layer.v_proj(h_norm).view(B, T, layer.n_heads, layer.head_dim).transpose(1, 2)
            q = _apply_rope(q, cos, sin)
            k = _apply_rope(k, cos, sin)
            sdpa_causal = bool(is_causal and attn_mask is None)
            attn_out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, is_causal=sdpa_causal
            )
            attn_out = attn_out.clone()
            attn_out[:, ablate_head, :, :] = 0.0
            attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, layer.hidden_size)
            h = h + layer.o_proj(attn_out)

            h2 = layer.norm2(h)
            h = h + layer.down_proj(F.silu(layer.gate_proj(h2)) * layer.up_proj(h2))

    return model.lm_head(model.norm(h))


@torch.no_grad()
def probe_stage2_stage3_circuits(
    model: TinyCompilerLM,
    device: torch.device | str = "cpu",
    *,
    seed: int = 9101,
    batch_size: int = 16,
    repeat_lens: Sequence[int] = (17, 31, 47),
    mode: str = "causal",
) -> dict[str, Any]:
    """Comprehensive Stage-2 (coprime induction + causal OV ablation) & Stage-3 (overwrite + KV) probe.

    1. **Multi-P Coprime Induction Probe:** Probes across ``P in repeat_lens`` (default ``(17, 31, 47)``)
       on fresh unseen uniform distinct-token sequences ``[A_0..A_{P-1}, A_0..A_{P-1}]``.
       Eliminates fixed-lag positional head false positives via ``min_P_max_ind`` and per-head
       coprime minimum scores. Computes dynamic topological ``recommended_cut_layer`` satisfying
       ``best_prev_layer < cut <= best_ind_layer`` whenever ``best_prev_layer < best_ind_layer``.
    2. **Causal OV Copy Verification:** Zeros the top induction head's OV contribution before
       ``o_proj`` on repeated tokens and measures fp32 ``ov_ablation_loss_delta``.
    3. **Stage-3 Overwrite Probe:** Fresh ``[k][v_1]...[k][v_2]...[k]->?`` sequences measuring
       ``overwrite_acc`` and ``recency_attn_v2``.
    4. **Held-out ``[k][v]`` Query Accuracy:** Fresh uniform bijection query accuracy ``assoc_query_acc``.
    """
    dev = torch.device(device)
    cfg = model.cfg
    v_eff = _effective_vocab(cfg.vocab_size)
    n_layers = cfg.n_layers
    n_heads = cfg.n_heads

    if len(repeat_lens) == 0:
        raise ValueError("repeat_lens must be non-empty")
    for P in repeat_lens:
        if P < 3:
            raise ValueError(f"Each repeat_len P must be >= 3, got {P}")
        if 2 * P > cfg.max_seq_len:
            raise ValueError(
                f"2 * P ({2 * P}) exceeds model.cfg.max_seq_len ({cfg.max_seq_len}); "
                f"increase max_seq_len or pass smaller repeat_lens"
            )
        if P > v_eff:
            raise ValueError(f"repeat_len P ({P}) exceeds effective vocab ({v_eff})")

    was_training = model.training
    model.eval()

    try:
        # ------------------------------------------------------------------
        # Part 1: Multi-P Coprime Induction & Previous-Token Probe
        # ------------------------------------------------------------------
        prev_accum = [[0.0 for _ in range(n_heads)] for _ in range(n_layers)]
        ind_by_P: dict[int, list[list[float]]] = {}
        max_ind_by_P: dict[int, float] = {}
        ov_input_ids: Tensor | None = None
        ov_P = int(repeat_lens[len(repeat_lens) // 2])

        for p_idx, P in enumerate(repeat_lens):
            P_int = int(P)
            T = 2 * P_int
            gen = torch.Generator(device="cpu").manual_seed(int(seed) + p_idx * 997)
            first_half = torch.empty((batch_size, P_int), dtype=torch.long)
            for b in range(batch_size):
                first_half[b] = torch.randperm(v_eff, generator=gen)[:P_int]
            input_ids = torch.cat([first_half, first_half], dim=1).to(device=dev)
            if P_int == ov_P:
                ov_input_ids = input_ids

            h = model.embed_tokens(input_ids)
            pos = torch.arange(T, device=dev).unsqueeze(0).expand(batch_size, -1)
            cos, sin = _build_rope_from_positions(pos, cfg.head_dim, cfg.rope_theta)
            attn_mask, is_causal = _resolve_attention_mode(mode, batch_size, T, None, dev)

            q_prev = torch.arange(1, T, device=dev)
            k_prev = q_prev - 1
            q_ind = torch.arange(P_int, T - 1, device=dev)
            k_ind = torch.arange(1, P_int, device=dev)

            p_ind_scores: list[list[float]] = []
            for li, layer in enumerate(model.layers):
                h, attn = layer(
                    h,
                    cos,
                    sin,
                    attn_mask=attn_mask,
                    is_causal=is_causal,
                    return_attn_weights=True,
                )
                p_sc = attn[:, :, q_prev, k_prev].mean(dim=(0, 2)).cpu().tolist()
                i_sc = attn[:, :, q_ind, k_ind].mean(dim=(0, 2)).cpu().tolist()
                for hi in range(n_heads):
                    prev_accum[li][hi] += float(p_sc[hi]) / float(len(repeat_lens))
                p_ind_scores.append([float(v) for v in i_sc])

            ind_by_P[P_int] = p_ind_scores
            max_ind_by_P[P_int] = float(max(max(row) for row in p_ind_scores))

        # Per-head coprime induction score = min across all P
        head_min_P_ind = [
            [
                float(min(ind_by_P[int(P)][li][hi] for P in repeat_lens))
                for hi in range(n_heads)
            ]
            for li in range(n_layers)
        ]

        best_prev_layer, best_prev_head, max_prev = 0, 0, -1.0
        best_ind_layer, best_ind_head, best_head_min_P_ind = 0, 0, -1.0
        for li in range(n_layers):
            for hi in range(n_heads):
                if prev_accum[li][hi] > max_prev:
                    max_prev = float(prev_accum[li][hi])
                    best_prev_layer = li
                    best_prev_head = hi
                if head_min_P_ind[li][hi] > best_head_min_P_ind:
                    best_head_min_P_ind = float(head_min_P_ind[li][hi])
                    best_ind_layer = li
                    best_ind_head = hi

        min_P_max_ind = float(min(max_ind_by_P.values()))

        # Dynamic topological cut satisfying best_prev_layer < cut <= best_ind_layer
        if best_prev_layer < best_ind_layer:
            recommended_cut_layer = (best_prev_layer + best_ind_layer + 1) // 2
        else:
            recommended_cut_layer = max(1, n_layers // 2)

        # ------------------------------------------------------------------
        # Part 2: Causal OV Copy Verification on Top Induction Head
        # ------------------------------------------------------------------
        assert ov_input_ids is not None
        mask_id = cfg.vocab_size - 1
        rep_targets = ov_input_ids[:, ov_P + 1 : 2 * ov_P]
        if mode == "mlm":
            ov_in = ov_input_ids.clone()
            ov_in[:, ov_P + 1 : 2 * ov_P] = mask_id
            base_logits = model(ov_in, mode=mode).float()
            abl_logits = _forward_with_head_ov_ablation(
                model,
                ov_in,
                ablate_layer=best_ind_layer,
                ablate_head=best_ind_head,
                mode=mode,
            ).float()
            rep_base_logits = base_logits[:, ov_P + 1 : 2 * ov_P, :]
            rep_abl_logits = abl_logits[:, ov_P + 1 : 2 * ov_P, :]
        else:
            base_logits = model(ov_input_ids, mode=mode).float()
            abl_logits = _forward_with_head_ov_ablation(
                model,
                ov_input_ids,
                ablate_layer=best_ind_layer,
                ablate_head=best_ind_head,
                mode=mode,
            ).float()
            # Evaluate next-token prediction on repeated second-half tokens [ov_P .. 2*ov_P - 2] -> [ov_P + 1 .. 2*ov_P - 1]
            rep_base_logits = base_logits[:, ov_P : 2 * ov_P - 1, :]
            rep_abl_logits = abl_logits[:, ov_P : 2 * ov_P - 1, :]

        ov_baseline_loss = float(
            F.cross_entropy(rep_base_logits.reshape(-1, cfg.vocab_size), rep_targets.reshape(-1)).item()
        )
        ov_ablated_loss = float(
            F.cross_entropy(rep_abl_logits.reshape(-1, cfg.vocab_size), rep_targets.reshape(-1)).item()
        )
        ov_ablation_loss_delta = float(ov_ablated_loss - ov_baseline_loss)
        ov_baseline_acc = float((rep_base_logits.argmax(dim=-1) == rep_targets).float().mean().item())
        ov_ablated_acc = float((rep_abl_logits.argmax(dim=-1) == rep_targets).float().mean().item())

        # ------------------------------------------------------------------
        # Part 3: Stage-3 Overwrite Probe ([k][v_1] ... [k][v_2] ... [k] -> ?)
        # ------------------------------------------------------------------
        ow_T = min(64, cfg.max_seq_len)
        if ow_T < 10:
            raise ValueError(f"max_seq_len ({cfg.max_seq_len}) too small for Stage-3 overwrite probe (need >= 10)")
        ow_gen = torch.Generator(device="cpu").manual_seed(int(seed) + 31337)
        ow_pos1 = max(1, ow_T // 6)
        ow_pos2 = max(ow_pos1 + 3, (ow_T * 2) // 3)
        ow_pos_q = ow_T - 2

        ow_seqs = torch.empty((batch_size, ow_T), dtype=torch.long)
        ow_v1 = torch.empty((batch_size,), dtype=torch.long)
        ow_v2 = torch.empty((batch_size,), dtype=torch.long)
        for b in range(batch_size):
            # Distinct tokens for distractors, k, v1, v2
            pool = _fill_distinct_uniform(max(ow_T + 4, 6), v_eff, ow_gen)
            k_tok, v1_tok, v2_tok = pool[0], pool[1], pool[2]
            dist = pool[3:]
            row = dist[:ow_T]
            row[ow_pos1] = k_tok
            row[ow_pos1 + 1] = v1_tok
            row[ow_pos2] = k_tok
            row[ow_pos2 + 1] = v2_tok
            row[ow_pos_q] = k_tok
            row[ow_pos_q + 1] = v2_tok
            ow_seqs[b] = torch.tensor(row, dtype=torch.long)
            ow_v1[b] = v1_tok
            ow_v2[b] = v2_tok

        ow_seqs_in = ow_seqs.clone()
        if mode == "mlm":
            ow_seqs_in[:, ow_pos_q + 1] = mask_id
        ow_seqs_dev = ow_seqs_in.to(device=dev)
        ow_read_pos = ow_pos_q + 1 if mode == "mlm" else ow_pos_q
        h_ow = model.embed_tokens(ow_seqs_dev)
        pos_ow = torch.arange(ow_T, device=dev).unsqueeze(0).expand(batch_size, -1)
        cos_ow, sin_ow = _build_rope_from_positions(pos_ow, cfg.head_dim, cfg.rope_theta)
        ow_mask, ow_causal = _resolve_attention_mode(mode, batch_size, ow_T, None, dev)

        best_recency_attn_v2 = 0.0
        best_recency_attn_v1 = 0.0
        for layer in model.layers:
            h_ow, attn_ow = layer(
                h_ow,
                cos_ow,
                sin_ow,
                attn_mask=ow_mask,
                is_causal=ow_causal,
                return_attn_weights=True,
            )
            # Attention from query/masked position to v2 (ow_pos2 + 1) and v1 (ow_pos1 + 1)
            a_v2 = attn_ow[:, :, ow_read_pos, ow_pos2 + 1].mean(dim=0)  # [n_heads]
            a_v1 = attn_ow[:, :, ow_read_pos, ow_pos1 + 1].mean(dim=0)  # [n_heads]
            layer_max_v2, max_h = a_v2.max(dim=0)
            if float(layer_max_v2.item()) > best_recency_attn_v2:
                best_recency_attn_v2 = float(layer_max_v2.item())
                best_recency_attn_v1 = float(a_v1[int(max_h.item())].item())

        ow_logits = model.lm_head(model.norm(h_ow)).float()
        ow_preds = ow_logits[:, ow_read_pos, :].argmax(dim=-1).cpu()
        overwrite_acc = float((ow_preds == ow_v2).float().mean().item())
        overwrite_v1_err_rate = float((ow_preds == ow_v1).float().mean().item())

        # ------------------------------------------------------------------
        # Part 4: Held-out [k][v] Associative Query Accuracy
        # ------------------------------------------------------------------
        ar_T = min(96, cfg.max_seq_len)
        ar_K = max(2, min(12, ar_T // 5, v_eff // 3))
        ar_gen = torch.Generator(device="cpu").manual_seed(int(seed) + 51517)
        ar_seqs = torch.empty((batch_size, ar_T), dtype=torch.long)
        ar_targets = torch.empty((batch_size,), dtype=torch.long)
        ar_q_pos = ar_T - 2

        for b in range(batch_size):
            perm = torch.randperm(v_eff, generator=ar_gen).tolist()
            keys = perm[:ar_K]
            dist_pool = perm[ar_K:] if len(perm) > ar_K else perm
            n_dist = len(dist_pool)
            val_idx = torch.randint(0, n_dist, (ar_K,), generator=ar_gen, dtype=torch.long).tolist()
            vals = [dist_pool[i] for i in val_idx]

            row = [dist_pool[_rand_int(ar_gen, 0, n_dist - 1)] for _ in range(ar_T)]
            pos_cursor = 0
            for ki in range(ar_K):
                if pos_cursor + 2 >= ar_q_pos:
                    break
                row[pos_cursor] = keys[ki]
                row[pos_cursor + 1] = vals[ki]
                pos_cursor += 2 + _rand_int(ar_gen, 0, 2)

            q_idx = _rand_int(ar_gen, 0, ar_K - 1)
            row[ar_q_pos] = keys[q_idx]
            row[ar_q_pos + 1] = vals[q_idx]
            ar_seqs[b] = torch.tensor(row, dtype=torch.long)
            ar_targets[b] = vals[q_idx]

        ar_seqs_in = ar_seqs.clone()
        if mode == "mlm":
            ar_seqs_in[:, ar_q_pos + 1] = mask_id
        ar_read_pos = ar_q_pos + 1 if mode == "mlm" else ar_q_pos
        ar_logits = model(ar_seqs_in.to(device=dev), mode=mode).float()
        ar_preds = ar_logits[:, ar_read_pos, :].argmax(dim=-1).cpu()
        assoc_query_acc = float((ar_preds == ar_targets).float().mean().item())

    finally:
        if was_training:
            model.train()

    return {
        "max_prev": float(max_prev),
        "best_prev_layer": int(best_prev_layer),
        "best_prev_head": int(best_prev_head),
        "max_ind_by_P": max_ind_by_P,
        "min_P_max_ind": float(min_P_max_ind),
        "best_head_min_P_ind": float(best_head_min_P_ind),
        "best_ind_layer": int(best_ind_layer),
        "best_ind_head": int(best_ind_head),
        "recommended_cut_layer": int(recommended_cut_layer),
        "ov_baseline_loss": float(ov_baseline_loss),
        "ov_ablated_loss": float(ov_ablated_loss),
        "ov_ablation_loss_delta": float(ov_ablation_loss_delta),
        "ov_baseline_acc": float(ov_baseline_acc),
        "ov_ablated_acc": float(ov_ablated_acc),
        "overwrite_acc": float(overwrite_acc),
        "overwrite_v1_err_rate": float(overwrite_v1_err_rate),
        "recency_attn_v2": float(best_recency_attn_v2),
        "recency_attn_v1": float(best_recency_attn_v1),
        "assoc_query_acc": float(assoc_query_acc),
        "repeat_lens": [int(p) for p in repeat_lens],
        "mode": mode,
    }


# ---------------------------------------------------------------------------
# 3. Interrupt-Safe Pretraining with Atomic Checkpointing & Live JSONL Curve
# ---------------------------------------------------------------------------

def _atomic_torch_save(obj: dict[str, Any], path: Path) -> None:
    """Write ``obj`` to a sibling temp file and atomically replace ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp_path)
    os.replace(tmp_path, path)


def _cast_state_dict(
    state_dict: dict[str, Tensor],
    save_dtype: torch.dtype | None,
) -> dict[str, Tensor]:
    out: dict[str, Tensor] = {}
    for k, v in state_dict.items():
        t = v.detach().cpu()
        if save_dtype is not None and t.is_floating_point():
            t = t.to(dtype=save_dtype)
        out[k] = t
    return out


def train_compiler_v2(
    cfg: CompilerConfig,
    stream_name: str,
    objective: str,
    *,
    total_tokens: int,
    batch_size: int = 32,
    lr: float = 3e-4,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
    seed: int = 42,
    compile_model: bool = False,
    verbose: bool = True,
    seq_len: int | None = None,
    weight_decay: float = 0.1,
    grad_clip: float = 1.0,
    warmup_frac: float = 0.05,
    mlm_mask_prob: float = 0.15,
    eval_batches: int = 4,
    ckpt_dir: str | Path | None = None,
    ckpt_every: int = 500,
    run_name: str | None = None,
    resume_path: str | Path | None = None,
    ckpt_dtype: torch.dtype | None = None,
    stop_at_step: int | None = None,
    probe_kwargs: dict[str, Any] | None = None,
    stream_kwargs: dict[str, Any] | None = None,
) -> tuple[TinyCompilerLM, dict[str, Any]]:
    """Interrupt-safe pretraining loop for Exp 10B (``causal`` or ``mlm``).

    - Deterministic per-step seeding: ``batch_seed = seed * 1_000_003 + step * 97 + 13``.
    - Atomic checkpointing every ``ckpt_every`` steps (``tmp`` + ``os.replace``) saving
      ``{step, model_state_dict, optimizer_state_dict, history, cfg, seed}``.
    - Live JSONL phase-transition curve (``curve_{name}.jsonl``) logging loss, acc,
      ``max_prev``, ``min_P_max_ind``, ``assoc_query_acc``, and ``overwrite_acc``
      every ``ckpt_every`` steps.
    - Exact ``resume_path`` continuation from any saved checkpoint.
    """
    if stream_name not in STREAM_GENERATORS_V2:
        raise ValueError(
            f"Unknown stream_name {stream_name!r}; expected one of {sorted(STREAM_GENERATORS_V2)}"
        )
    if objective not in ("causal", "mlm"):
        raise ValueError(f"Unknown objective {objective!r}; expected 'causal' or 'mlm'")
    if total_tokens < 1 or batch_size < 1:
        raise ValueError(f"total_tokens ({total_tokens}) and batch_size ({batch_size}) must be >= 1")
    if ckpt_every < 1:
        raise ValueError(f"ckpt_every must be >= 1, got {ckpt_every}")

    T = cfg.max_seq_len if seq_len is None else int(seq_len)
    if T < 4 or T > cfg.max_seq_len:
        raise ValueError(f"seq_len must be in [4, {cfg.max_seq_len}], got {T}")

    dev = torch.device(device)
    gen_fn = STREAM_GENERATORS_V2[stream_name]
    s_kwargs = dict(stream_kwargs) if stream_kwargs else {}
    p_kwargs = dict(probe_kwargs) if probe_kwargs else {}

    tokens_per_step = batch_size * T
    n_steps = max(1, math.ceil(total_tokens / tokens_per_step))
    warmup_steps = max(1, int(round(n_steps * warmup_frac))) if n_steps > 4 else 0

    model = TinyCompilerLM(cfg, init_seed=seed).to(device=dev)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        betas=(0.9, 0.95),
        weight_decay=weight_decay,
    )

    start_step = 0
    history: list[dict[str, Any]] = []
    if resume_path is not None:
        rpath = Path(resume_path)
        if not rpath.exists():
            raise FileNotFoundError(f"resume_path does not exist: {rpath}")
        ckpt = torch.load(rpath, map_location="cpu", weights_only=False)
        model.load_state_dict(
            {k: v.to(device=dev, dtype=torch.float32) for k, v in ckpt["model_state_dict"].items()}
        )
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        for state in optimizer.state.values():
            for sk, sv in state.items():
                if isinstance(sv, Tensor):
                    state[sk] = sv.to(device=dev)
        start_step = int(ckpt["step"])
        history = list(ckpt.get("history", []))

    train_mod: nn.Module = torch.compile(model) if compile_model else model

    def _lr_for_step(step_idx: int) -> float:
        if warmup_steps > 0 and step_idx < warmup_steps:
            return lr * float(step_idx + 1) / float(warmup_steps)
        if n_steps <= warmup_steps + 1:
            return lr
        progress = float(step_idx - warmup_steps) / float(max(1, n_steps - warmup_steps - 1))
        min_lr = 0.1 * lr
        return min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * progress))

    use_amp = dtype in (torch.bfloat16, torch.float16) and dev.type in ("cuda", "cpu")
    if use_amp and dev.type == "cpu" and dtype == torch.float16:
        use_amp = False

    name_tag = run_name or f"{stream_name}_{objective}_s{seed}"
    ckpt_root = Path(ckpt_dir) if ckpt_dir is not None else None
    ckpt_path = (ckpt_root / f"ckpt_{name_tag}.pt") if ckpt_root is not None else None
    curve_path = (ckpt_root / f"curve_{name_tag}.jsonl") if ckpt_root is not None else None
    if ckpt_root is not None:
        ckpt_root.mkdir(parents=True, exist_ok=True)
        # If starting fresh (not resuming), reset any stale curve file
        if start_step == 0 and curve_path is not None and curve_path.exists():
            curve_path.unlink()

    t0 = time.perf_counter()
    model.train()

    end_step = n_steps if stop_at_step is None else min(n_steps, int(stop_at_step))

    for step in range(start_step, end_step):
        cur_lr = _lr_for_step(step)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        batch_seed = int(seed) * 1_000_003 + step * 97 + 13
        tokens = gen_fn(batch_size, T, cfg.vocab_size, batch_seed, **s_kwargs).to(device=dev)
        step_gen = torch.Generator(device="cpu").manual_seed(batch_seed + 7919)

        optimizer.zero_grad(set_to_none=True)
        amp_ctx = (
            torch.amp.autocast(device_type=dev.type, dtype=dtype)
            if use_amp
            else contextlib.nullcontext()
        )
        with amp_ctx:
            loss, acc = _compute_objective_loss(
                train_mod,
                tokens,
                objective,
                cfg.vocab_size,
                step_gen,
                mlm_mask_prob=mlm_mask_prob,
            )

        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite training loss at step {step}: {loss.item()}")

        loss.backward()
        if grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        step_done = step + 1
        loss_val = float(loss.item())
        rec = {
            "step": step_done,
            "tokens_seen": step_done * tokens_per_step,
            "loss": loss_val,
            "acc": float(acc),
            "lr": float(cur_lr),
        }
        history.append(rec)

        should_ckpt = (step_done % ckpt_every == 0) or (step_done == end_step)
        if should_ckpt and ckpt_root is not None:
            probe_mode = "causal" if objective == "causal" else "mlm"
            probe = probe_stage2_stage3_circuits(
                model,
                device=dev,
                seed=int(seed) + 9101,
                mode=probe_mode,
                **p_kwargs,
            )
            curve_entry = {
                "step": step_done,
                "tokens_seen": step_done * tokens_per_step,
                "loss": loss_val,
                "acc": float(acc),
                "lr": float(cur_lr),
                "max_prev": probe["max_prev"],
                "min_P_max_ind": probe["min_P_max_ind"],
                "best_head_min_P_ind": probe["best_head_min_P_ind"],
                "ov_ablation_loss_delta": probe["ov_ablation_loss_delta"],
                "assoc_query_acc": probe["assoc_query_acc"],
                "overwrite_acc": probe["overwrite_acc"],
                "recency_attn_v2": probe["recency_attn_v2"],
                "recommended_cut_layer": probe["recommended_cut_layer"],
            }
            assert curve_path is not None and ckpt_path is not None
            payload = {
                "step": step_done,
                "model_state_dict": _cast_state_dict(model.state_dict(), ckpt_dtype),
                "optimizer_state_dict": optimizer.state_dict(),
                "history": history,
                "cfg": asdict(cfg),
                "seed": int(seed),
                "stream_name": stream_name,
                "objective": objective,
                "n_steps": n_steps,
                "seq_len": T,
                "batch_size": batch_size,
            }
            _atomic_torch_save(payload, ckpt_path)

            with curve_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(curve_entry) + "\n")
                fh.flush()

        if verbose and (
            step == start_step
            or step_done == n_steps
            or step_done % max(1, n_steps // 10) == 0
        ):
            print(
                f"[exp10:{stream_name}:{objective}] step {step_done}/{n_steps} "
                f"loss={loss_val:.4f} acc={acc:.4f} lr={cur_lr:.2e}",
                flush=True,
            )

    # Held-out evaluation on disjoint seeds
    model.eval()
    eval_losses: list[float] = []
    eval_accs: list[float] = []
    with torch.no_grad():
        for ei in range(max(1, eval_batches)):
            eval_seed = int(seed) * 1_000_003 + 900_000 + ei * 131
            tokens = gen_fn(batch_size, T, cfg.vocab_size, eval_seed, **s_kwargs).to(device=dev)
            eval_gen = torch.Generator(device="cpu").manual_seed(eval_seed + 4219)
            amp_ctx = (
                torch.amp.autocast(device_type=dev.type, dtype=dtype)
                if use_amp
                else contextlib.nullcontext()
            )
            with amp_ctx:
                e_loss, e_acc = _compute_objective_loss(
                    model,
                    tokens,
                    objective,
                    cfg.vocab_size,
                    eval_gen,
                    mlm_mask_prob=mlm_mask_prob,
                )
            eval_losses.append(float(e_loss.item()))
            eval_accs.append(float(e_acc))

    elapsed = time.perf_counter() - t0
    metrics: dict[str, Any] = {
        "stream_name": stream_name,
        "objective": objective,
        "cfg": asdict(cfg),
        "n_steps": n_steps,
        "completed_steps": len(history),
        "seq_len": T,
        "batch_size": batch_size,
        "total_tokens_seen": len(history) * tokens_per_step,
        "initial_loss": history[0]["loss"] if history else float("nan"),
        "final_loss": history[-1]["loss"] if history else float("nan"),
        "eval_loss": float(sum(eval_losses) / len(eval_losses)),
        "eval_acc": float(sum(eval_accs) / len(eval_accs)),
        "history": history,
        "non_emb_params": model.non_embedding_param_count(),
        "elapsed_sec": float(elapsed),
        "ckpt_path": str(ckpt_path) if ckpt_path is not None else None,
        "curve_path": str(curve_path) if curve_path is not None else None,
    }
    return model, metrics


# ---------------------------------------------------------------------------
# 4. Full-Depth Slice Helper (Preserving L0)
# ---------------------------------------------------------------------------

def make_full_compiler_slice(
    model: TinyCompilerLM,
    *,
    row_shuffle: bool = False,
    mode: str | None = None,
    shuffle_seed: int = 7,
    compute_dtype: torch.dtype = torch.float32,
    causal_override: bool | None = None,
    bidirectional: bool = False,
) -> FrozenCompilerSlice:
    """Wrap ``TinyCompilerLM`` at full depth ``start=0, end=n_layers`` (never amputating L0).

    Args:
        model: Source ``TinyCompilerLM`` (not mutated).
        row_shuffle: If ``True``, apply exact row-permutation control to every linear layer.
        mode: Optional explicit ``FrozenCompilerSlice`` mode (``'pretrained'``, ``'row_shuffle'``,
            or ``'random_init'``). Cannot conflict with ``row_shuffle=True``.
        shuffle_seed: Seed for ``row_shuffle`` or ``random_init``.
        compute_dtype: Frozen slice compute dtype (default ``fp32``).
        causal_override: Optional override for attention directionality (for MLM causal vs
            bidirectional controls): ``True`` forces causal (``bidirectional=False``),
            ``False`` forces bidirectional (``bidirectional=True``), ``None`` uses ``bidirectional``.
        bidirectional: Default directionality when ``causal_override is None``.
    """
    if mode is None:
        slice_mode = "row_shuffle" if row_shuffle else "pretrained"
    else:
        if row_shuffle and mode != "row_shuffle":
            raise ValueError(f"Conflicting row_shuffle=True and mode={mode!r}")
        slice_mode = mode

    if causal_override is None:
        eff_bidir = bool(bidirectional)
    else:
        eff_bidir = not bool(causal_override)

    return FrozenCompilerSlice(
        model=model,
        start=0,
        end=len(model.layers),
        mode=slice_mode,
        shuffle_seed=shuffle_seed,
        compute_dtype=compute_dtype,
        bidirectional=eff_bidir,
    )
