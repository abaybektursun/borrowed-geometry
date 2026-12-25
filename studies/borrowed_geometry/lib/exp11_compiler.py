"""Exp 11B: Closing the Universal Compiler (Unlocking C1a Without Language + Causal Head Knockout).

Extends Exp 10B with:
  1. Two strictly domain-alien, non-metric, permutation-invariant multi-example
     aggregation streams (tokens strictly in ``0..254``, ``vocab_size=256``,
     ``mask_id=255``) registered in ``STREAM_GENERATORS_V3``:
       - ``noisy_majority``: Bayesian mode aggregation over ``m in [5, 10]``
         noisy observations per key (``75%`` noisy-majority + ``25%`` ``uniform_span_copy``).
       - ``multi_key_vote``: Parallel orthogonal head superposition over paired
         attributes ``[a_i, b_i, y_i]`` (``60%`` multi-key-vote + ``20%``
         ``uniform_span_copy`` + ``20%`` ``register_overwrite``).
  2. Width-scaled 101M config ``d1024_exp11_config()`` and ``default_lr_for_config(cfg)``.
  3. Held-out noisy-aggregation & diffuse multi-example attention entropy probe
     ``probe_noisy_aggregation``.
  4. Non-mutating causal head knockout on continuous transfer tasks
     ``run_causal_head_knockout_on_task`` with layer-matched random controls and exact z-scores.
  5. Interrupt-safe ``train_compiler_v3`` supporting all ``STREAM_GENERATORS_V3`` streams.
"""
from __future__ import annotations

import contextlib
import json
import math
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
)
from .exp10_compiler import (
    STREAM_GENERATORS_V2,
    _as_generator,
    _atomic_torch_save,
    _cast_state_dict,
    _rand_float,
    _rand_int,
    _sample_register_overwrite_episodes,
    default_exp10_config,
    make_full_compiler_slice,
    probe_stage2_stage3_circuits,
    sample_uniform_span_copy,
    train_compiler_v2,
)
from .tasks import TaskBatch
from .transfer import LinearTransferModel, _compute_loss_and_metric, _rms_norm_paramfree

__all__ = [
    "CompilerConfig",
    "FrozenCompilerSlice",
    "TinyCompilerLM",
    "STREAM_GENERATORS_V2",
    "STREAM_GENERATORS_V3",
    "d1024_exp11_config",
    "default_exp10_config",
    "default_lr_for_config",
    "make_full_compiler_slice",
    "probe_noisy_aggregation",
    "probe_per_head_circuit_scores",
    "probe_stage2_stage3_circuits",
    "run_causal_head_knockout_on_task",
    "sample_multi_key_vote",
    "sample_noisy_majority",
    "train_compiler_v2",
    "train_compiler_v3",
]


# ---------------------------------------------------------------------------
# 1. Width-Scaled Architecture Config & Learning Rate Helper
# ---------------------------------------------------------------------------

def d1024_exp11_config() -> CompilerConfig:
    """Width-scaled ~101.2M non-embedding ``TinyCompilerLM`` config (``8L, d=1024, 16H``)."""
    return CompilerConfig(
        n_layers=8,
        hidden_size=1024,
        n_heads=16,
        head_dim=64,
        ffn_size=2752,
        vocab_size=256,
        max_seq_len=256,
    )


def default_lr_for_config(cfg: CompilerConfig) -> float:
    """Width-scaled default peak LR: ``1e-3`` for ``d=512``, ``5e-4`` for ``d=1024``."""
    if cfg.hidden_size <= 0:
        raise ValueError(f"cfg.hidden_size must be positive, got {cfg.hidden_size}")
    return float(1e-3 * (512.0 / float(cfg.hidden_size)))


# ---------------------------------------------------------------------------
# 2. Strictly Domain-Alien Multi-Example Aggregation Streams (0..254)
# ---------------------------------------------------------------------------

def _sample_noisy_majority_episodes(
    n_seqs: int,
    seq_len: int,
    v_eff: int,
    gen: torch.Generator,
    *,
    min_keys: int = 6,
    max_keys: int = 10,
    min_vals: int = 4,
    max_vals: int = 6,
    min_occ: int = 5,
    max_occ: int = 10,
    p_true: float = 0.60,
    return_meta: bool = False,
) -> Tensor | tuple[Tensor, list[dict[str, Any]]]:
    """Generate pure per-episode noisy-majority aggregation sequences in ``[0, v_eff)``.

    Each episode samples fresh disjoint random keys ``K`` (``6..10``) and a disjoint
    categorical value pool ``V_ep`` (``4..6``), with latent map ``f: K -> V_ep``.
    Each key appears ``m_k in [5, 10]`` times in randomly interleaved ``[k, v_noisy]``
    pairs (emitting ``f(k)`` with probability ``p_true=0.60`` and a uniform distractor
    from ``V_ep \\ {f(k)}`` with probability ``0.40``), interspersed with uniform
    distractors disjoint from ``K U V_ep``. The sequence ends with clean final queries
    ``[k_q, f(k_q)]`` (each key queried at most once) rewarding Bayesian mode aggregation.
    """
    if n_seqs == 0:
        empty = torch.empty((0, seq_len), dtype=torch.long)
        return (empty, []) if return_meta else empty
    if seq_len < 12:
        raise ValueError(f"seq_len must be >= 12 for noisy_majority, got {seq_len}")
    if v_eff < 8:
        raise ValueError(f"Effective vocab ({v_eff}) too small for noisy_majority (need >= 8)")

    max_k_cap = max(2, min(int(max_keys), v_eff // 4, max(2, seq_len // 12)))
    min_k_cap = min(int(min_keys), max_k_cap)

    rows: list[list[int]] = []
    metas: list[dict[str, Any]] = []

    for _ in range(n_seqs):
        K = _rand_int(gen, min_k_cap, max_k_cap)
        max_v_cap = max(2, min(int(max_vals), v_eff - K - 1))
        min_v_cap = min(int(min_vals), max_v_cap)
        n_vals = _rand_int(gen, min_v_cap, max_v_cap)

        perm = torch.randperm(v_eff, generator=gen).tolist()
        keys = perm[:K]
        val_pool = perm[K : K + n_vals]
        distractor_pool = perm[K + n_vals :] if len(perm) > (K + n_vals) else perm[K:]
        n_dist = len(distractor_pool)

        # Latent categorical mapping v* = f(k) in V_ep
        true_val_idx = torch.randint(0, n_vals, (K,), generator=gen, dtype=torch.long).tolist()
        true_vals = [val_pool[i] for i in true_val_idx]

        # Reserve final query block (each key queried at most once so no 1-NN clean copy)
        n_queries = min(K, max(1, seq_len // 10))
        obs_pair_budget = (seq_len - 2 * n_queries) // 2
        if obs_pair_budget < K:
            n_queries = max(1, min(K, seq_len // 6))
            obs_pair_budget = max(K, (seq_len - 2 * n_queries) // 2)

        eff_max_m = max(1, min(int(max_occ), obs_pair_budget // K))
        eff_min_m = min(int(min_occ), eff_max_m)

        # Build noisy observation pairs (key_idx, key_tok, noisy_val_tok)
        obs_pairs: list[tuple[int, int, int]] = []
        for ki in range(K):
            m_k = _rand_int(gen, eff_min_m, eff_max_m)
            k_tok = keys[ki]
            v_star = true_vals[ki]
            other_vals = [v for v in val_pool if v != v_star]
            n_other = len(other_vals)
            for _m in range(m_k):
                if _rand_float(gen) < p_true or n_other == 0:
                    v_emit = v_star
                else:
                    v_emit = other_vals[_rand_int(gen, 0, n_other - 1)]
                obs_pairs.append((ki, k_tok, v_emit))

        # Randomly interleave all observation pairs across keys
        obs_order = torch.randperm(len(obs_pairs), generator=gen).tolist()
        obs_pairs = [obs_pairs[i] for i in obs_order]

        # Distribute remaining tokens as uniform distractors within the observation prefix
        n_obs_tokens = 2 * len(obs_pairs)
        n_query_tokens = 2 * n_queries
        n_fill = seq_len - n_obs_tokens - n_query_tokens
        if n_fill < 0:
            raise RuntimeError(
                f"Internal budget overflow in noisy_majority: n_fill={n_fill} for seq_len={seq_len}"
            )

        # Place n_fill distractor tokens into (len(obs_pairs) + 1) inter-pair slots
        n_slots = len(obs_pairs) + 1
        slot_counts = [0] * n_slots
        if n_fill > 0:
            chosen_slots = torch.randint(0, n_slots, (n_fill,), generator=gen, dtype=torch.long).tolist()
            for s_idx in chosen_slots:
                slot_counts[s_idx] += 1

        seq: list[int] = []
        occ_key_positions: dict[int, list[int]] = {ki: [] for ki in range(K)}
        occ_val_positions: dict[int, list[int]] = {ki: [] for ki in range(K)}

        for idx, (ki, k_tok, v_emit) in enumerate(obs_pairs):
            for _d in range(slot_counts[idx]):
                seq.append(distractor_pool[_rand_int(gen, 0, n_dist - 1)])
            pos = len(seq)
            occ_key_positions[ki].append(pos)
            occ_val_positions[ki].append(pos + 1)
            seq.append(k_tok)
            seq.append(v_emit)

        for _d in range(slot_counts[len(obs_pairs)]):
            seq.append(distractor_pool[_rand_int(gen, 0, n_dist - 1)])

        # Append final queries [k_q, v*] in random order (distinct keys)
        q_order = torch.randperm(K, generator=gen)[:n_queries].tolist()
        query_records: list[dict[str, Any]] = []
        for ki in q_order:
            q_pos = len(seq)
            k_tok = keys[ki]
            v_star = true_vals[ki]
            seq.append(k_tok)
            seq.append(v_star)
            query_records.append(
                {
                    "q_pos": q_pos,
                    "key": k_tok,
                    "target": v_star,
                    "prior_key_positions": list(occ_key_positions[ki]),
                    "prior_val_positions": list(occ_val_positions[ki]),
                }
            )

        assert len(seq) == seq_len, f"Expected length {seq_len}, got {len(seq)}"
        rows.append(seq)
        if return_meta:
            metas.append(
                {
                    "K": K,
                    "n_vals": n_vals,
                    "keys": keys,
                    "val_pool": val_pool,
                    "queries": query_records,
                }
            )

    tensor = torch.tensor(rows, dtype=torch.long)
    return (tensor, metas) if return_meta else tensor


def sample_noisy_majority(
    batch_size: int,
    seq_len: int,
    vocab_size: int = 256,
    rng: int | torch.Generator = 0,
) -> Tensor:
    """75% noisy-majority Bayesian mode aggregation + 25% ``uniform_span_copy`` (tokens in ``0..254``)."""
    if batch_size < 1 or seq_len < 1:
        raise ValueError(f"batch_size ({batch_size}) and seq_len ({seq_len}) must be >= 1")
    v_eff = _effective_vocab(vocab_size)
    gen = _as_generator(rng)

    u = torch.rand((batch_size,), generator=gen, dtype=torch.float64)
    n_copy = int((u < 0.25).sum().item())
    n_nm = batch_size - n_copy

    parts: list[Tensor] = []
    if n_nm > 0:
        parts.append(_sample_noisy_majority_episodes(n_nm, seq_len, v_eff, gen))
    if n_copy > 0:
        parts.append(sample_uniform_span_copy(n_copy, seq_len, vocab_size=vocab_size, rng=gen))

    out = torch.cat(parts, dim=0)
    perm = torch.randperm(batch_size, generator=gen)
    return out[perm]


def _sample_multi_key_vote_episodes(
    n_seqs: int,
    seq_len: int,
    v_eff: int,
    gen: torch.Generator,
    *,
    min_attrs: int = 6,
    max_attrs: int = 8,
    min_outcomes: int = 2,
    max_outcomes: int = 3,
    p_agree: float = 0.75,
    return_meta: bool = False,
) -> Tensor | tuple[Tensor, list[dict[str, Any]]]:
    """Generate pure per-episode multi-key vote sequences ``[a_i, b_i, y_i]`` in ``[0, v_eff)``.

    Per-episode fresh disjoint attribute sets ``A, B`` (``6..8`` symbols each) and
    discrete outcome symbols ``Y`` (``2..3`` symbols), with latent tags ``h_A: A -> Y``
    and ``h_B: B -> Y``. Each observation tuple ``[a_i, b_i, y_i]`` emits ``y_i`` with
    probability ``p_agree=0.75`` when ``h_A(a_i) == h_B(b_i)`` (uniform from ``Y \\ {y}``
    otherwise), and a ``50/50`` tiebreak between ``h_A(a_i)`` and ``h_B(b_i)`` when they
    disagree. Final queries test agreed pairs ``(a_q, b_q)`` with ``h_A(a_q) == h_B(b_q)``.
    """
    if n_seqs == 0:
        empty = torch.empty((0, seq_len), dtype=torch.long)
        return (empty, []) if return_meta else empty
    if seq_len < 12:
        raise ValueError(f"seq_len must be >= 12 for multi_key_vote, got {seq_len}")
    if v_eff < 10:
        raise ValueError(f"Effective vocab ({v_eff}) too small for multi_key_vote (need >= 10)")

    max_attr_cap = max(2, min(int(max_attrs), (v_eff - 4) // 2))
    min_attr_cap = min(int(min_attrs), max_attr_cap)

    rows: list[list[int]] = []
    metas: list[dict[str, Any]] = []

    for _ in range(n_seqs):
        n_A = _rand_int(gen, min_attr_cap, max_attr_cap)
        n_B = _rand_int(gen, min_attr_cap, max_attr_cap)
        max_y_cap = max(2, min(int(max_outcomes), n_A, n_B, v_eff - n_A - n_B))
        min_y_cap = min(int(min_outcomes), max_y_cap)
        n_Y = _rand_int(gen, min_y_cap, max_y_cap)

        perm = torch.randperm(v_eff, generator=gen).tolist()
        attrs_A = perm[:n_A]
        attrs_B = perm[n_A : n_A + n_B]
        outcomes_Y = perm[n_A + n_B : n_A + n_B + n_Y]
        distractor_pool = perm[n_A + n_B + n_Y :] if len(perm) > (n_A + n_B + n_Y) else perm
        n_dist = len(distractor_pool)

        # Assign latent tags h_A: A -> Y and h_B: B -> Y (surjective & permutation-invariant)
        h_A_idx = list(range(n_Y)) + torch.randint(0, n_Y, (n_A - n_Y,), generator=gen, dtype=torch.long).tolist()
        h_A_perm = torch.randperm(n_A, generator=gen).tolist()
        h_A = [outcomes_Y[h_A_idx[i]] for i in h_A_perm]

        h_B_idx = list(range(n_Y)) + torch.randint(0, n_Y, (n_B - n_Y,), generator=gen, dtype=torch.long).tolist()
        h_B_perm = torch.randperm(n_B, generator=gen).tolist()
        h_B = [outcomes_Y[h_B_idx[i]] for i in h_B_perm]

        n_tuples = seq_len // 3
        n_queries = max(1, min(12, n_tuples // 7))
        n_obs = n_tuples - n_queries
        n_pad = seq_len - 3 * n_tuples

        seq: list[int] = []
        # Prepend 0..2 uniform distractor pad tokens so final queries end cleanly at seq_len
        for _p in range(n_pad):
            seq.append(distractor_pool[_rand_int(gen, 0, n_dist - 1)])

        seen_pairs: set[tuple[int, int]] = set()
        for _i in range(n_obs):
            ai = _rand_int(gen, 0, n_A - 1)
            bi = _rand_int(gen, 0, n_B - 1)
            seen_pairs.add((ai, bi))
            ya = h_A[ai]
            yb = h_B[bi]
            if ya == yb:
                if _rand_float(gen) < p_agree:
                    y_emit = ya
                else:
                    others = [y for y in outcomes_Y if y != ya]
                    y_emit = others[_rand_int(gen, 0, len(others) - 1)]
            else:
                y_emit = ya if _rand_float(gen) < 0.50 else yb
            seq.append(attrs_A[ai])
            seq.append(attrs_B[bi])
            seq.append(y_emit)

        # Collect all agreed pairs (h_A(a) == h_B(b)), preferring unseen pairs first
        unseen_agreed: list[tuple[int, int]] = []
        seen_agreed: list[tuple[int, int]] = []
        for ai in range(n_A):
            for bi in range(n_B):
                if h_A[ai] == h_B[bi]:
                    if (ai, bi) not in seen_pairs:
                        unseen_agreed.append((ai, bi))
                    else:
                        seen_agreed.append((ai, bi))

        if unseen_agreed:
            u_perm = torch.randperm(len(unseen_agreed), generator=gen).tolist()
            unseen_agreed = [unseen_agreed[i] for i in u_perm]
        if seen_agreed:
            s_perm = torch.randperm(len(seen_agreed), generator=gen).tolist()
            seen_agreed = [seen_agreed[i] for i in s_perm]

        agreed_candidates = unseen_agreed + seen_agreed
        assert len(agreed_candidates) > 0, "Surjective h_A/h_B must yield at least one agreed pair"

        query_records: list[dict[str, Any]] = []
        for qi in range(n_queries):
            ai, bi = agreed_candidates[qi % len(agreed_candidates)]
            y_star = h_A[ai]
            a_pos = len(seq)
            b_pos = a_pos + 1
            seq.append(attrs_A[ai])
            seq.append(attrs_B[bi])
            seq.append(y_star)
            query_records.append(
                {
                    "a_pos": a_pos,
                    "b_pos": b_pos,
                    "y_pos": a_pos + 2,
                    "a": attrs_A[ai],
                    "b": attrs_B[bi],
                    "target": y_star,
                }
            )

        assert len(seq) == seq_len, f"Expected length {seq_len}, got {len(seq)}"
        rows.append(seq)
        if return_meta:
            metas.append(
                {
                    "n_A": n_A,
                    "n_B": n_B,
                    "n_Y": n_Y,
                    "attrs_A": attrs_A,
                    "attrs_B": attrs_B,
                    "outcomes_Y": outcomes_Y,
                    "queries": query_records,
                }
            )

    tensor = torch.tensor(rows, dtype=torch.long)
    return (tensor, metas) if return_meta else tensor


def sample_multi_key_vote(
    batch_size: int,
    seq_len: int,
    vocab_size: int = 256,
    rng: int | torch.Generator = 0,
) -> Tensor:
    """60% multi-key-vote + 20% ``uniform_span_copy`` + 20% ``register_overwrite`` (tokens in ``0..254``)."""
    if batch_size < 1 or seq_len < 1:
        raise ValueError(f"batch_size ({batch_size}) and seq_len ({seq_len}) must be >= 1")
    v_eff = _effective_vocab(vocab_size)
    gen = _as_generator(rng)

    u = torch.rand((batch_size,), generator=gen, dtype=torch.float64)
    n_mkv = int((u < 0.60).sum().item())
    n_copy = int(((u >= 0.60) & (u < 0.80)).sum().item())
    n_reg = batch_size - n_mkv - n_copy

    parts: list[Tensor] = []
    if n_mkv > 0:
        parts.append(_sample_multi_key_vote_episodes(n_mkv, seq_len, v_eff, gen))
    if n_copy > 0:
        parts.append(sample_uniform_span_copy(n_copy, seq_len, vocab_size=vocab_size, rng=gen))
    if n_reg > 0:
        parts.append(_sample_register_overwrite_episodes(n_reg, seq_len, v_eff, gen))

    out = torch.cat(parts, dim=0)
    perm = torch.randperm(batch_size, generator=gen)
    return out[perm]


STREAM_GENERATORS_V3: dict[str, Callable[..., Tensor]] = {
    **STREAM_GENERATORS_V2,
    "noisy_majority": sample_noisy_majority,
    "multi_key_vote": sample_multi_key_vote,
}


# ---------------------------------------------------------------------------
# 3. Noisy-Aggregation & Diffuse Attention Entropy Probe
# ---------------------------------------------------------------------------

@torch.no_grad()
def probe_noisy_aggregation(
    model: TinyCompilerLM,
    device: torch.device | str = "cpu",
    *,
    seed: int = 11011,
    batch_size: int = 16,
    seq_len: int | None = None,
    mode: str = "causal",
) -> dict[str, Any]:
    """Evaluate held-out ``noisy_majority_acc``, ``multi_key_vote_acc``, and attention entropy
    over prior occurrences of ``k_q`` (distinguishing diffuse multi-example aggregation from sharp 1-NN).
    """
    dev = torch.device(device)
    cfg = model.cfg
    v_eff = _effective_vocab(cfg.vocab_size)
    mask_id = cfg.vocab_size - 1
    n_layers = cfg.n_layers
    n_heads = cfg.n_heads

    T = min(cfg.max_seq_len, 256) if seq_len is None else int(seq_len)
    if T < 16 or T > cfg.max_seq_len:
        raise ValueError(f"seq_len must be in [16, {cfg.max_seq_len}], got {T}")
    if mode not in ("causal", "mlm"):
        raise ValueError(f"Unknown mode {mode!r}; expected 'causal' or 'mlm'")

    was_training = model.training
    model.eval()

    try:
        # ------------------------------------------------------------------
        # Part 1: Held-out Noisy Majority Accuracy & Prior-Occurrence Entropy
        # ------------------------------------------------------------------
        nm_gen = torch.Generator(device="cpu").manual_seed(int(seed))
        nm_seqs, nm_metas = _sample_noisy_majority_episodes(
            batch_size, T, v_eff, nm_gen, return_meta=True
        )
        nm_in = nm_seqs.clone()
        if mode == "mlm":
            for b, meta in enumerate(nm_metas):
                for q in meta["queries"]:
                    nm_in[b, q["q_pos"] + 1] = mask_id

        nm_in_dev = nm_in.to(device=dev)
        h = model.embed_tokens(nm_in_dev)
        pos = torch.arange(T, device=dev).unsqueeze(0).expand(batch_size, -1)
        cos, sin = _build_rope_from_positions(pos, cfg.head_dim, cfg.rope_theta)
        attn_mask, is_causal = _resolve_attention_mode(mode, batch_size, T, None, dev)

        head_mass_sum = [[0.0 for _ in range(n_heads)] for _ in range(n_layers)]
        head_ent_sum = [[0.0 for _ in range(n_heads)] for _ in range(n_layers)]
        head_norm_ent_sum = [[0.0 for _ in range(n_heads)] for _ in range(n_layers)]
        total_ent_queries = 0
        total_prior_occ = 0

        for li, layer in enumerate(model.layers):
            h, attn = layer(
                h,
                cos,
                sin,
                attn_mask=attn_mask,
                is_causal=is_causal,
                return_attn_weights=True,
            )
            attn_cpu = attn.float().cpu()  # [B, H, T, T]
            for b, meta in enumerate(nm_metas):
                for q in meta["queries"]:
                    read_pos = q["q_pos"] + 1 if mode == "mlm" else q["q_pos"]
                    prior_pos = q["prior_val_positions"]
                    m = len(prior_pos)
                    if m < 1:
                        continue
                    if li == 0:
                        total_ent_queries += 1
                        total_prior_occ += m
                    idx_t = torch.tensor(prior_pos, dtype=torch.long)
                    w = attn_cpu[b, :, read_pos, idx_t]  # [H, m]
                    mass = w.sum(dim=-1)  # [H]
                    p_cond = w / mass.unsqueeze(-1).clamp_min(1e-12)
                    ent = -(p_cond * p_cond.clamp_min(1e-12).log()).sum(dim=-1)  # [H]
                    log_m = math.log(float(m)) if m > 1 else 1.0
                    norm_ent = ent / log_m if m > 1 else torch.zeros_like(ent)
                    for hi in range(n_heads):
                        head_mass_sum[li][hi] += float(mass[hi].item())
                        head_ent_sum[li][hi] += float(ent[hi].item())
                        head_norm_ent_sum[li][hi] += float(norm_ent[hi].item())

        nm_logits = model.lm_head(model.norm(h)).float().cpu()
        nm_correct = 0
        nm_total = 0
        nm_chance_sum = 0.0
        for b, meta in enumerate(nm_metas):
            inv_v = 1.0 / float(meta["n_vals"])
            for q in meta["queries"]:
                read_pos = q["q_pos"] + 1 if mode == "mlm" else q["q_pos"]
                pred = int(nm_logits[b, read_pos].argmax(dim=-1).item())
                if pred == int(q["target"]):
                    nm_correct += 1
                nm_total += 1
                nm_chance_sum += inv_v

        noisy_majority_acc = float(nm_correct / max(nm_total, 1))
        noisy_majority_chance = float(nm_chance_sum / max(nm_total, 1))

        denom_q = float(max(total_ent_queries, 1))
        head_mass = [[head_mass_sum[li][hi] / denom_q for hi in range(n_heads)] for li in range(n_layers)]
        head_ent = [[head_ent_sum[li][hi] / denom_q for hi in range(n_heads)] for li in range(n_layers)]
        head_norm_ent = [
            [head_norm_ent_sum[li][hi] / denom_q for hi in range(n_heads)] for li in range(n_layers)
        ]

        best_agg_layer, best_agg_head, best_agg_mass = 0, 0, -1.0
        all_ent_vals: list[float] = []
        for li in range(n_layers):
            for hi in range(n_heads):
                all_ent_vals.append(head_ent[li][hi])
                if head_mass[li][hi] > best_agg_mass:
                    best_agg_mass = float(head_mass[li][hi])
                    best_agg_layer = li
                    best_agg_head = hi

        mean_prior_occ_attn_entropy = float(head_ent[best_agg_layer][best_agg_head])
        mean_prior_occ_attn_norm_entropy = float(head_norm_ent[best_agg_layer][best_agg_head])
        all_heads_mean_entropy = float(sum(all_ent_vals) / max(len(all_ent_vals), 1))

        # ------------------------------------------------------------------
        # Part 2: Held-out Multi-Key Vote Accuracy
        # ------------------------------------------------------------------
        mkv_gen = torch.Generator(device="cpu").manual_seed(int(seed) + 7717)
        mkv_seqs, mkv_metas = _sample_multi_key_vote_episodes(
            batch_size, T, v_eff, mkv_gen, return_meta=True
        )
        mkv_in = mkv_seqs.clone()
        if mode == "mlm":
            for b, meta in enumerate(mkv_metas):
                for q in meta["queries"]:
                    mkv_in[b, q["y_pos"]] = mask_id

        mkv_logits = model(mkv_in.to(device=dev), mode=mode).float().cpu()
        mkv_correct = 0
        mkv_total = 0
        mkv_chance_sum = 0.0
        for b, meta in enumerate(mkv_metas):
            inv_y = 1.0 / float(meta["n_Y"])
            for q in meta["queries"]:
                read_pos = q["y_pos"] if mode == "mlm" else q["b_pos"]
                pred = int(mkv_logits[b, read_pos].argmax(dim=-1).item())
                if pred == int(q["target"]):
                    mkv_correct += 1
                mkv_total += 1
                mkv_chance_sum += inv_y

        multi_key_vote_acc = float(mkv_correct / max(mkv_total, 1))
        multi_key_vote_chance = float(mkv_chance_sum / max(mkv_total, 1))

    finally:
        if was_training:
            model.train()

    return {
        "noisy_majority_acc": noisy_majority_acc,
        "noisy_majority_chance": noisy_majority_chance,
        "multi_key_vote_acc": multi_key_vote_acc,
        "multi_key_vote_chance": multi_key_vote_chance,
        "mean_prior_occ_attn_entropy": mean_prior_occ_attn_entropy,
        "mean_prior_occ_attn_norm_entropy": mean_prior_occ_attn_norm_entropy,
        "mean_prior_occ_attn_mass": float(best_agg_mass),
        "all_heads_mean_prior_occ_attn_entropy": all_heads_mean_entropy,
        "best_agg_layer": int(best_agg_layer),
        "best_agg_head": int(best_agg_head),
        "mean_prior_occurrences": float(total_prior_occ / denom_q),
        "mode": mode,
    }


# ---------------------------------------------------------------------------
# 4. Per-Head Circuit Scores & Causal Head Knockout on Continuous Tasks
# ---------------------------------------------------------------------------

@torch.no_grad()
def probe_per_head_circuit_scores(
    model: TinyCompilerLM,
    device: torch.device | str = "cpu",
    *,
    seed: int = 9101,
    batch_size: int = 16,
    repeat_lens: Sequence[int] = (17, 31, 47),
    mode: str = "causal",
) -> dict[str, list[list[float]]]:
    """Return full ``[n_layers][n_heads]`` previous-token, coprime-induction, and combined scores."""
    dev = torch.device(device)
    cfg = model.cfg
    v_eff = _effective_vocab(cfg.vocab_size)
    n_layers = cfg.n_layers
    n_heads = cfg.n_heads

    if len(repeat_lens) == 0:
        raise ValueError("repeat_lens must be non-empty")
    for P in repeat_lens:
        if P < 3 or 2 * P > cfg.max_seq_len or P > v_eff:
            raise ValueError(
                f"Invalid repeat_len P={P} for max_seq_len={cfg.max_seq_len}, v_eff={v_eff}"
            )

    was_training = model.training
    model.eval()
    try:
        prev_scores = [[0.0 for _ in range(n_heads)] for _ in range(n_layers)]
        ind_by_P: dict[int, list[list[float]]] = {}

        for p_idx, P in enumerate(repeat_lens):
            P_int = int(P)
            T = 2 * P_int
            gen = torch.Generator(device="cpu").manual_seed(int(seed) + p_idx * 997)
            first_half = torch.empty((batch_size, P_int), dtype=torch.long)
            for b in range(batch_size):
                first_half[b] = torch.randperm(v_eff, generator=gen)[:P_int]
            input_ids = torch.cat([first_half, first_half], dim=1).to(device=dev)

            h = model.embed_tokens(input_ids)
            pos = torch.arange(T, device=dev).unsqueeze(0).expand(batch_size, -1)
            cos, sin = _build_rope_from_positions(pos, cfg.head_dim, cfg.rope_theta)
            attn_mask, is_causal = _resolve_attention_mode(mode, batch_size, T, None, dev)

            q_prev = torch.arange(1, T, device=dev)
            k_prev = q_prev - 1
            q_ind = torch.arange(P_int, T - 1, device=dev)
            k_ind = torch.arange(1, P_int, device=dev)

            p_ind: list[list[float]] = []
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
                    prev_scores[li][hi] += float(p_sc[hi]) / float(len(repeat_lens))
                p_ind.append([float(v) for v in i_sc])
            ind_by_P[P_int] = p_ind

        ind_scores = [
            [float(min(ind_by_P[int(P)][li][hi] for P in repeat_lens)) for hi in range(n_heads)]
            for li in range(n_layers)
        ]
        combined_scores = [
            [float(max(prev_scores[li][hi], ind_scores[li][hi])) for hi in range(n_heads)]
            for li in range(n_layers)
        ]
    finally:
        if was_training:
            model.train()

    return {
        "prev_token": prev_scores,
        "induction": ind_scores,
        "combined": combined_scores,
    }


def _forward_slice_with_head_knockout(
    backbone: FrozenCompilerSlice,
    x: Tensor,
    ablate_by_layer: dict[int, set[int]],
    position_ids: Tensor | None = None,
) -> Tensor:
    """Run ``FrozenCompilerSlice`` forward while zeroing specified heads pre-``o_proj`` (zero weight mutation)."""
    B, T, H = x.shape
    if H != backbone.hidden_size:
        raise ValueError(f"Expected hidden_size={backbone.hidden_size}, got {H}")

    h = x.to(dtype=backbone.compute_dtype)
    device = h.device
    if position_ids is None:
        position_ids = torch.arange(T, device=device).unsqueeze(0).expand(B, -1)
    else:
        position_ids = position_ids.to(device=device)

    cos, sin = _build_rope_from_positions(position_ids, backbone.head_dim, backbone.rope_theta)
    is_causal = not backbone.bidirectional

    for local_idx, layer in enumerate(backbone.layers):
        heads_to_zero = ablate_by_layer.get(local_idx)
        if not heads_to_zero:
            h = layer(h, cos, sin, attn_mask=None, is_causal=is_causal)
        else:
            h_norm = layer.norm1(h)
            q = layer.q_proj(h_norm).view(B, T, layer.n_heads, layer.head_dim).transpose(1, 2)
            k = layer.k_proj(h_norm).view(B, T, layer.n_heads, layer.head_dim).transpose(1, 2)
            v = layer.v_proj(h_norm).view(B, T, layer.n_heads, layer.head_dim).transpose(1, 2)
            q = _apply_rope(q, cos, sin)
            k = _apply_rope(k, cos, sin)
            attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=None, is_causal=is_causal)
            attn_out = attn_out.clone()
            for hi in heads_to_zero:
                attn_out[:, hi, :, :] = 0.0
            attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, layer.hidden_size)
            h = h + layer.o_proj(attn_out)

            if not getattr(layer, "zero_mlp", False):
                h2 = layer.norm2(h)
                h = h + layer.down_proj(F.silu(layer.gate_proj(h2)) * layer.up_proj(h2))

    return h.float()


@torch.no_grad()
def _eval_transfer_with_head_knockout(
    transfer_model: LinearTransferModel,
    eval_batches: Sequence[TaskBatch],
    ablate_heads: Sequence[tuple[int, int]],
) -> float:
    """Evaluate fp32 MSE/loss of ``LinearTransferModel`` with specified ``(layer, head)`` pairs zeroed pre-``o_proj``."""
    backbone = transfer_model.backbone
    if not isinstance(backbone, FrozenCompilerSlice):
        raise TypeError(
            f"Expected transfer_model.backbone to be FrozenCompilerSlice, got {type(backbone).__name__}"
        )

    ablate_by_layer: dict[int, set[int]] = {}
    for li, hi in ablate_heads:
        ablate_by_layer.setdefault(int(li), set()).add(int(hi))

    device = transfer_model.input_enc.weight.device
    losses: list[float] = []

    for batch in eval_batches:
        b_dev = TaskBatch(
            inputs=batch.inputs.to(device=device),
            targets=batch.targets.to(device=device),
            mask=batch.mask.to(device=device),
            length=batch.length,
        )
        x = b_dev.inputs.float()
        h = transfer_model.input_enc(x).float()
        if transfer_model.proj_in is not None:
            h = h @ transfer_model.proj_in.float()
        if transfer_model.stats_matcher is not None:
            h = transfer_model.stats_matcher(h)
        h = _forward_slice_with_head_knockout(backbone, h, ablate_by_layer)
        if transfer_model.proj_out is not None:
            h = h @ transfer_model.proj_out.float()
        if transfer_model.pre_readout_rmsnorm:
            h = _rms_norm_paramfree(h)
        preds = transfer_model.decoder(h).float()

        loss, metrics = _compute_loss_and_metric(preds, b_dev, transfer_model.loss_kind)
        metric_val = float(metrics["mse"]) if "mse" in metrics else float(loss.item())
        losses.append(metric_val)

    return float(sum(losses) / len(losses))


@torch.no_grad()
def run_causal_head_knockout_on_task(
    transfer_model: LinearTransferModel,
    eval_batches: Sequence[TaskBatch],
    *,
    head_scores: Sequence[Sequence[float]] | Tensor | None = None,
    source_lm: TinyCompilerLM | None = None,
    rank_by: str = "induction",
    top_ks: Sequence[int] = (1, 2, 4),
    n_random_draws: int = 5,
    seed: int = 1142,
    probe_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Causal head knockout on a frozen ``TinyCompilerLM`` slice + trained ``LinearTransferModel``.

    Ranks attention heads by their induction / prev-token probe scores, ablates top-``k``
    heads (zeroing their pre-``o_proj`` output without mutating any weights) vs
    ``n_random_draws`` layer-matched random head draws, and returns baseline MSE,
    ablated MSE, random-ablation mean/std, and exact z-score for each ``k in top_ks``.
    """
    if len(eval_batches) == 0:
        raise ValueError("eval_batches must be non-empty")
    if n_random_draws < 1:
        raise ValueError(f"n_random_draws must be >= 1, got {n_random_draws}")
    if rank_by not in ("induction", "prev_token", "combined"):
        raise ValueError(f"Unknown rank_by={rank_by!r}; expected 'induction', 'prev_token', or 'combined'")

    backbone = transfer_model.backbone
    if not isinstance(backbone, FrozenCompilerSlice):
        raise TypeError(
            f"Expected transfer_model.backbone to be FrozenCompilerSlice, got {type(backbone).__name__}"
        )

    n_layers = backbone.n_layers
    n_heads = int(backbone.layers[0].n_heads)
    total_heads = n_layers * n_heads

    if head_scores is not None:
        if isinstance(head_scores, Tensor):
            scores_2d = [[float(v) for v in row] for row in head_scores.detach().cpu().tolist()]
        else:
            scores_2d = [[float(v) for v in row] for row in head_scores]
        if len(scores_2d) != n_layers or any(len(row) != n_heads for row in scores_2d):
            raise ValueError(
                f"head_scores must have shape [{n_layers}, {n_heads}], got "
                f"[{len(scores_2d)}, {len(scores_2d[0]) if scores_2d else 0}]"
            )
    else:
        if source_lm is None:
            raise ValueError("Must pass either head_scores or source_lm to rank attention heads")
        p_kw = dict(probe_kwargs) if probe_kwargs else {}
        lm_device = next(source_lm.parameters()).device
        all_scores = probe_per_head_circuit_scores(source_lm, device=lm_device, **p_kw)
        full_scores = all_scores[rank_by]
        scores_2d = [list(full_scores[orig_li]) for orig_li in backbone.layer_indices]

    ranked: list[tuple[int, int, float]] = [
        (li, hi, float(scores_2d[li][hi]))
        for li in range(n_layers)
        for hi in range(n_heads)
    ]
    ranked.sort(key=lambda item: (-item[2], item[0], item[1]))

    was_training = transfer_model.training
    transfer_model.eval()

    try:
        baseline_mse = _eval_transfer_with_head_knockout(transfer_model, eval_batches, [])
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        results_by_k: dict[int, dict[str, Any]] = {}

        for k_raw in top_ks:
            k = int(k_raw)
            if k < 1 or k > total_heads:
                raise ValueError(f"top_k={k} out of valid range [1, {total_heads}]")

            top_k_heads = [(li, hi) for li, hi, _sc in ranked[:k]]
            top_k_set = set(top_k_heads)
            ablated_mse = _eval_transfer_with_head_knockout(transfer_model, eval_batches, top_k_heads)

            # Layer-matched counts for random control draws
            layer_counts: dict[int, int] = {}
            for li, _hi in top_k_heads:
                layer_counts[li] = layer_counts.get(li, 0) + 1

            rand_mses: list[float] = []
            for _draw in range(n_random_draws):
                rand_heads: list[tuple[int, int]] = []
                for li, count in sorted(layer_counts.items()):
                    non_top = [hi for hi in range(n_heads) if (li, hi) not in top_k_set]
                    pool = non_top if len(non_top) >= count else list(range(n_heads))
                    perm = torch.randperm(len(pool), generator=gen)[:count].tolist()
                    for idx in perm:
                        rand_heads.append((li, pool[idx]))
                r_mse = _eval_transfer_with_head_knockout(transfer_model, eval_batches, rand_heads)
                rand_mses.append(float(r_mse))

            rand_mean = float(sum(rand_mses) / len(rand_mses))
            if len(rand_mses) > 1:
                var = sum((v - rand_mean) ** 2 for v in rand_mses) / float(len(rand_mses) - 1)
                rand_std = float(math.sqrt(max(var, 0.0)))
            else:
                rand_std = 0.0

            diff = ablated_mse - rand_mean
            if rand_std > 1e-12:
                z_score = float(diff / rand_std)
            elif abs(diff) <= 1e-12:
                z_score = 0.0
            else:
                z_score = float(math.copysign(float("inf"), diff))

            results_by_k[k] = {
                "k": k,
                "ablated_heads": [[li, hi] for li, hi in top_k_heads],
                "ablated_mse": float(ablated_mse),
                "delta_mse": float(ablated_mse - baseline_mse),
                "random_mses": rand_mses,
                "random_mean": rand_mean,
                "random_std": rand_std,
                "random_delta_mean": float(rand_mean - baseline_mse),
                "z_score": z_score,
            }
    finally:
        if was_training:
            transfer_model.train()

    return {
        "baseline_mse": float(baseline_mse),
        "loss_kind": transfer_model.loss_kind,
        "rank_by": rank_by,
        "n_layers": n_layers,
        "n_heads": n_heads,
        "n_random_draws": int(n_random_draws),
        "head_scores": scores_2d,
        "ranked_heads": [
            {"layer": li, "head": hi, "score": float(sc)} for li, hi, sc in ranked
        ],
        "results_by_k": results_by_k,
    }


# ---------------------------------------------------------------------------
# 5. Interrupt-Safe Pretraining Loop for STREAM_GENERATORS_V3
# ---------------------------------------------------------------------------

def train_compiler_v3(
    cfg: CompilerConfig,
    stream_name: str,
    objective: str = "causal",
    *,
    total_tokens: int,
    batch_size: int = 32,
    lr: float | None = None,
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
    agg_probe_kwargs: dict[str, Any] | None = None,
    stream_kwargs: dict[str, Any] | None = None,
) -> tuple[TinyCompilerLM, dict[str, Any]]:
    """Interrupt-safe pretraining loop supporting all ``STREAM_GENERATORS_V3`` streams.

    Defaults peak LR via ``default_lr_for_config(cfg)`` when ``lr is None``, and logs
    both Stage-2/Stage-3 circuit probes and ``probe_noisy_aggregation`` metrics to the
    live JSONL phase-transition curve.
    """
    if stream_name not in STREAM_GENERATORS_V3:
        raise ValueError(
            f"Unknown stream_name {stream_name!r}; expected one of {sorted(STREAM_GENERATORS_V3)}"
        )
    if objective not in ("causal", "mlm"):
        raise ValueError(f"Unknown objective {objective!r}; expected 'causal' or 'mlm'")
    if total_tokens < 1 or batch_size < 1:
        raise ValueError(f"total_tokens ({total_tokens}) and batch_size ({batch_size}) must be >= 1")
    if ckpt_every < 1:
        raise ValueError(f"ckpt_every must be >= 1, got {ckpt_every}")

    peak_lr = default_lr_for_config(cfg) if lr is None else float(lr)
    T = cfg.max_seq_len if seq_len is None else int(seq_len)
    if T < 4 or T > cfg.max_seq_len:
        raise ValueError(f"seq_len must be in [4, {cfg.max_seq_len}], got {T}")

    dev = torch.device(device)
    gen_fn = STREAM_GENERATORS_V3[stream_name]
    s_kwargs = dict(stream_kwargs) if stream_kwargs else {}
    p_kwargs = dict(probe_kwargs) if probe_kwargs else {}
    a_kwargs = dict(agg_probe_kwargs) if agg_probe_kwargs else {}

    tokens_per_step = batch_size * T
    n_steps = max(1, math.ceil(total_tokens / tokens_per_step))
    warmup_steps = max(1, int(round(n_steps * warmup_frac))) if n_steps > 4 else 0

    model = TinyCompilerLM(cfg, init_seed=seed).to(device=dev)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=peak_lr,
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
            return peak_lr * float(step_idx + 1) / float(warmup_steps)
        if n_steps <= warmup_steps + 1:
            return peak_lr
        progress = float(step_idx - warmup_steps) / float(max(1, n_steps - warmup_steps - 1))
        min_lr = 0.1 * peak_lr
        return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * progress))

    use_amp = dtype in (torch.bfloat16, torch.float16) and dev.type in ("cuda", "cpu")
    if use_amp and dev.type == "cpu" and dtype == torch.float16:
        use_amp = False

    name_tag = run_name or f"{stream_name}_{objective}_d{cfg.hidden_size}_s{seed}"
    ckpt_root = Path(ckpt_dir) if ckpt_dir is not None else None
    ckpt_path = (ckpt_root / f"ckpt_{name_tag}.pt") if ckpt_root is not None else None
    curve_path = (ckpt_root / f"curve_{name_tag}.jsonl") if ckpt_root is not None else None
    if ckpt_root is not None:
        ckpt_root.mkdir(parents=True, exist_ok=True)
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
        history.append(
            {
                "step": step_done,
                "tokens_seen": step_done * tokens_per_step,
                "loss": loss_val,
                "acc": float(acc),
                "lr": float(cur_lr),
            }
        )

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
            agg_probe = probe_noisy_aggregation(
                model,
                device=dev,
                seed=int(seed) + 11011,
                mode=probe_mode,
                **a_kwargs,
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
                "noisy_majority_acc": agg_probe["noisy_majority_acc"],
                "multi_key_vote_acc": agg_probe["multi_key_vote_acc"],
                "mean_prior_occ_attn_entropy": agg_probe["mean_prior_occ_attn_entropy"],
                "mean_prior_occ_attn_norm_entropy": agg_probe["mean_prior_occ_attn_norm_entropy"],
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
                f"[exp11:{stream_name}:{objective}:d{cfg.hidden_size}] step {step_done}/{n_steps} "
                f"loss={loss_val:.4f} acc={acc:.4f} lr={cur_lr:.2e}",
                flush=True,
            )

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
        "lr": peak_lr,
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
