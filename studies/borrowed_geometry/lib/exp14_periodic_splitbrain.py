"""Experiment 14: The Periodic Table of Platonic Operators, MoE Purification,
Seeded Epitaxy & Split-Brain CPU/ROM Architecture.

14A — MoE Purification, Frozen Random-Router Control, Seeded Epitaxy, & Crystal Symbiosis:
  - ``PureRoutedMoEFFN``, ``MoECompilerBlock``, ``TinyMoECompilerLM``:
    Pure-routed MoE compiler (0 shared experts, default ``n_experts=16, top_k=2``)
    with optional ``freeze_router=True`` (testing arXiv:2605.09403: does architectural
    sparsity alone with a frozen random router lower the crystallization threshold and
    purify the attention spine?).
  - ``strip_compiler_ffns_inplace``: strips dense or MoE FFNs from any
    ``FrozenCompilerSlice`` to produce a pure-attention crystal.
  - ``unified_4primitive_stream``: pure discrete-integer stream in ``[0, V-2]``
    mixing 25% associative recall, 25% noisy majority, 25% 2-hop pointer chain,
    and 25% in-context bilinear/XOR-pair modulo ``V`` (zero language).
  - ``implant_stage2_heads`` + ``ImplantedHeadGuard``: **Seeded Epitaxy** —
    implants exact ``W_Q, W_K, W_V, W_O`` slices of Stage-2 induction heads
    (orthogonally zero-padded when ``target.d_model > source.d_model``, e.g.
    ``512 -> 1024``) with optional gradient masking + post-step weight-decay guard.
  - ``SymbiosisTransferModel`` & ``evaluate_crystal_symbiosis``: linearly couples
    two frozen specialist crystals (``H_A (+) H_B``) vs standalone parents and
    ``RowShuffle`` null.

14B — CPU / ROM Architecture (2x2 Language Dissociation + Split-Brain Domain MLP Graft):
  - ``CURATED_ROM_TRIVIA_50`` & ``evaluate_language_cpu_rom_2x2``: evaluates a full
    causal LM (``intact`` vs temporary ``_ZeroMLP`` ``attn_only``) on:
      1. ROM: 50-item parametric factual trivia cloze (top-1 acc & NLL) + WikiText-2 PPL.
      2. CPU: pure in-context symbolic reasoning over unseen nonce tokens:
         (a) in-context associative copy, (b) substitution cipher decoding,
         (c) 2-hop syllogism / pointer chain.
  - ``DomainSwiGLUMLP`` & ``SplitBrainDomainGraftModel``: attaches tiny trainable
    per-layer zero-init Domain SwiGLU MLPs onto a strictly frozen ``Attn-Only``
    backbone (0 attention gradients, exact identity at step 0).
"""
from __future__ import annotations

import contextlib
import copy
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

from .backbones import (
    FrozenHFSlice,
    RMSNorm,
    ScalarRMSMatcher,
    _ZeroMLP,
    _apply_rope,
    _build_rope_from_positions,
    _get_decoder_layers,
    _get_layer_mlp_attr,
    _layer_mlp_expects_tuple,
)
from .exp9_compiler import (
    CompilerConfig,
    FrozenCompilerSlice,
    TinyCompilerBlock,
    TinyCompilerLM,
    _compute_objective_loss,
    _effective_vocab,
    _resolve_attention_mode,
)
from .exp10_compiler import (
    _as_generator,
    _atomic_torch_save,
    _cast_state_dict,
    _rand_float,
    _rand_int,
    _sample_assoc_recall_episodes,
    probe_stage2_stage3_circuits,
)
from .exp11_compiler import (
    _sample_noisy_majority_episodes,
    default_lr_for_config,
    probe_noisy_aggregation,
    probe_per_head_circuit_scores,
)
from .tasks import TaskBatch
from .transfer import (
    LinearTransferModel,
    TrainConfig,
    _compute_loss_and_metric,
    _rms_norm_paramfree,
    evaluate_lengths,
    train_transfer,
)

__all__ = [
    "CURATED_ROM_TRIVIA_50",
    "DomainSwiGLUMLP",
    "ImplantedHeadGuard",
    "MoECompilerBlock",
    "PureRoutedMoEFFN",
    "SplitBrainDomainGraftModel",
    "SymbiosisTransferModel",
    "TinyMoECompilerLM",
    "evaluate_crystal_symbiosis",
    "evaluate_language_cpu_rom_2x2",
    "implant_stage2_heads",
    "strip_compiler_ffns_inplace",
    "train_compiler_exp14",
    "unified_4primitive_stream",
]


# ---------------------------------------------------------------------------
# 14A-1: Pure-Routed MoE Compiler (Learned vs Frozen Random Router)
# ---------------------------------------------------------------------------

class _SwiGLUExpert(nn.Module):
    """Single SwiGLU expert inside ``PureRoutedMoEFFN``."""

    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class PureRoutedMoEFFN(nn.Module):
    """Pure-routed sparse MoE FFN with 0 shared experts and optional frozen random router."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        n_experts: int = 16,
        top_k: int = 2,
        freeze_router: bool = False,
    ):
        super().__init__()
        if n_experts < 1:
            raise ValueError(f"n_experts must be >= 1, got {n_experts}")
        if not (1 <= top_k <= n_experts):
            raise ValueError(f"top_k ({top_k}) must be in [1, n_experts={n_experts}]")
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.n_experts = int(n_experts)
        self.top_k = int(top_k)
        self.freeze_router = bool(freeze_router)

        self.router = nn.Linear(self.hidden_size, self.n_experts, bias=False)
        if self.freeze_router:
            self.router.weight.requires_grad_(False)

        self.experts = nn.ModuleList(
            [_SwiGLUExpert(self.hidden_size, self.intermediate_size) for _ in range(self.n_experts)]
        )
        self.last_aux_loss: Tensor | None = None

    def forward(self, x: Tensor) -> Tensor:
        orig_shape = x.shape
        x_flat = x.reshape(-1, self.hidden_size)  # [N, H]
        n_tokens = x_flat.shape[0]

        router_logits = F.linear(x_flat.float(), self.router.weight.float())  # [N, E] in fp32
        router_probs = torch.softmax(router_logits, dim=-1)  # [N, E]
        topk_vals, topk_idx = torch.topk(router_probs, k=self.top_k, dim=-1)  # [N, K]
        topk_weights = topk_vals / topk_vals.sum(dim=-1, keepdim=True).clamp_min(1e-9)

        # Switch-style load balancing auxiliary loss (differentiable only when router is trainable)
        if self.training and not self.freeze_router:
            one_hot = F.one_hot(topk_idx, num_classes=self.n_experts).float().sum(dim=1)  # [N, E]
            f_i = one_hot.mean(dim=0) / float(self.top_k)
            p_i = router_probs.mean(dim=0)
            self.last_aux_loss = float(self.n_experts) * torch.sum(f_i * p_i)
        else:
            self.last_aux_loss = None

        # Single argsort + bincount per layer (1 sync instead of n_experts x torch.where)
        flat_experts = topk_idx.reshape(-1)  # [N * K]
        flat_weights = topk_weights.reshape(-1)  # [N * K]
        flat_tok_idx = torch.arange(n_tokens, device=x.device).repeat_interleave(self.top_k)

        order = torch.argsort(flat_experts, stable=True)
        sorted_tok_idx = flat_tok_idx.index_select(0, order)
        sorted_weights = flat_weights.index_select(0, order)
        counts = torch.bincount(flat_experts, minlength=self.n_experts).tolist()

        out_flat = torch.zeros_like(x_flat, dtype=torch.float32)
        offset = 0
        for e_idx, cnt in enumerate(counts):
            if cnt == 0:
                continue
            e_tok = sorted_tok_idx[offset : offset + cnt]
            e_w = sorted_weights[offset : offset + cnt].unsqueeze(-1)  # [M, 1]
            inp_e = x_flat.index_select(0, e_tok)
            out_e = self.experts[e_idx](inp_e).float()
            out_flat.index_add_(0, e_tok, out_e * e_w)
            offset += cnt

        return out_flat.to(dtype=x.dtype).reshape(orig_shape)


class MoECompilerBlock(nn.Module):
    """Pre-RMSNorm + RoPE Multi-Head Attention + Pure-Routed MoE FFN block."""

    def __init__(
        self,
        cfg: CompilerConfig,
        *,
        n_experts: int = 16,
        top_k: int = 2,
        moe_intermediate_size: int | None = None,
        freeze_router: bool = False,
    ):
        super().__init__()
        self.hidden_size = cfg.hidden_size
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.head_dim

        self.norm1 = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.q_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
        self.o_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)

        self.norm2 = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        exp_ffn = (
            int(moe_intermediate_size)
            if moe_intermediate_size is not None
            else max(16, int(cfg.ffn_size) // int(top_k))
        )
        self.mlp: nn.Module = PureRoutedMoEFFN(
            hidden_size=cfg.hidden_size,
            intermediate_size=exp_ffn,
            n_experts=n_experts,
            top_k=top_k,
            freeze_router=freeze_router,
        )

    def forward(
        self,
        x: Tensor,
        cos: Tensor,
        sin: Tensor,
        attn_mask: Tensor | None = None,
        is_causal: bool = True,
        return_attn_weights: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        B, T, H = x.shape
        h = self.norm1(x)
        q = self.q_proj(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        attn_weights: Tensor | None = None
        if return_attn_weights:
            scale = 1.0 / math.sqrt(float(self.head_dim))
            scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale
            if attn_mask is not None:
                if attn_mask.dtype == torch.bool:
                    scores = scores.masked_fill(~attn_mask, float("-inf"))
                else:
                    scores = scores + attn_mask.float()
            elif is_causal:
                causal_block = torch.triu(
                    torch.ones((T, T), device=x.device, dtype=torch.bool), diagonal=1
                )
                scores = scores.masked_fill(causal_block.view(1, 1, T, T), float("-inf"))
            attn_weights = torch.softmax(scores, dim=-1)
            attn_out = torch.matmul(attn_weights, v.float()).to(dtype=x.dtype)
        else:
            sdpa_causal = bool(is_causal and attn_mask is None)
            attn_out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, is_causal=sdpa_causal
            )

        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, H)
        x = x + self.o_proj(attn_out)

        h2 = self.norm2(x)
        mlp_out = self.mlp(h2)
        if isinstance(mlp_out, tuple):
            mlp_out = mlp_out[0]
        x = x + mlp_out

        if return_attn_weights:
            assert attn_weights is not None
            return x, attn_weights
        return x


class TinyMoECompilerLM(nn.Module):
    """Synthetic RoPE + Pure-Routed MoE transformer identical to ``TinyCompilerLM``
    except its FFN is a pure-routed MoE (0 shared experts) with optional frozen random router.
    """

    def __init__(
        self,
        d_model: int = 512,
        n_layers: int = 8,
        n_heads: int = 8,
        vocab_size: int = 256,
        n_experts: int = 16,
        top_k: int = 2,
        freeze_router: bool = False,
        *,
        ffn_size: int | None = None,
        moe_intermediate_size: int | None = None,
        max_seq_len: int = 256,
        rope_theta: float = 10000.0,
        rms_norm_eps: float = 1e-6,
        init_std: float = 0.02,
        tie_word_embeddings: bool = True,
        init_seed: int = 42,
    ):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        head_dim = d_model // n_heads
        resolved_ffn = int(ffn_size) if ffn_size is not None else max(64, int(round(d_model * 2.6875)))
        self.cfg = CompilerConfig(
            n_layers=int(n_layers),
            hidden_size=int(d_model),
            n_heads=int(n_heads),
            head_dim=int(head_dim),
            ffn_size=resolved_ffn,
            vocab_size=int(vocab_size),
            max_seq_len=int(max_seq_len),
            rope_theta=float(rope_theta),
            rms_norm_eps=float(rms_norm_eps),
            init_std=float(init_std),
            tie_word_embeddings=bool(tie_word_embeddings),
        )
        self.n_experts = int(n_experts)
        self.top_k = int(top_k)
        self.freeze_router = bool(freeze_router)
        self.moe_intermediate_size = (
            int(moe_intermediate_size)
            if moe_intermediate_size is not None
            else max(16, resolved_ffn // self.top_k)
        )

        self.embed_tokens = nn.Embedding(self.cfg.vocab_size, self.cfg.hidden_size)
        self.layers = nn.ModuleList(
            [
                MoECompilerBlock(
                    self.cfg,
                    n_experts=self.n_experts,
                    top_k=self.top_k,
                    moe_intermediate_size=self.moe_intermediate_size,
                    freeze_router=self.freeze_router,
                )
                for _ in range(self.cfg.n_layers)
            ]
        )
        self.norm = RMSNorm(self.cfg.hidden_size, eps=self.cfg.rms_norm_eps)
        self.lm_head = nn.Linear(self.cfg.hidden_size, self.cfg.vocab_size, bias=False)

        self._init_weights(init_seed=init_seed)
        if self.cfg.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

        if self.freeze_router:
            for blk in self.layers:
                if isinstance(blk.mlp, PureRoutedMoEFFN):
                    blk.mlp.router.weight.requires_grad_(False)

    def _init_weights(self, init_seed: int) -> None:
        gen = torch.Generator(device="cpu").manual_seed(int(init_seed))
        resid_scale = (2 * self.cfg.n_layers) ** -0.5
        with torch.no_grad():
            emb_w = torch.empty_like(self.embed_tokens.weight, device="cpu").normal_(
                0.0, self.cfg.init_std, generator=gen
            )
            self.embed_tokens.weight.copy_(emb_w)

            for blk in self.layers:
                for name, mod in blk.named_modules():
                    if isinstance(mod, nn.Linear):
                        w = torch.empty_like(mod.weight, device="cpu").normal_(
                            0.0, self.cfg.init_std, generator=gen
                        )
                        if name == "o_proj" or name.endswith(".down_proj"):
                            w.mul_(resid_scale)
                        mod.weight.copy_(w)
                    elif isinstance(mod, RMSNorm):
                        mod.weight.fill_(1.0)

            self.norm.weight.fill_(1.0)
            if not self.cfg.tie_word_embeddings:
                head_w = torch.empty_like(self.lm_head.weight, device="cpu").normal_(
                    0.0, self.cfg.init_std, generator=gen
                )
                self.lm_head.weight.copy_(head_w)

    def non_embedding_param_count(self) -> int:
        return sum(p.numel() for p in self.layers.parameters()) + sum(
            p.numel() for p in self.norm.parameters()
        )

    def collect_aux_loss(self) -> Tensor | None:
        losses = [
            blk.mlp.last_aux_loss
            for blk in self.layers
            if isinstance(blk.mlp, PureRoutedMoEFFN) and blk.mlp.last_aux_loss is not None
        ]
        if not losses:
            return None
        return torch.stack(losses).mean()

    def forward(
        self,
        input_ids: Tensor,
        mode: str = "causal",
        prefix_len: int | Tensor | None = None,
        position_ids: Tensor | None = None,
        return_hidden: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        if input_ids.ndim != 2:
            raise ValueError(f"Expected 2D input_ids [B, T], got {tuple(input_ids.shape)}")
        B, T = input_ids.shape
        device = input_ids.device

        h = self.embed_tokens(input_ids)
        if position_ids is None:
            position_ids = torch.arange(T, device=device).unsqueeze(0).expand(B, -1)
        else:
            position_ids = position_ids.to(device=device)

        cos, sin = _build_rope_from_positions(position_ids, self.cfg.head_dim, self.cfg.rope_theta)
        attn_mask, is_causal = _resolve_attention_mode(mode, B, T, prefix_len, device)

        for layer in self.layers:
            h = layer(h, cos, sin, attn_mask=attn_mask, is_causal=is_causal)

        h_norm = self.norm(h)
        logits = self.lm_head(h_norm)
        if return_hidden:
            return logits, h_norm
        return logits


class _ZeroScalarProj(nn.Module):
    """Parameter-free zero projection for stripping dense ``TinyCompilerBlock`` FFNs."""

    def __init__(self, out_dim: int | None = None):
        super().__init__()
        self.out_dim = out_dim

    def forward(self, x: Tensor) -> Tensor:
        if self.out_dim is None:
            return torch.zeros_like(x)
        return x.new_zeros((*x.shape[:-1], self.out_dim))


def strip_compiler_ffns_inplace(slice_mod: FrozenCompilerSlice) -> dict[str, Any]:
    """Strip dense or MoE FFNs from every layer of ``FrozenCompilerSlice`` in place.

    Supports both ``MoECompilerBlock`` (replaces ``layer.mlp`` with ``_ZeroMLP``)
    and ``TinyCompilerBlock`` (replaces ``gate_proj/up_proj/down_proj`` with
    parameter-free zero projections). Returns exact parameter compression stats.
    """
    total_before = sum(p.numel() for p in slice_mod.parameters())
    removed_sum = 0
    for layer in slice_mod.layers:
        if isinstance(layer, MoECompilerBlock):
            if not isinstance(layer.mlp, _ZeroMLP):
                removed_sum += sum(p.numel() for p in layer.mlp.parameters())
                layer.mlp = _ZeroMLP(return_tuple=False)
        elif isinstance(layer, TinyCompilerBlock):
            for attr, out_d in (("gate_proj", 1), ("up_proj", 1), ("down_proj", layer.hidden_size)):
                sub = getattr(layer, attr)
                if not isinstance(sub, _ZeroScalarProj):
                    removed_sum += sum(p.numel() for p in sub.parameters())
                    setattr(layer, attr, _ZeroScalarProj(out_dim=out_d))
        else:
            raise TypeError(f"Unsupported layer type in strip_compiler_ffns_inplace: {type(layer).__name__}")

    remaining = sum(p.numel() for p in slice_mod.parameters())
    removed = total_before - remaining
    if removed != removed_sum:
        raise RuntimeError(f"Parameter accounting mismatch: delta={removed} vs sum={removed_sum}")
    return {
        "removed_params": int(removed),
        "remaining_params": int(remaining),
        "total_params_before": int(total_before),
        "compression_ratio": float(total_before / max(remaining, 1)),
        "num_layers_stripped": int(len(slice_mod.layers)),
    }


# ---------------------------------------------------------------------------
# 14A-2: Unified 4-Primitive Pure-Integer Stream (0..V-2, Zero Language)
# ---------------------------------------------------------------------------

def _sample_2hop_pointer_episodes(
    n_seqs: int,
    seq_len: int,
    v_eff: int,
    gen: torch.Generator,
    min_chains: int = 6,
    max_chains: int = 12,
) -> Tensor:
    """Pure discrete-integer 2-hop pointer chains in ``[0, v_eff)``.

    Each episode samples fresh disjoint triples ``(a_i, b_i, c_i)``, emits
    scrambled edge pairs ``[a_i, b_i]`` and ``[b_i, c_i]`` interspersed with
    uniform distractors, then appends 2-hop queries ``[a_i, c_i]`` at the end.
    """
    if n_seqs == 0:
        return torch.empty((0, seq_len), dtype=torch.long)
    if seq_len < 12:
        raise ValueError(f"seq_len must be >= 12 for 2-hop pointer chain, got {seq_len}")
    if v_eff < 9:
        raise ValueError(f"Effective vocab ({v_eff}) too small for 2-hop pointer chain (need >= 9)")

    max_c = max(2, min(int(max_chains), v_eff // 4, max(2, seq_len // 10)))
    min_c = min(int(min_chains), max_c)

    rows: list[list[int]] = []
    for _ in range(n_seqs):
        n_chains = _rand_int(gen, min_c, max_c)
        perm = torch.randperm(v_eff, generator=gen).tolist()
        triples = [(perm[3 * i], perm[3 * i + 1], perm[3 * i + 2]) for i in range(n_chains)]
        dist_pool = perm[3 * n_chains :] if len(perm) > 3 * n_chains else perm
        n_dist = len(dist_pool)

        edges: list[tuple[int, int]] = []
        for a, b, c in triples:
            edges.append((a, b))
            edges.append((b, c))
        e_order = torch.randperm(len(edges), generator=gen).tolist()
        edges = [edges[i] for i in e_order]

        # Reserve query pairs [a_i, c_i] at the end
        max_q = max(1, min(n_chains, (seq_len - 2 * len(edges)) // 2))
        if 2 * len(edges) + 2 > seq_len:
            edges = edges[: max(1, (seq_len - 2) // 2)]
            max_q = 1
        n_queries = max_q
        n_fill = seq_len - 2 * len(edges) - 2 * n_queries

        n_slots = len(edges) + 1
        slot_counts = [0] * n_slots
        if n_fill > 0:
            chosen = torch.randint(0, n_slots, (n_fill,), generator=gen, dtype=torch.long).tolist()
            for s_idx in chosen:
                slot_counts[s_idx] += 1

        seq: list[int] = []
        for idx, (u, v) in enumerate(edges):
            for _d in range(slot_counts[idx]):
                seq.append(dist_pool[_rand_int(gen, 0, n_dist - 1)])
            seq.append(u)
            seq.append(v)
        for _d in range(slot_counts[len(edges)]):
            seq.append(dist_pool[_rand_int(gen, 0, n_dist - 1)])

        q_order = torch.randperm(n_chains, generator=gen)[:n_queries].tolist()
        for qi in q_order:
            a, _b, c = triples[qi]
            seq.append(a)
            seq.append(c)

        assert len(seq) == seq_len, f"Expected length {seq_len}, got {len(seq)}"
        rows.append(seq)

    return torch.tensor(rows, dtype=torch.long)


def _sample_bilinear_xor_episodes(
    n_seqs: int,
    seq_len: int,
    v_eff: int,
    gen: torch.Generator,
) -> Tensor:
    """Pure discrete-integer bilinear / XOR-pair modulo ``v_eff`` episodes in ``[0, v_eff)``.

    Half of the episodes sample a per-episode secret offset ``c_ep`` and emit
    triples ``[a, b, ((a ^ b) + c_ep) % v_eff]``; the other half sample secret
    coefficients ``(alpha, c_ep)`` and emit modular bilinear triples
    ``[a, b, (alpha * a * b + c_ep) % v_eff]``. All tokens stay strictly in ``[0, v_eff)``.
    """
    if n_seqs == 0:
        return torch.empty((0, seq_len), dtype=torch.long)
    if seq_len < 6:
        raise ValueError(f"seq_len must be >= 6 for bilinear/XOR-pair, got {seq_len}")
    if v_eff < 4:
        raise ValueError(f"Effective vocab ({v_eff}) too small for bilinear/XOR-pair")

    # Highest power-of-2 <= v_eff for clean closed XOR sub-domain
    xor_cap = 1
    while (xor_cap * 2) <= v_eff:
        xor_cap *= 2

    rows: list[list[int]] = []
    n_triples = seq_len // 3
    n_pad = seq_len - 3 * n_triples

    for i in range(n_seqs):
        use_xor = (i % 2 == 0)
        c_ep = _rand_int(gen, 0, v_eff - 1)
        alpha = _rand_int(gen, 1, max(1, v_eff - 1))

        seq: list[int] = []
        for _p in range(n_pad):
            seq.append(_rand_int(gen, 0, v_eff - 1))

        for _t in range(n_triples):
            if use_xor:
                a = _rand_int(gen, 0, xor_cap - 1)
                b = _rand_int(gen, 0, xor_cap - 1)
                y = ((a ^ b) + c_ep) % v_eff
            else:
                a = _rand_int(gen, 0, v_eff - 1)
                b = _rand_int(gen, 0, v_eff - 1)
                y = (alpha * a * b + c_ep) % v_eff
            seq.append(a)
            seq.append(b)
            seq.append(y)

        assert len(seq) == seq_len, f"Expected length {seq_len}, got {len(seq)}"
        rows.append(seq)

    return torch.tensor(rows, dtype=torch.long)


def unified_4primitive_stream(
    batch_size: int,
    seq_len: int,
    seed: int | torch.Generator,
    vocab_size: int = 256,
) -> Tensor:
    """Pure discrete-integer stream mixing 4 primitives cleanly per batch (zero language):

      - 25% associative recall
      - 25% noisy majority
      - 25% 2-hop pointer chain
      - 25% bilinear / XOR-pair modulo ``V``

    All tokens lie strictly in ``[0, vocab_size - 2]`` (``0..254`` for ``vocab_size=256``).
    """
    if batch_size < 1 or seq_len < 12:
        raise ValueError(f"Expected batch_size >= 1 and seq_len >= 12, got ({batch_size}, {seq_len})")
    v_eff = _effective_vocab(vocab_size)
    gen = _as_generator(seed)

    base = batch_size // 4
    rem = batch_size % 4
    counts = [base, base, base, base]
    if rem > 0:
        rem_order = torch.randperm(4, generator=gen)[:rem].tolist()
        for idx in rem_order:
            counts[idx] += 1

    parts: list[Tensor] = []
    if counts[0] > 0:
        parts.append(_sample_assoc_recall_episodes(counts[0], seq_len, v_eff, gen))
    if counts[1] > 0:
        parts.append(_sample_noisy_majority_episodes(counts[1], seq_len, v_eff, gen))
    if counts[2] > 0:
        parts.append(_sample_2hop_pointer_episodes(counts[2], seq_len, v_eff, gen))
    if counts[3] > 0:
        parts.append(_sample_bilinear_xor_episodes(counts[3], seq_len, v_eff, gen))

    out = torch.cat(parts, dim=0)
    perm = torch.randperm(batch_size, generator=gen)
    return out[perm]


# ---------------------------------------------------------------------------
# 14A-3: Seeded Epitaxy (Implanting Frozen Stage-2 Heads into Wider Glass)
# ---------------------------------------------------------------------------

class ImplantedHeadGuard:
    """Keeps implanted ``(W_Q, W_K, W_V, W_O)`` head slices strictly frozen during training.

    Combines backward gradient hooks (zeroing gradients on implanted slices) with
    ``enforce_frozen()`` (restoring bit-exact implanted slices after ``optimizer.step()``
    so decoupled AdamW weight decay cannot drift the implanted weights).
    """

    def __init__(
        self,
        handles: list[Any],
        snapshots: list[tuple[nn.Parameter, tuple[slice, slice], Tensor]],
        implanted_spec: list[dict[str, int]],
    ):
        self._handles = handles
        self._snapshots = snapshots
        self.implanted_spec = implanted_spec

    @torch.no_grad()
    def enforce_frozen(self) -> None:
        """Re-clamp implanted weight slices to their exact frozen values (defeats weight decay)."""
        for param, (row_sl, col_sl), snap in self._snapshots:
            param.data[row_sl, col_sl].copy_(snap.to(device=param.device, dtype=param.dtype))

    def remove(self) -> None:
        """Remove all registered backward gradient hooks."""
        for h in self._handles:
            h.remove()
        self._handles.clear()


@torch.no_grad()
def implant_stage2_heads(
    target_model: nn.Module,
    source_model: nn.Module,
    heads_to_implant: Sequence[tuple[int, int]],
    layer_map: dict[int, int] | None = None,
    *,
    freeze_implanted: bool = True,
) -> ImplantedHeadGuard:
    """Seeded Epitaxy: implant exact ``W_Q, W_K, W_V, W_O`` slices of Stage-2 heads
    from ``source_model`` into ``target_model`` (orthogonally zero-padded when
    ``target.d_model > source.d_model``, e.g. ``512 -> 1024``).

    When ``freeze_implanted=True``, registers backward gradient masks AND stores exact
    snapshots on the returned ``ImplantedHeadGuard`` (also attached to
    ``target_model._epitaxy_guard``) so the implanted heads stay strictly frozen while
    the rest of the wider network trains.
    """
    if not heads_to_implant:
        raise ValueError("heads_to_implant must be non-empty")

    src_cfg = source_model.cfg
    tgt_cfg = target_model.cfg
    d_src = int(src_cfg.hidden_size)
    d_tgt = int(tgt_cfg.hidden_size)
    hd_src = int(src_cfg.head_dim)
    hd_tgt = int(tgt_cfg.head_dim)

    if hd_src != hd_tgt:
        raise ValueError(f"head_dim mismatch: source={hd_src} vs target={hd_tgt}")
    if d_tgt < d_src:
        raise ValueError(f"target hidden_size ({d_tgt}) must be >= source hidden_size ({d_src})")

    # Group implanted head indices per target layer
    per_tgt_layer: dict[int, list[tuple[int, int, int]]] = {}
    spec_records: list[dict[str, int]] = []
    for item in heads_to_implant:
        src_l, src_h = int(item[0]), int(item[1])
        tgt_l = int(layer_map[src_l]) if (layer_map is not None and src_l in layer_map) else src_l
        tgt_h = src_h
        if not (0 <= src_l < len(source_model.layers)):
            raise ValueError(f"src_layer {src_l} out of range [0, {len(source_model.layers) - 1}]")
        if not (0 <= tgt_l < len(target_model.layers)):
            raise ValueError(f"tgt_layer {tgt_l} out of range [0, {len(target_model.layers) - 1}]")
        if not (0 <= src_h < int(src_cfg.n_heads)):
            raise ValueError(f"src_head {src_h} out of range [0, {src_cfg.n_heads - 1}]")
        if not (0 <= tgt_h < int(tgt_cfg.n_heads)):
            raise ValueError(f"tgt_head {tgt_h} out of range [0, {tgt_cfg.n_heads - 1}]")
        per_tgt_layer.setdefault(tgt_l, []).append((src_l, src_h, tgt_h))
        spec_records.append({"src_layer": src_l, "src_head": src_h, "tgt_layer": tgt_l, "tgt_head": tgt_h})

    handles: list[Any] = []
    snapshots: list[tuple[nn.Parameter, tuple[slice, slice], Tensor]] = []

    for tgt_l, entries in per_tgt_layer.items():
        tgt_blk = target_model.layers[tgt_l]
        tgt_heads_in_layer: list[int] = []

        for src_l, src_h, tgt_h in entries:
            src_blk = source_model.layers[src_l]
            tgt_heads_in_layer.append(tgt_h)

            s0, s1 = src_h * hd_src, (src_h + 1) * hd_src
            t0, t1 = tgt_h * hd_tgt, (tgt_h + 1) * hd_tgt

            # Q, K, V: [H_out, H_in] — head occupies rows [t0:t1, :]
            for proj_name in ("q_proj", "k_proj", "v_proj"):
                src_w = getattr(src_blk, proj_name).weight.data
                tgt_w = getattr(tgt_blk, proj_name).weight.data
                tgt_w[t0:t1, :].zero_()
                tgt_w[t0:t1, :d_src].copy_(src_w[s0:s1, :d_src].to(device=tgt_w.device, dtype=tgt_w.dtype))
                if freeze_implanted:
                    snapshots.append(
                        (
                            getattr(tgt_blk, proj_name).weight,
                            (slice(t0, t1), slice(None)),
                            tgt_w[t0:t1, :].detach().clone(),
                        )
                    )

            # O: [H_out, H_in] — head occupies columns [:, t0:t1]
            src_ow = src_blk.o_proj.weight.data
            tgt_ow = tgt_blk.o_proj.weight.data
            tgt_ow[:, t0:t1].zero_()
            tgt_ow[:d_src, t0:t1].copy_(src_ow[:d_src, s0:s1].to(device=tgt_ow.device, dtype=tgt_ow.dtype))
            if freeze_implanted:
                snapshots.append(
                    (
                        tgt_blk.o_proj.weight,
                        (slice(None), slice(t0, t1)),
                        tgt_ow[:, t0:t1].detach().clone(),
                    )
                )

        if freeze_implanted:
            row_mask = torch.ones((d_tgt, 1), dtype=torch.float32)
            col_mask = torch.ones((1, d_tgt), dtype=torch.float32)
            for th in tgt_heads_in_layer:
                row_mask[th * hd_tgt : (th + 1) * hd_tgt, 0] = 0.0
                col_mask[0, th * hd_tgt : (th + 1) * hd_tgt] = 0.0

            def _make_row_hook(mask_cpu: Tensor):
                def _hook(grad: Tensor) -> Tensor:
                    return grad * mask_cpu.to(device=grad.device, dtype=grad.dtype)
                return _hook

            def _make_col_hook(mask_cpu: Tensor):
                def _hook(grad: Tensor) -> Tensor:
                    return grad * mask_cpu.to(device=grad.device, dtype=grad.dtype)
                return _hook

            for proj_name in ("q_proj", "k_proj", "v_proj"):
                handles.append(getattr(tgt_blk, proj_name).weight.register_hook(_make_row_hook(row_mask)))
            handles.append(tgt_blk.o_proj.weight.register_hook(_make_col_hook(col_mask)))

    guard = ImplantedHeadGuard(handles=handles, snapshots=snapshots, implanted_spec=spec_records)
    setattr(target_model, "_epitaxy_guard", guard)
    return guard


# ---------------------------------------------------------------------------
# 14A-4: Unified Pretraining Loop (Dense, MoE Learned, MoE Frozen, Seeded Epitaxy)
# ---------------------------------------------------------------------------

def train_compiler_exp14(
    model: TinyCompilerLM | TinyMoECompilerLM,
    stream_fn: Callable[[int, int, int, int], Tensor],
    *,
    total_tokens: int,
    batch_size: int = 32,
    lr: float | None = None,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
    seed: int = 42,
    seq_len: int | None = None,
    weight_decay: float = 0.1,
    grad_clip: float = 1.0,
    warmup_frac: float = 0.05,
    aux_loss_coef: float = 0.01,
    ckpt_dir: str | Path | None = None,
    ckpt_every: int = 500,
    run_name: str = "exp14_compiler",
    probe_kwargs: dict[str, Any] | None = None,
    verbose: bool = True,
) -> tuple[TinyCompilerLM | TinyMoECompilerLM, dict[str, Any]]:
    """Train a dense or MoE compiler (optionally with an ``ImplantedHeadGuard``),
    logging crystallization curves (``min_P_max_ind``, ``max_prev``, ``assoc_query_acc``).
    """
    cfg = model.cfg
    peak_lr = default_lr_for_config(cfg) if lr is None else float(lr)
    T = cfg.max_seq_len if seq_len is None else int(seq_len)
    dev = torch.device(device)
    model = model.to(device=dev)

    tokens_per_step = int(batch_size) * T
    n_steps = max(1, math.ceil(int(total_tokens) / tokens_per_step))
    warmup_steps = max(1, int(round(n_steps * warmup_frac))) if n_steps > 4 else 0

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=peak_lr,
        betas=(0.9, 0.95),
        weight_decay=weight_decay,
    )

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

    ckpt_root = Path(ckpt_dir) if ckpt_dir is not None else None
    ckpt_path = (ckpt_root / f"ckpt_{run_name}.pt") if ckpt_root is not None else None
    curve_path = (ckpt_root / f"curve_{run_name}.jsonl") if ckpt_root is not None else None
    if ckpt_root is not None:
        ckpt_root.mkdir(parents=True, exist_ok=True)
        if curve_path is not None and curve_path.exists():
            curve_path.unlink()

    epitaxy_guard: ImplantedHeadGuard | None = getattr(model, "_epitaxy_guard", None)
    p_kwargs = dict(probe_kwargs) if probe_kwargs else {}
    history: list[dict[str, Any]] = []
    curve: list[dict[str, Any]] = []

    t0 = time.perf_counter()
    model.train()

    for step in range(n_steps):
        cur_lr = _lr_for_step(step)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        batch_seed = int(seed) * 1_000_003 + step * 97 + 13
        tokens = stream_fn(batch_size, T, batch_seed, cfg.vocab_size).to(device=dev)
        step_gen = torch.Generator(device="cpu").manual_seed(batch_seed + 7919)

        optimizer.zero_grad(set_to_none=True)
        amp_ctx = (
            torch.amp.autocast(device_type=dev.type, dtype=dtype)
            if use_amp
            else contextlib.nullcontext()
        )
        with amp_ctx:
            loss, acc = _compute_objective_loss(
                model,
                tokens,
                "causal",
                cfg.vocab_size,
                step_gen,
            )
            if isinstance(model, TinyMoECompilerLM) and aux_loss_coef > 0.0:
                aux = model.collect_aux_loss()
                if aux is not None:
                    loss = loss + float(aux_loss_coef) * aux

        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite training loss at step {step}: {loss.item()}")

        loss.backward()
        if grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(trainable_params, grad_clip)
        optimizer.step()

        if epitaxy_guard is not None:
            epitaxy_guard.enforce_frozen()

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

        should_probe = (step_done % ckpt_every == 0) or (step_done == n_steps)
        if should_probe:
            head_scores = probe_per_head_circuit_scores(
                model,
                device=dev,
                seed=int(seed) + 9101,
                mode="causal",
                **p_kwargs,
            )
            max_prev = max(max(row) for row in head_scores["prev_token"])
            min_P_max_ind = max(max(row) for row in head_scores["induction"])
            entry = {
                "step": step_done,
                "tokens_seen": step_done * tokens_per_step,
                "loss": loss_val,
                "acc": float(acc),
                "max_prev": float(max_prev),
                "min_P_max_ind": float(min_P_max_ind),
            }
            curve.append(entry)
            if curve_path is not None:
                with curve_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(entry) + "\n")
                    fh.flush()
            if ckpt_path is not None:
                _atomic_torch_save(
                    {
                        "step": step_done,
                        "model_state_dict": _cast_state_dict(model.state_dict(), None),
                        "cfg": asdict(cfg),
                        "curve": curve,
                    },
                    ckpt_path,
                )

        if verbose and (step == 0 or step_done == n_steps or step_done % max(1, n_steps // 10) == 0):
            print(
                f"[exp14:{run_name}] step {step_done}/{n_steps} loss={loss_val:.4f} acc={acc:.4f}",
                flush=True,
            )

    model.eval()
    elapsed = time.perf_counter() - t0
    return model, {
        "run_name": run_name,
        "cfg": asdict(cfg),
        "n_steps": n_steps,
        "total_tokens_seen": n_steps * tokens_per_step,
        "initial_loss": history[0]["loss"],
        "final_loss": history[-1]["loss"],
        "final_min_P_max_ind": curve[-1]["min_P_max_ind"] if curve else 0.0,
        "final_max_prev": curve[-1]["max_prev"] if curve else 0.0,
        "curve": curve,
        "non_emb_params": model.non_embedding_param_count(),
        "elapsed_sec": float(elapsed),
    }


# ---------------------------------------------------------------------------
# 14A-5: Crystal Symbiosis (Coupled Frozen Specialist Crystals)
# ---------------------------------------------------------------------------

class SymbiosisTransferModel(nn.Module):
    """Linearly couples two strictly frozen specialist crystals via concatenated
    exit features ``H_A (+) H_B`` and a matched linear readout.
    """

    def __init__(
        self,
        backbone_a: nn.Module,
        backbone_b: nn.Module,
        input_dim: int,
        output_dim: int,
        loss_kind: str = "mse",
        use_rms_matcher: bool = True,
        pre_readout_rmsnorm: bool = True,
        init_seed: int | None = None,
        rms_eps: float = 1e-6,
    ):
        super().__init__()
        self.backbone_a = backbone_a
        self.backbone_b = backbone_b
        for p in self.backbone_a.parameters():
            p.requires_grad_(False)
        for p in self.backbone_b.parameters():
            p.requires_grad_(False)
        self.backbone_a.eval()
        self.backbone_b.eval()

        self.hidden_a = int(backbone_a.hidden_dim)
        self.hidden_b = int(backbone_b.hidden_dim)
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.loss_kind = str(loss_kind)
        self.pre_readout_rmsnorm = bool(pre_readout_rmsnorm)
        self.rms_eps = float(rms_eps)
        self.proj_dim = None
        self.proj_seed = 12345

        if init_seed is not None:
            torch.manual_seed(int(init_seed))

        self.input_enc_a = nn.Linear(self.input_dim, self.hidden_a)
        self.input_enc_b = nn.Linear(self.input_dim, self.hidden_b)
        self.stats_matcher_a: nn.Module | None = (
            ScalarRMSMatcher(init_rms=1.0, eps=self.rms_eps) if use_rms_matcher else None
        )
        self.stats_matcher_b: nn.Module | None = (
            ScalarRMSMatcher(init_rms=1.0, eps=self.rms_eps) if use_rms_matcher else None
        )
        self.decoder = nn.Linear(self.hidden_a + self.hidden_b, self.output_dim)

    def train(self, mode: bool = True) -> "SymbiosisTransferModel":
        super().train(mode)
        self.backbone_a.eval()
        self.backbone_b.eval()
        return self

    def trainable_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def frozen_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if not p.requires_grad)

    def predict(self, batch: TaskBatch, position_ids: Tensor | None = None) -> Tensor:
        x = batch.inputs.float()
        xa = self.input_enc_a(x).float()
        xb = self.input_enc_b(x).float()
        if self.stats_matcher_a is not None:
            xa = self.stats_matcher_a(xa)
        if self.stats_matcher_b is not None:
            xb = self.stats_matcher_b(xb)

        ha = self.backbone_a(xa, position_ids=position_ids).float()
        hb = self.backbone_b(xb, position_ids=position_ids).float()
        if self.pre_readout_rmsnorm:
            ha = _rms_norm_paramfree(ha, eps=self.rms_eps)
            hb = _rms_norm_paramfree(hb, eps=self.rms_eps)
        h_cat = torch.cat([ha, hb], dim=-1)
        return self.decoder(h_cat).float()

    def compute_loss(
        self,
        batch: TaskBatch,
        position_ids: Tensor | None = None,
        return_per_pos: bool = False,
    ) -> tuple[Tensor, dict[str, Any]]:
        preds = self.predict(batch, position_ids=position_ids)
        return _compute_loss_and_metric(preds, batch, self.loss_kind, return_per_pos=return_per_pos)

    def forward(
        self,
        batch: TaskBatch,
        position_ids: Tensor | None = None,
        return_per_pos: bool = False,
    ) -> tuple[Tensor, dict[str, Any]]:
        return self.compute_loss(batch, position_ids=position_ids, return_per_pos=return_per_pos)


def _row_shuffle_clone(backbone: nn.Module, seed: int = 7) -> nn.Module:
    """Return a row-shuffled deep copy of a frozen slice backbone."""
    cloned = copy.deepcopy(backbone)
    if hasattr(cloned, "_apply_row_shuffle"):
        cloned._apply_row_shuffle(seed)
    else:
        raise TypeError(f"Backbone {type(backbone).__name__} does not support _apply_row_shuffle")
    for p in cloned.parameters():
        p.requires_grad_(False)
    cloned.eval()
    return cloned


def evaluate_crystal_symbiosis(
    model_a: nn.Module,
    model_b: nn.Module,
    tasks: dict[str, Any],
    *,
    eval_tasks: dict[str, Any] | None = None,
    device: torch.device | str = "cpu",
    steps: int = 1000,
    batch_size: int = 32,
    lr: float = 3e-3,
    eval_lengths: Sequence[int] = (16, 32, 64),
    eval_samples: int = 128,
    seed: int = 1401,
    dry: bool = False,
) -> dict[str, Any]:
    """Compare linearly coupled frozen crystals ``H_A (+) H_B`` against standalone
    ``model_a``, standalone ``model_b``, and ``RowShuffle(A) (+) RowShuffle(B)``.

    Each entry in ``tasks`` may be a single task object or a ``(train_task, eval_task)``
    pair; alternatively pass ``eval_tasks`` keyed by task name.
    """
    dev = torch.device(device)
    model_a = model_a.to(dev)
    model_b = model_b.to(dev)
    rs_a = _row_shuffle_clone(model_a, seed=seed + 11).to(dev)
    rs_b = _row_shuffle_clone(model_b, seed=seed + 23).to(dev)

    eff_steps = 2 if dry else int(steps)
    eff_bs = min(4, int(batch_size)) if dry else int(batch_size)
    eff_eval_lengths = (4, 8) if dry else tuple(int(L) for L in eval_lengths)
    eff_eval_n = 4 if dry else int(eval_samples)
    eff_tmin, eff_tmax = (4, 8) if dry else (4, 16)

    results: dict[str, Any] = {}
    for task_name, task_entry in tasks.items():
        if isinstance(task_entry, tuple) and len(task_entry) == 2:
            train_task, eval_task = task_entry
        else:
            train_task = task_entry
            eval_task = eval_tasks[task_name] if (eval_tasks is not None and task_name in eval_tasks) else train_task

        loss_kind = str(getattr(train_task, "loss_kind", "mse"))
        tcfg = TrainConfig(
            seed=seed,
            total_steps=eff_steps,
            batch_size=eff_bs,
            lr=lr,
            train_min_len=eff_tmin,
            train_max_len=eff_tmax,
            eval_lengths=eff_eval_lengths,
            eval_every=eff_steps,
            eval_samples_per_length=eff_eval_n,
            eval_batch_size=eff_bs,
            log_every=eff_steps,
            warmup_steps=1 if dry else min(100, max(1, eff_steps // 10)),
            loss_kind=loss_kind,
        )

        arms: dict[str, nn.Module] = {
            "standalone_a": LinearTransferModel(
                model_a, train_task.input_dim, train_task.output_dim, loss_kind=loss_kind,
                stats_matcher=ScalarRMSMatcher(1.0), init_seed=seed,
            ),
            "standalone_b": LinearTransferModel(
                model_b, train_task.input_dim, train_task.output_dim, loss_kind=loss_kind,
                stats_matcher=ScalarRMSMatcher(1.0), init_seed=seed,
            ),
            "symbiosis_ab": SymbiosisTransferModel(
                model_a, model_b, train_task.input_dim, train_task.output_dim, loss_kind=loss_kind,
                init_seed=seed,
            ),
            "row_shuffle_ab": SymbiosisTransferModel(
                rs_a, rs_b, train_task.input_dim, train_task.output_dim, loss_kind=loss_kind,
                init_seed=seed,
            ),
        }

        task_res: dict[str, Any] = {}
        for arm_name, wrapper in arms.items():
            summary = train_transfer(
                wrapper, train_task, tcfg, device=dev, verbose=not dry, eval_task=eval_task
            )
            task_res[arm_name] = summary["final_eval"]

        # Summary gain on longest eval length
        last_key = str(eff_eval_lengths[-1])
        if last_key in task_res["symbiosis_ab"]:
            best_parent = min(task_res["standalone_a"][last_key], task_res["standalone_b"][last_key])
            symb_val = task_res["symbiosis_ab"][last_key]
            task_res["best_parent_Lmax_mse"] = float(best_parent)
            task_res["symbiosis_Lmax_mse"] = float(symb_val)
            task_res["symbiosis_gain_pct"] = float(
                100.0 * (best_parent - symb_val) / max(best_parent, 1e-9)
            )
        results[task_name] = task_res

    return results


# ---------------------------------------------------------------------------
# 14B-1: 2x2 Language Dissociation (Parametric ROM vs Nonce-Token Symbolic CPU)
# ---------------------------------------------------------------------------

CURATED_ROM_TRIVIA_50: tuple[tuple[str, str], ...] = (
    # World Capitals (20)
    ("The capital of France is", " Paris"),
    ("The capital of Japan is", " Tokyo"),
    ("The capital of Germany is", " Berlin"),
    ("The capital of Italy is", " Rome"),
    ("The capital of Spain is", " Madrid"),
    ("The capital of Canada is", " Ottawa"),
    ("The capital of Australia is", " Canberra"),
    ("The capital of Brazil is", " Brasilia"),
    ("The capital of Egypt is", " Cairo"),
    ("The capital of India is", " New"),
    ("The capital of Greece is", " Athens"),
    ("The capital of Poland is", " Warsaw"),
    ("The capital of Sweden is", " Stockholm"),
    ("The capital of Norway is", " Oslo"),
    ("The capital of Portugal is", " Lisbon"),
    ("The capital of Austria is", " Vienna"),
    ("The capital of Belgium is", " Brussels"),
    ("The capital of Ireland is", " Dublin"),
    ("The capital of Argentina is", " Buenos"),
    ("The capital of Mexico is", " Mexico"),
    # Chemical Symbols & Elements (15)
    ("The chemical symbol for gold is", " Au"),
    ("The chemical symbol for silver is", " Ag"),
    ("The chemical symbol for iron is", " Fe"),
    ("The chemical symbol for sodium is", " Na"),
    ("The chemical symbol for potassium is", " K"),
    ("The chemical symbol for mercury is", " Hg"),
    ("The chemical symbol for lead is", " Pb"),
    ("The chemical symbol for copper is", " Cu"),
    ("The chemical symbol for carbon is", " C"),
    ("The chemical symbol for oxygen is", " O"),
    ("The chemical symbol for nitrogen is", " N"),
    ("The chemical symbol for helium is", " He"),
    ("The chemical symbol for hydrogen is", " H"),
    ("The chemical symbol for calcium is", " Ca"),
    ("The chemical symbol for silicon is", " Si"),
    # Historical & Geography Facts (10 — strictly single-word alphabetic answers)
    ("The Renaissance began in the country of", " Italy"),
    ("The Great Pyramid of Giza is located in", " Egypt"),
    ("The Mona Lisa was painted by Leonardo da", " Vinci"),
    ("The currency of Japan is the", " yen"),
    ("William Shakespeare was born in", " England"),
    ("Albert Einstein developed the theory of", " relativity"),
    ("Isaac Newton formulated the laws of", " motion"),
    ("Charles Darwin wrote On the Origin of", " Species"),
    ("The largest planet in our solar system is", " Jupiter"),
    ("The closest planet to the Sun is", " Mercury"),
    # Physical Constants & Science (5 — strictly single-word alphabetic answers)
    ("Water freezes at zero degrees", " Celsius"),
    ("The speed of light is denoted by the letter", " c"),
    ("The powerhouse of the cell is the", " mitochondria"),
    ("The human body has twenty-three pairs of", " chromosomes"),
    ("The hardest natural mineral on Earth is", " diamond"),
)

_FALLBACK_WIKITEXT_SNIPPETS: tuple[str, ...] = (
    "In 1919, solar eclipse observations confirmed gravitational light bending predicted by general relativity.",
    "The rapid expansion of orbital launch capacity has reshaped global satellite communications and earth observation.",
    "Statistical mechanics bridges microscopic particle dynamics with macroscopic thermodynamic laws and phase transitions.",
    "Modern optimizing compilers apply loop unrolling, dead-code elimination, and graph-coloring register allocation passes.",
    "Plate tectonics explains both mid-ocean ridges and deep subduction trenches across the Pacific basin.",
    "A balanced binary search tree maintains logarithmic height across arbitrary sequences of insertions and deletions.",
    "During the fourteenth century, maritime trade networks linked Venice, Alexandria, Constantinople, and Bruges.",
    "Photosynthesis converts solar energy into chemical bonds stored inside glucose molecules within plant chloroplasts.",
)


def _sample_nonce_token_pool(tokenizer: Any, vocab_size: int, n_needed: int, gen: torch.Generator) -> list[int]:
    """Sample clean non-special token IDs for zero-memorization nonce symbolic tasks."""
    special_ids: set[int] = set()
    eff_vocab = int(vocab_size)
    if tokenizer is not None:
        try:
            tok_len = int(len(tokenizer))
            if tok_len > 0:
                eff_vocab = min(eff_vocab, tok_len)
        except TypeError:
            pass
        for attr in ("bos_token_id", "eos_token_id", "pad_token_id", "unk_token_id"):
            val = getattr(tokenizer, attr, None)
            if isinstance(val, int) and val >= 0:
                special_ids.add(val)
        all_spec = getattr(tokenizer, "all_special_ids", None)
        if all_spec is not None:
            special_ids.update(int(x) for x in all_spec if isinstance(x, int))

    # Prefer mid-to-upper active vocabulary (rare/nonce tokens) while staying safely < eff_vocab
    lo = min(max(4, eff_vocab // 4), max(0, eff_vocab - n_needed - 4))
    candidates = [i for i in range(lo, eff_vocab) if i not in special_ids]
    if len(candidates) < n_needed:
        candidates = [i for i in range(eff_vocab) if i not in special_ids]
    if len(candidates) < n_needed:
        candidates = list(range(eff_vocab))

    perm = torch.randperm(len(candidates), generator=gen)[:n_needed].tolist()
    return [candidates[i] for i in perm]


@torch.no_grad()
def _score_next_token_items(
    hf_model: nn.Module,
    items: Sequence[tuple[Tensor, int]],
    device: torch.device,
) -> dict[str, float]:
    """Compute exact next-token top-1 accuracy, mean NLL, and mean log-prob."""
    if not items:
        return {"top1_acc": 0.0, "mean_nll": float("nan"), "mean_logprob": float("nan"), "n_items": 0}
    correct = 0
    nll_sum = 0.0
    for prefix_ids, target_id in items:
        inp = prefix_ids.to(device=device, dtype=torch.long)
        if inp.ndim == 1:
            inp = inp.unsqueeze(0)
        out = hf_model(input_ids=inp, use_cache=False)
        logits = (out.logits if hasattr(out, "logits") else out[0])[0, -1, :].float()
        log_probs = F.log_softmax(logits, dim=-1)
        lp = float(log_probs[int(target_id)].item())
        pred = int(logits.argmax(dim=-1).item())
        if pred == int(target_id):
            correct += 1
        nll_sum += -lp
    n = len(items)
    mean_nll = nll_sum / float(n)
    return {
        "top1_acc": float(correct / float(n)),
        "mean_nll": float(mean_nll),
        "mean_logprob": float(-mean_nll),
        "n_items": int(n),
    }


@torch.no_grad()
def _compute_lm_ppl(
    hf_model: nn.Module,
    token_chunks: Sequence[Tensor],
    device: torch.device,
) -> float:
    """Compute exact causal LM perplexity over ``[1, T]`` token chunks in fp32."""
    total_nll = 0.0
    total_toks = 0
    for chunk in token_chunks:
        ids = chunk.to(device=device, dtype=torch.long)
        if ids.ndim == 1:
            ids = ids.unsqueeze(0)
        if ids.shape[1] < 2:
            continue
        out = hf_model(input_ids=ids, use_cache=False)
        logits = (out.logits if hasattr(out, "logits") else out[0])[:, :-1, :].float()
        targets = ids[:, 1:]
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="sum")
        total_nll += float(loss.item())
        total_toks += int(targets.numel())
    if total_toks == 0:
        return float("nan")
    return float(math.exp(min(total_nll / float(total_toks), 50.0)))


def _build_nonce_cpu_benchmarks(
    tokenizer: Any,
    vocab_size: int,
    *,
    n_items_per_task: int = 32,
    seed: int = 14042,
) -> dict[str, list[tuple[Tensor, int]]]:
    """Generate 3 zero-memorization in-context symbolic tasks over unseen nonce tokens:
      (a) ``assoc_copy``: ``k_i -> v_i \\n ... k_q ->`` predicting ``v_q``
      (b) ``sub_cipher``: codebook ``c_i -> p_i`` + 2 distinct demos ``c_a c_b => p_a p_b`` + query
      (c) ``two_hop_syllogism``: ``x_i -> y_i, y_i -> z_i`` + 2 demos ``x_i => z_i`` + query ``x_q =>``
    """
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    n_items = max(1, int(n_items_per_task))

    # Use real structural delimiters when a real tokenizer is provided
    real_delims: tuple[list[int], list[int], list[int], list[int]] | None = None
    if tokenizer is not None:
        arrow = tokenizer(" -> ", add_special_tokens=False)["input_ids"]
        nl = tokenizer("\n", add_special_tokens=False)["input_ids"]
        darrow = tokenizer(" => ", add_special_tokens=False)["input_ids"]
        sp = tokenizer(" ", add_special_tokens=False)["input_ids"]
        if arrow and nl and darrow:
            real_delims = (list(arrow), list(nl), list(darrow), list(sp))

    assoc_items: list[tuple[Tensor, int]] = []
    cipher_items: list[tuple[Tensor, int]] = []
    twohop_items: list[tuple[Tensor, int]] = []

    for _ in range(n_items):
        # (a) Associative Copy: 6 distinct (k, v) pairs
        n_pairs = min(6, max(2, (vocab_size - 4) // 2))
        extra = 0 if real_delims is not None else 2
        pool = _sample_nonce_token_pool(tokenizer, vocab_size, 2 * n_pairs + extra, gen)
        if real_delims is not None:
            arrow_ids, nl_ids, darrow_ids, sp_ids = real_delims
            keys = pool[:n_pairs]
            vals = pool[n_pairs : 2 * n_pairs]
        else:
            arrow_ids, nl_ids, darrow_ids, sp_ids = [pool[0]], [pool[1]], [pool[0], pool[0]], []
            keys = pool[2 : 2 + n_pairs]
            vals = pool[2 + n_pairs : 2 + 2 * n_pairs]

        seq: list[int] = []
        for k, v in zip(keys, vals):
            seq.extend([k, *arrow_ids, v, *nl_ids])
        q_idx = _rand_int(gen, 0, n_pairs - 1)
        seq.extend([keys[q_idx], *arrow_ids])
        assoc_items.append((torch.tensor(seq, dtype=torch.long), vals[q_idx]))

        # (b) Substitution Cipher Decoding: 6-symbol codebook + 2 distinct demos + distinct query
        n_sym = min(6, max(3, (vocab_size - 4) // 2))
        pool_c = _sample_nonce_token_pool(tokenizer, vocab_size, 2 * n_sym + extra, gen)
        if real_delims is not None:
            a_c, nl_c, da_c, sp_c = real_delims
            c_syms = pool_c[:n_sym]
            p_syms = pool_c[n_sym : 2 * n_sym]
        else:
            a_c, nl_c, da_c, sp_c = [pool_c[0]], [pool_c[1]], [pool_c[0], pool_c[0]], []
            c_syms = pool_c[2 : 2 + n_sym]
            p_syms = pool_c[2 + n_sym : 2 + 2 * n_sym]

        seq_c: list[int] = []
        for cs, ps in zip(c_syms, p_syms):
            seq_c.extend([cs, *a_c, ps, *nl_c])
        # 2 in-context demonstrations with strictly distinct pairs (d0 != d1)
        for _demo in range(2):
            pair = torch.randperm(n_sym, generator=gen)[:2].tolist()
            d0, d1 = pair[0], pair[1]
            seq_c.extend([c_syms[d0], *sp_c, c_syms[d1], *da_c, p_syms[d0], *sp_c, p_syms[d1], *nl_c])
        # Query with strictly distinct (qa != qb): [c_a, c_b => p_a] -> p_b
        qpair = torch.randperm(n_sym, generator=gen)[:2].tolist()
        qa, qb = qpair[0], qpair[1]
        seq_c.extend([c_syms[qa], *sp_c, c_syms[qb], *da_c, p_syms[qa], *sp_c])
        cipher_items.append((torch.tensor(seq_c, dtype=torch.long), p_syms[qb]))

        # (c) 2-Hop Syllogism / Pointer Chain: 5 chains (x_i -> y_i, y_i -> z_i) + 2 demos
        n_ch = min(5, max(3, (vocab_size - 4) // 3))
        pool_h = _sample_nonce_token_pool(tokenizer, vocab_size, 3 * n_ch + extra, gen)
        if real_delims is not None:
            a_h, nl_h, da_h, _ = real_delims
            xs = pool_h[:n_ch]
            ys = pool_h[n_ch : 2 * n_ch]
            zs = pool_h[2 * n_ch : 3 * n_ch]
        else:
            a_h, nl_h, da_h = [pool_h[0]], [pool_h[1]], [pool_h[0], pool_h[0]]
            xs = pool_h[2 : 2 + n_ch]
            ys = pool_h[2 + n_ch : 2 + 2 * n_ch]
            zs = pool_h[2 + 2 * n_ch : 2 + 3 * n_ch]

        facts: list[tuple[int, int]] = []
        for i in range(n_ch):
            facts.append((xs[i], ys[i]))
            facts.append((ys[i], zs[i]))
        f_perm = torch.randperm(len(facts), generator=gen).tolist()
        seq_h: list[int] = []
        for fi in f_perm:
            u, v = facts[fi]
            seq_h.extend([u, *a_h, v, *nl_h])
        # 2 in-context 2-hop demonstrations: x_0 => z_0, x_1 => z_1
        n_demos = min(2, n_ch - 1)
        for di in range(n_demos):
            seq_h.extend([xs[di], *da_h, zs[di], *nl_h])
        qh = _rand_int(gen, n_demos, n_ch - 1)
        seq_h.extend([xs[qh], *da_h])
        twohop_items.append((torch.tensor(seq_h, dtype=torch.long), zs[qh]))

    return {
        "assoc_copy": assoc_items,
        "sub_cipher": cipher_items,
        "two_hop_syllogism": twohop_items,
    }


@contextlib.contextmanager
def _temporary_zero_mlps(hf_model: nn.Module, layer_range: tuple[int, int] | None):
    """Temporarily replace MLPs in ``[start, end]`` (inclusive) with ``_ZeroMLP``,
    restoring exact original submodules on exit.
    """
    layers = _get_decoder_layers(hf_model)
    n_layers = len(layers)
    if layer_range is None:
        start, end = 0, n_layers - 1
    else:
        start, end = int(layer_range[0]), int(layer_range[1])
        if not (0 <= start <= end < n_layers):
            raise ValueError(f"Invalid layer_range [{start}, {end}] for {n_layers} layers")

    saved: list[tuple[nn.Module, str, nn.Module]] = []
    try:
        for li in range(start, end + 1):
            layer = layers[li]
            mlp_attr = _get_layer_mlp_attr(layer)
            if mlp_attr is None:
                continue
            orig_mlp = getattr(layer, mlp_attr)
            ret_tuple = _layer_mlp_expects_tuple(layer, mlp_attr)
            saved.append((layer, mlp_attr, orig_mlp))
            setattr(layer, mlp_attr, _ZeroMLP(return_tuple=ret_tuple))
        yield (start, end, len(saved))
    finally:
        for layer, mlp_attr, orig_mlp in saved:
            setattr(layer, mlp_attr, orig_mlp)


@torch.no_grad()
def evaluate_language_cpu_rom_2x2(
    hf_model: nn.Module,
    tokenizer: Any | None = None,
    *,
    device: torch.device | str | None = None,
    attn_only_layer_range: tuple[int, int] | None = None,
    trivia_items: Sequence[tuple[str, str]] | None = None,
    ppl_texts: Sequence[str | Tensor] | None = None,
    n_cpu_items: int = 32,
    seed: int = 14042,
) -> dict[str, Any]:
    """2x2 Language Dissociation Evaluator (Parametric ROM vs Nonce-Token Symbolic CPU).

    Evaluates ``hf_model`` both ``intact`` and ``attn_only`` (temporary ``_ZeroMLP`` swap
    over ``attn_only_layer_range`` inclusive, default all layers ``0..N-1``) on:
      1. **ROM (Parametric Factual Recall):** 50-item trivia cloze (top-1 acc & NLL) +
         WikiText-2 / text perplexity.
      2. **CPU (Pure In-Context Symbolic Reasoning over Unseen Nonce Tokens):**
         (a) in-context associative copy, (b) substitution cipher decoding,
         (c) 2-hop syllogism / pointer chain.
    """
    dev = (
        torch.device(device)
        if device is not None
        else next(hf_model.parameters()).device
    )
    vocab_size = int(getattr(hf_model.config, "vocab_size", 0))
    if vocab_size <= 0:
        vocab_size = int(hf_model.get_input_embeddings().weight.shape[0])

    # 1. Prepare ROM trivia items (prompt_ids, first_target_token_id)
    raw_trivia = CURATED_ROM_TRIVIA_50 if trivia_items is None else trivia_items
    rom_tokenized: list[tuple[Tensor, int]] = []
    if tokenizer is not None:
        for prompt, answer in raw_trivia:
            p_ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=True)["input_ids"][0].long()
            a_ids = tokenizer(answer, return_tensors="pt", add_special_tokens=False)["input_ids"][0].long()
            if a_ids.numel() >= 1:
                first_tok_str = tokenizer.decode([int(a_ids[0].item())])
                if first_tok_str.strip() == "" and answer.startswith(" "):
                    p_ids = tokenizer(prompt + " ", return_tensors="pt", add_special_tokens=True)["input_ids"][0].long()
                    a_ids = tokenizer(answer.lstrip(), return_tensors="pt", add_special_tokens=False)["input_ids"][0].long()
            if p_ids.numel() >= 1 and a_ids.numel() >= 1:
                rom_tokenized.append((p_ids, int(a_ids[0].item())))
    else:
        # Synthetic token-ID fallback when testing with a tokenizer-free dummy LM
        gen_rom = torch.Generator(device="cpu").manual_seed(int(seed) + 77)
        for _ in range(min(16, len(raw_trivia))):
            p_ids = torch.randint(0, vocab_size, (8,), generator=gen_rom, dtype=torch.long)
            t_id = int(torch.randint(0, vocab_size, (1,), generator=gen_rom).item())
            rom_tokenized.append((p_ids, t_id))

    # 2. Prepare PPL chunks
    ppl_chunks: list[Tensor] = []
    if ppl_texts is not None:
        for item in ppl_texts:
            if isinstance(item, Tensor):
                ppl_chunks.append(item.detach().long().cpu())
            elif tokenizer is not None:
                ids = tokenizer(str(item), return_tensors="pt", add_special_tokens=True)["input_ids"][0].long()
                if ids.numel() >= 2:
                    ppl_chunks.append(ids)
    elif tokenizer is not None:
        for snip in _FALLBACK_WIKITEXT_SNIPPETS:
            ids = tokenizer(snip, return_tensors="pt", add_special_tokens=True)["input_ids"][0].long()
            if ids.numel() >= 2:
                ppl_chunks.append(ids)
    else:
        gen_ppl = torch.Generator(device="cpu").manual_seed(int(seed) + 99)
        for _ in range(4):
            ppl_chunks.append(torch.randint(0, vocab_size, (32,), generator=gen_ppl, dtype=torch.long))

    # 3. Prepare Nonce-Token Symbolic CPU benchmarks
    cpu_benchmarks = _build_nonce_cpu_benchmarks(
        tokenizer, vocab_size, n_items_per_task=n_cpu_items, seed=seed
    )

    was_training = hf_model.training
    hf_model.eval()

    def _eval_current_state() -> dict[str, Any]:
        rom_trivia = _score_next_token_items(hf_model, rom_tokenized, dev)
        rom_ppl = _compute_lm_ppl(hf_model, ppl_chunks, dev)
        cpu_res: dict[str, Any] = {}
        accs: list[float] = []
        nlls: list[float] = []
        for task_key, items in cpu_benchmarks.items():
            sc = _score_next_token_items(hf_model, items, dev)
            cpu_res[task_key] = sc
            accs.append(sc["top1_acc"])
            nlls.append(sc["mean_nll"])
        return {
            "rom": {
                "trivia": rom_trivia,
                "wikitext_ppl": float(rom_ppl),
            },
            "cpu": {
                **cpu_res,
                "mean_top1_acc": float(sum(accs) / max(len(accs), 1)),
                "mean_nll": float(sum(nlls) / max(len(nlls), 1)),
            },
        }

    try:
        intact_metrics = _eval_current_state()
        with _temporary_zero_mlps(hf_model, attn_only_layer_range) as (l_start, l_end, n_stripped):
            attn_only_metrics = _eval_current_state()
    finally:
        if was_training:
            hf_model.train()

    intact_ppl = intact_metrics["rom"]["wikitext_ppl"]
    attn_ppl = attn_only_metrics["rom"]["wikitext_ppl"]
    intact_rom_acc = intact_metrics["rom"]["trivia"]["top1_acc"]
    attn_rom_acc = attn_only_metrics["rom"]["trivia"]["top1_acc"]
    intact_cpu_acc = intact_metrics["cpu"]["mean_top1_acc"]
    attn_cpu_acc = attn_only_metrics["cpu"]["mean_top1_acc"]

    return {
        "layer_range_stripped": [int(l_start), int(l_end)],
        "n_layers_stripped": int(n_stripped),
        "intact": intact_metrics,
        "attn_only": attn_only_metrics,
        "dissociation": {
            "ppl_explosion_ratio": float(attn_ppl / max(intact_ppl, 1e-9)),
            "rom_acc_retention": float(attn_rom_acc / max(intact_rom_acc, 1e-9)),
            "cpu_acc_retention": float(attn_cpu_acc / max(intact_cpu_acc, 1e-9)),
            "rom_nll_delta": float(
                attn_only_metrics["rom"]["trivia"]["mean_nll"]
                - intact_metrics["rom"]["trivia"]["mean_nll"]
            ),
            "cpu_nll_delta": float(
                attn_only_metrics["cpu"]["mean_nll"] - intact_metrics["cpu"]["mean_nll"]
            ),
        },
    }


# ---------------------------------------------------------------------------
# 14B-2: Split-Brain Domain MLP Graft (Frozen Attn-Only CPU + Tiny SwiGLU MLPs)
# ---------------------------------------------------------------------------

class DomainSwiGLUMLP(nn.Module):
    """Tiny trainable SwiGLU domain MLP with zero-initialized ``down_proj``
    so at step 0 it computes the exact zero residual (pure-attention identity).
    """

    def __init__(self, hidden_dim: int, d_ff: int = 256, rms_eps: float = 1e-6):
        super().__init__()
        self.norm = RMSNorm(hidden_dim, eps=rms_eps)
        self.gate_proj = nn.Linear(hidden_dim, d_ff, bias=False)
        self.up_proj = nn.Linear(hidden_dim, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, hidden_dim, bias=False)
        nn.init.zeros_(self.down_proj.weight)

    def forward(self, x: Tensor) -> Tensor:
        h = self.norm(x.float())
        return self.down_proj(F.silu(self.gate_proj(h)) * self.up_proj(h)).float()


class SplitBrainDomainGraftModel(nn.Module):
    """Strictly frozen ``Attn-Only`` backbone + tiny trainable per-layer ``DomainSwiGLUMLP``s.

    - All attention backbone parameters stay permanently frozen (``requires_grad=False``,
      ``eval()``), receiving strictly 0 gradients.
    - Each ``DomainSwiGLUMLP`` has zero-initialized ``down_proj`` so at step 0 the
      interleaved residual stream is identically the frozen pure-attention crystal.
    - Compatible with ``train_transfer`` and ``evaluate_lengths``.
    """

    def __init__(
        self,
        attn_only_backbone: nn.Module,
        input_dim: int,
        output_dim: int,
        loss_kind: str = "mse",
        d_ff: int = 256,
        use_rms_matcher: bool = True,
        pre_readout_rmsnorm: bool = True,
        init_seed: int | None = None,
        rms_eps: float = 1e-6,
    ):
        super().__init__()
        if loss_kind not in ("bce", "mse", "ce_groups"):
            raise ValueError(f"Unknown loss_kind: {loss_kind!r}")
        if d_ff < 1:
            raise ValueError(f"d_ff must be >= 1, got {d_ff}")

        self.backbone = attn_only_backbone
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self.backbone.eval()

        if not hasattr(self.backbone, "sub_slice") or not hasattr(self.backbone, "layers"):
            raise TypeError(
                "attn_only_backbone must expose .layers and .sub_slice() "
                f"(got {type(self.backbone).__name__})"
            )

        self.hidden_dim = int(self.backbone.hidden_dim)
        self.n_layers = len(self.backbone.layers)
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.loss_kind = str(loss_kind)
        self.d_ff = int(d_ff)
        self.pre_readout_rmsnorm = bool(pre_readout_rmsnorm)
        self.rms_eps = float(rms_eps)
        self.proj_dim = None
        self.proj_seed = 12345

        if init_seed is not None:
            torch.manual_seed(int(init_seed))

        self.input_enc = nn.Linear(self.input_dim, self.hidden_dim)
        self.stats_matcher: nn.Module | None = (
            ScalarRMSMatcher(init_rms=1.0, eps=self.rms_eps) if use_rms_matcher else None
        )
        # Zero-copy single-layer views over the frozen attention backbone
        self._layer_slices: list[nn.Module] = [
            self.backbone.sub_slice(i, i) for i in range(self.n_layers)
        ]
        self.domain_mlps = nn.ModuleList(
            [DomainSwiGLUMLP(self.hidden_dim, d_ff=self.d_ff, rms_eps=self.rms_eps) for _ in range(self.n_layers)]
        )
        self.decoder = nn.Linear(self.hidden_dim, self.output_dim)

    def train(self, mode: bool = True) -> "SplitBrainDomainGraftModel":
        super().train(mode)
        self.backbone.eval()
        for sub in self._layer_slices:
            sub.eval()
        return self

    def graft_param_count(self) -> int:
        return sum(p.numel() for p in self.domain_mlps.parameters())

    def trainable_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def frozen_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if not p.requires_grad)

    def forward_backbone_with_graft(
        self,
        x_embed: Tensor,
        position_ids: Tensor | None = None,
    ) -> Tensor:
        """Run frozen attention layers interleaved with trainable per-layer Domain MLPs."""
        h = x_embed.float()
        for layer_slice, dom_mlp in zip(self._layer_slices, self.domain_mlps):
            h = layer_slice(h, position_ids=position_ids).float()
            h = h + dom_mlp(h)
        return h

    def predict(self, batch: TaskBatch, position_ids: Tensor | None = None) -> Tensor:
        x = batch.inputs.float()
        h = self.input_enc(x).float()
        if self.stats_matcher is not None:
            h = self.stats_matcher(h)
        h = self.forward_backbone_with_graft(h, position_ids=position_ids)
        if self.pre_readout_rmsnorm:
            h = _rms_norm_paramfree(h, eps=self.rms_eps)
        return self.decoder(h).float()

    def compute_loss(
        self,
        batch: TaskBatch,
        position_ids: Tensor | None = None,
        return_per_pos: bool = False,
    ) -> tuple[Tensor, dict[str, Any]]:
        preds = self.predict(batch, position_ids=position_ids)
        return _compute_loss_and_metric(preds, batch, self.loss_kind, return_per_pos=return_per_pos)

    def forward(
        self,
        batch: TaskBatch,
        position_ids: Tensor | None = None,
        return_per_pos: bool = False,
    ) -> tuple[Tensor, dict[str, Any]]:
        return self.compute_loss(batch, position_ids=position_ids, return_per_pos=return_per_pos)
