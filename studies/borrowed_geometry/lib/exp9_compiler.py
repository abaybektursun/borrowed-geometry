"""Synthetic Compiler Pretraining & Frozen Slice Pipeline (Experiment 9A).

Builds tiny, cleanly controlled RoPE + RMSNorm + SwiGLU transformers trained from
scratch on 5 purely discrete symbolic streams (``iid_zipf``, ``markov1``,
``bursty_copy``, ``latent_hmm``, ``dyck``) under 3 objectives (``causal``,
``mlm``, ``prefix_lm``), together with a drop-in ``FrozenCompilerSlice`` wrapper
compatible with ``LinearTransferModel``, ``DeepSoftRegModel``,
``evaluate_zero_shot_stitch``, and ``evaluate_truncated_svd_stitch_curve``.
"""
from __future__ import annotations

import contextlib
import copy
import hashlib
import math
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .backbones import RMSNorm, _apply_rope, _build_rope_from_positions


# ---------------------------------------------------------------------------
# Configuration & Attention Mask Builders
# ---------------------------------------------------------------------------

@dataclass
class CompilerConfig:
    """Architecture configuration for ``TinyCompilerLM`` (~25M non-emb params default)."""

    n_layers: int = 8
    hidden_size: int = 512
    n_heads: int = 8
    head_dim: int = 64
    ffn_size: int = 1376
    vocab_size: int = 4096
    max_seq_len: int = 256
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-6
    init_std: float = 0.02
    tie_word_embeddings: bool = True

    def __post_init__(self) -> None:
        if self.n_layers < 1:
            raise ValueError(f"n_layers must be >= 1, got {self.n_layers}")
        if self.hidden_size < 2:
            raise ValueError(f"hidden_size must be >= 2, got {self.hidden_size}")
        if self.n_heads < 1:
            raise ValueError(f"n_heads must be >= 1, got {self.n_heads}")
        if self.head_dim < 2 or self.head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even and >= 2, got {self.head_dim}")
        if self.n_heads * self.head_dim != self.hidden_size:
            raise ValueError(
                f"n_heads * head_dim ({self.n_heads * self.head_dim}) != hidden_size ({self.hidden_size})"
            )
        if self.ffn_size < 1:
            raise ValueError(f"ffn_size must be >= 1, got {self.ffn_size}")
        if self.vocab_size < 4:
            raise ValueError(f"vocab_size must be >= 4, got {self.vocab_size}")
        if self.max_seq_len < 2:
            raise ValueError(f"max_seq_len must be >= 2, got {self.max_seq_len}")
        if self.rope_theta <= 0.0:
            raise ValueError(f"rope_theta must be > 0, got {self.rope_theta}")
        if self.init_std <= 0.0:
            raise ValueError(f"init_std must be > 0, got {self.init_std}")


def _build_prefix_lm_mask(
    batch_size: int,
    seq_len: int,
    prefix_len: int | Tensor | None,
    device: torch.device,
) -> Tensor:
    """Boolean attention mask ``[B or 1, 1, T, T]`` (``True`` = allowed).

    - Prefix tokens ``q < p`` attend bidirectionally to ``k < p`` and never to ``k >= p``.
    - Suffix tokens ``q >= p`` attend causally to ``k <= q`` (full prefix + causal suffix).
    """
    q_idx = torch.arange(seq_len, device=device).view(1, 1, seq_len, 1)
    k_idx = torch.arange(seq_len, device=device).view(1, 1, 1, seq_len)
    causal = k_idx <= q_idx

    if prefix_len is None:
        p: int | Tensor = seq_len // 2
    else:
        p = prefix_len

    if isinstance(p, Tensor):
        p_t = p.to(device=device, dtype=torch.long).view(batch_size, 1, 1, 1)
        if int(p_t.min().item()) < 0 or int(p_t.max().item()) > seq_len:
            raise ValueError(f"prefix_len tensor out of range [0, {seq_len}]")
        in_prefix = (q_idx < p_t) & (k_idx < p_t)
    else:
        p_int = int(p)
        if not (0 <= p_int <= seq_len):
            raise ValueError(f"prefix_len ({p_int}) out of range [0, {seq_len}]")
        in_prefix = (q_idx < p_int) & (k_idx < p_int)

    return causal | in_prefix


def _resolve_attention_mode(
    mode: str,
    batch_size: int,
    seq_len: int,
    prefix_len: int | Tensor | None,
    device: torch.device,
) -> tuple[Tensor | None, bool]:
    """Return ``(attn_mask, is_causal)`` for PyTorch SDPA."""
    if mode == "causal":
        return None, True
    if mode == "mlm":
        return None, False
    if mode == "prefix_lm":
        return _build_prefix_lm_mask(batch_size, seq_len, prefix_len, device), False
    raise ValueError(f"Unknown attention mode: {mode!r}; expected 'causal', 'mlm', or 'prefix_lm'")


# ---------------------------------------------------------------------------
# TinyCompilerBlock & TinyCompilerLM
# ---------------------------------------------------------------------------

class TinyCompilerBlock(nn.Module):
    """Pre-RMSNorm + RoPE Multi-Head Attention (SDPA) + SwiGLU MLP block."""

    def __init__(self, cfg: CompilerConfig):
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
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.ffn_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.ffn_size, bias=False)
        self.down_proj = nn.Linear(cfg.ffn_size, cfg.hidden_size, bias=False)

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

        if not getattr(self, "zero_mlp", False):
            h2 = self.norm2(x)
            x = x + self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))

        if return_attn_weights:
            assert attn_weights is not None
            return x, attn_weights
        return x


class TinyCompilerLM(nn.Module):
    """Minimal Pre-Norm RMSNorm + RoPE + SwiGLU language model supporting causal/MLM/prefix-LM."""

    def __init__(self, cfg: CompilerConfig, init_seed: int = 42):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList([TinyCompilerBlock(cfg) for _ in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

        self._init_weights(init_seed=init_seed)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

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
                        if name in ("o_proj", "down_proj"):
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


# ---------------------------------------------------------------------------
# FrozenCompilerSlice (Drop-in Backbone for Transfer, Stitching & SVD Tomography)
# ---------------------------------------------------------------------------

class FrozenCompilerSlice(nn.Module):
    """Frozen contiguous slice ``[start, end)`` of ``TinyCompilerLM.layers``.

    Drop-in compatible with ``LinearTransferModel``, ``DeepSoftRegModel``,
    ``evaluate_zero_shot_stitch``, and ``evaluate_truncated_svd_stitch_curve``.
    Exposes ``.layers``, ``.hidden_size``, ``.hidden_dim``, ``.n_layers``,
    ``.compute_dtype``, ``.bidirectional``, and zero-copy ``.sub_slice()``.
    """

    def __init__(
        self,
        model: TinyCompilerLM | None = None,
        start: int = 1,
        end: int = 7,
        *,
        mode: str = "pretrained",
        shuffle_seed: int = 7,
        compute_dtype: torch.dtype = torch.float32,
        bidirectional: bool = False,
        init_std: float = 0.02,
        zero_mlp: bool = False,
        _layers: nn.ModuleList | None = None,
        _hidden_size: int | None = None,
        _head_dim: int | None = None,
        _rope_theta: float | None = None,
        _layer_indices: list[int] | None = None,
    ):
        super().__init__()
        if _layers is not None:
            # Internal zero-copy path used by sub_slice()
            assert _hidden_size is not None and _head_dim is not None and _rope_theta is not None
            assert _layer_indices is not None
            self.layers = _layers
            self.hidden_size = int(_hidden_size)
            self.hidden_dim = int(_hidden_size)
            self.head_dim = int(_head_dim)
            self.rope_theta = float(_rope_theta)
            self.layer_indices = list(_layer_indices)
        else:
            if model is None:
                raise ValueError("Must pass a TinyCompilerLM instance to FrozenCompilerSlice")
            total_layers = len(model.layers)
            if not (0 <= start < end <= total_layers):
                raise ValueError(
                    f"Invalid half-open slice [{start}, {end}) for TinyCompilerLM with {total_layers} layers"
                )
            self.layer_indices = list(range(start, end))
            self.layers = nn.ModuleList([copy.deepcopy(model.layers[i]) for i in self.layer_indices])
            self.hidden_size = int(model.cfg.hidden_size)
            self.hidden_dim = int(model.cfg.hidden_size)
            self.head_dim = int(model.cfg.head_dim)
            self.rope_theta = float(model.cfg.rope_theta)

        self.n_layers = len(self.layers)
        self.num_layers = self.n_layers
        self.compute_dtype = compute_dtype
        self.mode = mode
        self.shuffle_seed = int(shuffle_seed)
        self.bidirectional = bool(bidirectional)
        self.is_bidirectional = self.bidirectional
        self.zero_mlp = bool(zero_mlp)

        if _layers is None:
            if self.zero_mlp:
                for blk in self.layers:
                    blk.zero_mlp = True
                    blk.norm2 = None
                    blk.gate_proj = None
                    blk.up_proj = None
                    blk.down_proj = None

            if mode == "row_shuffle":
                self._apply_row_shuffle(self.shuffle_seed)
            elif mode == "random_init":
                self._apply_random_init(self.shuffle_seed, init_std=init_std)
            elif mode != "pretrained":
                raise ValueError(
                    f"Unknown FrozenCompilerSlice mode: {mode!r}; expected 'pretrained', 'row_shuffle', or 'random_init'"
                )

            self.layers.to(dtype=compute_dtype)

        for p in self.parameters():
            p.requires_grad_(False)
        super().train(False)

    def train(self, mode: bool = True) -> "FrozenCompilerSlice":
        return super().train(False)

    def _apply_row_shuffle(self, seed: int) -> None:
        """Exact row-permutation of every nn.Linear inside the slice (matching backbones.py)."""
        shuffled = 0
        with torch.no_grad():
            for qname, mod in self.layers.named_modules():
                if not isinstance(mod, nn.Linear):
                    continue
                digest = hashlib.sha256(f"{seed}::{qname}".encode()).digest()
                mod_seed = int.from_bytes(digest[:8], "little", signed=False) % (2**63 - 1)
                gen = torch.Generator(device="cpu").manual_seed(mod_seed)
                perm = torch.randperm(mod.weight.shape[0], generator=gen).to(mod.weight.device)
                mod.weight.data = mod.weight.data[perm].contiguous()
                if mod.bias is not None:
                    mod.bias.data = mod.bias.data[perm].contiguous()
                shuffled += 1
        if shuffled == 0:
            raise RuntimeError("FrozenCompilerSlice._apply_row_shuffle shuffled 0 projection weights")

    def _apply_random_init(self, seed: int, init_std: float = 0.02) -> None:
        """Deterministically reinitialize layer weights (matching backbones.py)."""
        with torch.no_grad():
            for qname, param in self.layers.named_parameters():
                leaf = qname.rsplit(".", 1)[-1]
                digest = hashlib.sha256(f"random_init::{seed}::{qname}".encode()).digest()
                p_seed = int.from_bytes(digest[:8], "little", signed=False) % (2**63 - 1)
                gen = torch.Generator(device="cpu").manual_seed(p_seed)

                if param.ndim >= 2:
                    w = torch.empty(param.shape, dtype=torch.float32, device="cpu").normal_(
                        0.0, init_std, generator=gen
                    )
                    param.data.copy_(w.to(device=param.device, dtype=param.dtype))
                elif qname.endswith(".bias") or leaf == "bias":
                    param.data.zero_()
                else:
                    param.data.fill_(1.0)

    def sub_slice(self, local_start: int, local_end: int) -> "FrozenCompilerSlice":
        """Zero-copy view over inclusive local layer indices ``[local_start, local_end]``.

        Matches ``FrozenHFSlice.sub_slice`` so ``_split_backbone_halves`` works out of the box.
        """
        n = len(self.layers)
        if not (0 <= local_start <= local_end < n):
            raise ValueError(
                f"Invalid sub_slice [{local_start}, {local_end}] for {n} local layers"
            )
        sub_layers = nn.ModuleList([self.layers[i] for i in range(local_start, local_end + 1)])
        return FrozenCompilerSlice(
            model=None,
            mode=self.mode,
            shuffle_seed=self.shuffle_seed,
            compute_dtype=self.compute_dtype,
            bidirectional=self.bidirectional,
            zero_mlp=self.zero_mlp,
            _layers=sub_layers,
            _hidden_size=self.hidden_size,
            _head_dim=self.head_dim,
            _rope_theta=self.rope_theta,
            _layer_indices=self.layer_indices[local_start : local_end + 1],
        )

    def forward(
        self,
        x: Tensor,
        position_ids: Tensor | None = None,
        tap_local_indices: Sequence[int] | None = None,
        bidirectional: bool | None = None,
    ) -> Tensor | tuple[Tensor, dict[int, Tensor]]:
        B, T, H = x.shape
        if H != self.hidden_size:
            raise ValueError(f"Expected hidden_size={self.hidden_size}, got {H}")

        tap_set: set[int] | None = None
        taps: dict[int, Tensor] = {}
        if tap_local_indices is not None:
            tap_set = {int(i) for i in tap_local_indices}
            for idx in tap_set:
                if not (0 <= idx < self.n_layers):
                    raise ValueError(f"tap_local_index {idx} out of range [0, {self.n_layers - 1}]")

        h = x.to(dtype=self.compute_dtype)
        device = h.device
        if position_ids is None:
            position_ids = torch.arange(T, device=device).unsqueeze(0).expand(B, -1)
        else:
            position_ids = position_ids.to(device=device)

        cos, sin = _build_rope_from_positions(position_ids, self.head_dim, self.rope_theta)
        use_bidir = self.bidirectional if bidirectional is None else bool(bidirectional)
        is_causal = not use_bidir

        for local_idx, layer in enumerate(self.layers):
            h = layer(h, cos, sin, attn_mask=None, is_causal=is_causal)
            if tap_set is not None and local_idx in tap_set:
                taps[local_idx] = h.float()

        h_out = h.float()
        if tap_set is not None:
            return h_out, taps
        return h_out


# ---------------------------------------------------------------------------
# Five Purely Discrete Symbolic Stream Generators
# ---------------------------------------------------------------------------

_ZIPF_CDF_CACHE: dict[tuple[int, float], Tensor] = {}
_MARKOV1_TABLE_CACHE: dict[tuple[int, float, int, int], tuple[Tensor, Tensor]] = {}


def _effective_vocab(vocab_size: int) -> int:
    """Reserve ``vocab_size - 1`` as the MLM [MASK] token so streams stay in ``[0, V - 1)``."""
    if vocab_size < 4:
        raise ValueError(f"vocab_size must be >= 4, got {vocab_size}")
    return vocab_size - 1


def _get_zipf_cdf(v_eff: int, alpha: float) -> Tensor:
    key = (int(v_eff), float(alpha))
    cdf = _ZIPF_CDF_CACHE.get(key)
    if cdf is None:
        ranks = torch.arange(1, v_eff + 1, dtype=torch.float64)
        weights = ranks.pow(-float(alpha))
        probs = weights / weights.sum()
        cdf = torch.cumsum(probs, dim=0)
        cdf[-1] = 1.0
        _ZIPF_CDF_CACHE[key] = cdf
    return cdf


def _sparse_simplex(
    shape: tuple[int, ...],
    concentration: float,
    gen: torch.Generator,
) -> Tensor:
    """Deterministic generator-backed sparse simplex distribution via power-transformed Exp(1)."""
    if concentration <= 0.0:
        raise ValueError(f"concentration must be > 0, got {concentration}")
    u = torch.rand(shape, generator=gen, dtype=torch.float64).clamp(1e-12, 1.0 - 1e-12)
    w = (-torch.log(u)).pow(1.0 / float(concentration))
    return w / w.sum(dim=-1, keepdim=True).clamp_min(1e-30)


def _get_markov1_table(
    v_eff: int,
    concentration: float,
    k_neighbors: int,
    chain_seed: int,
) -> tuple[Tensor, Tensor]:
    k = min(int(k_neighbors), v_eff)
    key = (int(v_eff), float(concentration), k, int(chain_seed))
    cached = _MARKOV1_TABLE_CACHE.get(key)
    if cached is not None:
        return cached

    gen = torch.Generator(device="cpu").manual_seed(int(chain_seed))
    neighbors = torch.randint(0, v_eff, (v_eff, k), generator=gen, dtype=torch.long)
    probs = _sparse_simplex((v_eff, k), concentration=concentration, gen=gen)
    cdfs = torch.cumsum(probs, dim=-1)
    cdfs[:, -1] = 1.0
    _MARKOV1_TABLE_CACHE[key] = (neighbors, cdfs)
    return neighbors, cdfs


def sample_iid_zipf(
    batch_size: int,
    seq_len: int,
    vocab_size: int = 4096,
    seed: int = 0,
    alpha: float = 1.0,
) -> Tensor:
    """Stream 1: IID Zipfian discrete tokens in ``[0, vocab_size - 1)``."""
    v_eff = _effective_vocab(vocab_size)
    cdf = _get_zipf_cdf(v_eff, alpha)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    u = torch.rand((batch_size, seq_len), generator=gen, dtype=torch.float64)
    tokens = torch.searchsorted(cdf, u).clamp(0, v_eff - 1)
    return tokens.to(dtype=torch.long)


def sample_markov1(
    batch_size: int,
    seq_len: int,
    vocab_size: int = 4096,
    seed: int = 0,
    concentration: float = 0.5,
    k_neighbors: int = 16,
    chain_seed: int = 20260901,
) -> Tensor:
    """Stream 2: Fixed global sparse Markov-1 bigram chain (same law across all episodes)."""
    v_eff = _effective_vocab(vocab_size)
    neighbors, cdfs = _get_markov1_table(v_eff, concentration, k_neighbors, chain_seed)
    k = neighbors.shape[1]

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    out = torch.empty((batch_size, seq_len), dtype=torch.long)
    out[:, 0] = torch.randint(0, v_eff, (batch_size,), generator=gen, dtype=torch.long)
    u_all = torch.rand((batch_size, max(seq_len - 1, 0)), generator=gen, dtype=torch.float64)

    for t in range(1, seq_len):
        prev = out[:, t - 1]
        c_t = cdfs[prev]  # [B, k]
        idx = (u_all[:, t - 1 : t] >= c_t).sum(dim=-1).clamp(max=k - 1)
        out[:, t] = neighbors[prev, idx]
    return out


def sample_bursty_copy(
    batch_size: int,
    seq_len: int,
    vocab_size: int = 4096,
    seed: int = 0,
    alpha: float = 1.0,
    burst_prob: float = 0.35,
    min_span: int = 3,
    max_span: int = 8,
) -> Tensor:
    """Stream 3: Zipfian tokens with episodic bursty in-context k-gram repeats (forces induction)."""
    if min_span < 1 or max_span < min_span:
        raise ValueError(f"Expected 1 <= min_span <= max_span, got ({min_span}, {max_span})")
    v_eff = _effective_vocab(vocab_size)
    cdf = _get_zipf_cdf(v_eff, alpha)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))

    u_base = torch.rand((batch_size, seq_len), generator=gen, dtype=torch.float64)
    tokens = torch.searchsorted(cdf, u_base).clamp(0, v_eff - 1).to(dtype=torch.long)

    # Pre-draw deterministic random decisions for burst placement
    u_burst = torch.rand((batch_size, seq_len), generator=gen, dtype=torch.float64).tolist()
    u_span = torch.rand((batch_size, seq_len), generator=gen, dtype=torch.float64).tolist()
    u_src = torch.rand((batch_size, seq_len), generator=gen, dtype=torch.float64).tolist()

    rows = tokens.tolist()
    for b in range(batch_size):
        row = rows[b]
        ub = u_burst[b]
        us = u_span[b]
        ur = u_src[b]
        t = min_span
        while t < seq_len:
            rem = seq_len - t
            if rem >= min_span and ub[t] < burst_prob:
                hi_span = min(max_span, t, rem)
                span_len = min_span + int(us[t] * (hi_span - min_span + 1))
                if span_len > hi_span:
                    span_len = hi_span
                max_src = t - span_len
                src = int(ur[t] * (max_src + 1))
                if src > max_src:
                    src = max_src
                row[t : t + span_len] = row[src : src + span_len]
                t += span_len
            else:
                t += 1

    return torch.tensor(rows, dtype=torch.long)


def sample_latent_hmm(
    batch_size: int,
    seq_len: int,
    vocab_size: int = 4096,
    seed: int = 0,
    n_states: int = 8,
    emit_k: int = 16,
    trans_conc: float = 0.35,
    emit_conc: float = 0.5,
) -> Tensor:
    """Stream 4: Fresh per-sequence random sparse Markov/HMM latent law T^(z)."""
    if n_states < 2:
        raise ValueError(f"n_states must be >= 2, got {n_states}")
    v_eff = _effective_vocab(vocab_size)
    ek = min(int(emit_k), v_eff)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))

    # Per-episode latent transition matrix [B, S, S] and emission table [B, S, ek]
    trans_probs = _sparse_simplex((batch_size, n_states, n_states), trans_conc, gen)
    trans_cdfs = torch.cumsum(trans_probs, dim=-1)
    trans_cdfs[:, :, -1] = 1.0

    emit_tokens = torch.randint(0, v_eff, (batch_size, n_states, ek), generator=gen, dtype=torch.long)
    emit_probs = _sparse_simplex((batch_size, n_states, ek), emit_conc, gen)
    emit_cdfs = torch.cumsum(emit_probs, dim=-1)
    emit_cdfs[:, :, -1] = 1.0

    state = torch.randint(0, n_states, (batch_size,), generator=gen, dtype=torch.long)
    u_emit = torch.rand((batch_size, seq_len), generator=gen, dtype=torch.float64)
    u_trans = torch.rand((batch_size, seq_len), generator=gen, dtype=torch.float64)

    batch_idx = torch.arange(batch_size, dtype=torch.long)
    out = torch.empty((batch_size, seq_len), dtype=torch.long)

    for t in range(seq_len):
        ec = emit_cdfs[batch_idx, state]  # [B, ek]
        e_idx = (u_emit[:, t : t + 1] >= ec).sum(dim=-1).clamp(max=ek - 1)
        out[:, t] = emit_tokens[batch_idx, state, e_idx]

        tc = trans_cdfs[batch_idx, state]  # [B, S]
        state = (u_trans[:, t : t + 1] >= tc).sum(dim=-1).clamp(max=n_states - 1)

    return out


def sample_dyck(
    batch_size: int,
    seq_len: int,
    vocab_size: int = 4096,
    seed: int = 0,
    n_types: int = 64,
    max_depth: int = 8,
) -> Tensor:
    """Stream 5: Formal Dyck-(k, m) balanced bracket grammar mapped into ``[0, V - 1)``.

    Open bracket ``c`` is token ``2 * c``; matching close bracket ``c`` is ``2 * c + 1``.
    """
    if max_depth < 1:
        raise ValueError(f"max_depth must be >= 1, got {max_depth}")
    v_eff = _effective_vocab(vocab_size)
    k_types = min(int(n_types), v_eff // 2)
    if k_types < 1:
        raise ValueError(f"vocab_size={vocab_size} too small for Dyck brackets")

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    u_choice = torch.rand((batch_size, seq_len), generator=gen, dtype=torch.float64)
    rand_types = torch.randint(0, k_types, (batch_size, seq_len), generator=gen, dtype=torch.long)

    stack = torch.zeros((batch_size, max_depth + 1), dtype=torch.long)
    depth = torch.zeros((batch_size,), dtype=torch.long)
    batch_idx = torch.arange(batch_size, dtype=torch.long)
    out = torch.empty((batch_size, seq_len), dtype=torch.long)

    for t in range(seq_len):
        rem = seq_len - t
        must_open = depth == 0
        must_close = (depth >= max_depth) | (depth >= rem)
        do_open = must_open | ((~must_close) & (u_choice[:, t] < 0.5))

        open_type = rand_types[:, t]
        # Peek top of stack safely for closing sequences
        pop_pos = (depth - 1).clamp_min(0)
        close_type = stack[batch_idx, pop_pos]

        # Push for opening sequences
        push_pos = depth.clamp(max=max_depth)
        open_idx = batch_idx[do_open]
        if open_idx.numel() > 0:
            stack[open_idx, push_pos[do_open]] = open_type[do_open]

        tok = torch.where(do_open, 2 * open_type, 2 * close_type + 1)
        out[:, t] = tok
        depth = torch.where(do_open, depth + 1, depth - 1)

    return out


STREAM_GENERATORS: dict[str, Callable[..., Tensor]] = {
    "iid_zipf": sample_iid_zipf,
    "markov1": sample_markov1,
    "bursty_copy": sample_bursty_copy,
    "latent_hmm": sample_latent_hmm,
    "dyck": sample_dyck,
}


# ---------------------------------------------------------------------------
# Pretraining Loop (Causal / MLM / Prefix-LM)
# ---------------------------------------------------------------------------

def _compute_objective_loss(
    model: nn.Module,
    tokens: Tensor,
    objective: str,
    vocab_size: int,
    step_gen: torch.Generator,
    mlm_mask_prob: float = 0.15,
) -> tuple[Tensor, float]:
    """Compute fp32 cross-entropy loss and token accuracy for one batch."""
    B, T = tokens.shape
    device = tokens.device

    if objective == "causal":
        inp = tokens[:, :-1]
        tgt = tokens[:, 1:]
        logits = model(inp, mode="causal").float()
        loss = F.cross_entropy(logits.reshape(-1, vocab_size), tgt.reshape(-1))
        with torch.no_grad():
            acc = float((logits.argmax(dim=-1) == tgt).float().mean().item())
        return loss, acc

    if objective == "mlm":
        mask_token_id = vocab_size - 1
        rand_cpu = torch.rand((B, T), generator=step_gen, dtype=torch.float32)
        mask = (rand_cpu < mlm_mask_prob).to(device=device)
        if not bool(mask.any().item()):
            mask[0, 0] = True
        masked_inp = tokens.clone()
        masked_inp[mask] = mask_token_id
        logits = model(masked_inp, mode="mlm").float()
        sel_logits = logits[mask]
        sel_tgt = tokens[mask]
        loss = F.cross_entropy(sel_logits, sel_tgt)
        with torch.no_grad():
            acc = float((sel_logits.argmax(dim=-1) == sel_tgt).float().mean().item())
        return loss, acc

    if objective == "prefix_lm":
        lo = max(1, T // 4)
        hi = max(lo, min(T - 2, (3 * T) // 4))
        p_len = int(torch.randint(lo, hi + 1, (1,), generator=step_gen).item())
        inp = tokens[:, :-1]
        tgt = tokens[:, p_len:]
        logits = model(inp, mode="prefix_lm", prefix_len=p_len).float()
        suf_logits = logits[:, p_len - 1 :, :]
        loss = F.cross_entropy(suf_logits.reshape(-1, vocab_size), tgt.reshape(-1))
        with torch.no_grad():
            acc = float((suf_logits.argmax(dim=-1) == tgt).float().mean().item())
        return loss, acc

    raise ValueError(f"Unknown objective: {objective!r}; expected 'causal', 'mlm', or 'prefix_lm'")


def train_compiler_model(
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
    eval_batches: int = 4,
    stream_kwargs: dict[str, Any] | None = None,
) -> tuple[TinyCompilerLM, dict[str, Any]]:
    """Train a ``TinyCompilerLM`` on one of the 5 discrete streams under ``causal|mlm|prefix_lm``."""
    if stream_name not in STREAM_GENERATORS:
        raise ValueError(f"Unknown stream_name {stream_name!r}; expected one of {sorted(STREAM_GENERATORS)}")
    if objective not in ("causal", "mlm", "prefix_lm"):
        raise ValueError(f"Unknown objective {objective!r}; expected 'causal', 'mlm', or 'prefix_lm'")
    if total_tokens < 1 or batch_size < 1:
        raise ValueError(f"total_tokens ({total_tokens}) and batch_size ({batch_size}) must be >= 1")

    T = cfg.max_seq_len if seq_len is None else int(seq_len)
    if T < 4 or T > cfg.max_seq_len:
        raise ValueError(f"seq_len must be in [4, {cfg.max_seq_len}], got {T}")

    dev = torch.device(device)
    gen_fn = STREAM_GENERATORS[stream_name]
    s_kwargs = dict(stream_kwargs) if stream_kwargs else {}

    model = TinyCompilerLM(cfg, init_seed=seed).to(device=dev)
    train_mod: nn.Module = torch.compile(model) if compile_model else model

    tokens_per_step = batch_size * T
    n_steps = max(1, math.ceil(total_tokens / tokens_per_step))
    warmup_steps = max(1, int(round(n_steps * warmup_frac))) if n_steps > 4 else 0

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        betas=(0.9, 0.95),
        weight_decay=weight_decay,
    )

    def _lr_for_step(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return lr * float(step + 1) / float(warmup_steps)
        if n_steps <= warmup_steps + 1:
            return lr
        progress = float(step - warmup_steps) / float(max(1, n_steps - warmup_steps - 1))
        min_lr = 0.1 * lr
        return min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * progress))

    use_amp = dtype in (torch.bfloat16, torch.float16) and dev.type in ("cuda", "cpu")
    if use_amp and dev.type == "cpu" and dtype == torch.float16:
        use_amp = False

    loss_history: list[float] = []
    t0 = time.perf_counter()
    model.train()

    for step in range(n_steps):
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
                train_mod, tokens, objective, cfg.vocab_size, step_gen
            )

        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite training loss at step {step}: {loss.item()}")

        loss.backward()
        if grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        loss_val = float(loss.item())
        loss_history.append(loss_val)
        if verbose and (step == 0 or (step + 1) == n_steps or (step + 1) % max(1, n_steps // 10) == 0):
            print(
                f"[exp9:{stream_name}:{objective}] step {step + 1}/{n_steps} "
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
                    model, tokens, objective, cfg.vocab_size, eval_gen
                )
            eval_losses.append(float(e_loss.item()))
            eval_accs.append(float(e_acc))

    elapsed = time.perf_counter() - t0
    metrics: dict[str, Any] = {
        "stream_name": stream_name,
        "objective": objective,
        "cfg": asdict(cfg),
        "n_steps": n_steps,
        "seq_len": T,
        "batch_size": batch_size,
        "total_tokens_seen": n_steps * tokens_per_step,
        "initial_loss": loss_history[0],
        "final_loss": loss_history[-1],
        "eval_loss": float(sum(eval_losses) / len(eval_losses)),
        "eval_acc": float(sum(eval_accs) / len(eval_accs)),
        "loss_history": loss_history,
        "non_emb_params": model.non_embedding_param_count(),
        "elapsed_sec": float(elapsed),
    }
    return model, metrics


# ---------------------------------------------------------------------------
# Mechanistic Head Probing (Previous-Token & Induction Heads)
# ---------------------------------------------------------------------------

@torch.no_grad()
def probe_compiler_heads(
    model: TinyCompilerLM,
    device: torch.device | str,
    seed: int = 9101,
    batch_size: int = 16,
    repeat_len: int = 32,
    mode: str = "causal",
) -> dict[str, Any]:
    """Measure exact synthetic ``prev_token_score`` and ``induction_score`` per ``(layer, head)``.

    Constructs repeated random token sequences ``[A_0, ..., A_{L-1}, A_0, ..., A_{L-1}]``
    of length ``2 * repeat_len`` (clamped to ``model.cfg.max_seq_len``) with distinct
    random tokens per sequence so every token in the second half has a unique matching
    predecessor in the first half.
    """
    dev = torch.device(device)
    cfg = model.cfg
    v_eff = _effective_vocab(cfg.vocab_size)
    rep = min(int(repeat_len), cfg.max_seq_len // 2, v_eff)
    if rep < 3:
        raise ValueError(f"repeat_len ({rep}) too small for induction probing (need >= 3)")
    T = 2 * rep

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    # Sample distinct tokens per sequence in the first half so induction targets are unambiguous
    first_half = torch.empty((batch_size, rep), dtype=torch.long)
    for b in range(batch_size):
        perm = torch.randperm(v_eff, generator=gen)[:rep]
        first_half[b] = perm
    input_ids = torch.cat([first_half, first_half], dim=1).to(device=dev)  # [B, 2*rep]

    was_training = model.training
    model.eval()

    prev_scores: list[list[float]] = []
    ind_scores: list[list[float]] = []

    try:
        h = model.embed_tokens(input_ids)
        position_ids = torch.arange(T, device=dev).unsqueeze(0).expand(batch_size, -1)
        cos, sin = _build_rope_from_positions(position_ids, cfg.head_dim, cfg.rope_theta)
        attn_mask, is_causal = _resolve_attention_mode(mode, batch_size, T, None, dev)

        # Indices for previous-token score: query t -> key t - 1 (t = 1..T-1)
        q_prev = torch.arange(1, T, device=dev)
        k_prev = q_prev - 1

        # Indices for induction score: query (rep + i) -> key (i + 1) for i = 0..rep-2
        q_ind = torch.arange(rep, T - 1, device=dev)
        k_ind = torch.arange(1, rep, device=dev)

        for layer in model.layers:
            h, attn = layer(
                h,
                cos,
                sin,
                attn_mask=attn_mask,
                is_causal=is_causal,
                return_attn_weights=True,
            )
            # attn: [B, n_heads, T, T] in fp32
            p_sc = attn[:, :, q_prev, k_prev].mean(dim=(0, 2))  # [n_heads]
            i_sc = attn[:, :, q_ind, k_ind].mean(dim=(0, 2))    # [n_heads]
            prev_scores.append([float(v) for v in p_sc.cpu().tolist()])
            ind_scores.append([float(v) for v in i_sc.cpu().tolist()])
    finally:
        if was_training:
            model.train()

    layer_max_prev = [max(row) for row in prev_scores]
    layer_max_ind = [max(row) for row in ind_scores]

    best_prev = {"layer": 0, "head": 0, "score": -1.0}
    best_ind = {"layer": 0, "head": 0, "score": -1.0}
    for li, (p_row, i_row) in enumerate(zip(prev_scores, ind_scores)):
        for hi, (pv, iv) in enumerate(zip(p_row, i_row)):
            if pv > best_prev["score"]:
                best_prev = {"layer": li, "head": hi, "score": float(pv)}
            if iv > best_ind["score"]:
                best_ind = {"layer": li, "head": hi, "score": float(iv)}

    # Suggested topological cut L_prev | L_ind (number of layers in first half)
    n_l = cfg.n_layers
    if best_prev["layer"] < best_ind["layer"]:
        suggested_cut = max(1, min(n_l - 1, (best_prev["layer"] + best_ind["layer"] + 1) // 2))
    else:
        suggested_cut = max(1, n_l // 2)

    return {
        "prev_token_scores": prev_scores,
        "induction_scores": ind_scores,
        "layer_max_prev_token": layer_max_prev,
        "layer_max_induction": layer_max_ind,
        "best_prev_token_head": best_prev,
        "best_induction_head": best_ind,
        "suggested_cut_layer": int(suggested_cut),
        "repeat_len": int(rep),
        "mode": mode,
    }
