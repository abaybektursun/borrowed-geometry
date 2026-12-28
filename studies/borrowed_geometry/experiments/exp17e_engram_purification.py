"""Phase VI — Exp 17E: DeepSeek Engram Attention Purification & Outer BPE Shell Bypass.

Tests the first-in-field mechanistic bridge between DeepSeek Engram (Cheng et al.,
arXiv:2601.07372) and Platonic Operators (Exp 14A / 15C / 16A / 17A / 17B-Pivot):

  5 strictly matched architectures sharing the EXACT SAME 12L, d=512, 8H RoPE Attention
  core, FineWeb-Edu V=4096 BPE data stream, AdamW lr=6e-4 schedule, and init seeds:
    1. ``dense``             : Standard SwiGLU MLP at every layer (L0..11)
    2. ``moe_learned``       : PureRoutedMoEFFN (E=8, top_k=2, Switch load-balance aux)
    3. ``engram_dense``      : Dense + Layer-2 DeepSeek Engram (multi-head hashed bigram+trigram
                               O(1) lookup, context-aware RMSNorm dot-product gate, causal k=4 conv)
    4. ``engram_moe``        : Sparse MoE (E=8, top_k=2) + Layer-2 DeepSeek Engram hybrid
    5. ``engram_frozen_ctrl``: Dense + Layer-2 Engram with FROZEN random lookup tables
                               (exact param/gating control isolating learned lexical lookup!)

Evaluates at {10M, 30M, 100M} tokens across n=2 independent seeds (42, 101):
  - Weight-only order parameters (fp64): Phi_K-comp, Phi_Platonic, Wang, Bento, beta_eff,
    plus empirical pre-softmax attention logit RMS (Critical Fock Band [1, 10]).
  - Stripped 0%-MLP, 0%-Engram PURE ATTENTION CORE: C1a (L64), C2 (L64), Shuffled-P2 (L64),
    and RowShuffle null control.
  - Exp 15C Outer BPE Shell Bypass test at 100M: compares Intact vs 0%-MLP+Engram vs
    0%-MLP/0%-Engram on FineWeb-Edu val_loss (PPL) and held-out discrete assoc_copy.
  - Direct Zero-Ontology Airtight Rigid Procrustes (O(d) x R_+, n_perm=50) at 100M
    between each stripped 0%-MLP/0%-Engram Attention core and 0-SGD Feynman v2.
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
import statistics
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from studies.borrowed_geometry.experiments.exp17a_physics_closure import (
    _fit_and_eval_adapter,
    _resolve_device,
    _resolve_dtype,
)
from studies.borrowed_geometry.lib.backbones import _build_rope_from_positions
from studies.borrowed_geometry.lib.exp9_compiler import (
    CompilerConfig,
    FrozenCompilerSlice,
    RMSNorm,
    TinyCompilerBlock,
    TinyCompilerLM,
)
from studies.borrowed_geometry.lib.exp14_periodic_splitbrain import MoECompilerBlock
from studies.borrowed_geometry.lib.exp15a_feynman_procrustes import (
    build_feynman_v2_operator,
    build_row_shuffle_feynman_v2,
)
from studies.borrowed_geometry.lib.exp16a_genesis import (
    MemmapBatchSampler,
    prepare_english_memmap,
)
from studies.borrowed_geometry.lib.exp17_schema import SCHEMA_VERSION, atomic_write_json
from studies.borrowed_geometry.lib.exp17a_physics import (
    ShuffledHaarLorenz63Task,
    compute_phi_platonic_and_beta_eff,
    evaluate_airtight_stitch,
    is_valid_json,
    measure_empirical_logit_rms,
    probe_heads_with_entropy,
    pull_dir_from_s3,
    select_airtight_split,
    strip_non_json,
    sync_dir_to_s3,
)
from studies.borrowed_geometry.lib.tasks import (
    InContextLDSTask,
    InContextLinearRegressionTask,
)


ARCH_VARIANTS: tuple[str, ...] = (
    "dense",
    "moe_learned",
    "engram_dense",
    "engram_moe",
    "engram_frozen_ctrl",
)

# Prime hash multipliers for strictly causal multi-head bigram & trigram hashing
_BIGRAM_PRIMES: tuple[tuple[int, int], ...] = (
    (1315423911, 2654435761),
    (2246822519, 3266489917),
    (668265263, 374761393),
    (1597334677, 2971215073),
)
_TRIGRAM_PRIMES: tuple[tuple[int, int, int], ...] = (
    (1315423911, 2654435761, 2246822519),
    (3266489917, 668265263, 374761393),
    (1597334677, 2971215073, 1610612741),
    (805306457, 402653189, 201326611),
)


class DeepSeekEngramLayer(nn.Module):
    """Faithful Layer-2 DeepSeek Engram module (Cheng et al., arXiv:2601.07372).

    Strictly causal O(1) multi-head hashed N-gram lookup (N in {2, 3}), context-aware
    RMSNorm dot-product gating, and causal short depthwise convolution (k=4).
    When ``freeze_tables=True`` (negative control), the N-gram embedding tables are
    permanently frozen random vectors so gating/conv param counts stay bit-identical.
    """

    def __init__(
        self,
        hidden_size: int,
        *,
        table_size: int = 16381,
        n_heads_per_order: int = 4,
        head_dim: int = 32,
        conv_kernel: int = 4,
        rms_norm_eps: float = 1e-6,
        freeze_tables: bool = False,
    ):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.table_size = int(table_size)
        self.n_heads_per_order = int(n_heads_per_order)
        self.head_dim = int(head_dim)
        self.conv_kernel = int(conv_kernel)
        self.freeze_tables = bool(freeze_tables)
        self.n_total_heads = 2 * self.n_heads_per_order  # bigram + trigram
        self.concat_dim = self.n_total_heads * self.head_dim

        self.tables = nn.ModuleList(
            [nn.Embedding(self.table_size, self.head_dim) for _ in range(self.n_total_heads)]
        )
        for tbl in self.tables:
            nn.init.normal_(tbl.weight, mean=0.0, std=0.02)
            if self.freeze_tables:
                tbl.weight.requires_grad_(False)

        self.key_proj = nn.Linear(self.concat_dim, self.hidden_size, bias=False)
        self.val_proj = nn.Linear(self.concat_dim, self.hidden_size, bias=False)
        self.norm_h = RMSNorm(self.hidden_size, eps=rms_norm_eps)
        self.norm_k = RMSNorm(self.hidden_size, eps=rms_norm_eps)
        self.norm_conv = RMSNorm(self.hidden_size, eps=rms_norm_eps)
        # Strictly causal depthwise 1D conv (left-padded by conv_kernel - 1)
        self.short_conv = nn.Conv1d(
            self.hidden_size,
            self.hidden_size,
            kernel_size=self.conv_kernel,
            groups=self.hidden_size,
            bias=False,
        )
        # Zero-init short_conv & small val_proj so Engram enters residual stream smoothly
        nn.init.zeros_(self.short_conv.weight)

    @torch.no_grad()
    def _compute_ngram_hashes(self, input_ids: Tensor) -> list[Tensor]:
        """Strictly causal multi-head prime hashing of (t-1, t) and (t-2, t-1, t)."""
        B, T = input_ids.shape
        t0 = input_ids.to(torch.int64)
        pad1 = torch.zeros((B, 1), dtype=torch.int64, device=input_ids.device)
        t1 = torch.cat([pad1, t0[:, :-1]], dim=1) if T > 1 else pad1[:, :T]
        pad2 = torch.zeros((B, min(2, T)), dtype=torch.int64, device=input_ids.device)
        t2 = torch.cat([pad2, t0[:, :-2]], dim=1) if T > 2 else pad2

        hashes: list[Tensor] = []
        M = self.table_size
        for h_i in range(self.n_heads_per_order):
            p0, p1 = _BIGRAM_PRIMES[h_i % len(_BIGRAM_PRIMES)]
            idx = torch.remainder((t0 * p0) ^ (t1 * p1), M)
            hashes.append(idx)
        for h_i in range(self.n_heads_per_order):
            p0, p1, p2 = _TRIGRAM_PRIMES[h_i % len(_TRIGRAM_PRIMES)]
            idx = torch.remainder((t0 * p0) ^ (t1 * p1) ^ (t2 * p2), M)
            hashes.append(idx)
        return hashes

    def forward(self, h: Tensor, input_ids: Tensor) -> Tensor:
        hashes = self._compute_ngram_hashes(input_ids)
        parts = [tbl(idx) for tbl, idx in zip(self.tables, hashes)]
        e_t = torch.cat(parts, dim=-1).to(dtype=h.dtype)  # [B, T, concat_dim]

        k_t = self.norm_k(self.key_proj(e_t))
        q_t = self.norm_h(h)
        # Context-aware scalar gate in (0, 1) per token (DeepSeek Eq. 4)
        gate_logits = (q_t.float() * k_t.float()).sum(dim=-1, keepdim=True) / math.sqrt(float(self.hidden_size))
        alpha = torch.sigmoid(gate_logits).to(dtype=h.dtype)
        v_t = alpha * self.val_proj(e_t)

        # Strictly causal left-padded depthwise conv (DeepSeek Eq. 5)
        v_norm = self.norm_conv(v_t).transpose(1, 2)  # [B, H, T]
        v_pad = F.pad(v_norm, (self.conv_kernel - 1, 0))
        conv_out = F.silu(self.short_conv(v_pad)).transpose(1, 2).to(dtype=h.dtype)
        return v_t + conv_out


class EngramMoECompilerLM(nn.Module):
    """Unified 12L RoPE Transformer supporting all 5 Exp 17E controlled variants.

    Exposes ``self.layers`` (compatible with ``FrozenCompilerSlice(lm, ..., zero_mlp=True)``
    and ``compute_phi_platonic_and_beta_eff(lm)``) so stripping MLPs AND Engram leaves the
    exact same 0%-MLP, 0%-Engram Pure Attention Core across all 5 variants!
    """

    def __init__(
        self,
        cfg: CompilerConfig,
        *,
        variant: str,
        n_experts: int = 8,
        top_k: int = 2,
        engram_layer: int = 2,
        engram_table_size: int = 16381,
        engram_heads_per_order: int = 4,
        engram_head_dim: int = 32,
        init_seed: int = 42,
    ):
        super().__init__()
        if variant not in ARCH_VARIANTS:
            raise ValueError(f"Unknown variant {variant!r}; expected one of {ARCH_VARIANTS}")
        self.cfg = cfg
        self.variant = variant
        self.use_moe = variant in ("moe_learned", "engram_moe")
        self.use_engram = variant in ("engram_dense", "engram_moe", "engram_frozen_ctrl")
        self.engram_layer = min(int(engram_layer), max(0, cfg.n_layers - 1))
        self.n_experts = int(n_experts)
        self.top_k = int(top_k)

        gen = torch.Generator().manual_seed(int(init_seed))
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        if self.use_moe:
            self.layers = nn.ModuleList(
                [
                    MoECompilerBlock(
                        cfg,
                        n_experts=self.n_experts,
                        top_k=self.top_k,
                        moe_intermediate_size=max(16, cfg.ffn_size // self.top_k),
                        freeze_router=False,
                    )
                    for _ in range(cfg.n_layers)
                ]
            )
        else:
            self.layers = nn.ModuleList([TinyCompilerBlock(cfg) for _ in range(cfg.n_layers)])

        self.engram: DeepSeekEngramLayer | None = None
        if self.use_engram:
            self.engram = DeepSeekEngramLayer(
                cfg.hidden_size,
                table_size=engram_table_size,
                n_heads_per_order=engram_heads_per_order,
                head_dim=engram_head_dim,
                rms_norm_eps=cfg.rms_norm_eps,
                freeze_tables=(variant == "engram_frozen_ctrl"),
            )

        self.norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

        # Deterministic twin-study weight init:
        # 1) embed_tokens + Attention core (q/k/v/o_proj) use `attn_gen` so ALL 5 variants
        #    start from BIT-IDENTICAL Attention & embedding initializations at step 0!
        # 2) MLP / MoE / Engram use `ffn_gen`, with resid_scale = (2 * n_layers)**-0.5 on
        #    o_proj, down_proj, and engram.val_proj matching TinyCompilerLM & TinyMoECompilerLM.
        attn_gen = torch.Generator(device="cpu").manual_seed(int(init_seed))
        ffn_gen = torch.Generator(device="cpu").manual_seed(int(init_seed) + 10007)
        resid_scale = (2 * cfg.n_layers) ** -0.5
        with torch.no_grad():
            self.embed_tokens.weight.normal_(0.0, cfg.init_std, generator=attn_gen)
            for lyr in self.layers:
                lyr.norm1.weight.fill_(1.0)
                lyr.norm2.weight.fill_(1.0)
                for pname, proj in (
                    ("q_proj", lyr.q_proj),
                    ("k_proj", lyr.k_proj),
                    ("v_proj", lyr.v_proj),
                    ("o_proj", lyr.o_proj),
                ):
                    proj.weight.normal_(0.0, cfg.init_std, generator=attn_gen)
                    if pname == "o_proj":
                        proj.weight.mul_(resid_scale)
                if self.use_moe:
                    lyr.mlp.router.weight.normal_(0.0, cfg.init_std, generator=ffn_gen)
                    for exp in lyr.mlp.experts:
                        exp.gate_proj.weight.normal_(0.0, cfg.init_std, generator=ffn_gen)
                        exp.up_proj.weight.normal_(0.0, cfg.init_std, generator=ffn_gen)
                        exp.down_proj.weight.normal_(0.0, cfg.init_std, generator=ffn_gen)
                        exp.down_proj.weight.mul_(resid_scale)
                else:
                    lyr.gate_proj.weight.normal_(0.0, cfg.init_std, generator=ffn_gen)
                    lyr.up_proj.weight.normal_(0.0, cfg.init_std, generator=ffn_gen)
                    lyr.down_proj.weight.normal_(0.0, cfg.init_std, generator=ffn_gen)
                    lyr.down_proj.weight.mul_(resid_scale)
            self.norm.weight.fill_(1.0)
            if self.engram is not None:
                for tbl in self.engram.tables:
                    tbl.weight.normal_(0.0, cfg.init_std, generator=ffn_gen)
                self.engram.key_proj.weight.normal_(0.0, cfg.init_std, generator=ffn_gen)
                self.engram.val_proj.weight.normal_(0.0, cfg.init_std, generator=ffn_gen)
                self.engram.val_proj.weight.mul_(resid_scale)
                self.engram.norm_h.weight.fill_(1.0)
                self.engram.norm_k.weight.fill_(1.0)
                self.engram.norm_conv.weight.fill_(1.0)

    def to_pure_attention_compiler(self) -> TinyCompilerLM:
        """Extract a 0%-MLP, 0%-Engram ``TinyCompilerLM`` sharing exact Attention weights.

        Guarantees an identical interface for ``FrozenCompilerSlice(..., zero_mlp=True)``,
        ``RowShuffle``, and ``compute_phi_platonic_and_beta_eff`` across all 5 variants
        (including ``MoECompilerBlock`` variants whose forward doesn't check ``zero_mlp``).
        """
        pure = TinyCompilerLM(self.cfg, init_seed=0)
        with torch.no_grad():
            pure.embed_tokens.weight.copy_(self.embed_tokens.weight.detach().cpu())
            pure.norm.weight.copy_(self.norm.weight.detach().cpu())
            for dst, src in zip(pure.layers, self.layers):
                dst.norm1.weight.copy_(src.norm1.weight.detach().cpu())
                dst.q_proj.weight.copy_(src.q_proj.weight.detach().cpu())
                dst.k_proj.weight.copy_(src.k_proj.weight.detach().cpu())
                dst.v_proj.weight.copy_(src.v_proj.weight.detach().cpu())
                dst.o_proj.weight.copy_(src.o_proj.weight.detach().cpu())
        return pure

    def collect_aux_loss(self, device: torch.device) -> Tensor:
        if not self.use_moe:
            return torch.zeros((), device=device, dtype=torch.float32)
        losses = [
            lyr.mlp.last_aux_loss
            for lyr in self.layers
            if getattr(lyr.mlp, "last_aux_loss", None) is not None
        ]
        if not losses:
            return torch.zeros((), device=device, dtype=torch.float32)
        return torch.stack(losses).mean()

    def forward(
        self,
        input_ids: Tensor,
        *,
        disable_mlps: bool = False,
        disable_engram: bool = False,
    ) -> Tensor:
        B, T = input_ids.shape
        device = input_ids.device
        h = self.embed_tokens(input_ids)
        pos = torch.arange(T, device=device).unsqueeze(0).expand(B, -1)
        cos, sin = _build_rope_from_positions(pos, self.cfg.head_dim, self.cfg.rope_theta)

        for idx, lyr in enumerate(self.layers):
            if self.engram is not None and not disable_engram and idx == self.engram_layer:
                h = h + self.engram(h, input_ids)
            if disable_mlps:
                # Pure attention sub-layer only (0% MLP)
                h_n = lyr.norm1(h)
                q = lyr.q_proj(h_n).view(B, T, lyr.n_heads, lyr.head_dim).transpose(1, 2)
                k = lyr.k_proj(h_n).view(B, T, lyr.n_heads, lyr.head_dim).transpose(1, 2)
                v = lyr.v_proj(h_n).view(B, T, lyr.n_heads, lyr.head_dim).transpose(1, 2)
                from studies.borrowed_geometry.lib.backbones import _apply_rope
                q = _apply_rope(q, cos, sin)
                k = _apply_rope(k, cos, sin)
                ao = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                ao = ao.transpose(1, 2).contiguous().view(B, T, lyr.hidden_size)
                h = h + lyr.o_proj(ao)
            else:
                h = lyr(h, cos, sin, is_causal=True)

        return self.lm_head(self.norm(h))


def _cleanup_mem() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _lr_at_step(step: int, peak_lr: float, min_lr: float, warmup_steps: int, total_steps: int) -> float:
    if step <= 0:
        return peak_lr / max(warmup_steps, 1)
    if step <= warmup_steps:
        return peak_lr * (float(step) / float(max(warmup_steps, 1)))
    if step >= total_steps:
        return min_lr
    prog = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
    return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * prog))


@torch.no_grad()
def eval_lm_modes(
    model: EngramMoECompilerLM,
    val_sampler: MemmapBatchSampler,
    *,
    device: torch.device,
    dtype: torch.dtype,
    batch_size: int = 16,
    n_batches: int = 16,
    seed: int = 99991,
) -> dict[str, float]:
    """Evaluate Intact, 0%-MLP+Engram (Outer BPE Shell Bypass!), and 0%-MLP/0%-Engram val_loss."""
    was_training = model.training
    model.eval()
    amp_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=dtype)
        if device.type == "cuda" and dtype in (torch.bfloat16, torch.float16)
        else contextlib.nullcontext()
    )
    modes = [("intact", False, False), ("attn_only_no_engram", True, True)]
    if model.use_engram:
        modes.append(("attn_plus_engram_zero_mlp", True, False))
    out: dict[str, float] = {}
    try:
        for mname, d_mlp, d_eng in modes:
            tot = 0.0
            for bi in range(n_batches):
                x_c, y_c = val_sampler.sample_batch(batch_size, step_idx=seed + bi)
                x, y = x_c.to(device), y_c.to(device)
                with amp_ctx:
                    logits = model(x, disable_mlps=d_mlp, disable_engram=d_eng)
                loss = F.cross_entropy(logits.float().reshape(-1, model.cfg.vocab_size), y.reshape(-1))
                tot += float(loss.item())
            mean_loss = tot / max(n_batches, 1)
            out[f"{mname}_val_loss"] = float(mean_loss)
            out[f"{mname}_ppl"] = float(math.exp(min(mean_loss, 20.0)))
    finally:
        if was_training:
            model.train()
    return out


@torch.no_grad()
def eval_discrete_assoc_copy(
    model: EngramMoECompilerLM,
    *,
    device: torch.device,
    dtype: torch.dtype,
    n_episodes: int = 64,
    n_pairs: int = 8,
    seed: int = 17599,
) -> dict[str, float]:
    """Evaluate zero-overlap discrete associative recall [k0,v0,...,k_{N-1},v_{N-1},k_q] -> v_q."""
    was_training = model.training
    model.eval()
    gen = torch.Generator().manual_seed(int(seed))
    v_lim = model.cfg.vocab_size - 2
    seqs = []
    targets = []
    for _ in range(n_episodes):
        perm = torch.randperm(v_lim, generator=gen)[: 2 * n_pairs]
        keys = perm[:n_pairs]
        vals = perm[n_pairs : 2 * n_pairs]
        q_i = int(torch.randint(0, n_pairs, (1,), generator=gen).item())
        seq = []
        for i in range(n_pairs):
            seq.append(int(keys[i].item()))
            seq.append(int(vals[i].item()))
        seq.append(int(keys[q_i].item()))
        seqs.append(seq)
        targets.append(int(vals[q_i].item()))
    x = torch.tensor(seqs, dtype=torch.long, device=device)
    y = torch.tensor(targets, dtype=torch.long, device=device)

    amp_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=dtype)
        if device.type == "cuda" and dtype in (torch.bfloat16, torch.float16)
        else contextlib.nullcontext()
    )
    modes = [("intact", False, False), ("attn_only_no_engram", True, True)]
    if model.use_engram:
        modes.append(("attn_plus_engram_zero_mlp", True, False))
    out: dict[str, float] = {}
    try:
        for mname, d_mlp, d_eng in modes:
            with amp_ctx:
                logits = model(x, disable_mlps=d_mlp, disable_engram=d_eng)[:, -1, :].float()
            preds = logits.argmax(dim=-1)
            out[f"{mname}_assoc_top1"] = float((preds == y).float().mean().item())
    finally:
        if was_training:
            model.train()
    return out


def evaluate_checkpoint_physics(
    model: EngramMoECompilerLM,
    val_sampler: MemmapBatchSampler,
    *,
    tag: str,
    tokens_m: int,
    device: torch.device,
    compute_dtype: torch.dtype,
    train_steps: int,
    p2_train_steps: int,
    batch_size: int,
    run_feynman_stitch: bool,
    run_rowshuffle: bool,
    dry: bool,
    c1a_task: InContextLinearRegressionTask | None = None,
    c2_task: InContextLDSTask | None = None,
    p2_shuf: ShuffledHaarLorenz63Task | None = None,
    p2_shuf_eval: ShuffledHaarLorenz63Task | None = None,
) -> dict[str, Any]:
    """Strip 100% MLPs AND 100% Engram -> audit Pure Attention Platonic Operator."""
    model.eval()
    lm_modes = eval_lm_modes(
        model, val_sampler, device=device, dtype=compute_dtype,
        batch_size=4 if dry else 16, n_batches=2 if dry else 16,
    )
    assoc_modes = eval_discrete_assoc_copy(
        model, device=device, dtype=compute_dtype,
        n_episodes=8 if dry else 64, n_pairs=4 if dry else 8,
    )
    pure_lm = model.to_pure_attention_compiler()
    phi_res = compute_phi_platonic_and_beta_eff(pure_lm, l_ref=64)

    # Pure 0%-MLP, 0%-Engram Attention Core slice (identical interface across ALL 5 variants!)
    sl = FrozenCompilerSlice(pure_lm, 0, len(pure_lm.layers), compute_dtype=compute_dtype, zero_mlp=True).to(device)
    emp_rms = measure_empirical_logit_rms(
        sl,
        device=device,
        batch_size=4 if dry else 16,
        seq_len=32 if dry else 64,
    )

    if c1a_task is None:
        c1a_task = InContextLinearRegressionTask(d=4 if dry else 8, noise_std=0.1)
    if c2_task is None:
        c2_task = InContextLDSTask(d=2 if dry else 4)
    if p2_shuf is None:
        p2_shuf = ShuffledHaarLorenz63Task(
            pool_size=32 if dry else 2048,
            pool_length=16 if dry else 64,
            pool_seed=17501,
            pool_device=str(device),
        )
    if p2_shuf_eval is None:
        p2_shuf_eval = ShuffledHaarLorenz63Task(
            pool_size=32 if dry else 512,
            pool_length=16 if dry else 64,
            pool_seed=17599,
            pool_device=str(device),
        )

    c1a_mod, c1a_ev = _fit_and_eval_adapter(
        sl, c1a_task, device=device, train_steps=train_steps, batch_size=batch_size,
        lr=1e-2, pre_readout_rmsnorm=True, seed=17501, dry=dry,
    )
    _, c2_ev = _fit_and_eval_adapter(
        sl, c2_task, device=device, train_steps=train_steps, batch_size=batch_size,
        lr=1e-2, pre_readout_rmsnorm=True, seed=17502, dry=dry,
    )
    _, shuf_ev = _fit_and_eval_adapter(
        sl, p2_shuf, eval_task=p2_shuf_eval, device=device, train_steps=min(train_steps, p2_train_steps), batch_size=batch_size,
        lr=1e-2, pre_readout_rmsnorm=True, seed=17503, dry=dry,
    )

    rec: dict[str, Any] = {
        "tag": tag,
        "variant": model.variant,
        "tokens_m": int(tokens_m),
        "lm_modes": lm_modes,
        "assoc_modes": assoc_modes,
        "phi_kcomp": float(phi_res["phi_kcomp"]),
        "phi_platonic": float(phi_res["phi_platonic"]),
        "phi_wang_unsigned": float(phi_res["phi_wang_unsigned"]),
        "phi_bento_single_head": float(phi_res["phi_bento_single_head"]),
        "beta_eff": float(phi_res["beta_eff"]),
        "empirical_logit_rms": float(emp_rms["mean_logit_rms"]),
        "c1a_l16": float(c1a_ev["eval_l16"]),
        "c1a_l64": float(c1a_ev["eval_l64"]),
        "c2_l16": float(c2_ev["eval_l16"]),
        "c2_l64": float(c2_ev["eval_l64"]),
        "p2_shuf_l16": float(shuf_ev["eval_l16"]),
        "p2_shuf_l64": float(shuf_ev["eval_l64"]),
        "p2_shuf_length_gain": float(shuf_ev["eval_l16"] - shuf_ev["eval_l64"]),
    }

    if run_rowshuffle:
        sl_rs = FrozenCompilerSlice(
            pure_lm, 0, len(pure_lm.layers), compute_dtype=compute_dtype, zero_mlp=True, mode="row_shuffle"
        ).to(device)
        _, rs_ev = _fit_and_eval_adapter(
            sl_rs, c1a_task, device=device, train_steps=train_steps, batch_size=batch_size,
            lr=1e-2, pre_readout_rmsnorm=True, seed=17509, dry=dry,
        )
        rec["rowshuffle_c1a_l64"] = float(rs_ev["eval_l64"])
        del sl_rs

    if run_feynman_stitch:
        d_fv2 = 64 if dry else 512
        fv2_op = build_feynman_v2_operator(
            d_model=d_fv2, n_heads=8, head_dim=d_fv2 // 8, n_layers=4, compute_dtype=compute_dtype
        ).to(device)
        fv2_mod, _ = _fit_and_eval_adapter(
            fv2_op, c1a_task, device=device, train_steps=train_steps, batch_size=batch_size,
            lr=1e-2, pre_readout_rmsnorm=False, seed=17511, dry=dry,
        )
        hprobe = probe_heads_with_entropy(
            sl, device=device, batch_size=4 if dry else 16, repeat_len=8 if dry else 24,
        )
        sp_m = int(select_airtight_split(tag, hprobe, sl.layer_indices)["split_local"])
        st = evaluate_airtight_stitch(
            fv2_mod,
            c1a_mod,
            c1a_task,
            1,
            sp_m,
            cal_length=8 if dry else 16,
            test_length=16 if dry else 64,
            n_cal=16 if dry else 256,
            n_test=16 if dry else 256,
            n_perm=10 if dry else 50,
            device=device,
            batch_size=8 if dry else batch_size,
        )
        rec["feynman_v2_stitch_c1a"] = {
            "split_model": sp_m,
            "intact_fv2": float(st["intact_a"]),
            "intact_model": float(st["intact_b"]),
            "fv2_to_model_proc": st["a_to_b"]["procrustes"],
            "model_to_fv2_proc": st["b_to_a"]["procrustes"],
            "fv2_to_model_ridge": st["a_to_b"]["ridge"],
            "model_to_fv2_ridge": st["b_to_a"]["ridge"],
        }
        del fv2_op, fv2_mod

    del sl, c1a_mod, pure_lm
    _cleanup_mem()
    return rec


def train_and_eval_variant(
    variant: str,
    seed: int,
    *,
    cfg: CompilerConfig,
    train_sampler: MemmapBatchSampler,
    val_sampler: MemmapBatchSampler,
    out_dir: Path,
    s3_sync_prefix: str | None,
    device: torch.device,
    compute_dtype: torch.dtype,
    batch_size: int,
    grad_accum: int,
    total_steps: int,
    ckpt_steps: dict[int, int],
    eval_train_steps: int,
    eval_p2_steps: int,
    eval_batch_size: int,
    engram_table_size: int,
    dry: bool,
    resume: bool,
    t_start: float,
    max_minutes: float,
    c1a_task: InContextLinearRegressionTask | None = None,
    c2_task: InContextLDSTask | None = None,
    p2_shuf: ShuffledHaarLorenz63Task | None = None,
    p2_shuf_eval: ShuffledHaarLorenz63Task | None = None,
) -> dict[str, Any]:
    run_id = f"{variant}_s{seed}"
    run_json = out_dir / "runs" / f"{run_id}.json"
    if resume and is_valid_json(run_json):
        print(f"[Exp17E] Skipping completed {run_id} (--resume)", flush=True)
        return json.loads(run_json.read_text(encoding="utf-8"))

    if max_minutes > 0 and (time.time() - t_start) / 60.0 >= max_minutes:
        raise TimeoutError(f"Watchdog {max_minutes:.1f}m reached before {run_id}")

    print(f"[Exp17E] === Starting {run_id} (steps={total_steps}, dtype={compute_dtype}) ===", flush=True)
    model = EngramMoECompilerLM(
        cfg,
        variant=variant,
        n_experts=4 if dry else 8,
        top_k=2,
        engram_layer=1 if dry else 2,
        engram_table_size=127 if dry else engram_table_size,
        engram_heads_per_order=2 if dry else 4,
        engram_head_dim=8 if dry else 32,
        init_seed=seed,
    ).to(device)

    decay_p = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
    nodecay_p = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
    opt = torch.optim.AdamW(
        [{"params": decay_p, "weight_decay": 0.1}, {"params": nodecay_p, "weight_decay": 0.0}],
        lr=6e-4,
        betas=(0.9, 0.95),
    )

    step_to_m = {int(st): int(tm) for tm, st in ckpt_steps.items()}
    tokens_per_step = int(batch_size) * int(grad_accum) * int(cfg.max_seq_len)
    use_amp = device.type == "cuda" and compute_dtype in (torch.bfloat16, torch.float16)
    use_scaler = device.type == "cuda" and compute_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    ckpts_out: list[dict[str, Any]] = []
    max_step = max(step_to_m.keys()) if step_to_m else total_steps
    t0 = time.time()

    model.train()
    for step in range(1, int(total_steps) + 1):
        cur_lr = _lr_at_step(step, 6e-4, 6e-5, warmup_steps=max(1, min(150, total_steps // 10)), total_steps=total_steps)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        opt.zero_grad(set_to_none=True)
        accum_loss = 0.0
        for micro in range(int(grad_accum)):
            micro_idx = (step - 1) * int(grad_accum) + micro
            x_c, y_c = train_sampler.sample_batch(batch_size, step_idx=micro_idx)
            x, y = x_c.to(device, non_blocking=True), y_c.to(device, non_blocking=True)
            ctx = torch.amp.autocast(device_type="cuda", dtype=compute_dtype) if use_amp else contextlib.nullcontext()
            with ctx:
                logits = model(x)
            ce = F.cross_entropy(logits.float().reshape(-1, cfg.vocab_size), y.reshape(-1))
            aux = model.collect_aux_loss(device)
            loss = ce + 0.01 * aux
            if use_scaler:
                scaler.scale(loss / float(grad_accum)).backward()
            else:
                (loss / float(grad_accum)).backward()
            accum_loss += float(ce.item()) / float(grad_accum)

        if use_scaler:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        if step == 1 or step % 200 == 0 or step == total_steps:
            dt = max(time.time() - t0, 1e-6)
            tps = (step * tokens_per_step) / dt
            print(
                f"[Exp17E {run_id}] step {step}/{total_steps} tok={(step*tokens_per_step)/1e6:.2f}M "
                f"ce={accum_loss:.4f} lr={cur_lr:.2e} ({tps/1e3:.1f}k tok/s)",
                flush=True,
            )

        if step in step_to_m:
            tm = step_to_m[step]
            is_final = (step == max_step)
            print(f"[Exp17E {run_id}] Evaluating checkpoint {tm}M (final={is_final}) ...", flush=True)
            ev = evaluate_checkpoint_physics(
                model,
                val_sampler,
                tag=f"{run_id}_{tm}M",
                tokens_m=tm,
                device=device,
                compute_dtype=compute_dtype,
                train_steps=eval_train_steps,
                p2_train_steps=eval_p2_steps,
                batch_size=eval_batch_size,
                run_feynman_stitch=is_final,
                run_rowshuffle=is_final,
                dry=dry,
                c1a_task=c1a_task,
                c2_task=c2_task,
                p2_shuf=p2_shuf,
                p2_shuf_eval=p2_shuf_eval,
            )
            ev["train_ce_loss"] = float(accum_loss)
            ev["step"] = int(step)
            ckpts_out.append(ev)
            ckpt_item_path = out_dir / "items" / f"{run_id}_{tm}M.json"
            atomic_write_json(ckpt_item_path, strip_non_json(ev))
            sync_dir_to_s3(out_dir, s3_sync_prefix)
            model.train()

    run_payload = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "variant": variant,
        "seed": int(seed),
        "n_trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "n_total_params": sum(p.numel() for p in model.parameters()),
        "config": asdict(cfg),
        "elapsed_min": float((time.time() - t0) / 60.0),
        "checkpoints": ckpts_out,
    }
    atomic_write_json(run_json, strip_non_json(run_payload))
    sync_dir_to_s3(out_dir, s3_sync_prefix)
    del model, opt
    _cleanup_mem()
    return run_payload


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Exp 17E: DeepSeek Engram Attention Purification.")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--data-dir", default="/tmp/exp17e_english_data")
    p.add_argument("--variants", nargs="+", default=list(ARCH_VARIANTS))
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 101])
    p.add_argument("--s3-sync-prefix", default=None)
    p.add_argument("--device", default="auto")
    p.add_argument("--dtype", default="auto")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--total-steps", type=int, default=1526, help="1526 steps x 65536 tok = 100.0M tokens")
    p.add_argument("--eval-train-steps", type=int, default=1000)
    p.add_argument("--eval-p2-steps", type=int, default=600)
    p.add_argument("--eval-batch-size", type=int, default=32)
    p.add_argument("--engram-table-size", type=int, default=16381)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry", action="store_true")
    p.add_argument("--max-minutes", type=float, default=160.0)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    t_start = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = _resolve_device(args.device)
    compute_dtype = _resolve_dtype(args.dtype, device, args.dry)

    if args.resume and args.s3_sync_prefix:
        pull_dir_from_s3(args.s3_sync_prefix, out_dir)

    if args.dry:
        cfg = CompilerConfig(
            n_layers=4,
            hidden_size=32,
            n_heads=4,
            head_dim=8,
            ffn_size=64,
            vocab_size=300,
            max_seq_len=32,
            rope_theta=10000.0,
            tie_word_embeddings=True,
        )
        batch_size = 4
        grad_accum = 1
        total_steps = 4
        ckpt_steps = {1: 2, 2: 4}
        eval_steps = 4
        eval_p2_steps = 4
        eval_bs = 4
    else:
        cfg = CompilerConfig(
            n_layers=12,
            hidden_size=512,
            n_heads=8,
            head_dim=64,
            ffn_size=1376,
            vocab_size=4096,
            max_seq_len=512,
            rope_theta=10000.0,
            tie_word_embeddings=True,
        )
        batch_size = int(args.batch_size)
        grad_accum = int(args.grad_accum)
        total_steps = int(args.total_steps)
        # 10M (153), 30M (458), 100M (1526)
        ckpt_steps = {10: min(153, total_steps), 30: min(458, total_steps), 100: total_steps}
        eval_steps = int(args.eval_train_steps)
        eval_p2_steps = int(args.eval_p2_steps)
        eval_bs = int(args.eval_batch_size)

    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    target_train = max(batch_size * grad_accum * cfg.max_seq_len * (total_steps + 4), 20_000) if args.dry else 110_000_000
    target_val = max(cfg.max_seq_len * 32, 8_192) if args.dry else 2_000_000
    data_meta = prepare_english_memmap(
        data_dir,
        target_train_tokens=target_train,
        target_val_tokens=target_val,
        vocab_size=cfg.vocab_size,
        dry=args.dry,
        synthetic_fallback=args.dry,
        seed=42,
    )
    if int(data_meta.get("vocab_size", 0)) > cfg.vocab_size:
        cfg.vocab_size = int(data_meta["vocab_size"])

    # Pre-build physics tasks once with GPU-pooled RK4 trajectories (train/eval disjoint seeds!)
    c1a_task = InContextLinearRegressionTask(d=4 if args.dry else 8, noise_std=0.1)
    c2_task = InContextLDSTask(d=2 if args.dry else 4)
    p2_shuf = ShuffledHaarLorenz63Task(
        pool_size=32 if args.dry else 2048,
        pool_length=16 if args.dry else 64,
        pool_seed=17501,
        pool_device=str(device),
    )
    p2_shuf_eval = ShuffledHaarLorenz63Task(
        pool_size=32 if args.dry else 512,
        pool_length=16 if args.dry else 64,
        pool_seed=17599,
        pool_device=str(device),
    )

    runs: list[dict[str, Any]] = []
    for seed in args.seeds:
        for variant in args.variants:
            train_sampler = MemmapBatchSampler(data_meta["train_path"], cfg.max_seq_len, seed=seed + 101)
            val_sampler = MemmapBatchSampler(data_meta["val_path"], cfg.max_seq_len, seed=seed + 202)
            r = train_and_eval_variant(
                variant,
                int(seed),
                cfg=cfg,
                train_sampler=train_sampler,
                val_sampler=val_sampler,
                out_dir=out_dir,
                s3_sync_prefix=args.s3_sync_prefix,
                device=device,
                compute_dtype=compute_dtype,
                batch_size=batch_size,
                grad_accum=grad_accum,
                total_steps=total_steps,
                ckpt_steps=ckpt_steps,
                eval_train_steps=eval_steps,
                eval_p2_steps=eval_p2_steps,
                eval_batch_size=eval_bs,
                engram_table_size=int(args.engram_table_size),
                dry=args.dry,
                resume=args.resume,
                t_start=t_start,
                max_minutes=float(args.max_minutes),
                c1a_task=c1a_task,
                c2_task=c2_task,
                p2_shuf=p2_shuf,
                p2_shuf_eval=p2_shuf_eval,
            )
            runs.append(r)

    # Aggregate final checkpoint mean +/- std by variant
    agg: dict[str, dict[str, Any]] = {}
    for variant in args.variants:
        finals = [r["checkpoints"][-1] for r in runs if r["variant"] == variant and r["checkpoints"]]
        if not finals:
            continue
        entry: dict[str, Any] = {"n_seeds": len(finals)}
        for mk in ("phi_kcomp", "phi_platonic", "empirical_logit_rms", "c1a_l64", "c2_l64", "p2_shuf_l64"):
            vals = [float(x[mk]) for x in finals]
            entry[f"{mk}_mean"] = float(statistics.mean(vals))
            entry[f"{mk}_std"] = float(statistics.stdev(vals)) if len(vals) >= 2 else 0.0
        entry["intact_val_loss_mean"] = float(statistics.mean(x["lm_modes"]["intact_val_loss"] for x in finals))
        entry["attn_only_val_loss_mean"] = float(statistics.mean(x["lm_modes"]["attn_only_no_engram_val_loss"] for x in finals))
        if all("attn_plus_engram_zero_mlp_val_loss" in x["lm_modes"] for x in finals):
            entry["attn_plus_engram_zero_mlp_val_loss_mean"] = float(
                statistics.mean(x["lm_modes"]["attn_plus_engram_zero_mlp_val_loss"] for x in finals)
            )
        agg[variant] = entry

    summary = {
        "schema_version": SCHEMA_VERSION,
        "experiment": "exp17e_engram_purification",
        "dry": bool(args.dry),
        "variants": list(args.variants),
        "seeds": [int(s) for s in args.seeds],
        "aggregated_final": agg,
        "runs": runs,
    }
    atomic_write_json(out_dir / "summary.json", strip_non_json(summary))
    sync_dir_to_s3(out_dir, args.s3_sync_prefix)
    print(f"[Exp17E] ALL DONE in {(time.time() - t_start)/60.0:.2f} min", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
