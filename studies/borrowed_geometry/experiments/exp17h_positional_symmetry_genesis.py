"""Phase VIIb — Exp 17H: Confound-Free Causal Positional Symmetry Genesis Twin Study.

Closes the #1 scientific confound of open-weight positional comparisons (GPT-2/OPT vs
BLOOM vs Pythia/Qwen2.5) by holding architecture (12L, d=512, 8H SwiGLU RMSNorm),
corpus (100M FineWeb-Edu tokens, V=4096 BPE), optimizer/LR schedule (AdamW 6e-4->6e-5),
and step-0 Attention/MLP/Embedding weights **100% BIT-IDENTICAL**, varying ONLY the
positional symmetry mechanism across 4 arms (n=2 seeds: 42, 101):

  1. ``rope``        : SO(2) rotary relative phase in Q/K space (shift-equivariant, distance-agnostic)
  2. ``alibi``       : Press et al. linear relative logit bias -m_h*(i-j) (shift-equivariant, monotonic decay)
  3. ``abs_learned`` : Learned additive wpe at L0 (breaks shift-equivariance)
  4. ``nope``        : Zero explicit PE, causal mask only (tests implicit causal positional induction)

Evaluates at {10M, 30M, 100M} tokens:
  - Intact & 0%-MLP FineWeb-Edu val_loss / PPL (proving all 4 learn English cleanly)
  - Weight-space order parameters: Phi_K-comp, Phi_Platonic, Wang, Bento, beta_eff, empirical logit RMS
  - 0%-MLP physics: C1a (L16, L64), C2 (L16, L64), Shuffled-P2 (L16, L64, length gain),
    temperature sweep beta in {0.5, 1.0, 2.0, 4.0}, and RowShuffle null control
  - Causal PE interventions at 100M:
      * ``alibi``: native ALiBi vs ``zero_alibi_ctrl`` (stripping ALiBi slopes at eval)
      * ``abs_learned``: ``no_pe``, ``native_pe``, ``shuffled_pe``, ``keep_L0_1_mlp``, ``intact_all_mlp``
  - Full Cross-Symmetry Airtight Rigid Procrustes Matrix (O(d) x R_+, n_perm=50, C1a L16->L64) at 100M:
      * Each arm <-> 0-SGD Feynman v2
      * Direct Cross-PE Twin Stitches within each seed:
        ``rope <-> alibi``, ``rope <-> nope``, ``alibi <-> nope``, ``rope <-> abs_learned``

Designed 100% interruptible for cheapest Vast.ai SPOT: saves atomic per-run JSONs and
100M model checkpoints, syncs continuously to S3, and resumes cleanly on restart.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import gc
import hashlib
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
from studies.borrowed_geometry.lib.backbones import _apply_rope, _build_rope_from_positions
from studies.borrowed_geometry.lib.exp9_compiler import CompilerConfig, RMSNorm
from studies.borrowed_geometry.lib.exp15a_feynman_procrustes import build_feynman_v2_operator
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
    pull_dir_from_s3,
    strip_non_json,
    sync_dir_to_s3,
)
from studies.borrowed_geometry.lib.tasks import (
    InContextLDSTask,
    InContextLinearRegressionTask,
)


PE_VARIANTS: tuple[str, ...] = ("rope", "alibi", "abs_learned", "nope")


def _alibi_slopes(num_heads: int, device: torch.device) -> Tensor:
    """Exact Press et al. (2022) geometric ALiBi slopes in float32."""
    closest_pow2 = 2 ** math.floor(math.log2(num_heads))
    base = torch.tensor(2 ** (-(2 ** -(math.log2(closest_pow2) - 3))), dtype=torch.float32, device=device)
    powers = torch.arange(1, 1 + closest_pow2, dtype=torch.float32, device=device)
    slopes = torch.pow(base, powers)
    if closest_pow2 != num_heads:
        extra_base = torch.tensor(
            2 ** (-(2 ** -(math.log2(2 * closest_pow2) - 3))), dtype=torch.float32, device=device
        )
        num_rem = min(closest_pow2, num_heads - closest_pow2)
        extra_powers = torch.arange(1, 1 + 2 * num_rem, 2, dtype=torch.float32, device=device)
        slopes = torch.cat([slopes, torch.pow(extra_base, extra_powers)], dim=0)
    return slopes


def _build_alibi_causal_bias(num_heads: int, seq_len: int, device: torch.device) -> Tensor:
    """Return [1, H, T, T] fp32 additive bias = -m_h * (i - j) for j <= i, -inf for j > i."""
    slopes = _alibi_slopes(num_heads, device)
    idx = torch.arange(seq_len, dtype=torch.float32, device=device)
    rel = idx[:, None] - idx[None, :]  # i - j >= 0 on lower triangle
    bias = -slopes.view(1, num_heads, 1, 1) * rel.view(1, 1, seq_len, seq_len)
    future = torch.triu(torch.ones((seq_len, seq_len), dtype=torch.bool, device=device), diagonal=1)
    bias = bias.masked_fill(future.view(1, 1, seq_len, seq_len), float("-inf"))
    return bias


class _PEBlock(nn.Module):
    """Unified SwiGLU RMSNorm Transformer block supporting RoPE, ALiBi, Abs-PE, and NoPE.

    Compatible with ``extract_canonical_attn_layer`` (exposes ``norm1, q_proj, k_proj,
    v_proj, o_proj, pe_variant``) and PyTorch forward pre/post hooks for airtight stitching.
    """

    def __init__(self, cfg: CompilerConfig, pe_variant: str) -> None:
        super().__init__()
        self.hidden_size = int(cfg.hidden_size)
        self.n_heads = int(cfg.n_heads)
        self.head_dim = int(cfg.head_dim)
        self.pe_variant = str(pe_variant)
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
        h: Tensor,
        *,
        cos: Tensor | None = None,
        sin: Tensor | None = None,
        alibi_bias: Tensor | None = None,
        use_mlp: bool = True,
        attn_beta: float = 1.0,
        record_logit_rms: list[float] | None = None,
    ) -> Tensor:
        B, T, D = h.shape
        H = self.n_heads
        hd = self.head_dim
        h_n = self.norm1(h)
        q = self.q_proj(h_n).view(B, T, H, hd).transpose(1, 2)
        k = self.k_proj(h_n).view(B, T, H, hd).transpose(1, 2)
        v = self.v_proj(h_n).view(B, T, H, hd).transpose(1, 2)

        if cos is not None and sin is not None:
            q = _apply_rope(q, cos, sin)
            k = _apply_rope(k, cos, sin)

        if alibi_bias is not None or attn_beta != 1.0 or record_logit_rms is not None:
            scale = float(attn_beta) / math.sqrt(float(hd))
            scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) * scale
            if record_logit_rms is not None:
                tril = torch.tril(torch.ones((T, T), dtype=torch.bool, device=scores.device))
                valid = scores[:, :, tril]
                record_logit_rms.append(float(torch.sqrt((valid ** 2).mean()).item()))
            if alibi_bias is not None:
                scores = scores + alibi_bias
            else:
                future = torch.triu(torch.ones((T, T), dtype=torch.bool, device=scores.device), diagonal=1)
                scores = scores.masked_fill(future.view(1, 1, T, T), float("-inf"))
            probs = F.softmax(scores, dim=-1).to(dtype=v.dtype)
            ao = torch.matmul(probs, v)
        else:
            ao = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        ao = ao.transpose(1, 2).contiguous().view(B, T, D)
        h = h + self.o_proj(ao)
        if use_mlp:
            h_m = self.norm2(h)
            h = h + self.down_proj(F.silu(self.gate_proj(h_m)) * self.up_proj(h_m))
        return h


class PositionalSymmetryLM(nn.Module):
    """Confound-free 12L SwiGLU RMSNorm LM varying ONLY positional symmetry.

    All 4 PE variants share BIT-IDENTICAL step-0 ``embed_tokens``, Attention
    (``q/k/v/o_proj``, ``norm1``), and MLP (``gate/up/down_proj``, ``norm2``) weights!
    """

    def __init__(self, cfg: CompilerConfig, *, pe_variant: str, init_seed: int = 42) -> None:
        super().__init__()
        if pe_variant not in PE_VARIANTS:
            raise ValueError(f"Unknown pe_variant {pe_variant!r}; expected {PE_VARIANTS}")
        self.cfg = cfg
        self.pe_variant = str(pe_variant)
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.pos_emb: nn.Embedding | None = (
            nn.Embedding(cfg.max_seq_len, cfg.hidden_size) if self.pe_variant == "abs_learned" else None
        )
        self.layers = nn.ModuleList([_PEBlock(cfg, self.pe_variant) for _ in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

        # Twin-study bit-identical step-0 init across all 4 PE variants!
        attn_gen = torch.Generator(device="cpu").manual_seed(int(init_seed))
        ffn_gen = torch.Generator(device="cpu").manual_seed(int(init_seed) + 10007)
        pe_gen = torch.Generator(device="cpu").manual_seed(int(init_seed) + 20011)
        resid_scale = (2 * cfg.n_layers) ** -0.5
        with torch.no_grad():
            self.embed_tokens.weight.normal_(0.0, cfg.init_std, generator=attn_gen)
            for lyr in self.layers:
                lyr.norm1.weight.fill_(1.0)
                lyr.norm2.weight.fill_(1.0)
                lyr.q_proj.weight.normal_(0.0, cfg.init_std, generator=attn_gen)
                lyr.k_proj.weight.normal_(0.0, cfg.init_std, generator=attn_gen)
                lyr.v_proj.weight.normal_(0.0, cfg.init_std, generator=attn_gen)
                lyr.o_proj.weight.normal_(0.0, cfg.init_std, generator=attn_gen)
                lyr.o_proj.weight.mul_(resid_scale)

                lyr.gate_proj.weight.normal_(0.0, cfg.init_std, generator=ffn_gen)
                lyr.up_proj.weight.normal_(0.0, cfg.init_std, generator=ffn_gen)
                lyr.down_proj.weight.normal_(0.0, cfg.init_std, generator=ffn_gen)
                lyr.down_proj.weight.mul_(resid_scale)
            self.norm.weight.fill_(1.0)
            if self.pos_emb is not None:
                self.pos_emb.weight.normal_(0.0, cfg.init_std, generator=pe_gen)

    def forward(self, input_ids: Tensor, *, disable_mlps: bool = False) -> Tensor:
        B, T = input_ids.shape
        device = input_ids.device
        h = self.embed_tokens(input_ids)
        cos = sin = alibi_bias = None
        if self.pe_variant == "rope":
            pos = torch.arange(T, device=device).unsqueeze(0).expand(B, -1)
            cos, sin = _build_rope_from_positions(pos, self.cfg.head_dim, self.cfg.rope_theta)
        elif self.pe_variant == "alibi":
            alibi_bias = _build_alibi_causal_bias(self.cfg.n_heads, T, device)
        elif self.pe_variant == "abs_learned":
            assert self.pos_emb is not None
            pos = torch.arange(T, device=device).unsqueeze(0)
            h = h + self.pos_emb(pos).to(dtype=h.dtype)

        use_mlp = not disable_mlps
        for lyr in self.layers:
            h = lyr(h, cos=cos, sin=sin, alibi_bias=alibi_bias, use_mlp=use_mlp)
        return self.lm_head(self.norm(h))


class FrozenPESlice(nn.Module):
    """Frozen slice of a ``PositionalSymmetryLM`` for continuous physics & airtight stitching.

    Supports:
      - Exact PE intervention modes: ``rope``, ``alibi``, ``zero_alibi``, ``no_pe``,
        ``native_pe``, ``shuffled_pe``, ``nope``.
      - Arbitrary partial MLP retention via ``keep_mlp_layers`` (default empty = 0%-MLP).
      - Uniform QK inverse-temperature scaling ``attn_beta``.
      - Deterministic ``row_shuffle`` null control.
      - ``sub_slice(local_start, local_end)`` (never double-injects PE at midpoint!).
    """

    def __init__(
        self,
        layers: nn.ModuleList,
        cfg: CompilerConfig,
        layer_indices: Sequence[int],
        *,
        eval_pe_mode: str,
        keep_mlp_layers: set[int] | None = None,
        pe_table: Tensor | None = None,
        add_pe_at_entry: bool = True,
        attn_beta: float = 1.0,
        compute_dtype: torch.dtype = torch.float32,
        mode: str = "pretrained",
        shuffle_seed: int = 7,
    ) -> None:
        super().__init__()
        self.layers = layers
        self.cfg = cfg
        self.hidden_dim = int(cfg.hidden_size)
        self.num_heads = int(cfg.n_heads)
        self.head_dim = int(cfg.head_dim)
        self.layer_indices = [int(i) for i in layer_indices]
        self.eval_pe_mode = str(eval_pe_mode)
        self.keep_mlp_layers = set(int(i) for i in (keep_mlp_layers or ()))
        self.add_pe_at_entry = bool(add_pe_at_entry)
        self.attn_beta = float(attn_beta)
        self.compute_dtype = compute_dtype
        self.mode = str(mode)

        if pe_table is not None:
            self.register_buffer("pe_table", pe_table.detach().clone().to(dtype=compute_dtype))
        else:
            self.pe_table = None

        if mode == "row_shuffle":
            with torch.no_grad():
                for qname, mod in self.layers.named_modules():
                    if not isinstance(mod, nn.Linear):
                        continue
                    dig = hashlib.sha256(f"{shuffle_seed}::{qname}".encode()).digest()
                    gen = torch.Generator(device="cpu").manual_seed(int.from_bytes(dig[:8], "little") % (2**63 - 1))
                    perm = torch.randperm(mod.weight.shape[0], generator=gen).to(mod.weight.device)
                    mod.weight.data = mod.weight.data[perm].contiguous()

        self.layers.to(dtype=compute_dtype)
        for p in self.parameters():
            p.requires_grad_(False)
        super().train(False)

    @classmethod
    def from_lm(
        cls,
        lm: PositionalSymmetryLM,
        *,
        start: int = 0,
        end: int | None = None,
        eval_pe_mode: str | None = None,
        keep_mlp_layers: set[int] | None = None,
        attn_beta: float = 1.0,
        compute_dtype: torch.dtype = torch.float32,
        mode: str = "pretrained",
        shuffle_seed: int = 7,
    ) -> "FrozenPESlice":
        n_lyrs = len(lm.layers)
        e = (n_lyrs - 1) if end is None else int(end)
        idxs = list(range(int(start), e + 1))
        copied = nn.ModuleList([copy.deepcopy(lm.layers[i]) for i in idxs])
        pe_mode = eval_pe_mode or (
            "native_pe" if lm.pe_variant == "abs_learned" else lm.pe_variant
        )

        pe_table: Tensor | None = None
        if pe_mode in ("native_pe", "shuffled_pe"):
            if lm.pos_emb is None:
                raise ValueError(f"eval_pe_mode={pe_mode!r} requires abs_learned model with pos_emb")
            wpe = lm.pos_emb.weight.detach().float().cpu()
            wte = lm.embed_tokens.weight.detach().float().cpu()
            wpe_rms = float(torch.sqrt((wpe ** 2).mean()).clamp_min(1e-8).item())
            wte_rms = float(torch.sqrt((wte ** 2).mean()).clamp_min(1e-8).item())
            ratio = wpe_rms / wte_rms
            pe_table = (wpe / wpe_rms) * ratio
            if pe_mode == "shuffled_pe":
                gen = torch.Generator(device="cpu").manual_seed(17809)
                perm = torch.randperm(pe_table.shape[0], generator=gen)
                pe_table = pe_table[perm].contiguous()

        return cls(
            copied,
            lm.cfg,
            idxs,
            eval_pe_mode=pe_mode,
            keep_mlp_layers=keep_mlp_layers,
            pe_table=pe_table,
            add_pe_at_entry=(int(start) == 0 and pe_table is not None),
            attn_beta=attn_beta,
            compute_dtype=compute_dtype,
            mode=mode,
            shuffle_seed=shuffle_seed,
        )

    def train(self, mode: bool = True) -> "FrozenPESlice":
        return super().train(False)

    def sub_slice(self, local_start: int, local_end: int) -> "FrozenPESlice":
        ls, le = int(local_start), int(local_end)
        sub_layers = nn.ModuleList([self.layers[i] for i in range(ls, le + 1)])
        return FrozenPESlice(
            sub_layers,
            self.cfg,
            self.layer_indices[ls : le + 1],
            eval_pe_mode=self.eval_pe_mode,
            keep_mlp_layers=self.keep_mlp_layers,
            pe_table=self.pe_table,
            add_pe_at_entry=(ls == 0 and self.add_pe_at_entry),
            attn_beta=self.attn_beta,
            compute_dtype=self.compute_dtype,
            mode="pretrained",
        )

    def forward(
        self,
        x: Tensor,
        position_ids: Tensor | None = None,
        tap_local_indices: Sequence[int] | None = None,
    ) -> Tensor | tuple[Tensor, dict[int, Tensor]]:
        B, T, _ = x.shape
        device = x.device
        h = x.to(dtype=self.compute_dtype)
        if self.add_pe_at_entry and self.pe_table is not None:
            # Strictly causal per-token RMS scaling (NEVER averages over future sequence positions!)
            x_rms = torch.sqrt((h.float() ** 2).mean(dim=-1, keepdim=True)).clamp_min(1e-6)
            pe_slice = self.pe_table[:T].to(device=device, dtype=torch.float32).unsqueeze(0)
            h = (h.float() + pe_slice * x_rms).to(dtype=self.compute_dtype)

        cos = sin = alibi_bias = None
        if self.eval_pe_mode == "rope":
            pos = (
                position_ids.to(device=device)
                if position_ids is not None
                else torch.arange(T, device=device).unsqueeze(0).expand(B, -1)
            )
            cos, sin = _build_rope_from_positions(pos, self.head_dim, self.cfg.rope_theta)
        elif self.eval_pe_mode == "alibi":
            alibi_bias = _build_alibi_causal_bias(self.num_heads, T, device)

        tap_set = {int(i) for i in tap_local_indices} if tap_local_indices is not None else None
        taps: dict[int, Tensor] = {}
        for local_i, lyr in enumerate(self.layers):
            orig_i = self.layer_indices[local_i]
            h = lyr(
                h,
                cos=cos,
                sin=sin,
                alibi_bias=alibi_bias,
                use_mlp=(orig_i in self.keep_mlp_layers),
                attn_beta=self.attn_beta,
            )
            if tap_set is not None and local_i in tap_set:
                taps[local_i] = h
        if tap_set is not None:
            return h, taps
        return h

    @torch.no_grad()
    def measure_logit_rms(self, device: torch.device, batch_size: int = 8, seq_len: int = 64) -> float:
        gen = torch.Generator(device="cpu").manual_seed(17811)
        x = torch.randn((batch_size, seq_len, self.hidden_dim), generator=gen).to(device=device, dtype=self.compute_dtype)
        h = x
        if self.add_pe_at_entry and self.pe_table is not None:
            x_rms = torch.sqrt((h.float() ** 2).mean(dim=-1, keepdim=True)).clamp_min(1e-6)
            h = (h.float() + self.pe_table[:seq_len].to(device=device, dtype=torch.float32).unsqueeze(0) * x_rms).to(
                dtype=self.compute_dtype
            )
        cos = sin = alibi_bias = None
        if self.eval_pe_mode == "rope":
            pos = torch.arange(seq_len, device=device).unsqueeze(0).expand(batch_size, -1)
            cos, sin = _build_rope_from_positions(pos, self.head_dim, self.cfg.rope_theta)
        elif self.eval_pe_mode == "alibi":
            alibi_bias = _build_alibi_causal_bias(self.num_heads, seq_len, device)
        vals: list[float] = []
        for local_i, lyr in enumerate(self.layers):
            orig_i = self.layer_indices[local_i]
            h = lyr(
                h,
                cos=cos,
                sin=sin,
                alibi_bias=alibi_bias,
                use_mlp=(orig_i in self.keep_mlp_layers),
                attn_beta=self.attn_beta,
                record_logit_rms=vals,
            )
        return float(statistics.mean(vals)) if vals else 0.0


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
def eval_lm_ppl(
    model: PositionalSymmetryLM,
    val_sampler: MemmapBatchSampler,
    *,
    device: torch.device,
    dtype: torch.dtype,
    batch_size: int = 16,
    n_batches: int = 16,
    seed: int = 99991,
) -> dict[str, float]:
    was_training = model.training
    model.eval()
    amp_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=dtype)
        if device.type == "cuda" and dtype in (torch.bfloat16, torch.float16)
        else contextlib.nullcontext()
    )
    out: dict[str, float] = {}
    try:
        for mname, d_mlp in (("intact", False), ("attn_only", True)):
            tot = 0.0
            for bi in range(n_batches):
                x_c, y_c = val_sampler.sample_batch(batch_size, step_idx=seed + bi)
                x, y = x_c.to(device), y_c.to(device)
                with amp_ctx:
                    logits = model(x, disable_mlps=d_mlp)
                loss = F.cross_entropy(logits.float().reshape(-1, model.cfg.vocab_size), y.reshape(-1))
                tot += float(loss.item())
            mean_loss = tot / max(n_batches, 1)
            out[f"{mname}_val_loss"] = float(mean_loss)
            out[f"{mname}_ppl"] = float(math.exp(min(mean_loss, 20.0)))
    finally:
        if was_training:
            model.train()
    return out


def _eval_slice_suite(
    sl: FrozenPESlice,
    *,
    c1a_task: InContextLinearRegressionTask,
    c2_task: InContextLDSTask,
    p2_shuf: ShuffledHaarLorenz63Task,
    p2_shuf_eval: ShuffledHaarLorenz63Task,
    device: torch.device,
    train_steps: int,
    p2_steps: int,
    batch_size: int,
    seed_base: int,
    dry: bool,
) -> tuple[nn.Module, dict[str, float]]:
    c1a_mod, c1a_ev = _fit_and_eval_adapter(
        sl, c1a_task, device=device, train_steps=train_steps, batch_size=batch_size,
        lr=1e-2, pre_readout_rmsnorm=True, seed=seed_base, dry=dry,
    )
    _, c2_ev = _fit_and_eval_adapter(
        sl, c2_task, device=device, train_steps=train_steps, batch_size=batch_size,
        lr=1e-2, pre_readout_rmsnorm=True, seed=seed_base + 1, dry=dry,
    )
    _, p2_ev = _fit_and_eval_adapter(
        sl, p2_shuf, eval_task=p2_shuf_eval, device=device,
        train_steps=min(train_steps, p2_steps), batch_size=batch_size,
        lr=1e-2, pre_readout_rmsnorm=True, seed=seed_base + 2, dry=dry,
    )
    return c1a_mod, {
        "c1a_l16": float(c1a_ev["eval_l16"]),
        "c1a_l64": float(c1a_ev["eval_l64"]),
        "c2_l16": float(c2_ev["eval_l16"]),
        "c2_l64": float(c2_ev["eval_l64"]),
        "p2_shuf_l16": float(p2_ev["eval_l16"]),
        "p2_shuf_l64": float(p2_ev["eval_l64"]),
        "p2_shuf_length_gain": float(p2_ev["eval_l16"] - p2_ev["eval_l64"]),
    }


def evaluate_pe_checkpoint(
    model: PositionalSymmetryLM,
    val_sampler: MemmapBatchSampler,
    *,
    tag: str,
    tokens_m: int,
    is_final: bool,
    device: torch.device,
    compute_dtype: torch.dtype,
    train_steps: int,
    p2_steps: int,
    batch_size: int,
    dry: bool,
    c1a_task: InContextLinearRegressionTask,
    c2_task: InContextLDSTask,
    p2_shuf: ShuffledHaarLorenz63Task,
    p2_shuf_eval: ShuffledHaarLorenz63Task,
) -> dict[str, Any]:
    model.eval()
    lm_ppl = eval_lm_ppl(
        model, val_sampler, device=device, dtype=compute_dtype,
        batch_size=4 if dry else 16, n_batches=2 if dry else 16,
    )
    embed_pos = model.pos_emb.weight.detach().cpu() if model.pos_emb is not None else None
    phi_res = compute_phi_platonic_and_beta_eff(model, l_ref=64, embed_positions=embed_pos)

    primary_mode = "native_pe" if model.pe_variant == "abs_learned" else model.pe_variant
    sl = FrozenPESlice.from_lm(model, eval_pe_mode=primary_mode, compute_dtype=compute_dtype).to(device)
    emp_rms = sl.measure_logit_rms(device=device, batch_size=4 if dry else 16, seq_len=32 if dry else 64)

    c1a_mod, primary_metrics = _eval_slice_suite(
        sl,
        c1a_task=c1a_task,
        c2_task=c2_task,
        p2_shuf=p2_shuf,
        p2_shuf_eval=p2_shuf_eval,
        device=device,
        train_steps=train_steps,
        p2_steps=p2_steps,
        batch_size=batch_size,
        seed_base=17801,
        dry=dry,
    )

    rec: dict[str, Any] = {
        "tag": tag,
        "pe_variant": model.pe_variant,
        "primary_eval_mode": primary_mode,
        "tokens_m": int(tokens_m),
        "lm_ppl": lm_ppl,
        "phi_kcomp": float(phi_res["phi_kcomp"]),
        "phi_platonic": float(phi_res["phi_platonic"]),
        "phi_wang_unsigned": float(phi_res["phi_wang_unsigned"]),
        "phi_bento_single_head": float(phi_res["phi_bento_single_head"]),
        "p_prev_max": float(phi_res["p_prev_max"]),
        "beta_eff": float(phi_res["beta_eff"]),
        "empirical_logit_rms": float(emp_rms),
        **primary_metrics,
    }

    if is_final:
        # 1. Temperature beta sweep on 0%-MLP C1a
        betas = (0.5, 2.0) if dry else (0.5, 1.0, 2.0, 4.0)
        beta_sweep: dict[str, float] = {"1.0": float(primary_metrics["c1a_l64"])}
        for b in betas:
            if abs(b - 1.0) < 1e-6:
                continue
            sl_b = FrozenPESlice.from_lm(model, eval_pe_mode=primary_mode, attn_beta=b, compute_dtype=compute_dtype).to(device)
            _, b_ev = _fit_and_eval_adapter(
                sl_b, c1a_task, device=device, train_steps=train_steps, batch_size=batch_size,
                lr=1e-2, pre_readout_rmsnorm=True, seed=17820, dry=dry,
            )
            beta_sweep[f"{b}"] = float(b_ev["eval_l64"])
            del sl_b
        rec["c1a_beta_sweep"] = beta_sweep

        # 2. RowShuffle null control
        sl_rs = FrozenPESlice.from_lm(
            model, eval_pe_mode=primary_mode, compute_dtype=compute_dtype, mode="row_shuffle"
        ).to(device)
        _, rs_ev = _fit_and_eval_adapter(
            sl_rs, c1a_task, device=device, train_steps=train_steps, batch_size=batch_size,
            lr=1e-2, pre_readout_rmsnorm=True, seed=17829, dry=dry,
        )
        rec["rowshuffle_c1a_l64"] = float(rs_ev["eval_l64"])
        del sl_rs

        # 3. Variant-specific causal positional & early-MLP interventions
        interventions: dict[str, Any] = {}
        if model.pe_variant == "alibi":
            sl_z = FrozenPESlice.from_lm(model, eval_pe_mode="zero_alibi", compute_dtype=compute_dtype).to(device)
            _, z_m = _eval_slice_suite(
                sl_z, c1a_task=c1a_task, c2_task=c2_task, p2_shuf=p2_shuf, p2_shuf_eval=p2_shuf_eval,
                device=device, train_steps=train_steps, p2_steps=p2_steps, batch_size=batch_size,
                seed_base=17831, dry=dry,
            )
            interventions["zero_alibi_ctrl"] = z_m
            del sl_z
        elif model.pe_variant == "abs_learned":
            n_lyrs = len(model.layers)
            abs_modes = [
                ("no_pe", "no_pe", set()),
                ("shuffled_pe", "shuffled_pe", set()),
                ("keep_L0_1_mlp", "native_pe", {0, 1}),
                ("intact_all_mlp", "native_pe", set(range(n_lyrs))),
            ]
            for iname, emode, keep_set in abs_modes:
                sl_i = FrozenPESlice.from_lm(
                    model, eval_pe_mode=emode, keep_mlp_layers=keep_set, compute_dtype=compute_dtype
                ).to(device)
                _, im = _eval_slice_suite(
                    sl_i, c1a_task=c1a_task, c2_task=c2_task, p2_shuf=p2_shuf, p2_shuf_eval=p2_shuf_eval,
                    device=device, train_steps=train_steps, p2_steps=p2_steps, batch_size=batch_size,
                    seed_base=17840, dry=dry,
                )
                interventions[iname] = im
                del sl_i
        rec["interventions"] = interventions

        # 4. Direct Zero-Ontology Airtight Rigid Procrustes vs 0-SGD Feynman v2
        d_fv2 = 64 if dry else 512
        fv2_op = build_feynman_v2_operator(
            d_model=d_fv2, n_heads=8, head_dim=d_fv2 // 8, n_layers=4, compute_dtype=compute_dtype
        ).to(device)
        fv2_mod, _ = _fit_and_eval_adapter(
            fv2_op, c1a_task, device=device, train_steps=train_steps, batch_size=batch_size,
            lr=1e-2, pre_readout_rmsnorm=False, seed=17851, dry=dry,
        )
        sp_m = max(1, (len(model.layers) // 2) - 1)
        st = evaluate_airtight_stitch(
            fv2_mod, c1a_mod, c1a_task, 1, sp_m,
            cal_length=8 if dry else 16, test_length=16 if dry else 64,
            n_cal=16 if dry else 256, n_test=16 if dry else 256,
            n_perm=10 if dry else 50, device=device, batch_size=8 if dry else batch_size,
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

    del sl, c1a_mod
    _cleanup_mem()
    return rec


def run_cross_pe_procrustes_matrix(
    seed: int,
    variants: Sequence[str],
    *,
    cfg: CompilerConfig,
    ckpt_dir: Path,
    out_dir: Path,
    s3_sync_prefix: str | None,
    c1a_task: InContextLinearRegressionTask,
    device: torch.device,
    compute_dtype: torch.dtype,
    train_steps: int,
    batch_size: int,
    dry: bool,
    resume: bool,
) -> dict[str, Any]:
    """Direct Cross-PE Twin Rigid Procrustes Matrix (e.g., rope <-> alibi, rope <-> nope)."""
    mat_path = out_dir / "cross_pe_stitch" / f"seed_{seed}.json"
    if resume and is_valid_json(mat_path):
        return json.loads(mat_path.read_text(encoding="utf-8"))

    # Load all trained 100M slices for this seed & fit C1a adapters once
    mods: dict[str, nn.Module] = {}
    for v in variants:
        cp = ckpt_dir / f"{v}_s{seed}_final.pt"
        if not cp.exists():
            continue
        lm = PositionalSymmetryLM(cfg, pe_variant=v, init_seed=seed)
        lm.load_state_dict(torch.load(cp, map_location="cpu", weights_only=True))
        lm.eval()
        pm = "native_pe" if v == "abs_learned" else v
        sl = FrozenPESlice.from_lm(lm, eval_pe_mode=pm, compute_dtype=compute_dtype).to(device)
        m, _ = _fit_and_eval_adapter(
            sl, c1a_task, device=device, train_steps=train_steps, batch_size=batch_size,
            lr=1e-2, pre_readout_rmsnorm=True, seed=17861, dry=dry,
        )
        mods[v] = m
        del lm

    sp = max(1, (cfg.n_layers // 2) - 1)
    pairs_out: dict[str, Any] = {}
    vlist = [v for v in variants if v in mods]
    for i in range(len(vlist)):
        for j in range(i + 1, len(vlist)):
            va, vb = vlist[i], vlist[j]
            st = evaluate_airtight_stitch(
                mods[va], mods[vb], c1a_task, sp, sp,
                cal_length=8 if dry else 16, test_length=16 if dry else 64,
                n_cal=16 if dry else 256, n_test=16 if dry else 256,
                n_perm=10 if dry else 50, device=device, batch_size=8 if dry else batch_size,
            )
            pairs_out[f"{va}__vs__{vb}"] = {
                "split_a": sp,
                "split_b": sp,
                "intact_a": float(st["intact_a"]),
                "intact_b": float(st["intact_b"]),
                "a_to_b_proc": st["a_to_b"]["procrustes"],
                "b_to_a_proc": st["b_to_a"]["procrustes"],
                "a_to_b_ridge": st["a_to_b"]["ridge"],
                "b_to_a_ridge": st["b_to_a"]["ridge"],
            }

    for m in mods.values():
        del m
    mods.clear()
    _cleanup_mem()

    payload = {"schema_version": SCHEMA_VERSION, "seed": int(seed), "pairs": pairs_out}
    atomic_write_json(mat_path, strip_non_json(payload))
    sync_dir_to_s3(out_dir, s3_sync_prefix)
    return payload


def train_and_eval_pe_variant(
    pe_variant: str,
    seed: int,
    *,
    cfg: CompilerConfig,
    train_sampler: MemmapBatchSampler,
    val_sampler: MemmapBatchSampler,
    out_dir: Path,
    ckpt_dir: Path,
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
    dry: bool,
    resume: bool,
    t_start: float,
    max_minutes: float,
    c1a_task: InContextLinearRegressionTask,
    c2_task: InContextLDSTask,
    p2_shuf: ShuffledHaarLorenz63Task,
    p2_shuf_eval: ShuffledHaarLorenz63Task,
) -> dict[str, Any]:
    run_id = f"{pe_variant}_s{seed}"
    run_json = out_dir / "runs" / f"{run_id}.json"
    final_ckpt = ckpt_dir / f"{run_id}_final.pt"
    if resume and is_valid_json(run_json) and final_ckpt.exists():
        print(f"[Exp17H] Skipping completed {run_id} (--resume)", flush=True)
        return json.loads(run_json.read_text(encoding="utf-8"))

    if max_minutes > 0 and (time.time() - t_start) / 60.0 >= max_minutes:
        raise TimeoutError(f"Watchdog {max_minutes:.1f}m reached before {run_id}")

    print(f"[Exp17H] === Training {run_id} (steps={total_steps}, dtype={compute_dtype}) ===", flush=True)
    model = PositionalSymmetryLM(cfg, pe_variant=pe_variant, init_seed=seed).to(device)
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
    resume_ckpt = ckpt_dir / f"{run_id}_resume.pt"
    start_step = 1
    if resume and resume_ckpt.is_file():
        st_dict = torch.load(resume_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(st_dict["model"])
        opt.load_state_dict(st_dict["opt"])
        start_step = int(st_dict["step"]) + 1
        ckpts_out = list(st_dict.get("ckpts_out", []))
        print(f"[Exp17H {run_id}] Resumed mid-run from step {start_step - 1}/{total_steps} ({len(ckpts_out)} ckpts done)", flush=True)
    t0 = time.time()

    model.train()
    for step in range(start_step, int(total_steps) + 1):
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
            if use_scaler:
                scaler.scale(ce / float(grad_accum)).backward()
            else:
                (ce / float(grad_accum)).backward()
            accum_loss += float(ce.item()) / float(grad_accum)

        if use_scaler:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        if step == 1 or step % 250 == 0 or step == total_steps:
            dt = max(time.time() - t0, 1e-6)
            tps = ((step - start_step + 1) * tokens_per_step) / dt
            print(
                f"[Exp17H {run_id}] step {step}/{total_steps} tok={(step*tokens_per_step)/1e6:.2f}M "
                f"ce={accum_loss:.4f} lr={cur_lr:.2e} ({tps/1e3:.1f}k tok/s)",
                flush=True,
            )

        if step in step_to_m:
            tm = step_to_m[step]
            is_final = (step == max_step)
            if is_final:
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, final_ckpt)
            print(f"[Exp17H {run_id}] Evaluating checkpoint {tm}M (final={is_final}) ...", flush=True)
            ev = evaluate_pe_checkpoint(
                model,
                val_sampler,
                tag=f"{run_id}_{tm}M",
                tokens_m=tm,
                is_final=is_final,
                device=device,
                compute_dtype=compute_dtype,
                train_steps=eval_train_steps,
                p2_steps=eval_p2_steps,
                batch_size=eval_batch_size,
                dry=dry,
                c1a_task=c1a_task,
                c2_task=c2_task,
                p2_shuf=p2_shuf,
                p2_shuf_eval=p2_shuf_eval,
            )
            ev["train_ce_loss"] = float(accum_loss)
            ev["step"] = int(step)
            ckpts_out.append(ev)
            atomic_write_json(out_dir / "items" / f"{run_id}_{tm}M.json", strip_non_json(ev))
            sync_dir_to_s3(out_dir, s3_sync_prefix)
            model.train()

        # SPOT-interruptible mid-run atomic checkpoint every 300 steps or eval checkpoint
        if (not dry) and step < total_steps and (step % 300 == 0 or step in step_to_m):
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            tmp_r = ckpt_dir / f"{run_id}_resume.pt.tmp"
            torch.save(
                {
                    "step": int(step),
                    "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "opt": opt.state_dict(),
                    "ckpts_out": ckpts_out,
                },
                tmp_r,
            )
            tmp_r.replace(resume_ckpt)

    if resume_ckpt.is_file():
        resume_ckpt.unlink(missing_ok=True)

    payload = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "pe_variant": pe_variant,
        "seed": int(seed),
        "n_trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "config": asdict(cfg),
        "elapsed_min": float((time.time() - t0) / 60.0),
        "checkpoints": ckpts_out,
    }
    atomic_write_json(run_json, strip_non_json(payload))
    sync_dir_to_s3(out_dir, s3_sync_prefix)
    del model, opt
    _cleanup_mem()
    return payload


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Exp 17H: Causal Positional Symmetry Genesis Twin Study.")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--ckpt-dir", default="/tmp/exp17h_ckpts")
    p.add_argument("--data-dir", default="/tmp/exp17h_english_data")
    p.add_argument("--variants", nargs="+", default=list(PE_VARIANTS))
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 101])
    p.add_argument("--s3-sync-prefix", default=None)
    p.add_argument("--device", default="auto")
    p.add_argument("--dtype", default="auto")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--total-steps", type=int, default=1526, help="1526 x 65536 = 100.0M tokens")
    p.add_argument("--eval-train-steps", type=int, default=1000)
    p.add_argument("--eval-p2-steps", type=int, default=500)
    p.add_argument("--eval-batch-size", type=int, default=32)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry", action="store_true")
    p.add_argument("--max-minutes", type=float, default=180.0)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    t_start = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    device = _resolve_device(args.device)
    compute_dtype = _resolve_dtype(args.dtype, device, args.dry)

    if args.resume and args.s3_sync_prefix:
        pull_dir_from_s3(args.s3_sync_prefix, out_dir)

    if args.dry:
        cfg = CompilerConfig(
            n_layers=4, hidden_size=32, n_heads=4, head_dim=8, ffn_size=64,
            vocab_size=300, max_seq_len=64, rope_theta=10000.0, tie_word_embeddings=True,
        )
        batch_size, grad_accum, total_steps = 4, 1, 4
        ckpt_steps = {1: 2, 2: 4}
        eval_steps, eval_p2_steps, eval_bs = 4, 4, 4
    else:
        cfg = CompilerConfig(
            n_layers=12, hidden_size=512, n_heads=8, head_dim=64, ffn_size=1376,
            vocab_size=4096, max_seq_len=512, rope_theta=10000.0, tie_word_embeddings=True,
        )
        batch_size, grad_accum, total_steps = int(args.batch_size), int(args.grad_accum), int(args.total_steps)
        ckpt_steps = {10: min(153, total_steps), 30: min(458, total_steps), 100: total_steps}
        eval_steps, eval_p2_steps, eval_bs = int(args.eval_train_steps), int(args.eval_p2_steps), int(args.eval_batch_size)

    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    target_train = max(batch_size * grad_accum * cfg.max_seq_len * (total_steps + 4), 20_000) if args.dry else 110_000_000
    target_val = max(cfg.max_seq_len * 32, 8_192) if args.dry else 2_000_000
    data_meta = prepare_english_memmap(
        data_dir, target_train_tokens=target_train, target_val_tokens=target_val,
        vocab_size=cfg.vocab_size, dry=args.dry, synthetic_fallback=args.dry, seed=42,
    )
    if int(data_meta.get("vocab_size", 0)) > cfg.vocab_size:
        cfg.vocab_size = int(data_meta["vocab_size"])

    c1a_task = InContextLinearRegressionTask(d=4 if args.dry else 8, noise_std=0.1)
    c2_task = InContextLDSTask(d=2 if args.dry else 4)
    p2_shuf = ShuffledHaarLorenz63Task(
        pool_size=32 if args.dry else 2048, pool_length=16 if args.dry else 64, pool_seed=17801, pool_device=str(device)
    )
    p2_shuf_eval = ShuffledHaarLorenz63Task(
        pool_size=32 if args.dry else 512, pool_length=16 if args.dry else 64, pool_seed=17899, pool_device=str(device)
    )

    runs: list[dict[str, Any]] = []
    cross_pe_matrices: list[dict[str, Any]] = []
    for seed in args.seeds:
        for variant in args.variants:
            train_sampler = MemmapBatchSampler(data_meta["train_path"], cfg.max_seq_len, seed=int(seed) + 101)
            val_sampler = MemmapBatchSampler(data_meta["val_path"], cfg.max_seq_len, seed=int(seed) + 202)
            r = train_and_eval_pe_variant(
                variant,
                int(seed),
                cfg=cfg,
                train_sampler=train_sampler,
                val_sampler=val_sampler,
                out_dir=out_dir,
                ckpt_dir=ckpt_dir,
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

        mat = run_cross_pe_procrustes_matrix(
            int(seed), args.variants,
            cfg=cfg, ckpt_dir=ckpt_dir, out_dir=out_dir, s3_sync_prefix=args.s3_sync_prefix,
            c1a_task=c1a_task, device=device, compute_dtype=compute_dtype,
            train_steps=eval_steps, batch_size=eval_bs, dry=args.dry, resume=args.resume,
        )
        cross_pe_matrices.append(mat)

    agg: dict[str, dict[str, Any]] = {}
    for v in args.variants:
        finals = [r["checkpoints"][-1] for r in runs if r["pe_variant"] == v and r["checkpoints"]]
        if not finals:
            continue
        entry: dict[str, Any] = {"n_seeds": len(finals)}
        for mk in ("phi_kcomp", "phi_platonic", "p_prev_max", "empirical_logit_rms", "c1a_l64", "c2_l64", "p2_shuf_l64"):
            vals = [float(x[mk]) for x in finals]
            entry[f"{mk}_mean"] = float(statistics.mean(vals))
            entry[f"{mk}_std"] = float(statistics.stdev(vals)) if len(vals) >= 2 else 0.0
        entry["intact_ppl_mean"] = float(statistics.mean(x["lm_ppl"]["intact_ppl"] for x in finals))
        entry["attn_only_ppl_mean"] = float(statistics.mean(x["lm_ppl"]["attn_only_ppl"] for x in finals))
        agg[v] = entry

    summary = {
        "schema_version": SCHEMA_VERSION,
        "experiment": "exp17h_positional_symmetry_genesis",
        "dry": bool(args.dry),
        "variants": list(args.variants),
        "seeds": [int(s) for s in args.seeds],
        "aggregated_final": agg,
        "cross_pe_matrices": cross_pe_matrices,
        "runs": runs,
    }
    atomic_write_json(out_dir / "summary.json", strip_non_json(summary))
    sync_dir_to_s3(out_dir, args.s3_sync_prefix)
    print(f"[Exp17H] ALL DONE in {(time.time() - t_start)/60.0:.2f} min", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
