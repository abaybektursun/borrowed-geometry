"""Phase XV — Exp 17S: Engram Attention Purification — Controlled 100M-Token
From-Scratch Genesis Bridging DeepSeek-AI Engram (2601.07372) & Our Exp 14A/15C/16B Law.

Trains 4 strictly data-identical 100M-token FineWeb-Edu 12L d=512 RoPE Transformers
from scratch (n=2 seeds: 42, 101) — holding corpus, V=4096 BPE tokenizer, optimizer,
depth, and Attention weights 100% identical:

  1. ``dense_baseline``       Standard 12L Dense RoPE Transformer
  2. ``engram_L2``            DeepSeek-style Layer-2 O(1) Multi-Head Hashed Bigram+Trigram
                              Lookup Table + Context-Aware Sigmoid Gate + Causal Conv1d
  3. ``engram_L2_L6``         Dual-site DeepSeek Engram at Layer 2 + Layer 6
  4. ``engram_L2_unigram_null`` Exact capacity/FLOP-matched Layer-2 Unigram-only lookup
                              table + identical gate + conv1d (ZERO multi-token N-gram ROM!)

Evaluates:
  (A) Training trajectory across 10M -> 25M -> 50M -> 100M tokens: intact PPL,
      no-Engram PPL, 0%-MLP+0%-Engram PPL, Early-MLP (L0..L2) deletion PPL (Exp 15C
      Outer BPE Shell redundancy test!), and bare 0%-MLP C1a / C2 / Shuf-P2.
  (B) Depth-shift ("free effective depth") profile at 100M across bare 0%-MLP slices:
      L0..L3 (early), L0..L5 (first half), L6..L11 (second half), and L0..L11 (full).
  (C) Full Exp 17O coordinate-free Jacobian + kappa=1..100 + C1a/C2 shock + d=16 on
      the bare 0%-MLP+0%-Engram RoPE Attention crystal.
  (D) Airtight mid-stream cross-universe stitching directly into 0-SGD Feynman v2.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from studies.borrowed_geometry.experiments.exp17a_physics_closure import (
    _fit_and_eval_adapter,
    _resolve_device,
    _resolve_dtype,
)
from studies.borrowed_geometry.experiments.exp17h_positional_symmetry_genesis import (
    FrozenPESlice,
    _PEBlock,
)
from studies.borrowed_geometry.experiments.exp17o_operator_identification import (
    ANALYTICAL_ALGOS,
    _predict_transfer_model,
    analyze_jacobian_physics,
    compute_shock_metrics,
    eval_analytical_c1a,
    eval_analytical_lds,
    extract_neural_c1a_preds_and_jacobian,
    sample_anisotropic_c1a,
    sample_shock_c1a,
    sample_shock_c2_lds,
    tune_analytical_hparams,
)
from studies.borrowed_geometry.lib.backbones import _build_rope_from_positions
from studies.borrowed_geometry.lib.exp9_compiler import CompilerConfig, RMSNorm
from studies.borrowed_geometry.lib.exp15a_feynman_procrustes import (
    build_feynman_v2_operator,
)
from studies.borrowed_geometry.lib.exp16a_genesis import (
    MemmapBatchSampler,
    prepare_english_memmap,
)
from studies.borrowed_geometry.lib.exp17_schema import SCHEMA_VERSION, atomic_write_json
from studies.borrowed_geometry.lib.exp17a_physics import (
    ShuffledHaarLorenz63Task,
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


ENGRAM_ARMS: tuple[str, ...] = (
    "dense_baseline",
    "engram_L2",
    "engram_L2_L6",
    "engram_L2_unigram_null",
    "engram_L2_noconv",
    "unigram_L2_noconv",
    "untied_baseline",
    "unigram_L2_nogate_noconv",
)


def _cleanup_mem() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# 1. Exact DeepSeek-AI Engram Module (2601.07372, Eqs. 1–6)
# ---------------------------------------------------------------------------


class DeepSeekEngramModule(nn.Module):
    """Strictly causal O(1) Multi-Head Hashed Bigram+Trigram Engram Module
    with context-aware RMSNorm dot-product sigmoid gating and depthwise causal Conv1d.

    When ``unigram_only=True`` (capacity/FLOP-matched causal null control), uses the
    EXACT same hash tables, projections, RMSNorms, and causal Conv1d, but hashes ONLY
    the current token ``x_t`` (zeroing ``x_{t-1}`` and ``x_{t-2}`` so multi-token BPE
    N-gram phrases cannot be offloaded).
    """

    def __init__(
        self,
        hidden_size: int,
        *,
        table_size: int = 32771,
        n_heads_per_order: int = 4,
        d_conv: int = 4,
        unigram_only: bool = False,
        use_conv1d: bool = True,
        use_gate: bool = True,
        seed: int = 17901,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.table_size = int(table_size)
        self.n_heads_per_order = int(n_heads_per_order)
        self.total_heads = 2 * self.n_heads_per_order  # 4 bigram + 4 trigram = 8 heads
        assert self.hidden_size % self.total_heads == 0, (
            f"hidden_size={self.hidden_size} must divide total_heads={self.total_heads}"
        )
        self.head_dim = self.hidden_size // self.total_heads
        self.d_conv = int(d_conv)
        self.unigram_only = bool(unigram_only)
        self.use_conv1d = bool(use_conv1d)
        self.use_gate = bool(use_gate)

        # Deterministic odd prime-like hash multipliers per head
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        primes = torch.randint(10007, 1000003, (self.total_heads, 4), generator=gen, dtype=torch.int64) * 2 + 1
        self.register_buffer("hash_mults", primes, persistent=True)

        # Separate O(1) lookup tables per head: total [total_heads, table_size, head_dim]
        self.tables = nn.ModuleList([
            nn.Embedding(self.table_size, self.head_dim) for _ in range(self.total_heads)
        ])
        self.w_k: nn.Linear | None = (
            nn.Linear(self.hidden_size, self.hidden_size, bias=False) if self.use_gate else None
        )
        self.w_v = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.norm_h: RMSNorm | None = RMSNorm(self.hidden_size) if self.use_gate else None
        self.norm_k: RMSNorm | None = RMSNorm(self.hidden_size) if self.use_gate else None
        self.norm_v = RMSNorm(self.hidden_size)
        self.conv1d: nn.Conv1d | None = (
            nn.Conv1d(
                self.hidden_size,
                self.hidden_size,
                kernel_size=self.d_conv,
                groups=self.hidden_size,
                padding=self.d_conv - 1,
                bias=True,
            )
            if self.use_conv1d
            else None
        )
        self._init_weights(seed)

    def _init_weights(self, seed: int) -> None:
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + 17)
        with torch.no_grad():
            for emb in self.tables:
                emb.weight.copy_(torch.empty_like(emb.weight).normal_(0.0, 0.02, generator=gen))
            if self.w_k is not None:
                self.w_k.weight.copy_(torch.empty_like(self.w_k.weight).normal_(0.0, 0.02, generator=gen))
            # Small value projection init so Engram starts near identity and grows cleanly
            self.w_v.weight.copy_(torch.empty_like(self.w_v.weight).normal_(0.0, 0.01, generator=gen))
            if self.conv1d is not None:
                self.conv1d.weight.copy_(torch.empty_like(self.conv1d.weight).normal_(0.0, 0.02, generator=gen))
                if self.conv1d.bias is not None:
                    self.conv1d.bias.zero_()

    def _hash_indices(self, input_ids: Tensor) -> list[Tensor]:
        """Compute strictly causal hash table indices ``[B, T]`` for all 8 heads."""
        x0 = input_ids.to(dtype=torch.int64)
        B, T = x0.shape
        if self.unigram_only:
            x1 = torch.zeros_like(x0)
            x2 = torch.zeros_like(x0)
        else:
            z1 = torch.zeros((B, 1), dtype=torch.int64, device=x0.device)
            x1 = torch.cat([z1, x0[:, :-1]], dim=1)
            if T >= 2:
                z2 = torch.zeros((B, 2), dtype=torch.int64, device=x0.device)
                x2 = torch.cat([z2, x0[:, :-2]], dim=1)
            else:
                x2 = torch.zeros_like(x0)

        M = int(self.table_size)
        idxs: list[Tensor] = []
        for hi in range(self.total_heads):
            a, b, c, d = self.hash_mults[hi]
            if hi < self.n_heads_per_order:
                # 2-gram hash (x_{t-1}, x_t)
                hv = ((x0 * a) ^ (x1 * b) + d).remainder(M)
            else:
                # 3-gram hash (x_{t-2}, x_{t-1}, x_t)
                hv = ((x0 * a) ^ (x1 * b) ^ (x2 * c) + d).remainder(M)
            idxs.append(hv)
        return idxs

    def forward(self, h: Tensor, input_ids: Tensor) -> tuple[Tensor, Tensor]:
        """Return ``(delta_h, mean_gate_alpha)`` where ``delta_h`` has shape ``[B, T, D]``."""
        B, T, D = h.shape
        idxs = self._hash_indices(input_ids)
        parts = [tbl(idx) for tbl, idx in zip(self.tables, idxs)]
        e = torch.cat(parts, dim=-1).to(dtype=h.dtype)  # [B, T, D]

        v = self.w_v(e)
        if self.use_gate:
            assert self.w_k is not None and self.norm_h is not None and self.norm_k is not None
            k = self.w_k(e)
            # Context-aware scalar gate per token: sigmoid(dot(RMSNorm(h), RMSNorm(k)) / sqrt(D))
            nh = self.norm_h(h).float()
            nk = self.norm_k(k).float()
            gate_logit = (nh * nk).sum(dim=-1, keepdim=True) / math.sqrt(float(D))
            alpha = torch.sigmoid(gate_logit).to(dtype=h.dtype)  # [B, T, 1]
            v_tilde = alpha * v
            alpha_mean = alpha.detach().float().mean()
        else:
            # Pure static, context-independent lookup (exact init-scale match: 0.5 = sigmoid(0))
            v_tilde = 0.5 * v
            alpha_mean = torch.tensor(0.5, device=h.device, dtype=torch.float32)

        # Strictly causal depthwise Conv1d + SiLU + residual skip (Eq. 5–6),
        # or strictly position-wise SiLU + residual skip when use_conv1d=False!
        if self.conv1d is not None:
            v_n = self.norm_v(v_tilde).transpose(1, 2)  # [B, D, T]
            c_out = self.conv1d(v_n)[:, :, :T].transpose(1, 2)
            delta = F.silu(c_out) + v_tilde
        else:
            delta = F.silu(self.norm_v(v_tilde)) + v_tilde
        return delta, alpha_mean


# ---------------------------------------------------------------------------
# 2. Controlled 12L RoPE Transformer With Optional Engram Sites
# ---------------------------------------------------------------------------


class EngramGenesisLM(nn.Module):
    """Controlled 12L d=512 RoPE LM supporting:
      - ``dense_baseline`` (no Engram)
      - ``engram_L2`` (Engram before Layer 2)
      - ``engram_L2_L6`` (Engram before Layer 2 and Layer 6)
      - ``engram_L2_unigram_null`` (Unigram-only Engram null before Layer 2)

    Note: All 4 arms share 100% identical Attention + MLP block structure & init seed!
    """

    def __init__(
        self,
        cfg: CompilerConfig,
        *,
        arm: str,
        table_size: int = 32771,
        init_seed: int = 42,
    ) -> None:
        super().__init__()
        if arm not in ENGRAM_ARMS:
            raise ValueError(f"Unknown arm {arm!r}; valid={ENGRAM_ARMS}")
        cfg_eff = copy.deepcopy(cfg)
        if arm == "untied_baseline":
            cfg_eff.tie_word_embeddings = False
        self.cfg = cfg_eff
        self.arm = str(arm)
        self.embed_tokens = nn.Embedding(cfg_eff.vocab_size, cfg_eff.hidden_size)
        self.layers = nn.ModuleList([_PEBlock(cfg_eff, pe_variant="rope") for _ in range(cfg_eff.n_layers)])
        self.norm = RMSNorm(cfg_eff.hidden_size, eps=cfg_eff.rms_norm_eps)
        self.lm_head = nn.Linear(cfg_eff.hidden_size, cfg_eff.vocab_size, bias=False)

        # Identical base-transformer initialization across ALL arms!
        self._init_base_weights(init_seed=init_seed)
        if cfg_eff.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

        # Attach Engram sites cleanly AFTER base weights so RNG state of Transformer is bit-identical!
        self.engrams = nn.ModuleDict()
        if arm == "engram_L2":
            self.engrams["2"] = DeepSeekEngramModule(
                cfg.hidden_size, table_size=table_size, unigram_only=False, seed=init_seed + 701
            )
        elif arm == "engram_L2_L6":
            s1 = min(2, cfg.n_layers - 1)
            s2 = min(6, cfg.n_layers - 1) if cfg.n_layers > 3 else min(3, cfg.n_layers - 1)
            self.engrams[str(s1)] = DeepSeekEngramModule(
                cfg.hidden_size, table_size=table_size, unigram_only=False, seed=init_seed + 701
            )
            if s2 != s1:
                self.engrams[str(s2)] = DeepSeekEngramModule(
                    cfg.hidden_size, table_size=table_size, unigram_only=False, seed=init_seed + 702
                )
        elif arm == "engram_L2_unigram_null":
            self.engrams["2"] = DeepSeekEngramModule(
                cfg.hidden_size, table_size=table_size, unigram_only=True, use_conv1d=True, seed=init_seed + 701
            )
        elif arm == "engram_L2_noconv":
            self.engrams["2"] = DeepSeekEngramModule(
                cfg.hidden_size, table_size=table_size, unigram_only=False, use_conv1d=False, seed=init_seed + 701
            )
        elif arm == "unigram_L2_noconv":
            self.engrams["2"] = DeepSeekEngramModule(
                cfg.hidden_size, table_size=table_size, unigram_only=True, use_conv1d=False, use_gate=True, seed=init_seed + 701
            )
        elif arm == "unigram_L2_nogate_noconv":
            self.engrams["2"] = DeepSeekEngramModule(
                cfg.hidden_size, table_size=table_size, unigram_only=True, use_conv1d=False, use_gate=False, seed=init_seed + 701
            )

    def _init_base_weights(self, init_seed: int) -> None:
        gen = torch.Generator(device="cpu").manual_seed(int(init_seed))
        resid_scale = (2 * self.cfg.n_layers) ** -0.5
        with torch.no_grad():
            self.embed_tokens.weight.copy_(
                torch.empty_like(self.embed_tokens.weight, device="cpu").normal_(0.0, self.cfg.init_std, generator=gen)
            )
            for blk in self.layers:
                for name, mod in blk.named_modules():
                    if isinstance(mod, nn.Linear):
                        w = torch.empty_like(mod.weight, device="cpu").normal_(0.0, self.cfg.init_std, generator=gen)
                        if name in ("o_proj", "down_proj"):
                            w.mul_(resid_scale)
                        mod.weight.copy_(w)
                    elif isinstance(mod, RMSNorm):
                        mod.weight.fill_(1.0)
            self.norm.weight.fill_(1.0)
            if not self.cfg.tie_word_embeddings:
                self.lm_head.weight.copy_(
                    torch.empty_like(self.lm_head.weight, device="cpu").normal_(0.0, self.cfg.init_std, generator=gen)
                )

    def forward(
        self,
        input_ids: Tensor,
        *,
        use_engram: bool = True,
        drop_mlp_layers: set[int] | None = None,
    ) -> Tensor:
        B, T = input_ids.shape
        device = input_ids.device
        h = self.embed_tokens(input_ids)
        pos = torch.arange(T, device=device, dtype=torch.long).unsqueeze(0).expand(B, -1)
        cos, sin = _build_rope_from_positions(pos, self.cfg.head_dim, self.cfg.rope_theta)
        cos, sin = cos.to(dtype=h.dtype), sin.to(dtype=h.dtype)

        last_alphas: list[float] = []
        for li, blk in enumerate(self.layers):
            if use_engram and str(li) in self.engrams:
                delta, alpha_m = self.engrams[str(li)](h, input_ids)
                h = h + delta
                last_alphas.append(float(alpha_m.item()))
            use_mlp = drop_mlp_layers is None or (li not in drop_mlp_layers)
            h = blk(h, cos=cos, sin=sin, use_mlp=use_mlp)
        self._last_engram_alphas = last_alphas
        return self.lm_head(self.norm(h))

    def extract_bare_0mlp_slice(self, layer_indices: Sequence[int], compute_dtype: torch.dtype) -> FrozenPESlice:
        """Delete 100% of MLPs AND 100% of Engram tables, returning a bare frozen 0%-MLP
        RoPE Attention slice of the requested layers (100% identical class across all 4 arms!).
        """
        idxs = [int(i) for i in layer_indices]
        sub_layers = nn.ModuleList([copy.deepcopy(self.layers[i]) for i in idxs])
        return FrozenPESlice(
            sub_layers,
            self.cfg,
            idxs,
            eval_pe_mode="rope",
            keep_mlp_layers=set(),
            compute_dtype=compute_dtype,
            mode="pretrained",
        )


@torch.no_grad()
def eval_engram_lm_ppls(
    model: EngramGenesisLM,
    val_sampler: MemmapBatchSampler,
    *,
    device: torch.device,
    dtype: torch.dtype,
    n_batches: int = 16,
    batch_size: int = 16,
) -> dict[str, float]:
    """Evaluate 4 mechanistic LM perplexities on identical validation batches:
      1. ``intact_ppl``         Full model (Attention + MLPs + Engram)
      2. ``no_engram_ppl``      Engram deleted (Attention + MLPs only)
      3. ``no_early_mlp_ppl``   L0..L2 MLPs deleted (tests Exp 15C Outer BPE Shell redundancy!)
      4. ``attn_only_ppl``      100% MLPs + 100% Engram deleted (bare 0%-MLP Attention!)
    """
    model.eval()
    use_amp = device.type == "cuda" and dtype in (torch.float16, torch.bfloat16)
    amp_ctx = (lambda: torch.amp.autocast("cuda", dtype=dtype)) if use_amp else contextlib.nullcontext
    n_l = len(model.layers)
    early_set = {i for i in range(min(3, n_l))}
    all_set = set(range(n_l))

    modes = {
        "intact": (True, None),
        "no_engram": (False, None),
        "no_early_mlp": (True, early_set),
        "attn_only": (False, all_set),
    }
    losses = {k: 0.0 for k in modes}
    alphas: list[float] = []
    for bi in range(n_batches):
        x, y = val_sampler.sample_batch(batch_size, 99000 + bi)
        x, y = x.to(device), y.to(device)
        for mk, (u_eng, drop_set) in modes.items():
            with amp_ctx():
                logits = model(x, use_engram=u_eng, drop_mlp_layers=drop_set)
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
            losses[mk] += float(loss.item())
            if mk == "intact" and getattr(model, "_last_engram_alphas", None):
                alphas.extend(model._last_engram_alphas)

    out: dict[str, float] = {}
    for mk, s in losses.items():
        avg_l = s / max(1, n_batches)
        out[f"{mk}_loss"] = round(avg_l, 5)
        out[f"{mk}_ppl"] = round(float(math.exp(min(avg_l, 20.0))), 3)
    out["engram_mean_gate_alpha"] = round(float(np.mean(alphas)), 5) if alphas else 0.0
    out["rom_quarantine_ratio"] = round(out["attn_only_ppl"] / max(out["intact_ppl"], 1e-6), 2)
    out["early_mlp_loss_delta"] = round(out["no_early_mlp_loss"] - out["intact_loss"], 5)
    return out


# ---------------------------------------------------------------------------
# 3. Full Checkpoint + Depth-Shift + Exp 17O + Feynman v2 Stitch Evaluator
# ---------------------------------------------------------------------------


def _fit_c1a_robust(
    sl: nn.Module,
    task: Any,
    *,
    device: torch.device,
    train_steps: int,
    batch_size: int,
    seed: int,
    dry: bool,
) -> tuple[nn.Module, dict[str, Any]]:
    """Fit C1a linear adapter with automatic saddle-escape retries (lr=3e-3 -> pre_rmsnorm=True)
    so shallow/purified basins NEVER false-report 0.974 due to lr=1e-2 Adam saddle stalls.
    """
    mod, ev = _fit_and_eval_adapter(
        sl, task, device=device, train_steps=train_steps, batch_size=batch_size,
        lr=1e-2, pre_readout_rmsnorm=False, seed=seed, dry=dry,
    )
    if not dry and float(ev["eval_l64"]) > 0.55:
        mod2, ev2 = _fit_and_eval_adapter(
            sl, task, device=device, train_steps=int(train_steps * 1.5), batch_size=batch_size,
            lr=3e-3, pre_readout_rmsnorm=False, seed=seed + 77, dry=dry,
        )
        if float(ev2["eval_l64"]) < float(ev["eval_l64"]):
            mod, ev = mod2, ev2
    if not dry and float(ev["eval_l64"]) > 0.65:
        mod3, ev3 = _fit_and_eval_adapter(
            sl, task, device=device, train_steps=int(train_steps * 1.5), batch_size=batch_size,
            lr=5e-3, pre_readout_rmsnorm=True, seed=seed + 151, dry=dry,
        )
        if float(ev3["eval_l64"]) < float(ev["eval_l64"]):
            mod, ev = mod3, ev3
    return mod, ev


def _eval_slice_quick_tasks(
    sl: nn.Module,
    *,
    c1a_task: Any,
    c2_task: Any,
    p2_train: Any,
    p2_eval: Any,
    device: torch.device,
    train_steps: int,
    p2_steps: int,
    batch_size: int,
    dry: bool,
) -> dict[str, float]:
    _, e1 = _fit_c1a_robust(
        sl, c1a_task, device=device, train_steps=train_steps, batch_size=batch_size,
        seed=17301, dry=dry,
    )
    _, e2 = _fit_and_eval_adapter(
        sl, c2_task, device=device, train_steps=train_steps, batch_size=batch_size,
        lr=1e-2, pre_readout_rmsnorm=False, seed=17311, dry=dry,
    )
    _, ep2 = _fit_and_eval_adapter(
        sl, p2_train, eval_task=p2_eval, device=device, train_steps=p2_steps, batch_size=batch_size,
        lr=1e-2, pre_readout_rmsnorm=False, seed=17321, dry=dry,
    )
    return {
        "c1a_l16": round(float(e1["eval_l16"]), 5),
        "c1a_l64": round(float(e1["eval_l64"]), 5),
        "c2_l16": round(float(e2["eval_l16"]), 5),
        "c2_l64": round(float(e2["eval_l64"]), 5),
        "p2_shuf_l16": round(float(ep2["eval_l16"]), 5),
        "p2_shuf_l64": round(float(ep2["eval_l64"]), 5),
    }


def _eval_full_17o_battery(
    sl: nn.Module,
    *,
    probes: dict[str, Any],
    device: torch.device,
    train_steps: int,
    batch_size: int,
    dry: bool,
) -> tuple[dict[str, Any], Tensor]:
    d_c1a = probes["d_c1a"]
    min_t_jac = probes["min_t_jac"]
    shock_t = probes["shock_t"]
    n_eval = probes["n_eval"]
    n_jac = probes["n_jac"]
    valid_tril = probes["valid_tril"]
    y_true_j = probes["y_true_j"]

    c1a_mod, c1a_ev = _fit_c1a_robust(
        sl, probes["c1a_task"], device=device, train_steps=train_steps, batch_size=batch_size,
        seed=17301, dry=dry,
    )
    p_j, jac_m = extract_neural_c1a_preds_and_jacobian(
        c1a_mod, probes["b_jac"], d=d_c1a, device=device, eps=0.02,
        eval_batch_size=min(32, max(8, batch_size)), jac_episodes=n_jac,
    )
    jac_stats = analyze_jacobian_physics(jac_m, probes["rls_jac_ref"], min_t=min_t_jac)
    jm_flat = jac_m[:, valid_tril].reshape(-1)
    jac_cos_vs_algos: dict[str, float] = {}
    for algo in ANALYTICAL_ALGOS:
        ja_flat = probes["algo_jacs"][algo][:, valid_tril].reshape(-1)
        c = float((jm_flat @ ja_flat) / (jm_flat.norm() * ja_flat.norm()).clamp_min(1e-12))
        jac_cos_vs_algos[algo] = round(c if math.isfinite(c) else 0.0, 5)

    k_mse: dict[str, float] = {}
    for kkey, (bk, _, yk, _) in probes["kappa_batches"].items():
        pk, _ = extract_neural_c1a_preds_and_jacobian(
            c1a_mod, bk, d=d_c1a, device=device, eps=0.02,
            eval_batch_size=min(32, max(8, batch_size)), jac_episodes=0,
        )
        k_mse[kkey] = round(float(((pk[:, min_t_jac:] - yk.squeeze(-1)[:, min_t_jac:]) ** 2).mean().item()), 5)

    p_sh_c1a, jac_sh_c1a = extract_neural_c1a_preds_and_jacobian(
        c1a_mod, probes["b_shock_c1a"], d=d_c1a, device=device, eps=0.02,
        eval_batch_size=min(32, max(8, batch_size)), jac_episodes=min(12, n_jac),
    )
    shock_c1a = compute_shock_metrics(p_sh_c1a, probes["ys_sh"].squeeze(-1), shock_step=shock_t, jac_shock=jac_sh_c1a)
    del c1a_mod

    c2_mod, _ = _fit_and_eval_adapter(
        sl, probes["c2_task"], device=device, train_steps=train_steps, batch_size=batch_size,
        lr=1e-2, pre_readout_rmsnorm=False, seed=17311, dry=dry,
    )
    c2_mod.eval()
    p_c2_chunks: list[Tensor] = []
    with torch.no_grad():
        for i in range(0, n_eval, max(8, batch_size)):
            out = _predict_transfer_model(c2_mod, probes["b_shock_c2"].inputs[i : i + max(8, batch_size)].to(device))
            p_c2_chunks.append(out[:, 1:, :].float().cpu())
    shock_c2 = compute_shock_metrics(torch.cat(p_c2_chunks, dim=0), probes["xtgt_c2_sh"], shock_step=shock_t)
    del c2_mod

    d16_task = InContextLinearRegressionTask(d=8 if dry else 16, noise_std=0.1)
    _, d16_ev = _fit_and_eval_adapter(
        sl, d16_task, device=device, train_steps=train_steps, batch_size=batch_size,
        lr=1e-2, pre_readout_rmsnorm=False, seed=17336, dry=dry,
    )

    return {
        "c1a_l64": round(float(c1a_ev["eval_l64"]), 5),
        "jacobian": jac_stats,
        "jac_cos_vs_algos": jac_cos_vs_algos,
        "kappa_mse": k_mse,
        "shock_c1a": shock_c1a,
        "shock_c2": shock_c2,
        "d16_l64": round(float(d16_ev["eval_l64"]), 5),
    }, jac_m


# ---------------------------------------------------------------------------
# 4. Main Training + Evaluation Loop
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Phase XV — Exp 17S: Engram Attention Purification")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, default=Path("/tmp/exp17s_shared_data"))
    p.add_argument("--arms", type=str, default=",".join(ENGRAM_ARMS))
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--dtype", type=str, default="auto")
    p.add_argument("--total-steps", type=int, default=1526)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--probe-train-steps", type=int, default=800)
    p.add_argument("--probe-p2-steps", type=int, default=500)
    p.add_argument("--probe-batch-size", type=int, default=16)
    p.add_argument("--table-size", type=int, default=32771)
    p.add_argument("--s3-sync-prefix", type=str, default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry", action="store_true")
    args = p.parse_args(argv)

    t0_all = time.time()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_dir = out_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    arrays_dir = out_dir / "probe_arrays"
    arrays_dir.mkdir(parents=True, exist_ok=True)

    if args.resume and args.s3_sync_prefix:
        pull_dir_from_s3(args.s3_sync_prefix, out_dir)

    device = _resolve_device(args.device)
    compute_dtype = _resolve_dtype(args.dtype, device, args.dry)

    # 1. Prepare 100% Identical FineWeb-Edu 100M Token Corpus (V=4096 BPE)
    seq_len = 64 if args.dry else 512
    vocab_size = 512 if args.dry else 4096
    data_meta = prepare_english_memmap(
        args.data_dir,
        vocab_size=vocab_size,
        target_train_tokens=200_000 if args.dry else 110_000_000,
        target_val_tokens=20_000 if args.dry else 2_000_000,
        dry=args.dry,
        synthetic_fallback=args.dry,
        seed=42,
    )
    if int(data_meta.get("vocab_size", 0)) > vocab_size:
        vocab_size = int(data_meta["vocab_size"])
    train_sampler = MemmapBatchSampler(Path(data_meta["train_path"]), seq_len=seq_len)
    val_sampler = MemmapBatchSampler(Path(data_meta["val_path"]), seq_len=seq_len)

    if args.dry:
        cfg = CompilerConfig(
            n_layers=4, hidden_size=32, n_heads=4, head_dim=8, ffn_size=64,
            vocab_size=vocab_size, max_seq_len=seq_len, rope_theta=10000.0, tie_word_embeddings=True,
        )
        total_steps = 6
        ckpt_steps = {3: 50, 6: 100}
        bs, grad_accum = 4, 1
        table_size = 257
        probe_steps, p2_steps, probe_bs = 4, 4, 4
    else:
        cfg = CompilerConfig(
            n_layers=12, hidden_size=512, n_heads=8, head_dim=64, ffn_size=1365,
            vocab_size=vocab_size, max_seq_len=seq_len, rope_theta=10000.0, tie_word_embeddings=True,
        )
        total_steps = int(args.total_steps)
        ckpt_steps = {153: 10, 381: 25, 763: 50, total_steps: 100}
        bs, grad_accum = int(args.batch_size), int(args.grad_accum)
        table_size = int(args.table_size)
        probe_steps = int(args.probe_train_steps)
        p2_steps = int(args.probe_p2_steps)
        probe_bs = int(args.probe_batch_size)

    # 2. Shared Probe Tasks + Bit-Identical Exp 17O Suite + 0-SGD Feynman v2 Stitch Target
    d_c1a = 4 if args.dry else 8
    d_c2 = 2 if args.dry else 4
    kappas = (1.0, 20.0) if args.dry else (1.0, 5.0, 20.0, 100.0)
    n_jac_len = 16 if args.dry else 48
    n_stress_len = 16 if args.dry else 64
    shock_t = 8 if args.dry else 32
    n_eval = 8 if args.dry else 128
    n_jac = 4 if args.dry else 24
    min_t_jac = 4 if args.dry else 8

    _, xs_cv, ys_cv, _ = sample_anisotropic_c1a(16 if args.dry else 128, n_jac_len, d=d_c1a, kappa=1.0, noise_std=0.1, seed=17201)
    algo_hparams = tune_analytical_hparams(xs_cv, ys_cv, skip_early=min_t_jac)
    b_jac, xs_jac, ys_jac, _ = sample_anisotropic_c1a(n_eval, n_jac_len, d=d_c1a, kappa=1.0, noise_std=0.1, seed=17211)
    kappa_batches = {
        f"k{int(kap)}": sample_anisotropic_c1a(n_eval, n_stress_len, d=d_c1a, kappa=kap, noise_std=0.1, seed=17221 + ki * 13)
        for ki, kap in enumerate(kappas)
    }
    b_shock_c1a, xs_sh, ys_sh, _ = sample_shock_c1a(n_eval, n_stress_len, shock_step=shock_t, d=d_c1a, noise_std=0.1, seed=17251)
    b_shock_c2, xs_c2_sh, xtgt_c2_sh = sample_shock_c2_lds(n_eval, n_stress_len, shock_step=shock_t, d=d_c2, rho=0.98, seed=17261)
    algo_jacs = {}
    for algo in ANALYTICAL_ALGOS:
        hp = {k: v for k, v in algo_hparams[algo].items() if k != "cv_mse"}
        _, j_all = eval_analytical_c1a(algo, xs_jac, ys_jac, **hp)
        algo_jacs[algo] = j_all[:n_jac]

    valid_tril = torch.tril(torch.ones((n_jac_len, n_jac_len), dtype=torch.bool), diagonal=-1)
    valid_tril[:min_t_jac, :] = False
    c1a_task = InContextLinearRegressionTask(d=d_c1a, noise_std=0.1)
    c2_task = InContextLDSTask(d=d_c2)
    p2_train = ShuffledHaarLorenz63Task(
        pool_size=32 if args.dry else 1024, pool_length=16 if args.dry else 64,
        pool_seed=17941, pool_device=str(device),
    )
    p2_eval = ShuffledHaarLorenz63Task(
        pool_size=32 if args.dry else 256, pool_length=16 if args.dry else 64,
        pool_seed=17949, pool_device=str(device),
    )
    probes = {
        "d_c1a": d_c1a, "min_t_jac": min_t_jac, "shock_t": shock_t, "n_eval": n_eval, "n_jac": n_jac,
        "valid_tril": valid_tril, "b_jac": b_jac, "y_true_j": ys_jac.squeeze(-1)[:, min_t_jac:],
        "kappa_batches": kappa_batches, "b_shock_c1a": b_shock_c1a, "ys_sh": ys_sh,
        "b_shock_c2": b_shock_c2, "xtgt_c2_sh": xtgt_c2_sh, "algo_jacs": algo_jacs,
        "rls_jac_ref": algo_jacs["rls_exact"], "c1a_task": c1a_task, "c2_task": c2_task,
    }

    feynman_op = build_feynman_v2_operator(
        d_model=32 if args.dry else 256, n_layers=4, n_heads=8, head_dim=4 if args.dry else 32,
        compute_dtype=torch.float32 if args.dry else compute_dtype, seed=42,
    ).to(device).eval()

    arm_list = [a.strip() for a in args.arms.split(",") if a.strip()]
    all_runs: dict[str, Any] = {}

    for seed in args.seeds:
        for arm in arm_list:
            run_id = f"{arm}_s{seed}"
            rpath = runs_dir / f"{run_id}.json"
            if args.resume and is_valid_json(rpath):
                print(f"[Exp17S] Skipping completed {run_id} (--resume)", flush=True)
                all_runs[run_id] = json.loads(rpath.read_text(encoding="utf-8"))
                continue

            t_r = time.time()
            model = EngramGenesisLM(cfg, arm=arm, table_size=table_size, init_seed=seed).to(device)
            n_total = sum(p.numel() for p in model.parameters())
            n_engram = sum(p.numel() for p in model.engrams.parameters())
            n_backbone = n_total - n_engram
            print(
                f"\n[Exp17S] === Training {run_id} (backbone={n_backbone/1e6:.2f}M, engram={n_engram/1e6:.2f}M, "
                f"steps={total_steps}, bs={bs}x{grad_accum}, dtype={compute_dtype}) ===",
                flush=True,
            )

            # Separate embedding/Engram weight decay cleanly (no weight decay on norms/biases/tables)
            decay_p, nodecay_p = [], []
            for pname, param in model.named_parameters():
                if not param.requires_grad:
                    continue
                if param.ndim < 2 or "norm" in pname or "embed_tokens" in pname or "tables" in pname:
                    nodecay_p.append(param)
                else:
                    decay_p.append(param)
            opt = torch.optim.AdamW(
                [{"params": decay_p, "weight_decay": 0.1}, {"params": nodecay_p, "weight_decay": 0.0}],
                lr=6e-4, betas=(0.9, 0.95),
            )
            warmup = max(1, min(150, total_steps // 10))
            use_amp = device.type == "cuda" and compute_dtype in (torch.float16, torch.bfloat16)
            scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and compute_dtype == torch.float16))
            amp_ctx = (lambda: torch.amp.autocast("cuda", dtype=compute_dtype)) if use_amp else contextlib.nullcontext

            ckpts: list[dict[str, Any]] = []
            t_train = time.time()
            for step in range(1, total_steps + 1):
                if step <= warmup:
                    lr = 6e-4 * (step / warmup)
                else:
                    prog = (step - warmup) / max(1, total_steps - warmup)
                    lr = 6e-5 + 0.5 * (6e-4 - 6e-5) * (1.0 + math.cos(math.pi * prog))
                for g in opt.param_groups:
                    g["lr"] = lr

                model.train()
                opt.zero_grad(set_to_none=True)
                step_loss = 0.0
                for acc in range(grad_accum):
                    x, y = train_sampler.sample_batch(bs, int(seed) * 100000 + step * 17 + acc)
                    x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                    with amp_ctx():
                        logits = model(x, use_engram=True)
                        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1)) / float(grad_accum)
                    if scaler.is_enabled():
                        scaler.scale(loss).backward()
                    else:
                        loss.backward()
                    step_loss += float(loss.item())

                if scaler.is_enabled():
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()

                if step == 1 or step % 250 == 0 or step == total_steps:
                    tok_m = (step * bs * grad_accum * seq_len) / 1e6
                    tps = (step * bs * grad_accum * seq_len) / max(time.time() - t_train, 1e-3)
                    print(f"  [{run_id}] step {step}/{total_steps} tok={tok_m:.2f}M ce={step_loss:.4f} ({tps/1e3:.1f}k tok/s)", flush=True)

                if step in ckpt_steps:
                    tok_lbl = ckpt_steps[step]
                    ppls = eval_engram_lm_ppls(
                        model, val_sampler, device=device, dtype=compute_dtype,
                        n_batches=4 if args.dry else 16, batch_size=min(16, bs),
                    )
                    full_sl = model.extract_bare_0mlp_slice(range(cfg.n_layers), compute_dtype).to(device)
                    q_res = _eval_slice_quick_tasks(
                        full_sl, c1a_task=c1a_task, c2_task=c2_task, p2_train=p2_train, p2_eval=p2_eval,
                        device=device, train_steps=probe_steps, p2_steps=p2_steps, batch_size=probe_bs, dry=args.dry,
                    )
                    ckpts.append({"step": step, "tokens_m": tok_lbl, "lm_ppl": ppls, "bare_0mlp_full": q_res})
                    print(
                        f"  [{run_id} @ {tok_lbl}M] intact_ppl={ppls['intact_ppl']:.2f} no_early_mlp_dL=+{ppls['early_mlp_loss_delta']:.3f} "
                        f"0mlp_ppl={ppls['attn_only_ppl']:.1f} (ROM={ppls['rom_quarantine_ratio']:.1f}x) | "
                        f"bare 0%-MLP C1a={q_res['c1a_l64']:.4f} C2={q_res['c2_l64']:.4f} P2={q_res['p2_shuf_l64']:.4f}",
                        flush=True,
                    )
                    del full_sl
                    _cleanup_mem()

            # ---- FINAL 100M DEPTH-SHIFT PROFILE ("FREE EFFECTIVE DEPTH" TEST!) ----
            n_l = cfg.n_layers
            depth_slices = {
                "early_L0_L3": list(range(0, min(4, n_l))),
                "first_half_L0_L5": list(range(0, max(2, n_l // 2))),
                "second_half_L6_L11": list(range(max(1, n_l // 2), n_l)),
                "full_L0_L11": list(range(0, n_l)),
            }
            depth_profile: dict[str, Any] = {}
            for sname, idxs in depth_slices.items():
                sl = model.extract_bare_0mlp_slice(idxs, compute_dtype).to(device)
                depth_profile[sname] = _eval_slice_quick_tasks(
                    sl, c1a_task=c1a_task, c2_task=c2_task, p2_train=p2_train, p2_eval=p2_eval,
                    device=device, train_steps=probe_steps, p2_steps=p2_steps, batch_size=probe_bs, dry=args.dry,
                )
                print(
                    f"  [{run_id} Depth {sname:18s}] C1a={depth_profile[sname]['c1a_l64']:.4f} "
                    f"C2={depth_profile[sname]['c2_l64']:.4f} P2={depth_profile[sname]['p2_shuf_l64']:.4f}",
                    flush=True,
                )
                del sl
                _cleanup_mem()

            # ---- FINAL 100M FULL EXP 17O OPERATOR BATTERY + 0-SGD FEYNMAN v2 STITCH ----
            full_sl = model.extract_bare_0mlp_slice(range(n_l), compute_dtype).to(device)
            op_17o, jac_m = _eval_full_17o_battery(
                full_sl, probes=probes, device=device, train_steps=probe_steps, batch_size=probe_bs, dry=args.dry,
            )
            np.savez_compressed(arrays_dir / f"{run_id}.npz", jac=jac_m.numpy())
            # Fit 0-SGD Feynman v2 target adapters once (shared across arms)
            fv2_c1a, _ = _fit_and_eval_adapter(
                feynman_op, c1a_task, device=device, train_steps=4 if args.dry else 600,
                batch_size=probe_bs, lr=1e-2, pre_readout_rmsnorm=False, seed=17941, dry=args.dry,
            )
            fv2_c2, _ = _fit_and_eval_adapter(
                feynman_op, c2_task, device=device, train_steps=4 if args.dry else 600,
                batch_size=probe_bs, lr=1e-2, pre_readout_rmsnorm=False, seed=17942, dry=args.dry,
            )

            # Mid-stream stitching directly from bare 0%-MLP full slice (split at L5) into 0-SGD Feynman v2 (L1)!
            src_c1a, _ = _fit_and_eval_adapter(
                full_sl, c1a_task, device=device, train_steps=probe_steps,
                batch_size=probe_bs, lr=1e-2, pre_readout_rmsnorm=False, seed=17301, dry=args.dry,
            )
            src_c2, _ = _fit_and_eval_adapter(
                full_sl, c2_task, device=device, train_steps=probe_steps,
                batch_size=probe_bs, lr=1e-2, pre_readout_rmsnorm=False, seed=17311, dry=args.dry,
            )
            sp_src = max(0, n_l // 2 - 1)
            stitch_c1a = evaluate_airtight_stitch(
                src_c1a, fv2_c1a, c1a_task, sp_src, 1,
                cal_length=8 if args.dry else 16, test_length=16 if args.dry else 64,
                n_cal=16 if args.dry else 256, n_test=16 if args.dry else 256,
                n_perm=6 if args.dry else 50, device=device, batch_size=8 if args.dry else probe_bs,
            )
            stitch_c2 = evaluate_airtight_stitch(
                src_c2, fv2_c2, c2_task, sp_src, 1,
                cal_length=8 if args.dry else 16, test_length=16 if args.dry else 64,
                n_cal=16 if args.dry else 256, n_test=16 if args.dry else 256,
                n_perm=6 if args.dry else 50, device=device, batch_size=8 if args.dry else probe_bs,
            )
            del full_sl, src_c1a, src_c2, fv2_c1a, fv2_c2, model, opt
            _cleanup_mem()

            rec = {
                "schema_version": SCHEMA_VERSION,
                "run_id": run_id,
                "arm": arm,
                "seed": int(seed),
                "n_backbone_params": int(n_backbone),
                "n_engram_params": int(n_engram),
                "checkpoints": ckpts,
                "depth_profile_100m": depth_profile,
                "operator_17o_100m": op_17o,
                "feynman_v2_stitch_100m": {"c1a": stitch_c1a, "c2": stitch_c2},
                "elapsed_sec": float(time.time() - t_r),
            }
            all_runs[run_id] = rec
            atomic_write_json(rpath, strip_non_json(rec))
            sync_dir_to_s3(out_dir, args.s3_sync_prefix)
            print(
                f"  [DONE {run_id}] k1={op_17o['kappa_mse']['k1']:.3f}->kMax={op_17o['kappa_mse'][f'k{int(kappas[-1])}']:.3f} "
                f"flush={op_17o['shock_c1a']['shock_flush_ratio_stale_over_fresh']:.3f} d16={op_17o['d16_l64']:.3f} "
                f"cos(RLS/GD3)={op_17o['jac_cos_vs_algos']['rls_exact']:.3f}/{op_17o['jac_cos_vs_algos']['gd_3step']:.3f} "
                f"({rec['elapsed_sec']:.1f}s)",
                flush=True,
            )

    summary = {
        "schema_version": SCHEMA_VERSION,
        "experiment": "exp17s_engram_purification",
        "arms": arm_list,
        "seeds": list(args.seeds),
        "runs": all_runs,
        "elapsed_sec": float(time.time() - t0_all),
    }
    atomic_write_json(out_dir / "summary.json", strip_non_json(summary))
    sync_dir_to_s3(out_dir, args.s3_sync_prefix)
    print(f"\n[Exp17S] ALL DONE in {(time.time() - t0_all)/60:.2f} min.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
