"""Phase V — Exp 17D: Colab Hard-Science Ablations (Zero Sprawl, Fortifying the 4 Core Pillars).

Three high-rigor, non-blocking ablations engineered for continuous Colab Ultra execution:
  1. ``multiseed_eval``: True n=3 multi-seed Genesis statistics (seed 42, 101, 202 across
     English / Proteins / Integers) — Phi_Platonic, Wang unsigned, Bento single-head,
     beta_eff, C1a, C2, and Shuffled-P2 Two-Species classification (mean +/- std).
  2. ``mask_ablation``: Exact zero-leakage Causal vs Prefix-LM Bidirectional attention mask
     ablation on the EXACT SAME frozen Platonic crystal (Feynman v2, English 1000M,
     Proteins 1000M@beta*=8.0, plus RowShuffle controls). Tests:
       - ``causal`` (Volterra nilpotent causal operator)
       - ``full_prefix_bidir`` (context 0..2N bidirectional in all layers; y_q absent)
       - ``upper_ind_prefix_bidir`` (lower PrevToken layers CAUSAL; upper Induction layers
         prefix-LM bidirectional — exact Volterra -> symmetric Gram transition!)
       - ``upper_loops in {1, 2}`` (proves whether lifting the causal mask on the upper
         induction slice breaks the 1-step Volterra floor under looping).
  3. ``mlm_and_duality``:
       (a) Bidirectional MLM Trap: exact fp64 Phi_Platonic (causal & mask-agnostic K-comp),
           Wang unsigned, Bento single-head, and beta_eff on ``facebook/esm2_t30_150M_UR50D``
           and ``FacebookAI/roberta-base`` vs autoregressive Proteins/English 1000M.
       (b) Proteins 1000M 2x2x4 Thermodynamic Duality Factorial:
           task in {c1a, c2} x pre_readout_rmsnorm in {False, True} x beta in {1, 2, 4, 8}
           on ``top8_ind_L6_8`` — cleanly disentangling temperature vs RMSNorm effects.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import statistics
import subprocess
import sys
import time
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
    _build_dry_tinylm,
    _fit_and_eval_adapter,
    _load_genesis_slice_or_lm,
    _load_s3_compiler_lm,
    _resolve_device,
    _resolve_dtype,
)
from studies.borrowed_geometry.lib.backbones import (
    FrozenHFSlice,
    _apply_rope,
    _build_rope_from_positions,
    evict_hf_model_cache,
)
from studies.borrowed_geometry.lib.exp9_compiler import (
    CompilerConfig,
    FrozenCompilerSlice,
    TinyCompilerLM,
    _build_prefix_lm_mask,
)
from studies.borrowed_geometry.lib.exp15a_feynman_procrustes import (
    FeynmanV2Operator,
    build_feynman_v2_operator,
    build_row_shuffle_feynman_v2,
)
from studies.borrowed_geometry.lib.exp16a_genesis import (
    DEFAULT_S3_CKPT_PREFIX,
    GENESIS_88M_CONFIG,
    UNIVERSES,
    ckpt_filename,
)
from studies.borrowed_geometry.lib.exp17_schema import SCHEMA_VERSION, atomic_write_json
from studies.borrowed_geometry.lib.exp17a_physics import (
    PROTEINS_TOP8_IND_HEADS,
    BetaScalingContext,
    CanonicalAttnWeights,
    ShuffledHaarLorenz63Task,
    compute_lowfreq_rope_mask,
    compute_phi_platonic_and_beta_eff,
    evaluate_airtight_stitch,
    is_valid_json,
    measure_empirical_logit_rms,
    probe_heads_with_entropy,
    pull_dir_from_s3,
    run_c2_entropy_matched_knockout,
    select_airtight_split,
    strip_non_json,
    sync_dir_to_s3,
)
from studies.borrowed_geometry.lib.physics_tasks import HaarLorenz63Task
from studies.borrowed_geometry.lib.tasks import (
    InContextLDSTask,
    InContextLinearRegressionTask,
    TaskBatch,
)


CANONICAL_PHASES: tuple[str, ...] = (
    "multiseed_eval",
    "mask_ablation",
    "mlm_and_duality",
    "proteins_reliability_and_stitch",
    "oos_phi_generalization",
    "smollm2_beta_prediction",
)


def _cleanup_mem() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _save_json(path: Path, payload: dict[str, Any], out_dir: Path, s3_sync_prefix: str | None) -> None:
    atomic_write_json(path, strip_non_json(payload))
    sync_dir_to_s3(out_dir, s3_sync_prefix)


def _load_json(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _check_watchdog(t_start: float, max_minutes: float, label: str) -> None:
    if max_minutes <= 0:
        return
    elapsed = (time.time() - t_start) / 60.0
    if elapsed >= max_minutes:
        raise TimeoutError(f"Watchdog {max_minutes:.1f}m hit before {label} (elapsed={elapsed:.2f}m)")


# ---------------------------------------------------------------------------
# Zero-Leakage Prefix-LM Linear Regression Task & Mask-Controlled Backbone
# ---------------------------------------------------------------------------

class PrefixLinearRegressionTask:
    """Strictly zero-leakage prefix-LM in-context linear regression (T = 2*N + 2).

    Layout (input_dim = d + 4, output_dim = 1):
      t = 0          : [0_d, 0,   0, 0, 1]  (anchor/sink token, mask = 0)
      t = 2i + 1     : [x_i, 0,   1, 0, 0]  (context input x_i, i=0..N-1, mask = 0)
      t = 2i + 2     : [0_d, y_i, 0, 1, 0]  (context label y_i, i=0..N-1, mask = 0)
      t = 2N + 1     : [x_q, 0,   1, 0, 0]  (query input x_q, mask = 1, target = [y_q])

    CRITICAL ZERO-LEAKAGE INVARIANT:
      ``y_q`` NEVER appears anywhere in ``inputs``. Under prefix_len = 2*N + 1,
      context tokens ``0..2N`` attend bidirectionally to each other (never to ``2N+1``),
      and query ``x_q`` at ``2N+1`` attends causally to ``0..2N+1``.
    """

    def __init__(self, d: int = 8, noise_std: float = 0.1):
        self.d = int(d)
        self.noise_std = float(noise_std)
        self.input_dim = self.d + 4
        self.output_dim = 1
        self.loss_kind = "mse"

    def sample(self, batch_size: int, length: int, seed: int) -> TaskBatch:
        if length < 1:
            raise ValueError(f"PrefixLinearRegressionTask requires length >= 1, got {length}")
        gen = torch.Generator().manual_seed(int(seed))
        # Sample N context examples + 1 independent query example
        xs_all = torch.randn(batch_size, length + 1, self.d, generator=gen)
        w = torch.randn(batch_size, self.d, 1, generator=gen) / math.sqrt(float(self.d))
        eps = torch.randn(batch_size, length + 1, 1, generator=gen) * self.noise_std
        ys_all = torch.bmm(xs_all, w) + eps  # [B, N+1, 1]

        T = 2 * length + 2
        x = torch.zeros(batch_size, T, self.input_dim)
        y = torch.zeros(batch_size, T, 1)
        mask = torch.zeros(batch_size, T)

        x[:, 0, self.d + 3] = 1.0  # anchor
        x[:, 1 : 2 * length : 2, : self.d] = xs_all[:, :length, :]
        x[:, 1 : 2 * length : 2, self.d + 1] = 1.0
        x[:, 2 : 2 * length + 1 : 2, self.d : self.d + 1] = ys_all[:, :length, :]
        x[:, 2 : 2 * length + 1 : 2, self.d + 2] = 1.0

        # Query at final position T - 1 = 2*length + 1 (y_q NEVER written into x!)
        x[:, T - 1, : self.d] = xs_all[:, length, :]
        x[:, T - 1, self.d + 1] = 1.0
        y[:, T - 1, :] = ys_all[:, length, :]
        mask[:, T - 1] = 1.0

        return TaskBatch(inputs=x, targets=y, mask=mask, length=length)


class MaskControlledBackbone(nn.Module):
    """Zero-mutation mask-mode & upper-half looping wrapper for frozen slices.

    Supports both ``FrozenCompilerSlice`` (TinyCompilerLM) and ``FeynmanV2Operator``.
    Mask modes:
      - ``causal``: every layer uses causal lower-triangular attention.
      - ``full_prefix_bidir``: every layer uses prefix-LM mask (prefix_len = T - 1).
      - ``upper_ind_prefix_bidir``: lower layers ``< split_idx`` stay strictly CAUSAL
        (preserving exact lag-1 PrevToken binding), while upper layers ``>= split_idx``
        use prefix-LM bidirectional mask (prefix_len = T - 1, turning Volterra into Gram!).
    """

    def __init__(
        self,
        base_backbone: nn.Module,
        *,
        mask_mode: str = "causal",
        split_idx: int = 1,
        upper_loops: int = 1,
    ):
        super().__init__()
        if mask_mode not in ("causal", "full_prefix_bidir", "upper_ind_prefix_bidir"):
            raise ValueError(f"Unsupported mask_mode={mask_mode!r}")
        if upper_loops < 1:
            raise ValueError(f"upper_loops must be >= 1, got {upper_loops}")
        self.backbone = base_backbone
        self.layers = base_backbone.layers
        self.hidden_size = int(getattr(base_backbone, "hidden_size", getattr(base_backbone, "hidden_dim")))
        self.hidden_dim = self.hidden_size
        self.n_layers = len(self.layers)
        self.num_layers = self.n_layers
        self.compute_dtype = getattr(base_backbone, "compute_dtype", torch.float32)
        self.mask_mode = mask_mode
        self.split_idx = int(max(0, min(split_idx, self.n_layers)))
        self.upper_loops = int(upper_loops)
        self.bidirectional = (mask_mode != "causal")
        self.is_bidirectional = self.bidirectional
        self._is_feynman = isinstance(base_backbone, FeynmanV2Operator)

        for p in self.parameters():
            p.requires_grad_(False)
        super().train(False)

    def train(self, mode: bool = True) -> "MaskControlledBackbone":
        return super().train(False)

    def forward(self, x: Tensor, position_ids: Tensor | None = None) -> Tensor:
        B, T, H = x.shape
        h = x.to(dtype=self.compute_dtype)
        device = h.device
        prefix_mask = (
            _build_prefix_lm_mask(B, T, prefix_len=max(1, T - 1), device=device)
            if self.mask_mode != "causal"
            else None
        )

        if position_ids is None:
            position_ids = torch.arange(T, device=device).unsqueeze(0).expand(B, -1)
        else:
            position_ids = position_ids.to(device=device)

        rope_cache: dict[float, tuple[Tensor, Tensor]] = {}

        def _get_rope(idx: int) -> tuple[Tensor, Tensor]:
            if self._is_feynman:
                theta = float(self.backbone.layer_rope_thetas[idx])
                hd = int(self.backbone.head_dim)
            else:
                theta = float(self.backbone.rope_theta)
                hd = int(self.backbone.head_dim)
            if theta not in rope_cache:
                rope_cache[theta] = _build_rope_from_positions(position_ids, hd, theta)
            return rope_cache[theta]

        def _apply_layer(idx: int, cur: Tensor) -> Tensor:
            lyr = self.layers[idx]
            cos, sin = _get_rope(idx)
            if self.mask_mode == "causal":
                am, ic = None, True
            elif self.mask_mode == "full_prefix_bidir":
                am, ic = prefix_mask, False
            else:
                # upper_ind_prefix_bidir: lower < split stays strictly causal!
                if idx < self.split_idx:
                    am, ic = None, True
                else:
                    am, ic = prefix_mask, False
            return lyr(cur, cos, sin, attn_mask=am, is_causal=ic)

        # Lower half runs once
        for idx in range(self.split_idx):
            h = _apply_layer(idx, h)

        # Upper half runs upper_loops times (K=1 standard, K=2 looped)
        for _ in range(self.upper_loops):
            for idx in range(self.split_idx, self.n_layers):
                h = _apply_layer(idx, h)

        return h.float()


# ---------------------------------------------------------------------------
# Bidirectional Encoder (ESM-2 / RoBERTa) Canonical Extractor for Phi_Platonic
# ---------------------------------------------------------------------------

def extract_encoder_canonical_layers(
    hf_model: nn.Module,
    *,
    arch_tag: str,
    l_ref: int = 64,
) -> list[CanonicalAttnWeights]:
    """Extract exact fp64 ``CanonicalAttnWeights`` for ESM-2 or RoBERTa encoders."""
    cfg = hf_model.config
    if hasattr(hf_model, "encoder") and hasattr(hf_model.encoder, "layer"):
        layers = hf_model.encoder.layer
    elif hasattr(hf_model, "base_model") and hasattr(hf_model.base_model, "encoder"):
        layers = hf_model.base_model.encoder.layer
    else:
        raise ValueError(f"Unsupported encoder model structure: {type(hf_model).__name__}")

    d_model = int(cfg.hidden_size)
    n_q = int(cfg.num_attention_heads)
    head_dim = d_model // n_q
    out: list[CanonicalAttnWeights] = []

    for l_idx, layer in enumerate(layers):
        sa = layer.attention.self
        o_dense = layer.attention.output.dense
        W_Q_raw = sa.query.weight.detach().cpu().to(torch.float64).view(n_q, head_dim, d_model)
        W_K_raw = sa.key.weight.detach().cpu().to(torch.float64).view(n_q, head_dim, d_model)
        W_V_raw = sa.value.weight.detach().cpu().to(torch.float64).view(n_q, head_dim, d_model)
        W_O = (
            o_dense.weight.detach()
            .cpu()
            .to(torch.float64)
            .view(d_model, n_q, head_dim)
            .permute(1, 0, 2)
            .contiguous()
        )
        b_Q = sa.query.bias.detach().cpu().to(torch.float64).view(n_q, head_dim) if sa.query.bias is not None else None
        b_K = sa.key.bias.detach().cpu().to(torch.float64).view(n_q, head_dim) if sa.key.bias is not None else None

        # ESM-2 is Pre-LN (layer.attention.LayerNorm); RoBERTa is Post-LN (no pre-LN inside block)
        pre_ln = getattr(layer.attention, "LayerNorm", None)
        if pre_ln is not None and isinstance(pre_ln, nn.LayerNorm):
            norm_type = "layernorm"
            gamma = pre_ln.weight.detach().cpu().to(torch.float64).reshape(d_model)
            if pre_ln.bias is not None:
                beta_ln = pre_ln.bias.detach().cpu().to(torch.float64).reshape(d_model)
                sQ = torch.einsum("hjd,d->hj", W_Q_raw, beta_ln)
                sK = torch.einsum("hjd,d->hj", W_K_raw, beta_ln)
                b_Q = sQ if b_Q is None else (b_Q + sQ)
                b_K = sK if b_K is None else (b_K + sK)

            def _fold(W: Tensor) -> Tensor:
                U = W * gamma.view(1, 1, d_model)
                return U - U.mean(dim=-1, keepdim=True)

            W_Q_t, W_K_t, W_V_t = _fold(W_Q_raw), _fold(W_K_raw), _fold(W_V_raw)
        else:
            norm_type = "layernorm"
            W_Q_t, W_K_t, W_V_t = W_Q_raw, W_K_raw, W_V_raw

        # RoPE: ESM-2 has sa.rotary_embeddings.inv_freq; RoBERTa uses learned absolute pos emb
        rot = getattr(sa, "rotary_embeddings", None)
        if rot is not None and hasattr(rot, "inv_freq"):
            inv_freq = rot.inv_freq.detach().cpu().to(torch.float64).reshape(-1)
            omegas = torch.zeros(head_dim, dtype=torch.float64)
            n_rot = min(inv_freq.numel() * 2, head_dim)
            half = n_rot // 2
            omegas[:half] = inv_freq[:half]
            omegas[half : 2 * half] = inv_freq[:half]
            cutoff = math.pi / (2.0 * float(l_ref))
            lf_mask = omegas <= cutoff
            cos_w = torch.cos(omegas * float(l_ref)).clamp_min(0.0)
        else:
            omegas = torch.zeros(head_dim, dtype=torch.float64)
            lf_mask = torch.ones(head_dim, dtype=torch.bool)
            cos_w = torch.ones(head_dim, dtype=torch.float64)

        out.append(
            CanonicalAttnWeights(
                layer_idx=l_idx,
                arch=arch_tag,
                d_model=d_model,
                n_q_heads=n_q,
                n_kv_heads=n_q,
                head_dim=head_dim,
                W_Q_tilde=W_Q_t,
                W_K_tilde=W_K_t,
                W_V_tilde=W_V_t,
                W_Q_hat=W_Q_t,
                W_K_hat=W_K_t,
                W_Q_bar=W_Q_t,
                W_K_bar=W_K_t,
                W_O=W_O,
                b_Q=b_Q,
                b_K=b_K,
                norm_type=norm_type,
                has_qk_norm=False,
                qk_norm_mode="none",
                rope_omegas=omegas,
                lowfreq_mask=lf_mask,
                lowfreq_cos_weights=cos_w,
            )
        )
    return out


# ---------------------------------------------------------------------------
# Phase 1: True n=3 Multi-Seed Genesis Statistics
# ---------------------------------------------------------------------------

def _load_local_tinylm(ckpt_path: Path, device: torch.device) -> TinyCompilerLM:
    blob = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    cfg_raw = blob.get("cfg") or blob.get("config") or {}
    if isinstance(cfg_raw, CompilerConfig):
        cfg = cfg_raw
    elif isinstance(cfg_raw, dict) and cfg_raw:
        cfg = CompilerConfig(**{k: v for k, v in cfg_raw.items() if hasattr(CompilerConfig, k)})
    else:
        cfg = GENESIS_88M_CONFIG
    lm = TinyCompilerLM(cfg, init_seed=42)
    sd = blob.get("model_state_dict") or blob.get("state_dict") or blob
    # Strip possible _orig_mod. prefix from torch.compile
    clean_sd = {k.replace("_orig_mod.", ""): v for k, v in sd.items()}
    lm.load_state_dict(clean_sd, strict=True)
    return lm.to(device).eval()


def run_phase_multiseed_eval(
    *,
    out_dir: Path,
    multiseed_dir: Path | None,
    ckpt_dir: Path,
    s3_ckpt_prefix: str | None,
    s3_sync_prefix: str | None,
    device: torch.device,
    compute_dtype: torch.dtype,
    train_steps: int,
    batch_size: int,
    p2_train_steps: int = 300,
    dry: bool,
    resume: bool,
    t_start: float,
    max_minutes: float,
) -> dict[str, Any]:
    phase_name = "multiseed_eval"
    phase_path = out_dir / f"{phase_name}.json"
    if resume and is_valid_json(phase_path):
        print(f"[Exp17D] Skipping completed {phase_name} (--resume)", flush=True)
        return _load_json(phase_path)

    items_dir = out_dir / phase_name / "items"
    items_dir.mkdir(parents=True, exist_ok=True)

    c1a_task = InContextLinearRegressionTask(d=4 if dry else 8, noise_std=0.1)
    c2_task = InContextLDSTask(d=2 if dry else 4)
    p2_ord = HaarLorenz63Task()
    p2_shuf = ShuffledHaarLorenz63Task()

    # Discover candidate checkpoints: local multiseed_dir (<u_s{seed}>/<u_tokM.pt>) + optional s42 from S3
    jobs: list[dict[str, Any]] = []
    if dry:
        for u in ("english", "proteins", "integers"):
            for s in (42, 101, 202):
                jobs.append({"universe": u, "seed": s, "tokens_m": 300, "path": None})
    else:
        if multiseed_dir is not None and multiseed_dir.is_dir():
            for sub in sorted(multiseed_dir.iterdir()):
                if not sub.is_dir() or "_s" not in sub.name:
                    continue
                u, s_str = sub.name.rsplit("_s", 1)
                if u not in UNIVERSES or not s_str.isdigit():
                    continue
                seed_i = int(s_str)
                for pt in sorted(sub.glob(f"{u}_*M.pt")):
                    tok_part = pt.stem.split("_")[-1].rstrip("M")
                    if tok_part.isdigit():
                        jobs.append({
                            "universe": u,
                            "seed": seed_i,
                            "tokens_m": int(tok_part),
                            "path": str(pt),
                        })
        # Also include matched seed=42 checkpoints (10M, 30M, 100M, 300M) for direct n=3 stats
        seen_toks_by_u: dict[str, set[int]] = {}
        for j in jobs:
            seen_toks_by_u.setdefault(j["universe"], set()).add(j["tokens_m"])
        for u, toks in sorted(seen_toks_by_u.items()):
            for tm in sorted(toks):
                jobs.append({"universe": u, "seed": 42, "tokens_m": tm, "path": None})

    rows: list[dict[str, Any]] = []
    for job in jobs:
        u = str(job["universe"])
        s = int(job["seed"])
        tm = int(job["tokens_m"])
        cid = f"{u}_s{s}_{tm}M"
        ipath = items_dir / f"{cid}.json"
        if resume and is_valid_json(ipath):
            rows.append(_load_json(ipath))
            continue

        _check_watchdog(t_start, max_minutes, f"multiseed:{cid}")
        print(f"[Exp17D multiseed] Evaluating {cid} ...", flush=True)
        if dry:
            lm = _build_dry_tinylm(cid, n_layers=4, d_model=32, n_heads=4).to(device).eval()
        elif job["path"] is not None:
            lm = _load_local_tinylm(Path(job["path"]), device=device)
        else:
            fn = ckpt_filename(u, tm)
            base_s3 = (s3_ckpt_prefix or DEFAULT_S3_CKPT_PREFIX).rstrip("/")
            lm = _load_s3_compiler_lm(
                ckpt_dir / u,
                [f"{base_s3}/{u}/{fn}"],
                device=device,
                dry=False,
                dry_tag=cid,
            )

        phi_res = compute_phi_platonic_and_beta_eff(lm, l_ref=64)
        sl = FrozenCompilerSlice(lm, 0, len(lm.layers), compute_dtype=compute_dtype, zero_mlp=True).to(device)
        del lm
        _cleanup_mem()

        _, c1a_ev = _fit_and_eval_adapter(
            sl, c1a_task, device=device, train_steps=train_steps, batch_size=batch_size,
            pre_readout_rmsnorm=True, seed=1700 + s, dry=dry,
        )
        _, c2_ev = _fit_and_eval_adapter(
            sl, c2_task, device=device, train_steps=train_steps, batch_size=batch_size,
            pre_readout_rmsnorm=True, seed=1800 + s, dry=dry,
        )
        p2_steps = min(int(train_steps), int(p2_train_steps))
        _, p2_ord_ev = _fit_and_eval_adapter(
            sl, p2_ord, device=device, train_steps=p2_steps, batch_size=batch_size,
            pre_readout_rmsnorm=True, seed=1900 + s, dry=dry,
        )
        _, p2_shuf_ev = _fit_and_eval_adapter(
            sl, p2_shuf, device=device, train_steps=p2_steps, batch_size=batch_size,
            pre_readout_rmsnorm=True, seed=1950 + s, dry=dry,
        )
        del sl
        _cleanup_mem()

        rec = {
            "ckpt_id": cid,
            "universe": u,
            "seed": s,
            "tokens_m": tm,
            "phi_platonic": float(phi_res["phi_platonic"]),
            "phi_kcomp": float(phi_res["phi_kcomp"]),
            "phi_wang_unsigned": float(phi_res["phi_wang_unsigned"]),
            "phi_bento_single_head": float(phi_res["phi_bento_single_head"]),
            "beta_eff": float(phi_res["beta_eff"]),
            "c1a_l64": float(c1a_ev["eval_l64"]),
            "c2_l64": float(c2_ev["eval_l64"]),
            "p2_ord_l64": float(p2_ord_ev["eval_l64"]),
            "p2_shuf_l64": float(p2_shuf_ev["eval_l64"]),
            "species": (
                "species2_global"
                if (p2_shuf_ev["eval_l64"] < 0.35 and p2_shuf_ev["eval_l64"] < p2_shuf_ev["eval_l16"])
                else ("species1_local" if p2_ord_ev["eval_l64"] < 0.35 else "null")
            ),
        }
        _save_json(ipath, rec, out_dir, s3_sync_prefix)
        rows.append(rec)

    # Aggregate mean +/- std grouped by (universe, tokens_m)
    grouped: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        gk = f"{r['universe']}_{r['tokens_m']}M"
        grouped.setdefault(gk, []).append(r)

    agg: dict[str, dict[str, Any]] = {}
    metric_keys = ("phi_platonic", "phi_wang_unsigned", "phi_bento_single_head", "beta_eff", "c1a_l64", "c2_l64", "p2_ord_l64", "p2_shuf_l64")
    for gk, grp in sorted(grouped.items()):
        entry: dict[str, Any] = {
            "n_seeds": len(grp),
            "seeds": sorted(int(x["seed"]) for x in grp),
        }
        for mk in metric_keys:
            vals = [float(x[mk]) for x in grp]
            entry[f"{mk}_mean"] = float(statistics.mean(vals))
            entry[f"{mk}_std"] = float(statistics.stdev(vals)) if len(vals) >= 2 else 0.0
        agg[gk] = entry

    payload = {
        "schema_version": SCHEMA_VERSION,
        "phase": phase_name,
        "dry": bool(dry),
        "n_evaluated": len(rows),
        "aggregated": agg,
        "rows": rows,
    }
    _save_json(phase_path, payload, out_dir, s3_sync_prefix)
    return payload


# ---------------------------------------------------------------------------
# Phase 2: Exact Zero-Leakage Causal vs Prefix-LM Bidirectional Mask Ablation
# ---------------------------------------------------------------------------

def run_phase_mask_ablation(
    *,
    out_dir: Path,
    ckpt_dir: Path,
    s3_ckpt_prefix: str | None,
    s3_sync_prefix: str | None,
    device: torch.device,
    compute_dtype: torch.dtype,
    train_steps: int,
    batch_size: int,
    p2_train_steps: int = 300,
    dry: bool,
    resume: bool,
    t_start: float,
    max_minutes: float,
) -> dict[str, Any]:
    phase_name = "mask_ablation"
    phase_path = out_dir / f"{phase_name}.json"
    if resume and is_valid_json(phase_path):
        print(f"[Exp17D] Skipping completed {phase_name} (--resume)", flush=True)
        return _load_json(phase_path)

    items_dir = out_dir / phase_name / "items"
    items_dir.mkdir(parents=True, exist_ok=True)

    task = PrefixLinearRegressionTask(d=4 if dry else 8, noise_std=0.1)

    # Build model specs: (model_id, builder, split_idx, beta, beta_heads, pre_rms)
    d_fv2 = 64 if dry else 512
    h_fv2 = 8
    hd_fv2 = d_fv2 // h_fv2
    specs: list[dict[str, Any]] = [
        {
            "model_id": "feynman_v2",
            "kind": "feynman_v2",
            "split_idx": 1,
            "beta": None,
            "beta_heads": None,
            "pre_rms": False,
        },
        {
            "model_id": "rowshuffle_feynman_v2",
            "kind": "rowshuffle_feynman_v2",
            "split_idx": 1,
            "beta": None,
            "beta_heads": None,
            "pre_rms": False,
        },
        {
            "model_id": "english_1000M",
            "kind": "genesis_english_1000M",
            "split_idx": 2 if dry else 6,
            "beta": None,
            "beta_heads": None,
            "pre_rms": True,
        },
        {
            "model_id": "rowshuffle_english_1000M",
            "kind": "rowshuffle_english_1000M",
            "split_idx": 2 if dry else 6,
            "beta": None,
            "beta_heads": None,
            "pre_rms": True,
        },
        {
            "model_id": "proteins_1000M_beta8",
            "kind": "genesis_proteins_1000M",
            "split_idx": 2 if dry else 6,
            "beta": 8.0,
            "beta_heads": [(1, 0), (2, 1)] if dry else list(PROTEINS_TOP8_IND_HEADS),
            "pre_rms": False,
        },
    ]

    modes = ("causal", "full_prefix_bidir", "upper_ind_prefix_bidir")
    loops = (1, 2)
    rows: list[dict[str, Any]] = []

    for sp in specs:
        mid = str(sp["model_id"])
        kind = str(sp["kind"])
        if kind == "feynman_v2":
            base = build_feynman_v2_operator(
                d_model=d_fv2, n_heads=h_fv2, head_dim=hd_fv2, n_layers=4, compute_dtype=compute_dtype
            ).to(device)
        elif kind == "rowshuffle_feynman_v2":
            op_tmp = build_feynman_v2_operator(
                d_model=d_fv2, n_heads=h_fv2, head_dim=hd_fv2, n_layers=4, compute_dtype=compute_dtype
            )
            base = build_row_shuffle_feynman_v2(op_tmp, seed=43).to(device)
            del op_tmp
        elif kind == "genesis_english_1000M":
            base = _load_genesis_slice_or_lm(
                "english", 1000, ckpt_dir=ckpt_dir, s3_ckpt_prefix=s3_ckpt_prefix,
                compute_dtype=compute_dtype, device=device, dry=dry,
            )
        elif kind == "rowshuffle_english_1000M":
            base = _load_genesis_slice_or_lm(
                "english", 1000, ckpt_dir=ckpt_dir, s3_ckpt_prefix=s3_ckpt_prefix,
                compute_dtype=compute_dtype, device=device, dry=dry, mode="row_shuffle",
            )
        elif kind == "genesis_proteins_1000M":
            base = _load_genesis_slice_or_lm(
                "proteins", 1000, ckpt_dir=ckpt_dir, s3_ckpt_prefix=s3_ckpt_prefix,
                compute_dtype=compute_dtype, device=device, dry=dry,
            )
        else:
            raise ValueError(kind)

        for mm in modes:
            for k_loop in loops:
                # full_prefix_bidir with k_loop=2 is redundant; test k_loop=2 on causal & upper_ind_prefix_bidir
                if mm == "full_prefix_bidir" and k_loop > 1:
                    continue
                cid = f"{mid}__{mm}__K{k_loop}"
                ipath = items_dir / f"{cid}.json"
                if resume and is_valid_json(ipath):
                    rows.append(_load_json(ipath))
                    continue

                _check_watchdog(t_start, max_minutes, f"mask_ablation:{cid}")
                print(f"[Exp17D mask] Running {cid} ...", flush=True)
                wrapped = MaskControlledBackbone(
                    base,
                    mask_mode=mm,
                    split_idx=int(sp["split_idx"]),
                    upper_loops=int(k_loop),
                ).to(device)

                _, ev = _fit_and_eval_adapter(
                    wrapped,
                    task,
                    device=device,
                    train_steps=train_steps,
                    batch_size=batch_size,
                    beta=sp["beta"],
                    beta_heads=sp["beta_heads"],
                    pre_readout_rmsnorm=bool(sp["pre_rms"]),
                    seed=1740 + k_loop,
                    dry=dry,
                )
                rec = {
                    "cell_id": cid,
                    "model_id": mid,
                    "is_row_shuffle": mid.startswith("rowshuffle_"),
                    "mask_mode": mm,
                    "upper_loops": int(k_loop),
                    "split_idx": int(sp["split_idx"]),
                    "eval_l16": float(ev["eval_l16"]),
                    "eval_l32": float(ev["eval_l32"]),
                    "eval_l64": float(ev["eval_l64"]),
                    "train_final_loss": float(ev["train_final_loss"]),
                }
                _save_json(ipath, rec, out_dir, s3_sync_prefix)
                rows.append(rec)

        del base
        _cleanup_mem()

    # Check zero-leakage sanity on row_shuffle controls
    rs_min = min((r["eval_l64"] for r in rows if r["is_row_shuffle"]), default=1.0)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "phase": phase_name,
        "dry": bool(dry),
        "zero_leakage_rowshuffle_min_l64": float(rs_min),
        "zero_leakage_ok": bool(dry or rs_min > 0.70),
        "rows": rows,
    }
    _save_json(phase_path, payload, out_dir, s3_sync_prefix)
    return payload


# ---------------------------------------------------------------------------
# Phase 3: Bidirectional MLM Trap + Proteins C1a/C2 Thermodynamic Duality 2x2x4
# ---------------------------------------------------------------------------

def run_phase_mlm_and_duality(
    *,
    out_dir: Path,
    ckpt_dir: Path,
    s3_ckpt_prefix: str | None,
    s3_sync_prefix: str | None,
    device: torch.device,
    compute_dtype: torch.dtype,
    train_steps: int,
    batch_size: int,
    p2_train_steps: int = 300,
    dry: bool,
    resume: bool,
    t_start: float,
    max_minutes: float,
) -> dict[str, Any]:
    phase_name = "mlm_and_duality"
    phase_path = out_dir / f"{phase_name}.json"
    if resume and is_valid_json(phase_path):
        print(f"[Exp17D] Skipping completed {phase_name} (--resume)", flush=True)
        return _load_json(phase_path)

    items_dir = out_dir / phase_name / "items"
    items_dir.mkdir(parents=True, exist_ok=True)

    # Part A: Bidirectional MLM Trap (ESM-2 150M + RoBERTa-base)
    mlm_rows: list[dict[str, Any]] = []
    if dry:
        from transformers import EsmConfig, EsmModel, RobertaConfig, RobertaModel
        mlm_specs = [
            ("esm2_dry", lambda: EsmModel(EsmConfig(vocab_size=33, hidden_size=32, num_hidden_layers=3, num_attention_heads=4, intermediate_size=64, position_embedding_type="rotary")).eval(), "esm2"),
            ("roberta_dry", lambda: RobertaModel(RobertaConfig(vocab_size=64, hidden_size=32, num_hidden_layers=3, num_attention_heads=4, intermediate_size=64)).eval(), "roberta"),
        ]
    else:
        from transformers import AutoModel
        mlm_specs = [
            ("esm2_t30_150M", lambda: AutoModel.from_pretrained("facebook/esm2_t30_150M_UR50D").eval(), "esm2"),
            ("roberta_base", lambda: AutoModel.from_pretrained("FacebookAI/roberta-base").eval(), "roberta"),
        ]

    for mid, loader_fn, arch_tag in mlm_specs:
        ipath = items_dir / f"mlm_{mid}.json"
        if resume and is_valid_json(ipath):
            mlm_rows.append(_load_json(ipath))
            continue
        _check_watchdog(t_start, max_minutes, f"mlm:{mid}")
        print(f"[Exp17D mlm] Extracting Phi_Platonic for {mid} ...", flush=True)
        mod = loader_fn()
        c_layers = extract_encoder_canonical_layers(mod, arch_tag=arch_tag, l_ref=64)
        del mod
        _cleanup_mem()
        res = compute_phi_platonic_and_beta_eff(c_layers, l_ref=64)
        rec = {
            "model_id": mid,
            "arch": arch_tag,
            "is_bidirectional_mlm": True,
            "n_layers": len(c_layers),
            "phi_platonic": float(res["phi_platonic"]),
            "phi_kcomp_mask_agnostic": float(res["phi_kcomp"]),
            "phi_raw": float(res["phi_raw"]),
            "phi_wang_unsigned": float(res["phi_wang_unsigned"]),
            "phi_bento_single_head": float(res["phi_bento_single_head"]),
            "beta_eff": float(res["beta_eff"]),
            "tau_k_max": float(res["tau_k_max"]),
            "best_pair": res["best_pair"],
        }
        _save_json(ipath, rec, out_dir, s3_sync_prefix)
        mlm_rows.append(rec)

    # Part B: Proteins 1000M 2x2x4 Thermodynamic Duality Factorial (C1a vs C2 x rms0/1 x beta)
    prot_slice = _load_genesis_slice_or_lm(
        "proteins", 1000, ckpt_dir=ckpt_dir, s3_ckpt_prefix=s3_ckpt_prefix,
        compute_dtype=compute_dtype, device=device, dry=dry,
    )
    prot_rs = _load_genesis_slice_or_lm(
        "proteins", 1000, ckpt_dir=ckpt_dir, s3_ckpt_prefix=s3_ckpt_prefix,
        compute_dtype=compute_dtype, device=device, dry=dry, mode="row_shuffle",
    )
    c1a_task = InContextLinearRegressionTask(d=4 if dry else 8, noise_std=0.1)
    c2_task = InContextLDSTask(d=2 if dry else 4)
    top8_heads = [(1, 0), (2, 1)] if dry else list(PROTEINS_TOP8_IND_HEADS)
    betas = (1.0, 8.0) if dry else (1.0, 2.0, 4.0, 8.0)

    duality_rows: list[dict[str, Any]] = []
    for tname, task_obj in (("c1a", c1a_task), ("c2", c2_task)):
        for pre_rms in (False, True):
            for beta in betas:
                cid = f"proteins_duality_{tname}_b{beta}_rms{int(pre_rms)}"
                ipath = items_dir / f"{cid}.json"
                if resume and is_valid_json(ipath):
                    duality_rows.append(_load_json(ipath))
                    continue
                _check_watchdog(t_start, max_minutes, f"duality:{cid}")
                print(f"[Exp17D duality] Running {cid} ...", flush=True)
                _, ev = _fit_and_eval_adapter(
                    prot_slice,
                    task_obj,
                    device=device,
                    train_steps=train_steps,
                    batch_size=batch_size,
                    beta=beta,
                    beta_heads=top8_heads,
                    pre_readout_rmsnorm=pre_rms,
                    seed=1760,
                    dry=dry,
                )
                rec = {
                    "cell_id": cid,
                    "task": tname,
                    "beta": float(beta),
                    "pre_readout_rmsnorm": bool(pre_rms),
                    "is_row_shuffle": False,
                    "eval_l16": float(ev["eval_l16"]),
                    "eval_l32": float(ev["eval_l32"]),
                    "eval_l64": float(ev["eval_l64"]),
                    "mean_logit_rms": ev["beta_stats"].get("mean_logit_rms"),
                    "mean_attn_entropy": ev["beta_stats"].get("mean_attn_entropy"),
                }
                _save_json(ipath, rec, out_dir, s3_sync_prefix)
                duality_rows.append(rec)

    # RowShuffle C2 sanity at (b=1.0, rms=True) and (b=8.0, rms=False)
    for tag, beta_val, rms_val in (("rs_c2_b1_rms1", 1.0, True), ("rs_c2_b8_rms0", 8.0, False)):
        ipath = items_dir / f"{tag}.json"
        if resume and is_valid_json(ipath):
            duality_rows.append(_load_json(ipath))
        else:
            _, ev = _fit_and_eval_adapter(
                prot_rs, c2_task, device=device, train_steps=train_steps, batch_size=batch_size,
                beta=beta_val, beta_heads=top8_heads, pre_readout_rmsnorm=rms_val, seed=1761, dry=dry,
            )
            rec = {
                "cell_id": tag,
                "task": "c2",
                "beta": float(beta_val),
                "pre_readout_rmsnorm": bool(rms_val),
                "is_row_shuffle": True,
                "eval_l16": float(ev["eval_l16"]),
                "eval_l32": float(ev["eval_l32"]),
                "eval_l64": float(ev["eval_l64"]),
            }
            _save_json(ipath, rec, out_dir, s3_sync_prefix)
            duality_rows.append(rec)

    del prot_slice, prot_rs
    _cleanup_mem()

    payload = {
        "schema_version": SCHEMA_VERSION,
        "phase": phase_name,
        "dry": bool(dry),
        "mlm_trap": mlm_rows,
        "proteins_duality_factorial": duality_rows,
    }
    _save_json(phase_path, payload, out_dir, s3_sync_prefix)
    return payload


# ---------------------------------------------------------------------------
# Phase 4: Proteins 1000M n=5 Seed Reliability + Feynman<->Proteins(beta*) Stitch + Shuffled-P2 Knockouts
# ---------------------------------------------------------------------------

def run_phase_proteins_reliability_and_stitch(
    *,
    out_dir: Path,
    ckpt_dir: Path,
    s3_ckpt_prefix: str | None,
    s3_sync_prefix: str | None,
    device: torch.device,
    compute_dtype: torch.dtype,
    train_steps: int,
    batch_size: int,
    p2_train_steps: int = 300,
    dry: bool,
    resume: bool,
    t_start: float,
    max_minutes: float,
) -> dict[str, Any]:
    phase_name = "proteins_reliability_and_stitch"
    phase_path = out_dir / f"{phase_name}.json"
    if resume and is_valid_json(phase_path):
        print(f"[Exp17D] Skipping completed {phase_name} (--resume)", flush=True)
        return _load_json(phase_path)

    items_dir = out_dir / phase_name / "items"
    items_dir.mkdir(parents=True, exist_ok=True)

    c1a_task = InContextLinearRegressionTask(d=4 if dry else 8, noise_std=0.1)
    shuf_p2_task = ShuffledHaarLorenz63Task()
    top8_heads = [(1, 0), (2, 1)] if dry else list(PROTEINS_TOP8_IND_HEADS)

    prot_slice = _load_genesis_slice_or_lm(
        "proteins", 1000, ckpt_dir=ckpt_dir, s3_ckpt_prefix=s3_ckpt_prefix,
        compute_dtype=compute_dtype, device=device, dry=dry,
    )
    prot_rs = _load_genesis_slice_or_lm(
        "proteins", 1000, ckpt_dir=ckpt_dir, s3_ckpt_prefix=s3_ckpt_prefix,
        compute_dtype=compute_dtype, device=device, dry=dry, mode="row_shuffle",
    )

    # Part A: n=5 adapter seed reliability across lr in {3e-3, 1e-2} & beta in {1, 2, 4, 8}
    seeds = (17210, 17211) if dry else (17210, 17211, 17212, 17213, 17214)
    grid = (
        [(1.0, False, 1e-2), (8.0, False, 1e-2), (8.0, False, 3e-3)]
        if dry
        else [
            (1.0, False, 1e-2),
            (2.0, True, 1e-2),
            (4.0, False, 1e-2),
            (8.0, False, 1e-2),
            (8.0, False, 3e-3),
            (8.0, True, 3e-3),
        ]
    )
    rel_rows: list[dict[str, Any]] = []
    best_prot_b8_mod = None
    best_prot_b8_mse = float("inf")

    for beta_v, pre_rms, lr_v in grid:
        for sd in seeds:
            cid = f"prot_rel_b{beta_v}_rms{int(pre_rms)}_lr{lr_v:.0e}_s{sd}"
            ipath = items_dir / f"{cid}.json"
            need_best_mod = (abs(beta_v - 8.0) < 1e-6 and not pre_rms and best_prot_b8_mod is None)
            if resume and is_valid_json(ipath) and not need_best_mod:
                rec = _load_json(ipath)
                rel_rows.append(rec)
                continue
            _check_watchdog(t_start, max_minutes, f"prot_rel:{cid}")
            print(f"[Exp17D prot_rel] Running {cid} ...", flush=True)
            mod, ev = _fit_and_eval_adapter(
                prot_slice,
                c1a_task,
                device=device,
                train_steps=train_steps,
                batch_size=batch_size,
                lr=lr_v,
                beta=beta_v,
                beta_heads=top8_heads,
                pre_readout_rmsnorm=pre_rms,
                seed=sd,
                dry=dry,
            )
            rec = {
                "cell_id": cid,
                "is_row_shuffle": False,
                "beta": float(beta_v),
                "pre_readout_rmsnorm": bool(pre_rms),
                "lr": float(lr_v),
                "seed": int(sd),
                "eval_l16": float(ev["eval_l16"]),
                "eval_l32": float(ev["eval_l32"]),
                "eval_l64": float(ev["eval_l64"]),
                "unlocked": bool(ev["eval_l64"] < 0.50),
            }
            _save_json(ipath, rec, out_dir, s3_sync_prefix)
            rel_rows.append(rec)
            if abs(beta_v - 8.0) < 1e-6 and not pre_rms and float(ev["eval_l64"]) < best_prot_b8_mse:
                best_prot_b8_mse = float(ev["eval_l64"])
                best_prot_b8_mod = mod
            else:
                del mod

    # RowShuffle(Proteins) multi-seed null at beta=8.0, rms0, lr=3e-3
    rs_seeds = (17210,) if dry else (17210, 17211, 17212)
    for sd in rs_seeds:
        cid = f"prot_rs_b8.0_rms0_lr3e-03_s{sd}"
        ipath = items_dir / f"{cid}.json"
        if resume and is_valid_json(ipath):
            rel_rows.append(_load_json(ipath))
            continue
        _, ev = _fit_and_eval_adapter(
            prot_rs, c1a_task, device=device, train_steps=train_steps, batch_size=batch_size,
            lr=3e-3, beta=8.0, beta_heads=top8_heads, pre_readout_rmsnorm=False, seed=sd, dry=dry,
        )
        rec = {
            "cell_id": cid,
            "is_row_shuffle": True,
            "beta": 8.0,
            "pre_readout_rmsnorm": False,
            "lr": 3e-3,
            "seed": int(sd),
            "eval_l16": float(ev["eval_l16"]),
            "eval_l32": float(ev["eval_l32"]),
            "eval_l64": float(ev["eval_l64"]),
            "unlocked": bool(ev["eval_l64"] < 0.50),
        }
        _save_json(ipath, rec, out_dir, s3_sync_prefix)
        rel_rows.append(rec)

    del prot_rs
    _cleanup_mem()

    # Aggregate reliability table
    rel_agg: dict[str, dict[str, Any]] = {}
    for r in rel_rows:
        gk = f"{'rs_' if r['is_row_shuffle'] else ''}b{r['beta']}_rms{int(r['pre_readout_rmsnorm'])}_lr{r['lr']:.0e}"
        rel_agg.setdefault(gk, {"l64": [], "unlocked": []})
        rel_agg[gk]["l64"].append(float(r["eval_l64"]))
        rel_agg[gk]["unlocked"].append(bool(r["unlocked"]))
    rel_summary: dict[str, dict[str, Any]] = {}
    for gk, d in sorted(rel_agg.items()):
        vals = d["l64"]
        rel_summary[gk] = {
            "n": len(vals),
            "mean_l64": float(statistics.mean(vals)),
            "std_l64": float(statistics.stdev(vals)) if len(vals) >= 2 else 0.0,
            "median_l64": float(statistics.median(vals)),
            "min_l64": float(min(vals)),
            "max_l64": float(max(vals)),
            "pass_rate_lt_0p5": float(sum(d["unlocked"]) / max(len(vals), 1)),
        }

    # Part B: Direct Feynman v2 <-> Proteins 1000M (beta*=8.0) C1a Bidirectional Stitch (n_perm=50)
    st_path = items_dir / "feynman_vs_proteins_beta8_c1a_stitch.json"
    if resume and is_valid_json(st_path):
        fv2_prot_stitch = _load_json(st_path)
    else:
        _check_watchdog(t_start, max_minutes, "prot_rel:feynman_stitch")
        print("[Exp17D prot_rel] Running Feynman v2 <-> Proteins(beta*=8.0) C1a airtight stitch ...", flush=True)
        d_fv2 = 64 if dry else 512
        fv2_op = build_feynman_v2_operator(
            d_model=d_fv2, n_heads=8, head_dim=d_fv2 // 8, n_layers=4, compute_dtype=compute_dtype
        ).to(device)
        fv2_mod, _ = _fit_and_eval_adapter(
            fv2_op, c1a_task, device=device, train_steps=train_steps, batch_size=batch_size,
            lr=1e-2, pre_readout_rmsnorm=False, seed=17291, dry=dry,
        )
        if best_prot_b8_mod is None:
            best_prot_b8_mod, _ = _fit_and_eval_adapter(
                prot_slice, c1a_task, device=device, train_steps=train_steps, batch_size=batch_size,
                lr=3e-3, beta=8.0, beta_heads=top8_heads, pre_readout_rmsnorm=False, seed=17210, dry=dry,
            )
        pr_uncooled, _ = _fit_and_eval_adapter(
            prot_slice, c1a_task, device=device, train_steps=train_steps, batch_size=batch_size,
            lr=3e-3, beta=1.0, beta_heads=top8_heads, pre_readout_rmsnorm=False, seed=17292, dry=dry,
        )
        pr_probe = probe_heads_with_entropy(
            prot_slice, device=device, batch_size=4 if dry else 16, repeat_len=8 if dry else 24,
        )
        sp_pr = int(select_airtight_split("proteins_1000M", pr_probe, prot_slice.layer_indices)["split_local"])
        sp_fv2 = 1
        n_perm = 10 if dry else 50
        st_uncooled = evaluate_airtight_stitch(
            fv2_mod, pr_uncooled, c1a_task, sp_fv2, sp_pr,
            cal_length=8 if dry else 16, test_length=16 if dry else 64,
            n_cal=16 if dry else 256, n_test=16 if dry else 256,
            n_perm=n_perm, device=device, batch_size=8 if dry else batch_size,
        )
        with BetaScalingContext(best_prot_b8_mod, beta=8.0, target_heads=top8_heads):
            st_cooled = evaluate_airtight_stitch(
                fv2_mod, best_prot_b8_mod, c1a_task, sp_fv2, sp_pr,
                cal_length=8 if dry else 16, test_length=16 if dry else 64,
                n_cal=16 if dry else 256, n_test=16 if dry else 256,
                n_perm=n_perm, device=device, batch_size=8 if dry else batch_size,
            )
        fv2_prot_stitch = {
            "split_feynman_v2": sp_fv2,
            "split_proteins": sp_pr,
            "beta_star": 8.0,
            "best_prot_b8_l64": float(best_prot_b8_mse),
            "uncooled_beta1": st_uncooled,
            "cooled_beta8": st_cooled,
        }
        _save_json(st_path, fv2_prot_stitch, out_dir, s3_sync_prefix)
        del fv2_op, fv2_mod, pr_uncooled

    del prot_slice, best_prot_b8_mod
    _cleanup_mem()

    # Part C: Causal Shuffled-P2 Top-k Induction-Head Knockout (English 1000M + Feynman v2)
    shuf_ko: dict[str, Any] = {}
    eng_slice = _load_genesis_slice_or_lm(
        "english", 1000, ckpt_dir=ckpt_dir, s3_ckpt_prefix=s3_ckpt_prefix,
        compute_dtype=compute_dtype, device=device, dry=dry,
    )
    d_fv2 = 64 if dry else 512
    fv2_slice = build_feynman_v2_operator(
        d_model=d_fv2, n_heads=8, head_dim=d_fv2 // 8, n_layers=4, compute_dtype=compute_dtype
    ).to(device)
    for m_name, sl_obj, pre_rms in (("english_1000M", eng_slice, True), ("feynman_v2", fv2_slice, False)):
        kpath = items_dir / f"shuffled_p2_knockout_{m_name}.json"
        if resume and is_valid_json(kpath):
            shuf_ko[m_name] = _load_json(kpath)
            continue
        _check_watchdog(t_start, max_minutes, f"prot_rel:shuf_p2_ko:{m_name}")
        print(f"[Exp17D prot_rel] Running Shuffled-P2 causal knockout for {m_name} ...", flush=True)
        mod_p2, _ = _fit_and_eval_adapter(
            sl_obj, shuf_p2_task, device=device, train_steps=train_steps, batch_size=batch_size,
            lr=1e-2, pre_readout_rmsnorm=pre_rms, seed=17331, dry=dry,
        )
        hprobe = probe_heads_with_entropy(
            sl_obj, device=device, batch_size=4 if dry else 16, repeat_len=8 if dry else 24,
        )
        ko_res = run_c2_entropy_matched_knockout(
            mod_p2,
            hprobe,
            shuf_p2_task,
            k_values=(1, 2) if dry else (1, 2, 4, 8),
            n_random_draws=3 if dry else 10,
            eval_length=16 if dry else 64,
            eval_batches=2 if dry else 16,
            batch_size=min(batch_size, 8) if dry else batch_size,
            device=device,
        )
        _save_json(kpath, ko_res, out_dir, s3_sync_prefix)
        shuf_ko[m_name] = ko_res
        del mod_p2
    del eng_slice, fv2_slice
    _cleanup_mem()

    payload = {
        "schema_version": SCHEMA_VERSION,
        "phase": phase_name,
        "dry": bool(dry),
        "proteins_reliability_summary": rel_summary,
        "proteins_reliability_rows": rel_rows,
        "feynman_proteins_beta8_stitch": fv2_prot_stitch,
        "shuffled_p2_knockouts": shuf_ko,
    }
    _save_json(phase_path, payload, out_dir, s3_sync_prefix)
    return payload


# ---------------------------------------------------------------------------
# Phase 5: Out-of-Sample Unseen Open Architecture Phi_kcomp Generalization
# ---------------------------------------------------------------------------

def run_phase_oos_phi_generalization(
    *,
    out_dir: Path,
    s3_sync_prefix: str | None,
    device: torch.device,
    compute_dtype: torch.dtype,
    train_steps: int,
    batch_size: int,
    p2_train_steps: int = 300,
    dry: bool,
    resume: bool,
    t_start: float,
    max_minutes: float,
) -> dict[str, Any]:
    phase_name = "oos_phi_generalization"
    phase_path = out_dir / f"{phase_name}.json"
    if resume and is_valid_json(phase_path):
        print(f"[Exp17D] Skipping completed {phase_name} (--resume)", flush=True)
        return _load_json(phase_path)

    items_dir = out_dir / phase_name / "items"
    items_dir.mkdir(parents=True, exist_ok=True)

    c1a_task = InContextLinearRegressionTask(d=4 if dry else 8, noise_std=0.1)
    c2_task = InContextLDSTask(d=2 if dry else 4)

    if dry:
        from transformers import BertConfig, BertModel, LlamaConfig, LlamaModel, Qwen2Config, Qwen2Model

        specs = [
            {
                "model_id": "qwen25_dry",
                "kind": "causal_decoder",
                "expected_positive": True,
                "loader": lambda: Qwen2Model(Qwen2Config(
                    vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                    num_attention_heads=4, num_key_value_heads=2,
                )).eval(),
            },
            {
                "model_id": "smollm2_dry",
                "kind": "causal_decoder",
                "expected_positive": True,
                "loader": lambda: LlamaModel(LlamaConfig(
                    vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                    num_attention_heads=4, num_key_value_heads=2,
                )).eval(),
            },
            {
                "model_id": "bert_dry",
                "kind": "bidir_encoder",
                "arch_tag": "bert",
                "expected_positive": False,
                "loader": lambda: BertModel(BertConfig(
                    vocab_size=64, hidden_size=32, num_hidden_layers=3,
                    num_attention_heads=4, intermediate_size=64,
                )).eval(),
            },
        ]
    else:
        from transformers import AutoModel

        specs = [
            {
                "model_id": "qwen25_0.5b",
                "kind": "causal_decoder",
                "expected_positive": True,
                "loader": lambda: AutoModel.from_pretrained("Qwen/Qwen2.5-0.5B", torch_dtype=torch.float32).eval(),
            },
            {
                "model_id": "qwen25_1.5b",
                "kind": "causal_decoder",
                "expected_positive": True,
                "loader": lambda: AutoModel.from_pretrained("Qwen/Qwen2.5-1.5B", torch_dtype=torch.float32).eval(),
            },
            {
                "model_id": "smollm2_135m",
                "kind": "causal_decoder",
                "expected_positive": True,
                "loader": lambda: AutoModel.from_pretrained("HuggingFaceTB/SmolLM2-135M", torch_dtype=torch.float32).eval(),
            },
            {
                "model_id": "smollm2_360m",
                "kind": "causal_decoder",
                "expected_positive": True,
                "loader": lambda: AutoModel.from_pretrained("HuggingFaceTB/SmolLM2-360M", torch_dtype=torch.float32).eval(),
            },
            {
                "model_id": "bert_base_uncased",
                "kind": "bidir_encoder",
                "arch_tag": "bert",
                "expected_positive": False,
                "loader": lambda: AutoModel.from_pretrained("google-bert/bert-base-uncased").eval(),
            },
            {
                "model_id": "esm2_t12_35M",
                "kind": "bidir_encoder",
                "arch_tag": "esm2",
                "expected_positive": False,
                "loader": lambda: AutoModel.from_pretrained("facebook/esm2_t12_35M_UR50D").eval(),
            },
        ]

    rows: list[dict[str, Any]] = []
    for sp in specs:
        mid = str(sp["model_id"])
        ipath = items_dir / f"oos_{mid}.json"
        if resume and is_valid_json(ipath):
            rows.append(_load_json(ipath))
            continue
        _check_watchdog(t_start, max_minutes, f"oos_phi:{mid}")
        print(f"[Exp17D oos_phi] Evaluating unseen architecture {mid} ...", flush=True)
        mod = sp["loader"]()
        if sp["kind"] == "bidir_encoder":
            c_layers = extract_encoder_canonical_layers(mod, arch_tag=str(sp["arch_tag"]), l_ref=64)
            del mod
            _cleanup_mem()
            res = compute_phi_platonic_and_beta_eff(c_layers, l_ref=64)
            rec = {
                "model_id": mid,
                "kind": "bidir_encoder",
                "expected_positive": False,
                "n_layers": len(c_layers),
                "phi_kcomp": float(res["phi_kcomp"]),
                "phi_platonic": float(res["phi_platonic"]),
                "phi_wang_unsigned": float(res["phi_wang_unsigned"]),
                "phi_bento_single_head": float(res["phi_bento_single_head"]),
                "beta_eff": float(res["beta_eff"]),
                "tau_k_max": float(res["tau_k_max"]),
                "c1a_l64": None,
                "c2_l64": None,
                "rowshuffle_c1a_l64": None,
            }
        else:
            res = compute_phi_platonic_and_beta_eff(mod, l_ref=64)
            n_l = int(mod.config.num_hidden_layers)
            s0 = max(1, n_l // 4)
            s1 = max(s0 + 2, (3 * n_l) // 4)
            sl = FrozenHFSlice.from_hf_model(
                mod, s0, s1, compute_dtype=compute_dtype, mode="pretrained", zero_mlp=True,
            ).to(device)
            sl_rs = FrozenHFSlice.from_hf_model(
                mod, s0, s1, compute_dtype=compute_dtype, mode="row_shuffle", zero_mlp=True,
            ).to(device)
            del mod
            _cleanup_mem()

            _, c1a_ev = _fit_and_eval_adapter(
                sl, c1a_task, device=device, train_steps=train_steps, batch_size=batch_size,
                lr=1e-2, pre_readout_rmsnorm=True, seed=17401, dry=dry,
            )
            _, c2_ev = _fit_and_eval_adapter(
                sl, c2_task, device=device, train_steps=train_steps, batch_size=batch_size,
                lr=1e-2, pre_readout_rmsnorm=True, seed=17402, dry=dry,
            )
            _, rs_ev = _fit_and_eval_adapter(
                sl_rs, c1a_task, device=device, train_steps=train_steps, batch_size=batch_size,
                lr=1e-2, pre_readout_rmsnorm=True, seed=17403, dry=dry,
            )
            del sl, sl_rs
            _cleanup_mem()
            rec = {
                "model_id": mid,
                "kind": "causal_decoder",
                "expected_positive": True,
                "n_layers": n_l,
                "slice_bounds": [s0, s1],
                "phi_kcomp": float(res["phi_kcomp"]),
                "phi_platonic": float(res["phi_platonic"]),
                "phi_wang_unsigned": float(res["phi_wang_unsigned"]),
                "phi_bento_single_head": float(res["phi_bento_single_head"]),
                "beta_eff": float(res["beta_eff"]),
                "tau_k_max": float(res["tau_k_max"]),
                "c1a_l64": float(c1a_ev["eval_l64"]),
                "c2_l64": float(c2_ev["eval_l64"]),
                "rowshuffle_c1a_l64": float(rs_ev["eval_l64"]),
            }
        _save_json(ipath, rec, out_dir, s3_sync_prefix)
        rows.append(rec)

    payload = {
        "schema_version": SCHEMA_VERSION,
        "phase": phase_name,
        "dry": bool(dry),
        "n_models": len(rows),
        "rows": rows,
    }
    _save_json(phase_path, payload, out_dir, s3_sync_prefix)
    return payload


# ---------------------------------------------------------------------------
# Phase 6: Zero-Shot Finite-Temperature Prediction on Unseen SmolLM2 Family
# ---------------------------------------------------------------------------

def run_phase_smollm2_beta_prediction(
    *,
    out_dir: Path,
    s3_sync_prefix: str | None,
    device: torch.device,
    compute_dtype: torch.dtype,
    train_steps: int,
    batch_size: int,
    dry: bool,
    resume: bool,
    t_start: float,
    max_minutes: float,
) -> dict[str, Any]:
    """Test zero-shot finite-temperature unlock prediction on unseen SmolLM2-135M & 360M."""
    phase_name = "smollm2_beta_prediction"
    phase_path = out_dir / f"{phase_name}.json"
    if resume and is_valid_json(phase_path):
        print(f"[Exp17D] Skipping completed {phase_name} (--resume)", flush=True)
        return _load_json(phase_path)

    items_dir = out_dir / phase_name / "items"
    items_dir.mkdir(parents=True, exist_ok=True)
    c1a_task = InContextLinearRegressionTask(d=4 if dry else 8, noise_std=0.1)

    if dry:
        from transformers import LlamaConfig, LlamaModel
        specs = [
            (
                "smollm2_135m_dry",
                lambda: LlamaModel(LlamaConfig(
                    vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                    num_attention_heads=4, num_key_value_heads=2,
                )).eval(),
            ),
        ]
        betas = (0.5, 1.0, 4.0)
    else:
        from transformers import AutoModel
        specs = [
            ("smollm2_135m", lambda: AutoModel.from_pretrained("HuggingFaceTB/SmolLM2-135M", torch_dtype=torch.float32).eval()),
            ("smollm2_360m", lambda: AutoModel.from_pretrained("HuggingFaceTB/SmolLM2-360M", torch_dtype=torch.float32).eval()),
        ]
        betas = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)

    rows: list[dict[str, Any]] = []
    for mid, loader in specs:
        mod = loader()
        n_l = int(mod.config.num_hidden_layers)
        slices_to_test = (
            [("early_half", 0, max(2, n_l // 2)), ("mid50", max(1, n_l // 4), max(3, (3 * n_l) // 4))]
            if not dry
            else [("mid50", 1, 3)]
        )
        for stag, s0, s1 in slices_to_test:
            sl = FrozenHFSlice.from_hf_model(
                mod, s0, s1, compute_dtype=compute_dtype, mode="pretrained", zero_mlp=True,
            ).to(device)
            sl_rs = FrozenHFSlice.from_hf_model(
                mod, s0, s1, compute_dtype=compute_dtype, mode="row_shuffle", zero_mlp=True,
            ).to(device)
            for pre_rms in (False, True):
                for beta in betas:
                    cid = f"{mid}__{stag}__b{beta}__rms{int(pre_rms)}"
                    ipath = items_dir / f"{cid}.json"
                    if resume and is_valid_json(ipath):
                        rows.append(_load_json(ipath))
                        continue
                    _check_watchdog(t_start, max_minutes, f"smollm2_beta:{cid}")
                    print(f"[Exp17D smollm2_beta] Running {cid} ...", flush=True)
                    _, ev = _fit_and_eval_adapter(
                        sl, c1a_task, device=device, train_steps=train_steps, batch_size=batch_size,
                        lr=3e-3, beta=beta, beta_heads=None, pre_readout_rmsnorm=pre_rms, seed=17610, dry=dry,
                    )
                    rec = {
                        "cell_id": cid,
                        "model_id": mid,
                        "slice_tag": stag,
                        "slice_bounds": [s0, s1],
                        "beta": float(beta),
                        "pre_readout_rmsnorm": bool(pre_rms),
                        "is_row_shuffle": False,
                        "eval_l16": float(ev["eval_l16"]),
                        "eval_l32": float(ev["eval_l32"]),
                        "eval_l64": float(ev["eval_l64"]),
                        "mean_logit_rms": ev["beta_stats"].get("mean_logit_rms"),
                        "mean_attn_entropy": ev["beta_stats"].get("mean_attn_entropy"),
                    }
                    _save_json(ipath, rec, out_dir, s3_sync_prefix)
                    rows.append(rec)

            sub_rows = [r for r in rows if r["model_id"] == mid and r["slice_tag"] == stag and not r["is_row_shuffle"]]
            best_r = min(sub_rows, key=lambda r: r["eval_l64"])
            rs_cid = f"rs_{mid}__{stag}__b{best_r['beta']}__rms{int(best_r['pre_readout_rmsnorm'])}"
            rs_path = items_dir / f"{rs_cid}.json"
            if resume and is_valid_json(rs_path):
                rows.append(_load_json(rs_path))
            else:
                _, ev_rs = _fit_and_eval_adapter(
                    sl_rs, c1a_task, device=device, train_steps=train_steps, batch_size=batch_size,
                    lr=3e-3, beta=float(best_r["beta"]), beta_heads=None,
                    pre_readout_rmsnorm=bool(best_r["pre_readout_rmsnorm"]), seed=17611, dry=dry,
                )
                rs_rec = {
                    "cell_id": rs_cid,
                    "model_id": mid,
                    "slice_tag": stag,
                    "slice_bounds": [s0, s1],
                    "beta": float(best_r["beta"]),
                    "pre_readout_rmsnorm": bool(best_r["pre_readout_rmsnorm"]),
                    "is_row_shuffle": True,
                    "eval_l16": float(ev_rs["eval_l16"]),
                    "eval_l32": float(ev_rs["eval_l32"]),
                    "eval_l64": float(ev_rs["eval_l64"]),
                    "mean_logit_rms": ev_rs["beta_stats"].get("mean_logit_rms"),
                }
                _save_json(rs_path, rs_rec, out_dir, s3_sync_prefix)
                rows.append(rs_rec)
            del sl, sl_rs
            _cleanup_mem()
        del mod
        _cleanup_mem()

    payload = {
        "schema_version": SCHEMA_VERSION,
        "phase": phase_name,
        "dry": bool(dry),
        "n_cells": len(rows),
        "rows": rows,
    }
    _save_json(phase_path, payload, out_dir, s3_sync_prefix)
    return payload


class NativePEBackboneWrapper(nn.Module):
    """Parameter-free frozen pretrained Absolute-PE wrapper around ``FrozenHFSlice``.

    Adds the model's OWN frozen pretrained positional embeddings (GPT-2 ``wpe`` or OPT
    ``decoder.embed_positions``) scaled by ``1.0 / rms(wte)`` so ``h_adapter + pe_scaled``
    preserves the exact pretrained token-to-position RMS ratio under ``ScalarRMSMatcher(1.0)``.
    Exposes ``sub_slice``, ``layers``, ``hidden_size``, ``layer_indices`` so ``BetaScalingContext``,
    ``probe_heads_with_entropy``, and ``evaluate_airtight_stitch`` work out of the box!
    """

    def __init__(
        self,
        inner: FrozenHFSlice,
        pos_table: Tensor | None,
        *,
        add_pe_at_entry: bool = True,
    ):
        super().__init__()
        self.backbone = inner
        self.layers = inner.layers
        self.hidden_dim = int(getattr(inner, "hidden_dim", getattr(inner, "hidden_size", 0)))
        self.hidden_size = int(self.hidden_dim)
        self.n_layers = int(getattr(inner, "n_layers", len(inner.layers)))
        self.num_layers = int(self.n_layers)
        self.layer_indices = list(inner.layer_indices)
        self.compute_dtype = inner.compute_dtype
        self.add_pe_at_entry = bool(add_pe_at_entry and pos_table is not None)
        if pos_table is not None:
            self.register_buffer("pos_table", pos_table.detach().clone(), persistent=False)
        else:
            self.pos_table = None
        for p in self.parameters():
            p.requires_grad_(False)
        super().train(False)

    def train(self, mode: bool = True) -> "NativePEBackboneWrapper":
        return super().train(False)

    def sub_slice(self, local_start: int, local_end: int) -> "NativePEBackboneWrapper":
        sub_inner = self.backbone.sub_slice(local_start, local_end)
        # Only the entry half (local_start == 0) injects absolute PE; upper half receives
        # already-positioned activations from the lower half!
        return NativePEBackboneWrapper(
            sub_inner,
            self.pos_table if (self.add_pe_at_entry and int(local_start) == 0) else None,
            add_pe_at_entry=(self.add_pe_at_entry and int(local_start) == 0),
        )

    def forward(
        self,
        x: Tensor,
        position_ids: Tensor | None = None,
        tap_local_indices: Sequence[int] | None = None,
    ) -> Tensor | tuple[Tensor, dict[int, Tensor]]:
        if self.add_pe_at_entry and self.pos_table is not None:
            T = int(x.shape[1])
            pe = self.pos_table[:T].to(device=x.device, dtype=x.dtype).unsqueeze(0)
            x = x + pe
        if tap_local_indices is not None:
            return self.backbone(x, position_ids=position_ids, tap_local_indices=tap_local_indices)
        return self.backbone(x, position_ids=position_ids)


def _extract_scaled_native_pe(hf_model: nn.Module, max_len: int = 256) -> tuple[Tensor | None, float]:
    """Extract frozen pretrained absolute PE table scaled by ``1.0 / rms(wte)``."""
    wte = None
    pe_raw = None
    if hasattr(hf_model, "wpe") and hasattr(hf_model, "wte"):
        # GPT-2
        wte = hf_model.wte.weight.detach().float()
        pe_raw = hf_model.wpe.weight.detach().float()[:max_len]
    elif hasattr(hf_model, "transformer") and hasattr(hf_model.transformer, "wpe"):
        wte = hf_model.transformer.wte.weight.detach().float()
        pe_raw = hf_model.transformer.wpe.weight.detach().float()[:max_len]
    elif hasattr(hf_model, "decoder") and hasattr(hf_model.decoder, "embed_positions"):
        # OPT (offset = 2 for padding tokens!)
        wte = hf_model.decoder.embed_tokens.weight.detach().float()
        ep = hf_model.decoder.embed_positions
        offset = int(getattr(ep, "offset", 2))
        pe_raw = ep.weight.detach().float()[offset : offset + max_len]
    elif hasattr(hf_model, "model") and hasattr(hf_model.model, "decoder") and hasattr(hf_model.model.decoder, "embed_positions"):
        wte = hf_model.model.decoder.embed_tokens.weight.detach().float()
        ep = hf_model.model.decoder.embed_positions
        offset = int(getattr(ep, "offset", 2))
        pe_raw = ep.weight.detach().float()[offset : offset + max_len]

    if pe_raw is None or wte is None:
        return None, 0.0
    wte_rms = float(wte.pow(2).mean().sqrt().clamp_min(1e-6).item())
    pe_rms = float(pe_raw.pow(2).mean().sqrt().item())
    return (pe_raw / wte_rms).contiguous(), float(pe_rms / wte_rms)


ROPE_VS_ABSPOS_MODELS: tuple[dict[str, Any], ...] = (
    {"tag": "gpt2_medium", "repo": "openai-community/gpt2-medium", "pe_type": "abs_learned", "dry_arch": "gpt2"},
    {"tag": "opt_350m", "repo": "facebook/opt-350m", "pe_type": "abs_learned", "dry_arch": "opt"},
    {"tag": "gpt2_large", "repo": "openai-community/gpt2-large", "pe_type": "abs_learned", "dry_arch": "gpt2"},
    {"tag": "pythia_410m", "repo": "EleutherAI/pythia-410m", "pe_type": "rope", "dry_arch": "rope"},
    {"tag": "qwen25_0_5b", "repo": "Qwen/Qwen2.5-0.5B", "pe_type": "rope", "dry_arch": "rope"},
    {"tag": "qwen25_1_5b", "repo": "Qwen/Qwen2.5-1.5B", "pe_type": "rope", "dry_arch": "rope"},
)


def _load_rope_vs_abspos_model(
    spec: dict[str, Any],
    *,
    compute_dtype: torch.dtype,
    dry: bool,
) -> nn.Module:
    if dry:
        da = str(spec["dry_arch"])
        torch.manual_seed(17700 + len(str(spec["tag"])))
        if da == "gpt2":
            from transformers import GPT2Config, GPT2Model

            return GPT2Model(GPT2Config(vocab_size=64, n_embd=32, n_layer=4, n_head=4, n_positions=128)).eval()
        if da == "opt":
            from transformers import OPTConfig, OPTModel

            return OPTModel(
                OPTConfig(
                    vocab_size=64,
                    hidden_size=32,
                    ffn_dim=64,
                    num_hidden_layers=4,
                    num_attention_heads=4,
                    word_embed_proj_dim=32,
                    max_position_embeddings=128,
                )
            ).eval()
        from transformers import Qwen2Config, Qwen2Model

        return Qwen2Model(
            Qwen2Config(
                vocab_size=64,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=4,
                num_attention_heads=4,
                num_key_value_heads=4,
                max_position_embeddings=128,
            )
        ).eval()

    from transformers import AutoModel

    return AutoModel.from_pretrained(str(spec["repo"]), dtype=compute_dtype).eval()


def run_phase_rope_vs_abspos_disentanglement(
    *,
    out_dir: Path,
    s3_sync_prefix: str | None,
    device: torch.device,
    compute_dtype: torch.dtype,
    train_steps: int,
    batch_size: int,
    p2_train_steps: int = 300,
    dry: bool,
    resume: bool,
    t_start: float,
    max_minutes: float,
) -> dict[str, Any]:
    """Phase 7: Disentangle Audio Modality vs Missing RoPE via English Absolute-PE (GPT-2, OPT)
    vs Matched RoPE (Pythia-410M, Qwen2.5-0.5B/1.5B) + Feynman v2 Rigid Procrustes!
    """
    phase_name = "rope_vs_abspos_disentanglement"
    phase_dir = out_dir / phase_name
    items_dir = phase_dir / "items"
    items_dir.mkdir(parents=True, exist_ok=True)
    phase_path = out_dir / f"{phase_name}.json"

    c1a_task = InContextLinearRegressionTask(d=4 if dry else 8, noise_std=0.1)
    c2_task = InContextLDSTask(d=2 if dry else 4)
    shuf_p2_train = ShuffledHaarLorenz63Task(
        pool_size=32 if dry else 2048,
        pool_length=16 if dry else 64,
        pool_seed=17701,
        pool_device=str(device),
    )
    shuf_p2_eval = ShuffledHaarLorenz63Task(
        pool_size=32 if dry else 512,
        pool_length=16 if dry else 64,
        pool_seed=17799,
        pool_device=str(device),
    )

    # Pre-fit 0-SGD Feynman v2 reference ONCE for direct Rigid Procrustes stitching
    d_fv2 = 64 if dry else 512
    fv2_op = build_feynman_v2_operator(
        d_model=d_fv2, n_heads=8, head_dim=d_fv2 // 8, n_layers=4, compute_dtype=compute_dtype
    ).to(device)
    fv2_mod, fv2_ev = _fit_and_eval_adapter(
        fv2_op, c1a_task, device=device, train_steps=train_steps, batch_size=batch_size,
        lr=1e-2, pre_readout_rmsnorm=False, seed=17711, dry=dry,
    )

    specs = list(ROPE_VS_ABSPOS_MODELS[:4]) if dry else list(ROPE_VS_ABSPOS_MODELS)
    rows: list[dict[str, Any]] = []

    for spec in specs:
        tag = str(spec["tag"])
        item_path = items_dir / f"{tag}.json"
        if resume and is_valid_json(item_path):
            print(f"[Exp17D rope_vs_abspos] Skipping completed {tag} (--resume)", flush=True)
            rows.append(_load_json(item_path))
            continue

        _check_watchdog(t_start, max_minutes, f"rope_vs_abspos:{tag}")
        print(f"[Exp17D rope_vs_abspos] === Evaluating {tag} ({spec['repo']}, pe={spec['pe_type']}) ===", flush=True)
        m = _load_rope_vs_abspos_model(spec, compute_dtype=compute_dtype, dry=dry)
        phi_res = compute_phi_platonic_and_beta_eff(m, l_ref=64)
        pe_table, pe_wte_ratio = _extract_scaled_native_pe(m, max_len=256)

        n_lyrs = len(m.h) if hasattr(m, "h") else (len(m.decoder.layers) if hasattr(m, "decoder") else len(m.layers))
        sl_base = FrozenHFSlice.from_hf_model(m, 0, n_lyrs - 1, compute_dtype=compute_dtype, zero_mlp=True).to(device)
        sl_rs = FrozenHFSlice.from_hf_model(
            m, 0, n_lyrs - 1, compute_dtype=compute_dtype, zero_mlp=True, mode="row_shuffle"
        ).to(device)
        del m
        _cleanup_mem()

        # Build PE conditions: abs_learned gets (no_pe, native_pe, shuffled_pe); rope gets (rope,)
        conds: list[tuple[str, nn.Module]] = []
        if spec["pe_type"] == "abs_learned" and pe_table is not None:
            gen_p = torch.Generator(device="cpu").manual_seed(17777)
            shuf_pe = pe_table[torch.randperm(pe_table.shape[0], generator=gen_p)].contiguous()
            conds.append(("no_pe", sl_base))
            conds.append(("native_pe", NativePEBackboneWrapper(sl_base, pe_table, add_pe_at_entry=True).to(device)))
            conds.append(("shuffled_pe", NativePEBackboneWrapper(sl_base, shuf_pe, add_pe_at_entry=True).to(device)))
        else:
            conds.append(("rope", sl_base))

        cond_results: dict[str, Any] = {}
        best_c1a_mod = None
        best_c1a_name = ""
        best_c1a_mse = float("inf")
        best_c1a_bb = sl_base

        for cname, bb in conds:
            emp_rms = measure_empirical_logit_rms(
                bb, device=device, batch_size=4 if dry else 16, seq_len=16 if dry else 64
            )
            c1a_mod, c1a_ev = _fit_and_eval_adapter(
                bb, c1a_task, device=device, train_steps=train_steps, batch_size=batch_size,
                lr=1e-2, pre_readout_rmsnorm=True, seed=17721, dry=dry,
            )
            _, c2_ev = _fit_and_eval_adapter(
                bb, c2_task, device=device, train_steps=train_steps, batch_size=batch_size,
                lr=1e-2, pre_readout_rmsnorm=True, seed=17722, dry=dry,
            )
            _, p2_ev = _fit_and_eval_adapter(
                bb, shuf_p2_train, eval_task=shuf_p2_eval, device=device,
                train_steps=min(train_steps, p2_train_steps), batch_size=batch_size,
                lr=1e-2, pre_readout_rmsnorm=True, seed=17723, dry=dry,
            )
            cond_rec: dict[str, Any] = {
                "empirical_logit_rms": float(emp_rms["mean_logit_rms"]),
                "c1a_l16": float(c1a_ev["eval_l16"]),
                "c1a_l64": float(c1a_ev["eval_l64"]),
                "c2_l16": float(c2_ev["eval_l16"]),
                "c2_l64": float(c2_ev["eval_l64"]),
                "p2_shuf_l16": float(p2_ev["eval_l16"]),
                "p2_shuf_l64": float(p2_ev["eval_l64"]),
                "p2_shuf_length_gain": float(p2_ev["eval_l16"] - p2_ev["eval_l64"]),
            }
            # Beta temperature sweep on native_pe / rope to ensure cold/hot saturation never masks an operator
            if cname in ("native_pe", "rope"):
                beta_sweep: dict[str, float] = {"1.0": float(c1a_ev["eval_l64"])}
                for bval in ((0.5, 2.0) if dry else (0.5, 2.0, 4.0)):
                    _, bev = _fit_and_eval_adapter(
                        bb, c1a_task, device=device, train_steps=train_steps, batch_size=batch_size,
                        lr=1e-2, beta=float(bval), pre_readout_rmsnorm=True, seed=17725, dry=dry,
                    )
                    beta_sweep[str(bval)] = float(bev["eval_l64"])
                cond_rec["c1a_beta_sweep"] = beta_sweep

            cond_results[cname] = cond_rec
            if cname in ("native_pe", "rope") or float(c1a_ev["eval_l64"]) < best_c1a_mse:
                if best_c1a_name not in ("native_pe", "rope") or cname in ("native_pe", "rope"):
                    best_c1a_mod = c1a_mod
                    best_c1a_name = cname
                    best_c1a_mse = float(c1a_ev["eval_l64"])
                    best_c1a_bb = bb
            else:
                del c1a_mod

        # RowShuffle kill-switch
        _, rs_ev = _fit_and_eval_adapter(
            sl_rs, c1a_task, device=device, train_steps=train_steps, batch_size=batch_size,
            lr=1e-2, pre_readout_rmsnorm=True, seed=17729, dry=dry,
        )

        # Direct Zero-Ontology Airtight Rigid Procrustes (Feynman v2 <-> model) on best_c1a_mod
        assert best_c1a_mod is not None
        hprobe = probe_heads_with_entropy(
            best_c1a_bb, device=device, batch_size=4 if dry else 16, repeat_len=8 if dry else 24,
        )
        sp_m = int(select_airtight_split(tag, hprobe, best_c1a_bb.layer_indices)["split_local"])
        st = evaluate_airtight_stitch(
            fv2_mod,
            best_c1a_mod,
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

        rec = {
            "tag": tag,
            "repo": str(spec["repo"]),
            "pe_type": str(spec["pe_type"]),
            "n_layers": int(n_lyrs),
            "pe_to_wte_rms_ratio": float(pe_wte_ratio),
            "phi_kcomp": float(phi_res["phi_kcomp"]),
            "phi_platonic": float(phi_res["phi_platonic"]),
            "phi_wang_unsigned": float(phi_res["phi_wang_unsigned"]),
            "phi_bento_single_head": float(phi_res["phi_bento_single_head"]),
            "beta_eff": float(phi_res["beta_eff"]),
            "conditions": cond_results,
            "rowshuffle_c1a_l64": float(rs_ev["eval_l64"]),
            "feynman_v2_stitch": {
                "condition": best_c1a_name,
                "split_model": sp_m,
                "intact_fv2": float(st["intact_a"]),
                "intact_model": float(st["intact_b"]),
                "fv2_to_model_proc": st["a_to_b"]["procrustes"],
                "model_to_fv2_proc": st["b_to_a"]["procrustes"],
                "fv2_to_model_ridge": st["a_to_b"]["ridge"],
                "model_to_fv2_ridge": st["b_to_a"]["ridge"],
            },
        }
        _save_json(item_path, rec, out_dir, s3_sync_prefix)
        rows.append(rec)

        del sl_base, sl_rs, best_c1a_mod
        _cleanup_mem()
        if not dry:
            evict_hf_model_cache(str(spec["repo"]))

    del fv2_op, fv2_mod
    _cleanup_mem()

    payload = {
        "schema_version": SCHEMA_VERSION,
        "phase": phase_name,
        "dry": bool(dry),
        "intact_fv2_c1a_l64": float(fv2_ev["eval_l64"]),
        "rows": rows,
    }
    _save_json(phase_path, payload, out_dir, s3_sync_prefix)
    return payload


class _BloomAttnZeroMLPBlock(nn.Module):
    """Version-proof 0%-MLP BLOOM block supporting standard PyTorch forward pre/post hooks."""

    def __init__(self, blk: nn.Module, hidden_dim: int, num_heads: int) -> None:
        super().__init__()
        self.input_layernorm = blk.input_layernorm
        self.self_attention = blk.self_attention
        self.post_attention_layernorm = blk.post_attention_layernorm
        self.apply_residual_connection_post_layernorm = bool(
            getattr(blk, "apply_residual_connection_post_layernorm", False)
        )
        self.hidden_dim = int(hidden_dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.hidden_dim // self.num_heads

    def forward(
        self,
        h: Tensor,
        alibi_4d: Tensor | None = None,
        causal_mask_bool: Tensor | None = None,
    ) -> Tensor:
        B, T, D = h.shape
        H = self.num_heads
        hd = self.head_dim
        ln_out = self.input_layernorm(h)
        res = ln_out if self.apply_residual_connection_post_layernorm else h

        attn = self.self_attention
        fused = attn.query_key_value(ln_out).view(B, T, H, 3, hd)
        q = fused[..., 0, :].transpose(1, 2)
        k = fused[..., 1, :].transpose(1, 2)
        v = fused[..., 2, :].transpose(1, 2)

        inv_norm = float(getattr(attn, "inv_norm_factor", 1.0 / math.sqrt(hd)))
        scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) * inv_norm
        if alibi_4d is not None:
            beta = float(getattr(attn, "beta", 1.0))
            scores = scores + beta * alibi_4d
        if causal_mask_bool is not None:
            scores = scores.masked_fill(causal_mask_bool, float("-inf"))
        probs = F.softmax(scores, dim=-1).to(dtype=v.dtype)
        ctx = torch.matmul(probs, v).transpose(1, 2).reshape(B, T, D)
        attn_out = attn.dense(ctx) + res
        if self.apply_residual_connection_post_layernorm:
            return self.post_attention_layernorm(attn_out)
        return attn_out


class FrozenBloomAttnSlice(nn.Module):
    """Pure 0%-MLP ALiBi Attention slice of ``BloomModel`` (``bigscience/bloom-*``).

    Supports ``use_alibi=True`` (native ALiBi relative-slope bias) and ``use_alibi=False``
    (zeroed ALiBi bias -> permutation-equivariant NoPE negative control), ``mode='row_shuffle'``,
    and ``sub_slice(local_start, local_end)`` for exact Feynman v2 Rigid Procrustes stitching!
    """

    def __init__(
        self,
        layers: nn.ModuleList,
        hidden_dim: int,
        num_heads: int,
        layer_indices: list[int],
        *,
        compute_dtype: torch.dtype = torch.float32,
        use_alibi: bool = True,
        mode: str = "pretrained",
        shuffle_seed: int = 7,
    ):
        super().__init__()
        self.layers = layers
        self.hidden_dim = int(hidden_dim)
        self.hidden_size = int(hidden_dim)
        self.num_heads = int(num_heads)
        self.layer_indices = list(layer_indices)
        self.n_layers = len(layers)
        self.num_layers = self.n_layers
        self.compute_dtype = compute_dtype
        self.use_alibi = bool(use_alibi)
        self.mode = str(mode)
        self.shuffle_seed = int(shuffle_seed)

        if mode == "row_shuffle":
            import hashlib

            with torch.no_grad():
                for qname, mod in self.layers.named_modules():
                    if not isinstance(mod, nn.Linear):
                        continue
                    dig = hashlib.sha256(f"{shuffle_seed}::{qname}".encode()).digest()
                    gen = torch.Generator(device="cpu").manual_seed(int.from_bytes(dig[:8], "little") % (2**63 - 1))
                    perm = torch.randperm(mod.weight.shape[0], generator=gen).to(mod.weight.device)
                    mod.weight.data = mod.weight.data[perm].contiguous()
                    if mod.bias is not None:
                        mod.bias.data = mod.bias.data[perm].contiguous()

        self.layers.to(dtype=compute_dtype)
        for p in self.parameters():
            p.requires_grad_(False)
        super().train(False)

    @classmethod
    def from_bloom_model(
        cls,
        bloom_model: nn.Module,
        start: int,
        end: int,
        *,
        compute_dtype: torch.dtype = torch.float32,
        use_alibi: bool = True,
        mode: str = "pretrained",
        shuffle_seed: int = 7,
    ) -> "FrozenBloomAttnSlice":
        import copy as _copy

        idxs = list(range(int(start), int(end) + 1))
        hdim = int(bloom_model.config.hidden_size)
        nheads = int(bloom_model.config.n_head)
        copied = nn.ModuleList()
        for li in idxs:
            blk = _copy.deepcopy(bloom_model.h[li])
            copied.append(_BloomAttnZeroMLPBlock(blk, hdim, nheads))
        return cls(
            copied,
            hdim,
            nheads,
            idxs,
            compute_dtype=compute_dtype,
            use_alibi=use_alibi,
            mode=mode,
            shuffle_seed=shuffle_seed,
        )

    @staticmethod
    def _alibi_slopes(num_heads: int, device: torch.device) -> Tensor:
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

    def train(self, mode: bool = True) -> "FrozenBloomAttnSlice":
        return super().train(False)

    def sub_slice(self, local_start: int, local_end: int) -> "FrozenBloomAttnSlice":
        sub_layers = nn.ModuleList([self.layers[i] for i in range(int(local_start), int(local_end) + 1)])
        return FrozenBloomAttnSlice(
            sub_layers,
            self.hidden_dim,
            self.num_heads,
            self.layer_indices[int(local_start) : int(local_end) + 1],
            compute_dtype=self.compute_dtype,
            use_alibi=self.use_alibi,
            mode="pretrained",
        )

    def forward(
        self,
        x: Tensor,
        position_ids: Tensor | None = None,
        tap_local_indices: Sequence[int] | None = None,
    ) -> Tensor | tuple[Tensor, dict[int, Tensor]]:
        """Version-proof BLOOM 0%-MLP causal forward (identical across transformers 4.x and 5.x)."""
        del position_ids
        _, T, _ = x.shape
        H = self.num_heads
        h = x.to(dtype=self.compute_dtype)

        if self.use_alibi:
            slopes = self._alibi_slopes(H, h.device)  # [H]
            pos = torch.arange(T, dtype=torch.float32, device=h.device)  # [T]
            alibi_4d = (slopes[:, None] * pos[None, :]).view(1, H, 1, T)  # [1, H, 1, T] fp32
        else:
            alibi_4d = None

        causal_mask_bool = torch.triu(torch.ones((T, T), dtype=torch.bool, device=h.device), diagonal=1).view(1, 1, T, T)
        tap_set = {int(i) for i in tap_local_indices} if tap_local_indices is not None else None
        taps: dict[int, Tensor] = {}

        for li, blk in enumerate(self.layers):
            h = blk(h, alibi_4d, causal_mask_bool)
            if tap_set is not None and li in tap_set:
                taps[li] = h
        if tap_set is not None:
            return h, taps
        return h


def _build_partial_mlp_abspos_slice(
    hf_model: nn.Module,
    keep_mlp_layers: set[int],
    *,
    pe_table: Tensor | None,
    compute_dtype: torch.dtype,
) -> nn.Module:
    """Keep MLPs ONLY in ``keep_mlp_layers`` (e.g. ``{0,1}`` or ``{0,1,2,3}`` or all), zeroing all other MLPs!"""
    from studies.borrowed_geometry.lib.backbones import _replace_layer_mlp_with_zero

    n_lyrs = len(hf_model.h) if hasattr(hf_model, "h") else len(hf_model.decoder.layers)
    sl = FrozenHFSlice.from_hf_model(hf_model, 0, n_lyrs - 1, compute_dtype=compute_dtype, zero_mlp=False)
    for li, lyr in enumerate(sl.layers):
        if li not in keep_mlp_layers:
            _replace_layer_mlp_with_zero(lyr)
    for p in sl.parameters():
        p.requires_grad_(False)
    if pe_table is not None:
        return NativePEBackboneWrapper(sl, pe_table, add_pe_at_entry=True)
    return sl


def run_phase_alibi_and_early_mlp_anatomy(
    *,
    out_dir: Path,
    s3_sync_prefix: str | None,
    device: torch.device,
    compute_dtype: torch.dtype,
    train_steps: int,
    batch_size: int,
    p2_train_steps: int = 350,
    dry: bool,
    resume: bool,
    t_start: float,
    max_minutes: float,
) -> dict[str, Any]:
    """Phase 7b: Complete 3-Class Positional Symmetry Taxonomy!
      (1) ALiBi Relative Bias (BLOOM-560m & BLOOM-1b1): native ALiBi vs zero_alibi vs RowShuffle + Feynman v2 Rigid Procrustes!
      (2) GPT-2-Medium & OPT-350M Early-MLP Positional Decoding Test: 0%-MLP vs keep L0..1 MLPs vs keep L0..3 MLPs vs Intact 100% MLPs!
      (3) Memory-safe Qwen2.5-1.5B (fp16/bf16 on GPU, zero OOM) + Feynman v2 Rigid Procrustes!
    """
    phase_name = "alibi_and_early_mlp_anatomy"
    phase_dir = out_dir / phase_name
    items_dir = phase_dir / "items"
    items_dir.mkdir(parents=True, exist_ok=True)
    phase_path = out_dir / f"{phase_name}.json"

    c1a_task = InContextLinearRegressionTask(d=4 if dry else 8, noise_std=0.1)
    c2_task = InContextLDSTask(d=2 if dry else 4)
    shuf_p2_train = ShuffledHaarLorenz63Task(
        pool_size=32 if dry else 2048, pool_length=16 if dry else 64, pool_seed=17751, pool_device=str(device)
    )
    shuf_p2_eval = ShuffledHaarLorenz63Task(
        pool_size=32 if dry else 512, pool_length=16 if dry else 64, pool_seed=17759, pool_device=str(device)
    )

    d_fv2 = 64 if dry else 512
    fv2_op = build_feynman_v2_operator(
        d_model=d_fv2, n_heads=8, head_dim=d_fv2 // 8, n_layers=4, compute_dtype=compute_dtype
    ).to(device)
    fv2_mod, fv2_ev = _fit_and_eval_adapter(
        fv2_op, c1a_task, device=device, train_steps=train_steps, batch_size=batch_size,
        lr=1e-2, pre_readout_rmsnorm=False, seed=17761, dry=dry,
    )

    alibi_results: list[dict[str, Any]] = []
    bloom_specs = (
        [{"tag": "bloom_560m", "repo": "bigscience/bloom-560m"}]
        if dry
        else [
            {"tag": "bloom_560m", "repo": "bigscience/bloom-560m"},
            {"tag": "bloom_1b1", "repo": "bigscience/bloom-1b1"},
        ]
    )
    for bspec in bloom_specs:
        tag = bspec["tag"]
        ip = items_dir / f"{tag}.json"
        if resume and is_valid_json(ip):
            alibi_results.append(_load_json(ip))
            continue
        _check_watchdog(t_start, max_minutes, f"phase7b:{tag}")
        print(f"[Exp17D Phase7b] === Evaluating ALiBi {tag} ({bspec['repo']}) ===", flush=True)
        if dry:
            from transformers import BloomConfig, BloomModel

            load_dt = compute_dtype
            bm = BloomModel(BloomConfig(vocab_size=64, hidden_size=32, n_layer=4, n_head=4)).eval()
        else:
            from transformers import AutoModel

            load_dt = torch.float16 if (device.type == "cuda" and compute_dtype == torch.float32 and "1b1" in tag) else compute_dtype
            bm = AutoModel.from_pretrained(bspec["repo"], dtype=load_dt).eval()

        phi_res = compute_phi_platonic_and_beta_eff(bm, l_ref=64)
        n_lyrs = len(bm.h)
        sl_alibi = FrozenBloomAttnSlice.from_bloom_model(bm, 0, n_lyrs - 1, compute_dtype=load_dt, use_alibi=True).to(device)
        sl_zero = FrozenBloomAttnSlice.from_bloom_model(bm, 0, n_lyrs - 1, compute_dtype=load_dt, use_alibi=False).to(device)
        sl_rs = FrozenBloomAttnSlice.from_bloom_model(bm, 0, n_lyrs - 1, compute_dtype=load_dt, use_alibi=True, mode="row_shuffle").to(device)
        del bm
        _cleanup_mem()

        c1a_mod, c1a_alibi = _fit_and_eval_adapter(
            sl_alibi, c1a_task, device=device, train_steps=train_steps, batch_size=batch_size,
            lr=1e-2, pre_readout_rmsnorm=True, seed=17771, dry=dry,
        )
        _, c2_alibi = _fit_and_eval_adapter(
            sl_alibi, c2_task, device=device, train_steps=train_steps, batch_size=batch_size,
            lr=1e-2, pre_readout_rmsnorm=True, seed=17772, dry=dry,
        )
        _, p2_alibi = _fit_and_eval_adapter(
            sl_alibi, shuf_p2_train, eval_task=shuf_p2_eval, device=device,
            train_steps=min(train_steps, p2_train_steps), batch_size=batch_size,
            lr=1e-2, pre_readout_rmsnorm=True, seed=17773, dry=dry,
        )
        _, c1a_zero = _fit_and_eval_adapter(
            sl_zero, c1a_task, device=device, train_steps=train_steps, batch_size=batch_size,
            lr=1e-2, pre_readout_rmsnorm=True, seed=17774, dry=dry,
        )
        _, c2_zero = _fit_and_eval_adapter(
            sl_zero, c2_task, device=device, train_steps=train_steps, batch_size=batch_size,
            lr=1e-2, pre_readout_rmsnorm=True, seed=17775, dry=dry,
        )
        _, rs_ev = _fit_and_eval_adapter(
            sl_rs, c1a_task, device=device, train_steps=train_steps, batch_size=batch_size,
            lr=1e-2, pre_readout_rmsnorm=True, seed=17776, dry=dry,
        )

        # Direct Feynman v2 Rigid Procrustes (split at midpoint n_lyrs // 2 - 1)
        sp_m = max(0, (n_lyrs // 2) - 1)
        st = evaluate_airtight_stitch(
            fv2_mod, c1a_mod, c1a_task, 1, sp_m,
            cal_length=8 if dry else 16, test_length=16 if dry else 64,
            n_cal=16 if dry else 256, n_test=16 if dry else 256,
            n_perm=10 if dry else 50, device=device, batch_size=8 if dry else batch_size,
        )
        rec = {
            "tag": tag,
            "repo": bspec["repo"],
            "pe_type": "alibi",
            "n_layers": n_lyrs,
            "phi_kcomp": float(phi_res["phi_kcomp"]),
            "phi_platonic": float(phi_res["phi_platonic"]),
            "alibi": {
                "c1a_l16": float(c1a_alibi["eval_l16"]),
                "c1a_l64": float(c1a_alibi["eval_l64"]),
                "c2_l64": float(c2_alibi["eval_l64"]),
                "p2_shuf_l64": float(p2_alibi["eval_l64"]),
                "p2_shuf_gain": float(p2_alibi["eval_l16"] - p2_alibi["eval_l64"]),
            },
            "zero_alibi_ctrl": {
                "c1a_l64": float(c1a_zero["eval_l64"]),
                "c2_l64": float(c2_zero["eval_l64"]),
            },
            "rowshuffle_c1a_l64": float(rs_ev["eval_l64"]),
            "feynman_v2_stitch": {
                "split_model": sp_m,
                "intact_fv2": float(st["intact_a"]),
                "intact_model": float(st["intact_b"]),
                "fv2_to_model_proc": st["a_to_b"]["procrustes"],
                "model_to_fv2_proc": st["b_to_a"]["procrustes"],
            },
        }
        _save_json(ip, rec, out_dir, s3_sync_prefix)
        alibi_results.append(rec)
        del sl_alibi, sl_zero, sl_rs, c1a_mod
        _cleanup_mem()
        if not dry:
            evict_hf_model_cache(bspec["repo"])

    # Part 2: Early-MLP Positional Decoding Test on GPT-2-Medium & OPT-350M
    early_mlp_results: list[dict[str, Any]] = []
    abs_specs = [
        {"tag": "gpt2_medium_early_mlp", "repo": "openai-community/gpt2-medium", "dry_arch": "gpt2"},
        {"tag": "opt_350m_early_mlp", "repo": "facebook/opt-350m", "dry_arch": "opt"},
    ]
    for aspec in abs_specs:
        tag = aspec["tag"]
        ip = items_dir / f"{tag}.json"
        if resume and is_valid_json(ip):
            early_mlp_results.append(_load_json(ip))
            continue
        _check_watchdog(t_start, max_minutes, f"phase7b:{tag}")
        print(f"[Exp17D Phase7b] === Early-MLP Positional Decoding Test: {tag} ===", flush=True)
        m = _load_rope_vs_abspos_model(aspec, compute_dtype=compute_dtype, dry=dry)
        pe_table, _ = _extract_scaled_native_pe(m, max_len=256)
        n_lyrs = len(m.h) if hasattr(m, "h") else len(m.decoder.layers)

        regimes = (
            [("keep_L0_1", {0, 1}), ("intact_all_mlp", set(range(n_lyrs)))]
            if dry
            else [
                ("keep_L0_1", {0, 1}),
                ("keep_L0_3", {0, 1, 2, 3}),
                ("intact_all_mlp", set(range(n_lyrs))),
            ]
        )
        reg_out: dict[str, Any] = {}
        for rname, keep_set in regimes:
            bb = _build_partial_mlp_abspos_slice(m, keep_set, pe_table=pe_table, compute_dtype=compute_dtype).to(device)
            _, c1a_ev = _fit_and_eval_adapter(
                bb, c1a_task, device=device, train_steps=train_steps, batch_size=batch_size,
                lr=1e-2, pre_readout_rmsnorm=True, seed=17781, dry=dry,
            )
            _, c2_ev = _fit_and_eval_adapter(
                bb, c2_task, device=device, train_steps=train_steps, batch_size=batch_size,
                lr=1e-2, pre_readout_rmsnorm=True, seed=17782, dry=dry,
            )
            _, p2_ev = _fit_and_eval_adapter(
                bb, shuf_p2_train, eval_task=shuf_p2_eval, device=device,
                train_steps=min(train_steps, p2_train_steps), batch_size=batch_size,
                lr=1e-2, pre_readout_rmsnorm=True, seed=17783, dry=dry,
            )
            reg_out[rname] = {
                "n_kept_mlps": len(keep_set),
                "c1a_l16": float(c1a_ev["eval_l16"]),
                "c1a_l64": float(c1a_ev["eval_l64"]),
                "c2_l64": float(c2_ev["eval_l64"]),
                "p2_shuf_l64": float(p2_ev["eval_l64"]),
            }
            del bb
            _cleanup_mem()
        del m
        _cleanup_mem()
        rec = {"tag": tag, "repo": aspec["repo"], "n_layers": n_lyrs, "regimes": reg_out}
        _save_json(ip, rec, out_dir, s3_sync_prefix)
        early_mlp_results.append(rec)
        if not dry:
            evict_hf_model_cache(aspec["repo"])

    # Part 3: Memory-Safe Qwen2.5-1.5B Completion (fp16 on T4, zero CPU RAM spike!)
    q15_ip = items_dir / "qwen25_1_5b.json"
    if resume and is_valid_json(q15_ip):
        q15_rec = _load_json(q15_ip)
    else:
        _check_watchdog(t_start, max_minutes, "phase7b:qwen25_1_5b")
        print("[Exp17D Phase7b] === Evaluating memory-safe Qwen2.5-1.5B (RoPE) ===", flush=True)
        q_repo = "Qwen/Qwen2.5-1.5B"
        if dry:
            from transformers import Qwen2Config, Qwen2Model

            qm = Qwen2Model(
                Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=4)
            ).eval()
            phi_res = compute_phi_platonic_and_beta_eff(qm, l_ref=64)
            sl_q = FrozenHFSlice.from_hf_model(qm, 0, 3, compute_dtype=compute_dtype, zero_mlp=True).to(device)
            sl_q_rs = FrozenHFSlice.from_hf_model(qm, 0, 3, compute_dtype=compute_dtype, zero_mlp=True, mode="row_shuffle").to(device)
            n_lyrs_q = 4
            del qm
        else:
            # Load in fp16/bf16 on GPU, compute phi, then keep only 0%-MLP attention slices (< 3.5 GB CPU RAM!)
            from transformers import AutoModel

            q_dtype = torch.float16 if (device.type == "cuda" and compute_dtype == torch.float32) else compute_dtype
            qm = AutoModel.from_pretrained(q_repo, dtype=q_dtype).eval()
            phi_res = compute_phi_platonic_and_beta_eff(qm, l_ref=64)
            n_lyrs_q = len(qm.layers)
            sl_q = FrozenHFSlice.from_hf_model(qm, 0, n_lyrs_q - 1, compute_dtype=q_dtype, zero_mlp=True).to(device)
            sl_q_rs = FrozenHFSlice.from_hf_model(qm, 0, n_lyrs_q - 1, compute_dtype=q_dtype, zero_mlp=True, mode="row_shuffle").to(device)
            del qm
        _cleanup_mem()

        c1a_mod_q, c1a_q = _fit_and_eval_adapter(
            sl_q, c1a_task, device=device, train_steps=train_steps, batch_size=batch_size,
            lr=1e-2, pre_readout_rmsnorm=True, seed=17791, dry=dry,
        )
        _, c2_q = _fit_and_eval_adapter(
            sl_q, c2_task, device=device, train_steps=train_steps, batch_size=batch_size,
            lr=1e-2, pre_readout_rmsnorm=True, seed=17792, dry=dry,
        )
        _, p2_q = _fit_and_eval_adapter(
            sl_q, shuf_p2_train, eval_task=shuf_p2_eval, device=device,
            train_steps=min(train_steps, p2_train_steps), batch_size=batch_size,
            lr=1e-2, pre_readout_rmsnorm=True, seed=17793, dry=dry,
        )
        _, rs_q = _fit_and_eval_adapter(
            sl_q_rs, c1a_task, device=device, train_steps=train_steps, batch_size=batch_size,
            lr=1e-2, pre_readout_rmsnorm=True, seed=17794, dry=dry,
        )
        hprobe_q = probe_heads_with_entropy(sl_q, device=device, batch_size=4 if dry else 16, repeat_len=8 if dry else 24)
        sp_q = int(select_airtight_split("qwen25_1_5b", hprobe_q, sl_q.layer_indices)["split_local"])
        st_q = evaluate_airtight_stitch(
            fv2_mod, c1a_mod_q, c1a_task, 1, sp_q,
            cal_length=8 if dry else 16, test_length=16 if dry else 64,
            n_cal=16 if dry else 256, n_test=16 if dry else 256,
            n_perm=10 if dry else 50, device=device, batch_size=8 if dry else batch_size,
        )
        q15_rec = {
            "tag": "qwen25_1_5b",
            "repo": q_repo,
            "pe_type": "rope",
            "n_layers": n_lyrs_q,
            "phi_kcomp": float(phi_res["phi_kcomp"]),
            "phi_platonic": float(phi_res["phi_platonic"]),
            "c1a_l64": float(c1a_q["eval_l64"]),
            "c2_l64": float(c2_q["eval_l64"]),
            "p2_shuf_l64": float(p2_q["eval_l64"]),
            "p2_shuf_gain": float(p2_q["eval_l16"] - p2_q["eval_l64"]),
            "rowshuffle_c1a_l64": float(rs_q["eval_l64"]),
            "feynman_v2_stitch": {
                "split_model": sp_q,
                "intact_fv2": float(st_q["intact_a"]),
                "intact_model": float(st_q["intact_b"]),
                "fv2_to_model_proc": st_q["a_to_b"]["procrustes"],
                "model_to_fv2_proc": st_q["b_to_a"]["procrustes"],
            },
        }
        _save_json(q15_ip, q15_rec, out_dir, s3_sync_prefix)
        del sl_q, sl_q_rs, c1a_mod_q
        _cleanup_mem()
        if not dry:
            evict_hf_model_cache(q_repo)

    del fv2_op, fv2_mod
    _cleanup_mem()

    payload = {
        "schema_version": SCHEMA_VERSION,
        "phase": phase_name,
        "dry": bool(dry),
        "intact_fv2_c1a_l64": float(fv2_ev["eval_l64"]),
        "alibi_models": alibi_results,
        "abspos_early_mlp_tests": early_mlp_results,
        "qwen25_1_5b": q15_rec,
    }
    _save_json(phase_path, payload, out_dir, s3_sync_prefix)
    return payload


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Exp 17D: Colab Hard-Science Ablation Suite.")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--phases", nargs="+", default=["all"])
    p.add_argument("--multiseed-dir", default=None, help="Directory holding <universe>_s<seed>/<universe>_<tok>M.pt")
    p.add_argument("--ckpt-dir", default="/tmp/exp17d_ckpts")
    p.add_argument("--s3-ckpt-prefix", default=DEFAULT_S3_CKPT_PREFIX)
    p.add_argument("--s3-sync-prefix", default=None)
    p.add_argument("--device", default="auto")
    p.add_argument("--dtype", default="auto")
    p.add_argument("--train-steps", type=int, default=1200)
    p.add_argument("--p2-train-steps", type=int, default=300, help="RK4 P2 adapter steps in multiseed_eval (keeps 2-vCPU Colab fast)")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry", action="store_true")
    p.add_argument("--max-minutes", type=float, default=320.0)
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

    phases = list(CANONICAL_PHASES) if ("all" in args.phases) else list(args.phases)
    print(f"[Exp17D] phases={phases} device={device} dtype={compute_dtype} dry={args.dry}", flush=True)

    summary: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "experiment": "exp17d_colab_hard_science",
        "dry": bool(args.dry),
        "phases": {},
    }

    for ph in phases:
        if ph == "multiseed_eval":
            summary["phases"][ph] = run_phase_multiseed_eval(
                out_dir=out_dir,
                multiseed_dir=Path(args.multiseed_dir) if args.multiseed_dir else None,
                ckpt_dir=ckpt_dir,
                s3_ckpt_prefix=args.s3_ckpt_prefix,
                s3_sync_prefix=args.s3_sync_prefix,
                device=device,
                compute_dtype=compute_dtype,
                train_steps=args.train_steps,
                batch_size=args.batch_size,
                p2_train_steps=args.p2_train_steps,
                dry=args.dry,
                resume=args.resume,
                t_start=t_start,
                max_minutes=args.max_minutes,
            )
        elif ph == "mask_ablation":
            summary["phases"][ph] = run_phase_mask_ablation(
                out_dir=out_dir,
                ckpt_dir=ckpt_dir,
                s3_ckpt_prefix=args.s3_ckpt_prefix,
                s3_sync_prefix=args.s3_sync_prefix,
                device=device,
                compute_dtype=compute_dtype,
                train_steps=args.train_steps,
                batch_size=args.batch_size,
                dry=args.dry,
                resume=args.resume,
                t_start=t_start,
                max_minutes=args.max_minutes,
            )
        elif ph == "mlm_and_duality":
            summary["phases"][ph] = run_phase_mlm_and_duality(
                out_dir=out_dir,
                ckpt_dir=ckpt_dir,
                s3_ckpt_prefix=args.s3_ckpt_prefix,
                s3_sync_prefix=args.s3_sync_prefix,
                device=device,
                compute_dtype=compute_dtype,
                train_steps=args.train_steps,
                batch_size=args.batch_size,
                dry=args.dry,
                resume=args.resume,
                t_start=t_start,
                max_minutes=args.max_minutes,
            )
        elif ph == "proteins_reliability_and_stitch":
            summary["phases"][ph] = run_phase_proteins_reliability_and_stitch(
                out_dir=out_dir,
                ckpt_dir=ckpt_dir,
                s3_ckpt_prefix=args.s3_ckpt_prefix,
                s3_sync_prefix=args.s3_sync_prefix,
                device=device,
                compute_dtype=compute_dtype,
                train_steps=args.train_steps,
                batch_size=args.batch_size,
                dry=args.dry,
                resume=args.resume,
                t_start=t_start,
                max_minutes=args.max_minutes,
            )
        elif ph == "oos_phi_generalization":
            summary["phases"][ph] = run_phase_oos_phi_generalization(
                out_dir=out_dir,
                s3_sync_prefix=args.s3_sync_prefix,
                device=device,
                compute_dtype=compute_dtype,
                train_steps=args.train_steps,
                batch_size=args.batch_size,
                dry=args.dry,
                resume=args.resume,
                t_start=t_start,
                max_minutes=args.max_minutes,
            )
        elif ph == "smollm2_beta_prediction":
            summary["phases"][ph] = run_phase_smollm2_beta_prediction(
                out_dir=out_dir,
                s3_sync_prefix=args.s3_sync_prefix,
                device=device,
                compute_dtype=compute_dtype,
                train_steps=args.train_steps,
                batch_size=args.batch_size,
                dry=args.dry,
                resume=args.resume,
                t_start=t_start,
                max_minutes=args.max_minutes,
            )
        elif ph == "rope_vs_abspos_disentanglement":
            summary["phases"][ph] = run_phase_rope_vs_abspos_disentanglement(
                out_dir=out_dir,
                s3_sync_prefix=args.s3_sync_prefix,
                device=device,
                compute_dtype=compute_dtype,
                train_steps=args.train_steps,
                batch_size=args.batch_size,
                p2_train_steps=args.p2_train_steps,
                dry=args.dry,
                resume=args.resume,
                t_start=t_start,
                max_minutes=args.max_minutes,
            )
        elif ph == "alibi_and_early_mlp_anatomy":
            summary["phases"][ph] = run_phase_alibi_and_early_mlp_anatomy(
                out_dir=out_dir,
                s3_sync_prefix=args.s3_sync_prefix,
                device=device,
                compute_dtype=compute_dtype,
                train_steps=args.train_steps,
                batch_size=args.batch_size,
                p2_train_steps=args.p2_train_steps,
                dry=args.dry,
                resume=args.resume,
                t_start=t_start,
                max_minutes=args.max_minutes,
            )
        else:
            raise ValueError(f"Unknown phase {ph!r}")

    _save_json(out_dir / "summary.json", summary, out_dir, args.s3_sync_prefix)
    print(f"[Exp17D] DONE in {(time.time() - t_start)/60.0:.2f} min", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
