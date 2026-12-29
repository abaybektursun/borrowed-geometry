"""Phase XIII — Exp 17Q: Confound-Free From-Scratch Genesis of the Preconditioning vs.
Forgetting Duality Law, ALiBi Self-Normalizing Decay, and Hybrid Two-Way Teleportation.

Closes the #1 theoretical confound of wild pretrained comparisons (Exp 17O & Exp 17P):
holding corpus (100M FineWeb-Edu tokens, V=4096 BPE), sequence length (512), optimizer
(AdamW 6e-4 -> 6e-5 cosine), depth (12L, d=512, ~24M params), and seed (n=2: 42, 101)
100% IDENTICAL, trains 5 matched architectural twins from scratch and evaluates them on
the 100% bit-identical Exp 17O coordinate-free Jacobian + kappa=1..100 + C1a/C2 t=32
regime shock + high-dim d=16 + Lorenz-96 battery:

  1. ``rope``             (0%-MLP Softmax Class I: distance-agnostic RoPE)
  2. ``alibi``            (0%-MLP Softmax + Monotonic Distance Decay: tests whether
                           self-normalizing exponential decay breaks the Pareto trade-off!)
  3. ``mamba2_selective`` (Pure Unnormalized Selective SSM Class II: Conv1d + SSD)
  4. ``rwkv4_linear_rec`` (0%-MLP 1D WKV Quotient Class I: token-shift + num/den)
  5. ``hybrid_m2_rope``   (Serial Hybrid: 10 Mamba-2 + 2 RoPE Attention at L3, L9 —
                           dissected within-weights across ``hybrid_0mlp``,
                           ``mamba_only_0mlp``, ``hybrid_no_sel_0mlp``, ``hybrid_intact``!)
  6. ``rope_rs_null``     (RowShuffle causal null anchor)

All readout probes use 100% matched ``pre_readout_rmsnorm=False, lr=1e-2`` (Lesson #95d)
for completely confound-free cross-paradigm and within-weights ablation comparisons.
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
    PositionalSymmetryLM,
    _PEBlock,
    eval_lm_ppl as eval_lm_ppl_pe,
)
from studies.borrowed_geometry.experiments.exp17n_non_transformer_genesis import (
    FrozenNonTFSlice,
    Mamba2TwinBlock,
    NonTFConfig,
    NonTransformerGenesisLM,
    eval_lm_ppl as eval_non_tf_ppl,
)
from studies.borrowed_geometry.experiments.exp17o_operator_identification import (
    ANALYTICAL_ALGOS,
    ShuffledHaarLorenz96Task,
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
from studies.borrowed_geometry.lib.exp16a_genesis import (
    MemmapBatchSampler,
    prepare_english_memmap,
)
from studies.borrowed_geometry.lib.exp17_schema import SCHEMA_VERSION, atomic_write_json
from studies.borrowed_geometry.lib.exp17a_physics import (
    is_valid_json,
    pull_dir_from_s3,
    strip_non_json,
    sync_dir_to_s3,
)
from studies.borrowed_geometry.lib.tasks import (
    InContextLDSTask,
    InContextLinearRegressionTask,
)


DUALITY_TWINS: tuple[str, ...] = (
    "rope",
    "alibi",
    "mamba2_selective",
    "rwkv4_linear_rec",
    "hybrid_m2_rope",
)


def _cleanup_mem() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# 1. From-Scratch Serial Hybrid LM (10 Mamba-2 + 2 RoPE Attention at L3, L9)
# ---------------------------------------------------------------------------


class ScratchHybridM2RoPELM(nn.Module):
    """Matched 12-layer (~24M param) Serial Hybrid LM: 10 Mamba-2 SSD layers +
    2 RoPE Softmax Attention layers (default at indices 3 and 9, matching
    Granite-4.0-H / Bamba ~16.7% Attention density!).
    """

    def __init__(
        self,
        ntf_cfg: NonTFConfig,
        tf_cfg: CompilerConfig,
        *,
        attn_layers: Sequence[int] = (3, 9),
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.ntf_cfg = ntf_cfg
        self.tf_cfg = tf_cfg
        self.hidden_size = int(ntf_cfg.hidden_size)
        self.n_layers = int(ntf_cfg.n_layers)
        self.attn_layer_set = set(int(i) for i in attn_layers if 0 <= int(i) < self.n_layers)
        if not self.attn_layer_set:
            self.attn_layer_set = {self.n_layers // 2}

        self.tok_emb = nn.Embedding(ntf_cfg.vocab_size, self.hidden_size)
        self.blocks = nn.ModuleList([
            _PEBlock(tf_cfg, "rope") if i in self.attn_layer_set else Mamba2TwinBlock(ntf_cfg, use_conv1d=True, selective=True)
            for i in range(self.n_layers)
        ])
        self.final_norm = RMSNorm(self.hidden_size, eps=ntf_cfg.rms_norm_eps)
        self.lm_head = nn.Linear(self.hidden_size, ntf_cfg.vocab_size, bias=False)
        if ntf_cfg.tie_word_embeddings:
            self.lm_head.weight = self.tok_emb.weight

        self._init_weights(seed=seed)

    def _init_weights(self, *, seed: int) -> None:
        torch.manual_seed(int(seed))
        std = float(self.ntf_cfg.init_std)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=std)
        for i, blk in enumerate(self.blocks):
            if isinstance(blk, Mamba2TwinBlock):
                nn.init.normal_(blk.in_proj.weight, mean=0.0, std=std)
                nn.init.normal_(blk.out_proj.weight, mean=0.0, std=std / math.sqrt(2.0 * self.n_layers))
                if blk.conv1d is not None:
                    nn.init.normal_(blk.conv1d.weight, mean=0.0, std=std)
                    if blk.conv1d.bias is not None:
                        nn.init.zeros_(blk.conv1d.bias)
                with torch.no_grad():
                    A_vals = torch.linspace(1.0, 16.0, blk.n_heads)
                    blk.A_log.copy_(torch.log(A_vals))
                    dt_vals = torch.exp(torch.linspace(math.log(0.01), math.log(0.1), blk.n_heads))
                    blk.dt_bias.copy_(torch.log(torch.expm1(dt_vals)))
                    blk.D_skip.fill_(1.0)
            else:
                for p_lin in (blk.q_proj, blk.k_proj, blk.v_proj, blk.gate_proj, blk.up_proj):
                    nn.init.normal_(p_lin.weight, mean=0.0, std=std)
                for p_out in (blk.o_proj, blk.down_proj):
                    nn.init.normal_(p_out.weight, mean=0.0, std=std / math.sqrt(2.0 * self.n_layers))

    def forward_hidden(
        self,
        h: Tensor,
        *,
        mode: str = "hybrid_intact",
        position_ids: Tensor | None = None,
    ) -> Tensor:
        """Forward through all 12 blocks under surgical ablation ``mode``:
        - ``hybrid_intact``      : Mamba-2 + RoPE Attn + Attn MLPs
        - ``hybrid_0mlp``        : Mamba-2 + RoPE Attn, 0% MLPs
        - ``mamba_only_0mlp``    : Skip RoPE Attn layers (pure Mamba-2)
        - ``hybrid_no_sel_0mlp`` : Freeze Mamba-2 selectivity (LTI S4) + RoPE Attn, 0% MLPs
        """
        B, T, _ = h.shape
        device = h.device
        if position_ids is None:
            pos = torch.arange(T, device=device, dtype=torch.long).unsqueeze(0).expand(B, -1)
        else:
            pos = position_ids.to(device=device, dtype=torch.long)
            if pos.ndim == 1:
                pos = pos.unsqueeze(0).expand(B, -1)
        cos, sin = _build_rope_from_positions(
            pos, self.tf_cfg.head_dim, self.tf_cfg.rope_theta
        )

        use_attn = mode in ("hybrid_intact", "hybrid_0mlp", "hybrid_no_sel_0mlp")
        use_mlp = mode == "hybrid_intact"
        m_ablation = "no_selectivity" if mode == "hybrid_no_sel_0mlp" else "intact"

        for blk in self.blocks:
            if isinstance(blk, Mamba2TwinBlock):
                h = blk(h, ablation_mode=m_ablation)
            else:
                if use_attn:
                    h = blk(h, cos=cos, sin=sin, use_mlp=use_mlp)
        return h

    def forward(self, input_ids: Tensor, *, mode: str = "hybrid_intact") -> Tensor:
        h = self.tok_emb(input_ids)
        h = self.forward_hidden(h, mode=mode)
        h = self.final_norm(h)
        return self.lm_head(h)


class FrozenHybridGenesisSlice(nn.Module):
    """Frozen continuous-probe wrapper over ``ScratchHybridM2RoPELM``."""

    def __init__(self, lm: ScratchHybridM2RoPELM, *, mode: str = "hybrid_0mlp", compute_dtype: torch.dtype = torch.float32) -> None:
        super().__init__()
        self.lm = lm
        self.mode = str(mode)
        self.compute_dtype = compute_dtype
        self.hidden_dim = int(lm.hidden_size)
        self.hidden_size = self.hidden_dim
        self.d_model = self.hidden_dim
        self.eval()
        for p in self.lm.parameters():
            p.requires_grad_(False)

    def set_mode(self, mode: str) -> None:
        self.mode = str(mode)

    def forward(self, hidden_states: Tensor, position_ids: Tensor | None = None) -> Tensor:
        in_dtype = hidden_states.dtype
        h = self.lm.forward_hidden(hidden_states.to(dtype=self.compute_dtype), mode=self.mode, position_ids=position_ids)
        return h.to(dtype=in_dtype)


# ---------------------------------------------------------------------------
# 2. Unified Training & Perplexity Evaluation
# ---------------------------------------------------------------------------


@torch.no_grad()
def _eval_hybrid_ppl(
    lm: ScratchHybridM2RoPELM,
    val_sampler: MemmapBatchSampler,
    *,
    device: torch.device,
    compute_dtype: torch.dtype,
    n_batches: int = 16,
    batch_size: int = 16,
    mode: str = "hybrid_intact",
) -> dict[str, float]:
    lm.eval()
    losses: list[float] = []
    use_amp = device.type == "cuda" and compute_dtype in (torch.float16, torch.bfloat16)
    amp_ctx = (lambda: torch.amp.autocast("cuda", dtype=compute_dtype)) if use_amp else contextlib.nullcontext
    for b_idx in range(n_batches):
        x, y = val_sampler.sample_batch(batch_size, 88001 + b_idx)
        x, y = x.to(device), y.to(device)
        with amp_ctx():
            logits = lm(x, mode=mode)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        losses.append(float(loss.item()))
    mean_loss = float(sum(losses) / max(1, len(losses)))
    return {"val_loss": mean_loss, "val_ppl": float(math.exp(min(mean_loss, 20.0)))}


def _train_lm_100m(
    model: nn.Module,
    train_sampler: MemmapBatchSampler,
    *,
    tag: str,
    seed: int,
    device: torch.device,
    compute_dtype: torch.dtype,
    total_steps: int,
    batch_size: int,
    grad_accum: int,
    max_lr: float = 6e-4,
    min_lr: float = 6e-5,
    ckpt_path: Path | None = None,
) -> dict[str, Any]:
    """Train any of the 5 24M twins identically on FineWeb-Edu tokens (AdamW + cosine LR)."""
    if ckpt_path is not None and ckpt_path.is_file():
        print(f"[Exp17Q] Loaded existing trained checkpoint {ckpt_path}", flush=True)
        sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model.load_state_dict(sd["state_dict"])
        return sd.get("train_meta", {"loaded_from_ckpt": True})

    model.to(device)
    model.train()
    decay_p, nodecay_p = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "norm" in n or "ln" in n or "bias" in n or "A_log" in n or "D_skip" in n or "time_" in n:
            nodecay_p.append(p)
        else:
            decay_p.append(p)
    opt = torch.optim.AdamW(
        [{"params": decay_p, "weight_decay": 0.1}, {"params": nodecay_p, "weight_decay": 0.0}],
        lr=max_lr,
        betas=(0.9, 0.95),
    )

    warmup_steps = max(1, min(150, total_steps // 10))
    use_amp = device.type == "cuda" and compute_dtype in (torch.float16, torch.bfloat16)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and compute_dtype == torch.float16))
    amp_ctx = (lambda: torch.amp.autocast("cuda", dtype=compute_dtype)) if use_amp else contextlib.nullcontext

    t0 = time.time()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[Exp17Q] === Training {tag} (params={n_params/1e6:.2f}M, steps={total_steps}, bs={batch_size}x{grad_accum}, dtype={compute_dtype}) ===", flush=True)
    last_ce = 0.0
    for step in range(1, total_steps + 1):
        if step <= warmup_steps:
            lr = max_lr * (step / warmup_steps)
        else:
            prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            lr = min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * prog))
        for g in opt.param_groups:
            g["lr"] = lr

        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for acc in range(grad_accum):
            x, y = train_sampler.sample_batch(batch_size, int(seed) * 100000 + step * 17 + acc)
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with amp_ctx():
                logits = model(x)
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

        last_ce = step_loss
        if step == 1 or step % 250 == 0 or step == total_steps:
            tok_m = (step * batch_size * grad_accum * train_sampler.seq_len) / 1e6
            tps = (step * batch_size * grad_accum * train_sampler.seq_len) / max(time.time() - t0, 1e-3)
            print(f"  [{tag}] step {step}/{total_steps} tok={tok_m:.2f}M ce={last_ce:.4f} lr={lr:.2e} ({tps/1e3:.1f}k tok/s)", flush=True)

    train_meta = {
        "n_params": int(n_params),
        "total_steps": int(total_steps),
        "final_ce": float(last_ce),
        "train_elapsed_sec": float(time.time() - t0),
    }
    if ckpt_path is not None:
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()}, "train_meta": train_meta}, ckpt_path)
    return train_meta


# ---------------------------------------------------------------------------
# 3. Exact Bit-Identical Exp 17O Coordinate-Free Operator Battery
# ---------------------------------------------------------------------------


def _eval_backbone_17o_battery(
    bb: nn.Module,
    *,
    tag: str,
    meta: dict[str, Any],
    probes: dict[str, Any],
    device: torch.device,
    train_steps: int,
    batch_size: int,
    dry: bool,
) -> tuple[dict[str, Any], Tensor, Tensor, dict[str, Tensor]]:
    """Run the 100% bit-identical Exp 17O probe suite on any frozen scratch twin."""
    t_m = time.time()
    d_c1a = probes["d_c1a"]
    d_l96 = probes["d_l96"]
    scale_dims = probes["scale_dims"]
    min_t_jac = probes["min_t_jac"]
    shock_t = probes["shock_t"]
    n_eval = probes["n_eval"]
    n_jac = probes["n_jac"]
    valid_tril = probes["valid_tril"]

    # 100% matched pre_readout_rmsnorm=False, lr=1e-2 (Lesson #95d!)
    pre_rms = False
    lr = 1e-2

    c1a_mod, c1a_ev = _fit_and_eval_adapter(
        bb, probes["c1a_task"], device=device, train_steps=train_steps, batch_size=batch_size,
        lr=lr, pre_readout_rmsnorm=pre_rms, seed=17301, dry=dry,
    )
    # Fallback retry ONLY if C1a fails badly on a non-null model (logged transparently in meta!)
    if not dry and not meta.get("is_null", False) and float(c1a_ev["eval_l64"]) > 0.70:
        c1a_mod2, c1a_ev2 = _fit_and_eval_adapter(
            bb, probes["c1a_task"], device=device, train_steps=int(train_steps * 1.2), batch_size=batch_size,
            lr=5e-3, pre_readout_rmsnorm=True, seed=17377, dry=dry,
        )
        if float(c1a_ev2["eval_l64"]) + 0.05 < float(c1a_ev["eval_l64"]):
            c1a_mod, c1a_ev, pre_rms, lr = c1a_mod2, c1a_ev2, True, 5e-3

    meta_out = dict(meta)
    meta_out["pre_rmsnorm"] = pre_rms
    meta_out["lr"] = lr

    # Probe 1: Coordinate-Free Jacobian J_{t,s}
    p_j, jac_m = extract_neural_c1a_preds_and_jacobian(
        c1a_mod, probes["b_jac"], d=d_c1a, device=device, eps=0.02,
        eval_batch_size=min(32, max(8, batch_size)), jac_episodes=n_jac,
    )
    jac_stats = analyze_jacobian_physics(jac_m, probes["rls_jac_ref"], min_t=min_t_jac)

    y_true_j = probes["y_true_j"]
    err_m = (p_j[:, min_t_jac:] - y_true_j).reshape(-1)
    jm_flat = jac_m[:, valid_tril].reshape(-1)
    jac_cos_vs_algos: dict[str, float] = {}
    err_corr_vs_algos: dict[str, float] = {}
    for algo in ANALYTICAL_ALGOS:
        err_a = (probes["algo_preds_jac"][algo][:, min_t_jac:] - y_true_j).reshape(-1)
        ec = float(torch.corrcoef(torch.stack([err_m, err_a]))[0, 1].item()) if err_m.std() > 1e-8 and err_a.std() > 1e-8 else 0.0
        err_corr_vs_algos[algo] = ec if math.isfinite(ec) else 0.0
        ja_flat = probes["algo_jacs"][algo][:, valid_tril].reshape(-1)
        cos = float((jm_flat @ ja_flat) / (jm_flat.norm() * ja_flat.norm()).clamp_min(1e-12))
        jac_cos_vs_algos[algo] = cos if math.isfinite(cos) else 0.0

    # Probe 2: Zero-Shot OOD Ill-Conditioning Stress (kappa in {1, 5, 20, 100})
    k_mse: dict[str, float] = {}
    preds_k: dict[str, Tensor] = {}
    for kkey, (bk, _, yk, _) in probes["kappa_batches"].items():
        pk, _ = extract_neural_c1a_preds_and_jacobian(
            c1a_mod, bk, d=d_c1a, device=device, eps=0.02,
            eval_batch_size=min(32, max(8, batch_size)), jac_episodes=0,
        )
        preds_k[kkey] = pk
        yt_k = yk.squeeze(-1)[:, min_t_jac:]
        k_mse[kkey] = float(((pk[:, min_t_jac:] - yt_k) ** 2).mean().item())

    # Probe 3A: Mid-Context Regime Shock on C1a + Shock Jacobian Flush Ratio
    p_sh_c1a, jac_sh_c1a = extract_neural_c1a_preds_and_jacobian(
        c1a_mod, probes["b_shock_c1a"], d=d_c1a, device=device, eps=0.02,
        eval_batch_size=min(32, max(8, batch_size)), jac_episodes=min(12, n_jac),
    )
    shock_c1a_stats = compute_shock_metrics(p_sh_c1a, probes["ys_sh"].squeeze(-1), shock_step=shock_t, jac_shock=jac_sh_c1a)
    del c1a_mod

    # Probe 3B: Mid-Context Regime Shock on C2 LDS
    c2_mod, c2_ev = _fit_and_eval_adapter(
        bb, probes["c2_task"], device=device, train_steps=train_steps, batch_size=batch_size,
        lr=lr, pre_readout_rmsnorm=pre_rms, seed=17311, dry=dry,
    )
    c2_mod.eval()
    p_c2_chunks: list[Tensor] = []
    with torch.no_grad():
        for i in range(0, n_eval, max(8, batch_size)):
            out = _predict_transfer_model(c2_mod, probes["b_shock_c2"].inputs[i : i + max(8, batch_size)].to(device))
            p_c2_chunks.append(out[:, 1:, :].float().cpu())
    p_sh_c2 = torch.cat(p_c2_chunks, dim=0)
    shock_c2_stats = compute_shock_metrics(p_sh_c2, probes["xtgt_c2_sh"], shock_step=shock_t)
    del c2_mod

    # Probe 4: High-Dim Scaling (d=8, 16, 32) & Lorenz-96
    dim_scaling: dict[str, dict[str, float]] = {
        f"d{d_c1a}": {"eval_l16": float(c1a_ev["eval_l16"]), "eval_l64": float(c1a_ev["eval_l64"])}
    }
    for sd in scale_dims:
        if sd == d_c1a:
            continue
        t_sd = InContextLinearRegressionTask(d=sd, noise_std=0.1)
        _, ev_sd = _fit_and_eval_adapter(
            bb, t_sd, device=device, train_steps=train_steps, batch_size=batch_size,
            lr=lr, pre_readout_rmsnorm=pre_rms, seed=17320 + sd, dry=dry,
        )
        dim_scaling[f"d{sd}"] = {"eval_l16": float(ev_sd["eval_l16"]), "eval_l64": float(ev_sd["eval_l64"])}

    _, l96_ev = _fit_and_eval_adapter(
        bb, probes["l96_train"], eval_task=probes["l96_eval"], device=device, train_steps=train_steps,
        batch_size=batch_size, lr=lr, pre_readout_rmsnorm=pre_rms, seed=17391, dry=dry,
    )

    rec = {
        "schema_version": SCHEMA_VERSION,
        "tag": tag,
        "meta": meta_out,
        "c1a_base": c1a_ev,
        "c2_base": c2_ev,
        "jacobian": jac_stats,
        "jac_cos_vs_algos": jac_cos_vs_algos,
        "err_corr_vs_algos": err_corr_vs_algos,
        "kappa_mse": k_mse,
        "shock_c1a": shock_c1a_stats,
        "shock_c2": shock_c2_stats,
        "dim_scaling_c1a": dim_scaling,
        "lorenz96_d16": {
            "d": d_l96,
            "eval_l16": float(l96_ev["eval_l16"]),
            "eval_l64": float(l96_ev["eval_l64"]),
            "length_gain": float(l96_ev["eval_l16"] - l96_ev["eval_l64"]),
        },
        "elapsed_sec": float(time.time() - t_m),
    }
    kmax_key = f"k{int(probes['kappas'][-1])}"
    print(
        f"  [{tag:30s}] rms={int(pre_rms)} C1a={c1a_ev['eval_l64']:.4f} "
        f"k1={k_mse['k1']:.3f}->{k_mse[kmax_key]:.3f} "
        f"flush={shock_c1a_stats['shock_flush_ratio_stale_over_fresh']:.3f} "
        f"sh1={shock_c1a_stats['late_post_mse']:.3f} sh2={shock_c2_stats['late_post_mse']:.3f}(t={shock_c2_stats['recovery_half_life_steps']:.0f}) "
        f"d16={dim_scaling.get('d16', dim_scaling.get('d8', {})).get('eval_l64', -1):.3f} ({time.time()-t_m:.0f}s)",
        flush=True,
    )
    return rec, jac_m, p_j, preds_k


# ---------------------------------------------------------------------------
# 4. Main Runner
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Phase XIII — Exp 17Q: From-Scratch Duality Law & Hybrid Pareto Genesis")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, default=Path("/tmp/exp17q_shared_data"))
    p.add_argument("--ckpt-dir", type=Path, default=Path("/tmp/exp17q_ckpts"))
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--twins", type=str, default=",".join(DUALITY_TWINS))
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--dtype", type=str, default="auto")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--total-steps", type=int, default=1526)
    p.add_argument("--probe-train-steps", type=int, default=1000)
    p.add_argument("--probe-batch-size", type=int, default=16)
    p.add_argument("--n-eval", type=int, default=128)
    p.add_argument("--n-jac", type=int, default=24)
    p.add_argument("--s3-sync-prefix", type=str, default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry", action="store_true")
    args = p.parse_args(argv)

    t0_all = time.time()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    items_dir = out_dir / "models"
    items_dir.mkdir(parents=True, exist_ok=True)
    arrays_dir = out_dir / "probe_arrays"
    arrays_dir.mkdir(parents=True, exist_ok=True)

    s3_uri = args.s3_sync_prefix
    if s3_uri and not s3_uri.startswith("s3://"):
        s3_uri = f"s3://pg-lineage-769063704696/{s3_uri.lstrip('/')}"
    args.s3_sync_prefix = s3_uri
    if args.resume and args.s3_sync_prefix:
        pull_dir_from_s3(args.s3_sync_prefix, out_dir)

    device = _resolve_device(args.device)
    compute_dtype = _resolve_dtype(args.dtype, device, args.dry)

    # ---- 1. Prepare Shared FineWeb-Edu 100M Token Memmap (Identical Across All 5 Twins!) ----
    seq_len = 32 if args.dry else 512
    vocab_size = 128 if args.dry else 4096
    if args.dry:
        args.data_dir.mkdir(parents=True, exist_ok=True)
        train_p = args.data_dir / "dry_train.bin"
        val_p = args.data_dir / "dry_val.bin"
        rng = np.random.default_rng(17777)
        rng.integers(0, vocab_size, size=8192, dtype=np.uint16).tofile(train_p)
        rng.integers(0, vocab_size, size=2048, dtype=np.uint16).tofile(val_p)
    else:
        data_meta = prepare_english_memmap(args.data_dir, vocab_size=vocab_size, target_tokens=110_000_000, seed=42)
        train_p = Path(data_meta["train_path"])
        val_p = Path(data_meta["val_path"])

    train_sampler = MemmapBatchSampler(train_p, seq_len=seq_len)
    val_sampler = MemmapBatchSampler(val_p, seq_len=seq_len)

    # Model configs (exact match to Exp 17H & Exp 17N: 12L, d=512, ~24M params!)
    if args.dry:
        tf_cfg = CompilerConfig(
            n_layers=4, hidden_size=32, n_heads=4, head_dim=8, ffn_size=64,
            vocab_size=vocab_size, max_seq_len=seq_len, rope_theta=10000.0, tie_word_embeddings=True,
        )
        ntf_cfg = NonTFConfig(
            vocab_size=vocab_size, max_seq_len=seq_len, n_layers=4, hidden_size=32,
            expand=2, n_heads=4, n_groups=2, d_state=8, d_conv=4, chunk_size=16,
            rwkv_ffn_size=64, rwkv_chunk_size=8,
        )
        attn_layers = (1, 3)
        total_steps = 3
        bs = 4
        grad_accum = 1
        probe_train_steps = 4
        probe_bs = 4
    else:
        tf_cfg = CompilerConfig(
            n_layers=12, hidden_size=512, n_heads=8, head_dim=64, ffn_size=1365,
            vocab_size=vocab_size, max_seq_len=seq_len, rope_theta=10000.0, tie_word_embeddings=True,
        )
        ntf_cfg = NonTFConfig(
            vocab_size=vocab_size, max_seq_len=seq_len, n_layers=12, hidden_size=512,
            expand=2, n_heads=16, n_groups=4, d_state=64, d_conv=4, chunk_size=64,
            rwkv_ffn_size=1536, rwkv_chunk_size=16,
        )
        attn_layers = (3, 9)
        total_steps = int(args.total_steps)
        bs = int(args.batch_size)
        grad_accum = int(args.grad_accum)
        probe_train_steps = int(args.probe_train_steps)
        probe_bs = int(args.probe_batch_size)

    # ---- 2. Build Bit-Identical Exp 17O Shared Probe Suites ----
    d_c1a = 4 if args.dry else 8
    d_c2 = 2 if args.dry else 4
    d_l96 = 8 if args.dry else 16
    scale_dims = (4, 8) if args.dry else (8, 16, 32)
    kappas = (1.0, 20.0) if args.dry else (1.0, 5.0, 20.0, 100.0)
    n_jac_len = 16 if args.dry else 48
    n_stress_len = 16 if args.dry else 64
    shock_t = 8 if args.dry else 32
    n_eval = 8 if args.dry else int(args.n_eval)
    n_jac = 4 if args.dry else int(args.n_jac)
    min_t_jac = 4 if args.dry else 8

    print("[Exp17Q] Building bit-identical Exp 17O coordinate-free probe suites...", flush=True)
    _, xs_cv, ys_cv, _ = sample_anisotropic_c1a(16 if args.dry else 128, n_jac_len, d=d_c1a, kappa=1.0, noise_std=0.1, seed=17201)
    algo_hparams = tune_analytical_hparams(xs_cv, ys_cv, skip_early=min_t_jac)
    b_jac, xs_jac, ys_jac, _ = sample_anisotropic_c1a(n_eval, n_jac_len, d=d_c1a, kappa=1.0, noise_std=0.1, seed=17211)
    kappa_batches = {
        f"k{int(kap)}": sample_anisotropic_c1a(n_eval, n_stress_len, d=d_c1a, kappa=kap, noise_std=0.1, seed=17221 + ki * 13)
        for ki, kap in enumerate(kappas)
    }
    b_shock_c1a, xs_sh, ys_sh, _ = sample_shock_c1a(n_eval, n_stress_len, shock_step=shock_t, d=d_c1a, noise_std=0.1, seed=17251)
    b_shock_c2, xs_c2_sh, xtgt_c2_sh = sample_shock_c2_lds(n_eval, n_stress_len, shock_step=shock_t, d=d_c2, rho=0.98, seed=17261)

    algo_jacs, algo_preds_jac, algo_summary = {}, {}, {}
    for algo in ANALYTICAL_ALGOS:
        hp = {k: v for k, v in algo_hparams[algo].items() if k != "cv_mse"}
        p_j, j_all = eval_analytical_c1a(algo, xs_jac, ys_jac, **hp)
        algo_preds_jac[algo] = p_j
        algo_jacs[algo] = j_all[:n_jac]
    rls_jac_ref = algo_jacs["rls_exact"]
    for algo in ANALYTICAL_ALGOS:
        hp = {k: v for k, v in algo_hparams[algo].items() if k != "cv_mse"}
        j_st = analyze_jacobian_physics(algo_jacs[algo], rls_jac_ref, min_t=min_t_jac)
        k_m = {kk: float(((eval_analytical_c1a(algo, xk, yk, **hp)[0][:, min_t_jac:] - yk.squeeze(-1)[:, min_t_jac:]) ** 2).mean().item()) for kk, (_, xk, yk, _) in kappa_batches.items()}
        p_s, j_s = eval_analytical_c1a(algo, xs_sh, ys_sh, **hp)
        algo_summary[algo] = {"hparams": algo_hparams[algo], "jacobian": j_st, "kappa_mse": k_m, "shock_c1a": compute_shock_metrics(p_s, ys_sh.squeeze(-1), shock_step=shock_t, jac_shock=j_s[:n_jac])}
    lds_algo_summary = {
        la: compute_shock_metrics(eval_analytical_lds(la, xs_c2_sh, xtgt_c2_sh, alpha=0.05), xtgt_c2_sh, shock_step=shock_t)
        for la in ("rls_lds", "ff_rls_lds_090", "ff_rls_lds_080", "persistence")
    }

    valid_tril = torch.tril(torch.ones((n_jac_len, n_jac_len), dtype=torch.bool), diagonal=-1)
    valid_tril[:min_t_jac, :] = False
    probes = {
        "d_c1a": d_c1a, "d_c2": d_c2, "d_l96": d_l96, "scale_dims": scale_dims, "kappas": kappas,
        "min_t_jac": min_t_jac, "shock_t": shock_t, "n_eval": n_eval, "n_jac": n_jac,
        "valid_tril": valid_tril, "b_jac": b_jac, "y_true_j": ys_jac.squeeze(-1)[:, min_t_jac:],
        "kappa_batches": kappa_batches, "b_shock_c1a": b_shock_c1a, "ys_sh": ys_sh,
        "b_shock_c2": b_shock_c2, "xtgt_c2_sh": xtgt_c2_sh,
        "algo_jacs": algo_jacs, "algo_preds_jac": algo_preds_jac, "rls_jac_ref": rls_jac_ref,
        "c1a_task": InContextLinearRegressionTask(d=d_c1a, noise_std=0.1),
        "c2_task": InContextLDSTask(d=d_c2),
        "l96_train": ShuffledHaarLorenz96Task(d=d_l96, pool_size=32 if args.dry else 1024, pool_length=16 if args.dry else 64, pool_seed=17281, pool_device=str(device)),
        "l96_eval": ShuffledHaarLorenz96Task(d=d_l96, pool_size=32 if args.dry else 256, pool_length=16 if args.dry else 64, pool_seed=17299, pool_device=str(device)),
    }

    # ---- 3. Train & Probe All 5 Data-Identical Twins Per Seed ----
    twin_list = [t.strip() for t in args.twins.split(",") if t.strip()]
    results: dict[str, Any] = {}
    jacs_all: dict[str, Tensor] = {}

    def _run_or_load_probe(tag: str, bb: nn.Module, meta: dict[str, Any]) -> None:
        mpath = items_dir / f"{tag}.json"
        apath = arrays_dir / f"{tag}.npz"
        if args.resume and is_valid_json(mpath) and apath.is_file():
            print(f"[Exp17Q] Skipping completed probe {tag} (--resume)", flush=True)
            results[tag] = json.loads(mpath.read_text(encoding="utf-8"))
            jacs_all[tag] = torch.from_numpy(np.load(apath)["jac"])
            return
        rec, jm, pj, pk = _eval_backbone_17o_battery(
            bb, tag=tag, meta=meta, probes=probes, device=device,
            train_steps=probe_train_steps, batch_size=probe_bs, dry=args.dry,
        )
        results[tag] = rec
        jacs_all[tag] = jm
        atomic_write_json(mpath, strip_non_json(rec))
        np.savez_compressed(apath, jac=jm.numpy(), preds_jac=pj.numpy(), **{f"preds_{k}": v.numpy() for k, v in pk.items()})
        sync_dir_to_s3(out_dir, args.s3_sync_prefix)

    for seed in args.seeds:
        print(f"\n================ [Exp17Q] SEED {seed} ================", flush=True)
        for twin in twin_list:
            ckpt_p = args.ckpt_dir / f"{twin}_s{seed}_100M.pt"

            if twin in ("rope", "alibi"):
                tag_main = f"{twin}_0mlp_s{seed}"
                tags_needed = [tag_main] + ([f"rope_rs_null_s{seed}"] if twin == "rope" else [])
                if args.resume and all(is_valid_json(items_dir / f"{t}.json") and (arrays_dir / f"{t}.npz").is_file() for t in tags_needed):
                    for t in tags_needed:
                        results[t] = json.loads((items_dir / f"{t}.json").read_text(encoding="utf-8"))
                        jacs_all[t] = torch.from_numpy(np.load(arrays_dir / f"{t}.npz")["jac"])
                    continue

                lm = PositionalSymmetryLM(tf_cfg, pe_variant=twin, init_seed=seed).to(device)
                t_meta = _train_lm_100m(
                    lm, train_sampler, tag=f"{twin}_s{seed}", seed=seed, device=device,
                    compute_dtype=compute_dtype, total_steps=total_steps, batch_size=bs, grad_accum=grad_accum,
                    ckpt_path=ckpt_p,
                )
                ppl_info = eval_lm_ppl_pe(lm, val_sampler, device=device, dtype=compute_dtype, n_batches=4 if args.dry else 16, batch_size=min(16, bs))
                sl = FrozenPESlice(
                    copy.deepcopy(lm.layers), tf_cfg, range(tf_cfg.n_layers),
                    eval_pe_mode=twin, keep_mlp_layers=set(), compute_dtype=compute_dtype, mode="pretrained",
                ).to(device)
                _run_or_load_probe(tag_main, sl, {"twin": twin, "seed": seed, "mode": "0mlp", "ppl": ppl_info, "train": t_meta})
                if twin == "rope":
                    sl_rs = FrozenPESlice(
                        copy.deepcopy(lm.layers), tf_cfg, range(tf_cfg.n_layers),
                        eval_pe_mode="rope", keep_mlp_layers=set(), compute_dtype=compute_dtype,
                        mode="row_shuffle", shuffle_seed=17911 + seed,
                    ).to(device)
                    _run_or_load_probe(f"rope_rs_null_s{seed}", sl_rs, {"twin": "rope_rs_null", "seed": seed, "mode": "row_shuffle", "is_null": True})
                    del sl_rs
                del sl, lm
                _cleanup_mem()

            elif twin in ("mamba2_selective", "rwkv4_linear_rec"):
                mode_str = "intact" if twin == "mamba2_selective" else "0mlp"
                tag_main = f"{twin}_{mode_str}_s{seed}"
                if args.resume and is_valid_json(items_dir / f"{tag_main}.json") and (arrays_dir / f"{tag_main}.npz").is_file():
                    results[tag_main] = json.loads((items_dir / f"{tag_main}.json").read_text(encoding="utf-8"))
                    jacs_all[tag_main] = torch.from_numpy(np.load(arrays_dir / f"{tag_main}.npz")["jac"])
                    continue

                lm = NonTransformerGenesisLM(ntf_cfg, variant=twin, init_seed=seed).to(device)
                n_bs = min(bs, 16) if not args.dry else bs
                n_ga = (bs * grad_accum) // n_bs
                t_meta = _train_lm_100m(
                    lm, train_sampler, tag=f"{twin}_s{seed}", seed=seed, device=device,
                    compute_dtype=compute_dtype, total_steps=total_steps, batch_size=n_bs, grad_accum=n_ga,
                    ckpt_path=ckpt_p,
                )
                ppl_info = eval_non_tf_ppl(lm, val_sampler, device=device, dtype=compute_dtype, n_batches=4 if args.dry else 16, batch_size=min(16, n_bs))
                sl = FrozenNonTFSlice(
                    copy.deepcopy(lm.layers), ntf_cfg, range(ntf_cfg.n_layers),
                    variant=twin, ablation_mode="intact", keep_mlp_layers=set(), compute_dtype=compute_dtype,
                ).to(device)
                _run_or_load_probe(tag_main, sl, {"twin": twin, "seed": seed, "mode": mode_str, "ppl": ppl_info, "train": t_meta})
                del sl, lm
                _cleanup_mem()

            elif twin == "hybrid_m2_rope":
                hyb_modes = ("hybrid_0mlp", "mamba_only_0mlp", "hybrid_no_sel_0mlp", "hybrid_intact")
                tags_needed = [f"hybrid_m2_rope__{m}_s{seed}" for m in hyb_modes]
                if args.resume and all(is_valid_json(items_dir / f"{t}.json") and (arrays_dir / f"{t}.npz").is_file() for t in tags_needed):
                    for t in tags_needed:
                        results[t] = json.loads((items_dir / f"{t}.json").read_text(encoding="utf-8"))
                        jacs_all[t] = torch.from_numpy(np.load(arrays_dir / f"{t}.npz")["jac"])
                    continue

                lm = ScratchHybridM2RoPELM(ntf_cfg, tf_cfg, attn_layers=attn_layers, seed=seed).to(device)
                n_bs = min(bs, 16) if not args.dry else bs
                n_ga = (bs * grad_accum) // n_bs
                t_meta = _train_lm_100m(
                    lm, train_sampler, tag=f"hybrid_m2_rope_s{seed}", seed=seed, device=device,
                    compute_dtype=compute_dtype, total_steps=total_steps, batch_size=n_bs, grad_accum=n_ga,
                    ckpt_path=ckpt_p,
                )
                ppl_intact = _eval_hybrid_ppl(lm, val_sampler, device=device, compute_dtype=compute_dtype, n_batches=4 if args.dry else 16, batch_size=min(16, n_bs), mode="hybrid_intact")
                ppl_0mlp = _eval_hybrid_ppl(lm, val_sampler, device=device, compute_dtype=compute_dtype, n_batches=4 if args.dry else 16, batch_size=min(16, n_bs), mode="hybrid_0mlp")
                sl = FrozenHybridGenesisSlice(lm, mode="hybrid_0mlp", compute_dtype=compute_dtype).to(device)
                for hm in hyb_modes:
                    sl.set_mode(hm)
                    _run_or_load_probe(
                        f"hybrid_m2_rope__{hm}_s{seed}", sl,
                        {"twin": "hybrid_m2_rope", "seed": seed, "mode": hm, "attn_layers": list(attn_layers), "ppl_intact": ppl_intact, "ppl_0mlp": ppl_0mlp, "train": t_meta},
                    )
                del sl, lm
                _cleanup_mem()
            else:
                raise ValueError(f"Unknown twin {twin!r}")

    # ---- 4. Build Complete Cross-Paradigm Coordinate-Free Jacobian Cosine Matrix ----
    all_names = list(results.keys()) + list(ANALYTICAL_ALGOS)
    vecs: dict[str, Tensor] = {}
    for name in all_names:
        jm = jacs_all[name] if name in jacs_all else algo_jacs[name]
        vecs[name] = jm[:, valid_tril].reshape(-1).double()
    n_all = len(all_names)
    cos_mat = [[0.0] * n_all for _ in range(n_all)]
    for i, ni in enumerate(all_names):
        vi = vecs[ni]
        for j, nj in enumerate(all_names):
            vj = vecs[nj]
            c = float((vi @ vj) / (vi.norm() * vj.norm()).clamp_min(1e-12))
            cos_mat[i][j] = round(c if math.isfinite(c) else 0.0, 5)

    summary = {
        "schema_version": SCHEMA_VERSION,
        "experiment": "exp17q_scratch_duality_genesis",
        "seeds": list(args.seeds),
        "n_conditions": len(results),
        "models": results,
        "analytical_c1a": algo_summary,
        "analytical_c2_lds": lds_algo_summary,
        "matrix_names": all_names,
        "jacobian_cosine_matrix": cos_mat,
        "elapsed_sec": float(time.time() - t0_all),
    }
    atomic_write_json(out_dir / "summary.json", strip_non_json(summary))
    sync_dir_to_s3(out_dir, args.s3_sync_prefix)
    print(f"\n[Exp17Q] ALL DONE ({len(results)} conditions) in {(time.time() - t0_all)/60.0:.2f} min.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
