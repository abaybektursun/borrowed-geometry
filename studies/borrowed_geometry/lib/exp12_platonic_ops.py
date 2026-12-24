"""Experiment 12 Library: The Physics & Exact Identity of Platonic Operators.

Implements three mechanistic & constructive pillars in strict fp32/fp64:
  - **12A (Accidental Symmetry Enhancement & Thermodynamic beta-Sweep):**
    ``compute_head_isotropy_metrics``, ``evaluate_beta_sweep``,
    ``evaluate_discrete_assoc_beta_sweep``, and ``evaluate_taylor_replacement``.
  - **12B (Analytical Path-Signature Stitching, LLM <-> Pure Mathematics):**
    ``compute_chen_path_signature`` (strictly causal fp64-accumulated Chen signature)
    and ``stitch_path_signature_to_slice`` (closed-form SVD Ridge gauge map with
    all 3 mandatory internal controls).
  - **12C (Feynman Synthesis — < 5 MB Zero-Pretraining Analytical Platonic Operator):**
    ``FeynmanPlatonicOperator``, ``build_feynman_platonic_operator``, and
    ``build_row_shuffle_feynman_operator``.
"""
from __future__ import annotations

import copy
import hashlib
import math
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .backbones import RMSNorm, _apply_rope, _build_rope_from_positions
from .exp9_compiler import FrozenCompilerSlice, TinyCompilerLM, _effective_vocab, _resolve_attention_mode
from .geometry import (
    _batch_task_error,
    _check_finite,
    _compute_stitch_summary_metrics,
    _decode_from_backbone_exit,
    _model_readout_from_captured,
    _run_model_capture_layer_steps,
    _run_second_half_and_readout,
    _split_backbone_halves,
    fit_closed_form_ridge_stitch,
)
from .tasks import TaskBatch, derive_seed
from .transfer import LinearTransferModel, _compute_loss_and_metric, _rms_norm_paramfree

__all__ = [
    "FeynmanPlatonicOperator",
    "build_feynman_platonic_operator",
    "build_row_shuffle_feynman_operator",
    "compute_chen_path_signature",
    "compute_head_isotropy_metrics",
    "evaluate_beta_sweep",
    "evaluate_discrete_assoc_beta_sweep",
    "evaluate_taylor_replacement",
    "stitch_path_signature_to_slice",
]


# ---------------------------------------------------------------------------
# 12A — Accidental Symmetry Enhancement (S_V -> O(d)) & Thermodynamic beta-Sweep
# ---------------------------------------------------------------------------

def _extract_layers(model: nn.Module) -> nn.ModuleList:
    if hasattr(model, "layers") and isinstance(model.layers, nn.ModuleList):
        return model.layers
    bb = getattr(model, "backbone", None)
    if bb is not None and hasattr(bb, "layers") and isinstance(bb.layers, nn.ModuleList):
        return bb.layers
    raise ValueError(f"Model {type(model).__name__} does not expose a .layers ModuleList")


def _extract_attn_module(layer: nn.Module) -> nn.Module:
    for attr in ("self_attn", "attn", "attention"):
        sub = getattr(layer, attr, None)
        if isinstance(sub, nn.Module):
            inner = getattr(sub, "self", None)
            if isinstance(inner, nn.Module) and hasattr(inner, "query"):
                return sub
            return sub
    return layer


def _extract_linear_weight_out_in(mod: nn.Module) -> Tensor:
    """Return weight as fp64 [out_features, in_features], handling nn.Linear and GPT2 Conv1D."""
    w = mod.weight.detach().to(dtype=torch.float64, device="cpu")
    if isinstance(mod, nn.Linear):
        return w
    # HuggingFace Conv1D stores [in_features, out_features]
    if type(mod).__name__ == "Conv1D":
        return w.T.contiguous()
    return w


def _extract_layer_qkvo_weights(
    layer: nn.Module,
) -> tuple[Tensor, Tensor, Tensor, Tensor, int, int]:
    """Return ``(W_Q, W_K, W_V, W_O, n_heads, n_kv_heads)`` in fp64 ``[out, in]``.

    Supports:
      - Separate ``q_proj``, ``k_proj``, ``v_proj``, ``o_proj`` (TinyCompilerBlock,
        RoPETransformer, Qwen, Llama, OLMoE, FeynmanPlatonicOperator).
      - Fused ``qkv`` / ``qkv_proj`` / ``c_attn`` + ``o_proj`` / ``c_proj`` / ``proj``.
    """
    attn = _extract_attn_module(layer)

    # Determine head counts
    n_heads = getattr(attn, "n_heads", None)
    if n_heads is None:
        n_heads = getattr(attn, "num_heads", getattr(attn, "num_attention_heads", None))
    if n_heads is None:
        n_heads = getattr(layer, "n_heads", getattr(layer, "num_heads", None))
    if n_heads is None and hasattr(attn, "config"):
        n_heads = getattr(attn.config, "num_attention_heads", None)

    n_kv_heads = getattr(attn, "num_key_value_heads", getattr(attn, "n_kv_heads", None))
    if n_kv_heads is None and hasattr(attn, "config"):
        n_kv_heads = getattr(attn.config, "num_key_value_heads", None)

    # Path 1: Separate projections
    if all(hasattr(attn, name) for name in ("q_proj", "k_proj", "v_proj", "o_proj")):
        Wq = _extract_linear_weight_out_in(attn.q_proj)
        Wk = _extract_linear_weight_out_in(attn.k_proj)
        Wv = _extract_linear_weight_out_in(attn.v_proj)
        Wo = _extract_linear_weight_out_in(attn.o_proj)
    else:
        # Path 2: Fused QKV projection
        qkv_mod = None
        for qkv_name in ("qkv", "qkv_proj", "c_attn", "query_key_value"):
            if hasattr(attn, qkv_name):
                qkv_mod = getattr(attn, qkv_name)
                break
        o_mod = None
        for o_name in ("o_proj", "c_proj", "proj", "out_proj", "dense"):
            if hasattr(attn, o_name):
                o_mod = getattr(attn, o_name)
                break
        if qkv_mod is None or o_mod is None:
            raise ValueError(
                f"Cannot extract Q/K/V/O weights from layer {type(layer).__name__} "
                f"(attn={type(attn).__name__})"
            )
        Wqkv = _extract_linear_weight_out_in(qkv_mod)
        Wo = _extract_linear_weight_out_in(o_mod)
        d_in = int(Wqkv.shape[1])
        total_out = int(Wqkv.shape[0])
        if total_out % 3 == 0 and (n_kv_heads is None or n_kv_heads == n_heads):
            chunk = total_out // 3
            Wq, Wk, Wv = Wqkv[:chunk], Wqkv[chunk : 2 * chunk], Wqkv[2 * chunk :]
        elif n_heads is not None and n_kv_heads is not None:
            head_dim = int(Wo.shape[1]) // int(n_heads)
            q_out = int(n_heads) * head_dim
            kv_out = int(n_kv_heads) * head_dim
            if q_out + 2 * kv_out != total_out:
                raise ValueError(
                    f"Fused QKV shape mismatch: total_out={total_out}, expected {q_out + 2 * kv_out}"
                )
            Wq = Wqkv[:q_out]
            Wk = Wqkv[q_out : q_out + kv_out]
            Wv = Wqkv[q_out + kv_out :]
        else:
            raise ValueError(
                f"Ambiguous fused QKV weight shape {tuple(Wqkv.shape)} with d_in={d_in}"
            )

    if n_heads is None:
        head_dim = getattr(attn, "head_dim", getattr(layer, "head_dim", None))
        if head_dim is not None and int(Wq.shape[0]) % int(head_dim) == 0:
            n_heads = int(Wq.shape[0]) // int(head_dim)
        else:
            raise ValueError(f"Could not infer n_heads for layer {type(layer).__name__}")
    n_heads_i = int(n_heads)
    if n_kv_heads is None:
        head_dim = int(Wq.shape[0]) // n_heads_i
        n_kv_heads_i = int(Wk.shape[0]) // head_dim
    else:
        n_kv_heads_i = int(n_kv_heads)

    return Wq, Wk, Wv, Wo, n_heads_i, n_kv_heads_i


def _bilateral_spectral_isotropy(A: Tensor, B: Tensor) -> dict[str, float]:
    """Compute exact fp64 spectral & Schur-isotropy metrics for ``M = A @ B.T``.

    Uses reduced QR factorization ``A = Q_A R_A``, ``B = Q_B R_B`` so that the
    nonzero singular values of ``M = A B^T`` equal the singular values of the tiny
    ``r x r`` core ``C = R_A R_B^T`` (exact to fp64 machine precision, O(d * r^2)).

    Args:
        A: ``[d, r_col]`` fp64 tensor (e.g. ``W_Q_h.T`` or ``W_O_h``).
        B: ``[d, r_col]`` fp64 tensor (e.g. ``W_K_h.T`` or ``W_V_h.T``).
    """
    if A.ndim != 2 or B.ndim != 2 or A.shape != B.shape:
        raise ValueError(f"Expected matching 2D matrices [d, r_col], got {tuple(A.shape)} and {tuple(B.shape)}")
    _check_finite(A, "A")
    _check_finite(B, "B")

    d, r_col = int(A.shape[0]), int(A.shape[1])
    r = min(d, r_col)
    if r < 1:
        raise ValueError(f"Degenerate matrix shape {tuple(A.shape)}")

    # Exact trace(A @ B.T) = sum(A * B)
    trace_val = float((A * B).sum().item())

    # Exact nonzero singular values via reduced QR
    _, R_a = torch.linalg.qr(A, mode="reduced")  # [r, r_col]
    _, R_b = torch.linalg.qr(B, mode="reduced")  # [r, r_col]
    core = R_a @ R_b.T  # [r, r]
    sv = torch.linalg.svdvals(core).clamp_min(0.0)  # [r], descending
    frob = float(torch.linalg.norm(sv).item())

    if frob <= 1e-15:
        return {
            "rank_cap": int(r),
            "erank": 0.0,
            "sv_cv": 0.0,
            "identity_alignment": 0.0,
            "abs_identity_alignment": 0.0,
            "frobenius_norm": 0.0,
            "trace": 0.0,
        }

    sv_sum = float(sv.sum().item())
    if sv_sum <= 1e-15:
        erank = 0.0
        sv_cv = 0.0
    else:
        p = sv / sv_sum
        p_pos = p[p > 1e-30]
        entropy = float(-(p_pos * p_pos.log()).sum().item())
        erank = float(math.exp(entropy))
        sv_mean = sv_sum / float(r)
        sv_std = float(sv.std(unbiased=False).item())
        sv_cv = float(sv_std / sv_mean) if sv_mean > 1e-15 else 0.0

    id_align = float(trace_val / (frob * math.sqrt(float(r))))
    return {
        "rank_cap": int(r),
        "erank": erank,
        "sv_cv": sv_cv,
        "identity_alignment": id_align,
        "abs_identity_alignment": abs(id_align),
        "frobenius_norm": frob,
        "trace": trace_val,
    }


@torch.no_grad()
def compute_head_isotropy_metrics(model: nn.Module) -> dict[str, Any]:
    """Compute fp64 SVD isotropy & Schur's Lemma identity alignment for every ``(layer, head)``.

    For each head ``h`` in each layer ``l``, computes metrics on both:
      - ``M_QK = W_Q^(h)^T W_K^(h)``
      - ``M_OV = W_O^(h) W_V^(h)``
    returning ``erank``, ``sv_cv`` (singular-value std/mean on top-``r``), and
    ``identity_alignment = tr(M) / (||M||_F * sqrt(r))`` (exact ``1.0`` for any
    rank-``r`` scaled orthogonal projector / identity matrix).
    """
    layers = _extract_layers(model)
    per_layer: list[list[dict[str, Any]]] = []

    qk_eranks: list[float] = []
    ov_eranks: list[float] = []
    qk_cvs: list[float] = []
    ov_cvs: list[float] = []
    qk_aligns: list[float] = []
    ov_aligns: list[float] = []
    qk_abs_aligns: list[float] = []
    ov_abs_aligns: list[float] = []

    for li, layer in enumerate(layers):
        Wq, Wk, Wv, Wo, n_heads, n_kv_heads = _extract_layer_qkvo_weights(layer)
        head_dim_q = int(Wq.shape[0]) // n_heads
        head_dim_k = int(Wk.shape[0]) // n_kv_heads
        head_dim_v = int(Wv.shape[0]) // n_kv_heads
        if head_dim_q != head_dim_k:
            raise ValueError(f"Layer {li}: head_dim_q ({head_dim_q}) != head_dim_k ({head_dim_k})")
        if n_heads % n_kv_heads != 0:
            raise ValueError(f"Layer {li}: n_heads ({n_heads}) not divisible by n_kv_heads ({n_kv_heads})")
        group_size = n_heads // n_kv_heads

        layer_heads: list[dict[str, Any]] = []
        for hi in range(n_heads):
            kv_hi = hi // group_size
            wq_h = Wq[hi * head_dim_q : (hi + 1) * head_dim_q, :]            # [d_k, d]
            wk_h = Wk[kv_hi * head_dim_k : (kv_hi + 1) * head_dim_k, :]      # [d_k, d]
            wv_h = Wv[kv_hi * head_dim_v : (kv_hi + 1) * head_dim_v, :]      # [d_v, d]
            wo_h = Wo[:, hi * head_dim_v : (hi + 1) * head_dim_v]            # [d, d_v]

            # M_QK = wq_h.T @ wk_h  =>  A = wq_h.T [d, d_k], B = wk_h.T [d, d_k]
            qk_m = _bilateral_spectral_isotropy(wq_h.T, wk_h.T)
            # M_OV = wo_h @ wv_h    =>  A = wo_h   [d, d_v], B = wv_h.T [d, d_v]
            ov_m = _bilateral_spectral_isotropy(wo_h, wv_h.T)

            layer_heads.append(
                {
                    "layer": int(li),
                    "head": int(hi),
                    "qk": qk_m,
                    "ov": ov_m,
                }
            )
            qk_eranks.append(qk_m["erank"])
            ov_eranks.append(ov_m["erank"])
            qk_cvs.append(qk_m["sv_cv"])
            ov_cvs.append(ov_m["sv_cv"])
            qk_aligns.append(qk_m["identity_alignment"])
            ov_aligns.append(ov_m["identity_alignment"])
            qk_abs_aligns.append(qk_m["abs_identity_alignment"])
            ov_abs_aligns.append(ov_m["abs_identity_alignment"])

        per_layer.append(layer_heads)

    n_total = max(len(qk_eranks), 1)
    return {
        "n_layers": len(per_layer),
        "n_heads": len(per_layer[0]) if per_layer else 0,
        "heads": per_layer,
        "summary": {
            "mean_qk_erank": float(sum(qk_eranks) / n_total),
            "mean_ov_erank": float(sum(ov_eranks) / n_total),
            "mean_qk_sv_cv": float(sum(qk_cvs) / n_total),
            "mean_ov_sv_cv": float(sum(ov_cvs) / n_total),
            "mean_qk_identity_alignment": float(sum(qk_aligns) / n_total),
            "max_qk_identity_alignment": float(max(qk_aligns)) if qk_aligns else 0.0,
            "max_qk_abs_identity_alignment": float(max(qk_abs_aligns)) if qk_abs_aligns else 0.0,
            "mean_ov_identity_alignment": float(sum(ov_aligns) / n_total),
            "max_ov_identity_alignment": float(max(ov_aligns)) if ov_aligns else 0.0,
            "max_ov_abs_identity_alignment": float(max(ov_abs_aligns)) if ov_abs_aligns else 0.0,
        },
    }


def _register_head_beta_hooks(
    layers: nn.ModuleList,
    heads: Sequence[tuple[int, int]],
    beta: float,
) -> list[Any]:
    """Attach non-mutating forward hooks scaling Q-projection output for specified ``(layer, head)`` pairs."""
    by_layer: dict[int, list[int]] = {}
    for li, hi in heads:
        li_i, hi_i = int(li), int(hi)
        if not (0 <= li_i < len(layers)):
            raise ValueError(f"Layer index {li_i} out of range [0, {len(layers) - 1}]")
        by_layer.setdefault(li_i, []).append(hi_i)

    handles: list[Any] = []
    beta_f = float(beta)

    for li, h_list in by_layer.items():
        layer = layers[li]
        attn = _extract_attn_module(layer)
        n_heads = getattr(attn, "n_heads", getattr(attn, "num_heads", getattr(layer, "n_heads", None)))
        if n_heads is None and hasattr(attn, "config"):
            n_heads = getattr(attn.config, "num_attention_heads", None)
        if n_heads is None:
            raise ValueError(f"Cannot determine n_heads for layer {li}")
        n_heads_i = int(n_heads)
        for hi in h_list:
            if not (0 <= hi < n_heads_i):
                raise ValueError(f"Head index {hi} out of range [0, {n_heads_i - 1}] for layer {li}")

        if hasattr(attn, "q_proj"):
            q_mod = attn.q_proj
            head_dim = int(q_mod.weight.shape[0]) // n_heads_i

            def _make_q_hook(head_indices: tuple[int, ...], hd: int, scale_val: float):
                def _hook(_mod: Any, _inp: Any, out: Tensor) -> Tensor:
                    y = out.clone()
                    for hi_idx in head_indices:
                        y[..., hi_idx * hd : (hi_idx + 1) * hd] = (
                            y[..., hi_idx * hd : (hi_idx + 1) * hd] * scale_val
                        )
                    return y
                return _hook

            handles.append(
                q_mod.register_forward_hook(_make_q_hook(tuple(sorted(set(h_list))), head_dim, beta_f))
            )
        else:
            raise ValueError(
                f"Layer {li} ({type(attn).__name__}) does not expose .q_proj for head-specific beta scaling"
            )
    return handles


@torch.no_grad()
def evaluate_discrete_assoc_beta_sweep(
    source_lm: TinyCompilerLM,
    heads: Sequence[tuple[int, int]],
    betas: Sequence[float] = (0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 10.0, 30.0),
    *,
    batch_size: int = 16,
    n_eval_batches: int = 4,
    seq_len: int | None = None,
    device: torch.device | str = "cuda",
    seed: int = 12101,
    mode: str = "causal",
) -> dict[str, Any]:
    """Zero-retraining inverse-temperature beta sweep on discrete 1A ``assoc_query_acc``."""
    dev = torch.device(device)
    cfg = source_lm.cfg
    v_eff = _effective_vocab(cfg.vocab_size)
    T = min(96, cfg.max_seq_len) if seq_len is None else int(seq_len)
    K = max(2, min(12, T // 5, v_eff // 3))

    # Pre-sample fixed held-out [k][v] bijection episodes so every beta sees identical inputs
    eval_episodes: list[tuple[Tensor, list[list[tuple[int, int]]]]] = []
    for bi in range(max(1, n_eval_batches)):
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + bi * 997)
        seqs = torch.empty((batch_size, T), dtype=torch.long)
        batch_queries: list[list[tuple[int, int]]] = []
        for b in range(batch_size):
            perm = torch.randperm(v_eff, generator=gen).tolist()
            keys = perm[:K]
            vals = perm[K : 2 * K]
            dist = perm[2 * K :] if len(perm) > 2 * K else perm
            row: list[int] = []
            for ki in range(K):
                row.append(keys[ki])
                row.append(vals[ki])
            n_q = max(1, min(K, (T - len(row)) // 2))
            n_fill = T - len(row) - 2 * n_q
            for _ in range(max(0, n_fill)):
                row.append(dist[int(torch.randint(0, len(dist), (1,), generator=gen).item())])
            q_order = torch.randperm(K, generator=gen)[:n_q].tolist()
            q_list: list[tuple[int, int]] = []
            for ki in q_order:
                q_pos = len(row)
                row.append(keys[ki])
                row.append(vals[ki])
                q_list.append((q_pos, vals[ki]))
            seqs[b] = torch.tensor(row[:T], dtype=torch.long)
            batch_queries.append(q_list)
        eval_episodes.append((seqs.to(device=dev), batch_queries))

    was_training = source_lm.training
    source_lm.eval()
    by_beta: dict[str, dict[str, float]] = {}

    try:
        for beta in betas:
            beta_f = float(beta)
            handles = _register_head_beta_hooks(source_lm.layers, heads, beta_f)
            try:
                correct = 0
                total = 0
                loss_sum = 0.0
                for seqs_dev, batch_queries in eval_episodes:
                    logits = source_lm(seqs_dev, mode=mode).float()
                    _check_finite(logits, f"assoc_logits[beta={beta_f}]")
                    logits_cpu = logits.cpu()
                    for b, q_list in enumerate(batch_queries):
                        for q_pos, target_v in q_list:
                            pred_logits = logits_cpu[b, q_pos]
                            if int(pred_logits.argmax().item()) == int(target_v):
                                correct += 1
                            loss_sum += float(
                                F.cross_entropy(
                                    pred_logits.unsqueeze(0),
                                    torch.tensor([target_v], dtype=torch.long),
                                ).item()
                            )
                            total += 1
                acc = float(correct / max(total, 1))
                ce = float(loss_sum / max(total, 1))
                by_beta[f"{beta_f:g}"] = {
                    "beta": beta_f,
                    "assoc_query_acc": acc,
                    "error": float(1.0 - acc),
                    "cross_entropy": ce,
                }
            finally:
                for h in handles:
                    h.remove()
    finally:
        if was_training:
            source_lm.train()

    return {
        "task": "1a_assoc_recall",
        "heads": [[int(li), int(hi)] for li, hi in heads],
        "betas": [float(b) for b in betas],
        "seq_len": T,
        "n_eval_batches": int(n_eval_batches),
        "eval_batch_size": int(batch_size),
        "by_beta": by_beta,
    }


def _predict_transfer_model(model: nn.Module, batch_dev: TaskBatch) -> Tensor:
    """Compute raw fp32 predictions ``[B, T, out_dim]`` from ``LinearTransferModel``."""
    x = batch_dev.inputs.float()
    h = model.input_enc(x).float()
    if getattr(model, "proj_in", None) is not None:
        h = h @ model.proj_in.float()
    if getattr(model, "stats_matcher", None) is not None:
        h = model.stats_matcher(h)
    h = model.backbone(h).float()
    return _decode_from_backbone_exit(model, h)


@torch.no_grad()
def evaluate_beta_sweep(
    transfer_model: nn.Module,
    heads: Sequence[tuple[int, int]],
    task: Any,
    betas: Sequence[float] = (0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 10.0, 30.0),
    eval_length: int = 64,
    n_eval_batches: int = 8,
    eval_batch_size: int = 32,
    device: torch.device | str = "cuda",
    seed: int = 12201,
) -> dict[str, Any]:
    """Zero-retraining inverse-temperature beta sweep on specified ``(layer, head)`` pairs.

    Supports both:
      - ``LinearTransferModel`` on continuous tasks (``C1a``, ``C2``, ``L4-B``, ``P2``).
      - ``TinyCompilerLM`` with ``task == "1a"`` for native discrete ``assoc_query_acc``.
    Restores all hooks and training state unconditionally in ``finally:``.
    """
    if isinstance(transfer_model, TinyCompilerLM) or (isinstance(task, str) and task.lower() in ("1a", "assoc_recall")):
        if not isinstance(transfer_model, TinyCompilerLM):
            raise TypeError(
                f"Discrete '1a' beta sweep requires TinyCompilerLM, got {type(transfer_model).__name__}"
            )
        return evaluate_discrete_assoc_beta_sweep(
            transfer_model,
            heads=heads,
            betas=betas,
            batch_size=eval_batch_size,
            n_eval_batches=n_eval_batches,
            seq_len=eval_length,
            device=device,
            seed=seed,
        )

    dev = torch.device(device)
    layers = _extract_layers(transfer_model)
    task_id = task.name if hasattr(task, "name") else type(task).__name__
    loss_kind = str(getattr(transfer_model, "loss_kind", getattr(task, "loss_kind", "mse")))

    # Pre-sample fixed deterministic eval batches
    batches: list[TaskBatch] = [
        task.sample(
            batch_size=eval_batch_size,
            length=eval_length,
            seed=derive_seed(f"exp12_beta::{task_id}::{eval_length}::{seed}::{bi}"),
        )
        for bi in range(max(1, n_eval_batches))
    ]

    was_training = transfer_model.training
    transfer_model.eval()
    by_beta: dict[str, dict[str, float]] = {}

    try:
        for beta in betas:
            beta_f = float(beta)
            handles = _register_head_beta_hooks(layers, heads, beta_f)
            try:
                err_num = 0.0
                err_den = 0
                loss_sum = 0.0
                for batch in batches:
                    b_dev = TaskBatch(
                        inputs=batch.inputs.to(device=dev),
                        targets=batch.targets.to(device=dev),
                        mask=batch.mask.to(device=dev),
                        length=batch.length,
                    )
                    preds = _predict_transfer_model(transfer_model, b_dev)
                    _check_finite(preds, f"beta_sweep_preds[beta={beta_f}]")
                    e_sum, e_cnt = _batch_task_error(preds, batch, loss_kind, task)
                    err_num += e_sum
                    err_den += e_cnt
                    loss_t, _ = _compute_loss_and_metric(preds, b_dev, loss_kind)
                    loss_sum += float(loss_t.item())
                by_beta[f"{beta_f:g}"] = {
                    "beta": beta_f,
                    "error": float(err_num / max(err_den, 1)),
                    "loss": float(loss_sum / max(len(batches), 1)),
                }
            finally:
                for h in handles:
                    h.remove()
    finally:
        if was_training:
            transfer_model.train()

    return {
        "task": task_id,
        "loss_kind": loss_kind,
        "heads": [[int(li), int(hi)] for li, hi in heads],
        "betas": [float(b) for b in betas],
        "eval_length": int(eval_length),
        "n_eval_batches": int(n_eval_batches),
        "eval_batch_size": int(eval_batch_size),
        "by_beta": by_beta,
    }


def _forward_backbone_with_taylor_heads(
    backbone: nn.Module,
    x: Tensor,
    taylor_by_layer: dict[int, set[int]],
    degree: int,
    beta: float,
    positive_only: bool,
    eps: float = 1e-6,
) -> Tensor:
    """Run ``FrozenCompilerSlice`` / ``RoPETransformer`` / ``FeynmanPlatonicOperator`` with Taylor kernel on selected heads."""
    B, T, H = x.shape
    compute_dtype = getattr(backbone, "compute_dtype", torch.float32)
    h = x.to(dtype=compute_dtype)
    device = h.device
    position_ids = torch.arange(T, device=device).unsqueeze(0).expand(B, -1)

    head_dim = int(getattr(backbone, "head_dim", H // int(backbone.layers[0].n_heads)))
    rope_theta = float(getattr(backbone, "rope_theta", getattr(backbone, "rope_base", 10000.0)))
    cos, sin = _build_rope_from_positions(position_ids, head_dim, rope_theta)
    is_causal = not bool(getattr(backbone, "bidirectional", False))
    causal_block = torch.triu(torch.ones((T, T), device=device, dtype=torch.bool), diagonal=1)

    for li, layer in enumerate(backbone.layers):
        t_heads = taylor_by_layer.get(li)
        if not t_heads:
            if hasattr(layer, "forward"):
                try:
                    h = layer(h, cos, sin, attn_mask=None, is_causal=is_causal)
                except TypeError:
                    h = layer(h, cos, sin)
            continue

        h_norm = layer.norm1(h)
        n_heads = int(layer.n_heads)
        hd = int(layer.head_dim)
        q = layer.q_proj(h_norm).view(B, T, n_heads, hd).transpose(1, 2)
        k = layer.k_proj(h_norm).view(B, T, n_heads, hd).transpose(1, 2)
        v = layer.v_proj(h_norm).view(B, T, n_heads, hd).transpose(1, 2)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=None, is_causal=is_causal).clone()
        scale = float(beta) / math.sqrt(float(hd))

        for hi in sorted(t_heads):
            qh = q[:, hi, :, :].float()  # [B, T, hd]
            kh = k[:, hi, :, :].float()  # [B, T, hd]
            vh = v[:, hi, :, :].float()  # [B, T, hd]
            z = torch.matmul(qh, kh.transpose(-2, -1)) * scale  # [B, T, T]

            # Exact degree-d Taylor polynomial sum_{n=0}^d z^n / n!
            kern = torch.ones_like(z)
            term = torch.ones_like(z)
            for n in range(1, degree + 1):
                term = term * (z / float(n))
                kern = kern + term

            if positive_only:
                kern = kern.clamp_min(0.0)
            if is_causal:
                kern = kern.masked_fill(causal_block.unsqueeze(0), 0.0)

            denom = kern.sum(dim=-1, keepdim=True)
            if positive_only:
                denom = denom + eps
            else:
                # Safe signed normalization avoiding division by zero
                sign = torch.where(denom >= 0.0, torch.ones_like(denom), -torch.ones_like(denom))
                denom = sign * denom.abs().clamp_min(eps)
            weights = kern / denom
            attn_out[:, hi, :, :] = torch.matmul(weights, vh).to(dtype=attn_out.dtype)

        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, H)
        h = h + layer.o_proj(attn_out)

        if hasattr(layer, "mlp") and isinstance(layer.mlp, _ZeroMLP):
            pass
        elif hasattr(layer, "gate_proj") and hasattr(layer, "up_proj") and hasattr(layer, "down_proj"):
            h2 = layer.norm2(h)
            h = h + layer.down_proj(F.silu(layer.gate_proj(h2)) * layer.up_proj(h2))

    return h.float()


def _pred_r2_and_cosine(ref_preds: Tensor, cand_preds: Tensor, mask: Tensor) -> tuple[float, float]:
    m = (mask > 0).unsqueeze(-1).expand_as(ref_preds)
    a = ref_preds[m].double()
    b = cand_preds[m].double()
    _check_finite(a, "ref_preds")
    _check_finite(b, "cand_preds")
    sse = float(((a - b) ** 2).sum().item())
    sst = float(((a - a.mean()) ** 2).sum().item())
    r2 = 1.0 - sse / sst if sst > 1e-15 else 0.0
    denom = float(a.norm().item() * b.norm().item())
    cos = float(torch.dot(a, b).item() / denom) if denom > 1e-15 else 0.0
    return float(r2), float(cos)


@torch.no_grad()
def evaluate_taylor_replacement(
    transfer_model: LinearTransferModel,
    heads: Sequence[tuple[int, int]],
    task: Any,
    degree: int = 2,
    beta: float = 1.0,
    eval_length: int = 64,
    n_eval_batches: int = 8,
    eval_batch_size: int = 32,
    device: torch.device | str = "cuda",
    seed: int = 12301,
) -> dict[str, Any]:
    """Replace ONLY specified heads' softmax attention with the literal degree-``d`` Taylor kernel.

    Evaluates both positive-part normalized (``max(K, 0) / (sum max(K, 0) + eps)``) and
    raw normalized (``K / sum(K)``) Taylor kernels against intact softmax on identical batches.
    """
    if degree < 0:
        raise ValueError(f"degree must be >= 0, got {degree}")
    dev = torch.device(device)
    backbone = transfer_model.backbone
    task_id = task.name if hasattr(task, "name") else type(task).__name__
    loss_kind = str(getattr(transfer_model, "loss_kind", getattr(task, "loss_kind", "mse")))

    taylor_by_layer: dict[int, set[int]] = {}
    for li, hi in heads:
        taylor_by_layer.setdefault(int(li), set()).add(int(hi))

    batches: list[TaskBatch] = [
        task.sample(
            batch_size=eval_batch_size,
            length=eval_length,
            seed=derive_seed(f"exp12_taylor::{task_id}::{eval_length}::{seed}::{bi}"),
        )
        for bi in range(max(1, n_eval_batches))
    ]

    was_training = transfer_model.training
    transfer_model.eval()

    soft_err_num = 0.0
    pos_err_num = 0.0
    raw_err_num = 0.0
    err_den = 0

    ref_list: list[Tensor] = []
    pos_list: list[Tensor] = []
    raw_list: list[Tensor] = []
    mask_list: list[Tensor] = []

    try:
        for batch in batches:
            b_dev = TaskBatch(
                inputs=batch.inputs.to(device=dev),
                targets=batch.targets.to(device=dev),
                mask=batch.mask.to(device=dev),
                length=batch.length,
            )
            # Encode inputs identically to LinearTransferModel.forward
            h_in = transfer_model.input_enc(b_dev.inputs.float()).float()
            if transfer_model.proj_in is not None:
                h_in = h_in @ transfer_model.proj_in.float()
            if transfer_model.stats_matcher is not None:
                h_in = transfer_model.stats_matcher(h_in)

            h_soft = backbone(h_in).float()
            h_pos = _forward_backbone_with_taylor_heads(
                backbone, h_in, taylor_by_layer, degree=degree, beta=beta, positive_only=True
            )
            h_raw = _forward_backbone_with_taylor_heads(
                backbone, h_in, taylor_by_layer, degree=degree, beta=beta, positive_only=False
            )

            p_soft = _decode_from_backbone_exit(transfer_model, h_soft)
            p_pos = _decode_from_backbone_exit(transfer_model, h_pos)
            p_raw = _decode_from_backbone_exit(transfer_model, h_raw)

            _check_finite(p_soft, "p_soft")
            _check_finite(p_pos, "p_taylor_pos")
            _check_finite(p_raw, "p_taylor_raw")

            e_s, cnt = _batch_task_error(p_soft, batch, loss_kind, task)
            e_p, _ = _batch_task_error(p_pos, batch, loss_kind, task)
            e_r, _ = _batch_task_error(p_raw, batch, loss_kind, task)

            soft_err_num += e_s
            pos_err_num += e_p
            raw_err_num += e_r
            err_den += cnt

            ref_list.append(p_soft.cpu())
            pos_list.append(p_pos.cpu())
            raw_list.append(p_raw.cpu())
            mask_list.append(batch.mask.cpu())
    finally:
        if was_training:
            transfer_model.train()

    ref_all = torch.cat(ref_list, dim=0)
    pos_all = torch.cat(pos_list, dim=0)
    raw_all = torch.cat(raw_list, dim=0)
    mask_all = torch.cat(mask_list, dim=0)

    r2_pos, cos_pos = _pred_r2_and_cosine(ref_all, pos_all, mask_all)
    r2_raw, cos_raw = _pred_r2_and_cosine(ref_all, raw_all, mask_all)

    return {
        "task": task_id,
        "degree": int(degree),
        "beta": float(beta),
        "heads": [[int(li), int(hi)] for li, hi in heads],
        "full_softmax_err": float(soft_err_num / max(err_den, 1)),
        "taylor_err": float(pos_err_num / max(err_den, 1)),
        "taylor_err_positive": float(pos_err_num / max(err_den, 1)),
        "taylor_err_raw": float(raw_err_num / max(err_den, 1)),
        "pred_r2_vs_softmax": r2_pos,
        "pred_cosine_vs_softmax": cos_pos,
        "pred_r2_vs_softmax_raw": r2_raw,
        "pred_cosine_vs_softmax_raw": cos_raw,
    }


# ---------------------------------------------------------------------------
# 12B — Analytical Path-Signature Stitching (LLM <-> Pure Mathematics)
# ---------------------------------------------------------------------------

def _fixed_orthogonal_projection(d_in: int, d_out: int, device: torch.device) -> Tensor:
    """Deterministic zero-parameter orthogonal projection ``[d_in, d_out]`` in fp64."""
    gen = torch.Generator(device="cpu").manual_seed(1202026 + d_in * 997 + d_out * 31)
    mat = torch.randn((d_in, d_out), generator=gen, dtype=torch.float64)
    q, _ = torch.linalg.qr(mat, mode="reduced")
    return q.to(device=device)


def compute_chen_path_signature(
    x: Tensor,
    level: int = 3,
    include_delay: bool = True,
    *,
    max_level2_dim: int = 24,
    max_level3_dim: int = 8,
    return_components: bool = False,
) -> Tensor | tuple[Tensor, dict[str, Tensor]]:
    """Exact, strictly causal, zero-parameter Chen Path Signature in fp32 (fp64 cumsums).

    Given ``x`` of shape ``[B, T, D]``:
      - Delay features (if ``include_delay=True``): ``x_t``, ``x_{t-1}`` (zero-padded at ``t=0``),
        and ``dx_t = x_t - x_{t-1}`` (with ``dx_0 = 0`` for exact path increments).
      - Level 1: ``S1_t = sum_{s <= t} dx_s = x_t - x_0`` (shape ``[B, T, D]``).
      - Level 2: ``S2_t = sum_{s <= t} S1_{s-1} (x) dx_s`` (shape ``[B, T, D2^2]``).
      - Level 3: ``S3_t = sum_{s <= t} S2_{s-1} (x) dx_s`` (shape ``[B, T, D3^3]``),
        using a deterministic orthogonal projection to ``D3 = min(D, max_level3_dim)``
        whenever ``D > max_level3_dim`` so feature dimension stays compact (<= 512 for L3).
    """
    if x.ndim != 3:
        raise ValueError(f"Expected 3D tensor [B, T, D], got {tuple(x.shape)}")
    if level < 1 or level > 3:
        raise ValueError(f"level must be in {{1, 2, 3}}, got {level}")

    B, T, D = x.shape
    xd = x.detach().to(dtype=torch.float64)
    _check_finite(xd, "chen_path_signature_input")

    zeros_step = torch.zeros((B, 1, D), dtype=torch.float64, device=xd.device)
    x_prev = torch.cat([zeros_step, xd[:, :-1, :]], dim=1)  # [B, T, D], x_{-1} = 0

    # Path increments: dx_0 = 0, dx_t = x_t - x_{t-1} for t >= 1
    dx = torch.zeros_like(xd)
    if T > 1:
        dx[:, 1:, :] = xd[:, 1:, :] - xd[:, :-1, :]

    # Level 1: S1_t = sum_{s <= t} dx_s (strictly causal fp64 cumsum)
    s1 = torch.cumsum(dx, dim=1)  # [B, T, D]

    feats: list[Tensor] = []
    comps: dict[str, Tensor] = {}

    if include_delay:
        feats.extend([xd, x_prev, dx])
        comps["x_t"] = xd.float()
        comps["x_prev"] = x_prev.float()
        comps["dx"] = dx.float()

    feats.append(s1)
    comps["S1"] = s1.float()

    if level >= 2:
        if D <= max_level2_dim:
            dx2 = dx
            s1_2 = s1
        else:
            P2 = _fixed_orthogonal_projection(D, max_level2_dim, xd.device)
            dx2 = dx @ P2
            s1_2 = s1 @ P2
        d2 = int(dx2.shape[-1])
        s1_prev = torch.cat(
            [torch.zeros((B, 1, d2), dtype=torch.float64, device=xd.device), s1_2[:, :-1, :]],
            dim=1,
        )
        # S2_t = sum_{s <= t} S1_{s-1} (x) dx_s, causally time-normalized by max(t, 1)
        t_idx = torch.arange(T, dtype=torch.float64, device=xd.device)
        norm_s2 = t_idx.clamp_min(1.0).view(1, T, 1)
        s2_inc = s1_prev.unsqueeze(-1) * dx2.unsqueeze(-2)  # [B, T, d2, d2]
        s2 = torch.cumsum(s2_inc, dim=1)                    # [B, T, d2, d2]
        s2_flat = s2.reshape(B, T, d2 * d2) / norm_s2
        feats.append(s2_flat)
        comps["S2"] = s2_flat.float()

        if level >= 3:
            if D <= max_level3_dim:
                dx3 = dx2
                s2_3 = s2
            else:
                P3 = _fixed_orthogonal_projection(D, max_level3_dim, xd.device)
                dx3 = dx @ P3
                s1_3 = s1 @ P3
                d3_tmp = int(dx3.shape[-1])
                s1_3_prev = torch.cat(
                    [
                        torch.zeros((B, 1, d3_tmp), dtype=torch.float64, device=xd.device),
                        s1_3[:, :-1, :],
                    ],
                    dim=1,
                )
                s2_3 = torch.cumsum(s1_3_prev.unsqueeze(-1) * dx3.unsqueeze(-2), dim=1)

            d3 = int(dx3.shape[-1])
            s2_prev = torch.cat(
                [torch.zeros((B, 1, d3, d3), dtype=torch.float64, device=xd.device), s2_3[:, :-1, :, :]],
                dim=1,
            )
            # S3_t = sum_{s <= t} S2_{s-1} (x) dx_s, causally time-normalized by max(t*(t-1)/2, 1)
            norm_s3 = (t_idx * (t_idx - 1.0) / 2.0).clamp_min(1.0).view(1, T, 1)
            s3_inc = s2_prev.unsqueeze(-1) * dx3.unsqueeze(-2).unsqueeze(-2)  # [B, T, d3, d3, d3]
            s3 = torch.cumsum(s3_inc, dim=1).reshape(B, T, d3 * d3 * d3) / norm_s3
            feats.append(s3)
            comps["S3"] = s3.float()

    out = torch.cat(feats, dim=-1).to(dtype=torch.float32).contiguous()
    _check_finite(out, "chen_path_signature_output")
    if return_components:
        return out, comps
    return out


@torch.no_grad()
def stitch_path_signature_to_slice(
    slice_model: nn.Module,
    task: Any,
    split_layer: int = 4,
    cal_length: int = 16,
    test_length: int = 64,
    n_cal: int = 256,
    n_test: int = 256,
    batch_size: int = 32,
    device: torch.device | str = "cuda",
    trivial_metric: float = 1.0,
    level: int = 3,
    include_delay: bool = True,
    val_frac: float = 0.2,
    alphas: Sequence[float] = (1e-3, 1e-2, 1e-1, 1.0, 1e1, 1e2, 1e3),
) -> dict[str, Any]:
    """Analytical Path-Signature Stitching (``ChenPathSignature(X) -> S -> slice_second_half``).

    Fits a static closed-form fp64 SVD Ridge gauge map ``S`` on ``cal_length`` (zero task
    labels/gradients) mapping ``ChenPathSignature(X)`` to ``H_mid`` entering
    ``slice_model.backbone.layers[split_layer:]``, then evaluates on ``test_length`` (4x OOD)
    together with all 3 mandatory controls:
      - ``direct_linear_readout_from_sig`` (``byp2``): linear map ``Sig -> H_exit -> decoder``
      - ``raw_input_to_second_half`` (``byp1``): linear map ``X_raw -> H_mid -> second_half -> decoder``
      - ``episode_shuffled`` (``ep_shuf``): episode-rolled calibration ``roll(Sig, 1) -> H_mid``
    """
    dev = torch.device(device)
    backbone = slice_model.backbone
    n_layers = len(backbone.layers)
    if not (0 < split_layer < n_layers):
        raise ValueError(f"split_layer ({split_layer}) must be in (0, {n_layers})")

    _, second_half = _split_backbone_halves(backbone, split_layer)
    loss_kind = str(getattr(task, "loss_kind", getattr(slice_model, "loss_kind", "mse")))
    task_id = task.name if hasattr(task, "name") else type(task).__name__
    steps_needed = {split_layer, n_layers}

    was_training = slice_model.training
    slice_model.eval()

    try:
        # 1. Calibration pass on cal_length
        cal_raw_list, cal_sig_list, cal_mid_list, cal_out_list = [], [], [], []
        n_cal_batches = max(1, math.ceil(n_cal / batch_size))
        for bi in range(n_cal_batches):
            cur_bs = min(batch_size, n_cal - bi * batch_size)
            if cur_bs <= 0:
                break
            seed = derive_seed(f"exp12_pathsig::{task_id}::cal::{cal_length}::{bi}")
            batch = task.sample(batch_size=cur_bs, length=cal_length, seed=seed)
            T_cal = int(batch.inputs.shape[1])
            b_dev = TaskBatch(
                inputs=batch.inputs.to(dev),
                targets=batch.targets.to(dev),
                mask=batch.mask.to(dev),
                length=batch.length,
            )
            cap = _run_model_capture_layer_steps(slice_model, b_dev, steps_needed)
            sig = compute_chen_path_signature(b_dev.inputs, level=level, include_delay=include_delay)
            cal_raw_list.append(batch.inputs.float().cpu())
            cal_sig_list.append(sig.cpu())
            cal_mid_list.append(cap[split_layer][:, -T_cal:, :].cpu())
            cal_out_list.append(_model_readout_from_captured(slice_model, cap, n_layers, T_cal).cpu())

        X_cal_raw = torch.cat(cal_raw_list, dim=0)
        X_cal_sig = torch.cat(cal_sig_list, dim=0)
        Z_cal_mid = torch.cat(cal_mid_list, dim=0)
        Z_cal_out = torch.cat(cal_out_list, dim=0)

        def _fit(src: Tensor, dst: Tensor) -> dict[str, Any]:
            out = fit_closed_form_ridge_stitch(src.to(dev), dst.to(dev), val_frac=val_frac, alphas=alphas)
            return out

        fit_main = _fit(X_cal_sig, Z_cal_mid)
        fit_byp2 = _fit(X_cal_sig, Z_cal_out)
        fit_byp1 = _fit(X_cal_raw, Z_cal_mid)
        fit_shuf = _fit(torch.roll(X_cal_sig, shifts=1, dims=0), Z_cal_mid)

        S_main, b_main = fit_main["S"].to(dev), fit_main["b"].to(dev)
        S_byp2, b_byp2 = fit_byp2["S"].to(dev), fit_byp2["b"].to(dev)
        S_byp1, b_byp1 = fit_byp1["S"].to(dev), fit_byp1["b"].to(dev)
        S_shuf, b_shuf = fit_shuf["S"].to(dev), fit_shuf["b"].to(dev)

        # 2. Disjoint 4x OOD evaluation on test_length
        sums = {
            "intact": 0.0,
            "stitched": 0.0,
            "direct_linear_readout_from_sig": 0.0,
            "raw_input_to_second_half": 0.0,
            "episode_shuffled": 0.0,
        }
        total_n = 0
        n_test_batches = max(1, math.ceil(n_test / batch_size))
        for bi in range(n_test_batches):
            cur_bs = min(batch_size, n_test - bi * batch_size)
            if cur_bs <= 0:
                break
            seed = derive_seed(f"exp12_pathsig::{task_id}::test::{test_length}::{bi}")
            batch = task.sample(batch_size=cur_bs, length=test_length, seed=seed)
            T_te = int(batch.inputs.shape[1])
            b_dev = TaskBatch(
                inputs=batch.inputs.to(dev),
                targets=batch.targets.to(dev),
                mask=batch.mask.to(dev),
                length=batch.length,
            )

            # Intact model
            preds_intact = _predict_transfer_model(slice_model, b_dev)
            e_i, cnt = _batch_task_error(preds_intact, batch, loss_kind, task)
            sums["intact"] += e_i

            # Path signature on test batch
            sig_te = compute_chen_path_signature(b_dev.inputs, level=level, include_delay=include_delay)
            raw_te = b_dev.inputs.float()

            # Main: Sig -> S_main -> second_half -> decoder
            h_mid_main = F.linear(sig_te, S_main, b_main)
            h_out_main = _run_second_half_and_readout(second_half, slice_model, split_layer, h_mid_main, T_te)
            preds_main = _decode_from_backbone_exit(slice_model, h_out_main)
            e_m, _ = _batch_task_error(preds_main, batch, loss_kind, task)
            sums["stitched"] += e_m

            # Control 1 (byp2): Sig -> S_byp2 -> decoder (no second half)
            h_out_byp2 = F.linear(sig_te, S_byp2, b_byp2)
            preds_byp2 = _decode_from_backbone_exit(slice_model, h_out_byp2)
            e_b2, _ = _batch_task_error(preds_byp2, batch, loss_kind, task)
            sums["direct_linear_readout_from_sig"] += e_b2

            # Control 2 (byp1): X_raw -> S_byp1 -> second_half -> decoder (no signature)
            h_mid_byp1 = F.linear(raw_te, S_byp1, b_byp1)
            h_out_byp1 = _run_second_half_and_readout(second_half, slice_model, split_layer, h_mid_byp1, T_te)
            preds_byp1 = _decode_from_backbone_exit(slice_model, h_out_byp1)
            e_b1, _ = _batch_task_error(preds_byp1, batch, loss_kind, task)
            sums["raw_input_to_second_half"] += e_b1

            # Control 3 (ep_shuf): Sig -> S_shuf -> second_half -> decoder
            h_mid_shuf = F.linear(sig_te, S_shuf, b_shuf)
            h_out_shuf = _run_second_half_and_readout(second_half, slice_model, split_layer, h_mid_shuf, T_te)
            preds_shuf = _decode_from_backbone_exit(slice_model, h_out_shuf)
            e_sh, _ = _batch_task_error(preds_shuf, batch, loss_kind, task)
            sums["episode_shuffled"] += e_sh

            total_n += cnt

        means = {k: float(v / max(total_n, 1)) for k, v in sums.items()}
        intact_val = means["intact"]

        def _pack(name: str, fit_info: dict[str, Any]) -> dict[str, Any]:
            m = _compute_stitch_summary_metrics(
                means[name], intact_val, intact_val, intact_val, trivial_metric
            )
            m["best_alpha"] = float(fit_info["best_alpha"])
            m["val_hidden_r2"] = float(fit_info["val_hidden_r2"])
            m["val_hidden_mse"] = float(fit_info["val_hidden_mse"])
            return m

        return {
            "task": task_id,
            "loss_kind": loss_kind,
            "split_layer": int(split_layer),
            "n_layers": int(n_layers),
            "sig_level": int(level),
            "include_delay": bool(include_delay),
            "sig_dim": int(X_cal_sig.shape[-1]),
            "cal_length": int(cal_length),
            "test_length": int(test_length),
            "n_cal": int(X_cal_sig.shape[0]),
            "n_test": int(total_n),
            "intact": intact_val,
            "stitched": _pack("stitched", fit_main),
            "direct_linear_readout_from_sig": _pack("direct_linear_readout_from_sig", fit_byp2),
            "raw_input_to_second_half": _pack("raw_input_to_second_half", fit_byp1),
            "episode_shuffled": _pack("episode_shuffled", fit_shuf),
        }
    finally:
        if was_training:
            slice_model.train()


# ---------------------------------------------------------------------------
# 12C — Feynman Synthesis (< 5 MB Zero-Pretraining Analytical Platonic Operator)
# ---------------------------------------------------------------------------

class _ZeroMLP(nn.Module):
    """Exact zero-parameter MLP placeholder (pure attention crystal)."""

    def forward(self, x: Tensor) -> Tensor:
        return torch.zeros_like(x)


class _FeynmanAttnBlock(nn.Module):
    """Pure-attention Pre-RMSNorm + RoPE block with zero MLP parameters."""

    def __init__(self, d_model: int, n_heads: int, head_dim: int, rms_norm_eps: float = 1e-6):
        super().__init__()
        self.hidden_size = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = int(head_dim)

        self.norm1 = RMSNorm(d_model, eps=rms_norm_eps)
        self.q_proj = nn.Linear(d_model, n_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, n_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * head_dim, d_model, bias=False)
        self.mlp = _ZeroMLP()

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

        if return_attn_weights:
            scale = 1.0 / math.sqrt(float(self.head_dim))
            scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale
            if attn_mask is not None:
                scores = scores.masked_fill(~attn_mask, float("-inf")) if attn_mask.dtype == torch.bool else scores + attn_mask.float()
            elif is_causal:
                causal_block = torch.triu(torch.ones((T, T), device=x.device, dtype=torch.bool), diagonal=1)
                scores = scores.masked_fill(causal_block.view(1, 1, T, T), float("-inf"))
            attn_w = torch.softmax(scores, dim=-1)
            attn_out = torch.matmul(attn_w, v.float()).to(dtype=x.dtype)
        else:
            sdpa_causal = bool(is_causal and attn_mask is None)
            attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=sdpa_causal)
            attn_w = None

        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, self.n_heads * self.head_dim)
        x = x + self.o_proj(attn_out) + self.mlp(x)
        if return_attn_weights:
            assert attn_w is not None
            return x, attn_w
        return x


def _rope_rotation_matrix(delta: float, head_dim: int, rope_theta: float) -> Tensor:
    """Exact ``[head_dim, head_dim]`` RoPE rotation matrix ``R(delta)`` matching ``_apply_rope``."""
    half = head_dim // 2
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float64) / float(head_dim)))
    angles = float(delta) * inv_freq  # [half]
    c = torch.cos(angles)
    s = torch.sin(angles)
    R = torch.zeros((head_dim, head_dim), dtype=torch.float64)
    idx = torch.arange(half)
    R[idx, idx] = c
    R[idx, idx + half] = -s
    R[idx + half, idx] = s
    R[idx + half, idx + half] = c
    return R


class FeynmanPlatonicOperator(nn.Module):
    """Zero-pretraining, zero-MLP analytical Platonic Operator matching ``FrozenHFSlice`` interface."""

    def __init__(
        self,
        layers: nn.ModuleList,
        d_model: int,
        n_heads: int,
        head_dim: int,
        rope_theta: float = 10000.0,
        compute_dtype: torch.dtype = torch.float32,
        mode: str = "analytical",
    ):
        super().__init__()
        self.layers = layers.to(dtype=compute_dtype)
        self.hidden_dim = int(d_model)
        self.hidden_size = int(d_model)
        self.n_layers = len(layers)
        self.num_layers = self.n_layers
        self.n_heads = int(n_heads)
        self.head_dim = int(head_dim)
        self.rope_theta = float(rope_theta)
        self.compute_dtype = compute_dtype
        self.bidirectional = False
        self.mode = mode

        for p in self.parameters():
            p.requires_grad_(False)
        super().train(False)

    def train(self, mode: bool = True) -> "FeynmanPlatonicOperator":
        return super().train(False)

    def total_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def mlp_param_count(self) -> int:
        return sum(p.numel() for layer in self.layers for p in layer.mlp.parameters())

    def state_dict_mb(self) -> float:
        total_bytes = sum(t.numel() * t.element_size() for t in self.state_dict().values())
        return float(total_bytes / (1024.0 * 1024.0))

    def sub_slice(self, local_start: int, local_end: int) -> "FeynmanPlatonicOperator":
        """Zero-copy inclusive slice ``[local_start, local_end]`` compatible with ``evaluate_zero_shot_stitch``."""
        n = len(self.layers)
        if not (0 <= local_start <= local_end < n):
            raise ValueError(f"Invalid sub_slice [{local_start}, {local_end}] for {n} layers")
        sub_layers = nn.ModuleList([self.layers[i] for i in range(local_start, local_end + 1)])
        return FeynmanPlatonicOperator(
            layers=sub_layers,
            d_model=self.hidden_dim,
            n_heads=self.n_heads,
            head_dim=self.head_dim,
            rope_theta=self.rope_theta,
            compute_dtype=self.compute_dtype,
            mode=self.mode,
        )

    def forward(self, x: Tensor, position_ids: Tensor | None = None) -> Tensor:
        B, T, H = x.shape
        if H != self.hidden_dim:
            raise ValueError(f"Expected hidden_dim={self.hidden_dim}, got {H}")
        h = x.to(dtype=self.compute_dtype)
        device = h.device
        if position_ids is None:
            position_ids = torch.arange(T, device=device).unsqueeze(0).expand(B, -1)
        else:
            position_ids = position_ids.to(device=device)

        cos, sin = _build_rope_from_positions(position_ids, self.head_dim, self.rope_theta)
        for layer in self.layers:
            h = layer(h, cos, sin, attn_mask=None, is_causal=True)
        return h.float()


def build_feynman_platonic_operator(
    d_model: int = 256,
    n_layers: int = 4,
    n_heads: int = 8,
    head_dim: int = 32,
    rope_theta: float = 10000.0,
    zero_mlp: bool = True,
    seed: int = 42,
    compute_dtype: torch.dtype = torch.float32,
) -> FeynmanPlatonicOperator:
    """Analytically construct a < 5 MB zero-pretraining, zero-MLP Platonic Operator.

    Architecture:
      - **Layer 0 (Multi-Scale Prev-Token / Delay-Binding Bank):**
        Orthogonal subspace slots with exact analytical RoPE delay kernels
        (uniform causal mean, lag-1, lag-2, lag-4, and multi-scale smooth causal
        kernels) and identity ``W_OV`` transporting input slots into dedicated
        delayed residual slots.
      - **Layers 1..L-1 (Schur-Isotropic Finite-Temperature Induction / Fock-Kernel Bank):**
        Geometric ladder of inverse temperatures ``gamma_h in [0.25 .. 32.0]`` with
        exact Schur-isotropic ``W_Q^T W_K = gamma_h * P`` (both cross-slot induction
        matching current -> lag-1 key slot and self-slot Fock kernel heads) and
        isometric ``W_OV = c_h * P_out^T P_val`` transport.
    """
    if not zero_mlp:
        raise ValueError("FeynmanPlatonicOperator requires zero_mlp=True (pure attention crystal)")
    if n_layers < 2:
        raise ValueError(f"n_layers must be >= 2, got {n_layers}")
    if n_heads * head_dim != d_model:
        raise ValueError(f"n_heads * head_dim ({n_heads * head_dim}) != d_model ({d_model})")
    if head_dim % 2 != 0:
        raise ValueError(f"head_dim must be even for RoPE, got {head_dim}")

    # Deterministic orthonormal frame U in O(d_model) partitioning R^{d_model} into n_heads slots
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    raw_mat = torch.randn((d_model, d_model), generator=gen, dtype=torch.float64)
    U, _ = torch.linalg.qr(raw_mat)  # [d_model, d_model], columns are orthogonal basis vectors
    slots = [U[:, h * head_dim : (h + 1) * head_dim] for h in range(n_heads)]  # each [d_model, head_dim]

    layers = nn.ModuleList([_FeynmanAttnBlock(d_model, n_heads, head_dim) for _ in range(n_layers)])
    resid_scale = 1.0 / math.sqrt(2.0 * float(n_layers))

    # Geometric temperature ladder spanning [0.25, 32.0] across n_heads
    if n_heads == 8:
        gammas = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
    else:
        gammas = [0.25 * (128.0 ** (h / max(n_heads - 1, 1))) for h in range(n_heads)]

    # Layer 0 delay specifications: (lag_delta, qk_strength, src_slot_idx, dst_slot_idx)
    # Head 0: uniform causal mean (qk_strength=0)
    # Head 1: lag-1 shift (prev-token head)
    # Head 2: lag-2 shift
    # Head 3: lag-4 shift
    # Remaining heads: multi-scale causal decay / content-delay kernels
    base_delays = [
        (0.0, 0.0),   # exact uniform causal mean
        (1.0, 6.0),   # lag-1 prev-token
        (2.0, 6.0),   # lag-2 delay
        (4.0, 6.0),   # lag-4 delay
        (1.0, 1.5),   # soft lag-1 / short-range EMA
        (2.0, 1.0),   # medium-range causal kernel
        (4.0, 0.5),   # long-range causal kernel
        (0.0, 2.0),   # content-matched self-attention at L0
    ]

    # Frequency-band masks inside head_dim (RoPE pairs (j, j + half)):
    #   - High-frequency band (j in [0, half//2)): crisp positional lag-Delta via R(-Delta)
    #   - Low-frequency band  (j in [half//2, half)): translation-invariant content matching
    half = head_dim // 2
    lo_start = half // 2
    hi_idx = list(range(0, max(1, lo_start))) + list(range(half, half + max(1, lo_start)))
    lo_idx = list(range(lo_start, half)) + list(range(half + lo_start, head_dim))
    if not lo_idx:
        lo_idx = list(range(head_dim))

    # Build low-frequency and high-frequency orthogonal projectors [head_dim, head_dim]
    P_hi = torch.zeros((head_dim, head_dim), dtype=torch.float64)
    for i in hi_idx:
        P_hi[i, i] = 1.0
    P_lo = torch.zeros((head_dim, head_dim), dtype=torch.float64)
    for i in lo_idx:
        P_lo[i, i] = 1.0

    # Dedicated slot layout:
    #   slots[0]: current key / state input slot
    #   slots[1]: value input slot
    #   slots[2]: lag-1 delayed key slot (written by L0 head 1)
    #   slots[3]: positional anchor slot (read by L0 delay heads for content-agnostic lag)
    anchor_slot = slots[min(3, n_heads - 1)]
    val_slot = slots[min(1, n_heads - 1)]
    lag1_slot = slots[min(2, n_heads - 1)]

    with torch.no_grad():
        # --- Layer 0: Multi-Scale Delay-Binding Bank ---
        blk0 = layers[0]
        Wq0 = torch.zeros((d_model, d_model), dtype=torch.float64)
        Wk0 = torch.zeros((d_model, d_model), dtype=torch.float64)
        Wv0 = torch.zeros((d_model, d_model), dtype=torch.float64)
        Wo0 = torch.zeros((d_model, d_model), dtype=torch.float64)

        for hi in range(n_heads):
            delta, strength = base_delays[hi % len(base_delays)]
            src_slot = slots[0]                         # [d_model, head_dim]
            dst_slot = slots[(hi + 1) % n_heads]        # head 1 writes to slots[2] = lag1_slot!
            r0, r1 = hi * head_dim, (hi + 1) * head_dim

            if strength > 0.0:
                R_neg = _rope_rotation_matrix(-delta, head_dim, rope_theta)
                scale_qk = math.sqrt(strength)
                if delta > 0.0:
                    # High-freq RoPE positional lag-Delta driven by anchor_slot (works even if x_t _|_ x_{t-1})
                    Wq0[r0:r1, :] = scale_qk * (R_neg @ P_hi @ anchor_slot.T)
                    Wk0[r0:r1, :] = scale_qk * (P_hi @ anchor_slot.T)
                else:
                    # Low-freq content-matched self-attention at L0
                    Wq0[r0:r1, :] = scale_qk * (P_lo @ src_slot.T)
                    Wk0[r0:r1, :] = scale_qk * (P_lo @ src_slot.T)
            # Identity OV transport: src_slot -> dst_slot
            Wv0[r0:r1, :] = src_slot.T
            Wo0[:, r0:r1] = resid_scale * dst_slot

        blk0.q_proj.weight.copy_(Wq0.to(dtype=compute_dtype))
        blk0.k_proj.weight.copy_(Wk0.to(dtype=compute_dtype))
        blk0.v_proj.weight.copy_(Wv0.to(dtype=compute_dtype))
        blk0.o_proj.weight.copy_(Wo0.to(dtype=compute_dtype))
        blk0.norm1.weight.fill_(1.0)

        # --- Layers 1..L-1: Schur-Isotropic Induction / Fock-Kernel Bank ---
        for li in range(1, n_layers):
            blk = layers[li]
            Wq = torch.zeros((d_model, d_model), dtype=torch.float64)
            Wk = torch.zeros((d_model, d_model), dtype=torch.float64)
            Wv = torch.zeros((d_model, d_model), dtype=torch.float64)
            Wo = torch.zeros((d_model, d_model), dtype=torch.float64)

            for hi in range(n_heads):
                gamma_h = float(gammas[hi])
                s_qk = math.sqrt(gamma_h)
                r0, r1 = hi * head_dim, (hi + 1) * head_dim

                if hi % 2 == 0:
                    # Exact Schur-isotropic Fock-kernel head in low-freq RoPE band:
                    # W_Q^T W_K = gamma_h * P_slot_lo (translation-invariant across context!)
                    slot_q = slots[0] if (hi % 4 == 0) else slots[hi % n_heads]
                    slot_k = slot_q
                    slot_v = val_slot if (hi % 4 == 0) else slots[(hi + 1) % n_heads]
                    slot_o = slots[(hi + li) % n_heads]
                else:
                    # Exact induction head: current key slot[0] matches lag-1 key slot[2], copies val_slot[1]
                    slot_q = slots[0]
                    slot_k = lag1_slot
                    slot_v = val_slot
                    slot_o = slots[(hi + li) % n_heads]

                Wq[r0:r1, :] = s_qk * (P_lo @ slot_q.T)
                Wk[r0:r1, :] = s_qk * (P_lo @ slot_k.T)
                Wv[r0:r1, :] = slot_v.T
                Wo[:, r0:r1] = resid_scale * slot_o

            blk.q_proj.weight.copy_(Wq.to(dtype=compute_dtype))
            blk.k_proj.weight.copy_(Wk.to(dtype=compute_dtype))
            blk.v_proj.weight.copy_(Wv.to(dtype=compute_dtype))
            blk.o_proj.weight.copy_(Wo.to(dtype=compute_dtype))
            blk.norm1.weight.fill_(1.0)

    layers.to(dtype=compute_dtype)
    return FeynmanPlatonicOperator(
        layers=layers,
        d_model=d_model,
        n_heads=n_heads,
        head_dim=head_dim,
        rope_theta=rope_theta,
        compute_dtype=compute_dtype,
        mode="analytical",
    )


def build_row_shuffle_feynman_operator(
    op: FeynmanPlatonicOperator,
    seed: int = 43,
) -> FeynmanPlatonicOperator:
    """Exact matched row-shuffled null control for ``FeynmanPlatonicOperator``."""
    cloned = copy.deepcopy(op)
    cloned.mode = "row_shuffle"
    shuffled = 0
    with torch.no_grad():
        for qname, mod in cloned.layers.named_modules():
            if not isinstance(mod, nn.Linear):
                continue
            digest = hashlib.sha256(f"feynman_row_shuffle::{seed}::{qname}".encode()).digest()
            mod_seed = int.from_bytes(digest[:8], "little", signed=False) % (2**63 - 1)
            gen = torch.Generator(device="cpu").manual_seed(mod_seed)
            perm = torch.randperm(mod.weight.shape[0], generator=gen).to(mod.weight.device)
            mod.weight.data = mod.weight.data[perm].contiguous()
            if mod.bias is not None:
                mod.bias.data = mod.bias.data[perm].contiguous()
            shuffled += 1
    if shuffled == 0:
        raise RuntimeError("build_row_shuffle_feynman_operator shuffled 0 linear weights")
    for p in cloned.parameters():
        p.requires_grad_(False)
    cloned.eval()
    return cloned
