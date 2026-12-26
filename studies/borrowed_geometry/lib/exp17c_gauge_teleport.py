"""Experiment 17C: Zero-Text Test-Tone Gauge vs. *Plato's Key* (`2612.33762`) &
Gauge-Exact Cross-Architecture Cartridge Teleportation vs. `Cross-LoRA` (`2508.05232`).

Implements all three Phase-V 17C pillars in strict `fp64` linear algebra with
full spot-preemption/schema compatibility (`lib/exp17_schema.py`):

  1. **17C.1 Gauge Showdown (`R_test_tone` vs. `R_platos_key_*`):**
     - ``load_popqa_factual_prompts``: real ``akariasai/PopQA`` factual prompts
       (with explicit deterministic ``--dry`` synthetic fallback; never silent).
     - ``extract_midpoint_states_mode``: non-mutating streaming & in-memory
       midpoint extraction supporting ``mlp_mode in {"intact", "attn_only_slice",
       "attn_only_full"}`` (verified bit-identical source model ``_param_sha256``).
     - ``compute_gauge_geometric_overlap``: active-subspace-restricted
       (``k in {32, 64, 128, 256}``) Frobenius cosine + Grassmannian principal
       angles vs. 20-draw Mezzadri Haar null (eliminating nullspace dilution).
     - ``evaluate_fixed_gauge_physics_stitch``: ``C1a/C2/P2`` stitching with
       ``n_perm=50`` true Sattolo derangements and bounded metrics
       (``compute_bounded_stitch_metrics`` from ``lib/exp17_schema.py``).
     - ``evaluate_english_factual_stitch``: exact *Plato's Key* recipient
       self-swap ceiling + donor->recipient PopQA accuracy + WikiText-2 KL.
     - ``run_gauge_showdown``: decisive 2x2 functional & geometric showdown
       emitting ``GaugeShowdownPairResult``.

  2. **17C.2 Exact Reconciled Rectangular Cartridge Teleportation (`3584 <-> 2048`):**
     - ``fit_exact_procrustes_gauge``: fp64 SVD of ``X_c^T Y_c`` computing
       isometric RMS scales ``s_iso_ab = ||Y_c||_F / ||X_c R||_F`` and
       ``s_iso_ba = ||X_c||_F / ||Y_c R^T||_F`` (eliminating OLS ``rho^3`` SwiGLU
       attenuation!) alongside diagnostic OLS scales ``s_ols``.
     - ``TeleportedSparseGatedSwiGLU``: computes exact Pythagorean
       ``inv_rms_A(h_B) = (||h_hat_A||_2^2 / d_A + eps_A)^(-1/2)`` incorporating
       ``||mu_{A,perp}||_2^2`` & ``d_A`` for ``d_A >= d_B`` (and projected pull
       norm for ``d_A < d_B``), folds BOTH ``gate_norm.weight`` and
       ``mlp_norm.weight`` BEFORE rotation, absorbs exact affine mean-shift biases
       inside ``inv_rms_A``, and pushes output residual delta purely as a tangent
       vector ``W_down_B = s_out * R_delta^T @ W_down_A`` (zero ``mu_B`` bias)
       with separate ``R_in`` (pre-cartridge input site) and ``R_delta``
       (residual delta / output site).
     - ``teleport_lie_trotter_cartridge``: supports Protocol 1 (100% task-blind
       full-package ``(W_in, Cartridge, W_out)``) and Protocol 2 (cartridge-only
       onto fixed ``Target Attn-Only`` lens).
     - ``build_cross_lora_raw_svd_gauges``: faithful ``Cross-LoRA`` (`2508.05232`)
       raw-weight SVD baseline stacking ``[W_Q^T, W_K^T, W_V^T, W_O]`` along
       columns so GQA & ``head_dim != H // n_heads`` (``Qwen3-30B-A3B``) work
       seamlessly.
     - ``build_random_orthogonal_gauges`` & ``evaluate_cartridge_teleportation_arms``
       including ``(0, 5, 50)`` few-shot calibration curves.

  3. **2-Head Weight-Space Verification (`Feynman v2 <-> ar_assoc_d512`):**
     - ``verify_feynman_ar_weight_space_alignment``: rank-clean fp64 Grassmannian
       ``mean cos^2 theta`` of ``K`` & ``V`` subspaces and ``M_QK, M_OV`` operator
       conjugation cosines under ``R_TT`` vs. 50-draw Haar null.
"""
from __future__ import annotations

import copy
import gc
import inspect
import json
import math
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .backbones import (
    RMSNorm,
    ScalarRMSMatcher,
    _SafetensorsCheckpoint,
    _ZeroMLP,
    _build_4d_causal_mask,
    _extract_slice_config_meta,
    _get_base_backbone,
    _get_layer_attention,
    _get_layers_from_base,
    _get_rotary_emb,
    _is_ssm_layer,
    _load_embed_tokens,
    _load_single_layer,
    _replace_layer_mlp_with_zero,
    _resolve_text_model_classes,
)
from .exp8_rosetta import (
    _run_layer_on_batches,
    align_passages_across_tokenizers,
    gather_aligned_states,
    load_rosetta_passages,
    make_repeated_passages,
)
from .exp11_compiler import TinyCompilerLM, probe_per_head_circuit_scores
from .exp12_platonic_ops import _extract_attn_module, _extract_layer_qkvo_weights, _extract_layers
from .exp15a_feynman_procrustes import (
    FeynmanV2Operator,
    LieTrotterContactSwitchModel,
    SparseGatedDomainSwiGLU,
    measure_contact_gate_selectivity,
)
from .exp15c_language_vonneumann import _get_final_norm, _get_lm_head, _param_sha256
from .exp17_schema import (
    BoundedStitchMetrics,
    CartridgeTeleportResult,
    GaugeShowdownPairResult,
    compute_bounded_stitch_metrics,
    sample_true_derangement_perms,
)
from .geometry import (
    _SubBackboneView,
    _batch_task_error,
    _check_finite,
    _decode_from_backbone_exit,
    _is_deep_soft_reg,
    _model_readout_from_captured,
    _run_model_capture_layer_steps,
    _run_second_half_and_readout,
    _split_backbone_halves,
)
from .tasks import TaskBatch, derive_seed
from .transfer import (
    LinearTransferModel,
    TrainConfig,
    _compute_loss_and_metric,
    _mezzadri_orthonormal,
    _rms_norm_paramfree,
    evaluate_lengths,
    train_transfer,
)

__all__ = [
    "MultiTaskLinearTransferModel",
    "TeleportedInputAdapter",
    "TeleportedReadoutDecoder",
    "TeleportedSparseGatedSwiGLU",
    "build_cross_lora_raw_svd_gauges",
    "build_random_orthogonal_gauges",
    "calibrate_affine_for_fixed_rotation",
    "classify_showdown_outcome",
    "compute_gauge_geometric_overlap",
    "evaluate_cartridge_teleportation_arms",
    "evaluate_english_factual_stitch",
    "evaluate_english_factual_stitch_multi",
    "evaluate_fixed_gauge_physics_stitch",
    "evaluate_input_locked_gauge_physics",
    "extract_midpoint_states_mode",
    "fit_exact_procrustes_gauge",
    "fit_layer_gauges_from_captured_states",
    "fit_test_tone_layer_gauges",
    "load_popqa_factual_prompts",
    "run_gauge_showdown",
    "teleport_lie_trotter_cartridge",
    "teleport_switch_exact",
    "teleport_switch_naive_unfolded",
    "train_multitask_test_tone_model",
    "verify_feynman_ar_weight_space_alignment",
]


# ---------------------------------------------------------------------------
# Internal Helpers (Haar Partial Isometry, Orthonormalization, Layer Slicing)
# ---------------------------------------------------------------------------

def _haar_partial_isometry_f64(rows: int, cols: int, seed: int) -> Tensor:
    """Sample a deterministic fp64 Haar partial isometry ``Q`` of shape ``[rows, cols]``.

    Satisfies ``Q.T @ Q == I_cols`` when ``rows >= cols``, and ``Q @ Q.T == I_rows``
    when ``rows <= cols`` (exact Mezzadri-corrected QR in fp64).
    """
    if rows < 1 or cols < 1:
        raise ValueError(f"Expected positive dimensions, got ({rows}, {cols})")
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    work_dev = torch.device("cuda") if (torch.cuda.is_available() and rows * cols >= 262_144) else torch.device("cpu")
    if rows >= cols:
        g = torch.randn((rows, cols), generator=gen, dtype=torch.float64).to(work_dev)
        q, r = torch.linalg.qr(g, mode="reduced")
        diag = torch.diagonal(r)
        sign = torch.where(diag >= 0.0, torch.ones_like(diag), -torch.ones_like(diag))
        return (q * sign.unsqueeze(0)).cpu().contiguous()
    g = torch.randn((cols, rows), generator=gen, dtype=torch.float64).to(work_dev)
    q, r = torch.linalg.qr(g, mode="reduced")
    diag = torch.diagonal(r)
    sign = torch.where(diag >= 0.0, torch.ones_like(diag), -torch.ones_like(diag))
    return (q * sign.unsqueeze(0)).T.cpu().contiguous()


def _orthonormal_basis_svd_f64(mat: Tensor, rel_tol: float = 1e-8) -> Tensor:
    """Return an fp64 orthonormal column basis ``U`` spanning ``col(mat)`` via rank-filtered SVD.

    Crucial for rank-deficient stacked head matrices (e.g. duplicated Feynman slots)
    where un-truncated QR would inject numerical roundoff directions.
    """
    M = mat.detach().to(dtype=torch.float64, device="cpu")
    _check_finite(M, "basis_matrix")
    if M.ndim != 2 or M.shape[0] < 1 or M.shape[1] < 1:
        raise ValueError(f"Expected non-empty 2D matrix, got {tuple(M.shape)}")
    work_dev = torch.device("cuda") if (torch.cuda.is_available() and M.numel() >= 262_144) else torch.device("cpu")
    U, S, _ = torch.linalg.svd(M.to(work_dev), full_matrices=False)
    U, S = U.cpu(), S.cpu()
    if S.numel() == 0 or float(S[0].item()) <= 1e-15:
        return torch.zeros((M.shape[0], 0), dtype=torch.float64)
    thresh = float(S[0].item()) * float(rel_tol)
    keep = S > thresh
    if not bool(keep.any()):
        keep[0] = True
    return U[:, keep].contiguous()


def _single_layer_slice(backbone: nn.Module, layer_idx: int) -> nn.Module:
    """Return a zero-copy 1-layer slice for ``backbone.layers[layer_idx]``."""
    n = len(backbone.layers)
    if not (0 <= layer_idx < n):
        raise ValueError(f"layer_idx={layer_idx} out of bounds for n_layers={n}")
    if hasattr(backbone, "sub_slice") and callable(backbone.sub_slice):
        sub = backbone.sub_slice(layer_idx, layer_idx)
        if len(sub.layers) == 1:
            return sub
        sub_half = backbone.sub_slice(layer_idx, layer_idx + 1)
        if len(sub_half.layers) == 1:
            return sub_half
    return _SubBackboneView(backbone, layer_idx, layer_idx + 1)


def _get_pre_attn_norm_weight_f64(layer: nn.Module, d_model: int) -> Tensor:
    """Extract pre-attention RMSNorm/LayerNorm weight ``gamma [d_model]`` in fp64 (ones if absent)."""
    for attr in ("input_layernorm", "norm1", "ln_1", "attention_norm", "pre_attention_layernorm"):
        mod = getattr(layer, attr, None)
        if isinstance(mod, nn.Module) and hasattr(mod, "weight") and mod.weight is not None:
            w = mod.weight.detach().to(dtype=torch.float64, device="cpu").reshape(-1)
            if w.numel() == d_model:
                return w
    return torch.ones((d_model,), dtype=torch.float64)


def _extract_layer_qkvo_and_norm_f64(
    layer: nn.Module,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, int, int, int]:
    """Return ``(Wq, Wk, Wv, Wo, gamma_in, n_heads, n_kv_heads, head_dim)`` in fp64.

    Properly handles:
      - Separate ``q_proj, k_proj, v_proj, o_proj`` (Qwen2.5, Qwen3Moe with ``head_dim=128``,
        Llama-3.1, OLMoE, TinyCompilerBlock, FeynmanV2Operator).
      - Interleaved ``GPTNeoX`` ``query_key_value`` (``[n_heads, 3, head_dim, d]``).
      - Contiguous fused ``qkv`` / ``c_attn``.
    """
    attn = _extract_attn_module(layer)
    # Check GPTNeoX interleaved query_key_value explicitly
    if hasattr(attn, "query_key_value") and not hasattr(attn, "q_proj"):
        qkv_mod = attn.query_key_value
        o_mod = getattr(attn, "dense", getattr(attn, "o_proj", None))
        if o_mod is None:
            raise ValueError(f"GPTNeoX-like attention {type(attn).__name__} missing dense/o_proj")
        Wqkv = qkv_mod.weight.detach().to(dtype=torch.float64, device="cpu")
        Wo = o_mod.weight.detach().to(dtype=torch.float64, device="cpu")
        d_model = int(Wqkv.shape[1])
        n_heads = int(
            getattr(attn, "num_attention_heads", None)
            or getattr(attn, "num_heads", None)
            or getattr(getattr(attn, "config", None), "num_attention_heads", 0)
        )
        if n_heads < 1:
            raise ValueError(f"Could not determine n_heads for {type(attn).__name__}")
        head_dim = int(Wqkv.shape[0]) // (3 * n_heads)
        qkv_4d = Wqkv.view(n_heads, 3, head_dim, d_model)
        Wq = qkv_4d[:, 0, :, :].reshape(n_heads * head_dim, d_model).contiguous()
        Wk = qkv_4d[:, 1, :, :].reshape(n_heads * head_dim, d_model).contiguous()
        Wv = qkv_4d[:, 2, :, :].reshape(n_heads * head_dim, d_model).contiguous()
        gamma_in = _get_pre_attn_norm_weight_f64(layer, d_model)
        return Wq, Wk, Wv, Wo, gamma_in, n_heads, n_heads, head_dim

    Wq, Wk, Wv, Wo, n_heads, n_kv_heads = _extract_layer_qkvo_weights(layer)
    d_model = int(Wq.shape[1])
    head_dim = int(Wq.shape[0]) // int(n_heads)
    gamma_in = _get_pre_attn_norm_weight_f64(layer, d_model)
    return Wq, Wk, Wv, Wo, gamma_in, n_heads, n_kv_heads, head_dim


# ---------------------------------------------------------------------------
# Section 1: Exact fp64 Rectangular Procrustes Gauge & Grassmannian Geometry
# ---------------------------------------------------------------------------

def fit_exact_procrustes_gauge(
    H_src: Tensor,
    H_tgt: Tensor,
    *,
    scale_mode: str = "iso",
    max_svd_vecs: int = 512,
) -> dict[str, Any]:
    """Exact fp64 centered rectangular Orthogonal Procrustes + isometric RMS scale gauge.

    Solves ``M = X_c^T Y_c = U Sigma V^T``, ``R = U V^T in R^{d_src x d_tgt}`` and
    computes BOTH:
      - **Isometric RMS scales** (default, eliminating OLS ``rho^3`` SwiGLU attenuation!):
        ``s_iso_ab = ||Y_c||_F / ||X_c R||_F``
        ``s_iso_ba = ||X_c||_F / ||Y_c R^T||_F``
        (Satisfies ``s_iso_ab * s_iso_ba == 1`` to ``1e-15`` on exact twins of any shape!)
      - **OLS projection scales** (logged for diagnostics):
        ``s_ols_ab = tr(Sigma) / ||X_c R||_F^2``
        ``s_ols_ba = tr(Sigma) / ||Y_c R^T||_F^2``

    Returns fp64 ``R``, ``mu_src``, ``mu_tgt``, scales, active SVD bases, and fp32
    ``S``, ``b`` for direct ``F.linear(h_src, S, b)`` stitching compatibility.
    """
    if scale_mode not in ("iso", "ols"):
        raise ValueError(f"scale_mode must be 'iso' or 'ols', got {scale_mode!r}")

    if H_src.ndim == 3 and H_tgt.ndim == 3:
        if H_src.shape[:2] != H_tgt.shape[:2]:
            raise ValueError(
                f"Mismatched [N, T] shapes: {tuple(H_src.shape[:2])} vs {tuple(H_tgt.shape[:2])}"
            )
        X_in = H_src.reshape(-1, H_src.shape[-1])
        Y_in = H_tgt.reshape(-1, H_tgt.shape[-1])
    elif H_src.ndim == 2 and H_tgt.ndim == 2:
        if H_src.shape[0] != H_tgt.shape[0]:
            raise ValueError(f"Mismatched row counts: {H_src.shape[0]} vs {H_tgt.shape[0]}")
        X_in = H_src
        Y_in = H_tgt
    else:
        raise ValueError(
            f"Expected matching 2D or 3D tensors, got {tuple(H_src.shape)} and {tuple(H_tgt.shape)}"
        )

    if X_in.shape[0] < 2:
        raise ValueError(f"Need at least 2 rows for Procrustes gauge, got {X_in.shape[0]}")

    Xd = X_in.detach().to(dtype=torch.float64, device="cpu")
    Yd = Y_in.detach().to(dtype=torch.float64, device="cpu")
    _check_finite(Xd, "H_src")
    _check_finite(Yd, "H_tgt")

    mu_src = Xd.mean(dim=0)  # [d_src]
    mu_tgt = Yd.mean(dim=0)  # [d_tgt]
    Xc = Xd - mu_src
    Yc = Yd - mu_tgt

    x_fro = float(torch.linalg.norm(Xc).item())
    y_fro = float(torch.linalg.norm(Yc).item())
    if not math.isfinite(x_fro) or x_fro <= 1e-15:
        raise ValueError(f"Degenerate zero-variance H_src in Procrustes: ||X_c||_F={x_fro}")
    if not math.isfinite(y_fro) or y_fro <= 1e-15:
        raise ValueError(f"Degenerate zero-variance H_tgt in Procrustes: ||Y_c||_F={y_fro}")

    M = Xc.T @ Yc  # [d_src, d_tgt]
    if M.numel() >= 512 * 512 and torch.cuda.is_available():
        U_g, sigmas_g, Vh_g = torch.linalg.svd(M.cuda(), full_matrices=False)
        R_g = U_g @ Vh_g
        U = U_g.cpu()
        sigmas = sigmas_g.cpu()
        Vh = Vh_g.cpu()
        R = R_g.cpu().contiguous()
        del U_g, sigmas_g, Vh_g, R_g
    else:
        U, sigmas, Vh = torch.linalg.svd(M, full_matrices=False)  # U:[d_src, r], Vh:[r, d_tgt]
        R = (U @ Vh).contiguous()  # [d_src, d_tgt], partial isometry

    xr_fro = float(torch.linalg.norm(Xc @ R).item())
    yrt_fro = float(torch.linalg.norm(Yc @ R.T).item())
    if not math.isfinite(xr_fro) or xr_fro <= 1e-15:
        raise ValueError(f"Degenerate projected norm ||X_c R||_F={xr_fro}")
    if not math.isfinite(yrt_fro) or yrt_fro <= 1e-15:
        raise ValueError(f"Degenerate projected norm ||Y_c R^T||_F={yrt_fro}")

    trace_val = float(sigmas.sum().item())
    s_iso_ab = float(y_fro / xr_fro)
    s_iso_ba = float(x_fro / yrt_fro)
    s_ols_ab = float(trace_val / (xr_fro * xr_fro))
    s_ols_ba = float(trace_val / (yrt_fro * yrt_fro))

    scale_ab = s_iso_ab if scale_mode == "iso" else s_ols_ab
    scale_ba = s_iso_ba if scale_mode == "iso" else s_ols_ba

    # Evaluate both iso and ols fit R^2 / MSE on Y
    sst_y = y_fro * y_fro
    W_iso = s_iso_ab * R
    b_iso = mu_tgt - mu_src @ W_iso
    sse_iso = float(((Yd - (Xd @ W_iso + b_iso)) ** 2).sum().item())
    fit_r2_iso = float(1.0 - sse_iso / sst_y) if sst_y > 0.0 else 0.0
    fit_mse_iso = float(sse_iso / max(Yd.numel(), 1))

    W_ols = s_ols_ab * R
    b_ols = mu_tgt - mu_src @ W_ols
    sse_ols = float(((Yd - (Xd @ W_ols + b_ols)) ** 2).sum().item())
    fit_r2_ols = float(1.0 - sse_ols / sst_y) if sst_y > 0.0 else 0.0
    fit_mse_ols = float(sse_ols / max(Yd.numel(), 1))

    W_act = scale_ab * R
    b_act = mu_tgt - mu_src @ W_act

    # Reverse affine map (B -> A) for convenience
    W_ba_act = scale_ba * R.T
    b_ba_act = mu_src - mu_tgt @ W_ba_act

    k_keep = min(int(max_svd_vecs), int(U.shape[1]))
    active_basis_src = U[:, :k_keep].contiguous()
    active_basis_tgt = Vh[:k_keep, :].T.contiguous()

    return {
        "S": W_act.T.to(dtype=torch.float32).contiguous(),          # [d_tgt, d_src]
        "b": b_act.to(dtype=torch.float32).contiguous(),            # [d_tgt]
        "S_ols": W_ols.T.to(dtype=torch.float32).contiguous(),
        "b_ols": b_ols.to(dtype=torch.float32).contiguous(),
        "S_iso": W_iso.T.to(dtype=torch.float32).contiguous(),
        "b_iso": b_iso.to(dtype=torch.float32).contiguous(),
        "S_ba": W_ba_act.T.to(dtype=torch.float32).contiguous(),    # [d_src, d_tgt]
        "b_ba": b_ba_act.to(dtype=torch.float32).contiguous(),      # [d_src]
        "R": R,                                                      # [d_src, d_tgt] fp64
        "scale": float(scale_ab),
        "scale_ab": float(scale_ab),
        "scale_ba": float(scale_ba),
        "s_iso_ab": float(s_iso_ab),
        "s_iso_ba": float(s_iso_ba),
        "s_ols_ab": float(s_ols_ab),
        "s_ols_ba": float(s_ols_ba),
        "s_iso_product": float(s_iso_ab * s_iso_ba),
        "scale_mode": scale_mode,
        "mu_src": mu_src,                                            # [d_src] fp64
        "mu_tgt": mu_tgt,                                            # [d_tgt] fp64
        "fit_r2": float(fit_r2_iso if scale_mode == "iso" else fit_r2_ols),
        "fit_mse": float(fit_mse_iso if scale_mode == "iso" else fit_mse_ols),
        "fit_r2_iso": float(fit_r2_iso),
        "fit_mse_iso": float(fit_mse_iso),
        "fit_r2_ols": float(fit_r2_ols),
        "fit_mse_ols": float(fit_mse_ols),
        "d_src": int(Xd.shape[1]),
        "d_tgt": int(Yd.shape[1]),
        "n_samples": int(Xd.shape[0]),
        "active_basis_src": active_basis_src,                        # [d_src, k_keep] fp64
        "active_basis_tgt": active_basis_tgt,                        # [d_tgt, k_keep] fp64
        "singular_values": sigmas[:k_keep].contiguous(),             # [k_keep] fp64
    }


def calibrate_affine_for_fixed_rotation(
    R: Tensor,
    H_src: Tensor,
    H_tgt: Tensor,
    *,
    scale_mode: str = "ols",
    clamp_nonneg_ols: bool = True,
) -> dict[str, Any]:
    """Hold rotation/partial-isometry ``R`` strictly frozen and fit ONLY the target-domain
    centering means ``(mu_src, mu_tgt)`` and 1 uniform scalar ``s`` in fp64.

    Essential for apples-to-apples cross-domain 17C.1 Showdown evaluation (Physics <-> English):
    guarantees an exact unified gauge ``R_TT == R_PK == Q`` transfers at 100% fidelity across
    domains with distinct mean/RMS scales without learning any directional freedom.
    """
    if scale_mode not in ("iso", "ols"):
        raise ValueError(f"scale_mode must be 'iso' or 'ols', got {scale_mode!r}")

    if H_src.ndim == 3 and H_tgt.ndim == 3:
        if H_src.shape[:2] != H_tgt.shape[:2]:
            raise ValueError(
                f"Mismatched [N, T] shapes: {tuple(H_src.shape[:2])} vs {tuple(H_tgt.shape[:2])}"
            )
        X_in = H_src.reshape(-1, H_src.shape[-1])
        Y_in = H_tgt.reshape(-1, H_tgt.shape[-1])
    elif H_src.ndim == 2 and H_tgt.ndim == 2:
        if H_src.shape[0] != H_tgt.shape[0]:
            raise ValueError(f"Mismatched row counts: {H_src.shape[0]} vs {H_tgt.shape[0]}")
        X_in = H_src
        Y_in = H_tgt
    else:
        raise ValueError(
            f"Expected matching 2D or 3D tensors, got {tuple(H_src.shape)} and {tuple(H_tgt.shape)}"
        )

    if X_in.shape[0] < 2:
        raise ValueError(f"Need at least 2 rows for fixed-R calibration, got {X_in.shape[0]}")

    R64 = R.detach().to(dtype=torch.float64, device="cpu")
    Xd = X_in.detach().to(dtype=torch.float64, device="cpu")
    Yd = Y_in.detach().to(dtype=torch.float64, device="cpu")
    _check_finite(R64, "R")
    _check_finite(Xd, "H_src")
    _check_finite(Yd, "H_tgt")

    d_src, d_tgt = int(Xd.shape[1]), int(Yd.shape[1])
    if R64.shape != (d_src, d_tgt):
        raise ValueError(f"R shape {tuple(R64.shape)} != ({d_src}, {d_tgt})")

    mu_src = Xd.mean(dim=0)
    mu_tgt = Yd.mean(dim=0)
    Xc = Xd - mu_src
    Yc = Yd - mu_tgt

    XR = Xc @ R64
    xr_fro_sq = float((XR * XR).sum().item())
    y_fro = float(torch.linalg.norm(Yc).item())
    x_fro = float(torch.linalg.norm(Xc).item())
    yrt_fro = float(torch.linalg.norm(Yc @ R64.T).item())

    if xr_fro_sq <= 1e-15 or not math.isfinite(xr_fro_sq):
        s_ols = 0.0
        s_iso = 1.0
    else:
        raw_ols = float((XR * Yc).sum().item() / xr_fro_sq)
        s_ols = max(raw_ols, 0.0) if clamp_nonneg_ols else raw_ols
        s_iso = float(y_fro / math.sqrt(xr_fro_sq))

    s_iso_ba = float(x_fro / max(yrt_fro, 1e-15)) if yrt_fro > 1e-15 else 1.0
    s_ols_ba = float((XR * Yc).sum().item() / max(yrt_fro * yrt_fro, 1e-15)) if yrt_fro > 1e-15 else 0.0
    if clamp_nonneg_ols:
        s_ols_ba = max(s_ols_ba, 0.0)

    scale_ab = s_ols if scale_mode == "ols" else s_iso
    scale_ba = s_ols_ba if scale_mode == "ols" else s_iso_ba

    W = scale_ab * R64
    b_d = mu_tgt - mu_src @ W
    W_ba = scale_ba * R64.T
    b_ba = mu_src - mu_tgt @ W_ba

    return {
        "S": W.T.to(dtype=torch.float32).contiguous(),
        "b": b_d.to(dtype=torch.float32).contiguous(),
        "S_ba": W_ba.T.to(dtype=torch.float32).contiguous(),
        "b_ba": b_ba.to(dtype=torch.float32).contiguous(),
        "R": R64,
        "scale": float(scale_ab),
        "scale_ab": float(scale_ab),
        "scale_ba": float(scale_ba),
        "s_iso_ab": float(s_iso),
        "s_iso_ba": float(s_iso_ba),
        "s_ols_ab": float(s_ols),
        "s_ols_ba": float(s_ols_ba),
        "scale_mode": scale_mode,
        "mu_src": mu_src,
        "mu_tgt": mu_tgt,
        "d_src": d_src,
        "d_tgt": d_tgt,
    }


def compute_gauge_geometric_overlap(
    R1: Tensor,
    R2: Tensor,
    *,
    active_basis_a: Tensor | None = None,
    ks: Sequence[int] = (32, 64, 128, 256),
    n_haar_draws: int = 20,
    seed: int = 17001,
) -> dict[str, Any]:
    """Exact fp64 full-matrix & active-subspace-restricted Grassmannian overlap vs. Haar null.

    Eliminates nullspace dilution by restricting both ``R1`` and ``R2`` onto the
    top-``k`` active computational subspace ``U_{A,k} in R^{d_A x k}``, measuring:
      - Restricted Frobenius cosine:
        ``rho_k = <U_{A,k}^T R1, U_{A,k}^T R2>_F / (||U_{A,k}^T R1||_F ||U_{A,k}^T R2||_F)``
      - Grassmannian principal angles between ``col((U_{A,k}^T R1)^T)`` and
        ``col((U_{A,k}^T R2)^T)``: ``mean_cos`` and ``mean_cos2``
      - Exact ``n_haar_draws`` Mezzadri Haar-orthogonal partial-isometry null
        (mean, std, z-score) for both full-matrix and every subspace rank ``k``.
    """
    A1 = R1.detach().to(dtype=torch.float64, device="cpu")
    A2 = R2.detach().to(dtype=torch.float64, device="cpu")
    if A1.ndim != 2 or A2.ndim != 2 or A1.shape != A2.shape:
        raise ValueError(f"Expected matching 2D gauge matrices, got {tuple(A1.shape)} vs {tuple(A2.shape)}")
    _check_finite(A1, "R1")
    _check_finite(A2, "R2")
    if n_haar_draws < 2:
        raise ValueError(f"n_haar_draws must be >= 2, got {n_haar_draws}")

    d_a, d_b = int(A1.shape[0]), int(A1.shape[1])
    r_min = min(d_a, d_b)

    def _frob_inner_normed(X: Tensor, Y: Tensor) -> float:
        return float((X * Y).sum().item() / float(r_min))

    def _frob_cos(X: Tensor, Y: Tensor) -> float:
        nx = float(torch.linalg.norm(X).item())
        ny = float(torch.linalg.norm(Y).item())
        if nx <= 1e-15 or ny <= 1e-15:
            return 0.0
        return float((X * Y).sum().item() / (nx * ny))

    full_rho_frob = _frob_inner_normed(A1, A2)
    full_frob_cos = _frob_cos(A1, A2)

    haar_mats = [
        _haar_partial_isometry_f64(d_a, d_b, seed=int(seed) + 1009 * draw_i)
        for draw_i in range(int(n_haar_draws))
    ]
    full_null_vals = np.array([_frob_inner_normed(A1, Q) for Q in haar_mats], dtype=np.float64)
    full_haar_mean = float(np.mean(full_null_vals))
    full_haar_std = float(np.std(full_null_vals, ddof=1))
    full_haar_z = float((full_rho_frob - full_haar_mean) / max(full_haar_std, 1e-12))

    # Optional active-subspace-restricted analysis
    by_k: dict[str, dict[str, Any]] = {}
    if active_basis_a is not None:
        U_raw = active_basis_a.detach().to(dtype=torch.float64, device="cpu")
        if U_raw.ndim != 2 or U_raw.shape[0] != d_a:
            raise ValueError(
                f"active_basis_a must have shape [{d_a}, K], got {tuple(U_raw.shape)}"
            )
        _check_finite(U_raw, "active_basis_a")
        # Ensure columns are orthonormal without permuting the prefix order
        U_orth, _ = torch.linalg.qr(U_raw, mode="reduced")
        k_avail = int(U_orth.shape[1])

        def _grassmann_stats(P1: Tensor, P2: Tensor) -> tuple[float, float, float]:
            rho_val = _frob_cos(P1, P2)
            Q1 = _orthonormal_basis_svd_f64(P1.T)
            Q2 = _orthonormal_basis_svd_f64(P2.T)
            if Q1.shape[1] == 0 or Q2.shape[1] == 0:
                return rho_val, 0.0, 0.0
            sv = torch.linalg.svdvals(Q1.T @ Q2).clamp(0.0, 1.0)
            return rho_val, float(sv.mean().item()), float((sv * sv).mean().item())

        for k_req in ks:
            k = int(k_req)
            if k < 1 or k > min(k_avail, d_a, d_b):
                continue
            U_k = U_orth[:, :k]
            P1 = U_k.T @ A1  # [k, d_b]
            P2 = U_k.T @ A2  # [k, d_b]
            rho_k, mean_cos, mean_cos2 = _grassmann_stats(P1, P2)

            null_rhos: list[float] = []
            null_cos2s: list[float] = []
            for Q in haar_mats:
                PQ = U_k.T @ Q
                nr, _, nc2 = _grassmann_stats(P1, PQ)
                null_rhos.append(nr)
                null_cos2s.append(nc2)

            nr_arr = np.asarray(null_rhos, dtype=np.float64)
            nc2_arr = np.asarray(null_cos2s, dtype=np.float64)
            nr_mean = float(np.mean(nr_arr))
            nr_std = float(np.std(nr_arr, ddof=1))
            nc2_mean = float(np.mean(nc2_arr))
            nc2_std = float(np.std(nc2_arr, ddof=1))

            by_k[str(k)] = {
                "k": int(k),
                "rho_k": float(rho_k),
                "abs_rho_k": float(abs(rho_k)),
                "mean_cos": float(mean_cos),
                "mean_cos2": float(mean_cos2),
                "rho_k_haar_mean": nr_mean,
                "rho_k_haar_std": nr_std,
                "rho_k_haar_z": float((rho_k - nr_mean) / max(nr_std, 1e-12)),
                "mean_cos2_haar_mean": nc2_mean,
                "mean_cos2_haar_std": nc2_std,
                "mean_cos2_haar_z": float((mean_cos2 - nc2_mean) / max(nc2_std, 1e-12)),
            }

    return {
        "d_a": d_a,
        "d_b": d_b,
        "n_haar_draws": int(n_haar_draws),
        "full_rho_frob": float(full_rho_frob),
        "full_frob_cos": float(full_frob_cos),
        "full_haar_mean": full_haar_mean,
        "full_haar_std": full_haar_std,
        "full_haar_z": full_haar_z,
        "by_k": by_k,
    }


# ---------------------------------------------------------------------------
# Section 2: 17C.1 Gauge Showdown (PopQA, 3-Mode Midpoint Extraction, 2x2 Eval)
# ---------------------------------------------------------------------------

def _parse_possible_answers(raw: Any) -> list[str]:
    """Robustly parse PopQA ``possible_answers`` (JSON string or list)."""
    if isinstance(raw, list):
        return [str(x).strip() for x in raw if str(x).strip()]
    if isinstance(raw, str):
        s = raw.strip()
        if s.startswith("["):
            try:
                parsed = json.loads(s)
                if isinstance(parsed, list):
                    return [str(x).strip() for x in parsed if str(x).strip()]
            except Exception:
                pass
        if s:
            return [s]
    return []


def load_popqa_factual_prompts(
    n_train: int = 2000,
    n_eval: int = 500,
    *,
    dry: bool = False,
    seed: int = 17042,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load strictly disjoint train/eval PopQA factual prompts (exact *Plato's Key* protocol).

    When ``dry=True``, generates deterministic synthetic factual prompts with
    zero network calls. When ``dry=False``, loads real ``akariasai/PopQA`` via
    ``datasets.load_dataset`` and fails loudly if unavailable (never silently faking!).
    """
    if n_train < 1 or n_eval < 1:
        raise ValueError(f"Expected n_train >= 1 and n_eval >= 1, got ({n_train}, {n_eval})")

    total_need = int(n_train) + int(n_eval)
    rng = np.random.default_rng(int(seed))

    if dry:
        relations = (
            ("capital", "What is the capital of Country{i}?", "City{i}"),
            ("author", "Who wrote the novel Book{i}?", "Author{i}"),
            ("inventor", "Who invented the Device{i}?", "Scientist{i}"),
            ("sport", "What sport is played in League{i}?", "Sport{i}"),
        )
        rows: list[dict[str, Any]] = []
        for idx in range(total_need):
            prop, q_tpl, a_tpl = relations[idx % len(relations)]
            q = q_tpl.format(i=idx)
            ans = a_tpl.format(i=idx)
            prompt = f"Question: {q}\nAnswer:"
            rows.append(
                {
                    "id": int(idx),
                    "text": prompt,
                    "prompt": prompt,
                    "question": q,
                    "primary_answer": ans,
                    "answers": [ans],
                    "prop": prop,
                }
            )
        order = rng.permutation(len(rows)).tolist()
        shuffled = [rows[i] for i in order]
        return shuffled[:n_train], shuffled[n_train : n_train + n_eval]

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "Real PopQA loading requires the `datasets` package (`pip install datasets`). "
            "Pass dry=True only for synthetic unit/smoke tests."
        ) from exc

    ds = load_dataset("akariasai/PopQA", split="test")
    parsed_rows: list[dict[str, Any]] = []
    for i, item in enumerate(ds):
        q = str(item.get("question", "")).strip()
        if not q:
            continue
        ans_list = _parse_possible_answers(item.get("possible_answers", []))
        primary = str(item.get("obj", "")).strip()
        if primary and primary not in ans_list:
            ans_list.insert(0, primary)
        if not ans_list:
            continue
        prompt = f"Question: {q}\nAnswer:"
        parsed_rows.append(
            {
                "id": int(item.get("id", i)),
                "text": prompt,
                "prompt": prompt,
                "question": q,
                "primary_answer": ans_list[0],
                "answers": ans_list,
                "prop": str(item.get("prop", "")),
            }
        )

    if len(parsed_rows) < total_need:
        raise RuntimeError(
            f"PopQA yielded only {len(parsed_rows)} usable rows, need {total_need}"
        )

    order = rng.permutation(len(parsed_rows)).tolist()
    chosen = [parsed_rows[i] for i in order[:total_need]]
    return chosen[:n_train], chosen[n_train : n_train + n_eval]


@torch.no_grad()
def extract_midpoint_states_mode(
    model_or_repo: nn.Module | str | Path,
    layer_in: int,
    layer_mid: int,
    layer_out: int,
    prompts_or_passages: Sequence[dict[str, Any] | str],
    tok: Any,
    *,
    mlp_mode: str = "intact",
    device: torch.device | str = "cpu",
    compute_dtype: torch.dtype = torch.bfloat16,
    batch_size: int = 32,
    max_len: int = 256,
    revision: str | None = None,
) -> dict[str, Any]:
    """Extract per-prompt fp32 hidden states at ``(in, mid, out)`` across 3 MLP modes
    WITHOUT mutating the caller's ``hf_model``.

    ``mlp_mode`` options:
      - ``"intact"``: all layers ``0..layer_out`` keep their original MLPs/MoEs.
      - ``"attn_only_slice"``: prefix ``0..layer_in-1`` intact; slice ``layer_in..layer_out``
        uses ``_ZeroMLP`` (zero lexical ROM inside the aligned slice).
      - ``"attn_only_full"``: ALL layers ``0..layer_out`` use ``_ZeroMLP``
        (100% zero MLP lexical ROM from layer 0 onward).

    For repo paths, streams layer-by-layer via ``_SafetensorsCheckpoint`` with
    ``zero_mlp=True`` on muted layers so MoE experts are never even loaded from disk!
    """
    if mlp_mode not in ("intact", "attn_only_slice", "attn_only_full"):
        raise ValueError(
            f"mlp_mode must be 'intact', 'attn_only_slice', or 'attn_only_full', got {mlp_mode!r}"
        )
    if not (0 <= layer_in <= layer_mid <= layer_out):
        raise ValueError(
            f"Expected 0 <= layer_in <= layer_mid <= layer_out, got ({layer_in}, {layer_mid}, {layer_out})"
        )
    if not prompts_or_passages:
        raise ValueError("prompts_or_passages must be non-empty")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    def _should_zero_mlp(L: int) -> bool:
        if mlp_mode == "intact":
            return False
        if mlp_mode == "attn_only_slice":
            return layer_in <= L <= layer_out
        return 0 <= L <= layer_out

    dev = torch.device(device)
    ids_list: list[Tensor] = []
    lengths: list[int] = []
    for item in prompts_or_passages:
        text = item if isinstance(item, str) else str(item.get("text", item.get("prompt", "")))
        enc = tok(
            text,
            add_special_tokens=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        )
        raw_ids = enc["input_ids"]
        if isinstance(raw_ids, Tensor):
            ids = raw_ids[0].to(dtype=torch.long) if raw_ids.ndim == 2 else raw_ids.to(dtype=torch.long)
        else:
            ids = torch.tensor(raw_ids, dtype=torch.long)
        ids_list.append(ids)
        lengths.append(int(ids.shape[0]))

    states_in: list[Tensor] | None = None
    states_mid: list[Tensor] | None = None
    states_out: list[Tensor] | None = None

    if isinstance(model_or_repo, (str, Path)):
        needed_layers = list(range(layer_out + 1))
        with _SafetensorsCheckpoint(
            model_or_repo,
            revision=revision,
            needed_layer_indices=needed_layers,
            include_embeddings=True,
        ) as ckpt:
            assert ckpt.snapshot_dir is not None
            text_cfg, _, layer_cls, rotary_cls, embed_meta, resolved_attn_impl = (
                _resolve_text_model_classes(ckpt.snapshot_dir)
            )
            if hasattr(text_cfg, "num_experts") or hasattr(text_cfg, "n_routed_experts"):
                text_cfg.output_router_logits = False
                if dev.type == "cuda" and compute_dtype in (torch.bfloat16, torch.float16):
                    text_cfg._experts_implementation = "grouped_mm"
            num_layers = int(text_cfg.num_hidden_layers)
            if layer_out >= num_layers:
                raise ValueError(f"layer_out={layer_out} >= num_hidden_layers={num_layers}")

            embed = _load_embed_tokens(ckpt, embed_meta, compute_dtype).to(dev)
            embed.eval()
            hidden_list = [embed(ids.unsqueeze(0).to(dev))[0].detach().cpu() for ids in ids_list]
            del embed
            if dev.type == "cuda":
                torch.cuda.empty_cache()

            rotary_emb = rotary_cls(text_cfg).to(device=dev) if rotary_cls is not None else None
            rotary_has_lt = (
                rotary_emb is not None
                and "layer_type" in inspect.signature(rotary_emb.forward).parameters
            )
            hidden_dim, layer_types, sliding_window, _ = _extract_slice_config_meta(
                text_cfg, needed_layers
            )

            if layer_in == 0:
                states_in = [h.float().clone() for h in hidden_list]

            for L in range(layer_out + 1):
                z_mlp = _should_zero_mlp(L)
                layer = _load_single_layer(
                    ckpt, text_cfg, layer_cls, L, compute_dtype, zero_mlp=z_mlp
                ).to(dev)
                layer.eval()
                try:
                    hidden_list = _run_layer_on_batches(
                        layer=layer,
                        hidden_list=hidden_list,
                        lengths=lengths,
                        batch_size=batch_size,
                        device=dev,
                        compute_dtype=compute_dtype,
                        rotary_emb=rotary_emb,
                        rotary_has_layer_type=rotary_has_lt,
                        layer_type=layer_types[L],
                        sliding_window=sliding_window,
                        attn_impl=resolved_attn_impl,
                    )
                finally:
                    del layer
                    gc.collect()
                    if dev.type == "cuda":
                        torch.cuda.empty_cache()

                if L + 1 == layer_in:
                    states_in = [h.float().clone() for h in hidden_list]
                if L == layer_mid:
                    states_mid = [h.float().clone() for h in hidden_list]
                if L == layer_out:
                    states_out = [h.float().clone() for h in hidden_list]

            del rotary_emb
    else:
        hf_model = model_or_repo
        was_training = hf_model.training
        hf_model.eval()
        try:
            base = _get_base_backbone(hf_model)
            all_layers = _get_layers_from_base(base)
            if layer_out >= len(all_layers):
                raise ValueError(f"layer_out={layer_out} >= {len(all_layers)} layers")

            cfg = getattr(base, "config", getattr(hf_model, "config", None))
            indices = list(range(layer_out + 1))
            hidden_dim, layer_types, sliding_window, attn_impl = _extract_slice_config_meta(
                cfg, indices
            )

            embed = (
                hf_model.get_input_embeddings()
                if hasattr(hf_model, "get_input_embeddings")
                else getattr(base, "embed_tokens")
            )
            embed_dev = next(embed.parameters()).device
            hidden_list = [
                embed(ids.unsqueeze(0).to(embed_dev))[0].detach().to(dtype=compute_dtype).cpu()
                for ids in ids_list
            ]

            rotary_src = _get_rotary_emb(hf_model, base)
            rotary_emb = copy.deepcopy(rotary_src).to(device=dev) if rotary_src is not None else None
            rotary_has_lt = (
                rotary_emb is not None
                and "layer_type" in inspect.signature(rotary_emb.forward).parameters
            )

            if layer_in == 0:
                states_in = [h.float().clone() for h in hidden_list]

            for L in range(layer_out + 1):
                layer = copy.deepcopy(all_layers[L])
                if _should_zero_mlp(L):
                    _replace_layer_mlp_with_zero(layer)
                layer = layer.to(device=dev, dtype=compute_dtype)
                layer.eval()
                try:
                    hidden_list = _run_layer_on_batches(
                        layer=layer,
                        hidden_list=hidden_list,
                        lengths=lengths,
                        batch_size=batch_size,
                        device=dev,
                        compute_dtype=compute_dtype,
                        rotary_emb=rotary_emb,
                        rotary_has_layer_type=rotary_has_lt,
                        layer_type=layer_types[L],
                        sliding_window=sliding_window,
                        attn_impl=attn_impl,
                    )
                finally:
                    del layer

                if L + 1 == layer_in:
                    states_in = [h.float().clone() for h in hidden_list]
                if L == layer_mid:
                    states_mid = [h.float().clone() for h in hidden_list]
                if L == layer_out:
                    states_out = [h.float().clone() for h in hidden_list]
        finally:
            if was_training:
                hf_model.train()

    assert states_in is not None and states_mid is not None and states_out is not None
    last_in = torch.stack([h[-1] for h in states_in], dim=0).contiguous()    # [N, H] fp32
    last_mid = torch.stack([h[-1] for h in states_mid], dim=0).contiguous()  # [N, H] fp32
    return {
        "in": states_in,
        "mid": states_mid,
        "out": states_out,
        "last_in": last_in,
        "last_mid": last_mid,
        "token_lengths": lengths,
        "input_ids": ids_list,
        "layer_in": int(layer_in),
        "layer_mid": int(layer_mid),
        "layer_out": int(layer_out),
        "hidden_dim": int(hidden_dim),
        "mlp_mode": mlp_mode,
    }


def _first_answer_token_ids(tok: Any, answers: Sequence[str]) -> set[int]:
    """Collect valid first-token IDs for PopQA answers (handling leading space & bare forms)."""
    valid: set[int] = set()
    for ans in answers:
        clean = str(ans).strip()
        if not clean:
            continue
        for variant in (f" {clean}", clean, f" {clean.lower()}", clean.lower()):
            try:
                if hasattr(tok, "encode"):
                    ids = tok.encode(variant, add_special_tokens=False)
                else:
                    ids = tok(variant, add_special_tokens=False)["input_ids"]
            except TypeError:
                ids = tok(variant)["input_ids"]
            if isinstance(ids, Tensor):
                ids = ids.reshape(-1).tolist()
            if ids:
                valid.add(int(ids[0]))
    return valid


@torch.no_grad()
def _run_model_suffix_multi_to_last_logits(
    model_or_repo: nn.Module | str | Path,
    hidden_sets: Mapping[str, tuple[list[Tensor], list[int]]],
    layer_mid: int,
    *,
    device: torch.device,
    compute_dtype: torch.dtype,
    batch_size: int = 32,
    revision: str | None = None,
) -> dict[str, Tensor]:
    """Run ``layers[layer_mid+1 .. N-1] + final_norm + lm_head`` over multiple named
    hidden-state sets in ONE single streaming pass (each suffix layer loaded ONCE from disk!).

    Returns ``{name: logits_fp32_cpu [N, V]}`` without mutating ``model_or_repo``.
    """
    cur_sets: dict[str, list[Tensor]] = {
        k: [h.detach().to(dtype=compute_dtype, device="cpu") for h in h_list]
        for k, (h_list, _) in hidden_sets.items()
    }
    len_sets: dict[str, list[int]] = {k: list(lens) for k, (_, lens) in hidden_sets.items()}

    if isinstance(model_or_repo, (str, Path)):
        from transformers import AutoConfig

        top_cfg_pre = AutoConfig.from_pretrained(model_or_repo, revision=revision)
        text_cfg_pre = getattr(top_cfg_pre, "text_config", top_cfg_pre)
        num_layers_pre = int(getattr(text_cfg_pre, "num_hidden_layers"))
        suffix_needed = list(range(layer_mid + 1, num_layers_pre))

        with _SafetensorsCheckpoint(
            model_or_repo,
            revision=revision,
            needed_layer_indices=suffix_needed,
            include_embeddings=True,
            needed_prefixes=["lm_head.", "model.norm.", "norm.", "transformer.ln_f.", "gpt_neox.final_layer_norm."],
        ) as ckpt:
            assert ckpt.snapshot_dir is not None
            top_cfg = AutoConfig.from_pretrained(ckpt.snapshot_dir)
            text_cfg, _, layer_cls, rotary_cls, embed_meta, resolved_attn_impl = (
                _resolve_text_model_classes(ckpt.snapshot_dir)
            )
            if hasattr(text_cfg, "num_experts") or hasattr(text_cfg, "n_routed_experts"):
                text_cfg.output_router_logits = False
                top_cfg.output_router_logits = False
                if device.type == "cuda" and compute_dtype in (torch.bfloat16, torch.float16):
                    text_cfg._experts_implementation = "grouped_mm"
            num_layers = int(text_cfg.num_hidden_layers)
            suffix_indices = list(range(layer_mid + 1, num_layers))
            _, layer_types, sliding_window, _ = _extract_slice_config_meta(
                text_cfg, list(range(num_layers))
            )
            rotary_emb = rotary_cls(text_cfg).to(device=device) if rotary_cls is not None else None
            rotary_has_lt = (
                rotary_emb is not None
                and "layer_type" in inspect.signature(rotary_emb.forward).parameters
            )
            for L in suffix_indices:
                layer = _load_single_layer(
                    ckpt, text_cfg, layer_cls, L, compute_dtype, zero_mlp=False
                ).to(device)
                layer.eval()
                try:
                    for key in cur_sets:
                        cur_sets[key] = _run_layer_on_batches(
                            layer=layer,
                            hidden_list=cur_sets[key],
                            lengths=len_sets[key],
                            batch_size=batch_size,
                            device=device,
                            compute_dtype=compute_dtype,
                            rotary_emb=rotary_emb,
                            rotary_has_layer_type=rotary_has_lt,
                            layer_type=layer_types[L],
                            sliding_window=sliding_window,
                            attn_impl=resolved_attn_impl,
                        )
                finally:
                    del layer
                    gc.collect()
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
            del rotary_emb

            # Load final norm & lm_head once
            norm_key = None
            for cand in (
                f"{ckpt.prefix}norm.weight",
                "model.norm.weight",
                "norm.weight",
                f"{ckpt.prefix}ln_f.weight",
                f"{ckpt.prefix}final_layer_norm.weight",
            ):
                if ckpt.has_key(cand):
                    norm_key = cand
                    break
            nw = ckpt.get_tensor(norm_key).to(device=device, dtype=torch.float32) if norm_key else None
            nb = None
            if norm_key is not None:
                bias_key = norm_key[:-len(".weight")] + ".bias"
                if ckpt.has_key(bias_key):
                    nb = ckpt.get_tensor(bias_key).to(device=device, dtype=torch.float32)
            eps = float(getattr(text_cfg, "rms_norm_eps", getattr(text_cfg, "layer_norm_epsilon", 1e-6)))

            if ckpt.has_key("lm_head.weight"):
                lm_w = ckpt.get_tensor("lm_head.weight").to(device=device, dtype=compute_dtype)
            elif getattr(top_cfg, "tie_word_embeddings", False):
                embed = _load_embed_tokens(ckpt, embed_meta, compute_dtype).to(device)
                lm_w = embed.weight.detach()
                del embed
            else:
                raise KeyError("Could not locate lm_head.weight in checkpoint for suffix logits")

            out_logits: dict[str, Tensor] = {}
            for key, h_list in cur_sets.items():
                h_last = torch.stack([h[-1] for h in h_list], dim=0).to(device=device, dtype=torch.float32)
                if nw is not None:
                    if nb is not None:
                        h_last = F.layer_norm(h_last, (h_last.shape[-1],), nw, nb, eps=eps)
                    else:
                        h_last = h_last * torch.rsqrt(h_last.pow(2).mean(dim=-1, keepdim=True) + eps) * nw
                chunks: list[Tensor] = []
                for start in range(0, h_last.shape[0], batch_size):
                    hb = h_last[start : start + batch_size].to(dtype=compute_dtype)
                    chunks.append(F.linear(hb, lm_w).float().cpu())
                out_logits[key] = torch.cat(chunks, dim=0)
            del lm_w, nw, nb
            if device.type == "cuda":
                torch.cuda.empty_cache()
            return out_logits

    # In-memory nn.Module path (never mutates model_or_repo)
    hf_model = model_or_repo
    was_training = hf_model.training
    hf_model.eval()
    try:
        base = _get_base_backbone(hf_model)
        all_layers = _get_layers_from_base(base)
        num_layers = len(all_layers)
        cfg = getattr(base, "config", getattr(hf_model, "config", None))
        _, layer_types, sliding_window, attn_impl = _extract_slice_config_meta(
            cfg, list(range(num_layers))
        )
        rotary_src = _get_rotary_emb(hf_model, base)
        rotary_emb = copy.deepcopy(rotary_src).to(device=device) if rotary_src is not None else None
        rotary_has_lt = (
            rotary_emb is not None
            and "layer_type" in inspect.signature(rotary_emb.forward).parameters
        )

        for L in range(layer_mid + 1, num_layers):
            layer = copy.deepcopy(all_layers[L]).to(device=device, dtype=compute_dtype)
            layer.eval()
            try:
                for key in cur_sets:
                    cur_sets[key] = _run_layer_on_batches(
                        layer=layer,
                        hidden_list=cur_sets[key],
                        lengths=len_sets[key],
                        batch_size=batch_size,
                        device=device,
                        compute_dtype=compute_dtype,
                        rotary_emb=rotary_emb,
                        rotary_has_layer_type=rotary_has_lt,
                        layer_type=layer_types[L],
                        sliding_window=sliding_window,
                        attn_impl=attn_impl,
                    )
            finally:
                del layer

        final_norm = _get_final_norm(hf_model)
        fn_copy = copy.deepcopy(final_norm).to(device=device, dtype=compute_dtype) if final_norm is not None else None
        lm_copy = copy.deepcopy(_get_lm_head(hf_model)).to(device=device, dtype=compute_dtype)
        out_logits = {}
        try:
            for key, h_list in cur_sets.items():
                h_last = torch.stack([h[-1] for h in h_list], dim=0).to(device=device, dtype=compute_dtype)
                if fn_copy is not None:
                    h_last = fn_copy(h_last)
                out_logits[key] = lm_copy(h_last).float().cpu()
        finally:
            del fn_copy, lm_copy
        return out_logits
    finally:
        if was_training:
            hf_model.train()


@torch.no_grad()
def evaluate_english_factual_stitch_multi(
    model_a: nn.Module | str | Path,
    model_b: nn.Module | str | Path,
    gauges_by_name: Mapping[str, Mapping[str, Any]],
    eval_prompts: Sequence[dict[str, Any]],
    tok_a: Any,
    tok_b: Any,
    layer_mid_a: int,
    layer_mid_b: int,
    device: torch.device | str = "cpu",
    *,
    wikitext_passages: Sequence[dict[str, Any]] | None = None,
    compute_dtype: torch.dtype = torch.float32,
    batch_size: int = 16,
    max_len: int = 256,
    precomputed_a: dict[str, Any] | None = None,
    precomputed_b: dict[str, Any] | None = None,
    precomputed_wt_a: dict[str, Any] | None = None,
    precomputed_wt_b: dict[str, Any] | None = None,
    cal_h_a: Tensor | None = None,
    cal_h_b: Tensor | None = None,
    wt_cal_h_a: Tensor | None = None,
    wt_cal_h_b: Tensor | None = None,
    n_rand_null_draws: int = 0,
    rand_null_ref_gauge: Mapping[str, Any] | None = None,
    seed: int = 17077,
) -> dict[str, dict[str, Any]]:
    """Batched *Plato's Key* English factual & WikiText-2 evaluation across ALL candidate
    gauges in a SINGLE streaming pass of recipient B's suffix layers.

    When ``cal_h_a, cal_h_b`` (strictly from the disjoint English train split!) are
    provided, holds every candidate gauge's rotation ``R`` strictly frozen and calibrates
    ONLY the target-domain means ``(mu_a^dom, mu_b^dom)`` and 1 uniform scalar ``s^dom``
    as the primary metric, while ALSO persisting raw unadapted ``(S, b)`` diagnostics!
    """
    dev = torch.device(device)
    st_a = (
        precomputed_a
        if precomputed_a is not None
        else extract_midpoint_states_mode(
            model_a, 0, layer_mid_a, layer_mid_a, eval_prompts, tok_a,
            mlp_mode="intact", device=dev, compute_dtype=compute_dtype,
            batch_size=batch_size, max_len=max_len,
        )
    )
    st_b = (
        precomputed_b
        if precomputed_b is not None
        else extract_midpoint_states_mode(
            model_b, 0, layer_mid_b, layer_mid_b, eval_prompts, tok_b,
            mlp_mode="intact", device=dev, compute_dtype=compute_dtype,
            batch_size=batch_size, max_len=max_len,
        )
    )

    h_a_last = st_a["last_mid"].float()
    pop_sets: dict[str, tuple[list[Tensor], list[int]]] = {
        "__intact__": (st_b["mid"], st_b["token_lengths"])
    }

    def _patch_last(h_src_last: Tensor, base_mid: list[Tensor], g_map: Mapping[str, Any]) -> list[Tensor]:
        S_m = g_map["S"].detach().to(dtype=torch.float32, device="cpu")
        b_m = g_map["b"].detach().to(dtype=torch.float32, device="cpu")
        h_hat = F.linear(h_src_last, S_m, b_m)
        out_seq: list[Tensor] = []
        for i, hb in enumerate(base_mid):
            c = hb.clone()
            c[-1] = h_hat[i]
            out_seq.append(c)
        return out_seq

    use_dom_cal = cal_h_a is not None and cal_h_b is not None
    cal_pop_maps: dict[str, Mapping[str, Any]] = {}
    for g_name, g_map in gauges_by_name.items():
        if use_dom_cal and "R" in g_map:
            assert cal_h_a is not None and cal_h_b is not None
            g_cal = calibrate_affine_for_fixed_rotation(
                g_map["R"], cal_h_a, cal_h_b, scale_mode="ols"
            )
            cal_pop_maps[g_name] = g_cal
            pop_sets[f"pop::{g_name}"] = (_patch_last(h_a_last, st_b["mid"], g_cal), st_b["token_lengths"])
            pop_sets[f"pop_raw::{g_name}"] = (_patch_last(h_a_last, st_b["mid"], g_map), st_b["token_lengths"])
        else:
            cal_pop_maps[g_name] = g_map
            pop_sets[f"pop::{g_name}"] = (_patch_last(h_a_last, st_b["mid"], g_map), st_b["token_lengths"])

    # Optional empirical multi-draw Haar null for retention_null_mean & retention_std
    rand_draw_keys: list[str] = []
    if n_rand_null_draws > 0 and rand_null_ref_gauge is not None:
        ref_wrap = {
            "n_layers": 1,
            "d_src": rand_null_ref_gauge["d_src"],
            "d_tgt": rand_null_ref_gauge["d_tgt"],
            "scale_mode": str(rand_null_ref_gauge.get("scale_mode", "ols")),
            "entry_gauge": rand_null_ref_gauge,
            "layers": [{"in_gauge": rand_null_ref_gauge, "delta_gauge": rand_null_ref_gauge}],
        }
        for di in range(int(n_rand_null_draws)):
            rg = build_random_orthogonal_gauges(ref_wrap, seed=int(seed) + 131 * di)["entry_gauge"]
            if use_dom_cal:
                assert cal_h_a is not None and cal_h_b is not None
                rg_use = calibrate_affine_for_fixed_rotation(
                    rg["R"], cal_h_a, cal_h_b, scale_mode="ols"
                )
            else:
                rg_use = rg
            rk = f"pop_rand_draw::{di}"
            rand_draw_keys.append(rk)
            pop_sets[rk] = (_patch_last(h_a_last, st_b["mid"], rg_use), st_b["token_lengths"])

    if wikitext_passages:
        wt_a = (
            precomputed_wt_a
            if precomputed_wt_a is not None
            else extract_midpoint_states_mode(
                model_a, 0, layer_mid_a, layer_mid_a, wikitext_passages, tok_a,
                mlp_mode="intact", device=dev, compute_dtype=compute_dtype,
                batch_size=batch_size, max_len=max_len,
            )
        )
        wt_b = (
            precomputed_wt_b
            if precomputed_wt_b is not None
            else extract_midpoint_states_mode(
                model_b, 0, layer_mid_b, layer_mid_b, wikitext_passages, tok_b,
                mlp_mode="intact", device=dev, compute_dtype=compute_dtype,
                batch_size=batch_size, max_len=max_len,
            )
        )
        pop_sets["__wt_intact__"] = (wt_b["mid"], wt_b["token_lengths"])
        wt_c_a = wt_cal_h_a if (wt_cal_h_a is not None and wt_cal_h_b is not None) else cal_h_a
        wt_c_b = wt_cal_h_b if (wt_cal_h_a is not None and wt_cal_h_b is not None) else cal_h_b
        use_wt_cal = wt_c_a is not None and wt_c_b is not None
        for g_name, g_map in gauges_by_name.items():
            if use_wt_cal and "R" in g_map:
                assert wt_c_a is not None and wt_c_b is not None
                g_wt = calibrate_affine_for_fixed_rotation(
                    g_map["R"], wt_c_a, wt_c_b, scale_mode="ols"
                )
            else:
                g_wt = g_map
            pop_sets[f"wt::{g_name}"] = (
                _patch_last(wt_a["last_mid"].float(), wt_b["mid"], g_wt),
                wt_b["token_lengths"],
            )

    all_logits = _run_model_suffix_multi_to_last_logits(
        model_b, pop_sets, layer_mid_b, device=dev, compute_dtype=compute_dtype, batch_size=batch_size
    )

    logits_intact = all_logits["__intact__"]
    pred_intact = logits_intact.argmax(dim=-1).tolist()
    logp_intact = F.log_softmax(logits_intact.double(), dim=-1)
    p_intact = logp_intact.exp()
    n_eval = len(eval_prompts)
    valid_id_sets = [
        _first_answer_token_ids(tok_b, item.get("answers", [item.get("primary_answer", "")]))
        for item in eval_prompts
    ]
    intact_hits = sum(1 for i in range(n_eval) if int(pred_intact[i]) in valid_id_sets[i])
    self_swap_acc = float(intact_hits / max(n_eval, 1))

    def _score_pop(logits_s: Tensor) -> tuple[float, float, float, float]:
        preds = logits_s.argmax(dim=-1).tolist()
        hits = sum(1 for i in range(n_eval) if int(preds[i]) in valid_id_sets[i])
        agree = sum(1 for i in range(n_eval) if int(preds[i]) == int(pred_intact[i]))
        st_acc = float(hits / max(n_eval, 1))
        ret = float(st_acc / self_swap_acc) if self_swap_acc > 1e-9 else 0.0
        lp_s = F.log_softmax(logits_s.double(), dim=-1)
        kl = float((p_intact * (logp_intact - lp_s)).sum(dim=-1).mean().item())
        return st_acc, ret, float(agree / max(n_eval, 1)), kl

    rand_rets = [_score_pop(all_logits[rk])[1] for rk in rand_draw_keys]
    rand_ret_mean = float(np.mean(np.asarray(rand_rets, dtype=np.float64))) if rand_rets else None
    rand_ret_std = (
        float(np.std(np.asarray(rand_rets, dtype=np.float64), ddof=1))
        if len(rand_rets) > 1
        else None
    )

    wt_intact_logits = all_logits.get("__wt_intact__")
    wt_lp_i = F.log_softmax(wt_intact_logits.double(), dim=-1) if wt_intact_logits is not None else None
    wt_p_i = wt_lp_i.exp() if wt_lp_i is not None else None

    results: dict[str, dict[str, Any]] = {}
    for g_name in gauges_by_name:
        st_acc, ret, agree_rate, popqa_kl = _score_pop(all_logits[f"pop::{g_name}"])
        wt_agree: float | None = None
        wt_kl: float | None = None
        if wt_intact_logits is not None and wt_lp_i is not None and wt_p_i is not None:
            wt_l_s = all_logits[f"wt::{g_name}"]
            wt_agree = float((wt_l_s.argmax(dim=-1) == wt_intact_logits.argmax(dim=-1)).float().mean().item())
            wt_lp_s = F.log_softmax(wt_l_s.double(), dim=-1)
            wt_kl = float((wt_p_i * (wt_lp_i - wt_lp_s)).sum(dim=-1).mean().item())

        row: dict[str, Any] = {
            "n_eval_prompts": int(n_eval),
            "domain_affine_calibrated": bool(use_dom_cal and "R" in gauges_by_name[g_name]),
            "calibrated_scale": float(cal_pop_maps[g_name].get("scale", 1.0)),
            "self_swap_top1_acc": self_swap_acc,
            "stitched_top1_acc": st_acc,
            "self_swap_retention": ret,
            "top1_agreement_with_intact": agree_rate,
            "popqa_kl_vs_intact": popqa_kl,
            "wikitext_top1_agreement": wt_agree,
            "wikitext_kl_vs_intact": wt_kl,
        }
        raw_key = f"pop_raw::{g_name}"
        if raw_key in all_logits:
            r_acc, r_ret, r_ag, r_kl = _score_pop(all_logits[raw_key])
            row["raw_unadapted"] = {
                "stitched_top1_acc": r_acc,
                "self_swap_retention": r_ret,
                "top1_agreement_with_intact": r_ag,
                "popqa_kl_vs_intact": r_kl,
            }
        if g_name == "R_rand" and rand_ret_std is not None and rand_ret_mean is not None:
            row["retention_null_mean"] = rand_ret_mean
            row["retention_std"] = rand_ret_std
            row["retention_null_draws"] = rand_rets
        results[g_name] = row

    return results


@torch.no_grad()
def evaluate_english_factual_stitch(
    model_a: nn.Module | str | Path,
    model_b: nn.Module | str | Path,
    gauge_map: Mapping[str, Any],
    eval_prompts: Sequence[dict[str, Any]],
    tok_a: Any,
    tok_b: Any,
    layer_mid_a: int,
    layer_mid_b: int,
    device: torch.device | str = "cpu",
    *,
    wikitext_passages: Sequence[dict[str, Any]] | None = None,
    compute_dtype: torch.dtype = torch.float32,
    batch_size: int = 16,
    max_len: int = 256,
    precomputed_a: dict[str, Any] | None = None,
    precomputed_b: dict[str, Any] | None = None,
    precomputed_wt_a: dict[str, Any] | None = None,
    precomputed_wt_b: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Exact *Plato's Key* English factual & WikiText-2 hidden-state stitching evaluation."""
    res = evaluate_english_factual_stitch_multi(
        model_a,
        model_b,
        {"single": gauge_map},
        eval_prompts,
        tok_a,
        tok_b,
        layer_mid_a,
        layer_mid_b,
        device=device,
        wikitext_passages=wikitext_passages,
        compute_dtype=compute_dtype,
        batch_size=batch_size,
        max_len=max_len,
        precomputed_a=precomputed_a,
        precomputed_b=precomputed_b,
        precomputed_wt_a=precomputed_wt_a,
        precomputed_wt_b=precomputed_wt_b,
    )
    return res["single"]


@torch.no_grad()
def evaluate_fixed_gauge_physics_stitch(
    model_a: nn.Module,
    model_b: nn.Module,
    candidate_gauges: Mapping[str, Mapping[str, Any]],
    task: Any,
    split_a: int,
    split_b: int,
    *,
    cal_length: int = 16,
    test_length: int = 64,
    n_cal: int = 128,
    n_test: int = 256,
    n_perm: int = 50,
    device: torch.device | str = "cpu",
    batch_size: int = 32,
    perm_seed: int = 17050,
) -> dict[str, Any]:
    """Evaluate a dictionary of fixed candidate gauges (``R_test_tone``, ``R_platos_key_*``,
    ``R_rand``, etc.) on continuous physics stitching (``C1a/C2/P2``) using
    ``sample_true_derangement_perms(n_perm=50)`` and ``compute_bounded_stitch_metrics``.

    Computes empirical ``mse_zero``, ``intact_src``, ``intact_dst``, ``byp1``, ``byp2``,
    and ``n_perm=50`` true-derangement permutation null draws ONCE on shared test batches,
    then scores EVERY candidate gauge identically against those exact controls!
    """
    if n_cal < 2 or n_test < 1 or n_perm < 1:
        raise ValueError(f"Invalid counts: n_cal={n_cal}, n_test={n_test}, n_perm={n_perm}")

    dev = torch.device(device)
    loss_kind = str(getattr(task, "loss_kind", getattr(model_a, "loss_kind", "mse")))
    task_id = task.name if hasattr(task, "name") else type(task).__name__

    _, second_b = _split_backbone_halves(model_b.backbone, split_b)
    n_layers_a = len(model_a.backbone.layers)
    n_layers_b = len(model_b.backbone.layers)
    steps_a = {0, split_a, n_layers_a}
    if _is_deep_soft_reg(model_a):
        steps_a |= {int(i) + 1 for i in model_a.tap_local_indices}
    steps_b = {0, split_b, n_layers_b}
    if _is_deep_soft_reg(model_b):
        steps_b |= {int(i) + 1 for i in model_b.tap_local_indices}

    was_train_a = model_a.training
    was_train_b = model_b.training
    model_a.eval()
    model_b.eval()

    try:
        # 1. Collect calibration hidden states for byp1, byp2, and n_perm=50 true derangements
        cal_a_ent, cal_a_mid, cal_b_mid, cal_b_ro = [], [], [], []
        T_cal: int | None = None
        for bi in range(max(1, math.ceil(n_cal / batch_size))):
            cur_bs = min(batch_size, n_cal - bi * batch_size)
            if cur_bs <= 0:
                break
            seed = derive_seed(f"exp17c_phys_stitch::{task_id}::cal::{cal_length}::{bi}")
            batch = task.sample(batch_size=cur_bs, length=cal_length, seed=seed)
            T_cal = int(batch.inputs.shape[1])
            b_dev = TaskBatch(
                inputs=batch.inputs.to(dev),
                targets=batch.targets.to(dev),
                mask=batch.mask.to(dev),
                length=batch.length,
            )
            cap_a = _run_model_capture_layer_steps(model_a, b_dev, steps_a)
            cap_b = _run_model_capture_layer_steps(model_b, b_dev, steps_b)
            cal_a_ent.append(cap_a[0].cpu())
            cal_a_mid.append(cap_a[split_a].cpu())
            cal_b_mid.append(cap_b[split_b].cpu())
            cal_b_ro.append(_model_readout_from_captured(model_b, cap_b, n_layers_b, T_cal).cpu())

        assert T_cal is not None
        Za_ent = torch.cat(cal_a_ent, dim=0)
        Za_mid = torch.cat(cal_a_mid, dim=0)
        Zb_mid = torch.cat(cal_b_mid, dim=0)
        Zb_ro = torch.cat(cal_b_ro, dim=0)

        P_a = int(Za_ent.shape[1]) - T_cal
        P_b = int(Zb_mid.shape[1]) - T_cal
        same_prefix = (P_a == 0 and P_b == 0)
        prefix_b_mid = Zb_mid[:1, :P_b, :].to(dev) if P_b > 0 else None

        src_mid = Za_mid if same_prefix else Za_mid[:, -T_cal:, :]
        src_ent = Za_ent if same_prefix else Za_ent[:, -T_cal:, :]
        dst_mid = Zb_mid if same_prefix else Zb_mid[:, -T_cal:, :]
        src_mid_data = Za_mid[:, -T_cal:, :]

        # Fit bypass & n_perm=50 true-derangement Procrustes controls
        fit_b1 = fit_exact_procrustes_gauge(src_ent, dst_mid, scale_mode="ols")
        fit_b2 = fit_exact_procrustes_gauge(src_mid_data, Zb_ro, scale_mode="ols")
        b1_S, b1_b = fit_b1["S"].to(dev), fit_b1["b"].to(dev)
        b2_S, b2_b = fit_b2["S"].to(dev), fit_b2["b"].to(dev)
        perm_arr = sample_true_derangement_perms(int(src_mid.shape[0]), int(n_perm), seed=int(perm_seed))
        perm_maps: list[tuple[Tensor, Tensor]] = []
        for pi in range(int(n_perm)):
            pf = fit_exact_procrustes_gauge(
                src_mid.index_select(0, torch.from_numpy(perm_arr[pi])),
                dst_mid,
                scale_mode="ols",
                max_svd_vecs=1,
            )
            perm_maps.append((pf["S"].to(dev), pf["b"].to(dev)))
            del pf

        # Hold each candidate rotation R strictly frozen and refit ONLY the target-domain
        # centering means (mu_src^dom, mu_tgt^dom) and 1 scalar s^dom on (src_mid, dst_mid)
        # for apples-to-apples cross-domain comparison; also log raw unadapted (S, b)!
        cand_maps: dict[str, tuple[Tensor, Tensor]] = {}
        cand_raw_maps: dict[str, tuple[Tensor, Tensor]] = {}
        for g_name, g_dict in candidate_gauges.items():
            if "R" in g_dict:
                cal_g = calibrate_affine_for_fixed_rotation(
                    g_dict["R"], src_mid, dst_mid, scale_mode="ols"
                )
                cand_maps[g_name] = (cal_g["S"].to(dev), cal_g["b"].to(dev))
                if "S" in g_dict and "b" in g_dict:
                    cand_raw_maps[g_name] = (
                        g_dict["S"].detach().to(device=dev, dtype=torch.float32),
                        g_dict["b"].detach().to(device=dev, dtype=torch.float32),
                    )
            else:
                cand_maps[g_name] = (
                    g_dict["S"].detach().to(device=dev, dtype=torch.float32),
                    g_dict["b"].detach().to(device=dev, dtype=torch.float32),
                )

        def _apply_second(h_src: Tensor, S_m: Tensor, b_v: Tensor, T_data: int) -> Tensor:
            if same_prefix:
                h_mapped = F.linear(h_src.float(), S_m, b_v)
            else:
                h_data = F.linear(h_src[:, -T_data:, :].float(), S_m, b_v)
                if prefix_b_mid is not None:
                    h_mapped = torch.cat([prefix_b_mid.expand(h_data.shape[0], -1, -1), h_data], dim=1)
                else:
                    h_mapped = h_data
            h_ro = _run_second_half_and_readout(second_b, model_b, split_b, h_mapped, T_data)
            return _decode_from_backbone_exit(model_b, h_ro)

        # 2. Evaluate on disjoint test episodes at test_length
        acc_intact_a = 0.0
        acc_intact_b = 0.0
        acc_zero = 0.0
        acc_b1 = 0.0
        acc_b2 = 0.0
        acc_perms = [0.0 for _ in range(int(n_perm))]
        acc_cands = {k: 0.0 for k in cand_maps}
        acc_cands_raw = {k: 0.0 for k in cand_raw_maps}
        total_test = 0

        for bi in range(max(1, math.ceil(n_test / batch_size))):
            cur_bs = min(batch_size, n_test - bi * batch_size)
            if cur_bs <= 0:
                break
            seed = derive_seed(f"exp17c_phys_stitch::{task_id}::test::{test_length}::{bi}")
            batch = task.sample(batch_size=cur_bs, length=test_length, seed=seed)
            T_te = int(batch.inputs.shape[1])
            b_dev = TaskBatch(
                inputs=batch.inputs.to(dev),
                targets=batch.targets.to(dev),
                mask=batch.mask.to(dev),
                length=batch.length,
            )

            cap_a = _run_model_capture_layer_steps(model_a, b_dev, steps_a)
            cap_b = _run_model_capture_layer_steps(model_b, b_dev, steps_b)

            preds_a = _decode_from_backbone_exit(
                model_a, _model_readout_from_captured(model_a, cap_a, n_layers_a, T_te)
            )
            preds_b = _decode_from_backbone_exit(
                model_b, _model_readout_from_captured(model_b, cap_b, n_layers_b, T_te)
            )
            preds_zero = torch.zeros_like(preds_b)

            acc_intact_a += _batch_task_error(preds_a, batch, loss_kind, task)[0]
            acc_intact_b += _batch_task_error(preds_b, batch, loss_kind, task)[0]
            acc_zero += _batch_task_error(preds_zero, batch, loss_kind, task)[0]

            p_b1 = _apply_second(cap_a[0], b1_S, b1_b, T_te)
            p_b2 = _decode_from_backbone_exit(
                model_b, F.linear(cap_a[split_a][:, -T_te:, :].float(), b2_S, b2_b)
            )
            acc_b1 += _batch_task_error(p_b1, batch, loss_kind, task)[0]
            acc_b2 += _batch_task_error(p_b2, batch, loss_kind, task)[0]

            for pi, (pS, pb) in enumerate(perm_maps):
                p_pm = _apply_second(cap_a[split_a], pS, pb, T_te)
                acc_perms[pi] += _batch_task_error(p_pm, batch, loss_kind, task)[0]

            for g_name, (gS, gb) in cand_maps.items():
                p_st = _apply_second(cap_a[split_a], gS, gb, T_te)
                acc_cands[g_name] += _batch_task_error(p_st, batch, loss_kind, task)[0]

            for g_name, (rS, rb) in cand_raw_maps.items():
                p_raw = _apply_second(cap_a[split_a], rS, rb, T_te)
                acc_cands_raw[g_name] += _batch_task_error(p_raw, batch, loss_kind, task)[0]

            total_test += cur_bs

        denom = float(max(total_test, 1))
        intact_a = acc_intact_a / denom
        intact_b = acc_intact_b / denom
        mse_zero = max(acc_zero / denom, 1e-9)
        byp1_mse = acc_b1 / denom
        byp2_mse = acc_b2 / denom
        perm_mses = [v / denom for v in acc_perms]

        by_gauge: dict[str, BoundedStitchMetrics] = {}
        for g_name in cand_maps:
            st_mse = acc_cands[g_name] / denom
            by_gauge[g_name] = compute_bounded_stitch_metrics(
                stitched_mse=st_mse,
                byp1_mse=byp1_mse,
                byp2_mse=byp2_mse,
                intact_src_mse=intact_a,
                intact_dst_mse=intact_b,
                mse_zero=mse_zero,
                perm_metrics=perm_mses,
            )

        by_gauge_raw: dict[str, BoundedStitchMetrics] = {}
        for g_name in cand_raw_maps:
            st_mse_raw = acc_cands_raw[g_name] / denom
            by_gauge_raw[g_name] = compute_bounded_stitch_metrics(
                stitched_mse=st_mse_raw,
                byp1_mse=byp1_mse,
                byp2_mse=byp2_mse,
                intact_src_mse=intact_a,
                intact_dst_mse=intact_b,
                mse_zero=mse_zero,
                perm_metrics=perm_mses,
            )

        return {
            "task": task_id,
            "cal_length": int(cal_length),
            "test_length": int(test_length),
            "n_cal": int(Za_mid.shape[0]),
            "n_test": int(total_test),
            "n_perm": int(n_perm),
            "intact_src_mse": float(intact_a),
            "intact_dst_mse": float(intact_b),
            "mse_zero": float(mse_zero),
            "byp1_mse": float(byp1_mse),
            "byp2_mse": float(byp2_mse),
            "by_gauge": by_gauge,
            "by_gauge_raw_unadapted": by_gauge_raw,
        }
    finally:
        if was_train_a:
            model_a.train()
        if was_train_b:
            model_b.train()


def _svd_ridge_select_and_refit_f64(
    X_tr: Tensor,
    Y_tr: Tensor,
    X_val: Tensor,
    Y_val: Tensor,
    X_all: Tensor,
    Y_all: Tensor,
    alphas: Sequence[float],
    device: torch.device,
) -> tuple[Tensor, Tensor, float, float]:
    """Select scale-invariant fp64 SVD Ridge ``alpha`` on validation split and refit on all cal rows.

    Returns ``(W_out [d_x, d_y] fp64 cpu, b_out [d_y] fp64 cpu, best_alpha, best_val_mse)``.
    """
    use_cuda = (device.type == "cuda" and X_tr.numel() >= 65536)
    svd_dev = device if use_cuda else torch.device("cpu")

    Xtr = X_tr.detach().to(device=svd_dev, dtype=torch.float64)
    Ytr = Y_tr.detach().to(device=svd_dev, dtype=torch.float64)
    Xva = X_val.detach().to(device=svd_dev, dtype=torch.float64)
    Yva = Y_val.detach().to(device=svd_dev, dtype=torch.float64)
    _check_finite(Xtr, "X_tr_ridge")
    _check_finite(Ytr, "Y_tr_ridge")
    _check_finite(Xva, "X_val_ridge")
    _check_finite(Yva, "Y_val_ridge")

    mx_tr = Xtr.mean(dim=0)
    my_tr = Ytr.mean(dim=0)
    Xc_tr = Xtr - mx_tr
    Yc_tr = Ytr - my_tr

    U_tr, S_tr, Vh_tr = torch.linalg.svd(Xc_tr, full_matrices=False)
    eig_scale_tr = float((S_tr * S_tr).mean().item())
    if not math.isfinite(eig_scale_tr) or eig_scale_tr <= 1e-18:
        d_x = int(Xtr.shape[1])
        d_y = int(Ytr.shape[1])
        val_mse_const = float(((Yva - my_tr) ** 2).mean().item())
        W0 = torch.zeros((d_x, d_y), dtype=torch.float64)
        b0 = Y_all.detach().to(dtype=torch.float64, device="cpu").mean(dim=0)
        return W0, b0, float(alphas[0]), val_mse_const

    UtY_tr = U_tr.T @ Yc_tr        # [r, d_y]
    XvV_tr = (Xva - mx_tr) @ Vh_tr.T  # [M_val, r]
    Yv_c = Yva - my_tr

    best_alpha = float(alphas[0])
    best_val_mse = float("inf")
    for a in alphas:
        lam = float(a) * eig_scale_tr
        filt = S_tr / (S_tr * S_tr + lam)
        pred_c = (XvV_tr * filt.unsqueeze(0)) @ UtY_tr
        vmse = float(((Yv_c - pred_c) ** 2).mean().item())
        if math.isfinite(vmse) and vmse < best_val_mse:
            best_val_mse = vmse
            best_alpha = float(a)

    del Xtr, Ytr, Xva, Yva, Xc_tr, Yc_tr, U_tr, S_tr, Vh_tr, UtY_tr, XvV_tr, Yv_c

    # Refit on all n_cal calibration rows at best_alpha
    Xal = X_all.detach().to(device=svd_dev, dtype=torch.float64)
    Yal = Y_all.detach().to(device=svd_dev, dtype=torch.float64)
    mx_all = Xal.mean(dim=0)
    my_all = Yal.mean(dim=0)
    Xc_all = Xal - mx_all
    Yc_all = Yal - my_all
    U_a, S_a, Vh_a = torch.linalg.svd(Xc_all, full_matrices=False)
    eig_scale_all = float((S_a * S_a).mean().item())
    if not math.isfinite(eig_scale_all) or eig_scale_all <= 1e-18:
        W_out = torch.zeros((int(Xal.shape[1]), int(Yal.shape[1])), dtype=torch.float64)
        b_out = my_all.cpu().contiguous()
    else:
        lam_all = best_alpha * eig_scale_all
        filt_all = S_a / (S_a * S_a + lam_all)
        W_out = (Vh_a.T @ (filt_all.unsqueeze(1) * (U_a.T @ Yc_all))).cpu().contiguous()
        b_out = (my_all - mx_all @ W_out.to(svd_dev)).cpu().contiguous()
    del Xal, Yal, Xc_all, Yc_all, U_a, S_a, Vh_a
    if use_cuda:
        torch.cuda.empty_cache()
    return W_out, b_out, float(best_alpha), float(best_val_mse)


@torch.no_grad()
def evaluate_input_locked_gauge_physics(
    model_a: nn.Module,
    backbone_b: nn.Module,
    candidate_gauges: Mapping[str, Mapping[str, Any]],
    task: Any,
    *,
    native_model_b: nn.Module | None = None,
    cal_length: int = 16,
    test_length: int = 64,
    n_cal: int = 128,
    n_test: int = 256,
    val_frac: float = 0.25,
    alphas: Sequence[float] = (1e-2, 1e-1, 1.0, 10.0, 100.0),
    n_rand_draws: int = 5,
    pre_readout_rmsnorm: bool = False,
    device: torch.device | str = "cpu",
    batch_size: int = 32,
    seed: int = 17080,
) -> dict[str, Any]:
    """Input-Locked ``R_cand`` Physics Control eliminating ``O(r)`` ``W_in``-seed non-identifiability.

    Takes Model A's trained input encoder ``(W_in^A, b_in^A)``, projects it directly into
    Model B with ZERO SGD on ``W_in^B`` via ``W_in^B := R_cand^T @ W_in^A`` (and
    ``b_in^B := R_cand^T @ b_in^A``) with matched entry RMS norm, runs ``n_cal`` calibration
    trajectories (``L=cal_length``) through Model B's frozen attention slice, fits ONLY a
    closed-form fp64 SVD Ridge readout ``W_out^B`` selecting ``alpha`` on an episode-disjoint
    validation split, and evaluates on ``n_test`` OOD trajectories (``L=test_length``).

    Evaluates every candidate gauge in ``candidate_gauges``, ``n_rand_draws`` independent
    Mezzadri Haar random partial isometries ``R_rand`` (reporting mean/std/min and per-gauge
    z-score), plus the ``native_W_in_B`` ceiling (same Ridge readout on ``native_model_b``).
    """
    if n_cal < 3 or n_test < 1 or n_rand_draws < 2:
        raise ValueError(
            f"Expected n_cal >= 3, n_test >= 1, n_rand_draws >= 2; got "
            f"n_cal={n_cal}, n_test={n_test}, n_rand_draws={n_rand_draws}"
        )
    alpha_tuple = tuple(float(a) for a in alphas)
    if not alpha_tuple or any(a < 0.0 or not math.isfinite(a) for a in alpha_tuple):
        raise ValueError(f"Invalid Ridge alphas: {alphas}")

    dev = torch.device(device)
    loss_kind = str(getattr(task, "loss_kind", getattr(model_a, "loss_kind", "mse")))
    task_id = task.name if hasattr(task, "name") else type(task).__name__
    d_a = int(model_a.backbone.hidden_dim)
    d_b = int(backbone_b.hidden_dim)

    was_train_a = model_a.training
    was_train_bb = backbone_b.training
    was_train_nb = native_model_b.training if native_model_b is not None else False
    model_a.eval()
    backbone_b.eval()
    if native_model_b is not None:
        native_model_b.eval()

    try:
        # 1. Extract Model A's trained input encoder (W_in^A [d_a, d_in], b_in^A [d_a]) in fp64
        W_in_a = model_a.input_enc.weight.detach().to(dtype=torch.float64, device="cpu")
        b_in_a = model_a.input_enc.bias.detach().to(dtype=torch.float64, device="cpu")
        proj_in_a = getattr(model_a, "proj_in", None)
        if proj_in_a is not None:
            P_in = proj_in_a.detach().to(dtype=torch.float64, device="cpu")
            W_in_a = P_in.T @ W_in_a
            b_in_a = P_in.T @ b_in_a
        if int(W_in_a.shape[0]) != d_a:
            raise ValueError(f"Model A input_enc dim {W_in_a.shape[0]} != d_a={d_a}")

        stats_a = getattr(model_a, "stats_matcher", None)
        use_per_token_rms = stats_a is not None
        rms_eps = float(getattr(stats_a, "eps", 1e-6)) if stats_a is not None else 1e-6

        # 2. Pre-sample shared episode-disjoint calibration (L=16) and OOD test (L=64) batches
        cal_batches: list[TaskBatch] = []
        for bi in range(max(1, math.ceil(n_cal / batch_size))):
            cur_bs = min(batch_size, n_cal - bi * batch_size)
            if cur_bs <= 0:
                break
            b_seed = derive_seed(f"exp17c_ilock::{seed}::{task_id}::cal::{cal_length}::{bi}")
            cal_batches.append(task.sample(batch_size=cur_bs, length=cal_length, seed=b_seed))

        test_batches: list[TaskBatch] = []
        acc_zero = 0.0
        total_test = 0
        for bi in range(max(1, math.ceil(n_test / batch_size))):
            cur_bs = min(batch_size, n_test - bi * batch_size)
            if cur_bs <= 0:
                break
            b_seed = derive_seed(f"exp17c_ilock::{seed}::{task_id}::test::{test_length}::{bi}")
            tb = task.sample(batch_size=cur_bs, length=test_length, seed=b_seed)
            test_batches.append(tb)
            acc_zero += _batch_task_error(torch.zeros_like(tb.targets), tb, loss_kind, task)[0]
            total_test += cur_bs
        mse_zero = max(acc_zero / float(max(total_test, 1)), 1e-9)

        cal_targets_all = torch.cat([b.targets.float() for b in cal_batches], dim=0)  # [N_cal, T, d_out]
        cal_mask_all = torch.cat([b.mask.float() for b in cal_batches], dim=0)        # [N_cal, T]
        n_cal_actual = int(cal_targets_all.shape[0])
        n_tr = min(n_cal_actual - 1, max(2, int(round(n_cal_actual * (1.0 - float(val_frac))))))
        n_val = n_cal_actual - n_tr

        tr_mask_bool = cal_mask_all[:n_tr] > 0
        val_mask_bool = cal_mask_all[n_tr:] > 0
        all_mask_bool = cal_mask_all > 0
        Y_tr = cal_targets_all[:n_tr][tr_mask_bool]
        Y_val = cal_targets_all[n_tr:][val_mask_bool]
        Y_all = cal_targets_all[all_mask_bool]

        # 3. Determine exact target entry RMS for Model B
        def _encode_native_model(m: nn.Module, x: Tensor) -> Tensor:
            h = m.input_enc(x.float()).float()
            p_in = getattr(m, "proj_in", None)
            if p_in is not None:
                h = h @ p_in.float()
            sm = getattr(m, "stats_matcher", None)
            if sm is not None:
                h = sm(h)
            return h

        if stats_a is not None and hasattr(stats_a, "gamma"):
            rms_a_ent = float(stats_a.gamma.detach().item())
        else:
            sum_sq_a, count_a = 0.0, 0
            for b in cal_batches:
                ha = _encode_native_model(model_a, b.inputs.to(dev))
                sum_sq_a += float((ha.double() ** 2).sum().item())
                count_a += int(ha.numel())
            rms_a_ent = math.sqrt(max(sum_sq_a / max(count_a, 1), 1e-12))

        target_rms_b: float | None = None
        if native_model_b is not None:
            stats_b = getattr(native_model_b, "stats_matcher", None)
            if stats_b is not None and hasattr(stats_b, "gamma"):
                target_rms_b = float(stats_b.gamma.detach().item())
            else:
                sum_sq_b, count_b = 0.0, 0
                for b in cal_batches:
                    hb = _encode_native_model(native_model_b, b.inputs.to(dev))
                    sum_sq_b += float((hb.double() ** 2).sum().item())
                    count_b += int(hb.numel())
                target_rms_b = math.sqrt(max(sum_sq_b / max(count_b, 1), 1e-12))

        # Helper: given an entry-encoder callable, run frozen backbone_b, fit Ridge W_out^B, eval L=64
        def _eval_entry_fn(
            encode_fn: Callable[[Tensor], Tensor],
            *,
            use_pre_rms: bool,
        ) -> dict[str, Any]:
            cal_exits: list[Tensor] = []
            for b in cal_batches:
                h_ent = encode_fn(b.inputs.to(dev))
                h_ex = backbone_b(h_ent).float()
                if use_pre_rms:
                    h_ex = _rms_norm_paramfree(h_ex, eps=rms_eps)
                cal_exits.append(h_ex.cpu())
            H_cal = torch.cat(cal_exits, dim=0)  # [N_cal, T_cal, d_b]
            X_tr = H_cal[:n_tr][tr_mask_bool]
            X_val = H_cal[n_tr:][val_mask_bool]
            X_all = H_cal[all_mask_bool]

            W_out, b_out, best_alpha, best_val_mse = _svd_ridge_select_and_refit_f64(
                X_tr, Y_tr, X_val, Y_val, X_all, Y_all, alpha_tuple, dev
            )
            W_out_t = W_out.T.to(device=dev, dtype=torch.float32)
            b_out_f = b_out.to(device=dev, dtype=torch.float32)

            acc_err = 0.0
            for tb in test_batches:
                h_ent = encode_fn(tb.inputs.to(dev))
                h_ex = backbone_b(h_ent).float()
                if use_pre_rms:
                    h_ex = _rms_norm_paramfree(h_ex, eps=rms_eps)
                preds = F.linear(h_ex, W_out_t, b_out_f)
                acc_err += _batch_task_error(preds, tb, loss_kind, task)[0]
            mse_l64 = float(acc_err / float(max(total_test, 1)))
            r2_l64 = float(1.0 - mse_l64 / mse_zero)
            return {
                "mse_l64": mse_l64,
                "r2_l64": r2_l64,
                "best_alpha": float(best_alpha),
                "val_mse": float(best_val_mse),
            }

        def _make_projected_encode_fn(R_mat: Tensor, s_iso_hint: float | None = None) -> Callable[[Tensor], Tensor]:
            R64 = R_mat.detach().to(dtype=torch.float64, device="cpu")
            if R64.shape != (d_a, d_b):
                raise ValueError(f"R_cand shape {tuple(R64.shape)} != ({d_a}, {d_b})")
            _check_finite(R64, "R_cand")
            W_in_b = (R64.T @ W_in_a).to(device=dev, dtype=torch.float32).contiguous()  # [d_b, d_in]
            b_in_b = (R64.T @ b_in_a).to(device=dev, dtype=torch.float32).contiguous()  # [d_b]

            if target_rms_b is not None:
                eff_rms = float(target_rms_b)
            else:
                s_ab = float(s_iso_hint) if (s_iso_hint is not None and math.isfinite(s_iso_hint) and s_iso_hint > 0.0) else 1.0
                eff_rms = float(rms_a_ent * s_ab * math.sqrt(float(d_a) / float(d_b)))

            if use_per_token_rms:
                def _enc_tok(x: Tensor) -> Tensor:
                    zb = F.linear(x.float(), W_in_b, b_in_b)
                    return zb * torch.rsqrt(zb.pow(2).mean(dim=-1, keepdim=True) + rms_eps) * eff_rms
                return _enc_tok

            # Global scalar RMS calibration preserving exact per-token relative norms
            sq_z, cnt_z = 0.0, 0
            for b in cal_batches:
                zb = F.linear(b.inputs.to(dev).float(), W_in_b, b_in_b)
                sq_z += float((zb.double() ** 2).sum().item())
                cnt_z += int(zb.numel())
            rms_zb = math.sqrt(max(sq_z / max(cnt_z, 1), 1e-12))
            g_scale = float(eff_rms / max(rms_zb, 1e-12))

            def _enc_glob(x: Tensor) -> Tensor:
                return F.linear(x.float(), W_in_b, b_in_b) * g_scale
            return _enc_glob

        # 4. Evaluate native_W_in_B ceiling (Ridge readout + optional SGD readout diagnostic)
        native_entry: dict[str, Any] | None = None
        native_mse_for_skill: float | None = None
        if native_model_b is not None:
            nb_pre_rms = bool(getattr(native_model_b, "pre_readout_rmsnorm", pre_readout_rmsnorm))
            native_entry = _eval_entry_fn(
                lambda x: _encode_native_model(native_model_b, x),
                use_pre_rms=nb_pre_rms,
            )
            # Also log native SGD readout MSE on the exact same test episodes for reference
            acc_sgd = 0.0
            for tb in test_batches:
                h_ent = _encode_native_model(native_model_b, tb.inputs.to(dev))
                h_ex = backbone_b(h_ent).float()
                if nb_pre_rms:
                    h_ex = _rms_norm_paramfree(h_ex, eps=rms_eps)
                preds_sgd = _decode_from_backbone_exit(native_model_b, h_ex)
                acc_sgd += _batch_task_error(preds_sgd, tb, loss_kind, task)[0]
            native_entry["native_sgd_mse_l64"] = float(acc_sgd / float(max(total_test, 1)))
            native_entry["skill_vs_native"] = 1.0
            native_mse_for_skill = float(native_entry["mse_l64"])

        # 5. Evaluate n_rand_draws independent Mezzadri Haar R_rand controls
        rand_mses: list[float] = []
        rand_r2s: list[float] = []
        rand_alphas: list[float] = []
        for di in range(int(n_rand_draws)):
            Qr = _haar_partial_isometry_f64(d_a, d_b, seed=int(seed) + 1031 * (di + 1))
            r_res = _eval_entry_fn(_make_projected_encode_fn(Qr, s_iso_hint=1.0), use_pre_rms=pre_readout_rmsnorm)
            rand_mses.append(float(r_res["mse_l64"]))
            rand_r2s.append(float(r_res["r2_l64"]))
            rand_alphas.append(float(r_res["best_alpha"]))

        rm_arr = np.asarray(rand_mses, dtype=np.float64)
        rr2_arr = np.asarray(rand_r2s, dtype=np.float64)
        rand_mse_mean = float(np.mean(rm_arr))
        rand_mse_std = float(np.std(rm_arr, ddof=1)) if rm_arr.size > 1 else 0.0
        rand_mse_min = float(np.min(rm_arr))
        rand_r2_mean = float(np.mean(rr2_arr))
        rand_r2_std = float(np.std(rr2_arr, ddof=1)) if rr2_arr.size > 1 else 0.0

        def _skill_vs_nat(mse_val: float) -> float | None:
            if native_mse_for_skill is None:
                return None
            denom = mse_zero - native_mse_for_skill
            if denom < 0.05 * mse_zero:
                return None
            return float((mse_zero - mse_val) / denom)

        def _z_vs_rand(mse_val: float) -> float | None:
            if rand_mse_std < 1e-6:
                return None
            return float((rand_mse_mean - mse_val) / rand_mse_std)

        rand_summary: dict[str, Any] = {
            "n_draws": int(n_rand_draws),
            "mse_l64": rand_mse_mean,
            "mse_l64_mean": rand_mse_mean,
            "mse_l64_std": rand_mse_std,
            "mse_l64_min": rand_mse_min,
            "mse_l64_draws": rand_mses,
            "r2_l64": rand_r2_mean,
            "r2_l64_mean": rand_r2_mean,
            "r2_l64_std": rand_r2_std,
            "r2_l64_draws": rand_r2s,
            "best_alphas": rand_alphas,
            "skill_vs_native": _skill_vs_nat(rand_mse_mean),
            "z_vs_rand": 0.0,
            "delta_vs_rand_mean": 0.0,
            "beats_rand_all": False,
        }

        if native_entry is not None:
            native_entry["z_vs_rand"] = _z_vs_rand(float(native_entry["mse_l64"]))
            native_entry["delta_vs_rand_mean"] = float(rand_mse_mean - float(native_entry["mse_l64"]))
            native_entry["beats_rand_all"] = bool(float(native_entry["mse_l64"]) < rand_mse_min)

        # 6. Evaluate every candidate gauge R_cand with ZERO SGD on W_in^B!
        by_gauge: dict[str, dict[str, Any]] = {}
        for g_name, g_dict in candidate_gauges.items():
            if g_name == "R_rand" or "R" not in g_dict:
                continue
            s_hint = g_dict.get("s_iso_ab", g_dict.get("scale_ab", None))
            enc_fn = _make_projected_encode_fn(g_dict["R"], s_iso_hint=None if s_hint is None else float(s_hint))
            c_res = _eval_entry_fn(enc_fn, use_pre_rms=pre_readout_rmsnorm)
            c_mse = float(c_res["mse_l64"])
            c_res["skill_vs_native"] = _skill_vs_nat(c_mse)
            c_res["z_vs_rand"] = _z_vs_rand(c_mse)
            c_res["delta_vs_rand_mean"] = float(rand_mse_mean - c_mse)
            c_res["beats_rand_all"] = bool(c_mse < rand_mse_min)
            by_gauge[g_name] = c_res

        by_gauge["R_rand"] = rand_summary
        if native_entry is not None:
            by_gauge["native_W_in_B"] = native_entry

        return {
            "task": task_id,
            "d_src": int(d_a),
            "d_tgt": int(d_b),
            "cal_length": int(cal_length),
            "test_length": int(test_length),
            "n_cal": int(n_cal_actual),
            "n_cal_train": int(n_tr),
            "n_cal_val": int(n_val),
            "n_test": int(total_test),
            "alphas": [float(a) for a in alpha_tuple],
            "n_rand_draws": int(n_rand_draws),
            "target_rms_b": None if target_rms_b is None else float(target_rms_b),
            "rms_a_ent": float(rms_a_ent),
            "use_per_token_rms": bool(use_per_token_rms),
            "pre_readout_rmsnorm": bool(pre_readout_rmsnorm),
            "mse_zero": float(mse_zero),
            "native_W_in_B": native_entry,
            "rand_null": rand_summary,
            "by_gauge": by_gauge,
        }
    finally:
        if was_train_a:
            model_a.train()
        if was_train_bb:
            backbone_b.train()
        if native_model_b is not None and was_train_nb:
            native_model_b.train()


def classify_showdown_outcome(
    *,
    functional_physics: Mapping[str, Any],
    functional_english: Mapping[str, Any],
    geometric_overlap: Mapping[str, Any],
    input_locked_physics: Mapping[str, Any] | None = None,
    seed_stability: Mapping[str, Any] | None = None,
    return_diagnostics: bool = False,
) -> tuple[bool, str] | tuple[bool, str, dict[str, Any]]:
    """Apply the pre-registered Phase-V 17C.1 Win-Win Interpretation Matrix AND log
    BOTH pointwise ``rho_k`` AND ``U_seed``-invariant ``mean_cos2`` z-scores plus
    ``input_locked_physics`` and ``seed_stability`` verdicts.

    Default return type remains ``(void_check_passed, outcome)`` for 100% backwards
    compatibility; pass ``return_diagnostics=True`` to also receive the structured
    diagnostics dictionary stored under ``pair_result["outcome_diagnostics"]``.
    """
    eng_pk = functional_english.get("R_platos_key_intact", {})
    eng_rand = functional_english.get("R_rand", {})
    eng_tt = functional_english.get("R_test_tone", {})

    pk_ret = float(eng_pk.get("self_swap_retention", 0.0) or 0.0)
    tt_ret = float(eng_tt.get("self_swap_retention", 0.0) or 0.0)
    null_draws = eng_rand.get("retention_null_draws")
    if isinstance(null_draws, Sequence) and len(null_draws) > 0:
        rand_null_mean = float(np.mean(np.asarray(null_draws, dtype=np.float64)))
        rand_null_max = float(np.max(np.asarray(null_draws, dtype=np.float64)))
    else:
        rand_null_mean = float(
            eng_rand.get("retention_null_mean", eng_rand.get("self_swap_retention", 0.0)) or 0.0
        )
        rand_null_max = rand_null_mean

    raw_std = eng_rand.get("retention_std", None)
    eng_rand_std: float | None = (
        float(raw_std) if (raw_std is not None and float(raw_std) >= 1e-6) else None
    )
    pk_eng_z: float | None = (pk_ret - rand_null_mean) / eng_rand_std if eng_rand_std is not None else None
    tt_eng_z: float | None = (tt_ret - rand_null_mean) / eng_rand_std if eng_rand_std is not None else None

    # When every random draw gets 0% (std < 1e-6), never fabricate a fake std=0.02;
    # require strict dominance over max null draw + large absolute margin.
    pk_beats_rand = (
        bool(pk_eng_z > 5.0)
        if pk_eng_z is not None
        else bool(pk_ret > rand_null_max and (pk_ret - rand_null_mean) >= 0.30)
    )
    tt_lifts_eng = (
        bool(tt_eng_z > 5.0)
        if tt_eng_z is not None
        else bool(tt_ret > rand_null_max and (tt_ret - rand_null_mean) >= 0.15)
    )

    c1a_gauges = functional_physics.get("c1a", {}).get("by_gauge", {})
    tt_c1a = c1a_gauges.get("R_test_tone", {})
    tt_c1a_skill = float(
        tt_c1a.get("skill_vs_dst") if tt_c1a.get("skill_vs_dst") is not None else tt_c1a.get("r2_task", 0.0)
    )
    tt_c1a_z = float(tt_c1a.get("perm_z") or 0.0)

    void_passed = bool(
        pk_ret >= 0.40
        and pk_beats_rand
        and tt_c1a_skill >= 0.70
        and tt_c1a_z > 5.0
    )

    # Gather Plato's Key physics skills
    pk_intact_c1a = c1a_gauges.get("R_platos_key_intact", {})
    pk_slice_c1a = c1a_gauges.get("R_platos_key_attn_only_slice", {})
    pk_full_c1a = c1a_gauges.get("R_platos_key_attn_only_full", {})

    def _skill_and_z(m: Mapping[str, Any]) -> tuple[float, float]:
        sk = float(m.get("skill_vs_dst") if m.get("skill_vs_dst") is not None else m.get("r2_task", 0.0))
        z = float(m.get("perm_z") or 0.0)
        return sk, z

    pk_intact_sk, _ = _skill_and_z(pk_intact_c1a)
    pk_slice_sk, pk_slice_z = _skill_and_z(pk_slice_c1a)
    pk_full_sk, pk_full_z = _skill_and_z(pk_full_c1a)
    best_ao_sk = max(pk_slice_sk, pk_full_sk)
    best_ao_z = max(pk_slice_z, pk_full_z)

    # Extract BOTH pointwise rho_k AND U_seed-invariant mean_cos2 across all 3 PK modes!
    def _extract_k64_geo(ov: Mapping[str, Any]) -> dict[str, Any]:
        by_k = ov.get("by_k", {}) if isinstance(ov, Mapping) else {}
        if not isinstance(by_k, Mapping) or not by_k:
            return {
                "k_used": None,
                "abs_rho_k": 0.0,
                "rho_k_haar_z": 0.0,
                "mean_cos2": 0.0,
                "mean_cos2_haar_z": 0.0,
                "max_mean_cos2_haar_z": 0.0,
                "max_mean_cos2_k": None,
            }
        k_cands = [int(k) for k in by_k.keys() if str(k).isdigit() and int(k) <= 64]
        k_key = "64" if "64" in by_k else (str(max(k_cands)) if k_cands else str(next(iter(by_k.keys()))))
        row = by_k.get(k_key, {})
        max_c2_z = float("-inf")
        max_c2_k: int | None = None
        for kk, kv in by_k.items():
            if isinstance(kv, Mapping) and "mean_cos2_haar_z" in kv:
                zv = float(kv["mean_cos2_haar_z"])
                if zv > max_c2_z:
                    max_c2_z = zv
                    max_c2_k = int(kk) if str(kk).isdigit() else None
        if max_c2_z == float("-inf"):
            max_c2_z = 0.0
        return {
            "k_used": int(k_key) if str(k_key).isdigit() else None,
            "abs_rho_k": float(row.get("abs_rho_k", abs(float(row.get("rho_k", 0.0))))),
            "rho_k_haar_z": float(row.get("rho_k_haar_z", 0.0)),
            "mean_cos2": float(row.get("mean_cos2", 0.0)),
            "mean_cos2_haar_z": float(row.get("mean_cos2_haar_z", 0.0)),
            "max_mean_cos2_haar_z": float(max_c2_z),
            "max_mean_cos2_k": max_c2_k,
        }

    per_mode_geo: dict[str, dict[str, Any]] = {}
    for mk in (
        "R_platos_key_intact",
        "R_platos_key_attn_only_slice",
        "R_platos_key_attn_only_full",
    ):
        per_mode_geo[mk] = _extract_k64_geo(geometric_overlap.get(f"R_test_tone_vs_{mk}", {}))

    intact_geo = per_mode_geo["R_platos_key_intact"]
    best_rho_64 = 0.0
    best_rho_64_z = 0.0
    best_ao_cos2_64 = 0.0
    best_ao_cos2_64_z = float("-inf")
    best_ao_cos2_max_z = float("-inf")
    best_ao_cos2_mode = "R_platos_key_attn_only_slice"

    for mk in ("R_platos_key_attn_only_slice", "R_platos_key_attn_only_full"):
        ginfo = per_mode_geo[mk]
        if ginfo["abs_rho_k"] > best_rho_64:
            best_rho_64 = float(ginfo["abs_rho_k"])
            best_rho_64_z = float(abs(ginfo["rho_k_haar_z"]))
        if ginfo["mean_cos2_haar_z"] > best_ao_cos2_64_z:
            best_ao_cos2_64_z = float(ginfo["mean_cos2_haar_z"])
            best_ao_cos2_64 = float(ginfo["mean_cos2"])
            best_ao_cos2_mode = mk
        if ginfo["max_mean_cos2_haar_z"] > best_ao_cos2_max_z:
            best_ao_cos2_max_z = float(ginfo["max_mean_cos2_haar_z"])

    if best_ao_cos2_64_z == float("-inf"):
        best_ao_cos2_64_z = 0.0
    if best_ao_cos2_max_z == float("-inf"):
        best_ao_cos2_max_z = 0.0
    delta_cos2_z_rom_unmask = float(best_ao_cos2_64_z - float(intact_geo["mean_cos2_haar_z"]))

    # Extract Input-Locked Physics Control verdict (eliminates U_seed!)
    il_verdict = "NOT_EVALUATED"
    il_summary: dict[str, Any] = {}
    il_pk_ao_unified = False
    il_rom_unmasking = False
    if isinstance(input_locked_physics, Mapping) and input_locked_physics:
        best_intact_sk = float("-inf")
        best_intact_z = float("-inf")
        best_ao_il_sk = float("-inf")
        best_ao_il_z = float("-inf")
        best_ao_il_key: str | None = None
        best_ao_il_task: str | None = None
        best_ao_il_beats = False
        best_ao_il_strong_margin = False
        best_tt_il_sk = float("-inf")
        best_tt_il_z = float("-inf")
        per_task_il: dict[str, Any] = {}

        for tk, tblock in input_locked_physics.items():
            if not isinstance(tblock, Mapping):
                continue
            bg = tblock.get("by_gauge", {})
            if not isinstance(bg, Mapping):
                continue
            mz = float(tblock.get("mse_zero", 1.0) or 1.0)
            t_rec: dict[str, Any] = {
                "mse_zero": mz,
                "native_mse_l64": (tblock.get("native_W_in_B") or {}).get("mse_l64"),
                "rand_mse_l64_mean": (tblock.get("rand_null") or {}).get("mse_l64_mean"),
                "rand_mse_l64_std": (tblock.get("rand_null") or {}).get("mse_l64_std"),
                "gauges": {},
            }
            for gk, gv in bg.items():
                if not isinstance(gv, Mapping) or gk in ("R_rand", "native_W_in_B"):
                    continue
                sk = float(gv["skill_vs_native"]) if gv.get("skill_vs_native") is not None else float(gv.get("r2_l64", 0.0))
                zv = float(gv["z_vs_rand"]) if gv.get("z_vs_rand") is not None else None
                beats = bool(gv.get("beats_rand_all", False))
                delta_r = float(gv.get("delta_vs_rand_mean", 0.0))
                t_rec["gauges"][gk] = {
                    "mse_l64": float(gv.get("mse_l64", mz)),
                    "r2_l64": float(gv.get("r2_l64", 0.0)),
                    "skill_vs_native": gv.get("skill_vs_native"),
                    "z_vs_rand": zv,
                    "beats_rand_all": beats,
                }
                z_eff = zv if zv is not None else (5.0 if (beats and delta_r >= 0.15 * mz) else 0.0)
                if gk in ("R_platos_key_intact", "R_platos_key_intact_entry"):
                    if sk > best_intact_sk:
                        best_intact_sk = sk
                    if z_eff > best_intact_z:
                        best_intact_z = z_eff
                elif gk.startswith("R_platos_key_attn_only"):
                    if sk > best_ao_il_sk:
                        best_ao_il_sk = sk
                        best_ao_il_key = gk
                        best_ao_il_task = str(tk)
                    if z_eff > best_ao_il_z:
                        best_ao_il_z = z_eff
                    if beats:
                        best_ao_il_beats = True
                    if beats and delta_r >= 0.15 * mz:
                        best_ao_il_strong_margin = True
                elif gk in ("R_test_tone", "R_test_tone_entry"):
                    if sk > best_tt_il_sk:
                        best_tt_il_sk = sk
                    if z_eff > best_tt_il_z:
                        best_tt_il_z = z_eff
            per_task_il[str(tk)] = t_rec

        if best_intact_sk == float("-inf"):
            best_intact_sk = 0.0
        if best_intact_z == float("-inf"):
            best_intact_z = 0.0
        if best_ao_il_sk == float("-inf"):
            best_ao_il_sk = 0.0
        if best_ao_il_z == float("-inf"):
            best_ao_il_z = 0.0
        if best_tt_il_sk == float("-inf"):
            best_tt_il_sk = 0.0
        if best_tt_il_z == float("-inf"):
            best_tt_il_z = 0.0

        best_pk_any_sk = max(best_intact_sk, best_ao_il_sk)
        best_pk_any_z = max(best_intact_z, best_ao_il_z)
        il_pk_ao_unified = bool((best_ao_il_z > 3.0 or best_ao_il_strong_margin) and best_ao_il_sk >= 0.30)
        il_rom_unmasking = bool(
            (best_ao_il_sk - best_intact_sk) >= 0.15 and (best_ao_il_z > 3.0 or best_ao_il_strong_margin)
        )
        if (best_pk_any_z > 3.0 or best_ao_il_strong_margin) and best_pk_any_sk >= 0.30:
            il_verdict = "UNIFIED_INPUT_LOCKED"
        elif best_pk_any_z > 2.0 and best_ao_il_beats:
            il_verdict = "PARTIAL_SUBSPACE_LIFT"
        else:
            il_verdict = "ORTHOGONAL_INPUT_LOCKED"

        il_summary = {
            "verdict": il_verdict,
            "best_pk_intact_skill": float(best_intact_sk),
            "best_pk_intact_z_vs_rand": float(best_intact_z),
            "best_pk_attn_only_skill": float(best_ao_il_sk),
            "best_pk_attn_only_z_vs_rand": float(best_ao_il_z),
            "best_pk_attn_only_gauge": best_ao_il_key,
            "best_pk_attn_only_task": best_ao_il_task,
            "best_tt_skill": float(best_tt_il_sk),
            "best_tt_z_vs_rand": float(best_tt_il_z),
            "rom_unmasking": bool(il_rom_unmasking),
            "per_task": per_task_il,
        }

    # Summarize 2-seed stability control if provided
    ss_summary: dict[str, Any] = {}
    if isinstance(seed_stability, Mapping) and seed_stability:
        ss_geo = _extract_k64_geo(seed_stability.get("geometric_overlap", {}))
        cs_phys = seed_stability.get("cross_seed_physics", {})
        cs_skills: dict[str, Any] = {}
        if isinstance(cs_phys, Mapping):
            for tk, tb in cs_phys.items():
                if not isinstance(tb, Mapping):
                    continue
                bg = tb.get("by_gauge", {})
                if isinstance(bg, Mapping):
                    cs_skills[str(tk)] = {
                        "cross_seed_s1_on_s2_skill": (bg.get("R_test_tone_s1") or {}).get("skill_vs_dst"),
                        "same_seed_s2_on_s2_skill": (bg.get("R_test_tone_s2") or {}).get("skill_vs_dst"),
                        "cross_seed_s1_on_s2_mse": (bg.get("R_test_tone_s1") or {}).get("stitched_mse"),
                        "same_seed_s2_on_s2_mse": (bg.get("R_test_tone_s2") or {}).get("stitched_mse"),
                    }
        ss_summary = {
            "s1_vs_s2_abs_rho_k": ss_geo["abs_rho_k"],
            "s1_vs_s2_rho_k_haar_z": ss_geo["rho_k_haar_z"],
            "s1_vs_s2_mean_cos2": ss_geo["mean_cos2"],
            "s1_vs_s2_mean_cos2_haar_z": ss_geo["mean_cos2_haar_z"],
            "s1_vs_s2_max_mean_cos2_haar_z": ss_geo["max_mean_cos2_haar_z"],
            "cross_seed_physics": cs_skills,
        }

    # Compute U_seed-invariant subspace verdict
    if not void_passed:
        outcome = "VOID"
        subspace_verdict = "VOID"
    else:
        pointwise_unified = bool(
            best_ao_sk >= 0.30
            and best_ao_z > 5.0
            and best_rho_64 > 0.25
            and best_rho_64_z > 10.0
            and tt_lifts_eng
        )
        subspace_unified = bool(
            best_ao_cos2_64_z > 5.0
            and il_verdict == "UNIFIED_INPUT_LOCKED"
            and tt_lifts_eng
        )
        pointwise_rom_mask = bool(pk_intact_sk < 0.15 and best_ao_sk >= 0.35)
        subspace_rom_mask = bool(
            pk_intact_sk < 0.15
            and best_ao_cos2_64_z > 5.0
            and delta_cos2_z_rom_unmask >= 3.0
            and (il_rom_unmasking or il_pk_ao_unified)
        )

        if pointwise_unified or subspace_unified:
            outcome = "A_UNIFIED_GAUGE"
        elif pointwise_rom_mask or subspace_rom_mask:
            outcome = "C_ROM_MASKING_ASYMMETRY"
        else:
            outcome = "B_ORTHOGONAL_DUAL_MANIFOLD"

        if best_ao_cos2_64_z > 5.0 and il_verdict == "UNIFIED_INPUT_LOCKED":
            subspace_verdict = (
                "ROM_MASKED_SUBSPACE_CONFIRMED"
                if delta_cos2_z_rom_unmask >= 3.0
                else "UNIFIED_SUBSPACE_CONFIRMED"
            )
        elif best_ao_cos2_64_z > 5.0 or best_ao_cos2_max_z > 5.0:
            subspace_verdict = "GEOMETRIC_SUBSPACE_ONLY"
        else:
            subspace_verdict = "ORTHOGONAL_SUBSPACES"

    diagnostics: dict[str, Any] = {
        "void_check_passed": bool(void_passed),
        "showdown_outcome": outcome,
        "subspace_verdict": subspace_verdict,
        "input_locked_verdict": il_verdict,
        "pk_eng_retention": float(pk_ret),
        "tt_eng_retention": float(tt_ret),
        "pk_eng_z": pk_eng_z,
        "tt_eng_z": tt_eng_z,
        "pk_beats_rand_eng": bool(pk_beats_rand),
        "tt_lifts_eng": bool(tt_lifts_eng),
        "tt_c1a_skill": float(tt_c1a_skill),
        "tt_c1a_z": float(tt_c1a_z),
        "pk_intact_c1a_skill": float(pk_intact_sk),
        "best_ao_c1a_skill": float(best_ao_sk),
        "best_ao_c1a_z": float(best_ao_z),
        "best_ao_rho_64": float(best_rho_64),
        "best_ao_rho_64_z": float(best_rho_64_z),
        "intact_mean_cos2_64": float(intact_geo["mean_cos2"]),
        "intact_mean_cos2_64_z": float(intact_geo["mean_cos2_haar_z"]),
        "best_ao_mean_cos2_64": float(best_ao_cos2_64),
        "best_ao_mean_cos2_64_z": float(best_ao_cos2_64_z),
        "best_ao_mean_cos2_max_z": float(best_ao_cos2_max_z),
        "best_ao_mean_cos2_mode": best_ao_cos2_mode,
        "delta_mean_cos2_z_rom_unmask": float(delta_cos2_z_rom_unmask),
        "per_mode_overlap": per_mode_geo,
        "input_locked_summary": il_summary,
        "seed_stability_summary": ss_summary,
    }
    if return_diagnostics:
        return bool(void_passed), outcome, diagnostics
    return bool(void_passed), outcome


# ---------------------------------------------------------------------------
# Section 3: Multi-Task Test-Tone Model & Layer-Wise Gauge Fitting
# ---------------------------------------------------------------------------

class MultiTaskLinearTransferModel(nn.Module):
    """Shared frozen-backbone multi-task linear transfer adapter for zero-text test tones.

    Maps heterogeneous continuous tasks (e.g. ``C1a (12->1)``, ``C2 (7->6)``,
    ``C_iso(d=16) (20->1)``) through ONE shared ``input_enc`` + ``stats_matcher``
    into the frozen backbone so all test tones share a single coherent residual gauge!
    """

    def __init__(
        self,
        backbone: nn.Module,
        task_specs: Mapping[str, tuple[int, int, str]],
        *,
        use_rms_matcher: bool = True,
        pre_readout_rmsnorm: bool = True,
        init_rms: float = 1.0,
        init_seed: int = 42,
        rms_eps: float = 1e-6,
    ):
        super().__init__()
        if not task_specs:
            raise ValueError("task_specs must be non-empty")
        self.backbone = backbone
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self.backbone.eval()

        self.hidden_dim = int(backbone.hidden_dim)
        self.task_names: tuple[str, ...] = tuple(task_specs.keys())
        self.task_specs: dict[str, tuple[int, int, str]] = {
            str(k): (int(v[0]), int(v[1]), str(v[2])) for k, v in task_specs.items()
        }
        self.max_in_dim = max(v[0] for v in self.task_specs.values())
        self.shared_in_dim = self.max_in_dim + len(self.task_names)
        self.pre_readout_rmsnorm = bool(pre_readout_rmsnorm)
        self.rms_eps = float(rms_eps)

        torch.manual_seed(int(init_seed))
        self.input_enc = nn.Linear(self.shared_in_dim, self.hidden_dim)
        self.stats_matcher: nn.Module | None = (
            ScalarRMSMatcher(init_rms=init_rms, eps=self.rms_eps) if use_rms_matcher else None
        )
        self.decoders = nn.ModuleDict(
            {
                tk: nn.Linear(self.hidden_dim, out_dim)
                for tk, (_, out_dim, _) in self.task_specs.items()
            }
        )

    def train(self, mode: bool = True) -> "MultiTaskLinearTransferModel":
        super().train(mode)
        self.backbone.eval()
        return self

    def encode_task_inputs(self, task_name: str, x: Tensor) -> Tensor:
        B, T, D = x.shape
        t_idx = self.task_names.index(task_name)
        buf = torch.zeros((B, T, self.shared_in_dim), device=x.device, dtype=torch.float32)
        buf[:, :, :D] = x.float()
        buf[:, :, self.max_in_dim + t_idx] = 1.0
        h = self.input_enc(buf).float()
        if self.stats_matcher is not None:
            h = self.stats_matcher(h)
        return h

    def forward_task(
        self,
        task_name: str,
        batch: TaskBatch,
        position_ids: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, Any]]:
        _, _, loss_kind = self.task_specs[task_name]
        h = self.encode_task_inputs(task_name, batch.inputs)
        h = self.backbone(h, position_ids=position_ids).float()
        if self.pre_readout_rmsnorm:
            h = _rms_norm_paramfree(h, eps=self.rms_eps)
        preds = self.decoders[task_name](h).float()
        return _compute_loss_and_metric(preds, batch, loss_kind)

    def as_single_task_linear_model(self, task_name: str) -> LinearTransferModel:
        """Export an exact single-task ``LinearTransferModel`` view for ``task_name``."""
        in_dim, out_dim, loss_kind = self.task_specs[task_name]
        t_idx = self.task_names.index(task_name)
        m = LinearTransferModel(
            backbone=self.backbone,
            input_dim=in_dim,
            output_dim=out_dim,
            stats_matcher=copy.deepcopy(self.stats_matcher) if self.stats_matcher is not None else None,
            loss_kind=loss_kind,
            pre_readout_rmsnorm=self.pre_readout_rmsnorm,
        )
        with torch.no_grad():
            m.input_enc.weight.copy_(self.input_enc.weight[:, :in_dim])
            m.input_enc.bias.copy_(self.input_enc.bias + self.input_enc.weight[:, self.max_in_dim + t_idx])
            m.decoder.weight.copy_(self.decoders[task_name].weight)
            m.decoder.bias.copy_(self.decoders[task_name].bias)
        m.eval()
        return m


@torch.no_grad()
def _estimate_backbone_init_rms(backbone: nn.Module, *, device: torch.device) -> float:
    """Zero-text probe estimating natural attention write scale of ``backbone.layers[0]``."""
    try:
        d = int(backbone.hidden_dim)
        gen = torch.Generator(device="cpu").manual_seed(17007)
        z = torch.randn((4, 8, d), generator=gen, dtype=torch.float32).to(device)
        sub0 = _single_layer_slice(backbone, 0)
        out0 = sub0(z).float()
        delta_rms = float((out0 - z).pow(2).mean().sqrt().item())
        if math.isfinite(delta_rms) and delta_rms > 1e-5:
            return float(min(max(2.0 * delta_rms, 0.05), 2.0))
    except Exception:
        pass
    return 1.0


def train_multitask_test_tone_model(
    backbone: nn.Module,
    tasks: Mapping[str, Any],
    *,
    steps: int = 800,
    batch_size: int = 32,
    length: int = 16,
    lr: float = 1e-3,
    pre_readout_rmsnorm: bool = False,
    init_rms: float | None = 1.0,
    device: torch.device | str = "cpu",
    seed: int = 17042,
) -> tuple[MultiTaskLinearTransferModel, dict[str, float]]:
    """Train a shared multi-task ``MultiTaskLinearTransferModel`` on zero-text continuous test tones."""
    dev = torch.device(device)
    eff_init_rms = (
        _estimate_backbone_init_rms(backbone, device=dev)
        if init_rms is None
        else float(init_rms)
    )
    specs = {
        tk: (int(t.input_dim), int(t.output_dim), str(getattr(t, "loss_kind", "mse")))
        for tk, t in tasks.items()
    }
    model = MultiTaskLinearTransferModel(
        backbone=backbone,
        task_specs=specs,
        use_rms_matcher=True,
        pre_readout_rmsnorm=pre_readout_rmsnorm,
        init_rms=eff_init_rms,
        init_seed=seed,
    ).to(dev)

    # Separate weight, bias, and ScalarRMSMatcher log_gamma param groups (5x lr, 0 wd on log_gamma!)
    mat_params: list[nn.Parameter] = []
    bias_params: list[nn.Parameter] = []
    rms_params: list[nn.Parameter] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("stats_matcher."):
            rms_params.append(p)
        elif p.ndim >= 2:
            mat_params.append(p)
        else:
            bias_params.append(p)

    param_groups: list[dict[str, Any]] = []
    if mat_params:
        param_groups.append({"params": mat_params, "lr": float(lr), "weight_decay": 1e-4, "_lr_mult": 1.0})
    if bias_params:
        param_groups.append({"params": bias_params, "lr": float(lr), "weight_decay": 0.0, "_lr_mult": 1.0})
    if rms_params:
        param_groups.append({"params": rms_params, "lr": float(lr) * 5.0, "weight_decay": 0.0, "_lr_mult": 5.0})

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(param_groups)
    task_names = list(tasks.keys())
    last_losses: dict[str, float] = {tk: float("nan") for tk in task_names}
    total_steps = max(int(steps), 1)
    warmup_steps = min(max(1, total_steps // 10), max(1, total_steps - 1))

    model.train()
    for step in range(total_steps):
        if step < warmup_steps and total_steps > 1:
            lr_scale = float(step + 1) / float(warmup_steps)
        else:
            progress = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
            lr_scale = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))
        for pg in opt.param_groups:
            pg["lr"] = float(lr) * float(pg["_lr_mult"]) * lr_scale

        opt.zero_grad(set_to_none=True)
        total_loss = torch.zeros((), device=dev, dtype=torch.float32)
        for tk in task_names:
            b_seed = derive_seed(f"exp17c_mt_tt::{seed}::{tk}::{step}")
            batch = tasks[tk].sample(batch_size=batch_size, length=length, seed=b_seed)
            b_dev = TaskBatch(
                inputs=batch.inputs.to(dev),
                targets=batch.targets.to(dev),
                mask=batch.mask.to(dev),
                length=batch.length,
            )
            loss_t, _ = model.forward_task(tk, b_dev)
            total_loss = total_loss + loss_t / float(len(task_names))
            last_losses[tk] = float(loss_t.detach().item())
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()

    model.eval()
    return model, last_losses


@torch.no_grad()
def _capture_entry_and_layer_exits(
    model: nn.Module,
    inputs: Tensor,
    *,
    task_name: str | None = None,
) -> list[Tensor]:
    """Capture ``[h_0, h_1, ..., h_L]`` across all layers of a frozen-backbone model.

    ``h_0`` is the entry state entering ``layers[0]``; ``h_{l+1}`` is the pre-cartridge
    attention exit state of ``layers[l]`` (for ``LieTrotterContactSwitchModel``, we run
    attention layers WITHOUT switches during pure test-tone / Attn-Only calibration unless
    ``use_switches`` is explicitly requested).
    """
    if isinstance(model, MultiTaskLinearTransferModel):
        assert task_name is not None
        h = model.encode_task_inputs(task_name, inputs)
    else:
        h = model.input_enc(inputs.float()).float()
        proj_in = getattr(model, "proj_in", None)
        if proj_in is not None:
            h = h @ proj_in.float()
        stats_matcher = getattr(model, "stats_matcher", None)
        if stats_matcher is not None:
            h = stats_matcher(h)

    backbone = model.backbone
    n_layers = len(backbone.layers)
    states: list[Tensor] = [h.detach().float().cpu()]
    for li in range(n_layers):
        sub = _single_layer_slice(backbone, li)
        h = sub(h).float()
        states.append(h.detach().float().cpu())
    return states


def fit_layer_gauges_from_captured_states(
    states_a_by_step: Sequence[Tensor],
    states_b_by_step: Sequence[Tensor],
    *,
    delta_states_a: Sequence[Tensor] | None = None,
    delta_states_b: Sequence[Tensor] | None = None,
    scale_mode: str = "iso",
    max_svd_vecs: int = 256,
) -> dict[str, Any]:
    """Build a complete layer-wise gauge package from captured per-layer hidden states.

    ``states_a_by_step`` and ``states_b_by_step`` have length ``L + 1``:
      - index ``0``: entry to layer ``0`` -> ``entry_gauge``
      - index ``l + 1`` (for ``l = 0..L-1``): pre-cartridge input site exiting layer ``l``
        -> ``layers[l]["in_gauge"]``
      - index ``L``: exit of layer ``L-1`` entering readout -> ``exit_gauge``
      - ``layers[l]["delta_gauge"]``: fitted on ``(delta_states_a[l], delta_states_b[l])``
        when explicitly supplied (supporting completely separate ``R_in != R_delta``!),
        else defaults to the full-rank residual-stream output gauge at layer ``l`` while
        also recording ``layers[l]["write_delta_gauge"]`` on centered ``h_{l+1} - h_l``
        (Lesson 45!).
    """
    if len(states_a_by_step) != len(states_b_by_step) or len(states_a_by_step) < 2:
        raise ValueError(
            f"Expected matching state lists of length L+1 >= 2, got "
            f"{len(states_a_by_step)} and {len(states_b_by_step)}"
        )
    n_layers = len(states_a_by_step) - 1
    entry_gauge = fit_exact_procrustes_gauge(
        states_a_by_step[0], states_b_by_step[0], scale_mode=scale_mode, max_svd_vecs=max_svd_vecs
    )

    layer_entries: list[dict[str, Any]] = []
    for li in range(n_layers):
        ha_in = states_a_by_step[li + 1]
        hb_in = states_b_by_step[li + 1]
        in_gauge = fit_exact_procrustes_gauge(
            ha_in, hb_in, scale_mode=scale_mode, max_svd_vecs=max_svd_vecs
        )

        # Separate residual-write delta diagnostic (Lesson 45)
        da_write = states_a_by_step[li + 1] - states_a_by_step[li]
        db_write = states_b_by_step[li + 1] - states_b_by_step[li]
        write_delta_gauge: dict[str, Any] | None = None
        try:
            write_delta_gauge = fit_exact_procrustes_gauge(
                da_write, db_write, scale_mode=scale_mode, max_svd_vecs=max_svd_vecs
            )
        except ValueError:
            write_delta_gauge = None

        if delta_states_a is not None and delta_states_b is not None:
            delta_gauge = fit_exact_procrustes_gauge(
                delta_states_a[li], delta_states_b[li], scale_mode=scale_mode, max_svd_vecs=max_svd_vecs
            )
        else:
            delta_gauge = in_gauge

        layer_entries.append(
            {
                "layer_idx": int(li),
                "in_gauge": in_gauge,
                "delta_gauge": delta_gauge,
                "write_delta_gauge": write_delta_gauge,
            }
        )

    # exit_gauge maps the final residual state states[L] into readout (NEVER delta_gauge!)
    exit_gauge = layer_entries[-1]["in_gauge"]
    return {
        "n_layers": int(n_layers),
        "d_src": int(entry_gauge["d_src"]),
        "d_tgt": int(entry_gauge["d_tgt"]),
        "scale_mode": scale_mode,
        "entry_gauge": entry_gauge,
        "layers": layer_entries,
        "exit_gauge": exit_gauge,
    }


@torch.no_grad()
def fit_test_tone_layer_gauges(
    model_a: nn.Module | Mapping[str, nn.Module],
    model_b: nn.Module | Mapping[str, nn.Module],
    test_tone_tasks: Sequence[Any] | Mapping[str, Any],
    *,
    n_cal: int = 64,
    cal_length: int = 16,
    device: torch.device | str = "cpu",
    batch_size: int = 32,
    scale_mode: str = "iso",
    seed: int = 17042,
    max_svd_vecs: int = 256,
) -> dict[str, Any]:
    """Fit exact layer-wise fp64 Procrustes gauges ``(0 .. L)`` on paired continuous test tones.

    Supports:
      - ``MultiTaskLinearTransferModel`` on a dict ``{name: task}`` (Protocol 1: ``C1a + C2 + C_iso``),
      - ``LinearTransferModel`` / ``LieTrotterContactSwitchModel`` on a single task or list of tasks
        (Protocol 2: 64 unlabeled trajectories, or Gate-2 exact-twin verification!),
      - Dicts of per-task models ``{name: model}``.
    """
    dev = torch.device(device)
    if isinstance(test_tone_tasks, Mapping):
        task_items = list(test_tone_tasks.items())
    else:
        task_items = [(getattr(t, "name", f"task_{i}"), t) for i, t in enumerate(test_tone_tasks)]
    if not task_items:
        raise ValueError("test_tone_tasks must be non-empty")

    # Resolve layer count
    sample_ma = next(iter(model_a.values())) if isinstance(model_a, Mapping) else model_a
    sample_mb = next(iter(model_b.values())) if isinstance(model_b, Mapping) else model_b
    n_layers_a = len(sample_ma.backbone.layers)
    n_layers_b = len(sample_mb.backbone.layers)
    if n_layers_a != n_layers_b:
        raise ValueError(f"Backbone depth mismatch: {n_layers_a} vs {n_layers_b}")

    accum_a: list[list[Tensor]] = [[] for _ in range(n_layers_a + 1)]
    accum_b: list[list[Tensor]] = [[] for _ in range(n_layers_b + 1)]

    for tk, task in task_items:
        ma = model_a[tk] if isinstance(model_a, Mapping) else model_a
        mb = model_b[tk] if isinstance(model_b, Mapping) else model_b
        was_ta, was_tb = ma.training, mb.training
        ma.eval()
        mb.eval()
        try:
            for bi in range(max(1, math.ceil(n_cal / batch_size))):
                cur_bs = min(batch_size, n_cal - bi * batch_size)
                if cur_bs <= 0:
                    break
                b_seed = derive_seed(f"exp17c_tt_gauge::{seed}::{tk}::{cal_length}::{bi}")
                batch = task.sample(batch_size=cur_bs, length=cal_length, seed=b_seed)
                x_dev = batch.inputs.to(dev)
                st_a = _capture_entry_and_layer_exits(
                    ma, x_dev, task_name=tk if isinstance(ma, MultiTaskLinearTransferModel) else None
                )
                st_b = _capture_entry_and_layer_exits(
                    mb, x_dev, task_name=tk if isinstance(mb, MultiTaskLinearTransferModel) else None
                )
                for si in range(n_layers_a + 1):
                    accum_a[si].append(st_a[si].reshape(-1, st_a[si].shape[-1]))
                    accum_b[si].append(st_b[si].reshape(-1, st_b[si].shape[-1]))
        finally:
            if was_ta:
                ma.train()
            if was_tb:
                mb.train()

    cat_a = [torch.cat(chunks, dim=0) for chunks in accum_a]
    cat_b = [torch.cat(chunks, dim=0) for chunks in accum_b]
    return fit_layer_gauges_from_captured_states(
        cat_a, cat_b, scale_mode=scale_mode, max_svd_vecs=max_svd_vecs
    )


# ---------------------------------------------------------------------------
# Section 4: 17C.2 Exact Reconciled Rectangular Cartridge Teleportation
# ---------------------------------------------------------------------------

def _can_use_pythagorean_norm(R_in: Tensor) -> bool:
    """Return True iff ``d_a >= d_b`` AND ``R_in^T @ R_in == I_{d_b}`` to ``1e-5``.

    Guards against rank-deficient gauges (e.g. truncated Cross-LoRA ``r < d_b``) where
    the Pythagorean shortcut would include non-isometric nullspace energy.
    """
    R64 = R_in.detach().to(dtype=torch.float64, device="cpu")
    d_a, d_b = int(R64.shape[0]), int(R64.shape[1])
    if d_a < d_b:
        return False
    eye_b = torch.eye(d_b, dtype=torch.float64)
    return bool(torch.allclose(R64.T @ R64, eye_b, atol=1e-5, rtol=0.0))


class TeleportedSparseGatedSwiGLU(nn.Module):
    """Exact RMSNorm-folded, Pythagorean-norm, mean-shift-exact teleported contact switch.

    Drop-in replacement for ``SparseGatedDomainSwiGLU`` inside ``LieTrotterContactSwitchModel``.
    Computes the EXACT source ``inv_rms_A(h_B) = (||h_hat_A(h_B)||_2^2 / d_A + eps_A)^(-1/2)``:
      - When ``d_A >= d_B`` AND ``R_in^T @ R_in == I_{d_B}`` (full-column isometry):
        O(d_B) Pythagorean identity
        ``||h_hat_A||_2^2 = ||s_ba * (h_B - mu_B) + R_in^T mu_A||_2^2 + ||mu_{A,perp}||_2^2``
      - When ``d_A < d_B`` OR ``R_in`` is rank-deficient (e.g. Cross-LoRA ``r < d_B``):
        Exact projected pullback norm ``||s_ba * (h_B - mu_B) R_in^T + mu_A||_2^2``

    Folds BOTH ``gate_norm.weight`` and ``mlp_norm.weight`` into rotated weights BEFORE
    applying ``R_in``, absorbs exact affine shift biases INSIDE ``inv_rms_A``, preserves
    original ``b_g^A`` OUTSIDE ``inv_rms_A``, and pushes output residual delta purely as
    a tangent vector ``W_down_B = s_out * R_delta^T @ W_down_A`` (zero ``mu_B`` bias!).
    """

    def __init__(
        self,
        d_a: int,
        d_b: int,
        d_ff: int,
        *,
        rms_eps_a: float = 1e-6,
        has_gate_proj_bias_orig: bool = False,
        has_up_proj_bias_orig: bool = False,
        use_pythagorean: bool | None = None,
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        self.d_a = int(d_a)
        self.d_b = int(d_b)
        self.hidden_dim = int(d_b)
        self.d_ff = int(d_ff)
        self.rms_eps_a = float(rms_eps_a)
        self.use_pythagorean = bool(self.d_a >= self.d_b) if use_pythagorean is None else bool(use_pythagorean)
        self._compute_dtype = dtype

        # Norm-pullback buffers (exact inv_rms_A(h_B))
        if self.use_pythagorean:
            self.register_buffer("s_ba", torch.ones((), dtype=dtype))
            self.register_buffer("mu_b", torch.zeros((self.d_b,), dtype=dtype))
            self.register_buffer("r_t_mu_a", torch.zeros((self.d_b,), dtype=dtype))
            self.register_buffer("mu_a_perp_sq", torch.zeros((), dtype=dtype))
            self.register_buffer("pull_weight", None)
            self.register_buffer("pull_bias", None)
        else:
            self.register_buffer("s_ba", None)
            self.register_buffer("mu_b", None)
            self.register_buffer("r_t_mu_a", None)
            self.register_buffer("mu_a_perp_sq", None)
            self.register_buffer("pull_weight", torch.zeros((self.d_a, self.d_b), dtype=dtype))
            self.register_buffer("pull_bias", torch.zeros((self.d_a,), dtype=dtype))

        # Trainable weights living strictly in Target B's d_b-dim coordinates
        self.gate_linear = nn.Linear(self.d_b, 1, bias=True, dtype=dtype)
        self.gate_bias_orig = nn.Parameter(torch.zeros((1,), dtype=dtype))

        self.gate_proj = nn.Linear(self.d_b, self.d_ff, bias=True, dtype=dtype)
        self.up_proj = nn.Linear(self.d_b, self.d_ff, bias=True, dtype=dtype)
        self.down_proj = nn.Linear(self.d_ff, self.d_b, bias=False, dtype=dtype)

        if has_gate_proj_bias_orig:
            self.gate_proj_bias_orig: nn.Parameter | None = nn.Parameter(
                torch.zeros((self.d_ff,), dtype=dtype)
            )
        else:
            self.register_parameter("gate_proj_bias_orig", None)
        if has_up_proj_bias_orig:
            self.up_proj_bias_orig: nn.Parameter | None = nn.Parameter(
                torch.zeros((self.d_ff,), dtype=dtype)
            )
        else:
            self.register_parameter("up_proj_bias_orig", None)

    def compute_inv_rms_a(self, h_b: Tensor) -> Tensor:
        """Exact ``inv_rms_A(h_hat_A(h_b))`` of shape ``[..., 1]``."""
        hf = h_b.to(dtype=self.gate_linear.weight.dtype)
        if self.use_pythagorean:
            assert self.s_ba is not None and self.mu_b is not None
            assert self.r_t_mu_a is not None and self.mu_a_perp_sq is not None
            v_b = self.s_ba * (hf - self.mu_b) + self.r_t_mu_a
            norm_sq_a = (v_b * v_b).sum(dim=-1, keepdim=True) + self.mu_a_perp_sq
        else:
            assert self.pull_weight is not None and self.pull_bias is not None
            h_hat_a = F.linear(hf, self.pull_weight, self.pull_bias)
            norm_sq_a = (h_hat_a * h_hat_a).sum(dim=-1, keepdim=True)
        return torch.rsqrt(norm_sq_a / float(self.d_a) + self.rms_eps_a)

    def forward(self, h_attn: Tensor) -> tuple[Tensor, Tensor]:
        dt = self.gate_linear.weight.dtype
        hf = h_attn.to(dtype=dt)
        inv_rms_a = self.compute_inv_rms_a(hf)  # [B, T, 1]

        g_logit = self.gate_linear(hf) * inv_rms_a + self.gate_bias_orig
        g = torch.sigmoid(g_logit)

        gate_pre = self.gate_proj(hf) * inv_rms_a
        if self.gate_proj_bias_orig is not None:
            gate_pre = gate_pre + self.gate_proj_bias_orig

        up_pre = self.up_proj(hf) * inv_rms_a
        if self.up_proj_bias_orig is not None:
            up_pre = up_pre + self.up_proj_bias_orig

        mlp_out = self.down_proj(F.silu(gate_pre) * up_pre)
        out = g * mlp_out
        if dt == torch.float64:
            return out, g
        return out.float(), g.float()


class TeleportedInputAdapter(nn.Module):
    """Exact entry encoder + RMS-matcher + gauge affine shift for Protocol 1 teleportation.

    Replaces ``tgt_model.input_enc`` (with ``tgt_model.stats_matcher = None``) and computes
    the EXACT source norm ``||W_in_a @ x + b_in_a||_2^2`` directly from the low-dimensional
    input ``x`` (``d_in ~ 6..20``), making ``inv_rms_A(z_A)`` 100% exact for ALL ``(d_A, d_B)``
    (including contracting ``d_A > d_B`` with arbitrary ``W_perp @ x``) AND all ranks of ``R_0``!
    """

    def __init__(
        self,
        input_dim: int,
        d_a: int,
        d_b: int,
        *,
        src_weight: Tensor,
        src_bias: Tensor,
        tgt_weight: Tensor,
        tgt_bias: Tensor,
        eps_a: float = 1e-6,
        s_ab_gamma: float = 1.0,
        shift_b: Tensor | None = None,
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        self.input_dim = int(input_dim)
        self.d_a = int(d_a)
        self.d_b = int(d_b)
        self.eps_a = float(eps_a)

        # Frozen source encoder copy for exact ||W_in_a x + b_in_a||^2 norm evaluation
        self.register_buffer("src_weight", src_weight.detach().to(dtype=dtype).clone())
        self.register_buffer("src_bias", src_bias.detach().to(dtype=dtype).clone())

        # Trainable target projection & affine scale/shift (lives strictly in Target B's d_b space!)
        self.proj = nn.Linear(self.input_dim, self.d_b, bias=True, dtype=dtype)
        with torch.no_grad():
            self.proj.weight.copy_(tgt_weight.detach().to(dtype=dtype))
            self.proj.bias.copy_(tgt_bias.detach().to(dtype=dtype))
        self.s_ab_gamma = nn.Parameter(torch.tensor(float(s_ab_gamma), dtype=dtype))
        sb = torch.zeros((self.d_b,), dtype=dtype) if shift_b is None else shift_b.detach().to(dtype=dtype)
        self.shift_b = nn.Parameter(sb.clone())

    @property
    def weight(self) -> nn.Parameter:
        return self.proj.weight

    @property
    def bias(self) -> nn.Parameter:
        return self.proj.bias

    def forward(self, x: Tensor) -> Tensor:
        dt = self.proj.weight.dtype
        xf = x.to(dtype=dt)
        z_a = F.linear(xf, self.src_weight, self.src_bias)
        inv_rms_a = torch.rsqrt((z_a * z_a).mean(dim=-1, keepdim=True) + self.eps_a)
        z_b = self.proj(xf)
        out = self.s_ab_gamma * (z_b * inv_rms_a) + self.shift_b
        return out if dt == torch.float64 else out.float()


class TeleportedReadoutDecoder(nn.Module):
    """Exact pre-readout-RMSNorm-folded + Pythagorean/pullback-norm readout decoder for Protocol 1."""

    def __init__(
        self,
        d_a: int,
        d_b: int,
        output_dim: int,
        *,
        rms_eps_a: float = 1e-6,
        use_pythagorean: bool | None = None,
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        self.d_a = int(d_a)
        self.d_b = int(d_b)
        self.output_dim = int(output_dim)
        self.rms_eps_a = float(rms_eps_a)
        self.use_pythagorean = bool(self.d_a >= self.d_b) if use_pythagorean is None else bool(use_pythagorean)

        if self.use_pythagorean:
            self.register_buffer("s_ba", torch.ones((), dtype=dtype))
            self.register_buffer("mu_b", torch.zeros((self.d_b,), dtype=dtype))
            self.register_buffer("r_t_mu_a", torch.zeros((self.d_b,), dtype=dtype))
            self.register_buffer("mu_a_perp_sq", torch.zeros((), dtype=dtype))
            self.register_buffer("pull_weight", None)
            self.register_buffer("pull_bias", None)
        else:
            self.register_buffer("s_ba", None)
            self.register_buffer("mu_b", None)
            self.register_buffer("r_t_mu_a", None)
            self.register_buffer("mu_a_perp_sq", None)
            self.register_buffer("pull_weight", torch.zeros((self.d_a, self.d_b), dtype=dtype))
            self.register_buffer("pull_bias", torch.zeros((self.d_a,), dtype=dtype))

        self.linear = nn.Linear(self.d_b, self.output_dim, bias=True, dtype=dtype)
        self.bias_orig = nn.Parameter(torch.zeros((self.output_dim,), dtype=dtype))

    def forward(self, h_b: Tensor) -> Tensor:
        dt = self.linear.weight.dtype
        hf = h_b.to(dtype=dt)
        if self.use_pythagorean:
            assert self.s_ba is not None and self.mu_b is not None
            assert self.r_t_mu_a is not None and self.mu_a_perp_sq is not None
            v_b = self.s_ba * (hf - self.mu_b) + self.r_t_mu_a
            norm_sq_a = (v_b * v_b).sum(dim=-1, keepdim=True) + self.mu_a_perp_sq
        else:
            assert self.pull_weight is not None and self.pull_bias is not None
            h_hat_a = F.linear(hf, self.pull_weight, self.pull_bias)
            norm_sq_a = (h_hat_a * h_hat_a).sum(dim=-1, keepdim=True)
        inv_rms_a = torch.rsqrt(norm_sq_a / float(self.d_a) + self.rms_eps_a)
        out = self.linear(hf) * inv_rms_a + self.bias_orig
        return out if dt == torch.float64 else out.float()


def _populate_norm_buffers_f64(
    mod: TeleportedSparseGatedSwiGLU | TeleportedReadoutDecoder,
    *,
    R_in: Tensor,
    s_ba: float,
    mu_a: Tensor,
    mu_b: Tensor,
    dtype: torch.dtype,
) -> Tensor:
    """Populate exact Pythagorean (``d_A >= d_B``) or projected pullback (``d_A < d_B``)
    buffers in fp64 and return ``c_a = mu_a - s_ba * (R_in @ mu_b)`` in fp64.
    """
    R64 = R_in.detach().to(dtype=torch.float64, device="cpu")
    mu_a64 = mu_a.detach().to(dtype=torch.float64, device="cpu")
    mu_b64 = mu_b.detach().to(dtype=torch.float64, device="cpu")
    s_ba_f = float(s_ba)

    # Row-vector convention: mu_b @ R_in^T == R_in @ mu_b
    c_a = mu_a64 - s_ba_f * (R64 @ mu_b64)  # [d_A]

    # Safety guard: enforce Pythagorean shortcut ONLY when R_in^T @ R_in == I_{d_b}!
    if mod.use_pythagorean and not _can_use_pythagorean_norm(R64):
        mod.use_pythagorean = False
        mod.register_buffer("s_ba", None)
        mod.register_buffer("mu_b", None)
        mod.register_buffer("r_t_mu_a", None)
        mod.register_buffer("mu_a_perp_sq", None)
        mod.register_buffer("pull_weight", torch.zeros((int(R64.shape[0]), int(R64.shape[1])), dtype=dtype))
        mod.register_buffer("pull_bias", torch.zeros((int(R64.shape[0]),), dtype=dtype))

    with torch.no_grad():
        if mod.use_pythagorean:
            r_t_mu_a = R64.T @ mu_a64  # [d_B]
            mu_a_parallel = R64 @ r_t_mu_a  # [d_A]
            mu_a_perp = mu_a64 - mu_a_parallel
            mu_a_perp_sq = (mu_a_perp * mu_a_perp).sum()

            assert mod.s_ba is not None and mod.mu_b is not None
            assert mod.r_t_mu_a is not None and mod.mu_a_perp_sq is not None
            mod.s_ba.copy_(torch.tensor(s_ba_f, dtype=dtype))
            mod.mu_b.copy_(mu_b64.to(dtype=dtype))
            mod.r_t_mu_a.copy_(r_t_mu_a.to(dtype=dtype))
            mod.mu_a_perp_sq.copy_(mu_a_perp_sq.to(dtype=dtype))
        else:
            assert mod.pull_weight is not None and mod.pull_bias is not None
            mod.pull_weight.copy_((s_ba_f * R64).to(dtype=dtype))
            mod.pull_bias.copy_(c_a.to(dtype=dtype))

    return c_a


def _select_gauge_scales(gauge: Mapping[str, Any], scale_mode: str) -> tuple[float, float]:
    """Extract ``(s_ab, s_ba)`` from a gauge dict respecting ``scale_mode in {'iso', 'ols'}``."""
    if scale_mode == "iso":
        s_ab = float(gauge.get("s_iso_ab", gauge.get("scale_ab", gauge.get("scale", 1.0))))
        s_ba = float(gauge.get("s_iso_ba", gauge.get("scale_ba", 1.0 / max(s_ab, 1e-12))))
        return s_ab, s_ba
    if scale_mode == "ols":
        s_ab = float(gauge.get("s_ols_ab", gauge.get("scale_ab", gauge.get("scale", 1.0))))
        s_ba = float(gauge.get("s_ols_ba", gauge.get("scale_ba", 1.0 / max(s_ab, 1e-12))))
        return s_ab, s_ba
    raise ValueError(f"Unknown scale_mode: {scale_mode!r}")


def teleport_switch_exact(
    src_switch: SparseGatedDomainSwiGLU,
    in_gauge: Mapping[str, Any],
    delta_gauge: Mapping[str, Any] | None = None,
    *,
    scale_mode: str = "iso",
    external_post_norm_src: Tensor | None = None,
    external_post_norm_tgt: Tensor | None = None,
    dtype: torch.dtype = torch.float32,
) -> TeleportedSparseGatedSwiGLU:
    """Exact fp64 RMSNorm-folded, Pythagorean-norm, mean-shift-exact single-layer conjugation.

    Supports separate pre-cartridge ``in_gauge`` (``R_in, s_ba, mu_a, mu_b``) and
    output residual-delta ``delta_gauge`` (``R_delta, s_out``), arbitrary rectangular
    ``(d_A, d_B)``, and optional external decoder ``post_attention_layernorm`` folding.
    """
    dg = in_gauge if delta_gauge is None else delta_gauge

    R_in = in_gauge["R"].detach().to(dtype=torch.float64, device="cpu")
    R_delta = dg["R"].detach().to(dtype=torch.float64, device="cpu")
    d_a, d_b = int(R_in.shape[0]), int(R_in.shape[1])
    if R_delta.shape != (d_a, d_b):
        raise ValueError(f"R_delta shape {tuple(R_delta.shape)} != R_in shape {(d_a, d_b)}")
    if src_switch.hidden_dim != d_a:
        raise ValueError(f"src_switch.hidden_dim ({src_switch.hidden_dim}) != d_a ({d_a})")

    _, s_ba = _select_gauge_scales(in_gauge, scale_mode)
    s_out, _ = _select_gauge_scales(dg, scale_mode)
    mu_a = in_gauge["mu_src"].detach().to(dtype=torch.float64, device="cpu")
    mu_b = in_gauge["mu_tgt"].detach().to(dtype=torch.float64, device="cpu")

    eps_a = float(getattr(src_switch.mlp_norm, "eps", getattr(src_switch.gate_norm, "eps", 1e-6)))
    has_gp_bias = src_switch.gate_proj.bias is not None
    has_up_bias = src_switch.up_proj.bias is not None

    tgt = TeleportedSparseGatedSwiGLU(
        d_a=d_a,
        d_b=d_b,
        d_ff=src_switch.d_ff,
        rms_eps_a=eps_a,
        has_gate_proj_bias_orig=has_gp_bias,
        has_up_proj_bias_orig=has_up_bias,
        use_pythagorean=_can_use_pythagorean_norm(R_in),
        dtype=dtype,
    )
    c_a = _populate_norm_buffers_f64(tgt, R_in=R_in, s_ba=s_ba, mu_a=mu_a, mu_b=mu_b, dtype=dtype)

    # Step 1: Fold BOTH gate_norm.weight (gamma_g^A) & mlp_norm.weight (gamma_m^A) BEFORE rotation!
    gamma_g = src_switch.gate_norm.weight.detach().to(dtype=torch.float64, device="cpu")
    gamma_m = src_switch.mlp_norm.weight.detach().to(dtype=torch.float64, device="cpu")
    if external_post_norm_src is not None:
        ext_src = external_post_norm_src.detach().to(dtype=torch.float64, device="cpu").reshape(d_a)
        gamma_g = gamma_g * ext_src
        gamma_m = gamma_m * ext_src

    w_g_a = src_switch.gate_linear.weight.detach().to(dtype=torch.float64, device="cpu")  # [1, d_a]
    b_g_a = src_switch.gate_linear.bias.detach().to(dtype=torch.float64, device="cpu")    # [1]
    W_gate_a = src_switch.gate_proj.weight.detach().to(dtype=torch.float64, device="cpu") # [d_ff, d_a]
    W_up_a = src_switch.up_proj.weight.detach().to(dtype=torch.float64, device="cpu")     # [d_ff, d_a]
    W_down_a = src_switch.down_proj.weight.detach().to(dtype=torch.float64, device="cpu") # [d_a, d_ff]

    w_g_tilde = w_g_a * gamma_g.unsqueeze(0)        # [1, d_a]
    W_gate_tilde = W_gate_a * gamma_m.unsqueeze(0)  # [d_ff, d_a]
    W_up_tilde = W_up_a * gamma_m.unsqueeze(0)      # [d_ff, d_a]

    # Step 2: Transport input projections + exact mean-shift biases (applied INSIDE inv_rms_A!)
    w_g_b = s_ba * (w_g_tilde @ R_in)        # [1, d_b]
    b_g_shift = w_g_tilde @ c_a              # [1]

    W_gate_b = s_ba * (W_gate_tilde @ R_in)  # [d_ff, d_b]
    b_gate_shift = W_gate_tilde @ c_a        # [d_ff]

    W_up_b = s_ba * (W_up_tilde @ R_in)      # [d_ff, d_b]
    b_up_shift = W_up_tilde @ c_a            # [d_ff]

    if external_post_norm_tgt is not None:
        ext_tgt = external_post_norm_tgt.detach().to(dtype=torch.float64, device="cpu").reshape(d_b)
        inv_ext_tgt = 1.0 / ext_tgt.clamp_min(1e-8)
        w_g_b = w_g_b * inv_ext_tgt.unsqueeze(0)
        W_gate_b = W_gate_b * inv_ext_tgt.unsqueeze(0)
        W_up_b = W_up_b * inv_ext_tgt.unsqueeze(0)

    # Step 3: Pushforward residual delta purely as a tangent vector (ZERO mu_b bias!)
    W_down_b = s_out * (R_delta.T @ W_down_a)  # [d_b, d_ff]

    with torch.no_grad():
        tgt.gate_linear.weight.copy_(w_g_b.to(dtype=dtype))
        tgt.gate_linear.bias.copy_(b_g_shift.to(dtype=dtype))
        tgt.gate_bias_orig.copy_(b_g_a.to(dtype=dtype))

        tgt.gate_proj.weight.copy_(W_gate_b.to(dtype=dtype))
        tgt.gate_proj.bias.copy_(b_gate_shift.to(dtype=dtype))

        tgt.up_proj.weight.copy_(W_up_b.to(dtype=dtype))
        tgt.up_proj.bias.copy_(b_up_shift.to(dtype=dtype))

        tgt.down_proj.weight.copy_(W_down_b.to(dtype=dtype))

        if has_gp_bias and tgt.gate_proj_bias_orig is not None:
            tgt.gate_proj_bias_orig.copy_(src_switch.gate_proj.bias.detach().to(dtype=dtype))
        if has_up_bias and tgt.up_proj_bias_orig is not None:
            tgt.up_proj_bias_orig.copy_(src_switch.up_proj.bias.detach().to(dtype=dtype))

    return tgt


def teleport_switch_naive_unfolded(
    src_switch: SparseGatedDomainSwiGLU,
    in_gauge: Mapping[str, Any],
    delta_gauge: Mapping[str, Any] | None = None,
    *,
    scale_mode: str = "iso",
    replace_with_rmsnorm_b: bool = True,
) -> SparseGatedDomainSwiGLU:
    """Deliberately naive unfolded ``W_A @ R`` teleportation (regression test control).

    Omits RMSNorm gamma folding, replaces ``RMSNorm_A`` with ``RMSNorm_B`` (dropping
    ``d_A`` scaling and ``mu_{A,perp}``), and ignores affine mean-shift biases.
    """
    dg = in_gauge if delta_gauge is None else delta_gauge
    R_in = in_gauge["R"].detach().to(dtype=torch.float64, device="cpu")
    R_delta = dg["R"].detach().to(dtype=torch.float64, device="cpu")
    _, d_b = int(R_in.shape[0]), int(R_in.shape[1])
    _, s_ba = _select_gauge_scales(in_gauge, scale_mode)
    s_out, _ = _select_gauge_scales(dg, scale_mode)

    eps_a = float(getattr(src_switch.mlp_norm, "eps", 1e-6))
    tgt = SparseGatedDomainSwiGLU(d_b, d_ff=src_switch.d_ff, rms_eps=eps_a)
    with torch.no_grad():
        if replace_with_rmsnorm_b:
            tgt.gate_norm.weight.fill_(1.0)
            tgt.mlp_norm.weight.fill_(1.0)
        else:
            # Even copying raw gamma diagonally into target without folding fails because diag(gamma) doesn't commute with R!
            g_g = src_switch.gate_norm.weight.detach().float()
            g_m = src_switch.mlp_norm.weight.detach().float()
            n_c = min(g_g.numel(), d_b)
            tgt.gate_norm.weight[:n_c].copy_(g_g[:n_c])
            tgt.mlp_norm.weight[:n_c].copy_(g_m[:n_c])

        tgt.gate_linear.weight.copy_(
            (s_ba * src_switch.gate_linear.weight.detach().double().cpu() @ R_in).float()
        )
        tgt.gate_linear.bias.copy_(src_switch.gate_linear.bias.detach().float())
        tgt.gate_proj.weight.copy_(
            (s_ba * src_switch.gate_proj.weight.detach().double().cpu() @ R_in).float()
        )
        tgt.up_proj.weight.copy_(
            (s_ba * src_switch.up_proj.weight.detach().double().cpu() @ R_in).float()
        )
        tgt.down_proj.weight.copy_(
            (s_out * (R_delta.T @ src_switch.down_proj.weight.detach().double().cpu())).float()
        )
    return tgt


def teleport_lie_trotter_cartridge(
    src_model: LieTrotterContactSwitchModel,
    tgt_backbone: nn.Module,
    layer_gauges: Mapping[str, Any],
    *,
    teleport_io: bool = True,
    tgt_linear_lens: nn.Module | None = None,
    scale_mode: str = "iso",
    delta_site: str = "delta_gauge",
    external_post_norms_src: Sequence[Tensor | None] | None = None,
    external_post_norms_tgt: Sequence[Tensor | None] | None = None,
    naive_unfolded: bool = False,
    dtype: torch.dtype = torch.float32,
) -> LieTrotterContactSwitchModel:
    """Zero-shot gauge-exact teleportation of a ``LieTrotterContactSwitchModel`` cartridge
    from frozen Source A to frozen Target B (``0`` gradient steps on Target B).

    - **Protocol 1 (``teleport_io=True``):** Teleports ``(W_in, contact_switches[0..L-1], W_out)``
      using ``entry_gauge``, per-layer ``(in_gauge, delta_gauge)``, and ``exit_gauge``.
    - **Protocol 2 (``teleport_io=False``, ``tgt_linear_lens=...``):** Preserves Target B's
      fixed ``Target Attn-Only`` linear lens ``(W_in^B, stats_matcher_B, W_out^B)`` and
      teleports ONLY ``contact_switches[0..L-1]``.
    """
    n_layers_src = src_model.n_layers
    n_layers_tgt = len(tgt_backbone.layers)
    if n_layers_src != n_layers_tgt:
        raise ValueError(f"Layer count mismatch: src={n_layers_src}, tgt={n_layers_tgt}")
    if delta_site not in ("delta_gauge", "write_delta_gauge", "in_gauge"):
        raise ValueError(f"Unknown delta_site: {delta_site!r}")

    tgt_model = LieTrotterContactSwitchModel(
        attn_only_backbone=tgt_backbone,
        input_dim=src_model.input_dim,
        output_dim=src_model.output_dim,
        loss_kind=src_model.loss_kind,
        d_ff=src_model.d_ff,
        lambda_gate=src_model.lambda_gate,
        gate_init_bias=src_model.gate_init_bias,
        use_rms_matcher=(src_model.stats_matcher is not None),
        pre_readout_rmsnorm=src_model.pre_readout_rmsnorm,
        rms_eps=src_model.rms_eps,
    )

    # 1. Teleport every contact switch layer l = 0..L-1
    new_switches = nn.ModuleList()
    layers_meta = layer_gauges["layers"]
    for li in range(n_layers_src):
        in_g = layers_meta[li]["in_gauge"]
        dg = layers_meta[li].get(delta_site) or layers_meta[li]["delta_gauge"]
        ext_s = external_post_norms_src[li] if external_post_norms_src is not None else None
        ext_t = external_post_norms_tgt[li] if external_post_norms_tgt is not None else None
        if naive_unfolded:
            sw = teleport_switch_naive_unfolded(
                src_model.contact_switches[li], in_g, dg, scale_mode=scale_mode
            )
        else:
            sw = teleport_switch_exact(
                src_model.contact_switches[li],
                in_g,
                dg,
                scale_mode=scale_mode,
                external_post_norm_src=ext_s,
                external_post_norm_tgt=ext_t,
                dtype=dtype,
            )
        new_switches.append(sw)
    tgt_model.contact_switches = new_switches

    # 2. Transport or bind Input/Output Linear Lens
    if not teleport_io:
        if tgt_linear_lens is None:
            raise ValueError("Protocol 2 (teleport_io=False) requires tgt_linear_lens")
        with torch.no_grad():
            tgt_model.input_enc.weight.copy_(tgt_linear_lens.input_enc.weight.detach().float())
            tgt_model.input_enc.bias.copy_(tgt_linear_lens.input_enc.bias.detach().float())
            if getattr(tgt_linear_lens, "stats_matcher", None) is not None:
                tgt_model.stats_matcher = copy.deepcopy(tgt_linear_lens.stats_matcher)
            else:
                tgt_model.stats_matcher = None
            tgt_model.pre_readout_rmsnorm = bool(getattr(tgt_linear_lens, "pre_readout_rmsnorm", False))
            tgt_model.decoder.weight.copy_(tgt_linear_lens.decoder.weight.detach().float())
            tgt_model.decoder.bias.copy_(tgt_linear_lens.decoder.bias.detach().float())
    else:
        g0 = layer_gauges["entry_gauge"]
        gL = layer_gauges["exit_gauge"]
        R0 = g0["R"].detach().to(dtype=torch.float64, device="cpu")
        s0_ab, _ = _select_gauge_scales(g0, scale_mode)
        mu_a0 = g0["mu_src"].detach().to(dtype=torch.float64, device="cpu")
        mu_b0 = g0["mu_tgt"].detach().to(dtype=torch.float64, device="cpu")
        d_a, d_b = int(R0.shape[0]), int(R0.shape[1])

        W_in_a = src_model.input_enc.weight.detach().to(dtype=torch.float64, device="cpu")  # [d_a, in_dim]
        b_in_a = src_model.input_enc.bias.detach().to(dtype=torch.float64, device="cpu")    # [d_a]

        if src_model.stats_matcher is None:
            # Pure affine transport: h_b0 = mu_b0 + s0_ab * (h_a0 - mu_a0) @ R0
            W_in_b = s0_ab * (R0.T @ W_in_a)
            b_in_b = mu_b0 + s0_ab * (R0.T @ (b_in_a - mu_a0))
            with torch.no_grad():
                tgt_model.input_enc.weight.copy_(W_in_b.to(dtype=dtype))
                tgt_model.input_enc.bias.copy_(b_in_b.to(dtype=dtype))
            tgt_model.stats_matcher = None
        else:
            # Exact RMS-matcher transport via TeleportedInputAdapter (computes exact
            # ||W_in_a x + b_in_a||^2 directly on low-dim x -> 100% exact for ALL (d_a, d_b)
            # and ALL ranks of R0!)
            W_in_b = R0.T @ W_in_a
            b_in_b = R0.T @ b_in_a
            gamma_a = (
                float(src_model.stats_matcher.gamma.detach().item())
                if hasattr(src_model.stats_matcher, "gamma")
                else 1.0
            )
            eps_a_in = float(getattr(src_model.stats_matcher, "eps", src_model.rms_eps))
            shift_b = mu_b0 - s0_ab * (R0.T @ mu_a0)
            tgt_model.input_enc = TeleportedInputAdapter(
                input_dim=src_model.input_dim,
                d_a=d_a,
                d_b=d_b,
                src_weight=W_in_a,
                src_bias=b_in_a,
                tgt_weight=W_in_b,
                tgt_bias=b_in_b,
                eps_a=eps_a_in,
                s_ab_gamma=s0_ab * gamma_a,
                shift_b=shift_b,
                dtype=dtype,
            )
            tgt_model.stats_matcher = None

        # Output / Readout lens transport
        RL = gL["R"].detach().to(dtype=torch.float64, device="cpu")
        _, sL_ba = _select_gauge_scales(gL, scale_mode)
        mu_aL = gL["mu_src"].detach().to(dtype=torch.float64, device="cpu")
        mu_bL = gL["mu_tgt"].detach().to(dtype=torch.float64, device="cpu")
        c_aL = mu_aL - sL_ba * (RL @ mu_bL)

        W_out_a = src_model.decoder.weight.detach().to(dtype=torch.float64, device="cpu")  # [out_dim, d_a]
        b_out_a = src_model.decoder.bias.detach().to(dtype=torch.float64, device="cpu")    # [out_dim]
        W_out_b = sL_ba * (W_out_a @ RL)  # [out_dim, d_b]
        b_out_shift = W_out_a @ c_aL      # [out_dim]

        if src_model.pre_readout_rmsnorm and not naive_unfolded:
            dec = TeleportedReadoutDecoder(
                d_a=d_a,
                d_b=d_b,
                output_dim=src_model.output_dim,
                rms_eps_a=src_model.rms_eps,
                use_pythagorean=_can_use_pythagorean_norm(RL),
                dtype=dtype,
            )
            _populate_norm_buffers_f64(dec, R_in=RL, s_ba=sL_ba, mu_a=mu_aL, mu_b=mu_bL, dtype=dtype)
            with torch.no_grad():
                dec.linear.weight.copy_(W_out_b.to(dtype=dtype))
                dec.linear.bias.copy_(b_out_shift.to(dtype=dtype))
                dec.bias_orig.copy_(b_out_a.to(dtype=dtype))
            tgt_model.decoder = dec
            # TeleportedReadoutDecoder already computes exact inv_rms_A(h_B)!
            tgt_model.pre_readout_rmsnorm = False
        else:
            with torch.no_grad():
                tgt_model.decoder.weight.copy_(W_out_b.to(dtype=dtype))
                tgt_model.decoder.bias.copy_((b_out_a + b_out_shift).to(dtype=dtype))
            tgt_model.pre_readout_rmsnorm = bool(src_model.pre_readout_rmsnorm)

    tgt_model.eval()
    return tgt_model


def build_cross_lora_raw_svd_gauges(
    backbone_a: nn.Module,
    backbone_b: nn.Module,
    *,
    rank: int | None = None,
) -> dict[str, Any]:
    """Faithful ``Cross-LoRA`` (`arXiv:2508.05232`) data-free raw-weight SVD alignment baseline.

    For each layer ``l``, extracts frozen base attention weights (with ``input_layernorm``
    folded into ``W_Q, W_K, W_V``), stacks residual-dim-aligned matrices along columns:
      ``M_A = [W_Q^T, W_K^T, W_V^T, W_O] in R^{d_A x N_cols_A}``
      ``M_B = [W_Q^T, W_K^T, W_V^T, W_O] in R^{d_B x N_cols_B}``
    (automatically handling GQA & ``head_dim != H // n_heads`` such as ``Qwen3-30B-A3B``!),
    computes fp64 thin SVD, and forms ``R_CrossLoRA = U_{A,:r} U_{B,:r}^T`` with Frobenius
    RMS scale ``s_ab = (||Sigma_{B,:r}||_F / sqrt(d_B)) / (||Sigma_{A,:r}||_F / sqrt(d_A))``.
    """
    layers_a = _extract_layers(backbone_a)
    layers_b = _extract_layers(backbone_b)
    if len(layers_a) != len(layers_b):
        raise ValueError(f"Cross-LoRA layer mismatch: {len(layers_a)} vs {len(layers_b)}")

    n_layers = len(layers_a)
    layer_entries: list[dict[str, Any]] = []
    d_a_ref = 0
    d_b_ref = 0

    for li in range(n_layers):
        Wqa, Wka, Wva, Woa, ga, _, _, _ = _extract_layer_qkvo_and_norm_f64(layers_a[li])
        Wqb, Wkb, Wvb, Wob, gb, _, _, _ = _extract_layer_qkvo_and_norm_f64(layers_b[li])

        d_a = int(Wqa.shape[1])
        d_b = int(Wqb.shape[1])
        d_a_ref, d_b_ref = d_a, d_b

        # Fold pre-attention RMSNorm weight gamma into Q/K/V before stacking along columns
        Ma = torch.cat(
            [(Wqa * ga.unsqueeze(0)).T, (Wka * ga.unsqueeze(0)).T, (Wva * ga.unsqueeze(0)).T, Woa],
            dim=1,
        )  # [d_a, N_cols_a]
        Mb = torch.cat(
            [(Wqb * gb.unsqueeze(0)).T, (Wkb * gb.unsqueeze(0)).T, (Wvb * gb.unsqueeze(0)).T, Wob],
            dim=1,
        )  # [d_b, N_cols_b]

        Ua, Sa, _ = torch.linalg.svd(Ma, full_matrices=False)
        Ub, Sb, _ = torch.linalg.svd(Mb, full_matrices=False)

        r_max = min(int(Ua.shape[1]), int(Ub.shape[1]), d_a, d_b)
        r = r_max if rank is None else max(1, min(int(rank), r_max))

        R_cl = (Ua[:, :r] @ Ub[:, :r].T).contiguous()  # [d_a, d_b]
        norm_a = float(torch.linalg.norm(Sa[:r]).item()) / math.sqrt(float(d_a))
        norm_b = float(torch.linalg.norm(Sb[:r]).item()) / math.sqrt(float(d_b))
        s_ab = float(norm_b / max(norm_a, 1e-12)) if norm_a > 1e-12 and norm_b > 1e-12 else 1.0
        s_ba = float(1.0 / max(s_ab, 1e-12))

        mu_a = torch.zeros((d_a,), dtype=torch.float64)
        mu_b = torch.zeros((d_b,), dtype=torch.float64)
        W_act = s_ab * R_cl
        W_ba_act = s_ba * R_cl.T
        g_dict = {
            "S": W_act.T.to(dtype=torch.float32).contiguous(),
            "b": torch.zeros((d_b,), dtype=torch.float32),
            "S_ba": W_ba_act.T.to(dtype=torch.float32).contiguous(),
            "b_ba": torch.zeros((d_a,), dtype=torch.float32),
            "R": R_cl,
            "scale": s_ab,
            "scale_ab": s_ab,
            "scale_ba": s_ba,
            "s_iso_ab": s_ab,
            "s_iso_ba": s_ba,
            "s_ols_ab": s_ab,
            "s_ols_ba": s_ba,
            "mu_src": mu_a,
            "mu_tgt": mu_b,
            "d_src": d_a,
            "d_tgt": d_b,
            "rank": int(r),
            "method": "cross_lora_raw_svd",
        }
        layer_entries.append(
            {
                "layer_idx": int(li),
                "in_gauge": g_dict,
                "delta_gauge": g_dict,
                "write_delta_gauge": None,
            }
        )

    return {
        "n_layers": int(n_layers),
        "d_src": int(d_a_ref),
        "d_tgt": int(d_b_ref),
        "scale_mode": "iso",
        "rank": int(layer_entries[0]["in_gauge"]["rank"]),
        "entry_gauge": layer_entries[0]["in_gauge"],
        "layers": layer_entries,
        "exit_gauge": layer_entries[-1]["in_gauge"],
    }


def build_random_orthogonal_gauges(
    layer_gauges: Mapping[str, Any],
    *,
    seed: int = 17099,
) -> dict[str, Any]:
    """Matched-norm, matched-scale Mezzadri Haar partial-isometry ``R_rand`` control."""
    top_scale_mode = str(layer_gauges.get("scale_mode", "iso"))

    def _randomize_one(g: Mapping[str, Any], draw_seed: int) -> dict[str, Any]:
        d_src = int(g["d_src"])
        d_tgt = int(g["d_tgt"])
        Q = _haar_partial_isometry_f64(d_src, d_tgt, seed=draw_seed)
        sm = str(g.get("scale_mode", top_scale_mode))
        s_ab, s_ba = _select_gauge_scales(g, sm)
        mu_src = g["mu_src"].detach().to(dtype=torch.float64, device="cpu").clone()
        mu_tgt = g["mu_tgt"].detach().to(dtype=torch.float64, device="cpu").clone()
        W_act = s_ab * Q
        b_act = mu_tgt - mu_src @ W_act
        W_ba_act = s_ba * Q.T
        b_ba_act = mu_src - mu_tgt @ W_ba_act
        out = dict(g)
        out.update(
            {
                "R": Q,
                "S": W_act.T.to(dtype=torch.float32).contiguous(),
                "b": b_act.to(dtype=torch.float32).contiguous(),
                "S_ba": W_ba_act.T.to(dtype=torch.float32).contiguous(),
                "b_ba": b_ba_act.to(dtype=torch.float32).contiguous(),
                "scale": float(s_ab),
                "scale_ab": float(s_ab),
                "scale_ba": float(s_ba),
                "scale_mode": sm,
                "mu_src": mu_src,
                "mu_tgt": mu_tgt,
                "method": "random_haar_orthogonal",
            }
        )
        return out

    entry_r = _randomize_one(layer_gauges["entry_gauge"], draw_seed=int(seed) + 1)
    layers_r: list[dict[str, Any]] = []
    for li, l_ent in enumerate(layer_gauges["layers"]):
        in_r = _randomize_one(l_ent["in_gauge"], draw_seed=int(seed) + 101 * (li + 1))
        same_dg = l_ent["delta_gauge"] is l_ent["in_gauge"]
        dg_r = (
            in_r
            if same_dg
            else _randomize_one(l_ent["delta_gauge"], draw_seed=int(seed) + 101 * (li + 1) + 50)
        )
        layers_r.append(
            {
                "layer_idx": int(li),
                "in_gauge": in_r,
                "delta_gauge": dg_r,
                "write_delta_gauge": None,
            }
        )
    return {
        "n_layers": int(layer_gauges["n_layers"]),
        "d_src": int(layer_gauges["d_src"]),
        "d_tgt": int(layer_gauges["d_tgt"]),
        "scale_mode": top_scale_mode,
        "entry_gauge": entry_r,
        "layers": layers_r,
        "exit_gauge": layers_r[-1]["in_gauge"],
    }


def _few_shot_finetune_cartridge(
    model: LieTrotterContactSwitchModel,
    task: Any,
    *,
    steps: int,
    length: int = 16,
    batch_size: int = 32,
    lr: float = 1e-3,
    device: torch.device,
    seed: int = 17150,
) -> LieTrotterContactSwitchModel:
    """Fine-tune trainable non-backbone parameters of ``model`` for ``steps`` AdamW steps."""
    m = copy.deepcopy(model).to(device)
    if steps <= 0:
        m.eval()
        return m
    for p in m.backbone.parameters():
        p.requires_grad_(False)
    trainable = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=float(lr), weight_decay=1e-4)
    m.train()
    for step in range(int(steps)):
        b_seed = derive_seed(f"exp17c_fewshot::{seed}::{step}")
        batch = task.sample(batch_size=batch_size, length=length, seed=b_seed)
        b_dev = TaskBatch(
            inputs=batch.inputs.to(device),
            targets=batch.targets.to(device),
            mask=batch.mask.to(device),
            length=batch.length,
        )
        opt.zero_grad(set_to_none=True)
        loss, _ = m.compute_loss(b_dev)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
    m.eval()
    return m


def evaluate_cartridge_teleportation_arms(
    src_model: LieTrotterContactSwitchModel,
    tgt_backbone: nn.Module,
    tgt_attn_only_model: nn.Module,
    layer_gauges_protocol1: Mapping[str, Any],
    task: Any,
    *,
    pair_id: str,
    direction: str,
    layer_gauges_protocol2: Mapping[str, Any] | None = None,
    protocols: Sequence[str] = ("full_package", "cartridge_only"),
    cross_lora_ranks: Sequence[int | None] = (64, 256, None),
    few_shot_steps: Sequence[int] = (0, 5, 50),
    eval_lengths: Sequence[int] = (16, 32, 64),
    eval_episodes: int = 128,
    batch_size: int = 32,
    few_shot_lr: float = 1e-3,
    native_ceiling_l64: float | None = None,
    device: torch.device | str = "cpu",
    seed: int = 17100,
) -> dict[str, CartridgeTeleportResult]:
    """Run the complete 5-arm head-to-head cartridge teleportation benchmark on Target B.

    Arms:
      1. ``target_attn_only`` (floor to beat)
      2. ``teleported`` (exact RMSNorm-folded Pythagorean Procrustes, 0 grads on B)
      3. ``cross_lora`` (faithful ``2508.05232`` raw-weight SVD, best over ``cross_lora_ranks``)
      4. ``random_orth`` (matched-scale Haar ``R_rand``, 0 grads on B)
      5. Few-shot curve at ``few_shot_steps = (0, 5, 50)`` across teleported, cross_lora,
         random_orth, and ``fresh_zero_init``!
    """
    dev = torch.device(device)
    d_src = int(src_model.hidden_dim)
    d_tgt = int(tgt_backbone.hidden_dim)
    task_id = getattr(task, "name", type(task).__name__)
    max_len_key = str(max(eval_lengths))

    def _eval_model(m: nn.Module) -> tuple[dict[str, float], float]:
        m_dev = m.to(dev).eval()
        ev = evaluate_lengths(
            m_dev,
            task,
            list(eval_lengths),
            batch_size=batch_size,
            samples_per_length=eval_episodes,
            device=dev,
            eval_tag=f"exp17c_eval::{pair_id}::{direction}::{task_id}",
        )
        per_len: dict[str, float] = {}
        for L in eval_lengths:
            per_len[str(L)] = float(ev[str(L)])
        return per_len, per_len[max_len_key]

    attn_only_by_len, attn_only_lmax = _eval_model(tgt_attn_only_model)

    # Pre-build Cross-LoRA gauges over all requested ranks (data-free, shared across protocols)
    cl_gauges_by_rank: dict[str, dict[str, Any]] = {}
    d_min = min(d_src, d_tgt)
    seen_ranks: set[int] = set()
    for r_req in cross_lora_ranks:
        r_eff = d_min if r_req is None else max(1, min(int(r_req), d_min))
        if r_eff in seen_ranks:
            continue
        seen_ranks.add(r_eff)
        cl_gauges_by_rank[str(r_eff)] = build_cross_lora_raw_svd_gauges(
            src_model.backbone, tgt_backbone, rank=r_eff
        )

    out_by_proto: dict[str, CartridgeTeleportResult] = {}

    for proto in protocols:
        if proto == "full_package":
            gauges = layer_gauges_protocol1
            teleport_io = True
            lens = None
        elif proto == "cartridge_only":
            gauges = layer_gauges_protocol2 if layer_gauges_protocol2 is not None else layer_gauges_protocol1
            teleport_io = False
            lens = tgt_attn_only_model
        else:
            raise ValueError(f"Unknown protocol {proto!r}; expected 'full_package' or 'cartridge_only'")

        # Arm 2: Test-Tone Teleported Cartridge (0 grads on B)
        m_tele = teleport_lie_trotter_cartridge(
            src_model, tgt_backbone, gauges, teleport_io=teleport_io, tgt_linear_lens=lens
        ).to(dev)
        tele_by_len, tele_lmax = _eval_model(m_tele)
        gate_sel_dict = measure_contact_gate_selectivity(
            m_tele,
            task,
            length=max(eval_lengths),
            n_episodes=min(eval_episodes, 64),
            device=dev,
            batch_size=batch_size,
            seed=derive_seed(f"exp17c_gsel::{pair_id}::{direction}::{proto}"),
        )
        gate_sel = float(gate_sel_dict.get("contact_selectivity_ratio") or 1.0)

        # Arm 3: Faithful Cross-LoRA (best over tested ranks)
        cl_results_by_rank: dict[str, float] = {}
        best_cl_model: LieTrotterContactSwitchModel | None = None
        best_cl_lmax = float("inf")
        best_cl_rank = ""
        for r_key, cl_g in cl_gauges_by_rank.items():
            m_cl = teleport_lie_trotter_cartridge(
                src_model, tgt_backbone, cl_g, teleport_io=teleport_io, tgt_linear_lens=lens
            ).to(dev)
            _, cl_lmax = _eval_model(m_cl)
            cl_results_by_rank[r_key] = cl_lmax
            if cl_lmax < best_cl_lmax:
                best_cl_lmax = cl_lmax
                best_cl_model = m_cl
                best_cl_rank = r_key
        assert best_cl_model is not None

        # Arm 4: Matched-scale Haar Random Orthogonal R_rand
        rand_gauges = build_random_orthogonal_gauges(gauges, seed=int(seed) + 97)
        m_rand = teleport_lie_trotter_cartridge(
            src_model, tgt_backbone, rand_gauges, teleport_io=teleport_io, tgt_linear_lens=lens
        ).to(dev)
        _, rand_lmax = _eval_model(m_rand)

        # Fresh Zero-Init Cartridge baseline (for few-shot curve comparison)
        m_fresh = LieTrotterContactSwitchModel(
            attn_only_backbone=tgt_backbone,
            input_dim=src_model.input_dim,
            output_dim=src_model.output_dim,
            loss_kind=src_model.loss_kind,
            d_ff=src_model.d_ff,
            lambda_gate=src_model.lambda_gate,
            gate_init_bias=src_model.gate_init_bias,
            use_rms_matcher=(getattr(tgt_attn_only_model, "stats_matcher", None) is not None),
            pre_readout_rmsnorm=bool(getattr(tgt_attn_only_model, "pre_readout_rmsnorm", True)),
            init_seed=int(seed) + 333,
            rms_eps=src_model.rms_eps,
        ).to(dev)
        if not teleport_io:
            with torch.no_grad():
                m_fresh.input_enc.weight.copy_(tgt_attn_only_model.input_enc.weight.detach().float())
                m_fresh.input_enc.bias.copy_(tgt_attn_only_model.input_enc.bias.detach().float())
                if getattr(tgt_attn_only_model, "stats_matcher", None) is not None:
                    m_fresh.stats_matcher = copy.deepcopy(tgt_attn_only_model.stats_matcher).to(dev)
                else:
                    m_fresh.stats_matcher = None
                m_fresh.pre_readout_rmsnorm = bool(getattr(tgt_attn_only_model, "pre_readout_rmsnorm", True))
                m_fresh.decoder.weight.copy_(tgt_attn_only_model.decoder.weight.detach().float())
                m_fresh.decoder.bias.copy_(tgt_attn_only_model.decoder.bias.detach().float())
                for sw in m_fresh.contact_switches:
                    sw.down_proj.weight.zero_()

        # Arm 5: Few-Shot Calibration Curve (0, 5, 50)
        few_shot_curve: dict[str, dict[str, float]] = {
            "teleported": {},
            "cross_lora": {},
            "random_orth": {},
            "fresh_zero_init": {},
        }
        arm_models = {
            "teleported": (m_tele, tele_lmax),
            "cross_lora": (best_cl_model, best_cl_lmax),
            "random_orth": (m_rand, rand_lmax),
            "fresh_zero_init": (m_fresh, _eval_model(m_fresh)[1]),
        }
        for arm_name, (base_m, step0_val) in arm_models.items():
            for n_steps in few_shot_steps:
                sk = str(int(n_steps))
                if int(n_steps) == 0:
                    few_shot_curve[arm_name][sk] = float(step0_val)
                else:
                    ft_m = _few_shot_finetune_cartridge(
                        base_m,
                        task,
                        steps=int(n_steps),
                        length=min(eval_lengths),
                        batch_size=min(batch_size, 32),
                        lr=few_shot_lr,
                        device=dev,
                        seed=derive_seed(f"exp17c_fs::{pair_id}::{direction}::{proto}::{arm_name}::{n_steps}"),
                    )
                    _, ft_lmax = _eval_model(ft_m)
                    few_shot_curve[arm_name][sk] = float(ft_lmax)
                    del ft_m

        rel_vs_attn = float((attn_only_lmax - tele_lmax) / max(attn_only_lmax, 1e-12))
        rel_vs_cl = float((best_cl_lmax - tele_lmax) / max(best_cl_lmax, 1e-12))
        rel_vs_rand = float((rand_lmax - tele_lmax) / max(rand_lmax, 1e-12))

        stage0c_pass = bool(
            rel_vs_attn >= 0.10
            and rel_vs_cl >= 0.20
            and rel_vs_rand >= 0.20
            and gate_sel > 5.0
        )

        rec: CartridgeTeleportResult = CartridgeTeleportResult(
            pair_id=pair_id,
            direction=direction,
            protocol=proto,
            task=task_id,
            d_src=d_src,
            d_tgt=d_tgt,
            target_attn_only_l64=float(attn_only_lmax),
            teleported_l64=float(tele_lmax),
            cross_lora_l64=float(best_cl_lmax),
            random_orth_l64=float(rand_lmax),
            native_ceiling_l64=None if native_ceiling_l64 is None else float(native_ceiling_l64),
            teleported_gate_selectivity=float(gate_sel),
            rel_gain_vs_attn_only=rel_vs_attn,
            rel_gain_vs_cross_lora=rel_vs_cl,
            rel_gain_vs_rand=rel_vs_rand,
            few_shot_curve=few_shot_curve,
            stage0c_pass=stage0c_pass,
        )
        # Attach extra diagnostic metadata cleanly
        rec["eval_lengths"] = list(eval_lengths)  # type: ignore[typeddict-unknown-key]
        rec["attn_only_by_len"] = attn_only_by_len  # type: ignore[typeddict-unknown-key]
        rec["teleported_by_len"] = tele_by_len  # type: ignore[typeddict-unknown-key]
        rec["cross_lora_by_rank"] = cl_results_by_rank  # type: ignore[typeddict-unknown-key]
        rec["cross_lora_best_rank"] = best_cl_rank  # type: ignore[typeddict-unknown-key]
        rec["gate_selectivity_details"] = gate_sel_dict  # type: ignore[typeddict-unknown-key]
        out_by_proto[proto] = rec

    return out_by_proto


# ---------------------------------------------------------------------------
# Section 5: 2-Head Weight-Space Verification (Feynman v2 <-> ar_assoc_d512)
# ---------------------------------------------------------------------------

def _extract_head_kv_subspaces_and_ops(
    model: nn.Module,
    head_specs: Sequence[tuple[int, int]],
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Extract rank-filtered fp64 ``(K_basis, V_basis, M_QK_sum, M_OV_sum)`` for ``head_specs``.

    Folds pre-attention RMSNorm weight ``gamma`` into ``W_Q, W_K, W_V``.
    """
    layers = _extract_layers(model)
    k_cols: list[Tensor] = []
    v_cols: list[Tensor] = []
    d_model: int | None = None
    M_qk_sum: Tensor | None = None
    M_ov_sum: Tensor | None = None

    # Cache per-layer extracted weights
    layer_cache: dict[int, tuple[Tensor, Tensor, Tensor, Tensor, Tensor, int, int, int]] = {}
    for li, hi in head_specs:
        if li not in layer_cache:
            layer_cache[li] = _extract_layer_qkvo_and_norm_f64(layers[li])
        Wq, Wk, Wv, Wo, gamma, n_heads, n_kv_heads, head_dim = layer_cache[li]
        d_m = int(Wq.shape[1])
        d_model = d_m
        group_size = max(1, n_heads // n_kv_heads)
        kv_hi = hi // group_size

        wq_h = Wq[hi * head_dim : (hi + 1) * head_dim, :] * gamma.unsqueeze(0)          # [d_h, d]
        wk_h = Wk[kv_hi * head_dim : (kv_hi + 1) * head_dim, :] * gamma.unsqueeze(0)    # [d_h, d]
        wv_h = Wv[kv_hi * head_dim : (kv_hi + 1) * head_dim, :] * gamma.unsqueeze(0)    # [d_h, d]
        wo_h = Wo[:, hi * head_dim : (hi + 1) * head_dim]                               # [d, d_h]

        k_cols.append(wq_h.T)
        k_cols.append(wk_h.T)
        v_cols.append(wv_h.T)
        v_cols.append(wo_h)

        m_qk = wq_h.T @ wk_h  # [d, d]
        m_ov = wo_h @ wv_h    # [d, d]
        M_qk_sum = m_qk if M_qk_sum is None else (M_qk_sum + m_qk)
        M_ov_sum = m_ov if M_ov_sum is None else (M_ov_sum + m_ov)

    # Infer dtype-aware SVD rank tolerance so bf16/fp32 roundoff noise in duplicated
    # slots (e.g. Feynman v2's 6 induction heads sharing S_KEY/S_LAG1) never leaks into K/V bases!
    src_dtypes = {p.dtype for p in model.parameters()}
    if torch.bfloat16 in src_dtypes or torch.float16 in src_dtypes:
        rel_tol = 2e-2
    elif torch.float32 in src_dtypes:
        rel_tol = 1e-4
    else:
        rel_tol = 1e-8

    assert d_model is not None and M_qk_sum is not None and M_ov_sum is not None
    K_basis = _orthonormal_basis_svd_f64(torch.cat(k_cols, dim=1), rel_tol=rel_tol)
    V_basis = _orthonormal_basis_svd_f64(torch.cat(v_cols, dim=1), rel_tol=rel_tol)
    return K_basis, V_basis, M_qk_sum, M_ov_sum


def _select_top_induction_heads(
    ar_model: nn.Module,
    *,
    ar_probe_scores: Mapping[str, Any] | None = None,
    top_k: int = 2,
    device: torch.device | str = "cpu",
) -> list[tuple[int, int]]:
    """Select top-``top_k`` induction heads ``[(layer, head), ...]`` from ``ar_model``."""
    if ar_probe_scores is not None and "induction" in ar_probe_scores:
        ind = ar_probe_scores["induction"]
        scored = [
            (float(ind[li][hi]), li, hi)
            for li in range(len(ind))
            for hi in range(len(ind[li]))
        ]
        scored.sort(key=lambda x: x[0], reverse=True)
        return [(li, hi) for _, li, hi in scored[:top_k]]

    if isinstance(ar_model, TinyCompilerLM):
        max_len = int(ar_model.cfg.max_seq_len)
        v_eff = int(ar_model.cfg.vocab_size) - 1
        cand_lens = [P for P in (17, 31, 47) if 2 * P <= max_len and P <= v_eff]
        if not cand_lens:
            cand_lens = [max(3, min(max_len // 2, v_eff))]
        try:
            probe_dev = next(ar_model.parameters()).device
        except StopIteration:
            probe_dev = torch.device(device)
        probe = probe_per_head_circuit_scores(
            ar_model, device=probe_dev, repeat_lens=cand_lens, batch_size=8
        )
        return _select_top_induction_heads(ar_model, ar_probe_scores=probe, top_k=top_k)

    # Weight-energy fallback for FrozenCompilerSlice / synthetic conjugated Feynman targets
    layers = _extract_layers(ar_model)
    scored_w: list[tuple[float, int, int]] = []
    start_l = 1 if len(layers) > 1 else 0
    for li in range(start_l, len(layers)):
        Wq, Wk, Wv, Wo, gamma, n_heads, n_kv_heads, head_dim = _extract_layer_qkvo_and_norm_f64(layers[li])
        gs = max(1, n_heads // n_kv_heads)
        for hi in range(n_heads):
            kv_hi = hi // gs
            wq_h = Wq[hi * head_dim : (hi + 1) * head_dim, :] * gamma.unsqueeze(0)
            wk_h = Wk[kv_hi * head_dim : (kv_hi + 1) * head_dim, :] * gamma.unsqueeze(0)
            score = float(torch.linalg.norm(wq_h.T @ wk_h).item())
            scored_w.append((score, li, hi))
    scored_w.sort(key=lambda x: x[0], reverse=True)
    return [(li, hi) for _, li, hi in scored_w[:top_k]]


def verify_feynman_ar_weight_space_alignment(
    feynman_op: FeynmanV2Operator,
    ar_model: nn.Module,
    test_tone_gauge: Mapping[str, Any] | Tensor,
    *,
    feynman_ind_heads: Sequence[tuple[int, int]] | None = None,
    ar_ind_heads: Sequence[tuple[int, int]] | None = None,
    ar_probe_scores: Mapping[str, Any] | None = None,
    ar_top_k_heads: int = 2,
    n_haar_draws: int = 50,
    seed: int = 17200,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """2-Head Weight-Space Theoretical Verification (``Feynman v2 <-> ar_assoc_d512``).

    Measures exact fp64 Grassmannian ``mean cos^2 theta`` of the key subspace ``K``
    and value subspace ``V`` plus operator conjugation cosines for ``M_QK`` and ``M_OV``
    under ``R_TT`` vs. ``n_haar_draws=50`` Mezzadri Haar random partial isometries ``R_rand``.
    """
    R_tt = (
        test_tone_gauge.detach().to(dtype=torch.float64, device="cpu")
        if isinstance(test_tone_gauge, Tensor)
        else test_tone_gauge["R"].detach().to(dtype=torch.float64, device="cpu")
    )
    _check_finite(R_tt, "R_tt")
    d_feyn, d_ar = int(R_tt.shape[0]), int(R_tt.shape[1])

    if feynman_ind_heads is None:
        # Layer 1 H0..H5 are Feynman v2's exact Schur-isotropic induction heads (Q=S_KEY, K=S_LAG1, V=S_VAL, O=S_L1)
        feynman_ind_heads = [(1, hi) for hi in range(min(6, feynman_op.n_heads))]
    if ar_ind_heads is None:
        ar_ind_heads = _select_top_induction_heads(
            ar_model, ar_probe_scores=ar_probe_scores, top_k=ar_top_k_heads, device=device
        )

    K_feyn, V_feyn, M_qk_feyn, M_ov_feyn = _extract_head_kv_subspaces_and_ops(feynman_op, feynman_ind_heads)
    K_ar, V_ar, M_qk_ar, M_ov_ar = _extract_head_kv_subspaces_and_ops(ar_model, ar_ind_heads)

    def _score_under_R(R: Tensor) -> tuple[float, float, float, float]:
        # Transport subspaces: R^T @ K_feyn in R^{d_ar x r_k}
        Kf_rot = _orthonormal_basis_svd_f64(R.T @ K_feyn)
        Vf_rot = _orthonormal_basis_svd_f64(R.T @ V_feyn)
        k_cos2 = (
            float((torch.linalg.svdvals(Kf_rot.T @ K_ar).clamp(0.0, 1.0) ** 2).mean().item())
            if Kf_rot.shape[1] > 0 and K_ar.shape[1] > 0
            else 0.0
        )
        v_cos2 = (
            float((torch.linalg.svdvals(Vf_rot.T @ V_ar).clamp(0.0, 1.0) ** 2).mean().item())
            if Vf_rot.shape[1] > 0 and V_ar.shape[1] > 0
            else 0.0
        )

        # Operator conjugation cosines: R^T M_feyn R vs M_ar
        Mqk_rot = R.T @ M_qk_feyn @ R
        Mov_rot = R.T @ M_ov_feyn @ R
        qk_denom = float(torch.linalg.norm(Mqk_rot).item() * torch.linalg.norm(M_qk_ar).item())
        ov_denom = float(torch.linalg.norm(Mov_rot).item() * torch.linalg.norm(M_ov_ar).item())
        qk_cos = float((Mqk_rot * M_qk_ar).sum().item() / qk_denom) if qk_denom > 1e-15 else 0.0
        ov_cos = float((Mov_rot * M_ov_ar).sum().item() / ov_denom) if ov_denom > 1e-15 else 0.0
        return k_cos2, v_cos2, qk_cos, ov_cos

    k_cos2, v_cos2, qk_cos, ov_cos = _score_under_R(R_tt)

    null_k, null_v, null_qk, null_ov = [], [], [], []
    for di in range(int(n_haar_draws)):
        Qr = _haar_partial_isometry_f64(d_feyn, d_ar, seed=int(seed) + 1013 * di)
        nk, nv, nqk, nov = _score_under_R(Qr)
        null_k.append(nk)
        null_v.append(nv)
        null_qk.append(nqk)
        null_ov.append(nov)

    def _stats(val: float, null_list: list[float]) -> dict[str, float]:
        arr = np.asarray(null_list, dtype=np.float64)
        mean = float(np.mean(arr))
        std = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
        z = float((val - mean) / max(std, 1e-12))
        return {"value": float(val), "haar_mean": mean, "haar_std": std, "z_score": z}

    k_st = _stats(k_cos2, null_k)
    v_st = _stats(v_cos2, null_v)
    qk_st = _stats(qk_cos, null_qk)
    ov_st = _stats(ov_cos, null_ov)

    passed = bool(max(k_st["z_score"], v_st["z_score"]) > 5.0)
    return {
        "d_feynman": d_feyn,
        "d_ar": d_ar,
        "feynman_ind_heads": [list(x) for x in feynman_ind_heads],
        "ar_ind_heads": [list(x) for x in ar_ind_heads],
        "k_rank_feyn": int(K_feyn.shape[1]),
        "v_rank_feyn": int(V_feyn.shape[1]),
        "k_rank_ar": int(K_ar.shape[1]),
        "v_rank_ar": int(V_ar.shape[1]),
        "n_haar_draws": int(n_haar_draws),
        "K_mean_cos2": k_st["value"],
        "K_haar_mean": k_st["haar_mean"],
        "K_haar_std": k_st["haar_std"],
        "K_z_score": k_st["z_score"],
        "V_mean_cos2": v_st["value"],
        "V_haar_mean": v_st["haar_mean"],
        "V_haar_std": v_st["haar_std"],
        "V_z_score": v_st["z_score"],
        "qk_op_cos": qk_st["value"],
        "qk_op_haar_mean": qk_st["haar_mean"],
        "qk_op_haar_std": qk_st["haar_std"],
        "qk_op_z_score": qk_st["z_score"],
        "ov_op_cos": ov_st["value"],
        "ov_op_haar_mean": ov_st["haar_mean"],
        "ov_op_haar_std": ov_st["haar_std"],
        "ov_op_z_score": ov_st["z_score"],
        "stage0c_kv_pass": passed,
    }


# ---------------------------------------------------------------------------
# Section 6: End-to-End 17C.1 Showdown Orchestrator
# ---------------------------------------------------------------------------

@torch.no_grad()
def _fit_midpoint_and_entry_test_tone_gauges(
    model_a: nn.Module,
    model_b: nn.Module,
    test_tone_tasks: Mapping[str, Any],
    *,
    split_a: int,
    split_b: int,
    n_cal: int = 64,
    cal_length: int = 16,
    device: torch.device | str = "cpu",
    batch_size: int = 32,
    scale_mode: str = "ols",
    seed: int = 17042,
    max_svd_vecs: int = 256,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fit exact fp64 Procrustes gauges at BOTH midpoint ``(split_a <-> split_b)`` and
    entry ``(0 <-> 0)`` on paired continuous test tones (safe for ``split_a != split_b``!).
    """
    dev = torch.device(device)
    was_ta, was_tb = model_a.training, model_b.training
    model_a.eval()
    model_b.eval()
    ent_a, ent_b, mid_a, mid_b = [], [], [], []
    try:
        for tk, task in test_tone_tasks.items():
            for bi in range(max(1, math.ceil(n_cal / batch_size))):
                cur_bs = min(batch_size, n_cal - bi * batch_size)
                if cur_bs <= 0:
                    break
                b_seed = derive_seed(f"exp17c_tt_gauge::{seed}::{tk}::{cal_length}::{bi}")
                batch = task.sample(batch_size=cur_bs, length=cal_length, seed=b_seed)
                x_dev = batch.inputs.to(dev)
                st_a = _capture_entry_and_layer_exits(
                    model_a, x_dev, task_name=tk if isinstance(model_a, MultiTaskLinearTransferModel) else None
                )
                st_b = _capture_entry_and_layer_exits(
                    model_b, x_dev, task_name=tk if isinstance(model_b, MultiTaskLinearTransferModel) else None
                )
                ent_a.append(st_a[0].reshape(-1, st_a[0].shape[-1]))
                ent_b.append(st_b[0].reshape(-1, st_b[0].shape[-1]))
                mid_a.append(st_a[split_a].reshape(-1, st_a[split_a].shape[-1]))
                mid_b.append(st_b[split_b].reshape(-1, st_b[split_b].shape[-1]))
    finally:
        if was_ta:
            model_a.train()
        if was_tb:
            model_b.train()

    g_mid = fit_exact_procrustes_gauge(
        torch.cat(mid_a, dim=0), torch.cat(mid_b, dim=0), scale_mode=scale_mode, max_svd_vecs=max_svd_vecs
    )
    g_entry = fit_exact_procrustes_gauge(
        torch.cat(ent_a, dim=0), torch.cat(ent_b, dim=0), scale_mode=scale_mode, max_svd_vecs=max_svd_vecs
    )
    return g_mid, g_entry


def run_gauge_showdown(
    pair_spec: Mapping[str, Any],
    *,
    model_a_full: nn.Module | str | Path,
    model_b_full: nn.Module | str | Path,
    slice_a_attn_only: nn.Module,
    slice_b_attn_only: nn.Module,
    tok_a: Any,
    tok_b: Any,
    physics_tasks: Mapping[str, Any],
    wikitext_path: str | Path | None = None,
    n_popqa_train: int = 2000,
    n_popqa_eval: int = 500,
    n_tt_cal: int = 64,
    n_phys_cal: int = 128,
    n_phys_test: int = 256,
    n_perm: int = 50,
    train_steps: int = 1200,
    device: torch.device | str = "cpu",
    compute_dtype: torch.dtype = torch.float32,
    dry: bool = False,
    seed: int = 17042,
) -> GaugeShowdownPairResult:
    """Execute the full 17C.1 Gauge Showdown on a single pair ``(A, B)``.

    Fits all candidate gauges at midpoint (``R_test_tone``, ``R_platos_key_intact``,
    ``R_platos_key_attn_only_slice``, ``R_platos_key_attn_only_full``) + ``R_rand``
    (plus Repeated-WikiText-2 variants when ``wikitext_path`` is provided), runs:
      - Active-subspace Grassmannian geometric overlap (``rho_k`` AND ``mean_cos2``),
      - Same-pair 2-seed stability control (``seed`` vs ``seed + 7777``),
      - 2x2 functional cross-eval (``C1a/C2/P2`` with ``n_perm=50`` true derangements
        + PopQA/WikiText-2 stitching),
      - Input-Locked ``R_PK`` physics control (ZERO SGD on ``W_in^B``, closed-form Ridge
        ``W_out^B``, eliminating ``O(r)`` ``W_in``-seed non-identifiability ``U_seed``!),
    and classifies the pre-registered outcome (VOID / A / B / C) alongside full
    ``U_seed``-invariant subspace & input-locked diagnostics.
    """
    dev = torch.device(device)
    pair_id = str(pair_spec["pair_id"])
    lo_a, hi_a = tuple(pair_spec["slice_a"])
    lo_b, hi_b = tuple(pair_spec["slice_b"])
    split_a = int(pair_spec.get("split_a", (hi_a - lo_a + 1) // 2))
    split_b = int(pair_spec.get("split_b", (hi_b - lo_b + 1) // 2))
    mid_a = lo_a + split_a - 1
    mid_b = lo_b + split_b - 1
    pre_rmsnorm_a = bool(pair_spec.get("pre_rmsnorm_a", False))
    pre_rmsnorm_b = bool(pair_spec.get("pre_rmsnorm_b", False))
    init_rms_a = pair_spec.get("init_rms_a", None)
    init_rms_b = pair_spec.get("init_rms_b", None)

    # 1. Fit R_test_tone on C1a + C2 (Attn-Only, ZERO English text, ZERO P2!)
    tt_tasks = {k: physics_tasks[k] for k in ("c1a", "c2") if k in physics_tasks}
    mt_steps = 12 if dry else int(train_steps)
    mt_bs = 8 if dry else 32
    mt_len = 8 if dry else 16
    cal_len = 8 if dry else 16
    test_len = 12 if dry else 64
    eff_n_tt_cal = 16 if dry else int(n_tt_cal)
    eff_n_phys_cal = 12 if dry else int(n_phys_cal)
    eff_n_phys_test = 16 if dry else int(n_phys_test)

    mt_a, _ = train_multitask_test_tone_model(
        slice_a_attn_only, tt_tasks, steps=mt_steps, batch_size=mt_bs, length=mt_len,
        pre_readout_rmsnorm=pre_rmsnorm_a, init_rms=init_rms_a,
        device=dev, seed=derive_seed(f"17c1_mta::{pair_id}::{seed}"),
    )
    mt_b, _ = train_multitask_test_tone_model(
        slice_b_attn_only, tt_tasks, steps=mt_steps, batch_size=mt_bs, length=mt_len,
        pre_readout_rmsnorm=pre_rmsnorm_b, init_rms=init_rms_b,
        device=dev, seed=derive_seed(f"17c1_mtb::{pair_id}::{seed}"),
    )
    g_test_tone, g_test_tone_entry = _fit_midpoint_and_entry_test_tone_gauges(
        mt_a, mt_b, tt_tasks,
        split_a=split_a, split_b=split_b,
        n_cal=eff_n_tt_cal, cal_length=cal_len,
        device=dev, batch_size=mt_bs, scale_mode="ols",
        seed=derive_seed(f"17c1_ttg::{pair_id}::{seed}"),
    )

    # 1b. Same-Pair 2-Seed Stability Control (distinct seed + 7777)
    seed_s2 = int(seed) + 7777
    mt_a_s2, last_losses_a_s2 = train_multitask_test_tone_model(
        slice_a_attn_only, tt_tasks, steps=mt_steps, batch_size=mt_bs, length=mt_len,
        pre_readout_rmsnorm=pre_rmsnorm_a, init_rms=init_rms_a,
        device=dev, seed=derive_seed(f"17c1_mta_s2::{pair_id}::{seed_s2}"),
    )
    mt_b_s2, last_losses_b_s2 = train_multitask_test_tone_model(
        slice_b_attn_only, tt_tasks, steps=mt_steps, batch_size=mt_bs, length=mt_len,
        pre_readout_rmsnorm=pre_rmsnorm_b, init_rms=init_rms_b,
        device=dev, seed=derive_seed(f"17c1_mtb_s2::{pair_id}::{seed_s2}"),
    )
    g_test_tone_s2, _ = _fit_midpoint_and_entry_test_tone_gauges(
        mt_a_s2, mt_b_s2, tt_tasks,
        split_a=split_a, split_b=split_b,
        n_cal=eff_n_tt_cal, cal_length=cal_len,
        device=dev, batch_size=mt_bs, scale_mode="ols",
        seed=derive_seed(f"17c1_ttg_s2::{pair_id}::{seed_s2}"),
    )

    # 2. Load PopQA train/eval prompts + optional Repeated WikiText-2
    pop_tr, pop_ev = load_popqa_factual_prompts(
        n_train=16 if dry else int(n_popqa_train),
        n_eval=12 if dry else int(n_popqa_eval),
        dry=dry,
        seed=derive_seed(f"17c1_popqa::{pair_id}::{seed}"),
    )

    wt_heldout: list[dict[str, Any]] | None = None
    wt_rep: list[dict[str, Any]] | None = None
    if wikitext_path is not None and Path(wikitext_path).is_file():
        all_wt = load_rosetta_passages(wikitext_path, n_passages=320)
        wt_cal_raw = all_wt[: (8 if dry else 256)]
        wt_heldout = all_wt[256 : (264 if dry else 320)]
        wt_rep = make_repeated_passages(wt_cal_raw, words=20 if dry else 60)

    # 3. Fit R_platos_key across all 3 MLP modes on PopQA (+ Repeated WikiText-2 if available)
    pk_gauges: dict[str, dict[str, Any]] = {}
    pk_entry_gauges: dict[str, dict[str, Any]] = {}
    pk_wt_gauges: dict[str, dict[str, Any]] = {}
    ext_bs = 8 if dry else 32
    pop_tr_intact_a: Tensor | None = None
    pop_tr_intact_b: Tensor | None = None
    wt_cal_intact_a: Tensor | None = None
    wt_cal_intact_b: Tensor | None = None

    for mode_key, mlp_mode in (
        ("R_platos_key_intact", "intact"),
        ("R_platos_key_attn_only_slice", "attn_only_slice"),
        ("R_platos_key_attn_only_full", "attn_only_full"),
    ):
        st_a = extract_midpoint_states_mode(
            model_a_full, lo_a, mid_a, hi_a, pop_tr, tok_a,
            mlp_mode=mlp_mode, device=dev, compute_dtype=compute_dtype, batch_size=ext_bs,
        )
        st_b = extract_midpoint_states_mode(
            model_b_full, lo_b, mid_b, hi_b, pop_tr, tok_b,
            mlp_mode=mlp_mode, device=dev, compute_dtype=compute_dtype, batch_size=ext_bs,
        )
        if mlp_mode == "intact":
            pop_tr_intact_a = st_a["last_mid"]
            pop_tr_intact_b = st_b["last_mid"]
        pk_gauges[mode_key] = fit_exact_procrustes_gauge(
            st_a["last_mid"], st_b["last_mid"], scale_mode="ols"
        )
        # Entry-site gauge (zero extra forward passes; attn_only_slice shares intact prefix before lo)
        if mlp_mode in ("intact", "attn_only_full") and "last_in" in st_a and "last_in" in st_b:
            pk_entry_gauges[f"{mode_key}_entry"] = fit_exact_procrustes_gauge(
                st_a["last_in"], st_b["last_in"], scale_mode="ols"
            )

        if wt_rep is not None and getattr(tok_a, "is_fast", False) and getattr(tok_b, "is_fast", False):
            try:
                idx_a, idx_b, _ = align_passages_across_tokenizers(
                    tok_a, tok_b, wt_rep,
                    warmup_tokens=4 if dry else 16,
                    min_char_end="split_char_idx",
                    min_aligned_per_passage=4 if dry else 20,
                )
            except RuntimeError as exc:
                if not dry:
                    raise
                print(f"[Exp17C dry] Skipping repeated WikiText-2 alignment ({mode_key}): {exc}", flush=True)
                idx_a, idx_b = [], []
            if idx_a and idx_b:
                wta = extract_midpoint_states_mode(
                    model_a_full, lo_a, mid_a, hi_a, wt_rep, tok_a,
                    mlp_mode=mlp_mode, device=dev, compute_dtype=compute_dtype, batch_size=ext_bs,
                )
                wtb = extract_midpoint_states_mode(
                    model_b_full, lo_b, mid_b, hi_b, wt_rep, tok_b,
                    mlp_mode=mlp_mode, device=dev, compute_dtype=compute_dtype, batch_size=ext_bs,
                )
                Ha_wt = gather_aligned_states(wta["mid"], idx_a)
                Hb_wt = gather_aligned_states(wtb["mid"], idx_b)
                if mlp_mode == "intact":
                    wt_cal_intact_a = Ha_wt
                    wt_cal_intact_b = Hb_wt
                pk_wt_gauges[f"{mode_key}_wikitext"] = fit_exact_procrustes_gauge(
                    Ha_wt, Hb_wt, scale_mode="ols"
                )

    # Build domain-matched R_rand controls:
    # - Physics R_rand anchored to Test-Tone gauge
    # - English R_rand anchored to Plato's Key Intact gauge
    pk_intact_g = pk_gauges["R_platos_key_intact"]
    g_rand_phys = build_random_orthogonal_gauges(
        {"n_layers": 1, "d_src": g_test_tone["d_src"], "d_tgt": g_test_tone["d_tgt"],
         "scale_mode": "ols", "entry_gauge": g_test_tone,
         "layers": [{"in_gauge": g_test_tone, "delta_gauge": g_test_tone}]},
        seed=derive_seed(f"17c1_rand_phys::{pair_id}::{seed}"),
    )["entry_gauge"]
    g_rand_eng = build_random_orthogonal_gauges(
        {"n_layers": 1, "d_src": pk_intact_g["d_src"], "d_tgt": pk_intact_g["d_tgt"],
         "scale_mode": "ols", "entry_gauge": pk_intact_g,
         "layers": [{"in_gauge": pk_intact_g, "delta_gauge": pk_intact_g}]},
        seed=derive_seed(f"17c1_rand_eng::{pair_id}::{seed}"),
    )["entry_gauge"]

    all_gauges_phys: dict[str, dict[str, Any]] = {
        "R_test_tone": g_test_tone,
        **pk_gauges,
        **pk_wt_gauges,
        "R_rand": g_rand_phys,
    }
    all_gauges_eng: dict[str, dict[str, Any]] = {
        "R_test_tone": g_test_tone,
        **pk_gauges,
        **pk_wt_gauges,
        "R_rand": g_rand_eng,
    }

    # 4. Active-Subspace Geometric Overlap (on BOTH Test-Tone basis and PopQA basis)
    ks_use = (8, 16, 32) if dry else (32, 64, 128, 256)
    n_haar = 10 if dry else 20
    geo_overlap: dict[str, Any] = {}
    tt_basis = g_test_tone["active_basis_src"]
    pk_basis = pk_intact_g["active_basis_src"]
    for pk_name, pk_g in pk_gauges.items():
        geo_overlap[f"R_test_tone_vs_{pk_name}"] = compute_gauge_geometric_overlap(
            g_test_tone["R"], pk_g["R"], active_basis_a=tt_basis,
            ks=ks_use, n_haar_draws=n_haar, seed=derive_seed(f"17c1_geo_tt::{pair_id}::{pk_name}"),
        )
        geo_overlap[f"R_test_tone_vs_{pk_name}_on_popqa_basis"] = compute_gauge_geometric_overlap(
            g_test_tone["R"], pk_g["R"], active_basis_a=pk_basis,
            ks=ks_use, n_haar_draws=n_haar, seed=derive_seed(f"17c1_geo_pk::{pair_id}::{pk_name}"),
        )
    geo_overlap["R_pk_intact_vs_R_pk_attn_only_slice"] = compute_gauge_geometric_overlap(
        pk_intact_g["R"],
        pk_gauges["R_platos_key_attn_only_slice"]["R"],
        active_basis_a=pk_basis,
        ks=ks_use,
        n_haar_draws=n_haar,
        seed=derive_seed(f"17c1_geo_int_ao_slice::{pair_id}"),
    )
    geo_overlap["R_pk_intact_vs_R_pk_attn_only_full"] = compute_gauge_geometric_overlap(
        pk_intact_g["R"],
        pk_gauges["R_platos_key_attn_only_full"]["R"],
        active_basis_a=pk_basis,
        ks=ks_use,
        n_haar_draws=n_haar,
        seed=derive_seed(f"17c1_geo_int_ao_full::{pair_id}"),
    )

    # 4b. Finalize Same-Pair 2-Seed Stability Control (overlap + cross-seed stitching)
    geo_s1_vs_s2 = compute_gauge_geometric_overlap(
        g_test_tone["R"],
        g_test_tone_s2["R"],
        active_basis_a=tt_basis,
        ks=ks_use,
        n_haar_draws=n_haar,
        seed=derive_seed(f"17c1_geo_s1_s2::{pair_id}::{seed_s2}"),
    )
    geo_s1_vs_s2_on_s2_basis = compute_gauge_geometric_overlap(
        g_test_tone["R"],
        g_test_tone_s2["R"],
        active_basis_a=g_test_tone_s2["active_basis_src"],
        ks=ks_use,
        n_haar_draws=n_haar,
        seed=derive_seed(f"17c1_geo_s1_s2_b2::{pair_id}::{seed_s2}"),
    )
    cross_seed_physics: dict[str, Any] = {}
    cross_seed_gauges = {
        "R_test_tone_s1": g_test_tone,
        "R_test_tone_s2": g_test_tone_s2,
        "R_rand": g_rand_phys,
    }
    for tk in ("c1a", "c2"):
        if tk not in tt_tasks:
            continue
        ma_s2_tk = mt_a_s2.as_single_task_linear_model(tk).to(dev)
        mb_s2_tk = mt_b_s2.as_single_task_linear_model(tk).to(dev)
        cross_seed_physics[tk] = evaluate_fixed_gauge_physics_stitch(
            ma_s2_tk, mb_s2_tk, cross_seed_gauges, tt_tasks[tk], split_a, split_b,
            cal_length=cal_len,
            test_length=test_len,
            n_cal=eff_n_phys_cal,
            n_test=eff_n_phys_test,
            n_perm=int(n_perm),
            device=dev,
            batch_size=mt_bs,
            perm_seed=derive_seed(f"17c1_xseed_perm::{pair_id}::{tk}::{seed_s2}"),
        )
    seed_stability: dict[str, Any] = {
        "seed_1": int(seed),
        "seed_2": int(seed_s2),
        "geometric_overlap": geo_s1_vs_s2,
        "geometric_overlap_on_s2_basis": geo_s1_vs_s2_on_s2_basis,
        "s2_train_last_losses": {
            "src": {k: float(v) for k, v in last_losses_a_s2.items()},
            "dst": {k: float(v) for k, v in last_losses_b_s2.items()},
        },
        "cross_seed_physics": cross_seed_physics,
    }

    # 5. Functional Target 1: Continuous Physics Stitching (C1a, C2, P2) with n_perm=50
    func_physics: dict[str, Any] = {}
    eff_init_rms_a = (
        _estimate_backbone_init_rms(slice_a_attn_only, device=dev)
        if init_rms_a is None
        else float(init_rms_a)
    )
    eff_init_rms_b = (
        _estimate_backbone_init_rms(slice_b_attn_only, device=dev)
        if init_rms_b is None
        else float(init_rms_b)
    )
    single_task_a: dict[str, LinearTransferModel] = {}
    single_task_b: dict[str, LinearTransferModel] = {}
    for tk, task in physics_tasks.items():
        if tk in tt_tasks:
            ma_tk = mt_a.as_single_task_linear_model(tk).to(dev)
            mb_tk = mt_b.as_single_task_linear_model(tk).to(dev)
            single_task_a[tk] = ma_tk
            single_task_b[tk] = mb_tk
        else:
            # Train a standalone linear transfer lens on P2 (never used in R_test_tone fit!)
            p_steps = 8 if dry else int(train_steps)
            ma_tk = LinearTransferModel(
                slice_a_attn_only, task.input_dim, task.output_dim,
                stats_matcher=ScalarRMSMatcher(eff_init_rms_a),
                loss_kind=str(getattr(task, "loss_kind", "mse")),
                pre_readout_rmsnorm=pre_rmsnorm_a,
                init_seed=derive_seed(f"17c1_p2a::{pair_id}::{tk}"),
            ).to(dev)
            mb_tk = LinearTransferModel(
                slice_b_attn_only, task.input_dim, task.output_dim,
                stats_matcher=ScalarRMSMatcher(eff_init_rms_b),
                loss_kind=str(getattr(task, "loss_kind", "mse")),
                pre_readout_rmsnorm=pre_rmsnorm_b,
                init_seed=derive_seed(f"17c1_p2b::{pair_id}::{tk}"),
            ).to(dev)
            cfg_tr = TrainConfig(
                seed=derive_seed(f"17c1_p2tr::{pair_id}::{tk}"),
                total_steps=p_steps,
                batch_size=mt_bs,
                lr=1e-3,
                warmup_steps=max(1, p_steps // 10),
                train_min_len=cal_len,
                train_max_len=cal_len,
                eval_lengths=(cal_len,) if dry else (16, 64),
                eval_every=max(p_steps, 1),
                eval_samples_per_length=16 if dry else 128,
                eval_batch_size=mt_bs,
                loss_kind=str(getattr(task, "loss_kind", "mse")),
            )
            train_transfer(ma_tk, task, cfg_tr, device=dev, verbose=False)
            train_transfer(mb_tk, task, cfg_tr, device=dev, verbose=False)

        func_physics[tk] = evaluate_fixed_gauge_physics_stitch(
            ma_tk, mb_tk, all_gauges_phys, task, split_a, split_b,
            cal_length=cal_len,
            test_length=test_len,
            n_cal=eff_n_phys_cal,
            n_test=eff_n_phys_test,
            n_perm=int(n_perm),
            device=dev,
            batch_size=mt_bs,
            perm_seed=derive_seed(f"17c1_perm::{pair_id}::{tk}::{seed}"),
        )

    # 5b. Input-Locked R_PK Physics Control (ZERO SGD on W_in^B -> eliminates U_seed completely!)
    il_candidate_gauges: dict[str, dict[str, Any]] = {
        "R_test_tone": g_test_tone,
        **pk_gauges,
        **pk_wt_gauges,
        "R_test_tone_entry": g_test_tone_entry,
        **pk_entry_gauges,
    }
    input_locked_physics: dict[str, Any] = {}
    for tk in ("c1a", "c2"):
        if tk not in single_task_a:
            continue
        input_locked_physics[tk] = evaluate_input_locked_gauge_physics(
            single_task_a[tk],
            slice_b_attn_only,
            il_candidate_gauges,
            tt_tasks[tk],
            native_model_b=single_task_b[tk],
            cal_length=cal_len,
            test_length=test_len,
            n_cal=eff_n_phys_cal,
            n_test=eff_n_phys_test,
            val_frac=0.25,
            alphas=(1e-2, 1e-1, 1.0, 10.0, 100.0),
            n_rand_draws=5,
            pre_readout_rmsnorm=pre_rmsnorm_b,
            device=dev,
            batch_size=mt_bs,
            seed=derive_seed(f"17c1_ilock::{pair_id}::{tk}::{seed}"),
        )

    # 6. Functional Target 2: English Factual Stitching (PopQA + WikiText-2)
    pre_a_ev = extract_midpoint_states_mode(
        model_a_full, 0, mid_a, mid_a, pop_ev, tok_a,
        mlp_mode="intact", device=dev, compute_dtype=compute_dtype, batch_size=ext_bs,
    )
    pre_b_ev = extract_midpoint_states_mode(
        model_b_full, 0, mid_b, mid_b, pop_ev, tok_b,
        mlp_mode="intact", device=dev, compute_dtype=compute_dtype, batch_size=ext_bs,
    )
    pre_wt_a = (
        extract_midpoint_states_mode(
            model_a_full, 0, mid_a, mid_a, wt_heldout, tok_a,
            mlp_mode="intact", device=dev, compute_dtype=compute_dtype, batch_size=ext_bs,
        )
        if wt_heldout
        else None
    )
    pre_wt_b = (
        extract_midpoint_states_mode(
            model_b_full, 0, mid_b, mid_b, wt_heldout, tok_b,
            mlp_mode="intact", device=dev, compute_dtype=compute_dtype, batch_size=ext_bs,
        )
        if wt_heldout
        else None
    )

    func_english = evaluate_english_factual_stitch_multi(
        model_a_full,
        model_b_full,
        all_gauges_eng,
        pop_ev,
        tok_a,
        tok_b,
        mid_a,
        mid_b,
        device=dev,
        wikitext_passages=wt_heldout,
        compute_dtype=compute_dtype,
        batch_size=ext_bs,
        precomputed_a=pre_a_ev,
        precomputed_b=pre_b_ev,
        precomputed_wt_a=pre_wt_a,
        precomputed_wt_b=pre_wt_b,
        cal_h_a=pop_tr_intact_a,
        cal_h_b=pop_tr_intact_b,
        wt_cal_h_a=wt_cal_intact_a,
        wt_cal_h_b=wt_cal_intact_b,
        n_rand_null_draws=3 if dry else 8,
        rand_null_ref_gauge=pk_intact_g,
        seed=derive_seed(f"17c1_eng_null::{pair_id}::{seed}"),
    )

    void_ok, outcome, outcome_diag = classify_showdown_outcome(
        functional_physics=func_physics,
        functional_english=func_english,
        geometric_overlap=geo_overlap,
        input_locked_physics=input_locked_physics,
        seed_stability=seed_stability,
        return_diagnostics=True,
    )
    print(
        f"[Exp17C.1 Showdown:{pair_id}] outcome={outcome} (void_ok={void_ok}) | "
        f"rho64={outcome_diag['best_ao_rho_64']:.3f}(z={outcome_diag['best_ao_rho_64_z']:.1f}) | "
        f"cos2_64_z={outcome_diag['best_ao_mean_cos2_64_z']:.1f} "
        f"(intact_z={outcome_diag['intact_mean_cos2_64_z']:.1f}) | "
        f"input_locked={outcome_diag['input_locked_verdict']} | "
        f"subspace={outcome_diag['subspace_verdict']}",
        flush=True,
    )

    pair_result: GaugeShowdownPairResult = GaugeShowdownPairResult(
        pair_id=pair_id,
        src_model=str(pair_spec["src_model"]),
        tgt_model=str(pair_spec["tgt_model"]),
        d_src=int(g_test_tone["d_src"]),
        d_tgt=int(g_test_tone["d_tgt"]),
        geometric_overlap=geo_overlap,
        functional_physics=func_physics,
        functional_english=func_english,
        void_check_passed=bool(void_ok),
        outcome=outcome,  # type: ignore[typeddict-item]
    )
    pair_result["seed_stability"] = seed_stability          # type: ignore[typeddict-unknown-key]
    pair_result["input_locked_physics"] = input_locked_physics  # type: ignore[typeddict-unknown-key]
    pair_result["outcome_diagnostics"] = outcome_diag       # type: ignore[typeddict-unknown-key]
    return pair_result
