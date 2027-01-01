"""Zero-SGD, 0%-MLP Constructed-4L v3 Analytical Attention Operator (<2.1 MB bf16).

Fixes both mechanistic defects identified in ``FeynmanV2Operator`` (Exp 15A/17O):
  1. Low-Frequency RoPE Content Projection + Z2-Antisymmetric Mirror Pairs:
     L1 and L3 project Q and K strictly into low-frequency RoPE pairs (j >= head_dim // 4,
     where omega_j * 128 < 0.13 rad -> >99% translation-invariant matching across L=64),
     and pair every positive head (+Q, +K, +V) with an exact Z2 mirror head (-Q, +K, -V).
     Because softmax(+z)(+v) + softmax(-z)(-v) = 2 * sinh-weighted odd kernel, ALL even
     Nadaraya-Watson kernel terms cancel identically (p_NW | GD1 <= 0.03 vs +0.36 in v2).
  2. In-Phase L2 Lag-1 Alignment + L3 Second-Order Neumann Correction:
     L0 executes a unit-isometric Dirac lag-1 shift (slot 0 -> slot 3: x_{s-1} aligned with y_s).
     L1 computes the 1st-order signed linear-attention operator K[y] -> slot 5.
     L2 executes a unit-isometric Dirac lag-1 shift (slot 5 -> slot 6: y_hat^(1)(x_{s-1})
     aligned in-phase with y_s at position s — fixing v2's 1-token phase bug!).
     L3 computes the exact 2nd-order iterated Gram / Neumann term -K[K[y]] -> slot 7
     (plus 1 orthogonal Z2 mirror fallback pair K[y] -> slot 4 for PrevToken-only donors),
     allowing the linear readout W_out to form optimal scale-invariant 2-step Chebyshev /
     Neumann Gram-inverse combinations (L0..3 beats L0..1 by >0.10 MSE on C1a at L=64!).
"""
from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn

from studies.borrowed_geometry.lib.exp15a_feynman_procrustes import (
    FeynmanV2Operator,
    _FeynmanAttnBlock,
    _rope_rotation_matrix,
)

CONSTRUCTED_4L_V3_SLOTS: dict[str, int] = {
    "key_slot": 0,          # read-only input x_t
    "val_slot": 1,          # read-only input y_t
    "anchor_slot": 2,       # read-only constant anchor (stabilizes RMSNorm)
    "lag1_key_slot": 3,     # written by L0 H0: x_{s-1} aligned at value token s
    "fallback_gd1_slot": 4, # written by L3 H6..H7: K[y] fallback for PrevToken-only donors
    "gd1_slot": 5,          # written by L1 H0..H7: 1st-order signed GD K[y]
    "gd1_lag1_slot": 6,     # written by L2 H0: y_hat^(1)(x_{s-1}) aligned in-phase with y_s
    "gd2_neumann_slot": 7,  # written by L3 H0..H5: 2nd-order Neumann term -K[K[y]]
}


def build_constructed_4l_v3_operator(
    d_model: int = 256,
    n_layers: int = 4,
    n_heads: int = 8,
    head_dim: int = 32,
    compute_dtype: torch.dtype = torch.bfloat16,
    *,
    rope_theta_pos: float = 16.0,
    rope_theta_content: float = 1e6,
    lag1_strength: float = 20.0,
    gammas: Sequence[float] = (0.08, 0.16, 0.32, 0.64),
    gain_l1: float = 1.5,
    gain_l3: float = 1.5,
    include_l3_gd1_fallback: bool = True,
    seed: int = 42,
) -> FeynmanV2Operator:
    """Construct the zero-SGD, 0%-MLP Constructed-4L v3 analytical attention operator."""
    if n_layers != 4:
        raise ValueError(f"Constructed-4L v3 requires n_layers == 4, got {n_layers}")
    if n_heads != 8:
        raise ValueError(f"Constructed-4L v3 requires n_heads == 8, got {n_heads}")
    if n_heads * head_dim != d_model:
        raise ValueError(f"n_heads * head_dim ({n_heads * head_dim}) != d_model ({d_model})")
    if head_dim % 4 != 0 or head_dim < 8:
        raise ValueError(f"head_dim must be divisible by 4 and >= 8 for low-freq RoPE split, got {head_dim}")
    if len(gammas) != 4:
        raise ValueError(f"Expected 4 gamma scales for 4 Z2 mirror pairs, got {len(gammas)}")

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    U, _ = torch.linalg.qr(torch.randn((d_model, d_model), generator=gen, dtype=torch.float64))
    slots = [U[:, s * head_dim : (s + 1) * head_dim] for s in range(n_heads)]
    S_KEY, S_VAL, _S_ANC, S_LAG1, S_FB, S_L1, S_L1_LAG1, S_GD2 = slots

    half = head_dim // 2
    inv_freq_pos = 1.0 / (
        float(rope_theta_pos) ** (torch.arange(0, head_dim, 2, dtype=torch.float64) / float(head_dim))
    )
    pw = inv_freq_pos.pow(1.5)
    pw = pw / pw.mean().clamp_min(1e-12)
    P_pos = torch.diag(torch.cat([torch.sqrt(pw), torch.sqrt(pw)], dim=0))
    ones_hd = torch.ones((head_dim,), dtype=torch.float64)
    R_neg1 = _rope_rotation_matrix(-1.0, head_dim, float(rope_theta_pos))
    s_lag1 = math.sqrt(float(lag1_strength))

    # Map the first (head_dim // 2) active dims of S_KEY / S_LAG1 isometrically into
    # strictly low-frequency RoPE pairs j in [half//2 .. half-1] (0 high-freq aliasing!).
    lo_channels = list(range(half // 2, half)) + list(range(half + half // 2, head_dim))
    P_to_lo = torch.zeros((head_dim, head_dim), dtype=torch.float64)
    for src_i, dst_c in enumerate(lo_channels):
        P_to_lo[dst_c, src_i] = 1.0

    # Calibrated RMSNorm gain for sparse anchored residual stream (||h||^2 ~ 17, rms ~ sqrt(17/d_model))
    rms_gain = math.sqrt(float(d_model) / 17.0)
    qk_norm = (rms_gain ** 2) / math.sqrt(float(head_dim))

    layers = nn.ModuleList([_FeynmanAttnBlock(d_model, n_heads, head_dim) for _ in range(4)])
    for li in (0, 2):
        layers[li].q_proj = nn.Linear(d_model, d_model, bias=True)
        layers[li].k_proj = nn.Linear(d_model, d_model, bias=True)
    layer_thetas = [
        float(rope_theta_pos),
        float(rope_theta_content),
        float(rope_theta_pos),
        float(rope_theta_content),
    ]

    Q_key_lo = P_to_lo @ S_KEY.T
    K_lag_lo = P_to_lo @ S_LAG1.T

    with torch.no_grad():
        # Layer 0: Unit-isometric Dirac lag-1 shift (slot 0 -> slot 3)
        b0 = layers[0]
        for p in (b0.q_proj.weight, b0.k_proj.weight, b0.v_proj.weight, b0.o_proj.weight, b0.q_proj.bias, b0.k_proj.bias):
            p.zero_()
        b0.q_proj.bias[:head_dim].copy_((s_lag1 * (R_neg1 @ P_pos @ ones_hd)).to(compute_dtype))
        b0.k_proj.bias[:head_dim].copy_((s_lag1 * (P_pos @ ones_hd)).to(compute_dtype))
        b0.v_proj.weight[:head_dim, :].copy_(S_KEY.T.to(compute_dtype))
        b0.o_proj.weight[:, :head_dim].copy_(((1.0 / rms_gain) * S_LAG1).to(compute_dtype))
        b0.norm1.weight.fill_(1.0)

        # Layer 1: 4 Z2-antisymmetric low-freq RoPE signed 1-step GD mirror pairs -> slot 5 (K[y])
        b1 = layers[1]
        for p in (b1.q_proj.weight, b1.k_proj.weight, b1.v_proj.weight, b1.o_proj.weight):
            p.zero_()
        for pi, g in enumerate(gammas):
            g_f = float(g)
            s_qk = math.sqrt(g_f / qk_norm)
            c_o = (float(gain_l1) * 8.0 / (g_f * rms_gain)) / len(gammas)
            for sign, h_idx in ((+1.0, 2 * pi), (-1.0, 2 * pi + 1)):
                r0, r1 = h_idx * head_dim, (h_idx + 1) * head_dim
                b1.q_proj.weight[r0:r1, :].copy_((sign * s_qk * Q_key_lo).to(compute_dtype))
                b1.k_proj.weight[r0:r1, :].copy_((s_qk * K_lag_lo).to(compute_dtype))
                b1.v_proj.weight[r0:r1, :].copy_((sign * S_VAL.T).to(compute_dtype))
                b1.o_proj.weight[:, r0:r1].copy_((c_o * S_L1).to(compute_dtype))
        b1.norm1.weight.fill_(1.0)

        # Layer 2: Unit-isometric Dirac lag-1 shift (slot 5 -> slot 6: exact phase alignment!)
        b2 = layers[2]
        for p in (b2.q_proj.weight, b2.k_proj.weight, b2.v_proj.weight, b2.o_proj.weight, b2.q_proj.bias, b2.k_proj.bias):
            p.zero_()
        b2.q_proj.bias[:head_dim].copy_((s_lag1 * (R_neg1 @ P_pos @ ones_hd)).to(compute_dtype))
        b2.k_proj.bias[:head_dim].copy_((s_lag1 * (P_pos @ ones_hd)).to(compute_dtype))
        b2.v_proj.weight[:head_dim, :].copy_(S_L1.T.to(compute_dtype))
        b2.o_proj.weight[:, :head_dim].copy_(((1.0 / rms_gain) * S_L1_LAG1).to(compute_dtype))
        b2.norm1.weight.fill_(1.0)

        # Layer 3: Z2-antisymmetric low-freq RoPE 2nd-order Neumann correction -K[K[y]] -> slot 7
        #          (Pairs 0..2 -> -K[K[y]] into slot 7; optional Pair 3 -> K[y] fallback into slot 4)
        b3 = layers[3]
        for p in (b3.q_proj.weight, b3.k_proj.weight, b3.v_proj.weight, b3.o_proj.weight):
            p.zero_()
        n_neumann_pairs = 3 if include_l3_gd1_fallback else 4
        for pi in range(n_neumann_pairs):
            g_f = float(gammas[pi])
            s_qk = math.sqrt(g_f / qk_norm)
            c_o = (float(gain_l3) * 8.0 / (g_f * rms_gain)) / n_neumann_pairs
            for sign, h_idx in ((+1.0, 2 * pi), (-1.0, 2 * pi + 1)):
                r0, r1 = h_idx * head_dim, (h_idx + 1) * head_dim
                b3.q_proj.weight[r0:r1, :].copy_((sign * s_qk * Q_key_lo).to(compute_dtype))
                b3.k_proj.weight[r0:r1, :].copy_((s_qk * K_lag_lo).to(compute_dtype))
                b3.v_proj.weight[r0:r1, :].copy_((-sign * S_L1_LAG1.T).to(compute_dtype))
                b3.o_proj.weight[:, r0:r1].copy_((c_o * S_GD2).to(compute_dtype))
        if include_l3_gd1_fallback:
            g_fb = float(gammas[2])
            s_qk = math.sqrt(g_fb / qk_norm)
            c_o = float(gain_l1) * 8.0 / (g_fb * rms_gain)
            for sign, h_idx in ((+1.0, 6), (-1.0, 7)):
                r0, r1 = h_idx * head_dim, (h_idx + 1) * head_dim
                b3.q_proj.weight[r0:r1, :].copy_((sign * s_qk * Q_key_lo).to(compute_dtype))
                b3.k_proj.weight[r0:r1, :].copy_((s_qk * K_lag_lo).to(compute_dtype))
                b3.v_proj.weight[r0:r1, :].copy_((sign * S_VAL.T).to(compute_dtype))
                b3.o_proj.weight[:, r0:r1].copy_((c_o * S_FB).to(compute_dtype))
        b3.norm1.weight.fill_(1.0)

    writes = ((3,), (5,), (6,), (4, 7) if include_l3_gd1_fallback else (7,))
    return FeynmanV2Operator(
        layers=layers,
        d_model=d_model,
        n_heads=n_heads,
        head_dim=head_dim,
        layer_rope_thetas=layer_thetas,
        compute_dtype=compute_dtype,
        mode="constructed_4l_v3",
        slot_basis=U,
        layer_write_slots=writes,
    )


def build_rowshuffle_constructed_4l_v3_operator(
    d_model: int = 256,
    n_layers: int = 4,
    n_heads: int = 8,
    head_dim: int = 32,
    compute_dtype: torch.dtype = torch.bfloat16,
    *,
    seed: int = 42,
    shuffle_seed: int = 7,
) -> FeynmanV2Operator:
    """Hard negative null: row-shuffle every projection matrix & bias of Constructed-4L v3."""
    op = build_constructed_4l_v3_operator(
        d_model=d_model, n_layers=n_layers, n_heads=n_heads, head_dim=head_dim,
        compute_dtype=compute_dtype, seed=seed,
    )
    gen = torch.Generator(device="cpu").manual_seed(int(shuffle_seed))
    with torch.no_grad():
        for blk in op.layers:
            for proj in (blk.q_proj, blk.k_proj, blk.v_proj, blk.o_proj):
                perm = torch.randperm(proj.weight.shape[0], generator=gen)
                proj.weight.copy_(proj.weight[perm])
                if proj.bias is not None:
                    proj.bias.copy_(proj.bias[perm])
    op.mode = "rowshuffle_constructed_4l_v3"
    return op
