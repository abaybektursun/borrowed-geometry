"""Pure-CPU unit tests for Phase 1 Inception Microscope & Attention-Frozen Kill-Switch (zero HF downloads)."""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from studies.clean_neuron_evolution.experiments.run_v4_quantile_bpr import (
    make_full_orthogonal_matrix_fp32,
)
from studies.clean_neuron_evolution.v5_physics.run_p1_attn_frozen_killswitch import (
    freeze_attention_params,
)
from studies.clean_neuron_evolution.v5_physics.run_p1_inception_microscope import (
    compute_hperp_cap_aperture_fp64,
    compute_rho_mean_fp64,
    compute_swiglu_bilinear_alignment_fp64,
    compute_weight_drift_angle_fp64,
    fit_law3_cone_turnover_regression,
    mask_weakest_native_fp32,
    mask_weakest_rotated_fp32,
    score_prefix_matching_from_attentions,
)


def test_mean_ablation_eliminates_biased_gelu_rank1_mean_shift():
    """Verify Law 2: mean-ablation removes the biased-GELU rank-1 mean shift and increases rot/nat."""
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    n_tok = 4096
    d_mlp = 128

    # Construct actual biased GELU activations a = GELU(z + b) with negative bias b < 0
    # plus sparse positive feature spikes: 92.2% of entries lie in the biased negative GELU trough.
    z = torch.randn((n_tok, d_mlp), dtype=torch.float32) * 0.55 - 1.1
    spike_mask = torch.rand((n_tok, d_mlp)) < 0.04
    z = z + spike_mask.to(torch.float32) * (torch.rand((n_tok, d_mlp)) * 3.0 + 2.5)
    a = F.gelu(z)

    R = make_full_orthogonal_matrix_fp32(d_mlp=d_mlp, seed=123, device=torch.device("cpu"))
    a_rot = torch.matmul(a, R.t())

    q = 0.922
    tau_nat = float(np.quantile(a.abs().numpy().reshape(-1), q))
    tau_rot = float(np.quantile(a_rot.abs().numpy().reshape(-1), q))
    # Conditional bulk means E[a_j | |a_j| < tau] eliminate the rank-1 mean shift identically
    mask_nat = a.abs() < tau_nat
    mu_nat_bulk = (torch.where(mask_nat, a, torch.zeros_like(a)).sum(dim=0)) / mask_nat.sum(dim=0).clamp(min=1)
    mask_rot = a_rot.abs() < tau_rot
    mu_rot_bulk = (torch.where(mask_rot, a_rot, torch.zeros_like(a_rot)).sum(dim=0)) / mask_rot.sum(dim=0).clamp(min=1)

    # Check rho_mean is strictly positive due to biased GELU negative trough
    rho_info = compute_rho_mean_fp64(a.numpy(), tau_nat)
    assert rho_info["rho_mean"] > 1.0

    # Zero-ablation vs Mean-ablation in native and rotated bases
    a_nat_zero, fr_nz = mask_weakest_native_fp32(a, tau_nat, mode="zero")
    a_rot_zero, fr_rz = mask_weakest_rotated_fp32(a, R, tau_rot, mode="zero")
    a_nat_mean, fr_nm = mask_weakest_native_fp32(a, tau_nat, mode="mean", mean_vec=mu_nat_bulk)
    a_rot_mean, fr_rm = mask_weakest_rotated_fp32(a, R, tau_rot, mode="mean", mean_rot_vec=mu_rot_bulk)

    assert abs(fr_nz - q) < 0.02
    assert abs(fr_rz - q) < 0.02
    assert abs(fr_nm - q) < 0.02
    assert abs(fr_rm - q) < 0.02

    # 1. Rank-1 mean shift ||E[a - a_abl]||_2 is huge under zero-ablation and identically zero under mean-ablation
    shift_zero = float(torch.linalg.norm((a - a_nat_zero).mean(dim=0)).item())
    shift_mean = float(torch.linalg.norm((a - a_nat_mean).mean(dim=0)).item())
    assert shift_zero > 0.5, f"Expected large rank-1 mean shift under zero-ablation, got {shift_zero}"
    assert shift_mean < 1e-5, f"Mean-ablation failed to eliminate rank-1 shift: {shift_mean}"

    # 2. On a readout aligned with the bulk mean floor:
    #    Zero-ablation inverts to rot/nat < 1.0 (Biased-GELU Inversion Law),
    #    while Mean-ablation flips immediately to rot/nat > 1.5x (Law 2 Mean-Ablation Flip)!
    u_mu = mu_nat_bulk / torch.linalg.norm(mu_nat_bulk)
    W_base = torch.as_tensor(rng.standard_normal((d_mlp, d_mlp)) / math.sqrt(d_mlp), dtype=torch.float32)
    W_out = W_base + 5.0 * torch.outer(u_mu, u_mu)

    def _mse_err(a_abl: torch.Tensor) -> float:
        delta = torch.matmul(a - a_abl, W_out.t())
        return float((delta * delta).sum(dim=-1).mean().item())

    ratio_zero = _mse_err(a_rot_zero) / _mse_err(a_nat_zero)
    ratio_mean = _mse_err(a_rot_mean) / _mse_err(a_nat_mean)

    assert ratio_zero < 1.0, f"Expected biased-GELU inversion (rot/nat < 1.0) under zero-ablation, got {ratio_zero:.3f}"
    assert ratio_mean > 1.5, f"Expected Law 2 mean-ablation flip (rot/nat > 1.5x), got {ratio_mean:.3f}"


def test_induction_head_prefix_matching_scorer():
    """Verify prefix-matching scorer detects a planted induction head attending from i+L to i+1."""
    B, H, L = 4, 4, 20
    T = 2 * L

    # Layer 0: uniform causal attention (no induction head)
    attn0 = torch.tril(torch.ones((B, H, T, T), dtype=torch.float32))
    attn0 = attn0 / attn0.sum(dim=-1, keepdim=True)

    # Layer 1: head 2 is a perfect induction head attending to k = i + 1 from q = i + L
    attn1 = attn0.clone()
    attn1[:, 2, :, :] = 0.0
    for q in range(T):
        if q >= L and (q - L + 1) < L:
            attn1[:, 2, q, q - L + 1] = 1.0
        else:
            attn1[:, 2, q, 0] = 1.0

    res = score_prefix_matching_from_attentions([attn0, attn1], half_len=L, has_bos=False)
    assert res["best_layer"] == 1
    assert res["best_head"] == 2
    assert abs(res["max_head_score"] - 1.0) < 1e-6
    assert res["per_layer_max"][0] < 0.1
    assert abs(res["per_layer_max"][1] - 1.0) < 1e-6


def test_law3_cone_turnover_regression_and_geometry():
    """Verify Law 3 regression recovers exact slope and R^2 ~ 1.0 on synthetic cone-turnover data."""
    rng = np.random.default_rng(7)
    n = 60
    delta_psi = rng.uniform(0.05, 0.8, size=n)
    theta_cap = rng.uniform(0.3, 0.7, size=n)
    theta_cap_final = rng.uniform(0.25, 0.5, size=n)

    true_slope = 2.5
    x_true = (delta_psi ** 2) / (theta_cap ** 2 + theta_cap_final ** 2)
    jacc = np.exp(-true_slope * x_true)

    reg = fit_law3_cone_turnover_regression(jacc, delta_psi, theta_cap, theta_cap_final)
    pos = reg["positive_jaccard_only"]
    assert pos["n_obs"] == n
    assert abs(pos["slope"] - true_slope) < 1e-6
    assert abs(pos["intercept"]) < 1e-6
    assert pos["r2"] > 0.999999
    assert pos["pearson_r"] > 0.999999

    # Also test weight drift angle & spherical-cap aperture helpers
    w0 = np.array([1.0, 0.0, 0.0, 0.0])
    w1 = np.array([0.0, 1.0, 0.0, 0.0])
    assert abs(compute_weight_drift_angle_fp64(w0, w1) - math.pi / 2.0) < 1e-6
    assert abs(compute_weight_drift_angle_fp64(w0, w0)) < 1e-6

    # Tight cluster orthogonal to w0 -> small theta_cap
    h_tight = np.tile(np.array([0.2, 1.0, 0.0, 0.0]), (16, 1)) + rng.normal(0, 0.02, size=(16, 4))
    cap = compute_hperp_cap_aperture_fp64(h_tight, w0)
    assert cap["mean_cos_hperp"] > 0.98
    assert cap["theta_cap_rad"] < 0.2


def test_swiglu_bilinear_alignment():
    """Verify SwiGLU bilinear alignment B_j distinguishes aligned rare-tail neurons from random bulk."""
    rng = np.random.default_rng(99)
    d_mlp, d_model = 200, 64
    W_u = rng.standard_normal((d_mlp, d_model))
    W_g = rng.standard_normal((d_mlp, d_model))
    rare_idx = [3, 17, 42, 88, 150]
    # Make rare-tail gate and up vectors strongly aligned (some positive, some negative sign)
    for i, idx in enumerate(rare_idx):
        sign = 1.0 if i % 2 == 0 else -1.0
        W_g[idx] = sign * W_u[idx] + 0.05 * rng.standard_normal(d_model)

    res = compute_swiglu_bilinear_alignment_fp64(W_g, W_u, rare_indices=rare_idx)
    assert res["n_rare"] == len(rare_idx)
    assert res["n_bulk"] == d_mlp - len(rare_idx)
    assert res["rare_mean_abs_cos"] > 0.95
    assert res["bulk_mean_abs_cos"] < 0.25
    assert res["rare_minus_bulk_abs_cos"] > 0.70


def test_freeze_attention_params():
    """Verify freeze_attention_params freezes only attention weights and keeps MLP/embed/LN/head trainable."""
    class _ToyLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.input_layernorm = nn.LayerNorm(16)
            self.attention = nn.Module()
            self.attention.query_key_value = nn.Linear(16, 48)
            self.attention.dense = nn.Linear(16, 16)
            self.mlp = nn.Module()
            self.mlp.dense_h_to_4h = nn.Linear(16, 64)
            self.mlp.dense_4h_to_h = nn.Linear(64, 16)

    class _ToyNeoX(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_in = nn.Embedding(32, 16)
            self.layers = nn.ModuleList([_ToyLayer(), _ToyLayer()])
            self.embed_out = nn.Linear(16, 32, bias=False)

    model = _ToyNeoX()
    info = freeze_attention_params(model)
    assert info["n_frozen_tensors"] == 8  # 2 layers * (qkv weight+bias + dense weight+bias)

    for name, p in model.named_parameters():
        if ".attention." in name:
            assert p.requires_grad is False, f"Expected {name} to be frozen"
        else:
            assert p.requires_grad is True, f"Expected {name} to remain trainable"
