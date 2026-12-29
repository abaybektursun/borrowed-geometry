"""Unit and algebraic identity tests for studies/clean_neuron_evolution/lib/decomposition.py."""
from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from studies.clean_neuron_evolution.lib.decomposition import (
    apply_procrustes_to_states,
    apply_procrustes_to_weights,
    cross_checkpoint_grafting_auroc,
    eval_activation_fp32,
    fit_procrustes_fp64,
    shapley_decompose_fp32,
)
from studies.clean_neuron_evolution.lib.mlp_adapter import make_random_rotation_basis
from studies.clean_neuron_evolution.lib.schema import MLPWeightsFP32


def _make_random_weights(arch: str, d: int, rng: np.random.Generator) -> MLPWeightsFP32:
    if arch == "gelu_bias":
        return MLPWeightsFP32(
            arch="gelu_bias",
            w_in=rng.normal(0.0, 0.5, size=(d,)).astype(np.float32),
            b_in=float(rng.normal(0.0, 0.3)),
        )
    return MLPWeightsFP32(
        arch="swiglu",
        w_g=rng.normal(0.0, 0.5, size=(d,)).astype(np.float32),
        w_u=rng.normal(0.0, 0.5, size=(d,)).astype(np.float32),
    )


@pytest.mark.parametrize("gelu_approx", ["none", "tanh"])
def test_eval_activation_gelu_matches_torch(gelu_approx: str):
    rng = np.random.default_rng(10)
    d, n = 16, 64
    w = _make_random_weights("gelu_bias", d, rng)
    h = rng.normal(0.0, 1.5, size=(n, d)).astype(np.float32)

    out_np = eval_activation_fp32(w, h, gelu_approx=gelu_approx)
    z_t = torch.from_numpy(h) @ torch.from_numpy(w.w_in) + w.b_in
    out_t = F.gelu(z_t, approximate=gelu_approx).numpy()

    assert out_np.dtype == np.float32
    assert np.max(np.abs(out_np - out_t)) < 1e-5


def test_eval_activation_swiglu_matches_torch_and_extreme_values():
    rng = np.random.default_rng(11)
    d, n = 16, 64
    w = _make_random_weights("swiglu", d, rng)
    h = rng.normal(0.0, 1.5, size=(n, d)).astype(np.float32)

    out_np = eval_activation_fp32(w, h)
    g_t = torch.from_numpy(h) @ torch.from_numpy(w.w_g)
    u_t = torch.from_numpy(h) @ torch.from_numpy(w.w_u)
    out_t = (F.silu(g_t) * u_t).numpy()

    assert out_np.dtype == np.float32
    assert np.max(np.abs(out_np - out_t)) < 1e-5

    # Extreme negative gate inputs must not overflow or produce NaNs
    h_ext = np.full((4, d), -200.0, dtype=np.float32)
    w_pos = MLPWeightsFP32(
        arch="swiglu",
        w_g=np.ones(d, dtype=np.float32),
        w_u=np.ones(d, dtype=np.float32),
    )
    out_ext = eval_activation_fp32(w_pos, h_ext)
    assert np.all(np.isfinite(out_ext))
    assert np.max(np.abs(out_ext)) < 1e-6


@pytest.mark.parametrize("arch,gelu_approx", [("gelu_bias", "none"), ("gelu_bias", "tanh"), ("swiglu", "none")])
def test_shapley_closure_and_swiglu_4way_and_cos_scale_closure(arch: str, gelu_approx: str):
    rng = np.random.default_rng(20)
    d, n = 24, 128
    w1 = _make_random_weights(arch, d, rng)
    w2 = _make_random_weights(arch, d, rng)
    h1 = rng.normal(0.0, 1.0, size=(n, d)).astype(np.float32)
    h2 = rng.normal(0.0, 1.0, size=(n, d)).astype(np.float32)

    dec = shapley_decompose_fp32(w1, h1, w2, h2, gelu_approx=gelu_approx)
    assert dec.closure_err < 1e-5
    assert np.max(np.abs(dec.delta_weight + dec.delta_upstream - dec.delta_a)) < 1e-5

    # Cosine vs scale exact closure
    assert dec.delta_cos is not None and dec.delta_scale is not None
    assert np.max(np.abs(dec.delta_cos + dec.delta_scale - dec.delta_a)) < 1e-5

    if arch == "swiglu":
        assert dec.delta_wt_g is not None
        assert dec.delta_wt_u is not None
        assert dec.delta_up_g is not None
        assert dec.delta_up_u is not None
        four_way_sum = dec.delta_wt_g + dec.delta_up_g + dec.delta_wt_u + dec.delta_up_u
        assert np.max(np.abs(four_way_sum - dec.delta_a)) < 1e-5
    else:
        assert dec.delta_wt_g is None
        assert dec.delta_wt_u is None


@pytest.mark.parametrize("arch", ["gelu_bias", "swiglu"])
def test_synthetic_pure_weight_recovery(arch: str):
    rng = np.random.default_rng(30)
    d, n = 16, 100
    w1 = _make_random_weights(arch, d, rng)
    w2 = _make_random_weights(arch, d, rng)
    h = rng.normal(0.0, 1.0, size=(n, d)).astype(np.float32)

    dec = shapley_decompose_fp32(w1, h, w2, h)
    assert dec.closure_err < 1e-5
    assert np.max(np.abs(dec.delta_upstream)) < 1e-6
    assert np.max(np.abs(dec.interaction)) < 1e-6
    assert np.max(np.abs(dec.r_frozen)) < 1e-6

    active = np.abs(dec.delta_a) > 1e-3
    assert np.any(active)
    ratio = dec.delta_weight[active] / dec.delta_a[active]
    assert np.allclose(ratio, 1.0, atol=1e-5)


@pytest.mark.parametrize("arch", ["gelu_bias", "swiglu"])
def test_synthetic_pure_upstream_recovery(arch: str):
    rng = np.random.default_rng(31)
    d, n = 16, 100
    w = _make_random_weights(arch, d, rng)
    h1 = rng.normal(0.0, 1.0, size=(n, d)).astype(np.float32)
    h2 = rng.normal(0.0, 1.0, size=(n, d)).astype(np.float32)

    dec = shapley_decompose_fp32(w, h1, w, h2)
    assert dec.closure_err < 1e-5
    assert np.max(np.abs(dec.delta_weight)) < 1e-6
    assert np.max(np.abs(dec.interaction)) < 1e-6

    active = np.abs(dec.delta_a) > 1e-3
    assert np.any(active)
    ratio = dec.delta_upstream[active] / dec.delta_a[active]
    assert np.allclose(ratio, 1.0, atol=1e-5)
    assert np.allclose(dec.r_frozen[active], 1.0, atol=1e-4)


def test_swiglu_pure_gate_and_pure_up_weight_changes():
    rng = np.random.default_rng(32)
    d, n = 16, 64
    h = rng.normal(0.0, 1.0, size=(n, d)).astype(np.float32)
    w1 = _make_random_weights("swiglu", d, rng)
    w_g2 = rng.normal(0.0, 0.5, size=(d,)).astype(np.float32)
    w_u2 = rng.normal(0.0, 0.5, size=(d,)).astype(np.float32)

    # Pure gate-weight change
    dec_g = shapley_decompose_fp32(w1, h, MLPWeightsFP32(arch="swiglu", w_g=w_g2, w_u=w1.w_u.copy()), h)
    assert np.max(np.abs(dec_g.delta_wt_g - dec_g.delta_a)) < 1e-5
    assert np.max(np.abs(dec_g.delta_wt_u)) < 1e-6
    assert np.max(np.abs(dec_g.delta_up_g)) < 1e-6
    assert np.max(np.abs(dec_g.delta_up_u)) < 1e-6

    # Pure up-weight change
    dec_u = shapley_decompose_fp32(w1, h, MLPWeightsFP32(arch="swiglu", w_g=w1.w_g.copy(), w_u=w_u2), h)
    assert np.max(np.abs(dec_u.delta_wt_u - dec_u.delta_a)) < 1e-5
    assert np.max(np.abs(dec_u.delta_wt_g)) < 1e-6
    assert np.max(np.abs(dec_u.delta_up_g)) < 1e-6
    assert np.max(np.abs(dec_u.delta_up_u)) < 1e-6


@pytest.mark.parametrize("arch", ["gelu_bias", "swiglu"])
def test_cosine_vs_scale_pure_limits(arch: str):
    rng = np.random.default_rng(33)
    d, n = 16, 64
    w1 = _make_random_weights(arch, d, rng)
    h1 = rng.normal(0.0, 1.0, size=(n, d)).astype(np.float32)

    # Pure scaling (h2 = 2.0 * h1, same weights) -> delta_cos == 0, delta_scale == delta_a
    dec_scale = shapley_decompose_fp32(w1, h1, w1, (2.0 * h1).astype(np.float32))
    assert np.max(np.abs(dec_scale.delta_cos)) < 1e-5
    assert np.max(np.abs(dec_scale.delta_scale - dec_scale.delta_a)) < 1e-5

    # Pure rotation of h (same norm, same weights) -> delta_scale == 0, delta_cos == delta_a
    r = make_random_rotation_basis(d, seed=7)
    h_rot = (h1.astype(np.float64) @ r).astype(np.float32)
    dec_rot = shapley_decompose_fp32(w1, h1, w1, h_rot)
    assert np.max(np.abs(dec_rot.delta_scale)) < 1e-5
    assert np.max(np.abs(dec_rot.delta_cos - dec_rot.delta_a)) < 1e-5


@pytest.mark.parametrize("arch", ["gelu_bias", "swiglu"])
def test_pure_global_procrustes_rotation_vanishes_after_alignment(arch: str):
    """Under a pure global rotation H2 = H1 R, W2 = R^T W1:
    - Raw unaligned Shapley falsely attributes large canceling delta_weight & delta_upstream.
    - After Procrustes alignment Q* = fit_procrustes_fp64(H1, H2), delta_weight = delta_upstream = 0!
    """
    rng = np.random.default_rng(40)
    d, n = 16, 128
    h1 = rng.normal(0.0, 1.0, size=(n, d)).astype(np.float32)
    w1 = _make_random_weights(arch, d, rng)

    r_true = make_random_rotation_basis(d, seed=99)
    h2 = (h1.astype(np.float64) @ r_true).astype(np.float32)
    if arch == "gelu_bias":
        w2 = MLPWeightsFP32(
            arch="gelu_bias",
            w_in=(r_true.T @ w1.w_in.astype(np.float64)).astype(np.float32),
            b_in=w1.b_in,
        )
    else:
        w2 = MLPWeightsFP32(
            arch="swiglu",
            w_g=(r_true.T @ w1.w_g.astype(np.float64)).astype(np.float32),
            w_u=(r_true.T @ w1.w_u.astype(np.float64)).astype(np.float32),
        )

    # Unaligned: total delta_a is 0, yet raw Shapley shows spurious nonzero weight/upstream terms
    raw = shapley_decompose_fp32(w1, h1, w2, h2)
    assert np.max(np.abs(raw.delta_a)) < 1e-5
    assert np.max(np.abs(raw.delta_weight)) > 0.1
    assert np.max(np.abs(raw.delta_upstream)) > 0.1

    # Fit Procrustes in fp64 and align W2 and H2 into H1's frame
    q = fit_procrustes_fp64(h1, h2)
    assert q.dtype == np.float64
    assert np.max(np.abs(q.T @ q - np.eye(d))) < 1e-13
    assert np.max(np.abs(q - r_true)) < 1e-5

    w2_aligned = apply_procrustes_to_weights(w2, q)
    h2_aligned = apply_procrustes_to_states(h2, q)

    aligned = shapley_decompose_fp32(w1, h1, w2_aligned, h2_aligned)
    assert aligned.closure_err < 1e-5
    assert np.max(np.abs(aligned.delta_a)) < 1e-5
    assert np.max(np.abs(aligned.delta_weight)) < 1e-5
    assert np.max(np.abs(aligned.delta_upstream)) < 1e-5


def test_cross_checkpoint_grafting_auroc():
    d = 8
    w_pos = MLPWeightsFP32(
        arch="gelu_bias",
        w_in=np.array([1.0] + [0.0] * (d - 1), dtype=np.float32),
        b_in=0.0,
    )
    h = np.zeros((20, d), dtype=np.float32)
    h[:10, 0] = np.linspace(1.0, 3.0, 10)   # positive mode
    h[10:, 0] = np.linspace(-3.0, -1.0, 10)  # background
    mask = np.array([True] * 10 + [False] * 10)

    assert cross_checkpoint_grafting_auroc(w_pos, h, mask, pole_sign=1) == pytest.approx(1.0)
    assert cross_checkpoint_grafting_auroc(w_pos, h, mask, pole_sign=-1) == pytest.approx(0.0)

    # Constant scores -> exact 0.5 via average-rank tie handling
    h_tie = np.zeros((10, d), dtype=np.float32)
    mask_tie = np.array([True] * 5 + [False] * 5)
    assert cross_checkpoint_grafting_auroc(w_pos, h_tie, mask_tie) == pytest.approx(0.5)
