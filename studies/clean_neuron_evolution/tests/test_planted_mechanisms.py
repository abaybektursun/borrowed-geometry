"""Planted-mechanism instrument validation & V3 core library tests.

Proves the clean_neuron_evolution pipeline recovers all 6 mechanistic regimes
(H_RG, H_SP, H_ALIGN, H_GEO, Pure Global Rotation, Pure Radial Rescaling),
validates the analytical Haar-Fisher BPR_kl identity against Monte Carlo,
and tests all V3 upgrades to mlp_adapter, decomposition, and ward_geometry.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from studies.clean_neuron_evolution.lib.decomposition import (
    angular_shapley_decompose_fp64,
    apply_procrustes_to_states,
    apply_procrustes_to_weights,
    cross_checkpoint_grafting_auroc,
    eval_activation_fp32,
    fit_procrustes_fp64,
    haar_fisher_bpr_prediction,
    procrustes_oos_r2_fp64,
    shapley_decompose_fp32,
)
from studies.clean_neuron_evolution.lib.mlp_adapter import (
    MLPAdapter,
    make_random_rotation_basis,
)
from studies.clean_neuron_evolution.lib.schema import MLPWeightsFP32
from studies.clean_neuron_evolution.lib.ward_geometry import (
    adaptive_ward_select_k,
    bounded_i_marked,
    sample_distinct_token_twins,
    sup_f_delta_over_twins,
    sup_f_hinge_break,
    ward_cluster_fit,
)


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def _birth_order_score(tb_root: int, tb_child: int) -> float:
    """Consistent 0.5 tie handling on b_real."""
    if tb_root < tb_child:
        return 1.0
    if tb_root == tb_child:
        return 0.5
    return 0.0


# ---------------------------------------------------------------------------
# 1. Planted H_RG: Ancestral root early -> discrete child branch via weight chase
# ---------------------------------------------------------------------------
def test_planted_h_rg_recovery():
    """Planted H_RG: root mode present early; discrete child mode recruited via weight chase at t_b."""
    rng = np.random.default_rng(101)
    d = 32
    T = 16
    n_root = 32
    n_child = 20
    t_b_true = 10

    # Orthonormal feature directions: root v0, child v1
    v0 = np.zeros(d, dtype=np.float64)
    v0[0] = 1.0
    v1 = np.zeros(d, dtype=np.float64)
    v1[1] = 1.0

    # Upstream states are separable early and stable across checkpoints (with small noise)
    h_root = 2.0 * v0[None, :] + 0.12 * rng.standard_normal((n_root, d))
    h_child = 2.0 * v1[None, :] + 0.12 * rng.standard_normal((n_child, d))
    H_all = np.vstack([h_root, h_child]).astype(np.float32)

    # Weight trajectory: aligned to root v0 from t=0; discretely recruits child v1 at t >= t_b_true
    W_traj = []
    trajectories = np.zeros((T, n_root + n_child), dtype=np.float64)
    for t in range(T):
        c_root = 0.25 if t < 2 else 1.2
        c_child = 0.0 if t < t_b_true else 1.2
        w_t = (c_root * v0 + c_child * v1).astype(np.float32)
        W_t = MLPWeightsFP32(arch="gelu_bias", w_in=w_t, b_in=0.0)
        W_traj.append(W_t)
        h_t = H_all + (0.03 * rng.standard_normal(H_all.shape)).astype(np.float32)
        trajectories[t] = eval_activation_fp32(W_t, h_t)

    # Ward clustering on final h recovers the two modes cleanly
    labels, _ = ward_cluster_fit(H_all, n_clusters=2, normalize=True)
    groups = [np.nonzero(labels == 0)[0], np.nonzero(labels == 1)[0]]
    toks = [f"root_{i % 16}" for i in range(n_root)] + [f"child_{i % 10}" for i in range(n_child)]

    # Test delta_birth > 0 with permutation p < 0.01 against distinct-token twins
    n_draws = 250
    res = sup_f_delta_over_twins(trajectories, groups, token_ids=toks, n_draws=n_draws, seed=7)
    delta_birth_dt = float(np.mean(res["delta_birth_dt"]))
    assert delta_birth_dt > 20.0

    # Compute exact permutation p-value for child mode sup-F vs DT twins
    f_child_real = float(res["f_real"][1])
    dt_twins = sample_distinct_token_twins(toks, [len(g) for g in groups], n_draws=n_draws, seed=99)
    f_child_twins = np.array(
        [sup_f_hinge_break(np.median(trajectories[:, tw[1]], axis=1))[0] for tw in dt_twins],
        dtype=np.float64,
    )
    p_val = float((1 + np.sum(f_child_twins >= f_child_real)) / (n_draws + 1))
    assert p_val < 0.01, f"Expected p < 0.01 on planted H_RG, got p={p_val}"

    # Verify b_real > 0.85 across a panel of 12 synthetic H_RG neurons
    b_scores = []
    for seed_i in range(12):
        r_i = np.random.default_rng(1000 + seed_i)
        tb_r = int(r_i.integers(2, 5))
        tb_c = int(r_i.integers(9, 13))
        tr = np.zeros((T, n_root + n_child), dtype=np.float64)
        for t in range(T):
            w_t = MLPWeightsFP32(
                arch="gelu_bias",
                w_in=((1.2 if t >= tb_r else 0.1) * v0 + (1.2 if t >= tb_c else 0.0) * v1).astype(np.float32),
                b_in=0.0,
            )
            tr[t] = eval_activation_fp32(w_t, H_all) + 0.02 * r_i.standard_normal(n_root + n_child)
        _, tb0 = sup_f_hinge_break(np.median(tr[:, groups[0]], axis=1))
        _, tb1 = sup_f_hinge_break(np.median(tr[:, groups[1]], axis=1))
        b_scores.append(_birth_order_score(tb0, tb1))
    b_real = float(np.mean(b_scores))
    assert b_real > 0.85, f"Expected b_real > 0.85 on planted H_RG, got {b_real}"

    # Shapley decomposition on child mode (t=0 -> t=T-1): weight chase dominates, R_frozen < 0.2
    dec = shapley_decompose_fp32(W_traj[0], h_child.astype(np.float32), W_traj[-1], h_child.astype(np.float32))
    assert float(np.mean(dec.delta_weight)) > float(np.mean(dec.delta_upstream))
    assert float(np.median(dec.r_frozen)) < 0.2


# ---------------------------------------------------------------------------
# 2. Planted H_SP: Orthogonal independent packing
# ---------------------------------------------------------------------------
def test_planted_h_sp_recovery():
    """Planted H_SP: independent orthogonal modes -> I_marked ~ 0 and delta_weight > delta_upstream."""
    rng = np.random.default_rng(102)
    d = 32
    n = 40

    # Two strictly orthogonal upstream subspaces
    u0 = np.zeros(d, dtype=np.float64)
    u0[0] = 1.0
    u1 = np.zeros(d, dtype=np.float64)
    u1[1] = 1.0

    # Mode 1 tokens are driven purely by u1 (zero component along u0)
    h_mode1_t0 = 1.8 * u1[None, :] + 0.1 * rng.standard_normal((n, d))
    h_mode1_t0[:, 0] = 0.0
    h_mode1_tT = h_mode1_t0.copy()

    w_t0 = MLPWeightsFP32(arch="gelu_bias", w_in=(1.0 * u0).astype(np.float32), b_in=0.0)
    w_tT = MLPWeightsFP32(arch="gelu_bias", w_in=(1.0 * u0 + 1.0 * u1).astype(np.float32), b_in=0.0)

    # Ablating mode-0's upstream driver u0 on mode-1 tokens leaves mode-1 activation unchanged
    a_clean = eval_activation_fp32(w_tT, h_mode1_tT.astype(np.float32))
    h_mode1_abl = h_mode1_tT.copy()
    h_mode1_abl[:, 0] = 0.0  # do(u0 = 0)
    a_abl = eval_activation_fp32(w_tT, h_mode1_abl.astype(np.float32))
    i_marked = bounded_i_marked(a_clean, a_abl, sign=1.0)
    assert abs(i_marked) < 1e-5, f"Expected I_marked ~ 0 for orthogonal packing, got {i_marked}"

    # Weight packing drives mode-1 acquisition
    dec = shapley_decompose_fp32(w_t0, h_mode1_t0.astype(np.float32), w_tT, h_mode1_tT.astype(np.float32))
    assert float(np.mean(dec.delta_weight)) > float(np.mean(dec.delta_upstream))


# ---------------------------------------------------------------------------
# 3. Planted H_ALIGN: Early separable manifold, weight rotates in smoothly
# ---------------------------------------------------------------------------
def test_planted_h_align_recovery():
    """Planted H_ALIGN: G(T, t0) > 0.90 >> G(t0, T), delta_weight > delta_upstream, delta_birth ~ 0, d_old ~ 0."""
    rng = np.random.default_rng(103)
    d = 32
    T = 16
    n_pos = 40
    n_neg = 40

    v_init = _unit(rng.standard_normal(d))
    v_mode = rng.standard_normal(d)
    v_mode = _unit(v_mode - np.dot(v_mode, v_init) * v_init)

    # Early manifold already cleanly separates mode (+) from background (-)
    h_pos = 2.0 * v_mode[None, :] + 0.25 * rng.standard_normal((n_pos, d))
    h_neg = -2.0 * v_mode[None, :] + 0.25 * rng.standard_normal((n_neg, d))
    h_t0 = np.vstack([h_pos, h_neg]).astype(np.float32)
    h_tT = (h_t0 + 0.05 * rng.standard_normal(h_t0.shape)).astype(np.float32)
    mask = np.array([True] * n_pos + [False] * n_neg)

    # Smooth linear weight rotation from v_init -> v_mode (no discrete jump)
    alphas = np.linspace(0.0, 1.0, T)
    W_traj = []
    trajectories = np.zeros((T, n_pos), dtype=np.float64)
    for t, alpha in enumerate(alphas):
        w_vec = (1.0 - alpha) * v_init + alpha * v_mode
        w_t = MLPWeightsFP32(arch="gelu_bias", w_in=w_vec.astype(np.float32), b_in=0.0)
        W_traj.append(w_t)
        trajectories[t] = eval_activation_fp32(w_t, h_pos.astype(np.float32)) + 0.03 * rng.standard_normal(n_pos)

    # Grafting asymmetry: final weights read early manifold, early weights cannot read final manifold
    g_T_t0 = cross_checkpoint_grafting_auroc(W_traj[-1], h_t0, mask, pole_sign=1)
    g_t0_T = cross_checkpoint_grafting_auroc(W_traj[0], h_tT, mask, pole_sign=1)
    assert g_T_t0 > 0.90, f"Expected G(T, t0) > 0.90, got {g_T_t0}"
    assert g_T_t0 - g_t0_T > 0.30, f"Expected G(T, t0) >> G(t0, T), got {g_T_t0} vs {g_t0_T}"

    # Shapley: weight dominates upstream
    dec = shapley_decompose_fp32(W_traj[0], h_pos.astype(np.float32), W_traj[-1], h_tT[:n_pos])
    assert float(np.mean(dec.delta_weight)) > float(np.mean(dec.delta_upstream))

    # Smooth ramp -> delta_birth ~ 0 over twins
    groups = [np.arange(0, n_pos // 2), np.arange(n_pos // 2, n_pos)]
    res = sup_f_delta_over_twins(trajectories, groups, n_draws=60, seed=13)
    assert abs(float(np.mean(res["delta_birth_rand"]))) < 5.0

    # Symmetric bidirectional primacy d_old = I(0->1) - I(1->0) ~ 0
    a0_clean = eval_activation_fp32(W_traj[-1], h_pos[: n_pos // 2].astype(np.float32))
    a1_clean = eval_activation_fp32(W_traj[-1], h_pos[n_pos // 2 :].astype(np.float32))
    # Shared symmetric driver ablation removes equal fraction from both halves
    h0_abl = h_pos[: n_pos // 2] * 0.5
    h1_abl = h_pos[n_pos // 2 :] * 0.5
    i_01 = bounded_i_marked(a1_clean, eval_activation_fp32(W_traj[-1], h1_abl.astype(np.float32)))
    i_10 = bounded_i_marked(a0_clean, eval_activation_fp32(W_traj[-1], h0_abl.astype(np.float32)))
    d_old = i_01 - i_10
    assert abs(d_old) < 0.05, f"Expected d_old ~ 0 on symmetric H_ALIGN, got {d_old}"


# ---------------------------------------------------------------------------
# 4. Planted H_GEO: Frozen weights, upstream manifold drifts in
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("arch", ["gelu_bias", "swiglu"])
def test_planted_h_geo_recovery(arch: str):
    """Planted H_GEO: frozen weights, upstream drifts in -> delta_upstream > delta_weight, R_frozen > 0.85, G(t0, T) > 0.90 >> G(T, t0)."""
    rng = np.random.default_rng(104)
    d = 32
    n_pos = 40
    n_neg = 40

    v_w = _unit(rng.standard_normal(d))
    if arch == "gelu_bias":
        W_frozen = MLPWeightsFP32(arch="gelu_bias", w_in=(1.5 * v_w).astype(np.float32), b_in=0.0)
    else:
        W_frozen = MLPWeightsFP32(
            arch="swiglu",
            w_g=(1.5 * v_w).astype(np.float32),
            w_u=(1.5 * v_w).astype(np.float32),
        )

    # At t0: upstream states are isotropic noise (not yet aligned to v_w)
    h_t0 = (0.3 * rng.standard_normal((n_pos + n_neg, d))).astype(np.float32)
    # At T: upstream manifold has drifted into alignment with W_frozen
    h_pos_T = 2.0 * v_w[None, :] + 0.2 * rng.standard_normal((n_pos, d))
    h_neg_T = -2.0 * v_w[None, :] + 0.2 * rng.standard_normal((n_neg, d))
    h_tT = np.vstack([h_pos_T, h_neg_T]).astype(np.float32)
    mask = np.array([True] * n_pos + [False] * n_neg)

    dec = shapley_decompose_fp32(W_frozen, h_t0[:n_pos], W_frozen, h_tT[:n_pos])
    assert float(np.mean(dec.delta_upstream)) > float(np.mean(dec.delta_weight))
    assert float(np.median(dec.r_frozen)) > 0.85

    g_t0_T = cross_checkpoint_grafting_auroc(W_frozen, h_tT, mask, pole_sign=1)
    g_T_t0 = cross_checkpoint_grafting_auroc(W_frozen, h_t0, mask, pole_sign=1)
    assert g_t0_T > 0.90, f"Expected G(t0, T) > 0.90, got {g_t0_T}"
    assert g_t0_T - g_T_t0 > 0.30, f"Expected G(t0, T) >> G(T, t0), got {g_t0_T} vs {g_T_t0}"


# ---------------------------------------------------------------------------
# 5. Pure Global Rotation: Full-rank Procrustes OOS R^2 > 0.9999 & zero Shapley
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("arch", ["gelu_bias", "swiglu"])
def test_planted_pure_global_rotation_procrustes_oos(arch: str):
    """Under H2 = H1 Q, W2 = Q^T W1: full-rank Procrustes achieves OOS R^2 > 0.9999 and delta_w = delta_u = 0."""
    rng = np.random.default_rng(105)
    d = 24
    n_cal = 4 * d
    n_eval = 3 * d

    Q_true = make_random_rotation_basis(d, seed=55)
    H1_cal = rng.standard_normal((n_cal, d)).astype(np.float32)
    H2_cal = (H1_cal.astype(np.float64) @ Q_true).astype(np.float32)
    H1_eval = rng.standard_normal((n_eval, d)).astype(np.float32)
    H2_eval = (H1_eval.astype(np.float64) @ Q_true).astype(np.float32)

    if arch == "gelu_bias":
        w1 = MLPWeightsFP32(arch="gelu_bias", w_in=rng.standard_normal(d).astype(np.float32), b_in=0.2)
        w2 = MLPWeightsFP32(
            arch="gelu_bias",
            w_in=(Q_true.T @ w1.w_in.astype(np.float64)).astype(np.float32),
            b_in=w1.b_in,
        )
    else:
        w1 = MLPWeightsFP32(
            arch="swiglu",
            w_g=rng.standard_normal(d).astype(np.float32),
            w_u=rng.standard_normal(d).astype(np.float32),
        )
        w2 = MLPWeightsFP32(
            arch="swiglu",
            w_g=(Q_true.T @ w1.w_g.astype(np.float64)).astype(np.float32),
            w_u=(Q_true.T @ w1.w_u.astype(np.float64)).astype(np.float32),
        )

    Q_hat = fit_procrustes_fp64(H1_cal, H2_cal)
    oos_r2 = procrustes_oos_r2_fp64(H1_eval, H2_eval, Q_hat)
    assert oos_r2 > 0.9999, f"Expected OOS R^2 > 0.9999, got {oos_r2}"

    w2_al = apply_procrustes_to_weights(w2, Q_hat)
    h2_al = apply_procrustes_to_states(H2_eval, Q_hat)
    dec = shapley_decompose_fp32(w1, H1_eval, w2_al, h2_al)
    assert dec.closure_err < 1e-10
    assert float(np.max(np.abs(dec.delta_weight))) < 1e-5
    assert float(np.max(np.abs(dec.delta_upstream))) < 1e-5

    # Verify rank-deficient call emits RuntimeWarning
    with pytest.warns(RuntimeWarning, match="rank-deficient"):
        fit_procrustes_fp64(H1_cal[: d // 2], H2_cal[: d // 2])
    with pytest.warns(RuntimeWarning, match="rank-deficient"):
        procrustes_oos_r2_fp64(H1_eval[: d // 2], H2_eval[: d // 2], Q_hat)


# ---------------------------------------------------------------------------
# 6. Pure Radial Rescaling: Raw Shapley sees drop, Angular Shapley gives 0
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("arch", ["gelu_bias", "swiglu"])
def test_planted_pure_radial_rescaling_angular_invariance(arch: str):
    """Under H2 = 0.2 * H1, W2 = W1: raw Shapley sees large drop, angular Shapley gives delta_w = delta_u = 0."""
    rng = np.random.default_rng(106)
    d = 24
    n = 64
    h1 = rng.standard_normal((n, d)).astype(np.float32)
    h2 = (0.2 * h1).astype(np.float32)

    if arch == "gelu_bias":
        w1 = MLPWeightsFP32(arch="gelu_bias", w_in=rng.standard_normal(d).astype(np.float32), b_in=0.1)
    else:
        w1 = MLPWeightsFP32(
            arch="swiglu",
            w_g=rng.standard_normal(d).astype(np.float32),
            w_u=rng.standard_normal(d).astype(np.float32),
        )

    raw = shapley_decompose_fp32(w1, h1, w1, h2)
    assert float(np.max(np.abs(raw.delta_upstream))) > 0.5

    ang = angular_shapley_decompose_fp64(w1, h1, w1, h2)
    assert ang.closure_err < 1e-10
    assert float(np.max(np.abs(ang.delta_weight))) < 1e-6
    assert float(np.max(np.abs(ang.delta_upstream))) < 1e-6


def test_shapley_fp64_closure_under_large_activations():
    """Shapley closure_err < 1e-10 even when |a| ~ 100."""
    rng = np.random.default_rng(107)
    d, n = 32, 64
    h1 = (10.0 * rng.standard_normal((n, d))).astype(np.float32)
    h2 = (10.0 * rng.standard_normal((n, d))).astype(np.float32)
    w1 = MLPWeightsFP32(arch="swiglu", w_g=rng.standard_normal(d).astype(np.float32), w_u=rng.standard_normal(d).astype(np.float32))
    w2 = MLPWeightsFP32(arch="swiglu", w_g=rng.standard_normal(d).astype(np.float32), w_u=rng.standard_normal(d).astype(np.float32))

    dec = shapley_decompose_fp32(w1, h1, w2, h2)
    assert float(np.max(np.abs(dec.delta_a))) > 50.0
    assert dec.closure_err < 1e-10, f"Expected fp64 closure_err < 1e-10, got {dec.closure_err}"


# ---------------------------------------------------------------------------
# 7. Codex Haar-Fisher Identity: Analytical vs Monte Carlo (< 2% rel err)
# ---------------------------------------------------------------------------
def test_codex_haar_fisher_identity_matches_monte_carlo():
    """Monte Carlo Haar average matches analytical Haar-Fisher formula within < 2% relative error."""
    rng = np.random.default_rng(108)
    d = 24
    # Construct anisotropic symmetric PSD matrix M = B^T B
    B = rng.standard_normal((d, d)) * np.linspace(0.5, 3.0, d)[:, None]
    M = B.T @ B
    M_diag = np.diag(M)

    # Sparse / heavy-tailed activation vector a (like a real MLP layer)
    a = rng.standard_normal(d)
    a[0] *= 8.0
    a[3] *= 5.0

    pred = haar_fisher_bpr_prediction(a, M_diag, M)

    # Monte Carlo over 60,000 Haar-random unit vectors q ~ Uniform(S^{d-1})
    n_mc = 60_000
    Q_mc = rng.standard_normal((n_mc, d))
    Q_mc /= np.linalg.norm(Q_mc, axis=1, keepdims=True)
    aq = Q_mc @ a
    qMq = np.einsum("ni,ij,nj->n", Q_mc, M, Q_mc)
    kl_mc = 0.5 * (aq ** 2) * qMq
    e_haar_mc = float(np.mean(kl_mc))

    rel_err = abs(e_haar_mc - pred["e_haar_kl"]) / pred["e_haar_kl"]
    assert rel_err < 0.02, f"Haar-Fisher MC rel_err={rel_err:.4f} >= 0.02 (mc={e_haar_mc}, pred={pred['e_haar_kl']})"

    # Native expectation exact check
    e_native_exact = float(np.mean(0.5 * (a ** 2) * M_diag))
    assert np.isclose(pred["e_native_kl"], e_native_exact, rtol=1e-12)
    assert np.isclose(pred["bpr_kl_pred"], e_native_exact / pred["e_haar_kl"], rtol=1e-12)


# ---------------------------------------------------------------------------
# 8. V3 Core Library Unit Tests (OLMo-1, Matched-Norm, Write Vectors, Adaptive K, Bounded I)
# ---------------------------------------------------------------------------
class _OlmoLayerNorm(nn.Module):
    """Non-parametric LayerNorm matching HF OlmoLayerNorm (no weight/bias)."""

    def __init__(self, d: int, eps: float = 1e-5):
        super().__init__()
        self.normalized_shape = (d,)
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x.float(), self.normalized_shape, None, None, self.eps).to(x.dtype)


class _RMSNormMock(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.linspace(0.7, 1.5, d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        inv_rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * inv_rms).to(x.dtype) * self.weight


class _SwiGLUMock(nn.Module):
    def __init__(self, d_model: int, d_mlp: int):
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_mlp, bias=False)
        self.up_proj = nn.Linear(d_model, d_mlp, bias=False)
        self.down_proj = nn.Linear(d_mlp, d_model, bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class _Olmo1LayerMock(nn.Module):
    """Pre-LN SwiGLU layer (OLMo-1): post_attention_layernorm BEFORE mlp, NO post_feedforward_layernorm."""

    def __init__(self, d_model: int, d_mlp: int, use_rms: bool = False):
        super().__init__()
        norm_cls = _RMSNormMock if use_rms else _OlmoLayerNorm
        self.input_layernorm = norm_cls(d_model)
        self.self_attn = nn.Linear(d_model, d_model, bias=False)
        self.post_attention_layernorm = norm_cls(d_model)
        self.mlp = _SwiGLUMock(d_model, d_mlp)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        h = h + self.self_attn(self.input_layernorm(h))
        h = h + self.mlp(self.post_attention_layernorm(h))
        return h


class _Olmo2PostNormLayerMock(nn.Module):
    """Post-Norm SwiGLU layer (OLMo-2/3): has post_feedforward_layernorm AFTER mlp."""

    def __init__(self, d_model: int, d_mlp: int):
        super().__init__()
        self.self_attn = nn.Linear(d_model, d_model, bias=False)
        self.post_attention_layernorm = _RMSNormMock(d_model)
        self.mlp = _SwiGLUMock(d_model, d_mlp)
        self.post_feedforward_layernorm = _RMSNormMock(d_model)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        h = h + self.post_attention_layernorm(self.self_attn(h))
        h = h + self.post_feedforward_layernorm(self.mlp(h))
        return h


class _MockOlmoFamilyModel(nn.Module):
    def __init__(self, model_type: str, post_norm: bool, use_rms: bool = False, d_model: int = 16, d_mlp: int = 24):
        super().__init__()
        self.config = SimpleNamespace(model_type=model_type, hidden_size=d_model, num_hidden_layers=2)
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(32, d_model)
        if post_norm:
            self.model.layers = nn.ModuleList([_Olmo2PostNormLayerMock(d_model, d_mlp) for _ in range(2)])
        else:
            self.model.layers = nn.ModuleList([_Olmo1LayerMock(d_model, d_mlp, use_rms=use_rms) for _ in range(2)])
        self.model.norm = _RMSNormMock(d_model)
        self.lm_head = nn.Linear(d_model, 32, bias=False)

    def forward(self, input_ids: torch.Tensor, attention_mask=None):
        h = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            h = layer(h)
        return SimpleNamespace(logits=self.lm_head(self.model.norm(h)))


@pytest.mark.parametrize("use_rms", [False, True])
def test_olmo1_auto_detect_and_gate0_parity(use_rms: bool):
    """OLMo-1 (Pre-LN SwiGLU, no post_feedforward_layernorm) auto-detects cleanly and passes Gate-0."""
    torch.manual_seed(201)
    model = _MockOlmoFamilyModel(model_type="olmo", post_norm=False, use_rms=use_rms).eval()
    adapter = MLPAdapter.from_model(model)
    assert adapter.model_family == "olmo1"
    assert adapter.arch == "swiglu"

    input_ids = torch.randint(0, 32, (2, 8))
    errs = adapter.gate0_parity_check(input_ids, layers=[0, 1], fold_pre_ln=True, tol=1e-5)
    assert errs["max_rel_err"] < 1e-5

    # Single-neuron weight extraction matches captured activation
    io = adapter.capture_mlp_io_fp32(input_ids, layers=[1], fold_pre_ln=True)
    w_n = adapter.extract_neuron_weights_fp32(layer=1, neuron=4, fold_pre_ln=True)
    a_recomp = eval_activation_fp32(w_n, io[1]["h_in"].numpy())
    assert np.max(np.abs(a_recomp - io[1]["a"][..., 4].numpy())) < 1e-5


@pytest.mark.parametrize("post_norm,expected_family", [(False, "olmo1"), (True, "olmo2")])
def test_write_vectors_and_matched_norm_ablation(post_norm: bool, expected_family: str):
    """Test extract_write_vector_fp32, extract_rotated_write_vector_fp32, and ablate_matched_norm_direction_fp32."""
    torch.manual_seed(202)
    model = _MockOlmoFamilyModel(
        model_type="olmo" if not post_norm else "olmo2",
        post_norm=post_norm,
    ).eval()
    adapter = MLPAdapter.from_model(model)
    assert adapter.model_family == expected_family

    # Write vector checks (including post_feedforward_layernorm scaling on Post-Norm)
    w_j = adapter.extract_write_vector_fp32(layer=1, neuron=3)
    assert w_j.dtype == np.float32 and w_j.shape == (adapter.d_model,)
    e_j = np.zeros(adapter.d_mlp, dtype=np.float32)
    e_j[3] = 1.0
    w_rot_ej = adapter.extract_rotated_write_vector_fp32(layer=1, rot_row=e_j)
    assert np.allclose(w_j, w_rot_ej, atol=1e-6)

    raw_col = model.model.layers[1].mlp.down_proj.weight[:, 3].detach().float().numpy()
    if post_norm:
        gamma = model.model.layers[1].post_feedforward_layernorm.weight.detach().float().numpy()
        assert np.allclose(w_j, raw_col * gamma, atol=1e-6)
    else:
        assert np.allclose(w_j, raw_col, atol=1e-6)

    # Matched-norm directional ablation injects exact L2 norm eps at marked position only
    input_ids = torch.randint(0, 32, (2, 7))
    with torch.inference_mode():
        clean_logits = model(input_ids=input_ids).logits.float()

    u_dir = w_j / np.linalg.norm(w_j)
    eps = 0.75
    abl_logits = adapter.ablate_matched_norm_direction_fp32(
        input_ids=input_ids,
        layer=1,
        out_dir_unit=u_dir,
        token_positions=([1], [4]),
        eps=eps,
    )
    # Batch 0 is untouched -> bit-exact; batch 1 at t!=4 is untouched; batch 1 at t=4 changes
    assert torch.equal(abl_logits[0], clean_logits[0])
    assert torch.equal(abl_logits[1, :4], clean_logits[1, :4])
    assert torch.equal(abl_logits[1, 5:], clean_logits[1, 5:])
    assert not torch.equal(abl_logits[1, 4], clean_logits[1, 4])


def test_adaptive_ward_select_k_monosemantic_vs_multimode():
    """adaptive_ward_select_k distinguishes K*=1 (monosemantic/noise) from K*=2 and K*=3."""
    rng = np.random.default_rng(203)
    d = 32

    # Case 1: Isotropic noise -> K* = 1
    X_noise_clu = rng.standard_normal((80, d))
    X_noise_ev = rng.standard_normal((80, d))
    res_noise = adaptive_ward_select_k(X_noise_clu, X_noise_ev, k_max=5, min_cluster_size=4)
    assert res_noise["k_star"] == 1

    # Case 2: Single tight unimodal (monosemantic) cluster -> K* = 1
    mu0 = np.zeros(d)
    mu0[0] = 1.0
    X_mono_clu = mu0 + 0.15 * rng.standard_normal((80, d))
    X_mono_ev = mu0 + 0.15 * rng.standard_normal((80, d))
    res_mono = adaptive_ward_select_k(X_mono_clu, X_mono_ev, k_max=5, min_cluster_size=4)
    assert res_mono["k_star"] == 1

    # Case 3: 2 well-separated orthogonal modes -> K* = 2
    mu1 = np.zeros(d)
    mu1[1] = 1.0
    X_2_clu = np.vstack([mu0 + 0.15 * rng.standard_normal((40, d)), mu1 + 0.15 * rng.standard_normal((40, d))])
    X_2_ev = np.vstack([mu0 + 0.15 * rng.standard_normal((40, d)), mu1 + 0.15 * rng.standard_normal((40, d))])
    res_2 = adaptive_ward_select_k(X_2_clu, X_2_ev, k_max=5, min_cluster_size=4)
    assert res_2["k_star"] == 2

    # Case 4: 3 well-separated orthogonal modes -> K* = 3
    mu2 = np.zeros(d)
    mu2[2] = 1.0
    X_3_clu = np.vstack([
        mu0 + 0.15 * rng.standard_normal((30, d)),
        mu1 + 0.15 * rng.standard_normal((30, d)),
        mu2 + 0.15 * rng.standard_normal((30, d)),
    ])
    X_3_ev = np.vstack([
        mu0 + 0.15 * rng.standard_normal((30, d)),
        mu1 + 0.15 * rng.standard_normal((30, d)),
        mu2 + 0.15 * rng.standard_normal((30, d)),
    ])
    res_3 = adaptive_ward_select_k(X_3_clu, X_3_ev, k_max=5, min_cluster_size=4)
    assert res_3["k_star"] == 3


def test_bounded_i_marked_zero_mean_null_stability():
    """bounded_i_marked stays strictly bounded when mean(a_clean) == 0."""
    a_clean = np.array([-2.0, -1.0, 1.0, 2.0], dtype=np.float64)  # exact zero mean!
    a_abl = a_clean + np.array([0.05, -0.05, 0.05, -0.05], dtype=np.float64)
    val = bounded_i_marked(a_clean, a_abl, sign=1.0)
    assert np.isfinite(val)
    assert abs(val) < 0.05

    # Sign handling for negative pole
    a_neg_clean = np.array([-3.0, -2.5, -3.5], dtype=np.float64)
    a_neg_abl = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    assert np.isclose(bounded_i_marked(a_neg_clean, a_neg_abl, sign=-1.0), 1.0, atol=1e-5)
