"""Exact fp32/fp64 activation decomposition, Procrustes alignment, and cross-checkpoint grafting.

Implements:
  - eval_activation_fp32: exact GELU (erf or tanh) and SwiGLU activation evaluation
  - shapley_decompose_fp32: exact fp64-internal 2-player Shapley (closure_err < 1e-10),
    SwiGLU 4-way bilinear midpoint identity, and cosine-angle vs scale decomposition
  - angular_shapley_decompose_fp64: radial-scale-invariant unit-sphere 2-player Shapley
  - fit_procrustes_fp64 / procrustes_oos_r2_fp64 / apply_procrustes_to_weights /
    apply_procrustes_to_states: orthogonal Procrustes alignment in fp64
  - haar_fisher_bpr_prediction: exact analytical Haar-Fisher small-perturbation BPR_kl identity
  - cross_checkpoint_grafting_auroc: G(t_w, t_h) AUROC evaluation
"""
from __future__ import annotations

import math
import warnings
from typing import Dict, Literal, Optional

import numpy as np
from scipy.special import erf, expit
from scipy.stats import rankdata

from .schema import (
    MLPWeightsFP32,
    ShapleyDecomposition,
)

_SQRT_2 = np.float32(math.sqrt(2.0))
_SQRT_2_OVER_PI = np.float32(math.sqrt(2.0 / math.pi))
_GELU_TANH_C = np.float32(0.044715)

_SQRT_2_64 = math.sqrt(2.0)
_SQRT_2_OVER_PI_64 = math.sqrt(2.0 / math.pi)
_GELU_TANH_C_64 = 0.044715


def _gelu_fp32(z: np.ndarray, approx: Literal["none", "tanh"] = "none") -> np.ndarray:
    z32 = np.asarray(z, dtype=np.float32)
    if approx == "none":
        return (np.float32(0.5) * z32 * (np.float32(1.0) + erf(z32 / _SQRT_2))).astype(np.float32)
    if approx == "tanh":
        inner = _SQRT_2_OVER_PI * (z32 + _GELU_TANH_C * (z32 * z32 * z32))
        return (np.float32(0.5) * z32 * (np.float32(1.0) + np.tanh(inner))).astype(np.float32)
    raise ValueError(f"Unsupported gelu_approx: {approx!r} (expected 'none' or 'tanh')")


def _silu_fp32(g: np.ndarray) -> np.ndarray:
    g32 = np.asarray(g, dtype=np.float32)
    return (g32 * expit(g32)).astype(np.float32)


def _gelu_fp64(z: np.ndarray, approx: Literal["none", "tanh"] = "none") -> np.ndarray:
    z64 = np.asarray(z, dtype=np.float64)
    if approx == "none":
        return 0.5 * z64 * (1.0 + erf(z64 / _SQRT_2_64))
    if approx == "tanh":
        inner = _SQRT_2_OVER_PI_64 * (z64 + _GELU_TANH_C_64 * (z64 * z64 * z64))
        return 0.5 * z64 * (1.0 + np.tanh(inner))
    raise ValueError(f"Unsupported gelu_approx: {approx!r} (expected 'none' or 'tanh')")


def _silu_fp64(g: np.ndarray) -> np.ndarray:
    g64 = np.asarray(g, dtype=np.float64)
    return g64 * expit(g64)


def _eval_activation_fp64(
    arch: Literal["gelu_bias", "swiglu"],
    h64: np.ndarray,
    w_in: Optional[np.ndarray] = None,
    b_in: float = 0.0,
    w_g: Optional[np.ndarray] = None,
    w_u: Optional[np.ndarray] = None,
    gelu_approx: Literal["none", "tanh"] = "none",
) -> np.ndarray:
    if arch == "gelu_bias":
        assert w_in is not None
        z = np.matmul(h64, w_in) + float(b_in)
        return _gelu_fp64(z, approx=gelu_approx)
    if arch == "swiglu":
        assert w_g is not None and w_u is not None
        g = np.matmul(h64, w_g)
        u = np.matmul(h64, w_u)
        return _silu_fp64(g) * u
    raise ValueError(f"Unsupported MLP architecture: {arch!r}")


def eval_activation_fp32(
    W: MLPWeightsFP32,
    h: np.ndarray,
    gelu_approx: Literal["none", "tanh"] = "none",
) -> np.ndarray:
    """Evaluate single-neuron MLP post-nonlinearity activation strictly in fp32."""
    h32 = np.asarray(h, dtype=np.float32)
    if W.arch == "gelu_bias":
        if W.w_in is None:
            raise ValueError("MLPWeightsFP32(arch='gelu_bias') requires w_in")
        w = np.asarray(W.w_in, dtype=np.float32)
        b = np.float32(W.b_in)
        z = np.matmul(h32, w) + b
        return _gelu_fp32(z, approx=gelu_approx)

    if W.arch == "swiglu":
        if W.w_g is None or W.w_u is None:
            raise ValueError("MLPWeightsFP32(arch='swiglu') requires both w_g and w_u")
        w_g = np.asarray(W.w_g, dtype=np.float32)
        w_u = np.asarray(W.w_u, dtype=np.float32)
        g = np.matmul(h32, w_g)
        u = np.matmul(h32, w_u)
        return (_silu_fp32(g) * u).astype(np.float32)

    raise ValueError(f"Unsupported MLP architecture: {W.arch!r}")


def _cosine_scale_decompose_fp64(
    arch: Literal["gelu_bias", "swiglu"],
    h1_64: np.ndarray,
    h2_64: np.ndarray,
    f11: np.ndarray,
    f22: np.ndarray,
    w1_in: Optional[np.ndarray] = None,
    b1_in: float = 0.0,
    w2_in: Optional[np.ndarray] = None,
    b2_in: float = 0.0,
    wg1: Optional[np.ndarray] = None,
    wu1: Optional[np.ndarray] = None,
    wg2: Optional[np.ndarray] = None,
    wu2: Optional[np.ndarray] = None,
    gelu_approx: Literal["none", "tanh"] = "none",
    eps: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact fp64 2-player Shapley decomposition into cosine-angle (delta_cos) vs scale (delta_scale)."""
    nh1 = np.linalg.norm(h1_64, axis=-1)
    nh2 = np.linalg.norm(h2_64, axis=-1)

    if arch == "gelu_bias":
        assert w1_in is not None and w2_in is not None
        r1 = float(np.linalg.norm(w1_in)) * nh1
        r2 = float(np.linalg.norm(w2_in)) * nh2
        c1 = np.matmul(h1_64, w1_in) / np.maximum(r1, eps)
        c2 = np.matmul(h2_64, w2_in) / np.maximum(r2, eps)

        f_c2_r1 = _gelu_fp64(r1 * c2 + b1_in, approx=gelu_approx)
        f_c1_r2 = _gelu_fp64(r2 * c1 + b2_in, approx=gelu_approx)
    else:
        assert wg1 is not None and wu1 is not None and wg2 is not None and wu2 is not None
        rg1 = float(np.linalg.norm(wg1)) * nh1
        ru1 = float(np.linalg.norm(wu1)) * nh1
        rg2 = float(np.linalg.norm(wg2)) * nh2
        ru2 = float(np.linalg.norm(wu2)) * nh2

        cg1 = np.matmul(h1_64, wg1) / np.maximum(rg1, eps)
        cu1 = np.matmul(h1_64, wu1) / np.maximum(ru1, eps)
        cg2 = np.matmul(h2_64, wg2) / np.maximum(rg2, eps)
        cu2 = np.matmul(h2_64, wu2) / np.maximum(ru2, eps)

        f_c2_r1 = _silu_fp64(rg1 * cg2) * (ru1 * cu2)
        f_c1_r2 = _silu_fp64(rg2 * cg1) * (ru2 * cu1)

    delta_cos = 0.5 * ((f_c2_r1 - f11) + (f22 - f_c1_r2))
    delta_scale = 0.5 * ((f_c1_r2 - f11) + (f22 - f_c2_r1))
    return delta_cos.astype(np.float32), delta_scale.astype(np.float32)


def _shapley_core_fp64(
    arch: Literal["gelu_bias", "swiglu"],
    h1_64: np.ndarray,
    h2_64: np.ndarray,
    w1_in: Optional[np.ndarray] = None,
    b1_in: float = 0.0,
    w2_in: Optional[np.ndarray] = None,
    b2_in: float = 0.0,
    wg1: Optional[np.ndarray] = None,
    wu1: Optional[np.ndarray] = None,
    wg2: Optional[np.ndarray] = None,
    wu2: Optional[np.ndarray] = None,
    gelu_approx: Literal["none", "tanh"] = "none",
    eps: float = 1e-8,
) -> ShapleyDecomposition:
    """Internal fp64 Shapley counterfactual engine returning fp32 arrays & fp64 closure_err."""
    f11 = _eval_activation_fp64(arch, h1_64, w1_in, b1_in, wg1, wu1, gelu_approx=gelu_approx)
    f22 = _eval_activation_fp64(arch, h2_64, w2_in, b2_in, wg2, wu2, gelu_approx=gelu_approx)
    f21 = _eval_activation_fp64(arch, h1_64, w2_in, b2_in, wg2, wu2, gelu_approx=gelu_approx)
    f12 = _eval_activation_fp64(arch, h2_64, w1_in, b1_in, wg1, wu1, gelu_approx=gelu_approx)

    delta_a_64 = f22 - f11
    delta_weight_64 = 0.5 * ((f21 - f11) + (f22 - f12))
    delta_upstream_64 = 0.5 * ((f12 - f11) + (f22 - f21))
    interaction_64 = f22 - f21 - f12 + f11
    closure_err = float(np.max(np.abs((delta_weight_64 + delta_upstream_64) - delta_a_64)))

    denom = delta_a_64 + np.where(delta_a_64 >= 0.0, float(eps), -float(eps))
    r_frozen_64 = (f12 - f11) / denom

    delta_wt_g = None
    delta_wt_u = None
    delta_up_g = None
    delta_up_u = None

    if arch == "swiglu":
        assert wg1 is not None and wu1 is not None and wg2 is not None and wu2 is not None
        s11 = _silu_fp64(np.matmul(h1_64, wg1))
        s22 = _silu_fp64(np.matmul(h2_64, wg2))
        s21 = _silu_fp64(np.matmul(h1_64, wg2))
        s12 = _silu_fp64(np.matmul(h2_64, wg1))

        u11 = np.matmul(h1_64, wu1)
        u22 = np.matmul(h2_64, wu2)
        u21 = np.matmul(h1_64, wu2)
        u12 = np.matmul(h2_64, wu1)

        u_bar = 0.5 * (u11 + u22)
        s_bar = 0.5 * (s11 + s22)

        ds_wt = 0.5 * ((s21 - s11) + (s22 - s12))
        ds_up = 0.5 * ((s12 - s11) + (s22 - s21))
        du_wt = 0.5 * ((u21 - u11) + (u22 - u12))
        du_up = 0.5 * ((u12 - u11) + (u22 - u21))

        delta_wt_g = (u_bar * ds_wt).astype(np.float32)
        delta_up_g = (u_bar * ds_up).astype(np.float32)
        delta_wt_u = (s_bar * du_wt).astype(np.float32)
        delta_up_u = (s_bar * du_up).astype(np.float32)

    delta_cos, delta_scale = _cosine_scale_decompose_fp64(
        arch=arch,
        h1_64=h1_64,
        h2_64=h2_64,
        f11=f11,
        f22=f22,
        w1_in=w1_in,
        b1_in=b1_in,
        w2_in=w2_in,
        b2_in=b2_in,
        wg1=wg1,
        wu1=wu1,
        wg2=wg2,
        wu2=wu2,
        gelu_approx=gelu_approx,
    )

    return ShapleyDecomposition(
        delta_a=delta_a_64.astype(np.float32),
        delta_weight=delta_weight_64.astype(np.float32),
        delta_upstream=delta_upstream_64.astype(np.float32),
        interaction=interaction_64.astype(np.float32),
        closure_err=closure_err,
        r_frozen=r_frozen_64.astype(np.float32),
        delta_wt_g=delta_wt_g,
        delta_wt_u=delta_wt_u,
        delta_up_g=delta_up_g,
        delta_up_u=delta_up_u,
        delta_cos=delta_cos,
        delta_scale=delta_scale,
    )


def shapley_decompose_fp32(
    W1: MLPWeightsFP32,
    h1: np.ndarray,
    W2: MLPWeightsFP32,
    h2: np.ndarray,
    gelu_approx: Literal["none", "tanh"] = "none",
    eps: float = 1e-8,
) -> ShapleyDecomposition:
    """Exact 2-player Shapley decomposition computed internally in fp64 (returning fp32 arrays).

    Guarantees fp64 closure_err < 1e-10 even when |a| ~ 100.
    """
    if W1.arch != W2.arch:
        raise ValueError(f"Mismatched architectures: {W1.arch!r} vs {W2.arch!r}")

    h1_64 = np.asarray(h1, dtype=np.float64)
    h2_64 = np.asarray(h2, dtype=np.float64)
    if h1_64.shape != h2_64.shape:
        raise ValueError(f"h1 and h2 must have identical shape, got {h1_64.shape} vs {h2_64.shape}")

    if W1.arch == "gelu_bias":
        if W1.w_in is None or W2.w_in is None:
            raise ValueError("MLPWeightsFP32(arch='gelu_bias') requires w_in")
        return _shapley_core_fp64(
            arch="gelu_bias",
            h1_64=h1_64,
            h2_64=h2_64,
            w1_in=np.asarray(W1.w_in, dtype=np.float64),
            b1_in=float(W1.b_in),
            w2_in=np.asarray(W2.w_in, dtype=np.float64),
            b2_in=float(W2.b_in),
            gelu_approx=gelu_approx,
            eps=eps,
        )

    if W1.w_g is None or W1.w_u is None or W2.w_g is None or W2.w_u is None:
        raise ValueError("MLPWeightsFP32(arch='swiglu') requires both w_g and w_u")
    return _shapley_core_fp64(
        arch="swiglu",
        h1_64=h1_64,
        h2_64=h2_64,
        wg1=np.asarray(W1.w_g, dtype=np.float64),
        wu1=np.asarray(W1.w_u, dtype=np.float64),
        wg2=np.asarray(W2.w_g, dtype=np.float64),
        wu2=np.asarray(W2.w_u, dtype=np.float64),
        gelu_approx=gelu_approx,
        eps=eps,
    )


def _unit_rows_fp64(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    safe = np.where(norms > eps, norms, 1.0)
    out = arr / safe
    return np.where(norms > eps, out, 0.0)


def _unit_vec_fp64(v: np.ndarray, eps: float = 1e-12) -> tuple[np.ndarray, float]:
    arr = np.asarray(v, dtype=np.float64)
    nrm = float(np.linalg.norm(arr))
    if nrm <= eps:
        return np.zeros_like(arr), 1.0
    return arr / nrm, nrm


def angular_shapley_decompose_fp64(
    W1: MLPWeightsFP32,
    h1: np.ndarray,
    W2: MLPWeightsFP32,
    h2: np.ndarray,
    gelu_approx: Literal["none", "tanh"] = "none",
    eps: float = 1e-8,
) -> ShapleyDecomposition:
    """Radial-scale-invariant angular Shapley decomposition on the unit sphere in fp64.

    L2-normalizes h1, h2 (h / ||h||) and input weight vectors (w / ||w||) before running
    exact 2-player Shapley + r_frozen, completely stripping away Post-Norm radial scale
    contraction or expansion.
    """
    if W1.arch != W2.arch:
        raise ValueError(f"Mismatched architectures: {W1.arch!r} vs {W2.arch!r}")

    h1_hat = _unit_rows_fp64(h1)
    h2_hat = _unit_rows_fp64(h2)
    if h1_hat.shape != h2_hat.shape:
        raise ValueError(f"h1 and h2 must have identical shape, got {h1_hat.shape} vs {h2_hat.shape}")

    if W1.arch == "gelu_bias":
        if W1.w_in is None or W2.w_in is None:
            raise ValueError("MLPWeightsFP32(arch='gelu_bias') requires w_in")
        w1_hat, n1 = _unit_vec_fp64(W1.w_in)
        w2_hat, n2 = _unit_vec_fp64(W2.w_in)
        return _shapley_core_fp64(
            arch="gelu_bias",
            h1_64=h1_hat,
            h2_64=h2_hat,
            w1_in=w1_hat,
            b1_in=float(W1.b_in) / n1,
            w2_in=w2_hat,
            b2_in=float(W2.b_in) / n2,
            gelu_approx=gelu_approx,
            eps=eps,
        )

    if W1.w_g is None or W1.w_u is None or W2.w_g is None or W2.w_u is None:
        raise ValueError("MLPWeightsFP32(arch='swiglu') requires both w_g and w_u")
    wg1_hat, _ = _unit_vec_fp64(W1.w_g)
    wu1_hat, _ = _unit_vec_fp64(W1.w_u)
    wg2_hat, _ = _unit_vec_fp64(W2.w_g)
    wu2_hat, _ = _unit_vec_fp64(W2.w_u)
    return _shapley_core_fp64(
        arch="swiglu",
        h1_64=h1_hat,
        h2_64=h2_hat,
        wg1=wg1_hat,
        wu1=wu1_hat,
        wg2=wg2_hat,
        wu2=wu2_hat,
        gelu_approx=gelu_approx,
        eps=eps,
    )


def fit_procrustes_fp64(H1: np.ndarray, H2: np.ndarray) -> np.ndarray:
    """Solve orthogonal Procrustes Q* = argmin_{Q^T Q = I} ||H2 - H1 Q||_F strictly in fp64.

    Args:
        H1: [N, d] source representations (checkpoint 1)
        H2: [N, d] target representations (checkpoint 2)

    Returns:
        Q: [d, d] fp64 orthogonal matrix minimizing ||H2 - H1 Q||_F
    """
    X1 = np.asarray(H1, dtype=np.float64)
    X2 = np.asarray(H2, dtype=np.float64)
    if X1.ndim != 2 or X2.ndim != 2 or X1.shape != X2.shape:
        raise ValueError(f"H1 and H2 must be 2D arrays of matching shape, got {X1.shape} vs {X2.shape}")
    if X1.shape[0] < X1.shape[1]:
        warnings.warn(
            f"fit_procrustes_fp64 called with rank-deficient sample count N={X1.shape[0]} < d={X1.shape[1]}; "
            "orthogonal alignment may overfit null directions.",
            RuntimeWarning,
            stacklevel=2,
        )
    m = X1.T @ X2
    if m.shape[0] >= 512:
        try:
            import torch
            if torch.cuda.is_available():
                m_t = torch.from_numpy(m).to(device="cuda", dtype=torch.float64)
                u_t, _, vh_t = torch.linalg.svd(m_t, full_matrices=True)
                q = (u_t @ vh_t).cpu().numpy()
                del m_t, u_t, vh_t
                return np.ascontiguousarray(q, dtype=np.float64)
        except Exception:
            pass
    u, _, vt = np.linalg.svd(m, full_matrices=True)
    q = u @ vt
    return np.ascontiguousarray(q, dtype=np.float64)


def procrustes_oos_r2_fp64(
    H1_eval: np.ndarray,
    H2_eval: np.ndarray,
    Q: np.ndarray,
) -> float:
    """Compute held-out Procrustes alignment R^2 in fp64.

    R^2 = 1 - ||H2_eval - H1_eval @ Q||_F^2 / ||H2_eval - mean(H2_eval)||_F^2.
    Emits a RuntimeWarning when H1_eval has fewer rows than columns (rank-deficient).
    """
    X1 = np.asarray(H1_eval, dtype=np.float64)
    X2 = np.asarray(H2_eval, dtype=np.float64)
    q64 = np.asarray(Q, dtype=np.float64)
    if X1.ndim != 2 or X2.ndim != 2 or X1.shape != X2.shape:
        raise ValueError(f"H1_eval and H2_eval must be 2D arrays of matching shape, got {X1.shape} vs {X2.shape}")
    d = X1.shape[1]
    if q64.shape != (d, d):
        raise ValueError(f"Q must have shape {(d, d)}, got {q64.shape}")
    if X1.shape[0] < d:
        warnings.warn(
            f"procrustes_oos_r2_fp64 called with rank-deficient N={X1.shape[0]} < d={d}.",
            RuntimeWarning,
            stacklevel=2,
        )

    pred = X1 @ q64
    ss_res = float(np.sum((X2 - pred) ** 2))
    mean_x2 = np.mean(X2, axis=0, keepdims=True)
    ss_tot = float(np.sum((X2 - mean_x2) ** 2))
    if ss_tot <= 1e-15:
        return 1.0 if ss_res <= 1e-15 else 0.0
    return float(1.0 - ss_res / ss_tot)


def haar_fisher_bpr_prediction(
    a_vec: np.ndarray,
    M_diag: Optional[np.ndarray],
    M_full: np.ndarray,
) -> Dict[str, float]:
    """Exact analytical small-perturbation Haar-Fisher BPR_kl identity.

    Under quadratic KL(q) = 0.5 * (a^T q)^2 * (q^T M q) for symmetric PSD M:
      E_q[KL]      = (||a||^2 * tr(M) + 2 * a^T M a) / (2 * d * (d + 2))
      E_native[KL] = sum_j (a_j^2 * M_jj) / (2 * d)
      BPR_kl_pred  = E_native[KL] / E_q[KL]

    Supports 1D a_vec [d] or 2D batch a_vec [N, d] (returns sample-averaged expectations).
    """
    m_full = np.asarray(M_full, dtype=np.float64)
    if m_full.ndim != 2 or m_full.shape[0] != m_full.shape[1]:
        raise ValueError(f"M_full must be square 2D [d, d], got shape {m_full.shape}")
    d = m_full.shape[0]
    if d <= 0:
        raise ValueError("M_full must be non-empty")

    m_diag = np.diag(m_full).copy() if M_diag is None else np.asarray(M_diag, dtype=np.float64)
    if m_diag.ndim != 1 or m_diag.shape[0] != d:
        raise ValueError(f"M_diag must be 1D of length {d}, got shape {m_diag.shape}")

    a = np.asarray(a_vec, dtype=np.float64)
    if a.ndim == 1:
        if a.shape[0] != d:
            raise ValueError(f"a_vec length {a.shape[0]} != d={d}")
        a_2d = a[None, :]
    elif a.ndim == 2:
        if a.shape[1] != d:
            raise ValueError(f"a_vec last dim {a.shape[1]} != d={d}")
        a_2d = a
    else:
        raise ValueError(f"a_vec must be 1D or 2D, got shape {a.shape}")

    tr_m = float(np.trace(m_full))
    norm_a2 = np.sum(a_2d * a_2d, axis=1)
    quad = np.einsum("ni,ij,nj->n", a_2d, m_full, a_2d)

    e_haar = float(np.mean((norm_a2 * tr_m + 2.0 * quad) / (2.0 * d * (d + 2.0))))
    e_native = float(np.mean(np.sum((a_2d * a_2d) * m_diag[None, :], axis=1) / (2.0 * d)))
    bpr_pred = float(e_native / max(e_haar, 1e-15))

    return {
        "e_native_kl": e_native,
        "e_haar_kl": e_haar,
        "bpr_kl_pred": bpr_pred,
        "d": float(d),
    }


def apply_procrustes_to_weights(W2: MLPWeightsFP32, Q: np.ndarray) -> MLPWeightsFP32:
    """Pull checkpoint-2 weights W2 into checkpoint-1's frame using Q* from fit_procrustes_fp64(H1, H2).

    Since H2 ≈ H1 Q, we have (H1 Q) w2 = H1 (Q w2), so w2_aligned = Q @ w2.
    Combined with H2_aligned = H2 @ Q.T, activation f(W2_aligned, H2_aligned) == f(W2, H2) identically.
    """
    q64 = np.asarray(Q, dtype=np.float64)
    if q64.ndim != 2 or q64.shape[0] != q64.shape[1]:
        raise ValueError(f"Q must be a square 2D orthogonal matrix, got shape {q64.shape}")

    if W2.arch == "gelu_bias":
        if W2.w_in is None:
            raise ValueError("MLPWeightsFP32(arch='gelu_bias') requires w_in")
        w_aligned = (q64 @ np.asarray(W2.w_in, dtype=np.float64)).astype(np.float32)
        return MLPWeightsFP32(arch="gelu_bias", w_in=w_aligned, b_in=float(W2.b_in))

    if W2.arch == "swiglu":
        if W2.w_g is None or W2.w_u is None:
            raise ValueError("MLPWeightsFP32(arch='swiglu') requires both w_g and w_u")
        wg_aligned = (q64 @ np.asarray(W2.w_g, dtype=np.float64)).astype(np.float32)
        wu_aligned = (q64 @ np.asarray(W2.w_u, dtype=np.float64)).astype(np.float32)
        return MLPWeightsFP32(arch="swiglu", w_g=wg_aligned, w_u=wu_aligned)

    raise ValueError(f"Unsupported MLP architecture: {W2.arch!r}")


def apply_procrustes_to_states(H2: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Pull checkpoint-2 hidden states H2 into checkpoint-1's frame: H2_aligned = H2 @ Q.T."""
    q64 = np.asarray(Q, dtype=np.float64)
    h2_64 = np.asarray(H2, dtype=np.float64)
    return (h2_64 @ q64.T).astype(np.float32)


def cross_checkpoint_grafting_auroc(
    W_t: MLPWeightsFP32,
    h_target: np.ndarray,
    is_mode_mask: np.ndarray,
    gelu_approx: Literal["none", "tanh"] = "none",
    pole_sign: int = 1,
) -> float:
    """Compute cross-checkpoint grafting AUROC G(t_w, t_h) using exact Mann-Whitney U ranks."""
    y = np.asarray(is_mode_mask, dtype=bool)
    if y.ndim != 1:
        raise ValueError(f"is_mode_mask must be 1D, got shape {y.shape}")
    n_pos = int(np.sum(y))
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        raise ValueError(f"is_mode_mask must contain both True and False entries (n_pos={n_pos}, n_neg={n_neg})")

    scores = eval_activation_fp32(W_t, h_target, gelu_approx=gelu_approx).astype(np.float64)
    if scores.shape != y.shape:
        raise ValueError(f"Evaluated scores shape {scores.shape} != mask shape {y.shape}")
    if pole_sign < 0:
        scores = -scores

    ranks = rankdata(scores, method="average")
    u_stat = float(np.sum(ranks[y]) - n_pos * (n_pos + 1) / 2.0)
    return float(u_stat / (n_pos * n_neg))
