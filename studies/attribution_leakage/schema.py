"""Schema constants, exact Theorem 1* Bessel-K0 predictor, empirical frame metrics,
mean-centered logit grading, and paired Rademacher odd/even decomposition for U1.

All numerical math runs strictly in fp32 / fp64.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from scipy import integrate, optimize, special

from studies.wave3_frontier.run_plato_basis_v2 import (
    PrecomputedPromptGrade,
    grade_next_logits_fast,
)

U1_SCHEMA_VERSION: str = "u1.0"


# ===========================================================================
# 1. Exact Bessel-K0 + Write-Space Norm-Saturation + Sigma_W Theorem 1* Law
# ===========================================================================


def _k0_one_sided_tail(t: float) -> float:
    """Compute `(1 / pi) * int_t^inf K_0(z) dz` to ~1e-15 accuracy with zero SciPy warnings.

    Uses the exponentially scaled Bessel function `k0e(z) = exp(z) * K_0(z)`:
        int_t^inf K_0(z) dz = exp(-t) * int_0^inf exp(-u) * k0e(t + u) du,
    splitting `[0, 1]` and `[1, 45]` so the logarithmic singularity at `t -> 0+`
    and the exponential tail both integrate cleanly without roundoff warnings.
    """
    if t <= 0.0:
        return 0.5
    if t > 700.0:
        return 0.0

    def _integrand(u: float) -> float:
        return math.exp(-u) * float(special.k0e(t + u))

    v1, _ = integrate.quad(_integrand, 0.0, 1.0, epsabs=1e-14, epsrel=1e-13, limit=100)
    v2, _ = integrate.quad(_integrand, 1.0, 45.0, epsabs=1e-14, epsrel=1e-13, limit=100)
    return math.exp(-t) * (v1 + v2) / math.pi


def _solve_k0_tail_threshold(p: float) -> float:
    """Solve `(1 / pi) * int_t^inf K_0(z) dz = p` for `p in (0, 0.5]`."""
    if p <= 0.0:
        return 100.0
    if p >= 0.5:
        return 0.0
    hi = 1.0
    while _k0_one_sided_tail(hi) > p and hi < 650.0:
        hi *= 2.0
    if _k0_one_sided_tail(hi) > p:
        return hi
    return float(
        optimize.brentq(
            lambda t: _k0_one_sided_tail(t) - p,
            0.0,
            hi,
            xtol=1e-13,
            rtol=1e-13,
        )
    )


def bessel_alpha_k(D_eff: float, k: int) -> dict[str, float]:
    """Exact Bessel-K0 signed top-k selection coefficient `alpha_k(D_eff)`.

    For i.i.d. standard normals `X_j, Y_j ~ N(0, 1)` (`j = 1..D_eff`), the signed product
    `Z_j = X_j Y_j` has density `p(z) = (1/pi) K_0(|z|)`. For `f = k / D_eff in (0, 0.5]`,
    solves the one-sided tail equation:
        (1 / pi) * int_{t_k}^inf K_0(z) dz = f
    and returns:
        alpha_k = ((1 / pi) * t_k * K_1(t_k)) / sqrt((1 / pi) * t_k * K_0(t_k) + f).

    Cleanly handles all boundary / large-k regimes:
      - `k <= 0` or `D_eff <= 0`: `alpha_k = 0.0`, `f = 0.0`.
      - `f in (0.5, 1.0)`: negative threshold `t_k = -s_k` with `s_k` solving tail `1 - f`,
        giving exact `E[Z 1_{Z > -s_k}] = (1/pi) s_k K_1(s_k)` and
        `E[Y^2 1_{Z > -s_k}] = f - (1/pi) s_k K_0(s_k)`.
      - `k >= D_eff` (`f >= 1.0`): all atoms selected, so `alpha_k = 0.0`, `f = 1.0`.
    """
    d_eff = float(D_eff)
    if d_eff <= 0.0 or int(k) <= 0:
        return {"t_k": 100.0, "alpha_k": 0.0, "f": 0.0}

    f = float(k) / d_eff
    if f >= 1.0:
        return {"t_k": -100.0, "alpha_k": 0.0, "f": 1.0}

    if abs(f - 0.5) <= 1e-14:
        # Exact limit as t_k -> 0+: t K_1(t) -> 1, t K_0(t) -> 0
        return {
            "t_k": 0.0,
            "alpha_k": float(math.sqrt(2.0) / math.pi),
            "f": 0.5,
        }

    if f < 0.5:
        t_k = _solve_k0_tail_threshold(f)
        if t_k <= 1e-12:
            num = 1.0 / math.pi
            den = math.sqrt(f)
        else:
            num = (1.0 / math.pi) * t_k * float(special.k1(t_k))
            den = math.sqrt(max((1.0 / math.pi) * t_k * float(special.k0(t_k)) + f, 1e-30))
        return {"t_k": float(t_k), "alpha_k": float(num / den), "f": float(f)}

    # f in (0.5, 1.0): threshold t_k = -s_k < 0
    q = 1.0 - f
    s_k = _solve_k0_tail_threshold(q)
    if s_k <= 1e-12:
        num = 1.0 / math.pi
        den = math.sqrt(f)
    else:
        num = (1.0 / math.pi) * s_k * float(special.k1(s_k))
        # E[Y^2 1_{Z > -s_k}] = 1 - E[Y^2 1_{Z > s_k}] = f - (1/pi) s_k K_0(s_k)
        den_sq = max(f - (1.0 / math.pi) * s_k * float(special.k0(s_k)), 1e-30)
        den = math.sqrt(den_sq)
    return {"t_k": float(-s_k), "alpha_k": float(num / den), "f": float(f)}


def predict_theorem1_star_cosine(
    d: int,
    D_eff: float,
    k: int,
    cos_sg_grad: float = 1.0,
    lam_eff: float | None = None,
) -> dict[str, float]:
    """Exact Theorem 1* predicted cosine between signed top-k pure-noise write and `grad_h f`.

    In a frame `W` with Gram operator `Sigma_W = W W^T` and effective eigenvalue
    `lam_eff = ||Sigma_W g||^2 / (g^T Sigma_W g)` (isotropic tight frame: `lam_eff = D_eff / d`),
    let `R = sqrt(lam_eff) * alpha_k(D_eff)`. Decomposing `c_S` in `R^D` along `u = W^T g`
    and its complement gives exact write-space squared norm:
        E[||W c_S||^2] = ||c_S||^2 * (1 + max(0, 1 - 1 / lam_eff) * R^2),
    yielding the norm-saturated Theorem 1* law:
        pred_cos = cos(Sigma_W g_method, grad_h f) * R / sqrt(1 + max(0, 1 - 1 / lam_eff) * R^2).

    Note: At `D_eff = d` (`lam_eff = 1`, orthonormal basis), `1 - 1 / lam_eff = 0`, recovering
    exact `pred_cos = cos_sg_grad * alpha_k(d)` with zero write-space saturation.
    At `d = 4096, D_eff = 32768, k in (16, 64, 256)`, `pred_cos` evaluates to
    `0.1544, 0.2690, 0.4379` respectively.
    """
    d_i = int(d)
    if d_i <= 0:
        raise ValueError(f"d must be > 0, got {d}")
    d_eff = float(D_eff)
    bessel = bessel_alpha_k(d_eff, int(k))
    alpha_k = bessel["alpha_k"]

    lam = (d_eff / float(d_i)) if lam_eff is None else float(lam_eff)
    if lam <= 0.0:
        return {
            "d": float(d_i),
            "D_eff": d_eff,
            "k": float(k),
            "f": bessel["f"],
            "t_k": bessel["t_k"],
            "alpha_k": alpha_k,
            "lam_eff": lam,
            "R": 0.0,
            "sat_coeff": 0.0,
            "cos_sg_grad": float(cos_sg_grad),
            "pred_cos": 0.0,
        }

    R = math.sqrt(lam) * alpha_k
    sat_coeff = max(0.0, 1.0 - (1.0 / lam))
    pred_cos_unit = R / math.sqrt(1.0 + sat_coeff * R * R)
    pred_cos = float(cos_sg_grad) * pred_cos_unit
    return {
        "d": float(d_i),
        "D_eff": d_eff,
        "k": float(k),
        "f": bessel["f"],
        "t_k": bessel["t_k"],
        "alpha_k": alpha_k,
        "lam_eff": lam,
        "R": float(R),
        "sat_coeff": float(sat_coeff),
        "cos_sg_grad": float(cos_sg_grad),
        "pred_cos": float(pred_cos),
    }


def _mean_se(arr: np.ndarray) -> tuple[float, float]:
    """Compute finite mean and standard error (ddof=1 when n > 1)."""
    finite = arr[np.isfinite(arr)]
    n = int(finite.size)
    if n == 0:
        return float("nan"), float("nan")
    mean = float(np.mean(finite))
    se = float(np.std(finite, ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    return mean, se


@torch.no_grad()
def compute_empirical_frame_metrics(
    W_unit: torch.Tensor,
    g_method: torch.Tensor,
    g_eval: torch.Tensor,
    *,
    chunk_size: int = 32,
    include_per_item: bool = False,
) -> dict[str, Any]:
    """Compute empirical Sigma_W frame metrics in fp32 WITHOUT ever materializing `[D, D]`.

    Args:
        W_unit: Unit-column dictionary `[d, D]` (fp32 or cast to fp32).
        g_method: Attribution gradient `[N, d]` (or `[d]`).
        g_eval: Evaluation gradient `grad_h f` `[N, d]` (or `[d]`).
        chunk_size: Item micro-batch size for bounded peak memory at large `D`.
        include_per_item: If True, also attach `per_item_*` lists of floats.

    Returns:
        Dictionary of summary metrics (`lam_eff`, `cos_sg_grad`, `cos_g_grad`,
        `u_kurtosis`, `u_excess_kurtosis`, `u_raw_kurtosis`, `rayleigh_lam`, plus SEs).
    """
    if W_unit.ndim != 2:
        raise ValueError(f"Expected 2D W_unit [d, D], got shape {tuple(W_unit.shape)}")
    d, D = int(W_unit.shape[0]), int(W_unit.shape[1])

    gm = g_method.detach().float()
    ge = g_eval.detach().float()
    if gm.ndim == 1:
        gm = gm.unsqueeze(0)
    if ge.ndim == 1:
        ge = ge.unsqueeze(0)
    if gm.shape != ge.shape or gm.ndim != 2 or gm.shape[1] != d:
        raise ValueError(
            f"Incompatible shapes: W_unit={tuple(W_unit.shape)}, "
            f"g_method={tuple(gm.shape)}, g_eval={tuple(ge.shape)}"
        )

    n_items = int(gm.shape[0])
    dev = W_unit.device
    w_f = W_unit.detach().float()

    lam_eff_arr = np.empty(n_items, dtype=np.float64)
    rayleigh_arr = np.empty(n_items, dtype=np.float64)
    cos_sg_arr = np.empty(n_items, dtype=np.float64)
    cos_g_arr = np.empty(n_items, dtype=np.float64)
    kurt_arr = np.empty(n_items, dtype=np.float64)
    raw_kurt_arr = np.empty(n_items, dtype=np.float64)

    cs = max(1, int(chunk_size))
    for s0 in range(0, n_items, cs):
        s1 = min(n_items, s0 + cs)
        gm_c = gm[s0:s1].to(device=dev)  # [B, d]
        ge_c = ge[s0:s1].to(device=dev)  # [B, d]

        # u = W_unit^T g_method -> [B, D]; Sigma_W g_method = W_unit u -> [B, d]
        u_c = gm_c @ w_f  # [B, D]
        sg_c = u_c @ w_f.transpose(0, 1)  # [B, d]

        g_sg = u_c.pow(2).sum(dim=-1)  # [B] == g^T Sigma_W g
        sg_norm_sq = sg_c.pow(2).sum(dim=-1)  # [B] == ||Sigma_W g||^2
        gm_norm_sq = gm_c.pow(2).sum(dim=-1)  # [B]

        lam_c = sg_norm_sq / g_sg.clamp_min(1e-30)
        ray_c = g_sg / gm_norm_sq.clamp_min(1e-30)

        sg_norm = torch.sqrt(sg_norm_sq).clamp_min(1e-30)
        gm_norm = torch.sqrt(gm_norm_sq).clamp_min(1e-30)
        ge_norm = torch.linalg.norm(ge_c, dim=-1).clamp_min(1e-30)

        cos_sg_c = (sg_c * ge_c).sum(dim=-1) / (sg_norm * ge_norm)
        cos_g_c = (gm_c * ge_c).sum(dim=-1) / (gm_norm * ge_norm)

        # Centered Pearson kurtosis and raw fourth-moment ratio of u = W^T g_method
        u_mean = u_c.mean(dim=-1, keepdim=True)
        u_cent = u_c - u_mean
        m2 = u_cent.pow(2).mean(dim=-1).clamp_min(1e-30)
        m4 = u_cent.pow(4).mean(dim=-1)
        kurt_c = m4 / (m2 * m2)

        raw_m2 = u_c.pow(2).mean(dim=-1).clamp_min(1e-30)
        raw_m4 = u_c.pow(4).mean(dim=-1)
        raw_kurt_c = raw_m4 / (raw_m2 * raw_m2)

        lam_eff_arr[s0:s1] = lam_c.double().cpu().numpy()
        rayleigh_arr[s0:s1] = ray_c.double().cpu().numpy()
        cos_sg_arr[s0:s1] = cos_sg_c.double().cpu().numpy()
        cos_g_arr[s0:s1] = cos_g_c.double().cpu().numpy()
        kurt_arr[s0:s1] = kurt_c.double().cpu().numpy()
        raw_kurt_arr[s0:s1] = raw_kurt_c.double().cpu().numpy()

    lam_m, lam_se = _mean_se(lam_eff_arr)
    ray_m, ray_se = _mean_se(rayleigh_arr)
    csg_m, csg_se = _mean_se(cos_sg_arr)
    cg_m, cg_se = _mean_se(cos_g_arr)
    k_m, k_se = _mean_se(kurt_arr)
    rk_m, _ = _mean_se(raw_kurt_arr)

    res: dict[str, Any] = {
        "d": float(d),
        "D": float(D),
        "n_items": float(n_items),
        "lam_eff": lam_m,
        "lam_eff_se": lam_se,
        "rayleigh_lam": ray_m,
        "rayleigh_lam_se": ray_se,
        "cos_sg_grad": csg_m,
        "cos_sg_grad_se": csg_se,
        "cos_g_grad": cg_m,
        "cos_g_grad_se": cg_se,
        "u_kurtosis": k_m,
        "u_kurtosis_se": k_se,
        "u_excess_kurtosis": float(k_m - 3.0) if math.isfinite(k_m) else float("nan"),
        "u_raw_kurtosis": rk_m,
    }
    if include_per_item:
        res["per_item"] = {
            "lam_eff": lam_eff_arr.tolist(),
            "rayleigh_lam": rayleigh_arr.tolist(),
            "cos_sg_grad": cos_sg_arr.tolist(),
            "cos_g_grad": cos_g_arr.tolist(),
            "u_kurtosis": kurt_arr.tolist(),
            "u_raw_kurtosis": raw_kurt_arr.tolist(),
        }
    return res


# ===========================================================================
# 2. Mean-Centered Logits, U1 Grading, and Paired Rademacher Odd/Even Helpers
# ===========================================================================


def compute_mean_centered_logits(logits_fp32: torch.Tensor) -> torch.Tensor:
    """Return mean-centered logits `z - mean_v(z)` strictly in fp32."""
    z = logits_fp32.float()
    return z - z.mean(dim=-1, keepdim=True)


@torch.no_grad()
def grade_logits_u1(
    next_logits_fp32: torch.Tensor,
    gold_tids: Sequence[int],
    corrupt_tids: Sequence[int | None],
    grades: Sequence[PrecomputedPromptGrade],
    tokenizer: Any,
    eos_ids: set[int],
) -> dict[str, np.ndarray]:
    """Grade next-token logits `[B, V]` in fp32 for all U1 primary & secondary readouts.

    Computes:
      - `lp0`: `log_softmax(z)[gold_tid]`
      - `z_tilde_gold`: `(z - mean(z))[gold_tid]`
      - `neg_z_tilde_corrupt`: `-(z - mean(z))[corrupt_tid]` (`NaN` where `corrupt_tid is None`)
      - `has_corrupt_tid`: bool array `[B]` indicating valid `corrupt_tid`
      - `acc_top1`: exact top-1 accuracy via `grade_next_logits_fast`
    """
    z = next_logits_fp32.detach().float()
    if z.ndim != 2:
        raise ValueError(f"Expected 2D next_logits_fp32 [B, V], got shape {tuple(z.shape)}")
    b_sz, vocab_size = int(z.shape[0]), int(z.shape[1])
    if len(gold_tids) != b_sz or len(corrupt_tids) != b_sz or len(grades) != b_sz:
        raise ValueError(
            f"Batch size mismatch: logits={b_sz}, gold_tids={len(gold_tids)}, "
            f"corrupt_tids={len(corrupt_tids)}, grades={len(grades)}"
        )

    # Exact top-1 match from Wave-3 fast grader
    _, acc_top1 = grade_next_logits_fast(z, grades, tokenizer, eos_ids)

    log_probs = F.log_softmax(z, dim=-1)
    z_tilde = compute_mean_centered_logits(z)

    lp0 = np.empty(b_sz, dtype=np.float64)
    z_tilde_gold = np.empty(b_sz, dtype=np.float64)
    neg_z_tilde_corrupt = np.full(b_sz, np.nan, dtype=np.float64)
    has_corrupt_tid = np.zeros(b_sz, dtype=bool)

    for i in range(b_sz):
        gid = int(gold_tids[i])
        if not (0 <= gid < vocab_size):
            raise IndexError(f"gold_tids[{i}]={gid} out of range [0, {vocab_size})")
        lp0[i] = float(log_probs[i, gid].item())
        z_tilde_gold[i] = float(z_tilde[i, gid].item())

        cid = corrupt_tids[i]
        if cid is not None:
            cid_i = int(cid)
            if not (0 <= cid_i < vocab_size):
                raise IndexError(f"corrupt_tids[{i}]={cid_i} out of range [0, {vocab_size})")
            neg_z_tilde_corrupt[i] = -float(z_tilde[i, cid_i].item())
            has_corrupt_tid[i] = True

    return {
        "lp0": lp0,
        "z_tilde_gold": z_tilde_gold,
        "neg_z_tilde_corrupt": neg_z_tilde_corrupt,
        "has_corrupt_tid": has_corrupt_tid,
        "acc_top1": acc_top1.astype(np.float64, copy=False),
    }


def paired_odd_even(
    m_plus: np.ndarray,
    m_minus: np.ndarray,
    m_pert: np.ndarray,
) -> dict[str, np.ndarray]:
    """Exact paired Rademacher (+dx / -dx) odd/even decomposition.

    Cancels 100% of even-order curvature and softmax `-Delta LSE` bias in `odd`:
      - `delta_plus  = m_plus - m_pert`
      - `delta_minus = m_minus - m_pert`
      - `odd  = 0.5 * (m_plus - m_minus)`
      - `even = 0.5 * (m_plus + m_minus) - m_pert`
    """
    mp = np.asarray(m_plus, dtype=np.float64)
    mm = np.asarray(m_minus, dtype=np.float64)
    m0 = np.asarray(m_pert, dtype=np.float64)
    return {
        "delta_plus": mp - m0,
        "delta_minus": mm - m0,
        "odd": 0.5 * (mp - mm),
        "even": 0.5 * (mp + mm) - m0,
    }


def _opt_float(val: float) -> float | None:
    return float(val) if math.isfinite(val) else None


def summarize_paired_arm(
    plus_metrics: Mapping[str, np.ndarray],
    minus_metrics: Mapping[str, np.ndarray] | None,
    pert_metrics: Mapping[str, np.ndarray],
) -> dict[str, Any]:
    """Summarize mean + SE across all paired U1 readouts (JSON-safe floats / None)."""
    lp0_p = np.asarray(plus_metrics["lp0"], dtype=np.float64)
    lp0_0 = np.asarray(pert_metrics["lp0"], dtype=np.float64)
    ztg_p = np.asarray(plus_metrics["z_tilde_gold"], dtype=np.float64)
    ztg_0 = np.asarray(pert_metrics["z_tilde_gold"], dtype=np.float64)
    nztc_p = np.asarray(plus_metrics["neg_z_tilde_corrupt"], dtype=np.float64)
    nztc_0 = np.asarray(pert_metrics["neg_z_tilde_corrupt"], dtype=np.float64)
    acc_p = np.asarray(plus_metrics["acc_top1"], dtype=np.float64)
    acc_0 = np.asarray(pert_metrics["acc_top1"], dtype=np.float64)

    n_items = int(lp0_p.size)
    n_corrupt_valid = int(np.sum(np.isfinite(nztc_p) & np.isfinite(nztc_0)))

    dlp0_m, dlp0_se = _mean_se(lp0_p - lp0_0)
    dztg_m, dztg_se = _mean_se(ztg_p - ztg_0)
    dnztc_m, dnztc_se = _mean_se(nztc_p - nztc_0)
    acc_p_m, acc_p_se = _mean_se(acc_p)
    acc_0_m, acc_0_se = _mean_se(acc_0)
    dacc_m, dacc_se = _mean_se(acc_p - acc_0)

    out: dict[str, Any] = {
        "n_items": n_items,
        "n_corrupt_valid": n_corrupt_valid,
        "dlp0": _opt_float(dlp0_m),
        "dlp0_se": _opt_float(dlp0_se),
        "dz_tilde_gold": _opt_float(dztg_m),
        "dz_tilde_gold_se": _opt_float(dztg_se),
        "dneg_z_tilde_corrupt": _opt_float(dnztc_m),
        "dneg_z_tilde_corrupt_se": _opt_float(dnztc_se),
        "acc_plus": _opt_float(acc_p_m),
        "acc_plus_se": _opt_float(acc_p_se),
        "acc_pert": _opt_float(acc_0_m),
        "acc_pert_se": _opt_float(acc_0_se),
        "dacc_plus": _opt_float(dacc_m),
        "dacc_plus_se": _opt_float(dacc_se),
    }

    if minus_metrics is None:
        for key in (
            "dlp0_minus",
            "dlp0_minus_se",
            "odd_lp0",
            "odd_lp0_se",
            "even_lp0",
            "even_lp0_se",
            "odd_z_tilde_gold",
            "odd_z_tilde_gold_se",
            "even_z_tilde_gold",
            "even_z_tilde_gold_se",
            "odd_neg_z_tilde_corrupt",
            "odd_neg_z_tilde_corrupt_se",
            "even_neg_z_tilde_corrupt",
            "even_neg_z_tilde_corrupt_se",
            "acc_minus",
            "acc_minus_se",
        ):
            out[key] = None
        return out

    lp0_m_arr = np.asarray(minus_metrics["lp0"], dtype=np.float64)
    ztg_m_arr = np.asarray(minus_metrics["z_tilde_gold"], dtype=np.float64)
    nztc_m_arr = np.asarray(minus_metrics["neg_z_tilde_corrupt"], dtype=np.float64)
    acc_m_arr = np.asarray(minus_metrics["acc_top1"], dtype=np.float64)

    p_lp0 = paired_odd_even(lp0_p, lp0_m_arr, lp0_0)
    p_ztg = paired_odd_even(ztg_p, ztg_m_arr, ztg_0)
    p_nztc = paired_odd_even(nztc_p, nztc_m_arr, nztc_0)

    dlp0_minus_m, dlp0_minus_se = _mean_se(p_lp0["delta_minus"])
    odd_lp0_m, odd_lp0_se = _mean_se(p_lp0["odd"])
    even_lp0_m, even_lp0_se = _mean_se(p_lp0["even"])
    odd_ztg_m, odd_ztg_se = _mean_se(p_ztg["odd"])
    even_ztg_m, even_ztg_se = _mean_se(p_ztg["even"])
    odd_nztc_m, odd_nztc_se = _mean_se(p_nztc["odd"])
    even_nztc_m, even_nztc_se = _mean_se(p_nztc["even"])
    acc_m_mean, acc_m_se = _mean_se(acc_m_arr)

    out.update(
        {
            "dlp0_minus": _opt_float(dlp0_minus_m),
            "dlp0_minus_se": _opt_float(dlp0_minus_se),
            "odd_lp0": _opt_float(odd_lp0_m),
            "odd_lp0_se": _opt_float(odd_lp0_se),
            "even_lp0": _opt_float(even_lp0_m),
            "even_lp0_se": _opt_float(even_lp0_se),
            "odd_z_tilde_gold": _opt_float(odd_ztg_m),
            "odd_z_tilde_gold_se": _opt_float(odd_ztg_se),
            "even_z_tilde_gold": _opt_float(even_ztg_m),
            "even_z_tilde_gold_se": _opt_float(even_ztg_se),
            "odd_neg_z_tilde_corrupt": _opt_float(odd_nztc_m),
            "odd_neg_z_tilde_corrupt_se": _opt_float(odd_nztc_se),
            "even_neg_z_tilde_corrupt": _opt_float(even_nztc_m),
            "even_neg_z_tilde_corrupt_se": _opt_float(even_nztc_se),
            "acc_minus": _opt_float(acc_m_mean),
            "acc_minus_se": _opt_float(acc_m_se),
        }
    )
    return out


__all__ = [
    "U1_SCHEMA_VERSION",
    "PrecomputedPromptGrade",
    "bessel_alpha_k",
    "predict_theorem1_star_cosine",
    "compute_empirical_frame_metrics",
    "compute_mean_centered_logits",
    "grade_logits_u1",
    "paired_odd_even",
    "summarize_paired_arm",
]
