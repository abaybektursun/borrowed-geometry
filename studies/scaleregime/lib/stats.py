"""Statistical utilities for SCALEREGIME.

Provides deterministic SHA-256 seeding, paired cluster bootstrap CIs,
Benjamini-Hochberg FDR, effective participation rank from streaming covariance,
Gini coefficient, excess kurtosis, and exact Gaussian tail-energy theory.
"""

from __future__ import annotations

import hashlib
import inspect
import math
from typing import Any, Callable

import numpy as np
import torch


def sha256_seed(*parts: Any) -> int:
    """Derive a deterministic 31-bit non-negative integer seed using SHA-256.

    Length-prefixes every serialized part so ("ab", "c") != ("a", "bc").
    Never uses byte-sum hashing.
    """
    if not parts:
        raise ValueError("sha256_seed requires at least one part")
    hasher = hashlib.sha256()
    for part in parts:
        encoded = str(part).encode("utf-8")
        hasher.update(f"{len(encoded)}:".encode("ascii"))
        hasher.update(encoded)
        hasher.update(b"|")
    digest = hasher.digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def _as_finite_1d_float64(arr: Any, name: str) -> np.ndarray:
    if isinstance(arr, torch.Tensor):
        arr = arr.detach().cpu().numpy()
    out = np.asarray(arr, dtype=np.float64)
    if out.ndim != 1:
        raise ValueError(f"{name} must be 1D, got shape {out.shape}")
    if out.size == 0:
        raise ValueError(f"{name} must be non-empty")
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} contains NaN or Inf")
    return out


def _accepts_two_positional_args(fn: Callable[..., Any]) -> bool:
    if fn in (np.mean, np.median, np.sum, np.std, np.var):
        return False
    sig = inspect.signature(fn)
    positional = [
        p
        for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
    return len(positional) >= 2 or has_varargs


def paired_bootstrap_ci(
    x: Any,
    y: Any | None = None,
    stat_fn: Callable[..., float] = np.mean,
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, float | int]:
    """Compute point estimate and percentile bootstrap CI (paired when y is given).

    When y is provided:
      - If stat_fn accepts 2 positional arguments (e.g., ratio of means),
        calls stat_fn(x_sample, y_sample) on paired resamples.
      - Otherwise (e.g., np.mean or np.median), evaluates stat_fn(x - y) on
        paired resamples.
    """
    if n_boot < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")

    x_arr = _as_finite_1d_float64(x, "x")
    n = int(x_arr.size)
    rng = np.random.default_rng(int(seed))

    if y is None:
        point = float(stat_fn(x_arr))
        if not math.isfinite(point):
            raise ValueError(f"Point estimate is non-finite: {point}")
        if stat_fn is np.mean:
            boots = _batched_bootstrap_1d(x_arr, rng, n_boot, mode="mean")
        elif stat_fn is np.median:
            boots = _batched_bootstrap_1d(x_arr, rng, n_boot, mode="median")
        else:
            boots = np.empty(n_boot, dtype=np.float64)
            for b in range(n_boot):
                idx = rng.integers(0, n, size=n)
                boots[b] = float(stat_fn(x_arr[idx]))
    else:
        y_arr = _as_finite_1d_float64(y, "y")
        if y_arr.size != n:
            raise ValueError(f"Paired arrays must have equal length, got {n} vs {y_arr.size}")
        if _accepts_two_positional_args(stat_fn):
            point = float(stat_fn(x_arr, y_arr))
            if not math.isfinite(point):
                raise ValueError(f"Point estimate is non-finite: {point}")
            boots = np.empty(n_boot, dtype=np.float64)
            for b in range(n_boot):
                idx = rng.integers(0, n, size=n)
                boots[b] = float(stat_fn(x_arr[idx], y_arr[idx]))
        else:
            diff = x_arr - y_arr
            point = float(stat_fn(diff))
            if not math.isfinite(point):
                raise ValueError(f"Point estimate is non-finite: {point}")
            if stat_fn is np.mean:
                boots = _batched_bootstrap_1d(diff, rng, n_boot, mode="mean")
            elif stat_fn is np.median:
                boots = _batched_bootstrap_1d(diff, rng, n_boot, mode="median")
            else:
                boots = np.empty(n_boot, dtype=np.float64)
                for b in range(n_boot):
                    idx = rng.integers(0, n, size=n)
                    boots[b] = float(stat_fn(diff[idx]))

    if not np.all(np.isfinite(boots)):
        raise ValueError("Bootstrap distribution contains non-finite values")
    ci_low, ci_high = np.quantile(boots, [alpha / 2.0, 1.0 - alpha / 2.0])
    return {
        "point": point,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "n": n,
    }


def _batched_bootstrap_1d(
    arr: np.ndarray,
    rng: np.random.Generator,
    n_boot: int,
    mode: str,
    chunk_size: int = 2048,
) -> np.ndarray:
    n = arr.size
    out = np.empty(n_boot, dtype=np.float64)
    offset = 0
    while offset < n_boot:
        m = min(chunk_size, n_boot - offset)
        idx = rng.integers(0, n, size=(m, n))
        samples = arr[idx]
        if mode == "mean":
            out[offset : offset + m] = samples.mean(axis=1)
        elif mode == "median":
            out[offset : offset + m] = np.median(samples, axis=1)
        else:
            raise ValueError(f"Unknown mode: {mode}")
        offset += m
    return out


def bh_fdr(pvals: Any, q: float = 0.05) -> dict[str, Any]:
    """Benjamini-Hochberg step-up FDR correction at level q."""
    if not (0.0 < q < 1.0):
        raise ValueError(f"q must be in (0, 1), got {q}")
    p = _as_finite_1d_float64(pvals, "pvals")
    if np.any((p < 0.0) | (p > 1.0)):
        raise ValueError("pvals must lie in [0, 1]")

    m = int(p.size)
    order = np.argsort(p, kind="mergesort")
    p_sorted = p[order]
    ranks = np.arange(1, m + 1, dtype=np.float64)
    raw_q = p_sorted * (m / ranks)
    # Enforce monotonicity from right to left.
    adj_sorted = np.minimum.accumulate(raw_q[::-1])[::-1]
    adj_sorted = np.clip(adj_sorted, 0.0, 1.0)

    qvals = np.empty(m, dtype=np.float64)
    qvals[order] = adj_sorted
    rejected = (qvals <= q).tolist()
    return {
        "rejected": rejected,
        "qvals": [float(v) for v in qvals],
        "q": float(q),
        "n_rejected": int(sum(rejected)),
    }


def effective_rank_from_cov(cov_fp32: torch.Tensor | np.ndarray) -> tuple[float, float]:
    """Compute exact Roy-Vetterli effective participation rank (r_eff, r_eff / d).

    Given uncentered or centered second-moment matrix C = sum(dx^T dx) of shape [d, d],
    r_eff = exp(-sum_i p_i ln p_i) where p_i = lambda_i / sum_j lambda_j.
    """
    if isinstance(cov_fp32, torch.Tensor):
        if cov_fp32.ndim != 2 or cov_fp32.shape[0] != cov_fp32.shape[1] or cov_fp32.shape[0] == 0:
            raise ValueError(f"cov_fp32 must be non-empty square 2D matrix, got {tuple(cov_fp32.shape)}")
        d = int(cov_fp32.shape[0])
        if cov_fp32.is_cuda:
            with torch.no_grad():
                c_t = cov_fp32.detach().to(torch.float32)
                if not bool(torch.isfinite(c_t).all().item()):
                    raise ValueError("cov_fp32 contains NaN or Inf")
                sym_t = 0.5 * (c_t + c_t.transpose(0, 1))
                eigvals = torch.linalg.eigvalsh(sym_t).detach().cpu().to(torch.float64).numpy()
        else:
            c_np = cov_fp32.detach().cpu().to(torch.float64).numpy()
            if not np.all(np.isfinite(c_np)):
                raise ValueError("cov_fp32 contains NaN or Inf")
            sym = 0.5 * (c_np + c_np.T)
            eigvals = np.linalg.eigvalsh(sym)
    else:
        c_np = np.asarray(cov_fp32, dtype=np.float64)
        if c_np.ndim != 2 or c_np.shape[0] != c_np.shape[1] or c_np.shape[0] == 0:
            raise ValueError(f"cov_fp32 must be non-empty square 2D matrix, got {c_np.shape}")
        if not np.all(np.isfinite(c_np)):
            raise ValueError("cov_fp32 contains NaN or Inf")
        d = c_np.shape[0]
        sym = 0.5 * (c_np + c_np.T)
        eigvals = np.linalg.eigvalsh(sym)
    max_eig = float(eigvals.max())
    if max_eig <= 0.0:
        raise ValueError(f"Covariance matrix has non-positive max eigenvalue: {max_eig}")
    min_eig = float(eigvals.min())
    if min_eig < -1e-3 * max_eig:
        raise ValueError(
            f"Covariance matrix is not positive semidefinite: min_eig={min_eig}, max_eig={max_eig}"
        )

    pos = np.maximum(eigvals, 0.0)
    total = float(pos.sum())
    if total <= 0.0:
        raise ValueError("Covariance trace must be positive")

    probs = pos / total
    nz = probs[probs > 0.0]
    entropy = float(-np.sum(nz * np.log(nz)))
    r_eff = float(math.exp(entropy))
    return r_eff, float(r_eff / d)


def gini_coeff(x: Any) -> float:
    """Compute exact Gini coefficient of a non-negative 1D array/tensor."""
    arr = _as_finite_1d_float64(x, "x")
    if np.any(arr < 0.0):
        raise ValueError("gini_coeff requires non-negative values")
    total = float(arr.sum())
    if total == 0.0:
        return 0.0
    n = arr.size
    sorted_arr = np.sort(arr)
    ranks = np.arange(1, n + 1, dtype=np.float64)
    g = (2.0 * float(np.sum(ranks * sorted_arr))) / (n * total) - (n + 1.0) / n
    return float(max(0.0, min(1.0, g)))


def excess_kurtosis(x: Any) -> float:
    """Compute Fisher excess kurtosis E[(x - mu)^4] / Var(x)^2 - 3 in fp64."""
    arr = _as_finite_1d_float64(x, "x")
    if arr.size < 2:
        raise ValueError(f"excess_kurtosis requires at least 2 elements, got {arr.size}")
    centered = arr - arr.mean()
    m2 = float(np.mean(centered ** 2))
    if m2 <= 0.0:
        return 0.0
    m4 = float(np.mean(centered ** 4))
    return float(m4 / (m2 ** 2) - 3.0)


def theoretical_gauss_eta(p: float) -> float:
    """Exact asymptotic Gaussian tail energy fraction eta_Gauss(p) = p - 2 * tau_p * phi(tau_p)."""
    if not (0.0 <= p <= 1.0):
        raise ValueError(f"p must be in [0, 1], got {p}")
    if p == 0.0:
        return 0.0
    if p == 1.0:
        return 1.0
    tau = float(math.sqrt(2.0) * torch.special.erfinv(torch.tensor(p, dtype=torch.float64)).item())
    phi = math.exp(-0.5 * tau * tau) / math.sqrt(2.0 * math.pi)
    return float(p - 2.0 * tau * phi)
