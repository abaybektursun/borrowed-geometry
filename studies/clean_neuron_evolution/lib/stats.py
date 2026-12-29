"""Statistical inference & atomic I/O utilities for clean_neuron_evolution.

Implements:
- Two-way / hierarchical bootstrap CIs resampling over BOTH neurons and documents.
- Benjamini-Hochberg FDR control (q=0.01 default).
- Atomic JSON and NPZ writers (tmp -> fsync -> os.replace).
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Sequence, Tuple, Union

import numpy as np


def hierarchical_bootstrap_ci(
    values: Sequence[float],
    neuron_ids: Sequence[Any],
    doc_ids: Sequence[Any],
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> Tuple[float, float]:
    """Two-way / hierarchical cluster bootstrap CI over both neurons and documents.

    Uses the pigeonhole / multi-way cluster bootstrap: in each replicate,
    unique neurons are resampled with replacement (multinomial weights w_n)
    and unique documents are independently resampled with replacement
    (multinomial weights w_d). Observation k receives weight w_n[n_k] * w_d[d_k].
    This is exact for both nested (docs within neurons) and crossed (docs shared
    across neurons) correlation structures.

    Args:
        values: 1D sequence of finite numeric observations.
        neuron_ids: 1D sequence of neuron identifiers (same length as values).
        doc_ids: 1D sequence of document identifiers (same length as values).
        n_boot: Number of bootstrap replicates.
        alpha: Two-sided significance level (0.05 -> 95% CI).
        seed: Deterministic RNG seed.

    Returns:
        (ci_low, ci_high) as floats.
    """
    vals = np.asarray(values, dtype=np.float64)
    n_ids = np.asarray(neuron_ids)
    d_ids = np.asarray(doc_ids)

    if vals.ndim != 1 or n_ids.ndim != 1 or d_ids.ndim != 1:
        raise ValueError("values, neuron_ids, and doc_ids must be 1D sequences")
    n = vals.shape[0]
    if n == 0:
        raise ValueError("values must be non-empty")
    if n_ids.shape[0] != n or d_ids.shape[0] != n:
        raise ValueError("values, neuron_ids, and doc_ids must have equal length")
    if not np.all(np.isfinite(vals)):
        raise ValueError("values contains non-finite entries (NaN or Inf)")
    if n_boot < 1:
        raise ValueError("n_boot must be >= 1")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0, 1)")

    _, n_inv = np.unique(n_ids, return_inverse=True)
    _, d_inv = np.unique(d_ids, return_inverse=True)
    n_neurons = int(n_inv.max()) + 1
    n_docs = int(d_inv.max()) + 1

    rng = np.random.default_rng(seed)
    p_n = np.full(n_neurons, 1.0 / n_neurons, dtype=np.float64)
    p_d = np.full(n_docs, 1.0 / n_docs, dtype=np.float64)

    boot_means = np.empty(n_boot, dtype=np.float64)
    filled = 0
    max_attempts = n_boot * 10
    attempts = 0
    # Batch size keeps memory bounded while staying vectorized
    batch = min(n_boot, 256)

    while filled < n_boot and attempts < max_attempts:
        need = min(batch, n_boot - filled)
        w_n = rng.multinomial(n_neurons, p_n, size=need)  # [B, U_n]
        w_d = rng.multinomial(n_docs, p_d, size=need)      # [B, U_d]
        w = w_n[:, n_inv] * w_d[:, d_inv]                  # [B, N]
        denom = w.sum(axis=1)
        valid = denom > 0
        if np.any(valid):
            num = w[valid] @ vals
            means = num / denom[valid]
            take = min(means.shape[0], n_boot - filled)
            boot_means[filled : filled + take] = means[:take]
            filled += take
        attempts += need

    if filled < n_boot:
        raise RuntimeError(
            f"Bootstrap failed to collect {n_boot} non-empty replicates (got {filled})"
        )

    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return lo, hi


def bh_fdr(p_values: Sequence[float], q: float = 0.01) -> np.ndarray:
    """Benjamini-Hochberg step-up FDR control at level q.

    Args:
        p_values: 1D sequence of p-values in [0, 1].
        q: Target false discovery rate (default 0.01).

    Returns:
        Boolean numpy array of same length indicating rejected hypotheses.
    """
    p = np.asarray(p_values, dtype=np.float64)
    if p.ndim != 1:
        raise ValueError("p_values must be 1D")
    if not (0.0 < q <= 1.0):
        raise ValueError("q must be in (0, 1]")
    m = p.shape[0]
    if m == 0:
        return np.zeros(0, dtype=bool)
    if not np.all(np.isfinite(p)) or np.any(p < 0.0) or np.any(p > 1.0):
        raise ValueError("p_values must be finite and in [0, 1]")

    order = np.argsort(p, kind="mergesort")
    p_sorted = p[order]
    thresholds = (np.arange(1, m + 1, dtype=np.float64) / m) * q
    below = np.nonzero(p_sorted <= thresholds)[0]
    reject = np.zeros(m, dtype=bool)
    if below.size > 0:
        k_max = int(below[-1])
        reject[order[: k_max + 1]] = True
    return reject


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        if not np.isfinite(val):
            raise ValueError(f"Non-finite float {val} cannot be serialized to strict JSON")
        return val
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def atomic_write_json(path: Union[str, Path], obj: Any) -> Path:
    """Atomically write strict JSON (no NaN/Inf) via temp file + fsync + os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(target.parent), prefix=f".{target.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, default=_json_default, allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, target)
    except BaseException:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return target


def atomic_write_npz(path: Union[str, Path], **arrays: Any) -> Path:
    """Atomically write an .npz archive via temp file + fsync + os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(target.parent), prefix=f".{target.name}.", suffix=".npz"
    )
    try:
        with os.fdopen(fd, "wb") as f:
            np.savez(f, **arrays)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, target)
    except BaseException:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return target
