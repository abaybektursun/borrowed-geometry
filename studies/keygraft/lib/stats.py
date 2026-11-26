"""Statistical inference utilities for KEYGRAFT.

Provides:
  - sha256_seed: deterministic 31-bit non-negative integer seeding via length-prefixed SHA-256.
  - paired_bootstrap_ci: 10,000-draw stratified cluster bootstrap (resampling answer-entity
    clusters within relation strata; paired when y is supplied).
  - mcnemar_exact / mcnemar_exact_from_counts: exact two-sided binomial McNemar test.
  - delong_roc_test / auroc_score: fast O(N log N) Sun & Xu (2014) exact DeLong AUROC,
    paired delta AUROC, Wald CI, and two-sided p-value.
  - holm_bonferroni: exact step-down Holm-Bonferroni FWER correction.
  - bh_fdr & effective_rank_from_cov: auxiliary FDR and Roy-Vetterli effective rank helpers.
"""

from __future__ import annotations

import hashlib
import inspect
import math
import warnings
from statistics import NormalDist
from typing import Any, Callable, Literal, Sequence

import numpy as np
import torch

_STD_NORMAL = NormalDist(0.0, 1.0)

_KNOWN_UNARY_STAT_FNS = {
    np.mean,
    np.median,
    np.sum,
    np.std,
    np.var,
    np.min,
    np.max,
    np.nanmean,
    np.nanmedian,
    np.nansum,
    np.nanstd,
    np.nanvar,
    np.nanmin,
    np.nanmax,
}


def sha256_seed(*parts: Any) -> int:
    """Derive a deterministic 31-bit non-negative integer seed using SHA-256.

    Length-prefixes every serialized part so ("ab", "c") != ("a", "bc").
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


def _resolve_seed(seed: int | str | Sequence[Any]) -> int:
    if isinstance(seed, bool):
        raise ValueError("seed must be an int, str, or sequence, not bool")
    if isinstance(seed, int):
        if seed < 0:
            return sha256_seed("neg_seed", seed)
        return int(seed)
    if isinstance(seed, (list, tuple)):
        if len(seed) == 0:
            raise ValueError("seed sequence must be non-empty")
        return sha256_seed(*seed)
    return sha256_seed(seed)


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


def _as_binary_1d_int(arr: Any, name: str) -> np.ndarray:
    if isinstance(arr, torch.Tensor):
        arr = arr.detach().cpu().numpy()
    raw = np.asarray(arr)
    if raw.ndim != 1:
        raise ValueError(f"{name} must be 1D, got shape {raw.shape}")
    if raw.size == 0:
        raise ValueError(f"{name} must be non-empty")
    if raw.dtype == np.bool_:
        return raw.astype(np.int64)
    vals = np.asarray(raw, dtype=np.float64)
    if not np.all(np.isfinite(vals)):
        raise ValueError(f"{name} contains NaN or Inf")
    if not np.all((vals == 0.0) | (vals == 1.0)):
        raise ValueError(f"{name} must contain only binary values {{0, 1}} or booleans")
    return vals.astype(np.int64)


def _accepts_two_positional_args(fn: Callable[..., Any]) -> bool:
    """Detect whether stat_fn expects two paired arrays (x, y) rather than a single array (x - y).

    Unary numpy reductions like np.nanmean(a, axis=None, ...) have optional positional kwargs
    and MUST be classified as unary (returns False). A custom paired statistic like
    `lambda a, b: np.mean(a) / np.mean(b)` has >= 2 required positional parameters (returns True).
    """
    if fn in _KNOWN_UNARY_STAT_FNS:
        return False
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    required_positional = [
        p
        for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        and p.default is inspect.Parameter.empty
    ]
    return len(required_positional) >= 2


def _build_strata_clusters(
    n: int,
    clusters: Sequence[Any] | None,
    strata: Sequence[Any] | None,
) -> tuple[list[list[np.ndarray]], int]:
    """Group observation indices [0..n-1] into strata -> list of cluster index arrays."""
    if clusters is not None and len(clusters) != n:
        raise ValueError(f"clusters length ({len(clusters)}) != n ({n})")
    if strata is not None and len(strata) != n:
        raise ValueError(f"strata length ({len(strata)}) != n ({n})")

    strata_map: dict[Any, dict[Any, list[int]]] = {}
    for i in range(n):
        s_key = strata[i] if strata is not None else "__all__"
        c_key = clusters[i] if clusters is not None else i
        c_dict = strata_map.setdefault(s_key, {})
        c_dict.setdefault(c_key, []).append(i)

    strata_clusters: list[list[np.ndarray]] = []
    n_clusters_total = 0
    for s_key in strata_map:
        c_arrays = [np.asarray(idxs, dtype=np.int64) for idxs in strata_map[s_key].values()]
        strata_clusters.append(c_arrays)
        n_clusters_total += len(c_arrays)
    return strata_clusters, n_clusters_total


def _batched_cluster_mean_bootstrap(
    arr: np.ndarray,
    strata_clusters: list[list[np.ndarray]],
    rng: np.random.Generator,
    n_boot: int,
    chunk_size: int = 2048,
) -> np.ndarray:
    """Exact vectorized stratified cluster bootstrap for the sample mean."""
    strata_sums: list[np.ndarray] = []
    strata_counts: list[np.ndarray] = []
    for c_arrays in strata_clusters:
        sums = np.array([float(arr[idx].sum()) for idx in c_arrays], dtype=np.float64)
        cnts = np.array([float(idx.size) for idx in c_arrays], dtype=np.float64)
        strata_sums.append(sums)
        strata_counts.append(cnts)

    out = np.empty(n_boot, dtype=np.float64)
    offset = 0
    while offset < n_boot:
        m = min(chunk_size, n_boot - offset)
        total_sum = np.zeros(m, dtype=np.float64)
        total_cnt = np.zeros(m, dtype=np.float64)
        for sums, cnts in zip(strata_sums, strata_counts):
            g = sums.size
            drawn = rng.integers(0, g, size=(m, g))
            total_sum += sums[drawn].sum(axis=1)
            total_cnt += cnts[drawn].sum(axis=1)
        out[offset : offset + m] = total_sum / total_cnt
        offset += m
    return out


def _batched_iid_1d(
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


def _draw_stratified_cluster_indices(
    strata_clusters: list[list[np.ndarray]],
    rng: np.random.Generator,
) -> np.ndarray:
    parts: list[np.ndarray] = []
    for c_arrays in strata_clusters:
        g = len(c_arrays)
        drawn = rng.integers(0, g, size=g)
        for cid in drawn:
            parts.append(c_arrays[int(cid)])
    return np.concatenate(parts, axis=0)


def paired_bootstrap_ci(
    x: Any,
    y: Any | None = None,
    stat_fn: Callable[..., float] = np.mean,
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int | str | Sequence[Any] = 0,
    clusters: Sequence[Any] | None = None,
    strata: Sequence[Any] | None = None,
    paired_mode: Literal["auto", "diff", "two_arg"] = "auto",
) -> dict[str, float | int]:
    """Compute point estimate and percentile stratified cluster bootstrap CI.

    Supports:
      - Unpaired (y=None) and paired (y given) statistics.
      - Stratified cluster resampling: when `clusters` (e.g. answer entity IDs) and/or
        `strata` (e.g. relation names) are provided, resamples whole clusters with
        replacement independently inside each stratum (SPEC.md §5.1).
      - Reports `n_singleton_strata` and warns when any stratum has only 1 cluster.
      - When y is given:
          * paired_mode="two_arg" (or "auto" when stat_fn has >= 2 required positional args):
            evaluates stat_fn(x[idx], y[idx]).
          * paired_mode="diff" (or "auto" for unary reductions like np.mean / np.nanmean):
            evaluates stat_fn((x - y)[idx]).
    """
    if n_boot < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if paired_mode not in ("auto", "diff", "two_arg"):
        raise ValueError(f"paired_mode must be 'auto', 'diff', or 'two_arg', got '{paired_mode}'")

    x_arr = _as_finite_1d_float64(x, "x")
    n = int(x_arr.size)
    seed_int = _resolve_seed(seed)
    rng = np.random.default_rng(seed_int)

    is_unstructured = (clusters is None) and (strata is None)
    if is_unstructured:
        strata_clusters: list[list[np.ndarray]] = []
        n_clusters = n
        n_strata = 1
        n_singleton_strata = 1 if n == 1 else 0
    else:
        strata_clusters, n_clusters = _build_strata_clusters(n, clusters, strata)
        n_strata = len(strata_clusters)
        n_singleton_strata = sum(1 for c_list in strata_clusters if len(c_list) == 1)

    if n_singleton_strata > 0:
        warnings.warn(
            f"Stratified cluster bootstrap has {n_singleton_strata}/{n_strata} singleton stratum(s) "
            "with only 1 cluster (zero within-stratum resampling variance).",
            UserWarning,
            stacklevel=2,
        )

    if y is None:
        point = float(stat_fn(x_arr))
        if not math.isfinite(point):
            raise ValueError(f"Point estimate is non-finite: {point}")
        if stat_fn is np.mean:
            if is_unstructured:
                boots = _batched_iid_1d(x_arr, rng, n_boot, mode="mean")
            else:
                boots = _batched_cluster_mean_bootstrap(x_arr, strata_clusters, rng, n_boot)
        elif stat_fn is np.median and is_unstructured:
            boots = _batched_iid_1d(x_arr, rng, n_boot, mode="median")
        else:
            boots = np.empty(n_boot, dtype=np.float64)
            for b in range(n_boot):
                idx = (
                    rng.integers(0, n, size=n)
                    if is_unstructured
                    else _draw_stratified_cluster_indices(strata_clusters, rng)
                )
                boots[b] = float(stat_fn(x_arr[idx]))
    else:
        y_arr = _as_finite_1d_float64(y, "y")
        if y_arr.size != n:
            raise ValueError(f"Paired arrays must have equal length, got {n} vs {y_arr.size}")
        use_two_arg = (
            True
            if paired_mode == "two_arg"
            else (False if paired_mode == "diff" else _accepts_two_positional_args(stat_fn))
        )
        if use_two_arg:
            point = float(stat_fn(x_arr, y_arr))
            if not math.isfinite(point):
                raise ValueError(f"Point estimate is non-finite: {point}")
            boots = np.empty(n_boot, dtype=np.float64)
            for b in range(n_boot):
                idx = (
                    rng.integers(0, n, size=n)
                    if is_unstructured
                    else _draw_stratified_cluster_indices(strata_clusters, rng)
                )
                boots[b] = float(stat_fn(x_arr[idx], y_arr[idx]))
        else:
            diff = x_arr - y_arr
            point = float(stat_fn(diff))
            if not math.isfinite(point):
                raise ValueError(f"Point estimate is non-finite: {point}")
            if stat_fn is np.mean:
                if is_unstructured:
                    boots = _batched_iid_1d(diff, rng, n_boot, mode="mean")
                else:
                    boots = _batched_cluster_mean_bootstrap(diff, strata_clusters, rng, n_boot)
            elif stat_fn is np.median and is_unstructured:
                boots = _batched_iid_1d(diff, rng, n_boot, mode="median")
            else:
                boots = np.empty(n_boot, dtype=np.float64)
                for b in range(n_boot):
                    idx = (
                        rng.integers(0, n, size=n)
                        if is_unstructured
                        else _draw_stratified_cluster_indices(strata_clusters, rng)
                    )
                    boots[b] = float(stat_fn(diff[idx]))

    if not np.all(np.isfinite(boots)):
        raise ValueError("Bootstrap distribution contains non-finite values")
    ci_low, ci_high = np.quantile(boots, [alpha / 2.0, 1.0 - alpha / 2.0])
    se = float(np.std(boots, ddof=1)) if n_boot > 1 else 0.0
    p_le = (int(np.sum(boots <= 0.0)) + 1) / (n_boot + 1)
    p_ge = (int(np.sum(boots >= 0.0)) + 1) / (n_boot + 1)
    p_two_sided = float(min(1.0, 2.0 * min(p_le, p_ge)))

    return {
        "point": point,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "se": se,
        "p_value": p_two_sided,
        "n": n,
        "n_clusters": int(n_clusters),
        "n_strata": int(n_strata),
        "n_singleton_strata": int(n_singleton_strata),
        "n_boot": int(n_boot),
    }


def _exact_binomial_two_sided_half(k: int, n: int) -> float:
    """Exact two-sided p-value for Binomial(n, 0.5) at observed count k."""
    if n < 0 or k < 0 or k > n:
        raise ValueError(f"Invalid binomial counts k={k}, n={n}")
    if n == 0:
        return 1.0
    m = min(k, n - k)
    if 2 * m == n:
        return 1.0
    log_half_n = -n * math.log(2.0)
    lg_n1 = math.lgamma(n + 1)
    log_terms = [
        lg_n1 - math.lgamma(j + 1) - math.lgamma(n - j + 1) + log_half_n
        for j in range(m + 1)
    ]
    max_lt = max(log_terms)
    tail = math.exp(max_lt) * sum(math.exp(lt - max_lt) for lt in log_terms)
    return float(min(1.0, 2.0 * tail))


def mcnemar_exact_from_counts(n10: int, n01: int) -> dict[str, float | int]:
    """Exact two-sided McNemar test directly from discordant counts (n10, n01)."""
    if n10 < 0 or n01 < 0:
        raise ValueError(f"Discordant counts must be non-negative, got n10={n10}, n01={n01}")
    n_disc = int(n10 + n01)
    p_val = _exact_binomial_two_sided_half(int(n10), n_disc)
    if n01 > 0:
        odds_ratio = float(n10 / n01)
    elif n10 > 0:
        odds_ratio = float("inf")
    else:
        odds_ratio = 1.0
    return {
        "n10": int(n10),
        "n01": int(n01),
        "n_discordant": n_disc,
        "odds_ratio": odds_ratio,
        "p_value": p_val,
    }


def mcnemar_exact(a_correct: Any, b_correct: Any) -> dict[str, float | int]:
    """Exact two-sided McNemar test on paired binary outcomes (a_correct vs b_correct)."""
    a = _as_binary_1d_int(a_correct, "a_correct")
    b = _as_binary_1d_int(b_correct, "b_correct")
    if a.size != b.size:
        raise ValueError(f"Paired arrays must have equal length, got {a.size} vs {b.size}")
    n = int(a.size)
    n11 = int(np.sum((a == 1) & (b == 1)))
    n10 = int(np.sum((a == 1) & (b == 0)))
    n01 = int(np.sum((a == 0) & (b == 1)))
    n00 = int(np.sum((a == 0) & (b == 0)))
    base = mcnemar_exact_from_counts(n10, n01)
    acc_a = float(a.mean())
    acc_b = float(b.mean())
    return {
        "n": n,
        "n11": n11,
        "n10": n10,
        "n01": n01,
        "n00": n00,
        "n_discordant": base["n_discordant"],
        "acc_a": acc_a,
        "acc_b": acc_b,
        "delta_acc": acc_a - acc_b,
        "odds_ratio": base["odds_ratio"],
        "p_value": base["p_value"],
    }


def _compute_midrank(x: np.ndarray) -> np.ndarray:
    """Compute exact 1-based midranks in O(N log N) (Sun & Xu 2014)."""
    order = np.argsort(x, kind="mergesort")
    z = x[order]
    n = z.size
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j < n and z[j] == z[i]:
            j += 1
        midrank = 0.5 * (i + j - 1) + 1.0
        ranks[i:j] = midrank
        i = j
    out = np.empty(n, dtype=np.float64)
    out[order] = ranks
    return out


def _delong_components(
    y_true_bin: np.ndarray,
    scores_matrix: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast O(K N log N) exact DeLong AUROC vector and covariance matrix."""
    pos_mask = y_true_bin == 1
    neg_mask = y_true_bin == 0
    m = int(np.sum(pos_mask))
    n = int(np.sum(neg_mask))
    if m < 2 or n < 2:
        raise ValueError(
            f"DeLong test requires at least 2 positive and 2 negative samples, got pos={m}, neg={n}"
        )

    k = scores_matrix.shape[0]
    pos_scores = scores_matrix[:, pos_mask]  # [K, m]
    neg_scores = scores_matrix[:, neg_mask]  # [K, n]

    v10 = np.empty((k, m), dtype=np.float64)
    v01 = np.empty((k, n), dtype=np.float64)
    aucs = np.empty(k, dtype=np.float64)

    for idx in range(k):
        sx = pos_scores[idx]
        sy = neg_scores[idx]
        tx = _compute_midrank(sx)
        ty = _compute_midrank(sy)
        tz = _compute_midrank(np.concatenate([sx, sy]))
        v10[idx] = (tz[:m] - tx) / float(n)
        v01[idx] = 1.0 - (tz[m:] - ty) / float(m)
        aucs[idx] = float(v10[idx].mean())

    v10_c = v10 - aucs[:, None]
    v01_c = v01 - aucs[:, None]
    s10 = (v10_c @ v10_c.T) / float(m - 1)
    s01 = (v01_c @ v01_c.T) / float(n - 1)
    cov = s10 / float(m) + s01 / float(n)
    return aucs, cov


def auroc_score(y_true: Any, scores: Any) -> float:
    """Compute exact Mann-Whitney / trapezoidal AUROC in O(N log N)."""
    y = _as_binary_1d_int(y_true, "y_true")
    s = _as_finite_1d_float64(scores, "scores")
    if y.size != s.size:
        raise ValueError(f"y_true and scores must have equal length, got {y.size} vs {s.size}")
    pos_mask = y == 1
    m = int(np.sum(pos_mask))
    n = int(y.size - m)
    if m == 0 or n == 0:
        raise ValueError(f"AUROC undefined when a class is empty (pos={m}, neg={n})")
    sx = s[pos_mask]
    sy = s[~pos_mask]
    tx = _compute_midrank(sx)
    tz = _compute_midrank(np.concatenate([sx, sy]))
    return float(np.mean((tz[:m] - tx) / float(n)))


def delong_roc_test(
    y_true: Any,
    scores_a: Any,
    scores_b: Any | None = None,
    alpha: float = 0.05,
) -> dict[str, float | int]:
    """Exact paired (or single-model) DeLong AUROC test and confidence intervals.

    When scores_b is provided, computes:
      - auroc_a, se_a, ci_low_a, ci_high_a
      - auroc_b, se_b, ci_low_b, ci_high_b
      - delta_auroc = auroc_a - auroc_b
      - se_diff, ci_low, ci_high (for delta_auroc), z_stat, p_value (two-sided)
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    y = _as_binary_1d_int(y_true, "y_true")
    sa = _as_finite_1d_float64(scores_a, "scores_a")
    if sa.size != y.size:
        raise ValueError(f"scores_a length ({sa.size}) != y_true length ({y.size})")

    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    z_crit = float(_STD_NORMAL.inv_cdf(1.0 - alpha / 2.0))

    if scores_b is None:
        aucs, cov = _delong_components(y, sa[None, :])
        auc_a = float(aucs[0])
        var_a = max(0.0, float(cov[0, 0]))
        se_a = math.sqrt(var_a)
        return {
            "auroc": auc_a,
            "se": se_a,
            "ci_low": max(0.0, auc_a - z_crit * se_a),
            "ci_high": min(1.0, auc_a + z_crit * se_a),
            "n_pos": n_pos,
            "n_neg": n_neg,
        }

    sb = _as_finite_1d_float64(scores_b, "scores_b")
    if sb.size != y.size:
        raise ValueError(f"scores_b length ({sb.size}) != y_true length ({y.size})")

    aucs, cov = _delong_components(y, np.vstack([sa, sb]))
    auc_a, auc_b = float(aucs[0]), float(aucs[1])
    se_a = math.sqrt(max(0.0, float(cov[0, 0])))
    se_b = math.sqrt(max(0.0, float(cov[1, 1])))
    delta = auc_a - auc_b
    var_diff = max(0.0, float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1]))
    se_diff = math.sqrt(var_diff)

    degenerate_zero_var = False
    if se_diff == 0.0:
        if delta == 0.0:
            z_stat = 0.0
            p_value = 1.0
        else:
            # Guard S3: zero-variance degeneracy must NOT report a spurious p=0.0.
            degenerate_zero_var = True
            z_stat = float("nan")
            p_value = float("nan")
    else:
        z_stat = delta / se_diff
        p_value = float(math.erfc(abs(z_stat) / math.sqrt(2.0)))

    return {
        "auroc_a": auc_a,
        "se_a": se_a,
        "ci_low_a": max(0.0, auc_a - z_crit * se_a),
        "ci_high_a": min(1.0, auc_a + z_crit * se_a),
        "auroc_b": auc_b,
        "se_b": se_b,
        "ci_low_b": max(0.0, auc_b - z_crit * se_b),
        "ci_high_b": min(1.0, auc_b + z_crit * se_b),
        "delta_auroc": delta,
        "se_diff": se_diff,
        "ci_low": delta - z_crit * se_diff,
        "ci_high": delta + z_crit * se_diff,
        "z_stat": z_stat,
        "p_value": p_value,
        "degenerate_zero_var": degenerate_zero_var,
        "n_pos": n_pos,
        "n_neg": n_neg,
    }


def clustered_auroc_diff_ci(
    y_true: Any,
    score_a: Any,
    score_b: Any,
    clusters: Sequence[Any] | None = None,
    strata: Sequence[Any] | None = None,
    *,
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int | str | Sequence[Any] = 0,
) -> dict[str, float | int]:
    """Stratified cluster-bootstrapped paired AUROC difference CI (SPEC.md §5.1).

    Resamples whole answer-entity clusters within relation strata to account for
    within-cluster correlation that unclustered DeLong ignores.
    """
    if n_boot < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")

    y = _as_binary_1d_int(y_true, "y_true")
    sa = _as_finite_1d_float64(score_a, "score_a")
    sb = _as_finite_1d_float64(score_b, "score_b")
    n = int(y.size)
    if sa.size != n or sb.size != n:
        raise ValueError(f"Length mismatch: y={n}, score_a={sa.size}, score_b={sb.size}")

    n_pos = int(np.sum(y == 1))
    n_neg = int(n - n_pos)
    if n_pos == 0 or n_neg == 0:
        raise ValueError(f"AUROC undefined when a class is empty (pos={n_pos}, neg={n_neg})")

    auc_a = auroc_score(y, sa)
    auc_b = auroc_score(y, sb)
    delta_point = auc_a - auc_b

    seed_int = _resolve_seed(seed)
    rng = np.random.default_rng(seed_int)

    is_unstructured = (clusters is None) and (strata is None)
    if is_unstructured:
        strata_clusters: list[list[np.ndarray]] = []
        n_clusters = n
        n_strata = 1
        n_singleton_strata = 1 if n == 1 else 0
    else:
        strata_clusters, n_clusters = _build_strata_clusters(n, clusters, strata)
        n_strata = len(strata_clusters)
        n_singleton_strata = sum(1 for c_list in strata_clusters if len(c_list) == 1)

    if n_singleton_strata > 0:
        warnings.warn(
            f"clustered_auroc_diff_ci has {n_singleton_strata}/{n_strata} singleton stratum(s) "
            "with only 1 cluster (zero within-stratum resampling variance).",
            UserWarning,
            stacklevel=2,
        )

    boot_a: list[float] = []
    boot_b: list[float] = []
    boot_d: list[float] = []
    n_skipped = 0

    for _ in range(n_boot):
        idx = (
            rng.integers(0, n, size=n)
            if is_unstructured
            else _draw_stratified_cluster_indices(strata_clusters, rng)
        )
        yb = y[idx]
        pos_mask = yb == 1
        m = int(np.sum(pos_mask))
        k = int(yb.size - m)
        if m == 0 or k == 0:
            n_skipped += 1
            continue
        sa_b = sa[idx]
        sb_b = sb[idx]
        aa = float(np.mean((_compute_midrank(np.concatenate([sa_b[pos_mask], sa_b[~pos_mask]]))[:m] - _compute_midrank(sa_b[pos_mask])) / float(k)))
        ab = float(np.mean((_compute_midrank(np.concatenate([sb_b[pos_mask], sb_b[~pos_mask]]))[:m] - _compute_midrank(sb_b[pos_mask])) / float(k)))
        boot_a.append(aa)
        boot_b.append(ab)
        boot_d.append(aa - ab)

    n_valid = len(boot_d)
    if n_valid < max(10, int(0.5 * n_boot)):
        raise ValueError(
            f"Too many degenerate single-class bootstrap draws in clustered_auroc_diff_ci: "
            f"valid={n_valid}/{n_boot}"
        )

    arr_a = np.asarray(boot_a, dtype=np.float64)
    arr_b = np.asarray(boot_b, dtype=np.float64)
    arr_d = np.asarray(boot_d, dtype=np.float64)

    ci_low, ci_high = np.quantile(arr_d, [alpha / 2.0, 1.0 - alpha / 2.0])
    ci_low_a, ci_high_a = np.quantile(arr_a, [alpha / 2.0, 1.0 - alpha / 2.0])
    ci_low_b, ci_high_b = np.quantile(arr_b, [alpha / 2.0, 1.0 - alpha / 2.0])
    se_diff = float(np.std(arr_d, ddof=1)) if n_valid > 1 else 0.0
    p_le = (int(np.sum(arr_d <= 0.0)) + 1) / (n_valid + 1)
    p_ge = (int(np.sum(arr_d >= 0.0)) + 1) / (n_valid + 1)
    p_two_sided = float(min(1.0, 2.0 * min(p_le, p_ge)))

    return {
        "auroc_a": float(auc_a),
        "ci_low_a": float(ci_low_a),
        "ci_high_a": float(ci_high_a),
        "auroc_b": float(auc_b),
        "ci_low_b": float(ci_low_b),
        "ci_high_b": float(ci_high_b),
        "delta_auroc": float(delta_point),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "se_diff": se_diff,
        "p_value": p_two_sided,
        "n": n,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "n_clusters": int(n_clusters),
        "n_strata": int(n_strata),
        "n_singleton_strata": int(n_singleton_strata),
        "n_boot": int(n_boot),
        "n_valid_boot": int(n_valid),
        "n_skipped_degenerate_boot": int(n_skipped),
    }


def holm_bonferroni(pvals: Any, alpha: float = 0.05) -> dict[str, Any]:
    """Exact step-down Holm-Bonferroni FWER correction at level alpha."""
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    p = _as_finite_1d_float64(pvals, "pvals")
    if np.any((p < 0.0) | (p > 1.0)):
        raise ValueError("pvals must lie in [0, 1]")

    m = int(p.size)
    order = np.argsort(p, kind="mergesort")
    p_sorted = p[order]
    multipliers = np.arange(m, 0, -1, dtype=np.float64)
    raw_adj = p_sorted * multipliers
    # Enforce monotonicity from left to right (step-down).
    adj_sorted = np.minimum(1.0, np.maximum.accumulate(raw_adj))

    adj_pvals = np.empty(m, dtype=np.float64)
    adj_pvals[order] = adj_sorted
    rejected = (adj_pvals <= alpha).tolist()
    return {
        "rejected": rejected,
        "adj_pvals": [float(v) for v in adj_pvals],
        "alpha": float(alpha),
        "n_rejected": int(sum(rejected)),
    }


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
    adj_sorted = np.clip(np.minimum.accumulate(raw_q[::-1])[::-1], 0.0, 1.0)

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
    """Compute exact Roy-Vetterli effective participation rank (r_eff, r_eff / d)."""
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
