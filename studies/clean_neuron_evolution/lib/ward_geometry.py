"""Clusterer-free Ward geometry, structured twins, sup-F hinge-break,
active-KL-mass tiering, and residual lineage regression.

All SVD / QR / Ward / OLS algebra runs in fp64; residual outputs preserve fp32
when given fp32 inputs.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage


def cosine_normalize(X: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """L2-normalize rows of 2D array X in fp64 (zero-norm rows stay zero)."""
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array, got shape {arr.shape}")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe = np.where(norms > eps, norms, 1.0)
    out = arr / safe
    out = np.where(norms > eps, out, 0.0)
    return out


def adjusted_rand_index(
    labels_true: Sequence[int], labels_pred: Sequence[int]
) -> float:
    """Exact Hubert-Arabie Adjusted Rand Index (pure NumPy, no sklearn needed)."""
    lt = np.asarray(labels_true)
    lp = np.asarray(labels_pred)
    if lt.ndim != 1 or lp.ndim != 1 or lt.shape[0] != lp.shape[0]:
        raise ValueError("labels_true and labels_pred must be 1D of equal length")
    n = lt.shape[0]
    if n < 2:
        return 1.0

    _, t_inv = np.unique(lt, return_inverse=True)
    _, p_inv = np.unique(lp, return_inverse=True)
    n_t = int(t_inv.max()) + 1
    n_p = int(p_inv.max()) + 1

    contingency = np.zeros((n_t, n_p), dtype=np.int64)
    np.add.at(contingency, (t_inv, p_inv), 1)

    def _comb2(x: np.ndarray) -> float:
        xf = x.astype(np.float64)
        return float(np.sum(xf * (xf - 1.0) * 0.5))

    sum_comb = _comb2(contingency)
    sum_a = _comb2(contingency.sum(axis=1))
    sum_b = _comb2(contingency.sum(axis=0))
    comb_n = n * (n - 1.0) * 0.5

    expected = (sum_a * sum_b) / comb_n
    max_idx = 0.5 * (sum_a + sum_b)
    denom = max_idx - expected
    if denom == 0.0:
        return 1.0 if sum_comb == expected else 0.0
    return float((sum_comb - expected) / denom)


def ward_cluster_fit(
    X_train: np.ndarray,
    n_clusters: int = 2,
    normalize: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic Ward hierarchical clustering on cosine-normalized vectors.

    Args:
        X_train: [N, D] feature matrix (h_perp, driver vectors, or trajectories).
        n_clusters: Number of clusters K (>= 1, <= N).
        normalize: If True, L2-normalize rows before Ward clustering (cosine Ward).

    Returns:
        (labels_train, centroids):
          - labels_train: int64 [N] canonical 0..K-1 labels (ordered by descending
            cluster size, ties broken by smallest member index).
          - centroids: float64 [K, D] cosine-normalized cluster centroids.
    """
    X = cosine_normalize(X_train) if normalize else np.asarray(X_train, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError(f"Expected 2D X_train, got shape {X.shape}")
    n, d = X.shape
    if n_clusters < 1 or n_clusters > n:
        raise ValueError(f"n_clusters={n_clusters} invalid for N={n}")

    if n_clusters == 1:
        labels = np.zeros(n, dtype=np.int64)
        c = X.mean(axis=0, keepdims=True)
        centroids = cosine_normalize(c) if normalize else c
        return labels, centroids

    Z = linkage(X, method="ward", metric="euclidean")
    raw_labels = fcluster(Z, t=n_clusters, criterion="maxclust") - 1

    # Canonicalize cluster IDs deterministically: largest cluster first, then lowest index
    uniq = np.unique(raw_labels)
    order_keys = []
    for u in uniq:
        members = np.nonzero(raw_labels == u)[0]
        order_keys.append((-members.size, int(members[0]), int(u)))
    order_keys.sort()

    remap = {old_id: new_id for new_id, (_, _, old_id) in enumerate(order_keys)}
    labels = np.array([remap[int(u)] for u in raw_labels], dtype=np.int64)

    k_actual = len(order_keys)
    centroids = np.zeros((k_actual, d), dtype=np.float64)
    for k in range(k_actual):
        centroids[k] = X[labels == k].mean(axis=0)
    if normalize:
        centroids = cosine_normalize(centroids)

    return labels, centroids


def assign_nearest_centroid(
    X_eval: np.ndarray,
    centroids: np.ndarray,
    normalize: bool = True,
) -> np.ndarray:
    """Out-of-sample nearest-centroid assignment (zero double-dipping).

    Uses cosine similarity when normalize=True, otherwise negative squared Euclidean.
    """
    if normalize:
        Xe = cosine_normalize(X_eval)
        C = cosine_normalize(centroids)
        sims = Xe @ C.T
        return np.argmax(sims, axis=1).astype(np.int64)

    Xe = np.asarray(X_eval, dtype=np.float64)
    C = np.asarray(centroids, dtype=np.float64)
    # ||x - c||^2 = ||x||^2 + ||c||^2 - 2 x.c
    dists = (
        np.sum(Xe * Xe, axis=1, keepdims=True)
        + np.sum(C * C, axis=1, keepdims=True).T
        - 2.0 * (Xe @ C.T)
    )
    return np.argmin(dists, axis=1).astype(np.int64)


def orthogonalize_residuals(
    h_norm: np.ndarray,
    W_basis: np.ndarray,
    rcond: float = 1e-10,
) -> np.ndarray:
    """Project out span(W_basis) from h_norm (w_in for GELU; span(w_g, w_u) for SwiGLU).

    Args:
        h_norm: [..., D] residual activations.
        W_basis: [D] or [K, D] neuron weight vector(s) defining subspace to remove.
        rcond: Relative singular value cutoff for rank determination.

    Returns:
        h_perp of same shape and dtype (fp32 if fp32 input, else fp64) orthogonal
        to span(W_basis).
    """
    out_dtype = np.float32 if np.asarray(h_norm).dtype == np.float32 else np.float64
    H = np.asarray(h_norm, dtype=np.float64)
    W = np.asarray(W_basis, dtype=np.float64)
    if W.ndim == 1:
        W = W[None, :]
    if W.ndim != 2:
        raise ValueError(f"W_basis must be 1D or 2D, got shape {W.shape}")
    if H.shape[-1] != W.shape[1]:
        raise ValueError(
            f"Dimension mismatch: h_norm last dim {H.shape[-1]} != W_basis dim {W.shape[1]}"
        )

    # Thin SVD in fp64 handles collinear w_g, w_u or zero vectors safely
    _, s, Vt = np.linalg.svd(W, full_matrices=False)
    if s.size == 0 or s[0] == 0.0:
        return H.astype(out_dtype, copy=True)
    rank = int(np.sum(s > rcond * s[0]))
    if rank == 0:
        return H.astype(out_dtype, copy=True)

    Q = Vt[:rank].T  # [D, rank], orthonormal columns
    proj = (H @ Q) @ Q.T
    h_perp = H - proj
    return h_perp.astype(out_dtype, copy=False)


def sample_random_twins(
    n_items: int,
    group_sizes: Sequence[int],
    n_draws: int,
    seed: int = 0,
) -> List[List[np.ndarray]]:
    """Sample unstructured same-size random partitions (random twin baseline).

    Args:
        n_items: Total number of items (0..n_items-1).
        group_sizes: Target sizes of disjoint groups (sum <= n_items).
        n_draws: Number of independent twin draws.
        seed: Deterministic RNG seed.

    Returns:
        List of length n_draws; each entry is a list of int64 index arrays
        matching group_sizes.
    """
    sizes = [int(s) for s in group_sizes]
    if any(s <= 0 for s in sizes):
        raise ValueError("All group_sizes must be positive")
    if sum(sizes) > n_items:
        raise ValueError(f"sum(group_sizes)={sum(sizes)} exceeds n_items={n_items}")
    if n_draws < 1:
        raise ValueError("n_draws must be >= 1")

    rng = np.random.default_rng(seed)
    draws: List[List[np.ndarray]] = []
    for _ in range(n_draws):
        perm = rng.permutation(n_items)
        groups: List[np.ndarray] = []
        offset = 0
        for s in sizes:
            groups.append(np.sort(perm[offset : offset + s]).astype(np.int64))
            offset += s
        draws.append(groups)
    return draws


def sample_distinct_token_twins(
    token_ids: Sequence[Any],
    group_sizes: Sequence[int],
    n_draws: int,
    seed: int = 0,
) -> List[List[np.ndarray]]:
    """Sample distinct-token-diversity-matched random partitions (Measurement Law a).

    Groups identical surface tokens together into token-type buckets, shuffles
    buckets randomly on each draw, and packs whole buckets into groups of exact
    target sizes (splitting at most one boundary bucket when needed to hit exact
    group_sizes). This preserves the distinct-token clumpiness / diversity of
    real clusters while randomizing which token types belong to which group.

    Args:
        token_ids: Length-N sequence of token IDs or surface token strings.
        group_sizes: Target sizes of disjoint groups (sum <= N).
        n_draws: Number of independent twin draws.
        seed: Deterministic RNG seed.

    Returns:
        List of length n_draws; each entry is a list of int64 index arrays
        matching group_sizes.
    """
    toks = list(token_ids)
    n_items = len(toks)
    sizes = [int(s) for s in group_sizes]
    if any(s <= 0 for s in sizes):
        raise ValueError("All group_sizes must be positive")
    if sum(sizes) > n_items:
        raise ValueError(f"sum(group_sizes)={sum(sizes)} exceeds n_items={n_items}")
    if n_draws < 1:
        raise ValueError("n_draws must be >= 1")

    # Build token-type buckets once
    buckets_map: Dict[Any, List[int]] = {}
    for idx, tok in enumerate(toks):
        buckets_map.setdefault(tok, []).append(idx)
    bucket_list = [np.asarray(v, dtype=np.int64) for v in buckets_map.values()]
    n_buckets = len(bucket_list)

    rng = np.random.default_rng(seed)
    draws: List[List[np.ndarray]] = []

    for _ in range(n_draws):
        # Randomly order token types and shuffle indices within each type
        b_order = rng.permutation(n_buckets)
        flat_stream: List[np.ndarray] = []
        for bi in b_order:
            b_idx = bucket_list[int(bi)]
            if b_idx.size > 1:
                b_idx = rng.permutation(b_idx)
            flat_stream.append(b_idx)
        ordered_indices = np.concatenate(flat_stream)

        groups: List[np.ndarray] = []
        offset = 0
        for s in sizes:
            groups.append(np.sort(ordered_indices[offset : offset + s]).astype(np.int64))
            offset += s
        draws.append(groups)

    return draws


def _rss_linear_and_hinge(
    y: np.ndarray,
    x: np.ndarray,
    t_b: int,
) -> Tuple[float, float]:
    """Compute RSS for 2-param linear model and 4-param broken-line hinge at t_b."""
    n = y.shape[0]
    X_lin = np.column_stack([np.ones(n, dtype=np.float64), x])
    beta_lin, _, _, _ = np.linalg.lstsq(X_lin, y, rcond=None)
    resid_lin = y - X_lin @ beta_lin
    rss_lin = float(np.dot(resid_lin, resid_lin))

    x_b = x[t_b]
    step = (x >= x_b).astype(np.float64)
    hinge = np.maximum(0.0, x - x_b)
    X_hinge = np.column_stack([np.ones(n, dtype=np.float64), x, step, hinge])
    beta_h, _, _, _ = np.linalg.lstsq(X_hinge, y, rcond=None)
    resid_h = y - X_hinge @ beta_h
    rss_hinge = float(np.dot(resid_h, resid_h))
    return rss_lin, rss_hinge


def evaluate_hinge_break_at(
    y_t: Sequence[float],
    t_b: int,
    x_t: Optional[Sequence[float]] = None,
    eps: float = 1e-12,
) -> float:
    """Evaluate the 4-param vs 2-param F-statistic at a fixed breakpoint t_b.

    F(t_b) = ((RSS_lin - RSS_hinge(t_b)) / 2) / (RSS_hinge(t_b) / (T - 4))
    """
    y = np.asarray(y_t, dtype=np.float64)
    if y.ndim != 1:
        raise ValueError("y_t must be 1D")
    T = y.shape[0]
    if T < 5:
        raise ValueError(f"Need at least T >= 5 checkpoints for hinge-break test, got {T}")
    if not (2 <= t_b <= T - 2):
        raise ValueError(f"t_b={t_b} out of valid range [2, {T - 2}]")

    x = (
        np.arange(T, dtype=np.float64)
        if x_t is None
        else np.asarray(x_t, dtype=np.float64)
    )
    rss_lin, rss_hinge = _rss_linear_and_hinge(y, x, t_b)
    if rss_lin <= eps:
        return 0.0
    num = max(0.0, rss_lin - rss_hinge) / 2.0
    denom = max(rss_hinge, eps * max(rss_lin, 1.0)) / float(T - 4)
    return float(num / denom)


def sup_f_hinge_break(
    y_t: Sequence[float],
    x_t: Optional[Sequence[float]] = None,
    eps: float = 1e-12,
) -> Tuple[float, int]:
    """Threshold-free sup-F hinge-break statistic over all valid breakpoints t_b.

    Computes max_{t_b in [2, T-2]} ((RSS_lin - RSS_hinge(t_b))/2) / (RSS_hinge(t_b)/(T-4)).

    Args:
        y_t: 1D trajectory of length T >= 5.
        x_t: Optional 1D coordinate vector (defaults to 0..T-1).
        eps: Numerical floor for zero-residual denominator protection.

    Returns:
        (sup_f, best_t_b): Maximum F-statistic and argmax breakpoint index
        (-1 if trajectory is constant).
    """
    y = np.asarray(y_t, dtype=np.float64)
    if y.ndim != 1:
        raise ValueError("y_t must be 1D")
    T = y.shape[0]
    if T < 5:
        raise ValueError(f"Need at least T >= 5 checkpoints, got {T}")

    x = (
        np.arange(T, dtype=np.float64)
        if x_t is None
        else np.asarray(x_t, dtype=np.float64)
    )

    X_lin = np.column_stack([np.ones(T, dtype=np.float64), x])
    beta_lin, _, _, _ = np.linalg.lstsq(X_lin, y, rcond=None)
    resid_lin = y - X_lin @ beta_lin
    rss_lin = float(np.dot(resid_lin, resid_lin))
    if rss_lin <= eps:
        return 0.0, -1

    best_f = -1.0
    best_tb = -1
    floor = eps * max(rss_lin, 1.0)
    df_den = float(T - 4)

    for t_b in range(2, T - 1):
        x_b = x[t_b]
        step = (x >= x_b).astype(np.float64)
        hinge = np.maximum(0.0, x - x_b)
        X_h = np.column_stack([np.ones(T, dtype=np.float64), x, step, hinge])
        beta_h, _, _, _ = np.linalg.lstsq(X_h, y, rcond=None)
        resid_h = y - X_h @ beta_h
        rss_h = float(np.dot(resid_h, resid_h))
        f_val = (max(0.0, rss_lin - rss_h) / 2.0) / (max(rss_h, floor) / df_den)
        if f_val > best_f:
            best_f = f_val
            best_tb = t_b

    return float(best_f), int(best_tb)


def sup_f_delta_over_twins(
    trajectories: np.ndarray,
    group_indices: Sequence[np.ndarray],
    token_ids: Optional[Sequence[Any]] = None,
    n_draws: int = 50,
    seed: int = 0,
    agg: str = "median",
    fixed_t_breaks: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Compare real cluster sup-F hinge-break against random & distinct-token twins.

    Args:
        trajectories: [T, N] array of exemplar trajectories over T checkpoints.
        group_indices: List of index arrays (one per cluster).
        token_ids: Optional length-N token IDs for distinct-token twins.
        n_draws: Number of twin draws.
        seed: Deterministic RNG seed.
        agg: 'median' or 'mean' aggregation across items in a group.
        fixed_t_breaks: Optional pre-detected t_b per group (for out-of-sample D_eval).
            If None, computes sup-F over all valid t_b.

    Returns:
        Dict with per-group f_real, t_births, f_rand_twin, f_dt_twin,
        delta_birth_rand, delta_birth_dt.
    """
    Y = np.asarray(trajectories, dtype=np.float64)
    if Y.ndim != 2:
        raise ValueError(f"Expected 2D trajectories [T, N], got {Y.shape}")
    _, n_items = Y.shape
    group_sizes = [int(len(g)) for g in group_indices]

    agg_fn = np.median if agg == "median" else np.mean

    f_real: List[float] = []
    t_births: List[int] = []
    for g_i, idx in enumerate(group_indices):
        y_g = agg_fn(Y[:, idx], axis=1)
        if fixed_t_breaks is not None and fixed_t_breaks[g_i] >= 2:
            f_val = evaluate_hinge_break_at(y_g, int(fixed_t_breaks[g_i]))
            tb = int(fixed_t_breaks[g_i])
        else:
            f_val, tb = sup_f_hinge_break(y_g)
        f_real.append(f_val)
        t_births.append(tb)

    rand_twins = sample_random_twins(n_items, group_sizes, n_draws=n_draws, seed=seed)
    f_rand_draws = np.zeros((n_draws, len(group_sizes)), dtype=np.float64)
    for d_i, twin_groups in enumerate(rand_twins):
        for g_i, idx in enumerate(twin_groups):
            y_g = agg_fn(Y[:, idx], axis=1)
            if fixed_t_breaks is not None and fixed_t_breaks[g_i] >= 2:
                f_rand_draws[d_i, g_i] = evaluate_hinge_break_at(
                    y_g, int(fixed_t_breaks[g_i])
                )
            else:
                f_rand_draws[d_i, g_i], _ = sup_f_hinge_break(y_g)
    f_rand_mean = f_rand_draws.mean(axis=0).tolist()

    if token_ids is not None:
        dt_twins = sample_distinct_token_twins(
            token_ids, group_sizes, n_draws=n_draws, seed=seed + 10_000
        )
        f_dt_draws = np.zeros((n_draws, len(group_sizes)), dtype=np.float64)
        for d_i, twin_groups in enumerate(dt_twins):
            for g_i, idx in enumerate(twin_groups):
                y_g = agg_fn(Y[:, idx], axis=1)
                if fixed_t_breaks is not None and fixed_t_breaks[g_i] >= 2:
                    f_dt_draws[d_i, g_i] = evaluate_hinge_break_at(
                        y_g, int(fixed_t_breaks[g_i])
                    )
                else:
                    f_dt_draws[d_i, g_i], _ = sup_f_hinge_break(y_g)
        f_dt_mean = f_dt_draws.mean(axis=0).tolist()
    else:
        f_dt_mean = list(f_rand_mean)

    return {
        "f_real": f_real,
        "t_births": t_births,
        "f_rand_twin": f_rand_mean,
        "f_dt_twin": f_dt_mean,
        "delta_birth_rand": [r - t for r, t in zip(f_real, f_rand_mean)],
        "delta_birth_dt": [r - t for r, t in zip(f_real, f_dt_mean)],
    }


def partition_active_kl_tiers(
    kl_vals: Sequence[float],
    active_mask: Sequence[bool],
) -> Dict[str, np.ndarray]:
    """Partition active firing tokens into cumulative causal KL mass bands.

    Bands (ordered from highest-KL tokens downward):
      - '0-20%'
      - '20-50%'
      - '50-80%'
      - '80-100%'

    Inactive tokens (~active_mask) are strictly excluded from all tiers.
    """
    kl = np.asarray(kl_vals, dtype=np.float64)
    mask = np.asarray(active_mask, dtype=bool)
    if kl.ndim != 1 or mask.ndim != 1 or kl.shape[0] != mask.shape[0]:
        raise ValueError("kl_vals and active_mask must be 1D of equal length")

    tiers = {
        "0-20%": np.zeros(0, dtype=np.int64),
        "20-50%": np.zeros(0, dtype=np.int64),
        "50-80%": np.zeros(0, dtype=np.int64),
        "80-100%": np.zeros(0, dtype=np.int64),
    }

    active_idx = np.nonzero(mask)[0]
    if active_idx.size == 0:
        return tiers

    active_kl = kl[active_idx]
    if not np.all(np.isfinite(active_kl)):
        raise ValueError("Active kl_vals contains non-finite entries")
    if np.any(active_kl < -1e-6):
        raise ValueError("Active kl_vals contains negative values (< -1e-6)")
    active_kl = np.maximum(active_kl, 0.0)

    total_kl = float(np.sum(active_kl))
    if total_kl <= 0.0:
        return tiers

    order = np.argsort(-active_kl, kind="mergesort")
    sorted_idx = active_idx[order]
    sorted_kl = active_kl[order]

    # Use entering cumulative fraction so the highest-KL token always lands in 0-20%
    cum = np.cumsum(sorted_kl)
    prev_frac = (cum - sorted_kl) / total_kl

    tiers["0-20%"] = sorted_idx[prev_frac < 0.20].astype(np.int64)
    tiers["20-50%"] = sorted_idx[(prev_frac >= 0.20) & (prev_frac < 0.50)].astype(np.int64)
    tiers["50-80%"] = sorted_idx[(prev_frac >= 0.50) & (prev_frac < 0.80)].astype(np.int64)
    tiers["80-100%"] = sorted_idx[prev_frac >= 0.80].astype(np.int64)
    return tiers


def residual_lineage_regression(
    i_marked: Sequence[float],
    s_stat: Sequence[float],
    same_lineage: Sequence[float],
    delta_log_freq: Sequence[float],
    n_boot: int = 500,
    seed: int = 0,
) -> Dict[str, Any]:
    """Static Distributional Sufficiency & Residual Lineage Regression (fp64 OLS).

    Fits:
      I_marked = beta_0 + beta_1 * S_stat + beta_2 * same_lineage + beta_3 * delta_log_freq + eps

    Returns:
      Dict with beta_0..beta_3, r2, r2_dist_only, se_beta_0..se_beta_3, se_r2, n_obs.
    """
    y = np.asarray(i_marked, dtype=np.float64)
    x1 = np.asarray(s_stat, dtype=np.float64)
    x2 = np.asarray(same_lineage, dtype=np.float64)
    x3 = np.asarray(delta_log_freq, dtype=np.float64)

    n = y.shape[0]
    if not (y.ndim == x1.ndim == x2.ndim == x3.ndim == 1):
        raise ValueError("All regression inputs must be 1D")
    if not (x1.shape[0] == x2.shape[0] == x3.shape[0] == n):
        raise ValueError("All regression inputs must have equal length")
    if n < 5:
        raise ValueError(f"Need at least 5 observations for 4-param regression, got {n}")

    X = np.column_stack([np.ones(n, dtype=np.float64), x1, x2, x3])
    if not (np.all(np.isfinite(y)) and np.all(np.isfinite(X))):
        raise ValueError("Regression inputs contain non-finite values")

    def _fit_ols(X_mat: np.ndarray, y_vec: np.ndarray) -> Tuple[np.ndarray, float]:
        beta, _, _, _ = np.linalg.lstsq(X_mat, y_vec, rcond=None)
        pred = X_mat @ beta
        ss_res = float(np.sum((y_vec - pred) ** 2))
        ss_tot = float(np.sum((y_vec - np.mean(y_vec)) ** 2))
        r2_val = 0.0 if ss_tot <= 1e-15 else float(1.0 - ss_res / ss_tot)
        return beta, r2_val

    beta, r2 = _fit_ols(X, y)
    _, r2_dist_only = _fit_ols(X[:, :2], y)

    rng = np.random.default_rng(seed)
    boot_betas = np.empty((n_boot, 4), dtype=np.float64)
    boot_r2 = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        bb, br2 = _fit_ols(X[idx], y[idx])
        boot_betas[b] = bb
        boot_r2[b] = br2

    se_betas = boot_betas.std(axis=0, ddof=1)
    se_r2 = float(boot_r2.std(ddof=1))

    return {
        "beta_0": float(beta[0]),
        "beta_1": float(beta[1]),
        "beta_2": float(beta[2]),
        "beta_3": float(beta[3]),
        "r2": float(r2),
        "r2_dist_only": float(r2_dist_only),
        "se_beta_0": float(se_betas[0]),
        "se_beta_1": float(se_betas[1]),
        "se_beta_2": float(se_betas[2]),
        "se_beta_3": float(se_betas[3]),
        "se_r2": se_r2,
        "n_obs": int(n),
    }


def _cosine_silhouette_fp64(X: np.ndarray, labels: np.ndarray, normalize: bool = True) -> float:
    """Mean cosine silhouette score in fp64 (pure NumPy, zero sklearn dependency)."""
    Xn = cosine_normalize(X) if normalize else np.asarray(X, dtype=np.float64)
    lbl = np.asarray(labels, dtype=np.int64)
    uniq = np.unique(lbl)
    if uniq.size < 2 or Xn.shape[0] <= uniq.size:
        return 0.0

    if normalize:
        dist = np.clip(1.0 - (Xn @ Xn.T), 0.0, 2.0)
    else:
        sq = np.sum(Xn * Xn, axis=1, keepdims=True)
        dist = np.sqrt(np.maximum(sq + sq.T - 2.0 * (Xn @ Xn.T), 0.0))

    n = Xn.shape[0]
    sils = np.zeros(n, dtype=np.float64)
    cluster_indices = {int(c): np.nonzero(lbl == c)[0] for c in uniq}

    for i in range(n):
        ci = int(lbl[i])
        own = cluster_indices[ci]
        if own.size <= 1:
            sils[i] = 0.0
            continue
        a_i = float(np.sum(dist[i, own]) / (own.size - 1))
        b_i = float("inf")
        for c_other, idx_other in cluster_indices.items():
            if c_other == ci or idx_other.size == 0:
                continue
            d_other = float(np.mean(dist[i, idx_other]))
            if d_other < b_i:
                b_i = d_other
        denom = max(a_i, b_i, 1e-12)
        sils[i] = (b_i - a_i) / denom

    return float(np.mean(sils))


def adaptive_ward_select_k(
    X_clu: np.ndarray,
    X_ev: np.ndarray,
    k_max: int = 6,
    min_cluster_size: int = 4,
    normalize: bool = True,
    min_ari: float = 0.30,
    min_sil: float = 0.12,
) -> Dict[str, Any]:
    """Select K* in {1..k_max} via held-out OOS Ward cluster transfer (silhouette & OOS ARI).

    Distinguishes monosemantic / unimodal neurons (K*=1) from multi-mode neurons (K*>=2)
    strictly out-of-sample:
      1. Fit Ward(K) on X_clu and transfer centroids to X_ev.
      2. Require every cluster on both X_clu and X_ev to have >= min_cluster_size items.
      3. Evaluate OOS silhouette S_oos(K) and OOS transfer ARI against independent Ward(K) on X_ev.
      4. Reject K>=2 unless S_oos(K) >= min_sil and ARI_oos(K) >= min_ari; otherwise select
         K* maximizing S_oos(K) * max(0, ARI_oos(K)).
    """
    Xc = np.asarray(X_clu, dtype=np.float64)
    Xe = np.asarray(X_ev, dtype=np.float64)
    if Xc.ndim != 2 or Xe.ndim != 2 or Xc.shape[1] != Xe.shape[1]:
        raise ValueError(f"X_clu and X_ev must be 2D with matching feature dim, got {Xc.shape} vs {Xe.shape}")

    n_clu = Xc.shape[0]
    n_ev = Xe.shape[0]
    max_feasible_k = min(int(k_max), n_clu // max(min_cluster_size, 1), n_ev // max(min_cluster_size, 1))

    scores_by_k: Dict[int, Dict[str, Any]] = {}
    best_k = 1
    best_score = -1.0
    best_sil = 0.0
    best_ari = 0.0
    best_fit: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None

    for k in range(2, max_feasible_k + 1):
        lbl_clu, centroids = ward_cluster_fit(Xc, n_clusters=k, normalize=normalize)
        counts_clu = np.bincount(lbl_clu, minlength=k)
        if int(counts_clu.min()) < min_cluster_size:
            scores_by_k[k] = {"sil_oos": 0.0, "ari_oos": 0.0, "score": 0.0, "valid": False}
            continue

        lbl_oos = assign_nearest_centroid(Xe, centroids, normalize=normalize)
        counts_ev = np.bincount(lbl_oos, minlength=k)
        if int(counts_ev.min()) < min_cluster_size:
            scores_by_k[k] = {"sil_oos": 0.0, "ari_oos": 0.0, "score": 0.0, "valid": False}
            continue

        lbl_ev_indep, _ = ward_cluster_fit(Xe, n_clusters=k, normalize=normalize)
        ari_oos = adjusted_rand_index(lbl_oos, lbl_ev_indep)
        sil_oos = _cosine_silhouette_fp64(Xe, lbl_oos, normalize=normalize)
        score = float(sil_oos * max(0.0, ari_oos))
        passes_gate = (ari_oos >= min_ari) and (sil_oos >= min_sil)

        scores_by_k[k] = {
            "sil_oos": float(sil_oos),
            "ari_oos": float(ari_oos),
            "score": score,
            "valid": True,
            "passes_gate": bool(passes_gate),
        }

        if passes_gate and score > best_score:
            best_score = score
            best_k = k
            best_sil = float(sil_oos)
            best_ari = float(ari_oos)
            best_fit = (lbl_clu, lbl_oos, centroids)

    if best_k == 1 or best_fit is None:
        lbl_clu_1, centroids_1 = ward_cluster_fit(Xc, n_clusters=1, normalize=normalize)
        lbl_ev_1 = np.zeros(n_ev, dtype=np.int64)
        return {
            "k_star": 1,
            "labels_clu": lbl_clu_1,
            "labels_ev": lbl_ev_1,
            "centroids": centroids_1,
            "scores_by_k": scores_by_k,
            "best_sil_oos": 0.0,
            "best_ari_oos": 0.0,
        }

    lbl_clu_star, lbl_ev_star, centroids_star = best_fit
    return {
        "k_star": int(best_k),
        "labels_clu": lbl_clu_star,
        "labels_ev": lbl_ev_star,
        "centroids": centroids_star,
        "scores_by_k": scores_by_k,
        "best_sil_oos": best_sil,
        "best_ari_oos": best_ari,
    }


def bounded_i_marked(
    a_clean: Sequence[float],
    a_abl: Sequence[float],
    sign: float = 1.0,
    eps: float = 1e-6,
) -> float:
    """Bounded causal intervention impact normalized by mean(|a_clean|) + eps.

    Returns mean(sign * (a_clean - a_abl)) / (mean(|a_clean|) + eps), preventing
    denominator blowups on random-neuron nulls where mean(a_clean) ~ 0.
    """
    ac = np.asarray(a_clean, dtype=np.float64)
    aa = np.asarray(a_abl, dtype=np.float64)
    if ac.shape != aa.shape or ac.size == 0:
        raise ValueError(
            f"a_clean and a_abl must be non-empty arrays of matching shape, got {ac.shape} vs {aa.shape}"
        )
    s = 1.0 if float(sign) >= 0.0 else -1.0
    num = float(np.mean(s * (ac - aa)))
    denom = float(np.mean(np.abs(ac))) + float(eps)
    return float(num / denom)
