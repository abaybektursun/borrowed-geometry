"""Reusable Geometry & Platonic Computation Suite (Experiment 5).

All linear algebra runs strictly in ``fp64`` with zero ``n x n`` Gram matrices
and fails loudly on degenerate or non-finite inputs:

  - **Metric 1 (Representational Alignment):**
    ``debiased_linear_cka`` (exact Song et al. unbiased HSIC_1 in O(npq)),
    ``prepare_readout_matrix``, ``episode_disjoint_ridge_r2`` (5-fold
    episode-grouped CV, scale-invariant SVD Ridge), ``extract_model_depth_caches``,
    and ``compute_cross_family_cka_matrix``.
  - **Metric 2 (Zero-Shot Cross-Family Linear Circuit Stitching):**
    ``fit_closed_form_ridge_stitch`` (episode-disjoint 80/20 hidden-state MSE
    selection, zero task labels/gradients) and ``evaluate_zero_shot_stitch``
    (bidirectional ``A_first_half -> S -> B_second_half`` with all 3 mandatory
    internal controls: ``bypass_first_half``, ``bypass_second_half``, and
    ``episode_shuffled``).
  - **Metric 3 (Subspace Enrichment, Effective Rank, & Head Concordance):**
    ``compute_subspace_enrichment`` (scale-invariant Haar-normalized enrichment
    and empirical z-score), ``compute_effective_rank`` (Roy-Vetterli erank,
    variance-entropy rank, participation ratio), and ``compute_kendall_w``
    (tie-corrected Kendall's W with exact chi-square and permutation p-values).
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .tasks import TaskBatch, derive_seed


# ---------------------------------------------------------------------------
# Internal validation & fp64 SVD Ridge helpers
# ---------------------------------------------------------------------------

def _check_finite(t: Tensor, name: str) -> None:
    if not torch.isfinite(t).all():
        raise ValueError(f"{name} contains non-finite values (NaN or Inf)")


def _unbiased_linear_hsic_centered(Xc: Tensor, Yc: Tensor) -> float:
    """Exact Song et al. (2012) unbiased HSIC_1(X X^T, Y Y^T) in O(npq), zero n x n Gram.

    Assumes ``Xc`` (``[n, p]``) and ``Yc`` (``[n, q]``) are column-centered fp64 tensors
    (``Xc.sum(0) == 0``, ``Yc.sum(0) == 0``), which is algebraically identical to
    uncentered HSIC_1 because constant column shifts cancel identically in HSIC_1.
    """
    n = int(Xc.shape[0])
    dx = (Xc * Xc).sum(dim=1)  # [n]
    dy = (Yc * Yc).sum(dim=1)  # [n]
    cross = Xc.T @ Yc          # [p, q]
    tr_kl = (cross * cross).sum()
    dx_dot_dy = torch.dot(dx, dy)
    sum_dx = dx.sum()
    sum_dy = dy.sum()

    nf = float(n)
    val = (
        tr_kl
        - (nf / (nf - 2.0)) * dx_dot_dy
        + (sum_dx * sum_dy) / ((nf - 1.0) * (nf - 2.0))
    ) / (nf * (nf - 3.0))
    return float(val.item())


def _unbiased_linear_hsic_self_centered(Xc: Tensor) -> float:
    """Exact Song et al. (2012) unbiased self-HSIC_1(X X^T, X X^T) in O(np^2)."""
    n = int(Xc.shape[0])
    dx = (Xc * Xc).sum(dim=1)  # [n]
    gram_p = Xc.T @ Xc         # [p, p]
    tr_kk = (gram_p * gram_p).sum()
    dx_sq = torch.dot(dx, dx)
    sum_dx = dx.sum()

    nf = float(n)
    val = (
        tr_kk
        - (nf / (nf - 2.0)) * dx_sq
        + (sum_dx * sum_dx) / ((nf - 1.0) * (nf - 2.0))
    ) / (nf * (nf - 3.0))
    return float(val.item())


def _eigh_gram_factors(Xc: Tensor) -> tuple[Tensor, Tensor, float, str]:
    """Compute exact fp64 eigendecomposition of the smaller Gram matrix of ``Xc``.

    Returns ``(evals, eigvecs, eig_scale, mode)`` where ``mode`` is:
    - ``"primal"`` when ``n >= d`` (``G = Xc.T @ Xc``, shape ``[d, d]``)
    - ``"dual"`` when ``n < d`` (``K = Xc @ Xc.T``, shape ``[n, n]``)
    ``eig_scale`` equals ``mean(S^2)`` over ``min(n, d)`` singular values to machine precision.
    """
    n, d = int(Xc.shape[0]), int(Xc.shape[1])
    if n >= d:
        G = Xc.T @ Xc
        G = 0.5 * (G + G.T)
        evals, V = torch.linalg.eigh(G)
        evals = evals.clamp_min(0.0)
        return evals, V, float(evals.mean().item()), "primal"
    K = Xc @ Xc.T
    K = 0.5 * (K + K.T)
    evals, U = torch.linalg.eigh(K)
    evals = evals.clamp_min(0.0)
    return evals, U, float(evals.mean().item()), "dual"


def _svd_ridge_fit(
    X_tr: Tensor,
    Y_tr: Tensor,
    alpha: float,
    *,
    precomputed_gram: tuple[Tensor, Tensor, Tensor, float, str] | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Fit scale-invariant fp64 Ridge: ``Y_hat = my + (X - mx) @ W``.

    Regularization is ``lam = alpha * mean(S^2)``, making predictions exactly
    invariant to global rescaling ``X -> c * X`` and consistent across sample counts
    and ambient dimensions. Uses exact Gram ``eigh`` for ``min(n, d) > 256`` and
    ``alpha >= 1e-6`` (bit-equivalent to SVD to ``< 1e-11`` while ``50x-200x`` faster
    on high-dimensional GPU tensors).
    """
    my = Y_tr.mean(dim=0)
    Yc = Y_tr - my
    if precomputed_gram is not None:
        mx, evals, Q, eig_scale, mode = precomputed_gram
        Xc = X_tr - mx
    else:
        mx = X_tr.mean(dim=0)
        Xc = X_tr - mx
        min_dim = min(int(Xc.shape[0]), int(Xc.shape[1]))
        if min_dim <= 256 or float(alpha) < 1e-6:
            U, S, Vh = torch.linalg.svd(Xc, full_matrices=False)
            eig_scale = float((S * S).mean().item())
            if eig_scale <= 0.0 or not math.isfinite(eig_scale):
                raise ValueError("Degenerate zero-variance source matrix in SVD Ridge fit")
            lam = float(alpha) * eig_scale
            filt = S / (S * S + lam)
            W = Vh.T @ (filt.unsqueeze(1) * (U.T @ Yc))  # [d_x, d_y]
            b = my - mx @ W                              # [d_y]
            return W, b, mx, my
        evals, Q, eig_scale, mode = _eigh_gram_factors(Xc)

    if eig_scale <= 0.0 or not math.isfinite(eig_scale):
        raise ValueError("Degenerate zero-variance source matrix in SVD Ridge fit")
    lam = float(alpha) * eig_scale
    inv_filt = 1.0 / (evals + lam)
    if mode == "primal":
        # Q = V ([d_x, d_x]): W = V diag(1/(s^2 + lam)) V^T (Xc^T Yc)
        XtY = Xc.T @ Yc
        W = Q @ (inv_filt.unsqueeze(1) * (Q.T @ XtY))
    else:
        # Q = U ([n, n]): W = Xc^T U diag(1/(s^2 + lam)) U^T Yc
        UtY = Q.T @ Yc
        W = Xc.T @ (Q @ (inv_filt.unsqueeze(1) * UtY))
    b = my - mx @ W
    return W, b, mx, my


# ---------------------------------------------------------------------------
# Metric 1 — Debiased Linear CKA & Episode-Disjoint Ridge R^2
# ---------------------------------------------------------------------------

def debiased_linear_cka(X: Tensor, Y: Tensor) -> float:
    """Exact Song et al. (2012) debiased linear CKA in fp64 with O(npq) complexity.

    Never materializes an ``n x n`` Gram matrix and never clamps the numerator so
    independent null pairs center cleanly around ``0.0``. Fails loud on degenerate
    inputs (``n < 4``, non-finite values, or ``hsic_xx <= 0`` / ``hsic_yy <= 0``).
    """
    if X.ndim != 2 or Y.ndim != 2:
        raise ValueError(f"Expected 2D matrices [n, p] and [n, q], got {tuple(X.shape)} and {tuple(Y.shape)}")
    if X.shape[0] != Y.shape[0]:
        raise ValueError(f"Mismatched row counts: X={X.shape[0]}, Y={Y.shape[0]}")
    n = int(X.shape[0])
    if n < 4:
        raise ValueError(f"Debiased linear CKA requires n >= 4, got n={n}")
    if X.shape[1] < 1 or Y.shape[1] < 1:
        raise ValueError(f"Feature dimensions must be >= 1, got {X.shape[1]}, {Y.shape[1]}")

    Xd = X.detach().to(dtype=torch.float64)
    Yd = Y.detach().to(dtype=torch.float64)
    _check_finite(Xd, "X")
    _check_finite(Yd, "Y")

    Xc = Xd - Xd.mean(dim=0, keepdim=True)
    Yc = Yd - Yd.mean(dim=0, keepdim=True)

    hsic_xx = _unbiased_linear_hsic_self_centered(Xc)
    hsic_yy = _unbiased_linear_hsic_self_centered(Yc)
    if not math.isfinite(hsic_xx) or hsic_xx <= 0.0:
        raise ValueError(f"Degenerate debiased linear CKA denominator: hsic_xx={hsic_xx}")
    if not math.isfinite(hsic_yy) or hsic_yy <= 0.0:
        raise ValueError(f"Degenerate debiased linear CKA denominator: hsic_yy={hsic_yy}")

    hsic_xy = _unbiased_linear_hsic_centered(Xc, Yc)
    if not math.isfinite(hsic_xy):
        raise ValueError(f"Non-finite hsic_xy={hsic_xy}")
    return float(hsic_xy / math.sqrt(hsic_xx * hsic_yy))


def prepare_readout_matrix(H: Tensor, pos_demeaned: bool = True) -> Tensor:
    """Flatten ``[N, T_sel, H]`` readout activations to fp64 ``[N * T_sel, H]``.

    When ``pos_demeaned=True``, subtracts the per-position cross-episode mean
    ``[1, T_sel, H]`` before flattening to remove shared positional offsets.
    """
    if H.ndim != 3:
        raise ValueError(f"Expected 3D tensor [N, T_sel, H], got {tuple(H.shape)}")
    if H.shape[0] < 1 or H.shape[1] < 1 or H.shape[2] < 1:
        raise ValueError(f"Empty tensor passed to prepare_readout_matrix: {tuple(H.shape)}")
    Hd = H.detach().to(dtype=torch.float64)
    _check_finite(Hd, "H")
    if pos_demeaned:
        Hd = Hd - Hd.mean(dim=0, keepdim=True)
    return Hd.reshape(-1, Hd.shape[-1]).contiguous()


def _fit_cv_and_eval_ridge_direction(
    X_ep: Tensor,
    Y_ep: Tensor,
    n_tr: int,
    alphas: tuple[float, ...],
    top_pcs: int,
    pos_demeaned: bool,
) -> tuple[float, float, float]:
    """One direction ``X -> Y`` with episode-disjoint train/test split and 5-fold episode CV."""
    d_x = int(X_ep.shape[-1])
    d_y = int(Y_ep.shape[-1])
    X_tr_ep = X_ep[:n_tr]
    Y_tr_ep = Y_ep[:n_tr]
    X_te_ep = X_ep[n_tr:]
    Y_te_ep = Y_ep[n_tr:]

    n_folds = min(5, n_tr)
    fold_ids = torch.arange(n_tr) % n_folds
    cv_sse = {a: 0.0 for a in alphas}

    for f in range(n_folds):
        va_mask = fold_ids == f
        tr_mask = ~va_mask
        Xf_ep = X_tr_ep[tr_mask]
        Yf_ep = Y_tr_ep[tr_mask]
        Xv_ep = X_tr_ep[va_mask]
        Yv_ep = Y_tr_ep[va_mask]

        if pos_demeaned:
            pos_mx = Xf_ep.mean(dim=0, keepdim=True)
            pos_my = Yf_ep.mean(dim=0, keepdim=True)
            Xf = (Xf_ep - pos_mx).reshape(-1, d_x)
            Yf = (Yf_ep - pos_my).reshape(-1, d_y)
            Xv = (Xv_ep - pos_mx).reshape(-1, d_x)
            Yv = (Yv_ep - pos_my).reshape(-1, d_y)
        else:
            Xf = Xf_ep.reshape(-1, d_x)
            Yf = Yf_ep.reshape(-1, d_y)
            Xv = Xv_ep.reshape(-1, d_x)
            Yv = Yv_ep.reshape(-1, d_y)

        mx = Xf.mean(dim=0)
        my = Yf.mean(dim=0)
        U, S, Vh = torch.linalg.svd(Xf - mx, full_matrices=False)
        eig_scale = float((S * S).mean().item())
        if eig_scale <= 0.0 or not math.isfinite(eig_scale):
            raise ValueError("Degenerate zero-variance source fold in episode_disjoint_ridge_r2")

        UtY = U.T @ (Yf - my)        # [r, d_y]
        XvV = (Xv - mx) @ Vh.T       # [n_val, r]
        Yv_c = Yv - my

        for a in alphas:
            lam = a * eig_scale
            filt = S / (S * S + lam)
            pred_c = (XvV * filt.unsqueeze(0)) @ UtY
            cv_sse[a] += float(((Yv_c - pred_c) ** 2).sum().item())

    best_alpha = min(alphas, key=lambda a: cv_sse[a])

    # Refit on all n_tr training episodes (with strictly train-only position demeaning if enabled)
    if pos_demeaned:
        pos_mx_all = X_tr_ep.mean(dim=0, keepdim=True)
        pos_my_all = Y_tr_ep.mean(dim=0, keepdim=True)
        X_tr_flat = (X_tr_ep - pos_mx_all).reshape(-1, d_x)
        Y_tr_flat = (Y_tr_ep - pos_my_all).reshape(-1, d_y)
        X_te_flat = (X_te_ep - pos_mx_all).reshape(-1, d_x)
        Y_te_flat = (Y_te_ep - pos_my_all).reshape(-1, d_y)
    else:
        X_tr_flat = X_tr_ep.reshape(-1, d_x)
        Y_tr_flat = Y_tr_ep.reshape(-1, d_y)
        X_te_flat = X_te_ep.reshape(-1, d_x)
        Y_te_flat = Y_te_ep.reshape(-1, d_y)

    W, b, _, my_full = _svd_ridge_fit(X_tr_flat, Y_tr_flat, alpha=best_alpha)
    Y_hat = X_te_flat @ W + b

    sse_full = float(((Y_te_flat - Y_hat) ** 2).sum().item())
    sst_full = float(((Y_te_flat - Y_te_flat.mean(dim=0, keepdim=True)) ** 2).sum().item())
    if sst_full <= 0.0 or not math.isfinite(sst_full):
        raise ValueError("Degenerate zero-variance target test set in episode_disjoint_ridge_r2")
    r2_full = 1.0 - sse_full / sst_full

    # Project onto top-k PCs of Y_tr (strictly train-only basis, zero test leakage)
    k = min(int(top_pcs), int(Y_tr_flat.shape[0]), d_y)
    if k < 1:
        raise ValueError(f"top_pcs must yield k >= 1, got top_pcs={top_pcs}, d_y={d_y}")
    _, _, Vh_y = torch.linalg.svd(Y_tr_flat - my_full, full_matrices=False)
    P_k = Vh_y[:k].T  # [d_y, k]
    Y_te_proj = (Y_te_flat - my_full) @ P_k
    Y_hat_proj = (Y_hat - my_full) @ P_k
    sse_top = float(((Y_te_proj - Y_hat_proj) ** 2).sum().item())
    sst_top = float(((Y_te_proj - Y_te_proj.mean(dim=0, keepdim=True)) ** 2).sum().item())
    if sst_top <= 0.0 or not math.isfinite(sst_top):
        raise ValueError("Degenerate zero-variance top-PC target projection in episode_disjoint_ridge_r2")
    r2_top = 1.0 - sse_top / sst_top

    return float(r2_full), float(r2_top), float(best_alpha)


def episode_disjoint_ridge_r2(
    H_A: Tensor,
    H_B: Tensor,
    train_frac: float = 0.75,
    alphas: Sequence[float] = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 1e1, 1e2, 1e3),
    top_pcs: int = 32,
    pos_demeaned: bool = False,
) -> dict[str, float]:
    """Bidirectional episode-disjoint Ridge R^2 (full ambient & top-k target PCs) in fp64.

    Splits strictly by episode (``0..n_tr-1`` vs ``n_tr..N-1``) and selects scale-invariant
    SVD Ridge ``alpha`` via 5-fold episode-grouped cross-validation inside the training split.
    """
    if H_A.ndim != 3 or H_B.ndim != 3:
        raise ValueError(
            f"Expected 3D tensors [N, T_sel, H_A] and [N, T_sel, H_B], got {tuple(H_A.shape)}, {tuple(H_B.shape)}"
        )
    if H_A.shape[:2] != H_B.shape[:2]:
        raise ValueError(f"Mismatched [N, T_sel] shapes: {tuple(H_A.shape[:2])} vs {tuple(H_B.shape[:2])}")
    if not (0.0 < train_frac < 1.0):
        raise ValueError(f"train_frac must be in (0, 1), got {train_frac}")
    alpha_tuple = tuple(float(a) for a in alphas)
    if not alpha_tuple or any(a < 0.0 or not math.isfinite(a) for a in alpha_tuple):
        raise ValueError(f"Invalid alphas: {alphas}")

    N = int(H_A.shape[0])
    if N < 3:
        raise ValueError(f"episode_disjoint_ridge_r2 requires N >= 3 episodes, got N={N}")
    n_tr = max(2, min(N - 1, int(round(N * train_frac))))

    A_d = H_A.detach().to(dtype=torch.float64)
    B_d = H_B.detach().to(dtype=torch.float64)
    _check_finite(A_d, "H_A")
    _check_finite(B_d, "H_B")

    r2_ab_full, r2_ab_top, best_alpha_ab = _fit_cv_and_eval_ridge_direction(
        A_d, B_d, n_tr=n_tr, alphas=alpha_tuple, top_pcs=top_pcs, pos_demeaned=pos_demeaned
    )
    r2_ba_full, r2_ba_top, best_alpha_ba = _fit_cv_and_eval_ridge_direction(
        B_d, A_d, n_tr=n_tr, alphas=alpha_tuple, top_pcs=top_pcs, pos_demeaned=pos_demeaned
    )

    return {
        "r2_a_to_b_full": r2_ab_full,
        "r2_b_to_a_full": r2_ba_full,
        "sym_r2_full": 0.5 * (r2_ab_full + r2_ba_full),
        "r2_a_to_b_top32": r2_ab_top,
        "r2_b_to_a_top32": r2_ba_top,
        "sym_r2_top32": 0.5 * (r2_ab_top + r2_ba_top),
        "best_alpha_ab": best_alpha_ab,
        "best_alpha_ba": best_alpha_ba,
    }


class _StopAfterBackbone(Exception):
    pass


def _select_active_readout_positions(mask: Tensor) -> Tensor:
    """Auto-select pure active readout token indices from ``batch.mask`` ``[B, T]``.

    - For multi-step tasks (C1a/L4-B ``x``-queries, L4-A/LDS states, S5 states):
      returns the second half of masked positions ``active[len(active)//2 :]``.
    - For single-query tasks (2-Hop, 1-Hop): returns ``[final_query_pos]``.
    """
    mask_bool = mask > 0
    if mask_bool.ndim != 2 or mask_bool.shape[0] < 1:
        raise ValueError(f"Expected 2D mask [B, T], got {tuple(mask.shape)}")
    ref = mask_bool[0]
    if not mask_bool.equal(ref.unsqueeze(0).expand_as(mask_bool)):
        raise ValueError("All batch items must share identical active readout mask positions")
    active = torch.nonzero(ref, as_tuple=False).squeeze(-1)
    if active.numel() < 1:
        raise ValueError("Batch mask has zero active readout positions")
    return active[active.numel() // 2 :]


def _run_model_capture_layer_steps(
    model: nn.Module,
    batch_dev: TaskBatch,
    steps_to_capture: set[int],
) -> dict[int, Tensor]:
    """Run ``model`` up to backbone exit and capture hidden states at requested layer steps.

    Step ``0`` is the tensor entering ``backbone.layers[0]`` (after ``input_enc``,
    ``proj_in``, ``stats_matcher``, and any prefix registers in ``DeepSoftRegModel``).
    Step ``k`` (``1 <= k <= n_layers``) is the tensor exiting ``backbone.layers[k - 1]``.
    Stops immediately after ``model.backbone`` so decoder/loss never interfere.
    """
    backbone = getattr(model, "backbone", None)
    if backbone is None or not hasattr(backbone, "layers"):
        raise ValueError(f"Model {type(model).__name__} must expose `.backbone.layers`")
    layers = backbone.layers
    n_layers = len(layers)
    if n_layers < 1:
        raise ValueError("Backbone has zero layers")
    for st in steps_to_capture:
        if not (0 <= st <= n_layers):
            raise ValueError(f"Invalid layer step {st} for backbone with {n_layers} layers")

    captured: dict[int, Tensor] = {}
    handles: list[Any] = []

    if 0 in steps_to_capture:
        def _pre_hook(_mod: Any, args: Any, kwargs: Any) -> None:
            t = args[0] if args else kwargs["hidden_states"]
            captured[0] = t.detach().float()

        handles.append(layers[0].register_forward_pre_hook(_pre_hook, with_kwargs=True))

    for st in sorted(steps_to_capture):
        if st == 0:
            continue

        def _make_post_hook(step_idx: int):
            def _post_hook(_mod: Any, _inp: Any, out: Any) -> None:
                t = out[0] if isinstance(out, tuple) else out
                captured[step_idx] = t.detach().float()

            return _post_hook

        handles.append(layers[st - 1].register_forward_hook(_make_post_hook(st)))

    def _stop_hook(_mod: Any, _inp: Any, _out: Any) -> None:
        raise _StopAfterBackbone()

    handles.append(backbone.register_forward_hook(_stop_hook))

    try:
        try:
            model(batch_dev)
        except _StopAfterBackbone:
            pass
    finally:
        for h in handles:
            h.remove()

    missing = sorted(steps_to_capture - set(captured.keys()))
    if missing:
        raise RuntimeError(f"Failed to capture backbone steps {missing} on {type(model).__name__}")
    return captured


@torch.no_grad()
def extract_model_depth_caches(
    model: nn.Module,
    task: Any,
    length: int,
    n_episodes: int,
    device: torch.device | str,
    eval_tag: str = "exp5_geom",
    split: str = "test",
    batch_size: int = 32,
    norm_depths: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0),
) -> dict[str, Any]:
    """Extract compact fp32 CPU readout activations at normalized slice depths.

    Runs ``model`` on deterministic ``derive_seed(f"{eval_tag}::{task_id}::{split}::{length}::{bi}")``
    batches, strips any prefix registers (``DeepSoftRegModel``), selects pure active
    readout tokens (second-half queries/states or final query token), and returns both
    raw ``depths`` and residual updates ``delta_depths`` (``h_d - h_entry``).
    """
    if n_episodes < 1 or batch_size < 1:
        raise ValueError(f"n_episodes ({n_episodes}) and batch_size ({batch_size}) must be >= 1")
    backbone = getattr(model, "backbone", None)
    if backbone is None or not hasattr(backbone, "layers"):
        raise ValueError(f"Model {type(model).__name__} must expose `.backbone.layers`")
    n_layers = len(backbone.layers)

    depths_norm = [float(d) for d in norm_depths]
    for d in depths_norm:
        if not (0.0 <= d <= 1.0):
            raise ValueError(f"Normalized depths must be in [0.0, 1.0], got {d}")
    depth_keys = [f"{d:.2f}" for d in depths_norm]
    if len(set(depth_keys)) != len(depth_keys):
        raise ValueError(f"Duplicate formatted depth keys in norm_depths={norm_depths}")
    layer_steps = {dk: int(round(d * n_layers)) for dk, d in zip(depth_keys, depths_norm)}
    steps_needed = set(layer_steps.values()) | {0}

    task_id = task.name if hasattr(task, "name") else type(task).__name__
    was_training = model.training
    model.eval()

    chunks: dict[str, list[Tensor]] = {dk: [] for dk in depth_keys}
    delta_chunks: dict[str, list[Tensor]] = {dk: [] for dk in depth_keys}
    sel_pos_ref: Tensor | None = None
    total_n = 0

    try:
        n_batches = max(1, math.ceil(n_episodes / batch_size))
        for bi in range(n_batches):
            cur_bs = min(batch_size, n_episodes - bi * batch_size)
            if cur_bs <= 0:
                break
            seed = derive_seed(f"{eval_tag}::{task_id}::{split}::{length}::{bi}")
            batch = task.sample(batch_size=cur_bs, length=length, seed=seed)
            sel_pos = _select_active_readout_positions(batch.mask)
            if sel_pos_ref is None:
                sel_pos_ref = sel_pos.clone()
            elif not sel_pos.equal(sel_pos_ref):
                raise RuntimeError("Active readout positions changed across batches")

            T = int(batch.inputs.shape[1])
            batch_dev = TaskBatch(
                inputs=batch.inputs.to(device),
                targets=batch.targets.to(device),
                mask=batch.mask.to(device),
                length=batch.length,
            )
            captured = _run_model_capture_layer_steps(model, batch_dev, steps_needed)

            sel_dev = sel_pos.to(device)
            entry_sel = captured[0][:, -T:, :].index_select(1, sel_dev).cpu().float()
            _check_finite(entry_sel, "entry_activations")

            for dk in depth_keys:
                st = layer_steps[dk]
                h_sel = captured[st][:, -T:, :].index_select(1, sel_dev).cpu().float()
                _check_finite(h_sel, f"activations[{dk}]")
                chunks[dk].append(h_sel)
                delta_chunks[dk].append(h_sel - entry_sel)

            total_n += cur_bs
    finally:
        if was_training:
            model.train()

    depths_out = {dk: torch.cat(chunks[dk], dim=0).contiguous() for dk in depth_keys}
    delta_out = {dk: torch.cat(delta_chunks[dk], dim=0).contiguous() for dk in depth_keys}
    hidden_dim = int(next(iter(depths_out.values())).shape[-1])

    return {
        "depths": depths_out,
        "delta_depths": delta_out,
        "norm_depths": depths_norm,
        "layer_steps": layer_steps,
        "n_layers": n_layers,
        "hidden_dim": hidden_dim,
        "n_episodes": total_n,
        "selected_positions": [int(p) for p in sel_pos_ref.tolist()] if sel_pos_ref is not None else [],
    }


def _find_depth_key(depth_keys: list[str], target: float) -> str:
    exact = f"{target:.2f}"
    if exact in depth_keys:
        return exact
    return min(depth_keys, key=lambda k: abs(float(k) - target))


def compute_cross_family_cka_matrix(
    cache_a: dict[str, Any],
    cache_b: dict[str, Any],
    train_frac: float = 0.75,
    top_pcs: int = 32,
) -> dict[str, Any]:
    """Compute cross-family depth alignment matrices (CKA) + diagonal Ridge R^2 at 50% & 100%.

    Computes three ``|depths_a| x |depths_b|`` matrices:
      - ``raw_readout``: debiased linear CKA on raw active readout tokens
      - ``pos_demeaned``: debiased linear CKA after per-position cross-episode demeaning
      - ``delta_pos_demeaned``: debiased linear CKA on position-demeaned residual deltas
        ``h_d - h_entry`` (``None`` on depth ``0.00`` where delta is identically zero)

    Plus episode-disjoint bidirectional Ridge R^2 at 50% and 100% normalized depth
    (both position-demeaned ``ridge_r2`` and raw ``ridge_r2_raw``).
    """
    keys_a = list(cache_a["depths"].keys())
    keys_b = list(cache_b["depths"].keys())
    if not keys_a or not keys_b:
        raise ValueError("Empty depth caches passed to compute_cross_family_cka_matrix")

    shape_a = cache_a["depths"][keys_a[0]].shape[:2]
    shape_b = cache_b["depths"][keys_b[0]].shape[:2]
    if shape_a != shape_b:
        raise ValueError(f"Mismatched [N, T_sel] between cache_a {shape_a} and cache_b {shape_b}")

    raw_a = {k: prepare_readout_matrix(cache_a["depths"][k], pos_demeaned=False) for k in keys_a}
    raw_b = {k: prepare_readout_matrix(cache_b["depths"][k], pos_demeaned=False) for k in keys_b}
    pd_a = {k: prepare_readout_matrix(cache_a["depths"][k], pos_demeaned=True) for k in keys_a}
    pd_b = {k: prepare_readout_matrix(cache_b["depths"][k], pos_demeaned=True) for k in keys_b}

    dpd_a: dict[str, Tensor | None] = {}
    for k in keys_a:
        da = cache_a["delta_depths"][k]
        dpd_a[k] = None if float(da.abs().max().item()) == 0.0 else prepare_readout_matrix(da, pos_demeaned=True)
    dpd_b: dict[str, Tensor | None] = {}
    for k in keys_b:
        db = cache_b["delta_depths"][k]
        dpd_b[k] = None if float(db.abs().max().item()) == 0.0 else prepare_readout_matrix(db, pos_demeaned=True)

    mat_raw: list[list[float]] = []
    mat_pd: list[list[float]] = []
    mat_dpd: list[list[float | None]] = []

    for ka in keys_a:
        row_raw: list[float] = []
        row_pd: list[float] = []
        row_dpd: list[float | None] = []
        for kb in keys_b:
            row_raw.append(debiased_linear_cka(raw_a[ka], raw_b[kb]))
            row_pd.append(debiased_linear_cka(pd_a[ka], pd_b[kb]))
            if dpd_a[ka] is not None and dpd_b[kb] is not None:
                row_dpd.append(debiased_linear_cka(dpd_a[ka], dpd_b[kb]))
            else:
                row_dpd.append(None)
        mat_raw.append(row_raw)
        mat_pd.append(row_pd)
        mat_dpd.append(row_dpd)

    ridge_r2: dict[str, dict[str, float]] = {}
    ridge_r2_raw: dict[str, dict[str, float]] = {}
    for target_d, label in ((0.5, "0.50"), (1.0, "1.00")):
        ka = _find_depth_key(keys_a, target_d)
        kb = _find_depth_key(keys_b, target_d)
        ha = cache_a["depths"][ka]
        hb = cache_b["depths"][kb]
        ridge_r2[label] = episode_disjoint_ridge_r2(
            ha, hb, train_frac=train_frac, top_pcs=top_pcs, pos_demeaned=True
        )
        ridge_r2_raw[label] = episode_disjoint_ridge_r2(
            ha, hb, train_frac=train_frac, top_pcs=top_pcs, pos_demeaned=False
        )

    return {
        "depths_a": keys_a,
        "depths_b": keys_b,
        "raw_readout": mat_raw,
        "pos_demeaned": mat_pd,
        "delta_pos_demeaned": mat_dpd,
        "ridge_r2": ridge_r2,
        "ridge_r2_raw": ridge_r2_raw,
    }


# ---------------------------------------------------------------------------
# Metric 2 — Zero-Shot Cross-Family Linear Circuit Stitching
# ---------------------------------------------------------------------------

def fit_closed_form_ridge_stitch(
    Z_A: Tensor,
    Z_B: Tensor,
    val_frac: float = 0.2,
    alphas: Sequence[float] = (1e-3, 1e-2, 1e-1, 1.0, 1e1, 1e2, 1e3),
    *,
    precomputed_full_gram: tuple[Tensor, Tensor, Tensor, float, str] | None = None,
) -> dict[str, Any]:
    """Fit a zero-shot closed-form fp64 Ridge linear stitch ``Z_B ~= Z_A @ S.T + b``.

    Splits ``Z_A`` (``[N_cal, T_cal, H_A]``) and ``Z_B`` (``[N_cal, T_cal, H_B]``)
    strictly **by episode** (80/20 default), selects ``alpha*`` strictly by midpoint
    hidden-state MSE on validation episodes (ZERO task labels or gradients), and
    refits on all ``N_cal`` episodes with scaled ``lambda* = alpha* * mean(S_full^2)``.
    """
    if Z_A.ndim != 3 or Z_B.ndim != 3:
        raise ValueError(
            f"Expected 3D tensors [N_cal, T_cal, H_A] and [N_cal, T_cal, H_B], got {tuple(Z_A.shape)}, {tuple(Z_B.shape)}"
        )
    if Z_A.shape[:2] != Z_B.shape[:2]:
        raise ValueError(f"Mismatched [N_cal, T_cal]: {tuple(Z_A.shape[:2])} vs {tuple(Z_B.shape[:2])}")
    if not (0.0 < val_frac < 1.0):
        raise ValueError(f"val_frac must be in (0, 1), got {val_frac}")
    alpha_tuple = tuple(float(a) for a in alphas)
    if not alpha_tuple or any(a < 0.0 or not math.isfinite(a) for a in alpha_tuple):
        raise ValueError(f"Invalid alphas: {alphas}")

    N_cal, _, H_A = Z_A.shape
    H_B = int(Z_B.shape[-1])
    if N_cal < 2:
        raise ValueError(f"fit_closed_form_ridge_stitch requires N_cal >= 2 episodes, got {N_cal}")

    n_val = max(1, min(N_cal - 1, int(round(N_cal * val_frac))))
    n_tr = N_cal - n_val

    Ad = Z_A.detach().to(dtype=torch.float64)
    Bd = Z_B.detach().to(dtype=torch.float64)
    _check_finite(Ad, "Z_A")
    _check_finite(Bd, "Z_B")

    X_tr = Ad[:n_tr].reshape(-1, H_A)
    Y_tr = Bd[:n_tr].reshape(-1, H_B)
    X_va = Ad[n_tr:].reshape(-1, H_A)
    Y_va = Bd[n_tr:].reshape(-1, H_B)

    mx = X_tr.mean(dim=0)
    my = Y_tr.mean(dim=0)
    X_tr_c = X_tr - mx
    Y_tr_c = Y_tr - my
    X_va_c = X_va - mx
    Yv_c = Y_va - my
    n_va_elems = float(Y_va.numel())
    sst_va = float(((Y_va - Y_va.mean(dim=0, keepdim=True)) ** 2).sum().item())
    if sst_va <= 0.0 or not math.isfinite(sst_va):
        raise ValueError("Degenerate zero-variance Z_B validation split in fit_closed_form_ridge_stitch")

    use_eigh = (min(int(X_tr_c.shape[0]), H_A) > 256) and all(a >= 1e-6 for a in alpha_tuple)
    best_alpha = alpha_tuple[0]
    best_val_sse = float("inf")
    if use_eigh:
        evals_tr, Q_tr, eig_scale, mode_tr = _eigh_gram_factors(X_tr_c)
        if eig_scale <= 0.0 or not math.isfinite(eig_scale):
            raise ValueError("Degenerate zero-variance Z_A training split in fit_closed_form_ridge_stitch")
        if mode_tr == "primal":
            XvQ = X_va_c @ Q_tr                 # [n_va_rows, H_A]
            QtXtY = Q_tr.T @ (X_tr_c.T @ Y_tr_c)
            for a in alpha_tuple:
                lam = a * eig_scale
                pred_c = (XvQ * (1.0 / (evals_tr + lam)).unsqueeze(0)) @ QtXtY
                sse = float(((Yv_c - pred_c) ** 2).sum().item())
                if sse < best_val_sse:
                    best_val_sse = sse
                    best_alpha = a
        else:
            XvXtQ = (X_va_c @ X_tr_c.T) @ Q_tr  # [n_va_rows, n_tr_rows]
            QtY = Q_tr.T @ Y_tr_c
            for a in alpha_tuple:
                lam = a * eig_scale
                pred_c = (XvXtQ * (1.0 / (evals_tr + lam)).unsqueeze(0)) @ QtY
                sse = float(((Yv_c - pred_c) ** 2).sum().item())
                if sse < best_val_sse:
                    best_val_sse = sse
                    best_alpha = a
    else:
        U, S_svd, Vh = torch.linalg.svd(X_tr_c, full_matrices=False)
        eig_scale = float((S_svd * S_svd).mean().item())
        if eig_scale <= 0.0 or not math.isfinite(eig_scale):
            raise ValueError("Degenerate zero-variance Z_A training split in fit_closed_form_ridge_stitch")
        UtY = U.T @ Y_tr_c       # [r, H_B]
        XvV = X_va_c @ Vh.T      # [n_va_rows, r]
        for a in alpha_tuple:
            lam = a * eig_scale
            filt = S_svd / (S_svd * S_svd + lam)
            pred_c = (XvV * filt.unsqueeze(0)) @ UtY
            sse = float(((Yv_c - pred_c) ** 2).sum().item())
            if sse < best_val_sse:
                best_val_sse = sse
                best_alpha = a

    val_hidden_mse = best_val_sse / n_va_elems
    val_hidden_r2 = 1.0 - best_val_sse / sst_va

    # Refit on all N_cal episodes with scaled lambda* = best_alpha * mean(S_full^2)
    X_all = Ad.reshape(-1, H_A)
    Y_all = Bd.reshape(-1, H_B)
    W_full, b_full, _, _ = _svd_ridge_fit(
        X_all, Y_all, alpha=best_alpha, precomputed_gram=precomputed_full_gram
    )

    S_out = W_full.T.to(dtype=torch.float32).contiguous()  # [H_B, H_A]
    b_out = b_full.to(dtype=torch.float32).contiguous()    # [H_B]
    return {
        "S": S_out,
        "b": b_out,
        "best_alpha": float(best_alpha),
        "val_hidden_r2": float(val_hidden_r2),
        "val_hidden_mse": float(val_hidden_mse),
    }


class _SubBackboneView(nn.Module):
    """Fallback zero-copy sub-slice view for backbones without ``sub_slice`` (e.g. RoPETransformer)."""

    def __init__(self, backbone: nn.Module, start_idx: int, end_idx: int):
        super().__init__()
        self.backbone = backbone
        self.start_idx = int(start_idx)
        self.end_idx = int(end_idx)
        self.layers = backbone.layers[self.start_idx : self.end_idx]
        self.hidden_dim = int(backbone.hidden_dim)

    def forward(self, x: Tensor, position_ids: Tensor | None = None) -> Tensor:
        B, T, H = x.shape
        if H != self.hidden_dim:
            raise ValueError(f"Expected hidden_dim={self.hidden_dim}, got {H}")
        bb = self.backbone

        # RoPETransformer path
        if hasattr(bb, "rope_base") and hasattr(bb, "head_dim"):
            from .backbones import _build_rope_from_positions

            h = x.to(dtype=bb.compute_dtype) if getattr(bb, "freeze", False) else x.float()
            if position_ids is None:
                position_ids = torch.arange(T, device=h.device).unsqueeze(0).expand(B, -1)
            else:
                position_ids = position_ids.to(device=h.device)
            cos, sin = _build_rope_from_positions(position_ids, bb.head_dim, bb.rope_base)
            for blk in self.layers:
                h = blk(h, cos, sin)
            return h.float()

        # FrozenHFSlice fallback path (when sub_slice is not defined on backbone)
        from .backbones import _build_4d_causal_mask

        h = x.to(dtype=bb.compute_dtype)
        device = h.device
        if position_ids is None:
            position_ids = torch.arange(T, device=device).unsqueeze(0).expand(B, -1)
        else:
            position_ids = position_ids.to(device=device)
        cache_position = torch.arange(T, device=device)

        sub_types = bb.layer_types[self.start_idx : self.end_idx]
        sub_psets = bb._layer_param_sets[self.start_idx : self.end_idx]
        mask_cache: dict[str | None, Tensor | None] = {}
        use_none_for_full = bb.attn_impl in ("sdpa", "flash_attention_2")
        use_bool_mask = bb.attn_impl == "sdpa"
        for lt in set(sub_types):
            if lt in ("sliding_attention", None) and bb.sliding_window is not None and T > bb.sliding_window:
                mask_cache[lt] = _build_4d_causal_mask(
                    B, T, h.dtype, device, sliding_window=bb.sliding_window, boolean=use_bool_mask
                )
            elif use_none_for_full:
                mask_cache[lt] = None
            else:
                mask_cache[lt] = _build_4d_causal_mask(
                    B, T, h.dtype, device, sliding_window=None, boolean=use_bool_mask
                )

        pos_cache: dict[str | None, tuple[Tensor, Tensor]] = {}
        if bb.rotary_emb is not None:
            for lt in set(sub_types):
                if bb._rotary_has_layer_type and lt is not None:
                    pos_cache[lt] = bb.rotary_emb(h, position_ids, layer_type=lt)
                else:
                    pos_cache[lt] = bb.rotary_emb(h, position_ids)

        shared_kv_states: dict[str, Any] = {}
        for layer, lt, pset in zip(self.layers, sub_types, sub_psets):
            kwargs: dict[str, Any] = {
                "attention_mask": mask_cache[lt],
                "position_ids": position_ids,
            }
            if "past_key_values" in pset:
                kwargs["past_key_values"] = None
            elif "past_key_value" in pset:
                kwargs["past_key_value"] = None
            if "use_cache" in pset:
                kwargs["use_cache"] = False
            if "cache_position" in pset:
                kwargs["cache_position"] = cache_position
            if "position_embeddings" in pset and bb.rotary_emb is not None:
                kwargs["position_embeddings"] = pos_cache[lt]
            if "shared_kv_states" in pset:
                kwargs["shared_kv_states"] = shared_kv_states

            out = layer(h, **kwargs)
            h = out[0] if isinstance(out, tuple) else out
        return h.float()


def _split_backbone_halves(backbone: nn.Module, split_idx: int) -> tuple[nn.Module, nn.Module]:
    """Split ``backbone`` into first ``split_idx`` layers and remaining ``L - split_idx`` layers.

    Uses ``backbone.sub_slice`` whenever available (supporting both inclusive
    ``[local_start, local_end]`` as in ``FrozenHFSlice.sub_slice`` and half-open
    ``[start, end)`` conventions cleanly), falling back to ``_SubBackboneView``.
    """
    n_layers = len(backbone.layers)
    if not (0 < split_idx < n_layers):
        raise ValueError(f"split_idx must satisfy 0 < split_idx < {n_layers}, got {split_idx}")

    if hasattr(backbone, "sub_slice") and callable(backbone.sub_slice):
        # Try inclusive [0, split_idx - 1] first (matches FrozenHFSlice.sub_slice)
        cand_inc = backbone.sub_slice(0, split_idx - 1)
        if len(cand_inc.layers) == split_idx:
            first = cand_inc
            second = backbone.sub_slice(split_idx, n_layers - 1)
        else:
            first = backbone.sub_slice(0, split_idx)
            second = backbone.sub_slice(split_idx, n_layers)
        if len(first.layers) != split_idx or len(second.layers) != (n_layers - split_idx):
            raise RuntimeError(
                f"sub_slice split mismatch: got ({len(first.layers)}, {len(second.layers)}), "
                f"expected ({split_idx}, {n_layers - split_idx})"
            )
        return first, second

    return _SubBackboneView(backbone, 0, split_idx), _SubBackboneView(backbone, split_idx, n_layers)


def _rms_norm_paramfree(x: Tensor, eps: float = 1e-6) -> Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)


def _is_deep_soft_reg(model: nn.Module) -> bool:
    return hasattr(model, "tap_local_indices") and hasattr(model, "band_logits")


def _model_readout_from_captured(
    model: nn.Module,
    captured: dict[int, Tensor],
    n_layers: int,
    T_data: int,
) -> Tensor:
    """Compute exact pre-``proj_out``/pre-``decoder`` ``[B, T_data, H]`` readout tensor."""
    if _is_deep_soft_reg(model):
        taps_idx = list(model.tap_local_indices)
        w_band = torch.softmax(model.band_logits.float(), dim=0)
        eps = float(getattr(model, "rms_eps", 1e-6))
        h_mix: Tensor | None = None
        for bi, idx in enumerate(taps_idx):
            t_i = captured[idx + 1][:, -T_data:, :].float()
            term = w_band[bi] * _rms_norm_paramfree(t_i, eps=eps)
            h_mix = term if h_mix is None else (h_mix + term)
        assert h_mix is not None
        return h_mix
    return captured[n_layers][:, -T_data:, :].float()


def _run_second_half_and_readout(
    dst_second: nn.Module,
    dst_model: nn.Module,
    split_dst: int,
    h_mapped: Tensor,
    T_data: int,
) -> Tensor:
    """Run ``dst_second(h_mapped)`` and produce exact pre-``proj_out``/``decoder`` readout."""
    if not _is_deep_soft_reg(dst_model):
        h_out = dst_second(h_mapped).float()
        return h_out[:, -T_data:, :]

    taps_idx = list(dst_model.tap_local_indices)
    needed_local = sorted({idx - split_dst for idx in taps_idx if idx >= split_dst})
    captured_local: dict[int, Tensor] = {}
    handles: list[Any] = []
    for loc_i in needed_local:
        def _make_hook(li: int):
            def _hook(_mod: Any, _inp: Any, out: Any) -> None:
                t = out[0] if isinstance(out, tuple) else out
                captured_local[li] = t.detach().float()
            return _hook
        handles.append(dst_second.layers[loc_i].register_forward_hook(_make_hook(loc_i)))

    try:
        dst_second(h_mapped)
    finally:
        for h in handles:
            h.remove()

    w_band = torch.softmax(dst_model.band_logits.float(), dim=0)
    eps = float(getattr(dst_model, "rms_eps", 1e-6))
    h_mix: Tensor | None = None
    for bi, idx in enumerate(taps_idx):
        if idx >= split_dst:
            t_i = captured_local[idx - split_dst][:, -T_data:, :]
        else:
            # Zero leakage from dst_first_half: use mapped midpoint state from src_first_half -> S
            t_i = h_mapped[:, -T_data:, :].float()
        term = w_band[bi] * _rms_norm_paramfree(t_i, eps=eps)
        h_mix = term if h_mix is None else (h_mix + term)
    assert h_mix is not None
    return h_mix


def _decode_from_backbone_exit(model: nn.Module, h_exit_data: Tensor) -> Tensor:
    """Apply ``model``'s output projection (if any), optional pre-readout RMSNorm, and linear decoder."""
    h = h_exit_data.float()
    if getattr(model, "proj_out", None) is not None:
        h = h @ model.proj_out.float()
    if getattr(model, "pre_readout_rmsnorm", False):
        h = _rms_norm_paramfree(h)
    return model.decoder(h).float()


def _batch_task_error(
    preds: Tensor,
    batch: TaskBatch,
    loss_kind: str,
    task: Any,
) -> tuple[float, int]:
    """Compute primary task error (lower is better) in fp64 for a single batch.

    Matches ``transfer.py`` / ``eval_s5_model_details`` exactly:
      - ``mse``: ``mse_second_half``
      - ``bce``: ``bit_err``
      - ``ce_groups``: ``slot_err_second_half``
    """
    _check_finite(preds, "stitched_preds")
    bs = int(batch.inputs.shape[0])
    mask_bool = batch.mask > 0
    preds_cpu = preds.detach().cpu()

    if loss_kind == "bce":
        pred_bits = (torch.sigmoid(preds_cpu.float()) > 0.5).double()
        tgt = batch.targets.double()
        bit_err_pos = (pred_bits != tgt).double().mean(dim=-1)  # [B, T]
        mask_f = mask_bool.double()
        denom = mask_f.sum().clamp_min(1.0)
        err = float(((bit_err_pos * mask_f).sum() / denom).item())
        return err * bs, bs

    if loss_kind == "mse":
        sq_err_pos = ((preds_cpu.double() - batch.targets.double()) ** 2).mean(dim=-1)  # [B, T]
        counts = mask_bool.sum(dim=-1)
        if counts.numel() > 0 and (counts == counts[0]).all() and int(counts[0].item()) > 0:
            n_m = int(counts[0].item())
            masked = sq_err_pos[mask_bool].view(bs, n_m)
            err = float(masked[:, n_m // 2 :].mean().item())
        else:
            vals = []
            for b in range(bs):
                row = sq_err_pos[b][mask_bool[b]]
                if row.numel() > 0:
                    vals.append(float(row[row.numel() // 2 :].mean().item()))
            err = sum(vals) / max(len(vals), 1)
        return err * bs, bs

    if loss_kind == "ce_groups":
        k_groups = int(getattr(task, "num_groups", getattr(task, "k_items")))
        k_classes = int(getattr(task, "num_classes", k_groups))
        counts = mask_bool.sum(dim=-1)
        n_m = int(counts[0].item())
        if not (counts == n_m).all() or n_m < 1:
            raise ValueError("ce_groups stitching requires uniform non-empty masked positions")
        logits_m = preds_cpu[mask_bool].view(bs, n_m, k_groups, k_classes).float()
        targets_m = batch.targets[mask_bool].view(bs, n_m, k_groups).long()
        pred_slots = logits_m.argmax(dim=-1)
        slot_err = (pred_slots != targets_m).double().mean(dim=-1)  # [B, n_m]
        err = float(slot_err[:, n_m // 2 :].mean().item())
        return err * bs, bs

    raise ValueError(f"Unsupported loss_kind for stitching: {loss_kind!r}")


def _compute_stitch_summary_metrics(
    stitched_val: float,
    intact_dst: float,
    intact_a: float,
    intact_b: float,
    trivial_metric: float,
) -> dict[str, float]:
    if intact_dst > 0.0:
        fidelity_ratio = stitched_val / intact_dst
    elif stitched_val == 0.0:
        fidelity_ratio = 1.0
    else:
        fidelity_ratio = float("inf")

    denom = trivial_metric - max(intact_a, intact_b)
    if abs(denom) < 1e-12:
        normalized_skill = 0.0
    else:
        normalized_skill = (trivial_metric - stitched_val) / denom

    return {
        "metric": float(stitched_val),
        "fidelity_ratio": float(fidelity_ratio),
        "normalized_skill": float(normalized_skill),
    }


@torch.no_grad()
def evaluate_zero_shot_stitch(
    model_a: nn.Module,
    model_b: nn.Module,
    split_a: int,
    split_b: int,
    task: Any,
    cal_length: int,
    test_length: int,
    device: torch.device | str,
    n_cal: int = 256,
    n_test: int = 256,
    batch_size: int = 32,
    trivial_metric: float = 1.0,
    val_frac: float = 0.2,
    alphas: Sequence[float] = (1e-3, 1e-2, 1e-1, 1.0, 1e1, 1e2, 1e3),
) -> dict[str, Any]:
    """Bidirectional zero-shot linear circuit stitching with 3 mandatory internal controls.

    Calibrates closed-form fp64 SVD Ridge linear maps on ``n_cal`` episodes at
    ``cal_length`` (using ZERO task labels or gradients) and evaluates on disjoint
    ``n_test`` episodes at ``test_length`` in both directions (``a_to_b`` and ``b_to_a``):

      - ``stitched``: ``src_first_half -> S -> dst_second_half -> decoder_dst``
      - ``bypass_first_half``: ``src_entry -> S -> dst_second_half -> decoder_dst``
      - ``bypass_second_half``: ``src_first_half -> S -> decoder_dst`` (fit to ``dst_exit``)
      - ``episode_shuffled``: ``src_first_half -> S_shuf -> dst_second_half -> decoder_dst``
        (fit on cyclically shifted calibration episodes to destroy episode alignment)

    Supports both ``LinearTransferModel`` (``P = 0``) and ``DeepSoftRegModel``
    (``P > 0`` prefix registers, aligning full ``[P + T]`` when ``P_a == P_b`` or
    data tokens ``[:, -T:, :]`` plus ``dst``'s causal constant midpoint prefix when
    ``P_a != P_b``).
    """
    if n_cal < 2 or n_test < 1 or batch_size < 1:
        raise ValueError(f"Invalid counts: n_cal={n_cal}, n_test={n_test}, batch_size={batch_size}")

    dev = torch.device(device)
    loss_kind = str(getattr(task, "loss_kind", getattr(model_a, "loss_kind", "bce")))
    task_id = task.name if hasattr(task, "name") else type(task).__name__

    _, second_a = _split_backbone_halves(model_a.backbone, split_a)
    _, second_b = _split_backbone_halves(model_b.backbone, split_b)
    n_layers_a = len(model_a.backbone.layers)
    n_layers_b = len(model_b.backbone.layers)
    steps_a = {0, split_a, n_layers_a}
    if _is_deep_soft_reg(model_a):
        steps_a |= {int(i) + 1 for i in model_a.tap_local_indices}
    steps_b = {0, split_b, n_layers_b}
    if _is_deep_soft_reg(model_b):
        steps_b |= {int(i) + 1 for i in model_b.tap_local_indices}

    was_train_a = model_a.training
    was_train_b = model_b.training
    model_a.eval()
    model_b.eval()

    try:
        # 1. Collect calibration hidden states (entry, mid, readout) for A and B on identical episodes
        cal_a_entry, cal_a_mid, cal_a_readout = [], [], []
        cal_b_entry, cal_b_mid, cal_b_readout = [], [], []
        T_cal: int | None = None

        n_cal_batches = max(1, math.ceil(n_cal / batch_size))
        for bi in range(n_cal_batches):
            cur_bs = min(batch_size, n_cal - bi * batch_size)
            if cur_bs <= 0:
                break
            seed = derive_seed(f"exp5_stitch::{task_id}::cal::{cal_length}::{bi}")
            batch = task.sample(batch_size=cur_bs, length=cal_length, seed=seed)
            T_cal = int(batch.inputs.shape[1])
            batch_dev = TaskBatch(
                inputs=batch.inputs.to(dev),
                targets=batch.targets.to(dev),
                mask=batch.mask.to(dev),
                length=batch.length,
            )
            cap_a = _run_model_capture_layer_steps(model_a, batch_dev, steps_a)
            cap_b = _run_model_capture_layer_steps(model_b, batch_dev, steps_b)
            cal_a_entry.append(cap_a[0].cpu())
            cal_a_mid.append(cap_a[split_a].cpu())
            cal_a_readout.append(_model_readout_from_captured(model_a, cap_a, n_layers_a, T_cal).cpu())
            cal_b_entry.append(cap_b[0].cpu())
            cal_b_mid.append(cap_b[split_b].cpu())
            cal_b_readout.append(_model_readout_from_captured(model_b, cap_b, n_layers_b, T_cal).cpu())

        assert T_cal is not None
        Za_entry = torch.cat(cal_a_entry, dim=0)     # [N_cal, P_a + T_cal, H_A]
        Za_mid = torch.cat(cal_a_mid, dim=0)
        Za_readout = torch.cat(cal_a_readout, dim=0) # [N_cal, T_cal, H_A]
        Zb_entry = torch.cat(cal_b_entry, dim=0)     # [N_cal, P_b + T_cal, H_B]
        Zb_mid = torch.cat(cal_b_mid, dim=0)
        Zb_readout = torch.cat(cal_b_readout, dim=0) # [N_cal, T_cal, H_B]

        P_a = int(Za_entry.shape[1]) - T_cal
        P_b = int(Zb_entry.shape[1]) - T_cal
        if P_a < 0 or P_b < 0:
            raise RuntimeError(f"Negative prefix length inferred: P_a={P_a}, P_b={P_b}")
        same_prefix = (P_a == 0 and P_b == 0)

        # Constant causal midpoint prefix states (independent of x under causal attention)
        prefix_a_mid = Za_mid[:1, :P_a, :].to(dev) if P_a > 0 else None
        prefix_b_mid = Zb_mid[:1, :P_b, :].to(dev) if P_b > 0 else None

        def _fit_direction_maps(
            Z_src_entry: Tensor,
            Z_src_mid: Tensor,
            Z_dst_mid: Tensor,
            Z_dst_readout: Tensor,
        ) -> dict[str, dict[str, Any]]:
            if same_prefix:
                src_mid_aln = Z_src_mid
                src_ent_aln = Z_src_entry
                dst_mid_aln = Z_dst_mid
            else:
                src_mid_aln = Z_src_mid[:, -T_cal:, :]
                src_ent_aln = Z_src_entry[:, -T_cal:, :]
                dst_mid_aln = Z_dst_mid[:, -T_cal:, :]

            def _fit_on_dev(src_t: Tensor, dst_t: Tensor) -> dict[str, Any]:
                out = fit_closed_form_ridge_stitch(
                    src_t.to(dev), dst_t.to(dev), val_frac=val_frac, alphas=alphas
                )
                out["S"] = out["S"].cpu()
                out["b"] = out["b"].cpu()
                return out

            main_fit = _fit_on_dev(src_mid_aln, dst_mid_aln)
            byp1_fit = _fit_on_dev(src_ent_aln, dst_mid_aln)
            # Bypass second half maps src_mid data tokens directly to dst pre-decoder readout
            byp2_fit = _fit_on_dev(Z_src_mid[:, -T_cal:, :], Z_dst_readout)
            # Control 3: episode-shuffled calibration (destroys episode correspondence, keeps marginals)
            shuf_fit = _fit_on_dev(torch.roll(src_mid_aln, shifts=1, dims=0), dst_mid_aln)
            return {
                "stitched": main_fit,
                "bypass_first_half": byp1_fit,
                "bypass_second_half": byp2_fit,
                "episode_shuffled": shuf_fit,
            }

        fits_ab = _fit_direction_maps(Za_entry, Za_mid, Zb_mid, Zb_readout)
        fits_ba = _fit_direction_maps(Zb_entry, Zb_mid, Za_mid, Za_readout)

        def _move_map(fit: dict[str, Any]) -> tuple[Tensor, Tensor]:
            return fit["S"].to(dev), fit["b"].to(dev)

        maps_ab = {k: _move_map(v) for k, v in fits_ab.items()}
        maps_ba = {k: _move_map(v) for k, v in fits_ba.items()}

        # 2. Evaluate intact models + stitched + 3 controls on disjoint test episodes
        sums: dict[str, float] = {
            "intact_a": 0.0,
            "intact_b": 0.0,
            "ab_stitched": 0.0,
            "ab_bypass_first_half": 0.0,
            "ab_bypass_second_half": 0.0,
            "ab_episode_shuffled": 0.0,
            "ba_stitched": 0.0,
            "ba_bypass_first_half": 0.0,
            "ba_bypass_second_half": 0.0,
            "ba_episode_shuffled": 0.0,
        }
        total_test = 0

        def _apply_and_finish_second_half(
            h_src: Tensor,
            S_mat: Tensor,
            b_vec: Tensor,
            dst_second: nn.Module,
            dst_model: nn.Module,
            split_dst: int,
            dst_prefix_mid: Tensor | None,
            T_data: int,
        ) -> Tensor:
            if same_prefix:
                h_mapped = F.linear(h_src.float(), S_mat, b_vec)
            else:
                h_data = F.linear(h_src[:, -T_data:, :].float(), S_mat, b_vec)
                if dst_prefix_mid is not None:
                    pfx = dst_prefix_mid.expand(h_data.shape[0], -1, -1)
                    h_mapped = torch.cat([pfx, h_data], dim=1)
                else:
                    h_mapped = h_data
            h_readout = _run_second_half_and_readout(dst_second, dst_model, split_dst, h_mapped, T_data)
            return _decode_from_backbone_exit(dst_model, h_readout)

        n_test_batches = max(1, math.ceil(n_test / batch_size))
        for bi in range(n_test_batches):
            cur_bs = min(batch_size, n_test - bi * batch_size)
            if cur_bs <= 0:
                break
            seed = derive_seed(f"exp5_stitch::{task_id}::test::{test_length}::{bi}")
            batch = task.sample(batch_size=cur_bs, length=test_length, seed=seed)
            T_te = int(batch.inputs.shape[1])
            batch_dev = TaskBatch(
                inputs=batch.inputs.to(dev),
                targets=batch.targets.to(dev),
                mask=batch.mask.to(dev),
                length=batch.length,
            )

            cap_a = _run_model_capture_layer_steps(model_a, batch_dev, steps_a)
            cap_b = _run_model_capture_layer_steps(model_b, batch_dev, steps_b)

            # Intact baselines (exact parity with model.forward for both LinearTransferModel & DeepSoftRegModel)
            preds_a = _decode_from_backbone_exit(model_a, _model_readout_from_captured(model_a, cap_a, n_layers_a, T_te))
            preds_b = _decode_from_backbone_exit(model_b, _model_readout_from_captured(model_b, cap_b, n_layers_b, T_te))
            sums["intact_a"] += _batch_task_error(preds_a, batch, loss_kind, task)[0]
            sums["intact_b"] += _batch_task_error(preds_b, batch, loss_kind, task)[0]

            # Direction A -> B
            p_ab = _apply_and_finish_second_half(
                cap_a[split_a], *maps_ab["stitched"], second_b, model_b, split_b, prefix_b_mid, T_te
            )
            p_ab_b1 = _apply_and_finish_second_half(
                cap_a[0], *maps_ab["bypass_first_half"], second_b, model_b, split_b, prefix_b_mid, T_te
            )
            p_ab_b2 = _decode_from_backbone_exit(
                model_b, F.linear(cap_a[split_a][:, -T_te:, :].float(), *maps_ab["bypass_second_half"])
            )
            p_ab_sh = _apply_and_finish_second_half(
                cap_a[split_a], *maps_ab["episode_shuffled"], second_b, model_b, split_b, prefix_b_mid, T_te
            )
            sums["ab_stitched"] += _batch_task_error(p_ab, batch, loss_kind, task)[0]
            sums["ab_bypass_first_half"] += _batch_task_error(p_ab_b1, batch, loss_kind, task)[0]
            sums["ab_bypass_second_half"] += _batch_task_error(p_ab_b2, batch, loss_kind, task)[0]
            sums["ab_episode_shuffled"] += _batch_task_error(p_ab_sh, batch, loss_kind, task)[0]

            # Direction B -> A
            p_ba = _apply_and_finish_second_half(
                cap_b[split_b], *maps_ba["stitched"], second_a, model_a, split_a, prefix_a_mid, T_te
            )
            p_ba_b1 = _apply_and_finish_second_half(
                cap_b[0], *maps_ba["bypass_first_half"], second_a, model_a, split_a, prefix_a_mid, T_te
            )
            p_ba_b2 = _decode_from_backbone_exit(
                model_a, F.linear(cap_b[split_b][:, -T_te:, :].float(), *maps_ba["bypass_second_half"])
            )
            p_ba_sh = _apply_and_finish_second_half(
                cap_b[split_b], *maps_ba["episode_shuffled"], second_a, model_a, split_a, prefix_a_mid, T_te
            )
            sums["ba_stitched"] += _batch_task_error(p_ba, batch, loss_kind, task)[0]
            sums["ba_bypass_first_half"] += _batch_task_error(p_ba_b1, batch, loss_kind, task)[0]
            sums["ba_bypass_second_half"] += _batch_task_error(p_ba_b2, batch, loss_kind, task)[0]
            sums["ba_episode_shuffled"] += _batch_task_error(p_ba_sh, batch, loss_kind, task)[0]

            total_test += cur_bs

        denom = float(max(total_test, 1))
        intact_a = sums["intact_a"] / denom
        intact_b = sums["intact_b"] / denom

        def _pack_direction(prefix_key: str, fits: dict[str, dict[str, Any]], intact_dst: float) -> dict[str, Any]:
            stitched_m = sums[f"{prefix_key}_stitched"] / denom
            b1_m = sums[f"{prefix_key}_bypass_first_half"] / denom
            b2_m = sums[f"{prefix_key}_bypass_second_half"] / denom
            sh_m = sums[f"{prefix_key}_episode_shuffled"] / denom

            main_summary = _compute_stitch_summary_metrics(
                stitched_m, intact_dst, intact_a, intact_b, trivial_metric
            )
            return {
                "stitched_metric": main_summary["metric"],
                "fidelity_ratio": main_summary["fidelity_ratio"],
                "normalized_skill": main_summary["normalized_skill"],
                "best_alpha": fits["stitched"]["best_alpha"],
                "val_hidden_r2": fits["stitched"]["val_hidden_r2"],
                "val_hidden_mse": fits["stitched"]["val_hidden_mse"],
                "controls": {
                    "bypass_first_half": {
                        **_compute_stitch_summary_metrics(b1_m, intact_dst, intact_a, intact_b, trivial_metric),
                        "best_alpha": fits["bypass_first_half"]["best_alpha"],
                        "val_hidden_r2": fits["bypass_first_half"]["val_hidden_r2"],
                        "val_hidden_mse": fits["bypass_first_half"]["val_hidden_mse"],
                    },
                    "bypass_second_half": {
                        **_compute_stitch_summary_metrics(b2_m, intact_dst, intact_a, intact_b, trivial_metric),
                        "best_alpha": fits["bypass_second_half"]["best_alpha"],
                        "val_hidden_r2": fits["bypass_second_half"]["val_hidden_r2"],
                        "val_hidden_mse": fits["bypass_second_half"]["val_hidden_mse"],
                    },
                    "episode_shuffled": {
                        **_compute_stitch_summary_metrics(sh_m, intact_dst, intact_a, intact_b, trivial_metric),
                        "best_alpha": fits["episode_shuffled"]["best_alpha"],
                        "val_hidden_r2": fits["episode_shuffled"]["val_hidden_r2"],
                        "val_hidden_mse": fits["episode_shuffled"]["val_hidden_mse"],
                    },
                },
            }

        return {
            "loss_kind": loss_kind,
            "cal_length": int(cal_length),
            "test_length": int(test_length),
            "n_cal": int(n_cal),
            "n_test": int(total_test),
            "split_a": int(split_a),
            "split_b": int(split_b),
            "prefix_a": P_a,
            "prefix_b": P_b,
            "trivial_metric": float(trivial_metric),
            "intact_a": float(intact_a),
            "intact_b": float(intact_b),
            "a_to_b": _pack_direction("ab", fits_ab, intact_dst=intact_b),
            "b_to_a": _pack_direction("ba", fits_ba, intact_dst=intact_a),
        }
    finally:
        if was_train_a:
            model_a.train()
        if was_train_b:
            model_b.train()


# ---------------------------------------------------------------------------
# Metric 3 — Scale-Invariant Subspace Enrichment, Effective Rank, & Kendall's W
# ---------------------------------------------------------------------------

def _orthonormal_basis_fp64(W: Tensor, name: str) -> Tensor:
    """Extract rank-aware fp64 orthonormal column basis ``[H, r]`` via SVD."""
    Wd = W.detach().to(dtype=torch.float64)
    _check_finite(Wd, name)
    U, S, _ = torch.linalg.svd(Wd, full_matrices=False)
    if S.numel() == 0 or float(S[0].item()) <= 0.0:
        raise ValueError(f"Degenerate zero matrix {name} in compute_subspace_enrichment")
    tol = float(max(Wd.shape)) * torch.finfo(torch.float64).eps * float(S[0].item())
    rank = int((S > tol).sum().item())
    if rank < 1:
        raise ValueError(f"Matrix {name} has numerical rank 0")
    return U[:, :rank].contiguous()


def compute_subspace_enrichment(
    W1: Tensor,
    W2: Tensor,
    n_haar_draws: int = 500,
    seed: int = 42,
) -> dict[str, float | int]:
    """Scale-invariant cross-task subspace enrichment vs Haar-random null in fp64.

    Accepts ``W1, W2`` with matching ambient dimension ``H`` either as column matrices
    ``[H, r1], [H, r2]`` (``H >= max(r1, r2)``) or row matrices ``[r1, H], [r2, H]``
    (e.g. decoder weights, automatically transposed to column space in ``R^H``).

    Computes principal angles, ``cos_theta_1``, ``mean_cos2``, scale-invariant
    enrichment ``E = ||U1^T U2||_F^2 / (r1 * r2 / H)``, and empirical ``z_score`` /
    Monte Carlo ``p_value`` over ``n_haar_draws`` Haar-random subspaces.
    """
    if W1.ndim != 2 or W2.ndim != 2:
        raise ValueError(f"Expected 2D matrices, got {tuple(W1.shape)} and {tuple(W2.shape)}")
    if n_haar_draws < 2:
        raise ValueError(f"n_haar_draws must be >= 2, got {n_haar_draws}")

    if W1.shape[0] == W2.shape[0] and W1.shape[0] >= max(W1.shape[1], W2.shape[1]):
        A, B = W1, W2
    elif W1.shape[1] == W2.shape[1] and W1.shape[1] >= max(W1.shape[0], W2.shape[0]):
        A, B = W1.T, W2.T
    else:
        raise ValueError(
            f"Incompatible shapes for shared ambient dimension H: W1={tuple(W1.shape)}, W2={tuple(W2.shape)}"
        )

    H = int(A.shape[0])
    U1 = _orthonormal_basis_fp64(A, "W1")
    U2 = _orthonormal_basis_fp64(B, "W2")
    r1 = int(U1.shape[1])
    r2 = int(U2.shape[1])

    M = U1.T @ U2  # [r1, r2]
    cos_vals = torch.linalg.svdvals(M).clamp(0.0, 1.0)
    cos_theta_1 = float(cos_vals[0].item())
    frob_sq = float((M * M).sum().item())
    mean_cos2 = float(frob_sq / min(r1, r2))
    expected = float(r1 * r2) / float(H)
    enrichment = frob_sq / expected

    # By orthogonal invariance, fix U1 = [I_{r1}; 0] and draw Q ~ Haar(V_{r2}(R^H)) via thin QR.
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    null_vals: list[Tensor] = []
    chunk = 64
    remaining = int(n_haar_draws)
    while remaining > 0:
        cur = min(chunk, remaining)
        G = torch.randn((cur, H, r2), generator=gen, dtype=torch.float64)
        Q, _ = torch.linalg.qr(G, mode="reduced")  # [cur, H, r2]
        frob_null = (Q[:, :r1, :] ** 2).sum(dim=(1, 2))  # [cur]
        null_vals.append(frob_null / expected)
        remaining -= cur

    null_E = torch.cat(null_vals, dim=0)
    null_mean = float(null_E.mean().item())
    null_std = float(null_E.std(correction=1).item())
    if null_std > 1e-15:
        z_score = float((enrichment - null_mean) / null_std)
    elif abs(enrichment - null_mean) <= 1e-12:
        z_score = 0.0
    else:
        z_score = float("inf") if enrichment > null_mean else float("-inf")
    p_value = float(((null_E >= enrichment - 1e-12).sum().item() + 1) / (n_haar_draws + 1))

    return {
        "ambient_dim": H,
        "rank_1": r1,
        "rank_2": r2,
        "cos_theta_1": cos_theta_1,
        "mean_cos2": mean_cos2,
        "frob_sq": frob_sq,
        "expected_haar_frob_sq": expected,
        "enrichment_ratio": float(enrichment),
        "null_enrichment_mean": null_mean,
        "null_enrichment_std": null_std,
        "z_score": z_score,
        "p_value": p_value,
    }


def compute_effective_rank(Z: Tensor) -> dict[str, float | int]:
    """Compute effective rank metrics in fp64 on column-centered ``Z`` (``[n, H]``).

    Returns ``roy_vetterli_erank``, ``var_entropy_rank``, ``participation_ratio``,
    ``ambient_dim``, and ``compression_ratio = roy_vetterli_erank / H``.
    """
    if Z.ndim != 2:
        raise ValueError(f"Expected 2D matrix [n, H], got {tuple(Z.shape)}")
    n, H = int(Z.shape[0]), int(Z.shape[1])
    if n < 2 or H < 1:
        raise ValueError(f"Expected n >= 2 and H >= 1, got ({n}, {H})")

    Zd = Z.detach().to(dtype=torch.float64)
    _check_finite(Zd, "Z")
    Zc = Zd - Zd.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(Zc)
    if s.numel() == 0 or float(s[0].item()) <= 0.0:
        raise ValueError("Degenerate zero-variance matrix in compute_effective_rank")

    tol = float(max(n, H)) * torch.finfo(torch.float64).eps * float(s[0].item())
    s_pos = s[s > tol]
    if s_pos.numel() == 0:
        raise ValueError("Matrix has zero numerical rank in compute_effective_rank")

    # 1. Roy-Vetterli effective rank (entropy of normalized singular values)
    p = s_pos / s_pos.sum()
    h_sv = float(-(p * torch.log(p)).sum().item())
    roy_vetterli_erank = math.exp(h_sv)

    # 2. Variance-entropy rank (entropy of normalized eigenvalues / squared singular values)
    ev = s_pos * s_pos
    q = ev / ev.sum()
    h_var = float(-(q * torch.log(q)).sum().item())
    var_entropy_rank = math.exp(h_var)

    # 3. Participation ratio (inverse Simpson index of eigenvalues)
    participation_ratio = float(1.0 / (q * q).sum().item())

    return {
        "roy_vetterli_erank": float(roy_vetterli_erank),
        "var_entropy_rank": float(var_entropy_rank),
        "participation_ratio": float(participation_ratio),
        "ambient_dim": H,
        "compression_ratio": float(roy_vetterli_erank / float(H)),
    }


def _chi2_sf(x: float, df: int) -> float:
    """Exact pure-math chi-square survival function Q(df/2, x/2) (zero scipy dependency)."""
    if df < 1:
        raise ValueError(f"df must be >= 1, got {df}")
    if x <= 0.0:
        return 1.0
    if not math.isfinite(x):
        return 0.0

    a = 0.5 * float(df)
    z = 0.5 * float(x)
    log_pref = -z + a * math.log(z) - math.lgamma(a)

    if z < a + 1.0:
        # Series expansion for lower regularized incomplete gamma P(a, z)
        ap = a
        term = 1.0 / a
        total = term
        for _ in range(1000):
            ap += 1.0
            term *= z / ap
            total += term
            if abs(term) <= abs(total) * 1e-15:
                break
        p = total * math.exp(log_pref) if log_pref > -745.0 else 0.0
        return max(0.0, min(1.0, 1.0 - p))

    # Modified Lentz continued fraction for upper regularized incomplete gamma Q(a, z)
    fpmin = 1e-300
    b = z + 1.0 - a
    c = 1.0 / fpmin
    d = 1.0 / b if abs(b) >= fpmin else 1.0 / fpmin
    h = d
    for i in range(1, 1000):
        an = -float(i) * (float(i) - a)
        b += 2.0
        d = an * d + b
        if abs(d) < fpmin:
            d = fpmin
        c = b + an / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) <= 1e-15:
            break
    if log_pref < -745.0:
        return 0.0
    return max(0.0, min(1.0, math.exp(log_pref) * h))


def _average_ranks_and_tie_sum(row: Tensor) -> tuple[Tensor, float]:
    """Compute 1-based midranks and tie-correction sum sum(t^3 - t) for a 1D fp64 vector."""
    n = int(row.numel())
    order = torch.argsort(row, stable=True)
    sorted_vals = row[order]

    ranks_sorted = torch.empty(n, dtype=torch.float64)
    tie_sum = 0.0
    i = 0
    while i < n:
        j = i + 1
        vi = float(sorted_vals[i].item())
        while j < n and float(sorted_vals[j].item()) == vi:
            j += 1
        t = j - i
        # Average of 1-based positions (i + 1) .. j
        avg_rank = 0.5 * float((i + 1) + j)
        ranks_sorted[i:j] = avg_rank
        if t > 1:
            tie_sum += float(t * t * t - t)
        i = j

    ranks = torch.empty(n, dtype=torch.float64)
    ranks[order] = ranks_sorted
    return ranks, tie_sum


def compute_kendall_w(
    score_matrix: Tensor,
    n_perm: int = 1000,
    seed: int = 42,
) -> dict[str, float | int]:
    """Tie-corrected Kendall's W concordance across ``m`` tasks x ``n`` heads in fp64.

    Returns ``W`` in ``[0, 1]``, Friedman ``chi2_stat``, ``chi2_df``, exact
    ``chi2_p_value``, and Monte Carlo permutation ``perm_p_value`` (when ``n_perm > 0``).
    """
    if score_matrix.ndim != 2:
        raise ValueError(f"Expected 2D score_matrix [m, n], got {tuple(score_matrix.shape)}")
    m, n = int(score_matrix.shape[0]), int(score_matrix.shape[1])
    if m < 2 or n < 2:
        raise ValueError(f"Kendall's W requires m >= 2 tasks and n >= 2 heads, got ({m}, {n})")
    if n_perm < 0:
        raise ValueError(f"n_perm must be >= 0, got {n_perm}")

    M = score_matrix.detach().to(dtype=torch.float64)
    _check_finite(M, "score_matrix")

    rank_rows: list[Tensor] = []
    total_tie_sum = 0.0
    for i in range(m):
        r_i, t_i = _average_ranks_and_tie_sum(M[i])
        rank_rows.append(r_i)
        total_tie_sum += t_i
    R = torch.stack(rank_rows, dim=0)  # [m, n]

    col_sums = R.sum(dim=0)            # [n]
    mean_sum = 0.5 * float(m * (n + 1))
    S_obs = float(((col_sums - mean_sum) ** 2).sum().item())

    denom = float(m * m) * float(n * n * n - n) - float(m) * total_tie_sum
    if denom <= 0.0:
        raise ValueError("Degenerate score_matrix: all tasks assign constant identical scores across heads")

    W_raw = 12.0 * S_obs / denom
    if W_raw < -1e-12 or W_raw > 1.0 + 1e-12:
        raise RuntimeError(f"Kendall's W out of [0, 1] bounds: {W_raw}")
    W = max(0.0, min(1.0, W_raw))

    chi2_stat = float(m * (n - 1)) * W
    chi2_df = n - 1
    chi2_p = _chi2_sf(chi2_stat, chi2_df)

    perm_p: float | None = None
    if n_perm > 0:
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        exceed = 0
        # Under row-wise permutation null, denom is invariant, so W_perm >= W_obs <=> S_perm >= S_obs.
        for _ in range(n_perm):
            perm_idx = torch.rand((m, n), generator=gen).argsort(dim=1)
            R_perm = torch.gather(R, 1, perm_idx)
            s_perm = float(((R_perm.sum(dim=0) - mean_sum) ** 2).sum().item())
            if s_perm >= S_obs - 1e-12:
                exceed += 1
        perm_p = float((exceed + 1) / (n_perm + 1))

    res: dict[str, float | int] = {
        "W": float(W),
        "m_tasks": m,
        "n_heads": n,
        "chi2_stat": float(chi2_stat),
        "chi2_df": chi2_df,
        "chi2_p_value": float(chi2_p),
    }
    if perm_p is not None:
        res["perm_p_value"] = perm_p
    return res
