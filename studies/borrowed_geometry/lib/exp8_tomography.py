"""Cross-World SVD Tomography & Bayesian/Kalman Sufficient-Statistics Library (Experiment 8).

All linear algebra, SVD truncations, Roy-Vetterli effective ranks, Bayesian/Kalman
sufficient statistics, and episode-disjoint Ridge tomography probes run strictly in
``fp64`` and fail loudly on degenerate or non-finite inputs.

Components:
  1. ``truncated_svd_map``: Exact fp64 rank-r truncation of a linear stitch map
     ``S [H_dst, H_src]`` with exact mean preservation ``b_r = mu_dst - S_r @ mu_src``.
  2. ``compute_roy_vetterli_erank``: Exact Roy-Vetterli effective rank
     ``exp(-sum p_i log p_i)`` of singular values.
  3. ``evaluate_truncated_svd_stitch_curve``: Evaluates full-rank and rank-r truncated
     linear stitches ``A_first_half -> (S_r, b_r) -> B_second_half`` on identical
     disjoint test episodes, returning MSE, normalized skill, skill ratio, erank,
     top-32 singular values, and exact / log-interpolated ``r_95``.
  4. ``compute_sufficient_statistics_targets``: Strictly causal second-half sufficient
     statistics for ``c1a`` (in-context linear regression), ``c2`` (Haar LDS), and
     ``p2`` (Haar Lorenz-63).
  5. ``run_sufficient_stats_tomography``: Episode-disjoint 75/25 5-fold CV fp64 SVD
     Ridge tomography probing all sufficient statistics across 4 subspaces:
     ``top_r_stitched``, ``orth_complement``, ``random_haar_r``, and ``top_r_pca``.
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .geometry import (
    _batch_task_error,
    _check_finite,
    _compute_stitch_summary_metrics,
    _decode_from_backbone_exit,
    _is_deep_soft_reg,
    _model_readout_from_captured,
    _run_model_capture_layer_steps,
    _run_second_half_and_readout,
    _split_backbone_halves,
)
from .tasks import TaskBatch, derive_seed
from .whitebox import _build_orthogonal_quadratic_features


# ---------------------------------------------------------------------------
# 1. Exact fp64 Truncated SVD Stitch Map & Roy-Vetterli Effective Rank
# ---------------------------------------------------------------------------

def truncated_svd_map(
    S: Tensor,
    mu_src: Tensor,
    mu_dst: Tensor,
    rank: int,
) -> tuple[Tensor, Tensor]:
    """Exact fp64 rank-``r`` SVD truncation of ``S`` with exact mean preservation.

    ``S`` has shape ``[H_dst, H_src]`` and is applied as ``F.linear(z_src, S, b) = z_src @ S.T + b``.
    Returns ``(S_r, b_r)`` in ``S.dtype`` on ``S.device`` where ``b_r = mu_dst - S_r @ mu_src``,
    guaranteeing ``S_r @ mu_src + b_r == mu_dst`` for every rank.
    """
    if S.ndim != 2:
        raise ValueError(f"Expected 2D matrix S [H_dst, H_src], got {tuple(S.shape)}")
    H_dst, H_src = int(S.shape[0]), int(S.shape[1])
    if mu_src.ndim != 1 or int(mu_src.shape[0]) != H_src:
        raise ValueError(f"Expected mu_src [{H_src}], got {tuple(mu_src.shape)}")
    if mu_dst.ndim != 1 or int(mu_dst.shape[0]) != H_dst:
        raise ValueError(f"Expected mu_dst [{H_dst}], got {tuple(mu_dst.shape)}")
    if int(rank) < 1:
        raise ValueError(f"rank must be >= 1, got {rank}")

    S_d = S.detach().to(dtype=torch.float64)
    mu_src_d = mu_src.detach().to(device=S.device, dtype=torch.float64)
    mu_dst_d = mu_dst.detach().to(device=S.device, dtype=torch.float64)
    _check_finite(S_d, "S")
    _check_finite(mu_src_d, "mu_src")
    _check_finite(mu_dst_d, "mu_dst")

    r = min(int(rank), min(H_dst, H_src))
    U, sigma, Vh = torch.linalg.svd(S_d, full_matrices=False)
    S_r_d = (U[:, :r] * sigma[:r].unsqueeze(0)) @ Vh[:r, :]
    b_r_d = mu_dst_d - S_r_d @ mu_src_d

    return (
        S_r_d.to(dtype=S.dtype, device=S.device).contiguous(),
        b_r_d.to(dtype=S.dtype, device=S.device).contiguous(),
    )


def compute_roy_vetterli_erank(sigma: Tensor) -> float:
    """Exact Roy-Vetterli effective rank ``exp(-sum p_i log p_i)`` in fp64.

    Where ``p_i = sigma_i / sum_j sigma_j`` over strictly positive singular values.
    """
    if sigma.ndim != 1 or sigma.numel() < 1:
        raise ValueError(f"Expected non-empty 1D singular value tensor, got {tuple(sigma.shape)}")
    s_d = sigma.detach().to(dtype=torch.float64)
    _check_finite(s_d, "sigma")

    s_max = float(s_d.max().item())
    if s_max <= 0.0:
        raise ValueError(f"Degenerate non-positive singular values: max={s_max}")
    s_min = float(s_d.min().item())
    if s_min < -1e-12 * s_max:
        raise ValueError(f"Negative singular value encountered: min={s_min}")

    tol = float(s_d.numel()) * torch.finfo(torch.float64).eps * s_max
    s_pos = s_d[s_d > tol]
    if s_pos.numel() == 0:
        raise ValueError("No singular values above numerical tolerance")

    p = s_pos / s_pos.sum()
    entropy = float(-(p * torch.log(p)).sum().item())
    return float(math.exp(entropy))


# ---------------------------------------------------------------------------
# 2. Truncated-SVD Stitch Rank Curve
# ---------------------------------------------------------------------------

def _compute_r95_metrics(
    ranks_sorted: list[int],
    skill_ratios: list[float],
    threshold: float = 0.95,
) -> tuple[int | None, float | None]:
    """Compute exact smallest rank reaching ``threshold`` and log-interpolated crossing."""
    r95: int | None = None
    r95_interp: float | None = None
    for idx, (r, ratio) in enumerate(zip(ranks_sorted, skill_ratios)):
        if ratio >= threshold:
            r95 = int(r)
            if idx == 0:
                r95_interp = float(r)
            else:
                r_prev = ranks_sorted[idx - 1]
                ratio_prev = skill_ratios[idx - 1]
                denom = ratio - ratio_prev
                if denom <= 1e-12:
                    r95_interp = float(r)
                else:
                    t = (threshold - ratio_prev) / denom
                    t = max(0.0, min(1.0, t))
                    log_r = math.log(float(r_prev)) + t * (math.log(float(r)) - math.log(float(r_prev)))
                    r95_interp = float(math.exp(log_r))
            break
    return r95, r95_interp


@torch.no_grad()
def evaluate_truncated_svd_stitch_curve(
    model_a: nn.Module,
    model_b: nn.Module,
    split_a: int,
    split_b: int,
    S: Tensor,
    b: Tensor,
    mu_src: Tensor,
    mu_dst: Tensor,
    task: Any,
    ranks: Sequence[int] = (4, 8, 16, 32, 64, 128, 256),
    test_length: int = 64,
    n_test: int = 256,
    batch_size: int = 32,
    device: torch.device | str | None = None,
    seed: int = 8801,
    trivial_metric: float = 1.0,
) -> dict[str, Any]:
    """Evaluate full-rank and rank-r truncated SVD stitches on identical disjoint test episodes.

    Measures ``A_first_half -> (S_r, b_r) -> B_second_half -> decoder_B`` across every
    ``r in ranks`` plus full-rank ``(S, b)``, computing ``stitched_mse(r)``,
    ``normalized_skill(r)``, ``skill_ratio(r) = skill(r) / skill(full)``,
    ``erank(S)``, top-32 singular values, ``r_95``, and log-interpolated ``r_95_interp``.
    """
    if n_test < 1 or batch_size < 1 or test_length < 1:
        raise ValueError(f"Invalid eval args: test_length={test_length}, n_test={n_test}, batch_size={batch_size}")
    ranks_sorted = sorted({int(r) for r in ranks})
    if not ranks_sorted or ranks_sorted[0] < 1:
        raise ValueError(f"ranks must be non-empty positive integers, got {ranks}")

    if device is None:
        try:
            dev = next(model_a.parameters()).device
        except StopIteration:
            dev = torch.device("cpu")
    else:
        dev = torch.device(device)

    S_d = S.detach().to(dtype=torch.float64)
    b_d = b.detach().to(dtype=torch.float64)
    mu_src_d = mu_src.detach().to(dtype=torch.float64)
    mu_dst_d = mu_dst.detach().to(dtype=torch.float64)
    _check_finite(S_d, "S")
    _check_finite(b_d, "b")
    _check_finite(mu_src_d, "mu_src")
    _check_finite(mu_dst_d, "mu_dst")

    if S_d.ndim != 2:
        raise ValueError(f"Expected 2D S [H_dst, H_src], got {tuple(S_d.shape)}")
    H_dst, H_src = int(S_d.shape[0]), int(S_d.shape[1])
    if b_d.ndim != 1 or int(b_d.shape[0]) != H_dst:
        raise ValueError(f"Expected b [{H_dst}], got {tuple(b_d.shape)}")
    if mu_src_d.ndim != 1 or int(mu_src_d.shape[0]) != H_src:
        raise ValueError(f"Expected mu_src [{H_src}], got {tuple(mu_src_d.shape)}")
    if mu_dst_d.ndim != 1 or int(mu_dst_d.shape[0]) != H_dst:
        raise ValueError(f"Expected mu_dst [{H_dst}], got {tuple(mu_dst_d.shape)}")

    # Compute exact fp64 SVD of S once for spectrum + all rank-r truncations.
    U_s, sigma_s, Vh_s = torch.linalg.svd(S_d, full_matrices=False)
    erank = compute_roy_vetterli_erank(sigma_s)
    top_32_sv = [float(v) for v in sigma_s[:32].cpu().tolist()]
    max_rank = int(sigma_s.numel())

    S_full_dev = S_d.to(device=dev, dtype=torch.float32).contiguous()
    b_full_dev = b_d.to(device=dev, dtype=torch.float32).contiguous()

    trunc_maps: dict[int, tuple[Tensor, Tensor]] = {}
    for r in ranks_sorted:
        r_eff = min(r, max_rank)
        S_r_d = (U_s[:, :r_eff] * sigma_s[:r_eff].unsqueeze(0)) @ Vh_s[:r_eff, :]
        b_r_d = mu_dst_d - S_r_d @ mu_src_d
        trunc_maps[r] = (
            S_r_d.to(device=dev, dtype=torch.float32).contiguous(),
            b_r_d.to(device=dev, dtype=torch.float32).contiguous(),
        )

    loss_kind = str(getattr(task, "loss_kind", getattr(model_a, "loss_kind", "mse")))
    task_id = task.name if hasattr(task, "name") else type(task).__name__

    _, second_b = _split_backbone_halves(model_b.backbone, split_b)
    n_layers_a = len(model_a.backbone.layers)
    n_layers_b = len(model_b.backbone.layers)

    steps_a = {split_a, n_layers_a}
    if _is_deep_soft_reg(model_a):
        steps_a |= {int(i) + 1 for i in model_a.tap_local_indices}
    steps_b = {split_b, n_layers_b}
    if _is_deep_soft_reg(model_b):
        steps_b |= {int(i) + 1 for i in model_b.tap_local_indices}

    was_train_a = model_a.training
    was_train_b = model_b.training
    model_a.eval()
    model_b.eval()

    sum_intact_a = 0.0
    sum_intact_b = 0.0
    sum_full = 0.0
    sum_by_rank: dict[int, float] = {r: 0.0 for r in ranks_sorted}
    total_test = 0

    try:
        n_test_batches = max(1, math.ceil(n_test / batch_size))
        for bi in range(n_test_batches):
            cur_bs = min(batch_size, n_test - bi * batch_size)
            if cur_bs <= 0:
                break
            b_seed = derive_seed(f"exp8_svd_stitch::{seed}::{task_id}::test::{test_length}::{bi}")
            batch = task.sample(batch_size=cur_bs, length=test_length, seed=b_seed)
            T_te = int(batch.inputs.shape[1])
            batch_dev = TaskBatch(
                inputs=batch.inputs.to(dev),
                targets=batch.targets.to(dev),
                mask=batch.mask.to(dev),
                length=batch.length,
            )

            cap_a = _run_model_capture_layer_steps(model_a, batch_dev, steps_a)
            cap_b = _run_model_capture_layer_steps(model_b, batch_dev, steps_b)

            # Intact references on identical test episodes
            preds_a = _decode_from_backbone_exit(
                model_a, _model_readout_from_captured(model_a, cap_a, n_layers_a, T_te)
            )
            preds_b = _decode_from_backbone_exit(
                model_b, _model_readout_from_captured(model_b, cap_b, n_layers_b, T_te)
            )
            sum_intact_a += _batch_task_error(preds_a, batch, loss_kind, task)[0]
            sum_intact_b += _batch_task_error(preds_b, batch, loss_kind, task)[0]

            h_src_mid = cap_a[split_a]
            h_dst_mid = cap_b[split_b]
            P_a = int(h_src_mid.shape[1]) - T_te
            P_b = int(h_dst_mid.shape[1]) - T_te
            if P_a < 0 or P_b < 0:
                raise RuntimeError(f"Negative prefix length inferred: P_a={P_a}, P_b={P_b}")
            same_prefix = (P_a == 0 and P_b == 0)
            prefix_b_mid = h_dst_mid[:1, :P_b, :] if P_b > 0 else None

            def _eval_map(S_m: Tensor, b_m: Tensor) -> float:
                if same_prefix:
                    h_mapped = F.linear(h_src_mid.float(), S_m, b_m)
                else:
                    h_data = F.linear(h_src_mid[:, -T_te:, :].float(), S_m, b_m)
                    if prefix_b_mid is not None:
                        pfx = prefix_b_mid.expand(h_data.shape[0], -1, -1)
                        h_mapped = torch.cat([pfx, h_data], dim=1)
                    else:
                        h_mapped = h_data
                h_readout = _run_second_half_and_readout(second_b, model_b, split_b, h_mapped, T_te)
                preds = _decode_from_backbone_exit(model_b, h_readout)
                return _batch_task_error(preds, batch, loss_kind, task)[0]

            sum_full += _eval_map(S_full_dev, b_full_dev)
            for r in ranks_sorted:
                S_r_dev, b_r_dev = trunc_maps[r]
                sum_by_rank[r] += _eval_map(S_r_dev, b_r_dev)

            total_test += cur_bs
    finally:
        if was_train_a:
            model_a.train()
        if was_train_b:
            model_b.train()

    denom = float(max(total_test, 1))
    intact_a = sum_intact_a / denom
    intact_b = sum_intact_b / denom
    full_mse = sum_full / denom
    full_summary = _compute_stitch_summary_metrics(
        full_mse, intact_b, intact_a, intact_b, trivial_metric
    )
    full_skill = float(full_summary["normalized_skill"])

    stitched_mse_list: list[float] = []
    norm_skill_list: list[float] = []
    skill_ratio_list: list[float] = []
    by_rank: dict[str, dict[str, float | int]] = {}

    for r in ranks_sorted:
        mse_r = sum_by_rank[r] / denom
        summ_r = _compute_stitch_summary_metrics(
            mse_r, intact_b, intact_a, intact_b, trivial_metric
        )
        skill_r = float(summ_r["normalized_skill"])
        ratio_r = float(skill_r / full_skill) if abs(full_skill) > 1e-12 else 0.0
        stitched_mse_list.append(float(mse_r))
        norm_skill_list.append(skill_r)
        skill_ratio_list.append(ratio_r)
        by_rank[str(r)] = {
            "rank": int(r),
            "effective_rank_cap": int(min(r, max_rank)),
            "stitched_mse": float(mse_r),
            "fidelity_ratio": float(summ_r["fidelity_ratio"]),
            "normalized_skill": skill_r,
            "skill_ratio": ratio_r,
        }

    r_95, r_95_interp = _compute_r95_metrics(ranks_sorted, skill_ratio_list, threshold=0.95)

    return {
        "loss_kind": loss_kind,
        "test_length": int(test_length),
        "n_test": int(total_test),
        "seed": int(seed),
        "split_a": int(split_a),
        "split_b": int(split_b),
        "trivial_metric": float(trivial_metric),
        "intact_a": float(intact_a),
        "intact_b": float(intact_b),
        "full_rank": int(max_rank),
        "full_stitched_mse": float(full_mse),
        "full_normalized_skill": full_skill,
        "erank": float(erank),
        "top_32_singular_values": top_32_sv,
        "ranks": ranks_sorted,
        "stitched_mse": stitched_mse_list,
        "normalized_skill": norm_skill_list,
        "skill_ratio": skill_ratio_list,
        "by_rank": by_rank,
        "r_95": r_95,
        "r_95_interp": r_95_interp,
    }


# ---------------------------------------------------------------------------
# 3. Strictly Causal Sufficient-Statistics Targets
# ---------------------------------------------------------------------------

def _vech_symmetric_iso(M: Tensor) -> Tensor:
    """Isometric half-vectorization of symmetric ``[..., d, d]`` -> ``[..., d*(d+1)//2]``.

    Diagonal entries ``M[..., i, i]`` are unscaled and upper off-diagonals ``M[..., i, j]``
    (``i < j``) are scaled by ``sqrt(2)`` so ``||vech(M)||_2 == ||M||_F``.
    """
    d = int(M.shape[-1])
    sqrt2 = math.sqrt(2.0)
    cols: list[Tensor] = []
    for i in range(d):
        cols.append(M[..., i, i])
        for j in range(i + 1, d):
            cols.append(sqrt2 * M[..., i, j])
    return torch.stack(cols, dim=-1).contiguous()


def compute_sufficient_statistics_targets(
    task_key: str,
    batch: TaskBatch,
    latents: dict[str, Tensor] | None,
    length: int,
) -> dict[str, Tensor]:
    """Compute strictly causal second-half sufficient statistics (``t in [L//2, L-1]``) in fp64.

    All running statistics at query step ``t`` use ONLY strictly prior indices ``tau < t``:

      - ``"c1a"`` (``d=8, d_y=1``):
        ``query_x`` ``[B, T_sel, d]``,
        ``lag1_pair`` ``[B, T_sel, d+1]``,
        ``hebbian`` ``[B, T_sel, d]``,
        ``gram_vech`` ``[B, T_sel, d*(d+1)//2]``,
        ``bayes_w`` ``[B, T_sel, d]``,
        ``bayes_pred`` ``[B, T_sel, 1]``.
      - ``"c2"`` (``d=6``):
        ``query_x`` ``[B, T_sel, d]``,
        ``lag1_x`` ``[B, T_sel, d]``,
        ``hebbian`` ``[B, T_sel, d*d]``,
        ``gram_vech`` ``[B, T_sel, d*(d+1)//2]``.
      - ``"p2"`` (``d=3, d_y=3``):
        ``query_x`` ``[B, T_sel, d]``,
        ``query_quad`` ``[B, T_sel, d*(d+1)//2]``,
        ``lag1_pair`` ``[B, T_sel, d+d_y]``,
        ``hebbian`` ``[B, T_sel, d_y*d]``,
        ``gram_vech`` ``[B, T_sel, d*(d+1)//2]``.
    """
    key = str(task_key).lower().strip()
    L = int(length)
    if L < 2:
        raise ValueError(f"compute_sufficient_statistics_targets requires length >= 2, got {L}")
    q_start = L // 2
    if q_start < 1:
        raise ValueError(f"Second half must start at t >= 1, got q_start={q_start}")

    B = int(batch.inputs.shape[0])
    inp = batch.inputs.detach().to(dtype=torch.float64)
    _check_finite(inp, "batch.inputs")

    if key == "c1a":
        expected_T = 2 * L + 1
        if int(inp.shape[1]) != expected_T:
            raise ValueError(f"c1a expects T = 2*L + 1 = {expected_T}, got {int(inp.shape[1])}")
        d = int(inp.shape[2]) - 4
        if d < 1:
            raise ValueError(f"Invalid c1a input_dim={int(inp.shape[2])}")

        # Strictly read causal inputs: x_tau at 2*tau + 1, y_tau at 2*tau + 2
        xs = inp[:, 1 : 2 * L + 1 : 2, :d]  # [B, L, d]
        ys = inp[:, 2 : 2 * L + 2 : 2, d]   # [B, L]

        noise_std = 0.1
        if latents is not None and "noise_std" in latents:
            ns = latents["noise_std"]
            noise_std = float(ns.item()) if isinstance(ns, Tensor) else float(ns)
        ridge_diag = (noise_std ** 2) * float(d)

        # Prefix sums over tau = 0..L-1; for step t, strictly causal sum over tau < t is prefix[t - 1]
        yx = ys.unsqueeze(-1) * xs                          # [B, L, d]
        xx = xs.unsqueeze(-1) * xs.unsqueeze(-2)            # [B, L, d, d]
        cum_yx = torch.cumsum(yx, dim=1)                    # [B, L, d]
        cum_xx = torch.cumsum(xx, dim=1)                    # [B, L, d, d]

        t_idx = torch.arange(q_start, L, device=inp.device, dtype=torch.long)
        prev_idx = t_idx - 1                                # [T_sel], all >= 0
        t_counts = t_idx.to(dtype=torch.float64).view(1, -1, 1)  # [1, T_sel, 1]

        query_x = xs[:, t_idx, :].contiguous()              # [B, T_sel, d]
        lag1_pair = torch.cat(
            [xs[:, prev_idx, :], ys[:, prev_idx].unsqueeze(-1)], dim=-1
        ).contiguous()                                      # [B, T_sel, d+1]

        sum_yx_causal = cum_yx[:, prev_idx, :]              # [B, T_sel, d]
        sum_xx_causal = cum_xx[:, prev_idx, :, :]           # [B, T_sel, d, d]

        hebbian = (sum_yx_causal / t_counts).contiguous()   # [B, T_sel, d]
        gram_mean = sum_xx_causal / t_counts.unsqueeze(-1)  # [B, T_sel, d, d]
        gram_vech = _vech_symmetric_iso(gram_mean)          # [B, T_sel, d*(d+1)//2]

        eye_d = torch.eye(d, device=inp.device, dtype=torch.float64).view(1, 1, d, d)
        A_sys = sum_xx_causal + ridge_diag * eye_d          # [B, T_sel, d, d]
        bayes_w = torch.linalg.solve(A_sys, sum_yx_causal.unsqueeze(-1)).squeeze(-1).contiguous()
        bayes_pred = (query_x * bayes_w).sum(dim=-1, keepdim=True).contiguous()

        return {
            "query_x": query_x,
            "lag1_pair": lag1_pair,
            "hebbian": hebbian,
            "gram_vech": gram_vech,
            "bayes_w": bayes_w,
            "bayes_pred": bayes_pred,
        }

    if key == "c2":
        expected_T = L + 1
        if int(inp.shape[1]) != expected_T:
            raise ValueError(f"c2 expects T = L + 1 = {expected_T}, got {int(inp.shape[1])}")
        d = int(inp.shape[2]) - 1
        if d < 1:
            raise ValueError(f"Invalid c2 input_dim={int(inp.shape[2])}")

        xs = inp[:, 1 : L + 1, :d]  # [B, L, d], xs[:, s] = x_s

        # Transitions (x_tau -> x_{tau+1}) for tau = 0..L-2: outer product x_{tau+1} x_tau^T
        x_next_outer = xs[:, 1:, :].unsqueeze(-1) * xs[:, :-1, :].unsqueeze(-2)  # [B, L-1, d, d]
        cum_hebb = torch.cumsum(x_next_outer, dim=1)                             # [B, L-1, d, d]
        xx = xs.unsqueeze(-1) * xs.unsqueeze(-2)                                 # [B, L, d, d]
        cum_xx = torch.cumsum(xx, dim=1)                                         # [B, L, d, d]

        t_idx = torch.arange(q_start, L, device=inp.device, dtype=torch.long)
        prev_idx = t_idx - 1  # [T_sel], indices in 0..L-2
        t_counts = t_idx.to(dtype=torch.float64).view(1, -1, 1, 1)

        query_x = xs[:, t_idx, :].contiguous()                                   # [B, T_sel, d]
        lag1_x = xs[:, prev_idx, :].contiguous()                                 # [B, T_sel, d]
        hebb_mean = cum_hebb[:, prev_idx, :, :] / t_counts                       # [B, T_sel, d, d]
        hebbian = hebb_mean.reshape(B, -1, d * d).contiguous()                   # [B, T_sel, d^2]
        gram_mean = cum_xx[:, prev_idx, :, :] / t_counts                         # [B, T_sel, d, d]
        gram_vech = _vech_symmetric_iso(gram_mean)                               # [B, T_sel, d*(d+1)//2]

        return {
            "query_x": query_x,
            "lag1_x": lag1_x,
            "hebbian": hebbian,
            "gram_vech": gram_vech,
        }

    if key == "p2":
        expected_T = 2 * L + 1
        if int(inp.shape[1]) != expected_T:
            raise ValueError(f"p2 expects T = 2*L + 1 = {expected_T}, got {int(inp.shape[1])}")
        d_y = int(batch.targets.shape[-1])
        d = int(inp.shape[2]) - d_y - 3
        if d < 1 or d_y < 1:
            raise ValueError(f"Invalid p2 dimensions: input_dim={int(inp.shape[2])}, output_dim={d_y}")

        # Strictly read causal inputs: x_tau at 2*tau + 1, y_tau at 2*tau + 2
        xs = inp[:, 1 : 2 * L + 1 : 2, :d]                # [B, L, d]
        ys = inp[:, 2 : 2 * L + 2 : 2, d : d + d_y]       # [B, L, d_y]

        yx_outer = ys.unsqueeze(-1) * xs.unsqueeze(-2)    # [B, L, d_y, d]
        xx = xs.unsqueeze(-1) * xs.unsqueeze(-2)          # [B, L, d, d]
        cum_yx = torch.cumsum(yx_outer, dim=1)            # [B, L, d_y, d]
        cum_xx = torch.cumsum(xx, dim=1)                  # [B, L, d, d]

        t_idx = torch.arange(q_start, L, device=inp.device, dtype=torch.long)
        prev_idx = t_idx - 1
        t_counts = t_idx.to(dtype=torch.float64).view(1, -1, 1, 1)

        query_x = xs[:, t_idx, :].contiguous()                                   # [B, T_sel, d]
        query_quad = _build_orthogonal_quadratic_features(query_x)               # [B, T_sel, d*(d+1)//2]
        lag1_pair = torch.cat([xs[:, prev_idx, :], ys[:, prev_idx, :]], dim=-1).contiguous()
        hebb_mean = cum_yx[:, prev_idx, :, :] / t_counts                         # [B, T_sel, d_y, d]
        hebbian = hebb_mean.reshape(B, -1, d_y * d).contiguous()                 # [B, T_sel, d_y*d]
        gram_mean = cum_xx[:, prev_idx, :, :] / t_counts                         # [B, T_sel, d, d]
        gram_vech = _vech_symmetric_iso(gram_mean)                               # [B, T_sel, d*(d+1)//2]

        return {
            "query_x": query_x,
            "query_quad": query_quad,
            "lag1_pair": lag1_pair,
            "hebbian": hebbian,
            "gram_vech": gram_vech,
        }

    raise ValueError(f"Unsupported task_key={task_key!r}; expected one of 'c1a', 'c2', 'p2'")


# ---------------------------------------------------------------------------
# 4. Sufficient-Statistics Subspace Tomography
# ---------------------------------------------------------------------------

def _cv_svd_ridge_flat_multi_targets(
    X_tr: Tensor,
    X_te: Tensor,
    tr_fold_ids: Tensor,
    n_folds: int,
    Y_tr_dict: dict[str, Tensor],
    Y_te_dict: dict[str, Tensor],
    alphas: tuple[float, ...],
) -> dict[str, dict[str, float]]:
    """Fast GPU/CPU fp64 5-fold episode-grouped CV SVD Ridge sharing one SVD across targets."""
    target_names = list(Y_tr_dict.keys())
    cv_sse: dict[str, dict[float, float]] = {name: {a: 0.0 for a in alphas} for name in target_names}

    # Precompute full-train mean/SVD check first for zero-variance degenerate subspace
    mx_full = X_tr.mean(dim=0)
    Xc_full = X_tr - mx_full
    if float((Xc_full * Xc_full).sum().item()) <= 1e-30:
        out_zero: dict[str, dict[str, float]] = {}
        for name in target_names:
            Y_te = Y_te_dict[name]
            Y_tr = Y_tr_dict[name]
            Y_hat = Y_tr.mean(dim=0, keepdim=True).expand_as(Y_te)
            sse = float(((Y_te - Y_hat) ** 2).sum().item())
            sst = float(((Y_te - Y_te.mean(dim=0, keepdim=True)) ** 2).sum().item())
            if sst <= 0.0 or not math.isfinite(sst):
                raise ValueError(f"Degenerate zero-variance test target {name!r}")
            out_zero[name] = {"r2": float(1.0 - sse / sst), "best_alpha": float(alphas[0])}
        return out_zero

    for f in range(n_folds):
        va_mask = tr_fold_ids == f
        tr_mask = ~va_mask
        Xf = X_tr[tr_mask]
        Xv = X_tr[va_mask]
        mx = Xf.mean(dim=0)
        U, S, Vh = torch.linalg.svd(Xf - mx, full_matrices=False)
        eig_scale = float((S * S).mean().item())
        if not math.isfinite(eig_scale):
            raise ValueError("Non-finite singular values in SVD Ridge CV fold")
        XvV = (Xv - mx) @ Vh.T  # [n_val, r]

        for name in target_names:
            Yf = Y_tr_dict[name][tr_mask]
            Yv = Y_tr_dict[name][va_mask]
            my = Yf.mean(dim=0)
            Yv_c = Yv - my
            if eig_scale <= 1e-30:
                sse0 = float((Yv_c ** 2).sum().item())
                for a in alphas:
                    cv_sse[name][a] += sse0
                continue
            UtY = U.T @ (Yf - my)
            for a in alphas:
                lam = a * eig_scale
                filt = S / (S * S + lam)
                pred_c = (XvV * filt.unsqueeze(0)) @ UtY
                cv_sse[name][a] += float(((Yv_c - pred_c) ** 2).sum().item())

    U_full, S_full, Vh_full = torch.linalg.svd(Xc_full, full_matrices=False)
    eig_full = float((S_full * S_full).mean().item())
    if not math.isfinite(eig_full) or eig_full <= 0.0:
        raise ValueError("Degenerate zero-variance hidden state train split in SVD Ridge")
    X_te_V = (X_te - mx_full) @ Vh_full.T

    results: dict[str, dict[str, float]] = {}
    for name in target_names:
        best_alpha = min(alphas, key=lambda a: cv_sse[name][a])
        Y_tr = Y_tr_dict[name]
        Y_te = Y_te_dict[name]
        my_full = Y_tr.mean(dim=0)
        lam = best_alpha * eig_full
        filt = S_full / (S_full * S_full + lam)
        UtY_full = U_full.T @ (Y_tr - my_full)
        Y_hat = my_full + (X_te_V * filt.unsqueeze(0)) @ UtY_full

        sse = float(((Y_te - Y_hat) ** 2).sum().item())
        sst = float(((Y_te - Y_te.mean(dim=0, keepdim=True)) ** 2).sum().item())
        if sst <= 0.0 or not math.isfinite(sst):
            raise ValueError(f"Degenerate zero-variance test target {name!r} in SVD Ridge")
        results[name] = {
            "r2": float(1.0 - sse / sst),
            "best_alpha": float(best_alpha),
        }

    return results


def _sample_haar_stiefel_fp64(
    ambient_dim: int,
    subspace_dim: int,
    gen: torch.Generator,
) -> Tensor:
    """Sample Mezzadri sign-corrected ``Q ~ Haar(V_{r}(R^H))`` on CPU in fp64."""
    G = torch.randn((ambient_dim, subspace_dim), generator=gen, dtype=torch.float64)
    Q, R = torch.linalg.qr(G, mode="reduced")
    diag = torch.diagonal(R, dim1=-2, dim2=-1)
    sign = torch.where(diag >= 0, torch.ones_like(diag), -torch.ones_like(diag))
    return (Q * sign.unsqueeze(0)).contiguous()


def run_sufficient_stats_tomography(
    S: Tensor,
    Z_dst_mid: Tensor,
    episode_ids: Tensor,
    targets: dict[str, Tensor],
    r_sub: int,
    n_rand_draws: int = 5,
    seed: int = 8802,
    device: torch.device | str | None = None,
    alphas: Sequence[float] = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 1e1, 1e2, 1e3),
) -> dict[str, Any]:
    """Probe sufficient statistics across 4 subspaces of ``Z_dst_mid`` in fp64.

    Uses ``Q_r = U[:, :r_sub]`` from exact fp64 SVD of ``S [H_dst, H_src]``,
    an episode-disjoint 75/25 train/test split on ``episode_ids``, strictly train-only
    target standardization, and 5-fold episode-grouped CV fp64 SVD Ridge across:
      1. ``top_r_stitched``: ``Z @ Q_r`` (``r_sub`` dims)
      2. ``orth_complement``: ``Z - (Z @ Q_r) @ Q_r.T`` (full ambient complement)
      3. ``random_haar_r``: ``n_rand_draws`` Haar-orthogonal rank-``r_sub`` subspaces
      4. ``top_r_pca``: train-only top-``r_sub`` PCA of ``Z_dst_mid``
    """
    if S.ndim != 2:
        raise ValueError(f"Expected 2D stitch matrix S [H_dst, H_src], got {tuple(S.shape)}")
    H_dst, H_src = int(S.shape[0]), int(S.shape[1])
    if int(r_sub) < 1 or int(r_sub) > min(H_dst, H_src):
        raise ValueError(f"r_sub must be in [1, {min(H_dst, H_src)}], got {r_sub}")
    if int(n_rand_draws) < 1:
        raise ValueError(f"n_rand_draws must be >= 1, got {n_rand_draws}")
    if not targets:
        raise ValueError("targets dict must be non-empty")

    alpha_tuple = tuple(float(a) for a in alphas)
    if not alpha_tuple or any(a < 0.0 or not math.isfinite(a) for a in alpha_tuple):
        raise ValueError(f"Invalid alphas: {alphas}")

    dev = torch.device(device) if device is not None else Z_dst_mid.device

    # Accept both 2D [N_samples, H_dst] and 3D [N_ep, T_sel, H_dst] inputs cleanly.
    if Z_dst_mid.ndim == 3:
        n_ep_in, t_sel_in, h_in = int(Z_dst_mid.shape[0]), int(Z_dst_mid.shape[1]), int(Z_dst_mid.shape[2])
        if h_in != H_dst:
            raise ValueError(f"Z_dst_mid last dim {h_in} != S.shape[0] ({H_dst})")
        Z_flat = Z_dst_mid.detach().reshape(-1, H_dst).to(device=dev, dtype=torch.float64)
        ep_t = episode_ids.detach().to(device=dev, dtype=torch.long)
        if ep_t.ndim == 1 and int(ep_t.shape[0]) == n_ep_in:
            ep_flat = ep_t.unsqueeze(1).expand(n_ep_in, t_sel_in).reshape(-1)
        elif ep_t.ndim == 1 and int(ep_t.shape[0]) == n_ep_in * t_sel_in:
            ep_flat = ep_t
        elif ep_t.ndim == 2 and tuple(ep_t.shape) == (n_ep_in, t_sel_in):
            ep_flat = ep_t.reshape(-1)
        else:
            raise ValueError(
                f"Incompatible episode_ids shape {tuple(ep_t.shape)} for 3D Z_dst_mid {tuple(Z_dst_mid.shape)}"
            )
    elif Z_dst_mid.ndim == 2:
        if int(Z_dst_mid.shape[1]) != H_dst:
            raise ValueError(f"Z_dst_mid last dim {int(Z_dst_mid.shape[1])} != S.shape[0] ({H_dst})")
        Z_flat = Z_dst_mid.detach().to(device=dev, dtype=torch.float64)
        ep_flat = episode_ids.detach().reshape(-1).to(device=dev, dtype=torch.long)
        if int(ep_flat.shape[0]) != int(Z_flat.shape[0]):
            raise ValueError(
                f"episode_ids length {int(ep_flat.shape[0])} != Z_dst_mid rows {int(Z_flat.shape[0])}"
            )
    else:
        raise ValueError(f"Expected 2D or 3D Z_dst_mid, got {tuple(Z_dst_mid.shape)}")

    N_samples = int(Z_flat.shape[0])
    _check_finite(Z_flat, "Z_dst_mid")

    # Strictly episode-disjoint 75/25 train/test split
    uniq_eps = torch.unique(ep_flat, sorted=True)
    n_eps = int(uniq_eps.numel())
    if n_eps < 4:
        raise ValueError(f"Requires >= 4 unique episodes for 75/25 episode-disjoint split, got {n_eps}")
    n_tr_ep = max(2, min(n_eps - 1, int(round(n_eps * 0.75))))
    train_eps = uniq_eps[:n_tr_ep]
    tr_mask = torch.isin(ep_flat, train_eps)
    te_mask = ~tr_mask

    # Map each training sample to its episode-grouped CV fold
    n_folds = min(5, n_tr_ep)
    ep_tr = ep_flat[tr_mask]
    # searchsorted on sorted train_eps gives exact index in 0..n_tr_ep-1
    ep_tr_idx = torch.searchsorted(train_eps, ep_tr)
    tr_fold_ids = ep_tr_idx % n_folds

    Z_tr = Z_flat[tr_mask]
    Z_te = Z_flat[te_mask]

    # Train-only standardization of every target (zero test leakage)
    Y_tr_dict: dict[str, Tensor] = {}
    Y_te_dict: dict[str, Tensor] = {}
    for name, Y in targets.items():
        if Y.ndim == 3:
            Y_flat = Y.detach().reshape(-1, int(Y.shape[-1])).to(device=dev, dtype=torch.float64)
        elif Y.ndim == 2:
            Y_flat = Y.detach().to(device=dev, dtype=torch.float64)
        elif Y.ndim == 1:
            Y_flat = Y.detach().unsqueeze(-1).to(device=dev, dtype=torch.float64)
        else:
            raise ValueError(f"Target {name!r} has unsupported ndim={Y.ndim}")
        if int(Y_flat.shape[0]) != N_samples:
            raise ValueError(f"Target {name!r} rows {int(Y_flat.shape[0])} != N_samples {N_samples}")
        _check_finite(Y_flat, f"targets[{name}]")

        y_tr = Y_flat[tr_mask]
        y_te = Y_flat[te_mask]
        y_mean = y_tr.mean(dim=0, keepdim=True)
        y_std = y_tr.std(dim=0, correction=0, keepdim=True).clamp_min(1e-8)
        Y_tr_dict[name] = (y_tr - y_mean) / y_std
        Y_te_dict[name] = (y_te - y_mean) / y_std

    # Exact fp64 SVD of S -> Q_r = U[:, :r_sub]
    S_d = S.detach().to(device=dev, dtype=torch.float64)
    _check_finite(S_d, "S")
    U_s, _, _ = torch.linalg.svd(S_d, full_matrices=False)
    r_int = int(r_sub)
    Q_r = U_s[:, :r_int].contiguous()  # [H_dst, r_sub]

    # 1. top_r_stitched: Z @ Q_r
    res_top_r = _cv_svd_ridge_flat_multi_targets(
        Z_tr @ Q_r, Z_te @ Q_r, tr_fold_ids, n_folds, Y_tr_dict, Y_te_dict, alpha_tuple
    )

    # 2. orth_complement: Z - (Z @ Q_r) @ Q_r.T
    Z_tr_orth = Z_tr - (Z_tr @ Q_r) @ Q_r.T
    Z_te_orth = Z_te - (Z_te @ Q_r) @ Q_r.T
    res_orth = _cv_svd_ridge_flat_multi_targets(
        Z_tr_orth, Z_te_orth, tr_fold_ids, n_folds, Y_tr_dict, Y_te_dict, alpha_tuple
    )

    # 3. random_haar_r: n_rand_draws Haar-orthogonal rank-r_sub subspaces
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    haar_draws_by_target: dict[str, list[float]] = {name: [] for name in targets}
    haar_alphas_by_target: dict[str, list[float]] = {name: [] for name in targets}
    for _ in range(int(n_rand_draws)):
        Q_rand = _sample_haar_stiefel_fp64(H_dst, r_int, gen).to(device=dev)
        res_draw = _cv_svd_ridge_flat_multi_targets(
            Z_tr @ Q_rand, Z_te @ Q_rand, tr_fold_ids, n_folds, Y_tr_dict, Y_te_dict, alpha_tuple
        )
        for name in targets:
            haar_draws_by_target[name].append(float(res_draw[name]["r2"]))
            haar_alphas_by_target[name].append(float(res_draw[name]["best_alpha"]))

    res_haar: dict[str, dict[str, Any]] = {}
    for name in targets:
        draws_t = torch.tensor(haar_draws_by_target[name], dtype=torch.float64)
        mean_v = float(draws_t.mean().item())
        std_v = float(draws_t.std(correction=1).item()) if draws_t.numel() > 1 else 0.0
        res_haar[name] = {
            "r2_mean": mean_v,
            "r2_std": std_v,
            "r2_draws": haar_draws_by_target[name],
            "best_alphas": haar_alphas_by_target[name],
        }

    # 4. top_r_pca: strictly train-only top-r_sub PCA of Z_dst_mid
    z_tr_mean = Z_tr.mean(dim=0, keepdim=True)
    _, _, Vh_pca = torch.linalg.svd(Z_tr - z_tr_mean, full_matrices=False)
    k_pca = min(r_int, int(Vh_pca.shape[0]))
    Q_pca = Vh_pca[:k_pca].T.contiguous()
    res_pca = _cv_svd_ridge_flat_multi_targets(
        (Z_tr - z_tr_mean) @ Q_pca,
        (Z_te - z_tr_mean) @ Q_pca,
        tr_fold_ids,
        n_folds,
        Y_tr_dict,
        Y_te_dict,
        alpha_tuple,
    )

    summary = {
        name: {
            "top_r_stitched": float(res_top_r[name]["r2"]),
            "orth_complement": float(res_orth[name]["r2"]),
            "random_haar_r_mean": float(res_haar[name]["r2_mean"]),
            "random_haar_r_std": float(res_haar[name]["r2_std"]),
            "top_r_pca": float(res_pca[name]["r2"]),
        }
        for name in targets
    }

    return {
        "r_sub": r_int,
        "ambient_dim": H_dst,
        "n_samples": N_samples,
        "n_train_samples": int(tr_mask.sum().item()),
        "n_test_samples": int(te_mask.sum().item()),
        "n_episodes": n_eps,
        "n_train_episodes": n_tr_ep,
        "n_test_episodes": n_eps - n_tr_ep,
        "n_rand_draws": int(n_rand_draws),
        "seed": int(seed),
        "target_names": list(targets.keys()),
        "subspaces": {
            "top_r_stitched": res_top_r,
            "orth_complement": res_orth,
            "random_haar_r": res_haar,
            "top_r_pca": res_pca,
        },
        "summary": summary,
    }
