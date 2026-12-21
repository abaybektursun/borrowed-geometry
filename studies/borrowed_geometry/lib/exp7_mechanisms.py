"""Experiment 7 Mechanisms: Universal Bus, Zero-Backprop Ridge, Physics Circuit Autopsy, & Mamba-Qwen Split Sweep.

Provides four modular, fp32/fp64-exact mechanistic & transfer primitives:
  1. ``CanonicalUniversalBusTask`` & ``pack_task_batch_to_bus``:
     Canonical ``d_bus = 20`` slot layout ``[x_slot (12), y_slot (4), is_x, is_y, is_anchor, is_query_delim]``
     supporting ``mode="joint"`` (equal 1/3 mix of 1A + C1a + L4-B) and ``mode="c1a_only"`` ablation,
     plus zero-leakage packing of arbitrary paired ``T = 2L + 1`` tasks into the bus.
  2. ``evaluate_zero_backprop_ridge``:
     Freezes a bus model (``W_in`` + ``FrozenHFSlice``), extracts pre-decoder features,
     fits ``(W_out, b_out)`` via GPU-accelerated fp64 SVD Ridge with strictly episode-disjoint
     5-fold CV over ``alphas``, and evaluates on disjoint test episodes (reporting
     ``mse_second_half``, ``t0_mse``, ``episode_shuffle_mse``, and ``best_alpha``).
  3. ``run_physics_circuit_autopsy``:
     Fixed-fraction English sufficiency, 1-pass gradient x mean-ablation head attribution
     at ``o_proj`` input + Spearman correlation with English induction + top-k English vs
     Physics-Attributed vs Non-Induction Physics sufficiency, pre/post-induction MLP
     ablation, and physics-native nonlinear monomial emergence probe.
  4. ``run_mamba_qwen_split_sweep``:
     Layer-by-layer debiased linear CKA between Falcon-Mamba layers and Qwen at ``qwen_split``,
     followed by bidirectional zero-shot stitching sweep across ``mamba_splits`` (+ ``s_cka*``)
     with all 3 mandatory controls (``byp1``, ``byp2``, ``ep_shuf``) and double-necessity cut selection.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Sequence

import torch
import torch.nn as nn
from torch import Tensor

from .backbones import FrozenHFSlice
from .geometry import (
    _average_ranks_and_tie_sum,
    _check_finite,
    _run_model_capture_layer_steps,
    _select_active_readout_positions,
    debiased_linear_cka,
    evaluate_zero_shot_stitch,
    prepare_readout_matrix,
)
from .mechanistic import _attn_head_spec
from .tasks import TaskBatch, _sample_unique_bit_vectors, derive_seed
from .whitebox import (
    _build_orthogonal_quadratic_features,
    _cv_svd_ridge_r2_multi_targets,
    _eval_cached_batches,
    _extract_pre_decoder_features,
    _get_post_attn_residual_hook_target,
    _sample_cache_batches,
    _sample_eval_batches,
    _select_top_english_circuit_heads,
    run_circuit_sufficiency_curve,
    run_sublayer_mlp_ablation,
)


# ---------------------------------------------------------------------------
# 1. Canonical Universal Bus Task (d_bus = 20) & Task-to-Bus Packing
# ---------------------------------------------------------------------------

BUS_X_DIM = 12
BUS_Y_DIM = 4
BUS_FLAG_DIM = 4  # [is_x, is_y, is_anchor, is_query_delim]
BUS_TOTAL_DIM = BUS_X_DIM + BUS_Y_DIM + BUS_FLAG_DIM  # 20

BUS_IDX_IS_X = 16
BUS_IDX_IS_Y = 17
BUS_IDX_IS_ANCHOR = 18
BUS_IDX_IS_QUERY_DELIM = 19


def pack_task_batch_to_bus(
    batch: TaskBatch,
    d_x: int,
    d_y: int,
    d_bus: int = BUS_TOTAL_DIM,
) -> TaskBatch:
    """Pack any paired ``T = 2L + 1`` task batch (``input_dim = d_x + d_y + 3``, ``output_dim = d_y``)
    into the canonical ``d_bus = 20`` bus layout:
      ``[x_slot (12), y_slot (4), is_x, is_y, is_anchor, is_query_delim=0]``.

    Strictly token-local copy with zero-padding in unused ``x`` and ``y`` slots (zero leakage).
    """
    dx = int(d_x)
    dy = int(d_y)
    dbus = int(d_bus)
    if dbus != BUS_TOTAL_DIM:
        raise ValueError(f"Expected d_bus={BUS_TOTAL_DIM}, got {dbus}")
    if not (1 <= dx <= BUS_X_DIM):
        raise ValueError(f"Expected 1 <= d_x <= {BUS_X_DIM}, got d_x={dx}")
    if not (1 <= dy <= BUS_Y_DIM):
        raise ValueError(f"Expected 1 <= d_y <= {BUS_Y_DIM}, got d_y={dy}")

    expected_in = dx + dy + 3
    if batch.inputs.ndim != 3 or int(batch.inputs.shape[-1]) != expected_in:
        raise ValueError(
            f"Expected batch.inputs [B, T, {expected_in}] for (d_x={dx}, d_y={dy}), "
            f"got {tuple(batch.inputs.shape)}"
        )
    if batch.targets.ndim != 3 or int(batch.targets.shape[-1]) != dy:
        raise ValueError(
            f"Expected batch.targets [B, T, {dy}] for d_y={dy}, got {tuple(batch.targets.shape)}"
        )

    B, T, _ = batch.inputs.shape
    bus_in = torch.zeros((B, T, dbus), dtype=batch.inputs.dtype, device=batch.inputs.device)
    bus_in[:, :, :dx] = batch.inputs[:, :, :dx]
    bus_in[:, :, BUS_X_DIM : BUS_X_DIM + dy] = batch.inputs[:, :, dx : dx + dy]
    bus_in[:, :, BUS_IDX_IS_X : BUS_IDX_IS_ANCHOR + 1] = batch.inputs[:, :, dx + dy : dx + dy + 3]
    # bus_in[:, :, BUS_IDX_IS_QUERY_DELIM] stays 0.0
    return TaskBatch(
        inputs=bus_in,
        targets=batch.targets,
        mask=batch.mask,
        length=batch.length,
    )


class CanonicalUniversalBusTask:
    """Canonical ``d_bus = 20`` multi-task training distribution for a Universal Frozen Bus.

    Slot layout (``input_dim = 20``, ``output_dim = 4``, ``loss_kind = "mse"``):
      - ``0..11``  : ``x_slot`` (12 dims; zero-padded beyond ``d_active``)
      - ``12..15`` : ``y_slot`` (4 dims)
      - ``16``     : ``is_x``
      - ``17``     : ``is_y``
      - ``18``     : ``is_anchor``
      - ``19``     : ``is_query_delim``

    Modes:
      - ``mode="joint"``: equal 1/3 mix per batch of ``1A`` (associative recall),
        ``C1a`` (multi-output in-context linear regression), and ``L4-B`` (multi-output
        pure 2nd-order quadratic/bilinear regression).
      - ``mode="c1a_only"``: ablation sampling only ``C1a``.
    """

    def __init__(
        self,
        mode: str = "joint",
        d_active_choices: Sequence[int] = (3, 4, 6, 8, 10, 12),
        noise_std: float = 0.1,
    ):
        if mode not in ("joint", "c1a_only"):
            raise ValueError(f"Unknown mode {mode!r}; expected 'joint' or 'c1a_only'")
        choices = tuple(int(c) for c in d_active_choices)
        if not choices or any(c < 2 or c > BUS_X_DIM for c in choices):
            raise ValueError(f"d_active_choices must be in [2, {BUS_X_DIM}], got {choices}")
        if noise_std < 0.0:
            raise ValueError(f"noise_std must be >= 0, got {noise_std}")

        self.mode = mode
        self.d_active_choices = choices
        self.noise_std = float(noise_std)
        self.input_dim = BUS_TOTAL_DIM
        self.output_dim = BUS_Y_DIM
        self.loss_kind = "mse"
        self.name = f"universal_bus_{mode}"

    def _sample_1a(self, batch_size: int, length: int, gen: torch.Generator) -> TaskBatch:
        if length < 2:
            raise ValueError(f"1A subtask requires length >= 2, got {length}")
        key_bits = 8 if length <= 256 else 12
        keys_01 = _sample_unique_bit_vectors(batch_size, length, key_bits, gen)
        keys = keys_01 * 2.0 - 1.0  # {-1, +1}, unit variance
        vals = (torch.rand(batch_size, length, BUS_Y_DIM, generator=gen) > 0.5).float() * 2.0 - 1.0

        q_idx = torch.randint(0, length, (batch_size,), generator=gen)
        b_ar = torch.arange(batch_size)

        T = 2 * length + 3
        x = torch.zeros(batch_size, T, self.input_dim)
        y = torch.zeros(batch_size, T, self.output_dim)
        mask = torch.zeros(batch_size, T)

        x[:, 0, BUS_IDX_IS_ANCHOR] = 1.0
        x[:, 1 : 2 * length + 1 : 2, :key_bits] = keys
        x[:, 1 : 2 * length + 1 : 2, BUS_IDX_IS_X] = 1.0
        x[:, 2 : 2 * length + 2 : 2, BUS_X_DIM : BUS_X_DIM + BUS_Y_DIM] = vals
        x[:, 2 : 2 * length + 2 : 2, BUS_IDX_IS_Y] = 1.0

        x[:, 2 * length + 1, BUS_IDX_IS_QUERY_DELIM] = 1.0
        x[:, 2 * length + 2, :key_bits] = keys[b_ar, q_idx]
        x[:, 2 * length + 2, BUS_IDX_IS_X] = 1.0

        y[:, 2 * length + 2, :] = vals[b_ar, q_idx]
        mask[:, 2 * length + 2] = 1.0
        return TaskBatch(inputs=x, targets=y, mask=mask, length=length)

    def _sample_paired_regression(
        self,
        batch_size: int,
        length: int,
        gen: torch.Generator,
        kind: str,
    ) -> TaskBatch:
        if length < 1:
            raise ValueError(f"{kind} subtask requires length >= 1, got {length}")
        choice_idx = int(torch.randint(0, len(self.d_active_choices), (1,), generator=gen).item())
        d_active = self.d_active_choices[choice_idx]

        xs = torch.randn(batch_size, length, d_active, generator=gen)
        eps = torch.randn(batch_size, length, BUS_Y_DIM, generator=gen) * self.noise_std

        if kind == "c1a":
            W = torch.randn(batch_size, d_active, BUS_Y_DIM, generator=gen) / math.sqrt(d_active)
            ys = torch.bmm(xs, W) + eps  # [B, L, 4], Var(signal) = 1.0
        elif kind == "l4b":
            # Independent off-diagonal quadratic forms y_j = x^T A_j x / sqrt(d_active * (d_active - 1)):
            # exact E[y_j] = 0, Var(signal_j) = 1.0, and E[x y_j] = 0.
            A = torch.randn(batch_size, BUS_Y_DIM, d_active, d_active, generator=gen)
            diag_mask = ~torch.eye(d_active, dtype=torch.bool).unsqueeze(0).unsqueeze(0)
            A = A * diag_mask
            scale = 1.0 / math.sqrt(float(d_active * (d_active - 1)))
            ys = torch.einsum("bld,bkde,ble->blk", xs, A, xs) * scale + eps
        else:
            raise ValueError(f"Unknown regression kind: {kind!r}")

        T = 2 * length + 1
        x = torch.zeros(batch_size, T, self.input_dim)
        y = torch.zeros(batch_size, T, self.output_dim)
        mask = torch.zeros(batch_size, T)

        x[:, 0, BUS_IDX_IS_ANCHOR] = 1.0
        x[:, 1 : 2 * length + 1 : 2, :d_active] = xs
        x[:, 1 : 2 * length + 1 : 2, BUS_IDX_IS_X] = 1.0
        x[:, 2 : 2 * length + 2 : 2, BUS_X_DIM : BUS_X_DIM + BUS_Y_DIM] = ys
        x[:, 2 : 2 * length + 2 : 2, BUS_IDX_IS_Y] = 1.0

        y[:, 1 : 2 * length + 1 : 2, :] = ys
        mask[:, 1 : 2 * length + 1 : 2] = 1.0
        return TaskBatch(inputs=x, targets=y, mask=mask, length=length)

    def sample(
        self,
        batch_size: int,
        length: int,
        seed: int,
        force_subtask: str | None = None,
    ) -> TaskBatch:
        gen = torch.Generator().manual_seed(int(seed))
        if force_subtask is not None:
            subtask = force_subtask.lower()
        elif self.mode == "c1a_only":
            subtask = "c1a"
        else:
            pick = int(torch.randint(0, 3, (1,), generator=gen).item())
            subtask = ("1a", "c1a", "l4b")[pick]

        if subtask == "1a":
            return self._sample_1a(batch_size, length, gen)
        if subtask in ("c1a", "l4b"):
            return self._sample_paired_regression(batch_size, length, gen, kind=subtask)
        raise ValueError(f"Unknown force_subtask={force_subtask!r}; expected '1a', 'c1a', or 'l4b'")


# ---------------------------------------------------------------------------
# 2. Zero-Backprop Ridge Evaluation on a Frozen Universal Bus
# ---------------------------------------------------------------------------

def _maybe_pack_batch(batch: TaskBatch, bus_in_dim: int, d_x: int, d_y: int, d_bus: int) -> TaskBatch:
    cur_dim = int(batch.inputs.shape[-1])
    if cur_dim == bus_in_dim:
        return batch
    if bus_in_dim == d_bus and cur_dim == d_x + d_y + 3:
        return pack_task_batch_to_bus(batch, d_x=d_x, d_y=d_y, d_bus=d_bus)
    raise ValueError(
        f"Batch input_dim={cur_dim} does not match bus_model.input_dim={bus_in_dim} "
        f"or packable paired layout d_x+d_y+3={d_x + d_y + 3}"
    )


def _select_active_positions(mask: Tensor, second_half_only: bool = False, skip_t0: bool = True) -> Tensor:
    mask_bool = mask > 0
    if mask_bool.ndim != 2 or mask_bool.shape[0] < 1:
        raise ValueError(f"Expected 2D mask [B, T], got {tuple(mask.shape)}")
    ref = mask_bool[0]
    if not mask_bool.equal(ref.unsqueeze(0).expand_as(mask_bool)):
        raise ValueError("All batch items must share identical active readout mask positions")
    active = torch.nonzero(ref, as_tuple=False).squeeze(-1)
    if active.numel() < 1:
        raise ValueError("Batch mask has zero active readout positions")
    if second_half_only and active.numel() > 1:
        return active[active.numel() // 2 :]
    if skip_t0 and active.numel() > 1:
        return active[1:]
    return active


@torch.no_grad()
def evaluate_zero_backprop_ridge(
    bus_model: nn.Module,
    task: Any,
    d_x: int,
    d_y: int,
    n_fit: int = 512,
    fit_length: int = 16,
    eval_lengths: Sequence[int] = (16, 32, 64),
    n_eval: int = 256,
    alphas: Sequence[float] = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0),
    seed: int = 0,
    batch_size: int = 32,
    device: torch.device | str | None = None,
    fit_second_half_only: bool = False,
    d_bus: int = BUS_TOTAL_DIM,
) -> dict[str, Any]:
    """Zero-backprop frozen-bus evaluation via GPU-accelerated fp64 SVD Ridge with
    strictly episode-disjoint 5-fold CV.

    Freezes ``bus_model`` (``W_in`` + ``FrozenHFSlice``), extracts pre-decoder features
    on ``n_fit`` episodes at ``fit_length``, selects ``best_alpha`` by 5-fold episode-disjoint
    CV, refits ``(W_out, b_out)`` on all ``n_fit`` episodes, and evaluates on strictly
    disjoint test episodes across ``eval_lengths``.
    """
    if n_fit < 5:
        raise ValueError(f"n_fit must be >= 5 for 5-fold episode-disjoint CV, got n_fit={n_fit}")
    if n_eval < 2:
        raise ValueError(f"n_eval must be >= 2 for episode_shuffle_mse, got n_eval={n_eval}")
    if batch_size < 1 or not eval_lengths:
        raise ValueError(f"Invalid batch_size={batch_size} or eval_lengths={eval_lengths}")
    alpha_tuple = tuple(float(a) for a in alphas)
    if not alpha_tuple or any(a < 0.0 or not math.isfinite(a) for a in alpha_tuple):
        raise ValueError(f"Invalid alphas: {alphas}")

    if device is None:
        try:
            dev = next(bus_model.parameters()).device
        except StopIteration:
            dev = torch.device("cpu")
    else:
        dev = torch.device(device)
    # fp64 SVD is GPU-accelerated on CUDA and runs natively on CPU (MPS lacks float64).
    svd_dev = dev if dev.type in ("cuda", "cpu") else torch.device("cpu")

    bus_in_dim = int(getattr(bus_model, "input_dim", d_bus))
    was_training = bus_model.training
    bus_model.eval()

    try:
        # 1. Extract pre-decoder features on n_fit episodes at fit_length
        h_fit_chunks: list[Tensor] = []
        y_fit_chunks: list[Tensor] = []
        n_fit_batches = max(1, math.ceil(n_fit / batch_size))
        for bi in range(n_fit_batches):
            cur_bs = min(batch_size, n_fit - bi * batch_size)
            if cur_bs <= 0:
                break
            b_seed = derive_seed(f"exp7_zbr_fit::{seed}::{fit_length}::{bi}")
            raw = task.sample(batch_size=cur_bs, length=int(fit_length), seed=b_seed)
            packed = _maybe_pack_batch(raw, bus_in_dim=bus_in_dim, d_x=d_x, d_y=d_y, d_bus=d_bus)
            sel_pos = _select_active_positions(
                packed.mask, second_half_only=fit_second_half_only, skip_t0=True
            )
            batch_dev = TaskBatch(
                inputs=packed.inputs.to(dev),
                targets=packed.targets.to(dev),
                mask=packed.mask.to(dev),
                length=packed.length,
            )
            h = _extract_pre_decoder_features(bus_model, batch_dev)
            sel_dev = sel_pos.to(dev)
            h_sel = h.index_select(1, sel_dev).detach().to(device=svd_dev, dtype=torch.float64)
            y_sel = batch_dev.targets.index_select(1, sel_dev).detach().to(device=svd_dev, dtype=torch.float64)
            _check_finite(h_sel, "H_fit")
            _check_finite(y_sel, "Y_fit")
            h_fit_chunks.append(h_sel)
            y_fit_chunks.append(y_sel)

        H_ep = torch.cat(h_fit_chunks, dim=0).contiguous()  # [N_fit, T_sel, D]
        Y_ep = torch.cat(y_fit_chunks, dim=0).contiguous()  # [N_fit, T_sel, d_y]
        N_fit, _, D_feat = H_ep.shape
        dy_actual = int(Y_ep.shape[-1])

        # 2. Strictly episode-disjoint 5-fold CV over alphas (fp64 SVD on svd_dev)
        n_folds = min(5, N_fit)
        fold_ids = torch.arange(N_fit, device=svd_dev) % n_folds
        cv_sse = {a: 0.0 for a in alpha_tuple}
        total_cv_elems = float(Y_ep.numel())

        for f in range(n_folds):
            va_mask = fold_ids == f
            tr_mask = ~va_mask
            Xf = H_ep[tr_mask].reshape(-1, D_feat)
            Yf = Y_ep[tr_mask].reshape(-1, dy_actual)
            Xv = H_ep[va_mask].reshape(-1, D_feat)
            Yv = Y_ep[va_mask].reshape(-1, dy_actual)

            mx = Xf.mean(dim=0)
            my = Yf.mean(dim=0)
            U, S, Vh = torch.linalg.svd(Xf - mx, full_matrices=False)
            eig_scale = float((S * S).mean().item())
            if eig_scale <= 0.0 or not math.isfinite(eig_scale):
                raise ValueError("Degenerate zero-variance feature fold in evaluate_zero_backprop_ridge")

            UtY = U.T @ (Yf - my)
            XvV = (Xv - mx) @ Vh.T
            Yv_c = Yv - my
            for a in alpha_tuple:
                lam = a * eig_scale
                filt = S / (S * S + lam)
                pred_c = (XvV * filt.unsqueeze(0)) @ UtY
                cv_sse[a] += float(((Yv_c - pred_c) ** 2).sum().item())

        best_alpha = min(alpha_tuple, key=lambda a: cv_sse[a])
        cv_mse_by_alpha = {str(a): float(cv_sse[a] / max(total_cv_elems, 1.0)) for a in alpha_tuple}

        # 3. Refit on ALL n_fit episodes with best_alpha
        X_all = H_ep.reshape(-1, D_feat)
        Y_all = Y_ep.reshape(-1, dy_actual)
        mx_all = X_all.mean(dim=0)
        my_all = Y_all.mean(dim=0)
        U_all, S_all, Vh_all = torch.linalg.svd(X_all - mx_all, full_matrices=False)
        eig_all = float((S_all * S_all).mean().item())
        if eig_all <= 0.0 or not math.isfinite(eig_all):
            raise ValueError("Degenerate zero-variance full feature matrix in evaluate_zero_backprop_ridge")
        lam_best = best_alpha * eig_all
        filt_best = S_all / (S_all * S_all + lam_best)
        W_out_64 = Vh_all.T @ (filt_best.unsqueeze(1) * (U_all.T @ (Y_all - my_all)))  # [D, d_y]
        b_out_64 = my_all - mx_all @ W_out_64                                          # [d_y]

        W_out_dev = W_out_64.to(device=dev, dtype=torch.float32).contiguous()
        b_out_dev = b_out_64.to(device=dev, dtype=torch.float32).contiguous()

        # 4. Evaluate on strictly disjoint test episodes across eval_lengths
        per_length: dict[str, dict[str, float]] = {}
        for L in eval_lengths:
            L_int = int(L)
            pred_masked_chunks: list[Tensor] = []
            tgt_masked_chunks: list[Tensor] = []
            n_eval_batches = max(1, math.ceil(n_eval / batch_size))
            for bi in range(n_eval_batches):
                cur_bs = min(batch_size, n_eval - bi * batch_size)
                if cur_bs <= 0:
                    break
                e_seed = derive_seed(f"exp7_zbr_eval::{seed}::{L_int}::{bi}")
                raw = task.sample(batch_size=cur_bs, length=L_int, seed=e_seed)
                packed = _maybe_pack_batch(raw, bus_in_dim=bus_in_dim, d_x=d_x, d_y=d_y, d_bus=d_bus)
                active_pos = _select_active_positions(
                    packed.mask, second_half_only=False, skip_t0=False
                )
                batch_dev = TaskBatch(
                    inputs=packed.inputs.to(dev),
                    targets=packed.targets.to(dev),
                    mask=packed.mask.to(dev),
                    length=packed.length,
                )
                h = _extract_pre_decoder_features(bus_model, batch_dev)
                preds = h.float() @ W_out_dev + b_out_dev  # [B, T, d_y]
                _check_finite(preds, f"zbr_preds[L={L_int}]")
                act_dev = active_pos.to(dev)
                pred_masked_chunks.append(preds.index_select(1, act_dev).detach().cpu().double())
                tgt_masked_chunks.append(batch_dev.targets.index_select(1, act_dev).detach().cpu().double())

            P_all = torch.cat(pred_masked_chunks, dim=0)  # [N_eval, n_m, d_y]
            T_all = torch.cat(tgt_masked_chunks, dim=0)   # [N_eval, n_m, d_y]
            n_m = int(P_all.shape[1])
            sh_start = n_m // 2 if n_m > 1 else 0

            mse_all = float(((P_all - T_all) ** 2).mean().item())
            mse_sh = float(((P_all[:, sh_start:, :] - T_all[:, sh_start:, :]) ** 2).mean().item())
            t0_mse = float(((P_all[:, 0, :] - T_all[:, 0, :]) ** 2).mean().item())
            # Episode-shuffled control: cyclically shift predictions across episodes
            P_shuf = torch.roll(P_all[:, sh_start:, :], shifts=1, dims=0)
            ep_shuf_mse = float(((P_shuf - T_all[:, sh_start:, :]) ** 2).mean().item())

            per_length[str(L_int)] = {
                "mse_second_half": mse_sh,
                "mse_all": mse_all,
                "t0_mse": t0_mse,
                "episode_shuffle_mse": ep_shuf_mse,
            }
    finally:
        if was_training:
            bus_model.train()

    return {
        "best_alpha": float(best_alpha),
        "cv_mse_by_alpha": cv_mse_by_alpha,
        "fit_length": int(fit_length),
        "n_fit": int(N_fit),
        "n_eval": int(n_eval),
        "eval_lengths": [int(L) for L in eval_lengths],
        "per_length": per_length,
        "W_out": W_out_dev.detach().cpu(),
        "b_out": b_out_dev.detach().cpu(),
    }


# ---------------------------------------------------------------------------
# 3. Physics Circuit Autopsy (Sufficiency + 1-Pass GradxMean + MLP + Monomials)
# ---------------------------------------------------------------------------

def _spearman_corr_fp64(x: Tensor, y: Tensor) -> float:
    """Exact tie-aware Spearman rank correlation in fp64 (zero scipy dependency)."""
    xd = x.detach().cpu().to(dtype=torch.float64).reshape(-1)
    yd = y.detach().cpu().to(dtype=torch.float64).reshape(-1)
    if xd.numel() != yd.numel() or xd.numel() < 2:
        raise ValueError(f"Expected matching 1D tensors with len >= 2, got {xd.numel()}, {yd.numel()}")
    rx, _ = _average_ranks_and_tie_sum(xd)
    ry, _ = _average_ranks_and_tie_sum(yd)
    rxc = rx - rx.mean()
    ryc = ry - ry.mean()
    denom = float(torch.linalg.norm(rxc).item() * torch.linalg.norm(ryc).item())
    if denom <= 1e-15:
        return 0.0
    return float((torch.dot(rxc, ryc).item()) / denom)


def _compute_one_pass_head_attribution(
    model: nn.Module,
    task: Any,
    lengths: Sequence[int],
    device: torch.device,
    mean_acts: list[Tensor],
    n_heads: int,
    head_dims: list[int],
    attr_samples: int = 64,
    batch_size: int = 16,
    seed: int = 92001,
) -> Tensor:
    """1-pass gradient x mean-ablation head attribution at ``o_proj`` input:
        ``I_{l,h} = E[|<dL/da_{l,h}, a_{l,h} - mu_{l,h}>|]``.

    Forces ``requires_grad=True`` on the tensor entering ``backbone.layers[0]`` so
    gradients propagate cleanly through frozen layers in a single forward+backward pass
    without mutating any model parameter's ``requires_grad`` flag.
    """
    backbone = model.backbone
    n_layers = len(backbone.layers)
    attr_batches, _ = _sample_cache_batches(
        task=task,
        lengths=lengths,
        mean_cache_samples=attr_samples,
        batch_size=batch_size,
        tag="exp7_head_attr",
        seed=seed,
    )

    attr_sums = torch.zeros((n_layers, n_heads), dtype=torch.float64)
    attr_counts = [0] * n_layers

    with torch.enable_grad():
        for raw in attr_batches:
            batch_dev = TaskBatch(
                inputs=raw.inputs.to(device),
                targets=raw.targets.to(device),
                mask=raw.mask.to(device),
                length=raw.length,
            )
            handles: list[Any] = []

            def _ensure_grad_pre(_m: Any, args: Any, kwargs: Any):
                if args:
                    t = args[0]
                    if not t.requires_grad:
                        t = t.detach().requires_grad_(True)
                    return (t,) + args[1:], kwargs
                kw = dict(kwargs)
                t = kw["hidden_states"]
                if not t.requires_grad:
                    kw["hidden_states"] = t.detach().requires_grad_(True)
                return args, kw

            handles.append(
                backbone.layers[0].register_forward_pre_hook(_ensure_grad_pre, with_kwargs=True)
            )

            for loc, lyr in enumerate(backbone.layers):
                hd_loc = head_dims[loc]
                mu_loc = mean_acts[loc]  # [n_heads, hd_loc] on device

                def _make_o_proj_pre(li: int, hd: int, mu: Tensor):
                    def _pre(_m: Any, args: Any) -> None:
                        a = args[0]  # [B, T, n_heads * hd]
                        if not a.requires_grad:
                            return
                        a_det = a.detach().float().reshape(a.shape[0], a.shape[1], n_heads, hd)
                        diff = a_det - mu.view(1, 1, n_heads, hd)

                        def _bwd_hook(grad_a: Tensor) -> None:
                            gf = grad_a.detach().float().reshape(a.shape[0], a.shape[1], n_heads, hd)
                            inner = (gf * diff).sum(dim=-1).abs()  # [B, T, n_heads]
                            attr_sums[li] += inner.sum(dim=(0, 1)).double().cpu()
                            attr_counts[li] += int(a.shape[0] * a.shape[1])

                        a.register_hook(_bwd_hook)

                    return _pre

                handles.append(
                    lyr.self_attn.o_proj.register_forward_pre_hook(_make_o_proj_pre(loc, hd_loc, mu_loc))
                )

            try:
                model.zero_grad(set_to_none=True)
                loss, _ = model(batch_dev)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss during 1-pass head attribution: {loss.item()}")
                loss.backward()
                model.zero_grad(set_to_none=True)
            finally:
                for h in handles:
                    h.remove()

    scores = torch.zeros((n_layers, n_heads), dtype=torch.float64)
    for loc in range(n_layers):
        if attr_counts[loc] < 1:
            raise RuntimeError(f"Head attribution captured 0 tokens at local layer {loc}")
        scores[loc] = attr_sums[loc] / float(attr_counts[loc])
    return scores


@torch.no_grad()
def _probe_physics_monomial_emergence(
    model: nn.Module,
    task: Any,
    device: torch.device,
    length: int = 32,
    n_episodes: int = 128,
    batch_size: int = 32,
    d_x: int | None = None,
    nonlinear_target_fn: Callable[[Tensor], Tensor] | None = None,
    seed: int = 92004,
) -> dict[str, Any]:
    """Sublayer-resolved linear vs nonlinear physics monomial emergence probe.

    Captures residual stream at ``entry``, ``L{l}_post_attn``, and ``L{l}_post_mlp`` on
    second-half active masked tokens and runs episode-disjoint 75/25 5-fold CV fp64 SVD
    Ridge predicting linear state ``X``, nonlinear degree-2 monomials ``Phi_2(X)`` (or
    custom ``nonlinear_target_fn(X)``), and task target ``Y``.
    """
    backbone = model.backbone
    layer_indices = [int(L) for L in backbone.layer_indices]
    post_attn_targets = [
        _get_post_attn_residual_hook_target(lyr, gL)
        for lyr, gL in zip(backbone.layers, layer_indices)
    ]

    sublayer_order: list[str] = ["entry"]
    for gL in layer_indices:
        sublayer_order.append(f"L{gL}_post_attn")
        sublayer_order.append(f"L{gL}_post_mlp")

    inferred_dx = d_x
    if inferred_dx is None:
        inferred_dx = getattr(task, "d_x", getattr(task, "d", None))
    if inferred_dx is None:
        out_dim = int(getattr(task, "output_dim", 1))
        inferred_dx = max(1, int(task.input_dim) - out_dim - 3)
    dx_i = int(inferred_dx)

    chunks: dict[str, list[Tensor]] = {k: [] for k in sublayer_order}
    x_chunks: list[Tensor] = []
    y_chunks: list[Tensor] = []
    sel_pos_ref: Tensor | None = None

    n_batches = max(1, math.ceil(n_episodes / batch_size))
    for bi in range(n_batches):
        cur_bs = min(batch_size, n_episodes - bi * batch_size)
        if cur_bs <= 0:
            break
        b_seed = derive_seed(f"exp7_phys_mono::{seed}::{length}::{bi}")
        raw = task.sample(batch_size=cur_bs, length=length, seed=b_seed)
        T = int(raw.inputs.shape[1])
        sel_pos = _select_active_readout_positions(raw.mask)
        if sel_pos_ref is None:
            sel_pos_ref = sel_pos.clone()
        sel_dev = sel_pos.to(device)

        x_chunks.append(raw.inputs.index_select(1, sel_pos)[:, :, :dx_i].detach().cpu().double())
        y_chunks.append(raw.targets.index_select(1, sel_pos).detach().cpu().double())

        captured: dict[str, Tensor] = {}
        handles: list[Any] = []

        def _entry_pre(_mod: Any, args: Any, kwargs: Any) -> None:
            t = args[0] if args else kwargs["hidden_states"]
            captured["entry"] = t.detach().float()

        handles.append(backbone.layers[0].register_forward_pre_hook(_entry_pre, with_kwargs=True))
        for loc, gL in enumerate(layer_indices):
            pa_mod, _ = post_attn_targets[loc]
            pa_key = f"L{gL}_post_attn"
            pm_key = f"L{gL}_post_mlp"

            def _make_pa(key: str):
                def _h(_m: Any, args: Any, kwargs: Any) -> None:
                    t = args[0] if args else kwargs["hidden_states"]
                    captured[key] = t.detach().float()
                return _h

            def _make_pm(key: str):
                def _h(_m: Any, _inp: Any, out: Any) -> None:
                    t = out[0] if isinstance(out, tuple) else out
                    captured[key] = t.detach().float()
                return _h

            handles.append(pa_mod.register_forward_pre_hook(_make_pa(pa_key), with_kwargs=True))
            handles.append(backbone.layers[loc].register_forward_hook(_make_pm(pm_key)))

        try:
            batch_dev = TaskBatch(
                inputs=raw.inputs.to(device),
                targets=raw.targets.to(device),
                mask=raw.mask.to(device),
                length=raw.length,
            )
            loss, _ = model(batch_dev)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss during physics monomial probe: {loss.item()}")
        finally:
            for h in handles:
                h.remove()

        for k in sublayer_order:
            h_sel = captured[k][:, -T:, :].index_select(1, sel_dev).cpu().float()
            _check_finite(h_sel, f"captured[{k}]")
            chunks[k].append(h_sel)

    X_ep = torch.cat(x_chunks, dim=0).contiguous()  # [N, T_sel, d_x]
    Y_ep = torch.cat(y_chunks, dim=0).contiguous()  # [N, T_sel, d_y]
    if nonlinear_target_fn is not None:
        Phi_ep = nonlinear_target_fn(X_ep).to(dtype=torch.float64).contiguous()
    else:
        # Standardize X_ep by train-only mean/std before forming degree-2 monomials so
        # non-unit-variance physics states produce well-conditioned orthogonal features.
        N_tot = int(X_ep.shape[0])
        n_tr_std = max(2, min(N_tot - 1, int(round(N_tot * 0.75))))
        x_tr_flat = X_ep[:n_tr_std].reshape(-1, dx_i)
        mu_x = x_tr_flat.mean(dim=0, keepdim=True).unsqueeze(0)
        sd_x = x_tr_flat.std(dim=0, correction=0, keepdim=True).clamp_min(1e-5).unsqueeze(0)
        Phi_ep = _build_orthogonal_quadratic_features((X_ep - mu_x) / sd_x)

    targets_ep = {"linear": X_ep, "nonlinear_monomial": Phi_ep, "target": Y_ep}

    sublayers_out: dict[str, dict[str, Any]] = {}
    prev_lin: float | None = None
    prev_nl: float | None = None
    for k in sublayer_order:
        H_ep = torch.cat(chunks[k], dim=0).contiguous()
        res = _cv_svd_ridge_r2_multi_targets(H_ep, targets_ep, train_frac=0.75)
        lin_r2 = float(res["linear"]["r2"])
        nl_r2 = float(res["nonlinear_monomial"]["r2"])
        tgt_r2 = float(res["target"]["r2"])
        sublayers_out[k] = {
            "linear_r2": lin_r2,
            "nonlinear_r2": nl_r2,
            "target_r2": tgt_r2,
            "delta_linear_r2": 0.0 if prev_lin is None else float(lin_r2 - prev_lin),
            "delta_nonlinear_r2": 0.0 if prev_nl is None else float(nl_r2 - prev_nl),
            "best_alpha_linear": float(res["linear"]["best_alpha"]),
            "best_alpha_nonlinear": float(res["nonlinear_monomial"]["best_alpha"]),
        }
        prev_lin = lin_r2
        prev_nl = nl_r2

    return {
        "length": int(length),
        "n_episodes": int(X_ep.shape[0]),
        "d_x": dx_i,
        "nonlinear_dim": int(Phi_ep.shape[-1]),
        "layer_indices": layer_indices,
        "sublayer_order": sublayer_order,
        "sublayers": sublayers_out,
        "summary": {
            "entry_linear_r2": float(sublayers_out["entry"]["linear_r2"]),
            "final_linear_r2": float(sublayers_out[sublayer_order[-1]]["linear_r2"]),
            "entry_nonlinear_r2": float(sublayers_out["entry"]["nonlinear_r2"]),
            "final_nonlinear_r2": float(sublayers_out[sublayer_order[-1]]["nonlinear_r2"]),
            "total_nonlinear_r2_gain": float(
                sublayers_out[sublayer_order[-1]]["nonlinear_r2"] - sublayers_out["entry"]["nonlinear_r2"]
            ),
            "final_target_r2": float(sublayers_out[sublayer_order[-1]]["target_r2"]),
        },
    }


def run_physics_circuit_autopsy(
    model: nn.Module,
    task: Any,
    probe_result: dict[str, Any],
    lengths: Sequence[int] = (16, 32),
    device: torch.device | str | None = None,
    fractions: Sequence[float] = (0.02, 0.05, 0.10, 0.20),
    ks: Sequence[int] = (4, 8, 16),
    compare_ks: Sequence[int] = (4, 8, 16),
    n_random_draws: int = 5,
    eval_samples: int = 128,
    mean_cache_samples: int = 64,
    attr_samples: int = 64,
    probe_n_episodes: int = 128,
    probe_length: int | None = None,
    batch_size: int = 32,
    d_x: int | None = None,
    nonlinear_target_fn: Callable[[Tensor], Tensor] | None = None,
    seed: int = 92000,
) -> dict[str, Any]:
    """Full physics circuit autopsy combining 4 mechanistic probes:
      1. Fixed-fraction English sufficiency (``fractions`` + ``ks``).
      2. 1-pass gradient x mean-ablation head attribution + Spearman correlation with
         English induction scores + sufficiency comparison of ``top-k English`` vs
         ``top-k Physics-Attributed`` vs ``top-k Non-Induction Physics`` heads.
      3. Pre/post-induction MLP ablation (reusing ``run_sublayer_mlp_ablation``).
      4. Physics-native nonlinear monomial emergence probe (reusing ``_cv_svd_ridge_r2_multi_targets``).
    """
    backbone = getattr(model, "backbone", None)
    if not isinstance(backbone, FrozenHFSlice):
        raise TypeError(f"Expected model.backbone to be FrozenHFSlice, got {type(backbone).__name__}")
    if device is None:
        try:
            dev = next(model.parameters()).device
        except StopIteration:
            dev = torch.device("cpu")
    else:
        dev = torch.device(device)

    n_layers = len(backbone.layers)
    layer_indices = [int(L) for L in backbone.layer_indices]
    layer_specs = [_attn_head_spec(lyr.self_attn) for lyr in backbone.layers]
    n_heads = layer_specs[0][0]
    head_dims = [hd for _, hd in layer_specs]
    total_heads = n_layers * n_heads
    local_of_global = {gL: loc for loc, gL in enumerate(layer_indices)}
    slice_heads = [h for h in probe_result["heads"] if int(h["layer"]) in local_of_global]
    if len(slice_heads) != total_heads:
        raise ValueError(f"Expected {total_heads} slice heads in probe_result, got {len(slice_heads)}")

    # 1. Fixed-fraction + fixed-k English sufficiency curve
    fraction_to_k = {
        f"{float(f):.2f}": max(1, min(total_heads, int(round(float(f) * total_heads))))
        for f in fractions
    }
    merged_ks = sorted(
        {
            *(k for k in fraction_to_k.values()),
            *(max(1, min(total_heads, int(k))) for k in ks),
        }
    )
    english_sufficiency = run_circuit_sufficiency_curve(
        model=model,
        task=task,
        english_probe=probe_result,
        lengths=lengths,
        device=dev,
        ks=merged_ks,
        n_random_draws=n_random_draws,
        eval_samples=eval_samples,
        batch_size=batch_size,
        mean_cache_samples=mean_cache_samples,
        seed=seed + 1,
    )

    # 2. 1-pass gradient x mean-ablation head attribution + 3-way sufficiency comparison
    was_training = model.training
    model.eval()
    try:
        cache_batches, _ = _sample_cache_batches(
            task=task,
            lengths=lengths,
            mean_cache_samples=mean_cache_samples,
            batch_size=batch_size,
            tag="exp7_attr_cache",
            seed=seed + 2,
        )
        eval_batches = _sample_eval_batches(
            task=task,
            lengths=lengths,
            eval_samples=eval_samples,
            batch_size=batch_size,
            tag="exp7_attr_eval",
            seed=seed + 2,
        )

        # Cache per-head o_proj input means
        mean_sums = [torch.zeros(n_heads, head_dims[loc], dtype=torch.float64) for loc in range(n_layers)]
        mean_counts = [0] * n_layers
        cache_handles: list[Any] = []
        for loc, lyr in enumerate(backbone.layers):
            hd_loc = head_dims[loc]

            def _cache_pre(_m: Any, args: Any, _loc: int = loc, _hd: int = hd_loc) -> None:
                x = args[0]
                B, T, _ = x.shape
                mean_sums[_loc] += x.detach().float().reshape(B, T, n_heads, _hd).sum(dim=(0, 1)).double().cpu()
                mean_counts[_loc] += int(B * T)

            cache_handles.append(lyr.self_attn.o_proj.register_forward_pre_hook(_cache_pre))

        with torch.no_grad():
            try:
                for raw in cache_batches:
                    batch_dev = TaskBatch(
                        inputs=raw.inputs.to(dev),
                        targets=raw.targets.to(dev),
                        mask=raw.mask.to(dev),
                        length=raw.length,
                    )
                    loss, _ = model(batch_dev)
                    if not torch.isfinite(loss):
                        raise RuntimeError(f"Non-finite loss during autopsy mean caching: {loss.item()}")
            finally:
                for h in cache_handles:
                    h.remove()

        mean_acts = [
            (mean_sums[loc] / max(mean_counts[loc], 1)).float().to(dev)
            for loc in range(n_layers)
        ]

        attr_scores = _compute_one_pass_head_attribution(
            model=model,
            task=task,
            lengths=lengths,
            device=dev,
            mean_acts=mean_acts,
            n_heads=n_heads,
            head_dims=head_dims,
            attr_samples=attr_samples,
            batch_size=min(batch_size, 16),
            seed=seed + 3,
        )

        # Align attribution scores with English probe scores for Spearman correlation
        head_records: list[dict[str, Any]] = []
        attr_vec: list[float] = []
        ind_vec: list[float] = []
        prev_vec: list[float] = []
        for h in slice_heads:
            gL, hi = int(h["layer"]), int(h["head"])
            loc = local_of_global[gL]
            iscore = float(attr_scores[loc, hi].item())
            ind_s = float(h["induction"])
            prev_s = float(h["prev_token"])
            attr_vec.append(iscore)
            ind_vec.append(ind_s)
            prev_vec.append(prev_s)
            head_records.append(
                {
                    "layer": gL,
                    "head": hi,
                    "physics_attr": iscore,
                    "english_induction": ind_s,
                    "english_prev_token": prev_s,
                }
            )

        spearman_ind = _spearman_corr_fp64(torch.tensor(attr_vec), torch.tensor(ind_vec))
        spearman_prev = _spearman_corr_fp64(torch.tensor(attr_vec), torch.tensor(prev_vec))

        # Helper to evaluate keeping a given list of (layer, head) specs
        @torch.no_grad()
        def _eval_keep_pairs(keep_pairs: set[tuple[int, int]]) -> dict[str, float]:
            by_loc: dict[int, list[int]] = {}
            for h in slice_heads:
                gL, hi = int(h["layer"]), int(h["head"])
                if (gL, hi) not in keep_pairs:
                    by_loc.setdefault(local_of_global[gL], []).append(hi)
            if not by_loc:
                m, _ = _eval_cached_batches(model, eval_batches, lengths, dev)
                return m
            handles: list[Any] = []
            try:
                for loc, h_idxs in by_loc.items():
                    idx_t = torch.tensor(sorted(set(h_idxs)), dtype=torch.long, device=dev)
                    mvec = mean_acts[loc]
                    hd_loc = head_dims[loc]

                    def _ablate_pre(
                        _m: Any,
                        args: Any,
                        _idx: Tensor = idx_t,
                        _mv: Tensor = mvec,
                        _hd: int = hd_loc,
                    ) -> tuple[Any, ...]:
                        x = args[0]
                        B, T, D = x.shape
                        xf = x.float().reshape(B, T, n_heads, _hd).clone()
                        xf[:, :, _idx, :] = _mv[_idx].view(1, 1, -1, _hd)
                        return (xf.reshape(B, T, D).to(x.dtype),) + args[1:]

                    handles.append(backbone.layers[loc].self_attn.o_proj.register_forward_pre_hook(_ablate_pre))
                m, _ = _eval_cached_batches(model, eval_batches, lengths, dev)
                return m
            finally:
                for h in handles:
                    h.remove()

        all_pairs = {(int(h["layer"]), int(h["head"])) for h in slice_heads}
        intact_m = _eval_keep_pairs(all_pairs)
        ablate_all_m = _eval_keep_pairs(set())

        phys_desc = sorted(head_records, key=lambda r: (-r["physics_attr"], r["layer"], r["head"]))
        ind_desc = sorted(head_records, key=lambda r: (-r["english_induction"], r["layer"], r["head"]))

        def _suff_frac(m_keep: dict[str, float]) -> dict[str, float]:
            sf: dict[str, float] = {}
            for L in lengths:
                lk = str(int(L))
                denom = ablate_all_m[lk] - intact_m[lk]
                sf[lk] = float((ablate_all_m[lk] - m_keep[lk]) / denom) if abs(denom) > 1e-12 else 0.0
            return sf

        sufficiency_comparison: dict[str, dict[str, Any]] = {}
        for k_raw in sorted({max(1, min(total_heads, int(k))) for k in compare_ks}):
            k = int(k_raw)
            eng_heads = _select_top_english_circuit_heads(slice_heads, k)
            eng_pairs = {(int(h["layer"]), int(h["head"])) for h in eng_heads}
            phys_pairs = {(r["layer"], r["head"]) for r in phys_desc[:k]}
            top_ind_excl = {(r["layer"], r["head"]) for r in ind_desc[:k]}
            non_ind_phys = [r for r in phys_desc if (r["layer"], r["head"]) not in top_ind_excl][:k]
            non_ind_pairs = {(r["layer"], r["head"]) for r in non_ind_phys}

            m_eng = _eval_keep_pairs(eng_pairs)
            m_phys = _eval_keep_pairs(phys_pairs)
            m_non_ind = _eval_keep_pairs(non_ind_pairs)
            sufficiency_comparison[str(k)] = {
                "k": k,
                "top_k_english": {
                    "heads": sorted([list(p) for p in eng_pairs]),
                    "metric": m_eng,
                    "sufficiency_fraction": _suff_frac(m_eng),
                },
                "top_k_physics_attributed": {
                    "heads": sorted([list(p) for p in phys_pairs]),
                    "metric": m_phys,
                    "sufficiency_fraction": _suff_frac(m_phys),
                },
                "top_k_non_induction_physics": {
                    "heads": sorted([list(p) for p in non_ind_pairs]),
                    "metric": m_non_ind,
                    "sufficiency_fraction": _suff_frac(m_non_ind),
                },
            }

        # 3. Pre/post-induction MLP ablation
        mlp_ablation = run_sublayer_mlp_ablation(
            model=model,
            task=task,
            english_probe=probe_result,
            lengths=lengths,
            device=dev,
            eval_samples=eval_samples,
            batch_size=batch_size,
            mean_cache_samples=mean_cache_samples,
            seed=seed + 4,
        )

        # 4. Physics-native nonlinear monomial emergence probe
        p_len = int(probe_length) if probe_length is not None else int(max(lengths))
        monomial_probe = _probe_physics_monomial_emergence(
            model=model,
            task=task,
            device=dev,
            length=p_len,
            n_episodes=probe_n_episodes,
            batch_size=batch_size,
            d_x=d_x,
            nonlinear_target_fn=nonlinear_target_fn,
            seed=seed + 5,
        )
    finally:
        if was_training:
            model.train()

    return {
        "lengths": [int(L) for L in lengths],
        "n_heads_total": int(total_heads),
        "fraction_to_k": fraction_to_k,
        "english_sufficiency": english_sufficiency,
        "head_attribution": {
            "spearman_with_english_induction": float(spearman_ind),
            "spearman_with_english_prev_token": float(spearman_prev),
            "intact": intact_m,
            "ablate_all": ablate_all_m,
            "heads": sorted(head_records, key=lambda r: (-r["physics_attr"], r["layer"], r["head"])),
            "sufficiency_comparison": sufficiency_comparison,
        },
        "mlp_ablation": mlp_ablation,
        "monomial_probe": monomial_probe,
    }


# ---------------------------------------------------------------------------
# 4. Falcon-Mamba <-> Qwen Layer-by-Layer CKA & Bidirectional Split Sweep
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_mamba_qwen_split_sweep(
    mamba_model: nn.Module,
    qwen_model: nn.Module,
    task: Any,
    qwen_split: int = 4,
    mamba_splits: Sequence[int] = (2, 4, 6, 8, 10),
    cal_length: int = 16,
    test_length: int = 32,
    device: torch.device | str | None = None,
    n_cka_episodes: int = 128,
    n_cal: int = 256,
    n_test: int = 256,
    batch_size: int = 32,
    trivial_metric: float = 1.0,
) -> dict[str, Any]:
    """Layer-by-layer CKA alignment + bidirectional zero-shot stitching sweep between
    ``mamba_model`` and ``qwen_model`` at ``qwen_split``.

    1. Computes debiased linear CKA between every Mamba layer step ``1..n_mamba_layers``
       and Qwen at ``qwen_split``, selecting ``s_cka_star = argmax_{0 < s < n_mamba} CKA``.
    2. Sweeps ``mamba_splits`` union ``{s_cka_star}`` via ``evaluate_zero_shot_stitch``
       in BOTH directions (``Mamba->Qwen`` and ``Qwen->Mamba``) with ``bypass_first_half``,
       ``bypass_second_half``, and ``episode_shuffled`` controls.
    3. Identifies the best double-necessity cut and returns the full sweep table.
    """
    if device is None:
        try:
            dev = next(mamba_model.parameters()).device
        except StopIteration:
            dev = torch.device("cpu")
    else:
        dev = torch.device(device)

    n_mamba = len(mamba_model.backbone.layers)
    n_qwen = len(qwen_model.backbone.layers)
    if not (0 < int(qwen_split) < n_qwen):
        raise ValueError(f"qwen_split={qwen_split} must satisfy 0 < qwen_split < {n_qwen}")
    if n_mamba < 2:
        raise ValueError(f"mamba_model must have >= 2 layers, got {n_mamba}")

    task_id = task.name if hasattr(task, "name") else type(task).__name__
    was_train_m = mamba_model.training
    was_train_q = qwen_model.training
    mamba_model.eval()
    qwen_model.eval()

    try:
        # 1. Layer-by-layer debiased linear CKA between Mamba steps 1..n_mamba and Qwen at qwen_split
        mamba_steps = set(range(1, n_mamba + 1))
        qwen_steps = {int(qwen_split)}
        mamba_chunks: dict[int, list[Tensor]] = {st: [] for st in range(1, n_mamba + 1)}
        qwen_chunks: list[Tensor] = []

        n_cka_batches = max(1, math.ceil(n_cka_episodes / batch_size))
        for bi in range(n_cka_batches):
            cur_bs = min(batch_size, n_cka_episodes - bi * batch_size)
            if cur_bs <= 0:
                break
            b_seed = derive_seed(f"exp7_mamba_qwen_cka::{task_id}::{cal_length}::{bi}")
            batch = task.sample(batch_size=cur_bs, length=int(cal_length), seed=b_seed)
            T = int(batch.inputs.shape[1])
            sel_pos = _select_active_readout_positions(batch.mask).to(dev)
            batch_dev = TaskBatch(
                inputs=batch.inputs.to(dev),
                targets=batch.targets.to(dev),
                mask=batch.mask.to(dev),
                length=batch.length,
            )
            cap_m = _run_model_capture_layer_steps(mamba_model, batch_dev, mamba_steps)
            cap_q = _run_model_capture_layer_steps(qwen_model, batch_dev, qwen_steps)
            qwen_chunks.append(cap_q[int(qwen_split)][:, -T:, :].index_select(1, sel_pos).cpu().float())
            for st in range(1, n_mamba + 1):
                mamba_chunks[st].append(cap_m[st][:, -T:, :].index_select(1, sel_pos).cpu().float())

        H_q = torch.cat(qwen_chunks, dim=0).contiguous()
        q_raw = prepare_readout_matrix(H_q, pos_demeaned=False)
        q_pd = prepare_readout_matrix(H_q, pos_demeaned=True)

        cka_by_mamba_layer: dict[str, dict[str, float]] = {}
        for st in range(1, n_mamba + 1):
            H_m = torch.cat(mamba_chunks[st], dim=0).contiguous()
            cka_raw = debiased_linear_cka(prepare_readout_matrix(H_m, pos_demeaned=False), q_raw)
            cka_pd = debiased_linear_cka(prepare_readout_matrix(H_m, pos_demeaned=True), q_pd)
            cka_by_mamba_layer[str(st)] = {
                "step": int(st),
                "cka_raw": float(cka_raw),
                "cka_pos_demeaned": float(cka_pd),
            }

        valid_interior = list(range(1, n_mamba))
        s_cka_star = max(
            valid_interior,
            key=lambda s: (cka_by_mamba_layer[str(s)]["cka_pos_demeaned"], -s),
        )

        # 2. Bidirectional zero-shot stitching sweep over valid mamba_splits U {s_cka_star}
        sweep_splits = sorted(
            {int(s) for s in mamba_splits if 0 < int(s) < n_mamba} | {int(s_cka_star)}
        )

        def _check_double_necessity(dir_res: dict[str, Any]) -> dict[str, bool]:
            st_m = float(dir_res["stitched_metric"])
            ctrls = dir_res["controls"]
            beats_b1 = st_m < float(ctrls["bypass_first_half"]["metric"])
            beats_b2 = st_m < float(ctrls["bypass_second_half"]["metric"])
            beats_sh = st_m < float(ctrls["episode_shuffled"]["metric"])
            return {
                "beats_bypass_first_half": bool(beats_b1),
                "beats_bypass_second_half": bool(beats_b2),
                "beats_episode_shuffled": bool(beats_sh),
                "double_necessity": bool(beats_b1 and beats_b2 and beats_sh),
            }

        sweep_results: dict[str, dict[str, Any]] = {}
        for ms in sweep_splits:
            res = evaluate_zero_shot_stitch(
                model_a=mamba_model,
                model_b=qwen_model,
                split_a=int(ms),
                split_b=int(qwen_split),
                task=task,
                cal_length=int(cal_length),
                test_length=int(test_length),
                device=dev,
                n_cal=int(n_cal),
                n_test=int(n_test),
                batch_size=int(batch_size),
                trivial_metric=float(trivial_metric),
            )
            dn_mq = _check_double_necessity(res["a_to_b"])
            dn_qm = _check_double_necessity(res["b_to_a"])
            min_skill = min(
                float(res["a_to_b"]["normalized_skill"]),
                float(res["b_to_a"]["normalized_skill"]),
            )
            sweep_results[str(ms)] = {
                "mamba_split": int(ms),
                "qwen_split": int(qwen_split),
                "cka_pos_demeaned": float(cka_by_mamba_layer[str(ms)]["cka_pos_demeaned"]),
                "cka_raw": float(cka_by_mamba_layer[str(ms)]["cka_raw"]),
                "mamba_to_qwen": res["a_to_b"],
                "qwen_to_mamba": res["b_to_a"],
                "intact_mamba": float(res["intact_a"]),
                "intact_qwen": float(res["intact_b"]),
                "double_necessity_mamba_to_qwen": dn_mq,
                "double_necessity_qwen_to_mamba": dn_qm,
                "bidirectional_double_necessity": bool(
                    dn_mq["double_necessity"] and dn_qm["double_necessity"]
                ),
                "min_bidirectional_normalized_skill": float(min_skill),
            }

        best_ms = max(
            sweep_splits,
            key=lambda ms: (
                1 if sweep_results[str(ms)]["bidirectional_double_necessity"] else 0,
                sweep_results[str(ms)]["min_bidirectional_normalized_skill"],
                sweep_results[str(ms)]["cka_pos_demeaned"],
            ),
        )
        best_cut = {
            "mamba_split": int(best_ms),
            "qwen_split": int(qwen_split),
            "is_s_cka_star": bool(best_ms == s_cka_star),
            "bidirectional_double_necessity": bool(
                sweep_results[str(best_ms)]["bidirectional_double_necessity"]
            ),
            "min_bidirectional_normalized_skill": float(
                sweep_results[str(best_ms)]["min_bidirectional_normalized_skill"]
            ),
            "cka_pos_demeaned": float(sweep_results[str(best_ms)]["cka_pos_demeaned"]),
        }
    finally:
        if was_train_m:
            mamba_model.train()
        if was_train_q:
            qwen_model.train()

    return {
        "qwen_split": int(qwen_split),
        "n_mamba_layers": int(n_mamba),
        "n_qwen_layers": int(n_qwen),
        "cka_by_mamba_layer": cka_by_mamba_layer,
        "s_cka_star": int(s_cka_star),
        "sweep_splits": sweep_splits,
        "sweep_results": sweep_results,
        "best_cut": best_cut,
    }
