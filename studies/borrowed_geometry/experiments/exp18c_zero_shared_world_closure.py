#!/usr/bin/env python3
"""Pillar 3 (Exp 18C v2): Clean Zero-Shared-World 6-Way-Bypass Rigid O(d) & Active-Subspace O(r) x R_+
Isometry Closure + Cross-Task Gauge Transfer + Lag-1 Bypass Gate.

Fixes & upgrades over v1:
  1. FIXED topological split key bug: parses ``probe["heads"]`` (``layer``, ``prev_token``,
     ``induction``) — previously read empty ``per_layer`` and silently cut at ``split=2``!
     Also probes full ``TinyCompilerLM`` (with real token embeddings) for ``english_1000M``
     and ``proteins_1000M``, and uses exact verified ``L13|L14`` (``split_local=4``) for
     ``qwen25_7b`` ``L10..17``.
  2. Active-Subspace Rank-r Rigid O(r) x R_+ (``r in {32, 64, 128}``): fits top-r centered SVD
     bases ``(U_a, U_b)`` strictly on ``L_cal=16``, solves exact fp64 ``Q_r in O(r)`` + uniform
     scalar ``s_r`` (zero shear!), evaluates on ``L_test=64`` with ``n_perm=50`` Sattolo nulls.
  3. Cross-Task Rigid Gauge Transfer (``R_c1a -> C2`` and ``R_c2 -> C1a``): tests whether a
     rigid rotation calibrated strictly on ``C1a`` transfers zero-shot to ``C2`` (and vice versa).
  4. 6-Way Smith-et-al.-Proof Bypass Gate:
       (a) byp1_proc, (b) byp1_ridge, (c) byp2_proc, (d) byp2_ridge,
       (e) byp2_supervised_probe (s_mid -> y, 80/20 CV on L_cal=16 -> L_test=64),
       (f) byp_lag1 (exact linear lag-1 predictor x_{t-1} -> y_t fit on L_cal=16 -> L_test=64).
  5. Core-first scheduling (``--order core_first|nulls_first|core_only|nulls_only``) so core
     cross-kingdom results land immediately while nulls run cleanly in parallel / on Colab.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from studies.borrowed_geometry.experiments.exp17a_physics_closure import (
    _load_genesis_slice_or_lm,
    _resolve_device,
    _resolve_dtype,
)
from studies.borrowed_geometry.experiments.exp17l_thirdparty_protein_and_gauge import (
    PROGEN2_SPECS,
    FrozenProGenAttnSlice,
)
from studies.borrowed_geometry.lib.backbones import FrozenHFSlice
from studies.borrowed_geometry.lib.clean_adapter import (
    default_clean_schedule,
    fit_adapter_clean,
)
from studies.borrowed_geometry.lib.exp15a_feynman_procrustes import (
    build_feynman_v2_operator,
    build_row_shuffle_feynman_v2,
    fit_platos_key_procrustes_gauge,
)
from studies.borrowed_geometry.lib.exp16a_genesis import make_genesis_attn_slice
from studies.borrowed_geometry.lib.exp17_schema import (
    SCHEMA_VERSION,
    atomic_write_json,
    sample_true_derangement_perms,
)
from studies.borrowed_geometry.lib.exp17a_physics import (
    evaluate_airtight_stitch,
    is_valid_json,
    probe_heads_with_entropy,
    pull_dir_from_s3,
    strip_non_json,
    sync_dir_to_s3,
)
from studies.borrowed_geometry.lib.geometry import (
    _batch_task_error,
    _decode_from_backbone_exit,
    _run_model_capture_layer_steps,
    _run_second_half_and_readout,
    _split_backbone_halves,
)
from studies.borrowed_geometry.lib.tasks import (
    InContextLDSTask,
    InContextLinearRegressionTask,
    TaskBatch,
    derive_seed,
)
from studies.borrowed_geometry.lib.transfer import LinearTransferModel


CORE_NODES: tuple[str, ...] = (
    "feynman_v2",
    "english_1000M",
    "proteins_1000M",
    "progen2_large",
    "qwen25_7b",
)

NULL_DONORS: tuple[str, ...] = (
    "rowshuffle_feynman_v2",
    "pythia_410m_step0",
    "rowshuffle_progen2_large",
)

ZERO_SHARED_WORLD_NODE_SETS = (
    frozenset({"feynman_v2"}),
    frozenset({"proteins_1000M", "progen2_large"}),
    frozenset({"english_1000M", "qwen25_7b"}),
)

SUBSPACE_RANKS: tuple[int, ...] = (32, 64, 128)


def _is_zero_shared_world_pair(a: str, b: str) -> bool:
    for s in ZERO_SHARED_WORLD_NODE_SETS:
        if a in s and b in s:
            return False
    return True


def _cleanup_mem() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def find_topological_split_balanced(
    node_name: str,
    probe: dict[str, Any] | None,
    layer_indices: Sequence[int],
) -> dict[str, Any]:
    """Balanced topological cut maximizing ``(prev_h1/prev_tot) + (ind_h2/ind_tot)`` subject to:
      - ``len(half1) >= 2`` and ``len(half2) >= 3`` (for ``L >= 5``; else ``L // 2``)
      - ``ind_h1 / ind_tot <= 0.35`` (prevents donor pre-solving before the cut)
      - ``prev_h1 / prev_tot >= 0.40`` when achievable (prevents empty Half 1 / low ``byp1``!)

    Correctly parses ``probe["heads"]`` (the schema returned by ``probe_heads_with_entropy``)
    as well as ``probe["per_layer"]`` (unit-test fixture schema).
    """
    layers = [int(x) for x in layer_indices]
    L = len(layers)
    if node_name in ("feynman_v2", "rowshuffle_feynman_v2"):
        return {"split_local": 1, "method": "exact_feynman_L0_L1", "n_layers": L, "ind_h1_frac": 0.0, "prev_h1_frac": 1.0}
    if L < 5 or probe is None:
        sp = max(1, L // 2)
        return {"split_local": sp, "method": "midpoint_fallback", "n_layers": L, "ind_h1_frac": None, "prev_h1_frac": None}

    prev_by_l = [0.0] * L
    ind_by_l = [0.0] * L
    if isinstance(probe.get("heads"), list) and probe["heads"]:
        loc_of_g = {gL: li for li, gL in enumerate(layers)}
        for h in probe["heads"]:
            gL = int(h["layer"])
            if gL in loc_of_g:
                li = loc_of_g[gL]
                prev_by_l[li] = max(prev_by_l[li], float(h.get("prev_token", 0.0)))
                ind_by_l[li] = max(ind_by_l[li], float(h.get("induction", 0.0)))
    else:
        per_l = probe.get("per_layer") or probe.get("layers") or []
        for li, info in enumerate(per_l[:L]):
            if isinstance(info, dict):
                prev_by_l[li] = float(info.get("max_prev_score", info.get("prev_max", 0.0)))
                ind_by_l[li] = float(info.get("max_ind_score", info.get("ind_max", 0.0)))

    prev_tot = sum(prev_by_l)
    ind_tot = sum(ind_by_l)
    if prev_tot <= 1e-6 or ind_tot <= 1e-6:
        # Flat/uninformative probe -> balanced midpoint (NEVER split=2!)
        sp = max(2, L // 2)
        return {
            "split_local": int(sp),
            "method": "flat_probe_midpoint",
            "n_layers": int(L),
            "ind_h1_frac": None,
            "prev_h1_frac": None,
            "prev_by_l": prev_by_l,
            "ind_by_l": ind_by_l,
        }

    # Prefer cuts with >= 35% of slice in Half 1 (or prev_h1 >= 0.40) and ind_h1 <= 0.35
    best_sp = L // 2
    best_score = -1e9
    best_ind_frac = sum(ind_by_l[:best_sp]) / ind_tot
    best_prev_frac = sum(prev_by_l[:best_sp]) / prev_tot
    found_valid = False
    for sp in range(2, L - 2):  # guarantees len(half1) >= 2 and len(half2) >= 3
        ind_h1_frac = sum(ind_by_l[:sp]) / ind_tot
        prev_h1_frac = sum(prev_by_l[:sp]) / prev_tot
        if ind_h1_frac > 0.35:
            continue
        score = prev_h1_frac + (1.0 - ind_h1_frac)
        # Small tie-break toward balanced depth when scores are nearly identical
        score -= 0.02 * abs(sp - L / 2.0) / max(L, 1)
        if score > best_score:
            best_score = score
            best_sp = sp
            best_ind_frac = ind_h1_frac
            best_prev_frac = prev_h1_frac
            found_valid = True
    return {
        "split_local": int(best_sp),
        "method": "balanced_topological" if found_valid else "midpoint_cap_fallback",
        "n_layers": int(L),
        "ind_h1_frac": float(best_ind_frac),
        "prev_h1_frac": float(best_prev_frac),
        "prev_by_l": [round(x, 4) for x in prev_by_l],
        "ind_by_l": [round(x, 4) for x in ind_by_l],
    }


@torch.no_grad()
def _extract_donor_mid_states(
    src_model: LinearTransferModel,
    split_local: int,
    batch: TaskBatch,
    device: torch.device,
    batch_size: int = 32,
) -> Tensor:
    src_model.eval()
    outs: list[Tensor] = []
    n_tot = int(batch.inputs.shape[0])
    for s in range(0, n_tot, int(batch_size)):
        e = min(n_tot, s + int(batch_size))
        b_dev = TaskBatch(
            batch.inputs[s:e].to(device),
            batch.targets[s:e].to(device),
            batch.mask[s:e].to(device),
            batch.length,
        )
        cap = _run_model_capture_layer_steps(src_model, b_dev, {int(split_local)})
        outs.append(cap[int(split_local)].float().cpu())
    return torch.cat(outs, dim=0)


def _second_half_mask(mask: Tensor) -> Tensor:
    """Keep strictly the second half of masked target positions per episode (matching ``_batch_task_error``)."""
    m_bool = mask.bool()
    out = torch.zeros_like(m_bool)
    for bi in range(int(m_bool.shape[0])):
        idx = torch.nonzero(m_bool[bi], as_tuple=False).squeeze(-1)
        if idx.numel() > 0:
            half = max(1, int(idx.numel()) // 2)
            out[bi, idx[-half:]] = True
    return out


def _sample_unified_stitch_batches(
    task: Any,
    *,
    task_id: str,
    tag: str,
    length: int,
    n_tot: int,
    batch_size: int,
) -> list[TaskBatch]:
    """Sample the exact unified ``exp17a_stitch`` batches so ``O(d)``, ``O(r)``, ``Ridge``,
    ``byp1``, ``byp2``, ``byp2_supervised``, and ``byp_lag1`` evaluate on ONE shared test tensor.
    """
    batches: list[TaskBatch] = []
    for bi in range(max(1, math.ceil(int(n_tot) / int(batch_size)))):
        bs = min(int(batch_size), int(n_tot) - bi * int(batch_size))
        if bs <= 0:
            break
        batches.append(
            task.sample(bs, int(length), seed=derive_seed(f"exp17a_stitch::{task_id}::{tag}::{int(length)}::{bi}"))
        )
    return batches


def compute_byp2_supervised_probe_mse(
    src_model: LinearTransferModel,
    split_local: int,
    task: Any,
    *,
    cal_seed: int,
    test_seed: int,
    n_cal: int,
    n_test: int,
    l_cal: int,
    l_test: int,
    device: torch.device,
    test_batches: Sequence[TaskBatch] | None = None,
) -> dict[str, float]:
    """Direct supervised linear probe ``s_mid -> y`` with 80/20 CV alpha on ``L_cal=16``,
    evaluated strictly on second-half masked positions of held-out ``L_test=64``
    (matching ``_batch_task_error`` and using the unified stitch test tensor when provided).
    """
    b_cal = task.sample(int(n_cal), int(l_cal), seed=int(cal_seed))
    if test_batches is not None:
        b_tst = TaskBatch(
            inputs=torch.cat([b.inputs for b in test_batches], dim=0),
            targets=torch.cat([b.targets for b in test_batches], dim=0),
            mask=torch.cat([b.mask for b in test_batches], dim=0),
            length=int(l_test),
        )
    else:
        b_tst = task.sample(int(n_test), int(l_test), seed=int(test_seed))

    S_cal = _extract_donor_mid_states(src_model, split_local, b_cal, device).double()
    S_tst = _extract_donor_mid_states(src_model, split_local, b_tst, device).double()
    Y_cal, M_cal = b_cal.targets.double(), _second_half_mask(b_cal.mask)
    Y_tst, M_tst = b_tst.targets.double(), _second_half_mask(b_tst.mask)

    n_tr_ep = max(2, int(0.8 * int(n_cal)))
    X_tr, y_tr = S_cal[:n_tr_ep][M_cal[:n_tr_ep]], Y_cal[:n_tr_ep][M_cal[:n_tr_ep]]
    X_va, y_va = S_cal[n_tr_ep:][M_cal[n_tr_ep:]], Y_cal[n_tr_ep:][M_cal[n_tr_ep:]]
    X_te, y_te = S_tst[M_tst], Y_tst[M_tst]

    d = int(X_tr.shape[1])
    mu_x, mu_y = X_tr.mean(dim=0), y_tr.mean(dim=0)
    X_tr_c, y_tr_c = X_tr - mu_x, y_tr - mu_y
    XtX = X_tr_c.T @ X_tr_c
    XtY = X_tr_c.T @ y_tr_c
    tr_scale = float(torch.trace(XtX).item()) / max(d, 1)

    best_alpha, best_va_mse = 1.0, float("inf")
    for alpha in (1e-2, 1e-1, 1.0, 10.0, 100.0):
        A = XtX.clone()
        A.diagonal().add_(max(alpha * tr_scale / 10.0, 1e-6))
        W = torch.linalg.solve(A, XtY)
        b = mu_y - mu_x @ W
        va_mse = float((X_va @ W + b - y_va).pow(2).mean().item())
        if va_mse < best_va_mse:
            best_va_mse, best_alpha = va_mse, alpha

    X_all, y_all = S_cal[M_cal], Y_cal[M_cal]
    mu_xa, mu_ya = X_all.mean(dim=0), y_all.mean(dim=0)
    X_ac, y_ac = X_all - mu_xa, y_all - mu_ya
    A_all = X_ac.T @ X_ac
    tr_a = float(torch.trace(A_all).item()) / max(d, 1)
    A_all.diagonal().add_(max(best_alpha * tr_a / 10.0, 1e-6))
    W_all = torch.linalg.solve(A_all, X_ac.T @ y_ac)
    b_all = mu_ya - mu_xa @ W_all
    test_mse = float((X_te @ W_all + b_all - y_te).pow(2).mean().item())
    mse_zero = float(y_te.pow(2).mean().item())
    return {
        "byp2_supervised_mse": test_mse,
        "byp2_supervised_r2": float(1.0 - test_mse / max(mse_zero, 1e-12)),
        "byp2_supervised_mse_zero": mse_zero,
        "cv_alpha": float(best_alpha),
        "cv_val_mse": float(best_va_mse),
    }


def compute_byp_lag1_mse(
    task: Any,
    *,
    cal_seed: int,
    test_seed: int,
    n_cal: int,
    n_test: int,
    l_cal: int,
    l_test: int,
    test_batches: Sequence[TaskBatch] | None = None,
) -> dict[str, float]:
    """Direct lag-1 linear baseline ``[x_t, x_{t-1}] -> y_t`` fit on ``L_cal=16``,
    evaluated strictly on second-half masked positions of held-out ``L_test=64``.
    """
    b_cal = task.sample(int(n_cal), int(l_cal), seed=int(cal_seed))
    if test_batches is not None:
        b_tst = TaskBatch(
            inputs=torch.cat([b.inputs for b in test_batches], dim=0),
            targets=torch.cat([b.targets for b in test_batches], dim=0),
            mask=torch.cat([b.mask for b in test_batches], dim=0),
            length=int(l_test),
        )
    else:
        b_tst = task.sample(int(n_test), int(l_test), seed=int(test_seed))

    def _feat(b: TaskBatch) -> tuple[Tensor, Tensor]:
        x = b.inputs.double()  # [N, T, d_in]
        x_prev = torch.zeros_like(x)
        x_prev[:, 1:, :] = x[:, :-1, :]
        feats = torch.cat([x, x_prev], dim=-1)
        m = _second_half_mask(b.mask)
        return feats[m], b.targets.double()[m]

    X_cal, y_cal = _feat(b_cal)
    X_te, y_te = _feat(b_tst)
    mu_x, mu_y = X_cal.mean(dim=0), y_cal.mean(dim=0)
    Xc, yc = X_cal - mu_x, y_cal - mu_y
    A = Xc.T @ Xc
    A.diagonal().add_(1e-4)
    W = torch.linalg.solve(A, Xc.T @ yc)
    b = mu_y - mu_x @ W
    mse_lag1 = float((X_te @ W + b - y_te).pow(2).mean().item())
    mse_zero = float(y_te.pow(2).mean().item())
    return {
        "byp_lag1_mse": mse_lag1,
        "byp_lag1_r2": float(1.0 - mse_lag1 / max(mse_zero, 1e-12)),
    }


def _fit_rank_r_procrustes_map(
    X_cal: Tensor,
    Y_cal: Tensor,
    rank: int,
    *,
    U_x: Tensor | None = None,
    U_y: Tensor | None = None,
) -> dict[str, Any]:
    """Exact fp64 active-subspace rank-r rigid ``O(r) x R_+`` map (zero shear!):
    ``S_r = s_r * (U_y @ Q_r^T @ U_x^T)``, ``Q_r in O(r_eff)``.
    """
    Xd = X_cal.reshape(-1, X_cal.shape[-1]).double().cpu()
    Yd = Y_cal.reshape(-1, Y_cal.shape[-1]).double().cpu()
    mu_x, mu_y = Xd.mean(dim=0), Yd.mean(dim=0)
    Xc, Yc = Xd - mu_x, Yd - mu_y

    r_eff = min(int(rank), int(Xc.shape[0]), int(Xc.shape[1]), int(Yc.shape[1]))
    if U_x is None:
        _, _, Vhx = torch.linalg.svd(Xc, full_matrices=False)
        Ux = Vhx[:r_eff, :].T.contiguous()
    else:
        Ux = U_x[:, :r_eff].double().cpu()
    if U_y is None:
        _, _, Vhy = torch.linalg.svd(Yc, full_matrices=False)
        Uy = Vhy[:r_eff, :].T.contiguous()
    else:
        Uy = U_y[:, :r_eff].double().cpu()

    Cx = Xc @ Ux  # [N, r_eff]
    Cy = Yc @ Uy  # [N, r_eff]
    U_q, sig, Vh_q = torch.linalg.svd(Cx.T @ Cy, full_matrices=False)
    Q_r = U_q @ Vh_q  # [r_eff, r_eff] exact O(r_eff)
    R_emb = Ux @ Q_r @ Uy.T  # [d_x, d_y] exact rank-r partial isometry
    xr_fro_sq = float(((Xc @ R_emb).pow(2)).sum().item())
    s_r = float(sig.sum().item() / max(xr_fro_sq, 1e-12))
    W = s_r * R_emb
    b_d = mu_y - mu_x @ W
    return {
        "S": W.T.float().contiguous(),
        "b": b_d.float().contiguous(),
        "R_emb": R_emb,
        "Q_r": Q_r,
        "U_x": Ux,
        "U_y": Uy,
        "scale": s_r,
        "r_eff": r_eff,
    }


@torch.no_grad()
def evaluate_rank_r_and_cross_task(
    *,
    model_a: LinearTransferModel,
    model_b: LinearTransferModel,
    split_a: int,
    split_b: int,
    task: Any,
    task_name: str,
    device: torch.device,
    cal_length: int,
    test_length: int,
    n_cal: int,
    n_test: int,
    n_perm: int,
    batch_size: int,
    perm_seed: int,
    ranks: Sequence[int] = SUBSPACE_RANKS,
    cross_task_obj: Any | None = None,
    cross_model_a: LinearTransferModel | None = None,
    cross_model_b: LinearTransferModel | None = None,
) -> dict[str, Any]:
    """Evaluate active-subspace rank-r rigid ``O(r) x R_+`` (``r in {32, 64, 128}``) with
    ``n_perm=50`` Sattolo nulls in BOTH directions (``a_to_b`` & ``b_to_a``) PLUS optional
    cross-task transfer (fitting ``O(d)`` and ``O(r=64)`` on ``task`` and evaluating zero-shot
    on ``cross_task_obj``!).
    """
    dev = torch.device(device)
    loss_kind = str(getattr(task, "loss_kind", "mse"))
    task_id = getattr(task, "name", task_name)
    _, sec_a = _split_backbone_halves(model_a.backbone, split_a)
    _, sec_b = _split_backbone_halves(model_b.backbone, split_b)
    nla, nlb = len(model_a.backbone.layers), len(model_b.backbone.layers)

    def _collect(ma: LinearTransferModel, mb: LinearTransferModel, t_obj: Any, tid: str, tag: str, length: int, n_tot: int):
        za_m, zb_m = [], []
        batches = _sample_unified_stitch_batches(
            t_obj, task_id=tid, tag=tag, length=length, n_tot=n_tot, batch_size=batch_size
        )
        for b in batches:
            b_dev = TaskBatch(b.inputs.to(dev), b.targets.to(dev), b.mask.to(dev), b.length)
            ca = _run_model_capture_layer_steps(ma, b_dev, {split_a})
            cb = _run_model_capture_layer_steps(mb, b_dev, {split_b})
            za_m.append(ca[split_a].cpu())
            zb_m.append(cb[split_b].cpu())
        return torch.cat(za_m, 0), torch.cat(zb_m, 0), batches

    Za_cal, Zb_cal, _ = _collect(model_a, model_b, task, task_id, "cal", cal_length, n_cal)
    Za_te, Zb_te, te_batches = _collect(model_a, model_b, task, task_id, "test", test_length, n_test)

    # Precompute top-max_r SVD bases ONCE for Za_cal and Zb_cal!
    max_r = min(max(ranks), int(Za_cal.shape[-1]), int(Zb_cal.shape[-1]))
    Xa_c = Za_cal.reshape(-1, Za_cal.shape[-1]).double()
    Xa_c = Xa_c - Xa_c.mean(dim=0)
    _, _, Vha = torch.linalg.svd(Xa_c, full_matrices=False)
    Ua_max = Vha[:max_r, :].T.contiguous()

    Xb_c = Zb_cal.reshape(-1, Zb_cal.shape[-1]).double()
    Xb_c = Xb_c - Xb_c.mean(dim=0)
    _, _, Vhb = torch.linalg.svd(Xb_c, full_matrices=False)
    Ub_max = Vhb[:max_r, :].T.contiguous()

    perms_np = sample_true_derangement_perms(int(Za_cal.shape[0]), n_perm=n_perm, seed=perm_seed)
    perms = [torch.from_numpy(perms_np[i]).long() for i in range(n_perm)]

    # Compute empirical mse_zero on test batches
    err_zero, cnt_tot = 0.0, 0
    for b in te_batches:
        ez, cnt = _batch_task_error(torch.zeros_like(b.targets), b, loss_kind, task)
        err_zero += ez
        cnt_tot += cnt
    mse_zero = float(err_zero / max(cnt_tot, 1))

    def _eval_map(Z_src_te: Tensor, S: Tensor, b_vec: Tensor, dst_sec: nn.Module, dst_mod: LinearTransferModel, sp_d: int, batches: list[TaskBatch], t_obj: Any) -> float:
        S_d, b_d = S.to(dev), b_vec.to(dev)
        err_s, cnt_s, off = 0.0, 0, 0
        for b in batches:
            bs = int(b.inputs.shape[0])
            T_d = int(b.inputs.shape[1])
            hs = Z_src_te[off : off + bs].to(dev)
            off += bs
            hm = F.linear(hs.float(), S_d, b_d)
            hro = _run_second_half_and_readout(dst_sec, dst_mod, sp_d, hm, T_d)
            pred = _decode_from_backbone_exit(dst_mod, hro)
            e, c = _batch_task_error(pred, b, str(getattr(t_obj, "loss_kind", "mse")), t_obj)
            err_s += e
            cnt_s += c
        return float(err_s / max(cnt_s, 1))

    out: dict[str, Any] = {"mse_zero": mse_zero, "a_to_b": {}, "b_to_a": {}}
    ref_r = 64 if 64 in ranks else ranks[-1]
    saved_r64: dict[str, dict[str, Any]] = {}
    for dkey, Zs_c, Zd_c, Us_m, Ud_m, Zs_t, dst_sec, dst_mod, sp_d in (
        ("a_to_b", Za_cal, Zb_cal, Ua_max, Ub_max, Za_te, sec_b, model_b, split_b),
        ("b_to_a", Zb_cal, Za_cal, Ub_max, Ua_max, Zb_te, sec_a, model_a, split_a),
    ):
        for r in ranks:
            g = _fit_rank_r_procrustes_map(Zs_c, Zd_c, r, U_x=Us_m, U_y=Ud_m)
            if r == ref_r:
                saved_r64[dkey] = g
            st_mse = _eval_map(Zs_t, g["S"], g["b"], dst_sec, dst_mod, sp_d, te_batches, task)
            # Fast n_perm=50 Sattolo null inside exact O(r) (~0.2 ms per SVD!)
            p_mses = []
            for p in perms:
                gp = _fit_rank_r_procrustes_map(Zs_c.index_select(0, p), Zd_c, r, U_x=Us_m, U_y=Ud_m)
                p_mses.append(_eval_map(Zs_t, gp["S"], gp["b"], dst_sec, dst_mod, sp_d, te_batches, task))
            pm = np.asarray(p_mses, dtype=np.float64)
            p_p = float((1 + int(np.sum(pm <= st_mse))) / (len(p_mses) + 1))
            p_std = float(np.std(pm, ddof=1)) if len(p_mses) > 1 else 0.0
            p_z = float((np.mean(pm) - st_mse) / p_std) if p_std > 1e-6 else None
            out[dkey][f"O_r{r}"] = {
                "r_eff": int(g["r_eff"]),
                "stitched_mse": st_mse,
                "r2_task": float(1.0 - st_mse / max(mse_zero, 1e-12)),
                "perm_p": p_p,
                "perm_z": p_z,
                "perm_mean": float(np.mean(pm)),
            }

    # Optional Cross-Task Transfer: apply R fit strictly on `task` to `cross_task_obj`!
    if cross_task_obj is not None and cross_model_a is not None and cross_model_b is not None:
        ct_id = getattr(cross_task_obj, "name", "cross")
        Za_ct_cal, Zb_ct_cal, _ = _collect(cross_model_a, cross_model_b, cross_task_obj, ct_id, "cal", cal_length, n_cal)
        Za_ct_te, Zb_ct_te, ct_batches = _collect(cross_model_a, cross_model_b, cross_task_obj, ct_id, "test", test_length, n_test)
        _, csec_a = _split_backbone_halves(cross_model_a.backbone, split_a)
        _, csec_b = _split_backbone_halves(cross_model_b.backbone, split_b)
        ct_ez, ct_cnt = 0.0, 0
        for b in ct_batches:
            ez, c = _batch_task_error(torch.zeros_like(b.targets), b, str(getattr(cross_task_obj, "loss_kind", "mse")), cross_task_obj)
            ct_ez += ez
            ct_cnt += c
        ct_m0 = float(ct_ez / max(ct_cnt, 1))

        # Fit full O(d) on `task` calibration states (just 1 SVD per direction!)
        g_od_ab = fit_platos_key_procrustes_gauge(Za_cal.to(dev), Zb_cal.to(dev))
        g_od_ba = fit_platos_key_procrustes_gauge(Zb_cal.to(dev), Za_cal.to(dev))
        cross_res: dict[str, Any] = {"cross_mse_zero": ct_m0, "a_to_b": {}, "b_to_a": {}}
        for dkey, g_od, g_r64, Zs_ct_cal, Zd_ct_cal, Zs_ct_te, d_sec, d_mod, sp_d in (
            ("a_to_b", g_od_ab, saved_r64["a_to_b"], Za_ct_cal, Zb_ct_cal, Za_ct_te, csec_b, cross_model_b, split_b),
            ("b_to_a", g_od_ba, saved_r64["b_to_a"], Zb_ct_cal, Za_ct_cal, Zb_ct_te, csec_a, cross_model_a, split_a),
        ):
            # 1) Pure zero-shot (S, b) from source task
            mse_od_raw = _eval_map(Zs_ct_te, g_od["S"], g_od["b"], d_sec, d_mod, sp_d, ct_batches, cross_task_obj)
            mse_r64_raw = _eval_map(Zs_ct_te, g_r64["S"], g_r64["b"], d_sec, d_mod, sp_d, ct_batches, cross_task_obj)
            # 2) Frozen rotation R from source task + 1-scalar mean/scale recalibration on cross-task cal
            def _recal_fixed_R(R_d: Tensor) -> tuple[Tensor, Tensor]:
                X = Zs_ct_cal.reshape(-1, Zs_ct_cal.shape[-1]).double().cpu()
                Y = Zd_ct_cal.reshape(-1, Zd_ct_cal.shape[-1]).double().cpu()
                mx, my = X.mean(dim=0), Y.mean(dim=0)
                Xc, Yc = X - mx, Y - my
                XR = Xc @ R_d.double().cpu()
                s = float((XR * Yc).sum().item() / max(float((XR * XR).sum().item()), 1e-12))
                W = s * R_d.double().cpu()
                return W.T.float().contiguous(), (my - mx @ W).float().contiguous()

            S_od_rc, b_od_rc = _recal_fixed_R(g_od["R"])
            S_r64_rc, b_r64_rc = _recal_fixed_R(g_r64["R_emb"])
            mse_od_rc = _eval_map(Zs_ct_te, S_od_rc, b_od_rc, d_sec, d_mod, sp_d, ct_batches, cross_task_obj)
            mse_r64_rc = _eval_map(Zs_ct_te, S_r64_rc, b_r64_rc, d_sec, d_mod, sp_d, ct_batches, cross_task_obj)
            cross_res[dkey] = {
                "O_d_raw_mse": mse_od_raw,
                "O_d_raw_r2": float(1.0 - mse_od_raw / max(ct_m0, 1e-12)),
                "O_d_fixedR_recal_mse": mse_od_rc,
                "O_d_fixedR_recal_r2": float(1.0 - mse_od_rc / max(ct_m0, 1e-12)),
                "O_r64_raw_mse": mse_r64_raw,
                "O_r64_raw_r2": float(1.0 - mse_r64_raw / max(ct_m0, 1e-12)),
                "O_r64_fixedR_recal_mse": mse_r64_rc,
                "O_r64_fixedR_recal_r2": float(1.0 - mse_r64_rc / max(ct_m0, 1e-12)),
            }
        out["cross_task"] = cross_res
    return out


def _load_closure_node(
    name: str,
    *,
    ckpt_dir: Path,
    s3_ckpt_prefix: str,
    compute_dtype: torch.dtype,
    device: torch.device,
    dry: bool,
) -> tuple[nn.Module, dict[str, Any]]:
    if name == "feynman_v2":
        sl = build_feynman_v2_operator(
            d_model=64 if dry else 256, n_layers=4, n_heads=8, head_dim=8 if dry else 32, compute_dtype=compute_dtype
        ).to(device).eval()
        sp = find_topological_split_balanced(name, None, list(range(4)))
        return sl, sp
    if name == "rowshuffle_feynman_v2":
        op0 = build_feynman_v2_operator(
            d_model=64 if dry else 256, n_layers=4, n_heads=8, head_dim=8 if dry else 32, compute_dtype=compute_dtype
        )
        sl = build_row_shuffle_feynman_v2(op0, seed=43).to(device).eval()
        sp = find_topological_split_balanced(name, None, list(range(4)))
        return sl, sp
    if name in ("english_1000M", "proteins_1000M"):
        u_s = name.split("_")[0]
        u_s3_prefix = f"{s3_ckpt_prefix.rstrip('/')}/exp16a_{u_s}/out/checkpoints"
        # Probe full TinyCompilerLM (with real token embeddings!) BEFORE slicing!
        lm = _load_genesis_slice_or_lm(
            u_s, 1000, ckpt_dir=ckpt_dir, s3_ckpt_prefix=u_s3_prefix,
            compute_dtype=compute_dtype, device=device, dry=dry, return_lm=True,
        )
        pr = probe_heads_with_entropy(lm, device=device, batch_size=4 if dry else 16, repeat_len=8 if dry else 24)
        sl = make_genesis_attn_slice(lm, start=0, end=len(lm.layers), mode="pretrained", compute_dtype=compute_dtype).to(device).eval()
        del lm
        _cleanup_mem()
        sp = find_topological_split_balanced(name, pr, sl.layer_indices)
        return sl, sp
    if name in ("progen2_large", "rowshuffle_progen2_large"):
        mode = "row_shuffle" if name.startswith("rowshuffle") else "pretrained"
        if dry:
            sl = FrozenProGenAttnSlice.build_synthetic_dry(
                n_layer=4, embed_dim=48, n_head=4, rotary_dim=4, seed=17109, mode=mode, beta=2.0, device=device
            ).to(device=device, dtype=compute_dtype)
            sl.compute_dtype = compute_dtype
        else:
            sl = FrozenProGenAttnSlice.from_pretrained_safetensors(
                str(PROGEN2_SPECS["progen2_large"]["repo"]),
                start=19, end=26, compute_dtype=compute_dtype, mode=mode, beta=2.0, device=device,
            )
        sp = {"split_local": max(1, len(sl.layers) // 2), "method": "progen2_balanced_midpoint", "n_layers": len(sl.layers), "ind_h1_frac": None, "prev_h1_frac": None}
        return sl, sp
    if name == "qwen25_7b":
        if dry:
            from transformers import Qwen2Config, Qwen2ForCausalLM
            cfg = Qwen2Config(vocab_size=64, hidden_size=48, intermediate_size=96, num_hidden_layers=6, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256)
            torch.manual_seed(17801)
            sl = FrozenHFSlice.from_hf_model(Qwen2ForCausalLM(cfg).eval(), 0, 5, compute_dtype=compute_dtype, zero_mlp=True).to(device).eval()
            sp = {"split_local": 3, "method": "dry_midpoint", "n_layers": 6, "ind_h1_frac": None, "prev_h1_frac": None}
        else:
            sl = FrozenHFSlice.from_pretrained_selective(
                "Qwen/Qwen2.5-7B", start=10, end=17, compute_dtype=compute_dtype, mode="pretrained", zero_mlp=True, device=device
            ).eval()
            # Verified from exp2_full qwen_english_probe.json: #1 PrevToken L13H13 | #1 Induction L14H6/H0/H2/H4 -> exact 4+4 cut!
            sp = {"split_local": 4, "method": "verified_qwen25_L13_L14_cut", "n_layers": 8, "ind_h1_frac": 0.0, "prev_h1_frac": 1.0}
        return sl, sp
    if name == "pythia_410m_step0":
        if dry:
            from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
            cfg = GPTNeoXConfig(vocab_size=64, hidden_size=48, intermediate_size=96, num_hidden_layers=6, num_attention_heads=4, max_position_embeddings=256)
            torch.manual_seed(17802)
            sl = FrozenHFSlice.from_hf_model(GPTNeoXForCausalLM(cfg).eval(), 0, 5, compute_dtype=compute_dtype, zero_mlp=True).to(device).eval()
        else:
            from transformers import AutoModel
            hm = AutoModel.from_pretrained(
                "EleutherAI/pythia-410m-deduped", revision="step0", use_safetensors=True, low_cpu_mem_usage=True, dtype=compute_dtype
            ).eval()
            sl = FrozenHFSlice.from_hf_model(hm, 4, 11, compute_dtype=compute_dtype, zero_mlp=True).to(device).eval()
            del hm
            _cleanup_mem()
        sp = {"split_local": max(1, len(sl.layers) // 2), "method": "null_step0_midpoint", "n_layers": len(sl.layers), "ind_h1_frac": None, "prev_h1_frac": None}
        return sl, sp
    raise ValueError(f"Unknown closure node: {name!r}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Exp 18C v2: Zero-Shared-World 6-Way-Bypass O(d) & O(r) Closure + Cross-Task Transfer.")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--ckpt-dir", type=Path, default=Path("/tmp/exp18c_ckpts"))
    p.add_argument("--s3-ckpt-prefix", type=str, default="s3://pg-lineage-769063704696/results")
    p.add_argument("--nodes", type=str, default=",".join(CORE_NODES))
    p.add_argument("--null-donors", type=str, default=",".join(NULL_DONORS))
    p.add_argument("--tasks", type=str, default="c1a,c2")
    p.add_argument("--seeds", type=str, default="42,101,202")
    p.add_argument("--order", type=str, default="core_first", choices=("core_first", "nulls_first", "core_only", "nulls_only"))
    p.add_argument("--train-steps", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--n-perm", type=int, default=50)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--dtype", type=str, default="bfloat16")
    p.add_argument("--s3-sync-prefix", type=str, default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    t0 = time.time()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    items_dir = out_dir / "items"
    items_dir.mkdir(parents=True, exist_ok=True)

    if args.resume and args.s3_sync_prefix:
        pull_dir_from_s3(args.s3_sync_prefix, out_dir)

    device = _resolve_device(args.device)
    compute_dtype = _resolve_dtype(args.dtype, device, args.dry)
    nodes = [x.strip() for x in args.nodes.split(",") if x.strip()]
    null_donors = [] if args.order == "core_only" else [x.strip() for x in args.null_donors.split(",") if x.strip()]
    task_names = [x.strip() for x in args.tasks.split(",") if x.strip()]
    seeds = [42] if args.dry else [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    n_perm = 4 if args.dry else int(args.n_perm)
    n_cal = 16 if args.dry else 256
    n_test = 16 if args.dry else 256
    l_cal = 16
    l_test = 32 if args.dry else 64
    ranks = (8, 16) if args.dry else SUBSPACE_RANKS

    tasks_map = {
        "c1a": InContextLinearRegressionTask(d=4 if args.dry else 8, noise_std=0.1),
        "c2": InContextLDSTask(d=2 if args.dry else 4, rho=0.98),
    }

    # 1. Load all needed nodes & determine exact balanced topological cuts ONCE
    slices: dict[str, nn.Module] = {}
    splits: dict[str, dict[str, Any]] = {}
    all_node_names = list(dict.fromkeys(nodes + null_donors))
    for nm in all_node_names:
        print(f"[Exp18C-v2] Loading node {nm} ...", flush=True)
        sl, sp = _load_closure_node(
            nm, ckpt_dir=args.ckpt_dir, s3_ckpt_prefix=args.s3_ckpt_prefix,
            compute_dtype=compute_dtype, device=device, dry=args.dry,
        )
        slices[nm] = sl
        splits[nm] = sp
        print(f"  [{nm}] split={sp}", flush=True)
    atomic_write_json(out_dir / "splits.json", strip_non_json(splits))

    # Precompute unified test batches & lag-1 linear bypass baseline ONCE per task (P0-05 unified tensor!)
    eval_bs = 4 if args.dry else int(args.batch_size)
    unified_test_batches: dict[str, list[TaskBatch]] = {}
    lag1_by_task: dict[str, dict[str, float]] = {}
    for tk in task_names:
        tid = getattr(tasks_map[tk], "name", tk)
        unified_test_batches[tk] = _sample_unified_stitch_batches(
            tasks_map[tk], task_id=tid, tag="test", length=l_test, n_tot=n_test, batch_size=eval_bs
        )
        lag1_by_task[tk] = compute_byp_lag1_mse(
            tasks_map[tk],
            cal_seed=18301 if tk == "c1a" else 18311,
            test_seed=18321 if tk == "c1a" else 18331,
            n_cal=n_cal, n_test=n_test, l_cal=l_cal, l_test=l_test,
            test_batches=unified_test_batches[tk],
        )
        print(f"[Exp18C-v2] byp_lag1 ({tk}, unified 2nd-half): mse={lag1_by_task[tk]['byp_lag1_mse']:.4f} R2={lag1_by_task[tk]['byp_lag1_r2']:+.3f}", flush=True)

    # 2. Fit clean deterministic adapters per (node, task, seed) via fit_adapter_clean
    adapters: dict[tuple[str, str, int], LinearTransferModel] = {}
    parent_fits: dict[str, Any] = {}
    for tk in task_names:
        task_obj = tasks_map[tk]
        for nm in all_node_names:
            for sd in seeds:
                cands = default_clean_schedule(
                    base_steps=4 if args.dry else int(args.train_steps),
                    base_seed=int(sd),
                    primary_lr=3e-3,
                    alt_lrs=(1e-2, 1e-3),
                )
                mod, fit_meta = fit_adapter_clean(
                    backbone=slices[nm],
                    task=task_obj,
                    device=device,
                    candidates=cands,
                    batch_size=4 if args.dry else int(args.batch_size),
                    train_min_len=16,
                    train_max_len=16,
                    eval_lengths=(16, l_test),
                    val_samples_per_length=16 if args.dry else 256,
                    test_samples_per_length=16 if args.dry else 512,
                    val_tag=f"exp18c_{tk}_val_v1",
                    test_tag=f"exp18c_{tk}_test_v1",
                    pre_readout_rmsnorm=False,
                    use_rms_matcher=True,
                    rms_init=1.0,
                    weight_decay=0.01,
                    dry=args.dry,
                )
                adapters[(nm, tk, sd)] = mod.eval()
                parent_fits[f"{nm}__{tk}__s{sd}"] = {
                    "primary_fixed_test": float(fit_meta["primary_fixed_test_max_len"]),
                    "val_selected_test": float(fit_meta["val_selected_test_max_len"]),
                    "selected_lr": float(fit_meta["selected_lr"]),
                }
                print(
                    f"  [Parent {nm:24s} {tk} s={sd}] primary={fit_meta['primary_fixed_test_max_len']:.4f} "
                    f"val_sel={fit_meta['val_selected_test_max_len']:.4f}",
                    flush=True,
                )
    atomic_write_json(out_dir / f"parent_fits_s{'_'.join(map(str, seeds))}.json", strip_non_json(parent_fits))
    sync_dir_to_s3(out_dir, args.s3_sync_prefix)

    # Precompute 5th bypass (direct supervised probe s_mid -> y) once per (donor, task, seed)
    sup_byp2_cache: dict[tuple[str, str, int], dict[str, float]] = {}

    def _get_sup_byp2(src_nm: str, tk: str, sd: int) -> dict[str, float]:
        key = (src_nm, tk, int(sd))
        if key not in sup_byp2_cache:
            sup_byp2_cache[key] = compute_byp2_supervised_probe_mse(
                adapters[(src_nm, tk, sd)],
                int(splits[src_nm]["split_local"]),
                tasks_map[tk],
                cal_seed=int(sd) * 1000 + (701 if tk == "c1a" else 733),
                test_seed=int(sd) * 1000 + (907 if tk == "c1a" else 941),
                n_cal=n_cal, n_test=n_test, l_cal=l_cal, l_test=l_test, device=device,
                test_batches=unified_test_batches[tk],
            )
        return sup_byp2_cache[key]

    def _pack_directed_rec(
        src_nm: str, dst_nm: str, tk: str, sd: int, is_null_pair: bool,
        dir_dict: Mapping[str, Any], sup_byp2: Mapping[str, float],
        sub_dir: Mapping[str, Any], cross_dir: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        iid = f"{'null_' if is_null_pair else ''}{src_nm}__to__{dst_nm}__{tk}__s{sd}"
        ab_p = dir_dict["procrustes"]
        ab_r = dir_dict["ridge"]
        st_p = float(ab_p["stitched_mse"])
        st_r = float(ab_r["stitched_mse"])
        b1_p, b2_p = float(ab_p["byp1_mse"]), float(ab_p["byp2_mse"])
        b1_r, b2_r = float(ab_r["byp1_mse"]), float(ab_r["byp2_mse"])
        b2_sup = float(sup_byp2["byp2_supervised_mse"])
        b_lag1 = float(lag1_by_task[tk]["byp_lag1_mse"])
        min_all5 = min(b1_p, b2_p, b1_r, b2_r, b2_sup)
        min_all6 = min(min_all5, b_lag1)
        r2_src = float(ab_p["r2_intact_src"])
        r2_dst = float(ab_p["r2_intact_dst"])
        r2_p = float(ab_p["r2_task"])
        r2_r = float(ab_r["r2_task"])

        # Pre-registered fixed O(r) primary rank (no test-set min leakage! P0-05)
        fixed_r_key = "O_r64" if "O_r64" in sub_dir else sorted(sub_dir.keys())[-1]
        best_r_key = fixed_r_key
        best_r_mse = float(sub_dir[best_r_key]["stitched_mse"])
        best_r_r2 = float(sub_dir[best_r_key]["r2_task"])

        rec = {
            "schema_version": SCHEMA_VERSION,
            "item_id": iid,
            "src": src_nm,
            "dst": dst_nm,
            "task": tk,
            "seed": int(sd),
            "is_null_pair": bool(is_null_pair),
            "is_zero_shared_world": bool((not is_null_pair) and _is_zero_shared_world_pair(src_nm, dst_nm)),
            "split_src": int(splits[src_nm]["split_local"]),
            "split_dst": int(splits[dst_nm]["split_local"]),
            "intact_src_mse": float(ab_p["intact_src_mse"]),
            "intact_dst_mse": float(ab_p["intact_dst_mse"]),
            "intact_src_r2": r2_src,
            "intact_dst_r2": r2_dst,
            "byp_lag1_mse": b_lag1,
            "procrustes": {
                "stitched_mse": st_p,
                "r2_task": r2_p,
                "perm_p": float(ab_p["perm_p"]),
                "perm_z": None if ab_p["perm_z"] is None else float(ab_p["perm_z"]),
                "byp1_proc": b1_p,
                "byp2_proc": b2_p,
                "byp1_ridge": b1_r,
                "byp2_ridge": b2_r,
                "byp2_supervised": b2_sup,
                "byp_lag1": b_lag1,
                "min_all5_bypass": min_all5,
                "min_all6_bypass": min_all6,
                "strict_5way_margin": float(min_all5 - st_p),
                "strict_6way_margin": float(min_all6 - st_p),
            },
            "subspace_O_r": dict(sub_dir),
            "subspace_best": {
                "best_key": best_r_key,
                "stitched_mse": best_r_mse,
                "r2_task": best_r_r2,
                "perm_p": float(sub_dir[best_r_key]["perm_p"]),
                "strict_6way_margin": float(min_all6 - best_r_mse),
            },
            "cross_task_transfer": None if cross_dir is None else dict(cross_dir),
            "ridge": {
                "stitched_mse": st_r,
                "r2_task": r2_r,
                "perm_p": float(ab_r["perm_p"]),
                "perm_z": None if ab_r["perm_z"] is None else float(ab_r["perm_z"]),
                "strict_5way_margin": float(min_all5 - st_r),
                "strict_6way_margin": float(min_all6 - st_r),
            },
            "byp2_supervised_detail": dict(sup_byp2),
        }
        atomic_write_json(items_dir / f"{iid}.json", strip_non_json(rec))
        sync_dir_to_s3(out_dir, args.s3_sync_prefix)
        ct_str = ""
        if cross_dir is not None:
            ct_str = f" | xtask_rc={cross_dir['O_d_fixedR_recal_r2']:+.2f}/r64={cross_dir['O_r64_fixedR_recal_r2']:+.2f}"
        print(
            f"  [{iid:52s}] O(d)={st_p:.4f}({r2_p:+.2f}) {best_r_key}={best_r_mse:.4f}({best_r_r2:+.2f}) "
            f"min6Byp={min_all6:.4f} (b1={min(b1_p,b1_r):.3f},b2={min(b2_p,b2_r,b2_sup):.3f},lag1={b_lag1:.3f}) "
            f"m6={min_all6-st_p:+.3f} | R={st_r:.4f}{ct_str}",
            flush=True,
        )
        return rec

    def _run_pair_bidirectional(a_nm: str, b_nm: str, tk: str, sd: int, is_null_a: bool) -> list[dict[str, Any]]:
        iid_ab = f"{'null_' if is_null_a else ''}{a_nm}__to__{b_nm}__{tk}__s{sd}"
        iid_ba = f"{b_nm}__to__{a_nm}__{tk}__s{sd}"
        p_ab = items_dir / f"{iid_ab}.json"
        p_ba = items_dir / f"{iid_ba}.json"
        if args.resume and is_valid_json(p_ab) and (is_null_a or is_valid_json(p_ba)):
            out = [json.loads(p_ab.read_text(encoding="utf-8"))]
            if not is_null_a:
                out.append(json.loads(p_ba.read_text(encoding="utf-8")))
            return out

        st = evaluate_airtight_stitch(
            model_a=adapters[(a_nm, tk, sd)],
            model_b=adapters[(b_nm, tk, sd)],
            task=tasks_map[tk],
            split_a=int(splits[a_nm]["split_local"]),
            split_b=int(splits[b_nm]["split_local"]),
            cal_length=l_cal,
            test_length=l_test,
            n_cal=n_cal,
            n_test=n_test,
            n_perm=n_perm,
            device=device,
            batch_size=4 if args.dry else int(args.batch_size),
            perm_seed=int(sd) * 1000 + (17 if tk == "c1a" else 31),
        )
        other_tk = "c2" if tk == "c1a" else "c1a"
        do_cross = (not is_null_a) and (other_tk in task_names) and ((a_nm, other_tk, sd) in adapters)
        sub = evaluate_rank_r_and_cross_task(
            model_a=adapters[(a_nm, tk, sd)],
            model_b=adapters[(b_nm, tk, sd)],
            split_a=int(splits[a_nm]["split_local"]),
            split_b=int(splits[b_nm]["split_local"]),
            task=tasks_map[tk],
            task_name=tk,
            device=device,
            cal_length=l_cal,
            test_length=l_test,
            n_cal=n_cal,
            n_test=n_test,
            n_perm=n_perm,
            batch_size=4 if args.dry else int(args.batch_size),
            perm_seed=int(sd) * 1000 + (17 if tk == "c1a" else 31),
            ranks=ranks,
            cross_task_obj=tasks_map[other_tk] if do_cross else None,
            cross_model_a=adapters[(a_nm, other_tk, sd)] if do_cross else None,
            cross_model_b=adapters[(b_nm, other_tk, sd)] if do_cross else None,
        )
        ct = sub.get("cross_task")
        recs = [
            _pack_directed_rec(
                a_nm, b_nm, tk, sd, is_null_a, st["a_to_b"], _get_sup_byp2(a_nm, tk, sd),
                sub["a_to_b"], None if ct is None else ct["a_to_b"],
            )
        ]
        if not is_null_a:
            recs.append(
                _pack_directed_rec(
                    b_nm, a_nm, tk, sd, False, st["b_to_a"], _get_sup_byp2(b_nm, tk, sd),
                    sub["b_to_a"], None if ct is None else ct["b_to_a"],
                )
            )
        return recs

    def _run_core() -> list[dict[str, Any]]:
        res: list[dict[str, Any]] = []
        for tk in task_names:
            for i in range(len(nodes)):
                for j in range(i + 1, len(nodes)):
                    for sd in seeds:
                        res.extend(_run_pair_bidirectional(nodes[i], nodes[j], tk, sd, is_null_a=False))
        return res

    def _run_nulls() -> list[dict[str, Any]]:
        res: list[dict[str, Any]] = []
        for tk in task_names:
            for dst_nm in nodes:
                for null_nm in null_donors:
                    for sd in seeds:
                        res.append(_run_pair_bidirectional(null_nm, dst_nm, tk, sd, is_null_a=True)[0])
        return res

    core_recs: list[dict[str, Any]] = []
    null_recs: list[dict[str, Any]] = []
    if args.order == "core_only":
        core_recs = _run_core()
    elif args.order == "nulls_only":
        null_recs = _run_nulls()
    elif args.order == "core_first":
        core_recs = _run_core()
        null_recs = _run_nulls()
    else:
        null_recs = _run_nulls()
        core_recs = _run_core()

    # Compute null ceilings from all null records present
    null_r2_max_od: dict[tuple[str, str], float] = {}
    null_r2_max_or: dict[tuple[str, str], float] = {}
    for tk in task_names:
        for dst_nm in nodes:
            nr = [x for x in null_recs if x["dst"] == dst_nm and x["task"] == tk]
            null_r2_max_od[(dst_nm, tk)] = float(max([x["procrustes"]["r2_task"] for x in nr])) if nr else 0.0
            null_r2_max_or[(dst_nm, tk)] = float(max([x["subspace_best"]["r2_task"] for x in nr])) if nr else 0.0

    def _grade(rec: dict[str, Any], require_src_viable: bool = True) -> tuple[bool, bool, bool]:
        dst_k = (rec["dst"], rec["task"])
        nmax_od = null_r2_max_od.get(dst_k, 0.0)
        nmax_or = null_r2_max_or.get(dst_k, 0.0)
        p = rec["procrustes"]
        sb = rec["subspace_best"]
        r = rec["ridge"]
        parents_ok = (rec["intact_dst_r2"] >= 0.50) and ((not require_src_viable) or (rec["intact_src_r2"] >= 0.50))
        p_pass = bool(
            parents_ok
            and p["strict_6way_margin"] >= 0.10
            and p["r2_task"] >= max(0.45, nmax_od + 0.35)
            and p["perm_p"] <= (1.0 / float(n_perm + 1) + 1e-6)
        )
        or_pass = bool(
            parents_ok
            and sb["strict_6way_margin"] >= 0.10
            and sb["r2_task"] >= max(0.45, nmax_or + 0.35)
            and sb["perm_p"] <= (1.0 / float(n_perm + 1) + 1e-6)
        )
        r_pass = bool(
            parents_ok
            and r["strict_6way_margin"] >= 0.10
            and r["r2_task"] >= 0.25
            and r["perm_p"] <= (1.0 / float(n_perm + 1) + 1e-6)
        )
        return p_pass, or_pass, r_pass

    null_od_fp, null_or_fp, null_r_fp = 0, 0, 0
    for nr in null_recs:
        p_fp, or_fp, r_fp = _grade(nr, require_src_viable=False)
        nr["procrustes_false_pass"] = p_fp
        nr["subspace_O_r_false_pass"] = or_fp
        nr["ridge_false_pass"] = r_fp
        null_od_fp += int(p_fp)
        null_or_fp += int(or_fp)
        null_r_fp += int(r_fp)

    pair_summary: dict[str, Any] = {}
    zsw_viable = zsw_pass_od = zsw_pass_or = 0
    for tk in task_names:
        for src_nm in nodes:
            for dst_nm in nodes:
                if src_nm == dst_nm:
                    continue
                sub = [c for c in core_recs if c["src"] == src_nm and c["dst"] == dst_nm and c["task"] == tk]
                if not sub:
                    continue
                grades = [_grade(c, require_src_viable=True) for c in sub]
                mean_src_r2 = float(statistics.mean([c["intact_src_r2"] for c in sub]))
                mean_dst_r2 = float(statistics.mean([c["intact_dst_r2"] for c in sub]))
                viable = (mean_src_r2 >= 0.50 and mean_dst_r2 >= 0.50)
                od_ok = bool(viable and all(g[0] for g in grades))
                or_ok = bool(viable and all(g[1] for g in grades))
                pk = f"{src_nm}__to__{dst_nm}__{tk}"
                pair_summary[pk] = {
                    "src": src_nm, "dst": dst_nm, "task": tk,
                    "is_zero_shared_world": _is_zero_shared_world_pair(src_nm, dst_nm),
                    "n_seeds": len(sub),
                    "parents_viable": viable,
                    "mean_src_r2": mean_src_r2,
                    "mean_dst_r2": mean_dst_r2,
                    "null_r2_ceiling_od": null_r2_max_od.get((dst_nm, tk), 0.0),
                    "null_r2_ceiling_or": null_r2_max_or.get((dst_nm, tk), 0.0),
                    "st_P_mean": float(statistics.mean([c["procrustes"]["stitched_mse"] for c in sub])),
                    "r2_P_mean": float(statistics.mean([c["procrustes"]["r2_task"] for c in sub])),
                    "st_Or_mean": float(statistics.mean([c["subspace_best"]["stitched_mse"] for c in sub])),
                    "r2_Or_mean": float(statistics.mean([c["subspace_best"]["r2_task"] for c in sub])),
                    "min_all6_bypass_mean": float(statistics.mean([c["procrustes"]["min_all6_bypass"] for c in sub])),
                    "byp2_sup_mean": float(statistics.mean([c["procrustes"]["byp2_supervised"] for c in sub])),
                    "byp_lag1_mse": float(lag1_by_task[tk]["byp_lag1_mse"]),
                    "strict_6way_margin_od": float(statistics.mean([c["procrustes"]["strict_6way_margin"] for c in sub])),
                    "strict_6way_margin_or": float(statistics.mean([c["subspace_best"]["strict_6way_margin"] for c in sub])),
                    "n_seeds_pass_od": int(sum(g[0] for g in grades)),
                    "n_seeds_pass_or": int(sum(g[1] for g in grades)),
                    "strict_pass_od": od_ok,
                    "strict_pass_or": or_ok,
                }
                if _is_zero_shared_world_pair(src_nm, dst_nm) and viable:
                    zsw_viable += 1
                    zsw_pass_od += int(od_ok)
                    zsw_pass_or += int(or_ok)

    zsw_rate_od = float(zsw_pass_od / max(zsw_viable, 1))
    zsw_rate_or = float(zsw_pass_or / max(zsw_viable, 1))
    if len(null_recs) == 0:
        verdict = "INCOMPLETE_NO_NULLS"
    else:
        verdict = (
            "PASS_OD"
            if (zsw_viable > 0 and zsw_rate_od >= 0.80 and null_od_fp == 0)
            else ("PASS_OR" if (zsw_viable > 0 and zsw_rate_or >= 0.80 and null_or_fp == 0) else ("PARTIAL" if max(zsw_rate_od, zsw_rate_or) >= 0.50 else "KILL"))
        )

    summary = {
        "schema_version": SCHEMA_VERSION,
        "experiment": "exp18c_v2_zero_shared_world_closure",
        "order": args.order,
        "verdict": verdict,
        "nodes": nodes,
        "null_donors": null_donors,
        "tasks": task_names,
        "seeds": seeds,
        "lag1_by_task": lag1_by_task,
        "zero_shared_world_viable_pairs": zsw_viable,
        "zero_shared_world_strict_passes_od": zsw_pass_od,
        "zero_shared_world_strict_passes_or": zsw_pass_or,
        "zero_shared_world_pass_rate_od": zsw_rate_od,
        "zero_shared_world_pass_rate_or": zsw_rate_or,
        "null_od_false_passes": null_od_fp,
        "null_or_false_passes": null_or_fp,
        "null_ridge_false_passes": null_r_fp,
        "null_total_evals": len(null_recs),
        "splits": splits,
        "pairs": pair_summary,
        "elapsed_sec": float(time.time() - t0),
    }
    atomic_write_json(out_dir / f"summary_{args.order}_s{'_'.join(map(str, seeds))}.json", strip_non_json(summary))
    atomic_write_json(out_dir / "summary.json", strip_non_json(summary))
    sync_dir_to_s3(out_dir, args.s3_sync_prefix)
    print(
        f"\n[Exp18C-v2] VERDICT={verdict} | ZSW O(d)={zsw_pass_od}/{zsw_viable} ({zsw_rate_od*100:.1f}%) "
        f"| O(r)={zsw_pass_or}/{zsw_viable} ({zsw_rate_or*100:.1f}%) | Null FP: O(d)={null_od_fp}, O(r)={null_or_fp}, R={null_r_fp} "
        f"in {(time.time() - t0)/60:.2f} min.",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
