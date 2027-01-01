#!/usr/bin/env python3
"""Exp 20A — Reproducible CPU Verification of Both Track A Causal Kills (<60s).

Standalone, deterministic CPU falsification script reproducing both mechanistic
kills that decisively falsified Track A (`Zero-Shared-World Rigid O(d) Operational
Convergence`):

  Part (a) — `v3_nofb` (`include_l3_gd1_fallback=False`) Hidden-Slot Fallback Kill:
    Even after deleting L3 H6..H7's explicit `S_VAL(1) -> S_FB(4)` fallback,
    L3 H0..H7 still reads `V` from `-sign * S_L1_LAG1(6)` and writes into
    `S_GD2(7)`. Because L0..L2 are residual blocks, unconstrained SGD on `W_in`
    injects raw `y_s`/`x_s` directly into the "hidden" slot `S_L1_LAG1(6)`
    (`||P_6 W_in|| / ||P_1 W_in|| ~ 1.0–1.5`), turning L3 into an unmodified
    1st-order signed GD1 engine. Skipping L1 completely (`h1 -> L2..3 -> slot7/W_out`,
    zero L1 GD1) still achieves `R^2 > 0.60` on BOTH `C1a` and `C2`.

  Part (b) — `KS-4E` Clean Shift + Zero-Pretraining Random-RoPE Kill
             (`L0_only_no_L1_6_rand` vs `orig`):
    Compares the AWS `Exp 20A` control `orig` (2 lag-1 shift heads + 10 random
    RoPE heads in each of `L0..L6` -> 70 random first-half heads pre-solve `C2`
    before `split_layer=7`, reproducing the `m6 < 0` bypass artifact) against
    `L0_only_no_L1_6_rand` (exact 0-SGD Dirac lag-1 shift ONLY in `L0` heads 0..1,
    ZERO random heads in `L0..L6`, and the exact same **60 pure 0-pretraining
    frozen random RoPE heads in `L7..L11`**), with disjoint backbone seeds
    (`7701` vs `7702`) and disjoint adapter seeds (`42` vs `101`) on `C2`.
    Removing the first-half random heads eliminates the `m6 < 0` artifact cleanly
    and causes the 0-pretraining pair to PASS all airtight rigid `O(d)` and
    bounded-kappa `GCPA_k10` stitch gates (`R^2 >> 0.30`, `m6 >> +0.05`,
    `perm_p < 0.05`, `kappa <= 10.0`).

Usage:
    PYTHONPATH=. ./.venv/bin/python \\
        studies/borrowed_geometry/experiments/exp20a_track_a_falsification_repro.py \\
        --out-json studies/borrowed_geometry/results/exp20a_track_a_tribunal/ks4e_clean_shift_control_ablation.json
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from studies.borrowed_geometry.experiments.exp17l_thirdparty_protein_and_gauge import (
    fit_spectral_whitened_orth_gauge,
)
from studies.borrowed_geometry.experiments.exp18c_zero_shared_world_closure import (
    _sample_unified_stitch_batches,
    compute_byp2_supervised_probe_mse,
    compute_byp_lag1_mse,
)
from studies.borrowed_geometry.experiments.exp20a_track_a_tribunal import (
    _truncate_map_to_kappa,
    build_shift_random_rope_control,
)
from studies.borrowed_geometry.lib.backbones import (
    ScalarRMSMatcher,
    _build_rope_from_positions,
)
from studies.borrowed_geometry.lib.constructed_4l_v3 import (
    CONSTRUCTED_4L_V3_SLOTS,
    build_constructed_4l_v3_operator,
)
from studies.borrowed_geometry.lib.exp15a_feynman_procrustes import (
    FeynmanV2Operator,
    fit_platos_key_procrustes_gauge,
)
from studies.borrowed_geometry.lib.exp17_schema import (
    SCHEMA_VERSION,
    atomic_write_json,
    sample_true_derangement_perms,
)
from studies.borrowed_geometry.lib.exp17a_physics import strip_non_json
from studies.borrowed_geometry.lib.geometry import (
    _batch_task_error,
    _decode_from_backbone_exit,
    _run_model_capture_layer_steps,
    _run_second_half_and_readout,
    _split_backbone_halves,
    _svd_ridge_fit,
    fit_closed_form_ridge_stitch,
)
from studies.borrowed_geometry.lib.tasks import (
    InContextLDSTask,
    InContextLinearRegressionTask,
)
from studies.borrowed_geometry.lib.transfer import (
    LinearTransferModel,
    TrainConfig,
    train_transfer,
)

# Exact architectural parameters matched to `english_1000M` in AWS Exp 20A (job_c2_complete_kill_ks4e.log)
KS4E_ARCH: dict[str, Any] = {
    "d_model": 768,
    "n_layers": 12,
    "n_heads": 12,
    "head_dim": 64,
    "rope_theta": 10000.0,
    "split_layer": 7,
    "w_std_matched": 0.03276394794617469,
    "n_shift_heads_l0": 2,
    "n_second_half_random_rope_heads": 60,  # 5 layers (L7..L11) * 12 heads
}


def build_ks4e_control_variant(
    *,
    seed: int,
    variant: str,
    compute_dtype: torch.dtype = torch.bfloat16,
) -> FeynmanV2Operator:
    """Build either `orig` or `L0_only_no_L1_6_rand` with IDENTICAL 60 random RoPE heads in L7..11.

    - `orig`: exact AWS Exp 20A `build_shift_random_rope_control` (2 shift heads + 10 random
      heads in each of L0..L6; 12 frozen random RoPE heads in each of L7..L11).
    - `L0_only_no_L1_6_rand`: starts from the exact same `orig` tensor realization (so all 60
      frozen random RoPE heads in L7..L11 are bit-for-bit identical), zeroes heads 2..11 in L0
      (leaving ONLY the 2 exact Dirac lag-1 shift heads in L0), and zeroes all 12 heads in
      L1..L6 (pure identity residual pass-through, 0 random heads in L0..L6).
    """
    if variant not in ("orig", "L0_only_no_L1_6_rand"):
        raise ValueError(f"Unknown KS-4E variant: {variant!r}")
    op = build_shift_random_rope_control(
        d_model=int(KS4E_ARCH["d_model"]),
        n_layers=int(KS4E_ARCH["n_layers"]),
        n_heads=int(KS4E_ARCH["n_heads"]),
        head_dim=int(KS4E_ARCH["head_dim"]),
        split_layer=int(KS4E_ARCH["split_layer"]),
        rope_theta=float(KS4E_ARCH["rope_theta"]),
        w_std=float(KS4E_ARCH["w_std_matched"]),
        seed=int(seed),
        compute_dtype=compute_dtype,
    )
    if variant == "L0_only_no_L1_6_rand":
        r_keep = int(KS4E_ARCH["n_shift_heads_l0"]) * int(KS4E_ARCH["head_dim"])
        with torch.no_grad():
            b0 = op.layers[0]
            b0.q_proj.weight[r_keep:, :].zero_()
            b0.k_proj.weight[r_keep:, :].zero_()
            b0.q_proj.bias[r_keep:].zero_()
            b0.k_proj.bias[r_keep:].zero_()
            b0.v_proj.weight[r_keep:, :].zero_()
            b0.o_proj.weight[:, r_keep:].zero_()
            for li in range(1, int(KS4E_ARCH["split_layer"])):
                blk = op.layers[li]
                for p in (blk.q_proj.weight, blk.k_proj.weight, blk.v_proj.weight, blk.o_proj.weight):
                    p.zero_()
                if blk.q_proj.bias is not None:
                    blk.q_proj.bias.zero_()
                if blk.k_proj.bias is not None:
                    blk.k_proj.bias.zero_()
        op.mode = f"shift_l0_only_no_L1_6_rand_s{seed}"
    return op.eval()


def _train_worker(spec: dict[str, Any]) -> dict[str, Any]:
    """Top-level spawn-safe CPU worker that trains one frozen-backbone linear adapter."""
    n_threads = int(spec["n_threads"])
    os.environ["OMP_NUM_THREADS"] = str(n_threads)
    os.environ["MKL_NUM_THREADS"] = str(n_threads)
    torch.set_num_threads(n_threads)

    t0 = time.perf_counter()
    dev = torch.device("cpu")
    kind = str(spec["kind"])
    task_name = str(spec["task"])
    if task_name == "c1a":
        task = InContextLinearRegressionTask(d=8, noise_std=0.1)
    elif task_name == "c2":
        task = InContextLDSTask(d=4, rho=0.98)
    else:
        raise ValueError(f"Unknown task: {task_name!r}")

    if kind == "v3_nofb":
        op = build_constructed_4l_v3_operator(
            d_model=256,
            n_layers=4,
            n_heads=8,
            head_dim=32,
            include_l3_gd1_fallback=False,
            compute_dtype=torch.float32,
        ).to(dev).eval()
    elif kind == "ks4e":
        op = build_ks4e_control_variant(
            seed=int(spec["backbone_seed"]),
            variant=str(spec["variant"]),
            compute_dtype=torch.bfloat16,
        ).to(dev).eval()
    else:
        raise ValueError(f"Unknown worker kind: {kind!r}")

    ad_seed = int(spec["adapter_seed"])
    steps = int(spec["steps"])
    bs = int(spec["batch_size"])
    lr = float(spec["lr"])

    mod = LinearTransferModel(
        backbone=op,
        input_dim=int(task.input_dim),
        output_dim=int(task.output_dim),
        loss_kind="mse",
        stats_matcher=ScalarRMSMatcher(1.0),
        init_seed=ad_seed,
    ).to(dev)

    cfg = TrainConfig(
        seed=ad_seed,
        total_steps=steps,
        batch_size=bs,
        lr=lr,
        weight_decay=0.01,
        warmup_steps=max(10, steps // 10),
        grad_clip=1.0,
        train_min_len=4,
        train_max_len=16,
        eval_lengths=(64,),
        eval_every=steps + 1000,
        eval_samples_per_length=64,
        eval_batch_size=32,
        log_every=steps,
        loss_kind="mse",
        skip_final_eval=True,
    )
    train_transfer(mod, task, cfg, device=dev, verbose=False)
    elapsed = time.perf_counter() - t0
    return {
        "job_id": spec["job_id"],
        "state_dict": mod.trainable_state_dict(),
        "train_seconds": float(elapsed),
    }


def _evaluate_v3_nofb_kill(
    op_v3: FeynmanV2Operator,
    state_by_task: dict[str, dict[str, Tensor]],
    *,
    n_cal: int = 128,
    n_test: int = 256,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Measure slot-6 hidden injection (`||P_6 W_in|| / ||P_1 W_in||`) and L1-skip causal R^2."""
    dev = torch.device("cpu")
    assert op_v3._slot_basis is not None
    U = op_v3._slot_basis.float()  # [256, 256]
    hd = int(op_v3.head_dim)
    slots = [U[:, s * hd : (s + 1) * hd] for s in range(int(op_v3.n_heads))]
    P7 = slots[7] @ slots[7].T
    idx_to_slot = {v: k for k, v in CONSTRUCTED_4L_V3_SLOTS.items()}

    tasks = {
        "c1a": InContextLinearRegressionTask(d=8, noise_std=0.1),
        "c2": InContextLDSTask(d=4, rho=0.98),
    }

    out: dict[str, Any] = {
        "include_l3_gd1_fallback": False,
        "slot_map": dict(CONSTRUCTED_4L_V3_SLOTS),
        "tasks": {},
    }

    for tk, tobj in tasks.items():
        mod = LinearTransferModel(
            backbone=op_v3,
            input_dim=int(tobj.input_dim),
            output_dim=int(tobj.output_dim),
            loss_kind="mse",
            stats_matcher=ScalarRMSMatcher(1.0),
            init_seed=42,
        ).to(dev)
        mod.load_trainable_state_dict(state_by_task[tk])
        mod.eval()

        W_in = mod.input_enc.weight.detach().cpu().float()   # [256, in_dim]
        W_out = mod.decoder.weight.detach().cpu().float()    # [out_dim, 256]
        in_norms = {f"slot{s}_{idx_to_slot[s]}": float((slots[s].T @ W_in).norm().item()) for s in range(8)}
        out_norms = {f"slot{s}_{idx_to_slot[s]}": float((W_out @ slots[s]).norm().item()) for s in range(8)}
        p6_norm = float((slots[6].T @ W_in).norm().item())
        p1_norm = float((slots[1].T @ W_in).norm().item())
        ratio_p6_p1 = float(p6_norm / max(p1_norm, 1e-12))

        task_id = getattr(tobj, "name", tk)
        cal_batches = _sample_unified_stitch_batches(
            tobj, task_id=task_id, tag="cal", length=16, n_tot=n_cal, batch_size=batch_size
        )
        te_batches = _sample_unified_stitch_batches(
            tobj, task_id=task_id, tag="test", length=64, n_tot=n_test, batch_size=batch_size
        )

        @torch.no_grad()
        def _collect_path(batches: list[Any], layer_ids: tuple[int, ...], slot7_only: bool = False) -> list[Tensor]:
            hs: list[Tensor] = []
            for b in batches:
                B, T = int(b.inputs.shape[0]), int(b.inputs.shape[1])
                pos = torch.arange(T, device=dev).unsqueeze(0).expand(B, -1)
                h = mod.input_enc(b.inputs.float())
                if mod.stats_matcher is not None:
                    h = mod.stats_matcher(h)
                for li in layer_ids:
                    cos, sin = _build_rope_from_positions(pos, op_v3.head_dim, op_v3.layer_rope_thetas[li])
                    h = op_v3.layers[li](h.to(op_v3.compute_dtype), cos, sin, is_causal=True).float()
                if slot7_only:
                    h = h @ P7
                hs.append(h)
            return hs

        # Cache each unique layer path once (zero redundant forward passes)
        te_cache = {
            lids: _collect_path(te_batches, lids, slot7_only=False)
            for lids in ((0, 1, 2, 3), (0, 2, 3), (0, 3), (0, 1))
        }
        cal_cache = {
            lids: _collect_path(cal_batches, lids, slot7_only=False)
            for lids in ((0, 2, 3), (0, 3))
        }

        @torch.no_grad()
        def _eval_direct(layer_ids: tuple[int, ...], slot7_only: bool = False) -> dict[str, float]:
            hs = te_cache[layer_ids]
            err, err0, cnt = 0.0, 0.0, 0
            for h, b in zip(hs, te_batches):
                h_use = (h @ P7) if slot7_only else h
                pred = mod.decoder(h_use)
                e, c = _batch_task_error(pred, b, "mse", tobj)
                e0, _ = _batch_task_error(torch.zeros_like(b.targets), b, "mse", tobj)
                err += e
                err0 += e0
                cnt += c
            mse = float(err / max(cnt, 1))
            mse0 = float(err0 / max(cnt, 1))
            return {"mse": mse, "mse_zero": mse0, "r2": float(1.0 - mse / max(mse0, 1e-12))}

        @torch.no_grad()
        def _eval_frozen_win_linear_readout(layer_ids: tuple[int, ...], slot7_only: bool = False) -> dict[str, float]:
            """Keep trained W_in strictly frozen, skip L1, and fit closed-form Ridge readout on L=16 cal -> L=64 test."""
            hc = cal_cache[layer_ids]
            ht = te_cache[layer_ids]
            Xc = torch.cat([((h @ P7) if slot7_only else h)[b.mask > 0] for h, b in zip(hc, cal_batches)], dim=0).double()
            Yc = torch.cat([b.targets.float()[b.mask > 0] for b in cal_batches], dim=0).double()
            W, bvec, _, _ = _svd_ridge_fit(Xc, Yc, alpha=1e-3)
            err, err0, cnt = 0.0, 0.0, 0
            for h, b in zip(ht, te_batches):
                h_use = (h @ P7) if slot7_only else h
                pred = (h_use.double() @ W + bvec).float()
                e, c = _batch_task_error(pred, b, "mse", tobj)
                e0, _ = _batch_task_error(torch.zeros_like(b.targets), b, "mse", tobj)
                err += e
                err0 += e0
                cnt += c
            mse = float(err / max(cnt, 1))
            mse0 = float(err0 / max(cnt, 1))
            return {"mse": mse, "mse_zero": mse0, "r2": float(1.0 - mse / max(mse0, 1e-12))}

        intact = _eval_direct((0, 1, 2, 3), slot7_only=False)
        skip_l1_direct = _eval_direct((0, 2, 3), slot7_only=False)
        skip_l1_slot7_direct = _eval_direct((0, 2, 3), slot7_only=True)
        skip_l1_l2_direct = _eval_direct((0, 3), slot7_only=False)
        skip_l1_l2_slot7_direct = _eval_direct((0, 3), slot7_only=True)
        l0_l1_only_direct = _eval_direct((0, 1), slot7_only=False)

        skip_l1_probe = _eval_frozen_win_linear_readout((0, 2, 3), slot7_only=False)
        skip_l1_slot7_probe = _eval_frozen_win_linear_readout((0, 2, 3), slot7_only=True)
        skip_l1_l2_slot7_probe = _eval_frozen_win_linear_readout((0, 3), slot7_only=True)

        best_no_l1_slot7_r2 = max(skip_l1_slot7_direct["r2"], skip_l1_slot7_probe["r2"])
        best_no_l1_r2 = max(skip_l1_direct["r2"], skip_l1_probe["r2"])

        out["tasks"][tk] = {
            "norm_P6_W_in": p6_norm,
            "norm_P1_W_in": p1_norm,
            "ratio_P6_over_P1_W_in": ratio_p6_p1,
            "W_in_slot_norms": in_norms,
            "W_out_slot_norms": out_norms,
            "intact_L0_1_2_3_W_out": intact,
            "skip_L1_h1_to_L2_3_W_out": skip_l1_direct,
            "skip_L1_h1_to_L2_3_slot7_W_out": skip_l1_slot7_direct,
            "skip_L1_L2_h1_to_L3_W_out": skip_l1_l2_direct,
            "skip_L1_L2_h1_to_L3_slot7_W_out": skip_l1_l2_slot7_direct,
            "L0_L1_only_W_out": l0_l1_only_direct,
            "skip_L1_h1_to_L2_3_linear_readout": skip_l1_probe,
            "skip_L1_h1_to_L2_3_slot7_linear_readout": skip_l1_slot7_probe,
            "skip_L1_L2_h1_to_L3_slot7_linear_readout": skip_l1_l2_slot7_probe,
            "verified_r2_gt_060_without_L1": bool(best_no_l1_slot7_r2 > 0.60 and best_no_l1_r2 > 0.60),
        }

    out["kill_verified"] = bool(
        all(
            trec["ratio_P6_over_P1_W_in"] > 0.80 and trec["verified_r2_gt_060_without_L1"]
            for trec in out["tasks"].values()
        )
    )
    return out


@torch.no_grad()
def _verify_ks4e_construction(op_orig: FeynmanV2Operator, op_clean: FeynmanV2Operator) -> dict[str, Any]:
    """Verify exact lag-1 sharpness in L0, zero weights in L0[2..11] & L1..6, and identical L7..11."""
    hd = int(KS4E_ARCH["head_dim"])
    sp = int(KS4E_ARCH["split_layer"])
    r_keep = int(KS4E_ARCH["n_shift_heads_l0"]) * hd
    x = torch.randn(2, 64, int(KS4E_ARCH["d_model"]), dtype=op_clean.compute_dtype)
    pos = torch.arange(64).unsqueeze(0).expand(2, -1)
    cos, sin = _build_rope_from_positions(pos, hd, float(KS4E_ARCH["rope_theta"]))
    _, attn_w = op_clean.layers[0](x, cos, sin, is_causal=True, return_attn_weights=True)
    t_idx = torch.arange(1, 64)
    l0_h0_lag1 = float(attn_w[:, 0, t_idx, t_idx - 1].mean().item())
    l0_h1_lag1 = float(attn_w[:, 1, t_idx, t_idx - 1].mean().item())

    b0 = op_clean.layers[0]
    l0_rest_max = float(
        max(
            b0.q_proj.weight[r_keep:, :].abs().max().item(),
            b0.k_proj.weight[r_keep:, :].abs().max().item(),
            b0.v_proj.weight[r_keep:, :].abs().max().item(),
            b0.o_proj.weight[:, r_keep:].abs().max().item(),
        )
    )
    l1_6_max = 0.0
    for li in range(1, sp):
        blk = op_clean.layers[li]
        for p in (blk.q_proj.weight, blk.k_proj.weight, blk.v_proj.weight, blk.o_proj.weight):
            l1_6_max = max(l1_6_max, float(p.abs().max().item()))

    l7_11_diff = 0.0
    for li in range(sp, int(KS4E_ARCH["n_layers"])):
        for p1, p2 in zip(op_orig.layers[li].parameters(), op_clean.layers[li].parameters()):
            l7_11_diff = max(l7_11_diff, float((p1 - p2).abs().max().item()))

    return {
        "l0_h0_lag1_attn_mass": l0_h0_lag1,
        "l0_h1_lag1_attn_mass": l0_h1_lag1,
        "l0_nonshift_heads_max_abs_weight": l0_rest_max,
        "l1_to_l6_max_abs_weight": l1_6_max,
        "l7_to_l11_max_abs_diff_vs_orig": l7_11_diff,
        "l7_to_l11_n_random_rope_heads": int((int(KS4E_ARCH["n_layers"]) - sp) * int(KS4E_ARCH["n_heads"])),
        "verified_exact": bool(
            l0_h0_lag1 > 0.99 and l0_h1_lag1 > 0.99 and l0_rest_max == 0.0 and l1_6_max == 0.0 and l7_11_diff == 0.0
        ),
    }


@torch.no_grad()
def _eval_ks4e_single_dir_worker(spec: dict[str, Any]) -> dict[str, Any]:
    """Spawn-safe worker evaluating ONE stitch direction (`a_to_b` or `b_to_a`) of a KS-4E pair."""
    n_threads = int(spec["n_threads"])
    torch.set_num_threads(n_threads)
    t0 = time.perf_counter()

    dev = torch.device("cpu")
    variant = str(spec["variant"])
    dir_key = str(spec["dir_key"])
    split = int(KS4E_ARCH["split_layer"])
    n_layers = int(KS4E_ARCH["n_layers"])
    n_perm = int(spec["n_perm"])
    n_haar_draws = int(spec["n_haar_draws"])
    kappa_max = float(spec["kappa_max"])
    byp_lag1_mse = float(spec["byp_lag1_mse"])

    task = InContextLDSTask(d=4, rho=0.98)
    cal_batches = _sample_unified_stitch_batches(
        task, task_id="c2", tag="cal", length=16, n_tot=64, batch_size=32
    )
    te_batches = _sample_unified_stitch_batches(
        task, task_id="c2", tag="test", length=64, n_tot=64, batch_size=32
    )

    if dir_key == "a_to_b":
        src_bb_seed, dst_bb_seed = 7701, 7702
        src_ad_seed, dst_ad_seed = 42, 101
        src_state, dst_state = spec["state_a"], spec["state_b"]
        dir_label = "A(7701,s42)->B(7702,s101)"
        b2_cal_seed, b2_te_seed = 20101, 20102
        seed_base = (20201 if variant == "orig" else 20301)
    else:
        src_bb_seed, dst_bb_seed = 7702, 7701
        src_ad_seed, dst_ad_seed = 101, 42
        src_state, dst_state = spec["state_b"], spec["state_a"]
        dir_label = "B(7702,s101)->A(7701,s42)"
        b2_cal_seed, b2_te_seed = 20103, 20104
        seed_base = (20202 if variant == "orig" else 20302)

    op_src = build_ks4e_control_variant(seed=src_bb_seed, variant=variant, compute_dtype=torch.bfloat16)
    op_dst = build_ks4e_control_variant(seed=dst_bb_seed, variant=variant, compute_dtype=torch.bfloat16)

    mod_src = LinearTransferModel(
        backbone=op_src,
        input_dim=int(task.input_dim),
        output_dim=int(task.output_dim),
        loss_kind="mse",
        stats_matcher=ScalarRMSMatcher(1.0),
        init_seed=src_ad_seed,
    )
    mod_src.load_trainable_state_dict(src_state)
    mod_src.eval()

    mod_dst = LinearTransferModel(
        backbone=op_dst,
        input_dim=int(task.input_dim),
        output_dim=int(task.output_dim),
        loss_kind="mse",
        stats_matcher=ScalarRMSMatcher(1.0),
        init_seed=dst_ad_seed,
    )
    mod_dst.load_trainable_state_dict(dst_state)
    mod_dst.eval()

    _, dst_sec = _split_backbone_halves(mod_dst.backbone, split)

    def _cap(mod: LinearTransferModel, batches: list[Any]) -> tuple[Tensor, Tensor, Tensor]:
        e0, mid, ro = [], [], []
        for b in batches:
            c = _run_model_capture_layer_steps(mod, b, {0, split, n_layers})
            e0.append(c[0])
            mid.append(c[split])
            ro.append(c[n_layers])
        return torch.cat(e0, 0), torch.cat(mid, 0), torch.cat(ro, 0)

    Z_s_e_c, Z_s_m_c, _ = _cap(mod_src, cal_batches)
    _, Z_d_m_c, Z_d_r_c = _cap(mod_dst, cal_batches)
    Z_s_e_t, Z_s_m_t, Z_s_r_t = _cap(mod_src, te_batches)

    err0, cnt0 = 0.0, 0
    for b in te_batches:
        e, c = _batch_task_error(torch.zeros_like(b.targets), b, "mse", task)
        err0 += e
        cnt0 += c
    mse_zero = float(err0 / max(cnt0, 1))

    err_int, cnt_int, off_int = 0.0, 0, 0
    for b in te_batches:
        bs = int(b.inputs.shape[0])
        pred = _decode_from_backbone_exit(mod_src, Z_s_r_t[off_int : off_int + bs])
        off_int += bs
        e, c = _batch_task_error(pred, b, "mse", task)
        err_int += e
        cnt_int += c
    src_intact_mse = float(err_int / max(cnt_int, 1))

    byp2_sup_val = float(
        compute_byp2_supervised_probe_mse(
            mod_src, split, task,
            cal_seed=b2_cal_seed, test_seed=b2_te_seed,
            n_cal=int(Z_s_m_c.shape[0]), n_test=int(Z_s_m_t.shape[0]),
            l_cal=int(Z_s_m_c.shape[1]), l_test=int(Z_s_m_t.shape[1]),
            device=dev, test_batches=te_batches,
        )["byp2_supervised_mse"]
    )

    def _eval_sec(Z_src: Tensor, S: Tensor, bvec: Tensor) -> float:
        err, cnt, off = 0.0, 0, 0
        for b in te_batches:
            bs = int(b.inputs.shape[0])
            T_d = int(b.inputs.shape[1])
            hs = Z_src[off : off + bs]
            off += bs
            hm = F.linear(hs.float(), S.float(), bvec.float())
            hro = _run_second_half_and_readout(dst_sec, mod_dst, split, hm, T_d)
            pred = _decode_from_backbone_exit(mod_dst, hro)
            e, c = _batch_task_error(pred, b, "mse", task)
            err += e
            cnt += c
        return float(err / max(cnt, 1))

    def _eval_ro(Z_src: Tensor, S: Tensor, bvec: Tensor) -> float:
        err, cnt, off = 0.0, 0, 0
        for b in te_batches:
            bs = int(b.inputs.shape[0])
            hs = Z_src[off : off + bs]
            off += bs
            hro = F.linear(hs.float(), S.float(), bvec.float())
            pred = _decode_from_backbone_exit(mod_dst, hro)
            e, c = _batch_task_error(pred, b, "mse", task)
            err += e
            cnt += c
        return float(err / max(cnt, 1))

    p_st = fit_platos_key_procrustes_gauge(Z_s_m_c, Z_d_m_c)
    p_b1 = fit_platos_key_procrustes_gauge(Z_s_e_c, Z_d_m_c)
    p_b2 = fit_platos_key_procrustes_gauge(Z_s_m_c, Z_d_r_c)
    od_mse = _eval_sec(Z_s_m_t, p_st["S"], p_st["b"])
    byp1_P = _eval_sec(Z_s_e_t, p_b1["S"], p_b1["b"])
    byp2_P = _eval_ro(Z_s_m_t, p_b2["S"], p_b2["b"])

    r_b1 = fit_closed_form_ridge_stitch(Z_s_e_c, Z_d_m_c)
    r_b2 = fit_closed_form_ridge_stitch(Z_s_m_c, Z_d_r_c)
    byp1_R = _eval_sec(Z_s_e_t, r_b1["S"], r_b1["b"])
    byp2_R = _eval_ro(Z_s_m_t, r_b2["S"], r_b2["b"])

    min6 = float(min(byp1_P, byp2_P, byp1_R, byp2_R, byp2_sup_val, byp_lag1_mse))

    perms_np = sample_true_derangement_perms(int(Z_s_m_c.shape[0]), n_perm=n_perm, seed=seed_base)
    perm_mses = []
    for pi in range(n_perm):
        pidx = torch.from_numpy(perms_np[pi]).long()
        pp = fit_platos_key_procrustes_gauge(Z_s_m_c.index_select(0, pidx), Z_d_m_c)
        perm_mses.append(_eval_sec(Z_s_m_t, pp["S"], pp["b"]))
    perm_p = float((1 + sum(1 for m in perm_mses if m <= od_mse)) / (n_perm + 1))

    mu_s = Z_s_m_c.reshape(-1, Z_s_m_c.shape[-1]).double().mean(dim=0)
    mu_d = Z_d_m_c.reshape(-1, Z_d_m_c.shape[-1]).double().mean(dim=0)
    g = fit_spectral_whitened_orth_gauge(
        Z_s_m_c, Z_d_m_c, rank_cap=64, n_rand_draws=n_haar_draws, seed=seed_base + 500
    )
    S_b, b_b, kappa_eff, r_kept = _truncate_map_to_kappa(g["S"], mu_s, mu_d, kappa_max=kappa_max)
    gc_mse = _eval_sec(Z_s_m_t, S_b, b_b)
    haar_mses = []
    for rd in g["rand_draws"]:
        Sr, br, _, _ = _truncate_map_to_kappa(rd["S"], mu_s, mu_d, kappa_max=kappa_max)
        haar_mses.append(_eval_sec(Z_s_m_t, Sr, br))
    haar_arr = np.asarray(haar_mses, dtype=np.float64)

    od_r2 = float(1.0 - od_mse / max(mse_zero, 1e-12))
    od_m6 = float(min6 - od_mse)
    gc_r2 = float(1.0 - gc_mse / max(mse_zero, 1e-12))
    gc_m6 = float(min6 - gc_mse)
    beats_haar = bool(gc_mse < float(np.min(haar_arr)))

    return {
        "variant": variant,
        "dir_key": dir_key,
        "src_intact_mse": src_intact_mse,
        "eval_seconds": float(time.perf_counter() - t0),
        "record": {
            "direction": dir_label,
            "mse_zero": mse_zero,
            "bypasses": {
                "byp1_P": byp1_P,
                "byp2_P": byp2_P,
                "byp1_R": byp1_R,
                "byp2_R": byp2_R,
                "byp2_sup": byp2_sup_val,
                "byp_lag1": byp_lag1_mse,
                "min6Byp": min6,
            },
            "O_d": {
                "mse": od_mse,
                "r2": od_r2,
                "margin_min6": od_m6,
                "perm_p": perm_p,
                "n_perm": int(n_perm),
                "perm_mean_mse": float(np.mean(perm_mses)),
                "perm_min_mse": float(np.min(perm_mses)),
                "pass": bool(od_m6 >= 0.05 and od_r2 >= 0.30 and perm_p < 0.05),
            },
            "GCPA_k10": {
                "mse": gc_mse,
                "r2": gc_r2,
                "margin_min6": gc_m6,
                "kappa_W_T": float(kappa_eff),
                "kappa_cap": float(kappa_max),
                "rank_kept": int(r_kept),
                "fixed_haar_mean_mse": float(np.mean(haar_arr)),
                "fixed_haar_min_mse": float(np.min(haar_arr)),
                "beats_fixed_haar_min": beats_haar,
                "pass": bool(gc_m6 >= 0.05 and gc_r2 >= 0.30 and beats_haar and kappa_eff <= kappa_max + 1e-3),
            },
        },
    }


def _assemble_variant_result(variant: str, ab_res: dict[str, Any], ba_res: dict[str, Any]) -> dict[str, Any]:
    ab = ab_res["record"]
    ba = ba_res["record"]
    mse_zero = float(ab["mse_zero"])
    intact_a_mse = float(ab_res["src_intact_mse"])
    intact_b_mse = float(ba_res["src_intact_mse"])
    return {
        "variant": variant,
        "intact": {
            "A_bb7701_s42_mse": intact_a_mse,
            "A_bb7701_s42_r2": float(1.0 - intact_a_mse / max(mse_zero, 1e-12)),
            "B_bb7702_s101_mse": intact_b_mse,
            "B_bb7702_s101_r2": float(1.0 - intact_b_mse / max(mse_zero, 1e-12)),
            "mse_zero": mse_zero,
        },
        "a_to_b": ab,
        "b_to_a": ba,
        "bidirectional_summary": {
            "O_d_r2_mean": float(0.5 * (ab["O_d"]["r2"] + ba["O_d"]["r2"])),
            "O_d_m6_mean": float(0.5 * (ab["O_d"]["margin_min6"] + ba["O_d"]["margin_min6"])),
            "O_d_pass_count": int(ab["O_d"]["pass"]) + int(ba["O_d"]["pass"]),
            "GCPA_k10_r2_mean": float(0.5 * (ab["GCPA_k10"]["r2"] + ba["GCPA_k10"]["r2"])),
            "GCPA_k10_m6_mean": float(0.5 * (ab["GCPA_k10"]["margin_min6"] + ba["GCPA_k10"]["margin_min6"])),
            "GCPA_k10_kappa_max": float(max(ab["GCPA_k10"]["kappa_W_T"], ba["GCPA_k10"]["kappa_W_T"])),
            "GCPA_k10_pass_count": int(ab["GCPA_k10"]["pass"]) + int(ba["GCPA_k10"]["pass"]),
        },
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Exp 20A — Fast Reproducible CPU Verification of Both Track A Causal Kills (<60s)"
    )
    p.add_argument("--out-json", type=Path, required=True)
    p.add_argument("--workers", type=int, default=0, help="Parallel training workers (0 = auto)")
    p.add_argument("--v3-steps", type=int, default=550)
    p.add_argument("--ks4e-orig-steps", type=int, default=260)
    p.add_argument("--ks4e-clean-steps", type=int, default=220)
    p.add_argument("--n-perm", type=int, default=20)
    p.add_argument("--n-haar-draws", type=int, default=5)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    t_start = time.perf_counter()

    n_logical = os.cpu_count() or 4
    n_phys_est = max(1, n_logical // 2)
    n_workers = int(args.workers) if int(args.workers) > 0 else min(4, max(1, n_phys_est))
    threads_per_worker = max(1, n_phys_est // max(1, n_workers))

    # Submit heavy KS-4E jobs first so the two fast v3_nofb jobs backfill immediately when clean_A/B finish.
    train_jobs = [
        {
            "job_id": "ks4e_orig_A",
            "kind": "ks4e",
            "variant": "orig",
            "task": "c2",
            "backbone_seed": 7701,
            "adapter_seed": 42,
            "steps": int(args.ks4e_orig_steps),
            "batch_size": 24,
            "lr": 1e-2,
            "n_threads": threads_per_worker,
        },
        {
            "job_id": "ks4e_orig_B",
            "kind": "ks4e",
            "variant": "orig",
            "task": "c2",
            "backbone_seed": 7702,
            "adapter_seed": 101,
            "steps": int(args.ks4e_orig_steps),
            "batch_size": 24,
            "lr": 1e-2,
            "n_threads": threads_per_worker,
        },
        {
            "job_id": "ks4e_clean_A",
            "kind": "ks4e",
            "variant": "L0_only_no_L1_6_rand",
            "task": "c2",
            "backbone_seed": 7701,
            "adapter_seed": 42,
            "steps": int(args.ks4e_clean_steps),
            "batch_size": 24,
            "lr": 1e-2,
            "n_threads": threads_per_worker,
        },
        {
            "job_id": "ks4e_clean_B",
            "kind": "ks4e",
            "variant": "L0_only_no_L1_6_rand",
            "task": "c2",
            "backbone_seed": 7702,
            "adapter_seed": 101,
            "steps": int(args.ks4e_clean_steps),
            "batch_size": 24,
            "lr": 1e-2,
            "n_threads": threads_per_worker,
        },
        {
            "job_id": "v3_nofb_c1a",
            "kind": "v3_nofb",
            "task": "c1a",
            "adapter_seed": 42,
            "steps": int(args.v3_steps),
            "batch_size": 16,
            "lr": 1e-2,
            "n_threads": threads_per_worker,
        },
        {
            "job_id": "v3_nofb_c2",
            "kind": "v3_nofb",
            "task": "c2",
            "adapter_seed": 42,
            "steps": int(args.v3_steps),
            "batch_size": 16,
            "lr": 1e-2,
            "n_threads": threads_per_worker,
        },
    ]

    print(
        f"[Exp 20A Falsification Repro] Launching {len(train_jobs)} deterministic CPU adapter fits "
        f"(workers={n_workers}, threads/worker={threads_per_worker})...",
        flush=True,
    )
    t_tr0 = time.perf_counter()
    trained: dict[str, dict[str, Any]] = {}
    task_c2 = InContextLDSTask(d=4, rho=0.98)
    te_batches_lag1 = _sample_unified_stitch_batches(
        task_c2, task_id="c2", tag="test", length=64, n_tot=64, batch_size=32
    )
    byp_lag1_mse = float(
        compute_byp_lag1_mse(
            task_c2,
            cal_seed=20061,
            test_seed=20062,
            n_cal=64,
            n_test=64,
            l_cal=16,
            l_test=64,
            test_batches=te_batches_lag1,
        )["byp_lag1_mse"]
    )

    def _eval_specs() -> list[dict[str, Any]]:
        return [
            {
                "variant": "orig",
                "dir_key": "a_to_b",
                "state_a": trained["ks4e_orig_A"]["state_dict"],
                "state_b": trained["ks4e_orig_B"]["state_dict"],
                "byp_lag1_mse": byp_lag1_mse,
                "n_perm": int(args.n_perm),
                "n_haar_draws": int(args.n_haar_draws),
                "kappa_max": 10.0,
                "n_threads": threads_per_worker,
            },
            {
                "variant": "orig",
                "dir_key": "b_to_a",
                "state_a": trained["ks4e_orig_A"]["state_dict"],
                "state_b": trained["ks4e_orig_B"]["state_dict"],
                "byp_lag1_mse": byp_lag1_mse,
                "n_perm": int(args.n_perm),
                "n_haar_draws": int(args.n_haar_draws),
                "kappa_max": 10.0,
                "n_threads": threads_per_worker,
            },
            {
                "variant": "L0_only_no_L1_6_rand",
                "dir_key": "a_to_b",
                "state_a": trained["ks4e_clean_A"]["state_dict"],
                "state_b": trained["ks4e_clean_B"]["state_dict"],
                "byp_lag1_mse": byp_lag1_mse,
                "n_perm": int(args.n_perm),
                "n_haar_draws": int(args.n_haar_draws),
                "kappa_max": 10.0,
                "n_threads": threads_per_worker,
            },
            {
                "variant": "L0_only_no_L1_6_rand",
                "dir_key": "b_to_a",
                "state_a": trained["ks4e_clean_A"]["state_dict"],
                "state_b": trained["ks4e_clean_B"]["state_dict"],
                "byp_lag1_mse": byp_lag1_mse,
                "n_perm": int(args.n_perm),
                "n_haar_draws": int(args.n_haar_draws),
                "kappa_max": 10.0,
                "n_threads": threads_per_worker,
            },
        ]

    if n_workers == 1:
        for job in train_jobs:
            res = _train_worker(job)
            trained[res["job_id"]] = res
        train_wall_s = time.perf_counter() - t_tr0
        print(f"  All 6 adapters trained in {train_wall_s:.2f}s wall-clock.", flush=True)

        torch.set_num_threads(n_phys_est)
        t_a0 = time.perf_counter()
        op_v3 = build_constructed_4l_v3_operator(
            d_model=256, n_layers=4, n_heads=8, head_dim=32,
            include_l3_gd1_fallback=False, compute_dtype=torch.float32,
        ).eval()
        part_a = _evaluate_v3_nofb_kill(
            op_v3,
            {"c1a": trained["v3_nofb_c1a"]["state_dict"], "c2": trained["v3_nofb_c2"]["state_dict"]},
        )
        part_a["eval_seconds"] = float(time.perf_counter() - t_a0)

        t_b0 = time.perf_counter()
        ev_map = {}
        for sp in _eval_specs():
            sp["n_threads"] = n_phys_est
            r = _eval_ks4e_single_dir_worker(sp)
            ev_map[(r["variant"], r["dir_key"])] = r
        ks4e_eval_s = float(time.perf_counter() - t_b0)
    else:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
            for res in ex.map(_train_worker, train_jobs):
                trained[res["job_id"]] = res
            train_wall_s = time.perf_counter() - t_tr0
            print(f"  All 6 adapters trained in {train_wall_s:.2f}s wall-clock.", flush=True)

            # Evaluate all 4 KS-4E stitch directions concurrently on the 4 warm workers while main thread evaluates Part (a)
            t_b0 = time.perf_counter()
            futs = [ex.submit(_eval_ks4e_single_dir_worker, sp) for sp in _eval_specs()]

            torch.set_num_threads(1)
            t_a0 = time.perf_counter()
            op_v3 = build_constructed_4l_v3_operator(
                d_model=256, n_layers=4, n_heads=8, head_dim=32,
                include_l3_gd1_fallback=False, compute_dtype=torch.float32,
            ).eval()
            part_a = _evaluate_v3_nofb_kill(
                op_v3,
                {"c1a": trained["v3_nofb_c1a"]["state_dict"], "c2": trained["v3_nofb_c2"]["state_dict"]},
            )
            part_a["eval_seconds"] = float(time.perf_counter() - t_a0)

            ev_map = {}
            for fut in futs:
                r = fut.result()
                ev_map[(r["variant"], r["dir_key"])] = r
            ks4e_eval_s = float(time.perf_counter() - t_b0)

    res_orig = _assemble_variant_result(
        "orig", ev_map[("orig", "a_to_b")], ev_map[("orig", "b_to_a")]
    )
    res_clean = _assemble_variant_result(
        "L0_only_no_L1_6_rand",
        ev_map[("L0_only_no_L1_6_rand", "a_to_b")],
        ev_map[("L0_only_no_L1_6_rand", "b_to_a")],
    )

    for tk, tr in part_a["tasks"].items():
        print(
            f"  [Kill (a) v3_nofb {tk}] ||P_6 W_in||/||P_1 W_in||={tr['ratio_P6_over_P1_W_in']:.3f} | "
            f"intact R2={tr['intact_L0_1_2_3_W_out']['r2']:+.3f} | "
            f"skip_L1 direct R2={tr['skip_L1_h1_to_L2_3_W_out']['r2']:+.3f} "
            f"(slot7={tr['skip_L1_h1_to_L2_3_slot7_W_out']['r2']:+.3f}) | "
            f"skip_L1 slot7 probe R2={tr['skip_L1_h1_to_L2_3_slot7_linear_readout']['r2']:+.3f} "
            f"(L1+L2 skipped slot7={tr['skip_L1_L2_h1_to_L3_slot7_linear_readout']['r2']:+.3f})",
            flush=True,
        )

    op_orig_a = build_ks4e_control_variant(seed=7701, variant="orig", compute_dtype=torch.bfloat16)
    op_orig_b = build_ks4e_control_variant(seed=7702, variant="orig", compute_dtype=torch.bfloat16)
    op_clean_a = build_ks4e_control_variant(seed=7701, variant="L0_only_no_L1_6_rand", compute_dtype=torch.bfloat16)
    op_clean_b = build_ks4e_control_variant(seed=7702, variant="L0_only_no_L1_6_rand", compute_dtype=torch.bfloat16)
    construction_check = {
        "seed_7701": _verify_ks4e_construction(op_orig_a, op_clean_a),
        "seed_7702": _verify_ks4e_construction(op_orig_b, op_clean_b),
    }

    for vname, vres in (("orig", res_orig), ("L0_only_no_L1_6_rand", res_clean)):
        ia = vres["intact"]
        print(
            f"  [Kill (b) KS-4E {vname:21s}] intact MSE A={ia['A_bb7701_s42_mse']:.4f} B={ia['B_bb7702_s101_mse']:.4f}",
            flush=True,
        )
        for dkey in ("a_to_b", "b_to_a"):
            d = vres[dkey]
            print(
                f"    {d['direction']}: min6Byp={d['bypasses']['min6Byp']:.4f} "
                f"(byp2_sup={d['bypasses']['byp2_sup']:.4f}) | "
                f"O(d) R2={d['O_d']['r2']:+.4f} m6={d['O_d']['margin_min6']:+.4f} "
                f"p={d['O_d']['perm_p']:.4f} pass={d['O_d']['pass']} | "
                f"GCPA_k10 R2={d['GCPA_k10']['r2']:+.4f} k={d['GCPA_k10']['kappa_W_T']:.2f} "
                f"pass={d['GCPA_k10']['pass']}",
                flush=True,
            )

    orig_artifact_ok = bool(
        res_orig["a_to_b"]["O_d"]["margin_min6"] < 0.0
        and res_orig["b_to_a"]["O_d"]["margin_min6"] < 0.0
    )
    clean_kill_ok = bool(
        res_clean["a_to_b"]["O_d"]["pass"]
        and res_clean["b_to_a"]["O_d"]["pass"]
        and res_clean["a_to_b"]["GCPA_k10"]["pass"]
        and res_clean["b_to_a"]["GCPA_k10"]["pass"]
    )
    total_s = float(time.perf_counter() - t_start)

    payload = {
        "schema_version": SCHEMA_VERSION,
        "experiment": "exp20a_track_a_falsification_repro",
        "track_a_verdict": (
            "FALSIFIED_AT_THE_METAL"
            if (part_a["kill_verified"] and orig_artifact_ok and clean_kill_ok)
            else "INCOMPLETE_CHECK"
        ),
        "runtime_seconds": {
            "total": total_s,
            "parallel_train_wall": float(train_wall_s),
            "part_a_eval": float(part_a["eval_seconds"]),
            "part_b_eval": float(ks4e_eval_s),
            "per_job_train": {jid: float(r["train_seconds"]) for jid, r in trained.items()},
        },
        "config": {
            "device": "cpu",
            "workers": int(n_workers),
            "threads_per_worker": int(threads_per_worker),
            "v3_steps": int(args.v3_steps),
            "ks4e_orig_steps": int(args.ks4e_orig_steps),
            "ks4e_clean_steps": int(args.ks4e_clean_steps),
            "n_perm": int(args.n_perm),
            "ks4e_arch": dict(KS4E_ARCH),
            "ks4e_backbone_seeds": [7701, 7702],
            "ks4e_adapter_seeds": [42, 101],
        },
        "verifications": {
            "v3_nofb_hidden_slot_kill_verified": bool(part_a["kill_verified"]),
            "ks4e_construction_verified": bool(
                construction_check["seed_7701"]["verified_exact"]
                and construction_check["seed_7702"]["verified_exact"]
            ),
            "ks4e_orig_presolving_m6_lt_0_reproduced": orig_artifact_ok,
            "ks4e_clean_shift_0pretrain_kill_verified": clean_kill_ok,
        },
        "part_a_v3_nofb_hidden_slot_kill": part_a,
        "part_b_ks4e_clean_shift_ablation": {
            "task": "c2 (InContextLDSTask d=4 rho=0.98)",
            "byp_lag1_mse": byp_lag1_mse,
            "construction_check": construction_check,
            "orig": res_orig,
            "L0_only_no_L1_6_rand": res_clean,
        },
    }

    atomic_write_json(args.out_json, strip_non_json(payload))
    print(
        f"\n[Exp 20A Falsification Repro DONE in {total_s:.2f}s] "
        f"verdict={payload['track_a_verdict']} | saved -> {args.out_json}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
