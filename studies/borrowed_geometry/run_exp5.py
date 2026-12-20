"""Experiment 5 runner: Scaling Law for Reusable Compute Abstraction, Geometry, and Generalizable Circuit Compute.

Modular, phase-resumable, zero-copy streamed runner across 3 phases (0.5B -> 72B):
  - ``5a_small_mid``        : Level-5 S5 analytical baselines + 4L MT-RoPE-RandPos anchor +
                              Qwen2.5-0.5B, Qwen2.5-7B, Gemma-4-12B across centered6,
                              deep_softreg, and looped_ntm + Metric 3 + Mid cross-family
                              (Qwen2.5-7B <-> Gemma-4-12B) CKA & zero-shot stitching.
  - ``5b_frontier_31b_32b`` : Gemma-4-31B & Qwen2.5-32B across centered6 (1a/c1a/l4a/l4b/l5_s5),
                              deep_softreg (24L/26L), and looped_ntm (12L x K=3) + Metric 3 +
                              Frontier cross-family (Gemma-4-31B <-> Qwen2.5-32B) CKA &
                              OOM-safe decoupled zero-shot stitching (centered6 & deep_softreg).
  - ``5c_frontier_72b``     : Qwen2.5-72B (80L, H=8192) across centered6, deep_softreg (20L),
                              and looped_ntm (6L x K=3) + Frontier Qwen-72B mechanistic suites
                              (C1a & L4-B continuous attention + zero/mean causal head ablation)
                              + Metric 3 + compact fp16 depth cache exports.

Memory & disk discipline:
  - Direct-to-device selective safetensors loading (``device=device`` -> ~1.6 GiB host RAM for 72B).
  - ``grad_checkpointing=True`` on all deep spans (>= 12L) and looped 31B/32B/72B slices.
  - Strictly one slice on GPU at a time during training; decoupled 2-step GPU stitching on
    deep 24L/26L frontier pairs (peak VRAM <= 25 GB on 48 GB L40S, 100% OOM-proof).
  - Universal 1-scalar RMS docking (``ScalarRMSMatcher(init_rms=calib_std_median)``) across
    all models 0.5B -> 72B with zero binary docking thresholds.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import shutil
import tempfile
import time
from itertools import combinations
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from transformers import AutoConfig, AutoTokenizer

from studies.borrowed_geometry.lib.backbones import (
    CALIBRATION_TEXTS,
    FrozenHFSlice,
    RoPETransformer,
    ScalarRMSMatcher,
    _SafetensorsCheckpoint,
    calibrate_layer_stats_streamed,
    evict_hf_model_cache,
    verify_slice_parity_real_weights,
)
from studies.borrowed_geometry.lib.geometry import (
    _batch_task_error,
    _compute_stitch_summary_metrics,
    _decode_from_backbone_exit,
    _is_deep_soft_reg,
    _model_readout_from_captured,
    _run_model_capture_layer_steps,
    _run_second_half_and_readout,
    _split_backbone_halves,
    compute_cross_family_cka_matrix,
    compute_effective_rank,
    compute_kendall_w,
    compute_subspace_enrichment,
    evaluate_zero_shot_stitch,
    extract_model_depth_caches,
    fit_closed_form_ridge_stitch,
    prepare_readout_matrix,
)
from studies.borrowed_geometry.lib.mechanistic import (
    probe_continuous_task_attention,
    probe_english_heads_streamed,
    run_causal_head_ablation,
    select_circuit_slice,
)
from studies.borrowed_geometry.lib.tasks import (
    AssociativeRecallTask,
    InContextBilinearRegressionTask,
    InContextLinearRegressionTask,
    InContextSwitchingLDSTask,
    JointMultiHopTask,
    RealRotatedTabularTask,
    S5StateTrackingTask,
    TaskBatch,
    derive_seed,
    eval_l4_slds_model_regimes,
    eval_s5_analytical_baselines,
    eval_s5_model_details,
)
from studies.borrowed_geometry.lib.transfer import (
    DeepSoftRegModel,
    LinearTransferModel,
    LoopedFrozenControllerModel,
    TrainConfig,
    evaluate_lengths,
    train_transfer,
)
from studies.borrowed_geometry.run_exp1 import (
    DTYPE_MAP,
    _atomic_write_json,
    _extract_rope_base,
)
from studies.borrowed_geometry.run_exp4 import (
    REAL_DATASETS,
    _atomic_save_pt,
    _build_synthetic_model_dir,
    _load_tabular_bundle,
)

ALL_PHASES: tuple[str, ...] = (
    "5a_small_mid",
    "5b_frontier_31b_32b",
    "5c_frontier_72b",
)

EXP4_REUSABLE_PROBES: dict[str, str] = {
    "qwen_0p5b": "qwen_0p5b_english_probe.json",
    "qwen_7b": "qwen_7b_english_probe.json",
    "gemma4_12b": "gemma4_12b_english_probe.json",
    "gemma4_31b": "gemma4_31b_english_probe.json",
    "qwen_32b": "qwen_32b_english_probe.json",
}

METRIC3_TASKS: tuple[str, ...] = ("c1a", "l4a", "l4b", "l5_s5")
NORM_DEPTHS: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)


# ---------------------------------------------------------------------------
# Task & TrainConfig helpers
# ---------------------------------------------------------------------------

def _make_task(
    task_kind: str,
    tabular: dict[str, dict[str, tuple[Tensor, Tensor]]] | None = None,
    split: str = "test",
) -> Any:
    if task_kind == "1a":
        return AssociativeRecallTask(num_bits=8, unique_keys=True)
    if task_kind == "2hop":
        return JointMultiHopTask(num_bits=8, hop2_prob=0.5)
    if task_kind == "c1a":
        return InContextLinearRegressionTask(d=8, noise_std=0.1)
    if task_kind == "l4a":
        return InContextSwitchingLDSTask(d=4, rho=0.98, p_sw=0.10)
    if task_kind == "l4b":
        return InContextBilinearRegressionTask(d=4, noise_std=0.1)
    if task_kind == "l5_s5":
        return S5StateTrackingTask(k_items=5)
    if task_kind in REAL_DATASETS:
        assert tabular is not None, f"tabular bundle required for {task_kind}"
        x_tr, y_tr = tabular[task_kind]["train"]
        w_tr = torch.linalg.lstsq(x_tr.double(), y_tr.double().unsqueeze(-1)).solution
        resid = y_tr.double() - (x_tr.double() @ w_tr).squeeze(-1)
        r2_tr = max(
            0.05,
            min(
                0.99,
                1.0 - float((resid * resid).mean().item()) / max(float((y_tr.double() ** 2).mean().item()), 1e-8),
            ),
        )
        eff_noise_std = math.sqrt((1.0 - r2_tr) / r2_tr)
        x_s, y_s = tabular[task_kind][split]
        return RealRotatedTabularTask(x_s, y_s, name=f"{task_kind}_{split}", noise_std=eff_noise_std)
    raise ValueError(f"Unknown task_kind: {task_kind!r}")


def _task_loss_kind(task_kind: str) -> str:
    if task_kind in ("1a", "2hop"):
        return "bce"
    if task_kind == "l5_s5":
        return "ce_groups"
    return "mse"


def _step_budget(task_kind: str, model_tag: str, interface_kind: str) -> int:
    is_frontier_31_32 = model_tag in ("gemma4_31b", "qwen_32b")
    is_frontier_72 = model_tag == "qwen_72b"
    is_heavy = interface_kind in ("deep_softreg", "looped_ntm")

    if task_kind == "1a":
        return 4000
    if task_kind == "c1a":
        if (is_frontier_72 or is_frontier_31_32) and is_heavy:
            return 2500
        return 4000
    if task_kind == "2hop":
        if (is_frontier_72 or is_frontier_31_32) and is_heavy:
            return 3500
        return 6000
    if task_kind in ("l4a", "l4b", "l5_s5"):
        if model_tag == "mt_rope" and task_kind == "l5_s5":
            return 5000
        if (is_frontier_72 or is_frontier_31_32) and is_heavy:
            return 2500
        return 4500
    raise ValueError(f"Unsupported task_kind for step budget: {task_kind!r}")


def _make_train_cfg(
    task_kind: str,
    model_tag: str,
    interface_kind: str,
    dry: bool,
    batch_size: int,
    seed: int = 42,
    rand_pos_max: int = 0,
    save_ckpt_path: Path | None = None,
) -> TrainConfig:
    bs = min(batch_size, 4) if dry else int(batch_size)
    eval_n = 4 if dry else 512
    eval_bs = 4 if dry else min(int(batch_size), 64)
    loss_kind = _task_loss_kind(task_kind)

    if task_kind == "1a":
        min_l, max_l = 2, 8
        eval_ls: tuple[int, ...] = (4, 8) if dry else (4, 8, 12, 20, 30, 60)
    elif task_kind == "2hop":
        min_l, max_l = 2, 6
        eval_ls = (4, 6) if dry else (4, 6, 12, 20, 30)
    elif task_kind == "c1a":
        min_l, max_l = 4, 16
        eval_ls = (8, 16) if dry else (8, 16, 32, 64)
    elif task_kind == "l4a":
        min_l, max_l = (8, 12) if dry else (24, 32)
        eval_ls = (8, 16) if dry else (16, 32, 64, 128)
    elif task_kind == "l4b":
        min_l, max_l = (4, 8) if dry else (8, 24)
        eval_ls = (8, 16) if dry else (16, 32, 64)
    elif task_kind == "l5_s5":
        min_l, max_l = (4, 8) if dry else (4, 16)
        eval_ls = (4, 8) if dry else (4, 8, 12, 16, 24, 32, 64)
    else:
        raise ValueError(f"Unsupported task_kind for TrainConfig: {task_kind!r}")

    steps = _step_budget(task_kind, model_tag, interface_kind)
    total_steps = 3 if dry else steps
    rp = min(rand_pos_max, 32) if (dry and rand_pos_max > 0) else rand_pos_max
    return TrainConfig(
        seed=seed,
        total_steps=total_steps,
        batch_size=bs,
        lr=1e-3,
        warmup_steps=1 if dry else min(500, max(1, total_steps // 10)),
        train_min_len=min_l,
        train_max_len=max_l,
        eval_lengths=eval_ls,
        eval_every=3 if dry else min(1000, total_steps),
        eval_samples_per_length=eval_n,
        eval_batch_size=eval_bs,
        log_every=3 if dry else min(500, total_steps),
        rand_pos_max=rp,
        loss_kind=loss_kind,
        save_checkpoint_path=str(save_ckpt_path) if save_ckpt_path is not None else None,
        grad_accum_steps=1,
    )


def _compute_calib_summary(mean_ref: Tensor, std_ref: Tensor, layer_idx: int) -> dict[str, Any]:
    std_f = std_ref.detach().float()
    mean_f = mean_ref.detach().float()
    std_median = float(std_f.median().item())
    std_max = float(std_f.max().item())
    return {
        "layer_idx": int(layer_idx),
        "mean_abs": float(mean_f.abs().mean().item()),
        "std_mean": float(std_f.mean().item()),
        "std_median": std_median,
        "std_max": std_max,
        "r_out": float(std_max / max(std_median, 1e-8)),
    }


# ---------------------------------------------------------------------------
# Interface builders & checkpoint reload helpers
# ---------------------------------------------------------------------------

def _build_interface_model(
    interface_kind: str,
    backbone: nn.Module,
    task: Any,
    loss_kind: str,
    calib_rms: float,
    seed: int = 42,
    num_registers: int = 8,
    num_passes: int = 3,
    bridge_rank: int = 4,
    tap_local_indices: Sequence[int] | None = None,
) -> nn.Module:
    if interface_kind == "centered6":
        return LinearTransferModel(
            backbone=backbone,
            input_dim=task.input_dim,
            output_dim=task.output_dim,
            stats_matcher=ScalarRMSMatcher(init_rms=calib_rms),
            init_seed=seed,
            loss_kind=loss_kind,
        )
    if interface_kind == "deep_softreg":
        return DeepSoftRegModel(
            backbone=backbone,
            input_dim=task.input_dim,
            output_dim=task.output_dim,
            num_registers=num_registers,
            init_rms=calib_rms,
            tap_local_indices=tap_local_indices,
            init_seed=seed,
            loss_kind=loss_kind,
        )
    if interface_kind == "looped_ntm":
        return LoopedFrozenControllerModel(
            backbone=backbone,
            input_dim=task.input_dim,
            output_dim=task.output_dim,
            num_registers=num_registers,
            num_passes=num_passes,
            bridge_rank=bridge_rank,
            init_rms=calib_rms,
            init_seed=seed,
            loss_kind=loss_kind,
        )
    if interface_kind == "mt_rope":
        return LinearTransferModel(
            backbone=backbone,
            input_dim=task.input_dim,
            output_dim=task.output_dim,
            stats_matcher=None,
            init_seed=seed,
            loss_kind=loss_kind,
        )
    raise ValueError(f"Unknown interface_kind: {interface_kind!r}")


def _load_interface_from_ckpt(
    interface_kind: str,
    backbone: nn.Module,
    task: Any,
    ckpt_path: Path,
    loss_kind: str,
    calib_rms: float = 1.0,
) -> nn.Module:
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Expected trainable checkpoint at {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt["trainable_state_dict"]
    diag = ckpt.get("diagnostics", {})
    num_registers = int(sd["soft_registers"].shape[1]) if "soft_registers" in sd else 8
    num_passes = int(sd["pass_mix_logits"].shape[0]) if "pass_mix_logits" in sd else 3
    bridge_rank = int(sd["bridge_down.weight"].shape[0]) if "bridge_down.weight" in sd else 4
    tap_local_indices = diag.get("tap_local_indices") if isinstance(diag, dict) else None
    model = _build_interface_model(
        interface_kind=interface_kind,
        backbone=backbone,
        task=task,
        loss_kind=loss_kind,
        calib_rms=calib_rms,
        seed=42,
        num_registers=num_registers,
        num_passes=num_passes,
        bridge_rank=bridge_rank,
        tap_local_indices=tap_local_indices,
    )
    model.load_trainable_state_dict(sd)
    return model


# ---------------------------------------------------------------------------
# Compact fp16 depth cache save / load helpers
# ---------------------------------------------------------------------------

def _save_depth_cache(
    cache_path: Path,
    cache: dict[str, Any],
    meta_extra: dict[str, Any],
) -> None:
    """Save compact fp16 (bf16 fallback only if max_abs >= 60000) depth cache."""
    max_abs = max(float(t.abs().max().item()) for t in cache["depths"].values())
    use_bf16 = max_abs >= 60000.0
    storage_dtype = torch.bfloat16 if use_bf16 else torch.float16
    depths_compact = {
        dk: t.detach().cpu().to(dtype=storage_dtype).contiguous()
        for dk, t in cache["depths"].items()
    }
    payload = {
        "depths": depths_compact,
        "norm_depths": list(cache["norm_depths"]),
        "layer_steps": dict(cache["layer_steps"]),
        "n_layers": int(cache["n_layers"]),
        "hidden_dim": int(cache["hidden_dim"]),
        "n_episodes": int(cache["n_episodes"]),
        "selected_positions": list(cache["selected_positions"]),
        "storage_dtype": "bfloat16" if use_bf16 else "float16",
        **meta_extra,
    }
    _atomic_save_pt(cache_path, payload)


def _load_depth_cache(cache_path: Path) -> dict[str, Any]:
    if not cache_path.exists():
        raise FileNotFoundError(f"Missing depth cache at {cache_path}")
    raw = torch.load(cache_path, map_location="cpu", weights_only=False)
    depths_f = {dk: t.float().contiguous() for dk, t in raw["depths"].items()}
    entry_key = "0.00" if "0.00" in depths_f else min(depths_f.keys(), key=lambda k: float(k))
    entry = depths_f[entry_key]
    delta_depths = {dk: (t - entry).contiguous() for dk, t in depths_f.items()}
    return {
        **raw,
        "depths": depths_f,
        "delta_depths": delta_depths,
    }


# ---------------------------------------------------------------------------
# OOM-proof Decoupled 2-Step Zero-Shot Cross-Family Circuit Stitching
# ---------------------------------------------------------------------------

class _ReadoutShell(nn.Module):
    """Lightweight CPU/GPU readout shell carrying only decoder + multi-band weights (zero backbone)."""

    def __init__(
        self,
        decoder: nn.Module,
        proj_out: Tensor | None = None,
        tap_local_indices: list[int] | None = None,
        band_logits: Tensor | None = None,
        rms_eps: float = 1e-6,
    ):
        super().__init__()
        self.decoder = copy.deepcopy(decoder)
        if proj_out is not None:
            self.register_buffer("proj_out", proj_out.detach().clone())
        else:
            self.register_buffer("proj_out", None)
        if tap_local_indices is not None and band_logits is not None:
            self.tap_local_indices = list(tap_local_indices)
            self.band_logits = nn.Parameter(band_logits.detach().clone(), requires_grad=False)
            self.rms_eps = float(rms_eps)


@torch.no_grad()
def evaluate_zero_shot_stitch_decoupled(
    snapshot_dir_a: str | Path,
    slice_bounds_a: tuple[int, int],
    ckpt_path_a: Path,
    interface_a: str,
    calib_rms_a: float,
    split_a: int,
    snapshot_dir_b: str | Path,
    slice_bounds_b: tuple[int, int],
    ckpt_path_b: Path,
    interface_b: str,
    calib_rms_b: float,
    split_b: int,
    task: Any,
    cal_length: int,
    test_length: int,
    device: torch.device | str,
    compute_dtype: torch.dtype,
    mode: str = "pretrained",
    shuffle_seed: int = 42,
    n_cal: int = 256,
    n_test: int = 256,
    batch_size: int = 32,
    trivial_metric: float = 1.0,
    val_frac: float = 0.2,
    alphas: Sequence[float] = (1e-3, 1e-2, 1e-1, 1.0, 1e1, 1e2, 1e3),
) -> dict[str, Any]:
    """Memory-safe decoupled 2-step zero-shot linear circuit stitching (exact parity with
    ``geometry.evaluate_zero_shot_stitch`` while holding at most ONE model on GPU at a time).

    Peak GPU memory: ``max(mem(A), mem(B))`` (<= 25 GB for Gemma-4-31B 24L <-> Qwen-32B 26L).
    In Step 3 (direction B -> A), loads ONLY ``second_a`` (half of A) when ``mode == 'pretrained'``.
    """
    if n_cal < 2 or n_test < 1 or batch_size < 1:
        raise ValueError(f"Invalid counts: n_cal={n_cal}, n_test={n_test}, batch_size={batch_size}")

    dev = torch.device(device)
    loss_kind = str(getattr(task, "loss_kind", "mse"))
    task_id = task.name if hasattr(task, "name") else type(task).__name__
    n_cal_batches = max(1, math.ceil(n_cal / batch_size))
    n_test_batches = max(1, math.ceil(n_test / batch_size))

    # Pre-sample deterministic calibration & test batches on CPU (exact same seeds as geometry.py)
    cal_batches: list[TaskBatch] = []
    for bi in range(n_cal_batches):
        cur_bs = min(batch_size, n_cal - bi * batch_size)
        if cur_bs <= 0:
            break
        seed = derive_seed(f"exp5_stitch::{task_id}::cal::{cal_length}::{bi}")
        cal_batches.append(task.sample(batch_size=cur_bs, length=cal_length, seed=seed))

    test_batches: list[TaskBatch] = []
    for bi in range(n_test_batches):
        cur_bs = min(batch_size, n_test - bi * batch_size)
        if cur_bs <= 0:
            break
        seed = derive_seed(f"exp5_stitch::{task_id}::test::{test_length}::{bi}")
        test_batches.append(task.sample(batch_size=cur_bs, length=test_length, seed=seed))

    T_cal = int(cal_batches[0].inputs.shape[1])
    T_te = int(test_batches[0].inputs.shape[1])

    # ---- Step 1: Model A ONLY on GPU ----
    slice_a = FrozenHFSlice.from_pretrained_selective(
        snapshot_dir_a,
        start=slice_bounds_a[0],
        end=slice_bounds_a[1],
        compute_dtype=compute_dtype,
        mode=mode,
        shuffle_seed=shuffle_seed,
        grad_checkpointing=False,
        device=dev,
    )
    model_a = _load_interface_from_ckpt(interface_a, slice_a, task, ckpt_path_a, loss_kind, calib_rms=calib_rms_a).to(dev)
    model_a.eval()

    n_layers_a = len(slice_a.layers)
    steps_a = {0, split_a, n_layers_a}
    if _is_deep_soft_reg(model_a):
        steps_a |= {int(i) + 1 for i in model_a.tap_local_indices}

    cal_a_entry, cal_a_mid, cal_a_readout = [], [], []
    test_a_entry, test_a_mid = [], []
    intact_a_sum = 0.0
    total_test = 0

    try:
        for batch in cal_batches:
            bdev = TaskBatch(batch.inputs.to(dev), batch.targets.to(dev), batch.mask.to(dev), batch.length)
            cap = _run_model_capture_layer_steps(model_a, bdev, steps_a)
            cal_a_entry.append(cap[0].cpu())
            cal_a_mid.append(cap[split_a].cpu())
            cal_a_readout.append(_model_readout_from_captured(model_a, cap, n_layers_a, T_cal).cpu())

        for batch in test_batches:
            bdev = TaskBatch(batch.inputs.to(dev), batch.targets.to(dev), batch.mask.to(dev), batch.length)
            cap = _run_model_capture_layer_steps(model_a, bdev, steps_a)
            preds_a = _decode_from_backbone_exit(model_a, _model_readout_from_captured(model_a, cap, n_layers_a, T_te))
            err_sum, n_b = _batch_task_error(preds_a, batch, loss_kind, task)
            intact_a_sum += err_sum
            total_test += n_b
            test_a_entry.append(cap[0].cpu())
            test_a_mid.append(cap[split_a].cpu())

        shell_a = _ReadoutShell(
            decoder=model_a.decoder,
            proj_out=getattr(model_a, "proj_out", None),
            tap_local_indices=list(model_a.tap_local_indices) if _is_deep_soft_reg(model_a) else None,
            band_logits=model_a.band_logits if _is_deep_soft_reg(model_a) else None,
            rms_eps=float(getattr(model_a, "rms_eps", 1e-6)),
        )
    finally:
        del model_a, slice_a
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    Za_entry = torch.cat(cal_a_entry, dim=0)
    Za_mid = torch.cat(cal_a_mid, dim=0)
    Za_readout = torch.cat(cal_a_readout, dim=0)
    del cal_a_entry, cal_a_mid, cal_a_readout
    P_a = int(Za_entry.shape[1]) - T_cal
    if P_a < 0:
        raise RuntimeError(f"Negative prefix length inferred for A: P_a={P_a}")
    prefix_a_mid_cpu = Za_mid[:1, :P_a, :].clone() if P_a > 0 else None

    # ---- Step 2: Model B ONLY on GPU (cal B + Ridge fits + intact B + all A -> B evals) ----
    slice_b = FrozenHFSlice.from_pretrained_selective(
        snapshot_dir_b,
        start=slice_bounds_b[0],
        end=slice_bounds_b[1],
        compute_dtype=compute_dtype,
        mode=mode,
        shuffle_seed=shuffle_seed,
        grad_checkpointing=False,
        device=dev,
    )
    model_b = _load_interface_from_ckpt(interface_b, slice_b, task, ckpt_path_b, loss_kind, calib_rms=calib_rms_b).to(dev)
    model_b.eval()

    n_layers_b = len(slice_b.layers)
    steps_b = {0, split_b, n_layers_b}
    if _is_deep_soft_reg(model_b):
        steps_b |= {int(i) + 1 for i in model_b.tap_local_indices}
    _, second_b = _split_backbone_halves(model_b.backbone, split_b)

    cal_b_entry, cal_b_mid, cal_b_readout = [], [], []
    test_b_entry, test_b_mid = [], []
    sums: dict[str, float] = {
        "intact_a": intact_a_sum,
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

    try:
        for batch in cal_batches:
            bdev = TaskBatch(batch.inputs.to(dev), batch.targets.to(dev), batch.mask.to(dev), batch.length)
            cap = _run_model_capture_layer_steps(model_b, bdev, steps_b)
            cal_b_entry.append(cap[0].cpu())
            cal_b_mid.append(cap[split_b].cpu())
            cal_b_readout.append(_model_readout_from_captured(model_b, cap, n_layers_b, T_cal).cpu())

        Zb_entry = torch.cat(cal_b_entry, dim=0)
        Zb_mid = torch.cat(cal_b_mid, dim=0)
        Zb_readout = torch.cat(cal_b_readout, dim=0)
        del cal_b_entry, cal_b_mid, cal_b_readout

        P_b = int(Zb_entry.shape[1]) - T_cal
        if P_b < 0:
            raise RuntimeError(f"Negative prefix length inferred for B: P_b={P_b}")
        same_prefix = (P_a == 0 and P_b == 0)
        prefix_b_mid = Zb_mid[:1, :P_b, :].to(dev) if P_b > 0 else None

        def _fit_dir(z_se: Tensor, z_sm: Tensor, z_dm: Tensor, z_dr: Tensor) -> dict[str, dict[str, Any]]:
            if same_prefix:
                sm_aln, se_aln, dm_aln = z_sm, z_se, z_dm
            else:
                sm_aln, se_aln, dm_aln = z_sm[:, -T_cal:, :], z_se[:, -T_cal:, :], z_dm[:, -T_cal:, :]
            return {
                "stitched": fit_closed_form_ridge_stitch(sm_aln, dm_aln, val_frac=val_frac, alphas=alphas),
                "bypass_first_half": fit_closed_form_ridge_stitch(se_aln, dm_aln, val_frac=val_frac, alphas=alphas),
                "bypass_second_half": fit_closed_form_ridge_stitch(
                    z_sm[:, -T_cal:, :], z_dr, val_frac=val_frac, alphas=alphas
                ),
                "episode_shuffled": fit_closed_form_ridge_stitch(
                    torch.roll(sm_aln, shifts=1, dims=0), dm_aln, val_frac=val_frac, alphas=alphas
                ),
            }

        fits_ab = _fit_dir(Za_entry, Za_mid, Zb_mid, Zb_readout)
        fits_ba = _fit_dir(Zb_entry, Zb_mid, Za_mid, Za_readout)
        del Za_entry, Za_mid, Za_readout, Zb_entry, Zb_mid, Zb_readout

        maps_ab = {k: (v["S"].to(dev), v["b"].to(dev)) for k, v in fits_ab.items()}

        def _apply_finish(
            h_src: Tensor,
            S_mat: Tensor,
            b_vec: Tensor,
            dst_second: nn.Module,
            dst_shell: nn.Module,
            split_dst: int,
            dst_prefix_mid: Tensor | None,
            t_data: int,
        ) -> Tensor:
            if same_prefix:
                h_mapped = F.linear(h_src.float(), S_mat, b_vec)
            else:
                h_data = F.linear(h_src[:, -t_data:, :].float(), S_mat, b_vec)
                if dst_prefix_mid is not None:
                    h_mapped = torch.cat([dst_prefix_mid.expand(h_data.shape[0], -1, -1), h_data], dim=1)
                else:
                    h_mapped = h_data
            h_readout = _run_second_half_and_readout(dst_second, dst_shell, split_dst, h_mapped, t_data)
            return _decode_from_backbone_exit(dst_shell, h_readout)

        for bi, batch in enumerate(test_batches):
            bdev = TaskBatch(batch.inputs.to(dev), batch.targets.to(dev), batch.mask.to(dev), batch.length)
            cap_b = _run_model_capture_layer_steps(model_b, bdev, steps_b)
            preds_b = _decode_from_backbone_exit(model_b, _model_readout_from_captured(model_b, cap_b, n_layers_b, T_te))
            sums["intact_b"] += _batch_task_error(preds_b, batch, loss_kind, task)[0]
            test_b_entry.append(cap_b[0].cpu())
            test_b_mid.append(cap_b[split_b].cpu())

            ha_ent = test_a_entry[bi].to(dev)
            ha_mid = test_a_mid[bi].to(dev)
            p_ab = _apply_finish(ha_mid, *maps_ab["stitched"], second_b, model_b, split_b, prefix_b_mid, T_te)
            p_ab_b1 = _apply_finish(ha_ent, *maps_ab["bypass_first_half"], second_b, model_b, split_b, prefix_b_mid, T_te)
            p_ab_b2 = _decode_from_backbone_exit(
                model_b, F.linear(ha_mid[:, -T_te:, :].float(), *maps_ab["bypass_second_half"])
            )
            p_ab_sh = _apply_finish(ha_mid, *maps_ab["episode_shuffled"], second_b, model_b, split_b, prefix_b_mid, T_te)
            sums["ab_stitched"] += _batch_task_error(p_ab, batch, loss_kind, task)[0]
            sums["ab_bypass_first_half"] += _batch_task_error(p_ab_b1, batch, loss_kind, task)[0]
            sums["ab_bypass_second_half"] += _batch_task_error(p_ab_b2, batch, loss_kind, task)[0]
            sums["ab_episode_shuffled"] += _batch_task_error(p_ab_sh, batch, loss_kind, task)[0]
    finally:
        del test_a_entry, test_a_mid, second_b, model_b, slice_b
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    # ---- Step 3: ONLY second_a on GPU (half of A for pretrained; single-model A for row_shuffle) ----
    if mode == "pretrained":
        full_a_ref: FrozenHFSlice | None = None
        second_a = FrozenHFSlice.from_pretrained_selective(
            snapshot_dir_a,
            start=slice_bounds_a[0] + split_a,
            end=slice_bounds_a[1],
            compute_dtype=compute_dtype,
            mode="pretrained",
            grad_checkpointing=False,
            device=dev,
        )
    else:
        # Preserve exact local-index row_shuffle permutations across [s_a, e_a]
        full_a_ref = FrozenHFSlice.from_pretrained_selective(
            snapshot_dir_a,
            start=slice_bounds_a[0],
            end=slice_bounds_a[1],
            compute_dtype=compute_dtype,
            mode=mode,
            shuffle_seed=shuffle_seed,
            grad_checkpointing=False,
            device=dev,
        )
        _, second_a = _split_backbone_halves(full_a_ref, split_a)

    shell_a = shell_a.to(dev).eval()
    prefix_a_mid = prefix_a_mid_cpu.to(dev) if prefix_a_mid_cpu is not None else None
    maps_ba = {k: (v["S"].to(dev), v["b"].to(dev)) for k, v in fits_ba.items()}

    try:
        for bi, batch in enumerate(test_batches):
            hb_ent = test_b_entry[bi].to(dev)
            hb_mid = test_b_mid[bi].to(dev)
            p_ba = _apply_finish(hb_mid, *maps_ba["stitched"], second_a, shell_a, split_a, prefix_a_mid, T_te)
            p_ba_b1 = _apply_finish(hb_ent, *maps_ba["bypass_first_half"], second_a, shell_a, split_a, prefix_a_mid, T_te)
            p_ba_b2 = _decode_from_backbone_exit(
                shell_a, F.linear(hb_mid[:, -T_te:, :].float(), *maps_ba["bypass_second_half"])
            )
            p_ba_sh = _apply_finish(hb_mid, *maps_ba["episode_shuffled"], second_a, shell_a, split_a, prefix_a_mid, T_te)
            sums["ba_stitched"] += _batch_task_error(p_ba, batch, loss_kind, task)[0]
            sums["ba_bypass_first_half"] += _batch_task_error(p_ba_b1, batch, loss_kind, task)[0]
            sums["ba_bypass_second_half"] += _batch_task_error(p_ba_b2, batch, loss_kind, task)[0]
            sums["ba_episode_shuffled"] += _batch_task_error(p_ba_sh, batch, loss_kind, task)[0]
    finally:
        del test_b_entry, test_b_mid, maps_ba, shell_a, second_a, full_a_ref
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    denom = float(max(total_test, 1))
    intact_a = sums["intact_a"] / denom
    intact_b = sums["intact_b"] / denom

    def _pack_direction(prefix_key: str, fits: dict[str, dict[str, Any]], intact_dst: float) -> dict[str, Any]:
        stitched_m = sums[f"{prefix_key}_stitched"] / denom
        b1_m = sums[f"{prefix_key}_bypass_first_half"] / denom
        b2_m = sums[f"{prefix_key}_bypass_second_half"] / denom
        sh_m = sums[f"{prefix_key}_episode_shuffled"] / denom
        main_summary = _compute_stitch_summary_metrics(stitched_m, intact_dst, intact_a, intact_b, trivial_metric)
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


# ---------------------------------------------------------------------------
# Model & Phase Specifications
# ---------------------------------------------------------------------------

def _model_specs(dry: bool) -> dict[str, dict[str, Any]]:
    return {
        "qwen_0p5b": {
            "tag": "qwen_0p5b",
            "phase": "5a_small_mid",
            "repo_id": "Qwen/Qwen2.5-0.5B",
            "arch": "qwen2",
            "synth_seed": 5101,
            "parity_layers": [0, 1],
            "probe_passages": 4 if dry else 64,
            "core_slice_len": 2 if dry else 6,
            "deep_slice_len": 4 if dry else 12,
            "loop_slice_len": 2 if dry else 6,
            "bs_core": 64,
            "bs_deep": 64,
            "bs_loop": 64,
            "grad_ckpt_deep": False,
            "grad_ckpt_loop": False,
            "centered6_arms": [
                {"name": "qwen_0p5b_c1a_centered6", "task_kind": "c1a", "zs_tabular": True,
                 "save_ckpt": "qwen_0p5b_c1a_centered6.pt", "export_cache": "qwen_0p5b_c1a.pt"},
                {"name": "qwen_0p5b_2hop_centered6", "task_kind": "2hop"},
                {"name": "qwen_0p5b_l4a_centered6", "task_kind": "l4a", "save_ckpt": "qwen_0p5b_l4a_centered6.pt"},
                {"name": "qwen_0p5b_l4b_centered6", "task_kind": "l4b",
                 "save_ckpt": "qwen_0p5b_l4b_centered6.pt", "export_cache": "qwen_0p5b_l4b.pt"},
                {"name": "qwen_0p5b_l5_s5_centered6", "task_kind": "l5_s5", "save_ckpt": "qwen_0p5b_l5_s5_centered6.pt"},
            ],
            "centered6_rs_arms": [],
            "deep_arms": [
                {"name": "qwen_0p5b_c1a_deep_softreg", "task_kind": "c1a", "zs_tabular": True,
                 "save_ckpt": "qwen_0p5b_c1a_deep_softreg.pt", "export_cache": "qwen_0p5b_c1a_deep_softreg.pt"},
                {"name": "qwen_0p5b_2hop_deep_softreg", "task_kind": "2hop"},
                {"name": "qwen_0p5b_l4a_deep_softreg", "task_kind": "l4a"},
                {"name": "qwen_0p5b_l4b_deep_softreg", "task_kind": "l4b",
                 "save_ckpt": "qwen_0p5b_l4b_deep_softreg.pt", "export_cache": "qwen_0p5b_l4b_deep_softreg.pt"},
                {"name": "qwen_0p5b_l5_s5_deep_softreg", "task_kind": "l5_s5"},
            ],
            "deep_rs_arms": [],
            "loop_arms": [
                {"name": "qwen_0p5b_2hop_looped_ntm", "task_kind": "2hop"},
                {"name": "qwen_0p5b_l4a_looped_ntm", "task_kind": "l4a"},
                {"name": "qwen_0p5b_l4b_looped_ntm", "task_kind": "l4b"},
                {"name": "qwen_0p5b_l5_s5_looped_ntm", "task_kind": "l5_s5"},
            ],
            "loop_rs_arms": [
                {"name": "qwen_0p5b_2hop_looped_ntm_row_shuffle", "task_kind": "2hop"},
                {"name": "qwen_0p5b_l5_s5_looped_ntm_row_shuffle", "task_kind": "l5_s5"},
            ],
            "mech_suites": [],
        },
        "qwen_7b": {
            "tag": "qwen_7b",
            "phase": "5a_small_mid",
            "repo_id": "Qwen/Qwen2.5-7B",
            "arch": "qwen2",
            "synth_seed": 5102,
            "parity_layers": [0, 1],
            "probe_passages": 4 if dry else 64,
            "core_slice_len": 2 if dry else 6,
            "deep_slice_len": 4 if dry else 14,
            "loop_slice_len": 2 if dry else 6,
            "bs_core": 64,
            "bs_deep": 64,
            "bs_loop": 64,
            "grad_ckpt_deep": False,
            "grad_ckpt_loop": False,
            "centered6_arms": [
                {"name": "qwen_7b_c1a_centered6", "task_kind": "c1a", "zs_tabular": True,
                 "save_ckpt": "qwen_7b_c1a_centered6.pt", "export_cache": "qwen_7b_c1a.pt"},
                {"name": "qwen_7b_2hop_centered6", "task_kind": "2hop"},
                {"name": "qwen_7b_l4a_centered6", "task_kind": "l4a", "save_ckpt": "qwen_7b_l4a_centered6.pt"},
                {"name": "qwen_7b_l4b_centered6", "task_kind": "l4b",
                 "save_ckpt": "qwen_7b_l4b_centered6.pt", "export_cache": "qwen_7b_l4b.pt"},
                {"name": "qwen_7b_l5_s5_centered6", "task_kind": "l5_s5", "save_ckpt": "qwen_7b_l5_s5_centered6.pt"},
            ],
            "centered6_rs_arms": [
                {"name": "qwen_7b_c1a_centered6_row_shuffle", "task_kind": "c1a",
                 "save_ckpt": "qwen_7b_c1a_centered6_row_shuffle.pt", "export_cache": "qwen_7b_c1a_row_shuffle.pt"},
                {"name": "qwen_7b_l4b_centered6_row_shuffle", "task_kind": "l4b",
                 "save_ckpt": "qwen_7b_l4b_centered6_row_shuffle.pt", "export_cache": "qwen_7b_l4b_row_shuffle.pt"},
            ],
            "deep_arms": [
                {"name": "qwen_7b_c1a_deep_softreg", "task_kind": "c1a", "zs_tabular": True,
                 "save_ckpt": "qwen_7b_c1a_deep_softreg.pt", "export_cache": "qwen_7b_c1a_deep_softreg.pt"},
                {"name": "qwen_7b_2hop_deep_softreg", "task_kind": "2hop"},
                {"name": "qwen_7b_l4a_deep_softreg", "task_kind": "l4a"},
                {"name": "qwen_7b_l4b_deep_softreg", "task_kind": "l4b",
                 "save_ckpt": "qwen_7b_l4b_deep_softreg.pt", "export_cache": "qwen_7b_l4b_deep_softreg.pt"},
                {"name": "qwen_7b_l5_s5_deep_softreg", "task_kind": "l5_s5"},
            ],
            "deep_rs_arms": [],
            "loop_arms": [
                {"name": "qwen_7b_2hop_looped_ntm", "task_kind": "2hop"},
                {"name": "qwen_7b_l4a_looped_ntm", "task_kind": "l4a"},
                {"name": "qwen_7b_l4b_looped_ntm", "task_kind": "l4b"},
                {"name": "qwen_7b_l5_s5_looped_ntm", "task_kind": "l5_s5"},
            ],
            "loop_rs_arms": [],
            "mech_suites": [],
        },
        "gemma4_12b": {
            "tag": "gemma4_12b",
            "phase": "5a_small_mid",
            "repo_id": "google/gemma-4-12B",
            "arch": "gemma4_unified",
            "synth_seed": 5103,
            "parity_layers": [4, 5],
            "probe_passages": 4 if dry else 64,
            "core_slice_len": 2 if dry else 6,
            "deep_slice_len": 4 if dry else 24,
            "loop_slice_len": 2 if dry else 6,
            "bs_core": 64,
            "bs_deep": 64,
            "bs_loop": 64,
            "grad_ckpt_deep": False,
            "grad_ckpt_loop": False,
            "centered6_arms": [
                {"name": "gemma4_12b_c1a_centered6", "task_kind": "c1a", "zs_tabular": True,
                 "save_ckpt": "gemma4_12b_c1a_centered6.pt", "export_cache": "gemma4_12b_c1a.pt"},
                {"name": "gemma4_12b_2hop_centered6", "task_kind": "2hop"},
                {"name": "gemma4_12b_l4a_centered6", "task_kind": "l4a", "save_ckpt": "gemma4_12b_l4a_centered6.pt"},
                {"name": "gemma4_12b_l4b_centered6", "task_kind": "l4b",
                 "save_ckpt": "gemma4_12b_l4b_centered6.pt", "export_cache": "gemma4_12b_l4b.pt"},
                {"name": "gemma4_12b_l5_s5_centered6", "task_kind": "l5_s5", "save_ckpt": "gemma4_12b_l5_s5_centered6.pt"},
            ],
            "centered6_rs_arms": [
                {"name": "gemma4_12b_c1a_centered6_row_shuffle", "task_kind": "c1a",
                 "save_ckpt": "gemma4_12b_c1a_centered6_row_shuffle.pt", "export_cache": "gemma4_12b_c1a_row_shuffle.pt"},
                {"name": "gemma4_12b_l4b_centered6_row_shuffle", "task_kind": "l4b",
                 "save_ckpt": "gemma4_12b_l4b_centered6_row_shuffle.pt", "export_cache": "gemma4_12b_l4b_row_shuffle.pt"},
            ],
            "deep_arms": [
                {"name": "gemma4_12b_c1a_deep_softreg", "task_kind": "c1a", "zs_tabular": True,
                 "save_ckpt": "gemma4_12b_c1a_deep_softreg.pt", "export_cache": "gemma4_12b_c1a_deep_softreg.pt"},
                {"name": "gemma4_12b_2hop_deep_softreg", "task_kind": "2hop"},
                {"name": "gemma4_12b_l4a_deep_softreg", "task_kind": "l4a"},
                {"name": "gemma4_12b_l4b_deep_softreg", "task_kind": "l4b",
                 "save_ckpt": "gemma4_12b_l4b_deep_softreg.pt", "export_cache": "gemma4_12b_l4b_deep_softreg.pt"},
                {"name": "gemma4_12b_l5_s5_deep_softreg", "task_kind": "l5_s5"},
            ],
            "deep_rs_arms": [],
            "loop_arms": [
                {"name": "gemma4_12b_2hop_looped_ntm", "task_kind": "2hop"},
                {"name": "gemma4_12b_l4a_looped_ntm", "task_kind": "l4a"},
                {"name": "gemma4_12b_l4b_looped_ntm", "task_kind": "l4b"},
                {"name": "gemma4_12b_l5_s5_looped_ntm", "task_kind": "l5_s5"},
            ],
            "loop_rs_arms": [],
            "mech_suites": [],
        },
        "gemma4_31b": {
            "tag": "gemma4_31b",
            "phase": "5b_frontier_31b_32b",
            "repo_id": "google/gemma-4-31B",
            "arch": "gemma4",
            "synth_seed": 5201,
            "parity_layers": [4, 5],
            "probe_passages": 4 if dry else 32,
            "core_slice_len": 2 if dry else 6,
            "deep_slice_len": 4 if dry else 24,
            "loop_slice_len": 2 if dry else 6,
            "bs_core": 64,
            "bs_deep": 32,
            "bs_loop": 32,
            "grad_ckpt_deep": True,
            "grad_ckpt_loop": False,
            "centered6_arms": [
                {"name": "gemma4_31b_1a_centered6", "task_kind": "1a"},
                {"name": "gemma4_31b_c1a_centered6", "task_kind": "c1a", "zs_tabular": True,
                 "save_ckpt": "gemma4_31b_c1a_centered6.pt", "export_cache": "gemma4_31b_c1a.pt"},
                {"name": "gemma4_31b_l4a_centered6", "task_kind": "l4a", "save_ckpt": "gemma4_31b_l4a_centered6.pt"},
                {"name": "gemma4_31b_l4b_centered6", "task_kind": "l4b",
                 "save_ckpt": "gemma4_31b_l4b_centered6.pt", "export_cache": "gemma4_31b_l4b.pt"},
                {"name": "gemma4_31b_l5_s5_centered6", "task_kind": "l5_s5", "save_ckpt": "gemma4_31b_l5_s5_centered6.pt"},
            ],
            "centered6_rs_arms": [
                {"name": "gemma4_31b_c1a_centered6_row_shuffle", "task_kind": "c1a",
                 "save_ckpt": "gemma4_31b_c1a_centered6_row_shuffle.pt", "export_cache": "gemma4_31b_c1a_row_shuffle.pt"},
                {"name": "gemma4_31b_l4b_centered6_row_shuffle", "task_kind": "l4b",
                 "save_ckpt": "gemma4_31b_l4b_centered6_row_shuffle.pt", "export_cache": "gemma4_31b_l4b_row_shuffle.pt"},
            ],
            "deep_arms": [
                {"name": "gemma4_31b_c1a_deep_softreg", "task_kind": "c1a", "zs_tabular": True,
                 "save_ckpt": "gemma4_31b_c1a_deep_softreg.pt", "export_cache": "gemma4_31b_c1a_deep_softreg.pt"},
                {"name": "gemma4_31b_2hop_deep_softreg", "task_kind": "2hop"},
                {"name": "gemma4_31b_l4a_deep_softreg", "task_kind": "l4a"},
                {"name": "gemma4_31b_l4b_deep_softreg", "task_kind": "l4b",
                 "save_ckpt": "gemma4_31b_l4b_deep_softreg.pt", "export_cache": "gemma4_31b_l4b_deep_softreg.pt"},
                {"name": "gemma4_31b_l5_s5_deep_softreg", "task_kind": "l5_s5"},
            ],
            "deep_rs_arms": [
                {"name": "gemma4_31b_c1a_deep_softreg_row_shuffle", "task_kind": "c1a",
                 "save_ckpt": "gemma4_31b_c1a_deep_softreg_row_shuffle.pt",
                 "export_cache": "gemma4_31b_c1a_deep_softreg_row_shuffle.pt"},
                {"name": "gemma4_31b_l5_s5_deep_softreg_row_shuffle", "task_kind": "l5_s5"},
            ],
            "loop_arms": [
                {"name": "gemma4_31b_2hop_looped_ntm", "task_kind": "2hop"},
                {"name": "gemma4_31b_l4a_looped_ntm", "task_kind": "l4a"},
                {"name": "gemma4_31b_l4b_looped_ntm", "task_kind": "l4b"},
                {"name": "gemma4_31b_l5_s5_looped_ntm", "task_kind": "l5_s5"},
            ],
            "loop_rs_arms": [
                {"name": "gemma4_31b_2hop_looped_ntm_row_shuffle", "task_kind": "2hop"},
                {"name": "gemma4_31b_l5_s5_looped_ntm_row_shuffle", "task_kind": "l5_s5"},
            ],
            "mech_suites": [],
        },
        "qwen_32b": {
            "tag": "qwen_32b",
            "phase": "5b_frontier_31b_32b",
            "repo_id": "Qwen/Qwen2.5-32B",
            "arch": "qwen2",
            "synth_seed": 5202,
            "parity_layers": [0, 1],
            "probe_passages": 4 if dry else 32,
            "core_slice_len": 2 if dry else 6,
            "deep_slice_len": 4 if dry else 26,
            "loop_slice_len": 2 if dry else 6,
            "bs_core": 64,
            "bs_deep": 32,
            "bs_loop": 32,
            "grad_ckpt_deep": True,
            "grad_ckpt_loop": False,
            "centered6_arms": [
                {"name": "qwen_32b_1a_centered6", "task_kind": "1a"},
                {"name": "qwen_32b_c1a_centered6", "task_kind": "c1a", "zs_tabular": True,
                 "save_ckpt": "qwen_32b_c1a_centered6.pt", "export_cache": "qwen_32b_c1a.pt"},
                {"name": "qwen_32b_l4a_centered6", "task_kind": "l4a", "save_ckpt": "qwen_32b_l4a_centered6.pt"},
                {"name": "qwen_32b_l4b_centered6", "task_kind": "l4b",
                 "save_ckpt": "qwen_32b_l4b_centered6.pt", "export_cache": "qwen_32b_l4b.pt"},
                {"name": "qwen_32b_l5_s5_centered6", "task_kind": "l5_s5", "save_ckpt": "qwen_32b_l5_s5_centered6.pt"},
            ],
            "centered6_rs_arms": [
                {"name": "qwen_32b_c1a_centered6_row_shuffle", "task_kind": "c1a",
                 "save_ckpt": "qwen_32b_c1a_centered6_row_shuffle.pt", "export_cache": "qwen_32b_c1a_row_shuffle.pt"},
                {"name": "qwen_32b_l4b_centered6_row_shuffle", "task_kind": "l4b",
                 "save_ckpt": "qwen_32b_l4b_centered6_row_shuffle.pt", "export_cache": "qwen_32b_l4b_row_shuffle.pt"},
            ],
            "deep_arms": [
                {"name": "qwen_32b_c1a_deep_softreg", "task_kind": "c1a", "zs_tabular": True,
                 "save_ckpt": "qwen_32b_c1a_deep_softreg.pt", "export_cache": "qwen_32b_c1a_deep_softreg.pt"},
                {"name": "qwen_32b_2hop_deep_softreg", "task_kind": "2hop"},
                {"name": "qwen_32b_l4a_deep_softreg", "task_kind": "l4a"},
                {"name": "qwen_32b_l4b_deep_softreg", "task_kind": "l4b",
                 "save_ckpt": "qwen_32b_l4b_deep_softreg.pt", "export_cache": "qwen_32b_l4b_deep_softreg.pt"},
                {"name": "qwen_32b_l5_s5_deep_softreg", "task_kind": "l5_s5"},
            ],
            "deep_rs_arms": [
                {"name": "qwen_32b_c1a_deep_softreg_row_shuffle", "task_kind": "c1a",
                 "save_ckpt": "qwen_32b_c1a_deep_softreg_row_shuffle.pt",
                 "export_cache": "qwen_32b_c1a_deep_softreg_row_shuffle.pt"},
                {"name": "qwen_32b_l5_s5_deep_softreg_row_shuffle", "task_kind": "l5_s5"},
            ],
            "loop_arms": [
                {"name": "qwen_32b_2hop_looped_ntm", "task_kind": "2hop"},
                {"name": "qwen_32b_l4a_looped_ntm", "task_kind": "l4a"},
                {"name": "qwen_32b_l4b_looped_ntm", "task_kind": "l4b"},
                {"name": "qwen_32b_l5_s5_looped_ntm", "task_kind": "l5_s5"},
            ],
            "loop_rs_arms": [
                {"name": "qwen_32b_2hop_looped_ntm_row_shuffle", "task_kind": "2hop"},
                {"name": "qwen_32b_l5_s5_looped_ntm_row_shuffle", "task_kind": "l5_s5"},
            ],
            "mech_suites": [],
        },
        "qwen_72b": {
            "tag": "qwen_72b",
            "phase": "5c_frontier_72b",
            "repo_id": "Qwen/Qwen2.5-72B",
            "arch": "qwen2",
            "synth_seed": 5301,
            "parity_layers": [2, 3] if dry else [38, 39],
            "probe_passages": 4 if dry else 24,
            "core_slice_len": 2 if dry else 6,
            "deep_slice_len": 4 if dry else 20,
            "loop_slice_len": 2 if dry else 6,
            "bs_core": 64,
            "bs_deep": 32,
            "bs_loop": 32,
            "grad_ckpt_deep": True,
            "grad_ckpt_loop": True,
            "centered6_arms": [
                {"name": "qwen_72b_1a_centered6", "task_kind": "1a"},
                {"name": "qwen_72b_c1a_centered6", "task_kind": "c1a", "zs_tabular": True,
                 "save_ckpt": "qwen_72b_c1a_centered6.pt", "export_cache": "qwen_72b_c1a.pt"},
                {"name": "qwen_72b_l4a_centered6", "task_kind": "l4a", "save_ckpt": "qwen_72b_l4a_centered6.pt"},
                {"name": "qwen_72b_l4b_centered6", "task_kind": "l4b",
                 "save_ckpt": "qwen_72b_l4b_centered6.pt", "export_cache": "qwen_72b_l4b.pt"},
                {"name": "qwen_72b_l5_s5_centered6", "task_kind": "l5_s5", "save_ckpt": "qwen_72b_l5_s5_centered6.pt"},
            ],
            "centered6_rs_arms": [
                {"name": "qwen_72b_c1a_centered6_row_shuffle", "task_kind": "c1a",
                 "save_ckpt": "qwen_72b_c1a_centered6_row_shuffle.pt", "export_cache": "qwen_72b_c1a_row_shuffle.pt"},
                {"name": "qwen_72b_l4b_centered6_row_shuffle", "task_kind": "l4b",
                 "save_ckpt": "qwen_72b_l4b_centered6_row_shuffle.pt", "export_cache": "qwen_72b_l4b_row_shuffle.pt"},
            ],
            "deep_arms": [
                {"name": "qwen_72b_c1a_deep_softreg", "task_kind": "c1a", "zs_tabular": True,
                 "save_ckpt": "qwen_72b_c1a_deep_softreg.pt", "export_cache": "qwen_72b_c1a_deep_softreg.pt"},
                {"name": "qwen_72b_2hop_deep_softreg", "task_kind": "2hop"},
                {"name": "qwen_72b_l4a_deep_softreg", "task_kind": "l4a"},
                {"name": "qwen_72b_l4b_deep_softreg", "task_kind": "l4b",
                 "save_ckpt": "qwen_72b_l4b_deep_softreg.pt", "export_cache": "qwen_72b_l4b_deep_softreg.pt"},
                {"name": "qwen_72b_l5_s5_deep_softreg", "task_kind": "l5_s5"},
            ],
            "deep_rs_arms": [
                {"name": "qwen_72b_l5_s5_deep_softreg_row_shuffle", "task_kind": "l5_s5"},
            ],
            "loop_arms": [
                {"name": "qwen_72b_2hop_looped_ntm", "task_kind": "2hop"},
                {"name": "qwen_72b_l4a_looped_ntm", "task_kind": "l4a"},
                {"name": "qwen_72b_l4b_looped_ntm", "task_kind": "l4b"},
                {"name": "qwen_72b_l5_s5_looped_ntm", "task_kind": "l5_s5"},
            ],
            "loop_rs_arms": [
                {"name": "qwen_72b_l5_s5_looped_ntm_row_shuffle", "task_kind": "l5_s5"},
            ],
            "mech_suites": [
                {
                    "name": "c1a_qwen_72b_mech",
                    "task_kind": "c1a",
                    "probe_task_kind": "c1_linear",
                    "ckpt": "qwen_72b_c1a_centered6.pt",
                    "ab_lengths": [16, 32, 64],
                    "ab_ks": (1, 2, 4, 8),
                },
                {
                    "name": "l4b_qwen_72b_mech",
                    "task_kind": "l4b",
                    "probe_task_kind": "c1_linear",
                    "ckpt": "qwen_72b_l4b_centered6.pt",
                    "ab_lengths": [16, 32, 64],
                    "ab_ks": (1, 2, 4, 8),
                },
            ],
        },
    }


def _phase_models(phase: str) -> list[str]:
    mapping = {
        "5a_small_mid": ["qwen_0p5b", "qwen_7b", "gemma4_12b"],
        "5b_frontier_31b_32b": ["gemma4_31b", "qwen_32b"],
        "5c_frontier_72b": ["qwen_72b"],
    }
    return mapping[phase]


# ---------------------------------------------------------------------------
# Streamed Model Preparation (Parity, Full-Depth Probe, Slice Selection, Calib)
# ---------------------------------------------------------------------------

def _get_or_calibrate_stats_exp5(
    tag: str,
    snapshot_dir: Path,
    tokenizer: Any,
    layer_idx: int,
    out_dir: Path,
    device: torch.device,
    compute_dtype: torch.dtype,
    dry: bool,
    resume: bool,
) -> tuple[Tensor, Tensor]:
    cache_path = out_dir / "probes" / f"{tag}_calib_L{layer_idx}.pt"
    if resume and cache_path.exists():
        blob = torch.load(cache_path, map_location="cpu", weights_only=False)
        return blob["mean_ref"].float(), blob["std_ref"].float()
    texts = CALIBRATION_TEXTS[:4] if dry else CALIBRATION_TEXTS
    t0 = time.time()
    mean_ref, std_ref = calibrate_layer_stats_streamed(
        model_id_or_dir=snapshot_dir,
        tokenizer=tokenizer,
        layer_idx=layer_idx,
        device=device,
        compute_dtype=compute_dtype,
        texts=texts,
        skip_bos=True,
    )
    _atomic_save_pt(cache_path, {"mean_ref": mean_ref.cpu(), "std_ref": std_ref.cpu(), "layer_idx": int(layer_idx)})
    print(
        f"[Exp5 Calib:{tag}] L{layer_idx} ({time.time() - t0:.2f}s) "
        f"std_median={std_ref.median().item():.4f} std_max={std_ref.max().item():.4f}",
        flush=True,
    )
    return mean_ref, std_ref


def _prepare_model_exp5(
    mspec: dict[str, Any],
    source_dir_or_id: str | Path,
    tokenizer: Any,
    out_dir: Path,
    exp4_probes_dir: Path | None,
    device: torch.device,
    compute_dtype: torch.dtype,
    dry: bool,
    resume: bool,
) -> dict[str, Any]:
    tag = mspec["tag"]
    with _SafetensorsCheckpoint(source_dir_or_id) as ckpt:
        assert ckpt.snapshot_dir is not None
        snapshot_dir = ckpt.snapshot_dir

    top_cfg = AutoConfig.from_pretrained(str(snapshot_dir))
    text_cfg = top_cfg.get_text_config() if hasattr(top_cfg, "get_text_config") else getattr(top_cfg, "text_config", top_cfg)
    hidden_dim = int(text_cfg.hidden_size)
    intermediate_dim = int(text_cfg.intermediate_size)
    num_layers = int(text_cfg.num_hidden_layers)
    num_heads = int(text_cfg.num_attention_heads)
    rope_base = _extract_rope_base(top_cfg)

    # 1. Strict 2-layer Gate-3 real-weights parity check (NEVER > 2 layers!)
    parity_layers = list(mspec["parity_layers"])
    assert len(parity_layers) == 2, f"Parity check must use exactly 2 layers, got {parity_layers}"
    parity_diff = verify_slice_parity_real_weights(
        model_id_or_dir=snapshot_dir,
        layer_indices=parity_layers,
        device=device,
        compute_dtype=compute_dtype,
    )
    tol = 1e-5 if compute_dtype == torch.float32 else 1e-4
    assert parity_diff < tol, f"Parity diff {parity_diff:.3e} >= {tol:.1e}"
    print(
        f"[Exp5 Prep:{tag}] model={mspec['repo_id']} layers={num_layers} H={hidden_dim} "
        f"heads={num_heads} rope_base={rope_base:g} parity{parity_layers}={parity_diff:.3e}",
        flush=True,
    )

    # 2. Full-depth English head probe (reuse from --exp4-probes-dir ONLY if full-depth coverage exists!)
    probe_path = out_dir / "probes" / f"{tag}_english_probe.json"
    required_layers = set(range(num_layers))

    def _probe_covers_full_depth(p_obj: dict[str, Any]) -> bool:
        probed = {int(L) for L in p_obj.get("layer_indices", [])}
        return required_layers.issubset(probed) and int(p_obj.get("n_heads", -1)) == num_heads

    if not probe_path.exists() and exp4_probes_dir is not None and tag in EXP4_REUSABLE_PROBES:
        fname = EXP4_REUSABLE_PROBES[tag]
        for cand in (exp4_probes_dir / fname, exp4_probes_dir / "probes" / fname):
            if cand.exists():
                cand_probe = json.loads(cand.read_text(encoding="utf-8"))
                if _probe_covers_full_depth(cand_probe):
                    probe_path.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(cand, probe_path)
                    print(f"[Exp5 Probe:{tag}] reused full-depth Exp 4 probe from {cand}", flush=True)
                    break
                else:
                    n_cov = len({int(L) for L in cand_probe.get("layer_indices", [])})
                    print(
                        f"[Exp5 Probe:{tag}] Exp 4 probe {cand.name} covers only {n_cov}/{num_layers} layers; "
                        "will run full-depth streamed probe.",
                        flush=True,
                    )

    probe: dict[str, Any] | None = None
    if probe_path.exists():
        cand_probe = json.loads(probe_path.read_text(encoding="utf-8"))
        if _probe_covers_full_depth(cand_probe):
            probe = cand_probe

    if probe is None:
        t_p = time.time()
        rep_len = 8 if dry else 50
        n_pass = int(mspec["probe_passages"])
        probe = probe_english_heads_streamed(
            model_id_or_dir=snapshot_dir,
            tokenizer=tokenizer,
            layer_indices=list(range(num_layers)),
            device=device,
            compute_dtype=compute_dtype,
            n_passages=n_pass,
            repeat_len=rep_len,
        )
        probe["model_id"] = f"synthetic_{tag}" if dry else mspec["repo_id"]
        probe["num_hidden_layers"] = num_layers
        probe["wall_s"] = round(time.time() - t_p, 2)
        _atomic_write_json(probe_path, probe)
        top_ind = sorted(probe["heads"], key=lambda h: -h["induction"])[:3]
        top_str = ", ".join(f"L{h['layer']}H{h['head']}={h['induction']:.3f}" for h in top_ind)
        print(
            f"[Exp5 Probe:{tag}] saved {probe_path.name} ({num_layers}L, {probe['wall_s']}s) "
            f"top_ind=[{top_str}]",
            flush=True,
        )

    # 3. Fixed margin-aware slice selection: core (6L), deep (12L-26L), looped (6L or 12L)
    core_sel = select_circuit_slice(
        probe,
        slice_len=int(mspec["core_slice_len"]),
        min_frac=0.15,
        max_frac=0.90,
        post_margin=2,
        pre_margin=1,
    )
    core_slice = (int(core_sel["start"]), int(core_sel["end"]))

    deep_sel = select_circuit_slice(
        probe,
        slice_len=int(mspec["deep_slice_len"]),
        min_frac=0.15,
        max_frac=0.90,
        post_margin=2,
        pre_margin=1,
    )
    deep_slice = (int(deep_sel["start"]), int(deep_sel["end"]))

    loop_len = int(mspec["loop_slice_len"])
    loop_start = core_slice[0]
    loop_end = min(loop_start + loop_len - 1, num_layers - 1)
    if loop_end - loop_start + 1 < loop_len:
        loop_start = max(0, loop_end - loop_len + 1)
    loop_slice = (int(loop_start), int(loop_end))

    # 4. Universal ScalarRMSMatcher streamed calibration at core_start, deep_start, and loop_start
    core_mean, core_std = _get_or_calibrate_stats_exp5(
        tag, snapshot_dir, tokenizer, core_slice[0], out_dir, device, compute_dtype, dry, resume
    )
    core_calib = _compute_calib_summary(core_mean, core_std, core_slice[0])

    if deep_slice[0] == core_slice[0]:
        deep_calib = dict(core_calib)
    else:
        deep_mean, deep_std = _get_or_calibrate_stats_exp5(
            tag, snapshot_dir, tokenizer, deep_slice[0], out_dir, device, compute_dtype, dry, resume
        )
        deep_calib = _compute_calib_summary(deep_mean, deep_std, deep_slice[0])

    if loop_slice[0] == core_slice[0]:
        loop_calib = dict(core_calib)
    elif loop_slice[0] == deep_slice[0]:
        loop_calib = dict(deep_calib)
    else:
        loop_mean, loop_std = _get_or_calibrate_stats_exp5(
            tag, snapshot_dir, tokenizer, loop_slice[0], out_dir, device, compute_dtype, dry, resume
        )
        loop_calib = _compute_calib_summary(loop_mean, loop_std, loop_slice[0])

    print(
        f"[Exp5 Slices:{tag}] core=L{core_slice[0]}-{core_slice[1]} (rms={core_calib['std_median']:.4f}) "
        f"deep=L{deep_slice[0]}-{deep_slice[1]} (rms={deep_calib['std_median']:.4f}) "
        f"loop=L{loop_slice[0]}-{loop_slice[1]} (rms={loop_calib['std_median']:.4f})",
        flush=True,
    )

    model_meta = {
        "model_id": f"synthetic_{tag}" if dry else mspec["repo_id"],
        "arch": mspec["arch"],
        "phase": mspec["phase"],
        "hidden_dim": hidden_dim,
        "intermediate_dim": intermediate_dim,
        "num_layers": num_layers,
        "num_heads": num_heads,
        "rope_base": rope_base,
        "parity_layers": parity_layers,
        "parity_max_abs_diff": parity_diff,
        "core_slice": list(core_slice),
        "core_slice_selection": core_sel,
        "deep_slice": list(deep_slice),
        "deep_slice_selection": deep_sel,
        "loop_slice": list(loop_slice),
        "core_calib_stats": core_calib,
        "deep_calib_stats": deep_calib,
        "loop_calib_stats": loop_calib,
        "model_complete": False,
    }
    return {
        "snapshot_dir": snapshot_dir,
        "probe": probe,
        "probe_path": probe_path,
        "core_slice": core_slice,
        "deep_slice": deep_slice,
        "loop_slice": loop_slice,
        "core_rms": float(core_calib["std_median"]),
        "deep_rms": float(deep_calib["std_median"]),
        "loop_rms": float(loop_calib["std_median"]),
        "model_meta": model_meta,
    }


# ---------------------------------------------------------------------------
# Baselines, Scratch Anchor, Arm Execution, ZS Tabular, Mech & Geometry
# ---------------------------------------------------------------------------

def _run_s5_baseline(out_dir: Path, dry: bool, resume: bool) -> None:
    base_dir = out_dir / "baselines"
    base_dir.mkdir(parents=True, exist_ok=True)
    out_path = base_dir / "l5_s5.json"
    if resume and out_path.exists():
        return
    t0 = time.time()
    task = S5StateTrackingTask(k_items=5)
    lengths = (4, 8) if dry else (4, 8, 12, 16, 24, 32, 64)
    n_samples, bs = (4, 4) if dry else (512, 64)
    res = eval_s5_analytical_baselines(task, lengths=lengths, samples_per_length=n_samples, batch_size=bs)
    _atomic_write_json(
        out_path,
        {
            "task": "l5_s5",
            "k_items": task.k_items,
            "samples_per_length": n_samples,
            "batch_size": bs,
            "wall_s": round(time.time() - t0, 2),
            "by_length": res,
        },
    )
    print(f"[Exp5 Baselines] saved {out_path.name} ({time.time() - t0:.2f}s)", flush=True)


def _eval_zs_tabular_live(
    arm_name: str,
    phase: str,
    model_tag: str,
    model: nn.Module,
    tabular: dict[str, dict[str, tuple[Tensor, Tensor]]],
    device: torch.device,
    dry: bool,
    eval_bs: int,
) -> dict[str, Any]:
    ev_lens = (8, 16) if dry else (16, 32, 64)
    ev_n = 4 if dry else 512
    bs = 4 if dry else min(eval_bs, 64)
    t0 = time.time()
    per_ds: dict[str, Any] = {}
    for ds_name in REAL_DATASETS:
        ds_task = _make_task(ds_name, tabular=tabular, split="test")
        errs, details = evaluate_lengths(
            model=model,
            task=ds_task,
            lengths=ev_lens,
            batch_size=bs,
            samples_per_length=ev_n,
            device=device,
            return_details=True,
        )
        per_ds[ds_name] = {"per_length_mse_second_half": errs, "details": details}
        print(
            f"  [Exp5 ZS-Tabular:{arm_name} -> {ds_name}] "
            + " ".join(f"L{k}={v:.4f}" for k, v in errs.items()),
            flush=True,
        )
    return {
        "name": f"zs_{arm_name}_real_tabular",
        "arm": arm_name,
        "phase": phase,
        "model_tag": model_tag,
        "eval_lengths": list(ev_lens),
        "samples_per_length": ev_n,
        "wall_s": round(time.time() - t0, 2),
        "datasets": per_ds,
    }


def _extract_and_save_cache(
    model: nn.Module,
    task_kind: str,
    cache_path: Path,
    device: torch.device,
    dry: bool,
    meta_extra: dict[str, Any],
) -> None:
    task = _make_task(task_kind)
    n_ep = 8 if dry else 128
    length = 8 if dry else 32
    bs = 4 if dry else 32
    cache = extract_model_depth_caches(
        model=model,
        task=task,
        length=length,
        n_episodes=n_ep,
        device=device,
        eval_tag="exp5_geom",
        split="test",
        batch_size=bs,
        norm_depths=NORM_DEPTHS,
    )
    _save_depth_cache(cache_path, cache, meta_extra=meta_extra)
    sz_mb = cache_path.stat().st_size / (1024.0 * 1024.0)
    print(f"  [Exp5 Cache] saved {cache_path.name} ({sz_mb:.2f} MB, N={n_ep}, L={length})", flush=True)


def _train_and_eval_arm(
    arm_name: str,
    phase: str,
    model_tag: str,
    model_id: str,
    rope_base: float,
    task_kind: str,
    interface_kind: str,
    backbone: nn.Module,
    backbone_mode: str,
    slice_indices: list[int] | None,
    calib_rms: float,
    save_ckpt_name: str | None,
    export_cache_name: str | None,
    zs_tabular: bool,
    tabular: dict[str, dict[str, tuple[Tensor, Tensor]]] | None,
    out_dir: Path,
    device: torch.device,
    dry: bool,
    batch_size: int,
    seed: int = 42,
    rand_pos_max: int = 0,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    task = _make_task(task_kind)
    loss_kind = _task_loss_kind(task_kind)
    ckpt_path = (out_dir / "ckpts" / save_ckpt_name) if save_ckpt_name else None
    cfg = _make_train_cfg(
        task_kind=task_kind,
        model_tag=model_tag,
        interface_kind=interface_kind,
        dry=dry,
        batch_size=batch_size,
        seed=seed,
        rand_pos_max=rand_pos_max,
        save_ckpt_path=ckpt_path,
    )
    model = _build_interface_model(
        interface_kind=interface_kind,
        backbone=backbone,
        task=task,
        loss_kind=loss_kind,
        calib_rms=calib_rms,
        seed=seed,
    )
    print(
        f"\n=== [{arm_name}] phase={phase} task={task_kind} iface={interface_kind} mode={backbone_mode} "
        f"rms={calib_rms:.4f} bs={cfg.batch_size} steps={cfg.total_steps} "
        f"trainable={model.trainable_param_count():,} frozen={model.frozen_param_count():,} ===",
        flush=True,
    )

    zs_payload: dict[str, Any] | None = None
    regime_eval: dict[str, Any] | None = None
    s5_details: dict[str, Any] | None = None
    try:
        res = train_transfer(model, task, cfg, device=device, verbose=True)
        if task_kind == "l4a":
            regime_eval = eval_l4_slds_model_regimes(
                model=model,
                task=task,
                lengths=cfg.eval_lengths,
                samples_per_length=cfg.eval_samples_per_length,
                device=device,
                batch_size=cfg.eval_batch_size,
            )
            max_l = str(cfg.eval_lengths[-1])
            rm = regime_eval[max_l]
            def _fmt(v: float | None) -> str:
                return f"{v:.4f}" if isinstance(v, (int, float)) else "n/a"
            print(
                f"  [Exp5 L4-A Regimes:{arm_name} L={max_l}] "
                f"sh={_fmt(rm['mse_second_half'])} stay={_fmt(rm['mse_stay'])} "
                f"sw={_fmt(rm['mse_switch'])} reentry={_fmt(rm['mse_reentry_1_3'])}",
                flush=True,
            )
        if task_kind == "l5_s5":
            s5_details = eval_s5_model_details(
                model=model,
                task=task,
                lengths=cfg.eval_lengths,
                samples_per_length=cfg.eval_samples_per_length,
                device=device,
                batch_size=cfg.eval_batch_size,
            )
            max_l = str(cfg.eval_lengths[-1])
            sm = s5_details[max_l]
            print(
                f"  [Exp5 S5 Details:{arm_name} L={max_l}] "
                f"slot_err_sh={sm['slot_err_second_half']:.4f} "
                f"exact_sh={sm['exact_state_acc_second_half']:.4f} t50={sm['horizon_t50']}",
                flush=True,
            )
        if zs_tabular:
            assert tabular is not None
            zs_payload = _eval_zs_tabular_live(
                arm_name=arm_name,
                phase=phase,
                model_tag=model_tag,
                model=model,
                tabular=tabular,
                device=device,
                dry=dry,
                eval_bs=cfg.eval_batch_size,
            )
        if export_cache_name is not None:
            _extract_and_save_cache(
                model=model,
                task_kind=task_kind,
                cache_path=out_dir / "geometry" / "caches" / export_cache_name,
                device=device,
                dry=dry,
                meta_extra={
                    "model_tag": model_tag,
                    "task_kind": task_kind,
                    "interface_kind": interface_kind,
                    "backbone_mode": backbone_mode,
                    "slice_indices": slice_indices,
                },
            )
    finally:
        # Never call backbone.to("cpu") — keep FrozenHFSlice on device for the slice group!
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    payload: dict[str, Any] = {
        "arm": arm_name,
        "phase": phase,
        "model_tag": model_tag,
        "model_id": model_id,
        "task_kind": task_kind,
        "interface_kind": interface_kind,
        "backbone_mode": backbone_mode,
        "calib_rms": float(calib_rms),
        "seed": seed,
        "rope_base": rope_base,
        "slice_indices": slice_indices,
        **res,
    }
    if regime_eval is not None:
        payload["regime_eval"] = regime_eval
    if s5_details is not None:
        payload["s5_details"] = s5_details
    return payload, zs_payload


def _run_s5_mt_rope_anchor(
    out_dir: Path,
    device: torch.device,
    dry: bool,
    resume: bool,
    meta: dict[str, Any],
) -> None:
    arm_name = "l5_s5_mt_rope_randpos"
    arm_path = out_dir / "arms" / f"{arm_name}.json"
    if resume and arm_path.exists():
        print(f"[Exp5] Skipping scratch anchor {arm_name} (exists)", flush=True)
        return
    mt_h, mt_heads, mt_i = (64, 4, 128) if dry else (256, 8, 1024)
    rope_base = 500_000.0
    bb = RoPETransformer(
        hidden_dim=mt_h,
        num_layers=4,
        n_heads=mt_heads,
        intermediate_dim=mt_i,
        rope_base=rope_base,
        init_seed=42,
        freeze=False,
    )
    try:
        payload, _ = _train_and_eval_arm(
            arm_name=arm_name,
            phase="5a_small_mid",
            model_tag="mt_rope",
            model_id=f"MT-RoPE-4L-h{mt_h}-base{int(rope_base)}",
            rope_base=rope_base,
            task_kind="l5_s5",
            interface_kind="mt_rope",
            backbone=bb,
            backbone_mode="trainable_scratch",
            slice_indices=None,
            calib_rms=1.0,
            save_ckpt_name=None,
            export_cache_name=None,
            zs_tabular=False,
            tabular=None,
            out_dir=out_dir,
            device=device,
            dry=dry,
            batch_size=64,
            seed=42,
            rand_pos_max=128,
        )
        _atomic_write_json(arm_path, payload)
        _rebuild_summary(out_dir, meta)
    finally:
        del bb
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


def _run_mech_suite_exp5(
    mech_spec: dict[str, Any],
    phase: str,
    model_tag: str,
    core_slice: FrozenHFSlice,
    calib_rms: float,
    english_probe: dict[str, Any],
    out_dir: Path,
    device: torch.device,
    dry: bool,
) -> dict[str, Any]:
    t0 = time.time()
    task_kind = mech_spec["task_kind"]
    task = _make_task(task_kind)
    loss_kind = _task_loss_kind(task_kind)
    ckpt_path = out_dir / "ckpts" / mech_spec["ckpt"]

    mdl = _load_interface_from_ckpt(
        interface_kind="centered6",
        backbone=core_slice,
        task=task,
        ckpt_path=ckpt_path,
        loss_kind=loss_kind,
        calib_rms=calib_rms,
    ).to(device)

    payload: dict[str, Any] = {
        "name": mech_spec["name"],
        "phase": phase,
        "model_tag": model_tag,
        "task_kind": task_kind,
        "ckpt": str(ckpt_path),
        "slice_indices": list(core_slice.layer_indices),
    }
    try:
        p_len, p_n, p_bs = (8, 4, 4) if dry else (32, 64, 16)
        print(
            f"[Exp5 Mech:{mech_spec['name']}] continuous attention probe "
            f"(kind={mech_spec['probe_task_kind']}, L={p_len}, N={p_n})...",
            flush=True,
        )
        payload["continuous_attention"] = probe_continuous_task_attention(
            model=mdl,
            task=task,
            english_probe=english_probe,
            device=device,
            task_kind=mech_spec["probe_task_kind"],
            length=p_len,
            n_samples=p_n,
            batch_size=p_bs,
            seed=23456,
        )

        ab_lens = [8, 16] if dry else list(mech_spec["ab_lengths"])
        ks = (1, 2) if dry else tuple(mech_spec["ab_ks"])
        n_draws, eval_n, eval_bs = (2, 4, 4) if dry else (10, 256, 32)
        print(
            f"[Exp5 Mech:{mech_spec['name']}] causal head ablation "
            f"(lengths={ab_lens}, ks={ks}, draws={n_draws}, N={eval_n})...",
            flush=True,
        )
        payload["ablation"] = run_causal_head_ablation(
            model=mdl,
            task=task,
            english_probe=english_probe,
            eval_lengths=ab_lens,
            device=device,
            ks=ks,
            n_rand_draws=n_draws,
            eval_samples=eval_n,
            eval_batch_size=eval_bs,
            ablation_modes=("zero", "mean"),
            seed=42,
        )
    finally:
        del mdl
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    payload["wall_s"] = round(time.time() - t0, 2)
    print(f"[Exp5 Mech:{mech_spec['name']}] done ({payload['wall_s']}s)", flush=True)
    return payload


def _compute_metric3_for_model(
    tag: str,
    phase: str,
    out_dir: Path,
    dry: bool,
    resume: bool,
) -> Path:
    out_path = out_dir / "geometry" / f"metric3_{tag}.json"
    if resume and out_path.exists():
        print(f"[Exp5 Metric3] Skipping {out_path.name} (exists)", flush=True)
        return out_path

    t0 = time.time()
    ckpts_dir = out_dir / "ckpts"
    caches_dir = out_dir / "geometry" / "caches"
    n_draws = 30 if dry else 500

    # 1. Cross-task subspace enrichment across c1a <-> l4a <-> l4b <-> l5_s5 (centered6)
    in_weights: dict[str, Tensor] = {}
    out_weights: dict[str, Tensor] = {}
    for tk in METRIC3_TASKS:
        cp = ckpts_dir / f"{tag}_{tk}_centered6.pt"
        if not cp.exists():
            raise FileNotFoundError(f"Metric 3 requires checkpoint {cp}")
        sd = torch.load(cp, map_location="cpu", weights_only=False)["trainable_state_dict"]
        in_weights[tk] = sd["input_enc.weight"].float()   # [H, in_dim]
        out_weights[tk] = sd["decoder.weight"].float()    # [out_dim, H]

    subspace_enrichment: dict[str, dict[str, Any]] = {"input_enc": {}, "decoder": {}}
    for t1, t2 in combinations(METRIC3_TASKS, 2):
        pkey = f"{t1}_vs_{t2}"
        subspace_enrichment["input_enc"][pkey] = compute_subspace_enrichment(
            in_weights[t1], in_weights[t2], n_haar_draws=n_draws, seed=derive_seed(f"m3_in::{tag}::{pkey}") % (2**31 - 1)
        )
        subspace_enrichment["decoder"][pkey] = compute_subspace_enrichment(
            out_weights[t1], out_weights[t2], n_haar_draws=n_draws, seed=derive_seed(f"m3_out::{tag}::{pkey}") % (2**31 - 1)
        )

    # 2. Roy-Vetterli effective rank across depths for centered6 & deep_softreg (c1a & l4b)
    effective_rank: dict[str, dict[str, Any]] = {}
    for task_k in ("c1a", "l4b"):
        for iface_label, suffix in (("centered6", ""), ("deep_softreg", "_deep_softreg")):
            cp = caches_dir / f"{tag}_{task_k}{suffix}.pt"
            if not cp.exists():
                continue
            cache = _load_depth_cache(cp)
            key = f"{task_k}_{iface_label}"
            by_depth_pd: dict[str, Any] = {}
            by_depth_raw: dict[str, Any] = {}
            for dk, h_t in cache["depths"].items():
                by_depth_pd[dk] = compute_effective_rank(prepare_readout_matrix(h_t, pos_demeaned=True))
                by_depth_raw[dk] = compute_effective_rank(prepare_readout_matrix(h_t, pos_demeaned=False))
            effective_rank[key] = {
                "pos_demeaned": by_depth_pd,
                "raw_readout": by_depth_raw,
                "layer_steps": cache["layer_steps"],
            }

    # 3. Optional Kendall's W across English induction + C1a + L4-B mech attention scores (72B)
    kendall_w: dict[str, Any] | None = None
    c1a_mech_p = out_dir / "mech" / f"c1a_{tag}_mech.json"
    l4b_mech_p = out_dir / "mech" / f"l4b_{tag}_mech.json"
    if c1a_mech_p.exists() and l4b_mech_p.exists():
        m_c1a = json.loads(c1a_mech_p.read_text(encoding="utf-8"))["continuous_attention"]["heads"]
        m_l4b = json.loads(l4b_mech_p.read_text(encoding="utf-8"))["continuous_attention"]["heads"]
        map_c1a = {(int(r["layer"]), int(r["head"])): r for r in m_c1a}
        map_l4b = {(int(r["layer"]), int(r["head"])): r for r in m_l4b}
        common = sorted(set(map_c1a.keys()) & set(map_l4b.keys()))
        if len(common) >= 2:
            mat = torch.tensor(
                [
                    [float(map_c1a[lh]["english_induction"]) for lh in common],
                    [float(map_c1a[lh]["y_slot_raw_awcos"]) for lh in common],
                    [float(map_l4b[lh]["y_slot_raw_awcos"]) for lh in common],
                ],
                dtype=torch.float64,
            )
            kendall_w = compute_kendall_w(mat, n_perm=100 if dry else 1000, seed=42)
            kendall_w["tasks"] = ["english_induction", "c1a_y_slot_raw_awcos", "l4b_y_slot_raw_awcos"]

    payload: dict[str, Any] = {
        "name": f"metric3_{tag}",
        "phase": phase,
        "model_tag": tag,
        "tasks": list(METRIC3_TASKS),
        "subspace_enrichment": subspace_enrichment,
        "effective_rank": effective_rank,
        "wall_s": round(time.time() - t0, 2),
    }
    if kendall_w is not None:
        payload["kendall_w"] = kendall_w

    _atomic_write_json(out_path, payload)
    print(f"[Exp5 Metric3:{tag}] saved {out_path.name} ({payload['wall_s']}s)", flush=True)
    return out_path


# ---------------------------------------------------------------------------
# Slice-group runner (supports resume, cache backfill, zs_tabular backfill)
# ---------------------------------------------------------------------------

def _run_slice_group(
    group_label: str,
    arms: list[dict[str, Any]],
    interface_kind: str,
    backbone_mode: str,
    slice_bounds: tuple[int, int],
    calib_rms: float,
    grad_checkpointing: bool,
    batch_size: int,
    snapshot_dir: Path,
    tag: str,
    phase: str,
    model_id: str,
    rope_base: float,
    tabular: dict[str, dict[str, tuple[Tensor, Tensor]]] | None,
    out_dir: Path,
    device: torch.device,
    compute_dtype: torch.dtype,
    dry: bool,
    resume: bool,
    meta: dict[str, Any],
    mech_suites: list[dict[str, Any]] | None = None,
    english_probe: dict[str, Any] | None = None,
    existing_slice: FrozenHFSlice | None = None,
) -> None:
    if not arms and not mech_suites:
        return
    arms_dir = out_dir / "arms"
    evals_dir = out_dir / "evals"
    mech_dir = out_dir / "mech"
    ckpts_dir = out_dir / "ckpts"
    caches_dir = out_dir / "geometry" / "caches"

    def _arm_needs_work(a: dict[str, Any]) -> bool:
        if not (resume and (arms_dir / f"{a['name']}.json").exists()):
            return True
        if a.get("zs_tabular") and not (resume and (evals_dir / f"zs_{a['name']}_real_tabular.json").exists()):
            return True
        if a.get("export_cache") and not (resume and (caches_dir / a["export_cache"]).exists()):
            return True
        if a.get("save_ckpt") and not (resume and (ckpts_dir / a["save_ckpt"]).exists()):
            return True
        return False

    pending_arms = any(_arm_needs_work(a) for a in arms)
    pending_mech = any(
        not (resume and (mech_dir / f"{m['name']}.json").exists()) for m in (mech_suites or [])
    )
    if not pending_arms and not pending_mech:
        return

    owns_slice = existing_slice is None
    if existing_slice is not None:
        slice_mod = existing_slice
        slice_mod.grad_checkpointing = bool(grad_checkpointing)
    else:
        slice_mod = FrozenHFSlice.from_pretrained_selective(
            snapshot_dir,
            start=slice_bounds[0],
            end=slice_bounds[1],
            compute_dtype=compute_dtype,
            mode=backbone_mode,
            shuffle_seed=42,
            grad_checkpointing=grad_checkpointing,
            device=device,
        )

    try:
        for a in arms:
            aname = a["name"]
            arm_path = arms_dir / f"{aname}.json"
            zs_flag = bool(a.get("zs_tabular", False))
            zs_path = evals_dir / f"zs_{aname}_real_tabular.json"
            cache_name = a.get("export_cache")
            cache_path = (caches_dir / cache_name) if cache_name else None
            ckpt_name = a.get("save_ckpt")
            ckpt_path = (ckpts_dir / ckpt_name) if ckpt_name else None

            need_train = not (resume and arm_path.exists()) or (
                ckpt_path is not None and not (resume and ckpt_path.exists())
            )
            if need_train:
                payload, zs_payload = _train_and_eval_arm(
                    arm_name=aname,
                    phase=phase,
                    model_tag=tag,
                    model_id=model_id,
                    rope_base=rope_base,
                    task_kind=a["task_kind"],
                    interface_kind=interface_kind,
                    backbone=slice_mod,
                    backbone_mode=backbone_mode,
                    slice_indices=list(slice_mod.layer_indices),
                    calib_rms=calib_rms,
                    save_ckpt_name=ckpt_name,
                    export_cache_name=cache_name,
                    zs_tabular=zs_flag,
                    tabular=tabular,
                    out_dir=out_dir,
                    device=device,
                    dry=dry,
                    batch_size=batch_size,
                )
                _atomic_write_json(arm_path, payload)
                if zs_payload is not None:
                    _atomic_write_json(zs_path, zs_payload)
                _rebuild_summary(out_dir, meta)
            else:
                print(f"[Exp5] Skipping arm {aname} (exists)", flush=True)
                need_zs = zs_flag and not zs_path.exists()
                need_cache = cache_path is not None and not cache_path.exists()
                if need_zs or need_cache:
                    assert ckpt_path is not None, f"Checkpoint required to backfill {aname}"
                    task = _make_task(a["task_kind"])
                    loss_kind = _task_loss_kind(a["task_kind"])
                    mdl = _load_interface_from_ckpt(
                        interface_kind=interface_kind,
                        backbone=slice_mod,
                        task=task,
                        ckpt_path=ckpt_path,
                        loss_kind=loss_kind,
                        calib_rms=calib_rms,
                    ).to(device)
                    try:
                        if need_zs:
                            assert tabular is not None
                            zs_payload = _eval_zs_tabular_live(
                                arm_name=aname,
                                phase=phase,
                                model_tag=tag,
                                model=mdl,
                                tabular=tabular,
                                device=device,
                                dry=dry,
                                eval_bs=min(batch_size, 64),
                            )
                            _atomic_write_json(zs_path, zs_payload)
                        if need_cache and cache_path is not None:
                            _extract_and_save_cache(
                                model=mdl,
                                task_kind=a["task_kind"],
                                cache_path=cache_path,
                                device=device,
                                dry=dry,
                                meta_extra={
                                    "model_tag": tag,
                                    "task_kind": a["task_kind"],
                                    "interface_kind": interface_kind,
                                    "backbone_mode": backbone_mode,
                                    "slice_indices": list(slice_mod.layer_indices),
                                },
                            )
                    finally:
                        del mdl
                        gc.collect()
                        if device.type == "cuda":
                            torch.cuda.empty_cache()
                    _rebuild_summary(out_dir, meta)

        for m_spec in (mech_suites or []):
            mname = m_spec["name"]
            mpath = mech_dir / f"{mname}.json"
            if resume and mpath.exists():
                print(f"[Exp5] Skipping mech {mname} (exists)", flush=True)
                continue
            assert english_probe is not None
            prev_gc = slice_mod.grad_checkpointing
            slice_mod.grad_checkpointing = False
            try:
                mpayload = _run_mech_suite_exp5(
                    mech_spec=m_spec,
                    phase=phase,
                    model_tag=tag,
                    core_slice=slice_mod,
                    calib_rms=calib_rms,
                    english_probe=english_probe,
                    out_dir=out_dir,
                    device=device,
                    dry=dry,
                )
            finally:
                slice_mod.grad_checkpointing = prev_gc
            _atomic_write_json(mpath, mpayload)
            _rebuild_summary(out_dir, meta)
    finally:
        if owns_slice:
            del slice_mod
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Per-Model Execution
# ---------------------------------------------------------------------------

def _expected_model_artifacts(mspec: dict[str, Any]) -> dict[str, Any]:
    tag = mspec["tag"]
    arms: list[str] = []
    evals: list[str] = []
    caches: list[str] = []
    ckpts: list[str] = []
    for key in ("centered6_arms", "centered6_rs_arms", "deep_arms", "deep_rs_arms", "loop_arms", "loop_rs_arms"):
        for a in mspec[key]:
            arms.append(a["name"])
            if a.get("zs_tabular"):
                evals.append(f"zs_{a['name']}_real_tabular")
            if a.get("export_cache"):
                caches.append(a["export_cache"])
            if a.get("save_ckpt"):
                ckpts.append(a["save_ckpt"])
    mech = [m["name"] for m in mspec["mech_suites"]]
    return {
        "probe": f"{tag}_english_probe",
        "arms": list(dict.fromkeys(arms)),
        "evals": list(dict.fromkeys(evals)),
        "mech": list(dict.fromkeys(mech)),
        "caches": list(dict.fromkeys(caches)),
        "ckpts": list(dict.fromkeys(ckpts)),
        "metric3": f"metric3_{tag}",
    }


def _is_model_complete_on_disk(
    tag: str,
    existing_model_meta: dict[str, Any] | None,
    out_dir: Path,
) -> bool:
    if not existing_model_meta or not existing_model_meta.get("model_complete"):
        return False
    exp = existing_model_meta.get("expected_artifacts")
    if not isinstance(exp, dict):
        return False
    probe_name = exp.get("probe")
    if probe_name and not (out_dir / "probes" / f"{probe_name}.json").exists():
        return False
    for name in exp.get("arms", []):
        if not (out_dir / "arms" / f"{name}.json").exists():
            return False
    for name in exp.get("evals", []):
        if not (out_dir / "evals" / f"{name}.json").exists():
            return False
    for name in exp.get("mech", []):
        if not (out_dir / "mech" / f"{name}.json").exists():
            return False
    for cname in exp.get("caches", []):
        if not (out_dir / "geometry" / "caches" / cname).exists():
            return False
    for kname in exp.get("ckpts", []):
        if not (out_dir / "ckpts" / kname).exists():
            return False
    m3 = exp.get("metric3")
    if m3 and not (out_dir / "geometry" / f"{m3}.json").exists():
        return False
    return True


def _run_model(
    mspec: dict[str, Any],
    args: argparse.Namespace,
    out_dir: Path,
    exp4_probes_dir: Path | None,
    device: torch.device,
    compute_dtype: torch.dtype,
    tabular: dict[str, dict[str, tuple[Tensor, Tensor]]] | None,
    meta: dict[str, Any],
    source_cache: dict[str, tuple[str | Path, Any]],
    phase_tmp_dir: Path | None,
) -> dict[str, Any]:
    tag = mspec["tag"]
    phase = mspec["phase"]
    dry = args.dryrun_synthetic
    resume = args.resume

    if resume and _is_model_complete_on_disk(tag, meta.get(tag), out_dir):
        print(f"[Exp5] Skipping completed model {tag} (--resume; all artifacts verified on disk)", flush=True)
        return meta[tag]

    if tag in source_cache:
        source_dir_or_id, tokenizer = source_cache[tag]
    elif dry:
        assert phase_tmp_dir is not None
        source_dir_or_id, tokenizer = _build_synthetic_model_dir(
            tag=tag, arch=mspec["arch"], seed=int(mspec["synth_seed"]), base_tmp=phase_tmp_dir
        )
        source_cache[tag] = (source_dir_or_id, tokenizer)
    else:
        source_dir_or_id = mspec["repo_id"]
        tokenizer = AutoTokenizer.from_pretrained(mspec["repo_id"])
        source_cache[tag] = (source_dir_or_id, tokenizer)

    prep = _prepare_model_exp5(
        mspec=mspec,
        source_dir_or_id=source_dir_or_id,
        tokenizer=tokenizer,
        out_dir=out_dir,
        exp4_probes_dir=exp4_probes_dir,
        device=device,
        compute_dtype=compute_dtype,
        dry=dry,
        resume=resume,
    )
    snapshot_dir: Path = prep["snapshot_dir"]
    probe: dict[str, Any] = prep["probe"]
    core_slice: tuple[int, int] = prep["core_slice"]
    deep_slice: tuple[int, int] = prep["deep_slice"]
    loop_slice: tuple[int, int] = prep["loop_slice"]
    core_rms: float = prep["core_rms"]
    deep_rms: float = prep["deep_rms"]
    loop_rms: float = prep["loop_rms"]
    model_meta: dict[str, Any] = prep["model_meta"]
    model_id = str(model_meta["model_id"])
    rope_base = float(model_meta["rope_base"])

    meta[tag] = model_meta
    _rebuild_summary(out_dir, meta)

    # Slice Group 1: centered6 pretrained (+ mech suites, and reuse slice if loop_slice == core_slice!)
    reuse_core_for_loop = loop_slice == core_slice and bool(mspec["loop_arms"])
    if reuse_core_for_loop:
        # Check whether either centered6, mech, or loop_arms need work before loading once
        need_c = any(
            not (resume and (out_dir / "arms" / f"{a['name']}.json").exists())
            or (a.get("zs_tabular") and not (resume and (out_dir / "evals" / f"zs_{a['name']}_real_tabular.json").exists()))
            or (a.get("export_cache") and not (resume and (out_dir / "geometry" / "caches" / a["export_cache"]).exists()))
            or (a.get("save_ckpt") and not (resume and (out_dir / "ckpts" / a["save_ckpt"]).exists()))
            for a in mspec["centered6_arms"]
        )
        need_m = any(
            not (resume and (out_dir / "mech" / f"{m['name']}.json").exists()) for m in mspec["mech_suites"]
        )
        need_l = any(
            not (resume and (out_dir / "arms" / f"{a['name']}.json").exists()) for a in mspec["loop_arms"]
        )
        if need_c or need_m or need_l:
            shared_slice = FrozenHFSlice.from_pretrained_selective(
                snapshot_dir,
                start=core_slice[0],
                end=core_slice[1],
                compute_dtype=compute_dtype,
                mode="pretrained",
                grad_checkpointing=False,
                device=device,
            )
            try:
                _run_slice_group(
                    group_label=f"{tag}_centered6",
                    arms=mspec["centered6_arms"],
                    interface_kind="centered6",
                    backbone_mode="pretrained",
                    slice_bounds=core_slice,
                    calib_rms=core_rms,
                    grad_checkpointing=False,
                    batch_size=int(mspec["bs_core"]),
                    snapshot_dir=snapshot_dir,
                    tag=tag,
                    phase=phase,
                    model_id=model_id,
                    rope_base=rope_base,
                    tabular=tabular,
                    out_dir=out_dir,
                    device=device,
                    compute_dtype=compute_dtype,
                    dry=dry,
                    resume=resume,
                    meta=meta,
                    mech_suites=mspec["mech_suites"],
                    english_probe=probe,
                    existing_slice=shared_slice,
                )
                _run_slice_group(
                    group_label=f"{tag}_looped_ntm",
                    arms=mspec["loop_arms"],
                    interface_kind="looped_ntm",
                    backbone_mode="pretrained",
                    slice_bounds=loop_slice,
                    calib_rms=loop_rms,
                    grad_checkpointing=bool(mspec["grad_ckpt_loop"]),
                    batch_size=int(mspec["bs_loop"]),
                    snapshot_dir=snapshot_dir,
                    tag=tag,
                    phase=phase,
                    model_id=model_id,
                    rope_base=rope_base,
                    tabular=None,
                    out_dir=out_dir,
                    device=device,
                    compute_dtype=compute_dtype,
                    dry=dry,
                    resume=resume,
                    meta=meta,
                    existing_slice=shared_slice,
                )
            finally:
                del shared_slice
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
    else:
        _run_slice_group(
            group_label=f"{tag}_centered6",
            arms=mspec["centered6_arms"],
            interface_kind="centered6",
            backbone_mode="pretrained",
            slice_bounds=core_slice,
            calib_rms=core_rms,
            grad_checkpointing=False,
            batch_size=int(mspec["bs_core"]),
            snapshot_dir=snapshot_dir,
            tag=tag,
            phase=phase,
            model_id=model_id,
            rope_base=rope_base,
            tabular=tabular,
            out_dir=out_dir,
            device=device,
            compute_dtype=compute_dtype,
            dry=dry,
            resume=resume,
            meta=meta,
            mech_suites=mspec["mech_suites"],
            english_probe=probe,
        )

    # Slice Group 2: centered6 row_shuffle (and reuse if loop_slice == core_slice!)
    reuse_rs_for_loop = loop_slice == core_slice and bool(mspec["loop_rs_arms"]) and bool(mspec["centered6_rs_arms"])
    if reuse_rs_for_loop:
        need_c_rs = any(
            not (resume and (out_dir / "arms" / f"{a['name']}.json").exists())
            or (a.get("export_cache") and not (resume and (out_dir / "geometry" / "caches" / a["export_cache"]).exists()))
            or (a.get("save_ckpt") and not (resume and (out_dir / "ckpts" / a["save_ckpt"]).exists()))
            for a in mspec["centered6_rs_arms"]
        )
        need_l_rs = any(
            not (resume and (out_dir / "arms" / f"{a['name']}.json").exists()) for a in mspec["loop_rs_arms"]
        )
        if need_c_rs or need_l_rs:
            rs_shared = FrozenHFSlice.from_pretrained_selective(
                snapshot_dir,
                start=core_slice[0],
                end=core_slice[1],
                compute_dtype=compute_dtype,
                mode="row_shuffle",
                shuffle_seed=42,
                grad_checkpointing=False,
                device=device,
            )
            try:
                _run_slice_group(
                    group_label=f"{tag}_centered6_rs",
                    arms=mspec["centered6_rs_arms"],
                    interface_kind="centered6",
                    backbone_mode="row_shuffle",
                    slice_bounds=core_slice,
                    calib_rms=core_rms,
                    grad_checkpointing=False,
                    batch_size=int(mspec["bs_core"]),
                    snapshot_dir=snapshot_dir,
                    tag=tag,
                    phase=phase,
                    model_id=model_id,
                    rope_base=rope_base,
                    tabular=None,
                    out_dir=out_dir,
                    device=device,
                    compute_dtype=compute_dtype,
                    dry=dry,
                    resume=resume,
                    meta=meta,
                    existing_slice=rs_shared,
                )
                _run_slice_group(
                    group_label=f"{tag}_looped_ntm_rs",
                    arms=mspec["loop_rs_arms"],
                    interface_kind="looped_ntm",
                    backbone_mode="row_shuffle",
                    slice_bounds=loop_slice,
                    calib_rms=loop_rms,
                    grad_checkpointing=bool(mspec["grad_ckpt_loop"]),
                    batch_size=int(mspec["bs_loop"]),
                    snapshot_dir=snapshot_dir,
                    tag=tag,
                    phase=phase,
                    model_id=model_id,
                    rope_base=rope_base,
                    tabular=None,
                    out_dir=out_dir,
                    device=device,
                    compute_dtype=compute_dtype,
                    dry=dry,
                    resume=resume,
                    meta=meta,
                    existing_slice=rs_shared,
                )
            finally:
                del rs_shared
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
    else:
        _run_slice_group(
            group_label=f"{tag}_centered6_rs",
            arms=mspec["centered6_rs_arms"],
            interface_kind="centered6",
            backbone_mode="row_shuffle",
            slice_bounds=core_slice,
            calib_rms=core_rms,
            grad_checkpointing=False,
            batch_size=int(mspec["bs_core"]),
            snapshot_dir=snapshot_dir,
            tag=tag,
            phase=phase,
            model_id=model_id,
            rope_base=rope_base,
            tabular=None,
            out_dir=out_dir,
            device=device,
            compute_dtype=compute_dtype,
            dry=dry,
            resume=resume,
            meta=meta,
        )

    # Slice Group 3: deep_softreg pretrained
    _run_slice_group(
        group_label=f"{tag}_deep_softreg",
        arms=mspec["deep_arms"],
        interface_kind="deep_softreg",
        backbone_mode="pretrained",
        slice_bounds=deep_slice,
        calib_rms=deep_rms,
        grad_checkpointing=bool(mspec["grad_ckpt_deep"]),
        batch_size=int(mspec["bs_deep"]),
        snapshot_dir=snapshot_dir,
        tag=tag,
        phase=phase,
        model_id=model_id,
        rope_base=rope_base,
        tabular=tabular,
        out_dir=out_dir,
        device=device,
        compute_dtype=compute_dtype,
        dry=dry,
        resume=resume,
        meta=meta,
    )

    # Slice Group 4: deep_softreg row_shuffle
    _run_slice_group(
        group_label=f"{tag}_deep_softreg_rs",
        arms=mspec["deep_rs_arms"],
        interface_kind="deep_softreg",
        backbone_mode="row_shuffle",
        slice_bounds=deep_slice,
        calib_rms=deep_rms,
        grad_checkpointing=bool(mspec["grad_ckpt_deep"]),
        batch_size=int(mspec["bs_deep"]),
        snapshot_dir=snapshot_dir,
        tag=tag,
        phase=phase,
        model_id=model_id,
        rope_base=rope_base,
        tabular=None,
        out_dir=out_dir,
        device=device,
        compute_dtype=compute_dtype,
        dry=dry,
        resume=resume,
        meta=meta,
    )

    # Slice Group 5: looped_ntm pretrained (if not already reused with core_slice)
    if not reuse_core_for_loop:
        _run_slice_group(
            group_label=f"{tag}_looped_ntm",
            arms=mspec["loop_arms"],
            interface_kind="looped_ntm",
            backbone_mode="pretrained",
            slice_bounds=loop_slice,
            calib_rms=loop_rms,
            grad_checkpointing=bool(mspec["grad_ckpt_loop"]),
            batch_size=int(mspec["bs_loop"]),
            snapshot_dir=snapshot_dir,
            tag=tag,
            phase=phase,
            model_id=model_id,
            rope_base=rope_base,
            tabular=None,
            out_dir=out_dir,
            device=device,
            compute_dtype=compute_dtype,
            dry=dry,
            resume=resume,
            meta=meta,
        )

    # Slice Group 6: looped_ntm row_shuffle (if not already reused with core_rs)
    if not reuse_rs_for_loop:
        _run_slice_group(
            group_label=f"{tag}_looped_ntm_rs",
            arms=mspec["loop_rs_arms"],
            interface_kind="looped_ntm",
            backbone_mode="row_shuffle",
            slice_bounds=loop_slice,
            calib_rms=loop_rms,
            grad_checkpointing=bool(mspec["grad_ckpt_loop"]),
            batch_size=int(mspec["bs_loop"]),
            snapshot_dir=snapshot_dir,
            tag=tag,
            phase=phase,
            model_id=model_id,
            rope_base=rope_base,
            tabular=None,
            out_dir=out_dir,
            device=device,
            compute_dtype=compute_dtype,
            dry=dry,
            resume=resume,
            meta=meta,
        )

    # Per-model Metric 3 (cross-task subspace enrichment + effective rank across depths)
    _compute_metric3_for_model(tag=tag, phase=phase, out_dir=out_dir, dry=dry, resume=resume)

    model_meta["model_complete"] = True
    model_meta["expected_artifacts"] = _expected_model_artifacts(mspec)
    meta[tag] = model_meta
    _rebuild_summary(out_dir, meta)
    return model_meta


# ---------------------------------------------------------------------------
# Cross-Family Metric 1 (CKA) & Metric 2 (Zero-Shot Linear Stitching)
# ---------------------------------------------------------------------------

def _run_cross_family_cka(
    tag_a: str,
    tag_b: str,
    phase: str,
    include_deep: bool,
    out_dir: Path,
    dry: bool,
    resume: bool,
    meta: dict[str, Any],
) -> Path:
    out_path = out_dir / "geometry" / f"cka_{tag_a}_vs_{tag_b}.json"
    if resume and out_path.exists():
        print(f"[Exp5 CKA] Skipping {out_path.name} (exists)", flush=True)
        return out_path

    t0 = time.time()
    caches_dir = out_dir / "geometry" / "caches"
    top_pcs = 16 if dry else 32
    results: dict[str, Any] = {}

    for tk in ("c1a", "l4b"):
        tk_res: dict[str, Any] = {}
        # centered6 pretrained
        ca = _load_depth_cache(caches_dir / f"{tag_a}_{tk}.pt")
        cb = _load_depth_cache(caches_dir / f"{tag_b}_{tk}.pt")
        tk_res["centered6_pretrained"] = compute_cross_family_cka_matrix(ca, cb, train_frac=0.75, top_pcs=top_pcs)

        # centered6 row_shuffle null (if both caches exist)
        pa_rs = caches_dir / f"{tag_a}_{tk}_row_shuffle.pt"
        pb_rs = caches_dir / f"{tag_b}_{tk}_row_shuffle.pt"
        if pa_rs.exists() and pb_rs.exists():
            tk_res["centered6_row_shuffle"] = compute_cross_family_cka_matrix(
                _load_depth_cache(pa_rs), _load_depth_cache(pb_rs), train_frac=0.75, top_pcs=top_pcs
            )

        if include_deep:
            pa_d = caches_dir / f"{tag_a}_{tk}_deep_softreg.pt"
            pb_d = caches_dir / f"{tag_b}_{tk}_deep_softreg.pt"
            if pa_d.exists() and pb_d.exists():
                tk_res["deep_softreg_pretrained"] = compute_cross_family_cka_matrix(
                    _load_depth_cache(pa_d), _load_depth_cache(pb_d), train_frac=0.75, top_pcs=top_pcs
                )
            pa_drs = caches_dir / f"{tag_a}_{tk}_deep_softreg_row_shuffle.pt"
            pb_drs = caches_dir / f"{tag_b}_{tk}_deep_softreg_row_shuffle.pt"
            if pa_drs.exists() and pb_drs.exists():
                tk_res["deep_softreg_row_shuffle"] = compute_cross_family_cka_matrix(
                    _load_depth_cache(pa_drs), _load_depth_cache(pb_drs), train_frac=0.75, top_pcs=top_pcs
                )
        results[tk] = tk_res

    payload = {
        "name": f"cka_{tag_a}_vs_{tag_b}",
        "phase": phase,
        "model_a": tag_a,
        "model_b": tag_b,
        "wall_s": round(time.time() - t0, 2),
        "tasks": results,
    }
    _atomic_write_json(out_path, payload)
    _rebuild_summary(out_dir, meta)
    print(f"[Exp5 CKA:{tag_a}<->{tag_b}] saved {out_path.name} ({payload['wall_s']}s)", flush=True)
    return out_path


def _resolve_snapshot_dir(
    tag: str,
    mspec: dict[str, Any],
    source_cache: dict[str, tuple[str | Path, Any]],
    dry: bool,
    phase_tmp_dir: Path | None,
) -> Path:
    if tag in source_cache:
        src = source_cache[tag][0]
    elif dry:
        assert phase_tmp_dir is not None
        src, tok = _build_synthetic_model_dir(
            tag=tag, arch=mspec["arch"], seed=int(mspec["synth_seed"]), base_tmp=phase_tmp_dir
        )
        source_cache[tag] = (src, tok)
    else:
        src = mspec["repo_id"]
    with _SafetensorsCheckpoint(src) as ckpt:
        assert ckpt.snapshot_dir is not None
        return ckpt.snapshot_dir


def _run_cross_family_stitch(
    tag_a: str,
    tag_b: str,
    specs: dict[str, dict[str, Any]],
    phase: str,
    include_deep: bool,
    out_dir: Path,
    device: torch.device,
    compute_dtype: torch.dtype,
    dry: bool,
    resume: bool,
    meta: dict[str, Any],
    source_cache: dict[str, tuple[str | Path, Any]],
    phase_tmp_dir: Path | None,
) -> Path:
    out_path = out_dir / "geometry" / f"stitch_{tag_a}_vs_{tag_b}.json"
    if resume and out_path.exists():
        print(f"[Exp5 Stitch] Skipping {out_path.name} (exists)", flush=True)
        return out_path

    t0 = time.time()
    ckpts_dir = out_dir / "ckpts"
    meta_a = meta[tag_a]
    meta_b = meta[tag_b]
    snap_a = _resolve_snapshot_dir(tag_a, specs[tag_a], source_cache, dry, phase_tmp_dir)
    snap_b = _resolve_snapshot_dir(tag_b, specs[tag_b], source_cache, dry, phase_tmp_dir)

    cal_len, test_len = (4, 8) if dry else (16, 64)
    n_cal, n_test, bs = (6, 4, 4) if dry else (256, 256, 32)

    core_a = (int(meta_a["core_slice"][0]), int(meta_a["core_slice"][1]))
    core_b = (int(meta_b["core_slice"][0]), int(meta_b["core_slice"][1]))
    core_rms_a = float(meta_a["core_calib_stats"]["std_median"])
    core_rms_b = float(meta_b["core_calib_stats"]["std_median"])
    split_core_a = max(1, (core_a[1] - core_a[0] + 1) // 2)
    split_core_b = max(1, (core_b[1] - core_b[0] + 1) // 2)

    results: dict[str, Any] = {}

    # 1. centered6 (6L + 6L <= 12 GB fits simultaneously -> direct evaluate_zero_shot_stitch!)
    for mode in ("pretrained", "row_shuffle"):
        suffix = "" if mode == "pretrained" else "_row_shuffle"
        ckpt_pairs: list[tuple[str, Path, Path]] = []
        for tk in ("c1a", "l4b"):
            pa = ckpts_dir / f"{tag_a}_{tk}_centered6{suffix}.pt"
            pb = ckpts_dir / f"{tag_b}_{tk}_centered6{suffix}.pt"
            if pa.exists() and pb.exists():
                ckpt_pairs.append((tk, pa, pb))
        if not ckpt_pairs:
            continue

        slice_a = FrozenHFSlice.from_pretrained_selective(
            snap_a, start=core_a[0], end=core_a[1], compute_dtype=compute_dtype,
            mode=mode, shuffle_seed=42, grad_checkpointing=False, device=device,
        )
        slice_b = FrozenHFSlice.from_pretrained_selective(
            snap_b, start=core_b[0], end=core_b[1], compute_dtype=compute_dtype,
            mode=mode, shuffle_seed=42, grad_checkpointing=False, device=device,
        )
        try:
            for tk, pa, pb in ckpt_pairs:
                task = _make_task(tk)
                loss_kind = _task_loss_kind(tk)
                ma = _load_interface_from_ckpt("centered6", slice_a, task, pa, loss_kind, calib_rms=core_rms_a).to(device)
                mb = _load_interface_from_ckpt("centered6", slice_b, task, pb, loss_kind, calib_rms=core_rms_b).to(device)
                try:
                    st = evaluate_zero_shot_stitch(
                        model_a=ma,
                        model_b=mb,
                        split_a=split_core_a,
                        split_b=split_core_b,
                        task=task,
                        cal_length=cal_len,
                        test_length=test_len,
                        device=device,
                        n_cal=n_cal,
                        n_test=n_test,
                        batch_size=bs,
                        trivial_metric=1.0,
                    )
                    results.setdefault(tk, {})[f"centered6_{mode}"] = st
                    print(
                        f"  [Exp5 Stitch:{tag_a}<->{tag_b} {tk} centered6_{mode}] "
                        f"A->B={st['a_to_b']['stitched_metric']:.4f} (intactB={st['intact_b']:.4f}) "
                        f"B->A={st['b_to_a']['stitched_metric']:.4f} (intactA={st['intact_a']:.4f})",
                        flush=True,
                    )
                finally:
                    del ma, mb
                    gc.collect()
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
        finally:
            del slice_a, slice_b
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    # 2. deep_softreg (24L + 26L = 48.8 GB -> STRICTLY decoupled 2-step GPU stitch, peak <= 25 GB!)
    if include_deep:
        deep_a = (int(meta_a["deep_slice"][0]), int(meta_a["deep_slice"][1]))
        deep_b = (int(meta_b["deep_slice"][0]), int(meta_b["deep_slice"][1]))
        deep_rms_a = float(meta_a["deep_calib_stats"]["std_median"])
        deep_rms_b = float(meta_b["deep_calib_stats"]["std_median"])
        split_deep_a = max(1, (deep_a[1] - deep_a[0] + 1) // 2)
        split_deep_b = max(1, (deep_b[1] - deep_b[0] + 1) // 2)

        for mode in ("pretrained", "row_shuffle"):
            suffix = "" if mode == "pretrained" else "_row_shuffle"
            for tk in ("c1a", "l4b"):
                pa = ckpts_dir / f"{tag_a}_{tk}_deep_softreg{suffix}.pt"
                pb = ckpts_dir / f"{tag_b}_{tk}_deep_softreg{suffix}.pt"
                if not (pa.exists() and pb.exists()):
                    continue
                task = _make_task(tk)
                st = evaluate_zero_shot_stitch_decoupled(
                    snapshot_dir_a=snap_a,
                    slice_bounds_a=deep_a,
                    ckpt_path_a=pa,
                    interface_a="deep_softreg",
                    calib_rms_a=deep_rms_a,
                    split_a=split_deep_a,
                    snapshot_dir_b=snap_b,
                    slice_bounds_b=deep_b,
                    ckpt_path_b=pb,
                    interface_b="deep_softreg",
                    calib_rms_b=deep_rms_b,
                    split_b=split_deep_b,
                    task=task,
                    cal_length=cal_len,
                    test_length=test_len,
                    device=device,
                    compute_dtype=compute_dtype,
                    mode=mode,
                    shuffle_seed=42,
                    n_cal=n_cal,
                    n_test=n_test,
                    batch_size=bs,
                    trivial_metric=1.0,
                )
                results.setdefault(tk, {})[f"deep_softreg_{mode}"] = st
                print(
                    f"  [Exp5 Stitch:{tag_a}<->{tag_b} {tk} deep_softreg_{mode}] "
                    f"A->B={st['a_to_b']['stitched_metric']:.4f} (intactB={st['intact_b']:.4f}) "
                    f"B->A={st['b_to_a']['stitched_metric']:.4f} (intactA={st['intact_a']:.4f})",
                    flush=True,
                )

    payload = {
        "name": f"stitch_{tag_a}_vs_{tag_b}",
        "phase": phase,
        "model_a": tag_a,
        "model_b": tag_b,
        "cal_length": cal_len,
        "test_length": test_len,
        "wall_s": round(time.time() - t0, 2),
        "tasks": results,
    }
    _atomic_write_json(out_path, payload)
    _rebuild_summary(out_dir, meta)
    print(f"[Exp5 Stitch:{tag_a}<->{tag_b}] saved {out_path.name} ({payload['wall_s']}s)", flush=True)
    return out_path


# ---------------------------------------------------------------------------
# Summary Builder
# ---------------------------------------------------------------------------

def _rebuild_summary(out_dir: Path, meta: dict[str, Any]) -> dict[str, Any]:
    arms_dir = out_dir / "arms"
    evals_dir = out_dir / "evals"
    mech_dir = out_dir / "mech"
    probes_dir = out_dir / "probes"
    base_dir = out_dir / "baselines"
    geom_dir = out_dir / "geometry"
    caches_dir = geom_dir / "caches"

    arms_summary: dict[str, Any] = {}
    if arms_dir.exists():
        for p in sorted(arms_dir.glob("*.json")):
            d = json.loads(p.read_text(encoding="utf-8"))
            entry = {
                k: d.get(k)
                for k in (
                    "phase",
                    "model_tag",
                    "task_kind",
                    "interface_kind",
                    "backbone_mode",
                    "calib_rms",
                    "seed",
                    "slice_indices",
                    "trainable_params",
                    "frozen_params",
                    "final_eval",
                    "best_eval",
                    "diagnostics",
                    "total_wall_s",
                )
            }
            if "regime_eval" in d:
                entry["regime_eval"] = d["regime_eval"]
            if "s5_details" in d:
                entry["s5_details"] = {
                    lk: {
                        sk: sv
                        for sk, sv in lv.items()
                        if sk != "slot_err_by_pos"
                    }
                    for lk, lv in d["s5_details"].items()
                }
            arms_summary[p.stem] = entry

    evals_summary: dict[str, Any] = {}
    if evals_dir.exists():
        for p in sorted(evals_dir.glob("*.json")):
            d = json.loads(p.read_text(encoding="utf-8"))
            evals_summary[p.stem] = {
                "phase": d.get("phase"),
                "model_tag": d.get("model_tag"),
                "arm": d.get("arm"),
                "wall_s": d.get("wall_s"),
                "datasets": {
                    ds: dv.get("per_length_mse_second_half")
                    for ds, dv in d.get("datasets", {}).items()
                },
            }

    mech_summary: dict[str, Any] = {}
    if mech_dir.exists():
        for p in sorted(mech_dir.glob("*.json")):
            d = json.loads(p.read_text(encoding="utf-8"))
            entry: dict[str, Any] = {
                "phase": d.get("phase"),
                "model_tag": d.get("model_tag"),
                "task_kind": d.get("task_kind"),
                "slice_indices": d.get("slice_indices"),
                "wall_s": d.get("wall_s"),
            }
            if "continuous_attention" in d:
                entry["continuous_correlations"] = d["continuous_attention"].get("correlations")
            if "ablation" in d:
                entry["ablation_metric"] = d["ablation"].get("metric")
                entry["ablation_baseline"] = d["ablation"].get("baseline")
                entry["head_dims_per_layer"] = d["ablation"].get("head_dims_per_layer")
            mech_summary[p.stem] = entry

    geom_summary: dict[str, Any] = {}
    if geom_dir.exists():
        for p in sorted(geom_dir.glob("*.json")):
            d = json.loads(p.read_text(encoding="utf-8"))
            if p.stem.startswith("metric3_"):
                geom_summary[p.stem] = {
                    "phase": d.get("phase"),
                    "model_tag": d.get("model_tag"),
                    "wall_s": d.get("wall_s"),
                    "subspace_enrichment_in": {
                        pk: pv.get("enrichment_ratio")
                        for pk, pv in d.get("subspace_enrichment", {}).get("input_enc", {}).items()
                    },
                    "effective_rank_keys": sorted(d.get("effective_rank", {}).keys()),
                    "kendall_w": d.get("kendall_w", {}).get("W") if isinstance(d.get("kendall_w"), dict) else None,
                }
            elif p.stem.startswith("cka_"):
                geom_summary[p.stem] = {
                    "phase": d.get("phase"),
                    "model_a": d.get("model_a"),
                    "model_b": d.get("model_b"),
                    "wall_s": d.get("wall_s"),
                    "tasks": {
                        tk: sorted(tv.keys()) for tk, tv in d.get("tasks", {}).items()
                    },
                }
            elif p.stem.startswith("stitch_"):
                geom_summary[p.stem] = {
                    "phase": d.get("phase"),
                    "model_a": d.get("model_a"),
                    "model_b": d.get("model_b"),
                    "wall_s": d.get("wall_s"),
                    "tasks": {
                        tk: {
                            mk: {
                                "intact_a": mv.get("intact_a"),
                                "intact_b": mv.get("intact_b"),
                                "a_to_b_stitched": mv.get("a_to_b", {}).get("stitched_metric"),
                                "b_to_a_stitched": mv.get("b_to_a", {}).get("stitched_metric"),
                            }
                            for mk, mv in tv.items()
                        }
                        for tk, tv in d.get("tasks", {}).items()
                    },
                }

    summary = {
        "meta": meta,
        "completed_arms_count": len(arms_summary),
        "completed_arms": list(arms_summary.keys()),
        "completed_evals": list(evals_summary.keys()),
        "completed_mech": list(mech_summary.keys()),
        "completed_geometry": list(geom_summary.keys()),
        "probes": [p.stem for p in sorted(probes_dir.glob("*.json"))] if probes_dir.exists() else [],
        "baselines": [p.stem for p in sorted(base_dir.glob("*.json"))] if base_dir.exists() else [],
        "caches": [p.name for p in sorted(caches_dir.glob("*.pt"))] if caches_dir.exists() else [],
        "arms": arms_summary,
        "evals": evals_summary,
        "mech": mech_summary,
        "geometry": geom_summary,
    }
    _atomic_write_json(out_dir / "summary.json", summary)
    return summary


# ---------------------------------------------------------------------------
# Main Orchestrator & CLI
# ---------------------------------------------------------------------------

def _maybe_evict_hf(repo_id: str, tag: str, cleanup: bool, dry: bool) -> None:
    if cleanup and not dry:
        free_gb = evict_hf_model_cache(repo_id)
        print(f"[Exp5 Cache:{tag}] evicted HF cache for {repo_id} -> {free_gb:.1f} GB free", flush=True)


def run_exp5(args: argparse.Namespace) -> dict[str, Any]:
    phases = [p.strip().lower() for p in args.phases.split(",") if p.strip()]
    if not phases or set(phases) - set(ALL_PHASES):
        raise ValueError(f"Invalid --phases {args.phases!r}; expected subset of {','.join(ALL_PHASES)}")

    compute_dtype = DTYPE_MAP[args.dtype]
    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    exp4_probes_dir = Path(args.exp4_probes_dir) if args.exp4_probes_dir else None

    for sub in ("arms", "evals", "mech", "probes", "baselines", "geometry", "geometry/caches", "ckpts"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    s_path = out_dir / "summary.json"
    existing_meta = json.loads(s_path.read_text(encoding="utf-8")).get("meta", {}) if s_path.exists() else {}
    meta: dict[str, Any] = {
        **existing_meta,
        "dryrun_synthetic": args.dryrun_synthetic,
        "device": args.device,
        "dtype": args.dtype,
        "exp4_probes_dir": str(exp4_probes_dir) if exp4_probes_dir else None,
        "phases_requested": list(dict.fromkeys([*existing_meta.get("phases_requested", []), *phases])),
    }

    specs = _model_specs(dry=args.dryrun_synthetic)
    requested_models = [tag for ph in phases for tag in _phase_models(ph)]

    # Load tabular bundle lazily ONLY if any incomplete model needs zs_tabular
    need_tabular = any(
        not (args.resume and _is_model_complete_on_disk(tag, meta.get(tag), out_dir))
        for tag in requested_models
    )
    tabular = _load_tabular_bundle(dry=args.dryrun_synthetic) if need_tabular else None

    t_all = time.time()
    for phase in phases:
        tmp_ctx = tempfile.TemporaryDirectory(prefix=f"exp5_{phase}_") if args.dryrun_synthetic else None
        phase_tmp = Path(tmp_ctx.name) if tmp_ctx is not None else None
        source_cache: dict[str, tuple[str | Path, Any]] = {}
        try:
            if phase == "5a_small_mid":
                _run_s5_baseline(out_dir=out_dir, dry=args.dryrun_synthetic, resume=args.resume)
                _run_s5_mt_rope_anchor(
                    out_dir=out_dir, device=device, dry=args.dryrun_synthetic, resume=args.resume, meta=meta
                )

                # 1. qwen_0p5b (not in cross-family stitch -> evict immediately after!)
                _run_model(
                    mspec=specs["qwen_0p5b"],
                    args=args,
                    out_dir=out_dir,
                    exp4_probes_dir=exp4_probes_dir,
                    device=device,
                    compute_dtype=compute_dtype,
                    tabular=tabular,
                    meta=meta,
                    source_cache=source_cache,
                    phase_tmp_dir=phase_tmp,
                )
                _maybe_evict_hf(specs["qwen_0p5b"]["repo_id"], "qwen_0p5b", args.cleanup_hf_cache, args.dryrun_synthetic)

                # 2. qwen_7b + gemma4_12b (keep both caches for cross-family stitch, then evict both!)
                for tag in ("qwen_7b", "gemma4_12b"):
                    _run_model(
                        mspec=specs[tag],
                        args=args,
                        out_dir=out_dir,
                        exp4_probes_dir=exp4_probes_dir,
                        device=device,
                        compute_dtype=compute_dtype,
                        tabular=tabular,
                        meta=meta,
                        source_cache=source_cache,
                        phase_tmp_dir=phase_tmp,
                    )
                _run_cross_family_cka(
                    tag_a="qwen_7b",
                    tag_b="gemma4_12b",
                    phase=phase,
                    include_deep=True,
                    out_dir=out_dir,
                    dry=args.dryrun_synthetic,
                    resume=args.resume,
                    meta=meta,
                )
                _run_cross_family_stitch(
                    tag_a="qwen_7b",
                    tag_b="gemma4_12b",
                    specs=specs,
                    phase=phase,
                    include_deep=False,
                    out_dir=out_dir,
                    device=device,
                    compute_dtype=compute_dtype,
                    dry=args.dryrun_synthetic,
                    resume=args.resume,
                    meta=meta,
                    source_cache=source_cache,
                    phase_tmp_dir=phase_tmp,
                )
                for tag in ("qwen_7b", "gemma4_12b"):
                    _maybe_evict_hf(specs[tag]["repo_id"], tag, args.cleanup_hf_cache, args.dryrun_synthetic)

            elif phase == "5b_frontier_31b_32b":
                for tag in ("gemma4_31b", "qwen_32b"):
                    _run_model(
                        mspec=specs[tag],
                        args=args,
                        out_dir=out_dir,
                        exp4_probes_dir=exp4_probes_dir,
                        device=device,
                        compute_dtype=compute_dtype,
                        tabular=tabular,
                        meta=meta,
                        source_cache=source_cache,
                        phase_tmp_dir=phase_tmp,
                    )
                _run_cross_family_cka(
                    tag_a="gemma4_31b",
                    tag_b="qwen_32b",
                    phase=phase,
                    include_deep=True,
                    out_dir=out_dir,
                    dry=args.dryrun_synthetic,
                    resume=args.resume,
                    meta=meta,
                )
                _run_cross_family_stitch(
                    tag_a="gemma4_31b",
                    tag_b="qwen_32b",
                    specs=specs,
                    phase=phase,
                    include_deep=True,
                    out_dir=out_dir,
                    device=device,
                    compute_dtype=compute_dtype,
                    dry=args.dryrun_synthetic,
                    resume=args.resume,
                    meta=meta,
                    source_cache=source_cache,
                    phase_tmp_dir=phase_tmp,
                )
                for tag in ("gemma4_31b", "qwen_32b"):
                    _maybe_evict_hf(specs[tag]["repo_id"], tag, args.cleanup_hf_cache, args.dryrun_synthetic)

            elif phase == "5c_frontier_72b":
                _run_model(
                    mspec=specs["qwen_72b"],
                    args=args,
                    out_dir=out_dir,
                    exp4_probes_dir=exp4_probes_dir,
                    device=device,
                    compute_dtype=compute_dtype,
                    tabular=tabular,
                    meta=meta,
                    source_cache=source_cache,
                    phase_tmp_dir=phase_tmp,
                )
                _maybe_evict_hf(specs["qwen_72b"]["repo_id"], "qwen_72b", args.cleanup_hf_cache, args.dryrun_synthetic)
        finally:
            source_cache.clear()
            if tmp_ctx is not None:
                tmp_ctx.cleanup()
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    summary = _rebuild_summary(out_dir, meta)
    print(f"\n[Exp5] Done in {time.time() - t_all:.1f}s -> {out_dir / 'summary.json'}", flush=True)
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Borrowed Geometry Experiment 5 runner (Reusable Compute Abstraction & Geometry)"
    )
    p.add_argument("--phases", type=str, default=",".join(ALL_PHASES))
    p.add_argument("--out-dir", type=str, default="studies/borrowed_geometry/results/exp5")
    p.add_argument(
        "--exp4-probes-dir",
        type=str,
        default=None,
        help="Optional directory with Exp 4 English probes for zero-cost reuse",
    )
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype", type=str, default="bfloat16", choices=list(DTYPE_MAP))
    p.add_argument("--resume", action="store_true")
    p.add_argument("--cleanup-hf-cache", action="store_true")
    p.add_argument("--dryrun-synthetic", action="store_true")
    return p.parse_args(argv)


if __name__ == "__main__":
    run_exp5(parse_args())
