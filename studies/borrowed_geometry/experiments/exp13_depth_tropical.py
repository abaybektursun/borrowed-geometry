#!/usr/bin/env python3
"""Exp 13 ("Depth & Boundaries of Platonic Operators: Looped Pure-Attention Crystal & Smooth-vs-Tropical Chasm").

Interrupt-safe, resumable runner:

  - Phase 13A (``13a`` — Looped Pure-Attention Crystal):
      * Models:
          1. ``qwen3_30b_attn_only`` (``Qwen/Qwen3-30B-A3B``, L16..23, ``zero_mlp=True``)
          2. ``qwen3_30b_row_shuffle_attn_only`` (matched null)
          3. ``qwen25_7b_intact`` (``Qwen/Qwen2.5-7B``, L10..17, ``zero_mlp=False``)
      * Loops: ``K in (1, 2, 4, 8)`` (``(1, 2)`` in ``--dry``).
      * Tasks: ``c1a``, ``2hop``, ``s5``, ``p2`` (+ ``evaluate_free_running_lorenz_lobes``).
      * Saves per-run JSONs ``phase13a/looped_{model}_K{K}_{task}.json``.

  - Phase 13B (``13b`` — Smooth vs. Tropical Impossibility Boundary):
      * Matched 2x2 + null models:
          1. ``qwen3_30b_attn_only`` (``Qwen/Qwen3-30B-A3B``, L16..23, ``zero_mlp=True``)
          2. ``qwen3_30b_moe_intact`` (``Qwen/Qwen3-30B-A3B``, L16..23, ``zero_mlp=False``)
          3. ``qwen3_30b_row_shuffle_attn_only`` (null)
          4. ``qwen25_7b_attn_only`` (``Qwen/Qwen2.5-7B``, L10..17, ``zero_mlp=True``)
          5. ``qwen25_7b_dense_intact`` (``Qwen/Qwen2.5-7B``, L10..17, ``zero_mlp=False``)
      * Tasks: ``t1_billiards``, ``t2_friction``, ``t3_tropical``, ``c2`` (smooth control).
      * Evaluates standard ``L16/L32/L64`` MSE + ``evaluate_discontinuity_profile`` (``gibbs_ratio``).
      * Saves per-run JSONs ``phase13b/tropical_{model}_{task}.json`` + ``summary.json``.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch

from studies.borrowed_geometry.lib.backbones import (
    FrozenHFSlice,
    ScalarRMSMatcher,
    evict_hf_model_cache,
)
from studies.borrowed_geometry.lib.exp13_depth_tropical import (
    ElasticBilliardsTask,
    LoopedCrystalModel,
    PiecewiseLinearRidgeTask,
    StickSlipFrictionTask,
    evaluate_discontinuity_profile,
    evaluate_free_running_lorenz_lobes,
)
from studies.borrowed_geometry.lib.physics_tasks import HaarLorenz63Task
from studies.borrowed_geometry.lib.tasks import (
    InContextLDSTask,
    InContextLinearRegressionTask,
    MultiHopRecallTask,
    S5StateTrackingTask,
)
from studies.borrowed_geometry.lib.transfer import (
    LinearTransferModel,
    TrainConfig,
    train_transfer,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VALID_PHASES: tuple[str, ...] = ("13a", "13b")

QWEN3_30B_REPO = "Qwen/Qwen3-30B-A3B"
QWEN7B_REPO = "Qwen/Qwen2.5-7B"

PHASE13A_MODELS: tuple[dict[str, Any], ...] = (
    {
        "model_key": "qwen3_30b_attn_only",
        "family": "qwen3_30b",
        "repo_id": QWEN3_30B_REPO,
        "slice_bounds": (16, 23),
        "zero_mlp": True,
        "mode": "pretrained",
    },
    {
        "model_key": "qwen3_30b_row_shuffle_attn_only",
        "family": "qwen3_30b",
        "repo_id": QWEN3_30B_REPO,
        "slice_bounds": (16, 23),
        "zero_mlp": True,
        "mode": "row_shuffle",
    },
    {
        "model_key": "qwen25_7b_intact",
        "family": "qwen25_7b",
        "repo_id": QWEN7B_REPO,
        "slice_bounds": (10, 17),
        "zero_mlp": False,
        "mode": "pretrained",
    },
)

PHASE13A_TASKS: tuple[str, ...] = ("c1a", "2hop", "s5", "p2")
PHASE13A_LOOPS: tuple[int, ...] = (1, 2, 4, 8)

PHASE13B_MODELS: tuple[dict[str, Any], ...] = (
    {
        "model_key": "qwen3_30b_attn_only",
        "family": "qwen3_30b",
        "repo_id": QWEN3_30B_REPO,
        "slice_bounds": (16, 23),
        "zero_mlp": True,
        "mode": "pretrained",
    },
    {
        "model_key": "qwen3_30b_moe_intact",
        "family": "qwen3_30b",
        "repo_id": QWEN3_30B_REPO,
        "slice_bounds": (16, 23),
        "zero_mlp": False,
        "mode": "pretrained",
    },
    {
        "model_key": "qwen3_30b_row_shuffle_attn_only",
        "family": "qwen3_30b",
        "repo_id": QWEN3_30B_REPO,
        "slice_bounds": (16, 23),
        "zero_mlp": True,
        "mode": "row_shuffle",
    },
    {
        "model_key": "qwen25_7b_attn_only",
        "family": "qwen25_7b",
        "repo_id": QWEN7B_REPO,
        "slice_bounds": (10, 17),
        "zero_mlp": True,
        "mode": "pretrained",
    },
    {
        "model_key": "qwen25_7b_dense_intact",
        "family": "qwen25_7b",
        "repo_id": QWEN7B_REPO,
        "slice_bounds": (10, 17),
        "zero_mlp": False,
        "mode": "pretrained",
    },
)

PHASE13B_TASKS: tuple[str, ...] = ("t1_billiards", "t2_friction", "t3_tropical", "c2")

_PHYSICS_POOL_CACHE: dict[str, Any] = {}


# ---------------------------------------------------------------------------
# IO, Watchdog, Memory & Cache Helpers
# ---------------------------------------------------------------------------

def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=False)
    os.replace(tmp_path, path)


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}, got {type(data).__name__}")
    return data


def _is_valid_json(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        return len(_read_json(path)) > 0
    except Exception:
        return False


def _cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _resolve_dtype(dtype_str: str, device: torch.device) -> torch.dtype:
    key = dtype_str.strip().lower()
    if key == "bfloat16":
        if device.type == "cpu":
            return torch.float32
        return torch.bfloat16
    if key == "float32":
        return torch.float32
    raise ValueError(f"Unsupported --dtype {dtype_str!r}; expected 'bfloat16' or 'float32'")


def _watchdog_expired(run_start_ts: float, max_minutes: float, context: str) -> bool:
    if max_minutes <= 0.0:
        return False
    elapsed_min = (time.time() - run_start_ts) / 60.0
    if elapsed_min >= max_minutes:
        print(
            f"[Exp13 Watchdog] Elapsed {elapsed_min:.1f} min >= --max-minutes={max_minutes:.1f} "
            f"before {context}; stopping gracefully (re-run with --resume).",
            flush=True,
        )
        return True
    return False


def _maybe_evict(repo_id: str, tag: str, dry: bool, no_evict: bool) -> None:
    if dry or no_evict:
        return
    free_gb = evict_hf_model_cache(repo_id)
    print(f"[Exp13 Cache:{tag}] evicted {repo_id} -> {free_gb:.1f} GB free", flush=True)


# ---------------------------------------------------------------------------
# Synthetic Tiny HF Models for --dry CPU Smoke Mode (Zero Network Access)
# ---------------------------------------------------------------------------

def _ensure_dry_models(out_dir: Path) -> dict[str, Path]:
    """Create tiny 4-layer HF safetensors checkpoints on disk for --dry mode."""
    from transformers import (
        LlamaConfig,
        LlamaForCausalLM,
        Qwen3MoeConfig,
        Qwen3MoeForCausalLM,
    )

    dry_root = out_dir / "_dry_models"
    dry_root.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {
        "qwen3_30b": dry_root / "qwen3_30b_tiny",
        "qwen25_7b": dry_root / "qwen25_7b_tiny",
    }

    if not (paths["qwen3_30b"] / "config.json").is_file():
        torch.manual_seed(1301)
        cfg = Qwen3MoeConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            moe_intermediate_size=16,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_experts=4,
            num_experts_per_tok=2,
            decoder_sparse_step=1,
            max_position_embeddings=256,
        )
        Qwen3MoeForCausalLM(cfg).eval().save_pretrained(
            paths["qwen3_30b"], safe_serialization=True
        )

    if not (paths["qwen25_7b"] / "config.json").is_file():
        torch.manual_seed(1302)
        cfg = LlamaConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=256,
        )
        LlamaForCausalLM(cfg).eval().save_pretrained(
            paths["qwen25_7b"], safe_serialization=True
        )

    return paths


def _resolve_source(
    spec: dict[str, Any],
    dry: bool,
    dry_models: dict[str, Path] | None,
) -> tuple[str | Path, tuple[int, int]]:
    if dry:
        assert dry_models is not None
        return dry_models[spec["family"]], (1, 2)
    return spec["repo_id"], tuple(spec["slice_bounds"])


def _load_slice(
    source: str | Path,
    start: int,
    end: int,
    *,
    device: torch.device,
    compute_dtype: torch.dtype,
    mode: str = "pretrained",
    zero_mlp: bool = False,
    shuffle_seed: int = 7,
    grad_checkpointing: bool = False,
) -> FrozenHFSlice:
    return FrozenHFSlice.from_pretrained_selective(
        source,
        start=start,
        end=end,
        compute_dtype=compute_dtype,
        mode=mode,
        shuffle_seed=shuffle_seed,
        grad_checkpointing=grad_checkpointing,
        device=device,
        zero_mlp=zero_mlp,
    )


# ---------------------------------------------------------------------------
# Task & Training Config Helpers
# ---------------------------------------------------------------------------

def _make_task(task_key: str, dry: bool, for_train: bool = False) -> Any:
    if task_key == "c1a":
        return InContextLinearRegressionTask(d=8, noise_std=0.1)
    if task_key == "c2":
        return InContextLDSTask(d=6, rho=0.98)
    if task_key == "2hop":
        return MultiHopRecallTask(num_bits=8)
    if task_key == "s5":
        return S5StateTrackingTask(k_items=5)
    if task_key == "p2":
        if dry:
            return HaarLorenz63Task(aux_points=32, pool_size=0)
        if for_train:
            if "p2" not in _PHYSICS_POOL_CACHE:
                _PHYSICS_POOL_CACHE["p2"] = HaarLorenz63Task(pool_size=4096, pool_length=64)
            return _PHYSICS_POOL_CACHE["p2"]
        return HaarLorenz63Task(pool_size=0)
    if task_key == "t1_billiards":
        if dry:
            return ElasticBilliardsTask(aux_points=32, pool_size=0)
        if for_train:
            if "t1_billiards" not in _PHYSICS_POOL_CACHE:
                _PHYSICS_POOL_CACHE["t1_billiards"] = ElasticBilliardsTask(
                    pool_size=4096, pool_length=32
                )
            return _PHYSICS_POOL_CACHE["t1_billiards"]
        return ElasticBilliardsTask(pool_size=0)
    if task_key == "t2_friction":
        if dry:
            return StickSlipFrictionTask(aux_points=32, pool_size=0)
        if for_train:
            if "t2_friction" not in _PHYSICS_POOL_CACHE:
                _PHYSICS_POOL_CACHE["t2_friction"] = StickSlipFrictionTask(
                    pool_size=4096, pool_length=32
                )
            return _PHYSICS_POOL_CACHE["t2_friction"]
        return StickSlipFrictionTask(pool_size=0)
    if task_key == "t3_tropical":
        return PiecewiseLinearRidgeTask(aux_points=32 if dry else 256)
    raise ValueError(f"Unknown task_key: {task_key!r}")


def _task_loss_kind(task: Any, task_key: str) -> str:
    if hasattr(task, "loss_kind"):
        return str(task.loss_kind)
    if task_key == "2hop":
        return "bce"
    if task_key == "s5":
        return "ce_groups"
    return "mse"


def _make_train_cfg(
    *,
    task_key: str,
    loss_kind: str,
    steps: int,
    batch_size: int,
    lr: float,
    seed: int,
    dry: bool,
) -> TrainConfig:
    if task_key == "2hop":
        tmin, tmax = (2, 4) if dry else (2, 8)
        eval_lengths = (4, 8) if dry else (4, 8, 16, 24)
    elif task_key == "s5":
        tmin, tmax = (4, 8) if dry else (4, 16)
        eval_lengths = (8, 16) if dry else (8, 16, 32, 64)
    else:
        tmin, tmax = (4, 8) if dry else (4, 16)
        eval_lengths = (8, 16) if dry else (16, 32, 64)

    total_steps = 2 if dry else int(steps)
    bs = min(int(batch_size), 4) if dry else int(batch_size)
    eval_n = 4 if dry else 256
    eval_bs = 4 if dry else min(int(batch_size), 32)
    wu = 1 if dry else min(300, max(1, total_steps // 10))

    return TrainConfig(
        seed=int(seed),
        total_steps=total_steps,
        batch_size=bs,
        lr=float(lr),
        warmup_steps=wu,
        train_min_len=tmin,
        train_max_len=tmax,
        eval_lengths=eval_lengths,
        eval_every=2 if dry else min(1000, total_steps),
        eval_samples_per_length=eval_n,
        eval_batch_size=eval_bs,
        log_every=2 if dry else min(500, total_steps),
        rand_pos_max=0,
        loss_kind=loss_kind,
        save_checkpoint_path=None,
        grad_accum_steps=1,
    )


def _looped_json_path(out_dir: Path, model_key: str, k_loops: int, task_key: str) -> Path:
    return out_dir / "phase13a" / f"looped_{model_key}_K{k_loops}_{task_key}.json"


def _tropical_json_path(out_dir: Path, model_key: str, task_key: str) -> Path:
    return out_dir / "phase13b" / f"tropical_{model_key}_{task_key}.json"


# ---------------------------------------------------------------------------
# Phase 13A: Looped Pure-Attention Crystal
# ---------------------------------------------------------------------------

def run_phase_13a(
    *,
    out_dir: Path,
    device: torch.device,
    compute_dtype: torch.dtype,
    steps: int,
    batch_size: int,
    lr: float,
    seed: int,
    dry: bool,
    resume: bool,
    no_evict: bool,
    dry_models: dict[str, Path] | None,
    run_start_ts: float,
    max_minutes: float,
    keep_repos: set[str],
) -> bool:
    """Run Phase 13A. Returns True if stopped early by watchdog."""
    print("=== Phase 13A: Looped Pure-Attention Crystal ===", flush=True)
    loops_list = (1, 2) if dry else PHASE13A_LOOPS

    # Group by repo_id so cache eviction happens cleanly between repos
    repo_order: list[str] = []
    for spec in PHASE13A_MODELS:
        if spec["repo_id"] not in repo_order:
            repo_order.append(spec["repo_id"])

    for repo_id in repo_order:
        specs = [s for s in PHASE13A_MODELS if s["repo_id"] == repo_id]
        for spec in specs:
            model_key = spec["model_key"]
            pending: list[tuple[int, str]] = []
            for k_loops in loops_list:
                for tk in PHASE13A_TASKS:
                    jpath = _looped_json_path(out_dir, model_key, k_loops, tk)
                    if resume and _is_valid_json(jpath):
                        print(f"[Exp13A Resume] Reusing {jpath.name}", flush=True)
                    else:
                        pending.append((k_loops, tk))

            if not pending:
                continue
            if _watchdog_expired(run_start_ts, max_minutes, f"13a:{model_key}"):
                return True

            source, bounds = _resolve_source(spec, dry, dry_models)
            sl = _load_slice(
                source,
                start=bounds[0],
                end=bounds[1],
                device=device,
                compute_dtype=compute_dtype,
                mode=spec["mode"],
                zero_mlp=spec["zero_mlp"],
                shuffle_seed=int(seed) + 77,
                grad_checkpointing=False,
            )
            frozen_params = sum(p.numel() for p in sl.parameters())
            stopped = False
            try:
                for k_loops, tk in pending:
                    if _watchdog_expired(run_start_ts, max_minutes, f"13a:{model_key}:K{k_loops}:{tk}"):
                        stopped = True
                        break
                    task_train = _make_task(tk, dry=dry, for_train=True)
                    task_eval = _make_task(tk, dry=dry, for_train=False)
                    loss_kind = _task_loss_kind(task_train, tk)
                    num_classes = getattr(task_train, "num_classes", None)

                    model = LoopedCrystalModel(
                        backbone=sl,
                        input_dim=int(task_train.input_dim),
                        output_dim=int(task_train.output_dim),
                        loss_kind=loss_kind,
                        n_loops=int(k_loops),
                        bridge_rank=4,
                        num_classes=num_classes,
                        use_rms_matcher=True,
                        pre_readout_rmsnorm=True,
                        init_seed=int(seed),
                    ).to(device)

                    cfg = _make_train_cfg(
                        task_key=tk,
                        loss_kind=loss_kind,
                        steps=steps,
                        batch_size=batch_size,
                        lr=lr,
                        seed=seed,
                        dry=dry,
                    )
                    print(
                        f"[Exp13A Train] model={model_key} K={k_loops} task={tk} "
                        f"loss_kind={loss_kind} trainable={model.trainable_param_count():,} "
                        f"bridge={model.bridge_param_count():,} frozen={frozen_params:,}",
                        flush=True,
                    )
                    res = train_transfer(
                        model=model,
                        task=task_train,
                        cfg=cfg,
                        device=device,
                        verbose=not dry,
                        eval_task=task_eval,
                    )
                    payload: dict[str, Any] = {
                        "phase": "13a",
                        "model_key": model_key,
                        "repo_id": repo_id,
                        "slice_bounds": list(bounds),
                        "zero_mlp": bool(spec["zero_mlp"]),
                        "mode": spec["mode"],
                        "n_loops": int(k_loops),
                        "bridge_rank": 4,
                        "bridge_params": model.bridge_param_count(),
                        "task": tk,
                        "loss_kind": loss_kind,
                        **res,
                    }

                    if tk == "p2":
                        lorenz_res = evaluate_free_running_lorenz_lobes(
                            model=model,
                            task=task_eval,
                            n_episodes=2 if dry else 32,
                            context_len=8 if dry else 32,
                            rollout_steps=10 if dry else 120,
                            device=device,
                            seed=13001,
                        )
                        payload["lorenz_lobes"] = lorenz_res

                    _write_json_atomic(_looped_json_path(out_dir, model_key, k_loops, tk), payload)
                    del model
                    _cleanup_cuda()
            finally:
                del sl
                _cleanup_cuda()

            if stopped:
                return True

        if repo_id not in keep_repos:
            _maybe_evict(repo_id, "13a", dry=dry, no_evict=no_evict)

    return False


# ---------------------------------------------------------------------------
# Phase 13B: Smooth vs. Tropical Impossibility Boundary
# ---------------------------------------------------------------------------

def run_phase_13b(
    *,
    out_dir: Path,
    device: torch.device,
    compute_dtype: torch.dtype,
    steps: int,
    batch_size: int,
    lr: float,
    seed: int,
    dry: bool,
    resume: bool,
    no_evict: bool,
    dry_models: dict[str, Path] | None,
    run_start_ts: float,
    max_minutes: float,
) -> bool:
    """Run Phase 13B. Returns True if stopped early by watchdog."""
    print("=== Phase 13B: Smooth vs. Tropical Impossibility Boundary ===", flush=True)

    repo_order: list[str] = []
    for spec in PHASE13B_MODELS:
        if spec["repo_id"] not in repo_order:
            repo_order.append(spec["repo_id"])

    for repo_id in repo_order:
        specs = [s for s in PHASE13B_MODELS if s["repo_id"] == repo_id]
        for spec in specs:
            model_key = spec["model_key"]
            pending: list[str] = []
            for tk in PHASE13B_TASKS:
                jpath = _tropical_json_path(out_dir, model_key, tk)
                if resume and _is_valid_json(jpath):
                    print(f"[Exp13B Resume] Reusing {jpath.name}", flush=True)
                else:
                    pending.append(tk)

            if not pending:
                continue
            if _watchdog_expired(run_start_ts, max_minutes, f"13b:{model_key}"):
                return True

            source, bounds = _resolve_source(spec, dry, dry_models)
            sl = _load_slice(
                source,
                start=bounds[0],
                end=bounds[1],
                device=device,
                compute_dtype=compute_dtype,
                mode=spec["mode"],
                zero_mlp=spec["zero_mlp"],
                shuffle_seed=int(seed) + 77,
                grad_checkpointing=False,
            )
            frozen_params = sum(p.numel() for p in sl.parameters())
            stopped = False
            try:
                for tk in pending:
                    if _watchdog_expired(run_start_ts, max_minutes, f"13b:{model_key}:{tk}"):
                        stopped = True
                        break
                    task_train = _make_task(tk, dry=dry, for_train=True)
                    task_eval = _make_task(tk, dry=dry, for_train=False)
                    loss_kind = _task_loss_kind(task_train, tk)

                    model = LinearTransferModel(
                        backbone=sl,
                        input_dim=int(task_train.input_dim),
                        output_dim=int(task_train.output_dim),
                        stats_matcher=ScalarRMSMatcher(init_rms=1.0),
                        init_seed=int(seed),
                        loss_kind=loss_kind,
                        pre_readout_rmsnorm=True,
                    ).to(device)

                    cfg = _make_train_cfg(
                        task_key=tk,
                        loss_kind=loss_kind,
                        steps=steps,
                        batch_size=batch_size,
                        lr=lr,
                        seed=seed,
                        dry=dry,
                    )
                    print(
                        f"[Exp13B Train] model={model_key} task={tk} "
                        f"zero_mlp={spec['zero_mlp']} mode={spec['mode']} "
                        f"frozen={frozen_params:,}",
                        flush=True,
                    )
                    res = train_transfer(
                        model=model,
                        task=task_train,
                        cfg=cfg,
                        device=device,
                        verbose=not dry,
                        eval_task=task_eval,
                    )

                    disc_profile = evaluate_discontinuity_profile(
                        model=model,
                        task=task_eval,
                        length=16 if dry else 64,
                        n_episodes=4 if dry else 128,
                        device=device,
                        seed=13002,
                        batch_size=4 if dry else 32,
                    )

                    payload: dict[str, Any] = {
                        "phase": "13b",
                        "model_key": model_key,
                        "repo_id": repo_id,
                        "slice_bounds": list(bounds),
                        "zero_mlp": bool(spec["zero_mlp"]),
                        "mode": spec["mode"],
                        "task": tk,
                        "loss_kind": loss_kind,
                        "discontinuity_profile": disc_profile,
                        **res,
                    }
                    _write_json_atomic(_tropical_json_path(out_dir, model_key, tk), payload)
                    del model
                    _cleanup_cuda()
            finally:
                del sl
                _cleanup_cuda()

            if stopped:
                return True

        _maybe_evict(repo_id, "13b", dry=dry, no_evict=no_evict)

    return False


# ---------------------------------------------------------------------------
# Summary Aggregation
# ---------------------------------------------------------------------------

def build_summary(out_dir: Path) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "experiment": "exp13_depth_tropical",
        "phase13a": {},
        "phase13b": {},
    }

    p13a_dir = out_dir / "phase13a"
    if p13a_dir.is_dir():
        for jpath in sorted(p13a_dir.glob("looped_*.json")):
            try:
                rec = _read_json(jpath)
            except Exception:
                continue
            key = jpath.stem
            summary["phase13a"][key] = {
                "model_key": rec.get("model_key"),
                "n_loops": rec.get("n_loops"),
                "task": rec.get("task"),
                "loss_kind": rec.get("loss_kind"),
                "bridge_params": rec.get("bridge_params"),
                "trainable_params": rec.get("trainable_params"),
                "frozen_params": rec.get("frozen_params"),
                "final_eval": rec.get("final_eval"),
                "lorenz_lobes": rec.get("lorenz_lobes"),
            }

    p13b_dir = out_dir / "phase13b"
    if p13b_dir.is_dir():
        for jpath in sorted(p13b_dir.glob("tropical_*.json")):
            try:
                rec = _read_json(jpath)
            except Exception:
                continue
            key = jpath.stem
            summary["phase13b"][key] = {
                "model_key": rec.get("model_key"),
                "zero_mlp": rec.get("zero_mlp"),
                "mode": rec.get("mode"),
                "task": rec.get("task"),
                "frozen_params": rec.get("frozen_params"),
                "final_eval": rec.get("final_eval"),
                "discontinuity_profile": rec.get("discontinuity_profile"),
            }

    _write_json_atomic(out_dir / "summary.json", summary)
    return summary


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Exp 13: Depth & Boundaries of Platonic Operators"
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="bfloat16",
        choices=("bfloat16", "float32"),
    )
    parser.add_argument(
        "--phases",
        nargs="+",
        default=list(VALID_PHASES),
        choices=VALID_PHASES,
    )
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry", action="store_true")
    parser.add_argument("--no-evict", action="store_true")
    parser.add_argument("--max-minutes", type=float, default=0.0)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    run_start_ts = time.time()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu" if args.dry else args.device)
    compute_dtype = _resolve_dtype(args.dtype, device)
    phases = list(dict.fromkeys(args.phases))

    dry_models = _ensure_dry_models(out_dir) if args.dry else None
    keep_for_13b = {QWEN3_30B_REPO, QWEN7B_REPO} if "13b" in phases else set()

    stopped = False
    if "13a" in phases:
        stopped = run_phase_13a(
            out_dir=out_dir,
            device=device,
            compute_dtype=compute_dtype,
            steps=args.steps,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed,
            dry=args.dry,
            resume=args.resume,
            no_evict=args.no_evict,
            dry_models=dry_models,
            run_start_ts=run_start_ts,
            max_minutes=args.max_minutes,
            keep_repos=keep_for_13b,
        )

    if not stopped and "13b" in phases:
        stopped = run_phase_13b(
            out_dir=out_dir,
            device=device,
            compute_dtype=compute_dtype,
            steps=args.steps,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed,
            dry=args.dry,
            resume=args.resume,
            no_evict=args.no_evict,
            dry_models=dry_models,
            run_start_ts=run_start_ts,
            max_minutes=args.max_minutes,
        )

    build_summary(out_dir)
    elapsed_s = time.time() - run_start_ts
    print(
        f"[Exp13 Done] phases={phases} stopped_by_watchdog={stopped} "
        f"elapsed={elapsed_s:.1f}s summary={out_dir / 'summary.json'}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
