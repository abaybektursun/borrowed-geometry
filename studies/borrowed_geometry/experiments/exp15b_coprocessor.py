#!/usr/bin/env python3
"""Exp 15B: The Platonic Coprocessor — One Immutable 288 MB Crystal Driving
3 Real-World / High-D Streams at >100 Hz + True Split-Brain Double-Necessity.

Phases:
  - ``world1_ecg``: Real Human Clinical Biosignals (PhysioNet MIT-BIH 2-lead ECG,
    16 train subjects -> 8 completely unseen held-out patients; L=16 train,
    L=16/32/64 OOD eval). Compares ``Qwen3-30B Attn-Only + Lens`` vs
    ``RowShuffle(Attn-Only) + Lens`` vs ``FF-RLS`` vs ``Linear AR(4)`` vs
    ``Scratch Transformer``.
  - ``world2_ks``: Spatiotemporal Chaos (1D Kuramoto-Sivashinsky PDE, d=16 real
    Fourier modes + mid-episode viscosity shock; L=16 train, L=16/32/64 eval).
    Compares ``Qwen3-30B Attn-Only + Lens (K=1 & K=2)`` vs
    ``RowShuffle(Attn-Only) + Lens`` vs ``FF-RLS`` vs ``Linear AR(4)`` vs
    ``Scratch Transformer``.
  - ``world3_contact``: Nonlocal Contact-Rich Multi-Joint Robotics under Hidden
    Mid-Stride Actuator Failure (``ContactHopperFaultEnv``, t_shock=40).
    Full 5-way Double-Necessity comparison (+ Oracle & Nominal baselines):
      1. ``Qwen3-30B Attn-Only + Tropical SwiGLU Cartridge (d_ff=128)``
      2. ``Qwen3-30B Attn-Only + Linear Lens`` (no MLP)
      3. ``RowShuffle(Attn-Only) + Tropical SwiGLU Cartridge (d_ff=128)``
      4. ``FF-RLS (0.92)``
      5. ``Scratch Transformer`` (~6M params)
  - ``hotswap``: Single-process hot-swap systems benchmark mounting all 3 worlds
    onto ONE resident ``Qwen3-30B Attn-Only`` crystal, writing
    ``hotswap_benchmark.json`` and ``summary.json``.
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
import torch.nn as nn

from studies.borrowed_geometry.lib.backbones import (
    FrozenHFSlice,
    ScalarRMSMatcher,
    evict_hf_model_cache,
)
from studies.borrowed_geometry.lib.exp14_periodic_splitbrain import (
    SplitBrainDomainGraftModel,
)
from studies.borrowed_geometry.lib.exp15b_coprocessor import (
    ContactControllerWrapper,
    ContactHopperFaultEnv,
    KuramotoSivashinskyPDETask,
    NominalContactController,
    OnlineFFRLSController,
    OracleContactController,
    PhysioNetECGTask,
    ScratchTransformerController,
    benchmark_hot_swap_coprocessor,
    evaluate_contact_controller,
    evaluate_streaming_ff_rls,
    evaluate_streaming_linear_ar,
    train_contact_dagger,
)
from studies.borrowed_geometry.lib.transfer import (
    LinearTransferModel,
    LoopedFrozenControllerModel,
    TrainConfig,
    evaluate_lengths,
    train_transfer,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VALID_PHASES: tuple[str, ...] = ("world1_ecg", "world2_ks", "world3_contact", "hotswap")
QWEN3_30B_REPO = "Qwen/Qwen3-30B-A3B"
QWEN3_30B_SLICE: tuple[int, int] = (16, 23)


# ---------------------------------------------------------------------------
# Atomic IO, Watchdog & Model Loading Helpers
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


def _save_torch_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def _trainable_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu() for k, v in model.named_parameters() if v.requires_grad}


def _load_trainable_state_dict(model: nn.Module, state_dict: dict[str, torch.Tensor]) -> None:
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if unexpected:
        raise RuntimeError(f"Unexpected keys loading trainable_state_dict: {unexpected}")
    expected = {k for k, v in model.named_parameters() if v.requires_grad}
    missing_trainable = sorted(expected & set(missing))
    if missing_trainable:
        raise RuntimeError(f"Missing trainable keys loading trainable_state_dict: {missing_trainable}")


def _cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _resolve_dtype(dtype_str: str, device: torch.device) -> torch.dtype:
    key = dtype_str.strip().lower()
    if key == "bfloat16":
        return torch.float32 if device.type == "cpu" else torch.bfloat16
    if key == "float32":
        return torch.float32
    raise ValueError(f"Unsupported --dtype {dtype_str!r}; expected 'bfloat16' or 'float32'")


def _watchdog_expired(run_start_ts: float, max_minutes: float, context: str) -> bool:
    if max_minutes <= 0.0:
        return False
    elapsed_min = (time.time() - run_start_ts) / 60.0
    if elapsed_min >= max_minutes:
        print(
            f"[Exp15B Watchdog] Elapsed {elapsed_min:.1f} min >= --max-minutes={max_minutes:.1f} "
            f"before {context}; stopping gracefully (re-run with --resume).",
            flush=True,
        )
        return True
    return False


def _ensure_dry_qwen3_model(out_dir: Path) -> Path:
    """Create a tiny 4-layer Qwen3Moe safetensors checkpoint for --dry CPU smoke mode."""
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    path = out_dir / "_dry_models" / "qwen3_30b_tiny"
    if not (path / "config.json").is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.manual_seed(1504)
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
        Qwen3MoeForCausalLM(cfg).eval().save_pretrained(path, safe_serialization=True)
    return path


def _load_qwen3_attn_slice(
    *,
    dry: bool,
    dry_model_dir: Path | None,
    device: torch.device,
    compute_dtype: torch.dtype,
    mode: str = "pretrained",
    shuffle_seed: int = 77,
) -> tuple[FrozenHFSlice, tuple[int, int]]:
    if dry:
        assert dry_model_dir is not None
        source: str | Path = dry_model_dir
        bounds = (1, 2)
    else:
        source = QWEN3_30B_REPO
        bounds = QWEN3_30B_SLICE

    sl = FrozenHFSlice.from_pretrained_selective(
        source,
        start=bounds[0],
        end=bounds[1],
        compute_dtype=compute_dtype,
        mode=mode,
        shuffle_seed=shuffle_seed,
        device=device,
        zero_mlp=True,
    )
    return sl, bounds


def _build_linear_lens(
    backbone: nn.Module,
    input_dim: int,
    output_dim: int,
    *,
    seed: int,
) -> LinearTransferModel:
    return LinearTransferModel(
        backbone=backbone,
        input_dim=input_dim,
        output_dim=output_dim,
        stats_matcher=ScalarRMSMatcher(init_rms=1.0),
        init_seed=seed,
        loss_kind="mse",
        pre_readout_rmsnorm=True,
    )


def _build_scratch_model(input_dim: int, output_dim: int, *, dry: bool, seed: int) -> ScratchTransformerController:
    if dry:
        return ScratchTransformerController(
            input_dim=input_dim,
            output_dim=output_dim,
            hidden_dim=32,
            num_layers=2,
            n_heads=4,
            intermediate_dim=64,
            loss_kind="mse",
            init_seed=seed,
        )
    # ~6.0M trainable parameters (matched budget to Split-Brain / Looped controllers)
    return ScratchTransformerController(
        input_dim=input_dim,
        output_dim=output_dim,
        hidden_dim=320,
        num_layers=6,
        n_heads=8,
        intermediate_dim=864,
        loss_kind="mse",
        init_seed=seed,
    )


def _train_and_eval_sequence_model(
    model: nn.Module,
    train_task: Any,
    eval_task: Any,
    *,
    train_length: int,
    eval_lengths: Sequence[int],
    steps: int,
    batch_size: int,
    lr: float,
    seed: int,
    device: torch.device,
    eval_samples: int,
    eval_tag: str,
    dry: bool,
) -> dict[str, Any]:
    cfg = TrainConfig(
        total_steps=int(steps),
        batch_size=int(batch_size),
        train_min_len=int(train_length),
        train_max_len=int(train_length),
        lr=float(lr),
        warmup_steps=min(500, max(1, int(steps) // 10)),
        seed=int(seed),
        eval_every=max(1, int(steps) // 2),
        eval_lengths=tuple(int(L) for L in eval_lengths),
        eval_samples_per_length=int(eval_samples),
        eval_batch_size=min(int(batch_size), int(eval_samples)),
        log_every=max(1, int(steps) // 4),
        loss_kind="mse",
    )
    train_log = train_transfer(
        model,
        train_task,
        cfg,
        device=device,
        eval_task=eval_task,
        verbose=not dry,
    )
    eval_metrics = evaluate_lengths(
        model,
        eval_task,
        lengths=list(eval_lengths),
        batch_size=min(int(batch_size), int(eval_samples)),
        samples_per_length=int(eval_samples),
        device=device,
        eval_tag=eval_tag,
    )
    return {
        "trainable_params": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        "frozen_params": int(sum(p.numel() for p in model.parameters() if not p.requires_grad)),
        "train_final_loss": float(train_log.get("final_loss", float("nan"))),
        "eval_metrics": {k: float(v) for k, v in eval_metrics.items()},
    }


# ---------------------------------------------------------------------------
# Phase 1: World 1 — Real Human Clinical Biosignals (PhysioNet MIT-BIH ECG)
# ---------------------------------------------------------------------------

def run_phase_world1_ecg(
    *,
    out_dir: Path,
    device: torch.device,
    compute_dtype: torch.dtype,
    dry: bool,
    dry_model_dir: Path | None,
    resume: bool,
    seed: int,
    steps: int,
    batch_size: int,
    lr: float,
    run_start_ts: float,
    max_minutes: float,
) -> bool:
    res_path = out_dir / "world1_ecg" / "results.json"
    ckpt_path = out_dir / "ckpts" / "world1_ecg_qwen3_30b_attn_only.pt"
    if resume and _is_valid_json(res_path) and ckpt_path.is_file():
        print("[Exp15B Resume] Phase world1_ecg already complete; skipping.", flush=True)
        return False

    if _watchdog_expired(run_start_ts, max_minutes, "world1_ecg"):
        return True

    cache_dir = out_dir / "_physionet_cache"
    train_task = PhysioNetECGTask(
        split="train",
        cache_dir=cache_dir,
        synthetic_fallback=dry,
    )
    eval_task = PhysioNetECGTask(
        split="test",
        cache_dir=cache_dir,
        synthetic_fallback=dry,
    )

    train_L = 16
    eval_Ls = (16, 32, 64)
    eff_steps = 4 if dry else int(steps)
    eff_bs = 8 if dry else int(batch_size)
    eff_eval_n = 8 if dry else 128

    results: dict[str, Any] = {
        "world": "world1_ecg",
        "source_mode": train_task.source_mode,
        "train_subjects": list(train_task.records),
        "test_subjects": list(eval_task.records),
        "train_length": train_L,
        "eval_lengths": list(eval_Ls),
        "models": {},
    }

    # Classical baselines: FF-RLS & Linear AR(4)
    results["models"]["ff_rls"] = {
        "eval_metrics": evaluate_streaming_ff_rls(
            eval_task, eval_Ls, n_episodes=eff_eval_n, lam=0.92, eval_tag="exp15b_ecg"
        )
    }
    results["models"]["linear_ar4"] = {
        "eval_metrics": evaluate_streaming_linear_ar(
            train_task,
            eval_task,
            eval_Ls,
            ar_order=4,
            train_length=train_L,
            n_train_episodes=32 if dry else 1024,
            n_eval_episodes=eff_eval_n,
            eval_tag="exp15b_ecg",
        )
    }

    # Scratch Transformer
    scratch = _build_scratch_model(2, 2, dry=dry, seed=seed).to(device)
    try:
        results["models"]["scratch_transformer"] = _train_and_eval_sequence_model(
            scratch,
            train_task,
            eval_task,
            train_length=train_L,
            eval_lengths=eval_Ls,
            steps=eff_steps,
            batch_size=eff_bs,
            lr=lr,
            seed=seed,
            device=device,
            eval_samples=eff_eval_n,
            eval_tag="exp15b_ecg",
            dry=dry,
        )
    finally:
        del scratch
        _cleanup_cuda()

    # Qwen3-30B Attn-Only + Linear Lens (and RowShuffle control)
    for mkey, mode in (("qwen3_30b_attn_only", "pretrained"), ("qwen3_30b_row_shuffle", "row_shuffle")):
        if _watchdog_expired(run_start_ts, max_minutes, f"world1_ecg:{mkey}"):
            return True
        sl, bounds = _load_qwen3_attn_slice(
            dry=dry,
            dry_model_dir=dry_model_dir,
            device=device,
            compute_dtype=compute_dtype,
            mode=mode,
            shuffle_seed=seed + 77,
        )
        model = _build_linear_lens(sl, 2, 2, seed=seed).to(device)
        try:
            res = _train_and_eval_sequence_model(
                model,
                train_task,
                eval_task,
                train_length=train_L,
                eval_lengths=eval_Ls,
                steps=eff_steps,
                batch_size=eff_bs,
                lr=lr,
                seed=seed,
                device=device,
                eval_samples=eff_eval_n,
                eval_tag="exp15b_ecg",
                dry=dry,
            )
            res["slice_bounds"] = list(bounds)
            res["mode"] = mode
            results["models"][mkey] = res
            if mkey == "qwen3_30b_attn_only":
                _save_torch_atomic(
                    ckpt_path,
                    {
                        "trainable_state_dict": _trainable_state_dict(model),
                        "input_dim": 2,
                        "output_dim": 2,
                        "slice_bounds": list(bounds),
                    },
                )
        finally:
            del model, sl
            _cleanup_cuda()

    _write_json_atomic(res_path, results)
    print(f"[Exp15B] Completed world1_ecg -> {res_path}", flush=True)
    return False


# ---------------------------------------------------------------------------
# Phase 2: World 2 — Spatiotemporal Chaos (Kuramoto-Sivashinsky PDE)
# ---------------------------------------------------------------------------

def run_phase_world2_ks(
    *,
    out_dir: Path,
    device: torch.device,
    compute_dtype: torch.dtype,
    dry: bool,
    dry_model_dir: Path | None,
    resume: bool,
    seed: int,
    steps: int,
    batch_size: int,
    lr: float,
    run_start_ts: float,
    max_minutes: float,
) -> bool:
    res_path = out_dir / "world2_ks" / "results.json"
    ckpt_path = out_dir / "ckpts" / "world2_ks_qwen3_30b_attn_only_k1.pt"
    if resume and _is_valid_json(res_path) and ckpt_path.is_file():
        print("[Exp15B Resume] Phase world2_ks already complete; skipping.", flush=True)
        return False

    if _watchdog_expired(run_start_ts, max_minutes, "world2_ks"):
        return True

    train_task = KuramotoSivashinskyPDETask(
        pool_size=24 if dry else 2048,
        pool_length=32 if dry else 64,
        n_burnin=20 if dry else 120,
        pool_seed=seed + 2001,
    )
    eval_task = KuramotoSivashinskyPDETask(
        pool_size=0,
        n_burnin=20 if dry else 120,
    )

    train_L = 16
    eval_Ls = (16, 32) if dry else (16, 32, 64)
    eff_steps = 4 if dry else int(steps)
    eff_bs = 8 if dry else int(batch_size)
    eff_eval_n = 8 if dry else 128

    results: dict[str, Any] = {
        "world": "world2_ks",
        "d_modes": 16,
        "train_length": train_L,
        "eval_lengths": list(eval_Ls),
        "models": {},
    }

    # Classical baselines
    results["models"]["ff_rls"] = {
        "eval_metrics": evaluate_streaming_ff_rls(
            eval_task, eval_Ls, n_episodes=eff_eval_n, lam=0.92, eval_tag="exp15b_ks"
        )
    }
    results["models"]["linear_ar4"] = {
        "eval_metrics": evaluate_streaming_linear_ar(
            train_task,
            eval_task,
            eval_Ls,
            ar_order=4,
            train_length=train_L,
            n_train_episodes=24 if dry else 1024,
            n_eval_episodes=eff_eval_n,
            eval_tag="exp15b_ks",
        )
    }

    # Scratch Transformer
    scratch = _build_scratch_model(16, 16, dry=dry, seed=seed).to(device)
    try:
        results["models"]["scratch_transformer"] = _train_and_eval_sequence_model(
            scratch,
            train_task,
            eval_task,
            train_length=train_L,
            eval_lengths=eval_Ls,
            steps=eff_steps,
            batch_size=eff_bs,
            lr=lr,
            seed=seed,
            device=device,
            eval_samples=eff_eval_n,
            eval_tag="exp15b_ks",
            dry=dry,
        )
    finally:
        del scratch
        _cleanup_cuda()

    # Qwen3-30B Attn-Only (K=1 & K=2)
    sl, bounds = _load_qwen3_attn_slice(
        dry=dry,
        dry_model_dir=dry_model_dir,
        device=device,
        compute_dtype=compute_dtype,
        mode="pretrained",
    )
    try:
        model_k1 = _build_linear_lens(sl, 16, 16, seed=seed).to(device)
        res_k1 = _train_and_eval_sequence_model(
            model_k1,
            train_task,
            eval_task,
            train_length=train_L,
            eval_lengths=eval_Ls,
            steps=eff_steps,
            batch_size=eff_bs,
            lr=lr,
            seed=seed,
            device=device,
            eval_samples=eff_eval_n,
            eval_tag="exp15b_ks",
            dry=dry,
        )
        res_k1["slice_bounds"] = list(bounds)
        res_k1["num_passes"] = 1
        results["models"]["qwen3_30b_attn_only_k1"] = res_k1
        _save_torch_atomic(
            ckpt_path,
            {
                "trainable_state_dict": _trainable_state_dict(model_k1),
                "input_dim": 16,
                "output_dim": 16,
                "slice_bounds": list(bounds),
            },
        )
        del model_k1

        if _watchdog_expired(run_start_ts, max_minutes, "world2_ks:k2"):
            return True

        model_k2 = LoopedFrozenControllerModel(
            backbone=sl,
            input_dim=16,
            output_dim=16,
            num_registers=4,
            num_passes=2,
            bridge_rank=4,
            init_rms=1.0,
            init_seed=seed,
            loss_kind="mse",
        ).to(device)
        res_k2 = _train_and_eval_sequence_model(
            model_k2,
            train_task,
            eval_task,
            train_length=train_L,
            eval_lengths=eval_Ls,
            steps=eff_steps,
            batch_size=eff_bs,
            lr=lr,
            seed=seed,
            device=device,
            eval_samples=eff_eval_n,
            eval_tag="exp15b_ks",
            dry=dry,
        )
        res_k2["slice_bounds"] = list(bounds)
        res_k2["num_passes"] = 2
        results["models"]["qwen3_30b_attn_only_k2"] = res_k2
        del model_k2
    finally:
        del sl
        _cleanup_cuda()

    # RowShuffle(Attn-Only) + Linear Lens
    sl_shuf, bounds_shuf = _load_qwen3_attn_slice(
        dry=dry,
        dry_model_dir=dry_model_dir,
        device=device,
        compute_dtype=compute_dtype,
        mode="row_shuffle",
        shuffle_seed=seed + 77,
    )
    model_shuf = _build_linear_lens(sl_shuf, 16, 16, seed=seed).to(device)
    try:
        res_shuf = _train_and_eval_sequence_model(
            model_shuf,
            train_task,
            eval_task,
            train_length=train_L,
            eval_lengths=eval_Ls,
            steps=eff_steps,
            batch_size=eff_bs,
            lr=lr,
            seed=seed,
            device=device,
            eval_samples=eff_eval_n,
            eval_tag="exp15b_ks",
            dry=dry,
        )
        res_shuf["slice_bounds"] = list(bounds_shuf)
        res_shuf["mode"] = "row_shuffle"
        results["models"]["qwen3_30b_row_shuffle"] = res_shuf
    finally:
        del model_shuf, sl_shuf
        _cleanup_cuda()

    _write_json_atomic(res_path, results)
    print(f"[Exp15B] Completed world2_ks -> {res_path}", flush=True)
    return False


# ---------------------------------------------------------------------------
# Phase 3: World 3 — Contact-Rich Robotics + Hidden Actuator Fault (5-Way)
# ---------------------------------------------------------------------------

def run_phase_world3_contact(
    *,
    out_dir: Path,
    device: torch.device,
    compute_dtype: torch.dtype,
    dry: bool,
    dry_model_dir: Path | None,
    resume: bool,
    seed: int,
    lr: float,
    run_start_ts: float,
    max_minutes: float,
) -> bool:
    res_path = out_dir / "world3_contact" / "results.json"
    ckpt_path = out_dir / "ckpts" / "world3_contact_qwen3_30b_split_brain.pt"
    if resume and _is_valid_json(res_path) and ckpt_path.is_file():
        print("[Exp15B Resume] Phase world3_contact already complete; skipping.", flush=True)
        return False

    if _watchdog_expired(run_start_ts, max_minutes, "world3_contact"):
        return True

    env = ContactHopperFaultEnv(T=20, t_shock=10) if dry else ContactHopperFaultEnv(T=100, t_shock=40)
    eval_n = 4 if dry else 64
    ctx_len = 8 if dry else 32
    d_ff = 16 if dry else 128

    dagger_kw: dict[str, Any] = {
        "device": device,
        "n_rounds": 1 if dry else 4,
        "init_steps": 2 if dry else 1200,
        "dagger_steps": 2 if dry else 400,
        "batch_size": 4 if dry else 32,
        "n_rollout_eps": 4 if dry else 64,
        "lr": float(lr),
        "seed": int(seed),
        "verbose": not dry,
        "context_len": ctx_len,
    }

    results: dict[str, Any] = {
        "world": "world3_contact",
        "env": env.name,
        "T": env.T,
        "t_shock": env.t_shock,
        "context_len": ctx_len,
        "d_ff": d_ff,
        "n_eval_episodes": eval_n,
        "baselines": {
            "oracle": evaluate_contact_controller(OracleContactController(), env, n_episodes=eval_n, seed=15901),
            "nominal_pd": evaluate_contact_controller(NominalContactController(), env, n_episodes=eval_n, seed=15901),
        },
        "models": {},
    }

    # 4. FF-RLS (0.92)
    results["models"]["ff_rls_092"] = {
        "closed_loop_metrics": evaluate_contact_controller(
            OnlineFFRLSController(lam=0.92), env, n_episodes=eval_n, seed=15901
        )
    }

    # 5. Scratch Transformer (~6M params)
    scratch = _build_scratch_model(env.input_dim, env.output_dim, dry=dry, seed=seed).to(device)
    try:
        dlog = train_contact_dagger(scratch, env, **dagger_kw)
        wrap = ContactControllerWrapper(scratch, env, device=device, context_len=ctx_len)
        results["models"]["scratch_transformer"] = {
            "trainable_params": int(scratch.trainable_param_count()),
            "dagger_summary": dlog,
            "closed_loop_metrics": evaluate_contact_controller(wrap, env, n_episodes=eval_n, seed=15901),
        }
    finally:
        del scratch
        _cleanup_cuda()

    # 1 & 2. Qwen3-30B Attn-Only: Split-Brain Tropical SwiGLU Cartridge vs Linear Lens
    sl, bounds = _load_qwen3_attn_slice(
        dry=dry,
        dry_model_dir=dry_model_dir,
        device=device,
        compute_dtype=compute_dtype,
        mode="pretrained",
    )
    try:
        # 1. Split-Brain (Attn-Only CPU + Tropical SwiGLU Cartridge)
        sb_model = SplitBrainDomainGraftModel(
            attn_only_backbone=sl,
            input_dim=env.input_dim,
            output_dim=env.output_dim,
            loss_kind="mse",
            d_ff=d_ff,
            use_rms_matcher=True,
            pre_readout_rmsnorm=True,
            init_seed=seed,
        ).to(device)
        dlog_sb = train_contact_dagger(sb_model, env, **dagger_kw)
        wrap_sb = ContactControllerWrapper(sb_model, env, device=device, context_len=ctx_len)
        results["models"]["qwen3_30b_split_brain"] = {
            "slice_bounds": list(bounds),
            "d_ff": d_ff,
            "trainable_params": int(sb_model.trainable_param_count()),
            "graft_params": int(sb_model.graft_param_count()),
            "frozen_params": int(sb_model.frozen_param_count()),
            "dagger_summary": dlog_sb,
            "closed_loop_metrics": evaluate_contact_controller(wrap_sb, env, n_episodes=eval_n, seed=15901),
        }
        _save_torch_atomic(
            ckpt_path,
            {
                "trainable_state_dict": _trainable_state_dict(sb_model),
                "input_dim": env.input_dim,
                "output_dim": env.output_dim,
                "d_ff": d_ff,
                "slice_bounds": list(bounds),
            },
        )
        del sb_model, wrap_sb

        if _watchdog_expired(run_start_ts, max_minutes, "world3_contact:linear_lens"):
            return True

        # 2. Attn-Only + Linear Lens (no MLP)
        lin_model = _build_linear_lens(sl, env.input_dim, env.output_dim, seed=seed).to(device)
        dlog_lin = train_contact_dagger(lin_model, env, **dagger_kw)
        wrap_lin = ContactControllerWrapper(lin_model, env, device=device, context_len=ctx_len)
        results["models"]["qwen3_30b_linear_lens"] = {
            "slice_bounds": list(bounds),
            "trainable_params": int(lin_model.trainable_param_count()),
            "frozen_params": int(lin_model.frozen_param_count()),
            "dagger_summary": dlog_lin,
            "closed_loop_metrics": evaluate_contact_controller(wrap_lin, env, n_episodes=eval_n, seed=15901),
        }
        del lin_model, wrap_lin
    finally:
        del sl
        _cleanup_cuda()

    # 3. RowShuffle(Attn-Only) + Tropical SwiGLU Cartridge (isolates Attention CPU!)
    sl_shuf, bounds_shuf = _load_qwen3_attn_slice(
        dry=dry,
        dry_model_dir=dry_model_dir,
        device=device,
        compute_dtype=compute_dtype,
        mode="row_shuffle",
        shuffle_seed=seed + 77,
    )
    sb_shuf = SplitBrainDomainGraftModel(
        attn_only_backbone=sl_shuf,
        input_dim=env.input_dim,
        output_dim=env.output_dim,
        loss_kind="mse",
        d_ff=d_ff,
        use_rms_matcher=True,
        pre_readout_rmsnorm=True,
        init_seed=seed,
    ).to(device)
    try:
        dlog_sh = train_contact_dagger(sb_shuf, env, **dagger_kw)
        wrap_sh = ContactControllerWrapper(sb_shuf, env, device=device, context_len=ctx_len)
        results["models"]["qwen3_30b_row_shuffle_split_brain"] = {
            "slice_bounds": list(bounds_shuf),
            "mode": "row_shuffle",
            "d_ff": d_ff,
            "trainable_params": int(sb_shuf.trainable_param_count()),
            "graft_params": int(sb_shuf.graft_param_count()),
            "frozen_params": int(sb_shuf.frozen_param_count()),
            "dagger_summary": dlog_sh,
            "closed_loop_metrics": evaluate_contact_controller(wrap_sh, env, n_episodes=eval_n, seed=15901),
        }
    finally:
        del sb_shuf, sl_shuf
        _cleanup_cuda()

    _write_json_atomic(res_path, results)
    print(f"[Exp15B] Completed world3_contact -> {res_path}", flush=True)
    return False


# ---------------------------------------------------------------------------
# Phase 4: Single-Process Hot-Swap Systems Benchmark + Summary Aggregation
# ---------------------------------------------------------------------------

def run_phase_hotswap(
    *,
    out_dir: Path,
    device: torch.device,
    compute_dtype: torch.dtype,
    dry: bool,
    dry_model_dir: Path | None,
    seed: int,
    no_evict: bool,
) -> dict[str, Any]:
    d_ff = 16 if dry else 128
    sl, bounds = _load_qwen3_attn_slice(
        dry=dry,
        dry_model_dir=dry_model_dir,
        device=device,
        compute_dtype=compute_dtype,
        mode="pretrained",
    )
    try:
        w1 = _build_linear_lens(sl, 2, 2, seed=seed).to(device)
        w2 = _build_linear_lens(sl, 16, 16, seed=seed + 1).to(device)
        w3 = SplitBrainDomainGraftModel(
            attn_only_backbone=sl,
            input_dim=20,
            output_dim=2,
            loss_kind="mse",
            d_ff=d_ff,
            use_rms_matcher=True,
            pre_readout_rmsnorm=True,
            init_seed=seed + 2,
        ).to(device)

        # Load trained checkpoints if present from Phases 1-3
        ckpt_map = [
            ("world1_ecg", w1, out_dir / "ckpts" / "world1_ecg_qwen3_30b_attn_only.pt"),
            ("world2_ks", w2, out_dir / "ckpts" / "world2_ks_qwen3_30b_attn_only_k1.pt"),
            ("world3_contact", w3, out_dir / "ckpts" / "world3_contact_qwen3_30b_split_brain.pt"),
        ]
        loaded_ckpts: dict[str, bool] = {}
        for name, mod, cpath in ckpt_map:
            if cpath.is_file():
                payload = torch.load(cpath, map_location="cpu")
                _load_trainable_state_dict(mod, payload["trainable_state_dict"])
                loaded_ckpts[name] = True
            else:
                loaded_ckpts[name] = False

        bench = benchmark_hot_swap_coprocessor(
            sl,
            {"world1_ecg": w1, "world2_ks": w2, "world3_contact": w3},
            world_seq_lens={"world1_ecg": 16 if dry else 32, "world2_ks": 16 if dry else 32, "world3_contact": 8 if dry else 32},
            device=device,
            n_warmup=2 if dry else 10,
            n_iters=5 if dry else 50,
            seed=seed + 1500,
        )
        bench["repo_id"] = QWEN3_30B_REPO
        bench["slice_bounds"] = list(bounds)
        bench["loaded_trained_ckpts"] = loaded_ckpts
        bench["dry"] = bool(dry)
    finally:
        del sl
        _cleanup_cuda()

    if not dry and not no_evict:
        evict_hf_model_cache(QWEN3_30B_REPO)

    bench_path = out_dir / "hotswap_benchmark.json"
    _write_json_atomic(bench_path, bench)

    # Aggregate summary.json across all available phases
    summary: dict[str, Any] = {
        "experiment": "exp15b_coprocessor",
        "dry": bool(dry),
        "device": str(device),
        "hotswap_benchmark": bench,
        "phases": {},
    }
    for pname in ("world1_ecg", "world2_ks", "world3_contact"):
        p_json = out_dir / pname / "results.json"
        if _is_valid_json(p_json):
            summary["phases"][pname] = _read_json(p_json)

    summary_path = out_dir / "summary.json"
    _write_json_atomic(summary_path, summary)
    print(f"[Exp15B] Completed hotswap -> {bench_path} & {summary_path}", flush=True)
    return bench


# ---------------------------------------------------------------------------
# CLI & Main Entrypoint
# ---------------------------------------------------------------------------

def _parse_phases(raw_phases: Sequence[str]) -> list[str]:
    out: list[str] = []
    for item in raw_phases:
        for tok in item.split(","):
            tok_s = tok.strip()
            if tok_s:
                if tok_s not in VALID_PHASES:
                    raise ValueError(f"Unknown phase {tok_s!r}; valid phases: {VALID_PHASES}")
                if tok_s not in out:
                    out.append(tok_s)
    if not out:
        raise ValueError("At least one phase must be specified")
    return out


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Exp 15B: The Platonic Coprocessor (1 Immutable Crystal -> 3 Real-World Streams + Split-Brain)"
    )
    p.add_argument("--out-dir", type=str, default="studies/borrowed_geometry/results/exp15b")
    p.add_argument("--device", type=str, default="cuda", choices=("cuda", "cpu"))
    p.add_argument("--dtype", type=str, default="bfloat16", choices=("bfloat16", "float32"))
    p.add_argument(
        "--phases",
        nargs="+",
        default=list(VALID_PHASES),
        help=f"Space- or comma-separated subset of: {' '.join(VALID_PHASES)}",
    )
    p.add_argument("--resume", action="store_true", help="Skip already-completed phases")
    p.add_argument("--dry", action="store_true", help="Tiny CPU smoke mode (zero HF/PhysioNet downloads)")
    p.add_argument("--max-minutes", type=float, default=175.0)
    p.add_argument("--no-evict", action="store_true", default=False)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    phases = _parse_phases(args.phases)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cpu" if args.dry else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested, but CUDA is not available")
    compute_dtype = _resolve_dtype(args.dtype, device)

    dry_model_dir = _ensure_dry_qwen3_model(out_dir) if args.dry else None
    run_start_ts = time.time()

    print(
        f"[Exp15B] Starting phases={phases} device={device} dtype={compute_dtype} "
        f"dry={args.dry} out_dir={out_dir}",
        flush=True,
    )

    for phase in phases:
        if phase == "world1_ecg":
            stopped = run_phase_world1_ecg(
                out_dir=out_dir,
                device=device,
                compute_dtype=compute_dtype,
                dry=args.dry,
                dry_model_dir=dry_model_dir,
                resume=args.resume,
                seed=args.seed,
                steps=args.steps,
                batch_size=args.batch_size,
                lr=args.lr,
                run_start_ts=run_start_ts,
                max_minutes=args.max_minutes,
            )
            if stopped:
                return 0
        elif phase == "world2_ks":
            stopped = run_phase_world2_ks(
                out_dir=out_dir,
                device=device,
                compute_dtype=compute_dtype,
                dry=args.dry,
                dry_model_dir=dry_model_dir,
                resume=args.resume,
                seed=args.seed,
                steps=args.steps,
                batch_size=args.batch_size,
                lr=args.lr,
                run_start_ts=run_start_ts,
                max_minutes=args.max_minutes,
            )
            if stopped:
                return 0
        elif phase == "world3_contact":
            stopped = run_phase_world3_contact(
                out_dir=out_dir,
                device=device,
                compute_dtype=compute_dtype,
                dry=args.dry,
                dry_model_dir=dry_model_dir,
                resume=args.resume,
                seed=args.seed,
                lr=args.lr,
                run_start_ts=run_start_ts,
                max_minutes=args.max_minutes,
            )
            if stopped:
                return 0
        elif phase == "hotswap":
            run_phase_hotswap(
                out_dir=out_dir,
                device=device,
                compute_dtype=compute_dtype,
                dry=args.dry,
                dry_model_dir=dry_model_dir,
                seed=args.seed,
                no_evict=args.no_evict,
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
