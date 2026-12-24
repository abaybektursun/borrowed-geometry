#!/usr/bin/env python3
"""Exp 11A ("The Pure-Attention Crystal: Dense vs. MoE Factorization, Zero-MLP Stitching & Memory Boundary").

Interrupt-safe, resumable master runner designed for a single free Colab Ultra L4 (24GB):

  - Phase 1 (``dense_vs_moe``): H1 vs H2 vs H1.5 kill-test on ``Qwen/Qwen2.5-7B``
    (``L10..17``, 8L: ``intact``, ``zero_shot_mlp_abl``, ``attn_only``, ``row_shuffle_attn_only``
    on ``c1a, c2, p2, l4b, p3``) and ``nferruz/ProtGPT2`` (``L12..19``, 8L: ``intact``,
    ``attn_only``, ``row_shuffle_attn_only`` on ``c1a, c2`` with ``pre_readout_rmsnorm=True``
    + fresh ``ScalarRMSMatcher``).
  - Phase 2 (``olmoe``): Cross-family pure-routed MoE replication on ``allenai/OLMoE-1B-7B-0924``
    (``L4..11`` 8L on ``c1a, c2, p2, l4b``; gated full 16L ``L0..15`` on ``c1a, p2`` once
    ``L4..11`` ``attn_only`` beats ``row_shuffle_attn_only``).
  - Phase 3 (``stitch``): Bidirectional zero-shot Ridge circuit stitching (``split=4``,
    all 3 mandatory controls + fp64 SVD ``erank``) on ``c1a`` & ``p2`` across:
      1. ``OLMoE (L4..11, attn_only) <-> Qwen2.5-7B (L10..17, attn_only)`` (ZERO MLPs in either!)
      2. ``OLMoE (L4..11, attn_only) <-> Qwen2.5-7B (L10..17, intact)``
      3. ``Qwen2.5-7B (L10..17, attn_only) <-> Qwen2.5-7B (L10..17, intact)``
  - Phase 4 (``ppl``): Symmetric slice WikiText-2 PPL memory-vs-computation boundary on
    ``Qwen/Qwen2.5-7B`` (``L10..17``), ``OLMoE`` (``L4..11``), and ``OLMoE`` (``L0..15``).
  - Phase 5 (``robotics``): ``~300 MB`` ``Attn-Only`` skeleton on ``CL-Arm2Link`` closed-loop
    DAgger + true ``B=1, T=32`` latency (Hz) & serialized ``.pt`` size (MB) for
    ``Qwen/Qwen3-30B-A3B`` (``L16..23``, ``attn_only`` vs ``row_shuffle_attn_only``) and
    ``Qwen/Qwen2.5-7B`` (``L10..17``, ``attn_only``).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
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
from torch import Tensor

from studies.borrowed_geometry.lib.backbones import (
    FrozenHFSlice,
    ScalarRMSMatcher,
    evict_hf_model_cache,
)
from studies.borrowed_geometry.lib.exp11_attn_crystal import (
    benchmark_b1_latency,
    evaluate_symmetric_slice_wikitext_ppl,
    evaluate_zero_shot_mlp_ablation,
)
from studies.borrowed_geometry.lib.exp8_tomography import compute_roy_vetterli_erank
from studies.borrowed_geometry.lib.exp9_robotics import (
    CLArm2LinkEnv,
    FrozenControllerWrapper,
    NominalPDController,
    OracleController,
    evaluate_closed_loop_controller,
    train_closed_loop_dagger,
)
from studies.borrowed_geometry.lib.geometry import (
    _run_model_capture_layer_steps,
    evaluate_zero_shot_stitch,
    fit_closed_form_ridge_stitch,
)
from studies.borrowed_geometry.lib.physics_tasks import (
    DoublePendulumTask,
    HaarLorenz63Task,
)
from studies.borrowed_geometry.lib.tasks import (
    InContextBilinearRegressionTask,
    InContextLDSTask,
    InContextLinearRegressionTask,
    TaskBatch,
    derive_seed,
)
from studies.borrowed_geometry.lib.transfer import (
    LinearTransferModel,
    TrainConfig,
    train_transfer,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VALID_PHASES: tuple[str, ...] = ("dense_vs_moe", "olmoe", "stitch", "ppl", "robotics")

QWEN7B_REPO = "Qwen/Qwen2.5-7B"
PROTGPT2_REPO = "nferruz/ProtGPT2"
OLMOE_REPO = "allenai/OLMoE-1B-7B-0924"
QWEN3_30B_REPO = "Qwen/Qwen3-30B-A3B"

QWEN7B_TASKS: tuple[str, ...] = ("c1a", "c2", "p2", "l4b", "p3")
QWEN7B_CONDITIONS: tuple[str, ...] = (
    "intact",
    "zero_shot_mlp_abl",
    "attn_only",
    "row_shuffle_attn_only",
)

PROTGPT2_TASKS: tuple[str, ...] = ("c1a", "c2")
PROTGPT2_CONDITIONS: tuple[str, ...] = (
    "intact",
    "attn_only",
    "row_shuffle_attn_only",
)

OLMOE_8L_TASKS: tuple[str, ...] = ("c1a", "c2", "p2", "l4b")
OLMOE_16L_TASKS: tuple[str, ...] = ("c1a", "p2")
OLMOE_CONDITIONS: tuple[str, ...] = (
    "intact",
    "attn_only",
    "row_shuffle_attn_only",
)

STITCH_TASKS: tuple[str, ...] = ("c1a", "p2")
STITCH_PAIRS: tuple[dict[str, str], ...] = (
    {
        "pair_key": "olmoe_attn_to_qwen7b_attn",
        "label": "OLMoE (L4..11, attn_only) <-> Qwen2.5-7B (L10..17, attn_only)",
        "a_mtag": "olmoe_8l",
        "a_cond": "attn_only",
        "b_mtag": "qwen25_7b",
        "b_cond": "attn_only",
    },
    {
        "pair_key": "olmoe_attn_to_qwen7b_intact",
        "label": "OLMoE (L4..11, attn_only) <-> Qwen2.5-7B (L10..17, intact)",
        "a_mtag": "olmoe_8l",
        "a_cond": "attn_only",
        "b_mtag": "qwen25_7b",
        "b_cond": "intact",
    },
    {
        "pair_key": "qwen7b_attn_to_qwen7b_intact",
        "label": "Qwen2.5-7B (L10..17, attn_only) <-> Qwen2.5-7B (L10..17, intact)",
        "a_mtag": "qwen25_7b",
        "a_cond": "attn_only",
        "b_mtag": "qwen25_7b",
        "b_cond": "intact",
    },
)

PPL_ENTRIES: tuple[str, ...] = ("qwen25_7b_L10_17", "olmoe_L4_11", "olmoe_L0_15")

ROBOTICS_CONDITIONS: tuple[dict[str, Any], ...] = (
    {
        "cond_key": "qwen3_30b_attn_only",
        "mtag": "qwen3_30b",
        "repo_id": QWEN3_30B_REPO,
        "mode": "pretrained",
        "zero_mlp": True,
    },
    {
        "cond_key": "qwen3_30b_row_shuffle_attn_only",
        "mtag": "qwen3_30b",
        "repo_id": QWEN3_30B_REPO,
        "mode": "row_shuffle",
        "zero_mlp": True,
    },
    {
        "cond_key": "qwen25_7b_attn_only",
        "mtag": "qwen25_7b",
        "repo_id": QWEN7B_REPO,
        "mode": "pretrained",
        "zero_mlp": True,
    },
)

_PHYSICS_POOL_CACHE: dict[str, Any] = {}


# ---------------------------------------------------------------------------
# Atomic IO, Watchdog, Memory & Cache Helpers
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
        data = _read_json(path)
        return len(data) > 0
    except Exception:
        return False


def _save_torch_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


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
            f"[Exp11A Watchdog] Elapsed {elapsed_min:.1f} min >= --max-minutes={max_minutes:.1f} "
            f"before {context}; stopping gracefully (re-run with --resume).",
            flush=True,
        )
        return True
    return False


def _maybe_evict(repo_id: str, tag: str, dry: bool, no_evict: bool) -> None:
    if dry or no_evict:
        return
    free_gb = evict_hf_model_cache(repo_id)
    print(f"[Exp11A Cache:{tag}] evicted {repo_id} -> {free_gb:.1f} GB free", flush=True)


# ---------------------------------------------------------------------------
# Synthetic Tiny HF Models for --dry CPU Smoke Mode (Zero Network Access)
# ---------------------------------------------------------------------------

def _ensure_dry_models(out_dir: Path) -> dict[str, Path]:
    """Create tiny 4-layer HF safetensors checkpoints on disk for --dry mode."""
    from transformers import (
        GPT2Config,
        GPT2LMHeadModel,
        LlamaConfig,
        LlamaForCausalLM,
        OlmoeConfig,
        OlmoeForCausalLM,
        Qwen3MoeConfig,
        Qwen3MoeForCausalLM,
    )

    dry_root = out_dir / "_dry_models"
    dry_root.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {
        "qwen25_7b": dry_root / "qwen25_7b_tiny",
        "protgpt2": dry_root / "protgpt2_tiny",
        "olmoe": dry_root / "olmoe_tiny",
        "qwen3_30b": dry_root / "qwen3_30b_tiny",
    }

    if not (paths["qwen25_7b"] / "config.json").is_file():
        torch.manual_seed(1101)
        cfg = LlamaConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=256,
        )
        LlamaForCausalLM(cfg).eval().save_pretrained(paths["qwen25_7b"], safe_serialization=True)

    if not (paths["protgpt2"] / "config.json").is_file():
        torch.manual_seed(1102)
        cfg = GPT2Config(
            vocab_size=64,
            n_embd=32,
            n_layer=4,
            n_head=4,
            n_inner=64,
            n_positions=256,
        )
        GPT2LMHeadModel(cfg).eval().save_pretrained(paths["protgpt2"], safe_serialization=True)

    if not (paths["olmoe"] / "config.json").is_file():
        torch.manual_seed(1103)
        cfg = OlmoeConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=16,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_experts=4,
            num_experts_per_tok=2,
            max_position_embeddings=256,
        )
        OlmoeForCausalLM(cfg).eval().save_pretrained(paths["olmoe"], safe_serialization=True)

    if not (paths["qwen3_30b"] / "config.json").is_file():
        torch.manual_seed(1104)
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
        Qwen3MoeForCausalLM(cfg).eval().save_pretrained(paths["qwen3_30b"], safe_serialization=True)

    return paths


def _resolve_model_source(
    model_key: str,
    dry: bool,
    dry_models: dict[str, Path] | None,
) -> tuple[str | Path, str, tuple[int, int]]:
    """Return ``(source_id_or_dir, repo_id, (start_inclusive, end_inclusive))``."""
    if model_key == "qwen25_7b":
        if dry:
            assert dry_models is not None
            return dry_models["qwen25_7b"], QWEN7B_REPO, (1, 2)
        return QWEN7B_REPO, QWEN7B_REPO, (10, 17)
    if model_key == "protgpt2":
        if dry:
            assert dry_models is not None
            return dry_models["protgpt2"], PROTGPT2_REPO, (1, 2)
        return PROTGPT2_REPO, PROTGPT2_REPO, (12, 19)
    if model_key == "olmoe_8l":
        if dry:
            assert dry_models is not None
            return dry_models["olmoe"], OLMOE_REPO, (1, 2)
        return OLMOE_REPO, OLMOE_REPO, (4, 11)
    if model_key == "olmoe_16l":
        if dry:
            assert dry_models is not None
            return dry_models["olmoe"], OLMOE_REPO, (0, 3)
        return OLMOE_REPO, OLMOE_REPO, (0, 15)
    if model_key == "qwen3_30b":
        if dry:
            assert dry_models is not None
            return dry_models["qwen3_30b"], QWEN3_30B_REPO, (1, 2)
        return QWEN3_30B_REPO, QWEN3_30B_REPO, (16, 23)
    raise ValueError(f"Unknown model_key: {model_key!r}")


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
    """Load a ``FrozenHFSlice`` via selective safetensors, falling back to ``from_hf_model``
    only when a small legacy HF repo (e.g. ProtGPT2) ships ``pytorch_model.bin`` without safetensors.
    """
    try:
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
    except FileNotFoundError as exc:
        if "safetensors" not in str(exc).lower():
            raise
        print(
            f"[Exp11A Load] No safetensors in {source}; falling back to FrozenHFSlice.from_hf_model",
            flush=True,
        )
        sl = FrozenHFSlice.from_hf_model(
            source,
            start=start,
            end=end,
            compute_dtype=compute_dtype,
            mode=mode,
            shuffle_seed=shuffle_seed,
            grad_checkpointing=grad_checkpointing,
            zero_mlp=zero_mlp,
        )
        return sl.to(device=device)


# ---------------------------------------------------------------------------
# Task & Adapter Helpers
# ---------------------------------------------------------------------------

def _make_task(task_key: str, dry: bool, for_train: bool = False) -> Any:
    if task_key == "c1a":
        return InContextLinearRegressionTask(d=8, noise_std=0.1)
    if task_key == "c2":
        return InContextLDSTask(d=6, rho=0.98)
    if task_key == "l4b":
        return InContextBilinearRegressionTask(d=4, noise_std=0.1)
    if task_key == "p2":
        if dry:
            return HaarLorenz63Task(aux_points=32, pool_size=0)
        if for_train:
            if "p2" not in _PHYSICS_POOL_CACHE:
                _PHYSICS_POOL_CACHE["p2"] = HaarLorenz63Task(pool_size=4096, pool_length=64)
            return _PHYSICS_POOL_CACHE["p2"]
        return HaarLorenz63Task(pool_size=0)
    if task_key == "p3":
        if dry:
            return DoublePendulumTask(aux_points=32, pool_size=0)
        if for_train:
            if "p3" not in _PHYSICS_POOL_CACHE:
                _PHYSICS_POOL_CACHE["p3"] = DoublePendulumTask(pool_size=4096, pool_length=64)
            return _PHYSICS_POOL_CACHE["p3"]
        return DoublePendulumTask(pool_size=0)
    raise ValueError(f"Unknown task_key: {task_key!r}")


def _task_train_lengths(task_key: str) -> tuple[int, int]:
    if task_key == "l4b":
        return (8, 24)
    return (4, 16)


def _transfer_json_path(out_dir: Path, mtag: str, cond: str, task_key: str) -> Path:
    return out_dir / "transfer" / f"transfer_{mtag}_{cond}_{task_key}.json"


def _adapter_ckpt_path(out_dir: Path, mtag: str, cond: str, task_key: str) -> Path:
    return out_dir / "ckpts" / f"adapter_{mtag}_{cond}_{task_key}.pt"


def _build_transfer_model(
    backbone: FrozenHFSlice,
    input_dim: int,
    output_dim: int,
    seed: int,
    *,
    use_rms_matcher: bool = True,
    pre_readout_rmsnorm: bool = True,
) -> LinearTransferModel:
    matcher = ScalarRMSMatcher(init_rms=1.0) if use_rms_matcher else None
    return LinearTransferModel(
        backbone=backbone,
        input_dim=int(input_dim),
        output_dim=int(output_dim),
        stats_matcher=matcher,
        init_seed=int(seed),
        loss_kind="mse",
        pre_readout_rmsnorm=bool(pre_readout_rmsnorm),
    )


def _make_train_cfg(
    *,
    task_key: str,
    steps: int,
    batch_size: int,
    lr: float,
    seed: int,
    dry: bool,
    save_ckpt_path: Path | None,
) -> TrainConfig:
    tmin, tmax = _task_train_lengths(task_key)
    total_steps = 3 if dry else int(steps)
    bs = min(int(batch_size), 4) if dry else int(batch_size)
    eval_lengths = (8, 16) if dry else (16, 32, 64)
    eval_n = 4 if dry else 256
    eval_bs = 4 if dry else min(int(batch_size), 32)
    wu = 1 if dry else min(300, max(1, total_steps // 10))
    return TrainConfig(
        seed=int(seed),
        total_steps=total_steps,
        batch_size=bs,
        lr=float(lr),
        warmup_steps=wu,
        train_min_len=min(tmin, 4) if dry else int(tmin),
        train_max_len=min(tmax, 8) if dry else int(tmax),
        eval_lengths=eval_lengths,
        eval_every=3 if dry else min(1000, total_steps),
        eval_samples_per_length=eval_n,
        eval_batch_size=eval_bs,
        log_every=3 if dry else min(500, total_steps),
        rand_pos_max=0,
        loss_kind="mse",
        save_checkpoint_path=str(save_ckpt_path) if save_ckpt_path is not None else None,
        grad_accum_steps=1,
    )


def _load_saved_adapter(
    backbone: FrozenHFSlice,
    ckpt_path: Path,
    input_dim: int,
    output_dim: int,
    device: torch.device,
    seed: int = 42,
) -> LinearTransferModel:
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Required adapter checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt["trainable_state_dict"]
    use_rms = any(k.startswith("stats_matcher.") for k in state.keys())
    model = _build_transfer_model(
        backbone=backbone,
        input_dim=input_dim,
        output_dim=output_dim,
        seed=seed,
        use_rms_matcher=use_rms,
        pre_readout_rmsnorm=True,
    )
    model.load_trainable_state_dict(state)
    return model.to(device).eval()


def _max_len_mse(final_eval: dict[str, float]) -> float:
    if not final_eval:
        raise ValueError("Empty final_eval dictionary")
    best_key = max(final_eval.keys(), key=lambda k: int(k) if k.isdigit() else 0)
    return float(final_eval[best_key])


def _train_condition_tasks(
    *,
    mtag: str,
    repo_id: str,
    source: str | Path,
    slice_bounds: tuple[int, int],
    cond: str,
    tasks: Sequence[str],
    out_dir: Path,
    device: torch.device,
    compute_dtype: torch.dtype,
    steps: int,
    batch_size: int,
    lr: float,
    seed: int,
    dry: bool,
    resume: bool,
    run_start_ts: float,
    max_minutes: float,
    frozen_total_params: int | None,
    frozen_attn_params: int | None,
    grad_checkpointing: bool = False,
) -> tuple[dict[str, dict[str, Any]], int | None, int | None, bool]:
    """Train/resume one ``(mtag, cond)`` across ``tasks``.

    Returns ``(records_by_task, updated_frozen_total_params, updated_frozen_attn_params, stopped_by_watchdog)``.
    """
    records: dict[str, dict[str, Any]] = {}
    pending_tasks: list[str] = []
    for tk in tasks:
        jpath = _transfer_json_path(out_dir, mtag, cond, tk)
        cpath = _adapter_ckpt_path(out_dir, mtag, cond, tk)
        if resume and _is_valid_json(jpath) and cpath.is_file():
            rec = _read_json(jpath)
            records[tk] = rec
            if frozen_total_params is None and rec.get("frozen_total_params") is not None:
                frozen_total_params = int(rec["frozen_total_params"])
            if frozen_attn_params is None and rec.get("frozen_attn_params") is not None:
                frozen_attn_params = int(rec["frozen_attn_params"])
            print(f"[Exp11A Resume] Reusing transfer_{mtag}_{cond}_{tk}.json", flush=True)
        else:
            pending_tasks.append(tk)

    if not pending_tasks:
        return records, frozen_total_params, frozen_attn_params, False

    if _watchdog_expired(run_start_ts, max_minutes, f"{mtag}:{cond}"):
        return records, frozen_total_params, frozen_attn_params, True

    zero_mlp = cond in ("attn_only", "row_shuffle_attn_only")
    mode = "row_shuffle" if cond == "row_shuffle_attn_only" else "pretrained"
    sl = _load_slice(
        source,
        start=slice_bounds[0],
        end=slice_bounds[1],
        device=device,
        compute_dtype=compute_dtype,
        mode=mode,
        zero_mlp=zero_mlp,
        shuffle_seed=int(seed) + 77,
        grad_checkpointing=grad_checkpointing,
    )
    active_frozen_params = sum(p.numel() for p in sl.parameters())
    if cond == "intact":
        frozen_total_params = int(active_frozen_params)
    elif zero_mlp and frozen_attn_params is None:
        frozen_attn_params = int(active_frozen_params)

    stopped = False
    try:
        for tk in pending_tasks:
            if _watchdog_expired(run_start_ts, max_minutes, f"{mtag}:{cond}:{tk}"):
                stopped = True
                break
            jpath = _transfer_json_path(out_dir, mtag, cond, tk)
            cpath = _adapter_ckpt_path(out_dir, mtag, cond, tk)
            task_train = _make_task(tk, dry=dry, for_train=True)
            task_eval = _make_task(tk, dry=dry, for_train=False)
            model = _build_transfer_model(
                backbone=sl,
                input_dim=int(task_train.input_dim),
                output_dim=int(task_train.output_dim),
                seed=int(seed),
                use_rms_matcher=True,
                pre_readout_rmsnorm=True,
            ).to(device)
            cfg = _make_train_cfg(
                task_key=tk,
                steps=steps,
                batch_size=batch_size,
                lr=lr,
                seed=seed,
                dry=dry,
                save_ckpt_path=cpath,
            )
            print(
                f"[Exp11A Train] model={mtag} cond={cond} task={tk} "
                f"layers={slice_bounds[0]}..{slice_bounds[1]} frozen={active_frozen_params:,}",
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
                "mtag": mtag,
                "repo_id": repo_id,
                "slice_bounds": list(slice_bounds),
                "condition": cond,
                "task": tk,
                "zero_mlp": bool(zero_mlp),
                "mode": mode,
                "pre_readout_rmsnorm": True,
                "scalar_rms_matcher": True,
                "frozen_active_params": int(active_frozen_params),
                "frozen_total_params": int(frozen_total_params) if frozen_total_params is not None else None,
                "frozen_attn_params": int(frozen_attn_params) if frozen_attn_params is not None else None,
                "adapter_ckpt": str(cpath),
                **res,
            }
            _write_json_atomic(jpath, payload)
            records[tk] = payload
            del model
            _cleanup_cuda()
    finally:
        del sl
        _cleanup_cuda()

    return records, frozen_total_params, frozen_attn_params, stopped


def _backfill_param_counts(
    out_dir: Path,
    mtag: str,
    conditions: Sequence[str],
    tasks: Sequence[str],
    frozen_total_params: int | None,
    frozen_attn_params: int | None,
) -> None:
    """Backfill exact ``frozen_total_params`` & ``frozen_attn_params`` into any JSON that lacked one."""
    if frozen_total_params is None and frozen_attn_params is None:
        return
    for cond in conditions:
        for tk in tasks:
            jpath = _transfer_json_path(out_dir, mtag, cond, tk)
            if not _is_valid_json(jpath):
                continue
            rec = _read_json(jpath)
            changed = False
            if frozen_total_params is not None and rec.get("frozen_total_params") != int(frozen_total_params):
                rec["frozen_total_params"] = int(frozen_total_params)
                changed = True
            if frozen_attn_params is not None and rec.get("frozen_attn_params") != int(frozen_attn_params):
                rec["frozen_attn_params"] = int(frozen_attn_params)
                changed = True
            if changed:
                _write_json_atomic(jpath, rec)


# ---------------------------------------------------------------------------
# Phase 1: dense_vs_moe (Qwen2.5-7B + ProtGPT2)
# ---------------------------------------------------------------------------

def run_phase_dense_vs_moe(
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
    phases_requested: set[str],
) -> bool:
    """Run Phase 1 (``dense_vs_moe``). Returns True if stopped early by watchdog."""
    print("=== Phase 1: dense_vs_moe (Qwen2.5-7B L10..17 + ProtGPT2 L12..19) ===", flush=True)

    # 1A. Qwen/Qwen2.5-7B (L10..17, 8L)
    q_src, q_repo, q_bounds = _resolve_model_source("qwen25_7b", dry, dry_models)
    q_total_params: int | None = None
    q_attn_params: int | None = None

    for cond in ("intact", "attn_only", "row_shuffle_attn_only"):
        _, q_total_params, q_attn_params, stopped = _train_condition_tasks(
            mtag="qwen25_7b",
            repo_id=q_repo,
            source=q_src,
            slice_bounds=q_bounds,
            cond=cond,
            tasks=QWEN7B_TASKS,
            out_dir=out_dir,
            device=device,
            compute_dtype=compute_dtype,
            steps=steps,
            batch_size=batch_size,
            lr=lr,
            seed=seed,
            dry=dry,
            resume=resume,
            run_start_ts=run_start_ts,
            max_minutes=max_minutes,
            frozen_total_params=q_total_params,
            frozen_attn_params=q_attn_params,
        )
        if stopped:
            return True

    # 1B. Qwen/Qwen2.5-7B eval-only zero_shot_mlp_abl on intact adapters
    pending_zs = [
        tk
        for tk in QWEN7B_TASKS
        if not (resume and _is_valid_json(_transfer_json_path(out_dir, "qwen25_7b", "zero_shot_mlp_abl", tk)))
    ]
    if pending_zs:
        if _watchdog_expired(run_start_ts, max_minutes, "qwen25_7b:zero_shot_mlp_abl"):
            return True
        sl_intact = _load_slice(
            q_src,
            start=q_bounds[0],
            end=q_bounds[1],
            device=device,
            compute_dtype=compute_dtype,
            mode="pretrained",
            zero_mlp=False,
        )
        q_total_params = sum(p.numel() for p in sl_intact.parameters())
        try:
            eval_lengths = (8, 16) if dry else (16, 32, 64)
            eval_n = 4 if dry else 256
            eval_bs = 4 if dry else min(int(batch_size), 32)
            for tk in pending_zs:
                if _watchdog_expired(run_start_ts, max_minutes, f"qwen25_7b:zero_shot_mlp_abl:{tk}"):
                    return True
                task_eval = _make_task(tk, dry=dry, for_train=False)
                intact_ckpt = _adapter_ckpt_path(out_dir, "qwen25_7b", "intact", tk)
                model = _load_saved_adapter(
                    backbone=sl_intact,
                    ckpt_path=intact_ckpt,
                    input_dim=int(task_eval.input_dim),
                    output_dim=int(task_eval.output_dim),
                    device=device,
                    seed=seed,
                )
                print(f"[Exp11A Eval] model=qwen25_7b cond=zero_shot_mlp_abl task={tk}", flush=True)
                zs_res = evaluate_zero_shot_mlp_ablation(
                    intact_linear_transfer_model=model,
                    eval_task=task_eval,
                    lengths=eval_lengths,
                    n_eval_episodes=eval_n,
                    device=device,
                    eval_batch_size=eval_bs,
                )
                payload = {
                    "mtag": "qwen25_7b",
                    "repo_id": q_repo,
                    "slice_bounds": list(q_bounds),
                    "condition": "zero_shot_mlp_abl",
                    "task": tk,
                    "eval_only": True,
                    "source_adapter_ckpt": str(intact_ckpt),
                    "frozen_total_params": int(q_total_params),
                    "frozen_attn_params": int(q_attn_params) if q_attn_params is not None else None,
                    "final_eval": zs_res["zero_shot_mlp_ablated"],
                    "intact_eval_check": zs_res["intact"],
                    "delta_eval": zs_res["delta"],
                    "zero_shot_ablation": zs_res,
                }
                _write_json_atomic(
                    _transfer_json_path(out_dir, "qwen25_7b", "zero_shot_mlp_abl", tk),
                    payload,
                )
                del model
                _cleanup_cuda()
        finally:
            del sl_intact
            _cleanup_cuda()

    _backfill_param_counts(
        out_dir, "qwen25_7b", QWEN7B_CONDITIONS, QWEN7B_TASKS, q_total_params, q_attn_params
    )

    if not (phases_requested & {"stitch", "ppl", "robotics"}):
        _maybe_evict(q_repo, "qwen25_7b", dry=dry, no_evict=no_evict)

    # 1C. nferruz/ProtGPT2 (L12..19, 8L)
    p_src, p_repo, p_bounds = _resolve_model_source("protgpt2", dry, dry_models)
    p_total_params: int | None = None
    p_attn_params: int | None = None

    for cond in PROTGPT2_CONDITIONS:
        _, p_total_params, p_attn_params, stopped = _train_condition_tasks(
            mtag="protgpt2",
            repo_id=p_repo,
            source=p_src,
            slice_bounds=p_bounds,
            cond=cond,
            tasks=PROTGPT2_TASKS,
            out_dir=out_dir,
            device=device,
            compute_dtype=compute_dtype,
            steps=steps,
            batch_size=batch_size,
            lr=lr,
            seed=seed,
            dry=dry,
            resume=resume,
            run_start_ts=run_start_ts,
            max_minutes=max_minutes,
            frozen_total_params=p_total_params,
            frozen_attn_params=p_attn_params,
        )
        if stopped:
            return True

    _backfill_param_counts(
        out_dir, "protgpt2", PROTGPT2_CONDITIONS, PROTGPT2_TASKS, p_total_params, p_attn_params
    )
    _maybe_evict(p_repo, "protgpt2", dry=dry, no_evict=no_evict)
    return False


# ---------------------------------------------------------------------------
# Phase 2: olmoe (OLMoE-1B-7B-0924 8L mid-slice + gated Full-16L)
# ---------------------------------------------------------------------------

def run_phase_olmoe(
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
    phases_requested: set[str],
) -> bool:
    """Run Phase 2 (``olmoe``). Returns True if stopped early by watchdog."""
    print("=== Phase 2: olmoe (OLMoE-1B-7B-0924 L4..11 8L + gated Full-16L L0..15) ===", flush=True)

    summary_path = out_dir / "olmoe" / "olmoe_summary.json"
    all_8l_done = all(
        _is_valid_json(_transfer_json_path(out_dir, "olmoe_8l", c, tk))
        and _adapter_ckpt_path(out_dir, "olmoe_8l", c, tk).is_file()
        for c in OLMOE_CONDITIONS
        for tk in OLMOE_8L_TASKS
    )
    all_16l_done = all(
        _is_valid_json(_transfer_json_path(out_dir, "olmoe_16l", c, tk))
        and _adapter_ckpt_path(out_dir, "olmoe_16l", c, tk).is_file()
        for c in OLMOE_CONDITIONS
        for tk in OLMOE_16L_TASKS
    )
    if resume and _is_valid_json(summary_path) and all_8l_done:
        prev_summary = _read_json(summary_path)
        if (not prev_summary.get("run_full_16l", False)) or all_16l_done:
            print("[Exp11A Resume] Phase 2 (olmoe) already complete; skipping.", flush=True)
            return False

    # 2A. 8L mid-slice (L4..11)
    src8, repo_id, bounds8 = _resolve_model_source("olmoe_8l", dry, dry_models)
    o8_total: int | None = None
    o8_attn: int | None = None
    recs_8l: dict[str, dict[str, dict[str, Any]]] = {}

    for cond in OLMOE_CONDITIONS:
        recs, o8_total, o8_attn, stopped = _train_condition_tasks(
            mtag="olmoe_8l",
            repo_id=repo_id,
            source=src8,
            slice_bounds=bounds8,
            cond=cond,
            tasks=OLMOE_8L_TASKS,
            out_dir=out_dir,
            device=device,
            compute_dtype=compute_dtype,
            steps=steps,
            batch_size=batch_size,
            lr=lr,
            seed=seed,
            dry=dry,
            resume=resume,
            run_start_ts=run_start_ts,
            max_minutes=max_minutes,
            frozen_total_params=o8_total,
            frozen_attn_params=o8_attn,
        )
        recs_8l[cond] = recs
        if stopped:
            return True

    _backfill_param_counts(out_dir, "olmoe_8l", OLMOE_CONDITIONS, OLMOE_8L_TASKS, o8_total, o8_attn)

    # Gate check: does L4..11 attn_only beat row_shuffle_attn_only?
    gate_details: dict[str, dict[str, float | bool]] = {}
    attn_wins = 0
    for tk in OLMOE_8L_TASKS:
        mse_attn = _max_len_mse(recs_8l["attn_only"][tk]["final_eval"])
        mse_rs = _max_len_mse(recs_8l["row_shuffle_attn_only"][tk]["final_eval"])
        beats = mse_attn < mse_rs
        if beats:
            attn_wins += 1
        gate_details[tk] = {
            "attn_only_max_len_mse": mse_attn,
            "row_shuffle_attn_only_max_len_mse": mse_rs,
            "attn_beats_row_shuffle": bool(beats),
        }
    mean_attn = sum(float(v["attn_only_max_len_mse"]) for v in gate_details.values()) / len(gate_details)
    mean_rs = sum(float(v["row_shuffle_attn_only_max_len_mse"]) for v in gate_details.values()) / len(gate_details)
    gate_passed = (mean_attn < mean_rs) or (attn_wins > 0)
    run_full_16l = bool(gate_passed or dry)
    print(
        f"[Exp11A OLMoE Gate] L4..11 attn_only mean_mse={mean_attn:.4f} vs row_shuffle={mean_rs:.4f} "
        f"(wins={attn_wins}/{len(OLMOE_8L_TASKS)}) -> gate_passed={gate_passed} (run_full_16l={run_full_16l})",
        flush=True,
    )

    # 2B. Full 16L (L0..15) if gate passed (or --dry)
    o16_total: int | None = None
    o16_attn: int | None = None
    if run_full_16l:
        src16, _, bounds16 = _resolve_model_source("olmoe_16l", dry, dry_models)
        for cond in OLMOE_CONDITIONS:
            # 16L intact is 13.8 GB bf16 -> enable gradient checkpointing & bs<=32 on L4 (24GB).
            use_gc = (cond == "intact") and (not dry)
            eff_bs = min(int(batch_size), 32) if (cond == "intact" and not dry) else int(batch_size)
            _, o16_total, o16_attn, stopped = _train_condition_tasks(
                mtag="olmoe_16l",
                repo_id=repo_id,
                source=src16,
                slice_bounds=bounds16,
                cond=cond,
                tasks=OLMOE_16L_TASKS,
                out_dir=out_dir,
                device=device,
                compute_dtype=compute_dtype,
                steps=steps,
                batch_size=eff_bs,
                lr=lr,
                seed=seed,
                dry=dry,
                resume=resume,
                run_start_ts=run_start_ts,
                max_minutes=max_minutes,
                frozen_total_params=o16_total,
                frozen_attn_params=o16_attn,
                grad_checkpointing=use_gc,
            )
            if stopped:
                return True
        _backfill_param_counts(out_dir, "olmoe_16l", OLMOE_CONDITIONS, OLMOE_16L_TASKS, o16_total, o16_attn)

    summary = {
        "repo_id": repo_id,
        "slice_8l_bounds": list(bounds8),
        "frozen_total_params_8l": o8_total,
        "frozen_attn_params_8l": o8_attn,
        "frozen_total_params_16l": o16_total,
        "frozen_attn_params_16l": o16_attn,
        "gate_details": gate_details,
        "gate_mean_attn_only_mse": mean_attn,
        "gate_mean_row_shuffle_mse": mean_rs,
        "gate_passed": bool(gate_passed),
        "gate_forced_dry": bool(dry and not gate_passed),
        "run_full_16l": bool(run_full_16l),
    }
    _write_json_atomic(summary_path, summary)

    if not (phases_requested & {"stitch", "ppl"}):
        _maybe_evict(repo_id, "olmoe", dry=dry, no_evict=no_evict)
    return False


# ---------------------------------------------------------------------------
# Phase 3: stitch (Zero-MLP Cross-Family Brain Transplant + SVD erank)
# ---------------------------------------------------------------------------

@torch.no_grad()
def _compute_stitch_svd_eranks(
    model_a: nn.Module,
    model_b: nn.Module,
    split_a: int,
    split_b: int,
    task: Any,
    cal_length: int,
    n_cal: int,
    batch_size: int,
    device: torch.device,
) -> dict[str, dict[str, Any]]:
    """Fit midpoint Ridge stitch maps in both directions and compute exact fp64 SVD erank."""
    task_id = task.name if hasattr(task, "name") else type(task).__name__
    cal_a_mid: list[Tensor] = []
    cal_b_mid: list[Tensor] = []
    n_batches = max(1, math.ceil(n_cal / batch_size))
    for bi in range(n_batches):
        cur_bs = min(batch_size, n_cal - bi * batch_size)
        if cur_bs <= 0:
            break
        seed = derive_seed(f"exp5_stitch::{task_id}::cal::{cal_length}::{bi}")
        batch = task.sample(batch_size=cur_bs, length=cal_length, seed=seed)
        batch_dev = TaskBatch(
            inputs=batch.inputs.to(device),
            targets=batch.targets.to(device),
            mask=batch.mask.to(device),
            length=batch.length,
        )
        cap_a = _run_model_capture_layer_steps(model_a, batch_dev, {split_a})
        cap_b = _run_model_capture_layer_steps(model_b, batch_dev, {split_b})
        cal_a_mid.append(cap_a[split_a].cpu())
        cal_b_mid.append(cap_b[split_b].cpu())

    Za = torch.cat(cal_a_mid, dim=0).to(device)
    Zb = torch.cat(cal_b_mid, dim=0).to(device)

    out: dict[str, dict[str, Any]] = {}
    for dir_key, (src_t, dst_t) in (("a_to_b", (Za, Zb)), ("b_to_a", (Zb, Za))):
        fit = fit_closed_form_ridge_stitch(src_t, dst_t)
        sigma = torch.linalg.svdvals(fit["S"].detach().to(dtype=torch.float64))
        erank = compute_roy_vetterli_erank(sigma)
        out[dir_key] = {
            "erank": float(erank),
            "best_alpha": float(fit["best_alpha"]),
            "val_hidden_r2": float(fit["val_hidden_r2"]),
            "top_16_singular_values": [float(v) for v in sigma[:16].cpu().tolist()],
        }
    return out


def run_phase_stitch(
    *,
    out_dir: Path,
    device: torch.device,
    compute_dtype: torch.dtype,
    seed: int,
    dry: bool,
    resume: bool,
    no_evict: bool,
    dry_models: dict[str, Path] | None,
    run_start_ts: float,
    max_minutes: float,
    phases_requested: set[str],
) -> bool:
    """Run Phase 3 (``stitch``). Returns True if stopped early by watchdog."""
    print("=== Phase 3: stitch (Zero-MLP Cross-Family Brain Transplant) ===", flush=True)
    agg_path = out_dir / "stitch" / "attn_crystal_stitches.json"
    if resume and _is_valid_json(agg_path):
        prev = _read_json(agg_path)
        prev_res = prev.get("results", {})
        if all(
            p["pair_key"] in prev_res and all(tk in prev_res[p["pair_key"]] for tk in STITCH_TASKS)
            for p in STITCH_PAIRS
        ):
            print("[Exp11A Resume] Phase 3 (stitch) already complete; skipping.", flush=True)
            return False

    split_idx = 1 if dry else 4
    cal_length = 8 if dry else 16
    test_length = 16 if dry else 64
    n_cal = 8 if dry else 256
    n_test = 8 if dry else 256
    bs = 4 if dry else 32

    results: dict[str, dict[str, Any]] = {}
    for pair in STITCH_PAIRS:
        pkey = pair["pair_key"]
        results[pkey] = {}
        pair_pending: list[str] = []
        for tk in STITCH_TASKS:
            item_path = out_dir / "stitch" / f"stitch_{pkey}_{tk}.json"
            if resume and _is_valid_json(item_path):
                results[pkey][tk] = _read_json(item_path)
                print(f"[Exp11A Resume] Reusing stitch_{pkey}_{tk}.json", flush=True)
            else:
                pair_pending.append(tk)

        if not pair_pending:
            continue
        if _watchdog_expired(run_start_ts, max_minutes, f"stitch:{pkey}"):
            return True

        a_src, _, a_bounds = _resolve_model_source(pair["a_mtag"], dry, dry_models)
        b_src, _, b_bounds = _resolve_model_source(pair["b_mtag"], dry, dry_models)
        sl_a = _load_slice(
            a_src,
            start=a_bounds[0],
            end=a_bounds[1],
            device=device,
            compute_dtype=compute_dtype,
            mode="pretrained",
            zero_mlp=(pair["a_cond"] == "attn_only"),
        )
        sl_b = _load_slice(
            b_src,
            start=b_bounds[0],
            end=b_bounds[1],
            device=device,
            compute_dtype=compute_dtype,
            mode="pretrained",
            zero_mlp=(pair["b_cond"] == "attn_only"),
        )
        try:
            for tk in pair_pending:
                if _watchdog_expired(run_start_ts, max_minutes, f"stitch:{pkey}:{tk}"):
                    return True
                task_ev = _make_task(tk, dry=dry, for_train=False)
                ckpt_a = _adapter_ckpt_path(out_dir, pair["a_mtag"], pair["a_cond"], tk)
                ckpt_b = _adapter_ckpt_path(out_dir, pair["b_mtag"], pair["b_cond"], tk)
                model_a = _load_saved_adapter(
                    sl_a, ckpt_a, int(task_ev.input_dim), int(task_ev.output_dim), device, seed=seed
                )
                model_b = _load_saved_adapter(
                    sl_b, ckpt_b, int(task_ev.input_dim), int(task_ev.output_dim), device, seed=seed
                )
                try:
                    print(f"[Exp11A Stitch] {pair['label']} [{tk}] (split={split_idx})", flush=True)
                    st_res = evaluate_zero_shot_stitch(
                        model_a=model_a,
                        model_b=model_b,
                        split_a=split_idx,
                        split_b=split_idx,
                        task=task_ev,
                        cal_length=cal_length,
                        test_length=test_length,
                        device=device,
                        n_cal=n_cal,
                        n_test=n_test,
                        batch_size=bs,
                        trivial_metric=1.0,
                    )
                    svd_info = _compute_stitch_svd_eranks(
                        model_a=model_a,
                        model_b=model_b,
                        split_a=split_idx,
                        split_b=split_idx,
                        task=task_ev,
                        cal_length=cal_length,
                        n_cal=n_cal,
                        batch_size=bs,
                        device=device,
                    )
                    st_res["a_to_b"]["svd_erank"] = svd_info["a_to_b"]["erank"]
                    st_res["a_to_b"]["svd_top16"] = svd_info["a_to_b"]["top_16_singular_values"]
                    st_res["b_to_a"]["svd_erank"] = svd_info["b_to_a"]["erank"]
                    st_res["b_to_a"]["svd_top16"] = svd_info["b_to_a"]["top_16_singular_values"]

                    item_payload = {
                        "pair_key": pkey,
                        "label": pair["label"],
                        "task": tk,
                        "split_a": split_idx,
                        "split_b": split_idx,
                        "cal_length": cal_length,
                        "test_length": test_length,
                        "a_zero_mlp": bool(pair["a_cond"] == "attn_only"),
                        "b_zero_mlp": bool(pair["b_cond"] == "attn_only"),
                        **st_res,
                    }
                    _write_json_atomic(out_dir / "stitch" / f"stitch_{pkey}_{tk}.json", item_payload)
                    results[pkey][tk] = item_payload
                finally:
                    del model_a, model_b
                    _cleanup_cuda()
        finally:
            del sl_a, sl_b
            _cleanup_cuda()

    agg_payload = {
        "split": split_idx,
        "cal_length": cal_length,
        "test_length": test_length,
        "n_cal": n_cal,
        "n_test": n_test,
        "pairs": [p["pair_key"] for p in STITCH_PAIRS],
        "tasks": list(STITCH_TASKS),
        "results": results,
    }
    _write_json_atomic(agg_path, agg_payload)

    if "ppl" not in phases_requested:
        _maybe_evict(OLMOE_REPO, "olmoe", dry=dry, no_evict=no_evict)
    if not (phases_requested & {"ppl", "robotics"}):
        _maybe_evict(QWEN7B_REPO, "qwen25_7b", dry=dry, no_evict=no_evict)
    return False


# ---------------------------------------------------------------------------
# Phase 4: ppl (Symmetric 8L-Slice WikiText-2 Memory-vs-Computation Boundary)
# ---------------------------------------------------------------------------

def _load_wikitext_texts(dry: bool) -> list[str | Tensor]:
    if dry:
        gen = torch.Generator(device="cpu").manual_seed(11042)
        return [torch.randint(0, 64, (24,), generator=gen, dtype=torch.long) for _ in range(4)]
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    texts = [str(row["text"]) for row in ds if str(row["text"]).strip()]
    if not texts:
        raise RuntimeError("Loaded 0 non-empty WikiText-2 test lines")
    return texts


def run_phase_ppl(
    *,
    out_dir: Path,
    device: torch.device,
    compute_dtype: torch.dtype,
    max_tokens: int,
    dry: bool,
    resume: bool,
    no_evict: bool,
    dry_models: dict[str, Path] | None,
    run_start_ts: float,
    max_minutes: float,
    phases_requested: set[str],
) -> bool:
    """Run Phase 4 (``ppl``). Returns True if stopped early by watchdog."""
    print("=== Phase 4: ppl (Symmetric Slice WikiText-2 Memory-vs-Computation Boundary) ===", flush=True)
    agg_path = out_dir / "ppl" / "symmetric_wikitext_ppl.json"
    if resume and _is_valid_json(agg_path):
        prev = _read_json(agg_path)
        if all(k in prev.get("results", {}) for k in PPL_ENTRIES):
            print("[Exp11A Resume] Phase 4 (ppl) already complete; skipping.", flush=True)
            return False

    q_src, q_repo, _ = _resolve_model_source("qwen25_7b", dry, dry_models)
    o_src, o_repo, _ = _resolve_model_source("olmoe_8l", dry, dry_models)

    specs: list[dict[str, Any]] = [
        {
            "entry_key": "qwen25_7b_L10_17",
            "repo_id": q_repo,
            "source": q_src,
            "start_layer": 1 if dry else 10,
            "end_layer": 3 if dry else 18,
            "evict_after": "robotics" not in phases_requested,
        },
        {
            "entry_key": "olmoe_L4_11",
            "repo_id": o_repo,
            "source": o_src,
            "start_layer": 1 if dry else 4,
            "end_layer": 3 if dry else 12,
            "evict_after": False,
        },
        {
            "entry_key": "olmoe_L0_15",
            "repo_id": o_repo,
            "source": o_src,
            "start_layer": 0,
            "end_layer": 4 if dry else 16,
            "evict_after": True,
        },
    ]

    texts: list[str | Tensor] | None = None
    eff_max_tokens = 64 if dry else int(max_tokens)
    eff_max_seq_len = 32 if dry else 1024
    results: dict[str, dict[str, Any]] = {}

    for sp in specs:
        ekey = sp["entry_key"]
        item_path = out_dir / "ppl" / f"ppl_{ekey}.json"
        if resume and _is_valid_json(item_path):
            results[ekey] = _read_json(item_path)
            print(f"[Exp11A Resume] Reusing ppl_{ekey}.json", flush=True)
            continue

        if _watchdog_expired(run_start_ts, max_minutes, f"ppl:{ekey}"):
            return True

        if texts is None:
            texts = _load_wikitext_texts(dry=dry)

        print(
            f"[Exp11A PPL] {ekey} ({sp['repo_id']} layers[{sp['start_layer']}:{sp['end_layer']}])",
            flush=True,
        )
        res = evaluate_symmetric_slice_wikitext_ppl(
            model_id_or_dir=sp["source"],
            start_layer=int(sp["start_layer"]),
            end_layer=int(sp["end_layer"]),
            texts=texts,
            device=device,
            dtype=compute_dtype,
            max_tokens=eff_max_tokens,
            max_seq_len=eff_max_seq_len,
        )
        item_payload = {
            "entry_key": ekey,
            "repo_id": sp["repo_id"],
            "dataset": "synthetic_dry" if dry else "Salesforce/wikitext:wikitext-2-raw-v1:test",
            **res,
        }
        _write_json_atomic(item_path, item_payload)
        results[ekey] = item_payload
        _cleanup_cuda()

        if sp["evict_after"]:
            _maybe_evict(sp["repo_id"], ekey, dry=dry, no_evict=no_evict)

    agg_payload = {
        "dataset": "synthetic_dry" if dry else "Salesforce/wikitext:wikitext-2-raw-v1:test",
        "max_tokens": eff_max_tokens,
        "max_seq_len": eff_max_seq_len,
        "entries": list(PPL_ENTRIES),
        "results": results,
    }
    _write_json_atomic(agg_path, agg_payload)
    return False


# ---------------------------------------------------------------------------
# Phase 5: robotics (~300 MB Attn-Only Skeleton on CL-Arm2Link + B=1 Hz)
# ---------------------------------------------------------------------------

def run_phase_robotics(
    *,
    out_dir: Path,
    device: torch.device,
    compute_dtype: torch.dtype,
    seed: int,
    dry: bool,
    resume: bool,
    no_evict: bool,
    dry_models: dict[str, Path] | None,
    run_start_ts: float,
    max_minutes: float,
) -> bool:
    """Run Phase 5 (``robotics``). Returns True if stopped early by watchdog."""
    print("=== Phase 5: robotics (CL-Arm2Link Attn-Only Skeleton + B=1 Latency Hz) ===", flush=True)
    agg_path = out_dir / "robotics" / "arm2link_attn_crystal.json"
    cond_keys = [c["cond_key"] for c in ROBOTICS_CONDITIONS]
    if resume and _is_valid_json(agg_path):
        prev = _read_json(agg_path)
        if all(k in prev.get("conditions", {}) for k in cond_keys):
            print("[Exp11A Resume] Phase 5 (robotics) already complete; skipping.", flush=True)
            return False

    env = CLArm2LinkEnv(T=20, t_shock_min=8, t_shock_max=12) if dry else CLArm2LinkEnv()
    eval_n = 4 if dry else 64
    ctx_len = 8 if dry else 32
    bench_warmup = 1 if dry else 10
    bench_iters = 3 if dry else 50

    baselines_path = out_dir / "robotics" / "arm2link_baselines.json"
    if resume and _is_valid_json(baselines_path):
        baselines = _read_json(baselines_path)
    else:
        baselines = {
            "nominal_pd": evaluate_closed_loop_controller(
                NominalPDController(), env, n_episodes=eval_n, seed=9901
            ),
            "oracle": evaluate_closed_loop_controller(
                OracleController(), env, n_episodes=eval_n, seed=9901
            ),
        }
        _write_json_atomic(baselines_path, baselines)

    cond_results: dict[str, dict[str, Any]] = {}
    for cspec in ROBOTICS_CONDITIONS:
        ckey = str(cspec["cond_key"])
        item_path = out_dir / "robotics" / f"arm2link_{ckey}.json"
        ckpt_path = out_dir / "ckpts" / f"robotics_arm2link_{ckey}.pt"

        if resume and _is_valid_json(item_path) and ckpt_path.is_file():
            cond_results[ckey] = _read_json(item_path)
            print(f"[Exp11A Resume] Reusing arm2link_{ckey}.json", flush=True)
            continue

        if _watchdog_expired(run_start_ts, max_minutes, f"robotics:{ckey}"):
            return True

        src, repo_id, bounds = _resolve_model_source(str(cspec["mtag"]), dry, dry_models)
        sl = _load_slice(
            src,
            start=bounds[0],
            end=bounds[1],
            device=device,
            compute_dtype=compute_dtype,
            mode=str(cspec["mode"]),
            zero_mlp=bool(cspec["zero_mlp"]),
            shuffle_seed=int(seed) + 77,
        )
        frozen_params = sum(p.numel() for p in sl.parameters())
        model = _build_transfer_model(
            backbone=sl,
            input_dim=int(env.input_dim),
            output_dim=int(env.output_dim),
            seed=int(seed),
            use_rms_matcher=True,
            pre_readout_rmsnorm=True,
        ).to(device)
        try:
            print(
                f"[Exp11A Robotics] {ckey} ({repo_id} L{bounds[0]}..{bounds[1]}, "
                f"frozen={frozen_params:,})",
                flush=True,
            )
            dagger_log = train_closed_loop_dagger(
                model,
                env,
                device=device,
                n_rounds=1 if dry else 4,
                init_steps=2 if dry else 1500,
                dagger_steps=2 if dry else 500,
                batch_size=4 if dry else 32,
                n_rollout_eps=4 if dry else 64,
                lr=1e-3,
                seed=int(seed),
                verbose=not dry,
                context_len=ctx_len,
            )
            _save_torch_atomic(
                ckpt_path,
                {
                    "trainable_state_dict": model.trainable_state_dict(),
                    "cond_key": ckey,
                    "repo_id": repo_id,
                    "slice_bounds": list(bounds),
                    "zero_mlp": bool(cspec["zero_mlp"]),
                    "mode": str(cspec["mode"]),
                },
            )
            wrapper = FrozenControllerWrapper(model, env, device=device, context_len=ctx_len)
            cl_metrics = evaluate_closed_loop_controller(
                wrapper, env, n_episodes=eval_n, seed=9901
            )
            bench_full = benchmark_b1_latency(
                model,
                seq_len=ctx_len,
                device=device,
                n_warmup=bench_warmup,
                n_iters=bench_iters,
            )
            bench_backbone = benchmark_b1_latency(
                sl,
                seq_len=ctx_len,
                device=device,
                n_warmup=bench_warmup,
                n_iters=bench_iters,
            )
            item_payload = {
                "cond_key": ckey,
                "mtag": str(cspec["mtag"]),
                "repo_id": repo_id,
                "slice_bounds": list(bounds),
                "mode": str(cspec["mode"]),
                "zero_mlp": bool(cspec["zero_mlp"]),
                "frozen_attn_params": int(frozen_params),
                "trainable_params": int(model.trainable_param_count()),
                "adapter_ckpt": str(ckpt_path),
                "dagger_summary": {
                    "initial_loss": float(dagger_log["initial_loss"]),
                    "final_loss": float(dagger_log["final_loss"]),
                    "total_steps": int(dagger_log["total_steps"]),
                    "n_buffer_episodes": int(dagger_log["n_buffer_episodes"]),
                    "round_losses": dagger_log["round_losses"],
                },
                "closed_loop_metrics": cl_metrics,
                "benchmark_b1_model": bench_full,
                "benchmark_b1_backbone": bench_backbone,
                "state_dict_mb": float(bench_full["state_dict_mb"]),
                "throughput_hz": float(bench_full["throughput_hz"]),
            }
            _write_json_atomic(item_path, item_payload)
            cond_results[ckey] = item_payload
        finally:
            del model, sl
            _cleanup_cuda()

    _maybe_evict(QWEN3_30B_REPO, "qwen3_30b", dry=dry, no_evict=no_evict)
    _maybe_evict(QWEN7B_REPO, "qwen25_7b", dry=dry, no_evict=no_evict)

    agg_payload = {
        "env": env.name,
        "T": int(env.T),
        "context_len": int(ctx_len),
        "n_eval_episodes": int(eval_n),
        "baselines": baselines,
        "conditions": cond_results,
    }
    _write_json_atomic(agg_path, agg_payload)
    return False


# ---------------------------------------------------------------------------
# CLI & Main Entrypoint
# ---------------------------------------------------------------------------

def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Exp 11A: The Pure-Attention Crystal (Dense vs. MoE Factorization, Zero-MLP Stitching & Memory Boundary)"
    )
    p.add_argument("--out-dir", type=str, default="studies/borrowed_geometry/results/exp11a")
    p.add_argument("--device", type=str, default="cuda", choices=("cuda", "cpu"))
    p.add_argument("--dtype", type=str, default="bfloat16", choices=("bfloat16", "float32"))
    p.add_argument(
        "--phases",
        type=str,
        default=",".join(VALID_PHASES),
        help=f"Comma-separated subset of {','.join(VALID_PHASES)}",
    )
    p.add_argument("--resume", action="store_true", help="Skip already-completed atomic JSONs/ckpts")
    p.add_argument(
        "--dry",
        action="store_true",
        help="Tiny 2-layer synthetic CPU smoke mode (runs all 5 phases in <20s without HF downloads)",
    )
    p.add_argument(
        "--max-minutes",
        type=float,
        default=175.0,
        help="Graceful wall-clock watchdog in minutes before Colab reclaim (<=0 disables)",
    )
    p.add_argument(
        "--no-evict",
        action="store_true",
        default=False,
        help="Disable HF model cache eviction after each model",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--ppl-max-tokens", type=int, default=8192)
    return p.parse_args(argv)


def _parse_phases(phases_str: str) -> list[str]:
    items = [s.strip() for s in phases_str.split(",") if s.strip()]
    if not items:
        raise ValueError("--phases must specify at least one phase")
    unknown = [s for s in items if s not in VALID_PHASES]
    if unknown:
        raise ValueError(f"Unknown --phases entries: {unknown}; valid={VALID_PHASES}")
    # Preserve canonical execution order without duplicates
    return [p for p in VALID_PHASES if p in set(items)]


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    phases = _parse_phases(args.phases)
    phases_set = set(phases)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cpu" if args.dry and args.device == "cpu" else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but torch.cuda.is_available() is False")
    compute_dtype = _resolve_dtype(args.dtype, device)
    run_start_ts = time.time()

    dry_models = _ensure_dry_models(out_dir) if args.dry else None

    print(
        f"[Exp11A Start] out_dir={out_dir} device={device} dtype={compute_dtype} "
        f"phases={phases} resume={args.resume} dry={args.dry} max_minutes={args.max_minutes}",
        flush=True,
    )

    stopped = False
    if "dense_vs_moe" in phases_set and not stopped:
        stopped = run_phase_dense_vs_moe(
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
            phases_requested=phases_set,
        )

    if "olmoe" in phases_set and not stopped:
        stopped = run_phase_olmoe(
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
            phases_requested=phases_set,
        )

    if "stitch" in phases_set and not stopped:
        stopped = run_phase_stitch(
            out_dir=out_dir,
            device=device,
            compute_dtype=compute_dtype,
            seed=args.seed,
            dry=args.dry,
            resume=args.resume,
            no_evict=args.no_evict,
            dry_models=dry_models,
            run_start_ts=run_start_ts,
            max_minutes=args.max_minutes,
            phases_requested=phases_set,
        )

    if "ppl" in phases_set and not stopped:
        stopped = run_phase_ppl(
            out_dir=out_dir,
            device=device,
            compute_dtype=compute_dtype,
            max_tokens=args.ppl_max_tokens,
            dry=args.dry,
            resume=args.resume,
            no_evict=args.no_evict,
            dry_models=dry_models,
            run_start_ts=run_start_ts,
            max_minutes=args.max_minutes,
            phases_requested=phases_set,
        )

    if "robotics" in phases_set and not stopped:
        stopped = run_phase_robotics(
            out_dir=out_dir,
            device=device,
            compute_dtype=compute_dtype,
            seed=args.seed,
            dry=args.dry,
            resume=args.resume,
            no_evict=args.no_evict,
            dry_models=dry_models,
            run_start_ts=run_start_ts,
            max_minutes=args.max_minutes,
        )

    elapsed = time.time() - run_start_ts
    print(
        f"[Exp11A Done] elapsed={elapsed:.2f}s stopped_by_watchdog={stopped}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
