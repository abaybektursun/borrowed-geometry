"""Experiment 9 Master Runner: Synthetic Compiler Grid (9A) & Closed-Loop Adaptive Robotics (9B).

Modular, interrupt-safe, phase-resumable runner covering:
  - ``9a_pretrain`` : Pretrain 8 controlled 22M-param ``TinyCompilerLM`` models across
                      5 discrete symbolic streams (``iid_zipf``, ``markov1``, ``bursty_copy``,
                      ``latent_hmm``, ``dyck``) and 3 objectives (``causal``, ``mlm``,
                      ``prefix_lm``), plus exact previous-token & induction head probing.
  - ``9a_transfer`` : Frozen ``L1..7`` transfer evaluation across all 8 compiler models +
                      ``rand_init`` + ``row_shuffle`` (``ar_bursty``, ``ar_hmm``) on
                      ``1A`` (L60), ``C1a`` (L64), ``C2`` (L64), ``L4-B`` (L64), and ``P2`` (L64),
                      plus fair bidirectional masked evaluation on ``C1a`` & ``L4-B`` for MLM.
  - ``9a_stitch``   : Cross-world zero-shot closed-form Ridge stitching between 22M synthetic
                      compilers (winners + negative & RowShuffle controls) and frozen
                      ``Qwen2.5-7B`` (``L10-15``) / ``ProtGPT2`` (``L14-19``) on ``C1a`` & ``C2``,
                      plus truncated-SVD & sufficient-statistics tomography.
  - ``9b_robotics`` : Closed-loop adaptive robotics (``CLArm2LinkEnv``, ``CLQuad2DEnv``) with
                      classical baselines (``NominalPD``, ``OnlineRLS``, ``FF-RLS``, ``Oracle``),
                      on-policy Computed-Torque DAgger on frozen ``Qwen2.5-7B``, ``ProtGPT2``,
                      and ``Falcon-Mamba-7B`` (strictly 1 Mamba copy in VRAM), evaluation on
                      64 unseen shock episodes, and compact demo JSON export (<50 KB).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor
from transformers import AutoModel, AutoTokenizer

from studies.borrowed_geometry.experiments.exp7_borrowed_physics import (
    PROTEIN_CALIBRATION_SEQS,
    _tokenize_calibration_texts,
)
from studies.borrowed_geometry.experiments.exp8_rosetta_triangle import (
    _WatchdogExceeded,
    _check_watchdog,
    _cleanup_cuda,
    _fit_task_stitch_map_with_means,
    _is_valid_json,
    _load_bin_only_slice,
    _load_linear_ckpt,
    _maybe_evict,
    _run_svd_and_stats_tomography,
    _strip_tensors_for_json,
)
from studies.borrowed_geometry.lib.backbones import (
    FrozenHFSlice,
    InputStatsMatcher,
    ScalarRMSMatcher,
    calibrate_layer_stats,
)
from studies.borrowed_geometry.lib.exp9_compiler import (
    CompilerConfig,
    FrozenCompilerSlice,
    TinyCompilerLM,
    probe_compiler_heads,
    train_compiler_model,
)
from studies.borrowed_geometry.lib.exp9_robotics import (
    CLArm2LinkEnv,
    CLQuad2DEnv,
    ForgettingFactorRLSController,
    FrozenControllerWrapper,
    NominalPDController,
    OnlineRLSController,
    OracleController,
    _run_closed_loop_batch,
    evaluate_closed_loop_controller,
    export_demo_trajectories,
    train_closed_loop_dagger,
)
from studies.borrowed_geometry.lib.geometry import evaluate_zero_shot_stitch
from studies.borrowed_geometry.lib.physics_tasks import HaarLorenz63Task
from studies.borrowed_geometry.lib.tasks import (
    AssociativeRecallTask,
    BidirectionalMaskedC1aTask,
    BidirectionalMaskedL4BTask,
    InContextBilinearRegressionTask,
    InContextLDSTask,
    InContextLinearRegressionTask,
)
from studies.borrowed_geometry.lib.transfer import (
    LinearTransferModel,
    TrainConfig,
    train_transfer,
)
from studies.borrowed_geometry.run_exp1 import DTYPE_MAP, _atomic_write_json

ALL_PHASES: tuple[str, ...] = ("9a_pretrain", "9a_transfer", "9a_stitch", "9b_robotics")

# ---------------------------------------------------------------------------
# Experiment Specifications
# ---------------------------------------------------------------------------

COMPILER_GRID: tuple[tuple[str, str, str, int], ...] = (
    ("ar_iid", "iid_zipf", "causal", 9001),
    ("ar_markov1", "markov1", "causal", 9002),
    ("ar_bursty", "bursty_copy", "causal", 9003),
    ("ar_hmm", "latent_hmm", "causal", 9004),
    ("ar_dyck", "dyck", "causal", 9005),
    ("mlm_bursty", "bursty_copy", "mlm", 9006),
    ("mlm_hmm", "latent_hmm", "mlm", 9007),
    ("prefix_bursty", "bursty_copy", "prefix_lm", 9008),
)

COMPILER_GRID_MAP: dict[str, tuple[str, str, int]] = {
    name: (stream, obj, seed) for name, stream, obj, seed in COMPILER_GRID
}

TRANSFER_TASKS: tuple[str, ...] = ("1a", "c1a", "c2", "l4b", "p2")
MLM_BIDIR_MODELS: tuple[str, ...] = ("mlm_bursty", "mlm_hmm")

STITCH_SYNTH_MODELS: tuple[str, ...] = (
    "ar_bursty",
    "ar_hmm",
    "ar_iid",
    "ar_markov1",
    "mlm_bursty",
    "rand_init",
)
STITCH_RS_WINNERS: tuple[str, ...] = ("ar_bursty", "ar_hmm")
STITCH_TASKS: tuple[str, ...] = ("c1a", "c2")

TARGET_BRAIN_SPECS: dict[str, dict[str, Any]] = {
    "qwen_7b": {
        "tag": "qwen_7b",
        "display_name": "Qwen2.5-7B",
        "repo_id": "Qwen/Qwen2.5-7B",
        "slice_bounds": (10, 15),
        "split": 4,
        "calib_rms": 1.212,
        "pre_readout_rmsnorm": False,
        "use_bin_only": False,
        "use_input_stats": False,
        "robotics_modes": ("pretrained", "row_shuffle", "random_init"),
    },
    "protgpt2": {
        "tag": "protgpt2",
        "display_name": "ProtGPT2",
        "repo_id": "nferruz/ProtGPT2",
        "slice_bounds": (14, 19),
        "split": 4,
        "calib_rms": 1.0,
        "pre_readout_rmsnorm": True,
        "use_bin_only": True,
        "use_input_stats": True,
        "robotics_modes": ("pretrained", "row_shuffle"),
    },
    "mamba_7b": {
        "tag": "mamba_7b",
        "display_name": "Falcon-Mamba-7B",
        "repo_id": "tiiuae/falcon-mamba-7b",
        "slice_bounds": (24, 29),
        "split": 3,
        "calib_rms": 1.0,
        "pre_readout_rmsnorm": False,
        "use_bin_only": False,
        "use_input_stats": False,
        "robotics_modes": ("pretrained", "row_shuffle"),
    },
}

ROBOTICS_ENV_NAMES: tuple[str, ...] = ("arm2link", "quad2d")


# ---------------------------------------------------------------------------
# Shared Helpers
# ---------------------------------------------------------------------------

def _atomic_save_pt(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def _compiler_cfg(dry: bool) -> CompilerConfig:
    if dry:
        return CompilerConfig(
            n_layers=4,
            hidden_size=32,
            n_heads=4,
            head_dim=8,
            ffn_size=64,
            vocab_size=64,
            max_seq_len=32,
        )
    return CompilerConfig()


def _compiler_slice_bounds(dry: bool) -> tuple[int, int]:
    """Half-open ``[start, end)`` slice bounds for ``FrozenCompilerSlice``."""
    return (1, 3) if dry else (1, 7)


def _load_compiler_lm(ckpt_path: Path, device: torch.device) -> TinyCompilerLM:
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = CompilerConfig(**payload["cfg"])
    model = TinyCompilerLM(cfg, init_seed=int(payload.get("seed", 42)))
    model.load_state_dict(payload["state_dict"])
    return model.to(device).eval()


def _make_compiler_slice(
    model_name: str,
    ckpt_dir: Path,
    device: torch.device,
    compute_dtype: torch.dtype,
    dry: bool,
    *,
    bidirectional: bool = False,
) -> FrozenCompilerSlice:
    lo, hi = _compiler_slice_bounds(dry)
    if model_name == "rand_init":
        lm = TinyCompilerLM(_compiler_cfg(dry), init_seed=9999)
        return FrozenCompilerSlice(
            lm,
            start=lo,
            end=hi,
            mode="pretrained",
            compute_dtype=compute_dtype,
            bidirectional=bidirectional,
        ).to(device).eval()

    if model_name.endswith("_rs"):
        base_name = model_name[:-3]
        lm = _load_compiler_lm(ckpt_dir / f"compiler_{base_name}.pt", device=torch.device("cpu"))
        return FrozenCompilerSlice(
            lm,
            start=lo,
            end=hi,
            mode="row_shuffle",
            shuffle_seed=42,
            compute_dtype=compute_dtype,
            bidirectional=bidirectional,
        ).to(device).eval()

    lm = _load_compiler_lm(ckpt_dir / f"compiler_{model_name}.pt", device=torch.device("cpu"))
    return FrozenCompilerSlice(
        lm,
        start=lo,
        end=hi,
        mode="pretrained",
        compute_dtype=compute_dtype,
        bidirectional=bidirectional,
    ).to(device).eval()


_P2_TRAIN_POOL_CACHE: HaarLorenz63Task | None = None


def _make_task(task_key: str, dry: bool, for_train: bool = False) -> Any:
    global _P2_TRAIN_POOL_CACHE
    if task_key == "1a":
        return AssociativeRecallTask(num_bits=8, unique_keys=True, direct_readout=False)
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
            if _P2_TRAIN_POOL_CACHE is None:
                _P2_TRAIN_POOL_CACHE = HaarLorenz63Task(pool_size=4096, pool_length=64)
            return _P2_TRAIN_POOL_CACHE
        return HaarLorenz63Task(pool_size=0)
    if task_key == "bidir_c1a":
        return BidirectionalMaskedC1aTask(d=8, noise_std=0.1)
    if task_key == "bidir_l4b":
        return BidirectionalMaskedL4BTask(d=4, noise_std=0.1)
    raise ValueError(f"Unknown task_key: {task_key!r}")


def _task_loss_kind(task_key: str) -> str:
    return "bce" if task_key == "1a" else "mse"


def _task_lengths(task_key: str, dry: bool) -> tuple[int, int, tuple[int, ...]]:
    if dry:
        if task_key == "1a":
            return 2, 4, (4, 8)
        return 4, 8, (4, 8)
    if task_key == "1a":
        return 2, 8, (8, 32, 60)
    if task_key in ("c2", "l4b", "bidir_l4b"):
        return 8, 24, (16, 32, 64)
    return 4, 16, (16, 32, 64)


def _make_transfer_train_cfg(
    task_key: str,
    *,
    steps: int,
    dry: bool,
    save_ckpt_path: Path,
    batch_size: int = 64,
    lr: float = 1e-3,
    seed: int = 42,
) -> TrainConfig:
    min_l, max_l, eval_ls = _task_lengths(task_key, dry=dry)
    total_steps = int(steps)
    bs = 4 if dry else int(batch_size)
    ev_n = 8 if dry else 256
    ev_bs = 4 if dry else min(int(batch_size), 32)
    wu = max(1, total_steps // 10) if not dry else 2
    return TrainConfig(
        seed=int(seed),
        total_steps=total_steps,
        batch_size=bs,
        lr=float(lr),
        warmup_steps=wu,
        train_min_len=min_l,
        train_max_len=max_l,
        eval_lengths=eval_ls,
        eval_every=total_steps,
        eval_samples_per_length=ev_n,
        eval_batch_size=ev_bs,
        log_every=max(1, total_steps // 3),
        rand_pos_max=0,
        loss_kind=_task_loss_kind(task_key),
        save_checkpoint_path=str(save_ckpt_path),
        grad_accum_steps=1,
    )


def _load_or_calibrate_protgpt2_stats(
    cache_dir: Path,
    device: torch.device,
    compute_dtype: torch.dtype,
    dry: bool,
) -> tuple[Tensor, Tensor]:
    calib_path = cache_dir / "protgpt2_calib.pt"
    if calib_path.is_file():
        d = torch.load(calib_path, map_location="cpu", weights_only=False)
        return d["mean_ref"], d["std_ref"]

    if dry:
        h = _compiler_cfg(dry=True).hidden_size
        mean_ref = torch.zeros(h, dtype=torch.float32)
        std_ref = torch.ones(h, dtype=torch.float32)
        _atomic_save_pt(calib_path, {"mean_ref": mean_ref, "std_ref": std_ref})
        return mean_ref, std_ref

    spec = TARGET_BRAIN_SPECS["protgpt2"]
    lo = int(spec["slice_bounds"][0])
    tok = AutoTokenizer.from_pretrained(spec["repo_id"])
    hf_model = AutoModel.from_pretrained(spec["repo_id"], dtype=compute_dtype).to(device).eval()
    try:
        calib_ids = _tokenize_calibration_texts(tok, PROTEIN_CALIBRATION_SEQS, max_len=128)
        mean_ref, std_ref = calibrate_layer_stats(
            hf_model=hf_model,
            input_ids_list=calib_ids,
            layer_idx=lo,
            device=device,
            skip_bos=True,
        )
    finally:
        del hf_model
        _cleanup_cuda()

    _atomic_save_pt(calib_path, {"mean_ref": mean_ref.cpu(), "std_ref": std_ref.cpu()})
    return mean_ref.cpu(), std_ref.cpu()


def _load_target_backbone(
    brain_tag: str,
    mode: str,
    *,
    device: torch.device,
    compute_dtype: torch.dtype,
    dry: bool,
) -> nn.Module:
    """Load a single frozen target backbone slice (strictly 1 copy in VRAM).

    In ``--dry`` mode, constructs a tiny offline ``FrozenCompilerSlice`` stand-in
    so dry runs execute 100% offline on CPU in <20s.
    """
    if dry:
        seed_map = {"qwen_7b": 7001, "protgpt2": 7002, "mamba_7b": 7003}
        cfg = _compiler_cfg(dry=True)
        lm = TinyCompilerLM(cfg, init_seed=seed_map.get(brain_tag, 7099))
        lo, hi = _compiler_slice_bounds(dry=True)
        return FrozenCompilerSlice(
            lm,
            start=lo,
            end=hi,
            mode=mode,
            shuffle_seed=42,
            compute_dtype=compute_dtype,
        ).to(device).eval()

    spec = TARGET_BRAIN_SPECS[brain_tag]
    lo, hi = tuple(spec["slice_bounds"])
    if spec["use_bin_only"]:
        return _load_bin_only_slice(
            spec["repo_id"],
            start=lo,
            end=hi,
            compute_dtype=compute_dtype,
            mode=mode,
            device=device,
            shuffle_seed=42,
        )

    return FrozenHFSlice.from_pretrained_selective(
        spec["repo_id"],
        start=lo,
        end=hi,
        compute_dtype=compute_dtype,
        mode=mode,
        shuffle_seed=42,
        grad_checkpointing=False,
        device=device,
    )


def _build_target_transfer_model(
    brain_tag: str,
    backbone: nn.Module,
    input_dim: int,
    output_dim: int,
    *,
    loss_kind: str = "mse",
    stats_calib: tuple[Tensor, Tensor] | None = None,
    init_seed: int = 42,
) -> LinearTransferModel:
    spec = TARGET_BRAIN_SPECS[brain_tag]
    if spec["use_input_stats"]:
        if stats_calib is None:
            raise ValueError(f"{brain_tag} requires stats_calib for InputStatsMatcher")
        matcher: nn.Module = InputStatsMatcher(stats_calib[0], stats_calib[1], learnable_affine=True)
    else:
        matcher = ScalarRMSMatcher(init_rms=float(spec["calib_rms"]))
    return LinearTransferModel(
        backbone=backbone,
        input_dim=input_dim,
        output_dim=output_dim,
        stats_matcher=matcher,
        init_seed=init_seed,
        loss_kind=loss_kind,
        pre_readout_rmsnorm=bool(spec["pre_readout_rmsnorm"]),
    )


def _load_saved_transfer_model(
    backbone: nn.Module,
    input_dim: int,
    output_dim: int,
    ckpt_path: Path,
    *,
    calib_rms: float = 1.0,
    pre_readout_rmsnorm: bool = False,
    stats_calib: tuple[Tensor, Tensor] | None = None,
    loss_kind: str = "mse",
) -> LinearTransferModel | None:
    if not ckpt_path.is_file():
        return None
    if loss_kind == "mse":
        return _load_linear_ckpt(
            backbone=backbone,  # type: ignore[arg-type]
            input_dim=input_dim,
            output_dim=output_dim,
            ckpt_path=ckpt_path,
            calib_rms=calib_rms,
            pre_readout_rmsnorm=pre_readout_rmsnorm,
            stats_calib=stats_calib,
        )
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt.get("trainable_state_dict", {})
    matcher: nn.Module | None = None
    if "stats_matcher.log_gamma" in sd:
        matcher = ScalarRMSMatcher(init_rms=calib_rms)
    elif "stats_matcher.gamma" in sd and stats_calib is not None:
        matcher = InputStatsMatcher(stats_calib[0], stats_calib[1], learnable_affine=True)
    model = LinearTransferModel(
        backbone=backbone,
        input_dim=input_dim,
        output_dim=output_dim,
        stats_matcher=matcher,
        init_seed=42,
        loss_kind=loss_kind,
        pre_readout_rmsnorm=pre_readout_rmsnorm,
    )
    model.load_trainable_state_dict(sd)
    return model


# ---------------------------------------------------------------------------
# Phase 9a_pretrain: 8 x 22M Controlled Synthetic Compiler Grid
# ---------------------------------------------------------------------------

def run_phase_9a_pretrain(
    *,
    out_dir: Path,
    ckpt_dir: Path,
    device: torch.device,
    compute_dtype: torch.dtype,
    dry: bool,
    resume: bool,
    t_start: float,
    max_minutes: float,
) -> dict[str, Any]:
    cfg = _compiler_cfg(dry)
    total_tokens = 2048 if dry else 60_000_000
    batch_size = 8 if dry else 128
    lr = 1e-3
    results: dict[str, Any] = {}

    for name, stream_name, objective, seed in COMPILER_GRID:
        ckpt_path = ckpt_dir / f"compiler_{name}.pt"
        json_path = out_dir / "compiler" / f"pretrain_{name}.json"

        if resume and ckpt_path.is_file() and _is_valid_json(json_path):
            print(f"[Exp9 9a_pretrain:{name}] skipping (resume)", flush=True)
            results[name] = json.loads(json_path.read_text(encoding="utf-8"))
            continue

        _check_watchdog(t_start, max_minutes, f"9a_pretrain:{name}")
        print(
            f"[Exp9 9a_pretrain:{name}] stream={stream_name} obj={objective} "
            f"tokens={total_tokens} bs={batch_size} dtype={compute_dtype}",
            flush=True,
        )
        model, metrics = train_compiler_model(
            cfg,
            stream_name,
            objective,
            total_tokens=total_tokens,
            batch_size=batch_size,
            lr=lr,
            device=device,
            dtype=compute_dtype,
            seed=seed,
            compile_model=False,
            verbose=not dry,
            eval_batches=2 if dry else 4,
        )
        probe_mode = "mlm" if objective == "mlm" else "causal"
        head_probe = probe_compiler_heads(
            model,
            device=device,
            seed=seed + 100,
            batch_size=4 if dry else 16,
            repeat_len=8 if dry else 32,
            mode=probe_mode,
        )

        _atomic_save_pt(
            ckpt_path,
            {
                "name": name,
                "stream_name": stream_name,
                "objective": objective,
                "seed": seed,
                "cfg": asdict(cfg),
                "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            },
        )
        payload = {
            "name": name,
            "stream_name": stream_name,
            "objective": objective,
            "seed": seed,
            "metrics": metrics,
            "head_probe": head_probe,
            "suggested_cut_layer": int(head_probe["suggested_cut_layer"]),
            "ckpt_path": str(ckpt_path),
        }
        _atomic_write_json(json_path, _strip_tensors_for_json(payload))
        results[name] = payload

        del model
        _cleanup_cuda()

    return results


# ---------------------------------------------------------------------------
# Phase 9a_transfer: Frozen L1..7 Transfer Evaluation
# ---------------------------------------------------------------------------

def run_phase_9a_transfer(
    *,
    out_dir: Path,
    ckpt_dir: Path,
    device: torch.device,
    compute_dtype: torch.dtype,
    dry: bool,
    resume: bool,
    t_start: float,
    max_minutes: float,
) -> dict[str, Any]:
    transfer_models: list[str] = (
        [name for name, _, _, _ in COMPILER_GRID]
        + ["rand_init", "ar_bursty_rs", "ar_hmm_rs"]
    )
    steps = 20 if dry else 1500
    results: dict[str, Any] = {}

    for m_name in transfer_models:
        json_path = out_dir / "compiler" / f"transfer_{m_name}.json"
        if resume and _is_valid_json(json_path):
            print(f"[Exp9 9a_transfer:{m_name}] skipping (resume)", flush=True)
            results[m_name] = json.loads(json_path.read_text(encoding="utf-8"))
            continue

        _check_watchdog(t_start, max_minutes, f"9a_transfer:{m_name}")
        print(f"[Exp9 9a_transfer:{m_name}] evaluating frozen slice", flush=True)
        sl = _make_compiler_slice(m_name, ckpt_dir, device, compute_dtype, dry=dry, bidirectional=False)
        task_results: dict[str, Any] = {}
        try:
            for tk in TRANSFER_TASKS:
                ck_path = ckpt_dir / f"adapter_{m_name}_{tk}.pt"
                task_tr = _make_task(tk, dry=dry, for_train=True)
                task_ev = _make_task(tk, dry=dry, for_train=False)
                loss_kind = _task_loss_kind(tk)

                model = LinearTransferModel(
                    backbone=sl,
                    input_dim=task_tr.input_dim,
                    output_dim=task_tr.output_dim,
                    stats_matcher=ScalarRMSMatcher(init_rms=1.0),
                    init_seed=42,
                    loss_kind=loss_kind,
                    pre_readout_rmsnorm=True,
                ).to(device)
                cfg = _make_transfer_train_cfg(
                    tk,
                    steps=steps,
                    dry=dry,
                    save_ckpt_path=ck_path,
                    batch_size=64,
                    lr=1e-3,
                    seed=42,
                )
                tr_out = train_transfer(model, task_tr, cfg, device=device, verbose=False, eval_task=task_ev)
                task_results[tk] = {
                    "final_eval": tr_out["final_eval"],
                    "ckpt_path": str(ck_path),
                }
                del model
                _cleanup_cuda()
        finally:
            del sl
            _cleanup_cuda()

        # Fair bidirectional masked evaluation for MLM models
        if m_name in MLM_BIDIR_MODELS:
            sl_bi = _make_compiler_slice(m_name, ckpt_dir, device, compute_dtype, dry=dry, bidirectional=True)
            try:
                for tk in ("bidir_c1a", "bidir_l4b"):
                    ck_path = ckpt_dir / f"adapter_{m_name}_{tk}.pt"
                    task_tr = _make_task(tk, dry=dry, for_train=True)
                    task_ev = _make_task(tk, dry=dry, for_train=False)
                    model = LinearTransferModel(
                        backbone=sl_bi,
                        input_dim=task_tr.input_dim,
                        output_dim=task_tr.output_dim,
                        stats_matcher=ScalarRMSMatcher(init_rms=1.0),
                        init_seed=42,
                        loss_kind="mse",
                        pre_readout_rmsnorm=True,
                    ).to(device)
                    cfg = _make_transfer_train_cfg(
                        tk,
                        steps=steps,
                        dry=dry,
                        save_ckpt_path=ck_path,
                        batch_size=64,
                        lr=1e-3,
                        seed=42,
                    )
                    tr_out = train_transfer(model, task_tr, cfg, device=device, verbose=False, eval_task=task_ev)
                    task_results[tk] = {
                        "final_eval": tr_out["final_eval"],
                        "ckpt_path": str(ck_path),
                        "bidirectional": True,
                    }
                    del model
                    _cleanup_cuda()
            finally:
                del sl_bi
                _cleanup_cuda()

        payload = {
            "model_name": m_name,
            "slice_bounds": list(_compiler_slice_bounds(dry)),
            "tasks": task_results,
        }
        _atomic_write_json(json_path, _strip_tensors_for_json(payload))
        results[m_name] = payload

    return results


# ---------------------------------------------------------------------------
# Phase 9a_stitch: Cross-World 22M <-> Qwen2.5-7B & ProtGPT2 Stitching + SVD
# ---------------------------------------------------------------------------

def _resolve_synth_split(model_name: str, out_dir: Path, n_local_layers: int, dry: bool) -> int:
    if n_local_layers <= 2:
        return 1
    lo, _ = _compiler_slice_bounds(dry)
    base_name = model_name[:-3] if model_name.endswith("_rs") else model_name
    # Anchor negative controls (rand_init, ar_iid, ar_markov1, mlm_bursty) to the winning
    # ar_bursty topological split so controls are strictly split-matched.
    if base_name in ("rand_init", "ar_iid", "ar_markov1", "mlm_bursty"):
        base_name = "ar_bursty"
    pre_path = out_dir / "compiler" / f"pretrain_{base_name}.json"
    if pre_path.is_file():
        data = json.loads(pre_path.read_text(encoding="utf-8"))
        global_cut = int(data.get("suggested_cut_layer", lo + n_local_layers // 2))
        local_cut = global_cut - lo
    else:
        local_cut = n_local_layers // 2
    hi_clamp = min(4, n_local_layers - 1)
    lo_clamp = min(2, hi_clamp)
    return max(lo_clamp, min(hi_clamp, local_cut))


def _ensure_target_stitch_adapters(
    target_tag: str,
    *,
    ckpt_dir: Path,
    cache_dir: Path,
    device: torch.device,
    compute_dtype: torch.dtype,
    dry: bool,
    resume: bool,
    t_start: float,
    max_minutes: float,
) -> tuple[Tensor, Tensor] | None:
    spec = TARGET_BRAIN_SPECS[target_tag]
    stats_calib: tuple[Tensor, Tensor] | None = None
    if spec["use_input_stats"]:
        stats_calib = _load_or_calibrate_protgpt2_stats(cache_dir, device, compute_dtype, dry=dry)

    modes = ("pretrained", "row_shuffle")
    steps = 15 if dry else (3000 if target_tag == "protgpt2" else 2000)

    for mode in modes:
        missing = [
            tk
            for tk in STITCH_TASKS
            if not (resume and (ckpt_dir / f"target_{target_tag}_{tk}_{mode}.pt").is_file())
        ]
        if not missing:
            continue

        _check_watchdog(t_start, max_minutes, f"9a_stitch_train_{target_tag}_{mode}")
        print(f"[Exp9 9a_stitch:{target_tag}:{mode}] training target adapters for {missing}", flush=True)
        bb = _load_target_backbone(target_tag, mode, device=device, compute_dtype=compute_dtype, dry=dry)
        try:
            for tk in missing:
                ck_path = ckpt_dir / f"target_{target_tag}_{tk}_{mode}.pt"
                task_tr = _make_task(tk, dry=dry, for_train=True)
                task_ev = _make_task(tk, dry=dry, for_train=False)
                model = _build_target_transfer_model(
                    target_tag,
                    bb,
                    task_tr.input_dim,
                    task_tr.output_dim,
                    loss_kind="mse",
                    stats_calib=stats_calib,
                    init_seed=42,
                ).to(device)
                cfg = _make_transfer_train_cfg(
                    tk,
                    steps=steps,
                    dry=dry,
                    save_ckpt_path=ck_path,
                    batch_size=64,
                    lr=1e-3,
                    seed=42,
                )
                train_transfer(model, task_tr, cfg, device=device, verbose=not dry, eval_task=task_ev)
                del model
                _cleanup_cuda()
        finally:
            del bb
            _cleanup_cuda()

    return stats_calib


def run_phase_9a_stitch(
    *,
    out_dir: Path,
    ckpt_dir: Path,
    cache_dir: Path,
    device: torch.device,
    compute_dtype: torch.dtype,
    dry: bool,
    resume: bool,
    no_evict: bool,
    will_run_9b: bool,
    t_start: float,
    max_minutes: float,
) -> dict[str, Any]:
    targets = (("qwen_7b", "synth_to_qwen.json"), ("protgpt2", "synth_to_protgpt2.json"))
    cal_len = 8 if dry else 16
    test_len = 16 if dry else 64
    n_cal = 16 if dry else 256
    n_test = 16 if dry else 256
    bs = 4 if dry else 32

    stitch_summary: dict[str, Any] = {}

    for target_tag, json_filename in targets:
        stitch_path = out_dir / "stitch" / json_filename
        tomo_expected = [
            out_dir / "tomography" / f"tomo_{s_name}_to_{target_tag}_{tk}.json"
            for s_name in STITCH_RS_WINNERS
            for tk in STITCH_TASKS
        ]
        if resume and _is_valid_json(stitch_path) and all(_is_valid_json(p) for p in tomo_expected):
            print(f"[Exp9 9a_stitch:{target_tag}] skipping (resume)", flush=True)
            stitch_summary[target_tag] = json.loads(stitch_path.read_text(encoding="utf-8"))
            continue

        _check_watchdog(t_start, max_minutes, f"9a_stitch:{target_tag}")
        spec = TARGET_BRAIN_SPECS[target_tag]
        stats_calib = _ensure_target_stitch_adapters(
            target_tag,
            ckpt_dir=ckpt_dir,
            cache_dir=cache_dir,
            device=device,
            compute_dtype=compute_dtype,
            dry=dry,
            resume=resume,
            t_start=t_start,
            max_minutes=max_minutes,
        )
        split_target = 1 if dry else int(spec["split"])

        target_payload: dict[str, Any] = {
            "target": target_tag,
            "split_target": split_target,
            "cal_length": cal_len,
            "test_length": test_len,
            "pretrained_pairs": {},
            "rs_controls": {},
            "tomography_files": {},
        }

        # 1. Pretrained target stitched with synthetic winners + negative controls + SVD tomography
        bb_pre = _load_target_backbone(target_tag, "pretrained", device=device, compute_dtype=compute_dtype, dry=dry)
        try:
            for tk in STITCH_TASKS:
                task_ev = _make_task(tk, dry=dry, for_train=False)
                t_ck = ckpt_dir / f"target_{target_tag}_{tk}_pretrained.pt"
                m_target = _load_saved_transfer_model(
                    bb_pre,
                    task_ev.input_dim,
                    task_ev.output_dim,
                    t_ck,
                    calib_rms=float(spec["calib_rms"]),
                    pre_readout_rmsnorm=bool(spec["pre_readout_rmsnorm"]),
                    stats_calib=stats_calib,
                    loss_kind="mse",
                )
                if m_target is None:
                    raise FileNotFoundError(f"Missing target checkpoint: {t_ck}")
                m_target = m_target.to(device).eval()

                try:
                    for s_name in STITCH_SYNTH_MODELS:
                        sl_s = _make_compiler_slice(s_name, ckpt_dir, device, compute_dtype, dry=dry)
                        s_ck = ckpt_dir / f"adapter_{s_name}_{tk}.pt"
                        m_synth = _load_saved_transfer_model(
                            sl_s,
                            task_ev.input_dim,
                            task_ev.output_dim,
                            s_ck,
                            calib_rms=1.0,
                            pre_readout_rmsnorm=True,
                            loss_kind="mse",
                        )
                        if m_synth is None:
                            raise FileNotFoundError(f"Missing synthetic adapter checkpoint: {s_ck}")
                        m_synth = m_synth.to(device).eval()
                        split_s = _resolve_synth_split(s_name, out_dir, len(sl_s.layers), dry=dry)

                        try:
                            print(
                                f"[Exp9 9a_stitch] {s_name}(s={split_s}) <-> {target_tag}(s={split_target}) [{tk}]",
                                flush=True,
                            )
                            st_res = evaluate_zero_shot_stitch(
                                model_a=m_synth,
                                model_b=m_target,
                                split_a=split_s,
                                split_b=split_target,
                                task=task_ev,
                                cal_length=cal_len,
                                test_length=test_len,
                                device=device,
                                n_cal=n_cal,
                                n_test=n_test,
                                batch_size=bs,
                                trivial_metric=1.0,
                            )
                            target_payload["pretrained_pairs"].setdefault(s_name, {})[tk] = {
                                "split_synth": split_s,
                                "split_target": split_target,
                                "stitch": st_res,
                            }

                            # SVD + sufficient-statistics tomography on winners
                            if s_name in STITCH_RS_WINNERS:
                                tomo_path = out_dir / "tomography" / f"tomo_{s_name}_to_{target_tag}_{tk}.json"
                                if not (resume and _is_valid_json(tomo_path)):
                                    fit = _fit_task_stitch_map_with_means(
                                        model_a=m_synth,
                                        model_b=m_target,
                                        split_a=split_s,
                                        split_b=split_target,
                                        task=task_ev,
                                        cal_length=cal_len,
                                        n_cal=n_cal,
                                        batch_size=bs,
                                        device=device,
                                        seed=9701,
                                    )
                                    tomo = _run_svd_and_stats_tomography(
                                        model_a=m_synth,
                                        model_b=m_target,
                                        split_a=split_s,
                                        split_b=split_target,
                                        S=fit["S"],
                                        b=fit["b"],
                                        mu_src=fit["mx"],
                                        mu_dst=fit["my"],
                                        task=task_ev,
                                        task_key=tk,
                                        device=device,
                                        dry=dry,
                                        seed=9801,
                                    )
                                    _atomic_write_json(tomo_path, _strip_tensors_for_json(tomo))
                                target_payload["tomography_files"][f"{s_name}_{tk}"] = str(tomo_path)
                        finally:
                            del m_synth, sl_s
                            _cleanup_cuda()
                finally:
                    del m_target
                    _cleanup_cuda()
        finally:
            del bb_pre
            _cleanup_cuda()

        # 2. RowShuffle stitch controls (ar_bursty_rs & ar_hmm_rs <-> target_rs)
        bb_rs = _load_target_backbone(target_tag, "row_shuffle", device=device, compute_dtype=compute_dtype, dry=dry)
        try:
            for tk in STITCH_TASKS:
                task_ev = _make_task(tk, dry=dry, for_train=False)
                t_ck = ckpt_dir / f"target_{target_tag}_{tk}_row_shuffle.pt"
                m_target_rs = _load_saved_transfer_model(
                    bb_rs,
                    task_ev.input_dim,
                    task_ev.output_dim,
                    t_ck,
                    calib_rms=float(spec["calib_rms"]),
                    pre_readout_rmsnorm=bool(spec["pre_readout_rmsnorm"]),
                    stats_calib=stats_calib,
                    loss_kind="mse",
                )
                if m_target_rs is None:
                    raise FileNotFoundError(f"Missing target RS checkpoint: {t_ck}")
                m_target_rs = m_target_rs.to(device).eval()

                try:
                    for base_name in STITCH_RS_WINNERS:
                        rs_name = f"{base_name}_rs"
                        sl_rs = _make_compiler_slice(rs_name, ckpt_dir, device, compute_dtype, dry=dry)
                        s_ck = ckpt_dir / f"adapter_{rs_name}_{tk}.pt"
                        m_synth_rs = _load_saved_transfer_model(
                            sl_rs,
                            task_ev.input_dim,
                            task_ev.output_dim,
                            s_ck,
                            calib_rms=1.0,
                            pre_readout_rmsnorm=True,
                            loss_kind="mse",
                        )
                        if m_synth_rs is None:
                            raise FileNotFoundError(f"Missing synthetic RS adapter checkpoint: {s_ck}")
                        m_synth_rs = m_synth_rs.to(device).eval()
                        split_s = _resolve_synth_split(rs_name, out_dir, len(sl_rs.layers), dry=dry)

                        try:
                            print(
                                f"[Exp9 9a_stitch:RS] {rs_name}(s={split_s}) <-> {target_tag}_rs(s={split_target}) [{tk}]",
                                flush=True,
                            )
                            st_rs = evaluate_zero_shot_stitch(
                                model_a=m_synth_rs,
                                model_b=m_target_rs,
                                split_a=split_s,
                                split_b=split_target,
                                task=task_ev,
                                cal_length=cal_len,
                                test_length=test_len,
                                device=device,
                                n_cal=n_cal,
                                n_test=n_test,
                                batch_size=bs,
                                trivial_metric=1.0,
                            )
                            target_payload["rs_controls"].setdefault(rs_name, {})[tk] = {
                                "split_synth": split_s,
                                "split_target": split_target,
                                "stitch": st_rs,
                            }
                        finally:
                            del m_synth_rs, sl_rs
                            _cleanup_cuda()
                finally:
                    del m_target_rs
                    _cleanup_cuda()
        finally:
            del bb_rs
            _cleanup_cuda()

        _atomic_write_json(stitch_path, _strip_tensors_for_json(target_payload))
        stitch_summary[target_tag] = target_payload

        if not will_run_9b:
            _maybe_evict(spec["repo_id"], target_tag, dry=dry, no_evict=no_evict)

    return stitch_summary


# ---------------------------------------------------------------------------
# Phase 9b_robotics: Closed-Loop Adaptive Robotics on Frozen Brains
# ---------------------------------------------------------------------------

class _PrecomputedControlReplay:
    """Deterministic control-sequence replay so demo export never holds >1 backbone in VRAM."""

    def __init__(self, u_hist: Tensor):
        self.u_hist = u_hist.detach().cpu().to(dtype=torch.float64)

    def reset(self, batch_size: int) -> None:
        pass

    def act(
        self,
        state: Tensor,
        ref: Mapping[str, Tensor],
        env: CLArm2LinkEnv | CLQuad2DEnv,
        *,
        step_idx: int,
        ep: Mapping[str, Tensor] | None = None,
    ) -> Tensor:
        return self.u_hist[:, step_idx, :]


def _make_robotics_env(env_name: str, dry: bool) -> CLArm2LinkEnv | CLQuad2DEnv:
    if env_name == "arm2link":
        return CLArm2LinkEnv(T=40, t_shock_min=15, t_shock_max=25) if dry else CLArm2LinkEnv()
    if env_name == "quad2d":
        return CLQuad2DEnv(T=40, t_shock_min=15, t_shock_max=25) if dry else CLQuad2DEnv()
    raise ValueError(f"Unknown robotics env_name: {env_name!r}")


def run_phase_9b_robotics(
    *,
    out_dir: Path,
    ckpt_dir: Path,
    cache_dir: Path,
    device: torch.device,
    compute_dtype: torch.dtype,
    dry: bool,
    resume: bool,
    no_evict: bool,
    t_start: float,
    max_minutes: float,
) -> dict[str, Any]:
    n_eval_eps = 8 if dry else 64
    n_rounds = 1 if dry else 4
    init_steps = 10 if dry else 1500
    dagger_steps = 5 if dry else 500
    batch_size = 4 if dry else 32
    n_rollout_eps = 8 if dry else 64
    eval_seed = 9901
    demo_seed = 9999

    envs = {name: _make_robotics_env(name, dry=dry) for name in ROBOTICS_ENV_NAMES}
    robotics_summary: dict[str, Any] = {"baselines": {}, "brains": {}, "demos": {}}

    # Step 1: Classical baselines for both environments
    best_ff_lam: dict[str, float] = {}
    for env_name, env in envs.items():
        base_path = out_dir / "robotics" / f"baselines_{env_name}.json"
        if resume and _is_valid_json(base_path):
            print(f"[Exp9 9b_robotics:baselines:{env_name}] skipping (resume)", flush=True)
            base_data = json.loads(base_path.read_text(encoding="utf-8"))
        else:
            _check_watchdog(t_start, max_minutes, f"9b_baselines:{env_name}")
            print(f"[Exp9 9b_robotics:baselines:{env_name}] evaluating classical baselines", flush=True)
            ctrls = {
                "NominalPD": NominalPDController(),
                "OnlineRLS": OnlineRLSController(),
                "FF_RLS_0.85": ForgettingFactorRLSController(lam=0.85),
                "FF_RLS_0.92": ForgettingFactorRLSController(lam=0.92),
                "FF_RLS_0.97": ForgettingFactorRLSController(lam=0.97),
                "Oracle": OracleController(),
            }
            metrics_map = {
                c_name: evaluate_closed_loop_controller(ctrl, env, n_episodes=n_eval_eps, seed=eval_seed)
                for c_name, ctrl in ctrls.items()
            }
            base_data = {
                "env_name": env_name,
                "n_episodes": n_eval_eps,
                "eval_seed": eval_seed,
                "controllers": metrics_map,
            }
            _atomic_write_json(base_path, _strip_tensors_for_json(base_data))

        robotics_summary["baselines"][env_name] = base_data
        ff_candidates = (0.85, 0.92, 0.97)
        best_ff_lam[env_name] = min(
            ff_candidates,
            key=lambda lam: float(base_data["controllers"][f"FF_RLS_{lam:.2f}"]["post_shock_rmse"]),
        )

    # Step 2: Frozen brains — iterate brain-by-brain, mode-by-mode (strictly 1 backbone in VRAM!)
    brain_order = ("qwen_7b", "protgpt2", "mamba_7b")
    for brain_tag in brain_order:
        spec = TARGET_BRAIN_SPECS[brain_tag]
        stats_calib: tuple[Tensor, Tensor] | None = None
        if spec["use_input_stats"]:
            stats_calib = _load_or_calibrate_protgpt2_stats(cache_dir, device, compute_dtype, dry=dry)

        brain_any_needed = False
        for mode in spec["robotics_modes"]:
            for env_name in ROBOTICS_ENV_NAMES:
                eval_path = out_dir / "robotics" / f"eval_{env_name}_{brain_tag}_{mode}.json"
                demo_u_path = cache_dir / f"demo_u_{env_name}_{brain_tag}.pt"
                need_demo = (mode == "pretrained") and not demo_u_path.is_file()
                if not (resume and _is_valid_json(eval_path) and not need_demo):
                    brain_any_needed = True

        if not brain_any_needed:
            print(f"[Exp9 9b_robotics:{brain_tag}] skipping all modes/envs (resume)", flush=True)
            for env_name in ROBOTICS_ENV_NAMES:
                agg_path = out_dir / "robotics" / f"eval_{env_name}_{brain_tag}.json"
                if _is_valid_json(agg_path):
                    robotics_summary["brains"].setdefault(env_name, {})[brain_tag] = json.loads(
                        agg_path.read_text(encoding="utf-8")
                    )
            continue

        try:
            for mode in spec["robotics_modes"]:
                mode_needed = any(
                    not (
                        resume
                        and _is_valid_json(out_dir / "robotics" / f"eval_{env_name}_{brain_tag}_{mode}.json")
                        and (mode != "pretrained" or (cache_dir / f"demo_u_{env_name}_{brain_tag}.pt").is_file())
                    )
                    for env_name in ROBOTICS_ENV_NAMES
                )
                if not mode_needed:
                    continue

                _check_watchdog(t_start, max_minutes, f"9b_brain:{brain_tag}:{mode}")
                print(f"[Exp9 9b_robotics:{brain_tag}:{mode}] loading frozen slice", flush=True)
                bb = _load_target_backbone(brain_tag, mode, device=device, compute_dtype=compute_dtype, dry=dry)
                try:
                    for env_name, env in envs.items():
                        eval_path = out_dir / "robotics" / f"eval_{env_name}_{brain_tag}_{mode}.json"
                        ck_path = ckpt_dir / f"robotics_{env_name}_{brain_tag}_{mode}.pt"
                        demo_u_path = cache_dir / f"demo_u_{env_name}_{brain_tag}.pt"

                        if resume and _is_valid_json(eval_path) and (mode != "pretrained" or demo_u_path.is_file()):
                            continue

                        model = _build_target_transfer_model(
                            brain_tag,
                            bb,
                            env.input_dim,
                            env.output_dim,
                            loss_kind="mse",
                            stats_calib=stats_calib,
                            init_seed=42,
                        ).to(device)

                        try:
                            if resume and ck_path.is_file():
                                ck = torch.load(ck_path, map_location="cpu", weights_only=False)
                                model.load_trainable_state_dict(ck["trainable_state_dict"])
                                train_log = ck.get("train_log", {})
                            else:
                                print(
                                    f"[Exp9 9b_robotics:{brain_tag}:{mode}:{env_name}] DAgger training",
                                    flush=True,
                                )
                                train_log = train_closed_loop_dagger(
                                    model,
                                    env,
                                    device=device,
                                    n_rounds=n_rounds,
                                    init_steps=init_steps,
                                    dagger_steps=dagger_steps,
                                    batch_size=batch_size,
                                    n_rollout_eps=n_rollout_eps,
                                    lr=1e-3,
                                    seed=42,
                                    verbose=not dry,
                                )
                                _atomic_save_pt(
                                    ck_path,
                                    {
                                        "env_name": env_name,
                                        "brain_tag": brain_tag,
                                        "mode": mode,
                                        "trainable_state_dict": {
                                            k: v.detach().cpu()
                                            for k, v in model.trainable_state_dict().items()
                                        },
                                        "train_log": train_log,
                                    },
                                )

                            wrapper = FrozenControllerWrapper(model, env, device=device, context_len=32)
                            if not (resume and _is_valid_json(eval_path)):
                                eval_metrics = evaluate_closed_loop_controller(
                                    wrapper, env, n_episodes=n_eval_eps, seed=eval_seed
                                )
                                payload = {
                                    "env_name": env_name,
                                    "brain_tag": brain_tag,
                                    "mode": mode,
                                    "n_episodes": n_eval_eps,
                                    "eval_seed": eval_seed,
                                    "train_log": train_log,
                                    "metrics": eval_metrics,
                                    "ckpt_path": str(ck_path),
                                }
                                _atomic_write_json(eval_path, _strip_tensors_for_json(payload))

                            # Collect 2-episode demo control sequence while pretrained slice is in VRAM
                            if mode == "pretrained" and not demo_u_path.is_file():
                                demo_ep = env.sample_episodes(2, seed=demo_seed)
                                demo_ro = _run_closed_loop_batch(wrapper, env, demo_ep)
                                _atomic_save_pt(demo_u_path, {"u": demo_ro["u"].detach().cpu()})
                        finally:
                            del model
                            _cleanup_cuda()
                finally:
                    del bb
                    _cleanup_cuda()

            # Write per-(env, brain) aggregate JSON
            for env_name in ROBOTICS_ENV_NAMES:
                agg: dict[str, Any] = {"env_name": env_name, "brain_tag": brain_tag, "modes": {}}
                for mode in spec["robotics_modes"]:
                    p = out_dir / "robotics" / f"eval_{env_name}_{brain_tag}_{mode}.json"
                    if p.is_file():
                        agg["modes"][mode] = json.loads(p.read_text(encoding="utf-8"))
                agg_path = out_dir / "robotics" / f"eval_{env_name}_{brain_tag}.json"
                _atomic_write_json(agg_path, agg)
                robotics_summary["brains"].setdefault(env_name, {})[brain_tag] = agg
        finally:
            _maybe_evict(spec["repo_id"], brain_tag, dry=dry, no_evict=no_evict)

    # Step 3: Export compact demo trajectories (<50 KB each) using cached control sequences
    for env_name, env in envs.items():
        demo_path = out_dir / "robotics" / f"demo_{env_name}.json"
        if resume and _is_valid_json(demo_path):
            print(f"[Exp9 9b_robotics:demo:{env_name}] skipping (resume)", flush=True)
            robotics_summary["demos"][env_name] = str(demo_path)
            continue

        lam = best_ff_lam[env_name]
        ctrls_demo: dict[str, Any] = {
            "NominalPD": NominalPDController(),
            f"FF_RLS_{lam:.2f}": ForgettingFactorRLSController(lam=lam),
        }
        for brain_tag in brain_order:
            demo_u_path = cache_dir / f"demo_u_{env_name}_{brain_tag}.pt"
            if not demo_u_path.is_file():
                raise FileNotFoundError(f"Missing cached demo controls for {env_name}/{brain_tag}: {demo_u_path}")
            u_hist = torch.load(demo_u_path, map_location="cpu", weights_only=False)["u"]
            ctrls_demo[TARGET_BRAIN_SPECS[brain_tag]["display_name"]] = _PrecomputedControlReplay(u_hist)
        ctrls_demo["Oracle"] = OracleController()

        demo_tmp = demo_path.with_suffix(".json.tmp")
        export_demo_trajectories(ctrls_demo, env, seed=demo_seed, n_episodes=2, output_path=demo_tmp)
        demo_tmp.replace(demo_path)
        size_kb = demo_path.stat().st_size / 1024.0
        print(f"[Exp9 9b_robotics:demo:{env_name}] exported {demo_path} ({size_kb:.1f} KB)", flush=True)
        robotics_summary["demos"][env_name] = str(demo_path)

    return robotics_summary


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Experiment 9: Synthetic Compiler Grid & Closed-Loop Robotics")
    p.add_argument(
        "--phase",
        choices=("all",) + ALL_PHASES,
        default="all",
        help="Execution phase to run (default: all).",
    )
    p.add_argument("--resume", action="store_true", help="Skip already-completed atomic JSONs and checkpoints.")
    p.add_argument("--dry", action="store_true", help="Tiny offline CPU smoke mode.")
    p.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Torch device (default: cuda if available else cpu).",
    )
    p.add_argument(
        "--dtype",
        choices=tuple(DTYPE_MAP.keys()),
        default="bfloat16",
        help="Compute dtype for frozen backbones and compiler pretraining.",
    )
    p.add_argument(
        "--out-dir",
        default="studies/borrowed_geometry/results/exp9_full",
        help="Output directory for JSONs, checkpoints, and demo trajectories.",
    )
    p.add_argument(
        "--max-minutes",
        type=float,
        default=150.0,
        help="Wall-clock watchdog limit in minutes (<=0 disables).",
    )
    p.add_argument("--no-evict", action="store_true", help="Disable HF cache eviction after model completion.")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    t_start = time.time()

    device = torch.device(args.device)
    compute_dtype = DTYPE_MAP[args.dtype]
    if device.type == "cpu" and compute_dtype == torch.float16:
        compute_dtype = torch.float32

    out_dir = Path(args.out_dir)
    ckpt_dir = out_dir / "ckpts"
    cache_dir = out_dir / "cache"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    phases = ALL_PHASES if args.phase == "all" else (args.phase,)
    summary: dict[str, Any] = {
        "phase_arg": args.phase,
        "phases_requested": list(phases),
        "dry": bool(args.dry),
        "device": str(device),
        "dtype": str(compute_dtype),
        "completed_phases": [],
        "status": "running",
        "results": {},
    }

    try:
        if "9a_pretrain" in phases:
            summary["results"]["9a_pretrain"] = run_phase_9a_pretrain(
                out_dir=out_dir,
                ckpt_dir=ckpt_dir,
                device=device,
                compute_dtype=compute_dtype,
                dry=args.dry,
                resume=args.resume,
                t_start=t_start,
                max_minutes=args.max_minutes,
            )
            summary["completed_phases"].append("9a_pretrain")

        if "9a_transfer" in phases:
            summary["results"]["9a_transfer"] = run_phase_9a_transfer(
                out_dir=out_dir,
                ckpt_dir=ckpt_dir,
                device=device,
                compute_dtype=compute_dtype,
                dry=args.dry,
                resume=args.resume,
                t_start=t_start,
                max_minutes=args.max_minutes,
            )
            summary["completed_phases"].append("9a_transfer")

        if "9a_stitch" in phases:
            summary["results"]["9a_stitch"] = run_phase_9a_stitch(
                out_dir=out_dir,
                ckpt_dir=ckpt_dir,
                cache_dir=cache_dir,
                device=device,
                compute_dtype=compute_dtype,
                dry=args.dry,
                resume=args.resume,
                no_evict=args.no_evict,
                will_run_9b=("9b_robotics" in phases),
                t_start=t_start,
                max_minutes=args.max_minutes,
            )
            summary["completed_phases"].append("9a_stitch")

        if "9b_robotics" in phases:
            summary["results"]["9b_robotics"] = run_phase_9b_robotics(
                out_dir=out_dir,
                ckpt_dir=ckpt_dir,
                cache_dir=cache_dir,
                device=device,
                compute_dtype=compute_dtype,
                dry=args.dry,
                resume=args.resume,
                no_evict=args.no_evict,
                t_start=t_start,
                max_minutes=args.max_minutes,
            )
            summary["completed_phases"].append("9b_robotics")

        summary["status"] = "completed"
    except _WatchdogExceeded as exc:
        summary["status"] = "watchdog_exceeded"
        summary["error"] = str(exc)
        print(f"[Exp9 Watchdog] {exc}", flush=True)
    finally:
        summary["elapsed_sec"] = round(time.time() - t_start, 2)
        _atomic_write_json(out_dir / "summary.json", _strip_tensors_for_json(summary))
        _cleanup_cuda()

    return 0 if summary["status"] == "completed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
