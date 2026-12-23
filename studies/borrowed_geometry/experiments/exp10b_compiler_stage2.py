"""Experiment 10B Master Runner: Universal Compiler Stage-2/3 (Zero-Language Intelligence).

Interrupt-safe, phase-resumable runner designed for asynchronous execution on
Google Colab Ultra (L4 24GB / A100 80GB):

  - ``pretrain`` : Trains 25.3M ``TinyCompilerLM`` models (``V=256, T=256, 60M`` tok)
                   on strict domain-alien streams via ``train_compiler_v2`` with atomic
                   mid-training checkpoints (``ckpts/compiler_{name}_state.pt``), live
                   JSONL phase-transition curves (``compiler/curve_{name}.jsonl``),
                   final ``probe_stage2_stage3_circuits`` JSONs
                   (``compiler/pretrain_{name}.json``), and compact bf16 final
                   checkpoints (``ckpts/compiler_{name}.pt``).
  - ``transfer`` : Evaluates full-depth ``make_full_compiler_slice(model)``
                   (``start=0, end=8``, preserving L0) on ``{1a, c1a, c2, l4b, p2}``
                   for all requested models plus ``ar_hybrid_row_shuffle`` and
                   ``mlm_hybrid_bidir`` (``causal_override=False``), saving per-model,
                   per-task atomic JSONs (``compiler/transfer_{mname}_{tk}.json``) and
                   adapter checkpoints (``ckpts/adapter_{mname}_{tk}.pt``).
  - ``stitch``   : Bidirectional zero-shot Ridge stitching (``Synth -> Target`` AND
                   ``Target -> Synth``) on ``c1a`` and ``c2`` against ``Qwen/Qwen2.5-7B``
                   and ``nferruz/ProtGPT2`` using each synthetic model's dynamic
                   topological ``recommended_cut_layer`` from ``pretrain_{name}.json``,
                   with all 3 mandatory controls (``bypass_first_half``,
                   ``bypass_second_half``, ``episode_shuffled``), per-target atomic
                   JSONs (``stitch/stage2_to_qwen_7b.json``,
                   ``stitch/stage2_to_protgpt2.json``), and HF cache eviction.
  - ``robotics`` : Closed-loop ``CL-Arm2Link`` (``CLArm2LinkEnv`` +
                   ``train_closed_loop_dagger``) for
                   ``{ar_hybrid_compiler, ar_uniform_span_copy, ar_hybrid_row_shuffle,
                   ar_iid_unif}``, saving per-model atomic JSONs
                   (``robotics/arm2link_{name}.json``).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch

from studies.borrowed_geometry.experiments.exp8_rosetta_triangle import (
    _WatchdogExceeded,
    _check_watchdog,
    _cleanup_cuda,
    _is_valid_json,
    _maybe_evict,
    _strip_tensors_for_json,
)
from studies.borrowed_geometry.experiments.exp9_compiler_robotics import (
    DTYPE_MAP,
    TARGET_BRAIN_SPECS,
    _atomic_save_pt,
    _build_target_transfer_model,
    _load_compiler_lm,
    _load_or_calibrate_protgpt2_stats,
    _load_saved_transfer_model,
    _load_target_backbone,
    _make_task,
    _make_transfer_train_cfg,
    _task_loss_kind,
)
from studies.borrowed_geometry.lib.backbones import ScalarRMSMatcher
from studies.borrowed_geometry.lib.exp9_compiler import CompilerConfig
from studies.borrowed_geometry.lib.exp9_robotics import (
    CLArm2LinkEnv,
    ForgettingFactorRLSController,
    FrozenControllerWrapper,
    NominalPDController,
    OnlineRLSController,
    OracleController,
    evaluate_closed_loop_controller,
    train_closed_loop_dagger,
)
from studies.borrowed_geometry.lib.exp10_compiler import (
    _cast_state_dict,
    default_exp10_config,
    make_full_compiler_slice,
    probe_stage2_stage3_circuits,
    train_compiler_v2,
)
from studies.borrowed_geometry.lib.geometry import evaluate_zero_shot_stitch
from studies.borrowed_geometry.lib.tasks import derive_seed
from studies.borrowed_geometry.lib.transfer import LinearTransferModel, train_transfer
from studies.borrowed_geometry.run_exp1 import _atomic_write_json

ALL_PHASES: tuple[str, ...] = ("pretrain", "transfer", "stitch", "robotics")

# (model_name, stream_name, objective, seed)
MODEL_SPECS: tuple[tuple[str, str, str, int], ...] = (
    ("ar_uniform_span_copy", "uniform_span_copy", "causal", 10101),
    ("ar_assoc_recall", "assoc_recall", "causal", 10102),
    ("ar_hybrid_compiler", "hybrid_compiler", "causal", 10103),
    ("mlm_hybrid_compiler", "hybrid_compiler", "mlm", 10104),
    ("ar_iid_unif", "uniform_iid", "causal", 10105),
)
MODEL_SPECS_MAP: dict[str, tuple[str, str, int]] = {
    name: (stream, obj, seed) for name, stream, obj, seed in MODEL_SPECS
}
ALL_MODELS: tuple[str, ...] = tuple(name for name, _, _, _ in MODEL_SPECS)

TRANSFER_TASKS: tuple[str, ...] = ("1a", "c1a", "c2", "l4b", "p2")
BIDIR_TRANSFER_TASKS: tuple[str, ...] = ("1a", "bidir_c1a", "bidir_l4b")
STITCH_TASKS: tuple[str, ...] = ("c1a", "c2")
STITCH_TARGETS: tuple[tuple[str, str], ...] = (
    ("qwen_7b", "stage2_to_qwen_7b.json"),
    ("protgpt2", "stage2_to_protgpt2.json"),
)
ROBOTICS_MODELS: tuple[str, ...] = (
    "ar_hybrid_compiler",
    "ar_uniform_span_copy",
    "ar_hybrid_row_shuffle",
    "ar_iid_unif",
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _parse_csv_subset(raw: str, allowed: Sequence[str], flag_name: str) -> list[str]:
    items = [tok.strip() for tok in raw.split(",") if tok.strip()]
    if not items:
        raise ValueError(f"{flag_name} must specify at least one item from {list(allowed)}")
    allowed_set = set(allowed)
    unknown = [x for x in items if x not in allowed_set]
    if unknown:
        raise ValueError(f"Unknown {flag_name} entries {unknown}; allowed: {list(allowed)}")
    # Preserve order while deduplicating
    seen: set[str] = set()
    out: list[str] = []
    for x in items:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def _exp10_cfg(dry: bool) -> CompilerConfig:
    if dry:
        return CompilerConfig(
            n_layers=2,
            hidden_size=32,
            n_heads=4,
            head_dim=8,
            ffn_size=64,
            vocab_size=64,
            max_seq_len=32,
        )
    return default_exp10_config()


def _probe_kwargs(dry: bool) -> dict[str, Any]:
    if dry:
        return {"repeat_lens": (5, 7, 11), "batch_size": 4}
    return {"repeat_lens": (17, 31, 47), "batch_size": 16}


def _resolve_base_and_slice_opts(mname: str) -> tuple[str, bool, bool]:
    """Return ``(base_model_name, row_shuffle, causal_override)`` for a transfer/robotics variant."""
    if mname == "ar_hybrid_row_shuffle":
        return "ar_hybrid_compiler", True, True
    if mname == "mlm_hybrid_bidir":
        return "mlm_hybrid_compiler", False, False
    return mname, False, True


def _load_full_compiler_slice(
    mname: str,
    ckpt_dir: Path,
    device: torch.device,
    compute_dtype: torch.dtype,
):
    base_name, row_shuffle, causal_override = _resolve_base_and_slice_opts(mname)
    ckpt_path = ckpt_dir / f"compiler_{base_name}.pt"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Missing pretrained compiler checkpoint for {mname}: {ckpt_path}")
    lm = _load_compiler_lm(ckpt_path, device=torch.device("cpu"))
    sl = make_full_compiler_slice(
        lm,
        row_shuffle=row_shuffle,
        shuffle_seed=42,
        compute_dtype=compute_dtype,
        causal_override=causal_override,
    )
    del lm
    return sl.to(device).eval()


def _resolve_dynamic_cut_layer(
    mname: str,
    out_dir: Path,
    n_local_layers: int,
) -> int:
    """Resolve dynamic topological cut layer from ``pretrain_{base}.json``."""
    if n_local_layers <= 2:
        return 1
    base_name, _, _ = _resolve_base_and_slice_opts(mname)
    pre_path = out_dir / "compiler" / f"pretrain_{base_name}.json"
    if pre_path.is_file():
        data = json.loads(pre_path.read_text(encoding="utf-8"))
        cut = int(
            data.get(
                "recommended_cut_layer",
                data.get("probe", {}).get("recommended_cut_layer", n_local_layers // 2),
            )
        )
    else:
        cut = n_local_layers // 2
    return max(1, min(n_local_layers - 1, cut))


# ---------------------------------------------------------------------------
# Phase 1: Pretrain (25.3M Stage-2/3 Compilers with Chunked Atomic Resume)
# ---------------------------------------------------------------------------

def run_phase_pretrain(
    *,
    models: Sequence[str],
    out_dir: Path,
    ckpt_dir: Path,
    device: torch.device,
    compute_dtype: torch.dtype,
    total_tokens: int,
    ckpt_every: int,
    lr: float,
    dry: bool,
    resume: bool,
    t_start: float,
    max_minutes: float,
) -> dict[str, Any]:
    cfg = _exp10_cfg(dry)
    bs = 4 if dry else 128
    T = cfg.max_seq_len
    eff_total_tokens = (2 * bs * T) if dry else int(total_tokens)
    eff_ckpt_every = 1 if dry else max(1, int(ckpt_every))
    p_kwargs = _probe_kwargs(dry)

    tokens_per_step = bs * T
    n_steps = max(1, math.ceil(eff_total_tokens / tokens_per_step))

    compiler_dir = out_dir / "compiler"
    compiler_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}

    for name in models:
        stream_name, objective, seed = MODEL_SPECS_MAP[name]
        final_ckpt_path = ckpt_dir / f"compiler_{name}.pt"
        state_ckpt_path = ckpt_dir / f"compiler_{name}_state.pt"
        tmp_v2_ckpt_path = compiler_dir / f"ckpt_{name}.pt"
        curve_path = compiler_dir / f"curve_{name}.jsonl"
        json_path = compiler_dir / f"pretrain_{name}.json"

        if resume and final_ckpt_path.is_file() and _is_valid_json(json_path):
            print(f"[Exp10B pretrain:{name}] skipping (resume)", flush=True)
            results[name] = json.loads(json_path.read_text(encoding="utf-8"))
            continue

        # Determine mid-training resume checkpoint if --resume is set
        active_resume: Path | None = None
        completed_steps = 0
        if resume:
            if state_ckpt_path.is_file():
                active_resume = state_ckpt_path
            elif tmp_v2_ckpt_path.is_file():
                active_resume = tmp_v2_ckpt_path
            if active_resume is not None:
                ckpt_meta = torch.load(active_resume, map_location="cpu", weights_only=False)
                completed_steps = int(ckpt_meta.get("step", 0))
                del ckpt_meta
                print(
                    f"[Exp10B pretrain:{name}] resuming mid-training from step {completed_steps}/{n_steps} "
                    f"({active_resume})",
                    flush=True,
                )
        else:
            # Fresh run: remove stale state checkpoint so we don't accidentally resume
            if state_ckpt_path.is_file():
                state_ckpt_path.unlink()
            if tmp_v2_ckpt_path.is_file():
                tmp_v2_ckpt_path.unlink()

        print(
            f"[Exp10B pretrain:{name}] stream={stream_name} obj={objective} V={cfg.vocab_size} "
            f"T={T} bs={bs} tokens={eff_total_tokens} n_steps={n_steps} ckpt_every={eff_ckpt_every} "
            f"dtype={compute_dtype}",
            flush=True,
        )

        t0_model = time.time()
        model = None
        metrics: dict[str, Any] = {}

        # Run in chunks of eff_ckpt_every steps so wall-clock watchdog can stop cleanly
        # and mid-training state is atomically mirrored to ckpts/compiler_{name}_state.pt.
        while completed_steps < n_steps:
            _check_watchdog(t_start, max_minutes, f"pretrain:{name}:step_{completed_steps}")
            next_stop = min(n_steps, completed_steps + eff_ckpt_every)

            model, metrics = train_compiler_v2(
                cfg,
                stream_name=stream_name,
                objective=objective,
                total_tokens=eff_total_tokens,
                batch_size=bs,
                lr=lr,
                device=device,
                dtype=compute_dtype,
                seed=seed,
                compile_model=False,
                verbose=not dry,
                eval_batches=1 if dry else 4,
                ckpt_dir=compiler_dir,
                ckpt_every=eff_ckpt_every,
                run_name=name,
                resume_path=active_resume,
                ckpt_dtype=None,
                stop_at_step=next_stop,
                probe_kwargs=p_kwargs,
            )

            # Atomically move train_compiler_v2's checkpoint to ckpts/compiler_{name}_state.pt
            if tmp_v2_ckpt_path.is_file():
                state_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
                os.replace(tmp_v2_ckpt_path, state_ckpt_path)
                active_resume = state_ckpt_path

            completed_steps = int(metrics["completed_steps"])
            if completed_steps < n_steps:
                del model
                model = None
                _cleanup_cuda()

        # Handle boundary resume where state ckpt already reached n_steps before
        # pretrain_{name}.json was written: run 0-step eval to reload (model, metrics).
        if model is None:
            model, metrics = train_compiler_v2(
                cfg,
                stream_name=stream_name,
                objective=objective,
                total_tokens=eff_total_tokens,
                batch_size=bs,
                lr=lr,
                device=device,
                dtype=compute_dtype,
                seed=seed,
                compile_model=False,
                verbose=False,
                eval_batches=1 if dry else 4,
                ckpt_dir=compiler_dir,
                ckpt_every=eff_ckpt_every,
                run_name=name,
                resume_path=active_resume,
                ckpt_dtype=None,
                stop_at_step=n_steps,
                probe_kwargs=p_kwargs,
            )
        assert model is not None

        # Final Stage-2 / Stage-3 circuit probe
        probe_mode = "mlm" if objective == "mlm" else "causal"
        probe = probe_stage2_stage3_circuits(
            model,
            device=device,
            seed=derive_seed(f"exp10b_probe::{name}"),
            mode=probe_mode,
            **p_kwargs,
        )
        print(
            f"[Exp10B probe:{name}] max_prev={probe['max_prev']:.3f} "
            f"min_P_max_ind={probe['min_P_max_ind']:.3f} "
            f"ov_delta={probe['ov_ablation_loss_delta']:.3f} "
            f"overwrite={probe['overwrite_acc']:.3f} "
            f"assoc={probe['assoc_query_acc']:.3f} "
            f"cut={probe['recommended_cut_layer']}",
            flush=True,
        )

        # Save compact bf16 final checkpoint
        bf16_sd = _cast_state_dict(model.state_dict(), torch.bfloat16)
        _atomic_save_pt(
            final_ckpt_path,
            {
                "name": name,
                "stream_name": stream_name,
                "objective": objective,
                "seed": seed,
                "cfg": asdict(cfg),
                "state_dict": bf16_sd,
            },
        )

        payload: dict[str, Any] = {
            "name": name,
            "stream_name": stream_name,
            "objective": objective,
            "seed": seed,
            "config": asdict(cfg),
            "metrics": metrics,
            "probe": probe,
            "max_prev": float(probe["max_prev"]),
            "min_P_max_ind": float(probe["min_P_max_ind"]),
            "best_head_min_P_ind": float(probe["best_head_min_P_ind"]),
            "ov_ablation_loss_delta": float(probe["ov_ablation_loss_delta"]),
            "overwrite_acc": float(probe["overwrite_acc"]),
            "assoc_query_acc": float(probe["assoc_query_acc"]),
            "recommended_cut_layer": int(probe["recommended_cut_layer"]),
            "ckpt_path": str(final_ckpt_path),
            "curve_path": str(curve_path),
            "wall_s": round(time.time() - t0_model, 2),
        }
        _atomic_write_json(json_path, _strip_tensors_for_json(payload))
        results[name] = payload

        # Clean up large optimizer state file once final checkpoint + JSON are safely written
        if state_ckpt_path.is_file():
            state_ckpt_path.unlink()

        del model
        _cleanup_cuda()

    return results


# ---------------------------------------------------------------------------
# Phase 2: Full-Depth Transfer Evaluation (Per-Model, Per-Task Atomic JSONs)
# ---------------------------------------------------------------------------

def _build_transfer_variants(models: Sequence[str]) -> list[str]:
    variants = list(models)
    if "ar_hybrid_compiler" in models:
        variants.append("ar_hybrid_row_shuffle")
    if "mlm_hybrid_compiler" in models:
        variants.append("mlm_hybrid_bidir")
    return variants


def run_phase_transfer(
    *,
    models: Sequence[str],
    out_dir: Path,
    ckpt_dir: Path,
    device: torch.device,
    compute_dtype: torch.dtype,
    dry: bool,
    resume: bool,
    t_start: float,
    max_minutes: float,
) -> dict[str, Any]:
    variants = _build_transfer_variants(models)
    steps = 8 if dry else 1500
    compiler_dir = out_dir / "compiler"
    compiler_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}

    for mname in variants:
        base_name, row_shuffle, causal_override = _resolve_base_and_slice_opts(mname)
        task_list = BIDIR_TRANSFER_TASKS if not causal_override else TRANSFER_TASKS
        results[mname] = {}

        pending_tasks: list[str] = []
        for tk in task_list:
            task_json = compiler_dir / f"transfer_{mname}_{tk}.json"
            adapter_ckpt = ckpt_dir / f"adapter_{mname}_{tk}.pt"
            if resume and _is_valid_json(task_json) and adapter_ckpt.is_file():
                results[mname][tk] = json.loads(task_json.read_text(encoding="utf-8"))
            else:
                pending_tasks.append(tk)

        if not pending_tasks:
            print(f"[Exp10B transfer:{mname}] skipping all tasks (resume)", flush=True)
            continue

        sl = _load_full_compiler_slice(mname, ckpt_dir, device, compute_dtype)
        try:
            for tk in pending_tasks:
                _check_watchdog(t_start, max_minutes, f"transfer:{mname}:{tk}")
                task_json = compiler_dir / f"transfer_{mname}_{tk}.json"
                adapter_ckpt = ckpt_dir / f"adapter_{mname}_{tk}.pt"

                print(
                    f"[Exp10B transfer:{mname}:{tk}] full-depth L0..{len(sl.layers) - 1} "
                    f"rs={row_shuffle} causal={causal_override}",
                    flush=True,
                )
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
                tr_cfg = _make_transfer_train_cfg(
                    tk,
                    steps=steps,
                    dry=dry,
                    save_ckpt_path=adapter_ckpt,
                    batch_size=64,
                    lr=1e-3,
                    seed=derive_seed(f"exp10b_tr::{mname}::{tk}"),
                )
                tr_out = train_transfer(
                    model, task_tr, tr_cfg, device=device, verbose=False, eval_task=task_ev
                )
                payload = {
                    "model_name": mname,
                    "base_model": base_name,
                    "task": tk,
                    "row_shuffle": row_shuffle,
                    "causal_override": causal_override,
                    "slice_start": 0,
                    "slice_end": len(sl.layers),
                    "final_eval": tr_out["final_eval"],
                    "ckpt_path": str(adapter_ckpt),
                }
                _atomic_write_json(task_json, _strip_tensors_for_json(payload))
                results[mname][tk] = payload

                del model
                _cleanup_cuda()
        finally:
            del sl
            _cleanup_cuda()

    return results


# ---------------------------------------------------------------------------
# Phase 3: Bidirectional Zero-Shot Ridge Stitching (Synth <-> Qwen2.5-7B / ProtGPT2)
# ---------------------------------------------------------------------------

def _ensure_pretrained_target_adapters(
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
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Train/ensure only ``pretrained`` target adapters (skips unused ``row_shuffle`` target training)."""
    spec = TARGET_BRAIN_SPECS[target_tag]
    stats_calib: tuple[torch.Tensor, torch.Tensor] | None = None
    if spec["use_input_stats"]:
        stats_calib = _load_or_calibrate_protgpt2_stats(cache_dir, device, compute_dtype, dry=dry)

    steps = 15 if dry else (3000 if target_tag == "protgpt2" else 2000)
    missing = [
        tk
        for tk in STITCH_TASKS
        if not (resume and (ckpt_dir / f"target_{target_tag}_{tk}_pretrained.pt").is_file())
    ]
    if not missing:
        return stats_calib

    _check_watchdog(t_start, max_minutes, f"stitch_train_{target_tag}_pretrained")
    print(f"[Exp10B stitch:{target_tag}:pretrained] training target adapters for {missing}", flush=True)
    bb = _load_target_backbone(target_tag, "pretrained", device=device, compute_dtype=compute_dtype, dry=dry)
    try:
        for tk in missing:
            ck_path = ckpt_dir / f"target_{target_tag}_{tk}_pretrained.pt"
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


def run_phase_stitch(
    *,
    models: Sequence[str],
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
    stitch_models = list(models)
    if "ar_hybrid_compiler" in models:
        stitch_models.append("ar_hybrid_row_shuffle")

    cal_len = 8 if dry else 16
    test_len = 16 if dry else 64
    n_cal = 8 if dry else 256
    n_test = 8 if dry else 256
    bs = 4 if dry else 32

    stitch_dir = out_dir / "stitch"
    stitch_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {}

    for target_tag, json_filename in STITCH_TARGETS:
        out_path = stitch_dir / json_filename
        if resume and _is_valid_json(out_path):
            print(f"[Exp10B stitch:{target_tag}] skipping (resume)", flush=True)
            summary[target_tag] = json.loads(out_path.read_text(encoding="utf-8"))
            continue

        _check_watchdog(t_start, max_minutes, f"stitch:{target_tag}")
        spec = TARGET_BRAIN_SPECS[target_tag]
        stats_calib = _ensure_pretrained_target_adapters(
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

        pairs: dict[str, Any] = {}
        bb_target = _load_target_backbone(
            target_tag, "pretrained", device=device, compute_dtype=compute_dtype, dry=dry
        )
        try:
            for tk in STITCH_TASKS:
                task_ev = _make_task(tk, dry=dry, for_train=False)
                t_ck = ckpt_dir / f"target_{target_tag}_{tk}_pretrained.pt"
                m_target = _load_saved_transfer_model(
                    bb_target,
                    task_ev.input_dim,
                    task_ev.output_dim,
                    t_ck,
                    calib_rms=float(spec["calib_rms"]),
                    pre_readout_rmsnorm=bool(spec["pre_readout_rmsnorm"]),
                    stats_calib=stats_calib,
                    loss_kind="mse",
                )
                if m_target is None:
                    raise FileNotFoundError(f"Missing target stitch checkpoint: {t_ck}")
                m_target = m_target.to(device).eval()

                try:
                    for sname in stitch_models:
                        _check_watchdog(t_start, max_minutes, f"stitch:{target_tag}:{sname}:{tk}")
                        sl_s = _load_full_compiler_slice(sname, ckpt_dir, device, compute_dtype)
                        s_ck = ckpt_dir / f"adapter_{sname}_{tk}.pt"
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

                        split_s = _resolve_dynamic_cut_layer(sname, out_dir, len(sl_s.layers))
                        try:
                            print(
                                f"[Exp10B stitch] {sname}(s={split_s}/{len(sl_s.layers)}) <-> "
                                f"{target_tag}(s={split_target}) [{tk}]",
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
                            pairs.setdefault(sname, {})[tk] = {
                                "split_synth": split_s,
                                "split_target": split_target,
                                "stitch": st_res,
                            }
                        finally:
                            del m_synth, sl_s
                            _cleanup_cuda()
                finally:
                    del m_target
                    _cleanup_cuda()
        finally:
            del bb_target
            _cleanup_cuda()
            if not dry and not no_evict:
                _maybe_evict(spec["repo_id"], target_tag, dry=dry, no_evict=no_evict)

        target_payload = {
            "target": target_tag,
            "repo_id": spec["repo_id"],
            "slice_bounds": list(spec["slice_bounds"]),
            "split_target": split_target,
            "cal_length": cal_len,
            "test_length": test_len,
            "pairs": pairs,
        }
        _atomic_write_json(out_path, _strip_tensors_for_json(target_payload))
        summary[target_tag] = target_payload

    return summary


# ---------------------------------------------------------------------------
# Phase 4: Closed-Loop Adaptive Robotics (CL-Arm2Link Only)
# ---------------------------------------------------------------------------

def run_phase_robotics(
    *,
    models: Sequence[str],
    out_dir: Path,
    ckpt_dir: Path,
    device: torch.device,
    compute_dtype: torch.dtype,
    dry: bool,
    resume: bool,
    t_start: float,
    max_minutes: float,
) -> dict[str, Any]:
    env = CLArm2LinkEnv(T=40, t_shock_min=15, t_shock_max=25) if dry else CLArm2LinkEnv()
    n_eval_eps = 8 if dry else 64
    n_rounds = 1 if dry else 4
    init_steps = 8 if dry else 1500
    dagger_steps = 4 if dry else 500
    batch_size = 4 if dry else 32
    n_rollout_eps = 8 if dry else 64
    eval_seed = 9901

    robotics_dir = out_dir / "robotics"
    robotics_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"baselines": {}, "models": {}}

    # Classical baselines on CL-Arm2Link
    base_path = robotics_dir / "arm2link_baselines.json"
    if resume and _is_valid_json(base_path):
        summary["baselines"] = json.loads(base_path.read_text(encoding="utf-8"))
    else:
        _check_watchdog(t_start, max_minutes, "robotics:baselines")
        print("[Exp10B robotics:baselines] evaluating classical CL-Arm2Link baselines", flush=True)
        ctrls = {
            "NominalPD": NominalPDController(),
            "OnlineRLS": OnlineRLSController(),
            "FF_RLS_0.92": ForgettingFactorRLSController(lam=0.92),
            "Oracle": OracleController(),
        }
        base_payload = {
            "env_name": "arm2link",
            "n_episodes": n_eval_eps,
            "eval_seed": eval_seed,
            "controllers": {
                cname: evaluate_closed_loop_controller(ctrl, env, n_episodes=n_eval_eps, seed=eval_seed)
                for cname, ctrl in ctrls.items()
            },
        }
        _atomic_write_json(base_path, _strip_tensors_for_json(base_payload))
        summary["baselines"] = base_payload

    # Filter robotics models to those whose base model was requested
    selected_set = set(models)
    active_rob_models = [
        mname
        for mname in ROBOTICS_MODELS
        if _resolve_base_and_slice_opts(mname)[0] in selected_set
    ]

    for mname in active_rob_models:
        json_path = robotics_dir / f"arm2link_{mname}.json"
        ck_path = ckpt_dir / f"robotics_arm2link_{mname}.pt"

        if resume and _is_valid_json(json_path):
            print(f"[Exp10B robotics:{mname}] skipping (resume)", flush=True)
            summary["models"][mname] = json.loads(json_path.read_text(encoding="utf-8"))
            continue

        _check_watchdog(t_start, max_minutes, f"robotics:{mname}")
        base_name, row_shuffle, _ = _resolve_base_and_slice_opts(mname)
        sl = _load_full_compiler_slice(mname, ckpt_dir, device, compute_dtype)
        try:
            model = LinearTransferModel(
                backbone=sl,
                input_dim=env.input_dim,
                output_dim=env.output_dim,
                stats_matcher=ScalarRMSMatcher(init_rms=1.0),
                init_seed=42,
                loss_kind="mse",
                pre_readout_rmsnorm=True,
            ).to(device)
            try:
                if resume and ck_path.is_file():
                    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
                    model.load_trainable_state_dict(ck["trainable_state_dict"])
                    train_log = ck.get("train_log", {})
                else:
                    print(f"[Exp10B robotics:{mname}] DAgger training on CL-Arm2Link", flush=True)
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
                        seed=derive_seed(f"exp10b_rob::{mname}"),
                        verbose=not dry,
                    )
                    _atomic_save_pt(
                        ck_path,
                        {
                            "env_name": "arm2link",
                            "model_name": mname,
                            "base_model": base_name,
                            "row_shuffle": row_shuffle,
                            "trainable_state_dict": {
                                k: v.detach().cpu() for k, v in model.trainable_state_dict().items()
                            },
                            "train_log": train_log,
                        },
                    )

                wrapper = FrozenControllerWrapper(model, env, device=device, context_len=32)
                eval_metrics = evaluate_closed_loop_controller(
                    wrapper, env, n_episodes=n_eval_eps, seed=eval_seed
                )
                payload = {
                    "env_name": "arm2link",
                    "model_name": mname,
                    "base_model": base_name,
                    "row_shuffle": row_shuffle,
                    "slice_start": 0,
                    "slice_end": len(sl.layers),
                    "n_episodes": n_eval_eps,
                    "eval_seed": eval_seed,
                    "train_log": train_log,
                    "metrics": eval_metrics,
                    "ckpt_path": str(ck_path),
                }
                _atomic_write_json(json_path, _strip_tensors_for_json(payload))
                summary["models"][mname] = payload
            finally:
                del model
                _cleanup_cuda()
        finally:
            del sl
            _cleanup_cuda()

    return summary


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Experiment 10B: Universal Compiler Stage-2/3 (Zero-Language Intelligence)"
    )
    p.add_argument(
        "--out-dir",
        type=str,
        default="studies/borrowed_geometry/results/exp10b",
        help="Output directory for JSONs, curves, and checkpoints.",
    )
    p.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Torch device ('cuda' or 'cpu').",
    )
    p.add_argument(
        "--dtype",
        type=str,
        default="bfloat16",
        choices=("bfloat16", "float32"),
        help="Compute dtype ('bfloat16' or 'float32').",
    )
    p.add_argument(
        "--total-tokens",
        type=int,
        default=60_000_000,
        help="Total pretraining tokens per compiler model (default: 60_000_000).",
    )
    p.add_argument(
        "--ckpt-every",
        type=int,
        default=300,
        help="Steps between atomic mid-training checkpoints and live JSONL curve points.",
    )
    p.add_argument(
        "--lr",
        type=float,
        default=1e-3,
        help="Peak learning rate for compiler pretraining (default: 1e-3).",
    )
    p.add_argument(
        "--phases",
        type=str,
        default=",".join(ALL_PHASES),
        help="Comma-separated subset of pretrain,transfer,stitch,robotics.",
    )
    p.add_argument(
        "--models",
        type=str,
        default=",".join(ALL_MODELS),
        help="Comma-separated subset of compiler model names.",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="Skip completed atomic JSONs/ckpts and resume mid-training from state ckpts.",
    )
    p.add_argument(
        "--dry",
        action="store_true",
        help="Tiny 2-layer CPU smoke mode (2 steps, small batch/eval, <20s on CPU).",
    )
    p.add_argument(
        "--max-minutes",
        type=float,
        default=180.0,
        help="Graceful wall-clock stop in minutes before Colab reclaim (<=0 disables).",
    )
    p.add_argument(
        "--no-evict",
        action="store_true",
        help="Disable HF model cache eviction after each stitch target.",
    )
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    t_start = time.time()

    phases = _parse_csv_subset(args.phases, ALL_PHASES, "--phases")
    models = _parse_csv_subset(args.models, ALL_MODELS, "--models")

    device = torch.device(args.device)
    compute_dtype = DTYPE_MAP[args.dtype]

    out_dir = Path(args.out_dir)
    ckpt_dir = out_dir / "ckpts"
    cache_dir = out_dir / "cache"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {
        "phases_requested": phases,
        "models_requested": models,
        "dry": bool(args.dry),
        "device": str(device),
        "dtype": str(compute_dtype),
        "completed_phases": [],
        "status": "running",
        "results": {},
    }

    try:
        if "pretrain" in phases:
            summary["results"]["pretrain"] = run_phase_pretrain(
                models=models,
                out_dir=out_dir,
                ckpt_dir=ckpt_dir,
                device=device,
                compute_dtype=compute_dtype,
                total_tokens=args.total_tokens,
                ckpt_every=args.ckpt_every,
                lr=args.lr,
                dry=args.dry,
                resume=args.resume,
                t_start=t_start,
                max_minutes=args.max_minutes,
            )
            summary["completed_phases"].append("pretrain")

        if "transfer" in phases:
            summary["results"]["transfer"] = run_phase_transfer(
                models=models,
                out_dir=out_dir,
                ckpt_dir=ckpt_dir,
                device=device,
                compute_dtype=compute_dtype,
                dry=args.dry,
                resume=args.resume,
                t_start=t_start,
                max_minutes=args.max_minutes,
            )
            summary["completed_phases"].append("transfer")

        if "stitch" in phases:
            summary["results"]["stitch"] = run_phase_stitch(
                models=models,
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
            summary["completed_phases"].append("stitch")

        if "robotics" in phases:
            summary["results"]["robotics"] = run_phase_robotics(
                models=models,
                out_dir=out_dir,
                ckpt_dir=ckpt_dir,
                device=device,
                compute_dtype=compute_dtype,
                dry=args.dry,
                resume=args.resume,
                t_start=t_start,
                max_minutes=args.max_minutes,
            )
            summary["completed_phases"].append("robotics")

        summary["status"] = "completed"
    except _WatchdogExceeded as exc:
        summary["status"] = "watchdog_exceeded"
        summary["error"] = str(exc)
        print(f"[Exp10B Watchdog] {exc}", flush=True)
    finally:
        summary["elapsed_sec"] = round(time.time() - t_start, 2)
        _atomic_write_json(out_dir / "summary.json", _strip_tensors_for_json(summary))
        _cleanup_cuda()

    return 0 if summary["status"] == "completed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
