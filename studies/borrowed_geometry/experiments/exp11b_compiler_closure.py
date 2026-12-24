"""Experiment 11B Master Runner: Closing the Universal Compiler
(Unlocking C1a Without Language + Causal Head Knockout).

Interrupt-safe, phase-resumable runner designed for a single free Google Colab Ultra
L4 (24GB) or A100 (80GB) GPU (``--resume``, atomic ``--ckpt-every 300``, $0 cash):

  - ``pretrain`` : Trains up to 5 strictly domain-alien ``TinyCompilerLM`` models via
                   ``train_compiler_v3``:
                     * ``ar_noisy_majority``  (d=512, 25.3M, 60M tok, lr=1e-3)
                     * ``ar_multi_key_vote``  (d=512, 25.3M, 60M tok, lr=1e-3)
                     * ``ar_assoc_d1024``     (d=1024, 101.2M, 120M tok, lr=5e-4)
                     * ``ar_assoc_d512``      (d=512, 25.3M, 60M tok, lr=1e-3)
                     * ``ar_iid_d1024``       (d=1024, 101.2M, 20M tok, lr=5e-4)
                   Saves live JSONL phase-transition curves (``compiler/curve_{name}.jsonl``),
                   atomic step checkpoints (``ckpts/compiler_{name}_state.pt``), final
                   ``compiler/pretrain_{name}.json`` (with BOTH ``probe_stage2_stage3_circuits``
                   and ``probe_noisy_aggregation``), and compact bf16 checkpoints
                   (``ckpts/compiler_{name}.pt``).
  - ``transfer`` : Evaluates full-depth ``make_full_compiler_slice(model)`` (``start=0, end=8``,
                   never amputating L0) on ``{c1a, c2, p2, l4b}`` (``L in {16, 32, 64}``) for
                   all trained models plus ``ar_multi_key_vote_row_shuffle`` and
                   ``ar_assoc_d1024_row_shuffle`` (width-matched d=1024 null control), saving
                   per-(model, task) atomic JSONs (``compiler/transfer_{mname}_{tk}.json``) and
                   adapter checkpoints (``ckpts/adapter_{mname}_{tk}.pt``).
  - ``ablation`` : Causal head knockout (``run_causal_head_knockout_on_task``,
                   ``top_ks=(1, 2, 4)``, ``n_random_draws=5``) on continuous ``C2`` & ``C1a``
                   for ``ar_assoc_d512`` (C2), ``ar_assoc_d1024`` (C2),
                   ``ar_noisy_majority`` (C1a, C2), and ``ar_multi_key_vote`` (C1a, C2),
                   saving ``ablation/causal_head_knockout.json``.
  - ``stitch``   : 3-way zero-MLP crystal closure — bidirectional zero-shot Ridge stitching
                   on ``c1a`` & ``c2`` (with all 3 mandatory controls: ``bypass_first_half``,
                   ``bypass_second_half``, ``episode_shuffled``) between our synthetic
                   compilers and:
                     * ``Qwen/Qwen2.5-7B`` (``L10..17``, ``zero_mlp=True`` Attn-Only crystal)
                     * ``nferruz/ProtGPT2`` (``L12..19``, ``pretrained``)
                   Saves ``stitch/exp11b_to_qwen7b_attn_only.json`` and
                   ``stitch/exp11b_to_protgpt2.json``, evicting HF caches after each target.
  - ``robotics`` : Closed-loop ``CL-Arm2Link`` closure (``CLArm2LinkEnv`` +
                   ``train_closed_loop_dagger``) on ``ar_assoc_d512``, ``ar_multi_key_vote``,
                   ``ar_noisy_majority``, and ``ar_multi_key_vote_row_shuffle``, saving
                   per-model atomic JSONs (``robotics/arm2link_{name}.json``).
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
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

from studies.borrowed_geometry.experiments.exp7_borrowed_physics import (
    PROTEIN_CALIBRATION_SEQS,
    _tokenize_calibration_texts,
)
from studies.borrowed_geometry.experiments.exp8_rosetta_triangle import (
    _WatchdogExceeded,
    _check_watchdog,
    _cleanup_cuda,
    _is_valid_json,
    _load_bin_only_slice,
    _maybe_evict,
    _strip_tensors_for_json,
)
from studies.borrowed_geometry.experiments.exp9_compiler_robotics import (
    DTYPE_MAP,
    _atomic_save_pt,
    _load_compiler_lm,
    _load_saved_transfer_model,
    _make_task,
    _make_transfer_train_cfg,
    _task_loss_kind,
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
)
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
from studies.borrowed_geometry.lib.exp10_compiler import _cast_state_dict
from studies.borrowed_geometry.lib.exp11_compiler import (
    d1024_exp11_config,
    default_exp10_config,
    default_lr_for_config,
    make_full_compiler_slice,
    probe_noisy_aggregation,
    probe_stage2_stage3_circuits,
    run_causal_head_knockout_on_task,
    train_compiler_v3,
)
from studies.borrowed_geometry.lib.geometry import evaluate_zero_shot_stitch
from studies.borrowed_geometry.lib.tasks import derive_seed
from studies.borrowed_geometry.lib.transfer import LinearTransferModel, train_transfer
from studies.borrowed_geometry.run_exp1 import _atomic_write_json

ALL_PHASES: tuple[str, ...] = ("pretrain", "transfer", "ablation", "stitch", "robotics")

# (model_name, stream_name, objective, width_tier, seed)
MODEL_SPECS: tuple[tuple[str, str, str, str, int], ...] = (
    ("ar_noisy_majority", "noisy_majority", "causal", "d512", 11101),
    ("ar_multi_key_vote", "multi_key_vote", "causal", "d512", 11102),
    ("ar_assoc_d1024", "assoc_recall", "causal", "d1024", 11103),
    ("ar_assoc_d512", "assoc_recall", "causal", "d512", 11104),
    ("ar_iid_d1024", "uniform_iid", "causal", "d1024", 11105),
)
MODEL_SPECS_MAP: dict[str, tuple[str, str, str, int]] = {
    name: (stream, obj, width, seed) for name, stream, obj, width, seed in MODEL_SPECS
}
ALL_MODELS: tuple[str, ...] = tuple(name for name, _, _, _, _ in MODEL_SPECS)

IID_D1024_DEFAULT_TOKENS: int = 20_000_000

TRANSFER_TASKS: tuple[str, ...] = ("c1a", "c2", "p2", "l4b")

# (model_name, tasks) for Phase 3 Causal Head Knockout
ABLATION_TARGETS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("ar_assoc_d512", ("c2",)),
    ("ar_assoc_d1024", ("c2",)),
    ("ar_noisy_majority", ("c1a", "c2")),
    ("ar_multi_key_vote", ("c1a", "c2")),
)

STITCH_TASKS: tuple[str, ...] = ("c1a", "c2")

EXP11B_TARGET_SPECS: dict[str, dict[str, Any]] = {
    "qwen7b_attn_only": {
        "tag": "qwen7b_attn_only",
        "display_name": "Qwen2.5-7B (L10..17, Attn-Only)",
        "repo_id": "Qwen/Qwen2.5-7B",
        "slice_bounds": (10, 17),  # 8 layers inclusive
        "split": 4,
        "calib_rms": 1.212,
        "pre_readout_rmsnorm": False,
        "use_bin_only": False,
        "use_input_stats": False,
        "zero_mlp": True,
        "json_filename": "exp11b_to_qwen7b_attn_only.json",
    },
    "protgpt2": {
        "tag": "protgpt2",
        "display_name": "ProtGPT2 (L12..19)",
        "repo_id": "nferruz/ProtGPT2",
        "slice_bounds": (12, 19),  # 8 layers inclusive
        "split": 4,
        "calib_rms": 1.0,
        "pre_readout_rmsnorm": True,
        "use_bin_only": True,
        "use_input_stats": True,
        "zero_mlp": False,
        "json_filename": "exp11b_to_protgpt2.json",
    },
}
STITCH_TARGET_ORDER: tuple[str, ...] = ("qwen7b_attn_only", "protgpt2")

ROBOTICS_MODELS: tuple[str, ...] = (
    "ar_assoc_d512",
    "ar_multi_key_vote",
    "ar_noisy_majority",
    "ar_multi_key_vote_row_shuffle",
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
    seen: set[str] = set()
    out: list[str] = []
    for x in items:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def _compiler_cfg_for_width(width_tier: str, dry: bool) -> CompilerConfig:
    if width_tier == "d512":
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
    if width_tier == "d1024":
        if dry:
            return CompilerConfig(
                n_layers=2,
                hidden_size=48,
                n_heads=6,
                head_dim=8,
                ffn_size=96,
                vocab_size=64,
                max_seq_len=32,
            )
        return d1024_exp11_config()
    raise ValueError(f"Unknown width_tier={width_tier!r}; expected 'd512' or 'd1024'")


def _lr_for_width(width_tier: str) -> float:
    if width_tier == "d512":
        return default_lr_for_config(default_exp10_config())  # 1e-3
    if width_tier == "d1024":
        return default_lr_for_config(d1024_exp11_config())  # 5e-4
    raise ValueError(f"Unknown width_tier={width_tier!r}")


def _batch_size_for_width(width_tier: str, dry: bool) -> int:
    if dry:
        return 4
    # Keep 101M d=1024 activations + AdamW states comfortably within 24GB L4 VRAM
    return 64 if width_tier == "d1024" else 128


def _tokens_for_model(
    name: str,
    width_tier: str,
    *,
    tokens_d512: int,
    tokens_d1024: int,
    dry: bool,
    bs: int,
    seq_len: int,
) -> int:
    if dry:
        return 2 * bs * seq_len
    if name == "ar_iid_d1024":
        return min(IID_D1024_DEFAULT_TOKENS, int(tokens_d1024))
    return int(tokens_d1024) if width_tier == "d1024" else int(tokens_d512)


def _probe_kwargs(dry: bool) -> dict[str, Any]:
    if dry:
        return {"repeat_lens": (5, 7, 11), "batch_size": 4}
    return {"repeat_lens": (17, 31, 47), "batch_size": 16}


def _agg_probe_kwargs(dry: bool, seq_len: int) -> dict[str, Any]:
    if dry:
        return {"batch_size": 4, "seq_len": seq_len}
    return {"batch_size": 16, "seq_len": min(256, seq_len)}


def _resolve_base_and_slice_opts(mname: str) -> tuple[str, bool, bool]:
    """Return ``(base_model_name, row_shuffle, causal_override)`` for a transfer/robotics variant."""
    if mname.endswith("_row_shuffle"):
        return mname[: -len("_row_shuffle")], True, True
    return mname, False, True


def _load_full_compiler_slice(
    mname: str,
    ckpt_dir: Path,
    device: torch.device,
    compute_dtype: torch.dtype,
) -> FrozenCompilerSlice:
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
# Phase 1: Pretrain (train_compiler_v3 with Chunked Atomic Resume)
# ---------------------------------------------------------------------------

def run_phase_pretrain(
    *,
    models: Sequence[str],
    out_dir: Path,
    ckpt_dir: Path,
    device: torch.device,
    compute_dtype: torch.dtype,
    tokens_d512: int,
    tokens_d1024: int,
    ckpt_every: int,
    dry: bool,
    resume: bool,
    t_start: float,
    max_minutes: float,
) -> dict[str, Any]:
    compiler_dir = out_dir / "compiler"
    compiler_dir.mkdir(parents=True, exist_ok=True)
    p_kwargs = _probe_kwargs(dry)
    results: dict[str, Any] = {}

    for name in models:
        stream_name, objective, width_tier, seed = MODEL_SPECS_MAP[name]
        cfg = _compiler_cfg_for_width(width_tier, dry=dry)
        lr = _lr_for_width(width_tier)
        bs = _batch_size_for_width(width_tier, dry=dry)
        T = cfg.max_seq_len
        eff_total_tokens = _tokens_for_model(
            name,
            width_tier,
            tokens_d512=tokens_d512,
            tokens_d1024=tokens_d1024,
            dry=dry,
            bs=bs,
            seq_len=T,
        )
        eff_ckpt_every = 1 if dry else max(1, int(ckpt_every))
        a_kwargs = _agg_probe_kwargs(dry, T)

        tokens_per_step = bs * T
        n_steps = max(1, math.ceil(eff_total_tokens / tokens_per_step))

        final_ckpt_path = ckpt_dir / f"compiler_{name}.pt"
        state_ckpt_path = ckpt_dir / f"compiler_{name}_state.pt"
        tmp_v3_ckpt_path = compiler_dir / f"ckpt_{name}.pt"
        curve_path = compiler_dir / f"curve_{name}.jsonl"
        json_path = compiler_dir / f"pretrain_{name}.json"

        if resume and final_ckpt_path.is_file() and _is_valid_json(json_path):
            print(f"[Exp11B pretrain:{name}] skipping (resume)", flush=True)
            results[name] = json.loads(json_path.read_text(encoding="utf-8"))
            continue

        active_resume: Path | None = None
        completed_steps = 0
        if resume:
            if state_ckpt_path.is_file():
                active_resume = state_ckpt_path
            elif tmp_v3_ckpt_path.is_file():
                active_resume = tmp_v3_ckpt_path
            if active_resume is not None:
                ckpt_meta = torch.load(active_resume, map_location="cpu", weights_only=False)
                completed_steps = int(ckpt_meta.get("step", 0))
                del ckpt_meta
                print(
                    f"[Exp11B pretrain:{name}] resuming mid-training from step {completed_steps}/{n_steps} "
                    f"({active_resume})",
                    flush=True,
                )
        else:
            if state_ckpt_path.is_file():
                state_ckpt_path.unlink()
            if tmp_v3_ckpt_path.is_file():
                tmp_v3_ckpt_path.unlink()

        print(
            f"[Exp11B pretrain:{name}] stream={stream_name} width={width_tier} d={cfg.hidden_size} "
            f"lr={lr:.1e} bs={bs} T={T} tokens={eff_total_tokens} n_steps={n_steps} "
            f"ckpt_every={eff_ckpt_every} dtype={compute_dtype}",
            flush=True,
        )

        t0_model = time.time()
        model = None
        metrics: dict[str, Any] = {}

        while completed_steps < n_steps:
            _check_watchdog(t_start, max_minutes, f"pretrain:{name}:step_{completed_steps}")
            next_stop = min(n_steps, completed_steps + eff_ckpt_every)

            model, metrics = train_compiler_v3(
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
                agg_probe_kwargs=a_kwargs,
            )

            if tmp_v3_ckpt_path.is_file():
                state_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
                os.replace(tmp_v3_ckpt_path, state_ckpt_path)
                active_resume = state_ckpt_path

            completed_steps = int(metrics["completed_steps"])
            if completed_steps < n_steps:
                del model
                model = None
                _cleanup_cuda()

        # Boundary resume: state ckpt already reached n_steps before pretrain JSON was written
        if model is None:
            model, metrics = train_compiler_v3(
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
                agg_probe_kwargs=a_kwargs,
            )
        assert model is not None

        probe_mode = "mlm" if objective == "mlm" else "causal"
        probe = probe_stage2_stage3_circuits(
            model,
            device=device,
            seed=derive_seed(f"exp11b_probe::{name}"),
            mode=probe_mode,
            **p_kwargs,
        )
        agg_probe = probe_noisy_aggregation(
            model,
            device=device,
            seed=derive_seed(f"exp11b_agg_probe::{name}"),
            mode=probe_mode,
            **a_kwargs,
        )
        print(
            f"[Exp11B probe:{name}] max_prev={probe['max_prev']:.3f} "
            f"min_P_max_ind={probe['min_P_max_ind']:.3f} "
            f"assoc={probe['assoc_query_acc']:.3f} "
            f"nm_acc={agg_probe['noisy_majority_acc']:.3f} "
            f"mkv_acc={agg_probe['multi_key_vote_acc']:.3f} "
            f"agg_ent={agg_probe['mean_prior_occ_attn_entropy']:.3f} "
            f"cut={probe['recommended_cut_layer']}",
            flush=True,
        )

        # Compact bfloat16 final checkpoint
        bf16_sd = _cast_state_dict(model.state_dict(), torch.bfloat16)
        _atomic_save_pt(
            final_ckpt_path,
            {
                "name": name,
                "stream_name": stream_name,
                "objective": objective,
                "width_tier": width_tier,
                "seed": seed,
                "cfg": asdict(cfg),
                "state_dict": bf16_sd,
            },
        )

        payload: dict[str, Any] = {
            "name": name,
            "stream_name": stream_name,
            "objective": objective,
            "width_tier": width_tier,
            "seed": seed,
            "config": asdict(cfg),
            "metrics": metrics,
            "probe": probe,
            "agg_probe": agg_probe,
            "max_prev": float(probe["max_prev"]),
            "min_P_max_ind": float(probe["min_P_max_ind"]),
            "best_head_min_P_ind": float(probe["best_head_min_P_ind"]),
            "ov_ablation_loss_delta": float(probe["ov_ablation_loss_delta"]),
            "overwrite_acc": float(probe["overwrite_acc"]),
            "assoc_query_acc": float(probe["assoc_query_acc"]),
            "recommended_cut_layer": int(probe["recommended_cut_layer"]),
            "noisy_majority_acc": float(agg_probe["noisy_majority_acc"]),
            "multi_key_vote_acc": float(agg_probe["multi_key_vote_acc"]),
            "mean_prior_occ_attn_entropy": float(agg_probe["mean_prior_occ_attn_entropy"]),
            "mean_prior_occ_attn_norm_entropy": float(agg_probe["mean_prior_occ_attn_norm_entropy"]),
            "ckpt_path": str(final_ckpt_path),
            "curve_path": str(curve_path),
            "wall_s": round(time.time() - t0_model, 2),
        }
        _atomic_write_json(json_path, _strip_tensors_for_json(payload))
        results[name] = payload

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
    if "ar_multi_key_vote" in models:
        variants.append("ar_multi_key_vote_row_shuffle")
    if "ar_assoc_d1024" in models:
        variants.append("ar_assoc_d1024_row_shuffle")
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
        results[mname] = {}

        pending_tasks: list[str] = []
        for tk in TRANSFER_TASKS:
            task_json = compiler_dir / f"transfer_{mname}_{tk}.json"
            adapter_ckpt = ckpt_dir / f"adapter_{mname}_{tk}.pt"
            if resume and _is_valid_json(task_json) and adapter_ckpt.is_file():
                results[mname][tk] = json.loads(task_json.read_text(encoding="utf-8"))
            else:
                pending_tasks.append(tk)

        if not pending_tasks:
            print(f"[Exp11B transfer:{mname}] skipping all tasks (resume)", flush=True)
            continue

        sl = _load_full_compiler_slice(mname, ckpt_dir, device, compute_dtype)
        try:
            for tk in pending_tasks:
                _check_watchdog(t_start, max_minutes, f"transfer:{mname}:{tk}")
                task_json = compiler_dir / f"transfer_{mname}_{tk}.json"
                adapter_ckpt = ckpt_dir / f"adapter_{mname}_{tk}.pt"

                print(
                    f"[Exp11B transfer:{mname}:{tk}] full-depth L0..{len(sl.layers) - 1} "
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
                    seed=derive_seed(f"exp11b_tr::{mname}::{tk}"),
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
# Phase 3: Causal Head Knockout on Continuous C2 & C1a
# ---------------------------------------------------------------------------

def run_phase_ablation(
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
    ablation_dir = out_dir / "ablation"
    ablation_dir.mkdir(parents=True, exist_ok=True)
    out_path = ablation_dir / "causal_head_knockout.json"

    selected_set = set(models)
    active_targets = [
        (mname, tasks) for mname, tasks in ABLATION_TARGETS if mname in selected_set
    ]

    existing_entries: dict[str, dict[str, Any]] = {}
    if resume and _is_valid_json(out_path):
        existing_data = json.loads(out_path.read_text(encoding="utf-8"))
        existing_entries = dict(existing_data.get("entries", {}))
        all_done = all(
            (mname in existing_entries and all(tk in existing_entries[mname] for tk in tasks))
            for mname, tasks in active_targets
        )
        if all_done:
            print("[Exp11B ablation] skipping (resume)", flush=True)
            return existing_data

    eval_len = 8 if dry else 64
    n_eval_batches = 2 if dry else 8
    eval_bs = 4 if dry else 32
    top_ks: tuple[int, ...] = (1, 2, 4)
    n_random_draws = 5
    p_kwargs = _probe_kwargs(dry)

    # Pre-sample shared deterministic eval batches per task (same batches across models)
    needed_tasks = sorted({tk for _, tasks in active_targets for tk in tasks})
    task_eval_batches: dict[str, list[Any]] = {}
    task_dims: dict[str, tuple[int, int]] = {}
    for tk in needed_tasks:
        task_ev = _make_task(tk, dry=dry, for_train=False)
        task_dims[tk] = (task_ev.input_dim, task_ev.output_dim)
        task_eval_batches[tk] = [
            task_ev.sample(
                batch_size=eval_bs,
                length=eval_len,
                seed=derive_seed(f"exp11b_ablation_eval::{tk}::{eval_len}::{bi}"),
            )
            for bi in range(n_eval_batches)
        ]

    entries: dict[str, dict[str, Any]] = {k: dict(v) for k, v in existing_entries.items()}

    def _build_ablation_payload() -> dict[str, Any]:
        return {
            "eval_length": eval_len,
            "n_eval_batches": n_eval_batches,
            "eval_batch_size": eval_bs,
            "top_ks": list(top_ks),
            "n_random_draws": n_random_draws,
            "rank_by": "induction",
            "entries": entries,
        }

    for mname, tasks in active_targets:
        entries.setdefault(mname, {})
        pending_tasks = [tk for tk in tasks if not (resume and tk in entries[mname])]
        if not pending_tasks:
            continue

        ckpt_path = ckpt_dir / f"compiler_{mname}.pt"
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Missing pretrained compiler checkpoint for ablation: {ckpt_path}")

        source_lm = _load_compiler_lm(ckpt_path, device=device)
        sl = make_full_compiler_slice(
            source_lm,
            row_shuffle=False,
            shuffle_seed=42,
            compute_dtype=compute_dtype,
            causal_override=True,
        ).to(device).eval()

        try:
            for tk in pending_tasks:
                _check_watchdog(t_start, max_minutes, f"ablation:{mname}:{tk}")
                adapter_ckpt = ckpt_dir / f"adapter_{mname}_{tk}.pt"
                in_dim, out_dim = task_dims[tk]
                transfer_model = _load_saved_transfer_model(
                    sl,
                    in_dim,
                    out_dim,
                    adapter_ckpt,
                    calib_rms=1.0,
                    pre_readout_rmsnorm=True,
                    loss_kind=_task_loss_kind(tk),
                )
                if transfer_model is None:
                    raise FileNotFoundError(
                        f"Missing transfer adapter checkpoint for ablation: {adapter_ckpt}"
                    )
                transfer_model = transfer_model.to(device).eval()

                try:
                    print(
                        f"[Exp11B ablation:{mname}:{tk}] top_ks={top_ks} "
                        f"n_random_draws={n_random_draws} L={eval_len}",
                        flush=True,
                    )
                    ko_res = run_causal_head_knockout_on_task(
                        transfer_model,
                        task_eval_batches[tk],
                        source_lm=source_lm,
                        rank_by="induction",
                        top_ks=top_ks,
                        n_random_draws=n_random_draws,
                        seed=derive_seed(f"exp11b_ko::{mname}::{tk}"),
                        probe_kwargs=p_kwargs,
                    )
                    entries[mname][tk] = ko_res
                    _atomic_write_json(out_path, _strip_tensors_for_json(_build_ablation_payload()))
                finally:
                    del transfer_model
                    _cleanup_cuda()
        finally:
            del sl, source_lm
            _cleanup_cuda()

    payload = _build_ablation_payload()
    _atomic_write_json(out_path, _strip_tensors_for_json(payload))
    return payload


# ---------------------------------------------------------------------------
# Phase 4: 3-Way Zero-MLP Crystal Closure (Bidirectional Zero-Shot Stitching)
# ---------------------------------------------------------------------------

def _load_or_calibrate_protgpt2_stats_at_layer(
    cache_dir: Path,
    layer_idx: int,
    device: torch.device,
    compute_dtype: torch.dtype,
    dry: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    calib_path = cache_dir / f"protgpt2_calib_L{layer_idx}.pt"
    if calib_path.is_file():
        d = torch.load(calib_path, map_location="cpu", weights_only=False)
        return d["mean_ref"], d["std_ref"]

    if dry:
        h = _compiler_cfg_for_width("d512", dry=True).hidden_size
        mean_ref = torch.zeros(h, dtype=torch.float32)
        std_ref = torch.ones(h, dtype=torch.float32)
        _atomic_save_pt(calib_path, {"mean_ref": mean_ref, "std_ref": std_ref})
        return mean_ref, std_ref

    repo_id = EXP11B_TARGET_SPECS["protgpt2"]["repo_id"]
    tok = AutoTokenizer.from_pretrained(repo_id)
    hf_model = AutoModel.from_pretrained(repo_id, dtype=compute_dtype).to(device).eval()
    try:
        calib_ids = _tokenize_calibration_texts(tok, PROTEIN_CALIBRATION_SEQS, max_len=128)
        mean_ref, std_ref = calibrate_layer_stats(
            hf_model=hf_model,
            input_ids_list=calib_ids,
            layer_idx=layer_idx,
            device=device,
            skip_bos=True,
        )
    finally:
        del hf_model
        _cleanup_cuda()

    _atomic_save_pt(calib_path, {"mean_ref": mean_ref.cpu(), "std_ref": std_ref.cpu()})
    return mean_ref.cpu(), std_ref.cpu()


def _load_exp11b_target_backbone(
    target_tag: str,
    *,
    device: torch.device,
    compute_dtype: torch.dtype,
    dry: bool,
) -> nn.Module:
    if dry:
        seed_map = {"qwen7b_attn_only": 11701, "protgpt2": 11702}
        cfg = _compiler_cfg_for_width("d512", dry=True)
        lm = TinyCompilerLM(cfg, init_seed=seed_map.get(target_tag, 11799))
        return make_full_compiler_slice(
            lm,
            row_shuffle=False,
            shuffle_seed=42,
            compute_dtype=compute_dtype,
            causal_override=True,
        ).to(device).eval()

    spec = EXP11B_TARGET_SPECS[target_tag]
    lo, hi = tuple(spec["slice_bounds"])
    if spec["use_bin_only"]:
        return _load_bin_only_slice(
            spec["repo_id"],
            start=lo,
            end=hi,
            compute_dtype=compute_dtype,
            mode="pretrained",
            device=device,
            shuffle_seed=42,
        )

    return FrozenHFSlice.from_pretrained_selective(
        spec["repo_id"],
        start=lo,
        end=hi,
        compute_dtype=compute_dtype,
        mode="pretrained",
        shuffle_seed=42,
        grad_checkpointing=False,
        device=device,
        zero_mlp=bool(spec["zero_mlp"]),
    )


def _build_exp11b_target_transfer_model(
    target_tag: str,
    backbone: nn.Module,
    input_dim: int,
    output_dim: int,
    *,
    loss_kind: str = "mse",
    stats_calib: tuple[torch.Tensor, torch.Tensor] | None = None,
    init_seed: int = 42,
) -> LinearTransferModel:
    spec = EXP11B_TARGET_SPECS[target_tag]
    if spec["use_input_stats"]:
        if stats_calib is None:
            raise ValueError(f"{target_tag} requires stats_calib for InputStatsMatcher")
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


def _ensure_exp11b_target_adapters(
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
    spec = EXP11B_TARGET_SPECS[target_tag]
    stats_calib: tuple[torch.Tensor, torch.Tensor] | None = None
    if spec["use_input_stats"]:
        lo = int(spec["slice_bounds"][0])
        stats_calib = _load_or_calibrate_protgpt2_stats_at_layer(
            cache_dir, lo, device, compute_dtype, dry=dry
        )

    steps = 10 if dry else (3000 if target_tag == "protgpt2" else 2000)
    missing = [
        tk
        for tk in STITCH_TASKS
        if not (resume and (ckpt_dir / f"target_{target_tag}_{tk}_pretrained.pt").is_file())
    ]
    if not missing:
        return stats_calib

    _check_watchdog(t_start, max_minutes, f"stitch_train_{target_tag}")
    print(f"[Exp11B stitch:{target_tag}] training target adapters for {missing}", flush=True)
    bb = _load_exp11b_target_backbone(
        target_tag, device=device, compute_dtype=compute_dtype, dry=dry
    )
    try:
        for tk in missing:
            ck_path = ckpt_dir / f"target_{target_tag}_{tk}_pretrained.pt"
            task_tr = _make_task(tk, dry=dry, for_train=True)
            task_ev = _make_task(tk, dry=dry, for_train=False)
            model = _build_exp11b_target_transfer_model(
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

    cal_len = 8 if dry else 16
    test_len = 16 if dry else 64
    n_cal = 8 if dry else 256
    n_test = 8 if dry else 256
    bs = 4 if dry else 32

    stitch_dir = out_dir / "stitch"
    stitch_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {}

    for target_tag in STITCH_TARGET_ORDER:
        spec = EXP11B_TARGET_SPECS[target_tag]
        out_path = stitch_dir / spec["json_filename"]
        existing_pairs: dict[str, dict[str, Any]] = {}
        if resume and _is_valid_json(out_path):
            existing_data = json.loads(out_path.read_text(encoding="utf-8"))
            existing_pairs = {
                k: dict(v) for k, v in existing_data.get("pairs", {}).items() if isinstance(v, dict)
            }
            all_done = all(
                (sname in existing_pairs and all(tk in existing_pairs[sname] for tk in STITCH_TASKS))
                for sname in stitch_models
            )
            if all_done:
                print(f"[Exp11B stitch:{target_tag}] skipping (resume)", flush=True)
                summary[target_tag] = existing_data
                continue

        _check_watchdog(t_start, max_minutes, f"stitch:{target_tag}")
        stats_calib = _ensure_exp11b_target_adapters(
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

        pairs: dict[str, Any] = existing_pairs

        def _build_target_payload() -> dict[str, Any]:
            return {
                "target": target_tag,
                "display_name": spec["display_name"],
                "repo_id": spec["repo_id"],
                "slice_bounds": list(spec["slice_bounds"]),
                "zero_mlp": bool(spec["zero_mlp"]),
                "split_target": split_target,
                "cal_length": cal_len,
                "test_length": test_len,
                "pairs": pairs,
            }

        bb_target = _load_exp11b_target_backbone(
            target_tag, device=device, compute_dtype=compute_dtype, dry=dry
        )
        try:
            for tk in STITCH_TASKS:
                pending_models = [
                    sname for sname in stitch_models if not (resume and tk in pairs.get(sname, {}))
                ]
                if not pending_models:
                    continue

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
                    for sname in pending_models:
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
                                f"[Exp11B stitch] {sname}(s={split_s}/{len(sl_s.layers)}) <-> "
                                f"{target_tag}(s={split_target}, zero_mlp={spec['zero_mlp']}) [{tk}]",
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
                            _atomic_write_json(out_path, _strip_tensors_for_json(_build_target_payload()))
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

        target_payload = _build_target_payload()
        _atomic_write_json(out_path, _strip_tensors_for_json(target_payload))
        summary[target_tag] = target_payload

    return summary


# ---------------------------------------------------------------------------
# Phase 5: Closed-Loop Adaptive Robotics (CL-Arm2Link Closure)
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

    base_path = robotics_dir / "arm2link_baselines.json"
    if resume and _is_valid_json(base_path):
        summary["baselines"] = json.loads(base_path.read_text(encoding="utf-8"))
    else:
        _check_watchdog(t_start, max_minutes, "robotics:baselines")
        print("[Exp11B robotics:baselines] evaluating classical CL-Arm2Link baselines", flush=True)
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
            print(f"[Exp11B robotics:{mname}] skipping (resume)", flush=True)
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
                    print(f"[Exp11B robotics:{mname}] DAgger training on CL-Arm2Link", flush=True)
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
                        seed=derive_seed(f"exp11b_rob::{mname}"),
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
        description="Experiment 11B: Closing the Universal Compiler (C1a Without Language + Causal Head Knockout)"
    )
    p.add_argument(
        "--out-dir",
        type=str,
        default="studies/borrowed_geometry/results/exp11b",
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
        "--tokens-d512",
        type=int,
        default=60_000_000,
        help="Total pretraining tokens for d=512 (25.3M) compiler models (default: 60_000_000).",
    )
    p.add_argument(
        "--tokens-d1024",
        type=int,
        default=120_000_000,
        help="Total pretraining tokens for d=1024 (101.2M) compiler models (default: 120_000_000).",
    )
    p.add_argument(
        "--ckpt-every",
        type=int,
        default=300,
        help="Steps between atomic mid-training checkpoints and live JSONL curve points.",
    )
    p.add_argument(
        "--phases",
        type=str,
        default=",".join(ALL_PHASES),
        help="Comma-separated subset of pretrain,transfer,ablation,stitch,robotics.",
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
        help="Tiny 2-layer CPU smoke mode: finishes all 5 phases in <20s on CPU.",
    )
    p.add_argument(
        "--max-minutes",
        type=float,
        default=175.0,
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
                tokens_d512=args.tokens_d512,
                tokens_d1024=args.tokens_d1024,
                ckpt_every=args.ckpt_every,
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

        if "ablation" in phases:
            summary["results"]["ablation"] = run_phase_ablation(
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
            summary["completed_phases"].append("ablation")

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
        print(f"[Exp11B Watchdog] {exc}", flush=True)
    finally:
        summary["elapsed_sec"] = round(time.time() - t_start, 2)
        _atomic_write_json(out_dir / "summary.json", _strip_tensors_for_json(summary))
        _cleanup_cuda()

    return 0 if summary["status"] == "completed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
