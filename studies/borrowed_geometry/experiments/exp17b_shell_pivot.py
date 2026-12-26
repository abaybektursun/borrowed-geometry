#!/usr/bin/env python3
"""Experiment 17B-Pivot: 4-Shell Anatomist for Inverted Sparse-MoE Layer Specialization.

Resolves all 4 Stage-0B-2 confounds on ``Qwen/Qwen3-30B-A3B-Base`` in one tight,
spot-preemption-safe, granularly resumable runner across 4 phases:

  1. ``arch_induction_probes`` (~5 min GPU, zero training):
     - Runs ``probe_model_induction_depths`` across 4 models:
       ``Qwen/Qwen3-8B-Base`` (Dense Qwen3 + QK-Norm),
       ``Qwen/Qwen3-14B-Base`` (Dense Qwen3 + QK-Norm),
       ``allenai/OLMoE-1B-7B-0924`` (independent Sparse MoE),
       ``Qwen/Qwen3-30B-A3B-Base`` (reference; loads existing probe if present or streams).
     - Logs ``n_layers``, ``l_ind_peak``, ``top8_induction_heads``,
       ``outer_shell_fraction`` (first 25% or last 25% vs middle 50%), and
       ``max_ind_middle_50pct``. Evicts HF cache after each model unless ``--no-evict``.

  2. ``anti_confound_sym``:
     - Re-evaluates symmetric ``K in {0, 8, 16, 24, 32, 40}`` on ``Qwen/Qwen3-30B-A3B-Base``
       reusing saved Stage-0B-2 ``cal_state_K*_bias_only.pt`` (zero recalibration) with:
       (a) ``evaluate_trivia_0shot_and_2shot`` (all 100 items of ``CURATED_ROM_TRIVIA_100``,
           strictly zero-overlap 2-shot prefix, explicit ``blank_token_rate`` for ``" __"``),
       (b) ``evaluate_stem_cloze_and_mcq`` (all 60 items of ``STEM_MCQ_60``, standard A/B/C/D
           MCQ AND format-free length-normalized full-option Cloze log-likelihood).
     - Automatically adapts to 48 GB (L40S) vs 80/96 GB GPUs via VRAM detection + layer-by-layer
       streaming fallback for large ``K`` (``K=0`` runs iff VRAM >= 64 GB or ``--include-k0``).

  3. ``asymmetric_carves``:
     - Runs the 6 asymmetric single-sided ``bias_only`` carves (ALL strip >= 20 MoE layers ->
       <= 36.9 GB bf16 -> fits easily on 48 GB L40S OR 80/96 GB Spot) + ``row_shuffle_K24``:
         * ``asym_L4_39``  (``strip=(4, 39)``,  K=36: cuts L4..7, keeps L0..3 + L40..47)
         * ``asym_L8_43``  (``strip=(8, 43)``,  K=36: cuts L40..43, keeps L0..7 + L44..47)
         * ``asym_L8_35``  (``strip=(8, 35)``,  K=28: cuts L8..11, keeps L36..39 & L37 ind)
         * ``asym_L12_39`` (``strip=(12, 39)``, K=28: cuts L36..39, keeps L8..11)
         * ``asym_L12_31`` (``strip=(12, 31)``, K=20: cuts L12..15, keeps L32..35)
         * ``asym_L16_35`` (``strip=(16, 35)``, K=20: cuts L32..35, keeps L12..15)
         * ``row_shuffle_K24`` (``strip=(12, 35)``, K=24, ``RowShuffle(Attn)`` kill-switch)
     - Includes ``cache_intact_teacher_targets_streaming`` (< 4 GB peak VRAM!) fallback when
       VRAM < 70 GB and no pre-cached teacher targets exist.

  4. ``logit_lens_trivia``:
     - White-box factual disinhibition trajectory for ``Intact (K=0)`` (streaming if VRAM < 70 GB),
       ``K=32``, ``asym_L4_39``, and ``asym_L8_43`` on 40 representative items of
       ``CURATED_ROM_TRIVIA_100`` (both 0-shot and 2-shot): projects ``h_ell`` through final
       ``RMSNorm`` + ``lm_head`` at every layer ``ell = 0..n_layers-1``, recording mean
       ``P(gold_token | h_ell)``, mean ``P(" __" | h_ell)``, and top-1 match rate.
"""
from __future__ import annotations

import argparse
import copy
import gc
import inspect
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from studies.borrowed_geometry.lib.backbones import (
    _SafetensorsCheckpoint,
    _ZeroMLP,
    _build_4d_causal_mask,
    _extract_slice_config_meta,
    _get_base_backbone,
    _get_decoder_layers,
    _get_layer_attention,
    _get_layer_mlp_attr,
    _get_layers_from_base,
    _get_rotary_emb,
    _is_ssm_layer,
    _layer_mlp_expects_tuple,
    _load_embed_tokens,
    _load_single_layer,
    evict_hf_model_cache,
)
from studies.borrowed_geometry.lib.exp15c_language_vonneumann import (
    ResidualBiasMLP,
    StrictlyLinearBridgeMLP,
    _decode_single,
    _encode_no_special,
    _get_final_norm,
    _get_lm_head,
    _get_vocab_size,
    _temporary_row_shuffle_attention,
)
from studies.borrowed_geometry.lib.exp17_schema import (
    SCHEMA_VERSION,
    Exp17Summary,
    atomic_write_json,
    validate_exp17_payload,
)
from studies.borrowed_geometry.lib.exp17b_von_neumann import (
    CURATED_ROM_TRIVIA_100,
    STEM_MCQ_60,
    DryCausalLM,
    MultiTokenBenchmarkItem,
    _atomic_torch_save,
    _build_stem_mcq_items,
    _encode_prompt,
    _forward_logits_17b,
    _get_boundary_entry_norm,
    _locate_attr_holder,
    _resolve_cache_file,
    _score_stem_mcq_with_samples,
    _tokenize_multitoken_trivia,
    apply_calibration_state,
    build_carving_curve_row,
    build_stage0b_benchmark_suite,
    cache_intact_teacher_targets,
    calibrate_carved_cpu_task_agnostic,
    evaluate_stage0b_suite,
    extract_5way_bpe_clean_pools,
    load_carved_causal_lm_streaming,
    load_wikitext_passages,
    make_wikitext_token_chunks,
    probe_model_induction_depths,
)

__all__ = [
    "VALID_PHASES",
    "ARCH_PROBE_MODELS",
    "TRIVIA_2SHOT_EXAMPLES",
    "TRIVIA_2SHOT_PREFIX",
    "ASYMMETRIC_CARVE_SPECS",
    "AsymmetricCarveSpec",
    "is_blank_prediction",
    "summarize_induction_shell_anatomy",
    "select_representative_trivia_items",
    "evaluate_trivia_0shot_and_2shot",
    "evaluate_stem_cloze_and_mcq",
    "cache_intact_teacher_targets_streaming",
    "compute_logit_lens_trivia",
    "compute_logit_lens_trivia_streaming",
    "evaluate_anti_confound_streaming",
    "build_arg_parser",
    "main",
]


# ---------------------------------------------------------------------------
# Constants & Specs
# ---------------------------------------------------------------------------

VALID_PHASES: tuple[str, ...] = (
    "arch_induction_probes",
    "anti_confound_sym",
    "asymmetric_carves",
    "logit_lens_trivia",
)

QWEN3_30B_REPO = "Qwen/Qwen3-30B-A3B-Base"
S3_REGION = "us-east-1"

ARCH_PROBE_MODELS: tuple[tuple[str, str, str], ...] = (
    ("qwen3_8b", "Qwen/Qwen3-8B-Base", "dense_qwen3_qknorm"),
    ("qwen3_14b", "Qwen/Qwen3-14B-Base", "dense_qwen3_qknorm"),
    ("olmoe_1b_7b", "allenai/OLMoE-1B-7B-0924", "sparse_moe_olmoe"),
    ("qwen3_30b_a3b", QWEN3_30B_REPO, "sparse_moe_qwen3"),
)

# Strictly ZERO overlap with all 100 items of CURATED_ROM_TRIVIA_100
# (note: Italy/Rome and Spain/Madrid ARE items 3 and 4 of CURATED_ROM_TRIVIA_100,
# whereas China/Beijing and Russia/Moscow have zero prompt or answer overlap).
TRIVIA_2SHOT_EXAMPLES: tuple[tuple[str, str], ...] = (
    ("The capital of China is", " Beijing"),
    ("The capital of Russia is", " Moscow"),
)
TRIVIA_2SHOT_PREFIX: str = (
    "The capital of China is Beijing.\n"
    "The capital of Russia is Moscow.\n"
)

BLANK_CANONICAL_STRINGS: tuple[str, ...] = (
    " __",
    " ___",
    " ____",
    " _",
    "_",
    "__",
    "___",
)


@dataclass(frozen=True)
class AsymmetricCarveSpec:
    name: str
    strip_range: tuple[int, int]
    dry_strip_range: tuple[int, int]
    description: str
    row_shuffle: bool = False

    @property
    def k_stripped(self) -> int:
        return int(self.strip_range[1] - self.strip_range[0] + 1)

    @property
    def dry_k_stripped(self) -> int:
        return int(self.dry_strip_range[1] - self.dry_strip_range[0] + 1)


ASYMMETRIC_CARVE_SPECS: tuple[AsymmetricCarveSpec, ...] = (
    AsymmetricCarveSpec(
        name="asym_L4_39",
        strip_range=(4, 39),
        dry_strip_range=(1, 3),
        description="K=36: cuts L4..7, keeps L0..3 + L40..47",
    ),
    AsymmetricCarveSpec(
        name="asym_L8_43",
        strip_range=(8, 43),
        dry_strip_range=(2, 4),
        description="K=36: cuts L40..43, keeps L0..7 + L44..47",
    ),
    AsymmetricCarveSpec(
        name="asym_L8_35",
        strip_range=(8, 35),
        dry_strip_range=(1, 2),
        description="K=28: cuts L8..11, keeps L36..39 & L37 ind",
    ),
    AsymmetricCarveSpec(
        name="asym_L12_39",
        strip_range=(12, 39),
        dry_strip_range=(3, 4),
        description="K=28: cuts L36..39, keeps L8..11",
    ),
    AsymmetricCarveSpec(
        name="asym_L12_31",
        strip_range=(12, 31),
        dry_strip_range=(1, 1),
        description="K=20: cuts L12..15, keeps L32..35",
    ),
    AsymmetricCarveSpec(
        name="asym_L16_35",
        strip_range=(16, 35),
        dry_strip_range=(4, 4),
        description="K=20: cuts L32..35, keeps L12..15",
    ),
    AsymmetricCarveSpec(
        name="row_shuffle_K24",
        strip_range=(12, 35),
        dry_strip_range=(2, 3),
        description="K=24 RowShuffle(Attn) kill-switch at L12..35",
        row_shuffle=True,
    ),
)

ASYM_SPECS_BY_NAME: dict[str, AsymmetricCarveSpec] = {s.name: s for s in ASYMMETRIC_CARVE_SPECS}

LOGIT_LENS_DEFAULT_MODELS: tuple[str, ...] = (
    "intact_K0",
    "sym_K32",
    "asym_L4_39",
    "asym_L8_43",
)


class _WatchdogExceeded(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# IO, S3, Watchdog, VRAM, & Model Utilities
# ---------------------------------------------------------------------------

def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}, got {type(data).__name__}")
    return data


def _is_valid_json(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        return len(_read_json(path)) > 0
    except Exception:
        return False


def _is_valid_pt(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        torch.load(path, map_location="cpu", weights_only=True)
        return True
    except Exception:
        return False


def _s3_upload_file(local_path: Path | str, s3_sync_prefix: str | None, rel_path: str) -> bool:
    if not s3_sync_prefix:
        return False
    aws_bin = shutil.which("aws")
    if aws_bin is None:
        return False
    dst = f"{s3_sync_prefix.rstrip('/')}/{rel_path.lstrip('/')}"
    try:
        res = subprocess.run(
            [aws_bin, "s3", "cp", str(local_path), dst, "--region", S3_REGION, "--only-show-errors"],
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        if res.returncode != 0:
            print(f"[Exp17B-Pivot S3] upload skipped ({dst}, rc={res.returncode}): {res.stderr.strip()}", flush=True)
            return False
        return True
    except Exception as exc:
        print(f"[Exp17B-Pivot S3] upload skipped ({dst}): {exc}", flush=True)
        return False


def _s3_pull_prefix(
    s3_prefix: str | None,
    dest_dir: Path,
    *,
    include_patterns: Sequence[str] | None = None,
) -> bool:
    if not s3_prefix:
        return False
    aws_bin = shutil.which("aws")
    if aws_bin is None:
        return False
    src = s3_prefix.rstrip("/") + "/"
    dest_dir.mkdir(parents=True, exist_ok=True)
    cmd = [aws_bin, "s3", "sync", src, str(dest_dir), "--region", S3_REGION, "--only-show-errors"]
    if include_patterns:
        cmd.extend(["--exclude", "*"])
        for pat in include_patterns:
            cmd.extend(["--include", str(pat)])
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=600, check=False)
        if res.returncode != 0:
            print(f"[Exp17B-Pivot S3] pull skipped ({src}, rc={res.returncode}): {res.stderr.strip()}", flush=True)
            return False
        return True
    except Exception as exc:
        print(f"[Exp17B-Pivot S3] pull skipped ({src}): {exc}", flush=True)
        return False


def _save_and_sync_json(
    path: Path,
    payload: dict[str, Any],
    out_dir: Path,
    s3_sync_prefix: str | None,
) -> None:
    atomic_write_json(path, payload)
    if s3_sync_prefix:
        rel = str(path.relative_to(out_dir))
        _s3_upload_file(path, s3_sync_prefix, rel)


def _save_and_sync_pt(
    path: Path,
    obj: Any,
    out_dir: Path,
    s3_sync_prefix: str | None,
) -> None:
    _atomic_torch_save(path, obj)
    if s3_sync_prefix:
        rel = str(path.relative_to(out_dir))
        _s3_upload_file(path, s3_sync_prefix, rel)


def _cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _maybe_evict(repo_id: str, tag: str, dry: bool, no_evict: bool) -> None:
    if dry or no_evict:
        return
    free_gb = evict_hf_model_cache(repo_id)
    print(f"[Exp17B-Pivot Cache:{tag}] evicted {repo_id} -> {free_gb:.1f} GB free", flush=True)


def _check_watchdog(run_start_ts: float, max_minutes: float, label: str) -> None:
    if max_minutes <= 0.0:
        return
    elapsed_min = (time.time() - run_start_ts) / 60.0
    if elapsed_min >= max_minutes:
        raise _WatchdogExceeded(
            f"[Exp17B-Pivot Watchdog] Elapsed {elapsed_min:.1f} min >= --max-minutes={max_minutes:.1f} "
            f"before {label}; stopping cleanly (re-run with --resume)."
        )


def _resolve_device(device_str: str) -> torch.device:
    if device_str == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)


def _resolve_dtype(dtype_str: str, device: torch.device, dry: bool) -> torch.dtype:
    key = dtype_str.strip().lower()
    if key == "auto":
        return torch.float32 if (dry or device.type == "cpu") else torch.bfloat16
    if key in ("bfloat16", "bf16"):
        return torch.float32 if device.type == "cpu" else torch.bfloat16
    if key in ("float32", "fp32"):
        return torch.float32
    raise ValueError(f"Unsupported --dtype {dtype_str!r}; expected auto, bfloat16, or float32")


def _get_gpu_vram_gb(device: torch.device) -> float:
    """Return total GPU VRAM in GiB (or ``float('inf')`` on CPU)."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return float("inf")
    idx = device.index if device.index is not None else torch.cuda.current_device()
    props = torch.cuda.get_device_properties(idx)
    return float(props.total_memory / float(1024 ** 3))


def _estimated_qwen3_30b_gb_bf16(k_stripped: int) -> float:
    """Conservative bf16 footprint estimate for Qwen3-30B-A3B-Base (61.1 GB at K=0, -1.21 GB/layer)."""
    return max(3.5, 61.1 - 1.21 * float(k_stripped))


def _parse_int_csv(raw: str) -> list[int]:
    return [int(x.strip()) for x in str(raw).split(",") if x.strip()]


def _parse_str_csv(raw: str | None, valid: Sequence[str]) -> list[str]:
    if not raw:
        return list(valid)
    out: list[str] = []
    valid_set = set(valid)
    for part in str(raw).split(","):
        p = part.strip()
        if not p:
            continue
        if p not in valid_set:
            raise ValueError(f"Unknown item {p!r}; valid choices: {list(valid)}")
        if p not in out:
            out.append(p)
    return out or list(valid)


def _parse_phases(raw: Sequence[str] | None) -> list[str]:
    if not raw:
        return list(VALID_PHASES)
    out: list[str] = []
    for item in raw:
        for part in str(item).split(","):
            p = part.strip()
            if p:
                if p not in VALID_PHASES:
                    raise ValueError(f"Unknown phase {p!r}; valid: {list(VALID_PHASES)}")
                if p not in out:
                    out.append(p)
    return out or list(VALID_PHASES)


def _centered_strip_range(num_layers: int, k: int) -> tuple[int, int] | None:
    if k <= 0:
        return None
    if k > num_layers:
        raise ValueError(f"Cannot strip k={k} layers from num_layers={num_layers}")
    s = (num_layers - k) // 2
    return (s, s + k - 1)


def _load_model_and_tokenizer(
    repo_id: str,
    *,
    strip_layer_range: tuple[int, int] | None,
    device: torch.device,
    dtype: torch.dtype,
    dry: bool,
    seed: int,
    dry_n_layers: int = 6,
) -> tuple[nn.Module, Any | None, dict[str, Any]]:
    if dry:
        torch.manual_seed(int(seed))
        model = DryCausalLM(
            vocab_size=256,
            hidden_size=48,
            n_layers=int(dry_n_layers),
            ffn_size=96,
            n_heads=4,
        ).to(device=device, dtype=dtype)
        deleted_params = 0
        if strip_layer_range is not None:
            s, e = int(strip_layer_range[0]), int(strip_layer_range[1])
            layers = _get_decoder_layers(model)
            for li in range(s, e + 1):
                mlp_attr = _get_layer_mlp_attr(layers[li])
                assert mlp_attr is not None
                old_mlp = getattr(layers[li], mlp_attr)
                deleted_params += sum(p.numel() for p in old_mlp.parameters())
                ret_tuple = _layer_mlp_expects_tuple(layers[li], mlp_attr)
                setattr(layers[li], mlp_attr, _ZeroMLP(return_tuple=ret_tuple))
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        tot_p = sum(p.numel() for p in model.parameters())
        meta = {
            "model_id_or_dir": repo_id,
            "num_layers": int(dry_n_layers),
            "k_stripped": 0 if strip_layer_range is None else (strip_layer_range[1] - strip_layer_range[0] + 1),
            "strip_layer_range": list(strip_layer_range) if strip_layer_range is not None else None,
            "total_loaded_params": int(tot_p),
            "deleted_params": int(deleted_params),
            "deleted_params_b": float(deleted_params / 1e9),
            "loaded_gb_bf16": float(tot_p * 2.0 / 1e9),
        }
        return model, None, meta

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(repo_id)
    model, meta = load_carved_causal_lm_streaming(
        repo_id,
        strip_layer_range=strip_layer_range,
        device=device,
        compute_dtype=dtype,
    )
    return model, tokenizer, meta


def _load_tokenizer_only(repo_id: str, dry: bool) -> Any | None:
    if dry:
        return None
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(repo_id)


# ---------------------------------------------------------------------------
# Phase 1 Helper: Outer-Shell vs Middle-50% Induction Anatomy Summary
# ---------------------------------------------------------------------------

def summarize_induction_shell_anatomy(
    probe_res: dict[str, Any],
    *,
    model_id: str = "",
    arch_family: str = "",
    source: str = "live",
) -> dict[str, Any]:
    """Summarize induction-head depth concentration in outer 25%/25% shells vs middle 50%.

    For a model with ``N`` layers:
      - First 25% shell:  ``[0, q1)``  where ``q1 = max(1, N // 4)``
      - Middle 50% core:  ``[q1, q3)`` where ``q3 = N - q1``
      - Last 25% shell:   ``[q3, N)``
    For all 4 real models (N in {16, 36, 40, 48}), ``N`` is divisible by 4, giving exact
    25% / 50% / 25% boundaries.
    """
    n_layers = int(probe_res["n_layers"])
    heads = list(probe_res.get("heads", []))
    top8 = list(probe_res.get("top8_induction_heads", []))
    if not top8 and heads:
        top8 = sorted(heads, key=lambda r: float(r["induction"]), reverse=True)[:8]
    l_peak = int(probe_res.get("l_ind_peak", 0))
    if "l_ind_peak" not in probe_res and top8:
        l_peak = int(round(statistics.median([int(h["layer"]) for h in top8])))

    q1 = max(1, n_layers // 4) if n_layers >= 4 else 1
    q3 = max(q1, n_layers - q1)

    n_top8 = len(top8)
    first_cnt = sum(1 for h in top8 if int(h["layer"]) < q1)
    last_cnt = sum(1 for h in top8 if int(h["layer"]) >= q3)
    outer_cnt = first_cnt + last_cnt
    outer_frac = float(outer_cnt / float(n_top8)) if n_top8 > 0 else 0.0
    first_frac = float(first_cnt / float(n_top8)) if n_top8 > 0 else 0.0
    last_frac = float(last_cnt / float(n_top8)) if n_top8 > 0 else 0.0

    mid_heads = [h for h in heads if q1 <= int(h["layer"]) < q3]
    outer_heads = [h for h in heads if int(h["layer"]) < q1 or int(h["layer"]) >= q3]
    max_ind_overall = max((float(h["induction"]) for h in heads), default=0.0)
    max_ind_mid = max((float(h["induction"]) for h in mid_heads), default=0.0)
    max_ind_outer = max((float(h["induction"]) for h in outer_heads), default=0.0)
    top4_mid = sorted(mid_heads, key=lambda r: float(r["induction"]), reverse=True)[:4]

    per_layer_max: list[float] = [0.0] * n_layers
    for h in heads:
        li = int(h["layer"])
        if 0 <= li < n_layers:
            val = float(h["induction"])
            if val > per_layer_max[li]:
                per_layer_max[li] = val

    return {
        "model_id": str(model_id),
        "arch_family": str(arch_family),
        "source": str(source),
        "n_layers": n_layers,
        "l_ind_peak": l_peak,
        "first_25pct_range": [0, q1 - 1],
        "middle_50pct_range": [q1, q3 - 1],
        "last_25pct_range": [q3, n_layers - 1],
        "outer_shell_fraction": outer_frac,
        "first_25pct_fraction": first_frac,
        "last_25pct_fraction": last_frac,
        "middle_50pct_fraction": float(1.0 - outer_frac),
        "max_ind_overall": float(max_ind_overall),
        "max_ind_middle_50pct": float(max_ind_mid),
        "max_ind_outer_50pct": float(max_ind_outer),
        "top8_induction_heads": top8,
        "top4_middle_50pct_heads": top4_mid,
        "per_layer_max_ind": per_layer_max,
    }


# ---------------------------------------------------------------------------
# Phase 2 Evaluators: 0-Shot vs 2-Shot Trivia (+ Blank Rate) & Cloze vs MCQ STEM
# ---------------------------------------------------------------------------

def is_blank_prediction(pred_text: str) -> bool:
    """Return True iff predicted token text starts with ``'_'`` or whitespace + ``'_'`` (e.g. ``' __'``)."""
    stripped = str(pred_text).lstrip()
    return stripped.startswith("_")


def _resolve_blank_token_ids(tokenizer: Any | None, vocab_size: int) -> tuple[int | None, list[int]]:
    """Resolve ``(primary_blank_id_for_' __', all_canonical_blank_ids)`` cleanly for any tokenizer."""
    if tokenizer is None:
        return None, []
    found: list[int] = []
    seen: set[int] = set()
    primary: int | None = None

    # Resolve primary token ID for " __" first
    enc_primary = _encode_no_special(tokenizer, " __")
    for tid in enc_primary:
        if 0 <= int(tid) < vocab_size:
            dec = _decode_single(tokenizer, int(tid))
            if is_blank_prediction(dec):
                primary = int(tid)
                break

    for s in BLANK_CANONICAL_STRINGS:
        enc = _encode_no_special(tokenizer, s)
        if len(enc) == 1:
            tid = int(enc[0])
            if 0 <= tid < vocab_size and tid not in seen:
                dec = _decode_single(tokenizer, tid)
                if is_blank_prediction(dec):
                    seen.add(tid)
                    found.append(tid)
    if primary is not None and primary not in seen:
        seen.add(primary)
        found.insert(0, primary)
    elif primary is None and found:
        primary = found[0]
    return primary, found


def _build_trivia_items_pair(
    tokenizer: Any | None,
    vocab_size: int,
    trivia_items: Sequence[tuple[str, str]] = CURATED_ROM_TRIVIA_100,
    *,
    two_shot_prefix: str = TRIVIA_2SHOT_PREFIX,
    seed: int = 17042,
) -> tuple[list[MultiTokenBenchmarkItem], list[MultiTokenBenchmarkItem]]:
    """Build matched 0-shot and 2-shot multi-token items over ALL items of ``trivia_items``."""
    zero_items = _tokenize_multitoken_trivia(tokenizer, vocab_size, trivia_items=trivia_items, seed=seed)
    if tokenizer is None:
        # Synthetic deterministic 2-shot prefix tokens prepended to every 0-shot item
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + 505)
        syn_pfx = torch.randint(0, max(2, int(vocab_size)), (6,), generator=gen, dtype=torch.long)
        two_items = [
            MultiTokenBenchmarkItem(
                prefix_ids=torch.cat([syn_pfx, it.prefix_ids], dim=0),
                target_ids=it.target_ids,
                candidate_sequences=it.candidate_sequences,
                prompt_text=two_shot_prefix + it.prompt_text,
                target_text=it.target_text,
            )
            for it in zero_items
        ]
        return zero_items, two_items

    prefixed_specs = [(two_shot_prefix + prompt, answer) for prompt, answer in trivia_items]
    two_items = _tokenize_multitoken_trivia(tokenizer, vocab_size, trivia_items=prefixed_specs, seed=seed)
    return zero_items, two_items


def _score_trivia_logits_list(
    items: Sequence[MultiTokenBenchmarkItem],
    logits_per_item: Sequence[Tensor],
    tokenizer: Any | None,
    blank_ids: Sequence[int],
    primary_blank_id: int | None,
) -> dict[str, Any]:
    """Score multi-token trivia items from pre-computed ``[m, V]`` fp32 logits per item."""
    if not items:
        return {
            "top1_acc": 0.0,
            "mean_target_prob": 0.0,
            "mean_nll": float("nan"),
            "blank_token_rate": 0.0,
            "blank_count": 0,
            "mean_blank_prob": 0.0,
            "mean_primary_blank_prob": 0.0,
            "n_items": 0,
            "samples": {"correct": None, "wrong": None, "blank": None},
        }

    correct = 0
    blank_cnt = 0
    target_prob_sum = 0.0
    nll_sum = 0.0
    blank_prob_sum = 0.0
    prim_blank_prob_sum = 0.0
    wrong_pred_counts: dict[str, int] = {}

    sample_correct: dict[str, Any] | None = None
    sample_wrong: dict[str, Any] | None = None
    sample_blank: dict[str, Any] | None = None

    for item, logits_all in zip(items, logits_per_item):
        logits_f = logits_all.float()
        if not torch.isfinite(logits_f).all():
            raise RuntimeError("Non-finite logits encountered during trivia evaluation")
        t_ids = item.target_ids
        m = len(t_ids)
        log_probs_all = F.log_softmax(logits_f, dim=-1)  # [m, V]

        pred_ids: list[int] = []
        seq_lp = 0.0
        for k in range(m):
            pred_ids.append(int(logits_f[k].argmax(dim=-1).item()))
            seq_lp += float(log_probs_all[k, int(t_ids[k])].item())

        is_ok = tuple(pred_ids) == tuple(t_ids)
        if is_ok:
            correct += 1
        t_prob = float(math.exp(max(seq_lp, -80.0)))
        target_prob_sum += t_prob
        nll_sum += -seq_lp

        first_probs = torch.exp(log_probs_all[0])
        if blank_ids:
            b_idx = torch.tensor(blank_ids, device=first_probs.device, dtype=torch.long)
            b_mass = float(first_probs.index_select(0, b_idx).sum().item())
        else:
            b_mass = 0.0
        p_prim = float(first_probs[primary_blank_id].item()) if primary_blank_id is not None else 0.0
        blank_prob_sum += b_mass
        prim_blank_prob_sum += p_prim

        pred_first_text = _decode_single(tokenizer, pred_ids[0]) if tokenizer is not None else str(pred_ids[0])
        is_blank = (
            is_blank_prediction(pred_first_text)
            if tokenizer is not None
            else (pred_ids[0] in blank_ids)
        )
        if is_blank:
            blank_cnt += 1
        if not is_ok:
            wrong_pred_counts[pred_first_text] = wrong_pred_counts.get(pred_first_text, 0) + 1

        need_sample = (
            (is_ok and sample_correct is None)
            or ((not is_ok) and sample_wrong is None)
            or (is_blank and sample_blank is None)
        )
        if need_sample:
            rec = {
                "prompt": item.prompt_text,
                "target_ids": list(t_ids),
                "target_text": item.target_text,
                "pred_ids": pred_ids,
                "pred_first_text": pred_first_text,
                "pred_text": (
                    tokenizer.decode(pred_ids, clean_up_tokenization_spaces=False)
                    if tokenizer is not None
                    else str(pred_ids)
                ),
                "target_prob": t_prob,
                "top1_prob": float(first_probs[pred_ids[0]].item()),
                "blank_prob": b_mass,
                "is_blank_pred": bool(is_blank),
            }
            if is_ok and sample_correct is None:
                sample_correct = rec
            if (not is_ok) and sample_wrong is None:
                sample_wrong = rec
            if is_blank and sample_blank is None:
                sample_blank = rec

    n = len(items)
    top_wrong = sorted(wrong_pred_counts.items(), key=lambda kv: kv[1], reverse=True)[:10]
    return {
        "top1_acc": float(correct / float(n)),
        "mean_target_prob": float(target_prob_sum / float(n)),
        "mean_nll": float(nll_sum / float(n)),
        "blank_token_rate": float(blank_cnt / float(n)),
        "blank_count": int(blank_cnt),
        "mean_blank_prob": float(blank_prob_sum / float(n)),
        "mean_primary_blank_prob": float(prim_blank_prob_sum / float(n)),
        "top_wrong_pred_tokens": [[tok_s, cnt] for tok_s, cnt in top_wrong],
        "n_items": int(n),
        "samples": {"correct": sample_correct, "wrong": sample_wrong, "blank": sample_blank},
    }


@torch.no_grad()
def evaluate_trivia_0shot_and_2shot(
    model: nn.Module,
    tok: Any | None,
    device: torch.device | str,
    *,
    trivia_items: Sequence[tuple[str, str]] = CURATED_ROM_TRIVIA_100,
    two_shot_prefix: str = TRIVIA_2SHOT_PREFIX,
) -> dict[str, Any]:
    """Evaluate ALL 100 items of ``CURATED_ROM_TRIVIA_100`` under BOTH 0-shot and 2-shot prompts.

    Explicitly quantifies ``blank_token_rate`` (predictions starting with ``'_'`` or
    whitespace + ``'_'``, such as ``' __'``) alongside multi-token top-1 accuracy and mean
    target probability.
    """
    dev = torch.device(device)
    vocab_size = _get_vocab_size(model)
    primary_blank_id, blank_ids = _resolve_blank_token_ids(tok, vocab_size)
    zero_items, two_items = _build_trivia_items_pair(
        tok, vocab_size, trivia_items=trivia_items, two_shot_prefix=two_shot_prefix
    )

    was_training = model.training
    model.eval()
    try:
        def _collect_logits(items: Sequence[MultiTokenBenchmarkItem]) -> list[Tensor]:
            out_logits: list[Tensor] = []
            for it in items:
                t_ids = it.target_ids
                m = len(t_ids)
                prefix = it.prefix_ids.to(device=dev, dtype=torch.long)
                if m == 1:
                    inp = prefix.unsqueeze(0)
                else:
                    inp = torch.cat(
                        [prefix, torch.tensor(t_ids[:-1], device=dev, dtype=torch.long)], dim=0
                    ).unsqueeze(0)
                logits_m = _forward_logits_17b(model, inp, logits_to_keep=m)[0].float().cpu()
                out_logits.append(logits_m)
            return out_logits

        res_0 = _score_trivia_logits_list(zero_items, _collect_logits(zero_items), tok, blank_ids, primary_blank_id)
        res_2 = _score_trivia_logits_list(two_items, _collect_logits(two_items), tok, blank_ids, primary_blank_id)
    finally:
        if was_training:
            model.train()

    return {
        "zero_shot": res_0,
        "two_shot": res_2,
        "two_shot_prefix": str(two_shot_prefix),
        "two_shot_examples": [list(p) for p in TRIVIA_2SHOT_EXAMPLES],
        "primary_blank_token_id": primary_blank_id,
        "blank_token_ids": list(blank_ids),
        "delta_2shot_minus_0shot_acc": float(res_2["top1_acc"] - res_0["top1_acc"]),
        "delta_2shot_minus_0shot_blank_rate": float(res_2["blank_token_rate"] - res_0["blank_token_rate"]),
    }


@dataclass(frozen=True)
class _StemClozeItem:
    domain: str
    question: str
    stem_prompt: str
    answer_letter: str
    option_texts: dict[str, str]
    # For each letter L in ("A","B","C","D"): (teacher_forcing_input_ids [P+M-1], opt_ids tuple[int,...])
    option_inputs: dict[str, tuple[Tensor, tuple[int, ...]]]


def _build_stem_cloze_items(
    tokenizer: Any | None,
    vocab_size: int,
    mcq_specs: Sequence[dict[str, Any]] = STEM_MCQ_60,
    *,
    seed: int = 17042,
) -> list[_StemClozeItem]:
    """Build format-free full-option Cloze items (stripping ``A)...D)`` letter choices)."""
    letters = ("A", "B", "C", "D")
    out: list[_StemClozeItem] = []

    if tokenizer is None:
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + 271)
        for spec in mcq_specs[:12]:
            stem_ids = torch.randint(0, max(2, vocab_size), (8,), generator=gen, dtype=torch.long).tolist()
            opt_inputs: dict[str, tuple[Tensor, tuple[int, ...]]] = {}
            for li_idx, L in enumerate(letters):
                # Deliberately vary option lengths (1..3 tokens) so length normalization is exercised!
                m = 1 + (li_idx % 3)
                opt_toks = tuple(
                    int(x)
                    for x in torch.randint(0, max(2, vocab_size), (m,), generator=gen).tolist()
                )
                full_ids = stem_ids + list(opt_toks)
                opt_inputs[L] = (torch.tensor(full_ids[:-1], dtype=torch.long), opt_toks)
            out.append(
                _StemClozeItem(
                    domain=str(spec.get("domain", "")),
                    question=str(spec["question"]),
                    stem_prompt=f"{spec['question']} Answer:",
                    answer_letter=str(spec["answer"]),
                    option_texts={L: str(spec["choices"][L]) for L in letters},
                    option_inputs=opt_inputs,
                )
            )
        return out

    for spec in mcq_specs:
        question = str(spec["question"])
        stem_prompt = f"{question} Answer:"
        stem_ids = _encode_prompt(tokenizer, stem_prompt)
        opt_inputs = {}
        opt_texts: dict[str, str] = {}
        for L in letters:
            opt_txt = str(spec["choices"][L]).strip()
            opt_texts[L] = opt_txt
            full_ids = _encode_prompt(tokenizer, f"{stem_prompt} {opt_txt}")
            if len(full_ids) > len(stem_ids) and full_ids[: len(stem_ids)] == stem_ids:
                opt_toks = tuple(int(x) for x in full_ids[len(stem_ids) :])
                tf_inp = full_ids[:-1]
            else:
                opt_enc = _encode_no_special(tokenizer, " " + opt_txt)
                if not opt_enc:
                    opt_enc = _encode_no_special(tokenizer, opt_txt)
                opt_toks = tuple(int(x) for x in opt_enc)
                tf_inp = stem_ids + list(opt_toks[:-1])
            if not opt_toks:
                raise RuntimeError(f"Empty option tokenization for {opt_txt!r}")
            opt_inputs[L] = (torch.tensor(tf_inp, dtype=torch.long), opt_toks)
        out.append(
            _StemClozeItem(
                domain=str(spec.get("domain", "")),
                question=question,
                stem_prompt=stem_prompt,
                answer_letter=str(spec["answer"]),
                option_texts=opt_texts,
                option_inputs=opt_inputs,
            )
        )
    return out


def _score_stem_cloze_from_option_logits(
    cloze_items: Sequence[_StemClozeItem],
    option_logits_list: Sequence[dict[str, Tensor]],
) -> dict[str, Any]:
    """Score length-normalized mean log-likelihood across full option texts."""
    if not cloze_items:
        return {
            "stem_cloze_acc": 0.0,
            "stem_cloze_unnorm_acc": 0.0,
            "mean_gold_len_norm_lp": float("nan"),
            "mean_gold_margin": float("nan"),
            "by_domain": {},
            "n_items": 0,
            "samples": {"correct": None, "wrong": None},
        }

    letters = ("A", "B", "C", "D")
    correct_norm = 0
    correct_unnorm = 0
    gold_lp_sum = 0.0
    margin_sum = 0.0
    domain_stats: dict[str, list[int]] = {}
    sample_correct: dict[str, Any] | None = None
    sample_wrong: dict[str, Any] | None = None

    for item, opt_logits in zip(cloze_items, option_logits_list):
        mean_lps: dict[str, float] = {}
        sum_lps: dict[str, float] = {}
        tok_lens: dict[str, int] = {}

        for L in letters:
            _, opt_toks = item.option_inputs[L]
            m = len(opt_toks)
            logits_m = opt_logits[L].float()
            if not torch.isfinite(logits_m).all():
                raise RuntimeError("Non-finite logits in STEM Cloze evaluation")
            log_probs_m = F.log_softmax(logits_m, dim=-1)  # [m, V]
            s_lp = sum(float(log_probs_m[k, int(opt_toks[k])].item()) for k in range(m))
            sum_lps[L] = s_lp
            mean_lps[L] = s_lp / float(m)
            tok_lens[L] = m

        pred_norm = max(letters, key=lambda L: mean_lps[L])
        pred_unnorm = max(letters, key=lambda L: sum_lps[L])
        gold = item.answer_letter
        is_ok = pred_norm == gold
        if is_ok:
            correct_norm += 1
        if pred_unnorm == gold:
            correct_unnorm += 1

        gold_lp_sum += mean_lps[gold]
        best_other = max(mean_lps[L] for L in letters if L != gold)
        margin_sum += mean_lps[gold] - best_other

        dom = item.domain or "unknown"
        st = domain_stats.setdefault(dom, [0, 0])
        st[0] += int(is_ok)
        st[1] += 1

        if (is_ok and sample_correct is None) or ((not is_ok) and sample_wrong is None):
            rec = {
                "domain": dom,
                "stem_prompt": item.stem_prompt,
                "answer_letter": gold,
                "answer_text": item.option_texts[gold],
                "pred_letter": pred_norm,
                "pred_text": item.option_texts[pred_norm],
                "option_mean_logprobs": mean_lps,
                "option_sum_logprobs": sum_lps,
                "option_token_lengths": tok_lens,
            }
            if is_ok and sample_correct is None:
                sample_correct = rec
            if (not is_ok) and sample_wrong is None:
                sample_wrong = rec

    n = len(cloze_items)
    by_domain = {
        dom: {"acc": float(ok / float(tot)), "correct": int(ok), "n_items": int(tot)}
        for dom, (ok, tot) in sorted(domain_stats.items())
    }
    return {
        "stem_cloze_acc": float(correct_norm / float(n)),
        "stem_cloze_unnorm_acc": float(correct_unnorm / float(n)),
        "mean_gold_len_norm_lp": float(gold_lp_sum / float(n)),
        "mean_gold_margin": float(margin_sum / float(n)),
        "by_domain": by_domain,
        "n_items": int(n),
        "samples": {"correct": sample_correct, "wrong": sample_wrong},
    }


@torch.no_grad()
def evaluate_stem_cloze_and_mcq(
    model: nn.Module,
    tok: Any | None,
    device: torch.device | str,
    *,
    mcq_specs: Sequence[dict[str, Any]] = STEM_MCQ_60,
) -> dict[str, Any]:
    """Evaluate ALL 60 items of ``STEM_MCQ_60`` under BOTH:
      (a) Standard A/B/C/D MCQ accuracy, AND
      (b) Format-free Full-Option Cloze length-normalized log-likelihood (``stem_cloze_acc``).
    """
    dev = torch.device(device)
    vocab_size = _get_vocab_size(model)
    mcq_items = _build_stem_mcq_items(tok, vocab_size, mcq_specs=mcq_specs)
    cloze_items = _build_stem_cloze_items(tok, vocab_size, mcq_specs=mcq_specs)

    was_training = model.training
    model.eval()
    try:
        mcq_res = _score_stem_mcq_with_samples(model, mcq_items, dev, tokenizer=tok, save_samples=True)

        option_logits_list: list[dict[str, Tensor]] = []
        for item in cloze_items:
            opt_logits: dict[str, Tensor] = {}
            for L in ("A", "B", "C", "D"):
                tf_inp, opt_toks = item.option_inputs[L]
                inp = tf_inp.to(device=dev, dtype=torch.long).unsqueeze(0)
                logits_m = _forward_logits_17b(model, inp, logits_to_keep=len(opt_toks))[0].float().cpu()
                opt_logits[L] = logits_m
            option_logits_list.append(opt_logits)

        cloze_res = _score_stem_cloze_from_option_logits(cloze_items, option_logits_list)
    finally:
        if was_training:
            model.train()

    return {
        "mcq": mcq_res,
        "cloze": cloze_res,
        "stem_mcq_acc": float(mcq_res["acc"]),
        "stem_cloze_acc": float(cloze_res["stem_cloze_acc"]),
        "delta_cloze_minus_mcq": float(cloze_res["stem_cloze_acc"] - mcq_res["acc"]),
    }


# ---------------------------------------------------------------------------
# Streaming Layer-by-Layer Forward Helpers (< 4 GB VRAM on 30B-A3B!)
# ---------------------------------------------------------------------------

def _apply_cal_state_to_single_layer(
    layer: nn.Module,
    li: int,
    cal_state: dict[str, Any] | None,
    device: torch.device,
) -> None:
    """Apply saved ``cal_state`` MLP/norm parameters to a single streamed decoder layer ``li``."""
    if cal_state is None:
        return
    l_start, l_end = int(cal_state["strip_layer_range"][0]), int(cal_state["strip_layer_range"][1])
    cal_mode = str(cal_state["cal_mode"])
    hidden_size = int(cal_state["hidden_size"])
    rank = int(cal_state.get("rank", 16))
    saved_norms = cal_state.get("norms", {})

    if l_start <= li <= l_end:
        mlp_attr = _get_layer_mlp_attr(layer)
        if mlp_attr is None:
            raise ValueError(f"Layer {li} has no recognized MLP attribute")
        ret_tuple = _layer_mlp_expects_tuple(layer, mlp_attr)
        if cal_mode == "bias_only":
            mod: nn.Module = ResidualBiasMLP(hidden_size, return_tuple=ret_tuple).to(device=device)
        elif cal_mode == "linear_bridge_r16":
            mod = StrictlyLinearBridgeMLP(hidden_size, rank=rank, return_tuple=ret_tuple).to(device=device)
        else:
            raise ValueError(f"Unsupported cal_mode in cal_state: {cal_mode!r}")
        mlps_dict = cal_state["mlps"]
        sd = mlps_dict[str(li)] if str(li) in mlps_dict else mlps_dict[li]
        mod.load_state_dict(sd)
        setattr(layer, mlp_attr, mod)

        with torch.no_grad():
            if cal_mode == "bias_only":
                in_norm = _get_boundary_entry_norm(layer)
                if in_norm is not None:
                    for pname, p in in_norm.named_parameters():
                        key = f"layers.{li}.input_norm.{pname}"
                        if key in saved_norms:
                            p.copy_(saved_norms[key].to(device=p.device, dtype=p.dtype))
            else:
                from studies.borrowed_geometry.lib.exp15c_language_vonneumann import _get_layer_residual_norms

                for ni, nmod in enumerate(_get_layer_residual_norms(layer)):
                    for pname, p in nmod.named_parameters():
                        key = f"layers.{li}.norm{ni}.{pname}"
                        if key in saved_norms:
                            p.copy_(saved_norms[key].to(device=p.device, dtype=p.dtype))
    elif li == l_end + 1:
        entry_norm = _get_boundary_entry_norm(layer)
        if entry_norm is not None:
            with torch.no_grad():
                for pname, p in entry_norm.named_parameters():
                    key = f"layers.{l_end + 1}.entry_norm.{pname}"
                    if key in saved_norms:
                        p.copy_(saved_norms[key].to(device=p.device, dtype=p.dtype))


def _apply_cal_state_to_final_norm(final_norm: nn.Module | None, cal_state: dict[str, Any] | None) -> None:
    if final_norm is None or cal_state is None:
        return
    saved_norms = cal_state.get("norms", {})
    with torch.no_grad():
        for pname, p in final_norm.named_parameters():
            key = f"final_norm.{pname}"
            if key in saved_norms:
                p.copy_(saved_norms[key].to(device=p.device, dtype=p.dtype))


def _materialize_final_norm_and_lm_head(
    ckpt: _SafetensorsCheckpoint,
    model_meta: nn.Module,
    base_meta: nn.Module,
    top_cfg: Any,
    text_cfg: Any,
    embed_meta: nn.Module,
    compute_dtype: torch.dtype,
    dev: torch.device,
    cal_state: dict[str, Any] | None = None,
) -> tuple[nn.Module | None, nn.Module]:
    """Materialize ``(final_norm, lm_head)`` directly onto ``dev`` from an open checkpoint."""
    norm_holder = _locate_attr_holder(
        [base_meta, model_meta], ("norm", "final_layernorm", "ln_f", "final_layer_norm")
    )
    final_norm: nn.Module | None = None
    if norm_holder is not None:
        _, norm_attr, norm_meta = norm_holder
        norm_new = copy.deepcopy(norm_meta)
        norm_sd: dict[str, Tensor] = {}
        for pname, _ in norm_meta.named_parameters():
            found_key: str | None = None
            for cand in (
                f"{ckpt.prefix}{norm_attr}.{pname}",
                f"{ckpt.prefix}norm.{pname}",
                f"{ckpt.prefix}final_layernorm.{pname}",
                f"{ckpt.prefix}ln_f.{pname}",
                f"{norm_attr}.{pname}",
            ):
                if ckpt.has_key(cand):
                    found_key = cand
                    break
            if found_key is None:
                raise KeyError(f"Could not find final norm key for {norm_attr}.{pname}")
            norm_sd[pname] = ckpt.get_tensor(found_key).to(dtype=compute_dtype)
        norm_new.load_state_dict(norm_sd, strict=True, assign=True)
        final_norm = norm_new.to(device=dev)
        final_norm.eval()
        _apply_cal_state_to_final_norm(final_norm, cal_state)

    lm_head_holder = _locate_attr_holder([model_meta], ("lm_head", "embed_out", "output"))
    if lm_head_holder is None:
        raise RuntimeError(f"Could not find lm_head on {type(model_meta).__name__}")
    _, lm_attr, lm_meta = lm_head_holder

    tied = bool(
        getattr(top_cfg, "tie_word_embeddings", getattr(text_cfg, "tie_word_embeddings", False))
    )
    lm_new = copy.deepcopy(lm_meta)
    if tied:
        embed_tmp = _load_embed_tokens(ckpt, embed_meta, compute_dtype).to(device=dev)
        lm_new.weight = embed_tmp.weight
        if getattr(lm_meta, "bias", None) is not None:
            b_key = f"{lm_attr}.bias"
            if ckpt.has_key(b_key):
                lm_new.bias = nn.Parameter(
                    ckpt.get_tensor(b_key).to(device=dev, dtype=compute_dtype),
                    requires_grad=False,
                )
        lm_new = lm_new.to(device=dev)
    else:
        lm_key: str | None = None
        for cand in (
            f"{lm_attr}.weight",
            "lm_head.weight",
            "embed_out.weight",
            "output.weight",
            f"{ckpt.prefix}{lm_attr}.weight",
        ):
            if ckpt.has_key(cand):
                lm_key = cand
                break
        if lm_key is None:
            raise KeyError(f"Untied lm_head weight not found in checkpoint {ckpt.snapshot_dir}")
        lm_sd: dict[str, Tensor] = {"weight": ckpt.get_tensor(lm_key).to(dtype=compute_dtype)}
        if getattr(lm_meta, "bias", None) is not None:
            b_key = lm_key.replace(".weight", ".bias")
            if ckpt.has_key(b_key):
                lm_sd["bias"] = ckpt.get_tensor(b_key).to(dtype=compute_dtype)
        lm_new.load_state_dict(lm_sd, strict=True, assign=True)
        lm_new = lm_new.to(device=dev)

    lm_new.eval()
    return final_norm, lm_new


def _run_single_layer_forward(
    layer: nn.Module,
    h: Tensor,
    *,
    rotary_emb: nn.Module | None,
    rotary_has_layer_type: bool,
    layer_type: str | None,
    sliding_window: int | None,
    attn_impl: str | None,
    pset: frozenset[str],
) -> Tensor:
    """Invoke a single decoder layer with exact native RoPE and causal/sliding-window mask."""
    B, T, _ = h.shape
    dev = h.device
    kwargs: dict[str, Any] = {}
    if "position_ids" in pset or ("position_embeddings" in pset and rotary_emb is not None):
        position_ids = torch.arange(T, device=dev).unsqueeze(0).expand(B, -1)
    else:
        position_ids = None

    if "attention_mask" in pset:
        is_ssm = _is_ssm_layer(layer, layer_type)
        attn_mod = _get_layer_attention(layer)
        attn_is_causal = True if is_ssm else bool(getattr(attn_mod, "is_causal", True))
        use_none_for_full = attn_impl in ("sdpa", "flash_attention_2")
        use_bool_mask = attn_impl == "sdpa"
        if is_ssm:
            attn_mask = None
        elif (
            layer_type in ("sliding_attention", None)
            and sliding_window is not None
            and T > sliding_window
        ):
            attn_mask = _build_4d_causal_mask(
                B, T, h.dtype, dev, sliding_window=sliding_window, boolean=use_bool_mask
            )
        elif use_none_for_full and attn_is_causal:
            attn_mask = None
        else:
            attn_mask = _build_4d_causal_mask(
                B, T, h.dtype, dev, sliding_window=None, boolean=use_bool_mask
            )
        kwargs["attention_mask"] = attn_mask

    if "position_ids" in pset and position_ids is not None:
        kwargs["position_ids"] = position_ids
    if "past_key_values" in pset:
        kwargs["past_key_values"] = None
    elif "past_key_value" in pset:
        kwargs["past_key_value"] = None
    if "use_cache" in pset:
        kwargs["use_cache"] = False
    if "cache_position" in pset:
        kwargs["cache_position"] = torch.arange(T, device=dev)
    if "position_embeddings" in pset and rotary_emb is not None and position_ids is not None:
        if rotary_has_layer_type and layer_type is not None:
            kwargs["position_embeddings"] = rotary_emb(h, position_ids, layer_type=layer_type)
        else:
            kwargs["position_embeddings"] = rotary_emb(h, position_ids)

    out = layer(h, **kwargs)
    return out[0] if isinstance(out, tuple) else out


def _open_streaming_model_meta(
    model_id_or_dir: str | Path,
    *,
    dev: torch.device,
    attn_impl: str = "sdpa",
    revision: str | None = None,
) -> tuple[Any, Any, int]:
    from transformers import AutoConfig

    top_cfg = AutoConfig.from_pretrained(str(model_id_or_dir), revision=revision)
    text_cfg = top_cfg.get_text_config() if hasattr(top_cfg, "get_text_config") else getattr(top_cfg, "text_config", top_cfg)
    num_layers = int(text_cfg.num_hidden_layers)

    if hasattr(top_cfg, "output_router_logits"):
        top_cfg.output_router_logits = False
    if hasattr(text_cfg, "output_router_logits"):
        text_cfg.output_router_logits = False
    top_cfg._attn_implementation = attn_impl
    text_cfg._attn_implementation = attn_impl

    if (
        dev.type == "cuda"
        and torch.cuda.is_available()
        and (hasattr(text_cfg, "num_experts") or hasattr(text_cfg, "n_routed_experts"))
    ):
        try:
            import transformers.integrations.moe as _hf_moe

            if hasattr(_hf_moe, "grouped_mm_experts_forward"):
                top_cfg._experts_implementation = "grouped_mm"
                text_cfg._experts_implementation = "grouped_mm"
        except Exception:
            pass

    return top_cfg, text_cfg, num_layers


@torch.no_grad()
def cache_intact_teacher_targets_streaming(
    model_or_path: nn.Module | str | Path,
    cal_chunks: Tensor | Sequence[Tensor],
    exit_layers: Sequence[int],
    out_dir: str | Path,
    *,
    top_k: int = 128,
    batch_size: int = 8,
    chunk_t: int = 64,
    device: torch.device | str = "cuda",
    compute_dtype: torch.dtype = torch.bfloat16,
    revision: str | None = None,
) -> dict[str, Any]:
    """Layer-by-layer streaming Intact teacher target cacher (< 4 GB peak VRAM on 30B-A3B!).

    Supports BOTH:
      - ``str | Path`` (safetensors checkpoint on disk / HF Hub): streams 1 decoder layer at
        a time via ``_SafetensorsCheckpoint`` + ``_load_single_layer(..., zero_mlp=False)``,
        keeping only ``[N, T, H]`` activations on CPU (~268 MB for 256x256 bf16).
      - ``nn.Module`` (e.g. ``DryCausalLM`` or in-memory HF model in tests): streams existing
        layers one-by-one with identical math so parity vs ``cache_intact_teacher_targets``
        can be verified directly.

    Persists the exact same files & schema as ``cache_intact_teacher_targets``.
    """
    dev = torch.device(device)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    if isinstance(cal_chunks, Tensor):
        chunks_t = cal_chunks.detach().cpu().to(dtype=torch.int32)
    else:
        chunks_t = torch.stack([c.detach().cpu().to(dtype=torch.int32) for c in cal_chunks], dim=0)
    if chunks_t.ndim != 2 or chunks_t.shape[1] < 2:
        raise ValueError(f"Expected 2D cal_chunks [N, T>=2], got {tuple(chunks_t.shape)}")

    N, T = int(chunks_t.shape[0]), int(chunks_t.shape[1])
    T_pred = T - 1
    bs = max(1, int(batch_size))
    step_t = max(1, int(chunk_t))
    hid_store_dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    exit_files_rel: dict[str, str] = {}

    if isinstance(model_or_path, nn.Module):
        hf_model = model_or_path
        was_training = hf_model.training
        hf_model.eval()
        try:
            V = _get_vocab_size(hf_model)
            eff_k = min(int(top_k), int(V))
            layers = _get_decoder_layers(hf_model)
            num_layers = len(layers)
            sorted_exits = sorted({int(li) for li in exit_layers if 0 <= int(li) < num_layers})
            exit_set = set(sorted_exits)

            base = _get_base_backbone(hf_model)
            cfg = getattr(base, "config", getattr(hf_model, "config", None))
            _, layer_types, sliding_window, attn_impl = _extract_slice_config_meta(cfg, list(range(num_layers)))
            rotary_emb = _get_rotary_emb(hf_model, base)
            rotary_has_lt = (
                rotary_emb is not None
                and "layer_type" in inspect.signature(rotary_emb.forward).parameters
            )
            embed = hf_model.get_input_embeddings()
            embed_dtype = next(embed.parameters()).dtype

            # Embed all chunks -> CPU buffer
            h_batches: list[Tensor] = []
            for start in range(0, N, bs):
                end = min(N, start + bs)
                inp = chunks_t[start:end].to(device=dev, dtype=torch.long)
                h_batches.append(embed(inp).detach().cpu())
            hidden_all = torch.cat(h_batches, dim=0)
            del h_batches

            # Stream layer by layer
            for li in range(num_layers):
                lyr = layers[li]
                pset = frozenset(inspect.signature(lyr.forward).parameters.keys())
                lt = layer_types[li]
                next_batches: list[Tensor] = []
                for start in range(0, N, bs):
                    end = min(N, start + bs)
                    h_b = hidden_all[start:end].to(device=dev, dtype=embed_dtype)
                    h_out = _run_single_layer_forward(
                        lyr,
                        h_b,
                        rotary_emb=rotary_emb,
                        rotary_has_layer_type=rotary_has_lt,
                        layer_type=lt,
                        sliding_window=sliding_window,
                        attn_impl=attn_impl,
                        pset=pset,
                    )
                    next_batches.append(h_out.detach().cpu())
                hidden_all = torch.cat(next_batches, dim=0)
                del next_batches
                if li in exit_set:
                    rel_name = f"exit_hidden_L{li}.pt"
                    _atomic_torch_save(out_path / rel_name, hidden_all.to(dtype=hid_store_dtype))
                    exit_files_rel[str(li)] = rel_name

            final_norm = _get_final_norm(hf_model)
            lm_head = _get_lm_head(hf_model)

            topk_ids_all = torch.empty((N, T_pred, eff_k), dtype=torch.int32)
            topk_lp_all = torch.empty((N, T_pred, eff_k), dtype=torch.float16)
            tail_prob_all = torch.empty((N, T_pred), dtype=torch.float16)

            for start in range(0, N, bs):
                end = min(N, start + bs)
                h_b = hidden_all[start:end].to(device=dev, dtype=embed_dtype)
                if final_norm is not None:
                    h_b = final_norm(h_b)
                h_pred = h_b[:, :-1, :]
                for t0 in range(0, T_pred, step_t):
                    t1 = min(T_pred, t0 + step_t)
                    logits_sl = lm_head(h_pred[:, t0:t1, :]).float()
                    lp_sl = F.log_softmax(logits_sl, dim=-1)
                    top_lp_sl, top_idx_sl = torch.topk(lp_sl, k=eff_k, dim=-1)
                    tail_p_sl = torch.clamp(1.0 - torch.exp(top_lp_sl).sum(dim=-1), min=0.0, max=1.0)
                    topk_ids_all[start:end, t0:t1] = top_idx_sl.to(device="cpu", dtype=torch.int32)
                    topk_lp_all[start:end, t0:t1] = top_lp_sl.to(device="cpu", dtype=torch.float16)
                    tail_prob_all[start:end, t0:t1] = tail_p_sl.to(device="cpu", dtype=torch.float16)
        finally:
            if was_training:
                hf_model.train()
    else:
        from transformers import AutoModelForCausalLM

        top_cfg, text_cfg, num_layers = _open_streaming_model_meta(
            model_or_path, dev=dev, attn_impl="sdpa", revision=revision
        )
        V = int(getattr(text_cfg, "vocab_size", getattr(top_cfg, "vocab_size")))
        eff_k = min(int(top_k), int(V))
        sorted_exits = sorted({int(li) for li in exit_layers if 0 <= int(li) < num_layers})
        exit_set = set(sorted_exits)

        with _SafetensorsCheckpoint(
            model_or_path,
            revision=revision,
            needed_layer_indices=list(range(num_layers)),
            include_embeddings=True,
            needed_prefixes=["lm_head.", "embed_out.", "output."],
        ) as ckpt:
            with torch.device("meta"):
                model_meta = AutoModelForCausalLM.from_config(top_cfg)
            base_meta = _get_base_backbone(model_meta)
            layers_meta = _get_layers_from_base(base_meta)
            layer_cls = type(layers_meta[0])
            embed_meta = model_meta.get_input_embeddings()

            _, layer_types, sliding_window, _ = _extract_slice_config_meta(text_cfg, list(range(num_layers)))

            # 1. Embed all chunks on GPU -> CPU tensor [N, T, H]
            embed = _load_embed_tokens(ckpt, embed_meta, compute_dtype).to(device=dev)
            embed.eval()
            h_batches = []
            for start in range(0, N, bs):
                end = min(N, start + bs)
                inp = chunks_t[start:end].to(device=dev, dtype=torch.long)
                h_batches.append(embed(inp).detach().cpu())
            hidden_all = torch.cat(h_batches, dim=0)
            del embed, h_batches
            _cleanup_cuda()

            # 2. Construct rotary_emb freshly outside meta strictly in fp32
            rot_holder = _locate_attr_holder([base_meta, model_meta], ("rotary_emb", "rotary_embeddings"))
            rotary_emb: nn.Module | None = None
            if rot_holder is not None:
                rotary_cls = type(rot_holder[2])
                rotary_emb = rotary_cls(text_cfg).to(device=dev)
                for bname, buf in list(rotary_emb.named_buffers(recurse=False)):
                    if buf.is_floating_point() and buf.dtype != torch.float32:
                        setattr(rotary_emb, bname, buf.to(dtype=torch.float32))
            rotary_has_lt = (
                rotary_emb is not None
                and "layer_type" in inspect.signature(rotary_emb.forward).parameters
            )

            # 3. Stream decoder layers 0 .. num_layers-1 one-by-one (< 4 GB VRAM!)
            for li in range(num_layers):
                lyr = _load_single_layer(ckpt, text_cfg, layer_cls, li, compute_dtype, zero_mlp=False).to(device=dev)
                lyr.eval()
                pset = frozenset(inspect.signature(lyr.forward).parameters.keys())
                lt = layer_types[li]
                try:
                    next_batches = []
                    for start in range(0, N, bs):
                        end = min(N, start + bs)
                        h_b = hidden_all[start:end].to(device=dev, dtype=compute_dtype)
                        h_out = _run_single_layer_forward(
                            lyr,
                            h_b,
                            rotary_emb=rotary_emb,
                            rotary_has_layer_type=rotary_has_lt,
                            layer_type=lt,
                            sliding_window=sliding_window,
                            attn_impl="sdpa",
                            pset=pset,
                        )
                        next_batches.append(h_out.detach().cpu())
                    hidden_all = torch.cat(next_batches, dim=0)
                    del next_batches
                finally:
                    del lyr
                    if (li + 1) % 4 == 0:
                        _cleanup_cuda()
                    elif dev.type == "cuda":
                        torch.cuda.empty_cache()

                if li in exit_set:
                    rel_name = f"exit_hidden_L{li}.pt"
                    _atomic_torch_save(out_path / rel_name, hidden_all.to(dtype=hid_store_dtype))
                    exit_files_rel[str(li)] = rel_name

            del rotary_emb
            _cleanup_cuda()

            # 4. Materialize final_norm + lm_head and compute sparse top-K logits
            final_norm, lm_head = _materialize_final_norm_and_lm_head(
                ckpt, model_meta, base_meta, top_cfg, text_cfg, embed_meta, compute_dtype, dev
            )
            topk_ids_all = torch.empty((N, T_pred, eff_k), dtype=torch.int32)
            topk_lp_all = torch.empty((N, T_pred, eff_k), dtype=torch.float16)
            tail_prob_all = torch.empty((N, T_pred), dtype=torch.float16)

            try:
                for start in range(0, N, bs):
                    end = min(N, start + bs)
                    h_b = hidden_all[start:end].to(device=dev, dtype=compute_dtype)
                    if final_norm is not None:
                        h_b = final_norm(h_b)
                    h_pred = h_b[:, :-1, :]
                    for t0 in range(0, T_pred, step_t):
                        t1 = min(T_pred, t0 + step_t)
                        logits_sl = lm_head(h_pred[:, t0:t1, :]).float()
                        lp_sl = F.log_softmax(logits_sl, dim=-1)
                        top_lp_sl, top_idx_sl = torch.topk(lp_sl, k=eff_k, dim=-1)
                        tail_p_sl = torch.clamp(1.0 - torch.exp(top_lp_sl).sum(dim=-1), min=0.0, max=1.0)
                        topk_ids_all[start:end, t0:t1] = top_idx_sl.to(device="cpu", dtype=torch.int32)
                        topk_lp_all[start:end, t0:t1] = top_lp_sl.to(device="cpu", dtype=torch.float16)
                        tail_prob_all[start:end, t0:t1] = tail_p_sl.to(device="cpu", dtype=torch.float16)
            finally:
                del final_norm, lm_head, hidden_all
                _cleanup_cuda()

    _atomic_torch_save(out_path / "input_ids.pt", chunks_t)
    _atomic_torch_save(
        out_path / "sparse_logits_top128.pt",
        {
            "topk_ids": topk_ids_all,
            "topk_logprobs": topk_lp_all,
            "tail_prob": tail_prob_all,
            "top_k": int(eff_k),
            "vocab_size": int(V),
        },
    )
    meta = {
        "out_dir": str(out_path),
        "n_chunks": int(N),
        "seq_len": int(T),
        "vocab_size": int(V),
        "top_k": int(eff_k),
        "input_ids_path": "input_ids.pt",
        "sparse_logits_path": "sparse_logits_top128.pt",
        "exit_hidden_paths": exit_files_rel,
        "exit_layers": sorted_exits,
        "streamed": True,
    }
    atomic_write_json(out_path / "teacher_cache_meta.json", meta)
    return meta


@torch.no_grad()
def _stream_variable_length_sequences(
    model_or_path: nn.Module | str | Path,
    sequences: Sequence[Tensor],
    *,
    device: torch.device,
    compute_dtype: torch.dtype,
    cal_state: dict[str, Any] | None = None,
    on_layer_done: Callable[[int, list[Tensor], nn.Module | None, nn.Module], None] | None = None,
    revision: str | None = None,
) -> tuple[list[Tensor], nn.Module | None, nn.Module, int]:
    """Stream variable-length 1D token sequences layer-by-layer (< 4 GB VRAM on 30B-A3B).

    Returns ``(final_hidden_list_cpu, final_norm, lm_head, num_layers)`` where
    ``final_norm`` and ``lm_head`` are on ``device`` (caller should delete when done).
    If ``on_layer_done`` is provided, calls ``on_layer_done(li, hidden_list, final_norm, lm_head)``
    after every decoder layer ``li = 0..num_layers-1``.
    """
    dev = torch.device(device)
    strip_set: set[int] = set()
    if cal_state is not None:
        s_c, e_c = int(cal_state["strip_layer_range"][0]), int(cal_state["strip_layer_range"][1])
        strip_set = set(range(s_c, e_c + 1))

    if isinstance(model_or_path, nn.Module):
        hf_model = model_or_path
        was_training = hf_model.training
        hf_model.eval()
        try:
            layers = _get_decoder_layers(hf_model)
            num_layers = len(layers)
            base = _get_base_backbone(hf_model)
            cfg = getattr(base, "config", getattr(hf_model, "config", None))
            _, layer_types, sliding_window, attn_impl = _extract_slice_config_meta(cfg, list(range(num_layers)))
            rotary_emb = _get_rotary_emb(hf_model, base)
            rotary_has_lt = (
                rotary_emb is not None
                and "layer_type" in inspect.signature(rotary_emb.forward).parameters
            )
            embed = hf_model.get_input_embeddings()
            embed_dtype = next(embed.parameters()).dtype
            final_norm = _get_final_norm(hf_model)
            lm_head = _get_lm_head(hf_model)

            hidden_list = [
                embed(seq.to(device=dev, dtype=torch.long).unsqueeze(0)).detach().cpu()
                for seq in sequences
            ]
            for li in range(num_layers):
                lyr = layers[li]
                pset = frozenset(inspect.signature(lyr.forward).parameters.keys())
                lt = layer_types[li]
                for si in range(len(hidden_list)):
                    h = hidden_list[si].to(device=dev, dtype=embed_dtype)
                    h_out = _run_single_layer_forward(
                        lyr,
                        h,
                        rotary_emb=rotary_emb,
                        rotary_has_layer_type=rotary_has_lt,
                        layer_type=lt,
                        sliding_window=sliding_window,
                        attn_impl=attn_impl,
                        pset=pset,
                    )
                    hidden_list[si] = h_out.detach().cpu()
                if on_layer_done is not None:
                    on_layer_done(li, hidden_list, final_norm, lm_head)
            return hidden_list, final_norm, lm_head, num_layers
        finally:
            if was_training:
                hf_model.train()

    from transformers import AutoModelForCausalLM

    top_cfg, text_cfg, num_layers = _open_streaming_model_meta(
        model_or_path, dev=dev, attn_impl="sdpa", revision=revision
    )
    with _SafetensorsCheckpoint(
        model_or_path,
        revision=revision,
        needed_layer_indices=list(range(num_layers)),
        include_embeddings=True,
        needed_prefixes=["lm_head.", "embed_out.", "output."],
    ) as ckpt:
        with torch.device("meta"):
            model_meta = AutoModelForCausalLM.from_config(top_cfg)
        base_meta = _get_base_backbone(model_meta)
        layers_meta = _get_layers_from_base(base_meta)
        layer_cls = type(layers_meta[0])
        embed_meta = model_meta.get_input_embeddings()
        _, layer_types, sliding_window, _ = _extract_slice_config_meta(text_cfg, list(range(num_layers)))

        embed = _load_embed_tokens(ckpt, embed_meta, compute_dtype).to(device=dev)
        embed.eval()
        hidden_list = [
            embed(seq.to(device=dev, dtype=torch.long).unsqueeze(0)).detach().cpu()
            for seq in sequences
        ]
        del embed
        _cleanup_cuda()

        rot_holder = _locate_attr_holder([base_meta, model_meta], ("rotary_emb", "rotary_embeddings"))
        rotary_emb = None
        if rot_holder is not None:
            rotary_cls = type(rot_holder[2])
            rotary_emb = rotary_cls(text_cfg).to(device=dev)
            for bname, buf in list(rotary_emb.named_buffers(recurse=False)):
                if buf.is_floating_point() and buf.dtype != torch.float32:
                    setattr(rotary_emb, bname, buf.to(dtype=torch.float32))
        rotary_has_lt = (
            rotary_emb is not None
            and "layer_type" in inspect.signature(rotary_emb.forward).parameters
        )

        # Keep final_norm + lm_head (~622 MB) on GPU only if needed per-layer (logit lens)
        final_norm: nn.Module | None = None
        lm_head: nn.Module | None = None
        if on_layer_done is not None:
            final_norm, lm_head = _materialize_final_norm_and_lm_head(
                ckpt, model_meta, base_meta, top_cfg, text_cfg, embed_meta, compute_dtype, dev, cal_state=cal_state
            )

        for li in range(num_layers):
            lyr = _load_single_layer(
                ckpt, text_cfg, layer_cls, li, compute_dtype, zero_mlp=(li in strip_set)
            ).to(device=dev)
            if cal_state is not None:
                _apply_cal_state_to_single_layer(lyr, li, cal_state, dev)
            lyr.eval()
            pset = frozenset(inspect.signature(lyr.forward).parameters.keys())
            lt = layer_types[li]
            try:
                for si in range(len(hidden_list)):
                    h = hidden_list[si].to(device=dev, dtype=compute_dtype)
                    h_out = _run_single_layer_forward(
                        lyr,
                        h,
                        rotary_emb=rotary_emb,
                        rotary_has_layer_type=rotary_has_lt,
                        layer_type=lt,
                        sliding_window=sliding_window,
                        attn_impl="sdpa",
                        pset=pset,
                    )
                    hidden_list[si] = h_out.detach().cpu()
            finally:
                del lyr
                if (li + 1) % 4 == 0:
                    _cleanup_cuda()
                elif dev.type == "cuda":
                    torch.cuda.empty_cache()

            if on_layer_done is not None:
                assert lm_head is not None
                on_layer_done(li, hidden_list, final_norm, lm_head)

        del rotary_emb
        if lm_head is None:
            final_norm, lm_head = _materialize_final_norm_and_lm_head(
                ckpt, model_meta, base_meta, top_cfg, text_cfg, embed_meta, compute_dtype, dev, cal_state=cal_state
            )
        return hidden_list, final_norm, lm_head, num_layers


@torch.no_grad()
def evaluate_anti_confound_streaming(
    model_or_path: nn.Module | str | Path,
    tok: Any | None,
    device: torch.device | str,
    *,
    compute_dtype: torch.dtype = torch.bfloat16,
    cal_state: dict[str, Any] | None = None,
    trivia_items: Sequence[tuple[str, str]] = CURATED_ROM_TRIVIA_100,
    mcq_specs: Sequence[dict[str, Any]] = STEM_MCQ_60,
    revision: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run BOTH ``evaluate_trivia_0shot_and_2shot`` and ``evaluate_stem_cloze_and_mcq`` in ONE
    single layer-by-layer streaming pass (< 4 GB peak VRAM on 30B-A3B, bit-exact with in-memory!).
    """
    dev = torch.device(device)
    if isinstance(model_or_path, nn.Module):
        vocab_size = _get_vocab_size(model_or_path)
    else:
        from transformers import AutoConfig

        cfg = AutoConfig.from_pretrained(str(model_or_path), revision=revision)
        tcfg = cfg.get_text_config() if hasattr(cfg, "get_text_config") else getattr(cfg, "text_config", cfg)
        vocab_size = int(tcfg.vocab_size)

    primary_blank_id, blank_ids = _resolve_blank_token_ids(tok, vocab_size)
    zero_items, two_items = _build_trivia_items_pair(tok, vocab_size, trivia_items=trivia_items)
    mcq_items = _build_stem_mcq_items(tok, vocab_size, mcq_specs=mcq_specs)
    cloze_items = _build_stem_cloze_items(tok, vocab_size, mcq_specs=mcq_specs)

    all_seqs: list[Tensor] = []
    # 1. Trivia 0-shot
    t0_spans: list[tuple[int, int]] = []
    for it in zero_items:
        m = len(it.target_ids)
        seq = it.prefix_ids if m == 1 else torch.cat([it.prefix_ids, torch.tensor(it.target_ids[:-1], dtype=torch.long)])
        t0_spans.append((len(all_seqs), m))
        all_seqs.append(seq)
    # 2. Trivia 2-shot
    t2_spans: list[tuple[int, int]] = []
    for it in two_items:
        m = len(it.target_ids)
        seq = it.prefix_ids if m == 1 else torch.cat([it.prefix_ids, torch.tensor(it.target_ids[:-1], dtype=torch.long)])
        t2_spans.append((len(all_seqs), m))
        all_seqs.append(seq)
    # 3. STEM MCQ
    mcq_indices: list[int] = []
    for it in mcq_items:
        mcq_indices.append(len(all_seqs))
        all_seqs.append(it.prefix_ids)
    # 4. STEM Cloze
    cloze_spans: list[dict[str, tuple[int, int]]] = []
    for it in cloze_items:
        mp: dict[str, tuple[int, int]] = {}
        for L in ("A", "B", "C", "D"):
            tf_inp, opt_toks = it.option_inputs[L]
            mp[L] = (len(all_seqs), len(opt_toks))
            all_seqs.append(tf_inp)
        cloze_spans.append(mp)

    hidden_list, final_norm, lm_head, _ = _stream_variable_length_sequences(
        model_or_path,
        all_seqs,
        device=dev,
        compute_dtype=compute_dtype,
        cal_state=cal_state,
        revision=revision,
    )
    proj_dtype = next(lm_head.parameters()).dtype

    def _project_tail(seq_idx: int, keep_m: int) -> Tensor:
        h = hidden_list[seq_idx][:, -keep_m:, :].to(device=dev, dtype=proj_dtype)
        if final_norm is not None:
            h = final_norm(h)
        return lm_head(h)[0].float().cpu()

    try:
        t0_logits = [_project_tail(si, m) for si, m in t0_spans]
        t2_logits = [_project_tail(si, m) for si, m in t2_spans]

        res_0 = _score_trivia_logits_list(zero_items, t0_logits, tok, blank_ids, primary_blank_id)
        res_2 = _score_trivia_logits_list(two_items, t2_logits, tok, blank_ids, primary_blank_id)
        trivia_res = {
            "zero_shot": res_0,
            "two_shot": res_2,
            "two_shot_prefix": TRIVIA_2SHOT_PREFIX,
            "two_shot_examples": [list(p) for p in TRIVIA_2SHOT_EXAMPLES],
            "primary_blank_token_id": primary_blank_id,
            "blank_token_ids": list(blank_ids),
            "delta_2shot_minus_0shot_acc": float(res_2["top1_acc"] - res_0["top1_acc"]),
            "delta_2shot_minus_0shot_blank_rate": float(res_2["blank_token_rate"] - res_0["blank_token_rate"]),
        }

        # Score STEM MCQ directly from projected last-token logits
        letters = ("A", "B", "C", "D")
        c_comb = c_sp = c_un = 0
        s_ok = s_bad = None
        for item, si in zip(mcq_items, mcq_indices):
            logits = _project_tail(si, 1)[0]
            if not torch.isfinite(logits).all():
                raise RuntimeError("Non-finite logits in streamed STEM_MCQ_60")
            lp = F.log_softmax(logits, dim=-1)
            sp_s = {L: float(lp[int(item.option_spaced_ids[L][0])].item()) for L in letters}
            un_s = {L: float(lp[int(item.option_unspaced_ids[L][0])].item()) for L in letters}
            cb_s = {L: float(torch.logaddexp(torch.tensor(sp_s[L]), torch.tensor(un_s[L])).item()) for L in letters}
            pred_cb = max(letters, key=lambda L: cb_s[L])
            pred_sp = max(letters, key=lambda L: sp_s[L])
            pred_un = max(letters, key=lambda L: un_s[L])
            ok = pred_cb == item.answer_letter
            c_comb += int(ok)
            c_sp += int(pred_sp == item.answer_letter)
            c_un += int(pred_un == item.answer_letter)
            if (ok and s_ok is None) or ((not ok) and s_bad is None):
                top_tok = int(logits.argmax().item())
                rec = {
                    "prompt": item.prompt_text,
                    "target_letter": item.answer_letter,
                    "pred_letter": pred_cb,
                    "pred_top1_token": _decode_single(tok, top_tok) if tok is not None else str(top_tok),
                    "letter_probs": {
                        **{f" {L}": float(math.exp(sp_s[L])) for L in letters},
                        **{L: float(math.exp(un_s[L])) for L in letters},
                    },
                }
                if ok and s_ok is None:
                    s_ok = rec
                if (not ok) and s_bad is None:
                    s_bad = rec
        n_mcq = max(len(mcq_items), 1)
        mcq_res = {
            "acc": float(c_comb / float(n_mcq)),
            "spaced_acc": float(c_sp / float(n_mcq)),
            "unspaced_acc": float(c_un / float(n_mcq)),
            "n_items": int(len(mcq_items)),
            "samples": {"correct": s_ok, "wrong": s_bad},
        }

        opt_logits_list = [
            {L: _project_tail(mp[L][0], mp[L][1]) for L in letters}
            for mp in cloze_spans
        ]
        cloze_res = _score_stem_cloze_from_option_logits(cloze_items, opt_logits_list)
        stem_res = {
            "mcq": mcq_res,
            "cloze": cloze_res,
            "stem_mcq_acc": float(mcq_res["acc"]),
            "stem_cloze_acc": float(cloze_res["stem_cloze_acc"]),
            "delta_cloze_minus_mcq": float(cloze_res["stem_cloze_acc"] - mcq_res["acc"]),
        }
        return trivia_res, stem_res
    finally:
        if not isinstance(model_or_path, nn.Module):
            del final_norm, lm_head
        del hidden_list
        _cleanup_cuda()


# ---------------------------------------------------------------------------
# Phase 4: White-Box Logit-Lens Factual Disinhibition Trajectory
# ---------------------------------------------------------------------------

def select_representative_trivia_items(
    n_items: int = 40,
    trivia_items: Sequence[tuple[str, str]] = CURATED_ROM_TRIVIA_100,
) -> list[tuple[int, str, str]]:
    """Deterministically select ``n_items`` stratified items across all domains of ``trivia_items``."""
    total = len(trivia_items)
    eff_n = max(1, min(int(n_items), total))
    indices = [int(i * total // eff_n) for i in range(eff_n)]
    return [(idx, trivia_items[idx][0], trivia_items[idx][1]) for idx in indices]


def _accumulate_logit_lens_layer_stats(
    h_last_batch: Tensor,  # [N_items, H]
    gold_ids: Sequence[int],
    final_norm: nn.Module | None,
    lm_head: nn.Module,
    tokenizer: Any | None,
    primary_blank_id: int | None,
    blank_ids: Sequence[int],
) -> dict[str, float]:
    """Project last-token residual states ``[N_items, H]`` through ``final_norm + lm_head``."""
    proj_dtype = next(lm_head.parameters()).dtype
    h = h_last_batch.to(dtype=proj_dtype)
    if final_norm is not None:
        h = final_norm(h)
    logits = lm_head(h).float()  # [N, V]
    if not torch.isfinite(logits).all():
        raise RuntimeError("Non-finite logits in logit-lens projection")

    log_probs = F.log_softmax(logits, dim=-1)
    probs = torch.exp(log_probs)
    n = int(logits.shape[0])

    gold_t = torch.tensor(gold_ids, device=logits.device, dtype=torch.long)
    p_gold = probs[torch.arange(n, device=logits.device), gold_t]
    preds = logits.argmax(dim=-1)
    top1_gold = (preds == gold_t).float()

    # 1-based rank of gold token
    gold_scores = logits[torch.arange(n, device=logits.device), gold_t].unsqueeze(-1)
    gold_ranks = (logits > gold_scores).sum(dim=-1).float() + 1.0

    # Entropy
    ent = -(probs * log_probs.clamp(min=-80.0)).sum(dim=-1)

    if primary_blank_id is not None:
        p_blank = probs[:, int(primary_blank_id)]
    else:
        p_blank = torch.zeros(n, device=logits.device, dtype=torch.float32)

    if blank_ids:
        b_idx = torch.tensor(blank_ids, device=logits.device, dtype=torch.long)
        p_blank_any = probs.index_select(1, b_idx).sum(dim=-1)
    else:
        p_blank_any = torch.zeros(n, device=logits.device, dtype=torch.float32)

    pred_list = preds.tolist()
    if tokenizer is not None:
        top1_blank_rate = float(
            sum(1 for pid in pred_list if is_blank_prediction(_decode_single(tokenizer, int(pid)))) / float(n)
        )
    else:
        b_set = set(blank_ids)
        top1_blank_rate = float(sum(1 for pid in pred_list if int(pid) in b_set) / float(n))

    return {
        "mean_p_gold": float(p_gold.mean().item()),
        "mean_p_blank": float(p_blank.mean().item()),
        "mean_p_blank_any": float(p_blank_any.mean().item()),
        "top1_gold_acc": float(top1_gold.mean().item()),
        "top1_blank_rate": float(top1_blank_rate),
        "mean_gold_rank": float(gold_ranks.mean().item()),
        "mean_entropy": float(ent.mean().item()),
    }


def _pack_logit_lens_trajectory(
    n_layers: int,
    stats_0: list[dict[str, float]],
    stats_2: list[dict[str, float]],
    *,
    selected_indices: Sequence[int],
    primary_blank_id: int | None,
    blank_ids: Sequence[int],
    streamed: bool,
) -> dict[str, Any]:
    keys = (
        "mean_p_gold",
        "mean_p_blank",
        "mean_p_blank_any",
        "top1_gold_acc",
        "top1_blank_rate",
        "mean_gold_rank",
        "mean_entropy",
    )

    def _transpose(stats: list[dict[str, float]]) -> dict[str, Any]:
        traj = {k: [float(stats[li][k]) for li in range(n_layers)] for k in keys}
        peak_gold_l = int(max(range(n_layers), key=lambda li: traj["mean_p_gold"][li]))
        peak_blank_l = int(max(range(n_layers), key=lambda li: traj["mean_p_blank"][li]))
        return {
            **traj,
            "peak_gold_layer": peak_gold_l,
            "peak_gold_prob": float(traj["mean_p_gold"][peak_gold_l]),
            "final_gold_prob": float(traj["mean_p_gold"][-1]),
            "final_top1_gold_acc": float(traj["top1_gold_acc"][-1]),
            "peak_blank_layer": peak_blank_l,
            "peak_blank_prob": float(traj["mean_p_blank"][peak_blank_l]),
            "final_blank_prob": float(traj["mean_p_blank"][-1]),
            "final_top1_blank_rate": float(traj["top1_blank_rate"][-1]),
        }

    return {
        "n_layers": int(n_layers),
        "n_items": int(len(selected_indices)),
        "selected_trivia_indices": [int(i) for i in selected_indices],
        "primary_blank_token_id": primary_blank_id,
        "blank_token_ids": list(blank_ids),
        "streamed": bool(streamed),
        "zero_shot": _transpose(stats_0),
        "two_shot": _transpose(stats_2),
    }


@torch.no_grad()
def compute_logit_lens_trivia(
    hf_model: nn.Module,
    tokenizer: Any | None,
    device: torch.device | str,
    *,
    n_items: int = 40,
    trivia_items: Sequence[tuple[str, str]] = CURATED_ROM_TRIVIA_100,
    seed: int = 17042,
) -> dict[str, Any]:
    """In-memory logit-lens trajectory across all layers ``ell = 0..n_layers-1``."""
    dev = torch.device(device)
    vocab_size = _get_vocab_size(hf_model)
    layers = _get_decoder_layers(hf_model)
    n_layers = len(layers)
    final_norm = _get_final_norm(hf_model)
    lm_head = _get_lm_head(hf_model)

    rep = select_representative_trivia_items(n_items=n_items, trivia_items=trivia_items)
    sub_pairs = [(p, a) for _, p, a in rep]
    sel_indices = [idx for idx, _, _ in rep]
    zero_items, two_items = _build_trivia_items_pair(tokenizer, vocab_size, trivia_items=sub_pairs, seed=seed)
    if tokenizer is None:
        sel_indices = sel_indices[: len(zero_items)]
    primary_blank_id, blank_ids = _resolve_blank_token_ids(tokenizer, vocab_size)

    was_training = hf_model.training
    hf_model.eval()
    try:
        def _collect_mode_stats(items: Sequence[MultiTokenBenchmarkItem]) -> list[dict[str, float]]:
            per_layer_h: list[list[Tensor]] = [[] for _ in range(n_layers)]
            handles = []
            for li in range(n_layers):
                def _make_hook(layer_idx: int):
                    def _hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
                        h = out[0] if isinstance(out, tuple) else out
                        per_layer_h[layer_idx].append(h[:, -1, :].detach().cpu())
                    return _hook
                handles.append(layers[li].register_forward_hook(_make_hook(li)))

            try:
                for it in items:
                    inp = it.prefix_ids.to(device=dev, dtype=torch.long).unsqueeze(0)
                    _forward_logits_17b(hf_model, inp, logits_to_keep=1)
            finally:
                for hdl in handles:
                    hdl.remove()

            gold_ids = [int(it.target_ids[0]) for it in items]
            stats: list[dict[str, float]] = []
            for li in range(n_layers):
                h_cat = torch.cat(per_layer_h[li], dim=0).to(device=dev)  # [N, H]
                stats.append(
                    _accumulate_logit_lens_layer_stats(
                        h_cat, gold_ids, final_norm, lm_head, tokenizer, primary_blank_id, blank_ids
                    )
                )
            return stats

        stats_0 = _collect_mode_stats(zero_items)
        stats_2 = _collect_mode_stats(two_items)
    finally:
        if was_training:
            hf_model.train()

    return _pack_logit_lens_trajectory(
        n_layers,
        stats_0,
        stats_2,
        selected_indices=sel_indices,
        primary_blank_id=primary_blank_id,
        blank_ids=blank_ids,
        streamed=False,
    )


@torch.no_grad()
def compute_logit_lens_trivia_streaming(
    model_or_path: nn.Module | str | Path,
    tokenizer: Any | None,
    device: torch.device | str,
    *,
    n_items: int = 40,
    trivia_items: Sequence[tuple[str, str]] = CURATED_ROM_TRIVIA_100,
    compute_dtype: torch.dtype = torch.bfloat16,
    cal_state: dict[str, Any] | None = None,
    seed: int = 17042,
    revision: str | None = None,
) -> dict[str, Any]:
    """Layer-by-layer streaming logit-lens trajectory (< 4 GB peak VRAM on 30B-A3B!)."""
    dev = torch.device(device)
    if isinstance(model_or_path, nn.Module):
        vocab_size = _get_vocab_size(model_or_path)
    else:
        from transformers import AutoConfig

        cfg = AutoConfig.from_pretrained(str(model_or_path), revision=revision)
        tcfg = cfg.get_text_config() if hasattr(cfg, "get_text_config") else getattr(cfg, "text_config", cfg)
        vocab_size = int(tcfg.vocab_size)

    rep = select_representative_trivia_items(n_items=n_items, trivia_items=trivia_items)
    sub_pairs = [(p, a) for _, p, a in rep]
    sel_indices = [idx for idx, _, _ in rep]
    zero_items, two_items = _build_trivia_items_pair(tokenizer, vocab_size, trivia_items=sub_pairs, seed=seed)
    if tokenizer is None:
        sel_indices = sel_indices[: len(zero_items)]
    primary_blank_id, blank_ids = _resolve_blank_token_ids(tokenizer, vocab_size)

    n0 = len(zero_items)
    all_seqs = [it.prefix_ids for it in zero_items] + [it.prefix_ids for it in two_items]
    gold_0 = [int(it.target_ids[0]) for it in zero_items]
    gold_2 = [int(it.target_ids[0]) for it in two_items]

    stats_0: list[dict[str, float]] = []
    stats_2: list[dict[str, float]] = []

    def _on_layer(li: int, hidden_list: list[Tensor], final_norm: nn.Module | None, lm_head: nn.Module) -> None:
        del li
        h0 = torch.cat([hidden_list[i][:, -1, :] for i in range(n0)], dim=0).to(device=dev)
        h2 = torch.cat([hidden_list[n0 + i][:, -1, :] for i in range(len(two_items))], dim=0).to(device=dev)
        stats_0.append(
            _accumulate_logit_lens_layer_stats(h0, gold_0, final_norm, lm_head, tokenizer, primary_blank_id, blank_ids)
        )
        stats_2.append(
            _accumulate_logit_lens_layer_stats(h2, gold_2, final_norm, lm_head, tokenizer, primary_blank_id, blank_ids)
        )

    hidden_list, final_norm, lm_head, num_layers = _stream_variable_length_sequences(
        model_or_path,
        all_seqs,
        device=dev,
        compute_dtype=compute_dtype,
        cal_state=cal_state,
        on_layer_done=_on_layer,
        revision=revision,
    )
    if not isinstance(model_or_path, nn.Module):
        del final_norm, lm_head
    del hidden_list
    _cleanup_cuda()

    return _pack_logit_lens_trajectory(
        num_layers,
        stats_0,
        stats_2,
        selected_indices=sel_indices,
        primary_blank_id=primary_blank_id,
        blank_ids=blank_ids,
        streamed=True,
    )


# ---------------------------------------------------------------------------
# Phase 1 Runner: arch_induction_probes
# ---------------------------------------------------------------------------

def _find_existing_qwen3_probe(args: argparse.Namespace, cal_state_dir: Path) -> Path | None:
    if args.dry:
        return None
    candidates: list[Path] = []
    if args.existing_qwen3_probe:
        candidates.append(Path(args.existing_qwen3_probe))
    candidates.append(cal_state_dir / "qwen3_30b_english_probe.json")
    default_repo_probe = (
        Path(__file__).resolve().parents[1]
        / "results"
        / "exp17b_stage0_q3"
        / "stage0b_qwen3"
        / "qwen3_30b_english_probe.json"
    )
    candidates.append(default_repo_probe)
    for cand in candidates:
        if _is_valid_json(cand):
            data = _read_json(cand)
            if "n_layers" in data and "heads" in data:
                return cand
    return None


def _run_phase_arch_induction_probes(
    out_dir: Path,
    cal_state_dir: Path,
    device: torch.device,
    dtype: torch.dtype,
    args: argparse.Namespace,
    run_start_ts: float,
    keep_qwen3_cache: bool,
) -> dict[str, Any]:
    t0 = time.time()
    phase_dir = out_dir / "arch_induction_probes"
    phase_dir.mkdir(parents=True, exist_ok=True)
    passages = load_wikitext_passages()
    vram_gb = _get_gpu_vram_gb(device)
    dry_layers_map = {"qwen3_8b": 4, "qwen3_14b": 8, "olmoe_1b_7b": 4, "qwen3_30b_a3b": 8}

    models_out: dict[str, Any] = {}
    for tag, repo_id, arch_family in ARCH_PROBE_MODELS:
        if tag == "qwen3_30b_a3b":
            repo_id = str(args.qwen3_repo)
        res_path = phase_dir / f"{tag}.json"
        if args.resume and _is_valid_json(res_path):
            print(f"[Exp17B-Pivot:arch_induction_probes] Resuming: skipping {tag}", flush=True)
            models_out[tag] = _read_json(res_path)
            continue

        _check_watchdog(run_start_ts, args.max_minutes, f"arch_induction_probes:{tag}")

        # Fast path: reuse existing Qwen3-30B-A3B probe JSON if already present!
        if tag == "qwen3_30b_a3b":
            existing_probe = _find_existing_qwen3_probe(args, cal_state_dir)
            if existing_probe is not None:
                print(
                    f"[Exp17B-Pivot:arch_induction_probes] Reusing existing Qwen3-30B probe: {existing_probe}",
                    flush=True,
                )
                raw_probe = _read_json(existing_probe)
                summary_rec = summarize_induction_shell_anatomy(
                    raw_probe, model_id=repo_id, arch_family=arch_family, source=f"reused:{existing_probe.name}"
                )
                _save_and_sync_json(res_path, summary_rec, out_dir, args.s3_sync_prefix)
                models_out[tag] = summary_rec
                continue

        print(f"[Exp17B-Pivot:arch_induction_probes] Probing {tag} ({repo_id})...", flush=True)

        # If Qwen3-30B-A3B doesn't fit in VRAM, stream layer-by-layer via probe_english_heads_streamed!
        if not args.dry and tag == "qwen3_30b_a3b" and vram_gb < 70.0:
            from transformers import AutoConfig, AutoTokenizer
            from studies.borrowed_geometry.lib.mechanistic import probe_english_heads_streamed

            tok = AutoTokenizer.from_pretrained(repo_id)
            cfg = AutoConfig.from_pretrained(repo_id)
            tcfg = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg
            n_layers = int(tcfg.num_hidden_layers)
            raw_stream = probe_english_heads_streamed(
                repo_id,
                tok,
                list(range(n_layers)),
                device=device,
                compute_dtype=dtype,
                n_passages=32,
                repeat_len=40,
            )
            heads = list(raw_stream["heads"])
            top8 = sorted(heads, key=lambda r: float(r["induction"]), reverse=True)[:8]
            l_peak = int(round(statistics.median([int(h["layer"]) for h in top8]))) if top8 else n_layers // 2
            probe_res = {
                "n_layers": n_layers,
                "l_ind_peak": l_peak,
                "top8_induction_heads": top8,
                "heads": heads,
            }
            summary_rec = summarize_induction_shell_anatomy(
                probe_res, model_id=repo_id, arch_family=arch_family, source="streamed"
            )
            _save_and_sync_json(res_path, summary_rec, out_dir, args.s3_sync_prefix)
            models_out[tag] = summary_rec
            _cleanup_cuda()
            if not keep_qwen3_cache:
                _maybe_evict(repo_id, tag, args.dry, args.no_evict)
            continue

        model, tokenizer, _ = _load_model_and_tokenizer(
            repo_id,
            strip_layer_range=None,
            device=device,
            dtype=dtype,
            dry=args.dry,
            seed=args.seed + len(models_out) * 17,
            dry_n_layers=dry_layers_map.get(tag, 6),
        )
        completed_tag = False
        try:
            probe_res = probe_model_induction_depths(
                model,
                tokenizer,
                passages,
                device=device,
                n_passages=4 if args.dry else 32,
                repeat_len=10 if args.dry else 40,
            )
            summary_rec = summarize_induction_shell_anatomy(
                probe_res, model_id=repo_id, arch_family=arch_family, source="live"
            )
            _save_and_sync_json(res_path, summary_rec, out_dir, args.s3_sync_prefix)
            models_out[tag] = summary_rec
            completed_tag = True
        finally:
            del model
            _cleanup_cuda()
            if completed_tag and not (tag == "qwen3_30b_a3b" and keep_qwen3_cache):
                _maybe_evict(repo_id, tag, args.dry, args.no_evict)

    payload = {
        "phase": "arch_induction_probes",
        "dry": bool(args.dry),
        "elapsed_sec": float(time.time() - t0),
        "models": models_out,
    }
    _save_and_sync_json(out_dir / "arch_induction_probes.json", payload, out_dir, args.s3_sync_prefix)
    return payload


# ---------------------------------------------------------------------------
# Phase 2 Runner: anti_confound_sym
# ---------------------------------------------------------------------------

def _resolve_cal_state_path(cal_state_dir: Path, k: int) -> Path:
    return cal_state_dir / f"cal_state_K{k}_bias_only.pt"


def _run_phase_anti_confound_sym(
    out_dir: Path,
    cal_state_dir: Path,
    device: torch.device,
    dtype: torch.dtype,
    args: argparse.Namespace,
    run_start_ts: float,
) -> dict[str, Any]:
    t0 = time.time()
    phase_dir = out_dir / "anti_confound_sym"
    phase_dir.mkdir(parents=True, exist_ok=True)

    repo_id = str(args.qwen3_repo)
    vram_gb = _get_gpu_vram_gb(device)
    n_layers_expected = 6 if args.dry else 48
    k_list = [0, 2, 4] if args.dry else _parse_int_csv(args.k_list)
    tokenizer = _load_tokenizer_only(repo_id, args.dry)

    results_by_k: dict[str, Any] = {}
    skipped_k: dict[str, str] = {}

    for k in k_list:
        k_path = phase_dir / f"sym_K{k}.json"
        if args.resume and _is_valid_json(k_path):
            print(f"[Exp17B-Pivot:anti_confound_sym] Resuming: skipping completed K={k}", flush=True)
            results_by_k[str(k)] = _read_json(k_path)
            continue

        _check_watchdog(run_start_ts, args.max_minutes, f"anti_confound_sym:K{k}")
        strip_range = _centered_strip_range(n_layers_expected, k)

        # VRAM gate for K=0 and large K (e.g. K=8 on 48 GB L40S)
        est_gb = 0.0 if args.dry else _estimated_qwen3_30b_gb_bf16(k)
        use_streaming = False
        if not args.dry and device.type == "cuda":
            if k == 0 and vram_gb < 64.0:
                if args.include_k0:
                    use_streaming = True
                else:
                    msg = f"Skipped K=0: GPU VRAM {vram_gb:.1f} GB < 64.0 GB (pass --include-k0 to stream)"
                    print(f"[Exp17B-Pivot:anti_confound_sym] {msg}", flush=True)
                    skipped_k[str(k)] = msg
                    continue
            elif k > 0 and est_gb > (vram_gb - 3.5):
                if args.no_stream_large_k:
                    msg = f"Skipped K={k}: est {est_gb:.1f} GB > VRAM {vram_gb:.1f} GB (--no-stream-large-k)"
                    print(f"[Exp17B-Pivot:anti_confound_sym] {msg}", flush=True)
                    skipped_k[str(k)] = msg
                    continue
                use_streaming = True

        # Load saved Stage-0B-2 cal_state for K > 0 (zero recalibration!)
        cal_state: dict[str, Any] | None = None
        cal_state_src = "intact"
        if k > 0:
            cpath = _resolve_cal_state_path(cal_state_dir, k)
            if _is_valid_pt(cpath):
                cal_state = torch.load(cpath, map_location="cpu", weights_only=True)
                cal_state_src = str(cpath)
            elif args.dry:
                cal_state_src = "dry_zero_mlp"
            else:
                raise FileNotFoundError(
                    f"[Exp17B-Pivot:anti_confound_sym] Missing saved Stage-0B-2 calibration state: {cpath}. "
                    "Pass --cal-state-dir or --s3-cal-prefix s3://pg-lineage-769063704696/results/exp17b_stage0_q3/stage0b_qwen3/"
                )

        if use_streaming:
            print(
                f"[Exp17B-Pivot:anti_confound_sym] Streaming K={k} (est {est_gb:.1f} GB on {vram_gb:.1f} GB GPU)...",
                flush=True,
            )
            trivia_res, stem_res = evaluate_anti_confound_streaming(
                repo_id,
                tokenizer,
                device,
                compute_dtype=dtype,
                cal_state=cal_state,
            )
            loaded_gb = float(est_gb)
        else:
            print(
                f"[Exp17B-Pivot:anti_confound_sym] Evaluating K={k} in-memory (strip={strip_range})...",
                flush=True,
            )
            model, tok_loaded, meta = _load_model_and_tokenizer(
                repo_id,
                strip_layer_range=strip_range,
                device=device,
                dtype=dtype,
                dry=args.dry,
                seed=args.seed,
            )
            loaded_gb = float(meta["loaded_gb_bf16"])
            try:
                if cal_state is not None:
                    apply_calibration_state(model, cal_state, device=device)
                trivia_res = evaluate_trivia_0shot_and_2shot(model, tok_loaded, device)
                stem_res = evaluate_stem_cloze_and_mcq(model, tok_loaded, device)
            finally:
                del model
                _cleanup_cuda()

        rec = {
            "model_id": repo_id,
            "k_stripped": int(k),
            "strip_range": list(strip_range) if strip_range is not None else None,
            "loaded_gb_bf16": loaded_gb,
            "cal_state_source": cal_state_src,
            "eval_mode": "streamed" if use_streaming else "in_memory",
            "trivia": trivia_res,
            "stem": stem_res,
            "summary": {
                "trivia_0shot_acc": float(trivia_res["zero_shot"]["top1_acc"]),
                "trivia_0shot_blank_rate": float(trivia_res["zero_shot"]["blank_token_rate"]),
                "trivia_2shot_acc": float(trivia_res["two_shot"]["top1_acc"]),
                "trivia_2shot_blank_rate": float(trivia_res["two_shot"]["blank_token_rate"]),
                "stem_mcq_acc": float(stem_res["stem_mcq_acc"]),
                "stem_cloze_acc": float(stem_res["stem_cloze_acc"]),
            },
        }
        _save_and_sync_json(k_path, rec, out_dir, args.s3_sync_prefix)
        results_by_k[str(k)] = rec

    payload = {
        "phase": "anti_confound_sym",
        "model_id": repo_id,
        "dry": bool(args.dry),
        "gpu_vram_gb": None if not math.isfinite(vram_gb) else float(vram_gb),
        "elapsed_sec": float(time.time() - t0),
        "results_by_k": results_by_k,
        "skipped_k": skipped_k,
    }
    _save_and_sync_json(out_dir / "anti_confound_sym.json", payload, out_dir, args.s3_sync_prefix)
    return payload


# ---------------------------------------------------------------------------
# Phase 3 Runner: asymmetric_carves
# ---------------------------------------------------------------------------

def _ensure_teacher_cache(
    *,
    repo_id: str,
    tokenizer: Any | None,
    vocab_size: int,
    cal_passages: Sequence[str],
    needed_exit_layers: list[int],
    teacher_cache_dir: Path,
    out_dir: Path,
    device: torch.device,
    dtype: torch.dtype,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Load existing teacher_cache if available, else create via in-memory (>= 70 GB) or streaming (< 70 GB)."""
    teacher_cache_dir.mkdir(parents=True, exist_ok=True)
    meta_path = teacher_cache_dir / "teacher_cache_meta.json"

    if args.s3_teacher_prefix and not _is_valid_json(meta_path):
        _s3_pull_prefix(args.s3_teacher_prefix, teacher_cache_dir)

    if _is_valid_json(meta_path):
        tc = _read_json(meta_path)
        tc["out_dir"] = str(teacher_cache_dir)
        ids_p = _resolve_cache_file(tc, tc["input_ids_path"], teacher_cache_dir)
        sp_p = _resolve_cache_file(tc, tc["sparse_logits_path"], teacher_cache_dir)
        if _is_valid_pt(ids_p) and _is_valid_pt(sp_p):
            print(f"[Exp17B-Pivot:asymmetric_carves] Reusing teacher_cache at {teacher_cache_dir}", flush=True)
            return tc

    n_chunks = 6 if args.dry else 256
    seq_len = 24 if args.dry else 256
    cal_chunks = make_wikitext_token_chunks(
        cal_passages, tokenizer, vocab_size, n_chunks=n_chunks, seq_len=seq_len, seed=args.seed
    )
    vram_gb = _get_gpu_vram_gb(device)

    if args.dry or vram_gb >= 70.0:
        print(
            f"[Exp17B-Pivot:asymmetric_carves] Caching Intact teacher targets in-memory (VRAM={vram_gb:.1f} GB)...",
            flush=True,
        )
        intact_model, _, _ = _load_model_and_tokenizer(
            repo_id, strip_layer_range=None, device=device, dtype=dtype, dry=args.dry, seed=args.seed
        )
        try:
            tc = cache_intact_teacher_targets(
                intact_model,
                cal_chunks,
                exit_layers=needed_exit_layers,
                out_dir=teacher_cache_dir,
                top_k=min(128, vocab_size),
                batch_size=2 if args.dry else 8,
                device=device,
            )
        finally:
            del intact_model
            _cleanup_cuda()
    else:
        print(
            f"[Exp17B-Pivot:asymmetric_carves] Caching Intact teacher targets via layer-by-layer streaming "
            f"(VRAM={vram_gb:.1f} GB < 70 GB, peak < 4 GB)...",
            flush=True,
        )
        tc = cache_intact_teacher_targets_streaming(
            repo_id,
            cal_chunks,
            exit_layers=needed_exit_layers,
            out_dir=teacher_cache_dir,
            top_k=min(128, vocab_size),
            batch_size=8,
            chunk_t=64,
            device=device,
            compute_dtype=dtype,
        )

    # Sync newly built teacher cache if inside out_dir and s3_sync_prefix is set
    if args.s3_sync_prefix:
        try:
            teacher_cache_dir.resolve().relative_to(out_dir.resolve())
            inside_out = True
        except ValueError:
            inside_out = False
        if inside_out:
            sync_files = ["teacher_cache_meta.json", "input_ids.pt", "sparse_logits_top128.pt"]
            for eh_rel in tc.get("exit_hidden_paths", {}).values():
                sync_files.append(Path(str(eh_rel)).name)
            for rel_f in dict.fromkeys(sync_files):
                fp = teacher_cache_dir / rel_f
                if fp.is_file():
                    _s3_upload_file(fp, args.s3_sync_prefix, str(fp.relative_to(out_dir)))
    return tc


def _has_exit_hidden_for_layer(teacher_cache: dict[str, Any], l_end: int) -> bool:
    eh_map = teacher_cache.get("exit_hidden_paths", {})
    raw = eh_map.get(str(l_end)) or eh_map.get(l_end)
    if raw is None:
        return False
    p = _resolve_cache_file(teacher_cache, raw)
    return _is_valid_pt(p)


def _run_phase_asymmetric_carves(
    out_dir: Path,
    teacher_cache_dir: Path,
    device: torch.device,
    dtype: torch.dtype,
    args: argparse.Namespace,
    run_start_ts: float,
) -> dict[str, Any]:
    t0 = time.time()
    phase_dir = out_dir / "asymmetric_carves"
    phase_dir.mkdir(parents=True, exist_ok=True)

    repo_id = str(args.qwen3_repo)
    spec_names = _parse_str_csv(args.asym_specs, [s.name for s in ASYMMETRIC_CARVE_SPECS])
    specs = [ASYM_SPECS_BY_NAME[n] for n in spec_names]

    passages = load_wikitext_passages()
    tokenizer = _load_tokenizer_only(repo_id, args.dry)
    vocab_size = 256 if args.dry else int(len(tokenizer))
    n_layers_expected = 6 if args.dry else 48
    n_items = 4 if args.dry else int(args.n_items)
    haystack_toks = 40 if args.dry else 450
    cal_steps = 4 if args.dry else int(args.cal_steps)
    cal_bs = 2 if args.dry else int(args.cal_batch_size)
    cal_mb = 2 if args.dry else int(args.cal_micro_batch)

    pools = extract_5way_bpe_clean_pools(
        tokenizer,
        vocab_size,
        n_cal=24 if args.dry else 96,
        n_eval=24 if args.dry else 96,
        n_world=24 if args.dry else 500,
        seed=args.seed,
    )
    suite = build_stage0b_benchmark_suite(
        tokenizer,
        vocab_size,
        pools=pools,
        wikitext_passages=passages,
        n_items=n_items,
        haystack_target_tokens=haystack_toks,
        include_hotpot_hf=False,
        seed=args.seed,
    )

    # Check if all specs are already completed before touching teacher_cache
    pending_specs: list[AsymmetricCarveSpec] = []
    results_by_name: dict[str, Any] = {}
    for spec in specs:
        res_path = phase_dir / f"{spec.name}.json"
        cal_path = phase_dir / f"cal_state_{spec.name}_bias_only.pt"
        done = _is_valid_json(res_path) and (spec.row_shuffle or _is_valid_pt(cal_path))
        if args.resume and done:
            print(f"[Exp17B-Pivot:asymmetric_carves] Resuming: skipping {spec.name}", flush=True)
            results_by_name[spec.name] = _read_json(res_path)
        else:
            pending_specs.append(spec)

    if pending_specs:
        needed_exits = sorted(
            {int(spec.dry_strip_range[1] if args.dry else spec.strip_range[1]) for spec in pending_specs}
        )
        teacher_cache = _ensure_teacher_cache(
            repo_id=repo_id,
            tokenizer=tokenizer,
            vocab_size=vocab_size,
            cal_passages=suite["cal_passages"],
            needed_exit_layers=needed_exits,
            teacher_cache_dir=teacher_cache_dir,
            out_dir=out_dir,
            device=device,
            dtype=dtype,
            args=args,
        )

        for idx_s, spec in enumerate(pending_specs):
            _check_watchdog(run_start_ts, args.max_minutes, f"asymmetric_carves:{spec.name}")
            strip_range = spec.dry_strip_range if args.dry else spec.strip_range
            k_val = int(strip_range[1] - strip_range[0] + 1)
            l_start, l_end = int(strip_range[0]), int(strip_range[1])
            has_eh = _has_exit_hidden_for_layer(teacher_cache, l_end)
            lambda_hid = 1.0 if has_eh else 0.0

            print(
                f"[Exp17B-Pivot:asymmetric_carves] Running {spec.name} "
                f"(strip={strip_range}, K={k_val}, row_shuffle={spec.row_shuffle}, lambda_hid={lambda_hid})...",
                flush=True,
            )
            model, tok_loaded, meta = _load_model_and_tokenizer(
                repo_id,
                strip_layer_range=strip_range,
                device=device,
                dtype=dtype,
                dry=args.dry,
                seed=args.seed,
            )
            try:
                if spec.row_shuffle:
                    with _temporary_row_shuffle_attention(model, strip_range, seed=args.seed + 999):
                        cal_state, cal_metrics = calibrate_carved_cpu_task_agnostic(
                            model,
                            teacher_cache,
                            strip_layer_range=strip_range,
                            cal_mode="bias_only",
                            steps=cal_steps,
                            batch_size=cal_bs,
                            micro_batch=cal_mb,
                            lr=float(args.cal_lr),
                            lambda_hid=lambda_hid,
                            device=device,
                            seed=args.seed + 700 + idx_s,
                        )
                        stage0b_eval = evaluate_stage0b_suite(model, suite, device, save_samples=True)
                        trivia_ac = evaluate_trivia_0shot_and_2shot(model, tok_loaded, device)
                        stem_ac = evaluate_stem_cloze_and_mcq(model, tok_loaded, device)
                else:
                    cal_state, cal_metrics = calibrate_carved_cpu_task_agnostic(
                        model,
                        teacher_cache,
                        strip_layer_range=strip_range,
                        cal_mode="bias_only",
                        steps=cal_steps,
                        batch_size=cal_bs,
                        micro_batch=cal_mb,
                        lr=float(args.cal_lr),
                        lambda_hid=lambda_hid,
                        device=device,
                        seed=args.seed + 300 + idx_s,
                    )
                    stage0b_eval = evaluate_stage0b_suite(model, suite, device, save_samples=True)
                    trivia_ac = evaluate_trivia_0shot_and_2shot(model, tok_loaded, device)
                    stem_ac = evaluate_stem_cloze_and_mcq(model, tok_loaded, device)

                cal_mode_label = "row_shuffle_cal" if spec.row_shuffle else "bias_only"
                carving_row = build_carving_curve_row(
                    model_id=repo_id,
                    k_stripped=k_val,
                    strip_range=[l_start, l_end],
                    deleted_params_b=float(meta["deleted_params_b"]),
                    loaded_gb_bf16=float(meta["loaded_gb_bf16"]),
                    cal_mode=cal_mode_label,
                    trainable_params=int(cal_metrics["trainable_params"]),
                    trainable_pct=float(cal_metrics["trainable_pct"]),
                    frozen_core_sha256_ok=bool(cal_metrics["frozen_core_sha256_ok"]),
                    eval_res=stage0b_eval,
                    gate_pass=False,
                )

                cal_metrics_ext = {
                    **cal_metrics,
                    "used_exit_hidden": bool(has_eh),
                    "lambda_hid": float(lambda_hid),
                }
                rec = {
                    "spec_name": spec.name,
                    "description": spec.description,
                    "model_id": repo_id,
                    "strip_range": [l_start, l_end],
                    "k_stripped": k_val,
                    "kept_bottom_layers": [0, l_start - 1] if l_start > 0 else [],
                    "kept_top_layers": [l_end + 1, n_layers_expected - 1] if l_end + 1 < n_layers_expected else [],
                    "row_shuffle": bool(spec.row_shuffle),
                    "calibration_metrics": cal_metrics_ext,
                    "carving_row": dict(carving_row),
                    "anti_confound_trivia": trivia_ac,
                    "anti_confound_stem": stem_ac,
                }
                if not spec.row_shuffle:
                    _save_and_sync_pt(
                        phase_dir / f"cal_state_{spec.name}_bias_only.pt",
                        cal_state,
                        out_dir,
                        args.s3_sync_prefix,
                    )
                _save_and_sync_json(phase_dir / f"{spec.name}.json", rec, out_dir, args.s3_sync_prefix)
                results_by_name[spec.name] = rec
            finally:
                del model
                _cleanup_cuda()

    ordered = {s.name: results_by_name[s.name] for s in specs if s.name in results_by_name}
    payload = {
        "phase": "asymmetric_carves",
        "model_id": repo_id,
        "dry": bool(args.dry),
        "teacher_cache_dir": str(teacher_cache_dir),
        "elapsed_sec": float(time.time() - t0),
        "carves": ordered,
    }
    _save_and_sync_json(out_dir / "asymmetric_carves.json", payload, out_dir, args.s3_sync_prefix)
    return payload


# ---------------------------------------------------------------------------
# Phase 4 Runner: logit_lens_trivia
# ---------------------------------------------------------------------------

def _run_phase_logit_lens_trivia(
    out_dir: Path,
    cal_state_dir: Path,
    device: torch.device,
    dtype: torch.dtype,
    args: argparse.Namespace,
    run_start_ts: float,
) -> dict[str, Any]:
    t0 = time.time()
    phase_dir = out_dir / "logit_lens_trivia"
    phase_dir.mkdir(parents=True, exist_ok=True)
    asym_dir = out_dir / "asymmetric_carves"

    repo_id = str(args.qwen3_repo)
    vram_gb = _get_gpu_vram_gb(device)
    tokenizer = _load_tokenizer_only(repo_id, args.dry)
    n_items = 8 if args.dry else int(args.logit_lens_n_items)

    model_tags = _parse_str_csv(args.logit_lens_models, LOGIT_LENS_DEFAULT_MODELS)
    results_by_tag: dict[str, Any] = {}

    for tag in model_tags:
        out_path = phase_dir / f"logit_lens_{tag}.json"
        if args.resume and _is_valid_json(out_path):
            print(f"[Exp17B-Pivot:logit_lens_trivia] Resuming: skipping {tag}", flush=True)
            results_by_tag[tag] = _read_json(out_path)
            continue

        _check_watchdog(run_start_ts, args.max_minutes, f"logit_lens_trivia:{tag}")

        if tag == "intact_K0":
            strip_range: tuple[int, int] | None = None
            cal_path: Path | None = None
        elif tag == "sym_K32":
            strip_range = (1, 4) if args.dry else (8, 39)
            cal_path = _resolve_cal_state_path(cal_state_dir, 32)
        elif tag == "asym_L4_39":
            spec = ASYM_SPECS_BY_NAME["asym_L4_39"]
            strip_range = spec.dry_strip_range if args.dry else spec.strip_range
            cal_path = asym_dir / "cal_state_asym_L4_39_bias_only.pt"
        elif tag == "asym_L8_43":
            spec = ASYM_SPECS_BY_NAME["asym_L8_43"]
            strip_range = spec.dry_strip_range if args.dry else spec.strip_range
            cal_path = asym_dir / "cal_state_asym_L8_43_bias_only.pt"
        else:
            raise ValueError(f"Unsupported logit_lens model tag: {tag!r}")

        cal_state: dict[str, Any] | None = None
        cal_src = "intact"
        if cal_path is not None:
            if _is_valid_pt(cal_path):
                cal_state = torch.load(cal_path, map_location="cpu", weights_only=True)
                cal_src = str(cal_path)
            elif args.dry:
                cal_src = "dry_zero_mlp"
            else:
                raise FileNotFoundError(
                    f"[Exp17B-Pivot:logit_lens_trivia] Missing cal_state for {tag}: {cal_path}. "
                    "Run asymmetric_carves first or pass --cal-state-dir / --s3-cal-prefix."
                )

        if tag == "intact_K0" and not args.dry and vram_gb < 70.0:
            print(
                f"[Exp17B-Pivot:logit_lens_trivia] Streaming Intact K=0 logit lens (VRAM={vram_gb:.1f} GB < 70 GB)...",
                flush=True,
            )
            traj = compute_logit_lens_trivia_streaming(
                repo_id,
                tokenizer,
                device,
                n_items=n_items,
                compute_dtype=dtype,
                seed=args.seed,
            )
        else:
            print(
                f"[Exp17B-Pivot:logit_lens_trivia] Computing in-memory logit lens for {tag} (strip={strip_range})...",
                flush=True,
            )
            model, tok_loaded, _ = _load_model_and_tokenizer(
                repo_id,
                strip_layer_range=strip_range,
                device=device,
                dtype=dtype,
                dry=args.dry,
                seed=args.seed,
            )
            try:
                if cal_state is not None:
                    apply_calibration_state(model, cal_state, device=device)
                traj = compute_logit_lens_trivia(model, tok_loaded, device, n_items=n_items, seed=args.seed)
            finally:
                del model
                _cleanup_cuda()

        rec = {
            "tag": tag,
            "model_id": repo_id,
            "strip_range": list(strip_range) if strip_range is not None else None,
            "cal_state_source": cal_src,
            "trajectory": traj,
        }
        _save_and_sync_json(out_path, rec, out_dir, args.s3_sync_prefix)
        results_by_tag[tag] = rec

    payload = {
        "phase": "logit_lens_trivia",
        "model_id": repo_id,
        "dry": bool(args.dry),
        "n_items": int(n_items),
        "elapsed_sec": float(time.time() - t0),
        "models": results_by_tag,
    }
    _save_and_sync_json(out_dir / "logit_lens_trivia.json", payload, out_dir, args.s3_sync_prefix)
    return payload


# ---------------------------------------------------------------------------
# Summary Verdict Extraction & CLI Entry Point
# ---------------------------------------------------------------------------

def _extract_phase_verdict(phase: str, payload: dict[str, Any]) -> dict[str, Any]:
    if phase == "arch_induction_probes":
        return {
            tag: {
                "n_layers": rec["n_layers"],
                "l_ind_peak": rec["l_ind_peak"],
                "outer_shell_fraction": rec["outer_shell_fraction"],
                "max_ind_middle_50pct": rec["max_ind_middle_50pct"],
                "max_ind_overall": rec["max_ind_overall"],
            }
            for tag, rec in payload.get("models", {}).items()
        }
    if phase == "anti_confound_sym":
        return {
            k: rec.get("summary", {})
            for k, rec in payload.get("results_by_k", {}).items()
        }
    if phase == "asymmetric_carves":
        out: dict[str, Any] = {}
        for name, rec in payload.get("carves", {}).items():
            row = rec.get("carving_row", {})
            tr = rec.get("anti_confound_trivia", {})
            st = rec.get("anti_confound_stem", {})
            out[name] = {
                "strip_range": rec.get("strip_range"),
                "k_stripped": rec.get("k_stripped"),
                "ppl": row.get("rom_wikitext_ppl"),
                "trivia_0shot": tr.get("zero_shot", {}).get("top1_acc"),
                "trivia_0shot_blank_rate": tr.get("zero_shot", {}).get("blank_token_rate"),
                "trivia_2shot": tr.get("two_shot", {}).get("top1_acc"),
                "stem_mcq": st.get("stem_mcq_acc"),
                "stem_cloze": st.get("stem_cloze_acc"),
                "cpu_assoc_copy": row.get("cpu_assoc_copy"),
                "cpu_sub_cipher": row.get("cpu_sub_cipher"),
                "cpu_contradiction": row.get("cpu_contradiction"),
                "cpu_mean": row.get("cpu_mean"),
            }
        return out
    if phase == "logit_lens_trivia":
        out = {}
        for tag, rec in payload.get("models", {}).items():
            tr = rec.get("trajectory", {})
            z0 = tr.get("zero_shot", {})
            z2 = tr.get("two_shot", {})
            out[tag] = {
                "peak_gold_layer_0shot": z0.get("peak_gold_layer"),
                "peak_gold_prob_0shot": z0.get("peak_gold_prob"),
                "final_gold_prob_0shot": z0.get("final_gold_prob"),
                "peak_blank_layer_0shot": z0.get("peak_blank_layer"),
                "peak_blank_prob_0shot": z0.get("peak_blank_prob"),
                "final_blank_prob_0shot": z0.get("final_blank_prob"),
                "peak_gold_layer_2shot": z2.get("peak_gold_layer"),
                "final_gold_prob_2shot": z2.get("final_gold_prob"),
            }
        return out
    return {}


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Exp 17B-Pivot: 4-Shell Anatomist (Induction Probes, Anti-Confound Eval, Asymmetric Carves, Logit Lens)"
    )
    p.add_argument("--out-dir", required=True, help="Output directory for atomic JSONs and checkpoints")
    p.add_argument("--device", default="auto", help="Device: auto, cuda, cpu")
    p.add_argument("--dtype", default="auto", help="Compute dtype: auto, bfloat16, float32")
    p.add_argument(
        "--phases",
        nargs="+",
        default=None,
        help=f"Phases to run (subset of {','.join(VALID_PHASES)}; default: all 4)",
    )
    p.add_argument("--resume", action="store_true", help="Skip completed phases & per-unit artifacts")
    p.add_argument("--dry", action="store_true", help="Fast zero-network synthetic CPU end-to-end run")
    p.add_argument("--max-minutes", type=float, default=180.0, help="Graceful watchdog wall-clock limit (min)")
    p.add_argument("--no-evict", action="store_true", help="Do not evict HF Hub caches after models finish")
    p.add_argument("--s3-sync-prefix", type=str, default=None, help="Optional s3://bucket/prefix for per-unit sync")
    p.add_argument(
        "--cal-state-dir",
        type=str,
        default=None,
        help="Local directory holding Stage-0B-2 cal_state_K*_bias_only.pt (defaults to <out-dir>/stage0b_qwen3_cal)",
    )
    p.add_argument(
        "--s3-cal-prefix",
        type=str,
        default=None,
        help="Optional S3 prefix to pull Stage-0B-2 cal_state_K*_bias_only.pt & qwen3_30b_english_probe.json",
    )
    p.add_argument(
        "--teacher-cache-dir",
        type=str,
        default=None,
        help="Local directory for Qwen3-30B teacher_cache (defaults to <out-dir>/teacher_cache)",
    )
    p.add_argument(
        "--s3-teacher-prefix",
        type=str,
        default=None,
        help="Optional S3 prefix holding pre-cached teacher_cache files",
    )
    p.add_argument(
        "--existing-qwen3-probe",
        type=str,
        default=None,
        help="Optional path to existing qwen3_30b_english_probe.json to reuse in Phase 1",
    )
    p.add_argument("--qwen3-repo", type=str, default=QWEN3_30B_REPO, help="HF repo ID for Qwen3-30B-A3B")
    p.add_argument("--k-list", type=str, default="0,8,16,24,32,40", help="Comma-separated K list for Phase 2")
    p.add_argument(
        "--include-k0",
        action="store_true",
        help="Evaluate K=0 in Phase 2 even when GPU VRAM < 64 GB (via layer-by-layer streaming)",
    )
    p.add_argument(
        "--no-stream-large-k",
        action="store_true",
        help="Skip K > 0 in Phase 2 if estimated bf16 VRAM exceeds GPU VRAM instead of streaming",
    )
    p.add_argument(
        "--asym-specs",
        type=str,
        default=None,
        help="Optional comma-separated subset of Phase 3 asymmetric specs",
    )
    p.add_argument(
        "--logit-lens-models",
        type=str,
        default=None,
        help="Optional comma-separated subset of Phase 4 logit-lens models (intact_K0,sym_K32,asym_L4_39,asym_L8_43)",
    )
    p.add_argument("--logit-lens-n-items", type=int, default=40, help="Trivia item count for Phase 4 logit lens")
    p.add_argument("--n-items", type=int, default=64, help="Items per Stage-0B CPU task in Phase 3")
    p.add_argument("--cal-steps", type=int, default=250, help="Calibration steps for Phase 3 bias_only carves")
    p.add_argument("--cal-batch-size", type=int, default=4, help="Calibration effective batch size")
    p.add_argument("--cal-micro-batch", type=int, default=2, help="Calibration micro-batch size")
    p.add_argument("--cal-lr", type=float, default=3e-3, help="Calibration learning rate")
    p.add_argument("--seed", type=int, default=17042, help="Master random seed")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    run_start_ts = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = _resolve_device(args.device)
    dtype = _resolve_dtype(args.dtype, device, args.dry)
    phases = _parse_phases(args.phases)

    cal_state_dir = Path(args.cal_state_dir) if args.cal_state_dir else (out_dir / "stage0b_qwen3_cal")
    teacher_cache_dir = Path(args.teacher_cache_dir) if args.teacher_cache_dir else (out_dir / "teacher_cache")

    # Pull previously synced Exp 17B-Pivot artifacts on --resume
    if args.resume and args.s3_sync_prefix:
        _s3_pull_prefix(args.s3_sync_prefix, out_dir)

    # Pull saved Stage-0B-2 cal_states & probe JSON once (small files only!)
    if args.s3_cal_prefix and not args.dry:
        _s3_pull_prefix(
            args.s3_cal_prefix,
            cal_state_dir,
            include_patterns=("cal_state_K*_bias_only.pt", "qwen3_30b_english_probe.json"),
        )

    existing_phases: dict[str, Any] = {}
    existing_verdicts: dict[str, Any] = {}
    summary_path = out_dir / "summary.json"
    if args.resume and _is_valid_json(summary_path):
        prev_sum = _read_json(summary_path)
        if isinstance(prev_sum.get("phases"), dict):
            existing_phases = dict(prev_sum["phases"])
        if isinstance(prev_sum.get("verdicts"), dict):
            existing_verdicts = dict(prev_sum["verdicts"])

    summary: Exp17Summary = Exp17Summary(
        schema_version=SCHEMA_VERSION,
        experiment="exp17b_shell_pivot",
        dry=bool(args.dry),
        stage0=False,
        device=str(device),
        dtype=str(dtype),
        elapsed_sec=0.0,
        verdicts=existing_verdicts,
        phases=existing_phases,
    )

    def _flush_summary() -> None:
        summary["elapsed_sec"] = float(time.time() - run_start_ts)
        validate_exp17_payload(dict(summary), "exp17b_shell_pivot")
        _save_and_sync_json(summary_path, dict(summary), out_dir, args.s3_sync_prefix)

    qwen3_phases = {"anti_confound_sym", "asymmetric_carves", "logit_lens_trivia"}

    try:
        for pi, phase in enumerate(phases):
            remaining = set(phases[pi + 1 :])
            phase_json = out_dir / f"{phase}.json"
            if args.resume and _is_valid_json(phase_json):
                print(f"[Exp17B-Pivot] Resuming: skipping completed phase {phase!r}", flush=True)
                loaded = _read_json(phase_json)
                summary["phases"][phase] = loaded
                summary["verdicts"][phase] = _extract_phase_verdict(phase, loaded)
                _flush_summary()
                continue

            _check_watchdog(run_start_ts, args.max_minutes, phase)
            print(
                f"[Exp17B-Pivot] Starting phase {phase!r} (dry={args.dry}, device={device}, dtype={dtype})...",
                flush=True,
            )

            if phase == "arch_induction_probes":
                payload = _run_phase_arch_induction_probes(
                    out_dir,
                    cal_state_dir,
                    device,
                    dtype,
                    args,
                    run_start_ts,
                    keep_qwen3_cache=bool(remaining & qwen3_phases),
                )
            elif phase == "anti_confound_sym":
                payload = _run_phase_anti_confound_sym(
                    out_dir, cal_state_dir, device, dtype, args, run_start_ts
                )
            elif phase == "asymmetric_carves":
                payload = _run_phase_asymmetric_carves(
                    out_dir, teacher_cache_dir, device, dtype, args, run_start_ts
                )
            elif phase == "logit_lens_trivia":
                payload = _run_phase_logit_lens_trivia(
                    out_dir, cal_state_dir, device, dtype, args, run_start_ts
                )
            else:
                raise ValueError(f"Unknown phase: {phase!r}")

            summary["phases"][phase] = payload
            summary["verdicts"][phase] = _extract_phase_verdict(phase, payload)
            _flush_summary()
            print(f"[Exp17B-Pivot] Completed phase {phase!r} in {payload.get('elapsed_sec', 0.0):.1f}s", flush=True)

            if phase in qwen3_phases and not (remaining & qwen3_phases):
                _maybe_evict(str(args.qwen3_repo), phase, args.dry, args.no_evict)
    except _WatchdogExceeded as exc:
        print(str(exc), flush=True)
        summary["verdicts"]["watchdog_triggered"] = True
        summary["verdicts"]["watchdog_message"] = str(exc)

    _flush_summary()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
