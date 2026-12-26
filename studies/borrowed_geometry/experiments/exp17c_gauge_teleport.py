#!/usr/bin/env python3
"""Experiment 17C Master CLI: Zero-Text Test-Tone Gauge vs. *Plato's Key* &
Gauge-Exact Cross-Architecture Cartridge Teleportation vs. `Cross-LoRA`.

Four interrupt-safe, spot-preemption-resumable phases with atomic JSON checkpoints
and immediate optional S3 sync (`--s3-sync-prefix`):

  1. ``stage0c_showdown``:
     17C.1 Gauge Showdown (``R_test_tone`` vs. ``R_platos_key_{intact,attn_only_slice,
     attn_only_full}``) across Pair 1 (``Qwen2.5-7B L10..17 <-> Llama-3.1-8B L11..18``)
     and Pair 2 (``Qwen2.5-7B L10..17 <-> Qwen3-30B-A3B-Base L16..23``) with active-subspace
     Grassmannian overlap, 2-seed stability, Input-Locked ``R_PK`` physics control, and
     2x2 functional cross-eval (``n_perm=50`` true derangements).
  2. ``stage0c_teleport_billiards``:
     17C.2 Bidirectional ``t1_billiards`` (``3584 <-> 2048``) zero-shot cartridge
     teleportation (Protocol 1 full-package task-blind via ``C1a + C2 + C_iso(d=16)``
     AND Protocol 2 cartridge-only on fixed ``Target Attn-Only`` lens), 5-arm comparison
     vs. faithful ``Cross-LoRA`` (`2508.05232`) and Haar ``R_rand`` + ``(0, 5, 50)``
     few-shot calibration curve.
  3. ``stage0c_feynman_kv``:
     2-head weight-space verification (``Feynman v2 <-> ar_assoc_d512``) measuring
     exact fp64 ``K``/``V`` Grassmannian ``mean cos^2 theta`` & ``M_QK/M_OV`` conjugation
     under ``R_TT`` vs. 50-draw Haar null.
  4. ``full17c_contact_robotics`` (strictly gated on Stage-0C PASS unless ``--force-full``):
     ``ContactHopperFaultEnv`` closed-loop robotics cartridge teleportation + 3rd pair
     (``Llama-3.1-8B <-> Qwen3-30B-A3B``).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch
import torch.nn as nn

from studies.borrowed_geometry.experiments.exp15c_language_vonneumann import _DryCausalLM
from studies.borrowed_geometry.lib.backbones import (
    FrozenHFSlice,
    ScalarRMSMatcher,
    evict_hf_model_cache,
)
from studies.borrowed_geometry.lib.exp9_compiler import CompilerConfig, FrozenCompilerSlice, TinyCompilerLM
from studies.borrowed_geometry.lib.exp10_compiler import default_exp10_config, train_compiler_v2
from studies.borrowed_geometry.lib.exp11_compiler import make_full_compiler_slice
from studies.borrowed_geometry.lib.exp13_depth_tropical import ElasticBilliardsTask
from studies.borrowed_geometry.lib.exp15a_feynman_procrustes import (
    LieTrotterContactSwitchModel,
    build_feynman_v2_operator,
)
from studies.borrowed_geometry.lib.exp15b_coprocessor import (
    ContactControllerWrapper,
    ContactHopperFaultEnv,
    evaluate_contact_controller,
    train_contact_dagger,
)
from studies.borrowed_geometry.lib.exp16b_pythia_scaling import (
    _strip_tensors,
    is_valid_json,
)
from studies.borrowed_geometry.lib.exp17_schema import (
    SCHEMA_VERSION,
    Exp17Summary,
    atomic_write_json,
    validate_exp17_payload,
)
from studies.borrowed_geometry.lib.exp17c_gauge_teleport import (
    MultiTaskLinearTransferModel,
    build_cross_lora_raw_svd_gauges,
    build_random_orthogonal_gauges,
    evaluate_cartridge_teleportation_arms,
    fit_test_tone_layer_gauges,
    run_gauge_showdown,
    teleport_lie_trotter_cartridge,
    train_multitask_test_tone_model,
    verify_feynman_ar_weight_space_alignment,
)
from studies.borrowed_geometry.lib.physics_tasks import HaarLorenz63Task
from studies.borrowed_geometry.lib.tasks import (
    InContextLDSTask,
    InContextLinearRegressionTask,
    TaskBatch,
    derive_seed,
)
from studies.borrowed_geometry.lib.transfer import LinearTransferModel, TrainConfig, train_transfer

ALL_PHASES: tuple[str, ...] = (
    "stage0c_showdown",
    "stage0c_teleport_billiards",
    "stage0c_feynman_kv",
    "full17c_contact_robotics",
)
STAGE0_PHASES: tuple[str, ...] = (
    "stage0c_showdown",
    "stage0c_teleport_billiards",
    "stage0c_feynman_kv",
)

DTYPE_MAP: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "fp32": torch.float32,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "fp16": torch.float16,
}

DEFAULT_WIKITEXT_PATH = Path(__file__).resolve().parents[1] / "data" / "rosetta_wikitext_320.jsonl"


class _WatchdogExceeded(RuntimeError):
    pass


def _check_watchdog(t_start: float, max_minutes: float, label: str) -> None:
    if max_minutes <= 0:
        return
    elapsed_min = (time.time() - t_start) / 60.0
    if elapsed_min >= max_minutes:
        raise _WatchdogExceeded(
            f"Watchdog limit {max_minutes:.1f} min reached before {label} "
            f"(elapsed={elapsed_min:.2f} min)"
        )


def _cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


S3_DEFAULT_REGION = "us-east-1"


def _s3_cp_upload(
    local_path: Path,
    s3_sync_prefix: str | None,
    rel_path: str,
) -> bool:
    if not s3_sync_prefix:
        return False
    dst = f"{str(s3_sync_prefix).rstrip('/')}/{str(rel_path).lstrip('/')}"
    try:
        res = subprocess.run(
            ["aws", "s3", "cp", str(local_path), dst, "--region", S3_DEFAULT_REGION, "--only-show-errors"],
            check=False,
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            print(f"[Exp17C][WARN] S3 upload failed ({dst}): {res.stderr.strip()}", flush=True)
            return False
        return True
    except FileNotFoundError:
        print(f"[Exp17C][WARN] aws CLI not found; skipping S3 upload to {dst}", flush=True)
        return False


def _maybe_s3_pull_dir(s3_sync_prefix: str | None, out_dir: Path) -> bool:
    """Pull previously synced outputs/checkpoints from S3 into ``out_dir`` on ``--resume``."""
    if not s3_sync_prefix:
        return False
    src = f"{str(s3_sync_prefix).rstrip('/')}/"
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        res = subprocess.run(
            ["aws", "s3", "sync", src, str(out_dir), "--region", S3_DEFAULT_REGION, "--only-show-errors"],
            check=False,
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            print(f"[Exp17C][WARN] S3 resume pull returned {res.returncode} ({src}): {res.stderr.strip()}", flush=True)
            return False
        print(f"[Exp17C] Pulled resume state from {src} -> {out_dir}", flush=True)
        return True
    except FileNotFoundError:
        print(f"[Exp17C][WARN] aws CLI not found; skipping S3 resume pull from {src}", flush=True)
        return False


def _save_non_backbone_ckpt(
    model: nn.Module,
    ckpt_path: Path,
    out_dir: Path,
    s3_sync_prefix: str | None,
) -> Path:
    """Atomically persist only the small trainable non-backbone parameters of ``model``."""
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items() if not k.startswith("backbone.")}
    tmp_path = ckpt_path.with_name(f"{ckpt_path.name}.tmp.{os.getpid()}")
    torch.save(sd, tmp_path)
    os.replace(tmp_path, ckpt_path)
    if s3_sync_prefix:
        try:
            rel = str(ckpt_path.relative_to(out_dir))
        except ValueError:
            rel = ckpt_path.name
        _s3_cp_upload(ckpt_path, s3_sync_prefix, rel)
    return ckpt_path


def _try_load_non_backbone_ckpt(
    model: nn.Module,
    ckpt_path: Path,
    device: torch.device,
) -> bool:
    """Reload cached non-backbone trainable weights if present and shape-compatible."""
    if not ckpt_path.is_file():
        return False
    try:
        sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    except Exception as exc:
        print(f"[Exp17C][WARN] Ignoring unreadable checkpoint {ckpt_path}: {exc}", flush=True)
        return False
    if not isinstance(sd, dict):
        return False
    model_sd = model.state_dict()
    expected = {k for k in model_sd.keys() if not k.startswith("backbone.")}
    if set(sd.keys()) != expected:
        print(f"[Exp17C][WARN] Checkpoint key mismatch for {ckpt_path}; retraining cleanly", flush=True)
        return False
    for k in expected:
        if tuple(sd[k].shape) != tuple(model_sd[k].shape):
            print(f"[Exp17C][WARN] Checkpoint shape mismatch for {ckpt_path} ({k}); retraining cleanly", flush=True)
            return False
    model.load_state_dict(sd, strict=False)
    model.to(device).eval()
    return True


def _resolve_ar_assoc_ckpt(ar_assoc_ckpt: str, out_dir: Path) -> Path:
    """Resolve explicit ``--ar-assoc-ckpt`` (local path or ``s3://...`` URI), failing loud if missing."""
    raw = str(ar_assoc_ckpt).strip()
    if raw.startswith("s3://"):
        local_dir = out_dir / "ar_assoc_ckpt"
        local_dir.mkdir(parents=True, exist_ok=True)
        fname = Path(raw.rstrip("/")).name or "ckpt_ar_assoc_d512.pt"
        local_dst = local_dir / fname
        if not local_dst.is_file():
            tmp_dst = local_dst.with_name(f"{local_dst.name}.tmp.{os.getpid()}")
            res = subprocess.run(
                ["aws", "s3", "cp", raw, str(tmp_dst), "--region", S3_DEFAULT_REGION, "--only-show-errors"],
                check=False,
                capture_output=True,
                text=True,
            )
            if res.returncode != 0 or not tmp_dst.is_file():
                if tmp_dst.exists():
                    tmp_dst.unlink(missing_ok=True)
                raise FileNotFoundError(
                    f"Failed to pull explicit --ar-assoc-ckpt from {raw}: {res.stderr.strip()}"
                )
            os.replace(tmp_dst, local_dst)
        return local_dst
    p = Path(raw)
    if not p.is_file():
        raise FileNotFoundError(f"Explicit --ar-assoc-ckpt does not exist: {p}")
    return p


def _save_and_sync_json(
    path: Path,
    payload: dict[str, Any],
    out_dir: Path,
    s3_sync_prefix: str | None,
) -> Path:
    clean = _strip_tensors(payload)
    atomic_write_json(path, clean)
    if s3_sync_prefix:
        try:
            rel = str(path.relative_to(out_dir))
        except ValueError:
            rel = path.name
        _s3_cp_upload(path, s3_sync_prefix, rel)
    return path


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON dict in {path}, got {type(data).__name__}")
    return data


def _parse_phases(raw: Sequence[str] | None, stage0_only: bool) -> list[str]:
    if stage0_only and not raw:
        return list(STAGE0_PHASES)
    if not raw:
        return list(ALL_PHASES)
    tokens: list[str] = []
    for item in raw:
        for part in str(item).split(","):
            p = part.strip().lower()
            if p:
                tokens.append(p)
    if not tokens:
        return list(STAGE0_PHASES if stage0_only else ALL_PHASES)
    unknown = [p for p in tokens if p not in ALL_PHASES]
    if unknown:
        raise ValueError(f"Unknown phases {unknown}; allowed: {list(ALL_PHASES)}")
    seen: set[str] = set()
    out: list[str] = []
    for p in tokens:
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out


def _resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def _resolve_dtype(dtype_arg: str, device: torch.device, dry: bool) -> torch.dtype:
    if dtype_arg == "auto":
        if dry or device.type == "cpu":
            return torch.float32
        if device.type == "cuda":
            major, _ = torch.cuda.get_device_capability(device)
            return torch.bfloat16 if major >= 8 else torch.float16
        return torch.bfloat16
    key = dtype_arg.strip().lower()
    if key not in DTYPE_MAP:
        raise ValueError(f"Unknown dtype {dtype_arg!r}; allowed: {list(DTYPE_MAP)}")
    return DTYPE_MAP[key]


# ---------------------------------------------------------------------------
# Dry-Mode Fast Tokenizer & Synthetic Model Factory (Zero Network)
# ---------------------------------------------------------------------------

class _DryFastTokenizer:
    """Lightweight deterministic fast tokenizer for ``--dry`` smoke runs."""

    def __init__(self, chunk_size: int = 4, vocab_size: int = 256):
        self.chunk_size = int(chunk_size)
        self.vocab_size = int(vocab_size)
        self.is_fast = True

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        out = self(text, add_special_tokens=add_special_tokens, truncation=True, max_length=128)
        return list(out["input_ids"])

    def __call__(
        self,
        text: str,
        add_special_tokens: bool = True,
        return_offsets_mapping: bool = False,
        return_special_tokens_mask: bool = False,
        truncation: bool = True,
        max_length: int = 128,
        return_tensors: str | None = None,
    ) -> dict[str, Any]:
        input_ids: list[int] = []
        offsets: list[tuple[int, int]] = []
        spec_mask: list[int] = []
        if add_special_tokens:
            input_ids.append(1)
            offsets.append((0, 0))
            spec_mask.append(1)
        pos = 0
        n = len(text)
        while pos < n:
            if text[pos] == " ":
                pos += 1
                continue
            w_start = pos
            while pos < n and text[pos] != " ":
                pos += 1
            w_end = pos
            cur = w_start
            while cur < w_end:
                nxt = min(cur + self.chunk_size, w_end)
                tid = (sum(ord(c) for c in text[cur:nxt]) % (self.vocab_size - 8)) + 8
                input_ids.append(tid)
                offsets.append((cur, nxt))
                spec_mask.append(0)
                cur = nxt
        if truncation and len(input_ids) > max_length:
            input_ids = input_ids[:max_length]
            offsets = offsets[:max_length]
            spec_mask = spec_mask[:max_length]
        res: dict[str, Any] = {
            "input_ids": torch.tensor([input_ids], dtype=torch.long) if return_tensors == "pt" else input_ids
        }
        if return_offsets_mapping:
            res["offset_mapping"] = offsets
        if return_special_tokens_mask:
            res["special_tokens_mask"] = spec_mask
        return res


def _build_dry_lm_and_slice(
    hidden_size: int,
    *,
    n_layers: int = 6,
    slice_bounds: tuple[int, int] = (1, 4),
    seed: int = 17000,
    device: torch.device = torch.device("cpu"),
    compute_dtype: torch.dtype = torch.float32,
) -> tuple[nn.Module, nn.Module]:
    torch.manual_seed(int(seed))
    lm = _DryCausalLM(vocab_size=256, hidden_size=hidden_size, n_layers=n_layers, ffn_size=hidden_size * 2)
    lm.eval()
    lo, hi = slice_bounds
    sl = FrozenHFSlice.from_hf_model(
        lm,
        start=lo,
        end=hi,
        compute_dtype=compute_dtype,
        mode="pretrained",
        zero_mlp=True,
    ).to(device).eval()
    return lm, sl


def _load_attn_only_slice(
    repo_id: str,
    slice_bounds: tuple[int, int],
    *,
    device: torch.device,
    compute_dtype: torch.dtype,
) -> nn.Module:
    lo, hi = slice_bounds
    return FrozenHFSlice.from_pretrained_selective(
        repo_id,
        start=lo,
        end=hi,
        compute_dtype=compute_dtype,
        mode="pretrained",
        zero_mlp=True,
        grad_checkpointing=False,
        device=device,
    )


def _train_lie_trotter_source(
    backbone: nn.Module,
    task: Any,
    *,
    d_ff: int,
    steps: int,
    batch_size: int,
    train_length: int,
    lr: float,
    pre_readout_rmsnorm: bool,
    device: torch.device,
    seed: int,
) -> LieTrotterContactSwitchModel:
    model = LieTrotterContactSwitchModel(
        attn_only_backbone=backbone,
        input_dim=int(task.input_dim),
        output_dim=int(task.output_dim),
        loss_kind=str(getattr(task, "loss_kind", "mse")),
        d_ff=int(d_ff),
        lambda_gate=0.02,
        gate_init_bias=-3.0,
        use_rms_matcher=True,
        pre_readout_rmsnorm=pre_readout_rmsnorm,
        init_seed=seed,
    ).to(device)
    cfg = TrainConfig(
        seed=int(seed),
        total_steps=int(steps),
        batch_size=int(batch_size),
        lr=float(lr),
        warmup_steps=max(1, int(steps) // 10),
        train_min_len=int(train_length),
        train_max_len=int(train_length),
        eval_lengths=(int(train_length),),
        eval_every=max(int(steps), 1),
        eval_samples_per_length=min(32, int(batch_size) * 2),
        eval_batch_size=int(batch_size),
        loss_kind=str(getattr(task, "loss_kind", "mse")),
    )
    train_transfer(model, task, cfg, device=device, verbose=False)
    model.eval()
    return model


def _train_attn_only_lens(
    backbone: nn.Module,
    task: Any,
    *,
    steps: int,
    batch_size: int,
    train_length: int,
    lr: float,
    pre_readout_rmsnorm: bool,
    device: torch.device,
    seed: int,
) -> LinearTransferModel:
    model = LinearTransferModel(
        backbone=backbone,
        input_dim=int(task.input_dim),
        output_dim=int(task.output_dim),
        stats_matcher=ScalarRMSMatcher(1.0),
        loss_kind=str(getattr(task, "loss_kind", "mse")),
        pre_readout_rmsnorm=pre_readout_rmsnorm,
        init_seed=seed,
    ).to(device)
    cfg = TrainConfig(
        seed=int(seed),
        total_steps=int(steps),
        batch_size=int(batch_size),
        lr=float(lr),
        warmup_steps=max(1, int(steps) // 10),
        train_min_len=int(train_length),
        train_max_len=int(train_length),
        eval_lengths=(int(train_length),),
        eval_every=max(int(steps), 1),
        eval_samples_per_length=min(32, int(batch_size) * 2),
        eval_batch_size=int(batch_size),
        loss_kind=str(getattr(task, "loss_kind", "mse")),
    )
    train_transfer(model, task, cfg, device=device, verbose=False)
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Phase 1: Stage-0C 17C.1 Gauge Showdown
# ---------------------------------------------------------------------------

def run_phase_stage0c_showdown(
    *,
    out_dir: Path,
    pair1_target: str,
    pair2_target: str = "Qwen/Qwen3-30B-A3B-Base",
    device: torch.device,
    compute_dtype: torch.dtype,
    dry: bool,
    resume: bool,
    no_evict: bool,
    n_perm: int,
    seed: int,
    s3_sync_prefix: str | None,
    t_start: float,
    max_minutes: float,
) -> dict[str, Any]:
    phase_path = out_dir / "phase_stage0c_showdown.json"
    if resume and is_valid_json(phase_path):
        print(f"[Exp17C] Resuming: skipping completed phase stage0c_showdown ({phase_path})", flush=True)
        return _load_json(phase_path)

    # Verified topological PrevToken|Induction windows per RESULTS.md (Exp 2, 6, 10A):
    # - Qwen2.5-7B: L10..13 (L13H13 PrevToken) | L14..17 (L14H6, L14H0 Induction), pre_rmsnorm=False
    # - Meta-Llama-3.1-8B: L11..14 (L14H26 PrevToken) | L15..18 (L15H30, L16H20 Induction), pre_rmsnorm=False
    # - Qwen3-30B-A3B-Base: L16..19 | L20..23 (verified Exp 10A/11A/15A Attn-Only physics slice), pre_rmsnorm=False
    pair_specs = [
        {
            "pair_id": "qwen25_7b_vs_pair1_tgt",
            "src_model": "Qwen/Qwen2.5-7B",
            "tgt_model": str(pair1_target),
            "slice_a": (1, 4) if dry else (10, 17),
            "slice_b": (1, 4) if dry else (11, 18),
            "split_a": 2 if dry else 4,
            "split_b": 2 if dry else 4,
            "pre_rmsnorm_a": False,
            "pre_rmsnorm_b": False,
            "init_rms_a": 1.0,
            "init_rms_b": None,
            "dry_d_a": 48,
            "dry_d_b": 64,
        },
        {
            "pair_id": "qwen25_7b_vs_qwen3_30b",
            "src_model": "Qwen/Qwen2.5-7B",
            "tgt_model": str(pair2_target),
            "slice_a": (1, 4) if dry else (10, 17),
            "slice_b": (1, 4) if dry else (16, 23),
            "split_a": 2 if dry else 4,
            "split_b": 2 if dry else 4,
            "pre_rmsnorm_a": False,
            "pre_rmsnorm_b": False,
            "init_rms_a": 1.0,
            "init_rms_b": None,
            "dry_d_a": 48,
            "dry_d_b": 32,
        },
    ]

    physics_tasks = {
        "c1a": InContextLinearRegressionTask(d=8),
        "c2": InContextLDSTask(d=6),
        "p2": HaarLorenz63Task(aux_points=32, pool_size=0) if dry else HaarLorenz63Task(pool_size=2048, pool_length=64),
    }

    pair_results: dict[str, Any] = {}
    for p_idx, pspec in enumerate(pair_specs):
        pid = str(pspec["pair_id"])
        pair_path = out_dir / "showdown" / f"{pid}.json"
        if resume and is_valid_json(pair_path):
            print(f"[Exp17C] Resuming: loading completed showdown pair {pid}", flush=True)
            pair_results[pid] = _load_json(pair_path)
            continue

        _check_watchdog(t_start, max_minutes, f"stage0c_showdown:{pid}")
        print(f"[Exp17C] Running 17C.1 Gauge Showdown pair={pid} ({pspec['src_model']} <-> {pspec['tgt_model']})", flush=True)

        if dry:
            lm_a, sl_a = _build_dry_lm_and_slice(
                int(pspec["dry_d_a"]), slice_bounds=tuple(pspec["slice_a"]),
                seed=seed + 10 * p_idx + 1, device=device, compute_dtype=compute_dtype,
            )
            lm_b, sl_b = _build_dry_lm_and_slice(
                int(pspec["dry_d_b"]), slice_bounds=tuple(pspec["slice_b"]),
                seed=seed + 10 * p_idx + 2, device=device, compute_dtype=compute_dtype,
            )
            tok_a = _DryFastTokenizer(chunk_size=3, vocab_size=256)
            tok_b = _DryFastTokenizer(chunk_size=4, vocab_size=256)
            model_a_full: Any = lm_a
            model_b_full: Any = lm_b
        else:
            from transformers import AutoTokenizer

            tok_a = AutoTokenizer.from_pretrained(pspec["src_model"], use_fast=True)
            tok_b = AutoTokenizer.from_pretrained(pspec["tgt_model"], use_fast=True)
            sl_a = _load_attn_only_slice(
                pspec["src_model"], tuple(pspec["slice_a"]), device=device, compute_dtype=compute_dtype
            )
            sl_b = _load_attn_only_slice(
                pspec["tgt_model"], tuple(pspec["slice_b"]), device=device, compute_dtype=compute_dtype
            )
            model_a_full = str(pspec["src_model"])
            model_b_full = str(pspec["tgt_model"])

        res = run_gauge_showdown(
            pspec,
            model_a_full=model_a_full,
            model_b_full=model_b_full,
            slice_a_attn_only=sl_a,
            slice_b_attn_only=sl_b,
            tok_a=tok_a,
            tok_b=tok_b,
            physics_tasks=physics_tasks,
            wikitext_path=DEFAULT_WIKITEXT_PATH if DEFAULT_WIKITEXT_PATH.is_file() else None,
            n_popqa_train=2000,
            n_popqa_eval=500,
            n_tt_cal=64,
            n_phys_cal=128,
            n_phys_test=256,
            n_perm=int(n_perm),
            train_steps=1200,
            device=device,
            compute_dtype=compute_dtype,
            dry=dry,
            seed=seed + 100 * p_idx,
        )
        pair_results[pid] = dict(res)
        _save_and_sync_json(pair_path, dict(res), out_dir, s3_sync_prefix)

        del sl_a, sl_b
        _cleanup_cuda()
        if not dry and not no_evict:
            # Evict target model after pair completes (keep src Qwen2.5-7B warm for Pair 2)
            evict_hf_model_cache(str(pspec["tgt_model"]))

    any_valid = any(bool(r.get("void_check_passed", False)) for r in pair_results.values())
    phase_payload = {
        "phase": "stage0c_showdown",
        "dry": bool(dry),
        "n_perm": int(n_perm),
        "pairs": pair_results,
        "any_pair_valid": bool(any_valid),
        "outcomes": {pid: r.get("outcome", "VOID") for pid, r in pair_results.items()},
        "outcome_diagnostics": {pid: r.get("outcome_diagnostics", {}) for pid, r in pair_results.items()},
    }
    _save_and_sync_json(phase_path, phase_payload, out_dir, s3_sync_prefix)
    return phase_payload


# ---------------------------------------------------------------------------
# Phase 2: Stage-0C 17C.2 Bidirectional Billiards Cartridge Teleportation
# ---------------------------------------------------------------------------

def run_phase_stage0c_teleport_billiards(
    *,
    out_dir: Path,
    device: torch.device,
    compute_dtype: torch.dtype,
    dry: bool,
    resume: bool,
    no_evict: bool,
    seed: int,
    s3_sync_prefix: str | None,
    t_start: float,
    max_minutes: float,
) -> dict[str, Any]:
    phase_path = out_dir / "phase_stage0c_teleport_billiards.json"
    if resume and is_valid_json(phase_path):
        print(f"[Exp17C] Resuming: skipping completed phase stage0c_teleport_billiards ({phase_path})", flush=True)
        return _load_json(phase_path)

    _check_watchdog(t_start, max_minutes, "stage0c_teleport_billiards:load")
    pair_id = "qwen25_7b_vs_qwen3_30b"
    dir_names = ("a_to_b_3584_to_2048", "b_to_a_2048_to_3584")
    dir_paths = {d: out_dir / "teleport" / f"{pair_id}_{d}.json" for d in dir_names}

    # Short-circuit before loading multi-GB backbones if BOTH direction JSONs are already complete!
    if resume and all(is_valid_json(dir_paths[d]) for d in dir_names):
        print(
            "[Exp17C] Resuming: both teleport directions already complete; assembling phase JSON without reloading backbones",
            flush=True,
        )
        directions_out = {d: _load_json(dir_paths[d]) for d in dir_names}
        any_pass = any(bool(d.get("any_protocol_pass", False)) for d in directions_out.values())
        phase_payload = {
            "phase": "stage0c_teleport_billiards",
            "pair_id": pair_id,
            "dry": bool(dry),
            "directions": directions_out,
            "stage0c_teleport_pass": bool(any_pass),
        }
        _save_and_sync_json(phase_path, phase_payload, out_dir, s3_sync_prefix)
        return phase_payload

    if dry:
        _, sl_a = _build_dry_lm_and_slice(48, slice_bounds=(1, 4), seed=seed + 201, device=device, compute_dtype=compute_dtype)
        _, sl_b = _build_dry_lm_and_slice(32, slice_bounds=(1, 4), seed=seed + 202, device=device, compute_dtype=compute_dtype)
    else:
        sl_a = _load_attn_only_slice("Qwen/Qwen2.5-7B", (10, 17), device=device, compute_dtype=compute_dtype)
        sl_b = _load_attn_only_slice("Qwen/Qwen3-30B-A3B", (16, 23), device=device, compute_dtype=compute_dtype)

    # Zero-text test-tone tasks for Protocol 1 (ZERO billiards data on Target B!)
    tt_tasks = {
        "c1a": InContextLinearRegressionTask(d=8),
        "c2": InContextLDSTask(d=6),
        "c_iso16": InContextLinearRegressionTask(d=16),
    }
    billiards_tr = (
        ElasticBilliardsTask(aux_points=32, pool_size=0)
        if dry
        else ElasticBilliardsTask(pool_size=4096, pool_length=32)
    )
    billiards_ev = ElasticBilliardsTask(aux_points=32 if dry else 256, pool_size=0)

    mt_steps = 10 if dry else 1000
    lt_steps = 10 if dry else 1500
    lens_steps = 10 if dry else 1200
    bs = 8 if dry else 32
    d_ff = 32 if dry else 256
    eval_lengths = (8, 12) if dry else (16, 32, 64)
    eval_eps = 12 if dry else 128
    fs_steps = (0, 2, 4) if dry else (0, 5, 50)
    ckpt_dir = out_dir / "teleport" / "ckpts"

    tt_specs = {
        tk: (int(t.input_dim), int(t.output_dim), str(getattr(t, "loss_kind", "mse")))
        for tk, t in tt_tasks.items()
    }

    def _get_or_train_mt(name: str, bb: nn.Module, pre_rmsnorm: bool, m_seed: int) -> MultiTaskLinearTransferModel:
        cpath = ckpt_dir / f"{pair_id}_{name}.pt"
        if resume and cpath.is_file():
            cand = MultiTaskLinearTransferModel(
                backbone=bb,
                task_specs=tt_specs,
                use_rms_matcher=True,
                pre_readout_rmsnorm=pre_rmsnorm,
                init_rms=1.0,
                init_seed=m_seed,
            ).to(device)
            if _try_load_non_backbone_ckpt(cand, cpath, device):
                print(f"[Exp17C] Resuming: loaded cached {name} from {cpath.name}", flush=True)
                return cand
        m, _ = train_multitask_test_tone_model(
            bb, tt_tasks, steps=mt_steps, batch_size=bs, length=8 if dry else 16,
            pre_readout_rmsnorm=pre_rmsnorm, device=device, seed=m_seed,
        )
        _save_non_backbone_ckpt(m, cpath, out_dir, s3_sync_prefix)
        return m

    def _get_or_train_lens(name: str, bb: nn.Module, pre_rmsnorm: bool, m_seed: int) -> LinearTransferModel:
        cpath = ckpt_dir / f"{pair_id}_{name}.pt"
        if resume and cpath.is_file():
            cand = LinearTransferModel(
                backbone=bb,
                input_dim=int(billiards_tr.input_dim),
                output_dim=int(billiards_tr.output_dim),
                stats_matcher=ScalarRMSMatcher(1.0),
                loss_kind=str(getattr(billiards_tr, "loss_kind", "mse")),
                pre_readout_rmsnorm=pre_rmsnorm,
                init_seed=m_seed,
            ).to(device)
            if _try_load_non_backbone_ckpt(cand, cpath, device):
                print(f"[Exp17C] Resuming: loaded cached {name} from {cpath.name}", flush=True)
                return cand
        m = _train_attn_only_lens(
            bb, billiards_tr, steps=lens_steps, batch_size=bs, train_length=8 if dry else 16,
            lr=1e-3, pre_readout_rmsnorm=pre_rmsnorm, device=device, seed=m_seed,
        )
        _save_non_backbone_ckpt(m, cpath, out_dir, s3_sync_prefix)
        return m

    def _get_or_train_lt(name: str, bb: nn.Module, pre_rmsnorm: bool, m_seed: int) -> LieTrotterContactSwitchModel:
        cpath = ckpt_dir / f"{pair_id}_{name}.pt"
        if resume and cpath.is_file():
            cand = LieTrotterContactSwitchModel(
                attn_only_backbone=bb,
                input_dim=int(billiards_tr.input_dim),
                output_dim=int(billiards_tr.output_dim),
                loss_kind=str(getattr(billiards_tr, "loss_kind", "mse")),
                d_ff=int(d_ff),
                lambda_gate=0.02,
                gate_init_bias=-3.0,
                use_rms_matcher=True,
                pre_readout_rmsnorm=pre_rmsnorm,
                init_seed=m_seed,
            ).to(device)
            if _try_load_non_backbone_ckpt(cand, cpath, device):
                print(f"[Exp17C] Resuming: loaded cached {name} from {cpath.name}", flush=True)
                return cand
        m = _train_lie_trotter_source(
            bb, billiards_tr, d_ff=d_ff, steps=lt_steps, batch_size=bs, train_length=8 if dry else 16,
            lr=1e-3, pre_readout_rmsnorm=pre_rmsnorm, device=device, seed=m_seed,
        )
        _save_non_backbone_ckpt(m, cpath, out_dir, s3_sync_prefix)
        return m

    # Train (or resume cached) shared multi-task test-tone models, Attn-Only lenses, & Lie-Trotter cartridges
    mt_a = _get_or_train_mt("mt_a", sl_a, False, seed + 210)
    mt_b = _get_or_train_mt("mt_b", sl_b, True, seed + 211)
    lens_a = _get_or_train_lens("lens_a", sl_a, False, seed + 220)
    lens_b = _get_or_train_lens("lens_b", sl_b, True, seed + 221)
    src_lt_a = _get_or_train_lt("src_lt_a", sl_a, False, seed + 230)
    src_lt_b = _get_or_train_lt("src_lt_b", sl_b, True, seed + 231)

    directions_out: dict[str, Any] = {}
    for dir_name, (m_src_lt, bb_tgt, m_tgt_lens, mt_src, mt_tgt, lens_src) in (
        ("a_to_b_3584_to_2048", (src_lt_a, sl_b, lens_b, mt_a, mt_b, lens_a)),
        ("b_to_a_2048_to_3584", (src_lt_b, sl_a, lens_a, mt_b, mt_a, lens_b)),
    ):
        dir_path = dir_paths[dir_name]
        if resume and is_valid_json(dir_path):
            print(f"[Exp17C] Resuming: loading completed teleport direction {dir_name}", flush=True)
            directions_out[dir_name] = _load_json(dir_path)
            continue

        _check_watchdog(t_start, max_minutes, f"stage0c_teleport_billiards:{dir_name}")
        print(f"[Exp17C] Running 17C.2 Cartridge Teleportation {dir_name}", flush=True)

        # Protocol 1 gauges: 100% task-blind C1a + C2 + C_iso(d=16), isometric RMS scale!
        gauges_p1 = fit_test_tone_layer_gauges(
            mt_src, mt_tgt, tt_tasks,
            n_cal=12 if dry else 64,
            cal_length=8 if dry else 16,
            device=device,
            batch_size=bs,
            scale_mode="iso",
            seed=derive_seed(f"17c2_p1::{dir_name}::{seed}"),
        )
        # Protocol 2 gauges: 64 unlabeled billiards trajectories on Attn-Only (0 labels, 0 grads on B!)
        gauges_p2 = fit_test_tone_layer_gauges(
            lens_src, m_tgt_lens, [billiards_ev],
            n_cal=12 if dry else 64,
            cal_length=8 if dry else 16,
            device=device,
            batch_size=bs,
            scale_mode="iso",
            seed=derive_seed(f"17c2_p2::{dir_name}::{seed}"),
        )

        # Evaluate native ceiling on target using the EXACT same eval_tag as the 5 teleport arms!
        nat_src = src_lt_b if dir_name.startswith("a_to_b") else src_lt_a
        from studies.borrowed_geometry.lib.transfer import evaluate_lengths

        task_id = getattr(billiards_ev, "name", type(billiards_ev).__name__)
        nat_ev = evaluate_lengths(
            nat_src,
            billiards_ev,
            [max(eval_lengths)],
            batch_size=bs,
            samples_per_length=eval_eps,
            device=device,
            eval_tag=f"exp17c_eval::{pair_id}::{dir_name}::{task_id}",
        )
        nat_lmax = float(nat_ev[str(max(eval_lengths))])

        arms_res = evaluate_cartridge_teleportation_arms(
            src_model=m_src_lt,
            tgt_backbone=bb_tgt,
            tgt_attn_only_model=m_tgt_lens,
            layer_gauges_protocol1=gauges_p1,
            layer_gauges_protocol2=gauges_p2,
            task=billiards_ev,
            pair_id=pair_id,
            direction=dir_name,
            protocols=("full_package", "cartridge_only"),
            cross_lora_ranks=(16, None) if dry else (64, 256, None),
            few_shot_steps=fs_steps,
            eval_lengths=eval_lengths,
            eval_episodes=eval_eps,
            batch_size=bs,
            native_ceiling_l64=nat_lmax,
            device=device,
            seed=derive_seed(f"17c2_arms::{dir_name}::{seed}"),
        )
        dir_payload = {
            "direction": dir_name,
            "protocols": {k: dict(v) for k, v in arms_res.items()},
            "any_protocol_pass": any(bool(v.get("stage0c_pass", False)) for v in arms_res.values()),
        }
        directions_out[dir_name] = dir_payload
        _save_and_sync_json(dir_path, dir_payload, out_dir, s3_sync_prefix)

    any_pass = any(bool(d.get("any_protocol_pass", False)) for d in directions_out.values())
    phase_payload = {
        "phase": "stage0c_teleport_billiards",
        "pair_id": pair_id,
        "dry": bool(dry),
        "directions": directions_out,
        "stage0c_teleport_pass": bool(any_pass),
    }
    _save_and_sync_json(phase_path, phase_payload, out_dir, s3_sync_prefix)

    del sl_a, sl_b, mt_a, mt_b, lens_a, lens_b, src_lt_a, src_lt_b
    _cleanup_cuda()
    if not dry and not no_evict:
        evict_hf_model_cache("Qwen/Qwen3-30B-A3B")
    return phase_payload


# ---------------------------------------------------------------------------
# Phase 3: Stage-0C 2-Head Weight-Space Verification (Feynman v2 <-> ar_assoc)
# ---------------------------------------------------------------------------

def run_phase_stage0c_feynman_kv(
    *,
    out_dir: Path,
    ar_assoc_ckpt: str | None,
    device: torch.device,
    compute_dtype: torch.dtype,
    dry: bool,
    resume: bool,
    seed: int,
    s3_sync_prefix: str | None,
    t_start: float,
    max_minutes: float,
) -> dict[str, Any]:
    phase_path = out_dir / "phase_stage0c_feynman_kv.json"
    if resume and is_valid_json(phase_path):
        print(f"[Exp17C] Resuming: skipping completed phase stage0c_feynman_kv ({phase_path})", flush=True)
        return _load_json(phase_path)

    _check_watchdog(t_start, max_minutes, "stage0c_feynman_kv")
    print("[Exp17C] Running 17C.2 Feynman v2 <-> ar_assoc_d512 2-head K/V verification", flush=True)

    # Validate explicit --ar-assoc-ckpt (local or s3://) loudly before any fallback!
    resolved_ar_ckpt: Path | None = (
        _resolve_ar_assoc_ckpt(ar_assoc_ckpt, out_dir) if ar_assoc_ckpt is not None else None
    )

    feynman = build_feynman_v2_operator(
        d_model=64 if dry else 256,
        n_layers=4,
        n_heads=8,
        head_dim=8 if dry else 32,
        compute_dtype=compute_dtype,
        seed=42,
    ).to(device)

    if dry and resolved_ar_ckpt is None:
        cfg = CompilerConfig(
            n_layers=4, hidden_size=96, n_heads=8, head_dim=12,
            ffn_size=192, vocab_size=64, max_seq_len=64,
        )
        ar_lm = TinyCompilerLM(cfg, init_seed=seed + 301).to(device)
        ar_slice = FrozenCompilerSlice(
            ar_lm, start=0, end=len(ar_lm.layers), zero_mlp=True, compute_dtype=compute_dtype
        ).to(device)
        split_ar = 2
    else:
        if resolved_ar_ckpt is not None:
            ckpt = torch.load(resolved_ar_ckpt, map_location="cpu", weights_only=False)
            cfg_dict = ckpt.get("config") or ckpt.get("cfg")
            cfg = CompilerConfig(**cfg_dict) if isinstance(cfg_dict, dict) else default_exp10_config()
            ar_lm = TinyCompilerLM(cfg, init_seed=42)
            sd = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt))
            ar_lm.load_state_dict(sd, strict=True)
            ar_lm = ar_lm.to(device).eval()
        else:
            cfg = default_exp10_config()
            ar_ckpt_dir = out_dir / "ar_assoc_auto"
            ar_ckpt_dir.mkdir(parents=True, exist_ok=True)
            ar_ckpt_file = ar_ckpt_dir / "ckpt_ar_assoc_d512.pt"
            ar_lm, _ = train_compiler_v2(
                cfg,
                stream_name="assoc_recall",
                objective="causal",
                total_tokens=60_000_000,
                batch_size=64,
                lr=1e-3,
                device=device,
                dtype=compute_dtype,
                seed=seed + 301,
                seq_len=256,
                ckpt_dir=ar_ckpt_dir,
                run_name="ar_assoc_d512",
                resume_path=ar_ckpt_file if (resume and ar_ckpt_file.is_file()) else None,
            )
            ar_lm.eval()
            if ar_ckpt_file.is_file() and s3_sync_prefix:
                try:
                    rel = str(ar_ckpt_file.relative_to(out_dir))
                except ValueError:
                    rel = ar_ckpt_file.name
                _s3_cp_upload(ar_ckpt_file, s3_sync_prefix, rel)
        ar_slice = FrozenCompilerSlice(
            ar_lm, start=0, end=len(ar_lm.layers), zero_mlp=True, compute_dtype=compute_dtype
        ).to(device)
        split_ar = 2 if dry else 3

    tt_tasks = {
        "c1a": InContextLinearRegressionTask(d=8),
        "c2": InContextLDSTask(d=6),
    }
    mt_f, _ = train_multitask_test_tone_model(
        feynman, tt_tasks, steps=10 if dry else 800, batch_size=8 if dry else 32,
        length=8 if dry else 16, pre_readout_rmsnorm=True, device=device, seed=seed + 310,
    )
    mt_ar, _ = train_multitask_test_tone_model(
        ar_slice, tt_tasks, steps=10 if dry else 800, batch_size=8 if dry else 32,
        length=8 if dry else 16, pre_readout_rmsnorm=True, device=device, seed=seed + 311,
    )

    # Capture midpoint states (split 2 on Feynman <-> split_ar on ar_assoc)
    split_f = 2
    from studies.borrowed_geometry.lib.exp17c_gauge_teleport import (
        _capture_entry_and_layer_exits,
        fit_exact_procrustes_gauge,
    )

    hf_list, har_list = [], []
    n_cal_ep = 12 if dry else 64
    cal_bs = 8 if dry else 32
    cal_len = 8 if dry else 16
    for tk, task in tt_tasks.items():
        for bi in range(max(1, (n_cal_ep + cal_bs - 1) // cal_bs)):
            cur_bs = min(cal_bs, n_cal_ep - bi * cal_bs)
            if cur_bs <= 0:
                break
            b = task.sample(cur_bs, cal_len, derive_seed(f"17c_fkv::{tk}::{bi}::{seed}"))
            x_dev = b.inputs.to(device)
            st_f = _capture_entry_and_layer_exits(mt_f, x_dev, task_name=tk)
            st_a = _capture_entry_and_layer_exits(mt_ar, x_dev, task_name=tk)
            hf_list.append(st_f[split_f].reshape(-1, st_f[split_f].shape[-1]))
            har_list.append(st_a[split_ar].reshape(-1, st_a[split_ar].shape[-1]))

    g_mid = fit_exact_procrustes_gauge(torch.cat(hf_list, dim=0), torch.cat(har_list, dim=0), scale_mode="iso")
    kv_res = verify_feynman_ar_weight_space_alignment(
        feynman,
        ar_lm,
        g_mid,
        ar_top_k_heads=2,
        n_haar_draws=10 if dry else 50,
        seed=seed + 320,
        device=device,
    )
    phase_payload = {
        "phase": "stage0c_feynman_kv",
        "dry": bool(dry),
        "split_feynman": int(split_f),
        "split_ar": int(split_ar),
        "mid_gauge_fit_r2_ols": float(g_mid["fit_r2_ols"]),
        "alignment": kv_res,
        "stage0c_kv_pass": bool(kv_res["stage0c_kv_pass"]),
    }
    _save_and_sync_json(phase_path, phase_payload, out_dir, s3_sync_prefix)

    del feynman, ar_lm, ar_slice, mt_f, mt_ar
    _cleanup_cuda()
    return phase_payload


# ---------------------------------------------------------------------------
# Phase 4: Full 17C ContactHopperFault Robotics Teleportation (Gated on Stage-0C)
# ---------------------------------------------------------------------------

def run_phase_full17c_contact_robotics(
    *,
    out_dir: Path,
    pair1_target: str,
    stage0c_passed: bool,
    force_full: bool,
    device: torch.device,
    compute_dtype: torch.dtype,
    dry: bool,
    resume: bool,
    no_evict: bool,
    seed: int,
    s3_sync_prefix: str | None,
    t_start: float,
    max_minutes: float,
) -> dict[str, Any]:
    phase_path = out_dir / "phase_full17c_contact_robotics.json"
    if resume and is_valid_json(phase_path):
        prev = _load_json(phase_path)
        if not (prev.get("skipped_due_to_stage0c_kill") and (force_full or stage0c_passed)):
            print(f"[Exp17C] Resuming: skipping completed phase full17c_contact_robotics ({phase_path})", flush=True)
            return prev
        print(
            "[Exp17C] Resuming: previous full17c_contact_robotics was skipped under Stage-0C kill, "
            f"re-running now (force_full={force_full}, stage0c_passed={stage0c_passed})",
            flush=True,
        )

    if not stage0c_passed and not force_full:
        skipped = {
            "phase": "full17c_contact_robotics",
            "skipped_due_to_stage0c_kill": True,
            "stage0c_passed": False,
        }
        _save_and_sync_json(phase_path, skipped, out_dir, s3_sync_prefix)
        print("[Exp17C] Stage-0C gate did not pass; skipping full17c_contact_robotics (Rule 6 kill bar).", flush=True)
        return skipped

    _check_watchdog(t_start, max_minutes, "full17c_contact_robotics")
    print("[Exp17C] Running Full 17C ContactHopperFault closed-loop cartridge teleportation", flush=True)

    env = ContactHopperFaultEnv(T=24, t_shock=12) if dry else ContactHopperFaultEnv(T=100, t_shock=40)
    pair_cfgs = [
        {
            "pair_id": "qwen25_7b_to_qwen3_30b",
            "src_repo": "Qwen/Qwen2.5-7B",
            "tgt_repo": "Qwen/Qwen3-30B-A3B",
            "src_slice": (1, 4) if dry else (10, 17),
            "tgt_slice": (1, 4) if dry else (16, 23),
            "dry_d_src": 48,
            "dry_d_tgt": 32,
        },
        {
            "pair_id": "pair1_tgt_to_qwen3_30b",
            "src_repo": str(pair1_target),
            "tgt_repo": "Qwen/Qwen3-30B-A3B",
            "src_slice": (1, 4) if dry else (12, 19),
            "tgt_slice": (1, 4) if dry else (16, 23),
            "dry_d_src": 64,
            "dry_d_tgt": 32,
        },
    ]

    tt_tasks = {
        "c1a": InContextLinearRegressionTask(d=8),
        "c2": InContextLDSTask(d=6),
        "c_iso16": InContextLinearRegressionTask(d=16),
    }

    pair_out: dict[str, Any] = {}
    for pi, pcfg in enumerate(pair_cfgs):
        pid = str(pcfg["pair_id"])
        p_path = out_dir / "robotics" / f"{pid}.json"
        if resume and is_valid_json(p_path):
            pair_out[pid] = _load_json(p_path)
            continue

        _check_watchdog(t_start, max_minutes, f"full17c_contact_robotics:{pid}")
        if dry:
            _, sl_src = _build_dry_lm_and_slice(
                int(pcfg["dry_d_src"]), slice_bounds=tuple(pcfg["src_slice"]),
                seed=seed + 400 + 2 * pi, device=device, compute_dtype=compute_dtype,
            )
            _, sl_tgt = _build_dry_lm_and_slice(
                int(pcfg["dry_d_tgt"]), slice_bounds=tuple(pcfg["tgt_slice"]),
                seed=seed + 401 + 2 * pi, device=device, compute_dtype=compute_dtype,
            )
        else:
            sl_src = _load_attn_only_slice(pcfg["src_repo"], tuple(pcfg["src_slice"]), device=device, compute_dtype=compute_dtype)
            sl_tgt = _load_attn_only_slice(pcfg["tgt_repo"], tuple(pcfg["tgt_slice"]), device=device, compute_dtype=compute_dtype)

        # Fit 100% task-blind test-tone gauges
        mt_src, _ = train_multitask_test_tone_model(
            sl_src, tt_tasks, steps=8 if dry else 1000, batch_size=8 if dry else 32,
            length=8 if dry else 16, pre_readout_rmsnorm=True, device=device, seed=seed + 410 + pi,
        )
        mt_tgt, _ = train_multitask_test_tone_model(
            sl_tgt, tt_tasks, steps=8 if dry else 1000, batch_size=8 if dry else 32,
            length=8 if dry else 16, pre_readout_rmsnorm=True, device=device, seed=seed + 420 + pi,
        )
        gauges = fit_test_tone_layer_gauges(
            mt_src, mt_tgt, tt_tasks, n_cal=10 if dry else 64, cal_length=8 if dry else 16,
            device=device, batch_size=8 if dry else 32, scale_mode="iso", seed=seed + 430 + pi,
        )

        # Train Source A Lie-Trotter robotics controller via DAgger
        src_ctrl = LieTrotterContactSwitchModel(
            attn_only_backbone=sl_src,
            input_dim=env.input_dim,
            output_dim=env.output_dim,
            loss_kind="mse",
            d_ff=32 if dry else 256,
            lambda_gate=0.02,
            use_rms_matcher=True,
            pre_readout_rmsnorm=True,
            init_seed=seed + 440 + pi,
        ).to(device)
        train_contact_dagger(
            src_ctrl, env, device=device,
            n_rounds=1 if dry else 3,
            init_steps=4 if dry else 800,
            dagger_steps=2 if dry else 300,
            batch_size=8 if dry else 32,
            n_rollout_eps=4 if dry else 48,
            lr=1e-3,
            seed=seed + 440 + pi,
            verbose=False,
            context_len=8 if dry else 32,
        )

        # Train Target B Attn-Only floor via DAgger
        tgt_ao = LinearTransferModel(
            backbone=sl_tgt, input_dim=env.input_dim, output_dim=env.output_dim,
            stats_matcher=ScalarRMSMatcher(1.0), loss_kind="mse",
            pre_readout_rmsnorm=True, init_seed=seed + 450 + pi,
        ).to(device)
        train_contact_dagger(
            tgt_ao, env, device=device,
            n_rounds=1 if dry else 3,
            init_steps=4 if dry else 800,
            dagger_steps=2 if dry else 300,
            batch_size=8 if dry else 32,
            n_rollout_eps=4 if dry else 48,
            lr=1e-3,
            seed=seed + 450 + pi,
            verbose=False,
            context_len=8 if dry else 32,
        )

        # Zero-shot teleport into Target B + Cross-LoRA + R_rand controls
        m_tele = teleport_lie_trotter_cartridge(src_ctrl, sl_tgt, gauges, teleport_io=True).to(device)
        cl_gauges = build_cross_lora_raw_svd_gauges(sl_src, sl_tgt, rank=None)
        m_cl = teleport_lie_trotter_cartridge(src_ctrl, sl_tgt, cl_gauges, teleport_io=True).to(device)
        rand_gauges = build_random_orthogonal_gauges(gauges, seed=seed + 460 + pi)
        m_rand = teleport_lie_trotter_cartridge(src_ctrl, sl_tgt, rand_gauges, teleport_io=True).to(device)

        n_eval_eps = 4 if dry else 64
        ctx_len = 8 if dry else 32
        arms_eval: dict[str, Any] = {}
        for arm_name, arm_m in (
            ("src_native", src_ctrl),
            ("target_attn_only", tgt_ao),
            ("teleported", m_tele),
            ("cross_lora", m_cl),
            ("random_orth", m_rand),
        ):
            wrapper = ContactControllerWrapper(arm_m, env, device=device, context_len=ctx_len)
            arms_eval[arm_name] = evaluate_contact_controller(
                wrapper, env, n_episodes=n_eval_eps, seed=seed + 470 + pi
            )

        rec = {"pair_id": pid, "arms": arms_eval}
        pair_out[pid] = rec
        _save_and_sync_json(p_path, rec, out_dir, s3_sync_prefix)

        del sl_src, sl_tgt, src_ctrl, tgt_ao, m_tele, m_cl, m_rand
        _cleanup_cuda()
        if not dry and not no_evict:
            evict_hf_model_cache(str(pcfg["src_repo"]))

    phase_payload = {
        "phase": "full17c_contact_robotics",
        "skipped_due_to_stage0c_kill": False,
        "dry": bool(dry),
        "pairs": pair_out,
    }
    _save_and_sync_json(phase_path, phase_payload, out_dir, s3_sync_prefix)
    return phase_payload


# ---------------------------------------------------------------------------
# CLI & Main Entrypoint
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Exp 17C: Zero-Text Test-Tone Gauge vs. Plato's Key & Cross-Architecture Cartridge Teleportation"
    )
    p.add_argument("--out-dir", type=str, default="studies/borrowed_geometry/results/exp17c")
    p.add_argument(
        "--phases",
        nargs="+",
        default=None,
        help=f"Subset of {','.join(ALL_PHASES)} (default: all)",
    )
    p.add_argument("--stage0-only", action="store_true", help="Run only Stage-0C gate phases")
    p.add_argument("--resume", action="store_true", help="Skip already-completed atomic phase/pair JSONs")
    p.add_argument("--dry", action="store_true", help="Fast CPU synthetic end-to-end smoke run (0 network)")
    p.add_argument("--no-evict", action="store_true", help="Keep HF Hub cache after completed pairs")
    p.add_argument("--max-minutes", type=float, default=240.0, help="Wall-clock watchdog limit in minutes")
    p.add_argument("--s3-sync-prefix", type=str, default=None, help="Optional s3://bucket/prefix for immediate sync")
    p.add_argument("--device", type=str, default="auto", help="Device (auto, cuda, cpu)")
    p.add_argument("--dtype", type=str, default="auto", help="Compute dtype (auto, bfloat16, float32, float16)")
    p.add_argument("--seed", type=int, default=17042)
    p.add_argument("--n-perm", type=int, default=50, help="True derangement permutation null draws (default: 50)")
    p.add_argument(
        "--pair1-target",
        type=str,
        default="meta-llama/Llama-3.1-8B",
        help="Explicit Pair 1 target repo (e.g. mistralai/Mistral-7B-v0.1 if gated token absent; NEVER silent)",
    )
    p.add_argument(
        "--pair2-target",
        type=str,
        default="Qwen/Qwen3-30B-A3B-Base",
        help="Explicit Pair 2 target repo (default: Qwen/Qwen3-30B-A3B-Base, matched Base-vs-Base with Qwen2.5-7B & Llama-3.1-8B)",
    )
    p.add_argument("--ar-assoc-ckpt", type=str, default=None, help="Optional pretrained ar_assoc_d512 checkpoint")
    p.add_argument("--force-full", action="store_true", help="Run full17c_contact_robotics even if Stage-0C did not pass")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    t_start = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.resume and args.s3_sync_prefix:
        _maybe_s3_pull_dir(args.s3_sync_prefix, out_dir)

    phases = _parse_phases(args.phases, bool(args.stage0_only))
    device = _resolve_device(args.device)
    compute_dtype = _resolve_dtype(args.dtype, device, bool(args.dry))

    print(
        f"[Exp17C] phases={phases} device={device} dtype={compute_dtype} "
        f"dry={args.dry} resume={args.resume} n_perm={args.n_perm}",
        flush=True,
    )

    phases_out: dict[str, Any] = {}
    if args.resume:
        summary_prev_path = out_dir / "summary.json"
        if is_valid_json(summary_prev_path):
            prev_summary = _load_json(summary_prev_path)
            prev_phases = prev_summary.get("phases")
            if isinstance(prev_phases, dict):
                for pk, pv in prev_phases.items():
                    if pk in ALL_PHASES and isinstance(pv, dict):
                        phases_out[pk] = pv
        for p_name in ALL_PHASES:
            p_file = out_dir / f"phase_{p_name}.json"
            if is_valid_json(p_file):
                phases_out[p_name] = _load_json(p_file)
    watchdog_triggered = False

    try:
        if "stage0c_showdown" in phases:
            phases_out["stage0c_showdown"] = run_phase_stage0c_showdown(
                out_dir=out_dir,
                pair1_target=str(args.pair1_target),
                pair2_target=str(args.pair2_target),
                device=device,
                compute_dtype=compute_dtype,
                dry=bool(args.dry),
                resume=bool(args.resume),
                no_evict=bool(args.no_evict),
                n_perm=int(args.n_perm),
                seed=int(args.seed),
                s3_sync_prefix=args.s3_sync_prefix,
                t_start=t_start,
                max_minutes=float(args.max_minutes),
            )

        if "stage0c_teleport_billiards" in phases:
            phases_out["stage0c_teleport_billiards"] = run_phase_stage0c_teleport_billiards(
                out_dir=out_dir,
                device=device,
                compute_dtype=compute_dtype,
                dry=bool(args.dry),
                resume=bool(args.resume),
                no_evict=bool(args.no_evict),
                seed=int(args.seed),
                s3_sync_prefix=args.s3_sync_prefix,
                t_start=t_start,
                max_minutes=float(args.max_minutes),
            )

        if "stage0c_feynman_kv" in phases:
            phases_out["stage0c_feynman_kv"] = run_phase_stage0c_feynman_kv(
                out_dir=out_dir,
                ar_assoc_ckpt=args.ar_assoc_ckpt,
                device=device,
                compute_dtype=compute_dtype,
                dry=bool(args.dry),
                resume=bool(args.resume),
                seed=int(args.seed),
                s3_sync_prefix=args.s3_sync_prefix,
                t_start=t_start,
                max_minutes=float(args.max_minutes),
            )

        # Compute frozen Stage-0C gate verdict before Full 17C
        showdown_ok = bool(phases_out.get("stage0c_showdown", {}).get("any_pair_valid", False))
        teleport_ok = bool(phases_out.get("stage0c_teleport_billiards", {}).get("stage0c_teleport_pass", False))
        kv_ok = bool(phases_out.get("stage0c_feynman_kv", {}).get("stage0c_kv_pass", False))
        stage0c_passed = bool(showdown_ok and teleport_ok and kv_ok)

        if "full17c_contact_robotics" in phases:
            phases_out["full17c_contact_robotics"] = run_phase_full17c_contact_robotics(
                out_dir=out_dir,
                pair1_target=str(args.pair1_target),
                stage0c_passed=stage0c_passed,
                force_full=bool(args.force_full),
                device=device,
                compute_dtype=compute_dtype,
                dry=bool(args.dry),
                resume=bool(args.resume),
                no_evict=bool(args.no_evict),
                seed=int(args.seed),
                s3_sync_prefix=args.s3_sync_prefix,
                t_start=t_start,
                max_minutes=float(args.max_minutes),
            )
    except _WatchdogExceeded as exc:
        watchdog_triggered = True
        print(f"[Exp17C] WATCHDOG: {exc}", flush=True)

    showdown_ok = bool(phases_out.get("stage0c_showdown", {}).get("any_pair_valid", False))
    teleport_ok = bool(phases_out.get("stage0c_teleport_billiards", {}).get("stage0c_teleport_pass", False))
    kv_ok = bool(phases_out.get("stage0c_feynman_kv", {}).get("stage0c_kv_pass", False))

    verdicts: dict[str, Any] = {
        "stage0c_showdown_valid": showdown_ok,
        "stage0c_showdown_outcomes": phases_out.get("stage0c_showdown", {}).get("outcomes", {}),
        "stage0c_teleport_pass": teleport_ok,
        "stage0c_kv_pass": kv_ok,
        "stage0c_pass": bool(showdown_ok and teleport_ok and kv_ok),
        "watchdog_triggered": bool(watchdog_triggered),
    }

    summary: Exp17Summary = Exp17Summary(
        schema_version=SCHEMA_VERSION,
        experiment="exp17c",
        dry=bool(args.dry),
        stage0=bool(args.stage0_only or set(phases).issubset(set(STAGE0_PHASES))),
        device=str(device),
        dtype=str(compute_dtype),
        elapsed_sec=float(time.time() - t_start),
        verdicts=verdicts,
        phases=phases_out,
    )
    validate_exp17_payload(dict(summary), "exp17c")
    _save_and_sync_json(out_dir / "summary.json", dict(summary), out_dir, args.s3_sync_prefix)
    print(f"[Exp17C] Completed in {summary['elapsed_sec']:.1f}s -> {out_dir / 'summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
