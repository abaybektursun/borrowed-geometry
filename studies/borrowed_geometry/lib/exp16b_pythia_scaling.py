"""Experiment 16B: True Parameter & Compute Scaling Law across Pythia-70M -> 12B
and Training Steps 0 -> 143k.

Provides:
  1. Verified Pythia-deduped scale table (``PYTHIA_SCALES``) with exact parameter
     counts (``N_total``, ``N_non_emb``), layer bounds (``mid50`` primary, ``mid4``
     depth-controlled), and safe checkpoint format flags (``use_safetensors=False``
     for ``2.8b, 6.9b, 12b`` to avoid broken partial safetensors uploads).
  2. ``load_pythia_attn_slice``: version-guarded ``transformers`` 4.x/5.x loader
     that extracts frozen ``Attn-Only`` (``zero_mlp=True``) ``mid50`` and
     zero-copy ``mid4`` ``.sub_slice()`` views, immediately frees the full HF
     model, and supports HF cache eviction via ``evict_hf_model_cache``.
  3. ``eval_pythia_checkpoint``: evaluates frozen ``Attn-Only`` (``mid50`` +
     ``mid4``, plus matched ``RowShuffle(Attn-Only)`` null at ``step143000`` and
     optionally ``step0``) with ``LinearTransferModel(pre_readout_rmsnorm=True)``
     in fp32 on 4 unseen continuous physics tasks: ``c1a``, ``c2``, ``p2``
     (``HaarLorenz63Task``), and ``ks`` (``KuramotoSivashinskyPDETask``), with
     atomic per-checkpoint JSON writes and ``--resume`` support.
  4. ``run_pythia_procrustes_matrix``: Cross-Scale *Plato's Key* Rigid Procrustes
     reusing ``evaluate_procrustes_vs_ridge_stitch`` on ``{c1a, p2}`` for all
     scales at ``step143000`` and training-step trajectories for ``410m`` & ``2.8b``
     against ``Feynman v2`` (``d=256``) and ``Qwen3-30B-A3B Attn-Only (L16..23)``.
  5. ``fit_pythia_scaling_laws``: fp64 Chinchilla power-law fitter
     ``MSE(N, D) = A + B * N^(-alpha) + C_tok * D^(-beta)`` using
     ``scipy.optimize.least_squares`` with Huber loss in log-space (with an
     exact pure-numpy fp64 Huber-IRLS Levenberg-Marquardt fallback when scipy
     is unavailable), reporting both ``N_non_emb`` and ``N_total``, ``R^2``,
     and iso-compute ``C = 6 N D`` slope.
"""
from __future__ import annotations

import copy
import gc
import json
import math
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn

from .backbones import FrozenHFSlice, ScalarRMSMatcher, evict_hf_model_cache
from .exp15a_feynman_procrustes import (
    FeynmanV2Operator,
    build_feynman_v2_operator,
    evaluate_procrustes_vs_ridge_stitch,
)
from .exp15b_coprocessor import KuramotoSivashinskyPDETask
from .physics_tasks import HaarLorenz63Task
from .tasks import InContextLDSTask, InContextLinearRegressionTask, derive_seed
from .transfer import LinearTransferModel, TrainConfig, train_transfer

__all__ = [
    "PYTHIA_DEFAULT_STEPS",
    "PYTHIA_SCALES",
    "PYTHIA_SCALE_ORDER",
    "PYTHIA_TASKS",
    "PYTHIA_TOKENS_PER_STEP",
    "PROCRUSTES_TASKS",
    "QWEN3_30B_SPEC",
    "atomic_write_json",
    "eval_pythia_checkpoint",
    "fit_chinchilla_power_law",
    "fit_pythia_scaling_laws",
    "load_pythia_attn_slice",
    "make_row_shuffle_slice",
    "maybe_s3_sync",
    "pythia_step_to_int",
    "pythia_step_to_tokens",
    "run_pythia_procrustes_matrix",
]

# ---------------------------------------------------------------------------
# Verified Pythia-Deduped Scale & Step Specifications
# ---------------------------------------------------------------------------

# Pythia training batch size: 1024 sequences * 2048 tokens = 2,097,152 tokens/step
PYTHIA_TOKENS_PER_STEP: int = 2_097_152

PYTHIA_SCALE_ORDER: tuple[str, ...] = (
    "70m",
    "160m",
    "410m",
    "1b",
    "2.8b",
    "6.9b",
    "12b",
)

PYTHIA_DEFAULT_STEPS: tuple[str, ...] = (
    "step0",
    "step1000",
    "step4000",
    "step16000",
    "step64000",
    "step143000",
)

PYTHIA_TASKS: tuple[str, ...] = ("c1a", "c2", "p2", "ks")
PROCRUSTES_TASKS: tuple[str, ...] = ("c1a", "p2")

PYTHIA_SCALES: dict[str, dict[str, Any]] = {
    "70m": {
        "scale": "70m",
        "repo_id": "EleutherAI/pythia-70m-deduped",
        "N_total": 70.4e6,
        "N_non_emb": 18.9e6,
        "L": 6,
        "H": 512,
        "mid50": (1, 4),
        "mid4": (1, 4),
        "use_safetensors": True,
    },
    "160m": {
        "scale": "160m",
        "repo_id": "EleutherAI/pythia-160m-deduped",
        "N_total": 162e6,
        "N_non_emb": 85.1e6,
        "L": 12,
        "H": 768,
        "mid50": (3, 8),
        "mid4": (4, 7),
        "use_safetensors": True,
    },
    "410m": {
        "scale": "410m",
        "repo_id": "EleutherAI/pythia-410m-deduped",
        "N_total": 405e6,
        "N_non_emb": 302e6,
        "L": 24,
        "H": 1024,
        "mid50": (6, 17),
        "mid4": (10, 13),
        "use_safetensors": True,
    },
    "1b": {
        "scale": "1b",
        "repo_id": "EleutherAI/pythia-1b-deduped",
        "N_total": 1.01e9,
        "N_non_emb": 805e6,
        "L": 16,
        "H": 2048,
        "mid50": (4, 11),
        "mid4": (6, 9),
        "use_safetensors": True,
    },
    "2.8b": {
        "scale": "2.8b",
        "repo_id": "EleutherAI/pythia-2.8b-deduped",
        "N_total": 2.78e9,
        "N_non_emb": 2.52e9,
        "L": 32,
        "H": 2560,
        "mid50": (8, 23),
        "mid4": (14, 17),
        "use_safetensors": False,  # CRITICAL: step64000 partial safetensors & step143000 .bin-only
    },
    "6.9b": {
        "scale": "6.9b",
        "repo_id": "EleutherAI/pythia-6.9b-deduped",
        "N_total": 6.86e9,
        "N_non_emb": 6.44e9,
        "L": 32,
        "H": 4096,
        "mid50": (8, 23),
        "mid4": (14, 17),
        "use_safetensors": False,
    },
    "12b": {
        "scale": "12b",
        "repo_id": "EleutherAI/pythia-12b-deduped",
        "N_total": 11.8e9,
        "N_non_emb": 11.3e9,
        "L": 36,
        "H": 5120,
        "mid50": (9, 26),
        "mid4": (16, 19),
        "use_safetensors": False,
    },
}

QWEN3_30B_SPEC: dict[str, Any] = {
    "tag": "qwen3_30b",
    "display_name": "Qwen3-30B-A3B (L16..23, Attn-Only)",
    "repo_id": "Qwen/Qwen3-30B-A3B",
    "slice_bounds": (16, 23),
    "split": 4,
    "calib_rms": 1.0,
    "pre_readout_rmsnorm": True,
    "zero_mlp": True,
}

_TASK_POOL_CACHE: dict[str, Any] = {}


# ---------------------------------------------------------------------------
# Basic Helpers
# ---------------------------------------------------------------------------

def pythia_step_to_int(step: str) -> int:
    """Parse ``'step143000'`` -> ``143000``."""
    s = str(step).strip().lower()
    if s.startswith("step"):
        s = s[4:]
    return int(s)


def pythia_step_to_tokens(step: str) -> float:
    """Return total training tokens seen at ``step`` (2,097,152 tokens/step)."""
    return float(pythia_step_to_int(step) * PYTHIA_TOKENS_PER_STEP)


def _strip_tensors(obj: Any) -> Any:
    """Recursively convert tensors / numpy scalars into JSON-serializable Python types."""
    if isinstance(obj, torch.Tensor):
        if obj.ndim == 0:
            return float(obj.item())
        return obj.detach().cpu().tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {str(k): _strip_tensors(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_strip_tensors(v) for v in obj]
    return obj


def atomic_write_json(path: Path | str, payload: dict[str, Any]) -> None:
    """Atomically write JSON via temp file + ``os.replace``."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(_strip_tensors(payload), f, indent=2, sort_keys=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)


def is_valid_json(path: Path | str) -> bool:
    p = Path(path)
    if not p.is_file() or p.stat().st_size == 0:
        return False
    try:
        with open(p, "r", encoding="utf-8") as f:
            json.load(f)
        return True
    except Exception:
        return False


def maybe_s3_sync(local_path: Path | str, s3_sync_prefix: str | None, rel_path: str) -> bool:
    """Optionally copy ``local_path`` to ``{s3_sync_prefix}/{rel_path}`` via ``aws s3 cp``.

    Gracefully returns ``False`` (without raising) if ``s3_sync_prefix`` is empty,
    ``aws`` CLI is not installed, or AWS credentials are not configured (e.g. Colab).
    """
    if not s3_sync_prefix:
        return False
    aws_bin = shutil.which("aws")
    if aws_bin is None:
        return False
    dst = f"{s3_sync_prefix.rstrip('/')}/{rel_path.lstrip('/')}"
    try:
        res = subprocess.run(
            [aws_bin, "s3", "cp", str(local_path), dst, "--region", "us-east-1", "--only-show-errors"],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if res.returncode != 0:
            print(
                f"[Exp16B S3] skipped sync to {dst} (rc={res.returncode}): {res.stderr.strip()}",
                flush=True,
            )
            return False
        return True
    except Exception as exc:
        print(f"[Exp16B S3] skipped sync to {dst}: {exc}", flush=True)
        return False


def _cleanup_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _transformers_dtype_kwarg(compute_dtype: torch.dtype) -> dict[str, Any]:
    """Clean ``transformers`` 4.x vs 5.x dtype keyword argument guard."""
    import transformers

    major = int(str(transformers.__version__).split(".")[0])
    if major >= 5:
        return {"dtype": compute_dtype}
    return {"torch_dtype": compute_dtype}


# ---------------------------------------------------------------------------
# Safe Pythia Loader & RowShuffle Helper
# ---------------------------------------------------------------------------

def _build_dry_gptneox(scale: str, step: str) -> nn.Module:
    """Tiny synthetic ``GPTNeoXModel`` for ``--dry`` smoke runs (0 downloads)."""
    from transformers import GPTNeoXConfig, GPTNeoXModel

    spec = PYTHIA_SCALES[scale]
    L_real = int(spec["L"])
    # Keep tiny hidden_size=32 while preserving exact layer count L_real for small scales
    # and compact 8 layers for large scales (mapped cleanly in load_pythia_attn_slice).
    n_layers = min(L_real, 8) if L_real > 12 else L_real
    seed = derive_seed(f"exp16b_dry_gptneox::{scale}::{step}")
    gen = torch.Generator(device="cpu").manual_seed(seed)
    cfg = GPTNeoXConfig(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=n_layers,
        num_attention_heads=4,
        intermediate_size=64,
        max_position_embeddings=128,
        rotary_pct=0.25,
        use_parallel_residual=True,
    )
    torch.manual_seed(seed)
    model = GPTNeoXModel(cfg).eval()
    # Add small deterministic step-dependent scaling so different steps are distinct
    step_num = pythia_step_to_int(step)
    scale_factor = 1.0 / (1.0 + 0.05 * math.log1p(step_num))
    with torch.no_grad():
        for p in model.parameters():
            if p.ndim >= 2:
                p.mul_(scale_factor)
    del gen
    return model


def _dry_bounds_for_layers(n_layers: int) -> tuple[tuple[int, int], tuple[int, int]]:
    """Return ``(mid50, mid4)`` bounds for a compact dry model of ``n_layers`` layers."""
    if n_layers == 6:
        return (1, 4), (1, 4)
    if n_layers == 12:
        return (3, 8), (4, 7)
    # Default 8 layers: mid50=(2, 5) (4 layers), mid4=(2, 5) (4 layers)
    lo = max(0, n_layers // 4)
    hi = min(n_layers - 1, lo + max(3, n_layers // 2 - 1))
    mid4_lo = lo + max(0, (hi - lo + 1 - 4) // 2)
    mid4_hi = min(hi, mid4_lo + 3)
    return (lo, hi), (mid4_lo, mid4_hi)


def load_pythia_attn_slice(
    scale: str,
    step: str = "step143000",
    *,
    mode: str = "pretrained",
    shuffle_seed: int = 42,
    compute_dtype: torch.dtype = torch.bfloat16,
    device: torch.device | str | None = None,
    hf_model: nn.Module | None = None,
    dry: bool = False,
) -> tuple[FrozenHFSlice, FrozenHFSlice]:
    """Load frozen ``Attn-Only`` (``zero_mlp=True``) ``mid50`` and zero-copy ``mid4`` slices.

    - Uses ``AutoModel.from_pretrained(repo_id, revision=step, use_safetensors=spec["use_safetensors"],
      low_cpu_mem_usage=True, ...)`` with a ``transformers`` 4.x vs 5.x dtype kwarg guard.
    - Slices via ``FrozenHFSlice.from_hf_model(..., zero_mlp=True)``.
    - Immediately deletes ``hf_model`` and calls ``gc.collect()``.
    - Moves ``mid50_slice`` to ``device`` (if given) BEFORE taking ``mid4_slice = mid50_slice.sub_slice(...)``
      so both views share the exact same frozen attention weights on ``device`` with zero copy.
    """
    if scale not in PYTHIA_SCALES:
        raise ValueError(f"Unknown Pythia scale {scale!r}; expected one of {list(PYTHIA_SCALES)}")
    spec = PYTHIA_SCALES[scale]
    mid50_lo, mid50_hi = tuple(spec["mid50"])
    mid4_lo, mid4_hi = tuple(spec["mid4"])

    owned_hf_model = False
    model_obj: nn.Module
    if hf_model is not None:
        model_obj = hf_model
        # If caller supplied a synthetic model with fewer layers than spec["L"], adapt bounds cleanly
        base_layers = getattr(getattr(model_obj, "gpt_neox", model_obj), "layers", None)
        if base_layers is not None and len(base_layers) < spec["L"]:
            (mid50_lo, mid50_hi), (mid4_lo, mid4_hi) = _dry_bounds_for_layers(len(base_layers))
    elif dry:
        model_obj = _build_dry_gptneox(scale, step)
        owned_hf_model = True
        n_dry_layers = len(model_obj.layers)
        if n_dry_layers < spec["L"]:
            (mid50_lo, mid50_hi), (mid4_lo, mid4_hi) = _dry_bounds_for_layers(n_dry_layers)
    else:
        from transformers import AutoModel

        dtype_kw = _transformers_dtype_kwarg(compute_dtype)
        model_obj = AutoModel.from_pretrained(
            spec["repo_id"],
            revision=str(step),
            use_safetensors=bool(spec["use_safetensors"]),
            low_cpu_mem_usage=True,
            **dtype_kw,
        )
        model_obj.eval()
        owned_hf_model = True

    try:
        mid50_slice = FrozenHFSlice.from_hf_model(
            model_obj,
            start=mid50_lo,
            end=mid50_hi,
            compute_dtype=compute_dtype,
            mode=mode,
            shuffle_seed=shuffle_seed,
            zero_mlp=True,
        )
    finally:
        if owned_hf_model:
            del model_obj
            _cleanup_memory()

    if device is not None:
        mid50_slice = mid50_slice.to(device).eval()

    local_start = mid4_lo - mid50_lo
    local_end = mid4_hi - mid50_lo
    mid4_slice = mid50_slice.sub_slice(local_start, local_end)
    return mid50_slice, mid4_slice


def make_row_shuffle_slice(
    attn_slice: FrozenHFSlice,
    *,
    shuffle_seed: int = 42,
    mid4_local_bounds: tuple[int, int] | None = None,
) -> tuple[FrozenHFSlice, FrozenHFSlice | None]:
    """Create a matched ``RowShuffle(Attn-Only)`` clone directly from an already-sliced
    ``FrozenHFSlice`` (avoiding reloading multi-GB checkpoints from disk).
    """
    rs_slice = copy.deepcopy(attn_slice)
    rs_slice._apply_row_shuffle(int(shuffle_seed))
    rs_slice.mode = "row_shuffle"
    rs_slice.shuffle_seed = int(shuffle_seed)
    for p in rs_slice.parameters():
        p.requires_grad_(False)
    rs_slice.eval()

    rs_mid4: FrozenHFSlice | None = None
    if mid4_local_bounds is not None:
        rs_mid4 = rs_slice.sub_slice(int(mid4_local_bounds[0]), int(mid4_local_bounds[1]))
    return rs_slice, rs_mid4


# ---------------------------------------------------------------------------
# Physics Tasks & Transfer Config Helpers
# ---------------------------------------------------------------------------

def _make_exp16b_task(task_key: str, *, dry: bool, for_train: bool) -> Any:
    if task_key == "c1a":
        return InContextLinearRegressionTask(d=8, noise_std=0.1)
    if task_key == "c2":
        return InContextLDSTask(d=6, rho=0.98)
    if task_key == "p2":
        if dry:
            return HaarLorenz63Task(aux_points=32, pool_size=0)
        if for_train:
            if "p2" not in _TASK_POOL_CACHE:
                _TASK_POOL_CACHE["p2"] = HaarLorenz63Task(pool_size=4096, pool_length=64)
            return _TASK_POOL_CACHE["p2"]
        return HaarLorenz63Task(pool_size=0)
    if task_key == "ks":
        if dry:
            return KuramotoSivashinskyPDETask(pool_size=0, n_burnin=20)
        if for_train:
            if "ks" not in _TASK_POOL_CACHE:
                _TASK_POOL_CACHE["ks"] = KuramotoSivashinskyPDETask(
                    pool_size=2048, pool_length=64, n_burnin=120, pool_seed=16201
                )
            return _TASK_POOL_CACHE["ks"]
        return KuramotoSivashinskyPDETask(pool_size=0, n_burnin=120)
    raise ValueError(f"Unknown Exp 16B task {task_key!r}; expected one of {PYTHIA_TASKS}")


def _task_lengths_16b(task_key: str, dry: bool) -> tuple[int, int, tuple[int, ...]]:
    if dry:
        return 4, 8, (4, 8)
    if task_key == "c2":
        return 8, 24, (16, 32, 64)
    if task_key == "ks":
        return 16, 16, (16, 32, 64)
    return 4, 16, (16, 32, 64)


def _make_train_cfg_16b(
    task_key: str,
    *,
    train_steps: int,
    dry: bool,
    save_ckpt_path: Path | None = None,
    batch_size: int = 64,
    lr: float = 1e-3,
    seed: int = 42,
) -> TrainConfig:
    min_l, max_l, eval_ls = _task_lengths_16b(task_key, dry=dry)
    total_steps = 6 if dry else int(train_steps)
    bs = 4 if dry else int(batch_size)
    ev_n = 8 if dry else 256
    ev_bs = 4 if dry else min(int(batch_size), 32)
    if task_key == "ks" and not dry:
        ev_n = 128
    wu = 2 if dry else max(1, total_steps // 10)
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
        loss_kind="mse",
        save_checkpoint_path=str(save_ckpt_path) if save_ckpt_path is not None else None,
        grad_accum_steps=1,
    )


def _extract_primary_mse(eval_out: dict[str, Any], eval_lengths: Sequence[int]) -> dict[str, Any]:
    """Extract per-length and headline MSE metrics from ``train_transfer`` output."""
    final_eval = eval_out.get("final_eval", {})
    by_len: dict[str, float] = {}
    by_len_sh: dict[str, float] = {}
    for L in eval_lengths:
        key_s = str(L)
        row = final_eval.get(key_s, final_eval.get(L))
        if isinstance(row, (int, float)):
            by_len[key_s] = float(row)
        elif isinstance(row, dict):
            if "mse" in row:
                by_len[key_s] = float(row["mse"])
            elif "loss" in row:
                by_len[key_s] = float(row["loss"])
            if "mse_second_half" in row:
                by_len_sh[key_s] = float(row["mse_second_half"])
        sh_val = final_eval.get(f"{key_s}_second_half")
        if isinstance(sh_val, (int, float)):
            by_len_sh[key_s] = float(sh_val)
    max_l = str(max(eval_lengths))
    min_l = str(min(eval_lengths))
    return {
        "mse_by_len": by_len,
        "mse_second_half_by_len": by_len_sh,
        "mse_id": by_len.get(min_l, float("nan")),
        "mse_ood": by_len.get(max_l, float("nan")),
        "mse_ood_second_half": by_len_sh.get(max_l, by_len.get(max_l, float("nan"))),
    }


def _train_eval_one_slice(
    backbone: nn.Module,
    task_key: str,
    *,
    device: torch.device,
    train_steps: int,
    batch_size: int,
    lr: float,
    dry: bool,
    seed: int,
    save_adapter_path: Path | None = None,
) -> dict[str, Any]:
    task_tr = _make_exp16b_task(task_key, dry=dry, for_train=True)
    task_ev = _make_exp16b_task(task_key, dry=dry, for_train=False)
    cfg = _make_train_cfg_16b(
        task_key,
        train_steps=train_steps,
        dry=dry,
        save_ckpt_path=save_adapter_path,
        batch_size=batch_size,
        lr=lr,
        seed=seed,
    )
    model = LinearTransferModel(
        backbone=backbone,
        input_dim=task_ev.input_dim,
        output_dim=task_ev.output_dim,
        stats_matcher=ScalarRMSMatcher(init_rms=1.0),
        init_seed=seed,
        loss_kind="mse",
        pre_readout_rmsnorm=True,
    ).to(device)
    try:
        res = train_transfer(
            model=model,
            task=task_tr,
            cfg=cfg,
            device=device,
            eval_task=task_ev,
            verbose=False,
        )
        summary = _extract_primary_mse(res, cfg.eval_lengths)
        summary["train_steps"] = int(cfg.total_steps)
        summary["eval_lengths"] = list(cfg.eval_lengths)
        summary["final_eval"] = res.get("final_eval", {})
        return summary
    finally:
        del model
        _cleanup_memory()


# ---------------------------------------------------------------------------
# Per-Checkpoint Evaluation
# ---------------------------------------------------------------------------

def eval_pythia_checkpoint(
    scale: str,
    step: str,
    *,
    out_dir: Path | str,
    device: torch.device | str = "cuda",
    compute_dtype: torch.dtype = torch.bfloat16,
    tasks: Sequence[str] = PYTHIA_TASKS,
    train_steps: int = 1200,
    batch_size: int = 64,
    lr: float = 1e-3,
    eval_row_shuffle: bool | None = None,
    row_shuffle_at_step0: bool = False,
    save_procrustes_adapters: bool = True,
    resume: bool = True,
    dry: bool = False,
    no_evict: bool = False,
    s3_sync_prefix: str | None = None,
    check_watchdog: Any = None,
) -> dict[str, Any]:
    """Evaluate a single ``(scale, step)`` Pythia checkpoint on 4 continuous physics tasks.

    Evaluates:
      - ``mid50`` frozen ``Attn-Only`` (primary depth-proportional slice)
      - ``mid4`` frozen ``Attn-Only`` (zero-copy depth-controlled 4-layer view)
      - ``mid50_row_shuffle`` matched null at ``step143000`` (and optionally ``step0``)

    Writes atomic JSON to ``{out_dir}/ckpts/{scale}_{step}.json`` and evicts HF
    cache afterwards unless ``no_evict=True``.
    """
    if scale not in PYTHIA_SCALES:
        raise ValueError(f"Unknown Pythia scale {scale!r}")
    spec = PYTHIA_SCALES[scale]
    out_root = Path(out_dir)
    ckpt_json_path = out_root / "ckpts" / f"{scale}_{step}.json"
    adapters_dir = out_root / "adapters"

    if resume and is_valid_json(ckpt_json_path):
        print(f"[Exp16B ckpt] skipping {scale}@{step} (resume)", flush=True)
        with open(ckpt_json_path, "r", encoding="utf-8") as f:
            return json.load(f)

    t0 = time.time()
    dev = torch.device(device)
    do_row_shuffle = (
        bool(eval_row_shuffle)
        if eval_row_shuffle is not None
        else (step == "step143000" or (row_shuffle_at_step0 and step == "step0"))
    )

    print(
        f"[Exp16B ckpt] loading {scale}@{step} (use_safetensors={spec['use_safetensors']}, "
        f"row_shuffle={do_row_shuffle}, dry={dry})",
        flush=True,
    )
    mid50_slice, mid4_slice = load_pythia_attn_slice(
        scale,
        step,
        mode="pretrained",
        compute_dtype=compute_dtype,
        device=dev,
        dry=dry,
    )

    same_mid50_mid4 = tuple(mid50_slice.layer_indices) == tuple(mid4_slice.layer_indices)
    variants: dict[str, dict[str, Any]] = {"mid50": {}, "mid4": {}}
    if do_row_shuffle:
        variants["mid50_row_shuffle"] = {}

    try:
        # 1. Primary mid50 Attn-Only
        for tk in tasks:
            seed = derive_seed(f"exp16b::{scale}::{step}::mid50::{tk}")
            save_path = (
                adapters_dir / f"{scale}_{step}_mid50_{tk}.pt"
                if (save_procrustes_adapters and tk in PROCRUSTES_TASKS)
                else None
            )
            variants["mid50"][tk] = _train_eval_one_slice(
                mid50_slice,
                tk,
                device=dev,
                train_steps=train_steps,
                batch_size=batch_size,
                lr=lr,
                dry=dry,
                seed=seed,
                save_adapter_path=save_path,
            )

        # 2. Depth-controlled mid4 Attn-Only (zero-copy view)
        if same_mid50_mid4:
            variants["mid4"] = copy.deepcopy(variants["mid50"])
        else:
            for tk in tasks:
                seed = derive_seed(f"exp16b::{scale}::{step}::mid4::{tk}")
                variants["mid4"][tk] = _train_eval_one_slice(
                    mid4_slice,
                    tk,
                    device=dev,
                    train_steps=train_steps,
                    batch_size=batch_size,
                    lr=lr,
                    dry=dry,
                    seed=seed,
                    save_adapter_path=None,
                )

        # 3. Matched RowShuffle(Attn-Only) null at step143000 (and optionally step0)
        if do_row_shuffle:
            rs_mid50, _ = make_row_shuffle_slice(
                mid50_slice,
                shuffle_seed=derive_seed(f"exp16b_rs::{scale}::{step}"),
            )
            try:
                for tk in tasks:
                    seed = derive_seed(f"exp16b::{scale}::{step}::mid50_rs::{tk}")
                    variants["mid50_row_shuffle"][tk] = _train_eval_one_slice(
                        rs_mid50,
                        tk,
                        device=dev,
                        train_steps=train_steps,
                        batch_size=batch_size,
                        lr=lr,
                        dry=dry,
                        seed=seed,
                        save_adapter_path=None,
                    )
            finally:
                del rs_mid50
                _cleanup_memory()
    finally:
        n_mid50_layers = len(mid50_slice.layers)
        n_mid4_layers = len(mid4_slice.layers)
        mid50_indices = list(mid50_slice.layer_indices)
        mid4_indices = list(mid4_slice.layer_indices)
        hidden_dim = int(mid50_slice.hidden_dim)
        del mid4_slice, mid50_slice
        _cleanup_memory()
        if not dry and not no_evict:
            free_gb = evict_hf_model_cache(spec["repo_id"])
            print(
                f"[Exp16B ckpt] evicted {spec['repo_id']} cache (free={free_gb:.1f} GB)",
                flush=True,
            )

    step_int = pythia_step_to_int(step)
    tokens_seen = pythia_step_to_tokens(step)
    payload: dict[str, Any] = {
        "scale": scale,
        "step": step,
        "step_int": step_int,
        "tokens_seen": tokens_seen,
        "repo_id": spec["repo_id"],
        "N_total": float(spec["N_total"]),
        "N_non_emb": float(spec["N_non_emb"]),
        "compute_flops_non_emb": float(6.0 * spec["N_non_emb"] * tokens_seen),
        "compute_flops_total": float(6.0 * spec["N_total"] * tokens_seen),
        "L": int(spec["L"]),
        "H": int(spec["H"]),
        "actual_hidden_dim": hidden_dim,
        "mid50_layer_indices": mid50_indices,
        "mid4_layer_indices": mid4_indices,
        "n_mid50_layers": n_mid50_layers,
        "n_mid4_layers": n_mid4_layers,
        "same_mid50_mid4": bool(same_mid50_mid4),
        "use_safetensors": bool(spec["use_safetensors"]),
        "tasks": list(tasks),
        "dry": bool(dry),
        "elapsed_sec": float(time.time() - t0),
        "variants": variants,
    }

    atomic_write_json(ckpt_json_path, payload)
    maybe_s3_sync(ckpt_json_path, s3_sync_prefix, f"ckpts/{scale}_{step}.json")
    return payload


# ---------------------------------------------------------------------------
# Cross-Scale Plato's Key Rigid Procrustes Matrix
# ---------------------------------------------------------------------------

def _load_or_train_adapter(
    backbone: nn.Module,
    task_key: str,
    adapter_path: Path,
    *,
    device: torch.device,
    train_steps: int,
    batch_size: int,
    lr: float,
    dry: bool,
    seed: int,
    calib_rms: float = 1.0,
) -> LinearTransferModel:
    """Load a saved ``LinearTransferModel`` adapter or train & save it if absent."""
    task_ev = _make_exp16b_task(task_key, dry=dry, for_train=False)
    if adapter_path.is_file():
        model = LinearTransferModel(
            backbone=backbone,
            input_dim=task_ev.input_dim,
            output_dim=task_ev.output_dim,
            stats_matcher=ScalarRMSMatcher(init_rms=calib_rms),
            init_seed=seed,
            loss_kind="mse",
            pre_readout_rmsnorm=True,
        )
        payload = torch.load(adapter_path, map_location="cpu", weights_only=False)
        model.load_trainable_state_dict(payload["trainable_state_dict"])
        return model.to(device).eval()

    _train_eval_one_slice(
        backbone,
        task_key,
        device=device,
        train_steps=train_steps,
        batch_size=batch_size,
        lr=lr,
        dry=dry,
        seed=seed,
        save_adapter_path=adapter_path,
    )
    model = LinearTransferModel(
        backbone=backbone,
        input_dim=task_ev.input_dim,
        output_dim=task_ev.output_dim,
        stats_matcher=ScalarRMSMatcher(init_rms=calib_rms),
        init_seed=seed,
        loss_kind="mse",
        pre_readout_rmsnorm=True,
    )
    payload = torch.load(adapter_path, map_location="cpu", weights_only=False)
    model.load_trainable_state_dict(payload["trainable_state_dict"])
    return model.to(device).eval()


def _load_qwen3_30b_anchor(
    *,
    device: torch.device,
    compute_dtype: torch.dtype,
    dry: bool,
) -> nn.Module:
    if dry:
        from transformers import GPTNeoXConfig, GPTNeoXModel

        torch.manual_seed(16303)
        cfg = GPTNeoXConfig(
            vocab_size=64,
            hidden_size=32,
            num_hidden_layers=4,
            num_attention_heads=4,
            intermediate_size=64,
            max_position_embeddings=128,
            rotary_pct=0.25,
            use_parallel_residual=True,
        )
        m = GPTNeoXModel(cfg).eval()
        sl = FrozenHFSlice.from_hf_model(
            m, start=0, end=3, compute_dtype=compute_dtype, zero_mlp=True
        )
        del m
        return sl.to(device).eval()

    lo, hi = tuple(QWEN3_30B_SPEC["slice_bounds"])
    return FrozenHFSlice.from_pretrained_selective(
        QWEN3_30B_SPEC["repo_id"],
        start=lo,
        end=hi,
        compute_dtype=compute_dtype,
        mode="pretrained",
        grad_checkpointing=False,
        device=device,
        zero_mlp=True,
    )


def _make_feynman_v2_anchor(
    *,
    device: torch.device,
    compute_dtype: torch.dtype,
    dry: bool,
) -> FeynmanV2Operator:
    if dry:
        op = build_feynman_v2_operator(
            d_model=128, n_layers=4, n_heads=8, head_dim=16, compute_dtype=compute_dtype, seed=42
        )
    else:
        op = build_feynman_v2_operator(
            d_model=256, n_layers=4, n_heads=8, head_dim=32, compute_dtype=compute_dtype, seed=42
        )
    return op.to(device).eval()


def run_pythia_procrustes_matrix(
    *,
    out_dir: Path | str,
    scales: Sequence[str] = PYTHIA_SCALE_ORDER,
    trajectory_scales: Sequence[str] = ("410m", "2.8b"),
    trajectory_steps: Sequence[str] = PYTHIA_DEFAULT_STEPS,
    anchors: Sequence[str] = ("feynman_v2", "qwen3_30b"),
    tasks: Sequence[str] = PROCRUSTES_TASKS,
    device: torch.device | str = "cuda",
    compute_dtype: torch.dtype = torch.bfloat16,
    train_steps: int = 1200,
    batch_size: int = 64,
    lr: float = 1e-3,
    n_perm: int = 10,
    resume: bool = True,
    dry: bool = False,
    no_evict: bool = False,
    s3_sync_prefix: str | None = None,
    check_watchdog: Any = None,
) -> dict[str, Any]:
    """Run Cross-Scale *Plato's Key* Rigid Procrustes stitching on ``{c1a, p2}``.

    Evaluates:
      1. All ``scales`` at ``step143000`` (``mid50`` Attn-Only) <-> each anchor
         in ``anchors`` (``feynman_v2`` and/or ``qwen3_30b``).
      2. Training-step Procrustes trajectory (``trajectory_steps``) for each scale
         in ``trajectory_scales`` (default ``410m``, ``2.8b``) <-> each anchor.

    Writes atomic per-checkpoint-anchor JSONs under ``{out_dir}/procrustes/`` and
    aggregates ``{out_dir}/procrustes/procrustes_matrix.json``.
    """
    out_root = Path(out_dir)
    proc_dir = out_root / "procrustes"
    proc_dir.mkdir(parents=True, exist_ok=True)
    adapters_dir = out_root / "adapters"
    adapters_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)

    valid_anchors = ("feynman_v2", "qwen3_30b")
    for a in anchors:
        if a not in valid_anchors:
            raise ValueError(f"Unknown anchor {a!r}; expected subset of {valid_anchors}")

    cal_len = 8 if dry else 16
    test_len = 16 if dry else 64
    n_cal = 8 if dry else 256
    n_test = 8 if dry else 256
    eff_n_perm = 3 if dry else int(n_perm)
    stitch_bs = 4 if dry else 32

    # Build deduplicated list of (scale, step) checkpoints to stitch
    ckpt_targets: list[tuple[str, str]] = []
    seen_targets: set[tuple[str, str]] = set()
    for sc in scales:
        key = (sc, "step143000")
        if key not in seen_targets:
            seen_targets.add(key)
            ckpt_targets.append(key)
    for sc in trajectory_scales:
        if sc not in PYTHIA_SCALES:
            raise ValueError(f"Unknown trajectory scale {sc!r}")
        for st in trajectory_steps:
            key = (sc, st)
            if key not in seen_targets:
                seen_targets.add(key)
                ckpt_targets.append(key)

    # Check if all pair JSONs already exist under resume before loading heavy anchors
    pending_targets: list[tuple[str, str]] = []
    for sc, st in ckpt_targets:
        for anc in anchors:
            pair_path = proc_dir / f"pythia_{sc}_{st}_vs_{anc}.json"
            if not (resume and is_valid_json(pair_path)):
                pending_targets.append((sc, st))
                break

    anchor_backbones: dict[str, nn.Module] = {}
    anchor_splits: dict[str, int] = {}
    pairs_out: dict[str, Any] = {}

    try:
        if pending_targets:
            if "feynman_v2" in anchors:
                feyn = _make_feynman_v2_anchor(device=dev, compute_dtype=compute_dtype, dry=dry)
                anchor_backbones["feynman_v2"] = feyn
                anchor_splits["feynman_v2"] = len(feyn.layers) // 2
            if "qwen3_30b" in anchors:
                q30 = _load_qwen3_30b_anchor(device=dev, compute_dtype=compute_dtype, dry=dry)
                anchor_backbones["qwen3_30b"] = q30
                anchor_splits["qwen3_30b"] = len(q30.layers) // 2

            # Ensure anchor adapters exist
            for anc_name, anc_bb in anchor_backbones.items():
                for tk in tasks:
                    anc_ad_path = adapters_dir / f"anchor_{anc_name}_{tk}.pt"
                    if not anc_ad_path.is_file():
                        _train_eval_one_slice(
                            anc_bb,
                            tk,
                            device=dev,
                            train_steps=train_steps,
                            batch_size=batch_size,
                            lr=lr,
                            dry=dry,
                            seed=derive_seed(f"exp16b_anchor::{anc_name}::{tk}"),
                            save_adapter_path=anc_ad_path,
                        )

        for sc, st in ckpt_targets:
            if check_watchdog is not None:
                check_watchdog(f"procrustes:{sc}@{st}")
            needed_anchors = [
                anc
                for anc in anchors
                if not (resume and is_valid_json(proc_dir / f"pythia_{sc}_{st}_vs_{anc}.json"))
            ]
            if not needed_anchors:
                for anc in anchors:
                    pair_key = f"pythia_{sc}_{st}_vs_{anc}"
                    with open(proc_dir / f"{pair_key}.json", "r", encoding="utf-8") as f:
                        pairs_out[pair_key] = json.load(f)
                continue

            # Load Pythia checkpoint once for all needed anchors
            mid50_slice, _ = load_pythia_attn_slice(
                sc,
                st,
                mode="pretrained",
                compute_dtype=compute_dtype,
                device=dev,
                dry=dry,
            )
            sp_pythia = len(mid50_slice.layers) // 2
            try:
                for anc in anchors:
                    pair_key = f"pythia_{sc}_{st}_vs_{anc}"
                    pair_path = proc_dir / f"{pair_key}.json"
                    if resume and is_valid_json(pair_path):
                        with open(pair_path, "r", encoding="utf-8") as f:
                            pairs_out[pair_key] = json.load(f)
                        continue

                    anc_bb = anchor_backbones[anc]
                    sp_anc = anchor_splits[anc]
                    task_results: dict[str, Any] = {}
                    for tk in tasks:
                        task_ev = _make_exp16b_task(tk, dry=dry, for_train=False)
                        m_pythia = _load_or_train_adapter(
                            mid50_slice,
                            tk,
                            adapters_dir / f"{sc}_{st}_mid50_{tk}.pt",
                            device=dev,
                            train_steps=train_steps,
                            batch_size=batch_size,
                            lr=lr,
                            dry=dry,
                            seed=derive_seed(f"exp16b::{sc}::{st}::mid50::{tk}"),
                        )
                        m_anc = _load_or_train_adapter(
                            anc_bb,
                            tk,
                            adapters_dir / f"anchor_{anc}_{tk}.pt",
                            device=dev,
                            train_steps=train_steps,
                            batch_size=batch_size,
                            lr=lr,
                            dry=dry,
                            seed=derive_seed(f"exp16b_anchor::{anc}::{tk}"),
                        )
                        try:
                            print(
                                f"[Exp16B procrustes] pythia-{sc}@{st}(s={sp_pythia}) <-> "
                                f"{anc}(s={sp_anc}) [{tk}]",
                                flush=True,
                            )
                            task_results[tk] = evaluate_procrustes_vs_ridge_stitch(
                                model_a=m_pythia,
                                model_b=m_anc,
                                task=task_ev,
                                split_a=sp_pythia,
                                split_b=sp_anc,
                                cal_length=cal_len,
                                test_length=test_len,
                                n_cal=n_cal,
                                n_test=n_test,
                                n_perm=eff_n_perm,
                                device=dev,
                                batch_size=stitch_bs,
                                trivial_metric=1.0,
                                perm_seed=derive_seed(f"exp16b_perm::{pair_key}::{tk}"),
                            )
                        finally:
                            del m_pythia, m_anc
                            _cleanup_memory()

                    pair_payload = {
                        "pair_key": pair_key,
                        "scale": sc,
                        "step": st,
                        "step_int": pythia_step_to_int(st),
                        "tokens_seen": pythia_step_to_tokens(st),
                        "N_non_emb": float(PYTHIA_SCALES[sc]["N_non_emb"]),
                        "N_total": float(PYTHIA_SCALES[sc]["N_total"]),
                        "anchor": anc,
                        "split_pythia": sp_pythia,
                        "split_anchor": sp_anc,
                        "cal_length": cal_len,
                        "test_length": test_len,
                        "n_cal": n_cal,
                        "n_test": n_test,
                        "n_perm": eff_n_perm,
                        "tasks": task_results,
                    }
                    atomic_write_json(pair_path, pair_payload)
                    maybe_s3_sync(pair_path, s3_sync_prefix, f"procrustes/{pair_key}.json")
                    pairs_out[pair_key] = pair_payload
            finally:
                del mid50_slice
                _cleanup_memory()
                if not dry and not no_evict:
                    evict_hf_model_cache(PYTHIA_SCALES[sc]["repo_id"])
    finally:
        for k in list(anchor_backbones.keys()):
            del anchor_backbones[k]
        _cleanup_memory()
        if not dry and not no_evict and "qwen3_30b" in anchors and pending_targets:
            evict_hf_model_cache(QWEN3_30B_SPEC["repo_id"])

    matrix_payload = {
        "scales": list(scales),
        "trajectory_scales": list(trajectory_scales),
        "trajectory_steps": list(trajectory_steps),
        "anchors": list(anchors),
        "tasks": list(tasks),
        "n_perm": eff_n_perm,
        "pairs": pairs_out,
    }
    matrix_path = proc_dir / "procrustes_matrix.json"
    atomic_write_json(matrix_path, matrix_payload)
    maybe_s3_sync(matrix_path, s3_sync_prefix, "procrustes/procrustes_matrix.json")
    return matrix_payload


# ---------------------------------------------------------------------------
# Fp64 Chinchilla Power-Law Fitter
# ---------------------------------------------------------------------------

def _huber_cost(r: np.ndarray, delta: float) -> float:
    abs_r = np.abs(r)
    quad = abs_r <= delta
    loss = np.where(quad, 0.5 * r * r, delta * (abs_r - 0.5 * delta))
    return float(np.sum(loss))


def _chinchilla_res_and_jac(
    theta: np.ndarray,
    log_n: np.ndarray,
    log_d: np.ndarray,
    log_y: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Residuals and exact analytic Jacobian in fp64 for log-space Chinchilla law.

    ``theta = [log_A, log_B_norm, alpha, log_C_norm, beta]``
    ``y_hat = exp(log_A) + exp(log_B_norm - alpha * log_n) + exp(log_C_norm - beta * log_d)``
    ``r = log(y_hat) - log_y``
    """
    log_a, log_b, alpha, log_c, beta = theta
    t_a = np.exp(log_a)
    t_b = np.exp(log_b - alpha * log_n)
    t_c = np.exp(log_c - beta * log_d)
    y_hat = t_a + t_b + t_c
    inv_y = 1.0 / np.maximum(y_hat, 1e-300)

    r = np.log(np.maximum(y_hat, 1e-300)) - log_y
    jac = np.empty((log_n.shape[0], 5), dtype=np.float64)
    jac[:, 0] = t_a * inv_y
    jac[:, 1] = t_b * inv_y
    jac[:, 2] = -log_n * t_b * inv_y
    jac[:, 3] = t_c * inv_y
    jac[:, 4] = -log_d * t_c * inv_y
    return r, jac


def _numpy_huber_lm(
    x0: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    log_n: np.ndarray,
    log_d: np.ndarray,
    log_y: np.ndarray,
    delta: float = 0.1,
    max_iter: int = 400,
) -> tuple[np.ndarray, float, bool]:
    """Pure-numpy fp64 Huber-IRLS Levenberg-Marquardt fallback (used if scipy absent)."""
    x = np.clip(x0.astype(np.float64, copy=True), lb, ub)
    r, J = _chinchilla_res_and_jac(x, log_n, log_d, log_y)
    cost = _huber_cost(r, delta)
    lam = 1e-3
    converged = False

    for _ in range(max_iter):
        abs_r = np.abs(r)
        w = np.where(abs_r <= delta, 1.0, delta / np.maximum(abs_r, 1e-30))
        Jw = J * w[:, None]
        H = J.T @ Jw
        g = Jw.T @ r
        if float(np.linalg.norm(g, ord=np.inf)) < 1e-10:
            converged = True
            break

        diag_H = np.maximum(np.diag(H), 1e-8)
        accepted = False
        for _ in range(12):
            A_mat = H + lam * np.diag(diag_H)
            try:
                step = -np.linalg.solve(A_mat, g)
            except np.linalg.LinAlgError:
                lam *= 10.0
                continue
            x_new = np.clip(x + step, lb, ub)
            r_new, J_new = _chinchilla_res_and_jac(x_new, log_n, log_d, log_y)
            cost_new = _huber_cost(r_new, delta)
            if cost_new < cost:
                rel_impr = (cost - cost_new) / max(cost, 1e-12)
                step_norm = float(np.linalg.norm(x_new - x))
                x, r, J, cost = x_new, r_new, J_new, cost_new
                lam = max(lam * 0.3, 1e-12)
                accepted = True
                if rel_impr < 1e-12 and step_norm < 1e-9:
                    converged = True
                break
            lam *= 5.0
        if converged or not accepted:
            if not accepted and float(np.linalg.norm(g, ord=np.inf)) < 1e-6:
                converged = True
            break

    return x, cost, converged


def fit_chinchilla_power_law(
    N_vals: Sequence[float] | np.ndarray,
    D_vals: Sequence[float] | np.ndarray,
    mse_vals: Sequence[float] | np.ndarray,
    *,
    huber_delta: float = 0.1,
) -> dict[str, Any]:
    """Fit ``MSE(N, D) = A + B * N^(-alpha) + C_tok * D^(-beta)`` in fp64 log-space.

    Uses ``scipy.optimize.least_squares(..., loss="huber", f_scale=huber_delta)``
    with exact analytic Jacobian and multi-start initialization (falling back to
    an exact pure-numpy fp64 Huber-IRLS Levenberg-Marquardt solver if scipy is
    not installed).

    Also computes the iso-compute ``C = 6 * N * D`` log-log power-law slope and
    theoretical Chinchilla compute-optimal exponents.
    """
    N_arr = np.asarray(N_vals, dtype=np.float64)
    D_arr = np.asarray(D_vals, dtype=np.float64)
    y_arr = np.asarray(mse_vals, dtype=np.float64)

    mask = np.isfinite(N_arr) & np.isfinite(D_arr) & np.isfinite(y_arr) & (N_arr > 0) & (D_arr > 0) & (y_arr > 0)
    N_arr = N_arr[mask]
    D_arr = D_arr[mask]
    y_arr = y_arr[mask]
    n_pts = int(N_arr.shape[0])

    if n_pts < 2:
        return {
            "status": "insufficient_points",
            "n_points": n_pts,
            "converged": False,
        }

    # Iso-compute C = 6 * N * D log-log slope: log(MSE) = c0 - slope * log(C)
    log_c = np.log(6.0 * N_arr * D_arr)
    log_y = np.log(y_arr)
    c_var = float(np.var(log_c))
    if c_var > 1e-24:
        slope_raw, intercept = np.polyfit(log_c, log_y, 1)
        y_c_pred = intercept + slope_raw * log_c
        ss_res_c = float(np.sum((log_y - y_c_pred) ** 2))
        ss_tot_c = float(np.sum((log_y - np.mean(log_y)) ** 2))
        r2_iso = float(1.0 - ss_res_c / ss_tot_c) if ss_tot_c > 0 else 0.0
        iso_compute = {
            "iso_compute_slope": float(-slope_raw),  # positive exponent gamma_C in MSE ~ C^(-gamma_C)
            "iso_compute_log_slope": float(slope_raw),
            "iso_compute_intercept": float(intercept),
            "iso_compute_r2_log": r2_iso,
        }
    else:
        iso_compute = {
            "iso_compute_slope": float("nan"),
            "iso_compute_log_slope": float("nan"),
            "iso_compute_intercept": float("nan"),
            "iso_compute_r2_log": float("nan"),
        }

    n_unique_N = int(np.unique(N_arr).shape[0])
    n_unique_D = int(np.unique(D_arr).shape[0])
    if n_pts < 5 or n_unique_N < 2 or n_unique_D < 2:
        return {
            "status": "insufficient_degrees_of_freedom",
            "n_points": n_pts,
            "n_unique_N": n_unique_N,
            "n_unique_D": n_unique_D,
            "converged": False,
            **iso_compute,
        }

    # Normalize N and D by geometric mean for optimal Jacobian conditioning
    n0 = float(np.exp(np.mean(np.log(N_arr))))
    d0 = float(np.exp(np.mean(np.log(D_arr))))
    log_n = np.log(N_arr / n0)
    log_d = np.log(D_arr / d0)

    y_min = float(np.min(y_arr))
    y_med = float(np.median(y_arr))
    y_max = float(np.max(y_arr))

    lb = np.array([math.log(max(y_min * 1e-6, 1e-12)), -40.0, 1e-4, -40.0, 1e-4], dtype=np.float64)
    ub = np.array([math.log(max(y_max * 2.0, 1e-3)), 40.0, 5.0, 40.0, 5.0], dtype=np.float64)

    try:
        from scipy.optimize import least_squares as _scipy_least_squares

        has_scipy = True
    except ImportError:
        _scipy_least_squares = None
        has_scipy = False

    best_x: np.ndarray | None = None
    best_cost = float("inf")
    best_conv = False

    init_a_fracs = (0.2, 0.5, 0.8)
    init_exps = ((0.35, 0.28), (0.2, 0.2), (0.5, 0.5), (0.15, 0.4), (0.6, 0.15))

    def _res_only(th: np.ndarray) -> np.ndarray:
        r, _ = _chinchilla_res_and_jac(th, log_n, log_d, log_y)
        return r

    def _jac_only(th: np.ndarray) -> np.ndarray:
        _, j = _chinchilla_res_and_jac(th, log_n, log_d, log_y)
        return j

    for a_frac in init_a_fracs:
        a0 = max(y_min * a_frac, 1e-9)
        rem = max(y_med - a0, y_min * 0.25, 1e-9)
        for alpha0, beta0 in init_exps:
            x0 = np.array(
                [math.log(a0), math.log(0.5 * rem), alpha0, math.log(0.5 * rem), beta0],
                dtype=np.float64,
            )
            x0 = np.clip(x0, lb + 1e-6, ub - 1e-6)
            if has_scipy and _scipy_least_squares is not None:
                res = _scipy_least_squares(
                    _res_only,
                    x0,
                    jac=_jac_only,
                    bounds=(lb, ub),
                    loss="huber",
                    f_scale=float(huber_delta),
                    ftol=1e-12,
                    xtol=1e-12,
                    gtol=1e-12,
                    max_nfev=2000,
                )
                cand_x = res.x.astype(np.float64)
                cand_r = _res_only(cand_x)
                cand_cost = _huber_cost(cand_r, huber_delta)
                cand_conv = bool(res.success)
            else:
                cand_x, cand_cost, cand_conv = _numpy_huber_lm(
                    x0, lb, ub, log_n, log_d, log_y, delta=float(huber_delta)
                )
            if cand_cost < best_cost:
                best_cost = cand_cost
                best_x = cand_x
                best_conv = cand_conv

    assert best_x is not None
    log_a, log_b_norm, alpha, log_c_norm, beta = [float(v) for v in best_x]
    A = float(math.exp(log_a))
    # Map normalized amplitudes back to raw (N, D) coordinates:
    # B_norm * (N / n0)^(-alpha) = (B_norm * n0^alpha) * N^(-alpha)
    log_B_raw = log_b_norm + alpha * math.log(n0)
    log_C_raw = log_c_norm + beta * math.log(d0)
    B_raw = float(math.exp(min(log_B_raw, 700.0)))
    C_raw = float(math.exp(min(log_C_raw, 700.0)))

    y_pred = A + np.exp(log_b_norm - alpha * log_n) + np.exp(log_c_norm - beta * log_d)
    log_pred = np.log(np.maximum(y_pred, 1e-300))

    ss_res_log = float(np.sum((log_y - log_pred) ** 2))
    ss_tot_log = float(np.sum((log_y - np.mean(log_y)) ** 2))
    r2_log = float(1.0 - ss_res_log / ss_tot_log) if ss_tot_log > 0 else 0.0
    rmse_log = float(math.sqrt(ss_res_log / n_pts))

    ss_res_lin = float(np.sum((y_arr - y_pred) ** 2))
    ss_tot_lin = float(np.sum((y_arr - np.mean(y_arr)) ** 2))
    r2_lin = float(1.0 - ss_res_lin / ss_tot_lin) if ss_tot_lin > 0 else 0.0

    chinchilla_opt_gamma = float((alpha * beta) / max(alpha + beta, 1e-12))
    chinchilla_n_exp = float(beta / max(alpha + beta, 1e-12))
    chinchilla_d_exp = float(alpha / max(alpha + beta, 1e-12))

    return {
        "status": "ok",
        "backend": "scipy_least_squares" if has_scipy else "numpy_huber_lm",
        "converged": best_conv,
        "n_points": n_pts,
        "n_unique_N": n_unique_N,
        "n_unique_D": n_unique_D,
        "A": A,
        "B": B_raw,
        "log_B": log_B_raw,
        "alpha": alpha,
        "C_tok": C_raw,
        "log_C_tok": log_C_raw,
        "beta": beta,
        "huber_cost": best_cost,
        "r2_log": r2_log,
        "r2_linear": r2_lin,
        "rmse_log": rmse_log,
        "chinchilla_opt_compute_exp": chinchilla_opt_gamma,
        "chinchilla_opt_N_exp": chinchilla_n_exp,
        "chinchilla_opt_D_exp": chinchilla_d_exp,
        **iso_compute,
    }


def fit_pythia_scaling_laws(
    ckpts_or_dir: Path | str | Sequence[dict[str, Any]],
    *,
    out_path: Path | str | None = None,
    variants: Sequence[str] = ("mid50", "mid4"),
    tasks: Sequence[str] = PYTHIA_TASKS,
    metric_key: str = "mse_ood",
    huber_delta: float = 0.1,
    s3_sync_prefix: str | None = None,
) -> dict[str, Any]:
    """Fit Chinchilla power laws across all collected Pythia checkpoint JSONs.

    Reports fits for BOTH ``N_non_emb`` and ``N_total``, for every ``(variant, task)``
    pair plus a pooled geometric-mean task aggregate (``mean_geo_mse``).
    """
    records: list[dict[str, Any]] = []
    if isinstance(ckpts_or_dir, (str, Path)):
        root = Path(ckpts_or_dir)
        ckpts_dir = root / "ckpts" if (root / "ckpts").is_dir() else root
        if ckpts_dir.is_dir():
            for p in sorted(ckpts_dir.glob("*.json")):
                if is_valid_json(p):
                    with open(p, "r", encoding="utf-8") as f:
                        records.append(json.load(f))
    else:
        records = list(ckpts_or_dir)

    fits: dict[str, Any] = {}
    for var in variants:
        fits[var] = {}
        for tk in tasks:
            n_non_emb_list: list[float] = []
            n_total_list: list[float] = []
            d_list: list[float] = []
            y_list: list[float] = []
            step0_vals: dict[str, float] = {}
            rs_vals: dict[str, float] = {}

            for rec in records:
                var_map = rec.get("variants", {}).get(var, {})
                tk_res = var_map.get(tk)
                if not isinstance(tk_res, dict):
                    continue
                val = tk_res.get(metric_key)
                if val is None or not math.isfinite(float(val)) or float(val) <= 0.0:
                    continue
                tokens = float(rec.get("tokens_seen", 0.0))
                sc = str(rec.get("scale", ""))
                if tokens <= 0.0:
                    step0_vals[sc] = float(val)
                    continue
                n_non_emb_list.append(float(rec["N_non_emb"]))
                n_total_list.append(float(rec["N_total"]))
                d_list.append(tokens)
                y_list.append(float(val))

                # Also collect step143000 row-shuffle baseline if present
                if rec.get("step") == "step143000" and var == "mid50":
                    rs_tk = rec.get("variants", {}).get("mid50_row_shuffle", {}).get(tk)
                    if isinstance(rs_tk, dict) and metric_key in rs_tk:
                        rs_vals[sc] = float(rs_tk[metric_key])

            fits[var][tk] = {
                "N_non_emb": fit_chinchilla_power_law(
                    n_non_emb_list, d_list, y_list, huber_delta=huber_delta
                ),
                "N_total": fit_chinchilla_power_law(
                    n_total_list, d_list, y_list, huber_delta=huber_delta
                ),
                "step0_baselines": step0_vals,
                "step143000_row_shuffle": rs_vals,
            }

        # Aggregate geometric-mean MSE across all tasks present in each checkpoint
        agg_n_non_emb: list[float] = []
        agg_n_total: list[float] = []
        agg_d: list[float] = []
        agg_y: list[float] = []
        for rec in records:
            tokens = float(rec.get("tokens_seen", 0.0))
            if tokens <= 0.0:
                continue
            var_map = rec.get("variants", {}).get(var, {})
            vals = [
                float(var_map[tk][metric_key])
                for tk in tasks
                if isinstance(var_map.get(tk), dict)
                and var_map[tk].get(metric_key) is not None
                and math.isfinite(float(var_map[tk][metric_key]))
                and float(var_map[tk][metric_key]) > 0.0
            ]
            if len(vals) == len(tasks) and vals:
                agg_n_non_emb.append(float(rec["N_non_emb"]))
                agg_n_total.append(float(rec["N_total"]))
                agg_d.append(tokens)
                agg_y.append(float(math.exp(sum(math.log(v) for v in vals) / len(vals))))

        fits[var]["_geo_mean_all_tasks"] = {
            "N_non_emb": fit_chinchilla_power_law(
                agg_n_non_emb, agg_d, agg_y, huber_delta=huber_delta
            ),
            "N_total": fit_chinchilla_power_law(
                agg_n_total, agg_d, agg_y, huber_delta=huber_delta
            ),
        }

    payload = {
        "n_checkpoints_loaded": len(records),
        "metric_key": metric_key,
        "huber_delta": float(huber_delta),
        "variants": list(variants),
        "tasks": list(tasks),
        "fits": fits,
    }

    if out_path is not None:
        atomic_write_json(out_path, payload)
        maybe_s3_sync(out_path, s3_sync_prefix, Path(out_path).name)
    return payload
