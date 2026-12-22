"""Experiment 8 Master Runner: English Rosetta Stone Teleportation, Cross-World Triangle, & SVD Tomography.

Modular, phase-resumable, disk-bounded (<35 GB peak disk) & VRAM-bounded (<=16 GB peak VRAM) runner:
  - ``8a_rosetta``             : Sequential English activation extraction (320 natural + 160 repeated
                                 WikiText passages, pretrained + RowShuffle), top-512 English PCA basis,
                                 adapter training (Unconstrained ``LinearTransferModel`` +
                                 ``MeanAnchoredEnglishPCAModel`` rank=512), English Rosetta Stone
                                 teleportation across 4 pairs (``llama_8b <-> qwen_7b``,
                                 ``qwen_7b <-> mistral_7b``, ``qwen_7b <-> mamba_7b``,
                                 ``qwen_7b -> olmo2_3b vs olmo2_21b``) with all 6 controls & causal
                                 head knockout inside untrained target B, plus SVD tomography on
                                 ``S_mid^Eng`` for ``llama_8b <-> qwen_7b`` (C1a, P2).
  - ``8b_triangle_tomography`` : Reuses Phase 8a ``qwen_7b`` & ``mamba_7b`` (pre) adapters, trains
                                 Mamba ``rs``/``rand`` strictly 1 copy in VRAM at a time + ProtGPT2 &
                                 GPT-2-large (with ``pre_readout_rmsnorm=True`` & corpus-calibrated
                                 ``InputStatsMatcher``), evaluates the 3 Cross-World Triangle edges
                                 (Edge 1 ``Mamba<->Qwen``, Edge 2a ``ProtGPT2<->GPT2-large``,
                                 Edge 2b ``ProtGPT2<->Qwen``, Edge 3 ``ProtGPT2<->Mamba`` double
                                 crossing), and runs analytical SVD + sufficient-statistics tomography.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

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
from studies.borrowed_geometry.lib.backbones import (
    CALIBRATION_TEXTS,
    FrozenHFSlice,
    InputStatsMatcher,
    ScalarRMSMatcher,
    calibrate_layer_stats,
    evict_hf_model_cache,
)
from studies.borrowed_geometry.lib.exp7_mechanisms import run_mamba_qwen_split_sweep
from studies.borrowed_geometry.lib.exp8_rosetta import (
    MeanAnchoredEnglishPCAModel,
    align_passages_across_tokenizers,
    compute_english_pca_basis,
    compute_english_subspace_overlap,
    evaluate_rosetta_modes_and_controls,
    extract_prefix_english_states,
    fit_rosetta_ridge_cv,
    fit_word_permuted_rosetta_ridge,
    gather_aligned_states,
    load_rosetta_passages,
    make_repeated_passages,
)
from studies.borrowed_geometry.lib.exp8_tomography import (
    compute_sufficient_statistics_targets,
    evaluate_truncated_svd_stitch_curve,
    run_sufficient_stats_tomography,
)
from studies.borrowed_geometry.lib.geometry import (
    _run_model_capture_layer_steps,
    evaluate_zero_shot_stitch,
    fit_closed_form_ridge_stitch,
)
from studies.borrowed_geometry.lib.mechanistic import probe_english_heads_streamed
from studies.borrowed_geometry.lib.physics_tasks import HaarLorenz63Task
from studies.borrowed_geometry.lib.tasks import (
    InContextBilinearRegressionTask,
    InContextLDSTask,
    InContextLinearRegressionTask,
    RealRotatedTabularTask,
    TaskBatch,
    derive_seed,
    load_california_housing_splits,
    preprocess_tabular_splits,
)
from studies.borrowed_geometry.lib.transfer import (
    LinearTransferModel,
    TrainConfig,
    train_transfer,
)
from studies.borrowed_geometry.run_exp1 import DTYPE_MAP, _atomic_write_json
from studies.borrowed_geometry.run_exp4 import _build_synthetic_model_dir
from studies.borrowed_geometry.run_exp6 import _build_synthetic_arch_dir

ALL_PHASES: tuple[str, ...] = ("8a_rosetta", "8b_triangle_tomography")


# ---------------------------------------------------------------------------
# Model Roster Specifications
# ---------------------------------------------------------------------------

ROSETTA_MODEL_SPECS: dict[str, dict[str, Any]] = {
    "llama_8b": {
        "tag": "llama_8b",
        "repo_id": "NousResearch/Meta-Llama-3.1-8B",
        "revision": None,
        "arch": "llama",
        "slice_bounds": (12, 17),
        "dry_slice_bounds": (1, 6),
        "split": 3,
        "calib_rms": 0.102,
        "is_ssm": False,
        "extract_rs": True,
        "extract_repeated_rs": True,
        "train_tasks": ("c1a", "l4b", "p2", "real_cal"),
        "train_eng_pca": True,
        "probe_candidates": (
            "studies/borrowed_geometry/results/exp6_full/probes/llama_8b_english_probe.json",
            "studies/borrowed_geometry/results/exp5_full/probes/llama_8b_english_probe.json",
            "studies/borrowed_geometry/results/exp2_full/probes/llama_8b_english_probe.json",
        ),
    },
    "qwen_7b": {
        "tag": "qwen_7b",
        "repo_id": "Qwen/Qwen2.5-7B",
        "revision": None,
        "arch": "qwen2",
        "slice_bounds": (10, 15),
        "dry_slice_bounds": (1, 6),
        "split": 4,
        "calib_rms": 1.212,
        "is_ssm": False,
        "extract_rs": True,
        "extract_repeated_rs": True,
        "train_tasks": ("c1a", "l4b", "p2", "real_cal"),
        "train_eng_pca": True,
        "probe_candidates": (
            "studies/borrowed_geometry/results/exp5_full/probes/qwen_7b_english_probe.json",
            "studies/borrowed_geometry/results/exp6_full/probes/qwen_7b_english_probe.json",
        ),
    },
    "mistral_7b": {
        "tag": "mistral_7b",
        "repo_id": "mistralai/Mistral-7B-v0.1",
        "revision": None,
        "arch": "mistral",
        "slice_bounds": (15, 20),
        "dry_slice_bounds": (1, 6),
        "split": 3,
        "calib_rms": 0.048,
        "is_ssm": False,
        "extract_rs": True,
        "extract_repeated_rs": False,
        "train_tasks": ("c1a", "l4b", "p2"),
        "train_eng_pca": False,
        "probe_candidates": (
            "studies/borrowed_geometry/results/exp5_full/probes/mistral_7b_english_probe.json",
            "studies/borrowed_geometry/results/exp6_full/probes/mistral_7b_english_probe.json",
            "studies/borrowed_geometry/results/exp2_full/probes/mistral_7b_english_probe.json",
        ),
    },
    "mamba_7b": {
        "tag": "mamba_7b",
        "repo_id": "tiiuae/falcon-mamba-7b",
        "revision": None,
        "arch": "falcon_mamba",
        "slice_bounds": (24, 31),
        "dry_slice_bounds": (1, 8),
        "split": 4,
        "calib_rms": 1.0,
        "is_ssm": True,
        "extract_rs": True,
        "extract_repeated_rs": False,
        "train_tasks": ("c1a", "p2"),
        "train_eng_pca": False,
        "probe_candidates": (),
    },
    "olmo2_3b": {
        "tag": "olmo2_3b",
        "repo_id": "allenai/OLMo-2-1124-7B",
        "revision": "stage1-step600-tokens3B",
        "arch": "olmo2",
        "slice_bounds": (6, 11),
        "dry_slice_bounds": (1, 6),
        "split": 3,
        "calib_rms": 1.0,
        "is_ssm": False,
        "extract_rs": False,
        "extract_repeated_rs": False,
        "train_tasks": (),
        "train_eng_pca": False,
        "probe_candidates": (
            "studies/borrowed_geometry/results/exp6_full/probes/olmo2_stage1-step600-tokens3B_english_probe.json",
        ),
    },
    "olmo2_21b": {
        "tag": "olmo2_21b",
        "repo_id": "allenai/OLMo-2-1124-7B",
        "revision": "stage1-step5000-tokens21B",
        "arch": "olmo2",
        "slice_bounds": (6, 11),
        "dry_slice_bounds": (1, 6),
        "split": 3,
        "calib_rms": 1.0,
        "is_ssm": False,
        "extract_rs": True,
        "extract_repeated_rs": False,
        "train_tasks": (),
        "train_eng_pca": False,
        "probe_candidates": (
            "studies/borrowed_geometry/results/exp6_full/probes/olmo2_stage1-step5000-tokens21B_english_probe.json",
        ),
    },
}

GPT2_TRIANGLE_SPECS: dict[str, dict[str, Any]] = {
    "protgpt2": {
        "tag": "protgpt2",
        "repo_id": "nferruz/ProtGPT2",
        "arch": "gpt2",
        "slice_bounds": (14, 19),
        "dry_slice_bounds": (1, 6),
        "corpus": "protein",
        "pre_readout_rmsnorm": True,
    },
    "gpt2_large": {
        "tag": "gpt2_large",
        "repo_id": "openai-community/gpt2-large",
        "arch": "gpt2",
        "slice_bounds": (14, 19),
        "dry_slice_bounds": (1, 6),
        "corpus": "english",
        "pre_readout_rmsnorm": True,
    },
}


# ---------------------------------------------------------------------------
# Watchdog & Hygiene Helpers
# ---------------------------------------------------------------------------

class _WatchdogExceeded(RuntimeError):
    """Raised when wall-clock runtime exceeds ``--max-minutes``."""


def _check_watchdog(t_start: float, max_minutes: float, stage: str) -> None:
    if max_minutes <= 0:
        return
    elapsed_min = (time.time() - t_start) / 60.0
    if elapsed_min >= max_minutes:
        raise _WatchdogExceeded(
            f"Watchdog limit {max_minutes:.1f} min reached at stage {stage!r} ({elapsed_min:.2f} min elapsed)"
        )


def _is_valid_json(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return isinstance(data, dict) and len(data) > 0
    except Exception:
        return False


def _cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _maybe_evict(repo_id: str, tag: str, dry: bool, no_evict: bool) -> None:
    if not dry and not no_evict:
        free_gb = evict_hf_model_cache(repo_id)
        print(f"[Exp8 Cache:{tag}] evicted {repo_id} -> {free_gb:.1f} GB free", flush=True)


def _strip_tensors_for_json(obj: Any) -> Any:
    if isinstance(obj, Tensor):
        return obj.detach().cpu().tolist()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {str(k): _strip_tensors_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_strip_tensors_for_json(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj


# ---------------------------------------------------------------------------
# Synthetic Fast Tokenizer & Model Directory Registry (for --dryrun-synthetic)
# ---------------------------------------------------------------------------

class _SyntheticFastTokenizer:
    """Fast tokenizer mock supporting distinct subword chunking + offset mapping."""

    def __init__(
        self,
        chunk_size: int = 3,
        n_bos: int = 1,
        add_eos: bool = True,
        attach_leading_space: bool = False,
        vocab_size: int = 128,
    ):
        self.chunk_size = int(chunk_size)
        self.n_bos = int(n_bos)
        self.add_eos = bool(add_eos)
        self.attach_leading_space = bool(attach_leading_space)
        self.vocab_size = int(vocab_size)
        self.is_fast = True
        self.bos_token_id = 1 if n_bos > 0 else None
        self.eos_token_id = 2

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return list(self(text, add_special_tokens=add_special_tokens)["input_ids"])

    def __call__(
        self,
        text: str,
        add_special_tokens: bool = True,
        return_offsets_mapping: bool = False,
        return_special_tokens_mask: bool = False,
        truncation: bool = True,
        max_length: int = 256,
        return_tensors: str | None = None,
    ) -> dict[str, Any]:
        input_ids: list[int] = []
        offsets: list[tuple[int, int]] = []
        spec_mask: list[int] = []

        if add_special_tokens:
            for b in range(self.n_bos):
                input_ids.append(1 + b)
                offsets.append((0, 0))
                spec_mask.append(1)

        n = len(text)
        pos = 0
        while pos < n:
            if text[pos] == " ":
                if self.attach_leading_space:
                    start = pos
                    pos += 1
                    w_start = pos
                    while pos < n and text[pos] != " ":
                        pos += 1
                    w_end = pos
                    cur = w_start
                    first = True
                    while cur < w_end:
                        nxt = min(cur + self.chunk_size, w_end)
                        seg_s = start if first else cur
                        seg_e = nxt
                        tok_id = (sum(ord(c) for c in text[seg_s:seg_e]) % (self.vocab_size - 10)) + 10
                        input_ids.append(tok_id)
                        offsets.append((seg_s, seg_e))
                        spec_mask.append(0)
                        cur = nxt
                        first = False
                else:
                    pos += 1
                continue

            w_start = pos
            while pos < n and text[pos] != " ":
                pos += 1
            w_end = pos
            cur = w_start
            while cur < w_end:
                nxt = min(cur + self.chunk_size, w_end)
                tok_id = (sum(ord(c) for c in text[cur:nxt]) % (self.vocab_size - 10)) + 10
                input_ids.append(tok_id)
                offsets.append((cur, nxt))
                spec_mask.append(0)
                cur = nxt

        if add_special_tokens and self.add_eos:
            input_ids.append(2)
            offsets.append((0, 0))
            spec_mask.append(1)

        if truncation and len(input_ids) > max_length:
            input_ids = input_ids[:max_length]
            offsets = offsets[:max_length]
            spec_mask = spec_mask[:max_length]

        out: dict[str, Any] = {
            "input_ids": torch.tensor([input_ids], dtype=torch.long)
            if return_tensors == "pt"
            else input_ids
        }
        if return_offsets_mapping:
            out["offset_mapping"] = offsets
        if return_special_tokens_mask:
            out["special_tokens_mask"] = spec_mask
        return out


class _SyntheticModelRegistry:
    """Caches tiny safetensors model dirs & fast tokenizers for ``--dryrun-synthetic``."""

    _TAG_TO_TOK_CFG: dict[str, tuple[int, int, bool, bool]] = {
        "llama_8b": (3, 1, True, False),
        "qwen_7b": (4, 0, False, True),
        "mistral_7b": (2, 1, True, False),
        "mamba_7b": (5, 1, False, True),
        "olmo2_3b": (3, 0, True, True),
        "olmo2_21b": (3, 0, True, True),
        "protgpt2": (3, 1, True, False),
        "gpt2_large": (4, 1, True, True),
    }

    def __init__(self, base_tmp: Path):
        self.base_tmp = base_tmp
        self.dirs: dict[str, Path] = {}
        self.toks: dict[str, _SyntheticFastTokenizer] = {}

    def get_dir(self, tag: str, arch: str, n_layers: int = 7) -> Path:
        if tag not in self.dirs:
            seed = derive_seed(f"exp8_synth_model::{tag}::{arch}") % (2**31 - 1)
            if arch in ("qwen2", "mistral"):
                d, _ = _build_synthetic_model_dir(tag=f"e8_{tag}", arch=arch, seed=seed, base_tmp=self.base_tmp)
            else:
                d, _ = _build_synthetic_arch_dir(
                    tag=f"e8_{tag}", arch=arch, seed=seed, base_tmp=self.base_tmp, n_layers=n_layers
                )
            self.dirs[tag] = d
        return self.dirs[tag]

    def get_tokenizer(self, tag: str) -> _SyntheticFastTokenizer:
        if tag not in self.toks:
            cs, nb, eos, sp = self._TAG_TO_TOK_CFG.get(tag, (3, 1, True, False))
            self.toks[tag] = _SyntheticFastTokenizer(
                chunk_size=cs, n_bos=nb, add_eos=eos, attach_leading_space=sp, vocab_size=128
            )
        return self.toks[tag]


def _resolve_model_source(
    tag: str,
    spec: dict[str, Any],
    dry: bool,
    synth_reg: _SyntheticModelRegistry | None,
) -> tuple[str | Path, tuple[int, int], str | None]:
    if dry:
        assert synth_reg is not None
        lo, hi = tuple(spec["dry_slice_bounds"])
        n_layers = max(hi + 1, 7)
        src = synth_reg.get_dir(tag, spec["arch"], n_layers=n_layers)
        return src, (lo, hi), None
    return spec["repo_id"], tuple(spec["slice_bounds"]), spec.get("revision")


def _load_fast_tokenizer(
    tag: str,
    spec: dict[str, Any],
    dry: bool,
    synth_reg: _SyntheticModelRegistry | None,
) -> Any:
    if dry:
        assert synth_reg is not None
        return synth_reg.get_tokenizer(tag)
    tok = AutoTokenizer.from_pretrained(spec["repo_id"], revision=spec.get("revision"), use_fast=True)
    if not getattr(tok, "is_fast", False):
        raise RuntimeError(f"Tokenizer for {tag} ({spec['repo_id']}) is not a fast tokenizer!")
    return tok


# ---------------------------------------------------------------------------
# Task & Training Helpers
# ---------------------------------------------------------------------------

_CAL_HOUSING_SPLITS_CACHE: dict[str, tuple[Tensor, Tensor]] | None = None
_P2_TRAIN_POOL_CACHE: HaarLorenz63Task | None = None


def _get_cal_housing_splits(dry: bool) -> dict[str, tuple[Tensor, Tensor]]:
    global _CAL_HOUSING_SPLITS_CACHE
    if _CAL_HOUSING_SPLITS_CACHE is not None:
        return _CAL_HOUSING_SPLITS_CACHE
    if dry:
        gen = torch.Generator(device="cpu").manual_seed(8001)
        x_tr = torch.randn(160, 8, generator=gen, dtype=torch.float64)
        w = torch.randn(8, generator=gen, dtype=torch.float64) / math.sqrt(8.0)
        y_tr = x_tr @ w + 0.25 * torch.randn(160, generator=gen, dtype=torch.float64)
        x_te = torch.randn(64, 8, generator=gen, dtype=torch.float64)
        y_te = x_te @ w + 0.25 * torch.randn(64, generator=gen, dtype=torch.float64)
        px_tr, py_tr, px_te, py_te = preprocess_tabular_splits(x_tr, y_tr, x_te, y_te, target_dim=8)
        _CAL_HOUSING_SPLITS_CACHE = {"train": (px_tr, py_tr), "test": (px_te, py_te)}
    else:
        _CAL_HOUSING_SPLITS_CACHE = load_california_housing_splits()
    return _CAL_HOUSING_SPLITS_CACHE


def _make_task(task_key: str, dry: bool, for_train: bool = False) -> Any:
    global _P2_TRAIN_POOL_CACHE
    if task_key == "c1a":
        return InContextLinearRegressionTask(d=8, noise_std=0.1)
    if task_key == "l4b":
        return InContextBilinearRegressionTask(d=4, noise_std=0.1)
    if task_key == "c2":
        return InContextLDSTask(d=6, rho=0.98)
    if task_key == "p2":
        if dry:
            return HaarLorenz63Task(aux_points=32, pool_size=0)
        if for_train:
            if _P2_TRAIN_POOL_CACHE is None:
                _P2_TRAIN_POOL_CACHE = HaarLorenz63Task(pool_size=4096, pool_length=64)
            return _P2_TRAIN_POOL_CACHE
        return HaarLorenz63Task(pool_size=0)
    if task_key == "real_cal":
        splits = _get_cal_housing_splits(dry=dry)
        split_name = "train" if for_train else "test"
        x_s, y_s = splits[split_name]
        return RealRotatedTabularTask(x_s, y_s, name=f"cal_housing_{split_name}", noise_std=0.5)
    raise ValueError(f"Unknown task_key: {task_key!r}")


def _task_train_lengths(task_key: str) -> tuple[int, int]:
    if task_key in ("l4b", "c2"):
        return (8, 24)
    return (4, 16)


def _make_train_cfg(
    *,
    steps: int,
    dry: bool,
    batch_size: int = 64,
    lr: float = 1e-3,
    seed: int = 42,
    train_min_len: int = 4,
    train_max_len: int = 16,
    eval_lengths: Sequence[int] = (16, 32, 64),
    save_ckpt_path: Path | None = None,
    warmup_steps: int | None = None,
) -> TrainConfig:
    total_steps = 3 if dry else int(steps)
    bs = min(batch_size, 4) if dry else int(batch_size)
    ev_lens = (8, 16) if dry else tuple(int(L) for L in eval_lengths)
    ev_n = 4 if dry else 256
    ev_bs = 4 if dry else min(int(batch_size), 32)
    wu = 1 if dry else (int(warmup_steps) if warmup_steps is not None else min(300, max(1, total_steps // 10)))
    return TrainConfig(
        seed=int(seed),
        total_steps=total_steps,
        batch_size=bs,
        lr=float(lr),
        warmup_steps=wu,
        train_min_len=min(train_min_len, 4) if dry else int(train_min_len),
        train_max_len=min(train_max_len, 8) if dry else int(train_max_len),
        eval_lengths=ev_lens,
        eval_every=3 if dry else min(1000, total_steps),
        eval_samples_per_length=ev_n,
        eval_batch_size=ev_bs,
        log_every=3 if dry else min(500, total_steps),
        rand_pos_max=0,
        loss_kind="mse",
        save_checkpoint_path=str(save_ckpt_path) if save_ckpt_path is not None else None,
        grad_accum_steps=1,
    )


def _load_linear_ckpt(
    backbone: FrozenHFSlice,
    input_dim: int,
    output_dim: int,
    ckpt_path: Path,
    calib_rms: float = 1.0,
    pre_readout_rmsnorm: bool = False,
    stats_calib: tuple[Tensor, Tensor] | None = None,
) -> LinearTransferModel | None:
    if not ckpt_path.is_file():
        return None
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt.get("trainable_state_dict", {})
    w_in = sd.get("input_enc.weight")
    w_out = sd.get("decoder.weight")
    if w_in is None or w_out is None:
        return None
    if int(w_in.shape[0]) != int(backbone.hidden_dim) or int(w_in.shape[1]) != int(input_dim):
        return None
    if int(w_out.shape[0]) != int(output_dim) or int(w_out.shape[1]) != int(backbone.hidden_dim):
        return None

    matcher: nn.Module | None = None
    if "stats_matcher.log_gamma" in sd:
        matcher = ScalarRMSMatcher(init_rms=calib_rms)
    elif "stats_matcher.gamma" in sd:
        if stats_calib is None:
            raise ValueError(f"Checkpoint {ckpt_path} uses InputStatsMatcher but stats_calib is None")
        matcher = InputStatsMatcher(stats_calib[0], stats_calib[1], learnable_affine=True)

    model = LinearTransferModel(
        backbone=backbone,
        input_dim=input_dim,
        output_dim=output_dim,
        stats_matcher=matcher,
        init_seed=42,
        loss_kind="mse",
        pre_readout_rmsnorm=pre_readout_rmsnorm,
    )
    model.load_trainable_state_dict(sd)
    return model


def _load_eng_pca_ckpt(
    backbone: FrozenHFSlice,
    input_dim: int,
    output_dim: int,
    pca_payload: dict[str, Any],
    ckpt_path: Path,
    calib_rms: float = 1.0,
) -> MeanAnchoredEnglishPCAModel | None:
    if not ckpt_path.is_file():
        return None
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt.get("trainable_state_dict", {})
    U_in = pca_payload["U_in"]
    mx_in = pca_payload["mx_in"]
    U_out = pca_payload["U_out"]
    mx_out = pca_payload["mx_out"]
    matcher: nn.Module | None = ScalarRMSMatcher(init_rms=calib_rms) if "stats_matcher.log_gamma" in sd else None
    model = MeanAnchoredEnglishPCAModel(
        backbone=backbone,
        input_dim=input_dim,
        output_dim=output_dim,
        U_in=U_in,
        mx_in=mx_in,
        U_out=U_out,
        mx_out=mx_out,
        stats_matcher=matcher,
        init_seed=42,
        loss_kind="mse",
    )
    model.load_trainable_state_dict(sd)
    return model


def _load_or_compute_english_probe(
    tag: str,
    spec: dict[str, Any],
    src: str | Path,
    layer_indices: Sequence[int],
    out_dir: Path,
    device: torch.device,
    compute_dtype: torch.dtype,
    dry: bool,
    tokenizer: Any,
) -> dict[str, Any] | None:
    if spec.get("is_ssm", False):
        return None
    needed = {int(L) for L in layer_indices}
    local_probe_path = out_dir / "probes" / f"{tag}_english_probe.json"
    candidates = [local_probe_path]
    if not dry:
        candidates.extend(Path(p) for p in spec.get("probe_candidates", ()))
    for cand in candidates:
        if cand.is_file():
            data = json.loads(cand.read_text(encoding="utf-8"))
            avail = {int(L) for L in data.get("layer_indices", [])}
            if needed.issubset(avail):
                if cand != local_probe_path:
                    _atomic_write_json(local_probe_path, data)
                print(f"[Exp8 Probe:{tag}] loaded saved probe {cand}", flush=True)
                return data

    print(f"[Exp8 Probe:{tag}] computing English probe on layers {list(layer_indices)}", flush=True)
    probe = probe_english_heads_streamed(
        model_id_or_dir=src,
        tokenizer=tokenizer,
        layer_indices=list(layer_indices),
        device=device,
        compute_dtype=compute_dtype,
        repeat_len=6 if dry else 25,
        n_passages=4 if dry else 64,
        revision=None if dry else spec.get("revision"),
    )
    _atomic_write_json(local_probe_path, probe)
    return probe


def _train_single_unconstrained_adapter(
    *,
    tag: str,
    bb: FrozenHFSlice,
    task_key: str,
    calib_rms: float,
    ckpt_path: Path,
    device: torch.device,
    dry: bool,
    is_mamba: bool = False,
    pre_readout_rmsnorm: bool = False,
    stats_calib: tuple[Tensor, Tensor] | None = None,
    steps_override: int | None = None,
) -> tuple[LinearTransferModel, dict[str, Any]]:
    task_tr = _make_task(task_key, dry=dry, for_train=True)
    min_l, max_l = _task_train_lengths(task_key)
    steps = int(steps_override) if steps_override is not None else (1500 if is_mamba else 2000)
    lr = 1.5e-3 if is_mamba else 1e-3

    if stats_calib is not None:
        matcher: nn.Module = InputStatsMatcher(stats_calib[0], stats_calib[1], learnable_affine=True)
    else:
        matcher = ScalarRMSMatcher(init_rms=calib_rms)

    model = LinearTransferModel(
        backbone=bb,
        input_dim=task_tr.input_dim,
        output_dim=task_tr.output_dim,
        stats_matcher=matcher,
        init_seed=42,
        loss_kind="mse",
        pre_readout_rmsnorm=pre_readout_rmsnorm,
    ).to(device)

    cfg = _make_train_cfg(
        steps=steps,
        dry=dry,
        batch_size=64,
        lr=lr,
        seed=42,
        train_min_len=min_l,
        train_max_len=max_l,
        eval_lengths=(16, 32, 64),
        save_ckpt_path=ckpt_path,
    )
    task_ev = _make_task(task_key, dry=dry, for_train=False)
    res = train_transfer(model, task_tr, cfg, device=device, verbose=not dry, eval_task=task_ev)
    final_eval = res["final_eval"]

    # Auto-extend +500 steps for Mamba on C1a if L32 > 0.20
    if is_mamba and task_key == "c1a" and not dry:
        v32 = final_eval.get("32", final_eval.get(32, 0.0))
        l32_mse = float(v32["mse_second_half"]) if isinstance(v32, dict) else float(v32)
        if l32_mse > 0.20:
            print(
                f"[Exp8 Train:{tag}:c1a] L32 mse_second_half={l32_mse:.4f} > 0.20 -> auto-extending +500 steps",
                flush=True,
            )
            cfg_ext = _make_train_cfg(
                steps=500,
                dry=False,
                batch_size=64,
                lr=7.5e-4,
                seed=1042,
                train_min_len=min_l,
                train_max_len=max_l,
                eval_lengths=(16, 32, 64),
                save_ckpt_path=ckpt_path,
                warmup_steps=50,
            )
            res_ext = train_transfer(model, task_tr, cfg_ext, device=device, verbose=True, eval_task=task_ev)
            final_eval = res_ext["final_eval"]

    return model.eval(), final_eval


# ---------------------------------------------------------------------------
# Analytical SVD Tomography Helper (Shared by Phase 8a & Phase 8b)
# ---------------------------------------------------------------------------

def _tomo_query_positions(task_key: str, length: int) -> Tensor:
    q_start = int(length) // 2
    t_idx = torch.arange(q_start, int(length), dtype=torch.long)
    if task_key in ("c1a", "p2"):
        return 2 * t_idx + 1
    if task_key == "c2":
        return 1 + t_idx
    raise ValueError(f"Unsupported tomography task_key: {task_key!r}")


@torch.no_grad()
def _load_bin_only_slice(
    src: str | Path,
    *,
    start: int,
    end: int,
    compute_dtype: torch.dtype,
    mode: str,
    device: torch.device,
    shuffle_seed: int = 42,
) -> FrozenHFSlice:
    """Load a FrozenHFSlice from a .bin-only HF repo (e.g. nferruz/ProtGPT2) via AutoModel."""
    hf_m = AutoModel.from_pretrained(str(src), dtype=compute_dtype).to(device).eval()
    try:
        bb = FrozenHFSlice.from_hf_model(
            hf_m,
            start=start,
            end=end,
            compute_dtype=compute_dtype,
            mode=mode,
            shuffle_seed=shuffle_seed,
        ).to(device)
    finally:
        del hf_m
        _cleanup_cuda()
    return bb


def _fit_task_stitch_map_with_means(
    model_a: nn.Module,
    model_b: nn.Module,
    split_a: int,
    split_b: int,
    task: Any,
    cal_length: int,
    n_cal: int,
    batch_size: int,
    device: torch.device,
    seed: int = 8701,
) -> dict[str, Any]:
    task_id = task.name if hasattr(task, "name") else type(task).__name__
    za_chunks: list[Tensor] = []
    zb_chunks: list[Tensor] = []
    n_batches = max(1, math.ceil(n_cal / batch_size))
    for bi in range(n_batches):
        cur_bs = min(batch_size, n_cal - bi * batch_size)
        if cur_bs <= 0:
            break
        b_seed = derive_seed(f"exp8_tomo_cal::{seed}::{task_id}::{cal_length}::{bi}")
        raw = task.sample(batch_size=cur_bs, length=int(cal_length), seed=b_seed)
        T = int(raw.inputs.shape[1])
        batch_dev = TaskBatch(
            inputs=raw.inputs.to(device),
            targets=raw.targets.to(device),
            mask=raw.mask.to(device),
            length=raw.length,
        )
        cap_a = _run_model_capture_layer_steps(model_a, batch_dev, {int(split_a)})
        cap_b = _run_model_capture_layer_steps(model_b, batch_dev, {int(split_b)})
        za_chunks.append(cap_a[int(split_a)][:, -T:, :].detach().cpu().float())
        zb_chunks.append(cap_b[int(split_b)][:, -T:, :].detach().cpu().float())

    Z_A = torch.cat(za_chunks, dim=0).contiguous().to(device)
    Z_B = torch.cat(zb_chunks, dim=0).contiguous().to(device)
    fit = fit_closed_form_ridge_stitch(Z_A, Z_B)
    fit["mx"] = Z_A.reshape(-1, Z_A.shape[-1]).double().mean(dim=0).float().cpu().contiguous()
    fit["my"] = Z_B.reshape(-1, Z_B.shape[-1]).double().mean(dim=0).float().cpu().contiguous()
    fit["S"] = fit["S"].cpu()
    fit["b"] = fit["b"].cpu()
    del Z_A, Z_B
    return fit


@torch.no_grad()
def _run_svd_and_stats_tomography(
    *,
    model_a: nn.Module,
    model_b: nn.Module,
    split_a: int,
    split_b: int,
    S: Tensor,
    b: Tensor,
    mu_src: Tensor,
    mu_dst: Tensor,
    task: Any,
    task_key: str,
    device: torch.device,
    dry: bool,
    seed: int = 8801,
) -> dict[str, Any]:
    max_r = min(int(S.shape[0]), int(S.shape[1]))
    raw_ranks = (2, 4, 8, 16) if dry else (4, 8, 16, 32, 64, 128, 256)
    ranks = tuple(r for r in raw_ranks if r <= max_r) or (max_r,)
    svd_dev = device if device.type in ("cuda", "cpu") else torch.device("cpu")

    curve = evaluate_truncated_svd_stitch_curve(
        model_a=model_a,
        model_b=model_b,
        split_a=split_a,
        split_b=split_b,
        S=S,
        b=b,
        mu_src=mu_src,
        mu_dst=mu_dst,
        task=task,
        ranks=ranks,
        test_length=16 if dry else 64,
        n_test=8 if dry else 256,
        batch_size=4 if dry else 32,
        device=device,
        seed=seed,
    )

    # Capture Z_dst_mid and strictly causal sufficient-statistics targets on disjoint episodes
    tomo_len = 8 if dry else 32
    n_ep = 8 if dry else 128
    bs = 4 if dry else 32
    q_pos = _tomo_query_positions(task_key, tomo_len)
    q_pos_dev = q_pos.to(device)

    z_chunks: list[Tensor] = []
    tgt_chunks: dict[str, list[Tensor]] = {}
    ep_id_chunks: list[Tensor] = []
    ep_offset = 0
    n_batches = max(1, math.ceil(n_ep / bs))
    for bi in range(n_batches):
        cur_bs = min(bs, n_ep - bi * bs)
        if cur_bs <= 0:
            break
        b_seed = derive_seed(f"exp8_tomo_stats::{seed}::{task_key}::{tomo_len}::{bi}")
        raw = task.sample(batch_size=cur_bs, length=tomo_len, seed=b_seed)
        T = int(raw.inputs.shape[1])
        tgts = compute_sufficient_statistics_targets(task_key, raw, latents=None, length=tomo_len)
        batch_dev = TaskBatch(
            inputs=raw.inputs.to(device),
            targets=raw.targets.to(device),
            mask=raw.mask.to(device),
            length=raw.length,
        )
        cap_b = _run_model_capture_layer_steps(model_b, batch_dev, {int(split_b)})
        z_sel = cap_b[int(split_b)][:, -T:, :].index_select(1, q_pos_dev).detach().cpu().float()
        z_chunks.append(z_sel)
        for k, v in tgts.items():
            tgt_chunks.setdefault(k, []).append(v.detach().cpu())
        ep_id_chunks.append(torch.arange(ep_offset, ep_offset + cur_bs, dtype=torch.long))
        ep_offset += cur_bs

    Z_dst_mid = torch.cat(z_chunks, dim=0).contiguous()
    targets_all = {k: torch.cat(v, dim=0).contiguous() for k, v in tgt_chunks.items()}
    ep_ids = torch.cat(ep_id_chunks, dim=0).contiguous()

    r95 = curve.get("r_95")
    default_r = 8 if dry else 32
    r_sub = int(r95) if (r95 is not None and 1 <= int(r95) <= max_r) else min(default_r, max_r)
    r_sub = max(1, min(r_sub, max_r))

    tomo = run_sufficient_stats_tomography(
        S=S,
        Z_dst_mid=Z_dst_mid,
        episode_ids=ep_ids,
        targets=targets_all,
        r_sub=r_sub,
        n_rand_draws=2 if dry else 5,
        seed=seed + 1,
        device=svd_dev,
    )
    return {
        "task_key": task_key,
        "split_a": int(split_a),
        "split_b": int(split_b),
        "r_sub_used": int(r_sub),
        "svd_stitch_curve": curve,
        "sufficient_stats_tomography": tomo,
    }


# ---------------------------------------------------------------------------
# Phase 8a: English Rosetta Stone Extraction, Training, & Teleportation
# ---------------------------------------------------------------------------

def _save_fp16_states(path: Path, states: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "in": [h.half().cpu().contiguous() for h in states["in"]],
        "mid": [h.half().cpu().contiguous() for h in states["mid"]],
        "out": [h.half().cpu().contiguous() for h in states["out"]],
        "token_lengths": list(states["token_lengths"]),
        "layer_in": int(states["layer_in"]),
        "layer_mid": int(states["layer_mid"]),
        "layer_out": int(states["layer_out"]),
        "hidden_dim": int(states["hidden_dim"]),
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def _step1_and_2_extract_and_train_rosetta_models(
    *,
    out_dir: Path,
    ckpt_dir: Path,
    cache_dir: Path,
    natural_passages: list[dict[str, Any]],
    repeated_passages: list[dict[str, Any]],
    device: torch.device,
    compute_dtype: torch.dtype,
    dry: bool,
    resume: bool,
    no_evict: bool,
    synth_reg: _SyntheticModelRegistry | None,
    t_start: float,
    max_minutes: float,
) -> dict[str, Any]:
    svd_dev = device if device.type in ("cuda", "cpu") else torch.device("cpu")
    adapter_reports: dict[str, Any] = {}

    for tag, spec in ROSETTA_MODEL_SPECS.items():
        _check_watchdog(t_start, max_minutes, f"8a_model_{tag}")
        src, (lo, hi), rev = _resolve_model_source(tag, spec, dry=dry, synth_reg=synth_reg)
        split = int(spec["split"])
        layer_in = lo
        layer_mid = lo + split - 1
        layer_out = hi
        slice_indices = list(range(lo, hi + 1))

        nat_path = cache_dir / f"{tag}_natural.pt"
        rep_path = cache_dir / f"{tag}_repeated.pt"
        pca_path = cache_dir / f"{tag}_pca.pt"
        nat_rs_path = cache_dir / f"{tag}_natural_rs.pt"
        rep_rs_path = cache_dir / f"{tag}_repeated_rs.pt"
        adapter_json_path = out_dir / "rosetta" / f"adapters_{tag}.json"
        probe_path = out_dir / "probes" / f"{tag}_english_probe.json"

        train_tasks: tuple[str, ...] = tuple(spec["train_tasks"])
        train_eng_pca = bool(spec["train_eng_pca"])

        def _all_done() -> bool:
            if not (nat_path.is_file() and rep_path.is_file() and pca_path.is_file()):
                return False
            if spec["extract_rs"] and not nat_rs_path.is_file():
                return False
            if spec["extract_repeated_rs"] and not rep_rs_path.is_file():
                return False
            if not spec["is_ssm"] and not _is_valid_json(probe_path):
                return False
            for tk in train_tasks:
                if not (ckpt_dir / f"rosetta_{tag}_{tk}_unconstrained.pt").is_file():
                    return False
                if train_eng_pca and not (ckpt_dir / f"rosetta_{tag}_{tk}_engpca512.pt").is_file():
                    return False
            if train_tasks and not _is_valid_json(adapter_json_path):
                return False
            return True

        if resume and _all_done():
            print(f"[Exp8 8a:{tag}] all caches/probes/adapters present -> skipping", flush=True)
            if _is_valid_json(adapter_json_path):
                adapter_reports[tag] = json.loads(adapter_json_path.read_text(encoding="utf-8"))
            continue

        print(f"[Exp8 8a:{tag}] extracting English states + training adapters (L{lo}-{hi}, split={split})", flush=True)
        tok = _load_fast_tokenizer(tag, spec, dry=dry, synth_reg=synth_reg)
        ext_bs = 4 if dry else 32
        max_len = 128 if dry else 256

        try:
            # 1a. Natural English extraction + top-512 PCA basis
            if not (resume and nat_path.is_file() and pca_path.is_file()):
                nat_states = extract_prefix_english_states(
                    model_or_repo=src,
                    layer_in=layer_in,
                    layer_mid=layer_mid,
                    layer_out=layer_out,
                    passages=natural_passages,
                    tok=tok,
                    device=device,
                    compute_dtype=compute_dtype,
                    batch_size=ext_bs,
                    row_shuffle_slice_seed=None,
                    max_len=max_len,
                    revision=rev,
                )
                H_in_all = torch.cat(nat_states["in"], dim=0)
                H_out_all = torch.cat(nat_states["out"], dim=0)
                pca_rank = 16 if dry else 512
                U_in, mx_in, rms_in = compute_english_pca_basis(H_in_all, rank=pca_rank, device=svd_dev)
                U_out, mx_out, rms_out = compute_english_pca_basis(H_out_all, rank=pca_rank, device=svd_dev)
                pca_payload = {
                    "U_in": U_in,
                    "mx_in": mx_in,
                    "rms_in": float(rms_in),
                    "U_out": U_out,
                    "mx_out": mx_out,
                    "rms_out": float(rms_out),
                    "rank_in": int(U_in.shape[1]),
                    "rank_out": int(U_out.shape[1]),
                }
                tmp_pca = pca_path.with_suffix(".pt.tmp")
                torch.save(pca_payload, tmp_pca)
                tmp_pca.replace(pca_path)
                _save_fp16_states(nat_path, nat_states)
                del nat_states, H_in_all, H_out_all
                _cleanup_cuda()

            # 1b. Repeated-English extraction
            if not (resume and rep_path.is_file()):
                rep_states = extract_prefix_english_states(
                    model_or_repo=src,
                    layer_in=layer_in,
                    layer_mid=layer_mid,
                    layer_out=layer_out,
                    passages=repeated_passages,
                    tok=tok,
                    device=device,
                    compute_dtype=compute_dtype,
                    batch_size=ext_bs,
                    row_shuffle_slice_seed=None,
                    max_len=max_len,
                    revision=rev,
                )
                _save_fp16_states(rep_path, rep_states)
                del rep_states
                _cleanup_cuda()

            # 1c. RowShuffle(slice) English extraction for target models
            if spec["extract_rs"] and not (resume and nat_rs_path.is_file()):
                nat_rs = extract_prefix_english_states(
                    model_or_repo=src,
                    layer_in=layer_in,
                    layer_mid=layer_mid,
                    layer_out=layer_out,
                    passages=natural_passages,
                    tok=tok,
                    device=device,
                    compute_dtype=compute_dtype,
                    batch_size=ext_bs,
                    row_shuffle_slice_seed=42,
                    max_len=max_len,
                    revision=rev,
                )
                _save_fp16_states(nat_rs_path, nat_rs)
                del nat_rs
                _cleanup_cuda()

            if spec["extract_repeated_rs"] and not (resume and rep_rs_path.is_file()):
                rep_rs = extract_prefix_english_states(
                    model_or_repo=src,
                    layer_in=layer_in,
                    layer_mid=layer_mid,
                    layer_out=layer_out,
                    passages=repeated_passages,
                    tok=tok,
                    device=device,
                    compute_dtype=compute_dtype,
                    batch_size=ext_bs,
                    row_shuffle_slice_seed=42,
                    max_len=max_len,
                    revision=rev,
                )
                _save_fp16_states(rep_rs_path, rep_rs)
                del rep_rs
                _cleanup_cuda()

            # 1d. English probe (attention models only)
            _load_or_compute_english_probe(
                tag=tag,
                spec=spec,
                src=src,
                layer_indices=slice_indices,
                out_dir=out_dir,
                device=device,
                compute_dtype=compute_dtype,
                dry=dry,
                tokenizer=tok,
            )

            # 2. Adapter training (Unconstrained + MeanAnchoredEnglishPCAModel)
            if train_tasks:
                pca_payload = torch.load(pca_path, map_location="cpu", weights_only=False)
                bb = FrozenHFSlice.from_pretrained_selective(
                    src,
                    start=lo,
                    end=hi,
                    compute_dtype=compute_dtype,
                    mode="pretrained",
                    grad_checkpointing=False,
                    device=device,
                    revision=rev,
                )
                model_report: dict[str, Any] = {
                    "tag": tag,
                    "repo_id": spec["repo_id"],
                    "slice": slice_indices,
                    "rms_in": float(pca_payload["rms_in"]),
                    "rms_out": float(pca_payload["rms_out"]),
                    "tasks": {},
                }
                if resume and _is_valid_json(adapter_json_path):
                    model_report = json.loads(adapter_json_path.read_text(encoding="utf-8"))

                try:
                    for tk in train_tasks:
                        _check_watchdog(t_start, max_minutes, f"8a_train_{tag}_{tk}")
                        tk_rep = model_report.setdefault("tasks", {}).setdefault(tk, {})

                        # Unconstrained LinearTransferModel
                        ck_unc = ckpt_dir / f"rosetta_{tag}_{tk}_unconstrained.pt"
                        if not (resume and ck_unc.is_file() and "unconstrained" in tk_rep):
                            m_unc, ev_unc = _train_single_unconstrained_adapter(
                                tag=tag,
                                bb=bb,
                                task_key=tk,
                                calib_rms=float(spec["calib_rms"]),
                                ckpt_path=ck_unc,
                                device=device,
                                dry=dry,
                                is_mamba=bool(spec["is_ssm"]),
                            )
                            overlap = compute_english_subspace_overlap(
                                m_unc.input_enc.weight,
                                pca_payload["U_in"],
                                ranks=(4, 8, 16) if dry else (64, 128, 256, 512),
                            )
                            tk_rep["unconstrained"] = {
                                "final_eval": ev_unc,
                                "english_subspace_overlap": overlap,
                            }
                            del m_unc
                            _cleanup_cuda()

                        # Mean-Anchored English PCA-512 adapter
                        if train_eng_pca:
                            ck_pca = ckpt_dir / f"rosetta_{tag}_{tk}_engpca512.pt"
                            if not (resume and ck_pca.is_file() and "engpca512" in tk_rep):
                                task_tr = _make_task(tk, dry=dry, for_train=True)
                                min_l, max_l = _task_train_lengths(tk)
                                m_pca = MeanAnchoredEnglishPCAModel(
                                    backbone=bb,
                                    input_dim=task_tr.input_dim,
                                    output_dim=task_tr.output_dim,
                                    U_in=pca_payload["U_in"],
                                    mx_in=pca_payload["mx_in"],
                                    U_out=pca_payload["U_out"],
                                    mx_out=pca_payload["mx_out"],
                                    stats_matcher=ScalarRMSMatcher(init_rms=float(spec["calib_rms"])),
                                    init_seed=42,
                                    loss_kind="mse",
                                ).to(device)
                                cfg_pca = _make_train_cfg(
                                    steps=2000,
                                    dry=dry,
                                    batch_size=64,
                                    lr=1e-3,
                                    seed=42,
                                    train_min_len=min_l,
                                    train_max_len=max_l,
                                    eval_lengths=(16, 32, 64),
                                    save_ckpt_path=ck_pca,
                                )
                                res_pca = train_transfer(m_pca, task_tr, cfg_pca, device=device, verbose=not dry)
                                tk_rep["engpca512"] = {
                                    "rank_in": int(pca_payload["rank_in"]),
                                    "rank_out": int(pca_payload["rank_out"]),
                                    "final_eval": res_pca["final_eval"],
                                }
                                del m_pca
                                _cleanup_cuda()
                finally:
                    del bb
                    _cleanup_cuda()

                _atomic_write_json(adapter_json_path, model_report)
                adapter_reports[tag] = model_report
        finally:
            _cleanup_cuda()
            _maybe_evict(spec["repo_id"], tag, dry=dry, no_evict=no_evict)

    return adapter_reports


def _fit_pair_rosetta_maps(
    *,
    tag_a: str,
    tag_b: str,
    corpus: str,
    passages: list[dict[str, Any]],
    cache_dir: Path,
    tok_a: Any,
    tok_b: Any,
    device: torch.device,
    dry: bool,
    seed: int = 42,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    svd_dev = device if device.type in ("cuda", "cpu") else torch.device("cpu")
    idx_a, idx_b, pids = align_passages_across_tokenizers(
        tok_a=tok_a,
        tok_b=tok_b,
        passages=passages,
        warmup_tokens=4 if dry else 16,
        max_len=128 if dry else 256,
        min_char_end="split_char_idx" if corpus == "repeated" else None,
        min_aligned_per_passage=4 if dry else 20,
    )

    st_a = torch.load(cache_dir / f"{tag_a}_{corpus}.pt", map_location="cpu", weights_only=False)
    st_b = torch.load(cache_dir / f"{tag_b}_{corpus}.pt", map_location="cpu", weights_only=False)

    X_a_in = gather_aligned_states(st_a["in"], idx_a)
    X_a_mid = gather_aligned_states(st_a["mid"], idx_a)
    X_a_out = gather_aligned_states(st_a["out"], idx_a)

    X_b_in = gather_aligned_states(st_b["in"], idx_b)
    X_b_mid = gather_aligned_states(st_b["mid"], idx_b)
    X_b_out = gather_aligned_states(st_b["out"], idx_b)

    S_in = fit_rosetta_ridge_cv(X_a_in, X_b_in, passage_ids=pids, device=svd_dev)
    S_mid = fit_rosetta_ridge_cv(X_a_mid, X_b_mid, passage_ids=pids, device=svd_dev)
    S_out = fit_rosetta_ridge_cv(X_b_out, X_a_out, passage_ids=pids, device=svd_dev)

    S_in_perm = fit_word_permuted_rosetta_ridge(
        X_a_in, X_b_in, passage_ids=pids, alpha=S_in["best_alpha"], seed=seed + 11, device=svd_dev
    )
    S_mid_perm = fit_word_permuted_rosetta_ridge(
        X_a_mid, X_b_mid, passage_ids=pids, alpha=S_mid["best_alpha"], seed=seed + 12, device=svd_dev
    )
    S_out_perm = fit_word_permuted_rosetta_ridge(
        X_b_out, X_a_out, passage_ids=pids, alpha=S_out["best_alpha"], seed=seed + 13, device=svd_dev
    )

    maps: dict[str, dict[str, Any]] = {
        "S_in": S_in,
        "S_mid": S_mid,
        "S_out": S_out,
        "S_in_perm": S_in_perm,
        "S_mid_perm": S_mid_perm,
        "S_out_perm": S_out_perm,
    }
    meta: dict[str, Any] = {
        "n_aligned_tokens": int(pids.numel()),
        "n_passages": len(passages),
        "cv_r2_in": float(S_in["cv_r2"]),
        "cv_r2_mid": float(S_mid["cv_r2"]),
        "cv_r2_out": float(S_out["cv_r2"]),
        "best_alpha_in": float(S_in["best_alpha"]),
        "best_alpha_mid": float(S_mid["best_alpha"]),
        "best_alpha_out": float(S_out["best_alpha"]),
    }

    rs_path = cache_dir / f"{tag_b}_{corpus}_rs.pt"
    if rs_path.is_file():
        st_b_rs = torch.load(rs_path, map_location="cpu", weights_only=False)
        X_b_mid_rs = gather_aligned_states(st_b_rs["mid"], idx_b)
        X_b_out_rs = gather_aligned_states(st_b_rs["out"], idx_b)
        maps["S_mid_rs"] = fit_rosetta_ridge_cv(X_a_mid, X_b_mid_rs, passage_ids=pids, device=svd_dev)
        maps["S_out_rs"] = fit_rosetta_ridge_cv(X_b_out_rs, X_a_out, passage_ids=pids, device=svd_dev)
        meta["cv_r2_mid_rs"] = float(maps["S_mid_rs"]["cv_r2"])
        meta["cv_r2_out_rs"] = float(maps["S_out_rs"]["cv_r2"])

    return maps, meta


def _evaluate_rosetta_direction(
    *,
    tag_a: str,
    tag_b: str,
    tasks: Sequence[str],
    adapter_kinds: Sequence[str],
    corpora: Sequence[str],
    natural_passages: list[dict[str, Any]],
    repeated_passages: list[dict[str, Any]],
    out_dir: Path,
    ckpt_dir: Path,
    cache_dir: Path,
    device: torch.device,
    compute_dtype: torch.dtype,
    dry: bool,
    no_evict: bool,
    synth_reg: _SyntheticModelRegistry | None,
    run_tomo_tasks: Sequence[str] = (),
) -> dict[str, Any]:
    spec_a = ROSETTA_MODEL_SPECS[tag_a]
    spec_b = ROSETTA_MODEL_SPECS[tag_b]
    src_a, (lo_a, hi_a), rev_a = _resolve_model_source(tag_a, spec_a, dry=dry, synth_reg=synth_reg)
    src_b, (lo_b, hi_b), rev_b = _resolve_model_source(tag_b, spec_b, dry=dry, synth_reg=synth_reg)
    split_a = int(spec_a["split"])
    split_b = int(spec_b["split"])

    tok_a = _load_fast_tokenizer(tag_a, spec_a, dry=dry, synth_reg=synth_reg)
    tok_b = _load_fast_tokenizer(tag_b, spec_b, dry=dry, synth_reg=synth_reg)

    pca_a = torch.load(cache_dir / f"{tag_a}_pca.pt", map_location="cpu", weights_only=False)
    pca_b = torch.load(cache_dir / f"{tag_b}_pca.pt", map_location="cpu", weights_only=False)
    rms_eng_b_in = float(pca_b["rms_in"])

    probe_b = None
    probe_b_path = out_dir / "probes" / f"{tag_b}_english_probe.json"
    if not spec_b["is_ssm"] and probe_b_path.is_file():
        probe_b = json.loads(probe_b_path.read_text(encoding="utf-8"))

    # Fit Rosetta maps per corpus first (only uses cached fp16 activations)
    maps_by_corpus: dict[str, tuple[dict[str, dict[str, Any]], dict[str, Any]]] = {}
    for corpus in corpora:
        passages = natural_passages if corpus == "natural" else repeated_passages
        maps_by_corpus[corpus] = _fit_pair_rosetta_maps(
            tag_a=tag_a,
            tag_b=tag_b,
            corpus=corpus,
            passages=passages,
            cache_dir=cache_dir,
            tok_a=tok_a,
            tok_b=tok_b,
            device=device,
            dry=dry,
        )

    bb_a = FrozenHFSlice.from_pretrained_selective(
        src_a, start=lo_a, end=hi_a, compute_dtype=compute_dtype, mode="pretrained",
        grad_checkpointing=False, device=device, revision=rev_a,
    )
    bb_b = FrozenHFSlice.from_pretrained_selective(
        src_b, start=lo_b, end=hi_b, compute_dtype=compute_dtype, mode="pretrained",
        grad_checkpointing=False, device=device, revision=rev_b,
    )
    bb_b_rs = None
    if any("S_out_rs" in maps_by_corpus[c][0] for c in corpora):
        bb_b_rs = FrozenHFSlice.from_pretrained_selective(
            src_b, start=lo_b, end=hi_b, compute_dtype=compute_dtype, mode="row_shuffle",
            shuffle_seed=42, grad_checkpointing=False, device=device, revision=rev_b,
        )

    dir_out: dict[str, Any] = {
        "src": tag_a,
        "dst": tag_b,
        "split_a": split_a,
        "split_b": split_b,
        "rms_eng_b_in": rms_eng_b_in,
        "fit_meta": {c: maps_by_corpus[c][1] for c in corpora},
        "evaluations": {},
        "rosetta_tomography": {},
    }

    eval_lens = (8, 16) if dry else (16, 32, 64)
    n_eval = 4 if dry else 256
    eval_bs = 4 if dry else 32
    ko_ks = (1, 2) if dry else (1, 4, 8)
    ko_draws = 2 if dry else 10

    try:
        for corpus in corpora:
            rosetta_maps = maps_by_corpus[corpus][0]
            corpus_res: dict[str, Any] = {}
            for akind in adapter_kinds:
                ak_res: dict[str, Any] = {}
                for tk in tasks:
                    task_ev = _make_task(tk, dry=dry, for_train=False)
                    if akind == "unconstrained":
                        ck_a = ckpt_dir / f"rosetta_{tag_a}_{tk}_unconstrained.pt"
                        m_a = _load_linear_ckpt(
                            bb_a, task_ev.input_dim, task_ev.output_dim, ck_a, calib_rms=float(spec_a["calib_rms"])
                        )
                        ck_b = ckpt_dir / f"rosetta_{tag_b}_{tk}_unconstrained.pt"
                        m_b = _load_linear_ckpt(
                            bb_b, task_ev.input_dim, task_ev.output_dim, ck_b, calib_rms=float(spec_b["calib_rms"])
                        )
                    elif akind == "engpca512":
                        ck_a = ckpt_dir / f"rosetta_{tag_a}_{tk}_engpca512.pt"
                        m_a = _load_eng_pca_ckpt(
                            bb_a, task_ev.input_dim, task_ev.output_dim, pca_a, ck_a, calib_rms=float(spec_a["calib_rms"])
                        )
                        ck_b = ckpt_dir / f"rosetta_{tag_b}_{tk}_engpca512.pt"
                        m_b = _load_eng_pca_ckpt(
                            bb_b, task_ev.input_dim, task_ev.output_dim, pca_b, ck_b, calib_rms=float(spec_b["calib_rms"])
                        )
                    else:
                        raise ValueError(f"Unknown adapter kind: {akind!r}")

                    if m_a is None:
                        raise FileNotFoundError(f"Missing adapter checkpoint for ({tag_a}, {tk}, {akind}): {ck_a}")
                    m_a = m_a.to(device).eval()
                    if m_b is not None:
                        m_b = m_b.to(device).eval()

                    ev = evaluate_rosetta_modes_and_controls(
                        model_a=m_a,
                        slice_b=bb_b,
                        split_a=split_a,
                        split_b=split_b,
                        rosetta_maps=rosetta_maps,
                        task=task_ev,
                        eval_lengths=eval_lens,
                        device=device,
                        model_b=m_b,
                        rms_eng_b_in=rms_eng_b_in,
                        slice_b_row_shuffle=bb_b_rs if "S_out_rs" in rosetta_maps else None,
                        english_probe_b=(probe_b if corpus == "natural" else None),
                        n_eval=n_eval,
                        batch_size=eval_bs,
                        eval_tag=f"exp8_rosetta_{tag_a}_{tag_b}_{corpus}_{akind}",
                        knockout_ks=ko_ks,
                        knockout_rand_draws=ko_draws,
                        seed=42,
                    )
                    ak_res[tk] = ev

                    # SVD tomography on S_mid^Eng for requested tasks (natural + unconstrained)
                    if corpus == "natural" and akind == "unconstrained" and tk in run_tomo_tasks and m_b is not None:
                        S_mid_map = rosetta_maps["S_mid"]
                        tomo_res = _run_svd_and_stats_tomography(
                            model_a=m_a,
                            model_b=m_b,
                            split_a=split_a,
                            split_b=split_b,
                            S=S_mid_map["S"],
                            b=S_mid_map["b"],
                            mu_src=S_mid_map["mx"],
                            mu_dst=S_mid_map["my"],
                            task=task_ev,
                            task_key=tk,
                            device=device,
                            dry=dry,
                            seed=8810,
                        )
                        dir_out["rosetta_tomography"][tk] = tomo_res

                    del m_a, m_b
                    _cleanup_cuda()
                corpus_res[akind] = ak_res
            dir_out["evaluations"][corpus] = corpus_res
    finally:
        del bb_a, bb_b
        if bb_b_rs is not None:
            del bb_b_rs
        _cleanup_cuda()
        if tag_a != "qwen_7b":
            _maybe_evict(spec_a["repo_id"], tag_a, dry=dry, no_evict=no_evict)
        if spec_b["repo_id"] != spec_a["repo_id"] and tag_b != "qwen_7b":
            _maybe_evict(spec_b["repo_id"], tag_b, dry=dry, no_evict=no_evict)

    return dir_out


def run_phase_8a(
    *,
    out_dir: Path,
    ckpt_dir: Path,
    cache_dir: Path,
    corpus_path: Path,
    device: torch.device,
    compute_dtype: torch.dtype,
    dry: bool,
    resume: bool,
    no_evict: bool,
    synth_reg: _SyntheticModelRegistry | None,
    t_start: float,
    max_minutes: float,
) -> dict[str, Any]:
    n_nat = 8 if dry else 320
    n_rep = 8 if dry else 160
    rep_words = 16 if dry else 60
    natural_passages = load_rosetta_passages(corpus_path, n_passages=n_nat)
    repeated_passages = make_repeated_passages(natural_passages[:n_rep], words=rep_words)

    adapters_summary = _step1_and_2_extract_and_train_rosetta_models(
        out_dir=out_dir,
        ckpt_dir=ckpt_dir,
        cache_dir=cache_dir,
        natural_passages=natural_passages,
        repeated_passages=repeated_passages,
        device=device,
        compute_dtype=compute_dtype,
        dry=dry,
        resume=resume,
        no_evict=no_evict,
        synth_reg=synth_reg,
        t_start=t_start,
        max_minutes=max_minutes,
    )

    pair_configs: list[dict[str, Any]] = [
        {
            "pair_name": "llama_8b__qwen_7b",
            "directions": [
                ("llama_8b", "qwen_7b", ("c1a", "l4b", "p2", "real_cal"), ("unconstrained", "engpca512"), ("natural", "repeated"), ("c1a", "p2")),
                ("qwen_7b", "llama_8b", ("c1a", "l4b", "p2", "real_cal"), ("unconstrained", "engpca512"), ("natural", "repeated"), ("c1a", "p2")),
            ],
        },
        {
            "pair_name": "qwen_7b__mistral_7b",
            "directions": [
                ("qwen_7b", "mistral_7b", ("c1a", "l4b", "p2"), ("unconstrained",), ("natural",), ()),
                ("mistral_7b", "qwen_7b", ("c1a", "l4b", "p2"), ("unconstrained",), ("natural",), ()),
            ],
        },
        {
            "pair_name": "qwen_7b__mamba_7b",
            "directions": [
                ("qwen_7b", "mamba_7b", ("c1a", "p2"), ("unconstrained",), ("natural",), ()),
                ("mamba_7b", "qwen_7b", ("c1a", "p2"), ("unconstrained",), ("natural",), ()),
            ],
        },
        {
            "pair_name": "qwen_7b__olmo2_genesis",
            "directions": [
                ("qwen_7b", "olmo2_3b", ("c1a", "p2"), ("unconstrained",), ("natural",), ()),
                ("qwen_7b", "olmo2_21b", ("c1a", "p2"), ("unconstrained",), ("natural",), ()),
            ],
        },
    ]

    pairs_summary: dict[str, Any] = {}
    for pcfg in pair_configs:
        pname = pcfg["pair_name"]
        _check_watchdog(t_start, max_minutes, f"8a_pair_{pname}")
        pair_path = out_dir / "rosetta" / f"rosetta_{pname}.json"
        if resume and _is_valid_json(pair_path):
            print(f"[Exp8 8a] skipping existing {pair_path}", flush=True)
            pairs_summary[pname] = str(pair_path)
            continue

        t0 = time.time()
        pair_payload: dict[str, Any] = {
            "phase": "8a_rosetta",
            "pair": pname,
            "directions": {},
        }
        for tag_a, tag_b, tasks, akinds, corpora, tomo_tasks in pcfg["directions"]:
            dkey = f"{tag_a}_to_{tag_b}"
            print(f"[Exp8 8a Pair:{pname}] evaluating {dkey}", flush=True)
            dres = _evaluate_rosetta_direction(
                tag_a=tag_a,
                tag_b=tag_b,
                tasks=tasks,
                adapter_kinds=akinds,
                corpora=corpora,
                natural_passages=natural_passages,
                repeated_passages=repeated_passages,
                out_dir=out_dir,
                ckpt_dir=ckpt_dir,
                cache_dir=cache_dir,
                device=device,
                compute_dtype=compute_dtype,
                dry=dry,
                no_evict=no_evict,
                synth_reg=synth_reg,
                run_tomo_tasks=tomo_tasks,
            )
            pair_payload["directions"][dkey] = dres

            # Also write standalone Rosetta tomography JSONs for llama_8b <-> qwen_7b
            if pname == "llama_8b__qwen_7b":
                for tk, t_res in dres.get("rosetta_tomography", {}).items():
                    tomo_path = out_dir / "tomography" / f"tomo_rosetta_{dkey}_{tk}.json"
                    _atomic_write_json(tomo_path, _strip_tensors_for_json(t_res))

        pair_payload["wall_s"] = round(time.time() - t0, 2)
        _atomic_write_json(pair_path, _strip_tensors_for_json(pair_payload))
        pairs_summary[pname] = str(pair_path)

    return {"adapters": list(adapters_summary.keys()), "pairs": pairs_summary}


# ---------------------------------------------------------------------------
# Phase 8b: Cross-World Triangle & Analytical SVD Tomography
# ---------------------------------------------------------------------------

def _ensure_gpt2_family_adapters(
    *,
    tag: str,
    spec: dict[str, Any],
    ckpt_dir: Path,
    cache_dir: Path,
    device: torch.device,
    compute_dtype: torch.dtype,
    dry: bool,
    resume: bool,
    no_evict: bool,
    synth_reg: _SyntheticModelRegistry | None,
    t_start: float,
    max_minutes: float,
) -> tuple[Tensor, Tensor]:
    calib_path = cache_dir / f"{tag}_calib.pt"
    needed_ckpts = [
        ckpt_dir / f"tri_{tag}_{tk}_{mode}.pt"
        for tk in ("c1a", "c2")
        for mode in ("pretrained", "row_shuffle")
    ]
    if resume and calib_path.is_file() and all(p.is_file() for p in needed_ckpts):
        calib = torch.load(calib_path, map_location="cpu", weights_only=False)
        print(f"[Exp8 8b:{tag}] reusing existing calibration + adapters", flush=True)
        return calib["mean_ref"], calib["std_ref"]

    _check_watchdog(t_start, max_minutes, f"8b_train_{tag}")
    src, (lo, hi), _ = _resolve_model_source(tag, spec, dry=dry, synth_reg=synth_reg)
    print(f"[Exp8 8b:{tag}] calibrating InputStatsMatcher + training pre & rs (L{lo}-{hi})", flush=True)

    hf_model = None
    try:
        if dry:
            hf_model = AutoModel.from_pretrained(str(src), dtype=compute_dtype).to(device).eval()
            calib_ids = [torch.randint(2, 120, (1, 16)) for _ in range(4)]
        else:
            tok = AutoTokenizer.from_pretrained(spec["repo_id"])
            hf_model = AutoModel.from_pretrained(spec["repo_id"], dtype=compute_dtype).to(device).eval()
            texts = CALIBRATION_TEXTS if spec["corpus"] == "english" else PROTEIN_CALIBRATION_SEQS
            calib_ids = _tokenize_calibration_texts(tok, texts, max_len=128)

        mean_ref, std_ref = calibrate_layer_stats(
            hf_model=hf_model,
            input_ids_list=calib_ids,
            layer_idx=lo,
            device=device,
            skip_bos=True,
        )
        tmp_c = calib_path.with_suffix(".pt.tmp")
        torch.save({"mean_ref": mean_ref.cpu(), "std_ref": std_ref.cpu()}, tmp_c)
        tmp_c.replace(calib_path)

        for mode in ("pretrained", "row_shuffle"):
            bb = FrozenHFSlice.from_hf_model(
                hf_model,
                start=lo,
                end=hi,
                compute_dtype=compute_dtype,
                mode=mode,
                shuffle_seed=42,
            ).to(device)
            try:
                for tk in ("c1a", "c2"):
                    ck = ckpt_dir / f"tri_{tag}_{tk}_{mode}.pt"
                    if resume and ck.is_file():
                        continue
                    m, _ = _train_single_unconstrained_adapter(
                        tag=f"{tag}_{mode}",
                        bb=bb,
                        task_key=tk,
                        calib_rms=1.0,
                        ckpt_path=ck,
                        device=device,
                        dry=dry,
                        is_mamba=False,
                        pre_readout_rmsnorm=bool(spec["pre_readout_rmsnorm"]),
                        stats_calib=(mean_ref, std_ref),
                        steps_override=3000,
                    )
                    del m
                    _cleanup_cuda()
            finally:
                del bb
                _cleanup_cuda()
    finally:
        if hf_model is not None:
            del hf_model
        _cleanup_cuda()
        _maybe_evict(spec["repo_id"], tag, dry=dry, no_evict=no_evict)

    return mean_ref.cpu(), std_ref.cpu()


def _ensure_triangle_qwen_and_mamba_adapters(
    *,
    ckpt_dir: Path,
    device: torch.device,
    compute_dtype: torch.dtype,
    dry: bool,
    resume: bool,
    no_evict: bool,
    synth_reg: _SyntheticModelRegistry | None,
    t_start: float,
    max_minutes: float,
) -> None:
    """Train missing Qwen & Mamba adapters (strictly 1 Mamba copy in VRAM at a time!)."""
    # 1. Qwen-7B: reuse rosetta_qwen_7b_{c1a,p2}_unconstrained.pt; train pre c2 + rs {c1a,c2,p2}
    q_spec = ROSETTA_MODEL_SPECS["qwen_7b"]
    q_src, (q_lo, q_hi), q_rev = _resolve_model_source("qwen_7b", q_spec, dry=dry, synth_reg=synth_reg)
    q_mode_tasks = [
        ("pretrained", ("c1a", "c2", "p2")),
        ("row_shuffle", ("c1a", "c2", "p2")),
    ]
    q_needed = any(
        not (
            (ckpt_dir / f"rosetta_qwen_7b_{tk}_unconstrained.pt").is_file()
            if mode == "pretrained"
            else (ckpt_dir / f"tri_qwen_7b_{tk}_{mode}.pt").is_file()
        )
        for mode, tks in q_mode_tasks
        for tk in tks
    )
    if q_needed or not resume:
        try:
            for mode, tks in q_mode_tasks:
                missing_tks = [
                    tk for tk in tks
                    if not resume or not (
                        (ckpt_dir / f"rosetta_qwen_7b_{tk}_unconstrained.pt").is_file()
                        if mode == "pretrained"
                        else (ckpt_dir / f"tri_qwen_7b_{tk}_{mode}.pt").is_file()
                    )
                ]
                if not missing_tks:
                    continue
                _check_watchdog(t_start, max_minutes, f"8b_train_qwen_{mode}")
                bb = FrozenHFSlice.from_pretrained_selective(
                    q_src, start=q_lo, end=q_hi, compute_dtype=compute_dtype,
                    mode=mode, shuffle_seed=42, grad_checkpointing=False, device=device, revision=q_rev,
                )
                try:
                    for tk in missing_tks:
                        ck = (
                            ckpt_dir / f"rosetta_qwen_7b_{tk}_unconstrained.pt"
                            if mode == "pretrained"
                            else ckpt_dir / f"tri_qwen_7b_{tk}_{mode}.pt"
                        )
                        m, _ = _train_single_unconstrained_adapter(
                            tag=f"qwen_7b_{mode}",
                            bb=bb,
                            task_key=tk,
                            calib_rms=float(q_spec["calib_rms"]),
                            ckpt_path=ck,
                            device=device,
                            dry=dry,
                            is_mamba=False,
                        )
                        del m
                        _cleanup_cuda()
                finally:
                    del bb
                    _cleanup_cuda()
        finally:
            _maybe_evict(q_spec["repo_id"], "qwen_7b", dry=dry, no_evict=no_evict)

    # 2. Mamba-7B (8L L24-31, grad_ckpt=False): strictly 1 Mamba copy in VRAM at a time!
    m_spec = ROSETTA_MODEL_SPECS["mamba_7b"]
    m_src, (m_lo, m_hi), m_rev = _resolve_model_source("mamba_7b", m_spec, dry=dry, synth_reg=synth_reg)
    m_mode_tasks = [
        ("pretrained", ("c1a", "c2", "p2")),
        ("row_shuffle", ("c1a", "c2", "p2")),
        ("random_init", ("c1a", "c2", "p2")),
    ]
    m_needed = any(
        not (
            (ckpt_dir / f"rosetta_mamba_7b_{tk}_unconstrained.pt").is_file()
            if mode == "pretrained"
            else (ckpt_dir / f"tri_mamba_7b_{tk}_{mode}.pt").is_file()
        )
        for mode, tks in m_mode_tasks
        for tk in tks
    )
    if m_needed or not resume:
        try:
            for mode, tks in m_mode_tasks:
                missing_tks = [
                    tk for tk in tks
                    if not resume or not (
                        (ckpt_dir / f"rosetta_mamba_7b_{tk}_unconstrained.pt").is_file()
                        if mode == "pretrained"
                        else (ckpt_dir / f"tri_mamba_7b_{tk}_{mode}.pt").is_file()
                    )
                ]
                if not missing_tks:
                    continue
                _check_watchdog(t_start, max_minutes, f"8b_train_mamba_{mode}")
                bb = FrozenHFSlice.from_pretrained_selective(
                    m_src, start=m_lo, end=m_hi, compute_dtype=compute_dtype,
                    mode=mode, shuffle_seed=42, grad_checkpointing=False, device=device, revision=m_rev,
                )
                try:
                    for tk in missing_tks:
                        ck = (
                            ckpt_dir / f"rosetta_mamba_7b_{tk}_unconstrained.pt"
                            if mode == "pretrained"
                            else ckpt_dir / f"tri_mamba_7b_{tk}_{mode}.pt"
                        )
                        m, _ = _train_single_unconstrained_adapter(
                            tag=f"mamba_7b_{mode}",
                            bb=bb,
                            task_key=tk,
                            calib_rms=float(m_spec["calib_rms"]),
                            ckpt_path=ck,
                            device=device,
                            dry=dry,
                            is_mamba=True,
                        )
                        del m
                        _cleanup_cuda()
                finally:
                    del bb
                    _cleanup_cuda()
        finally:
            _maybe_evict(m_spec["repo_id"], "mamba_7b", dry=dry, no_evict=no_evict)


def _load_triangle_model(
    tag: str,
    mode: str,
    task_key: str,
    bb: FrozenHFSlice,
    ckpt_dir: Path,
    calib_map: dict[str, tuple[Tensor, Tensor]],
    device: torch.device,
    dry: bool,
) -> LinearTransferModel:
    task_ev = _make_task(task_key, dry=dry, for_train=False)
    if tag in ("qwen_7b", "mamba_7b"):
        spec = ROSETTA_MODEL_SPECS[tag]
        ck = (
            ckpt_dir / f"rosetta_{tag}_{task_key}_unconstrained.pt"
            if mode == "pretrained"
            else ckpt_dir / f"tri_{tag}_{task_key}_{mode}.pt"
        )
        m = _load_linear_ckpt(
            bb, task_ev.input_dim, task_ev.output_dim, ck, calib_rms=float(spec["calib_rms"])
        )
    else:
        spec = GPT2_TRIANGLE_SPECS[tag]
        ck = ckpt_dir / f"tri_{tag}_{task_key}_{mode}.pt"
        m = _load_linear_ckpt(
            bb,
            task_ev.input_dim,
            task_ev.output_dim,
            ck,
            pre_readout_rmsnorm=bool(spec["pre_readout_rmsnorm"]),
            stats_calib=calib_map[tag],
        )
    if m is None:
        raise FileNotFoundError(f"Missing triangle checkpoint for ({tag}, {mode}, {task_key}): {ck}")
    return m.to(device).eval()


def run_phase_8b(
    *,
    out_dir: Path,
    ckpt_dir: Path,
    cache_dir: Path,
    device: torch.device,
    compute_dtype: torch.dtype,
    dry: bool,
    resume: bool,
    no_evict: bool,
    synth_reg: _SyntheticModelRegistry | None,
    t_start: float,
    max_minutes: float,
) -> dict[str, Any]:
    # Step 1: Ensure all triangle adapters exist (reusing Phase 8a qwen_7b & mamba_7b pre)
    _ensure_triangle_qwen_and_mamba_adapters(
        ckpt_dir=ckpt_dir,
        device=device,
        compute_dtype=compute_dtype,
        dry=dry,
        resume=resume,
        no_evict=no_evict,
        synth_reg=synth_reg,
        t_start=t_start,
        max_minutes=max_minutes,
    )
    calib_map: dict[str, tuple[Tensor, Tensor]] = {}
    for g_tag, g_spec in GPT2_TRIANGLE_SPECS.items():
        calib_map[g_tag] = _ensure_gpt2_family_adapters(
            tag=g_tag,
            spec=g_spec,
            ckpt_dir=ckpt_dir,
            cache_dir=cache_dir,
            device=device,
            compute_dtype=compute_dtype,
            dry=dry,
            resume=resume,
            no_evict=no_evict,
            synth_reg=synth_reg,
            t_start=t_start,
            max_minutes=max_minutes,
        )

    cal_l, te_l = (8, 16) if dry else (16, 64)
    n_cka = 8 if dry else 128
    n_c = 8 if dry else 256
    n_t = 8 if dry else 256
    s_bs = 4 if dry else 32

    tri_summary: dict[str, Any] = {}
    tomo_summary: dict[str, str] = {}

    q_spec = ROSETTA_MODEL_SPECS["qwen_7b"]
    m_spec = ROSETTA_MODEL_SPECS["mamba_7b"]
    p_spec = GPT2_TRIANGLE_SPECS["protgpt2"]
    g_spec = GPT2_TRIANGLE_SPECS["gpt2_large"]

    q_src, (q_lo, q_hi), q_rev = _resolve_model_source("qwen_7b", q_spec, dry=dry, synth_reg=synth_reg)
    m_src, (m_lo, m_hi), m_rev = _resolve_model_source("mamba_7b", m_spec, dry=dry, synth_reg=synth_reg)
    p_src, (p_lo, p_hi), _ = _resolve_model_source("protgpt2", p_spec, dry=dry, synth_reg=synth_reg)
    g_src, (g_lo, g_hi), _ = _resolve_model_source("gpt2_large", g_spec, dry=dry, synth_reg=synth_reg)

    best_mamba_splits: dict[str, int] = {"c1a": 4, "c2": 4, "p2": 4}
    best_prot_splits: dict[str, int] = {"c1a": 3, "c2": 3}

    # --- Edge 1: Mamba-7B <-> Qwen-7B (C1a, C2, P2) + Tomography ---
    edge1_path = out_dir / "triangle" / "edge_1.json"
    _check_watchdog(t_start, max_minutes, "8b_edge_1")
    edge1_tomo_done = all((out_dir / "tomography" / f"tomo_edge_1_{tk}.json").is_file() for tk in ("c1a", "c2", "p2"))
    if resume and _is_valid_json(edge1_path) and edge1_tomo_done:
        e1_data = json.loads(edge1_path.read_text(encoding="utf-8"))
        for tk in ("c1a", "c2", "p2"):
            best_mamba_splits[tk] = int(e1_data["tasks"][tk]["split_sweep"]["best_cut"]["mamba_split"])
            tomo_summary[f"edge_1_{tk}"] = str(out_dir / "tomography" / f"tomo_edge_1_{tk}.json")
        tri_summary["edge_1"] = str(edge1_path)
    else:
        print("[Exp8 8b Edge 1] Mamba-7B <-> Qwen-7B (C1a, C2, P2)", flush=True)
        t0 = time.time()
        mamba_splits = (2, 4, 6) if dry else (2, 3, 4, 5, 6)
        tasks_e1: dict[str, Any] = {}

        # Strictly 1 Mamba copy in VRAM at a time: first pre, then rs, then rand
        bb_q_pre = FrozenHFSlice.from_pretrained_selective(
            q_src, start=q_lo, end=q_hi, compute_dtype=compute_dtype, mode="pretrained", device=device, revision=q_rev
        )
        bb_m_pre = FrozenHFSlice.from_pretrained_selective(
            m_src, start=m_lo, end=m_hi, compute_dtype=compute_dtype, mode="pretrained", device=device, revision=m_rev
        )
        try:
            for tk in ("c1a", "c2", "p2"):
                task_ev = _make_task(tk, dry=dry, for_train=False)
                m_pre = _load_triangle_model("mamba_7b", "pretrained", tk, bb_m_pre, ckpt_dir, calib_map, device, dry)
                q_pre = _load_triangle_model("qwen_7b", "pretrained", tk, bb_q_pre, ckpt_dir, calib_map, device, dry)

                sweep = run_mamba_qwen_split_sweep(
                    mamba_model=m_pre,
                    qwen_model=q_pre,
                    task=task_ev,
                    qwen_split=4,
                    mamba_splits=mamba_splits,
                    cal_length=cal_l,
                    test_length=te_l,
                    device=device,
                    n_cka_episodes=n_cka,
                    n_cal=n_c,
                    n_test=n_t,
                    batch_size=s_bs,
                )
                b_ms = int(sweep["best_cut"]["mamba_split"])
                best_mamba_splits[tk] = b_ms
                tasks_e1[tk] = {"split_sweep": sweep, "best_mamba_split": b_ms}

                # Analytical SVD Tomography for Edge 1 (Mamba -> Qwen)
                tomo_path = out_dir / "tomography" / f"tomo_edge_1_{tk}.json"
                if not (resume and _is_valid_json(tomo_path)):
                    fit = _fit_task_stitch_map_with_means(
                        m_pre, q_pre, b_ms, 4, task_ev, cal_l, n_c, s_bs, device, seed=8710
                    )
                    tomo = _run_svd_and_stats_tomography(
                        model_a=m_pre,
                        model_b=q_pre,
                        split_a=b_ms,
                        split_b=4,
                        S=fit["S"],
                        b=fit["b"],
                        mu_src=fit["mx"],
                        mu_dst=fit["my"],
                        task=task_ev,
                        task_key=tk,
                        device=device,
                        dry=dry,
                        seed=8811,
                    )
                    _atomic_write_json(tomo_path, _strip_tensors_for_json(tomo))
                tomo_summary[f"edge_1_{tk}"] = str(tomo_path)
                del m_pre, q_pre
                _cleanup_cuda()
        finally:
            del bb_m_pre
            _cleanup_cuda()

        # RandomInit(Mamba) control (reuses bb_q_pre; only 1 Mamba copy in VRAM!)
        bb_m_rand = FrozenHFSlice.from_pretrained_selective(
            m_src, start=m_lo, end=m_hi, compute_dtype=compute_dtype, mode="random_init",
            shuffle_seed=42, device=device, revision=m_rev,
        )
        try:
            for tk in ("c1a", "c2", "p2"):
                task_ev = _make_task(tk, dry=dry, for_train=False)
                m_rand = _load_triangle_model("mamba_7b", "random_init", tk, bb_m_rand, ckpt_dir, calib_map, device, dry)
                q_pre = _load_triangle_model("qwen_7b", "pretrained", tk, bb_q_pre, ckpt_dir, calib_map, device, dry)
                tasks_e1[tk]["random_init_mamba_stitch"] = evaluate_zero_shot_stitch(
                    model_a=m_rand, model_b=q_pre, split_a=best_mamba_splits[tk], split_b=4,
                    task=task_ev, cal_length=cal_l, test_length=te_l, device=device, n_cal=n_c, n_test=n_t, batch_size=s_bs,
                )
                del m_rand, q_pre
                _cleanup_cuda()
        finally:
            del bb_m_rand, bb_q_pre
            _cleanup_cuda()

        # RS_stitch control (mamba_rs <-> qwen_rs; only 1 Mamba copy in VRAM!)
        bb_q_rs = FrozenHFSlice.from_pretrained_selective(
            q_src, start=q_lo, end=q_hi, compute_dtype=compute_dtype, mode="row_shuffle",
            shuffle_seed=42, device=device, revision=q_rev,
        )
        bb_m_rs = FrozenHFSlice.from_pretrained_selective(
            m_src, start=m_lo, end=m_hi, compute_dtype=compute_dtype, mode="row_shuffle",
            shuffle_seed=42, device=device, revision=m_rev,
        )
        try:
            for tk in ("c1a", "c2", "p2"):
                task_ev = _make_task(tk, dry=dry, for_train=False)
                m_rs = _load_triangle_model("mamba_7b", "row_shuffle", tk, bb_m_rs, ckpt_dir, calib_map, device, dry)
                q_rs = _load_triangle_model("qwen_7b", "row_shuffle", tk, bb_q_rs, ckpt_dir, calib_map, device, dry)
                tasks_e1[tk]["row_shuffle_stitch"] = evaluate_zero_shot_stitch(
                    model_a=m_rs, model_b=q_rs, split_a=best_mamba_splits[tk], split_b=4,
                    task=task_ev, cal_length=cal_l, test_length=te_l, device=device, n_cal=n_c, n_test=n_t, batch_size=s_bs,
                )
                del m_rs, q_rs
                _cleanup_cuda()
        finally:
            del bb_m_rs, bb_q_rs
            _cleanup_cuda()

        e1_payload = {
            "phase": "8b_triangle_tomography",
            "edge": "edge_1_mamba_qwen",
            "qwen_split": 4,
            "tasks": tasks_e1,
            "wall_s": round(time.time() - t0, 2),
        }
        _atomic_write_json(edge1_path, _strip_tensors_for_json(e1_payload))
        tri_summary["edge_1"] = str(edge1_path)

    # --- Edge 2a: ProtGPT2 <-> GPT-2-large (C1a, C2) + Tomography (C1a) ---
    edge2a_path = out_dir / "triangle" / "edge_2a.json"
    tomo_2a_path = out_dir / "tomography" / "tomo_edge_2a_c1a.json"
    _check_watchdog(t_start, max_minutes, "8b_edge_2a")
    if resume and _is_valid_json(edge2a_path) and _is_valid_json(tomo_2a_path):
        tri_summary["edge_2a"] = str(edge2a_path)
        tomo_summary["edge_2a_c1a"] = str(tomo_2a_path)
    else:
        print("[Exp8 8b Edge 2a] ProtGPT2 <-> GPT-2-large (C1a, C2)", flush=True)
        t0 = time.time()
        tasks_e2a: dict[str, Any] = {}
        bb_p_pre = _load_bin_only_slice(
            p_src, start=p_lo, end=p_hi, compute_dtype=compute_dtype, mode="pretrained", device=device
        )
        bb_g_pre = FrozenHFSlice.from_pretrained_selective(
            g_src, start=g_lo, end=g_hi, compute_dtype=compute_dtype, mode="pretrained", device=device
        )
        bb_p_rs = _load_bin_only_slice(
            p_src, start=p_lo, end=p_hi, compute_dtype=compute_dtype, mode="row_shuffle", shuffle_seed=42, device=device
        )
        bb_g_rs = FrozenHFSlice.from_pretrained_selective(
            g_src, start=g_lo, end=g_hi, compute_dtype=compute_dtype, mode="row_shuffle", shuffle_seed=42, device=device
        )
        try:
            for tk in ("c1a", "c2"):
                task_ev = _make_task(tk, dry=dry, for_train=False)
                p_pre = _load_triangle_model("protgpt2", "pretrained", tk, bb_p_pre, ckpt_dir, calib_map, device, dry)
                g_pre = _load_triangle_model("gpt2_large", "pretrained", tk, bb_g_pre, ckpt_dir, calib_map, device, dry)
                p_rs = _load_triangle_model("protgpt2", "row_shuffle", tk, bb_p_rs, ckpt_dir, calib_map, device, dry)
                g_rs = _load_triangle_model("gpt2_large", "row_shuffle", tk, bb_g_rs, ckpt_dir, calib_map, device, dry)

                by_split: dict[str, Any] = {}
                for sp in (2, 3, 4):
                    by_split[str(sp)] = evaluate_zero_shot_stitch(
                        model_a=p_pre, model_b=g_pre, split_a=sp, split_b=sp,
                        task=task_ev, cal_length=cal_l, test_length=te_l, device=device, n_cal=n_c, n_test=n_t, batch_size=s_bs,
                    )
                best_sp = max(
                    (2, 3, 4),
                    key=lambda s: min(
                        float(by_split[str(s)]["a_to_b"]["normalized_skill"]),
                        float(by_split[str(s)]["b_to_a"]["normalized_skill"]),
                    ),
                )
                rs_st = evaluate_zero_shot_stitch(
                    model_a=p_rs, model_b=g_rs, split_a=best_sp, split_b=best_sp,
                    task=task_ev, cal_length=cal_l, test_length=te_l, device=device, n_cal=n_c, n_test=n_t, batch_size=s_bs,
                )
                tasks_e2a[tk] = {"sweep": by_split, "best_split": int(best_sp), "row_shuffle_stitch": rs_st}

                if tk == "c1a" and not (resume and _is_valid_json(tomo_2a_path)):
                    fit = _fit_task_stitch_map_with_means(
                        p_pre, g_pre, best_sp, best_sp, task_ev, cal_l, n_c, s_bs, device, seed=8720
                    )
                    tomo = _run_svd_and_stats_tomography(
                        model_a=p_pre, model_b=g_pre, split_a=best_sp, split_b=best_sp,
                        S=fit["S"], b=fit["b"], mu_src=fit["mx"], mu_dst=fit["my"],
                        task=task_ev, task_key="c1a", device=device, dry=dry, seed=8821,
                    )
                    _atomic_write_json(tomo_2a_path, _strip_tensors_for_json(tomo))
                del p_pre, g_pre, p_rs, g_rs
                _cleanup_cuda()
        finally:
            del bb_p_pre, bb_g_pre, bb_p_rs, bb_g_rs
            _cleanup_cuda()
            _maybe_evict(g_spec["repo_id"], "gpt2_large", dry=dry, no_evict=no_evict)

        _atomic_write_json(
            edge2a_path,
            _strip_tensors_for_json({
                "phase": "8b_triangle_tomography",
                "edge": "edge_2a_protgpt2_gpt2large",
                "tasks": tasks_e2a,
                "wall_s": round(time.time() - t0, 2),
            }),
        )
        tri_summary["edge_2a"] = str(edge2a_path)
        tomo_summary["edge_2a_c1a"] = str(tomo_2a_path)

    # --- Edge 2b: ProtGPT2 <-> Qwen-7B (C1a, C2) + Tomography (C1a) ---
    edge2b_path = out_dir / "triangle" / "edge_2b.json"
    tomo_2b_path = out_dir / "tomography" / "tomo_edge_2b_c1a.json"
    _check_watchdog(t_start, max_minutes, "8b_edge_2b")
    if resume and _is_valid_json(edge2b_path) and _is_valid_json(tomo_2b_path):
        e2b_data = json.loads(edge2b_path.read_text(encoding="utf-8"))
        for tk in ("c1a", "c2"):
            best_prot_splits[tk] = int(e2b_data["tasks"][tk]["best_prot_split"])
        tri_summary["edge_2b"] = str(edge2b_path)
        tomo_summary["edge_2b_c1a"] = str(tomo_2b_path)
    else:
        print("[Exp8 8b Edge 2b] ProtGPT2 <-> Qwen-7B (C1a, C2)", flush=True)
        t0 = time.time()
        tasks_e2b: dict[str, Any] = {}
        bb_p_pre = _load_bin_only_slice(
            p_src, start=p_lo, end=p_hi, compute_dtype=compute_dtype, mode="pretrained", device=device
        )
        bb_q_pre = FrozenHFSlice.from_pretrained_selective(
            q_src, start=q_lo, end=q_hi, compute_dtype=compute_dtype, mode="pretrained", device=device, revision=q_rev
        )
        bb_p_rs = _load_bin_only_slice(
            p_src, start=p_lo, end=p_hi, compute_dtype=compute_dtype, mode="row_shuffle", shuffle_seed=42, device=device
        )
        bb_q_rs = FrozenHFSlice.from_pretrained_selective(
            q_src, start=q_lo, end=q_hi, compute_dtype=compute_dtype, mode="row_shuffle", shuffle_seed=42, device=device, revision=q_rev
        )
        try:
            for tk in ("c1a", "c2"):
                task_ev = _make_task(tk, dry=dry, for_train=False)
                p_pre = _load_triangle_model("protgpt2", "pretrained", tk, bb_p_pre, ckpt_dir, calib_map, device, dry)
                q_pre = _load_triangle_model("qwen_7b", "pretrained", tk, bb_q_pre, ckpt_dir, calib_map, device, dry)
                p_rs = _load_triangle_model("protgpt2", "row_shuffle", tk, bb_p_rs, ckpt_dir, calib_map, device, dry)
                q_rs = _load_triangle_model("qwen_7b", "row_shuffle", tk, bb_q_rs, ckpt_dir, calib_map, device, dry)

                by_split: dict[str, Any] = {}
                for sp in (2, 3, 4):
                    by_split[str(sp)] = evaluate_zero_shot_stitch(
                        model_a=p_pre, model_b=q_pre, split_a=sp, split_b=4,
                        task=task_ev, cal_length=cal_l, test_length=te_l, device=device, n_cal=n_c, n_test=n_t, batch_size=s_bs,
                    )
                best_ps = max(
                    (2, 3, 4),
                    key=lambda s: min(
                        float(by_split[str(s)]["a_to_b"]["normalized_skill"]),
                        float(by_split[str(s)]["b_to_a"]["normalized_skill"]),
                    ),
                )
                best_prot_splits[tk] = int(best_ps)
                rs_st = evaluate_zero_shot_stitch(
                    model_a=p_rs, model_b=q_rs, split_a=best_ps, split_b=4,
                    task=task_ev, cal_length=cal_l, test_length=te_l, device=device, n_cal=n_c, n_test=n_t, batch_size=s_bs,
                )
                tasks_e2b[tk] = {"sweep": by_split, "best_prot_split": int(best_ps), "qwen_split": 4, "row_shuffle_stitch": rs_st}

                if tk == "c1a" and not (resume and _is_valid_json(tomo_2b_path)):
                    fit = _fit_task_stitch_map_with_means(
                        p_pre, q_pre, best_ps, 4, task_ev, cal_l, n_c, s_bs, device, seed=8730
                    )
                    tomo = _run_svd_and_stats_tomography(
                        model_a=p_pre, model_b=q_pre, split_a=best_ps, split_b=4,
                        S=fit["S"], b=fit["b"], mu_src=fit["mx"], mu_dst=fit["my"],
                        task=task_ev, task_key="c1a", device=device, dry=dry, seed=8831,
                    )
                    _atomic_write_json(tomo_2b_path, _strip_tensors_for_json(tomo))
                del p_pre, q_pre, p_rs, q_rs
                _cleanup_cuda()
        finally:
            del bb_p_pre, bb_q_pre, bb_p_rs, bb_q_rs
            _cleanup_cuda()
            _maybe_evict(q_spec["repo_id"], "qwen_7b", dry=dry, no_evict=no_evict)

        _atomic_write_json(
            edge2b_path,
            _strip_tensors_for_json({
                "phase": "8b_triangle_tomography",
                "edge": "edge_2b_protgpt2_qwen",
                "tasks": tasks_e2b,
                "wall_s": round(time.time() - t0, 2),
            }),
        )
        tri_summary["edge_2b"] = str(edge2b_path)
        tomo_summary["edge_2b_c1a"] = str(tomo_2b_path)

    # --- Edge 3: ProtGPT2 <-> Mamba-7B (Double Crossing!, C1a, C2) + Tomography (C1a) ---
    edge3_path = out_dir / "triangle" / "edge_3.json"
    tomo_3_path = out_dir / "tomography" / "tomo_edge_3_c1a.json"
    _check_watchdog(t_start, max_minutes, "8b_edge_3")
    if resume and _is_valid_json(edge3_path) and _is_valid_json(tomo_3_path):
        tri_summary["edge_3"] = str(edge3_path)
        tomo_summary["edge_3_c1a"] = str(tomo_3_path)
    else:
        print("[Exp8 8b Edge 3] ProtGPT2 <-> Mamba-7B Double Crossing (C1a, C2)", flush=True)
        t0 = time.time()
        tasks_e3: dict[str, Any] = {}

        # Strictly 1 Mamba copy in VRAM at a time: pre -> rand -> rs
        bb_p_pre = _load_bin_only_slice(
            p_src, start=p_lo, end=p_hi, compute_dtype=compute_dtype, mode="pretrained", device=device
        )
        bb_m_pre = FrozenHFSlice.from_pretrained_selective(
            m_src, start=m_lo, end=m_hi, compute_dtype=compute_dtype, mode="pretrained", device=device, revision=m_rev
        )
        try:
            for tk in ("c1a", "c2"):
                task_ev = _make_task(tk, dry=dry, for_train=False)
                ps = best_prot_splits[tk]
                ms = best_mamba_splits[tk]
                p_pre = _load_triangle_model("protgpt2", "pretrained", tk, bb_p_pre, ckpt_dir, calib_map, device, dry)
                m_pre = _load_triangle_model("mamba_7b", "pretrained", tk, bb_m_pre, ckpt_dir, calib_map, device, dry)
                st = evaluate_zero_shot_stitch(
                    model_a=p_pre, model_b=m_pre, split_a=ps, split_b=ms,
                    task=task_ev, cal_length=cal_l, test_length=te_l, device=device, n_cal=n_c, n_test=n_t, batch_size=s_bs,
                )
                tasks_e3[tk] = {"prot_split": ps, "mamba_split": ms, "stitch": st}

                if tk == "c1a" and not (resume and _is_valid_json(tomo_3_path)):
                    fit = _fit_task_stitch_map_with_means(
                        p_pre, m_pre, ps, ms, task_ev, cal_l, n_c, s_bs, device, seed=8740
                    )
                    tomo = _run_svd_and_stats_tomography(
                        model_a=p_pre, model_b=m_pre, split_a=ps, split_b=ms,
                        S=fit["S"], b=fit["b"], mu_src=fit["mx"], mu_dst=fit["my"],
                        task=task_ev, task_key="c1a", device=device, dry=dry, seed=8841,
                    )
                    _atomic_write_json(tomo_3_path, _strip_tensors_for_json(tomo))
                del p_pre, m_pre
                _cleanup_cuda()
        finally:
            del bb_m_pre
            _cleanup_cuda()

        # RandomInit(Mamba) control
        bb_m_rand = FrozenHFSlice.from_pretrained_selective(
            m_src, start=m_lo, end=m_hi, compute_dtype=compute_dtype, mode="random_init",
            shuffle_seed=42, device=device, revision=m_rev,
        )
        try:
            for tk in ("c1a", "c2"):
                task_ev = _make_task(tk, dry=dry, for_train=False)
                p_pre = _load_triangle_model("protgpt2", "pretrained", tk, bb_p_pre, ckpt_dir, calib_map, device, dry)
                m_rand = _load_triangle_model("mamba_7b", "random_init", tk, bb_m_rand, ckpt_dir, calib_map, device, dry)
                tasks_e3[tk]["random_init_mamba_stitch"] = evaluate_zero_shot_stitch(
                    model_a=p_pre, model_b=m_rand, split_a=best_prot_splits[tk], split_b=best_mamba_splits[tk],
                    task=task_ev, cal_length=cal_l, test_length=te_l, device=device, n_cal=n_c, n_test=n_t, batch_size=s_bs,
                )
                del p_pre, m_rand
                _cleanup_cuda()
        finally:
            del bb_m_rand, bb_p_pre
            _cleanup_cuda()

        # RS_stitch control (prot_rs <-> mamba_rs)
        bb_p_rs = _load_bin_only_slice(
            p_src, start=p_lo, end=p_hi, compute_dtype=compute_dtype, mode="row_shuffle", shuffle_seed=42, device=device
        )
        bb_m_rs = FrozenHFSlice.from_pretrained_selective(
            m_src, start=m_lo, end=m_hi, compute_dtype=compute_dtype, mode="row_shuffle",
            shuffle_seed=42, device=device, revision=m_rev,
        )
        try:
            for tk in ("c1a", "c2"):
                task_ev = _make_task(tk, dry=dry, for_train=False)
                p_rs = _load_triangle_model("protgpt2", "row_shuffle", tk, bb_p_rs, ckpt_dir, calib_map, device, dry)
                m_rs = _load_triangle_model("mamba_7b", "row_shuffle", tk, bb_m_rs, ckpt_dir, calib_map, device, dry)
                tasks_e3[tk]["row_shuffle_stitch"] = evaluate_zero_shot_stitch(
                    model_a=p_rs, model_b=m_rs, split_a=best_prot_splits[tk], split_b=best_mamba_splits[tk],
                    task=task_ev, cal_length=cal_l, test_length=te_l, device=device, n_cal=n_c, n_test=n_t, batch_size=s_bs,
                )
                del p_rs, m_rs
                _cleanup_cuda()
        finally:
            del bb_m_rs, bb_p_rs
            _cleanup_cuda()
            _maybe_evict(p_spec["repo_id"], "protgpt2", dry=dry, no_evict=no_evict)
            _maybe_evict(m_spec["repo_id"], "mamba_7b", dry=dry, no_evict=no_evict)

        _atomic_write_json(
            edge3_path,
            _strip_tensors_for_json({
                "phase": "8b_triangle_tomography",
                "edge": "edge_3_protgpt2_mamba",
                "tasks": tasks_e3,
                "wall_s": round(time.time() - t0, 2),
            }),
        )
        tri_summary["edge_3"] = str(edge3_path)
        tomo_summary["edge_3_c1a"] = str(tomo_3_path)

    return {"triangle": tri_summary, "tomography": tomo_summary}


# ---------------------------------------------------------------------------
# CLI & Main Entrypoint
# ---------------------------------------------------------------------------

def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Experiment 8 Master Runner: English Rosetta Stone, Cross-World Triangle, & SVD Tomography"
    )
    p.add_argument("--out-dir", type=str, default="studies/borrowed_geometry/results/exp8_full")
    p.add_argument(
        "--phase",
        type=str,
        default="all",
        choices=["8a_rosetta", "8b_triangle_tomography", "all"],
    )
    p.add_argument("--resume", action="store_true", help="Skip already-written valid JSON/cache/ckpt files")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--dtype", type=str, default="bfloat16", choices=list(DTYPE_MAP))
    p.add_argument("--ckpt-dir", type=str, default=None, help="Checkpoint dir (defaults to <out-dir>/ckpts)")
    p.add_argument("--cache-dir", type=str, default=None, help="English cache dir (defaults to <out-dir>/eng_cache)")
    p.add_argument(
        "--corpus-path",
        type=str,
        default="studies/borrowed_geometry/data/rosetta_wikitext_320.jsonl",
    )
    p.add_argument(
        "--max-minutes",
        type=float,
        default=175.0,
        help="Hard wall-clock watchdog in minutes (exits cleanly with partial summary)",
    )
    p.add_argument("--dryrun-synthetic", action="store_true", help="Fast CPU synthetic dry-run for smoke testing")
    p.add_argument("--no-evict", action="store_true", help="Disable automatic HF cache eviction")
    return p.parse_args(argv)


def run_exp8(args: argparse.Namespace) -> dict[str, Any]:
    phases = ALL_PHASES if args.phase == "all" else (args.phase,)
    out_dir = Path(args.out_dir)
    ckpt_dir = Path(args.ckpt_dir) if args.ckpt_dir else (out_dir / "ckpts")
    cache_dir = Path(args.cache_dir) if args.cache_dir else (out_dir / "eng_cache")
    corpus_path = Path(args.corpus_path)

    for sub in ("probes", "rosetta", "triangle", "tomography"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    compute_dtype = torch.float32 if (args.dryrun_synthetic and device.type == "cpu") else DTYPE_MAP[args.dtype]

    tmp_ctx = tempfile.TemporaryDirectory(prefix="exp8_synth_") if args.dryrun_synthetic else None
    synth_reg = _SyntheticModelRegistry(Path(tmp_ctx.name)) if tmp_ctx is not None else None
    t_all = time.time()

    summary: dict[str, Any] = {
        "phase_requested": args.phase,
        "device": args.device,
        "dtype": str(compute_dtype),
        "max_minutes": float(args.max_minutes),
        "dryrun_synthetic": bool(args.dryrun_synthetic),
        "stopped_by_watchdog": False,
        "results": {},
    }
    try:
        for phase in phases:
            _check_watchdog(t_all, float(args.max_minutes), f"phase_{phase}")
            if phase == "8a_rosetta":
                summary["results"][phase] = run_phase_8a(
                    out_dir=out_dir,
                    ckpt_dir=ckpt_dir,
                    cache_dir=cache_dir,
                    corpus_path=corpus_path,
                    device=device,
                    compute_dtype=compute_dtype,
                    dry=bool(args.dryrun_synthetic),
                    resume=bool(args.resume),
                    no_evict=bool(args.no_evict),
                    synth_reg=synth_reg,
                    t_start=t_all,
                    max_minutes=float(args.max_minutes),
                )
            elif phase == "8b_triangle_tomography":
                summary["results"][phase] = run_phase_8b(
                    out_dir=out_dir,
                    ckpt_dir=ckpt_dir,
                    cache_dir=cache_dir,
                    device=device,
                    compute_dtype=compute_dtype,
                    dry=bool(args.dryrun_synthetic),
                    resume=bool(args.resume),
                    no_evict=bool(args.no_evict),
                    synth_reg=synth_reg,
                    t_start=t_all,
                    max_minutes=float(args.max_minutes),
                )
    except _WatchdogExceeded as exc:
        print(f"[Exp8 WATCHDOG] {exc}", flush=True)
        summary["stopped_by_watchdog"] = True
        summary["watchdog_message"] = str(exc)
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()
        _cleanup_cuda()

    summary["wall_s"] = round(time.time() - t_all, 2)
    _atomic_write_json(out_dir / "summary.json", summary)
    return summary


if __name__ == "__main__":
    run_exp8(parse_args())
