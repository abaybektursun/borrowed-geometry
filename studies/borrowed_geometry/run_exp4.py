"""Experiment 4 runner: Scale Law of Borrowed Geometry (0.5B -> 32B across Qwen2.5, Gemma 4, Mistral).

Modular, phase-resumable, zero-copy streamed runner across 6 phases:
  - ``4a_qwen_small``    : L4-A/L4-B analytical baselines + 4L MT-RoPE-RandPos anchors +
                           Qwen2.5-0.5B & Qwen2.5-1.5B (+ C1a mechanistic suite).
  - ``4b_qwen_7b_14b``   : Qwen2.5-7B (Exp 3 probe reuse, L10-15 pure linear, missing 2hop/L4-A/L4-B)
                           + Qwen2.5-14B (H=5120 width twin of 32B).
  - ``4c_qwen_32b``      : Qwen2.5-32B (64L, H=5120): core 6L, row_shuffle, Q-proj(2048),
                           16L (25% depth) delocalization, and C1a + L4-B mechanistic suites.
  - ``4d_gemma4_12b``    : google/gemma-4-12B (gemma4_unified, 48L, H=3840) core 6L + row_shuffle.
  - ``4e_gemma4_31b``    : google/gemma-4-31B (gemma4, 60L, H=5376): core 6L, row_shuffle,
                           conditional L25-30 archive bridge, Q-proj(2048), 15L (25% depth),
                           and heterogeneous head_dim=256/512 mechanistic suites (1A + C1a).
  - ``4f_mistral_shift`` : Mistral-7B-v0.1 explicit L15-20 slice (enclosing L17H22 -> L18H2/H0)
                           with L15 calibration, 1A training, and discrete alignment + ablation.

Memory & disk discipline:
  - Never loads a full 12B/14B/31B/32B model into RAM/VRAM.
  - Uses zero-copy safetensors streaming for parity, full-depth English head probing,
    calibration, and selective slice extraction (holding at most ONE FrozenHFSlice at a time).
  - Optional ``--cleanup-hf-cache`` evicts each model's HF Hub + xet cache immediately after
    that model completes so disk usage stays bounded (< 70 GB) on cloud EBS volumes.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file
from transformers import (
    AutoConfig,
    AutoTokenizer,
    MistralConfig,
    MistralForCausalLM,
    Qwen2Config,
    Qwen2ForCausalLM,
)
try:
    from transformers import (
        Gemma4Config,
        Gemma4ForConditionalGeneration,
        Gemma4TextConfig,
        Gemma4UnifiedConfig,
        Gemma4UnifiedForConditionalGeneration,
        Gemma4UnifiedTextConfig,
    )
except ImportError:
    Gemma4Config = None  # type: ignore[assignment]
    Gemma4ForConditionalGeneration = None  # type: ignore[assignment]
    Gemma4TextConfig = None  # type: ignore[assignment]
    Gemma4UnifiedConfig = None  # type: ignore[assignment]
    Gemma4UnifiedForConditionalGeneration = None  # type: ignore[assignment]
    Gemma4UnifiedTextConfig = None  # type: ignore[assignment]

from studies.borrowed_geometry.lib.backbones import (
    CALIBRATION_TEXTS,
    FrozenHFSlice,
    InputStatsMatcher,
    RoPETransformer,
    _SafetensorsCheckpoint,
    calibrate_layer_stats_streamed,
    evict_hf_model_cache,
    verify_slice_parity_real_weights,
)
from studies.borrowed_geometry.lib.mechanistic import (
    probe_continuous_task_attention,
    probe_english_heads_streamed,
    probe_task_attention_alignment,
    run_causal_head_ablation,
    select_circuit_slice,
)
from studies.borrowed_geometry.lib.tasks import (
    AssociativeRecallTask,
    InContextBilinearRegressionTask,
    InContextLinearRegressionTask,
    InContextNonlinearRegressionTask,
    InContextSwitchingLDSTask,
    JointMultiHopTask,
    RealRotatedTabularTask,
    eval_l4_bilinear_analytical_baselines,
    eval_l4_slds_analytical_baselines,
    eval_l4_slds_model_regimes,
    load_california_housing_splits,
    load_sklearn_tabular_splits,
    preprocess_tabular_splits,
)
from studies.borrowed_geometry.lib.transfer import (
    LinearTransferModel,
    TrainConfig,
    evaluate_lengths,
    train_transfer,
)
from studies.borrowed_geometry.run_exp1 import (
    DTYPE_MAP,
    _atomic_write_json,
    _extract_rope_base,
)
from studies.borrowed_geometry.run_exp2 import _MockTokenizer

ALL_PHASES: tuple[str, ...] = (
    "4a_qwen_small",
    "4b_qwen_7b_14b",
    "4c_qwen_32b",
    "4d_gemma4_12b",
    "4e_gemma4_31b",
    "4f_mistral_shift",
)
REAL_DATASETS: tuple[str, ...] = ("cal_housing", "diabetes", "breast_cancer")
BORDERLINE_DOCK_MODELS: frozenset[str] = frozenset({"qwen_0p5b", "gemma4_12b", "gemma4_31b"})


# ---------------------------------------------------------------------------
# Pre-registered Auto-Docking Rule
# ---------------------------------------------------------------------------

def compute_auto_docking(
    mean_ref: torch.Tensor,
    std_ref: torch.Tensor,
    layer_idx: int,
) -> tuple[dict[str, Any], bool]:
    """Compute entry-layer residual stats and apply the pre-registered auto-docking rule.

    Rule: ``use_stats = (std_median < 0.25 and r_out <= 15.0)`` where
    ``r_out = std_max / max(std_median, 1e-8)``.
    """
    std_f = std_ref.detach().float()
    mean_f = mean_ref.detach().float()
    std_mean = float(std_f.mean().item())
    std_median = float(std_f.median().item())
    std_max = float(std_f.max().item())
    mean_abs = float(mean_f.abs().mean().item())
    r_out = float(std_max / max(std_median, 1e-8))
    auto_use_stats = bool(std_median < 0.25 and r_out <= 15.0)
    stats = {
        "layer_idx": int(layer_idx),
        "mean_abs": mean_abs,
        "std_mean": std_mean,
        "std_median": std_median,
        "std_max": std_max,
        "r_out": r_out,
    }
    return stats, auto_use_stats


# ---------------------------------------------------------------------------
# Tabular & Task helpers
# ---------------------------------------------------------------------------

def _make_synthetic_tabular_splits(seed: int, raw_dim: int) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    n_train, n_test = 160, 96
    x_tr = torch.randn(n_train, raw_dim, generator=gen, dtype=torch.float64)
    x_te = torch.randn(n_test, raw_dim, generator=gen, dtype=torch.float64)
    w = torch.randn(raw_dim, generator=gen, dtype=torch.float64) / (raw_dim ** 0.5)
    y_tr = x_tr @ w + 0.25 * torch.sin(x_tr[:, 0]) + 0.25 * torch.randn(n_train, generator=gen, dtype=torch.float64)
    y_te = x_te @ w + 0.25 * torch.sin(x_te[:, 0]) + 0.25 * torch.randn(n_test, generator=gen, dtype=torch.float64)
    x_tr_p, y_tr_p, x_te_p, y_te_p = preprocess_tabular_splits(x_tr, y_tr, x_te, y_te, target_dim=8)
    return {"train": (x_tr_p, y_tr_p), "test": (x_te_p, y_te_p)}


def _load_tabular_bundle(dry: bool) -> dict[str, dict[str, tuple[torch.Tensor, torch.Tensor]]]:
    if dry:
        return {
            "cal_housing": _make_synthetic_tabular_splits(seed=4001, raw_dim=8),
            "diabetes": _make_synthetic_tabular_splits(seed=4002, raw_dim=10),
            "breast_cancer": _make_synthetic_tabular_splits(seed=4003, raw_dim=16),
        }
    return {
        "cal_housing": load_california_housing_splits(),
        "diabetes": load_sklearn_tabular_splits("diabetes"),
        "breast_cancer": load_sklearn_tabular_splits("breast_cancer"),
    }


def _make_task(
    task_kind: str,
    tabular: dict[str, dict[str, tuple[torch.Tensor, torch.Tensor]]] | None = None,
    split: str = "test",
) -> Any:
    if task_kind == "assoc_recall":
        return AssociativeRecallTask(num_bits=8, unique_keys=True)
    if task_kind == "joint_multihop":
        return JointMultiHopTask(num_bits=8, hop2_prob=0.5)
    if task_kind == "c1_linear":
        return InContextLinearRegressionTask(d=8, noise_std=0.1)
    if task_kind == "c1_nonlinear":
        return InContextNonlinearRegressionTask(d=4, hidden=16, noise_std=0.1)
    if task_kind == "l4a_slds":
        return InContextSwitchingLDSTask(d=4, rho=0.98, p_sw=0.10)
    if task_kind == "l4b_bilinear":
        return InContextBilinearRegressionTask(d=4, noise_std=0.1)
    if task_kind in REAL_DATASETS:
        assert tabular is not None, f"tabular bundle required for {task_kind}"
        x_tr, y_tr = tabular[task_kind]["train"]
        w_tr = torch.linalg.lstsq(x_tr.double(), y_tr.double().unsqueeze(-1)).solution
        resid = y_tr.double() - (x_tr.double() @ w_tr).squeeze(-1)
        r2_tr = max(
            0.05,
            min(
                0.99,
                1.0 - float((resid * resid).mean().item()) / max(float((y_tr.double() ** 2).mean().item()), 1e-8),
            ),
        )
        eff_noise_std = math.sqrt((1.0 - r2_tr) / r2_tr)
        x_s, y_s = tabular[task_kind][split]
        return RealRotatedTabularTask(x_s, y_s, name=f"{task_kind}_{split}", noise_std=eff_noise_std)
    raise ValueError(f"Unknown task_kind: {task_kind!r}")


def _task_loss_kind(task_kind: str) -> str:
    return "bce" if task_kind in ("assoc_recall", "joint_multihop") else "mse"


def _make_train_cfg(
    task_kind: str,
    dry: bool,
    batch_size: int,
    seed: int = 42,
    rand_pos_max: int = 0,
    save_ckpt_path: Path | None = None,
) -> TrainConfig:
    bs = min(batch_size, 4) if dry else batch_size
    eval_n, eval_bs = (8, 4) if dry else (512, 64)
    loss_kind = _task_loss_kind(task_kind)

    if task_kind == "assoc_recall":
        steps, min_l, max_l = 4000, 2, 8
        eval_ls: tuple[int, ...] = (4, 8) if dry else (4, 8, 12, 20, 30, 60)
    elif task_kind == "joint_multihop":
        steps, min_l, max_l = 6000, 2, 6
        eval_ls = (4, 6) if dry else (4, 6, 12, 20, 30)
    elif task_kind == "c1_linear":
        steps, min_l, max_l = 5000, 4, 16
        eval_ls = (8, 16) if dry else (8, 16, 32, 64)
    elif task_kind == "c1_nonlinear":
        steps, min_l, max_l = 4000, 4, 16
        eval_ls = (8, 16) if dry else (8, 16, 32, 64)
    elif task_kind == "l4a_slds":
        steps = 5000
        min_l, max_l = (8, 12) if dry else (24, 32)
        eval_ls = (8, 16) if dry else (16, 32, 64, 128)
    elif task_kind == "l4b_bilinear":
        steps = 4500
        min_l, max_l = (4, 8) if dry else (8, 24)
        eval_ls = (8, 16) if dry else (16, 32, 64)
    else:
        raise ValueError(f"Unsupported task_kind for TrainConfig: {task_kind!r}")

    total_steps = 3 if dry else steps
    rp = min(rand_pos_max, 32) if (dry and rand_pos_max > 0) else rand_pos_max
    return TrainConfig(
        seed=seed,
        total_steps=total_steps,
        batch_size=bs,
        lr=1e-3,
        warmup_steps=1 if dry else min(500, max(1, total_steps // 10)),
        train_min_len=min_l,
        train_max_len=max_l,
        eval_lengths=eval_ls,
        eval_every=3 if dry else min(1000, total_steps),
        eval_samples_per_length=eval_n,
        eval_batch_size=eval_bs,
        log_every=2 if dry else min(500, total_steps),
        rand_pos_max=rp,
        loss_kind=loss_kind,
        save_checkpoint_path=str(save_ckpt_path) if save_ckpt_path is not None else None,
    )


# ---------------------------------------------------------------------------
# Checkpoint & calibration tensor helpers
# ---------------------------------------------------------------------------

def _atomic_save_pt(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _load_model_from_ckpt(
    backbone: torch.nn.Module,
    task: Any,
    ckpt_path: Path,
    loss_kind: str,
    use_stats_matcher: bool,
) -> LinearTransferModel:
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Expected trainable checkpoint at {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sm: InputStatsMatcher | None = None
    if use_stats_matcher:
        bufs = ckpt.get("stats_matcher_buffers", {})
        if "mean_ref" not in bufs or "std_ref" not in bufs:
            raise KeyError(f"Checkpoint {ckpt_path} missing stats_matcher_buffers")
        sm = InputStatsMatcher(bufs["mean_ref"], bufs["std_ref"], learnable_affine=True)
    model = LinearTransferModel(
        backbone=backbone,
        input_dim=task.input_dim,
        output_dim=task.output_dim,
        stats_matcher=sm,
        loss_kind=loss_kind,
        proj_dim=ckpt.get("proj_dim"),
        proj_seed=int(ckpt.get("proj_seed", 12345)),
    )
    model.load_trainable_state_dict(ckpt["trainable_state_dict"])
    return model


# ---------------------------------------------------------------------------
# Synthetic dryrun safetensors builder (exercises 100% of zero-copy streaming!)
# ---------------------------------------------------------------------------

def _save_hf_safetensors(model: torch.nn.Module, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    model.config.save_pretrained(out_dir)
    sd = {k: v.detach().cpu().contiguous().clone() for k, v in model.state_dict().items()}
    save_file(sd, str(out_dir / "model.safetensors"))
    return out_dir


def _build_synthetic_model_dir(
    tag: str,
    arch: str,
    seed: int,
    base_tmp: Path,
) -> tuple[Path, _MockTokenizer]:
    torch.manual_seed(seed)
    if arch == "qwen2":
        cfg = Qwen2Config(
            vocab_size=128,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=7,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=256,
            rope_theta=1_000_000.0,
        )
        m: torch.nn.Module = Qwen2ForCausalLM(cfg).eval()
        tok = _MockTokenizer(vocab_size=128, bos_token_id=None, eos_token_id=2)
    elif arch == "mistral":
        cfg = MistralConfig(
            vocab_size=128,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=7,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=256,
            sliding_window=16,
            rope_theta=10_000.0,
        )
        m = MistralForCausalLM(cfg).eval()
        tok = _MockTokenizer(vocab_size=128, bos_token_id=1, eos_token_id=2)
    elif arch == "gemma4_unified":
        tcfg = Gemma4UnifiedTextConfig(
            vocab_size=128,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=6,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            global_head_dim=32,
            sliding_window=16,
            layer_types=[
                "sliding_attention",
                "full_attention",
                "sliding_attention",
                "full_attention",
                "sliding_attention",
                "full_attention",
            ],
        )
        m = Gemma4UnifiedForConditionalGeneration(
            Gemma4UnifiedConfig(text_config=tcfg, vision_config=None, audio_config=None)
        ).eval()
        with torch.no_grad():
            for i, lyr in enumerate(m.model.language_model.layers):
                lyr.layer_scalar.fill_(0.85 + 0.03 * i)
        tok = _MockTokenizer(vocab_size=128, bos_token_id=1, eos_token_id=2)
    elif arch == "gemma4":
        tcfg = Gemma4TextConfig(
            vocab_size=128,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=6,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            global_head_dim=32,
            hidden_size_per_layer_input=0,
            sliding_window=16,
            layer_types=[
                "sliding_attention",
                "full_attention",
                "sliding_attention",
                "full_attention",
                "sliding_attention",
                "full_attention",
            ],
        )
        m = Gemma4ForConditionalGeneration(
            Gemma4Config(text_config=tcfg, vision_config=None, audio_config=None)
        ).eval()
        with torch.no_grad():
            for i, lyr in enumerate(m.model.language_model.layers):
                lyr.layer_scalar.fill_(0.80 + 0.04 * i)
        tok = _MockTokenizer(vocab_size=128, bos_token_id=1, eos_token_id=2)
    else:
        raise ValueError(f"Unsupported synthetic arch: {arch!r}")

    ckpt_dir = _save_hf_safetensors(m, base_tmp / tag)
    del m
    return ckpt_dir, tok


# ---------------------------------------------------------------------------
# Model & Phase Specifications
# ---------------------------------------------------------------------------

def _model_specs(dry: bool) -> dict[str, dict[str, Any]]:
    return {
        "qwen_0p5b": {
            "tag": "qwen_0p5b",
            "phase": "4a_qwen_small",
            "repo_id": "Qwen/Qwen2.5-0.5B",
            "arch": "qwen2",
            "synth_seed": 4101,
            "parity_layers": [0, 1],
            "probe_passages": 4 if dry else 64,
            "explicit_slice": None,
            "deep_slice_len": None,
            "explicit_use_stats": None,
            "reuse_exp3_probe": None,
            "bridge_cfg": None,
            "core_arms": [
                {"name": "qwen_0p5b_1a", "task_kind": "assoc_recall", "is_1a": True},
                {"name": "qwen_0p5b_2hop", "task_kind": "joint_multihop"},
                {"name": "qwen_0p5b_c1a", "task_kind": "c1_linear", "zs_tabular": True, "save_ckpt": "qwen_0p5b_c1a.pt"},
                {"name": "qwen_0p5b_c1c", "task_kind": "c1_nonlinear"},
                {"name": "qwen_0p5b_l4a_slds", "task_kind": "l4a_slds"},
                {"name": "qwen_0p5b_l4b_bilinear", "task_kind": "l4b_bilinear"},
            ],
            "row_shuffle_arms": [
                {"name": "qwen_0p5b_c1a_row_shuffle", "task_kind": "c1_linear"},
            ],
            "deep_arms": [],
            "mech_suites": [],
        },
        "qwen_1p5b": {
            "tag": "qwen_1p5b",
            "phase": "4a_qwen_small",
            "repo_id": "Qwen/Qwen2.5-1.5B",
            "arch": "qwen2",
            "synth_seed": 4102,
            "parity_layers": [0, 1],
            "probe_passages": 4 if dry else 64,
            "explicit_slice": None,
            "deep_slice_len": None,
            "explicit_use_stats": None,
            "reuse_exp3_probe": None,
            "bridge_cfg": None,
            "core_arms": [
                {"name": "qwen_1p5b_1a", "task_kind": "assoc_recall", "is_1a": True},
                {"name": "qwen_1p5b_2hop", "task_kind": "joint_multihop"},
                {"name": "qwen_1p5b_c1a", "task_kind": "c1_linear", "zs_tabular": True, "save_ckpt": "qwen_1p5b_c1a.pt"},
                {"name": "qwen_1p5b_c1c", "task_kind": "c1_nonlinear"},
                {"name": "qwen_1p5b_l4a_slds", "task_kind": "l4a_slds"},
                {"name": "qwen_1p5b_l4b_bilinear", "task_kind": "l4b_bilinear"},
            ],
            "row_shuffle_arms": [
                {"name": "qwen_1p5b_c1a_row_shuffle", "task_kind": "c1_linear"},
            ],
            "deep_arms": [],
            "mech_suites": [
                {
                    "name": "c1a_qwen_1p5b_mech",
                    "kind": "cont_plus_ablate",
                    "task_kind": "c1_linear",
                    "probe_task_kind": "c1_linear",
                    "ckpt": "qwen_1p5b_c1a.pt",
                    "ab_lengths": [16, 32, 64],
                    "ab_ks": (1, 2, 4, 8),
                },
            ],
        },
        "qwen_7b": {
            "tag": "qwen_7b",
            "phase": "4b_qwen_7b_14b",
            "repo_id": "Qwen/Qwen2.5-7B",
            "arch": "qwen2",
            "synth_seed": 4201,
            "parity_layers": [0, 1],
            "probe_passages": 4 if dry else 64,
            "explicit_slice": (2, 3) if dry else (10, 15),
            "deep_slice_len": None,
            "explicit_use_stats": False,
            "reuse_exp3_probe": "qwen_english_probe.json",
            "bridge_cfg": None,
            "core_arms": [
                {"name": "qwen_7b_2hop", "task_kind": "joint_multihop"},
                {"name": "qwen_7b_l4a_slds", "task_kind": "l4a_slds"},
                {"name": "qwen_7b_l4b_bilinear", "task_kind": "l4b_bilinear"},
            ],
            "row_shuffle_arms": [],
            "deep_arms": [],
            "mech_suites": [],
        },
        "qwen_14b": {
            "tag": "qwen_14b",
            "phase": "4b_qwen_7b_14b",
            "repo_id": "Qwen/Qwen2.5-14B",
            "arch": "qwen2",
            "synth_seed": 4202,
            "parity_layers": [0, 1],
            "probe_passages": 4 if dry else 64,
            "explicit_slice": None,
            "deep_slice_len": None,
            "explicit_use_stats": None,
            "reuse_exp3_probe": None,
            "bridge_cfg": None,
            "core_arms": [
                {"name": "qwen_14b_1a", "task_kind": "assoc_recall", "is_1a": True},
                {"name": "qwen_14b_2hop", "task_kind": "joint_multihop"},
                {"name": "qwen_14b_c1a", "task_kind": "c1_linear", "zs_tabular": True, "save_ckpt": "qwen_14b_c1a.pt"},
                {"name": "qwen_14b_c1c", "task_kind": "c1_nonlinear"},
                {"name": "qwen_14b_l4a_slds", "task_kind": "l4a_slds"},
                {"name": "qwen_14b_l4b_bilinear", "task_kind": "l4b_bilinear"},
            ],
            "row_shuffle_arms": [
                {"name": "qwen_14b_c1a_row_shuffle", "task_kind": "c1_linear"},
            ],
            "deep_arms": [],
            "mech_suites": [],
        },
        "qwen_32b": {
            "tag": "qwen_32b",
            "phase": "4c_qwen_32b",
            "repo_id": "Qwen/Qwen2.5-32B",
            "arch": "qwen2",
            "synth_seed": 4301,
            "parity_layers": [0, 1],
            "probe_passages": 4 if dry else 32,
            "explicit_slice": None,
            "deep_slice_len": 4 if dry else 16,
            "explicit_use_stats": None,
            "reuse_exp3_probe": None,
            "bridge_cfg": None,
            "core_arms": [
                {"name": "qwen_32b_1a", "task_kind": "assoc_recall", "is_1a": True},
                {"name": "qwen_32b_2hop", "task_kind": "joint_multihop"},
                {"name": "qwen_32b_c1a", "task_kind": "c1_linear", "zs_tabular": True, "save_ckpt": "qwen_32b_c1a.pt"},
                {"name": "qwen_32b_c1c", "task_kind": "c1_nonlinear"},
                {"name": "qwen_32b_l4a_slds", "task_kind": "l4a_slds"},
                {"name": "qwen_32b_l4b_bilinear", "task_kind": "l4b_bilinear", "save_ckpt": "qwen_32b_l4b_bilinear.pt"},
                # Anti-confound Q-proj(2048)
                {"name": "qwen_32b_c1a_qproj", "task_kind": "c1_linear", "proj_dim": 32 if dry else 2048,
                 "zs_tabular": True, "save_ckpt": "qwen_32b_c1a_qproj.pt"},
                {"name": "qwen_32b_2hop_qproj", "task_kind": "joint_multihop", "proj_dim": 32 if dry else 2048},
                {"name": "qwen_32b_l4a_qproj", "task_kind": "l4a_slds", "proj_dim": 32 if dry else 2048},
                {"name": "qwen_32b_l4b_qproj", "task_kind": "l4b_bilinear", "proj_dim": 32 if dry else 2048},
            ],
            "row_shuffle_arms": [
                {"name": "qwen_32b_c1a_row_shuffle", "task_kind": "c1_linear"},
                {"name": "qwen_32b_l4a_row_shuffle", "task_kind": "l4a_slds"},
                {"name": "qwen_32b_l4b_row_shuffle", "task_kind": "l4b_bilinear"},
            ],
            "deep_arms": [
                {"name": "qwen_32b_2hop_16L", "task_kind": "joint_multihop"},
                {"name": "qwen_32b_l4a_16L", "task_kind": "l4a_slds"},
                {"name": "qwen_32b_l4b_16L", "task_kind": "l4b_bilinear"},
            ],
            "mech_suites": [
                {
                    "name": "c1a_qwen_32b_mech",
                    "kind": "cont_plus_ablate",
                    "task_kind": "c1_linear",
                    "probe_task_kind": "c1_linear",
                    "ckpt": "qwen_32b_c1a.pt",
                    "ab_lengths": [16, 32, 64],
                    "ab_ks": (1, 2, 4, 8),
                },
                {
                    "name": "l4b_qwen_32b_mech",
                    "kind": "ablate_only",
                    "task_kind": "l4b_bilinear",
                    "ckpt": "qwen_32b_l4b_bilinear.pt",
                    "ab_lengths": [16, 32, 64],
                    "ab_ks": (1, 2, 4, 8),
                },
            ],
        },
        "gemma4_12b": {
            "tag": "gemma4_12b",
            "phase": "4d_gemma4_12b",
            "repo_id": "google/gemma-4-12B",
            "arch": "gemma4_unified",
            "synth_seed": 4401,
            "parity_layers": [4, 5],
            "probe_passages": 4 if dry else 64,
            "explicit_slice": None,
            "deep_slice_len": None,
            "explicit_use_stats": None,
            "reuse_exp3_probe": None,
            "bridge_cfg": None,
            "core_arms": [
                {"name": "gemma4_12b_1a", "task_kind": "assoc_recall", "is_1a": True},
                {"name": "gemma4_12b_2hop", "task_kind": "joint_multihop"},
                {"name": "gemma4_12b_c1a", "task_kind": "c1_linear", "zs_tabular": True, "save_ckpt": "gemma4_12b_c1a.pt"},
                {"name": "gemma4_12b_c1c", "task_kind": "c1_nonlinear"},
                {"name": "gemma4_12b_l4a_slds", "task_kind": "l4a_slds"},
                {"name": "gemma4_12b_l4b_bilinear", "task_kind": "l4b_bilinear"},
            ],
            "row_shuffle_arms": [
                {"name": "gemma4_12b_c1a_row_shuffle", "task_kind": "c1_linear"},
            ],
            "deep_arms": [],
            "mech_suites": [],
        },
        "gemma4_31b": {
            "tag": "gemma4_31b",
            "phase": "4e_gemma4_31b",
            "repo_id": "google/gemma-4-31B",
            "arch": "gemma4",
            "synth_seed": 4501,
            "parity_layers": [4, 5],
            "probe_passages": 4 if dry else 32,
            "explicit_slice": None,
            "deep_slice_len": 4 if dry else 15,
            "explicit_use_stats": None,
            "reuse_exp3_probe": None,
            "bridge_cfg": {
                "overlap_range": (4, 5) if dry else (25, 27),
                "slice": (4, 5) if dry else (25, 30),
                "arms": [
                    {"name": "gemma4_31b_L25_30_1a", "task_kind": "assoc_recall"},
                    {"name": "gemma4_31b_L25_30_c1a", "task_kind": "c1_linear",
                     "zs_tabular": True, "save_ckpt": "gemma4_31b_L25_30_c1a.pt"},
                ],
            },
            "core_arms": [
                {"name": "gemma4_31b_1a", "task_kind": "assoc_recall", "is_1a": True, "save_ckpt": "gemma4_31b_1a.pt"},
                {"name": "gemma4_31b_2hop", "task_kind": "joint_multihop"},
                {"name": "gemma4_31b_c1a", "task_kind": "c1_linear", "zs_tabular": True, "save_ckpt": "gemma4_31b_c1a.pt"},
                {"name": "gemma4_31b_c1c", "task_kind": "c1_nonlinear"},
                {"name": "gemma4_31b_l4a_slds", "task_kind": "l4a_slds"},
                {"name": "gemma4_31b_l4b_bilinear", "task_kind": "l4b_bilinear"},
                # Anti-confound Q-proj(2048)
                {"name": "gemma4_31b_c1a_qproj", "task_kind": "c1_linear", "proj_dim": 32 if dry else 2048,
                 "zs_tabular": True, "save_ckpt": "gemma4_31b_c1a_qproj.pt"},
                {"name": "gemma4_31b_l4b_qproj", "task_kind": "l4b_bilinear", "proj_dim": 32 if dry else 2048},
            ],
            "row_shuffle_arms": [
                {"name": "gemma4_31b_c1a_row_shuffle", "task_kind": "c1_linear"},
                {"name": "gemma4_31b_l4a_row_shuffle", "task_kind": "l4a_slds"},
                {"name": "gemma4_31b_l4b_row_shuffle", "task_kind": "l4b_bilinear"},
            ],
            "deep_arms": [
                {"name": "gemma4_31b_2hop_15L", "task_kind": "joint_multihop"},
                {"name": "gemma4_31b_l4a_15L", "task_kind": "l4a_slds"},
                {"name": "gemma4_31b_l4b_15L", "task_kind": "l4b_bilinear"},
            ],
            "mech_suites": [
                {
                    "name": "gemma4_31b_1a_mech",
                    "kind": "discrete_plus_ablate",
                    "task_kind": "assoc_recall",
                    "ckpt": "winning_1a",
                    "ab_lengths": [4, 8, 30, 60],
                    "ab_ks": (1, 2, 4, 8),
                },
                {
                    "name": "c1a_gemma4_31b_mech",
                    "kind": "cont_plus_ablate",
                    "task_kind": "c1_linear",
                    "probe_task_kind": "c1_linear",
                    "ckpt": "gemma4_31b_c1a.pt",
                    "ab_lengths": [16, 32, 64],
                    "ab_ks": (1, 2, 4, 8),
                },
            ],
        },
        "mistral_shift": {
            "tag": "mistral_shift",
            "phase": "4f_mistral_shift",
            "repo_id": "mistralai/Mistral-7B-v0.1",
            "arch": "mistral",
            "synth_seed": 4601,
            "parity_layers": [0, 1],
            "probe_passages": 4 if dry else 64,
            "explicit_slice": (3, 4) if dry else (15, 20),
            "deep_slice_len": None,
            "explicit_use_stats": True,
            "reuse_exp3_probe": "mistral_english_probe.json",
            "bridge_cfg": None,
            "core_arms": [
                {
                    "name": "mistral_L15_20_1a_mid_stats",
                    "task_kind": "assoc_recall",
                    "is_1a": True,
                    "save_ckpt": "mistral_L15_20_1a_mid_stats.pt",
                },
            ],
            "row_shuffle_arms": [],
            "deep_arms": [],
            "mech_suites": [
                {
                    "name": "mistral_L15_20_1a_mech",
                    "kind": "discrete_plus_ablate",
                    "task_kind": "assoc_recall",
                    "ckpt": "mistral_L15_20_1a_mid_stats.pt",
                    "ab_lengths": [4, 8, 30, 60],
                    "ab_ks": (1, 2, 4, 8),
                },
            ],
        },
    }


def _phase_models(phase: str) -> list[str]:
    mapping = {
        "4a_qwen_small": ["qwen_0p5b", "qwen_1p5b"],
        "4b_qwen_7b_14b": ["qwen_7b", "qwen_14b"],
        "4c_qwen_32b": ["qwen_32b"],
        "4d_gemma4_12b": ["gemma4_12b"],
        "4e_gemma4_31b": ["gemma4_31b"],
        "4f_mistral_shift": ["mistral_shift"],
    }
    return mapping[phase]


# ---------------------------------------------------------------------------
# Streamed per-model preparation
# ---------------------------------------------------------------------------

def _get_or_calibrate_stats(
    tag: str,
    snapshot_dir: Path,
    tokenizer: Any,
    layer_idx: int,
    out_dir: Path,
    device: torch.device,
    compute_dtype: torch.dtype,
    dry: bool,
    resume: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    cache_path = out_dir / "probes" / f"{tag}_calib_L{layer_idx}.pt"
    if resume and cache_path.exists():
        blob = torch.load(cache_path, map_location="cpu", weights_only=False)
        return blob["mean_ref"].float(), blob["std_ref"].float()
    texts = CALIBRATION_TEXTS[:4] if dry else CALIBRATION_TEXTS
    t0 = time.time()
    mean_ref, std_ref = calibrate_layer_stats_streamed(
        model_id_or_dir=snapshot_dir,
        tokenizer=tokenizer,
        layer_idx=layer_idx,
        device=device,
        compute_dtype=compute_dtype,
        texts=texts,
        skip_bos=True,
    )
    _atomic_save_pt(cache_path, {"mean_ref": mean_ref.cpu(), "std_ref": std_ref.cpu(), "layer_idx": int(layer_idx)})
    print(
        f"[Exp4 Calib:{tag}] L{layer_idx} ({time.time() - t0:.2f}s) "
        f"std_median={std_ref.median().item():.4f} std_max={std_ref.max().item():.4f}",
        flush=True,
    )
    return mean_ref, std_ref


def _prepare_model_streamed(
    mspec: dict[str, Any],
    source_dir_or_id: str | Path,
    tokenizer: Any,
    out_dir: Path,
    exp3_dir: Path | None,
    device: torch.device,
    compute_dtype: torch.dtype,
    dry: bool,
    resume: bool,
) -> dict[str, Any]:
    tag = mspec["tag"]
    with _SafetensorsCheckpoint(source_dir_or_id) as ckpt:
        assert ckpt.snapshot_dir is not None
        snapshot_dir = ckpt.snapshot_dir

    top_cfg = AutoConfig.from_pretrained(str(snapshot_dir))
    text_cfg = top_cfg.get_text_config() if hasattr(top_cfg, "get_text_config") else getattr(top_cfg, "text_config", top_cfg)
    hidden_dim = int(text_cfg.hidden_size)
    intermediate_dim = int(text_cfg.intermediate_size)
    num_layers = int(text_cfg.num_hidden_layers)
    num_heads = int(text_cfg.num_attention_heads)
    rope_base = _extract_rope_base(top_cfg)

    # 1. Real-weight slice parity check
    parity_layers = list(mspec["parity_layers"])
    parity_diff = verify_slice_parity_real_weights(
        model_id_or_dir=snapshot_dir,
        layer_indices=parity_layers,
        device=device,
        compute_dtype=compute_dtype,
    )
    print(
        f"[Exp4 Prep:{tag}] model={mspec['repo_id']} layers={num_layers} H={hidden_dim} "
        f"heads={num_heads} rope_base={rope_base:g} parity{parity_layers}={parity_diff:.3e}",
        flush=True,
    )

    # 2. English head probe (reuse Exp 3 probe if compatible, else full streamed probe)
    probe_path = out_dir / "probes" / f"{tag}_english_probe.json"
    explicit_slice: tuple[int, int] | None = mspec["explicit_slice"]
    required_layers = (
        set(range(explicit_slice[0], explicit_slice[1] + 1))
        if explicit_slice is not None
        else set(range(num_layers))
    )

    def _probe_covers_required(p_obj: dict[str, Any]) -> bool:
        probed = {int(L) for L in p_obj.get("layer_indices", [])}
        return required_layers.issubset(probed) and int(p_obj.get("n_heads", -1)) == num_heads

    if not probe_path.exists() and exp3_dir is not None and mspec["reuse_exp3_probe"]:
        for cand in (exp3_dir / "probes" / mspec["reuse_exp3_probe"], exp3_dir / mspec["reuse_exp3_probe"]):
            if cand.exists():
                cand_probe = json.loads(cand.read_text(encoding="utf-8"))
                if _probe_covers_required(cand_probe):
                    probe_path.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(cand, probe_path)
                    print(f"[Exp4 Probe:{tag}] reused Exp 3 probe from {cand}", flush=True)
                    break

    probe: dict[str, Any] | None = None
    if probe_path.exists():
        cand_probe = json.loads(probe_path.read_text(encoding="utf-8"))
        if _probe_covers_required(cand_probe):
            probe = cand_probe

    if probe is None:
        t_p = time.time()
        rep_len = 8 if dry else 50
        n_pass = int(mspec["probe_passages"])
        probe = probe_english_heads_streamed(
            model_id_or_dir=snapshot_dir,
            tokenizer=tokenizer,
            layer_indices=list(range(num_layers)),
            device=device,
            compute_dtype=compute_dtype,
            n_passages=n_pass,
            repeat_len=rep_len,
        )
        probe["model_id"] = f"synthetic_{tag}" if dry else mspec["repo_id"]
        probe["num_hidden_layers"] = num_layers
        probe["wall_s"] = round(time.time() - t_p, 2)
        _atomic_write_json(probe_path, probe)
        top_ind = sorted(probe["heads"], key=lambda h: -h["induction"])[:3]
        top_str = ", ".join(f"L{h['layer']}H{h['head']}={h['induction']:.3f}" for h in top_ind)
        print(
            f"[Exp4 Probe:{tag}] saved {probe_path.name} ({num_layers}L, {probe['wall_s']}s) "
            f"top_ind=[{top_str}]",
            flush=True,
        )

    # 3. Slice selection (core 6L + optional 25% deep slice)
    slice_len = 2 if dry else 6
    core_sel: dict[str, Any] | None = None
    if explicit_slice is not None:
        core_slice = (int(explicit_slice[0]), int(explicit_slice[1]))
    else:
        core_sel = select_circuit_slice(probe, slice_len=slice_len, min_frac=0.15, max_frac=0.75)
        core_slice = (int(core_sel["start"]), int(core_sel["end"]))

    deep_sel: dict[str, Any] | None = None
    deep_slice: tuple[int, int] | None = None
    if mspec["deep_slice_len"] is not None:
        deep_sel = select_circuit_slice(
            probe, slice_len=int(mspec["deep_slice_len"]), min_frac=0.15, max_frac=0.75
        )
        deep_slice = (int(deep_sel["start"]), int(deep_sel["end"]))

    # 4. Streamed calibration at core_slice[0] + Pre-registered Auto-Docking Rule
    mean_ref, std_ref = _get_or_calibrate_stats(
        tag=tag,
        snapshot_dir=snapshot_dir,
        tokenizer=tokenizer,
        layer_idx=core_slice[0],
        out_dir=out_dir,
        device=device,
        compute_dtype=compute_dtype,
        dry=dry,
        resume=resume,
    )
    calib_stats, auto_use_stats = compute_auto_docking(mean_ref, std_ref, layer_idx=core_slice[0])
    default_use_stats = (
        bool(mspec["explicit_use_stats"])
        if mspec["explicit_use_stats"] is not None
        else auto_use_stats
    )
    print(
        f"[Exp4 Dock:{tag}] core=L{core_slice[0]}-{core_slice[1]} "
        f"deep={list(deep_slice) if deep_slice else None} "
        f"std_median={calib_stats['std_median']:.4f} r_out={calib_stats['r_out']:.2f} "
        f"auto_use_stats={auto_use_stats} default_use_stats={default_use_stats}",
        flush=True,
    )

    model_meta = {
        "model_id": f"synthetic_{tag}" if dry else mspec["repo_id"],
        "arch": mspec["arch"],
        "phase": mspec["phase"],
        "hidden_dim": hidden_dim,
        "intermediate_dim": intermediate_dim,
        "num_layers": num_layers,
        "num_heads": num_heads,
        "rope_base": rope_base,
        "parity_layers": parity_layers,
        "parity_max_abs_diff": parity_diff,
        "core_slice": list(core_slice),
        "core_slice_selection": core_sel,
        "deep_slice": list(deep_slice) if deep_slice is not None else None,
        "deep_slice_selection": deep_sel,
        "calib_stats": calib_stats,
        "auto_use_stats": auto_use_stats,
        "effective_use_stats": default_use_stats,
        "borderline_alt_dock_triggered": False,
        "winning_1a_arm": None,
        "bridge_triggered": False,
        "bridge_slice": None,
        "model_complete": False,
    }
    return {
        "snapshot_dir": snapshot_dir,
        "probe": probe,
        "probe_path": probe_path,
        "core_slice": core_slice,
        "deep_slice": deep_slice,
        "core_stats": (mean_ref, std_ref),
        "calib_stats": calib_stats,
        "auto_use_stats": auto_use_stats,
        "default_use_stats": default_use_stats,
        "model_meta": model_meta,
    }


# ---------------------------------------------------------------------------
# Baselines, Scratch Anchors, Arm Execution, ZS Tabular & Mech Suites
# ---------------------------------------------------------------------------

def _run_l4_baselines(out_dir: Path, dry: bool, resume: bool) -> None:
    base_dir = out_dir / "baselines"
    base_dir.mkdir(parents=True, exist_ok=True)
    n_samples, bs = (8, 4) if dry else (512, 64)

    slds_path = base_dir / "l4_slds.json"
    if not (resume and slds_path.exists()):
        t0 = time.time()
        task_a = _make_task("l4a_slds")
        lens_a = (8, 16) if dry else (16, 32, 64, 128)
        res_a = eval_l4_slds_analytical_baselines(task_a, lengths=lens_a, samples_per_length=n_samples, batch_size=bs)
        _atomic_write_json(
            slds_path,
            {
                "task": "l4a_slds",
                "d": task_a.d,
                "rho": task_a.rho,
                "p_sw": task_a.p_sw,
                "samples_per_length": n_samples,
                "batch_size": bs,
                "wall_s": round(time.time() - t0, 2),
                "by_length": res_a,
            },
        )
        print(f"[Exp4 Baselines] saved {slds_path.name} ({time.time() - t0:.2f}s)", flush=True)

    bilin_path = base_dir / "l4_bilinear.json"
    if not (resume and bilin_path.exists()):
        t0 = time.time()
        task_b = _make_task("l4b_bilinear")
        lens_b = (8, 16) if dry else (16, 32, 64)
        res_b = eval_l4_bilinear_analytical_baselines(task_b, lengths=lens_b, samples_per_length=n_samples, batch_size=bs)
        _atomic_write_json(
            bilin_path,
            {
                "task": "l4b_bilinear",
                "d": task_b.d,
                "noise_std": task_b.noise_std,
                "samples_per_length": n_samples,
                "batch_size": bs,
                "wall_s": round(time.time() - t0, 2),
                "by_length": res_b,
            },
        )
        print(f"[Exp4 Baselines] saved {bilin_path.name} ({time.time() - t0:.2f}s)", flush=True)


def _eval_zs_tabular_live(
    arm_name: str,
    phase: str,
    model_tag: str,
    model: LinearTransferModel,
    tabular: dict[str, dict[str, tuple[torch.Tensor, torch.Tensor]]],
    device: torch.device,
    dry: bool,
) -> dict[str, Any]:
    ev_lens = (8, 16) if dry else (16, 32, 64)
    ev_n, ev_bs = (8, 4) if dry else (512, 64)
    t0 = time.time()
    per_ds: dict[str, Any] = {}
    for ds_name in REAL_DATASETS:
        ds_task = _make_task(ds_name, tabular=tabular, split="test")
        errs, details = evaluate_lengths(
            model=model,
            task=ds_task,
            lengths=ev_lens,
            batch_size=ev_bs,
            samples_per_length=ev_n,
            device=device,
            return_details=True,
        )
        per_ds[ds_name] = {"per_length_mse_second_half": errs, "details": details}
        print(
            f"  [Exp4 ZS-Tabular:{arm_name} -> {ds_name}] "
            + " ".join(f"L{k}={v:.4f}" for k, v in errs.items()),
            flush=True,
        )
    return {
        "name": f"zs_{arm_name}_real_tabular",
        "arm": arm_name,
        "phase": phase,
        "model_tag": model_tag,
        "eval_lengths": list(ev_lens),
        "samples_per_length": ev_n,
        "wall_s": round(time.time() - t0, 2),
        "datasets": per_ds,
    }


def _train_and_eval_arm(
    arm_name: str,
    phase: str,
    model_tag: str,
    model_id: str,
    rope_base: float,
    task_kind: str,
    backbone: torch.nn.Module,
    backbone_kind: str,
    slice_indices: list[int] | None,
    stats_pair: tuple[torch.Tensor, torch.Tensor] | None,
    use_stats: bool,
    proj_dim: int | None,
    save_ckpt_name: str | None,
    zs_tabular: bool,
    tabular: dict[str, dict[str, tuple[torch.Tensor, torch.Tensor]]] | None,
    out_dir: Path,
    device: torch.device,
    dry: bool,
    batch_size: int,
    seed: int = 42,
    rand_pos_max: int = 0,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    task = _make_task(task_kind)
    loss_kind = _task_loss_kind(task_kind)
    ckpt_path = (out_dir / "ckpts" / save_ckpt_name) if save_ckpt_name else None
    cfg = _make_train_cfg(
        task_kind=task_kind,
        dry=dry,
        batch_size=batch_size,
        seed=seed,
        rand_pos_max=rand_pos_max,
        save_ckpt_path=ckpt_path,
    )
    stats_matcher: InputStatsMatcher | None = None
    if use_stats:
        assert stats_pair is not None, f"stats_pair required when use_stats=True for {arm_name}"
        stats_matcher = InputStatsMatcher(stats_pair[0], stats_pair[1], learnable_affine=True)

    model = LinearTransferModel(
        backbone=backbone,
        input_dim=task.input_dim,
        output_dim=task.output_dim,
        stats_matcher=stats_matcher,
        init_seed=seed,
        loss_kind=loss_kind,
        proj_dim=proj_dim,
    )
    print(
        f"\n=== [{arm_name}] phase={phase} task={task_kind} bb={backbone_kind} "
        f"use_stats={use_stats} proj_dim={proj_dim} "
        f"trainable={model.trainable_param_count():,} frozen={model.frozen_param_count():,} "
        f"steps={cfg.total_steps} lr={cfg.lr:g} ===",
        flush=True,
    )

    zs_payload: dict[str, Any] | None = None
    regime_eval: dict[str, Any] | None = None
    try:
        res = train_transfer(model, task, cfg, device=device, verbose=True)
        if task_kind == "l4a_slds":
            regime_eval = eval_l4_slds_model_regimes(
                model=model,
                task=task,
                lengths=cfg.eval_lengths,
                samples_per_length=cfg.eval_samples_per_length,
                device=device,
                batch_size=cfg.eval_batch_size,
            )
            max_l = str(cfg.eval_lengths[-1])
            rm = regime_eval[max_l]
            def _fmt(v: float | None) -> str:
                return f"{v:.4f}" if isinstance(v, (int, float)) else "n/a"
            print(
                f"  [Exp4 L4-A Regimes:{arm_name} L={max_l}] "
                f"sh={_fmt(rm['mse_second_half'])} stay={_fmt(rm['mse_stay'])} "
                f"sw={_fmt(rm['mse_switch'])} reentry={_fmt(rm['mse_reentry_1_3'])}",
                flush=True,
            )
        if zs_tabular:
            assert tabular is not None
            zs_payload = _eval_zs_tabular_live(
                arm_name=arm_name,
                phase=phase,
                model_tag=model_tag,
                model=model,
                tabular=tabular,
                device=device,
                dry=dry,
            )
    finally:
        if isinstance(backbone, FrozenHFSlice):
            backbone.to("cpu")
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    payload: dict[str, Any] = {
        "arm": arm_name,
        "phase": phase,
        "model_tag": model_tag,
        "model_id": model_id,
        "task_kind": task_kind,
        "backbone_kind": backbone_kind,
        "use_stats_matcher": bool(use_stats),
        "proj_dim": proj_dim,
        "seed": seed,
        "rope_base": rope_base,
        "slice_indices": slice_indices,
        **res,
    }
    if regime_eval is not None:
        payload["regime_eval"] = regime_eval
    return payload, zs_payload


def _run_mt_rope_anchors(
    out_dir: Path,
    device: torch.device,
    dry: bool,
    resume: bool,
    batch_size: int,
    meta: dict[str, Any],
) -> None:
    arms_dir = out_dir / "arms"
    mt_h, mt_heads, mt_i = (64, 4, 128) if dry else (256, 8, 1024)
    rope_base = 500_000.0
    for arm_name, task_kind in (
        ("l4a_mt_rope_randpos", "l4a_slds"),
        ("l4b_mt_rope_randpos", "l4b_bilinear"),
    ):
        arm_path = arms_dir / f"{arm_name}.json"
        if resume and arm_path.exists():
            print(f"[Exp4] Skipping scratch anchor {arm_name} (exists)", flush=True)
            continue
        bb = RoPETransformer(
            hidden_dim=mt_h,
            num_layers=4,
            n_heads=mt_heads,
            intermediate_dim=mt_i,
            rope_base=rope_base,
            init_seed=42,
            freeze=False,
        )
        try:
            payload, _ = _train_and_eval_arm(
                arm_name=arm_name,
                phase="4a_qwen_small",
                model_tag="mt_rope",
                model_id=f"MT-RoPE-4L-h{mt_h}-base{int(rope_base)}",
                rope_base=rope_base,
                task_kind=task_kind,
                backbone=bb,
                backbone_kind="mt_rope",
                slice_indices=None,
                stats_pair=None,
                use_stats=False,
                proj_dim=None,
                save_ckpt_name=None,
                zs_tabular=False,
                tabular=None,
                out_dir=out_dir,
                device=device,
                dry=dry,
                batch_size=batch_size,
                seed=42,
                rand_pos_max=140,
            )
            _atomic_write_json(arm_path, payload)
            _rebuild_summary(out_dir, meta)
        finally:
            del bb
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


def _run_mech_suite(
    mech_spec: dict[str, Any],
    phase: str,
    model_tag: str,
    ckpt_name: str,
    use_stats: bool,
    core_slice: FrozenHFSlice,
    english_probe: dict[str, Any],
    out_dir: Path,
    device: torch.device,
    dry: bool,
) -> dict[str, Any]:
    t0 = time.time()
    kind = mech_spec["kind"]
    task_kind = mech_spec["task_kind"]
    task = _make_task(task_kind)
    loss_kind = _task_loss_kind(task_kind)
    ckpt_path = out_dir / "ckpts" / ckpt_name

    payload: dict[str, Any] = {
        "name": mech_spec["name"],
        "phase": phase,
        "model_tag": model_tag,
        "task_kind": task_kind,
        "ckpt": str(ckpt_path),
        "use_stats_matcher": bool(use_stats),
        "slice_indices": list(core_slice.layer_indices),
    }

    mdl = _load_model_from_ckpt(core_slice, task, ckpt_path, loss_kind, use_stats).to(device)
    try:
        if kind == "discrete_plus_ablate":
            align_len, align_n = (6, 8) if dry else (20, 64)
            print(f"[Exp4 Mech:{mech_spec['name']}] discrete alignment (L={align_len}, N={align_n})...", flush=True)
            payload["task_alignment"] = probe_task_attention_alignment(
                model=mdl,
                task=task,
                english_probe=english_probe,
                device=device,
                length=align_len,
                n_samples=align_n,
                seed=12345,
            )
        elif kind == "cont_plus_ablate":
            p_len, p_n, p_bs = (8, 8, 4) if dry else (32, 64, 16)
            print(
                f"[Exp4 Mech:{mech_spec['name']}] continuous attention probe "
                f"(kind={mech_spec['probe_task_kind']}, L={p_len}, N={p_n})...",
                flush=True,
            )
            payload["continuous_attention"] = probe_continuous_task_attention(
                model=mdl,
                task=task,
                english_probe=english_probe,
                device=device,
                task_kind=mech_spec["probe_task_kind"],
                length=p_len,
                n_samples=p_n,
                batch_size=p_bs,
                seed=23456,
            )
        elif kind != "ablate_only":
            raise ValueError(f"Unknown mech kind: {kind!r}")

        ab_lens = ([4, 8] if task_kind == "assoc_recall" else [8, 16]) if dry else list(mech_spec["ab_lengths"])
        ks = (1, 2) if dry else tuple(mech_spec["ab_ks"])
        n_draws, eval_n, eval_bs = (2, 8, 4) if dry else (10, 256, 64)
        print(
            f"[Exp4 Mech:{mech_spec['name']}] causal head ablation "
            f"(lengths={ab_lens}, ks={ks}, draws={n_draws}, N={eval_n})...",
            flush=True,
        )
        payload["ablation"] = run_causal_head_ablation(
            model=mdl,
            task=task,
            english_probe=english_probe,
            eval_lengths=ab_lens,
            device=device,
            ks=ks,
            n_rand_draws=n_draws,
            eval_samples=eval_n,
            eval_batch_size=eval_bs,
            ablation_modes=("zero", "mean"),
            seed=42,
        )
    finally:
        core_slice.to("cpu")
        del mdl
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    payload["wall_s"] = round(time.time() - t0, 2)
    print(f"[Exp4 Mech:{mech_spec['name']}] done ({payload['wall_s']}s)", flush=True)
    return payload


# ---------------------------------------------------------------------------
# Per-model execution with strict one-slice-at-a-time memory discipline
# ---------------------------------------------------------------------------

def _is_model_complete_on_disk(
    tag: str,
    existing_model_meta: dict[str, Any] | None,
    out_dir: Path,
) -> bool:
    if not existing_model_meta or not existing_model_meta.get("model_complete"):
        return False
    exp = existing_model_meta.get("expected_artifacts")
    if not isinstance(exp, dict):
        return False
    probe_name = exp.get("probe")
    if probe_name and not (out_dir / "probes" / f"{probe_name}.json").exists():
        return False
    for name in exp.get("arms", []):
        if not (out_dir / "arms" / f"{name}.json").exists():
            return False
    for name in exp.get("evals", []):
        if not (out_dir / "evals" / f"{name}.json").exists():
            return False
    for name in exp.get("mech", []):
        if not (out_dir / "mech" / f"{name}.json").exists():
            return False
    return True


def _run_model(
    mspec: dict[str, Any],
    args: argparse.Namespace,
    out_dir: Path,
    exp3_dir: Path | None,
    device: torch.device,
    compute_dtype: torch.dtype,
    tabular: dict[str, dict[str, tuple[torch.Tensor, torch.Tensor]]] | None,
    meta: dict[str, Any],
) -> None:
    tag = mspec["tag"]
    phase = mspec["phase"]
    dry = args.dryrun_synthetic
    resume = args.resume

    if resume and _is_model_complete_on_disk(tag, meta.get(tag), out_dir):
        print(f"[Exp4] Skipping completed model {tag} (--resume; all artifacts verified on disk)", flush=True)
        return

    arms_dir = out_dir / "arms"
    evals_dir = out_dir / "evals"
    mech_dir = out_dir / "mech"
    ckpts_dir = out_dir / "ckpts"

    tmp_ctx: tempfile.TemporaryDirectory[str] | None = None
    try:
        if dry:
            tmp_ctx = tempfile.TemporaryDirectory(prefix=f"exp4_{tag}_")
            source_dir_or_id: str | Path
            source_dir_or_id, tokenizer = _build_synthetic_model_dir(
                tag=tag, arch=mspec["arch"], seed=int(mspec["synth_seed"]), base_tmp=Path(tmp_ctx.name)
            )
        else:
            source_dir_or_id = mspec["repo_id"]
            tokenizer = AutoTokenizer.from_pretrained(mspec["repo_id"])

        prep = _prepare_model_streamed(
            mspec=mspec,
            source_dir_or_id=source_dir_or_id,
            tokenizer=tokenizer,
            out_dir=out_dir,
            exp3_dir=exp3_dir,
            device=device,
            compute_dtype=compute_dtype,
            dry=dry,
            resume=resume,
        )
        snapshot_dir: Path = prep["snapshot_dir"]
        probe: dict[str, Any] = prep["probe"]
        core_slice: tuple[int, int] = prep["core_slice"]
        deep_slice: tuple[int, int] | None = prep["deep_slice"]
        core_stats: tuple[torch.Tensor, torch.Tensor] = prep["core_stats"]
        auto_use_stats: bool = prep["auto_use_stats"]
        effective_use_stats: bool = prep["default_use_stats"]
        model_meta: dict[str, Any] = prep["model_meta"]
        model_id = str(model_meta["model_id"])
        rope_base = float(model_meta["rope_base"])

        meta[tag] = model_meta
        _rebuild_summary(out_dir, meta)

        expected_arms: list[str] = []
        expected_evals: list[str] = []
        expected_mech: list[str] = []
        winning_1a_ckpt: str | None = None

        # ------------------------------------------------------------------
        # Slice group 1: Core pretrained slice (arms + borderline 1A + Q-proj + mech)
        # ------------------------------------------------------------------
        core_arms = list(mspec["core_arms"])
        mech_suites = list(mspec["mech_suites"])

        # Determine if slice group 1 has any pending work (always enter if 1A borderline decision not yet resolved)
        def _has_pending_core() -> bool:
            for a in core_arms:
                if not (resume and (arms_dir / f"{a['name']}.json").exists()):
                    return True
                if a.get("zs_tabular") and not (resume and (evals_dir / f"zs_{a['name']}_real_tabular.json").exists()):
                    return True
                if a.get("is_1a") and tag in BORDERLINE_DOCK_MODELS:
                    d1a = json.loads((arms_dir / f"{a['name']}.json").read_text(encoding="utf-8"))
                    max_k = "60" if "60" in d1a["final_eval"] else str(max(int(k) for k in d1a["final_eval"]))
                    if float(d1a["final_eval"][max_k]) > 0.15:
                        alt_name = f"{tag}_1a_alt_dock"
                        if not (resume and (arms_dir / f"{alt_name}.json").exists()):
                            return True
            for m in mech_suites:
                if not (resume and (mech_dir / f"{m['name']}.json").exists()):
                    return True
            return False

        # Always inspect saved 1A/alt_dock even when core is complete, so effective_use_stats
        # for subsequent slice groups (row_shuffle / bridge / deep) matches deterministically!
        def _resolve_borderline_from_disk() -> None:
            nonlocal effective_use_stats, winning_1a_ckpt
            for a in core_arms:
                if not a.get("is_1a"):
                    continue
                p1a = arms_dir / f"{a['name']}.json"
                if not p1a.exists():
                    return
                d1a = json.loads(p1a.read_text(encoding="utf-8"))
                max_k = "60" if "60" in d1a["final_eval"] else str(max(int(k) for k in d1a["final_eval"]))
                err1 = float(d1a["final_eval"][max_k])
                winning_1a_ckpt = a.get("save_ckpt")
                model_meta["winning_1a_arm"] = a["name"]
                if tag in BORDERLINE_DOCK_MODELS and err1 > 0.15:
                    alt_name = f"{tag}_1a_alt_dock"
                    p_alt = arms_dir / f"{alt_name}.json"
                    if p_alt.exists():
                        d_alt = json.loads(p_alt.read_text(encoding="utf-8"))
                        err_alt = float(d_alt["final_eval"][max_k])
                        model_meta["borderline_alt_dock_triggered"] = True
                        if alt_name not in expected_arms:
                            expected_arms.append(alt_name)
                        if err_alt < err1:
                            effective_use_stats = not auto_use_stats
                            model_meta["effective_use_stats"] = effective_use_stats
                            model_meta["winning_1a_arm"] = alt_name
                            if a.get("save_ckpt"):
                                winning_1a_ckpt = f"{alt_name}.pt"

        if _has_pending_core():
            slice_mod = FrozenHFSlice.from_pretrained_selective(
                snapshot_dir,
                start=core_slice[0],
                end=core_slice[1],
                compute_dtype=compute_dtype,
                mode="pretrained",
            )
            try:
                for a in core_arms:
                    aname = a["name"]
                    expected_arms.append(aname)
                    arm_path = arms_dir / f"{aname}.json"
                    zs_flag = bool(a.get("zs_tabular", False))
                    zs_path = evals_dir / f"zs_{aname}_real_tabular.json"
                    if zs_flag:
                        expected_evals.append(f"zs_{aname}_real_tabular")

                    arm_use_stats = auto_use_stats if (a.get("is_1a") and mspec["explicit_use_stats"] is None) else effective_use_stats
                    proj_dim = a.get("proj_dim")
                    bb_kind = "qproj" if proj_dim is not None else ("mid_stats" if arm_use_stats else "mid")

                    if not (resume and arm_path.exists()):
                        payload, zs_payload = _train_and_eval_arm(
                            arm_name=aname,
                            phase=phase,
                            model_tag=tag,
                            model_id=model_id,
                            rope_base=rope_base,
                            task_kind=a["task_kind"],
                            backbone=slice_mod,
                            backbone_kind=bb_kind,
                            slice_indices=list(slice_mod.layer_indices),
                            stats_pair=core_stats,
                            use_stats=arm_use_stats,
                            proj_dim=proj_dim,
                            save_ckpt_name=a.get("save_ckpt"),
                            zs_tabular=zs_flag,
                            tabular=tabular,
                            out_dir=out_dir,
                            device=device,
                            dry=dry,
                            batch_size=args.batch_size,
                        )
                        _atomic_write_json(arm_path, payload)
                        if zs_payload is not None:
                            _atomic_write_json(zs_path, zs_payload)
                        _rebuild_summary(out_dir, meta)
                    else:
                        print(f"[Exp4] Skipping arm {aname} (exists)", flush=True)
                        if zs_flag and not zs_path.exists():
                            assert tabular is not None and a.get("save_ckpt") is not None
                            d_exist = json.loads(arm_path.read_text(encoding="utf-8"))
                            ckpt_p = ckpts_dir / a["save_ckpt"]
                            mdl = _load_model_from_ckpt(
                                slice_mod,
                                _make_task("c1_linear"),
                                ckpt_p,
                                "mse",
                                bool(d_exist.get("use_stats_matcher", arm_use_stats)),
                            ).to(device)
                            try:
                                zs_payload = _eval_zs_tabular_live(
                                    arm_name=aname,
                                    phase=phase,
                                    model_tag=tag,
                                    model=mdl,
                                    tabular=tabular,
                                    device=device,
                                    dry=dry,
                                )
                            finally:
                                slice_mod.to("cpu")
                                del mdl
                                gc.collect()
                                if torch.cuda.is_available():
                                    torch.cuda.empty_cache()
                            _atomic_write_json(zs_path, zs_payload)
                            _rebuild_summary(out_dir, meta)

                    # Borderline docking safety check immediately after 1A
                    if a.get("is_1a"):
                        d1a = json.loads(arm_path.read_text(encoding="utf-8"))
                        max_k = "60" if "60" in d1a["final_eval"] else str(max(int(k) for k in d1a["final_eval"]))
                        err1 = float(d1a["final_eval"][max_k])
                        winning_1a_ckpt = a.get("save_ckpt")
                        model_meta["winning_1a_arm"] = aname

                        if tag in BORDERLINE_DOCK_MODELS and err1 > 0.15:
                            alt_name = f"{tag}_1a_alt_dock"
                            alt_use_stats = not auto_use_stats
                            alt_ckpt = f"{alt_name}.pt" if a.get("save_ckpt") else None
                            alt_path = arms_dir / f"{alt_name}.json"
                            expected_arms.append(alt_name)
                            model_meta["borderline_alt_dock_triggered"] = True
                            if not (resume and alt_path.exists()):
                                print(
                                    f"[Exp4 BorderlineDock:{tag}] 1A L{max_k}={err1:.4f} > 0.15 "
                                    f"(auto_use_stats={auto_use_stats}) -> running {alt_name} "
                                    f"(use_stats={alt_use_stats})",
                                    flush=True,
                                )
                                alt_payload, _ = _train_and_eval_arm(
                                    arm_name=alt_name,
                                    phase=phase,
                                    model_tag=tag,
                                    model_id=model_id,
                                    rope_base=rope_base,
                                    task_kind="assoc_recall",
                                    backbone=slice_mod,
                                    backbone_kind="mid_stats" if alt_use_stats else "mid",
                                    slice_indices=list(slice_mod.layer_indices),
                                    stats_pair=core_stats,
                                    use_stats=alt_use_stats,
                                    proj_dim=None,
                                    save_ckpt_name=alt_ckpt,
                                    zs_tabular=False,
                                    tabular=None,
                                    out_dir=out_dir,
                                    device=device,
                                    dry=dry,
                                    batch_size=args.batch_size,
                                )
                                _atomic_write_json(alt_path, alt_payload)
                            else:
                                print(f"[Exp4] Skipping arm {alt_name} (exists)", flush=True)
                            d_alt = json.loads(alt_path.read_text(encoding="utf-8"))
                            err_alt = float(d_alt["final_eval"][max_k])
                            if err_alt < err1:
                                effective_use_stats = alt_use_stats
                                model_meta["winning_1a_arm"] = alt_name
                                if alt_ckpt is not None:
                                    winning_1a_ckpt = alt_ckpt
                            else:
                                effective_use_stats = auto_use_stats
                            model_meta["effective_use_stats"] = effective_use_stats
                            print(
                                f"[Exp4 BorderlineDock:{tag}] winner={model_meta['winning_1a_arm']} "
                                f"(auto L{max_k}={err1:.4f} vs alt L{max_k}={err_alt:.4f}) "
                                f"-> effective_use_stats={effective_use_stats}",
                                flush=True,
                            )
                            _rebuild_summary(out_dir, meta)

                # Run mechanistic suites on core pretrained slice before freeing it
                for m_spec in mech_suites:
                    mname = m_spec["name"]
                    expected_mech.append(mname)
                    mpath = mech_dir / f"{mname}.json"
                    if resume and mpath.exists():
                        print(f"[Exp4] Skipping mech {mname} (exists)", flush=True)
                        continue
                    ckpt_name = winning_1a_ckpt if m_spec["ckpt"] == "winning_1a" else m_spec["ckpt"]
                    assert ckpt_name is not None, f"Missing checkpoint name for mech {mname}"
                    # Match the exact use_stats_matcher stored on the checkpoint's arm JSON
                    ckpt_arm_json = arms_dir / f"{Path(ckpt_name).stem}.json"
                    mech_use_stats = (
                        bool(json.loads(ckpt_arm_json.read_text(encoding="utf-8")).get("use_stats_matcher", effective_use_stats))
                        if ckpt_arm_json.exists()
                        else effective_use_stats
                    )
                    mpayload = _run_mech_suite(
                        mech_spec=m_spec,
                        phase=phase,
                        model_tag=tag,
                        ckpt_name=ckpt_name,
                        use_stats=mech_use_stats,
                        core_slice=slice_mod,
                        english_probe=probe,
                        out_dir=out_dir,
                        device=device,
                        dry=dry,
                    )
                    _atomic_write_json(mpath, mpayload)
                    _rebuild_summary(out_dir, meta)
            finally:
                del slice_mod
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        else:
            for a in core_arms:
                expected_arms.append(a["name"])
                if a.get("zs_tabular"):
                    expected_evals.append(f"zs_{a['name']}_real_tabular")
            for m_spec in mech_suites:
                expected_mech.append(m_spec["name"])
            _resolve_borderline_from_disk()

        # ------------------------------------------------------------------
        # Slice group 2: Core row_shuffle slice
        # ------------------------------------------------------------------
        rs_arms = list(mspec["row_shuffle_arms"])
        for a in rs_arms:
            expected_arms.append(a["name"])
        if any(not (resume and (arms_dir / f"{a['name']}.json").exists()) for a in rs_arms):
            rs_slice = FrozenHFSlice.from_pretrained_selective(
                snapshot_dir,
                start=core_slice[0],
                end=core_slice[1],
                compute_dtype=compute_dtype,
                mode="row_shuffle",
                shuffle_seed=42,
            )
            try:
                for a in rs_arms:
                    aname = a["name"]
                    arm_path = arms_dir / f"{aname}.json"
                    if resume and arm_path.exists():
                        print(f"[Exp4] Skipping arm {aname} (exists)", flush=True)
                        continue
                    payload, _ = _train_and_eval_arm(
                        arm_name=aname,
                        phase=phase,
                        model_tag=tag,
                        model_id=model_id,
                        rope_base=rope_base,
                        task_kind=a["task_kind"],
                        backbone=rs_slice,
                        backbone_kind="row_shuffle",
                        slice_indices=list(rs_slice.layer_indices),
                        stats_pair=core_stats,
                        use_stats=effective_use_stats,
                        proj_dim=None,
                        save_ckpt_name=None,
                        zs_tabular=False,
                        tabular=None,
                        out_dir=out_dir,
                        device=device,
                        dry=dry,
                        batch_size=args.batch_size,
                    )
                    _atomic_write_json(arm_path, payload)
                    _rebuild_summary(out_dir, meta)
            finally:
                del rs_slice
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        # ------------------------------------------------------------------
        # Slice group 3: Conditional archive bridge (Gemma-4-31B L25-30)
        # ------------------------------------------------------------------
        bridge_cfg = mspec.get("bridge_cfg")
        if bridge_cfg is not None:
            b_start, b_end = bridge_cfg["slice"]
            ov_lo, ov_hi = bridge_cfg["overlap_range"]
            shared_layers = max(0, min(core_slice[1], b_end) - max(core_slice[0], b_start) + 1)
            min_shared = min(3, b_end - b_start + 1)
            overlaps = (ov_lo <= core_slice[0] <= ov_hi) or (shared_layers >= min_shared)
            if not overlaps:
                model_meta["bridge_triggered"] = True
                model_meta["bridge_slice"] = [b_start, b_end]
                b_arms = list(bridge_cfg["arms"])
                for a in b_arms:
                    expected_arms.append(a["name"])
                    if a.get("zs_tabular"):
                        expected_evals.append(f"zs_{a['name']}_real_tabular")
                need_bridge = any(
                    not (resume and (arms_dir / f"{a['name']}.json").exists())
                    or (a.get("zs_tabular") and not (resume and (evals_dir / f"zs_{a['name']}_real_tabular.json").exists()))
                    for a in b_arms
                )
                if need_bridge:
                    b_stats = (
                        _get_or_calibrate_stats(
                            tag=tag,
                            snapshot_dir=snapshot_dir,
                            tokenizer=tokenizer,
                            layer_idx=b_start,
                            out_dir=out_dir,
                            device=device,
                            compute_dtype=compute_dtype,
                            dry=dry,
                            resume=resume,
                        )
                        if effective_use_stats
                        else None
                    )
                    b_slice = FrozenHFSlice.from_pretrained_selective(
                        snapshot_dir,
                        start=b_start,
                        end=b_end,
                        compute_dtype=compute_dtype,
                        mode="pretrained",
                    )
                    try:
                        for a in b_arms:
                            aname = a["name"]
                            arm_path = arms_dir / f"{aname}.json"
                            zs_flag = bool(a.get("zs_tabular", False))
                            zs_path = evals_dir / f"zs_{aname}_real_tabular.json"
                            if not (resume and arm_path.exists()):
                                payload, zs_payload = _train_and_eval_arm(
                                    arm_name=aname,
                                    phase=phase,
                                    model_tag=tag,
                                    model_id=model_id,
                                    rope_base=rope_base,
                                    task_kind=a["task_kind"],
                                    backbone=b_slice,
                                    backbone_kind="bridge_stats" if effective_use_stats else "bridge",
                                    slice_indices=list(b_slice.layer_indices),
                                    stats_pair=b_stats,
                                    use_stats=effective_use_stats,
                                    proj_dim=None,
                                    save_ckpt_name=a.get("save_ckpt"),
                                    zs_tabular=zs_flag,
                                    tabular=tabular,
                                    out_dir=out_dir,
                                    device=device,
                                    dry=dry,
                                    batch_size=args.batch_size,
                                )
                                _atomic_write_json(arm_path, payload)
                                if zs_payload is not None:
                                    _atomic_write_json(zs_path, zs_payload)
                                _rebuild_summary(out_dir, meta)
                            elif zs_flag and not zs_path.exists():
                                assert tabular is not None and a.get("save_ckpt") is not None
                                d_exist = json.loads(arm_path.read_text(encoding="utf-8"))
                                mdl = _load_model_from_ckpt(
                                    b_slice,
                                    _make_task("c1_linear"),
                                    ckpts_dir / a["save_ckpt"],
                                    "mse",
                                    bool(d_exist.get("use_stats_matcher", effective_use_stats)),
                                ).to(device)
                                try:
                                    zs_payload = _eval_zs_tabular_live(
                                        arm_name=aname,
                                        phase=phase,
                                        model_tag=tag,
                                        model=mdl,
                                        tabular=tabular,
                                        device=device,
                                        dry=dry,
                                    )
                                finally:
                                    b_slice.to("cpu")
                                    del mdl
                                    gc.collect()
                                    if torch.cuda.is_available():
                                        torch.cuda.empty_cache()
                                _atomic_write_json(zs_path, zs_payload)
                                _rebuild_summary(out_dir, meta)
                    finally:
                        del b_slice
                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()

        # ------------------------------------------------------------------
        # Slice group 4: Depth-delocalization 25% slice (16L Qwen-32B, 15L Gemma-31B)
        # ------------------------------------------------------------------
        deep_arms = list(mspec["deep_arms"])
        if deep_arms and deep_slice is not None:
            for a in deep_arms:
                expected_arms.append(a["name"])
            if any(not (resume and (arms_dir / f"{a['name']}.json").exists()) for a in deep_arms):
                d_start, d_end = deep_slice
                d_stats = (
                    (
                        core_stats
                        if d_start == core_slice[0]
                        else _get_or_calibrate_stats(
                            tag=tag,
                            snapshot_dir=snapshot_dir,
                            tokenizer=tokenizer,
                            layer_idx=d_start,
                            out_dir=out_dir,
                            device=device,
                            compute_dtype=compute_dtype,
                            dry=dry,
                            resume=resume,
                        )
                    )
                    if effective_use_stats
                    else None
                )
                d_slice = FrozenHFSlice.from_pretrained_selective(
                    snapshot_dir,
                    start=d_start,
                    end=d_end,
                    compute_dtype=compute_dtype,
                    mode="pretrained",
                )
                try:
                    for a in deep_arms:
                        aname = a["name"]
                        arm_path = arms_dir / f"{aname}.json"
                        if resume and arm_path.exists():
                            print(f"[Exp4] Skipping arm {aname} (exists)", flush=True)
                            continue
                        payload, _ = _train_and_eval_arm(
                            arm_name=aname,
                            phase=phase,
                            model_tag=tag,
                            model_id=model_id,
                            rope_base=rope_base,
                            task_kind=a["task_kind"],
                            backbone=d_slice,
                            backbone_kind="deep_stats" if effective_use_stats else "deep",
                            slice_indices=list(d_slice.layer_indices),
                            stats_pair=d_stats,
                            use_stats=effective_use_stats,
                            proj_dim=None,
                            save_ckpt_name=None,
                            zs_tabular=False,
                            tabular=None,
                            out_dir=out_dir,
                            device=device,
                            dry=dry,
                            batch_size=args.batch_size,
                        )
                        _atomic_write_json(arm_path, payload)
                        _rebuild_summary(out_dir, meta)
                finally:
                    del d_slice
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

        model_meta["model_complete"] = True
        model_meta["expected_artifacts"] = {
            "probe": f"{tag}_english_probe",
            "arms": list(dict.fromkeys(expected_arms)),
            "evals": list(dict.fromkeys(expected_evals)),
            "mech": list(dict.fromkeys(expected_mech)),
        }
        meta[tag] = model_meta
        _rebuild_summary(out_dir, meta)

        if args.cleanup_hf_cache and not dry:
            free_gb = evict_hf_model_cache(mspec["repo_id"])
            print(
                f"[Exp4 Cache:{tag}] evicted HF cache for {mspec['repo_id']} -> {free_gb:.1f} GB free",
                flush=True,
            )

    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Summary builder
# ---------------------------------------------------------------------------

def _rebuild_summary(out_dir: Path, meta: dict[str, Any]) -> dict[str, Any]:
    arms_dir = out_dir / "arms"
    evals_dir = out_dir / "evals"
    mech_dir = out_dir / "mech"
    probes_dir = out_dir / "probes"
    base_dir = out_dir / "baselines"

    arms_summary: dict[str, Any] = {}
    if arms_dir.exists():
        for p in sorted(arms_dir.glob("*.json")):
            d = json.loads(p.read_text(encoding="utf-8"))
            entry = {
                k: d.get(k)
                for k in (
                    "phase",
                    "model_tag",
                    "task_kind",
                    "backbone_kind",
                    "use_stats_matcher",
                    "proj_dim",
                    "seed",
                    "slice_indices",
                    "trainable_params",
                    "frozen_params",
                    "final_eval",
                    "best_eval",
                    "total_wall_s",
                )
            }
            if "regime_eval" in d:
                entry["regime_eval"] = d["regime_eval"]
            arms_summary[p.stem] = entry

    evals_summary: dict[str, Any] = {}
    if evals_dir.exists():
        for p in sorted(evals_dir.glob("*.json")):
            d = json.loads(p.read_text(encoding="utf-8"))
            evals_summary[p.stem] = {
                "phase": d.get("phase"),
                "model_tag": d.get("model_tag"),
                "arm": d.get("arm"),
                "wall_s": d.get("wall_s"),
                "datasets": {
                    ds: dv.get("per_length_mse_second_half")
                    for ds, dv in d.get("datasets", {}).items()
                },
            }

    mech_summary: dict[str, Any] = {}
    if mech_dir.exists():
        for p in sorted(mech_dir.glob("*.json")):
            d = json.loads(p.read_text(encoding="utf-8"))
            entry: dict[str, Any] = {
                "phase": d.get("phase"),
                "model_tag": d.get("model_tag"),
                "task_kind": d.get("task_kind"),
                "slice_indices": d.get("slice_indices"),
                "wall_s": d.get("wall_s"),
            }
            if "task_alignment" in d:
                entry["discrete_correlations"] = d["task_alignment"].get("correlations")
            if "continuous_attention" in d:
                entry["continuous_correlations"] = d["continuous_attention"].get("correlations")
            if "ablation" in d:
                entry["ablation_metric"] = d["ablation"].get("metric")
                entry["ablation_baseline"] = d["ablation"].get("baseline")
                entry["head_dims_per_layer"] = d["ablation"].get("head_dims_per_layer")
            mech_summary[p.stem] = entry

    summary = {
        "meta": meta,
        "completed_arms_count": len(arms_summary),
        "completed_arms": list(arms_summary.keys()),
        "completed_evals": list(evals_summary.keys()),
        "completed_mech": list(mech_summary.keys()),
        "probes": [p.stem for p in sorted(probes_dir.glob("*.json"))] if probes_dir.exists() else [],
        "baselines": [p.stem for p in sorted(base_dir.glob("*.json"))] if base_dir.exists() else [],
        "arms": arms_summary,
        "evals": evals_summary,
        "mech": mech_summary,
    }
    _atomic_write_json(out_dir / "summary.json", summary)
    return summary


# ---------------------------------------------------------------------------
# Main orchestrator & CLI
# ---------------------------------------------------------------------------

def run_exp4(args: argparse.Namespace) -> dict[str, Any]:
    phases = [p.strip().lower() for p in args.phases.split(",") if p.strip()]
    if not phases or set(phases) - set(ALL_PHASES):
        raise ValueError(f"Invalid --phases {args.phases!r}; expected subset of {','.join(ALL_PHASES)}")

    compute_dtype = DTYPE_MAP[args.dtype]
    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    exp3_dir = Path(args.exp3_dir) if args.exp3_dir else None

    for sub in ("arms", "evals", "mech", "probes", "baselines", "ckpts"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    s_path = out_dir / "summary.json"
    existing_meta = json.loads(s_path.read_text(encoding="utf-8")).get("meta", {}) if s_path.exists() else {}
    meta: dict[str, Any] = {
        **existing_meta,
        "dryrun_synthetic": args.dryrun_synthetic,
        "device": args.device,
        "dtype": args.dtype,
        "exp3_dir": str(exp3_dir) if exp3_dir else None,
        "phases_requested": list(dict.fromkeys([*existing_meta.get("phases_requested", []), *phases])),
    }

    specs = _model_specs(dry=args.dryrun_synthetic)
    requested_models = [tag for ph in phases for tag in _phase_models(ph)]

    # Load tabular bundle lazily ONLY if any non-complete model in requested phases has zs_tabular evals
    need_tabular = False
    for tag in requested_models:
        if args.resume and _is_model_complete_on_disk(tag, meta.get(tag), out_dir):
            continue
        ms = specs[tag]
        has_zs = any(a.get("zs_tabular") for a in ms["core_arms"]) or (
            ms.get("bridge_cfg") is not None and any(a.get("zs_tabular") for a in ms["bridge_cfg"]["arms"])
        )
        if has_zs:
            need_tabular = True
            break
    tabular = _load_tabular_bundle(dry=args.dryrun_synthetic) if need_tabular else None

    t_all = time.time()
    for phase in phases:
        if phase == "4a_qwen_small":
            _run_l4_baselines(out_dir=out_dir, dry=args.dryrun_synthetic, resume=args.resume)
            _run_mt_rope_anchors(
                out_dir=out_dir,
                device=device,
                dry=args.dryrun_synthetic,
                resume=args.resume,
                batch_size=args.batch_size,
                meta=meta,
            )

        for tag in _phase_models(phase):
            _run_model(
                mspec=specs[tag],
                args=args,
                out_dir=out_dir,
                exp3_dir=exp3_dir,
                device=device,
                compute_dtype=compute_dtype,
                tabular=tabular,
                meta=meta,
            )

    summary = _rebuild_summary(out_dir, meta)
    print(f"\n[Exp4] Done in {time.time() - t_all:.1f}s -> {out_dir / 'summary.json'}", flush=True)
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Borrowed Geometry Experiment 4 runner (Scale Law)")
    p.add_argument("--phases", type=str, default=",".join(ALL_PHASES))
    p.add_argument("--out-dir", type=str, default="studies/borrowed_geometry/results/exp4")
    p.add_argument("--exp3-dir", type=str, default=None, help="Optional dir with Exp 3 probes for reuse")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype", type=str, default="bfloat16", choices=list(DTYPE_MAP))
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--cleanup-hf-cache", action="store_true")
    p.add_argument("--dryrun-synthetic", action="store_true")
    return p.parse_args(argv)


if __name__ == "__main__":
    run_exp4(parse_args())
