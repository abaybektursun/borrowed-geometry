"""Experiment 3 runner: Pure-Linear Qwen2.5, Mistral-7B 3rd Family, Continuous Probes & Real Tabular.

Modular, phase-resumable runner across 3 phases:
  - ``qwen_3a``    : Pure-linear Qwen2.5-7B (NO InputStatsMatcher, mid=L10-15) across 1A multi-seed,
                     C1a, C1c, C2 + continuous attention probes + causal head ablations +
                     zero-shot Real Rotated Tabular transfer & causal ablation on California Housing.
  - ``mistral_3b`` : 3rd distinct LLM family (Mistral-7B-v0.1, mid=L12-17, rope_theta=10,000)
                     with Gate-3 parity, full L0->L31 English probe, L12 calibration, 1A/C1a/C2
                     arms, discrete & continuous mechanistic suites, and zero-shot Real Tabular.
  - ``llama_3c``   : Llama-3.1-8B (reusing Exp 2 checkpoints/probes if available via ``--exp2-dir``)
                     continuous attention probes on C1a/C2, real tabular analytical baselines,
                     zero-shot synthetic->real eval + causal ablation, MT-RoPE-RandPos synthetic->real,
                     and in-domain Real Rotated California Housing training + cross-dataset transfer.

Memory discipline:
  Loads each 7B/8B HF model ONCE per family, runs Gate-3 parity + optional English probe +
  optional calibration, extracts needed FrozenHFSlice objects to CPU, and immediately frees
  the HF model + GPU cache before running any training/eval/mechanistic work.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import shutil
import time
from pathlib import Path
from typing import Any

import torch
import transformers
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    LlamaConfig,
    LlamaForCausalLM,
    MistralConfig,
    MistralForCausalLM,
    Qwen2Config,
    Qwen2ForCausalLM,
)

from studies.borrowed_geometry.lib.backbones import (
    FrozenHFSlice,
    InputStatsMatcher,
    RoPETransformer,
    _get_base_backbone,
    calibrate_layer_stats,
)
from studies.borrowed_geometry.lib.mechanistic import (
    probe_continuous_task_attention,
    probe_english_heads,
    probe_task_attention_alignment,
    run_causal_head_ablation,
)
from studies.borrowed_geometry.lib.tasks import (
    AssociativeRecallTask,
    InContextLDSTask,
    InContextLinearRegressionTask,
    InContextNonlinearRegressionTask,
    RealRotatedTabularTask,
    eval_c1_analytical_baselines,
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
    CALIBRATION_TEXTS,
    DTYPE_MAP,
    _atomic_write_json,
    _extract_rope_base,
    _gate3_parity_check,
)
from studies.borrowed_geometry.run_exp2 import _MockTokenizer

ALL_PHASES: tuple[str, ...] = ("qwen_3a", "mistral_3b", "llama_3c")
REAL_DATASETS: tuple[str, ...] = ("cal_housing", "diabetes", "breast_cancer")

QWEN_PROD_SLICE: tuple[int, int] = (10, 15)
QWEN_DRY_SLICE: tuple[int, int] = (5, 8)

MISTRAL_PROD_SLICE: tuple[int, int] = (12, 17)
MISTRAL_DRY_SLICE: tuple[int, int] = (6, 9)

LLAMA_PROD_SLICE: tuple[int, int] = (12, 17)
LLAMA_DRY_SLICE: tuple[int, int] = (6, 9)


# ---------------------------------------------------------------------------
# Tabular dataset loading (real or deterministic synthetic dryrun)
# ---------------------------------------------------------------------------

def _make_synthetic_tabular_splits(name: str, seed: int, raw_dim: int) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    n_train, n_test = 160, 96  # >= 64 so L=64 without replacement works cleanly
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
            "cal_housing": _make_synthetic_tabular_splits("cal_housing", seed=3001, raw_dim=8),
            "diabetes": _make_synthetic_tabular_splits("diabetes", seed=3002, raw_dim=10),
            "breast_cancer": _make_synthetic_tabular_splits("breast_cancer", seed=3003, raw_dim=16),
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
    if task_kind == "c1_linear":
        return InContextLinearRegressionTask(d=8, noise_std=0.1)
    if task_kind == "c1_nonlinear":
        return InContextNonlinearRegressionTask(d=4, hidden=16, noise_std=0.1)
    if task_kind == "c2_lds":
        return InContextLDSTask(d=6, rho=0.98)
    if task_kind in REAL_DATASETS:
        assert tabular is not None, f"tabular bundle required for {task_kind}"
        x_tr, y_tr = tabular[task_kind]["train"]
        # Fit Bayes-Ridge effective noise_std strictly on train split: lam = d * (1 - R^2) / R^2.
        w_tr = torch.linalg.lstsq(x_tr.double(), y_tr.double().unsqueeze(-1)).solution
        resid = y_tr.double() - (x_tr.double() @ w_tr).squeeze(-1)
        r2_tr = max(0.05, min(0.99, 1.0 - float((resid * resid).mean().item()) / max(float((y_tr.double() ** 2).mean().item()), 1e-8)))
        eff_noise_std = math.sqrt((1.0 - r2_tr) / r2_tr)
        x_s, y_s = tabular[task_kind][split]
        return RealRotatedTabularTask(x_s, y_s, name=f"{task_kind}_{split}", noise_std=eff_noise_std)
    raise ValueError(f"Unknown task_kind: {task_kind!r}")


def _task_loss_kind(task_kind: str) -> str:
    return "bce" if task_kind == "assoc_recall" else "mse"


def _resolve_ckpt_path(ckpt_name: str, out_dir: Path, exp2_dir: Path | None) -> Path | None:
    local = out_dir / "ckpts" / ckpt_name
    if local.exists():
        return local
    if exp2_dir is not None:
        ext = exp2_dir / "ckpts" / ckpt_name
        if ext.exists():
            return ext
    return None


def _maybe_reuse_exp2_probe(family: str, out_dir: Path, exp2_dir: Path | None) -> Path:
    dst = out_dir / "probes" / f"{family}_english_probe.json"
    if not dst.exists() and exp2_dir is not None:
        src = exp2_dir / "probes" / f"{family}_english_probe.json"
        if src.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            print(f"[Exp3 Probe:{family}] reused Exp 2 probe from {src}", flush=True)
    return dst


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
    )
    missing, unexpected = model.load_state_dict(ckpt["trainable_state_dict"], strict=False)
    trainable_names = {k for k, p in model.named_parameters() if p.requires_grad}
    missing_trainable = trainable_names & set(missing)
    if missing_trainable or unexpected:
        raise RuntimeError(
            f"Checkpoint {ckpt_path} mismatch: missing_trainable={sorted(missing_trainable)}, unexpected={unexpected}"
        )
    return model


# ---------------------------------------------------------------------------
# Phase specs: arms, zero-shot evals, and mechanistic suites
# ---------------------------------------------------------------------------

def build_arm_specs(
    args: argparse.Namespace,
    phases: list[str],
    out_dir: Path,
    exp2_dir: Path | None,
) -> list[dict[str, Any]]:
    dry = args.dryrun_synthetic
    bs = min(args.batch_size, 8) if dry else args.batch_size
    eval_n, eval_bs = (16, 8) if dry else (512, 64)
    ckpts_dir = out_dir / "ckpts"

    def _cfg(
        steps: int,
        lr: float,
        min_l: int,
        max_l: int,
        eval_ls: tuple[int, ...],
        seed: int = 42,
        loss_kind: str = "bce",
        rand_pos_max: int = 0,
        eval_every: int = 1000,
        log_every: int = 500,
        save_ckpt: str | None = None,
    ) -> TrainConfig:
        s = 3 if dry else steps
        return TrainConfig(
            seed=seed,
            total_steps=s,
            batch_size=bs,
            lr=lr,
            warmup_steps=1 if dry else min(500, max(1, s // 10)),
            train_min_len=min_l,
            train_max_len=max_l,
            eval_lengths=eval_ls,
            eval_every=3 if dry else min(eval_every, s),
            eval_samples_per_length=eval_n,
            eval_batch_size=eval_bs,
            log_every=2 if dry else min(log_every, s),
            rand_pos_max=rand_pos_max,
            loss_kind=loss_kind,
            save_checkpoint_path=str(ckpts_dir / save_ckpt) if save_ckpt else None,
        )

    ev_1a = (4, 8, 12, 20, 30, 60)
    ev_c1 = (8, 16, 32, 64)
    ev_c2 = (16, 32, 64)
    ev_real = (16, 32, 64)

    arms: list[dict[str, Any]] = []

    if "qwen_3a" in phases:
        for s in (43, 44):
            arms.append({
                "name": f"qwen_1a_mid_s{s}", "phase": "qwen_3a", "model_family": "qwen",
                "task_kind": "assoc_recall", "backbone_kind": "mid", "seed": s,
                "train_cfg": _cfg(7000, 1e-3, 2, 8, ev_1a, seed=s),
            })
        arms.append({
            "name": "c1a_qwen_mid", "phase": "qwen_3a", "model_family": "qwen",
            "task_kind": "c1_linear", "backbone_kind": "mid", "seed": 42,
            "train_cfg": _cfg(5000, 1e-3, 4, 16, ev_c1, seed=42, loss_kind="mse", save_ckpt="c1a_qwen_mid.pt"),
        })
        arms.append({
            "name": "c1a_qwen_row_shuffle", "phase": "qwen_3a", "model_family": "qwen",
            "task_kind": "c1_linear", "backbone_kind": "row_shuffle", "seed": 42,
            "train_cfg": _cfg(5000, 1e-3, 4, 16, ev_c1, seed=42, loss_kind="mse", save_ckpt="c1a_qwen_row_shuffle.pt"),
        })
        arms.append({
            "name": "c1c_qwen_mid", "phase": "qwen_3a", "model_family": "qwen",
            "task_kind": "c1_nonlinear", "backbone_kind": "mid", "seed": 42,
            "train_cfg": _cfg(5000, 1e-3, 4, 16, ev_c1, seed=42, loss_kind="mse"),
        })
        arms.append({
            "name": "c2_qwen_mid", "phase": "qwen_3a", "model_family": "qwen",
            "task_kind": "c2_lds", "backbone_kind": "mid", "seed": 42,
            "train_cfg": _cfg(5000, 1e-3, 16, 16, ev_c2, seed=42, loss_kind="mse", save_ckpt="c2_qwen_mid.pt"),
        })
        arms.append({
            "name": "c2_qwen_row_shuffle", "phase": "qwen_3a", "model_family": "qwen",
            "task_kind": "c2_lds", "backbone_kind": "row_shuffle", "seed": 42,
            "train_cfg": _cfg(5000, 1e-3, 16, 16, ev_c2, seed=42, loss_kind="mse"),
        })

    if "mistral_3b" in phases:
        arms.append({
            "name": "mistral_1a_mid", "phase": "mistral_3b", "model_family": "mistral",
            "task_kind": "assoc_recall", "backbone_kind": "mid", "seed": 42,
            "train_cfg": _cfg(6000, 1e-3, 2, 8, ev_1a, seed=42, save_ckpt="mistral_1a_mid.pt"),
        })
        arms.append({
            "name": "mistral_1a_mid_stats", "phase": "mistral_3b", "model_family": "mistral",
            "task_kind": "assoc_recall", "backbone_kind": "mid_stats", "seed": 42,
            "train_cfg": _cfg(6000, 1e-3, 2, 8, ev_1a, seed=42, save_ckpt="mistral_1a_mid_stats.pt"),
        })
        arms.append({
            "name": "mistral_1a_row_shuffle", "phase": "mistral_3b", "model_family": "mistral",
            "task_kind": "assoc_recall", "backbone_kind": "row_shuffle", "seed": 42,
            "train_cfg": _cfg(6000, 1e-3, 2, 8, ev_1a, seed=42),
        })
        arms.append({
            "name": "c1a_mistral_mid", "phase": "mistral_3b", "model_family": "mistral",
            "task_kind": "c1_linear", "backbone_kind": "mid", "seed": 42,
            "train_cfg": _cfg(5000, 1e-3, 4, 16, ev_c1, seed=42, loss_kind="mse", save_ckpt="c1a_mistral_mid.pt"),
        })
        arms.append({
            "name": "c1a_mistral_row_shuffle", "phase": "mistral_3b", "model_family": "mistral",
            "task_kind": "c1_linear", "backbone_kind": "row_shuffle", "seed": 42,
            "train_cfg": _cfg(5000, 1e-3, 4, 16, ev_c1, seed=42, loss_kind="mse", save_ckpt="c1a_mistral_row_shuffle.pt"),
        })
        arms.append({
            "name": "c2_mistral_mid", "phase": "mistral_3b", "model_family": "mistral",
            "task_kind": "c2_lds", "backbone_kind": "mid", "seed": 42,
            "train_cfg": _cfg(5000, 1e-3, 16, 16, ev_c2, seed=42, loss_kind="mse", save_ckpt="c2_mistral_mid.pt"),
        })
        arms.append({
            "name": "c2_mistral_row_shuffle", "phase": "mistral_3b", "model_family": "mistral",
            "task_kind": "c2_lds", "backbone_kind": "row_shuffle", "seed": 42,
            "train_cfg": _cfg(5000, 1e-3, 16, 16, ev_c2, seed=42, loss_kind="mse"),
        })

    if "llama_3c" in phases:
        # Fallback training if Exp 2 Llama checkpoints are not supplied via --exp2-dir
        has_exp2_c1a = exp2_dir is not None and (exp2_dir / "ckpts" / "c1a_llama_mid_stats.pt").exists()
        has_exp2_c2 = exp2_dir is not None and (exp2_dir / "ckpts" / "c2_llama_mid_stats.pt").exists()
        if not has_exp2_c1a:
            arms.append({
                "name": "c1a_llama_mid_stats", "phase": "llama_3c", "model_family": "llama",
                "task_kind": "c1_linear", "backbone_kind": "mid_stats", "seed": 42,
                "train_cfg": _cfg(5000, 1e-3, 4, 16, ev_c1, seed=42, loss_kind="mse",
                                  save_ckpt="c1a_llama_mid_stats.pt"),
            })
        if not has_exp2_c2:
            arms.append({
                "name": "c2_llama_mid_stats", "phase": "llama_3c", "model_family": "llama",
                "task_kind": "c2_lds", "backbone_kind": "mid_stats", "seed": 42,
                "train_cfg": _cfg(5000, 1e-3, 16, 16, ev_c2, seed=42, loss_kind="mse",
                                  save_ckpt="c2_llama_mid_stats.pt"),
            })

        # Synthetic C1a MT-RoPE-RandPos (for synthetic->real zero-shot eval)
        arms.append({
            "name": "c1a_mt_rope_randpos", "phase": "llama_3c", "model_family": "mt",
            "task_kind": "c1_linear", "backbone_kind": "mt_rope", "seed": 42,
            "mt_num_layers": 4, "mt_rope_base": 500_000.0,
            "train_cfg": _cfg(8000, 1e-3, 4, 16, ev_c1, seed=42, loss_kind="mse",
                              rand_pos_max=140, save_ckpt="c1a_mt_rope_randpos.pt"),
        })

        # In-domain Real Rotated California Housing training (train on cal_train, eval on cal_test + cross-dataset)
        for name, fam, bb, steps, rp, ckpt in (
            ("real_cal_llama_mid_stats", "llama", "mid_stats", 3000, 0, "real_cal_llama_mid_stats.pt"),
            ("real_cal_llama_row_shuffle", "llama", "row_shuffle", 3000, 0, None),
            ("real_cal_llama_frt_rope", "llama", "frt_rope", 3000, 0, None),
            ("real_cal_mt_rope_randpos", "mt", "mt_rope", 5000, 140, None),
            ("real_cal_mt_rope", "mt", "mt_rope", 5000, 0, None),
        ):
            arms.append({
                "name": name, "phase": "llama_3c", "model_family": fam,
                "task_kind": "cal_housing", "backbone_kind": bb, "seed": 42,
                "mt_num_layers": 4 if bb == "mt_rope" else None, "mt_rope_base": 500_000.0,
                "cross_eval_datasets": ("diabetes", "breast_cancer"),
                "train_cfg": _cfg(steps, 1e-3, 4, 16, ev_real, seed=42, loss_kind="mse",
                                  rand_pos_max=rp, eval_every=500, log_every=250, save_ckpt=ckpt),
            })

    return arms


def _zs_eval_specs(phases: list[str]) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    if "qwen_3a" in phases:
        specs.append({
            "name": "zs_qwen_c1a_real_tabular", "phase": "qwen_3a", "model_family": "qwen",
            "models": [
                {"label": "c1a_qwen_mid", "ckpt": "c1a_qwen_mid.pt", "backbone_kind": "mid", "use_stats_matcher": False},
                {"label": "c1a_qwen_row_shuffle", "ckpt": "c1a_qwen_row_shuffle.pt", "backbone_kind": "row_shuffle", "use_stats_matcher": False},
            ],
        })
    if "mistral_3b" in phases:
        specs.append({
            "name": "zs_mistral_c1a_real_tabular", "phase": "mistral_3b", "model_family": "mistral",
            "models": [
                {"label": "c1a_mistral_mid", "ckpt": "c1a_mistral_mid.pt", "backbone_kind": "mid", "use_stats_matcher": False},
                {"label": "c1a_mistral_row_shuffle", "ckpt": "c1a_mistral_row_shuffle.pt", "backbone_kind": "row_shuffle", "use_stats_matcher": False},
            ],
        })
    if "llama_3c" in phases:
        specs.extend([
            {
                "name": "zs_llama_c1a_real_tabular", "phase": "llama_3c", "model_family": "llama",
                "models": [
                    {"label": "c1a_llama_mid_stats", "ckpt": "c1a_llama_mid_stats.pt", "backbone_kind": "mid", "use_stats_matcher": True},
                ],
            },
            {
                "name": "zs_mt_rope_randpos_c1a_real_tabular", "phase": "llama_3c", "model_family": "mt",
                "models": [
                    {"label": "c1a_mt_rope_randpos", "ckpt": "c1a_mt_rope_randpos.pt", "backbone_kind": "mt_rope",
                     "mt_num_layers": 4, "mt_rope_base": 500_000.0, "use_stats_matcher": False},
                ],
            },
        ])
    return specs


def _mech_specs(phases: list[str]) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    if "qwen_3a" in phases:
        specs.extend([
            {"name": "c1a_qwen_mid_mech", "phase": "qwen_3a", "model_family": "qwen",
             "kind": "cont_plus_ablate", "task_kind": "c1_linear", "probe_task_kind": "c1_linear",
             "ckpt": "c1a_qwen_mid.pt", "use_stats_matcher": False,
             "ab_lengths": [16, 32, 64], "ab_ks": (1, 2, 4, 8, 16)},
            {"name": "c2_qwen_mid_mech", "phase": "qwen_3a", "model_family": "qwen",
             "kind": "cont_plus_ablate", "task_kind": "c2_lds", "probe_task_kind": "c2_lds",
             "ckpt": "c2_qwen_mid.pt", "use_stats_matcher": False,
             "ab_lengths": [16, 32, 64], "ab_ks": (1, 2, 4, 8, 16)},
            {"name": "zs_cal_qwen_mid_mech", "phase": "qwen_3a", "model_family": "qwen",
             "kind": "cont_plus_ablate", "task_kind": "cal_housing", "probe_task_kind": "real_tabular",
             "ckpt": "c1a_qwen_mid.pt", "use_stats_matcher": False,
             "ab_lengths": [32, 64], "ab_ks": (1, 2, 4, 8)},
        ])
    if "mistral_3b" in phases:
        specs.extend([
            {"name": "mistral_1a_mech", "phase": "mistral_3b", "model_family": "mistral",
             "kind": "mistral_1a_dual", "task_kind": "assoc_recall",
             "ckpt_mid": "mistral_1a_mid.pt", "ckpt_mid_stats": "mistral_1a_mid_stats.pt",
             "ab_lengths": [4, 8, 30, 60], "ab_ks": (1, 2, 4, 8, 16)},
            {"name": "c1a_mistral_mid_mech", "phase": "mistral_3b", "model_family": "mistral",
             "kind": "cont_plus_ablate", "task_kind": "c1_linear", "probe_task_kind": "c1_linear",
             "ckpt": "c1a_mistral_mid.pt", "use_stats_matcher": False,
             "ab_lengths": [16, 32, 64], "ab_ks": (1, 2, 4, 8, 16)},
            {"name": "c2_mistral_mid_mech", "phase": "mistral_3b", "model_family": "mistral",
             "kind": "cont_plus_ablate", "task_kind": "c2_lds", "probe_task_kind": "c2_lds",
             "ckpt": "c2_mistral_mid.pt", "use_stats_matcher": False,
             "ab_lengths": [16, 32, 64], "ab_ks": (1, 2, 4, 8, 16)},
            {"name": "zs_cal_mistral_mid_mech", "phase": "mistral_3b", "model_family": "mistral",
             "kind": "cont_plus_ablate", "task_kind": "cal_housing", "probe_task_kind": "real_tabular",
             "ckpt": "c1a_mistral_mid.pt", "use_stats_matcher": False,
             "ab_lengths": [32, 64], "ab_ks": (1, 2, 4, 8)},
        ])
    if "llama_3c" in phases:
        specs.extend([
            {"name": "c1a_llama_cont_attn", "phase": "llama_3c", "model_family": "llama",
             "kind": "cont_only", "task_kind": "c1_linear", "probe_task_kind": "c1_linear",
             "ckpt": "c1a_llama_mid_stats.pt", "use_stats_matcher": True},
            {"name": "c2_llama_cont_attn", "phase": "llama_3c", "model_family": "llama",
             "kind": "cont_only", "task_kind": "c2_lds", "probe_task_kind": "c2_lds",
             "ckpt": "c2_llama_mid_stats.pt", "use_stats_matcher": True},
            {"name": "zs_cal_llama_mid_stats_mech", "phase": "llama_3c", "model_family": "llama",
             "kind": "cont_plus_ablate", "task_kind": "cal_housing", "probe_task_kind": "real_tabular",
             "ckpt": "c1a_llama_mid_stats.pt", "use_stats_matcher": True,
             "ab_lengths": [32, 64], "ab_ks": (1, 2, 4, 8)},
            {"name": "real_cal_llama_mid_stats_mech", "phase": "llama_3c", "model_family": "llama",
             "kind": "cont_plus_ablate", "task_kind": "cal_housing", "probe_task_kind": "real_tabular",
             "ckpt": "real_cal_llama_mid_stats.pt", "use_stats_matcher": True,
             "ab_lengths": [32, 64], "ab_ks": (1, 2, 4, 8)},
        ])
    return specs


# ---------------------------------------------------------------------------
# Family loader (Qwen2.5, Mistral, Llama) with strict memory hygiene
# ---------------------------------------------------------------------------

def _family_slice_bounds(family: str, dry: bool) -> tuple[int, int]:
    if family == "qwen":
        return QWEN_DRY_SLICE if dry else QWEN_PROD_SLICE
    if family == "mistral":
        return MISTRAL_DRY_SLICE if dry else MISTRAL_PROD_SLICE
    if family == "llama":
        return LLAMA_DRY_SLICE if dry else LLAMA_PROD_SLICE
    raise ValueError(f"Unknown family: {family!r}")


def _family_model_id(family: str, args: argparse.Namespace) -> str:
    if family == "qwen":
        return args.qwen_model_id
    if family == "mistral":
        return args.mistral_model_id
    if family == "llama":
        return args.llama_model_id
    raise ValueError(f"Unknown family: {family!r}")


def _dryrun_config_and_model(family: str, instantiate: bool) -> tuple[Any, torch.nn.Module | None, Any | None, str]:
    if family == "qwen":
        cfg: Any = Qwen2Config(
            vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=14,
            num_attention_heads=8, num_key_value_heads=4, max_position_embeddings=256,
            rope_theta=1_000_000.0,
        )
        if not instantiate:
            return cfg, None, None, "synthetic_qwen2_14L_h64"
        torch.manual_seed(1042)
        return cfg, Qwen2ForCausalLM(cfg), _MockTokenizer(vocab_size=256, bos_token_id=None, eos_token_id=2), "synthetic_qwen2_14L_h64"
    if family == "mistral":
        cfg = MistralConfig(
            vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=16,
            num_attention_heads=8, num_key_value_heads=4, max_position_embeddings=256,
            sliding_window=32, rope_theta=10_000.0,
        )
        if not instantiate:
            return cfg, None, None, "synthetic_mistral_16L_h64"
        torch.manual_seed(2042)
        return cfg, MistralForCausalLM(cfg), _MockTokenizer(vocab_size=256, bos_token_id=1, eos_token_id=2), "synthetic_mistral_16L_h64"
    if family == "llama":
        cfg = LlamaConfig(
            vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=16,
            num_attention_heads=8, num_key_value_heads=4, max_position_embeddings=256,
            rope_theta=500_000.0,
        )
        if not instantiate:
            return cfg, None, None, "synthetic_llama_16L_h64"
        torch.manual_seed(42)
        return cfg, LlamaForCausalLM(cfg), _MockTokenizer(vocab_size=256, bos_token_id=1, eos_token_id=2), "synthetic_llama_16L_h64"
    raise ValueError(f"Unknown family: {family!r}")


def _load_family_and_extract(
    family: str,
    args: argparse.Namespace,
    compute_dtype: torch.dtype,
    device: torch.device,
    needed_slices: set[str],
    need_mid_stats: bool,
    probe_path: Path,
    need_probe: bool,
    probe_all_layers: bool = False,
    existing_family_meta: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, FrozenHFSlice], tuple[torch.Tensor, torch.Tensor] | None]:
    mid_s, mid_e = _family_slice_bounds(family, args.dryrun_synthetic)
    model_id = _family_model_id(family, args)
    need_weights = bool(needed_slices) or need_mid_stats or (need_probe and not probe_path.exists())

    if not need_weights:
        if args.dryrun_synthetic:
            cfg, _, _, model_label = _dryrun_config_and_model(family, instantiate=False)
        else:
            cfg = AutoConfig.from_pretrained(model_id)
            model_label = model_id
        text_cfg = getattr(cfg, "text_config", cfg)
        meta = {
            "model_id": model_label,
            "hidden_dim": int(text_cfg.hidden_size),
            "intermediate_dim": int(text_cfg.intermediate_size),
            "num_layers": int(text_cfg.num_hidden_layers),
            "num_heads": int(text_cfg.num_attention_heads),
            "rope_base": _extract_rope_base(cfg),
            "mid_slice": [mid_s, mid_e],
            "slice_len": mid_e - mid_s + 1,
            "gate3_max_abs_diff": existing_family_meta.get("gate3_max_abs_diff") if existing_family_meta else None,
        }
        print(f"[Exp3 Startup:{family}] config-only load (no frozen slices/probe pending)", flush=True)
        return meta, {}, None

    if args.dryrun_synthetic:
        _, hf_model, tokenizer, model_label = _dryrun_config_and_model(family, instantiate=True)
        assert hf_model is not None and tokenizer is not None
        rotary_fp32 = copy.deepcopy(_get_base_backbone(hf_model).rotary_emb)
        hf_model = hf_model.to(dtype=compute_dtype)
        _get_base_backbone(hf_model).rotary_emb = rotary_fp32
        hf_model = hf_model.to(device).eval()
    else:
        dtype_kw = "dtype" if int(transformers.__version__.split(".")[0]) >= 5 else "torch_dtype"
        hf_model = AutoModelForCausalLM.from_pretrained(
            model_id, low_cpu_mem_usage=True, use_safetensors=True, **{dtype_kw: compute_dtype}
        ).to(device).eval()
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model_label = model_id

    text_cfg = getattr(hf_model.config, "text_config", hf_model.config)
    hidden_dim = int(text_cfg.hidden_size)
    inter_dim = int(text_cfg.intermediate_size)
    num_layers = int(text_cfg.num_hidden_layers)
    num_heads = int(text_cfg.num_attention_heads)
    rope_base = _extract_rope_base(hf_model.config)
    gate3_diff = _gate3_parity_check(hf_model, compute_dtype, hidden_dim)
    print(
        f"[Exp3 Startup:{family}] model={model_label} layers={num_layers} H={hidden_dim} I={inter_dim} "
        f"heads={num_heads} rope_base={rope_base:g} mid=L{mid_s}-{mid_e} gate3_max_abs_diff={gate3_diff:.3e}",
        flush=True,
    )

    slices: dict[str, FrozenHFSlice] = {}
    for skey, mode in (("mid", "pretrained"), ("row_shuffle", "row_shuffle")):
        if skey in needed_slices:
            slices[skey] = FrozenHFSlice.from_hf_model(
                hf_model, mid_s, mid_e, compute_dtype=compute_dtype, mode=mode, shuffle_seed=42
            ).to("cpu")

    mid_stats: tuple[torch.Tensor, torch.Tensor] | None = None
    if need_mid_stats:
        ids_list = [tokenizer(t, return_tensors="pt", add_special_tokens=True)["input_ids"] for t in CALIBRATION_TEXTS]
        mid_stats = calibrate_layer_stats(hf_model, ids_list, layer_idx=mid_s, device=None, skip_bos=True)
        print(
            f"[Exp3 Startup:{family}] calibrated mid stats at L{mid_s}: "
            f"mean_abs={mid_stats[0].abs().mean().item():.4f} std_mean={mid_stats[1].mean().item():.4f}",
            flush=True,
        )

    if need_probe and not probe_path.exists():
        n_pass, rep_len = (4, 8) if args.dryrun_synthetic else (64, 50)
        probe_layers = list(range(num_layers)) if probe_all_layers else list(range(mid_s, mid_e + 1))
        t_p = time.time()
        probe_res = probe_english_heads(
            hf_model=hf_model,
            tokenizer=tokenizer,
            layer_indices=probe_layers,
            device=device,
            n_passages=n_pass,
            repeat_len=rep_len,
        )
        probe_res["model_id"] = model_label
        probe_res["wall_s"] = round(time.time() - t_p, 2)
        _atomic_write_json(probe_path, probe_res)
        top_ind = sorted(probe_res["heads"], key=lambda h: -h["induction"])[:3]
        top_str = ", ".join(f"L{h['layer']}H{h['head']}={h['induction']:.3f}" for h in top_ind)
        print(
            f"[Exp3 Probe:{family}] saved {probe_path.name} ({len(probe_layers)}L, {probe_res['wall_s']}s) "
            f"top_ind=[{top_str}]",
            flush=True,
        )

    del hf_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    meta = {
        "model_id": model_label,
        "hidden_dim": hidden_dim,
        "intermediate_dim": inter_dim,
        "num_layers": num_layers,
        "num_heads": num_heads,
        "rope_base": rope_base,
        "mid_slice": [mid_s, mid_e],
        "slice_len": mid_e - mid_s + 1,
        "gate3_max_abs_diff": gate3_diff,
    }
    return meta, slices, mid_stats


# ---------------------------------------------------------------------------
# Execution helpers: baselines, arms, zero-shot tabular evals, mechanistic
# ---------------------------------------------------------------------------

def _run_real_tabular_baselines(
    out_dir: Path,
    tabular: dict[str, dict[str, tuple[torch.Tensor, torch.Tensor]]],
    dry: bool,
    resume: bool,
) -> None:
    base_dir = out_dir / "baselines"
    base_dir.mkdir(parents=True, exist_ok=True)
    n_samples, bs = (16, 8) if dry else (512, 64)
    for ds_name in REAL_DATASETS:
        p = base_dir / f"real_{ds_name}.json"
        if resume and p.exists():
            continue
        t0 = time.time()
        task = _make_task(ds_name, tabular=tabular, split="test")
        res = eval_c1_analytical_baselines(task, lengths=(16, 32, 64), samples_per_length=n_samples, batch_size=bs)
        _atomic_write_json(
            p,
            {
                "dataset": ds_name,
                "split": "test",
                "n_rows_test": int(task.X.shape[0]),
                "d": int(task.d),
                "noise_std": float(task.noise_std),
                "samples_per_length": n_samples,
                "batch_size": bs,
                "wall_s": round(time.time() - t0, 2),
                "by_length": res,
            },
        )
        print(f"[Exp3 Baselines] saved {p.name} ({time.time() - t0:.2f}s)", flush=True)


def _run_arm(
    spec: dict[str, Any],
    args: argparse.Namespace,
    compute_dtype: torch.dtype,
    device: torch.device,
    family_meta: dict[str, Any],
    slices: dict[str, FrozenHFSlice],
    mid_stats: tuple[torch.Tensor, torch.Tensor] | None,
    tabular: dict[str, dict[str, tuple[torch.Tensor, torch.Tensor]]] | None,
) -> dict[str, Any]:
    name = spec["name"]
    bb_kind = spec["backbone_kind"]
    task_kind = spec["task_kind"]
    is_real_in_domain = task_kind in REAL_DATASETS
    train_task = _make_task(task_kind, tabular=tabular, split="train" if is_real_in_domain else "test")
    eval_task = _make_task(task_kind, tabular=tabular, split="test") if is_real_in_domain else None
    loss_kind = _task_loss_kind(task_kind)
    cfg: TrainConfig = copy.deepcopy(spec["train_cfg"])

    stats_matcher: InputStatsMatcher | None = None
    shared_slice: FrozenHFSlice | None = None
    slice_indices: list[int] | None = None
    rope_base: float = float(spec.get("mt_rope_base", family_meta.get("rope_base", 500_000.0)))
    model_id: str = str(family_meta.get("model_id", "MT-RoPE"))

    if bb_kind in ("mid", "mid_stats", "row_shuffle"):
        skey = "mid" if bb_kind == "mid_stats" else bb_kind
        shared_slice = slices[skey]
        backbone: torch.nn.Module = shared_slice
        slice_indices = list(shared_slice.layer_indices)
        rope_base = float(family_meta["rope_base"])
        if bb_kind == "mid_stats":
            assert mid_stats is not None
            stats_matcher = InputStatsMatcher(mid_stats[0], mid_stats[1], learnable_affine=True)
    elif bb_kind == "frt_rope":
        rope_base = float(family_meta["rope_base"])
        backbone = RoPETransformer(
            hidden_dim=family_meta["hidden_dim"],
            num_layers=family_meta["slice_len"],
            n_heads=family_meta["num_heads"],
            intermediate_dim=family_meta["intermediate_dim"],
            rope_base=rope_base,
            init_seed=spec["seed"],
            freeze=True,
            compute_dtype=compute_dtype,
        )
    elif bb_kind == "mt_rope":
        mt_layers = int(spec["mt_num_layers"])
        mt_h, mt_heads, mt_i = (64, 4, 128) if args.dryrun_synthetic else (256, 8, 1024)
        model_id = f"MT-RoPE-{mt_layers}L-h{mt_h}-base{int(rope_base)}"
        backbone = RoPETransformer(
            hidden_dim=mt_h,
            num_layers=mt_layers,
            n_heads=mt_heads,
            intermediate_dim=mt_i,
            rope_base=rope_base,
            init_seed=spec["seed"],
            freeze=False,
        )
    else:
        raise ValueError(f"Unknown backbone_kind: {bb_kind!r}")

    model = LinearTransferModel(
        backbone=backbone,
        input_dim=train_task.input_dim,
        output_dim=train_task.output_dim,
        stats_matcher=stats_matcher,
        init_seed=spec["seed"],
        loss_kind=loss_kind,
    )
    print(
        f"\n=== [{name}] phase={spec['phase']} task={task_kind} bb={bb_kind} "
        f"trainable={model.trainable_param_count():,} frozen={model.frozen_param_count():,} "
        f"steps={cfg.total_steps} lr={cfg.lr:g} ===",
        flush=True,
    )

    cross_eval: dict[str, Any] = {}
    try:
        res = train_transfer(model, train_task, cfg, device=device, verbose=True, eval_task=eval_task)
        if spec.get("cross_eval_datasets"):
            ev_n, ev_bs = (8, 8) if args.dryrun_synthetic else (512, 64)
            for ds_name in spec["cross_eval_datasets"]:
                c_task = _make_task(ds_name, tabular=tabular, split="test")
                errs, details = evaluate_lengths(
                    model=model,
                    task=c_task,
                    lengths=(16, 32, 64),
                    batch_size=ev_bs,
                    samples_per_length=ev_n,
                    device=device,
                    return_details=True,
                )
                cross_eval[ds_name] = {"per_length_mse_second_half": errs, "details": details}
                print(
                    f"  [cross-eval {name} -> {ds_name}] "
                    + " ".join(f"L{k}={v:.4f}" for k, v in errs.items()),
                    flush=True,
                )
    finally:
        if shared_slice is not None:
            shared_slice.to("cpu")
        del model
        if shared_slice is None:
            del backbone
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    payload = {
        "arm": name,
        "phase": spec["phase"],
        "model_family": spec["model_family"],
        "task_kind": task_kind,
        "backbone_kind": bb_kind,
        "seed": spec["seed"],
        "model_id": model_id,
        "rope_base": rope_base,
        "slice_indices": slice_indices,
        **res,
    }
    if cross_eval:
        payload["cross_dataset_eval"] = cross_eval
    return payload


def _run_zs_eval(
    espec: dict[str, Any],
    args: argparse.Namespace,
    device: torch.device,
    out_dir: Path,
    exp2_dir: Path | None,
    slices: dict[str, FrozenHFSlice],
    tabular: dict[str, dict[str, tuple[torch.Tensor, torch.Tensor]]],
) -> dict[str, Any]:
    dry = args.dryrun_synthetic
    ev_n, ev_bs = (8, 8) if dry else (512, 64)
    ev_lens = (16, 32, 64)
    t0 = time.time()
    results: dict[str, Any] = {}

    for mcfg in espec["models"]:
        label = mcfg["label"]
        ckpt_path = _resolve_ckpt_path(mcfg["ckpt"], out_dir, exp2_dir)
        if ckpt_path is None:
            raise FileNotFoundError(f"Checkpoint {mcfg['ckpt']} not found for zero-shot eval {espec['name']}")
        bb_kind = mcfg["backbone_kind"]
        shared_slice: FrozenHFSlice | None = None
        if bb_kind in ("mid", "row_shuffle"):
            shared_slice = slices[bb_kind]
            backbone: torch.nn.Module = shared_slice
        elif bb_kind == "mt_rope":
            mt_h, mt_heads, mt_i = (64, 4, 128) if dry else (256, 8, 1024)
            backbone = RoPETransformer(
                hidden_dim=mt_h,
                num_layers=int(mcfg["mt_num_layers"]),
                n_heads=mt_heads,
                intermediate_dim=mt_i,
                rope_base=float(mcfg["mt_rope_base"]),
                init_seed=42,
                freeze=False,
            )
        else:
            raise ValueError(f"Unsupported zero-shot backbone_kind: {bb_kind!r}")

        ref_task = _make_task("cal_housing", tabular=tabular, split="test")
        model = _load_model_from_ckpt(
            backbone=backbone,
            task=ref_task,
            ckpt_path=ckpt_path,
            loss_kind="mse",
            use_stats_matcher=bool(mcfg["use_stats_matcher"]),
        ).to(device)

        per_ds: dict[str, Any] = {}
        try:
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
                    f"[Exp3 ZS-Tabular:{label} -> {ds_name}] "
                    + " ".join(f"L{k}={v:.4f}" for k, v in errs.items()),
                    flush=True,
                )
        finally:
            if shared_slice is not None:
                shared_slice.to("cpu")
            del model
            if shared_slice is None:
                del backbone
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        results[label] = {"ckpt": str(ckpt_path), "datasets": per_ds}

    return {
        "name": espec["name"],
        "phase": espec["phase"],
        "model_family": espec["model_family"],
        "eval_lengths": list(ev_lens),
        "samples_per_length": ev_n,
        "wall_s": round(time.time() - t0, 2),
        "models": results,
    }


def _run_mech_suite(
    mspec: dict[str, Any],
    args: argparse.Namespace,
    device: torch.device,
    out_dir: Path,
    exp2_dir: Path | None,
    mid_slice: FrozenHFSlice,
    english_probe: dict[str, Any],
    tabular: dict[str, dict[str, tuple[torch.Tensor, torch.Tensor]]] | None,
) -> dict[str, Any]:
    dry = args.dryrun_synthetic
    kind = mspec["kind"]
    t0 = time.time()

    payload: dict[str, Any] = {
        "name": mspec["name"],
        "phase": mspec["phase"],
        "model_family": mspec["model_family"],
        "task_kind": mspec["task_kind"],
        "slice_indices": list(mid_slice.layer_indices),
    }

    if kind == "mistral_1a_dual":
        task = _make_task("assoc_recall")
        align_len, align_n = (6, 8) if dry else (20, 64)
        for tag, ckpt_key, use_sm in (
            ("mid", "ckpt_mid", False),
            ("mid_stats", "ckpt_mid_stats", True),
        ):
            ckpt_p = _resolve_ckpt_path(mspec[ckpt_key], out_dir, exp2_dir)
            if ckpt_p is None:
                raise FileNotFoundError(f"Missing checkpoint {mspec[ckpt_key]} for {mspec['name']}")
            mdl = _load_model_from_ckpt(mid_slice, task, ckpt_p, "bce", use_sm).to(device)
            try:
                print(f"[Exp3 Mech:{mspec['name']}] task_alignment on {tag} (L={align_len}, N={align_n})...", flush=True)
                payload[f"task_alignment_{tag}"] = probe_task_attention_alignment(
                    model=mdl, task=task, english_probe=english_probe,
                    device=device, length=align_len, n_samples=align_n, seed=12345,
                )
            finally:
                mid_slice.to("cpu")
                del mdl
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        # Select winning 1a arm by lower final L60 bit_err
        arm_mid = json.loads((out_dir / "arms" / "mistral_1a_mid.json").read_text(encoding="utf-8"))
        arm_ms = json.loads((out_dir / "arms" / "mistral_1a_mid_stats.json").read_text(encoding="utf-8"))
        err_mid = float(arm_mid["final_eval"]["60"])
        err_ms = float(arm_ms["final_eval"]["60"])
        win_tag, win_ckpt, win_sm = (
            ("mistral_1a_mid", mspec["ckpt_mid"], False)
            if err_mid <= err_ms
            else ("mistral_1a_mid_stats", mspec["ckpt_mid_stats"], True)
        )
        payload["winner_arm"] = win_tag
        payload["winner_L60_mid"] = err_mid
        payload["winner_L60_mid_stats"] = err_ms

        ab_lens = [4, 8] if dry else list(mspec["ab_lengths"])
        ks = (1, 2) if dry else tuple(mspec["ab_ks"])
        n_draws, eval_n, eval_bs = (2, 8, 8) if dry else (10, 256, 64)
        win_p = _resolve_ckpt_path(win_ckpt, out_dir, exp2_dir)
        assert win_p is not None
        mdl = _load_model_from_ckpt(mid_slice, task, win_p, "bce", win_sm).to(device)
        try:
            print(
                f"[Exp3 Mech:{mspec['name']}] causal ablation on winner={win_tag} "
                f"(L60 mid={err_mid:.4f}, mid_stats={err_ms:.4f})...",
                flush=True,
            )
            payload["ablation"] = run_causal_head_ablation(
                model=mdl, task=task, english_probe=english_probe,
                eval_lengths=ab_lens, device=device, ks=ks,
                n_rand_draws=n_draws, eval_samples=eval_n, eval_batch_size=eval_bs,
                ablation_modes=("zero", "mean"), seed=42,
            )
        finally:
            mid_slice.to("cpu")
            del mdl
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        payload["wall_s"] = round(time.time() - t0, 2)
        return payload

    # Continuous attention probe (+ optional causal head ablation)
    task = _make_task(mspec["task_kind"], tabular=tabular, split="test")
    loss_kind = _task_loss_kind(mspec["task_kind"])
    ckpt_p = _resolve_ckpt_path(mspec["ckpt"], out_dir, exp2_dir)
    if ckpt_p is None:
        raise FileNotFoundError(f"Missing checkpoint {mspec['ckpt']} for {mspec['name']}")
    payload["ckpt"] = str(ckpt_p)

    mdl = _load_model_from_ckpt(mid_slice, task, ckpt_p, loss_kind, bool(mspec["use_stats_matcher"])).to(device)
    try:
        p_len, p_n, p_bs = (8, 8, 8) if dry else (32, 64, 16)
        print(
            f"[Exp3 Mech:{mspec['name']}] continuous attention probe "
            f"(kind={mspec['probe_task_kind']}, L={p_len}, N={p_n})...",
            flush=True,
        )
        payload["continuous_attention"] = probe_continuous_task_attention(
            model=mdl,
            task=task,
            english_probe=english_probe,
            device=device,
            task_kind=mspec["probe_task_kind"],
            length=p_len,
            n_samples=p_n,
            batch_size=p_bs,
            seed=23456,
        )

        if kind == "cont_plus_ablate":
            ab_lens = [8, 16] if dry else list(mspec["ab_lengths"])
            ks = (1, 2) if dry else tuple(mspec["ab_ks"])
            n_draws, eval_n, eval_bs = (2, 8, 8) if dry else (10, 256, 64)
            print(
                f"[Exp3 Mech:{mspec['name']}] causal head ablation "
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
        mid_slice.to("cpu")
        del mdl
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    payload["wall_s"] = round(time.time() - t0, 2)
    print(f"[Exp3 Mech:{mspec['name']}] done ({payload['wall_s']}s)", flush=True)
    return payload


def _needed_for_family(
    family: str,
    pending_arms: list[dict[str, Any]],
    pending_evals: list[dict[str, Any]],
    pending_mech: list[dict[str, Any]],
) -> tuple[set[str], bool, bool]:
    needed: set[str] = set()
    need_stats = False
    for a in pending_arms:
        if a["model_family"] != family:
            continue
        bb = a["backbone_kind"]
        if bb == "mid_stats":
            needed.add("mid")
            need_stats = True
        elif bb in ("mid", "row_shuffle"):
            needed.add(bb)
    for e in pending_evals:
        if e["model_family"] != family:
            continue
        for mcfg in e["models"]:
            bb = mcfg["backbone_kind"]
            if bb in ("mid", "row_shuffle"):
                needed.add(bb)
    need_probe = False
    for m in pending_mech:
        if m["model_family"] == family:
            needed.add("mid")
            need_probe = True
    return needed, need_stats, need_probe


def _rebuild_summary(
    out_dir: Path,
    meta: dict[str, Any],
    arm_specs: list[dict[str, Any]],
    zs_specs: list[dict[str, Any]],
    mech_specs: list[dict[str, Any]],
) -> dict[str, Any]:
    arms_dir = out_dir / "arms"
    evals_dir = out_dir / "evals"
    mech_dir = out_dir / "mech"
    probes_dir = out_dir / "probes"
    base_dir = out_dir / "baselines"

    ordered_arms = [a["name"] for a in arm_specs]
    disk_arms = [p.stem for p in sorted(arms_dir.glob("*.json"))] if arms_dir.exists() else []
    arms_summary: dict[str, Any] = {}
    for name in dict.fromkeys(ordered_arms + disk_arms):
        p = arms_dir / f"{name}.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        arms_summary[name] = {
            k: d.get(k) for k in (
                "phase", "task_kind", "backbone_kind", "model_family", "seed",
                "slice_indices", "trainable_params", "frozen_params",
                "final_eval", "best_eval", "total_wall_s",
            )
        }
        if "cross_dataset_eval" in d:
            arms_summary[name]["cross_dataset_eval"] = {
                ds: v.get("per_length_mse_second_half") for ds, v in d["cross_dataset_eval"].items()
            }

    ordered_evals = [e["name"] for e in zs_specs]
    disk_evals = [p.stem for p in sorted(evals_dir.glob("*.json"))] if evals_dir.exists() else []
    evals_summary: dict[str, Any] = {}
    for name in dict.fromkeys(ordered_evals + disk_evals):
        p = evals_dir / f"{name}.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        evals_summary[name] = {
            "phase": d.get("phase"),
            "wall_s": d.get("wall_s"),
            "models": {
                mlabel: {ds: dv.get("per_length_mse_second_half") for ds, dv in mval.get("datasets", {}).items()}
                for mlabel, mval in d.get("models", {}).items()
            },
        }

    ordered_mech = [m["name"] for m in mech_specs]
    disk_mech = [p.stem for p in sorted(mech_dir.glob("*.json"))] if mech_dir.exists() else []
    mech_summary: dict[str, Any] = {}
    for name in dict.fromkeys(ordered_mech + disk_mech):
        p = mech_dir / f"{name}.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        entry: dict[str, Any] = {"phase": d.get("phase"), "task_kind": d.get("task_kind"), "wall_s": d.get("wall_s")}
        if "continuous_attention" in d:
            entry["continuous_correlations"] = d["continuous_attention"].get("correlations")
        if "task_alignment_mid" in d:
            entry["correlations_mid"] = d["task_alignment_mid"].get("correlations")
            entry["correlations_mid_stats"] = d["task_alignment_mid_stats"].get("correlations")
            entry["winner_arm"] = d.get("winner_arm")
        if "ablation" in d:
            entry["ablation_metric"] = d["ablation"].get("metric")
            entry["ablation_baseline"] = d["ablation"].get("baseline")
        mech_summary[name] = entry

    pending_arms = [n for n in ordered_arms if n not in arms_summary]
    pending_evals = [n for n in ordered_evals if n not in evals_summary]
    pending_mech = [n for n in ordered_mech if n not in mech_summary]

    summary = {
        "meta": meta,
        "completed_arms_count": len(arms_summary),
        "completed_arms": list(arms_summary.keys()),
        "pending_arms": pending_arms,
        "completed_evals": list(evals_summary.keys()),
        "pending_evals": pending_evals,
        "completed_mech": list(mech_summary.keys()),
        "pending_mech": pending_mech,
        "probes": [p.stem for p in sorted(probes_dir.glob("*.json"))] if probes_dir.exists() else [],
        "baselines": [p.stem for p in sorted(base_dir.glob("*.json"))] if base_dir.exists() else [],
        "arms": arms_summary,
        "evals": evals_summary,
        "mech": mech_summary,
    }
    _atomic_write_json(out_dir / "summary.json", summary)
    return summary


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------

def run_exp3(args: argparse.Namespace) -> dict[str, Any]:
    phases = [p.strip().lower() for p in args.phases.split(",") if p.strip()]
    if not phases or set(phases) - set(ALL_PHASES):
        raise ValueError(f"Invalid --phases {args.phases!r}; expected subset of {','.join(ALL_PHASES)}")

    compute_dtype = DTYPE_MAP[args.dtype]
    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    exp2_dir = Path(args.exp2_dir) if args.exp2_dir else None

    arms_dir = out_dir / "arms"
    evals_dir = out_dir / "evals"
    mech_dir = out_dir / "mech"
    probes_dir = out_dir / "probes"
    for d in (arms_dir, evals_dir, mech_dir, probes_dir):
        d.mkdir(parents=True, exist_ok=True)

    s_path = out_dir / "summary.json"
    existing_meta = json.loads(s_path.read_text(encoding="utf-8")).get("meta", {}) if s_path.exists() else {}
    meta: dict[str, Any] = {
        **existing_meta,
        "dryrun_synthetic": args.dryrun_synthetic,
        "device": args.device,
        "dtype": args.dtype,
        "exp2_dir": str(exp2_dir) if exp2_dir else None,
        "phases_requested": list(dict.fromkeys([*existing_meta.get("phases_requested", []), *phases])),
    }

    arm_specs = build_arm_specs(args, phases, out_dir, exp2_dir)
    zs_specs = _zs_eval_specs(phases)
    mech_specs = _mech_specs(phases)

    pending_arms = [a for a in arm_specs if not (args.resume and (arms_dir / f"{a['name']}.json").exists())]
    pending_evals = [e for e in zs_specs if not (args.resume and (evals_dir / f"{e['name']}.json").exists())]
    pending_mech = [m for m in mech_specs if not (args.resume and (mech_dir / f"{m['name']}.json").exists())]

    need_tabular = (
        ("llama_3c" in phases and any(not (args.resume and (out_dir / "baselines" / f"real_{ds}.json").exists()) for ds in REAL_DATASETS))
        or any(a["task_kind"] in REAL_DATASETS for a in pending_arms)
        or bool(pending_evals)
        or any(m["task_kind"] in REAL_DATASETS for m in pending_mech)
    )
    tabular: dict[str, dict[str, tuple[torch.Tensor, torch.Tensor]]] | None = (
        _load_tabular_bundle(dry=args.dryrun_synthetic) if need_tabular else None
    )

    t_all = time.time()

    phase_family_map = {"qwen_3a": "qwen", "mistral_3b": "mistral", "llama_3c": "llama"}
    for phase in phases:
        family = phase_family_map[phase]
        if phase == "llama_3c":
            assert tabular is not None or all((out_dir / "baselines" / f"real_{ds}.json").exists() for ds in REAL_DATASETS)
            if tabular is not None:
                _run_real_tabular_baselines(out_dir, tabular=tabular, dry=args.dryrun_synthetic, resume=args.resume)

        # Reuse Exp 2 English probes for Qwen and Llama when available
        probe_path = (
            _maybe_reuse_exp2_probe(family, out_dir, exp2_dir)
            if family in ("qwen", "llama")
            else (probes_dir / f"{family}_english_probe.json")
        )

        p_arms_pending = [a for a in pending_arms if a["phase"] == phase]
        p_evals_pending = [e for e in pending_evals if e["phase"] == phase]
        p_mech_pending = [m for m in pending_mech if m["phase"] == phase]

        f_needed, f_stats, f_probe_from_mech = _needed_for_family(family, p_arms_pending, p_evals_pending, p_mech_pending)
        f_need_probe = f_probe_from_mech or (not probe_path.exists())
        has_family_work = bool(f_needed or f_stats or f_need_probe) or any(
            a["model_family"] == family for a in p_arms_pending
        )

        family_slices: dict[str, FrozenHFSlice] = {}
        family_stats: tuple[torch.Tensor, torch.Tensor] | None = None
        if has_family_work or family not in meta:
            f_meta, family_slices, family_stats = _load_family_and_extract(
                family=family,
                args=args,
                compute_dtype=compute_dtype,
                device=device,
                needed_slices=f_needed,
                need_mid_stats=f_stats,
                probe_path=probe_path,
                need_probe=f_need_probe,
                probe_all_layers=(family == "mistral"),
                existing_family_meta=meta.get(family),
            )
            meta[family] = f_meta
            _rebuild_summary(out_dir, meta, arm_specs, zs_specs, mech_specs)

        # 1. Execute arms for this phase
        for spec in arm_specs:
            if spec["phase"] != phase:
                continue
            arm_path = arms_dir / f"{spec['name']}.json"
            if args.resume and arm_path.exists():
                print(f"[Exp3] Skipping arm {spec['name']} (exists)", flush=True)
                continue
            fmeta = meta.get(spec["model_family"], {})
            payload = _run_arm(
                spec=spec,
                args=args,
                compute_dtype=compute_dtype,
                device=device,
                family_meta=fmeta,
                slices=family_slices if spec["model_family"] == family else {},
                mid_stats=family_stats if spec["model_family"] == family else None,
                tabular=tabular,
            )
            _atomic_write_json(arm_path, payload)
            _rebuild_summary(out_dir, meta, arm_specs, zs_specs, mech_specs)

        # 2. Execute zero-shot Real Rotated Tabular evals for this phase
        for espec in zs_specs:
            if espec["phase"] != phase:
                continue
            epath = evals_dir / f"{espec['name']}.json"
            if args.resume and epath.exists():
                print(f"[Exp3] Skipping eval {espec['name']} (exists)", flush=True)
                continue
            assert tabular is not None
            epayload = _run_zs_eval(
                espec=espec,
                args=args,
                device=device,
                out_dir=out_dir,
                exp2_dir=exp2_dir,
                slices=family_slices if espec["model_family"] == family else {},
                tabular=tabular,
            )
            _atomic_write_json(epath, epayload)
            _rebuild_summary(out_dir, meta, arm_specs, zs_specs, mech_specs)

        # 3. Execute mechanistic suites for this phase
        p_mechs = [m for m in mech_specs if m["phase"] == phase]
        if p_mechs:
            english_probe = json.loads(probe_path.read_text(encoding="utf-8")) if probe_path.exists() else None
            for mspec in p_mechs:
                mpath = mech_dir / f"{mspec['name']}.json"
                if args.resume and mpath.exists():
                    print(f"[Exp3] Skipping mech {mspec['name']} (exists)", flush=True)
                    continue
                if english_probe is None:
                    raise FileNotFoundError(f"Missing English probe {probe_path} required for {mspec['name']}")
                mpayload = _run_mech_suite(
                    mspec=mspec,
                    args=args,
                    device=device,
                    out_dir=out_dir,
                    exp2_dir=exp2_dir,
                    mid_slice=family_slices["mid"],
                    english_probe=english_probe,
                    tabular=tabular,
                )
                _atomic_write_json(mpath, mpayload)
                _rebuild_summary(out_dir, meta, arm_specs, zs_specs, mech_specs)

        # Release family CPU slices before moving to next family
        family_slices.clear()
        family_stats = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    summary = _rebuild_summary(out_dir, meta, arm_specs, zs_specs, mech_specs)
    print(f"\n[Exp3] Done in {time.time() - t_all:.1f}s -> {out_dir / 'summary.json'}", flush=True)
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Borrowed Geometry Experiment 3 runner")
    p.add_argument("--phases", type=str, default=",".join(ALL_PHASES))
    p.add_argument("--out-dir", type=str, default="studies/borrowed_geometry/results/exp3")
    p.add_argument("--exp2-dir", type=str, default=None, help="Optional dir with S3-pulled Exp 2 ckpts/ & probes/")
    p.add_argument("--qwen-model-id", type=str, default="Qwen/Qwen2.5-7B")
    p.add_argument("--mistral-model-id", type=str, default="mistralai/Mistral-7B-v0.1")
    p.add_argument("--llama-model-id", type=str, default="NousResearch/Meta-Llama-3.1-8B")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype", type=str, default="bfloat16", choices=list(DTYPE_MAP))
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dryrun-synthetic", action="store_true")
    return p.parse_args(argv)


if __name__ == "__main__":
    run_exp3(parse_args())
