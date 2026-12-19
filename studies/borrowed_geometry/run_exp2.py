"""Experiment 2 runner: Mechanistic Circuit Identity, Continuous Domains & Cross-Model Replication.

Modular, phase-resumable runner across 4 phases:
  - ``llama_2a`` : Llama-3.1-8B 1A multi-seed + layer_reverse + late + English head probe
                   + task-alignment & causal head ablation (zero & mean) + 2-hop joint curriculum.
  - ``mt_sweep`` : Fair MT-RoPE depth x LR sweep (L in {2,4,6} x lr in {3e-4,1e-3}) +
                   2L no-RandPos check + winning (L*, lr*) replicated at rope_base=1,000,000.
  - ``llama_2b`` : Continuous non-language domains (C1a Linear OOD, C1b Low-Data Zero-OOD,
                   C1c Nonlinear MLP OOD, C2 Stationary Haar-LDS) + exact analytical baselines
                   + double-dissociation causal ablations on C1a and C2 checkpoints.
  - ``qwen_2ab`` : Full Qwen2.5-7B cross-model replication (1A suite + English probe +
                   mechanistic alignment/ablation + C1a/C2 + double-dissociation ablations).

Memory discipline:
  Loads each 7B/8B HF model ONCE, runs Gate-3 parity, extracts needed FrozenHFSlice objects
  to CPU, calibrates mid-layer stats, runs ``probe_english_heads`` on the full model, and
  immediately deletes the HF model + frees VRAM before training any arm.
"""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import os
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
    probe_english_heads,
    probe_task_attention_alignment,
    run_causal_head_ablation,
)
from studies.borrowed_geometry.lib.tasks import (
    AssociativeRecallTask,
    InContextLDSTask,
    InContextLinearRegressionTask,
    InContextNonlinearRegressionTask,
    JointMultiHopTask,
    eval_c1_analytical_baselines,
    eval_c2_analytical_baselines,
)
from studies.borrowed_geometry.lib.transfer import LinearTransferModel, TrainConfig, train_transfer
from studies.borrowed_geometry.run_exp1 import (
    CALIBRATION_TEXTS,
    DTYPE_MAP,
    _atomic_write_json,
    _extract_rope_base,
    _gate3_parity_check,
)

ALL_PHASES: tuple[str, ...] = ("llama_2a", "mt_sweep", "llama_2b", "qwen_2ab")

LLAMA_PROD_SLICES: dict[str, tuple[int, int]] = {"mid": (12, 17), "early": (6, 11), "late": (24, 29)}
LLAMA_DRY_SLICES: dict[str, tuple[int, int]] = {"mid": (6, 9), "early": (2, 5), "late": (12, 15)}

QWEN_PROD_SLICES: dict[str, tuple[int, int]] = {"mid": (10, 15), "early": (4, 9), "late": (20, 25)}
QWEN_DRY_SLICES: dict[str, tuple[int, int]] = {"mid": (5, 8), "early": (1, 4), "late": (10, 13)}


class _MockTokenizer:
    """Deterministic lightweight tokenizer for ``--dryrun-synthetic`` (supports Llama & Qwen2 BOS semantics)."""

    def __init__(self, vocab_size: int = 256, bos_token_id: int | None = 1, eos_token_id: int = 2):
        self.vocab_size = int(vocab_size)
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids: list[int] = []
        if add_special_tokens and self.bos_token_id is not None:
            ids.append(self.bos_token_id)
        for word in text.split():
            h = int.from_bytes(hashlib.sha256(word.encode("utf-8")).digest()[:4], "little")
            ids.append(3 + (h % (self.vocab_size - 3)))
        return ids

    def __call__(self, text: str, return_tensors: str = "pt", add_special_tokens: bool = True) -> dict[str, torch.Tensor]:
        ids = self.encode(text, add_special_tokens=add_special_tokens)
        return {"input_ids": torch.tensor([ids], dtype=torch.long)}


def _make_task(task_kind: str) -> Any:
    if task_kind == "assoc_recall":
        return AssociativeRecallTask(num_bits=8, unique_keys=True)
    if task_kind == "joint_multihop":
        return JointMultiHopTask(num_bits=8, hop2_prob=0.5)
    if task_kind == "c1_linear":
        return InContextLinearRegressionTask(d=8, noise_std=0.1)
    if task_kind == "c1_nonlinear":
        return InContextNonlinearRegressionTask(d=4, hidden=16, noise_std=0.1)
    if task_kind == "c2_lds":
        return InContextLDSTask(d=6, rho=0.98)
    raise ValueError(f"Unknown task_kind: {task_kind!r}")


def _task_loss_kind(task_kind: str) -> str:
    return "mse" if task_kind in ("c1_linear", "c1_nonlinear", "c2_lds") else "bce"


def _load_model_from_ckpt(
    backbone: FrozenHFSlice,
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


def build_arm_specs(args: argparse.Namespace, phases: list[str], out_dir: Path) -> list[dict[str, Any]]:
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
        finite_n: int | None = None,
        eval_every: int = 1000,
        log_every: int = 500,
        save_ckpt: str | None = None,
    ) -> TrainConfig:
        s = 4 if dry else steps
        fn = min(finite_n, 16) if (dry and finite_n is not None) else finite_n
        return TrainConfig(
            seed=seed,
            total_steps=s,
            batch_size=bs,
            lr=lr,
            warmup_steps=1 if dry else min(500, max(1, s // 10)),
            train_min_len=min_l,
            train_max_len=max_l,
            eval_lengths=eval_ls,
            eval_every=4 if dry else min(eval_every, s),
            eval_samples_per_length=eval_n,
            eval_batch_size=eval_bs,
            log_every=2 if dry else min(log_every, s),
            rand_pos_max=rand_pos_max,
            finite_train_size=fn,
            loss_kind=loss_kind,
            save_checkpoint_path=str(ckpts_dir / save_ckpt) if save_ckpt else None,
        )

    ev_1a = (4, 8, 12, 20, 30, 60)
    ev_2h = (4, 6, 12, 20, 30)
    ev_c1 = (8, 16, 32, 64)
    ev_c2 = (16, 32, 64)

    arms: list[dict[str, Any]] = []

    if "llama_2a" in phases:
        for s in (42, 43, 44):
            arms.append({
                "name": f"llama_1a_mid_stats_s{s}", "phase": "llama_2a", "model_family": "llama",
                "task_kind": "assoc_recall", "backbone_kind": "mid_stats", "seed": s,
                "train_cfg": _cfg(6000, 1e-3, 2, 8, ev_1a, seed=s,
                                  save_ckpt="llama_1a_mid_stats_s42.pt" if s == 42 else None),
            })
        arms.append({
            "name": "llama_1a_mid_s42", "phase": "llama_2a", "model_family": "llama",
            "task_kind": "assoc_recall", "backbone_kind": "mid", "seed": 42,
            "train_cfg": _cfg(7000, 1e-3, 2, 8, ev_1a, seed=42, save_ckpt="llama_1a_mid_s42.pt"),
        })
        arms.append({
            "name": "llama_1a_layer_reverse_s42", "phase": "llama_2a", "model_family": "llama",
            "task_kind": "assoc_recall", "backbone_kind": "layer_reverse", "seed": 42,
            "train_cfg": _cfg(7000, 1e-3, 2, 8, ev_1a, seed=42),
        })
        arms.append({
            "name": "llama_1a_late_s42", "phase": "llama_2a", "model_family": "llama",
            "task_kind": "assoc_recall", "backbone_kind": "late", "seed": 42,
            "train_cfg": _cfg(7000, 1e-3, 2, 8, ev_1a, seed=42),
        })
        arms.append({
            "name": "llama_2hop_joint_mid_stats", "phase": "llama_2a", "model_family": "llama",
            "task_kind": "joint_multihop", "backbone_kind": "mid_stats", "seed": 42,
            "train_cfg": _cfg(8000, 1e-3, 2, 6, ev_2h, seed=42),
        })
        arms.append({
            "name": "llama_2hop_joint_mt_rope_randpos", "phase": "llama_2a", "model_family": "mt",
            "task_kind": "joint_multihop", "backbone_kind": "mt_rope", "seed": 42,
            "mt_num_layers": 4, "mt_rope_base": 500_000.0,
            "train_cfg": _cfg(8000, 1e-3, 2, 6, ev_2h, seed=42, rand_pos_max=140),
        })

    if "mt_sweep" in phases:
        for n_layers in (2, 4, 6):
            for lr_tag, lr_val in (("3e4", 3e-4), ("1e3", 1e-3)):
                arms.append({
                    "name": f"mt_sweep_L{n_layers}_lr{lr_tag}_randpos", "phase": "mt_sweep",
                    "model_family": "mt", "task_kind": "assoc_recall", "backbone_kind": "mt_rope",
                    "seed": 42, "mt_num_layers": n_layers, "mt_rope_base": 500_000.0,
                    "train_cfg": _cfg(15000, lr_val, 2, 8, ev_1a, seed=42, rand_pos_max=140),
                })
        arms.append({
            "name": "mt_sweep_L2_lr1e3_norandpos", "phase": "mt_sweep",
            "model_family": "mt", "task_kind": "assoc_recall", "backbone_kind": "mt_rope",
            "seed": 42, "mt_num_layers": 2, "mt_rope_base": 500_000.0,
            "train_cfg": _cfg(15000, 1e-3, 2, 8, ev_1a, seed=42, rand_pos_max=0),
        })
        # Winner arm resolves (L*, lr*) dynamically after the 6 randpos arms complete.
        arms.append({
            "name": "mt_sweep_winner_base1M_randpos", "phase": "mt_sweep",
            "model_family": "mt", "task_kind": "assoc_recall", "backbone_kind": "mt_rope_winner",
            "seed": 42, "mt_num_layers": None, "mt_rope_base": 1_000_000.0,
            "train_cfg": _cfg(15000, 1e-3, 2, 8, ev_1a, seed=42, rand_pos_max=140),
        })

    if "llama_2b" in phases:
        # C1a Linear Regression OOD
        for name, bb, steps, rp, ckpt in (
            ("c1a_llama_mid_stats", "mid_stats", 5000, 0, "c1a_llama_mid_stats.pt"),
            ("c1a_llama_mid", "mid", 5000, 0, None),
            ("c1a_llama_row_shuffle", "row_shuffle", 5000, 0, None),
            ("c1a_llama_frt_rope", "frt_rope", 5000, 0, None),
            ("c1a_mt_rope", "mt_rope", 8000, 0, None),
            ("c1a_mt_rope_randpos", "mt_rope", 8000, 140, None),
        ):
            arms.append({
                "name": name, "phase": "llama_2b",
                "model_family": "mt" if bb == "mt_rope" else "llama",
                "task_kind": "c1_linear", "backbone_kind": bb, "seed": 42,
                "mt_num_layers": 4 if bb == "mt_rope" else None, "mt_rope_base": 500_000.0,
                "train_cfg": _cfg(steps, 1e-3, 4, 16, ev_c1, seed=42, loss_kind="mse",
                                  rand_pos_max=rp, save_ckpt=ckpt),
            })
        # C1b Low-Data Zero-OOD
        for name, bb in (
            ("c1b_llama_mid_stats", "mid_stats"),
            ("c1b_llama_row_shuffle", "row_shuffle"),
            ("c1b_mt_rope", "mt_rope"),
        ):
            arms.append({
                "name": name, "phase": "llama_2b",
                "model_family": "mt" if bb == "mt_rope" else "llama",
                "task_kind": "c1_linear", "backbone_kind": bb, "seed": 42,
                "mt_num_layers": 4 if bb == "mt_rope" else None, "mt_rope_base": 500_000.0,
                "train_cfg": _cfg(3000, 1e-3, 16, 16, (16,), seed=42, loss_kind="mse",
                                  finite_n=1000, eval_every=500, log_every=250),
            })
        # C1c Nonlinear MLP Regression OOD
        for name, bb, steps, rp in (
            ("c1c_llama_mid_stats", "mid_stats", 5000, 0),
            ("c1c_llama_row_shuffle", "row_shuffle", 5000, 0),
            ("c1c_mt_rope_randpos", "mt_rope", 8000, 140),
        ):
            arms.append({
                "name": name, "phase": "llama_2b",
                "model_family": "mt" if bb == "mt_rope" else "llama",
                "task_kind": "c1_nonlinear", "backbone_kind": bb, "seed": 42,
                "mt_num_layers": 4 if bb == "mt_rope" else None, "mt_rope_base": 500_000.0,
                "train_cfg": _cfg(steps, 1e-3, 4, 16, ev_c1, seed=42, loss_kind="mse", rand_pos_max=rp),
            })
        # C2 Stationary Haar-Orthogonal LDS
        for name, bb, steps, rp, ckpt in (
            ("c2_llama_mid_stats", "mid_stats", 5000, 0, "c2_llama_mid_stats.pt"),
            ("c2_llama_mid", "mid", 5000, 0, None),
            ("c2_llama_row_shuffle", "row_shuffle", 5000, 0, None),
            ("c2_llama_frt_rope", "frt_rope", 5000, 0, None),
            ("c2_mt_rope", "mt_rope", 8000, 0, None),
            ("c2_mt_rope_randpos", "mt_rope", 8000, 80, None),
        ):
            arms.append({
                "name": name, "phase": "llama_2b",
                "model_family": "mt" if bb == "mt_rope" else "llama",
                "task_kind": "c2_lds", "backbone_kind": bb, "seed": 42,
                "mt_num_layers": 4 if bb == "mt_rope" else None, "mt_rope_base": 500_000.0,
                "train_cfg": _cfg(steps, 1e-3, 16, 16, ev_c2, seed=42, loss_kind="mse",
                                  rand_pos_max=rp, save_ckpt=ckpt),
            })

    if "qwen_2ab" in phases:
        for s in (42, 43, 44):
            arms.append({
                "name": f"qwen_1a_mid_stats_s{s}", "phase": "qwen_2ab", "model_family": "qwen",
                "task_kind": "assoc_recall", "backbone_kind": "mid_stats", "seed": s,
                "train_cfg": _cfg(7000, 1e-3, 2, 8, ev_1a, seed=s,
                                  save_ckpt="qwen_1a_mid_stats_s42.pt" if s == 42 else None),
            })
        for name, bb, ckpt in (
            ("qwen_1a_mid_s42", "mid", "qwen_1a_mid_s42.pt"),
            ("qwen_1a_early_s42", "early", None),
            ("qwen_1a_late_s42", "late", None),
            ("qwen_1a_layer_reverse_s42", "layer_reverse", None),
            ("qwen_1a_row_shuffle_s42", "row_shuffle", None),
            ("qwen_1a_frt_rope_s42", "frt_rope", None),
        ):
            arms.append({
                "name": name, "phase": "qwen_2ab", "model_family": "qwen",
                "task_kind": "assoc_recall", "backbone_kind": bb, "seed": 42,
                "train_cfg": _cfg(7000, 1e-3, 2, 8, ev_1a, seed=42, save_ckpt=ckpt),
            })
        arms.append({
            "name": "c1a_qwen_mid_stats", "phase": "qwen_2ab", "model_family": "qwen",
            "task_kind": "c1_linear", "backbone_kind": "mid_stats", "seed": 42,
            "train_cfg": _cfg(5000, 1e-3, 4, 16, ev_c1, seed=42, loss_kind="mse",
                              save_ckpt="c1a_qwen_mid_stats.pt"),
        })
        arms.append({
            "name": "c2_qwen_mid_stats", "phase": "qwen_2ab", "model_family": "qwen",
            "task_kind": "c2_lds", "backbone_kind": "mid_stats", "seed": 42,
            "train_cfg": _cfg(5000, 1e-3, 16, 16, ev_c2, seed=42, loss_kind="mse",
                              save_ckpt="c2_qwen_mid_stats.pt"),
        })

    return arms


def _mech_specs(phases: list[str]) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    if "llama_2a" in phases:
        specs.extend([
            {"name": "llama_1a_mid_stats", "phase": "llama_2a", "model_family": "llama",
             "task_kind": "assoc_recall", "ckpt": "llama_1a_mid_stats_s42.pt",
             "use_stats_matcher": True, "run_alignment": True},
            {"name": "llama_1a_mid", "phase": "llama_2a", "model_family": "llama",
             "task_kind": "assoc_recall", "ckpt": "llama_1a_mid_s42.pt",
             "use_stats_matcher": False, "run_alignment": True},
        ])
    if "llama_2b" in phases:
        specs.extend([
            {"name": "c1a_llama_mid_stats_ablation", "phase": "llama_2b", "model_family": "llama",
             "task_kind": "c1_linear", "ckpt": "c1a_llama_mid_stats.pt",
             "use_stats_matcher": True, "run_alignment": False},
            {"name": "c2_llama_mid_stats_ablation", "phase": "llama_2b", "model_family": "llama",
             "task_kind": "c2_lds", "ckpt": "c2_llama_mid_stats.pt",
             "use_stats_matcher": True, "run_alignment": False},
        ])
    if "qwen_2ab" in phases:
        specs.extend([
            {"name": "qwen_1a_mid_stats", "phase": "qwen_2ab", "model_family": "qwen",
             "task_kind": "assoc_recall", "ckpt": "qwen_1a_mid_stats_s42.pt",
             "use_stats_matcher": True, "run_alignment": True},
            {"name": "qwen_1a_mid", "phase": "qwen_2ab", "model_family": "qwen",
             "task_kind": "assoc_recall", "ckpt": "qwen_1a_mid_s42.pt",
             "use_stats_matcher": False, "run_alignment": True},
            {"name": "c1a_qwen_mid_stats_ablation", "phase": "qwen_2ab", "model_family": "qwen",
             "task_kind": "c1_linear", "ckpt": "c1a_qwen_mid_stats.pt",
             "use_stats_matcher": True, "run_alignment": False},
            {"name": "c2_qwen_mid_stats_ablation", "phase": "qwen_2ab", "model_family": "qwen",
             "task_kind": "c2_lds", "ckpt": "c2_qwen_mid_stats.pt",
             "use_stats_matcher": True, "run_alignment": False},
        ])
    return specs


def _load_family_and_extract(
    family: str,
    args: argparse.Namespace,
    compute_dtype: torch.dtype,
    device: torch.device,
    needed_slices: set[str],
    need_mid_stats: bool,
    probe_path: Path,
    need_probe: bool,
    existing_family_meta: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, FrozenHFSlice], tuple[torch.Tensor, torch.Tensor] | None]:
    """Load HF model ONCE, run Gate-3 parity + English head probe, extract CPU slices, free HF model."""
    is_llama = family == "llama"
    model_id = args.llama_model_id if is_llama else args.qwen_model_id
    slice_map = (LLAMA_DRY_SLICES if args.dryrun_synthetic else LLAMA_PROD_SLICES) if is_llama else (
        QWEN_DRY_SLICES if args.dryrun_synthetic else QWEN_PROD_SLICES
    )
    need_weights = bool(needed_slices) or need_mid_stats or (need_probe and not probe_path.exists())

    if not need_weights:
        if args.dryrun_synthetic:
            cfg = (
                LlamaConfig(vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=16,
                            num_attention_heads=8, num_key_value_heads=4, max_position_embeddings=256,
                            rope_theta=500_000.0)
                if is_llama else
                Qwen2Config(vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=14,
                            num_attention_heads=8, num_key_value_heads=4, max_position_embeddings=256,
                            rope_theta=1_000_000.0)
            )
            model_label = f"synthetic_{family}_dryrun"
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
            "slices": {k: list(v) for k, v in slice_map.items()},
            "slice_len": slice_map["mid"][1] - slice_map["mid"][0] + 1,
            "gate3_max_abs_diff": existing_family_meta.get("gate3_max_abs_diff") if existing_family_meta else None,
        }
        print(f"[Exp2 Startup:{family}] config-only load (no frozen slices/probe pending)", flush=True)
        return meta, {}, None

    if args.dryrun_synthetic:
        torch.manual_seed(42 if is_llama else 1042)
        if is_llama:
            cfg = LlamaConfig(
                vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=16,
                num_attention_heads=8, num_key_value_heads=4, max_position_embeddings=256,
                rope_theta=500_000.0,
            )
            hf_model: torch.nn.Module = LlamaForCausalLM(cfg)
            tokenizer: Any = _MockTokenizer(vocab_size=256, bos_token_id=1, eos_token_id=2)
            model_label = "synthetic_llama_16L_h64"
        else:
            cfg = Qwen2Config(
                vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=14,
                num_attention_heads=8, num_key_value_heads=4, max_position_embeddings=256,
                rope_theta=1_000_000.0,
            )
            hf_model = Qwen2ForCausalLM(cfg)
            tokenizer = _MockTokenizer(vocab_size=256, bos_token_id=None, eos_token_id=2)
            model_label = "synthetic_qwen2_14L_h64"
        rotary_fp32 = copy.deepcopy(_get_base_backbone(hf_model).rotary_emb)
        hf_model = hf_model.to(dtype=compute_dtype)
        _get_base_backbone(hf_model).rotary_emb = rotary_fp32
        hf_model = hf_model.to(device).eval()
    else:
        dtype_kw = "dtype" if int(transformers.__version__.split(".")[0]) >= 5 else "torch_dtype"
        hf_model = AutoModelForCausalLM.from_pretrained(
            model_id, low_cpu_mem_usage=True, **{dtype_kw: compute_dtype}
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
        f"[Exp2 Startup:{family}] model={model_label} layers={num_layers} H={hidden_dim} I={inter_dim} "
        f"heads={num_heads} rope_base={rope_base:g} mid=L{slice_map['mid'][0]}-{slice_map['mid'][1]} "
        f"gate3_max_abs_diff={gate3_diff:.3e}",
        flush=True,
    )

    slices: dict[str, FrozenHFSlice] = {}
    extract_plan = [
        ("mid", slice_map["mid"], "pretrained"),
        ("early", slice_map["early"], "pretrained"),
        ("late", slice_map["late"], "pretrained"),
        ("layer_reverse", slice_map["mid"], "layer_reverse"),
        ("row_shuffle", slice_map["mid"], "row_shuffle"),
    ]
    for skey, (s, e), mode in extract_plan:
        if skey in needed_slices:
            slices[skey] = FrozenHFSlice.from_hf_model(
                hf_model, s, e, compute_dtype=compute_dtype, mode=mode, shuffle_seed=42
            ).to("cpu")

    mid_stats: tuple[torch.Tensor, torch.Tensor] | None = None
    if need_mid_stats:
        ids_list = [tokenizer(t, return_tensors="pt", add_special_tokens=True)["input_ids"] for t in CALIBRATION_TEXTS]
        mid_stats = calibrate_layer_stats(hf_model, ids_list, layer_idx=slice_map["mid"][0], device=None, skip_bos=True)
        print(
            f"[Exp2 Startup:{family}] calibrated mid stats at L{slice_map['mid'][0]}: "
            f"mean_abs={mid_stats[0].abs().mean().item():.4f} std_mean={mid_stats[1].mean().item():.4f}",
            flush=True,
        )

    if need_probe and not probe_path.exists():
        n_pass, rep_len = (4, 8) if args.dryrun_synthetic else (64, 50)
        mid_indices = list(range(slice_map["mid"][0], slice_map["mid"][1] + 1))
        t_p = time.time()
        probe_res = probe_english_heads(
            hf_model=hf_model,
            tokenizer=tokenizer,
            layer_indices=mid_indices,
            device=device,
            n_passages=n_pass,
            repeat_len=rep_len,
        )
        probe_res["model_id"] = model_label
        probe_res["wall_s"] = round(time.time() - t_p, 2)
        _atomic_write_json(probe_path, probe_res)
        top_ind = sorted(probe_res["heads"], key=lambda h: -h["induction"])[:3]
        top_str = ", ".join(f"L{h['layer']}H{h['head']}={h['induction']:.3f}" for h in top_ind)
        print(f"[Exp2 Probe:{family}] saved {probe_path.name} ({probe_res['wall_s']}s) top_ind=[{top_str}]", flush=True)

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
        "slices": {k: list(v) for k, v in slice_map.items()},
        "slice_len": slice_map["mid"][1] - slice_map["mid"][0] + 1,
        "gate3_max_abs_diff": gate3_diff,
    }
    return meta, slices, mid_stats


def _rebuild_summary(
    out_dir: Path,
    meta: dict[str, Any],
    arm_specs: list[dict[str, Any]],
    mech_specs: list[dict[str, Any]],
) -> dict[str, Any]:
    arms_dir = out_dir / "arms"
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
                "slice_indices", "layer_perm", "trainable_params", "frozen_params",
                "final_eval", "best_eval", "total_wall_s",
            )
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
        if "task_alignment" in d:
            entry["correlations"] = d["task_alignment"].get("correlations")
        if "ablation" in d:
            entry["ablation_metric"] = d["ablation"].get("metric")
            entry["ablation_baseline"] = d["ablation"].get("baseline")
        mech_summary[name] = entry

    pending_arms = [n for n in ordered_arms if n not in arms_summary]
    pending_mech = [n for n in ordered_mech if n not in mech_summary]

    summary = {
        "meta": meta,
        "completed_count": len(arms_summary),
        "total_planned": len(arms_summary) + len(pending_arms),
        "completed_arms": list(arms_summary.keys()),
        "pending_arms": pending_arms,
        "completed_mech": list(mech_summary.keys()),
        "pending_mech": pending_mech,
        "probes": [p.stem for p in sorted(probes_dir.glob("*.json"))] if probes_dir.exists() else [],
        "baselines": [p.stem for p in sorted(base_dir.glob("*.json"))] if base_dir.exists() else [],
        "arms": arms_summary,
        "mech": mech_summary,
    }
    _atomic_write_json(out_dir / "summary.json", summary)
    return summary


def _select_mt_sweep_winner(arms_dir: Path) -> tuple[int, float, str, float]:
    """Pick winning (num_layers, lr, arm_name, L60_err) among the 6 randpos sweep arms."""
    best: tuple[float, int, float, str] | None = None
    for n_layers in (2, 4, 6):
        for lr_tag, lr_val in (("3e4", 3e-4), ("1e3", 1e-3)):
            name = f"mt_sweep_L{n_layers}_lr{lr_tag}_randpos"
            p = arms_dir / f"{name}.json"
            if not p.exists():
                raise FileNotFoundError(f"Cannot pick MT sweep winner: missing {p}")
            d = json.loads(p.read_text(encoding="utf-8"))
            err60 = float(d["final_eval"]["60"])
            cand = (err60, n_layers, lr_val, name)
            if best is None or cand[0] < best[0]:
                best = cand
    assert best is not None
    return best[1], best[2], best[3], best[0]


def _run_analytical_baselines(out_dir: Path, dry: bool, resume: bool) -> None:
    base_dir = out_dir / "baselines"
    base_dir.mkdir(parents=True, exist_ok=True)
    n_samples, bs = (16, 8) if dry else (512, 64)
    specs = [
        ("c1a_linear.json", lambda: eval_c1_analytical_baselines(
            InContextLinearRegressionTask(d=8, noise_std=0.1), (8, 16, 32, 64), n_samples, batch_size=bs)),
        ("c1c_nonlinear.json", lambda: eval_c1_analytical_baselines(
            InContextNonlinearRegressionTask(d=4, hidden=16, noise_std=0.1), (8, 16, 32, 64), n_samples, batch_size=bs)),
        ("c2_lds.json", lambda: eval_c2_analytical_baselines(
            InContextLDSTask(d=6, rho=0.98), (16, 32, 64), n_samples, batch_size=bs)),
    ]
    for fname, fn in specs:
        p = base_dir / fname
        if resume and p.exists():
            continue
        t0 = time.time()
        res = fn()
        _atomic_write_json(p, {"samples_per_length": n_samples, "batch_size": bs, "wall_s": round(time.time() - t0, 2), "by_length": res})
        print(f"[Exp2 Baselines] saved {fname} ({time.time() - t0:.2f}s)", flush=True)


def _run_arm(
    spec: dict[str, Any],
    args: argparse.Namespace,
    compute_dtype: torch.dtype,
    device: torch.device,
    arms_dir: Path,
    family_meta: dict[str, Any],
    slices: dict[str, FrozenHFSlice],
    mid_stats: tuple[torch.Tensor, torch.Tensor] | None,
) -> dict[str, Any]:
    name = spec["name"]
    bb_kind = spec["backbone_kind"]
    task = _make_task(spec["task_kind"])
    loss_kind = _task_loss_kind(spec["task_kind"])
    cfg: TrainConfig = copy.deepcopy(spec["train_cfg"])
    extra_meta: dict[str, Any] = {}

    if bb_kind == "mt_rope_winner":
        win_l, win_lr, win_name, win_err60 = _select_mt_sweep_winner(arms_dir)
        mt_layers = win_l
        cfg.lr = win_lr
        extra_meta = {
            "winner_source": win_name,
            "winner_num_layers": win_l,
            "winner_lr": win_lr,
            "winner_L60_err": win_err60,
        }
        print(f"[Exp2 Winner] Selected {win_name} (L={win_l}, lr={win_lr:g}, L60={win_err60:.4f}) -> rope_base=1M", flush=True)
    else:
        mt_layers = spec.get("mt_num_layers")

    stats_matcher: InputStatsMatcher | None = None
    shared_slice: FrozenHFSlice | None = None
    slice_indices: list[int] | None = None
    layer_perm: list[int] | None = None
    rope_base: float = float(spec.get("mt_rope_base", family_meta.get("rope_base", 500_000.0)))
    model_id: str = str(family_meta.get("model_id", "MT-RoPE"))

    if bb_kind in ("mid", "mid_stats", "early", "late", "layer_reverse", "row_shuffle"):
        skey = "mid" if bb_kind == "mid_stats" else bb_kind
        shared_slice = slices[skey]
        backbone: torch.nn.Module = shared_slice
        slice_indices = list(shared_slice.layer_indices)
        layer_perm = shared_slice.layer_perm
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
    elif bb_kind in ("mt_rope", "mt_rope_winner"):
        assert mt_layers is not None
        mt_h, mt_heads, mt_i = (64, 4, 128) if args.dryrun_synthetic else (256, 8, 1024)
        model_id = f"MT-RoPE-{mt_layers}L-h{mt_h}-base{int(rope_base)}"
        backbone = RoPETransformer(
            hidden_dim=mt_h,
            num_layers=int(mt_layers),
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
        input_dim=task.input_dim,
        output_dim=task.output_dim,
        stats_matcher=stats_matcher,
        init_seed=spec["seed"],
        loss_kind=loss_kind,
    )
    print(
        f"\n=== [{name}] phase={spec['phase']} task={spec['task_kind']} bb={bb_kind} "
        f"trainable={model.trainable_param_count():,} frozen={model.frozen_param_count():,} "
        f"steps={cfg.total_steps} lr={cfg.lr:g} ===",
        flush=True,
    )
    try:
        res = train_transfer(model, task, cfg, device=device, verbose=True)
    finally:
        if shared_slice is not None:
            shared_slice.to("cpu")
        del model
        if shared_slice is None:
            del backbone
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return {
        "arm": name,
        "phase": spec["phase"],
        "model_family": spec["model_family"],
        "task_kind": spec["task_kind"],
        "backbone_kind": bb_kind,
        "seed": spec["seed"],
        "model_id": model_id,
        "rope_base": rope_base,
        "slice_indices": slice_indices,
        "layer_perm": layer_perm,
        **extra_meta,
        **res,
    }


def _run_mech_suite(
    mspec: dict[str, Any],
    args: argparse.Namespace,
    device: torch.device,
    out_dir: Path,
    mid_slice: FrozenHFSlice,
    english_probe: dict[str, Any],
) -> dict[str, Any]:
    dry = args.dryrun_synthetic
    task = _make_task(mspec["task_kind"])
    loss_kind = _task_loss_kind(mspec["task_kind"])
    ckpt_path = out_dir / "ckpts" / mspec["ckpt"]

    model = _load_model_from_ckpt(
        backbone=mid_slice,
        task=task,
        ckpt_path=ckpt_path,
        loss_kind=loss_kind,
        use_stats_matcher=mspec["use_stats_matcher"],
    ).to(device)

    t0 = time.time()
    payload: dict[str, Any] = {
        "name": mspec["name"],
        "phase": mspec["phase"],
        "model_family": mspec["model_family"],
        "task_kind": mspec["task_kind"],
        "ckpt": mspec["ckpt"],
        "slice_indices": list(mid_slice.layer_indices),
    }
    try:
        if mspec["run_alignment"]:
            align_len, align_n = (6, 16) if dry else (20, 64)
            print(f"\n[Exp2 Mech:{mspec['name']}] running task attention alignment (L={align_len}, N={align_n})...", flush=True)
            payload["task_alignment"] = probe_task_attention_alignment(
                model=model,
                task=task,
                english_probe=english_probe,
                device=device,
                length=align_len,
                n_samples=align_n,
                seed=12345,
            )

        if mspec["task_kind"] == "assoc_recall":
            ab_lens = [4, 8] if dry else [4, 8, 30, 60]
        else:
            ab_lens = [8, 16] if dry else [16, 32, 64]
        ks = (1, 2) if dry else (1, 2, 4, 8, 16)
        n_draws = 2 if dry else 10
        eval_n = 16 if dry else 256
        eval_bs = 8 if dry else 64

        print(
            f"[Exp2 Mech:{mspec['name']}] running causal head ablation "
            f"(lengths={ab_lens}, ks={ks}, draws={n_draws}, N={eval_n})...",
            flush=True,
        )
        payload["ablation"] = run_causal_head_ablation(
            model=model,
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
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    payload["wall_s"] = round(time.time() - t0, 2)
    print(f"[Exp2 Mech:{mspec['name']}] done ({payload['wall_s']}s)", flush=True)
    return payload


def _needed_slices_for_family(
    family: str,
    pending_arms: list[dict[str, Any]],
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
        elif bb in ("mid", "early", "late", "layer_reverse", "row_shuffle"):
            needed.add(bb)
    need_probe = False
    for m in pending_mech:
        if m["model_family"] == family:
            needed.add("mid")
            need_probe = True
    return needed, need_stats, need_probe


def run_exp2(args: argparse.Namespace) -> dict[str, Any]:
    phases = [p.strip().lower() for p in args.phases.split(",") if p.strip()]
    if not phases or set(phases) - set(ALL_PHASES):
        raise ValueError(f"Invalid --phases {args.phases!r}; expected subset of {','.join(ALL_PHASES)}")

    compute_dtype = DTYPE_MAP[args.dtype]
    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    arms_dir = out_dir / "arms"
    mech_dir = out_dir / "mech"
    probes_dir = out_dir / "probes"
    for d in (arms_dir, mech_dir, probes_dir):
        d.mkdir(parents=True, exist_ok=True)

    s_path = out_dir / "summary.json"
    existing_meta = json.loads(s_path.read_text(encoding="utf-8")).get("meta", {}) if s_path.exists() else {}
    meta: dict[str, Any] = {
        **existing_meta,
        "dryrun_synthetic": args.dryrun_synthetic,
        "device": args.device,
        "dtype": args.dtype,
        "phases_requested": list(dict.fromkeys([*existing_meta.get("phases_requested", []), *phases])),
    }

    arm_specs = build_arm_specs(args, phases, out_dir)
    mech_specs = _mech_specs(phases)

    pending_arms = [a for a in arm_specs if not (args.resume and (arms_dir / f"{a['name']}.json").exists())]
    pending_mech = [m for m in mech_specs if not (args.resume and (mech_dir / f"{m['name']}.json").exists())]

    t_all = time.time()

    # Run analytical baselines if llama_2b is requested (pure CPU, fast, exact matched seeds).
    if "llama_2b" in phases:
        _run_analytical_baselines(out_dir, dry=args.dryrun_synthetic, resume=args.resume)

    # Phase group A: Llama phases (llama_2a, llama_2b) — load Llama ONCE if any Llama work is pending.
    llama_phases_active = [p for p in phases if p in ("llama_2a", "llama_2b")]
    llama_slices: dict[str, FrozenHFSlice] = {}
    llama_mid_stats: tuple[torch.Tensor, torch.Tensor] | None = None
    llama_probe_path = probes_dir / "llama_english_probe.json"

    if llama_phases_active:
        l_needed, l_stats, l_probe_from_mech = _needed_slices_for_family("llama", pending_arms, pending_mech)
        l_need_probe = l_probe_from_mech or ("llama_2a" in phases and not llama_probe_path.exists())
        has_llama_work = bool(l_needed or l_stats or l_need_probe) or any(
            a["model_family"] == "llama" for a in pending_arms
        )
        if has_llama_work or "llama" not in meta:
            l_meta, llama_slices, llama_mid_stats = _load_family_and_extract(
                family="llama",
                args=args,
                compute_dtype=compute_dtype,
                device=device,
                needed_slices=l_needed,
                need_mid_stats=l_stats,
                probe_path=llama_probe_path,
                need_probe=l_need_probe,
                existing_family_meta=meta.get("llama"),
            )
            meta["llama"] = l_meta
            _rebuild_summary(out_dir, meta, arm_specs, mech_specs)

    def _exec_phase(phase: str, family_slices: dict[str, FrozenHFSlice], family_stats: tuple[torch.Tensor, torch.Tensor] | None, family: str) -> None:
        for spec in arm_specs:
            if spec["phase"] != phase:
                continue
            arm_path = arms_dir / f"{spec['name']}.json"
            if args.resume and arm_path.exists():
                print(f"[Exp2] Skipping arm {spec['name']} (exists)", flush=True)
                continue
            fmeta = meta.get(spec["model_family"], {})
            payload = _run_arm(
                spec=spec,
                args=args,
                compute_dtype=compute_dtype,
                device=device,
                arms_dir=arms_dir,
                family_meta=fmeta,
                slices=family_slices if spec["model_family"] == family else {},
                mid_stats=family_stats if spec["model_family"] == family else None,
            )
            _atomic_write_json(arm_path, payload)
            _rebuild_summary(out_dir, meta, arm_specs, mech_specs)

        p_mechs = [m for m in mech_specs if m["phase"] == phase]
        if p_mechs:
            probe_p = probes_dir / f"{family}_english_probe.json"
            english_probe = json.loads(probe_p.read_text(encoding="utf-8")) if probe_p.exists() else None
            for mspec in p_mechs:
                mpath = mech_dir / f"{mspec['name']}.json"
                if args.resume and mpath.exists():
                    print(f"[Exp2] Skipping mech {mspec['name']} (exists)", flush=True)
                    continue
                if english_probe is None:
                    raise FileNotFoundError(f"Missing English probe {probe_p} required for {mspec['name']}")
                mpayload = _run_mech_suite(
                    mspec=mspec,
                    args=args,
                    device=device,
                    out_dir=out_dir,
                    mid_slice=family_slices["mid"],
                    english_probe=english_probe,
                )
                _atomic_write_json(mpath, mpayload)
                _rebuild_summary(out_dir, meta, arm_specs, mech_specs)

    # Execute requested phases in canonical order, freeing Llama CPU slices before loading Qwen.
    for phase in phases:
        if phase in ("llama_2a", "llama_2b"):
            _exec_phase(phase, llama_slices, llama_mid_stats, family="llama")
        elif phase == "mt_sweep":
            _exec_phase("mt_sweep", {}, None, family="mt")

    # Release Llama CPU slices before touching Qwen.
    if llama_slices:
        llama_slices.clear()
        llama_mid_stats = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if "qwen_2ab" in phases:
        qwen_probe_path = probes_dir / "qwen_english_probe.json"
        q_needed, q_stats, q_probe_from_mech = _needed_slices_for_family("qwen", pending_arms, pending_mech)
        q_need_probe = q_probe_from_mech or (not qwen_probe_path.exists())
        has_qwen_work = bool(q_needed or q_stats or q_need_probe) or any(
            a["model_family"] == "qwen" for a in pending_arms
        )
        qwen_slices: dict[str, FrozenHFSlice] = {}
        qwen_mid_stats: tuple[torch.Tensor, torch.Tensor] | None = None
        if has_qwen_work or "qwen" not in meta:
            q_meta, qwen_slices, qwen_mid_stats = _load_family_and_extract(
                family="qwen",
                args=args,
                compute_dtype=compute_dtype,
                device=device,
                needed_slices=q_needed,
                need_mid_stats=q_stats,
                probe_path=qwen_probe_path,
                need_probe=q_need_probe,
                existing_family_meta=meta.get("qwen"),
            )
            meta["qwen"] = q_meta
            _rebuild_summary(out_dir, meta, arm_specs, mech_specs)

        _exec_phase("qwen_2ab", qwen_slices, qwen_mid_stats, family="qwen")
        qwen_slices.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    summary = _rebuild_summary(out_dir, meta, arm_specs, mech_specs)
    print(f"\n[Exp2] Done in {time.time() - t_all:.1f}s -> {out_dir / 'summary.json'}", flush=True)
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Borrowed Geometry Experiment 2 runner")
    p.add_argument("--phases", type=str, default=",".join(ALL_PHASES))
    p.add_argument("--llama-model-id", type=str, default="NousResearch/Meta-Llama-3.1-8B")
    p.add_argument("--qwen-model-id", type=str, default="Qwen/Qwen2.5-7B")
    p.add_argument("--out-dir", type=str, default="studies/borrowed_geometry/results/exp2")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype", type=str, default="bfloat16", choices=list(DTYPE_MAP))
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dryrun-synthetic", action="store_true")
    return p.parse_args(argv)


if __name__ == "__main__":
    run_exp2(parse_args())
