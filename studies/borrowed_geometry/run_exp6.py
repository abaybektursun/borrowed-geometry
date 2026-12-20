"""Experiment 6 runner: Genesis, Mechanism, Universality, & Solidification of Platonic Computation.

Modular, phase-resumable, OOM-safe runner across 3 parallelizable boxes:
  - ``6a_mechanism_solidify`` : Fair L4-B scratch sweep (MT-RoPE-RandPos across 3 LRs, 20k steps) +
                                White-Box Algebraic Dissection (SwiGLU vs Softmax MLP ablation &
                                sublayer quadratic probing) + Circuit Sufficiency Curves +
                                Universal Geometric Bus (frozen W_in & shared multi-task bus) +
                                Topologically Placed Bidirectional Stitching (Llama-8B <-> Qwen-7B,
                                Gemma-4-31B <-> Qwen-32B) + Gemma-4-12B 3-seed anisotropy check +
                                Multi-seed L5-S5 & Disjoint-Seed Metric 3.
  - ``6b_emergence``          : Pretraining Emergence Trajectories across Pythia-{410m,1.4b,6.9b}
                                (7 checkpoints each) & OLMo-2-1124-7B (8 checkpoints, 0B -> 3.9T)
                                + Temporal Zero-Shot Cross-Family Stitching OLMo-2(t) <-> Qwen-7B.
  - ``6c_universality``       : Modality (Text / Code / Protein / Vision) x Objective (Causal AR /
                                Bidirectional MLM / Vision SSL) x Architecture (Attention / Pure SSM)
                                across 7 ungated models + Zero-Shot Cross-Modality & Cross-Arch
                                Stitching into Qwen2.5-7B.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import shutil
import tempfile
import time
from itertools import combinations
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file
from torch import Tensor
from transformers import (
    AutoConfig,
    AutoModel,
    AutoModelForCausalLM,
    AutoTokenizer,
    Dinov2Config,
    Dinov2Model,
    EsmConfig,
    EsmForMaskedLM,
    FalconMambaConfig,
    FalconMambaForCausalLM,
    GPT2Config,
    GPT2LMHeadModel,
    GPTNeoXConfig,
    GPTNeoXForCausalLM,
    LlamaConfig,
    LlamaForCausalLM,
    ModernBertConfig,
    ModernBertForMaskedLM,
    Olmo2Config,
    Olmo2ForCausalLM,
)

from studies.borrowed_geometry.lib.backbones import (
    CALIBRATION_TEXTS,
    FrozenHFSlice,
    InputStatsMatcher,
    RoPETransformer,
    ScalarRMSMatcher,
    _SafetensorsCheckpoint,
    calibrate_layer_stats,
    calibrate_layer_stats_streamed,
    evict_hf_model_cache,
    verify_slice_parity_real_weights,
)
from studies.borrowed_geometry.lib.geometry import (
    _batch_task_error,
    _compute_stitch_summary_metrics,
    _decode_from_backbone_exit,
    _is_deep_soft_reg,
    _model_readout_from_captured,
    _run_model_capture_layer_steps,
    _run_second_half_and_readout,
    _split_backbone_halves,
    compute_subspace_enrichment,
    fit_closed_form_ridge_stitch,
)
from studies.borrowed_geometry.lib.mechanistic import (
    probe_english_heads,
    probe_english_heads_streamed,
    select_circuit_slice,
)
from studies.borrowed_geometry.lib.tasks import (
    AssociativeRecallTask,
    BidirectionalMaskedC1aTask,
    BidirectionalMaskedL4BTask,
    InContextBilinearRegressionTask,
    InContextLDSTask,
    InContextLinearRegressionTask,
    InContextNonlinearRegressionTask,
    InContextSwitchingLDSTask,
    RealRotatedTabularTask,
    S5StateTrackingTask,
    TaskBatch,
    derive_seed,
    eval_bidir_masked_baselines,
    eval_c2_analytical_baselines,
    eval_s5_analytical_baselines,
    eval_s5_model_details,
)
from studies.borrowed_geometry.lib.transfer import (
    LinearTransferModel,
    TrainConfig,
    train_transfer,
)
from studies.borrowed_geometry.lib.whitebox import (
    find_topological_split,
    probe_quadratic_feature_emergence,
    run_circuit_sufficiency_curve,
    run_sublayer_mlp_ablation,
    run_universal_bus_swap,
    train_shared_multitask_bus,
)
from studies.borrowed_geometry.run_exp1 import (
    DTYPE_MAP,
    _atomic_write_json,
)
from studies.borrowed_geometry.run_exp2 import _MockTokenizer
from studies.borrowed_geometry.run_exp4 import (
    _build_synthetic_model_dir,
    _load_tabular_bundle,
)
from studies.borrowed_geometry.run_exp5 import (
    _ReadoutShell,
    _compute_calib_summary,
)

ALL_PHASES: tuple[str, ...] = (
    "6a_mechanism_solidify",
    "6b_emergence",
    "6c_universality",
)

PYTHIA_MODELS: tuple[tuple[str, str], ...] = (
    ("pythia_410m", "EleutherAI/pythia-410m-deduped"),
    ("pythia_1p4b", "EleutherAI/pythia-1.4b-deduped"),
    ("pythia_6p9b", "EleutherAI/pythia-6.9b-deduped"),
)
# step143000 is probed FIRST to lock the mature 6L circuit slice, then tracked from step0 -> step143000.
PYTHIA_STEPS_FULL: tuple[str, ...] = (
    "step143000",
    "step0",
    "step256",
    "step512",
    "step1000",
    "step2000",
    "step8000",
)
PYTHIA_STEPS_DRY: tuple[str, ...] = ("step143000", "step0", "step1000")
PYTHIA_MULTI_SEED_STEPS: frozenset[str] = frozenset({"step512", "step1000", "step2000", "step143000"})

OLMO2_REPO = "allenai/OLMo-2-1124-7B"
# Final checkpoint probed FIRST to lock the mature 6L circuit slice & topological split.
OLMO2_REVISIONS_FULL: tuple[str, ...] = (
    "stage1-step928646-tokens3896B",
    "step0_randinit",
    "stage1-step150-tokens1B",
    "stage1-step600-tokens3B",
    "stage1-step1000-tokens5B",
    "stage1-step5000-tokens21B",
    "stage1-step25000-tokens105B",
    "stage1-step250000-tokens1049B",
)
OLMO2_REVISIONS_DRY: tuple[str, ...] = (
    "stage1-step928646-tokens3896B",
    "step0_randinit",
    "stage1-step1000-tokens5B",
)

DISJOINT_METRIC3_TASKS: tuple[tuple[str, int], ...] = (
    ("c1a", 101),
    ("l4a", 202),
    ("l4b", 303),
    ("l5_s5", 404),
)


# ---------------------------------------------------------------------------
# Reference File Discovery & Synthetic Multi-Arch Model Builders
# ---------------------------------------------------------------------------

def _find_ref_file(ref_dir: Path | None, *rel_candidates: str) -> Path | None:
    """Locate an archived checkpoint or probe inside ``ref_dir`` (explicit paths then basename rglob)."""
    if ref_dir is None or not ref_dir.exists():
        return None
    for rel in rel_candidates:
        p = ref_dir / rel
        if p.exists():
            return p
    basenames = {Path(r).name for r in rel_candidates}
    for name in basenames:
        flat = ref_dir / name
        if flat.exists():
            return flat
        matches = sorted(ref_dir.rglob(name))
        if matches:
            return matches[0]
    return None


def _build_synthetic_arch_dir(
    tag: str,
    arch: str,
    seed: int,
    base_tmp: Path,
    n_layers: int = 6,
) -> tuple[Path, _MockTokenizer]:
    """Build a tiny safetensors HF model directory for any Experiment 6 architecture."""
    if arch in ("qwen2", "gemma4", "gemma4_unified"):
        return _build_synthetic_model_dir(tag=tag, arch=arch, seed=seed, base_tmp=base_tmp)

    torch.manual_seed(int(seed))
    out_dir = base_tmp / f"synth_{tag}_{arch}"
    out_dir.mkdir(parents=True, exist_ok=True)
    H = 32
    if arch == "llama":
        cfg = LlamaConfig(
            vocab_size=128,
            hidden_size=H,
            intermediate_size=64,
            num_hidden_layers=n_layers,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=256,
            attention_dropout=0.0,
            _attn_implementation="sdpa",
        )
        model: nn.Module = LlamaForCausalLM(cfg).eval()
    elif arch == "gpt_neox":
        cfg = GPTNeoXConfig(
            vocab_size=128,
            hidden_size=H,
            intermediate_size=64,
            num_hidden_layers=n_layers,
            num_attention_heads=4,
            max_position_embeddings=256,
            hidden_dropout=0.0,
            attention_dropout=0.0,
            _attn_implementation="sdpa",
        )
        model: nn.Module = GPTNeoXForCausalLM(cfg).eval()
    elif arch == "olmo2":
        cfg = Olmo2Config(
            vocab_size=128,
            hidden_size=H,
            intermediate_size=64,
            num_hidden_layers=n_layers,
            num_attention_heads=4,
            num_key_value_heads=4,
            max_position_embeddings=256,
            attention_dropout=0.0,
            _attn_implementation="sdpa",
        )
        model = Olmo2ForCausalLM(cfg).eval()
    elif arch == "gpt2":
        cfg = GPT2Config(
            vocab_size=128,
            n_embd=H,
            n_inner=64,
            n_layer=n_layers,
            n_head=4,
            n_positions=256,
            resid_pdrop=0.0,
            embd_pdrop=0.0,
            attn_pdrop=0.0,
            bos_token_id=1,
            eos_token_id=2,
            _attn_implementation="sdpa",
        )
        model = GPT2LMHeadModel(cfg).eval()
    elif arch == "esm":
        cfg = EsmConfig(
            vocab_size=128,
            hidden_size=H,
            intermediate_size=64,
            num_hidden_layers=n_layers,
            num_attention_heads=4,
            position_embedding_type="rotary",
            token_dropout=False,
            hidden_dropout_prob=0.0,
            attention_probs_dropout_prob=0.0,
            _attn_implementation="sdpa",
        )
        model = EsmForMaskedLM(cfg).eval()
    elif arch == "modernbert":
        cfg = ModernBertConfig(
            vocab_size=128,
            hidden_size=H,
            intermediate_size=64,
            num_hidden_layers=n_layers,
            num_attention_heads=4,
            global_attn_every_n_layers=2,
            local_attention=16,
            max_position_embeddings=256,
            pad_token_id=0,
            eos_token_id=1,
            bos_token_id=2,
            cls_token_id=2,
            sep_token_id=1,
            attention_dropout=0.0,
            mlp_dropout=0.0,
            embedding_dropout=0.0,
            _attn_implementation="sdpa",
        )
        model = ModernBertForMaskedLM(cfg).eval()
    elif arch == "dinov2":
        cfg = Dinov2Config(
            image_size=32,
            patch_size=16,
            hidden_size=H,
            num_hidden_layers=n_layers,
            num_attention_heads=4,
            mlp_ratio=2,
            use_swiglu_ffn=True,
            hidden_dropout_prob=0.0,
            attention_probs_dropout_prob=0.0,
            drop_path_rate=0.0,
            _attn_implementation="sdpa",
        )
        model = Dinov2Model(cfg).eval()
    elif arch == "falcon_mamba":
        cfg = FalconMambaConfig(
            vocab_size=128,
            hidden_size=H,
            state_size=8,
            num_hidden_layers=n_layers,
            conv_kernel=4,
            expand=2,
            time_step_rank=4,
        )
        model = FalconMambaForCausalLM(cfg).eval()
    else:
        raise ValueError(f"Unsupported synthetic arch: {arch!r}")

    model.config.save_pretrained(out_dir)
    sd = {k: v.detach().cpu().contiguous().clone() for k, v in model.state_dict().items()}
    save_file(sd, str(out_dir / "model.safetensors"))
    return out_dir, _MockTokenizer(vocab_size=128, bos_token_id=1, eos_token_id=2)


def _resolve_model_source(
    tag: str,
    repo_id: str,
    arch: str,
    seed: int,
    dry: bool,
    tmp_dir: Path | None,
    source_cache: dict[str, tuple[str | Path, Any]],
    load_tokenizer: bool = True,
    revision: str | None = None,
    n_layers_dry: int = 6,
) -> tuple[str | Path, Any]:
    cache_key = f"{tag}::{revision or 'main'}"
    if cache_key in source_cache:
        return source_cache[cache_key]
    if dry:
        assert tmp_dir is not None
        src, tok = _build_synthetic_arch_dir(
            tag=f"{tag}_{revision or 'main'}",
            arch=arch,
            seed=seed,
            base_tmp=tmp_dir,
            n_layers=n_layers_dry,
        )
        source_cache[cache_key] = (src, tok)
        return src, tok
    if load_tokenizer:
        tok = AutoTokenizer.from_pretrained(repo_id, revision=revision)
        if revision is not None and tok.bos_token_id is None and tok.eos_token_id is None:
            tok = AutoTokenizer.from_pretrained(repo_id)
        if tok.bos_token_id is None and tok.eos_token_id is None:
            cfg_tok = AutoConfig.from_pretrained(repo_id, revision=revision)
            if getattr(cfg_tok, "eos_token_id", None) is not None:
                tok.eos_token_id = int(cfg_tok.eos_token_id)
            if getattr(cfg_tok, "bos_token_id", None) is not None:
                tok.bos_token_id = int(cfg_tok.bos_token_id)
    else:
        tok = None
    source_cache[cache_key] = (repo_id, tok)
    return repo_id, tok


def _maybe_evict_hf(repo_id: str, tag: str, cleanup: bool, dry: bool) -> None:
    if cleanup and not dry:
        free_gb = evict_hf_model_cache(repo_id)
        print(f"[Exp6 Cache:{tag}] evicted {repo_id} -> {free_gb:.1f} GB free", flush=True)


# ---------------------------------------------------------------------------
# Task, TrainConfig, & StatsMatcher Helpers
# ---------------------------------------------------------------------------

def _make_task_v6(
    task_kind: str,
    tabular: dict[str, dict[str, tuple[Tensor, Tensor]]] | None = None,
    split: str = "test",
) -> Any:
    if task_kind == "1a":
        return AssociativeRecallTask(num_bits=8, unique_keys=True)
    if task_kind == "c1a":
        return InContextLinearRegressionTask(d=8, noise_std=0.1)
    if task_kind == "c1c":
        return InContextNonlinearRegressionTask(d=4, hidden=16, noise_std=0.1)
    if task_kind == "c2":
        return InContextLDSTask(d=6, rho=0.98)
    if task_kind == "l4a":
        return InContextSwitchingLDSTask(d=4, rho=0.98, p_sw=0.10)
    if task_kind == "l4b":
        return InContextBilinearRegressionTask(d=4, noise_std=0.1)
    if task_kind == "l5_s5":
        return S5StateTrackingTask(k_items=5)
    if task_kind == "bidir_c1a":
        return BidirectionalMaskedC1aTask(d=8, noise_std=0.1)
    if task_kind == "bidir_l4b":
        return BidirectionalMaskedL4BTask(d=4, noise_std=0.1)
    if task_kind in ("real_cal_housing", "cal_housing"):
        assert tabular is not None, "tabular bundle required for real_cal_housing"
        x_tr, y_tr = tabular["cal_housing"]["train"]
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
        x_s, y_s = tabular["cal_housing"][split]
        return RealRotatedTabularTask(x_s, y_s, name=f"cal_housing_{split}", noise_std=eff_noise_std)
    raise ValueError(f"Unknown task_kind: {task_kind!r}")


def _task_loss_kind(task_kind: str) -> str:
    if task_kind == "1a":
        return "bce"
    if task_kind == "l5_s5":
        return "ce_groups"
    return "mse"


def _make_train_cfg_v6(
    task_kind: str,
    steps: int,
    dry: bool,
    batch_size: int = 64,
    lr: float = 1e-3,
    seed: int = 42,
    rand_pos_max: int = 0,
    eval_every: int | None = None,
    save_ckpt_path: Path | None = None,
) -> TrainConfig:
    bs = min(batch_size, 4) if dry else int(batch_size)
    eval_n = 4 if dry else 512
    eval_bs = 4 if dry else min(int(batch_size), 64)
    loss_kind = _task_loss_kind(task_kind)

    if task_kind == "1a":
        min_l, max_l = 2, 8
        eval_ls: tuple[int, ...] = (4, 8) if dry else (4, 8, 12, 20, 30, 60)
    elif task_kind in ("c1a", "c1c", "real_cal_housing", "cal_housing", "bidir_c1a"):
        min_l, max_l = 4, 16
        eval_ls = (8, 16) if dry else (8, 16, 32, 64)
    elif task_kind == "c2":
        min_l, max_l = (4, 8) if dry else (8, 24)
        eval_ls = (8, 16) if dry else (8, 16, 32, 64)
    elif task_kind == "l4a":
        min_l, max_l = (8, 12) if dry else (24, 32)
        eval_ls = (8, 16) if dry else (16, 32, 64, 128)
    elif task_kind in ("l4b", "bidir_l4b"):
        min_l, max_l = (4, 8) if dry else (8, 24)
        eval_ls = (8, 16) if dry else (16, 32, 64)
    elif task_kind == "l5_s5":
        min_l, max_l = (4, 8) if dry else (4, 16)
        eval_ls = (4, 8) if dry else (4, 8, 12, 16, 24, 32, 64)
    else:
        raise ValueError(f"Unsupported task_kind: {task_kind!r}")

    total_steps = 3 if dry else int(steps)
    ev_every = 3 if dry else (int(eval_every) if eval_every is not None else min(1000, total_steps))
    rp = min(rand_pos_max, 32) if (dry and rand_pos_max > 0) else int(rand_pos_max)
    return TrainConfig(
        seed=int(seed),
        total_steps=total_steps,
        batch_size=bs,
        lr=float(lr),
        warmup_steps=1 if dry else min(500, max(1, total_steps // 10)),
        train_min_len=min_l,
        train_max_len=max_l,
        eval_lengths=eval_ls,
        eval_every=ev_every,
        eval_samples_per_length=eval_n,
        eval_batch_size=eval_bs,
        log_every=3 if dry else min(500, total_steps),
        rand_pos_max=rp,
        loss_kind=loss_kind,
        save_checkpoint_path=str(save_ckpt_path) if save_ckpt_path is not None else None,
        grad_accum_steps=1,
    )


def _build_stats_matcher(
    stats_kind: str,
    calib_rms: float = 1.0,
    mean_ref: Tensor | None = None,
    std_ref: Tensor | None = None,
    hidden_dim: int | None = None,
) -> nn.Module | None:
    if stats_kind == "none":
        return None
    if stats_kind == "scalar_rms":
        return ScalarRMSMatcher(init_rms=calib_rms)
    if stats_kind == "input_stats":
        if mean_ref is None or std_ref is None:
            assert hidden_dim is not None
            mean_ref = torch.zeros(hidden_dim, dtype=torch.float32)
            std_ref = torch.full((hidden_dim,), float(calib_rms), dtype=torch.float32)
        return InputStatsMatcher(mean_ref, std_ref, learnable_affine=True)
    raise ValueError(f"Unknown stats_kind: {stats_kind!r}")


def _load_linear_model_from_ckpt(
    backbone: nn.Module,
    task: Any,
    ckpt_path: Path,
    loss_kind: str,
    stats_kind: str,
    calib_rms: float = 1.0,
    mean_ref: Tensor | None = None,
    std_ref: Tensor | None = None,
) -> LinearTransferModel | None:
    """Attempt to load a ``LinearTransferModel`` from ``ckpt_path``; returns ``None`` if incompatible."""
    if not ckpt_path.exists():
        return None
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt.get("trainable_state_dict", {})
    bufs = ckpt.get("stats_matcher_buffers", {})
    w_in = sd.get("input_enc.weight")
    w_out = sd.get("decoder.weight")
    if w_in is None or w_out is None:
        return None
    if int(w_in.shape[0]) != int(backbone.hidden_dim) or int(w_in.shape[1]) != int(task.input_dim):
        return None
    if int(w_out.shape[0]) != int(task.output_dim) or int(w_out.shape[1]) != int(backbone.hidden_dim):
        return None

    # Infer exact stats_matcher kind from checkpoint keys if present
    if "stats_matcher.log_gamma" in sd:
        matcher: nn.Module | None = ScalarRMSMatcher(init_rms=calib_rms)
    elif "stats_matcher.gamma" in sd or ("mean_ref" in bufs and "std_ref" in bufs):
        m_ref = bufs.get("mean_ref", mean_ref)
        s_ref = bufs.get("std_ref", std_ref)
        if m_ref is None or s_ref is None or int(m_ref.shape[0]) != int(backbone.hidden_dim):
            return None
        matcher = InputStatsMatcher(m_ref, s_ref, learnable_affine=("stats_matcher.gamma" in sd))
    else:
        matcher = _build_stats_matcher(
            stats_kind, calib_rms=calib_rms, mean_ref=mean_ref, std_ref=std_ref, hidden_dim=int(backbone.hidden_dim)
        )

    model = LinearTransferModel(
        backbone=backbone,
        input_dim=task.input_dim,
        output_dim=task.output_dim,
        stats_matcher=matcher,
        init_seed=42,
        loss_kind=loss_kind,
    )
    try:
        model.load_trainable_state_dict(sd)
    except RuntimeError:
        return None
    return model


def _load_or_probe_english(
    tag: str,
    src: str | Path,
    tokenizer: Any,
    layer_indices: list[int],
    probes_dir: Path,
    ref_dir: Path | None,
    ref_probe_names: Sequence[str],
    device: torch.device,
    compute_dtype: torch.dtype,
    dry: bool,
    resume: bool,
    revision: str | None = None,
) -> dict[str, Any]:
    out_path = probes_dir / f"{tag}_english_probe.json"
    needed = set(int(L) for L in layer_indices)

    def _valid_probe(p: Path) -> dict[str, Any] | None:
        if not p.exists():
            return None
        d = json.loads(p.read_text(encoding="utf-8"))
        avail = {int(L) for L in d.get("layer_indices", [])}
        if needed.issubset(avail):
            return d
        return None

    if resume:
        existing = _valid_probe(out_path)
        if existing is not None:
            return existing

    if not dry and ref_probe_names:
        ref_p = _find_ref_file(ref_dir, *ref_probe_names)
        if ref_p is not None:
            loaded = _valid_probe(ref_p)
            if loaded is not None:
                _atomic_write_json(out_path, loaded)
                print(f"[Exp6 Probe:{tag}] reused reference probe {ref_p.name}", flush=True)
                return loaded

    probe = probe_english_heads_streamed(
        model_id_or_dir=src,
        tokenizer=tokenizer,
        layer_indices=layer_indices,
        device=device,
        compute_dtype=compute_dtype,
        repeat_len=6 if dry else 25,
        n_passages=4 if dry else 64,
        revision=revision,
    )
    _atomic_write_json(out_path, probe)
    return probe


def _calibrate_slice(
    src: str | Path,
    tokenizer: Any,
    layer_idx: int,
    device: torch.device,
    compute_dtype: torch.dtype,
    dry: bool,
    revision: str | None = None,
) -> tuple[Tensor, Tensor, dict[str, Any]]:
    texts = ("The quick brown fox jumps over the lazy dog.", "Linear algebra studies vector spaces.") if dry else None
    mean_ref, std_ref = calibrate_layer_stats_streamed(
        model_id_or_dir=src,
        tokenizer=tokenizer,
        layer_idx=layer_idx,
        device=device,
        compute_dtype=compute_dtype,
        texts=texts,
        revision=revision,
    )
    summary = _compute_calib_summary(mean_ref, std_ref, layer_idx=layer_idx)
    return mean_ref, std_ref, summary


def _train_or_reuse_arm(
    arm_name: str,
    phase: str,
    model_tag: str,
    task_kind: str,
    backbone: FrozenHFSlice,
    stats_kind: str,
    calib_rms: float,
    mean_ref: Tensor | None,
    std_ref: Tensor | None,
    steps: int,
    batch_size: int,
    lr: float,
    seed: int,
    out_dir: Path,
    ref_dir: Path | None,
    ref_ckpt_names: Sequence[str],
    device: torch.device,
    tabular: dict[str, dict[str, tuple[Tensor, Tensor]]] | None,
    dry: bool,
    resume: bool,
    save_ckpt: bool = True,
    extra_meta: dict[str, Any] | None = None,
) -> tuple[LinearTransferModel | None, Path, dict[str, Any]]:
    """Reuse archived/existing checkpoint or train arm cleanly, returning (model_or_None, ckpt_path, arm_json)."""
    arm_path = out_dir / "arms" / f"{arm_name}.json"
    ckpt_path = out_dir / "ckpts" / f"{arm_name}.pt"
    loss_kind = _task_loss_kind(task_kind)
    train_task = _make_task_v6(task_kind, tabular=tabular, split="train")
    eval_task = _make_task_v6(task_kind, tabular=tabular, split="test")

    # 1. Check reference checkpoint reuse (only when not dryrun, or if already saved locally)
    if not dry and ref_ckpt_names and not ckpt_path.exists():
        ref_ckpt = _find_ref_file(ref_dir, *ref_ckpt_names)
        if ref_ckpt is not None:
            loaded = _load_linear_model_from_ckpt(
                backbone, eval_task, ref_ckpt, loss_kind, stats_kind,
                calib_rms=calib_rms, mean_ref=mean_ref, std_ref=std_ref,
            )
            if loaded is not None:
                ckpt_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ref_ckpt, ckpt_path)
                raw_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                payload = {
                    "name": arm_name,
                    "phase": phase,
                    "model_tag": model_tag,
                    "task_kind": task_kind,
                    "stats_kind": stats_kind,
                    "backbone_mode": backbone.mode,
                    "seed": int(seed),
                    "slice_indices": list(backbone.layer_indices),
                    "reused_ref_ckpt": str(ref_ckpt),
                    "final_eval": raw_ckpt.get("final_eval", {}),
                    **(extra_meta or {}),
                }
                _atomic_write_json(arm_path, payload)
                print(f"[Exp6 Arm:{arm_name}] reused reference ckpt {ref_ckpt.name}", flush=True)
                return loaded.to(device).eval(), ckpt_path, payload

    # 2. Resume if arm_path exists (and ckpt_path exists when save_ckpt=True)
    if resume and arm_path.exists() and (not save_ckpt or ckpt_path.exists()):
        payload = json.loads(arm_path.read_text(encoding="utf-8"))
        loaded = (
            _load_linear_model_from_ckpt(
                backbone, eval_task, ckpt_path, loss_kind, stats_kind,
                calib_rms=calib_rms, mean_ref=mean_ref, std_ref=std_ref,
            )
            if ckpt_path.exists()
            else None
        )
        return (loaded.to(device).eval() if loaded is not None else None), ckpt_path, payload

    # 3. Train fresh
    matcher = _build_stats_matcher(
        stats_kind, calib_rms=calib_rms, mean_ref=mean_ref, std_ref=std_ref, hidden_dim=backbone.hidden_dim
    )
    model = LinearTransferModel(
        backbone=backbone,
        input_dim=train_task.input_dim,
        output_dim=train_task.output_dim,
        stats_matcher=matcher,
        init_seed=seed,
        loss_kind=loss_kind,
    ).to(device)
    cfg = _make_train_cfg_v6(
        task_kind=task_kind,
        steps=steps,
        dry=dry,
        batch_size=batch_size,
        lr=lr,
        seed=seed,
        save_ckpt_path=ckpt_path if save_ckpt else None,
    )
    res = train_transfer(
        model=model,
        task=train_task,
        cfg=cfg,
        device=device,
        eval_task=eval_task,
        verbose=not dry,
    )
    payload: dict[str, Any] = {
        "name": arm_name,
        "phase": phase,
        "model_tag": model_tag,
        "task_kind": task_kind,
        "stats_kind": stats_kind,
        "backbone_mode": backbone.mode,
        "is_bidirectional": backbone.is_bidirectional,
        "calib_rms": float(calib_rms),
        "seed": int(seed),
        "slice_indices": list(backbone.layer_indices),
        **(extra_meta or {}),
        **res,
    }
    if task_kind == "l5_s5":
        s5_lens = (4, 8) if dry else (4, 8, 12, 16, 24, 32, 64)
        payload["s5_details"] = eval_s5_model_details(
            model=model,
            task=eval_task,
            lengths=s5_lens,
            samples_per_length=4 if dry else 256,
            device=device,
            batch_size=4 if dry else 64,
        )
    _atomic_write_json(arm_path, payload)
    return model.eval(), ckpt_path, payload


# ---------------------------------------------------------------------------
def _needs_hf_model_loader(src: str | Path, arch: str | None = None) -> bool:
    """Return True for .bin-only models or 4.x->5.x key-converted models (DINOv2-giant) that must load via AutoModel."""
    if isinstance(src, Path) or Path(str(src)).exists():
        p = Path(str(src))
        if p.is_dir() and not any(p.glob("*.safetensors")):
            return True
        return False
    s_low = str(src).lower()
    if any(k in s_low for k in ("pythia-6.9b", "protgpt2", "esm2_", "dinov2")):
        return True
    if arch in ("gpt2", "esm", "dinov2"):
        return True
    return False


def _load_slice_v6(
    src: str | Path,
    start: int,
    end: int,
    compute_dtype: torch.dtype,
    mode: str = "pretrained",
    shuffle_seed: int = 7,
    grad_checkpointing: bool = False,
    device: torch.device | str | None = None,
    is_bidirectional: bool = False,
    revision: str | None = None,
    arch: str | None = None,
) -> FrozenHFSlice:
    if _needs_hf_model_loader(src, arch=arch):
        sl = FrozenHFSlice.from_hf_model(
            src,
            start=start,
            end=end,
            compute_dtype=compute_dtype,
            mode=mode,
            shuffle_seed=shuffle_seed,
            grad_checkpointing=grad_checkpointing,
            is_bidirectional=is_bidirectional,
            revision=revision,
        )
        return sl.to(device) if device is not None else sl
    return FrozenHFSlice.from_pretrained_selective(
        src,
        start=start,
        end=end,
        compute_dtype=compute_dtype,
        mode=mode,
        shuffle_seed=shuffle_seed,
        grad_checkpointing=grad_checkpointing,
        device=device,
        is_bidirectional=is_bidirectional,
        revision=revision,
    )


# Generalized OOM-Safe Decoupled 2-Step Zero-Shot Circuit Stitching (Exp 6)
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_zero_shot_stitch_decoupled_v6(
    src_a: str | Path,
    slice_bounds_a: tuple[int, int],
    ckpt_path_a: Path,
    stats_kind_a: str,
    calib_rms_a: float,
    split_a: int,
    src_b: str | Path,
    slice_bounds_b: tuple[int, int],
    ckpt_path_b: Path,
    stats_kind_b: str,
    calib_rms_b: float,
    split_b: int,
    task: Any,
    cal_length: int,
    test_length: int,
    device: torch.device | str,
    compute_dtype: torch.dtype,
    mode_a: str = "pretrained",
    mode_b: str = "pretrained",
    shuffle_seed: int = 42,
    is_bidirectional_a: bool = False,
    is_bidirectional_b: bool = False,
    revision_a: str | None = None,
    revision_b: str | None = None,
    n_cal: int = 256,
    n_test: int = 256,
    batch_size: int = 32,
    trivial_metric: float = 1.0,
    val_frac: float = 0.2,
    alphas: Sequence[float] = (1e-3, 1e-2, 1e-1, 1.0, 1e1, 1e2, 1e3),
) -> dict[str, Any]:
    """OOM-safe decoupled 2-step bidirectional zero-shot linear circuit stitching.

    Holds at most ONE model on GPU at a time and supports arbitrary ``revision``,
    ``mode`` (``pretrained`` / ``row_shuffle`` / ``random_init``), ``is_bidirectional``,
    and ``stats_matcher`` (``none`` / ``scalar_rms`` / ``input_stats``).
    """
    dev = torch.device(device)
    loss_kind = str(getattr(task, "loss_kind", "mse"))
    task_id = task.name if hasattr(task, "name") else type(task).__name__
    n_cal_batches = max(1, math.ceil(n_cal / batch_size))
    n_test_batches = max(1, math.ceil(n_test / batch_size))

    cal_batches = [
        task.sample(
            batch_size=min(batch_size, n_cal - bi * batch_size),
            length=cal_length,
            seed=derive_seed(f"exp6_stitch::{task_id}::cal::{cal_length}::{bi}"),
        )
        for bi in range(n_cal_batches)
        if n_cal - bi * batch_size > 0
    ]
    test_batches = [
        task.sample(
            batch_size=min(batch_size, n_test - bi * batch_size),
            length=test_length,
            seed=derive_seed(f"exp6_stitch::{task_id}::test::{test_length}::{bi}"),
        )
        for bi in range(n_test_batches)
        if n_test - bi * batch_size > 0
    ]
    T_cal = int(cal_batches[0].inputs.shape[1])
    T_te = int(test_batches[0].inputs.shape[1])

    # ---- Step 1: Model A ONLY on GPU ----
    slice_a = _load_slice_v6(
        src_a,
        start=slice_bounds_a[0],
        end=slice_bounds_a[1],
        compute_dtype=compute_dtype,
        mode=mode_a,
        shuffle_seed=shuffle_seed,
        grad_checkpointing=False,
        device=dev,
        is_bidirectional=is_bidirectional_a,
        revision=revision_a,
    )
    model_a = _load_linear_model_from_ckpt(
        slice_a, task, ckpt_path_a, loss_kind, stats_kind_a, calib_rms=calib_rms_a
    )
    if model_a is None:
        raise RuntimeError(f"Failed to load compatible model A from {ckpt_path_a}")
    model_a = model_a.to(dev).eval()
    n_layers_a = len(slice_a.layers)
    steps_a = {0, split_a, n_layers_a}

    cal_a_entry, cal_a_mid, cal_a_readout = [], [], []
    test_a_entry, test_a_mid = [], []
    intact_a_sum = 0.0
    total_test = 0
    try:
        for batch in cal_batches:
            bdev = TaskBatch(batch.inputs.to(dev), batch.targets.to(dev), batch.mask.to(dev), batch.length)
            cap = _run_model_capture_layer_steps(model_a, bdev, steps_a)
            cal_a_entry.append(cap[0].cpu())
            cal_a_mid.append(cap[split_a].cpu())
            cal_a_readout.append(_model_readout_from_captured(model_a, cap, n_layers_a, T_cal).cpu())
        for batch in test_batches:
            bdev = TaskBatch(batch.inputs.to(dev), batch.targets.to(dev), batch.mask.to(dev), batch.length)
            cap = _run_model_capture_layer_steps(model_a, bdev, steps_a)
            preds_a = _decode_from_backbone_exit(model_a, _model_readout_from_captured(model_a, cap, n_layers_a, T_te))
            err_sum, n_b = _batch_task_error(preds_a, batch, loss_kind, task)
            intact_a_sum += err_sum
            total_test += n_b
            test_a_entry.append(cap[0].cpu())
            test_a_mid.append(cap[split_a].cpu())
        shell_a = _ReadoutShell(decoder=model_a.decoder, proj_out=getattr(model_a, "proj_out", None))
    finally:
        del model_a, slice_a
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    Za_entry = torch.cat(cal_a_entry, dim=0)
    Za_mid = torch.cat(cal_a_mid, dim=0)
    Za_readout = torch.cat(cal_a_readout, dim=0)
    del cal_a_entry, cal_a_mid, cal_a_readout

    # ---- Step 2: Model B ONLY on GPU ----
    slice_b = _load_slice_v6(
        src_b,
        start=slice_bounds_b[0],
        end=slice_bounds_b[1],
        compute_dtype=compute_dtype,
        mode=mode_b,
        shuffle_seed=shuffle_seed,
        grad_checkpointing=False,
        device=dev,
        is_bidirectional=is_bidirectional_b,
        revision=revision_b,
    )
    model_b = _load_linear_model_from_ckpt(
        slice_b, task, ckpt_path_b, loss_kind, stats_kind_b, calib_rms=calib_rms_b
    )
    if model_b is None:
        raise RuntimeError(f"Failed to load compatible model B from {ckpt_path_b}")
    model_b = model_b.to(dev).eval()
    n_layers_b = len(slice_b.layers)
    steps_b = {0, split_b, n_layers_b}
    _, second_b = _split_backbone_halves(model_b.backbone, split_b)

    cal_b_entry, cal_b_mid, cal_b_readout = [], [], []
    test_b_entry, test_b_mid = [], []
    sums: dict[str, float] = {
        "intact_a": intact_a_sum,
        "intact_b": 0.0,
        "ab_stitched": 0.0,
        "ab_bypass_first_half": 0.0,
        "ab_bypass_second_half": 0.0,
        "ab_episode_shuffled": 0.0,
        "ba_stitched": 0.0,
        "ba_bypass_first_half": 0.0,
        "ba_bypass_second_half": 0.0,
        "ba_episode_shuffled": 0.0,
    }
    try:
        for batch in cal_batches:
            bdev = TaskBatch(batch.inputs.to(dev), batch.targets.to(dev), batch.mask.to(dev), batch.length)
            cap = _run_model_capture_layer_steps(model_b, bdev, steps_b)
            cal_b_entry.append(cap[0].cpu())
            cal_b_mid.append(cap[split_b].cpu())
            cal_b_readout.append(_model_readout_from_captured(model_b, cap, n_layers_b, T_cal).cpu())

        Zb_entry = torch.cat(cal_b_entry, dim=0)
        Zb_mid = torch.cat(cal_b_mid, dim=0)
        Zb_readout = torch.cat(cal_b_readout, dim=0)
        del cal_b_entry, cal_b_mid, cal_b_readout

        def _fit_dir(z_se: Tensor, z_sm: Tensor, z_dm: Tensor, z_dr: Tensor) -> dict[str, dict[str, Any]]:
            return {
                "stitched": fit_closed_form_ridge_stitch(z_sm, z_dm, val_frac=val_frac, alphas=alphas),
                "bypass_first_half": fit_closed_form_ridge_stitch(z_se, z_dm, val_frac=val_frac, alphas=alphas),
                "bypass_second_half": fit_closed_form_ridge_stitch(z_sm, z_dr, val_frac=val_frac, alphas=alphas),
                "episode_shuffled": fit_closed_form_ridge_stitch(
                    torch.roll(z_sm, shifts=1, dims=0), z_dm, val_frac=val_frac, alphas=alphas
                ),
            }

        fits_ab = _fit_dir(Za_entry, Za_mid, Zb_mid, Zb_readout)
        fits_ba = _fit_dir(Zb_entry, Zb_mid, Za_mid, Za_readout)
        del Za_entry, Za_mid, Za_readout, Zb_entry, Zb_mid, Zb_readout

        maps_ab = {k: (v["S"].to(dev), v["b"].to(dev)) for k, v in fits_ab.items()}

        def _apply_finish(
            h_src: Tensor, S_mat: Tensor, b_vec: Tensor, dst_second: nn.Module, dst_shell: nn.Module, split_dst: int
        ) -> Tensor:
            h_mapped = F.linear(h_src.float(), S_mat, b_vec)
            h_readout = _run_second_half_and_readout(dst_second, dst_shell, split_dst, h_mapped, T_te)
            return _decode_from_backbone_exit(dst_shell, h_readout)

        for bi, batch in enumerate(test_batches):
            bdev = TaskBatch(batch.inputs.to(dev), batch.targets.to(dev), batch.mask.to(dev), batch.length)
            cap_b = _run_model_capture_layer_steps(model_b, bdev, steps_b)
            preds_b = _decode_from_backbone_exit(model_b, _model_readout_from_captured(model_b, cap_b, n_layers_b, T_te))
            sums["intact_b"] += _batch_task_error(preds_b, batch, loss_kind, task)[0]
            test_b_entry.append(cap_b[0].cpu())
            test_b_mid.append(cap_b[split_b].cpu())

            ha_ent, ha_mid = test_a_entry[bi].to(dev), test_a_mid[bi].to(dev)
            sums["ab_stitched"] += _batch_task_error(
                _apply_finish(ha_mid, *maps_ab["stitched"], second_b, model_b, split_b), batch, loss_kind, task
            )[0]
            sums["ab_bypass_first_half"] += _batch_task_error(
                _apply_finish(ha_ent, *maps_ab["bypass_first_half"], second_b, model_b, split_b), batch, loss_kind, task
            )[0]
            sums["ab_bypass_second_half"] += _batch_task_error(
                _decode_from_backbone_exit(model_b, F.linear(ha_mid.float(), *maps_ab["bypass_second_half"])),
                batch, loss_kind, task,
            )[0]
            sums["ab_episode_shuffled"] += _batch_task_error(
                _apply_finish(ha_mid, *maps_ab["episode_shuffled"], second_b, model_b, split_b), batch, loss_kind, task
            )[0]
    finally:
        del test_a_entry, test_a_mid, second_b, model_b, slice_b
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    # ---- Step 3: ONLY second_a on GPU ----
    full_a_ref: FrozenHFSlice | None = None
    if mode_a == "pretrained":
        second_a: nn.Module = _load_slice_v6(
            src_a,
            start=slice_bounds_a[0] + split_a,
            end=slice_bounds_a[1],
            compute_dtype=compute_dtype,
            mode="pretrained",
            grad_checkpointing=False,
            device=dev,
            is_bidirectional=is_bidirectional_a,
            revision=revision_a,
        )
    else:
        full_a_ref = _load_slice_v6(
            src_a,
            start=slice_bounds_a[0],
            end=slice_bounds_a[1],
            compute_dtype=compute_dtype,
            mode=mode_a,
            shuffle_seed=shuffle_seed,
            grad_checkpointing=False,
            device=dev,
            is_bidirectional=is_bidirectional_a,
            revision=revision_a,
        )
        _, second_a = _split_backbone_halves(full_a_ref, split_a)

    shell_a = shell_a.to(dev).eval()
    maps_ba = {k: (v["S"].to(dev), v["b"].to(dev)) for k, v in fits_ba.items()}
    try:
        for bi, batch in enumerate(test_batches):
            hb_ent, hb_mid = test_b_entry[bi].to(dev), test_b_mid[bi].to(dev)
            h_ba = _run_second_half_and_readout(second_a, shell_a, split_a, F.linear(hb_mid.float(), *maps_ba["stitched"]), T_te)
            h_ba_b1 = _run_second_half_and_readout(second_a, shell_a, split_a, F.linear(hb_ent.float(), *maps_ba["bypass_first_half"]), T_te)
            h_ba_sh = _run_second_half_and_readout(second_a, shell_a, split_a, F.linear(hb_mid.float(), *maps_ba["episode_shuffled"]), T_te)
            sums["ba_stitched"] += _batch_task_error(_decode_from_backbone_exit(shell_a, h_ba), batch, loss_kind, task)[0]
            sums["ba_bypass_first_half"] += _batch_task_error(_decode_from_backbone_exit(shell_a, h_ba_b1), batch, loss_kind, task)[0]
            sums["ba_bypass_second_half"] += _batch_task_error(
                _decode_from_backbone_exit(shell_a, F.linear(hb_mid.float(), *maps_ba["bypass_second_half"])),
                batch, loss_kind, task,
            )[0]
            sums["ba_episode_shuffled"] += _batch_task_error(_decode_from_backbone_exit(shell_a, h_ba_sh), batch, loss_kind, task)[0]
    finally:
        del test_b_entry, test_b_mid, maps_ba, shell_a, second_a, full_a_ref
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    denom = float(max(total_test, 1))
    intact_a = sums["intact_a"] / denom
    intact_b = sums["intact_b"] / denom

    def _pack_dir(pfx: str, fits: dict[str, dict[str, Any]], intact_dst: float) -> dict[str, Any]:
        st_m = sums[f"{pfx}_stitched"] / denom
        main = _compute_stitch_summary_metrics(st_m, intact_dst, intact_a, intact_b, trivial_metric)
        return {
            "stitched_metric": main["metric"],
            "fidelity_ratio": main["fidelity_ratio"],
            "normalized_skill": main["normalized_skill"],
            "best_alpha": fits["stitched"]["best_alpha"],
            "val_hidden_r2": fits["stitched"]["val_hidden_r2"],
            "controls": {
                ck: {
                    **_compute_stitch_summary_metrics(sums[f"{pfx}_{ck}"] / denom, intact_dst, intact_a, intact_b, trivial_metric),
                    "best_alpha": fits[ck]["best_alpha"],
                    "val_hidden_r2": fits[ck]["val_hidden_r2"],
                }
                for ck in ("bypass_first_half", "bypass_second_half", "episode_shuffled")
            },
        }

    return {
        "loss_kind": loss_kind,
        "cal_length": int(cal_length),
        "test_length": int(test_length),
        "n_cal": int(n_cal),
        "n_test": int(total_test),
        "split_a": int(split_a),
        "split_b": int(split_b),
        "mode_a": mode_a,
        "mode_b": mode_b,
        "intact_a": float(intact_a),
        "intact_b": float(intact_b),
        "a_to_b": _pack_dir("ab", fits_ab, intact_dst=intact_b),
        "b_to_a": _pack_dir("ba", fits_ba, intact_dst=intact_a),
    }


# ---------------------------------------------------------------------------
# Disjoint-Seed Metric 3 Helper
# ---------------------------------------------------------------------------

def _run_disjoint_metric3(
    tag: str,
    phase: str,
    backbone: FrozenHFSlice,
    calib_rms: float,
    out_dir: Path,
    device: torch.device,
    dry: bool,
    resume: bool,
) -> Path:
    out_path = out_dir / "whitebox" / f"disjoint_metric3_{tag}.json"
    if resume and out_path.exists():
        return out_path

    t0 = time.time()
    w_in_by_task: dict[str, Tensor] = {}
    w_out_by_task: dict[str, Tensor] = {}
    seeds_used: dict[str, int] = {}

    for tk, init_seed in DISJOINT_METRIC3_TASKS:
        arm_name = f"disjoint_m3_{tag}_{tk}_s{init_seed}"
        model, ckpt_path, _ = _train_or_reuse_arm(
            arm_name=arm_name,
            phase=phase,
            model_tag=tag,
            task_kind=tk,
            backbone=backbone,
            stats_kind="scalar_rms",
            calib_rms=calib_rms,
            mean_ref=None,
            std_ref=None,
            steps=3000,
            batch_size=64,
            lr=1e-3,
            seed=init_seed,
            out_dir=out_dir,
            ref_dir=None,
            ref_ckpt_names=(),
            device=device,
            tabular=None,
            dry=dry,
            resume=resume,
            save_ckpt=True,
        )
        assert model is not None
        w_in_by_task[tk] = model.input_enc.weight.detach().cpu().float()
        w_out_by_task[tk] = model.decoder.weight.detach().cpu().float()
        seeds_used[tk] = int(init_seed)
        del model

    n_draws = 30 if dry else 500
    enrich_in: dict[str, Any] = {}
    enrich_out: dict[str, Any] = {}
    for t1, t2 in combinations(sorted(w_in_by_task.keys()), 2):
        pk = f"{t1}_vs_{t2}"
        enrich_in[pk] = compute_subspace_enrichment(
            w_in_by_task[t1], w_in_by_task[t2], n_haar_draws=n_draws, seed=derive_seed(f"dm3_in::{tag}::{pk}")
        )
        enrich_out[pk] = compute_subspace_enrichment(
            w_out_by_task[t1], w_out_by_task[t2], n_haar_draws=n_draws, seed=derive_seed(f"dm3_out::{tag}::{pk}")
        )

    payload = {
        "name": f"disjoint_metric3_{tag}",
        "phase": phase,
        "model_tag": tag,
        "slice_indices": list(backbone.layer_indices),
        "init_seeds": seeds_used,
        "subspace_enrichment": {"input_enc": enrich_in, "decoder": enrich_out},
        "wall_s": round(time.time() - t0, 2),
    }
    _atomic_write_json(out_path, payload)
    return out_path


# ---------------------------------------------------------------------------
# Phase 1: 6a_mechanism_solidify
# ---------------------------------------------------------------------------

def _run_whitebox_suite_for_model(
    tag: str,
    phase: str,
    backbone: FrozenHFSlice,
    english_probe: dict[str, Any],
    models_by_task: dict[str, LinearTransferModel],
    tasks_by_name: dict[str, Any],
    out_dir: Path,
    device: torch.device,
    dry: bool,
    resume: bool,
) -> None:
    wb_dir = out_dir / "whitebox"
    ev_n = 4 if dry else 256
    mc_n = 4 if dry else 64
    bs = 4 if dry else 32
    ks = (2, 4) if dry else (2, 4, 8, 16)
    n_rand = 2 if dry else 10

    # 1. Sublayer MLP ablation + quadratic feature emergence on C1a & L4-B
    for tk in ("c1a", "l4b"):
        if tk not in models_by_task:
            continue
        m = models_by_task[tk]
        t = tasks_by_name[tk]
        lens = (8, 16) if dry else ((16, 32, 64) if tk == "l4b" else (8, 16, 32, 64))

        mlp_path = wb_dir / f"mlp_ablation_{tag}_{tk}.json"
        if not (resume and mlp_path.exists()):
            res = run_sublayer_mlp_ablation(
                model=m, task=t, english_probe=english_probe, lengths=lens,
                device=device, eval_samples=ev_n, batch_size=bs, mean_cache_samples=mc_n,
            )
            _atomic_write_json(mlp_path, {"phase": phase, "model_tag": tag, "task_kind": tk, **res})

        quad_path = wb_dir / f"quad_probe_{tag}_{tk}.json"
        if not (resume and quad_path.exists()):
            res = probe_quadratic_feature_emergence(
                model=m, task=t, device=device,
                length=8 if dry else 32, n_episodes=8 if dry else 128, batch_size=bs,
            )
            _atomic_write_json(quad_path, {"phase": phase, "model_tag": tag, "task_kind": tk, **res})

    # 2. Circuit sufficiency curve on all provided tasks (1a, c1a, real_cal, l4b)
    for tk, m in models_by_task.items():
        suff_path = wb_dir / f"sufficiency_{tag}_{tk}.json"
        if resume and suff_path.exists():
            continue
        t = tasks_by_name[tk]
        if tk == "1a":
            lens = (4, 8) if dry else (8, 20, 60)
        elif tk == "l4b":
            lens = (8, 16) if dry else (16, 32, 64)
        else:
            lens = (8, 16) if dry else (8, 16, 32, 64)
        res = run_circuit_sufficiency_curve(
            model=m, task=t, english_probe=english_probe, lengths=lens,
            device=device, ks=ks, n_random_draws=n_rand,
            eval_samples=ev_n, batch_size=bs, mean_cache_samples=mc_n,
        )
        _atomic_write_json(suff_path, {"phase": phase, "model_tag": tag, "task_kind": tk, **res})


def _run_bus_suite_for_model(
    tag: str,
    phase: str,
    c1a_model: LinearTransferModel,
    c1a_rs_model: LinearTransferModel,
    backbone_pre: FrozenHFSlice,
    stats_kind: str,
    calib_rms: float,
    mean_ref: Tensor | None,
    std_ref: Tensor | None,
    tabular: dict[str, dict[str, tuple[Tensor, Tensor]]],
    out_dir: Path,
    device: torch.device,
    dry: bool,
    resume: bool,
) -> None:
    bus_path = out_dir / "whitebox" / f"bus_{tag}.json"
    if resume and bus_path.exists():
        return

    t0 = time.time()
    c1a_t = _make_task_v6("c1a")
    c1c_t = _make_task_v6("c1c")
    l4b_t = _make_task_v6("l4b")
    cal_pair = (_make_task_v6("real_cal_housing", tabular, "train"), _make_task_v6("real_cal_housing", tabular, "test"))
    targets = {"c1c": c1c_t, "l4b": l4b_t, "real_cal_housing": cal_pair}

    ev_lens = (8, 16) if dry else (8, 16, 32, 64)
    swap_steps = 3 if dry else 1500
    mt_steps = 3 if dry else 4000
    bs = 4 if dry else 64
    ev_n = 4 if dry else 256

    pre_swap = run_universal_bus_swap(
        base_model=copy.deepcopy(c1a_model), target_tasks=targets, device=device,
        steps=swap_steps, lr=3e-3, batch_size=bs, eval_lengths=ev_lens, eval_samples=ev_n,
    )
    rs_swap = run_universal_bus_swap(
        base_model=copy.deepcopy(c1a_rs_model), target_tasks=targets, device=device,
        steps=swap_steps, lr=3e-3, batch_size=bs, eval_lengths=ev_lens, eval_samples=ev_n,
    )
    matcher_mt = _build_stats_matcher(
        stats_kind, calib_rms=calib_rms, mean_ref=mean_ref, std_ref=std_ref, hidden_dim=backbone_pre.hidden_dim
    )
    multitask = train_shared_multitask_bus(
        backbone=backbone_pre,
        stats_matcher=matcher_mt,
        train_tasks={"c1a": c1a_t, "c1c": c1c_t},
        heldout_tasks={"l4b": l4b_t, "real_cal_housing": cal_pair},
        device=device,
        steps=mt_steps,
        lr=1e-3,
        batch_size=bs,
        eval_lengths=ev_lens,
        eval_samples=ev_n,
        heldout_readout_steps=swap_steps,
        heldout_readout_lr=3e-3,
    )
    _atomic_write_json(
        bus_path,
        {
            "name": f"bus_{tag}",
            "phase": phase,
            "model_tag": tag,
            "pretrained_frozen_bus_swap": pre_swap,
            "row_shuffle_frozen_bus_swap": rs_swap,
            "shared_multitask_bus": multitask,
            "wall_s": round(time.time() - t0, 2),
        },
    )


def _run_phase_6a(
    args: argparse.Namespace,
    out_dir: Path,
    ref_dir: Path | None,
    device: torch.device,
    compute_dtype: torch.dtype,
    tabular: dict[str, dict[str, tuple[Tensor, Tensor]]],
    meta: dict[str, Any],
    source_cache: dict[str, tuple[str | Path, Any]],
    tmp_dir: Path | None,
) -> None:
    phase = "6a_mechanism_solidify"
    dry = bool(args.dryrun_synthetic)
    resume = bool(args.resume)

    # ---- 1. Fair L4-B Scratch Sweep (4.2M MT-RoPE-RandPos across 3 LRs, 20k steps) ----
    l4b_task = _make_task_v6("l4b")
    for lr_val, lr_tag in ((3e-4, "3e4"), (1e-3, "1e3"), (3e-3, "3e3")):
        arm_name = f"l4b_mt_rope_lr{lr_tag}_20k"
        arm_path = out_dir / "arms" / f"{arm_name}.json"
        if resume and arm_path.exists():
            continue
        bb = RoPETransformer(
            hidden_dim=32 if dry else 256,
            num_layers=2 if dry else 4,
            n_heads=4 if dry else 8,
            intermediate_dim=64 if dry else 688,
            rope_base=500_000.0,
            init_seed=42,
            freeze=False,
        )
        m = LinearTransferModel(bb, l4b_task.input_dim, l4b_task.output_dim, init_seed=42, loss_kind="mse").to(device)
        cfg = _make_train_cfg_v6(
            "l4b", steps=20000, dry=dry, batch_size=64, lr=lr_val, seed=42, rand_pos_max=128, eval_every=2000
        )
        res = train_transfer(m, l4b_task, cfg, device=device, verbose=not dry)
        _atomic_write_json(arm_path, {"name": arm_name, "phase": phase, "model_tag": "mt_rope", "lr": lr_val, **res})
        del m, bb

    # ---- 2. Llama-3.1-8B (L12-17, mid_stats) + Qwen2.5-7B (L10-15, linear mid) ----
    llama_repo = "NousResearch/Meta-Llama-3.1-8B"
    qwen7_repo = "Qwen/Qwen2.5-7B"
    llama_slice = (1, 4) if dry else (12, 17)
    qwen7_slice = (1, 4) if dry else (10, 15)

    llama_src, llama_tok = _resolve_model_source("llama_8b", llama_repo, "llama", 6101, dry, tmp_dir, source_cache)
    qwen7_src, qwen7_tok = _resolve_model_source("qwen_7b", qwen7_repo, "qwen2", 6102, dry, tmp_dir, source_cache)

    llama_probe = _load_or_probe_english(
        "llama_8b", llama_src, llama_tok, list(range(llama_slice[0], llama_slice[1] + 1)),
        out_dir / "probes", ref_dir, ("exp2/llama_english_probe.json", "llama_english_probe.json"),
        device, compute_dtype, dry, resume,
    )
    qwen7_probe = _load_or_probe_english(
        "qwen_7b", qwen7_src, qwen7_tok, list(range(qwen7_slice[0], qwen7_slice[1] + 1)),
        out_dir / "probes", ref_dir,
        ("exp4/qwen_7b_english_probe.json", "exp2/qwen_english_probe.json", "qwen_english_probe.json"),
        device, compute_dtype, dry, resume,
    )
    llama_topo = find_topological_split(llama_probe, list(range(llama_slice[0], llama_slice[1] + 1)))
    qwen7_topo = find_topological_split(qwen7_probe, list(range(qwen7_slice[0], qwen7_slice[1] + 1)))
    meta["llama_8b_topo"] = llama_topo
    meta["qwen_7b_topo"] = qwen7_topo

    # 2a. Llama-3.1-8B white-box + sufficiency + bus
    ll_mean, ll_std, ll_cal = _calibrate_slice(llama_src, llama_tok, llama_slice[0], device, compute_dtype, dry)
    ll_rms = float(ll_cal["std_median"])
    ll_pre_slice = FrozenHFSlice.from_pretrained_selective(
        llama_src, start=llama_slice[0], end=llama_slice[1], compute_dtype=compute_dtype, mode="pretrained", device=device
    )
    ll_rs_slice = FrozenHFSlice.from_pretrained_selective(
        llama_src, start=llama_slice[0], end=llama_slice[1], compute_dtype=compute_dtype, mode="row_shuffle", shuffle_seed=42, device=device
    )
    try:
        m_ll_1a, ck_ll_1a, _ = _train_or_reuse_arm(
            "llama_1a_mid_stats", phase, "llama_8b", "1a", ll_pre_slice, "input_stats", ll_rms, ll_mean, ll_std,
            4000, 64, 1e-3, 42, out_dir, ref_dir, ("exp2/llama_1a_mid_stats_s42.pt", "llama_1a_mid_stats_s42.pt"),
            device, tabular, dry, resume,
        )
        m_ll_c1a, ck_ll_c1a, _ = _train_or_reuse_arm(
            "c1a_llama_mid_stats", phase, "llama_8b", "c1a", ll_pre_slice, "input_stats", ll_rms, ll_mean, ll_std,
            4000, 64, 1e-3, 42, out_dir, ref_dir, ("exp3/c1a_llama_mid_stats.pt", "c1a_llama_mid_stats.pt"),
            device, tabular, dry, resume,
        )
        m_ll_cal, _, _ = _train_or_reuse_arm(
            "real_cal_llama_mid_stats", phase, "llama_8b", "real_cal_housing", ll_pre_slice, "input_stats", ll_rms, ll_mean, ll_std,
            4000, 64, 1e-3, 42, out_dir, ref_dir, ("exp3/real_cal_llama_mid_stats.pt", "real_cal_llama_mid_stats.pt"),
            device, tabular, dry, resume,
        )
        m_ll_l4b, ck_ll_l4b, _ = _train_or_reuse_arm(
            "l4b_llama_mid_stats", phase, "llama_8b", "l4b", ll_pre_slice, "input_stats", ll_rms, ll_mean, ll_std,
            4500, 64, 1e-3, 42, out_dir, ref_dir, (), device, tabular, dry, resume,
        )
        m_ll_c1a_rs, ck_ll_c1a_rs, _ = _train_or_reuse_arm(
            "c1a_llama_mid_stats_rs", phase, "llama_8b", "c1a", ll_rs_slice, "input_stats", ll_rms, ll_mean, ll_std,
            4000, 64, 1e-3, 42, out_dir, ref_dir, (), device, tabular, dry, resume,
        )
        _, ck_ll_l4b_rs, _ = _train_or_reuse_arm(
            "l4b_llama_mid_stats_rs", phase, "llama_8b", "l4b", ll_rs_slice, "input_stats", ll_rms, ll_mean, ll_std,
            4500, 64, 1e-3, 42, out_dir, ref_dir, (), device, tabular, dry, resume,
        )
        assert m_ll_1a is not None and m_ll_c1a is not None and m_ll_cal is not None and m_ll_l4b is not None and m_ll_c1a_rs is not None
        _run_whitebox_suite_for_model(
            "llama_8b", phase, ll_pre_slice, llama_probe,
            {"1a": m_ll_1a, "c1a": m_ll_c1a, "real_cal": m_ll_cal, "l4b": m_ll_l4b},
            {
                "1a": _make_task_v6("1a"),
                "c1a": _make_task_v6("c1a"),
                "real_cal": _make_task_v6("real_cal_housing", tabular, "test"),
                "l4b": _make_task_v6("l4b"),
            },
            out_dir, device, dry, resume,
        )
        _run_bus_suite_for_model(
            "llama_8b", phase, m_ll_c1a, m_ll_c1a_rs, ll_pre_slice,
            "input_stats", ll_rms, ll_mean, ll_std, tabular, out_dir, device, dry, resume,
        )
    finally:
        del ll_pre_slice, ll_rs_slice
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # 2b. Qwen2.5-7B white-box + sufficiency + bus
    q7_mean, q7_std, q7_cal = _calibrate_slice(qwen7_src, qwen7_tok, qwen7_slice[0], device, compute_dtype, dry)
    q7_rms = float(q7_cal["std_median"])
    q7_pre_slice = FrozenHFSlice.from_pretrained_selective(
        qwen7_src, start=qwen7_slice[0], end=qwen7_slice[1], compute_dtype=compute_dtype, mode="pretrained", device=device
    )
    q7_rs_slice = FrozenHFSlice.from_pretrained_selective(
        qwen7_src, start=qwen7_slice[0], end=qwen7_slice[1], compute_dtype=compute_dtype, mode="row_shuffle", shuffle_seed=42, device=device
    )
    try:
        m_q7_1a, _, _ = _train_or_reuse_arm(
            "qwen_1a_mid", phase, "qwen_7b", "1a", q7_pre_slice, "none", q7_rms, None, None,
            4000, 64, 1e-3, 42, out_dir, ref_dir, ("exp2/qwen_1a_mid_s42.pt", "qwen_1a_mid_s42.pt"),
            device, tabular, dry, resume,
        )
        m_q7_c1a, ck_q7_c1a, _ = _train_or_reuse_arm(
            "c1a_qwen_mid", phase, "qwen_7b", "c1a", q7_pre_slice, "none", q7_rms, None, None,
            4000, 64, 1e-3, 42, out_dir, ref_dir, ("exp3/c1a_qwen_mid.pt", "c1a_qwen_mid.pt"),
            device, tabular, dry, resume,
        )
        m_q7_c1a_rs, ck_q7_c1a_rs, _ = _train_or_reuse_arm(
            "c1a_qwen_row_shuffle", phase, "qwen_7b", "c1a", q7_rs_slice, "none", q7_rms, None, None,
            4000, 64, 1e-3, 42, out_dir, ref_dir, ("exp3/c1a_qwen_row_shuffle.pt", "c1a_qwen_row_shuffle.pt"),
            device, tabular, dry, resume,
        )
        m_q7_l4b, ck_q7_l4b, _ = _train_or_reuse_arm(
            "l4b_qwen_7b_L10_15", phase, "qwen_7b", "l4b", q7_pre_slice, "none", q7_rms, None, None,
            4500, 64, 1e-3, 42, out_dir, ref_dir, (), device, tabular, dry, resume,
        )
        _, ck_q7_l4b_rs, _ = _train_or_reuse_arm(
            "l4b_qwen_7b_L10_15_rs", phase, "qwen_7b", "l4b", q7_rs_slice, "none", q7_rms, None, None,
            4500, 64, 1e-3, 42, out_dir, ref_dir, (), device, tabular, dry, resume,
        )
        assert m_q7_1a is not None and m_q7_c1a is not None and m_q7_c1a_rs is not None and m_q7_l4b is not None
        _run_whitebox_suite_for_model(
            "qwen_7b", phase, q7_pre_slice, qwen7_probe,
            {"1a": m_q7_1a, "c1a": m_q7_c1a, "l4b": m_q7_l4b},
            {"1a": _make_task_v6("1a"), "c1a": _make_task_v6("c1a"), "l4b": _make_task_v6("l4b")},
            out_dir, device, dry, resume,
        )
        _run_bus_suite_for_model(
            "qwen_7b", phase, m_q7_c1a, m_q7_c1a_rs, q7_pre_slice,
            "none", q7_rms, None, None, tabular, out_dir, device, dry, resume,
        )
        # Qwen-7B extra L5-S5 seeds (s43, s44) + disjoint-seed Metric 3
        for s_ex in (43, 44):
            _train_or_reuse_arm(
                f"qwen_7b_l5_s5_centered6_s{s_ex}", phase, "qwen_7b", "l5_s5", q7_pre_slice,
                "scalar_rms", q7_rms, None, None, 4500, 64, 1e-3, s_ex, out_dir, None, (),
                device, None, dry, resume, save_ckpt=False,
            )
        _run_disjoint_metric3("qwen_7b", phase, q7_pre_slice, q7_rms, out_dir, device, dry, resume)
    finally:
        del q7_pre_slice, q7_rs_slice
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # 2c. Topologically Placed Bidirectional Stitching #1 (Llama-3.1-8B <-> Qwen2.5-7B on C1a & L4-B)
    stitch1_path = out_dir / "stitch" / "topo_llama8b_vs_qwen7b.json"
    if not (resume and stitch1_path.exists()):
        cal_l, te_l = (4, 8) if dry else (16, 64)
        n_c, n_t, s_bs = (6, 4, 4) if dry else (256, 256, 32)
        st1_tasks: dict[str, Any] = {}
        for tk, ck_a_pre, ck_a_rs, ck_b_pre, ck_b_rs in (
            ("c1a", ck_ll_c1a, ck_ll_c1a_rs, ck_q7_c1a, ck_q7_c1a_rs),
            ("l4b", ck_ll_l4b, ck_ll_l4b_rs, ck_q7_l4b, ck_q7_l4b_rs),
        ):
            t_obj = _make_task_v6(tk)
            st1_tasks[tk] = {
                "pretrained": evaluate_zero_shot_stitch_decoupled_v6(
                    llama_src, llama_slice, ck_a_pre, "input_stats", ll_rms, int(llama_topo["split_local"]),
                    qwen7_src, qwen7_slice, ck_b_pre, "none", q7_rms, int(qwen7_topo["split_local"]),
                    t_obj, cal_l, te_l, device, compute_dtype,
                    mode_a="pretrained", mode_b="pretrained", n_cal=n_c, n_test=n_t, batch_size=s_bs,
                ),
                "row_shuffle": evaluate_zero_shot_stitch_decoupled_v6(
                    llama_src, llama_slice, ck_a_rs, "input_stats", ll_rms, int(llama_topo["split_local"]),
                    qwen7_src, qwen7_slice, ck_b_rs, "none", q7_rms, int(qwen7_topo["split_local"]),
                    t_obj, cal_l, te_l, device, compute_dtype,
                    mode_a="row_shuffle", mode_b="row_shuffle", n_cal=n_c, n_test=n_t, batch_size=s_bs,
                ),
            }
        _atomic_write_json(
            stitch1_path,
            {
                "name": "topo_llama8b_vs_qwen7b",
                "phase": phase,
                "topo_a": llama_topo,
                "topo_b": qwen7_topo,
                "tasks": st1_tasks,
            },
        )
    _maybe_evict_hf(llama_repo, "llama_8b", args.cleanup_hf_cache, dry)
    _maybe_evict_hf(qwen7_repo, "qwen_7b", args.cleanup_hf_cache, dry)

    # ---- 3. Qwen2.5-0.5B (L14-19): 2 extra seeds (s43, s44) on L5-S5 ----
    q05_repo = "Qwen/Qwen2.5-0.5B"
    q05_slice = (1, 4) if dry else (14, 19)
    q05_src, q05_tok = _resolve_model_source("qwen_0p5b", q05_repo, "qwen2", 6103, dry, tmp_dir, source_cache)
    _, _, q05_cal = _calibrate_slice(q05_src, q05_tok, q05_slice[0], device, compute_dtype, dry)
    q05_bb = FrozenHFSlice.from_pretrained_selective(
        q05_src, start=q05_slice[0], end=q05_slice[1], compute_dtype=compute_dtype, mode="pretrained", device=device
    )
    try:
        for s_ex in (43, 44):
            _train_or_reuse_arm(
                f"qwen_0p5b_l5_s5_centered6_s{s_ex}", phase, "qwen_0p5b", "l5_s5", q05_bb,
                "scalar_rms", float(q05_cal["std_median"]), None, None, 4500, 64, 1e-3, s_ex,
                out_dir, None, (), device, None, dry, resume, save_ckpt=False,
            )
    finally:
        del q05_bb
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    _maybe_evict_hf(q05_repo, "qwen_0p5b", args.cleanup_hf_cache, dry)

    # ---- 4. Gemma-4-12B (L14-19): 3-seed anisotropy docking check ----
    g12_repo = "google/gemma-4-12B"
    g12_slice = (1, 4) if dry else (14, 19)
    g12_src, g12_tok = _resolve_model_source("gemma4_12b", g12_repo, "gemma4_unified", 6104, dry, tmp_dir, source_cache)
    g12_mean, g12_std, g12_cal = _calibrate_slice(g12_src, g12_tok, g12_slice[0], device, compute_dtype, dry)
    g12_bb = FrozenHFSlice.from_pretrained_selective(
        g12_src, start=g12_slice[0], end=g12_slice[1], compute_dtype=compute_dtype, mode="pretrained", device=device
    )
    try:
        for tk in ("c1a", "l4b"):
            for dock_name, skind in (("scalar_rms", "scalar_rms"), ("per_channel", "input_stats")):
                for s_ex in (42, 43, 44):
                    _train_or_reuse_arm(
                        f"gemma4_12b_L14_19_{tk}_{dock_name}_s{s_ex}", phase, "gemma4_12b", tk, g12_bb,
                        skind, float(g12_cal["std_median"]), g12_mean, g12_std, 3500, 64, 1e-3, s_ex,
                        out_dir, None, (), device, None, dry, resume, save_ckpt=False,
                    )
    finally:
        del g12_bb
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    _maybe_evict_hf(g12_repo, "gemma4_12b", args.cleanup_hf_cache, dry)

    # ---- 5. Gemma-4-31B (L21-26) + Qwen2.5-32B (L33-38) ----
    g31_repo = "google/gemma-4-31B"
    q32_repo = "Qwen/Qwen2.5-32B"
    g31_slice = (1, 4) if dry else (21, 26)
    q32_slice = (1, 4) if dry else (33, 38)
    g31_src, g31_tok = _resolve_model_source("gemma4_31b", g31_repo, "gemma4", 6105, dry, tmp_dir, source_cache)
    q32_src, q32_tok = _resolve_model_source("qwen_32b", q32_repo, "qwen2", 6106, dry, tmp_dir, source_cache)

    g31_probe = _load_or_probe_english(
        "gemma4_31b", g31_src, g31_tok, list(range(g31_slice[0], g31_slice[1] + 1)),
        out_dir / "probes", ref_dir, ("exp4/gemma4_31b_english_probe.json", "gemma4_31b_english_probe.json"),
        device, compute_dtype, dry, resume,
    )
    q32_probe = _load_or_probe_english(
        "qwen_32b", q32_src, q32_tok, list(range(q32_slice[0], q32_slice[1] + 1)),
        out_dir / "probes", ref_dir, ("exp4/qwen_32b_english_probe.json", "qwen_32b_english_probe.json"),
        device, compute_dtype, dry, resume,
    )
    g31_topo = find_topological_split(g31_probe, list(range(g31_slice[0], g31_slice[1] + 1)))
    q32_topo = find_topological_split(q32_probe, list(range(q32_slice[0], q32_slice[1] + 1)))
    meta["gemma4_31b_topo"] = g31_topo
    meta["qwen_32b_topo"] = q32_topo

    _, _, g31_cal = _calibrate_slice(g31_src, g31_tok, g31_slice[0], device, compute_dtype, dry)
    _, _, q32_cal = _calibrate_slice(q32_src, q32_tok, q32_slice[0], device, compute_dtype, dry)
    g31_rms = float(g31_cal["std_median"])
    q32_rms = float(q32_cal["std_median"])

    # Prepare Gemma-4-31B C1a ckpts (pretrained + row_shuffle)
    g31_pre = FrozenHFSlice.from_pretrained_selective(
        g31_src, start=g31_slice[0], end=g31_slice[1], compute_dtype=compute_dtype, mode="pretrained", device=device
    )
    try:
        _, ck_g31_c1a, _ = _train_or_reuse_arm(
            "gemma4_31b_c1a_centered6", phase, "gemma4_31b", "c1a", g31_pre, "scalar_rms", g31_rms, None, None,
            4000, 64, 1e-3, 42, out_dir, ref_dir, ("exp5/gemma4_31b_c1a_centered6.pt", "gemma4_31b_c1a_centered6.pt"),
            device, None, dry, resume,
        )
    finally:
        del g31_pre
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    g31_rs = FrozenHFSlice.from_pretrained_selective(
        g31_src, start=g31_slice[0], end=g31_slice[1], compute_dtype=compute_dtype, mode="row_shuffle", shuffle_seed=42, device=device
    )
    try:
        _, ck_g31_c1a_rs, _ = _train_or_reuse_arm(
            "gemma4_31b_c1a_centered6_row_shuffle", phase, "gemma4_31b", "c1a", g31_rs, "scalar_rms", g31_rms, None, None,
            4000, 64, 1e-3, 42, out_dir, ref_dir,
            ("exp5/gemma4_31b_c1a_centered6_row_shuffle.pt", "gemma4_31b_c1a_centered6_row_shuffle.pt"),
            device, None, dry, resume,
        )
    finally:
        del g31_rs
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Prepare Qwen-32B C1a & L4-B + white-box + sufficiency + L5-S5 extra seeds + disjoint Metric 3
    q32_pre = FrozenHFSlice.from_pretrained_selective(
        q32_src, start=q32_slice[0], end=q32_slice[1], compute_dtype=compute_dtype, mode="pretrained", device=device
    )
    try:
        m_q32_c1a, ck_q32_c1a, _ = _train_or_reuse_arm(
            "qwen_32b_c1a_centered6", phase, "qwen_32b", "c1a", q32_pre, "scalar_rms", q32_rms, None, None,
            4000, 64, 1e-3, 42, out_dir, ref_dir, ("exp5/qwen_32b_c1a_centered6.pt", "qwen_32b_c1a_centered6.pt"),
            device, None, dry, resume,
        )
        m_q32_l4b, _, _ = _train_or_reuse_arm(
            "qwen_32b_l4b_centered6", phase, "qwen_32b", "l4b", q32_pre, "scalar_rms", q32_rms, None, None,
            4500, 64, 1e-3, 42, out_dir, ref_dir, ("exp5/qwen_32b_l4b_centered6.pt", "qwen_32b_l4b_centered6.pt"),
            device, None, dry, resume,
        )
        assert m_q32_c1a is not None and m_q32_l4b is not None
        _run_whitebox_suite_for_model(
            "qwen_32b", phase, q32_pre, q32_probe,
            {"c1a": m_q32_c1a, "l4b": m_q32_l4b},
            {"c1a": _make_task_v6("c1a"), "l4b": _make_task_v6("l4b")},
            out_dir, device, dry, resume,
        )
        for s_ex in (43, 44):
            _train_or_reuse_arm(
                f"qwen_32b_l5_s5_centered6_s{s_ex}", phase, "qwen_32b", "l5_s5", q32_pre,
                "scalar_rms", q32_rms, None, None, 4500, 64, 1e-3, s_ex, out_dir, None, (),
                device, None, dry, resume, save_ckpt=False,
            )
        _run_disjoint_metric3("qwen_32b", phase, q32_pre, q32_rms, out_dir, device, dry, resume)
    finally:
        del q32_pre
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    q32_rs = FrozenHFSlice.from_pretrained_selective(
        q32_src, start=q32_slice[0], end=q32_slice[1], compute_dtype=compute_dtype, mode="row_shuffle", shuffle_seed=42, device=device
    )
    try:
        _, ck_q32_c1a_rs, _ = _train_or_reuse_arm(
            "qwen_32b_c1a_centered6_row_shuffle", phase, "qwen_32b", "c1a", q32_rs, "scalar_rms", q32_rms, None, None,
            4000, 64, 1e-3, 42, out_dir, ref_dir,
            ("exp5/qwen_32b_c1a_centered6_row_shuffle.pt", "qwen_32b_c1a_centered6_row_shuffle.pt"),
            device, None, dry, resume,
        )
    finally:
        del q32_rs
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Topologically Placed Bidirectional Stitching #2 (Gemma-4-31B <-> Qwen-32B on C1a)
    stitch2_path = out_dir / "stitch" / "topo_gemma31b_vs_qwen32b.json"
    if not (resume and stitch2_path.exists()):
        cal_l, te_l = (4, 8) if dry else (16, 64)
        n_c, n_t, s_bs = (6, 4, 4) if dry else (256, 256, 32)
        c1a_t = _make_task_v6("c1a")
        st2 = {
            "pretrained": evaluate_zero_shot_stitch_decoupled_v6(
                g31_src, g31_slice, ck_g31_c1a, "scalar_rms", g31_rms, int(g31_topo["split_local"]),
                q32_src, q32_slice, ck_q32_c1a, "scalar_rms", q32_rms, int(q32_topo["split_local"]),
                c1a_t, cal_l, te_l, device, compute_dtype,
                mode_a="pretrained", mode_b="pretrained", n_cal=n_c, n_test=n_t, batch_size=s_bs,
            ),
            "row_shuffle": evaluate_zero_shot_stitch_decoupled_v6(
                g31_src, g31_slice, ck_g31_c1a_rs, "scalar_rms", g31_rms, int(g31_topo["split_local"]),
                q32_src, q32_slice, ck_q32_c1a_rs, "scalar_rms", q32_rms, int(q32_topo["split_local"]),
                c1a_t, cal_l, te_l, device, compute_dtype,
                mode_a="row_shuffle", mode_b="row_shuffle", n_cal=n_c, n_test=n_t, batch_size=s_bs,
            ),
        }
        _atomic_write_json(
            stitch2_path,
            {
                "name": "topo_gemma31b_vs_qwen32b",
                "phase": phase,
                "topo_a": g31_topo,
                "topo_b": q32_topo,
                "tasks": {"c1a": st2},
            },
        )
    _maybe_evict_hf(g31_repo, "gemma4_31b", args.cleanup_hf_cache, dry)
    _maybe_evict_hf(q32_repo, "qwen_32b", args.cleanup_hf_cache, dry)


# ---------------------------------------------------------------------------
# Phase 2: 6b_emergence
# ---------------------------------------------------------------------------

def _run_phase_6b(
    args: argparse.Namespace,
    out_dir: Path,
    ref_dir: Path | None,
    device: torch.device,
    compute_dtype: torch.dtype,
    meta: dict[str, Any],
    source_cache: dict[str, tuple[str | Path, Any]],
    tmp_dir: Path | None,
) -> None:
    phase = "6b_emergence"
    dry = bool(args.dryrun_synthetic)
    resume = bool(args.resume)
    em_dir = out_dir / "emergence"

    # ---- 1. Pythia-{410m, 1.4b, 6.9b}-deduped (mature step143000 first -> lock 6L slice) ----
    pythia_steps = PYTHIA_STEPS_DRY if dry else PYTHIA_STEPS_FULL
    for m_idx, (ptag, prepo) in enumerate(PYTHIA_MODELS):
        locked_slice: tuple[int, int] | None = None
        for s_idx, step_rev in enumerate(pythia_steps):
            em_path = em_dir / f"{ptag}_{step_rev}.json"
            if resume and em_path.exists() and locked_slice is not None:
                continue

            src, tok = _resolve_model_source(
                ptag, prepo, "gpt_neox", 6200 + m_idx * 20 + s_idx, dry, tmp_dir, source_cache,
                revision=None if dry else step_rev, n_layers_dry=8,
            )
            rev_arg = None if dry else step_rev

            use_hf_loader = _needs_hf_model_loader(src, arch="gpt_neox")
            hf_mem: nn.Module | None = None
            if use_hf_loader:
                hf_mem = AutoModelForCausalLM.from_pretrained(
                    src, revision=rev_arg, dtype=compute_dtype, low_cpu_mem_usage=True
                ).eval()

            try:
                if locked_slice is None:
                    cfg_obj = AutoConfig.from_pretrained(src, revision=rev_arg)
                    n_tot = int(cfg_obj.num_hidden_layers)
                    if hf_mem is not None:
                        p_path = out_dir / "probes" / f"{ptag}_{step_rev}_full_english_probe.json"
                        if resume and p_path.exists():
                            full_probe = json.loads(p_path.read_text())
                        else:
                            hf_mem = hf_mem.to(device)
                            full_probe = probe_english_heads(
                                hf_mem, tok, list(range(n_tot)), device=device,
                                n_passages=4 if dry else 64, repeat_len=8 if dry else 50,
                            )
                            hf_mem = hf_mem.to("cpu")
                            if device.type == "cuda":
                                torch.cuda.empty_cache()
                            _atomic_write_json(p_path, full_probe)
                    else:
                        full_probe = _load_or_probe_english(
                            f"{ptag}_{step_rev}_full", src, tok, list(range(n_tot)),
                            out_dir / "probes", None, (), device, compute_dtype, dry, resume, revision=rev_arg,
                        )
                    sel = select_circuit_slice(
                        full_probe, slice_len=4 if dry else 6, max_frac=0.90,
                        post_margin=1 if dry else 2, pre_margin=1,
                    )
                    locked_slice = (int(sel["start"]), int(sel["end"]))
                    meta[f"{ptag}_locked_slice"] = list(locked_slice)
                    slice_probe = full_probe
                else:
                    if hf_mem is not None:
                        p_path = out_dir / "probes" / f"{ptag}_{step_rev}_english_probe.json"
                        if resume and p_path.exists():
                            slice_probe = json.loads(p_path.read_text())
                        else:
                            hf_mem = hf_mem.to(device)
                            slice_probe = probe_english_heads(
                                hf_mem, tok, list(range(locked_slice[0], locked_slice[1] + 1)), device=device,
                                n_passages=4 if dry else 64, repeat_len=8 if dry else 50,
                            )
                            hf_mem = hf_mem.to("cpu")
                            if device.type == "cuda":
                                torch.cuda.empty_cache()
                            _atomic_write_json(p_path, slice_probe)
                    else:
                        slice_probe = _load_or_probe_english(
                            f"{ptag}_{step_rev}", src, tok, list(range(locked_slice[0], locked_slice[1] + 1)),
                            out_dir / "probes", None, (), device, compute_dtype, dry, resume, revision=rev_arg,
                        )

                if resume and em_path.exists():
                    continue

                if hf_mem is not None:
                    parity_diff = 0.0
                    cal_texts = CALIBRATION_TEXTS[:4] if dry else CALIBRATION_TEXTS
                    id_list = [
                        tok(t, return_tensors="pt", truncation=True, max_length=256)["input_ids"]
                        for t in cal_texts
                    ]
                    hf_mem = hf_mem.to(device)
                    mu, sd_t = calibrate_layer_stats(hf_mem, id_list, locked_slice[0], device=device, skip_bos=True)
                    hf_mem = hf_mem.to("cpu")
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                    std_med = float(sd_t.median().item())
                    cal_stat = {
                        "std_mean": float(sd_t.mean().item()),
                        "std_median": std_med,
                        "std_max": float(sd_t.max().item()),
                        "r_out": float(sd_t.max().item() / max(std_med, 1e-8)),
                    }
                    rms = std_med
                    bb = FrozenHFSlice.from_hf_model(
                        hf_mem, start=locked_slice[0], end=locked_slice[1], compute_dtype=compute_dtype, mode="pretrained"
                    ).to(device)
                else:
                    parity_diff = verify_slice_parity_real_weights(
                        src, [locked_slice[0], locked_slice[0] + 1], device=device, compute_dtype=compute_dtype, revision=rev_arg
                    )
                    _, _, cal_stat = _calibrate_slice(src, tok, locked_slice[0], device, compute_dtype, dry, revision=rev_arg)
                    rms = float(cal_stat["std_median"])
                    bb = FrozenHFSlice.from_pretrained_selective(
                        src, start=locked_slice[0], end=locked_slice[1], compute_dtype=compute_dtype,
                        mode="pretrained", device=device, revision=rev_arg,
                    )
            finally:
                if hf_mem is not None:
                    del hf_mem
                    gc.collect()
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
            arms_summary: dict[str, Any] = {}
            try:
                for tk in ("1a", "c1a", "l4b", "l5_s5"):
                    seeds = (42, 43) if (tk in ("c1a", "l4b") and step_rev in PYTHIA_MULTI_SEED_STEPS) else (42,)
                    for sd in seeds:
                        aname = f"{ptag}_{step_rev}_{tk}_s{sd}"
                        _, _, ares = _train_or_reuse_arm(
                            aname, phase, ptag, tk, bb, "scalar_rms", rms, None, None,
                            3000, 64, 1e-3, sd, out_dir, None, (), device, None, dry, resume, save_ckpt=False,
                            extra_meta={"revision": step_rev},
                        )
                        arms_summary[f"{tk}_s{sd}"] = ares.get("final_eval", {})
            finally:
                del bb
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            _atomic_write_json(
                em_path,
                {
                    "phase": phase,
                    "model_tag": ptag,
                    "repo_id": prepo,
                    "revision": step_rev,
                    "slice_indices": list(range(locked_slice[0], locked_slice[1] + 1)),
                    "parity_max_abs_diff": float(parity_diff),
                    "calib_stats": cal_stat,
                    "arms": arms_summary,
                },
            )
            _maybe_evict_hf(prepo, f"{ptag}_{step_rev}", args.cleanup_hf_cache, dry)

    # ---- 2. OLMo-2-1124-7B (0B -> 3.9T) + Temporal Stitching into fixed Qwen2.5-7B ----
    qwen7_repo = "Qwen/Qwen2.5-7B"
    qwen7_slice = (1, 4) if dry else (10, 15)
    qwen7_src, qwen7_tok = _resolve_model_source("qwen_7b_6b", qwen7_repo, "qwen2", 6290, dry, tmp_dir, source_cache)
    qwen7_probe = _load_or_probe_english(
        "qwen_7b", qwen7_src, qwen7_tok, list(range(qwen7_slice[0], qwen7_slice[1] + 1)),
        out_dir / "probes", ref_dir,
        ("exp4/qwen_7b_english_probe.json", "exp2/qwen_english_probe.json", "qwen_english_probe.json"),
        device, compute_dtype, dry, resume,
    )
    qwen7_topo = find_topological_split(qwen7_probe, list(range(qwen7_slice[0], qwen7_slice[1] + 1)))
    _, _, q7_cal = _calibrate_slice(qwen7_src, qwen7_tok, qwen7_slice[0], device, compute_dtype, dry)
    q7_rms = float(q7_cal["std_median"])
    q7_bb = FrozenHFSlice.from_pretrained_selective(
        qwen7_src, start=qwen7_slice[0], end=qwen7_slice[1], compute_dtype=compute_dtype, mode="pretrained", device=device
    )
    try:
        _, ck_q7_c1a, _ = _train_or_reuse_arm(
            "c1a_qwen_mid", phase, "qwen_7b", "c1a", q7_bb, "none", q7_rms, None, None,
            4000, 64, 1e-3, 42, out_dir, ref_dir, ("exp3/c1a_qwen_mid.pt", "c1a_qwen_mid.pt"),
            device, None, dry, resume, save_ckpt=True,
        )
    finally:
        del q7_bb
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    olmo_revs = OLMO2_REVISIONS_DRY if dry else OLMO2_REVISIONS_FULL
    final_rev = olmo_revs[0]
    olmo_locked_slice: tuple[int, int] | None = None
    olmo_topo: dict[str, Any] | None = None
    temporal_stitch_path = em_dir / "olmo2_temporal_stitch_to_qwen7b.json"
    temporal_stitches: dict[str, Any] = (
        json.loads(temporal_stitch_path.read_text(encoding="utf-8")).get("checkpoints", {})
        if (resume and temporal_stitch_path.exists())
        else {}
    )
    final_src_ref: str | Path | None = None

    for r_idx, rev in enumerate(olmo_revs):
        is_randinit = rev == "step0_randinit"
        em_path = em_dir / f"olmo2_{rev}.json"
        actual_rev = final_rev if is_randinit else rev
        rev_arg = None if dry else actual_rev

        if is_randinit and final_src_ref is not None:
            src, tok = final_src_ref, None
        else:
            src, tok = _resolve_model_source(
                "olmo2_7b", OLMO2_REPO, "olmo2", 6300 + r_idx, dry, tmp_dir, source_cache,
                load_tokenizer=not is_randinit, revision=rev_arg, n_layers_dry=8,
            )
            if r_idx == 0:
                final_src_ref = src

        if olmo_locked_slice is None:
            cfg_obj = AutoConfig.from_pretrained(src, revision=rev_arg)
            n_tot = int(cfg_obj.num_hidden_layers)
            full_probe = _load_or_probe_english(
                f"olmo2_{rev}_full", src, tok, list(range(n_tot)),
                out_dir / "probes", None, (), device, compute_dtype, dry, resume, revision=rev_arg,
            )
            sel = select_circuit_slice(
                full_probe, slice_len=4 if dry else 6, max_frac=0.90,
                post_margin=1 if dry else 2, pre_margin=1,
            )
            olmo_locked_slice = (int(sel["start"]), int(sel["end"]))
            olmo_topo = find_topological_split(full_probe, list(range(olmo_locked_slice[0], olmo_locked_slice[1] + 1)))
            meta["olmo2_locked_slice"] = list(olmo_locked_slice)
            meta["olmo2_topo"] = olmo_topo
        elif not is_randinit:
            _load_or_probe_english(
                f"olmo2_{rev}", src, tok, list(range(olmo_locked_slice[0], olmo_locked_slice[1] + 1)),
                out_dir / "probes", None, (), device, compute_dtype, dry, resume, revision=rev_arg,
            )

        assert olmo_locked_slice is not None and olmo_topo is not None
        if resume and em_path.exists() and rev in temporal_stitches:
            continue

        if is_randinit:
            rms = 1.0
            cal_stat: dict[str, Any] = {"mode": "random_init", "std_median": 1.0}
            bb_mode = "random_init"
        else:
            _, _, cal_stat = _calibrate_slice(src, tok, olmo_locked_slice[0], device, compute_dtype, dry, revision=rev_arg)
            rms = float(cal_stat["std_median"])
            bb_mode = "pretrained"

        bb = FrozenHFSlice.from_pretrained_selective(
            src, start=olmo_locked_slice[0], end=olmo_locked_slice[1], compute_dtype=compute_dtype,
            mode=bb_mode, shuffle_seed=42, device=device, revision=rev_arg,
        )
        arms_summary: dict[str, Any] = {}
        ck_olmo_c1a: Path | None = None
        try:
            for tk in ("1a", "c1a", "l4b", "l5_s5"):
                aname = f"olmo2_{rev}_{tk}"
                _, ck_p, ares = _train_or_reuse_arm(
                    aname, phase, "olmo2_7b", tk, bb, "scalar_rms", rms, None, None,
                    3000, 64, 1e-3, 42, out_dir, None, (), device, None, dry, resume,
                    save_ckpt=(tk == "c1a"), extra_meta={"revision": rev},
                )
                arms_summary[tk] = ares.get("final_eval", {})
                if tk == "c1a":
                    ck_olmo_c1a = ck_p
        finally:
            del bb
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        assert ck_olmo_c1a is not None
        cal_l, te_l = (4, 8) if dry else (16, 64)
        n_c, n_t, s_bs = (6, 4, 4) if dry else (256, 256, 32)
        st_res = evaluate_zero_shot_stitch_decoupled_v6(
            src, olmo_locked_slice, ck_olmo_c1a, "scalar_rms", rms, int(olmo_topo["split_local"]),
            qwen7_src, qwen7_slice, ck_q7_c1a, "none", q7_rms, int(qwen7_topo["split_local"]),
            _make_task_v6("c1a"), cal_l, te_l, device, compute_dtype,
            mode_a=bb_mode, mode_b="pretrained", revision_a=rev_arg, revision_b=None,
            n_cal=n_c, n_test=n_t, batch_size=s_bs,
        )
        temporal_stitches[rev] = st_res
        _atomic_write_json(
            temporal_stitch_path,
            {
                "name": "olmo2_temporal_stitch_to_qwen7b",
                "phase": phase,
                "olmo2_slice": list(olmo_locked_slice),
                "olmo2_topo": olmo_topo,
                "qwen7b_slice": list(qwen7_slice),
                "qwen7b_topo": qwen7_topo,
                "checkpoints": temporal_stitches,
            },
        )
        _atomic_write_json(
            em_path,
            {
                "phase": phase,
                "model_tag": "olmo2_7b",
                "revision": rev,
                "slice_indices": list(range(olmo_locked_slice[0], olmo_locked_slice[1] + 1)),
                "calib_stats": cal_stat,
                "arms": arms_summary,
                "stitch_to_qwen7b_summary": {
                    "intact_olmo2": st_res["intact_a"],
                    "intact_qwen7b": st_res["intact_b"],
                    "olmo2_to_qwen7b": st_res["a_to_b"]["stitched_metric"],
                    "qwen7b_to_olmo2": st_res["b_to_a"]["stitched_metric"],
                },
            },
        )
        # Keep final revision cached until step0_randinit finishes (step0_randinit is right after final!)
        if not (r_idx == 0 and len(olmo_revs) > 1 and olmo_revs[1] == "step0_randinit"):
            _maybe_evict_hf(OLMO2_REPO, f"olmo2_{rev}", args.cleanup_hf_cache, dry)

    _maybe_evict_hf(qwen7_repo, "qwen_7b_6b", args.cleanup_hf_cache, dry)


# ---------------------------------------------------------------------------
# Phase 3: 6c_universality
# ---------------------------------------------------------------------------

def _run_phase_6c(
    args: argparse.Namespace,
    out_dir: Path,
    ref_dir: Path | None,
    device: torch.device,
    compute_dtype: torch.dtype,
    meta: dict[str, Any],
    source_cache: dict[str, tuple[str | Path, Any]],
    tmp_dir: Path | None,
) -> None:
    phase = "6c_universality"
    dry = bool(args.dryrun_synthetic)
    resume = bool(args.resume)
    base_dir = out_dir / "baselines"

    # ---- Analytical Baselines (bidir_masked + c2 + l5_s5) ----
    bidir_base_path = base_dir / "bidir_masked.json"
    if not (resume and bidir_base_path.exists()):
        lens = (8, 16) if dry else (8, 16, 32, 64)
        n_s = 8 if dry else 512
        _atomic_write_json(
            bidir_base_path,
            {
                "bidir_c1a": eval_bidir_masked_baselines(_make_task_v6("bidir_c1a"), lens, n_s, batch_size=4 if dry else 64),
                "bidir_l4b": eval_bidir_masked_baselines(_make_task_v6("bidir_l4b"), lens, n_s, batch_size=4 if dry else 64),
            },
        )
    c2_base_path = base_dir / "c2_haar_lds.json"
    if not (resume and c2_base_path.exists()):
        _atomic_write_json(
            c2_base_path,
            eval_c2_analytical_baselines(_make_task_v6("c2"), (8, 16) if dry else (8, 16, 32, 64), 8 if dry else 512, batch_size=4 if dry else 64),
        )
    s5_base_path = base_dir / "l5_s5.json"
    if not (resume and s5_base_path.exists()):
        _atomic_write_json(
            s5_base_path,
            eval_s5_analytical_baselines(_make_task_v6("l5_s5"), (4, 8) if dry else (4, 8, 12, 16, 24, 32, 64), 8 if dry else 512, batch_size=4 if dry else 64),
        )

    univ_records: dict[str, Any] = {}
    cal_l, te_l = (4, 8) if dry else (16, 64)
    n_c, n_t, s_bs = (6, 4, 4) if dry else (256, 256, 32)

    def _run_causal_model(
        tag: str, repo_id: str, arch: str, slice_bounds: tuple[int, int], seed_base: int,
        calibrate_on_text: bool, also_bidir_ref: bool = False, extra_slices: Sequence[tuple[str, tuple[int, int]]] = (),
    ) -> dict[str, Any]:
        src, tok = _resolve_model_source(
            tag, repo_id, arch, seed_base, dry, tmp_dir, source_cache,
            load_tokenizer=calibrate_on_text, n_layers_dry=8 if extra_slices else 6,
        )
        if arch != "gpt2" and not _needs_hf_model_loader(src, arch=arch):
            parity_diff = verify_slice_parity_real_weights(
                src, [slice_bounds[0], slice_bounds[0] + 1], device=device, compute_dtype=compute_dtype
            )
        else:
            parity_diff = 0.0
        if calibrate_on_text and tok is not None and not _needs_hf_model_loader(src, arch=arch):
            _, _, cal_stat = _calibrate_slice(src, tok, slice_bounds[0], device, compute_dtype, dry)
            rms = float(cal_stat["std_median"])
        else:
            cal_stat = {"std_median": 1.0, "mode": "unit_rms_non_text"}
            rms = 1.0

        is_mamba = (arch == "falcon_mamba")
        c_bs = 32 if (is_mamba and not dry) else 64
        c_steps = 3000 if is_mamba else 4000
        c_ckpt = bool(is_mamba and not dry)

        ckpts: dict[str, Path] = {}
        arms_out: dict[str, Any] = {}
        bb_pre = _load_slice_v6(
            src, start=slice_bounds[0], end=slice_bounds[1], compute_dtype=compute_dtype,
            mode="pretrained", grad_checkpointing=c_ckpt, device=device, arch=arch,
        )
        try:
            tasks_list = ["1a", "c1a", "l4b", "c2", "l5_s5"] + (["bidir_c1a", "bidir_l4b"] if also_bidir_ref else [])
            for tk in tasks_list:
                save_ck = tk in ("c1a", "c2", "bidir_c1a")
                _, ck_p, ares = _train_or_reuse_arm(
                    f"univ_{tag}_{tk}", phase, tag, tk, bb_pre, "scalar_rms", rms, None, None,
                    c_steps, c_bs, 1e-3, 42, out_dir, None, (), device, None, dry, resume, save_ckpt=save_ck,
                )
                arms_out[tk] = ares.get("final_eval", {})
                if save_ck:
                    ckpts[tk] = ck_p
        finally:
            del bb_pre
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        bb_rs = _load_slice_v6(
            src, start=slice_bounds[0], end=slice_bounds[1], compute_dtype=compute_dtype,
            mode="row_shuffle", shuffle_seed=42, grad_checkpointing=c_ckpt, device=device, arch=arch,
        )
        try:
            for tk in ("c1a", "l4b", "c2"):
                _, _, ares = _train_or_reuse_arm(
                    f"univ_{tag}_{tk}_rs", phase, tag, tk, bb_rs, "scalar_rms", rms, None, None,
                    c_steps, c_bs, 1e-3, 42, out_dir, None, (), device, None, dry, resume, save_ckpt=False,
                )
                arms_out[f"{tk}_rs"] = ares.get("final_eval", {})
        finally:
            del bb_rs
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        # Optional deeper slice (e.g. Falcon-Mamba 12L L24-35)
        for ex_label, ex_bounds in extra_slices:
            bb_ex = _load_slice_v6(
                src, start=ex_bounds[0], end=ex_bounds[1], compute_dtype=compute_dtype,
                mode="pretrained", grad_checkpointing=not dry, device=device, arch=arch,
            )
            try:
                ex_tasks = ("c1a", "c2") if is_mamba else ("c1a", "l4b", "c2", "l5_s5")
                ex_steps = 2500 if is_mamba else 4000
                for tk in ex_tasks:
                    _, _, ares = _train_or_reuse_arm(
                        f"univ_{tag}_{ex_label}_{tk}", phase, tag, tk, bb_ex, "scalar_rms", rms, None, None,
                        ex_steps, c_bs, 1e-3, 42, out_dir, None, (), device, None, dry, resume, save_ckpt=False,
                    )
                    arms_out[f"{ex_label}_{tk}"] = ares.get("final_eval", {})
            finally:
                del bb_ex
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

        rec = {
            "src": src,
            "repo_id": repo_id,
            "arch": arch,
            "slice_bounds": slice_bounds,
            "rms": rms,
            "parity_max_abs_diff": float(parity_diff),
            "calib_stats": cal_stat,
            "ckpts": ckpts,
            "arms": arms_out,
        }
        univ_records[tag] = {k: v for k, v in rec.items() if k not in ("src", "ckpts")}
        return rec

    # 1. Fixed Text AR Anchor: Qwen2.5-7B (L10-15)
    qwen_anchor = _run_causal_model(
        "qwen_text_7b", "Qwen/Qwen2.5-7B", "qwen2", (1, 4) if dry else (10, 15), 6401,
        calibrate_on_text=True, also_bidir_ref=True,
    )
    q_split = max(1, (qwen_anchor["slice_bounds"][1] - qwen_anchor["slice_bounds"][0] + 1) // 2)

    def _stitch_into_qwen(
        out_name: str, rec_a: dict[str, Any], task_kind: str, is_bidir_a: bool = False
    ) -> None:
        st_path = out_dir / "stitch" / f"{out_name}.json"
        if resume and st_path.exists():
            return
        sp_a = max(1, (rec_a["slice_bounds"][1] - rec_a["slice_bounds"][0] + 1) // 2)
        res = evaluate_zero_shot_stitch_decoupled_v6(
            rec_a["src"], rec_a["slice_bounds"], rec_a["ckpts"][task_kind], "scalar_rms", rec_a["rms"], sp_a,
            qwen_anchor["src"], qwen_anchor["slice_bounds"], qwen_anchor["ckpts"][task_kind], "scalar_rms", qwen_anchor["rms"], q_split,
            _make_task_v6(task_kind), cal_l, te_l, device, compute_dtype,
            is_bidirectional_a=is_bidir_a, is_bidirectional_b=False,
            n_cal=n_c, n_test=n_t, batch_size=s_bs,
        )
        _atomic_write_json(st_path, {"name": out_name, "phase": phase, "task_kind": task_kind, **res})

    # 2. Code AR: Qwen2.5-Coder-7B (L10-15) + stitch
    coder_rec = _run_causal_model(
        "qwen_coder_7b", "Qwen/Qwen2.5-Coder-7B", "qwen2", (1, 4) if dry else (10, 15), 6402, calibrate_on_text=True
    )
    _stitch_into_qwen("univ_coder_vs_text", coder_rec, "c1a")
    _maybe_evict_hf("Qwen/Qwen2.5-Coder-7B", "qwen_coder_7b", args.cleanup_hf_cache, dry)

    # 3. Protein AR: ProtGPT2 (L14-19) + stitch
    prot_rec = _run_causal_model(
        "protgpt2", "nferruz/ProtGPT2", "gpt2", (1, 4) if dry else (14, 19), 6403, calibrate_on_text=False
    )
    _stitch_into_qwen("univ_protgpt2_vs_text", prot_rec, "c1a")
    _maybe_evict_hf("nferruz/ProtGPT2", "protgpt2", args.cleanup_hf_cache, dry)

    # 4. Pure SSM: Falcon-Mamba-7B (6L L26-31 AND 12L L24-35) + stitch on BOTH C1a & C2
    mamba_rec = _run_causal_model(
        "falcon_mamba_7b", "tiiuae/falcon-mamba-7b", "falcon_mamba", (1, 4) if dry else (26, 31), 6404,
        calibrate_on_text=True, extra_slices=(("12L", (1, 6) if dry else (24, 35)),),
    )
    mamba_st_path = out_dir / "stitch" / "univ_mamba_vs_text.json"
    if not (resume and mamba_st_path.exists()):
        sp_m = max(1, (mamba_rec["slice_bounds"][1] - mamba_rec["slice_bounds"][0] + 1) // 2)
        mamba_tasks = {}
        for tk in ("c1a", "c2"):
            mamba_tasks[tk] = evaluate_zero_shot_stitch_decoupled_v6(
                mamba_rec["src"], mamba_rec["slice_bounds"], mamba_rec["ckpts"][tk], "scalar_rms", mamba_rec["rms"], sp_m,
                qwen_anchor["src"], qwen_anchor["slice_bounds"], qwen_anchor["ckpts"][tk], "scalar_rms", qwen_anchor["rms"], q_split,
                _make_task_v6(tk), cal_l, te_l, device, compute_dtype, n_cal=n_c, n_test=n_t, batch_size=s_bs,
            )
        _atomic_write_json(mamba_st_path, {"name": "univ_mamba_vs_text", "phase": phase, "tasks": mamba_tasks})
    _maybe_evict_hf("tiiuae/falcon-mamba-7b", "falcon_mamba_7b", args.cleanup_hf_cache, dry)

    # 5. Bidirectional Encoders: ESM-2 (causal + bidir), ModernBERT (bidir), DINOv2 (bidir)
    # 5a. ESM-2-3B
    esm_repo = "facebook/esm2_t36_3B_UR50D"
    esm_bounds = (1, 4) if dry else (14, 19)
    esm_src, _ = _resolve_model_source("esm2_3b", esm_repo, "esm", 6405, dry, tmp_dir, source_cache, load_tokenizer=False)
    esm_arms: dict[str, Any] = {}
    esm_ckpts: dict[str, Path] = {}
    for is_bidir, mode_tag, tk_list in (
        (False, "causal", ("c1a", "l4b")),
        (True, "bidir", ("bidir_c1a", "bidir_l4b")),
    ):
        bb_pre = _load_slice_v6(
            esm_src, start=esm_bounds[0], end=esm_bounds[1], compute_dtype=compute_dtype,
            mode="pretrained", device=device, is_bidirectional=is_bidir, arch="esm",
        )
        try:
            for tk in tk_list:
                save_ck = (not is_bidir and tk == "c1a")
                _, ck_p, ares = _train_or_reuse_arm(
                    f"univ_esm2_3b_{mode_tag}_{tk}", phase, "esm2_3b", tk, bb_pre, "scalar_rms", 1.0, None, None,
                    4000, 64, 1e-3, 42, out_dir, None, (), device, None, dry, resume, save_ckpt=save_ck,
                )
                esm_arms[f"{mode_tag}_{tk}"] = ares.get("final_eval", {})
                if save_ck:
                    esm_ckpts[tk] = ck_p
        finally:
            del bb_pre
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        bb_rs = _load_slice_v6(
            esm_src, start=esm_bounds[0], end=esm_bounds[1], compute_dtype=compute_dtype,
            mode="row_shuffle", shuffle_seed=42, device=device, is_bidirectional=is_bidir, arch="esm",
        )
        try:
            for tk in tk_list:
                _, _, ares = _train_or_reuse_arm(
                    f"univ_esm2_3b_{mode_tag}_{tk}_rs", phase, "esm2_3b", tk, bb_rs, "scalar_rms", 1.0, None, None,
                    4000, 64, 1e-3, 42, out_dir, None, (), device, None, dry, resume, save_ckpt=False,
                )
                esm_arms[f"{mode_tag}_{tk}_rs"] = ares.get("final_eval", {})
        finally:
            del bb_rs
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    _stitch_into_qwen(
        "univ_esm2_causal_vs_text",
        {"src": esm_src, "slice_bounds": esm_bounds, "rms": 1.0, "ckpts": esm_ckpts},
        "c1a",
        is_bidir_a=False,
    )
    univ_records["esm2_3b"] = {"repo_id": esm_repo, "arch": "esm", "slice_bounds": esm_bounds, "arms": esm_arms}
    _maybe_evict_hf(esm_repo, "esm2_3b", args.cleanup_hf_cache, dry)

    # 5b. ModernBERT-large & DINOv2-giant (bidirectional)
    for btag, brepo, barch, bbounds, bseed, do_stitch in (
        ("modernbert", "answerdotai/ModernBERT-large", "modernbert", (1, 4) if dry else (11, 16), 6406, False),
        ("dinov2_giant", "facebook/dinov2-giant", "dinov2", (1, 4) if dry else (16, 21), 6407, True),
    ):
        bsrc, _ = _resolve_model_source(btag, brepo, barch, bseed, dry, tmp_dir, source_cache, load_tokenizer=False)
        barms: dict[str, Any] = {}
        bckpts: dict[str, Path] = {}
        bb_pre = _load_slice_v6(
            bsrc, start=bbounds[0], end=bbounds[1], compute_dtype=compute_dtype,
            mode="pretrained", device=device, is_bidirectional=True, arch=barch,
        )
        try:
            for tk in ("bidir_c1a", "bidir_l4b"):
                save_ck = do_stitch and tk == "bidir_c1a"
                _, ck_p, ares = _train_or_reuse_arm(
                    f"univ_{btag}_{tk}", phase, btag, tk, bb_pre, "scalar_rms", 1.0, None, None,
                    4000, 64, 1e-3, 42, out_dir, None, (), device, None, dry, resume, save_ckpt=save_ck,
                )
                barms[tk] = ares.get("final_eval", {})
                if save_ck:
                    bckpts[tk] = ck_p
        finally:
            del bb_pre
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        bb_rs = _load_slice_v6(
            bsrc, start=bbounds[0], end=bbounds[1], compute_dtype=compute_dtype,
            mode="row_shuffle", shuffle_seed=42, device=device, is_bidirectional=True, arch=barch,
        )
        try:
            for tk in ("bidir_c1a", "bidir_l4b"):
                _, _, ares = _train_or_reuse_arm(
                    f"univ_{btag}_{tk}_rs", phase, btag, tk, bb_rs, "scalar_rms", 1.0, None, None,
                    4000, 64, 1e-3, 42, out_dir, None, (), device, None, dry, resume, save_ckpt=False,
                )
                barms[f"{tk}_rs"] = ares.get("final_eval", {})
        finally:
            del bb_rs
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        if do_stitch:
            _stitch_into_qwen(
                "univ_dinov2_vs_text",
                {"src": bsrc, "slice_bounds": bbounds, "rms": 1.0, "ckpts": bckpts},
                "bidir_c1a",
                is_bidir_a=True,
            )
        univ_records[btag] = {"repo_id": brepo, "arch": barch, "slice_bounds": bbounds, "arms": barms}
        _maybe_evict_hf(brepo, btag, args.cleanup_hf_cache, dry)

    _atomic_write_json(out_dir / "universality" / "summary_6c.json", {"phase": phase, "models": univ_records})
    _maybe_evict_hf("Qwen/Qwen2.5-7B", "qwen_text_7b", args.cleanup_hf_cache, dry)


# ---------------------------------------------------------------------------
# Summary Builder & Main Orchestrator
# ---------------------------------------------------------------------------

def _rebuild_summary(out_dir: Path, meta: dict[str, Any]) -> dict[str, Any]:
    def _stems(sub: str) -> list[str]:
        d = out_dir / sub
        return [p.stem for p in sorted(d.glob("*.json"))] if d.exists() else []

    arms_summary: dict[str, Any] = {}
    arms_dir = out_dir / "arms"
    if arms_dir.exists():
        for p in sorted(arms_dir.glob("*.json")):
            d = json.loads(p.read_text(encoding="utf-8"))
            arms_summary[p.stem] = {
                k: d.get(k)
                for k in ("phase", "model_tag", "task_kind", "stats_kind", "backbone_mode", "seed", "final_eval")
            }

    summary = {
        "meta": meta,
        "completed_arms_count": len(arms_summary),
        "completed_arms": list(arms_summary.keys()),
        "whitebox": _stems("whitebox"),
        "stitch": _stems("stitch"),
        "emergence": _stems("emergence"),
        "universality": _stems("universality"),
        "probes": _stems("probes"),
        "baselines": _stems("baselines"),
        "arms": arms_summary,
    }
    _atomic_write_json(out_dir / "summary.json", summary)
    return summary


def run_exp6(args: argparse.Namespace) -> dict[str, Any]:
    phases = [p.strip().lower() for p in args.phases.split(",") if p.strip()]
    if not phases or set(phases) - set(ALL_PHASES):
        raise ValueError(f"Invalid --phases {args.phases!r}; expected subset of {','.join(ALL_PHASES)}")

    compute_dtype = DTYPE_MAP[args.dtype]
    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    ref_dir = Path(args.ref_dir) if args.ref_dir else None

    for sub in ("arms", "whitebox", "stitch", "emergence", "universality", "probes", "baselines", "ckpts"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    s_path = out_dir / "summary.json"
    existing_meta = json.loads(s_path.read_text(encoding="utf-8")).get("meta", {}) if s_path.exists() else {}
    meta: dict[str, Any] = {
        **existing_meta,
        "dryrun_synthetic": bool(args.dryrun_synthetic),
        "device": args.device,
        "dtype": args.dtype,
        "ref_dir": str(ref_dir) if ref_dir else None,
        "phases_requested": list(dict.fromkeys([*existing_meta.get("phases_requested", []), *phases])),
    }

    tabular = _load_tabular_bundle(dry=args.dryrun_synthetic) if "6a_mechanism_solidify" in phases else None
    t_all = time.time()

    for phase in phases:
        tmp_ctx = tempfile.TemporaryDirectory(prefix=f"exp6_{phase}_") if args.dryrun_synthetic else None
        tmp_dir = Path(tmp_ctx.name) if tmp_ctx is not None else None
        source_cache: dict[str, tuple[str | Path, Any]] = {}
        try:
            if phase == "6a_mechanism_solidify":
                assert tabular is not None
                _run_phase_6a(args, out_dir, ref_dir, device, compute_dtype, tabular, meta, source_cache, tmp_dir)
            elif phase == "6b_emergence":
                _run_phase_6b(args, out_dir, ref_dir, device, compute_dtype, meta, source_cache, tmp_dir)
            elif phase == "6c_universality":
                _run_phase_6c(args, out_dir, ref_dir, device, compute_dtype, meta, source_cache, tmp_dir)
            _rebuild_summary(out_dir, meta)
        finally:
            source_cache.clear()
            if tmp_ctx is not None:
                tmp_ctx.cleanup()
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    summary = _rebuild_summary(out_dir, meta)
    print(f"\n[Exp6] Done in {time.time() - t_all:.1f}s -> {out_dir / 'summary.json'}", flush=True)
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Borrowed Geometry Experiment 6 runner (Genesis, Mechanism, Universality, & Solidification)"
    )
    p.add_argument("--phases", type=str, default=",".join(ALL_PHASES))
    p.add_argument("--out-dir", type=str, default="studies/borrowed_geometry/results/exp6")
    p.add_argument(
        "--ref-dir",
        type=str,
        default=None,
        help="Optional directory with pre-pulled archived Exp 2/3/4/5 checkpoints & probes",
    )
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype", type=str, default="bfloat16", choices=list(DTYPE_MAP))
    p.add_argument("--resume", action="store_true")
    p.add_argument("--cleanup-hf-cache", action="store_true")
    p.add_argument("--dryrun-synthetic", action="store_true")
    return p.parse_args(argv)


if __name__ == "__main__":
    run_exp6(parse_args())
