"""Phase 4: High-Power Causal Counterfactual Suite (Laws 1, 3, and 5).

Implements three causal modes under one unified CLI:
  1. `pythia_replay` (Tier 1A): High-power continued-pretraining counterfactual on
     `EleutherAI/pythia-160m` resumed from `step2000` (1.4% pretraining) for 2,000 steps
     (native lr=3e-4, 100-step warmup + cosine decay) across 4 arms:
       - arm1_control
       - arm2_remove_A (<= 1.5% stream, input replaced + loss masked -100)
       - arm3_remove_matched_ctrl (frequency-matched disjoint T_ctrl within +/-1%)
       - arm4_freeze_target (zero gradients + weight lock on target neurons' w_in, w_out)
     Evaluates hard pre-registered gates:
       - no_collapse_gate: val_loss(arm2) - val_loss(arm1) <= 0.10
       - arm1_growth_gate: AUROC_B(arm1) - AUROC_B(step2000) >= 0.15
       - manipulation_gate: AUROC_A(arm2) - AUROC_A(arm1) <= -0.15
     Saves `p4_pythia_replay.json`.

  2. `synthetic_4layer` (Tier 1B): Fast 4-layer transformer (d_model=128, n_heads=4,
     d_mlp=512) trained on a hierarchical Zipfian + latent-topic Markov grammar with
     exact closed-form Bayes-optimal cross-entropy H* until val_loss - H* < 0.05 nats
     (max 1,500 steps) across 3 cells (n=3 seeds/cell):
       - pre_ln__gelu
       - post_norm__swiglu
       - post_norm__swiglu_frozen_gate (Law 1 killer falsification: W_gate frozen at init)
     Runs (a) Law 1 F1_trained / F1_init & t_ignite comparison and (b) Law 3 ancestor-
     excision counterfactual on converged pre_ln__gelu and post_norm__swiglu with hard
     Manipulation Gate delta_AUROC_A <= -0.20.
     Saves `p4_synthetic_4layer.json`.

  3. `grpo_rlvr` (Tier 2): 3-arm GRPO counterfactual (G=4, KL beta=0.02, 120 steps) on
     verifiable multi-step arithmetic / GSM8K using Qwen/Qwen2.5-1.5B-Instruct (or
     allenai/OLMo-2-0425-1B-SFT):
       - arm1_unconstrained
       - arm2_freeze_top5_f1 (zero gradients on top-5% Zone-1 F1 MLP neurons)
       - arm3_freeze_rand5 (zero gradients on norm-matched random-5% MLP neurons)
     Evaluates held-out pass@1, Pi_loc (Zone-1 vs Zone-2 delta-W energy), and
     Manipulation Gate (arm1 improves over base).
     Saves `p4_grpo_rlvr.json`.
"""
from __future__ import annotations

import argparse
import gc
import math
import re
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from studies.clean_neuron_evolution.experiments.run_v4_converged_counterfactual import (
    TargetNeuronSpec,
    _get_neutral_replacement_token_id,
    _try_load_langgao_rg_neurons,
    apply_token_mask_for_arm,
    bootstrap_mean_ci,
    build_doc_disjoint_wikitext_streams,
    compute_auroc,
    compute_token_set_metrics,
    discover_multimode_neurons,
    evaluate_model_on_heldout,
    select_frequency_matched_control_tokens,
)
from studies.clean_neuron_evolution.lib.mlp_adapter import MLPAdapter
from studies.clean_neuron_evolution.lib.stats import atomic_write_json

DEFAULT_PYTHIA_MODEL = "EleutherAI/pythia-160m"
DEFAULT_GRPO_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_PYTHIA_LAYERS = [4, 6, 8, 10]


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# =============================================================================
# Shared Utilities: LR Schedule, Neuron Gradient Freeze Manager, F1 Metrics
# =============================================================================


def warmup_cosine_lr(
    step: int,
    total_steps: int,
    base_lr: float,
    warmup_steps: int = 100,
    min_lr_ratio: float = 0.1,
) -> float:
    """Linear warmup for `warmup_steps` followed by cosine decay to `min_lr_ratio * base_lr`."""
    if total_steps <= 0:
        raise ValueError(f"total_steps must be positive, got {total_steps}")
    w = min(max(int(warmup_steps), 0), total_steps)
    if w > 0 and step < w:
        return float(base_lr) * float(step + 1) / float(w)
    if total_steps <= w:
        return float(base_lr)
    progress = float(step - w) / float(max(total_steps - w, 1))
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(base_lr) * (float(min_lr_ratio) + (1.0 - float(min_lr_ratio)) * cosine)


def _get_mlp_weight_tensors(
    model: nn.Module,
    layer_idx: int,
) -> Dict[str, Tuple[nn.Parameter, int]]:
    """Return mapping of MLP parameter names to (Parameter, neuron_dim) for a transformer layer.

    `neuron_dim == 0` means rows index neurons (`w_in`, `w_gate`, `w_up`, `b_in`);
    `neuron_dim == 1` means columns index neurons (`w_out`, `w_down`).
    Supports GPT-NeoX/Pythia (`gpt_neox.layers`), Qwen2/LLaMA/OLMo (`model.layers`),
    and our synthetic 4-layer `SyntheticTransformer` (`blocks`).
    """
    if hasattr(model, "gpt_neox") and hasattr(model.gpt_neox, "layers"):
        mlp = model.gpt_neox.layers[layer_idx].mlp
        out: Dict[str, Tuple[nn.Parameter, int]] = {
            "dense_h_to_4h.weight": (mlp.dense_h_to_4h.weight, 0),
            "dense_4h_to_h.weight": (mlp.dense_4h_to_h.weight, 1),
        }
        if mlp.dense_h_to_4h.bias is not None:
            out["dense_h_to_4h.bias"] = (mlp.dense_h_to_4h.bias, 0)
        return out

    if hasattr(model, "model") and hasattr(model.model, "layers"):
        mlp = model.model.layers[layer_idx].mlp
        out = {}
        if hasattr(mlp, "gate_proj"):
            out["gate_proj.weight"] = (mlp.gate_proj.weight, 0)
        if hasattr(mlp, "up_proj"):
            out["up_proj.weight"] = (mlp.up_proj.weight, 0)
        if hasattr(mlp, "down_proj"):
            out["down_proj.weight"] = (mlp.down_proj.weight, 1)
        if hasattr(mlp, "gate_proj") and getattr(mlp.gate_proj, "bias", None) is not None:
            out["gate_proj.bias"] = (mlp.gate_proj.bias, 0)
        if hasattr(mlp, "up_proj") and getattr(mlp.up_proj, "bias", None) is not None:
            out["up_proj.bias"] = (mlp.up_proj.bias, 0)
        if not out:
            raise ValueError(f"Unsupported HF MLP layout on layer {layer_idx}: {type(mlp).__name__}")
        return out

    if hasattr(model, "blocks"):
        mlp = model.blocks[layer_idx].mlp
        out = {}
        if hasattr(mlp, "w_gate"):
            out["w_gate.weight"] = (mlp.w_gate.weight, 0)
            out["w_up.weight"] = (mlp.w_up.weight, 0)
            out["w_down.weight"] = (mlp.w_down.weight, 1)
        elif hasattr(mlp, "w_in"):
            out["w_in.weight"] = (mlp.w_in.weight, 0)
            if mlp.w_in.bias is not None:
                out["w_in.bias"] = (mlp.w_in.bias, 0)
            out["w_out.weight"] = (mlp.w_out.weight, 1)
        else:
            raise ValueError(f"Unsupported SyntheticTransformer MLP: {type(mlp).__name__}")
        return out

    raise ValueError(f"Unsupported model architecture for MLP neuron freezing: {type(model).__name__}")


class NeuronGradientMasker:
    """Zeroes gradients AND protects against AdamW weight decay on selected MLP neurons.

    For each `(layer_idx, neuron_indices)` entry:
      1. Registers a tensor backward hook on every MLP input/gate/up/output parameter
         so gradients on frozen neurons are strictly zero before gradient clipping.
      2. Snapshots the initial frozen parameter slices and restores them after every
         `optimizer.step()` via `restore_frozen_weights()`, preventing decoupled weight
         decay from drifting frozen neurons.
    """

    def __init__(self, model: nn.Module, frozen_by_layer: Dict[int, Sequence[int]]):
        self.model = model
        self.frozen_by_layer: Dict[int, List[int]] = {
            int(l): sorted(set(int(n) for n in ns))
            for l, ns in frozen_by_layer.items()
            if len(ns) > 0
        }
        self._handles: List[Any] = []
        self._snapshots: List[Tuple[nn.Parameter, int, torch.Tensor, torch.Tensor]] = []

    def install(self) -> "NeuronGradientMasker":
        self.remove()
        for layer_idx, neurons in self.frozen_by_layer.items():
            param_map = _get_mlp_weight_tensors(self.model, layer_idx)
            for _name, (param, dim) in param_map.items():
                if not param.requires_grad:
                    continue
                idx_t = torch.as_tensor(neurons, dtype=torch.long, device=param.device)
                if dim == 0:
                    snap = param.detach().index_select(0, idx_t).clone()
                elif dim == 1:
                    snap = param.detach().index_select(1, idx_t).clone()
                else:
                    raise ValueError(f"Unsupported neuron dim {dim}")
                self._snapshots.append((param, dim, idx_t, snap))

                def _make_hook(d: int, indices: torch.Tensor) -> Callable[[torch.Tensor], torch.Tensor]:
                    def _hook(grad: torch.Tensor) -> torch.Tensor:
                        g = grad.clone()
                        idx_dev = indices.to(device=g.device)
                        if d == 0:
                            g.index_fill_(0, idx_dev, 0.0)
                        else:
                            g.index_fill_(1, idx_dev, 0.0)
                        return g

                    return _hook

                self._handles.append(param.register_hook(_make_hook(dim, idx_t)))
        return self

    @torch.no_grad()
    def restore_frozen_weights(self) -> None:
        for param, dim, idx_t, snap in self._snapshots:
            idx_dev = idx_t.to(device=param.device)
            snap_dev = snap.to(device=param.device, dtype=param.dtype)
            if dim == 0:
                param.data.index_copy_(0, idx_dev, snap_dev)
            else:
                param.data.index_copy_(1, idx_dev, snap_dev)

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._snapshots.clear()


def _make_random_orthogonal_fp32(d: int, seed: int) -> np.ndarray:
    """Deterministic Haar-like random orthogonal matrix in fp64, returned in fp32."""
    rng = np.random.default_rng(seed)
    g = rng.standard_normal((d, d))
    q, r = np.linalg.qr(g)
    signs = np.sign(np.diag(r))
    signs[signs == 0.0] = 1.0
    q = q * signs[None, :]
    return q.astype(np.float32)


def compute_layer_f1_fp32(
    activations: np.ndarray,
    top_q: float = 0.01,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute layer-level F1 = E[a_nat^2 | top_q] / E[a_rot^2 | top_q] and per-neuron F1_j.

    Parameters
    ----------
    activations:
        Array of shape `[N, d_mlp]` in fp32/fp64.
    top_q:
        Top activation fraction defining Zone-1 peaks (default 0.01 = top 1%).
    """
    a = np.asarray(activations, dtype=np.float32)
    if a.ndim != 2 or a.shape[0] < 10:
        raise ValueError(f"Expected 2D activations [N>=10, d_mlp], got {a.shape}")
    n_tok, d_mlp = a.shape
    k_top = max(1, int(math.ceil(top_q * n_tok)))

    # Native top-q squared energy per neuron
    a_sq = a.astype(np.float64) ** 2
    part_nat = np.partition(a_sq, n_tok - k_top, axis=0)[n_tok - k_top :, :]
    e_nat_per_neuron = np.mean(part_nat, axis=0)  # [d_mlp]
    mean_sq_per_neuron = np.mean(a_sq, axis=0) + 1e-12
    per_neuron_f1 = e_nat_per_neuron / mean_sq_per_neuron

    # Rotated basis reference for layer-level F1 = E_nat(top_q) / E_rot(top_q)
    R = _make_random_orthogonal_fp32(d_mlp, seed=seed)
    a_rot = a @ R.T
    a_rot_sq = a_rot.astype(np.float64) ** 2
    part_rot = np.partition(a_rot_sq, n_tok - k_top, axis=0)[n_tok - k_top :, :]
    e_rot_top = float(np.mean(part_rot))
    e_nat_top = float(np.mean(e_nat_per_neuron))
    f1_layer = float(e_nat_top / max(e_rot_top, 1e-12))

    return {
        "f1_layer": f1_layer,
        "e_nat_top": e_nat_top,
        "e_rot_top": e_rot_top,
        "per_neuron_f1": per_neuron_f1.astype(np.float64),
    }


# =============================================================================
# MODE 1: Tier 1A High-Power Converged Pythia-160M Replay (step2000 -> +2000)
# =============================================================================


def evaluate_pythia_replay_gates(
    eval_base: Dict[str, Any],
    eval_arm1: Dict[str, Any],
    eval_arm2: Dict[str, Any],
    eval_arm3: Dict[str, Any],
    eval_arm4: Dict[str, Any],
) -> Dict[str, Any]:
    """Evaluate the 3 hard pre-registered gates for Tier 1A Pythia-160M replay."""
    val_loss_diff_2v1 = float(eval_arm2["val_loss"] - eval_arm1["val_loss"])
    val_loss_diff_3v1 = float(eval_arm3["val_loss"] - eval_arm1["val_loss"])
    val_loss_diff_4v1 = float(eval_arm4["val_loss"] - eval_arm1["val_loss"])

    arm1_auroc_b_growth = float(eval_arm1["mean_auroc_B"] - eval_base["mean_auroc_B"])
    manip_auroc_a_drop = float(eval_arm2["mean_auroc_A"] - eval_arm1["mean_auroc_A"])

    no_collapse_gate = bool(val_loss_diff_2v1 <= 0.10)
    arm1_growth_gate = bool(arm1_auroc_b_growth >= 0.15)
    manipulation_gate = bool(manip_auroc_a_drop <= -0.15)

    return {
        "no_collapse_gate": {
            "pass": no_collapse_gate,
            "threshold": "<= 0.10",
            "val_loss_arm2_minus_arm1": val_loss_diff_2v1,
            "val_loss_arm3_minus_arm1": val_loss_diff_3v1,
            "val_loss_arm4_minus_arm1": val_loss_diff_4v1,
        },
        "arm1_growth_gate": {
            "pass": arm1_growth_gate,
            "threshold": ">= 0.15",
            "auroc_B_arm1_minus_step2000": arm1_auroc_b_growth,
            "auroc_B_step2000": float(eval_base["mean_auroc_B"]),
            "auroc_B_arm1": float(eval_arm1["mean_auroc_B"]),
        },
        "manipulation_gate": {
            "pass": manipulation_gate,
            "threshold": "<= -0.15",
            "auroc_A_arm2_minus_arm1": manip_auroc_a_drop,
            "auroc_A_arm1": float(eval_arm1["mean_auroc_A"]),
            "auroc_A_arm2": float(eval_arm2["mean_auroc_A"]),
        },
        "all_gates_pass": bool(no_collapse_gate and arm1_growth_gate and manipulation_gate),
    }


def run_pythia_replay_arm(
    model: nn.Module,
    base_state_dict: Dict[str, torch.Tensor],
    train_seqs: np.ndarray,
    batch_order: np.ndarray,
    masked_token_ids: Optional[Sequence[int]],
    replacement_token_id: int,
    steps: int,
    batch_size: int,
    grad_accum: int,
    lr: float,
    warmup_steps: int,
    device: torch.device,
    arm_name: str,
    freeze_neurons_by_layer: Optional[Dict[int, Sequence[int]]] = None,
) -> Dict[str, Any]:
    """Run one continued-pretraining arm with warmup+cosine LR and optional neuron freezing."""
    model.load_state_dict(base_state_dict, strict=True)
    model.to(device=device, dtype=torch.float32)
    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
    masker: Optional[NeuronGradientMasker] = None
    if freeze_neurons_by_layer:
        masker = NeuronGradientMasker(model, freeze_neurons_by_layer).install()

    masked_tensor = (
        torch.as_tensor(sorted(set(int(t) for t in masked_token_ids)), dtype=torch.long, device=device)
        if masked_token_ids
        else None
    )

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    autocast_dtype = torch.bfloat16 if use_bf16 else torch.float32
    n_seqs = train_seqs.shape[0]
    cursor = 0
    loss_trace: List[float] = []
    lr_trace: List[float] = []
    masked_fracs: List[float] = []
    total_tokens_seen = 0

    t0 = time.time()
    try:
        for step in range(steps):
            cur_lr = warmup_cosine_lr(step, steps, base_lr=lr, warmup_steps=warmup_steps)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr
            lr_trace.append(cur_lr)

            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0

            for _ in range(grad_accum):
                idx = batch_order[cursor : cursor + batch_size]
                if idx.size < batch_size:
                    cursor = 0
                    idx = batch_order[cursor : cursor + batch_size]
                cursor = (cursor + batch_size) % n_seqs

                raw_batch = torch.as_tensor(train_seqs[idx], dtype=torch.long, device=device)
                in_ids, labels, m_frac = apply_token_mask_for_arm(
                    raw_batch, masked_tensor, replacement_token_id
                )
                masked_fracs.append(m_frac)
                total_tokens_seen += int(raw_batch.numel())

                with torch.amp.autocast(device_type=device.type, dtype=autocast_dtype, enabled=use_bf16):
                    out = model(input_ids=in_ids)
                    logits = out.logits.to(torch.float32)
                    shift_logits = logits[:, :-1, :].contiguous()
                    shift_labels = labels[:, 1:].contiguous()
                    loss = F.cross_entropy(
                        shift_logits.view(-1, shift_logits.size(-1)),
                        shift_labels.view(-1),
                        ignore_index=-100,
                    ) / float(grad_accum)

                loss.backward()
                step_loss += float(loss.item())

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            if masker is not None:
                masker.restore_frozen_weights()
            loss_trace.append(step_loss)

            if (step + 1) % max(1, steps // 5) == 0 or step == 0:
                _log(
                    f"  [{arm_name}] step {step + 1}/{steps} lr={cur_lr:.2e} "
                    f"train_loss={step_loss:.4f} masked_frac={100.0 * float(np.mean(masked_fracs)):.3f}%"
                )
    finally:
        if masker is not None:
            masker.remove()

    return {
        "arm_name": arm_name,
        "steps": int(steps),
        "tokens_seen": int(total_tokens_seen),
        "mean_masked_fraction": float(np.mean(masked_fracs)) if masked_fracs else 0.0,
        "initial_train_loss": float(loss_trace[0]),
        "final_train_loss": float(loss_trace[-1]),
        "initial_lr": float(lr_trace[0]),
        "final_lr": float(lr_trace[-1]),
        "elapsed_sec": float(time.time() - t0),
    }


def _summarize_four_arm_deltas(
    eval_arm1: Dict[str, Any],
    eval_arm2: Dict[str, Any],
    eval_arm3: Dict[str, Any],
    eval_arm4: Dict[str, Any],
    seed: int = 42,
) -> Dict[str, Any]:
    n1 = eval_arm1["per_neuron"]
    n2 = eval_arm2["per_neuron"]
    n3 = eval_arm3["per_neuron"]
    n4 = eval_arm4["per_neuron"]
    assert len(n1) == len(n2) == len(n3) == len(n4)

    return {
        "delta_auroc_A_arm2_minus_arm1": bootstrap_mean_ci([r2["auroc_A"] - r1["auroc_A"] for r1, r2 in zip(n1, n2)], seed=seed),
        "delta_auroc_A_arm3_minus_arm1": bootstrap_mean_ci([r3["auroc_A"] - r1["auroc_A"] for r1, r3 in zip(n1, n3)], seed=seed + 1),
        "delta_auroc_A_arm4_minus_arm1": bootstrap_mean_ci([r4["auroc_A"] - r1["auroc_A"] for r1, r4 in zip(n1, n4)], seed=seed + 2),
        "delta_auroc_B_arm2_minus_arm1": bootstrap_mean_ci([r2["auroc_B"] - r1["auroc_B"] for r1, r2 in zip(n1, n2)], seed=seed + 3),
        "delta_auroc_B_arm3_minus_arm1": bootstrap_mean_ci([r3["auroc_B"] - r1["auroc_B"] for r1, r3 in zip(n1, n3)], seed=seed + 4),
        "delta_auroc_B_arm2_minus_arm3": bootstrap_mean_ci([r2["auroc_B"] - r3["auroc_B"] for r2, r3 in zip(n2, n3)], seed=seed + 5),
        "delta_auroc_B_arm4_minus_arm1": bootstrap_mean_ci([r4["auroc_B"] - r1["auroc_B"] for r1, r4 in zip(n1, n4)], seed=seed + 6),
    }


def run_mode_pythia_replay(args: argparse.Namespace) -> Dict[str, Any]:
    """Execute Mode 1: Tier 1A High-Power Converged Pythia-160M Replay from step2000."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    steps = 40 if args.smoke else int(args.steps)
    warmup_steps = min(10, steps // 4) if args.smoke else 100
    batch_size = 4 if args.smoke else int(args.batch_size)
    grad_accum = 2
    seq_len = 128 if args.smoke else int(args.seq_len)
    n_neurons = 4 if args.smoke else int(args.n_neurons)
    layers = [int(x.strip()) for x in args.layers.split(",") if x.strip()]
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    n_train_seqs = (steps * batch_size * grad_accum) + 64
    n_disc_seqs = 32 if args.smoke else 160
    n_eval_seqs = 24 if args.smoke else 128

    _log(
        f"[Mode 1: pythia_replay] model={args.pythia_model} start=step2000 steps={steps} "
        f"bs={batch_size}x{grad_accum} seq_len={seq_len} lr={args.lr} warmup={warmup_steps} device={device}"
    )

    tokenizer = AutoTokenizer.from_pretrained(args.pythia_model)
    replacement_token_id = _get_neutral_replacement_token_id(tokenizer)
    eos_token_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0

    streams = build_doc_disjoint_wikitext_streams(
        tokenizer=tokenizer,
        seq_len=seq_len,
        n_train_seqs=n_train_seqs,
        n_disc_seqs=n_disc_seqs,
        n_eval_seqs=n_eval_seqs,
        smoke=args.smoke,
    )
    train_seqs = streams["train_seqs"]
    disc_seqs = streams["disc_seqs"]
    eval_seqs = streams["eval_seqs"]
    train_counts: Counter = streams["train_counts"]
    total_train_tokens = int(train_seqs.size)

    langgao_rg = _try_load_langgao_rg_neurons(layers)

    _log(f"Loading {args.pythia_model}@step2000 and step143000...")
    model_2k = AutoModelForCausalLM.from_pretrained(
        args.pythia_model, revision="step2000", torch_dtype=torch.float32
    ).to(device)
    model_143k = AutoModelForCausalLM.from_pretrained(
        args.pythia_model, revision="step143000", torch_dtype=torch.float32
    ).to(device)

    specs = discover_multimode_neurons(
        model_7k=model_2k,
        model_143k=model_143k,
        disc_seqs=disc_seqs,
        train_counts=train_counts,
        total_train_tokens=total_train_tokens,
        layers=layers,
        n_target=n_neurons,
        langgao_rg=langgao_rg,
        replacement_token_id=replacement_token_id,
        eos_token_id=eos_token_id,
        batch_size=batch_size,
        device=device,
        seed=args.seed,
        smoke=args.smoke,
        max_total_ta_frac=0.015,
    )
    del model_143k
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Enforce strict +/-1% frequency matching for T_ctrl
    global_ta = sorted({t for s in specs for t in s.t_a_ids})
    global_tb = sorted({t for s in specs for t in s.t_b_ids})
    special_ids = {replacement_token_id, eos_token_id}
    global_ctrl = select_frequency_matched_control_tokens(
        train_counts,
        t_a_ids=global_ta,
        excluded_ids=set(global_ta) | set(global_tb) | special_ids,
        tol_rel=0.01,
        seed=args.seed,
    )
    ta_to_ctrl = dict(zip(global_ta, global_ctrl))
    for s in specs:
        s.t_ctrl_ids = sorted(ta_to_ctrl[t] for t in s.t_a_ids)

    ta_cnt = sum(int(train_counts.get(t, 0)) for t in global_ta)
    ctrl_cnt = sum(int(train_counts.get(t, 0)) for t in global_ctrl)
    ta_frac = float(ta_cnt / max(total_train_tokens, 1))
    ctrl_rel_diff = abs(ctrl_cnt - ta_cnt) / max(float(ta_cnt), 1.0)
    assert ta_frac <= 0.015, f"T_A fraction {ta_frac:.4f} exceeds 1.5%"
    assert ctrl_rel_diff <= 0.01, f"T_ctrl relative count diff {ctrl_rel_diff:.4f} exceeds 1%"

    # Snapshot exact step2000 fp32 state dict
    base_state_dict = {k: v.detach().cpu().clone() for k, v in model_2k.state_dict().items()}
    eval_base = evaluate_model_on_heldout(model_2k, eval_seqs, specs, batch_size=batch_size, device=device)

    rng = np.random.default_rng(args.seed)
    batch_order = rng.permutation(train_seqs.shape[0])

    freeze_map: Dict[int, List[int]] = {}
    for s in specs:
        freeze_map.setdefault(s.layer, []).append(s.neuron)

    arm_configs = [
        ("arm1_control", None, None),
        ("arm2_remove_A", global_ta, None),
        ("arm3_remove_matched_ctrl", global_ctrl, None),
        ("arm4_freeze_target", None, freeze_map),
    ]

    arm_logs: Dict[str, Any] = {}
    arm_evals: Dict[str, Any] = {}
    for arm_name, mask_ids, f_map in arm_configs:
        _log(f"Running {arm_name}...")
        arm_logs[arm_name] = run_pythia_replay_arm(
            model=model_2k,
            base_state_dict=base_state_dict,
            train_seqs=train_seqs,
            batch_order=batch_order,
            masked_token_ids=mask_ids,
            replacement_token_id=replacement_token_id,
            steps=steps,
            batch_size=batch_size,
            grad_accum=grad_accum,
            lr=args.lr,
            warmup_steps=warmup_steps,
            device=device,
            arm_name=arm_name,
            freeze_neurons_by_layer=f_map,
        )
        arm_evals[arm_name] = evaluate_model_on_heldout(
            model_2k, eval_seqs, specs, batch_size=batch_size, device=device
        )

    gates = evaluate_pythia_replay_gates(
        eval_base=eval_base,
        eval_arm1=arm_evals["arm1_control"],
        eval_arm2=arm_evals["arm2_remove_A"],
        eval_arm3=arm_evals["arm3_remove_matched_ctrl"],
        eval_arm4=arm_evals["arm4_freeze_target"],
    )
    deltas = _summarize_four_arm_deltas(
        eval_arm1=arm_evals["arm1_control"],
        eval_arm2=arm_evals["arm2_remove_A"],
        eval_arm3=arm_evals["arm3_remove_matched_ctrl"],
        eval_arm4=arm_evals["arm4_freeze_target"],
        seed=args.seed,
    )

    result = {
        "mode": "pythia_replay",
        "config": {
            "model_id": args.pythia_model,
            "start_rev": "step2000",
            "end_rev": "step143000",
            "steps": steps,
            "warmup_steps": warmup_steps,
            "batch_size": batch_size,
            "grad_accum": grad_accum,
            "seq_len": seq_len,
            "lr": float(args.lr),
            "layers": layers,
            "n_neurons": len(specs),
            "smoke": bool(args.smoke),
            "seed": int(args.seed),
            "ta_stream_fraction": ta_frac,
            "tctrl_rel_count_diff": float(ctrl_rel_diff),
        },
        "target_neurons": [s.__dict__ for s in specs],
        "baseline_step2000": eval_base,
        "arms": {
            name: {"train_log": arm_logs[name], "eval": arm_evals[name]}
            for name in arm_logs
        },
        "paired_deltas": deltas,
        "gates": gates,
    }

    out_path = Path(args.out_dir) / "p4_pythia_replay.json"
    atomic_write_json(out_path, result)
    _log(f"[Mode 1: pythia_replay] Saved {out_path} | all_gates_pass={gates['all_gates_pass']}")
    return result


# =============================================================================
# MODE 2: Tier 1B Converged 4-Layer Synthetic + Law 1 Orthogonal-Gate Control
# =============================================================================


class HierarchicalTopicMarkovGrammar:
    """Hierarchical Zipfian + latent-topic Markov grammar with exact closed-form H*.

    Vocabulary layout (mutually disjoint):
      - Shared function tokens: `0 .. n_func - 1`
      - For each latent topic `k in 0 .. n_topics - 1`:
        disjoint content tokens `n_func + k * topic_vocab .. n_func + (k + 1) * topic_vocab - 1`

    Generative process:
      - Position `t = 0`: sample `topic_0 ~ Uniform(0, n_topics - 1)` and emit a content
        token `x_0 ~ Zipf(topic_0; zipf_s)`.
      - For each `t >= 1`:
        * With probability `p_func`, emit a shared function token `x_t ~ Zipf(V_func; zipf_s)`
          and keep the latent topic unchanged (`topic_t = topic_{t-1}`).
        * With probability `1 - p_func`, transition `topic_t` via symmetric Markov kernel `T`
          (stay with prob `1 - p_switch`, switch uniformly to another topic with prob
          `p_switch / (n_topics - 1)`), and emit `x_t ~ Zipf(topic_t; zipf_s)`.

    Because `x_0` is always a content token, `topic_t` only changes on content tokens, and
    content vocabularies are disjoint across topics, `topic_{t-1}` is deterministically
    identifiable from the most recent content token in `x_{0:t-1}` (requiring multi-token
    attention across arbitrary runs of shared function words!). Consequently, the exact
    Bayes-optimal next-token cross-entropy `H*` (in nats) is closed-form:
        H* = H_2(p_func) + p_func * H(p_func_zipf)
             + (1 - p_func) * [ H(T(k, .)) + H(p_content_zipf) ]
    """

    def __init__(
        self,
        n_topics: int = 8,
        topic_vocab: int = 30,
        n_func: int = 16,
        p_func: float = 0.25,
        p_switch: float = 0.10,
        zipf_s: float = 1.15,
    ):
        if n_topics < 2:
            raise ValueError("n_topics must be >= 2")
        if topic_vocab < 6:
            raise ValueError("topic_vocab must be >= 6")
        if n_func < 2:
            raise ValueError("n_func must be >= 2")
        if not (0.0 < p_func < 1.0):
            raise ValueError("p_func must be in (0, 1)")
        if not (0.0 < p_switch < 1.0):
            raise ValueError("p_switch must be in (0, 1)")

        self.n_topics = int(n_topics)
        self.topic_vocab = int(topic_vocab)
        self.n_func = int(n_func)
        self.vocab_size = int(n_func + n_topics * topic_vocab)
        self.p_func = float(p_func)
        self.p_switch = float(p_switch)
        self.zipf_s = float(zipf_s)

        ranks_f = np.arange(1, self.n_func + 1, dtype=np.float64)
        pf = ranks_f ** (-self.zipf_s)
        self.func_probs = pf / np.sum(pf)

        ranks_c = np.arange(1, self.topic_vocab + 1, dtype=np.float64)
        pc = ranks_c ** (-self.zipf_s)
        self.content_probs = pc / np.sum(pc)

        # Symmetric Markov transition matrix T over topics
        off = self.p_switch / float(self.n_topics - 1)
        self.T = np.full((self.n_topics, self.n_topics), off, dtype=np.float64)
        np.fill_diagonal(self.T, 1.0 - self.p_switch)

        # Lookup table: token_id -> topic_id (-1 for function tokens)
        self.token_to_topic = np.full(self.vocab_size, -1, dtype=np.int64)
        for k in range(self.n_topics):
            lo = self.n_func + k * self.topic_vocab
            hi = lo + self.topic_vocab
            self.token_to_topic[lo:hi] = k

    def topic_tokens(self, topic_id: int) -> List[int]:
        lo = self.n_func + int(topic_id) * self.topic_vocab
        return list(range(lo, lo + self.topic_vocab))

    def exact_bayes_entropy_nats(self) -> float:
        """Closed-form Bayes-optimal next-token cross-entropy H* in nats."""
        h_coin = -(
            self.p_func * math.log(self.p_func)
            + (1.0 - self.p_func) * math.log(1.0 - self.p_func)
        )
        h_func = float(-np.sum(self.func_probs * np.log(self.func_probs)))
        h_content = float(-np.sum(self.content_probs * np.log(self.content_probs)))
        t_row = self.T[0]
        h_trans = float(-np.sum(t_row * np.log(t_row)))
        return float(h_coin + self.p_func * h_func + (1.0 - self.p_func) * (h_trans + h_content))

    def exact_next_token_probs(self, current_topic: int) -> np.ndarray:
        """Return exact Bayes-optimal next-token distribution P*(x_t | topic_{t-1}=k)."""
        probs = np.zeros(self.vocab_size, dtype=np.float64)
        probs[: self.n_func] = self.p_func * self.func_probs
        for kp in range(self.n_topics):
            lo = self.n_func + kp * self.topic_vocab
            hi = lo + self.topic_vocab
            probs[lo:hi] = (1.0 - self.p_func) * self.T[current_topic, kp] * self.content_probs
        return probs

    def sample_sequences(self, n_seqs: int, seq_len: int, seed: int = 42) -> np.ndarray:
        """Sample [n_seqs, seq_len] token sequences from the exact grammar."""
        rng = np.random.default_rng(seed)
        seqs = np.empty((n_seqs, seq_len), dtype=np.int64)

        func_cdf = np.cumsum(self.func_probs)
        content_cdf = np.cumsum(self.content_probs)
        t_cdfs = np.cumsum(self.T, axis=1)

        topics = rng.integers(0, self.n_topics, size=n_seqs)
        # Position 0: always a content token so topic_0 is identifiable
        u0 = rng.random(size=n_seqs)
        c0 = np.searchsorted(content_cdf, u0)
        c0 = np.minimum(c0, self.topic_vocab - 1)
        seqs[:, 0] = self.n_func + topics * self.topic_vocab + c0

        for pos in range(1, seq_len):
            is_func = rng.random(size=n_seqs) < self.p_func
            u_tok = rng.random(size=n_seqs)

            # Function tokens (topic unchanged)
            f_idx = np.minimum(np.searchsorted(func_cdf, u_tok), self.n_func - 1)

            # Content tokens (Markov topic transition)
            u_tr = rng.random(size=n_seqs)
            new_topics = np.empty_like(topics)
            for k in range(self.n_topics):
                mask_k = (~is_func) & (topics == k)
                if np.any(mask_k):
                    nt = np.searchsorted(t_cdfs[k], u_tr[mask_k])
                    new_topics[mask_k] = np.minimum(nt, self.n_topics - 1)
            new_topics[is_func] = topics[is_func]
            topics = new_topics

            c_idx = np.minimum(np.searchsorted(content_cdf, u_tok), self.topic_vocab - 1)
            c_tok = self.n_func + topics * self.topic_vocab + c_idx
            seqs[:, pos] = np.where(is_func, f_idx, c_tok)

        return seqs

    def oracle_nll_nats(self, seqs: np.ndarray) -> float:
        """Compute empirical cross-entropy of the exact Bayes oracle on `seqs`."""
        n_seqs, seq_len = seqs.shape
        log_probs_by_topic = np.stack(
            [np.log(self.exact_next_token_probs(k)) for k in range(self.n_topics)],
            axis=0,
        )  # [K, V]
        cur_topic = self.token_to_topic[seqs[:, 0]].copy()
        if np.any(cur_topic < 0):
            raise ValueError("Sequence position 0 must be a content token for exact topic state")

        total_nll = 0.0
        for pos in range(1, seq_len):
            next_tok = seqs[:, pos]
            total_nll += float(-np.sum(log_probs_by_topic[cur_topic, next_tok]))
            next_topic = self.token_to_topic[next_tok]
            cur_topic = np.where(next_topic >= 0, next_topic, cur_topic)
        return float(total_nll / float(n_seqs * (seq_len - 1)))


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x32 = x.to(torch.float32)
        rms = torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x32 * rms).to(x.dtype) * self.weight


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, max_seq_len: int):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        mask = torch.tril(torch.ones(max_seq_len, max_seq_len, dtype=torch.bool))
        self.register_buffer("causal_mask", mask, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.d_head)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # [B, H, T, Dh]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)
        scores = scores.masked_fill(~self.causal_mask[:T, :T], float("-inf"))
        attn = F.softmax(scores.to(torch.float32), dim=-1).to(x.dtype)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(out)


class GeluMLP(nn.Module):
    def __init__(self, d_model: int, d_mlp: int):
        super().__init__()
        self.w_in = nn.Linear(d_model, d_mlp, bias=True)
        self.w_out = nn.Linear(d_mlp, d_model, bias=True)

    def forward_with_act(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        a = F.gelu(self.w_in(x.to(torch.float32)), approximate="none")
        y = self.w_out(a).to(x.dtype)
        return y, a

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y, _ = self.forward_with_act(x)
        return y


class SwiGLUMLP(nn.Module):
    def __init__(self, d_model: int, d_mlp: int, freeze_gate: bool = False):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_mlp, bias=False)
        self.w_up = nn.Linear(d_model, d_mlp, bias=False)
        self.w_down = nn.Linear(d_mlp, d_model, bias=False)
        self.freeze_gate = bool(freeze_gate)
        if self.freeze_gate:
            self.w_gate.weight.requires_grad = False

    def forward_with_act(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x32 = x.to(torch.float32)
        g = self.w_gate(x32)
        u = self.w_up(x32)
        a = F.silu(g) * u
        y = self.w_down(a).to(x.dtype)
        return y, a

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y, _ = self.forward_with_act(x)
        return y


class SyntheticTransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_mlp: int,
        max_seq_len: int,
        cell_type: str,
    ):
        super().__init__()
        self.cell_type = cell_type
        self.attn = CausalSelfAttention(d_model, n_heads, max_seq_len)
        if cell_type == "pre_ln__gelu":
            self.norm1 = nn.LayerNorm(d_model, eps=1e-5)
            self.norm2 = nn.LayerNorm(d_model, eps=1e-5)
            self.mlp: nn.Module = GeluMLP(d_model, d_mlp)
            self.is_post_norm = False
        elif cell_type == "post_norm__swiglu":
            self.norm1 = RMSNorm(d_model, eps=1e-5)
            self.norm2 = RMSNorm(d_model, eps=1e-5)
            self.mlp = SwiGLUMLP(d_model, d_mlp, freeze_gate=False)
            self.is_post_norm = True
        elif cell_type == "post_norm__swiglu_frozen_gate":
            self.norm1 = RMSNorm(d_model, eps=1e-5)
            self.norm2 = RMSNorm(d_model, eps=1e-5)
            self.mlp = SwiGLUMLP(d_model, d_mlp, freeze_gate=True)
            self.is_post_norm = True
        else:
            raise ValueError(f"Unknown synthetic cell_type: {cell_type!r}")

    def forward(self, x: torch.Tensor, capture: Optional[Dict[str, torch.Tensor]] = None) -> torch.Tensor:
        if not self.is_post_norm:
            x = x + self.attn(self.norm1(x))
            h_in = self.norm2(x)
            y, a = self.mlp.forward_with_act(h_in)
            if capture is not None:
                capture["h_in"] = h_in.detach().to(torch.float32)
                capture["a"] = a.detach().to(torch.float32)
            x = x + y
            return x
        else:
            x = x + self.norm1(self.attn(x))
            h_in = x
            y, a = self.mlp.forward_with_act(h_in)
            if capture is not None:
                capture["h_in"] = h_in.detach().to(torch.float32)
                capture["a"] = a.detach().to(torch.float32)
            x = x + self.norm2(y)
            return x


class SyntheticTransformer(nn.Module):
    """Fast 4-layer transformer (d_model=128, n_heads=4, d_mlp=512) for Tier 1B."""

    def __init__(
        self,
        vocab_size: int,
        cell_type: str,
        n_layers: int = 4,
        d_model: int = 128,
        n_heads: int = 4,
        d_mlp: int = 512,
        max_seq_len: int = 128,
    ):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.cell_type = cell_type
        self.n_layers = int(n_layers)
        self.d_model = int(d_model)
        self.d_mlp = int(d_mlp)
        self.max_seq_len = int(max_seq_len)

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.blocks = nn.ModuleList(
            [
                SyntheticTransformerBlock(d_model, n_heads, d_mlp, max_seq_len, cell_type)
                for _ in range(n_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d_model, eps=1e-5) if cell_type == "pre_ln__gelu" else RMSNorm(d_model, eps=1e-5)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        capture_layers: Optional[Sequence[int]] = None,
    ) -> Tuple[torch.Tensor, Dict[int, Dict[str, torch.Tensor]]]:
        B, T = input_ids.shape
        pos = torch.arange(T, device=input_ids.device).unsqueeze(0)
        x = self.tok_emb(input_ids) + self.pos_emb(pos)
        captured: Dict[int, Dict[str, torch.Tensor]] = {}
        cap_set = set(capture_layers) if capture_layers is not None else set()
        for idx, blk in enumerate(self.blocks):
            cap = {} if idx in cap_set else None
            x = blk(x, capture=cap)
            if cap is not None:
                captured[idx] = cap
        logits = self.lm_head(self.final_norm(x)).to(torch.float32)
        return logits, captured


@torch.inference_mode()
def evaluate_synthetic_model(
    model: SyntheticTransformer,
    eval_seqs: np.ndarray,
    batch_size: int,
    device: torch.device,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute exact fp32 val_loss and layer-averaged F1_trained / F1_init on identical h_in."""
    model.eval()
    n_seq, seq_len = eval_seqs.shape
    layers = list(range(model.n_layers))
    total_nll = 0.0
    total_pred = 0
    h_in_by_layer: Dict[int, List[np.ndarray]] = {l: [] for l in layers}
    a_by_layer: Dict[int, List[np.ndarray]] = {l: [] for l in layers}

    for start in range(0, n_seq, batch_size):
        batch = torch.as_tensor(eval_seqs[start : start + batch_size], dtype=torch.long, device=device)
        logits, cap = model(batch, capture_layers=layers)
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = batch[:, 1:].contiguous()
        total_nll += float(
            F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                reduction="sum",
            ).item()
        )
        total_pred += int(shift_labels.numel())
        for l in layers:
            h_in_by_layer[l].append(cap[l]["h_in"].reshape(-1, model.d_model).cpu().numpy())
            a_by_layer[l].append(cap[l]["a"].reshape(-1, model.d_mlp).cpu().numpy())

    val_loss = float(total_nll / max(total_pred, 1))
    f1_trained_layers: List[float] = []
    f1_init_layers: List[float] = []
    f1_ratio_layers: List[float] = []

    for l in layers:
        h_mat = np.concatenate(h_in_by_layer[l], axis=0)
        a_mat = np.concatenate(a_by_layer[l], axis=0)
        st_tr = compute_layer_f1_fp32(a_mat, top_q=0.01, seed=seed + l)
        f1_tr = st_tr["f1_layer"]

        # Compute F1_init on identical h_in using matched-Frobenius random Gaussian init weights
        mlp = model.blocks[l].mlp
        h_t = torch.as_tensor(h_mat, dtype=torch.float32)
        gen = torch.Generator(device="cpu").manual_seed(seed + 1000 + l)
        if isinstance(mlp, GeluMLP):
            w_frob = float(torch.linalg.norm(mlp.w_in.weight.detach().cpu().to(torch.float32), ord="fro").item())
            w_r = torch.randn((model.d_mlp, model.d_model), generator=gen, dtype=torch.float32)
            w_r = w_r * (w_frob / max(float(torch.linalg.norm(w_r, ord="fro").item()), 1e-12))
            a_init = F.gelu(h_t @ w_r.t(), approximate="none").numpy()
        else:
            wg_frob = float(torch.linalg.norm(mlp.w_gate.weight.detach().cpu().to(torch.float32), ord="fro").item())
            wu_frob = float(torch.linalg.norm(mlp.w_up.weight.detach().cpu().to(torch.float32), ord="fro").item())
            wg_r = torch.randn((model.d_mlp, model.d_model), generator=gen, dtype=torch.float32)
            wg_r = wg_r * (wg_frob / max(float(torch.linalg.norm(wg_r, ord="fro").item()), 1e-12))
            wu_r = torch.randn((model.d_mlp, model.d_model), generator=gen, dtype=torch.float32)
            wu_r = wu_r * (wu_frob / max(float(torch.linalg.norm(wu_r, ord="fro").item()), 1e-12))
            a_init = (F.silu(h_t @ wg_r.t()) * (h_t @ wu_r.t())).numpy()

        st_in = compute_layer_f1_fp32(a_init, top_q=0.01, seed=seed + l)
        f1_in = st_in["f1_layer"]
        f1_trained_layers.append(f1_tr)
        f1_init_layers.append(f1_in)
        f1_ratio_layers.append(float(f1_tr / max(f1_in, 1e-12)))

    return {
        "val_loss": val_loss,
        "f1_trained_mean": float(np.mean(f1_trained_layers)),
        "f1_init_mean": float(np.mean(f1_init_layers)),
        "f1_ratio_mean": float(np.mean(f1_ratio_layers)),
        "f1_ratio_by_layer": f1_ratio_layers,
    }


def _train_synthetic_cell(
    grammar: HierarchicalTopicMarkovGrammar,
    cell_type: str,
    train_seqs: np.ndarray,
    eval_seqs: np.ndarray,
    max_steps: int,
    batch_size: int,
    lr: float,
    seed: int,
    device: torch.device,
    h_star: float,
    ignite_ratio_thresh: float = 1.25,
) -> Dict[str, Any]:
    """Train one synthetic 4-layer cell until val_loss - H* < 0.05 (or max_steps)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = SyntheticTransformer(
        vocab_size=grammar.vocab_size,
        cell_type=cell_type,
        n_layers=4,
        d_model=128,
        n_heads=4,
        d_mlp=512,
        max_seq_len=train_seqs.shape[1],
    ).to(device)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, betas=(0.9, 0.95), weight_decay=0.01)

    eval_every = max(10, max_steps // 15)
    branch_step = max(10, min(150, max_steps // 5))
    branch_state_dict: Optional[Dict[str, torch.Tensor]] = None

    rng = np.random.default_rng(seed)
    n_seqs = train_seqs.shape[0]
    t_ignite: Optional[int] = None
    converged_step: Optional[int] = None
    trajectory: List[Dict[str, Any]] = []

    t0 = time.time()
    for step in range(1, max_steps + 1):
        model.train()
        cur_lr = warmup_cosine_lr(step - 1, max_steps, base_lr=lr, warmup_steps=min(50, max_steps // 10))
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        idx = rng.integers(0, n_seqs, size=batch_size)
        batch = torch.as_tensor(train_seqs[idx], dtype=torch.long, device=device)
        logits, _ = model(batch)
        loss = F.cross_entropy(
            logits[:, :-1, :].reshape(-1, grammar.vocab_size),
            batch[:, 1:].reshape(-1),
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
        optimizer.step()

        if step == branch_step:
            branch_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if step % eval_every == 0 or step == max_steps:
            ev = evaluate_synthetic_model(model, eval_seqs, batch_size=batch_size, device=device, seed=seed)
            gap = float(ev["val_loss"] - h_star)
            trajectory.append(
                {
                    "step": int(step),
                    "val_loss": ev["val_loss"],
                    "gap_to_h_star": gap,
                    "f1_ratio_mean": ev["f1_ratio_mean"],
                    "f1_trained_mean": ev["f1_trained_mean"],
                    "f1_init_mean": ev["f1_init_mean"],
                }
            )
            if t_ignite is None and ev["f1_ratio_mean"] >= ignite_ratio_thresh:
                t_ignite = int(step)
            if gap < 0.05:
                converged_step = int(step)
                break

    final_ev = evaluate_synthetic_model(model, eval_seqs, batch_size=batch_size, device=device, seed=seed)
    if branch_state_dict is None:
        branch_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    return {
        "cell_type": cell_type,
        "seed": int(seed),
        "converged": bool(converged_step is not None),
        "converged_step": converged_step,
        "steps_run": int(trajectory[-1]["step"]) if trajectory else max_steps,
        "t_ignite": t_ignite,
        "final_val_loss": final_ev["val_loss"],
        "final_gap_to_h_star": float(final_ev["val_loss"] - h_star),
        "f1_trained_mean": final_ev["f1_trained_mean"],
        "f1_init_mean": final_ev["f1_init_mean"],
        "f1_ratio_mean": final_ev["f1_ratio_mean"],
        "trajectory": trajectory,
        "elapsed_sec": float(time.time() - t0),
        "_model": model,
        "_branch_state_dict": branch_state_dict,
    }


def _run_synthetic_law3_counterfactual(
    grammar: HierarchicalTopicMarkovGrammar,
    cell_type: str,
    branch_state_dict: Dict[str, torch.Tensor],
    converged_model: SyntheticTransformer,
    train_seqs: np.ndarray,
    eval_seqs: np.ndarray,
    steps: int,
    batch_size: int,
    lr: float,
    seed: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Run Law 3 ancestor-excision counterfactual on a synthetic 4-layer model.

    Selects topic-selective neurons in layers 1-3 where:
      - T_A = top-2 highest-frequency (ancestor) tokens of a target topic `k*`
      - T_B = lower-frequency (sibling/descendant) tokens of the same topic `k*`
      - T_ctrl = frequency-matched top-2 tokens from a disjoint control topic `k_ctrl`
    Branches from `branch_state_dict` across 3 arms (arm1_control, arm2_remove_A,
    arm3_remove_matched_ctrl) and evaluates hard Manipulation Gate `delta_AUROC_A <= -0.20`.
    """
    target_topic = 0
    ctrl_topic = 1
    toks_target = grammar.topic_tokens(target_topic)
    toks_ctrl = grammar.topic_tokens(ctrl_topic)
    t_a_ids = toks_target[:3]
    t_b_ids = toks_target[3:10]
    t_ctrl_ids = toks_ctrl[:3]
    replacement_id = 0  # neutral highest-frequency function token

    # Identify top-8 neurons selective for T_A in the converged model on eval_seqs
    converged_model.eval()
    eval_toks = eval_seqs.reshape(-1)
    layers = [1, 2, 3]
    acts_by_layer: Dict[int, List[np.ndarray]] = {l: [] for l in layers}
    with torch.inference_mode():
        for start in range(0, eval_seqs.shape[0], batch_size):
            b = torch.as_tensor(eval_seqs[start : start + batch_size], dtype=torch.long, device=device)
            _, cap = converged_model(b, capture_layers=layers)
            for l in layers:
                acts_by_layer[l].append(cap[l]["a"].reshape(-1, converged_model.d_mlp).cpu().numpy())
    acts_cat = {l: np.concatenate(acts_by_layer[l], axis=0) for l in layers}

    candidates: List[Tuple[float, int, int]] = []
    mask_a = np.isin(eval_toks, np.asarray(t_a_ids, dtype=np.int64))
    for l in layers:
        mat = acts_cat[l]
        pos_mean = mat[mask_a].mean(axis=0)
        neg_mean = mat[~mask_a].mean(axis=0)
        std_all = mat.std(axis=0) + 1e-8
        z_diff = (pos_mean - neg_mean) / std_all
        top_ns = np.argsort(z_diff)[-6:][::-1]
        for n in top_ns:
            auc_a = compute_auroc(mat[:, int(n)], mask_a)
            candidates.append((auc_a, l, int(n)))
    candidates.sort(key=lambda x: -x[0])
    target_neurons = [(l, n) for _, l, n in candidates[:8]]

    def _eval_arm(model: SyntheticTransformer) -> Dict[str, Any]:
        model.eval()
        total_nll = 0.0
        total_pred = 0
        al: Dict[int, List[np.ndarray]] = {l: [] for l in layers}
        with torch.inference_mode():
            for start in range(0, eval_seqs.shape[0], batch_size):
                b = torch.as_tensor(eval_seqs[start : start + batch_size], dtype=torch.long, device=device)
                logits, cap = model(b, capture_layers=layers)
                total_nll += float(
                    F.cross_entropy(
                        logits[:, :-1, :].reshape(-1, grammar.vocab_size),
                        b[:, 1:].reshape(-1),
                        reduction="sum",
                    ).item()
                )
                total_pred += int(b[:, 1:].numel())
                for l in layers:
                    al[l].append(cap[l]["a"].reshape(-1, model.d_mlp).cpu().numpy())
        ac = {l: np.concatenate(al[l], axis=0) for l in layers}
        per_n = []
        for l, n in target_neurons:
            m_a = compute_token_set_metrics(ac[l][:, n], eval_toks, t_a_ids)
            m_b = compute_token_set_metrics(ac[l][:, n], eval_toks, t_b_ids)
            m_c = compute_token_set_metrics(ac[l][:, n], eval_toks, t_ctrl_ids)
            per_n.append(
                {
                    "layer": l,
                    "neuron": n,
                    "auroc_A": m_a["auroc"],
                    "auroc_B": m_b["auroc"],
                    "auroc_ctrl": m_c["auroc"],
                }
            )
        return {
            "val_loss": float(total_nll / max(total_pred, 1)),
            "mean_auroc_A": float(np.mean([r["auroc_A"] for r in per_n])),
            "mean_auroc_B": float(np.mean([r["auroc_B"] for r in per_n])),
            "mean_auroc_ctrl": float(np.mean([r["auroc_ctrl"] for r in per_n])),
            "per_neuron": per_n,
        }

    arm_model = SyntheticTransformer(
        vocab_size=grammar.vocab_size,
        cell_type=cell_type,
        n_layers=4,
        d_model=128,
        n_heads=4,
        d_mlp=512,
        max_seq_len=train_seqs.shape[1],
    ).to(device)

    rng_ord = np.random.default_rng(seed + 777)
    step_indices = rng_ord.integers(0, train_seqs.shape[0], size=(steps, batch_size))

    arm_evals: Dict[str, Any] = {}
    for arm_name, mask_ids in [
        ("arm1_control", None),
        ("arm2_remove_A", t_a_ids),
        ("arm3_remove_matched_ctrl", t_ctrl_ids),
    ]:
        arm_model.load_state_dict(branch_state_dict, strict=True)
        arm_model.train()
        opt = torch.optim.AdamW(
            [p for p in arm_model.parameters() if p.requires_grad],
            lr=lr,
            betas=(0.9, 0.95),
            weight_decay=0.01,
        )
        m_tensor = torch.as_tensor(mask_ids, dtype=torch.long, device=device) if mask_ids else None
        for step in range(steps):
            raw_b = torch.as_tensor(train_seqs[step_indices[step]], dtype=torch.long, device=device)
            in_ids, labels, _ = apply_token_mask_for_arm(raw_b, m_tensor, replacement_id)
            logits, _ = arm_model(in_ids)
            loss = F.cross_entropy(
                logits[:, :-1, :].reshape(-1, grammar.vocab_size),
                labels[:, 1:].reshape(-1),
                ignore_index=-100,
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(arm_model.parameters(), max_norm=1.0)
            opt.step()
        arm_evals[arm_name] = _eval_arm(arm_model)

    delta_a = float(arm_evals["arm2_remove_A"]["mean_auroc_A"] - arm_evals["arm1_control"]["mean_auroc_A"])
    delta_b = float(arm_evals["arm2_remove_A"]["mean_auroc_B"] - arm_evals["arm1_control"]["mean_auroc_B"])
    delta_b_ctrl = float(
        arm_evals["arm3_remove_matched_ctrl"]["mean_auroc_B"] - arm_evals["arm1_control"]["mean_auroc_B"]
    )
    return {
        "cell_type": cell_type,
        "target_neurons": [{"layer": l, "neuron": n} for l, n in target_neurons],
        "t_a_ids": t_a_ids,
        "t_b_ids": t_b_ids,
        "t_ctrl_ids": t_ctrl_ids,
        "arms": arm_evals,
        "delta_auroc_A_arm2_minus_arm1": delta_a,
        "delta_auroc_B_arm2_minus_arm1": delta_b,
        "delta_auroc_B_arm3_minus_arm1": delta_b_ctrl,
        "manipulation_gate": {
            "pass": bool(delta_a <= -0.20),
            "threshold": "<= -0.20",
            "value": delta_a,
        },
    }


def run_mode_synthetic_4layer(args: argparse.Namespace) -> Dict[str, Any]:
    """Execute Mode 2: Tier 1B Converged 4-Layer Synthetic + Law 1 Frozen-Gate Control."""
    max_steps = 40 if args.smoke else int(args.synth_steps)
    n_seeds = 1 if args.smoke else int(args.synth_seeds)
    batch_size = 32 if args.smoke else 64
    seq_len = 64 if args.smoke else 96
    lr = 1.5e-3
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))

    grammar = HierarchicalTopicMarkovGrammar(
        n_topics=8, topic_vocab=30, n_func=16, p_func=0.25, p_switch=0.10, zipf_s=1.15
    )
    h_star = grammar.exact_bayes_entropy_nats()
    train_seqs = grammar.sample_sequences(n_seqs=512 if args.smoke else 4096, seq_len=seq_len, seed=args.seed)
    eval_seqs = grammar.sample_sequences(n_seqs=128 if args.smoke else 512, seq_len=seq_len, seed=args.seed + 999)
    oracle_eval_nll = grammar.oracle_nll_nats(eval_seqs)

    _log(
        f"[Mode 2: synthetic_4layer] H*={h_star:.4f} nats (oracle_eval={oracle_eval_nll:.4f}) "
        f"max_steps={max_steps} n_seeds={n_seeds} device={device}"
    )

    cells = ["pre_ln__gelu", "post_norm__swiglu", "post_norm__swiglu_frozen_gate"]
    cell_runs: Dict[str, List[Dict[str, Any]]] = {c: [] for c in cells}
    law3_results: Dict[str, Any] = {}

    for cell in cells:
        for s_idx in range(n_seeds):
            seed_i = int(args.seed) + s_idx * 101
            _log(f"  Training cell={cell} seed={seed_i}...")
            run = _train_synthetic_cell(
                grammar=grammar,
                cell_type=cell,
                train_seqs=train_seqs,
                eval_seqs=eval_seqs,
                max_steps=max_steps,
                batch_size=batch_size,
                lr=lr,
                seed=seed_i,
                device=device,
                h_star=h_star,
            )
            model_obj = run.pop("_model")
            branch_sd = run.pop("_branch_state_dict")
            cell_runs[cell].append(run)

            # Run Law 3 ancestor-excision counterfactual on seed 0 of pre_ln__gelu & post_norm__swiglu
            if s_idx == 0 and cell in ("pre_ln__gelu", "post_norm__swiglu"):
                _log(f"  Running Law 3 ancestor-excision counterfactual on {cell}...")
                law3_results[cell] = _run_synthetic_law3_counterfactual(
                    grammar=grammar,
                    cell_type=cell,
                    branch_state_dict=branch_sd,
                    converged_model=model_obj,
                    train_seqs=train_seqs,
                    eval_seqs=eval_seqs,
                    steps=max(20, max_steps // 2),
                    batch_size=batch_size,
                    lr=lr,
                    seed=seed_i,
                    device=device,
                )
            del model_obj, branch_sd
            gc.collect()

    def _agg(cell: str) -> Dict[str, Any]:
        runs = cell_runs[cell]
        t_igs = [r["t_ignite"] for r in runs if r["t_ignite"] is not None]
        return {
            "n_seeds": len(runs),
            "n_converged": sum(1 for r in runs if r["converged"]),
            "mean_final_val_loss": float(np.mean([r["final_val_loss"] for r in runs])),
            "mean_gap_to_h_star": float(np.mean([r["final_gap_to_h_star"] for r in runs])),
            "mean_f1_ratio": float(np.mean([r["f1_ratio_mean"] for r in runs])),
            "std_f1_ratio": float(np.std([r["f1_ratio_mean"] for r in runs], ddof=1)) if len(runs) > 1 else 0.0,
            "mean_f1_trained": float(np.mean([r["f1_trained_mean"] for r in runs])),
            "mean_f1_init": float(np.mean([r["f1_init_mean"] for r in runs])),
            "n_ignited": len(t_igs),
            "mean_t_ignite": float(np.mean(t_igs)) if t_igs else None,
        }

    summary = {c: _agg(c) for c in cells}
    law1_comparison = {
        "swiglu_f1_ratio": summary["post_norm__swiglu"]["mean_f1_ratio"],
        "frozen_gate_f1_ratio": summary["post_norm__swiglu_frozen_gate"]["mean_f1_ratio"],
        "f1_ratio_drop_when_gate_frozen": float(
            summary["post_norm__swiglu_frozen_gate"]["mean_f1_ratio"]
            - summary["post_norm__swiglu"]["mean_f1_ratio"]
        ),
        "swiglu_mean_t_ignite": summary["post_norm__swiglu"]["mean_t_ignite"],
        "frozen_gate_mean_t_ignite": summary["post_norm__swiglu_frozen_gate"]["mean_t_ignite"],
    }

    result = {
        "mode": "synthetic_4layer",
        "grammar": {
            "n_topics": grammar.n_topics,
            "topic_vocab": grammar.topic_vocab,
            "n_func": grammar.n_func,
            "vocab_size": grammar.vocab_size,
            "p_func": grammar.p_func,
            "p_switch": grammar.p_switch,
            "zipf_s": grammar.zipf_s,
            "exact_h_star_nats": h_star,
            "oracle_eval_nll_nats": oracle_eval_nll,
        },
        "config": {
            "max_steps": max_steps,
            "n_seeds": n_seeds,
            "batch_size": batch_size,
            "seq_len": seq_len,
            "lr": lr,
            "smoke": bool(args.smoke),
            "seed": int(args.seed),
        },
        "cell_summary": summary,
        "law1_orthogonal_gate_control": law1_comparison,
        "law3_ancestor_excision": law3_results,
        "runs": cell_runs,
    }

    out_path = Path(args.out_dir) / "p4_synthetic_4layer.json"
    atomic_write_json(out_path, result)
    _log(f"[Mode 2: synthetic_4layer] Saved {out_path}")
    return result


# =============================================================================
# MODE 3: Tier 2 3-Arm GRPO Counterfactual on Verifiable Math
# =============================================================================


@dataclass
class MathProblem:
    prompt: str
    answer: int


def generate_verifiable_math_problems(n_problems: int, seed: int = 42) -> List[MathProblem]:
    """Generate deterministic verifiable multi-step arithmetic word/expression problems."""
    rng = np.random.default_rng(seed)
    problems: List[MathProblem] = []
    for i in range(n_problems):
        kind = i % 3
        if kind == 0:
            a = int(rng.integers(12, 65))
            b = int(rng.integers(4, 19))
            c = int(rng.integers(10, 50))
            ans = a * b - c
            prompt = (
                f"Solve step by step and write your final integer answer inside \\boxed{{}}.\n"
                f"Problem: Compute {a} * {b} - {c}.\nSolution:"
            )
        elif kind == 1:
            a = int(rng.integers(15, 80))
            b = int(rng.integers(15, 80))
            c = int(rng.integers(2, 9))
            ans = (a + b) * c
            prompt = (
                f"Solve step by step and write your final integer answer inside \\boxed{{}}.\n"
                f"Problem: A store sells {a} red notebooks and {b} blue notebooks each day. "
                f"How many notebooks does it sell in {c} days?\nSolution:"
            )
        else:
            a = int(rng.integers(5, 16))
            b = int(rng.integers(6, 20))
            c = int(rng.integers(3, 12))
            d = int(rng.integers(4, 15))
            ans = a * b + c * d
            prompt = (
                f"Solve step by step and write your final integer answer inside \\boxed{{}}.\n"
                f"Problem: Compute ({a} * {b}) + ({c} * {d}).\nSolution:"
            )
        problems.append(MathProblem(prompt=prompt, answer=ans))
    return problems


def extract_integer_answer(text: str) -> Optional[int]:
    """Extract final integer answer from \\boxed{...}, #### ..., or last integer."""
    boxed = re.findall(r"\\boxed\{\s*(-?\d+)\s*\}", text)
    if boxed:
        return int(boxed[-1])
    hash_m = re.findall(r"####\s*(-?\d+)", text)
    if hash_m:
        return int(hash_m[-1])
    nums = re.findall(r"-?\d+", text)
    if nums:
        return int(nums[-1])
    return None


def compute_grpo_group_advantages(
    rewards: Sequence[float] | torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Compute GRPO group-normalized advantages A_i = (r_i - mean(r)) / (std(r) + eps).

    Returns exact zeros when all rewards in a group are identical (zero variance).
    """
    r = torch.as_tensor(rewards, dtype=torch.float32)
    if r.ndim != 1 or r.numel() < 2:
        raise ValueError(f"Expected 1D group rewards with G>=2, got shape {tuple(r.shape)}")
    mean = r.mean()
    std = r.std(unbiased=False)
    if float(std.item()) < 1e-8:
        return torch.zeros_like(r)
    return (r - mean) / (std + float(eps))


def select_zone1_and_norm_matched_random_neurons(
    f1_by_layer: Dict[int, np.ndarray],
    norms_by_layer: Dict[int, np.ndarray],
    top_frac: float = 0.05,
    seed: int = 42,
) -> Tuple[Dict[int, List[int]], Dict[int, List[int]], Dict[str, float]]:
    """Select Top-5% Zone-1 F1 neurons and disjoint norm-matched Random-5% neurons per layer."""
    rng = np.random.default_rng(seed)
    top_map: Dict[int, List[int]] = {}
    rand_map: Dict[int, List[int]] = {}

    top_norm_sum = 0.0
    rand_norm_sum = 0.0
    total_selected = 0

    for layer_idx in sorted(f1_by_layer.keys()):
        f1 = np.asarray(f1_by_layer[layer_idx], dtype=np.float64)
        norms = np.asarray(norms_by_layer[layer_idx], dtype=np.float64)
        if f1.shape != norms.shape or f1.ndim != 1:
            raise ValueError(f"Layer {layer_idx}: f1 {f1.shape} vs norms {norms.shape} mismatch")
        d_mlp = f1.size
        k = max(1, int(round(top_frac * d_mlp)))
        if 2 * k > d_mlp:
            raise ValueError(f"Layer {layer_idx}: top_frac={top_frac} leaves too few disjoint random neurons")

        order = np.argsort(f1)[::-1]
        top_idx = sorted(int(x) for x in order[:k])
        top_set = set(top_idx)

        # Greedy nearest-norm matching from disjoint pool (with deterministic random tie-break)
        pool = [i for i in range(d_mlp) if i not in top_set]
        rng.shuffle(pool)
        pool.sort(key=lambda i: norms[i])
        pool_norms = np.array([norms[i] for i in pool], dtype=np.float64)
        used = np.zeros(len(pool), dtype=bool)

        rand_idx: List[int] = []
        for ti in sorted(top_idx, key=lambda i: norms[i], reverse=True):
            target_n = norms[ti]
            pos = int(np.searchsorted(pool_norms, target_n))
            left, right = pos - 1, pos
            best_j = -1
            best_err = math.inf
            while left >= 0 or right < len(pool):
                improved = False
                if left >= 0:
                    if not used[left]:
                        err = abs(pool_norms[left] - target_n)
                        if err < best_err:
                            best_err = err
                            best_j = left
                            improved = True
                    left -= 1
                if right < len(pool):
                    if not used[right]:
                        err = abs(pool_norms[right] - target_n)
                        if err < best_err:
                            best_err = err
                            best_j = right
                            improved = True
                    right += 1
                if best_j != -1 and not improved:
                    l_d = abs(pool_norms[left] - target_n) if left >= 0 else math.inf
                    r_d = abs(pool_norms[right] - target_n) if right < len(pool) else math.inf
                    if min(l_d, r_d) >= best_err:
                        break
            assert best_j != -1
            used[best_j] = True
            rand_idx.append(int(pool[best_j]))

        rand_idx.sort()
        top_map[layer_idx] = top_idx
        rand_map[layer_idx] = rand_idx
        top_norm_sum += float(np.sum(norms[top_idx]))
        rand_norm_sum += float(np.sum(norms[rand_idx]))
        total_selected += k

    rel_norm_diff = abs(rand_norm_sum - top_norm_sum) / max(top_norm_sum, 1e-12)
    stats = {
        "n_selected_per_arm": int(total_selected),
        "top5_mean_norm": float(top_norm_sum / max(total_selected, 1)),
        "rand5_mean_norm": float(rand_norm_sum / max(total_selected, 1)),
        "norm_match_rel_diff": float(rel_norm_diff),
    }
    return top_map, rand_map, stats


@torch.no_grad()
def compute_pi_loc_fp32(
    model: nn.Module,
    base_state_dict: Dict[str, torch.Tensor],
    zone1_by_layer: Dict[int, Sequence[int]],
) -> Dict[str, Any]:
    """Compute Law 5 Post-Training Localization Number Pi_loc = E_{Z1}[||dW_j||^2] / E_{Z2}[||dW_j||^2]."""
    z1_energies: List[float] = []
    z2_energies: List[float] = []
    by_matrix: Dict[str, Dict[str, List[float]]] = {}

    for layer_idx in sorted(zone1_by_layer.keys()):
        param_map = _get_mlp_weight_tensors(model, layer_idx)
        z1_set = set(int(j) for j in zone1_by_layer[layer_idx])

        # Accumulate total neuron-level delta-W squared norm across gate/up/down
        first_p, first_d = next(iter(param_map.values()))
        d_mlp = int(first_p.shape[first_d])
        total_sq = np.zeros(d_mlp, dtype=np.float64)

        # Match parameter keys in base_state_dict
        named_lookup = {id(p): name for name, p in model.named_parameters()}
        for short_name, (param, dim) in param_map.items():
            full_name = named_lookup[id(param)]
            w0 = base_state_dict[full_name].to(dtype=torch.float32, device="cpu")
            w1 = param.detach().to(dtype=torch.float32, device="cpu")
            dw = w1 - w0
            if dim == 0:
                per_n_sq = dw.pow(2).sum(dim=tuple(range(1, dw.ndim))).numpy().astype(np.float64)
            else:
                reduce_dims = tuple(i for i in range(dw.ndim) if i != dim)
                per_n_sq = dw.pow(2).sum(dim=reduce_dims).numpy().astype(np.float64)
            total_sq += per_n_sq

            mat_bucket = by_matrix.setdefault(short_name, {"z1": [], "z2": []})
            mask_z1 = np.array([j in z1_set for j in range(d_mlp)], dtype=bool)
            if np.any(mask_z1):
                mat_bucket["z1"].append(float(np.mean(per_n_sq[mask_z1])))
            if np.any(~mask_z1):
                mat_bucket["z2"].append(float(np.mean(per_n_sq[~mask_z1])))

        mask_z1 = np.array([j in z1_set for j in range(d_mlp)], dtype=bool)
        if np.any(mask_z1):
            z1_energies.append(float(np.mean(total_sq[mask_z1])))
        if np.any(~mask_z1):
            z2_energies.append(float(np.mean(total_sq[~mask_z1])))

    mean_z1 = float(np.mean(z1_energies)) if z1_energies else 0.0
    mean_z2 = float(np.mean(z2_energies)) if z2_energies else 0.0
    pi_loc = float(mean_z1 / max(mean_z2, 1e-18)) if mean_z2 > 0.0 else 0.0

    matrix_pi_loc = {
        k: float(np.mean(v["z1"]) / max(np.mean(v["z2"]), 1e-18)) if v["z2"] and np.mean(v["z2"]) > 0.0 else 0.0
        for k, v in by_matrix.items()
    }
    return {
        "pi_loc": pi_loc,
        "mean_z1_delta_w_sq": mean_z1,
        "mean_z2_delta_w_sq": mean_z2,
        "by_matrix_pi_loc": matrix_pi_loc,
    }


def _compute_completion_logprobs_fp32(
    model: nn.Module,
    full_ids: torch.Tensor,
    prompt_len: int,
) -> torch.Tensor:
    """Return per-token log-probabilities [G, T_comp] in fp32 for completion tokens."""
    out = model(input_ids=full_ids)
    logits = out.logits[:, prompt_len - 1 : -1, :].to(torch.float32)
    targets = full_ids[:, prompt_len:]
    log_probs = F.log_softmax(logits, dim=-1)
    return torch.gather(log_probs, dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)


@torch.inference_mode()
def _profile_base_f1_and_norms_for_grpo(
    model: nn.Module,
    tokenizer: Any,
    prompts: Sequence[str],
    device: torch.device,
    seed: int = 42,
) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray]]:
    """Compute base per-neuron F1 and combined weight norm for every MLP layer."""
    model.eval()
    layers_mod = model.model.layers
    n_layers = len(layers_mod)
    acts_accum: Dict[int, List[np.ndarray]] = {l: [] for l in range(n_layers)}
    hooks = []

    def _make_pre_hook(l_idx: int):
        def _pre_hook(_mod, inp):
            a = inp[0].detach().to(torch.float32).reshape(-1, inp[0].shape[-1]).cpu().numpy()
            acts_accum[l_idx].append(a)
        return _pre_hook

    for l in range(n_layers):
        hooks.append(layers_mod[l].mlp.down_proj.register_forward_pre_hook(_make_pre_hook(l)))

    try:
        for p in prompts:
            enc = tokenizer(p, return_tensors="pt", truncation=True, max_length=256).to(device)
            model(input_ids=enc["input_ids"])
    finally:
        for h in hooks:
            h.remove()

    f1_by_layer: Dict[int, np.ndarray] = {}
    norms_by_layer: Dict[int, np.ndarray] = {}
    for l in range(n_layers):
        a_cat = np.concatenate(acts_accum[l], axis=0)
        f1_by_layer[l] = compute_layer_f1_fp32(a_cat, top_q=0.01, seed=seed + l)["per_neuron_f1"]

        param_map = _get_mlp_weight_tensors(model, l)
        first_p, first_d = next(iter(param_map.values()))
        d_mlp = int(first_p.shape[first_d])
        sq_norm = np.zeros(d_mlp, dtype=np.float64)
        for _name, (p, dim) in param_map.items():
            w = p.detach().to(torch.float32).cpu()
            if dim == 0:
                sq_norm += w.pow(2).sum(dim=tuple(range(1, w.ndim))).numpy().astype(np.float64)
            else:
                reduce_dims = tuple(i for i in range(w.ndim) if i != dim)
                sq_norm += w.pow(2).sum(dim=reduce_dims).numpy().astype(np.float64)
        norms_by_layer[l] = np.sqrt(sq_norm)

    return f1_by_layer, norms_by_layer


@torch.inference_mode()
def _eval_math_pass_at_1(
    model: nn.Module,
    tokenizer: Any,
    problems: Sequence[MathProblem],
    max_new_tokens: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Greedy pass@1 evaluation on held-out verifiable math problems."""
    model.eval()
    correct = 0
    for prob in problems:
        enc = tokenizer(prob.prompt, return_tensors="pt").to(device)
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
        comp = tokenizer.decode(gen[0, enc["input_ids"].shape[1] :], skip_special_tokens=True)
        pred = extract_integer_answer(comp)
        if pred is not None and pred == prob.answer:
            correct += 1
    return {
        "pass_at_1": float(correct / max(len(problems), 1)),
        "n_correct": int(correct),
        "n_total": int(len(problems)),
    }


def _run_grpo_arm(
    model: nn.Module,
    ref_model: nn.Module,
    base_state_dict: Dict[str, torch.Tensor],
    tokenizer: Any,
    train_problems: Sequence[MathProblem],
    steps: int,
    group_size: int,
    kl_beta: float,
    lr: float,
    max_new_tokens: int,
    device: torch.device,
    arm_name: str,
    freeze_by_layer: Optional[Dict[int, Sequence[int]]] = None,
) -> Dict[str, Any]:
    """Run one self-contained GRPO arm (G=4, KL beta=0.02) with optional neuron freeze."""
    model.load_state_dict(base_state_dict, strict=True)
    model.to(device=device)
    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    masker: Optional[NeuronGradientMasker] = None
    if freeze_by_layer:
        masker = NeuronGradientMasker(model, freeze_by_layer).install()

    reward_trace: List[float] = []
    kl_trace: List[float] = []
    t0 = time.time()

    try:
        for step in range(steps):
            prob = train_problems[step % len(train_problems)]
            enc = tokenizer(prob.prompt, return_tensors="pt").to(device)
            prompt_len = int(enc["input_ids"].shape[1])

            model.eval()
            with torch.no_grad():
                gen_ids = model.generate(
                    input_ids=enc["input_ids"].expand(group_size, -1),
                    attention_mask=enc["attention_mask"].expand(group_size, -1),
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=0.8,
                    top_p=0.95,
                    pad_token_id=tokenizer.pad_token_id,
                )

            rewards = []
            for g in range(group_size):
                comp_txt = tokenizer.decode(gen_ids[g, prompt_len:], skip_special_tokens=True)
                pred = extract_integer_answer(comp_txt)
                rewards.append(1.0 if (pred is not None and pred == prob.answer) else 0.0)

            adv = compute_grpo_group_advantages(rewards).to(device)
            reward_trace.append(float(np.mean(rewards)))

            if gen_ids.shape[1] <= prompt_len:
                continue

            model.train()
            pol_lp = _compute_completion_logprobs_fp32(model, gen_ids, prompt_len)  # [G, T_c]
            with torch.no_grad():
                ref_lp = _compute_completion_logprobs_fp32(ref_model, gen_ids, prompt_len)

            # Unbiased Schulman k3 KL estimator in fp32
            log_ratio_ref = ref_lp - pol_lp
            kl_k3 = torch.exp(log_ratio_ref.clamp(-20.0, 20.0)) - log_ratio_ref - 1.0
            kl_mean = kl_k3.mean()
            kl_trace.append(float(kl_mean.item()))

            # On-policy GRPO surrogate: ratio = exp(pol_lp - pol_lp.detach()) == 1 with grad = pol_lp
            ratio = torch.exp(pol_lp - pol_lp.detach())
            pg_obj = (ratio * adv.unsqueeze(1)).mean()
            loss = -pg_obj + float(kl_beta) * kl_mean

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            if masker is not None:
                masker.restore_frozen_weights()

            if (step + 1) % max(1, steps // 4) == 0 or step == 0:
                _log(
                    f"  [{arm_name}] step {step + 1}/{steps} mean_reward={reward_trace[-1]:.3f} "
                    f"kl={kl_trace[-1]:.4f}"
                )
    finally:
        if masker is not None:
            masker.remove()

    return {
        "arm_name": arm_name,
        "steps": int(steps),
        "mean_reward_first_quarter": float(np.mean(reward_trace[: max(1, len(reward_trace) // 4)])),
        "mean_reward_last_quarter": float(np.mean(reward_trace[-max(1, len(reward_trace) // 4) :])),
        "mean_kl": float(np.mean(kl_trace)) if kl_trace else 0.0,
        "elapsed_sec": float(time.time() - t0),
    }


def run_mode_grpo_rlvr(args: argparse.Namespace) -> Dict[str, Any]:
    """Execute Mode 3: Tier 2 3-Arm GRPO Counterfactual on Verifiable Math."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    steps = 4 if args.smoke else int(args.grpo_steps)
    group_size = 4
    kl_beta = 0.02
    lr = float(args.grpo_lr)
    max_new_tokens = 48 if args.smoke else 128
    n_train = 8 if args.smoke else 64
    n_eval = 8 if args.smoke else 48
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    load_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    _log(
        f"[Mode 3: grpo_rlvr] model={args.grpo_model} steps={steps} G={group_size} "
        f"beta={kl_beta} lr={lr} device={device}"
    )

    tokenizer = AutoTokenizer.from_pretrained(args.grpo_model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_problems = generate_verifiable_math_problems(n_train, seed=args.seed)
    eval_problems = generate_verifiable_math_problems(n_eval, seed=args.seed + 10_000)

    model = AutoModelForCausalLM.from_pretrained(args.grpo_model, torch_dtype=load_dtype).to(device)
    ref_model = AutoModelForCausalLM.from_pretrained(args.grpo_model, torch_dtype=load_dtype).to(device)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad = False

    base_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    _log("Profiling base per-neuron F1 and weight norms...")
    f1_by_layer, norms_by_layer = _profile_base_f1_and_norms_for_grpo(
        model, tokenizer, [p.prompt for p in train_problems[: min(32, len(train_problems))]], device, seed=args.seed
    )
    top5_map, rand5_map, sel_stats = select_zone1_and_norm_matched_random_neurons(
        f1_by_layer, norms_by_layer, top_frac=0.05, seed=args.seed
    )
    _log(f"Selected {sel_stats['n_selected_per_arm']} neurons/arm (norm_rel_diff={sel_stats['norm_match_rel_diff']:.4f})")

    eval_base = _eval_math_pass_at_1(model, tokenizer, eval_problems, max_new_tokens=max_new_tokens, device=device)
    _log(f"Base pass@1 = {eval_base['pass_at_1']:.4f} ({eval_base['n_correct']}/{eval_base['n_total']})")

    arm_specs = [
        ("arm1_unconstrained", None),
        ("arm2_freeze_top5_f1", top5_map),
        ("arm3_freeze_rand5", rand5_map),
    ]
    arm_results: Dict[str, Any] = {}
    for arm_name, f_map in arm_specs:
        _log(f"Running {arm_name}...")
        tlog = _run_grpo_arm(
            model=model,
            ref_model=ref_model,
            base_state_dict=base_state_dict,
            tokenizer=tokenizer,
            train_problems=train_problems,
            steps=steps,
            group_size=group_size,
            kl_beta=kl_beta,
            lr=lr,
            max_new_tokens=max_new_tokens,
            device=device,
            arm_name=arm_name,
            freeze_by_layer=f_map,
        )
        ev = _eval_math_pass_at_1(model, tokenizer, eval_problems, max_new_tokens=max_new_tokens, device=device)
        pi_loc = compute_pi_loc_fp32(model, base_state_dict, top5_map)
        arm_results[arm_name] = {
            "train_log": tlog,
            "eval": ev,
            "pi_loc": pi_loc,
        }

    arm1_gain = float(arm_results["arm1_unconstrained"]["eval"]["pass_at_1"] - eval_base["pass_at_1"])
    arm2_gain = float(arm_results["arm2_freeze_top5_f1"]["eval"]["pass_at_1"] - eval_base["pass_at_1"])
    arm3_gain = float(arm_results["arm3_freeze_rand5"]["eval"]["pass_at_1"] - eval_base["pass_at_1"])

    result = {
        "mode": "grpo_rlvr",
        "config": {
            "model_id": args.grpo_model,
            "steps": steps,
            "group_size": group_size,
            "kl_beta": kl_beta,
            "lr": lr,
            "max_new_tokens": max_new_tokens,
            "n_train": n_train,
            "n_eval": n_eval,
            "smoke": bool(args.smoke),
            "seed": int(args.seed),
        },
        "neuron_selection": sel_stats,
        "base_eval": eval_base,
        "arms": arm_results,
        "summary": {
            "arm1_gain_over_base": arm1_gain,
            "arm2_gain_over_base": arm2_gain,
            "arm3_gain_over_base": arm3_gain,
            "arm2_minus_arm1": float(arm2_gain - arm1_gain),
            "arm3_minus_arm1": float(arm3_gain - arm1_gain),
            "arm2_minus_arm3": float(arm2_gain - arm3_gain),
            "arm1_pi_loc": arm_results["arm1_unconstrained"]["pi_loc"]["pi_loc"],
        },
        "gates": {
            "manipulation_gate": {
                "pass": bool(arm1_gain > 0.0),
                "criterion": "arm1_pass_at_1 > base_pass_at_1",
                "arm1_gain_over_base": arm1_gain,
            }
        },
    }

    out_path = Path(args.out_dir) / "p4_grpo_rlvr.json"
    atomic_write_json(out_path, result)
    _log(f"[Mode 3: grpo_rlvr] Saved {out_path} | arm1_gain={arm1_gain:+.4f}")
    return result


# =============================================================================
# CLI Entrypoint
# =============================================================================


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Phase 4: High-Power Causal Counterfactual Suite (Laws 1, 3, and 5)."
    )
    parser.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=["pythia_replay", "synthetic_4layer", "grpo_rlvr", "all"],
        help="Which Phase 4 counterfactual experiment mode to run.",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default="studies/clean_neuron_evolution/results/v5/p4",
        help="Directory where p4_*.json artifacts are saved.",
    )
    parser.add_argument("--smoke", action="store_true", help="Run fast smoke configuration.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)

    # Mode 1 (pythia_replay)
    parser.add_argument("--pythia_model", type=str, default=DEFAULT_PYTHIA_MODEL)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--seq_len", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--n_neurons", type=int, default=12)
    parser.add_argument("--layers", type=str, default="4,6,8,10")

    # Mode 2 (synthetic_4layer)
    parser.add_argument("--synth_steps", type=int, default=1500)
    parser.add_argument("--synth_seeds", type=int, default=3)

    # Mode 3 (grpo_rlvr)
    parser.add_argument("--grpo_model", type=str, default=DEFAULT_GRPO_MODEL)
    parser.add_argument("--grpo_steps", type=int, default=120)
    parser.add_argument("--grpo_lr", type=float, default=5e-6)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    if args.mode in ("pythia_replay", "all"):
        run_mode_pythia_replay(args)
    if args.mode in ("synthetic_4layer", "all"):
        run_mode_synthetic_4layer(args)
    if args.mode in ("grpo_rlvr", "all"):
        run_mode_grpo_rlvr(args)


if __name__ == "__main__":
    main()
