#!/usr/bin/env python3
"""Exp 20D — Matched-Search Iterative BI, Penultimate-Protected Zero-Data M-CHI-det, and Post-Pruning LoRA Recovery Healing.

Directly preempts the two sharpest Area-Chair counterattacks on Exp 20C-2:

  Part A — Matched-Search & Penultimate-Protected Pruning Ablations (15% & 25% budgets):
    1. `sleb_bi_greedy`: Iterative greedy ShortGPT Block Influence. At each step `t = 1..k`,
       recomputes `BI(l) = 1 - mean cos(h_in^l, h_out^l)` across all remaining candidate layers
       `l in {1..L-2} \\ pruned` on the exact same WikiText-2 calibration batches as Exp 20C-2,
       pruning the lowest current `BI` layer. Tests whether `mchi_det_greedy` only beat
       one-shot `shortgpt_bi` due to greedy search vs one-shot ranking.
    2. `mchi_det_greedy_prot_l2`: 100% zero-data `mchi_det_greedy` restricted to candidate
       pool `{1..L-3}` (protecting `L0`, penultimate `L-2`, and `L-1`; zero calibration text,
       zero KLD). Directly tests the mechanistic Pass-0 prediction that protecting `L-2`
       eliminates `mchi_det_greedy`'s perplexity penalty while preserving `#1` circuit accuracy.

  Part B — Post-Pruning Lightweight LoRA Recovery Healing (Su et al., 2610.30552 check):
    Takes the 25%-pruned masks (`shortgpt_bi`, `wt2_kld_greedy`, `mchi_det_greedy`, plus
    `mchi_det_greedy_prot_l2` from Part A), injects dependency-free pure-PyTorch `LoRALinear`
    adapters (`r=16, alpha=32`, fp32 adapters on frozen fp16/bf16 base weights) on active
    `q/k/v/o/gate/up/down_proj` layers, runs next-token causal-LM healing strictly on the
    disjoint `train` split selected by `--heal-mix` (`wt2`: 100% WikiText-2 `train`; or
    `gsm8k_wt2`: exact 50/50 alternating chunks of `openai/gsm8k` `train` + WikiText-2
    `train`, 100% disjoint from `test`/`validation`; 200 steps, seq_len=512, grad_accum=4,
    bs=1 -> ~409k tokens), merges LoRA weights, unwraps, and re-evaluates the exact held-out
    suite (GSM8K=128, ARC=128, Passkey-2K=32, MultiKey-3K=32, WT2-PPL, Token-KLD,
    M-CHI-v2/sym/det). Restores bit-for-bit exact (`0.0` drift) intact weights between methods.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from studies.borrowed_geometry.experiments.exp17a_physics_closure import (
    _resolve_device,
    _resolve_dtype,
)
from studies.borrowed_geometry.experiments.exp20b_track_b_sota_head_to_head import (
    HELDOUT_MODELS,
    _cleanup,
    _load_exp20b_corpora,
    build_wt2_reference_cache,
)
from studies.borrowed_geometry.experiments.exp20c_circuit_pruning import (
    FINAL_MCHI_EVAL_SEED,
    PHI_SYM_SCALE,
    PRUNE_PCTS,
    SELECTION_PROBE_SEED,
    _BypassLayer,
    _attach_deltas_vs_intact,
    _evaluate_pruned_checkpoint,
    _get_decoder_layers,
    build_fast_mchi_det_inputs,
    build_fast_wt2_ref_cache,
    bypass_layers_ctx,
    compute_prune_counts,
    compute_shortgpt_bi_scores,
    fast_mchi_det_score,
    fast_wt2_kld_score,
    make_dry_pruning_model,
    release_fast_wt2_ref_cache,
)
from studies.borrowed_geometry.lib.exp17_schema import SCHEMA_VERSION, atomic_write_json
from studies.borrowed_geometry.lib.exp17a_physics import strip_non_json, sync_dir_to_s3


# ---------------------------------------------------------------------------
# Constants, Default Registries & Verified Harvested Exp 20C-2 25% Masks
# ---------------------------------------------------------------------------

DEFAULT_PART_A_MODELS: tuple[str, ...] = (
    "llama32_3b_inst",
    "falcon3_3b_inst",
    "qwen25_3b_inst",
    "smollm3_3b",
)

DEFAULT_HEAL_MODELS: tuple[str, ...] = (
    "llama32_3b_inst",
    "qwen25_3b_inst",
    "smollm3_3b",
)

PART_A_METHODS: tuple[str, ...] = (
    "sleb_bi_greedy",
    "mchi_det_greedy_prot_l2",
)

DEFAULT_HEAL_METHODS: tuple[str, ...] = (
    "shortgpt_bi",
    "wt2_kld_greedy",
    "mchi_det_greedy",
    "mchi_det_greedy_prot_l2",
)

LORA_TARGET_MODULES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

DEFAULT_EXISTING_PRUNING_DIR: Path = (
    Path(_REPO_ROOT) / "studies" / "borrowed_geometry" / "results" / "exp20c_circuit_pruning"
)

HEAL_DATA_SEED: int = 20260702
HEAL_INIT_SEED: int = 20260703
HEAL_MIX_CHOICES: tuple[str, ...] = ("wt2", "gsm8k_wt2")

# Verified harvested 25%-pruning layer masks from Exp 20C-2 (AWS L40S + Colab T4 W31 & W32).
# Used strictly as a fallback if `--existing-pruning-dir` or `--masks-json` does not have a model.
HARVESTED_EXP20C_25PCT_MASKS: dict[str, dict[str, list[int]]] = {
    "falcon3_3b_inst": {
        "shortgpt_bi": [11, 10, 12, 9, 8, 14],
        "wt2_kld_greedy": [10, 11, 12, 8, 13, 9],
        "mchi_det_greedy": [6, 17, 20, 16, 10, 7],
        "two_axis_greedy": [16, 11, 10, 17, 9, 8],
    },
    "llama32_3b_inst": {
        "shortgpt_bi": [22, 21, 23, 20, 24, 18, 25],
        "wt2_kld_greedy": [8, 22, 17, 23, 9, 18, 19],
        "mchi_det_greedy": [17, 26, 22, 18, 23, 25, 15],
        "two_axis_greedy": [17, 22, 23, 9, 10, 18, 11],
    },
    "qwen25_3b_inst": {
        "shortgpt_bi": [21, 22, 23, 20, 19, 24, 25, 2, 29],
        "wt2_kld_greedy": [21, 20, 19, 22, 23, 18, 17, 3, 16],
        "mchi_det_greedy": [13, 6, 29, 34, 28, 9, 23, 22, 30],
        "two_axis_greedy": [17, 3, 16, 7, 29, 28, 22, 23, 21],
    },
    "smollm3_3b": {
        "shortgpt_bi": [31, 32, 27, 28, 29, 26, 30, 33, 25],
        "wt2_kld_greedy": [13, 14, 12, 11, 27, 32, 20, 15, 16],
        "mchi_det_greedy": [2, 24, 31, 29, 16, 28, 30, 6, 7],
        "two_axis_greedy": [16, 32, 26, 6, 9, 29, 27, 15, 12],
    },
    "llama31_8b_inst": {
        "shortgpt_bi": [25, 24, 26, 27, 23, 28, 22, 20],
        "wt2_kld_greedy": [10, 25, 11, 19, 26, 12, 28, 9],
        "mchi_det_greedy": [20, 25, 28, 19, 3, 24, 26, 23],
        "two_axis_greedy": [25, 19, 26, 10, 20, 9, 28, 23],
    },
    "olmo2_7b_inst": {
        "shortgpt_bi": [26, 27, 28, 25, 24, 23, 29, 30],
        "wt2_kld_greedy": [12, 28, 13, 23, 4, 19, 26, 22],
        "mchi_det_greedy": [13, 24, 26, 25, 29, 23, 27, 2],
        "two_axis_greedy": [14, 26, 25, 13, 27, 2, 15, 7],
    },
    "qwen3_4b_inst": {
        "shortgpt_bi": [31, 30, 32, 27, 28, 25, 26, 33, 29],
        "wt2_kld_greedy": [17, 16, 18, 2, 15, 14, 26, 32, 3],
        "mchi_det_greedy": [34, 28, 7, 26, 25, 31, 18, 11, 27],
        "two_axis_greedy": [28, 16, 25, 2, 26, 3, 18, 32, 14],
    },
    "qwen3_8b": {
        "shortgpt_bi": [28, 31, 27, 25, 30, 26, 20, 32, 33],
        "wt2_kld_greedy": [20, 2, 16, 15, 21, 17, 18, 30, 14],
        "mchi_det_greedy": [9, 34, 2, 28, 26, 25, 31, 11, 7],
        "two_axis_greedy": [2, 11, 26, 25, 18, 30, 7, 32, 16],
    },
}


# ---------------------------------------------------------------------------
# Part A — Two New Selectors: `sleb_bi_greedy` & `mchi_det_greedy_prot_l2`
# ---------------------------------------------------------------------------

def _jaccard(a: Sequence[int], b: Sequence[int]) -> float:
    sa, sb = set(int(x) for x in a), set(int(x) for x in b)
    if not sa and not sb:
        return 1.0
    return float(len(sa & sb) / max(1, len(sa | sb)))


def select_sleb_bi_greedy(
    model: nn.Module,
    tokenizer: Any,
    *,
    wt2_texts: Sequence[str],
    device: torch.device,
    k_15: int | None = None,
    k_25: int | None = None,
    fast_ref_cache: Mapping[str, Any] | None = None,
    prebuilt_mchi_inputs: Mapping[str, Any] | None = None,
    base_mchi_det: float | None = None,
) -> dict[str, Any]:
    """Iterative greedy ShortGPT Block Influence (`sleb_bi_greedy`).

    At each step `t = 1..k_25`, recomputes `BI(l) = 1 - mean cos(h_in^l, h_out^l)`
    across all remaining candidate layers `l in {1..L-2} \\ chosen` under the active
    pruned network (`bypass_layers_ctx(model, chosen)`) on the exact same WikiText-2
    calibration texts used by `exp20c_circuit_pruning.py`, and prunes the remaining
    layer with lowest current BI (tie-breaking deterministically by ascending layer index).
    """
    t0 = time.time()
    n_L = len(_get_decoder_layers(model))
    default_k15, default_k25 = compute_prune_counts(n_L)
    k15 = default_k15 if k_15 is None else int(k_15)
    k25 = default_k25 if k_25 is None else int(k_25)
    candidates = list(range(1, n_L - 1))
    k15 = min(k15, len(candidates))
    k25 = min(k25, len(candidates))

    chosen: list[int] = []
    trace: list[dict[str, Any]] = []
    oneshot_order: list[int] = []

    for step in range(1, k25 + 1):
        t_st = time.time()
        rem = [i for i in candidates if i not in chosen]
        with bypass_layers_ctx(model, sorted(chosen)):
            bi_cur = compute_shortgpt_bi_scores(model, tokenizer, wt2_texts, device=device)

        if step == 1:
            oneshot_order = sorted(candidates, key=lambda l: (float(bi_cur[l]), int(l)))[:k25]

        best_i = min(rem, key=lambda l: (float(bi_cur[l]), int(l)))
        chosen.append(int(best_i))

        entry: dict[str, Any] = {
            "step": int(step),
            "chosen_layer": int(best_i),
            "chosen_bi": float(bi_cur[best_i]),
            "pruned_set": list(chosen),
            "remaining_bi_scores": {str(l): float(bi_cur[l]) for l in rem},
            "step_elapsed_sec": round(time.time() - t_st, 3),
        }

        # Optional passive telemetry (never used for selection)
        if fast_ref_cache is not None or prebuilt_mchi_inputs is not None:
            with bypass_layers_ctx(model, sorted(chosen)):
                if fast_ref_cache is not None:
                    ko = fast_wt2_kld_score(model, fast_ref_cache, device)
                    entry["cum_fast_wt2_kld"] = float(ko["fast_wt2_kld"])
                    entry["cum_fast_wt2_ppl"] = float(ko["fast_wt2_ppl"])
                if prebuilt_mchi_inputs is not None:
                    mo = fast_mchi_det_score(model, tokenizer, prebuilt_mchi_inputs, device)
                    entry["cum_fast_mchi_det"] = float(mo["mchi_det"])
                    if base_mchi_det is not None:
                        entry["cum_mchi_det_drop"] = float(base_mchi_det - mo["mchi_det"])

        trace.append(entry)

    elapsed = round(time.time() - t0, 2)
    return {
        "method": "sleb_bi_greedy",
        "n_layers": int(n_L),
        "candidate_layers": candidates,
        "order_k25": list(chosen),
        "layers_15": list(chosen[:k15]),
        "layers_25": list(chosen[:k25]),
        "oneshot_bi_order_k25": oneshot_order,
        "differs_from_oneshot_15": set(chosen[:k15]) != set(oneshot_order[:k15]),
        "differs_from_oneshot_25": set(chosen[:k25]) != set(oneshot_order[:k25]),
        "differs_from_oneshot_order": chosen != oneshot_order,
        "jaccard_vs_oneshot_15": round(_jaccard(chosen[:k15], oneshot_order[:k15]), 4),
        "jaccard_vs_oneshot_25": round(_jaccard(chosen[:k25], oneshot_order[:k25]), 4),
        "selection_elapsed_sec": elapsed,
        "greedy_trace": trace,
    }


def select_mchi_det_greedy_prot_l2(
    model: nn.Module,
    tokenizer: Any,
    *,
    prebuilt_mchi_inputs: Mapping[str, Any],
    device: torch.device,
    k_15: int | None = None,
    k_25: int | None = None,
    base_mchi_out: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """100% zero-data penultimate-protected `mchi_det_greedy_prot_l2`.

    Candidate pool is strictly restricted to `{1..L-3}`, protecting layer `0`,
    penultimate layer `L-2`, and final layer `L-1`. Uses ZERO calibration prose,
    ZERO WikiText-2 KLD, and ZERO benchmark data — purely synthetic `fast_mchi_det_score`.
    """
    t0 = time.time()
    n_L = len(_get_decoder_layers(model))
    if n_L < 4:
        raise ValueError(f"Model with L={n_L} layers is too shallow for penultimate protection (need L>=4)")
    default_k15, default_k25 = compute_prune_counts(n_L)
    k15 = default_k15 if k_15 is None else int(k_15)
    k25 = default_k25 if k_25 is None else int(k_25)

    # Strictly protect 0, L-2, and L-1!
    candidates = list(range(1, n_L - 2))
    k15 = min(k15, len(candidates))
    k25 = min(k25, len(candidates))

    base_out = (
        dict(base_mchi_out)
        if base_mchi_out is not None
        else fast_mchi_det_score(model, tokenizer, prebuilt_mchi_inputs, device)
    )
    base_score = float(base_out["mchi_det"])

    mchi_cache: dict[frozenset[int], dict[str, float]] = {frozenset(): base_out}

    def _eval_mchi(layer_set: frozenset[int]) -> dict[str, float]:
        if layer_set not in mchi_cache:
            with bypass_layers_ctx(model, sorted(layer_set)):
                mchi_cache[layer_set] = fast_mchi_det_score(
                    model, tokenizer, prebuilt_mchi_inputs, device
                )
        return mchi_cache[layer_set]

    chosen: list[int] = []
    trace: list[dict[str, Any]] = []
    for step in range(1, k25 + 1):
        t_st = time.time()
        rem = [i for i in candidates if i not in chosen]
        best_i: int | None = None
        best_drop = float("inf")
        for i in rem:
            cand_set = frozenset(chosen + [i])
            m_val = float(_eval_mchi(cand_set)["mchi_det"])
            drop_val = base_score - m_val
            if drop_val < best_drop:
                best_drop = drop_val
                best_i = i
        assert best_i is not None
        chosen.append(int(best_i))
        cur_mchi = _eval_mchi(frozenset(chosen))
        trace.append({
            "step": int(step),
            "chosen_layer": int(best_i),
            "pruned_set": list(chosen),
            "cum_fast_mchi_det": float(cur_mchi["mchi_det"]),
            "cum_mchi_det_drop": float(base_score - float(cur_mchi["mchi_det"])),
            "step_elapsed_sec": round(time.time() - t_st, 2),
        })

    # Safety invariant assertion: protected layers must never appear
    protected = {0, n_L - 2, n_L - 1}
    assert protected.isdisjoint(chosen), f"Protected layers violated: {protected & set(chosen)}"

    return {
        "method": "mchi_det_greedy_prot_l2",
        "n_layers": int(n_L),
        "protected_layers": sorted(protected),
        "candidate_layers": candidates,
        "order_k25": list(chosen),
        "layers_15": list(chosen[:k15]),
        "layers_25": list(chosen[:k25]),
        "intact_fast_mchi_det": base_out,
        "unique_mchi_evals": len(mchi_cache),
        "selection_elapsed_sec": round(time.time() - t0, 2),
        "greedy_trace": trace,
    }


# ---------------------------------------------------------------------------
# Pure-PyTorch Zero-Dependency LoRA (`fp16/bf16` Frozen Base + `fp32` Adapters)
# ---------------------------------------------------------------------------

class LoRALinear(nn.Module):
    """Minimal, zero-dependency pure-PyTorch LoRA wrapper for `nn.Linear`.

    Keeps frozen `base` weights in native compute dtype (`float16` on T4 / `bfloat16` on L40S)
    while keeping trainable `lora_A`, `lora_B` strictly in `float32` so gradients and AdamW
    updates are numerically stable without `peft` or `bitsandbytes`.
    """

    def __init__(
        self,
        base: nn.Linear,
        *,
        r: int = 16,
        alpha: float = 32.0,
        generator: torch.Generator | None = None,
    ) -> None:
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError(f"LoRALinear expects nn.Linear, got {type(base).__name__}")
        if r <= 0:
            raise ValueError(f"LoRA rank r must be > 0, got {r}")
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = float(alpha) / float(r)

        dev = base.weight.device
        # Standard LoRA Kaiming uniform init on CPU generator for exact CPU/CUDA reproducibility
        a_init = torch.empty((self.r, base.in_features), dtype=torch.float32, device="cpu")
        bound = 1.0 / math.sqrt(max(1, base.in_features))
        if generator is not None:
            a_init.uniform_(-bound, bound, generator=generator)
        else:
            nn.init.kaiming_uniform_(a_init, a=math.sqrt(5))
        self.lora_A = nn.Parameter(a_init.to(device=dev))
        self.lora_B = nn.Parameter(
            torch.zeros((base.out_features, self.r), dtype=torch.float32, device=dev)
        )

    def forward(self, x: Tensor) -> Tensor:
        base_out = self.base(x)
        # Compute adapter strictly in float32, then cast residual back to base_out.dtype
        lora_out = F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.scaling
        return base_out + lora_out.to(dtype=base_out.dtype)

    @torch.no_grad()
    def merge_into_base(self) -> nn.Linear:
        """Fold `(B @ A) * scaling` into `base.weight` in float32 before single cast back."""
        delta = (self.lora_B.detach().float() @ self.lora_A.detach().float()) * self.scaling
        merged = (self.base.weight.detach().float() + delta).to(dtype=self.base.weight.dtype)
        self.base.weight.data.copy_(merged)
        return self.base


def inject_lora_adapters(
    model: nn.Module,
    *,
    target_modules: Sequence[str] = LORA_TARGET_MODULES,
    r: int = 16,
    alpha: float = 32.0,
    seed: int = HEAL_INIT_SEED,
) -> list[tuple[nn.Module, str, LoRALinear]]:
    """Freeze all base params and wrap target `nn.Linear` projections in active decoder layers."""
    for p in model.parameters():
        p.requires_grad_(False)

    target_set = set(target_modules)
    layers = _get_decoder_layers(model)
    handles: list[tuple[nn.Module, str, LoRALinear]] = []

    # Deterministic CPU generator so LoRA initialization is identical across CPU and CUDA
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))

    for layer in layers:
        if isinstance(layer, _BypassLayer):
            continue
        # Collect targets first to avoid mutating child dicts while iterating
        to_wrap: list[tuple[nn.Module, str, nn.Linear]] = []
        for parent in layer.modules():
            for child_name, child in list(parent._modules.items()):
                if child_name in target_set and isinstance(child, nn.Linear):
                    to_wrap.append((parent, child_name, child))
        for parent, child_name, lin in to_wrap:
            wrapper = LoRALinear(lin, r=r, alpha=alpha, generator=gen)
            setattr(parent, child_name, wrapper)
            handles.append((parent, child_name, wrapper))

    return handles


def merge_and_unwrap_lora(
    handles: Sequence[tuple[nn.Module, str, LoRALinear]],
    *,
    merge: bool = True,
) -> None:
    """Optionally merge LoRA deltas into base `nn.Linear` and remove all `LoRALinear` wrappers."""
    for parent, attr_name, wrapper in handles:
        base_lin = wrapper.merge_into_base() if merge else wrapper.base
        setattr(parent, attr_name, base_lin)


# ---------------------------------------------------------------------------
# Bit-for-Bit Exact Weight Snapshot & Restoration (Low CPU RAM on Colab T4!)
# ---------------------------------------------------------------------------

class WeightSnapshot:
    """Exact (`0.0` drift) backup/restore of decoder-layer target `nn.Linear` weights.

    Stores weights in CPU RAM when total size <= `ram_threshold_bytes` (default 128 MiB)
    and automatically spills per-layer `.pt` files to a local `TemporaryDirectory` for
    large models, keeping peak CPU RAM overhead <= ~150 MiB (critical for 12.6 GiB Colab T4!).
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        target_modules: Sequence[str] = LORA_TARGET_MODULES,
        ram_threshold_bytes: int = 128 * 1024 * 1024,
    ) -> None:
        self.target_set = set(target_modules)
        self._tmpdir: tempfile.TemporaryDirectory[str] | None = None
        self._mem_backup: dict[int, dict[str, Tensor]] = {}
        self._disk_files: dict[int, Path] = {}
        self.mode: str = "memory"
        self.n_tensors: int = 0
        self.total_bytes: int = 0

        layers = _get_decoder_layers(model)
        per_layer_mods: list[tuple[int, list[tuple[str, nn.Linear]]]] = []
        total_b = 0
        for li, layer in enumerate(layers):
            if isinstance(layer, _BypassLayer):
                raise RuntimeError("WeightSnapshot must be created outside bypass_layers_ctx")
            mods: list[tuple[str, nn.Linear]] = []
            for mod_name, mod in layer.named_modules():
                leaf = mod_name.split(".")[-1]
                if isinstance(mod, LoRALinear):
                    raise RuntimeError("WeightSnapshot must be created before LoRA injection")
                if leaf in self.target_set and isinstance(mod, nn.Linear):
                    mods.append((mod_name, mod))
                    total_b += int(mod.weight.numel() * mod.weight.element_size())
            per_layer_mods.append((li, mods))

        self.total_bytes = int(total_b)
        use_disk = total_b > int(ram_threshold_bytes)
        if use_disk:
            self.mode = "disk"
            self._tmpdir = tempfile.TemporaryDirectory(prefix="exp20d_wsnap_")
            tmp_path = Path(self._tmpdir.name)
            for li, mods in per_layer_mods:
                if not mods:
                    continue
                layer_state = {name: mod.weight.detach().cpu().clone() for name, mod in mods}
                fpath = tmp_path / f"layer_{li:03d}.pt"
                torch.save(layer_state, fpath)
                self._disk_files[li] = fpath
                self.n_tensors += len(layer_state)
                del layer_state
        else:
            self.mode = "memory"
            for li, mods in per_layer_mods:
                if not mods:
                    continue
                self._mem_backup[li] = {name: mod.weight.detach().cpu().clone() for name, mod in mods}
                self.n_tensors += len(mods)

    def _load_layer_state(self, li: int) -> dict[str, Tensor]:
        if self.mode == "memory":
            return self._mem_backup.get(li, {})
        fpath = self._disk_files.get(li)
        if fpath is None:
            return {}
        return torch.load(fpath, map_location="cpu", weights_only=True)

    @torch.no_grad()
    def restore(self, model: nn.Module) -> float:
        """Restore exact original weights and return max absolute restoration drift (must be `0.0`)."""
        layers = _get_decoder_layers(model)
        max_drift = 0.0
        for li, layer in enumerate(layers):
            if isinstance(layer, _BypassLayer):
                raise RuntimeError("WeightSnapshot.restore must be called outside bypass_layers_ctx")
            saved_state = self._load_layer_state(li)
            if not saved_state:
                continue
            mod_map = dict(layer.named_modules())
            for mod_name, saved_w in saved_state.items():
                mod = mod_map[mod_name]
                if not isinstance(mod, nn.Linear):
                    raise RuntimeError(f"Expected unwrapped nn.Linear at L{li}.{mod_name}, got {type(mod).__name__}")
                mod.weight.data.copy_(saved_w.to(device=mod.weight.device, dtype=mod.weight.dtype))
                diff = float((mod.weight.detach().cpu() - saved_w).abs().max().item())
                if diff > max_drift:
                    max_drift = diff
            if self.mode == "disk":
                del saved_state
        return float(max_drift)

    @torch.no_grad()
    def max_abs_diff(self, model: nn.Module) -> float:
        """Compute current max absolute difference vs the clean snapshot (without mutating model)."""
        layers = _get_decoder_layers(model)
        max_diff = 0.0
        for li, layer in enumerate(layers):
            if isinstance(layer, _BypassLayer):
                continue
            saved_state = self._load_layer_state(li)
            if not saved_state:
                continue
            mod_map = dict(layer.named_modules())
            for mod_name, saved_w in saved_state.items():
                mod = mod_map[mod_name]
                cur_w = mod.base.weight if isinstance(mod, LoRALinear) else mod.weight
                diff = float((cur_w.detach().cpu() - saved_w).abs().max().item())
                if diff > max_diff:
                    max_diff = diff
            if self.mode == "disk":
                del saved_state
        return float(max_diff)

    def cleanup(self) -> None:
        self._mem_backup.clear()
        self._disk_files.clear()
        if self._tmpdir is not None:
            self._tmpdir.cleanup()
            self._tmpdir = None

    def __enter__(self) -> "WeightSnapshot":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.cleanup()


# ---------------------------------------------------------------------------
# WikiText-2 Train Split Loader (Strictly Disjoint from Validation / Test!)
# ---------------------------------------------------------------------------

def build_wt2_train_chunks(
    tokenizer: Any,
    *,
    seq_len: int = 512,
    n_chunks_needed: int = 800,
    seed: int = HEAL_DATA_SEED,
    dry: bool = False,
) -> list[list[int]]:
    """Build deterministic shuffled `seq_len`-token chunks strictly from WikiText-2 `train` split.

    Strictly disjoint from WikiText-2 `validation` (used by WT2-PPL, Token-KLD, ShortGPT BI,
    and Passkey haystacks) and contains zero GSM8K/ARC/Passkey benchmark data.
    """
    seq_len = int(seq_len)
    n_need = max(1, int(n_chunks_needed))
    rng = random.Random(int(seed))

    if dry:
        base_sentences = [
            "The quick brown fox jumps over the lazy dog while computing modular sums accurately.",
            "Modern transformer layers apply rotary positional embeddings across multi-head attention.",
            "Structured pruning removes redundant residual blocks while preserving sparse circuits.",
            "Lightweight low-rank adaptation recovers next-token calibration on natural language prose.",
        ]
        stream: list[int] = []
        target_toks = max(n_need * seq_len, 4 * seq_len)
        idx = 0
        while len(stream) < target_toks:
            s = base_sentences[idx % len(base_sentences)]
            stream.extend(tokenizer.encode(s, add_special_tokens=False))
            idx += 1
        chunks = [stream[i : i + seq_len] for i in range(0, len(stream) - seq_len + 1, seq_len)]
        rng.shuffle(chunks)
        return chunks

    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    texts = [
        r["text"].strip()
        for r in ds
        if isinstance(r.get("text"), str) and len(r["text"].strip()) > 0
    ]

    # Tokenize in batches so we get full coverage of WT2 train without HF single-string max_len warnings
    stream_ids: list[int] = []
    eos_id = getattr(tokenizer, "eos_token_id", None)
    sep_ids = [int(eos_id)] if isinstance(eos_id, int) else []

    batch_size_str = 256
    for i0 in range(0, len(texts), batch_size_str):
        batch = texts[i0 : i0 + batch_size_str]
        for txt in batch:
            ids = tokenizer.encode(txt, add_special_tokens=False)
            if ids:
                stream_ids.extend(ids)
                if sep_ids:
                    stream_ids.extend(sep_ids)

    n_full = len(stream_ids) // seq_len
    if n_full == 0:
        raise ValueError("WikiText-2 train split produced 0 full chunks")
    chunks = [stream_ids[i * seq_len : (i + 1) * seq_len] for i in range(n_full)]
    rng.shuffle(chunks)
    return chunks


def heal_dataset_label(heal_mix: str, *, dry: bool = False) -> str:
    """Return canonical dataset provenance string for a given `--heal-mix`."""
    if heal_mix not in HEAL_MIX_CHOICES:
        raise ValueError(f"Unsupported heal_mix={heal_mix!r}; expected one of {HEAL_MIX_CHOICES}")
    if dry:
        return (
            "dry_synthetic_gsm8k_wt2_50_50_train"
            if heal_mix == "gsm8k_wt2"
            else "dry_synthetic_train"
        )
    if heal_mix == "gsm8k_wt2":
        return "50% openai/gsm8k:main:train + 50% Salesforce/wikitext:wikitext-2-raw-v1:train"
    return "Salesforce/wikitext:wikitext-2-raw-v1:train"


def build_gsm8k_train_chunks(
    tokenizer: Any,
    *,
    seq_len: int = 512,
    n_chunks_needed: int = 400,
    seed: int = HEAL_DATA_SEED,
    dry: bool = False,
) -> list[list[int]]:
    """Build deterministic shuffled `seq_len`-token chunks strictly from GSM8K `train` split.

    Loads strictly HuggingFace `openai/gsm8k` (`main`, `train` split — 7,473 examples, 100%
    disjoint from held-out `test` split), formatted as `"Question: {question}\\nAnswer: {answer}\\n"`.
    """
    seq_len = int(seq_len)
    n_need = max(1, int(n_chunks_needed))
    rng = random.Random(int(seed))

    if dry:
        base_math = [
            "Question: A shop sells 4 bags with 3 apples each. How many apples in total?\n"
            "Answer: Multiply 4 * 3 = 12 apples altogether. #### 1 2\n",
            "Question: Maya read 9 pages on Monday and 6 pages on Tuesday. How many pages total?\n"
            "Answer: Add 9 + 6 = 15 pages altogether. #### 1 5\n",
            "Question: Liam had 8 marbles and gave 5 marbles to a friend. How many remain?\n"
            "Answer: Subtract 8 - 5 = 3 marbles remaining. #### 3\n",
            "Question: Split 7 plus 2 cookies equally among 3 friends. How many cookies each?\n"
            "Answer: First 7 + 2 = 9 then 9 / 3 = 3 cookies each. #### 3\n",
        ]
        stream: list[int] = []
        target_toks = max(n_need * seq_len, 4 * seq_len)
        idx = 0
        while len(stream) < target_toks:
            s = base_math[idx % len(base_math)]
            stream.extend(tokenizer.encode(s, add_special_tokens=False))
            idx += 1
        chunks = [stream[i : i + seq_len] for i in range(0, len(stream) - seq_len + 1, seq_len)]
        rng.shuffle(chunks)
        return chunks

    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split="train")
    texts: list[str] = []
    for r in ds:
        q = str(r.get("question", "")).strip()
        a = str(r.get("answer", "")).strip()
        if q and a:
            texts.append(f"Question: {q}\nAnswer: {a}\n")
    if not texts:
        raise ValueError("GSM8K train split produced 0 valid examples")

    # Shuffle examples deterministically before packing so adjacent examples are well-mixed
    rng.shuffle(texts)

    stream_ids: list[int] = []
    eos_id = getattr(tokenizer, "eos_token_id", None)
    sep_ids = [int(eos_id)] if isinstance(eos_id, int) else []

    batch_size_str = 256
    for i0 in range(0, len(texts), batch_size_str):
        batch = texts[i0 : i0 + batch_size_str]
        for txt in batch:
            ids = tokenizer.encode(txt, add_special_tokens=False)
            if ids:
                stream_ids.extend(ids)
                if sep_ids:
                    stream_ids.extend(sep_ids)

    n_full = len(stream_ids) // seq_len
    if n_full == 0:
        raise ValueError("GSM8K train split produced 0 full chunks")
    chunks = [stream_ids[i * seq_len : (i + 1) * seq_len] for i in range(n_full)]
    rng.shuffle(chunks)
    return chunks


def build_heal_train_chunks(
    tokenizer: Any,
    *,
    heal_mix: str = "wt2",
    seq_len: int = 512,
    n_chunks_needed: int = 800,
    seed: int = HEAL_DATA_SEED,
    dry: bool = False,
) -> tuple[list[list[int]], dict[str, Any]]:
    """Build deterministic healing chunks according to `heal_mix` (`wt2` or `gsm8k_wt2`).

    - `wt2`: 100% WikiText-2 `train` split (bit-for-bit identical to `build_wt2_train_chunks`).
    - `gsm8k_wt2`: Exact 50/50 alternating chunks `[gsm8k_0, wt2_0, gsm8k_1, wt2_1, ...]`
      from `openai/gsm8k` (`main`, `train`) and `Salesforce/wikitext` (`wikitext-2-raw-v1`,
      `train`), preserving the exact same step and token budget as `wt2`.
    """
    if heal_mix not in HEAL_MIX_CHOICES:
        raise ValueError(f"Unsupported heal_mix={heal_mix!r}; expected one of {HEAL_MIX_CHOICES}")

    seq_len = int(seq_len)
    n_need = max(1, int(n_chunks_needed))

    if heal_mix == "wt2":
        wt2_chunks = build_wt2_train_chunks(
            tokenizer,
            seq_len=seq_len,
            n_chunks_needed=n_need,
            seed=seed,
            dry=dry,
        )
        meta: dict[str, Any] = {
            "heal_mix": "wt2",
            "dataset": heal_dataset_label("wt2", dry=dry),
            "interleave_pattern": "wt2_only",
            "n_total_chunks": len(wt2_chunks),
            "n_gsm8k_pool_chunks": 0,
            "n_wt2_pool_chunks": len(wt2_chunks),
            "n_gsm8k_stream_chunks": 0,
            "n_wt2_stream_chunks": len(wt2_chunks),
            "gsm8k_chunk_fraction": 0.0,
            "wt2_chunk_fraction": 1.0,
        }
        return wt2_chunks, meta

    n_half = max(1, (n_need + 1) // 2)
    gsm8k_chunks = build_gsm8k_train_chunks(
        tokenizer,
        seq_len=seq_len,
        n_chunks_needed=n_half,
        seed=seed,
        dry=dry,
    )
    wt2_chunks = build_wt2_train_chunks(
        tokenizer,
        seq_len=seq_len,
        n_chunks_needed=n_half,
        seed=seed,
        dry=dry,
    )

    n_pairs = max(n_half, min(len(gsm8k_chunks), len(wt2_chunks)))
    interleaved: list[list[int]] = []
    for i in range(n_pairs):
        interleaved.append(gsm8k_chunks[i % len(gsm8k_chunks)])
        interleaved.append(wt2_chunks[i % len(wt2_chunks)])

    meta = {
        "heal_mix": "gsm8k_wt2",
        "dataset": heal_dataset_label("gsm8k_wt2", dry=dry),
        "interleave_pattern": "alternating_gsm8k_wt2_50_50",
        "n_total_chunks": len(interleaved),
        "n_gsm8k_pool_chunks": len(gsm8k_chunks),
        "n_wt2_pool_chunks": len(wt2_chunks),
        "n_gsm8k_stream_chunks": n_pairs,
        "n_wt2_stream_chunks": n_pairs,
        "gsm8k_chunk_fraction": 0.5,
        "wt2_chunk_fraction": 0.5,
    }
    return interleaved, meta


# ---------------------------------------------------------------------------
# Part B — Lightweight Post-Pruning LoRA Recovery Healing Loop
# ---------------------------------------------------------------------------

def run_lora_recovery_healing(
    model: nn.Module,
    *,
    pruned_layers: Sequence[int],
    train_chunks: Sequence[Sequence[int]],
    device: torch.device,
    steps: int = 200,
    grad_accum: int = 4,
    batch_size: int = 1,
    lr: float = 2e-4,
    weight_decay: float = 0.0,
    grad_clip: float = 1.0,
    lora_r: int = 16,
    lora_alpha: float = 32.0,
    target_modules: Sequence[str] = LORA_TARGET_MODULES,
    init_seed: int = HEAL_INIT_SEED,
    grad_checkpointing: bool = False,
    heal_mix: str = "wt2",
) -> dict[str, Any]:
    """Heal a 25%-pruned model with pure-PyTorch fp32 LoRA, merge into base weights, and unwrap.

    Leaves `model` unwrapped (plain `nn.Linear` with merged healed weights) and in `.eval()` mode,
    with `bypass_layers_ctx` cleanly exited so the caller can immediately evaluate under
    `_evaluate_pruned_checkpoint(...)` and then call `WeightSnapshot.restore(model)` for exact
    `0.0` drift restoration before the next method.
    """
    if heal_mix not in HEAL_MIX_CHOICES:
        raise ValueError(f"Unsupported heal_mix={heal_mix!r}; expected one of {HEAL_MIX_CHOICES}")
    t0 = time.time()
    pruned_sorted = sorted(set(int(i) for i in pruned_layers))
    if not train_chunks:
        raise ValueError("train_chunks must be non-empty")

    steps = max(1, int(steps))
    grad_accum = max(1, int(grad_accum))
    batch_size = max(1, int(batch_size))
    seq_len = len(train_chunks[0])

    # Determine base compute dtype for optional CUDA fp16 dynamic GradScaler
    base_dtype = next(model.parameters()).dtype
    use_cuda_fp16_scaler = (device.type == "cuda") and (base_dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024.0, enabled=use_cuda_fp16_scaler)

    prev_use_cache = getattr(model.config, "use_cache", True) if hasattr(model, "config") else True
    handles: list[tuple[nn.Module, str, LoRALinear]] = []
    gc_enabled = False
    merged_ok = False

    loss_curve: list[float] = []
    grad_norms: list[float] = []
    n_nan_steps = 0
    n_skipped_steps = 0
    train_tokens = 0
    n_lora_params = 0
    n_lora_modules = 0
    warmup_steps = min(10, steps // 10) if steps >= 20 else 0

    try:
        with bypass_layers_ctx(model, pruned_sorted):
            handles = inject_lora_adapters(
                model,
                target_modules=target_modules,
                r=lora_r,
                alpha=lora_alpha,
                seed=init_seed,
            )
            lora_params = [p for _, _, mod in handles for p in (mod.lora_A, mod.lora_B)]
            n_lora_modules = len(handles)
            n_lora_params = int(sum(p.numel() for p in lora_params))
            if n_lora_params == 0:
                raise RuntimeError("No LoRA parameters were injected into active decoder layers")

            if hasattr(model, "config"):
                model.config.use_cache = False

            if grad_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
                model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
                if hasattr(model, "enable_input_require_grads"):
                    model.enable_input_require_grads()
                gc_enabled = True

            model.train()
            optimizer = torch.optim.AdamW(
                lora_params,
                lr=float(lr),
                weight_decay=float(weight_decay),
            )

            def _lr_multiplier(step_idx: int) -> float:
                if warmup_steps > 0 and step_idx < warmup_steps:
                    return float(step_idx + 1) / float(warmup_steps)
                denom = max(1, steps - warmup_steps)
                prog = min(1.0, max(0.0, float(step_idx - warmup_steps) / float(denom)))
                return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

            n_avail = len(train_chunks)
            chunk_cursor = 0

            for step_idx in range(steps):
                cur_lr = float(lr) * _lr_multiplier(step_idx)
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr

                optimizer.zero_grad(set_to_none=True)
                step_loss_sum = 0.0
                micro_ok = True

                for _micro in range(grad_accum):
                    batch_seqs = [
                        train_chunks[(chunk_cursor + bi) % n_avail]
                        for bi in range(batch_size)
                    ]
                    chunk_cursor += batch_size

                    inp = torch.tensor(batch_seqs, dtype=torch.long, device=device)
                    targets = inp[:, 1:].contiguous()
                    train_tokens += int(targets.numel())

                    logits = model(input_ids=inp, use_cache=False).logits
                    shift_logits = logits[:, :-1, :].float()
                    loss = F.cross_entropy(
                        shift_logits.reshape(-1, shift_logits.shape[-1]),
                        targets.reshape(-1),
                    )
                    del logits, shift_logits

                    loss_val = float(loss.detach().item())
                    if not math.isfinite(loss_val):
                        micro_ok = False
                        n_nan_steps += 1
                        break

                    step_loss_sum += loss_val
                    scaled_loss = scaler.scale(loss / float(grad_accum))
                    scaled_loss.backward()
                    del loss, scaled_loss

                if not micro_ok:
                    optimizer.zero_grad(set_to_none=True)
                    n_skipped_steps += 1
                    continue

                if use_cuda_fp16_scaler:
                    scaler.unscale_(optimizer)

                # Explicit finite gradient guard before clipping & stepping
                grads_finite = True
                for p in lora_params:
                    if p.grad is not None and not bool(torch.isfinite(p.grad).all().item()):
                        grads_finite = False
                        break

                if not grads_finite:
                    n_nan_steps += 1
                    n_skipped_steps += 1
                    if use_cuda_fp16_scaler:
                        # Let GradScaler back off its scale cleanly
                        scaler.step(optimizer)
                        scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    continue

                gn = float(torch.nn.utils.clip_grad_norm_(lora_params, float(grad_clip)).item())
                grad_norms.append(gn)
                if use_cuda_fp16_scaler:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()

                loss_curve.append(round(step_loss_sum / float(grad_accum), 5))

            train_elapsed = round(time.time() - t0, 2)

            # Merge trained LoRA adapters into active base Linear weights and unwrap cleanly
            t_merge = time.time()
            merge_and_unwrap_lora(handles, merge=True)
            merged_ok = True
            merge_elapsed = round(time.time() - t_merge, 2)
            del optimizer, lora_params
    finally:
        # On error before merge, unwrap without merging so model never stays half-wrapped
        if handles and not merged_ok:
            merge_and_unwrap_lora(handles, merge=False)
        if gc_enabled:
            if hasattr(model, "disable_input_require_grads"):
                model.disable_input_require_grads()
            if hasattr(model, "gradient_checkpointing_disable"):
                model.gradient_checkpointing_disable()
        if hasattr(model, "config"):
            model.config.use_cache = prev_use_cache
        model.eval()
        _cleanup()

    return {
        "heal_mix": str(heal_mix),
        "lora_r": int(lora_r),
        "lora_alpha": float(lora_alpha),
        "target_modules": list(target_modules),
        "n_lora_modules": int(n_lora_modules),
        "n_lora_params": int(n_lora_params),
        "steps": int(steps),
        "grad_accum": int(grad_accum),
        "batch_size": int(batch_size),
        "seq_len": int(seq_len),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "grad_clip": float(grad_clip),
        "warmup_steps": int(warmup_steps),
        "grad_checkpointing": bool(grad_checkpointing),
        "cuda_fp16_grad_scaler": bool(use_cuda_fp16_scaler),
        "train_tokens": int(train_tokens),
        "initial_loss": float(loss_curve[0]) if loss_curve else float("nan"),
        "final_loss": float(loss_curve[-1]) if loss_curve else float("nan"),
        "min_loss": float(min(loss_curve)) if loss_curve else float("nan"),
        "loss_drop": round(float(loss_curve[0] - loss_curve[-1]), 5) if len(loss_curve) >= 2 else 0.0,
        "loss_curve": loss_curve,
        "n_nan_steps": int(n_nan_steps),
        "n_skipped_steps": int(n_skipped_steps),
        "grad_norm_mean": round(float(np.mean(grad_norms)), 4) if grad_norms else 0.0,
        "grad_norm_max": round(float(np.max(grad_norms)), 4) if grad_norms else 0.0,
        "train_elapsed_sec": float(train_elapsed),
        "merge_elapsed_sec": float(merge_elapsed),
    }


# ---------------------------------------------------------------------------
# Existing Exp 20C-2 Artifact Loader & Mask Resolution
# ---------------------------------------------------------------------------

def discover_existing_exp20c_artifacts(
    existing_dir: Path | None,
    model_key: str,
) -> dict[str, Any]:
    """Recursively locate harvested `ckpt_{model}__*.json` and `model_{model}.json` artifacts."""
    out: dict[str, Any] = {
        "intact_ckpt": None,
        "ckpts_by_method_pct": {},
        "masks_25": {},
        "model_json_path": None,
    }
    if existing_dir is None or not existing_dir.exists():
        return out

    # Search recursively so top-level AWS runs and colab_t4_* subdirectories are all found
    for p in sorted(existing_dir.rglob(f"model_{model_key}.json")):
        try:
            d = json.loads(p.read_text())
        except Exception:
            continue
        out["model_json_path"] = str(p)
        for m, sdata in d.get("selections", {}).items():
            if isinstance(sdata, Mapping) and "layers_25" in sdata:
                out["masks_25"][str(m)] = [int(x) for x in sdata["layers_25"]]
        for ck in d.get("checkpoints", []):
            meth = str(ck.get("method", ""))
            pct = int(ck.get("prune_pct", -1))
            if meth == "intact" and pct == 0:
                out["intact_ckpt"] = ck
            else:
                out["ckpts_by_method_pct"][(meth, pct)] = ck

    # Also pick up standalone ckpt_*.json files if model_*.json wasn't written yet
    for p in sorted(existing_dir.rglob(f"ckpt_{model_key}__*.json")):
        try:
            ck = json.loads(p.read_text())
        except Exception:
            continue
        meth = str(ck.get("method", ""))
        pct = int(ck.get("prune_pct", -1))
        if meth == "intact" and pct == 0 and out["intact_ckpt"] is None:
            out["intact_ckpt"] = ck
        elif (meth, pct) not in out["ckpts_by_method_pct"]:
            out["ckpts_by_method_pct"][(meth, pct)] = ck
        if pct == 25 and meth not in out["masks_25"] and "pruned_layers_ordered" in ck:
            out["masks_25"][meth] = [int(x) for x in ck["pruned_layers_ordered"]]

    return out


def _compute_fallback_mask_25(
    model: nn.Module,
    tokenizer: Any,
    method: str,
    *,
    wt2_texts: Sequence[str],
    wt2_ids: Sequence[int],
    device: torch.device,
    dry: bool,
) -> list[int]:
    """Compute a 25% pruning mask on-the-fly if absent from JSON/registry (e.g., dry mode)."""
    n_L = len(_get_decoder_layers(model))
    k_15, k_25 = compute_prune_counts(n_L)
    candidates = list(range(1, n_L - 1))

    if method == "shortgpt_bi":
        bi = compute_shortgpt_bi_scores(model, tokenizer, wt2_texts, device=device)
        return sorted(candidates, key=lambda l: (float(bi[l]), int(l)))[:k_25]

    if method == "sleb_bi_greedy":
        sel = select_sleb_bi_greedy(model, tokenizer, wt2_texts=wt2_texts, device=device, k_15=k_15, k_25=k_25)
        return list(sel["layers_25"])

    if method == "mchi_det_greedy_prot_l2":
        prebuilt = build_fast_mchi_det_inputs(tokenizer, seed=SELECTION_PROBE_SEED, dry=dry)
        sel = select_mchi_det_greedy_prot_l2(
            model, tokenizer, prebuilt_mchi_inputs=prebuilt, device=device, k_15=k_15, k_25=k_25
        )
        return list(sel["layers_25"])

    if method == "mchi_det_greedy":
        prebuilt = build_fast_mchi_det_inputs(tokenizer, seed=SELECTION_PROBE_SEED, dry=dry)
        base_m = float(fast_mchi_det_score(model, tokenizer, prebuilt, device)["mchi_det"])
        chosen: list[int] = []
        for _ in range(k_25):
            rem = [i for i in candidates if i not in chosen]
            best_i = None
            best_drop = float("inf")
            for i in rem:
                with bypass_layers_ctx(model, sorted(chosen + [i])):
                    val = float(fast_mchi_det_score(model, tokenizer, prebuilt, device)["mchi_det"])
                drop = base_m - val
                if drop < best_drop:
                    best_drop = drop
                    best_i = i
            assert best_i is not None
            chosen.append(int(best_i))
        return chosen

    if method == "wt2_kld_greedy":
        fast_ref = build_fast_wt2_ref_cache(
            model, wt2_ids, device=device, chunk_len=32 if dry else 512, n_chunks=2 if dry else 4, batch_size=2
        )
        try:
            chosen = []
            for _ in range(k_25):
                rem = [i for i in candidates if i not in chosen]
                best_i = None
                best_kld = float("inf")
                for i in rem:
                    with bypass_layers_ctx(model, sorted(chosen + [i])):
                        kval = float(fast_wt2_kld_score(model, fast_ref, device)["fast_wt2_kld"])
                    if kval < best_kld:
                        best_kld = kval
                        best_i = i
                assert best_i is not None
                chosen.append(int(best_i))
            return chosen
        finally:
            release_fast_wt2_ref_cache(fast_ref)

    raise KeyError(f"Cannot resolve 25% mask for unknown method '{method}'")


def compute_healing_deltas(
    before_rec: Mapping[str, Any],
    after_rec: Mapping[str, Any],
    intact_rec: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute exact before-vs-after recovery healing deltas."""
    b_down = float(before_rec["heldout_downstream_mean"])
    a_down = float(after_rec["heldout_downstream_mean"])
    b_ppl = float(before_rec["wt2_ppl"])
    a_ppl = float(after_rec["wt2_ppl"])

    rec_frac = None
    if intact_rec is not None:
        i_down = float(intact_rec["heldout_downstream_mean"])
        gap = i_down - b_down
        if gap > 1e-6:
            rec_frac = round(float((a_down - b_down) / gap), 4)

    return {
        "delta_gsm8k_pp": round(100.0 * (float(after_rec["heldout_gsm8k_acc"]) - float(before_rec["heldout_gsm8k_acc"])), 2),
        "delta_arc_pp": round(100.0 * (float(after_rec["heldout_arc_acc"]) - float(before_rec["heldout_arc_acc"])), 2),
        "delta_passkey_2k_pp": round(100.0 * (float(after_rec["heldout_passkey_2k_acc"]) - float(before_rec["heldout_passkey_2k_acc"])), 2),
        "delta_multikey_3k_pp": round(100.0 * (float(after_rec["heldout_multikey_3k_acc"]) - float(before_rec["heldout_multikey_3k_acc"])), 2),
        "delta_downstream_pp": round(100.0 * (a_down - b_down), 2),
        "delta_downstream_3task_pp": round(
            100.0 * (float(after_rec["heldout_downstream_mean_3task"]) - float(before_rec["heldout_downstream_mean_3task"])), 2
        ),
        "delta_wt2_ppl": round(a_ppl - b_ppl, 3),
        "wt2_ppl_ratio_after_over_before": round(a_ppl / max(b_ppl, 1e-9), 4),
        "delta_token_kld": round(float(after_rec["token_kld"]) - float(before_rec["token_kld"]), 4),
        "delta_mchi_v2": round(float(after_rec["mchi_v2"]) - float(before_rec["mchi_v2"]), 2),
        "delta_mchi_sym": round(float(after_rec["mchi_sym"]) - float(before_rec["mchi_sym"]), 2),
        "delta_mchi_det": round(float(after_rec["mchi_det"]) - float(before_rec["mchi_det"]), 2),
        "recovery_fraction_downstream": rec_frac,
    }


def _compact_metrics_view(rec: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if rec is None:
        return None
    keys = (
        "heldout_gsm8k_acc",
        "heldout_arc_acc",
        "heldout_passkey_2k_acc",
        "heldout_multikey_3k_acc",
        "heldout_downstream_mean",
        "heldout_downstream_mean_3task",
        "wt2_ppl",
        "token_kld",
        "mchi_v2",
        "mchi_sym",
        "mchi_det",
    )
    return {k: float(rec[k]) for k in keys if k in rec and rec[k] is not None}


# ---------------------------------------------------------------------------
# Aggregation & Markdown Summary Renderer
# ---------------------------------------------------------------------------

def build_exp20d_summary_tables(
    part_a_records: Sequence[Mapping[str, Any]],
    healed_records: Sequence[Mapping[str, Any]],
    existing_ref_records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Aggregate Part A (15% & 25%) and Part B (25% Before vs After Healing) cross-model tables."""
    metric_keys = (
        "heldout_gsm8k_acc",
        "heldout_arc_acc",
        "heldout_passkey_2k_acc",
        "heldout_multikey_3k_acc",
        "heldout_downstream_mean",
        "wt2_ppl",
        "token_kld",
        "mchi_v2",
        "mchi_sym",
        "mchi_det",
        "selection_elapsed_sec",
    )

    def _agg_ckpt_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        if not rows:
            return {"n_models": 0}
        out: dict[str, Any] = {
            "n_models": len(rows),
            "models": [str(r["model_key"]) for r in rows],
        }
        for k in metric_keys:
            vals = [float(r[k]) for r in rows if k in r and r[k] is not None]
            out[k] = float(np.mean(vals)) if vals else 0.0
        return out

    part_a_table: dict[str, Any] = {}
    combined_a = list(part_a_records) + list(existing_ref_records)
    part_a_display_methods = (
        "shortgpt_bi",
        "sleb_bi_greedy",
        "wt2_kld_greedy",
        "mchi_det_greedy",
        "mchi_det_greedy_prot_l2",
        "two_axis_greedy",
    )
    for pct in PRUNE_PCTS:
        pct_tbl: dict[str, Any] = {}
        for m in part_a_display_methods:
            m_rows = [r for r in combined_a if r.get("method") == m and int(r.get("prune_pct", -1)) == pct]
            if m_rows:
                pct_tbl[m] = _agg_ckpt_rows(m_rows)
        part_a_table[f"{pct}pct"] = pct_tbl

    # Part B aggregation by method
    part_b_table: dict[str, Any] = {}
    heal_methods_present = list(dict.fromkeys(str(r["method"]) for r in healed_records))
    for m in heal_methods_present:
        m_rows = [r for r in healed_records if str(r["method"]) == m]
        if not m_rows:
            continue
        before_rows = [r["before"] for r in m_rows]
        after_rows = [r["after"] for r in m_rows]
        part_b_table[m] = {
            "n_models": len(m_rows),
            "models": [str(r["model_key"]) for r in m_rows],
            "before": _agg_ckpt_rows(before_rows),
            "after": _agg_ckpt_rows(after_rows),
            "mean_heal_delta_gsm8k_pp": round(float(np.mean([r["healing_deltas"]["delta_gsm8k_pp"] for r in m_rows])), 2),
            "mean_heal_delta_arc_pp": round(float(np.mean([r["healing_deltas"]["delta_arc_pp"] for r in m_rows])), 2),
            "mean_heal_delta_passkey_2k_pp": round(float(np.mean([r["healing_deltas"]["delta_passkey_2k_pp"] for r in m_rows])), 2),
            "mean_heal_delta_multikey_3k_pp": round(float(np.mean([r["healing_deltas"]["delta_multikey_3k_pp"] for r in m_rows])), 2),
            "mean_heal_delta_downstream_pp": round(float(np.mean([r["healing_deltas"]["delta_downstream_pp"] for r in m_rows])), 2),
            "mean_heal_delta_wt2_ppl": round(float(np.mean([r["healing_deltas"]["delta_wt2_ppl"] for r in m_rows])), 3),
            "mean_heal_delta_token_kld": round(float(np.mean([r["healing_deltas"]["delta_token_kld"] for r in m_rows])), 4),
            "mean_heal_delta_mchi_det": round(float(np.mean([r["healing_deltas"]["delta_mchi_det"] for r in m_rows])), 2),
        }

    return {
        "part_a_by_prune_pct": part_a_table,
        "part_b_healed_25pct": part_b_table,
    }


def render_exp20d_markdown(summary: Mapping[str, Any]) -> str:
    tables = summary["tables"]
    heal_mix = str(summary.get("heal_mix", summary.get("heal_config", {}).get("heal_mix", "wt2")))
    mix_desc = (
        "50% GSM8K `train` + 50% WikiText-2 `train` alternating chunks"
        if heal_mix == "gsm8k_wt2"
        else "WikiText-2 `train` split only"
    )
    lines = [
        "# Exp 20D — Pruning Ablations (`sleb_bi_greedy` & `mchi_det_greedy_prot_l2`) + Post-Pruning LoRA Healing",
        f"- Part A Models: `{summary['part_a_models']}` | Part B Heal Models: `{summary['heal_models']}` | Dry: `{summary['dry']}`",
        f"- Eval counts: `GSM8K={summary['eval_counts']['n_gsm']}`, `ARC={summary['eval_counts']['n_arc']}`, "
        f"`Passkey-2K={summary['eval_counts']['n_pk']}`, `MultiKey-3K={summary['eval_counts']['n_mk_pk']}`",
        f"- Healing config: `heal_mix={heal_mix}`, `r={summary['heal_config']['lora_r']}`, `alpha={summary['heal_config']['lora_alpha']}`, "
        f"`steps={summary['heal_config']['steps']}`, `seq_len={summary['heal_config']['seq_len']}`, "
        f"`grad_accum={summary['heal_config']['grad_accum']}`, `bs={summary['heal_config']['batch_size']}`, "
        f"`lr={summary['heal_config']['lr']}` ({mix_desc})",
        "",
    ]

    for pct in PRUNE_PCTS:
        tbl = tables["part_a_by_prune_pct"].get(f"{pct}pct", {})
        if not tbl:
            continue
        lines += [
            f"## Part A — {pct}% Layer Pruning Comparison (Mean Across Available Models)",
            "| Method | N | GSM8K | ARC | PK-2K | MK-3K | Down Mean | WT2-PPL | Token-KLD | M-CHI-v2 | M-CHI-det | Sel (s) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for m, r in tbl.items():
            lines.append(
                f"| `{m}` | `{r['n_models']}` | `{100*r['heldout_gsm8k_acc']:5.1f}%` | `{100*r['heldout_arc_acc']:5.1f}%` | "
                f"`{100*r['heldout_passkey_2k_acc']:5.1f}%` | `{100*r['heldout_multikey_3k_acc']:5.1f}%` | "
                f"`{100*r['heldout_downstream_mean']:5.1f}%` | `{r['wt2_ppl']:6.2f}` | `{r['token_kld']:.4f}` | "
                f"`{r['mchi_v2']:5.1f}` | `{r['mchi_det']:5.1f}` | `{r['selection_elapsed_sec']:.1f}` |"
            )
        lines.append("")

    pb = tables.get("part_b_healed_25pct", {})
    if pb:
        lines += [
            f"## Part B — 25%-Pruned Post-Pruning LoRA Recovery Healing (`heal_mix={heal_mix}`, Before → After, Mean Across Models)",
            "| Method | N | Before Down | After Down | ΔDown | Before GSM | After GSM | Before PPL | After PPL | Before M-CHI-det | After M-CHI-det |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for m, r in pb.items():
            b, a = r["before"], r["after"]
            lines.append(
                f"| `{m}` | `{r['n_models']}` | `{100*b['heldout_downstream_mean']:5.1f}%` | "
                f"`{100*a['heldout_downstream_mean']:5.1f}%` | `{r['mean_heal_delta_downstream_pp']:+5.1f}pp` | "
                f"`{100*b['heldout_gsm8k_acc']:5.1f}%` | `{100*a['heldout_gsm8k_acc']:5.1f}%` | "
                f"`{b['wt2_ppl']:6.2f}` | `{a['wt2_ppl']:6.2f}` | `{b['mchi_det']:5.1f}` | `{a['mchi_det']:5.1f}` |"
            )
        lines.append("")

    if summary["part_a_records"]:
        lines += [
            "## Per-Model Part A Breakdown",
            "| Model | Prune | Method | Layers | GSM8K | ARC | PK-2K | MK-3K | Down Mean | WT2-PPL | Token-KLD | M-CHI-det |",
            "|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in summary["part_a_records"]:
            ls = ",".join(str(x) for x in r["pruned_layers_sorted"]) or "none"
            lines.append(
                f"| `{r['model_key']}` | `{r['prune_pct']}%` | `{r['method']}` | `{ls}` | "
                f"`{100*r['heldout_gsm8k_acc']:5.1f}%` | `{100*r['heldout_arc_acc']:5.1f}%` | "
                f"`{100*r['heldout_passkey_2k_acc']:5.1f}%` | `{100*r['heldout_multikey_3k_acc']:5.1f}%` | "
                f"`{100*r['heldout_downstream_mean']:5.1f}%` | `{r['wt2_ppl']:6.2f}` | "
                f"`{r['token_kld']:.4f}` | `{r['mchi_det']:5.1f}` |"
            )
        lines.append("")

    if summary["healed_records"]:
        lines += [
            "## Per-Model Part B Healing Breakdown (25% Pruned, Before → After)",
            "| Model | Method | Layers | Before→After Down | ΔDown | Before→After GSM | Before→After PPL | Loss (Start→End) | NaN Steps | Restore Drift |",
            "|---|---|---|---|---:|---|---|---|---:|---:|",
        ]
        for r in summary["healed_records"]:
            b, a, hd, tr = r["before"], r["after"], r["healing_deltas"], r["training"]
            ls = ",".join(str(x) for x in r["pruned_layers_sorted"])
            lines.append(
                f"| `{r['model_key']}` | `{r['method']}` | `{ls}` | "
                f"`{100*b['heldout_downstream_mean']:4.1f}%→{100*a['heldout_downstream_mean']:4.1f}%` | "
                f"`{hd['delta_downstream_pp']:+5.1f}pp` | "
                f"`{100*b['heldout_gsm8k_acc']:4.1f}%→{100*a['heldout_gsm8k_acc']:4.1f}%` | "
                f"`{b['wt2_ppl']:5.1f}→{a['wt2_ppl']:5.1f}` | "
                f"`{tr['initial_loss']:.3f}→{tr['final_loss']:.3f}` | `{tr['n_nan_steps']}` | "
                f"`{tr.get('restore_max_abs_drift', 0.0):.1e}` |"
            )
        lines.append("")

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------

def run_exp20d(
    out_dir: Path,
    *,
    part_a_models: Sequence[str],
    heal_models: Sequence[str],
    heal_methods: Sequence[str],
    existing_pruning_dir: Path | None,
    masks_json: Path | None,
    skip_part_a: bool,
    skip_part_b: bool,
    eval_before_healing: bool,
    heal_steps: int,
    heal_seq_len: int,
    heal_grad_accum: int,
    heal_batch_size: int,
    heal_lr: float,
    lora_r: int,
    lora_alpha: float,
    grad_checkpointing: bool,
    n_gsm: int,
    n_arc: int,
    n_pk: int,
    n_mk_pk: int,
    device: torch.device,
    compute_dtype: torch.dtype,
    s3_sync_prefix: str | None,
    resume: bool,
    dry: bool,
    heal_mix: str = "wt2",
) -> dict[str, Any]:
    if heal_mix not in HEAL_MIX_CHOICES:
        raise ValueError(f"Unsupported heal_mix={heal_mix!r}; expected one of {HEAL_MIX_CHOICES}")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Effective dry-run sizing
    if dry:
        part_a_list = [] if skip_part_a else ["dry_pruning_8l"]
        heal_list = [] if skip_part_b else ["dry_pruning_8l"]
        n_gsm_eff = min(4, int(n_gsm))
        n_arc_eff = min(4, int(n_arc))
        n_pk_eff = min(2, int(n_pk))
        n_mk_pk_eff = min(2, int(n_mk_pk))
        heal_steps_eff = min(6, int(heal_steps))
        heal_seq_len_eff = min(32, int(heal_seq_len))
        heal_grad_accum_eff = min(2, int(heal_grad_accum))
        heal_batch_size_eff = 1
    else:
        part_a_list = [] if skip_part_a else list(part_a_models)
        heal_list = [] if skip_part_b else list(heal_models)
        n_gsm_eff = int(n_gsm)
        n_arc_eff = int(n_arc)
        n_pk_eff = int(n_pk)
        n_mk_pk_eff = int(n_mk_pk)
        heal_steps_eff = int(heal_steps)
        heal_seq_len_eff = int(heal_seq_len)
        heal_grad_accum_eff = int(heal_grad_accum)
        heal_batch_size_eff = int(heal_batch_size)

    all_models = list(dict.fromkeys(part_a_list + heal_list))
    explicit_masks: dict[str, dict[str, list[int]]] = {}
    if masks_json is not None and masks_json.exists():
        raw_m = json.loads(masks_json.read_text())
        for mk, md in raw_m.items():
            if isinstance(md, Mapping):
                explicit_masks[str(mk)] = {str(k): [int(x) for x in v] for k, v in md.items()}

    per_model_results: dict[str, Any] = {}
    all_part_a_records: list[dict[str, Any]] = []
    all_healed_records: list[dict[str, Any]] = []
    all_existing_ref_records: list[dict[str, Any]] = []

    for m_idx, mkey in enumerate(all_models):
        run_a_here = (mkey in part_a_list) and (not skip_part_a)
        run_b_here = (mkey in heal_list) and (not skip_part_b)
        model_json_path = out_dir / f"model_{mkey}.json"

        existing = discover_existing_exp20c_artifacts(existing_pruning_dir, mkey)
        if run_a_here:
            for ref_m in ("shortgpt_bi", "wt2_kld_greedy", "mchi_det_greedy", "two_axis_greedy"):
                for pct in PRUNE_PCTS:
                    if (ref_m, pct) in existing["ckpts_by_method_pct"]:
                        all_existing_ref_records.append(existing["ckpts_by_method_pct"][(ref_m, pct)])

        if resume and model_json_path.exists():
            mdata = json.loads(model_json_path.read_text())
            per_model_results[mkey] = mdata
            all_part_a_records.extend(mdata.get("part_a_checkpoints", []))
            all_healed_records.extend(mdata.get("healed_checkpoints", []))
            print(f"\n[RESUME] Loaded completed Exp 20D model artifact {model_json_path.name}", flush=True)
            continue

        t0_model = time.time()
        if dry:
            model, tok = make_dry_pruning_model(device, num_layers=8, seed=20401 + m_idx * 17)
            repo_id = f"dry://{mkey}"
            arch_family = "dry_llama_8l"
        else:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            if mkey not in HELDOUT_MODELS:
                raise KeyError(f"Unknown model key '{mkey}'. Available: {sorted(HELDOUT_MODELS)}")
            mspec = HELDOUT_MODELS[mkey]
            repo_id = str(mspec["repo_id"])
            arch_family = str(mspec["arch_family"])
            tok = AutoTokenizer.from_pretrained(repo_id)
            model = AutoModelForCausalLM.from_pretrained(
                repo_id,
                dtype=compute_dtype,
                low_cpu_mem_usage=True,
                device_map={"": device},
            ).eval()

        n_L = len(_get_decoder_layers(model))
        k_15, k_25 = compute_prune_counts(n_L)
        print(
            f"\n================ [Exp 20D] Model: {mkey} ({repo_id}) | L={n_L} -> k_15={k_15}, k_25={k_25} "
            f"| PartA={run_a_here} PartB={run_b_here} dtype={compute_dtype} ================",
            flush=True,
        )

        # 1. Shared corpora + full 16-chunk WT2 reference cache
        corpora = _load_exp20b_corpora(tok, n_gsm=n_gsm_eff, n_arc=n_arc_eff, dry=dry)
        ref_cache = build_wt2_reference_cache(
            model,
            corpora["wt2_ids"],
            device=device,
            chunk_len=32 if dry else 512,
            n_chunks=2 if dry else 16,
        )
        print(
            f"  [Cache] Full WT2 ref_ppl={ref_cache['ref_ppl']:.3f} ({ref_cache['n_tokens']} toks, {ref_cache['cache_build_sec']}s)",
            flush=True,
        )

        # Resolve intact reference record (reuse harvested T4 intact if available, else evaluate live)
        intact_rec: dict[str, Any] | None = existing.get("intact_ckpt")
        if intact_rec is None:
            intact_ckpt_path = out_dir / f"ckpt_parta_{mkey}__intact_0pct.json"
            if resume and intact_ckpt_path.exists():
                intact_rec = json.loads(intact_ckpt_path.read_text())
            else:
                intact_rec = _evaluate_pruned_checkpoint(
                    model,
                    tok,
                    model_key=mkey,
                    repo_id=repo_id,
                    arch_family=arch_family,
                    n_layers=n_L,
                    method="intact",
                    prune_pct=0,
                    pruned_layers_ordered=[],
                    ref_cache=ref_cache,
                    corpora=corpora,
                    intact_rec=None,
                    selection_elapsed_sec=0.0,
                    device=device,
                    n_pk=n_pk_eff,
                    n_mk_pk=n_mk_pk_eff,
                    dry=dry,
                )
                atomic_write_json(intact_ckpt_path, strip_non_json(intact_rec))
            print(
                f"  [Intact] GSM={100*intact_rec['heldout_gsm8k_acc']:5.1f}% ARC={100*intact_rec['heldout_arc_acc']:5.1f}% "
                f"PK2K={100*intact_rec['heldout_passkey_2k_acc']:5.1f}% MK3K={100*intact_rec['heldout_multikey_3k_acc']:5.1f}% "
                f"Down={100*intact_rec['heldout_downstream_mean']:5.1f}% PPL={intact_rec['wt2_ppl']:6.2f}",
                flush=True,
            )
        else:
            print(
                f"  [Intact Loaded] From Exp 20C-2 | Down={100*intact_rec['heldout_downstream_mean']:5.1f}% "
                f"PPL={intact_rec['wt2_ppl']:6.2f} M-CHIdet={intact_rec['mchi_det']:5.1f}",
                flush=True,
            )

        # -------------------------------------------------------------------
        # Part A — `sleb_bi_greedy` + `mchi_det_greedy_prot_l2`
        # -------------------------------------------------------------------
        part_a_selection: dict[str, Any] = {}
        part_a_checkpoints: list[dict[str, Any]] = []
        part_a_by_method_pct: dict[tuple[str, int], dict[str, Any]] = {}

        if run_a_here:
            sel_path = out_dir / f"part_a_selection_{mkey}.json"
            if resume and sel_path.exists():
                part_a_selection = json.loads(sel_path.read_text())
                print(f"  [RESUME] Loaded {sel_path.name}", flush=True)
            else:
                fast_ref_cache = build_fast_wt2_ref_cache(
                    model,
                    corpora["wt2_ids"],
                    device=device,
                    chunk_len=32 if dry else 512,
                    n_chunks=2 if dry else 4,
                    batch_size=2,
                )
                prebuilt_mchi = build_fast_mchi_det_inputs(tok, seed=SELECTION_PROBE_SEED, dry=dry)
                base_mchi_out = fast_mchi_det_score(model, tok, prebuilt_mchi, device)

                sel_sleb = select_sleb_bi_greedy(
                    model,
                    tok,
                    wt2_texts=corpora["wt2_texts"],
                    device=device,
                    k_15=k_15,
                    k_25=k_25,
                    fast_ref_cache=fast_ref_cache,
                    prebuilt_mchi_inputs=prebuilt_mchi,
                    base_mchi_det=float(base_mchi_out["mchi_det"]),
                )
                # Release fast WT2 cache BEFORE zero-data `mchi_det_greedy_prot_l2`
                release_fast_wt2_ref_cache(fast_ref_cache)

                sel_prot = select_mchi_det_greedy_prot_l2(
                    model,
                    tok,
                    prebuilt_mchi_inputs=prebuilt_mchi,
                    device=device,
                    k_15=k_15,
                    k_25=k_25,
                    base_mchi_out=base_mchi_out,
                )
                del prebuilt_mchi
                _cleanup()

                part_a_selection = {
                    "model_key": mkey,
                    "n_layers": int(n_L),
                    "k_15": int(k_15),
                    "k_25": int(k_25),
                    "selection_seed": SELECTION_PROBE_SEED,
                    "selections": {
                        "sleb_bi_greedy": sel_sleb,
                        "mchi_det_greedy_prot_l2": sel_prot,
                    },
                }
                atomic_write_json(sel_path, strip_non_json(part_a_selection))
                sync_dir_to_s3(out_dir, s3_sync_prefix)

            for meth in PART_A_METHODS:
                sm = part_a_selection["selections"][meth]
                extra = (
                    f" | differs_vs_oneshot={sm['differs_from_oneshot_25']} (J25={sm['jaccard_vs_oneshot_25']})"
                    if meth == "sleb_bi_greedy"
                    else f" | protected={sm['protected_layers']}"
                )
                print(
                    f"    [PartA Select | {meth:24s}] 15%={sm['layers_15']} | 25%={sm['layers_25']} "
                    f"({sm['selection_elapsed_sec']}s){extra}",
                    flush=True,
                )

            # Seed deduplication map with exact-set matches from existing Exp 20C-2 ckpts ONLY within same run
            evaluated_part_a_by_set: dict[frozenset[int], tuple[str, dict[str, Any]]] = {}

            for pct in PRUNE_PCTS:
                key_l = f"layers_{pct}"
                for meth in PART_A_METHODS:
                    sm = part_a_selection["selections"][meth]
                    ordered_layers = [int(x) for x in sm[key_l]]
                    layer_fset = frozenset(ordered_layers)
                    ckpt_path = out_dir / f"ckpt_parta_{mkey}__{meth}_{pct}pct.json"

                    if resume and ckpt_path.exists():
                        rec = json.loads(ckpt_path.read_text())
                        if layer_fset not in evaluated_part_a_by_set:
                            evaluated_part_a_by_set[layer_fset] = (f"{meth}@{pct}%", rec)
                        part_a_checkpoints.append(rec)
                        part_a_by_method_pct[(meth, pct)] = rec
                        print(f"  [RESUME] Loaded {ckpt_path.name}", flush=True)
                        continue

                    if layer_fset in evaluated_part_a_by_set:
                        src_label, src_rec = evaluated_part_a_by_set[layer_fset]
                        rec = copy.deepcopy(src_rec)
                        rec["method"] = meth
                        rec["prune_pct"] = int(pct)
                        rec["pruned_layers_ordered"] = ordered_layers
                        rec["pruned_layers_sorted"] = sorted(layer_fset)
                        rec["deduplicated_from"] = src_label
                        rec["selection_elapsed_sec"] = float(sm["selection_elapsed_sec"])
                        rec["total_eval_elapsed_sec"] = 0.0
                        if intact_rec is not None:
                            _attach_deltas_vs_intact(rec, intact_rec)
                    else:
                        rec = _evaluate_pruned_checkpoint(
                            model,
                            tok,
                            model_key=mkey,
                            repo_id=repo_id,
                            arch_family=arch_family,
                            n_layers=n_L,
                            method=meth,
                            prune_pct=pct,
                            pruned_layers_ordered=ordered_layers,
                            ref_cache=ref_cache,
                            corpora=corpora,
                            intact_rec=intact_rec,
                            selection_elapsed_sec=float(sm["selection_elapsed_sec"]),
                            device=device,
                            n_pk=n_pk_eff,
                            n_mk_pk=n_mk_pk_eff,
                            dry=dry,
                        )
                        evaluated_part_a_by_set[layer_fset] = (f"{meth}@{pct}%", rec)

                    part_a_checkpoints.append(rec)
                    part_a_by_method_pct[(meth, pct)] = rec
                    atomic_write_json(ckpt_path, strip_non_json(rec))
                    print(
                        f"  [PartA | {mkey:15s} | {pct:2d}% | {meth:24s}] "
                        f"GSM={100*rec['heldout_gsm8k_acc']:5.1f}% ARC={100*rec['heldout_arc_acc']:5.1f}% "
                        f"PK2K={100*rec['heldout_passkey_2k_acc']:5.1f}% MK3K={100*rec['heldout_multikey_3k_acc']:5.1f}% | "
                        f"Down={100*rec['heldout_downstream_mean']:5.1f}% | PPL={rec['wt2_ppl']:6.2f} "
                        f"KLD={rec['token_kld']:.4f} M-CHIdet={rec['mchi_det']:5.1f} [{rec['total_eval_elapsed_sec']:.0f}s]",
                        flush=True,
                    )

            sync_dir_to_s3(out_dir, s3_sync_prefix)

        # -------------------------------------------------------------------
        # Part B — Post-Pruning Lightweight LoRA Recovery Healing (25% Pruned)
        # -------------------------------------------------------------------
        healed_checkpoints: list[dict[str, Any]] = []
        if run_b_here:
            t_data = time.time()
            n_chunks_needed = heal_steps_eff * heal_grad_accum_eff * heal_batch_size_eff
            train_chunks, heal_data_meta = build_heal_train_chunks(
                tok,
                heal_mix=heal_mix,
                seq_len=heal_seq_len_eff,
                n_chunks_needed=n_chunks_needed,
                seed=HEAL_DATA_SEED,
                dry=dry,
            )
            print(
                f"  [PartB Data | heal_mix={heal_mix}] Loaded {len(train_chunks)} chunks x {heal_seq_len_eff} toks "
                f"(gsm8k={heal_data_meta['n_gsm8k_stream_chunks']}, wt2={heal_data_meta['n_wt2_stream_chunks']}; "
                f"need {n_chunks_needed} chunks = {n_chunks_needed * (heal_seq_len_eff - 1):,} pred toks, {time.time() - t_data:.1f}s)",
                flush=True,
            )

            # Resolve all 25% masks for this model cleanly before taking WeightSnapshot
            resolved_masks: dict[str, tuple[list[int], str]] = {}
            for hm in heal_methods:
                if mkey in explicit_masks and hm in explicit_masks[mkey]:
                    resolved_masks[hm] = (list(explicit_masks[mkey][hm]), "masks_json")
                elif hm in part_a_selection.get("selections", {}):
                    resolved_masks[hm] = (
                        list(part_a_selection["selections"][hm]["layers_25"]),
                        "part_a_selection",
                    )
                elif hm in existing["masks_25"]:
                    resolved_masks[hm] = (list(existing["masks_25"][hm]), "existing_pruning_dir")
                elif mkey in HARVESTED_EXP20C_25PCT_MASKS and hm in HARVESTED_EXP20C_25PCT_MASKS[mkey]:
                    resolved_masks[hm] = (
                        list(HARVESTED_EXP20C_25PCT_MASKS[mkey][hm]),
                        "embedded_harvested_exp20c",
                    )
                else:
                    comp_mask = _compute_fallback_mask_25(
                        model,
                        tok,
                        hm,
                        wt2_texts=corpora["wt2_texts"],
                        wt2_ids=corpora["wt2_ids"],
                        device=device,
                        dry=dry,
                    )
                    resolved_masks[hm] = (comp_mask, "computed_on_the_fly")

            # Backup exact intact weights ONCE before the healing loop
            with WeightSnapshot(model, target_modules=LORA_TARGET_MODULES) as snapshot:
                print(
                    f"  [PartB Snapshot] Backed up {snapshot.n_tensors} Linear weights "
                    f"({snapshot.total_bytes / (1024**2):.1f} MiB, mode={snapshot.mode})",
                    flush=True,
                )
                healed_by_set: dict[frozenset[int], tuple[str, dict[str, Any]]] = {}

                for hm in heal_methods:
                    ckpt_heal_path = out_dir / f"ckpt_healed_{mkey}__{hm}_p25.json"
                    ordered_layers, mask_source = resolved_masks[hm]
                    pruned_sorted = sorted(set(int(x) for x in ordered_layers))
                    layer_fset = frozenset(pruned_sorted)

                    if resume and ckpt_heal_path.exists():
                        hrec = json.loads(ckpt_heal_path.read_text())
                        if layer_fset not in healed_by_set:
                            healed_by_set[layer_fset] = (f"{hm}@25%", hrec)
                        healed_checkpoints.append(hrec)
                        print(f"  [RESUME] Loaded {ckpt_heal_path.name}", flush=True)
                        continue

                    # Resolve pre-healing `before` baseline metrics
                    before_rec: dict[str, Any] | None = None
                    before_source = "live_eval"
                    if not eval_before_healing:
                        if (hm, 25) in part_a_by_method_pct:
                            cand_b = part_a_by_method_pct[(hm, 25)]
                            if frozenset(cand_b["pruned_layers_sorted"]) == layer_fset:
                                before_rec = copy.deepcopy(cand_b)
                                before_source = "part_a_eval"
                        elif (hm, 25) in existing["ckpts_by_method_pct"]:
                            cand_b = existing["ckpts_by_method_pct"][(hm, 25)]
                            if frozenset(cand_b["pruned_layers_sorted"]) == layer_fset:
                                before_rec = copy.deepcopy(cand_b)
                                before_source = "existing_exp20c_ckpt"

                    if before_rec is None:
                        before_rec = _evaluate_pruned_checkpoint(
                            model,
                            tok,
                            model_key=mkey,
                            repo_id=repo_id,
                            arch_family=arch_family,
                            n_layers=n_L,
                            method=hm,
                            prune_pct=25,
                            pruned_layers_ordered=ordered_layers,
                            ref_cache=ref_cache,
                            corpora=corpora,
                            intact_rec=intact_rec,
                            selection_elapsed_sec=0.0,
                            device=device,
                            n_pk=n_pk_eff,
                            n_mk_pk=n_mk_pk_eff,
                            dry=dry,
                        )
                        before_source = "live_eval"

                    # Exact layer-set deduplication across Part B methods (e.g., SmolLM3 prot_l2 == mchi_det_greedy)
                    if layer_fset in healed_by_set:
                        src_label, src_hrec = healed_by_set[layer_fset]
                        hrec = copy.deepcopy(src_hrec)
                        hrec["method"] = hm
                        hrec["pruned_layers_ordered"] = ordered_layers
                        hrec["pruned_layers_sorted"] = pruned_sorted
                        hrec["mask_source"] = mask_source
                        hrec["deduplicated_from"] = src_label
                        hrec["before"] = before_rec
                        hrec["before_source"] = before_source
                        hrec["healing_deltas"] = compute_healing_deltas(before_rec, hrec["after"], intact_rec)
                        hrec["heal_delta_downstream_pp"] = hrec["healing_deltas"]["delta_downstream_pp"]
                        hrec["heal_delta_gsm8k_pp"] = hrec["healing_deltas"]["delta_gsm8k_pp"]
                        print(
                            f"  [PartB | {mkey:15s} | 25% | {hm:24s}] DEDUP<-{src_label} | "
                            f"Down={100*before_rec['heldout_downstream_mean']:4.1f}%->{100*hrec['after']['heldout_downstream_mean']:4.1f}% "
                            f"({hrec['healing_deltas']['delta_downstream_pp']:+5.1f}pp) "
                            f"PPL={before_rec['wt2_ppl']:5.1f}->{hrec['after']['wt2_ppl']:5.1f}",
                            flush=True,
                        )
                    else:
                        print(
                            f"  [PartB Heal Start | {mkey:15s} | {hm:24s}] layers={pruned_sorted} (src={mask_source})",
                            flush=True,
                        )
                        try:
                            train_stats = run_lora_recovery_healing(
                                model,
                                pruned_layers=pruned_sorted,
                                train_chunks=train_chunks,
                                device=device,
                                steps=heal_steps_eff,
                                grad_accum=heal_grad_accum_eff,
                                batch_size=heal_batch_size_eff,
                                lr=heal_lr,
                                weight_decay=0.0,
                                grad_clip=1.0,
                                lora_r=lora_r,
                                lora_alpha=lora_alpha,
                                target_modules=LORA_TARGET_MODULES,
                                init_seed=HEAL_INIT_SEED,
                                grad_checkpointing=grad_checkpointing,
                                heal_mix=heal_mix,
                            )
                            # Re-evaluate the exact held-out suite on the merged, unwrapped healed model
                            after_rec = _evaluate_pruned_checkpoint(
                                model,
                                tok,
                                model_key=mkey,
                                repo_id=repo_id,
                                arch_family=arch_family,
                                n_layers=n_L,
                                method=f"{hm}__healed",
                                prune_pct=25,
                                pruned_layers_ordered=ordered_layers,
                                ref_cache=ref_cache,
                                corpora=corpora,
                                intact_rec=intact_rec,
                                selection_elapsed_sec=float(train_stats["train_elapsed_sec"]),
                                device=device,
                                n_pk=n_pk_eff,
                                n_mk_pk=n_mk_pk_eff,
                                dry=dry,
                            )
                        finally:
                            # ALWAYS restore clean intact base weights before moving to next method!
                            restore_drift = snapshot.restore(model)
                            _cleanup()

                        assert restore_drift == 0.0, (
                            f"Weight restoration drift detected after {mkey}/{hm}: {restore_drift}"
                        )
                        train_stats["restore_max_abs_drift"] = float(restore_drift)
                        train_stats["heal_mix"] = str(heal_mix)
                        train_stats["dataset"] = str(heal_data_meta["dataset"])
                        train_stats["interleave_pattern"] = str(heal_data_meta["interleave_pattern"])
                        train_stats["gsm8k_chunk_fraction"] = float(heal_data_meta["gsm8k_chunk_fraction"])
                        train_stats["wt2_chunk_fraction"] = float(heal_data_meta["wt2_chunk_fraction"])
                        h_deltas = compute_healing_deltas(before_rec, after_rec, intact_rec)

                        hrec = {
                            "schema_version": SCHEMA_VERSION,
                            "model_key": mkey,
                            "repo_id": repo_id,
                            "arch_family": arch_family,
                            "n_layers": int(n_L),
                            "method": hm,
                            "heal_mix": str(heal_mix),
                            "prune_pct": 25,
                            "n_pruned_layers": len(pruned_sorted),
                            "pruned_layers_ordered": ordered_layers,
                            "pruned_layers_sorted": pruned_sorted,
                            "mask_source": mask_source,
                            "before_source": before_source,
                            "deduplicated_from": None,
                            "intact_ref": _compact_metrics_view(intact_rec),
                            "before": before_rec,
                            "after": after_rec,
                            "healing_deltas": h_deltas,
                            "training": train_stats,
                            # Convenience flat fields for downstream plotting & tables
                            "before_downstream_mean": float(before_rec["heldout_downstream_mean"]),
                            "after_downstream_mean": float(after_rec["heldout_downstream_mean"]),
                            "before_gsm8k_acc": float(before_rec["heldout_gsm8k_acc"]),
                            "after_gsm8k_acc": float(after_rec["heldout_gsm8k_acc"]),
                            "before_arc_acc": float(before_rec["heldout_arc_acc"]),
                            "after_arc_acc": float(after_rec["heldout_arc_acc"]),
                            "before_passkey_2k_acc": float(before_rec["heldout_passkey_2k_acc"]),
                            "after_passkey_2k_acc": float(after_rec["heldout_passkey_2k_acc"]),
                            "before_multikey_3k_acc": float(before_rec["heldout_multikey_3k_acc"]),
                            "after_multikey_3k_acc": float(after_rec["heldout_multikey_3k_acc"]),
                            "before_wt2_ppl": float(before_rec["wt2_ppl"]),
                            "after_wt2_ppl": float(after_rec["wt2_ppl"]),
                            "before_token_kld": float(before_rec["token_kld"]),
                            "after_token_kld": float(after_rec["token_kld"]),
                            "before_mchi_det": float(before_rec["mchi_det"]),
                            "after_mchi_det": float(after_rec["mchi_det"]),
                            "heal_delta_downstream_pp": float(h_deltas["delta_downstream_pp"]),
                            "heal_delta_gsm8k_pp": float(h_deltas["delta_gsm8k_pp"]),
                        }
                        healed_by_set[layer_fset] = (f"{hm}@25%", hrec)
                        print(
                            f"  [PartB Done | {mkey:15s} | {hm:24s}] "
                            f"Loss={train_stats['initial_loss']:.3f}->{train_stats['final_loss']:.3f} "
                            f"(nan={train_stats['n_nan_steps']}, {train_stats['train_elapsed_sec']:.0f}s) | "
                            f"GSM={100*before_rec['heldout_gsm8k_acc']:4.1f}%->{100*after_rec['heldout_gsm8k_acc']:4.1f}% "
                            f"ARC={100*before_rec['heldout_arc_acc']:4.1f}%->{100*after_rec['heldout_arc_acc']:4.1f}% "
                            f"PK2K={100*before_rec['heldout_passkey_2k_acc']:4.1f}%->{100*after_rec['heldout_passkey_2k_acc']:4.1f}% "
                            f"MK3K={100*before_rec['heldout_multikey_3k_acc']:4.1f}%->{100*after_rec['heldout_multikey_3k_acc']:4.1f}% | "
                            f"Down={100*before_rec['heldout_downstream_mean']:4.1f}%->{100*after_rec['heldout_downstream_mean']:4.1f}% "
                            f"({h_deltas['delta_downstream_pp']:+5.1f}pp) | "
                            f"PPL={before_rec['wt2_ppl']:5.1f}->{after_rec['wt2_ppl']:5.1f} "
                            f"M-CHIdet={before_rec['mchi_det']:4.1f}->{after_rec['mchi_det']:4.1f} | drift=0.0",
                            flush=True,
                        )

                    healed_checkpoints.append(hrec)
                    atomic_write_json(ckpt_heal_path, strip_non_json(hrec))
                    sync_dir_to_s3(out_dir, s3_sync_prefix)

        model_data: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "model_key": mkey,
            "repo_id": repo_id,
            "arch_family": arch_family,
            "n_layers": int(n_L),
            "k_15": int(k_15),
            "k_25": int(k_25),
            "heal_mix": str(heal_mix),
            "intact_ref": _compact_metrics_view(intact_rec),
            "part_a_selection": part_a_selection,
            "part_a_checkpoints": part_a_checkpoints,
            "healed_checkpoints": healed_checkpoints,
            "model_elapsed_sec": round(time.time() - t0_model, 2),
        }
        per_model_results[mkey] = model_data
        all_part_a_records.extend(part_a_checkpoints)
        all_healed_records.extend(healed_checkpoints)

        atomic_write_json(model_json_path, strip_non_json(model_data))
        sync_dir_to_s3(out_dir, s3_sync_prefix)
        print(
            f"  [MODEL DONE | {mkey}] PartA={len(part_a_checkpoints)} ckpts | PartB={len(healed_checkpoints)} healed | "
            f"elapsed={model_data['model_elapsed_sec']}s -> saved {model_json_path.name}",
            flush=True,
        )

        del model, ref_cache
        _cleanup()

    tables = build_exp20d_summary_tables(all_part_a_records, all_healed_records, all_existing_ref_records)
    summary: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "experiment": "exp20d_pruning_ablations_and_repair",
        "dry": bool(dry),
        "heal_mix": str(heal_mix),
        "part_a_models": list(part_a_list),
        "heal_models": list(heal_list),
        "part_a_methods": list(PART_A_METHODS),
        "heal_methods": list(heal_methods),
        "prune_pcts": list(PRUNE_PCTS),
        "seeds": {
            "selection_probe_seed": SELECTION_PROBE_SEED,
            "final_mchi_eval_seed": FINAL_MCHI_EVAL_SEED,
            "heal_data_seed": HEAL_DATA_SEED,
            "heal_init_seed": HEAL_INIT_SEED,
        },
        "eval_counts": {
            "n_gsm": n_gsm_eff,
            "n_arc": n_arc_eff,
            "n_pk": n_pk_eff,
            "n_mk_pk": n_mk_pk_eff,
        },
        "heal_config": {
            "heal_mix": str(heal_mix),
            "dataset": heal_dataset_label(heal_mix, dry=dry),
            "lora_r": int(lora_r),
            "lora_alpha": float(lora_alpha),
            "target_modules": list(LORA_TARGET_MODULES),
            "steps": heal_steps_eff,
            "seq_len": heal_seq_len_eff,
            "grad_accum": heal_grad_accum_eff,
            "batch_size": heal_batch_size_eff,
            "lr": float(heal_lr),
            "weight_decay": 0.0,
            "grad_clip": 1.0,
            "grad_checkpointing": bool(grad_checkpointing),
        },
        "phi_sym_scale": PHI_SYM_SCALE,
        "per_model": per_model_results,
        "tables": tables,
        "part_a_records": all_part_a_records,
        "healed_records": all_healed_records,
    }
    atomic_write_json(out_dir / "summary.json", strip_non_json(summary))
    (out_dir / "summary.md").write_text(render_exp20d_markdown(summary))
    sync_dir_to_s3(out_dir, s3_sync_prefix)
    print(f"\n[Exp 20D DONE] Saved summary.json & summary.md to {out_dir}", flush=True)
    return summary


def _parse_csv_models(raw: str) -> list[str]:
    cleaned = raw.strip()
    if not cleaned or cleaned.lower() == "none":
        return []
    return [m.strip() for m in cleaned.split(",") if m.strip()]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Exp 20D — Iterative BI (`sleb_bi_greedy`), Penultimate-Protected Zero-Data `mchi_det_greedy_prot_l2`, and Post-Pruning LoRA Recovery Healing"
    )
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--models", type=str, default=",".join(DEFAULT_PART_A_MODELS))
    ap.add_argument("--heal-models", type=str, default=",".join(DEFAULT_HEAL_MODELS))
    ap.add_argument("--heal-methods", type=str, default=",".join(DEFAULT_HEAL_METHODS))
    ap.add_argument("--existing-pruning-dir", type=Path, default=DEFAULT_EXISTING_PRUNING_DIR)
    ap.add_argument("--masks-json", type=Path, default=None)
    ap.add_argument("--skip-part-a", action="store_true")
    ap.add_argument("--skip-part-b", action="store_true")
    ap.add_argument("--eval-before-healing", action="store_true")
    ap.add_argument(
        "--heal-mix",
        type=str,
        choices=list(HEAL_MIX_CHOICES),
        default="wt2",
        help="Healing training mixture: 'wt2' (100% WikiText-2 train) or 'gsm8k_wt2' (exact 50/50 interleaved GSM8K-train + WikiText-2-train).",
    )
    ap.add_argument("--heal-steps", type=int, default=200)
    ap.add_argument("--heal-seq-len", type=int, default=512)
    ap.add_argument("--heal-grad-accum", type=int, default=4)
    ap.add_argument("--heal-batch-size", type=int, default=1)
    ap.add_argument("--heal-lr", type=float, default=2e-4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=float, default=32.0)
    ap.add_argument("--grad-checkpointing", action="store_true")
    ap.add_argument("--n-gsm", type=int, default=128)
    ap.add_argument("--n-arc", type=int, default=128)
    ap.add_argument("--n-pk", type=int, default=32)
    ap.add_argument("--n-mk-pk", type=int, default=32)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--dtype", type=str, default="auto")
    ap.add_argument("--s3-sync-prefix", type=str, default=None)
    ap.add_argument("--dry", "--dry-run", dest="dry", action="store_true")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    device = _resolve_device(args.device)
    compute_dtype = _resolve_dtype(args.dtype, device, bool(args.dry))
    part_a_models = _parse_csv_models(args.models)
    heal_models = _parse_csv_models(args.heal_models)
    heal_methods = _parse_csv_models(args.heal_methods)

    run_exp20d(
        args.out_dir,
        part_a_models=part_a_models,
        heal_models=heal_models,
        heal_methods=heal_methods,
        existing_pruning_dir=args.existing_pruning_dir,
        masks_json=args.masks_json,
        skip_part_a=bool(args.skip_part_a),
        skip_part_b=bool(args.skip_part_b),
        eval_before_healing=bool(args.eval_before_healing),
        heal_steps=int(args.heal_steps),
        heal_seq_len=int(args.heal_seq_len),
        heal_grad_accum=int(args.heal_grad_accum),
        heal_batch_size=int(args.heal_batch_size),
        heal_lr=float(args.heal_lr),
        lora_r=int(args.lora_r),
        lora_alpha=float(args.lora_alpha),
        grad_checkpointing=bool(args.grad_checkpointing),
        n_gsm=int(args.n_gsm),
        n_arc=int(args.n_arc),
        n_pk=int(args.n_pk),
        n_mk_pk=int(args.n_mk_pk),
        device=device,
        compute_dtype=compute_dtype,
        s3_sync_prefix=args.s3_sync_prefix,
        resume=bool(args.resume),
        dry=bool(args.dry),
        heal_mix=str(args.heal_mix),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
