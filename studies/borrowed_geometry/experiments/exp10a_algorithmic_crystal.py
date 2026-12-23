#!/usr/bin/env python3
"""Exp 10A ("The Algorithmic Crystal: Core vs. Encyclopedia Dissection") master runner.

Dissects a middle-layer MoE slice (default ``Qwen/Qwen3-30B-A3B`` ``L16..23``, 8L)
into a tiny consumer-pullback-selected algorithmic core (default ``keep_frac=0.03``)
vs. its 97% encyclopedia complement across five resumable, memory-hygienic phases:

  - Phase 0 (``gate0``): Kill test comparing ``intact`` vs ``attn_only`` on MLP-critical
    tasks ``p2`` (Haar Lorenz-63) and ``l4b`` (Bilinear Regression).
  - Phase 1 (``carve``): Domain-blind English prose activation capture (prefix-streamed),
    consumer-pullback scoring, mask construction, and closed-form ``fp64`` Cholesky
    ``W_down`` ridge refit with full carving audit & compact sparse checkpoint.
  - Phase 2 (``transfer``): Full 10-condition zero-confound ablation matrix
    (``intact``, ``core_raw``, ``core_chol``, ``complement``, ``complement_cached``,
    ``random_raw``, ``random_chol``, ``top_norm``, ``attn_only``, ``row_shuffle``)
    on ``--tasks`` (default ``p2,l4b,c1a``).
  - Phase 3 (``stitch``): Bidirectional zero-shot Ridge circuit stitching (``split=4``)
    between carved MoE conditions and dense ``Qwen/Qwen2.5-7B`` (``L8..15``, ``split=4``)
    on ``c1a`` and ``p2`` with all 3 mandatory controls.
  - Phase 4 (``tomography``): Truncated-SVD stitch rank curves (``erank``, ``r_95``) and
    sufficient-statistics subspace tomography on ``intact``, ``core_chol``, and
    ``attn_only`` <-> ``Qwen2.5-7B``.
"""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from studies.borrowed_geometry.lib.backbones import FrozenHFSlice, RMSNorm
from studies.borrowed_geometry.lib.exp10_crystal import (
    DEFAULT_RIDGE_GRID,
    CachedRoutingContext,
    LayerIOCache,
    apply_moe_carving,
    build_random_mask,
    build_topk_mask,
    capture_moe_layer_io,
    get_moe_adapter,
    jaccard_overlap,
    list_moe_layer_indices,
    score_moe_neurons,
    stream_prefix_hidden_states,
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
from studies.borrowed_geometry.lib.physics_tasks import HaarLorenz63Task
from studies.borrowed_geometry.lib.tasks import (
    InContextBilinearRegressionTask,
    InContextLinearRegressionTask,
    TaskBatch,
    derive_seed,
)
from studies.borrowed_geometry.lib.transfer import (
    LinearTransferModel,
    TrainConfig,
    train_transfer,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VALID_PHASES: tuple[str, ...] = ("gate0", "carve", "transfer", "stitch", "tomography")
VALID_TASKS: tuple[str, ...] = ("p2", "l4b", "c1a")
GATE0_TASKS: tuple[str, ...] = ("p2", "l4b")

TRANSFER_CONDITIONS: tuple[str, ...] = (
    "intact",
    "core_raw",
    "core_chol",
    "complement",
    "complement_cached",
    "random_raw",
    "random_chol",
    "top_norm",
    "attn_only",
    "row_shuffle",
)

STITCH_CONDITIONS: tuple[str, ...] = (
    "intact",
    "core_raw",
    "core_chol",
    "complement",
    "random_chol",
    "attn_only",
)
STITCH_TASKS: tuple[str, ...] = ("c1a", "p2")

TOMOGRAPHY_CONDITIONS: tuple[str, ...] = ("intact", "core_chol", "attn_only")
TOMOGRAPHY_TASKS: tuple[str, ...] = ("c1a", "p2")

DEFAULT_PROSE_JSONL = Path(_REPO_ROOT) / "studies/borrowed_geometry/data/rosetta_wikitext_320.jsonl"

# Strictly domain-blind English prose fallback (zero math/code/task leakage).
BUNDLED_PROSE_FALLBACK: tuple[str, ...] = (
    "During the late nineteenth century, coastal lighthouses along the North Atlantic were upgraded with rotating Fresnel lenses that could be seen from twenty nautical miles offshore.",
    "The municipal library reopened after a two-year restoration that preserved its vaulted timber ceiling, limestone arches, and original oak reading tables.",
    "Migratory swallows depart the northern marshes in early autumn, following river valleys and coastal ridges toward warmer wintering grounds.",
    "In traditional boatbuilding, cedar planks are steamed until pliable before being bent around white oak ribs and fastened with copper rivets.",
    "The symphony orchestra opened its winter season with a pastoral overture followed by an arrangement of folk melodies collected across rural Bohemia.",
    "Heavy spring snowmelt swelled the mountain tributaries, carrying fine silt across the floodplains and replenishing the valley orchards.",
    "Historians examining medieval port ledgers found detailed records of wool, salted herring, amber, and Baltic timber crossing the North Sea.",
    "Before dawn, bakers in the old quarter stoked the brick ovens with seasoned beechwood so the hearth would hold steady heat until noon.",
    "Botanical gardens in temperate climates often maintain glass conservatories where alpine ferns and subtropical orchids grow side by side.",
    "The regional railway expanded its timetable in October, adding early morning express departures between the harbor district and the inland hills.",
    "Archivists cataloged hundreds of glass-plate negatives depicting rural marketplaces, wooden bridges, and steam ferries from the early nineteen-hundreds.",
    "After a week of brisk easterly winds, the fog finally lifted from the archipelago, revealing fishing boats anchored in the sheltered coves.",
    "Potters along the river valley favored iron-rich clay that fired to a deep russet glaze when cooled slowly inside wood-burning kilns.",
    "The theatrical troupe toured provincial towns throughout the summer, staging classic comedies in courtyards, guildhalls, and open-air pavilions.",
    "Cartographers revised the maritime charts after winter storms shifted the outer sandbars and carved a narrower channel near the headland.",
    "Farmers harvested the late-season apples before the first hard frost, storing crates of russets and pippins in cool stone cellars.",
)

_P2_TRAIN_POOL_CACHE: HaarLorenz63Task | None = None


# ---------------------------------------------------------------------------
# Atomic IO & Memory Helpers
# ---------------------------------------------------------------------------

def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=False)
    os.replace(tmp_path, path)


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}, got {type(data).__name__}")
    return data


def _is_valid_json(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        data = _read_json(path)
        return len(data) > 0
    except Exception:
        return False


def _save_torch_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def _cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _resolve_dtype(dtype_str: str, device: torch.device) -> torch.dtype:
    key = dtype_str.strip().lower()
    if key == "bfloat16":
        if device.type == "cpu":
            return torch.float32
        return torch.bfloat16
    if key == "float32":
        return torch.float32
    raise ValueError(f"Unsupported --dtype {dtype_str!r}; expected 'bfloat16' or 'float32'")


# ---------------------------------------------------------------------------
# Synthetic Pure-PyTorch Backbones for --dry CPU Smoke Testing
# ---------------------------------------------------------------------------

class _DryAttention(nn.Module):
    def __init__(self, hidden_dim: int, n_heads: int = 2):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.n_heads = n_heads
        self.head_dim = hidden_dim // n_heads
        self.is_causal = True
        self.q_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.o_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)

    def forward(self, hidden_states: Tensor) -> Tensor:
        B, T, H = hidden_states.shape
        q = self.q_proj(hidden_states).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(B, T, H)
        return self.o_proj(out)


class _DryTopKRouter(nn.Module):
    """Exact mirror of transformers v5.x TopKRouter returning (logits, weights, indices)."""

    def __init__(self, hidden_dim: int, num_experts: int, top_k: int = 2, norm_topk_prob: bool = True):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_experts = num_experts
        self.top_k = top_k
        self.norm_topk_prob = norm_topk_prob
        self.weight = nn.Parameter(torch.empty(num_experts, hidden_dim))

    def forward(self, hidden_states: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        x = hidden_states.reshape(-1, self.hidden_dim)
        router_logits = F.linear(x, self.weight)
        probs = F.softmax(router_logits, dim=-1, dtype=torch.float32)
        top_vals, top_idx = torch.topk(probs, self.top_k, dim=-1)
        if self.norm_topk_prob:
            top_vals = top_vals / top_vals.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        return router_logits, top_vals.to(router_logits.dtype), top_idx


class _DryFusedExperts(nn.Module):
    """Exact mirror of transformers v5.x fused 3D MoE experts."""

    def __init__(self, hidden_dim: int, intermediate_dim: int, num_experts: int):
        super().__init__()
        self.num_experts = num_experts
        self.hidden_dim = hidden_dim
        self.intermediate_dim = intermediate_dim
        self.gate_up_proj = nn.Parameter(torch.empty(num_experts, 2 * intermediate_dim, hidden_dim))
        self.down_proj = nn.Parameter(torch.empty(num_experts, hidden_dim, intermediate_dim))
        self.act_fn = F.silu

    def forward(self, hidden_states: Tensor, top_k_index: Tensor, top_k_weights: Tensor) -> Tensor:
        final = torch.zeros_like(hidden_states)
        for e in range(self.num_experts):
            tok_idx, k_pos = torch.where(top_k_index == e)
            if tok_idx.numel() == 0:
                continue
            gate, up = F.linear(hidden_states[tok_idx], self.gate_up_proj[e]).chunk(2, dim=-1)
            h_e = self.act_fn(gate) * up
            y_e = F.linear(h_e, self.down_proj[e]) * top_k_weights[tok_idx, k_pos].unsqueeze(-1)
            final.index_add_(0, tok_idx, y_e.to(final.dtype))
        return final


class _DryFusedSparseMoeBlock(nn.Module):
    def __init__(self, hidden_dim: int, intermediate_dim: int, num_experts: int, top_k: int = 2):
        super().__init__()
        self.gate = _DryTopKRouter(hidden_dim, num_experts, top_k=top_k, norm_topk_prob=True)
        self.experts = _DryFusedExperts(hidden_dim, intermediate_dim, num_experts)

    def forward(self, hidden_states: Tensor) -> Tensor:
        B, T, H = hidden_states.shape
        x = hidden_states.reshape(-1, H)
        _, routing_weights, selected_experts = self.gate(x)
        return self.experts(x, selected_experts, routing_weights).reshape(B, T, H)


class _DryMoEDecoderLayer(nn.Module):
    def __init__(self, hidden_dim: int, intermediate_dim: int, num_experts: int, top_k: int = 2):
        super().__init__()
        self.input_layernorm = RMSNorm(hidden_dim)
        self.self_attn = _DryAttention(hidden_dim)
        self.post_attention_layernorm = RMSNorm(hidden_dim)
        self.mlp = _DryFusedSparseMoeBlock(hidden_dim, intermediate_dim, num_experts, top_k=top_k)

    def forward(self, hidden_states: Tensor, **kwargs: Any) -> Tensor:
        hidden_states = hidden_states + self.self_attn(self.input_layernorm(hidden_states))
        hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))
        return hidden_states


class _DryDenseMLP(nn.Module):
    def __init__(self, hidden_dim: int, intermediate_dim: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_dim, intermediate_dim, bias=False)
        self.up_proj = nn.Linear(hidden_dim, intermediate_dim, bias=False)
        self.down_proj = nn.Linear(intermediate_dim, hidden_dim, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _DryDenseDecoderLayer(nn.Module):
    def __init__(self, hidden_dim: int, intermediate_dim: int):
        super().__init__()
        self.input_layernorm = RMSNorm(hidden_dim)
        self.self_attn = _DryAttention(hidden_dim)
        self.post_attention_layernorm = RMSNorm(hidden_dim)
        self.mlp = _DryDenseMLP(hidden_dim, intermediate_dim)

    def forward(self, hidden_states: Tensor, **kwargs: Any) -> Tensor:
        hidden_states = hidden_states + self.self_attn(self.input_layernorm(hidden_states))
        hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))
        return hidden_states


def _make_dry_moe_slice(
    hidden_dim: int = 24,
    intermediate_dim: int = 16,
    num_experts: int = 4,
    num_layers: int = 2,
    top_k: int = 2,
    seed: int = 1001,
) -> FrozenHFSlice:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    layers = nn.ModuleList()
    for _ in range(num_layers):
        layer = _DryMoEDecoderLayer(hidden_dim, intermediate_dim, num_experts, top_k=top_k)
        with torch.no_grad():
            for p in layer.parameters():
                if p.ndim >= 2:
                    p.copy_(torch.randn(p.shape, generator=gen) * 0.2)
                else:
                    p.copy_(1.0 + 0.05 * torch.randn(p.shape, generator=gen))
        layers.append(layer)
    return FrozenHFSlice(
        layers=layers,
        rotary_emb=None,
        hidden_dim=hidden_dim,
        layer_indices=list(range(num_layers)),
        layer_types=[None] * num_layers,
        compute_dtype=torch.float32,
        mode="pretrained",
    )


def _make_dry_dense_slice(
    hidden_dim: int = 20,
    intermediate_dim: int = 32,
    num_layers: int = 2,
    seed: int = 2002,
) -> FrozenHFSlice:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    layers = nn.ModuleList()
    for _ in range(num_layers):
        layer = _DryDenseDecoderLayer(hidden_dim, intermediate_dim)
        with torch.no_grad():
            for p in layer.parameters():
                if p.ndim >= 2:
                    p.copy_(torch.randn(p.shape, generator=gen) * 0.2)
                else:
                    p.copy_(1.0 + 0.05 * torch.randn(p.shape, generator=gen))
        layers.append(layer)
    return FrozenHFSlice(
        layers=layers,
        rotary_emb=None,
        hidden_dim=hidden_dim,
        layer_indices=list(range(num_layers)),
        layer_types=[None] * num_layers,
        compute_dtype=torch.float32,
        mode="pretrained",
    )


# ---------------------------------------------------------------------------
# Intact-Cached Routing Wrapper (Kills Router-Drift Confound)
# ---------------------------------------------------------------------------

class CachedRoutingBackboneWrapper(nn.Module):
    """Wraps a carved MoE slice so every forward pass replays exact intact routing."""

    def __init__(self, intact_slice: FrozenHFSlice, carved_slice: FrozenHFSlice):
        super().__init__()
        self.intact_slice = intact_slice
        self.carved_slice = carved_slice
        self.hidden_dim = int(carved_slice.hidden_dim)
        self.layers = carved_slice.layers

    def forward(self, x: Tensor, position_ids: Tensor | None = None, **kwargs: Any) -> Tensor:
        ctx = CachedRoutingContext()
        with torch.no_grad():
            with ctx.record(self.intact_slice):
                self.intact_slice(x.detach(), position_ids=position_ids)
        with ctx.replay(self.carved_slice):
            return self.carved_slice(x, position_ids=position_ids, **kwargs)


# ---------------------------------------------------------------------------
# Compact Sparse Refit Serialization & Condition Materialization
# ---------------------------------------------------------------------------

@torch.no_grad()
def _extract_sparse_down_weights(
    slice_model: FrozenHFSlice,
    masks: dict[int, Tensor],
) -> dict[int, dict[int, tuple[Tensor, Tensor]]]:
    """Extract only kept W_down columns per (layer, expert) in fp32 CPU (~3% storage)."""
    out: dict[int, dict[int, tuple[Tensor, Tensor]]] = {}
    for local_idx, mask in sorted(masks.items()):
        adapter = get_moe_adapter(slice_model.layers[local_idx])
        mask_bool = mask.bool().cpu()
        layer_dict: dict[int, tuple[Tensor, Tensor]] = {}
        for e in range(adapter.num_experts):
            keep_cols = torch.nonzero(mask_bool[e], as_tuple=False).squeeze(-1).to(dtype=torch.int32)
            if keep_cols.numel() == 0:
                continue
            w_down = adapter.get_down_weight(e)
            w_kept = w_down[:, keep_cols.to(device=w_down.device, dtype=torch.long)]
            layer_dict[e] = (keep_cols.cpu().contiguous(), w_kept.detach().float().cpu().contiguous())
        out[local_idx] = layer_dict
    return out


@torch.no_grad()
def _apply_sparse_down_weights(
    slice_model: FrozenHFSlice,
    sparse_weights: dict[int, dict[int, tuple[Tensor, Tensor]]],
) -> None:
    """Zero all routed W_down weights and write sparse kept columns into ``slice_model``."""
    for local_idx, layer_dict in sorted(sparse_weights.items()):
        adapter = get_moe_adapter(slice_model.layers[local_idx])
        adapter.zero_routed_experts()
        for e, (keep_cols, w_kept) in layer_dict.items():
            if keep_cols.numel() == 0:
                continue
            w_full = torch.zeros(
                (adapter.hidden_dim, adapter.intermediate_dim),
                dtype=torch.float32,
                device=adapter.device,
            )
            cols_dev = keep_cols.to(device=adapter.device, dtype=torch.long)
            w_full[:, cols_dev] = w_kept.to(device=adapter.device, dtype=torch.float32)
            adapter.set_down_weight(e, w_full)


@torch.no_grad()
def _apply_mask_to_slice(slice_model: FrozenHFSlice, masks: dict[int, Tensor]) -> None:
    """Apply precomputed boolean masks to ``slice_model`` W_down columns in place."""
    for local_idx, mask in sorted(masks.items()):
        adapter = get_moe_adapter(slice_model.layers[local_idx])
        mask_bool = mask.bool().cpu()
        for e in range(adapter.num_experts):
            adapter.mask_down_columns(e, mask_bool[e])


def _materialize_condition_backbone(
    intact_slice: FrozenHFSlice,
    condition: str,
    carving_artifacts: dict[str, Any] | None,
    seed: int,
) -> tuple[nn.Module, FrozenHFSlice | None]:
    """Create condition backbone from the single resident ``intact_slice``.

    Returns ``(backbone_for_model, owned_clone_to_free)``. Callers must delete
    ``owned_clone_to_free`` (if not None) immediately after evaluating the condition.
    """
    if condition == "intact":
        return intact_slice, None

    if condition == "attn_only":
        res = apply_moe_carving(intact_slice, mode="attn_only", keep_frac=0.0, clone=True)
        return res.slice_model, res.slice_model

    if condition == "row_shuffle":
        clone = copy.deepcopy(intact_slice)
        clone._apply_row_shuffle(seed=int(seed) + 77)
        clone.mode = "row_shuffle"
        clone.eval()
        for p in clone.parameters():
            p.requires_grad_(False)
        return clone, clone

    if carving_artifacts is None:
        raise RuntimeError(
            f"Condition {condition!r} requires Phase 1 carving artifacts (run 'carve' first)."
        )

    masks_map: dict[str, dict[int, Tensor]] = carving_artifacts["masks"]
    sparse_refits: dict[str, dict[int, dict[int, tuple[Tensor, Tensor]]]] = carving_artifacts[
        "sparse_refit_down"
    ]

    if condition in ("core_raw", "complement", "random_raw", "top_norm"):
        mask_key = {
            "core_raw": "core",
            "complement": "complement",
            "random_raw": "random",
            "top_norm": "top_norm",
        }[condition]
        clone = copy.deepcopy(intact_slice)
        _apply_mask_to_slice(clone, masks_map[mask_key])
        clone.eval()
        for p in clone.parameters():
            p.requires_grad_(False)
        return clone, clone

    if condition == "complement_cached":
        clone = copy.deepcopy(intact_slice)
        _apply_mask_to_slice(clone, masks_map["complement"])
        clone.eval()
        for p in clone.parameters():
            p.requires_grad_(False)
        wrapper = CachedRoutingBackboneWrapper(intact_slice=intact_slice, carved_slice=clone)
        return wrapper, clone

    if condition in ("core_chol", "random_chol"):
        clone = copy.deepcopy(intact_slice)
        _apply_sparse_down_weights(clone, sparse_refits[condition])
        clone.eval()
        for p in clone.parameters():
            p.requires_grad_(False)
        return clone, clone

    raise ValueError(f"Unknown condition: {condition!r}")


# ---------------------------------------------------------------------------
# Task & Training Helpers
# ---------------------------------------------------------------------------

def _make_task(task_key: str, dry: bool, for_train: bool = False) -> Any:
    global _P2_TRAIN_POOL_CACHE
    if task_key == "c1a":
        return InContextLinearRegressionTask(d=8, noise_std=0.1)
    if task_key == "l4b":
        return InContextBilinearRegressionTask(d=4, noise_std=0.1)
    if task_key == "p2":
        if dry:
            return HaarLorenz63Task(aux_points=32, pool_size=0)
        if for_train:
            if _P2_TRAIN_POOL_CACHE is None:
                _P2_TRAIN_POOL_CACHE = HaarLorenz63Task(pool_size=4096, pool_length=64)
            return _P2_TRAIN_POOL_CACHE
        return HaarLorenz63Task(pool_size=0)
    raise ValueError(f"Unknown task_key: {task_key!r}; expected one of {VALID_TASKS}")


def _task_train_lengths(task_key: str) -> tuple[int, int]:
    if task_key == "l4b":
        return (8, 24)
    return (4, 16)


def _make_train_cfg(
    *,
    task_key: str,
    steps: int,
    batch_size: int,
    lr: float,
    seed: int,
    dry: bool,
    save_ckpt_path: Path | None,
) -> TrainConfig:
    tmin, tmax = _task_train_lengths(task_key)
    total_steps = 3 if dry else int(steps)
    bs = min(int(batch_size), 4) if dry else int(batch_size)
    eval_lengths = (8, 16) if dry else (16, 32, 64)
    eval_n = 4 if dry else 256
    eval_bs = 4 if dry else min(int(batch_size), 32)
    wu = 1 if dry else min(300, max(1, total_steps // 10))
    return TrainConfig(
        seed=int(seed),
        total_steps=total_steps,
        batch_size=bs,
        lr=float(lr),
        warmup_steps=wu,
        train_min_len=min(tmin, 4) if dry else int(tmin),
        train_max_len=min(tmax, 8) if dry else int(tmax),
        eval_lengths=eval_lengths,
        eval_every=3 if dry else min(1000, total_steps),
        eval_samples_per_length=eval_n,
        eval_batch_size=eval_bs,
        log_every=3 if dry else min(500, total_steps),
        rand_pos_max=0,
        loss_kind="mse",
        save_checkpoint_path=str(save_ckpt_path) if save_ckpt_path is not None else None,
        grad_accum_steps=1,
    )


def _adapter_ckpt_path(out_dir: Path, cond: str, task_key: str) -> Path:
    return out_dir / "ckpts" / f"adapter_{cond}_{task_key}.pt"


def _transfer_json_path(out_dir: Path, cond: str, task_key: str) -> Path:
    return out_dir / "transfer" / f"transfer_{cond}_{task_key}.json"


def _train_or_load_adapter(
    *,
    backbone: nn.Module,
    cond: str,
    task_key: str,
    out_dir: Path,
    device: torch.device,
    steps: int,
    batch_size: int,
    lr: float,
    seed: int,
    dry: bool,
    resume: bool,
) -> tuple[LinearTransferModel, dict[str, Any]]:
    json_path = _transfer_json_path(out_dir, cond, task_key)
    ckpt_path = _adapter_ckpt_path(out_dir, cond, task_key)

    task_train = _make_task(task_key, dry=dry, for_train=True)
    task_eval = _make_task(task_key, dry=dry, for_train=False)

    model = LinearTransferModel(
        backbone=backbone,
        input_dim=int(task_train.input_dim),
        output_dim=int(task_train.output_dim),
        init_seed=int(seed),
        loss_kind="mse",
    ).to(device)

    if resume and _is_valid_json(json_path) and ckpt_path.is_file():
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_trainable_state_dict(ckpt["trainable_state_dict"])
        model.to(device).eval()
        rec = _read_json(json_path)
        print(f"[Exp10A Resume] Reusing transfer_{cond}_{task_key}.json + ckpt", flush=True)
        return model, rec

    print(f"[Exp10A Train] cond={cond} task={task_key} steps={3 if dry else steps}", flush=True)
    cfg = _make_train_cfg(
        task_key=task_key,
        steps=steps,
        batch_size=batch_size,
        lr=lr,
        seed=seed,
        dry=dry,
        save_ckpt_path=ckpt_path,
    )
    res = train_transfer(
        model=model,
        task=task_train,
        cfg=cfg,
        device=device,
        verbose=not dry,
        eval_task=task_eval,
    )
    payload: dict[str, Any] = {
        "condition": cond,
        "task": task_key,
        "checkpoint": str(ckpt_path),
        "trainable_params": res["trainable_params"],
        "frozen_params": res["frozen_params"],
        "final_eval": res["final_eval"],
        "best_eval": res["best_eval"],
        "eval_details": res.get("eval_details", {}),
        "total_wall_s": res["total_wall_s"],
        "config": res["config"],
    }
    _write_json_atomic(json_path, payload)
    model.eval()
    return model, payload


# ---------------------------------------------------------------------------
# Domain-Blind English Prose Calibration Loader
# ---------------------------------------------------------------------------

def _load_english_prose_texts() -> tuple[list[str], str]:
    """Load strictly domain-blind English prose (HF wikitext -> bundled jsonl -> fallback)."""
    try:
        from datasets import load_dataset  # type: ignore[import-untyped]

        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
        texts = [
            row["text"].strip()
            for row in ds
            if isinstance(row.get("text"), str)
            and len(row["text"].strip()) >= 80
            and not row["text"].strip().startswith("=")
        ]
        if len(texts) >= 32:
            return texts, "hf::wikitext/wikitext-2-raw-v1"
    except Exception as exc:
        print(f"[Exp10A Carve] HF wikitext unavailable ({exc}); falling back to local prose.", flush=True)

    if DEFAULT_PROSE_JSONL.is_file():
        texts = []
        with DEFAULT_PROSE_JSONL.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                txt = str(row.get("text", "")).strip()
                if len(txt) >= 40:
                    texts.append(txt)
        if texts:
            return texts, f"bundled_jsonl::{DEFAULT_PROSE_JSONL.name}"

    return list(BUNDLED_PROSE_FALLBACK), "bundled_prose_fallback"


def _build_domain_blind_token_splits(
    model_id: str,
    calib_tokens: int,
    seq_len: int,
) -> tuple[list[Tensor], list[Tensor], dict[str, Any]]:
    """Tokenize strictly domain-blind English prose into 50/50 (D_fit, D_val) sequences."""
    from transformers import AutoTokenizer

    texts, source = _load_english_prose_texts()
    tokenizer = AutoTokenizer.from_pretrained(model_id)

    n_seqs = max(2, int(calib_tokens) // int(seq_len))
    needed_tokens = n_seqs * int(seq_len)

    token_buf: list[int] = []
    idx = 0
    while len(token_buf) < needed_tokens:
        if idx >= len(texts):
            raise RuntimeError(
                f"Domain-blind calibration corpus '{source}' ran out of unique prose "
                f"({len(token_buf)} < {needed_tokens} tokens); refusing wrap-around "
                "to prevent D_fit -> D_val leakage."
            )
        txt = texts[idx]
        ids = tokenizer.encode(txt, add_special_tokens=False)
        token_buf.extend(ids)
        idx += 1

    all_ids = torch.tensor(token_buf[:needed_tokens], dtype=torch.long).view(n_seqs, int(seq_len))
    n_fit = n_seqs // 2
    n_val = n_seqs - n_fit
    fit_list = [all_ids[i : i + 1].contiguous() for i in range(n_fit)]
    val_list = [all_ids[n_fit + i : n_fit + i + 1].contiguous() for i in range(n_val)]

    meta = {
        "source": source,
        "seq_len": int(seq_len),
        "n_seqs_total": int(n_seqs),
        "n_seqs_fit": int(n_fit),
        "n_seqs_val": int(n_val),
        "tokens_fit": int(n_fit * seq_len),
        "tokens_val": int(n_val * seq_len),
    }
    return fit_list, val_list, meta


def _summarize_expert_survival(mask: Tensor) -> dict[str, Any]:
    """Compute per-expert survival histogram and summary stats for a [E, d_moe] boolean mask."""
    counts = mask.bool().cpu().sum(dim=1).to(dtype=torch.int64)
    counts_f = counts.double()
    surviving = int((counts > 0).sum().item())
    total_exp = int(counts.numel())
    return {
        "total_experts": total_exp,
        "surviving_experts": surviving,
        "surviving_expert_frac": float(surviving) / float(max(total_exp, 1)),
        "kept_total": int(counts.sum().item()),
        "min_per_expert": int(counts.min().item()),
        "median_per_expert": float(counts_f.median().item()),
        "mean_per_expert": float(counts_f.mean().item()),
        "max_per_expert": int(counts.max().item()),
        "std_per_expert": float(counts_f.std(correction=0).item()),
        "counts_per_expert": [int(v) for v in counts.tolist()],
    }


@torch.no_grad()
def _compute_layer_rel_raw_val(
    intact_slice: FrozenHFSlice,
    masks: dict[int, Tensor],
    io_val: dict[int, LayerIOCache],
    device: torch.device,
) -> dict[int, float]:
    """Exact fp64 relative reconstruction error on D_val for a binary mask (zero refit)."""
    out: dict[int, float] = {}
    for local_idx, cache in sorted(io_val.items()):
        adapter = get_moe_adapter(intact_slice.layers[local_idx])
        mask_bool = masks[local_idx].bool().cpu()
        x_val = cache.x.to(device=device, dtype=torch.float32)
        idx_val = cache.topk_idx.to(device=device)
        w_val = cache.topk_weights.to(device=device, dtype=torch.float64)

        y_intact = adapter.forward_routed_fp64(x_val, idx_val, w_val)
        override: dict[int, Tensor] = {}
        for e in range(adapter.num_experts):
            w_orig = adapter.get_down_weight(e).to(device=device, dtype=torch.float64)
            m_e = mask_bool[e].to(device=device, dtype=torch.float64).unsqueeze(0)
            override[e] = w_orig * m_e
        y_masked = adapter.forward_routed_fp64(x_val, idx_val, w_val, down_weights_override=override)
        denom = float(torch.linalg.norm(y_intact).item())
        rel = float(torch.linalg.norm(y_masked - y_intact).item()) / max(denom, 1e-12) if denom > 0 else 0.0
        out[local_idx] = rel
    return out


# ---------------------------------------------------------------------------
# Phase 0: Gate-0 Kill Test (Intact vs Attn-Only on P2 & L4-B)
# ---------------------------------------------------------------------------

def run_phase_gate0(
    *,
    intact_slice: FrozenHFSlice,
    out_dir: Path,
    device: torch.device,
    steps: int,
    batch_size: int,
    lr: float,
    seed: int,
    dry: bool,
    resume: bool,
) -> dict[str, Any]:
    gate0_path = out_dir / "gate0_kill_test.json"
    if resume and _is_valid_json(gate0_path):
        print(f"[Exp10A Phase 0: gate0] Resuming from {gate0_path}", flush=True)
        return _read_json(gate0_path)

    print("=" * 72, flush=True)
    print("[Exp10A Phase 0: gate0] Kill Test: intact vs attn_only on p2 & l4b", flush=True)
    print("=" * 72, flush=True)

    results_by_cond: dict[str, dict[str, Any]] = {}
    for cond in ("intact", "attn_only"):
        backbone, owned_clone = _materialize_condition_backbone(
            intact_slice, cond, carving_artifacts=None, seed=seed
        )
        try:
            results_by_cond[cond] = {}
            for tk in GATE0_TASKS:
                model, rec = _train_or_load_adapter(
                    backbone=backbone,
                    cond=cond,
                    task_key=tk,
                    out_dir=out_dir,
                    device=device,
                    steps=steps,
                    batch_size=batch_size,
                    lr=lr,
                    seed=seed,
                    dry=dry,
                    resume=resume,
                )
                results_by_cond[cond][tk] = rec["final_eval"]
                del model
        finally:
            if owned_clone is not None:
                del owned_clone
            _cleanup_cuda()

    task_verdicts: dict[str, Any] = {}
    any_degraded = False
    for tk in GATE0_TASKS:
        intact_eval = results_by_cond["intact"][tk]
        attn_eval = results_by_cond["attn_only"][tk]
        max_len_key = str(max(int(k) for k in intact_eval.keys()))
        intact_mse = float(intact_eval[max_len_key])
        attn_mse = float(attn_eval[max_len_key])
        delta_mse = attn_mse - intact_mse
        ratio = attn_mse / max(intact_mse, 1e-12)
        degraded = bool(delta_mse > 0.02 and ratio > 1.15)
        any_degraded = any_degraded or degraded
        task_verdicts[tk] = {
            "eval_length_key": max_len_key,
            "intact_eval": intact_eval,
            "attn_only_eval": attn_eval,
            "intact_max_len_mse": intact_mse,
            "attn_only_max_len_mse": attn_mse,
            "delta_mse": delta_mse,
            "degradation_ratio": ratio,
            "sharp_degradation": degraded,
        }
        status = "PASS (MoE MLPs causally necessary!)" if degraded else "WARN (weak/no attn_only degradation)"
        print(
            f"[GATE0 {tk.upper()} L{max_len_key}] intact={intact_mse:.4f} vs attn_only={attn_mse:.4f} "
            f"(delta={delta_mse:+.4f}, ratio={ratio:.2f}x) -> {status}",
            flush=True,
        )

    payload = {
        "phase": "gate0",
        "tasks": list(GATE0_TASKS),
        "mlp_causally_necessary": any_degraded,
        "verdicts": task_verdicts,
    }
    _write_json_atomic(gate0_path, payload)
    return payload


# ---------------------------------------------------------------------------
# Phase 1: Domain-Blind Carving & fp64 Cholesky W_down Refit
# ---------------------------------------------------------------------------

def run_phase_carve(
    *,
    intact_slice: FrozenHFSlice,
    model_id: str,
    start_layer: int,
    keep_frac: float,
    calib_tokens: int,
    seq_len: int,
    out_dir: Path,
    device: torch.device,
    compute_dtype: torch.dtype,
    seed: int,
    dry: bool,
    resume: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    audit_path = out_dir / "carve" / "carving_audit.json"
    artifacts_path = out_dir / "ckpts" / "carving_artifacts.pt"

    if resume and _is_valid_json(audit_path) and artifacts_path.is_file():
        print(f"[Exp10A Phase 1: carve] Resuming from {audit_path} & {artifacts_path}", flush=True)
        return _read_json(audit_path), torch.load(artifacts_path, map_location="cpu", weights_only=False)

    print("=" * 72, flush=True)
    print(f"[Exp10A Phase 1: carve] Domain-blind English prose carving (keep_frac={keep_frac})", flush=True)
    print("=" * 72, flush=True)

    t0 = time.time()
    if dry:
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + 101)
        h_dim = int(intact_slice.hidden_dim)
        # 4 batches of [2, 16, H] = 128 tokens each for D_fit and D_val
        h_fit_batches = [torch.randn(2, 16, h_dim, generator=gen) * 0.5 for _ in range(4)]
        h_val_batches = [torch.randn(2, 16, h_dim, generator=gen) * 0.5 for _ in range(4)]
        calib_meta: dict[str, Any] = {
            "source": "synthetic_dry_hidden_states",
            "seq_len": 16,
            "n_seqs_fit": 8,
            "n_seqs_val": 8,
            "tokens_fit": 128,
            "tokens_val": 128,
        }
    else:
        fit_ids, val_ids, calib_meta = _build_domain_blind_token_splits(
            model_id=model_id,
            calib_tokens=calib_tokens,
            seq_len=seq_len,
        )
        print(
            f"[Exp10A Carve] Streaming prefix L0..{start_layer - 1} for "
            f"{calib_meta['tokens_fit']} fit + {calib_meta['tokens_val']} val tokens "
            f"(source={calib_meta['source']})",
            flush=True,
        )
        h_all_batches = stream_prefix_hidden_states(
            model_id_or_dir=model_id,
            input_ids_list=fit_ids + val_ids,
            start_layer=start_layer,
            device=device,
            compute_dtype=compute_dtype,
        )
        n_fit = len(fit_ids)
        h_fit_batches = h_all_batches[:n_fit]
        h_val_batches = h_all_batches[n_fit:]

    io_fit = capture_moe_layer_io(
        intact_slice,
        h_fit_batches,
        skip_bos=not dry,
        store_device="cpu",
    )
    io_val = capture_moe_layer_io(
        intact_slice,
        h_val_batches,
        skip_bos=not dry,
        store_device="cpu",
    )
    del h_fit_batches, h_val_batches
    _cleanup_cuda()

    scores = score_moe_neurons(intact_slice, io_fit, device=device)

    moe_indices = list_moe_layer_indices(intact_slice)
    masks_core: dict[int, Tensor] = {}
    masks_comp: dict[int, Tensor] = {}
    masks_rand: dict[int, Tensor] = {}
    masks_topn: dict[int, Tensor] = {}
    masks_l2: dict[int, Tensor] = {}

    for local_idx in moe_indices:
        sc = scores[local_idx]
        m_core = build_topk_mask(sc.scores_pull, keep_frac)
        m_l2 = build_topk_mask(sc.scores_l2, keep_frac)
        m_topn = build_topk_mask(sc.scores_top_norm, keep_frac)
        keep_count = int(m_core.sum().item())
        digest = hashlib.sha256(f"exp10_rand::{seed}::{local_idx}".encode()).digest()
        layer_seed = int.from_bytes(digest[:8], "little", signed=False) % (2**63 - 1)
        m_rand = build_random_mask(tuple(m_core.shape), keep_count=keep_count, seed=layer_seed)

        masks_core[local_idx] = m_core.cpu()
        masks_comp[local_idx] = (~m_core).cpu()
        masks_rand[local_idx] = m_rand.cpu()
        masks_topn[local_idx] = m_topn.cpu()
        masks_l2[local_idx] = m_l2.cpu()

    # Closed-form fp64 Cholesky W_down refit for core_chol and random_chol
    core_chol_res = apply_moe_carving(
        intact_slice,
        mode="core_chol",
        keep_frac=keep_frac,
        scores=scores,
        io_fit=io_fit,
        io_val=io_val,
        seed=seed,
        ridge_grid=DEFAULT_RIDGE_GRID,
        clone=True,
        device=device,
    )
    sparse_core_chol = _extract_sparse_down_weights(core_chol_res.slice_model, core_chol_res.masks)
    core_chol_stats = core_chol_res.layer_stats
    del core_chol_res
    _cleanup_cuda()

    rand_chol_res = apply_moe_carving(
        intact_slice,
        mode="random_chol",
        keep_frac=keep_frac,
        scores=scores,
        io_fit=io_fit,
        io_val=io_val,
        seed=seed,
        ridge_grid=DEFAULT_RIDGE_GRID,
        clone=True,
        device=device,
    )
    sparse_rand_chol = _extract_sparse_down_weights(rand_chol_res.slice_model, rand_chol_res.masks)
    rand_chol_stats = rand_chol_res.layer_stats
    del rand_chol_res
    _cleanup_cuda()

    # Validation relative reconstruction errors for complement & top_norm raw masks
    rel_raw_comp = _compute_layer_rel_raw_val(intact_slice, masks_comp, io_val, device=device)
    rel_raw_topn = _compute_layer_rel_raw_val(intact_slice, masks_topn, io_val, device=device)

    per_layer_audit: dict[str, Any] = {}
    for local_idx in moe_indices:
        g_idx = int(intact_slice.layer_indices[local_idx])
        c_st = core_chol_stats[local_idx]
        r_st = rand_chol_stats[local_idx]
        per_layer_audit[str(local_idx)] = {
            "local_layer_idx": local_idx,
            "global_layer_idx": g_idx,
            "gram_trace": float(scores[local_idx].gram_trace),
            "core_chol": c_st,
            "random_chol": r_st,
            "complement_rel_raw": float(rel_raw_comp[local_idx]),
            "top_norm_rel_raw": float(rel_raw_topn[local_idx]),
            "jaccard": {
                "core_vs_l2": jaccard_overlap(masks_core[local_idx], masks_l2[local_idx]),
                "core_vs_top_norm": jaccard_overlap(masks_core[local_idx], masks_topn[local_idx]),
                "core_vs_random": jaccard_overlap(masks_core[local_idx], masks_rand[local_idx]),
                "core_vs_complement": jaccard_overlap(masks_core[local_idx], masks_comp[local_idx]),
            },
            "expert_survival": {
                "core": _summarize_expert_survival(masks_core[local_idx]),
                "top_norm": _summarize_expert_survival(masks_topn[local_idx]),
                "random": _summarize_expert_survival(masks_rand[local_idx]),
            },
        }
        print(
            f"[Carve L{g_idx}] core rel_raw={c_st['rel_raw']:.4f} -> rel_chol={c_st['rel_chol']:.4f} "
            f"(lam={c_st['best_lambda']:.1e}) | rand rel_raw={r_st['rel_raw']:.4f} -> "
            f"rel_chol={r_st['rel_chol']:.4f} | surviving_experts="
            f"{per_layer_audit[str(local_idx)]['expert_survival']['core']['surviving_experts']}/"
            f"{per_layer_audit[str(local_idx)]['expert_survival']['core']['total_experts']}",
            flush=True,
        )

    global_jaccard = {
        "core_vs_l2": jaccard_overlap(masks_core, masks_l2),
        "core_vs_top_norm": jaccard_overlap(masks_core, masks_topn),
        "core_vs_random": jaccard_overlap(masks_core, masks_rand),
        "core_vs_complement": jaccard_overlap(masks_core, masks_comp),
    }

    audit_payload: dict[str, Any] = {
        "phase": "carve",
        "model_id": model_id,
        "keep_frac": float(keep_frac),
        "seed": int(seed),
        "calibration": calib_meta,
        "global_jaccard": global_jaccard,
        "mean_core_rel_raw": float(
            sum(core_chol_stats[i]["rel_raw"] for i in moe_indices) / len(moe_indices)
        ),
        "mean_core_rel_chol": float(
            sum(core_chol_stats[i]["rel_chol"] for i in moe_indices) / len(moe_indices)
        ),
        "mean_random_rel_raw": float(
            sum(rand_chol_stats[i]["rel_raw"] for i in moe_indices) / len(moe_indices)
        ),
        "mean_random_rel_chol": float(
            sum(rand_chol_stats[i]["rel_chol"] for i in moe_indices) / len(moe_indices)
        ),
        "layers": per_layer_audit,
        "wall_s": round(time.time() - t0, 2),
    }
    artifacts_payload: dict[str, Any] = {
        "keep_frac": float(keep_frac),
        "seed": int(seed),
        "masks": {
            "core": masks_core,
            "complement": masks_comp,
            "random": masks_rand,
            "top_norm": masks_topn,
            "l2": masks_l2,
        },
        "sparse_refit_down": {
            "core_chol": sparse_core_chol,
            "random_chol": sparse_rand_chol,
        },
    }

    _write_json_atomic(audit_path, audit_payload)
    _save_torch_atomic(artifacts_path, artifacts_payload)
    del io_fit, io_val, scores
    _cleanup_cuda()
    return audit_payload, artifacts_payload


# ---------------------------------------------------------------------------
# Phase 2: Full Zero-Confound Transfer Ablation Matrix
# ---------------------------------------------------------------------------

def run_phase_transfer(
    *,
    intact_slice: FrozenHFSlice,
    carving_artifacts: dict[str, Any] | None,
    tasks: Sequence[str],
    out_dir: Path,
    device: torch.device,
    steps: int,
    batch_size: int,
    lr: float,
    seed: int,
    dry: bool,
    resume: bool,
    reusable_pairs: set[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    print("=" * 72, flush=True)
    print(
        f"[Exp10A Phase 2: transfer] {len(TRANSFER_CONDITIONS)} conditions x {list(tasks)}",
        flush=True,
    )
    print("=" * 72, flush=True)

    reuse_set = reusable_pairs or set()
    summary: dict[str, dict[str, Any]] = {}
    for cond in TRANSFER_CONDITIONS:
        summary[cond] = {}
        pending_tasks = [
            tk
            for tk in tasks
            if not (
                (resume or (cond, tk) in reuse_set)
                and _is_valid_json(_transfer_json_path(out_dir, cond, tk))
                and _adapter_ckpt_path(out_dir, cond, tk).is_file()
            )
        ]
        if not pending_tasks:
            for tk in tasks:
                rec = _read_json(_transfer_json_path(out_dir, cond, tk))
                summary[cond][tk] = rec["final_eval"]
            print(f"[Exp10A Transfer] Skipping completed condition {cond!r}", flush=True)
            continue

        backbone, owned_clone = _materialize_condition_backbone(
            intact_slice, cond, carving_artifacts=carving_artifacts, seed=seed
        )
        try:
            for tk in tasks:
                model, rec = _train_or_load_adapter(
                    backbone=backbone,
                    cond=cond,
                    task_key=tk,
                    out_dir=out_dir,
                    device=device,
                    steps=steps,
                    batch_size=batch_size,
                    lr=lr,
                    seed=seed,
                    dry=dry,
                    resume=resume or ((cond, tk) in reuse_set),
                )
                summary[cond][tk] = rec["final_eval"]
                del model
        finally:
            if owned_clone is not None:
                del owned_clone
            _cleanup_cuda()

    return summary


# ---------------------------------------------------------------------------
# Phase 3 & 4 Helpers: Dense Qwen2.5-7B Reference & Stitch Maps
# ---------------------------------------------------------------------------

def _load_dense_reference_slice(
    *,
    qwen7b_id: str,
    qwen7b_start: int,
    qwen7b_end: int,
    device: torch.device,
    compute_dtype: torch.dtype,
    dry: bool,
) -> FrozenHFSlice:
    if dry:
        return _make_dry_dense_slice().to(device)
    return FrozenHFSlice.from_pretrained_selective(
        qwen7b_id,
        start=int(qwen7b_start),
        end=int(qwen7b_end) - 1,
        compute_dtype=compute_dtype,
        mode="pretrained",
        device=device,
    )


def _ensure_qwen7b_adapters(
    *,
    qwen7b_slice: FrozenHFSlice,
    tasks: Sequence[str],
    out_dir: Path,
    device: torch.device,
    steps: int,
    batch_size: int,
    lr: float,
    seed: int,
    dry: bool,
    resume: bool,
) -> dict[str, LinearTransferModel]:
    models: dict[str, LinearTransferModel] = {}
    for tk in tasks:
        model, _ = _train_or_load_adapter(
            backbone=qwen7b_slice,
            cond="qwen7b",
            task_key=tk,
            out_dir=out_dir,
            device=device,
            steps=steps,
            batch_size=batch_size,
            lr=lr,
            seed=seed,
            dry=dry,
            resume=resume,
        )
        models[tk] = model
    return models


def _tomo_query_positions(task_key: str, length: int) -> Tensor:
    q_start = int(length) // 2
    t_idx = torch.arange(q_start, int(length), dtype=torch.long)
    if task_key in ("c1a", "p2"):
        return 2 * t_idx + 1
    raise ValueError(f"Unsupported tomography task_key: {task_key!r}")


@torch.no_grad()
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
    seed: int = 10701,
) -> dict[str, Any]:
    task_id = task.name if hasattr(task, "name") else type(task).__name__
    za_chunks: list[Tensor] = []
    zb_chunks: list[Tensor] = []
    n_batches = max(1, math.ceil(n_cal / batch_size))
    for bi in range(n_batches):
        cur_bs = min(batch_size, n_cal - bi * batch_size)
        if cur_bs <= 0:
            break
        b_seed = derive_seed(f"exp10a_tomo_cal::{seed}::{task_id}::{cal_length}::{bi}")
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


# ---------------------------------------------------------------------------
# Phase 3: Cross-Family Zero-Shot Stitching (Carved MoE <-> Dense Qwen2.5-7B)
# ---------------------------------------------------------------------------

def run_phase_stitch(
    *,
    intact_slice: FrozenHFSlice,
    qwen7b_slice: FrozenHFSlice,
    qwen7b_models: dict[str, LinearTransferModel],
    carving_artifacts: dict[str, Any] | None,
    out_dir: Path,
    device: torch.device,
    steps: int,
    batch_size: int,
    lr: float,
    seed: int,
    dry: bool,
    resume: bool,
) -> dict[str, Any]:
    stitch_path = out_dir / "stitch" / "crystal_to_qwen7b.json"
    if resume and _is_valid_json(stitch_path):
        print(f"[Exp10A Phase 3: stitch] Resuming from {stitch_path}", flush=True)
        return _read_json(stitch_path)

    print("=" * 72, flush=True)
    print(
        f"[Exp10A Phase 3: stitch] Bidirectional Ridge stitching "
        f"{list(STITCH_CONDITIONS)} <-> Qwen2.5-7B on {list(STITCH_TASKS)}",
        flush=True,
    )
    print("=" * 72, flush=True)

    split_moe = len(intact_slice.layers) // 2
    split_q7 = len(qwen7b_slice.layers) // 2
    cal_len = 8 if dry else 32
    test_len = 16 if dry else 64
    n_cal = 8 if dry else 256
    n_test = 8 if dry else 256
    eval_bs = 4 if dry else 32

    results: dict[str, dict[str, Any]] = {}
    for cond in STITCH_CONDITIONS:
        results[cond] = {}
        backbone, owned_clone = _materialize_condition_backbone(
            intact_slice, cond, carving_artifacts=carving_artifacts, seed=seed
        )
        try:
            for tk in STITCH_TASKS:
                moe_model, _ = _train_or_load_adapter(
                    backbone=backbone,
                    cond=cond,
                    task_key=tk,
                    out_dir=out_dir,
                    device=device,
                    steps=steps,
                    batch_size=batch_size,
                    lr=lr,
                    seed=seed,
                    dry=dry,
                    resume=True,
                )
                task_ev = _make_task(tk, dry=dry, for_train=False)
                st_res = evaluate_zero_shot_stitch(
                    model_a=moe_model,
                    model_b=qwen7b_models[tk],
                    split_a=split_moe,
                    split_b=split_q7,
                    task=task_ev,
                    cal_length=cal_len,
                    test_length=test_len,
                    device=device,
                    n_cal=n_cal,
                    n_test=n_test,
                    batch_size=eval_bs,
                    trivial_metric=1.0,
                )
                results[cond][tk] = st_res
                print(
                    f"[Stitch {cond} <-> qwen7b | {tk}] "
                    f"A->B skill={st_res['a_to_b']['normalized_skill']:.3f} "
                    f"(shuf={st_res['a_to_b']['controls']['episode_shuffled']['normalized_skill']:.3f}) | "
                    f"B->A skill={st_res['b_to_a']['normalized_skill']:.3f}",
                    flush=True,
                )
                del moe_model
        finally:
            if owned_clone is not None:
                del owned_clone
            _cleanup_cuda()

    payload = {
        "phase": "stitch",
        "split_moe": int(split_moe),
        "split_qwen7b": int(split_q7),
        "conditions": list(STITCH_CONDITIONS),
        "tasks": list(STITCH_TASKS),
        "results": results,
    }
    _write_json_atomic(stitch_path, payload)
    return payload


# ---------------------------------------------------------------------------
# Phase 4: Truncated-SVD Rank Curve & Sufficient-Statistics Tomography
# ---------------------------------------------------------------------------

@torch.no_grad()
def _run_directed_tomography(
    *,
    model_a: nn.Module,
    model_b: nn.Module,
    split_a: int,
    split_b: int,
    task: Any,
    task_key: str,
    device: torch.device,
    dry: bool,
    seed: int,
) -> dict[str, Any]:
    cal_len = 8 if dry else 32
    n_cal = 8 if dry else 256
    bs = 4 if dry else 32

    fit = _fit_task_stitch_map_with_means(
        model_a=model_a,
        model_b=model_b,
        split_a=split_a,
        split_b=split_b,
        task=task,
        cal_length=cal_len,
        n_cal=n_cal,
        batch_size=bs,
        device=device,
        seed=seed,
    )
    S, b, mu_src, mu_dst = fit["S"], fit["b"], fit["mx"], fit["my"]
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
        batch_size=bs,
        device=device,
        seed=seed + 10,
        trivial_metric=1.0,
    )

    tomo_len = 8 if dry else 32
    n_ep = 8 if dry else 128
    q_pos = _tomo_query_positions(task_key, tomo_len).to(device)

    z_chunks: list[Tensor] = []
    tgt_chunks: dict[str, list[Tensor]] = {}
    ep_id_chunks: list[Tensor] = []
    ep_offset = 0
    n_batches = max(1, math.ceil(n_ep / bs))
    for bi in range(n_batches):
        cur_bs = min(bs, n_ep - bi * bs)
        if cur_bs <= 0:
            break
        b_seed = derive_seed(f"exp10a_tomo_stats::{seed}::{task_key}::{tomo_len}::{bi}")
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
        z_sel = cap_b[int(split_b)][:, -T:, :].index_select(1, q_pos).detach().cpu().float()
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
        seed=seed + 20,
        device=svd_dev,
    )
    return {
        "task_key": task_key,
        "split_a": int(split_a),
        "split_b": int(split_b),
        "r_sub_used": int(r_sub),
        "fit_val_hidden_r2": float(fit["val_hidden_r2"]),
        "svd_stitch_curve": curve,
        "sufficient_stats_tomography": tomo,
    }


def run_phase_tomography(
    *,
    intact_slice: FrozenHFSlice,
    qwen7b_slice: FrozenHFSlice,
    qwen7b_models: dict[str, LinearTransferModel],
    carving_artifacts: dict[str, Any] | None,
    out_dir: Path,
    device: torch.device,
    steps: int,
    batch_size: int,
    lr: float,
    seed: int,
    dry: bool,
    resume: bool,
) -> dict[str, Any]:
    tomo_path = out_dir / "tomography" / "crystal_tomography.json"
    if resume and _is_valid_json(tomo_path):
        print(f"[Exp10A Phase 4: tomography] Resuming from {tomo_path}", flush=True)
        return _read_json(tomo_path)

    print("=" * 72, flush=True)
    print(
        f"[Exp10A Phase 4: tomography] SVD curve & sufficient-stats tomography for "
        f"{list(TOMOGRAPHY_CONDITIONS)} <-> Qwen2.5-7B on {list(TOMOGRAPHY_TASKS)}",
        flush=True,
    )
    print("=" * 72, flush=True)

    split_moe = len(intact_slice.layers) // 2
    split_q7 = len(qwen7b_slice.layers) // 2

    results: dict[str, dict[str, Any]] = {}
    for ci, cond in enumerate(TOMOGRAPHY_CONDITIONS):
        results[cond] = {}
        backbone, owned_clone = _materialize_condition_backbone(
            intact_slice, cond, carving_artifacts=carving_artifacts, seed=seed
        )
        try:
            for ti, tk in enumerate(TOMOGRAPHY_TASKS):
                moe_model, _ = _train_or_load_adapter(
                    backbone=backbone,
                    cond=cond,
                    task_key=tk,
                    out_dir=out_dir,
                    device=device,
                    steps=steps,
                    batch_size=batch_size,
                    lr=lr,
                    seed=seed,
                    dry=dry,
                    resume=True,
                )
                task_ev = _make_task(tk, dry=dry, for_train=False)
                base_seed = 10800 + ci * 100 + ti * 30
                m2q = _run_directed_tomography(
                    model_a=moe_model,
                    model_b=qwen7b_models[tk],
                    split_a=split_moe,
                    split_b=split_q7,
                    task=task_ev,
                    task_key=tk,
                    device=device,
                    dry=dry,
                    seed=base_seed,
                )
                q2m = _run_directed_tomography(
                    model_a=qwen7b_models[tk],
                    model_b=moe_model,
                    split_a=split_q7,
                    split_b=split_moe,
                    task=task_ev,
                    task_key=tk,
                    device=device,
                    dry=dry,
                    seed=base_seed + 1000,
                )
                results[cond][tk] = {
                    "moe_to_qwen7b": m2q,
                    "qwen7b_to_moe": q2m,
                }
                print(
                    f"[Tomo {cond} <-> qwen7b | {tk}] "
                    f"M->Q erank={m2q['svd_stitch_curve']['erank']:.2f} r95={m2q['svd_stitch_curve']['r_95']} | "
                    f"Q->M erank={q2m['svd_stitch_curve']['erank']:.2f} r95={q2m['svd_stitch_curve']['r_95']}",
                    flush=True,
                )
                del moe_model
        finally:
            if owned_clone is not None:
                del owned_clone
            _cleanup_cuda()

    payload = {
        "phase": "tomography",
        "split_moe": int(split_moe),
        "split_qwen7b": int(split_q7),
        "conditions": list(TOMOGRAPHY_CONDITIONS),
        "tasks": list(TOMOGRAPHY_TASKS),
        "results": results,
    }
    _write_json_atomic(tomo_path, payload)
    return payload


# ---------------------------------------------------------------------------
# CLI & Main Orchestrator
# ---------------------------------------------------------------------------

def _parse_csv_subset(raw: str, valid: tuple[str, ...], flag_name: str) -> list[str]:
    items = [tok.strip().lower() for tok in raw.split(",") if tok.strip()]
    if not items:
        raise ValueError(f"{flag_name} must specify at least one item from {valid}")
    invalid = [x for x in items if x not in valid]
    if invalid:
        raise ValueError(f"Invalid {flag_name} entries {invalid}; expected subset of {valid}")
    # Deduplicate preserving order
    seen: set[str] = set()
    out: list[str] = []
    for x in items:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Exp 10A: The Algorithmic Crystal (Core vs. Encyclopedia Dissection)"
    )
    parser.add_argument("--model-id", type=str, default="Qwen/Qwen3-30B-A3B")
    parser.add_argument("--start-layer", type=int, default=16)
    parser.add_argument("--end-layer", type=int, default=24)
    parser.add_argument("--keep-frac", type=float, default=0.03)
    parser.add_argument("--out-dir", type=str, default="studies/borrowed_geometry/results/exp10a")
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--dtype", type=str, default="bfloat16", choices=["bfloat16", "float32"])
    parser.add_argument(
        "--phases",
        type=str,
        default="gate0,carve,transfer,stitch,tomography",
        help="Comma-separated subset of gate0,carve,transfer,stitch,tomography",
    )
    parser.add_argument(
        "--tasks",
        type=str,
        default="p2,l4b,c1a",
        help="Comma-separated subset of p2,l4b,c1a",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry", action="store_true")
    parser.add_argument("--calib-tokens", type=int, default=65536)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--qwen7b-id", type=str, default="Qwen/Qwen2.5-7B")
    parser.add_argument("--qwen7b-start", type=int, default=8)
    parser.add_argument("--qwen7b-end", type=int, default=16)
    return parser.parse_args(argv)


def run_exp10a(args: argparse.Namespace) -> dict[str, Any]:
    phases = _parse_csv_subset(args.phases, VALID_PHASES, "--phases")
    tasks = _parse_csv_subset(args.tasks, VALID_TASKS, "--tasks")
    if not (0.0 < float(args.keep_frac) < 1.0):
        raise ValueError(f"--keep-frac must be in (0, 1), got {args.keep_frac}")
    if int(args.start_layer) < 0 or int(args.end_layer) <= int(args.start_layer):
        raise ValueError(
            f"Invalid layer range [{args.start_layer}, {args.end_layer}); require 0 <= start < end"
        )
    if int(args.calib_tokens) < 2:
        raise ValueError(f"--calib-tokens must be >= 2, got {args.calib_tokens}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dev_str = "cpu" if args.dry else args.device
    device = torch.device(dev_str)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested, but CUDA is not available")
    compute_dtype = torch.float32 if args.dry else _resolve_dtype(args.dtype, device)

    t_start = time.time()
    print(
        f"[Exp10A] model={args.model_id} slice=L{args.start_layer}..{args.end_layer - 1} "
        f"keep_frac={args.keep_frac} phases={phases} tasks={tasks} "
        f"device={device} dtype={compute_dtype} dry={args.dry} resume={args.resume}",
        flush=True,
    )

    # Load ONE intact base slice on target device (kept resident; carved clones freed immediately)
    if args.dry:
        intact_slice = _make_dry_moe_slice().to(device)
    else:
        intact_slice = FrozenHFSlice.from_pretrained_selective(
            args.model_id,
            start=int(args.start_layer),
            end=int(args.end_layer) - 1,
            compute_dtype=compute_dtype,
            mode="pretrained",
            device=device,
        )

    phase_outputs: dict[str, Any] = {}
    carving_artifacts: dict[str, Any] | None = None
    artifacts_path = out_dir / "ckpts" / "carving_artifacts.pt"
    if artifacts_path.is_file():
        carving_artifacts = torch.load(artifacts_path, map_location="cpu", weights_only=False)

    # Phase 0: Gate-0 kill test
    gate0_reusable_pairs: set[tuple[str, str]] = set()
    if "gate0" in phases:
        phase_outputs["gate0"] = run_phase_gate0(
            intact_slice=intact_slice,
            out_dir=out_dir,
            device=device,
            steps=args.steps,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed,
            dry=args.dry,
            resume=args.resume,
        )
        for cond in ("intact", "attn_only"):
            for tk in GATE0_TASKS:
                gate0_reusable_pairs.add((cond, tk))

    # Phase 1: Domain-blind carving + Cholesky W_down refit
    if "carve" in phases:
        carve_audit, carving_artifacts = run_phase_carve(
            intact_slice=intact_slice,
            model_id=args.model_id,
            start_layer=args.start_layer,
            keep_frac=args.keep_frac,
            calib_tokens=args.calib_tokens,
            seq_len=args.seq_len,
            out_dir=out_dir,
            device=device,
            compute_dtype=compute_dtype,
            seed=args.seed,
            dry=args.dry,
            resume=args.resume,
        )
        phase_outputs["carve"] = carve_audit

    # Phase 2: Full 10-condition transfer ablation matrix
    if "transfer" in phases:
        phase_outputs["transfer"] = run_phase_transfer(
            intact_slice=intact_slice,
            carving_artifacts=carving_artifacts,
            tasks=tasks,
            out_dir=out_dir,
            device=device,
            steps=args.steps,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed,
            dry=args.dry,
            resume=args.resume,
            reusable_pairs=gate0_reusable_pairs,
        )

    # Phase 3 & 4: Dense Qwen2.5-7B cross-family stitching & tomography
    if "stitch" in phases or "tomography" in phases:
        qwen7b_slice = _load_dense_reference_slice(
            qwen7b_id=args.qwen7b_id,
            qwen7b_start=args.qwen7b_start,
            qwen7b_end=args.qwen7b_end,
            device=device,
            compute_dtype=compute_dtype,
            dry=args.dry,
        )
        try:
            qwen7b_models = _ensure_qwen7b_adapters(
                qwen7b_slice=qwen7b_slice,
                tasks=STITCH_TASKS,
                out_dir=out_dir,
                device=device,
                steps=args.steps,
                batch_size=args.batch_size,
                lr=args.lr,
                seed=args.seed,
                dry=args.dry,
                resume=args.resume,
            )
            if "stitch" in phases:
                phase_outputs["stitch"] = run_phase_stitch(
                    intact_slice=intact_slice,
                    qwen7b_slice=qwen7b_slice,
                    qwen7b_models=qwen7b_models,
                    carving_artifacts=carving_artifacts,
                    out_dir=out_dir,
                    device=device,
                    steps=args.steps,
                    batch_size=args.batch_size,
                    lr=args.lr,
                    seed=args.seed,
                    dry=args.dry,
                    resume=args.resume,
                )
            if "tomography" in phases:
                phase_outputs["tomography"] = run_phase_tomography(
                    intact_slice=intact_slice,
                    qwen7b_slice=qwen7b_slice,
                    qwen7b_models=qwen7b_models,
                    carving_artifacts=carving_artifacts,
                    out_dir=out_dir,
                    device=device,
                    steps=args.steps,
                    batch_size=args.batch_size,
                    lr=args.lr,
                    seed=args.seed,
                    dry=args.dry,
                    resume=args.resume,
                )
            del qwen7b_models
        finally:
            del qwen7b_slice
            _cleanup_cuda()

    summary = {
        "model_id": args.model_id,
        "start_layer": int(args.start_layer),
        "end_layer": int(args.end_layer),
        "keep_frac": float(args.keep_frac),
        "phases_run": phases,
        "tasks": tasks,
        "dry": bool(args.dry),
        "resume": bool(args.resume),
        "total_wall_s": round(time.time() - t_start, 2),
        "outputs": {
            "gate0": str(out_dir / "gate0_kill_test.json"),
            "carve_audit": str(out_dir / "carve" / "carving_audit.json"),
            "carve_artifacts": str(out_dir / "ckpts" / "carving_artifacts.pt"),
            "stitch": str(out_dir / "stitch" / "crystal_to_qwen7b.json"),
            "tomography": str(out_dir / "tomography" / "crystal_tomography.json"),
        },
    }
    _write_json_atomic(out_dir / "summary.json", summary)
    print(f"[Exp10A] Complete in {summary['total_wall_s']:.2f}s -> {out_dir}", flush=True)
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    run_exp10a(args)


if __name__ == "__main__":
    main()
