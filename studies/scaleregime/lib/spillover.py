"""Instrument I3 (Compositional Causal Isolation / Off-Target Spillover) for SCALEREGIME.

Measures compositional causal isolation (S_off and dS_off) across Dense MLPs and
3D-parameter MoE experts (transformers 5.22.x signatures) while staying memory-safe
on 32B/35B bf16 models on a single 96 GiB GPU:

1. Memory-Safe Attribution:
   - Freezes all model parameters (requires_grad_(False) -> 0 bytes parameter grads).
   - Early-exits forward passes immediately at target layer l_T (skips layers > l_T
     and lm_head completely).
   - Uses gradient checkpointing (use_reentrant=False) on upstream layers 0..l_T-1
     and lightweight per-layer backward hooks accumulating fp32 attribution directly
     into [N_l] buffers while freeing activations immediately.
   - Supports both Dense MLPs (Qwen3MLP, Gemma4TextMLP) and 3D-parameter MoE Experts
     (Qwen3MoeExperts, Qwen3_5MoeExperts, Gemma4TextExperts, OlmoeExperts) where
     upstream neuron indices live in [0, E * d_exp) via u = expert_id * d_exp + local_idx.

2. Disjoint Pair Harvesting & Matched Random Control (G_MATCH_I3):
   - Single early-exit scan computes corpus mean activation, conditional mean activation,
     mean absolute activation, mean squared activation, and write norm ||W_down[:, u]||_2
     across upstream layers, plus streaming top-k_ctx triggering contexts at target depths
     l_T / L in {0.25, 0.50, 0.75}.
   - Samples disjoint target pairs (A, B) with zero shared (doc_id, pos) and centered
     mean context cosine similarity < 0.15.
   - Layer-by-layer stratified bin matching + global residual swap refinement matches
     rand_matched to U_B on BOTH summed |a_bar| AND summed |a_bar| * ||W_down[:, u]||_2
     within +-10% on >= 85% of pairs (G_MATCH_I3).

3. Interventions, Theory Diagnostics (THEORY_SYNTHESIS.md §5), and Gates:
   - Evaluates identity, own, cross, and rand_matched in BOTH all_pos and marked_only modes.
   - Logs residual-stream radial norm shift delta||x_{l_T}||_2 / ||x_{l_T}||_2 under
     cross vs rand_matched (RMSNorm radial gain coupling) and upstream driver overlap
     (|U_A cap U_B| / |U_A cup U_B| and |U_A cap U_B| / m).
   - Computes paired 10,000-draw bootstrap 95% CIs for S_off and dS_off, harvests real
     next-token samples (samples/i3_samples.jsonl), and evaluates G_MATCH_I3 + G_SAMPLES.
"""

from __future__ import annotations

import functools
import inspect
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .gates import (
    compute_verdict,
    gate_match_i3,
    gate_samples,
    write_jsonl_strict,
)
from .hooks import LayerTarget, find_mlp_layers
from .stats import paired_bootstrap_ci, sha256_seed


class _EarlyStopForward(Exception):
    """Internal sentinel exception to abort forward pass immediately at target layer l_T."""


@dataclass
class I3Config:
    depth_fracs: tuple[float, ...] = (0.25, 0.50, 0.75)
    n_pairs: int = 32
    k_ctx: int = 16
    m_drivers: int = 32
    max_cos_sim: float = 0.15
    attr_batch_size: int = 4
    eval_batch_size: int = 16
    scan_batch_size: int = 16
    use_grad_checkpointing: bool = True
    branch: str = "auto"  # "auto" | "dense" | "moe"
    n_boot: int = 10000
    seed: int = 0
    s_off_denom_floor: float = 0.05

    def validate(self) -> None:
        if not self.depth_fracs:
            raise ValueError("depth_fracs must be non-empty")
        for f in self.depth_fracs:
            if not (0.0 < f < 1.0):
                raise ValueError(f"depth_frac must be in (0, 1), got {f}")
        if self.n_pairs < 1:
            raise ValueError(f"n_pairs must be >= 1, got {self.n_pairs}")
        if self.k_ctx < 1:
            raise ValueError(f"k_ctx must be >= 1, got {self.k_ctx}")
        if self.m_drivers < 1:
            raise ValueError(f"m_drivers must be >= 1, got {self.m_drivers}")
        if not (0.0 < self.max_cos_sim <= 1.0):
            raise ValueError(f"max_cos_sim must be in (0, 1], got {self.max_cos_sim}")
        if self.attr_batch_size < 1 or self.eval_batch_size < 1 or self.scan_batch_size < 1:
            raise ValueError("Batch sizes must be >= 1")
        if self.branch not in ("auto", "dense", "moe"):
            raise ValueError(f"branch must be 'auto', 'dense', or 'moe', got {self.branch!r}")
        if self.n_boot < 1:
            raise ValueError(f"n_boot must be >= 1, got {self.n_boot}")


@dataclass
class LayerBranchSpec:
    layer_idx: int
    target: LayerTarget
    is_moe: bool
    module: nn.Module
    n_neurons: int
    num_experts: int = 0
    d_exp: int = 0


@dataclass
class UpstreamLayerStats:
    layer_idx: int
    is_moe: bool
    n_neurons: int
    num_experts: int
    d_exp: int
    n_tokens: int
    mean_uncond: np.ndarray  # [N] fp64: E[a_u] over all non-BOS tokens
    mean_cond: np.ndarray  # [N] fp64: E[a_u | routed] (== mean_uncond for dense)
    mean_abs: np.ndarray  # [N] fp64: E[|a_u|]
    mean_sq: np.ndarray  # [N] fp64: E[a_u^2]
    write_norm: np.ndarray  # [N] fp64: ||W_down[:, u]||_2
    routed_count: np.ndarray | None  # [E] int64 for MoE, None for dense

    @property
    def act_mag(self) -> np.ndarray:
        """Per-neuron |a_bar_u| used for G_MATCH_I3 energy matching."""
        return np.abs(self.mean_uncond)

    @property
    def wnorm_act(self) -> np.ndarray:
        """Per-neuron |a_bar_u| * ||W_down[:, u]||_2 used for G_MATCH_I3 write-norm matching."""
        return np.abs(self.mean_uncond) * self.write_norm

    @property
    def rms(self) -> np.ndarray:
        return np.sqrt(np.maximum(self.mean_sq, 0.0))


@dataclass
class TargetCandidate:
    layer_idx: int
    neuron_idx: int
    contexts: list[tuple[int, int]]  # list of (doc_id, pos)
    top_vals: list[float]
    mean_top_val: float
    selectivity: float


@dataclass
class DisjointPair:
    depth_idx: int
    depth_frac: float
    layer_idx: int
    pair_idx: int
    target_a: TargetCandidate
    target_b: TargetCandidate
    context_cos_sim: float
    shared_doc_count: int
    shared_doc_pos_count: int


# ---------------------------------------------------------------------------
# Helpers: model introspection, device, calling, branch selection
# ---------------------------------------------------------------------------


def _model_input_device(model: nn.Module) -> torch.device:
    if hasattr(model, "get_input_embeddings"):
        emb = model.get_input_embeddings()
        if emb is not None and hasattr(emb, "weight"):
            return emb.weight.device
    for p in model.parameters():
        return p.device
    return torch.device("cpu")


def _model_accepts_use_cache(model: nn.Module) -> bool:
    try:
        sig = inspect.signature(model.forward)
    except (TypeError, ValueError):
        return False
    if "use_cache" in sig.parameters:
        return True
    return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())


def _call_model(model: nn.Module, input_ids: torch.Tensor, accepts_use_cache: bool) -> Any:
    if accepts_use_cache:
        return model(input_ids=input_ids, use_cache=False)
    return model(input_ids)


def _extract_logits(output: Any) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    if hasattr(output, "logits"):
        return output.logits
    if isinstance(output, (tuple, list)) and len(output) > 0 and isinstance(output[0], torch.Tensor):
        return output[0]
    raise TypeError(f"Could not extract logits tensor from model output of type {type(output).__name__}")


def resolve_branch_specs(targets: list[LayerTarget], branch: str = "auto") -> list[LayerBranchSpec]:
    specs: list[LayerBranchSpec] = []
    for t in targets:
        if branch == "moe":
            if t.experts is None or t.num_experts is None or t.d_exp is None:
                raise ValueError(f"Requested branch='moe' but layer {t.layer_idx} has no MoE experts")
            specs.append(
                LayerBranchSpec(
                    layer_idx=t.layer_idx,
                    target=t,
                    is_moe=True,
                    module=t.experts,
                    n_neurons=int(t.num_experts * t.d_exp),
                    num_experts=int(t.num_experts),
                    d_exp=int(t.d_exp),
                )
            )
        elif branch == "dense":
            if t.dense_mlp is None or t.d_dense is None:
                raise ValueError(f"Requested branch='dense' but layer {t.layer_idx} has no dense MLP")
            specs.append(
                LayerBranchSpec(
                    layer_idx=t.layer_idx,
                    target=t,
                    is_moe=False,
                    module=t.dense_mlp,
                    n_neurons=int(t.d_dense),
                )
            )
        else:  # auto
            if t.experts is not None and t.num_experts is not None and t.d_exp is not None:
                specs.append(
                    LayerBranchSpec(
                        layer_idx=t.layer_idx,
                        target=t,
                        is_moe=True,
                        module=t.experts,
                        n_neurons=int(t.num_experts * t.d_exp),
                        num_experts=int(t.num_experts),
                        d_exp=int(t.d_exp),
                    )
                )
            elif t.dense_mlp is not None and t.d_dense is not None:
                specs.append(
                    LayerBranchSpec(
                        layer_idx=t.layer_idx,
                        target=t,
                        is_moe=False,
                        module=t.dense_mlp,
                        n_neurons=int(t.d_dense),
                    )
                )
            else:
                raise ValueError(f"Layer {t.layer_idx} has neither recognized dense MLP nor MoE experts")
    return specs


def select_target_layers(
    n_layers: int,
    depth_fracs: Sequence[float] = (0.25, 0.50, 0.75),
) -> list[tuple[float, int]]:
    """Map normalized depth fractions to distinct valid target layers l_T in [1, n_layers - 1]."""
    if n_layers < 2:
        raise ValueError(f"I3 requires at least 2 transformer layers, got {n_layers}")
    selected: list[tuple[float, int]] = []
    seen: set[int] = set()
    for frac in depth_fracs:
        l_t = max(1, min(n_layers - 1, int(round(frac * (n_layers - 1)))))
        if l_t not in seen:
            seen.add(l_t)
            selected.append((float(frac), l_t))
    if not selected:
        raise ValueError("No valid target layers selected")
    return selected


def _compute_write_norms(spec: LayerBranchSpec) -> np.ndarray:
    with torch.no_grad():
        if spec.is_moe:
            # down_proj: [E, d_model, d_exp] -> norm over dim=1 -> [E, d_exp] -> [E * d_exp]
            norms = torch.linalg.norm(spec.module.down_proj.detach().float(), dim=1).reshape(-1)
        else:
            # down_proj.weight: [d_model, d_dense] -> norm over dim=0 -> [d_dense]
            norms = torch.linalg.norm(spec.module.down_proj.weight.detach().float(), dim=0)
        return norms.cpu().to(torch.float64).numpy()


def _freeze_model_parameters(model: nn.Module) -> dict[str, bool]:
    saved: dict[str, bool] = {}
    for name, p in model.named_parameters():
        saved[name] = bool(p.requires_grad)
        p.requires_grad_(False)
    return saved


def _restore_model_parameters(model: nn.Module, saved: dict[str, bool]) -> None:
    for name, p in model.named_parameters():
        if name in saved:
            p.requires_grad_(saved[name])


# ---------------------------------------------------------------------------
# Vectorized Single-Sort MoE Expert Dispatch (1 GPU->CPU sync per layer)
# ---------------------------------------------------------------------------


def _dispatch_moe_experts(
    top_k_index: torch.Tensor,
    num_experts: int,
) -> tuple[list[int], int, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-sort expert dispatch matching HF (top_k_pos, token_idx) row order bit-for-bit.

    Transposing [N, K] -> [K, N] before stable argsort preserves HF's exact
    `torch.where(expert_mask[e])` row ordering inside each expert while eliminating
    F.one_hot, nonzero(), and E per-expert torch.where CPU syncs (1 sync/layer total).

    Returns:
      - counts_list: length-num_experts Python list of token counts per expert
      - total_valid: sum(counts_list)
      - order_valid: [total_valid] int64 indices into flattened [K, N] layout
      - all_token_idx: [total_valid] int64 token row indices in [0, N)
      - expert_id_sorted: [total_valid] int64 expert id in [0, num_experts) per sorted row
    """
    n_tok, k_top = int(top_k_index.shape[0]), int(top_k_index.shape[1])
    device = top_k_index.device
    flat_e = top_k_index.transpose(0, 1).contiguous().reshape(-1).to(torch.long)
    order = torch.argsort(flat_e, stable=True)
    counts_t = torch.bincount(flat_e, minlength=num_experts)[:num_experts]
    counts_list = counts_t.tolist()
    total_valid = int(sum(counts_list))
    order_valid = order if total_valid == n_tok * k_top else order[:total_valid]
    all_top_k_pos = torch.div(order_valid, n_tok, rounding_mode="floor")
    all_token_idx = order_valid - all_top_k_pos * n_tok
    expert_id_sorted = torch.repeat_interleave(
        torch.arange(num_experts, device=device, dtype=torch.long), counts_t
    )
    return counts_list, total_valid, order_valid, all_token_idx, expert_id_sorted


# ---------------------------------------------------------------------------
# Stage 1: Single Early-Exit Corpus Scan & Streaming Top-K Context Harvesting
# ---------------------------------------------------------------------------


class _StreamingTopKTracker:
    """O(N * k_ctx) memory tracker keeping top-k_ctx (doc_id, pos, val) per neuron.

    Stores at most 1 (pos, val) per passage doc_id per neuron so a target's top-k_ctx
    contexts automatically span k_ctx distinct passages. Stays device-resident during
    scanning (zero per-batch CPU transfers) and moves to CPU once via to_cpu().
    """

    def __init__(self, n_neurons: int, k_ctx: int) -> None:
        self.n_neurons = int(n_neurons)
        self.k_ctx = int(k_ctx)
        self.top_vals = torch.full((k_ctx, n_neurons), float("-inf"), dtype=torch.float32)
        self.top_docs = torch.full((k_ctx, n_neurons), -1, dtype=torch.int32)
        self.top_pos = torch.full((k_ctx, n_neurons), -1, dtype=torch.int32)

    def _ensure_device(self, device: torch.device) -> None:
        if self.top_vals.device != device:
            self.top_vals = self.top_vals.to(device)
            self.top_docs = self.top_docs.to(device)
            self.top_pos = self.top_pos.to(device)

    def to_cpu(self) -> None:
        if self.top_vals.device.type != "cpu":
            self.top_vals = self.top_vals.cpu()
            self.top_docs = self.top_docs.cpu()
            self.top_pos = self.top_pos.cpu()

    @torch.no_grad()
    def update_dense_batch(self, h_bt_n: torch.Tensor, doc_offset: int) -> None:
        """h_bt_n: [B, T, N] fp32 on any device."""
        b, t, n = h_bt_n.shape
        device = h_bt_n.device
        self._ensure_device(device)
        start_pos = 1 if t > 1 else 0
        h_valid = h_bt_n[:, start_pos:, :]  # [B, T_valid, N]
        max_vals, arg_pos = h_valid.max(dim=1)
        pos_vals = (arg_pos + start_pos).to(torch.int32)
        doc_ids = (
            torch.arange(doc_offset, doc_offset + b, device=device, dtype=torch.int32)
            .unsqueeze(1)
            .expand(b, n)
        )
        self._merge(max_vals.float(), doc_ids, pos_vals)

    @torch.no_grad()
    def update_moe_batch_grid(
        self,
        batch_vals: torch.Tensor,
        batch_pos: torch.Tensor,
        doc_offset: int,
    ) -> None:
        """Merge pre-reduced [B, N] per-passage max values and positions on device."""
        b, n = int(batch_vals.shape[0]), int(batch_vals.shape[1])
        device = batch_vals.device
        self._ensure_device(device)
        doc_ids = (
            torch.arange(doc_offset, doc_offset + b, device=device, dtype=torch.int32)
            .unsqueeze(1)
            .expand(b, n)
        )
        doc_ids = torch.where(batch_pos >= 0, doc_ids, torch.full_like(doc_ids, -1))
        self._merge(batch_vals.float(), doc_ids, batch_pos.to(torch.int32))

    def _merge(self, vals: torch.Tensor, docs: torch.Tensor, pos: torch.Tensor) -> None:
        cat_vals = torch.cat([self.top_vals, vals], dim=0)
        cat_docs = torch.cat([self.top_docs, docs], dim=0)
        cat_pos = torch.cat([self.top_pos, pos], dim=0)
        new_vals, idx = torch.topk(cat_vals, k=self.k_ctx, dim=0, largest=True, sorted=True)
        self.top_vals = new_vals
        self.top_docs = cat_docs.gather(0, idx)
        self.top_pos = cat_pos.gather(0, idx)


@torch.no_grad()
def scan_corpus_and_harvest(
    model: nn.Module,
    specs: list[LayerBranchSpec],
    input_ids: torch.Tensor,
    target_layers: Sequence[int],
    config: I3Config,
) -> tuple[dict[int, UpstreamLayerStats], dict[int, _StreamingTopKTracker], dict[int, torch.Tensor]]:
    """Single early-exit scan over input_ids [N_scan, T] up to max(target_layers).

    All per-layer statistics and streaming top-k trackers stay on each layer's device
    during the scan (zero per-expert CPU transfers) and move to CPU once at finalize.

    Returns:
      - corpus_stats: dict[layer_idx -> UpstreamLayerStats] for all layers 0..max_l_T
      - trackers: dict[l_T -> _StreamingTopKTracker] for each target layer
      - x_doc_by_layer: dict[l_T -> Tensor[N_scan, d_model]] passage-mean layer-input residual
    """
    n_scan, seq_len = int(input_ids.shape[0]), int(input_ids.shape[1])
    max_l_t = max(target_layers)
    target_set = set(target_layers)
    device = _model_input_device(model)
    accepts_use_cache = _model_accepts_use_cache(model)

    sum_act: dict[int, torch.Tensor | None] = {}
    sum_abs: dict[int, torch.Tensor | None] = {}
    sum_sq: dict[int, torch.Tensor | None] = {}
    routed_cnt: dict[int, torch.Tensor | None] = {}
    tok_counts: dict[int, int] = {}
    trackers: dict[int, _StreamingTopKTracker] = {}
    x_doc_by_layer: dict[int, torch.Tensor] = {}

    for spec in specs:
        if spec.layer_idx > max_l_t:
            continue
        sum_act[spec.layer_idx] = None
        sum_abs[spec.layer_idx] = None
        sum_sq[spec.layer_idx] = None
        tok_counts[spec.layer_idx] = 0
        if spec.is_moe:
            routed_cnt[spec.layer_idx] = None
        if spec.layer_idx in target_set:
            trackers[spec.layer_idx] = _StreamingTopKTracker(spec.n_neurons, config.k_ctx)
            x_doc_by_layer[spec.layer_idx] = torch.zeros(
                (n_scan, spec.target.d_model), dtype=torch.float32
            )

    batch_state = {"b": 0, "t": seq_len, "doc_offset": 0}
    saved_forwards: list[tuple[nn.Module, Callable[..., Any]]] = []
    hook_handles: list[Any] = []

    def _make_layer_input_hook(l_idx: int) -> Callable[..., Any]:
        def _pre_hook(_mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            hs = args[0] if len(args) > 0 else kwargs.get("hidden_states")
            if not isinstance(hs, torch.Tensor):
                return
            b_cur = batch_state["b"]
            t_cur = batch_state["t"]
            doc_off = batch_state["doc_offset"]
            hs_3d = hs.detach().float().reshape(b_cur, t_cur, -1)
            start_pos = 1 if t_cur > 1 else 0
            x_doc_by_layer[l_idx][doc_off : doc_off + b_cur] = hs_3d[:, start_pos:, :].mean(dim=1).cpu()

        return _pre_hook

    def _wrap_dense_scan(spec: LayerBranchSpec) -> None:
        mlp = spec.module
        orig_fwd = mlp.forward
        saved_forwards.append((mlp, orig_fwd))
        l_idx = spec.layer_idx
        is_target = l_idx in target_set
        is_stop = l_idx == max_l_t

        def wrapped(x: torch.Tensor) -> torch.Tensor:
            b_cur = batch_state["b"]
            t_cur = batch_state["t"]
            doc_off = batch_state["doc_offset"]
            orig_shape = x.shape
            x_2d = x.reshape(-1, orig_shape[-1])
            gate = mlp.gate_proj(x_2d)
            up = mlp.up_proj(x_2d)
            h_base = mlp.act_fn(gate) * up
            h = h_base.float()
            h_3d = h.reshape(b_cur, t_cur, -1)

            start_pos = 1 if t_cur > 1 else 0
            h_valid = h_3d[:, start_pos:, :].reshape(-1, spec.n_neurons)
            if sum_act[l_idx] is None:
                sum_act[l_idx] = torch.zeros(spec.n_neurons, device=x.device, dtype=torch.float64)
                sum_abs[l_idx] = torch.zeros(spec.n_neurons, device=x.device, dtype=torch.float64)
                sum_sq[l_idx] = torch.zeros(spec.n_neurons, device=x.device, dtype=torch.float64)
            sum_act[l_idx].add_(h_valid.sum(dim=0, dtype=torch.float64))
            sum_abs[l_idx].add_(h_valid.abs().sum(dim=0, dtype=torch.float64))
            sum_sq[l_idx].add_((h_valid * h_valid).sum(dim=0, dtype=torch.float64))
            tok_counts[l_idx] += int(h_valid.shape[0])

            if is_target:
                trackers[l_idx].update_dense_batch(h_3d, doc_offset=doc_off)
            if is_stop:
                raise _EarlyStopForward()
            out_2d = mlp.down_proj(h_base.to(mlp.down_proj.weight.dtype))
            return out_2d.reshape(orig_shape)

        mlp.forward = wrapped

    def _wrap_moe_scan(spec: LayerBranchSpec) -> None:
        experts = spec.module
        orig_fwd = experts.forward
        saved_forwards.append((experts, orig_fwd))
        l_idx = spec.layer_idx
        num_experts = spec.num_experts
        d_exp = spec.d_exp
        is_target = l_idx in target_set
        is_stop = l_idx == max_l_t

        def wrapped(
            hidden_states: torch.Tensor,
            top_k_index: torch.Tensor,
            top_k_weights: torch.Tensor,
        ) -> torch.Tensor:
            b_cur = batch_state["b"]
            t_cur = batch_state["t"]
            doc_off = batch_state["doc_offset"]
            orig_shape = hidden_states.shape
            hs_2d = hidden_states.reshape(-1, orig_shape[-1])
            n_tok, d_model = int(hs_2d.shape[0]), int(hs_2d.shape[1])
            dev = hs_2d.device
            out_dtype = hs_2d.dtype
            start_pos = 1 if t_cur > 1 else 0
            tok_counts[l_idx] += b_cur * (t_cur - start_pos)

            if sum_act[l_idx] is None:
                sum_act[l_idx] = torch.zeros((num_experts, d_exp), device=dev, dtype=torch.float64)
                sum_abs[l_idx] = torch.zeros((num_experts, d_exp), device=dev, dtype=torch.float64)
                sum_sq[l_idx] = torch.zeros((num_experts, d_exp), device=dev, dtype=torch.float64)
                routed_cnt[l_idx] = torch.zeros(num_experts, device=dev, dtype=torch.int64)

            if n_tok == 0:
                if is_stop:
                    raise _EarlyStopForward()
                return torch.zeros_like(hidden_states)

            counts_list, total_valid, order_valid, all_token_idx, _ = _dispatch_moe_experts(
                top_k_index, num_experts
            )
            all_hidden = hs_2d.index_select(0, all_token_idx)
            all_g_w = (
                top_k_weights.transpose(0, 1)
                .contiguous()
                .reshape(-1)
                .index_select(0, order_valid)
                .unsqueeze(-1)
            )
            all_pos = (all_token_idx % t_cur).to(torch.int32)
            all_valid = all_pos >= start_pos
            all_doc_local = torch.div(all_token_idx, t_cur, rounding_mode="floor") if is_target else None

            final_out = None if is_stop else torch.zeros((n_tok, d_model), device=dev, dtype=out_dtype)
            batch_vals = (
                torch.full((b_cur, num_experts, d_exp), float("-inf"), device=dev, dtype=torch.float32)
                if is_target
                else None
            )
            batch_pos = (
                torch.full((b_cur, num_experts, d_exp), -1, device=dev, dtype=torch.int32)
                if is_target
                else None
            )
            neg_inf = torch.tensor(float("-inf"), device=dev, dtype=torch.float32)
            sentinel_pos = t_cur + 1

            sa_l = sum_act[l_idx]
            sb_l = sum_abs[l_idx]
            sq_l = sum_sq[l_idx]
            rc_l = routed_cnt[l_idx]
            assert sa_l is not None and sb_l is not None and sq_l is not None and rc_l is not None

            offset = 0
            for e, cnt in enumerate(counts_list):
                if cnt == 0:
                    continue
                end = offset + cnt
                token_idx = all_token_idx[offset:end]
                current_state = all_hidden[offset:end]
                gate, up = F.linear(current_state, experts.gate_up_proj[e]).chunk(2, dim=-1)
                h_base = experts.act_fn(gate) * up
                g_w = all_g_w[offset:end]
                h_eff = h_base.float() * g_w.float()

                vm = all_valid[offset:end]
                vm_f = vm.to(torch.float32).unsqueeze(-1)
                hv = h_eff * vm_f
                sa_l[e].add_(hv.sum(dim=0, dtype=torch.float64))
                sb_l[e].add_(hv.abs().sum(dim=0, dtype=torch.float64))
                sq_l[e].add_((hv * hv).sum(dim=0, dtype=torch.float64))
                rc_l[e].add_(vm.sum(dtype=torch.int64))

                if is_target:
                    assert all_doc_local is not None and batch_vals is not None and batch_pos is not None
                    doc_e = all_doc_local[offset:end]
                    pos_e = all_pos[offset:end]
                    h_masked = torch.where(vm.unsqueeze(-1), h_eff, neg_inf)
                    doc_idx_exp = doc_e.unsqueeze(-1).expand(-1, d_exp)
                    b_v = torch.full((b_cur, d_exp), float("-inf"), device=dev, dtype=torch.float32)
                    b_v.scatter_reduce_(0, doc_idx_exp, h_masked, reduce="amax", include_self=True)
                    is_max = (h_masked == b_v.index_select(0, doc_e)) & vm.unsqueeze(-1)
                    pos_cand = torch.where(
                        is_max,
                        pos_e.unsqueeze(-1).expand(-1, d_exp),
                        torch.full((cnt, d_exp), sentinel_pos, device=dev, dtype=torch.int32),
                    )
                    b_p = torch.full((b_cur, d_exp), sentinel_pos, device=dev, dtype=torch.int32)
                    b_p.scatter_reduce_(0, doc_idx_exp, pos_cand, reduce="amin", include_self=True)
                    batch_vals[:, e, :] = b_v
                    batch_pos[:, e, :] = torch.where(b_p <= t_cur, b_p, torch.full_like(b_p, -1))

                if final_out is not None:
                    contrib = (F.linear(h_base, experts.down_proj[e]) * g_w).to(out_dtype)
                    final_out.index_add_(0, token_idx, contrib)

                offset = end

            if is_target:
                assert batch_vals is not None and batch_pos is not None
                trackers[l_idx].update_moe_batch_grid(
                    batch_vals.reshape(b_cur, num_experts * d_exp),
                    batch_pos.reshape(b_cur, num_experts * d_exp),
                    doc_offset=doc_off,
                )
            if is_stop:
                raise _EarlyStopForward()
            assert final_out is not None
            return final_out.reshape(orig_shape)

        experts.forward = wrapped

    try:
        for spec in specs:
            if spec.layer_idx > max_l_t:
                continue
            if spec.layer_idx in target_set:
                h = spec.target.layer.register_forward_pre_hook(
                    _make_layer_input_hook(spec.layer_idx), with_kwargs=True
                )
                hook_handles.append(h)
            if spec.is_moe:
                _wrap_moe_scan(spec)
            else:
                _wrap_dense_scan(spec)

        for start in range(0, n_scan, config.scan_batch_size):
            end = min(n_scan, start + config.scan_batch_size)
            batch_ids = input_ids[start:end].to(device)
            batch_state["b"] = end - start
            batch_state["t"] = seq_len
            batch_state["doc_offset"] = start
            try:
                _call_model(model, batch_ids, accepts_use_cache)
            except _EarlyStopForward:
                pass
    finally:
        for mod, orig_fwd in reversed(saved_forwards):
            mod.forward = orig_fwd
        for h in reversed(hook_handles):
            h.remove()

    for tr in trackers.values():
        tr.to_cpu()

    corpus_stats: dict[int, UpstreamLayerStats] = {}
    for spec in specs:
        l_idx = spec.layer_idx
        if l_idx > max_l_t:
            continue
        n_tok = max(tok_counts[l_idx], 1)
        sa_t = sum_act[l_idx]
        sb_t = sum_abs[l_idx]
        sq_t = sum_sq[l_idx]
        if sa_t is None or sb_t is None or sq_t is None:
            sa_np = np.zeros(spec.n_neurons, dtype=np.float64)
            sb_np = np.zeros(spec.n_neurons, dtype=np.float64)
            sq_np = np.zeros(spec.n_neurons, dtype=np.float64)
        else:
            sa_np = sa_t.reshape(-1).cpu().numpy()
            sb_np = sb_t.reshape(-1).cpu().numpy()
            sq_np = sq_t.reshape(-1).cpu().numpy()
        m_uncond = sa_np / float(n_tok)
        m_abs = sb_np / float(n_tok)
        m_sq = sq_np / float(n_tok)
        if spec.is_moe:
            rc_t = routed_cnt[l_idx]
            rc = rc_t.cpu().numpy() if rc_t is not None else np.zeros(spec.num_experts, dtype=np.int64)
            denom = np.repeat(np.maximum(rc, 1), spec.d_exp).astype(np.float64)
            m_cond = sa_np / denom
        else:
            rc = None
            m_cond = m_uncond.copy()
        corpus_stats[l_idx] = UpstreamLayerStats(
            layer_idx=l_idx,
            is_moe=spec.is_moe,
            n_neurons=spec.n_neurons,
            num_experts=spec.num_experts,
            d_exp=spec.d_exp,
            n_tokens=tok_counts[l_idx],
            mean_uncond=m_uncond,
            mean_cond=m_cond,
            mean_abs=m_abs,
            mean_sq=m_sq,
            write_norm=_compute_write_norms(spec),
            routed_count=rc,
        )

    return corpus_stats, trackers, x_doc_by_layer


# ---------------------------------------------------------------------------
# Stage 2: Disjoint Target Pair (A, B) Harvesting
# ---------------------------------------------------------------------------


def build_target_candidates(
    layer_idx: int,
    tracker: _StreamingTopKTracker,
    layer_stats: UpstreamLayerStats,
    n_pairs: int,
    k_ctx: int,
    seed: int,
) -> list[TargetCandidate]:
    """Select active, selective candidate target neurons at layer l_T."""
    top_vals = tracker.top_vals.numpy()  # [k_ctx, N]
    top_docs = tracker.top_docs.numpy()  # [k_ctx, N]
    top_pos = tracker.top_pos.numpy()  # [k_ctx, N]

    n_neurons = layer_stats.n_neurons
    valid_ctx = (top_docs >= 0).all(axis=0) & (top_vals > 1e-6).all(axis=0)
    mean_top = np.where(valid_ctx, top_vals.mean(axis=0), 0.0)
    rms = layer_stats.rms
    selectivity = mean_top / np.maximum(rms, 1e-6)

    # Exclude top 0.5% massive-activation sink neurons when layer is wide enough.
    if n_neurons >= 200:
        sink_thresh = float(np.quantile(layer_stats.mean_sq, 0.995))
        not_sink = layer_stats.mean_sq <= sink_thresh
    else:
        not_sink = np.ones(n_neurons, dtype=bool)

    eligible_mask = valid_ctx & not_sink & (mean_top > 1e-4) & (selectivity > 1.25)
    eligible = np.flatnonzero(eligible_mask)
    if eligible.size < 2:
        # Relax selectivity / sink filter (still strictly requiring positive activations on all k_ctx).
        eligible = np.flatnonzero(valid_ctx & (mean_top > 1e-5))
    if eligible.size < 2:
        raise RuntimeError(
            f"Layer {layer_idx}: fewer than 2 active target neurons with {k_ctx} positive contexts "
            f"(found {eligible.size}). Increase n_scan or verify model activations."
        )

    # Rank eligible pool by selectivity * log1p(mean_top) so candidates are clean, strong feature neurons.
    rng = np.random.default_rng(sha256_seed("i3_candidates", seed, layer_idx))
    pool_limit = min(int(eligible.size), max(128, 12 * n_pairs))
    scores = selectivity[eligible] * np.log1p(mean_top[eligible])
    order = np.argsort(scores)[::-1][:pool_limit]
    chosen = eligible[order].copy()
    rng.shuffle(chosen)

    candidates: list[TargetCandidate] = []
    for u in chosen:
        u_int = int(u)
        ctxs = [(int(top_docs[r, u_int]), int(top_pos[r, u_int])) for r in range(k_ctx)]
        vals = [float(top_vals[r, u_int]) for r in range(k_ctx)]
        candidates.append(
            TargetCandidate(
                layer_idx=layer_idx,
                neuron_idx=u_int,
                contexts=ctxs,
                top_vals=vals,
                mean_top_val=float(mean_top[u_int]),
                selectivity=float(selectivity[u_int]),
            )
        )
    return candidates


def sample_disjoint_pairs(
    depth_idx: int,
    depth_frac: float,
    layer_idx: int,
    candidates: list[TargetCandidate],
    x_doc: torch.Tensor,
    n_pairs: int,
    max_cos_sim: float = 0.15,
    seed: int = 0,
) -> list[DisjointPair]:
    """Sample up to n_pairs disjoint (A, B) pairs with zero shared (doc_id, pos) and |cos| < max_cos_sim.

    Centers x_doc across scanned passages before computing cosine similarity so global
    residual-stream anisotropy does not collapse semantic orthogonality on real LLMs.
    """
    n_cand = len(candidates)
    if n_cand < 2:
        raise ValueError(f"Need >= 2 candidates at layer {layer_idx}, got {n_cand}")

    x_np = x_doc.detach().cpu().to(torch.float64).numpy()  # [N_scan, d_model]
    x_centered = x_np - x_np.mean(axis=0, keepdims=True)

    cand_vecs = np.zeros((n_cand, x_centered.shape[1]), dtype=np.float64)
    doc_sets: list[set[int]] = []
    doc_pos_sets: list[set[tuple[int, int]]] = []
    for i, c in enumerate(candidates):
        d_ids = [d for d, _ in c.contexts]
        v = x_centered[d_ids].mean(axis=0)
        norm = float(np.linalg.norm(v))
        cand_vecs[i] = v / norm if norm > 1e-12 else v
        doc_sets.append(set(d_ids))
        doc_pos_sets.append(set(c.contexts))

    cos_mat = cand_vecs @ cand_vecs.T  # [n_cand, n_cand]
    rng = np.random.default_rng(sha256_seed("i3_pairs", seed, depth_idx, layer_idx))

    pairs: list[DisjointPair] = []
    used_pair_keys: set[tuple[int, int]] = set()
    usage_count = np.zeros(n_cand, dtype=np.int32)

    # Pass 1: strictly zero shared doc_id, |cos| < max_cos_sim, prefer unused neurons (<= 1 use)
    # Pass 2: strictly zero shared (doc_id, pos), cos < max_cos_sim, allow up to 2 uses
    # Pass 3: strictly zero shared (doc_id, pos), cos < max_cos_sim, any reuse (different pair)
    schedules = [
        (True, True, 1),
        (True, False, 1),
        (False, True, 2),
        (False, False, 4),
    ]

    for require_doc_disjoint, abs_cos_check, max_uses in schedules:
        if len(pairs) >= n_pairs:
            break
        idx_a_order = rng.permutation(n_cand)
        for i_raw in idx_a_order:
            if len(pairs) >= n_pairs:
                break
            i = int(i_raw)
            if usage_count[i] >= max_uses:
                continue
            j_order = rng.permutation(n_cand)
            best_j: int | None = None
            best_cos = float("inf")
            for j_raw in j_order:
                j = int(j_raw)
                if i == j or usage_count[j] >= max_uses:
                    continue
                key = (min(i, j), max(i, j))
                if key in used_pair_keys:
                    continue
                if doc_pos_sets[i] & doc_pos_sets[j]:
                    continue
                shared_docs = len(doc_sets[i] & doc_sets[j])
                if require_doc_disjoint and shared_docs > 0:
                    continue
                c_val = float(cos_mat[i, j])
                cond = (abs(c_val) < max_cos_sim) if abs_cos_check else (c_val < max_cos_sim)
                if not cond:
                    continue
                if abs(c_val) < best_cos:
                    best_cos = abs(c_val)
                    best_j = j
                    # Early accept once we find a very clean orthogonal pair
                    if best_cos < 0.05:
                        break
            if best_j is not None:
                key = (min(i, best_j), max(i, best_j))
                used_pair_keys.add(key)
                usage_count[i] += 1
                usage_count[best_j] += 1
                pairs.append(
                    DisjointPair(
                        depth_idx=depth_idx,
                        depth_frac=depth_frac,
                        layer_idx=layer_idx,
                        pair_idx=len(pairs),
                        target_a=candidates[i],
                        target_b=candidates[best_j],
                        context_cos_sim=float(cos_mat[i, best_j]),
                        shared_doc_count=len(doc_sets[i] & doc_sets[best_j]),
                        shared_doc_pos_count=0,
                    )
                )

    if len(pairs) == 0:
        raise RuntimeError(
            f"Layer {layer_idx}: found 0 disjoint pairs with zero shared (doc_id, pos) and "
            f"cos < {max_cos_sim}. Increase n_scan or candidate pool."
        )
    return pairs


# ---------------------------------------------------------------------------
# Stage 3: Memory-Safe Checkpointed Early-Exit Attribution (Dense & 3D MoE)
# ---------------------------------------------------------------------------


def _enable_upstream_checkpointing(
    specs: list[LayerBranchSpec],
    target_layer: int,
) -> Callable[[], None]:
    """Enable gradient checkpointing on layers 0..target_layer-1 ONLY; disable on target_layer.

    Returns a zero-arg cleanup closure restoring exact original module state.
    """
    restore_actions: list[Callable[[], None]] = []
    ckpt_fn = functools.partial(torch.utils.checkpoint.checkpoint, use_reentrant=False)

    for spec in specs:
        layer = spec.target.layer
        if spec.layer_idx < target_layer:
            if hasattr(layer, "gradient_checkpointing"):
                orig_gc = bool(getattr(layer, "gradient_checkpointing"))
                had_fn = hasattr(layer, "_gradient_checkpointing_func")
                orig_fn = getattr(layer, "_gradient_checkpointing_func", None)
                orig_training = bool(layer.training)

                setattr(layer, "gradient_checkpointing", True)
                # Always attach _gradient_checkpointing_func (HF GradientCheckpointingLayer
                # only sets this when model.gradient_checkpointing_enable() is called).
                setattr(layer, "_gradient_checkpointing_func", ckpt_fn)
                layer.train(True)

                # Keep all Dropout modules in eval() so checkpointed attribution is 100% deterministic.
                dropout_states: list[tuple[nn.Module, bool]] = []
                for sub in layer.modules():
                    if isinstance(sub, nn.Dropout):
                        dropout_states.append((sub, bool(sub.training)))
                        sub.eval()

                def _restore_hf(
                    _l: nn.Module = layer,
                    _gc: bool = orig_gc,
                    _had_fn: bool = had_fn,
                    _fn: Any = orig_fn,
                    _tr: bool = orig_training,
                    _ds: list[tuple[nn.Module, bool]] = dropout_states,
                ) -> None:
                    setattr(_l, "gradient_checkpointing", _gc)
                    if _had_fn:
                        setattr(_l, "_gradient_checkpointing_func", _fn)
                    elif hasattr(_l, "_gradient_checkpointing_func"):
                        delattr(_l, "_gradient_checkpointing_func")
                    _l.train(_tr)
                    for sub, sub_tr in _ds:
                        sub.train(sub_tr)

                restore_actions.append(_restore_hf)
            else:
                orig_fwd = layer.forward

                def _make_wrapped(fn: Callable[..., Any]) -> Callable[..., Any]:
                    def _ckpt_forward(*args: Any, **kwargs: Any) -> Any:
                        return torch.utils.checkpoint.checkpoint(
                            fn, *args, use_reentrant=False, **kwargs
                        )

                    return _ckpt_forward

                layer.forward = _make_wrapped(orig_fwd)

                def _restore_custom(_l: nn.Module = layer, _of: Callable[..., Any] = orig_fwd) -> None:
                    _l.forward = _of

                restore_actions.append(_restore_custom)
        elif spec.layer_idx == target_layer and hasattr(layer, "gradient_checkpointing"):
            orig_gc = bool(getattr(layer, "gradient_checkpointing"))
            setattr(layer, "gradient_checkpointing", False)

            def _restore_target(_l: nn.Module = layer, _gc: bool = orig_gc) -> None:
                setattr(_l, "gradient_checkpointing", _gc)

            restore_actions.append(_restore_target)

    def _cleanup() -> None:
        for fn in reversed(restore_actions):
            fn()

    return _cleanup


def compute_upstream_attribution(
    model: nn.Module,
    specs: list[LayerBranchSpec],
    input_ids: torch.Tensor,
    target_layer: int,
    target_neuron: int,
    contexts: Sequence[tuple[int, int]],
    corpus_stats: dict[int, UpstreamLayerStats],
    config: I3Config,
) -> tuple[list[tuple[int, int]], dict[int, np.ndarray]]:
    """Compute memory-safe grad * (act - mean) attribution across layers 0..target_layer-1.

    All model parameters remain frozen (requires_grad=False). Only the layer-0 residual
    input requires grad, upstream layers 0..target_layer-1 use gradient checkpointing
    (when config.use_grad_checkpointing=True), and forward execution terminates
    immediately inside target_layer's MLP.

    Returns:
      - top_drivers: list of m (layer_idx, neuron_idx) upstream drivers ranked by excitatory
        mean-ablation Taylor attribution (falling back to |grad * act| only if < m positive).
      - attr_taylor_by_layer: dict[layer_idx -> fp32 numpy array of shape [N_l]]
    """
    device = _model_input_device(model)
    accepts_use_cache = _model_accepts_use_cache(model)
    seq_len = int(input_ids.shape[1])
    start_pos = 1 if seq_len > 1 else 0

    # Running fp32 attribution buffers on CPU (tiny: e.g., 48 * 25,600 * 4B = 4.9 MB max)
    attr_taylor: dict[int, torch.Tensor] = {}
    attr_abs_ga: dict[int, torch.Tensor] = {}
    mean_cond_tensors: dict[int, torch.Tensor] = {}
    for spec in specs:
        if spec.layer_idx < target_layer:
            attr_taylor[spec.layer_idx] = torch.zeros(spec.n_neurons, dtype=torch.float32)
            attr_abs_ga[spec.layer_idx] = torch.zeros(spec.n_neurons, dtype=torch.float32)
            mean_cond_tensors[spec.layer_idx] = torch.from_numpy(
                corpus_stats[spec.layer_idx].mean_cond.astype(np.float32)
            )

    saved_param_grads = _freeze_model_parameters(model)
    saved_forwards: list[tuple[nn.Module, Callable[..., Any]]] = []
    hook_handles: list[Any] = []
    cleanup_ckpt: Callable[[], None] | None = None

    batch_meta: dict[str, Any] = {"b": 0, "t": seq_len, "pos_list": [], "loss": None}

    # Ensure layer 0 input residual carries requires_grad=True with zero parameter grads.
    def _layer0_require_grad_hook(
        _mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        if len(args) > 0 and isinstance(args[0], torch.Tensor):
            hs = args[0].detach().requires_grad_(True)
            return (hs,) + args[1:], kwargs
        if "hidden_states" in kwargs and isinstance(kwargs["hidden_states"], torch.Tensor):
            new_kw = dict(kwargs)
            new_kw["hidden_states"] = kwargs["hidden_states"].detach().requires_grad_(True)
            return args, new_kw
        return args, kwargs

    def _wrap_upstream_dense(spec: LayerBranchSpec) -> None:
        mlp = spec.module
        orig_fwd = mlp.forward
        saved_forwards.append((mlp, orig_fwd))
        l_idx = spec.layer_idx

        def wrapped(x: torch.Tensor) -> torch.Tensor:
            orig_shape = x.shape
            x_2d = x.reshape(-1, orig_shape[-1])
            gate = mlp.gate_proj(x_2d)
            up = mlp.up_proj(x_2d)
            h = mlp.act_fn(gate) * up
            if h.requires_grad:
                b_cur = batch_meta["b"]
                t_cur = batch_meta["t"]
                h_det = h.detach()
                dev = h.device
                if attr_taylor[l_idx].device != dev:
                    attr_taylor[l_idx] = attr_taylor[l_idx].to(dev)
                    attr_abs_ga[l_idx] = attr_abs_ga[l_idx].to(dev)
                    mean_cond_tensors[l_idx] = mean_cond_tensors[l_idx].to(dev)

                def _bwd_hook(grad: torch.Tensor) -> None:
                    g_3d = grad.detach().float().reshape(b_cur, t_cur, -1)[:, start_pos:, :]
                    h_3d = h_det.float().reshape(b_cur, t_cur, -1)[:, start_pos:, :]
                    g_flat = g_3d.reshape(-1, spec.n_neurons)
                    h_flat = h_3d.reshape(-1, spec.n_neurons)
                    mc = mean_cond_tensors[l_idx]
                    attr_taylor[l_idx].add_((g_flat * (h_flat - mc)).sum(dim=0))
                    attr_abs_ga[l_idx].add_((g_flat * h_flat).abs().sum(dim=0))

                h.register_hook(_bwd_hook)
            out_2d = mlp.down_proj(h)
            return out_2d.reshape(orig_shape)

        mlp.forward = wrapped

    def _wrap_upstream_moe(spec: LayerBranchSpec) -> None:
        experts = spec.module
        orig_fwd = experts.forward
        saved_forwards.append((experts, orig_fwd))
        l_idx = spec.layer_idx
        num_experts = spec.num_experts
        d_exp = spec.d_exp

        def wrapped(
            hidden_states: torch.Tensor,
            top_k_index: torch.Tensor,
            top_k_weights: torch.Tensor,
        ) -> torch.Tensor:
            t_cur = batch_meta["t"]
            orig_shape = hidden_states.shape
            hs_2d = hidden_states.reshape(-1, orig_shape[-1])
            n_tok = int(hs_2d.shape[0])
            if n_tok == 0:
                return torch.zeros_like(hidden_states)

            with torch.no_grad():
                counts_list, total_valid, order_valid, all_token_idx, expert_id_sorted = (
                    _dispatch_moe_experts(top_k_index, num_experts)
                )
            if total_valid == 0:
                return torch.zeros_like(hidden_states)

            all_hidden = hs_2d.index_select(0, all_token_idx)
            all_g_w = (
                top_k_weights.transpose(0, 1)
                .contiguous()
                .reshape(-1)
                .index_select(0, order_valid)
                .unsqueeze(-1)
            )

            h_eff_chunks: list[torch.Tensor] = []
            offset = 0
            for e, cnt in enumerate(counts_list):
                if cnt == 0:
                    continue
                end = offset + cnt
                gate, up = F.linear(all_hidden[offset:end], experts.gate_up_proj[e]).chunk(2, dim=-1)
                h_base = experts.act_fn(gate) * up
                h_eff_chunks.append(h_base * all_g_w[offset:end].to(h_base.dtype))
                offset = end

            h_eff_all = torch.cat(h_eff_chunks, dim=0)  # [total_valid, d_exp]

            if h_eff_all.requires_grad:
                dev = h_eff_all.device
                if attr_taylor[l_idx].device != dev:
                    attr_taylor[l_idx] = attr_taylor[l_idx].to(dev)
                    attr_abs_ga[l_idx] = attr_abs_ga[l_idx].to(dev)
                    mean_cond_tensors[l_idx] = mean_cond_tensors[l_idx].to(dev)
                h_det = h_eff_all.detach()
                pos_valid_f = ((all_token_idx % t_cur) >= start_pos).to(torch.float32).unsqueeze(-1)
                e_ids = expert_id_sorted

                def _bwd_hook(
                    grad: torch.Tensor,
                    _h: torch.Tensor = h_det,
                    _vf: torch.Tensor = pos_valid_f,
                    _eids: torch.Tensor = e_ids,
                ) -> None:
                    gv = grad.detach().float() * _vf
                    hv = _h.float()
                    mc = mean_cond_tensors[l_idx].view(num_experts, d_exp).index_select(0, _eids)
                    attr_taylor[l_idx].view(num_experts, d_exp).index_add_(0, _eids, gv * (hv - mc))
                    attr_abs_ga[l_idx].view(num_experts, d_exp).index_add_(0, _eids, (gv * hv).abs())

                h_eff_all.register_hook(_bwd_hook)

            contrib_chunks: list[torch.Tensor] = []
            down_dtype = experts.down_proj.dtype
            offset = 0
            for e, cnt in enumerate(counts_list):
                if cnt == 0:
                    continue
                end = offset + cnt
                contrib_chunks.append(
                    F.linear(h_eff_all[offset:end].to(down_dtype), experts.down_proj[e])
                )
                offset = end

            all_contrib = torch.cat(contrib_chunks, dim=0).to(hs_2d.dtype)
            final_hidden = torch.zeros_like(hs_2d).index_add(0, all_token_idx, all_contrib)
            return final_hidden.reshape(orig_shape)

        experts.forward = wrapped

    def _wrap_target_dense(spec: LayerBranchSpec) -> None:
        mlp = spec.module
        orig_fwd = mlp.forward
        saved_forwards.append((mlp, orig_fwd))
        j = int(target_neuron)

        def wrapped(x: torch.Tensor) -> torch.Tensor:
            b_cur = batch_meta["b"]
            t_cur = batch_meta["t"]
            pos_list = batch_meta["pos_list"]
            x_3d = x.reshape(b_cur, t_cur, -1)
            b_idx = torch.arange(b_cur, device=x.device, dtype=torch.long)
            p_idx = torch.tensor(pos_list, device=x.device, dtype=torch.long)
            x_mark = x_3d[b_idx, p_idx]  # [B, d_model]
            g_b = mlp.gate_proj.bias[j : j + 1] if mlp.gate_proj.bias is not None else None
            u_b = mlp.up_proj.bias[j : j + 1] if mlp.up_proj.bias is not None else None
            g_j = F.linear(x_mark, mlp.gate_proj.weight[j : j + 1], g_b)
            u_j = F.linear(x_mark, mlp.up_proj.weight[j : j + 1], u_b)
            vals = (mlp.act_fn(g_j) * u_j).squeeze(-1).float()
            batch_meta["loss"] = vals.sum()
            raise _EarlyStopForward()

        mlp.forward = wrapped

    def _wrap_target_moe(spec: LayerBranchSpec) -> None:
        experts = spec.module
        orig_fwd = experts.forward
        saved_forwards.append((experts, orig_fwd))
        e_t, local_j = divmod(int(target_neuron), spec.d_exp)
        d_exp = spec.d_exp

        def wrapped(
            hidden_states: torch.Tensor,
            top_k_index: torch.Tensor,
            top_k_weights: torch.Tensor,
        ) -> torch.Tensor:
            b_cur = batch_meta["b"]
            t_cur = batch_meta["t"]
            pos_list = batch_meta["pos_list"]
            flat_pos = torch.tensor(
                [b_i * t_cur + pos_list[b_i] for b_i in range(b_cur)],
                device=hidden_states.device,
                dtype=torch.long,
            )
            tk_idx = top_k_index[flat_pos]  # [B, K]
            tk_w = top_k_weights[flat_pos]  # [B, K]
            hits = (tk_idx == e_t).nonzero(as_tuple=False)  # [M, 2] -> (b_slot, k_slot)
            if hits.numel() == 0:
                batch_meta["loss"] = None
                raise _EarlyStopForward()

            hs_2d = hidden_states.reshape(-1, hidden_states.shape[-1])
            b_slots = hits[:, 0]
            k_slots = hits[:, 1]
            x_hit = hs_2d[flat_pos[b_slots]]  # [M, d_model]
            w_gu = experts.gate_up_proj[e_t]  # [2 * d_exp, d_model]
            g_j = F.linear(x_hit, w_gu[local_j : local_j + 1])
            u_j = F.linear(x_hit, w_gu[d_exp + local_j : d_exp + local_j + 1])
            g_w = tk_w[b_slots, k_slots].unsqueeze(-1)
            vals = (experts.act_fn(g_j) * u_j).float() * g_w.float()
            batch_meta["loss"] = vals.sum()
            raise _EarlyStopForward()

        experts.forward = wrapped

    try:
        if config.use_grad_checkpointing:
            cleanup_ckpt = _enable_upstream_checkpointing(specs, target_layer)

        h0 = specs[0].target.layer.register_forward_pre_hook(
            _layer0_require_grad_hook, with_kwargs=True
        )
        hook_handles.append(h0)

        for spec in specs:
            if spec.layer_idx < target_layer:
                if spec.is_moe:
                    _wrap_upstream_moe(spec)
                else:
                    _wrap_upstream_dense(spec)
            elif spec.layer_idx == target_layer:
                if spec.is_moe:
                    _wrap_target_moe(spec)
                else:
                    _wrap_target_dense(spec)

        n_ctx = len(contexts)
        doc_indices = [d for d, _ in contexts]
        pos_indices = [p for _, p in contexts]

        with torch.enable_grad():
            for start in range(0, n_ctx, config.attr_batch_size):
                end = min(n_ctx, start + config.attr_batch_size)
                batch_docs = doc_indices[start:end]
                batch_pos = pos_indices[start:end]
                batch_ids = input_ids[batch_docs].to(device)
                batch_meta["b"] = end - start
                batch_meta["t"] = seq_len
                batch_meta["pos_list"] = batch_pos
                batch_meta["loss"] = None

                try:
                    _call_model(model, batch_ids, accepts_use_cache)
                except _EarlyStopForward:
                    pass

                loss = batch_meta["loss"]
                if loss is not None and loss.requires_grad:
                    loss.backward()
                batch_meta["loss"] = None
                del loss
    finally:
        for mod, orig_fwd in reversed(saved_forwards):
            mod.forward = orig_fwd
        for h in reversed(hook_handles):
            h.remove()
        if cleanup_ckpt is not None:
            cleanup_ckpt()
        _restore_model_parameters(model, saved_param_grads)

    # Rank all upstream neurons across layers 0..target_layer-1.
    # Require positive corpus |a_bar| and write_norm so energy/write-norm matching is well-defined.
    layer_ids: list[int] = []
    taylor_parts: list[np.ndarray] = []
    abs_parts: list[np.ndarray] = []
    valid_parts: list[np.ndarray] = []
    offsets: list[tuple[int, int, int]] = []

    cursor = 0
    for spec in specs:
        l_idx = spec.layer_idx
        if l_idx >= target_layer:
            continue
        st = corpus_stats[l_idx]
        t_arr = attr_taylor[l_idx].detach().cpu().numpy().astype(np.float64)
        a_arr = attr_abs_ga[l_idx].detach().cpu().numpy().astype(np.float64)
        valid = (st.act_mag > 1e-12) & (st.write_norm > 1e-12)
        if st.is_moe and st.routed_count is not None:
            routed_ok = np.repeat(st.routed_count > 0, st.d_exp)
            valid = valid & routed_ok

        layer_ids.append(l_idx)
        taylor_parts.append(t_arr)
        abs_parts.append(a_arr)
        valid_parts.append(valid)
        offsets.append((l_idx, cursor, cursor + spec.n_neurons))
        cursor += spec.n_neurons

    all_taylor = np.concatenate(taylor_parts, axis=0)
    all_abs = np.concatenate(abs_parts, axis=0)
    all_valid = np.concatenate(valid_parts, axis=0)

    n_valid = int(all_valid.sum())
    if n_valid < config.m_drivers:
        raise RuntimeError(
            f"Target layer {target_layer}: only {n_valid} valid upstream neurons < m_drivers={config.m_drivers}"
        )

    # Primary: positive Taylor attribution grad * (h - mean_cond) > 0; fallback to |grad * h| if < m positive.
    pos_mask = all_valid & (all_taylor > 0.0)
    pos_idx = np.flatnonzero(pos_mask)
    if pos_idx.size >= config.m_drivers:
        order = np.argsort(all_taylor[pos_idx])[::-1][: config.m_drivers]
        chosen_flat = pos_idx[order]
    else:
        chosen_list = list(pos_idx[np.argsort(all_taylor[pos_idx])[::-1]])
        chosen_set = set(int(x) for x in chosen_list)
        rem_mask = all_valid.copy()
        for x in chosen_set:
            rem_mask[x] = False
        rem_idx = np.flatnonzero(rem_mask)
        need = config.m_drivers - len(chosen_list)
        rem_order = np.argsort(all_abs[rem_idx])[::-1][:need]
        chosen_flat = np.array(chosen_list + list(rem_idx[rem_order]), dtype=np.int64)

    def _flat_to_pair(flat_i: int) -> tuple[int, int]:
        for l_idx, c0, c1 in offsets:
            if c0 <= flat_i < c1:
                return (l_idx, flat_i - c0)
        raise IndexError(f"Flat upstream index out of range: {flat_i}")

    top_drivers = [_flat_to_pair(int(fi)) for fi in chosen_flat]
    attr_out = {l_idx: attr_taylor[l_idx].detach().cpu().numpy() for l_idx in layer_ids}
    return top_drivers, attr_out


# ---------------------------------------------------------------------------
# Stage 4: Exact +-10% Layer-by-Layer Energy & Write-Norm Matched Random Control
# ---------------------------------------------------------------------------


def _match_loss_scalar(sa: float, sw: float, sab: float, swb: float) -> float:
    ea = abs(sa / sab - 1.0)
    ew = abs(sw / swb - 1.0)
    return max(ea, ew) + 0.25 * (ea + ew)


def _match_loss_vec(sa: np.ndarray, sw: np.ndarray, sab: float, swb: float) -> np.ndarray:
    ea = np.abs(sa / sab - 1.0)
    ew = np.abs(sw / swb - 1.0)
    return np.maximum(ea, ew) + 0.25 * (ea + ew)


def _match_max_err(sa: float, sw: float, sab: float, swb: float) -> float:
    return max(abs(sa / sab - 1.0), abs(sw / swb - 1.0))


def _refine_same_layer_swaps(
    chosen: list[tuple[int, int]],
    avail_by_layer: dict[int, np.ndarray],
    corpus_stats: dict[int, UpstreamLayerStats],
    sum_a_b: float,
    sum_w_b: float,
    max_iters: int = 48,
    stop_max_err: float = 0.03,
) -> tuple[float, float]:
    """Vectorized same-layer 1-slot coordinate descent minimizing Chebyshev+L1 match loss."""
    sum_a_r = float(sum(corpus_stats[l].act_mag[u] for l, u in chosen))
    sum_w_r = float(sum(corpus_stats[l].wnorm_act[u] for l, u in chosen))

    for _ in range(max_iters):
        if _match_max_err(sum_a_r, sum_w_r, sum_a_b, sum_w_b) <= stop_max_err:
            break
        cur_loss = _match_loss_scalar(sum_a_r, sum_w_r, sum_a_b, sum_w_b)
        best_swap: tuple[int, int, float, float, float] | None = None

        for slot_idx, (l_idx, cur_u) in enumerate(chosen):
            avail_mask = avail_by_layer[l_idx]
            if not bool(avail_mask.any()):
                continue
            st = corpus_stats[l_idx]
            base_a = sum_a_r - float(st.act_mag[cur_u])
            base_w = sum_w_r - float(st.wnorm_act[cur_u])
            losses = _match_loss_vec(base_a + st.act_mag, base_w + st.wnorm_act, sum_a_b, sum_w_b)
            losses = np.where(avail_mask, losses, np.inf)
            best_u = int(np.argmin(losses))
            cand_loss = float(losses[best_u])
            if cand_loss + 1e-10 < cur_loss and (best_swap is None or cand_loss < best_swap[2]):
                best_swap = (
                    slot_idx,
                    best_u,
                    cand_loss,
                    base_a + float(st.act_mag[best_u]),
                    base_w + float(st.wnorm_act[best_u]),
                )

        if best_swap is None:
            break
        slot_idx, new_u, _, sum_a_r, sum_w_r = best_swap
        l_idx, old_u = chosen[slot_idx]
        avail_by_layer[l_idx][old_u] = True
        avail_by_layer[l_idx][new_u] = False
        chosen[slot_idx] = (l_idx, new_u)

    return sum_a_r, sum_w_r


def _escape_same_layer_outlier(
    chosen: list[tuple[int, int]],
    avail_by_layer: dict[int, np.ndarray],
    corpus_stats: dict[int, UpstreamLayerStats],
    sum_a_b: float,
    sum_w_b: float,
    sum_a_r: float,
    sum_w_r: float,
    max_attempts: int = 3,
) -> tuple[list[tuple[int, int]], dict[int, np.ndarray], float, float]:
    """Escape 1-slot local minima caused by a single oversized wrong-slope neuron."""
    r_target = sum_w_b / max(sum_a_b, 1e-12)
    best_chosen = list(chosen)
    best_avail = {l: m.copy() for l, m in avail_by_layer.items()}
    best_a, best_w = sum_a_r, sum_w_r
    best_loss = _match_loss_scalar(best_a, best_w, sum_a_b, sum_w_b)

    for _ in range(max_attempts):
        if _match_max_err(best_a, best_w, sum_a_b, sum_w_b) <= 0.05:
            break
        ra = best_a / sum_a_b
        rw = best_w / sum_w_b
        need_higher_r = rw < ra

        # Rank slots by how severely they pull the weighted write-norm away from r_target
        offending: list[tuple[float, int]] = []
        for s_idx, (l_idx, u) in enumerate(best_chosen):
            st = corpus_stats[l_idx]
            a_u = float(st.act_mag[u])
            r_u = float(st.write_norm[u])
            badness = a_u * (max(r_target - r_u, 0.0) if need_higher_r else max(r_u - r_target, 0.0))
            if badness <= 0.0:
                badness = 0.01 * a_u
            offending.append((badness, s_idx))
        offending.sort(reverse=True)

        improved = False
        for _, s_idx in offending[:2]:
            trial_chosen = list(best_chosen)
            trial_avail = {l: m.copy() for l, m in best_avail.items()}
            l_idx, old_u = trial_chosen[s_idx]
            st = corpus_stats[l_idx]
            mask = trial_avail[l_idx]
            if not bool(mask.any()):
                continue
            a_old = float(st.act_mag[old_u])
            # Shrink this oversized slot to ~25% of its |a_bar| with favorable slope so other slots rebalance
            a_goal = max(min(a_old * 0.25, sum_a_b / max(len(trial_chosen), 1)), 1e-9)
            r_arr = st.write_norm
            slope_pen = (
                np.maximum(0.0, r_target - r_arr) / max(r_target, 1e-12)
                if need_higher_r
                else np.maximum(0.0, r_arr - r_target) / max(r_target, 1e-12)
            )
            score = np.abs(st.act_mag - a_goal) / a_goal + 4.0 * slope_pen
            score = np.where(mask, score, np.inf)
            new_u = int(np.argmin(score))
            if not math.isfinite(float(score[new_u])):
                continue
            trial_avail[l_idx][old_u] = True
            trial_avail[l_idx][new_u] = False
            trial_chosen[s_idx] = (l_idx, new_u)
            t_a, t_w = _refine_same_layer_swaps(
                trial_chosen, trial_avail, corpus_stats, sum_a_b, sum_w_b, max_iters=48, stop_max_err=0.03
            )
            t_loss = _match_loss_scalar(t_a, t_w, sum_a_b, sum_w_b)
            if t_loss + 1e-9 < best_loss:
                best_chosen = trial_chosen
                best_avail = trial_avail
                best_a, best_w = t_a, t_w
                best_loss = t_loss
                improved = True
                break
        if not improved:
            break

    return best_chosen, best_avail, best_a, best_w


def _construct_budgeted_same_layer(
    slot_layers: Sequence[int],
    base_valid_by_layer: dict[int, np.ndarray],
    corpus_stats: dict[int, UpstreamLayerStats],
    sum_a_b: float,
    sum_w_b: float,
    rng: np.random.Generator,
    slope_guided: bool,
) -> tuple[list[tuple[int, int]], dict[int, np.ndarray], float, float]:
    """Construct a same-layer-count random set targeting the joint (sum_a_b, sum_w_b) budget."""
    avail_by_layer = {l: m.copy() for l, m in base_valid_by_layer.items()}
    chosen: list[tuple[int, int]] = []
    cur_a = 0.0
    cur_w = 0.0
    m_total = len(slot_layers)
    r_global = sum_w_b / max(sum_a_b, 1e-12)

    for idx, l_idx in enumerate(slot_layers):
        rem_slots = m_total - idx
        st = corpus_stats[l_idx]
        avail_mask = avail_by_layer[l_idx]
        cands = np.flatnonzero(avail_mask)
        a_c = st.act_mag[cands]
        w_c = st.wnorm_act[cands]
        r_c = st.write_norm[cands]

        rem_a = sum_a_b - cur_a
        rem_w = sum_w_b - cur_w
        if rem_a <= 1e-12 or rem_w <= 1e-12:
            k_sm = min(8, cands.size)
            sm_idx = np.argpartition(a_c, k_sm - 1)[:k_sm]
            pick_local = int(rng.choice(sm_idx))
        else:
            a_need = rem_a / float(rem_slots)
            w_need = rem_w / float(rem_slots)
            r_need = rem_w / max(rem_a, 1e-12)
            if rem_slots == 1:
                scores = _match_loss_vec(cur_a + a_c, cur_w + w_c, sum_a_b, sum_w_b)
                pick_local = int(np.argmin(scores))
            elif slope_guided:
                # Cap individual slot contribution when feasible so no single outlier locks the sum
                cap_ok = a_c <= (1.15 * rem_a)
                ea = np.abs(a_c - a_need) / max(a_need, 1e-12)
                er = np.abs(r_c - r_need) / max(r_need, 1e-12)
                # Penalize pushing slope away from r_need even more strongly than matching a_need
                scores = ea + 3.5 * er + 0.5 * np.abs(r_c - r_global) / max(r_global, 1e-12)
                if bool(cap_ok.any()):
                    scores = np.where(cap_ok, scores, scores + 100.0)
                k_top = min(6 if rem_slots > 3 else 3, cands.size)
                nearest = np.argpartition(scores, k_top - 1)[:k_top]
                pick_local = int(rng.choice(nearest))
            else:
                ea = np.abs(a_c - a_need) / max(a_need, 1e-12)
                ew = np.abs(w_c - w_need) / max(w_need, 1e-12)
                max_err = np.maximum(ea, ew)
                in_bin = np.flatnonzero(max_err <= 0.06)
                if in_bin.size > 0:
                    if in_bin.size > 16:
                        sub_ord = np.argpartition(max_err[in_bin], 15)[:16]
                        in_bin = in_bin[sub_ord]
                    pick_local = int(rng.choice(in_bin))
                else:
                    scores = max_err + 0.25 * (ea + ew)
                    k_top = min(4 if rem_slots > 2 else 2, cands.size)
                    nearest = np.argpartition(scores, k_top - 1)[:k_top]
                    pick_local = int(rng.choice(nearest))

        picked = int(cands[pick_local])
        avail_mask[picked] = False
        chosen.append((l_idx, picked))
        cur_a += float(st.act_mag[picked])
        cur_w += float(st.wnorm_act[picked])

    cur_a, cur_w = _refine_same_layer_swaps(
        chosen, avail_by_layer, corpus_stats, sum_a_b, sum_w_b, max_iters=48, stop_max_err=0.03
    )
    if _match_max_err(cur_a, cur_w, sum_a_b, sum_w_b) > 0.05:
        chosen, avail_by_layer, cur_a, cur_w = _escape_same_layer_outlier(
            chosen, avail_by_layer, corpus_stats, sum_a_b, sum_w_b, cur_a, cur_w
        )
    return chosen, avail_by_layer, cur_a, cur_w


def _build_upstream_subpool(
    upstream_layers: Sequence[int],
    forbidden_by_layer: dict[int, set[int]],
    corpus_stats: dict[int, UpstreamLayerStats],
    r_target: float,
    rng: np.random.Generator,
    per_layer_cap: int = 2048,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a fast representative candidate pool across all upstream layers 0..target_layer-1."""
    layers_p: list[np.ndarray] = []
    neurons_p: list[np.ndarray] = []
    a_p: list[np.ndarray] = []
    w_p: list[np.ndarray] = []
    r_p: list[np.ndarray] = []

    for l_idx in upstream_layers:
        st = corpus_stats[l_idx]
        valid = (st.act_mag > 1e-12) & (st.wnorm_act > 1e-12)
        if st.is_moe and st.routed_count is not None:
            valid = valid & np.repeat(st.routed_count > 0, st.d_exp)
        forb = forbidden_by_layer.get(l_idx)
        if forb:
            forb_idx = np.fromiter(forb, dtype=np.int64)
            valid[forb_idx] = False
        cands = np.flatnonzero(valid)
        if cands.size == 0:
            continue

        if cands.size <= per_layer_cap:
            sel = cands
        else:
            a_c = st.act_mag[cands]
            w_c = st.wnorm_act[cands]
            r_c = st.write_norm[cands]
            picks: list[np.ndarray] = []
            k_top = min(512, cands.size)
            picks.append(np.argpartition(a_c, cands.size - k_top)[-k_top:])
            picks.append(np.argpartition(w_c, cands.size - k_top)[-k_top:])
            picks.append(np.argpartition(r_c, cands.size - k_top)[-k_top:])
            k_sl = min(256, cands.size)
            picks.append(np.argpartition(np.abs(r_c - r_target), k_sl - 1)[:k_sl])
            # Quantile-stratified sample across |a_bar|
            q_ord = np.argsort(a_c)
            q_pos = np.linspace(0, cands.size - 1, min(256, cands.size), dtype=np.int64)
            picks.append(q_ord[q_pos])
            # Small random sample for diversity
            picks.append(rng.choice(cands.size, size=min(256, cands.size), replace=False))
            sel = cands[np.unique(np.concatenate(picks))]

        layers_p.append(np.full(sel.size, l_idx, dtype=np.int32))
        neurons_p.append(sel.astype(np.int64))
        a_p.append(st.act_mag[sel])
        w_p.append(st.wnorm_act[sel])
        r_p.append(st.write_norm[sel])

    if not layers_p:
        return (
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
        )
    return (
        np.concatenate(layers_p),
        np.concatenate(neurons_p),
        np.concatenate(a_p),
        np.concatenate(w_p),
        np.concatenate(r_p),
    )


def sample_matched_random_set(
    u_a: Sequence[tuple[int, int]],
    u_b: Sequence[tuple[int, int]],
    corpus_stats: dict[int, UpstreamLayerStats],
    seed: int,
    target_layer: int | None = None,
) -> tuple[list[tuple[int, int]], dict[str, Any]]:
    """Sample rand_matched matching U_B on BOTH summed |a_bar| and summed |a_bar| * ||W_down||_2.

    Excludes U_A union U_B strictly and uses ONLY real unscaled upstream neurons (0 <= l < target_layer).
    Three principled stages (always preferring the strictest layer-preserving control):
      1. same_layer_stratified: per-neuron stratified tight-bin matching inside each layer +
         vectorized Chebyshev-guided coordinate-descent swaps (preserves exact layer counts &
         per-neuron energy distribution; suffices for ~100% of dense pairs and non-outlier MoE pairs).
      2. same_layer_redistrib: triggered only if Stage 1 > 6% error (e.g., a unique massive-activation /
         Super-Expert outlier in U_B locks 1-to-1 matching in a local minimum). Preserves EXACT same
         layer counts while distributing the (sum_a, sum_w) budget across all m slots via equal-budget
         and slope-guided constructions + coordinate swaps + outlier-escape rebalancing.
      3. upstream_pool_fallback: triggered only if Stage 2 STILL > 8% error (e.g., an early layer whose
         unique outlier write-norm exceeds all other neurons in that single layer). Starts from the best
         Stage 2 set and relocates only the minimum necessary slots across upstream layers 0..target_layer-1.
    """
    rng = np.random.default_rng(int(seed))
    forbidden_by_layer: dict[int, set[int]] = {}
    for l_idx, u in list(u_a) + list(u_b):
        forbidden_by_layer.setdefault(int(l_idx), set()).add(int(u))

    targets_by_layer: dict[int, list[int]] = {}
    for l_idx, u in u_b:
        targets_by_layer.setdefault(int(l_idx), []).append(int(u))

    inferred_target = max(targets_by_layer.keys()) + 1 if targets_by_layer else 0
    eff_target_layer = int(target_layer) if target_layer is not None else inferred_target

    sum_a_b = float(sum(corpus_stats[l].act_mag[u] for l, u in u_b))
    sum_w_b = float(sum(corpus_stats[l].wnorm_act[u] for l, u in u_b))
    if sum_a_b <= 0.0 or sum_w_b <= 0.0:
        raise RuntimeError(f"Non-positive U_B totals: sum_a_b={sum_a_b}, sum_w_b={sum_w_b}")

    # Precompute base valid mask per layer present in U_B
    base_valid_by_layer: dict[int, np.ndarray] = {}
    for l_idx, u_list in sorted(targets_by_layer.items()):
        st = corpus_stats[l_idx]
        forb = forbidden_by_layer.get(l_idx, set())
        valid = (st.act_mag > 1e-12) & (st.wnorm_act > 1e-12)
        if st.is_moe and st.routed_count is not None:
            valid = valid & np.repeat(st.routed_count > 0, st.d_exp)
        if forb:
            forb_idx = np.fromiter(forb, dtype=np.int64)
            valid[forb_idx] = False
        if int(valid.sum()) < len(u_list):
            raise RuntimeError(
                f"Layer {l_idx}: insufficient random pool ({int(valid.sum())}) for {len(u_list)} matched neurons"
            )
        base_valid_by_layer[l_idx] = valid

    # --- Stage 1: Exact same-layer stratified matching + vectorized Chebyshev swaps ---
    chosen_s1: list[tuple[int, int]] = []
    avail_s1: dict[int, np.ndarray] = {l: m.copy() for l, m in base_valid_by_layer.items()}
    for l_idx, u_list in sorted(targets_by_layer.items()):
        st = corpus_stats[l_idx]
        act_mag = st.act_mag
        wn_act = st.wnorm_act
        avail_mask = avail_s1[l_idx]
        u_sorted = sorted(u_list, key=lambda u: float(act_mag[u]), reverse=True)

        for u_t in u_sorted:
            a_t = float(act_mag[u_t])
            w_t = float(wn_act[u_t])
            cands = np.flatnonzero(avail_mask)
            err_a = np.abs(act_mag[cands] - a_t) / max(a_t, 1e-12)
            err_w = np.abs(wn_act[cands] - w_t) / max(w_t, 1e-12)
            max_err = np.maximum(err_a, err_w)

            picked: int | None = None
            for tol in (0.04, 0.08, 0.12):
                in_bin = np.flatnonzero(max_err <= tol)
                if in_bin.size > 0:
                    if in_bin.size > 32:
                        sub_ord = np.argpartition(max_err[in_bin], 31)[:32]
                        in_bin = in_bin[sub_ord]
                    pick_local = int(rng.choice(in_bin))
                    picked = int(cands[pick_local])
                    break
            if picked is None:
                sum_err = max_err + 0.25 * (err_a + err_w)
                top_k = min(3, cands.size)
                nearest = np.argpartition(sum_err, top_k - 1)[:top_k]
                picked = int(cands[int(rng.choice(nearest))])

            avail_mask[picked] = False
            chosen_s1.append((l_idx, picked))

    sum_a_r, sum_w_r = _refine_same_layer_swaps(
        chosen_s1, avail_s1, corpus_stats, sum_a_b, sum_w_b, max_iters=32, stop_max_err=0.04
    )
    best_chosen = chosen_s1
    best_a, best_w = sum_a_r, sum_w_r
    best_loss = _match_loss_scalar(best_a, best_w, sum_a_b, sum_w_b)
    match_stage = "same_layer_stratified"

    # --- Stage 2: Same-layer set-sum redistribution (exact same layer counts) ---
    if _match_max_err(best_a, best_w, sum_a_b, sum_w_b) > 0.06:
        # Round-robin slot schedule across layers so every layer participates evenly
        rem_counts = {l: len(us) for l, us in sorted(targets_by_layer.items())}
        slot_layers: list[int] = []
        while any(v > 0 for v in rem_counts.values()):
            for l_idx in sorted(rem_counts.keys()):
                if rem_counts[l_idx] > 0:
                    slot_layers.append(l_idx)
                    rem_counts[l_idx] -= 1

        # Also run outlier-escape on Stage 1 itself
        esc_c, _, esc_a, esc_w = _escape_same_layer_outlier(
            chosen_s1, avail_s1, corpus_stats, sum_a_b, sum_w_b, sum_a_r, sum_w_r
        )
        esc_loss = _match_loss_scalar(esc_a, esc_w, sum_a_b, sum_w_b)
        if esc_loss + 1e-10 < best_loss:
            best_chosen, best_a, best_w, best_loss = esc_c, esc_a, esc_w, esc_loss
            match_stage = "same_layer_redistrib"

        for slope_guided in (False, True):
            if _match_max_err(best_a, best_w, sum_a_b, sum_w_b) <= 0.05:
                break
            c_try, _, a_try, w_try = _construct_budgeted_same_layer(
                slot_layers=slot_layers,
                base_valid_by_layer=base_valid_by_layer,
                corpus_stats=corpus_stats,
                sum_a_b=sum_a_b,
                sum_w_b=sum_w_b,
                rng=rng,
                slope_guided=slope_guided,
            )
            l_try = _match_loss_scalar(a_try, w_try, sum_a_b, sum_w_b)
            if l_try + 1e-10 < best_loss:
                best_chosen, best_a, best_w, best_loss = c_try, a_try, w_try, l_try
                match_stage = "same_layer_redistrib"

    # --- Stage 3: Minimal cross-layer upstream fallback (ONLY if same-layer > 8% error) ---
    if _match_max_err(best_a, best_w, sum_a_b, sum_w_b) > 0.08:
        upstream_layers = sorted(l for l in corpus_stats.keys() if 0 <= l < eff_target_layer)
        if len(upstream_layers) > 1 or (
            len(upstream_layers) == 1 and upstream_layers[0] not in targets_by_layer
        ):
            r_target = sum_w_b / max(sum_a_b, 1e-12)
            p_layers, p_neurons, p_a, p_w, p_r = _build_upstream_subpool(
                upstream_layers=upstream_layers,
                forbidden_by_layer=forbidden_by_layer,
                corpus_stats=corpus_stats,
                r_target=r_target,
                rng=rng,
            )
            if p_layers.size >= len(u_b):
                # Strategy 3A: start from best Stage 2 set, move minimum slots across upstream layers
                cur_c = list(best_chosen)
                cur_a, cur_w = best_a, best_w
                chosen_set = set(cur_c)
                key_to_pool = {
                    (int(p_layers[k]), int(p_neurons[k])): k for k in range(p_layers.size)
                }
                pool_avail = np.ones(p_layers.size, dtype=bool)
                for pair_key in chosen_set:
                    idx_p = key_to_pool.get(pair_key)
                    if idx_p is not None:
                        pool_avail[idx_p] = False

                for _ in range(48):
                    if _match_max_err(cur_a, cur_w, sum_a_b, sum_w_b) <= 0.05:
                        break
                    cur_l = _match_loss_scalar(cur_a, cur_w, sum_a_b, sum_w_b)
                    best_sw: tuple[int, int, float, float, float] | None = None
                    for s_idx, (l_old, u_old) in enumerate(cur_c):
                        st_old = corpus_stats[l_old]
                        ba = cur_a - float(st_old.act_mag[u_old])
                        bw = cur_w - float(st_old.wnorm_act[u_old])
                        losses = _match_loss_vec(ba + p_a, bw + p_w, sum_a_b, sum_w_b)
                        # Tiny tie-break preferring original layer when loss is equal
                        layer_pen = np.where(p_layers == l_old, 0.0, 1e-4)
                        losses_adj = np.where(pool_avail, losses + layer_pen, np.inf)
                        best_k = int(np.argmin(losses_adj))
                        cand_l = float(losses[best_k])
                        if cand_l + 1e-9 < cur_l and (best_sw is None or cand_l < best_sw[2]):
                            best_sw = (
                                s_idx,
                                best_k,
                                cand_l,
                                ba + float(p_a[best_k]),
                                bw + float(p_w[best_k]),
                            )
                    if best_sw is None:
                        break
                    s_idx, best_k, _, cur_a, cur_w = best_sw
                    old_key = cur_c[s_idx]
                    old_p = key_to_pool.get(old_key)
                    if old_p is not None:
                        pool_avail[old_p] = True
                    pool_avail[best_k] = False
                    cur_c[s_idx] = (int(p_layers[best_k]), int(p_neurons[best_k]))

                l_3a = _match_loss_scalar(cur_a, cur_w, sum_a_b, sum_w_b)
                if l_3a + 1e-10 < best_loss:
                    best_chosen, best_a, best_w, best_loss = cur_c, cur_a, cur_w, l_3a
                    match_stage = "upstream_pool_fallback"

                # Strategy 3B: fresh slope-guided construction over pooled upstream layers if still > 8%
                if _match_max_err(best_a, best_w, sum_a_b, sum_w_b) > 0.08:
                    avail_3b = np.ones(p_layers.size, dtype=bool)
                    c_3b: list[tuple[int, int]] = []
                    a_3b, w_3b = 0.0, 0.0
                    m_tot = len(u_b)
                    for idx_s in range(m_tot):
                        rem_s = m_tot - idx_s
                        rem_a = sum_a_b - a_3b
                        rem_w = sum_w_b - w_3b
                        if rem_a <= 1e-12 or rem_w <= 1e-12:
                            sc = np.where(avail_3b, p_a, np.inf)
                            bk = int(np.argmin(sc))
                        elif rem_s == 1:
                            sc = np.where(
                                avail_3b,
                                _match_loss_vec(a_3b + p_a, w_3b + p_w, sum_a_b, sum_w_b),
                                np.inf,
                            )
                            bk = int(np.argmin(sc))
                        else:
                            a_nd = rem_a / float(rem_s)
                            r_nd = rem_w / max(rem_a, 1e-12)
                            ea = np.abs(p_a - a_nd) / max(a_nd, 1e-12)
                            er = np.abs(p_r - r_nd) / max(r_nd, 1e-12)
                            sc = ea + 3.5 * er
                            cap_ok = avail_3b & (p_a <= 1.15 * rem_a)
                            if bool(cap_ok.any()):
                                sc = np.where(cap_ok, sc, np.inf)
                            else:
                                sc = np.where(avail_3b, sc, np.inf)
                            k_top = min(4 if rem_s > 2 else 2, int(avail_3b.sum()))
                            nearest = np.argpartition(sc, k_top - 1)[:k_top]
                            bk = int(rng.choice(nearest))
                        avail_3b[bk] = False
                        c_3b.append((int(p_layers[bk]), int(p_neurons[bk])))
                        a_3b += float(p_a[bk])
                        w_3b += float(p_w[bk])

                    for _ in range(48):
                        if _match_max_err(a_3b, w_3b, sum_a_b, sum_w_b) <= 0.04:
                            break
                        cur_l = _match_loss_scalar(a_3b, w_3b, sum_a_b, sum_w_b)
                        best_sw = None
                        for s_idx, (l_old, u_old) in enumerate(c_3b):
                            st_old = corpus_stats[l_old]
                            ba = a_3b - float(st_old.act_mag[u_old])
                            bw = w_3b - float(st_old.wnorm_act[u_old])
                            losses = _match_loss_vec(ba + p_a, bw + p_w, sum_a_b, sum_w_b)
                            losses = np.where(avail_3b, losses, np.inf)
                            bk = int(np.argmin(losses))
                            cl = float(losses[bk])
                            if cl + 1e-9 < cur_l and (best_sw is None or cl < best_sw[2]):
                                best_sw = (s_idx, bk, cl, ba + float(p_a[bk]), bw + float(p_w[bk]))
                        if best_sw is None:
                            break
                        s_idx, bk, _, a_3b, w_3b = best_sw
                        old_p = key_to_pool.get(c_3b[s_idx])
                        if old_p is not None:
                            avail_3b[old_p] = True
                        avail_3b[bk] = False
                        c_3b[s_idx] = (int(p_layers[bk]), int(p_neurons[bk]))

                    l_3b = _match_loss_scalar(a_3b, w_3b, sum_a_b, sum_w_b)
                    if l_3b + 1e-10 < best_loss:
                        best_chosen, best_a, best_w, best_loss = c_3b, a_3b, w_3b, l_3b
                        match_stage = "upstream_pool_fallback"

    chosen = best_chosen
    sum_a_r = float(sum(corpus_stats[l].act_mag[u] for l, u in chosen))
    sum_w_r = float(sum(corpus_stats[l].wnorm_act[u] for l, u in chosen))

    # Count layer-assignment deltas for full audit transparency
    orig_counts: dict[int, int] = {l: len(us) for l, us in targets_by_layer.items()}
    final_counts: dict[int, int] = {}
    for l, _ in chosen:
        final_counts[l] = final_counts.get(l, 0) + 1
    n_slots_moved = sum(max(0, orig_counts.get(l, 0) - final_counts.get(l, 0)) for l in orig_counts)

    # Diagnostic ratios (including RMS energy ratios for extra audit transparency)
    sum_rms_b = float(sum(corpus_stats[l].rms[u] for l, u in u_b))
    sum_rms_r = float(sum(corpus_stats[l].rms[u] for l, u in chosen))
    sum_rmsw_b = float(sum(corpus_stats[l].rms[u] * corpus_stats[l].write_norm[u] for l, u in u_b))
    sum_rmsw_r = float(sum(corpus_stats[l].rms[u] * corpus_stats[l].write_norm[u] for l, u in chosen))

    # Sanity assertions: strict disjointness, exact count, and strictly upstream layers
    assert len(chosen) == len(u_b)
    forb_all = set(u_a) | set(u_b)
    assert len(set(chosen)) == len(chosen)
    assert len(set(chosen) & forb_all) == 0
    assert all(0 <= l < eff_target_layer for l, _ in chosen)

    match_info: dict[str, Any] = {
        "act_ratio": float(sum_a_r / sum_a_b),
        "wnorm_ratio": float(sum_w_r / sum_w_b),
        "rms_ratio": float(sum_rms_r / max(sum_rms_b, 1e-12)),
        "rms_wnorm_ratio": float(sum_rmsw_r / max(sum_rmsw_b, 1e-12)),
        "sum_act_u_b": sum_a_b,
        "sum_act_rand": sum_a_r,
        "sum_wnorm_u_b": sum_w_b,
        "sum_wnorm_rand": sum_w_r,
        "match_stage": match_stage,
        "exact_layer_counts_preserved": bool(n_slots_moved == 0),
        "n_slots_layer_moved": int(n_slots_moved),
    }
    return chosen, match_info


# ---------------------------------------------------------------------------
# Stage 5: Causal Interventions (all_pos & marked_only) & Radial Norm Coupling
# ---------------------------------------------------------------------------


def _build_ablation_plan(
    neurons: Sequence[tuple[int, int]],
    corpus_stats: dict[int, UpstreamLayerStats],
) -> dict[int, dict[str, Any]]:
    """Pre-group neuron ablation indices and replacement mean values per upstream layer."""
    by_layer: dict[int, list[int]] = {}
    for l_idx, u in neurons:
        by_layer.setdefault(int(l_idx), []).append(int(u))

    plan: dict[int, dict[str, Any]] = {}
    for l_idx, u_list in by_layer.items():
        st = corpus_stats[l_idx]
        if st.is_moe:
            by_exp: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            exp_map: dict[int, list[int]] = {}
            for u in u_list:
                e, local_j = divmod(u, st.d_exp)
                exp_map.setdefault(e, []).append(local_j)
            for e, local_list in exp_map.items():
                idx_t = torch.tensor(local_list, dtype=torch.long)
                vals_t = torch.tensor(
                    [float(st.mean_cond[e * st.d_exp + lj]) for lj in local_list],
                    dtype=torch.float32,
                )
                by_exp[e] = (idx_t, vals_t)
            plan[l_idx] = {"is_moe": True, "by_expert": by_exp}
        else:
            idx_t = torch.tensor(u_list, dtype=torch.long)
            vals_t = torch.tensor([float(st.mean_cond[u]) for u in u_list], dtype=torch.float32)
            plan[l_idx] = {"is_moe": False, "indices": idx_t, "values": vals_t}
    return plan


class _UpstreamMeanAblationContext:
    """Reversible context manager mean-ablating a chosen upstream neuron set in fp32.

    Supports BOTH:
      - pos_mode == "all_pos": ablates all non-BOS positions (pos >= 1)
      - pos_mode == "marked_only": ablates only each sequence's marked position pos_list[b]

    When neurons is empty (identity arm), wraps all upstream layers identically to active
    interventions with zero modifications (exact identity parity < 1e-6).
    """

    def __init__(
        self,
        specs: list[LayerBranchSpec],
        max_upstream_layer: int,
        neurons: Sequence[tuple[int, int]],
        corpus_stats: dict[int, UpstreamLayerStats],
        pos_mode: str,
        batch_state: dict[str, Any],
    ) -> None:
        if pos_mode not in ("all_pos", "marked_only"):
            raise ValueError(f"Unknown pos_mode: {pos_mode!r}")
        self.specs = specs
        self.max_upstream_layer = int(max_upstream_layer)
        self.plan = _build_ablation_plan(neurons, corpus_stats)
        self.pos_mode = pos_mode
        self.batch_state = batch_state
        self._saved_forwards: list[tuple[nn.Module, Callable[..., Any]]] = []

    def _compute_token_mask(self, n_tok: int, device: torch.device) -> torch.Tensor:
        b_cur = int(self.batch_state["b"])
        t_cur = int(self.batch_state["t"])
        if self.pos_mode == "all_pos":
            start_pos = 1 if t_cur > 1 else 0
            pos = torch.arange(n_tok, device=device) % t_cur
            return pos >= start_pos
        pos_list = self.batch_state["pos_list"]
        mask = torch.zeros(n_tok, device=device, dtype=torch.bool)
        flat_pos = torch.tensor(
            [b_i * t_cur + int(pos_list[b_i]) for b_i in range(b_cur)],
            device=device,
            dtype=torch.long,
        )
        mask[flat_pos] = True
        return mask

    def _wrap_dense(self, spec: LayerBranchSpec) -> None:
        mlp = spec.module
        orig_fwd = mlp.forward
        self._saved_forwards.append((mlp, orig_fwd))
        layer_plan = self.plan.get(spec.layer_idx)

        def wrapped(x: torch.Tensor) -> torch.Tensor:
            orig_shape = x.shape
            x_2d = x.reshape(-1, orig_shape[-1])
            gate = mlp.gate_proj(x_2d)
            up = mlp.up_proj(x_2d)
            h_base = mlp.act_fn(gate) * up
            if layer_plan is None:
                return mlp.down_proj(h_base).reshape(orig_shape)

            tok_mask = self._compute_token_mask(x_2d.shape[0], x.device)
            if not bool(tok_mask.any().item()):
                return mlp.down_proj(h_base).reshape(orig_shape)

            h_mod = h_base.float().clone()
            idx_t = layer_plan["indices"].to(x.device)
            val_t = layer_plan["values"].to(x.device)
            # Replace selected neurons at masked tokens with their corpus mean in fp32
            h_sub = h_mod[tok_mask]
            h_sub[:, idx_t] = val_t.unsqueeze(0)
            h_mod[tok_mask] = h_sub
            out_2d = mlp.down_proj(h_mod.to(mlp.down_proj.weight.dtype))
            return out_2d.reshape(orig_shape)

        mlp.forward = wrapped

    def _wrap_moe(self, spec: LayerBranchSpec) -> None:
        experts = spec.module
        orig_fwd = experts.forward
        self._saved_forwards.append((experts, orig_fwd))
        layer_plan = self.plan.get(spec.layer_idx)
        num_experts = spec.num_experts
        by_exp_cached: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

        def wrapped(
            hidden_states: torch.Tensor,
            top_k_index: torch.Tensor,
            top_k_weights: torch.Tensor,
        ) -> torch.Tensor:
            orig_shape = hidden_states.shape
            hs_2d = hidden_states.reshape(-1, orig_shape[-1])
            n_tok, d_model = int(hs_2d.shape[0]), int(hs_2d.shape[1])
            if n_tok == 0:
                return torch.zeros_like(hidden_states)

            device = hs_2d.device
            out_dtype = hs_2d.dtype
            counts_list, _, order_valid, all_token_idx, _ = _dispatch_moe_experts(
                top_k_index, num_experts
            )
            all_hidden = hs_2d.index_select(0, all_token_idx)
            all_g_w = (
                top_k_weights.transpose(0, 1)
                .contiguous()
                .reshape(-1)
                .index_select(0, order_valid)
                .unsqueeze(-1)
            )

            # Fast zero-delta vectorized dispatch for untouched layers & identity arm:
            # matches HF experts.forward bit-for-bit (0.0 G_IDENT in fp32 and bf16)
            # while eliminating HF's slow F.one_hot + E*torch.where syncs.
            final_out = torch.zeros((n_tok, d_model), device=device, dtype=out_dtype)
            if layer_plan is None:
                offset = 0
                for e, cnt in enumerate(counts_list):
                    if cnt == 0:
                        continue
                    end = offset + cnt
                    token_idx = all_token_idx[offset:end]
                    gate, up = F.linear(all_hidden[offset:end], experts.gate_up_proj[e]).chunk(2, dim=-1)
                    h_base = experts.act_fn(gate) * up
                    contrib = (F.linear(h_base, experts.down_proj[e]) * all_g_w[offset:end]).to(out_dtype)
                    final_out.index_add_(0, token_idx, contrib)
                    offset = end
                return final_out.reshape(orig_shape)

            by_exp: dict[int, tuple[torch.Tensor, torch.Tensor]] = layer_plan["by_expert"]
            tok_mask = self._compute_token_mask(n_tok, device)

            offset = 0
            for e, cnt in enumerate(counts_list):
                if cnt == 0:
                    continue
                end = offset + cnt
                token_idx = all_token_idx[offset:end]
                gate, up = F.linear(all_hidden[offset:end], experts.gate_up_proj[e]).chunk(2, dim=-1)
                h_base = experts.act_fn(gate) * up
                g_w = all_g_w[offset:end]
                down_w = experts.down_proj[e]

                base_out = (F.linear(h_base, down_w) * g_w).to(out_dtype)
                if e not in by_exp:
                    final_out.index_add_(0, token_idx, base_out)
                    offset = end
                    continue

                hit_mask = tok_mask.index_select(0, token_idx)
                if not bool(hit_mask.any().item()):
                    final_out.index_add_(0, token_idx, base_out)
                    offset = end
                    continue

                cached_pair = by_exp_cached.get(e)
                if cached_pair is None or cached_pair[0].device != device:
                    idx_t, val_t = by_exp[e]
                    cached_pair = (idx_t.to(device), val_t.to(device))
                    by_exp_cached[e] = cached_pair
                idx_d, val_d = cached_pair

                # Exact sparse linear delta in fp32 over only the ablated column subset idx_d:
                # W_down @ (modified_h - active_h) = W_down[:, idx_d] @ (mean_cond - active_h[:, idx_d])
                sub_active_cols = h_base[hit_mask].index_select(-1, idx_d).float() * g_w[hit_mask].float()
                delta_cols = val_d.unsqueeze(0) - sub_active_cols  # [M_hit, k_abl] fp32
                delta_out = F.linear(delta_cols, down_w.index_select(1, idx_d).float())
                contrib = base_out.clone()
                contrib[hit_mask] = (base_out[hit_mask].float() + delta_out).to(out_dtype)
                final_out.index_add_(0, token_idx, contrib)
                offset = end

            return final_out.reshape(orig_shape)

        experts.forward = wrapped

    def __enter__(self) -> "_UpstreamMeanAblationContext":
        for spec in self.specs:
            if spec.layer_idx >= self.max_upstream_layer:
                continue
            if spec.is_moe:
                self._wrap_moe(spec)
            else:
                self._wrap_dense(spec)
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        for mod, orig_fwd in reversed(self._saved_forwards):
            mod.forward = orig_fwd
        self._saved_forwards.clear()


@torch.no_grad()
def _eval_target_activation_and_norm(
    model: nn.Module,
    specs: list[LayerBranchSpec],
    input_ids: torch.Tensor,
    target_layer: int,
    target_neuron: int,
    contexts: Sequence[tuple[int, int]],
    corpus_stats: dict[int, UpstreamLayerStats],
    ablate_neurons: Sequence[tuple[int, int]] | None,
    pos_mode: str,
    eval_batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Run early-exit forward pass up to target_layer, returning per-context (act, ||x_{l_T}||_2).

    If ablate_neurons is None, runs UNHOOKED raw forward on upstream layers (true baseline).
    If ablate_neurons is [], attaches full upstream hooks with 0 ablated neurons (identity check).
    """
    device = _model_input_device(model)
    accepts_use_cache = _model_accepts_use_cache(model)
    seq_len = int(input_ids.shape[1])
    target_spec = specs[target_layer]

    n_ctx = len(contexts)
    acts_out = np.zeros(n_ctx, dtype=np.float64)
    norms_out = np.zeros(n_ctx, dtype=np.float64)

    batch_state: dict[str, Any] = {"b": 0, "t": seq_len, "pos_list": [], "cur_acts": None, "cur_norms": None}

    # Capture input residual norm ||x_{l_T}||_2 at the marked positions via pre-hook on target layer.
    def _target_input_norm_hook(_mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        hs = args[0] if len(args) > 0 else kwargs.get("hidden_states")
        if not isinstance(hs, torch.Tensor):
            return
        b_cur = batch_state["b"]
        t_cur = batch_state["t"]
        pos_list = batch_state["pos_list"]
        hs_3d = hs.detach().float().reshape(b_cur, t_cur, -1)
        b_idx = torch.arange(b_cur, device=hs.device, dtype=torch.long)
        p_idx = torch.tensor(pos_list, device=hs.device, dtype=torch.long)
        x_mark = hs_3d[b_idx, p_idx]  # [B, d_model]
        batch_state["cur_norms"] = torch.linalg.norm(x_mark, dim=-1).cpu().to(torch.float64).numpy()

    orig_target_fwd = target_spec.module.forward

    if target_spec.is_moe:
        e_t, local_j = divmod(int(target_neuron), target_spec.d_exp)
        d_exp = target_spec.d_exp
        experts = target_spec.module

        def _target_probe_moe(
            hidden_states: torch.Tensor,
            top_k_index: torch.Tensor,
            top_k_weights: torch.Tensor,
        ) -> torch.Tensor:
            b_cur = batch_state["b"]
            t_cur = batch_state["t"]
            pos_list = batch_state["pos_list"]
            flat_pos = torch.tensor(
                [b_i * t_cur + int(pos_list[b_i]) for b_i in range(b_cur)],
                device=hidden_states.device,
                dtype=torch.long,
            )
            tk_idx = top_k_index[flat_pos]  # [B, K]
            tk_w = top_k_weights[flat_pos]  # [B, K]
            vals = torch.zeros(b_cur, device=hidden_states.device, dtype=torch.float32)
            hits = (tk_idx == e_t).nonzero(as_tuple=False)
            if hits.numel() > 0:
                hs_2d = hidden_states.reshape(-1, hidden_states.shape[-1])
                b_slots = hits[:, 0]
                k_slots = hits[:, 1]
                x_hit = hs_2d[flat_pos[b_slots]]
                w_gu = experts.gate_up_proj[e_t]
                g_j = F.linear(x_hit, w_gu[local_j : local_j + 1])
                u_j = F.linear(x_hit, w_gu[d_exp + local_j : d_exp + local_j + 1])
                h_j = (experts.act_fn(g_j) * u_j).squeeze(-1).float() * tk_w[b_slots, k_slots].float()
                vals.index_add_(0, b_slots, h_j)
            batch_state["cur_acts"] = vals.cpu().to(torch.float64).numpy()
            raise _EarlyStopForward()

        target_wrapper: Callable[..., Any] = _target_probe_moe
    else:
        j = int(target_neuron)
        mlp = target_spec.module

        def _target_probe_dense(x: torch.Tensor) -> torch.Tensor:
            b_cur = batch_state["b"]
            t_cur = batch_state["t"]
            pos_list = batch_state["pos_list"]
            x_3d = x.reshape(b_cur, t_cur, -1)
            b_idx = torch.arange(b_cur, device=x.device, dtype=torch.long)
            p_idx = torch.tensor(pos_list, device=x.device, dtype=torch.long)
            x_mark = x_3d[b_idx, p_idx]
            g_b = mlp.gate_proj.bias[j : j + 1] if mlp.gate_proj.bias is not None else None
            u_b = mlp.up_proj.bias[j : j + 1] if mlp.up_proj.bias is not None else None
            g_j = F.linear(x_mark, mlp.gate_proj.weight[j : j + 1], g_b)
            u_j = F.linear(x_mark, mlp.up_proj.weight[j : j + 1], u_b)
            vals = (mlp.act_fn(g_j) * u_j).squeeze(-1).float()
            batch_state["cur_acts"] = vals.cpu().to(torch.float64).numpy()
            raise _EarlyStopForward()

        target_wrapper = _target_probe_dense

    norm_handle = target_spec.target.layer.register_forward_pre_hook(
        _target_input_norm_hook, with_kwargs=True
    )
    target_spec.module.forward = target_wrapper

    ablation_ctx = (
        _UpstreamMeanAblationContext(
            specs=specs,
            max_upstream_layer=target_layer,
            neurons=ablate_neurons,
            corpus_stats=corpus_stats,
            pos_mode=pos_mode,
            batch_state=batch_state,
        )
        if ablate_neurons is not None
        else None
    )

    try:
        if ablation_ctx is not None:
            ablation_ctx.__enter__()
        doc_indices = [d for d, _ in contexts]
        pos_indices = [p for _, p in contexts]
        for start in range(0, n_ctx, eval_batch_size):
            end = min(n_ctx, start + eval_batch_size)
            batch_ids = input_ids[doc_indices[start:end]].to(device)
            batch_state["b"] = end - start
            batch_state["t"] = seq_len
            batch_state["pos_list"] = pos_indices[start:end]
            batch_state["cur_acts"] = None
            batch_state["cur_norms"] = None
            try:
                _call_model(model, batch_ids, accepts_use_cache)
            except _EarlyStopForward:
                pass
            if batch_state["cur_acts"] is None or batch_state["cur_norms"] is None:
                raise RuntimeError(f"Target probe at layer {target_layer} did not execute")
            acts_out[start:end] = batch_state["cur_acts"]
            norms_out[start:end] = batch_state["cur_norms"]
    finally:
        if ablation_ctx is not None:
            ablation_ctx.__exit__(None, None, None)
        target_spec.module.forward = orig_target_fwd
        norm_handle.remove()

    return acts_out, norms_out


def evaluate_pair_interventions(
    model: nn.Module,
    specs: list[LayerBranchSpec],
    input_ids: torch.Tensor,
    pair: DisjointPair,
    u_a: Sequence[tuple[int, int]],
    u_b: Sequence[tuple[int, int]],
    u_rand: Sequence[tuple[int, int]],
    match_info: dict[str, float],
    corpus_stats: dict[int, UpstreamLayerStats],
    config: I3Config,
) -> dict[str, Any]:
    """Evaluate baseline, identity, own, cross, rand_matched in BOTH all_pos and marked_only modes."""
    l_t = pair.layer_idx
    j_a = pair.target_a.neuron_idx
    ctxs_a = pair.target_a.contexts

    # Unhooked raw baseline (shared across all_pos and marked_only)
    base_acts, base_norms = _eval_target_activation_and_norm(
        model=model,
        specs=specs,
        input_ids=input_ids,
        target_layer=l_t,
        target_neuron=j_a,
        contexts=ctxs_a,
        corpus_stats=corpus_stats,
        ablate_neurons=None,
        pos_mode="all_pos",
        eval_batch_size=config.eval_batch_size,
    )
    a_base = float(base_acts.mean())
    if not math.isfinite(a_base) or a_base <= 1e-8:
        raise RuntimeError(
            f"Pair ({pair.target_a.neuron_idx}, {pair.target_b.neuron_idx}) at L{l_t}: "
            f"non-positive baseline activation a_base={a_base}"
        )

    set_a = set(u_a)
    set_b = set(u_b)
    inter_cnt = len(set_a & set_b)
    union_cnt = len(set_a | set_b)
    jaccard = float(inter_cnt / max(union_cnt, 1))
    hub_overlap_frac = float(inter_cnt / max(len(u_a), 1))

    # Hooked zero-neuron identity check (pos_mode-invariant since 0 neurons are ablated)
    ident_acts, ident_norms = _eval_target_activation_and_norm(
        model=model,
        specs=specs,
        input_ids=input_ids,
        target_layer=l_t,
        target_neuron=j_a,
        contexts=ctxs_a,
        corpus_stats=corpus_stats,
        ablate_neurons=[],
        pos_mode="all_pos",
        eval_batch_size=config.eval_batch_size,
    )
    a_ident = float(ident_acts.mean())
    ident_rel_shifts = (ident_norms - base_norms) / np.maximum(base_norms, 1e-12)
    ident_arm_metric = {
        "a_mean": a_ident,
        "f_drop": float((a_base - a_ident) / a_base),
        "delta_norm_rel": float(ident_rel_shifts.mean()),
        "abs_delta_norm_rel": float(np.abs(ident_rel_shifts).mean()),
        "r_mean": float(ident_norms.mean()),
    }

    mode_results: dict[str, dict[str, Any]] = {}
    for pos_mode in ("all_pos", "marked_only"):
        arm_specs: list[tuple[str, Sequence[tuple[int, int]]]] = [
            ("own", u_a),
            ("cross", u_b),
            ("rand_matched", u_rand),
        ]
        arm_metrics: dict[str, dict[str, float]] = {"identity": dict(ident_arm_metric)}
        for arm_name, neurons in arm_specs:
            arm_acts, arm_norms = _eval_target_activation_and_norm(
                model=model,
                specs=specs,
                input_ids=input_ids,
                target_layer=l_t,
                target_neuron=j_a,
                contexts=ctxs_a,
                corpus_stats=corpus_stats,
                ablate_neurons=neurons,
                pos_mode=pos_mode,
                eval_batch_size=config.eval_batch_size,
            )
            a_arm = float(arm_acts.mean())
            f_drop = float((a_base - a_arm) / a_base)
            rel_norm_shifts = (arm_norms - base_norms) / np.maximum(base_norms, 1e-12)
            arm_metrics[arm_name] = {
                "a_mean": a_arm,
                "f_drop": f_drop,
                "delta_norm_rel": float(rel_norm_shifts.mean()),
                "abs_delta_norm_rel": float(np.abs(rel_norm_shifts).mean()),
                "r_mean": float(arm_norms.mean()),
            }

        f_ident = arm_metrics["identity"]["f_drop"]
        f_own = arm_metrics["own"]["f_drop"]
        f_cross = arm_metrics["cross"]["f_drop"]
        f_rand = arm_metrics["rand_matched"]["f_drop"]
        s_off = float(f_cross / max(f_own, config.s_off_denom_floor))
        ds_off = float(f_cross - f_rand)

        mode_results[pos_mode] = {
            "f_ident": f_ident,
            "f_ident_abs": abs(f_ident),
            "f_own": f_own,
            "f_cross": f_cross,
            "f_rand": f_rand,
            "s_off": s_off,
            "ds_off": ds_off,
            "delta_norm_rel_own": arm_metrics["own"]["delta_norm_rel"],
            "delta_norm_rel_cross": arm_metrics["cross"]["delta_norm_rel"],
            "delta_norm_rel_rand": arm_metrics["rand_matched"]["delta_norm_rel"],
            "abs_delta_norm_rel_cross": arm_metrics["cross"]["abs_delta_norm_rel"],
            "abs_delta_norm_rel_rand": arm_metrics["rand_matched"]["abs_delta_norm_rel"],
            "arms": arm_metrics,
        }

    return {
        "depth_idx": pair.depth_idx,
        "depth_frac": pair.depth_frac,
        "layer_idx": l_t,
        "pair_idx": pair.pair_idx,
        "target_a": pair.target_a.neuron_idx,
        "target_b": pair.target_b.neuron_idx,
        "a_base": a_base,
        "r_base_mean": float(base_norms.mean()),
        "context_cos_sim": pair.context_cos_sim,
        "shared_doc_count": pair.shared_doc_count,
        "shared_doc_pos_count": pair.shared_doc_pos_count,
        "overlap_count": inter_cnt,
        "hub_overlap_frac": hub_overlap_frac,
        "driver_jaccard": jaccard,
        "match": match_info,
        "modes": mode_results,
    }


# ---------------------------------------------------------------------------
# Stage 6: Real Next-Token Sample Harvesting for G_SAMPLES
# ---------------------------------------------------------------------------


def _decode_token_str(token_id: int, tokenizer: Any) -> str:
    if tokenizer is None:
        return f"tok_{token_id}"
    decoded = tokenizer.decode([int(token_id)], skip_special_tokens=False)
    return decoded if decoded != "" else f"<tok_{token_id}>"


def _decode_prompt_str(token_ids: Sequence[int], tokenizer: Any) -> str:
    if tokenizer is None:
        return "tok_ids=" + ",".join(str(int(t)) for t in token_ids[-16:])
    text = tokenizer.decode([int(t) for t in token_ids[-32:]], skip_special_tokens=False)
    return text if text != "" else "tok_ids=" + ",".join(str(int(t)) for t in token_ids[-16:])


@torch.no_grad()
def harvest_i3_samples(
    model: nn.Module,
    specs: list[LayerBranchSpec],
    input_ids: torch.Tensor,
    pair: DisjointPair,
    pair_record: dict[str, Any],
    u_a: Sequence[tuple[int, int]],
    u_b: Sequence[tuple[int, int]],
    u_rand: Sequence[tuple[int, int]],
    corpus_stats: dict[int, UpstreamLayerStats],
    config: I3Config,
    tokenizer: Any = None,
) -> list[dict[str, Any]]:
    """Run full forward passes on one representative pair's contexts to log real G_SAMPLES records."""
    device = _model_input_device(model)
    accepts_use_cache = _model_accepts_use_cache(model)
    l_t = pair.layer_idx
    ctxs = pair.target_a.contexts
    doc_ids = [d for d, _ in ctxs]
    pos_list = [p for _, p in ctxs]
    batch_ids = input_ids[doc_ids].to(device)  # [K, T]
    b_cur, t_cur = int(batch_ids.shape[0]), int(batch_ids.shape[1])
    if t_cur < 2:
        raise ValueError(f"Sequence length must be >= 2 for sample extraction, got {t_cur}")

    arm_map: list[tuple[str, Sequence[tuple[int, int]]]] = [
        ("identity", []),
        ("own", u_a),
        ("cross", u_b),
        ("rand_matched", u_rand),
    ]

    samples: list[dict[str, Any]] = []
    sample_bs = max(1, min(4, config.eval_batch_size))
    batch_state: dict[str, Any] = {"b": 0, "t": t_cur, "pos_list": []}

    for arm_name, neurons in arm_map:
        best_low_corr: tuple[float, int, int, int, int, float, float] | None = None
        best_low_any: tuple[float, int, int, int, int, float, float] | None = None
        best_high_wrong: tuple[float, int, int, int, int, float, float] | None = None
        best_high_any: tuple[float, int, int, int, int, float, float] | None = None

        with _UpstreamMeanAblationContext(
            specs=specs,
            max_upstream_layer=l_t,
            neurons=neurons,
            corpus_stats=corpus_stats,
            pos_mode="all_pos",
            batch_state=batch_state,
        ):
            for start in range(0, b_cur, sample_bs):
                end = min(b_cur, start + sample_bs)
                mb = batch_ids[start:end]
                batch_state["b"] = end - start
                batch_state["t"] = t_cur
                batch_state["pos_list"] = pos_list[start:end]

                out = _call_model(model, mb, accepts_use_cache)
                logits = _extract_logits(out)
                shift_logits = logits[:, :-1, :].float()
                shift_targets = mb[:, 1:]
                log_probs = F.log_softmax(shift_logits, dim=-1)
                probs = log_probs.exp()
                nll_tok = -log_probs.gather(-1, shift_targets.unsqueeze(-1)).squeeze(-1)
                top_probs, top_ids = probs.max(dim=-1)
                is_corr = top_ids == shift_targets

                mb_len = end - start
                nll_flat = nll_tok.reshape(-1)
                corr_flat = is_corr.reshape(-1)
                corr_indices = torch.nonzero(corr_flat, as_tuple=False).reshape(-1)
                wrong_indices = torch.nonzero(~corr_flat, as_tuple=False).reshape(-1)

                def _unpack(flat_idx: int) -> tuple[float, int, int, int, int, float, float]:
                    bi_local = flat_idx // (t_cur - 1)
                    ti = flat_idx % (t_cur - 1)
                    gold_id = int(shift_targets[bi_local, ti].item())
                    top_id = int(top_ids[bi_local, ti].item())
                    gp = max(0.0, min(1.0, float(probs[bi_local, ti, gold_id].item())))
                    tp = max(0.0, min(1.0, float(top_probs[bi_local, ti].item())))
                    nv = max(0.0, float(nll_tok[bi_local, ti].item()))
                    return (nv, start + bi_local, ti, gold_id, top_id, gp, tp)

                cand_low_any = _unpack(int(torch.argmin(nll_flat).item()))
                if best_low_any is None or cand_low_any[0] < best_low_any[0]:
                    best_low_any = cand_low_any
                if corr_indices.numel() > 0:
                    cand_lc = _unpack(int(corr_indices[torch.argmin(nll_flat[corr_indices])].item()))
                    if best_low_corr is None or cand_lc[0] < best_low_corr[0]:
                        best_low_corr = cand_lc

                cand_high_any = _unpack(int(torch.argmax(nll_flat).item()))
                if best_high_any is None or cand_high_any[0] > best_high_any[0]:
                    best_high_any = cand_high_any
                if wrong_indices.numel() > 0:
                    cand_hw = _unpack(int(wrong_indices[torch.argmax(nll_flat[wrong_indices])].item()))
                    if best_high_wrong is None or cand_hw[0] > best_high_wrong[0]:
                        best_high_wrong = cand_hw

                del out, logits, shift_logits, log_probs, probs

        chosen_low = best_low_corr if best_low_corr is not None else best_low_any
        chosen_high = best_high_wrong if best_high_wrong is not None else best_high_any
        assert chosen_low is not None and chosen_high is not None

        all_pos_info = pair_record["modes"]["all_pos"]
        arm_info = all_pos_info["arms"][arm_name]

        for bucket, item in (("low_loss", chosen_low), ("high_loss", chosen_high)):
            nll_val, bi, ti, gold_id, top_id, gold_prob, top_prob = item
            ctx_toks = batch_ids[bi, : ti + 1].detach().cpu().tolist()
            samples.append(
                {
                    "arm": arm_name,
                    "bucket": bucket,
                    "prompt": _decode_prompt_str(ctx_toks, tokenizer),
                    "gold_token": _decode_token_str(gold_id, tokenizer),
                    "top_token": _decode_token_str(top_id, tokenizer),
                    "gold_prob": gold_prob,
                    "top_prob": top_prob,
                    "nll": nll_val,
                    "is_correct": bool(gold_id == top_id),
                    "target_layer": l_t,
                    "depth_frac": pair.depth_frac,
                    "target_neuron_a": pair.target_a.neuron_idx,
                    "target_neuron_b": pair.target_b.neuron_idx,
                    "mode": "all_pos",
                    "a_base": pair_record["a_base"],
                    "a_arm": arm_info["a_mean"],
                    "f_drop": arm_info["f_drop"],
                    "delta_norm_rel": arm_info["delta_norm_rel"],
                    "act_ratio": pair_record["match"]["act_ratio"],
                    "wnorm_ratio": pair_record["match"]["wnorm_ratio"],
                }
            )

    return samples


# ---------------------------------------------------------------------------
# Stage 7: Aggregation, Bootstrap CIs, Gates & Full Orchestrator
# ---------------------------------------------------------------------------


def _safe_pearson(x: np.ndarray, y: np.ndarray) -> float | None:
    if x.size < 3:
        return None
    sx = float(np.std(x))
    sy = float(np.std(y))
    if sx <= 1e-12 or sy <= 1e-12:
        return None
    val = float(np.corrcoef(x, y)[0, 1])
    return val if math.isfinite(val) else None


def _summarize_mode(
    pair_records: Sequence[dict[str, Any]],
    pos_mode: str,
    n_boot: int,
    seed_tag: tuple[Any, ...],
) -> dict[str, Any]:
    f_ident_abs = np.array([r["modes"][pos_mode]["f_ident_abs"] for r in pair_records], dtype=np.float64)
    f_own = np.array([r["modes"][pos_mode]["f_own"] for r in pair_records], dtype=np.float64)
    f_cross = np.array([r["modes"][pos_mode]["f_cross"] for r in pair_records], dtype=np.float64)
    f_rand = np.array([r["modes"][pos_mode]["f_rand"] for r in pair_records], dtype=np.float64)
    s_off = np.array([r["modes"][pos_mode]["s_off"] for r in pair_records], dtype=np.float64)
    dnorm_cross = np.array(
        [r["modes"][pos_mode]["delta_norm_rel_cross"] for r in pair_records], dtype=np.float64
    )
    dnorm_rand = np.array(
        [r["modes"][pos_mode]["delta_norm_rel_rand"] for r in pair_records], dtype=np.float64
    )
    abs_dnorm_cross = np.array(
        [r["modes"][pos_mode]["abs_delta_norm_rel_cross"] for r in pair_records], dtype=np.float64
    )
    abs_dnorm_rand = np.array(
        [r["modes"][pos_mode]["abs_delta_norm_rel_rand"] for r in pair_records], dtype=np.float64
    )
    jaccard = np.array([r["driver_jaccard"] for r in pair_records], dtype=np.float64)
    hub_ov = np.array([r["hub_overlap_frac"] for r in pair_records], dtype=np.float64)

    return {
        "n_pairs": len(pair_records),
        "S_off": paired_bootstrap_ci(
            s_off, stat_fn=np.median, n_boot=n_boot, seed=sha256_seed(*seed_tag, pos_mode, "S_off")
        ),
        "dS_off": paired_bootstrap_ci(
            f_cross,
            f_rand,
            stat_fn=np.median,
            n_boot=n_boot,
            seed=sha256_seed(*seed_tag, pos_mode, "dS_off"),
        ),
        "F_own": paired_bootstrap_ci(
            f_own, stat_fn=np.median, n_boot=n_boot, seed=sha256_seed(*seed_tag, pos_mode, "F_own")
        ),
        "F_cross": paired_bootstrap_ci(
            f_cross, stat_fn=np.median, n_boot=n_boot, seed=sha256_seed(*seed_tag, pos_mode, "F_cross")
        ),
        "F_rand": paired_bootstrap_ci(
            f_rand, stat_fn=np.median, n_boot=n_boot, seed=sha256_seed(*seed_tag, pos_mode, "F_rand")
        ),
        "F_ident_max_abs": float(np.max(f_ident_abs)),
        "F_ident_median_abs": float(np.median(f_ident_abs)),
        "radial_norm_coupling": {
            "delta_norm_rel_cross": paired_bootstrap_ci(
                dnorm_cross,
                stat_fn=np.median,
                n_boot=n_boot,
                seed=sha256_seed(*seed_tag, pos_mode, "dnorm_cross"),
            ),
            "delta_norm_rel_rand": paired_bootstrap_ci(
                dnorm_rand,
                stat_fn=np.median,
                n_boot=n_boot,
                seed=sha256_seed(*seed_tag, pos_mode, "dnorm_rand"),
            ),
            "delta_norm_rel_cross_minus_rand": paired_bootstrap_ci(
                dnorm_cross,
                dnorm_rand,
                stat_fn=np.median,
                n_boot=n_boot,
                seed=sha256_seed(*seed_tag, pos_mode, "dnorm_diff"),
            ),
            "abs_delta_norm_rel_cross_median": float(np.median(abs_dnorm_cross)),
            "abs_delta_norm_rel_rand_median": float(np.median(abs_dnorm_rand)),
            "corr_f_cross_vs_neg_delta_norm_rel": _safe_pearson(f_cross, -dnorm_cross),
        },
        "hub_overlap": {
            "driver_jaccard": paired_bootstrap_ci(
                jaccard, stat_fn=np.mean, n_boot=n_boot, seed=sha256_seed(*seed_tag, pos_mode, "jaccard")
            ),
            "hub_overlap_frac_over_m": paired_bootstrap_ci(
                hub_ov, stat_fn=np.mean, n_boot=n_boot, seed=sha256_seed(*seed_tag, pos_mode, "hub_ov")
            ),
        },
    }


def run_i3_instrument(
    model: nn.Module,
    input_ids: torch.Tensor,
    config: I3Config,
    tokenizer: Any = None,
    output_dir: str | Path | None = None,
    model_name: str = "unknown",
    extra_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute full Instrument I3 pipeline and write metrics, controls, samples, and verdict."""
    config.validate()
    model.eval()

    targets = find_mlp_layers(model)
    specs = resolve_branch_specs(targets, branch=config.branch)
    depth_layer_pairs = select_target_layers(len(specs), config.depth_fracs)
    target_layers = [l_t for _, l_t in depth_layer_pairs]

    # 1. Single early-exit corpus scan + streaming top-k_ctx harvesting
    corpus_stats, trackers, x_doc_by_layer = scan_corpus_and_harvest(
        model=model,
        specs=specs,
        input_ids=input_ids,
        target_layers=target_layers,
        config=config,
    )

    # 2. Sample disjoint (A, B) pairs at each depth
    pairs_by_depth: dict[int, list[DisjointPair]] = {}
    for d_idx, (d_frac, l_t) in enumerate(depth_layer_pairs):
        cands = build_target_candidates(
            layer_idx=l_t,
            tracker=trackers[l_t],
            layer_stats=corpus_stats[l_t],
            n_pairs=config.n_pairs,
            k_ctx=config.k_ctx,
            seed=config.seed,
        )
        pairs_by_depth[l_t] = sample_disjoint_pairs(
            depth_idx=d_idx,
            depth_frac=d_frac,
            layer_idx=l_t,
            candidates=cands,
            x_doc=x_doc_by_layer[l_t],
            n_pairs=config.n_pairs,
            max_cos_sim=config.max_cos_sim,
            seed=config.seed,
        )

    # 3. Compute upstream attributions ONCE per unique target neuron (cached)
    driver_cache: dict[tuple[int, int], list[tuple[int, int]]] = {}
    pair_records: list[dict[str, Any]] = []
    cached_pair_sets: list[tuple[DisjointPair, list[tuple[int, int]], list[tuple[int, int]], list[tuple[int, int]]]] = []

    for d_idx, (_, l_t) in enumerate(depth_layer_pairs):
        for pair in pairs_by_depth[l_t]:
            for cand in (pair.target_a, pair.target_b):
                key = (l_t, cand.neuron_idx)
                if key not in driver_cache:
                    drivers, _ = compute_upstream_attribution(
                        model=model,
                        specs=specs,
                        input_ids=input_ids,
                        target_layer=l_t,
                        target_neuron=cand.neuron_idx,
                        contexts=cand.contexts,
                        corpus_stats=corpus_stats,
                        config=config,
                    )
                    driver_cache[key] = drivers

            u_a = driver_cache[(l_t, pair.target_a.neuron_idx)]
            u_b = driver_cache[(l_t, pair.target_b.neuron_idx)]
            u_rand, match_info = sample_matched_random_set(
                u_a=u_a,
                u_b=u_b,
                corpus_stats=corpus_stats,
                seed=sha256_seed("i3_rand_match", config.seed, d_idx, l_t, pair.pair_idx),
                target_layer=l_t,
            )
            rec = evaluate_pair_interventions(
                model=model,
                specs=specs,
                input_ids=input_ids,
                pair=pair,
                u_a=u_a,
                u_b=u_b,
                u_rand=u_rand,
                match_info=match_info,
                corpus_stats=corpus_stats,
                config=config,
            )
            pair_records.append(rec)
            cached_pair_sets.append((pair, u_a, u_b, u_rand))

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 4. Aggregate overall and per-depth summaries with 10,000-draw paired bootstrap CIs
    overall_by_mode: dict[str, Any] = {}
    per_depth_by_mode: dict[str, dict[str, Any]] = {"all_pos": {}, "marked_only": {}}

    for pos_mode in ("all_pos", "marked_only"):
        overall_by_mode[pos_mode] = _summarize_mode(
            pair_records, pos_mode=pos_mode, n_boot=config.n_boot, seed_tag=("i3_boot_all", config.seed)
        )
        for d_frac, l_t in depth_layer_pairs:
            sub = [r for r in pair_records if r["layer_idx"] == l_t]
            tag = f"depth_{d_frac:.2f}_L{l_t}"
            per_depth_by_mode[pos_mode][tag] = _summarize_mode(
                sub, pos_mode=pos_mode, n_boot=config.n_boot, seed_tag=("i3_boot_depth", config.seed, l_t)
            )

    # 5. Harvest real next-token samples on the representative median-F_own pair
    f_own_list = [r["modes"]["all_pos"]["f_own"] for r in pair_records]
    med_f_own = float(np.median(f_own_list))
    rep_idx = int(np.argmin([abs(v - med_f_own) for v in f_own_list]))
    rep_pair, rep_ua, rep_ub, rep_urand = cached_pair_sets[rep_idx]
    samples = harvest_i3_samples(
        model=model,
        specs=specs,
        input_ids=input_ids,
        pair=rep_pair,
        pair_record=pair_records[rep_idx],
        u_a=rep_ua,
        u_b=rep_ub,
        u_rand=rep_urand,
        corpus_stats=corpus_stats,
        config=config,
        tokenizer=tokenizer,
    )

    # 6. Evaluate G_MATCH_I3 and G_SAMPLES via lib/gates.py -> verdict.json
    act_ratios = [float(r["match"]["act_ratio"]) for r in pair_records]
    wnorm_ratios = [float(r["match"]["wnorm_ratio"]) for r in pair_records]
    rms_ratios = [float(r["match"]["rms_ratio"]) for r in pair_records]
    f_own_median_all_pos = float(overall_by_mode["all_pos"]["F_own"]["point"])
    f_ident_max_abs = max(
        float(overall_by_mode["all_pos"]["F_ident_max_abs"]),
        float(overall_by_mode["marked_only"]["F_ident_max_abs"]),
    )

    g_match = gate_match_i3(
        act_ratios=act_ratios,
        wnorm_ratios=wnorm_ratios,
        f_own_median=f_own_median_all_pos,
        f_ident_abs=f_ident_max_abs,
    )

    out_path = Path(output_dir) if output_dir is not None else None
    sample_path: Path | None = None
    if out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)
        sample_path = out_path / "samples" / "i3_samples.jsonl"
        write_jsonl_strict(sample_path, samples)
        g_samples = gate_samples(
            [sample_path],
            required_arms=["identity", "own", "cross", "rand_matched"],
            min_per_arm=2,
        )
    else:
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_samp = Path(tmpdir) / "i3_samples.jsonl"
            write_jsonl_strict(tmp_samp, samples)
            g_samples = gate_samples(
                [tmp_samp],
                required_arms=["identity", "own", "cross", "rand_matched"],
                min_per_arm=2,
            )

    verdict = compute_verdict([g_match, g_samples], required_gates=["G_MATCH_I3", "G_SAMPLES"])

    metrics_payload: dict[str, Any] = {
        "instrument": "I3",
        "model": model_name,
        "architecture_kind": specs[0].target.kind,
        "branch": "moe" if specs[0].is_moe else "dense",
        "n_layers": len(specs),
        "target_layers": [{"depth_frac": df, "layer_idx": lt} for df, lt in depth_layer_pairs],
        "n_scan_passages": int(input_ids.shape[0]),
        "seq_len": int(input_ids.shape[1]),
        "n_pairs_total": len(pair_records),
        "config": asdict(config),
        "verdict": verdict["verdict"],
        "overall": overall_by_mode,
        "per_depth": per_depth_by_mode,
        "extra_metadata": extra_metadata or {},
    }

    match_stage_counts: dict[str, int] = {}
    for r in pair_records:
        st_name = str(r["match"].get("match_stage", "unknown"))
        match_stage_counts[st_name] = match_stage_counts.get(st_name, 0) + 1
    exact_layer_frac = float(
        np.mean([1.0 if r["match"].get("exact_layer_counts_preserved", True) else 0.0 for r in pair_records])
    )

    controls_payload: dict[str, Any] = {
        "instrument": "I3",
        "model": model_name,
        "n_pairs_total": len(pair_records),
        "matching_summary": {
            "act_ratio_min": float(min(act_ratios)),
            "act_ratio_median": float(np.median(act_ratios)),
            "act_ratio_max": float(max(act_ratios)),
            "wnorm_ratio_min": float(min(wnorm_ratios)),
            "wnorm_ratio_median": float(np.median(wnorm_ratios)),
            "wnorm_ratio_max": float(max(wnorm_ratios)),
            "rms_ratio_median": float(np.median(rms_ratios)),
            "frac_both_within_10pct": float(g_match.observed.get("match_frac", 0.0)),
            "match_stage_counts": match_stage_counts,
            "exact_layer_counts_preserved_frac": exact_layer_frac,
        },
        "identity_check": {
            "all_pos_max_abs": float(overall_by_mode["all_pos"]["F_ident_max_abs"]),
            "marked_only_max_abs": float(overall_by_mode["marked_only"]["F_ident_max_abs"]),
            "overall_max_abs": f_ident_max_abs,
        },
        "positive_control": {
            "all_pos_f_own_median": f_own_median_all_pos,
            "marked_only_f_own_median": float(overall_by_mode["marked_only"]["F_own"]["point"]),
        },
        "disjointness_summary": {
            "max_shared_doc_pos": int(max(r["shared_doc_pos_count"] for r in pair_records)),
            "max_shared_doc": int(max(r["shared_doc_count"] for r in pair_records)),
            "max_abs_context_cos_sim": float(max(abs(r["context_cos_sim"]) for r in pair_records)),
            "median_abs_context_cos_sim": float(
                np.median([abs(r["context_cos_sim"]) for r in pair_records])
            ),
        },
        "pairs": pair_records,
    }

    if out_path is not None:
        (out_path / "metrics.json").write_text(
            json.dumps(metrics_payload, indent=2) + "\n", encoding="utf-8"
        )
        (out_path / "controls.json").write_text(
            json.dumps(controls_payload, indent=2) + "\n", encoding="utf-8"
        )
        (out_path / "verdict.json").write_text(
            json.dumps(verdict, indent=2) + "\n", encoding="utf-8"
        )

    return {
        "metrics": metrics_payload,
        "controls": controls_payload,
        "verdict": verdict,
        "samples": samples,
        "output_dir": str(out_path) if out_path is not None else None,
    }


def verify_checkpointed_attribution_parity(
    model: nn.Module,
    input_ids: torch.Tensor,
    target_layer: int,
    target_neuron: int,
    contexts: Sequence[tuple[int, int]],
    corpus_stats: dict[int, UpstreamLayerStats],
    config: I3Config,
    tol: float = 1e-4,
) -> dict[str, Any]:
    """Verify gradient-checkpointed attribution matches uncheckpointed attribution within tol."""
    specs = resolve_branch_specs(find_mlp_layers(model), branch=config.branch)
    cfg_ckpt = I3Config(**{**asdict(config), "use_grad_checkpointing": True})
    cfg_raw = I3Config(**{**asdict(config), "use_grad_checkpointing": False})

    drv_ckpt, attr_ckpt = compute_upstream_attribution(
        model, specs, input_ids, target_layer, target_neuron, contexts, corpus_stats, cfg_ckpt
    )
    drv_raw, attr_raw = compute_upstream_attribution(
        model, specs, input_ids, target_layer, target_neuron, contexts, corpus_stats, cfg_raw
    )

    max_abs_diff = 0.0
    max_rel_diff = 0.0
    for l_idx in attr_ckpt:
        a = attr_ckpt[l_idx].astype(np.float64)
        b = attr_raw[l_idx].astype(np.float64)
        diff = float(np.max(np.abs(a - b)))
        denom = max(float(np.max(np.abs(b))), 1e-8)
        max_abs_diff = max(max_abs_diff, diff)
        max_rel_diff = max(max_rel_diff, diff / denom)

    passed = (max_rel_diff < tol) and (drv_ckpt == drv_raw)
    if not passed:
        raise AssertionError(
            f"Checkpointed attribution parity failed: max_abs_diff={max_abs_diff:.3e}, "
            f"max_rel_diff={max_rel_diff:.3e}, drivers_equal={drv_ckpt == drv_raw}"
        )
    return {
        "passed": passed,
        "max_abs_diff": max_abs_diff,
        "max_rel_diff": max_rel_diff,
        "drivers_equal": drv_ckpt == drv_raw,
    }
