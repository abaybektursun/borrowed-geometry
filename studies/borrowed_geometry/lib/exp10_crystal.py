"""Exp 10A ("The Algorithmic Crystal: Core vs. Encyclopedia Dissection") core library.

Supports BOTH unfused ``nn.ModuleList`` MoE experts (``transformers`` v4.x style:
``experts[e].{gate_proj, up_proj, down_proj}``) AND fused 3D ``nn.Parameter`` MoE
experts (``transformers`` v5.x style: ``experts.gate_up_proj`` ``[E, 2*d_moe, H]``
and ``experts.down_proj`` ``[E, H, d_moe]``) through an explicit ``MoEBlockAdapter``
so calibration capture, consumer-pullback scoring, carving, ``fp64`` Cholesky ridge
refit, and intact-cached routing replay produce bit-compatible math on both.
"""
from __future__ import annotations

import contextlib
import copy
import hashlib
import inspect
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .backbones import (
    FrozenHFSlice,
    _SafetensorsCheckpoint,
    _build_4d_causal_mask,
    _extract_slice_config_meta,
    _get_layer_attention,
    _is_ssm_layer,
    _load_embed_tokens,
    _load_single_layer,
    _resolve_text_model_classes,
)

CARVING_MODES: tuple[str, ...] = (
    "intact",
    "core_raw",
    "core_chol",
    "complement",
    "random_raw",
    "random_chol",
    "top_norm",
    "attn_only",
)

DEFAULT_RIDGE_GRID: tuple[float, ...] = (
    1e-10,
    1e-8,
    1e-6,
    1e-4,
    1e-3,
    1e-2,
    1e-1,
    1.0,
    10.0,
    100.0,
)


# ---------------------------------------------------------------------------
# Explicit MoE Adapter (supports fused 3D v5.x AND unfused ModuleList v4.x)
# ---------------------------------------------------------------------------

def _find_moe_mlp(layer: nn.Module) -> nn.Module | None:
    for attr in ("mlp", "block_sparse_mlp", "feed_forward"):
        mod = getattr(layer, attr, None)
        if mod is None:
            continue
        has_experts = hasattr(mod, "experts") and getattr(mod, "experts") is not None
        has_gate = hasattr(mod, "gate") or hasattr(mod, "router")
        if has_experts and has_gate:
            return mod
    return None


def is_moe_layer(layer: nn.Module) -> bool:
    """Return True iff ``layer`` contains a routed MoE MLP block."""
    return _find_moe_mlp(layer) is not None


class MoEBlockAdapter:
    """Uniform view over fused 3D (v5.x) and unfused ModuleList (v4.x) MoE blocks."""

    def __init__(self, mlp: nn.Module):
        self.mlp = mlp
        self.experts = getattr(mlp, "experts", None)
        self.gate = getattr(mlp, "gate", getattr(mlp, "router", None))
        if self.experts is None or self.gate is None:
            raise ValueError(
                f"Module {type(mlp).__name__} is not a supported MoE block "
                "(requires .experts and .gate/.router)."
            )

        if hasattr(self.experts, "gate_up_proj") and hasattr(self.experts, "down_proj"):
            self.is_fused = True
            gu = self.experts.gate_up_proj
            dn = self.experts.down_proj
            if gu.ndim != 3 or dn.ndim != 3:
                raise ValueError(
                    f"Fused experts must be 3D tensors, got gate_up_proj={tuple(gu.shape)}, "
                    f"down_proj={tuple(dn.shape)}"
                )
            if gu.shape[0] != dn.shape[0]:
                raise ValueError(
                    f"Expert count mismatch: gate_up_proj={gu.shape[0]} vs down_proj={dn.shape[0]}"
                )
            if gu.shape[1] != 2 * dn.shape[2]:
                raise ValueError(
                    f"Intermediate dim mismatch: gate_up_proj dim1={gu.shape[1]} "
                    f"!= 2 * down_proj dim2={dn.shape[2]}"
                )
            if gu.shape[2] != dn.shape[1]:
                raise ValueError(
                    f"Hidden dim mismatch: gate_up_proj dim2={gu.shape[2]} "
                    f"!= down_proj dim1={dn.shape[1]}"
                )
            self.num_experts = int(gu.shape[0])
            self.intermediate_dim = int(dn.shape[2])
            self.hidden_dim = int(dn.shape[1])
            self.act_fn = getattr(self.experts, "act_fn", F.silu)
        elif isinstance(self.experts, nn.ModuleList) and len(self.experts) > 0:
            self.is_fused = False
            self.num_experts = len(self.experts)
            e0 = self.experts[0]
            if not (hasattr(e0, "gate_proj") and hasattr(e0, "up_proj") and hasattr(e0, "down_proj")):
                raise ValueError(
                    f"Unfused expert {type(e0).__name__} must have gate_proj, up_proj, down_proj"
                )
            g_shape = tuple(e0.gate_proj.weight.shape)
            u_shape = tuple(e0.up_proj.weight.shape)
            d_shape = tuple(e0.down_proj.weight.shape)
            if g_shape != u_shape:
                raise ValueError(f"gate_proj {g_shape} != up_proj {u_shape}")
            if d_shape != (g_shape[1], g_shape[0]):
                raise ValueError(f"down_proj {d_shape} incompatible with gate_proj {g_shape}")
            self.intermediate_dim = int(g_shape[0])
            self.hidden_dim = int(g_shape[1])
            self.act_fn = getattr(e0, "act_fn", F.silu)
            for idx in range(1, self.num_experts):
                ei = self.experts[idx]
                if (
                    tuple(ei.gate_proj.weight.shape) != g_shape
                    or tuple(ei.up_proj.weight.shape) != u_shape
                    or tuple(ei.down_proj.weight.shape) != d_shape
                ):
                    raise ValueError(
                        f"Expert {idx} weight shapes mismatch expert 0: "
                        f"gate={tuple(ei.gate_proj.weight.shape)}, "
                        f"up={tuple(ei.up_proj.weight.shape)}, "
                        f"down={tuple(ei.down_proj.weight.shape)}"
                    )
        else:
            raise ValueError(
                f"Unsupported experts container {type(self.experts).__name__}: "
                "expected fused (gate_up_proj, down_proj) or non-empty nn.ModuleList."
            )

        # Router metadata
        top_k = getattr(self.gate, "top_k", getattr(mlp, "top_k", None))
        if top_k is None:
            top_k = getattr(mlp, "num_experts_per_tok", None)
        if top_k is None:
            raise ValueError(f"Could not determine top_k on MoE block {type(mlp).__name__}")
        self.top_k = int(top_k)
        self.norm_topk_prob = bool(
            getattr(self.gate, "norm_topk_prob", getattr(mlp, "norm_topk_prob", False))
        )

    @property
    def device(self) -> torch.device:
        if self.is_fused:
            return self.experts.down_proj.device
        return self.experts[0].down_proj.weight.device

    @property
    def dtype(self) -> torch.dtype:
        if self.is_fused:
            return self.experts.down_proj.dtype
        return self.experts[0].down_proj.weight.dtype

    def get_gate_weight(self, expert_idx: int) -> Tensor:
        """Return ``[d_moe, H]`` gate weight tensor for ``expert_idx``."""
        if self.is_fused:
            return self.experts.gate_up_proj[expert_idx, : self.intermediate_dim, :]
        return self.experts[expert_idx].gate_proj.weight

    def get_up_weight(self, expert_idx: int) -> Tensor:
        """Return ``[d_moe, H]`` up weight tensor for ``expert_idx``."""
        if self.is_fused:
            return self.experts.gate_up_proj[expert_idx, self.intermediate_dim :, :]
        return self.experts[expert_idx].up_proj.weight

    def get_down_weight(self, expert_idx: int) -> Tensor:
        """Return ``[H, d_moe]`` down weight tensor for ``expert_idx``."""
        if self.is_fused:
            return self.experts.down_proj[expert_idx]
        return self.experts[expert_idx].down_proj.weight

    def set_down_weight(self, expert_idx: int, new_weight: Tensor) -> None:
        """Overwrite ``W_down`` for ``expert_idx`` with ``new_weight`` ``[H, d_moe]``."""
        expected = (self.hidden_dim, self.intermediate_dim)
        if tuple(new_weight.shape) != expected:
            raise ValueError(
                f"Expected down_proj shape {expected} for expert {expert_idx}, "
                f"got {tuple(new_weight.shape)}"
            )
        with torch.no_grad():
            if self.is_fused:
                dst = self.experts.down_proj.data[expert_idx]
                dst.copy_(new_weight.to(device=dst.device, dtype=dst.dtype))
            else:
                dst = self.experts[expert_idx].down_proj.weight.data
                dst.copy_(new_weight.to(device=dst.device, dtype=dst.dtype))

    def mask_down_columns(self, expert_idx: int, keep_mask: Tensor) -> None:
        """Zero out columns of ``W_down[expert_idx]`` where ``keep_mask`` is False."""
        if keep_mask.ndim != 1 or keep_mask.shape[0] != self.intermediate_dim:
            raise ValueError(
                f"Expected 1D keep_mask of length {self.intermediate_dim}, "
                f"got {tuple(keep_mask.shape)}"
            )
        with torch.no_grad():
            if self.is_fused:
                dst = self.experts.down_proj.data[expert_idx]
            else:
                dst = self.experts[expert_idx].down_proj.weight.data
            m = keep_mask.to(device=dst.device, dtype=dst.dtype).unsqueeze(0)
            dst.mul_(m)

    def zero_routed_experts(self) -> None:
        """Zero all routed expert ``down_proj`` weights (and biases if present)."""
        with torch.no_grad():
            if self.is_fused:
                self.experts.down_proj.data.zero_()
            else:
                for exp in self.experts:
                    exp.down_proj.weight.data.zero_()
                    if getattr(exp.down_proj, "bias", None) is not None:
                        exp.down_proj.bias.data.zero_()

    @torch.no_grad()
    def compute_router(self, x_2d: Tensor) -> tuple[Tensor, Tensor]:
        """Compute exact ``(topk_idx [N, top_k] int64, topk_weights [N, top_k] fp32)``."""
        if x_2d.ndim != 2 or x_2d.shape[1] != self.hidden_dim:
            raise ValueError(
                f"Expected x_2d shape [N, {self.hidden_dim}], got {tuple(x_2d.shape)}"
            )
        x_dev = x_2d.to(device=self.device, dtype=self.dtype)
        gate_out = self.gate(x_dev)
        if isinstance(gate_out, tuple) and len(gate_out) == 3:
            # transformers v5.x TopKRouter returns (router_logits, router_scores, router_indices)
            _, router_scores, router_indices = gate_out
            return router_indices.long(), router_scores.float()
        router_logits = gate_out[0] if isinstance(gate_out, tuple) else gate_out
        if router_logits.ndim != 2 or router_logits.shape[1] != self.num_experts:
            raise ValueError(
                f"Unexpected router logits shape {tuple(router_logits.shape)} "
                f"for num_experts={self.num_experts}"
            )
        router_probs = F.softmax(router_logits, dim=-1, dtype=torch.float32)
        topk_weights, topk_idx = torch.topk(router_probs, self.top_k, dim=-1)
        if self.norm_topk_prob:
            topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        return topk_idx.long(), topk_weights.float()

    @torch.no_grad()
    def compute_expert_hidden(self, expert_idx: int, x_e: Tensor) -> Tensor:
        """Compute SwiGLU hidden activations ``act_fn(x W_g^T) * (x W_u^T)`` in fp32."""
        if x_e.ndim != 2 or x_e.shape[1] != self.hidden_dim:
            raise ValueError(
                f"Expected x_e shape [N_e, {self.hidden_dim}], got {tuple(x_e.shape)}"
            )
        dev = x_e.device
        xf = x_e.float()
        w_gate = self.get_gate_weight(expert_idx).to(device=dev, dtype=torch.float32)
        w_up = self.get_up_weight(expert_idx).to(device=dev, dtype=torch.float32)
        gate = F.linear(xf, w_gate)
        up = F.linear(xf, w_up)
        return self.act_fn(gate) * up

    @torch.no_grad()
    def forward_routed_fp64(
        self,
        x_2d: Tensor,
        topk_idx: Tensor,
        topk_weights: Tensor,
        down_weights_override: dict[int, Tensor] | None = None,
    ) -> Tensor:
        """Compute exact routed MoE output ``[N, H]`` in fp64."""
        n_tok = int(x_2d.shape[0])
        dev = x_2d.device
        y_out = torch.zeros((n_tok, self.hidden_dim), dtype=torch.float64, device=dev)
        idx_dev = topk_idx.to(device=dev)
        w_dev = topk_weights.to(device=dev, dtype=torch.float64)

        for e in range(self.num_experts):
            tok_idx, k_pos = torch.where(idx_dev == e)
            if tok_idx.numel() == 0:
                continue
            h_e = self.compute_expert_hidden(e, x_2d[tok_idx]).double()
            z_e = h_e * w_dev[tok_idx, k_pos].unsqueeze(-1)
            if down_weights_override is not None and e in down_weights_override:
                w_down = down_weights_override[e].to(device=dev, dtype=torch.float64)
            else:
                w_down = self.get_down_weight(e).to(device=dev, dtype=torch.float64)
            contrib = z_e @ w_down.T
            y_out.index_add_(0, tok_idx, contrib)
        return y_out


def get_moe_adapter(layer: nn.Module) -> MoEBlockAdapter:
    """Return a ``MoEBlockAdapter`` for ``layer`` or raise ``ValueError``."""
    mlp = _find_moe_mlp(layer)
    if mlp is None:
        raise ValueError(f"Layer {type(layer).__name__} does not contain a supported MoE block.")
    return MoEBlockAdapter(mlp)


def list_moe_layer_indices(slice_model: FrozenHFSlice) -> list[int]:
    """Return sorted local layer indices within ``slice_model`` that are MoE layers."""
    return [i for i, layer in enumerate(slice_model.layers) if is_moe_layer(layer)]


# ---------------------------------------------------------------------------
# Domain-Blind Calibration Capture
# ---------------------------------------------------------------------------

@dataclass
class LayerIOCache:
    """Recorded intact MoE inputs, outputs, and routing for one layer."""

    local_layer_idx: int
    global_layer_idx: int
    x: Tensor             # [N, H] fp32
    y: Tensor             # [N, H] fp32
    topk_idx: Tensor      # [N, top_k] int64
    topk_weights: Tensor  # [N, top_k] fp32


@torch.no_grad()
def stream_prefix_hidden_states(
    model_id_or_dir: str | Path,
    input_ids_list: Sequence[Tensor],
    start_layer: int,
    device: torch.device | str,
    compute_dtype: torch.dtype = torch.bfloat16,
    revision: str | None = None,
) -> list[Tensor]:
    """Stream layers ``0 .. start_layer - 1`` one at a time to obtain hidden states entering ``start_layer``.

    Returns CPU fp32 tensors ``[B, T, H]`` matching ``input_ids_list`` order.
    """
    if not input_ids_list:
        raise ValueError("input_ids_list must be non-empty")
    if start_layer < 0:
        raise ValueError(f"start_layer must be >= 0, got {start_layer}")
    dev = torch.device(device)
    ids_norm = [
        (ids.unsqueeze(0) if ids.ndim == 1 else ids).to(dtype=torch.long)
        for ids in input_ids_list
    ]

    with _SafetensorsCheckpoint(
        model_id_or_dir,
        revision=revision,
        needed_layer_indices=list(range(start_layer)),
        include_embeddings=True,
    ) as ckpt:
        assert ckpt.snapshot_dir is not None
        text_cfg, _, layer_cls, rotary_cls, embed_meta, resolved_attn_impl = _resolve_text_model_classes(
            ckpt.snapshot_dir
        )
        num_layers = int(text_cfg.num_hidden_layers)
        if start_layer >= num_layers:
            raise ValueError(f"start_layer={start_layer} out of range for {num_layers} layers")

        embed = _load_embed_tokens(ckpt, embed_meta, compute_dtype).to(dev)
        embed.eval()
        hidden_list = [embed(ids.to(dev)).detach().cpu() for ids in ids_norm]
        del embed
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        rotary_emb = rotary_cls(text_cfg).to(device=dev) if rotary_cls is not None else None
        rotary_has_layer_type = (
            rotary_emb is not None
            and "layer_type" in inspect.signature(rotary_emb.forward).parameters
        )
        raw_types = getattr(text_cfg, "layer_types", None)
        _, _, sliding_window, _ = _extract_slice_config_meta(
            text_cfg, list(range(max(start_layer, 1)))
        )
        use_none_for_full = resolved_attn_impl in ("sdpa", "flash_attention_2")
        use_bool_mask = resolved_attn_impl == "sdpa"

        for L in range(start_layer):
            layer = _load_single_layer(ckpt, text_cfg, layer_cls, L, compute_dtype).to(dev)
            layer.eval()
            try:
                lt = raw_types[L] if raw_types is not None else None
                is_ssm = _is_ssm_layer(layer, lt)
                pset = frozenset(inspect.signature(layer.forward).parameters.keys())
                for si, h_cpu in enumerate(hidden_list):
                    h = h_cpu.to(device=dev, dtype=compute_dtype)
                    B, T, _ = h.shape
                    position_ids = torch.arange(T, device=dev).unsqueeze(0).expand(B, -1)
                    cache_position = torch.arange(T, device=dev)
                    if is_ssm:
                        attn_mask = None
                    elif (
                        lt in ("sliding_attention", None)
                        and sliding_window is not None
                        and T > sliding_window
                    ):
                        attn_mask = _build_4d_causal_mask(
                            B, T, h.dtype, dev, sliding_window=sliding_window, boolean=use_bool_mask
                        )
                    elif use_none_for_full:
                        attn_mask = None
                    else:
                        attn_mask = _build_4d_causal_mask(
                            B, T, h.dtype, dev, sliding_window=None, boolean=use_bool_mask
                        )

                    kwargs: dict[str, Any] = {}
                    if "attention_mask" in pset:
                        kwargs["attention_mask"] = attn_mask
                    if "position_ids" in pset:
                        kwargs["position_ids"] = position_ids
                    if "past_key_values" in pset:
                        kwargs["past_key_values"] = None
                    elif "past_key_value" in pset:
                        kwargs["past_key_value"] = None
                    if "use_cache" in pset:
                        kwargs["use_cache"] = False
                    if "cache_position" in pset:
                        kwargs["cache_position"] = cache_position
                    if "position_embeddings" in pset and rotary_emb is not None:
                        if rotary_has_layer_type and lt is not None:
                            kwargs["position_embeddings"] = rotary_emb(h, position_ids, layer_type=lt)
                        else:
                            kwargs["position_embeddings"] = rotary_emb(h, position_ids)
                    out = layer(h, **kwargs)
                    hidden_list[si] = (out[0] if isinstance(out, tuple) else out).detach().cpu()
            finally:
                del layer
                if dev.type == "cuda":
                    torch.cuda.empty_cache()

        del rotary_emb

    return [h.float() for h in hidden_list]


@torch.no_grad()
def capture_moe_layer_io(
    slice_model: FrozenHFSlice,
    hidden_batches: Sequence[Tensor],
    skip_bos: bool = False,
    max_tokens: int | None = None,
    store_device: str | torch.device = "cpu",
) -> dict[int, LayerIOCache]:
    """Stream calibration hidden-state batches through ``slice_model`` and record MoE IO.

    For every MoE layer in ``slice_model``, captures:
      - ``x``: MoE input ``[N, H]`` (fp32)
      - ``y``: intact MoE output ``[N, H]`` (fp32)
      - ``topk_idx``: exact intact top-k expert indices ``[N, top_k]`` (int64)
      - ``topk_weights``: exact intact top-k routing weights ``[N, top_k]`` (fp32)
    """
    if not hidden_batches:
        raise ValueError("hidden_batches must be non-empty")
    if max_tokens is not None and max_tokens <= 0:
        raise ValueError(f"max_tokens must be positive, got {max_tokens}")

    moe_indices = list_moe_layer_indices(slice_model)
    if not moe_indices:
        raise ValueError("slice_model contains no MoE layers")

    store_dev = torch.device(store_device)
    model_dev = next(slice_model.parameters()).device

    buffers: dict[int, dict[str, list[Tensor]]] = {
        idx: {"x": [], "y": [], "topk_idx": [], "topk_weights": []}
        for idx in moe_indices
    }
    token_totals: dict[int, int] = {idx: 0 for idx in moe_indices}
    handles: list[Any] = []

    def _make_hook(local_idx: int, adapter: MoEBlockAdapter):
        def _hook(_mod, args, out):
            if max_tokens is not None and token_totals[local_idx] >= max_tokens:
                return
            x_in = args[0]
            y_out = out[0] if isinstance(out, tuple) else out
            if x_in.ndim == 3:
                B, T, H = x_in.shape
                if skip_bos and T > 1:
                    x_use = x_in[:, 1:, :].reshape(-1, H)
                    y_use = y_out[:, 1:, :].reshape(-1, H)
                else:
                    x_use = x_in.reshape(-1, H)
                    y_use = y_out.reshape(-1, H)
            elif x_in.ndim == 2:
                x_use = x_in
                y_use = y_out
            else:
                raise ValueError(f"Unexpected MoE input shape {tuple(x_in.shape)}")

            topk_idx, topk_weights = adapter.compute_router(x_use)

            if max_tokens is not None:
                rem = max_tokens - token_totals[local_idx]
                if rem <= 0:
                    return
                if x_use.shape[0] > rem:
                    x_use = x_use[:rem]
                    y_use = y_use[:rem]
                    topk_idx = topk_idx[:rem]
                    topk_weights = topk_weights[:rem]

            buf = buffers[local_idx]
            buf["x"].append(x_use.detach().float().to(store_dev))
            buf["y"].append(y_use.detach().float().to(store_dev))
            buf["topk_idx"].append(topk_idx.detach().long().to(store_dev))
            buf["topk_weights"].append(topk_weights.detach().float().to(store_dev))
            token_totals[local_idx] += int(x_use.shape[0])

        return _hook

    was_training = slice_model.training
    slice_model.eval()
    try:
        for local_idx in moe_indices:
            adapter = get_moe_adapter(slice_model.layers[local_idx])
            handles.append(adapter.mlp.register_forward_hook(_make_hook(local_idx, adapter)))

        for batch in hidden_batches:
            if max_tokens is not None and all(token_totals[i] >= max_tokens for i in moe_indices):
                break
            b_in = batch.to(device=model_dev, dtype=torch.float32)
            if b_in.ndim != 3 or b_in.shape[-1] != slice_model.hidden_dim:
                raise ValueError(
                    f"Expected batch shape [B, T, {slice_model.hidden_dim}], got {tuple(b_in.shape)}"
                )
            slice_model(b_in)
    finally:
        for h in handles:
            h.remove()
        if was_training:
            slice_model.train(True)

    result: dict[int, LayerIOCache] = {}
    for local_idx in moe_indices:
        buf = buffers[local_idx]
        if not buf["x"]:
            raise RuntimeError(f"No tokens captured for MoE layer local_idx={local_idx}")
        result[local_idx] = LayerIOCache(
            local_layer_idx=local_idx,
            global_layer_idx=int(slice_model.layer_indices[local_idx]),
            x=torch.cat(buf["x"], dim=0),
            y=torch.cat(buf["y"], dim=0),
            topk_idx=torch.cat(buf["topk_idx"], dim=0),
            topk_weights=torch.cat(buf["topk_weights"], dim=0),
        )
    return result


# ---------------------------------------------------------------------------
# Consumer-Pullback-Weighted L2 Scoring & Masks
# ---------------------------------------------------------------------------

def _get_norm_weight_fp64(layer: nn.Module, attr_names: Sequence[str], hidden_dim: int, device: torch.device) -> Tensor | None:
    for name in attr_names:
        norm = getattr(layer, name, None)
        if norm is not None:
            w = getattr(norm, "weight", None)
            if isinstance(w, Tensor) and w.ndim == 1 and w.shape[0] == hidden_dim:
                return w.detach().to(device=device, dtype=torch.float64)
    return None


@torch.no_grad()
def compute_consumer_pullback_gram(
    next_layer: nn.Module | None,
    hidden_dim: int,
    device: torch.device | str = "cpu",
) -> Tensor:
    """Compute next-layer consumer pullback Gram matrix ``G_tilde`` in fp64, trace-normalized to ``hidden_dim``.

    Accumulates ``(W diag(gamma))^T (W diag(gamma))`` over ``next_layer``'s attention QKV
    projections and MLP/MoE consumers (router + expected active experts + shared expert).
    When ``next_layer is None`` (last layer of a slice), returns ``I_H`` in fp64.
    """
    dev = torch.device(device)
    if next_layer is None:
        return torch.eye(hidden_dim, dtype=torch.float64, device=dev)

    gram = torch.zeros((hidden_dim, hidden_dim), dtype=torch.float64, device=dev)
    found_any = False

    def _add_weight(w: Tensor, gamma: Tensor | None, scale: float = 1.0) -> None:
        nonlocal found_any
        wf = w.detach().to(device=dev, dtype=torch.float64)
        if wf.ndim != 2 or wf.shape[1] != hidden_dim:
            raise ValueError(
                f"Consumer weight must have shape [*, {hidden_dim}], got {tuple(wf.shape)}"
            )
        if gamma is not None:
            wf = wf * gamma.unsqueeze(0)
        gram.add_(wf.T @ wf, alpha=float(scale))
        found_any = True

    # 1. Attention QKV consumers
    gamma_in = _get_norm_weight_fp64(
        next_layer, ("input_layernorm", "norm1", "ln_1", "attention_norm"), hidden_dim, dev
    )
    attn = _get_layer_attention(next_layer)
    if attn is not None:
        for proj_name in ("q_proj", "k_proj", "v_proj", "qkv_proj"):
            proj = getattr(attn, proj_name, None)
            if isinstance(proj, nn.Linear) and proj.weight.shape[1] == hidden_dim:
                _add_weight(proj.weight, gamma_in, scale=1.0)

    # 2. MLP / MoE consumers
    gamma_post = _get_norm_weight_fp64(
        next_layer, ("post_attention_layernorm", "norm2", "ln_2", "ffn_norm"), hidden_dim, dev
    )
    if is_moe_layer(next_layer):
        nxt_adapter = get_moe_adapter(next_layer)
        # Router gate weights
        gate_w = getattr(nxt_adapter.gate, "weight", None)
        if isinstance(gate_w, Tensor) and gate_w.ndim == 2 and gate_w.shape[1] == hidden_dim:
            _add_weight(gate_w, gamma_post, scale=1.0)
        # Expected active routed experts: scale each expert by top_k / num_experts
        exp_scale = float(nxt_adapter.top_k) / float(nxt_adapter.num_experts)
        for e in range(nxt_adapter.num_experts):
            _add_weight(nxt_adapter.get_gate_weight(e), gamma_post, scale=exp_scale)
            _add_weight(nxt_adapter.get_up_weight(e), gamma_post, scale=exp_scale)
        # Optional shared expert (e.g., Qwen2MoE)
        shared_exp = getattr(nxt_adapter.mlp, "shared_expert", None)
        if shared_exp is not None:
            for pname in ("gate_proj", "up_proj"):
                proj = getattr(shared_exp, pname, None)
                if isinstance(proj, nn.Linear) and proj.weight.shape[1] == hidden_dim:
                    _add_weight(proj.weight, gamma_post, scale=1.0)
    else:
        mlp = getattr(next_layer, "mlp", None)
        if mlp is not None:
            for pname in ("gate_proj", "up_proj", "fc1", "gate_up_proj"):
                proj = getattr(mlp, pname, None)
                if isinstance(proj, nn.Linear) and proj.weight.shape[1] == hidden_dim:
                    _add_weight(proj.weight, gamma_post, scale=1.0)

    if not found_any:
        raise RuntimeError(
            f"compute_consumer_pullback_gram found 0 consumer weights on {type(next_layer).__name__}"
        )

    gram = 0.5 * (gram + gram.T)
    tr = float(torch.trace(gram).item())
    if tr <= 0.0 or not torch.isfinite(torch.tensor(tr)):
        raise RuntimeError(f"Invalid consumer pullback Gram trace: {tr}")
    return gram * (float(hidden_dim) / tr)


@dataclass
class LayerNeuronScores:
    """Per-neuron importance scores for one MoE layer (all fp64 tensors on CPU)."""

    local_layer_idx: int
    global_layer_idx: int
    scores_pull: Tensor      # [E, d_moe] fp64: (d^T G_tilde d) * sum_t z^2
    scores_l2: Tensor        # [E, d_moe] fp64: ||d||_2^2 * sum_t z^2
    scores_top_norm: Tensor  # [E, d_moe] fp64: ||d||_2 * max_t |z|
    sum_z2: Tensor           # [E, d_moe] fp64
    max_abs_z: Tensor        # [E, d_moe] fp64
    token_counts: Tensor     # [E] int64
    gram_trace: float


@torch.no_grad()
def score_moe_neurons(
    slice_model: FrozenHFSlice,
    io_cache: dict[int, LayerIOCache],
    device: torch.device | str | None = None,
) -> dict[int, LayerNeuronScores]:
    """Compute pullback-weighted L2, unweighted L2, and TopNorm scores for every cached MoE layer."""
    if not io_cache:
        raise ValueError("io_cache must be non-empty")

    results: dict[int, LayerNeuronScores] = {}
    n_layers = len(slice_model.layers)

    for local_idx, cache in sorted(io_cache.items()):
        if not (0 <= local_idx < n_layers):
            raise ValueError(f"local_layer_idx {local_idx} out of range [0, {n_layers - 1}]")
        layer = slice_model.layers[local_idx]
        adapter = get_moe_adapter(layer)
        comp_dev = torch.device(device) if device is not None else adapter.device

        next_layer = slice_model.layers[local_idx + 1] if (local_idx + 1 < n_layers) else None
        g_tilde = compute_consumer_pullback_gram(next_layer, adapter.hidden_dim, device=comp_dev)
        gram_trace = float(torch.trace(g_tilde).item())

        E = adapter.num_experts
        d_moe = adapter.intermediate_dim

        scores_pull = torch.zeros((E, d_moe), dtype=torch.float64, device=comp_dev)
        scores_l2 = torch.zeros((E, d_moe), dtype=torch.float64, device=comp_dev)
        scores_top_norm = torch.zeros((E, d_moe), dtype=torch.float64, device=comp_dev)
        sum_z2 = torch.zeros((E, d_moe), dtype=torch.float64, device=comp_dev)
        max_abs_z = torch.zeros((E, d_moe), dtype=torch.float64, device=comp_dev)
        token_counts = torch.zeros((E,), dtype=torch.int64, device="cpu")

        x_all = cache.x.to(device=comp_dev, dtype=torch.float32)
        idx_all = cache.topk_idx.to(device=comp_dev)
        w_all = cache.topk_weights.to(device=comp_dev, dtype=torch.float32)

        for e in range(E):
            tok_idx, k_pos = torch.where(idx_all == e)
            n_e = int(tok_idx.numel())
            token_counts[e] = n_e
            if n_e > 0:
                h_e = adapter.compute_expert_hidden(e, x_all[tok_idx])  # [N_e, d_moe] fp32
                z_e = (h_e * w_all[tok_idx, k_pos].unsqueeze(-1)).double()  # [N_e, d_moe] fp64
                sum_z2[e] = (z_e * z_e).sum(dim=0)
                max_abs_z[e] = z_e.abs().max(dim=0).values

            d_e = adapter.get_down_weight(e).to(device=comp_dev, dtype=torch.float64)  # [H, d_moe]
            pull_norm2 = (d_e * (g_tilde @ d_e)).sum(dim=0).clamp_min(0.0)
            l2_norm2 = (d_e * d_e).sum(dim=0).clamp_min(0.0)

            scores_pull[e] = pull_norm2 * sum_z2[e]
            scores_l2[e] = l2_norm2 * sum_z2[e]
            scores_top_norm[e] = torch.sqrt(l2_norm2) * max_abs_z[e]

        results[local_idx] = LayerNeuronScores(
            local_layer_idx=local_idx,
            global_layer_idx=cache.global_layer_idx,
            scores_pull=scores_pull.cpu(),
            scores_l2=scores_l2.cpu(),
            scores_top_norm=scores_top_norm.cpu(),
            sum_z2=sum_z2.cpu(),
            max_abs_z=max_abs_z.cpu(),
            token_counts=token_counts,
            gram_trace=gram_trace,
        )

    return results


def build_topk_mask(scores: Tensor, keep_frac: float) -> Tensor:
    """Return boolean mask of same shape as ``scores`` keeping top ``keep_frac`` entries."""
    if not (0.0 <= keep_frac <= 1.0):
        raise ValueError(f"keep_frac must be in [0, 1], got {keep_frac}")
    flat = scores.reshape(-1)
    total = int(flat.numel())
    mask_flat = torch.zeros(total, dtype=torch.bool, device=scores.device)
    if keep_frac == 0.0 or total == 0:
        return mask_flat.reshape(scores.shape)
    if keep_frac == 1.0:
        mask_flat.fill_(True)
        return mask_flat.reshape(scores.shape)
    k = max(1, min(total, int(round(keep_frac * total))))
    topk_idx = torch.topk(flat, k=k, largest=True, sorted=False).indices
    mask_flat[topk_idx] = True
    return mask_flat.reshape(scores.shape)


def build_random_mask(shape: tuple[int, int], keep_count: int, seed: int) -> Tensor:
    """Return deterministic boolean mask of ``shape`` with exact ``keep_count`` True entries."""
    total = int(shape[0] * shape[1])
    if not (0 <= keep_count <= total):
        raise ValueError(f"keep_count={keep_count} out of range [0, {total}]")
    mask_flat = torch.zeros(total, dtype=torch.bool)
    if keep_count == 0:
        return mask_flat.reshape(shape)
    if keep_count == total:
        mask_flat.fill_(True)
        return mask_flat.reshape(shape)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    perm = torch.randperm(total, generator=gen)[:keep_count]
    mask_flat[perm] = True
    return mask_flat.reshape(shape)


def jaccard_overlap(
    mask_a: Tensor | dict[int, Tensor],
    mask_b: Tensor | dict[int, Tensor],
) -> float:
    """Compute exact Jaccard overlap ``|A & B| / |A | B|`` between two boolean masks (or dicts)."""
    if isinstance(mask_a, dict) and isinstance(mask_b, dict):
        if set(mask_a.keys()) != set(mask_b.keys()):
            raise ValueError(f"Mask dict keys mismatch: {sorted(mask_a.keys())} vs {sorted(mask_b.keys())}")
        inter = 0
        union = 0
        for k in sorted(mask_a.keys()):
            a = mask_a[k].bool().cpu()
            b = mask_b[k].bool().cpu()
            if a.shape != b.shape:
                raise ValueError(f"Mask shape mismatch at key {k}: {tuple(a.shape)} vs {tuple(b.shape)}")
            inter += int((a & b).sum().item())
            union += int((a | b).sum().item())
        return 1.0 if union == 0 else float(inter) / float(union)

    if isinstance(mask_a, Tensor) and isinstance(mask_b, Tensor):
        a = mask_a.bool().cpu()
        b = mask_b.bool().cpu()
        if a.shape != b.shape:
            raise ValueError(f"Mask shape mismatch: {tuple(a.shape)} vs {tuple(b.shape)}")
        inter = int((a & b).sum().item())
        union = int((a | b).sum().item())
        return 1.0 if union == 0 else float(inter) / float(union)

    raise TypeError("mask_a and mask_b must both be Tensors or both be dict[int, Tensor]")


# ---------------------------------------------------------------------------
# Carving Modes & Closed-Form fp64 Cholesky W_down Ridge Refit
# ---------------------------------------------------------------------------

@torch.no_grad()
def _refit_layer_cholesky_fp64(
    adapter: MoEBlockAdapter,
    keep_mask: Tensor,
    io_fit: LayerIOCache,
    io_val: LayerIOCache,
    ridge_grid: Sequence[float],
    device: torch.device,
) -> dict[str, Any]:
    """Refit kept ``W_down`` columns per expert via closed-form fp64 Cholesky ridge regression.

    Solves ``min_{dW_e} ||Z_e (W_init_e + dW_e) - Y_e||_F^2 + lam_eff ||dW_e||_F^2`` on ``D_fit``,
    selects ``lambda*`` by minimizing full-MoE relative reconstruction error on ``D_val``,
    writes optimal refitted ``W_down`` into ``adapter``, and returns exact diagnostics including
    ``rel_chol``, ``rel_raw``, ``rel_chol_fit``, ``best_lambda``, and ``chol_solve_res``.
    """
    if not ridge_grid:
        raise ValueError("ridge_grid must be non-empty")

    E = adapter.num_experts
    H = adapter.hidden_dim
    d_moe = adapter.intermediate_dim
    if tuple(keep_mask.shape) != (E, d_moe):
        raise ValueError(f"Expected keep_mask shape {(E, d_moe)}, got {tuple(keep_mask.shape)}")

    mask_bool = keep_mask.bool().cpu()

    x_fit = io_fit.x.to(device=device, dtype=torch.float32)
    idx_fit = io_fit.topk_idx.to(device=device)
    w_fit = io_fit.topk_weights.to(device=device, dtype=torch.float64)

    x_val = io_val.x.to(device=device, dtype=torch.float32)
    idx_val = io_val.topk_idx.to(device=device)
    w_val = io_val.topk_weights.to(device=device, dtype=torch.float64)

    n_fit = int(x_fit.shape[0])
    n_val = int(x_val.shape[0])

    # Precompute per-expert fit Gram/RHS and val projections in fp64.
    y_fit_intact = torch.zeros((n_fit, H), dtype=torch.float64, device=device)
    y_val_intact = torch.zeros((n_val, H), dtype=torch.float64, device=device)
    y_val_raw = torch.zeros((n_val, H), dtype=torch.float64, device=device)

    fit_systems: dict[int, tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]] = {}
    # Maps e -> (keep_cols, gram_e [k_e, k_e], rhs_e [k_e, H], w_init_e [k_e, H], tok_fit, z_fit_keep)
    val_active: dict[int, tuple[Tensor, Tensor]] = {}
    # Maps e -> (tok_val, z_val_keep [N_val_e, k_e])

    raw_down_weights: dict[int, Tensor] = {}
    refit_experts = 0
    skipped_experts = 0

    for e in range(E):
        w_down_orig = adapter.get_down_weight(e).to(device=device, dtype=torch.float64)  # [H, d_moe]
        keep_cols = torch.nonzero(mask_bool[e], as_tuple=False).squeeze(-1).to(device=device)
        k_e = int(keep_cols.numel())

        # Raw masked weight (dropped columns strictly 0)
        w_raw = torch.zeros_like(w_down_orig)
        if k_e > 0:
            w_raw[:, keep_cols] = w_down_orig[:, keep_cols]
        raw_down_weights[e] = w_raw

        # Fit tokens
        tok_f, kpos_f = torch.where(idx_fit == e)
        if tok_f.numel() > 0:
            h_f = adapter.compute_expert_hidden(e, x_fit[tok_f]).double()
            z_f = h_f * w_fit[tok_f, kpos_f].unsqueeze(-1)  # [N_f, d_moe]
            y_e_f = z_f @ w_down_orig.T  # [N_f, H]
            y_fit_intact.index_add_(0, tok_f, y_e_f)
            if k_e > 0:
                z_f_keep = z_f[:, keep_cols]  # [N_f, k_e]
                w_init_e = w_down_orig[:, keep_cols].T  # [k_e, H]
                resid_f = y_e_f - z_f_keep @ w_init_e  # [N_f, H]
                gram_e = z_f_keep.T @ z_f_keep  # [k_e, k_e]
                gram_e = 0.5 * (gram_e + gram_e.T)
                rhs_e = z_f_keep.T @ resid_f  # [k_e, H]
                fit_systems[e] = (keep_cols, gram_e, rhs_e, w_init_e, tok_f, z_f_keep)
                refit_experts += 1
            else:
                skipped_experts += 1
        else:
            skipped_experts += 1

        # Val tokens
        tok_v, kpos_v = torch.where(idx_val == e)
        if tok_v.numel() > 0:
            h_v = adapter.compute_expert_hidden(e, x_val[tok_v]).double()
            z_v = h_v * w_val[tok_v, kpos_v].unsqueeze(-1)  # [N_v, d_moe]
            y_e_v = z_v @ w_down_orig.T
            y_val_intact.index_add_(0, tok_v, y_e_v)
            if k_e > 0:
                z_v_keep = z_v[:, keep_cols]
                y_val_raw.index_add_(0, tok_v, z_v_keep @ w_down_orig[:, keep_cols].T)
                val_active[e] = (tok_v, z_v_keep)

    val_denom = float(torch.linalg.norm(y_val_intact).item())
    fit_denom = float(torch.linalg.norm(y_fit_intact).item())
    rel_raw = (
        float(torch.linalg.norm(y_val_raw - y_val_intact).item()) / max(val_denom, 1e-12)
        if val_denom > 0.0
        else 0.0
    )

    best_lam: float | None = None
    best_rel_val = float("inf")
    best_rel_fit = float("inf")
    best_solve_res = 0.0
    best_solutions: dict[int, Tensor] = {}

    for lam in ridge_grid:
        lam_f = float(lam)
        if lam_f <= 0.0:
            raise ValueError(f"ridge_grid entries must be > 0, got {lam_f}")

        cand_solutions: dict[int, Tensor] = {}
        y_val_hat = torch.zeros((n_val, H), dtype=torch.float64, device=device)
        max_solve_res = 0.0
        chol_failed = False

        for e, (keep_cols, gram_e, rhs_e, w_init_e, _, _) in fit_systems.items():
            k_e = gram_e.shape[0]
            tr_scale = max(float(torch.trace(gram_e).item()) / float(k_e), 1e-8)
            lam_eff = lam_f * tr_scale
            a_mat = gram_e + lam_eff * torch.eye(k_e, dtype=torch.float64, device=device)
            try:
                l_fac = torch.linalg.cholesky(a_mat)
                delta_w = torch.cholesky_solve(rhs_e, l_fac)  # [k_e, H]
            except RuntimeError:
                chol_failed = True
                break

            rhs_norm = float(torch.linalg.norm(rhs_e).item())
            if rhs_norm > 1e-30:
                res = float(torch.linalg.norm(a_mat @ delta_w - rhs_e).item()) / rhs_norm
                if res > max_solve_res:
                    max_solve_res = res

            w_hat_e = w_init_e + delta_w  # [k_e, H]
            cand_solutions[e] = w_hat_e

            if e in val_active:
                tok_v, z_v_keep = val_active[e]
                y_val_hat.index_add_(0, tok_v, z_v_keep @ w_hat_e)

        if chol_failed:
            continue

        # Also include experts that had kept columns on val but no fit tokens (retain raw weights)
        for e, (tok_v, z_v_keep) in val_active.items():
            if e not in cand_solutions:
                keep_cols = torch.nonzero(mask_bool[e], as_tuple=False).squeeze(-1).to(device=device)
                w_init_e = raw_down_weights[e][:, keep_cols].T
                y_val_hat.index_add_(0, tok_v, z_v_keep @ w_init_e)

        rel_val = (
            float(torch.linalg.norm(y_val_hat - y_val_intact).item()) / max(val_denom, 1e-12)
            if val_denom > 0.0
            else 0.0
        )

        if rel_val < best_rel_val:
            # Compute fit error for the new winner
            y_fit_hat = torch.zeros((n_fit, H), dtype=torch.float64, device=device)
            for e, (_, _, _, _, tok_f, z_f_keep) in fit_systems.items():
                y_fit_hat.index_add_(0, tok_f, z_f_keep @ cand_solutions[e])
            rel_fit = (
                float(torch.linalg.norm(y_fit_hat - y_fit_intact).item()) / max(fit_denom, 1e-12)
                if fit_denom > 0.0
                else 0.0
            )
            best_rel_val = rel_val
            best_rel_fit = rel_fit
            best_lam = lam_f
            best_solve_res = max_solve_res
            best_solutions = cand_solutions

    if best_lam is None:
        raise RuntimeError(f"All Cholesky solves failed across ridge_grid={list(ridge_grid)}")

    # Write final refitted weights into adapter (dropped columns strictly 0)
    for e in range(E):
        if e in best_solutions:
            keep_cols = fit_systems[e][0]
            new_w = torch.zeros((H, d_moe), dtype=torch.float64, device=device)
            new_w[:, keep_cols] = best_solutions[e].T
            adapter.set_down_weight(e, new_w)
        else:
            adapter.set_down_weight(e, raw_down_weights[e])

    return {
        "rel_raw": float(rel_raw),
        "rel_chol": float(best_rel_val),
        "rel_chol_fit": float(best_rel_fit),
        "best_lambda": float(best_lam),
        "chol_solve_res": float(best_solve_res),
        "refit_experts": int(refit_experts),
        "skipped_experts": int(skipped_experts),
    }


@dataclass
class CarvingResult:
    """Output of ``apply_moe_carving``."""

    slice_model: FrozenHFSlice
    mode: str
    keep_frac: float
    masks: dict[int, Tensor] = field(default_factory=dict)
    layer_stats: dict[int, dict[str, Any]] = field(default_factory=dict)


@torch.no_grad()
def apply_moe_carving(
    slice_model: FrozenHFSlice,
    mode: str,
    keep_frac: float = 0.03,
    scores: dict[int, LayerNeuronScores] | None = None,
    io_fit: dict[int, LayerIOCache] | None = None,
    io_val: dict[int, LayerIOCache] | None = None,
    seed: int = 42,
    ridge_grid: Sequence[float] = DEFAULT_RIDGE_GRID,
    clone: bool = True,
    device: torch.device | str | None = None,
) -> CarvingResult:
    """Apply an Exp 10A MoE carving mode to ``slice_model``.

    Supported modes:
      - ``intact``: 100% intact weights.
      - ``core_raw``: top-``keep_frac`` neurons by ``scores_pull``, zero refit.
      - ``core_chol``: top-``keep_frac`` by ``scores_pull`` + fp64 Cholesky ``W_down`` ridge refit.
      - ``complement``: bottom ``1 - keep_frac`` neurons (exact complement of ``core_raw``).
      - ``random_raw``: matched-count random ``keep_frac`` neurons, zero refit.
      - ``random_chol``: matched-count random ``keep_frac`` + fp64 Cholesky ``W_down`` ridge refit.
      - ``top_norm``: top-``keep_frac`` neurons by ``scores_top_norm`` (massive-activation sink control).
      - ``attn_only``: 0% routed MoE (zeros routed experts while keeping Attention + RMSNorm intact).

    When ``clone=True`` (default), returns a deep-copied carved slice without mutating ``slice_model``.
    """
    if mode not in CARVING_MODES:
        raise ValueError(f"Unknown carving mode {mode!r}; expected one of {CARVING_MODES}")
    if not (0.0 <= keep_frac <= 1.0):
        raise ValueError(f"keep_frac must be in [0, 1], got {keep_frac}")

    needs_scores = mode in ("core_raw", "core_chol", "complement", "top_norm")
    needs_chol = mode in ("core_chol", "random_chol")

    if needs_scores and scores is None:
        raise ValueError(f"mode={mode!r} requires `scores` from score_moe_neurons()")
    if needs_chol and io_fit is None:
        raise ValueError(f"mode={mode!r} requires `io_fit` from capture_moe_layer_io()")

    eff_io_val = io_val if io_val is not None else io_fit
    target = copy.deepcopy(slice_model) if clone else slice_model
    moe_indices = list_moe_layer_indices(target)
    if not moe_indices:
        raise ValueError("slice_model contains no MoE layers")

    masks: dict[int, Tensor] = {}
    layer_stats: dict[int, dict[str, Any]] = {}

    for local_idx in moe_indices:
        adapter = get_moe_adapter(target.layers[local_idx])
        shape = (adapter.num_experts, adapter.intermediate_dim)
        total = int(shape[0] * shape[1])
        comp_dev = torch.device(device) if device is not None else adapter.device

        if mode == "intact":
            mask = torch.ones(shape, dtype=torch.bool)
        elif mode == "attn_only":
            mask = torch.zeros(shape, dtype=torch.bool)
            adapter.zero_routed_experts()
        elif mode in ("core_raw", "core_chol"):
            assert scores is not None
            if local_idx not in scores:
                raise KeyError(f"Missing scores for MoE layer local_idx={local_idx}")
            mask = build_topk_mask(scores[local_idx].scores_pull, keep_frac)
        elif mode == "complement":
            assert scores is not None
            if local_idx not in scores:
                raise KeyError(f"Missing scores for MoE layer local_idx={local_idx}")
            core_mask = build_topk_mask(scores[local_idx].scores_pull, keep_frac)
            mask = ~core_mask
        elif mode == "top_norm":
            assert scores is not None
            if local_idx not in scores:
                raise KeyError(f"Missing scores for MoE layer local_idx={local_idx}")
            mask = build_topk_mask(scores[local_idx].scores_top_norm, keep_frac)
        elif mode in ("random_raw", "random_chol"):
            # Match exact keep_count of core_raw for this keep_frac
            if keep_frac == 0.0:
                keep_count = 0
            elif keep_frac == 1.0:
                keep_count = total
            else:
                keep_count = max(1, min(total, int(round(keep_frac * total))))
            digest = hashlib.sha256(f"exp10_rand::{seed}::{local_idx}".encode()).digest()
            layer_seed = int.from_bytes(digest[:8], "little", signed=False) % (2**63 - 1)
            mask = build_random_mask(shape, keep_count, seed=layer_seed)
        else:
            raise AssertionError(f"Unhandled mode {mode!r}")

        masks[local_idx] = mask.cpu()
        kept_count = int(mask.sum().item())
        stats: dict[str, Any] = {
            "local_layer_idx": local_idx,
            "global_layer_idx": int(target.layer_indices[local_idx]),
            "kept_count": kept_count,
            "total_count": total,
            "kept_frac": float(kept_count) / float(total) if total > 0 else 0.0,
        }

        if mode in ("core_raw", "complement", "random_raw", "top_norm"):
            for e in range(adapter.num_experts):
                adapter.mask_down_columns(e, mask[e])
        elif needs_chol:
            assert io_fit is not None and eff_io_val is not None
            if local_idx not in io_fit or local_idx not in eff_io_val:
                raise KeyError(f"Missing IO cache for MoE layer local_idx={local_idx}")
            chol_stats = _refit_layer_cholesky_fp64(
                adapter=adapter,
                keep_mask=mask,
                io_fit=io_fit[local_idx],
                io_val=eff_io_val[local_idx],
                ridge_grid=ridge_grid,
                device=comp_dev,
            )
            stats.update(chol_stats)

        layer_stats[local_idx] = stats

    target.eval()
    for p in target.parameters():
        p.requires_grad_(False)

    return CarvingResult(
        slice_model=target,
        mode=mode,
        keep_frac=float(keep_frac),
        masks=masks,
        layer_stats=layer_stats,
    )


# ---------------------------------------------------------------------------
# Intact-Cached Routing Context (Separates Router Drift from MLP Necessity)
# ---------------------------------------------------------------------------

def _clone_gate_output(out: Any) -> Any:
    if isinstance(out, Tensor):
        return out.detach().clone()
    if isinstance(out, tuple):
        return tuple(_clone_gate_output(x) for x in out)
    raise TypeError(f"Unsupported gate output type: {type(out).__name__}")


def _match_gate_output(cached: Any, live: Any) -> Any:
    if isinstance(cached, Tensor) and isinstance(live, Tensor):
        if tuple(cached.shape) != tuple(live.shape):
            raise ValueError(
                f"CachedRoutingContext shape mismatch: cached={tuple(cached.shape)} "
                f"vs live={tuple(live.shape)}"
            )
        return cached.to(device=live.device, dtype=live.dtype)
    if isinstance(cached, tuple) and isinstance(live, tuple):
        if len(cached) != len(live):
            raise ValueError(
                f"CachedRoutingContext tuple length mismatch: cached={len(cached)} vs live={len(live)}"
            )
        return tuple(_match_gate_output(c, l) for c, l in zip(cached, live))
    raise TypeError(
        f"CachedRoutingContext type mismatch: cached={type(cached).__name__} "
        f"vs live={type(live).__name__}"
    )


def _extract_topk_from_gate_output(adapter: MoEBlockAdapter, gate_out: Any) -> tuple[Tensor, Tensor]:
    if isinstance(gate_out, tuple) and len(gate_out) == 3:
        _, router_scores, router_indices = gate_out
        return router_indices.detach().long().cpu(), router_scores.detach().float().cpu()
    router_logits = gate_out[0] if isinstance(gate_out, tuple) else gate_out
    probs = F.softmax(router_logits.detach(), dim=-1, dtype=torch.float32)
    topk_w, topk_i = torch.topk(probs, adapter.top_k, dim=-1)
    if adapter.norm_topk_prob:
        topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    return topk_i.long().cpu(), topk_w.float().cpu()


class CachedRoutingContext:
    """Record exact router decisions on an intact slice and replay them on a carved slice.

    Usage::

        ctx = CachedRoutingContext()
        with ctx.record(intact_slice):
            y_intact = intact_slice(x)
        with ctx.replay(carved_slice):
            y_carved_replayed = carved_slice(x)

    Works identically for both v5.x ``TopKRouter`` (returns 3-tuple) and v4.x ``nn.Linear``
    gates (returns ``router_logits``), cleanly isolating MLP necessity from router-logit drift.
    """

    def __init__(self) -> None:
        self._raw_cache: dict[int, list[Any]] = {}
        self._topk_cache: dict[int, list[tuple[Tensor, Tensor]]] = {}

    @property
    def cached_routing(self) -> dict[int, tuple[Tensor, Tensor]]:
        """Return latest ``(topk_idx, topk_weights)`` per local MoE layer index."""
        return {idx: entries[-1] for idx, entries in self._topk_cache.items() if entries}

    @contextlib.contextmanager
    def record(self, slice_model: FrozenHFSlice) -> Iterator["CachedRoutingContext"]:
        moe_indices = list_moe_layer_indices(slice_model)
        if not moe_indices:
            raise ValueError("slice_model contains no MoE layers")
        self._raw_cache = {idx: [] for idx in moe_indices}
        self._topk_cache = {idx: [] for idx in moe_indices}
        handles: list[Any] = []

        def _make_record_hook(local_idx: int, adapter: MoEBlockAdapter):
            def _hook(_mod, _args, out):
                self._raw_cache[local_idx].append(_clone_gate_output(out))
                self._topk_cache[local_idx].append(_extract_topk_from_gate_output(adapter, out))
                return out

            return _hook

        try:
            for idx in moe_indices:
                adapter = get_moe_adapter(slice_model.layers[idx])
                handles.append(adapter.gate.register_forward_hook(_make_record_hook(idx, adapter)))
            yield self
        finally:
            for h in handles:
                h.remove()

    @contextlib.contextmanager
    def replay(self, slice_model: FrozenHFSlice) -> Iterator["CachedRoutingContext"]:
        if not self._raw_cache:
            raise RuntimeError("CachedRoutingContext.replay() called before record()")
        moe_indices = list_moe_layer_indices(slice_model)
        if set(moe_indices) != set(self._raw_cache.keys()):
            raise ValueError(
                f"MoE layer indices mismatch between recorded ({sorted(self._raw_cache.keys())}) "
                f"and replay target ({sorted(moe_indices)})"
            )
        call_counts: dict[int, int] = {idx: 0 for idx in moe_indices}
        handles: list[Any] = []

        def _make_replay_hook(local_idx: int):
            def _hook(_mod, _args, live_out):
                entries = self._raw_cache[local_idx]
                c = call_counts[local_idx]
                if c >= len(entries):
                    raise RuntimeError(
                        f"CachedRoutingContext replay exhausted at layer {local_idx}: "
                        f"call #{c + 1} > {len(entries)} recorded calls"
                    )
                call_counts[local_idx] = c + 1
                return _match_gate_output(entries[c], live_out)

            return _hook

        try:
            for idx in moe_indices:
                adapter = get_moe_adapter(slice_model.layers[idx])
                handles.append(adapter.gate.register_forward_hook(_make_replay_hook(idx)))
            yield self
        finally:
            for h in handles:
                h.remove()
