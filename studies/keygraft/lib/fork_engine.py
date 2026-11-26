"""Layer-checkpointed counterfactual prefix fork engine for HF and synthetic decoder stacks.

Runs layers 0..l-1 ONCE, caches per-layer input hidden states and exact forward kwargs
(position_embeddings, attention_mask, position_ids, cache_position, etc.), then replays
only layers[l:] + final_norm + lm_head on the final token (logits_to_keep=1) or explicit
readout_positions for counterfactual hooks/injections at layer l or across band l..L-1.

Supports:
  - Standard HF CausalLM stacks (Llama, Qwen2, Gemma2 incl. softcap & sliding-window masks,
    OLMoE, Qwen3-MoE).
  - Synthetic tiny decoder stacks used in dryrun.py.
  - Exact < 1e-5 fp32 parity against full forward passes, plus optional gradient flow for J-lens.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import torch
import torch.nn as nn


class _PrefixCaptureEarlyStop(Exception):
    """Internal control-flow signal to stop prefix capture right after max requested layer."""


@dataclass
class DecoderStack:
    """Resolved references to a decoder model's layer list, final norm, and LM head."""

    layers: nn.ModuleList
    final_norm: nn.Module | None
    lm_head: nn.Module
    final_logit_softcapping: float | None = None
    has_heterogeneous_layer_types: bool = False


def resolve_decoder_stack(model: nn.Module) -> DecoderStack:
    """Resolve (layers, final_norm, lm_head, logit_softcap) for HF CausalLM or synthetic stacks."""
    # Unwrap DDP / torch.compile wrappers if present
    base = model.module if hasattr(model, "module") and isinstance(model.module, nn.Module) else model

    layers: nn.ModuleList | None = None
    final_norm: nn.Module | None = None
    lm_head: nn.Module | None = None

    if hasattr(base, "model") and hasattr(base.model, "layers"):
        layers = base.model.layers
        final_norm = getattr(base.model, "norm", None)
        lm_head = getattr(base, "lm_head", None)
    elif hasattr(base, "transformer") and hasattr(base.transformer, "h"):
        layers = base.transformer.h
        final_norm = getattr(base.transformer, "ln_f", None)
        lm_head = getattr(base, "lm_head", None)
    elif hasattr(base, "layers"):
        layers = base.layers
        final_norm = getattr(base, "norm", None)
        lm_head = getattr(base, "lm_head", None)

    if layers is None or not isinstance(layers, (nn.ModuleList, Sequence)) or len(layers) == 0:
        raise ValueError(
            f"Could not resolve non-empty decoder layer list on model of type {type(base).__name__}"
        )
    if lm_head is None:
        raise ValueError(
            f"Could not resolve lm_head on model of type {type(base).__name__}"
        )

    config = getattr(base, "config", None)
    softcap = getattr(config, "final_logit_softcapping", None) if config is not None else None
    if softcap is not None:
        softcap = float(softcap)

    attn_types = {getattr(layer, "attention_type", None) for layer in layers}
    attn_types.discard(None)
    sliding_flags = {getattr(layer, "is_sliding", None) for layer in layers}
    sliding_flags.discard(None)
    cfg_layer_types = getattr(config, "layer_types", None) if config is not None else None
    has_cfg_hetero = isinstance(cfg_layer_types, (list, tuple)) and len(set(cfg_layer_types)) > 1
    has_hetero = (len(attn_types) > 1) or (len(sliding_flags) > 1) or has_cfg_hetero

    return DecoderStack(
        layers=layers,  # type: ignore[arg-type]
        final_norm=final_norm,
        lm_head=lm_head,
        final_logit_softcapping=softcap,
        has_heterogeneous_layer_types=has_hetero,
    )


def _detach_value(val: Any) -> Any:
    if isinstance(val, torch.Tensor):
        return val.detach()
    if isinstance(val, tuple):
        return tuple(_detach_value(v) for v in val)
    if isinstance(val, list):
        return [_detach_value(v) for v in val]
    if isinstance(val, dict):
        return {k: _detach_value(v) for k, v in val.items()}
    return val


def _sanitize_layer_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
    """Strip mutable KV-cache kwargs while preserving masks, RoPE embeddings, and position_ids."""
    cleaned: dict[str, Any] = {}
    for k, v in kwargs.items():
        if k in ("hidden_states", "past_key_value", "past_key_values", "cache"):
            continue
        if k == "use_cache":
            cleaned[k] = False
        elif k in ("output_attentions", "output_router_logits"):
            cleaned[k] = False
        else:
            cleaned[k] = _detach_value(v)
    return cleaned


@dataclass
class PrefixForkCache:
    """Cached prefix inputs enabling fast repeated counterfactual forks from any checkpoint layer."""

    num_layers: int
    checkpoint_layers: tuple[int, ...]
    hidden_states_in: dict[int, torch.Tensor]
    layer_extra_args: dict[int, tuple[Any, ...]]
    layer_kwargs: dict[int, dict[str, Any]]
    # Convenience top-level views (populated from the earliest checkpoint layer)
    position_embeddings: Any = None
    attention_mask: Any = None
    position_ids: Any = None
    batch_size: int = 0
    seq_len: int = 0
    base_logits: torch.Tensor | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def get_layer_kwargs(self, layer_idx: int) -> tuple[tuple[Any, ...], dict[str, Any]]:
        """Return (extra_args, kwargs) for layer_idx, falling back to nearest earlier cached layer."""
        if layer_idx in self.layer_kwargs:
            return self.layer_extra_args.get(layer_idx, ()), dict(self.layer_kwargs[layer_idx])
        earlier = [l for l in self.layer_kwargs.keys() if l <= layer_idx]
        if earlier:
            ref = max(earlier)
            return self.layer_extra_args.get(ref, ()), dict(self.layer_kwargs[ref])
        if self.layer_kwargs:
            ref = min(self.layer_kwargs.keys())
            return self.layer_extra_args.get(ref, ()), dict(self.layer_kwargs[ref])
        return (), {}


def capture_prefix_inputs(
    model: nn.Module,
    input_ids: torch.Tensor,
    checkpoint_layers: int | Sequence[int],
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    *,
    stop_after_max_layer: bool = False,
    capture_base_logits: bool = False,
    logits_to_keep: int | None = 1,
    readout_positions: torch.Tensor | Sequence[int] | int | None = None,
    forward_kwargs: dict[str, Any] | None = None,
) -> PrefixForkCache:
    """Run layers 0..l-1 ONCE and cache inputs + exact HF kwargs for counterfactual forks.

    Args:
        model: HF CausalLM or synthetic decoder stack.
        input_ids: Token IDs [B, T] on model's input device.
        checkpoint_layers: Single layer index or sequence of layer indices l in [0, L-1].
        attention_mask: Optional attention mask passed to model.
        position_ids: Optional position IDs passed to model.
        stop_after_max_layer: If True (and layers have homogeneous attention types), abort
            the base forward immediately after capturing max(checkpoint_layers) input so
            layers[max_l:] are never run during capture.
        capture_base_logits: If True, also store base logits (fp32) at readout_positions
            or last `logits_to_keep` tokens (disables early stop).
        logits_to_keep: Number of trailing tokens for optional base_logits (default 1).
        readout_positions: Optional explicit token position(s) for optional base_logits.
        forward_kwargs: Extra kwargs forwarded to model(...) during capture.
    """
    stack = resolve_decoder_stack(model)
    num_layers = len(stack.layers)

    if isinstance(checkpoint_layers, int):
        ckpt_list = [int(checkpoint_layers)]
    else:
        ckpt_list = sorted({int(l) for l in checkpoint_layers})
    if not ckpt_list:
        raise ValueError("checkpoint_layers must be non-empty")
    for l_idx in ckpt_list:
        if not (0 <= l_idx < num_layers):
            raise ValueError(f"checkpoint layer {l_idx} out of range [0, {num_layers - 1}]")

    ckpt_set = set(ckpt_list)
    min_l = ckpt_list[0]
    max_l = ckpt_list[-1]

    # Disable early stop if caller wants base logits or model has heterogeneous sliding-window masks.
    do_early_stop = bool(
        stop_after_max_layer
        and (not capture_base_logits)
        and (not stack.has_heterogeneous_layer_types)
    )

    hidden_states_in: dict[int, torch.Tensor] = {}
    layer_extra_args: dict[int, tuple[Any, ...]] = {}
    layer_kwargs: dict[int, dict[str, Any]] = {}

    handles: list[Any] = []
    hook_end = (max_l + 1) if do_early_stop else num_layers

    def _make_pre_hook(l_idx: int) -> Callable[..., None]:
        def _pre_hook(module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            if len(args) > 0 and isinstance(args[0], torch.Tensor):
                h_in = args[0]
                extra = tuple(_detach_value(a) for a in args[1:])
            elif "hidden_states" in kwargs and isinstance(kwargs["hidden_states"], torch.Tensor):
                h_in = kwargs["hidden_states"]
                extra = tuple(_detach_value(a) for a in args)
            else:
                raise RuntimeError(
                    f"Layer {l_idx} did not receive tensor hidden_states in args[0] or kwargs['hidden_states']"
                )

            if l_idx in ckpt_set:
                hidden_states_in[l_idx] = h_in.detach().clone()
            layer_extra_args[l_idx] = extra
            layer_kwargs[l_idx] = _sanitize_layer_kwargs(kwargs)

            if do_early_stop and l_idx == max_l:
                raise _PrefixCaptureEarlyStop()

        return _pre_hook

    for l_idx in range(min_l, hook_end):
        handles.append(stack.layers[l_idx].register_forward_pre_hook(_make_pre_hook(l_idx), with_kwargs=True))

    call_kwargs: dict[str, Any] = dict(forward_kwargs or {})
    if attention_mask is not None:
        call_kwargs["attention_mask"] = attention_mask
    if position_ids is not None:
        call_kwargs["position_ids"] = position_ids
    # Request use_cache=False if model accepts it (standard HF CausalLM).
    if "use_cache" not in call_kwargs:
        call_kwargs["use_cache"] = False

    base_out = None
    try:
        with torch.no_grad():
            try:
                base_out = model(input_ids=input_ids, **call_kwargs)
            except TypeError as exc:
                # Only retry without use_cache when the TypeError specifically complains about use_cache.
                if "use_cache" in str(exc) and "use_cache" in call_kwargs:
                    call_kwargs.pop("use_cache", None)
                    base_out = model(input_ids, **call_kwargs)
                else:
                    raise
    except _PrefixCaptureEarlyStop:
        pass
    finally:
        for h in handles:
            h.remove()

    missing = [l for l in ckpt_list if l not in hidden_states_in]
    if missing:
        raise RuntimeError(f"Failed to capture prefix hidden states for layers: {missing}")

    ref_h = hidden_states_in[min_l]
    ref_kw = layer_kwargs.get(min_l, {})

    base_logits: torch.Tensor | None = None
    if capture_base_logits and base_out is not None:
        raw_logits = base_out.logits if hasattr(base_out, "logits") else base_out
        if isinstance(raw_logits, tuple):
            raw_logits = raw_logits[0]
        base_logits = _select_readout_tensor(
            raw_logits,
            logits_to_keep=logits_to_keep,
            readout_positions=readout_positions,
        ).detach().to(torch.float32)

    return PrefixForkCache(
        num_layers=num_layers,
        checkpoint_layers=tuple(ckpt_list),
        hidden_states_in=hidden_states_in,
        layer_extra_args=layer_extra_args,
        layer_kwargs=layer_kwargs,
        position_embeddings=ref_kw.get("position_embeddings", None),
        attention_mask=ref_kw.get("attention_mask", attention_mask),
        position_ids=ref_kw.get("position_ids", position_ids),
        batch_size=int(ref_h.shape[0]),
        seq_len=int(ref_h.shape[1]),
        base_logits=base_logits,
        metadata={
            "early_stopped": do_early_stop,
            "has_heterogeneous_layer_types": stack.has_heterogeneous_layer_types,
            "dtype": str(ref_h.dtype),
        },
    )


def _select_readout_tensor(
    tensor: torch.Tensor,
    logits_to_keep: int | None,
    readout_positions: torch.Tensor | Sequence[int] | int | None,
) -> torch.Tensor:
    """Slice a [B, T, D] tensor at readout_positions or last `logits_to_keep` positions."""
    if tensor.ndim != 3:
        raise ValueError(f"Expected 3D tensor [B, T, D], got shape {tuple(tensor.shape)}")
    bsz, seq_len, _ = tensor.shape

    if readout_positions is not None:
        if isinstance(readout_positions, int):
            pos = readout_positions if readout_positions >= 0 else seq_len + readout_positions
            if not (0 <= pos < seq_len):
                raise ValueError(f"readout_positions={readout_positions} out of range for T={seq_len}")
            return tensor[:, pos : pos + 1, :]
        pos_t = (
            readout_positions.to(device=tensor.device, dtype=torch.long)
            if isinstance(readout_positions, torch.Tensor)
            else torch.tensor(list(readout_positions), device=tensor.device, dtype=torch.long)
        )
        pos_t = torch.where(pos_t < 0, pos_t + seq_len, pos_t)
        if bool(((pos_t < 0) | (pos_t >= seq_len)).any().item()):
            raise ValueError(f"readout_positions out of range [0, {seq_len - 1}]")
        if pos_t.ndim == 1:
            if pos_t.shape[0] != bsz:
                raise ValueError(
                    f"1D readout_positions length ({pos_t.shape[0]}) must match batch size ({bsz})"
                )
            batch_idx = torch.arange(bsz, device=tensor.device, dtype=torch.long)
            return tensor[batch_idx, pos_t].unsqueeze(1)  # [B, 1, D]
        if pos_t.ndim == 2:
            if pos_t.shape[0] != bsz:
                raise ValueError(
                    f"2D readout_positions batch dim ({pos_t.shape[0]}) must match batch size ({bsz})"
                )
            batch_idx = torch.arange(bsz, device=tensor.device, dtype=torch.long).unsqueeze(1)
            return tensor[batch_idx, pos_t]  # [B, K, D]
        raise ValueError(f"readout_positions must be int, 1D [B], or 2D [B, K]; got ndim={pos_t.ndim}")

    if logits_to_keep is not None:
        k = int(logits_to_keep)
        if k <= 0 or k > seq_len:
            raise ValueError(f"logits_to_keep must be in [1, {seq_len}], got {k}")
        return tensor[:, -k:, :]

    return tensor


def _apply_lm_head(
    stack: DecoderStack,
    hidden_selected: torch.Tensor,
    cast_logits_fp32: bool = True,
) -> torch.Tensor:
    h = stack.final_norm(hidden_selected) if stack.final_norm is not None else hidden_selected
    logits = stack.lm_head(h)
    if stack.final_logit_softcapping is not None and stack.final_logit_softcapping > 0.0:
        # Apply softcapping in native logits.dtype (matching HF Gemma-2's exact forward path)
        # before optional cast to fp32.
        cap = stack.final_logit_softcapping
        logits = logits / cap
        logits = torch.tanh(logits)
        logits = logits * cap
    return logits.float() if cast_logits_fp32 else logits


def patch_hidden_at_positions(
    hidden: torch.Tensor,
    positions: int | Sequence[int] | torch.Tensor,
    values: torch.Tensor,
) -> torch.Tensor:
    """Strictly patch hidden [B, T, d] at absolute prefill positions with KV-cache guard.

    Guards:
      1. Refuses to patch on KV-cache decode steps (seq_len <= 1).
      2. Enforces strict non-negative absolute bounds `0 <= p < hidden.shape[1]` for every p.
    """
    if hidden.ndim != 3:
        raise ValueError(f"Expected 3D hidden tensor [B, T, d], got shape {tuple(hidden.shape)}")
    bsz, seq_len, d = hidden.shape
    if seq_len <= 1:
        raise ValueError(
            f"KV-cache guard triggered: refusing to patch hidden state with seq_len={seq_len} <= 1 "
            "(decode step); patches must run strictly on prompt prefill passes"
        )

    if isinstance(positions, int):
        pos_list = [int(positions)] * bsz
    elif isinstance(positions, torch.Tensor):
        if positions.ndim != 1 or positions.shape[0] != bsz:
            raise ValueError(f"positions tensor must have shape [{bsz}], got {tuple(positions.shape)}")
        pos_list = [int(p) for p in positions.detach().cpu().tolist()]
    else:
        pos_list = [int(p) for p in positions]
        if len(pos_list) != bsz:
            raise ValueError(f"positions length ({len(pos_list)}) must match batch size ({bsz})")

    for b_idx, p in enumerate(pos_list):
        if p < 0 or not (seq_len > p):
            raise AssertionError(
                f"Prefill position guard failed for batch item {b_idx}: require 0 <= p < seq_len, "
                f"got p={p} with hidden.shape[1]={seq_len}"
            )

    vals = values.to(device=hidden.device, dtype=hidden.dtype)
    if vals.ndim == 1:
        if vals.shape[0] != d:
            raise ValueError(f"values dim ({vals.shape[0]}) != hidden dim ({d})")
        vals = vals.unsqueeze(0).expand(bsz, d)
    elif vals.ndim == 2:
        if vals.shape != (bsz, d):
            raise ValueError(f"values shape {tuple(vals.shape)} != expected ({bsz}, {d})")
    else:
        raise ValueError(f"values must be 1D [d] or 2D [B, d], got shape {tuple(vals.shape)}")

    out = hidden.clone()
    batch_idx = torch.arange(bsz, device=hidden.device, dtype=torch.long)
    pos_t = torch.tensor(pos_list, device=hidden.device, dtype=torch.long)
    out[batch_idx, pos_t, :] = vals
    return out


def make_prefill_patch_hook(
    positions: int | Sequence[int] | torch.Tensor,
    values: torch.Tensor,
    *,
    skip_decode_steps: bool = True,
) -> Callable[..., Any]:
    """Create a KV-cache-safe forward_pre_hook that patches strictly on prompt prefill passes.

    On autoregressive decode steps where `hidden.shape[1] == 1`:
      - If skip_decode_steps=True (default): leaves decode-step hidden states untouched.
      - If skip_decode_steps=False: raises ValueError via patch_hidden_at_positions.
    """

    def _pre_hook(module: nn.Module, args: tuple[Any, ...]) -> tuple[Any, ...] | None:
        if not args or not isinstance(args[0], torch.Tensor):
            raise RuntimeError("Prefill patch hook expected hidden_states tensor as args[0]")
        h = args[0]
        if skip_decode_steps and h.ndim == 3 and h.shape[1] == 1:
            return None
        patched = patch_hidden_at_positions(h, positions, values)
        return (patched, *args[1:])

    return _pre_hook


def run_from_layer(
    model: nn.Module,
    cache: PrefixForkCache,
    start_layer: int,
    *,
    hidden_override: torch.Tensor | None = None,
    input_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    patch_positions: int | Sequence[int] | torch.Tensor | None = None,
    patch_values: torch.Tensor | None = None,
    layer_hooks: Sequence[tuple[nn.Module, Callable[..., Any], str]] | None = None,
    logits_to_keep: int | None = 1,
    readout_positions: torch.Tensor | Sequence[int] | int | None = None,
    enable_grad: bool = False,
    cast_logits_fp32: bool = True,
    return_final_hidden: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Replay layers[start_layer:] + final_norm + lm_head from cached prefix state.

    Args:
        model: HF CausalLM or synthetic decoder stack.
        cache: PrefixForkCache produced by capture_prefix_inputs().
        start_layer: Layer index l in cache.checkpoint_layers to fork from.
        hidden_override: Optional replacement tensor [B, T, d] entering layers[start_layer].
        input_fn: Optional callable h -> h_mod applied to the cached hidden state entering
            layers[start_layer] (ignored if hidden_override is provided).
        patch_positions: Optional absolute prefill token position(s) (with KV-cache seq_len > 1
            and `hidden.shape[1] > p` guard) patched with `patch_values` before layers[start_layer].
        patch_values: Tensor [d] or [B, d] to write at `patch_positions`.
        layer_hooks: Optional sequence of (module, hook_fn, hook_type) tuples where
            hook_type is "forward", "forward_pre", "forward_with_kwargs", or
            "forward_pre_with_kwargs". Installed cleanly for this fork only and always removed.
        logits_to_keep: Trailing tokens to pass through final_norm + lm_head (default 1).
            Ignored when readout_positions is provided; set None to decode all T tokens.
        readout_positions: Explicit token position(s) (int, [B], or [B, K]) for lm_head readout.
        enable_grad: If False (default), runs under torch.no_grad(). If True, preserves autograd
            graph through layers[start_layer:] + final_norm + lm_head (for J-lens gradients).
        cast_logits_fp32: Cast output logits to fp32 (default True).
        return_final_hidden: If True, returns (logits, pre_norm_selected_hidden).

    Returns:
        Logits tensor of shape [B, K, V] (with K=1 by default for logits_to_keep=1),
        or (logits, selected_hidden) if return_final_hidden=True.
    """
    if start_layer not in cache.hidden_states_in:
        raise ValueError(
            f"start_layer={start_layer} not in cached checkpoint_layers={cache.checkpoint_layers}"
        )
    if (patch_positions is None) != (patch_values is None):
        raise ValueError("patch_positions and patch_values must either both be provided or both be None")

    stack = resolve_decoder_stack(model)
    if len(stack.layers) != cache.num_layers:
        raise ValueError(
            f"Model has {len(stack.layers)} layers, but cache was built for {cache.num_layers} layers"
        )

    h_cached = cache.hidden_states_in[start_layer]
    expected_dtype = h_cached.dtype

    # Guard F5: reject any hook targeting a layer (or submodule of a layer) < start_layer,
    # since run_from_layer bypasses layers[0..start_layer-1] and such hooks would silently never fire.
    if layer_hooks is not None and start_layer > 0:
        bypassed_modules: dict[int, int] = {}
        for early_idx in range(start_layer):
            for submod in stack.layers[early_idx].modules():
                bypassed_modules[id(submod)] = early_idx
        for mod, _fn, _kind in layer_hooks:
            if id(mod) in bypassed_modules:
                raise ValueError(
                    f"layer_hooks targets module inside bypassed layer {bypassed_modules[id(mod)]} "
                    f"< start_layer={start_layer}; hook would silently never fire"
                )

    handles: list[Any] = []
    ctx = torch.enable_grad() if enable_grad else torch.no_grad()
    try:
        # Guard F4: register all hooks inside try so any failure cleans up already-registered handles.
        if layer_hooks is not None:
            for mod, fn, kind in layer_hooks:
                if kind == "forward":
                    handles.append(mod.register_forward_hook(fn))
                elif kind == "forward_pre":
                    handles.append(mod.register_forward_pre_hook(fn))
                elif kind == "forward_with_kwargs":
                    handles.append(mod.register_forward_hook(fn, with_kwargs=True))
                elif kind == "forward_pre_with_kwargs":
                    handles.append(mod.register_forward_pre_hook(fn, with_kwargs=True))
                else:
                    raise ValueError(
                        f"Unknown hook_type '{kind}'; expected 'forward', 'forward_pre', "
                        "'forward_with_kwargs', or 'forward_pre_with_kwargs'"
                    )

        with ctx:
            if hidden_override is not None:
                h = hidden_override
            elif input_fn is not None:
                h = input_fn(h_cached)
            else:
                h = h_cached

            if patch_positions is not None and patch_values is not None:
                h = patch_hidden_at_positions(h, patch_positions, patch_values)

            if h.dtype != expected_dtype:
                h = h.to(dtype=expected_dtype)

            for l_idx in range(start_layer, cache.num_layers):
                extra_args, kw = cache.get_layer_kwargs(l_idx)
                out = stack.layers[l_idx](h, *extra_args, **kw)
                h = out[0] if isinstance(out, tuple) else out

            h_selected = _select_readout_tensor(
                h,
                logits_to_keep=logits_to_keep,
                readout_positions=readout_positions,
            )
            logits = _apply_lm_head(stack, h_selected, cast_logits_fp32=cast_logits_fp32)
    finally:
        for handle in handles:
            handle.remove()

    if return_final_hidden:
        return logits, h_selected
    return logits
