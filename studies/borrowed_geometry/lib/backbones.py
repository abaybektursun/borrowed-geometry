"""Model-agnostic frozen LLM slices and fair RoPE transformer baselines.

Fixes every structural confound identified in the archived codebase and Gate-2 audit:
  1. ``FrozenHFSlice.from_hf_model`` deep-copies sliced layers & ``rotary_emb`` so
     ``row_shuffle``, dtype casts, and device moves never mutate the caller's ``hf_model``.
  2. Keeps ``rotary_emb`` buffers in fp32 (only casts ``self.layers`` to ``compute_dtype``),
     forces ``eval()`` mode on frozen backbones, caches ``layer.forward`` signatures once
     in ``__init__``, handles per-layer sliding-window masks (Qwen3/Gemma2/Gemma4), and
     fails loud on unsupported KV-shared / PLE Gemma-4 slice boundaries.
  3. ``RoPETransformer`` includes real RoPE (configurable ``rope_base`` + optional
     ``position_ids`` for Ruoss-style randomized positions), standard ``1/sqrt(d_k)``
     SDPA, pre-RMSNorm, and SwiGLU — serving as both ``MT-RoPE`` and ``FRT-RoPE``.
"""
from __future__ import annotations

import copy
import hashlib
import inspect
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


# ---------------------------------------------------------------------------
# Optional input distribution calibration (opt-in ablation only)
# ---------------------------------------------------------------------------

class InputStatsMatcher(nn.Module):
    """Maps linear-encoded vectors onto a slice's native channel statistics."""

    def __init__(self, mean_ref: Tensor, std_ref: Tensor, learnable_affine: bool = True):
        super().__init__()
        if mean_ref.ndim != 1 or std_ref.shape != mean_ref.shape:
            raise ValueError(f"Expected matching 1D stats, got {mean_ref.shape}, {std_ref.shape}")
        self.register_buffer("mean_ref", mean_ref.detach().clone().float())
        self.register_buffer("std_ref", std_ref.detach().clone().float())
        if learnable_affine:
            self.gamma = nn.Parameter(torch.ones_like(self.mean_ref))
            self.beta = nn.Parameter(torch.zeros_like(self.mean_ref))
        else:
            self.register_parameter("gamma", None)
            self.register_parameter("beta", None)

    def forward(self, x: Tensor) -> Tensor:
        x_fp32 = x.float()
        var = x_fp32.var(dim=-1, keepdim=True, correction=0)
        x_norm = (x_fp32 - x_fp32.mean(dim=-1, keepdim=True)) * torch.rsqrt(var + 1e-6)
        out = x_norm * self.std_ref + self.mean_ref
        if self.gamma is not None:
            out = out * self.gamma + self.beta
        return out


class _StopCalibration(Exception):
    pass


@torch.no_grad()
def calibrate_layer_stats(
    hf_model: nn.Module,
    input_ids_list: Sequence[Tensor],
    layer_idx: int,
    device: torch.device | str | None = None,
    skip_bos: bool = True,
) -> tuple[Tensor, Tensor]:
    """Capture exact (mean, std) of hidden states ENTERING ``layer_idx`` on real text.

    Early-stops right at ``layer_idx`` (never computing later layers or huge vocab
    logits) and skips position 0 by default to avoid BOS attention-sink outliers.
    """
    layers = _get_decoder_layers(hf_model)
    captured: list[Tensor] = []

    def _pre_hook(_mod, args, kwargs):
        t = args[0] if args else kwargs["hidden_states"]
        if skip_bos and t.ndim == 3 and t.shape[1] > 1:
            t = t[:, 1:, :]
        captured.append(t.detach().float().reshape(-1, t.shape[-1]).cpu())
        raise _StopCalibration()

    handle = layers[layer_idx].register_forward_pre_hook(_pre_hook, with_kwargs=True)
    was_training = hf_model.training
    hf_model.eval()

    if device is None or hasattr(hf_model, "hf_device_map"):
        embed_dev = hf_model.get_input_embeddings().weight.device
    else:
        embed_dev = torch.device(device)

    try:
        for ids in input_ids_list:
            ids_dev = ids.to(embed_dev)
            if ids_dev.ndim == 1:
                ids_dev = ids_dev.unsqueeze(0)
            try:
                hf_model(input_ids=ids_dev, use_cache=False)
            except _StopCalibration:
                pass
    finally:
        handle.remove()
        if was_training:
            hf_model.train()

    if not captured:
        raise RuntimeError(f"No activations captured at layer {layer_idx}")
    all_h = torch.cat(captured, dim=0)
    return all_h.mean(dim=0), all_h.std(dim=0, correction=0).clamp_min(1e-5)


# ---------------------------------------------------------------------------
# Model-agnostic frozen HF decoder slice
# ---------------------------------------------------------------------------

def _get_base_backbone(hf_model: nn.Module) -> nn.Module:
    if hasattr(hf_model, "model") and hasattr(hf_model.model, "layers"):
        return hf_model.model
    if hasattr(hf_model, "model") and hasattr(hf_model.model, "language_model"):
        return hf_model.model.language_model
    if hasattr(hf_model, "language_model") and hasattr(hf_model.language_model, "layers"):
        return hf_model.language_model
    if hasattr(hf_model, "layers"):
        return hf_model
    raise ValueError(f"Unsupported HF model structure: {type(hf_model).__name__}")


def _get_decoder_layers(hf_model: nn.Module) -> nn.ModuleList:
    return _get_base_backbone(hf_model).layers


def _build_4d_causal_mask(
    batch_size: int,
    seq_len: int,
    dtype: torch.dtype,
    device: torch.device,
    sliding_window: int | None = None,
) -> Tensor:
    q_idx = torch.arange(seq_len, device=device).unsqueeze(1)
    k_idx = torch.arange(seq_len, device=device).unsqueeze(0)
    blocked = k_idx > q_idx
    if sliding_window is not None:
        blocked = blocked | ((q_idx - k_idx) >= sliding_window)
    mask = torch.zeros(1, 1, seq_len, seq_len, device=device, dtype=dtype)
    mask.masked_fill_(blocked.unsqueeze(0).unsqueeze(0), torch.finfo(dtype).min)
    return mask.expand(batch_size, 1, seq_len, seq_len)


class FrozenHFSlice(nn.Module):
    """Contiguous frozen slice ``[start, end]`` (inclusive) of any HF causal LM.

    Operates directly on ``[B, T, H]`` float32 sequences, casts internally to
    ``compute_dtype`` (layers only; ``rotary_emb`` stays fp32), runs the native
    decoder layers with native RoPE and causal/sliding-window masks, and returns fp32.
    """

    def __init__(
        self,
        layers: nn.ModuleList,
        rotary_emb: nn.Module | None,
        hidden_dim: int,
        layer_indices: list[int],
        layer_types: list[str | None],
        sliding_window: int | None = None,
        attn_impl: str | None = None,
        compute_dtype: torch.dtype = torch.float32,
        mode: str = "pretrained",
        shuffle_seed: int = 7,
    ):
        super().__init__()
        self.layers = layers
        self.rotary_emb = rotary_emb
        self.hidden_dim = hidden_dim
        self.layer_indices = list(layer_indices)
        self.layer_types = list(layer_types)
        self.sliding_window = sliding_window
        self.attn_impl = attn_impl
        self.compute_dtype = compute_dtype
        self.mode = mode
        self.shuffle_seed = shuffle_seed
        self.layer_perm: list[int] | None = None

        if mode == "row_shuffle":
            self._apply_row_shuffle(shuffle_seed)
        elif mode == "layer_shuffle":
            self._apply_layer_shuffle(shuffle_seed)
        elif mode == "layer_reverse":
            self._apply_layer_reverse()
        elif mode != "pretrained":
            raise ValueError(f"Unknown FrozenHFSlice mode: {mode!r}")

        self._validate_gemma4_constraints()

        # Cast ONLY decoder layers to compute_dtype; keep rotary_emb inv_freq in fp32!
        self.layers.to(dtype=compute_dtype)
        for p in self.parameters():
            p.requires_grad_(False)
        super().train(False)

        # Cache forward signatures once (zero reflection overhead in training loop).
        self._rotary_has_layer_type = (
            self.rotary_emb is not None
            and "layer_type" in inspect.signature(self.rotary_emb.forward).parameters
        )
        self._layer_param_sets = [
            frozenset(inspect.signature(layer.forward).parameters.keys())
            for layer in self.layers
        ]

    def train(self, mode: bool = True) -> "FrozenHFSlice":
        # Frozen pretrained layers must stay in eval mode (no attention_dropout!).
        return super().train(False)

    def _validate_gemma4_constraints(self) -> None:
        seen_kv_sources: set[str | None] = set()
        for idx, (layer, lt) in enumerate(zip(self.layers, self.layer_types)):
            if getattr(layer, "hidden_size_per_layer_input", 0) > 0:
                raise ValueError(
                    f"Layer {self.layer_indices[idx]} requires per_layer_input "
                    "(Gemma-4 PLE); not supported in standalone FrozenHFSlice."
                )
            attn = getattr(layer, "self_attn", None)
            if attn is not None:
                if getattr(attn, "store_full_length_kv", False):
                    seen_kv_sources.add(lt)
                if getattr(attn, "is_kv_shared_layer", False) and lt not in seen_kv_sources:
                    raise ValueError(
                        f"Layer {self.layer_indices[idx]} (type={lt}) is a KV-shared layer "
                        "without a preceding store_full_length_kv source in this slice."
                    )

    @classmethod
    def from_hf_model(
        cls,
        hf_model: nn.Module,
        start: int,
        end: int,
        compute_dtype: torch.dtype = torch.bfloat16,
        mode: str = "pretrained",
        shuffle_seed: int = 7,
    ) -> "FrozenHFSlice":
        base = _get_base_backbone(hf_model)
        all_layers = base.layers
        if not (0 <= start <= end < len(all_layers)):
            raise ValueError(f"Invalid slice [{start}, {end}] for {len(all_layers)} layers")

        cfg = getattr(base, "config", getattr(hf_model, "config", None))
        hidden_dim = int(cfg.hidden_size)
        raw_types = getattr(cfg, "layer_types", None)
        indices = list(range(start, end + 1))
        layer_types = [raw_types[i] if raw_types is not None else None for i in indices]
        sliding_window = getattr(cfg, "sliding_window", None)
        if sliding_window is not None and not getattr(cfg, "use_sliding_window", True):
            # Models like Qwen2/3 can have sliding_window set while use_sliding_window=False
            # unless layer_types explicitly contains "sliding_attention".
            if "sliding_attention" not in layer_types:
                sliding_window = None
        attn_impl = getattr(cfg, "_attn_implementation", None)

        # Deep-copy layers & rotary_emb so mode="row_shuffle" and dtype/device moves
        # never mutate the caller's live hf_model.
        sliced = nn.ModuleList([copy.deepcopy(all_layers[i]) for i in indices])
        rotary_src = getattr(base, "rotary_emb", None)
        rotary_emb = copy.deepcopy(rotary_src) if rotary_src is not None else None
        return cls(
            layers=sliced,
            rotary_emb=rotary_emb,
            hidden_dim=hidden_dim,
            layer_indices=indices,
            layer_types=layer_types,
            sliding_window=sliding_window,
            attn_impl=attn_impl,
            compute_dtype=compute_dtype,
            mode=mode,
            shuffle_seed=shuffle_seed,
        )

    def _apply_row_shuffle(self, seed: int) -> None:
        """Permute output rows of every Linear inside the slice (preserves norms & RoPE)."""
        with torch.no_grad():
            for qname, mod in self.layers.named_modules():
                if not isinstance(mod, nn.Linear):
                    continue
                digest = hashlib.sha256(f"{seed}::{qname}".encode()).digest()
                mod_seed = int.from_bytes(digest[:8], "little", signed=False) % (2**63 - 1)
                gen = torch.Generator(device="cpu").manual_seed(mod_seed)
                perm = torch.randperm(mod.weight.shape[0], generator=gen).to(mod.weight.device)
                mod.weight.data = mod.weight.data[perm].contiguous()
                if mod.bias is not None:
                    mod.bias.data = mod.bias.data[perm].contiguous()

    def _apply_layer_shuffle(self, seed: int) -> None:
        """Permute depth order of intact pretrained layers (non-identity if len >= 2)."""
        n = len(self.layers)
        if n < 2:
            self.layer_perm = [0]
            return
        perm = list(range(n))
        for attempt in range(32):
            gen = torch.Generator(device="cpu").manual_seed(seed + attempt * 101)
            cand = torch.randperm(n, generator=gen).tolist()
            if cand != perm:
                perm = cand
                break
        if perm == list(range(n)):
            perm = list(reversed(perm))
        self.layers = nn.ModuleList([self.layers[i] for i in perm])
        self.layer_indices = [self.layer_indices[i] for i in perm]
        self.layer_types = [self.layer_types[i] for i in perm]
        self.layer_perm = perm

    def _apply_layer_reverse(self) -> None:
        """Reverse depth order of intact pretrained layers (perm = [n-1, ..., 0], LIS = 1)."""
        n = len(self.layers)
        perm = list(reversed(range(n)))
        self.layers = nn.ModuleList([self.layers[i] for i in perm])
        self.layer_indices = [self.layer_indices[i] for i in perm]
        self.layer_types = [self.layer_types[i] for i in perm]
        self.layer_perm = perm

    def forward(self, x: Tensor, position_ids: Tensor | None = None) -> Tensor:
        B, T, H = x.shape
        if H != self.hidden_dim:
            raise ValueError(f"Expected hidden_dim={self.hidden_dim}, got {H}")
        h = x.to(dtype=self.compute_dtype)
        device = h.device

        if position_ids is None:
            position_ids = torch.arange(T, device=device).unsqueeze(0).expand(B, -1)
        else:
            position_ids = position_ids.to(device=device)
        cache_position = torch.arange(T, device=device)

        # Build masks lazily per layer_type (respecting sliding_window & sdpa fast-path).
        mask_cache: dict[str | None, Tensor | None] = {}
        use_none_for_full = self.attn_impl in ("sdpa", "flash_attention_2")
        for lt in set(self.layer_types):
            if lt in ("sliding_attention", None) and self.sliding_window is not None and T > self.sliding_window:
                mask_cache[lt] = _build_4d_causal_mask(
                    B, T, h.dtype, device, sliding_window=self.sliding_window
                )
            elif use_none_for_full:
                mask_cache[lt] = None
            else:
                mask_cache[lt] = _build_4d_causal_mask(B, T, h.dtype, device, sliding_window=None)

        pos_cache: dict[str | None, tuple[Tensor, Tensor]] = {}
        if self.rotary_emb is not None:
            for lt in set(self.layer_types):
                if self._rotary_has_layer_type and lt is not None:
                    pos_cache[lt] = self.rotary_emb(h, position_ids, layer_type=lt)
                else:
                    pos_cache[lt] = self.rotary_emb(h, position_ids)

        shared_kv_states: dict = {}
        for layer, lt, pset in zip(self.layers, self.layer_types, self._layer_param_sets):
            kwargs: dict = {
                "attention_mask": mask_cache[lt],
                "position_ids": position_ids,
            }
            if "past_key_values" in pset:
                kwargs["past_key_values"] = None
            elif "past_key_value" in pset:
                kwargs["past_key_value"] = None
            if "use_cache" in pset:
                kwargs["use_cache"] = False
            if "cache_position" in pset:
                kwargs["cache_position"] = cache_position
            if "position_embeddings" in pset and self.rotary_emb is not None:
                kwargs["position_embeddings"] = pos_cache[lt]
            if "shared_kv_states" in pset:
                kwargs["shared_kv_states"] = shared_kv_states

            out = layer(h, **kwargs)
            h = out[0] if isinstance(out, tuple) else out

        return h.float()


# ---------------------------------------------------------------------------
# Fair RoPE + SwiGLU + RMSNorm Transformer baseline (MT-RoPE & FRT-RoPE)
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        xf = x.float()
        inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * inv_rms).to(x.dtype) * self.weight


def _build_rope_from_positions(
    position_ids: Tensor,
    head_dim: int,
    base: float,
) -> tuple[Tensor, Tensor]:
    """Compute [B, 1, T, head_dim] fp32 (cos, sin) for arbitrary position_ids [B, T]."""
    device = position_ids.device
    inv_freq = 1.0 / (
        base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim)
    )
    freqs = position_ids.float().unsqueeze(-1) * inv_freq[None, None, :]  # [B, T, head_dim/2]
    emb = torch.cat([freqs, freqs], dim=-1)  # [B, T, head_dim]
    return emb.cos().unsqueeze(1), emb.sin().unsqueeze(1)


def _apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    rotated = torch.cat([-x2, x1], dim=-1)
    return (x.float() * cos + rotated.float() * sin).to(x.dtype)


class _RoPESwiGLUBlock(nn.Module):
    def __init__(self, hidden_dim: int, n_heads: int, intermediate_dim: int):
        super().__init__()
        if hidden_dim % n_heads != 0:
            raise ValueError(f"hidden_dim {hidden_dim} not divisible by n_heads {n_heads}")
        head_dim = hidden_dim // n_heads
        if head_dim % 2 != 0:
            raise ValueError(f"RoPE requires even head_dim, got {head_dim}")
        self.n_heads = n_heads
        self.head_dim = head_dim

        self.norm1 = RMSNorm(hidden_dim)
        self.q_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.o_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)

        self.norm2 = RMSNorm(hidden_dim)
        self.gate_proj = nn.Linear(hidden_dim, intermediate_dim, bias=False)
        self.up_proj = nn.Linear(hidden_dim, intermediate_dim, bias=False)
        self.down_proj = nn.Linear(intermediate_dim, hidden_dim, bias=False)

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        B, T, H = x.shape
        h = self.norm1(x)
        q = self.q_proj(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, H)
        x = x + self.o_proj(attn_out)

        h2 = self.norm2(x)
        x = x + self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
        return x


class RoPETransformer(nn.Module):
    """Pre-RMSNorm + SwiGLU + RoPE causal transformer.

    Use ``freeze=False`` for ``MT-RoPE`` (matched-capacity trainable baseline)
    and ``freeze=True`` for ``FRT-RoPE`` (frozen random architecture control).
    Supports custom ``position_ids`` for Ruoss-style randomized-position training.
    """

    def __init__(
        self,
        hidden_dim: int,
        num_layers: int,
        n_heads: int,
        intermediate_dim: int,
        rope_base: float = 500_000.0,
        init_std: float = 0.02,
        init_seed: int = 42,
        freeze: bool = False,
        compute_dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        if num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}")
        if init_std <= 0:
            raise ValueError(f"init_std must be > 0, got {init_std}")
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.head_dim = hidden_dim // n_heads
        self.rope_base = rope_base
        self.freeze = freeze
        self.compute_dtype = compute_dtype if freeze else torch.float32

        self.layers = nn.ModuleList(
            [_RoPESwiGLUBlock(hidden_dim, n_heads, intermediate_dim) for _ in range(num_layers)]
        )
        self._init_weights(init_std=init_std, init_seed=init_seed)

        if freeze:
            self.layers.to(dtype=self.compute_dtype)
            for p in self.parameters():
                p.requires_grad_(False)
            super().train(False)

    def train(self, mode: bool = True) -> "RoPETransformer":
        return super().train(False if self.freeze else mode)

    def _init_weights(self, init_std: float, init_seed: int) -> None:
        gen = torch.Generator(device="cpu").manual_seed(init_seed)
        resid_scale = (2 * self.num_layers) ** -0.5
        with torch.no_grad():
            for blk in self.layers:
                for name, mod in blk.named_modules():
                    if isinstance(mod, nn.Linear):
                        w = torch.empty_like(mod.weight, device="cpu").normal_(0.0, init_std, generator=gen)
                        if name in ("o_proj", "down_proj"):
                            w.mul_(resid_scale)
                        mod.weight.copy_(w)
                    elif isinstance(mod, RMSNorm):
                        mod.weight.fill_(1.0)

    def forward(self, x: Tensor, position_ids: Tensor | None = None) -> Tensor:
        B, T, H = x.shape
        if H != self.hidden_dim:
            raise ValueError(f"Expected hidden_dim={self.hidden_dim}, got {H}")
        h = x.to(dtype=self.compute_dtype) if self.freeze else x.float()
        if position_ids is None:
            position_ids = torch.arange(T, device=h.device).unsqueeze(0).expand(B, -1)
        else:
            position_ids = position_ids.to(device=h.device)
        cos, sin = _build_rope_from_positions(position_ids, self.head_dim, self.rope_base)
        for blk in self.layers:
            h = blk(h, cos, sin)
        return h.float()
