"""Backbone variants. Batched: forward(x: [B, T, H]) -> [B, T, H].

The previous stepwise-forward interface required T Gemma calls per training
step and was kernel-launch-bound (see WORK_LOG.md 2026-04-13 Stage 0). Now
backbones consume the whole T-sequence at once, so frozen Gemma runs as one
big forward (~1 call per train step instead of 40).

- ``LSTMBackbone``: wraps ``nn.LSTM`` (not LSTMCell).
- ``GemmaSlice``: ``Gemma4TextDecoderLayer`` × (end-start+1), loaded shard-
  selectively from the local 31B checkpoint, frozen, bf16. Uses no KV cache
  in this path — we always process the full sequence in one forward.
- ``InputStatsMatcher``: re-stamps inputs to match a reference layer-24 text
  activation distribution (avoids OOD collapse in frozen attention).
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn
from torch import Tensor


class InputStatsMatcher(nn.Module):
    """Re-stamps input distribution onto a reference (Gemma text-activation)
    manifold so frozen attention doesn't see out-of-distribution inputs.

    per-sample LayerNorm → scale by ref std → shift by ref mean → learned affine.
    ``mean_ref`` / ``std_ref`` are registered as buffers so they follow .to()
    but are not optimised. γ=1, β=0 init.
    """

    def __init__(self, mean_ref: Tensor, std_ref: Tensor):
        super().__init__()
        assert mean_ref.shape == std_ref.shape and mean_ref.ndim == 1
        dim = mean_ref.shape[0]
        self.dim = dim
        self.register_buffer("mean_ref", mean_ref.clone().float())
        self.register_buffer("std_ref", std_ref.clone().float())
        self.gamma_stat = nn.Parameter(torch.ones(dim))
        self.beta_stat = nn.Parameter(torch.zeros(dim))

    def forward(self, x: Tensor) -> Tensor:
        # x: [..., dim]. Works for [B, dim] or [B, T, dim].
        x_norm = (x - x.mean(dim=-1, keepdim=True)) / (
            x.std(dim=-1, keepdim=True) + 1e-6
        )
        x_ref = x_norm * self.std_ref + self.mean_ref
        return self.gamma_stat * x_ref + self.beta_stat


class LSTMBackbone(nn.Module):
    """Single-layer ``nn.LSTM``. A0 baseline."""

    def __init__(self, hidden_dim: int = 256):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.lstm = nn.LSTM(
            input_size=hidden_dim, hidden_size=hidden_dim, batch_first=True
        )

    def forward(self, x: Tensor) -> Tensor:
        # x: [B, T, hidden_dim]
        out, _ = self.lstm(x)
        return out


class ESNBackbone(nn.Module):
    """Echo State Network with fixed random reservoir.

    Standard reservoir computing baseline. Reservoir matrix W_res has
    controlled spectral radius. Input matrix W_in is random. Both frozen.
    Processes sequence step-by-step: h(t) = tanh(W_in @ x(t) + W_res @ h(t-1)).
    """

    def __init__(
        self,
        hidden_dim: int = 5376,
        spectral_radius: float = 0.95,
        input_scale: float = 0.1,
        sparsity: float = 0.95,
        seed: int = 42,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim

        gen = torch.Generator().manual_seed(seed)

        # Sparse random reservoir matrix
        W = torch.randn(hidden_dim, hidden_dim, generator=gen)
        # Apply sparsity mask
        mask = torch.rand(hidden_dim, hidden_dim, generator=gen) > sparsity
        W = W * mask.float()

        # Scale to desired spectral radius via power iteration
        v = torch.randn(hidden_dim, generator=gen)
        v = v / v.norm()
        for _ in range(200):
            v = W @ v
            v = v / v.norm().clamp_min(1e-10)
        sr = (W @ v).norm().item()
        if sr > 1e-10:
            W = W * (spectral_radius / sr)

        self.register_buffer("W_res", W)

        # Random input projection (frozen)
        W_in = torch.randn(hidden_dim, hidden_dim, generator=gen) * input_scale
        self.register_buffer("W_in", W_in)

    def forward(self, x: Tensor) -> Tensor:
        B, T, H = x.shape
        h = torch.zeros(B, H, device=x.device, dtype=x.dtype)
        outputs = []
        for t in range(T):
            h = torch.tanh(x[:, t] @ self.W_in.T + h @ self.W_res.T)
            outputs.append(h)
        return torch.stack(outputs, dim=1)


class IdentityBackbone(nn.Module):
    """A1 control: (optional) pre-LayerNorm + identity.

    With ``use_layernorm=True`` (default), a fp32 LayerNorm wraps the identity
    pass-through. This acts as the A1 stability replacement for the internal
    RMSNorms that Gemma provides to A5 — without it the stats-matched inputs
    drive the unnormalised FiLMAdapter/NTM heads into gradient blow-up (A1 v1
    NaN'd at step 6200 with use_layernorm=False).

    The LN adds ~10k trainable params (γ, β of length hidden_dim); A1 remains
    within rounding of A5's trainable count.
    """

    def __init__(self, hidden_dim: int, use_layernorm: bool = True):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.ln = nn.LayerNorm(hidden_dim) if use_layernorm else None

    def forward(self, x: Tensor) -> Tensor:
        if self.ln is not None:
            return self.ln(x)
        return x


# ---------------------------------------------------------------------------
# Small random-init transformer backbones for capacity-vs-pretraining
# ablations. Two variants:
#   MiniTransformerBackbone    — random init, trainable
#   FrozenRandomTransformer    — random init (GPT-style), frozen after init
# Both use torch.nn.TransformerEncoder with causal attention, which in
# PyTorch's scaled_dot_product_attention uses the standard 1/sqrt(d_k)
# softmax scaling. That avoids the Gemma4-style scaling=1.0 degeneration
# that collapses random-init attention to near-one-hot (see
# memory/gemma4_attention_no_scaling.md).


def _causal_mask(T: int, device: torch.device) -> Tensor:
    """Upper-triangular boolean mask for causal attention in ``nn.TransformerEncoder``."""
    return torch.triu(torch.ones(T, T, device=device, dtype=torch.bool), diagonal=1)


class MiniTransformerBackbone(nn.Module):
    """Trainable small random-init transformer encoder with causal attention.

    Purpose: matched-capacity "random-init, fully trainable" baseline against
    frozen pretrained-LLM backbones (e.g. :class:`GemmaSlice`). Distinguishes
    "pretraining helps" from "more trainable capacity helps".

    Architecture: ``num_layers`` stacked :class:`torch.nn.TransformerEncoderLayer`
    with ``norm_first=True`` (pre-LN), GELU activation, zero dropout, causal
    mask at forward time. Relies on PyTorch's default init (Xavier uniform for
    linear weights, zero biases, LN γ=1 β=0). All parameters are trainable.

    Args:
        hidden_dim: Model width (``d_model``). Must be divisible by ``nhead``.
        num_layers: Number of stacked encoder layers.
        nhead: Number of attention heads per layer.
        dim_feedforward: Inner width of each layer's FFN.

    Shape:
        forward input:  ``[B, T, hidden_dim]``
        forward output: ``[B, T, hidden_dim]``
    """

    def __init__(
        self,
        hidden_dim: int = 512,
        num_layers: int = 2,
        nhead: int = 8,
        dim_feedforward: int = 2048,
    ):
        super().__init__()
        assert hidden_dim % nhead == 0, (
            f"hidden_dim {hidden_dim} must be divisible by nhead {nhead}"
        )
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        # enable_nested_tensor=False silences a torch warning about norm_first
        # incompatibility with nested-tensor fast-path; irrelevant here since
        # all inputs are dense.
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=num_layers, enable_nested_tensor=False
        )

    def forward(self, x: Tensor) -> Tensor:
        assert x.shape[-1] == self.hidden_dim, (
            f"input hidden {x.shape[-1]} != backbone hidden {self.hidden_dim}"
        )
        T = x.shape[1]
        return self.encoder(x, mask=_causal_mask(T, x.device))


class FrozenRandomTransformer(nn.Module):
    """Random-init transformer encoder with GPT-style init, frozen after init.

    Purpose: controlled capacity test for "pretrained substrate" claims. The
    same frozen-backbone protocol as :class:`GemmaSlice`, but the backbone is
    a small transformer initialised from a Gaussian prior. Sweeping
    ``num_layers`` and ``hidden_dim`` at fixed init recipe separates "the
    backbone has many parameters" from "the backbone's parameters are the
    result of language-modelling pretraining".

    Init recipe (GPT-2 style):
        - All linear weights ``~ N(0, init_std)``. Defaults match GPT-2 (std=0.02).
        - All biases set to zero.
        - LayerNorm ``γ=1``, ``β=0``.
        - Self-attention ``out_proj.weight`` and FFN ``linear2.weight``
          (the two residual-projection points) scaled by ``1/sqrt(2·num_layers)``.
          This controls residual-stream variance so pre-LN transformers do not
          blow up with depth.

    The init uses an explicit :class:`torch.Generator` seeded from ``init_seed``,
    so different ``init_seed`` values produce independent backbone realisations
    without contaminating the global torch RNG used by training.

    After init, all parameters have ``requires_grad=False``.

    Attention uses :func:`torch.nn.functional.scaled_dot_product_attention`
    under the hood (via :class:`torch.nn.TransformerEncoderLayer`), which
    applies the standard ``1/sqrt(d_k)`` softmax scaling. This avoids the
    Gemma4-style ``scaling=1.0`` degeneration that drives random-init
    attention toward near-one-hot weights (see
    ``memory/gemma4_attention_no_scaling.md``).

    Args:
        hidden_dim: Model width (``d_model``). Must be divisible by ``nhead``.
        num_layers: Number of stacked encoder layers.
        nhead: Number of attention heads per layer.
        dim_feedforward: Inner width of each layer's FFN.
        init_std: Stdev of Gaussian weight prior. Default 0.02 (GPT-2).
        init_seed: Seed for the dedicated init RNG.

    Shape:
        forward input:  ``[B, T, hidden_dim]``
        forward output: ``[B, T, hidden_dim]``
    """

    def __init__(
        self,
        hidden_dim: int,
        num_layers: int,
        nhead: int,
        dim_feedforward: int,
        init_std: float = 0.02,
        init_seed: int = 0,
    ):
        super().__init__()
        assert hidden_dim % nhead == 0, (
            f"hidden_dim {hidden_dim} must be divisible by nhead {nhead}"
        )
        assert num_layers >= 1, f"num_layers must be >= 1, got {num_layers}"
        assert init_std > 0, f"init_std must be positive, got {init_std}"

        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=num_layers, enable_nested_tensor=False
        )

        generator = torch.Generator().manual_seed(init_seed)
        self._gpt_init(std=init_std, generator=generator)

        for p in self.parameters():
            p.requires_grad_(False)

    def _gpt_init(self, std: float, generator: torch.Generator) -> None:
        """Apply GPT-style init in-place, deterministic from ``generator``."""
        with torch.no_grad():
            for p in self.encoder.parameters():
                if p.dim() >= 2:
                    p.normal_(0.0, std, generator=generator)
                else:
                    p.zero_()
            # Residual-projection scaling (output of each sub-block). Applied
            # after the blanket N(0, std) init.
            residual_scale = (2 * self.num_layers) ** -0.5
            for i in range(self.num_layers):
                layer = self.encoder.layers[i]
                layer.self_attn.out_proj.weight.mul_(residual_scale)
                layer.linear2.weight.mul_(residual_scale)
                # LayerNorm γ=1 β=0 overrides the blanket init.
                layer.norm1.weight.fill_(1.0)
                layer.norm1.bias.zero_()
                layer.norm2.weight.fill_(1.0)
                layer.norm2.bias.zero_()

    def forward(self, x: Tensor) -> Tensor:
        assert x.shape[-1] == self.hidden_dim, (
            f"input hidden {x.shape[-1]} != backbone hidden {self.hidden_dim}"
        )
        T = x.shape[1]
        return self.encoder(x, mask=_causal_mask(T, x.device))


# ---------------------------------------------------------------------------
# GemmaSlice — frozen contiguous Gemma 4 31B layers, batched full-sequence
# forward. Recipe verified in memory/gemma4_layer_loading.md.

class GemmaSlice(nn.Module):
    """Frozen contiguous slice of Gemma 4 31B decoder layers.

    Instantiates ``end - start + 1`` ``Gemma4TextDecoderLayer`` modules with
    their real ``layer_idx``, shard-selectively loads weights from a local HF
    checkpoint, freezes, casts to bf16. Forward takes ``[B, T, hidden_size]``
    and returns ``[B, T, hidden_size]`` after a single sequence-level pass
    through all layers (no KV cache).
    """

    def __init__(
        self,
        start: int,
        end: int,
        model_dir: str = "/home/ubuntu/models/gemma-4-31B",
        dtype: torch.dtype = torch.bfloat16,
        randomize: bool = False,
        random_init: bool = False,  # alias: distill pipeline + configs use this name
    ):
        """If ``randomize=True`` (alias ``random_init``), skip loading pretrained weights and use the
        random Gaussian init that the constructor provides. The architecture +
        config are still read from `model_dir` (so head count / hidden_dim
        match), but weight values are random. NC1 control: tests whether the
        gain is from the *pretrained weights* vs the *architecture alone*.
        """
        super().__init__()
        from transformers import Gemma4TextConfig
        from transformers.models.gemma4.modeling_gemma4 import (
            Gemma4TextDecoderLayer,
            Gemma4TextRotaryEmbedding,
        )

        cfg = Gemma4TextConfig.from_pretrained(model_dir)
        cfg._attn_implementation = "sdpa"
        self.cfg = cfg
        self.hidden_dim = cfg.hidden_size
        self.start = start
        self.end = end
        self.layer_idxs = list(range(start, end + 1))
        self.layer_types = [cfg.layer_types[i] for i in self.layer_idxs]
        self.unique_layer_types = sorted(set(self.layer_types))
        self.target_dtype = dtype
        randomize = randomize or random_init
        self.randomize = randomize
        self.random_init = randomize

        self.layers = nn.ModuleList(
            Gemma4TextDecoderLayer(cfg, layer_idx=i) for i in self.layer_idxs
        )
        if not randomize:
            self._load_weights(model_dir)
        else:
            print(f"[GemmaSlice] randomize=True — using HF random init for L{start}-{end}")

        self.rotary = Gemma4TextRotaryEmbedding(cfg)

        self.to(dtype=dtype)
        for p in self.parameters():
            p.requires_grad_(False)

    def _load_weights(self, model_dir: str) -> None:
        from safetensors.torch import load_file

        idx_path = Path(model_dir) / "model.safetensors.index.json"
        wmap: dict[str, str] = json.loads(idx_path.read_text())["weight_map"]

        per_layer_keys: dict[int, list[tuple[str, str]]] = {
            i: [] for i in self.layer_idxs
        }
        shards_needed: set[str] = set()
        for full_key, shard in wmap.items():
            for i in self.layer_idxs:
                prefix = f"model.language_model.layers.{i}."
                if full_key.startswith(prefix):
                    per_layer_keys[i].append((full_key, full_key[len(prefix):]))
                    shards_needed.add(shard)
                    break

        per_layer_state: dict[int, dict[str, Tensor]] = {i: {} for i in self.layer_idxs}
        for shard in sorted(shards_needed):
            full = load_file(str(Path(model_dir) / shard))
            for i in self.layer_idxs:
                for full_key, local in per_layer_keys[i]:
                    if full_key in full:
                        per_layer_state[i][local] = full[full_key]
            del full

        for pos, i in enumerate(self.layer_idxs):
            missing, unexpected = self.layers[pos].load_state_dict(
                per_layer_state[i], strict=False
            )
            assert not missing and not unexpected, (
                f"L{i}: missing={missing} unexpected={unexpected}"
            )

    def forward(
        self, x: Tensor, return_intermediates: bool = False,
    ) -> Tensor | list[Tensor]:
        # x: [B, T, hidden_dim] in fp32. Internally upcast to bf16.
        B, T, H = x.shape
        assert H == self.hidden_dim, f"got {H}, expected {self.hidden_dim}"
        h = x.to(self.target_dtype)

        position_ids = (
            torch.arange(T, device=x.device).unsqueeze(0).expand(B, -1)
        )
        pos_emb_by_type: dict[str, tuple[Tensor, Tensor]] = {
            lt: self.rotary(h, position_ids, lt) for lt in self.unique_layer_types
        }
        # Causal mask [B, 1, T, T], additive, -inf above diagonal
        mask = torch.zeros(B, 1, T, T, device=x.device, dtype=self.target_dtype)
        mask.masked_fill_(
            torch.triu(
                torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1
            ),
            float("-inf"),
        )

        # Some Gemma4 layers (seen at L54-59 for 31B) try to *source* into
        # ``shared_kv_states``. If we pass None the attention forward raises
        # TypeError. An empty dict is harmless (entries are never read back
        # inside a pure-slice forward).
        intermediates = [] if return_intermediates else None
        shared_kv_states: dict = {}
        for layer, lt in zip(self.layers, self.layer_types):
            h = layer(
                hidden_states=h,
                position_embeddings=pos_emb_by_type[lt],
                attention_mask=mask,
                position_ids=position_ids,
                past_key_values=None,  # batched path, no cache
                shared_kv_states=shared_kv_states,
            )
            if return_intermediates:
                intermediates.append(h)
        if return_intermediates:
            return intermediates
        return h

    def forward_multitap(self, x: Tensor, tap_positions: list[int]) -> Tensor:
        """Forward with multi-layer tap. Returns concatenated hidden states
        from specified layer positions (0-indexed within slice).

        E.g., tap_positions=[1, 3, 5] on a 6-layer slice (L24-29)
        returns cat(h_L25, h_L27, h_L29) → [B, T, hidden_dim * 3].
        """
        B, T, H = x.shape
        h = x.to(self.target_dtype)
        position_ids = torch.arange(T, device=x.device).unsqueeze(0).expand(B, -1)
        pos_emb_by_type = {
            lt: self.rotary(h, position_ids, lt) for lt in self.unique_layer_types
        }
        mask = torch.zeros(B, 1, T, T, device=x.device, dtype=self.target_dtype)
        mask.masked_fill_(
            torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1),
            float("-inf"),
        )
        shared_kv_states: dict = {}
        tapped = []
        for i, (layer, lt) in enumerate(zip(self.layers, self.layer_types)):
            h = layer(
                hidden_states=h,
                position_embeddings=pos_emb_by_type[lt],
                attention_mask=mask,
                position_ids=position_ids,
                past_key_values=None,
                shared_kv_states=shared_kv_states,
            )
            if i in tap_positions:
                tapped.append(h.clone())
        return torch.cat(tapped, dim=-1)  # [B, T, hidden_dim * len(tap_positions)]

    def forward_with_attention(self, x: Tensor) -> dict[int, Tensor]:
        """Instrumentation-only path: forward through the slice with
        **eager** attention so the [B, heads, T, T] attention weight
        tensors can be captured per layer. Returns a dict keyed by
        absolute layer index → attention weights.

        This is much slower than the sdpa path and should only be called
        on a small calibration batch at eval checkpoints, NOT during
        training. Preserves the existing config (the swap to eager is
        reverted before returning).
        """
        B, T, H = x.shape
        assert H == self.hidden_dim, f"got {H}, expected {self.hidden_dim}"

        # Temporarily swap attention backend to eager so attention weights
        # are materialised. Revert in finally so we never leak state.
        saved = self.cfg._attn_implementation
        captured: dict[int, Tensor] = {}

        # Forward hook that captures self-attn output weights. We only
        # attach these for the duration of this call.
        def _mk_hook(layer_idx: int):
            def _hook(_mod, _inp, out):
                # Gemma4TextAttention.forward returns (attn_output, attn_weights)
                # when using eager attention.
                if isinstance(out, tuple) and len(out) >= 2 and out[1] is not None:
                    captured[layer_idx] = out[1].detach()
            return _hook

        handles = []
        try:
            self.cfg._attn_implementation = "eager"
            for i, layer in zip(self.layer_idxs, self.layers):
                layer.self_attn.config._attn_implementation = "eager"
                handles.append(layer.self_attn.register_forward_hook(_mk_hook(i)))
            # Run the same forward body as ``forward`` but in eager mode.
            h = x.to(self.target_dtype)
            position_ids = (
                torch.arange(T, device=x.device).unsqueeze(0).expand(B, -1)
            )
            pos_emb_by_type: dict[str, tuple[Tensor, Tensor]] = {
                lt: self.rotary(h, position_ids, lt) for lt in self.unique_layer_types
            }
            mask = torch.zeros(B, 1, T, T, device=x.device, dtype=self.target_dtype)
            mask.masked_fill_(
                torch.triu(
                    torch.ones(T, T, device=x.device, dtype=torch.bool),
                    diagonal=1,
                ),
                float("-inf"),
            )
            shared_kv_states: dict = {}
            for layer, lt in zip(self.layers, self.layer_types):
                h = layer(
                    hidden_states=h,
                    position_embeddings=pos_emb_by_type[lt],
                    attention_mask=mask,
                    position_ids=position_ids,
                    past_key_values=None,
                    shared_kv_states=shared_kv_states,
                )
        finally:
            for h_handle in handles:
                h_handle.remove()
            self.cfg._attn_implementation = saved
            for layer in self.layers:
                layer.self_attn.config._attn_implementation = saved

        return captured


class MultiTapGemmaSlice(nn.Module):
    """Wrapper that reads multiple layers' outputs from a GemmaSlice.

    hidden_dim = base_hidden_dim * len(tap_positions).
    Tap positions are 0-indexed within the slice.
    E.g., tap_positions=[1,3,5] on L24-29 reads L25, L27, L29.
    """

    def __init__(self, gemma_slice: "GemmaSlice", tap_positions: list[int]):
        super().__init__()
        self.gemma = gemma_slice
        self.tap_positions = tap_positions
        self.hidden_dim = gemma_slice.hidden_dim * len(tap_positions)

    def forward(self, x: Tensor) -> Tensor:
        return self.gemma.forward_multitap(x, self.tap_positions)


class RandomSlice(GemmaSlice):
    """A2 control: same arch as ``GemmaSlice`` (Gemma 4 31B L24-29), but
    weights are randomly initialised with the Gemma ``initializer_range``
    scale (config.initializer_range = 0.02) rather than loaded from the
    pretrained checkpoint. Still frozen — isolates the effect of the
    pretraining *signal*, holding architecture constant.
    """

    def _load_weights(self, model_dir: str) -> None:
        # Override: do not load. Use fresh random init per Gemma config scale.
        # Gemma's own init uses std=config.initializer_range. We re-init each
        # nn.Linear weight to match, and layernorm weights to 1 (RMSNorm
        # identity init matches HF default).
        std = float(self.cfg.initializer_range)
        with torch.no_grad():
            for m in self.modules():
                if isinstance(m, nn.Linear):
                    m.weight.normal_(mean=0.0, std=std)
                    if m.bias is not None:
                        m.bias.zero_()
            for name, buf in self.named_buffers():
                if name.endswith("layer_scalar"):
                    buf.fill_(1.0)
            for name, p in self.named_parameters():
                if name.endswith("_layernorm.weight") or name.endswith("_norm.weight"):
                    p.fill_(1.0)


class TrainableRandomSlice(RandomSlice):
    """FullTrainDT backbone: same arch + random init as ``RandomSlice``, but
    fully trainable (unfrozen). The apples-to-apples control for the
    pretraining claim: matched architecture, matched inference cost,
    matched student head, only difference is pretrained-frozen vs
    random-trainable.

    Parent ``GemmaSlice.__init__`` freezes all params after build. This
    class reverses that in ``__init__`` so optimizer+autograd see every
    weight as trainable.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        for p in self.parameters():
            p.requires_grad_(True)

    def forward(self, x: Tensor, return_intermediates: bool = False):
        # Parent forward runs under the assumption of frozen bf16 weights;
        # for training we want autograd to track. No change needed to the
        # numerical path — parent already casts x to target_dtype and runs
        # through layers. Autograd tracks because requires_grad=True.
        return super().forward(x, return_intermediates=return_intermediates)


# ---------------------------------------------------------------------------
# MixedLayerBackbone — differentiable layer selection across non-contiguous
# frozen Gemma 4 31B layers. Learns which depth(s) provide useful geometry.

class MixedLayerBackbone(nn.Module):
    """Frozen non-contiguous Gemma 4 31B layers with learned mixture weights.

    Loads N individual layers (e.g. all 10 global-attention layers), forwards
    the same input through each independently, and returns a softmax-weighted
    sum of their outputs. The mixture logits ``alpha`` are the only trainable
    parameters in this module.

    Each layer gets its own ``InputStatsMatcher`` to map the input encoder
    output onto that layer's expected input distribution (calibrated offline).

    Args:
        layer_indices: which Gemma layers to load (e.g. [5, 17, 29, 35, 47, 59])
        stats_paths: per-layer calibration file paths, same order as layer_indices
        model_dir: local Gemma 4 31B checkpoint path
        dtype: frozen layer dtype (bf16)
    """

    def __init__(
        self,
        layer_indices: list[int],
        stats_paths: list[str],
        model_dir: str = "/home/ubuntu/models/gemma-4-31B",
        dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        assert len(layer_indices) == len(stats_paths)

        from transformers import Gemma4TextConfig
        from transformers.models.gemma4.modeling_gemma4 import (
            Gemma4TextDecoderLayer,
            Gemma4TextRotaryEmbedding,
        )

        cfg = Gemma4TextConfig.from_pretrained(model_dir)
        cfg._attn_implementation = "sdpa"
        self.cfg = cfg
        self.hidden_dim = cfg.hidden_size
        self.layer_indices = list(layer_indices)
        self.n_layers = len(layer_indices)
        self.layer_types = [cfg.layer_types[i] for i in layer_indices]
        self.unique_layer_types = sorted(set(self.layer_types))
        self.target_dtype = dtype

        # Frozen Gemma layers
        self.layers = nn.ModuleList(
            Gemma4TextDecoderLayer(cfg, layer_idx=i) for i in layer_indices
        )

        # Per-layer stats matchers (trainable γ, β)
        self.stats_matchers = nn.ModuleList()
        for path in stats_paths:
            stats = torch.load(path, weights_only=False)
            self.stats_matchers.append(
                InputStatsMatcher(stats["mean_ref"], stats["std_ref"])
            )

        # Per-layer output LayerNorm — normalizes scale across layers so the
        # weighted sum mixes information content, not magnitude.  Without this,
        # layers with wildly different output scales (L17 absmax~280 vs L59~5)
        # cause gradient explosion through the high-scale path.
        self.output_norms = nn.ModuleList(
            nn.LayerNorm(cfg.hidden_size) for _ in layer_indices
        )

        # Learnable mixture logits — init uniform (all zeros → softmax = 1/N)
        self.alpha = nn.Parameter(torch.zeros(self.n_layers))

        # Shared rotary embedding
        self.rotary = Gemma4TextRotaryEmbedding(cfg)

        # Load pretrained weights for each layer
        self._load_weights(model_dir)

        # Keep frozen layers in fp32 (NOT bf16). Individual frozen layers
        # receiving raw stats-matched input (no intermediate RMSNorms unlike
        # sequential GemmaSlice) are fragile in bf16 — attention logits
        # overflow. fp32 costs ~12GB (vs ~6GB bf16) but eliminates NaN.
        # v1 NaN'd at step 814, v2 at 7442, v3 at 2897 — all bf16 issues.
        for layer in self.layers:
            layer.to(dtype=torch.float32)
            for p in layer.parameters():
                p.requires_grad_(False)
        self.rotary.to(dtype=torch.float32)
        for p in self.rotary.parameters():
            p.requires_grad_(False)
        # Stats matchers frozen at calibration values (γ=1, β=0).
        for sm in self.stats_matchers:
            for p in sm.parameters():
                p.requires_grad_(False)

    def _load_weights(self, model_dir: str) -> None:
        """Shard-selective weight loading for non-contiguous layers."""
        from safetensors.torch import load_file

        idx_path = Path(model_dir) / "model.safetensors.index.json"
        wmap: dict[str, str] = json.loads(idx_path.read_text())["weight_map"]

        per_layer_keys: dict[int, list[tuple[str, str]]] = {
            i: [] for i in self.layer_indices
        }
        shards_needed: set[str] = set()
        for full_key, shard in wmap.items():
            for i in self.layer_indices:
                prefix = f"model.language_model.layers.{i}."
                if full_key.startswith(prefix):
                    per_layer_keys[i].append((full_key, full_key[len(prefix):]))
                    shards_needed.add(shard)
                    break

        per_layer_state: dict[int, dict[str, Tensor]] = {
            i: {} for i in self.layer_indices
        }
        for shard in sorted(shards_needed):
            full = load_file(str(Path(model_dir) / shard))
            for i in self.layer_indices:
                for full_key, local in per_layer_keys[i]:
                    if full_key in full:
                        per_layer_state[i][local] = full[full_key]
            del full

        for pos, i in enumerate(self.layer_indices):
            missing, unexpected = self.layers[pos].load_state_dict(
                per_layer_state[i], strict=False
            )
            assert not missing and not unexpected, (
                f"L{i}: missing={missing} unexpected={unexpected}"
            )

    def forward(self, x: Tensor) -> Tensor:
        """Forward input through each frozen layer independently, return weighted sum.

        x: [B, T, hidden_dim] in fp32 from input encoder.
        Returns: [B, T, hidden_dim] in target_dtype (bf16).
        """
        B, T, H = x.shape
        assert H == self.hidden_dim, f"got {H}, expected {self.hidden_dim}"

        weights = torch.softmax(self.alpha, dim=0)  # [N_layers]

        # Precompute position embeddings + causal mask (shared, fp32)
        position_ids = torch.arange(T, device=x.device).unsqueeze(0).expand(B, -1)
        pos_emb_by_type: dict[str, tuple[Tensor, Tensor]] = {
            lt: self.rotary(x, position_ids, lt)
            for lt in self.unique_layer_types
        }
        mask = torch.zeros(B, 1, T, T, device=x.device, dtype=torch.float32)
        mask.masked_fill_(
            torch.triu(
                torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1
            ),
            float("-inf"),
        )

        # Accumulate in fp32 to avoid bf16 precision loss in the weighted sum.
        mixed = torch.zeros(B, T, H, device=x.device, dtype=torch.float32)
        shared_kv_states: dict = {}

        for i, (layer, stats_matcher, output_norm, lt) in enumerate(
            zip(self.layers, self.stats_matchers, self.output_norms, self.layer_types)
        ):
            # Stats-match input for this specific layer's expected distribution
            h = stats_matcher(x)  # fp32 throughout

            # Forward through frozen layer (fp32)
            h = layer(
                hidden_states=h,
                position_embeddings=pos_emb_by_type[lt],
                attention_mask=mask,
                position_ids=position_ids,
                past_key_values=None,
                shared_kv_states=shared_kv_states,
            )
            # Normalize output scale before mixing (fp32 for LayerNorm stability)
            h = output_norm(h.float())
            mixed = mixed + weights[i] * h

        return mixed

    def get_alpha_info(self) -> dict:
        """Return alpha weights + entropy for logging."""
        with torch.no_grad():
            w = torch.softmax(self.alpha, dim=0)
            entropy = -(w * torch.log(w + 1e-10)).sum().item()
            return {
                "alpha_weights": {
                    f"L{idx}": w[i].item()
                    for i, idx in enumerate(self.layer_indices)
                },
                "alpha_entropy": entropy,
                "alpha_max_entropy": float(torch.log(torch.tensor(float(self.n_layers))).item()),
                "alpha_raw_logits": {
                    f"L{idx}": self.alpha[i].item()
                    for i, idx in enumerate(self.layer_indices)
                },
            }


# ---------------------------------------------------------------------------
# DINOv2Slice — frozen contiguous DINOv2-base ViT layers, causal-masked
# forward. Cross-modality control for the "borrowed geometry" hypothesis.

class DINOv2Slice(nn.Module):
    """Frozen contiguous slice of DINOv2-base ViT encoder layers.

    Loads ``end - start + 1`` ``Dinov2Layer`` modules from
    ``facebook/dinov2-base``, freezes, casts to bf16. Forward takes
    ``[B, T, 768]`` and returns ``[B, T, 768]`` with causal masking
    (matching GemmaSlice's interface despite DINOv2 being bidirectional).

    DINOv2-base: 12 layers, hidden_size=768, 12 heads, intermediate=3072.
    """

    def __init__(
        self,
        start: int = 4,
        end: int = 9,
        model_name: str = "facebook/dinov2-base",
        dtype: torch.dtype = torch.bfloat16,
        causal: bool = True,
    ):
        super().__init__()
        from transformers import Dinov2Config
        from transformers.models.dinov2.modeling_dinov2 import Dinov2Layer

        cfg = Dinov2Config.from_pretrained(model_name)
        cfg._attn_implementation = "sdpa"
        self.hidden_dim = cfg.hidden_size  # 768
        self.start = start
        self.end = end
        self.layer_idxs = list(range(start, end + 1))
        self.target_dtype = dtype
        self.causal = causal

        self.layers = nn.ModuleList(
            Dinov2Layer(cfg) for _ in self.layer_idxs
        )
        self._load_weights(model_name)

        # Set causal flag on each attention module (SDPA handles the mask)
        if causal:
            for layer in self.layers:
                layer.attention.attention.is_causal = True

        self.to(dtype=dtype)
        for p in self.parameters():
            p.requires_grad_(False)

    def _load_weights(self, model_name: str) -> None:
        from transformers import Dinov2Model
        full_model = Dinov2Model.from_pretrained(model_name)
        for pos, i in enumerate(self.layer_idxs):
            src = full_model.encoder.layer[i].state_dict()
            missing, unexpected = self.layers[pos].load_state_dict(src, strict=False)
            assert not missing, f"DINOv2 L{i}: missing={missing}"
        del full_model

    def forward(self, x: Tensor) -> Tensor:
        B, T, H = x.shape
        assert H == self.hidden_dim, f"got {H}, expected {self.hidden_dim}"
        h = x.to(self.target_dtype)
        for layer in self.layers:
            out = layer(h)
            h = out[0] if isinstance(out, tuple) else out
        return h


class RandomDINOv2Slice(DINOv2Slice):
    """Same architecture as DINOv2Slice but with random weights.
    Controls for architecture vs pretraining."""

    def _load_weights(self, model_name: str) -> None:
        pass  # skip loading — keep random init


# ---------------------------------------------------------------------------
# GemmaMultiTap — frozen GemmaSlice with learnable per-layer output mixing.
# Tests multi-layer extraction (architectural exploitation idea #2).

class GemmaMultiTap(nn.Module):
    """GemmaSlice L24-29 with learnable per-layer output mixing.

    Runs the same serial slice but learns softmax weights over intermediate
    outputs at each layer.  Tests whether different depths carry different
    task-relevant features — addressing the "single-tap extraction confound".

    Only the 6 alpha logits are trainable; the frozen Gemma layers are
    shared with the underlying GemmaSlice.
    """

    def __init__(
        self,
        start: int = 24,
        end: int = 29,
        model_dir: str = "/home/ubuntu/models/gemma-4-31B",
        dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.slice = GemmaSlice(start, end, model_dir, dtype)
        self.hidden_dim = self.slice.hidden_dim
        n_layers = len(self.slice.layer_idxs)
        # Init uniform (all zeros → softmax = 1/N)
        self.alpha = nn.Parameter(torch.zeros(n_layers))

    def forward(self, x: Tensor) -> Tensor:
        intermediates = self.slice(x, return_intermediates=True)
        weights = torch.softmax(self.alpha, dim=0)
        stacked = torch.stack(intermediates, dim=0)   # [N, B, T, H]
        w = weights.view(-1, 1, 1, 1)                 # [N, 1, 1, 1]
        return (w * stacked).sum(dim=0)                # [B, T, H]

    def get_alpha_info(self) -> dict:
        with torch.no_grad():
            w = torch.softmax(self.alpha, dim=0)
            entropy = -(w * torch.log(w + 1e-10)).sum().item()
            return {
                "alpha_weights": {
                    f"L{idx}": w[i].item()
                    for i, idx in enumerate(self.slice.layer_idxs)
                },
                "alpha_entropy": entropy,
            }


if __name__ == "__main__":
    import sys

    mode = sys.argv[1] if len(sys.argv) > 1 else "lstm"

    if mode == "lstm":
        torch.manual_seed(0)
        B, H, T = 4, 256, 6
        bb = LSTMBackbone(hidden_dim=H)
        x = torch.randn(B, T, H)
        y = bb(x)
        assert y.shape == (B, T, H), y.shape
        print(f"LSTM forward shape: OK {tuple(y.shape)}")

        # state actually depends on history — output at t>0 should differ from running on [:t]
        y_full = bb(x)
        y_prefix = bb(x[:, :3])
        diff = (y_full[:, :3] - y_prefix).abs().max().item()
        print(f"LSTM prefix consistency: max diff {diff:.2e}  (expect ~0 — batched stateless)")

        bb.zero_grad(set_to_none=True)
        y.sum().backward()
        for n, p in bb.named_parameters():
            assert p.grad is not None and p.grad.abs().sum() > 0, f"{n} zero grad"
        print(f"LSTM grads flow: OK")

        # stats matcher
        m = InputStatsMatcher(torch.randn(256) * 0.1, torch.rand(256) * 0.5 + 0.5)
        y2 = m(torch.randn(B, T, 256))
        assert y2.shape == (B, T, 256)
        print(f"InputStatsMatcher forward: OK {tuple(y2.shape)}")

    elif mode == "gemma":
        device = "cuda"
        B, T = 4, 40
        print(f"GemmaSlice L24-29 on {device}, batch={B}, T={T}...")
        bb = GemmaSlice(start=24, end=29).to(device)
        n_params = sum(p.numel() for p in bb.parameters())
        n_trainable = sum(p.numel() for p in bb.parameters() if p.requires_grad)
        print(f"  params: {n_params:,}  trainable: {n_trainable}")
        assert n_trainable == 0, "GemmaSlice should be fully frozen"

        x = torch.randn(B, T, bb.hidden_dim, device=device, dtype=torch.float32) * 0.5
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            out = bb(x)
        assert out.shape == (B, T, bb.hidden_dim), out.shape
        assert torch.isfinite(out).all()
        print(
            f"  forward: shape={tuple(out.shape)} dtype={out.dtype}  "
            f"mean={out.float().mean().item():.3f} "
            f"std={out.float().std().item():.3f} "
            f"abs_max={out.float().abs().max().item():.3f}"
        )
        print(f"  GPU peak: {torch.cuda.max_memory_allocated()/1e9:.2f}GB")
        print("GemmaSlice smoke: PASS")

    elif mode == "dino_causal":
        # Verify causal masking is actually applied. With a true causal forward,
        # output at position t cannot depend on inputs at positions > t. Run two
        # inputs that differ only at the last token; outputs at all earlier
        # positions must be bit-identical.
        torch.manual_seed(0)
        bb = DINOv2Slice(start=4, end=9, causal=True).to("cpu", dtype=torch.float32)
        for p in bb.parameters():
            p.data = p.data.float()
        B, T, H = 1, 8, bb.hidden_dim
        x_a = torch.randn(B, T, H)
        x_b = x_a.clone()
        x_b[:, -1] = torch.randn(B, H)  # perturb only the last token
        with torch.no_grad():
            y_a = bb(x_a).float()
            y_b = bb(x_b).float()
        diff_prefix = (y_a[:, :-1] - y_b[:, :-1]).abs().max().item()
        diff_last = (y_a[:, -1] - y_b[:, -1]).abs().max().item()
        print(f"DINOv2 causal check: prefix max-diff {diff_prefix:.2e}, last max-diff {diff_last:.2e}")
        assert diff_prefix < 1e-4, (
            f"DINOv2 causal mask NOT applied: perturbing token T-1 changed earlier outputs "
            f"by {diff_prefix:.2e}. Forward is bidirectional."
        )
        assert diff_last > 1e-4, (
            f"Sanity: perturbing token T-1 must change its own output, got {diff_last:.2e}"
        )
        print("DINOv2Slice causal mask: PASS")
    else:
        raise SystemExit(f"unknown mode: {mode}")
