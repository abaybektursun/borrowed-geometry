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
    ):
        super().__init__()
        # Lazy import so plain `import src.backbone` works without transformers.
        from transformers import Gemma4TextConfig
        from transformers.models.gemma4.modeling_gemma4 import (
            Gemma4TextDecoderLayer,
            Gemma4TextRotaryEmbedding,
        )

        cfg = Gemma4TextConfig.from_pretrained(model_dir)
        cfg._attn_implementation = "sdpa"  # from_pretrained leaves this None
        self.cfg = cfg
        self.hidden_dim = cfg.hidden_size
        self.start = start
        self.end = end
        self.layer_idxs = list(range(start, end + 1))
        self.layer_types = [cfg.layer_types[i] for i in self.layer_idxs]
        self.unique_layer_types = sorted(set(self.layer_types))
        self.target_dtype = dtype

        self.layers = nn.ModuleList(
            Gemma4TextDecoderLayer(cfg, layer_idx=i) for i in self.layer_idxs
        )
        self._load_weights(model_dir)

        self.rotary = Gemma4TextRotaryEmbedding(cfg)

        # Freeze everything and cast to bf16. Freezing is the whole point.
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

    def forward(self, x: Tensor) -> Tensor:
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
        return h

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


class RowShuffleGemmaSlice(GemmaSlice):
    """Structure ablation: load the pretrained slice normally, then apply a
    deterministic row-permutation to the output dimension (dim=0) of every
    ``nn.Linear`` in every decoder layer. Bias (if present) is permuted the
    same way so the per-unit activation value is preserved at that Linear's
    output but its POSITION in the hidden vector is scrambled.

    This preserves each Linear's per-row statistics (same values, same norms,
    same distribution) but destroys the specific directions learned by
    pretraining: downstream layers expect particular features in particular
    positions, and the shuffle removes that alignment. The test is whether
    the ~6M-param trainable head (input encoder + FiLM adapter + NTM +
    decoder) can still drive the adapter path to algorithmic length-gen when
    the pretrained weight STRUCTURE is destroyed but the per-row weight
    STATISTICS survive.

    Each nn.Linear gets an INDEPENDENT permutation derived from a single
    ``shuffle_seed`` plus the module's qualified name — so the ablation is
    exactly reproducible and two seed-42 runs see the same destruction.
    """

    def __init__(
        self,
        start: int,
        end: int,
        model_dir: str = "/home/ubuntu/models/gemma-4-31B",
        dtype: torch.dtype = torch.bfloat16,
        shuffle_seed: int = 7,
    ):
        self._row_shuffle_seed = shuffle_seed
        super().__init__(start=start, end=end, model_dir=model_dir, dtype=dtype)

    def _load_weights(self, model_dir: str) -> None:
        super()._load_weights(model_dir)
        import hashlib
        with torch.no_grad():
            for qname, m in self.named_modules():
                if not isinstance(m, nn.Linear):
                    continue
                # Per-module deterministic generator so the permutation depends
                # on (shuffle_seed, qualified module name) and is stable across
                # processes / restarts.
                h = hashlib.sha256(
                    f"{self._row_shuffle_seed}::{qname}".encode("utf-8")
                ).digest()
                # Take the first 8 bytes as a uint64 seed for torch.Generator.
                seed = int.from_bytes(h[:8], "little", signed=False) % (2**63 - 1)
                gen = torch.Generator(device="cpu").manual_seed(seed)
                out_dim = m.weight.shape[0]
                perm = torch.randperm(out_dim, generator=gen)
                m.weight.data = m.weight.data[perm].contiguous()
                if m.bias is not None:
                    m.bias.data = m.bias.data[perm].contiguous()


class LayerShuffleGemmaSlice(GemmaSlice):
    """Structure ablation: load the pretrained slice normally, then permute
    the ORDER of the 6 decoder layers (and their layer_types list) using a
    deterministic permutation derived from ``shuffle_seed``. The individual
    layers keep their full pretrained weights — only the depth-order is
    broken.

    The test is whether the specific order of the pretrained transformer
    layers matters for downstream adapter + NTM learning, or whether any
    permutation of those 6 pretrained computations is equally good.

    Implementation note: a permutation that is the identity is rejected and
    a different seed hash is used so the ablation is non-trivial for every
    ``shuffle_seed``.
    """

    def __init__(
        self,
        start: int,
        end: int,
        model_dir: str = "/home/ubuntu/models/gemma-4-31B",
        dtype: torch.dtype = torch.bfloat16,
        shuffle_seed: int = 7,
    ):
        self._layer_shuffle_seed = shuffle_seed
        super().__init__(start=start, end=end, model_dir=model_dir, dtype=dtype)
        with torch.no_grad():
            n = len(self.layers)
            gen = torch.Generator(device="cpu").manual_seed(int(shuffle_seed))
            # Guard against the identity permutation (would be a no-op).
            perm = torch.randperm(n, generator=gen).tolist()
            attempt = 0
            while perm == list(range(n)) and attempt < 16:
                attempt += 1
                gen.manual_seed(int(shuffle_seed) + attempt * 101)
                perm = torch.randperm(n, generator=gen).tolist()
            assert perm != list(range(n)), "failed to find non-identity layer perm"
            self.layers = nn.ModuleList(self.layers[i] for i in perm)
            self.layer_types = [self.layer_types[i] for i in perm]
            # Update the rotary cache key set (unique types unchanged, so
            # ``self.unique_layer_types`` remains correct).
            self._layer_shuffle_perm = perm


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
    else:
        raise SystemExit(f"unknown mode: {mode}")
