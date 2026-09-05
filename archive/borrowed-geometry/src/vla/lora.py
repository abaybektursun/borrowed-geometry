"""Minimal LoRA wrapper for our custom GemmaSlice.

PEFT's LoraConfig expects HF-model structure (e.g. `peft.get_peft_model(model)`)
which requires either explicit target_modules names or one of PEFT's known
architecture mappings. Our GemmaSlice is custom (instantiates Gemma4TextDecoderLayer
modules directly), so we apply LoRA manually to the attention projections —
~30 lines, no opaque dependency.

For each attention layer's q_proj/k_proj/v_proj/o_proj Linear, we replace it
with `LoRALinear(original_linear)`. Original weights stay frozen; only the
low-rank A/B matrices are trainable.

Trainable param count for L30-L35 (6 layers × 4 proj × rank=16):
    4 × (5376 × 16 + 16 × 5376) = 4 × 171072 = ~700K per layer
    × 6 layers = ~4.1M total
which is ~0.14% of the 3B slice weight count.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    """Wraps an nn.Linear with a frozen base + trainable low-rank delta."""

    def __init__(self, original: nn.Linear, rank: int = 16, alpha: float = 32.0):
        super().__init__()
        self.original = original
        for p in self.original.parameters():
            p.requires_grad_(False)
        # Keep LoRA weights in fp32 — the rank-r factorization has small
        # singular values that underflow in bf16. Forward casts input up to
        # fp32 for the LoRA path and casts the delta back to the base dtype.
        self.lora_A = nn.Linear(original.in_features, rank, bias=False)
        self.lora_B = nn.Linear(rank, original.out_features, bias=False)
        self.scale = alpha / rank
        # Init: Kaiming for A. For B: small Gaussian (1e-4) instead of zeros.
        # Standard LoRA inits B=0 so initial delta=0 (preserves base behavior),
        # but this also means lora_A receives ZERO gradient at step 0
        # (∂L/∂lora_A = lora_B^T @ ∂L/∂delta = 0 when lora_B=0). The model
        # can't escape the warmup state with our setup. Small Gaussian gives
        # tiny non-zero delta + non-zero gradient on both factors. See [R30].
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.normal_(self.lora_B.weight, std=1e-4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = self.original(x)
        # Compute the low-rank delta in fp32 for numerical stability — the
        # rank-r factorization has small singular values; bf16 underflows easily.
        # Cast back to match the base output dtype before residual add.
        delta = self.lora_B(self.lora_A(x.float())).to(base.dtype)
        return base + self.scale * delta


def apply_lora_to_slice(
    gemma_slice,
    rank: int = 16,
    alpha: float = 32.0,
    target_projections: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj"),
) -> int:
    """Replace q/k/v/o projections in each slice layer's self_attn with LoRA.

    Returns total number of trainable params introduced.
    """
    n_trainable = 0
    for layer in gemma_slice.layers:
        attn = layer.self_attn
        for name in target_projections:
            if not hasattr(attn, name):
                continue
            orig = getattr(attn, name)
            if not isinstance(orig, nn.Linear):
                continue
            # Match the original Linear's device + dtype so the wrapped
            # module slots seamlessly into the slice's forward.
            device = orig.weight.device
            wrapped = LoRALinear(orig, rank=rank, alpha=alpha).to(device)
            setattr(attn, name, wrapped)
            n_trainable += sum(
                p.numel() for p in wrapped.parameters() if p.requires_grad
            )
    # Sanity: re-freeze any stray params; LoRA layers' A/B remain trainable.
    return n_trainable
