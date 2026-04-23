"""Tier A speedups for frozen-Gemma DT training.

- `swap_frozen_linear_to_nf4(module)`: replaces nn.Linear with
  bitsandbytes Linear4bit (NF4 storage, bf16 compute). 4x memory
  reduction, ~1.5-2x speedup on L40S/H100. Only safe on frozen
  modules — Linear4bit gradients are not well-supported.

- `compile_backbone(module, mode)`: wraps the frozen backbone in
  `torch.compile`. `reduce-overhead` fuses SDPA + MLP kernels,
  kills per-op Python/CUDA launch overhead. 1.3-1.7x speedup on
  short-sequence small-batch workloads (our K=20, batch=64 regime).

Both are optional, off by default. Enable via config flags.
"""
from __future__ import annotations

import torch
import torch.nn as nn


def swap_frozen_linear_to_nf4(module: nn.Module, compute_dtype: torch.dtype = torch.bfloat16) -> int:
    """Recursively swap every `nn.Linear` in `module` with `bnb.nn.Linear4bit`
    (NF4 storage, bf16 compute). Returns number of layers swapped.

    Caller must:
      1. call this BEFORE `.to(device)` (4-bit quant happens at .to(cuda)),
      2. only pass frozen modules (NF4 + autograd path is fragile).
    """
    import bitsandbytes as bnb

    swapped = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear):
            new = bnb.nn.Linear4bit(
                child.in_features,
                child.out_features,
                bias=child.bias is not None,
                quant_type="nf4",
                compute_dtype=compute_dtype,
            )
            # Assign original weights; actual 4-bit quantization happens
            # when the module is moved to CUDA.
            new.weight = bnb.nn.Params4bit(
                child.weight.data,
                requires_grad=False,
                quant_type="nf4",
            )
            if child.bias is not None:
                new.bias = nn.Parameter(child.bias.data.clone(), requires_grad=False)
            setattr(module, name, new)
            swapped += 1
        else:
            swapped += swap_frozen_linear_to_nf4(child, compute_dtype)
    return swapped


def compile_backbone(backbone: nn.Module, mode: str = "reduce-overhead") -> nn.Module:
    """Wrap backbone in torch.compile for kernel fusion. Use
    `reduce-overhead` for small-batch + short-seq workloads (kills
    Python-side dispatch cost). Use `max-autotune` for larger batches
    (longer compile time, bigger perf win per step)."""
    return torch.compile(backbone, mode=mode, dynamic=False)
