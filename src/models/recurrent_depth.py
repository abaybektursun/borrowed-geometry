"""Recurrent-depth wrapper for frozen GemmaSlice.

Cycles the same frozen L24-29 slice K times, Universal-Transformer-style.
Each cycle feeds the previous output back as input to the same frozen layers.

    h_0 = stats_matched input
    h_k = GemmaSlice(h_{k-1})   for k = 1..K

Same frozen weights every pass. Gives K×6 effective depth on a fixed substrate.
"""
from __future__ import annotations

import torch.nn as nn
from torch import Tensor

from ..backbone import GemmaSlice


class RecurrentDepthGemmaSlice(nn.Module):
    """Wraps a GemmaSlice, running it K times on its own output.

    Args:
        gemma_slice: frozen GemmaSlice instance (e.g. L24-29)
        num_cycles: K — number of forward passes through the slice
    """

    def __init__(self, gemma_slice: GemmaSlice, num_cycles: int = 2):
        super().__init__()
        self.gemma = gemma_slice
        self.num_cycles = num_cycles
        self.hidden_dim = gemma_slice.hidden_dim

    def forward(self, x: Tensor) -> Tensor:
        h = x
        for _ in range(self.num_cycles):
            h = self.gemma(h)
        return h
