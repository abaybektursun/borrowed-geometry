"""Composite "pool + loss head" wrapper for uniform training loop.

The training script calls one of two methods on this composite:
    training_loss(slice_out, target, key_padding_mask, **kwargs) -> scalar
    sample(slice_out, key_padding_mask, **kwargs) -> action_chunk [B, H, action_dim]

Internally:
    features = self.pool(slice_out, key_padding_mask=...)
    if training_loss: return self.loss_head.training_loss(features, target, ...)
    if sample:        return self.loss_head.sample(features, ...)

Loss-specific extras (e.g. FAST+ token_ids + token_mask) get passed as kwargs.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class CompositeHead(nn.Module):
    """Pool + loss-head pair with uniform training_loss / sample interface."""

    def __init__(self, pool: nn.Module, loss_head: nn.Module):
        super().__init__()
        self.pool = pool
        self.loss_head = loss_head
        self.feature_dim = pool.feature_dim

    def features(
        self,
        slice_out: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.pool(slice_out, key_padding_mask=key_padding_mask)

    def training_loss(
        self,
        slice_out: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        f = self.features(slice_out, key_padding_mask=key_padding_mask)
        return self.loss_head.training_loss(f, **kwargs)

    @torch.no_grad()
    def sample(
        self,
        slice_out: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        f = self.features(slice_out, key_padding_mask=key_padding_mask)
        return self.loss_head.sample(f, **kwargs)
