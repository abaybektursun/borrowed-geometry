"""MSE head — the current floor baseline.

Wraps the existing AttentionPoolMLP-style "features → action_chunk" mapping
in a LossHead-compatible interface so it composes with the other action
losses uniformly.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class MSEHead(nn.Module):
    """Take pooled features [B, F] → predict flat action chunk [B, H*action_dim].

    training_loss(features, target) = MSE(prediction, target)
    sample(features)               = prediction (deterministic, no noise)

    For the spatial-head variant, the upstream policy pools its slice
    activations down to [B, F] first; this head is the final projection.
    """

    def __init__(
        self,
        feature_dim: int,
        action_horizon: int,
        action_dim: int = 7,
        hidden_dim: int = 1024,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.action_horizon = action_horizon
        self.action_dim = action_dim
        self.out_dim = action_horizon * action_dim
        self.net = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, self.out_dim),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """[B, F] → [B, H*action_dim]"""
        return self.net(features)

    def training_loss(
        self,
        features: torch.Tensor,
        target: torch.Tensor,       # [B, H*action_dim] flat
    ) -> torch.Tensor:
        pred = self.forward(features)
        return nn.functional.mse_loss(pred, target)

    @torch.no_grad()
    def sample(self, features: torch.Tensor) -> torch.Tensor:
        """[B, F] → [B, H, action_dim]"""
        flat = self.forward(features)
        B = flat.size(0)
        return flat.view(B, self.action_horizon, self.action_dim)
