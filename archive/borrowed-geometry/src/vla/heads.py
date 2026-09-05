"""Pooling + action-head modules for VLA policies.

Two layers of abstraction:

    POOL: [B, T, H_in] → [B, feature_dim]
        MeanPool          mean over T (optionally masked). feature_dim = H_in
        AttentionPool     learnable queries cross-attend to T tokens. Spatial-preserving.

    LOSS HEAD: [B, feature_dim] → action prediction + training_loss + sample.
        Lives in src/vla/action_losses/ (MSEHead, FlowMatchingHead, DiffusionHead, FASTTokenHead).

Self-contained "pool + loss-head MLP" combos (MeanPoolMLP / AttentionPoolMLP)
are retained as backward-compat shortcuts so the existing S1 / S1+G1
checkpoints keep loading. New strategies should use POOL + LOSS HEAD.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


class MeanPool(nn.Module):
    """[B, T, H_in] → [B, H_in] via mean over T (optionally masked)."""

    def __init__(self, hidden_in: int):
        super().__init__()
        self.feature_dim = hidden_in

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = x.float()
        if key_padding_mask is None:
            return x.mean(dim=1)
        valid = (~key_padding_mask).float().unsqueeze(-1)        # [B, T, 1]
        denom = valid.sum(dim=1).clamp(min=1.0)
        return (x * valid).sum(dim=1) / denom


class AttentionPool(nn.Module):
    """Cross-attention pool: [B, T, H_in] → [B, num_queries * hidden_mid].

    Projects T-sequence to a working dim H_mid first, runs cross-attention
    with Q learnable queries, flattens. Spatial-preserving — each query can
    attend to different parts of the input.

    feature_dim = num_queries * hidden_mid.
    """

    def __init__(
        self,
        hidden_in: int,
        hidden_mid: int,
        num_queries: int = 8,
        num_heads: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_queries = num_queries
        self.proj_down = nn.Linear(hidden_in, hidden_mid)
        self.queries = nn.Parameter(torch.empty(num_queries, hidden_mid))
        nn.init.normal_(self.queries, std=hidden_mid ** -0.5)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_mid,
            num_heads=num_heads,
            batch_first=True,
            dropout=dropout,
        )
        self.norm = nn.LayerNorm(hidden_mid)
        self.feature_dim = num_queries * hidden_mid

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B = x.size(0)
        x_proj = self.proj_down(x.float())                       # [B, T, H_mid]
        q = self.queries.unsqueeze(0).expand(B, -1, -1).float()  # [B, Q, H_mid]
        attn_out, _ = self.cross_attn(
            query=q, key=x_proj, value=x_proj,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        attn_out = self.norm(attn_out + q)
        return attn_out.reshape(B, -1)                           # [B, Q*H_mid]


class MeanPoolMLP(nn.Module):
    """[B, T, H] → mean over T → MLP(H → hidden → action_dim_total)."""

    def __init__(self, hidden_in: int, hidden_mid: int, action_dim_total: int,
                 dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_in, hidden_mid),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_mid, action_dim_total),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, H]
        pooled = x.float().mean(dim=1)
        return self.net(pooled)


class AttentionPoolMLP(nn.Module):
    """[B, T, H_in] → project to H_mid → Q queries cross-attend → flatten → MLP → action.

    Key engineering choice: project the (T, H_in) sequence DOWN to a small
    working dimension `hidden_mid` BEFORE running cross-attention. Otherwise
    nn.MultiheadAttention's internal QKV+output projections at embed_dim=H_in
    become enormous (4 × H_in² params ≈ 115M for H_in=5376), and the trainable
    parameter count overwhelms the available training signal.

    Param budget at H_in=5376, H_mid=1024, Q=8:
        proj_down              ~5.5M
        cross_attn (4 × 1024²)  ~4.2M
        head MLP                ~8.5M
        TOTAL                  ~18M
    vs naive embed_dim=H_in which would be ~160M.
    """

    def __init__(
        self,
        hidden_in: int,
        hidden_mid: int,
        action_dim_total: int,
        num_queries: int = 8,
        num_heads: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_queries = num_queries
        self.proj_down = nn.Linear(hidden_in, hidden_mid)
        self.queries = nn.Parameter(torch.empty(num_queries, hidden_mid))
        nn.init.normal_(self.queries, std=hidden_mid ** -0.5)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_mid,
            num_heads=num_heads,
            batch_first=True,
            dropout=dropout,
        )
        self.norm = nn.LayerNorm(hidden_mid)
        self.mlp = nn.Sequential(
            nn.Linear(num_queries * hidden_mid, hidden_mid),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_mid, action_dim_total),
        )

    def forward(
        self,
        x: torch.Tensor,                       # [B, T, hidden_in]
        key_padding_mask: torch.Tensor | None = None,  # [B, T] bool, True = pad
    ) -> torch.Tensor:
        B = x.size(0)
        x_proj = self.proj_down(x.float())                       # [B, T, hidden_mid]
        q = self.queries.unsqueeze(0).expand(B, -1, -1).float()  # [B, Q, hidden_mid]
        attn_out, _ = self.cross_attn(
            query=q, key=x_proj, value=x_proj,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        attn_out = self.norm(attn_out + q)                       # residual
        flat = attn_out.reshape(B, -1)                           # [B, Q * hidden_mid]
        return self.mlp(flat)
