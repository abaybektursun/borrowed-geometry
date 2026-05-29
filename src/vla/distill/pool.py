"""Attention pool: [B, T, D] -> [B, n_queries * D] via learned-query MHA.

Per goal spec: 4 query tokens, single MHA layer, outputs concatenated.
Replaces mean-pool (which destroyed sim per [R44]).

Used twice in V2:
  - student: pool action-expert suffix_out [B, T_chunk, D_s] -> [B, 4*D_s]
  - teacher: pool image-position-restricted hs[L29] [B, T_img, D_t] -> [B, 4*D_t]
Then teacher_proj: linear D_t*4 -> D_s*4 brings to same dim for ds_proc.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class AttentionPool(nn.Module):
    """Multi-head attention with learned queries → fixed-dim pooled output.

    Args:
        embed_dim: token hidden dim
        n_queries: number of learned query tokens (output dim = n_queries * embed_dim)
        n_heads: MHA heads
    """

    def __init__(self, embed_dim: int, n_queries: int = 4, n_heads: int = 8):
        super().__init__()
        self.embed_dim = embed_dim
        self.n_queries = n_queries
        self.queries = nn.Parameter(torch.randn(n_queries, embed_dim) * 0.02)
        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dim, num_heads=n_heads, batch_first=True,
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Pool variable-length token sequence to fixed dim.

        x: [B, T, D]
        mask: [B, T] bool, True=keep. If given, masked positions are excluded
            from attention via key_padding_mask (True = pad/skip).
        Returns: [B, n_queries * D]
        """
        B = x.shape[0]
        q = self.queries.unsqueeze(0).expand(B, -1, -1)  # [B, n_q, D]
        key_padding_mask = None
        if mask is not None:
            key_padding_mask = ~mask  # MHA convention: True = ignore
        pooled, _ = self.attn(q, x, x, key_padding_mask=key_padding_mask)
        # [B, n_q, D] -> [B, n_q * D]
        return pooled.reshape(B, self.n_queries * self.embed_dim)
