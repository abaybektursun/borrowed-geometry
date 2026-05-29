"""Small from-scratch Decision Transformer student for walker2d.

Same input/output interface as GemmaDecisionTransformer (for fair comparison
on the same eval pipeline) but with a small causal Transformer backbone
instead of frozen Gemma. Zero Gemma forward at inference.

Token interleave matches the parent: (r_t, s_t, a_t) per step, K steps -> 3K
tokens. Causal mask. Action prediction head reads at state-token positions.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor


def _causal_mask(T: int, device: torch.device) -> Tensor:
    return torch.triu(torch.ones(T, T, device=device, dtype=torch.bool), diagonal=1)


class StudentDecisionTransformer(nn.Module):
    """DT-shaped student: r/s/a embed -> small causal Tx -> action head.

    Default sizes are budgeted in the parent plan:
      hidden=512, n_layers=8, n_heads=8     -> ~50M params  (label "100M")
      hidden=384, n_layers=6, n_heads=6     -> ~20M params  (label "50M")
      hidden=256, n_layers=4, n_heads=4     -> ~5M params   (label "25M")

    Labels are nominal and approximate; print exact param count at instantiation.
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        context_length: int = 20,
        hidden_dim: int = 512,
        n_layers: int = 8,
        n_heads: int = 8,
        mlp_dim: int | None = None,
        dropout: float = 0.0,
    ):
        super().__init__()
        assert hidden_dim % n_heads == 0
        if mlp_dim is None:
            mlp_dim = 4 * hidden_dim

        self.context_length = context_length
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim

        self.r_embed = nn.Linear(1, hidden_dim)
        self.s_embed = nn.Linear(state_dim, hidden_dim)
        self.a_embed = nn.Linear(action_dim, hidden_dim)
        self.pos_embed = nn.Embedding(3 * context_length, hidden_dim)
        self.embed_ln = nn.LayerNorm(hidden_dim)

        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=n_heads,
                dim_feedforward=mlp_dim,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            for _ in range(n_layers)
        )
        self.final_norm = nn.LayerNorm(hidden_dim)
        self.action_head = nn.Linear(hidden_dim, action_dim)

    def _backbone(self, tokens: Tensor) -> tuple[Tensor, Tensor]:
        """Run the causal Tx stack. Returns (final, last_pre_norm).

        last_pre_norm is exposed so DistillDecisionTransformer can read it for
        the hidden-state hint loss without paying for the final LN twice.
        """
        T = tokens.shape[1]
        mask = _causal_mask(T, tokens.device)
        h = tokens
        for layer in self.layers:
            h = layer(h, src_mask=mask, is_causal=True)
        last_pre_norm = h
        return self.final_norm(h), last_pre_norm

    def forward(
        self,
        returns_to_go: Tensor,
        states: Tensor,
        actions: Tensor,
        timesteps: Tensor | None = None,
    ) -> Tensor:
        h, _ = self._forward_with_hidden(returns_to_go, states, actions)
        return h

    def _forward_with_hidden(
        self,
        returns_to_go: Tensor,
        states: Tensor,
        actions: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Returns (action_preds [B, K, action_dim], hidden_last [B, 3K, H]).

        hidden_last is the pre-final-norm output of the last Tx layer, used
        by DistillDecisionTransformer for the hint loss.
        """
        B, K = states.shape[:2]
        r = self.r_embed(returns_to_go)
        s = self.s_embed(states)
        a = self.a_embed(actions)
        tokens = torch.stack([r, s, a], dim=2).reshape(B, 3 * K, self.hidden_dim)
        positions = torch.arange(3 * K, device=tokens.device)
        tokens = tokens + self.pos_embed(positions)
        tokens = self.embed_ln(tokens)
        final, last_pre_norm = self._backbone(tokens)
        s_positions = torch.arange(1, 3 * K, 3)
        h_s = final[:, s_positions, :]
        action_preds = self.action_head(h_s)
        return action_preds, last_pre_norm

    def get_action(
        self,
        returns_to_go: Tensor,
        states: Tensor,
        actions: Tensor,
    ) -> Tensor:
        action_preds = self.forward(returns_to_go, states, actions)
        return action_preds[0, -1]
