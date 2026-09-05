"""Gemma Decision Transformer: frozen Gemma L24-29 as DT backbone.

Replaces DT's from-scratch 3-layer GPT-2 with frozen Gemma slice.
Modality-specific linear embeddings project (return-to-go, state, action)
to Gemma's 5376-d hidden space. Stats_matcher calibrates distribution.
Action head predicts continuous actions at action positions.

Trainable: ~500K params (vs DT's ~1.2M).
Frozen: Gemma L24-29 (~6GB, bf16).
"""

import torch
import torch.nn as nn
from torch import Tensor

from ..backbone import GemmaSlice, InputStatsMatcher


class GemmaDecisionTransformer(nn.Module):

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        context_length: int = 20,
        gemma_start: int = 24,
        gemma_end: int = 29,
        model_dir: str = "/home/ubuntu/models/gemma-4-31B",
        stats_path: str = "data/gemma_stats.pt",
        random_init: bool = False,
    ):
        super().__init__()
        self.context_length = context_length
        self.state_dim = state_dim
        self.action_dim = action_dim

        # Frozen backbone
        self.gemma = GemmaSlice(
            start=gemma_start, end=gemma_end, model_dir=model_dir,
            random_init=random_init,
        )
        hidden_dim = self.gemma.hidden_dim  # 5376

        # Stats matcher — calibrate to L24 text distribution
        stats = torch.load(stats_path, weights_only=False)
        self.stats_matcher = InputStatsMatcher(stats["mean_ref"], stats["std_ref"])

        # Modality embeddings — project up to Gemma hidden dim
        self.r_embed = nn.Linear(1, hidden_dim)
        self.s_embed = nn.Linear(state_dim, hidden_dim)
        self.a_embed = nn.Linear(action_dim, hidden_dim)

        # Position embedding for interleaved (r, s, a, r, s, a, ...) sequence
        self.pos_embed = nn.Embedding(3 * context_length, hidden_dim)

        # LayerNorm before Gemma (DT-style)
        self.embed_ln = nn.LayerNorm(hidden_dim)

        # Action prediction head
        self.action_head = nn.Linear(hidden_dim, action_dim)

        # Freeze Gemma (already frozen in GemmaSlice.__init__)
        # Make sure stats_matcher is trainable (gamma, beta)

    def forward(
        self,
        returns_to_go: Tensor,  # [B, K, 1]
        states: Tensor,         # [B, K, state_dim]
        actions: Tensor,        # [B, K, action_dim]
        timesteps: Tensor | None = None,  # unused, kept for interface compat
    ) -> Tensor:
        """Returns predicted actions at each timestep: [B, K, action_dim]."""
        B, K = states.shape[0], states.shape[1]

        # Embed each modality
        r_tokens = self.r_embed(returns_to_go)  # [B, K, H]
        s_tokens = self.s_embed(states)          # [B, K, H]
        a_tokens = self.a_embed(actions)         # [B, K, H]

        # Interleave: (r_1, s_1, a_1, r_2, s_2, a_2, ...)
        # Shape: [B, 3K, H]
        tokens = torch.stack([r_tokens, s_tokens, a_tokens], dim=2)
        tokens = tokens.reshape(B, 3 * K, -1)

        # Add positional embedding
        positions = torch.arange(3 * K, device=tokens.device)
        tokens = tokens + self.pos_embed(positions)

        # LayerNorm
        tokens = self.embed_ln(tokens)

        # Stats matcher — calibrate to Gemma's expected input distribution
        tokens = self.stats_matcher(tokens)

        # Forward through frozen Gemma
        h = self.gemma(tokens.float())  # GemmaSlice expects float, casts to bf16 internally
        h = h.float()  # back to fp32 for head

        # Extract predictions at state positions (predict action given r, s)
        # In the interleaved sequence: positions 1, 4, 7, ... are state positions
        s_positions = torch.arange(1, 3 * K, 3)
        h_s = h[:, s_positions, :]  # [B, K, H]

        # Predict actions
        action_preds = self.action_head(h_s)  # [B, K, action_dim]
        return action_preds

    def get_action(
        self,
        returns_to_go: Tensor,  # [1, K, 1]
        states: Tensor,         # [1, K, state_dim]
        actions: Tensor,        # [1, K, action_dim]
    ) -> Tensor:
        """Single-step inference for online rollout. Returns [action_dim]."""
        action_preds = self.forward(returns_to_go, states, actions)
        return action_preds[0, -1]  # last timestep prediction
