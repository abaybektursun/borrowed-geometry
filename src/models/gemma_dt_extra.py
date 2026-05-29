"""GemmaDT + extra trainable bottleneck residual MLP (NC3 control).

Adds a residual bottleneck `h ← h + W_up(GELU(W_down(h)))` after the
frozen Gemma backbone, before the action head. Tests whether AGT's gain
comes from the advantage signal or just from the few extra trainable
parameters that AGT introduces (V̂ + adv_embed).

Bottleneck dim = 12 → ~134K extra trainable params (matches V̂'s ~70K
within an order of magnitude). W_up initialized to zero so the block
starts as identity and the optimizer can grow it as needed.
"""
import torch.nn as nn
from torch import Tensor

from .gemma_decision_transformer import GemmaDecisionTransformer


class GemmaDTExtra(GemmaDecisionTransformer):

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        context_length: int = 20,
        gemma_start: int = 24,
        gemma_end: int = 29,
        model_dir: str = "/home/ubuntu/models/gemma-4-31B",
        stats_path: str = "data/gemma_stats.pt",
        bottleneck: int = 12,
    ):
        super().__init__(
            state_dim=state_dim,
            action_dim=action_dim,
            context_length=context_length,
            gemma_start=gemma_start,
            gemma_end=gemma_end,
            model_dir=model_dir,
            stats_path=stats_path,
        )
        H = self.gemma.hidden_dim
        self.extra_block = nn.Sequential(
            nn.Linear(H, bottleneck),
            nn.GELU(),
            nn.Linear(bottleneck, H),
        )
        nn.init.zeros_(self.extra_block[2].weight)
        nn.init.zeros_(self.extra_block[2].bias)

    def forward(
        self,
        returns_to_go: Tensor,
        states: Tensor,
        actions: Tensor,
        timesteps=None,
    ) -> Tensor:
        import torch
        B, K = states.shape[0], states.shape[1]

        r_tokens = self.r_embed(returns_to_go)
        s_tokens = self.s_embed(states)
        a_tokens = self.a_embed(actions)
        tokens = torch.stack([r_tokens, s_tokens, a_tokens], dim=2).reshape(B, 3 * K, -1)

        positions = torch.arange(3 * K, device=tokens.device)
        tokens = tokens + self.pos_embed(positions)
        tokens = self.embed_ln(tokens)
        tokens = self.stats_matcher(tokens)

        h = self.gemma(tokens.float()).float()
        h = h + self.extra_block(h)

        s_positions = torch.arange(1, 3 * K, 3)
        h_s = h[:, s_positions, :]
        return self.action_head(h_s)
