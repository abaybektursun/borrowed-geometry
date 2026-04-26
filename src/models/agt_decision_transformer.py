"""Advantage-Guided DT (AGT) on frozen Gemma backbone.

Augments GemmaDecisionTransformer with an advantage signal added to the
state-token embedding:
    A(s_t) = RTG(s_t) − V̂(s_t)
where V̂ is a frozen, pretrained state-value baseline (TD on offline data).

RTG channel preserved unchanged. Advantage is an additional conditioning
signal, not a replacement. Tests whether AGT-style method gains stack on
top of the borrowed-geometry substrate.
"""
import torch
import torch.nn as nn
from torch import Tensor

from ..walker2d.value_baseline import ValueBaseline
from .gemma_decision_transformer import GemmaDecisionTransformer


class AGTDecisionTransformer(GemmaDecisionTransformer):

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        context_length: int = 20,
        gemma_start: int = 24,
        gemma_end: int = 29,
        model_dir: str = "/home/ubuntu/models/gemma-4-31B",
        stats_path: str = "data/gemma_stats.pt",
        v_baseline_path: str = "data/walker2d_v_baseline.pt",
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

        ckpt = torch.load(v_baseline_path, weights_only=False, map_location="cpu")
        self.v_baseline = ValueBaseline(ckpt["state_dim"], ckpt["hidden"])
        self.v_baseline.load_state_dict(ckpt["state_dict"])
        for p in self.v_baseline.parameters():
            p.requires_grad = False
        self.v_baseline.eval()

        H = self.gemma.hidden_dim
        self.adv_embed = nn.Linear(1, H)

    def forward(
        self,
        returns_to_go: Tensor,
        states: Tensor,
        actions: Tensor,
        timesteps=None,
    ) -> Tensor:
        B, K = states.shape[0], states.shape[1]

        with torch.no_grad():
            v = self.v_baseline(states.float())  # [B, K]
        adv = (returns_to_go.squeeze(-1) - v).unsqueeze(-1)  # [B, K, 1]

        r_tokens = self.r_embed(returns_to_go)
        s_tokens = self.s_embed(states) + self.adv_embed(adv)
        a_tokens = self.a_embed(actions)

        tokens = torch.stack([r_tokens, s_tokens, a_tokens], dim=2)
        tokens = tokens.reshape(B, 3 * K, -1)

        positions = torch.arange(3 * K, device=tokens.device)
        tokens = tokens + self.pos_embed(positions)
        tokens = self.embed_ln(tokens)
        tokens = self.stats_matcher(tokens)

        h = self.gemma(tokens.float())
        h = h.float()

        s_positions = torch.arange(1, 3 * K, 3)
        h_s = h[:, s_positions, :]
        return self.action_head(h_s)
