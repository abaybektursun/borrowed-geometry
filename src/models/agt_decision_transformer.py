"""Advantage-Guided DT (AGT) on frozen Gemma backbone.

Augments GemmaDecisionTransformer with an advantage signal added to the
state-token embedding.

Train mode:
    A_train(s_t) = (RTG_t − V̂(s_t)) / adv_scale
where RTG_t is the empirical remaining return and V̂ is a frozen,
pretrained MC state-value baseline. Distribution: roughly N(0, 1) after
scaling by adv_scale ≈ σ(RTG).

Eval mode:
    A_eval = target_advantage / adv_scale  (constant scalar broadcast)
A target-advantage hyperparam is used at inference instead of deriving A
from the running target_return. This avoids the train/eval distribution
shift that destroys the policy when target_return overshoots the offline
return distribution (verified failure: norm=-0.3 across 20K-iter train
when adv was derived from RTG at eval).

RTG channel preserved unchanged in both modes. Advantage is an additional
conditioning signal, not a replacement.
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
        target_advantage: float = 1500.0,
        adv_scale: float = 1000.0,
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

        self.target_advantage = float(target_advantage)
        self.adv_scale = float(adv_scale)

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

        if self.training:
            with torch.no_grad():
                v = self.v_baseline(states.float())  # [B, K]
            adv = (returns_to_go.squeeze(-1) - v).unsqueeze(-1) / self.adv_scale
        else:
            adv = torch.full(
                (B, K, 1),
                self.target_advantage / self.adv_scale,
                device=states.device,
                dtype=states.dtype,
            )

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
