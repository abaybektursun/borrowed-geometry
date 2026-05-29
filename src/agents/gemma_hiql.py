"""GemmaHIQL — Hierarchical IQL with frozen Gemma slice as encoder.

Mirrors OGBench's reference HIQL (impls/agents/hiql.py, JAX) in PyTorch.
Hierarchical decomposition: high actor proposes subgoals (k-step future
states), low actor reaches them. Three networks share a frozen Gemma
backbone via per-head input projectors.

Networks:
  V(s, g):           expectile regression on TD target r + γ·V_t(s', g)
  high_actor(s, g):  AWR-trained policy over future-state subgoals;
                     adv = V(future_state, g_final) − V(s, g_final),
                     log-prob = log p(future_state | s, g_final)
  low_actor(s, sub): AWR-trained policy over actions;
                     adv = V(s', sub) − V(s, sub),
                     log-prob = log π(action | s, subgoal)

For simplicity (vs OGBench reference), we use raw future-state vectors
as subgoals — no learned goal_rep latent. This trades sample efficiency
for code simplicity. Can iterate later.

Hyperparams from OGBench HIQL config:
  expectile=0.7, low_alpha=3.0, high_alpha=3.0, subgoal_steps=10 or 25.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
from torch import Tensor

from .gemma_iql import _mlp, GemmaEncoder


@dataclass
class HIQLConfig:
    expectile: float = 0.7              # OGBench HIQL default (vs IQL's 0.9)
    discount: float = 0.99
    tau: float = 0.005                  # target V soft update
    low_alpha: float = 3.0              # AWR temp for low actor
    high_alpha: float = 1.0             # AWR temp for high actor (LOWERED from 3.0)
    awr_clip: float = 100.0
    subgoal_steps: int = 25
    head_hidden: int = 512
    head_depth: int = 2
    # TIGHTER bounds (was -5/2): prevents log_prob from going to ±∞ on 40-dim Normal
    pi_log_std_min: float = -1.0
    pi_log_std_max: float = 1.0
    randomize_gemma: bool = False


class GemmaHIQL(nn.Module):
    """HIQL agent with frozen Gemma encoder shared across V / low_actor / high_actor.

    Subgoals are raw future-state vectors (dim = state_dim, == goal_dim
    for OGBench singletask convention). high_actor outputs Normal over
    state-space; low_actor outputs Normal over action-space.
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        goal_dim: int,
        cfg: HIQLConfig | None = None,
        gemma_start: int = 24,
        gemma_end: int = 24,
        model_dir: str = "/vol/weights",
        stats_path: str = "data/gemma_stats.pt",
    ):
        super().__init__()
        self.cfg = cfg or HIQLConfig()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.goal_dim = goal_dim

        from ..backbone import GemmaSlice, InputStatsMatcher
        randomize = self.cfg.randomize_gemma
        self.shared_gemma = GemmaSlice(
            start=gemma_start, end=gemma_end, model_dir=model_dir,
            randomize=randomize,
        )
        stats = torch.load(stats_path, weights_only=False, map_location="cpu")
        self.shared_stats_matcher = InputStatsMatcher(
            stats["mean_ref"], stats["std_ref"],
        )

        # Three encoders (own projectors, shared frozen Gemma + stats).
        self.enc_v = GemmaEncoder(
            self.shared_gemma, self.shared_stats_matcher,
            token_input_dims=[state_dim, goal_dim],
        )
        # low actor: takes (state, subgoal=future_state). Subgoal lives in state-space.
        self.enc_lo = GemmaEncoder(
            self.shared_gemma, self.shared_stats_matcher,
            token_input_dims=[state_dim, state_dim],
        )
        # high actor: takes (state, final_goal). Outputs distribution over future-state.
        self.enc_hi = GemmaEncoder(
            self.shared_gemma, self.shared_stats_matcher,
            token_input_dims=[state_dim, goal_dim],
        )

        H = self.enc_v.hidden_dim

        # Heads.
        self.v_head     = _mlp(H, 1, self.cfg.head_hidden, self.cfg.head_depth)
        self.v_target   = _mlp(H, 1, self.cfg.head_hidden, self.cfg.head_depth)
        # low actor: (mean, log_std) over action_dim
        self.lo_head    = _mlp(H, 2 * action_dim, self.cfg.head_hidden, self.cfg.head_depth)
        # high actor: (mean, log_std) over state-space (subgoal lives here)
        self.hi_head    = _mlp(H, 2 * state_dim,  self.cfg.head_hidden, self.cfg.head_depth)

        self.v_target.load_state_dict(self.v_head.state_dict())
        for p in self.v_target.parameters():
            p.requires_grad_(False)

    # ---- forward helpers ----
    def value(self, state: Tensor, goal: Tensor) -> Tensor:
        return self.v_head(self.enc_v(state, goal)).squeeze(-1)

    @torch.no_grad()
    def value_t(self, state: Tensor, goal: Tensor) -> Tensor:
        return self.v_target(self.enc_v(state, goal)).squeeze(-1)

    def low_actor_dist(self, state: Tensor, subgoal: Tensor) -> torch.distributions.Distribution:
        out = self.lo_head(self.enc_lo(state, subgoal))
        mean, log_std = out.chunk(2, dim=-1)
        log_std = log_std.clamp(self.cfg.pi_log_std_min, self.cfg.pi_log_std_max)
        return torch.distributions.Normal(mean, log_std.exp())

    def high_actor_dist(self, state: Tensor, goal: Tensor) -> torch.distributions.Distribution:
        out = self.hi_head(self.enc_hi(state, goal))
        mean, log_std = out.chunk(2, dim=-1)
        log_std = log_std.clamp(self.cfg.pi_log_std_min, self.cfg.pi_log_std_max)
        return torch.distributions.Normal(mean, log_std.exp())

    # ---- losses ----
    def value_loss(self, batch: dict) -> Tensor:
        """Expectile regression on TD target r + γ·mask·V_t(s', g_value).

        OGBench HIQL uses a fraction of trajectory-goal sampling for
        value_p_trajgoal=0.5 and geometric subgoal_steps. We pass the
        appropriately-sampled g_value in the batch.
        """
        with torch.no_grad():
            v_next_t = self.value_t(batch["next_states"], batch["g_value"])
            v_target = batch["rewards_value"] + self.cfg.discount * batch["masks_value"] * v_next_t
        v = self.value(batch["states"], batch["g_value"])
        diff = v_target - v
        weight = torch.where(diff > 0, self.cfg.expectile, 1.0 - self.cfg.expectile)
        return (weight * diff.pow(2)).mean()

    def low_actor_loss(self, batch: dict) -> Tensor:
        """AWR over actions: max E[exp(α·adv) · log π(a | s, sub)]
        where adv = V(s', sub) − V(s, sub) and sub is k-step future state.
        """
        with torch.no_grad():
            v_s = self.value(batch["states"], batch["g_low"])
            v_next = self.value(batch["next_states"], batch["g_low"])
            adv = v_next - v_s
            weight = torch.exp(self.cfg.low_alpha * adv).clamp(max=self.cfg.awr_clip)
        dist = self.low_actor_dist(batch["states"], batch["g_low"])
        log_prob = dist.log_prob(batch["actions"]).sum(dim=-1)
        return -(weight * log_prob).mean()

    def high_actor_loss(self, batch: dict) -> Tensor:
        """AWR over future-state subgoals.
        Target = future-state (k steps ahead in trajectory).
        adv = V(future_state, g_final) − V(s, g_final).
        log-prob = log p(future_state | s, g_final).
        """
        with torch.no_grad():
            v_s = self.value(batch["states"], batch["g_high"])
            v_target = self.value(batch["high_targets"], batch["g_high"])
            adv = v_target - v_s
            weight = torch.exp(self.cfg.high_alpha * adv).clamp(max=self.cfg.awr_clip)
        dist = self.high_actor_dist(batch["states"], batch["g_high"])
        log_prob = dist.log_prob(batch["high_targets"]).sum(dim=-1)
        return -(weight * log_prob).mean()

    def soft_update_targets(self) -> None:
        with torch.no_grad():
            for p, pt in zip(self.v_head.parameters(), self.v_target.parameters()):
                pt.data.mul_(1 - self.cfg.tau).add_(p.data, alpha=self.cfg.tau)

    @torch.no_grad()
    def sample_action(self, state: Tensor, goal: Tensor, deterministic: bool = True) -> Tensor:
        """Hierarchical inference:
        1. high_actor(s, g_final) → subgoal (state-space)
        2. low_actor(s, subgoal) → action
        """
        d_hi = self.high_actor_dist(state, goal)
        subgoal = d_hi.mean if deterministic else d_hi.sample()
        d_lo = self.low_actor_dist(state, subgoal)
        return d_lo.mean if deterministic else d_lo.sample()
