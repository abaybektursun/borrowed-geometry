"""GemmaIQL — Implicit Q-Learning with frozen Gemma slice as encoder.

Mirrors OGBench's reference GCIQL (impls/agents/gciql.py, JAX) in PyTorch:
  V(s, g):      expectile regression against Q-min
  Q(s, a, g):   TD(0); target = r + γ · masks · V(s', g)
  π(a | s, g):  AWR, log π weighted by exp(α · (Q - V))

Key design choice: frozen Gemma slice (e.g. L24 only, 488M params per
other agent's compression result) replaces the small MLP encoder used
by reference GCIQL. The (state, goal) / (state, action, goal) tuples
are projected to Gemma's hidden_dim (5376), passed through the frozen
slice, and the last-token hidden state is pooled as φ. V/Q/π heads
are tiny MLPs on φ.

Hyperparams from gciql.py:
  expectile=0.9, discount=0.99, tau=0.005, alpha=0.3 (AWR), batch=1024.

This module ONLY defines the agent + losses; training loop and Modal
wiring live elsewhere (src/train_iql_ogbench.py, infra/modal_app.py).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


@dataclass
class IQLConfig:
    expectile: float = 0.9
    discount: float = 0.99
    tau: float = 0.005          # soft target update rate
    alpha: float = 0.3          # AWR temperature, matches gciql.py reference
    awr_clip: float = 100.0     # exp(adv * alpha) cap to prevent overflow
    head_hidden: int = 512      # MLP hidden in V/Q/π heads
    head_depth: int = 2
    pi_log_std_min: float = -5.0
    pi_log_std_max: float = 2.0
    randomize_gemma: bool = False   # NC1 control: use random init instead of pretrained
    # NC2 control: use FrozenRandomTransformer (correct 1/sqrt(d_k), GPT-2 init).
    # Replaces GemmaSlice when True. Resolves Gemma's `attention_scaling=1.0`
    # one-hot-attention pathology that makes randomize_gemma a structurally
    # weak architecture-alone control. See paper App B.2.
    use_frt: bool = False
    frt_num_layers: int = 1
    frt_init_seed: int = 42


def _mlp(in_dim: int, out_dim: int, hidden: int, depth: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    d = in_dim
    for _ in range(depth):
        layers += [nn.Linear(d, hidden), nn.LayerNorm(hidden), nn.GELU()]
        d = hidden
    layers += [nn.Linear(d, out_dim)]
    return nn.Sequential(*layers)


class GemmaEncoder(nn.Module):
    """Encoder head — projectors + position emb + LN + (caller-provided shared
    frozen GemmaSlice + InputStatsMatcher). Each (V/Q/π) head gets its own
    projection + pos embed + LN, but all share the SAME frozen Gemma weights.
    """

    def __init__(
        self,
        shared_gemma,           # GemmaSlice — created once, passed in
        shared_stats_matcher,   # InputStatsMatcher — created once, passed in
        token_input_dims: list[int],
    ):
        super().__init__()
        self.gemma = shared_gemma
        self.stats_matcher = shared_stats_matcher
        self.hidden_dim = shared_gemma.hidden_dim

        self.projectors = nn.ModuleList(
            [nn.Linear(d, self.hidden_dim) for d in token_input_dims]
        )
        self.pos_embed = nn.Embedding(max(8, len(token_input_dims)), self.hidden_dim)
        self.embed_ln = nn.LayerNorm(self.hidden_dim)

    def forward(self, *token_features: Tensor) -> Tensor:
        if len(token_features) != len(self.projectors):
            raise ValueError(
                f"got {len(token_features)} tokens, expected {len(self.projectors)}"
            )
        toks = [proj(feat) for proj, feat in zip(self.projectors, token_features)]
        h = torch.stack(toks, dim=1)                               # [B, T, H]
        pos = torch.arange(h.shape[1], device=h.device)
        h = h + self.pos_embed(pos)
        h = self.embed_ln(h)
        h = self.stats_matcher(h)
        h = self.gemma(h.float())
        return h[:, -1, :].float()                                  # last-token pool


class GemmaIQL(nn.Module):
    """IQL agent with frozen Gemma encoder.

    Three encoders share the same frozen Gemma backbone but each have
    independent projection layers (per OGBench reference impl: V, Q, π
    each have their own GCEncoder). To save params, we reuse the gemma
    backbone via shared reference; only the projectors + heads differ.
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        goal_dim: int,
        cfg: IQLConfig | None = None,
        gemma_start: int = 24,
        gemma_end: int = 24,
        model_dir: str = "/vol/weights",
        stats_path: str = "data/gemma_stats.pt",
    ):
        super().__init__()
        self.cfg = cfg or IQLConfig()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.goal_dim = goal_dim

        # ONE shared frozen backbone + ONE shared stats matcher. Built ONCE.
        from ..backbone import GemmaSlice, InputStatsMatcher, FrozenRandomTransformer
        cfg_eff = cfg or IQLConfig()
        randomize = bool(cfg_eff.__dict__.get("randomize_gemma", False))
        use_frt   = bool(cfg_eff.__dict__.get("use_frt", False))
        if use_frt:
            # NC2: FrozenRandomTransformer with correct 1/sqrt(d_k) attention.
            # Matches Gemma's hidden_dim (5376) and FFN width (21504) so
            # downstream encoder code is unchanged.
            self.shared_gemma = FrozenRandomTransformer(
                hidden_dim=5376,
                num_layers=int(cfg_eff.__dict__.get("frt_num_layers", 1)),
                nhead=32,
                dim_feedforward=21504,
                init_std=0.02,
                init_seed=int(cfg_eff.__dict__.get("frt_init_seed", 42)),
            )
        else:
            self.shared_gemma = GemmaSlice(
                start=gemma_start, end=gemma_end, model_dir=model_dir,
                randomize=randomize,
            )
        stats = torch.load(stats_path, weights_only=False, map_location="cpu")
        self.shared_stats_matcher = InputStatsMatcher(
            stats["mean_ref"], stats["std_ref"],
        )

        # Three head-specific encoders sharing the backbone.
        self.enc_v = GemmaEncoder(
            self.shared_gemma, self.shared_stats_matcher,
            token_input_dims=[state_dim, goal_dim],
        )
        self.enc_q = GemmaEncoder(
            self.shared_gemma, self.shared_stats_matcher,
            token_input_dims=[state_dim, goal_dim, action_dim],
        )
        self.enc_pi = GemmaEncoder(
            self.shared_gemma, self.shared_stats_matcher,
            token_input_dims=[state_dim, goal_dim],
        )

        H = self.enc_v.hidden_dim

        # Heads.
        self.v_head = _mlp(H, 1, self.cfg.head_hidden, self.cfg.head_depth)
        self.q1_head = _mlp(H, 1, self.cfg.head_hidden, self.cfg.head_depth)
        self.q2_head = _mlp(H, 1, self.cfg.head_hidden, self.cfg.head_depth)
        self.pi_head = _mlp(H, 2 * action_dim, self.cfg.head_hidden, self.cfg.head_depth)

        # Targets for Q (Polyak-averaged copies).
        self.q1_target = _mlp(H, 1, self.cfg.head_hidden, self.cfg.head_depth)
        self.q2_target = _mlp(H, 1, self.cfg.head_hidden, self.cfg.head_depth)
        self.q1_target.load_state_dict(self.q1_head.state_dict())
        self.q2_target.load_state_dict(self.q2_head.state_dict())
        for p in self.q1_target.parameters(): p.requires_grad_(False)
        for p in self.q2_target.parameters(): p.requires_grad_(False)

    # ---- forward helpers ----
    def value(self, state: Tensor, goal: Tensor) -> Tensor:
        return self.v_head(self.enc_v(state, goal)).squeeze(-1)

    def q(self, state: Tensor, action: Tensor, goal: Tensor) -> tuple[Tensor, Tensor]:
        phi = self.enc_q(state, goal, action)
        return self.q1_head(phi).squeeze(-1), self.q2_head(phi).squeeze(-1)

    def q_target(self, state: Tensor, action: Tensor, goal: Tensor) -> tuple[Tensor, Tensor]:
        phi = self.enc_q(state, goal, action)
        return self.q1_target(phi).squeeze(-1), self.q2_target(phi).squeeze(-1)

    def pi(self, state: Tensor, goal: Tensor) -> torch.distributions.Distribution:
        phi = self.enc_pi(state, goal)
        out = self.pi_head(phi)
        mean, log_std = out.chunk(2, dim=-1)
        log_std = log_std.clamp(self.cfg.pi_log_std_min, self.cfg.pi_log_std_max)
        return torch.distributions.Normal(mean, log_std.exp())

    # ---- losses ----
    def value_loss(self, batch: dict) -> Tensor:
        with torch.no_grad():
            q1t, q2t = self.q_target(batch["states"], batch["actions"], batch["goals"])
            q_target = torch.minimum(q1t, q2t)
        v = self.value(batch["states"], batch["goals"])
        diff = q_target - v
        weight = torch.where(diff > 0, self.cfg.expectile, 1.0 - self.cfg.expectile)
        return (weight * diff.pow(2)).mean()

    def critic_loss(self, batch: dict) -> Tensor:
        with torch.no_grad():
            v_next = self.value(batch["next_states"], batch["goals"])
            q_target = batch["rewards"] + self.cfg.discount * batch["masks"] * v_next
        q1, q2 = self.q(batch["states"], batch["actions"], batch["goals"])
        return ((q1 - q_target).pow(2) + (q2 - q_target).pow(2)).mean()

    def actor_loss(self, batch: dict) -> Tensor:
        with torch.no_grad():
            v = self.value(batch["states"], batch["goals"])
            q1, q2 = self.q(batch["states"], batch["actions"], batch["goals"])
            adv = torch.minimum(q1, q2) - v
            weight = torch.exp(adv * self.cfg.alpha).clamp(max=self.cfg.awr_clip)
        dist = self.pi(batch["states"], batch["goals"])
        # Sum log-prob over action dims, weight by AWR.
        log_prob = dist.log_prob(batch["actions"]).sum(dim=-1)
        return -(weight * log_prob).mean()

    def soft_update_targets(self) -> None:
        with torch.no_grad():
            for p, pt in zip(self.q1_head.parameters(), self.q1_target.parameters()):
                pt.data.mul_(1 - self.cfg.tau).add_(p.data, alpha=self.cfg.tau)
            for p, pt in zip(self.q2_head.parameters(), self.q2_target.parameters()):
                pt.data.mul_(1 - self.cfg.tau).add_(p.data, alpha=self.cfg.tau)

    @torch.no_grad()
    def sample_action(self, state: Tensor, goal: Tensor, deterministic: bool = True) -> Tensor:
        dist = self.pi(state, goal)
        return dist.mean if deterministic else dist.sample()
