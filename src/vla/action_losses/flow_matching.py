"""Conditional flow matching head — Pi π0 / π0.5 recipe.

For each training example:
    t ~ Uniform[0, 1]
    z ~ N(0, I)                         noise, same shape as action target
    x_t = (1 - t) * z + t * a_target    linear interpolation
    v_target = a_target - z             velocity from noise to target
    v_pred = head(features, x_t, t)
    loss = MSE(v_pred, v_target)

At inference, integrate velocity from noise to action over N steps (Euler ODE):
    x_0 = z (noise)
    for k in [0, 1, ..., N-1]:
        t_k = k / N
        x_{k+1} = x_k + (1/N) * head(features, x_k, t_k)
    return x_N

Why this beats MSE for VLA:
    - Generative: can sample multiple plausible trajectories
    - No mode-averaging pathology (MSE forces predicting a single point)
    - Pi-validated at production scale (π0, π0.5 hit 90%+ LIBERO success)
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


def _sinusoidal_time_embed(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Standard sinusoidal time embedding. t shape [B], output [B, dim]."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=t.device).float() / max(half - 1, 1)
    )
    args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)         # [B, half]
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)  # [B, dim]
    if emb.shape[-1] < dim:                                      # odd dim → pad zeros
        emb = nn.functional.pad(emb, (0, dim - emb.shape[-1]))
    return emb


class FlowMatchingHead(nn.Module):
    """Conditional flow matching velocity predictor.

    Velocity network: MLP that takes [features ; time_embed ; flat_action] →
    flat_action-shaped velocity. Wide-and-shallow to keep param count modest;
    Pi's expert is ~300M but small-data regression shows the head is rarely
    the bottleneck once features are good.
    """

    def __init__(
        self,
        feature_dim: int,
        action_horizon: int,
        action_dim: int = 7,
        hidden_dim: int = 1024,
        time_embed_dim: int = 128,
        num_layers: int = 3,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.action_horizon = action_horizon
        self.action_dim = action_dim
        self.flat_action_dim = action_horizon * action_dim
        self.time_embed_dim = time_embed_dim

        self.time_mlp = nn.Sequential(
            nn.Linear(time_embed_dim, time_embed_dim),
            nn.SiLU(),
            nn.Linear(time_embed_dim, time_embed_dim),
        )

        in_dim = feature_dim + time_embed_dim + self.flat_action_dim
        layers: list[nn.Module] = []
        d_in = in_dim
        for _ in range(num_layers):
            layers += [nn.Linear(d_in, hidden_dim), nn.SiLU()]
            if dropout > 0:
                layers.append(nn.Dropout(p=dropout))
            d_in = hidden_dim
        layers.append(nn.Linear(hidden_dim, self.flat_action_dim))
        self.velocity_net = nn.Sequential(*layers)

    def velocity(
        self,
        features: torch.Tensor,    # [B, F]
        x_t: torch.Tensor,         # [B, H, action_dim]
        t: torch.Tensor,           # [B, 1] in [0, 1]
    ) -> torch.Tensor:
        """→ [B, H, action_dim] velocity prediction"""
        B = features.size(0)
        t_sin = _sinusoidal_time_embed(t.squeeze(-1), self.time_embed_dim)
        t_emb = self.time_mlp(t_sin)
        x_flat = x_t.reshape(B, -1).to(features.dtype)
        inp = torch.cat([features, t_emb.to(features.dtype), x_flat], dim=-1)
        v_flat = self.velocity_net(inp)
        return v_flat.view(B, self.action_horizon, self.action_dim)

    def training_loss(
        self,
        features: torch.Tensor,    # [B, F] fp32
        target: torch.Tensor,      # [B, H*action_dim] flat
    ) -> torch.Tensor:
        B = features.size(0)
        target_chunk = target.view(B, self.action_horizon, self.action_dim).float()
        t = torch.rand(B, 1, device=features.device)
        t_expand = t.view(B, 1, 1)
        noise = torch.randn_like(target_chunk)
        x_t = (1 - t_expand) * noise + t_expand * target_chunk
        v_target = target_chunk - noise
        v_pred = self.velocity(features, x_t, t)
        return nn.functional.mse_loss(v_pred, v_target)

    @torch.no_grad()
    def sample(
        self,
        features: torch.Tensor,     # [B, F]
        num_steps: int = 10,
    ) -> torch.Tensor:
        """Euler-integrate from noise to action chunk."""
        B = features.size(0)
        x = torch.randn(
            B, self.action_horizon, self.action_dim,
            device=features.device, dtype=torch.float32,
        )
        dt = 1.0 / num_steps
        for k in range(num_steps):
            t = torch.full((B, 1), k * dt, device=features.device)
            v = self.velocity(features, x, t)
            x = x + dt * v
        return x  # [B, H, action_dim]
