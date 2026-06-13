"""DDPM-style diffusion head — Octo / Diffusion Policy recipe.

Like flow matching, predicts a residual (here: the noise that was added),
not the next-step action directly. Differences vs flow matching:
    - Discrete noise schedule (n_train_steps fixed at init)
    - Variance-preserving forward process (alpha_bar_t schedule, cosine)
    - Predicts epsilon (noise) rather than velocity
    - Sampling uses DDIM for fewer steps at inference

Loss:
    t ~ Uniform[0, n_train_steps)
    eps ~ N(0, I)
    x_t = sqrt(alpha_bar_t) * a_target + sqrt(1 - alpha_bar_t) * eps
    eps_pred = head(features, x_t, t)
    loss = MSE(eps_pred, eps)
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from .flow_matching import _sinusoidal_time_embed


def _cosine_alpha_bar(n_steps: int, s: float = 0.008) -> torch.Tensor:
    """Cosine noise schedule per Nichol & Dhariwal 2021."""
    t = torch.arange(n_steps + 1, dtype=torch.float32) / n_steps
    f = torch.cos(((t + s) / (1 + s)) * math.pi / 2) ** 2
    alpha_bar = f / f[0]
    return alpha_bar.clamp(min=1e-9, max=0.9999)


class DiffusionHead(nn.Module):
    """DDPM with cosine schedule + DDIM sampling."""

    def __init__(
        self,
        feature_dim: int,
        action_horizon: int,
        action_dim: int = 7,
        hidden_dim: int = 1024,
        time_embed_dim: int = 128,
        num_layers: int = 3,
        n_train_steps: int = 100,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.action_horizon = action_horizon
        self.action_dim = action_dim
        self.flat_action_dim = action_horizon * action_dim
        self.time_embed_dim = time_embed_dim
        self.n_train_steps = n_train_steps

        alpha_bar = _cosine_alpha_bar(n_train_steps)
        self.register_buffer("alpha_bar", alpha_bar)            # [T+1]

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
        self.eps_net = nn.Sequential(*layers)

    def _predict_eps(
        self,
        features: torch.Tensor,    # [B, F]
        x_t: torch.Tensor,         # [B, H, action_dim]
        t_norm: torch.Tensor,      # [B, 1] in [0, 1]
    ) -> torch.Tensor:
        B = features.size(0)
        t_sin = _sinusoidal_time_embed(t_norm.squeeze(-1), self.time_embed_dim)
        t_emb = self.time_mlp(t_sin)
        x_flat = x_t.reshape(B, -1).to(features.dtype)
        inp = torch.cat([features, t_emb.to(features.dtype), x_flat], dim=-1)
        eps_flat = self.eps_net(inp)
        return eps_flat.view(B, self.action_horizon, self.action_dim)

    def training_loss(
        self,
        features: torch.Tensor,    # [B, F]
        target: torch.Tensor,      # [B, H*action_dim]
    ) -> torch.Tensor:
        B = features.size(0)
        target_chunk = target.view(B, self.action_horizon, self.action_dim).float()
        t = torch.randint(
            1, self.n_train_steps + 1, (B,),
            device=features.device,
        )
        alpha_bar_t = self.alpha_bar[t].view(B, 1, 1)
        eps = torch.randn_like(target_chunk)
        x_t = alpha_bar_t.sqrt() * target_chunk + (1 - alpha_bar_t).sqrt() * eps
        t_norm = (t.float() / self.n_train_steps).view(B, 1)
        eps_pred = self._predict_eps(features, x_t, t_norm)
        return nn.functional.mse_loss(eps_pred, eps)

    @torch.no_grad()
    def sample(
        self,
        features: torch.Tensor,     # [B, F]
        num_steps: int = 20,        # DDIM steps; few-shot vs full n_train_steps
    ) -> torch.Tensor:
        """DDIM sampling: deterministic noise removal, fewer steps."""
        B = features.size(0)
        x = torch.randn(
            B, self.action_horizon, self.action_dim,
            device=features.device, dtype=torch.float32,
        )
        timesteps = torch.linspace(
            self.n_train_steps, 1, num_steps + 1, device=features.device,
        ).long()
        for i in range(num_steps):
            t = timesteps[i]
            t_next = timesteps[i + 1]
            t_norm = torch.full((B, 1), t.item() / self.n_train_steps,
                                device=features.device)
            eps_pred = self._predict_eps(features, x, t_norm)
            a_t = self.alpha_bar[t]
            a_next = self.alpha_bar[t_next]
            # DDIM update: x0_pred = (x - sqrt(1-a_t) * eps) / sqrt(a_t)
            x0_pred = (x - (1 - a_t).sqrt() * eps_pred) / a_t.sqrt()
            x = a_next.sqrt() * x0_pred + (1 - a_next).sqrt() * eps_pred
        return x
