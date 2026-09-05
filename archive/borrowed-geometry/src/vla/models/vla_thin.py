"""ThinVLA — frozen Gemma slice + thin interface + FAST+ action head.

Skeleton / interface contract. Engineering pass needed once [R3 P-Baseline]
substrate band decision is final.

Architecture (canonical, single-band):

  vision tokens (Gemma 4 vision tower output)  ─┐
  state tokens  (linear projection of proprio) ─┤── concat ──┐
  action tokens (FAST+ embedding)              ─┘            │
                                                              ↓
                                         [GemmaSlice L24-L29 frozen]
                                                              ↓
                                                    last hidden state
                                                              ↓
                                               [linear → fast_vocab]
                                                              ↓
                                                    action token logits

Trainable parameters:
  - state encoder (linear ~proprio_dim → 5376):  small
  - action token embedding (~fast_vocab → 5376): ~fast_vocab × 5376
  - action head (linear 5376 → fast_vocab):       ~fast_vocab × 5376
  - (multi-tap variant): cross-band projection (10752 → 5376): ~58M

Frozen:
  - Native Gemma 4 vision tower
  - GemmaSlice (L24-L29 or L42-L47 or both)
  - FAST+ tokenizer (pre-trained, drop-in)

This is INTERFACE/SKELETON. Actual implementation pending [R3] P-Baseline
launch decision.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
from torch import Tensor


@dataclass
class ThinVLAConfig:
    """Configuration for ThinVLA model.

    Defaults updated 2026-05-19 after Phase 2 probe convergence:
      slice_start=37, slice_end=41 — L37-L41 5L variant (marginal sep_ratio
        winner over L36-L41 6L baseline)
      Alternative: 36-41 for full 6L (paper-cost-equivalent ~2.93B frozen)
    """
    # Substrate
    model_dir: str = "/vol/weights"
    slice_start: int = 37   # L37-L41 — 5L drop-L36 winner from P2.1b 5L sweep
    slice_end: int = 41
    # Multi-tap (None = single band). L0-L5 with L2.27 surprise head is candidate.
    second_slice_start: int | None = None
    second_slice_end: int | None = None
    # Dimensions
    hidden_dim: int = 5376
    proprio_dim: int = 8  # LIBERO: eef xyz (3) + axis-angle (3) + 2 gripper qpos
    fast_vocab_size: int = 1024  # FAST+ from `physical-intelligence/fast` (confirmed earlier research)
    # Action chunking — pi0.5 LeRobot eval uses n_action_steps=10; FAST+ default time_horizon=50
    action_chunk_len: int = 10
    # Multimodal projector name verified in P2.1 v7: Gemma 4 uses `embed_vision`
    multimodal_projector_attr: str = "embed_vision"
    # Image processor output keys (verified): pixel_values, image_position_ids, num_soft_tokens_per_image
    # Vision tower expects: pixel_values, pixel_position_ids (rename image_position_ids → pixel_position_ids)
    pixel_position_ids_rename: bool = True


class StateEncoder(nn.Module):
    """Linear projection: proprio_dim → hidden_dim."""

    def __init__(self, proprio_dim: int, hidden_dim: int):
        super().__init__()
        self.proj = nn.Linear(proprio_dim, hidden_dim)

    def forward(self, state: Tensor) -> Tensor:
        # state: [B, T_state, proprio_dim]
        return self.proj(state)


class ActionTokenEmbedding(nn.Module):
    """Embedding lookup for FAST+ action tokens."""

    def __init__(self, vocab_size: int, hidden_dim: int):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_dim)

    def forward(self, action_tokens: Tensor) -> Tensor:
        # action_tokens: [B, T_act] int
        return self.embed(action_tokens)


class ActionHead(nn.Module):
    """Linear → FAST+ vocab logits."""

    def __init__(self, hidden_dim: int, vocab_size: int):
        super().__init__()
        self.head = nn.Linear(hidden_dim, vocab_size)

    def forward(self, hidden: Tensor) -> Tensor:
        # hidden: [B, T, hidden_dim]
        return self.head(hidden)


class ThinVLA(nn.Module):
    """Frozen Gemma slice + thin trainable interface.

    SKELETON — wire up after [R3] P-Baseline substrate band decision.
    """

    def __init__(self, cfg: ThinVLAConfig):
        super().__init__()
        self.cfg = cfg
        from src.backbone import GemmaSlice
        # Single-band substrate
        self.substrate = GemmaSlice(
            start=cfg.slice_start,
            end=cfg.slice_end,
            model_dir=cfg.model_dir,
        )
        # If multi-tap, second slice
        if cfg.second_slice_start is not None and cfg.second_slice_end is not None:
            self.substrate2 = GemmaSlice(
                start=cfg.second_slice_start,
                end=cfg.second_slice_end,
                model_dir=cfg.model_dir,
            )
            # Projection 2*hidden → hidden
            self.cross_band_proj = nn.Linear(2 * cfg.hidden_dim, cfg.hidden_dim)
        else:
            self.substrate2 = None
            self.cross_band_proj = None

        self.state_enc = StateEncoder(cfg.proprio_dim, cfg.hidden_dim)
        self.action_embed = ActionTokenEmbedding(cfg.fast_vocab_size, cfg.hidden_dim)
        self.action_head = ActionHead(cfg.hidden_dim, cfg.fast_vocab_size)

        # TODO: vision encoder integration — load Gemma 4 native vision tower
        # self.vision = ...

    def forward(self, vision_tokens: Tensor, state: Tensor, action_tokens: Tensor) -> Tensor:
        """Forward pass.

        Args:
          vision_tokens: [B, T_vis, hidden_dim] from Gemma vision tower
          state: [B, T_state, proprio_dim]
          action_tokens: [B, T_act] int

        Returns:
          logits: [B, T_act, fast_vocab_size]
        """
        state_emb = self.state_enc(state)
        action_emb = self.action_embed(action_tokens)
        # Concatenate sequence: [vision | state | action]
        x = torch.cat([vision_tokens, state_emb, action_emb], dim=1)
        h1 = self.substrate(x)
        if self.substrate2 is not None:
            h2 = self.substrate2(x)
            h = self.cross_band_proj(torch.cat([h1, h2], dim=-1))
        else:
            h = h1
        # Action position outputs only
        T_prefix = vision_tokens.size(1) + state_emb.size(1)
        h_act = h[:, T_prefix:]
        logits = self.action_head(h_act)
        return logits


# STUB END.
# Once [R3] P-Baseline substrate band decision is final, implement:
#   - vision tower integration (load Gemma 4 native vision)
#   - data flow validation (T_vis, T_state, T_act consistency)
#   - loss computation (CE on FAST+ tokens)
#   - KI gradient routing (stop-grad on substrate from flow-matching loss
#     — only relevant if flow-matching action expert is used; baseline
#     just uses thin linear head + discrete CE)
