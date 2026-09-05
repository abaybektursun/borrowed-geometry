"""S1: frozen slice + mean-pool + MLP head.

Inference path:
    image_uint8 → vision_tower → embed_vision → GemmaSlice(L_a..L_b) frozen
                  → mean-pool over T → MLP → action_chunk [H, 7]

Trained head checkpoint format: a torch.nn.Sequential with state_dict + config.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .base import BaseGemmaPolicy


class FrozenSlicePolicy(BaseGemmaPolicy):
    """The S1 floor strategy. Image-only BC. No instruction conditioning."""

    def __init__(
        self,
        checkpoint_path: str,
        model_dir: str,
        slice_start: int,
        slice_end: int,
        action_horizon: int = 10,
        action_dim: int = 7,
        device: str = "cuda",
    ):
        super().__init__(
            model_dir=model_dir, device=device,
            action_horizon=action_horizon, action_dim=action_dim,
        )
        # We don't use the language model for S1.
        self.discard_language_model()

        from src.backbone import GemmaSlice
        self.slice_start = slice_start
        self.slice_end = slice_end
        print(f"[policy/frozen-slice] loading GemmaSlice L{slice_start}-L{slice_end}")
        self.gemma = GemmaSlice(
            start=slice_start, end=slice_end, model_dir=model_dir,
        ).to(device)

        print(f"[policy/frozen-slice] loading MLP head from {checkpoint_path}")
        ckpt = torch.load(checkpoint_path, map_location=device)
        cfg = ckpt["config"]
        hidden_dim = cfg["hidden_dim"]
        head_action_dim = cfg["action_dim"]
        if head_action_dim != action_horizon * action_dim:
            print(f"[policy/frozen-slice] WARN: checkpoint action_dim={head_action_dim} "
                  f"!= H*7={action_horizon * action_dim}. Trusting checkpoint.")
            self.action_horizon = head_action_dim // action_dim

        first_w = ckpt["state_dict"]["0.weight"]
        feat_dim = first_w.shape[1]
        self.head = nn.Sequential(
            nn.Linear(feat_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=0.1),
            nn.Linear(hidden_dim, action_horizon * action_dim),
        ).to(device)
        self.head.load_state_dict(ckpt["state_dict"])
        self.head.eval()
        print(f"[policy/frozen-slice] ready (slice L{slice_start}-L{slice_end}, "
              f"head {feat_dim}->{hidden_dim}->{action_horizon * action_dim})")

    @torch.no_grad()
    def predict_chunk(
        self,
        image_uint8: np.ndarray,
        state: np.ndarray | None = None,
        instruction: str | None = None,
    ) -> np.ndarray:
        projected = self.encode_vision(image_uint8)        # [1, T_vis, 5376]
        h = self.gemma(projected)                          # [1, T_vis, 5376]
        pooled = h.float().mean(dim=1)                     # [1, 5376]
        flat = self.head(pooled)                           # [1, H*7]
        chunk = flat.view(self.action_horizon, self.action_dim).cpu().numpy()
        return np.clip(chunk, -1.0, 1.0).astype(np.float32)
