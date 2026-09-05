"""Proper-schema policy: full Gemma 4 forward up to L_a-1 → slice L_a..L_b → pool → MSE head.

Schema per [V32]:
    text = f"<|image|>{instruction}"
    processor(text, images=[img]) → expanded input_ids with 256 image soft tokens
    full Gemma 4 forward → hidden_states[L_a - 1]
    GemmaSlice(L_a..L_b) forward → hidden_states[L_b]
    pool over image / text / all positions
    MSEHead → action chunk [H, 7]

Loads checkpoint produced by `src/vla/train_proper.py`.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from .base import BaseGemmaPolicy


SOFT_TOKEN_ID = 258880  # `<|image|>` per [V32]


class ProperSchemaPolicy(BaseGemmaPolicy):
    """Schema-correct policy matching train_proper.py inference pipeline."""

    def __init__(
        self,
        checkpoint_path: str,
        model_dir: str,
        slice_start: int,
        slice_end: int,
        pool_mode: str = "image",
        action_horizon: int = 8,
        action_dim: int = 7,
        device: str = "cuda",
    ):
        super().__init__(
            model_dir=model_dir, device=device,
            action_horizon=action_horizon, action_dim=action_dim,
        )
        # KEEP language_model — we need full forward up to L_a-1.
        # vision_tower + embed_vision are still on self via parent.
        self.full_model = self._full_model
        self.full_model.eval()

        from src.backbone import GemmaSlice
        self.slice_start = slice_start
        self.slice_end = slice_end
        self.pool_mode = pool_mode
        print(f"[policy/proper] loading GemmaSlice L{slice_start}-L{slice_end}")
        self.slice = GemmaSlice(
            start=slice_start, end=slice_end, model_dir=model_dir,
        ).to(device)

        print(f"[policy/proper] loading checkpoint {checkpoint_path}")
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        cfg = ckpt["config"]
        H_dim = cfg["hidden_dim"]
        head_h = ckpt["head_state"]["net.0.weight"].shape[0]
        action_h = cfg["action_horizon"]
        action_d = cfg["action_dim"]
        self.action_horizon = action_h
        self.action_dim = action_d
        from src.vla.action_losses.mse import MSEHead
        self.head = MSEHead(
            feature_dim=H_dim,
            action_horizon=action_h,
            action_dim=action_d,
            hidden_dim=head_h,
        ).to(device)
        self.head.load_state_dict(ckpt["head_state"])
        self.head.eval()
        print(f"[policy/proper] ready (slice L{slice_start}-L{slice_end}, "
              f"pool={pool_mode}, head feat={H_dim}→{head_h}→{action_h * action_d})")

    @torch.no_grad()
    def predict_chunk(
        self,
        image_uint8: np.ndarray,
        state: np.ndarray | None = None,
        instruction: str | None = None,
    ) -> np.ndarray:
        img_pil = Image.fromarray(image_uint8)
        text = f"<|image|>{instruction or ''}"
        inputs = self.processor(text=text, images=[img_pil], return_tensors="pt")
        moved = {}
        for k, v in inputs.items():
            if torch.is_tensor(v):
                moved[k] = v.to(self.device)
                if k == "pixel_values":
                    moved[k] = moved[k].to(torch.bfloat16)

        out = self.full_model(**moved, output_hidden_states=True)
        pre_slice = out.hidden_states[self.slice_start - 1]    # [1, T, H]
        sliced = self.slice(pre_slice.float())                  # [1, T, H]

        ids = moved["input_ids"][0]                             # [T]
        if self.pool_mode == "image":
            mask = ids == SOFT_TOKEN_ID
        elif self.pool_mode == "text":
            mask = ids != SOFT_TOKEN_ID
        else:  # "all"
            mask = torch.ones_like(ids, dtype=torch.bool)
        mask = mask.unsqueeze(0).to(self.device)                # [1, T]

        m = mask.to(sliced.dtype).unsqueeze(-1)
        pooled = (sliced * m).sum(dim=1) / m.sum(dim=1).clamp_min(1e-6)
        pooled = pooled.float()                                 # [1, H]
        flat = self.head(pooled)                                # [1, H*7]
        chunk = flat.view(self.action_horizon, self.action_dim).cpu().numpy()
        return np.clip(chunk, -1.0, 1.0).astype(np.float32)
