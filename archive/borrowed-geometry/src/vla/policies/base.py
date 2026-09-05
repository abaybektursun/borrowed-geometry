"""Base policy interface for VLA extraction-Pareto strategies.

Every strategy reuses the Gemma 4 vision pipeline (vision tower + embed_vision
projector) up to the point where it diverges in HOW it processes vision tokens.
The base class loads Gemma's vision frontend once; subclasses add the slice /
LoRA / full-decoder forward and the action head.

Image preprocessing parity with training cache is enforced via
`processor.image_processor` so cached vision_tokens.pt features match what the
policy produces at eval time, byte-for-byte.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import torch
from PIL import Image


class VLAPolicy(ABC):
    """Abstract VLA policy. predict_chunk(image, state, instruction) → [H, 7]."""

    action_horizon: int
    action_dim: int

    @abstractmethod
    def predict_chunk(
        self,
        image_uint8: np.ndarray,
        state: np.ndarray | None = None,
        instruction: str | None = None,
    ) -> np.ndarray:
        """Image (H,W,3) uint8 [+ optional state + instruction] → [H, action_dim] in [-1, 1]."""
        ...


class BaseGemmaPolicy(VLAPolicy):
    """Shared Gemma 4 vision frontend.

    Loads the multimodal processor + vision_tower + embed_vision projector.
    Discards language_model (subclasses load their own slice / LoRA / etc).

    Provides `encode_vision(image_uint8) -> [1, T_vis, hidden_dim]` for
    subclasses to feed into their downstream forward.
    """

    def __init__(
        self,
        model_dir: str,
        device: str = "cuda",
        action_horizon: int = 10,
        action_dim: int = 7,
    ):
        from transformers import AutoModel, AutoProcessor
        self.device = device
        self.action_horizon = action_horizon
        self.action_dim = action_dim
        self.model_dir = model_dir

        print(f"[policy/base] loading Gemma 4 processor + vision frontend")
        self.processor = AutoProcessor.from_pretrained(model_dir)
        self._image_processor = getattr(
            self.processor, "image_processor", self.processor,
        )

        full_model = AutoModel.from_pretrained(
            model_dir, torch_dtype=torch.bfloat16, device_map=device,
        )
        self.vision_tower = full_model.vision_tower
        self.embed_vision = full_model.embed_vision
        # Keep language_model handle for subclasses that need text embed
        # (e.g. instruction conditioning). Subclasses decide whether to
        # delete it to save VRAM.
        self._full_model = full_model
        torch.cuda.empty_cache()

    def discard_language_model(self) -> None:
        """Free language_model VRAM if subclass doesn't need text embed."""
        if hasattr(self._full_model, "language_model"):
            del self._full_model.language_model
        torch.cuda.empty_cache()

    @torch.no_grad()
    def encode_vision(self, image_uint8: np.ndarray) -> torch.Tensor:
        """image_uint8 HxWx3 → [1, T_vis, hidden_dim] post-embed_vision."""
        img_pil = Image.fromarray(image_uint8)
        img_inputs = self._image_processor(images=[img_pil], return_tensors="pt")

        rename = {"image_position_ids": "pixel_position_ids"}
        keep = {"pixel_values", "pixel_position_ids"}
        moved = {}
        for k, v in img_inputs.items():
            if not torch.is_tensor(v):
                continue
            tk = rename.get(k, k)
            if tk not in keep:
                continue
            if k == "pixel_values":
                moved[tk] = v.to(self.device).to(torch.bfloat16)
            else:
                moved[tk] = v.to(self.device)

        vis = self.vision_tower(**moved)
        vis_t = vis.last_hidden_state if hasattr(vis, "last_hidden_state") else (
            vis[0] if isinstance(vis, tuple) else vis
        )
        projected = self.embed_vision(vis_t)
        if projected.dim() == 2:
            T = projected.shape[0]
            projected = projected.view(1, T, -1)
        return projected
