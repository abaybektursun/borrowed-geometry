"""SmolVLAStudent → run_libero_eval-compatible policy adapter.

run_libero_eval (src/vla/eval_libero.py) calls policy.predict_chunk(
image_uint8, state=..., instruction=...) and expects a numpy [H, 7] chunk.

This adapter wraps a trained SmolVLAStudent checkpoint and provides that
API, doing batch-of-1 SmolVLA select_action under the hood, then
unpadding action [chunk, 32] -> [chunk, 7].
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from src.vla.policies.base import VLAPolicy
from src.vla.distill.student import SmolVLAStudent


class SmolVLADistillPolicy(VLAPolicy):
    """Loads V1 or V2 SmolVLA checkpoint, exposes predict_chunk for run_libero_eval."""

    def __init__(
        self,
        checkpoint_path: str,
        action_dim: int = 7,
        action_horizon: int = 10,
        device: str = "cuda",
        image_key: str = "observation.images.image",
    ):
        self.device = device
        self.action_dim = action_dim
        self.action_horizon = action_horizon
        self.image_key = image_key
        # Slice info is unused for this policy; satisfy run_libero_eval probe.
        self.slice_start = -1
        self.slice_end = -1

        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        self.config = ckpt.get("config", {})
        chunk_size = int(self.config.get("chunk_size", action_horizon))
        self.chunk_size = chunk_size
        stats = ckpt.get("dataset_stats")

        self.student = SmolVLAStudent(
            "lerobot/smolvla_base", dataset_stats=stats,
            action_dim=action_dim, state_dim=8,
        )
        self.student.policy.config.chunk_size = chunk_size
        self.student.policy.config.n_action_steps = chunk_size
        self.student.policy.load_state_dict(ckpt["policy"])
        self.student.eval()
        self.student.to(device)

        cfg = self.student.policy.config
        self.max_action_dim = int(cfg.max_action_dim)
        self.max_state_dim = int(cfg.max_state_dim)
        print(f"[policy] loaded {checkpoint_path} chunk={chunk_size} "
              f"max_action_dim={self.max_action_dim} "
              f"max_state_dim={self.max_state_dim}")

    @torch.no_grad()
    def predict_chunk(
        self, image_uint8: np.ndarray,
        state: np.ndarray | None = None,
        instruction: str | None = None,
    ) -> np.ndarray:
        """Returns action chunk [chunk_size, action_dim] in numpy."""
        img = torch.from_numpy(image_uint8.astype(np.float32) / 255.0)
        img = img.permute(2, 0, 1).unsqueeze(0).to(self.device)  # [1, 3, H, W]

        # Pad state to max_state_dim
        s = np.zeros(self.max_state_dim, dtype=np.float32)
        if state is not None:
            s[:len(state)] = state
        state_t = torch.from_numpy(s).unsqueeze(0).to(self.device)

        instr = instruction or ""
        lang_ids, lang_mask = self.student.tokenize_tasks([instr], self.device)
        batch = {
            "observation.state": state_t,
            "task": [instr],
            "observation.language.tokens":         lang_ids,
            "observation.language.attention_mask": lang_mask,
        }
        for k in (
            "observation.images.camera1",
            "observation.images.camera2",
            "observation.images.camera3",
        ):
            batch[k] = img
        # get_action_chunk returns full chunk in one denoise pass.
        chunk = self.student.get_action_chunk(batch)
        # Shape: [1, chunk_size, action_feature.shape[0]] (cropped to action_dim
        # inside _get_action_chunk).
        return chunk[0].detach().cpu().numpy().astype(np.float32)
