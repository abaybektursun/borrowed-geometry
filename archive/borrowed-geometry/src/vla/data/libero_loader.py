"""LIBERO data loader via HuggingFace LeRobot.

Loads LIBERO-Spatial pick-place subset for P-Baseline training.

Reference: `lerobot/libero_spatial_image` (333 episodes × ~53k frames)
Schema (LeRobot v3 canonical):
  observation.images.image:        256x256x3 uint8 (agentview)
  observation.images.wrist_image:  256x256x3 uint8 (eye-in-hand)
  observation.state:               8-dim float (eef xyz, axis-angle, gripper qpos×2)
  action:                          7-dim float (6-DoF EE delta + gripper), Box(-1, 1)

Engineering pass: needs verification on Modal with actual HF dataset access.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import torch
from torch.utils.data import Dataset, IterableDataset


@dataclass
class LiberoSample:
    """One training sample = one action chunk window from one episode."""
    agentview: torch.Tensor      # [3, 256, 256] uint8 → bf16
    wrist: torch.Tensor          # [3, 256, 256] uint8 → bf16
    state: torch.Tensor          # [proprio_dim]
    action_chunk: torch.Tensor   # [chunk_len, 7] float in [-1, 1]
    task_id: int                 # 0..9 for LIBERO-Spatial 10 tasks


class LiberoDataset(IterableDataset):
    """Streaming LIBERO dataset.

    Streams from HuggingFace `lerobot/libero_spatial_image` (or aggregated
    `HuggingFaceVLA/libero`). Yields LiberoSample objects.

    SKELETON — actual implementation requires:
    - `datasets` library import
    - HF Datasets streaming with split selection
    - Frame-to-chunk windowing (action chunks of length `chunk_len`)
    - Image preprocessing (normalize, possibly resize)
    """

    def __init__(
        self,
        hf_dataset: str = "lerobot/libero_spatial_image",
        split: str = "train",
        chunk_len: int = 16,
        streaming: bool = True,
    ):
        super().__init__()
        self.hf_dataset = hf_dataset
        self.split = split
        self.chunk_len = chunk_len
        self.streaming = streaming

    def __iter__(self) -> Iterator[LiberoSample]:
        # TODO: implement.
        # 1. Load dataset via `datasets.load_dataset(self.hf_dataset, split=self.split, streaming=self.streaming)`
        # 2. Group frames by episode_index
        # 3. Slide windows of length chunk_len across each episode
        # 4. Yield LiberoSample per window
        raise NotImplementedError("Skeleton — wire up with HF datasets library")


def collate_libero(batch: list[LiberoSample]) -> dict[str, torch.Tensor]:
    """Collate LiberoSample list into batched tensors."""
    return {
        "agentview": torch.stack([s.agentview for s in batch]),
        "wrist": torch.stack([s.wrist for s in batch]),
        "state": torch.stack([s.state for s in batch]),
        "action_chunk": torch.stack([s.action_chunk for s in batch]),
        "task_id": torch.tensor([s.task_id for s in batch], dtype=torch.long),
    }


# Open engineering questions (resolve before training):
#
# Q1. Image preprocessing for Gemma 4 vision tower input:
#     - Resize 256x256 → vision-tower expected resolution?
#     - Normalize to [0, 1] or ImageNet stats or Gemma-specific?
#     - Tokenize via vision tower at load time or in model forward?
#
# Q2. Action chunk strategy:
#     - chunk_len = 10 (pi0.5 LeRobot default), 16, or 50?
#     - Stride 1 (overlapping) or stride=chunk_len (non-overlapping)?
#     - Affects effective epoch size: 53k frames × stride_factor → samples
#
# Q3. Multi-task batching:
#     - 10 LIBERO-Spatial tasks: mix in batches or sequential epochs?
#     - Task ID conditioning: one-hot embedding or text prompt?
#
# Q4. Streaming vs cached:
#     - HF streaming: low disk, network-bound (Modal HF cache helps)
#     - Pre-cache to Modal volume: faster epochs, ~5-10GB storage
#     - For first probe: streaming OK; for foundational training: cache
