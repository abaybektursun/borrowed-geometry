"""Pong behavior cloning task — offline BC from RAM observations.

Loads pre-collected Pong trajectories and samples (state, RTG) → action
windows for Decision-Transformer-style training.

Data format (.pt file):
    observations: [N, 128] uint8   — Atari RAM bytes
    actions:      [N] long         — action indices (0-5)
    rewards:      [N] float32      — per-step rewards
    episode_ends: [n_ep] long      — cumulative end indices
"""
import random

import torch
from torch import Tensor

from .task import TaskBatch


class PongBCTask:
    input_dim = 129   # 128 RAM bytes normalised + 1 return-to-go
    output_dim = 6    # 6 discrete Pong actions

    def __init__(self, data_path: str):
        data = torch.load(data_path, weights_only=False)
        self.obs = data["observations"]       # [N, 128] uint8
        self.actions = data["actions"]         # [N] long
        self.rewards = data["rewards"]         # [N] float32
        ep_ends = data["episode_ends"].tolist()

        # Build episode (start, end) pairs
        self.episodes = []
        prev = 0
        for end in ep_ends:
            if end - prev >= 2:
                self.episodes.append((prev, end))
            prev = end

        # Precompute return-to-go per episode
        self.rtg = torch.zeros_like(self.rewards)
        for start, end in self.episodes:
            running = 0.0
            for t in range(end - 1, start - 1, -1):
                running += self.rewards[t].item()
                self.rtg[t] = running

        self.rtg_scale = 21.0  # Pong max possible return

    def sample(self, batch_size: int, length: int, seed: int) -> TaskBatch:
        K = length
        rng = random.Random(seed)

        inputs = torch.zeros(batch_size, K, self.input_dim)
        targets = torch.zeros(batch_size, K, dtype=torch.long)
        mask = torch.ones(batch_size, K)

        valid = [(s, e) for s, e in self.episodes if (e - s) >= K]
        if not valid:
            valid = self.episodes

        for b in range(batch_size):
            s, e = rng.choice(valid)
            ep_len = e - s
            max_start = max(0, ep_len - K)
            offset = rng.randint(0, max_start)
            actual_K = min(K, ep_len - offset)

            idx = s + offset
            obs = self.obs[idx:idx + actual_K].float() / 255.0
            rtg = self.rtg[idx:idx + actual_K] / self.rtg_scale

            inputs[b, :actual_K, :128] = obs
            inputs[b, :actual_K, 128] = rtg
            targets[b, :actual_K] = self.actions[idx:idx + actual_K]

            if actual_K < K:
                mask[b, actual_K:] = 0.0

        return TaskBatch(inputs=inputs, targets=targets, mask=mask, length=length)
