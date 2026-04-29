"""OGBench dataset adapter for IQL — transition format (s, a, r, s', g, mask).

Differs from `ogbench_dataset.py` (DT format which uses windowed RTG sequences).
For IQL: random sampling of single transitions; goal-conditioning via fixed
singletask goal (env.cur_goal_xy or fallback chain).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset


class OGBenchIQLDataset(Dataset):
    """Single-transition (s, a, r, s', g, mask) sampling from OGBench."""

    def __init__(self, dataset_name: str):
        import ogbench
        print(f"[ogbench-iql] make_env_and_datasets({dataset_name!r}, compact_dataset=False)")
        # compact_dataset=False gives next_observations directly.
        self.env, train_ds, _val = ogbench.make_env_and_datasets(
            dataset_name, compact_dataset=False,
        )

        print(f"[ogbench-iql] dataset keys: {sorted(train_ds.keys())}")

        self.observations  = np.asarray(train_ds["observations"],   dtype=np.float32)
        self.actions       = np.asarray(train_ds["actions"],        dtype=np.float32)
        self.rewards       = np.asarray(train_ds["rewards"],        dtype=np.float32).reshape(-1)
        self.next_obs      = np.asarray(train_ds["next_observations"], dtype=np.float32)
        self.terminals     = np.asarray(train_ds["terminals"]).reshape(-1).astype(np.float32)
        self.masks         = 1.0 - self.terminals
        # 'masks' field if dataset provides; else derive from terminals.
        if "masks" in train_ds:
            self.masks = np.asarray(train_ds["masks"], dtype=np.float32).reshape(-1)

        self.state_dim  = self.observations.shape[1]
        self.action_dim = self.actions.shape[1]

        # State stats for normalization.
        self.state_mean = self.observations.mean(axis=0).astype(np.float32)
        self.state_std  = (self.observations.std(axis=0) + 1e-6).astype(np.float32)

        # Goal — singletask convention: env exposes the fixed task goal.
        self.goal = self._fetch_goal()
        self.goal_dim = self.goal.shape[0]

        # Goal stats: fixed scalar; normalize as (g - 0) / 1 for now.
        self.goal_mean = np.zeros_like(self.goal, dtype=np.float32)
        self.goal_std  = np.ones_like(self.goal, dtype=np.float32)

        print(
            f"[ogbench-iql] {len(self.observations)} transitions, "
            f"state_dim={self.state_dim}  action_dim={self.action_dim}  "
            f"goal_dim={self.goal_dim}  reward[min/max]=[{self.rewards.min():.2f}, {self.rewards.max():.2f}]  "
            f"mean_reward={self.rewards.mean():.4f}"
        )

    def _fetch_goal(self) -> np.ndarray:
        env = self.env
        env.reset(seed=0)
        for attr in (
            "cur_goal_xy",       # locomaze (antmaze): xy
            "_cur_goal_ob",      # manipspace (cube/scene): full goal-observation
            "cur_goal_pos", "task_goal", "cur_goal", "_goal",
            "goal", "cur_goal_state",
        ):
            target = env
            while True:
                if hasattr(target, attr):
                    val = getattr(target, attr)
                    if val is not None and not callable(val):
                        arr = np.asarray(val, dtype=np.float32).reshape(-1)
                        if arr.size > 0:
                            print(f"[ogbench-iql] fetched goal via env.{attr} (shape={arr.shape})")
                            return arr
                if hasattr(target, "unwrapped") and target.unwrapped is not target:
                    target = target.unwrapped
                else:
                    break
        attrs = sorted(a for a in dir(env.unwrapped) if "goal" in a.lower())
        raise RuntimeError(
            f"OGBench env has no usable goal attribute. unwrapped type: "
            f"{type(env.unwrapped).__name__}, goal-like attrs: {attrs}"
        )

    def __len__(self):
        return len(self.observations)

    def __getitem__(self, idx):
        s  = (self.observations[idx] - self.state_mean) / self.state_std
        sp = (self.next_obs[idx]      - self.state_mean) / self.state_std
        return {
            "states":      torch.from_numpy(s.astype(np.float32)),
            "actions":     torch.from_numpy(self.actions[idx]),
            "rewards":     torch.tensor(self.rewards[idx], dtype=torch.float32),
            "next_states": torch.from_numpy(sp.astype(np.float32)),
            "goals":       torch.from_numpy(((self.goal - self.goal_mean) / self.goal_std).astype(np.float32)),
            "masks":       torch.tensor(self.masks[idx], dtype=torch.float32),
        }
