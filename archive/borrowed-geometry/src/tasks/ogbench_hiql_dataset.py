"""OGBench dataset adapter for HIQL.

Extends the IQL dataset with hierarchical sampling:
  - tracks trajectory boundaries via terminals
  - samples k-step future state for subgoal training (g_low, high_targets)
  - mixes trajectory-end goals + final-task goals for value training

Per OGBench HIQL config:
  value_p_trajgoal=0.5  + geometric subgoal sampling
  actor_p_trajgoal=1.0  (always trajectory subgoals)
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from .ogbench_iql_dataset import OGBenchIQLDataset


class OGBenchHIQLDataset(Dataset):
    """HIQL training data.

    Per __getitem__, returns batch keys:
      states, actions, next_states, masks            — base transition
      g_value, rewards_value, masks_value            — value loss target (mixed traj/random goals)
      g_low                                          — k-step future state (low actor subgoal)
      g_high, high_targets                           — high actor target = future state, conditional on final goal
    """

    def __init__(
        self,
        dataset_name: str,
        subgoal_steps: int = 25,
        value_p_trajgoal: float = 0.5,
        value_geom_sample: bool = True,
        render_mode: str | None = None,
    ):
        # Reuse IQL dataset for env/data loading + state stats + final goal.
        self._iql = OGBenchIQLDataset(dataset_name, render_mode=render_mode)
        self.env = self._iql.env
        self.observations = self._iql.observations
        self.actions      = self._iql.actions
        self.rewards      = self._iql.rewards
        self.next_obs     = self._iql.next_obs
        self.terminals    = self._iql.terminals
        self.masks        = self._iql.masks
        self.state_dim    = self._iql.state_dim
        self.action_dim   = self._iql.action_dim
        self.state_mean   = self._iql.state_mean
        self.state_std    = self._iql.state_std
        self.goal         = self._iql.goal
        self.goal_dim     = self._iql.goal_dim
        self.goal_mean    = self._iql.goal_mean
        self.goal_std     = self._iql.goal_std

        self.subgoal_steps = subgoal_steps
        self.value_p_trajgoal = value_p_trajgoal
        self.value_geom_sample = value_geom_sample

        # Build trajectory boundaries: per-step "end_idx" = last index of the
        # trajectory containing this step. Used to clamp future-state sampling.
        N = len(self.observations)
        end_idx = np.empty(N, dtype=np.int64)
        # Walk backward: end_idx[i] = i if terminals[i] else end_idx[i+1]
        last_end = N - 1
        for i in range(N - 1, -1, -1):
            if self.terminals[i] > 0.5 or i == N - 1:
                last_end = i
            end_idx[i] = last_end
        self.end_idx = end_idx

        print(f"[ogbench-hiql] subgoal_steps={subgoal_steps} "
              f"value_p_trajgoal={value_p_trajgoal} "
              f"trajectories≈{int((self.terminals > 0.5).sum())}")

    def __len__(self):
        return len(self.observations)

    def _sample_future(self, idx: int, geom: bool) -> int:
        """Sample a future-state index in the same trajectory.

        geom=True:  geometric distribution over offsets, mean=subgoal_steps.
        geom=False: fixed offset = subgoal_steps (clipped to traj end).
        """
        end = int(self.end_idx[idx])
        if geom:
            # Geometric mean = 1/(1-p) → p = 1 / (1 + subgoal_steps)
            p = 1.0 / (1.0 + self.subgoal_steps)
            offset = int(np.random.geometric(p))
        else:
            offset = self.subgoal_steps
        return min(idx + offset, end)

    def _norm_state(self, x):
        return ((x - self.state_mean) / self.state_std).astype(np.float32)

    def _norm_goal(self, x):
        return ((x - self.goal_mean) / self.goal_std).astype(np.float32)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        s  = self._norm_state(self.observations[idx])
        sp = self._norm_state(self.next_obs[idx])

        # ---- Final goal (the singletask convention) ----
        g_final = self._norm_goal(self.goal)

        # ---- Value goal: mix of (a) k-step future state from trajectory, (b) final goal
        if np.random.random() < self.value_p_trajgoal:
            j = self._sample_future(idx, geom=self.value_geom_sample)
            g_value = self._norm_goal(self.observations[j])
            # Synthetic reward at trajectory-goal: -1 unless we ARE at j (terminal-like)
            # OGBench uses 0 if at goal-step else -1, mask = 1 except at goal.
            r_val = 0.0 if j == idx else -1.0
            m_val = 0.0 if j == idx else 1.0
        else:
            g_value = g_final
            r_val = float(self.rewards[idx])
            m_val = float(self.masks[idx])

        # ---- Low actor subgoal: always k-step future trajectory state ----
        j_lo = self._sample_future(idx, geom=False)  # OGBench: actor_geom_sample=False
        g_low = self._norm_state(self.observations[j_lo])  # subgoal in state-space

        # ---- High actor target: k-step future state; goal = final task goal ----
        j_hi = self._sample_future(idx, geom=False)
        high_target = self._norm_state(self.observations[j_hi])

        return {
            "states":         torch.from_numpy(s),
            "actions":        torch.from_numpy(self.actions[idx]),
            "next_states":    torch.from_numpy(sp),
            "masks":          torch.tensor(self.masks[idx], dtype=torch.float32),

            "g_value":        torch.from_numpy(g_value.astype(np.float32)),
            "rewards_value":  torch.tensor(r_val, dtype=torch.float32),
            "masks_value":    torch.tensor(m_val, dtype=torch.float32),

            "g_low":          torch.from_numpy(g_low),

            "g_high":         torch.from_numpy(g_final.astype(np.float32)),
            "high_targets":   torch.from_numpy(high_target),
        }
