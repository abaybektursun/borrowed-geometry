"""OGBench offline dataset loader.

Wraps ``ogbench.make_env_and_datasets``. Yields the same trajectory format
``D4RLTrajectoryDataset`` exposes — (R, s, a) windows of length K — so the
downstream DT training loop is unchanged.

State observations are concatenated with the env's fixed goal (singletask
variants only): effective_state = state || goal. Goal is pulled from the
env at construction.

No try/except: missing dataset keys fail loud. Defensive printing only.
"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset


def _segment_trajectories(rewards, terminals, valids):
    """Return list of (start, end) trajectory boundaries.

    OGBench convention: ``valids`` marks transitions belonging to a real
    trajectory; trajectory ends at the last valid index before a 0 in
    ``valids`` OR at a True in ``terminals``. Defensive: if ``valids`` is
    None, fall back to ``terminals`` only.
    """
    n = len(rewards)
    bounds = []
    start = 0
    for t in range(n):
        is_term = bool(terminals[t]) if terminals is not None else False
        is_invalid_next = (
            valids is not None and t + 1 < n and not bool(valids[t + 1])
        )
        if is_term or is_invalid_next or t == n - 1:
            bounds.append((start, t + 1))
            start = t + 1
    return bounds


class OGBenchTrajectoryDataset(Dataset):
    """Loads OGBench dataset, segments trajectories, provides (R, s, a) windows.

    For singletask envs the env's fixed goal is concatenated to every state.
    State + goal are jointly normalized using dataset stats.
    """

    def __init__(
        self,
        dataset_name: str,
        context_length: int = 20,
        discount: float = 1.0,
        compact_dataset: bool = True,
    ):
        import ogbench

        self.dataset_name = dataset_name
        self.context_length = context_length
        self.discount = discount

        print(f"[ogbench] make_env_and_datasets({dataset_name!r})")
        self.env, train_ds, _val = ogbench.make_env_and_datasets(
            dataset_name,
            compact_dataset=compact_dataset,
        )

        print(f"[ogbench] dataset keys: {sorted(train_ds.keys())}")
        for k, v in train_ds.items():
            arr = np.asarray(v)
            print(f"[ogbench]   {k}: shape={arr.shape} dtype={arr.dtype}")

        observations = np.asarray(train_ds["observations"], dtype=np.float32)
        actions = np.asarray(train_ds["actions"], dtype=np.float32)
        rewards = np.asarray(train_ds["rewards"], dtype=np.float32).reshape(-1)
        terminals = np.asarray(train_ds["terminals"]).reshape(-1)
        valids = (
            np.asarray(train_ds["valids"]).reshape(-1)
            if "valids" in train_ds else None
        )

        print(
            f"[ogbench] reward stats: min={rewards.min():.3f} "
            f"max={rewards.max():.3f} mean={rewards.mean():.3f}"
        )
        print(f"[ogbench] terminals sum: {int(terminals.sum())}")

        # Pull fixed goal from env.
        goal = self._fetch_goal()
        print(f"[ogbench] goal vector shape={goal.shape}: {goal[:6]}...")

        # State augmentation: concat goal to every observation.
        n = observations.shape[0]
        goals_arr = np.broadcast_to(goal[None, :], (n, goal.shape[0])).astype(np.float32)
        states = np.concatenate([observations, goals_arr], axis=-1)

        self.raw_state_dim = observations.shape[1]
        self.goal_dim = goal.shape[0]
        self.state_dim = states.shape[1]
        self.action_dim = actions.shape[1]

        # Joint normalization across (state || goal).
        self.state_mean = states.mean(axis=0)
        self.state_std = states.std(axis=0) + 1e-6
        states = (states - self.state_mean) / self.state_std

        # Goal alone — used at eval to construct rolling state || goal.
        self.goal = goal.astype(np.float32)

        # Segment.
        bounds = _segment_trajectories(rewards, terminals, valids)
        print(f"[ogbench] segmented {len(bounds)} trajectories")

        self.trajectories = []
        for (s, e) in bounds:
            traj_obs = states[s:e]
            traj_act = actions[s:e]
            traj_rew = rewards[s:e]
            rtg = np.zeros_like(traj_rew)
            rtg[-1] = traj_rew[-1]
            for t in reversed(range(len(traj_rew) - 1)):
                rtg[t] = traj_rew[t] + discount * rtg[t + 1]
            self.trajectories.append({
                "observations": traj_obs.astype(np.float32),
                "actions": traj_act.astype(np.float32),
                "returns_to_go": rtg.astype(np.float32),
            })

        # Quantile log on RTG distribution.
        all_rtg = np.concatenate([t["returns_to_go"] for t in self.trajectories])
        q = np.quantile(all_rtg, [0.01, 0.5, 0.99])
        print(
            f"[ogbench] RTG quantiles  q01={q[0]:.2f}  q50={q[1]:.2f}  "
            f"q99={q[2]:.2f}  (target_return at eval should match q99 region)"
        )

        # Flat sampling index.
        self.indices = []
        for i, traj in enumerate(self.trajectories):
            for t in range(len(traj["observations"])):
                self.indices.append((i, t))

        print(
            f"[ogbench] dataset: {len(self.trajectories)} traj, "
            f"{len(self.indices)} windows, state_dim={self.state_dim} "
            f"(raw={self.raw_state_dim}, goal={self.goal_dim}), "
            f"action_dim={self.action_dim}"
        )

    def _fetch_goal(self) -> np.ndarray:
        """Pull the fixed goal vector from a singletask env.

        OGBench locomaze stores it as ``env.unwrapped.cur_goal_xy``
        (2-d xy). Confirmed against ogbench/locomaze/maze.py master.
        Earlier ``task_goal`` / ``cur_goal`` are kept as fallbacks for
        version drift.
        """
        env = self.env
        env.reset()
        for attr in ("cur_goal_xy", "task_goal", "cur_goal", "goal", "_goal"):
            target = env
            # walk through all .unwrapped layers, looking for the attr
            while True:
                if hasattr(target, attr):
                    val = getattr(target, attr)
                    if val is not None and not callable(val):
                        print(f"[ogbench] fetched goal via env.{attr} (after .unwrapped chain)")
                        return np.asarray(val, dtype=np.float32).reshape(-1)
                if hasattr(target, "unwrapped") and target.unwrapped is not target:
                    target = target.unwrapped
                else:
                    break
        # No standard attribute — bail loudly with the env type info.
        attrs_dump = sorted(a for a in dir(env.unwrapped) if not a.startswith("_") and "goal" in a.lower())
        raise RuntimeError(
            f"OGBench env exposed no goal attribute. env type: {type(env).__name__}, "
            f"unwrapped: {type(env.unwrapped).__name__}, "
            f"goal-related attrs on unwrapped: {attrs_dump}"
        )

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        traj_idx, start_t = self.indices[idx]
        traj = self.trajectories[traj_idx]
        traj_len = len(traj["observations"])

        K = self.context_length
        end_t = min(start_t + K, traj_len)
        actual_len = end_t - start_t

        states = traj["observations"][start_t:end_t]
        actions = traj["actions"][start_t:end_t]
        rtg = traj["returns_to_go"][start_t:end_t]

        pad_len = K - actual_len
        if pad_len > 0:
            states = np.concatenate([
                np.zeros((pad_len, self.state_dim), dtype=np.float32),
                states,
            ], axis=0)
            actions = np.concatenate([
                np.zeros((pad_len, self.action_dim), dtype=np.float32),
                actions,
            ], axis=0)
            rtg = np.concatenate([
                np.zeros(pad_len, dtype=np.float32),
                rtg,
            ], axis=0)

        mask = np.zeros(K, dtype=np.float32)
        mask[pad_len:] = 1.0

        return {
            "states": torch.from_numpy(states),
            "actions": torch.from_numpy(actions),
            "returns_to_go": torch.from_numpy(rtg[:, None]),
            "mask": torch.from_numpy(mask),
        }
