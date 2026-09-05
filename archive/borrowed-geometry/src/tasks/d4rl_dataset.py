"""D4RL offline dataset loader.

Loads HDF5 files (halfcheetah-medium-v2 etc.), segments into trajectories,
computes returns-to-go, and provides batched context windows for training.

No dependency on `d4rl` package — reads HDF5 directly.
"""

import os
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


class D4RLTrajectoryDataset(Dataset):
    """Loads D4RL HDF5, segments trajectories, provides (R, s, a) windows."""

    def __init__(
        self,
        data_path: str,
        context_length: int = 20,
        discount: float = 1.0,
    ):
        self.context_length = context_length
        self.discount = discount

        with h5py.File(data_path, "r") as f:
            observations = f["observations"][:]
            actions = f["actions"][:]
            rewards = f["rewards"][:]
            terminals = f["terminals"][:]
            timeouts = f["timeouts"][:] if "timeouts" in f else np.zeros_like(terminals)

        self.state_dim = observations.shape[1]
        self.action_dim = actions.shape[1]

        # Normalize states
        self.state_mean = observations.mean(axis=0)
        self.state_std = observations.std(axis=0) + 1e-6
        observations = (observations - self.state_mean) / self.state_std

        # Segment into trajectories
        done = np.logical_or(terminals, timeouts)
        episode_ends = np.where(done)[0] + 1

        self.trajectories = []
        start = 0
        for end in episode_ends:
            traj_obs = observations[start:end]
            traj_act = actions[start:end]
            traj_rew = rewards[start:end]

            # Compute returns-to-go (undiscounted by default, per DT)
            rtg = np.zeros_like(traj_rew)
            rtg[-1] = traj_rew[-1]
            for t in reversed(range(len(traj_rew) - 1)):
                rtg[t] = traj_rew[t] + discount * rtg[t + 1]

            self.trajectories.append({
                "observations": traj_obs.astype(np.float32),
                "actions": traj_act.astype(np.float32),
                "returns_to_go": rtg.astype(np.float32),
            })
            start = end

        # Handle any remaining data after last done
        if start < len(observations):
            traj_obs = observations[start:]
            traj_act = actions[start:]
            traj_rew = rewards[start:]
            rtg = np.zeros_like(traj_rew)
            rtg[-1] = traj_rew[-1]
            for t in reversed(range(len(traj_rew) - 1)):
                rtg[t] = traj_rew[t] + discount * rtg[t + 1]
            self.trajectories.append({
                "observations": traj_obs.astype(np.float32),
                "actions": traj_act.astype(np.float32),
                "returns_to_go": rtg.astype(np.float32),
            })

        # Build flat index: (traj_idx, start_in_traj) for sampling
        self.indices = []
        for i, traj in enumerate(self.trajectories):
            traj_len = len(traj["observations"])
            # Every valid starting position
            for t in range(traj_len):
                self.indices.append((i, t))

        print(f"D4RL dataset: {len(self.trajectories)} trajectories, "
              f"{len(self.indices)} windows, "
              f"state_dim={self.state_dim}, action_dim={self.action_dim}")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        traj_idx, start_t = self.indices[idx]
        traj = self.trajectories[traj_idx]
        traj_len = len(traj["observations"])

        K = self.context_length
        end_t = min(start_t + K, traj_len)
        actual_len = end_t - start_t

        # Extract window
        states = traj["observations"][start_t:end_t]
        actions = traj["actions"][start_t:end_t]
        rtg = traj["returns_to_go"][start_t:end_t]

        # Pad if shorter than K
        pad_len = K - actual_len
        if pad_len > 0:
            states = np.concatenate([
                np.zeros((pad_len, self.state_dim), dtype=np.float32),
                states
            ], axis=0)
            actions = np.concatenate([
                np.zeros((pad_len, self.action_dim), dtype=np.float32),
                actions
            ], axis=0)
            rtg = np.concatenate([
                np.zeros(pad_len, dtype=np.float32),
                rtg
            ], axis=0)

        # Mask: 1 for real tokens, 0 for padding
        mask = np.zeros(K, dtype=np.float32)
        mask[pad_len:] = 1.0

        return {
            "states": torch.from_numpy(states),            # [K, state_dim]
            "actions": torch.from_numpy(actions),           # [K, action_dim]
            "returns_to_go": torch.from_numpy(rtg[:, None]),  # [K, 1]
            "mask": torch.from_numpy(mask),                 # [K]
        }


# D4RL dataset URLs (rail.eecs.berkeley.edu)
D4RL_URLS = {
    "halfcheetah-medium-v2": "https://rail.eecs.berkeley.edu/datasets/offline_rl/gym_mujoco_v2/halfcheetah_medium-v2.hdf5",
    "hopper-medium-v2": "https://rail.eecs.berkeley.edu/datasets/offline_rl/gym_mujoco_v2/hopper_medium-v2.hdf5",
    "walker2d-medium-v2": "https://rail.eecs.berkeley.edu/datasets/offline_rl/gym_mujoco_v2/walker2d_medium-v2.hdf5",
}


def download_d4rl_dataset(env_name: str, data_dir: str = "data/d4rl") -> str:
    """Download D4RL HDF5 dataset if not present. Returns path."""
    os.makedirs(data_dir, exist_ok=True)
    filename = f"{env_name}.hdf5"
    filepath = os.path.join(data_dir, filename)
    if os.path.exists(filepath):
        print(f"Dataset already exists: {filepath}")
        return filepath

    url = D4RL_URLS[env_name]
    print(f"Downloading {env_name} from {url}...")
    import urllib.request
    urllib.request.urlretrieve(url, filepath)
    print(f"Downloaded to {filepath}")
    return filepath
