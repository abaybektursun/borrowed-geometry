"""Generate expert demonstrations for MiniGrid-MultiRoom-N4-S5 via BFS.

Usage: python -m scripts.generate_minigrid_demos [--out data/minigrid_demos.pt]
       [--train-envs 200] [--test-envs 50] [--episodes-per-env 25]

Solver uses full grid state (cheating) to find shortest path via BFS on
(position, direction) state space. Agent observations are the partial
7x7 egocentric view — the BC model sees only these.

Output: {
    "train": {"obs": [N, T, 147], "act": [N, T], "lengths": [N]},
    "test":  {"obs": [N, T, 147], "act": [N, T], "lengths": [N]},
    "meta": {"env_id": ..., "train_seeds": [...], "test_seeds": [...]}
}
"""
import argparse
from collections import deque
from copy import deepcopy
from pathlib import Path

import torch
import numpy as np


def make_env(seed):
    """Create MiniGrid-MultiRoom-N4-S5 with given seed."""
    import gymnasium as gym
    import minigrid  # noqa: F401 — registers envs
    env = gym.make("MiniGrid-MultiRoom-N4-S5-v0", render_mode=None)
    env.reset(seed=seed)
    return env


def bfs_solve(env):
    """BFS on (pos, dir) to find shortest action sequence to goal.

    Uses deepcopy to simulate steps — slow but correct for any MiniGrid env.
    Returns list of actions or None if unsolvable.
    """
    initial = deepcopy(env.unwrapped)
    start_key = (tuple(initial.agent_pos), initial.agent_dir)

    queue = deque()
    queue.append((initial, []))
    visited = {start_key}

    while queue:
        e, actions = queue.popleft()

        # Try actions: left(0), right(1), forward(2), toggle(5)
        for a in [2, 0, 1, 5]:  # forward first for BFS efficiency
            e_copy = deepcopy(e)
            obs, reward, terminated, truncated, info = e_copy.step(a)

            if terminated and reward > 0:
                return actions + [a]

            if terminated or truncated:
                continue

            key = (tuple(e_copy.agent_pos), e_copy.agent_dir)
            if key not in visited:
                visited.add(key)
                queue.append((e_copy, actions + [a]))

    return None


def collect_trajectory(env_seed, actions):
    """Replay actions on fresh env, collect partial observations."""
    env = make_env(env_seed)
    obs, _ = env.reset(seed=env_seed)

    obs_list = [obs["image"].flatten().astype(np.float32)]
    act_list = []

    for a in actions:
        act_list.append(a)
        obs, _, terminated, _, _ = env.step(a)
        if not terminated:
            obs_list.append(obs["image"].flatten().astype(np.float32))

    env.close()
    return obs_list, act_list


def normalize_obs(obs_array):
    """Normalize observation channels to [0, 1].

    MiniGrid image: 7x7x3 flattened to 147.
    Channel layout repeats (obj, color, state) for each cell.
    obj: 0-10 → /10, color: 0-5 → /5, state: 0-3 → /3.
    """
    obs = obs_array.copy()
    for cell in range(49):
        base = cell * 3
        obs[..., base] /= 10.0      # object type
        obs[..., base + 1] /= 5.0   # color
        obs[..., base + 2] /= 3.0   # state
    return obs


def generate_demos(seeds, episodes_per_env, label="train"):
    """Generate demos for a set of environment seeds."""
    all_obs = []
    all_act = []
    all_lengths = []
    failed_seeds = []

    for i, seed in enumerate(seeds):
        env = make_env(seed)
        solution = bfs_solve(env)
        env.close()

        if solution is None:
            failed_seeds.append(seed)
            continue

        # Collect multiple episodes from same env (same layout, same solution)
        for ep in range(episodes_per_env):
            obs_list, act_list = collect_trajectory(seed, solution)
            # obs_list has len(solution)+1 entries, act_list has len(solution)
            # We pair obs[t] with act[t]: predict action given observation
            T = len(act_list)
            obs_arr = np.stack(obs_list[:T])  # [T, 147]
            obs_arr = normalize_obs(obs_arr)

            all_obs.append(torch.from_numpy(obs_arr))
            all_act.append(torch.tensor(act_list, dtype=torch.long))
            all_lengths.append(T)

        if (i + 1) % 10 == 0:
            print(f"  {label}: {i+1}/{len(seeds)} envs done, "
                  f"{len(all_obs)} episodes, {len(failed_seeds)} failed")

    if failed_seeds:
        print(f"  {label}: {len(failed_seeds)} unsolvable seeds skipped: {failed_seeds[:10]}...")

    # Pad to max length
    max_T = max(all_lengths)
    N = len(all_obs)
    obs_tensor = torch.zeros(N, max_T, 147)
    act_tensor = torch.zeros(N, max_T, dtype=torch.long)
    len_tensor = torch.tensor(all_lengths, dtype=torch.long)

    for i in range(N):
        T = all_lengths[i]
        obs_tensor[i, :T] = all_obs[i]
        act_tensor[i, :T] = all_act[i]

    return {
        "obs": obs_tensor,
        "act": act_tensor,
        "lengths": len_tensor,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/minigrid_demos.pt")
    ap.add_argument("--train-envs", type=int, default=200)
    ap.add_argument("--test-envs", type=int, default=50)
    ap.add_argument("--episodes-per-env", type=int, default=25)
    args = ap.parse_args()

    train_seeds = list(range(args.train_envs))
    test_seeds = list(range(10000, 10000 + args.test_envs))

    print(f"Generating {args.train_envs} train envs × {args.episodes_per_env} episodes...")
    train_data = generate_demos(train_seeds, args.episodes_per_env, "train")
    print(f"  train: {train_data['obs'].shape[0]} episodes, "
          f"max_T={train_data['obs'].shape[1]}")

    print(f"Generating {args.test_envs} test envs × {args.episodes_per_env} episodes...")
    test_data = generate_demos(test_seeds, args.episodes_per_env, "test")
    print(f"  test: {test_data['obs'].shape[0]} episodes, "
          f"max_T={test_data['obs'].shape[1]}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "train": train_data,
        "test": test_data,
        "meta": {
            "env_id": "MiniGrid-MultiRoom-N4-S5-v0",
            "train_seeds": train_seeds,
            "test_seeds": test_seeds,
            "episodes_per_env": args.episodes_per_env,
        },
    }, out_path)
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
