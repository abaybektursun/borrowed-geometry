"""Generate expert demonstrations for MiniGrid-MultiRoom-N4-S5 via grid BFS.

Usage: python -m scripts.generate_minigrid_demos [--out data/minigrid_demos.pt]
       [--train-envs 200] [--test-envs 50] [--episodes-per-env 25]

Solver reads the full grid state, does BFS on (x, y, dir, door_states),
then converts the path to MiniGrid actions. Agent observations are the
partial 7x7 egocentric view.
"""
import argparse
from collections import deque
from pathlib import Path

import numpy as np
import torch


def make_env(seed):
    import gymnasium as gym
    import minigrid  # noqa: F401
    env = gym.make("MiniGrid-MultiRoom-N4-S5-v0", render_mode=None)
    env.reset(seed=seed)
    return env


def find_goal(env):
    """Find goal position in the grid."""
    from minigrid.core.world_object import Goal
    for x in range(env.unwrapped.grid.width):
        for y in range(env.unwrapped.grid.height):
            cell = env.unwrapped.grid.get(x, y)
            if isinstance(cell, Goal):
                return (x, y)
    return None


def find_doors(env):
    """Find all door positions and their initial states."""
    from minigrid.core.world_object import Door
    doors = {}
    for x in range(env.unwrapped.grid.width):
        for y in range(env.unwrapped.grid.height):
            cell = env.unwrapped.grid.get(x, y)
            if isinstance(cell, Door):
                doors[(x, y)] = cell.is_open
    return doors


def grid_bfs_solve(env):
    """BFS on (x, y, dir, frozenset_of_open_doors) to find action sequence."""
    from minigrid.core.constants import DIR_TO_VEC

    agent_pos = tuple(env.unwrapped.agent_pos)
    agent_dir = env.unwrapped.agent_dir
    goal_pos = find_goal(env)
    if goal_pos is None:
        return None

    doors = find_doors(env)
    door_positions = set(doors.keys())

    grid = env.unwrapped.grid
    W, H = grid.width, grid.height

    def is_passable(x, y, open_doors):
        if x < 0 or x >= W or y < 0 or y >= H:
            return False
        cell = grid.get(x, y)
        if cell is None:
            return True  # empty
        if cell.type == "goal":
            return True
        if cell.type == "door":
            return (x, y) in open_doors
        if cell.type == "floor":
            return True
        return False  # wall, etc.

    dir_vecs = {
        0: (1, 0),   # right
        1: (0, 1),   # down
        2: (-1, 0),  # left
        3: (0, -1),  # up
    }

    # State: (x, y, dir, frozenset of open door positions)
    init_open = frozenset(pos for pos, is_open in doors.items() if is_open)
    start = (agent_pos[0], agent_pos[1], agent_dir, init_open)

    queue = deque()
    queue.append((start, []))
    visited = {start}

    while queue:
        (x, y, d, open_doors), actions = queue.popleft()

        if (x, y) == goal_pos:
            return actions

        # Action 0: turn left
        new_d = (d - 1) % 4
        state = (x, y, new_d, open_doors)
        if state not in visited:
            visited.add(state)
            queue.append((state, actions + [0]))

        # Action 1: turn right
        new_d = (d + 1) % 4
        state = (x, y, new_d, open_doors)
        if state not in visited:
            visited.add(state)
            queue.append((state, actions + [1]))

        # Action 2: move forward
        dx, dy = dir_vecs[d]
        nx, ny = x + dx, y + dy
        if is_passable(nx, ny, open_doors):
            state = (nx, ny, d, open_doors)
            if state not in visited:
                visited.add(state)
                queue.append((state, actions + [2]))

        # Action 5: toggle (open door in front)
        dx, dy = dir_vecs[d]
        fx, fy = x + dx, y + dy
        if (fx, fy) in door_positions and (fx, fy) not in open_doors:
            new_open = open_doors | {(fx, fy)}
            state = (x, y, d, new_open)
            if state not in visited:
                visited.add(state)
                queue.append((state, actions + [5]))

    return None


def collect_trajectory(env_seed, actions):
    """Replay actions on fresh env, collect partial observations."""
    env = make_env(env_seed)
    obs, _ = env.reset(seed=env_seed)

    obs_list = [obs["image"].reshape(-1).astype(np.float32)]
    act_list = []

    for a in actions:
        act_list.append(a)
        obs, _, terminated, _, _ = env.step(a)
        if not terminated:
            obs_list.append(obs["image"].reshape(-1).astype(np.float32))

    env.close()
    return obs_list, act_list


def normalize_obs(obs_array):
    """Normalize MiniGrid obs channels to [0, 1]."""
    obs = obs_array.copy()
    for cell in range(49):
        base = cell * 3
        obs[..., base] /= 10.0      # object type (0-10)
        obs[..., base + 1] /= 5.0   # color (0-5)
        obs[..., base + 2] /= 3.0   # state (0-3)
    return obs


def generate_demos(seeds, episodes_per_env, label="train"):
    all_obs = []
    all_act = []
    all_lengths = []
    solved = 0
    failed = 0

    for i, seed in enumerate(seeds):
        env = make_env(seed)
        solution = grid_bfs_solve(env)
        env.close()

        if solution is None:
            failed += 1
            continue

        solved += 1
        for ep in range(episodes_per_env):
            obs_list, act_list = collect_trajectory(seed, solution)
            T = len(act_list)
            if T == 0:
                continue
            obs_arr = np.stack(obs_list[:T])
            obs_arr = normalize_obs(obs_arr)

            all_obs.append(torch.from_numpy(obs_arr))
            all_act.append(torch.tensor(act_list, dtype=torch.long))
            all_lengths.append(T)

        if (i + 1) % 20 == 0:
            print(f"  {label}: {i+1}/{len(seeds)} envs ({solved} solved, {failed} failed), "
                  f"{len(all_obs)} episodes")

    print(f"  {label} final: {solved}/{len(seeds)} solved, {failed} failed, "
          f"{len(all_obs)} episodes")

    if not all_lengths:
        raise RuntimeError(f"No demos generated for {label}!")

    max_T = max(all_lengths)
    N = len(all_obs)
    obs_tensor = torch.zeros(N, max_T, 147)
    act_tensor = torch.zeros(N, max_T, dtype=torch.long)
    len_tensor = torch.tensor(all_lengths, dtype=torch.long)

    for i in range(N):
        T = all_lengths[i]
        obs_tensor[i, :T] = all_obs[i]
        act_tensor[i, :T] = all_act[i]

    return {"obs": obs_tensor, "act": act_tensor, "lengths": len_tensor}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/minigrid_demos.pt")
    ap.add_argument("--train-envs", type=int, default=200)
    ap.add_argument("--test-envs", type=int, default=50)
    ap.add_argument("--episodes-per-env", type=int, default=25)
    args = ap.parse_args()

    train_seeds = list(range(args.train_envs))
    test_seeds = list(range(10000, 10000 + args.test_envs))

    print(f"Generating {args.train_envs} train envs x {args.episodes_per_env} episodes...")
    train_data = generate_demos(train_seeds, args.episodes_per_env, "train")
    print(f"  train: {train_data['obs'].shape[0]} episodes, max_T={train_data['obs'].shape[1]}")

    print(f"\nGenerating {args.test_envs} test envs x {args.episodes_per_env} episodes...")
    test_data = generate_demos(test_seeds, args.episodes_per_env, "test")
    print(f"  test: {test_data['obs'].shape[0]} episodes, max_T={test_data['obs'].shape[1]}")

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
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
