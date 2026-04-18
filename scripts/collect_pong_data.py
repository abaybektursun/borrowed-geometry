#!/usr/bin/env python3
"""Collect mixed-quality Pong trajectories for offline BC.

Uses a ball-tracking heuristic (70%) mixed with random actions (30%)
to produce a diverse dataset.  No RL training required.

Usage:
    python scripts/collect_pong_data.py --output data/pong_data.pt --episodes 2000
"""
import argparse
import time

import gymnasium as gym
import numpy as np
import torch


def heuristic_action(ram: np.ndarray) -> int:
    """Simple ball-tracking heuristic using Pong RAM addresses."""
    ball_y = int(ram[54])
    paddle_y = int(ram[51])
    if ball_y > paddle_y + 4:
        return 3   # DOWN (LEFT in ALE)
    elif ball_y < paddle_y - 4:
        return 2   # UP (RIGHT in ALE)
    return 0       # NOOP


def collect(n_episodes: int, epsilon: float, seed: int) -> dict:
    import ale_py
    gym.register_envs(ale_py)
    env = gym.make("ALE/Pong-v5", obs_type="ram")
    rng = np.random.RandomState(seed)

    all_obs, all_actions, all_rewards = [], [], []
    ep_ends = []
    total = 0
    scores = []
    t0 = time.time()

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=int(seed + ep))
        done = False
        score = 0.0

        while not done:
            if rng.random() < epsilon:
                action = int(rng.randint(0, 6))
            else:
                action = heuristic_action(obs)

            all_obs.append(obs.copy())
            all_actions.append(action)

            obs, reward, terminated, truncated, _ = env.step(action)
            all_rewards.append(float(reward))
            score += reward
            total += 1
            done = terminated or truncated

        ep_ends.append(total)
        scores.append(score)

        if (ep + 1) % 100 == 0:
            elapsed = time.time() - t0
            print(
                f"ep {ep+1}/{n_episodes}  "
                f"avg_score(last100)={np.mean(scores[-100:]):.1f}  "
                f"total={total:,}  {elapsed:.0f}s"
            )

    env.close()

    return {
        "observations": torch.tensor(np.array(all_obs), dtype=torch.uint8),
        "actions": torch.tensor(np.array(all_actions), dtype=torch.long),
        "rewards": torch.tensor(np.array(all_rewards), dtype=torch.float32),
        "episode_ends": torch.tensor(ep_ends, dtype=torch.long),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="data/pong_data.pt")
    ap.add_argument("--episodes", type=int, default=2000)
    ap.add_argument("--epsilon", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    data = collect(args.episodes, args.epsilon, args.seed)
    n = data["observations"].shape[0]
    torch.save(data, args.output)
    print(f"Saved {n:,} transitions ({len(data['episode_ends'])} episodes) to {args.output}")
