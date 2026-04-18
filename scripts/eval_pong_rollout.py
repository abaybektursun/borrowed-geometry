#!/usr/bin/env python3
"""Evaluate BC model via actual Pong environment rollouts.

Loads a trained model, runs 100 episodes in ALE/Pong-v5,
reports average game score.

Usage:
    python scripts/eval_pong_rollout.py \
        --config configs/POL_A5_pong_s42.yaml \
        --checkpoint results/POL_A5_pong/42/checkpoint.pt \
        --episodes 100 --device cuda
"""
import argparse
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import yaml

from src.task import TaskBatch
from src.train import build_model


@torch.no_grad()
def rollout(model, n_episodes: int, target_return: float, device: str):
    import ale_py
    gym.register_envs(ale_py)
    env = gym.make("ALE/Pong-v5", obs_type="ram")
    K = 30  # context window
    rtg_scale = 21.0
    scores = []

    for ep in range(n_episodes):
        obs, _ = env.reset()
        done = False
        score = 0.0
        rtg = target_return

        obs_buf = []
        rtg_buf = []

        while not done:
            obs_buf.append(obs.copy())
            rtg_buf.append(rtg)

            ctx_len = min(len(obs_buf), K)
            start = len(obs_buf) - ctx_len

            inp = torch.zeros(1, ctx_len, 129, device=device)
            for t in range(ctx_len):
                inp[0, t, :128] = torch.tensor(
                    obs_buf[start + t], dtype=torch.float32
                ) / 255.0
                inp[0, t, 128] = rtg_buf[start + t] / rtg_scale

            batch = TaskBatch(
                inputs=inp,
                targets=torch.zeros(1, ctx_len, dtype=torch.long, device=device),
                mask=torch.ones(1, ctx_len, device=device),
                length=ctx_len,
            )
            _, metrics = model(batch, return_logits=True)
            logits = metrics["logits"]  # [1, ctx_len, 6]
            action = logits[0, -1].argmax().item()

            obs, reward, terminated, truncated, _ = env.step(action)
            score += reward
            rtg -= reward
            done = terminated or truncated

        scores.append(score)
        if (ep + 1) % 10 == 0:
            print(f"Episode {ep+1}/{n_episodes}: score={score:.0f}  avg={np.mean(scores):.1f}")

    env.close()
    return scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--target-return", type=float, default=21.0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--output", default=None, help="JSON output path")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    model = build_model(cfg).to(args.device)
    ckpt = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    for name, param in model.named_parameters():
        if name in ckpt["trainable"]:
            param.data.copy_(ckpt["trainable"][name])
    model.eval()

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[{cfg['ablation']}] trainable params: {n_params:,}")

    scores = rollout(model, args.episodes, args.target_return, args.device)

    result = {
        "ablation": cfg["ablation"],
        "n_episodes": len(scores),
        "avg_score": float(np.mean(scores)),
        "std_score": float(np.std(scores)),
        "min_score": float(np.min(scores)),
        "max_score": float(np.max(scores)),
        "median_score": float(np.median(scores)),
        "scores": scores,
    }
    print(f"\nResult: avg={result['avg_score']:.1f} std={result['std_score']:.1f}")

    out_path = args.output or str(Path(cfg["out_dir"]) / "rollout.json")
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
