"""Standalone D4RL online rollout evaluator.

Usage: python scripts/eval_d4rl_rollout.py --checkpoint results/GemmaDT_halfcheetah/42/checkpoint.pt --device cuda
"""
import argparse
import json

import numpy as np
import torch
import yaml

from src.models.gemma_decision_transformer import GemmaDecisionTransformer
from src.train_d4rl import evaluate_online, TARGET_RETURNS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--num-episodes", type=int, default=20)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    ckpt = torch.load(args.checkpoint, weights_only=False, map_location=args.device)
    cfg = ckpt["config"]

    env_name = cfg["env"]["name"]
    env_base = env_name.split("-")[0].lower()

    model = GemmaDecisionTransformer(
        state_dim=ckpt["state_mean"].shape[0],
        action_dim=cfg["env"]["action_dim"],
        context_length=cfg.get("context_length", 20),
        gemma_start=cfg["backbone"]["start"],
        gemma_end=cfg["backbone"]["end"],
        model_dir=cfg["backbone"]["model_dir"],
        stats_path=cfg["stats_matcher"]["path"],
    ).to(args.device)

    # Load trainable weights
    for name, param in model.named_parameters():
        if name in ckpt["trainable"]:
            param.data.copy_(ckpt["trainable"][name].to(args.device))

    target_return = cfg.get("target_return", TARGET_RETURNS.get(env_base, 5000))

    result = evaluate_online(
        model=model,
        env_name=env_name,
        target_return=target_return,
        state_mean=ckpt["state_mean"],
        state_std=ckpt["state_std"],
        num_episodes=args.num_episodes,
        device=args.device,
        context_length=cfg.get("context_length", 20),
    )

    print(f"\n{'='*50}")
    print(f"Env: {env_name}")
    print(f"Normalized score: {result['mean_normalized']:.1f} ± {result['std_normalized']:.1f}")
    print(f"Raw return: {result['mean_return']:.1f} ± {result['std_return']:.1f}")
    print(f"Mean ep length: {result['mean_length']:.0f}")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()
