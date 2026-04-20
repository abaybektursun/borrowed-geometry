"""D4RL Decision Transformer training.

CLI: python -m src.train_d4rl --config configs/GemmaDT_halfcheetah_medium_s42.yaml --device cuda

Separate from train.py — D4RL uses trajectory datasets and online rollout
evaluation rather than the synthetic TaskBatch interface.
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import gymnasium
import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

from .models.gemma_decision_transformer import GemmaDecisionTransformer
from .tasks.d4rl_dataset import D4RLTrajectoryDataset, download_d4rl_dataset


# Environment-specific target returns for online eval (from DT paper)
TARGET_RETURNS = {
    "halfcheetah": 6000,
    "hopper": 3600,
    "walker2d": 5000,
}

# D4RL normalization constants (from d4rl/infos.py)
# score = 100 * (raw - random) / (expert - random)
ENV_SCORES = {
    "halfcheetah": {"random": -280.178953, "expert": 12135.0},
    "hopper": {"random": -20.272305, "expert": 3234.3},
    "walker2d": {"random": 1.629008, "expert": 4592.3},
}


# Gymnasium env ID mapping (capitalize() doesn't handle CamelCase)
GYM_ENV_IDS = {
    "halfcheetah": "HalfCheetah-v4",
    "hopper": "Hopper-v4",
    "walker2d": "Walker2d-v4",
}


def normalize_score(env_name: str, raw_return: float) -> float:
    """Convert raw return to D4RL normalized score (0-100 scale)."""
    info = ENV_SCORES[env_name]
    return 100.0 * (raw_return - info["random"]) / (info["expert"] - info["random"])


@torch.no_grad()
def evaluate_online(
    model: GemmaDecisionTransformer,
    env_name: str,
    target_return: float,
    state_mean: np.ndarray,
    state_std: np.ndarray,
    num_episodes: int = 10,
    device: str = "cuda",
    context_length: int = 20,
    max_ep_len: int = 1000,
) -> dict:
    """Run online rollouts and compute normalized scores."""
    model.eval()
    env_id = GYM_ENV_IDS[env_name.lower()]
    env = gymnasium.make(env_id)
    state_dim = model.state_dim
    action_dim = model.action_dim

    returns = []
    lengths = []

    for ep in range(num_episodes):
        obs, _ = env.reset(seed=ep * 1000)

        # Initialize context buffers
        states = torch.zeros(1, context_length, state_dim, device=device, dtype=torch.float32)
        actions = torch.zeros(1, context_length, action_dim, device=device, dtype=torch.float32)
        rtg = torch.zeros(1, context_length, 1, device=device, dtype=torch.float32)

        # Normalize initial state
        obs_norm = (obs - state_mean) / state_std
        states[0, -1] = torch.from_numpy(obs_norm).float().to(device)
        rtg[0, -1, 0] = target_return

        ep_return = 0.0
        for t in range(max_ep_len):
            action = model.get_action(rtg, states, actions)
            action_np = action.detach().cpu().numpy()

            # Clip actions to env bounds
            action_np = np.clip(action_np, env.action_space.low, env.action_space.high)

            obs, reward, terminated, truncated, _ = env.step(action_np)
            done = terminated or truncated
            ep_return += reward

            if done:
                break

            # Update context (shift left, add new)
            obs_norm = (obs - state_mean) / state_std
            if t + 1 < context_length:
                # Still filling buffer
                idx = context_length - t - 2
                states[0, idx] = torch.from_numpy(obs_norm).float().to(device)
                actions[0, idx + 1] = torch.from_numpy(action_np).float().to(device)
                rtg[0, idx, 0] = rtg[0, idx + 1, 0] - reward
            else:
                # Shift left
                states[0, :-1] = states[0, 1:].clone()
                actions[0, :-1] = actions[0, 1:].clone()
                rtg[0, :-1] = rtg[0, 1:].clone()
                states[0, -1] = torch.from_numpy(obs_norm).float().to(device)
                actions[0, -2] = torch.from_numpy(action_np).float().to(device)
                rtg[0, -1, 0] = rtg[0, -2, 0] - reward

        returns.append(ep_return)
        lengths.append(t + 1)

    env.close()

    raw_returns = np.array(returns)
    env_base = env_name.split("-")[0].lower()
    norm_scores = np.array([normalize_score(env_base, r) for r in raw_returns])

    result = {
        "mean_return": float(raw_returns.mean()),
        "std_return": float(raw_returns.std()),
        "mean_normalized": float(norm_scores.mean()),
        "std_normalized": float(norm_scores.std()),
        "mean_length": float(np.mean(lengths)),
        "all_returns": [float(r) for r in raw_returns],
        "all_normalized": [float(s) for s in norm_scores],
    }
    model.train()
    return result


def train(cfg: dict, device: str) -> None:
    seed = cfg["seed"]
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    # Download dataset if needed
    env_name = cfg["env"]["name"]
    dataset_name = cfg["env"]["dataset"]
    data_dir = cfg.get("data_dir", "data/d4rl")
    data_path = download_d4rl_dataset(dataset_name, data_dir)

    # Load dataset
    context_length = cfg.get("context_length", 20)
    dataset = D4RLTrajectoryDataset(
        data_path=data_path,
        context_length=context_length,
    )

    dataloader = DataLoader(
        dataset,
        batch_size=cfg["train"]["batch_size"],
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        drop_last=True,
    )

    # Build model
    model = GemmaDecisionTransformer(
        state_dim=dataset.state_dim,
        action_dim=dataset.action_dim,
        context_length=context_length,
        gemma_start=cfg["backbone"]["start"],
        gemma_end=cfg["backbone"]["end"],
        model_dir=cfg["backbone"]["model_dir"],
        stats_path=cfg["stats_matcher"]["path"],
    ).to(device)

    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    print(f"[{cfg['ablation']}/{seed}] trainable: {n_trainable:,}  "
          f"frozen: {n_frozen:,}  device={device}")

    train_cfg = cfg["train"]
    total_iters = train_cfg["total_iterations"]
    eval_every = train_cfg["eval_every"]
    log_every = train_cfg.get("log_every", 1000)
    lr = train_cfg["lr"]
    warmup_iters = train_cfg.get("warmup_iterations", 10000)

    # Only optimize trainable params
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        trainable_params,
        lr=lr,
        weight_decay=train_cfg.get("weight_decay", 1e-4),
    )

    # Eval config
    env_base = env_name.split("-")[0].lower()
    target_return = cfg.get("target_return", TARGET_RETURNS.get(env_base, 5000))
    num_eval_episodes = cfg.get("num_eval_episodes", 10)

    metrics = {"config": cfg, "train": [], "eval": []}
    metrics_path = out_dir / "metrics.json"

    data_iter = iter(dataloader)
    t_start = time.time()

    for iteration in range(total_iters):
        # LR warmup
        if iteration < warmup_iters:
            cur_lr = lr * (iteration + 1) / warmup_iters
        else:
            cur_lr = lr
        for g in opt.param_groups:
            g["lr"] = cur_lr

        # Get batch (cycle through dataset)
        batch = next(data_iter, None)
        if batch is None:
            data_iter = iter(dataloader)
            batch = next(data_iter)

        states = batch["states"].to(device)        # [B, K, state_dim]
        actions = batch["actions"].to(device)       # [B, K, action_dim]
        rtg = batch["returns_to_go"].to(device)     # [B, K, 1]
        mask = batch["mask"].to(device)             # [B, K]

        # Forward
        action_preds = model(rtg, states, actions)   # [B, K, action_dim]

        # MSE loss on actions, masked
        action_loss = ((action_preds - actions) ** 2).mean(dim=-1)  # [B, K]
        action_loss = (action_loss * mask).sum() / mask.sum()

        opt.zero_grad()
        action_loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(trainable_params, train_cfg.get("grad_clip", 0.25)).item()
        opt.step()

        if iteration % log_every == 0:
            dt = time.time() - t_start
            print(f"iter {iteration:6d}  loss={action_loss.item():.6f}  "
                  f"gnorm={gnorm:.4f}  lr={cur_lr:.2e}  {dt:.1f}s")
            metrics["train"].append({
                "iteration": iteration,
                "loss": action_loss.item(),
                "gnorm": gnorm,
                "lr": cur_lr,
            })

        if iteration > 0 and (iteration % eval_every == 0 or iteration == total_iters - 1):
            print(f"  Evaluating online ({num_eval_episodes} episodes)...")
            eval_result = evaluate_online(
                model=model,
                env_name=env_name,
                target_return=target_return,
                state_mean=dataset.state_mean,
                state_std=dataset.state_std,
                num_episodes=num_eval_episodes,
                device=device,
                context_length=context_length,
            )
            print(f"  eval iter {iteration}: "
                  f"norm_score={eval_result['mean_normalized']:.1f} "
                  f"±{eval_result['std_normalized']:.1f}  "
                  f"raw_return={eval_result['mean_return']:.1f}  "
                  f"ep_len={eval_result['mean_length']:.0f}")
            eval_entry = {"iteration": iteration, **eval_result}
            metrics["eval"].append(eval_entry)

            with open(metrics_path, "w") as f:
                json.dump(metrics, f, indent=2)

            # Save checkpoint
            ckpt = {
                "trainable": {
                    n: p.detach().cpu()
                    for n, p in model.named_parameters() if p.requires_grad
                },
                "iteration": iteration,
                "state_mean": dataset.state_mean,
                "state_std": dataset.state_std,
            }
            torch.save(ckpt, out_dir / "last.pt")

    # Final save
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    torch.save({
        "trainable": {
            n: p.detach().cpu()
            for n, p in model.named_parameters() if p.requires_grad
        },
        "config": cfg,
        "iteration": total_iters,
        "state_mean": dataset.state_mean,
        "state_std": dataset.state_std,
    }, out_dir / "checkpoint.pt")

    print(f"wrote {metrics_path}  ({len(metrics['train'])} train, {len(metrics['eval'])} eval)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    train(cfg, device=args.device)


if __name__ == "__main__":
    main()
