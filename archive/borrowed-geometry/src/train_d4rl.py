"""D4RL Decision Transformer training.

CLI: python -m src.train_d4rl --config configs/GemmaDT_halfcheetah_medium_s42.yaml --device cuda

Separate from train.py — D4RL uses trajectory datasets and online rollout
evaluation rather than the synthetic TaskBatch interface.
"""
import argparse
import datetime as _dt
import json
import math
import random
import shutil
import subprocess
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


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
        ).decode().strip()
    except Exception:
        return "unknown"


def _write_meta(out_dir: Path, cfg: dict, updates: dict) -> None:
    """Merge updates into out_dir/meta.json, creating if missing."""
    path = out_dir / "meta.json"
    meta = json.loads(path.read_text()) if path.exists() else {}
    meta.update(updates)
    path.write_text(json.dumps(meta, indent=2))


def train(cfg: dict, device: str, config_path: str | None = None) -> None:
    seed = cfg["seed"]
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)

    # Snapshot config into run dir so run is self-describing.
    if config_path is not None and Path(config_path).exists():
        shutil.copy2(config_path, out_dir / "config.yaml")
    else:
        (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg))

    # Initial meta.json (updated at end).
    _write_meta(out_dir, cfg, {
        "tag": out_dir.name,
        "arch": cfg.get("ablation", "unknown").split("_")[0],
        "env": cfg["env"].get("dataset", cfg["env"]["name"]),
        "seed": seed,
        "git_sha": _git_sha(),
        "config_path": config_path or "",
        "started_utc": _dt.datetime.utcnow().isoformat() + "Z",
        "status": "running",
    })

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

    # Build model — backbone.type dispatches.
    bb_type = cfg["backbone"].get("type", "gemma_dt")
    train_cfg_opt = cfg.get("train", {})
    opt_quantize_nf4 = train_cfg_opt.get("quantize_nf4", False)
    opt_compile = train_cfg_opt.get("compile_backbone", False)
    if bb_type == "gemma_dt":
        model = GemmaDecisionTransformer(
            state_dim=dataset.state_dim,
            action_dim=dataset.action_dim,
            context_length=context_length,
            gemma_start=cfg["backbone"]["start"],
            gemma_end=cfg["backbone"]["end"],
            model_dir=cfg["backbone"]["model_dir"],
            stats_path=cfg["stats_matcher"]["path"],
            random_init=cfg["backbone"].get("random_init", False),
        )
        # Apply Tier A optimizations BEFORE .to(device) (NF4 quantization
        # happens at device transfer).
        if opt_quantize_nf4:
            from .optimizations import swap_frozen_linear_to_nf4
            n = swap_frozen_linear_to_nf4(model.gemma)
            print(f"[opt] NF4 quantized {n} frozen Linear layers in gemma backbone")
        model = model.to(device)
        if opt_compile:
            from .optimizations import compile_backbone
            model.gemma = compile_backbone(model.gemma)
            print(f"[opt] torch.compile wrapped gemma backbone (mode=reduce-overhead)")
    elif bb_type == "fulltrain_dt":
        from .models.fulltrain_decision_transformer import FullTrainDecisionTransformer
        model = FullTrainDecisionTransformer(
            state_dim=dataset.state_dim,
            action_dim=dataset.action_dim,
            context_length=context_length,
            gemma_start=cfg["backbone"]["start"],
            gemma_end=cfg["backbone"]["end"],
            model_dir=cfg["backbone"]["model_dir"],
            stats_path=cfg["stats_matcher"]["path"],
            gradient_checkpointing=cfg["train"].get("gradient_checkpointing", False),
        ).to(device)
    elif bb_type == "student_dt":
        from .walker2d.student_dt import StudentDecisionTransformer
        model = StudentDecisionTransformer(
            state_dim=dataset.state_dim,
            action_dim=dataset.action_dim,
            context_length=context_length,
            hidden_dim=cfg["backbone"].get("hidden_dim", 512),
            n_layers=cfg["backbone"].get("n_layers", 8),
            n_heads=cfg["backbone"].get("n_heads", 8),
            mlp_dim=cfg["backbone"].get("mlp_dim"),
        ).to(device)
    elif bb_type == "distill_dt":
        from .walker2d.distill_dt import DistillDecisionTransformer
        model = DistillDecisionTransformer(
            state_dim=dataset.state_dim,
            action_dim=dataset.action_dim,
            context_length=context_length,
            teacher_start=cfg["backbone"]["teacher"]["start"],
            teacher_end=cfg["backbone"]["teacher"]["end"],
            teacher_model_dir=cfg["backbone"]["teacher"]["model_dir"],
            teacher_random_init=cfg["backbone"]["teacher"].get("random_init", False),
            teacher_ckpt=cfg["backbone"]["teacher"].get("ckpt_path"),
            stats_path=cfg["stats_matcher"]["path"],
            student_hidden_dim=cfg["backbone"]["student"].get("hidden_dim", 512),
            student_n_layers=cfg["backbone"]["student"].get("n_layers", 8),
            student_n_heads=cfg["backbone"]["student"].get("n_heads", 8),
            student_mlp_dim=cfg["backbone"]["student"].get("mlp_dim"),
        ).to(device)
        if opt_compile:
            from .optimizations import compile_backbone
            model.teacher.gemma = compile_backbone(model.teacher.gemma)
            print(f"[opt] torch.compile wrapped teacher gemma backbone")
    elif bb_type == "agt_dt":
        from .models.agt_decision_transformer import AGTDecisionTransformer
        model = AGTDecisionTransformer(
            state_dim=dataset.state_dim,
            action_dim=dataset.action_dim,
            context_length=context_length,
            gemma_start=cfg["backbone"]["start"],
            gemma_end=cfg["backbone"]["end"],
            model_dir=cfg["backbone"]["model_dir"],
            stats_path=cfg["stats_matcher"]["path"],
            v_baseline_path=cfg["backbone"]["v_baseline_path"],
            target_advantage=cfg["backbone"].get("target_advantage", 1500.0),
            adv_scale=cfg["backbone"].get("adv_scale", 1000.0),
        )
        if opt_quantize_nf4:
            from .optimizations import swap_frozen_linear_to_nf4
            n = swap_frozen_linear_to_nf4(model.gemma)
            print(f"[opt] NF4 quantized {n} frozen Linear layers in gemma backbone")
        model = model.to(device)
        if opt_compile:
            from .optimizations import compile_backbone
            model.gemma = compile_backbone(model.gemma)
            print(f"[opt] torch.compile wrapped gemma backbone (mode=reduce-overhead)")
    elif bb_type == "gemma_dt_extra":
        from .models.gemma_dt_extra import GemmaDTExtra
        model = GemmaDTExtra(
            state_dim=dataset.state_dim,
            action_dim=dataset.action_dim,
            context_length=context_length,
            gemma_start=cfg["backbone"]["start"],
            gemma_end=cfg["backbone"]["end"],
            model_dir=cfg["backbone"]["model_dir"],
            stats_path=cfg["stats_matcher"]["path"],
            bottleneck=cfg["backbone"].get("bottleneck", 12),
        )
        if opt_quantize_nf4:
            from .optimizations import swap_frozen_linear_to_nf4
            n = swap_frozen_linear_to_nf4(model.gemma)
            print(f"[opt] NF4 quantized {n} frozen Linear layers in gemma backbone")
        model = model.to(device)
        if opt_compile:
            from .optimizations import compile_backbone
            model.gemma = compile_backbone(model.gemma)
            print(f"[opt] torch.compile wrapped gemma backbone (mode=reduce-overhead)")
    else:
        raise ValueError(f"unknown backbone.type: {bb_type}")

    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    print(f"[{cfg['ablation']}/{seed}] trainable: {n_trainable:,}  "
          f"frozen: {n_frozen:,}  device={device}")

    # Record param counts + gpu info into meta.
    gpu_name = ""
    gpu_mem_gb = 0
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem_gb = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
    _write_meta(out_dir, cfg, {
        "trainable_params": n_trainable,
        "frozen_params": n_frozen,
        "gpu": gpu_name,
        "gpu_memory_gb": gpu_mem_gb,
    })

    train_cfg = cfg["train"]
    total_iters = train_cfg["total_iterations"]
    eval_every = train_cfg["eval_every"]
    log_every = train_cfg.get("log_every", 1000)
    lr = train_cfg["lr"]
    warmup_iters = train_cfg.get("warmup_iterations", 10000)

    # Only optimize trainable params. Optional 8-bit AdamW via bitsandbytes
    # to cut optimizer state memory 4x for FullTrainDT (2.93B params).
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    opt_name = train_cfg.get("optimizer", "adamw")
    if opt_name == "adamw8bit":
        import bitsandbytes as bnb
        opt = bnb.optim.AdamW8bit(
            trainable_params,
            lr=lr,
            weight_decay=train_cfg.get("weight_decay", 1e-4),
        )
    elif opt_name == "adamw":
        opt = torch.optim.AdamW(
            trainable_params,
            lr=lr,
            weight_decay=train_cfg.get("weight_decay", 1e-4),
        )
    else:
        raise ValueError(f"unknown train.optimizer: {opt_name}")
    save_iter_ckpts = train_cfg.get("save_iter_ckpts", True)

    # Eval config
    env_base = env_name.split("-")[0].lower()
    target_return = cfg.get("target_return", TARGET_RETURNS.get(env_base, 5000))
    num_eval_episodes = cfg.get("num_eval_episodes", 10)

    metrics = {"config": cfg, "train": [], "eval": []}
    metrics_path = out_dir / "metrics.json"

    data_iter = iter(dataloader)
    t_start = time.time()

    cosine_decay = train_cfg.get("cosine_decay", False)
    cosine_min_ratio = train_cfg.get("cosine_min_ratio", 0.1)  # final lr = lr * ratio
    for iteration in range(total_iters):
        # LR warmup, then optionally cosine-decay to lr * cosine_min_ratio.
        if iteration < warmup_iters:
            cur_lr = lr * (iteration + 1) / warmup_iters
        elif cosine_decay:
            decay_iters = max(1, total_iters - warmup_iters)
            progress = (iteration - warmup_iters) / decay_iters
            cosine_factor = 0.5 * (1.0 + math.cos(math.pi * progress))
            cur_lr = lr * (cosine_min_ratio + (1 - cosine_min_ratio) * cosine_factor)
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

        # Optional aux loss (DistillDT sets this during forward)
        aux_loss = getattr(model, "aux_loss_value", None)
        aux_alpha = train_cfg.get("aux_alpha", 1.0)
        if aux_loss is not None:
            total_loss = action_loss + aux_alpha * aux_loss
        else:
            total_loss = action_loss

        opt.zero_grad()
        total_loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(trainable_params, train_cfg.get("grad_clip", 0.25)).item()
        opt.step()

        if iteration % log_every == 0:
            dt = time.time() - t_start
            aux_str = ""
            if aux_loss is not None:
                aux_str = f"  aux_loss={aux_loss.item():.4f}"
            print(f"iter {iteration:6d}  loss={action_loss.item():.6f}{aux_str}  "
                  f"gnorm={gnorm:.4f}  lr={cur_lr:.2e}  {dt:.1f}s")
            entry = {
                "iteration": iteration,
                "loss": action_loss.item(),
                "gnorm": gnorm,
                "lr": cur_lr,
            }
            if aux_loss is not None:
                entry["aux_loss"] = aux_loss.item()
            metrics["train"].append(entry)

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

            # Save checkpoint (now under checkpoints/ subdir, includes config).
            ckpt = {
                "trainable": {
                    n: p.detach().cpu()
                    for n, p in model.named_parameters() if p.requires_grad
                },
                "config": cfg,
                "iteration": iteration,
                "state_mean": dataset.state_mean,
                "state_std": dataset.state_std,
            }
            # Atomic write via rename so sidecar never reads a partial file.
            tmp_last = ckpt_dir / "last.pt.tmp"
            torch.save(ckpt, tmp_last)
            tmp_last.replace(ckpt_dir / "last.pt")
            # Preserve per-iter snapshot only when enabled (disable for
            # large trainable bodies — FullTrainDT @2.93B × 10 evals = 60GB).
            if save_iter_ckpts:
                torch.save(ckpt, ckpt_dir / f"iter_{iteration:06d}.pt")
            _write_meta(out_dir, cfg, {
                "iterations_reached": iteration,
                "last_eval_utc": _dt.datetime.utcnow().isoformat() + "Z",
            })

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
    }, ckpt_dir / "final.pt")

    _write_meta(out_dir, cfg, {
        "iterations_reached": total_iters,
        "ended_utc": _dt.datetime.utcnow().isoformat() + "Z",
        "status": "completed",
    })

    print(f"wrote {metrics_path}  ({len(metrics['train'])} train, {len(metrics['eval'])} eval)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    train(cfg, device=args.device, config_path=args.config)


if __name__ == "__main__":
    main()
