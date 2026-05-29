"""IQL training loop on OGBench with frozen Gemma encoder.

CLI: python -m src.train_iql_ogbench --config configs/phase1__E0_cube_double_play__iql_1L24__s42.yaml --device cuda
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import random
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml


def _cosine_lr(it: int, total: int, lr_max: float, warmup: int) -> float:
    """Linear warmup → cosine decay to 0 over `total` iters."""
    if it < warmup:
        return lr_max * (it + 1) / warmup
    progress = (it - warmup) / max(1, total - warmup)
    return lr_max * 0.5 * (1.0 + math.cos(math.pi * progress))
from torch.utils.data import DataLoader

from .agents.gemma_iql import GemmaIQL, IQLConfig
from .tasks.ogbench_iql_dataset import OGBenchIQLDataset


@torch.no_grad()
def evaluate_iql(
    agent: GemmaIQL, env, state_mean, state_std, goal_mean, goal_std, goal,
    num_episodes: int = 50, max_ep_len: int = 1000, device: str = "cuda",
) -> dict:
    agent.eval()
    successes, returns, lengths = [], [], []
    info_keys_logged = False
    for ep in range(num_episodes):
        obs, info = env.reset(seed=ep * 1000)
        ep_return = 0.0
        success = False
        for t in range(max_ep_len):
            s = (np.asarray(obs, dtype=np.float32) - state_mean) / state_std
            g = (goal - goal_mean) / goal_std
            s_t = torch.from_numpy(s).unsqueeze(0).to(device)
            g_t = torch.from_numpy(g.astype(np.float32)).unsqueeze(0).to(device)
            a = agent.sample_action(s_t, g_t, deterministic=True)
            a_np = a.squeeze(0).cpu().numpy()
            a_np = np.clip(a_np, env.action_space.low, env.action_space.high)
            obs, reward, terminated, truncated, info = env.step(a_np)
            ep_return += float(reward)
            if not info_keys_logged:
                print(f"[eval] info keys at step 0: {sorted(info.keys()) if info else '(empty)'}  "
                      f"terminated={terminated} reward={reward}")
                info_keys_logged = True
            if isinstance(info, dict) and info.get("success"):
                success = True
            elif terminated and float(reward) >= 0.0:
                success = True
            if terminated or truncated:
                break
        successes.append(1.0 if success else 0.0)
        returns.append(ep_return)
        lengths.append(t + 1)
    succ = np.array(successes); rets = np.array(returns); lens = np.array(lengths)
    agent.train()
    return {
        "success_rate": float(succ.mean()) * 100.0,
        "success_std":  float(succ.std())  * 100.0,
        "mean_return":  float(rets.mean()),
        "mean_length":  float(lens.mean()),
        "all_successes": [float(s) for s in succ],
    }


def train(cfg: dict, device: str, config_path: str | None = None,
          run_id: str | None = None, post_ckpt_hook=None) -> None:
    seed = cfg["seed"]
    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)

    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)

    heartbeat_stop = None
    if run_id is not None:
        from infra.resume import start_heartbeat
        heartbeat_stop = start_heartbeat(run_id)

    if config_path is not None and Path(config_path).exists():
        shutil.copy2(config_path, out_dir / "config.yaml")
    else:
        (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg))

    # ---- dataset ----
    dataset = OGBenchIQLDataset(cfg["env"]["dataset"])
    loader = DataLoader(
        dataset, batch_size=cfg["train"]["batch_size"], shuffle=True,
        num_workers=4, pin_memory=True, drop_last=True,
    )

    # ---- agent ----
    iql_cfg = IQLConfig(
        expectile=cfg["train"].get("expectile", 0.9),
        discount=cfg["train"].get("discount", 0.99),
        tau=cfg["train"].get("tau", 0.005),
        alpha=cfg["train"].get("awr_alpha", 3.0),
        randomize_gemma=cfg["train"].get("randomize_gemma", False),
        use_frt=cfg["train"].get("use_frt", False),
        frt_num_layers=cfg["train"].get("frt_num_layers", 1),
        frt_init_seed=cfg["train"].get("frt_init_seed", 42),
    )
    agent = GemmaIQL(
        state_dim=dataset.state_dim,
        action_dim=dataset.action_dim,
        goal_dim=dataset.goal_dim,
        cfg=iql_cfg,
        gemma_start=cfg["backbone"]["start"],
        gemma_end=cfg["backbone"]["end"],
        model_dir=cfg["backbone"]["model_dir"],
        stats_path=cfg["stats_matcher"]["path"],
    ).to(device)

    if cfg["train"].get("compile_backbone", False):
        from .optimizations import compile_backbone
        agent.shared_gemma = compile_backbone(agent.shared_gemma)
        print("[opt] torch.compile wrapped shared Gemma backbone")

    n_trainable = sum(p.numel() for p in agent.parameters() if p.requires_grad)
    n_frozen = sum(p.numel() for p in agent.parameters() if not p.requires_grad)
    print(f"[{cfg['ablation']}/{seed}] trainable={n_trainable:,}  frozen={n_frozen:,}")

    # GPU info — write to registry.
    gpu_short = "unknown"
    if torch.cuda.is_available():
        from infra.hardware import normalize_gpu_name
        gpu_short = normalize_gpu_name(torch.cuda.get_device_name(0))
    if run_id is not None:
        from infra import registry
        registry.update_run(run_id, status="running",
                            started_at=int(time.time()),
                            last_heartbeat=int(time.time()),
                            gpu_allocated=gpu_short,
                            error_msg=None)

    # ---- optimizer ----
    trainable_params = [p for p in agent.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable_params,
                            lr=cfg["train"]["lr"],
                            weight_decay=cfg["train"].get("weight_decay", 0.0))

    total_iters = cfg["train"]["total_iterations"]
    eval_every  = cfg["train"]["eval_every"]
    log_every   = cfg["train"].get("log_every", 1000)
    use_cosine  = bool(cfg["train"].get("cosine_decay", False))
    warmup_iters = int(cfg["train"].get("warmup_iterations", 1000))
    lr_max = float(cfg["train"]["lr"])

    metrics: dict = {"config": cfg, "train": [], "eval": []}
    metrics_path = out_dir / "metrics.json"

    data_iter = iter(loader)
    t_start = time.time()

    for it in range(total_iters):
        # Cosine LR decay (Loshchilov 2017) — late-iter updates shrink to 0,
        # damping critic/value oscillation observed in IQL#5.
        if use_cosine:
            cur_lr = _cosine_lr(it, total_iters, lr_max, warmup_iters)
            for g in opt.param_groups:
                g["lr"] = cur_lr

        batch = next(data_iter, None)
        if batch is None:
            data_iter = iter(loader)
            batch = next(data_iter)
        for k, v in batch.items():
            batch[k] = v.to(device)

        v_loss = agent.value_loss(batch)
        c_loss = agent.critic_loss(batch)
        a_loss = agent.actor_loss(batch)
        total = v_loss + c_loss + a_loss

        opt.zero_grad()
        total.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(
            trainable_params, cfg["train"].get("grad_clip", 1.0)
        ).item()
        opt.step()
        agent.soft_update_targets()

        if it % log_every == 0:
            dt = time.time() - t_start
            print(f"iter {it:6d}  v={v_loss.item():.4f}  c={c_loss.item():.4f}  "
                  f"a={a_loss.item():.4f}  gnorm={gnorm:.3f}  {dt:.1f}s")
            metrics["train"].append({
                "iteration": it, "v_loss": v_loss.item(),
                "c_loss": c_loss.item(), "a_loss": a_loss.item(),
                "gnorm": gnorm,
            })

        if it > 0 and (it % eval_every == 0 or it == total_iters - 1):
            print(f"  Eval ({cfg.get('num_eval_episodes', 50)} episodes)...")
            ev = evaluate_iql(
                agent, dataset.env,
                dataset.state_mean, dataset.state_std,
                dataset.goal_mean, dataset.goal_std, dataset.goal,
                num_episodes=cfg.get("num_eval_episodes", 50),
                max_ep_len=cfg.get("max_ep_len", 1000),
                device=device,
            )
            print(f"  eval iter {it}: success={ev['success_rate']:.1f}% ±{ev['success_std']:.1f}  "
                  f"return={ev['mean_return']:.1f}  len={ev['mean_length']:.0f}")
            metrics["eval"].append({"iteration": it, **ev})
            with open(metrics_path, "w") as f:
                json.dump(metrics, f, indent=2)

            ckpt = {
                "run_id": run_id or "", "iteration": it,
                "trainable": {n: p.detach().cpu()
                              for n, p in agent.named_parameters() if p.requires_grad},
                "optimizer": opt.state_dict(),
                "config": cfg,
                "state_mean": dataset.state_mean, "state_std": dataset.state_std,
                "goal": dataset.goal, "goal_mean": dataset.goal_mean, "goal_std": dataset.goal_std,
            }
            tmp = ckpt_dir / "last.pt.tmp"
            torch.save(ckpt, tmp); tmp.replace(ckpt_dir / "last.pt")
            if post_ckpt_hook is not None:
                post_ckpt_hook()
            if run_id is not None:
                from infra import registry
                registry.update_run(run_id, checkpoint_iter=int(it))

    # final
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    torch.save({
        "run_id": run_id or "", "iteration": total_iters,
        "trainable": {n: p.detach().cpu()
                      for n, p in agent.named_parameters() if p.requires_grad},
        "config": cfg,
    }, ckpt_dir / "final.pt")

    if metrics["eval"]:
        best = max(metrics["eval"], key=lambda e: e["success_rate"])
        (out_dir / "best_eval.json").write_text(json.dumps({
            "run_id": run_id or "",
            "best_iter": int(best["iteration"]),
            "best_success_rate": best["success_rate"],
            "best_success_std":  best["success_std"],
        }, indent=2))

    if run_id is not None:
        from infra import registry
        from infra.hardware import gpu_hourly_rate
        row = registry.get_run(run_id)
        if row and row.get("started_at") and row.get("gpu_allocated"):
            wall_h = (int(time.time()) - row["started_at"]) / 3600.0
            rate = gpu_hourly_rate(row["gpu_allocated"])
            cost = wall_h * rate
            (out_dir / "cost.json").write_text(json.dumps({
                "run_id": run_id, "gpu_allocated": row["gpu_allocated"],
                "gpu_hourly_rate_usd": rate, "wall_clock_hours": round(wall_h, 4),
                "cost_usd": round(cost, 4),
            }, indent=2))
            registry.update_run(run_id, cost_usd=round(cost, 4),
                                status="completed",
                                completed_at=int(time.time()),
                                checkpoint_iter=int(total_iters))

    if heartbeat_stop is not None:
        heartbeat_stop.set()
    print("[train_iql] DONE")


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
