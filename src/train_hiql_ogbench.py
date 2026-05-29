"""HIQL training loop for OGBench scene/cube manipulation.

Mirrors train_iql_ogbench.py structure: dataset → infinite sampler →
training loop with eval_every, best/last checkpointing, video recording
at end. Key differences from IQL:
  - 3 losses (value, low_actor, high_actor) summed
  - target = V (not Q-pair); soft-update only V_target
  - uses OGBenchHIQLDataset (extended sampling: subgoal, value-goal mix)
"""

from __future__ import annotations

import argparse, json, random, time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from .agents.gemma_hiql import GemmaHIQL, HIQLConfig
from .tasks.ogbench_hiql_dataset import OGBenchHIQLDataset


def _infinite(loader):
    while True:
        for batch in loader:
            yield batch


def evaluate_hiql(
    agent: GemmaHIQL, env, state_mean, state_std, goal_mean, goal_std, goal,
    num_episodes: int = 50, max_ep_len: int = 1000, device: str = "cuda",
) -> dict:
    """Hierarchical inference eval. Returns success-rate metrics."""
    agent.eval()
    successes, returns, lengths = [], [], []
    info_keys_logged = False
    g_norm = (goal - goal_mean) / goal_std
    for ep in range(num_episodes):
        obs, info = env.reset(seed=ep * 1000)
        ep_return = 0.0
        success = False
        for t in range(max_ep_len):
            s = (np.asarray(obs, dtype=np.float32) - state_mean) / state_std
            s_t = torch.from_numpy(s).unsqueeze(0).to(device)
            g_t = torch.from_numpy(g_norm.astype(np.float32)).unsqueeze(0).to(device)
            a = agent.sample_action(s_t, g_t, deterministic=True)
            a_np = a.squeeze(0).cpu().numpy()
            a_np = np.clip(a_np, env.action_space.low, env.action_space.high)
            obs, reward, terminated, truncated, info = env.step(a_np)
            ep_return += float(reward)
            if not info_keys_logged:
                print(f"[eval-hiql] info keys at step 0: "
                      f"{sorted(info.keys()) if info else '(empty)'}")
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
    metrics_path = out_dir / "metrics.json"

    # --- dataset ---
    render_mode = "rgb_array" if cfg["train"].get("record_video", False) else None
    dataset = OGBenchHIQLDataset(
        cfg["env"]["dataset"],
        subgoal_steps=cfg["train"].get("subgoal_steps", 25),
        value_p_trajgoal=cfg["train"].get("value_p_trajgoal", 0.5),
        render_mode=render_mode,
    )
    loader = DataLoader(
        dataset, batch_size=cfg["train"]["batch_size"], shuffle=True,
        num_workers=2, pin_memory=True, drop_last=True,
    )
    sampler = _infinite(loader)

    # --- agent ---
    hcfg = HIQLConfig(
        expectile=cfg["train"]["expectile"],
        discount=cfg["train"]["discount"],
        tau=cfg["train"]["tau"],
        low_alpha=cfg["train"]["low_alpha"],
        high_alpha=cfg["train"]["high_alpha"],
        randomize_gemma=cfg["train"].get("randomize_gemma", False),
    )
    agent = GemmaHIQL(
        state_dim=dataset.state_dim, action_dim=dataset.action_dim,
        goal_dim=dataset.goal_dim, cfg=hcfg,
        gemma_start=cfg["backbone"]["start"],
        gemma_end=cfg["backbone"]["end"],
        model_dir=cfg["backbone"]["model_dir"],
    ).to(device)

    if cfg["train"].get("compile_backbone", False):
        from .optimizations import compile_backbone
        agent.shared_gemma = compile_backbone(agent.shared_gemma)
        print("[opt] torch.compile wrapped shared Gemma backbone")

    n_train = sum(p.numel() for p in agent.parameters() if p.requires_grad)
    n_frozen = sum(p.numel() for p in agent.parameters() if not p.requires_grad)
    print(f"[{cfg['ablation']}/{seed}] trainable={n_train:,}  frozen={n_frozen:,}")

    opt = torch.optim.AdamW(
        [p for p in agent.parameters() if p.requires_grad],
        lr=cfg["train"]["lr"], weight_decay=cfg["train"]["weight_decay"],
    )

    metrics = {"config": cfg, "train": [], "eval": []}
    if config_path is not None:
        try:
            (out_dir / "config.yaml").write_text(Path(config_path).read_text())
        except Exception:
            pass

    # heartbeat thread
    heartbeat_stop = None
    if run_id is not None:
        import threading
        from infra import registry
        heartbeat_stop = threading.Event()
        def _hb():
            while not heartbeat_stop.is_set():
                try:
                    registry.update_run(run_id, last_heartbeat=int(time.time()))
                except Exception:
                    pass
                heartbeat_stop.wait(30)
        t = threading.Thread(target=_hb, daemon=True); t.start()

    total_iters = cfg["train"]["total_iterations"]
    eval_every = cfg["train"]["eval_every"]
    log_every = cfg["train"]["log_every"]
    grad_clip = cfg["train"]["grad_clip"]
    t_start = time.time()

    for it in range(total_iters + 1):
        batch = next(sampler)
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}

        L_value = agent.value_loss(batch)
        L_low   = agent.low_actor_loss(batch)
        L_high  = agent.high_actor_loss(batch)
        L = L_value + L_low + L_high

        opt.zero_grad(set_to_none=True)
        L.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(
            [p for p in agent.parameters() if p.requires_grad],
            grad_clip,
        )
        opt.step()
        agent.soft_update_targets()

        if it % log_every == 0:
            elapsed = time.time() - t_start
            print(f"iter {it:6d}  v={L_value.item():.4f}  lo={L_low.item():.4f}  "
                  f"hi={L_high.item():.4f}  gnorm={float(gnorm):.3f}  "
                  f"{elapsed:.1f}s")
            metrics["train"].append({
                "iteration": it, "v_loss": float(L_value),
                "lo_loss": float(L_low), "hi_loss": float(L_high),
                "gnorm": float(gnorm),
            })

        is_last = (it == total_iters)
        if it > 0 and (it % eval_every == 0 or is_last):
            eval_iter = total_iters - 1 if is_last else it
            print(f"  Eval (50 episodes)...")
            ev = evaluate_hiql(
                agent, dataset.env,
                state_mean=dataset.state_mean, state_std=dataset.state_std,
                goal_mean=dataset.goal_mean, goal_std=dataset.goal_std,
                goal=dataset.goal,
                num_episodes=cfg["num_eval_episodes"],
                max_ep_len=cfg["max_ep_len"],
                device=device,
            )
            print(f"  eval iter {eval_iter}: success={ev['success_rate']:.1f}% ±"
                  f"{ev['success_std']:.1f}  return={ev['mean_return']:.1f}  "
                  f"len={ev['mean_length']:.0f}")
            metrics["eval"].append({"iteration": eval_iter, **ev})
            with open(metrics_path, "w") as f:
                json.dump(metrics, f, indent=2)

            # checkpoints
            ckpt = {
                "run_id": run_id or "", "iteration": it,
                "trainable": {n: p.detach().cpu()
                              for n, p in agent.named_parameters() if p.requires_grad},
                "optimizer": opt.state_dict(),
                "config": cfg,
                "state_mean": dataset.state_mean, "state_std": dataset.state_std,
                "goal": dataset.goal, "goal_mean": dataset.goal_mean,
                "goal_std": dataset.goal_std,
            }
            tmp = ckpt_dir / "last.pt.tmp"
            torch.save(ckpt, tmp); tmp.replace(ckpt_dir / "last.pt")
            best_so_far = max((e["success_rate"] for e in metrics["eval"]), default=0.0)
            if ev["success_rate"] >= best_so_far:
                tmp_b = ckpt_dir / "best.pt.tmp"
                torch.save(ckpt, tmp_b); tmp_b.replace(ckpt_dir / "best.pt")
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
    print("[train_hiql] DONE")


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
