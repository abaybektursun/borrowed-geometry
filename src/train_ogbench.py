"""OGBench Decision Transformer training.

CLI: python -m src.train_ogbench --config configs/E0_AM_navigate_singletask_s42.yaml --device cuda

Sister to ``src/train_d4rl.py``. Same model/optimizer/checkpoint structure.
Differences:
  - dataset via ``OGBenchTrajectoryDataset`` (not D4RL HDF5)
  - eval rollout calls OGBench env directly (no gymnasium.make)
  - success-rate metric (no normalize_score; OGBench has no random/expert ref)
"""
import argparse
import datetime as _dt
import json
import random
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from .models.gemma_decision_transformer import GemmaDecisionTransformer
from .tasks.ogbench_dataset import OGBenchTrajectoryDataset


@torch.no_grad()
def evaluate_ogbench(
    model: GemmaDecisionTransformer,
    env,
    target_return: float,
    state_mean: np.ndarray,
    state_std: np.ndarray,
    goal: np.ndarray,
    num_episodes: int = 50,
    device: str = "cuda",
    context_length: int = 20,
    max_ep_len: int = 1000,
    capture_traces: bool = False,
) -> dict:
    """Online rollouts. Returns success rate + mean return + mean ep length.

    If ``capture_traces`` is True, also returns per-episode per-step trace
    arrays (state, action, reward). ~3 MB per call at default sizes.
    Phase 1 only — do not enable inside Phase 2 ES fitness loops (would
    blow up storage at 2500+ evals).
    """
    model.eval()
    state_dim = model.state_dim
    action_dim = model.action_dim

    successes = []
    returns = []
    lengths = []
    info_keys_logged = False
    trace_buffers: list[dict] | None = [] if capture_traces else None

    for ep in range(num_episodes):
        obs, info = env.reset(seed=ep * 1000)

        states = torch.zeros(1, context_length, state_dim, device=device, dtype=torch.float32)
        actions = torch.zeros(1, context_length, action_dim, device=device, dtype=torch.float32)
        rtg = torch.zeros(1, context_length, 1, device=device, dtype=torch.float32)

        # Augment obs with fixed goal.
        s_aug = np.concatenate([np.asarray(obs, dtype=np.float32), goal])
        s_norm = (s_aug - state_mean) / state_std
        states[0, -1] = torch.from_numpy(s_norm).float().to(device)
        rtg[0, -1, 0] = target_return

        # Per-episode trace buffers (only allocated when capture_traces=True).
        ep_states: list[np.ndarray] | None = [] if trace_buffers is not None else None
        ep_actions: list[np.ndarray] | None = [] if trace_buffers is not None else None
        ep_rewards: list[float] | None = [] if trace_buffers is not None else None

        ep_return = 0.0
        success = False
        for t in range(max_ep_len):
            action = model.get_action(rtg, states, actions)
            action_np = action.detach().cpu().numpy()
            action_np = np.clip(action_np, env.action_space.low, env.action_space.high)

            obs, reward, terminated, truncated, info = env.step(action_np)
            done = terminated or truncated
            ep_return += float(reward)

            if trace_buffers is not None:
                ep_states.append(np.asarray(obs, dtype=np.float32))
                ep_actions.append(action_np.astype(np.float32))
                ep_rewards.append(float(reward))

            if not info_keys_logged:
                print(f"[eval] info keys at step 0: {sorted(info.keys()) if info else '(empty)'}  "
                      f"terminated={terminated} reward={reward}")
                info_keys_logged = True

            # OGBench success: prefer info['success'], fallback to (terminated and reward >= 0).
            if isinstance(info, dict) and "success" in info:
                if bool(info["success"]):
                    success = True
            elif terminated and float(reward) >= 0.0:
                success = True

            if done:
                break

            s_aug = np.concatenate([np.asarray(obs, dtype=np.float32), goal])
            s_norm = (s_aug - state_mean) / state_std

            if t + 1 < context_length:
                idx = context_length - t - 2
                states[0, idx] = torch.from_numpy(s_norm).float().to(device)
                actions[0, idx + 1] = torch.from_numpy(action_np).float().to(device)
                rtg[0, idx, 0] = rtg[0, idx + 1, 0] - reward
            else:
                states[0, :-1] = states[0, 1:].clone()
                actions[0, :-1] = actions[0, 1:].clone()
                rtg[0, :-1] = rtg[0, 1:].clone()
                states[0, -1] = torch.from_numpy(s_norm).float().to(device)
                actions[0, -2] = torch.from_numpy(action_np).float().to(device)
                rtg[0, -1, 0] = rtg[0, -2, 0] - reward

        successes.append(1.0 if success else 0.0)
        returns.append(ep_return)
        lengths.append(t + 1)
        if trace_buffers is not None:
            trace_buffers.append({
                "ep_idx": ep,
                "states": np.stack(ep_states) if ep_states else np.zeros((0, state_dim), dtype=np.float32),
                "actions": np.stack(ep_actions) if ep_actions else np.zeros((0, action_dim), dtype=np.float32),
                "rewards": np.asarray(ep_rewards, dtype=np.float32),
                "success": bool(success),
                "ep_return": float(ep_return),
            })

    succ = np.array(successes)
    rets = np.array(returns)
    lens = np.array(lengths)
    result = {
        "success_rate": float(succ.mean()) * 100.0,
        "success_std": float(succ.std()) * 100.0,
        "mean_return": float(rets.mean()),
        "std_return": float(rets.std()),
        "mean_length": float(lens.mean()),
        "all_successes": [float(s) for s in succ],
        "all_returns": [float(r) for r in rets],
    }
    if trace_buffers is not None:
        result["_traces"] = trace_buffers   # noqa — flagged as private; caller handles
    model.train()
    return result


def _git_sha() -> str:
    import shutil
    if shutil.which("git") is None:
        return "unknown"   # Modal image typically has no git
    proc = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        capture_output=True, text=True,
    )
    return proc.stdout.strip() if proc.returncode == 0 else "unknown"


def _write_meta(out_dir: Path, updates: dict) -> None:
    path = out_dir / "meta.json"
    meta = json.loads(path.read_text()) if path.exists() else {}
    meta.update(updates)
    path.write_text(json.dumps(meta, indent=2))


def train(
    cfg: dict,
    device: str,
    config_path: str | None = None,
    *,
    run_id: str | None = None,
    resume_run_id: str | None = None,
    post_ckpt_hook=None,    # Callable[[], None] — called after each ckpt write
) -> None:
    """Train DT on OGBench.

    Args:
        run_id: registry ID. If provided, a heartbeat thread updates
            ``runs.last_heartbeat`` every 30s.
        resume_run_id: if provided, load that run's last checkpoint
            (RNG state, optimizer state, model params) and continue from
            ``ckpt['iteration'] + 1``.
    """
    seed = cfg["seed"]
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)

    # Heartbeat — only if run_id given (i.e., running under Modal orchestrator).
    heartbeat_stop = None
    if run_id is not None:
        from infra.resume import start_heartbeat
        heartbeat_stop = start_heartbeat(run_id)

    if config_path is not None and Path(config_path).exists():
        shutil.copy2(config_path, out_dir / "config.yaml")
    else:
        (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg))

    # git_sha: prefer registry row (recorded at launcher submit time);
    # fall back to local _git_sha (no-op in Modal containers without git).
    _git_sha_value = "unknown"
    if run_id is not None:
        from infra import registry as _reg
        _row = _reg.get_run(run_id)
        if _row and _row.get("git_sha"):
            _git_sha_value = _row["git_sha"]
    if _git_sha_value == "unknown":
        _git_sha_value = _git_sha()

    _write_meta(out_dir, {
        "tag": out_dir.name,
        "arch": cfg.get("ablation", "unknown").split("_")[0],
        "env": cfg["env"]["dataset"],
        "seed": seed,
        "git_sha": _git_sha_value,
        "config_path": config_path or "",
        "started_utc": _dt.datetime.utcnow().isoformat() + "Z",
        "status": "running",
    })

    dataset_name = cfg["env"]["dataset"]
    context_length = cfg.get("context_length", 20)
    dataset = OGBenchTrajectoryDataset(
        dataset_name=dataset_name,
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

    bb_type = cfg["backbone"].get("type", "gemma_dt")
    if bb_type != "gemma_dt":
        raise ValueError(f"train_ogbench only supports gemma_dt, got {bb_type}")

    train_cfg_opt = cfg.get("train", {})
    opt_quantize_nf4 = train_cfg_opt.get("quantize_nf4", False)
    opt_compile = train_cfg_opt.get("compile_backbone", False)

    model = GemmaDecisionTransformer(
        state_dim=dataset.state_dim,
        action_dim=dataset.action_dim,
        context_length=context_length,
        gemma_start=cfg["backbone"]["start"],
        gemma_end=cfg["backbone"]["end"],
        model_dir=cfg["backbone"]["model_dir"],
        stats_path=cfg["stats_matcher"]["path"],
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

    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    print(f"[{cfg['ablation']}/{seed}] trainable: {n_trainable:,}  "
          f"frozen: {n_frozen:,}  device={device}")

    gpu_name = ""
    gpu_mem_gb = 0
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem_gb = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
    _write_meta(out_dir, {
        "trainable_params": n_trainable,
        "frozen_params": n_frozen,
        "gpu": gpu_name,
        "gpu_memory_gb": gpu_mem_gb,
        "raw_state_dim": dataset.raw_state_dim,
        "goal_dim": dataset.goal_dim,
        "effective_state_dim": dataset.state_dim,
    })

    train_cfg = cfg["train"]
    total_iters = train_cfg["total_iterations"]
    eval_every = train_cfg["eval_every"]
    log_every = train_cfg.get("log_every", 1000)
    lr = train_cfg["lr"]
    warmup_iters = train_cfg.get("warmup_iterations", 10000)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        trainable_params,
        lr=lr,
        weight_decay=train_cfg.get("weight_decay", 1e-4),
    )

    save_iter_ckpts = train_cfg.get("save_iter_ckpts", True)
    target_return = float(cfg.get("target_return", 0.0))
    num_eval_episodes = cfg.get("num_eval_episodes", 50)
    max_ep_len = cfg.get("max_ep_len", 1000)

    metrics = {"config": cfg, "train": [], "eval": []}
    metrics_path = out_dir / "metrics.json"

    # Resume from checkpoint (B4): load trainable params, optimizer state,
    # RNG state, iteration counter. ALL or NOTHING — if any piece is missing,
    # fail loud rather than silently start fresh.
    start_iter = 0
    if resume_run_id is not None:
        from infra.resume import find_resume_checkpoint, load_rng_state
        ckpt_path = find_resume_checkpoint(resume_run_id)
        if ckpt_path is None:
            raise FileNotFoundError(
                f"resume_run_id={resume_run_id} but no last.pt found"
            )
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        # Trainable params
        own = dict(model.named_parameters())
        for name, tensor in ckpt["trainable"].items():
            if name not in own:
                raise KeyError(f"resume: trainable param '{name}' not in model")
            own[name].data.copy_(tensor.to(device))
        # Optimizer state
        if "optimizer" in ckpt:
            opt.load_state_dict(ckpt["optimizer"])
        else:
            print("[resume] WARNING: no optimizer state in ckpt; AdamW moments lost")
        # RNG state
        if "rng" in ckpt:
            load_rng_state(ckpt["rng"])
        else:
            print("[resume] WARNING: no RNG state in ckpt; resume non-deterministic")
        start_iter = int(ckpt["iteration"]) + 1
        # Restore prior metrics so the json append-history is preserved.
        if metrics_path.exists():
            metrics = json.loads(metrics_path.read_text())
            metrics["config"] = cfg
        print(f"[resume] {resume_run_id}: starting at iter {start_iter}")

    data_iter = iter(dataloader)
    t_start = time.time()

    for iteration in range(start_iter, total_iters):
        if iteration < warmup_iters:
            cur_lr = lr * (iteration + 1) / warmup_iters
        else:
            cur_lr = lr
        for g in opt.param_groups:
            g["lr"] = cur_lr

        batch = next(data_iter, None)
        if batch is None:
            data_iter = iter(dataloader)
            batch = next(data_iter)

        states = batch["states"].to(device)
        actions = batch["actions"].to(device)
        rtg = batch["returns_to_go"].to(device)
        mask = batch["mask"].to(device)

        action_preds = model(rtg, states, actions)

        action_loss = ((action_preds - actions) ** 2).mean(dim=-1)
        action_loss = (action_loss * mask).sum() / mask.sum()

        opt.zero_grad()
        action_loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(
            trainable_params, train_cfg.get("grad_clip", 0.25)
        ).item()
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
            capture_traces = bool(cfg.get("capture_eval_traces", True))
            eval_result = evaluate_ogbench(
                model=model,
                env=dataset.env,
                target_return=target_return,
                state_mean=dataset.state_mean,
                state_std=dataset.state_std,
                goal=dataset.goal,
                num_episodes=num_eval_episodes,
                device=device,
                context_length=context_length,
                max_ep_len=max_ep_len,
                capture_traces=capture_traces,
            )
            # Pop traces out of metrics to keep metrics.json small.
            traces = eval_result.pop("_traces", None)
            print(f"  eval iter {iteration}: "
                  f"success={eval_result['success_rate']:.1f}% "
                  f"±{eval_result['success_std']:.1f}  "
                  f"raw_return={eval_result['mean_return']:.1f}  "
                  f"ep_len={eval_result['mean_length']:.0f}")
            eval_entry = {"iteration": iteration, **eval_result}
            metrics["eval"].append(eval_entry)
            if traces is not None:
                trace_dir = out_dir / "rollout_traces"
                trace_dir.mkdir(exist_ok=True)
                trace_path = trace_dir / f"eval_iter_{iteration:06d}.npz"
                # Concatenate per-episode arrays with episode-end markers.
                states_cat = np.concatenate([t["states"] for t in traces], axis=0)
                actions_cat = np.concatenate([t["actions"] for t in traces], axis=0)
                rewards_cat = np.concatenate([t["rewards"] for t in traces], axis=0)
                ep_lens = np.array([len(t["rewards"]) for t in traces], dtype=np.int32)
                ep_succ = np.array([t["success"] for t in traces], dtype=bool)
                ep_ret = np.array([t["ep_return"] for t in traces], dtype=np.float32)
                np.savez(
                    trace_path,
                    run_id=run_id or "",
                    iteration=iteration,
                    states=states_cat,
                    actions=actions_cat,
                    rewards=rewards_cat,
                    ep_lens=ep_lens,
                    ep_success=ep_succ,
                    ep_return=ep_ret,
                )

            with open(metrics_path, "w") as f:
                json.dump(metrics, f, indent=2)

            from infra.resume import save_rng_state
            ckpt = {
                # provenance — naming-convention §3
                "run_id": run_id or "",
                "phase": cfg.get("_phase", "phase1"),
                "parent_run_id": cfg.get("_parent_run_id"),
                "git_sha": _git_sha_value,
                "iteration": iteration,
                "created_at": _dt.datetime.utcnow().isoformat() + "Z",
                # state
                "trainable": {
                    n: p.detach().cpu()
                    for n, p in model.named_parameters() if p.requires_grad
                },
                "optimizer": opt.state_dict(),
                "rng": save_rng_state(),
                "config": cfg,
                "state_mean": dataset.state_mean,
                "state_std": dataset.state_std,
                "goal": dataset.goal,
            }
            tmp_last = ckpt_dir / "last.pt.tmp"
            torch.save(ckpt, tmp_last)
            tmp_last.replace(ckpt_dir / "last.pt")
            if save_iter_ckpts:
                torch.save(ckpt, ckpt_dir / f"iter_{iteration:06d}.pt")
            # Persist volume so a re-spawned container after preemption can
            # read this ckpt. Without explicit commit, the new container only
            # sees the volume state at app-start time.
            if post_ckpt_hook is not None:
                post_ckpt_hook()
            # Mid-training registry update — checkpoint_iter for orchestrator
            # to know how far we got.
            if run_id is not None:
                from infra import registry as _reg
                _reg.update_run(run_id, checkpoint_iter=int(iteration))
            _write_meta(out_dir, {
                "iterations_reached": iteration,
                "last_eval_utc": _dt.datetime.utcnow().isoformat() + "Z",
            })

    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    from infra.resume import save_rng_state
    torch.save({
        "run_id": run_id or "",
        "phase": cfg.get("_phase", "phase1"),
        "parent_run_id": cfg.get("_parent_run_id"),
        "git_sha": _git_sha_value,
        "iteration": total_iters,
        "created_at": _dt.datetime.utcnow().isoformat() + "Z",
        "trainable": {
            n: p.detach().cpu()
            for n, p in model.named_parameters() if p.requires_grad
        },
        "optimizer": opt.state_dict(),
        "rng": save_rng_state(),
        "config": cfg,
        "state_mean": dataset.state_mean,
        "state_std": dataset.state_std,
        "goal": dataset.goal,
    }, ckpt_dir / "final.pt")

    # G1: best_eval.json — pointer to best-iter checkpoint per CLAUDE.md
    # best-checkpoint protocol.
    if metrics["eval"]:
        best = max(metrics["eval"], key=lambda e: e["success_rate"])
        best_iter = int(best["iteration"])
        best_ckpt = ckpt_dir / f"iter_{best_iter:06d}.pt"
        if not best_ckpt.exists():
            # If save_iter_ckpts=False, the best ckpt may equal final.pt or
            # the last.pt at that iteration. Document the path that exists.
            best_ckpt = ckpt_dir / "final.pt" if best_iter == total_iters else ckpt_dir / "last.pt"
        (out_dir / "best_eval.json").write_text(json.dumps({
            "run_id": run_id or "",
            "best_iter": best_iter,
            "best_success_rate": best["success_rate"],
            "best_success_std": best["success_std"],
            "best_mean_return": best["mean_return"],
            "best_ckpt_path": str(best_ckpt),
            "n_eval_points": len(metrics["eval"]),
        }, indent=2))

    # End-of-Phase-1 mechanism snapshot — one calibration batch with
    # activations + per-head attention weights. ~5-10 MB. Skip for Phase 2
    # (parent Phase-1 already has it).
    if cfg.get("_phase", "phase1") in ("phase1", "phase1b") and cfg.get("capture_mechanism_snapshot", True):
        from .mechanism_snapshot import capture_mechanism_snapshot
        snapshot_path = out_dir / "mechanism_snapshot.npz"
        print(f"  Capturing end-of-training mechanism snapshot → {snapshot_path}")
        capture_mechanism_snapshot(
            model=model, dataset=dataset,
            out_path=snapshot_path,
            run_id=run_id or "",
            batch_size=cfg.get("mechanism_batch_size", 8),
            device=device,
        )

    # G6: cost.json — per-run $ ledger (derived; no spend involved).
    if run_id is not None:
        from infra import registry as _reg
        from infra.hardware import gpu_hourly_rate
        _row = _reg.get_run(run_id)
        if _row is not None and _row.get("started_at") is not None and _row.get("gpu_allocated"):
            wall_hours = (int(time.time()) - _row["started_at"]) / 3600.0
            rate = gpu_hourly_rate(_row["gpu_allocated"])
            cost = wall_hours * rate
            (out_dir / "cost.json").write_text(json.dumps({
                "run_id": run_id,
                "gpu_allocated": _row["gpu_allocated"],
                "gpu_hourly_rate_usd": rate,
                "started_at_utc": _dt.datetime.utcfromtimestamp(_row["started_at"]).isoformat() + "Z",
                "completed_at_utc": _dt.datetime.utcnow().isoformat() + "Z",
                "wall_clock_hours": round(wall_hours, 4),
                "cost_usd": round(cost, 4),
            }, indent=2))
            # Also mirror into registry for cross-run aggregation.
            _reg.update_run(run_id, cost_usd=round(cost, 4))

    _write_meta(out_dir, {
        "iterations_reached": total_iters,
        "ended_utc": _dt.datetime.utcnow().isoformat() + "Z",
        "status": "completed",
    })

    # Mark complete in registry.
    if run_id is not None:
        from infra import registry as _reg
        _reg.update_run(run_id, status="completed",
                        completed_at=int(time.time()),
                        checkpoint_iter=int(total_iters))

    # Stop heartbeat thread cleanly.
    if heartbeat_stop is not None:
        heartbeat_stop.set()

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
