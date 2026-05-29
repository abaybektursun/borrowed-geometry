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


def _record_eval_video(
    agent, env, state_mean, state_std, goal_mean, goal_std, goal,
    num_episodes: int, max_ep_len: int, device: str, out_path,
    fps: int = 30, render_width: int = 720, render_height: int = 720,
    target_successes: int = 6, max_attempts: int = 24,
    pad_to_steps: int | None = None, final_freeze_frames: int = 30,
) -> None:
    """Save MP4 + raw trajectory .npz of evaluation rollouts.

    Saves TWO files:
      - {out_path}      : pre-rendered MP4 at (render_width, render_height)
      - {out_path}.npz  : raw per-episode arrays — obs, action, reward,
                         qpos, qvel, success, terminated, truncated.
                         Sufficient to re-render at any resolution / camera
                         later via scripts/rerender_rollouts.py.

    H.264 quality=10 (max), 30 fps default. CRF 17 ≈ visually lossless.
    """
    import imageio.v2 as imageio
    import mujoco
    agent.eval()
    unwrapped = getattr(env, "unwrapped", env)

    # ---- PHASE A: pure inference, no render side-effects ----
    # env.render() during inference calls mj_forward() which perturbs physics
    # state and tanks success rate (90% → 0%). Save qpos/qvel only; render
    # in Phase B from the recorded trajectory.
    successful_eps = []
    unsuccessful_eps = []
    for ep in range(max_attempts):
        seed_used = ep * 1000
        obs, info = env.reset(seed=seed_used)
        ep_obs, ep_acts, ep_rews, ep_qpos, ep_qvel = [], [], [], [], []
        success = False
        for t in range(max_ep_len):
            if hasattr(unwrapped, "data"):
                try:
                    ep_qpos.append(np.array(unwrapped.data.qpos, copy=True))
                    ep_qvel.append(np.array(unwrapped.data.qvel, copy=True))
                except Exception:
                    pass
            ep_obs.append(np.asarray(obs, dtype=np.float32))
            s = (np.asarray(obs, dtype=np.float32) - state_mean) / state_std
            g = (goal - goal_mean) / goal_std
            s_t = torch.from_numpy(s).unsqueeze(0).to(device)
            g_t = torch.from_numpy(g.astype(np.float32)).unsqueeze(0).to(device)
            a = agent.sample_action(s_t, g_t, deterministic=True)
            a_np = a.squeeze(0).cpu().numpy()
            a_np = np.clip(a_np, env.action_space.low, env.action_space.high)
            obs, reward, terminated, truncated, info = env.step(a_np)
            ep_acts.append(a_np.copy())
            ep_rews.append(float(reward))
            if isinstance(info, dict) and info.get("success"):
                success = True
            if terminated or truncated:
                break
        ep_record = {
            "ep_idx": ep, "seed": seed_used,
            "steps": t + 1, "success": success,
            "obs": np.array(ep_obs, dtype=np.float32),
            "actions": np.array(ep_acts, dtype=np.float32),
            "rewards": np.array(ep_rews, dtype=np.float32),
            "qpos": (np.array(ep_qpos, dtype=np.float64)
                     if ep_qpos else np.zeros((0,))),
            "qvel": (np.array(ep_qvel, dtype=np.float64)
                     if ep_qvel else np.zeros((0,))),
            "terminated": terminated, "truncated": truncated,
        }
        if success:
            successful_eps.append(ep_record)
        else:
            unsuccessful_eps.append(ep_record)
        print(f"[video] inference attempt {ep+1}/{max_attempts}: "
              f"success={success} steps={t+1} qpos_dim={ep_record['qpos'].shape} "
              f"({len(successful_eps)} successful so far)")
        if len(successful_eps) >= target_successes:
            break
    agent.train()

    # ---- PHASE B: render selected episodes via mujoco.Renderer ----
    # Set offwidth/offheight on the env's mjModel (after physics has run for
    # all eps) and create a Renderer on a CLONE of the model so we don't risk
    # affecting any future env use.
    chosen_for_render = (successful_eps[:target_successes]
                         + unsuccessful_eps[:max(0, num_episodes - min(len(successful_eps), target_successes))])
    if not chosen_for_render:
        print("[video] no episodes captured")
        return

    big_renderer = None
    try:
        # Bump framebuffer cap on the model. Safe now: agent inference is done.
        unwrapped.model.vis.global_.offwidth = render_width
        unwrapped.model.vis.global_.offheight = render_height
        big_renderer = mujoco.Renderer(unwrapped.model,
                                       height=render_height, width=render_width)
        print(f"[video] mujoco.Renderer built at {render_width}x{render_height}")
    except Exception as e:
        print(f"[video] Renderer init failed: {e}; rendering at native 200x200")

    def _render_at_state(qpos, qvel):
        # Set qpos/qvel, run mj_forward to update derived state, render.
        try:
            unwrapped.data.qpos[:] = qpos
            unwrapped.data.qvel[:] = qvel
            mujoco.mj_forward(unwrapped.model, unwrapped.data)
            if big_renderer is not None:
                big_renderer.update_scene(unwrapped.data)
                return np.asarray(big_renderer.render())
            else:
                return np.asarray(env.render())
        except Exception as e:
            print(f"[video] render failed at state: {e}")
            return None

    for ep in chosen_for_render:
        frames = []
        for t in range(ep["steps"]):
            if t < len(ep["qpos"]):
                rgb = _render_at_state(ep["qpos"][t], ep["qvel"][t])
                if rgb is not None and rgb.size > 0:
                    frames.append(rgb)
        ep["frames"] = frames
    chosen = chosen_for_render

    # ---- save RAW trajectory data (.npz) for re-rendering at any quality ----
    npz_path = out_path.with_suffix(".npz")
    npz_dict = {}
    for i, ep in enumerate(chosen):
        prefix = f"ep{i:02d}"
        npz_dict[f"{prefix}_obs"]      = ep["obs"]
        npz_dict[f"{prefix}_actions"]  = ep["actions"]
        npz_dict[f"{prefix}_rewards"]  = ep["rewards"]
        npz_dict[f"{prefix}_qpos"]     = ep["qpos"]
        npz_dict[f"{prefix}_qvel"]     = ep["qvel"]
    npz_dict["meta_episodes"] = len(chosen)
    npz_dict["meta_seeds"]    = np.array([ep["seed"]    for ep in chosen])
    npz_dict["meta_steps"]    = np.array([ep["steps"]   for ep in chosen])
    npz_dict["meta_success"]  = np.array([ep["success"] for ep in chosen])
    npz_dict["meta_render_w"] = render_width
    npz_dict["meta_render_h"] = render_height
    np.savez_compressed(npz_path, **npz_dict)
    print(f"[video] raw trajectories saved → {npz_path} "
          f"({npz_path.stat().st_size / 1e6:.1f} MB)")

    # ---- compose MP4 with 15-frame black gaps between episodes ----
    # Optionally pad each episode to a fixed length (last-frame freeze) so
    # multiple videos sync per-episode for side-by-side playback.
    frames = []
    sample = chosen[0]["frames"][0] if chosen[0]["frames"] else None
    if sample is None:
        print("[video] empty frame buffer (no frames captured); raw .npz still saved")
        return
    sep = np.zeros_like(sample)
    for i, ep in enumerate(chosen):
        if i > 0:
            for _ in range(15):
                frames.append(sep)
        ep_frames = list(ep["frames"])
        # Pad ep up to pad_to_steps via last-frame duplication ("hold" pose).
        if pad_to_steps and len(ep_frames) < pad_to_steps:
            last_frame = ep_frames[-1]
            ep_frames += [last_frame] * (pad_to_steps - len(ep_frames))
        # Final freeze on last frame for visual emphasis.
        if final_freeze_frames > 0 and ep_frames:
            ep_frames += [ep_frames[-1]] * final_freeze_frames
        frames.extend(ep_frames)

    n_succ_in_chosen = sum(1 for ep in chosen if ep["success"])
    print(f"[video] writing {len(frames)} frames → {out_path}  "
          f"({sample.shape[1]}×{sample.shape[0]} @ {fps} fps, "
          f"{len(chosen)} eps: {n_succ_in_chosen} successful)")
    imageio.mimwrite(str(out_path), frames, fps=fps, codec="libx264",
                     quality=10, macro_block_size=1,
                     ffmpeg_params=["-preset", "slow", "-crf", "17",
                                    "-pix_fmt", "yuv420p"])
    print(f"[video] done: {out_path.stat().st_size / 1e6:.1f} MB")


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
    render_mode = "rgb_array" if cfg["train"].get("record_video", False) else None
    dataset = OGBenchIQLDataset(cfg["env"]["dataset"], render_mode=render_mode)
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
            # Best-checkpoint snapshot for high-fidelity video recording.
            best_so_far = max((e["success_rate"] for e in metrics["eval"]),
                              default=0.0)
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

    # Optional: record video of N evaluation episodes for paper rendering.
    if cfg["train"].get("record_video", False):
        try:
            # Load BEST checkpoint (highest eval success_rate) before recording.
            best_ckpt = ckpt_dir / "best.pt"
            best_iter = "n/a"
            if best_ckpt.exists():
                ck = torch.load(best_ckpt, map_location=device, weights_only=False)
                best_iter = ck.get("iteration", "n/a")
                trainable = ck["trainable"]
                with torch.no_grad():
                    sd = dict(agent.named_parameters())
                    for n, p in trainable.items():
                        if n in sd:
                            sd[n].data.copy_(p.to(device))
                print(f"[train_iql] loaded best.pt (iter {best_iter}) for video recording")
            else:
                print("[train_iql] no best.pt found; using live agent (iter 100K)")
            n_vid = int(cfg["train"].get("video_episodes", 8))
            video_path = out_dir / "rollouts.mp4"
            print(f"[train_iql] recording {n_vid}-episode video eval -> {video_path}")
            _record_eval_video(
                agent, env=dataset.env,
                state_mean=dataset.state_mean, state_std=dataset.state_std,
                goal_mean=dataset.goal_mean, goal_std=dataset.goal_std,
                goal=dataset.goal,
                num_episodes=n_vid, max_ep_len=cfg["max_ep_len"],
                device=device, out_path=video_path,
            )
            (out_dir / "video_meta.json").write_text(json.dumps({
                "best_iter": best_iter,
                "n_episodes": n_vid,
                "render_w": 720, "render_h": 720, "fps": 30,
            }, indent=2))
            print(f"[train_iql] video saved -> {video_path}")
            if post_ckpt_hook is not None:
                post_ckpt_hook()
        except Exception as e:
            print(f"[train_iql] video recording failed: {e}")
            import traceback; traceback.print_exc()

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
