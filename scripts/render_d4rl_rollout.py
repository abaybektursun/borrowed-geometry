"""Render D4RL Decision Transformer rollouts — lossless trajectory + mp4 preview.

For each episode:
  1. Replays the policy deterministically (seed = ep * 1000).
  2. Saves a .npz with (seed, actions, rewards, qpos, qvel, observations) —
     the lossless minimal representation. Can re-render at any resolution /
     camera angle via scripts/replay_d4rl_trajectory.py.
  3. Saves a .mp4 preview (libx264, quality=8 — lossy but fine for a quick
     look; regenerate from the .npz if you need lossless video).

The .npz is ~100KB per 1000-step episode; the .mp4 is ~1-5MB. Keep the
.npz as the archival artifact.

Usage:
    python scripts/render_d4rl_rollout.py \
        --checkpoint results/GemmaDT_walker2d/1337/last.pt \
        --config configs/GemmaDT_walker2d_medium_s1337.yaml \
        --out-dir renders/walker2d_s1337_iter10k \
        --num-episodes 3 --max-steps 1000

Needs: imageio, imageio-ffmpeg. Install with: pip install imageio imageio-ffmpeg
"""
import argparse
from pathlib import Path

import gymnasium
import imageio.v2 as imageio
import numpy as np
import torch
import yaml

from src.models.gemma_decision_transformer import GemmaDecisionTransformer
from src.train_d4rl import GYM_ENV_IDS, TARGET_RETURNS, normalize_score


@torch.no_grad()
def render_rollout(model, env_name, target_return, state_mean, state_std,
                   out_dir, num_episodes, max_steps, device, context_length, fps):
    model.eval()
    env_id = GYM_ENV_IDS[env_name.lower()]
    env = gymnasium.make(env_id, render_mode="rgb_array")
    state_dim = model.state_dim
    action_dim = model.action_dim

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    env_base = env_name.split("-")[0].lower()
    all_scores = []

    for ep in range(num_episodes):
        seed = ep * 1000
        obs, _ = env.reset(seed=seed)

        states = torch.zeros(1, context_length, state_dim, device=device, dtype=torch.float32)
        actions = torch.zeros(1, context_length, action_dim, device=device, dtype=torch.float32)
        rtg = torch.zeros(1, context_length, 1, device=device, dtype=torch.float32)

        obs_norm = (obs - state_mean) / state_std
        states[0, -1] = torch.from_numpy(obs_norm).float().to(device)
        rtg[0, -1, 0] = target_return

        mj_data = env.unwrapped.data
        frames = [env.render()]
        traj_qpos = [mj_data.qpos.copy()]
        traj_qvel = [mj_data.qvel.copy()]
        traj_obs = [obs.copy()]
        traj_act, traj_rew = [], []

        ep_return = 0.0
        for t in range(max_steps):
            action = model.get_action(rtg, states, actions)
            action_np = action.detach().cpu().numpy()
            action_np = np.clip(action_np, env.action_space.low, env.action_space.high)

            obs, reward, terminated, truncated, _ = env.step(action_np)
            frames.append(env.render())
            traj_qpos.append(mj_data.qpos.copy())
            traj_qvel.append(mj_data.qvel.copy())
            traj_obs.append(obs.copy())
            traj_act.append(action_np.copy())
            traj_rew.append(float(reward))
            ep_return += reward
            if terminated or truncated:
                break

            obs_norm = (obs - state_mean) / state_std
            if t + 1 < context_length:
                idx = context_length - t - 2
                states[0, idx] = torch.from_numpy(obs_norm).float().to(device)
                actions[0, idx + 1] = torch.from_numpy(action_np).float().to(device)
                rtg[0, idx, 0] = rtg[0, idx + 1, 0] - reward
            else:
                states[0, :-1] = states[0, 1:].clone()
                actions[0, :-1] = actions[0, 1:].clone()
                rtg[0, :-1] = rtg[0, 1:].clone()
                states[0, -1] = torch.from_numpy(obs_norm).float().to(device)
                actions[0, -2] = torch.from_numpy(action_np).float().to(device)
                rtg[0, -1, 0] = rtg[0, -2, 0] - reward

        score = normalize_score(env_base, ep_return)
        all_scores.append(score)

        stem = out_dir / f"ep{ep:02d}_len{len(frames)}_score{score:.1f}"
        np.savez_compressed(
            f"{stem}.npz",
            seed=seed,
            env_id=env_id,
            target_return=target_return,
            qpos=np.stack(traj_qpos),
            qvel=np.stack(traj_qvel),
            obs=np.stack(traj_obs),
            actions=np.stack(traj_act),
            rewards=np.array(traj_rew, dtype=np.float32),
            ep_return=float(ep_return),
            normalized_score=float(score),
        )
        imageio.mimwrite(f"{stem}.mp4", frames, fps=fps, codec="libx264",
                         quality=8, macro_block_size=1)
        print(f"  ep {ep}: score={score:.1f} len={len(frames)} return={ep_return:.1f} -> {stem}.{{npz,mp4}}")

    env.close()
    print(f"mean normalized score: {np.mean(all_scores):.1f} ± {np.std(all_scores):.1f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config",
                    help="YAML config (required when --checkpoint is last.pt, "
                         "which omits the config key; optional for checkpoint.pt)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--num-episodes", type=int, default=3)
    ap.add_argument("--max-steps", type=int, default=1000)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    ckpt = torch.load(args.checkpoint, weights_only=False, map_location=args.device)
    if "config" in ckpt:
        cfg = ckpt["config"]
    elif args.config:
        with open(args.config) as f:
            cfg = yaml.safe_load(f)
    else:
        raise ValueError(
            "checkpoint has no 'config' — pass --config path/to/yaml (last.pt case)")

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

    for name, param in model.named_parameters():
        if name in ckpt["trainable"]:
            param.data.copy_(ckpt["trainable"][name].to(args.device))

    target_return = cfg.get("target_return", TARGET_RETURNS.get(env_base, 5000))

    render_rollout(
        model=model,
        env_name=env_name,
        target_return=target_return,
        state_mean=ckpt["state_mean"],
        state_std=ckpt["state_std"],
        out_dir=args.out_dir,
        num_episodes=args.num_episodes,
        max_steps=args.max_steps,
        device=args.device,
        context_length=cfg.get("context_length", 20),
        fps=args.fps,
    )


if __name__ == "__main__":
    main()
