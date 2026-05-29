"""Re-render saved trajectory .npz at arbitrary resolution / camera.

Usage:
  python scripts/rerender_rollouts.py \
      --npz runs/phase3__sceneT4_iql_1L24_lr1e4__s42__.../rollouts.npz \
      --dataset scene-play-singletask-task4-v0 \
      --out rollouts_1080p.mp4 \
      --width 1920 --height 1080 --fps 60

Replays raw qpos/qvel through the MJCF env to produce frames at any
resolution + camera angle. Independent of the original training run
(only needs OGBench env + MuJoCo). Should run anywhere with mujoco
installed (CPU is fine).
"""

from __future__ import annotations
import argparse
import sys
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True, help="Path to rollouts.npz")
    ap.add_argument("--dataset", required=True,
                    help="OGBench dataset name (matches the training run env)")
    ap.add_argument("--out", default=None,
                    help="Output MP4 path (default: alongside .npz)")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--camera", type=str, default=None,
                    help="MuJoCo camera name/id (default: first defined camera)")
    ap.add_argument("--max_episodes", type=int, default=None)
    args = ap.parse_args()

    import imageio.v2 as imageio
    import ogbench

    npz_path = Path(args.npz)
    out_path = Path(args.out) if args.out else npz_path.with_name(
        f"{npz_path.stem}_{args.width}x{args.height}.mp4")

    print(f"[rerender] loading {npz_path}")
    data = np.load(npz_path, allow_pickle=False)
    n_eps = int(data["meta_episodes"])
    if args.max_episodes:
        n_eps = min(n_eps, args.max_episodes)
    print(f"[rerender] {n_eps} episodes; building env {args.dataset!r}")

    env, _, _ = ogbench.make_env_and_datasets(
        args.dataset, compact_dataset=False, render_mode="rgb_array",
    )

    # Set offscreen resolution.
    unwrapped = getattr(env, "unwrapped", env)
    try:
        if hasattr(unwrapped, "model") and hasattr(unwrapped.model, "vis"):
            unwrapped.model.vis.global_.offwidth = args.width
            unwrapped.model.vis.global_.offheight = args.height
    except Exception as e:
        print(f"[rerender] resolution config warn: {e}")

    all_frames = []
    sep = None
    for i in range(n_eps):
        seed = int(data["meta_seeds"][i])
        steps = int(data["meta_steps"][i])
        success = bool(data["meta_success"][i])
        qpos_seq = data[f"ep{i:02d}_qpos"]
        qvel_seq = data[f"ep{i:02d}_qvel"]
        actions  = data[f"ep{i:02d}_actions"]
        env.reset(seed=seed)
        ep_frames = []
        for t in range(steps):
            # Replay either via stored qpos/qvel (deterministic) OR step through actions.
            if qpos_seq.shape[0] > t and qvel_seq.shape[0] > t:
                try:
                    unwrapped.data.qpos[:] = qpos_seq[t]
                    unwrapped.data.qvel[:] = qvel_seq[t]
                    if hasattr(unwrapped, "_forward"):
                        unwrapped._forward()
                    elif hasattr(unwrapped, "forward"):
                        unwrapped.forward()
                except Exception as e:
                    print(f"[rerender] qpos replay failed at ep{i} t{t}: {e}; falling back to action replay")
                    env.step(actions[t])
            else:
                env.step(actions[t])
            try:
                rgb = env.render() if args.camera is None else env.render(camera=args.camera)
            except TypeError:
                rgb = env.render()
            if rgb is not None:
                ep_frames.append(np.asarray(rgb))
        print(f"[rerender] ep{i} seed={seed} success={success} frames={len(ep_frames)}")
        if sep is None and ep_frames:
            sep = np.zeros_like(ep_frames[0])
        if i > 0 and sep is not None:
            for _ in range(15):
                all_frames.append(sep)
        all_frames.extend(ep_frames)

    if not all_frames:
        print("[rerender] no frames; aborting")
        sys.exit(1)
    print(f"[rerender] writing {len(all_frames)} frames @ {args.fps} fps -> {out_path}")
    imageio.mimwrite(str(out_path), all_frames, fps=args.fps, codec="libx264",
                     quality=10, macro_block_size=1,
                     ffmpeg_params=["-preset", "slow", "-crf", "17",
                                    "-pix_fmt", "yuv420p"])
    print(f"[rerender] done: {out_path.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
