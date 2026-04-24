"""Replay a saved .npz trajectory to render a fresh mp4 at any fps/resolution.

The .npz stores (seed, actions) — MuJoCo is deterministic given initial state
+ actions, so replay is bit-exact. qpos/qvel are also stored for sanity check.

Usage:
    python scripts/replay_d4rl_trajectory.py \
        --traj renders/walker2d_s1337_iter10k/ep00_len1000_score74.8.npz \
        --out ep00_hq.mp4 \
        --width 640 --height 480 --fps 60
"""
import argparse
from pathlib import Path

import gymnasium
import imageio.v2 as imageio
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj", required=True, help="Path to .npz trajectory")
    ap.add_argument("--out", required=True, help="Output mp4 path")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--width", type=int, default=480)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--quality", type=int, default=8,
                    help="imageio libx264 quality 0-10 (higher=better). "
                         "Use 10 for near-lossless.")
    ap.add_argument("--verify-qpos", action="store_true",
                    help="Assert replayed qpos matches recorded (sanity)")
    args = ap.parse_args()

    d = np.load(args.traj, allow_pickle=False)
    env_id = str(d["env_id"])
    seed = int(d["seed"])
    actions = d["actions"]
    recorded_qpos = d["qpos"]

    env = gymnasium.make(env_id, render_mode="rgb_array",
                         width=args.width, height=args.height)
    obs, _ = env.reset(seed=seed)
    mj_data = env.unwrapped.data

    if args.verify_qpos:
        assert np.allclose(mj_data.qpos, recorded_qpos[0]), \
            f"initial qpos mismatch: {mj_data.qpos} vs {recorded_qpos[0]}"

    frames = [env.render()]
    for t, a in enumerate(actions):
        obs, reward, terminated, truncated, _ = env.step(a.astype(np.float32))
        frames.append(env.render())
        if args.verify_qpos and t + 1 < len(recorded_qpos):
            assert np.allclose(mj_data.qpos, recorded_qpos[t + 1], atol=1e-6), \
                f"qpos drift at step {t+1}"
        if terminated or truncated:
            break

    env.close()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    imageio.mimwrite(args.out, frames, fps=args.fps, codec="libx264",
                     quality=args.quality, macro_block_size=1)
    print(f"wrote {len(frames)} frames -> {args.out} ({args.width}x{args.height} @ {args.fps}fps)")


if __name__ == "__main__":
    main()
