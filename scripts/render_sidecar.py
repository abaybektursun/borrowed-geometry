"""Sidecar renderer — watches runs/<tag>/checkpoints/last.pt, renders on every
new checkpoint. Runs as a separate process; shares the GPU with the trainer
(training ~17 GB, render ~7 GB on L40S 46 GB).

Polls every --poll-secs per run dir. When `last.pt` mtime advances and is
stable, copies it to `checkpoints/last.pt.snap{iter}` (race-safe), renders
N episodes into `runs/<tag>/renders/iter_<N:06d>/`, then deletes the snapshot.

Usage:
    python scripts/render_sidecar.py \
        --run runs/GemmaDT_walker2d_s1337 \
        --run runs/GemmaDT_hopper_s1337 \
        --run runs/GemmaDT_halfcheetah_s1337 \
        --num-episodes 3 --poll-secs 60

Each run dir must contain a `config.yaml` (trainer writes this at start).
Stop with Ctrl-C.
"""
import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch
import yaml


def snapshot_and_render(run_dir, last_pt, num_episodes, max_steps, fps, device, script_path):
    """Snapshot last.pt, render N episodes, clean up snapshot."""
    ckpt = torch.load(last_pt, map_location="cpu", weights_only=False)
    iteration = int(ckpt["iteration"])
    del ckpt

    config_path = run_dir / "config.yaml"
    if not config_path.exists():
        raise FileNotFoundError(f"no config.yaml in {run_dir}")

    snap = last_pt.parent / f"last.pt.snap{iteration}"
    shutil.copy2(last_pt, snap)

    out_dir = run_dir / "renders" / f"iter_{iteration:06d}"
    print(f"[render] {run_dir.name} iter {iteration} -> {out_dir}", flush=True)

    cmd = [
        sys.executable, "-u", str(script_path),
        "--checkpoint", str(snap),
        "--config", str(config_path),
        "--out-dir", str(out_dir),
        "--num-episodes", str(num_episodes),
        "--max-steps", str(max_steps),
        "--fps", str(fps),
        "--device", device,
    ]
    try:
        subprocess.run(cmd, check=True)
    finally:
        snap.unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True,
                    help="Path to runs/<tag>/ dir. Repeat for each run.")
    ap.add_argument("--num-episodes", type=int, default=3)
    ap.add_argument("--max-steps", type=int, default=1000)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--poll-secs", type=float, default=60.0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    run_dirs = [Path(r) for r in args.run]
    script_path = Path(__file__).parent / "render_d4rl_rollout.py"
    assert script_path.exists(), script_path

    last_mtime = {r: 0.0 for r in run_dirs}
    print(f"[sidecar] watching {len(run_dirs)} runs, poll={args.poll_secs}s", flush=True)

    while True:
        for run_dir in run_dirs:
            last_pt = run_dir / "checkpoints" / "last.pt"
            if not last_pt.exists():
                continue
            mtime = last_pt.stat().st_mtime
            if mtime <= last_mtime[run_dir]:
                continue
            time.sleep(5)
            if last_pt.stat().st_mtime != mtime:
                continue
            try:
                snapshot_and_render(
                    run_dir, last_pt,
                    args.num_episodes, args.max_steps,
                    args.fps, args.device, script_path,
                )
                last_mtime[run_dir] = mtime
            except Exception as e:
                print(f"[render-error] {run_dir}: {e}", flush=True)
        time.sleep(args.poll_secs)


if __name__ == "__main__":
    main()
