"""Smoke test launcher for Tier-1 Modal jobs.

Runs minimal validation pass:
  - E4 cube_iql baseline (no ablation, 5 episodes)
  - E4 cube_iql with L26.28 zeroed (5 episodes)

Both run in parallel via .spawn(). Wait for completion + print results.

Usage:
    python -m infra.experiments_tier1.smoke
"""

from __future__ import annotations

import time

import modal

# Lookup the deployed app's functions by name.
e4 = modal.Function.from_name("ntm-frozen-gemma-tier1", "e4_ablate")

CUBE_CKPT = ("/vol/data/runs/"
             "phase2__layerab_cube_double_iql_1L26_lr1e4__s1337__20260429T0750Z/"
             "checkpoints/final.pt")


def main():
    print("Spawning 2 cube_iql smoke jobs (n_eps=5)...")
    t0 = time.time()

    h_baseline = e4.spawn(
        task="cube_iql", ckpt_path=CUBE_CKPT,
        kill_heads=[], n_eps=5,
        out_subpath="cube_smoke_baseline.json",
    )
    h_l26_28 = e4.spawn(
        task="cube_iql", ckpt_path=CUBE_CKPT,
        kill_heads=[[26, 28]], n_eps=5,
        out_subpath="cube_smoke_L26.28.json",
    )

    print(f"  baseline  spawned: {h_baseline.object_id}")
    print(f"  L26.28    spawned: {h_l26_28.object_id}")

    print("\nWaiting...")
    r_base = h_baseline.get()
    print(f"[{int(time.time()-t0):>5}s] baseline: {r_base}")
    r_kill = h_l26_28.get()
    print(f"[{int(time.time()-t0):>5}s] L26.28:   {r_kill}")

    print(f"\nTotal wall: {(time.time()-t0)/60:.1f} min")
    print("Pull results:")
    print("  modal volume get ntm-ogb-runs-data tier1/e4/cube_smoke_baseline.json -")
    print("  modal volume get ntm-ogb-runs-data tier1/e4/cube_smoke_L26.28.json -")


if __name__ == "__main__":
    main()
