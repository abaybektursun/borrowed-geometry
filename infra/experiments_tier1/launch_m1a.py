"""M1a — per-head sweep on cube_iql 1L26 baseline.

Validates that L26.28's −53pt collapse is at the EXTREME of the L26 head
distribution, not coincidence. Ablate all 32 heads in L26 one-at-a-time at
n=30 and rank by Δ-from-baseline.

Reuses the n=30 baseline + L26.28 + L26.5 NEG already computed in earlier
launch_e4.py sweep (output_subpath cube_n30_*.json). Launches the
remaining 30 heads.

Usage:
    python -m infra.experiments_tier1.launch_m1a
"""

from __future__ import annotations

import time
import modal


CUBE_CKPT = ("/vol/data/runs/"
             "phase2__layerab_cube_double_iql_1L26_lr1e4__s1337__20260429T0750Z/"
             "checkpoints/final.pt")

# Skip these — we already have results at n=30 from earlier sweep.
ALREADY_DONE = {(26, 28), (26, 5)}


def main():
    e4 = modal.Function.from_name("ntm-frozen-gemma-tier1", "e4_ablate")

    todo = [(26, h) for h in range(32) if (26, h) not in ALREADY_DONE]
    print(f"L26 per-head sweep: {len(todo)} heads remaining "
          f"(skipping {sorted(ALREADY_DONE)} already done)")

    handles = []
    for L, h in todo:
        out = f"cube_n30_L{L}.{h}.json"
        handle = e4.spawn(task="cube_iql", ckpt_path=CUBE_CKPT,
                          kill_heads=[[L, h]], n_eps=30,
                          out_subpath=out)
        handles.append((f"L{L}.{h}", handle))

    print(f"Spawned {len(handles)} jobs.\n")
    t0 = time.time()
    for label, h in handles:
        result = h.get()
        out = result.get("out", "?") if isinstance(result, dict) else result
        print(f"[{int(time.time()-t0):>5}s]  [{label:<8}] {out}")
    print(f"\nDone in {(time.time()-t0)/60:.1f} min.")


if __name__ == "__main__":
    main()
