"""Cube n=5 head-ablation across seeds (reviewer's Q4).

Reviewer: "n≥5 cube_iql replication needed before publication, not after."

We have 5 cube_iql 1L26 checkpoints at seeds {42, 99, 101, 1337, 2024}.
Head-ablation already done on s1337. Run on remaining 4 seeds + baseline,
plus L26.28 (NAMED) and L26.5 (NEG) for the 3.2× specificity ratio claim.

Total: 4 new seeds × 3 (baseline, L26.28, L26.5) = 12 jobs.
Plus 5 baseline check at higher n if any are unstable.
"""

from __future__ import annotations

import time
import modal


CKPTS = {
    42:   "/vol/data/runs/phase2__layerab_cube_double_iql_1L26_lr1e4__s42__20260429T0430Z/checkpoints/final.pt",
    99:   "/vol/data/runs/phase2__layerab_cube_double_iql_1L26_lr1e4__s99__20260507T2326Z/checkpoints/final.pt",
    101:  "/vol/data/runs/phase2__layerab_cube_double_iql_1L26_lr1e4__s101__20260507T2326Z/checkpoints/final.pt",
    2024: "/vol/data/runs/phase2__layerab_cube_double_iql_1L26_lr1e4__s2024__20260429T0906Z/checkpoints/final.pt",
}

CONDS = {
    "baseline": [],
    "L26.28":   [[26, 28]],
    "L26.5":    [[26, 5]],
}


def main():
    e4 = modal.Function.from_name("ntm-frozen-gemma-tier1", "e4_ablate")

    handles = []
    for seed, ckpt in CKPTS.items():
        for cond, kill in CONDS.items():
            h = e4.spawn(task="cube_iql", ckpt_path=ckpt,
                         kill_heads=kill, n_eps=30,
                         out_subpath=f"cube_n5_s{seed}_{cond}.json")
            handles.append((f"s{seed}_{cond}", h))

    print(f"Spawned {len(handles)} jobs.\n")
    t0 = time.time()
    for label, h in handles:
        result = h.get()
        out = result.get("out", "?") if isinstance(result, dict) else result
        print(f"[{int(time.time()-t0):>5}s]  [{label:<14}] {out}")
    print(f"\nDone in {(time.time()-t0)/60:.1f} min.")


if __name__ == "__main__":
    main()
