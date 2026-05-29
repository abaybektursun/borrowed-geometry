"""Per-head sweep on 1L27 and 1L28 cube_iql checkpoints.

Reviewer's Simpson's-paradox check: if ρ(TxtCopy, ablation drop) is positive
(anti-correlated with harm) within EVERY layer hosting a named head, the
slice-level enrichment is a multilevel artifact.

L27 hosts 3 named heads (L27.28, L27.2, L27.3). L28 hosts L28.2 (top-2 ablation
on CA R90 from §4.3).
"""

from __future__ import annotations

import time
import modal


L27_CKPT = "/vol/data/runs/phase2__layerab_cube_double_iql_1L27_lr1e4__s42__20260429T0430Z/checkpoints/final.pt"
L28_CKPT = "/vol/data/runs/phase2__layerab_cube_double_iql_1L28_lr1e4__s42__20260429T0538Z/checkpoints/final.pt"


def main():
    e4 = modal.Function.from_name("ntm-frozen-gemma-tier1", "e4_ablate")

    handles = []
    # Baseline + 32 ablations per layer (66 jobs total)
    for layer, ckpt in [(27, L27_CKPT), (28, L28_CKPT)]:
        h = e4.spawn(task="cube_iql", ckpt_path=ckpt,
                     kill_heads=[], n_eps=30,
                     out_subpath=f"cube_l{layer}_baseline.json")
        handles.append((f"L{layer}_base", h))
        for hd in range(32):
            h = e4.spawn(task="cube_iql", ckpt_path=ckpt,
                         kill_heads=[[layer, hd]], n_eps=30,
                         out_subpath=f"cube_l{layer}_L{layer}.{hd}.json")
            handles.append((f"L{layer}.{hd}", h))

    print(f"Spawned {len(handles)} jobs.\n")
    t0 = time.time()
    for label, h in handles:
        result = h.get()
        out = result.get("out", "?") if isinstance(result, dict) else result
        print(f"[{int(time.time()-t0):>5}s]  [{label:<10}] {out}")
    print(f"\nDone in {(time.time()-t0)/60:.1f} min.")


if __name__ == "__main__":
    main()
