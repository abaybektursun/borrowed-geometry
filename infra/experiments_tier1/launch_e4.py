"""Launch full E4 sweep at n=30 (cube_iql L26 + Walker2d-DT L25-29).

Per-task slice-aware head filtering: each task's slice may exclude some
NAMED4 heads (e.g. cube_iql L26-only excludes all L27/L28 named heads).

Total jobs:
  cube_iql:   baseline + L26.28 (named, in slice) + 2 neg-control = 4
  walker_dt:  baseline + L26.28/L27.28/L27.2/L27.3 (named, all in L25-29 slice)
              + 2 neg-control = 7

= 11 jobs at n=30. Wall: ~10-20 min depending on episode duration.

Usage:
    python -m infra.experiments_tier1.launch_e4 --n-eps 30
"""

from __future__ import annotations

import argparse
import time

import modal


# §4.3 named cross-measurement heads.
NAMED4 = [(27, 28), (26, 28), (27, 2), (27, 3)]

# Negative-control heads: low TxtCopy, layer-matched. From e3_permutation
# script we know L26.5 has TxtCopy ratio ~0.5x (low). L27.15 also low.
NEG_CONTROL = [(26, 5), (27, 15)]


# Task descriptors.
CUBE_CKPT = ("/vol/data/runs/"
             "phase2__layerab_cube_double_iql_1L26_lr1e4__s1337__20260429T0750Z/"
             "checkpoints/final.pt")
CUBE_LAYER_RANGE = (26, 26)  # cfg.backbone.start=26, end=26

WALKER_CKPT = "/vol/compress/runs/E0_5L_cosine_walker2d_s42/checkpoints/final.pt"
WALKER_LAYER_RANGE = (25, 29)


def heads_in_range(heads: list[tuple[int, int]],
                   layer_range: tuple[int, int]) -> list[tuple[int, int]]:
    lo, hi = layer_range
    return [(L, h) for L, h in heads if lo <= L <= hi]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-eps", type=int, default=30)
    args = ap.parse_args()

    e4 = modal.Function.from_name("ntm-frozen-gemma-tier1", "e4_ablate")

    handles = []

    # cube_iql: only L26 heads in slice.
    cube_named   = heads_in_range(NAMED4,      CUBE_LAYER_RANGE)
    cube_neg     = heads_in_range(NEG_CONTROL, CUBE_LAYER_RANGE)
    print(f"cube_iql L{CUBE_LAYER_RANGE[0]}-{CUBE_LAYER_RANGE[1]}: "
          f"named heads in slice = {cube_named}, neg-control = {cube_neg}")

    h = e4.spawn(task="cube_iql", ckpt_path=CUBE_CKPT,
                 kill_heads=[], n_eps=args.n_eps,
                 out_subpath=f"cube_n{args.n_eps}_baseline.json")
    handles.append(("cube_baseline", h))
    for L, hd in cube_named:
        h = e4.spawn(task="cube_iql", ckpt_path=CUBE_CKPT,
                     kill_heads=[[L, hd]], n_eps=args.n_eps,
                     out_subpath=f"cube_n{args.n_eps}_L{L}.{hd}.json")
        handles.append((f"cube_L{L}.{hd}_NAMED", h))
    for L, hd in cube_neg:
        h = e4.spawn(task="cube_iql", ckpt_path=CUBE_CKPT,
                     kill_heads=[[L, hd]], n_eps=args.n_eps,
                     out_subpath=f"cube_n{args.n_eps}_NEG_L{L}.{hd}.json")
        handles.append((f"cube_L{L}.{hd}_NEG", h))

    # walker_dt: all named heads should be in L25-29 slice EXCEPT L24.* (none in NAMED4).
    walker_named = heads_in_range(NAMED4,      WALKER_LAYER_RANGE)
    walker_neg   = heads_in_range(NEG_CONTROL, WALKER_LAYER_RANGE)
    print(f"walker_dt L{WALKER_LAYER_RANGE[0]}-{WALKER_LAYER_RANGE[1]}: "
          f"named heads in slice = {walker_named}, neg-control = {walker_neg}")

    h = e4.spawn(task="walker_dt", ckpt_path=WALKER_CKPT,
                 kill_heads=[], n_eps=args.n_eps,
                 out_subpath=f"walker_n{args.n_eps}_baseline.json")
    handles.append(("walker_baseline", h))
    for L, hd in walker_named:
        h = e4.spawn(task="walker_dt", ckpt_path=WALKER_CKPT,
                     kill_heads=[[L, hd]], n_eps=args.n_eps,
                     out_subpath=f"walker_n{args.n_eps}_L{L}.{hd}.json")
        handles.append((f"walker_L{L}.{hd}_NAMED", h))
    for L, hd in walker_neg:
        h = e4.spawn(task="walker_dt", ckpt_path=WALKER_CKPT,
                     kill_heads=[[L, hd]], n_eps=args.n_eps,
                     out_subpath=f"walker_n{args.n_eps}_NEG_L{L}.{hd}.json")
        handles.append((f"walker_L{L}.{hd}_NEG", h))

    print(f"\nSpawned {len(handles)} jobs. Waiting...\n")
    t0 = time.time()
    for label, h in handles:
        result = h.get()
        out = result.get("out", "?") if isinstance(result, dict) else result
        print(f"[{int(time.time()-t0):>5}s]  [{label:<28}] {out}")
    print(f"\nDone in {(time.time()-t0)/60:.1f} min.")
    print("Pull results: modal volume get ntm-ogb-runs-data tier1/e4/ ./results/tier1/e4/")


if __name__ == "__main__":
    main()
