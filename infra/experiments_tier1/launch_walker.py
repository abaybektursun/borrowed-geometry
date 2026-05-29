"""Re-run walker_dt jobs at n=30 after the per-layer head_dim fix.

Skips baseline (already done in earlier launch).
"""

from __future__ import annotations

import time

import modal


NAMED4 = [(27, 28), (26, 28), (27, 2), (27, 3)]
NEG_CONTROL = [(26, 5), (27, 15)]
WALKER_CKPT = "/vol/compress/runs/E0_5L_cosine_walker2d_s42/checkpoints/final.pt"
WALKER_LAYER_RANGE = (25, 29)


def heads_in_range(heads, lo_hi):
    lo, hi = lo_hi
    return [(L, h) for L, h in heads if lo <= L <= hi]


def main():
    e4 = modal.Function.from_name("ntm-frozen-gemma-tier1", "e4_ablate")

    walker_named = heads_in_range(NAMED4,      WALKER_LAYER_RANGE)
    walker_neg   = heads_in_range(NEG_CONTROL, WALKER_LAYER_RANGE)
    print(f"walker_dt L{WALKER_LAYER_RANGE[0]}-{WALKER_LAYER_RANGE[1]}")
    print(f"  named: {walker_named}")
    print(f"  neg:   {walker_neg}")

    handles = []
    for L, hd in walker_named:
        h = e4.spawn(task="walker_dt", ckpt_path=WALKER_CKPT,
                     kill_heads=[[L, hd]], n_eps=30,
                     out_subpath=f"walker_n30_L{L}.{hd}.json")
        handles.append((f"walker_L{L}.{hd}_NAMED", h))
    for L, hd in walker_neg:
        h = e4.spawn(task="walker_dt", ckpt_path=WALKER_CKPT,
                     kill_heads=[[L, hd]], n_eps=30,
                     out_subpath=f"walker_n30_NEG_L{L}.{hd}.json")
        handles.append((f"walker_L{L}.{hd}_NEG", h))

    print(f"\nSpawned {len(handles)} jobs.")
    t0 = time.time()
    for label, h in handles:
        result = h.get()
        out = result.get("out", "?") if isinstance(result, dict) else result
        print(f"[{int(time.time()-t0):>5}s]  [{label:<28}] {out}")
    print(f"\nDone in {(time.time()-t0)/60:.1f} min.")


if __name__ == "__main__":
    main()
