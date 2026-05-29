"""M2 — train cube-task1 IQL with FrozenRandomTransformer backbone (NC2).

Tests whether the §3.2 +59pt substrate-isolation gap is robust to the
attention_scaling=1.0 random-init pathology (paper App B.2).

If FRT-backed cube_iql also fails (~1% success), substrate isolation is
confirmed. If it succeeds (>30%), the +59pt gap was partly the scaling
pathology.

Single seed (s42), 100K iters. Output to
/vol/data/runs/NC2_FRT_cube_double_iql_1L_lr1e4_s42/checkpoints/final.pt.
"""

from __future__ import annotations

import time
import modal


def main():
    fn = modal.Function.from_name("ntm-frozen-gemma-tier1", "train_iql_frt")
    print("Spawning M2 NC2 FRT cube_iql training (s42, 100K iters)...")

    h = fn.spawn(
        config_subpath="configs/NC2_FRT_cube_double_iql_1L_lr1e4_s42.yaml",
        out_subdir="NC2_FRT_cube_double_iql_1L_lr1e4_s42",
    )
    print(f"  spawned: {h.object_id}")
    print("  ETA: ~1.5-2 hours on H100")

    t0 = time.time()
    result = h.get()
    print(f"\n[{int((time.time()-t0)/60):>3} min]  {result}")


if __name__ == "__main__":
    main()
