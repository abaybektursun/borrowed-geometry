"""Launch E1 (activation patching) + E2 (sufficiency) on all 4 supervised
tasks once training is done. Runs in parallel.

E1: 4 tasks × (per-task #1+#2 named heads + 1 neg-control) = ~13 jobs
E2: 4 tasks × 5 modes = 20 jobs

Total: ~33 jobs at ~2-5 min each → ~10-15 min wall on H100.
"""

from __future__ import annotations

import time
import modal


# Per-task (#1, #2) ablation heads from §4.3.
TASK_ABLATE = {
    "copy":         [(27, 28), (26, 28)],
    "assoc_recall": [(27, 2)],
    "ca_r90":       [(27, 3)],
    "addition":     [(27, 28), (27, 3)],
}

CKPT_BASE = "/vol/data/toy/A7_no_ntm"
CKPT = {t: f"{CKPT_BASE}/{ckpt_subdir}/checkpoint.pt"
        for t, ckpt_subdir in {
            "copy":         "copy/42",
            "assoc_recall": "assoc_recall/42",
            "ca_r90":       "ca_r90/42",
            "addition":     "addition/42",
        }.items()}

NEG_CONTROL = (27, 5)


def main():
    e1 = modal.Function.from_name("ntm-frozen-gemma-tier1", "e1_patch")
    e2 = modal.Function.from_name("ntm-frozen-gemma-tier1", "e2_mask")

    handles = []

    print("E1 — activation patching")
    for task, heads in TASK_ABLATE.items():
        ckpt = CKPT[task].replace(CKPT_BASE + "/", "toy/A7_no_ntm/")
        # ckpt_subpath under /vol/data/
        ckpt_subpath = ckpt
        for L, h in heads:
            handle = e1.spawn(task=task, ckpt_subpath=ckpt_subpath,
                              layer=L, head=h, n_pairs=200, length=30)
            handles.append((f"e1_{task}_L{L}.{h}", handle))
        # Neg control
        nL, nH = NEG_CONTROL
        handle = e1.spawn(task=task, ckpt_subpath=ckpt_subpath,
                          layer=nL, head=nH, n_pairs=200, length=30,
                          out_subpath=f"{task}_NEG_L{nL}.{nH}.json")
        handles.append((f"e1_{task}_NEG", handle))

    print("E2 — sufficiency")
    for task in TASK_ABLATE:
        ckpt_subpath = CKPT[task].replace(CKPT_BASE + "/", "toy/A7_no_ntm/")
        for mode in ["full", "named_only", "named_inverse",
                     "random4_only", "zero_all"]:
            handle = e2.spawn(task=task, ckpt_subpath=ckpt_subpath,
                              mode=mode, n_random_trials=5)
            handles.append((f"e2_{task}_{mode}", handle))

    print(f"\nSpawned {len(handles)} jobs.")
    t0 = time.time()
    for label, h in handles:
        result = h.get()
        out = result.get("out", "?") if isinstance(result, dict) else result
        print(f"[{int(time.time()-t0):>5}s]  [{label:<32}] {out}")
    print(f"\nDone in {(time.time()-t0)/60:.1f} min.")


if __name__ == "__main__":
    main()
