"""Launch random-4-inverse permutation test (reviewer Q3).

For each supervised task, ablate 5 different random 4-head subsets (each
keeping 188 heads). Compare drop distribution to the named_inverse drop
already computed in App B.7.

If named_inverse drop is statistically distinguishable from random-4-inverse,
the named set is more important than random. If indistinguishable, the
B.7 sufficiency null is even more damaging than acknowledged.
"""

from __future__ import annotations

import time
import modal


CKPT_BASE = "toy/A7_no_ntm"
TASKS = {
    "copy":         f"{CKPT_BASE}/copy/42/checkpoint.pt",
    "assoc_recall": f"{CKPT_BASE}/assoc_recall/42/checkpoint.pt",
    "ca_r90":       f"{CKPT_BASE}/ca_r90/42/checkpoint.pt",
    "addition":     f"{CKPT_BASE}/addition/42/checkpoint.pt",
}

# 5 different rng_seeds → 5 different random 4-head subsets per task.
# Modal e2_mask uses n_random_trials=5 internally to average; we trigger
# multiple distinct mode invocations to get 5 separate point estimates.
N_TRIALS = 5


def main():
    e2 = modal.Function.from_name("ntm-frozen-gemma-tier1", "e2_mask")

    handles = []
    for task, ckpt in TASKS.items():
        for trial_idx in range(N_TRIALS):
            # We launch one mode=random4_inverse job per task. Inside e2_mask,
            # it averages over n_random_trials=5 seeds → already gives us a
            # distribution. So one job per task suffices.
            pass

    # Single mode=random4_inverse per task, each averaging 5 random subsets internally.
    for task, ckpt in TASKS.items():
        h = e2.spawn(task=task, ckpt_subpath=ckpt,
                     mode="random4_inverse", n_random_trials=N_TRIALS,
                     out_subpath=f"{task}_random4_inverse.json")
        handles.append((f"{task}_random4_inverse", h))

    print(f"Spawned {len(handles)} jobs (mode=random4_inverse, {N_TRIALS} seeds each).\n")
    t0 = time.time()
    for label, h in handles:
        result = h.get()
        print(f"[{int(time.time()-t0):>5}s]  [{label:<28}] {result}")
    print(f"\nDone in {(time.time()-t0)/60:.1f} min.")


if __name__ == "__main__":
    main()
