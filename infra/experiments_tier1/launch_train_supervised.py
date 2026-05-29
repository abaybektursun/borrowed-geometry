"""Train 4 supervised-task thin checkpoints on Modal in parallel.

Tasks: copy, assoc_recall, ca_r90, addition. All canonical A7_no_ntm thin
variant: frozen Gemma L24-L29, ~113K-param linear interface, 50k steps.

Usage:
    python -m infra.experiments_tier1.launch_train_supervised
"""

from __future__ import annotations

import time
import modal


JOBS = [
    {"task": "copy",         "config": "configs/A7_copy_s42.yaml",         "out": "A7_no_ntm/copy/42"},
    {"task": "assoc_recall", "config": "configs/A7_assoc_recall_s42.yaml", "out": "A7_no_ntm/assoc_recall/42"},
    {"task": "ca_r90",       "config": "configs/A7_ca_r90_s42.yaml",       "out": "A7_no_ntm/ca_r90/42"},
    {"task": "addition",     "config": "configs/ADD_A7_s42.yaml",          "out": "A7_no_ntm/addition/42"},
]


def main():
    train_fn = modal.Function.from_name("ntm-frozen-gemma-tier1", "train_supervised")
    print(f"Launching {len(JOBS)} supervised training jobs in parallel...")

    handles = []
    for j in JOBS:
        h = train_fn.spawn(config_subpath=j["config"], out_subdir=j["out"])
        handles.append((j["task"], h))
        print(f"  {j['task']}: spawned {h.object_id}")

    print("\nWaiting for all to complete (each ~30-60 min @ 50k steps on H100)...")
    t0 = time.time()
    for task, h in handles:
        result = h.get()
        print(f"[{int((time.time()-t0)/60):>3} min]  [{task:<14}] {result}")
    print(f"\nDone in {(time.time()-t0)/60:.1f} min.")


if __name__ == "__main__":
    main()
