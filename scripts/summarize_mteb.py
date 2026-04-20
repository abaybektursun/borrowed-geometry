"""Aggregate best-checkpoint MTEB scores across training runs.

Scans results/DistillEmbed_*/<seed>/mteb_small_*.json, picks per-task best
score across saved checkpoints, reports the Distill-Embed comparison table:

  run / seed | avg_best_ckpt | per-task best + step

Also flags basin-bifurcation signals: if best-step for a run varies wildly
across tasks, logs it (analogous to PR #30 seed-bifurcation finding).
"""
from __future__ import annotations

import argparse
import glob
import json
import re
from collections import defaultdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-root", default="results")
    ap.add_argument("--suite", default="mteb_small")
    args = ap.parse_args()

    paths = sorted(glob.glob(f"{args.results_root}/DistillEmbed_*/*/{args.suite}_*.json"))
    if not paths:
        print(f"no files found under {args.results_root}/DistillEmbed_*/*/{args.suite}_*.json")
        return

    # Group by (tag, seed, mode).
    by_run: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for p in paths:
        m = re.match(
            rf".*/(DistillEmbed_[^/]+)/(\d+)/{args.suite}_(student|teacher)_step(\d+)\.json", p,
        )
        if not m:
            # older naming: suite_{step}.json — skip
            continue
        tag, seed, mode, step = m.group(1), m.group(2), m.group(3), int(m.group(4))
        with open(p) as f:
            d = json.load(f)
        by_run[(tag, seed, mode)].append({"step": step, "data": d, "path": p})

    print(f"{'run':45s}  {'seed':5s}  {'mode':8s}  {'best_avg':>8s}  {'n_tasks':>7s}  notes")
    print("-" * 100)
    for (tag, seed, mode), lst in sorted(by_run.items()):
        # Per-task best across ckpt steps.
        task_scores: dict[str, list[tuple[int, float]]] = defaultdict(list)
        for entry in lst:
            per_task = entry["data"].get("per_task", {})
            for t, v in per_task.items():
                s = v.get("main_score")
                if s is not None:
                    task_scores[t].append((entry["step"], s))
        best_per_task = {
            t: max(pairs, key=lambda x: x[1])
            for t, pairs in task_scores.items()
        }
        if not best_per_task:
            print(f"{tag:45s}  {seed:5s}  {mode:8s}  {'nan':>8s}  {0:>7d}  no scores")
            continue
        avg = sum(v[1] for v in best_per_task.values()) / len(best_per_task)
        # Basin signal: stdev of best-step across tasks.
        steps = [v[0] for v in best_per_task.values()]
        step_range = max(steps) - min(steps) if steps else 0
        note = f"step_range={step_range}"
        print(f"{tag:45s}  {seed:5s}  {mode:8s}  {avg:>8.4f}  {len(best_per_task):>7d}  {note}")
        if step_range > 25000:
            print(f"    basin bifurcation signal: tasks peak at different steps "
                  f"(min={min(steps)} max={max(steps)})")


if __name__ == "__main__":
    main()
