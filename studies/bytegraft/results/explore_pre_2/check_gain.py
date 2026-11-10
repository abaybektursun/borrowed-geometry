"""The unrounded, paired gain on `check` of the exploratory runs (JOURNAL.md 2026-11-10), from their stored item rows.

    python check_gain.py <explore_pre_1 out/> <explore_pre_2 out/> > check_gain.json

Each out/ is a local copy of s3://pg-lineage-769063704696/results/bytegraft/explore/<run>/out/ holding S_check/ and check/<n>/. C is
the mean over tasks of the percent correct, as the scorer computes it. The interval is a paired bootstrap over items within each task,
10,000 draws, seed 20261105.
"""
import json
import sys

import numpy as np
import pandas as pd

DRAWS, SEED = 10_000, 20261105


def rows(path: str) -> pd.Series:
    return pd.read_parquet(path)[["id", "task", "correct"]].set_index("id")


def score(r: pd.DataFrame) -> float:
    return float(100 * r.groupby("task")["correct"].mean().mean())


def pair(base: pd.DataFrame, other: pd.DataFrame, rng) -> dict:
    other = other.reindex(base.index)
    d = other["correct"].astype(float) - base["correct"].astype(float)
    by = [d[base["task"] == t].to_numpy() for t in sorted(base["task"].unique())]
    draws = np.array([np.mean([v[rng.integers(0, len(v), len(v))].mean() for v in by]) for _ in range(DRAWS)]) * 100
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {"gain": round(float(np.mean([v.mean() for v in by]) * 100), 3), "lo": round(float(lo), 3), "hi": round(float(hi), 3),
            "gained": int((other["correct"] & ~base["correct"]).sum()), "lost": int((~other["correct"] & base["correct"]).sum())}


def main() -> None:
    one, two = sys.argv[1].rstrip("/"), sys.argv[2].rstrip("/")
    rng = np.random.default_rng(SEED)
    s = rows(f"{one}/S_check/items.parquet")
    s2 = rows(f"{two}/S_check/items.parquet")
    assert s.equals(s2), "both runs read S on the same check rows"
    out = {"items": len(s), "S": round(score(s), 3), "runs": {}}
    for run, path, n_checks in (("explore_pre_1", one, 2), ("explore_pre_2", two, 3)):
        for n in range(1, n_checks + 1):
            r = rows(f"{path}/check/{n}/items.parquet")
            out["runs"][f"{run}.check{n}"] = {"C": round(score(r), 3), "vs_S": pair(s, r, rng)}
    out["explore_pre_2.check3_vs_explore_pre_1.check2"] = pair(rows(f"{one}/check/2/items.parquet"), rows(f"{two}/check/3/items.parquet"), rng)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
