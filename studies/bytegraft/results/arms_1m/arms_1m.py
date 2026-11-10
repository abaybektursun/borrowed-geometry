"""The scripted arms at about 1,000,000 numbers on `check` (JOURNAL.md 2026-11-10), from their stored item rows.

    python arms_1m.py <explore_pre_1 out/> <m1m_grad_1 out/> <m1m_random_1 out/> <m1m_lora_svd_1 out/> > arms_1m.json

Each out/ is a local copy of s3://pg-lineage-769063704696/results/bytegraft/explore/<run>/out/ holding S_check/items.parquet and
check/1/items.parquet (explore_pre_1: S_check only). C is the mean over tasks of the percent correct, as the scorer computes it.
The intervals use `pair` of `results/explore_pre_2/check_gain.py`: a paired bootstrap over items within each task, 10,000 draws,
one generator seeded 20261105, used in the order written below.
"""
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "explore_pre_2"))
from check_gain import SEED, pair, rows, score  # noqa: E402

ARMS = ("m1m_grad_1", "m1m_random_1", "m1m_lora_svd_1")


def main() -> None:
    s_dir, *arm_dirs = (x.rstrip("/") for x in sys.argv[1:5])
    rng = np.random.default_rng(SEED)
    s = rows(f"{s_dir}/S_check/items.parquet")
    out = {"items": len(s), "S": round(score(s), 3), "runs": {}}
    arm = {}
    for name, d in zip(ARMS, arm_dirs):
        assert rows(f"{d}/S_check/items.parquet").equals(s), f"{name} read S on other check rows"
        arm[name] = rows(f"{d}/check/1/items.parquet")
        out["runs"][name] = {"C": round(score(arm[name]), 3), "vs_S": pair(s, arm[name], rng)}
    out["m1m_grad_1_minus_m1m_random_1"] = pair(arm["m1m_random_1"], arm["m1m_grad_1"], rng)
    out["m1m_lora_svd_1_minus_m1m_random_1"] = pair(arm["m1m_random_1"], arm["m1m_lora_svd_1"], rng)
    out["per_task"] = {name: {t: round(float(100 * v), 2) for t, v in r.reindex(s.index).groupby(s["task"])["correct"].mean().items()}
                       for name, r in (("S", s), *arm.items())}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
