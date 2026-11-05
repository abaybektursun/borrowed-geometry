"""Exploratory: median d over all 107 cases (both sets), bootstrap over 45 neurons, seeds 0, 1, 2; and X1's lower end across seeds 0..9.

    python3 read_pooled.py
"""
import json
import pathlib

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
rows = json.loads((HERE / "read_recount_seed2.json").read_text())["cases"]


def boot(rs, seed):
    g = {}
    for r in rs:
        g.setdefault(r["neuron"], []).append(r["d"])
    keys = sorted(g)
    rng = np.random.default_rng(seed)
    dr = [np.median([x for i in rng.integers(0, len(keys), len(keys)) for x in g[keys[i]]]) for _ in range(2000)]
    return float(np.median([r["d"] for r in rs])), float(np.percentile(dr, 2.5)), float(np.percentile(dr, 97.5))


for s in (0, 1, 2):
    print("pooled 107, seed", s, "%.3f [%.3f, %.3f]" % boot(rows, s))
pr = [r for r in rows if r["set"] == "primary"]
fr = [r for r in rows if r["set"] == "fresh"]
print("X1 lower end, seeds 0-9:", [round(boot(pr, s)[1], 3) for s in range(10)])
print("X1f upper end, seeds 0-9:", [round(boot(fr, s)[2], 3) for s in range(10)])
