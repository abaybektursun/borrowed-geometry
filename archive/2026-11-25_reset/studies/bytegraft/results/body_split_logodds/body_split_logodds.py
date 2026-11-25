"""The split body swap (opening O17) on a continuous scale, from stored rows (no GPU, exploratory, 2026-11-10).

    python body_split_logodds.py <folder holding the five parquet files> > body_split_logodds.json

Inputs, from s3://pg-lineage-769063704696/results/bytegraft/smoke/rehearsal_2/board/rounds/R1/stage_a/ (written by r1a_4):
bases/items_bases.S.parquet, bases/items_bases.F.parquet, body_split/items_body_split.{attention,mlp,whole_body}.parquet.

Readout: at S's first wrong answer byte j* (S's `first_error`), the log-odds of the gold byte, log(p / (1 - p)) with p the stored
`gold_prob[j*]`. A state's row is used only when that state's own decode wrote gold[:j*] (it is correct, or its first error is at
or after j*), so p is read on the same prefix as S's. Items where any of S, attention-only, MLP-only or whole-body fails that are
left out and counted. Interaction = whole - attention - MLP + S. Intervals: bootstrap over items, 4,000 draws, seed 0.
"""
import json
import sys

import numpy as np
import pandas as pd


def load(folder: str, name: str) -> pd.DataFrame:
    return pd.read_parquet(f"{folder}/{name}.parquet").set_index("id")


def at(df: pd.DataFrame, i: str, j: int):
    r = df.loc[i]
    wrote_prefix = r["correct"] or (not np.isnan(r["first_error"]) and r["first_error"] >= j)
    return float(r["gold_prob"][j]) if wrote_prefix and j < len(r["gold_prob"]) else None


def logodds(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def main(folder: str) -> None:
    S, F = load(folder, "items_bases.S"), load(folder, "items_bases.F")
    A, M, B = (load(folder, f"items_body_split.{k}") for k in ("attention", "mlp", "whole_body"))
    wrong = [i for i in S.index if not S.loc[i, "correct"] and not np.isnan(S.loc[i, "first_error"])]
    rows = []
    for i in wrong:
        j = int(S.loc[i, "first_error"])
        v = [at(d, i, j) for d in (S, A, M, B)]
        if all(x is not None for x in v):
            rows.append((i, S.loc[i, "task"], bool(F.loc[i, "correct"]), *v))
    d = pd.DataFrame(rows, columns=["id", "task", "F_right", "S", "A", "M", "B"])
    out = {"S_wrong": len(wrong), "usable": len(d), "subsets": {}}
    editing = ~d.task.str.startswith(("contains", "spell"))
    for name, sub in (("all usable", d), ("F right", d[d.F_right]), ("editing tasks, F right", d[d.F_right & editing])):
        s, a, m, b = (logodds(sub[c].values) for c in "SAMB")
        effects = {"attention_only": a - s, "mlp_only": m - s, "whole_body": b - s, "interaction": b - a - m + s}
        rng = np.random.default_rng(0)
        draws = [rng.integers(0, len(sub), len(sub)) for _ in range(4000)]
        out["subsets"][name] = {"n": len(sub), "S_mean_logodds": float(s.mean()),
                                "mean_prob": {c: float(sub[c].mean()) for c in "SAMB"},
                                "effects": {k: {"mean": float(x.mean()), "median": float(np.median(x)),
                                                "ci95": [float(q) for q in np.percentile([x[k_].mean() for k_ in draws], [2.5, 97.5])]}
                                            for k, x in effects.items()}}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
