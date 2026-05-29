"""E3 — permutation null preserving the §4.3 reporting rule.

Replaces hypergeometric P=0.0013 with empirical p-value over 10K shuffles.
Pure Python / CPU. No GPU, no Modal needed.

Usage:
    python -m infra.experiments_tier1.e3_permutation_null \
        --probe results/text_probe/L24_29_v2.json \
        --out  results/tier1/e3_permutation.json \
        --trials 10000

The reporting rule (paper §4.3-4.4):
  1. Per task t in {copy, AR, addition, ca_r90}, ablation #1 and #2 heads
     are reported (4 + 4 = 8 slots, but with overlap → 5 distinct heads).
  2. Threshold: TxtCopy ratio >= 1.5x slice mean → top-K=38 of 192.
  3. Count overlap |distinct_top2 ∩ top-K|.

Permutation: shuffle TxtCopy across 192 heads, apply same threshold, count.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Iterable

# §4.3 ablation #1/#2 heads (layer, head). Hard-coded: reproducible from
# results/exaptation_table.json, but we lock here for permutation purity.
TASK_TOP2 = {
    "copy":      [(27, 28), (26, 28)],          # L27.28 #1, L26.28 #2
    "ar":        [(27, 2)],                     # L27.2 #1, no #2 reported
    "addition":  [(27, 28), (27, 3)],           # L27.28 #1, L27.3 #2
    "ca_r90":    [(27, 3),  (28, 2)],           # L27.3 #1, L28.2 #2
}

# Distinct ablation-selected heads (5).
DISTINCT_TOP2 = sorted({h for hs in TASK_TOP2.values() for h in hs})

# 4 named cross-measurement heads in §4.3 (subset; L28.2 excluded).
NAMED4 = [(27, 28), (26, 28), (27, 2), (27, 3)]

PRIMITIVES = ["copying", "induction", "prev_token"]


def load_probe(path: Path) -> dict:
    """Returns {primitive: list of (layer, head, score) sorted desc}."""
    d = json.loads(Path(path).read_text())
    pls = d["per_layer_scores"]
    out = {}
    for p in PRIMITIVES:
        rows = [(int(L), int(h), pls[L][h][p])
                for L in pls for h in pls[L]]
        out[p] = sorted(rows, key=lambda x: -x[2])
    return out


def slice_mean(rows: list[tuple]) -> float:
    return sum(x[2] for x in rows) / len(rows)


def k_for_threshold(rows: list[tuple], threshold_ratio: float) -> int:
    """Number of heads with score >= ratio * slice_mean."""
    mean = slice_mean(rows)
    return sum(1 for r in rows if r[2] >= threshold_ratio * mean)


def heads_in_top_k(rows: list[tuple], k: int) -> set:
    return {(r[0], r[1]) for r in rows[:k]}


def overlap_count(target: list[tuple], top_k_set: set) -> int:
    return sum(1 for h in target if h in top_k_set)


def permute_scores(rows: list[tuple], rng) -> list[tuple]:
    """Shuffle scores across heads (permutation), keep heads list fixed."""
    scores = [r[2] for r in rows]
    rng.shuffle(scores)
    permuted = [(rows[i][0], rows[i][1], scores[i]) for i in range(len(rows))]
    permuted.sort(key=lambda x: -x[2])
    return permuted


# ---------- variants ----------

def variant_v1(probe: dict, target: list[tuple], rng, n_trials: int) -> dict:
    """V1 — paper-reported config: TxtCopy only, K=38."""
    rows = probe["copying"]
    k = k_for_threshold(rows, 1.5)
    obs = overlap_count(target, heads_in_top_k(rows, k))
    n_ge = 0
    for _ in range(n_trials):
        perm = permute_scores(rows, rng)
        if overlap_count(target, heads_in_top_k(perm, k)) >= obs:
            n_ge += 1
    return {"variant": "V1_txtcopy_K38", "k": k, "obs": obs,
            "p_emp": n_ge / n_trials, "n_trials": n_trials}


def variant_v2(probe: dict, target: list[tuple], rng, n_trials: int) -> dict:
    """V2 — best of 3 primitives (multiplicity over probe choice)."""
    obs_per_prim = []
    rows_per_prim = {}
    k_per_prim = {}
    for p in PRIMITIVES:
        rows = probe[p]
        rows_per_prim[p] = rows
        k = k_for_threshold(rows, 1.5)
        k_per_prim[p] = k
        obs_per_prim.append(overlap_count(target, heads_in_top_k(rows, k)))
    obs_max = max(obs_per_prim)

    n_ge = 0
    for _ in range(n_trials):
        per_prim = []
        for p in PRIMITIVES:
            perm = permute_scores(rows_per_prim[p], rng)
            per_prim.append(overlap_count(target, heads_in_top_k(perm, k_per_prim[p])))
        if max(per_prim) >= obs_max:
            n_ge += 1
    return {"variant": "V2_best_of_3_primitives", "obs_max": obs_max,
            "p_emp": n_ge / n_trials, "k_per_prim": k_per_prim,
            "n_trials": n_trials}


def variant_v3(probe: dict, target: list[tuple], rng, n_trials: int,
               ks: tuple = (30, 38, 50)) -> dict:
    """V3 — best K over multiple thresholds (multiplicity over K)."""
    rows = probe["copying"]
    obs = max(overlap_count(target, heads_in_top_k(rows, k)) for k in ks)
    n_ge = 0
    for _ in range(n_trials):
        perm = permute_scores(rows, rng)
        max_k = max(overlap_count(target, heads_in_top_k(perm, k)) for k in ks)
        if max_k >= obs:
            n_ge += 1
    return {"variant": f"V3_best_K_in_{ks}", "obs": obs,
            "p_emp": n_ge / n_trials, "n_trials": n_trials}


def variant_v4(probe: dict, target: list[tuple], rng, n_trials: int,
               ks: tuple = (30, 38, 50)) -> dict:
    """V4 — V2 ∪ V3: max over (primitive, K)."""
    obs_max = 0
    for p in PRIMITIVES:
        rows = probe[p]
        for k in ks:
            obs_max = max(obs_max, overlap_count(target, heads_in_top_k(rows, k)))
    n_ge = 0
    for _ in range(n_trials):
        cell_max = 0
        for p in PRIMITIVES:
            perm = permute_scores(probe[p], rng)
            for k in ks:
                cell_max = max(cell_max, overlap_count(target, heads_in_top_k(perm, k)))
        if cell_max >= obs_max:
            n_ge += 1
    return {"variant": f"V4_best_over_primitive_and_K{ks}", "obs": obs_max,
            "p_emp": n_ge / n_trials, "n_trials": n_trials}


# ---------- main ----------

def main():
    import random
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", default="results/text_probe/L24_29_v2.json")
    ap.add_argument("--out",   default="results/tier1/e3_permutation.json")
    ap.add_argument("--trials", type=int, default=10000)
    ap.add_argument("--seed",   type=int, default=42)
    ap.add_argument("--target", choices=["named4", "distinct5"], default="named4",
                    help="named4 = §4.3 cross-measurement table (4 heads); "
                         "distinct5 = all top-2 across tasks (5 heads).")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    probe = load_probe(Path(args.probe))
    target = NAMED4 if args.target == "named4" else DISTINCT_TOP2
    target_n = len(target)

    print(f"Target ({args.target}): {target}  (n={target_n})")
    print(f"Trials: {args.trials}, seed={args.seed}")
    print()

    results = {
        "target_label": args.target,
        "target_heads": target,
        "n_target":     target_n,
        "n_trials":     args.trials,
        "seed":         args.seed,
        "variants": [
            variant_v1(probe, target, rng, args.trials),
            variant_v2(probe, target, rng, args.trials),
            variant_v3(probe, target, rng, args.trials),
            variant_v4(probe, target, rng, args.trials),
        ],
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))

    print(f"{'variant':<40} {'obs':>5} {'p_emp':>10}")
    for v in results["variants"]:
        obs = v.get("obs", v.get("obs_max", "?"))
        print(f"{v['variant']:<40} {obs!s:>5} {v['p_emp']:>10.5f}")
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
