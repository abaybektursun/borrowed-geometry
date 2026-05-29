"""Compare two text-probe runs: paper baseline (English) vs robot probe.

Question: do named heads (L26.28, L27.28, L27.2, L27.3) retain top
TxtCopy ranks when the probe input shifts from general English to
robot-domain English?

Usage:
  python scripts/compare_text_probes.py \
    --baseline results/text_probe/L24_29_v2.json \
    --robot results/vla_probes/p_text_robot/p_text_robot_L24_29.json \
    --out results/vla_probes/p_text_robot/comparison.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


NAMED_HEADS = [
    ("26", "28"),  # L26.28
    ("27", "28"),  # L27.28
    ("27", "2"),   # L27.2
    ("27", "3"),   # L27.3
]


def load_scores(path: str) -> dict:
    return json.loads(Path(path).read_text())


def flatten_per_head(per_layer_scores: dict, metric: str) -> list[tuple[str, str, float]]:
    """Return list of (layer_idx_str, head_idx_str, score)."""
    out = []
    for layer_idx, heads in per_layer_scores.items():
        for head_idx, scores in heads.items():
            if metric in scores:
                out.append((layer_idx, head_idx, float(scores[metric])))
    return out


def rank_heads_by(scores: list[tuple[str, str, float]]) -> list[tuple[str, str, float, int]]:
    """Sort by score descending and add rank."""
    sorted_scores = sorted(scores, key=lambda x: -x[2])
    return [(l, h, s, r + 1) for r, (l, h, s) in enumerate(sorted_scores)]


def find_named_in_ranked(
    ranked: list[tuple[str, str, float, int]],
    named: list[tuple[str, str]],
) -> dict[tuple[str, str], tuple[float, int]]:
    """For each named head, find its (score, rank) in the ranked list."""
    lookup = {(l, h): (s, r) for l, h, s, r in ranked}
    return {(nl, nh): lookup.get((nl, nh), (float("nan"), -1)) for nl, nh in named}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", required=True, help="Paper English text probe JSON")
    ap.add_argument("--robot", required=True, help="Robot-domain probe JSON")
    ap.add_argument("--metric", default="copying", help="Metric to rank by (copying/induction/prev_token)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    base = load_scores(args.baseline)
    robot = load_scores(args.robot)

    base_flat = flatten_per_head(base["per_layer_scores"], args.metric)
    robot_flat = flatten_per_head(robot["per_layer_scores"], args.metric)

    base_ranked = rank_heads_by(base_flat)
    robot_ranked = rank_heads_by(robot_flat)

    base_named = find_named_in_ranked(base_ranked, NAMED_HEADS)
    robot_named = find_named_in_ranked(robot_ranked, NAMED_HEADS)

    print(f"\n=== Named-head ranks by {args.metric} ===")
    print(f"{'Head':<10} {'Eng rank':>10} {'Eng score':>12} {'Robot rank':>12} {'Robot score':>14} {'Δ rank':>10}")
    print("-" * 70)
    name_rows = []
    for (nl, nh) in NAMED_HEADS:
        es, er = base_named[(nl, nh)]
        rs, rr = robot_named[(nl, nh)]
        drank = (rr - er) if (er > 0 and rr > 0) else None
        head_str = f"L{nl}.{nh}"
        drank_str = f"{drank:+d}" if drank is not None else "n/a"
        print(f"{head_str:<10} {er:>10d} {es:>12.4f} {rr:>12d} {rs:>14.4f} {drank_str:>10}")
        name_rows.append({
            "head": head_str,
            "eng_rank": er,
            "eng_score": es,
            "robot_rank": rr,
            "robot_score": rs,
            "delta_rank": drank,
        })

    print(f"\n=== Top 10 by {args.metric} on robot text ===")
    print(f"{'Rank':>5} {'Head':<10} {'Robot score':>12} {'Eng rank':>10}")
    print("-" * 45)
    top10 = []
    for layer, head, score, rank in robot_ranked[:10]:
        base_lookup = {(l, h): r for l, h, _, r in base_ranked}
        eng_rank = base_lookup.get((layer, head), -1)
        head_str = f"L{layer}.{head}"
        marker = "  ←NAMED" if (layer, head) in [tuple(p) for p in NAMED_HEADS] else ""
        print(f"{rank:>5d} {head_str:<10} {score:>12.4f} {eng_rank:>10d}{marker}")
        top10.append({
            "rank": rank,
            "head": head_str,
            "robot_score": score,
            "eng_rank": eng_rank,
            "is_named": (layer, head) in [tuple(p) for p in NAMED_HEADS],
        })

    # Count named heads still in top-K
    top_10_robot = [(l, h) for l, h, _, r in robot_ranked if r <= 10]
    top_38_robot = [(l, h) for l, h, _, r in robot_ranked if r <= 38]
    named_set = {tuple(p) for p in NAMED_HEADS}
    in_top10 = sum(1 for nh in named_set if nh in {(l, h) for l, h in top_10_robot})
    in_top38 = sum(1 for nh in named_set if nh in {(l, h) for l, h in top_38_robot})

    summary = {
        "metric": args.metric,
        "named_heads_in_top10_robot": in_top10,
        "named_heads_in_top38_robot": in_top38,
        "named_heads_total": len(NAMED_HEADS),
        "named_rank_detail": name_rows,
        "top10_robot": top10,
    }
    print(f"\n=== Summary ===")
    print(f"Named heads in robot top-10:  {in_top10} / 4")
    print(f"Named heads in robot top-38:  {in_top38} / 4 (paper's pre-spec'd threshold)")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
