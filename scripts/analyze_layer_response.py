"""Analyze P1.1 layer-response sweep results.

Loads the per-anchor activation statistics, plots which layers respond
most strongly to robot-domain inputs.

Usage:
  python scripts/analyze_layer_response.py \
    --input results/vla_probes/p_layer_response/p_layer_response_sweep.json \
    --out-summary results/vla_probes/p_layer_response/summary.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out-summary", required=True)
    args = ap.parse_args()

    data = json.loads(Path(args.input).read_text())
    slices = data["slices"]

    print(f"\n=== Layer Response Sweep ({data['num_sentences']} robot sentences) ===\n")
    print(f"{'Anchor':>8} {'End':>4} {'Mean norm':>12} {'Mean var':>12} {'X-sent var':>12}")
    print("-" * 55)

    rows = []
    for s in slices:
        norm = sum(s["per_layer_mean_norm"]) / max(len(s["per_layer_mean_norm"]), 1)
        var = sum(s["per_layer_mean_var"]) / max(len(s["per_layer_mean_var"]), 1)
        xvar = s["cross_sentence_var_final"]
        print(f"  L{s['start']:>3} -L{s['end']:>2} {norm:>12.4f} {var:>12.4f} {xvar:>12.4f}")
        rows.append({
            "start": s["start"],
            "end": s["end"],
            "mean_layer_norm": norm,
            "mean_layer_var": var,
            "cross_sentence_var": xvar,
        })

    # Score each anchor by combined "responds-to-robot-inputs" metric
    # Higher cross-sentence variance = better separability = more useful for VLA
    print(f"\n=== Ranked by cross-sentence variance (separability) ===")
    rows_sorted = sorted(rows, key=lambda r: -r["cross_sentence_var"])
    for r in rows_sorted:
        print(f"  L{r['start']:>3}-L{r['end']:>2}: xvar = {r['cross_sentence_var']:>10.4f}")

    # Identify peak band
    peak = rows_sorted[0]
    print(f"\n=== Peak anchor ===")
    print(f"L{peak['start']}-L{peak['end']}  (xvar={peak['cross_sentence_var']:.4f})")

    # Check if L24 is in top-3
    top3 = {r["start"] for r in rows_sorted[:3]}
    l24_in_top3 = 24 in top3
    print(f"\n=== Validation of canonical L24-L29 slice ===")
    print(f"L24 in top-3 anchors by separability: {l24_in_top3}")
    print(f"Top-3 anchors: {sorted([r['start'] for r in rows_sorted[:3]])}")

    summary = {
        "num_sentences": data["num_sentences"],
        "per_anchor_stats": rows,
        "ranked_by_xvar": rows_sorted,
        "peak_anchor": peak,
        "l24_in_top3": l24_in_top3,
        "top3_anchors": sorted([r["start"] for r in rows_sorted[:3]]),
    }
    out = Path(args.out_summary)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
