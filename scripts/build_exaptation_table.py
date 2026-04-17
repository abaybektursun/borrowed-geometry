"""Build exaptation cross-reference table.

For each (task, critical_head), look up text probe scores.
Map algorithmic primitives to language attention functions.

Usage:
  python scripts/build_exaptation_table.py [--probe results/text_probe/L24_29_v2.json]
"""
import argparse
import json
from pathlib import Path


FEATURE_NAMES = {
    "copying": "TxtCopy",
    "induction": "Induction",
    "prev_token": "PrevToken",
    "entropy": "Entropy",
    "mean_distance": "Distance",
    "bos_sink": "BosSink",
    "content_similarity": "ContentSim",
    "positional_stride": "PosStride",
}

# Task-specific key lengths for impact ranking
KEY_LENGTHS = {
    "copy": "30",
    "assoc_recall": "12",
    "addition": "30",
    "ca_r90": "20",
}


def load_json(path):
    with open(path) as f:
        return json.load(f)


def get_probe_scores(probe_data, layer_idx, head):
    """Get text probe scores for a specific head."""
    layer_key = str(layer_idx)
    head_key = str(head)
    layer_scores = probe_data.get("per_layer_scores", {})
    if layer_key not in layer_scores:
        return None
    if head_key not in layer_scores[layer_key]:
        return None
    return layer_scores[layer_key][head_key]


def compute_slice_baselines(probe_data):
    """Compute mean score per feature across ALL heads in the slice."""
    all_scores = {}
    count = 0
    for layer_key, heads in probe_data["per_layer_scores"].items():
        for head_key, scores in heads.items():
            for feat, val in scores.items():
                if feat not in all_scores:
                    all_scores[feat] = 0.0
                all_scores[feat] += val
            count += 1
    return {k: v / count for k, v in all_scores.items()}


def classify_head(scores, baselines):
    """Classify head by its top language function above baseline.

    Returns list of (feature_name, score, ratio_to_baseline) sorted by ratio desc.
    """
    classifications = []
    for feat in ["copying", "induction", "prev_token", "bos_sink",
                 "content_similarity", "positional_stride"]:
        val = scores.get(feat, 0)
        base = baselines.get(feat, 0.001)
        ratio = val / max(base, 0.001)
        classifications.append((feat, val, ratio))
    classifications.sort(key=lambda x: x[2], reverse=True)
    return classifications


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", default="results/text_probe/L24_29_v2.json")
    ap.add_argument("--ablation-dir", default="results/head_ablation")
    ap.add_argument("--threshold", type=float, default=0.02,
                    help="Min impact to count as critical")
    ap.add_argument("--out", default="results/exaptation_table.json")
    args = ap.parse_args()

    probe = load_json(args.probe)
    baselines = compute_slice_baselines(probe)

    print("=== Slice-wide baseline scores ===")
    for feat, val in sorted(baselines.items()):
        print(f"  {feat}: {val:.4f}")

    # Load all ablation data
    abl_dir = Path(args.ablation_dir)
    ablation_files = {
        "copy": abl_dir / "copy_s42.json",
        "assoc_recall": abl_dir / "ar_s42.json",
        "addition": abl_dir / "addition_s42.json",
        "ca_r90": abl_dir / "ca_r90_s42.json",
    }

    # Build the exaptation table
    table = []

    for task, path in ablation_files.items():
        if not path.exists():
            print(f"\n--- {task}: not found, skipping ---")
            continue

        data = load_json(str(path))
        kl = KEY_LENGTHS[task]

        # Get critical heads
        for abl in data["ablations"]:
            impact = abl["impact"].get(kl, 0)
            if impact < args.threshold:
                continue

            lid = abl["layer_idx"]
            hid = abl["head"]
            scores = get_probe_scores(probe, lid, hid)
            if scores is None:
                continue

            classifications = classify_head(scores, baselines)
            top3 = classifications[:3]

            entry = {
                "task": task,
                "layer": lid,
                "head": hid,
                "impact": round(impact, 4),
                "head_dim": abl["head_dim"],
                "top_language_functions": [
                    {
                        "function": FEATURE_NAMES.get(feat, feat),
                        "score": round(val, 4),
                        "ratio_to_baseline": round(ratio, 2),
                    }
                    for feat, val, ratio in top3
                ],
                "all_probe_scores": {k: round(v, 4) for k, v in scores.items()},
            }
            table.append(entry)

    # Sort by task then impact
    table.sort(key=lambda x: (x["task"], -x["impact"]))

    # Print formatted table
    print(f"\n{'='*100}")
    print(f"EXAPTATION TABLE: {len(table)} critical (task, head) pairs")
    print(f"{'='*100}")
    print(f"{'Task':<15} {'Head':<8} {'Δ task':>8} {'#1 Lang Fn':<12} {'Score':>7} "
          f"{'Ratio':>6} {'#2 Lang Fn':<12} {'Score':>7}")
    print("-" * 100)

    for e in table:
        t1 = e["top_language_functions"][0]
        t2 = e["top_language_functions"][1] if len(e["top_language_functions"]) > 1 else {"function": "-", "score": 0, "ratio_to_baseline": 0}
        print(f"{e['task']:<15} L{e['layer']}.{e['head']:<3d} "
              f"{e['impact']:>+.4f}  {t1['function']:<12} {t1['score']:>7.4f} "
              f"{t1['ratio_to_baseline']:>5.1f}x  {t2['function']:<12} {t2['score']:>7.4f}")

    # Summary statistics
    print(f"\n{'='*60}")
    print("EXAPTATION COVERAGE SUMMARY")
    print(f"{'='*60}")

    tasks_present = set(e["task"] for e in table)
    for task in sorted(tasks_present):
        task_entries = [e for e in table if e["task"] == task]
        n_total = len(task_entries)
        # Count entries where top language function has ratio > 1.5x baseline
        n_matched = sum(1 for e in task_entries
                        if e["top_language_functions"][0]["ratio_to_baseline"] > 1.5)
        print(f"  {task}: {n_matched}/{n_total} critical heads have "
              f"identifiable language function (>1.5x baseline)")

    # Check which language functions appear most
    fn_counts = {}
    for e in table:
        fn = e["top_language_functions"][0]["function"]
        fn_counts[fn] = fn_counts.get(fn, 0) + 1
    print(f"\nTop language function as #1 classification:")
    for fn, count in sorted(fn_counts.items(), key=lambda x: -x[1]):
        print(f"  {fn}: {count} heads")

    # Save
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "baselines": {k: round(v, 4) for k, v in baselines.items()},
        "threshold": args.threshold,
        "table": table,
    }
    with open(out, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
