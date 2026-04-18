"""Extract critical heads from head ablation JSONs.

Reads head_ablation results for copy, AR, addition, CA.
Outputs a summary of top critical heads per task and the union set.

Usage:
  python scripts/extract_critical_heads.py
"""
import json
from pathlib import Path


def load_ablation(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def extract_top_heads(data: dict, key_length: str = None, threshold: float = 0.05):
    """Extract heads with impact > threshold at key_length.

    If key_length not specified, uses the third eval length (typically L30).
    Returns list of (layer_idx, head, impact_at_key, impact_dict) sorted by impact desc.
    """
    eval_lengths = data["eval_lengths"]
    if key_length is None:
        key_length = str(eval_lengths[min(2, len(eval_lengths) - 1)])

    results = []
    for abl in data["ablations"]:
        impact = abl["impact"].get(key_length, 0)
        if impact > threshold:
            results.append({
                "layer_idx": abl["layer_idx"],
                "head": abl["head"],
                "impact": impact,
                "impact_all": abl["impact"],
                "head_dim": abl["head_dim"],
            })

    results.sort(key=lambda x: x["impact"], reverse=True)
    return results


def main():
    base = Path("results/head_ablation")

    files = {
        "copy": base / "copy_s42.json",
        "assoc_recall": base / "ar_s42.json",
        "addition": base / "addition_s42.json",
        "ca_r90": base / "ca_r90_s42.json",
    }

    # Key lengths for each task
    key_lengths = {
        "copy": "30",
        "assoc_recall": "30",  # use L30 for consistency across tasks
        "addition": "30",
        "ca_r90": "20",  # CA key result at L20
    }

    all_critical = {}
    union_heads = set()

    for task, path in files.items():
        if not path.exists():
            print(f"\n=== {task}: FILE NOT FOUND ({path}) ===")
            continue

        data = load_ablation(str(path))
        kl = key_lengths[task]
        top = extract_top_heads(data, key_length=kl, threshold=0.02)

        print(f"\n=== {task} (key_length=L{kl}, config={data['config']}) ===")
        print(f"  Baseline L{kl}: {data['baseline'].get(kl, '?'):.4f}")
        print(f"  Heads with impact > 0.02:")

        for h in top[:15]:
            lid = h["layer_idx"]
            hid = h["head"]
            print(f"    L{lid}.{hid:2d}  impact={h['impact']:+.4f}  "
                  f"(dim={h['head_dim']})")
            union_heads.add((lid, hid))

        all_critical[task] = top

    print(f"\n=== UNION of critical heads (impact > 0.02 at key length) ===")
    print(f"  {len(union_heads)} unique (layer, head) pairs:")
    for lid, hid in sorted(union_heads):
        tasks_for_head = []
        for task, heads in all_critical.items():
            for h in heads:
                if h["layer_idx"] == lid and h["head"] == hid:
                    tasks_for_head.append(f"{task}({h['impact']:+.3f})")
        print(f"  L{lid}.{hid:2d}: {', '.join(tasks_for_head)}")

    # Save summary JSON
    summary = {
        "per_task": {},
        "union_heads": sorted(list(union_heads)),
    }
    for task, heads in all_critical.items():
        summary["per_task"][task] = [
            {"layer": h["layer_idx"], "head": h["head"],
             "impact": h["impact"], "head_dim": h["head_dim"]}
            for h in heads
        ]

    out = base / "critical_heads_summary.json"
    with open(out, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
