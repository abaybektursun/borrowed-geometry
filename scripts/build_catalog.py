"""Regenerate results/catalog.jsonl from all metrics.json files.

Usage: python -m scripts.build_catalog [results_dir]

The catalog is a sorted JSONL file — one self-contained JSON line per run.
It is a regenerable cache, not a source of truth. Run this after adding
any new metrics.json.
"""
import json
import sys
from pathlib import Path


def extract_entry(metrics_path: Path, root: Path) -> dict:
    """Extract catalog fields from one metrics.json."""
    m = json.loads(metrics_path.read_text())
    cfg = m.get("config", {})
    task_cfg = cfg.get("task", {})
    bb = cfg.get("backbone", {})
    adapter_cfg = cfg.get("adapter", {})
    ntm_cfg = cfg.get("ntm", {})
    train_cfg = cfg.get("train", {})

    # run_dir: relative path from results root to the seed directory
    run_dir = str(metrics_path.parent.relative_to(root))

    # Task name
    task = task_cfg.get("name", "copy")

    # Backbone info
    backbone_type = bb.get("type", "unknown")
    layers = None
    if "start" in bb and "end" in bb:
        layers = [bb["start"], bb["end"]]
    hidden_dim = bb.get("hidden_dim")
    if hidden_dim is None and backbone_type in ("gemma", "random_gemma"):
        hidden_dim = 5376  # Gemma 4 31B

    # Eval data
    evals = m.get("eval", [])
    final_eval = {}
    final_step = None
    best_l30 = None
    best_l30_step = None

    if evals:
        last_e = evals[-1]
        final_step = last_e.get("step")
        final_eval = {k: round(v, 6) for k, v in last_e.get("per_length_err", {}).items()}

        # Best L30 across all evals
        for e in evals:
            err = e.get("per_length_err", {})
            l30 = err.get("30")
            if l30 is not None and (best_l30 is None or l30 < best_l30):
                best_l30 = round(l30, 6)
                best_l30_step = e["step"]

    # Train data
    train_entries = m.get("train", [])
    train_loss_final = None
    if train_entries:
        train_loss_final = round(train_entries[-1].get("loss", 0), 6)

    # Status
    total_steps = train_cfg.get("total_steps", 50000)
    status = "complete" if final_step and final_step >= total_steps - 1 else "partial"
    if not evals:
        status = "empty"

    return {
        "run_dir": run_dir,
        "task": task,
        "ablation": cfg.get("ablation", "unknown"),
        "seed": cfg.get("seed", 0),
        "backbone": backbone_type,
        "layers": layers,
        "hidden_dim": hidden_dim,
        "adapter": adapter_cfg.get("use", False),
        "ntm": bool(ntm_cfg.get("N", 0)),
        "total_steps": total_steps,
        "final_step": final_step,
        "eval_lengths": train_cfg.get("eval_lengths", []),
        "final_eval": final_eval,
        "best_l30": best_l30,
        "best_l30_step": best_l30_step,
        "train_loss_final": train_loss_final,
        "status": status,
    }


def main():
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results")
    out = root / "catalog.jsonl"

    entries = []
    for mp in sorted(root.glob("**/metrics.json")):
        entry = extract_entry(mp, root)
        entries.append(entry)

    entries.sort(key=lambda e: e["run_dir"])

    with open(out, "w") as f:
        for e in entries:
            f.write(json.dumps(e, separators=(",", ":")) + "\n")

    print(f"Wrote {len(entries)} runs to {out}")


if __name__ == "__main__":
    main()
