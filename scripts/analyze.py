"""Post-hoc analysis: compare per-length eval curves across ablations.

Reads every ``results/*/metrics.json`` under the given results dir, prints a
side-by-side table of per-length bit error at the final eval, plus train-loss
sample efficiency checkpoints. No plotting — stdout only.

Usage:
    python -m scripts.analyze                       # uses ./results
    python -m scripts.analyze /path/to/results
"""
import json
import sys
from pathlib import Path


def main() -> None:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results")
    if not root.exists():
        raise SystemExit(f"no such dir: {root}")

    runs = []  # (ablation, seed, metrics dict)
    for metrics_path in sorted(root.glob("**/metrics.json")):
        with open(metrics_path) as f:
            m = json.load(f)
        cfg = m.get("config", {})
        ablation = cfg.get("ablation", metrics_path.parts[-3])
        seed = str(cfg.get("seed", metrics_path.parts[-2]))
        runs.append((ablation, seed, m))
    if not runs:
        raise SystemExit(f"no metrics.json under {root}")

    print(f"\n=== {len(runs)} runs found ===")
    for a, s, _ in runs:
        print(f"  {a}/{s}")

    # Last-SANE eval per run (last eval where L10 < 0.49 — skips post-NaN garbage)
    print("\n=== last-sane eval per-length bit_err ===")
    all_lengths: set[int] = set()
    final_by_run: dict[tuple[str, str], dict[int, float]] = {}
    last_step_by_run: dict[tuple[str, str], int] = {}
    for a, s, m in runs:
        if not m["eval"]:
            print(f"  {a}/{s}: no eval recorded")
            continue
        sane = [e for e in m["eval"]
                if float(e["per_length_err"].get("10", 1.0)) < 0.49]
        last = sane[-1] if sane else m["eval"][-1]
        final_by_run[(a, s)] = {int(L): v for L, v in last["per_length_err"].items()}
        last_step_by_run[(a, s)] = last["step"]
        all_lengths.update(final_by_run[(a, s)].keys())

    if final_by_run:
        lengths = sorted(all_lengths)
        header = f"{'run':<12} {'step':>6} " + " ".join(f"L{L:>3}" for L in lengths)
        print(header)
        print("-" * len(header))
        for (a, s), d in sorted(final_by_run.items()):
            cells = " ".join(
                f"{d.get(L, float('nan')):>4.3f}" for L in lengths
            )
            print(f"{a + '/' + s:<12} {last_step_by_run[(a,s)]:>6} {cells}")

    # Sample efficiency: step at which L20 first drops below 0.25
    print("\n=== sample efficiency (first step L20 < 0.25 bit_err) ===")
    for (a, s), _ in sorted(final_by_run.items()):
        m = [r for (aa, ss, r) in runs if aa == a and ss == s][0]
        hit = None
        for eval_rec in m["eval"]:
            d = {int(L): v for L, v in eval_rec["per_length_err"].items()}
            if 20 in d and d[20] < 0.25:
                hit = eval_rec["step"]
                break
        print(f"  {a}/{s:<6} first step L20<0.25: {hit}")

    # Train loss at milestone steps
    print("\n=== train loss / bit_err at step ~5k, 15k, 30k, final ===")
    for (a, s), _ in sorted(final_by_run.items()):
        m = [r for (aa, ss, r) in runs if aa == a and ss == s][0]
        train = m["train"]
        def at(target):
            if not train: return None
            closest = min(train, key=lambda x: abs(x["step"] - target))
            return closest
        cells = []
        for target in (5000, 15000, 30000):
            rec = at(target)
            if rec is None:
                cells.append("  —  ")
            else:
                cells.append(f"{rec['step']:>5d}: l={rec['loss']:.3f} b={rec['bit_err']:.3f}")
        last = train[-1] if train else None
        last_cell = (
            f"{last['step']:>5d}: l={last['loss']:.3f} b={last['bit_err']:.3f}"
            if last else "  —  "
        )
        print(f"  {a}/{s}  {cells[0]}  {cells[1]}  {cells[2]}  FINAL {last_cell}")


if __name__ == "__main__":
    main()
