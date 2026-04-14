"""Summarise ``results/*/*/instr.jsonl`` instrumentation dumps.

Reads every instr.jsonl under the given root (default ``results``), groups
events per run, and prints:
  - init record (per-module weight norms at step 0)
  - grad-norm summary per module (min/mean/max over training)
  - weight drift per module (||w_step - w_init|| / ||w_init||)
  - spike count / nan_grad_skip count
  - wall-time + peak memory trend
  - best eval metrics tracked by Instrumenter

Usage:
    python -m scripts.analyze_instr              # uses ./results
    python -m scripts.analyze_instr A5/99        # specific run
"""
import json
import sys
from collections import defaultdict
from pathlib import Path


def _load(path: Path) -> list[dict]:
    out: list[dict] = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            out.append(json.loads(line))
    return out


def summarise(path: Path) -> None:
    run = "/".join(path.parts[-3:-1])
    events = _load(path)
    print(f"\n=== {run}  ({len(events)} events) ===")

    init = next((e for e in events if e.get("type") == "init"), None)
    if init is None:
        print("  no init record")
        return
    modules = init.get("module_groups", [])
    init_norms = init.get("weight_norms", {})
    print(f"  ablation={init.get('cfg_ablation')} seed={init.get('cfg_seed')}")
    print(f"  supports traces={init.get('supports_traces')} attn={init.get('supports_attn')}")

    # Collect per-module grad norms over all step_grad events
    grads: dict[str, list[float]] = defaultdict(list)
    gnorms: list[float] = []
    spike_count = 0
    nan_skip_count = 0
    for e in events:
        t = e.get("type")
        if t == "step_grad":
            gnorms.append(float(e.get("gnorm", 0.0)))
            if e.get("spike"):
                spike_count += 1
            for m in modules:
                if m in e:
                    grads[m].append(float(e[m]))
        elif t == "nan_grad_skip":
            nan_skip_count += 1

    print(f"  step_grad events: {len(gnorms)}")
    if gnorms:
        import statistics
        print(f"  gnorm: min={min(gnorms):.3f} median={statistics.median(gnorms):.3f} "
              f"mean={statistics.mean(gnorms):.3f} max={max(gnorms):.3f}")
    print(f"  spikes: {spike_count}  nan_grad_skips: {nan_skip_count}")

    # Per-module grad norm summary
    if grads:
        print("  per-module grad-norm (median / max):")
        for m in modules:
            vals = grads.get(m, [])
            if not vals:
                continue
            import statistics
            median = statistics.median(vals)
            mx = max(vals)
            def fmt(v: float) -> str:
                return f"{v:>10.3e}" if 0 < abs(v) < 1e-3 else f"{v:>10.3f}"
            print(f"    {m:<18} median={fmt(median)}  max={fmt(mx)}")

    # Wall time
    wall_events = [e for e in events if e.get("type") == "wall"]
    if wall_events:
        first = wall_events[0]
        last = wall_events[-1]
        print(f"  wall: {len(wall_events)} samples  "
              f"elapsed={last.get('elapsed_s', 0):.1f}s  "
              f"peak_mem={last.get('peak_mem_gb', 0):.2f}GB")

    # Eval records
    evals = [e for e in events if e.get("type") == "eval"]
    print(f"  eval records: {len(evals)}")
    if evals:
        last = evals[-1]
        print(f"  last eval @ step {last.get('step')}: best_metrics_so_far={last.get('best_so_far', {})}")

    # Final best
    final_best = next((e for e in events if e.get("type") == "final_best"), None)
    if final_best:
        print(f"  FINAL best: {final_best.get('best', {})}")


def main() -> None:
    root = Path("results")
    if len(sys.argv) > 1:
        target = root / sys.argv[1] / "instr.jsonl"
        if not target.exists():
            raise SystemExit(f"not found: {target}")
        summarise(target)
        return

    paths = sorted(root.glob("*/*/instr.jsonl"))
    if not paths:
        print("no instr.jsonl files found under results/")
        return
    for p in paths:
        summarise(p)


if __name__ == "__main__":
    main()
