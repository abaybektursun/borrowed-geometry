"""Post-hoc re-evaluation of a finished run at a configurable sample count.

Addresses audit item M2: A0 trained with eval_samples_per_length=1000,
A1/A2/A5 with 256. A5's L30 seed variance (±0.083) could be partly eval
noise from the smaller sample count. This script loads a saved trainable-
params-only checkpoint (``last.pt`` or any ``best_*.pt``) and re-runs
evaluate() at a higher sample count.

Requires: surviving checkpoint file + the same backbone (frozen params
reload from source). Since checkpoint saves only trainable params (~24 MB),
the backbone is re-instantiated from scratch and frozen weights reloaded
from the source Gemma dir.

Usage:
    python -m scripts.reeval --config configs/A5.yaml \\
        --ckpt results/A5/99/last.pt --samples 1000 --device cuda

Prints per-length bit-error at the new sample count, compares to last
recorded eval in metrics.json if present.
"""
import argparse
import json
from pathlib import Path

import torch
import yaml

from src.task import TaskBatch
from src.train import build_model, evaluate


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True, help="path to last.pt or best_*.pt")
    ap.add_argument("--samples", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--lengths", type=str, default=None,
                    help="comma-separated override (default: cfg eval_lengths)")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    print(f"[reeval] config={args.config} ckpt={args.ckpt} samples={args.samples}")
    print(f"[reeval] building model (loads frozen backbone from source)...")
    model = build_model(cfg).to(args.device)

    print(f"[reeval] loading trainable state from {args.ckpt}...")
    ck = torch.load(args.ckpt, weights_only=False, map_location=args.device)
    trainable = ck.get("trainable") or ck.get("model")
    if trainable is None:
        raise RuntimeError(f"unknown checkpoint format: keys={list(ck.keys())}")

    # Partial load: only override parameters that exist in the checkpoint.
    # Frozen backbone params are kept from build_model.
    loaded = 0
    for name, p in model.named_parameters():
        if name in trainable:
            with torch.no_grad():
                p.copy_(trainable[name].to(p.device, p.dtype))
            loaded += 1
    total_trainable = sum(1 for p in model.parameters() if p.requires_grad)
    print(f"[reeval] loaded {loaded}/{total_trainable} trainable parameter tensors")
    if loaded == 0:
        raise RuntimeError(
            "no parameters matched — wrong config for checkpoint?"
        )

    # Task + eval
    from src.train import build_task
    task = build_task(cfg)

    if args.lengths:
        lengths = [int(x) for x in args.lengths.split(",")]
    else:
        lengths = cfg["train"]["eval_lengths"]

    print(f"[reeval] eval lengths = {lengths}")
    eval_ret = evaluate(
        model, task, lengths,
        batch_size=args.batch_size,
        samples_per_length=args.samples,
        device=args.device,
        seed_base=cfg["seed"],
    )
    # Accept either dict (old) or (dict, stats) tuple (instrumented)
    if isinstance(eval_ret, tuple):
        result, stats = eval_ret
    else:
        result, stats = eval_ret, None

    print(f"\n[reeval] per-length bit_err @ {args.samples} samples:")
    for L in lengths:
        print(f"  L{L:>4}: {result[L]:.4f}")

    if stats is not None:
        print(f"\n[reeval] per-length distribution stats:")
        for L in lengths:
            s = stats[L]
            print(f"  L{L:>4}: n={s['n_batches']:>3}  mean={s['mean']:.4f}  "
                  f"std={s['std']:.4f}  p10={s['p10']:.4f}  p50={s['p50']:.4f}  "
                  f"p90={s['p90']:.4f}")

    # Compare to last recorded metrics.json eval if present
    metrics_path = Path(args.ckpt).parent / "metrics.json"
    if metrics_path.exists():
        with open(metrics_path) as f:
            m = json.load(f)
        if m.get("eval"):
            last = m["eval"][-1]
            print(f"\n[reeval] compare to last recorded eval @ step {last.get('step')}:")
            for L in lengths:
                old = float(last["per_length_err"].get(str(L), float("nan")))
                new = result[L]
                delta = new - old
                print(f"  L{L:>4}: old={old:.4f}  new={new:.4f}  delta={delta:+.4f}")


if __name__ == "__main__":
    main()
