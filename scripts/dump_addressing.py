"""Dump NTM addressing traces from a trained checkpoint over a fixed eval batch.

Loads a Model from a config + last.pt / checkpoint.pt, runs forward with
``collect_traces=True``, and saves the per-step addressing tensors
(``w_read``, ``w_write``, ``shift_read``, ``shift_write``, ``gamma_read``,
``gamma_write``) to a numpy npz file.

Used to mechanistically compare A5/42 (good-basin) vs A5/1337
(outlier-basin) addressing policies — looking for differences like
"positional vs content-bound" or "stable shift distribution vs scattered".

Usage:
    python -m scripts.dump_addressing --config configs/A5.yaml \\
        --ckpt results/A5/42/last.pt --out results/A5/42/addressing.npz \\
        --length 20 --batch 4
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from src.task import TaskBatch
from src.train import build_model, build_task


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--length", type=int, default=20,
                    help="copy task payload length to evaluate at")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=12345,
                    help="batch seed (fixed across runs for direct comparison)")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    print(f"[dump] config={args.config} ckpt={args.ckpt}")
    print(f"[dump] building model...")
    model = build_model(cfg).to(args.device)

    print(f"[dump] loading checkpoint...")
    ck = torch.load(args.ckpt, weights_only=False, map_location=args.device)
    trainable = ck.get("trainable") or ck.get("model")
    loaded = 0
    for name, p in model.named_parameters():
        if name in trainable:
            with torch.no_grad():
                p.copy_(trainable[name].to(p.device, p.dtype))
            loaded += 1
    print(f"[dump] loaded {loaded} trainable parameter tensors")

    task = build_task(cfg)
    batch_cpu = task.sample(batch_size=args.batch, length=args.length, seed=args.seed)
    batch = TaskBatch(
        inputs=batch_cpu.inputs.to(args.device),
        targets=batch_cpu.targets.to(args.device),
        mask=batch_cpu.mask.to(args.device),
        length=batch_cpu.length,
    )
    print(f"[dump] batch: shape={tuple(batch.inputs.shape)} length={batch.length}")

    model.eval()
    with torch.no_grad():
        loss, m = model(batch, collect_traces=True)
    trace = m["ntm_trace"]
    print(f"[dump] eval bit_err={m['bit_err']:.4f}")

    arrays = {
        "w_read":      trace.w_read.float().cpu().numpy(),
        "w_write":     trace.w_write.float().cpu().numpy(),
        "shift_read":  trace.shift_read.float().cpu().numpy(),
        "shift_write": trace.shift_write.float().cpu().numpy(),
        "gamma_read":  trace.gamma_read.float().cpu().numpy(),
        "gamma_write": trace.gamma_write.float().cpu().numpy(),
        "inputs":      batch.inputs.float().cpu().numpy(),
        "targets":     batch.targets.float().cpu().numpy(),
        "mask":        batch.mask.float().cpu().numpy(),
    }
    print(f"[dump] saving to {args.out}")
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **arrays)

    # Quick descriptive stats so the dump is interpretable without loading
    print(f"\n[dump] addressing stats:")
    print(f"  w_read shape:      {arrays['w_read'].shape}  (B, T, N)")
    print(f"  w_write shape:     {arrays['w_write'].shape}")
    print(f"  shift_read shape:  {arrays['shift_read'].shape}  (B, T, 3)")
    print(f"  gamma_read shape:  {arrays['gamma_read'].shape}  (B, T, 1)")
    print(f"  read addressing entropy mean: {-(arrays['w_read'] * np.log(arrays['w_read'].clip(1e-12))).sum(-1).mean():.3f}")
    print(f"  write addressing entropy mean: {-(arrays['w_write'] * np.log(arrays['w_write'].clip(1e-12))).sum(-1).mean():.3f}")
    print(f"  shift_read distribution mean: {arrays['shift_read'].mean(axis=(0,1))}")
    print(f"  shift_write distribution mean: {arrays['shift_write'].mean(axis=(0,1))}")
    print(f"  gamma_read mean: {arrays['gamma_read'].mean():.3f}  (sharpening)")
    print(f"  gamma_write mean: {arrays['gamma_write'].mean():.3f}")


if __name__ == "__main__":
    main()
