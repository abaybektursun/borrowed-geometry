"""CLI for Experiment 16A: Train one matched 88.1M Genesis Universe (0 -> 1B Tokens)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch

from studies.borrowed_geometry.lib.exp9_compiler import CompilerConfig
from studies.borrowed_geometry.lib.exp16a_genesis import (
    GENESIS_88M_CONFIG,
    GENESIS_CKPT_STEPS,
    GENESIS_INIT_SEED,
    UNIVERSES,
    train_genesis_universe,
)

DTYPE_MAP = {
    "float32": torch.float32,
    "fp32": torch.float32,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "fp16": torch.float16,
}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Exp 16A: Train one matched 88.1M Genesis universe (0 -> 1B tokens)."
    )
    p.add_argument("--universe", required=True, choices=list(UNIVERSES))
    p.add_argument("--out-dir", required=True, help="Output directory for checkpoints & summary")
    p.add_argument("--data-dir", default=None, help="Optional data directory for proteins/english memmaps")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype", default="bfloat16", choices=list(DTYPE_MAP.keys()))
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--min-lr", type=float, default=6e-5)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--warmup-steps", type=int, default=150)
    p.add_argument("--total-steps", type=int, default=15259)
    p.add_argument("--resume-every", type=int, default=1000)
    p.add_argument("--seed", type=int, default=GENESIS_INIT_SEED)
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--s3-ckpt-prefix", default=None, help="Optional S3 prefix for immediate archival ckpt sync")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--max-minutes", type=float, default=360.0)
    p.add_argument("--target-train-tokens", type=int, default=None, help="Optional cap on packed memmap train tokens")
    p.add_argument("--dry", action="store_true", help="Fast tiny-model smoke run")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    dtype = DTYPE_MAP[args.dtype]

    if args.dry:
        cfg = CompilerConfig(
            n_layers=2,
            hidden_size=32,
            n_heads=4,
            head_dim=8,
            ffn_size=64,
            vocab_size=256,
            max_seq_len=32,
            rope_theta=10000.0,
            tie_word_embeddings=True,
        )
        total_steps = min(args.total_steps, 4) if args.total_steps != 15259 else 2
        ckpt_steps = {0: 0, 1: total_steps}
        batch_size = min(args.batch_size, 4)
        grad_accum = 1
        warmup_steps = 1
        resume_every = 1
        compile_model = False
    else:
        cfg = GENESIS_88M_CONFIG
        total_steps = int(args.total_steps)
        ckpt_steps = dict(GENESIS_CKPT_STEPS)
        batch_size = int(args.batch_size)
        grad_accum = int(args.grad_accum)
        warmup_steps = int(args.warmup_steps)
        resume_every = int(args.resume_every)
        compile_model = not bool(args.no_compile)

    train_genesis_universe(
        args.universe,
        args.out_dir,
        data_dir=args.data_dir,
        cfg=cfg,
        device=args.device,
        dtype=dtype,
        batch_size=batch_size,
        grad_accum=grad_accum,
        lr=args.lr,
        min_lr=args.min_lr,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        warmup_steps=warmup_steps,
        total_steps=total_steps,
        ckpt_steps=ckpt_steps,
        resume_every=resume_every,
        seed=args.seed,
        compile_model=compile_model,
        s3_ckpt_prefix=args.s3_ckpt_prefix,
        dry=bool(args.dry),
        resume=bool(args.resume),
        max_minutes=float(args.max_minutes),
        target_train_tokens=args.target_train_tokens,
        verbose=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
