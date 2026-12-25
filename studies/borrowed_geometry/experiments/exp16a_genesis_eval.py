"""CLI for Experiment 16A: 4-Phase Genesis Evaluation Suite (zero_mlp=True)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch

from studies.borrowed_geometry.lib.exp16a_genesis import (
    ALL_EVAL_PHASES,
    GENESIS_CKPT_TOKENS_M,
    UNIVERSES,
    evaluate_genesis_suite,
)

DTYPE_MAP = {
    "float32": torch.float32,
    "fp32": torch.float32,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "fp16": torch.float16,
}


def _parse_csv_list(raw: Sequence[str] | None, allowed: Sequence[str], flag: str) -> list[str]:
    if not raw:
        return list(allowed)
    out: list[str] = []
    for item in raw:
        for tok in item.split(","):
            t = tok.strip()
            if t:
                if t not in allowed:
                    raise ValueError(f"Unknown {flag} value {t!r}; allowed: {list(allowed)}")
                if t not in out:
                    out.append(t)
    return out or list(allowed)


def _parse_tokens_m(raw: str | None, dry: bool) -> list[int]:
    if raw is None:
        return [0, 1] if dry else list(GENESIS_CKPT_TOKENS_M)
    vals = [int(x.strip()) for x in raw.split(",") if x.strip()]
    if not vals:
        raise ValueError("--ckpt-tokens-m cannot be empty")
    return vals


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Exp 16A: 4-phase Genesis evaluation suite on 100% MLP-stripped slices."
    )
    p.add_argument("--ckpt-dir", required=True, help="Directory holding archival checkpoints (or cache for S3 pull)")
    p.add_argument("--out-dir", required=True, help="Output directory for phase JSONs & adapters")
    p.add_argument("--phases", action="append", default=None, help=f"Subset of {list(ALL_EVAL_PHASES)}")
    p.add_argument("--universes", action="append", default=None, help=f"Subset of {list(UNIVERSES)}")
    p.add_argument("--ckpt-tokens-m", default=None, help="Comma-separated checkpoint token milestones in M")
    p.add_argument("--s3-ckpt-prefix", default=None, help="Optional S3 prefix to pull missing checkpoints from")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype", default="bfloat16", choices=list(DTYPE_MAP.keys()))
    p.add_argument("--resume", action="store_true")
    p.add_argument("--max-minutes", type=float, default=360.0)
    p.add_argument("--dry", action="store_true", help="Fast smoke run")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    phases = _parse_csv_list(args.phases, ALL_EVAL_PHASES, "--phases")
    universes = _parse_csv_list(args.universes, UNIVERSES, "--universes")
    tokens_m = _parse_tokens_m(args.ckpt_tokens_m, dry=bool(args.dry))
    dtype = DTYPE_MAP[args.dtype]

    evaluate_genesis_suite(
        args.ckpt_dir,
        args.out_dir,
        phases=phases,
        universes=universes,
        ckpt_tokens_m=tokens_m,
        s3_ckpt_prefix=args.s3_ckpt_prefix,
        device=args.device,
        compute_dtype=dtype,
        dry=bool(args.dry),
        resume=bool(args.resume),
        max_minutes=float(args.max_minutes),
        verbose=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
