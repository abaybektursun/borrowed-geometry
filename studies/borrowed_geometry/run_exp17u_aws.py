"""AWS GPU (`pg run --no-weights`) entry point for Phase XVII — Exp 17U:
GPT-2-Small Scale (16L d=768, 126M params, V=16,384, 300M tokens) & Cross-Universe
Falsification (UniRef50 V=32 Proteins & V=4096 Pure Symbolic Integers).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _ensure_deps() -> None:
    os.environ["HF_HUB_OFFLINE"] = "0"
    os.environ.pop("TRANSFORMERS_OFFLINE", None)
    for mod, pkg in (("scipy", "scipy"), ("datasets", "datasets"), ("pyarrow", "pyarrow"), ("tokenizers", "tokenizers")):
        try:
            __import__(mod)
        except ImportError:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=False)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="AWS GPU launcher for Exp 17U Scaling & Cross-Universe Falsification")
    p.add_argument("--out", "--out-dir", dest="out", required=True)
    p.add_argument("--s3-sync-prefix", default=None)
    p.add_argument("--dry", action="store_true")
    args, extra = p.parse_known_args(argv)

    _ensure_deps()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    from studies.borrowed_geometry.experiments.exp17u_scaling_and_universes import main as exp17u_main

    cli_args: list[str] = [
        "--out-dir", str(out_dir),
        "--device", "cpu" if args.dry else "cuda",
        "--dtype", "float32" if args.dry else "bfloat16",
        "--probe-train-steps", "800",
        "--probe-p2-steps", "500",
        "--probe-batch-size", "16",
        "--resume",
    ]
    if args.s3_sync_prefix:
        s3_pfx = str(args.s3_sync_prefix)
        if not s3_pfx.startswith("s3://"):
            s3_pfx = f"s3://pg-lineage-769063704696/{s3_pfx.lstrip('/')}"
        cli_args.extend(["--s3-sync-prefix", s3_pfx])
    if args.dry:
        cli_args.append("--dry")
    cli_args.extend(extra)
    return int(exp17u_main(cli_args))


if __name__ == "__main__":
    raise SystemExit(main())
