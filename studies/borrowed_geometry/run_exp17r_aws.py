"""AWS L40S (`pg run`) entry point for Phase XIV — Exp 17R:
The Zero-Shot Forgetting-Factor Gauge Dial — Continuous Pareto Navigation &
Exact Analytical FF-RLS Control of Frozen 0%-MLP Transformers, Proteins,
0-SGD Feynman v2, and Native ALiBi Inverse Surgery.
"""
from __future__ import annotations

import argparse
import importlib.metadata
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
    # Check transformers version BEFORE importing transformers (Lesson #95b!)
    try:
        tf_ver = tuple(int(p) for p in importlib.metadata.version("transformers").split(".")[:2])
    except Exception:
        tf_ver = (0, 0)
    if tf_ver < (5, 27):
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--upgrade", "transformers>=5.27"], check=False)
    for mod, pkg in (("scipy", "scipy"), ("safetensors", "safetensors")):
        try:
            __import__(mod)
        except ImportError:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=False)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="AWS L40S launcher for Exp 17R Zero-Shot Forgetting-Factor Gauge Dial")
    p.add_argument("--out", "--out-dir", dest="out", required=True)
    p.add_argument("--s3-sync-prefix", default=None)
    p.add_argument("--dry", action="store_true")
    args, extra = p.parse_known_args(argv)

    _ensure_deps()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    from studies.borrowed_geometry.experiments.exp17r_forgetting_gauge import main as exp17r_main

    cli_args: list[str] = [
        "--out-dir", str(out_dir),
        "--device", "cpu" if args.dry else "cuda",
        "--dtype", "float32" if args.dry else "bfloat16",
        "--train-steps", "800",
        "--batch-size", "16",
        "--n-eval", "128",
        "--n-jac", "24",
        "--evict-cache",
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
    return int(exp17r_main(cli_args))


if __name__ == "__main__":
    raise SystemExit(main())
