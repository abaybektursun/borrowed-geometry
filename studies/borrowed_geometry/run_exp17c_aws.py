"""AWS ``pg run`` entry point for Exp 17C (Zero-Text Test-Tone Gauge vs. *Plato's Key*
& Gauge-Exact Cross-Architecture Cartridge Teleportation vs. `Cross-LoRA`).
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
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    for mod, pkg in (("scipy", "scipy"), ("datasets", "datasets")):
        try:
            __import__(mod)
        except ImportError:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="AWS pg wrapper for Exp 17C (Gauge Showdown & Cartridge Teleportation)"
    )
    parser.add_argument("--out", required=True, help="Output directory (/work/out)")
    parser.add_argument("--max-minutes", type=float, default=240.0)
    parser.add_argument("--s3-sync-prefix", type=str, default=None)
    parser.add_argument("--stage0-only", action="store_true")
    parser.add_argument("--phases", nargs="+", default=None)
    args, extra = parser.parse_known_args(argv)

    _ensure_deps()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    from studies.borrowed_geometry.experiments.exp17c_gauge_teleport import main as exp17c_main

    cli_args = [
        "--out-dir",
        str(out_dir),
        "--device",
        "cuda",
        "--dtype",
        "bfloat16",
        "--max-minutes",
        str(args.max_minutes),
        "--resume",
    ]
    if args.stage0_only:
        cli_args.append("--stage0-only")
    if args.phases:
        cli_args.extend(["--phases", *args.phases])
    if args.s3_sync_prefix:
        cli_args.extend(["--s3-sync-prefix", str(args.s3_sync_prefix)])
    cli_args.extend(extra)

    return int(exp17c_main(cli_args))


if __name__ == "__main__":
    raise SystemExit(main())
