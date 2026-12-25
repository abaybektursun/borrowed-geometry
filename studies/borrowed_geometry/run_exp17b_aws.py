"""AWS ``pg run`` entry point for Exp 17B (Working von Neumann Language Machine).

Optimized for ``1x AWS L40S (48 GB)``:
  - Stage 0B-1 (``stage0b_qwen25``): ~8 min
  - Full 17B Qwen2.5-7B (``full17b_qwen25``) + Dense+LoRA baselines (``baselines_lora``): ~65 min
  - Full 17B Qwen3-30B-A3B at ``K* >= 24`` (``full17b_qwen3``): ~95 min

Pass ``--phases ...`` to override the default phase list cleanly.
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
    for mod, pkg in (("scipy", "scipy"),):
        try:
            __import__(mod)
        except ImportError:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AWS pg wrapper for Exp 17B (Working von Neumann Machine)")
    parser.add_argument("--out", required=True, help="Output directory (/work/out)")
    parser.add_argument("--max-minutes", type=float, default=360.0)
    parser.add_argument("--s3-sync-prefix", type=str, default=None)
    args, extra = parser.parse_known_args(argv)

    _ensure_deps()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    from studies.borrowed_geometry.experiments.exp17b_von_neumann import main as exp17b_main

    has_phases = any(tok == "--phases" or tok.startswith("--phases=") or tok == "--stage0-only" for tok in extra)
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
    if not has_phases:
        cli_args.extend(["--phases", "stage0b_qwen25", "full17b_qwen25", "baselines_lora"])
    if args.s3_sync_prefix:
        cli_args.extend(["--s3-sync-prefix", str(args.s3_sync_prefix)])
    cli_args.extend(extra)

    return int(exp17b_main(cli_args))


if __name__ == "__main__":
    raise SystemExit(main())
