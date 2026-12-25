"""AWS ``pg run`` entry point for Exp 15C (Zero-Knowledge Calibration Ladder & Hot-Swappable von Neumann ROM Cartridge)."""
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
    parser = argparse.ArgumentParser(description="AWS pg wrapper for Exp 15C")
    parser.add_argument("--out", required=True, help="Output directory (/work/out)")
    parser.add_argument("--max-minutes", type=float, default=360.0)
    args, extra = parser.parse_known_args(argv)

    _ensure_deps()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    from studies.borrowed_geometry.experiments.exp15c_language_vonneumann import main as exp15c_main

    return int(
        exp15c_main(
            [
                "--out-dir",
                str(out_dir),
                "--device",
                "cuda",
                "--dtype",
                "bfloat16",
                "--max-minutes",
                str(args.max_minutes),
                "--resume",
                *extra,
            ]
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
