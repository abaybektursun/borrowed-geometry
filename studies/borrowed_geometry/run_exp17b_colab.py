"""Self-contained Colab Ultra (G4 96GB / A100 80GB) launcher for Exp 17B.

Designed for Stage 0B-2 on ``Qwen/Qwen3-30B-A3B`` (``K in {0, 8, 16, 24, 32, 40}`` carving
curve + Intact teacher cache + 48L English induction probe), with granular atomic JSON and
checkpoint writes after every completed depth ``K`` so runs resume seamlessly across disconnects.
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


def _default_out_dir() -> str:
    if Path("/content").is_dir():
        return "/content/exp17b_out"
    return str(_REPO_ROOT / "studies" / "borrowed_geometry" / "results" / "exp17b_colab")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Colab Ultra resumable launcher for Exp 17B (Qwen3-30B-A3B Stage 0B-2 carving curve)"
    )
    parser.add_argument("--out-dir", type=str, default=_default_out_dir())
    parser.add_argument("--max-minutes", type=float, default=600.0)
    parser.add_argument("--s3-sync-prefix", type=str, default=None)
    args, extra = parser.parse_known_args(argv)

    _ensure_deps()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    from studies.borrowed_geometry.experiments.exp17b_von_neumann import main as exp17b_main

    has_phases = any(tok == "--phases" or tok.startswith("--phases=") or tok == "--stage0-only" for tok in extra)
    cli_args = [
        "--out-dir",
        str(out_dir),
        "--device",
        "auto",
        "--dtype",
        "auto",
        "--max-minutes",
        str(args.max_minutes),
        "--resume",
        "--cleanup-teacher-hidden",
    ]
    if not has_phases:
        cli_args.extend(["--phases", "stage0b_qwen3"])
    if args.s3_sync_prefix:
        cli_args.extend(["--s3-sync-prefix", str(args.s3_sync_prefix)])
    cli_args.extend(extra)

    return int(exp17b_main(cli_args))


if __name__ == "__main__":
    raise SystemExit(main())
