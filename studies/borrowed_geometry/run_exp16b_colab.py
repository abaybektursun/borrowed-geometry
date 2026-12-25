"""Self-contained Colab Ultra launcher for Exp 16B (Pythia-70M -> 2.8B across all 6
training steps 0 -> 143k + 410m & 2.8b step-trajectory Procrustes <-> Feynman v2).

Writes atomic per-checkpoint JSONs after every single ``(scale, step)`` so runs can
be resumed cleanly across Colab disconnects.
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
        return "/content/exp16b_out"
    return str(_REPO_ROOT / "studies" / "borrowed_geometry" / "results" / "exp16b_colab")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Colab Ultra resumable launcher for Exp 16B (Pythia 70M..2.8B x 6 steps)"
    )
    parser.add_argument("--out-dir", type=str, default=_default_out_dir())
    parser.add_argument("--max-minutes", type=float, default=600.0)
    parser.add_argument("--s3-sync-prefix", type=str, default=None)
    args, extra = parser.parse_known_args(argv)

    _ensure_deps()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    from studies.borrowed_geometry.experiments.exp16b_pythia_scaling import main as exp16b_main

    cli_args = [
        "--out-dir",
        str(out_dir),
        "--scales",
        "70m,160m,410m,1b,2.8b",
        "--steps",
        "step0,step1000,step4000,step16000,step64000,step143000",
        "--procrustes-scales",
        "410m,2.8b",
        "--procrustes-traj-scales",
        "410m,2.8b",
        "--procrustes-anchors",
        "feynman_v2",
        "--phases",
        "trajectory,procrustes,fit",
        "--device",
        "auto",
        "--dtype",
        "auto",
        "--max-minutes",
        str(args.max_minutes),
        "--resume",
    ]
    if args.s3_sync_prefix:
        cli_args.extend(["--s3-sync-prefix", str(args.s3_sync_prefix)])
    cli_args.extend(extra)

    return int(exp16b_main(cli_args))


if __name__ == "__main__":
    raise SystemExit(main())
