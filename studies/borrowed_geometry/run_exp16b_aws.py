"""AWS ``pg run`` entry point for Exp 16B (Pythia-6.9B/12B top-of-scale trajectory +
full 7-scale Cross-Scale Procrustes matrix <-> Feynman v2 & Qwen3-30B-A3B + Chinchilla fit).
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
    parser = argparse.ArgumentParser(description="AWS pg wrapper for Exp 16B (Pythia Scaling Law)")
    parser.add_argument("--out", required=True, help="Output directory (/work/out)")
    parser.add_argument("--max-minutes", type=float, default=360.0)
    parser.add_argument("--s3-sync-prefix", type=str, default=None)
    args, extra = parser.parse_known_args(argv)

    _ensure_deps()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    from studies.borrowed_geometry.experiments.exp16b_pythia_scaling import main as exp16b_main

    cli_args = [
        "--out-dir",
        str(out_dir),
        "--scales",
        "6.9b,12b",
        "--steps",
        "step0,step4000,step16000,step143000",
        "--procrustes-scales",
        "70m,160m,410m,1b,2.8b,6.9b,12b",
        "--procrustes-traj-scales",
        "410m,2.8b",
        "--procrustes-traj-steps",
        "step0,step1000,step4000,step16000,step64000,step143000",
        "--procrustes-anchors",
        "feynman_v2,qwen3_30b",
        "--phases",
        "trajectory,procrustes,fit",
        "--device",
        "cuda",
        "--dtype",
        "bfloat16",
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
