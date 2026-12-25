"""AWS ``pg run`` entry point for Exp 16A: 4-Phase Genesis Evaluation Suite."""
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
    for mod, pkg in (("scipy", "scipy"), ("tokenizers", "tokenizers")):
        try:
            __import__(mod)
        except ImportError:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AWS pg wrapper for Exp 16A Genesis Evaluation Suite")
    parser.add_argument("--out", required=True, help="Output directory (/work/out)")
    parser.add_argument("--max-minutes", type=float, default=360.0)
    parser.add_argument(
        "--s3-ckpt-prefix",
        default="s3://pg-lineage-769063704696/exp16a/checkpoints",
    )
    parser.add_argument("--ckpt-dir", default=None, help="Local cache dir for pulled S3 checkpoints")
    args, extra = parser.parse_known_args(argv)

    _ensure_deps()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(args.ckpt_dir) if args.ckpt_dir else (out_dir.parent / "ckpt_cache")
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    from studies.borrowed_geometry.experiments.exp16a_genesis_eval import main as eval_main

    return int(
        eval_main(
            [
                "--ckpt-dir",
                str(ckpt_dir),
                "--out-dir",
                str(out_dir),
                "--s3-ckpt-prefix",
                str(args.s3_ckpt_prefix),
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
