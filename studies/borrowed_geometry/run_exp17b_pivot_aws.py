"""AWS ``pg run`` entry point for Exp 17B-Pivot (4-Shell Anatomist).

Designed for EITHER ``1x AWS L40S (48 GB)`` OR ``1x 80/96 GB Spot GPU`` (~30 min total):
  1. ``arch_induction_probes`` (~5 min, zero training)
  2. ``anti_confound_sym`` (2-shot Trivia + Cloze STEM reusing saved Stage-0B-2 ``cal_state``)
  3. ``asymmetric_carves`` (6 asymmetric single-sided ``bias_only`` carves + ``row_shuffle_K24``;
     uses < 4 GB streaming teacher-target caching automatically on 48 GB GPUs)
  4. ``logit_lens_trivia`` (48-layer white-box factual disinhibition trajectory; streams ``K=0``
     automatically on 48 GB GPUs)

Pass ``--phases ...`` to run any subset cleanly.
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
    parser = argparse.ArgumentParser(description="AWS pg wrapper for Exp 17B-Pivot (4-Shell Anatomist)")
    parser.add_argument("--out", required=True, help="Output directory (/work/out)")
    parser.add_argument("--max-minutes", type=float, default=180.0)
    parser.add_argument("--s3-sync-prefix", type=str, default=None)
    parser.add_argument(
        "--s3-cal-prefix",
        type=str,
        default="s3://pg-lineage-769063704696/results/exp17b_stage0_q3/stage0b_qwen3/",
        help="S3 prefix holding Stage-0B-2 cal_state_K*_bias_only.pt & qwen3_30b_english_probe.json",
    )
    parser.add_argument("--phases", nargs="+", default=None, help="Optional phase subset")
    parser.add_argument(
        "--resume",
        action="store_true",
        default=True,
        help="Enable granular resume (enabled by default; pass --no-resume to disable)",
    )
    parser.add_argument("--no-resume", action="store_true", help="Disable resume")
    args, extra = parser.parse_known_args(argv)

    _ensure_deps()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    from studies.borrowed_geometry.experiments.exp17b_shell_pivot import main as pivot_main

    has_device = any(tok == "--device" or tok.startswith("--device=") for tok in extra)
    has_dtype = any(tok == "--dtype" or tok.startswith("--dtype=") for tok in extra)

    cli_args: list[str] = [
        "--out-dir",
        str(out_dir),
        "--max-minutes",
        str(args.max_minutes),
    ]
    if not has_device:
        cli_args.extend(["--device", "cuda"])
    if not has_dtype:
        cli_args.extend(["--dtype", "bfloat16"])
    if args.resume and not args.no_resume:
        cli_args.append("--resume")
    if args.phases:
        cli_args.append("--phases")
        cli_args.extend(args.phases)
    if args.s3_sync_prefix:
        cli_args.extend(["--s3-sync-prefix", str(args.s3_sync_prefix)])
    if args.s3_cal_prefix and args.s3_cal_prefix.lower() != "none":
        cli_args.extend(["--s3-cal-prefix", str(args.s3_cal_prefix)])
    cli_args.extend(extra)

    return int(pivot_main(cli_args))


if __name__ == "__main__":
    raise SystemExit(main())
