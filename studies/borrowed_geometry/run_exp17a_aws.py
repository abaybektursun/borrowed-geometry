"""AWS ``1x L40S (48 GB)`` / ``pg run`` entry point for Phase V — Exp 17A
(Exact Physics Closure & Mathematical Theorem of Platonic Operators).

Features:
  - Automatic dependency & disk-space check (``scipy`` + optional ``matplotlib``).
  - Atomic per-item & per-phase JSON checkpointing with ``--resume``.
  - Optional immediate ``aws s3 sync`` after every sub-item & phase via ``--s3-sync-prefix``.
  - Supports ``--stage0``, ``--dry``, ``--include-musicgen``, ``--no-evict``, ``--max-minutes``.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _ensure_deps() -> None:
    os.environ["HF_HUB_OFFLINE"] = "0"
    os.environ.pop("TRANSFORMERS_OFFLINE", None)
    for mod, pkg in (("scipy", "scipy"), ("matplotlib", "matplotlib")):
        try:
            __import__(mod)
        except ImportError:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=False)


def _check_disk_space(out_dir: Path) -> None:
    try:
        usage = shutil.disk_usage(out_dir)
        free_gb = usage.free / (1024.0 ** 3)
        print(f"[Exp17A AWS] Disk free at {out_dir}: {free_gb:.1f} GB", flush=True)
        if free_gb < 20.0:
            print(
                f"[Exp17A AWS] WARNING: low disk space ({free_gb:.1f} GB < 20 GB); "
                "ensure HF cache eviction is enabled (do not pass --no-evict).",
                flush=True,
            )
    except OSError:
        pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="AWS L40S launcher for Phase V — Exp 17A Physics Closure"
    )
    parser.add_argument("--out", "--out-dir", dest="out", required=True, help="Output directory (/work/out)")
    parser.add_argument("--ckpt-dir", type=str, default=None, help="Checkpoint cache dir (default: outside --out)")
    parser.add_argument("--phase", "--phases", dest="phases", nargs="+", default=None)
    parser.add_argument("--max-minutes", type=float, default=360.0)
    parser.add_argument("--s3-ckpt-prefix", type=str, default="s3://pg-lineage-769063704696/exp16a/checkpoints")
    parser.add_argument("--s3-sync-prefix", type=str, default=None)
    parser.add_argument("--stage0", action="store_true")
    parser.add_argument("--dry", action="store_true")
    parser.add_argument("--include-musicgen", action="store_true")
    parser.add_argument("--no-evict", action="store_true")
    args, extra = parser.parse_known_args(argv)

    _ensure_deps()

    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(args.ckpt_dir).resolve() if args.ckpt_dir else (out_dir.parent / "ckpt_cache")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    _check_disk_space(out_dir)

    from studies.borrowed_geometry.experiments.exp17a_physics_closure import main as exp17a_main

    cli_args: list[str] = [
        "--out-dir",
        str(out_dir),
        "--ckpt-dir",
        str(ckpt_dir),
        "--s3-ckpt-prefix",
        str(args.s3_ckpt_prefix),
        "--device",
        "cpu" if args.dry else "cuda",
        "--dtype",
        "float32" if args.dry else "bfloat16",
        "--max-minutes",
        str(args.max_minutes),
        "--resume",
    ]
    if args.phases:
        cli_args.extend(["--phases", *args.phases])
    if args.s3_sync_prefix:
        cli_args.extend(["--s3-sync-prefix", str(args.s3_sync_prefix)])
    if args.stage0:
        cli_args.append("--stage0")
    if args.dry:
        cli_args.append("--dry")
    if args.include_musicgen:
        cli_args.append("--include-musicgen")
    if args.no_evict:
        cli_args.append("--no-evict")
    cli_args.extend(extra)

    rc = int(exp17a_main(cli_args))

    # Auto-render unified summary report on completion
    if rc == 0:
        try:
            from studies.borrowed_geometry.report_exp17 import main as report_main
            report_main(["--exp17a-dir", str(out_dir)])
        except Exception as exc:
            print(f"[Exp17A AWS] Report rendering warning (non-fatal): {exc}", flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
