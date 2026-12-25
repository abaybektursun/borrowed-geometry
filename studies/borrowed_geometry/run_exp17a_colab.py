"""Colab Ultra (``1x A100-80GB`` / ``1x G4-96GB``) resumable launcher for Phase V — Exp 17A
(Exact Physics Closure & Mathematical Theorem of Platonic Operators).

Features:
  - Atomic per-item & per-phase checkpointing with ``--resume`` across Colab disconnects.
  - Aggressive HF cache eviction between large families (Pythia-6.9B/12B, Qwen3-30B,
    Falcon-Mamba-7B, MusicGen-medium) unless ``--no-evict`` is passed.
  - Optional S3 sync (``--s3-sync-prefix``) and Google Drive mirror (``--drive-sync-dir``).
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


def _default_out_dir() -> str:
    if Path("/content").is_dir():
        return "/content/exp17a_out"
    return str(_REPO_ROOT / "studies" / "borrowed_geometry" / "results" / "exp17a_colab")


def _mirror_to_drive(out_dir: Path, drive_dir: str | None) -> None:
    if not drive_dir:
        return
    dst = Path(drive_dir)
    dst.mkdir(parents=True, exist_ok=True)
    for src_file in out_dir.rglob("*"):
        if src_file.is_file() and src_file.suffix in (".json", ".md", ".png"):
            rel = src_file.relative_to(out_dir)
            target = dst / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_file, target)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Colab Ultra resumable launcher for Phase V — Exp 17A Physics Closure"
    )
    parser.add_argument("--out-dir", type=str, default=_default_out_dir())
    parser.add_argument("--drive-sync-dir", type=str, default=None, help="Optional Google Drive mirror directory")
    parser.add_argument("--phase", "--phases", dest="phases", nargs="+", default=None)
    parser.add_argument("--max-minutes", type=float, default=600.0)
    parser.add_argument("--s3-ckpt-prefix", type=str, default="s3://pg-lineage-769063704696/exp16a/checkpoints")
    parser.add_argument("--s3-sync-prefix", type=str, default=None)
    parser.add_argument("--stage0", action="store_true")
    parser.add_argument("--dry", action="store_true")
    parser.add_argument("--include-musicgen", action="store_true")
    parser.add_argument("--no-evict", action="store_true")
    args, extra = parser.parse_known_args(argv)

    _ensure_deps()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    from studies.borrowed_geometry.experiments.exp17a_physics_closure import main as exp17a_main

    cli_args: list[str] = [
        "--out-dir",
        str(out_dir),
        "--s3-ckpt-prefix",
        str(args.s3_ckpt_prefix),
        "--device",
        "cpu" if args.dry else "auto",
        "--dtype",
        "float32" if args.dry else "auto",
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

    if rc == 0:
        try:
            from studies.borrowed_geometry.report_exp17 import main as report_main
            report_main(["--exp17a-dir", str(out_dir)])
        except Exception as exc:
            print(f"[Exp17A Colab] Report rendering warning (non-fatal): {exc}", flush=True)
        _mirror_to_drive(out_dir, args.drive_sync_dir)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
