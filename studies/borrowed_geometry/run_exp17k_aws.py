"""AWS L40S (`pg run`) entry point for Phase VI-D — Exp 17K (3-Cartridge Composable Hardware Computer + O(1) Hot-Swap)."""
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
    for mod, pkg in (("scipy", "scipy"), ("datasets", "datasets"), ("pyarrow", "pyarrow")):
        try:
            __import__(mod)
        except ImportError:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=False)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="AWS L40S launcher for Exp 17K 3-Cartridge Computer + O(1) Hot-Swap")
    p.add_argument("--out", "--out-dir", dest="out", required=True)
    p.add_argument("--s3-sync-prefix", default=None)
    p.add_argument("--dry", action="store_true")
    args, extra = p.parse_known_args(argv)

    _ensure_deps()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    from studies.borrowed_geometry.experiments.exp17k_triple_cartridge_hotswap import main as exp17k_main

    cli_args: list[str] = [
        "--out-dir", str(out_dir),
        "--exp17i-dir", "/tmp/exp17i_frozen",
        "--cal-dir", "/tmp/exp17g_cal",
        "--device", "cpu" if args.dry else "cuda",
        "--dtype", "float32" if args.dry else "bfloat16",
        "--d-ff", "256",
        "--sub-steps", "360",
        "--rom2-steps", "360",
        "--pos-batch-size", "16",
        "--neg-batch-size", "8",
        "--lr", "2e-3",
        "--lambda-kl", "1.0",
        "--lambda-delta", "2.0",
        "--lambda-gate", "0.5",
        "--resume",
    ]
    if args.s3_sync_prefix:
        cli_args.extend(["--s3-sync-prefix", str(args.s3_sync_prefix)])
    if args.dry:
        cli_args.append("--dry")
    cli_args.extend(extra)
    return int(exp17k_main(cli_args))


if __name__ == "__main__":
    raise SystemExit(main())
