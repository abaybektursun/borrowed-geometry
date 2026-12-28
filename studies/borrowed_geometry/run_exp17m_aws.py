"""AWS L40S (`pg run`) entry point for Phase X — Exp 17M:
Non-Transformer State-Space (Mamba-1, Mamba-2 SSD, Falcon-Mamba-7B, Mamba-Codestral-7B)
& Linear-Recurrent (RWKV-4 0%-MLP) Platonic Operator Universality Test.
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
    for mod, pkg in (("scipy", "scipy"), ("datasets", "datasets"), ("pyarrow", "pyarrow")):
        try:
            __import__(mod)
        except ImportError:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=False)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="AWS GPU launcher for Exp 17M Non-Transformer Universality")
    p.add_argument("--out", "--out-dir", dest="out", required=True)
    p.add_argument("--s3-sync-prefix", default=None)
    p.add_argument("--phase1-s3-uri", default=None)
    p.add_argument("--phases", default="1,2,3")
    p.add_argument("--dry", action="store_true")
    args, extra = p.parse_known_args(argv)

    _ensure_deps()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.phase1_s3_uri and not args.dry:
        dst = out_dir / "phase1_summary.json"
        if not dst.is_file():
            subprocess.run(["aws", "s3", "cp", str(args.phase1_s3_uri), str(dst)], check=True)

    from studies.borrowed_geometry.experiments.exp17m_ssm_non_transformer_universality import main as exp17m_main

    cli_args: list[str] = [
        "--out-dir", str(out_dir),
        "--phases", str(args.phases),
        "--device", "cpu" if args.dry else "cuda",
        "--dtype", "float32" if args.dry else "bfloat16",
        "--train-steps", "1000",
        "--p2-train-steps", "400",
        "--batch-size", "32",
        "--n-perm", "50",
        "--bus-steps", "1200",
        "--dagger-rounds", "4",
        "--dagger-eps", "48",
        "--dagger-updates", "120",
        "--n-eval-eps", "64",
        "--resume",
    ]
    if args.s3_sync_prefix:
        cli_args.extend(["--s3-sync-prefix", str(args.s3_sync_prefix)])
    if args.dry:
        cli_args.append("--dry")
    cli_args.extend(extra)
    return int(exp17m_main(cli_args))


if __name__ == "__main__":
    raise SystemExit(main())
