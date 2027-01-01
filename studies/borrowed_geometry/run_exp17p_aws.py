"""AWS L40S (`pg run`) entry point for Phase XII — Exp 17P:
Breaking the Preconditioning vs. Forgetting Pareto Frontier —
Causal Surgical Dissection of Parallel & Serial Hybrid SSM+Attention Models.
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
    import importlib.metadata

    os.environ["HF_HUB_OFFLINE"] = "0"
    os.environ.pop("TRANSFORMERS_OFFLINE", None)
    # Check transformers version via importlib.metadata BEFORE importing transformers into sys.modules!
    # (Upgrading after importing leaves the old 5.0.x Zamba2 bytecode in memory.)
    need_upgrade = False
    try:
        ver_str = importlib.metadata.version("transformers")
        ver_parts = tuple(int(p) for p in ver_str.split(".")[:2])
        if ver_parts < (5, 27):
            print(f"[Exp17P AWS] AMI transformers={ver_str} < 5.27; upgrading BEFORE import...", flush=True)
            need_upgrade = True
    except Exception:
        need_upgrade = True
    if need_upgrade:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "--upgrade", "transformers>=5.27,<6"],
            check=True,
        )
    for mod, pkg in (("scipy", "scipy"), ("datasets", "datasets"), ("pyarrow", "pyarrow")):
        try:
            __import__(mod)
        except ImportError:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=False)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="AWS GPU launcher for Exp 17P Hybrid Pareto Dissection")
    p.add_argument("--out", "--out-dir", dest="out", required=True)
    p.add_argument("--s3-sync-prefix", default=None)
    p.add_argument("--dry", action="store_true")
    args, extra = p.parse_known_args(argv)

    _ensure_deps()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    from studies.borrowed_geometry.experiments.exp17p_hybrid_pareto_dissection import main as exp17p_main

    cli_args: list[str] = [
        "--out-dir", str(out_dir),
        "--device", "cpu" if args.dry else "cuda",
        "--dtype", "float32" if args.dry else "bfloat16",
        "--train-steps", "1000",
        "--batch-size", "16",
        "--n-eval", "128",
        "--n-jac", "24",
        "--evict-cache",
        "--resume",
    ]
    if args.s3_sync_prefix:
        cli_args.extend(["--s3-sync-prefix", str(args.s3_sync_prefix)])
    if args.dry:
        cli_args.append("--dry")
    cli_args.extend(extra)
    return int(exp17p_main(cli_args))


if __name__ == "__main__":
    raise SystemExit(main())
