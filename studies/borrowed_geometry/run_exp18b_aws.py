"""AWS GPU launcher for Pillar 2 (Exp 18B: Clean Forgetting-Factor Actuation, Null RF, BLOOM Clip & Reconciliation)."""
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
    if not os.environ.get("HF_TOKEN"):
        try:
            tok = subprocess.check_output(
                ["aws", "ssm", "get-parameter", "--name", "/pg-lineage/hf-token", "--with-decryption",
                 "--query", "Parameter.Value", "--output", "text", "--region", "us-east-1"],
                stderr=subprocess.DEVNULL, text=True, timeout=15,
            ).strip()
            if tok:
                os.environ["HF_TOKEN"] = tok
                os.environ["HUGGING_FACE_HUB_TOKEN"] = tok
        except Exception:
            pass
    try:
        tf_ver = tuple(int(p) for p in importlib.metadata.version("transformers").split(".")[:2])
    except Exception:
        tf_ver = (0, 0)
    if tf_ver < (5, 27):
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--upgrade", "transformers>=5.27"], check=False)
    for mod, pkg in (("scipy", "scipy"), ("datasets", "datasets"), ("pyarrow", "pyarrow"), ("safetensors", "safetensors")):
        try:
            __import__(mod)
        except ImportError:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=False)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out", "--out-dir", dest="out", required=True)
    p.add_argument("--s3-sync-prefix", default=None)
    p.add_argument("--dry", action="store_true")
    args, extra = p.parse_known_args(argv)

    _ensure_deps()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    from studies.borrowed_geometry.experiments.exp18b_clean_replications import main as exp18b_main

    cli: list[str] = [
        "--out-dir", str(out_dir),
        "--device", "cpu" if args.dry else "cuda",
        "--dtype", "float32" if args.dry else "bfloat16",
    ]
    if args.s3_sync_prefix:
        s3_pfx = str(args.s3_sync_prefix)
        if not s3_pfx.startswith("s3://"):
            s3_pfx = f"s3://pg-lineage-769063704696/{s3_pfx.lstrip('/')}"
        cli.extend(["--s3-sync-prefix", s3_pfx])
    if args.dry:
        cli.append("--dry")
    cli.extend(extra)
    return int(exp18b_main(cli))


if __name__ == "__main__":
    raise SystemExit(main())
