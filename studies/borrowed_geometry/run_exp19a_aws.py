#!/usr/bin/env python3
"""AWS pg-lineage runner for Exp 19A — Day-1 Pre-Registered Kill-Switch KS-1."""
from __future__ import annotations

import argparse
import importlib.metadata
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
    if not os.environ.get("HF_TOKEN"):
        try:
            tok = subprocess.check_output(
                [
                    "aws", "ssm", "get-parameter",
                    "--name", "/pg-lineage/hf-token",
                    "--with-decryption",
                    "--query", "Parameter.Value",
                    "--output", "text",
                    "--region", os.environ.get("AWS_DEFAULT_REGION", "us-east-1"),
                ],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=15,
            ).strip()
            if tok:
                os.environ["HF_TOKEN"] = tok
                os.environ["HUGGING_FACE_HUB_TOKEN"] = tok
                print("[run_exp19a_aws] Loaded HF_TOKEN from SSM.", flush=True)
        except Exception as e:
            print(f"[run_exp19a_aws] Warning: could not load HF_TOKEN from SSM: {e}", flush=True)

    try:
        tf_ver = tuple(int(p) for p in importlib.metadata.version("transformers").split(".")[:2])
    except Exception:
        tf_ver = (0, 0)
    if tf_ver < (5, 27):
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--upgrade", "transformers>=5.27"], check=False)
    for mod, pkg in (("scipy", "scipy"), ("safetensors", "safetensors")):
        try:
            __import__(mod)
        except ImportError:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=False)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="AWS runner for Exp 19A KS-1")
    p.add_argument("--out", "--out-dir", dest="out", default=os.environ.get("PG_OUTPUT_DIR", "/work/out"))
    p.add_argument("--s3-sync-prefix", default=None)
    p.add_argument("--parts", default=os.environ.get("EXP19A_PARTS", "a,b"))
    p.add_argument("--seeds", default=os.environ.get("EXP19A_SEEDS", "42,101,202"))
    p.add_argument("--models", default=os.environ.get("EXP19A_MODELS", "llama31_8b_inst,qwen25_7b_inst,gemma2_9b_it"))
    p.add_argument("--train-steps", default=os.environ.get("EXP19A_STEPS", "3000"))
    p.add_argument("--batch-size", default=os.environ.get("EXP19A_BS", "64"))
    p.add_argument("--m-draws", default=os.environ.get("EXP19A_M_DRAWS", "10"))
    p.add_argument("--budget-min", default=None)
    p.add_argument("--dry", action="store_true")
    args, extra = p.parse_known_args(argv)

    _ensure_deps()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    s3_pfx = args.s3_sync_prefix
    if not s3_pfx:
        bucket = os.environ.get("PG_S3_BUCKET", "pg-lineage-769063704696")
        pref = os.environ.get("PG_S3_PREFIX", "").strip("/")
        if pref:
            s3_pfx = f"s3://{bucket}/{pref}/live"
    elif not s3_pfx.startswith("s3://"):
        s3_pfx = f"s3://pg-lineage-769063704696/{s3_pfx.lstrip('/')}"

    from studies.borrowed_geometry.experiments.exp19a_ks1_anticopy_and_7b_census import main as exp19a_main

    cli: list[str] = [
        "--out-dir", str(out_dir),
        "--parts", str(args.parts),
        "--seeds", str(args.seeds),
        "--models", str(args.models),
        "--train-steps", str(args.train_steps),
        "--batch-size", str(args.batch_size),
        "--m-draws", str(args.m_draws),
        "--device", "cpu" if args.dry else "cuda",
        "--dtype", "float32" if args.dry else "bfloat16",
    ]
    if s3_pfx:
        cli.extend(["--s3-sync-prefix", s3_pfx])
    if args.dry:
        cli.append("--dry")
    cli.extend(extra)
    print("[run_exp19a_aws] Running:", " ".join(cli), flush=True)
    return int(exp19a_main(cli))


if __name__ == "__main__":
    raise SystemExit(main())
