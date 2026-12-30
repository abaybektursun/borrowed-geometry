#!/usr/bin/env python3
"""AWS pg-lineage runner for Exp 19A — Day-1 Pre-Registered Kill-Switch KS-1."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(os.environ.get("PG_OUTPUT_DIR", str(ROOT / "studies/borrowed_geometry/results/exp19_ks1")))
S3_BUCKET = os.environ.get("PG_S3_BUCKET", "pg-lineage-769063704696")
S3_PREFIX = os.environ.get("PG_S3_PREFIX", "").strip("/")
LIVE_SYNC = f"s3://{S3_BUCKET}/{S3_PREFIX}/live" if S3_PREFIX else None


def _ensure_hf_token() -> None:
    if os.environ.get("HF_TOKEN"):
        return
    try:
        import boto3
        ssm = boto3.client("ssm", region_name=os.environ.get("AWS_DEFAULT_REGION", "us-east-1"))
        val = ssm.get_parameter(Name="/pg-lineage/hf-token", WithDecryption=True)["Parameter"]["Value"]
        if val:
            os.environ["HF_TOKEN"] = val
            os.environ["HUGGING_FACE_HUB_TOKEN"] = val
            print("[run_exp19a_aws] Loaded HF_TOKEN from SSM.", flush=True)
    except Exception as e:
        print(f"[run_exp19a_aws] Warning: could not load HF_TOKEN from SSM: {e}", flush=True)


def _ensure_deps() -> None:
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "--upgrade", "transformers>=5.27", "scipy", "safetensors"],
        check=True,
    )


def main() -> None:
    import argparse

    _ensure_hf_token()
    _ensure_deps()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ap = argparse.ArgumentParser(description="AWS runner for Exp 19A KS-1")
    ap.add_argument("--parts", default=os.environ.get("EXP19A_PARTS", "a,b"))
    ap.add_argument("--seeds", default=os.environ.get("EXP19A_SEEDS", "42,101,202"))
    ap.add_argument("--models", default=os.environ.get("EXP19A_MODELS", "llama31_8b_inst,qwen25_7b_inst,gemma2_9b_it"))
    ap.add_argument("--train-steps", default=os.environ.get("EXP19A_STEPS", "3000"))
    ap.add_argument("--batch-size", default=os.environ.get("EXP19A_BS", "64"))
    ap.add_argument("--m-draws", default=os.environ.get("EXP19A_M_DRAWS", "10"))
    ap.add_argument("--budget-min", default=None)  # ignored; passed by pg run
    args, extra = ap.parse_known_args()

    cmd = [
        sys.executable,
        str(ROOT / "studies/borrowed_geometry/experiments/exp19a_ks1_anticopy_and_7b_census.py"),
        "--out-dir", str(OUT_DIR),
        "--parts", args.parts,
        "--seeds", args.seeds,
        "--models", args.models,
        "--train-steps", str(args.train_steps),
        "--batch-size", str(args.batch_size),
        "--m-draws", str(args.m_draws),
        "--device", "cuda",
        "--dtype", "bfloat16",
    ] + extra
    if LIVE_SYNC:
        cmd += ["--s3-sync-prefix", LIVE_SYNC]
    print("[run_exp19a_aws] Executing:", " ".join(cmd), flush=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT)
    subprocess.run(cmd, check=True, env=env)


if __name__ == "__main__":
    main()
