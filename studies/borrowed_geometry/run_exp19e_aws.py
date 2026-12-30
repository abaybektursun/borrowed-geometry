#!/usr/bin/env python3
"""AWS pg-lineage runner for Exp 19E — Serving Silent-Bug Audit, 5-Seed Stability & n=256 Confirmation."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from studies.borrowed_geometry.run_exp19d_aws import _ensure_deps


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="AWS runner for Exp 19E Serving Bugs, Stability & n=256 Confirm")
    p.add_argument("--out", "--out-dir", dest="out", default=os.environ.get("PG_OUTPUT_DIR", "/work/out"))
    p.add_argument("--s3-sync-prefix", default=None)
    p.add_argument("--parts", default="stability,serving,confirm")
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

    from studies.borrowed_geometry.experiments.exp19e_serving_bugs_and_stability import main as exp19e_main

    cli: list[str] = [
        "--out-dir", str(out_dir),
        "--parts", str(args.parts),
        "--device", "cpu" if args.dry else "cuda",
        "--dtype", "float32" if args.dry else "bfloat16",
    ]
    if s3_pfx:
        cli.extend(["--s3-sync-prefix", s3_pfx])
    if args.dry:
        cli.append("--dry")
    cli.extend(extra)
    print("[run_exp19e_aws] Running:", " ".join(cli), flush=True)
    return int(exp19e_main(cli))


if __name__ == "__main__":
    raise SystemExit(main())
