#!/usr/bin/env python3
"""AWS pg-lineage runner for Exp 20B — Track B Equal-Runtime SOTA Head-to-Head Tribunal."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="AWS runner for Exp 20B Track B SOTA Head-to-Head Tribunal")
    p.add_argument("--out", "--out-dir", dest="out", default=os.environ.get("PG_OUTPUT_DIR", "/work/out"))
    p.add_argument("--s3-sync-prefix", default=None)
    p.add_argument("--models", default="qwen3_4b_inst,olmo2_7b_inst,smollm3_3b")
    p.add_argument("--regimes", default=None)
    p.add_argument("--n-gsm", type=int, default=128)
    p.add_argument("--n-arc", type=int, default=128)
    p.add_argument("--n-pk", type=int, default=32)
    p.add_argument("--fast-zoo", action="store_true")
    p.add_argument("--skip-stability", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--budget-min", default=None)
    p.add_argument("--dry", action="store_true")
    args, extra = p.parse_known_args(argv)

    if not args.dry:
        from studies.borrowed_geometry.run_exp19d_aws import _ensure_deps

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

    from studies.borrowed_geometry.experiments.exp20b_track_b_sota_head_to_head import main as exp20b_main

    cli: list[str] = [
        "--out-dir", str(out_dir),
        "--models", str(args.models),
        "--n-gsm", str(args.n_gsm),
        "--n-arc", str(args.n_arc),
        "--n-pk", str(args.n_pk),
        "--device", "cpu" if args.dry else "cuda",
        "--dtype", "float32" if args.dry else "bfloat16",
    ]
    if args.regimes:
        cli.extend(["--regimes", str(args.regimes)])
    if args.fast_zoo:
        cli.append("--fast-zoo")
    if args.skip_stability:
        cli.append("--skip-stability")
    if args.resume:
        cli.append("--resume")
    if s3_pfx:
        cli.extend(["--s3-sync-prefix", s3_pfx])
    if args.dry:
        cli.append("--dry")
    cli.extend(extra)
    print("[run_exp20b_aws] Running:", " ".join(cli), flush=True)
    return int(exp20b_main(cli))


if __name__ == "__main__":
    raise SystemExit(main())
