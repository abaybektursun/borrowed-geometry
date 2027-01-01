#!/usr/bin/env python3
"""AWS pg-lineage runner for Exp 20C-2 — Zero-Data Circuit-Preserving Layer Pruning.

Follows the exact pattern of `run_exp20b_aws.py`, targeting `g6e.xlarge` (1x L40S 48 GB VRAM,
32 GB host RAM), `--max-hours 3` (`--budget-min 180`), and S3 prefix
`results/exp20c_circuit_pruning`.

Recommended AWS launch command (from repo root, do NOT run automatically without approval):
    ./infra/aws_pg/pg run studies.borrowed_geometry.experiments.run_exp20c2_aws \\
        --type g6e.xlarge --budget-min 180 --no-weights \\
        --s3-prefix results/exp20c_circuit_pruning

Local CPU dry-run verification:
    PYTHONPATH=. ./.venv/bin/python studies/borrowed_geometry/experiments/run_exp20c2_aws.py --dry-run
"""
from __future__ import annotations

import argparse
import os
import shlex
import sys
import tempfile
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

DEFAULT_INSTANCE_TYPE: str = "g6e.xlarge"
DEFAULT_MAX_HOURS: float = 3.0
DEFAULT_S3_PREFIX: str = "results/exp20c_circuit_pruning"
DEFAULT_MODELS_STR: str = "qwen3_4b_inst,qwen3_8b,llama31_8b_inst,olmo2_7b_inst"
AWS_S3_BUCKET: str = "pg-lineage-769063704696"


def build_pg_launch_command(
    *,
    instance_type: str = DEFAULT_INSTANCE_TYPE,
    max_hours: float = DEFAULT_MAX_HOURS,
    s3_prefix: str = DEFAULT_S3_PREFIX,
    models: str = DEFAULT_MODELS_STR,
) -> list[str]:
    """Return the exact `./infra/aws_pg/pg run` launch command for Exp 20C-2."""
    budget_min = max(1, int(round(float(max_hours) * 60.0)))
    # Leading space in --args prevents argparse from interpreting `--models` as a pg flag
    job_args = f" --models {models} --max-hours {max_hours:g}"
    return [
        "./infra/aws_pg/pg",
        "run",
        "studies.borrowed_geometry.experiments.run_exp20c2_aws",
        "--type",
        str(instance_type),
        "--budget-min",
        str(budget_min),
        "--no-weights",
        "--s3-prefix",
        str(s3_prefix).strip("/"),
        "--args",
        job_args,
    ]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="AWS runner for Exp 20C-2 Zero-Data Circuit-Preserving Layer Pruning"
    )
    p.add_argument("--out", "--out-dir", dest="out", default=None)
    p.add_argument("--s3-sync-prefix", default=None)
    p.add_argument("--models", default=DEFAULT_MODELS_STR)
    p.add_argument("--n-gsm", type=int, default=128)
    p.add_argument("--n-arc", type=int, default=128)
    p.add_argument("--n-pk", type=int, default=32)
    p.add_argument("--n-mk-pk", type=int, default=32)
    p.add_argument("--instance-type", default=DEFAULT_INSTANCE_TYPE)
    p.add_argument("--max-hours", type=float, default=DEFAULT_MAX_HOURS)
    p.add_argument("--budget-min", default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--print-launch-cmd", action="store_true")
    p.add_argument("--dry", "--dry-run", dest="dry", action="store_true")
    args, extra = p.parse_known_args(argv)

    if args.print_launch_cmd:
        cmd = build_pg_launch_command(
            instance_type=str(args.instance_type),
            max_hours=float(args.max_hours),
            s3_prefix=str(args.s3_sync_prefix or DEFAULT_S3_PREFIX),
            models=str(args.models),
        )
        print(shlex.join(cmd), flush=True)
        return 0

    if not args.dry:
        from studies.borrowed_geometry.run_exp19d_aws import _ensure_deps

        _ensure_deps()

    if args.out is not None:
        out_dir = Path(args.out).resolve()
    elif args.dry:
        out_dir = Path(tempfile.mkdtemp(prefix="exp20c2_dry_")).resolve()
    else:
        out_dir = Path(os.environ.get("PG_OUTPUT_DIR", "/work/out")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    s3_pfx = args.s3_sync_prefix
    if not s3_pfx and not args.dry:
        bucket = os.environ.get("PG_S3_BUCKET", AWS_S3_BUCKET)
        pref = os.environ.get("PG_S3_PREFIX", DEFAULT_S3_PREFIX).strip("/")
        if pref:
            s3_pfx = f"s3://{bucket}/{pref}/live"
    elif s3_pfx and not s3_pfx.startswith("s3://"):
        s3_pfx = f"s3://{AWS_S3_BUCKET}/{s3_pfx.lstrip('/')}"

    from studies.borrowed_geometry.experiments.exp20c_circuit_pruning import main as exp20c_main

    cli: list[str] = [
        "--out-dir", str(out_dir),
        "--models", str(args.models),
        "--n-gsm", str(args.n_gsm),
        "--n-arc", str(args.n_arc),
        "--n-pk", str(args.n_pk),
        "--n-mk-pk", str(args.n_mk_pk),
        "--device", "cpu" if args.dry else "cuda",
        "--dtype", "float32" if args.dry else "bfloat16",
    ]
    if args.resume:
        cli.append("--resume")
    if s3_pfx and not args.dry:
        cli.extend(["--s3-sync-prefix", s3_pfx])
    if args.dry:
        cli.append("--dry")
    cli.extend(extra)

    print(
        f"[run_exp20c2_aws] target={args.instance_type} max_hours={args.max_hours:g} "
        f"s3={s3_pfx or 'disabled(dry)'} | Running: {' '.join(cli)}",
        flush=True,
    )
    return int(exp20c_main(cli))


if __name__ == "__main__":
    raise SystemExit(main())
