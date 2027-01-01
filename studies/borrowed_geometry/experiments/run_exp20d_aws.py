#!/usr/bin/env python3
"""AWS pg-lineage runner for Exp 20D — Pruning Ablations (SLEB-BI, L-2 Protection) & 25% LoRA Healing.

Targets `g6e.xlarge` (1x L40S 48 GB VRAM, native bfloat16) for the 3 large 7B–8B models
(`olmo2_7b_inst,llama31_8b_inst,qwen3_8b`), completing the full 8/8 architecture matrix
alongside Colab W33 (3B cohort) and Colab W34 (`qwen3_4b_inst`, `falcon3_3b_inst` healing,
and 400-step 2x healing control).

Recommended AWS launch command (from repo root):
    ./infra/aws_pg/pg run studies.borrowed_geometry.experiments.run_exp20d_aws \\
        --type g6e.xlarge --budget-min 150 --no-weights \\
        --s3-prefix results/exp20d_aws_7b8b

Local CPU dry-run verification:
    PYTHONPATH=. ./.venv/bin/python studies/borrowed_geometry/experiments/run_exp20d_aws.py --dry-run
"""
from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

DEFAULT_INSTANCE_TYPE: str = "g6e.xlarge"
DEFAULT_MAX_HOURS: float = 2.5
DEFAULT_S3_PREFIX: str = "results/exp20d_aws_7b8b"
DEFAULT_MODELS_STR: str = "olmo2_7b_inst,llama31_8b_inst,qwen3_8b"
DEFAULT_HEAL_METHODS: str = "shortgpt_bi,wt2_kld_greedy,mchi_det_greedy,mchi_det_greedy_prot_l2"
AWS_S3_BUCKET: str = "pg-lineage-769063704696"
EXP20C_S3_URI: str = f"s3://{AWS_S3_BUCKET}/results/exp20c_circuit_pruning/live"


def build_pg_launch_command(
    *,
    instance_type: str = DEFAULT_INSTANCE_TYPE,
    max_hours: float = DEFAULT_MAX_HOURS,
    s3_prefix: str = DEFAULT_S3_PREFIX,
    models: str = DEFAULT_MODELS_STR,
) -> list[str]:
    budget_min = max(1, int(round(float(max_hours) * 60.0)))
    job_args = f" --models {models} --max-hours {max_hours:g}"
    return [
        "./infra/aws_pg/pg",
        "run",
        "studies.borrowed_geometry.experiments.run_exp20d_aws",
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


def _fetch_existing_exp20c_dir(dry: bool) -> str:
    local_repo_dir = _REPO_ROOT / "studies/borrowed_geometry/results/exp20c_circuit_pruning"
    if local_repo_dir.exists() and any(local_repo_dir.glob("ckpt_*.json")):
        return str(local_repo_dir)
    if dry:
        return str(local_repo_dir)
    cache_dir = Path("/tmp/exp20c_circuit_pruning_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(
            ["aws", "s3", "sync", EXP20C_S3_URI, str(cache_dir), "--quiet"],
            check=False,
            timeout=120,
        )
    except Exception:
        pass
    return str(cache_dir)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="AWS runner for Exp 20D Pruning Ablations & 25% Post-Pruning LoRA Healing"
    )
    p.add_argument("--out", "--out-dir", dest="out", default=None)
    p.add_argument("--s3-sync-prefix", default=None)
    p.add_argument("--models", default=DEFAULT_MODELS_STR)
    p.add_argument("--heal-models", default=None)
    p.add_argument("--heal-methods", default=DEFAULT_HEAL_METHODS)
    p.add_argument("--heal-steps", type=int, default=200)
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
        out_dir = Path(tempfile.mkdtemp(prefix="exp20d_dry_")).resolve()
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

    existing_dir = _fetch_existing_exp20c_dir(dry=bool(args.dry))
    heal_models = args.heal_models if args.heal_models is not None else args.models

    from studies.borrowed_geometry.experiments.exp20d_pruning_ablations_and_repair import (
        main as exp20d_main,
    )

    cli: list[str] = [
        "--out-dir", str(out_dir),
        "--models", str(args.models),
        "--heal-models", str(heal_models),
        "--heal-methods", str(args.heal_methods),
        "--existing-pruning-dir", str(existing_dir),
        "--heal-steps", str(args.heal_steps),
        "--heal-seq-len", "512",
        "--heal-grad-accum", "4",
        "--heal-batch-size", "1",
        "--heal-lr", "2e-4",
        "--lora-r", "16",
        "--lora-alpha", "32",
        "--grad-checkpointing",
        "--n-gsm", str(args.n_gsm),
        "--n-arc", str(args.n_arc),
        "--n-pk", str(args.n_pk),
        "--n-mk-pk", str(args.n_mk_pk),
        "--resume",
    ]
    if s3_pfx:
        cli.extend(["--s3-sync-prefix", str(s3_pfx)])
    if args.dry:
        cli.extend(["--dry-run", "--device", "cpu", "--dtype", "float32"])
    else:
        cli.extend(["--device", "cuda", "--dtype", "bfloat16"])
    cli.extend(extra)

    print(f"[run_exp20d_aws] Launching exp20d with args: {cli}", flush=True)
    return int(exp20d_main(cli))


if __name__ == "__main__":
    raise SystemExit(main())
