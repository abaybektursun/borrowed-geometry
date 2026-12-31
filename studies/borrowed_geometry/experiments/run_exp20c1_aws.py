#!/usr/bin/env python3
"""AWS pg-lineage runner for Exp 20C-1 — Real Production HF Quantization & Pruning Zoo.

Follows the exact `run_exp20b_aws.py` pattern (invoked on EC2 by `./infra/aws_pg/pg run`
as `studies.borrowed_geometry.experiments.run_exp20c1_aws`) and also supports direct
local verification via `--dry-run` / `--dry` and `--print-launch-cmd`.

Target AWS configuration:
  - Instance: `g6e.xlarge` (48 GB L40S; fallback `g6e.2xlarge`)
  - Root EBS: 250 GB (`--disk-gb 250`) + per-checkpoint `--prune-hf-cache` (<40 GB peak disk)
  - Budget:   4 hours (`--max-hours 4` -> `--budget-min 240`)
  - S3:       `results/exp20c_production_zoo`
  - Extra pip deps (zero-compile): `compressed-tensors>=0.15.0`, `auto-round>=0.5`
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

DEFAULT_INSTANCE_TYPE = "g6e.xlarge"
DEFAULT_MAX_HOURS = 4.0
DEFAULT_DISK_GB = 250
DEFAULT_S3_BUCKET = "pg-lineage-769063704696"
DEFAULT_S3_PREFIX = "results/exp20c_production_zoo"
DEFAULT_FAMILIES: tuple[str, ...] = (
    "qwen3_4b_prod",
    "qwen3_8b_full",
    "llama31_8b_inst_full",
    "llama31_8b_base_pruned",
    "smollm3_3b_fp8",
)
DEFAULT_STABILITY_FAMILY = "qwen3_8b_full"
EXTRA_PIP_PACKAGES: tuple[str, ...] = (
    "compressed-tensors>=0.15.0",
    "auto-round>=0.5",
)


def _ensure_deps() -> None:
    """Ensure base HF/bnb deps plus zero-compile compressed-tensors & auto-round on AWS."""
    from studies.borrowed_geometry.run_exp19d_aws import _ensure_deps as _ensure_base_deps

    _ensure_base_deps()
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", *EXTRA_PIP_PACKAGES],
        check=True,
    )
    for mod in ("compressed_tensors", "auto_round"):
        try:
            __import__(mod)
        except ImportError as exc:
            raise RuntimeError(
                f"Installed {EXTRA_PIP_PACKAGES} but failed to import '{mod}': {exc}"
            ) from exc


def build_pg_launch_command(
    *,
    instance_type: str = DEFAULT_INSTANCE_TYPE,
    max_hours: float = DEFAULT_MAX_HOURS,
    disk_gb: int = DEFAULT_DISK_GB,
    s3_prefix: str = DEFAULT_S3_PREFIX,
    families: str | None = None,
    prune_hf_cache: bool = True,
    resume: bool = True,
) -> list[str]:
    """Build the exact `./infra/aws_pg/pg run` CLI command for launching Exp 20C-1 on AWS."""
    budget_min = max(30, int(round(float(max_hours) * 60.0)))
    inner_args: list[str] = []
    if families:
        inner_args.extend(["--families", str(families)])
    inner_args.append("--prune-hf-cache" if prune_hf_cache else "--no-prune-hf-cache")
    if resume:
        inner_args.append("--resume")
    inner_str = " " + " ".join(inner_args)
    return [
        "./infra/aws_pg/pg",
        "run",
        "studies.borrowed_geometry.experiments.run_exp20c1_aws",
        "--type",
        str(instance_type),
        "--root-gb",
        str(int(disk_gb)),
        "--budget-min",
        str(budget_min),
        "--no-weights",
        "--s3-prefix",
        str(s3_prefix),
        "--args",
        inner_str,
    ]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="AWS runner for Exp 20C-1 Production HF Quantization & Pruning Zoo"
    )
    p.add_argument(
        "--out",
        "--out-dir",
        dest="out",
        default=None,
        help="Output directory (defaults to $PG_OUTPUT_DIR or /work/out on AWS; temp dir on --dry-run)",
    )
    p.add_argument("--s3-sync-prefix", default=None)
    p.add_argument("--s3-prefix", default=DEFAULT_S3_PREFIX)
    p.add_argument("--families", default=",".join(DEFAULT_FAMILIES))
    p.add_argument("--n-gsm", type=int, default=128)
    p.add_argument("--n-arc", type=int, default=128)
    p.add_argument("--n-pk", type=int, default=32)
    p.add_argument("--n-mk3k", type=int, default=32)
    p.add_argument("--stability-family", default=DEFAULT_STABILITY_FAMILY)
    p.add_argument("--skip-stability", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--prune-hf-cache",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Delete each HF repo cache dir immediately after evaluation (default: True)",
    )
    p.add_argument("--instance-type", default=DEFAULT_INSTANCE_TYPE)
    p.add_argument("--max-hours", type=float, default=DEFAULT_MAX_HOURS)
    p.add_argument("--disk-gb", type=int, default=DEFAULT_DISK_GB)
    p.add_argument("--budget-min", default=None)
    p.add_argument(
        "--dry",
        "--dry-run",
        dest="dry",
        action="store_true",
        help="Run fast CPU synthetic end-to-end verification with zero network / zero S3",
    )
    p.add_argument(
        "--print-launch-cmd",
        action="store_true",
        help="Print the exact ./infra/aws_pg/pg launch command and exit 0",
    )
    args, extra = p.parse_known_args(argv)

    launch_cmd = build_pg_launch_command(
        instance_type=str(args.instance_type),
        max_hours=float(args.max_hours),
        disk_gb=int(args.disk_gb),
        s3_prefix=str(args.s3_prefix),
        families=None if args.families == ",".join(DEFAULT_FAMILIES) else str(args.families),
        prune_hf_cache=bool(args.prune_hf_cache),
        resume=True,
    )
    if args.print_launch_cmd:
        print(" ".join(shlex.quote(tok) for tok in launch_cmd))
        return 0

    if not args.dry:
        _ensure_deps()

    if args.out:
        out_dir = Path(args.out).resolve()
    elif args.dry:
        out_dir = Path(tempfile.mkdtemp(prefix="exp20c1_dry_")).resolve()
    else:
        out_dir = Path(os.environ.get("PG_OUTPUT_DIR", "/work/out")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    s3_pfx: str | None = None
    if not args.dry:
        s3_pfx = args.s3_sync_prefix
        if not s3_pfx:
            bucket = os.environ.get("PG_S3_BUCKET", DEFAULT_S3_BUCKET)
            pref = os.environ.get("PG_S3_PREFIX", str(args.s3_prefix)).strip("/")
            if pref:
                s3_pfx = f"s3://{bucket}/{pref}/live"
        elif not s3_pfx.startswith("s3://"):
            s3_pfx = f"s3://{DEFAULT_S3_BUCKET}/{s3_pfx.lstrip('/')}"

    try:
        import torch  # noqa: F401
    except ImportError:
        venv_py = _REPO_ROOT / ".venv" / "bin" / "python"
        if args.dry and venv_py.exists() and not os.environ.get("_EXP20C1_REEXEC"):
            env = dict(os.environ, _EXP20C1_REEXEC="1", PYTHONPATH=str(_REPO_ROOT))
            cmd_reexec = [str(venv_py), str(Path(__file__).resolve()), *(sys.argv[1:] if argv is None else list(argv))]
            return int(subprocess.run(cmd_reexec, env=env, check=False).returncode)
        raise

    print(
        f"[run_exp20c1_aws] Target={args.instance_type} | disk={args.disk_gb}GB | "
        f"max_hours={args.max_hours} | s3_prefix={args.s3_prefix} | "
        f"prune_hf_cache={args.prune_hf_cache} | dry={args.dry}",
        flush=True,
    )
    print(
        "[run_exp20c1_aws] Launch command:",
        " ".join(shlex.quote(tok) for tok in launch_cmd),
        flush=True,
    )

    from studies.borrowed_geometry.experiments.exp20c_production_zoo import main as exp20c_main

    cli: list[str] = [
        "--out-dir",
        str(out_dir),
        "--families",
        str(args.families),
        "--n-gsm",
        str(args.n_gsm),
        "--n-arc",
        str(args.n_arc),
        "--n-pk",
        str(args.n_pk),
        "--n-mk3k",
        str(args.n_mk3k),
        "--stability-family",
        str(args.stability_family),
        "--prune-hf-cache" if args.prune_hf_cache else "--no-prune-hf-cache",
        "--device",
        "cpu" if args.dry else "cuda",
        "--dtype",
        "float32" if args.dry else "bfloat16",
    ]
    if args.skip_stability:
        cli.append("--skip-stability")
    if args.resume:
        cli.append("--resume")
    if s3_pfx:
        cli.extend(["--s3-sync-prefix", s3_pfx])
    if args.dry:
        cli.append("--dry")
    cli.extend(extra)

    print("[run_exp20c1_aws] Running:", " ".join(cli), flush=True)
    return int(exp20c_main(cli))


if __name__ == "__main__":
    raise SystemExit(main())
