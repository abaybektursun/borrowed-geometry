#!/usr/bin/env python3
"""AWS pg-lineage orchestrator for Exp 20F — SOTA & Confound-Closure Kill-Tests (Stages A–E).

Modeled directly on `run_exp20e_aws.py` for single-command sharded execution on `g6e.xlarge`
(1x NVIDIA L40S 48 GB VRAM, native `bfloat16`, 250 GB NVMe root volume, `HF_HUB_DISABLE_XET=1`):

  Stage A — Full-Calibration `SLEB` (`sleb_full_train`, Song et al. ICML '24) on `WT2-train`
  Stage B — Depth-Matched Random Masks (`depth_matched_rand_s{0,1,2}`) + `uniform_rand_s0`
  Stage C — `ReplaceMe` (NeurIPS '25) & `Su et al.` Training-Free Closed-Form Linear Replacement
  Stage D — `GDPruner` (NeurIPS '26) Zero-External-Data Self-Generated Rollout Tail-Drift
  Stage E — `LongPPL` (ICLR '25) Half-1 / Half-2 Diagnostic Head-to-Head

Recommended 4-Shard Parallel Launch Plan (<45 min wall clock):
  Shard 1 (`A` on `qwen25_3b_inst,olmo2_7b_inst`): `--stages A --models qwen25_3b_inst,olmo2_7b_inst --sleb-n-chunks 128`
  Shard 2 (`A` on `llama31_8b_inst,qwen3_8b`):     `--stages A --models llama31_8b_inst,qwen3_8b --sleb-n-chunks 128`
  Shard 3 (`B,C,D` on all 4 archs, or split 2+2):  `--stages B,C,D --models qwen25_3b_inst,olmo2_7b_inst` & `llama31_8b_inst,qwen3_8b`
  Shard 4 (`E` LongPPL across 5 Half-1/Half-2 archs): `--stages E --stage-e-models olmo2_7b_inst,qwen3_4b_inst,smollm3_3b,llama31_8b_inst,qwen3_8b`

Local CPU dry-run verification:
    PYTHONPATH=. ./.venv/bin/python studies/borrowed_geometry/experiments/run_exp20f_aws.py --dry-run
"""
from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

DEFAULT_INSTANCE_TYPE: str = "g6e.xlarge"
DEFAULT_DISK_GB: int = 250
DEFAULT_MAX_HOURS: float = 2.0
AWS_S3_BUCKET: str = "pg-lineage-769063704696"
DEFAULT_S3_PREFIX: str = "results/exp20f_sota_closure"
EXP20C_S3_URI: str = f"s3://{AWS_S3_BUCKET}/results/exp20c_circuit_pruning/live"

DEFAULT_MODELS_STR: str = "qwen25_3b_inst,olmo2_7b_inst,llama31_8b_inst,qwen3_8b"
DEFAULT_STAGE_E_MODELS_STR: str = "olmo2_7b_inst,qwen3_4b_inst,smollm3_3b,llama31_8b_inst,qwen3_8b"
DEFAULT_STAGES_STR: str = "A,B,C,D,E"

EXTRA_PIP_PACKAGES: tuple[str, ...] = (
    "compressed-tensors>=0.15.0",
    "auto-round>=0.5",
)


def _ensure_deps(*, need_quant_backends: bool) -> None:
    """Ensure base HF/bnb/accelerate deps (and optional quantized backends for Stage E)."""
    from studies.borrowed_geometry.run_exp19d_aws import _ensure_deps as _ensure_base_deps

    _ensure_base_deps()
    if need_quant_backends:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", *EXTRA_PIP_PACKAGES],
            check=True,
        )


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


def build_pg_launch_command(
    *,
    instance_type: str = DEFAULT_INSTANCE_TYPE,
    disk_gb: int = DEFAULT_DISK_GB,
    max_hours: float = DEFAULT_MAX_HOURS,
    s3_prefix: str = DEFAULT_S3_PREFIX,
    models: str = DEFAULT_MODELS_STR,
    stages: str = DEFAULT_STAGES_STR,
    sleb_n_chunks: int = 128,
    sleb_seq_len: int = 2048,
    sleb_batch_size: int = 4,
    heal_mix: str = "wt2",
) -> list[str]:
    budget_min = max(30, int(round(float(max_hours) * 60.0)))
    job_args = (
        f" --stages {stages} --models {models}"
        f" --sleb-n-chunks {int(sleb_n_chunks)} --sleb-seq-len {int(sleb_seq_len)}"
        f" --sleb-batch-size {int(sleb_batch_size)} --heal-mix {heal_mix}"
        f" --max-hours {max_hours:g} --resume"
    )
    return [
        "./infra/aws_pg/pg",
        "run",
        "studies.borrowed_geometry.experiments.run_exp20f_aws",
        "--type",
        str(instance_type),
        "--root-gb",
        str(int(disk_gb)),
        "--budget-min",
        str(budget_min),
        "--no-weights",
        "--s3-prefix",
        str(s3_prefix).strip("/"),
        "--args",
        job_args,
    ]


def main(argv: list[str] | None = None) -> int:
    # Disable hf_xet chunk-cache accumulation so ~/.cache/huggingface/xet never fills root volume
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

    p = argparse.ArgumentParser(
        description="AWS L40S orchestrator for Exp 20F — SOTA & Confound-Closure Kill-Tests (Stages A–E)"
    )
    p.add_argument("--out", "--out-dir", dest="out", default=None)
    p.add_argument("--s3-sync-prefix", default=None)
    p.add_argument("--s3-prefix", default=DEFAULT_S3_PREFIX)
    p.add_argument("--stages", default=DEFAULT_STAGES_STR)
    p.add_argument("--models", default=DEFAULT_MODELS_STR)
    p.add_argument("--stage-e-models", default=DEFAULT_STAGE_E_MODELS_STR)
    p.add_argument("--stage-e-collections", default=None)
    p.add_argument("--sleb-n-chunks", type=int, default=128)
    p.add_argument("--sleb-seq-len", type=int, default=2048)
    p.add_argument("--sleb-batch-size", type=int, default=4)
    p.add_argument("--heal-mix", default="wt2")
    p.add_argument("--heal-steps", type=int, default=200)
    p.add_argument("--n-gsm", type=int, default=128)
    p.add_argument("--n-arc", type=int, default=128)
    p.add_argument("--n-pk", type=int, default=32)
    p.add_argument("--n-mk-pk", type=int, default=32)
    p.add_argument(
        "--prune-hf-cache",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    p.add_argument("--instance-type", default=DEFAULT_INSTANCE_TYPE)
    p.add_argument("--disk-gb", type=int, default=DEFAULT_DISK_GB)
    p.add_argument("--max-hours", type=float, default=DEFAULT_MAX_HOURS)
    p.add_argument("--budget-min", default=None)
    p.add_argument("--resume", action="store_true", default=True)
    p.add_argument("--no-resume", dest="resume", action="store_false")
    p.add_argument("--print-launch-cmd", action="store_true")
    p.add_argument("--dry", "--dry-run", dest="dry", action="store_true")
    args, extra = p.parse_known_args(argv)

    if args.print_launch_cmd:
        cmd = build_pg_launch_command(
            instance_type=str(args.instance_type),
            disk_gb=int(args.disk_gb),
            max_hours=float(args.max_hours),
            s3_prefix=str(args.s3_sync_prefix or args.s3_prefix),
            models=str(args.models),
            stages=str(args.stages),
            sleb_n_chunks=int(args.sleb_n_chunks),
            sleb_seq_len=int(args.sleb_seq_len),
            sleb_batch_size=int(args.sleb_batch_size),
            heal_mix=str(args.heal_mix),
        )
        print(shlex.join(cmd), flush=True)
        return 0

    stages_upper = [s.strip().upper() for s in str(args.stages).split(",") if s.strip()]
    if not args.dry:
        _ensure_deps(need_quant_backends=("E" in stages_upper))

    if args.out is not None:
        out_dir = Path(args.out).resolve()
    elif args.dry:
        out_dir = Path(tempfile.mkdtemp(prefix="exp20f_aws_dry_")).resolve()
    else:
        out_dir = Path(os.environ.get("PG_OUTPUT_DIR", "/work/out")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    s3_pfx: str | None = args.s3_sync_prefix
    if not s3_pfx and not args.dry:
        bucket = os.environ.get("PG_S3_BUCKET", AWS_S3_BUCKET)
        pref = os.environ.get("PG_S3_PREFIX", str(args.s3_prefix)).strip("/")
        if pref:
            s3_pfx = f"s3://{bucket}/{pref}/live"
    elif s3_pfx and not s3_pfx.startswith("s3://"):
        s3_pfx = f"s3://{AWS_S3_BUCKET}/{s3_pfx.lstrip('/')}"

    from studies.borrowed_geometry.experiments.exp20f_sota_and_confound_closure import (
        main as exp20f_main,
    )
    from studies.borrowed_geometry.lib.exp17_schema import SCHEMA_VERSION, atomic_write_json
    from studies.borrowed_geometry.lib.exp17a_physics import strip_non_json, sync_dir_to_s3

    existing_dir = _fetch_existing_exp20c_dir(dry=bool(args.dry))
    dev_args = (
        ["--device", "cpu", "--dtype", "float32", "--dry-run"]
        if args.dry
        else ["--device", "cuda", "--dtype", "bfloat16", "--grad-checkpointing"]
    )
    resume_args = ["--resume"] if args.resume else []

    cli = [
        "--out-dir", str(out_dir),
        "--existing-pruning-dir", str(existing_dir),
        "--stages", str(args.stages),
        "--models", str(args.models),
        "--stage-e-models", str(args.stage_e_models),
        "--sleb-n-chunks", str(args.sleb_n_chunks),
        "--sleb-seq-len", str(args.sleb_seq_len),
        "--sleb-batch-size", str(args.sleb_batch_size),
        "--heal-mix", str(args.heal_mix),
        "--heal-steps", str(args.heal_steps),
        "--n-gsm", str(args.n_gsm),
        "--n-arc", str(args.n_arc),
        "--n-pk", str(args.n_pk),
        "--n-mk-pk", str(args.n_mk_pk),
        "--prune-hf-cache" if args.prune_hf_cache else "--no-prune-hf-cache",
        *resume_args,
        *dev_args,
        *extra,
    ]
    if args.stage_e_collections:
        cli.extend(["--stage-e-collections", str(args.stage_e_collections)])
    if s3_pfx:
        cli.extend(["--s3-sync-prefix", s3_pfx])

    t0 = time.time()
    print(f"\n[run_exp20f_aws] Launching exp20f_sota_and_confound_closure: {cli}", flush=True)
    rc = int(exp20f_main(cli))
    elapsed = round(time.time() - t0, 2)

    orch_summary = {
        "schema_version": SCHEMA_VERSION,
        "orchestrator": "run_exp20f_aws",
        "dry": bool(args.dry),
        "hf_hub_disable_xet": os.environ.get("HF_HUB_DISABLE_XET"),
        "instance_type": str(args.instance_type),
        "disk_gb": int(args.disk_gb),
        "stages": stages_upper,
        "models": str(args.models),
        "sleb_n_chunks": int(args.sleb_n_chunks),
        "sleb_seq_len": int(args.sleb_seq_len),
        "sleb_batch_size": int(args.sleb_batch_size),
        "heal_mix": str(args.heal_mix),
        "return_code": rc,
        "total_elapsed_sec": elapsed,
    }
    atomic_write_json(out_dir / "exp20f_aws_orchestrator_summary.json", strip_non_json(orch_summary))
    sync_dir_to_s3(out_dir, s3_pfx)
    print(f"[run_exp20f_aws DONE] rc={rc} elapsed={elapsed}s -> {out_dir}", flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
