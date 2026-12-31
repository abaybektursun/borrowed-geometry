#!/usr/bin/env python3
"""AWS pg-lineage orchestrator for Exp 20E — Cold-Metal Audit Closure Suite.

Modeled directly on `run_exp20d_aws.py` & `run_exp20c1_aws.py` for single-command launch on
`g6e.xlarge` (1x NVIDIA L40S 48 GB VRAM, native `bfloat16`, 250 GB NVMe root volume):

  Stage 1 — Cold-Metal Signed Wu `B4` (`arXiv:2608.06564`) Rescore (`exp20e_rescore_signed_wu_b4.py`):
    Rescores all 263 saved zero-repair / quantized / pruned checkpoints across `Exp 20B` (82),
    `Exp 20C-1` (45, incl. 22 real HF quantized/pruned repos), `Exp 20C-2` (104), and
    `Exp 20D Part A` (32) via 240 deduplicated WT2-only passes (~12–14 min on L40S).

  Stage 2A — Exp 20D Part A Zero-Repair Baselines across ALL 8/8 Architectures (48 ckpts, ~18–20 min):
    `--models qwen25_3b_inst,llama32_3b_inst,falcon3_3b_inst,smollm3_3b,qwen3_4b_inst,olmo2_7b_inst,llama31_8b_inst,qwen3_8b`
    `--part-a-methods sleb_ppl_greedy,reverse_last_k,reverse_penult_k` (`15%` & `25%`).

  Stage 2B — Exp 20D Part B 25% 200-Step WT2 LoRA Healing across ALL 8/8 Architectures (16 ckpts, ~38–42 min):
    `--heal-mode lora --heal-methods sleb_ppl_greedy,reverse_last_k` across all 8/8 architectures
    (reusing Stage 2A selections & pre-healing `25%` evaluations via `--resume`).

  Stage 2C — Exp 20D Part B Lu et al. Partial-FT Control (`--heal-mode lu_partial_last3`, 6 ckpts, ~11–13 min):
    `--heal-models llama31_8b_inst,qwen25_3b_inst --heal-methods reverse_last_k,sleb_ppl_greedy,mchi_det_greedy`
    (`lr=1e-5`, 200 steps WT2 `train`, untied `lm_head` safeguard, `0.0` restore drift).

Recommended AWS launch command (from repo root):
    ./infra/aws_pg/pg run studies.borrowed_geometry.experiments.run_exp20e_aws \\
        --type g6e.xlarge --root-gb 250 --budget-min 150 --no-weights \\
        --s3-prefix results/exp20e_audit_closure

Local CPU dry-run verification:
    PYTHONPATH=. ./.venv/bin/python studies/borrowed_geometry/experiments/run_exp20e_aws.py --dry-run
"""
from __future__ import annotations

import argparse
import os
import shlex
import shutil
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
DEFAULT_MAX_HOURS: float = 2.5
AWS_S3_BUCKET: str = "pg-lineage-769063704696"
DEFAULT_S3_PREFIX: str = "results/exp20e_audit_closure"
EXP20C_S3_URI: str = f"s3://{AWS_S3_BUCKET}/results/exp20c_circuit_pruning/live"

ALL_8_ARCHITECTURES: tuple[str, ...] = (
    "qwen25_3b_inst",
    "llama32_3b_inst",
    "falcon3_3b_inst",
    "smollm3_3b",
    "qwen3_4b_inst",
    "olmo2_7b_inst",
    "llama31_8b_inst",
    "qwen3_8b",
)
DEFAULT_ALL8_MODELS_STR: str = ",".join(ALL_8_ARCHITECTURES)
DEFAULT_PART_A_NEW_METHODS: str = "sleb_ppl_greedy,reverse_last_k,reverse_penult_k"
DEFAULT_LORA_HEAL_METHODS: str = "sleb_ppl_greedy,reverse_last_k"
DEFAULT_PARTIAL_FT_MODELS_STR: str = "llama31_8b_inst,qwen25_3b_inst"
DEFAULT_PARTIAL_FT_METHODS: str = "reverse_last_k,sleb_ppl_greedy,mchi_det_greedy"

EXTRA_PIP_PACKAGES: tuple[str, ...] = (
    "compressed-tensors>=0.15.0",
    "auto-round>=0.5",
)


def _ensure_deps() -> None:
    """Ensure base HF/bnb/accelerate deps plus zero-compile compressed-tensors & auto-round on AWS."""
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
    models: str = DEFAULT_ALL8_MODELS_STR,
) -> list[str]:
    budget_min = max(30, int(round(float(max_hours) * 60.0)))
    job_args = f" --models {models} --max-hours {max_hours:g} --resume"
    return [
        "./infra/aws_pg/pg",
        "run",
        "studies.borrowed_geometry.experiments.run_exp20e_aws",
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
    p = argparse.ArgumentParser(
        description="AWS L40S orchestrator for Exp 20E Signed Wu B4 Rescore + Exp 20D 8-Arch SLEB/Reverse/Partial-FT Closure"
    )
    p.add_argument("--out", "--out-dir", dest="out", default=None)
    p.add_argument("--s3-sync-prefix", default=None)
    p.add_argument("--s3-prefix", default=DEFAULT_S3_PREFIX)
    p.add_argument("--models", default=DEFAULT_ALL8_MODELS_STR)
    p.add_argument("--part-a-methods", default=DEFAULT_PART_A_NEW_METHODS)
    p.add_argument("--lora-heal-models", default=None)
    p.add_argument("--lora-heal-methods", default=DEFAULT_LORA_HEAL_METHODS)
    p.add_argument("--partial-ft-models", default=DEFAULT_PARTIAL_FT_MODELS_STR)
    p.add_argument("--partial-ft-methods", default=DEFAULT_PARTIAL_FT_METHODS)
    p.add_argument("--partial-ft-lr", type=float, default=1e-5)
    p.add_argument("--heal-steps", type=int, default=200)
    p.add_argument("--n-gsm", type=int, default=128)
    p.add_argument("--n-arc", type=int, default=128)
    p.add_argument("--n-pk", type=int, default=32)
    p.add_argument("--n-mk-pk", type=int, default=32)
    p.add_argument(
        "--prune-hf-cache",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Prune HF repo cache during Stage 1 45-checkpoint zoo rescore (default: True)",
    )
    p.add_argument("--rescore-parent-repos", default=None, help="Optional CSV of parent repos to filter Stage 1 rescore.")
    p.add_argument("--skip-rescore", action="store_true")
    p.add_argument("--skip-part-a", action="store_true")
    p.add_argument("--skip-part-b-lora", action="store_true")
    p.add_argument("--skip-part-b-partial-ft", action="store_true")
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
        )
        print(shlex.join(cmd), flush=True)
        return 0

    if not args.dry:
        _ensure_deps()

    if args.out is not None:
        out_dir = Path(args.out).resolve()
    elif args.dry:
        out_dir = Path(tempfile.mkdtemp(prefix="exp20e_aws_dry_")).resolve()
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

    from studies.borrowed_geometry.experiments.exp20d_pruning_ablations_and_repair import (
        main as exp20d_main,
    )
    from studies.borrowed_geometry.experiments.exp20e_rescore_signed_wu_b4 import (
        main as exp20e_rescore_main,
    )
    from studies.borrowed_geometry.lib.exp17_schema import SCHEMA_VERSION, atomic_write_json
    from studies.borrowed_geometry.lib.exp17a_physics import strip_non_json, sync_dir_to_s3

    dev_args = ["--device", "cpu", "--dtype", "float32", "--dry-run"] if args.dry else ["--device", "cuda", "--dtype", "bfloat16"]
    resume_args = ["--resume"] if args.resume else []

    t0_total = time.time()
    stage_records: list[dict[str, Any]] = []

    # -----------------------------------------------------------------------
    # Stage 1: Cold-Metal Signed Wu B4 Rescore across all 263 saved checkpoints
    # -----------------------------------------------------------------------
    # Disable hf_xet chunk-cache accumulation so ~/.cache/huggingface/xet never fills root volume
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

    rescore_dir = out_dir / "stage1_signed_wu_b4_rescore"
    if not args.skip_rescore:
        t_s1 = time.time()
        rescore_cli = [
            "--out-dir", str(rescore_dir),
            "--prune-hf-cache" if args.prune_hf_cache else "--no-prune-hf-cache",
            *resume_args,
            *dev_args,
        ]
        if args.rescore_parent_repos:
            rescore_cli.extend(["--parent-repos", str(args.rescore_parent_repos)])
        if s3_pfx:
            rescore_cli.extend(["--s3-sync-prefix", f"{s3_pfx.rstrip('/')}/stage1_signed_wu_b4_rescore"])
        print(f"\n[run_exp20e_aws | Stage 1] Running exp20e_rescore_signed_wu_b4: {rescore_cli}", flush=True)
        rc1 = int(exp20e_rescore_main(rescore_cli))
        if rc1 != 0:
            return rc1
        for fname in ("signed_wu_b4_ledger.json", "signed_wu_b4_summary.md"):
            src_f = rescore_dir / fname
            if src_f.exists():
                shutil.copy2(src_f, out_dir / fname)
        sync_dir_to_s3(out_dir, s3_pfx)
        stage_records.append({
            "stage": "stage1_signed_wu_b4_rescore",
            "out_dir": str(rescore_dir),
            "return_code": rc1,
            "elapsed_sec": round(time.time() - t_s1, 2),
        })

    # Shared Exp 20D directory so Stage 2B & Stage 2C reuse Stage 2A's Part A selections & 25% pre-heal ckpts!
    exp20d_dir = out_dir / "stage2_exp20d_baselines_and_healing"
    exp20d_s3 = f"{s3_pfx.rstrip('/')}/stage2_exp20d_baselines_and_healing" if s3_pfx else None
    existing_dir = _fetch_existing_exp20c_dir(dry=bool(args.dry))
    common_20d = [
        "--out-dir", str(exp20d_dir),
        "--existing-pruning-dir", str(existing_dir),
        "--n-gsm", str(args.n_gsm),
        "--n-arc", str(args.n_arc),
        "--n-pk", str(args.n_pk),
        "--n-mk-pk", str(args.n_mk_pk),
        *resume_args,
        *dev_args,
    ]
    if exp20d_s3:
        common_20d.extend(["--s3-sync-prefix", exp20d_s3])

    # -----------------------------------------------------------------------
    # Stage 2A: Exp 20D Part A (15% & 25% zero-repair) across ALL 8 architectures (48 ckpts)
    # -----------------------------------------------------------------------
    if not args.skip_part_a:
        t_s2a = time.time()
        cli_2a = [
            *common_20d,
            "--models", str(args.models),
            "--part-a-methods", str(args.part_a_methods),
            "--skip-part-b",
            *extra,
        ]
        print(f"\n[run_exp20e_aws | Stage 2A] Running Exp 20D Part A (all 8 archs): {cli_2a}", flush=True)
        rc2a = int(exp20d_main(cli_2a))
        if rc2a != 0:
            return rc2a
        stage_records.append({
            "stage": "stage2a_exp20d_part_a_all8",
            "models": str(args.models),
            "part_a_methods": str(args.part_a_methods),
            "out_dir": str(exp20d_dir),
            "return_code": rc2a,
            "elapsed_sec": round(time.time() - t_s2a, 2),
        })

    # -----------------------------------------------------------------------
    # Stage 2B: Exp 20D Part B (25% 200-step WT2 LoRA healing) across ALL 8 architectures (16 ckpts)
    # -----------------------------------------------------------------------
    if not args.skip_part_b_lora:
        t_s2b = time.time()
        lora_models = str(args.lora_heal_models) if args.lora_heal_models is not None else str(args.models)
        cli_2b = [
            *common_20d,
            "--skip-part-a",
            "--heal-mode", "lora",
            "--heal-mix", "wt2",
            "--heal-models", lora_models,
            "--heal-methods", str(args.lora_heal_methods),
            "--heal-steps", str(args.heal_steps),
            "--heal-seq-len", "512",
            "--heal-grad-accum", "4",
            "--heal-batch-size", "1",
            "--heal-lr", "2e-4",
            "--lora-r", "16",
            "--lora-alpha", "32",
            "--grad-checkpointing",
            *extra,
        ]
        print(f"\n[run_exp20e_aws | Stage 2B] Running Exp 20D Part B LoRA (all 8 archs): {cli_2b}", flush=True)
        rc2b = int(exp20d_main(cli_2b))
        if rc2b != 0:
            return rc2b
        stage_records.append({
            "stage": "stage2b_exp20d_part_b_lora_all8",
            "heal_mode": "lora",
            "heal_models": lora_models,
            "heal_methods": str(args.lora_heal_methods),
            "out_dir": str(exp20d_dir),
            "return_code": rc2b,
            "elapsed_sec": round(time.time() - t_s2b, 2),
        })

    # -----------------------------------------------------------------------
    # Stage 2C: Exp 20D Part B Lu Partial-FT Control (`--heal-mode lu_partial_last3`, 6 ckpts)
    # -----------------------------------------------------------------------
    if not args.skip_part_b_partial_ft:
        t_s2c = time.time()
        cli_2c = [
            *common_20d,
            "--skip-part-a",
            "--heal-mode", "lu_partial_last3",
            "--heal-mix", "wt2",
            "--heal-models", str(args.partial_ft_models),
            "--heal-methods", str(args.partial_ft_methods),
            "--heal-steps", str(args.heal_steps),
            "--heal-seq-len", "512",
            "--heal-grad-accum", "4",
            "--heal-batch-size", "1",
            "--partial-ft-lr", str(args.partial_ft_lr),
            "--grad-checkpointing",
            *extra,
        ]
        print(
            f"\n[run_exp20e_aws | Stage 2C] Running Exp 20D Part B Lu Partial-FT Control: {cli_2c}",
            flush=True,
        )
        rc2c = int(exp20d_main(cli_2c))
        if rc2c != 0:
            return rc2c
        stage_records.append({
            "stage": "stage2c_exp20d_part_b_lu_partial_last3",
            "heal_mode": "lu_partial_last3",
            "heal_models": str(args.partial_ft_models),
            "heal_methods": str(args.partial_ft_methods),
            "partial_ft_lr": float(args.partial_ft_lr),
            "out_dir": str(exp20d_dir),
            "return_code": rc2c,
            "elapsed_sec": round(time.time() - t_s2c, 2),
        })

    orch_summary = {
        "schema_version": SCHEMA_VERSION,
        "orchestrator": "run_exp20e_aws",
        "dry": bool(args.dry),
        "instance_type": str(args.instance_type),
        "disk_gb": int(args.disk_gb),
        "stages": stage_records,
        "total_elapsed_sec": round(time.time() - t0_total, 2),
    }
    atomic_write_json(out_dir / "exp20e_aws_orchestrator_summary.json", strip_non_json(orch_summary))
    sync_dir_to_s3(out_dir, s3_pfx)
    print(
        f"\n[run_exp20e_aws DONE] Completed {len(stage_records)} stages in {orch_summary['total_elapsed_sec']}s -> {out_dir}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
