"""AWS pg entry point for Borrowed Geometry Experiment 3 (3 phases + Exp 2 S3 reuse + per-phase S3 sync).

Runs inside the self-terminating AWS L40S container via `./infra/aws_pg/pg run`:
  1. Ensures online HF access, CUDA allocator config, and required deps (including datasets & scikit-learn).
  2. Pulls Exp 2 `ckpts/` and `probes/` from S3 into `<out>/exp2_ref/` so Phase 1 & Phase 3 reuse them cleanly.
  3. Gate-2.5 live CUDA bf16 synthetic dryrun across all 3 phases (< 30s; fail loud).
  4. Runs each requested phase sequentially (`qwen_3a`, `mistral_3b`, `llama_3c`) with `--resume`
     and `--exp2-dir <out>/exp2_ref`, syncing `<out>/<out_subdir>` to S3 immediately after EACH phase.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import os
import pathlib
import shutil
import subprocess
import sys
import time

S3_BUCKET = "pg-lineage-769063704696"
S3_REGION = "us-east-1"
DEFAULT_EXP2_S3_URI = "s3://pg-lineage-769063704696/results/borrowed_geometry/exp2_full/out/exp2_full"


def _ensure_deps() -> None:
    req = [
        ("safetensors", "safetensors"),
        ("huggingface_hub", "huggingface_hub"),
        ("accelerate", "accelerate"),
        ("datasets", "datasets"),
        ("sklearn", "scikit-learn"),
    ]
    missing = [pkg for mod, pkg in req if importlib.util.find_spec(mod) is None]
    if missing:
        print(f"[borrowed_geometry_exp3] Installing missing packages: {missing}", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)
        importlib.invalidate_caches()
        still = [pkg for mod, pkg in req if importlib.util.find_spec(mod) is None]
        if still:
            raise RuntimeError(f"Failed to install required packages: {still}")


def _run_checked(cmd: list[str], env: dict[str, str], label: str) -> None:
    t0 = time.monotonic()
    print(f"\n[borrowed_geometry_exp3] === {label} ===\nCMD: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, env=env, check=False)
    dt = time.monotonic() - t0
    print(f"[borrowed_geometry_exp3] === {label} EXIT={proc.returncode} ({dt:.1f}s) ===", flush=True)
    if proc.returncode != 0:
        raise SystemExit(proc.returncode)


def _pull_exp2_artifacts(exp2_s3_uri: str, exp2_ref_dir: pathlib.Path, env: dict[str, str]) -> None:
    base_uri = exp2_s3_uri.rstrip("/")
    for sub in ("ckpts", "probes"):
        src = f"{base_uri}/{sub}/"
        dst = exp2_ref_dir / sub
        dst.mkdir(parents=True, exist_ok=True)
        t0 = time.monotonic()
        print(f"[borrowed_geometry_exp3] Pulling Exp 2 {sub}: {src} -> {dst} ...", flush=True)
        proc = subprocess.run(
            ["aws", "s3", "sync", src, str(dst), "--region", S3_REGION],
            env=env,
            check=False,
        )
        dt = time.monotonic() - t0
        if proc.returncode != 0:
            print(
                f"[borrowed_geometry_exp3] WARNING: S3 pull of {src} exited {proc.returncode} ({dt:.1f}s); "
                "run_exp3 will fall back to local generation/training if missing.",
                flush=True,
            )
        else:
            files = sorted(p.name for p in dst.iterdir())
            print(f"[borrowed_geometry_exp3] Pulled {len(files)} files into {dst} ({dt:.1f}s): {files}", flush=True)


def _sync_to_s3(exp_out: pathlib.Path, out_subdir: str, env: dict[str, str], phase: str) -> None:
    s3_prefix = env.get("PG_S3_PREFIX", "").strip("/")
    if not s3_prefix:
        print(f"[borrowed_geometry_exp3] PG_S3_PREFIX unset; skipping explicit S3 sync after {phase}", flush=True)
        return
    dst = f"s3://{S3_BUCKET}/{s3_prefix}/out/{out_subdir}/"
    t0 = time.monotonic()
    print(f"[borrowed_geometry_exp3] Syncing {exp_out} -> {dst} after phase={phase} ...", flush=True)
    proc = subprocess.run(
        ["aws", "s3", "sync", str(exp_out), dst, "--region", S3_REGION],
        env=env,
        check=False,
    )
    dt = time.monotonic() - t0
    if proc.returncode != 0:
        print(f"[borrowed_geometry_exp3] WARNING: S3 sync after {phase} exited {proc.returncode} ({dt:.1f}s)", flush=True)
    else:
        print(f"[borrowed_geometry_exp3] S3 sync after {phase} complete ({dt:.1f}s)", flush=True)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="AWS pg runner for Borrowed Geometry Experiment 3")
    ap.add_argument("--out", required=True, help="Output directory (/work/out from run_job.sh)")
    ap.add_argument("--out-subdir", default="exp3_full")
    ap.add_argument("--exp2-s3-uri", default=DEFAULT_EXP2_S3_URI)
    ap.add_argument("--qwen-model-id", default="Qwen/Qwen2.5-7B")
    ap.add_argument("--mistral-model-id", default="mistralai/Mistral-7B-v0.1")
    ap.add_argument("--llama-model-id", default="NousResearch/Meta-Llama-3.1-8B")
    ap.add_argument("--phases", default="qwen_3a,mistral_3b,llama_3c")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--skip-dryrun", action="store_true")
    ap.add_argument("--skip-exp2-pull", action="store_true")
    args = ap.parse_args(argv)

    _ensure_deps()

    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "0"
    env["HF_DATASETS_OFFLINE"] = "0"
    env["HF_XET_HIGH_PERFORMANCE"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "8"
    env["OMP_NUM_THREADS"] = "8"
    env["MKL_NUM_THREADS"] = "8"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONPATH"] = "."

    out_root = pathlib.Path(args.out)
    exp_out = out_root / args.out_subdir
    exp_out.mkdir(parents=True, exist_ok=True)
    exp2_ref = out_root.parent / "exp2_ref"

    import torch
    import transformers

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not available inside AWS container!")
    name = torch.cuda.get_device_name(0)
    free_gb, tot_gb = [b / 1e9 for b in torch.cuda.mem_get_info(0)]
    print(
        f"[borrowed_geometry_exp3] GPU={name} VRAM={free_gb:.1f}/{tot_gb:.1f} GB "
        f"torch={torch.__version__} transformers={transformers.__version__}",
        flush=True,
    )

    # Stage 0: Pull Exp 2 checkpoints & probes from S3 into <out>/exp2_ref/
    if not args.skip_exp2_pull:
        _pull_exp2_artifacts(args.exp2_s3_uri, exp2_ref, env)

    # Stage 1: Gate-2.5 live CUDA bf16 synthetic dryrun (all 3 phases)
    if not args.skip_dryrun:
        dry_dir = pathlib.Path("/tmp/bg_exp3_dryrun")
        if dry_dir.exists():
            shutil.rmtree(dry_dir)
        _run_checked(
            [
                sys.executable,
                "studies/borrowed_geometry/run_exp3.py",
                "--dryrun-synthetic",
                "--device", "cuda",
                "--dtype", args.dtype,
                "--out-dir", str(dry_dir),
            ],
            env=env,
            label="GATE-2.5 CUDA BF16 SYNTHETIC DRYRUN",
        )
        shutil.rmtree(dry_dir, ignore_errors=True)

    # Stage 2: Run each phase sequentially with --resume and durable S3 sync after each phase
    phases = [p.strip().lower() for p in args.phases.split(",") if p.strip()]
    for phase in phases:
        cmd = [
            sys.executable,
            "studies/borrowed_geometry/run_exp3.py",
            "--phases", phase,
            "--qwen-model-id", args.qwen_model_id,
            "--mistral-model-id", args.mistral_model_id,
            "--llama-model-id", args.llama_model_id,
            "--out-dir", str(exp_out),
            "--device", "cuda",
            "--dtype", args.dtype,
            "--batch-size", str(args.batch_size),
            "--resume",
        ]
        if exp2_ref.exists():
            cmd.extend(["--exp2-dir", str(exp2_ref)])
        _run_checked(cmd, env=env, label=f"EXP3 PRODUCTION PHASE={phase}")
        _sync_to_s3(exp_out, args.out_subdir, env, phase=phase)

    print(f"\n[borrowed_geometry_exp3] ALL PHASES COMPLETE -> {exp_out}", flush=True)


if __name__ == "__main__":
    main()
