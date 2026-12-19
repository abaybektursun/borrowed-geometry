"""AWS pg entry point for Borrowed Geometry Experiment 1 (Suites 1A, 1B, 1C).

Runs inside the self-terminating AWS L40S container via `./infra/aws_pg/pg run`:
  1. Ensures online HF access (`HF_HUB_OFFLINE=0`, `HF_XET_HIGH_PERFORMANCE=1`),
     CUDA allocator config (`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`), and required deps.
  2. Gate-2.5 live CUDA bf16 synthetic dryrun (< 30s; fail loud).
  3. Production Experiment 1 (`NousResearch/Meta-Llama-3.1-8B`, Suites 1A/1B/1C, 24 arms)
     writing atomically into `<out>/exp1_llama31_8b` so `run_job.sh` syncs every arm to S3.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import os
import pathlib
import subprocess
import sys
import time


def _ensure_deps() -> None:
    req = [
        ("safetensors", "safetensors"),
        ("huggingface_hub", "huggingface_hub"),
        ("accelerate", "accelerate"),
    ]
    missing = [pkg for mod, pkg in req if importlib.util.find_spec(mod) is None]
    if missing:
        print(f"[borrowed_geometry_exp1] Installing missing packages: {missing}", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)
        importlib.invalidate_caches()
        still = [pkg for mod, pkg in req if importlib.util.find_spec(mod) is None]
        if still:
            raise RuntimeError(f"Failed to install required packages: {still}")


def _run_checked(cmd: list[str], env: dict[str, str], label: str) -> None:
    t0 = time.monotonic()
    print(f"\n[borrowed_geometry_exp1] === {label} ===\nCMD: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, env=env, check=False)
    dt = time.monotonic() - t0
    print(f"[borrowed_geometry_exp1] === {label} EXIT={proc.returncode} ({dt:.1f}s) ===", flush=True)
    if proc.returncode != 0:
        raise SystemExit(proc.returncode)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="AWS pg runner for Borrowed Geometry Experiment 1")
    ap.add_argument("--out", required=True, help="Output directory (/work/out from run_job.sh)")
    ap.add_argument("--model-id", default="NousResearch/Meta-Llama-3.1-8B")
    ap.add_argument("--out-subdir", default="exp1_llama31_8b")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--steps-1a", type=int, default=10000)
    ap.add_argument("--steps-1b", type=int, default=15000)
    ap.add_argument("--steps-1c", type=int, default=4000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--suites", default="1a,1b,1c")
    ap.add_argument("--skip-dryrun", action="store_true")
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

    import torch
    import transformers

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not available inside AWS container!")
    name = torch.cuda.get_device_name(0)
    free_gb, tot_gb = [b / 1e9 for b in torch.cuda.mem_get_info(0)]
    print(
        f"[borrowed_geometry_exp1] GPU={name} VRAM={free_gb:.1f}/{tot_gb:.1f} GB "
        f"torch={torch.__version__} transformers={transformers.__version__}",
        flush=True,
    )

    # Stage 1: Gate-2.5 live CUDA bf16 synthetic dryrun
    if not args.skip_dryrun:
        dry_dir = pathlib.Path("/tmp/bg_exp1_dryrun")
        _run_checked(
            [
                sys.executable,
                "studies/borrowed_geometry/run_exp1.py",
                "--dryrun-synthetic",
                "--device", "cuda",
                "--dtype", args.dtype,
                "--out-dir", str(dry_dir),
            ],
            env=env,
            label="GATE-2.5 CUDA BF16 SYNTHETIC DRYRUN",
        )

    # Stage 2: Full Experiment 1
    _run_checked(
        [
            sys.executable,
            "studies/borrowed_geometry/run_exp1.py",
            "--model-id", args.model_id,
            "--out-dir", str(exp_out),
            "--seed", str(args.seed),
            "--device", "cuda",
            "--dtype", args.dtype,
            "--steps-1a", str(args.steps_1a),
            "--steps-1b", str(args.steps_1b),
            "--steps-1c", str(args.steps_1c),
            "--batch-size", str(args.batch_size),
            "--suites", args.suites,
            "--resume",
        ],
        env=env,
        label=f"EXP1 PRODUCTION ({args.model_id} suites={args.suites})",
    )

    print(f"\n[borrowed_geometry_exp1] ALL STAGES COMPLETE -> {exp_out}", flush=True)


if __name__ == "__main__":
    main()
