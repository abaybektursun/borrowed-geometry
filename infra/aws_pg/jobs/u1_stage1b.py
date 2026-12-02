"""AWS pg entry point for U1 Stage-1B Multi-Layer Circuit Benchmarks (`SVA` + `MIB IOI`).

Runs inside the self-terminating AWS GPU container via `./infra/aws_pg/pg run`:
  1. Ensures online HF access (`HF_HUB_OFFLINE=0`, `HF_XET_HIGH_PERFORMANCE=1`) & required deps.
  2. Gate-2.5 live-container CUDA bf16 synthetic dryrun + strict parity check (< 30s; fail loud).
  3. Full Stage-1B production run (`--resume`) across `NousResearch/Meta-Llama-3.1-8B`
     (5-layer band `[10, 12, 14, 16, 18]`) and `unsloth/gemma-2-2b` (5-layer band `[4, 6, 8, 10, 12]`)
     on `SVA` and `MIB IOI` (`n_eval=100`, `k_grid=32,128,512`, all 12 selectors × 6 variants).
  4. Strict Gate-4 parity audit (`gate4_stage1b_parity_report.json`) + markdown report
     (`stage1b_report.md`).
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
        ("scipy", "scipy"),
        ("safetensors", "safetensors"),
        ("datasets", "datasets"),
        ("huggingface_hub", "huggingface_hub"),
    ]
    missing = [pkg for mod, pkg in req if importlib.util.find_spec(mod) is None]
    if missing:
        print(f"[u1_stage1b] Installing missing packages: {missing}", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)
        importlib.invalidate_caches()
        still = [pkg for mod, pkg in req if importlib.util.find_spec(mod) is None]
        if still:
            raise RuntimeError(f"Failed to install required packages: {still}")


def _run_checked(cmd: list[str], env: dict[str, str], label: str) -> None:
    t0 = time.monotonic()
    print(f"\n[u1_stage1b] === {label} ===\nCMD: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, env=env, check=False)
    dt = time.monotonic() - t0
    print(f"[u1_stage1b] === {label} EXIT={proc.returncode} ({dt:.1f}s) ===", flush=True)
    if proc.returncode != 0:
        raise SystemExit(proc.returncode)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="AWS pg runner for U1 Stage-1B Multi-Layer Circuit Benchmarks")
    ap.add_argument("--out", required=True, help="Output directory (/work/out from run_job.sh)")
    ap.add_argument("--models", default="llama3_8b,gemma2_2b")
    ap.add_argument("--benchmarks", default="sva,mib_ioi")
    ap.add_argument("--n-eval", type=int, default=100)
    ap.add_argument("--k-grid", default="32,128,512")
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--grad-batch-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-dryrun", action="store_true")
    ap.add_argument(
        "--resume-from-s3",
        default="",
        help="Optional S3 URI of prior checkpoints/ dir to sync before --resume",
    )
    args = ap.parse_args(argv)

    _ensure_deps()

    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "0"
    env["HF_DATASETS_OFFLINE"] = "0"
    env["HF_XET_HIGH_PERFORMANCE"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "8"
    env["OMP_NUM_THREADS"] = "8"
    env["MKL_NUM_THREADS"] = "8"
    env["PYTHONUNBUFFERED"] = "1"

    out_root = pathlib.Path(args.out)
    s1b_out = out_root / "u1_stage1b"
    s1b_out.mkdir(parents=True, exist_ok=True)
    if args.resume_from_s3:
        ckpt_dst = s1b_out / "checkpoints"
        ckpt_dst.mkdir(parents=True, exist_ok=True)
        _run_checked(
            ["aws", "s3", "sync", args.resume_from_s3, str(ckpt_dst), "--region", "us-east-1"],
            env=env,
            label=f"SYNC PRIOR CHECKPOINTS ({args.resume_from_s3})",
        )

    # Hardware check
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not available inside AWS container!")
    name = torch.cuda.get_device_name(0)
    free_gb, tot_gb = [b / 1e9 for b in torch.cuda.mem_get_info(0)]
    print(f"[u1_stage1b] GPU={name} VRAM={free_gb:.1f}/{tot_gb:.1f} GB torch={torch.__version__}", flush=True)

    # Step 1: Gate-2.5 live-container CUDA bf16 synthetic dryrun + strict parity check
    if not args.skip_dryrun:
        dry_dir = pathlib.Path("/tmp/u1_stage1b_dryrun_cuda")
        _run_checked(
            [
                sys.executable, "-m", "studies.attribution_leakage.run_u1_stage1b",
                "--dryrun-synthetic",
                "--models", args.models,
                "--benchmarks", args.benchmarks,
                "--device", "cuda",
                "--dtype", "bfloat16",
                "--n-eval", "8",
                "--k-grid", "8,16",
                "--batch-size", "8",
                "--grad-batch-size", "4",
                "--out-dir", str(dry_dir),
            ],
            env=env,
            label="GATE-2.5 CUDA BF16 SYNTHETIC DRYRUN",
        )
        _run_checked(
            [
                sys.executable, "-m", "studies.attribution_leakage.run_u1_stage1b",
                "--verify-only",
                "--out-dir", str(dry_dir),
            ],
            env=env,
            label="GATE-2.5 DRYRUN PARITY AUDIT",
        )

    # Step 2: Full Stage-1B Production Run (--resume)
    _run_checked(
        [
            sys.executable, "-m", "studies.attribution_leakage.run_u1_stage1b",
            "--models", args.models,
            "--benchmarks", args.benchmarks,
            "--device", "cuda",
            "--dtype", "bfloat16",
            "--n-eval", str(args.n_eval),
            "--k-grid", args.k_grid,
            "--batch-size", str(args.batch_size),
            "--grad-batch-size", str(args.grad_batch_size),
            "--seed", str(args.seed),
            "--resume",
            "--out-dir", str(s1b_out),
        ],
        env=env,
        label=f"U1 STAGE-1B PRODUCTION ({args.models} | {args.benchmarks})",
    )

    # Step 3: Strict Gate-4 Production Parity Audit + Verify Markdown Summary
    _run_checked(
        [
            sys.executable, "-m", "studies.attribution_leakage.run_u1_stage1b",
            "--verify-only",
            "--out-dir", str(s1b_out),
        ],
        env=env,
        label="GATE-4 PRODUCTION PARITY AUDIT",
    )

    report_md = s1b_out / "stage1b_report.md"
    parity_json = s1b_out / "gate4_stage1b_parity_report.json"
    if not report_md.is_file() or report_md.stat().st_size == 0:
        raise RuntimeError(f"Expected non-empty markdown summary at {report_md}")
    if not parity_json.is_file():
        raise RuntimeError(f"Expected Gate-4 parity report at {parity_json}")

    print(f"\n[u1_stage1b] ALL STEPS COMPLETE -> {s1b_out} (report={report_md})", flush=True)


if __name__ == "__main__":
    main()
