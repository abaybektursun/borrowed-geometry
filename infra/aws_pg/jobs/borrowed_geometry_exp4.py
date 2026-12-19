"""AWS pg entry point for Borrowed Geometry Experiment 4 (Scale Law across Qwen2.5, Gemma 4, Mistral).

Runs inside the self-terminating AWS L40S container via `./infra/aws_pg/pg run`:
  1. Ensures online HF access, CUDA allocator config, and required deps
     (safetensors, huggingface_hub, accelerate, datasets, scikit-learn).
  2. Pulls Exp 3 probes (`mistral_english_probe.json`, `qwen_english_probe.json`) from S3 into
     `out_root.parent / "exp3_ref" / "probes"` (outside `/work/out` so they are never re-uploaded).
  3. Runs Gate-2.5 live CUDA bf16 `--dryrun-synthetic` across the requested `--phases` (< 30s; fail loud).
  4. Executes each requested phase sequentially with `--resume --cleanup-hf-cache` and
     `--exp3-dir <exp3_ref>`, syncing `<out>/<out_subdir>` to S3 immediately after EACH phase.

Supports parallel Box A (`4a_qwen_small,4b_qwen_7b_14b,4c_qwen_32b`) and
Box B (`4d_gemma4_12b,4e_gemma4_31b,4f_mistral_shift`) via `--phases` and `--out-subdir`.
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
DEFAULT_EXP3_PROBES_S3_URI = (
    "s3://pg-lineage-769063704696/results/borrowed_geometry/exp3_full/out/exp3_full/probes/"
)
EXP3_PROBE_FILES: tuple[str, ...] = (
    "mistral_english_probe.json",
    "qwen_english_probe.json",
)
DEFAULT_PHASES = (
    "4a_qwen_small,4b_qwen_7b_14b,4c_qwen_32b,4d_gemma4_12b,4e_gemma4_31b,4f_mistral_shift"
)


def _ensure_deps() -> None:
    import importlib.metadata
    from packaging.version import Version

    req = [
        ("safetensors", "safetensors"),
        ("huggingface_hub", "huggingface_hub"),
        ("accelerate", "accelerate"),
        ("datasets", "datasets"),
        ("sklearn", "scikit-learn"),
    ]
    missing = [pkg for mod, pkg in req if importlib.util.find_spec(mod) is None]
    if missing:
        print(f"[borrowed_geometry_exp4] Installing missing packages: {missing}", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)
        importlib.invalidate_caches()
        still = [pkg for mod, pkg in req if importlib.util.find_spec(mod) is None]
        if still:
            raise RuntimeError(f"Failed to install required packages: {still}")

    # AWS AMI ships transformers==5.9.0 which lacks gemma4_unified & per_layer_config;
    # upgrade transformers + datasets together (datasets<5 pins huggingface-hub<2.0).
    tf_ver = Version(importlib.metadata.version("transformers"))
    if tf_ver < Version("5.22.0"):
        print(
            f"[borrowed_geometry_exp4] Upgrading transformers ({tf_ver} < 5.22.0) + datasets>=5.0.0 for Gemma4Unified...",
            flush=True,
        )
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "--upgrade",
                "transformers>=5.22.0,<6",
                "datasets>=5.0.0,<6",
            ],
            check=True,
        )
        importlib.invalidate_caches()
        new_ver = Version(importlib.metadata.version("transformers"))
        print(f"[borrowed_geometry_exp4] Upgraded transformers -> {new_ver}", flush=True)


def _run_checked(cmd: list[str], env: dict[str, str], label: str) -> None:
    t0 = time.monotonic()
    print(f"\n[borrowed_geometry_exp4] === {label} ===\nCMD: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, env=env, check=False)
    dt = time.monotonic() - t0
    print(f"[borrowed_geometry_exp4] === {label} EXIT={proc.returncode} ({dt:.1f}s) ===", flush=True)
    if proc.returncode != 0:
        raise SystemExit(proc.returncode)


def _pull_exp3_probes(
    exp3_probes_s3_uri: str,
    exp3_ref_dir: pathlib.Path,
    env: dict[str, str],
) -> None:
    base_uri = exp3_probes_s3_uri.rstrip("/")
    dst_dir = exp3_ref_dir / "probes"
    dst_dir.mkdir(parents=True, exist_ok=True)
    for fname in EXP3_PROBE_FILES:
        src = f"{base_uri}/{fname}"
        dst = dst_dir / fname
        t0 = time.monotonic()
        print(f"[borrowed_geometry_exp4] Pulling Exp 3 probe: {src} -> {dst} ...", flush=True)
        proc = subprocess.run(
            ["aws", "s3", "cp", src, str(dst), "--region", S3_REGION],
            env=env,
            check=False,
        )
        dt = time.monotonic() - t0
        if proc.returncode != 0:
            print(
                f"[borrowed_geometry_exp4] WARNING: S3 pull of {src} exited {proc.returncode} ({dt:.1f}s); "
                "run_exp4 will fall back to streamed probing if missing.",
                flush=True,
            )
        else:
            sz_kb = dst.stat().st_size / 1024.0 if dst.exists() else 0.0
            print(f"[borrowed_geometry_exp4] Pulled {fname} ({sz_kb:.1f} KB, {dt:.1f}s)", flush=True)


def _sync_to_s3(exp_out: pathlib.Path, out_subdir: str, env: dict[str, str], phase: str) -> None:
    s3_prefix = env.get("PG_S3_PREFIX", "").strip("/")
    if not s3_prefix:
        print(f"[borrowed_geometry_exp4] PG_S3_PREFIX unset; skipping explicit S3 sync after {phase}", flush=True)
        return
    dst = f"s3://{S3_BUCKET}/{s3_prefix}/out/{out_subdir}/"
    t0 = time.monotonic()
    print(f"[borrowed_geometry_exp4] Syncing {exp_out} -> {dst} after phase={phase} ...", flush=True)
    proc = subprocess.run(
        ["aws", "s3", "sync", str(exp_out), dst, "--region", S3_REGION],
        env=env,
        check=False,
    )
    dt = time.monotonic() - t0
    if proc.returncode != 0:
        print(f"[borrowed_geometry_exp4] WARNING: S3 sync after {phase} exited {proc.returncode} ({dt:.1f}s)", flush=True)
    else:
        print(f"[borrowed_geometry_exp4] S3 sync after {phase} complete ({dt:.1f}s)", flush=True)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="AWS pg runner for Borrowed Geometry Experiment 4")
    ap.add_argument("--out", required=True, help="Output directory (/work/out from run_job.sh)")
    ap.add_argument("--out-subdir", default="exp4_full")
    ap.add_argument("--exp3-probes-s3-uri", default=DEFAULT_EXP3_PROBES_S3_URI)
    ap.add_argument("--phases", default=DEFAULT_PHASES)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--skip-dryrun", action="store_true")
    ap.add_argument("--skip-exp3-pull", action="store_true")
    ap.add_argument("--no-cleanup-hf-cache", action="store_true")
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
    exp3_ref = out_root.parent / "exp3_ref"

    import torch
    import transformers

    if not (hasattr(transformers, "Gemma4Config") and hasattr(transformers, "Gemma4UnifiedConfig")):
        raise RuntimeError(
            f"transformers {transformers.__version__} lacks Gemma4Config / Gemma4UnifiedConfig!"
        )
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not available inside AWS container!")
    name = torch.cuda.get_device_name(0)
    free_gb, tot_gb = [b / 1e9 for b in torch.cuda.mem_get_info(0)]
    disk_free_gb = shutil.disk_usage(out_root).free / float(1024 ** 3)
    print(
        f"[borrowed_geometry_exp4] GPU={name} VRAM={free_gb:.1f}/{tot_gb:.1f} GB "
        f"disk_free={disk_free_gb:.1f} GB torch={torch.__version__} transformers={transformers.__version__}",
        flush=True,
    )
    if disk_free_gb < 110.0:
        print(
            f"[borrowed_geometry_exp4] WARNING: disk_free={disk_free_gb:.1f} GB < 110 GB "
            "(launch with --no-weights to keep full headroom for 31B/32B models!)",
            flush=True,
        )

    phases = [p.strip().lower() for p in args.phases.split(",") if p.strip()]
    if not phases:
        raise ValueError("No phases specified in --phases")

    # Stage 0: Pull Exp 3 probes from S3 into out_root.parent / exp3_ref / probes
    if not args.skip_exp3_pull:
        _pull_exp3_probes(args.exp3_probes_s3_uri, exp3_ref, env)

    # Stage 1: Gate-2.5 live CUDA bf16 synthetic dryrun across the requested phases
    if not args.skip_dryrun:
        dry_dir = pathlib.Path("/tmp/bg_exp4_dryrun")
        if dry_dir.exists():
            shutil.rmtree(dry_dir)
        _run_checked(
            [
                sys.executable,
                "studies/borrowed_geometry/run_exp4.py",
                "--dryrun-synthetic",
                "--phases", ",".join(phases),
                "--device", "cuda",
                "--dtype", args.dtype,
                "--out-dir", str(dry_dir),
            ],
            env=env,
            label=f"GATE-2.5 CUDA BF16 SYNTHETIC DRYRUN ({','.join(phases)})",
        )
        shutil.rmtree(dry_dir, ignore_errors=True)

    # Stage 2: Execute each requested phase sequentially with --resume --cleanup-hf-cache + per-phase S3 sync
    for phase in phases:
        cmd = [
            sys.executable,
            "studies/borrowed_geometry/run_exp4.py",
            "--phases", phase,
            "--out-dir", str(exp_out),
            "--device", "cuda",
            "--dtype", args.dtype,
            "--batch-size", str(args.batch_size),
            "--resume",
        ]
        if not args.no_cleanup_hf_cache:
            cmd.append("--cleanup-hf-cache")
        if exp3_ref.exists():
            cmd.extend(["--exp3-dir", str(exp3_ref)])
        _run_checked(cmd, env=env, label=f"EXP4 PRODUCTION PHASE={phase}")
        _sync_to_s3(exp_out, args.out_subdir, env, phase=phase)

    disk_end_gb = shutil.disk_usage(out_root).free / float(1024 ** 3)
    print(
        f"\n[borrowed_geometry_exp4] ALL PHASES COMPLETE -> {exp_out} (disk_free={disk_end_gb:.1f} GB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
