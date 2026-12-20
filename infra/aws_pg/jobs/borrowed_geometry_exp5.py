"""AWS pg entry point for Borrowed Geometry Experiment 5 (Scaling Law for Reusable Compute & Geometry).

Runs inside the self-terminating AWS L40S container via `./infra/aws_pg/pg run`:
  1. Ensures online HF access, disables Xet (`HF_HUB_DISABLE_XET=1`), configures CUDA
     expandable segments, installs missing deps, upgrades `transformers>=5.22.0,<6` +
     `datasets>=5.0.0,<6` if `< 5.22.0`, and fails loud if `Gemma4Config`/`Gemma4UnifiedConfig`
     are unavailable.
  2. Pulls Exp 4 English probes from
     `s3://pg-lineage-769063704696/results/borrowed_geometry/exp4_box{1,2,3}/out/exp4_box{1,2,3}/probes/`
     into `out_root.parent / "exp4_probes"` (outside `/work/out` so they are never re-uploaded).
  3. Runs Gate-2.5 live CUDA bf16 `--dryrun-synthetic` across the requested `--phases` (fail loud).
  4. Executes each requested phase sequentially with `--resume --cleanup-hf-cache` and
     `--exp4-probes-dir <exp4_probes>`, syncing `<out>/<out_subdir>` to S3 after EACH phase.

Supports 3-box parallel launch:
  - Box 1: `--phases 5a_small_mid`
  - Box 2: `--phases 5b_frontier_31b_32b` (launch with `--root-gb 350`)
  - Box 3: `--phases 5c_frontier_72b` (launch with `--root-gb 350`)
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
DEFAULT_EXP4_PROBES_S3_URIS: tuple[str, ...] = (
    "s3://pg-lineage-769063704696/results/borrowed_geometry/exp4_box1/out/exp4_box1/probes/",
    "s3://pg-lineage-769063704696/results/borrowed_geometry/exp4_box2/out/exp4_box2/probes/",
    "s3://pg-lineage-769063704696/results/borrowed_geometry/exp4_box3/out/exp4_box3/probes/",
)
EXP4_PROBE_FILES: tuple[str, ...] = (
    "qwen_0p5b_english_probe.json",
    "qwen_7b_english_probe.json",
    "gemma4_12b_english_probe.json",
    "gemma4_31b_english_probe.json",
    "qwen_32b_english_probe.json",
)
DEFAULT_PHASES = "5a_small_mid,5b_frontier_31b_32b,5c_frontier_72b"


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
        print(f"[borrowed_geometry_exp5] Installing missing packages: {missing}", flush=True)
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
            f"[borrowed_geometry_exp5] Upgrading transformers ({tf_ver} < 5.22.0) + datasets>=5.0.0 for Gemma4Unified...",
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
        print(f"[borrowed_geometry_exp5] Upgraded transformers -> {new_ver}", flush=True)


def _run_checked(cmd: list[str], env: dict[str, str], label: str) -> None:
    t0 = time.monotonic()
    print(f"\n[borrowed_geometry_exp5] === {label} ===\nCMD: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, env=env, check=False)
    dt = time.monotonic() - t0
    print(f"[borrowed_geometry_exp5] === {label} EXIT={proc.returncode} ({dt:.1f}s) ===", flush=True)
    if proc.returncode != 0:
        raise SystemExit(proc.returncode)


def _pull_exp4_probes(
    s3_uris: list[str],
    exp4_probes_dir: pathlib.Path,
    env: dict[str, str],
) -> None:
    exp4_probes_dir.mkdir(parents=True, exist_ok=True)
    for uri in s3_uris:
        src = uri.rstrip("/") + "/"
        t0 = time.monotonic()
        print(f"[borrowed_geometry_exp5] Syncing Exp 4 probes: {src} -> {exp4_probes_dir} ...", flush=True)
        proc = subprocess.run(
            [
                "aws",
                "s3",
                "sync",
                src,
                str(exp4_probes_dir),
                "--exclude",
                "*",
                "--include",
                "*_english_probe.json",
                "--region",
                S3_REGION,
            ],
            env=env,
            check=False,
        )
        dt = time.monotonic() - t0
        if proc.returncode != 0:
            print(
                f"[borrowed_geometry_exp5] WARNING: S3 probe sync from {src} exited {proc.returncode} ({dt:.1f}s); "
                "run_exp5 will fall back to streamed probing for any missing probe.",
                flush=True,
            )
        else:
            print(f"[borrowed_geometry_exp5] Synced probes from {src} ({dt:.1f}s)", flush=True)
    pulled = sorted(p.name for p in exp4_probes_dir.glob("*_english_probe.json"))
    print(f"[borrowed_geometry_exp5] Exp 4 probes available locally: {pulled}", flush=True)


def _sync_to_s3(exp_out: pathlib.Path, out_subdir: str, env: dict[str, str], phase: str) -> None:
    s3_prefix = env.get("PG_S3_PREFIX", "").strip("/")
    if not s3_prefix:
        print(f"[borrowed_geometry_exp5] PG_S3_PREFIX unset; skipping explicit S3 sync after {phase}", flush=True)
        return
    dst = f"s3://{S3_BUCKET}/{s3_prefix}/out/{out_subdir}/"
    t0 = time.monotonic()
    print(f"[borrowed_geometry_exp5] Syncing {exp_out} -> {dst} after phase={phase} ...", flush=True)
    proc = subprocess.run(
        ["aws", "s3", "sync", str(exp_out), dst, "--region", S3_REGION],
        env=env,
        check=False,
    )
    dt = time.monotonic() - t0
    if proc.returncode != 0:
        print(f"[borrowed_geometry_exp5] WARNING: S3 sync after {phase} exited {proc.returncode} ({dt:.1f}s)", flush=True)
    else:
        print(f"[borrowed_geometry_exp5] S3 sync after {phase} complete ({dt:.1f}s)", flush=True)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="AWS pg runner for Borrowed Geometry Experiment 5")
    ap.add_argument("--out", required=True, help="Output directory (/work/out from run_job.sh)")
    ap.add_argument("--out-subdir", default="exp5_full")
    ap.add_argument("--exp4-probes-s3-uris", default=",".join(DEFAULT_EXP4_PROBES_S3_URIS))
    ap.add_argument("--phases", default=DEFAULT_PHASES)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--skip-dryrun", action="store_true")
    ap.add_argument("--skip-exp4-pull", action="store_true")
    ap.add_argument("--no-cleanup-hf-cache", action="store_true")
    args = ap.parse_args(argv)

    _ensure_deps()

    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "0"
    env["HF_DATASETS_OFFLINE"] = "0"
    env["HF_HUB_DISABLE_XET"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "8"
    env["OMP_NUM_THREADS"] = "8"
    env["MKL_NUM_THREADS"] = "8"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONPATH"] = "."

    out_root = pathlib.Path(args.out)
    exp_out = out_root / args.out_subdir
    exp_out.mkdir(parents=True, exist_ok=True)
    exp4_probes_dir = out_root.parent / "exp4_probes"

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
        f"[borrowed_geometry_exp5] GPU={name} VRAM={free_gb:.1f}/{tot_gb:.1f} GB "
        f"disk_free={disk_free_gb:.1f} GB torch={torch.__version__} transformers={transformers.__version__}",
        flush=True,
    )
    if disk_free_gb < 150.0:
        print(
            f"[borrowed_geometry_exp5] WARNING: disk_free={disk_free_gb:.1f} GB < 150 GB "
            "(launch Box 2 & Box 3 with --root-gb 350 --no-weights!)",
            flush=True,
        )

    phases = [p.strip().lower() for p in args.phases.split(",") if p.strip()]
    if not phases:
        raise ValueError("No phases specified in --phases")

    # Stage 0: Pull Exp 4 English probes into out_root.parent / exp4_probes (outside /work/out!)
    if not args.skip_exp4_pull:
        uris = [u.strip() for u in args.exp4_probes_s3_uris.split(",") if u.strip()]
        _pull_exp4_probes(uris, exp4_probes_dir, env)

    # Stage 1: Gate-2.5 live CUDA bf16 synthetic dryrun across the requested phases
    if not args.skip_dryrun:
        dry_dir = pathlib.Path("/tmp/bg_exp5_dryrun")
        if dry_dir.exists():
            shutil.rmtree(dry_dir)
        _run_checked(
            [
                sys.executable,
                "studies/borrowed_geometry/run_exp5.py",
                "--dryrun-synthetic",
                "--phases",
                ",".join(phases),
                "--device",
                "cuda",
                "--dtype",
                args.dtype,
                "--out-dir",
                str(dry_dir),
            ],
            env=env,
            label=f"GATE-2.5 CUDA BF16 SYNTHETIC DRYRUN ({','.join(phases)})",
        )
        shutil.rmtree(dry_dir, ignore_errors=True)

    # Stage 2: Execute each requested phase sequentially with --resume --cleanup-hf-cache + per-phase S3 sync
    for phase in phases:
        cmd = [
            sys.executable,
            "studies/borrowed_geometry/run_exp5.py",
            "--phases",
            phase,
            "--out-dir",
            str(exp_out),
            "--device",
            "cuda",
            "--dtype",
            args.dtype,
            "--resume",
        ]
        if not args.no_cleanup_hf_cache:
            cmd.append("--cleanup-hf-cache")
        if exp4_probes_dir.exists():
            cmd.extend(["--exp4-probes-dir", str(exp4_probes_dir)])
        _run_checked(cmd, env=env, label=f"EXP5 PRODUCTION PHASE={phase}")
        _sync_to_s3(exp_out, args.out_subdir, env, phase=phase)

    disk_end_gb = shutil.disk_usage(out_root).free / float(1024 ** 3)
    print(
        f"\n[borrowed_geometry_exp5] ALL PHASES COMPLETE -> {exp_out} (disk_free={disk_end_gb:.1f} GB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
