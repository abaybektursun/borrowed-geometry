"""AWS pg entry point for Borrowed Geometry Experiment 6 (Genesis, Mechanism, Universality, & Solidification).

Runs inside the self-terminating AWS L40S container via `./infra/aws_pg/pg run`:
  1. Ensures online HF access, disables Xet (`HF_HUB_DISABLE_XET=1`), configures CUDA
     expandable segments, installs missing deps, upgrades `transformers>=5.22.0,<6` +
     `datasets>=5.0.0,<6` if `< 5.22.0`, and verifies `Gemma4Config`/`Gemma4UnifiedConfig`.
  2. Pulls archived Exp 2/3/4/5 checkpoints & English probes from S3 into
     `out_root.parent / "exp6_ref"` (outside `/work/out` so they are never re-uploaded).
  3. Runs Gate-2.5 live CUDA bf16 `--dryrun-synthetic` across the requested `--phases` (fail loud).
  4. Executes each requested phase sequentially with `--resume --cleanup-hf-cache --ref-dir <exp6_ref>`,
     syncing `<out>/<out_subdir>` to S3 after EACH phase.

Supports 3-box parallel launch:
  - Box 1: `--phases 6a_mechanism_solidify` (launch with `--root-gb 350 --no-weights`)
  - Box 2: `--phases 6b_emergence`          (launch with `--root-gb 250 --no-weights`)
  - Box 3: `--phases 6c_universality`       (launch with `--root-gb 250 --no-weights`)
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
DEFAULT_PHASES = "6a_mechanism_solidify,6b_emergence,6c_universality"

# Archived S3 reference prefixes for zero-cost checkpoint & English probe reuse:
# (local_subdir, s3_uri, include_patterns)
DEFAULT_REF_SYNCS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    (
        "exp2/probes",
        f"s3://{S3_BUCKET}/results/borrowed_geometry/exp2_full/out/exp2_full/probes/",
        ("*_english_probe.json",),
    ),
    (
        "exp2/ckpts",
        f"s3://{S3_BUCKET}/results/borrowed_geometry/exp2_full/out/exp2_full/ckpts/",
        ("llama_1a_mid_stats_s42.pt", "qwen_1a_mid_s42.pt", "c1a_llama_mid_stats.pt"),
    ),
    (
        "exp3/ckpts",
        f"s3://{S3_BUCKET}/results/borrowed_geometry/exp3_full/out/exp3_full/ckpts/",
        ("real_cal_llama_mid_stats.pt", "c1a_qwen_mid.pt", "c1a_qwen_row_shuffle.pt"),
    ),
    (
        "exp4/probes",
        f"s3://{S3_BUCKET}/results/borrowed_geometry/exp4_box1/out/exp4_box1/probes/",
        ("*_english_probe.json",),
    ),
    (
        "exp4/probes",
        f"s3://{S3_BUCKET}/results/borrowed_geometry/exp4_box2/out/exp4_box2/probes/",
        ("*_english_probe.json",),
    ),
    (
        "exp4/probes",
        f"s3://{S3_BUCKET}/results/borrowed_geometry/exp4_box3/out/exp4_box3/probes/",
        ("*_english_probe.json",),
    ),
    (
        "exp5/ckpts",
        f"s3://{S3_BUCKET}/results/borrowed_geometry/exp5_box2/out/exp5_box2/ckpts/",
        (
            "gemma4_31b_c1a_centered6*.pt",
            "qwen_32b_c1a_centered6*.pt",
            "qwen_32b_l4b_centered6*.pt",
        ),
    ),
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
        print(f"[borrowed_geometry_exp6] Installing missing packages: {missing}", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)
        importlib.invalidate_caches()
        still = [pkg for mod, pkg in req if importlib.util.find_spec(mod) is None]
        if still:
            raise RuntimeError(f"Failed to install required packages: {still}")

    tf_ver = Version(importlib.metadata.version("transformers"))
    if tf_ver < Version("5.22.0"):
        print(
            f"[borrowed_geometry_exp6] Upgrading transformers ({tf_ver} < 5.22.0) + datasets>=5.0.0...",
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
        print(f"[borrowed_geometry_exp6] Upgraded transformers -> {new_ver}", flush=True)


def _run_checked(cmd: list[str], env: dict[str, str], label: str) -> None:
    t0 = time.monotonic()
    print(f"\n[borrowed_geometry_exp6] === {label} ===\nCMD: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, env=env, check=False)
    dt = time.monotonic() - t0
    print(f"[borrowed_geometry_exp6] === {label} EXIT={proc.returncode} ({dt:.1f}s) ===", flush=True)
    if proc.returncode != 0:
        raise SystemExit(proc.returncode)


def _pull_ref_artifacts(ref_dir: pathlib.Path, env: dict[str, str]) -> None:
    ref_dir.mkdir(parents=True, exist_ok=True)
    for subdir, uri, patterns in DEFAULT_REF_SYNCS:
        dst = ref_dir / subdir
        dst.mkdir(parents=True, exist_ok=True)
        cmd = ["aws", "s3", "sync", uri.rstrip("/") + "/", str(dst), "--exclude", "*"]
        for pat in patterns:
            cmd.extend(["--include", pat])
        cmd.extend(["--region", S3_REGION])
        t0 = time.monotonic()
        proc = subprocess.run(cmd, env=env, check=False)
        dt = time.monotonic() - t0
        if proc.returncode != 0:
            print(
                f"[borrowed_geometry_exp6] WARNING: S3 ref sync from {uri} exited {proc.returncode} ({dt:.1f}s); "
                "run_exp6 will fall back cleanly for any missing file.",
                flush=True,
            )
        else:
            print(f"[borrowed_geometry_exp6] Synced ref {subdir} from {uri} ({dt:.1f}s)", flush=True)

    pulled = sorted(str(p.relative_to(ref_dir)) for p in ref_dir.rglob("*") if p.is_file())
    print(f"[borrowed_geometry_exp6] Reference files available locally ({len(pulled)}): {pulled}", flush=True)


def _sync_to_s3(exp_out: pathlib.Path, out_subdir: str, env: dict[str, str], phase: str) -> None:
    s3_prefix = env.get("PG_S3_PREFIX", "").strip("/")
    if not s3_prefix:
        print(f"[borrowed_geometry_exp6] PG_S3_PREFIX unset; skipping explicit S3 sync after {phase}", flush=True)
        return
    dst = f"s3://{S3_BUCKET}/{s3_prefix}/out/{out_subdir}/"
    t0 = time.monotonic()
    print(f"[borrowed_geometry_exp6] Syncing {exp_out} -> {dst} after phase={phase} ...", flush=True)
    proc = subprocess.run(
        ["aws", "s3", "sync", str(exp_out), dst, "--region", S3_REGION],
        env=env,
        check=False,
    )
    dt = time.monotonic() - t0
    if proc.returncode != 0:
        print(f"[borrowed_geometry_exp6] WARNING: S3 sync after {phase} exited {proc.returncode} ({dt:.1f}s)", flush=True)
    else:
        print(f"[borrowed_geometry_exp6] S3 sync after {phase} complete ({dt:.1f}s)", flush=True)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="AWS pg runner for Borrowed Geometry Experiment 6")
    ap.add_argument("--out", required=True, help="Output directory (/work/out from run_job.sh)")
    ap.add_argument("--out-subdir", default="exp6_full")
    ap.add_argument("--phases", default=DEFAULT_PHASES)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--skip-dryrun", action="store_true")
    ap.add_argument("--skip-ref-pull", action="store_true")
    ap.add_argument("--no-cleanup-hf-cache", action="store_true")
    ap.add_argument(
        "--resume-s3-uri",
        default="",
        help="Optional S3 URI of prior partial outputs to pre-sync into exp_out before --resume",
    )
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
    ref_dir = out_root.parent / "exp6_ref"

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
        f"[borrowed_geometry_exp6] GPU={name} VRAM={free_gb:.1f}/{tot_gb:.1f} GB "
        f"disk_free={disk_free_gb:.1f} GB torch={torch.__version__} transformers={transformers.__version__}",
        flush=True,
    )
    if disk_free_gb < 150.0:
        print(
            f"[borrowed_geometry_exp6] WARNING: disk_free={disk_free_gb:.1f} GB < 150 GB "
            "(launch Box 1 with --root-gb 350, Box 2/3 with --root-gb 250 --no-weights!)",
            flush=True,
        )

    phases = [p.strip().lower() for p in args.phases.split(",") if p.strip()]
    if not phases:
        raise ValueError("No phases specified in --phases")

    # Stage 0: Pull archived Exp 2/3/4/5 checkpoints & probes outside /work/out
    if not args.skip_ref_pull:
        _pull_ref_artifacts(ref_dir, env)

    # Stage 0b: Optional pre-sync of prior partial outputs for fast --resume
    if args.resume_s3_uri:
        print(f"[borrowed_geometry_exp6] Pre-syncing prior outputs from {args.resume_s3_uri} -> {exp_out}", flush=True)
        subprocess.run(
            ["aws", "s3", "sync", "--region", S3_REGION, args.resume_s3_uri.rstrip("/") + "/", str(exp_out)],
            env=env,
            check=False,
        )

    # Stage 1: Gate-2.5 live CUDA bf16 synthetic dryrun across requested phases
    if not args.skip_dryrun:
        dry_dir = pathlib.Path("/tmp/bg_exp6_dryrun")
        if dry_dir.exists():
            shutil.rmtree(dry_dir)
        _run_checked(
            [
                sys.executable,
                "studies/borrowed_geometry/run_exp6.py",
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
            "studies/borrowed_geometry/run_exp6.py",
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
        if ref_dir.exists():
            cmd.extend(["--ref-dir", str(ref_dir)])
        _run_checked(cmd, env=env, label=f"EXP6 PRODUCTION PHASE={phase}")
        _sync_to_s3(exp_out, args.out_subdir, env, phase=phase)

    disk_end_gb = shutil.disk_usage(out_root).free / float(1024 ** 3)
    print(
        f"\n[borrowed_geometry_exp6] ALL PHASES COMPLETE -> {exp_out} (disk_free={disk_end_gb:.1f} GB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
