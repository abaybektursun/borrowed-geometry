"""AWS pg entry point for U1 Stage-2 Extreme-Width Sparse 128E MoE (`Qwen3-30B-A3B` + `1.05M` SAE).

Runs inside the self-terminating AWS H100/A100 (`p5.4xlarge` / `>= 80 GB` VRAM) container via
`./infra/aws_pg/pg run`:
  1. Ensures online HF access (`HF_HUB_OFFLINE=0`, `HF_XET_HIGH_PERFORMANCE=1`,
     `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`) & required deps.
  2. Gate-2.5 live-container CUDA bf16 synthetic fused_3d MoE dryrun + Gate-4 parity audit (< 20s).
  3. Production Stage-2 (`Qwen/Qwen3-30B-A3B` + `ByteDance-Seed/Qwen3-30B-A3B-MoE-SAE` 1.05M)
     with strict 3-phase zero-OOM VRAM staging (`<= 73 GB` peak).
  4. Strict Gate-4 parity audit (`audit_u1_parity.py`) + summary report (`report_u1.py`).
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
        print(f"[u1_stage2_moe] Installing missing packages: {missing}", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)
        importlib.invalidate_caches()
        still = [pkg for mod, pkg in req if importlib.util.find_spec(mod) is None]
        if still:
            raise RuntimeError(f"Failed to install required packages: {still}")


def _host_ram_gb() -> float | None:
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_sz = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_sz > 0:
            return float(pages * page_sz) / 1e9
    except (ValueError, OSError, AttributeError):
        pass
    return None


def _run_checked(cmd: list[str], env: dict[str, str], label: str) -> None:
    t0 = time.monotonic()
    print(f"\n[u1_stage2_moe] === {label} ===\nCMD: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, env=env, check=False)
    dt = time.monotonic() - t0
    print(f"[u1_stage2_moe] === {label} EXIT={proc.returncode} ({dt:.1f}s) ===", flush=True)
    if proc.returncode != 0:
        raise SystemExit(proc.returncode)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description="AWS pg runner for U1 Stage-2 MoE (Qwen3-30B-A3B + 1.05M MoE SAE)"
    )
    ap.add_argument("--out", required=True, help="Output directory (/work/out from run_job.sh)")
    ap.add_argument("--model", default="Qwen/Qwen3-30B-A3B")
    ap.add_argument("--layers", default="30", help="Comma-separated MoE layers (e.g. '30' or '30,4')")
    ap.add_argument("--benchmarks", default="in_dist_cf,mib_ioi")
    ap.add_argument("--n-eval", type=int, default=100)
    ap.add_argument("--k-grid", default="16,64,256")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-batch-size", type=int, default=4)
    ap.add_argument("--tile-size", type=int, default=131072)
    ap.add_argument("--skip-dryrun", action="store_true")
    ap.add_argument("--skip-ceiling-probe", action="store_true")
    args = ap.parse_args(argv)

    _ensure_deps()

    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "0"
    env["HF_DATASETS_OFFLINE"] = "0"
    env["HF_XET_HIGH_PERFORMANCE"] = "1"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["OPENBLAS_NUM_THREADS"] = "8"
    env["OMP_NUM_THREADS"] = "8"
    env["MKL_NUM_THREADS"] = "8"
    env["PYTHONUNBUFFERED"] = "1"

    out_root = pathlib.Path(args.out)
    u1_out = out_root / "u1_stage2_moe"
    u1_out.mkdir(parents=True, exist_ok=True)

    # Hardware telemetry
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not available inside AWS container!")
    name = torch.cuda.get_device_name(0)
    free_gb, tot_gb = [b / 1e9 for b in torch.cuda.mem_get_info(0)]
    ram_gb = _host_ram_gb()
    ram_str = f"{ram_gb:.1f} GB" if ram_gb is not None else "unknown"
    print(
        f"[u1_stage2_moe] GPU={name} VRAM={free_gb:.1f}/{tot_gb:.1f} GB | "
        f"HostRAM={ram_str} | torch={torch.__version__}",
        flush=True,
    )
    if tot_gb < 75.0:
        print(
            f"[u1_stage2_moe] WARNING: Total VRAM ({tot_gb:.1f} GB) < 75 GB; "
            "Qwen3-30B-A3B bf16 (~61 GB) requires an 80-96 GB GPU!",
            flush=True,
        )

    # Step 1: Gate-2.5 live-container CUDA bf16 synthetic fused_3d MoE dryrun + Gate-4 parity
    if not args.skip_dryrun:
        dry_dir = pathlib.Path("/tmp/u1_stage2_moe_dryrun_cuda")
        _run_checked(
            [
                sys.executable, "-m", "studies.attribution_leakage.run_u1_stage2_moe",
                "--dryrun-synthetic",
                "--device", "cuda",
                "--dtype", "bfloat16",
                "--benchmarks", args.benchmarks,
                "--n-eval", "6",
                "--k-grid", "4,8",
                "--out-dir", str(dry_dir),
            ],
            env=env,
            label="GATE-2.5 CUDA BF16 SYNTHETIC STAGE-2 MOE DRYRUN",
        )
        _run_checked(
            [
                sys.executable, "-m", "studies.attribution_leakage.audit_u1_parity",
                "--results-dir", str(dry_dir),
            ],
            env=env,
            label="GATE-2.5 DRYRUN PARITY AUDIT",
        )

    # Step 2: Production Stage-2 MoE (`Qwen3-30B-A3B` + `1.05M` MoE SAE)
    prod_cmd = [
        sys.executable, "-m", "studies.attribution_leakage.run_u1_stage2_moe",
        "--model", args.model,
        "--layers", args.layers,
        "--benchmarks", args.benchmarks,
        "--device", "cuda",
        "--dtype", "bfloat16",
        "--n-eval", str(args.n_eval),
        "--k-grid", args.k_grid,
        "--batch-size", str(args.batch_size),
        "--grad-batch-size", str(args.grad_batch_size),
        "--tile-size", str(args.tile_size),
        "--resume",
        "--out-dir", str(u1_out),
    ]
    if args.skip_ceiling_probe:
        prod_cmd.append("--skip-ceiling-probe")

    _run_checked(
        prod_cmd,
        env=env,
        label=f"U1 STAGE-2 MOE PRODUCTION (layers={args.layers}, benchmarks={args.benchmarks})",
    )

    # Step 3: Strict Gate-4 Parity Audit + Summary Report
    _run_checked(
        [
            sys.executable, "-m", "studies.attribution_leakage.audit_u1_parity",
            "--results-dir", str(u1_out),
            "--out-json", str(u1_out / "gate4_u1_parity_report.json"),
        ],
        env=env,
        label="GATE-4 PRODUCTION PARITY AUDIT",
    )
    _run_checked(
        [
            sys.executable, "-m", "studies.attribution_leakage.report_u1",
            "--results-dir", str(u1_out),
            "--out-md", str(u1_out / "stage2_moe_report.md"),
        ],
        env=env,
        label="U1 STAGE-2 MOE REPORT",
    )
    print(f"\n[u1_stage2_moe] ALL STEPS COMPLETE -> {u1_out}", flush=True)


if __name__ == "__main__":
    main()
