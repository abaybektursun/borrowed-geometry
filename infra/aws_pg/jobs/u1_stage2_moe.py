"""AWS pg entry point for U1 Stage-2 Extreme-Width Sparse 128E MoE (`Qwen3-30B-A3B` + `1.05M` SAE).

Runs inside the self-terminating AWS GPU container via `./infra/aws_pg/pg run`:
  - On `48 GB` L40S (`g6e.4xlarge` 128 GB RAM / `g6e.8xlarge` 256 GB RAM): `--offload-mode auto`
    automatically activates `prefix_stream` (`~22-25 GB` peak VRAM on `L30`, keeping ONLY suffix
    `L31..L47 + final_norm + lm_head` resident on GPU at 100% native GPU speed!).
  - On `80-96 GB` H100/A100/G4 (`p5.4xlarge` etc.): `--offload-mode auto` keeps the full model
    resident on GPU (`<= 73 GB` peak VRAM).

Pipeline:
  1. Ensures online HF access (`HF_HUB_OFFLINE=0`, `HF_XET_HIGH_PERFORMANCE=1`,
     `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`) & required deps.
  2. Gate-2.5 live-container CUDA bf16 synthetic fused_3d MoE dryrun + Gate-4 parity audit (< 20s).
  3. Production Stage-2 (`Qwen/Qwen3-30B-A3B` + `ByteDance-Seed/Qwen3-30B-A3B-MoE-SAE` 1.05M)
     with strict 3-phase zero-OOM VRAM staging (`--offload-mode auto`).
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
    ap.add_argument(
        "--offload-mode",
        default="auto",
        choices=["auto", "none", "prefix_stream"],
        help="Offload mode: 'auto' uses prefix_stream on <70 GiB GPUs (e.g. 48 GB L40S) else full GPU",
    )
    ap.add_argument("--stream-block-size", type=int, default=12)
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
    tot_gib = float(torch.cuda.get_device_properties(0).total_memory) / (1024.0 ** 3)
    ram_gb = _host_ram_gb()
    ram_str = f"{ram_gb:.1f} GB" if ram_gb is not None else "unknown"
    will_prefix_stream = (args.offload_mode == "prefix_stream") or (
        args.offload_mode == "auto" and tot_gib < 70.0
    )
    eff_mode = "prefix_stream" if will_prefix_stream else "none"
    print(
        f"[u1_stage2_moe] GPU={name} VRAM={free_gb:.1f}/{tot_gb:.1f} GB ({tot_gib:.1f} GiB) | "
        f"HostRAM={ram_str} | offload_mode={eff_mode} (arg={args.offload_mode}) | torch={torch.__version__}",
        flush=True,
    )
    if will_prefix_stream:
        print(
            f"[u1_stage2_moe] Prefix-stream mode active (block_size={args.stream_block_size}): "
            "L0..L30 streamed on GPU (~15 GB peak) and ONLY suffix L31..L47 + head (~21.5 GB bf16) "
            "kept resident on GPU (~24 GB total peak VRAM on 48 GB L40S!).",
            flush=True,
        )
        if ram_gb is not None and ram_gb < 96.0:
            print(
                f"[u1_stage2_moe] WARNING: Host RAM ({ram_gb:.1f} GB) < 96 GB! "
                "prefix_stream recommends >= 100 GB RAM (e.g. g6e.4xlarge 128 GB or g6e.8xlarge 256 GB) "
                "to hold 61 GB bf16 Qwen3-30B-A3B + 17 GB 1.05M SAE cleanly.",
                flush=True,
            )
    elif tot_gib < 70.0:
        print(
            f"[u1_stage2_moe] WARNING: Total VRAM ({tot_gib:.1f} GiB) < 70 GiB with --offload-mode none; "
            "full-GPU Qwen3-30B-A3B bf16 (~61 GB) requires an 80-96 GB GPU or --offload-mode auto/prefix_stream!",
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
                "--offload-mode", eff_mode,
                "--benchmarks", args.benchmarks,
                "--n-eval", "6",
                "--k-grid", "4,8",
                "--out-dir", str(dry_dir),
            ],
            env=env,
            label=f"GATE-2.5 CUDA BF16 SYNTHETIC STAGE-2 MOE DRYRUN (offload_mode={eff_mode})",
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
        "--offload-mode", args.offload_mode,
        "--stream-block-size", str(args.stream_block_size),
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
