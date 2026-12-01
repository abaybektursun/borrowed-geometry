"""AWS pg entry point for U1 Stage-0A + Stage-0B (Attribution-Faithfulness Circularity).

Runs inside the self-terminating AWS L40S container via `./infra/aws_pg/pg run`:
  1. Ensures online HF access (`HF_HUB_OFFLINE=0`, `HF_XET_HIGH_PERFORMANCE=1`) & required deps.
  2. Gate-2.5 live-container CUDA bf16 synthetic dryrun + Gate-4 parity audit (< 20s; fail loud).
  3. Production Stage-0A (`Gemma-2-9B L10 131k` + `Llama-3.1-8B L16 resid_post C8`) &
     Stage-0B (`Llama-3.1-8B L16 mlp_out 8x/32x` `RelP` + `IG-10` + `AtP` + `prompt_split`).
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
        print(f"[u1_stage0] Installing missing packages: {missing}", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)
        importlib.invalidate_caches()
        still = [pkg for mod, pkg in req if importlib.util.find_spec(mod) is None]
        if still:
            raise RuntimeError(f"Failed to install required packages: {still}")


def _run_checked(cmd: list[str], env: dict[str, str], label: str) -> None:
    t0 = time.monotonic()
    print(f"\n[u1_stage0] === {label} ===\nCMD: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, env=env, check=False)
    dt = time.monotonic() - t0
    print(f"[u1_stage0] === {label} EXIT={proc.returncode} ({dt:.1f}s) ===", flush=True)
    if proc.returncode != 0:
        raise SystemExit(proc.returncode)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="AWS pg runner for U1 Stage-0A + Stage-0B")
    ap.add_argument("--out", required=True, help="Output directory (/work/out from run_job.sh)")
    ap.add_argument("--stage", default="both", choices=["stage0a", "stage0b", "both"])
    ap.add_argument("--n-eval", type=int, default=100)
    ap.add_argument("--n-fit-xfamily", type=int, default=3600)
    ap.add_argument("--k-grid", default="16,64,256")
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--grad-batch-size", type=int, default=8)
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
    env["PYTHONUNBUFFERED"] = "1"

    out_root = pathlib.Path(args.out)
    u1_out = out_root / "u1_stage0"
    u1_out.mkdir(parents=True, exist_ok=True)

    # Hardware info
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not available inside AWS container!")
    name = torch.cuda.get_device_name(0)
    free_gb, tot_gb = [b / 1e9 for b in torch.cuda.mem_get_info(0)]
    print(f"[u1_stage0] GPU={name} VRAM={free_gb:.1f}/{tot_gb:.1f} GB torch={torch.__version__}", flush=True)

    # Step 1: Gate-2.5 live-container CUDA bf16 dryrun + Gate-4 parity
    if not args.skip_dryrun:
        dry_dir = pathlib.Path("/tmp/u1_dryrun_cuda")
        _run_checked(
            [
                sys.executable, "-m", "studies.attribution_leakage.run_u1",
                "--stage", "both",
                "--dryrun-synthetic",
                "--device", "cuda",
                "--dtype", "bfloat16",
                "--n-eval", "8",
                "--k-grid", "4,8",
                "--out-dir", str(dry_dir),
            ],
            env=env,
            label="GATE-2.5 CUDA BF16 SYNTHETIC DRYRUN",
        )
        _run_checked(
            [
                sys.executable, "-m", "studies.attribution_leakage.audit_u1_parity",
                "--results-dir", str(dry_dir),
            ],
            env=env,
            label="GATE-2.5 DRYRUN PARITY AUDIT",
        )

    # Step 2: Production Stage-0A + Stage-0B
    _run_checked(
        [
            sys.executable, "-m", "studies.attribution_leakage.run_u1",
            "--stage", args.stage,
            "--device", "cuda",
            "--dtype", "bfloat16",
            "--n-eval", str(args.n_eval),
            "--n-fit-xfamily", str(args.n_fit_xfamily),
            "--k-grid", args.k_grid,
            "--batch-size", str(args.batch_size),
            "--grad-batch-size", str(args.grad_batch_size),
            "--resume",
            "--out-dir", str(u1_out),
        ],
        env=env,
        label=f"U1 PRODUCTION ({args.stage})",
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
            "--out-md", str(u1_out / "stage0_report.md"),
        ],
        env=env,
        label="U1 STAGE-0 REPORT",
    )
    print(f"\n[u1_stage0] ALL STEPS COMPLETE -> {u1_out}", flush=True)


if __name__ == "__main__":
    main()
