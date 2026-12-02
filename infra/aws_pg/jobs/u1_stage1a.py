"""AWS pg entry point for U1 Stage-1A (Transcoders + Multi-Layer Dense + fp32 Parity Anchor).

Runs inside the self-terminating AWS L40S container via `./infra/aws_pg/pg run`:
  1. Ensures online HF access (`HF_HUB_OFFLINE=0`, `HF_XET_HIGH_PERFORMANCE=1`),
     allocator hygiene (`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`), & required deps.
  2. Gate-2.5 live-container CUDA `bf16` synthetic dryrun (`--parts all --dryrun-synthetic
     --device cuda --dtype bfloat16`) + strict Gate-4 parity audit on BOTH main AND
     `fp32_anchor` dirs (< 25s; fail loud).
  3. Production Stage-1A (`--parts all --resume`):
       - Part 1: `NousResearch/Meta-Llama-3.1-8B` `L16` (`transcoder_8x`, `transcoder_32x`) &
                 `L12` (`transcoder_8x`, `sae_8x`, `swiglu_mlp`, `w_down_svd`) across all 8 selectors.
       - Part 2: `unsloth/gemma-2-2b` (`L6`/`L10`/`L12` ceiling probe -> 2 active layers,
                 `mlp_out` 5 bases x 8 selectors + `resid_post` 2 bases x 6 selectors).
       - Part 3: Pure `torch.float32` `NousResearch/Meta-Llama-3.1-8B` `L16 mlp_out` parity
                 anchor (`n_eval=50`, `grad_batch_size=4`, `sae_8x` + `swiglu_mlp`).
  4. Strict Gate-4 parity audit (`audit_u1_parity.py`) on BOTH main Stage-1A AND
     `fp32_anchor/`, plus clean markdown digest (`stage1a_digest.md`).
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
        print(f"[u1_stage1a] Installing missing packages: {missing}", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)
        importlib.invalidate_caches()
        still = [pkg for mod, pkg in req if importlib.util.find_spec(mod) is None]
        if still:
            raise RuntimeError(f"Failed to install required packages: {still}")


def _run_checked(cmd: list[str], env: dict[str, str], label: str) -> None:
    t0 = time.monotonic()
    print(f"\n[u1_stage1a] === {label} ===\nCMD: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, env=env, check=False)
    dt = time.monotonic() - t0
    print(f"[u1_stage1a] === {label} EXIT={proc.returncode} ({dt:.1f}s) ===", flush=True)
    if proc.returncode != 0:
        raise SystemExit(proc.returncode)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="AWS pg runner for U1 Stage-1A")
    ap.add_argument("--out", required=True, help="Output directory (/work/out from run_job.sh)")
    ap.add_argument("--parts", default="all", choices=["all", "llama", "gemma2b", "fp32"])
    ap.add_argument("--n-eval", type=int, default=100)
    ap.add_argument("--k-grid", default="16,64,256")
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--grad-batch-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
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
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    out_root = pathlib.Path(args.out)
    u1_out = out_root / "u1_stage1a"
    u1_out.mkdir(parents=True, exist_ok=True)

    # Hardware info
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not available inside AWS container!")
    name = torch.cuda.get_device_name(0)
    free_gb, tot_gb = [b / 1e9 for b in torch.cuda.mem_get_info(0)]
    print(f"[u1_stage1a] GPU={name} VRAM={free_gb:.1f}/{tot_gb:.1f} GB torch={torch.__version__}", flush=True)

    # Step 1: Gate-2.5 live-container CUDA bf16 synthetic dryrun + dual Gate-4 parity audit
    if not args.skip_dryrun:
        dry_dir = pathlib.Path("/tmp/u1_stage1a_dryrun_cuda")
        _run_checked(
            [
                sys.executable, "-m", "studies.attribution_leakage.run_u1_stage1a",
                "--parts", "all",
                "--dryrun-synthetic",
                "--device", "cuda",
                "--dtype", "bfloat16",
                "--n-eval", "6",
                "--k-grid", "4,8",
                "--seed", str(args.seed),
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
            label="GATE-2.5 DRYRUN MAIN PARITY AUDIT",
        )
        _run_checked(
            [
                sys.executable, "-m", "studies.attribution_leakage.audit_u1_parity",
                "--results-dir", str(dry_dir / "fp32_anchor"),
            ],
            env=env,
            label="GATE-2.5 DRYRUN FP32 ANCHOR PARITY AUDIT",
        )

    # Step 2: Production Stage-1A
    _run_checked(
        [
            sys.executable, "-m", "studies.attribution_leakage.run_u1_stage1a",
            "--parts", args.parts,
            "--device", "cuda",
            "--dtype", "bfloat16",
            "--n-eval", str(args.n_eval),
            "--k-grid", args.k_grid,
            "--batch-size", str(args.batch_size),
            "--grad-batch-size", str(args.grad_batch_size),
            "--seed", str(args.seed),
            "--resume",
            "--out-dir", str(u1_out),
        ],
        env=env,
        label=f"U1 STAGE-1A PRODUCTION (parts={args.parts})",
    )

    # Step 3: Strict Gate-4 Parity Audits (Main Stage-1A AND fp32_anchor)
    if args.parts in ("all", "llama", "gemma2b"):
        _run_checked(
            [
                sys.executable, "-m", "studies.attribution_leakage.audit_u1_parity",
                "--results-dir", str(u1_out),
                "--out-json", str(u1_out / "gate4_u1_parity_report.json"),
            ],
            env=env,
            label="GATE-4 PRODUCTION MAIN PARITY AUDIT",
        )
    if args.parts in ("all", "fp32"):
        fp32_dir = u1_out / "fp32_anchor"
        _run_checked(
            [
                sys.executable, "-m", "studies.attribution_leakage.audit_u1_parity",
                "--results-dir", str(fp32_dir),
                "--out-json", str(fp32_dir / "gate4_u1_parity_report.json"),
            ],
            env=env,
            label="GATE-4 PRODUCTION FP32 ANCHOR PARITY AUDIT",
        )

    # Step 4: Emit clean markdown digest to stdout (already saved to stage1a_digest.md by runner)
    digest_path = u1_out / "stage1a_digest.md"
    if digest_path.is_file():
        print("\n[u1_stage1a] === STAGE-1A MARKDOWN DIGEST ===", flush=True)
        print(digest_path.read_text(encoding="utf-8"), flush=True)
    else:
        raise RuntimeError(f"Expected Stage-1A markdown digest missing at {digest_path}")

    print(f"\n[u1_stage1a] ALL STEPS COMPLETE -> {u1_out}", flush=True)


if __name__ == "__main__":
    main()
