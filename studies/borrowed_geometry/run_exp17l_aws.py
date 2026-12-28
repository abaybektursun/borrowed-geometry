"""AWS L4/L40S (`pg run`) entry point for Phase IX — Exp 17L:
Third-Party Biological Protein LLMs (Salesforce ProGen2 vs. ProtGPT2 vs. ESM-2),
Zero-Ontology Cross-Kingdom Rigid Procrustes (ProGen2 <-> 0-SGD Feynman v2 <-> Qwen2.5-7B),
Zero-Shot Protein-LLM Closed-Loop Quadrotor Flight, & Exact Universal Operator Gauge Group
(O(d) x R_+ vs. Zero-Shear Spectral-Whitened O(r) x D_+ vs. GL(d) Ridge).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _ensure_deps() -> None:
    os.environ["HF_HUB_OFFLINE"] = "0"
    os.environ.pop("TRANSFORMERS_OFFLINE", None)
    for mod, pkg in (("scipy", "scipy"), ("datasets", "datasets"), ("pyarrow", "pyarrow")):
        try:
            __import__(mod)
        except ImportError:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=False)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="AWS GPU launcher for Exp 17L Third-Party Protein LLMs & Gauge Group")
    p.add_argument("--out", "--out-dir", dest="out", required=True)
    p.add_argument("--s3-sync-prefix", default=None)
    p.add_argument("--phase1-s3-uri", default=None, help="Optional S3 URI to pull precomputed phase1_summary.json before running Phase 2/3")
    p.add_argument("--phases", default="1,2,3")
    p.add_argument("--progen-models", default="progen2_small,progen2_medium,progen2_large")
    p.add_argument("--dry", action="store_true")
    args, extra = p.parse_known_args(argv)

    _ensure_deps()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.phase1_s3_uri and not args.dry:
        dst = out_dir / "phase1_summary.json"
        if not dst.is_file():
            subprocess.run(["aws", "s3", "cp", str(args.phase1_s3_uri), str(dst)], check=True)

    from studies.borrowed_geometry.experiments.exp17l_thirdparty_protein_and_gauge import main as exp17l_main

    cli_args: list[str] = [
        "--out-dir", str(out_dir),
        "--phases", str(args.phases),
        "--progen-models", str(args.progen_models),
        "--teleport-pairs", "qwen25_7b:progen2_medium,qwen25_7b:progen2_large,feynman_v2:progen2_medium,feynman_v2:progen2_large,feynman_v2:qwen25_7b",
        "--envs", "quad2d,arm2link",
        "--device", "cpu" if args.dry else "cuda",
        "--dtype", "float32" if args.dry else "bfloat16",
        "--train-steps", "1000",
        "--p2-train-steps", "400",
        "--batch-size", "32",
        "--n-perm", "50",
        "--bus-steps", "1200",
        "--dagger-rounds", "4",
        "--dagger-eps", "48",
        "--dagger-updates", "120",
        "--n-eval-eps", "64",
        "--resume",
    ]
    if args.s3_sync_prefix:
        cli_args.extend(["--s3-sync-prefix", str(args.s3_sync_prefix)])
    if args.dry:
        cli_args.append("--dry")
    cli_args.extend(extra)
    return int(exp17l_main(cli_args))


if __name__ == "__main__":
    raise SystemExit(main())
