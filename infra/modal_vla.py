"""Modal app for VLA substrate probes.

Parallel to infra/modal_app.py (OGBench/IQL) but scoped to VLA probe experiments.
Reuses gemma-4-31b shared volume and hf-token secret.

Usage:
    modal deploy infra/modal_vla.py
    modal run infra.modal_vla::run_probe_text_robot

See research/2026-05-18_substrate_probe_protocol.md.
"""
from __future__ import annotations

import modal

APP_NAME = "ntm-vla-probes"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.5.1",
        "transformers>=4.46",
        "accelerate",
        "safetensors",
        "numpy",
        "pyyaml",
    )
    .env({"PYTHONPATH": "/repo", "PYTHONUNBUFFERED": "1"})
    .add_local_dir("src", "/repo/src")
    .add_local_dir("data", "/repo/data")
)

# Shared Gemma 4 31B volume (populated by other agents, read-only here).
vol_gemma = modal.Volume.from_name("gemma-4-31b", create_if_missing=False)
# VLA probe results — namespaced.
vol_results = modal.Volume.from_name("ntm-vla-results", create_if_missing=True)

hf_secret = modal.Secret.from_name("hf-token")

VOLUMES = {
    "/vol/weights": vol_gemma,
    "/vol/results": vol_results,
}

GEMMA_DIR = "/vol/weights"
RESULTS_DIR = "/vol/results"

app = modal.App(APP_NAME, image=image, secrets=[hf_secret])


@app.function(
    # GPU selection May 2026:
    #   H100 (80GB,  $3.95/hr) — too tight for 31B bf16 + activations
    #   H200 (141GB, $4.54/hr) — comfortable single-GPU fit; Hopper, well-tested with torch 2.5.1
    #   B200 (180GB, $6.25/hr) — ~2x throughput, "most powerful"; Blackwell may need torch 2.6+
    #   B200+ (180-288GB, $6.25/hr) — opportunistic B300 at B200 price
    #
    # Default to H200 for probes (forward-pass-bound, Hopper-stable).
    # Switch to "B200" or "B200+" for training (compute-bound, better $/FLOP).
    gpu="H200",
    volumes=VOLUMES,
    timeout=60 * 60 * 2,  # 2h cap for cheap probes
)
def run_probe_text_robot(
    sentences_file: str = "/repo/data/robot_text_corpus.txt",
    start: int = 24,
    end: int = 29,
    out_name: str = "p_text_robot_L24_29.json",
) -> str:
    """P0.1 — robot-domain text probe on Gemma 4 31B L24-L29.

    Returns the path to the written results JSON inside the volume.
    """
    from src.vla.probes.p_text_robot import run as run_probe

    out_path = f"{RESULTS_DIR}/p_text_robot/{out_name}"
    run_probe(
        model_dir=GEMMA_DIR,
        start=start,
        end=end,
        sentences_file=sentences_file,
        out_path=out_path,
        device="cuda",
    )
    vol_results.commit()
    return out_path


@app.local_entrypoint()
def main():
    """Local entrypoint: kicks off P0.1 robot text probe."""
    result_path = run_probe_text_robot.remote()
    print(f"[modal_vla] probe complete: {result_path}")
