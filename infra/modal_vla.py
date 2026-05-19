"""Modal app for VLA substrate probes.

Parallel to infra/modal_app.py (OGBench/IQL) but scoped to VLA probe experiments.
Reuses gemma-4-31b shared volume and hf-token secret.

Usage:
    modal deploy infra/modal_vla.py
    modal run -m infra.modal_vla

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
        "datasets",      # P2.x: LIBERO HF dataset streaming
        "Pillow",        # P2.x: image processing
        "torchvision",   # P2.x: required by Gemma 4 VideoProcessor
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


@app.function(
    gpu="H200",
    volumes=VOLUMES,
    timeout=60 * 60 * 3,  # 3h cap for layer sweep across multiple anchor slices
)
def run_probe_layer_response(
    sentences_file: str = "/repo/data/robot_text_corpus.txt",
    anchors: str = "0,6,12,18,24,30,36,42,48,54",
    slice_width: int = 1,
    out_name: str = "p_layer_response_sweep.json",
) -> str:
    """P1.1 — layer activation response probe across Gemma 4 31B.

    Sweeps anchor layers as single-layer slices, measures per-layer
    activation statistics on robot text. Tells us which layer band
    responds most to robot-domain inputs.
    """
    from src.vla.probes.p_layer_response import run as run_probe

    anchor_list = [int(x) for x in anchors.split(",")]
    out_path = f"{RESULTS_DIR}/p_layer_response/{out_name}"
    run_probe(
        model_dir=GEMMA_DIR,
        sentences_file=sentences_file,
        out_path=out_path,
        anchor_layers=anchor_list,
        slice_width=slice_width,
        device="cuda",
    )
    vol_results.commit()
    return out_path


@app.local_entrypoint()
def text_robot():
    """P0.1 — robot-domain text probe on canonical L24-L29."""
    result_path = run_probe_text_robot.remote()
    print(f"[modal_vla] P0.1 complete: {result_path}")


@app.local_entrypoint()
def layer_response():
    """P1.1 — single-layer activation response sweep across 10 anchors."""
    result_path = run_probe_layer_response.remote()
    print(f"[modal_vla] P1.1 complete: {result_path}")


@app.local_entrypoint()
def layer_response_wide():
    """P1.1b — WIDER 6L-contiguous slice comparison.

    Tests whether single-layer P1.1 result (L42 peak) holds when we use
    full 6-layer contiguous slices matching the canonical L24-L29 width.
    Anchors {L24, L30, L36, L42, L48} as 6L slices.
    """
    result_path = run_probe_layer_response.remote(
        anchors="24,30,36,42,48",
        slice_width=6,
        out_name="p_layer_response_wide_6L.json",
    )
    print(f"[modal_vla] P1.1b complete: {result_path}")


@app.local_entrypoint()
def text_robot_l42():
    """P-Head42 — robot text probe at L42-L47 (new candidate band).

    Tests whether copy primitive heads exist at L42-L47, the
    separability-peak band identified by P1.1. If yes, L42-L47 captures
    BOTH copy mechanism AND scene separability — strong case for shift.
    """
    result_path = run_probe_text_robot.remote(
        start=42,
        end=47,
        out_name="p_text_robot_L42_47.json",
    )
    print(f"[modal_vla] P-Head42 complete: {result_path}")


@app.local_entrypoint()
def text_robot_l30():
    """P-Head30 — robot text probe at L30-L35 (P1.1b separability peak).

    Tests whether copy primitive heads exist at L30-L35, the contiguous
    6L slice that tied L42-L47 for best separability. If L30-L35 has
    even stronger copy heads than L42-L47's L46.10, shift to L30-L35.
    Otherwise commit to L42-L47.
    """
    result_path = run_probe_text_robot.remote(
        start=30,
        end=35,
        out_name="p_text_robot_L30_35.json",
    )
    print(f"[modal_vla] P-Head30 complete: {result_path}")


@app.function(
    gpu="H200",
    volumes=VOLUMES,
    timeout=60 * 60 * 3,
)
def run_probe_vision_separability(
    candidate_slices: str = "24-29,30-35,42-47",
    num_images: int = 50,
    out_name: str = "p_vision_separability.json",
) -> str:
    """P2.1 — vision-input separability across candidate slices.

    Tests whether L30-L35 text-derived winner survives vision modality shift.
    Streams LIBERO images from HF, processes via Gemma 4 native vision tower,
    measures cross-image + cross-task separability per candidate slice.
    """
    from src.vla.probes.p_vision_separability import run as run_probe

    slices = []
    for chunk in candidate_slices.split(","):
        s, e = chunk.split("-")
        slices.append((int(s), int(e)))

    out_path = f"{RESULTS_DIR}/p_vision_separability/{out_name}"
    run_probe(
        model_dir=GEMMA_DIR,
        out_path=out_path,
        candidate_slices=slices,
        num_images=num_images,
        device="cuda",
    )
    vol_results.commit()
    return out_path


@app.local_entrypoint()
def vision_separability():
    """P2.1 — vision-input separability (Phase 2 first probe)."""
    result_path = run_probe_vision_separability.remote()
    print(f"[modal_vla] P2.1 complete: {result_path}")
