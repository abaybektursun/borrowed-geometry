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
        "scipy",         # P2.2: required by FAST+ tokenizer (DCT)
        "sentencepiece", # P2.2: backend tokenizer for FAST+ (slow→fast conversion)
        "tiktoken",      # P2.2: alternative backend tokenizer
        "tokenizers",    # P2.2: explicit HF tokenizers package
        "protobuf",      # P2.2: sentencepiece dependency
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


@app.local_entrypoint()
def text_atlas_full():
    """Full layer-band TxtCopy atlas across L0-L59.

    Runs P-Head-style text robot probe at every 6L band:
    L0-5, L6-11, L12-17, L18-23, L24-29, L30-35, L36-41, L42-47, L48-53, L54-59.

    Launches independently per band so partial failures don't block others.
    """
    bands = [(0, 5), (6, 11), (12, 17), (18, 23), (24, 29),
             (30, 35), (36, 41), (42, 47), (48, 53), (54, 59)]
    results = []
    for start, end in bands:
        call = run_probe_text_robot.spawn(
            start=start, end=end,
            out_name=f"p_text_robot_L{start:02d}_{end:02d}.json",
        )
        results.append((start, end, call))
        print(f"[modal_vla] spawned text robot probe L{start}-L{end}: {call.object_id}")
    # Wait for all to finish
    for start, end, call in results:
        try:
            path = call.get()
            print(f"[modal_vla] L{start}-L{end} complete: {path}")
        except Exception as e:
            print(f"[modal_vla] L{start}-L{end} FAILED: {e}")


@app.local_entrypoint()
def vision_separability_sweep():
    """P2.1b — fine-grained vision separability across 8 candidate slices.

    Tests vision-input separability at slices: L20-25, L24-29, L26-31, L28-33,
    L30-35, L32-37, L36-41, L42-47. Maps Pareto curve around L30-L35 winner.
    """
    result_path = run_probe_vision_separability.remote(
        candidate_slices="20-25,24-29,26-31,28-33,30-35,32-37,36-41,42-47",
        num_images=80,
        out_name="p_vision_separability_sweep.json",
    )
    print(f"[modal_vla] P2.1b sweep complete: {result_path}")


@app.local_entrypoint()
def text_robot_l36():
    """P-Head36 — robot text probe at L36-L41 (the vision+text dual winner)."""
    result_path = run_probe_text_robot.remote(
        start=36,
        end=41,
        out_name="p_text_robot_L36_41_detailed.json",
    )
    print(f"[modal_vla] P-Head36 complete: {result_path}")


@app.local_entrypoint()
def text_robot_l20():
    """P-Head20 — robot text probe at L20-L25 (surprise vision rank 2)."""
    result_path = run_probe_text_robot.remote(
        start=20,
        end=25,
        out_name="p_text_robot_L20_25.json",
    )
    print(f"[modal_vla] P-Head20 complete: {result_path}")


@app.local_entrypoint()
def vision_separability_fine():
    """Fine-grained vision sweep around L36-L41 with shifted windows.

    Test 1-layer-shifted windows around L36-L41 to find exact optimum.
    Slices: L33-38, L34-39, L35-40, L36-41, L37-42, L38-43, L39-44, L40-45.
    """
    result_path = run_probe_vision_separability.remote(
        candidate_slices="33-38,34-39,35-40,36-41,37-42,38-43,39-44,40-45",
        num_images=120,
        out_name="p_vision_separability_fine.json",
    )
    print(f"[modal_vla] fine vision sweep complete: {result_path}")


@app.local_entrypoint()
def vision_separability_5L_drop39():
    """Test 5L slice candidates that drop the weak L39."""
    result_path = run_probe_vision_separability.remote(
        candidate_slices="36-40,37-41,36-41,35-41,36-42",
        num_images=120,
        out_name="p_vision_separability_5L.json",
    )
    print(f"[modal_vla] 5L variant sweep complete: {result_path}")


@app.function(
    gpu="H200",
    volumes=VOLUMES,
    timeout=60 * 60 * 3,
)
def run_probe_action_predict(
    candidate_slices: str = "24-29,30-35,36-41,37-41,42-47",
    num_chunks: int = 80,
    action_horizon: int = 10,
    full_chunk: bool = False,
    hidden_dims_csv: str = "",  # comma-separated, e.g. "1024" or "1024,512"
    epochs: int = 100,
    log_curves: bool = False,
    out_name: str = "p_action_predict.json",
) -> str:
    """P2.2 — linear action prediction probe (HIGHEST-LEVERAGE Phase 2 probe).

    LIBERO obs → Gemma vision tower + projector → candidate slice → mean-pool
    → linear layer → predict first FAST+ action token (1024-vocab CE).
    Compares val accuracy across slices. Direct VLA proxy.
    """
    from src.vla.probes.p_action_predict import run as run_probe

    slices = []
    for chunk in candidate_slices.split(","):
        s, e = chunk.split("-")
        slices.append((int(s), int(e)))

    hidden_dims = [int(x) for x in hidden_dims_csv.split(",") if x.strip()] if hidden_dims_csv else None
    out_path = f"{RESULTS_DIR}/p_action_predict/{out_name}"
    run_probe(
        model_dir=GEMMA_DIR,
        out_path=out_path,
        candidate_slices=slices,
        num_chunks=num_chunks,
        action_horizon=action_horizon,
        full_chunk=full_chunk,
        hidden_dims=hidden_dims,
        epochs=epochs,
        log_curves=log_curves,
        device="cuda",
    )
    vol_results.commit()
    return out_path


@app.local_entrypoint()
def action_predict():
    """P2.2 — linear action prediction probe (the direct VLA proxy)."""
    result_path = run_probe_action_predict.remote()
    print(f"[modal_vla] P2.2 complete: {result_path}")


@app.local_entrypoint()
def action_predict_robust():
    """P2.2b — high-sample robust linear action regression (N=500)."""
    result_path = run_probe_action_predict.remote(
        candidate_slices="24-29,30-35,36-41,37-41,42-47",
        num_chunks=500,
        action_horizon=10,
        out_name="p_action_predict_n500.json",
    )
    print(f"[modal_vla] P2.2b N=500 complete: {result_path}")


@app.local_entrypoint()
def chunk_predict():
    """P2.2c — full chunk prediction (70-dim target, 10-step action chunks).

    Tests substrate's representation for FULL action sequence, not just
    immediate next step. Closer to real VLA prediction. Same N=500 setup.
    Fixed seed across slices for apples-to-apples comparison.
    """
    result_path = run_probe_action_predict.remote(
        candidate_slices="24-29,30-35,36-41,37-41,42-47",
        num_chunks=500,
        action_horizon=10,
        full_chunk=True,
        out_name="p_action_predict_chunk_n500.json",
    )
    print(f"[modal_vla] P2.2c full-chunk complete: {result_path}")


@app.local_entrypoint()
def baseline_pilot_smoke():
    """P-Baseline SMOKE TEST — MLP head on top 2 candidate substrates."""
    result_path = run_probe_action_predict.remote(
        candidate_slices="30-35,36-41,24-29",
        num_chunks=500,
        action_horizon=10,
        full_chunk=True,
        hidden_dims_csv="1024",
        epochs=1000,
        log_curves=True,
        out_name="p_baseline_pilot_mlp_h1024_e1000.json",
    )
    print(f"[modal_vla] P-Baseline pilot complete: {result_path}")


@app.local_entrypoint()
def baseline_pilot_replicate():
    """P-Baseline REPLICATION — test L36-L41 failure reproducibility."""
    result_path = run_probe_action_predict.remote(
        candidate_slices="30-35,32-37,34-39,36-41,37-41,38-43,42-47",
        num_chunks=500,
        action_horizon=10,
        full_chunk=True,
        hidden_dims_csv="1024",
        epochs=1000,
        log_curves=True,
        out_name="p_baseline_pilot_replicate.json",
    )
    print(f"[modal_vla] replicate complete: {result_path}")


@app.local_entrypoint()
def baseline_phase3():
    """Phase 3 PROPER — L30-L35 substrate, big MLP, scaled."""
    result_path = run_probe_action_predict.remote(
        candidate_slices="30-35,24-29",
        num_chunks=2000,
        action_horizon=10,
        full_chunk=True,
        hidden_dims_csv="2048,1024",
        epochs=2000,
        log_curves=True,
        out_name="p_baseline_phase3_n2000_mlp.json",
    )
    print(f"[modal_vla] Phase 3 complete: {result_path}")


@app.local_entrypoint()
def baseline_phase3c_multiseed():
    """Phase 3c — multi-seed replication of Phase 3b for confidence intervals."""
    result_path = run_probe_action_predict.remote(
        candidate_slices="30-35,32-37,34-39,36-41,24-29",
        num_chunks=2000,
        action_horizon=10,
        full_chunk=True,
        hidden_dims_csv="1024",
        epochs=1500,
        log_curves=True,
        out_name="p_baseline_phase3c_multiseed.json",
    )
    print(f"[modal_vla] Phase 3c complete: {result_path}")


@app.function(
    gpu="H200",
    volumes=VOLUMES,
    timeout=60 * 60 * 4,
)
def run_train_baseline(
    slice_start: int = 30,
    slice_end: int = 35,
    num_chunks: int = 2000,
    action_horizon: int = 10,
    batch_size: int = 32,
    epochs: int = 200,
    hidden_dim: int = 1024,
    out_name: str = "p_baseline_train.json",
) -> str:
    """P-Baseline trainer — proper batched SGD on L30-L35 substrate."""
    from src.vla.train_baseline import run as run_train

    out_path = f"{RESULTS_DIR}/p_baseline/{out_name}"
    run_train(
        model_dir=GEMMA_DIR,
        out_path=out_path,
        slice_start=slice_start,
        slice_end=slice_end,
        num_chunks=num_chunks,
        action_horizon=action_horizon,
        batch_size=batch_size,
        epochs=epochs,
        hidden_dim=hidden_dim,
        device="cuda",
    )
    vol_results.commit()
    return out_path


@app.local_entrypoint()
def train_baseline_smoke():
    """P-Baseline SMOKE TEST — L30-L35, N=500, 100 epochs, ~$5."""
    result_path = run_train_baseline.remote(
        slice_start=30, slice_end=35,
        num_chunks=500,
        action_horizon=10,
        batch_size=32,
        epochs=100,
        hidden_dim=1024,
        out_name="p_baseline_smoke.json",
    )
    print(f"[modal_vla] P-Baseline smoke complete: {result_path}")


@app.local_entrypoint()
def train_baseline_full():
    """P-Baseline FULL — L30-L35, N=2000, 500 epochs, ~$25-40."""
    result_path = run_train_baseline.remote(
        slice_start=30, slice_end=35,
        num_chunks=2000,
        action_horizon=10,
        batch_size=32,
        epochs=500,
        hidden_dim=1024,
        out_name="p_baseline_full_n2000_e500.json",
    )
    print(f"[modal_vla] P-Baseline full complete: {result_path}")


@app.local_entrypoint()
def train_baseline_paper():
    """P-Baseline at L24-L29 (paper canonical) — direct comparison to L30-L35."""
    result_path = run_train_baseline.remote(
        slice_start=24, slice_end=29,
        num_chunks=2000,
        action_horizon=10,
        batch_size=32,
        epochs=500,
        hidden_dim=1024,
        out_name="p_baseline_paper_L24_29.json",
    )
    print(f"[modal_vla] P-Baseline L24-L29 complete: {result_path}")


@app.local_entrypoint()
def train_baseline_matrix():
    """P-Baseline MATRIX: 4 substrates in parallel via spawn().

    Builds clean P-Baseline (batched SGD, N=2000) comparison across:
      L24-L29 (paper canonical)
      L30-L35 (winner, may be cached from earlier)
      L32-L37 (runner-up)
      L36-L41 (fragile under full-batch MLP — does batched SGD survive?)

    4 GPUs in parallel out of 10 GPU Modal limit.
    """
    slices = [(24, 29), (30, 35), (32, 37), (36, 41)]
    calls = []
    for s, e in slices:
        call = run_train_baseline.spawn(
            slice_start=s, slice_end=e,
            num_chunks=2000,
            action_horizon=10,
            batch_size=32,
            epochs=500,
            hidden_dim=1024,
            out_name=f"p_baseline_matrix_L{s}_{e}.json",
        )
        calls.append((s, e, call))
        print(f"[modal_vla] spawned L{s}-L{e}: {call.object_id}")

    for s, e, call in calls:
        try:
            path = call.get()
            print(f"[modal_vla] L{s}-L{e} done: {path}")
        except Exception as exc:
            print(f"[modal_vla] L{s}-L{e} FAILED: {exc}")


@app.local_entrypoint()
def baseline_phase3d_longer_horizon():
    """Phase 3d — longer action horizon (H=20) on L30-L35 vs L24-L29.

    Tests if L30-L35 substrate advantage generalizes to LONGER prediction
    horizons. Real VLA training often uses H=10-50; testing H=20 verifies
    L30-L35 isn't horizon-specific.
    """
    result_path = run_probe_action_predict.remote(
        candidate_slices="30-35,32-37,24-29",  # winner + runner-up + paper baseline
        num_chunks=2000,
        action_horizon=20,  # 2× pilot horizon
        full_chunk=True,
        hidden_dims_csv="1024",
        epochs=1500,
        log_curves=True,
        out_name="p_baseline_phase3d_h20.json",
    )
    print(f"[modal_vla] Phase 3d (H=20) complete: {result_path}")


@app.local_entrypoint()
def baseline_phase3b():
    """Phase 3b — real-N=2000 with multi-chunk-per-episode loader.

    Fixed: loader now takes ~28 chunks per episode (stride=action_horizon//2)
    instead of one. With 10 tasks × ~50 episodes × ~20 chunks/episode →
    actually 2000+ available chunks.

    Compares L30-L35 vs L24-L29 (paper) at REAL N=2000 with sweet-spot
    MLP capacity (1024 hidden, single layer) and 1500 epochs. Tests if
    data-richer regime shows L30-L35 substrate advantage clearly.
    """
    result_path = run_probe_action_predict.remote(
        candidate_slices="30-35,24-29",
        num_chunks=2000,
        action_horizon=10,
        full_chunk=True,
        hidden_dims_csv="1024",  # sweet-spot capacity from pilots
        epochs=1500,
        log_curves=True,
        out_name="p_baseline_phase3b_realn2000.json",
    )
    print(f"[modal_vla] Phase 3b complete: {result_path}")


@app.local_entrypoint()
def vision_separability_robust():
    """High-fidelity vision separability across top candidates with large sample.

    200 LIBERO images across 10 tasks. Provides tight confidence interval
    on substrate ranking. Top 5 contender slices.
    """
    result_path = run_probe_vision_separability.remote(
        candidate_slices="24-29,30-35,36-41,37-41,42-47",
        num_images=200,
        out_name="p_vision_separability_robust.json",
    )
    print(f"[modal_vla] robust vision sweep complete: {result_path}")
