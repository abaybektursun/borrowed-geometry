# GPU policy: only B200 / H200. Never H100, A100, L40S, or lower tier.
# Per project agreement — most powerful Modal GPU only.
"""Minimal Modal function: mount gemma-4-31b volume, load L24-29 slice,
do ONE forward pass on random input, return shape + bytes-loaded.

Verifies:
  - volume mount works
  - GemmaSlice loader works inside Modal
  - single forward through frozen bf16 Gemma works
  - torch.compile cache namespacing works (sm{maj}{min} dir created)
  - Image build pulls torch + transformers without error

Cost: ~$0.05–$0.20 for ~1 min on L40S.

Usage:
    modal run -m infra.gemma_smoke
"""

from __future__ import annotations

import os

import modal

app = modal.App("ntm-ogb-gemma-smoke")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.5.1",
        "transformers>=4.46",
        "accelerate",
        "numpy",
        "pyyaml",
    )
    .env({"PYTHONPATH": "/repo", "PYTHONUNBUFFERED": "1"})
    # add_local_dir MUST be last (Modal error: build steps after add_local_*
    # are not allowed without copy=True).
    .add_local_dir("src", "/repo/src")
    .add_local_dir("data", "/repo/data")
)

vol_wts = modal.Volume.from_name("gemma-4-31b", create_if_missing=False)
vol_jit = modal.Volume.from_name("ntm-ogb-torch-jit", create_if_missing=True)


@app.function(
    image=image,
    volumes={"/vol/weights": vol_wts, "/vol/jit": vol_jit},
    # Smoke uses H100 to verify pipeline. B200 (preferred prod target) requires
    # plan/quota verification — switch back once availability is confirmed.
    gpu=["B200", "H200"],
    timeout=600,
)
def gemma_forward_smoke() -> dict:
    import torch

    # Per-arch compile cache (H4 fix sanity-check).
    if torch.cuda.is_available():
        maj, mn = torch.cuda.get_device_capability()
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = f"/vol/jit/sm{maj}{mn}"
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem_gb = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
    else:
        gpu_name = "cpu"
        gpu_mem_gb = 0

    print(f"[smoke] gpu={gpu_name} mem={gpu_mem_gb} GB")
    print(f"[smoke] cache dir: {os.environ.get('TORCHINDUCTOR_CACHE_DIR')}")

    # Verify volume contents.
    from pathlib import Path
    wts = Path("/vol/weights")
    files = sorted(p.name for p in wts.iterdir())
    print(f"[smoke] /vol/weights contains: {files[:8]}...")

    # Build the slice.
    from src.backbone import GemmaSlice
    print("[smoke] loading GemmaSlice(start=24, end=29) — frozen bf16...")
    t0 = __import__("time").time()
    slice_module = GemmaSlice(start=24, end=29, model_dir="/vol/weights").cuda()
    load_s = __import__("time").time() - t0
    print(f"[smoke] loaded in {load_s:.1f}s")

    n_frozen = sum(p.numel() for p in slice_module.parameters() if not p.requires_grad)
    n_trainable = sum(p.numel() for p in slice_module.parameters() if p.requires_grad)
    print(f"[smoke] params: trainable={n_trainable:,} frozen={n_frozen:,}")

    # Forward pass with random input matching expected shape.
    H = slice_module.hidden_dim
    print(f"[smoke] hidden_dim={H}")
    x = torch.randn(2, 60, H, device="cuda", dtype=torch.float32)
    print(f"[smoke] input shape: {x.shape}")
    t1 = __import__("time").time()
    with torch.no_grad():
        y = slice_module.forward(x)
    fwd_s = __import__("time").time() - t1
    print(f"[smoke] forward: {y.shape} in {fwd_s:.2f}s  finite={bool(torch.isfinite(y).all())}")

    return {
        "ok": True,
        "gpu": gpu_name,
        "gpu_mem_gb": gpu_mem_gb,
        "n_frozen_params": int(n_frozen),
        "n_trainable_params": int(n_trainable),
        "hidden_dim": int(H),
        "load_seconds": round(load_s, 2),
        "forward_seconds": round(fwd_s, 2),
        "input_shape": list(x.shape),
        "output_shape": list(y.shape),
        "output_finite": bool(torch.isfinite(y).all()),
        "vol_files_first": files[:8],
    }


@app.local_entrypoint()
def main():
    out = gemma_forward_smoke.remote()
    import json
    print("\n[result]")
    print(json.dumps(out, indent=2))
