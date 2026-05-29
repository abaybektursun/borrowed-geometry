# GPU policy: B200 first (newest = most price-efficient per project rule),
# H200 fallback. Never H100/A100/L40S for production reads.
"""Modal app — PaliGemma 2 feature-lineage study.

Harness for research/2026-05-26_paligemma_before_after_interp_spec.md.
This file is the FOUNDATION layer: image, caching volumes, model seeding, and
the G0 entity-verification + model-load smoke. Per-gate experiment code (P1 eval
battery, A1 LoRA transfer, W3/W4/W5) is added when the runbook (§0.1) reaches
that gate — gated builds, never premature.

Design principle: download once, cache everything, recompute never.
    pg-hf-cache    — HF_HOME. All model weights + datasets. Downloaded once.
    pg-activations — harvested activations, content-hash keyed (compute-once).
    pg-results     — metrics, lineage-map rows, interp-object ckpts, manifests, stimuli.
    pg-jit         — torch inductor cache, namespaced per GPU arch (sm{maj}{mn}).

Run:
    modal run -m infra.modal_pg::seed            # one-time: pull weights into cache
    modal run -m infra.modal_pg::verify          # G0: introspect + pin SHAs + manifest
    modal run -m infra.modal_pg::smoke           # load PG2, one forward, confirm shapes
"""
from __future__ import annotations

import json
import os

import modal

from infra.image_base import vla_image_base

APP_NAME = "pg-lineage"

# HuggingFace cache → the pg-hf-cache volume. With HF_HUB_CACHE on the volume,
# from_pretrained resolves from cache automatically — no re-download. HF-xet is
# the current accelerated-download stack (supersedes hf_transfer).
HF_ENV = {
    "HF_HOME": "/cache/hf",
    "HF_HUB_CACHE": "/cache/hf/hub",
    "HF_XET_HIGH_PERFORMANCE": "1",
}

# Lean seed image — downloads only; no torch (don't pull a GPU stack to fetch weights).
seed_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("huggingface_hub==1.16.1")
    .env(HF_ENV)
)

# Research image — full interp stack on the shared latest-stable base
# (torch 2.12.0 / torchvision 0.27.0 / transformers 5.x; PyPI-default torch is
# the cu130 build → Blackwell-ready). Deliberately EXCLUDED:
#   * sae-lens — its transformer-lens==2.16.1 pin conflicts with transformers 5.x
#     (Gemma Scope SAEs are loaded directly; see entities.GEMMA_SCOPE_REPO).
#   * flash-attn — SDPA suffices for Gemma2/PaliGemma2 and no cu130/sm_100 wheel exists.
research_image = (
    vla_image_base()
    .pip_install(
        "huggingface_hub==1.16.1",
        "nnsight==0.7.0",
        "datasets==4.8.5",
        "scikit-learn==1.8.0",
        "scipy==1.17.1",
        "einops==0.8.2",
    )
    .env(HF_ENV)
    # add_local_dir MUST be last (Modal restriction); keeps source edits from
    # invalidating the expensive pip layers above.
    .add_local_dir("infra", "/repo/infra")
)

# Volumes (pg- namespaced so they never collide with other apps in the workspace).
# v1 is correct and safe everywhere; upgrade pg-activations to version=2 once the
# activation file count grows (>50k inodes) — see engineering plan.
vol_hf   = modal.Volume.from_name("pg-hf-cache",    create_if_missing=True)
vol_acts = modal.Volume.from_name("pg-activations", create_if_missing=True)
vol_res  = modal.Volume.from_name("pg-results",     create_if_missing=True)
vol_jit  = modal.Volume.from_name("pg-jit",         create_if_missing=True)

VOLUMES = {
    "/cache/hf":        vol_hf,
    "/vol/activations": vol_acts,
    "/vol/results":     vol_res,
    "/vol/jit":         vol_jit,
}

hf_secret = modal.Secret.from_name("hf-token")
app = modal.App(APP_NAME, secrets=[hf_secret])


def _set_jit_cache() -> None:
    """Per-arch torch.inductor cache. Sharing one cache across B200 (sm_100) and
    H200 (sm_90) forces a multi-minute recompile on every cross-arch fallback."""
    import torch
    if torch.cuda.is_available():
        maj, mn = torch.cuda.get_device_capability()
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = f"/vol/jit/sm{maj}{mn}"


# ---------------------------------------------------------------------------
# One-time seeding — pull weights into the HF cache volume.
# ---------------------------------------------------------------------------

@app.function(image=seed_image, volumes={"/cache/hf": vol_hf}, timeout=3 * 3600, cpu=4.0)
def seed_models(repos: list) -> dict:
    """Download each (repo_id, revision) into the HF cache volume.

    Idempotent: snapshot_download skips files already present, so re-running is
    cheap. Lands in HF_HUB_CACHE → from_pretrained finds it with no re-download.
    """
    from huggingface_hub import snapshot_download

    out = {}
    for repo_id, revision in repos:
        path = snapshot_download(repo_id=repo_id, revision=revision)
        out[repo_id] = path
        print(f"[seed] {repo_id}@{revision or 'main'} → {path}")
    vol_hf.commit()
    return out


# ---------------------------------------------------------------------------
# G0 — entity verification (introspect submodules, pin SHAs, write manifest).
# CPU only: this is config/introspection, not compute.
# ---------------------------------------------------------------------------

@app.function(image=research_image, volumes=VOLUMES, timeout=1800, cpu=4.0)
def verify_entities_remote() -> dict:
    os.chdir("/repo")
    from pathlib import Path

    from infra.pg.entities import verify_entities

    manifest = verify_entities()
    p = Path("/vol/results/manifest/g0_entities.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(manifest, indent=2))
    vol_res.commit()
    print(json.dumps(manifest, indent=2))
    return manifest


# ---------------------------------------------------------------------------
# Model-load smoke — confirm the harness loads PG2 and forwards on Blackwell.
# ---------------------------------------------------------------------------

@app.function(image=research_image, volumes=VOLUMES, gpu=["B200", "H200"], timeout=1800)
def load_smoke() -> dict:
    os.chdir("/repo")
    _set_jit_cache()

    import numpy as np
    import torch
    from PIL import Image
    from transformers import PaliGemmaForConditionalGeneration, PaliGemmaProcessor

    from infra.pg.entities import ENTITIES, resolve_submodule_paths

    repo = ENTITIES["PG"].repo_id
    print(f"[smoke] torch={torch.__version__} gpu={torch.cuda.get_device_name(0)} loading {repo}")
    model = PaliGemmaForConditionalGeneration.from_pretrained(
        repo, torch_dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa",
    ).eval()
    proc = PaliGemmaProcessor.from_pretrained(repo)

    paths = resolve_submodule_paths(model)  # fails loud if a subsystem is missing — G0 contract

    # Cast only pixel_values to bf16 — input_ids must stay integer for embedding lookup.
    img = Image.fromarray(np.full((224, 224, 3), 128, dtype=np.uint8))
    inputs = proc(text="", images=img, return_tensors="pt")
    moved = {}
    for k, v in inputs.items():
        if torch.is_tensor(v):
            v = v.to("cuda")
            if k == "pixel_values":
                v = v.to(torch.bfloat16)
        moved[k] = v

    with torch.inference_mode():
        out = model(**moved, output_hidden_states=True)
    last = out.hidden_states[-1]
    return {
        "ok": True,
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "submodule_paths": paths,
        "last_hidden_shape": list(last.shape),
        "finite": bool(torch.isfinite(last).all()),
    }


# ---------------------------------------------------------------------------
# Local entrypoints.
# ---------------------------------------------------------------------------

@app.local_entrypoint()
def seed(include_10b: bool = False):
    """One-time: download all before/after checkpoints + Gemma Scope into the cache."""
    from infra.pg.entities import ENTITIES, GEMMA_SCOPE_REPO

    repos = [(e.repo_id, e.revision) for k, e in ENTITIES.items()
             if e.repo_id and (include_10b or k != "PG_10b")]
    repos.append((GEMMA_SCOPE_REPO, None))
    print(json.dumps(seed_models.remote(repos), indent=2))


@app.local_entrypoint()
def verify():
    """G0: introspect PG2, pin commit SHAs, write the manifest."""
    print(json.dumps(verify_entities_remote.remote(), indent=2))


@app.local_entrypoint()
def smoke():
    """Load PG2 + one forward on Blackwell; confirm submodules and shapes."""
    print(json.dumps(load_smoke.remote(), indent=2))
