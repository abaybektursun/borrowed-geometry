"""Modal app — workers + scheduled orchestrator tick.

See research/2026-04-27_modal_infra_plan.md §7.

Run via:
    modal deploy infra/modal_app.py
    modal run -m infra.cli -- submit --config <yaml>
"""

from __future__ import annotations

import os
import time

import modal

APP_NAME = "ntm-frozen-gemma-ogbench"

# ---- image ----
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.5.1",
        "transformers>=4.46",
        "accelerate",
        "bitsandbytes",
        "h5py",
        "pyyaml",
        "numpy",
        "ogbench>=1.2.1",
        "gymnasium",
        "mujoco>=3.1.6",
        "dm_control>=1.0.20",
    )
    .env({"PYTHONPATH": "/repo", "PYTHONUNBUFFERED": "1"})
    # add_local_dir MUST be last in the chain (Modal restriction).
    .add_local_dir("src", "/repo/src")
    .add_local_dir("infra", "/repo/infra")
    .add_local_dir("configs", "/repo/configs")
    .add_local_dir("data", "/repo/data")
)

# ---- volumes ----
# Namespacing: prefixed `ntm-ogb-` so this app's volumes don't collide
# with other agents in the same Modal workspace.
# `gemma-4-31b` is shared/read-only (populated by another agent) — no prefix.
vol_data = modal.Volume.from_name("ntm-ogb-runs-data", create_if_missing=True)
vol_wts  = modal.Volume.from_name("gemma-4-31b", create_if_missing=False)
vol_jit  = modal.Volume.from_name("ntm-ogb-torch-jit", create_if_missing=True)

# HF token: Modal secret named "hf-token" (already exists in workspace).
# Either HF_TOKEN or HUGGINGFACE_TOKEN env var is accepted by huggingface_hub.
hf_secret = modal.Secret.from_name("hf-token")

VOLUMES = {
    "/vol/data":    vol_data,
    "/vol/weights": vol_wts,
    "/vol/jit":     vol_jit,
}

GEMMA_MODEL_DIR = "/vol/weights"  # files at volume root: config.json, model-*.safetensors

app = modal.App(APP_NAME, image=image)

# Toy-task image: torch 2.9 (B200 / sm_100 kernels). Minimal deps —
# src.train only needs torch + yaml.
toy_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.9.0", "pyyaml", "numpy")
    .env({"PYTHONPATH": "/repo", "PYTHONUNBUFFERED": "1"})
    .add_local_dir("src", "/repo/src")
    .add_local_dir("configs", "/repo/configs")
)


# ---- one-time: pull Gemma 4 31B from HF Hub directly into the volume ----
@app.function(
    volumes={"/vol/weights": vol_wts},
    secrets=[hf_secret],
    cpu=2.0,
    timeout=3 * 3600,
)
def download_gemma_to_volume(
    repo_id: str = "google/gemma-4-31B",
    dest_subdir: str = "",
) -> dict:
    """Pull Gemma 4 31B weights from HF Hub directly into the
    ``gemma-4-31b`` Modal volume. Idempotent: skips if already populated.

    NOT NEEDED in this workspace — `gemma-4-31b` volume already contains
    the weights from a prior session. This function exists for future
    workspaces / disaster recovery.

    Storage: ~62 GB for full bf16 model. Volume free tier: 50 GB → may need
    Team plan; alternative is to keep only the layer shards we use.

    Idempotent: if the destination already exists with the expected size,
    skips re-download.
    """
    import os
    from pathlib import Path
    from huggingface_hub import snapshot_download

    token = os.environ.get("HUGGINGFACE_TOKEN") or os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HUGGINGFACE_TOKEN not in env (Modal secret 'huggingface' required)")

    dest = Path("/vol/weights") if not dest_subdir else Path("/vol/weights") / dest_subdir
    if dest.exists() and any(dest.glob("*.safetensors")):
        existing_bytes = sum(p.stat().st_size for p in dest.rglob("*") if p.is_file())
        print(f"[download] skipping — already populated at {dest} ({existing_bytes/1e9:.1f} GB)")
        return {"status": "skipped", "path": str(dest), "bytes": existing_bytes}

    print(f"[download] {repo_id} → {dest}")
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(dest),
        token=token,
        # Skip optional weight formats we don't need (e.g., .bin if .safetensors present)
        allow_patterns=[
            "config.json",
            "tokenizer*",
            "special_tokens_map.json",
            "*.safetensors",
            "*.safetensors.index.json",
        ],
    )
    vol_wts.commit()  # persist
    n_bytes = sum(p.stat().st_size for p in dest.rglob("*") if p.is_file())
    print(f"[download] done — {n_bytes/1e9:.1f} GB in {dest}")
    return {"status": "downloaded", "path": str(dest), "bytes": n_bytes}


# ---- training worker (Phase 1 / 1b / IQL) ----
@app.function(
    volumes=VOLUMES,
    # GPU fallback list — Modal tries each in order. B200 first (fastest),
    # H100 next (proven via smoke), then 80GB tier. Below 80GB, our
    # train_ogbench.py compile may OOM, so we don't include cheaper GPUs
    # at the worker layer; orchestrator-level fallback (hardware.py) is
    # disabled since Modal handles it natively here.
    gpu=["B200", "H100", "H200", "A100-80GB"],
    timeout=24 * 3600,
    retries=0,                  # we own retry policy via orchestrator
)
def train_dt(run_id: str, config_path: str, resume: bool):
    import yaml
    from infra import registry
    from infra.resume import patch_config_paths

    # Worker default cwd is /root/ — switch to /repo so relative paths
    # (configs/..., data/...) resolve against the mounted source tree.
    os.chdir("/repo")

    # H4 fix: namespace torch.inductor cache per GPU arch.
    # Sharing one cache across H100 (sm_90) / B200 (sm_100) etc. forces
    # 3-5 min recompile on every cross-arch fallback.
    import torch
    if torch.cuda.is_available():
        maj, mn = torch.cuda.get_device_capability()
        cache_dir = f"/vol/jit/sm{maj}{mn}"
    else:
        cache_dir = "/vol/jit/cpu"
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = cache_dir

    # Detect actual GPU + record canonical name in registry
    # (Modal's GPU fallback list means we don't know up-front which GPU).
    gpu_short = "unknown"
    if torch.cuda.is_available():
        from infra.hardware import normalize_gpu_name
        gpu_short = normalize_gpu_name(torch.cuda.get_device_name(0))

    registry.update_run(run_id,
                        status="running",
                        started_at=int(time.time()),
                        last_heartbeat=int(time.time()),
                        gpu_allocated=gpu_short,
                        error_msg=None)
    row = registry.get_run(run_id)
    phase = row["phase"] if row is not None else "phase1"
    parent_run_id = row["parent_run_id"] if row is not None else None

    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    cfg = patch_config_paths(
        cfg,
        run_id=run_id,
        phase=phase,
        parent_run_id=parent_run_id,
        gemma_model_dir=GEMMA_MODEL_DIR,
        out_dir_root="/vol/data/runs",
    )

    # Volume commit hook for preemption survival.
    def _post_ckpt():
        vol_data.commit()

    from src.train_ogbench import train  # heavy import deferred
    train(cfg, device="cuda", config_path=config_path,
          resume_run_id=run_id if resume else None,
          run_id=run_id,
          post_ckpt_hook=_post_ckpt)


# ---- IQL training worker (Borrowed Geometry expansion) ----
@app.function(
    volumes=VOLUMES,
    gpu=["B200", "H100", "H200", "A100-80GB"],
    timeout=24 * 3600,
    retries=0,
)
def train_iql(run_id: str, config_path: str, resume: bool = False):
    import yaml
    from infra import registry
    from infra.resume import patch_config_paths

    os.chdir("/repo")
    import torch
    if torch.cuda.is_available():
        maj, mn = torch.cuda.get_device_capability()
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = f"/vol/jit/sm{maj}{mn}"
    else:
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = "/vol/jit/cpu"

    row = registry.get_run(run_id)
    phase = row["phase"] if row is not None else "phase1"
    parent_run_id = row["parent_run_id"] if row is not None else None

    # Early-exit if registry says this run is terminated. Breaks Modal
    # preemption-recovery loop for runs we've manually killed.
    if row is not None and row.get("status") in ("failed", "cancelled", "completed_early"):
        print(f"[train_iql] {run_id} already terminated (status={row.get('status')}), exiting cleanly")
        return None

    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    cfg = patch_config_paths(
        cfg, run_id=run_id, phase=phase, parent_run_id=parent_run_id,
        gemma_model_dir=GEMMA_MODEL_DIR, out_dir_root="/vol/data/runs",
    )

    def _post_ckpt():
        vol_data.commit()

    from src.train_iql_ogbench import train
    train(cfg, device="cuda", config_path=config_path,
          run_id=run_id, post_ckpt_hook=_post_ckpt)


# ---- ES fitness worker (Phase 2) ----
@app.function(
    volumes=VOLUMES,
    gpu=["B200", "H100", "H200", "A100-80GB"],
    timeout=1800,
    retries=0,
)
def es_fitness(run_id: str, generation: int, pop_idx: int, mask_seed: int):
    os.chdir("/repo")
    # H4 fix: per-arch torch.inductor cache.
    import torch
    if torch.cuda.is_available():
        maj, mn = torch.cuda.get_device_capability()
        cache_dir = f"/vol/jit/sm{maj}{mn}"
    else:
        cache_dir = "/vol/jit/cpu"
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = cache_dir
    from infra.es_worker import score_mask
    return score_mask(run_id=run_id, generation=generation,
                      pop_idx=pop_idx, mask_seed=mask_seed)


# ---- scheduled orchestrator ----
@app.function(
    volumes=VOLUMES,
    cpu=1.0,
    timeout=600,
    # schedule=modal.Period(minutes=5),  # disabled 04-29: was respawning killed runs
    retries=0,
)
def orchestrate_tick():
    os.chdir("/repo")
    from infra.orchestrator import tick
    out = tick()
    print(f"[orchestrate_tick] {out}")
    return out


# ---- toy-task worker (Fig 3 baselines: copy / addition / CA via src.train) ----
@app.function(
    image=toy_image,
    volumes={"/vol/data": vol_data, "/vol/jit": vol_jit},
    gpu=["B200", "H100", "H200", "A100-80GB"],
    timeout=6 * 3600,
    retries=0,
)
def train_toy(config_path: str, out_subdir: str):
    """Run src.train (mini_transformer / FRT / LSTM toy baselines).

    Writes results to /vol/data/toy/<out_subdir>/ on the runs-data volume.
    Caller fetches via `modal volume get ntm-ogb-runs-data toy/<out_subdir>`.
    """
    import yaml
    os.chdir("/repo")
    import torch
    if torch.cuda.is_available():
        maj, mn = torch.cuda.get_device_capability()
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = f"/vol/jit/sm{maj}{mn}"

    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    cfg["out_dir"] = f"/vol/data/toy/{out_subdir}"
    os.makedirs(cfg["out_dir"], exist_ok=True)

    from src.train import train as toy_train
    toy_train(cfg, dry_run=False, device="cuda")
    vol_data.commit()
    return {"status": "done", "out_dir": cfg["out_dir"]}
