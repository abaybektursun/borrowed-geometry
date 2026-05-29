"""Modal app for borrowed-geometry-compress experiments.

Wraps existing src/train_d4rl.py CLI. No changes to src/.

Three persistent volumes:
  gemma-4-31b      : 60GB of Gemma 4 31B weights (mounted at /models/gemma-4-31B)
  d4rl-data        : walker2d-medium-v2.hdf5 + gemma_stats.pt (mounted at /data)
  compress-results : per-run artifacts under /results/runs/<name>/

Usage:
  modal secret create hf-token HF_TOKEN=hf_...        # one-time
  modal run modal/app.py::seed_gemma                   # one-time, ~30min HF download
  modal run modal/app.py::seed_data                    # one-time, uploads local files
  modal run modal/app.py --config E0_2L_named_walker2d_medium_s42  # single training run
  modal run modal/app.py::fanout_phase1b               # parallel n=3 confirmation
"""
import modal

REPO_LOCAL = "/Users/abaybektursun/projects/borrowed-geometry-distill-stability"

app = modal.App("borrowed-geometry-distill-stability")

image = (
    modal.Image.from_registry("pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime")
    .apt_install("git", "wget", "build-essential")
    .pip_install(
        "transformers>=4.50.0",
        "huggingface_hub",
        "safetensors",
        "accelerate",
        "gymnasium[mujoco]>=1.0.0",
        "h5py",
        "pyyaml",
        "numpy",
        "tqdm",
    )
    .add_local_dir(f"{REPO_LOCAL}/src", "/repo/src")
    .add_local_dir(f"{REPO_LOCAL}/configs", "/repo/configs")
    .add_local_dir(f"{REPO_LOCAL}/scripts", "/repo/scripts")
)

gemma_vol = modal.Volume.from_name("gemma-4-31b", create_if_missing=True)
data_vol = modal.Volume.from_name("d4rl-data", create_if_missing=True)
results_vol = modal.Volume.from_name("compress-results", create_if_missing=True)


def _link_paths():
    """Symlink volume mounts to where train_d4rl.py + configs expect them."""
    import os
    os.makedirs("/home/ubuntu/models", exist_ok=True)
    if not os.path.lexists("/home/ubuntu/models/gemma-4-31B"):
        os.symlink("/models/gemma-4-31B", "/home/ubuntu/models/gemma-4-31B")

    os.makedirs("/repo/data/d4rl", exist_ok=True)
    if not os.path.lexists("/repo/data/d4rl/walker2d-medium-v2.hdf5"):
        os.symlink("/data/walker2d-medium-v2.hdf5", "/repo/data/d4rl/walker2d-medium-v2.hdf5")
    if not os.path.lexists("/repo/data/gemma_stats.pt"):
        os.symlink("/data/gemma_stats.pt", "/repo/data/gemma_stats.pt")

    # Direct run artifacts to the results volume so they persist across container lifetimes.
    if not os.path.lexists("/repo/runs"):
        os.symlink("/results/runs", "/repo/runs")
    os.makedirs("/results/runs", exist_ok=True)


# --- seeding (one-time) ---

@app.function(
    image=image,
    volumes={"/models/gemma-4-31B": gemma_vol},
    timeout=3600,
    secrets=[modal.Secret.from_name("hf-token")],
)
def seed_gemma():
    """Download Gemma 4 31B from HuggingFace into the gemma-4-31b volume."""
    import os
    from huggingface_hub import snapshot_download
    print("downloading google/gemma-4-31B (gated repo) -> /models/gemma-4-31B")
    snapshot_download(
        repo_id="google/gemma-4-31B",
        local_dir="/models/gemma-4-31B",
        token=os.environ["HF_TOKEN"],
    )
    gemma_vol.commit()
    print("committed gemma weights")


@app.function(
    image=image,
    volumes={"/data": data_vol},
    timeout=600,
)
def seed_data_check():
    """Verify required files are present in the d4rl-data volume."""
    import os
    for f in ("walker2d-medium-v2.hdf5", "gemma_stats.pt"):
        path = f"/data/{f}"
        size = os.path.getsize(path) if os.path.exists(path) else None
        print(f"{path}: {size if size else 'MISSING'}")


# --- training ---

@app.function(
    image=image,
    gpu="H100",
    volumes={
        "/models/gemma-4-31B": gemma_vol,
        "/data": data_vol,
        "/results": results_vol,
    },
    timeout=14400,  # 4h
    max_containers=5,  # leave 5 H100s for the other agent in this workspace
)
def train(config_name: str):
    """Run a single training config (file basename without .yaml) on H100.

    Writes runs/<name>/* directly to the results volume via symlink so artifacts
    persist if the container restarts.
    """
    import os
    import subprocess
    _link_paths()
    os.environ["PYTHONPATH"] = "/repo"
    os.environ["PYTHONUNBUFFERED"] = "1"
    os.chdir("/repo")

    config_path = f"configs/{config_name}.yaml"
    print(f"=== train start: {config_name} ===", flush=True)

    subprocess.run(
        ["python", "-u", "-m", "src.train_d4rl", "--config", config_path, "--device", "cuda"],
        check=True,
    )

    results_vol.commit()
    print(f"=== train done: {config_name} ===")


# --- fan-out helpers ---

@app.local_entrypoint()
def main(config: str):
    """Single run: modal run modal/app.py --config E0_3L_named_walker2d_medium_s42"""
    train.remote(config)


@app.local_entrypoint()
def fanout_phase1b():
    """Parallel n=3 confirmation across all 6 E0 variants × {s1337, s2024}.

    Skips configs already running on Modal (e.g. the smoke test). Uses spawn()
    so the entrypoint returns immediately while runs continue in the cloud.
    """
    variants = [
        "E0_5L_walker2d_medium_s1337", "E0_5L_walker2d_medium_s2024",
        "E0_3L_named_walker2d_medium_s1337", "E0_3L_named_walker2d_medium_s2024",
        "E0_2L_named_walker2d_medium_s2024",  # s1337 already running as smoke test
        "E0_1L_27_walker2d_medium_s1337", "E0_1L_27_walker2d_medium_s2024",
        "E0_1L_26_walker2d_medium_s1337", "E0_1L_26_walker2d_medium_s2024",
        "E0_1L_24_walker2d_medium_s1337", "E0_1L_24_walker2d_medium_s2024",
    ]
    print(f"spawning {len(variants)} runs in parallel on H100")
    handles = [train.spawn(v) for v in variants]
    print("spawned. function call ids:")
    for v, h in zip(variants, handles):
        print(f"  {h.object_id}  {v}")


@app.local_entrypoint()
def rerun_1L_24():
    """Re-spawn the cancelled E0_1L_24 pair (s1337, s2024). Uses max_containers=5."""
    variants = [
        "E0_1L_24_walker2d_medium_s1337",
        "E0_1L_24_walker2d_medium_s2024",
    ]
    handles = [train.spawn(v) for v in variants]
    print("spawned 1L_24 pair:")
    for v, h in zip(variants, handles):
        print(f"  {h.object_id}  {v}")


@app.local_entrypoint()
def fanout_phase2():
    """Phase 2 fan-out: NC4 + NC2 + Path A + NC1 + Path B. n=1 s42 each.

    Order: cheap-fast NC2 (student-only) first, teacher-heavy distill later.
    max_containers=5 paces them.
    """
    variants = [
        "NC4_5L_FRT_walker2d_medium_s42",
        "NC2_StudentTx100_walker2d_medium_s42",
        "NC2_StudentTx50_walker2d_medium_s42",
        "D1_5L_StudentTx100_walker2d_medium_s42",
        "D1_5L_StudentTx50_walker2d_medium_s42",
        "NC1_RandTeacher_StudentTx100_walker2d_medium_s42",
        "D1_1L24_StudentTx50_walker2d_medium_s42",
    ]
    handles = [train.spawn(v) for v in variants]
    print(f"spawned {len(variants)} Phase 2 runs (max 5 concurrent):")
    for v, h in zip(variants, handles):
        print(f"  {h.object_id}  {v}")


@app.local_entrypoint()
def fanout_phase2_remaining():
    """Phase 2 minus the two smoke-tested configs already running.

    NC2_StudentTx50 and D1_5L_StudentTx50 were launched standalone for smoke
    test; this fans out the other 5 to fill the parallelism budget.
    """
    variants = [
        "NC4_5L_FRT_walker2d_medium_s42",
        "NC2_StudentTx100_walker2d_medium_s42",
        "D1_5L_StudentTx100_walker2d_medium_s42",
        "NC1_RandTeacher_StudentTx100_walker2d_medium_s42",
        "D1_1L24_StudentTx50_walker2d_medium_s42",
    ]
    handles = [train.spawn(v) for v in variants]
    print(f"spawned {len(variants)} Phase 2 runs (max 5 concurrent):")
    for v, h in zip(variants, handles):
        print(f"  {h.object_id}  {v}")


@app.local_entrypoint()
def fanout_phase2b():
    """4-way aux_alpha sweep with cosine lr decay on D1_5L_StudentTx100."""
    variants = [
        "D1_5L_StudentTx100_cosine_a01_walker2d_medium_s42",
        "D1_5L_StudentTx100_cosine_a03_walker2d_medium_s42",
        "D1_5L_StudentTx100_cosine_a10_walker2d_medium_s42",
        "D1_5L_StudentTx100_cosine_a30_walker2d_medium_s42",
    ]
    handles = [train.spawn(v) for v in variants]
    print(f"spawned {len(variants)} Phase 2b runs:")
    for v, h in zip(variants, handles):
        print(f"  {h.object_id}  {v}")


@app.local_entrypoint()
def fanout_phase2c():
    """Phase 2c: cosine-decay re-runs of NCs + pretrained 5L baseline.

    Tests whether the +3.79 over 6L baseline (from Phase 2b D1_5L_a10) is from
    cosine decay (general) or borrowed geometry (specific). For fair apples-to-
    apples geometry test, Phase 1/Phase 2 NCs need cosine too.
    """
    variants = [
        "E0_5L_cosine_walker2d_medium_s42",                       # pretrained 5L + cosine
        "NC4_5L_FRT_cosine_walker2d_medium_s42",                  # random Gemma 5L + cosine
        "NC2_StudentTx100_cosine_walker2d_medium_s42",            # student-only + cosine
        "NC1_RandTeacher_StudentTx100_cosine_walker2d_medium_s42", # random teacher + cosine
    ]
    handles = [train.spawn(v) for v in variants]
    print(f"spawned {len(variants)} Phase 2c runs:")
    for v, h in zip(variants, handles):
        print(f"  {h.object_id}  {v}")
