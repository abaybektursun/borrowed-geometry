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

# ---- image (torch 2.9 + cu128, supports B200 sm_100) ----
# Used for training + B200 inference on ckpts saved by this image.
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1-mesa-dri", "libglx-mesa0", "libegl1", "libglew2.2",
                 "libosmesa6", "ffmpeg")
    .pip_install(
        "torch==2.9.0",
        extra_index_url="https://download.pytorch.org/whl/cu128",
    )
    .pip_install(
        "transformers>=4.55",
        "accelerate",
        "h5py",
        "pyyaml",
        "numpy",
        "ogbench>=1.2.1",
        "gymnasium",
        "mujoco>=3.1.6",
        "dm_control>=1.0.20",
        "imageio",
        "imageio-ffmpeg",
    )
    .env({"PYTHONPATH": "/repo", "PYTHONUNBUFFERED": "1",
          "MUJOCO_GL": "egl"})
    .add_local_dir("src", "/repo/src")
    .add_local_dir("infra", "/repo/infra")
    .add_local_dir("configs", "/repo/configs")
    .add_local_dir("data", "/repo/data")
)

# ---- legacy image (torch 2.5.1) ----
# For loading ckpts saved before the torch 2.9 upgrade (April 29 runs:
# L26 cube s42, NC1 cube s42, L24 scene s42, etc.). bf16 numerics + attention
# kernels differ enough between 2.5.1 and 2.9 that loading old ckpts on the
# new image silently produces 0% success. Old ckpts must be loaded on 2.5.1.
image_legacy = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1-mesa-dri", "libglx-mesa0", "libegl1", "libglew2.2",
                 "libosmesa6", "ffmpeg")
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
        "imageio",
        "imageio-ffmpeg",
    )
    .env({"PYTHONPATH": "/repo", "PYTHONUNBUFFERED": "1",
          "MUJOCO_GL": "egl"})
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


# ---- IQL B200-pinned worker (torch 2.9 + cu128 supports sm_100 natively) ----
@app.function(
    volumes=VOLUMES,
    gpu="B200",
    timeout=24 * 3600,
    retries=0,
)
def train_iql_b200(run_id: str, config_path: str, resume: bool = False):
    return _train_iql_impl(run_id, config_path, resume)


# ---- HIQL training worker (hierarchical IQL with frozen Gemma) ----
@app.function(
    volumes=VOLUMES,
    gpu=["H200", "H100", "B200"],
    timeout=24 * 3600,
    retries=0,
)
def train_hiql(run_id: str, config_path: str, resume: bool = False):
    import yaml
    from infra import registry
    from infra.resume import patch_config_paths

    os.chdir("/repo")
    import torch
    if torch.cuda.is_available():
        maj, mn = torch.cuda.get_device_capability()
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = f"/vol/jit/sm{maj}{mn}"

    row = registry.get_run(run_id)
    phase = row["phase"] if row is not None else "phase4"
    parent_run_id = row["parent_run_id"] if row is not None else None

    if row is not None and row.get("status") in ("failed", "cancelled", "completed_early"):
        print(f"[train_hiql] {run_id} already terminated; exiting cleanly")
        return None

    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    cfg = patch_config_paths(
        cfg, run_id=run_id, phase=phase, parent_run_id=parent_run_id,
        gemma_model_dir=GEMMA_MODEL_DIR, out_dir_root="/vol/data/runs",
    )

    def _post_ckpt():
        vol_data.commit()

    from src.train_hiql_ogbench import train
    train(cfg, device="cuda", config_path=config_path,
          run_id=run_id, post_ckpt_hook=_post_ckpt)


# ---- diagnostic: load ckpt, run evaluate_iql, report success ----
@app.function(
    image=image_legacy,
    volumes=VOLUMES,
    gpu=["H200", "H100"],
    timeout=1800,
    retries=0,
)
def eval_only(run_id: str, config_path: str, num_episodes: int = 20,
              render_each_step: bool = False):
    """Pure inference eval. No render, no video. Diagnoses whether ckpt
    loads correctly by reporting success rate over N OGBench episodes."""
    import os, yaml, torch
    from pathlib import Path
    os.chdir("/repo")
    if torch.cuda.is_available():
        maj, mn = torch.cuda.get_device_capability()
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = f"/vol/jit/sm{maj}{mn}"
    from src.tasks.ogbench_iql_dataset import OGBenchIQLDataset
    from src.agents.gemma_iql import GemmaIQL, IQLConfig
    from src.train_iql_ogbench import evaluate_iql
    from infra.resume import patch_config_paths

    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    cfg = patch_config_paths(
        cfg, run_id=run_id, phase=cfg.get("_phase", "phase2"),
        parent_run_id=None, gemma_model_dir=GEMMA_MODEL_DIR,
        out_dir_root="/vol/data/runs",
    )
    out_dir = Path(cfg["out_dir"])
    ckpt_dir = out_dir / "checkpoints"
    for name in ("best.pt", "last.pt", "final.pt"):
        if (ckpt_dir / name).exists():
            ckpt_path = ckpt_dir / name
            break
    print(f"[eval_only] loading {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cuda", weights_only=False)
    print(f"[eval_only] ckpt iter={ckpt.get('iteration')} trainable_params={len(ckpt['trainable'])}")

    rm = "rgb_array" if render_each_step else None
    dataset = OGBenchIQLDataset(cfg["env"]["dataset"], render_mode=rm)
    iql_cfg = IQLConfig(
        expectile=cfg["train"]["expectile"], discount=cfg["train"]["discount"],
        tau=cfg["train"]["tau"], alpha=cfg["train"]["awr_alpha"],
        randomize_gemma=cfg["train"].get("randomize_gemma", False),
    )
    agent = GemmaIQL(
        state_dim=dataset.state_dim, action_dim=dataset.action_dim,
        goal_dim=dataset.goal_dim, cfg=iql_cfg,
        gemma_start=cfg["backbone"]["start"], gemma_end=cfg["backbone"]["end"],
        model_dir=cfg["backbone"]["model_dir"],
    ).to("cuda")
    if cfg["train"].get("compile_backbone", False):
        from src.optimizations import compile_backbone
        agent.shared_gemma = compile_backbone(agent.shared_gemma)
    print(f"[eval_only] agent built; named_params={sum(1 for _ in agent.named_parameters())}")

    sd = dict(agent.named_parameters())
    matched, missing, extra = 0, [], []
    with torch.no_grad():
        for n, p in ckpt["trainable"].items():
            if n in sd:
                sd[n].data.copy_(p.to("cuda"))
                matched += 1
            else:
                missing.append(n)
    extra = [n for n in sd if n not in ckpt["trainable"]]
    print(f"[eval_only] matched={matched} missing_in_agent={len(missing)} extra_in_agent={len(extra)}")
    diagnostic = {
        "ckpt_trainable_count": len(ckpt["trainable"]),
        "agent_named_param_count": len(sd),
        "matched": matched,
        "missing_count": len(missing),
        "extra_count": len(extra),
        "missing_examples": missing[:8],
        "extra_examples": extra[:8],
        "all_ckpt_keys_first10": list(ckpt["trainable"].keys())[:10],
        "all_agent_keys_first10": list(sd.keys())[:10],
    }

    print(f"[eval_only] running evaluate_iql for {num_episodes} episodes "
          f"(render_each_step={render_each_step})...")
    if render_each_step:
        # Inline copy of evaluate_iql but with env.render() called every step,
        # to test whether render() side-effects degrade success rate.
        import numpy as np
        agent.eval()
        succ_list = []
        ret_list = []
        len_list = []
        for ep in range(num_episodes):
            obs, info = dataset.env.reset(seed=ep * 1000)
            ep_return = 0.0
            success = False
            for t in range(cfg["max_ep_len"]):
                _ = dataset.env.render()  # <-- render side-effect probe
                s = (np.asarray(obs, dtype=np.float32) - dataset.state_mean) / dataset.state_std
                g = (dataset.goal - dataset.goal_mean) / dataset.goal_std
                s_t = torch.from_numpy(s).unsqueeze(0).to("cuda")
                g_t = torch.from_numpy(g.astype(np.float32)).unsqueeze(0).to("cuda")
                a = agent.sample_action(s_t, g_t, deterministic=True)
                a_np = a.squeeze(0).cpu().numpy()
                a_np = np.clip(a_np, dataset.env.action_space.low, dataset.env.action_space.high)
                obs, reward, terminated, truncated, info = dataset.env.step(a_np)
                ep_return += float(reward)
                if isinstance(info, dict) and info.get("success"):
                    success = True
                if terminated or truncated:
                    break
            succ_list.append(1.0 if success else 0.0)
            ret_list.append(ep_return)
            len_list.append(t + 1)
        ev = {
            "success_rate": float(np.mean(succ_list)) * 100.0,
            "success_std": float(np.std(succ_list)) * 100.0,
            "mean_return": float(np.mean(ret_list)),
            "mean_length": float(np.mean(len_list)),
            "all_successes": [float(s) for s in succ_list],
        }
    else:
        ev = evaluate_iql(
            agent, dataset.env,
            state_mean=dataset.state_mean, state_std=dataset.state_std,
            goal_mean=dataset.goal_mean, goal_std=dataset.goal_std,
            goal=dataset.goal,
            num_episodes=num_episodes, max_ep_len=cfg["max_ep_len"],
            device="cuda",
        )
    print(f"[eval_only] success_rate = {ev['success_rate']:.1f}% "
          f"({int(round(ev['success_rate']*num_episodes/100))}/{num_episodes})")
    print(f"[eval_only] mean_return = {ev['mean_return']:.1f}, mean_length = {ev['mean_length']:.0f}")
    return {"eval": ev, "diagnostic": diagnostic}


@app.function(
    image=image_legacy,
    volumes=VOLUMES,
    gpu=["H200", "H100"],
    timeout=4 * 3600,
    retries=0,
)
def record_video_only(run_id: str, config_path: str,
                      num_episodes: int = 8,
                      render_width: int = 720, render_height: int = 720,
                      max_attempts: int = 24,
                      pad_to_steps: int | None = None,
                      final_freeze_frames: int = 30):
    """Load best.pt from a completed run and record video. No training."""
    import os
    os.chdir("/repo")
    os.environ["MUJOCO_GL"] = "egl"
    import yaml, torch
    from pathlib import Path
    from src.tasks.ogbench_iql_dataset import OGBenchIQLDataset
    from src.agents.gemma_iql import GemmaIQL, IQLConfig
    from src.train_iql_ogbench import _record_eval_video
    from infra.resume import patch_config_paths

    if torch.cuda.is_available():
        maj, mn = torch.cuda.get_device_capability()
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = f"/vol/jit/sm{maj}{mn}"

    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    cfg = patch_config_paths(
        cfg, run_id=run_id, phase=cfg.get("_phase", "phase3"),
        parent_run_id=None, gemma_model_dir=GEMMA_MODEL_DIR,
        out_dir_root="/vol/data/runs",
    )
    out_dir = Path(cfg["out_dir"])
    ckpt_dir = out_dir / "checkpoints"
    # Prefer best.pt; fall back to last.pt; then final.pt for older runs
    # that predate best.pt instrumentation.
    ckpt_path = None
    for name in ("best.pt", "last.pt", "final.pt"):
        if (ckpt_dir / name).exists():
            ckpt_path = ckpt_dir / name
            break
    if ckpt_path is None:
        raise FileNotFoundError(f"no best/last/final.pt under {ckpt_dir}")
    print(f"[video_only] loading {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cuda", weights_only=False)
    print(f"[video_only] {ckpt_path.name} iter={ckpt.get('iteration')} "
          f"trainable_params={len(ckpt['trainable'])}")

    # Phase A: env with render_mode=None — even constructing with rgb_array
    # adds gymnasium hooks that perturb state per step. Pure inference only.
    # Phase B (in _record_eval_video) builds its own mujoco.Renderer for replay.
    dataset = OGBenchIQLDataset(cfg["env"]["dataset"], render_mode=None)

    iql_cfg = IQLConfig(
        expectile=cfg["train"]["expectile"], discount=cfg["train"]["discount"],
        tau=cfg["train"]["tau"], alpha=cfg["train"]["awr_alpha"],
        randomize_gemma=cfg["train"].get("randomize_gemma", False),
    )
    agent = GemmaIQL(
        state_dim=dataset.state_dim, action_dim=dataset.action_dim,
        goal_dim=dataset.goal_dim, cfg=iql_cfg,
        gemma_start=cfg["backbone"]["start"], gemma_end=cfg["backbone"]["end"],
        model_dir=cfg["backbone"]["model_dir"],
    ).to("cuda")
    if cfg["train"].get("compile_backbone", False):
        from src.optimizations import compile_backbone
        agent.shared_gemma = compile_backbone(agent.shared_gemma)

    with torch.no_grad():
        sd = dict(agent.named_parameters())
        for n, p in ckpt["trainable"].items():
            if n in sd:
                sd[n].data.copy_(p.to("cuda"))
    print("[video_only] state loaded; recording video")

    video_path = out_dir / "rollouts.mp4"
    _record_eval_video(
        agent, env=dataset.env,
        state_mean=dataset.state_mean, state_std=dataset.state_std,
        goal_mean=dataset.goal_mean, goal_std=dataset.goal_std,
        goal=dataset.goal,
        num_episodes=num_episodes, max_ep_len=cfg["max_ep_len"],
        device="cuda", out_path=video_path,
        render_width=render_width, render_height=render_height,
        max_attempts=max_attempts,
        pad_to_steps=pad_to_steps,
        final_freeze_frames=final_freeze_frames,
    )
    vol_data.commit()
    print(f"[video_only] DONE → {video_path}")


def _train_iql_impl(run_id: str, config_path: str, resume: bool = False):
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


# ---- IQL training worker (Borrowed Geometry expansion) ----
# torch 2.9.0 + cu128 supports B200 (sm_100). B200 first for ~2x speed.
@app.function(
    volumes=VOLUMES,
    gpu=["B200", "H200", "H100", "A100-80GB"],
    timeout=24 * 3600,
    retries=0,
)
def train_iql(run_id: str, config_path: str, resume: bool = False):
    return _train_iql_impl(run_id, config_path, resume)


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
