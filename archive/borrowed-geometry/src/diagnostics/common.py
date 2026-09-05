"""Shared diagnostics infra — Modal image + slice/agent loaders + sampling.

The destroy-direction probe (infra/modal_destroy.py) shipped first with these
helpers inline; this module is the general, parameterized extraction the
head-ablation spec expects (`common.py`). Reusing the SAME image definition
means Modal reuses the cached build (no new image). Generalized over layer +
checkpoint so each probe loads its own slice (destroy used shared L24; head
ablation uses cube-L26 + scene-L24).

Loader ordering rule (baked in): load the slice (CUDA) BEFORE any mujoco/EGL
OGBench env — EGL-before-CUDA segfaults on B200.
"""

from __future__ import annotations

import os

import modal

# torch 2.12/cu130 (Blackwell) + ogbench — recipe proven by the MPS + destroy
# probes to load this Gemma slice on B200.
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1-mesa-dri", "libglx-mesa0", "libegl1", "libglew2.2",
                 "libosmesa6", "ffmpeg")
    .pip_install("torch==2.12.0", extra_index_url="https://download.pytorch.org/whl/cu130")
    .pip_install(
        "transformers>=4.55", "accelerate", "safetensors", "h5py", "pyyaml",
        "numpy", "ogbench>=1.2.1", "gymnasium", "mujoco>=3.1.6",
        "dm_control>=1.0.20", "imageio", "imageio-ffmpeg",
    )
    .env({
        "PYTHONPATH": "/repo", "PYTHONUNBUFFERED": "1", "MUJOCO_GL": "egl",
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "OGBENCH_DATA_DIR": "/vol/data/ogbench",
        "TORCHINDUCTOR_FX_GRAPH_CACHE": "1",
    })
    .add_local_dir("src", "/repo/src")
    .add_local_dir("infra", "/repo/infra")
    .add_local_dir("configs", "/repo/configs")
    .add_local_dir("data", "/repo/data")
)

vol_data = modal.Volume.from_name("ntm-ogb-runs-data", create_if_missing=True)
vol_wts  = modal.Volume.from_name("gemma-4-31b",       create_if_missing=False)
vol_jit  = modal.Volume.from_name("ntm-ogb-torch-jit", create_if_missing=True)
VOLUMES = {"/vol/data": vol_data, "/vol/weights": vol_wts, "/vol/jit": vol_jit}

OUT_BASE = "/vol/data/diagnostics"


def stage(msg: str) -> None:
    print(f"[stage] {msg}", flush=True)


def arch_guard() -> str:
    """First check — fail loud if not B200 sm_100 with SASS. Returns GPU name."""
    import torch
    assert torch.cuda.is_available(), "no CUDA device"
    cap = torch.cuda.get_device_capability()
    name = torch.cuda.get_device_name(0)
    print(f"[stage] arch-guard: GPU={name} cap={cap} torch={torch.__version__}", flush=True)
    assert cap == (10, 0), f"expected B200 sm_100 (10,0), got {cap} on {name!r}"
    assert "sm_100" in " ".join(torch.cuda.get_arch_list()), "torch wheel lacks sm_100 SASS"
    os.chdir("/repo")
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = f"/vol/jit/sm{cap[0]}{cap[1]}"
    return name


def load_slice(start: int, end: int, dev: str, model_dir: str = "/vol/weights"):
    """Load a frozen Gemma slice [start..end] on CUDA. Call BEFORE any EGL env."""
    from src.backbone import GemmaSlice
    return GemmaSlice(start=start, end=end, model_dir=model_dir).to(dev)


def make_dataset(dataset_name: str):
    """Build an OGBench dataset (creates a mujoco/EGL env — AFTER CUDA is live)."""
    from src.tasks.ogbench_iql_dataset import OGBenchIQLDataset
    return OGBenchIQLDataset(dataset_name)


def build_agent(slice_mod, ds, layer: int, dev: str,
                stats_path: str = "data/gemma_stats.pt"):
    """GemmaIQL shell with the pre-loaded slice injected (randomize=True =>
    cheap random slice, no second disk read; then overwrite with slice_mod)."""
    from src.agents.gemma_iql import GemmaIQL, IQLConfig
    shell = GemmaIQL(
        state_dim=ds.state_dim, action_dim=ds.action_dim, goal_dim=ds.goal_dim,
        cfg=IQLConfig(randomize_gemma=True), gemma_start=layer, gemma_end=layer,
        model_dir="/vol/weights", stats_path=stats_path,
    ).to(dev)
    shell.shared_gemma = slice_mod
    shell.enc_v.gemma = slice_mod
    shell.enc_q.gemma = slice_mod
    shell.enc_pi.gemma = slice_mod
    return shell


def load_heads(shell, ckpt_path: str, dev: str):
    """Load trained V/Q/π heads + projectors from a GemmaIQL checkpoint."""
    import torch
    trn = torch.load(ckpt_path, map_location=dev, weights_only=False)["trainable"]
    _, unexpected = shell.load_state_dict(trn, strict=False)
    assert not unexpected, f"unexpected ckpt keys: {unexpected[:5]}"
    shell.q1_target.load_state_dict(shell.q1_head.state_dict())
    shell.q2_target.load_state_dict(shell.q2_head.state_dict())
    return shell


def make_batch(ds, idx, dev):
    """Build a (states, actions, goals) batch from dataset indices."""
    import numpy as np
    import torch
    s = (ds.observations[idx] - ds.state_mean) / ds.state_std
    g = np.broadcast_to((ds.goal - ds.goal_mean) / ds.goal_std, (len(idx), ds.goal.shape[0]))
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a.astype(np.float32))).to(dev)
    return {"states": t(s), "actions": t(ds.actions[idx]), "goals": t(g)}
