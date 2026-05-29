"""Modal entrypoints for Tier-1 experiments (E1/E2/E4).

E3 is CPU-only; run locally:
    python -m infra.experiments_tier1.e3_permutation_null --trials 10000

For E1/E2/E4, launch in parallel on Modal:

    modal deploy infra/modal_tier1.py
    modal run -m infra.modal_tier1::launch_all

Or fire individual jobs:
    from infra.modal_tier1 import e1_patch
    e1_patch.spawn(task="copy", layer=27, head=28,
                   ckpt_subpath="A7_no_ntm/copy/42/checkpoint.pt")

Volumes (shared with infra/modal_app.py):
    /vol/weights — gemma-4-31b
    /vol/data    — ntm-ogb-runs-data (training checkpoints + experiment outputs)

Outputs land on /vol/data/tier1/{e1,e2,e4}/<exp>.json
"""

from __future__ import annotations

import os
import time

import modal

APP_NAME = "ntm-frozen-gemma-tier1"

# Lightweight image for E1/E2 (supervised tasks — torch + transformers only).
toy_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.9.0",
        "transformers>=4.46",
        "accelerate",
        "h5py",
        "pyyaml",
        "numpy",
    )
    .env({"PYTHONPATH": "/repo", "PYTHONUNBUFFERED": "1"})
    .add_local_dir("src", "/repo/src")
    .add_local_dir("infra", "/repo/infra")
    .add_local_dir("configs", "/repo/configs")
    .add_local_dir("scripts", "/repo/scripts")
    .add_local_dir("data", "/repo/data")
)

# Heavier image for E4 (needs gymnasium / mujoco / ogbench).
heavy_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.9.0",
        "transformers>=4.46",
        "accelerate",
        "h5py",
        "pyyaml",
        "numpy",
        "ogbench>=1.2.1",
        "gymnasium",
        "mujoco>=3.1.6",
        "dm_control>=1.0.20",
    )
    .env({"PYTHONPATH": "/repo", "PYTHONUNBUFFERED": "1"})
    .add_local_dir("src", "/repo/src")
    .add_local_dir("infra", "/repo/infra")
    .add_local_dir("configs", "/repo/configs")
    .add_local_dir("scripts", "/repo/scripts")
    .add_local_dir("data", "/repo/data")
)

vol_data     = modal.Volume.from_name("ntm-ogb-runs-data", create_if_missing=True)
vol_compress = modal.Volume.from_name("compress-results",  create_if_missing=False)
vol_wts      = modal.Volume.from_name("gemma-4-31b",       create_if_missing=False)
vol_d4rl     = modal.Volume.from_name("d4rl-data",         create_if_missing=False)
vol_jit      = modal.Volume.from_name("ntm-ogb-torch-jit", create_if_missing=True)

VOLUMES = {
    "/vol/weights":  vol_wts,
    "/vol/data":     vol_data,
    "/vol/compress": vol_compress,
    "/vol/d4rl":     vol_d4rl,
    "/vol/jit":      vol_jit,
}

app = modal.App(APP_NAME)


# ---------------------------------------------------------------------------
# Supervised-task training (thin variant) — produces ckpts for E1/E2
# ---------------------------------------------------------------------------

@app.function(
    image=toy_image,
    volumes=VOLUMES,
    gpu=["H100", "H200", "A100-80GB"],
    timeout=6 * 3600,
    retries=0,
    max_containers=4,
)
def train_supervised(config_subpath: str, out_subdir: str) -> dict:
    """Train one supervised task (copy/AR/addition/CA R90) on Modal.

    Inputs:
        config_subpath: path under /repo/ (e.g. 'configs/A7_copy_s42.yaml')
        out_subdir:     subdir under /vol/data/toy/ (e.g. 'A7_no_ntm/copy/42')

    Output: /vol/data/toy/<out_subdir>/checkpoint.pt + metrics.json
    """
    import os, yaml
    os.chdir("/repo")
    _set_jit_cache()

    cfg = yaml.safe_load(open(f"/repo/{config_subpath}").read())
    cfg["backbone"]["model_dir"] = "/vol/weights"
    cfg["out_dir"] = f"/vol/data/toy/{out_subdir}"
    os.makedirs(cfg["out_dir"], exist_ok=True)

    from src.train import train
    train(cfg, dry_run=False, device="cuda")
    vol_data.commit()
    return {"status": "done", "out_dir": cfg["out_dir"]}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _set_jit_cache():
    import torch
    if torch.cuda.is_available():
        maj, mn = torch.cuda.get_device_capability()
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = f"/vol/jit/sm{maj}{mn}"


def _patch_cfg_for_modal(cfg: dict) -> dict:
    """Rewrite local paths in cfg to Modal volume / repo paths.

    - backbone.model_dir → /vol/weights (Gemma weights volume)
    - stats_matcher.path → keep relative ('data/...' resolves under /repo/data
      after os.chdir('/repo') because the image bundles `data/` via
      add_local_dir).
    - data_dir (D4RL) → /vol/data/d4rl (writable volume; image data/ is RO)
    """
    if "backbone" in cfg and "model_dir" in cfg["backbone"]:
        cfg["backbone"]["model_dir"] = "/vol/weights"
    if "data_dir" in cfg:
        # D4RL HDF5 files live on the `d4rl-data` volume.
        cfg["data_dir"] = "/vol/d4rl"
    return cfg


# ---------------------------------------------------------------------------
# E1 — activation patching
# ---------------------------------------------------------------------------

@app.function(
    image=toy_image,
    volumes=VOLUMES,
    gpu=["H100", "H200", "A100-80GB"],
    timeout=2 * 3600,
    retries=0,
    max_containers=20,
)
def e1_patch(task: str, ckpt_subpath: str, layer: int, head: int,
             n_pairs: int = 200, length: int = 30,
             out_subpath: str | None = None) -> dict:
    """Run activation patching for one (task, layer, head)."""
    os.chdir("/repo")
    _set_jit_cache()

    from infra.experiments_tier1.e1_activation_patching import (
        run as run_e1, load_cfg_from_ckpt,
    )
    ckpt = f"/vol/data/{ckpt_subpath}"
    cfg = _patch_cfg_for_modal(load_cfg_from_ckpt(ckpt))

    out = f"/vol/data/tier1/e1/{out_subpath or f'{task}_L{layer}.{head}.json'}"
    run_e1(cfg, ckpt, layer, head, n_pairs, length, "cuda", out)
    vol_data.commit()
    return {"task": task, "layer": layer, "head": head, "out": out}


# ---------------------------------------------------------------------------
# E2 — sufficiency test (mask all-but-named-heads)
# ---------------------------------------------------------------------------

@app.function(
    image=toy_image,
    volumes=VOLUMES,
    gpu=["H100", "H200", "A100-80GB"],
    timeout=1 * 3600,
    retries=0,
    max_containers=20,
)
def e2_mask(task: str, ckpt_subpath: str, mode: str,
            named: list | None = None, n_random_trials: int = 5,
            out_subpath: str | None = None) -> dict:
    """Run sufficiency test for one (task, mode)."""
    os.chdir("/repo")
    _set_jit_cache()

    from infra.experiments_tier1.e2_sufficiency_test import (
        run as run_e2, load_cfg_from_ckpt, NAMED4,
    )
    ckpt = f"/vol/data/{ckpt_subpath}"
    cfg = _patch_cfg_for_modal(load_cfg_from_ckpt(ckpt))

    out = f"/vol/data/tier1/e2/{out_subpath or f'{task}_{mode}.json'}"
    named_list = [tuple(x) for x in (named or NAMED4)]
    run_e2(cfg, ckpt, mode, named_list, "cuda", out, n_random_trials)
    vol_data.commit()
    return {"task": task, "mode": mode, "out": out}


# ---------------------------------------------------------------------------
# E4 — cross-modality head ablation (cfg lives inside the ckpt for both
# Walker2d-DT and cube-task1 IQL — no separate yaml needed)
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# M2 — train cube-task1 IQL with FrozenRandomTransformer backbone (NC2 control)
# ---------------------------------------------------------------------------

@app.function(
    image=heavy_image,
    volumes=VOLUMES,
    gpu=["H100", "H200", "A100-80GB"],
    timeout=1 * 3600,
    retries=0,
    max_containers=4,
)
def m3_cube_patching(ckpt_path: str, head: int, n_pairs: int = 200,
                     out_subpath: str | None = None) -> dict:
    """M3 cube-task1 cross-trajectory patching for one head."""
    import os, json, pathlib
    os.chdir("/repo")
    _set_jit_cache()

    from infra.experiments_tier1.m3_cube_patching import run_patching
    out = run_patching(ckpt_path, n_pairs, head, "cuda")
    out_full = f"/vol/data/tier1/m3/{out_subpath or f'cube_L26.{head}.json'}"
    pathlib.Path(out_full).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(out_full).write_text(json.dumps(out, indent=2))
    vol_data.commit()
    return {"out": out_full, "head": head, "R_cos": out["R_cos"], "R_l2": out["R_l2"]}


@app.function(
    image=heavy_image,
    volumes=VOLUMES,
    gpu=["H100", "H200", "A100-80GB"],
    timeout=1 * 3600,
    retries=0,
    max_containers=1,
)
def m_multi_control_stats(ckpt_path: str, out_subpath: str = "m_multi_control_l26.json",
                          n_obs: int = 256) -> dict:
    """Compute per-head attribute statistics for L26 heads on cube data."""
    import os
    os.chdir("/repo")
    _set_jit_cache()

    from infra.experiments_tier1.m_multi_control import compute_head_stats
    out = compute_head_stats(ckpt_path, n_obs, "cuda")
    out_full = f"/vol/data/tier1/m_multi_control/{out_subpath}"
    import json, pathlib
    pathlib.Path(out_full).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(out_full).write_text(json.dumps(out, indent=2))
    vol_data.commit()
    return {"out": out_full, "n_heads": len(out["stats"])}


@app.function(
    image=heavy_image,
    volumes=VOLUMES,
    gpu=["H100", "H200", "A100-80GB"],
    timeout=4 * 3600,
    retries=0,
    max_containers=4,
)
def train_iql_frt(config_subpath: str, out_subdir: str) -> dict:
    """Train cube-task1 IQL with FrozenRandomTransformer backbone (NC2)."""
    import os, yaml
    os.chdir("/repo")
    _set_jit_cache()

    cfg = yaml.safe_load(open(f"/repo/{config_subpath}").read())
    # Patch paths for Modal (model_dir unused with use_frt=True but harmless).
    cfg["backbone"]["model_dir"] = "/vol/weights"
    cfg["stats_matcher"]["path"] = "data/gemma_stats.pt"
    cfg["out_dir"] = f"/vol/data/runs/{out_subdir}"
    os.makedirs(cfg["out_dir"], exist_ok=True)
    os.makedirs(f"{cfg['out_dir']}/checkpoints", exist_ok=True)

    from src.train_iql_ogbench import train
    train(cfg, device="cuda")
    vol_data.commit()
    return {"status": "done", "out_dir": cfg["out_dir"]}


@app.function(
    image=heavy_image,
    volumes=VOLUMES,
    gpu=["H100", "H200", "A100-80GB"],
    timeout=4 * 3600,
    retries=0,
    max_containers=10,
)
def e4_ablate(task: str, ckpt_path: str, kill_heads: list,
              n_eps: int = 30, out_subpath: str | None = None) -> dict:
    """Run cross-modality head ablation for cube-task1 or Walker2d-DT.

    `ckpt_path` is an ABSOLUTE path on a mounted volume (e.g.
    `/vol/data/runs/.../final.pt` or `/vol/compress/runs/.../final.pt`).
    """
    os.chdir("/repo")
    _set_jit_cache()

    import torch
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if "config" in ckpt:
        ckpt["config"] = _patch_cfg_for_modal(ckpt["config"])
        torch.save(ckpt, ckpt_path + ".patched")
        ckpt_path = ckpt_path + ".patched"

    from infra.experiments_tier1.e4_cross_modality_ablation import run as run_e4
    kill = [tuple(x) for x in kill_heads]
    label = "_".join(f"L{L}.{h}" for L, h in kill) or "baseline"
    out = f"/vol/data/tier1/e4/{out_subpath or f'{task}_{label}.json'}"

    run_e4(task, ckpt_path, kill, n_eps, "cuda", out)
    vol_data.commit()
    return {"task": task, "kill_heads": kill_heads, "out": out}


# ---------------------------------------------------------------------------
# Launcher
# ---------------------------------------------------------------------------

# §4.3 named cross-measurement heads
NAMED4 = [(27, 28), (26, 28), (27, 2), (27, 3)]

# Negative-control heads: pick non-named, low-TxtCopy heads in same layers.
# (Layer-matched so layer-norm / per-layer effects are comparable.)
# (L26, h=5) and (L27, h=15) are not in named set; (L26.5)'s TxtCopy is
# not extreme high; verify before running with `e3_permutation_null`-style
# rank lookup if needed.
NEG_CONTROL = [(27, 5), (26, 5), (27, 15), (28, 0)]

# Per-task ckpt subpaths on /vol/data (verify with `modal volume ls`).
# CA R90 has no canonical thin checkpoint locally — listed but skip if
# missing on volume.
TASKS = {
    "copy":     {"ckpt": "A7_no_ntm/copy/42/checkpoint.pt",
                 "ablate": [(27, 28), (26, 28)]},
    "ar":       {"ckpt": "A7_no_ntm/assoc_recall/42/checkpoint.pt",
                 "ablate": [(27, 2)]},
    "addition": {"ckpt": "ADD_A7/42/checkpoint.pt",
                 "ablate": [(27, 28), (27, 3)]},
    # CA R90: needs canonical thin ckpt on volume; user must verify.
    "ca_r90":   {"ckpt": "A7_no_ntm/ca_r90/42/checkpoint.pt",
                 "ablate": [(27, 3)]},
}

# Cross-modality checkpoints (verified on volume 2026-05-08).
CROSS_MODALITY = {
    # cube-task1 IQL, single-layer L26, s1337 seed (60% best-checkpoint per §5).
    "cube_iql":  "/vol/data/runs/phase2__layerab_cube_double_iql_1L26_lr1e4__s1337__20260429T0750Z/checkpoints/final.pt",
    # Walker2d-DT 5L (drops L24, +1.66pt over 6L per §F.1), s42 cosine.
    "walker_dt": "/vol/compress/runs/E0_5L_cosine_walker2d_s42/checkpoints/final.pt",
}


@app.local_entrypoint()
def launch_all(skip_e1: bool = False, skip_e2: bool = False, skip_e4: bool = False):
    """Fan out all Tier-1 jobs in parallel on Modal."""
    handles = []

    if not skip_e1:
        # E1 — activation patching: per-task, ablate the heads that are
        # ablation-critical for that task PLUS one neg-control head.
        for task_name, t in TASKS.items():
            for layer, head in t["ablate"]:
                h = e1_patch.spawn(task=task_name, ckpt_subpath=t["ckpt"],
                                   layer=layer, head=head,
                                   n_pairs=200, length=30)
                handles.append(("e1", f"{task_name}_L{layer}.{head}", h))
            neg_layer, neg_head = NEG_CONTROL[0]
            h = e1_patch.spawn(task=task_name, ckpt_subpath=t["ckpt"],
                               layer=neg_layer, head=neg_head,
                               n_pairs=200, length=30,
                               out_subpath=f"{task_name}_NEG_L{neg_layer}.{neg_head}.json")
            handles.append(("e1_neg", f"{task_name}_NEG", h))

    if not skip_e2:
        # E2 — sufficiency: 5 modes per task.
        for task_name, t in TASKS.items():
            for mode in ["full", "named_only", "named_inverse",
                         "random4_only", "zero_all"]:
                h = e2_mask.spawn(task=task_name, ckpt_subpath=t["ckpt"],
                                  mode=mode, n_random_trials=5)
                handles.append(("e2", f"{task_name}_{mode}", h))

    if not skip_e4:
        # E4 — cross-modality ablation per task.
        for task_name, ckpt in CROSS_MODALITY.items():
            h = e4_ablate.spawn(task=task_name, ckpt_path=ckpt,
                                kill_heads=[], n_eps=30,
                                out_subpath=f"{task_name}_baseline.json")
            handles.append(("e4_baseline", task_name, h))
            for layer, head in NAMED4:
                h = e4_ablate.spawn(task=task_name, ckpt_path=ckpt,
                                    kill_heads=[[layer, head]], n_eps=30)
                handles.append(("e4", f"{task_name}_L{layer}.{head}", h))
            for layer, head in NEG_CONTROL[:2]:
                h = e4_ablate.spawn(task=task_name, ckpt_path=ckpt,
                                    kill_heads=[[layer, head]], n_eps=30,
                                    out_subpath=f"{task_name}_NEG_L{layer}.{head}.json")
                handles.append(("e4_neg", f"{task_name}_L{layer}.{head}", h))

    print(f"Spawned {len(handles)} jobs. Polling for completion...")
    t0 = time.time()
    # No try/except — a job failure halts the launcher with full stack trace.
    # Re-launch surviving jobs by `--skip-e1` etc. flags.
    for label, name, h in handles:
        result = h.get()
        print(f"[{int(time.time()-t0):>5}s]  [{label:<14}] {name}: {result.get('out', result)}")
    print(f"\nAll done in {(time.time()-t0)/60:.1f} min.")
