# GPU policy: only B200 / H200. Never H100, A100, L40S, or lower tier.
# Per project agreement — most powerful Modal GPU only. Newer datacenter
# GPUs are MORE price-efficient at the top end (Modal prices ~proportional
# to perf; older GPUs take longer → total $ higher).
"""Modal app for single-teacher distillation validation (V1 vs V2).

Goal: test whether Procrustes alignment to cached Gemma 4 31B L29 hidden
states improves a SmolVLA-450M student over BC-only fine-tune. Pass/fail
gates the larger dual-teacher program. $170 hard cap.

Two arms:
  V1: SmolVLA-450M, loss = action_mse only
  V2: SmolVLA-450M, loss = action_mse + 0.5 * ds_proc(student_pool, teacher_proj(teacher_pool))

Image: Python 3.12 (lerobot main requires >=3.12), torch 2.6, transformers,
LIBERO/MuJoCo, lerobot[smolvla]. Identical EGL config to modal_libero.

Volumes:
  gemma-4-31b           read  - teacher weights (cache regen if needed)
  ntm-vla-cache         rw    - existing teacher cache (libero_v1_proper)
  ntm-vla-results       rw    - student checkpoints + distill results
  ntm-vla-libero-assets rw    - BDDL task assets (shared with modal_libero)

Pre-flight entrypoints (cheap):
  probe_smolvla          - load SmolVLAPolicy, print architecture
  cache_inspect          - list teacher cache, confirm shapes
  ds_proc_test           - run unit tests from src/distill_losses.py
  eval_random_smoke      - 1 task x 3 episodes random-action sanity
  train_smoke            - V1 200 steps on 100 chunks

Full-run entrypoints:
  train                  - run V1 or V2 (5000 steps, H100, ~3-4h)
  eval                   - sim-eval a checkpoint on LIBERO-Spatial
  train_and_eval         - fanout V1+V2 train then eval (cost gate at $120)
"""
from __future__ import annotations

import modal

from infra.image_base import add_local_repo, vla_image_base

APP_NAME = "ntm-vla-distill"


def distill_image() -> modal.Image:
    """Latest-stable torch + LIBERO/MuJoCo + lerobot[smolvla].

    Layered on vla_image_base (latest stable torch — currently 2.12.0 + tv
    0.27.0). numpy<2 for robosuite 1.4.1 compat.
    """
    return (
        vla_image_base(numpy_constraint="<2")
        .apt_install(
            "git",
            "libegl1", "libgles2", "libglvnd0", "libgl1",
            "libosmesa6", "libglfw3",
            "libglib2.0-0", "libsm6", "libxext6", "libxrender1", "libgomp1",
        )
        .pip_install(
            "imageio",
            "mujoco>=3.1.6",
            "robosuite==1.4.1",
            "gymnasium",
            "gym",
            "bddl",
            "easydict",
            "hydra-core",
            "matplotlib",
            "opencv-python",
            "scipy",
            "tqdm",
            "pyyaml",
            "termcolor",
            "future",
            "peft>=0.10",
            "datasets",
            "sentencepiece",
            "protobuf",
            "tiktoken",
            "einops",
            "jsonlines",
            "draccus",
            "wandb",
            "huggingface_hub[hf_transfer]",
        )
        .run_commands(
            "git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git /opt/libero",
            "cd /opt/libero && pip install --no-deps -e .",
            # Pre-seed libero's config to skip first-import prompt.
            # Editable install + PYTHONPATH works at runtime but at build
            # time the .pth doesn't register; just write the YAML directly.
            "mkdir -p /root/.libero && "
            "printf 'benchmark_root: /opt/libero/libero/libero\\n"
            "bddl_files: /opt/libero/libero/libero/./bddl_files\\n"
            "init_states: /opt/libero/libero/libero/./init_files\\n"
            "datasets: /opt/libero/libero/libero/../datasets\\n"
            "assets: /opt/libero/libero/libero/./assets\\n' "
            "> /root/.libero/config.yaml",
            # --no-deps: lerobot's pyproject pins specific torch version;
            # we own the torch pin via vla_image_base (latest stable).
            "pip install --no-deps "
            "'lerobot[smolvla] @ git+https://github.com/huggingface/lerobot.git@main'",
            # lerobot runtime deps SmolVLA actually touches:
            "pip install 'num2words' 'jsonschema' 'h5py' 'av' "
            "'imageio[ffmpeg]' 'rerun-sdk' || true",
        )
        .env({
            "MUJOCO_GL": "egl",
            "PYOPENGL_PLATFORM": "egl",
            "NVIDIA_DRIVER_CAPABILITIES": "compute,graphics,utility,video",
            "PYTHONPATH": "/repo:/opt/libero",
            "PYTHONUNBUFFERED": "1",
        })
    )

image = add_local_repo(distill_image())

vol_gemma = modal.Volume.from_name("gemma-4-31b", create_if_missing=False)
vol_cache = modal.Volume.from_name("ntm-vla-cache", create_if_missing=True)
vol_results = modal.Volume.from_name("ntm-vla-results", create_if_missing=True)
vol_libero = modal.Volume.from_name("ntm-vla-libero-assets", create_if_missing=True)

VOLUMES = {
    "/vol/weights":       vol_gemma,
    "/vol/cache":         vol_cache,
    "/vol/results":       vol_results,
    "/vol/libero_assets": vol_libero,
}
CACHE_DIR = "/vol/cache/libero_v1_proper"
CACHE_DIR_FULL = "/vol/cache/libero_v1_proper_20k"  # 20K chunks for proper V1'/V2'
RESULTS_ROOT = "/vol/results/quick_validation"
RESULTS_ROOT_FULL = "/vol/results/proper_v1v2"      # V1'/V2' outputs separate from [R45]
RESULTS_ROOT_LIBERO = "/vol/results/libero_refine"  # [R49] V1''/V2'' refine from smolvla_libero
CACHE_DIR_2CAM = "/vol/cache/libero_v1_2cam_20k"     # [R51C] 20K chunks with agent + wrist
RESULTS_ROOT_2CAM = "/vol/results/libero_refine_2cam"  # [R51C] V1'''/V2''' 2-cam re-do
CACHE_DIR_OBJ = "/vol/cache/libero_object_2cam_20k"  # [R59] LIBERO-Object suite
RESULTS_ROOT_OBJ = "/vol/results/libero_object_refine"  # [R59] V1/V2 on object suite

hf_secret = modal.Secret.from_name("hf-token")
app = modal.App(APP_NAME, image=image, secrets=[hf_secret])


# ============================================================================
# Pre-flight #1: SmolVLA load + architecture probe
# ============================================================================

@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 20)
def probe_smolvla() -> dict:
    """Load lerobot/smolvla_base, print architecture, run a single forward.

    Confirms the model loads, identifies named modules so we can hook the
    final hidden state for distillation, and verifies a single LIBERO frame
    forward works end-to-end.
    """
    import torch
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    print(f"[probe] torch={torch.__version__}")
    print(f"[probe] cuda={torch.cuda.is_available()} "
          f"device={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}")

    print("[probe] loading SmolVLAPolicy from lerobot/smolvla_base")
    policy = SmolVLAPolicy.from_pretrained("lerobot/smolvla_base")
    policy.eval()
    policy = policy.to("cuda")

    # Parameter count
    n_params = sum(p.numel() for p in policy.parameters())
    n_train = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    print(f"[probe] params total={n_params/1e6:.1f}M trainable={n_train/1e6:.1f}M")

    # Top-level module map (depth 2)
    print("[probe] top-level modules:")
    for name, mod in policy.named_children():
        sub = [f"{n}={type(m).__name__}" for n, m in mod.named_children()]
        print(f"  {name}: {type(mod).__name__} children=[{', '.join(sub[:8])}{'...' if len(sub)>8 else ''}]")

    # Look for candidate "final hidden state" modules — typically action expert's
    # last transformer block or final layer norm.
    print("[probe] candidate hidden-state hook points:")
    candidates = []
    for name, mod in policy.named_modules():
        kind = type(mod).__name__
        if any(s in kind.lower() for s in ("decoderlayer", "transformerblock",
                                            "expertblock", "actionexpert")):
            candidates.append((name, kind))
    for name, kind in candidates[:30]:
        print(f"  {name}: {kind}")

    # Inspect normalization / config
    if hasattr(policy, "config"):
        cfg = policy.config
        print(f"[probe] config type: {type(cfg).__name__}")
        for attr in sorted(dir(cfg)):
            if attr.startswith("_"):
                continue
            try:
                v = getattr(cfg, attr)
            except Exception:
                continue
            if callable(v):
                continue
            s = repr(v)
            if len(s) < 120 and not isinstance(v, dict):
                print(f"  cfg.{attr} = {s}")

    # Try a dummy training forward via SmolVLAStudent (uses hook).
    print("[probe] attempting dummy training forward via SmolVLAStudent")
    # Override chunk to match our cache (h=10) before init student.
    from src.vla.distill.student import SmolVLAStudent
    student = SmolVLAStudent("lerobot/smolvla_base").to("cuda")
    student.policy.config.chunk_size = 10
    student.policy.config.n_action_steps = 10

    B = 2
    H, W = 256, 256
    image = torch.rand(B, 3, H, W, device="cuda")
    state = torch.zeros(B, 32, device="cuda")
    action = torch.zeros(B, 10, 32, device="cuda")
    action_is_pad = torch.zeros(B, 10, dtype=torch.bool, device="cuda")
    tasks = ["pick up the black bowl"] * B
    lang_ids, lang_mask = student.tokenize_tasks(tasks, "cuda")
    batch = {
        "observation.images.camera1": image,
        "observation.images.camera2": image,
        "observation.images.camera3": image,
        "observation.state": state,
        "action": action,
        "action_is_pad": action_is_pad,
        "observation.language.tokens": lang_ids,
        "observation.language.attention_mask": lang_mask,
        "task": tasks,
    }
    loss, ld, suffix_out = student(batch)
    print(f"[probe] action_loss={loss.item():.4f} "
          f"suffix_out.shape={tuple(suffix_out.shape)} "
          f"suffix_out.dtype={suffix_out.dtype}")
    print(f"[probe] expert_hidden_size={student.expert_hidden_size}")

    # Now test inference path
    print("[probe] attempting select_action")
    inf_lang_ids, inf_lang_mask = student.tokenize_tasks(["pick up the black bowl"], "cuda")
    inf_batch = {
        "observation.images.camera1": image[:1],
        "observation.images.camera2": image[:1],
        "observation.images.camera3": image[:1],
        "observation.state": state[:1],
        "observation.language.tokens": inf_lang_ids,
        "observation.language.attention_mask": inf_lang_mask,
        "task": ["pick up the black bowl"],
    }
    act = student.select_action(inf_batch)
    print(f"[probe] select_action returned: type={type(act).__name__} "
          f"shape={tuple(act.shape) if torch.is_tensor(act) else None}")

    return {
        "params_total": int(n_params),
        "params_trainable": int(n_train),
        "expert_hidden_size": int(student.expert_hidden_size),
        "suffix_out_shape": list(suffix_out.shape),
        "action_out_shape": list(act.shape) if torch.is_tensor(act) else None,
        "n_candidate_hidden_layers": len(candidates),
    }


@app.local_entrypoint()
def probe():
    print(probe_smolvla.remote())


# ============================================================================
# Pre-flight #2: Teacher cache inspection
# ============================================================================

@app.function(volumes=VOLUMES, timeout=60 * 10)
def cache_inspect() -> dict:
    """Verify teacher cache shape + sanity. Look at L29 (slice_start=30)."""
    import json
    from pathlib import Path

    import torch

    p = Path(CACHE_DIR)
    print(f"[cache] dir: {p}")
    if not p.exists():
        print(f"[cache] MISSING. Listing /vol/cache:")
        for child in sorted(Path("/vol/cache").iterdir()):
            print(f"  {child.name}")
        return {"missing": True}

    files = sorted(p.iterdir())
    print(f"[cache] files: {len(files)}")
    for f in files:
        size_mb = f.stat().st_size / 1e6
        print(f"  {f.name}: {size_mb:.1f} MB")

    meta_path = p / "metadata_proper.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        print(f"[cache] metadata: {meta}")

    pre_slice = p / "pre_slice_L29.pt"
    mask = p / "pre_slice_mask_L29.pt"
    img_mask = p / "pre_slice_image_mask_L29.pt"
    txt_mask = p / "pre_slice_text_mask_L29.pt"

    info = {}
    if pre_slice.exists():
        t = torch.load(pre_slice, map_location="cpu", weights_only=False)
        info["pre_slice_L29"] = {
            "shape": list(t.shape), "dtype": str(t.dtype),
            "mean": float(t.float().mean()), "std": float(t.float().std()),
        }
        print(f"[cache] pre_slice_L29 shape={tuple(t.shape)} dtype={t.dtype} "
              f"mean={t.float().mean():.4f} std={t.float().std():.4f}")
    for path, key in [(mask, "mask"), (img_mask, "image_mask"), (txt_mask, "text_mask")]:
        if path.exists():
            t = torch.load(path, map_location="cpu", weights_only=False)
            n_true = int(t.sum().item())
            info[key] = {"shape": list(t.shape), "n_true": n_true,
                         "per_sample_mean": n_true / t.shape[0]}
            print(f"[cache] {key} shape={tuple(t.shape)} n_true_total={n_true} "
                  f"per_sample_mean={n_true/t.shape[0]:.1f}")

    for f in ("actions.pt", "states.pt", "task_indices.pt", "episode_indices.pt"):
        if (p / f).exists():
            t = torch.load(p / f, map_location="cpu", weights_only=False)
            info[f] = {"shape": list(t.shape), "dtype": str(t.dtype)}
            print(f"[cache] {f} shape={tuple(t.shape)} dtype={t.dtype}")
    return info


@app.local_entrypoint()
def inspect():
    print(cache_inspect.remote())


# ============================================================================
# Pre-flight #3: ds_proc unit tests
# ============================================================================

@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 5)
def ds_proc_test() -> dict:
    """Run procrustes_residual + cka_loss unit tests on GPU."""
    import torch

    from src.distill_losses import (
        cka_loss, linear_cka, mse_projection, procrustes_residual,
    )

    device = "cuda"
    torch.manual_seed(0)

    # 1) Identity
    X = torch.randn(256, 128, device=device)
    cka_id = linear_cka(X, X, unbiased=True).item()
    print(f"[test] CKA(X,X) = {cka_id:.4f} (expect ~1)")
    assert cka_id > 0.99

    # 2) Orthogonal CKA invariance
    Q, _ = torch.linalg.qr(torch.randn(128, 128, device=device))
    Y = X @ Q
    cka_orth = linear_cka(X, Y, unbiased=True).item()
    print(f"[test] CKA(X,XQ) = {cka_orth:.4f} (expect ~1)")
    assert cka_orth > 0.99

    # 3) Procrustes identity
    S = torch.randn(512, 64, device=device)
    res_id = procrustes_residual(S, S).item()
    print(f"[test] proc(S,S) = {res_id:.6f} (expect ~0)")
    assert res_id < 1e-4

    # 4) Procrustes orthogonal
    Q2, _ = torch.linalg.qr(torch.randn(64, 64, device=device))
    T_ortho = S @ Q2
    res_orth = procrustes_residual(S, T_ortho).item()
    print(f"[test] proc(S,SQ) = {res_orth:.6f} (expect ~0)")
    assert res_orth < 1e-4

    # 5) Gradient flow
    S = torch.randn(64, 32, requires_grad=True, device=device)
    T = torch.randn(64, 32, device=device)
    loss = procrustes_residual(S, T) + cka_loss(S, T)
    loss.backward()
    print(f"[test] grad flow: |grad|.sum = {S.grad.abs().sum().item():.4f} (expect > 0)")
    assert S.grad.abs().sum() > 0

    print("[test] ALL PASS")
    return {"cka_id": cka_id, "cka_orth": cka_orth,
            "proc_id": res_id, "proc_orth": res_orth, "ok": True}


@app.local_entrypoint()
def ds_proc():
    print(ds_proc_test.remote())


# ============================================================================
# One-shot: cache LIBERO frame images aligned with existing teacher cache.
# Cache was built deterministically via load_libero_chunks(num_chunks=2000,
# action_horizon=10). Re-call with same args → same chunks → images align
# by index.
# ============================================================================

@app.function(volumes=VOLUMES, timeout=60 * 60)
def cache_images_remote(num_chunks: int = 2000, action_horizon: int = 10) -> dict:
    """Save chunk-start frames as images.pt [N, 256, 256, 3] uint8."""
    from pathlib import Path

    import numpy as np
    import torch
    from PIL import Image

    from src.vla.probes.p_action_predict import load_libero_chunks

    out = Path(CACHE_DIR)
    out.mkdir(parents=True, exist_ok=True)
    images_path = out / "images.pt"
    if images_path.exists():
        t = torch.load(images_path, map_location="cpu", weights_only=False)
        print(f"[images] already cached: shape={tuple(t.shape)} dtype={t.dtype}")
        return {"shape": list(t.shape), "skipped": True}

    print(f"[images] streaming {num_chunks} LIBERO chunks (h={action_horizon})")
    chunks = load_libero_chunks(num_chunks=num_chunks, action_horizon=action_horizon)
    print(f"[images] got {len(chunks)} chunks")

    imgs = []
    for c in chunks:
        img = c["image"]
        if isinstance(img, Image.Image):
            arr = np.array(img.convert("RGB"))
        else:
            arr = np.asarray(img)
        if arr.shape[0] != 256 or arr.shape[1] != 256:
            from PIL import Image as PI
            arr = np.array(PI.fromarray(arr).resize((256, 256)))
        imgs.append(arr.astype(np.uint8))
    imgs = np.stack(imgs, axis=0)  # [N, 256, 256, 3]
    t = torch.from_numpy(imgs)
    torch.save(t, images_path)
    print(f"[images] saved {images_path} shape={tuple(t.shape)} dtype={t.dtype}")
    return {"shape": list(t.shape), "dtype": str(t.dtype),
            "size_mb": images_path.stat().st_size / 1e6}


@app.local_entrypoint()
def cache_images():
    print(cache_images_remote.remote())


# ============================================================================
# Pre-flight #5: V1 200-step smoke
# ============================================================================

@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 60)
def train_smoke_remote(arm: str = "V1") -> dict:
    """Run V1 200 steps on 100 chunks. Confirms no crashes, loss decreasing."""
    from src.vla.distill.trainer import train as _train
    return _train(
        arm=arm,
        cache_dir=CACHE_DIR,
        out_dir=f"{RESULTS_ROOT}/smoke",
        n_steps=200,
        batch_size=8,
        val_every=100,
        ckpt_every=100,
        val_size=20,
        n_limit=100,
    )


@app.local_entrypoint()
def train_smoke(arm: str = "V1"):
    print(train_smoke_remote.remote(arm=arm))


# ============================================================================
# Full V1/V2 training runs
# ============================================================================

@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 60 * 6)
def train_remote(arm: str, n_steps: int = 5000) -> dict:
    """Run V1 or V2 full fine-tune. 5000 steps, batch 32, ~3-4h H100."""
    from src.vla.distill.trainer import train as _train
    return _train(
        arm=arm,
        cache_dir=CACHE_DIR,
        out_dir=RESULTS_ROOT,
        n_steps=n_steps,
        batch_size=32,
    )


@app.local_entrypoint()
def run_train(arm: str = "V1", n_steps: int = 5000):
    print(train_remote.remote(arm=arm, n_steps=n_steps))


@app.local_entrypoint()
def train_both(n_steps: int = 5000):
    """Fanout: V1 and V2 in parallel on two H100s."""
    handles = [train_remote.spawn(arm="V1", n_steps=n_steps),
               train_remote.spawn(arm="V2", n_steps=n_steps)]
    results = [h.get() for h in handles]
    print(f"[fanout] V1 done. best={results[0]['best']}")
    print(f"[fanout] V2 done. best={results[1]['best']}")
    return results


# ============================================================================
# Proper V1' vs V2' (post-[R47]):
#   - Full LIBERO-Spatial cache (20K chunks, vs 2000 in [R45])
#   - 20K training steps (vs 5K in [R45])
#   - Normalize shim wired into eval adapter (fixed in policy.py)
#   - Same hyperparams V1' vs V2', only distill_weight differs
# ============================================================================

@app.function(
    gpu=["B200", "H200"], volumes=VOLUMES,
    timeout=60 * 60 * 8,   # cache build can run long; teacher fwd ~0.3-0.5s/chunk
)
def cache_full_remote(num_chunks: int = 20000, action_horizon: int = 10) -> dict:
    """Build 20K-chunk LIBERO-Spatial cache + frame images at CACHE_DIR_FULL."""
    import os, json
    from pathlib import Path
    from src.vla.caching import cache_libero_proper_schema_features

    out = Path(CACHE_DIR_FULL)
    meta_path = out / "metadata_proper.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta.get("num_chunks", 0) >= num_chunks:
            print(f"[cache-full] already populated at {out}: {meta}")
            return {"skipped": True, "meta": meta}

    print(f"[cache-full] building cache at {out} num_chunks={num_chunks}")
    meta = cache_libero_proper_schema_features(
        model_dir="/vol/weights",
        out_dir=str(out),
        slice_start=30,
        num_chunks=num_chunks,
        action_horizon=action_horizon,
    )

    # Cache aligned frame images too (load_libero_chunks is deterministic).
    print(f"[cache-full] caching aligned images")
    import numpy as np, torch
    from PIL import Image
    from src.vla.probes.p_action_predict import load_libero_chunks
    chunks = load_libero_chunks(num_chunks=num_chunks, action_horizon=action_horizon)
    imgs = []
    for c in chunks:
        img = c["image"]
        if isinstance(img, Image.Image):
            arr = np.array(img.convert("RGB"))
        else:
            arr = np.asarray(img)
        if arr.shape[0] != 256 or arr.shape[1] != 256:
            arr = np.array(Image.fromarray(arr).resize((256, 256)))
        imgs.append(arr.astype(np.uint8))
    imgs = np.stack(imgs, axis=0)
    torch.save(torch.from_numpy(imgs), out / "images.pt")
    print(f"[cache-full] saved images.pt shape={imgs.shape}")
    return {"meta": meta, "n_chunks": len(chunks)}


@app.local_entrypoint()
def cache_full(num_chunks: int = 20000):
    print(cache_full_remote.remote(num_chunks=num_chunks))


@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 60 * 8)
def train_full_remote(arm: str, n_steps: int = 20000) -> dict:
    """V1'/V2' fine-tune: 20K steps × bs=32 on full 20K-chunk cache.
    Same seed, same hyperparams; only distill_weight differs.
    """
    # Reload volume so this worker sees cache files written by cache_full_remote.
    vol_cache.reload()
    from src.vla.distill.trainer import train as _train
    return _train(
        arm=arm,
        cache_dir=CACHE_DIR_FULL,
        out_dir=RESULTS_ROOT_FULL,
        n_steps=n_steps,
        batch_size=32,
        lr=5e-5,
        weight_decay=0.01,
        warmup_steps=500,
        distill_weight=0.5,
        val_size=500,
        val_every=1000,
        ckpt_every=2000,
        seed=7,
    )


@app.local_entrypoint()
def run_train_full(arm: str = "V1", n_steps: int = 20000):
    print(train_full_remote.remote(arm=arm, n_steps=n_steps))


@app.local_entrypoint()
def train_full_both(n_steps: int = 20000):
    """V1' + V2' in parallel on two B200s. ~$30 total at 4h each."""
    handles = [train_full_remote.spawn(arm="V1", n_steps=n_steps),
               train_full_remote.spawn(arm="V2", n_steps=n_steps)]
    results = [h.get() for h in handles]
    print(f"[full] V1' done. best={results[0]['best']}")
    print(f"[full] V2' done. best={results[1]['best']}")
    return results


@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 60 * 3)
def eval_full_remote(
    arm: str,
    checkpoint: str = "best_ckpt.pt",
    episodes_per_task: int = 10,
) -> dict:
    """Eval V1'/V2' ckpt on LIBERO-Spatial via the validated normalize-shim adapter."""
    from src.vla.distill.policy import SmolVLADistillPolicy
    from src.vla.eval_libero import run_libero_eval

    ckpt_path = f"{RESULTS_ROOT_FULL}/{arm}/{checkpoint}"
    print(f"[eval-full] {arm} ckpt={ckpt_path}")
    pol = SmolVLADistillPolicy(checkpoint_path=ckpt_path)
    return run_libero_eval(
        policy=pol,
        task_suite_name="libero_spatial",
        num_episodes_per_task=episodes_per_task,
        out_dir=f"{RESULTS_ROOT_FULL}/{arm}/sim_eval",
    )


@app.local_entrypoint()
def run_eval_full(arm: str = "V1", checkpoint: str = "best_ckpt.pt", episodes_per_task: int = 10):
    print(eval_full_remote.remote(
        arm=arm, checkpoint=checkpoint, episodes_per_task=episodes_per_task,
    ))


@app.local_entrypoint()
def eval_full_both(checkpoint: str = "best_ckpt.pt", episodes_per_task: int = 10):
    handles = [eval_full_remote.spawn(arm="V1", checkpoint=checkpoint,
                                      episodes_per_task=episodes_per_task),
               eval_full_remote.spawn(arm="V2", checkpoint=checkpoint,
                                      episodes_per_task=episodes_per_task)]
    results = [h.get() for h in handles]
    for r, name in zip(results, ("V1'", "V2'")):
        succ = r.get("aggregate", {}).get("successes", "?")
        tot  = r.get("aggregate", {}).get("trials", "?")
        print(f"[eval-full] {name}: {succ}/{tot}")
    return results


# ============================================================================
# [R49] V1''/V2'' — distillation refinement on validated smolvla_libero baseline
# ============================================================================
@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 60 * 4)
def train_libero_refine_remote(arm: str, n_steps: int = 8000) -> dict:
    """[R49] V1''/V2'' fine-tune from HuggingFaceVLA/smolvla_libero (63% [R47] baseline).

    Refinement, not from-scratch — lower LR than [R48] to preserve baseline.
    Both arms identical except distill_weight (V1''=0, V2''=0.5).
    """
    vol_cache.reload()
    from src.vla.distill.trainer import train as _train
    return _train(
        arm=arm,
        cache_dir=CACHE_DIR_FULL,
        out_dir=RESULTS_ROOT_LIBERO,
        n_steps=n_steps,
        batch_size=32,
        lr=2e-5,                 # lower than [R48]'s 5e-5 — refinement
        weight_decay=0.01,
        warmup_steps=500,
        distill_weight=0.5,
        val_size=500,
        val_every=1000,
        ckpt_every=2000,
        seed=7,
        student_checkpoint="HuggingFaceVLA/smolvla_libero",
    )


@app.local_entrypoint()
def run_train_libero_refine(arm: str = "V1", n_steps: int = 8000):
    print(train_libero_refine_remote.remote(arm=arm, n_steps=n_steps))


@app.local_entrypoint()
def train_libero_refine_both(n_steps: int = 8000):
    """[R49] V1'' + V2'' in parallel from smolvla_libero. ~$15 total."""
    handles = [train_libero_refine_remote.spawn(arm="V1", n_steps=n_steps),
               train_libero_refine_remote.spawn(arm="V2", n_steps=n_steps)]
    results = [h.get() for h in handles]
    print(f"[libero-refine] V1'' done. best={results[0]['best']}")
    print(f"[libero-refine] V2'' done. best={results[1]['best']}")
    return results


@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 60 * 3)
def eval_libero_refine_remote(
    arm: str,
    checkpoint: str = "best_ckpt.pt",
    episodes_per_task: int = 10,
) -> dict:
    """[R49] eval V1''/V2'' on LIBERO-Spatial via normalize-shim adapter."""
    from src.vla.distill.policy import SmolVLADistillPolicy
    from src.vla.eval_libero import run_libero_eval

    ckpt_path = f"{RESULTS_ROOT_LIBERO}/{arm}/{checkpoint}"
    print(f"[eval-libero-refine] {arm} ckpt={ckpt_path}")
    pol = SmolVLADistillPolicy(checkpoint_path=ckpt_path)
    return run_libero_eval(
        policy=pol,
        task_suite_name="libero_spatial",
        num_episodes_per_task=episodes_per_task,
        out_dir=f"{RESULTS_ROOT_LIBERO}/{arm}/sim_eval",
    )


@app.local_entrypoint()
def run_eval_libero_refine(arm: str = "V1", checkpoint: str = "best_ckpt.pt", episodes_per_task: int = 10):
    print(eval_libero_refine_remote.remote(
        arm=arm, checkpoint=checkpoint, episodes_per_task=episodes_per_task,
    ))


# [R49 sanity] H1 vs H2 distinguisher — eval RAW smolvla_libero through
# SmolVLADistillPolicy with our cached dataset_stats. If ~63% → H1 (recipe
# destroys baseline). If 0% → H2 (adapter/stats override is the bug).
@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 60 * 3)
def sanity_eval_raw_through_distill_adapter(episodes_per_task: int = 10) -> dict:
    import os
    import torch
    from src.vla.distill.data import compute_libero_dataset_stats
    from src.vla.distill.policy import SmolVLADistillPolicy
    from src.vla.distill.student import SmolVLAStudent
    from src.vla.eval_libero import run_libero_eval

    vol_cache.reload()
    stats = compute_libero_dataset_stats(CACHE_DIR_FULL)
    print(f"[sanity-h1h2] computed dataset_stats from {CACHE_DIR_FULL}")

    raw = SmolVLAStudent(
        "HuggingFaceVLA/smolvla_libero", dataset_stats=stats,
        action_dim=7, state_dim=8,
    )
    print(f"[sanity-h1h2] loaded raw smolvla_libero policy")

    out_dir = "/vol/results/sanity_h1h2"
    os.makedirs(out_dir, exist_ok=True)
    fake_ckpt_path = f"{out_dir}/raw_smolvla_libero_with_our_stats.pt"
    torch.save({
        "step": 0,
        "policy": raw.policy.state_dict(),
        "config": {
            "chunk_size": 10,
            "student_checkpoint": "HuggingFaceVLA/smolvla_libero",
        },
        "dataset_stats": stats,
    }, fake_ckpt_path)
    vol_results.commit()
    print(f"[sanity-h1h2] saved fake ckpt {fake_ckpt_path}")

    pol = SmolVLADistillPolicy(checkpoint_path=fake_ckpt_path)
    return run_libero_eval(
        policy=pol,
        task_suite_name="libero_spatial",
        num_episodes_per_task=episodes_per_task,
        out_dir=f"{out_dir}/sim_eval",
    )


@app.local_entrypoint()
def sanity_h1h2(episodes_per_task: int = 10):
    """[R49 sanity] launch H1 vs H2 distinguisher."""
    print(sanity_eval_raw_through_distill_adapter.remote(
        episodes_per_task=episodes_per_task,
    ))


# [R49S follow-up] If sanity_h1h2 = 0%, this confirms stats-override is the bug.
# Same fake ckpt + same adapter, but use_ckpt_stats=False → adapter uses
# smolvla_libero's baked stats. Expected: ~63% (matching [R47]).
@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 60 * 3)
def sanity_h2_baked_stats(episodes_per_task: int = 5) -> dict:
    from src.vla.distill.policy import SmolVLADistillPolicy
    from src.vla.eval_libero import run_libero_eval

    vol_results.reload()
    ckpt_path = "/vol/results/sanity_h1h2/raw_smolvla_libero_with_our_stats.pt"
    print(f"[sanity-h2-baked] loading {ckpt_path} with use_ckpt_stats=False")
    pol = SmolVLADistillPolicy(checkpoint_path=ckpt_path, use_ckpt_stats=False)
    return run_libero_eval(
        policy=pol,
        task_suite_name="libero_spatial",
        num_episodes_per_task=episodes_per_task,
        out_dir="/vol/results/sanity_h2_baked/sim_eval",
    )


@app.local_entrypoint()
def sanity_baked(episodes_per_task: int = 5):
    print(sanity_h2_baked_stats.remote(episodes_per_task=episodes_per_task))


# [R49S3] Re-eval V1''/V2'' with use_ckpt_stats=False (use smolvla_libero's
# baked stats instead of our computed stats). Tests whether the dataset_stats
# override was the ONLY bug for the fine-tuned ckpts (which were trained 1-cam,
# so the 2-cam issue doesn't apply to them).
@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 60 * 3)
def eval_libero_refine_baked_remote(
    arm: str,
    checkpoint: str = "best_ckpt.pt",
    episodes_per_task: int = 5,
) -> dict:
    from src.vla.distill.policy import SmolVLADistillPolicy
    from src.vla.eval_libero import run_libero_eval

    ckpt_path = f"{RESULTS_ROOT_LIBERO}/{arm}/{checkpoint}"
    print(f"[eval-baked] {arm} ckpt={ckpt_path} use_ckpt_stats=False")
    pol = SmolVLADistillPolicy(checkpoint_path=ckpt_path, use_ckpt_stats=False)
    return run_libero_eval(
        policy=pol,
        task_suite_name="libero_spatial",
        num_episodes_per_task=episodes_per_task,
        out_dir=f"{RESULTS_ROOT_LIBERO}/{arm}/sim_eval_baked",
    )


@app.local_entrypoint()
def eval_libero_refine_baked_both(episodes_per_task: int = 5):
    handles = [eval_libero_refine_baked_remote.spawn(arm="V1", episodes_per_task=episodes_per_task),
               eval_libero_refine_baked_remote.spawn(arm="V2", episodes_per_task=episodes_per_task)]
    results = [h.get() for h in handles]
    for r, name in zip(results, ("V1''", "V2''")):
        agg = r.get("aggregate", {})
        succ = agg.get("successes", "?")
        tot  = agg.get("trials", "?")
        print(f"[eval-baked] {name}: {succ}/{tot}")
    return results


# [R50] 2-cam sanity: raw smolvla_libero through FIXED SmolVLADistillPolicy
# (2-cam adapter wired via needs_wrist_image signal). Expected ~50-65% if
# adapter fix is correct.
@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 60 * 3)
def sanity_2cam_raw_remote(episodes_per_task: int = 5) -> dict:
    from src.vla.distill.policy import SmolVLADistillPolicy
    from src.vla.eval_libero import run_libero_eval

    vol_results.reload()
    ckpt_path = "/vol/results/sanity_h1h2/raw_smolvla_libero_with_our_stats.pt"
    print(f"[sanity-2cam] loading {ckpt_path} use_ckpt_stats=False (baked)")
    pol = SmolVLADistillPolicy(checkpoint_path=ckpt_path, use_ckpt_stats=False)
    return run_libero_eval(
        policy=pol,
        task_suite_name="libero_spatial",
        num_episodes_per_task=episodes_per_task,
        out_dir="/vol/results/sanity_2cam/sim_eval",
    )


@app.local_entrypoint()
def sanity_2cam(episodes_per_task: int = 5):
    print(sanity_2cam_raw_remote.remote(episodes_per_task=episodes_per_task))


# [R50v2] Re-eval V1''/V2'' through fixed adapter. Their training was 1-cam
# (image=image2=agent), so set force_single_cam=True. use_ckpt_stats=False
# uses smolvla_libero's baked stats (matches [R47]).
@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 60 * 3)
def eval_libero_refine_fixed_remote(
    arm: str,
    checkpoint: str = "best_ckpt.pt",
    episodes_per_task: int = 5,
) -> dict:
    from src.vla.distill.policy import SmolVLADistillPolicy
    from src.vla.eval_libero import run_libero_eval

    ckpt_path = f"{RESULTS_ROOT_LIBERO}/{arm}/{checkpoint}"
    print(f"[eval-fixed] {arm} ckpt={ckpt_path} use_ckpt_stats=False force_single_cam=True")
    pol = SmolVLADistillPolicy(
        checkpoint_path=ckpt_path, use_ckpt_stats=False, force_single_cam=True,
    )
    return run_libero_eval(
        policy=pol,
        task_suite_name="libero_spatial",
        num_episodes_per_task=episodes_per_task,
        out_dir=f"{RESULTS_ROOT_LIBERO}/{arm}/sim_eval_fixed",
    )


# [R51C-prep] Inspect HF LIBERO datasets for wrist-camera availability.
# Cheap (~$0.05): just lists features dict for known LIBERO HF repos.
@app.function(volumes=VOLUMES, timeout=60 * 10)
def inspect_libero_datasets() -> dict:
    from datasets import load_dataset
    out = {}
    for repo in [
        "lerobot/libero_spatial_image",
        "lerobot/libero_spatial",
        "HuggingFaceVLA/libero",
    ]:
        try:
            ds = load_dataset(repo, split="train", streaming=True)
            first = next(iter(ds))
            keys = sorted(first.keys())
            img_keys = [k for k in keys if "image" in k.lower() or "wrist" in k.lower()]
            out[repo] = {"image_keys": img_keys, "all_keys": keys[:30]}
            print(f"[inspect] {repo}: image_keys={img_keys}")
        except Exception as e:
            out[repo] = {"error": str(e)[:200]}
            print(f"[inspect] {repo}: ERR {e}")
    return out


@app.local_entrypoint()
def inspect_libero():
    import json
    print(json.dumps(inspect_libero_datasets.remote(), indent=2))


# [R51C] Build 2-cam cache: agent + wrist images aligned with teacher hs.
@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 60 * 8)
def cache_2cam_remote(num_chunks: int = 20000, action_horizon: int = 10) -> dict:
    """Build CACHE_DIR_2CAM with both agent and wrist images aligned to teacher cache."""
    import json
    from pathlib import Path
    import numpy as np, torch
    from PIL import Image
    from src.vla.caching import cache_libero_proper_schema_features
    from src.vla.probes.p_action_predict import load_libero_chunks

    out = Path(CACHE_DIR_2CAM)
    meta_path = out / "metadata_proper.json"
    if meta_path.exists() and (out / "wrist_images.pt").exists():
        meta = json.loads(meta_path.read_text())
        print(f"[cache-2cam] already populated: {meta}")
        return {"skipped": True, "meta": meta}

    print(f"[cache-2cam] building cache at {out} num_chunks={num_chunks}")
    meta = cache_libero_proper_schema_features(
        model_dir="/vol/weights",
        out_dir=str(out),
        slice_start=30,
        num_chunks=num_chunks,
        action_horizon=action_horizon,
    )

    print(f"[cache-2cam] caching aligned agent + wrist images")
    chunks = load_libero_chunks(num_chunks=num_chunks, action_horizon=action_horizon)
    agent_imgs, wrist_imgs = [], []
    for c in chunks:
        for key, target in (("image", agent_imgs), ("wrist_image", wrist_imgs)):
            img = c.get(key)
            if isinstance(img, Image.Image):
                arr = np.array(img.convert("RGB"))
            else:
                arr = np.asarray(img) if img is not None else np.zeros((256, 256, 3), dtype=np.uint8)
            if arr.shape[0] != 256 or arr.shape[1] != 256:
                arr = np.array(Image.fromarray(arr).resize((256, 256)))
            target.append(arr.astype(np.uint8))
    agent_arr = np.stack(agent_imgs, axis=0)
    wrist_arr = np.stack(wrist_imgs, axis=0)
    torch.save(torch.from_numpy(agent_arr), out / "images.pt")
    torch.save(torch.from_numpy(wrist_arr), out / "wrist_images.pt")
    vol_cache.commit()
    print(f"[cache-2cam] saved images.pt + wrist_images.pt shape={agent_arr.shape}")
    return {"agent_shape": list(agent_arr.shape), "wrist_shape": list(wrist_arr.shape)}


@app.local_entrypoint()
def cache_2cam(num_chunks: int = 20000):
    print(cache_2cam_remote.remote(num_chunks=num_chunks))


@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 60 * 4)
def train_2cam_remote(arm: str, n_steps: int = 8000) -> dict:
    """[R51C] V1'''/V2''' fine-tune from smolvla_libero with proper agent+wrist."""
    vol_cache.reload()
    from src.vla.distill.trainer import train as _train
    return _train(
        arm=arm,
        cache_dir=CACHE_DIR_2CAM,
        out_dir=RESULTS_ROOT_2CAM,
        n_steps=n_steps,
        batch_size=32,
        lr=2e-5,
        weight_decay=0.01,
        warmup_steps=500,
        distill_weight=0.5,
        val_size=500,
        val_every=1000,
        ckpt_every=2000,
        seed=7,
        student_checkpoint="HuggingFaceVLA/smolvla_libero",
    )


@app.local_entrypoint()
def train_2cam_both(n_steps: int = 8000):
    handles = [train_2cam_remote.spawn(arm="V1", n_steps=n_steps),
               train_2cam_remote.spawn(arm="V2", n_steps=n_steps)]
    results = [h.get() for h in handles]
    print(f"[2cam] V1''' done. best={results[0]['best']}")
    print(f"[2cam] V2''' done. best={results[1]['best']}")
    return results


@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 60 * 3)
def eval_2cam_remote(arm: str, checkpoint: str = "best_ckpt.pt", episodes_per_task: int = 5) -> dict:
    from src.vla.distill.policy import SmolVLADistillPolicy
    from src.vla.eval_libero import run_libero_eval

    ckpt_path = f"{RESULTS_ROOT_2CAM}/{arm}/{checkpoint}"
    print(f"[eval-2cam] {arm} ckpt={ckpt_path} use_ckpt_stats=True (matches 2-cam train)")
    pol = SmolVLADistillPolicy(checkpoint_path=ckpt_path, use_ckpt_stats=True)
    # needs_wrist_image auto-True since 2-cam config
    return run_libero_eval(
        policy=pol,
        task_suite_name="libero_spatial",
        num_episodes_per_task=episodes_per_task,
        out_dir=f"{RESULTS_ROOT_2CAM}/{arm}/sim_eval",
    )


# [R51F] Freeze-backbone fine-tune. Only train action_expert + action heads;
# preserve smolvla_libero's vision/VLM features. Should keep ~63% baseline as floor.
@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 60 * 4)
def train_2cam_freeze_remote(arm: str, n_steps: int = 8000) -> dict:
    vol_cache.reload()
    from src.vla.distill.trainer import train as _train
    return _train(
        arm=arm,
        cache_dir=CACHE_DIR_2CAM,
        out_dir=f"{RESULTS_ROOT_2CAM}_freeze",
        n_steps=n_steps,
        batch_size=32,
        lr=2e-5,
        weight_decay=0.01,
        warmup_steps=500,
        distill_weight=0.5,
        val_size=500,
        val_every=1000,
        ckpt_every=2000,
        seed=7,
        student_checkpoint="HuggingFaceVLA/smolvla_libero",
        freeze_vlm=True,
    )


@app.local_entrypoint()
def train_2cam_freeze_both(n_steps: int = 8000):
    handles = [train_2cam_freeze_remote.spawn(arm="V1", n_steps=n_steps),
               train_2cam_freeze_remote.spawn(arm="V2", n_steps=n_steps)]
    results = [h.get() for h in handles]
    print(f"[2cam-freeze] V1''''' done. best={results[0]['best']}")
    print(f"[2cam-freeze] V2''''' done. best={results[1]['best']}")
    return results


# [R58] Goldilocks LR: lr=5e-6 between [R51C] 2e-5 and [R53] 5e-7. 4K steps.
@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 60 * 4)
def train_2cam_midlr_remote(arm: str, n_steps: int = 4000) -> dict:
    vol_cache.reload()
    from src.vla.distill.trainer import train as _train
    return _train(
        arm=arm,
        cache_dir=CACHE_DIR_2CAM,
        out_dir=f"{RESULTS_ROOT_2CAM}_midlr",
        n_steps=n_steps,
        batch_size=32,
        lr=5e-6,
        weight_decay=0.01,
        warmup_steps=200,
        distill_weight=0.5,
        val_size=500,
        val_every=500,
        ckpt_every=1000,
        seed=7,
        student_checkpoint="HuggingFaceVLA/smolvla_libero",
        freeze_vlm=False,
    )


@app.local_entrypoint()
def train_2cam_midlr_both(n_steps: int = 4000):
    handles = [train_2cam_midlr_remote.spawn(arm="V1", n_steps=n_steps),
               train_2cam_midlr_remote.spawn(arm="V2", n_steps=n_steps)]
    results = [h.get() for h in handles]
    print(f"[2cam-midlr] V1 done. best={results[0]['best']}")
    print(f"[2cam-midlr] V2 done. best={results[1]['best']}")
    return results


@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 60 * 3)
def eval_2cam_midlr_remote(arm: str, episodes_per_task: int = 5) -> dict:
    from src.vla.distill.policy import SmolVLADistillPolicy
    from src.vla.eval_libero import run_libero_eval

    ckpt = f"{RESULTS_ROOT_2CAM}_midlr/{arm}/best_ckpt.pt"
    print(f"[eval-2cam-midlr] {arm}")
    pol = SmolVLADistillPolicy(checkpoint_path=ckpt, use_ckpt_stats=True)
    return run_libero_eval(
        policy=pol, task_suite_name="libero_spatial",
        num_episodes_per_task=episodes_per_task,
        out_dir=f"{RESULTS_ROOT_2CAM}_midlr/{arm}/sim_eval",
    )


# [R59] V18 framing: smolvla_base from scratch, 2-cam, 20K steps. Measure V1-V2 delta.
@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 60 * 6)
def train_2cam_base_remote(arm: str, n_steps: int = 20000) -> dict:
    vol_cache.reload()
    from src.vla.distill.trainer import train as _train
    return _train(
        arm=arm,
        cache_dir=CACHE_DIR_2CAM,
        out_dir=f"{RESULTS_ROOT_2CAM}_basev18",
        n_steps=n_steps,
        batch_size=32,
        lr=5e-5,
        weight_decay=0.01,
        warmup_steps=500,
        distill_weight=0.5,
        val_size=500,
        val_every=2000,
        ckpt_every=2000,
        seed=7,
        student_checkpoint="lerobot/smolvla_base",
        freeze_vlm=False,
    )


@app.local_entrypoint()
def train_2cam_base_both(n_steps: int = 20000):
    handles = [train_2cam_base_remote.spawn(arm="V1", n_steps=n_steps),
               train_2cam_base_remote.spawn(arm="V2", n_steps=n_steps)]
    results = [h.get() for h in handles]
    print(f"[2cam-base] V1 done. best={results[0]['best']}")
    print(f"[2cam-base] V2 done. best={results[1]['best']}")
    return results


@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 60 * 3)
def eval_2cam_base_remote(arm: str, episodes_per_task: int = 5) -> dict:
    from src.vla.distill.policy import SmolVLADistillPolicy
    from src.vla.eval_libero import run_libero_eval

    ckpt = f"{RESULTS_ROOT_2CAM}_basev18/{arm}/best_ckpt.pt"
    print(f"[eval-2cam-base] {arm}")
    pol = SmolVLADistillPolicy(checkpoint_path=ckpt, use_ckpt_stats=True)
    return run_libero_eval(
        policy=pol, task_suite_name="libero_spatial",
        num_episodes_per_task=episodes_per_task,
        out_dir=f"{RESULTS_ROOT_2CAM}_basev18/{arm}/sim_eval",
    )


# [R61] CKA loss: replace Procrustes residual with linear_cka (kernel alignment).
# Procrustes proved trivial in [R60]. CKA measures batch-level kernel structure
# correspondence — not trivially zero because batches differ.
@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 60 * 4)
def train_2cam_cka_remote(
    arm: str, n_steps: int = 12000, shuffle_teacher: bool = False,
) -> dict:
    vol_cache.reload()
    from src.vla.distill.trainer import train as _train
    suffix = "_shuffle" if shuffle_teacher else ""
    return _train(
        arm=arm,
        cache_dir=CACHE_DIR_2CAM,
        out_dir=f"{RESULTS_ROOT_2CAM}_cka{suffix}",
        n_steps=n_steps,
        batch_size=32,
        lr=5e-5,
        weight_decay=0.01,
        warmup_steps=500,
        distill_weight=0.5,
        val_size=500,
        val_every=2000,
        ckpt_every=2000,
        seed=7,
        student_checkpoint="lerobot/smolvla_base",
        freeze_vlm=False,
        distill_loss_type="cka",
        shuffle_teacher=shuffle_teacher,
    )


@app.local_entrypoint()
def train_2cam_cka_both(n_steps: int = 12000):
    handles = [train_2cam_cka_remote.spawn(arm="V1", n_steps=n_steps),
               train_2cam_cka_remote.spawn(arm="V2", n_steps=n_steps)]
    results = [h.get() for h in handles]
    print(f"[cka] V1 done. best={results[0]['best']}")
    print(f"[cka] V2 done. best={results[1]['best']}")
    return results


@app.local_entrypoint()
def train_2cam_cka_shuffle(n_steps: int = 12000):
    """V19-P6 shuffle-test on CKA."""
    handles = [train_2cam_cka_remote.spawn(arm="V2", n_steps=n_steps, shuffle_teacher=True)]
    results = [h.get() for h in handles]
    print(f"[cka-shuffle] V2 done. best={results[0]['best']}")
    return results


@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 60 * 3)
def eval_2cam_cka_remote(arm: str, episodes_per_task: int = 5) -> dict:
    from src.vla.distill.policy import SmolVLADistillPolicy
    from src.vla.eval_libero import run_libero_eval

    ckpt = f"{RESULTS_ROOT_2CAM}_cka/{arm}/best_ckpt.pt"
    print(f"[eval-cka] {arm}")
    pol = SmolVLADistillPolicy(checkpoint_path=ckpt, use_ckpt_stats=True)
    return run_libero_eval(
        policy=pol, task_suite_name="libero_spatial",
        num_episodes_per_task=episodes_per_task,
        out_dir=f"{RESULTS_ROOT_2CAM}_cka/{arm}/sim_eval",
    )


@app.local_entrypoint()
def eval_2cam_cka_v1(episodes_per_task: int = 5):
    print(eval_2cam_cka_remote.remote(arm="V1", episodes_per_task=episodes_per_task))


@app.local_entrypoint()
def eval_2cam_cka_v2(episodes_per_task: int = 5):
    print(eval_2cam_cka_remote.remote(arm="V2", episodes_per_task=episodes_per_task))


# [E7] P0b Sliced GW from-scratch. Pre-reg: V2 (action + 0.5·SGW) sim ≥ V1 (action only) + 5pp.
@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 60 * 4)
def train_2cam_gw_remote(arm: str, n_steps: int = 12000) -> dict:
    vol_cache.reload()
    from src.vla.distill.trainer import train as _train
    return _train(
        arm=arm,
        cache_dir=CACHE_DIR_2CAM,
        out_dir=f"{RESULTS_ROOT_2CAM}_gw",
        n_steps=n_steps,
        batch_size=32,
        lr=5e-5,
        weight_decay=0.01,
        warmup_steps=500,
        distill_weight=0.5,
        val_size=500,
        val_every=2000,
        ckpt_every=2000,
        seed=7,
        student_checkpoint="lerobot/smolvla_base",
        freeze_vlm=False,
        distill_loss_type="gw",
    )


@app.local_entrypoint()
def train_2cam_gw_both(n_steps: int = 12000):
    handles = [train_2cam_gw_remote.spawn(arm="V1", n_steps=n_steps),
               train_2cam_gw_remote.spawn(arm="V2", n_steps=n_steps)]
    results = [h.get() for h in handles]
    print(f"[gw] V1 done. best={results[0]['best']}")
    print(f"[gw] V2 done. best={results[1]['best']}")
    return results


@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 60 * 3)
def eval_2cam_gw_remote(arm: str, episodes_per_task: int = 5) -> dict:
    from src.vla.distill.policy import SmolVLADistillPolicy
    from src.vla.eval_libero import run_libero_eval

    ckpt = f"{RESULTS_ROOT_2CAM}_gw/{arm}/best_ckpt.pt"
    print(f"[eval-gw] {arm}")
    pol = SmolVLADistillPolicy(checkpoint_path=ckpt, use_ckpt_stats=True)
    return run_libero_eval(
        policy=pol, task_suite_name="libero_spatial",
        num_episodes_per_task=episodes_per_task,
        out_dir=f"{RESULTS_ROOT_2CAM}_gw/{arm}/sim_eval",
    )


@app.local_entrypoint()
def eval_2cam_gw_v1(episodes_per_task: int = 5):
    print(eval_2cam_gw_remote.remote(arm="V1", episodes_per_task=episodes_per_task))


@app.local_entrypoint()
def eval_2cam_gw_v2(episodes_per_task: int = 5):
    print(eval_2cam_gw_remote.remote(arm="V2", episodes_per_task=episodes_per_task))


# [E8] Attribute-aux loss (eef_z target). Direct supervision instead of relational.
@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 60 * 4)
def train_2cam_attr_remote(arm: str, n_steps: int = 8000) -> dict:
    vol_cache.reload()
    from src.vla.distill.trainer import train as _train
    return _train(
        arm=arm,
        cache_dir=CACHE_DIR_2CAM,
        out_dir=f"{RESULTS_ROOT_2CAM}_attr",
        n_steps=n_steps,
        batch_size=32,
        lr=5e-5,
        weight_decay=0.01,
        warmup_steps=500,
        distill_weight=0.5,
        val_size=500,
        val_every=2000,
        ckpt_every=2000,
        seed=7,
        student_checkpoint="lerobot/smolvla_base",
        freeze_vlm=False,
        attr_aux=True,
    )


@app.local_entrypoint()
def train_2cam_attr_v2(n_steps: int = 8000):
    print(train_2cam_attr_remote.remote(arm="V2", n_steps=n_steps))


@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 60 * 3)
def eval_2cam_attr_remote(arm: str, episodes_per_task: int = 5) -> dict:
    from src.vla.distill.policy import SmolVLADistillPolicy
    from src.vla.eval_libero import run_libero_eval

    ckpt = f"{RESULTS_ROOT_2CAM}_attr/{arm}/best_ckpt.pt"
    pol = SmolVLADistillPolicy(checkpoint_path=ckpt, use_ckpt_stats=True)
    return run_libero_eval(
        policy=pol, task_suite_name="libero_spatial",
        num_episodes_per_task=episodes_per_task,
        out_dir=f"{RESULTS_ROOT_2CAM}_attr/{arm}/sim_eval",
    )


@app.local_entrypoint()
def eval_2cam_attr_v2(episodes_per_task: int = 5):
    print(eval_2cam_attr_remote.remote(arm="V2", episodes_per_task=episodes_per_task))


# [E9] Train-side positive control — exact smolvla_libero published recipe (BC only).
# Per HF config.json: lr=1e-4, betas=(0.9,0.95), wd=1e-10, grad_clip=10,
# warmup=1000, cosine decay 30K → 2.5e-6. Chunk_size stays 10 (our cache).
# Pre-reg: ≥40% sim → pipeline works, kill-list valid, scale to 100K next.
# <10% sim → pipeline bug, halt all scaling, debug.
@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 60 * 4)
def train_2cam_e9_remote(n_steps: int = 30000) -> dict:
    vol_cache.reload()
    from src.vla.distill.trainer import train as _train
    return _train(
        arm="V1",
        cache_dir=CACHE_DIR_2CAM,
        out_dir=f"{RESULTS_ROOT_2CAM}_e9_recipe",
        n_steps=n_steps,
        batch_size=64,
        lr=1e-4,
        weight_decay=1e-10,
        warmup_steps=1000,
        val_size=500,
        val_every=2000,
        ckpt_every=2000,
        seed=7,
        student_checkpoint="lerobot/smolvla_base",
        freeze_vlm=False,
        beta1=0.9,
        beta2=0.95,
        grad_clip_norm=10.0,
        decay_steps=30000,
        decay_lr=2.5e-6,
    )


@app.local_entrypoint()
def train_2cam_e9(n_steps: int = 30000):
    print(train_2cam_e9_remote.remote(n_steps=n_steps))


@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 60 * 3)
def eval_2cam_e9_remote(episodes_per_task: int = 10) -> dict:
    from src.vla.distill.policy import SmolVLADistillPolicy
    from src.vla.eval_libero import run_libero_eval

    ckpt = f"{RESULTS_ROOT_2CAM}_e9_recipe/V1/best_ckpt.pt"
    pol = SmolVLADistillPolicy(checkpoint_path=ckpt, use_ckpt_stats=True)
    return run_libero_eval(
        policy=pol, task_suite_name="libero_spatial",
        num_episodes_per_task=episodes_per_task,
        out_dir=f"{RESULTS_ROOT_2CAM}_e9_recipe/V1/sim_eval",
    )


@app.local_entrypoint()
def eval_2cam_e9(episodes_per_task: int = 10):
    print(eval_2cam_e9_remote.remote(episodes_per_task=episodes_per_task))


# [E7c] Sliced GW audit — fp32 verified + shuffle test (V19-P6 protocol).
# Cheap insurance against false-kill of GW paradigm.
@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 60 * 4)
def train_2cam_sgw_remote(arm: str, n_steps: int = 8000, shuffle_teacher: bool = False) -> dict:
    vol_cache.reload()
    from src.vla.distill.trainer import train as _train
    suffix = "_shuf" if shuffle_teacher else ""
    return _train(
        arm=arm,
        cache_dir=CACHE_DIR_2CAM,
        out_dir=f"{RESULTS_ROOT_2CAM}_sgw{suffix}",
        n_steps=n_steps,
        batch_size=32,
        lr=5e-5,
        weight_decay=0.01,
        warmup_steps=500,
        distill_weight=0.5,
        val_size=500,
        val_every=2000,
        ckpt_every=2000,
        seed=7,
        student_checkpoint="lerobot/smolvla_base",
        freeze_vlm=False,
        distill_loss_type="sgw",
        shuffle_teacher=shuffle_teacher,
    )


@app.local_entrypoint()
def train_2cam_sgw_both(n_steps: int = 8000):
    """V2 real + V2 shuffle in parallel — V19-P6 audit."""
    handles = [train_2cam_sgw_remote.spawn(arm="V2", n_steps=n_steps, shuffle_teacher=False),
               train_2cam_sgw_remote.spawn(arm="V2", n_steps=n_steps, shuffle_teacher=True)]
    results = [h.get() for h in handles]
    print(f"[sgw-real] best={results[0]['best']}")
    print(f"[sgw-shuf] best={results[1]['best']}")
    return results


# [R62] CKA weight sweep. [R61] showed weight=0.5 over-constrains. Try lower.
@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 60 * 4)
def train_2cam_cka_weight_remote(distill_weight: float = 0.1, n_steps: int = 12000) -> dict:
    vol_cache.reload()
    from src.vla.distill.trainer import train as _train
    tag = f"w{distill_weight:.2f}".replace(".", "p")
    return _train(
        arm="V2",
        cache_dir=CACHE_DIR_2CAM,
        out_dir=f"{RESULTS_ROOT_2CAM}_cka_{tag}",
        n_steps=n_steps,
        batch_size=32,
        lr=5e-5,
        weight_decay=0.01,
        warmup_steps=500,
        distill_weight=distill_weight,
        val_size=500,
        val_every=2000,
        ckpt_every=2000,
        seed=7,
        student_checkpoint="lerobot/smolvla_base",
        freeze_vlm=False,
        distill_loss_type="cka",
    )


@app.local_entrypoint()
def train_2cam_cka_weight_sweep(n_steps: int = 12000):
    """[R62] Sweep distill_weight in {0.05, 0.1, 0.2}. 3 fanout."""
    weights = [0.05, 0.1, 0.2]
    handles = [train_2cam_cka_weight_remote.spawn(distill_weight=w, n_steps=n_steps) for w in weights]
    results = [h.get() for h in handles]
    for r, w in zip(results, weights):
        print(f"[cka-w{w}] V2 done. best={r['best']}")
    return results


@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 60 * 3)
def eval_2cam_cka_weight_remote(distill_weight: float, episodes_per_task: int = 5) -> dict:
    from src.vla.distill.policy import SmolVLADistillPolicy
    from src.vla.eval_libero import run_libero_eval

    tag = f"w{distill_weight:.2f}".replace(".", "p")
    ckpt = f"{RESULTS_ROOT_2CAM}_cka_{tag}/V2/best_ckpt.pt"
    print(f"[eval-cka-w{distill_weight}] ckpt={ckpt}")
    pol = SmolVLADistillPolicy(checkpoint_path=ckpt, use_ckpt_stats=True)
    return run_libero_eval(
        policy=pol, task_suite_name="libero_spatial",
        num_episodes_per_task=episodes_per_task,
        out_dir=f"{RESULTS_ROOT_2CAM}_cka_{tag}/V2/sim_eval",
    )


# [E2] LoRA refinement of smolvla_libero — phase1 spec.
@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 60 * 4)
def train_2cam_lora_remote(n_steps: int = 10000) -> dict:
    vol_cache.reload()
    from src.vla.distill.trainer import train as _train
    return _train(
        arm="V1",  # BC only, no distill
        cache_dir=CACHE_DIR_2CAM,
        out_dir=f"{RESULTS_ROOT_2CAM}_lora",
        n_steps=n_steps,
        batch_size=32,
        lr=5e-5,
        weight_decay=0.01,
        warmup_steps=500,
        distill_weight=0.0,
        val_size=500,
        val_every=2000,
        ckpt_every=2000,
        seed=7,
        student_checkpoint="HuggingFaceVLA/smolvla_libero",
        use_lora=True,
        lora_r=16,
        lora_alpha=32,
        freeze_stats=True,  # use baked stats from pretrained
    )


@app.local_entrypoint()
def train_2cam_lora(n_steps: int = 10000):
    print(train_2cam_lora_remote.remote(n_steps=n_steps))


@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 60 * 3)
def eval_2cam_lora_remote(episodes_per_task: int = 10) -> dict:
    from src.vla.distill.policy import SmolVLADistillPolicy
    from src.vla.eval_libero import run_libero_eval

    ckpt = f"{RESULTS_ROOT_2CAM}_lora/V1/best_ckpt.pt"
    print(f"[eval-lora] ckpt={ckpt}")
    pol = SmolVLADistillPolicy(checkpoint_path=ckpt, use_ckpt_stats=False)
    return run_libero_eval(
        policy=pol, task_suite_name="libero_spatial",
        num_episodes_per_task=episodes_per_task,
        out_dir=f"{RESULTS_ROOT_2CAM}_lora/V1/sim_eval",
    )


@app.local_entrypoint()
def eval_2cam_lora(episodes_per_task: int = 10):
    print(eval_2cam_lora_remote.remote(episodes_per_task=episodes_per_task))


# [E5b] LoRA + explicit per-dim action normalization in training. Per E5 finding:
# SmolVLAPolicy has NO internal Normalize → training was on raw actions →
# rotation dims (std~0.01) had ~1700× less gradient than translations (std~0.6).
# Fix: apply lerobot's preprocessor before policy.forward in trainer (already shipped).
@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 60 * 4)
def train_2cam_lora_e5b_remote(n_steps: int = 10000) -> dict:
    vol_cache.reload()
    from src.vla.distill.trainer import train as _train
    return _train(
        arm="V1",
        cache_dir=CACHE_DIR_2CAM,
        out_dir=f"{RESULTS_ROOT_2CAM}_lora_e5b",
        n_steps=n_steps,
        batch_size=32,
        lr=5e-5,
        weight_decay=0.01,
        warmup_steps=500,
        distill_weight=0.0,
        val_size=500,
        val_every=2000,
        ckpt_every=2000,
        seed=7,
        student_checkpoint="HuggingFaceVLA/smolvla_libero",
        use_lora=True,
        lora_r=16,
        lora_alpha=32,
        freeze_stats=True,
    )


@app.local_entrypoint()
def train_2cam_lora_e5b(n_steps: int = 10000):
    print(train_2cam_lora_e5b_remote.remote(n_steps=n_steps))


@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 60 * 3)
def eval_2cam_lora_e5b_remote(episodes_per_task: int = 10) -> dict:
    from src.vla.distill.policy import SmolVLADistillPolicy
    from src.vla.eval_libero import run_libero_eval

    ckpt = f"{RESULTS_ROOT_2CAM}_lora_e5b/V1/best_ckpt.pt"
    print(f"[eval-lora-e5b] ckpt={ckpt}")
    pol = SmolVLADistillPolicy(checkpoint_path=ckpt, use_ckpt_stats=False)
    return run_libero_eval(
        policy=pol, task_suite_name="libero_spatial",
        num_episodes_per_task=episodes_per_task,
        out_dir=f"{RESULTS_ROOT_2CAM}_lora_e5b/V1/sim_eval",
    )


@app.local_entrypoint()
def eval_2cam_lora_e5b(episodes_per_task: int = 10):
    print(eval_2cam_lora_e5b_remote.remote(episodes_per_task=episodes_per_task))


# ============================================================================
# [ExpA] MPS-regularized refinement of smolvla_libero.
# See research/2026-05-22_expA_mps_refinement_spec.md.
# Every arm reuses the EXACT [E5b] config (LoRA r16/α32 on lm_expert + action
# heads, lr5e-5, wd0.01, warmup500, bs32, freeze_stats, 2-cam cache). The only
# difference between arms is mar_preserve_lambda:
#   Arm 1 (λ=0)  → bc only, reproduces [E5b]'s 0% break.
#   Arm 2 (λ>0)  → bc + λ·MAR-preserve (Gram anchor to frozen smolvla_libero).
# Eval uses use_ckpt_stats=False (published baked stats) — same path as [E5b]
# eval and the [R47] 63.33% positive control.
# ============================================================================
RESULTS_ROOT_EXPA = "/vol/results/libero_expA"


@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 60 * 5)
def expA_train_remote(
    tag: str, mar_preserve_lambda: float = 0.0, n_steps: int = 10000,
) -> dict:
    vol_cache.reload()
    from src.vla.distill.trainer import train as _train
    res = _train(
        arm="V1",
        cache_dir=CACHE_DIR_2CAM,
        out_dir=f"{RESULTS_ROOT_EXPA}/{tag}",
        n_steps=n_steps,
        batch_size=32,
        lr=5e-5,
        weight_decay=0.01,
        warmup_steps=500,
        distill_weight=0.0,
        val_size=500,
        val_every=2000,
        ckpt_every=2000,
        seed=7,
        student_checkpoint="HuggingFaceVLA/smolvla_libero",
        use_lora=True,
        lora_r=16,
        lora_alpha=32,
        freeze_stats=True,
        mar_preserve_lambda=mar_preserve_lambda,
    )
    vol_results.commit()
    return res


@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 60 * 3)
def expA_eval_remote(
    tag: str, checkpoint: str = "best_ckpt.pt", episodes_per_task: int = 10,
) -> dict:
    vol_results.reload()
    from src.vla.distill.policy import SmolVLADistillPolicy
    from src.vla.eval_libero import run_libero_eval
    ckpt = f"{RESULTS_ROOT_EXPA}/{tag}/V1/{checkpoint}"
    print(f"[expA-eval] {tag} ckpt={ckpt} use_ckpt_stats=False")
    pol = SmolVLADistillPolicy(checkpoint_path=ckpt, use_ckpt_stats=False)
    return run_libero_eval(
        policy=pol, task_suite_name="libero_spatial",
        num_episodes_per_task=episodes_per_task,
        out_dir=f"{RESULTS_ROOT_EXPA}/{tag}/V1/sim_eval",
    )


@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 60 * 3)
def expA_arm0_remote(episodes_per_task: int = 10) -> dict:
    """[V34] positive control — raw smolvla_libero through OUR 2-cam harness with
    baked stats (use_ckpt_stats=False), identical eval config to every arm.
    Gate: ≥55% or the harness is broken."""
    vol_results.reload()
    from src.vla.distill.policy import SmolVLADistillPolicy
    from src.vla.eval_libero import run_libero_eval
    ckpt = "/vol/results/sanity_h1h2/raw_smolvla_libero_with_our_stats.pt"
    print(f"[expA-arm0] raw published ckpt={ckpt} use_ckpt_stats=False")
    pol = SmolVLADistillPolicy(checkpoint_path=ckpt, use_ckpt_stats=False)
    return run_libero_eval(
        policy=pol, task_suite_name="libero_spatial",
        num_episodes_per_task=episodes_per_task,
        out_dir=f"{RESULTS_ROOT_EXPA}/arm0/sim_eval",
    )


@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 60)
def expA_shuffle_remote() -> dict:
    """[V19-P6] shuffle gate on the MAR preserve term. No training."""
    vol_cache.reload()
    from src.vla.distill.trainer import mar_shuffle_test
    return mar_shuffle_test(
        cache_dir=CACHE_DIR_2CAM,
        student_checkpoint="HuggingFaceVLA/smolvla_libero",
    )


@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 60)
def expA_perdim_remote(tag: str) -> dict:
    """[V19-P5] per-dim std(predicted)/std(cache) mechanism check on a trained arm."""
    vol_results.reload()
    vol_cache.reload()
    from src.vla.distill.trainer import perdim_audit
    return perdim_audit(
        ckpt_path=f"{RESULTS_ROOT_EXPA}/{tag}/V1/best_ckpt.pt",
        cache_dir=CACHE_DIR_2CAM,
    )


@app.local_entrypoint()
def expA_gates(episodes_per_task: int = 10):
    """Gate 1 (Arm0 positive control ≥55%) + Gate 2 (shuffle test) in parallel."""
    h_arm0 = expA_arm0_remote.spawn(episodes_per_task=episodes_per_task)
    h_shuf = expA_shuffle_remote.spawn()
    shuf = h_shuf.get()
    arm0 = h_arm0.get()
    print(f"[expA-gates] SHUFFLE: {shuf}")
    print(f"[expA-gates] ARM0 positive control: "
          f"{arm0.get('total_successes')}/{arm0.get('total_trials')} = "
          f"{arm0.get('total_success_rate'):.2%}")


@app.local_entrypoint()
def expA_train_arms(n_steps: int = 10000):
    """Arm1 (λ=0) + Arm2 λ-sweep {0.5, 2.0, 10.0} in parallel."""
    jobs = {"arm1": 0.0, "arm2_l0p5": 0.5, "arm2_l2p0": 2.0, "arm2_l10": 10.0}
    handles = {
        tag: expA_train_remote.spawn(
            tag=tag, mar_preserve_lambda=lam, n_steps=n_steps,
        )
        for tag, lam in jobs.items()
    }
    for tag, h in handles.items():
        r = h.get()
        print(f"[expA-train] {tag}: best_val={r['best']['val_action_loss']:.4f} "
              f"@step {r['best']['step']} lora_l2={r.get('lora_param_l2', -1):.3f}")


@app.local_entrypoint()
def expA_eval_arms(episodes_per_task: int = 10):
    tags = ["arm1", "arm2_l0p5", "arm2_l2p0", "arm2_l10"]
    handles = {
        tag: expA_eval_remote.spawn(tag=tag, episodes_per_task=episodes_per_task)
        for tag in tags
    }
    for tag, h in handles.items():
        r = h.get()
        print(f"[expA-eval] {tag}: "
              f"{r.get('total_successes')}/{r.get('total_trials')} = "
              f"{r.get('total_success_rate'):.2%}")


@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 60)
def expA_frozen_val_remote(val_size: int = 500) -> dict:
    """TRAINING positive control — frozen published smolvla_libero BC val loss on
    OUR 18K val split, no training. Data-wall vs pipeline-bug disambiguator."""
    vol_cache.reload()
    from src.vla.distill.trainer import frozen_val
    return frozen_val(
        cache_dir=CACHE_DIR_2CAM,
        student_checkpoint="HuggingFaceVLA/smolvla_libero",
        val_size=val_size,
    )


@app.local_entrypoint()
def expA_frozen_val(val_size: int = 500):
    print(expA_frozen_val_remote.remote(val_size=val_size))


@app.local_entrypoint()
def expA_perdim(tag: str):
    print(expA_perdim_remote.remote(tag=tag))


@app.local_entrypoint()
def expA_perdim_arms():
    """[V19-P5] per-dim mechanism check on Arm1 + the λ-sweep (parallel)."""
    tags = ["arm1", "arm2_l0p5", "arm2_l2p0", "arm2_l10"]
    handles = {tag: expA_perdim_remote.spawn(tag=tag) for tag in tags}
    for tag, h in handles.items():
        r = h.get()
        print(f"[expA-perdim] {tag}: ratio_per_dim={[f'{v:.2f}' for v in r['ratio_per_dim']]}")


# [P0a Stage 1] Arditi-style 1D direction probe — does Gemma 4 L29 carry
# linear-readable manipulation features (gripper_open)?
@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 30)
def probe_p0a_stage1() -> dict:
    """Linear probe gripper_open from cached Gemma 4 L29 hidden states.
    Pass: ≥80% real / ~50% shuffled."""
    import numpy as np
    import torch
    from torch import nn
    from src.vla.distill.data import DistillDataset

    vol_cache.reload()
    ds = DistillDataset(CACHE_DIR_2CAM, slice_layer=29)
    N = len(ds)
    print(f"[p0a] loaded N={N} frames from {CACHE_DIR_2CAM}")

    # Pool teacher hs (mean over valid tokens via mask), extract per-frame gripper_open label
    teacher_hs = ds.teacher_hs  # [N, max_T, 5376] bf16
    teacher_mask = ds.teacher_img_mask  # [N, max_T] bool — image tokens only
    actions = ds.actions  # [N, H, 7]

    # Pool: mean over IMAGE tokens (more manipulation-relevant per [V41])
    pooled = []
    for i in range(N):
        mask = teacher_mask[i].bool()
        hs = teacher_hs[i].float()
        if mask.sum() == 0:
            pooled.append(hs.mean(dim=0))
        else:
            pooled.append(hs[mask].mean(dim=0))
    X = torch.stack(pooled, dim=0).numpy()  # [N, 5376]
    print(f"[p0a] pooled shape={X.shape}")

    # Label: gripper_open = 1 if first-action-step gripper (d6) < 0 (open)
    # Per LIBERO convention: gripper < 0 = open, gripper > 0 = closed
    y = (actions[:, 0, 6] < 0).int().numpy()  # [N]
    print(f"[p0a] label balance: pos={y.sum()} neg={N - y.sum()}")

    # Train/val split 80/20
    rng = np.random.RandomState(7)
    perm = rng.permutation(N)
    split = int(0.8 * N)
    tr, te = perm[:split], perm[split:]

    def fit_eval(y_train, y_test, name):
        # Difference-of-means direction (Arditi-style)
        pos_mean = X[tr][y_train == 1].mean(axis=0)
        neg_mean = X[tr][y_train == 0].mean(axis=0)
        direction = pos_mean - neg_mean
        direction /= np.linalg.norm(direction) + 1e-8

        # Project test → 1D, threshold at zero
        scores_tr = X[tr] @ direction
        thresh = 0.0  # difference-of-means is already centered
        # Use train median to set threshold optimally
        thresh = np.median(scores_tr)

        scores_te = X[te] @ direction
        preds_te = (scores_te > thresh).astype(int)
        acc = (preds_te == y_test).mean()
        print(f"[p0a] {name}: acc={acc:.4f}")
        return float(acc)

    real_acc = fit_eval(y[tr], y[te], "real-labels")
    # Shuffle test
    y_shuf = rng.permutation(y)
    shuf_acc = fit_eval(y_shuf[tr], y_shuf[te], "shuffled-labels")

    result = {
        "n_frames": int(N),
        "pos_balance": float(y.mean()),
        "real_acc": real_acc,
        "shuffled_acc": shuf_acc,
        "pass_arditi": bool(real_acc >= 0.8 and shuf_acc < 0.6),
    }
    print(f"[p0a] PASS={result['pass_arditi']}: real={real_acc:.4f}, shuf={shuf_acc:.4f}")
    return result


@app.local_entrypoint()
def probe_p0a():
    import json
    print(json.dumps(probe_p0a_stage1.remote(), indent=2))


# [E3] Probe layer sweep + MLP ablation.
# Cache new layers (L24, L26, L31, L33, L35) on 1K-frame subset, then probe.
@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 60 * 2)
def cache_multilayer_remote(num_chunks: int = 1000) -> dict:
    """Cache Gemma 4 hidden states at L24, L26, L31, L33, L35 over 1K LIBERO frames."""
    import os, json
    from pathlib import Path
    from src.vla.caching import cache_libero_proper_schema_features

    out_base = "/vol/cache/libero_multilayer_1k"
    layers = [24, 26, 31, 33, 35]  # L29 already in 2cam cache
    results = {}
    for L in layers:
        out_dir = f"{out_base}_L{L}"
        meta_path = Path(out_dir) / "metadata_proper.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text())
            print(f"[cache-L{L}] already populated: {meta.get('num_chunks')}")
            results[f"L{L}"] = "skipped"
            continue
        print(f"[cache-L{L}] building at {out_dir}")
        meta = cache_libero_proper_schema_features(
            model_dir="/vol/weights",
            out_dir=out_dir,
            slice_start=L + 1,  # saves L (slice_start - 1)
            num_chunks=num_chunks,
            action_horizon=10,
        )
        results[f"L{L}"] = meta
    vol_cache.commit()
    return results


@app.local_entrypoint()
def cache_multilayer(num_chunks: int = 1000):
    import json
    print(json.dumps(cache_multilayer_remote.remote(num_chunks=num_chunks), indent=2))


# [E6c] Cache late layers L42/L48/L54/L57 for logit-lens.
@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 60 * 2)
def cache_late_layers_remote(num_chunks: int = 1000) -> dict:
    import json
    from pathlib import Path
    from src.vla.caching import cache_libero_proper_schema_features
    layers = [42, 48, 54, 57]
    results = {}
    for L in layers:
        out_dir = f"/vol/cache/libero_multilayer_1k_L{L}"
        if (Path(out_dir) / "metadata_proper.json").exists():
            print(f"[cache-L{L}] already populated")
            results[f"L{L}"] = "skipped"
            continue
        print(f"[cache-L{L}] building")
        meta = cache_libero_proper_schema_features(
            model_dir="/vol/weights", out_dir=out_dir,
            slice_start=L + 1, num_chunks=num_chunks, action_horizon=10,
        )
        results[f"L{L}"] = meta
    vol_cache.commit()
    return results


@app.local_entrypoint()
def cache_late_layers(num_chunks: int = 1000):
    import json
    print(json.dumps(cache_late_layers_remote.remote(num_chunks=num_chunks), indent=2))


@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 30)
def probe_e3_layer_sweep() -> dict:
    """E3: probe gripper_open across L24, L26, L29, L31, L33, L35. Linear + MLP."""
    import numpy as np
    import torch
    from pathlib import Path

    vol_cache.reload()

    layers_to_cache = {
        24: "/vol/cache/libero_multilayer_1k_L24",
        26: "/vol/cache/libero_multilayer_1k_L26",
        29: CACHE_DIR_2CAM,
        31: "/vol/cache/libero_multilayer_1k_L31",
        33: "/vol/cache/libero_multilayer_1k_L33",
        35: "/vol/cache/libero_multilayer_1k_L35",
    }

    rng = np.random.RandomState(7)
    results = {}
    for L, path in layers_to_cache.items():
        p = Path(path)
        hs_path = p / f"pre_slice_L{L:02d}.pt"
        mask_path = p / f"pre_slice_image_mask_L{L:02d}.pt"
        act_path = p / "actions.pt"
        if not (hs_path.exists() and mask_path.exists() and act_path.exists()):
            print(f"[probe-L{L}] missing files in {path} — skip")
            continue
        teacher_hs = torch.load(hs_path, map_location="cpu", weights_only=False)
        teacher_mask = torch.load(mask_path, map_location="cpu", weights_only=False)
        actions = torch.load(act_path, map_location="cpu", weights_only=False)
        N = min(teacher_hs.shape[0], 1000)
        teacher_hs = teacher_hs[:N]
        teacher_mask = teacher_mask[:N]
        actions = actions[:N]
        pooled = []
        for i in range(N):
            mask = teacher_mask[i].bool()
            hs = teacher_hs[i].float()
            pooled.append((hs[mask].mean(dim=0) if mask.sum() > 0 else hs.mean(dim=0)))
        X = torch.stack(pooled, dim=0).numpy()
        y = (actions[:, 0, 6] < 0).int().numpy()
        perm = rng.permutation(N)
        sp = int(0.8 * N)
        tr, te = perm[:sp], perm[sp:]
        # Linear (Arditi)
        pos_mean = X[tr][y[tr] == 1].mean(axis=0)
        neg_mean = X[tr][y[tr] == 0].mean(axis=0)
        direction = pos_mean - neg_mean
        direction /= np.linalg.norm(direction) + 1e-8
        scores_te = X[te] @ direction
        thresh = np.median(X[tr] @ direction)
        real_acc = float(((scores_te > thresh).astype(int) == y[te]).mean())
        # Shuffle counter
        y_shuf = rng.permutation(y)
        pos_m_s = X[tr][y_shuf[tr] == 1].mean(axis=0)
        neg_m_s = X[tr][y_shuf[tr] == 0].mean(axis=0)
        dir_s = pos_m_s - neg_m_s
        dir_s /= np.linalg.norm(dir_s) + 1e-8
        scores_s = X[te] @ dir_s
        thresh_s = np.median(X[tr] @ dir_s)
        shuf_acc = float(((scores_s > thresh_s).astype(int) == y_shuf[te]).mean())
        results[f"L{L}_linear"] = {"real_acc": real_acc, "shuf_acc": shuf_acc, "N": N}
        print(f"[probe-L{L}] linear real={real_acc:.4f} shuf={shuf_acc:.4f}")
    return results


@app.local_entrypoint()
def probe_e3():
    import json
    print(json.dumps(probe_e3_layer_sweep.remote(), indent=2))


# [E6b] 5-attribute Arditi probe library across L29/L31/L33/L35.
# Pre-reg: gap (real-shuf) > 0.20 → attribute decodable. ≥3/5 attributes
# with gap > 0.20 at any layer → P0a Stage 3 viable. <2/5 → pivot to P0b GW.
@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 30)
def probe_e6b_attributes() -> dict:
    import numpy as np
    import torch
    from pathlib import Path

    vol_cache.reload()
    layers = {
        29: CACHE_DIR_2CAM,
        31: "/vol/cache/libero_multilayer_1k_L31",
        33: "/vol/cache/libero_multilayer_1k_L33",
        35: "/vol/cache/libero_multilayer_1k_L35",
    }

    def arditi(X, y, tr, te, rng):
        pos = X[tr][y[tr] == 1].mean(axis=0)
        neg = X[tr][y[tr] == 0].mean(axis=0)
        d = pos - neg
        n = np.linalg.norm(d) + 1e-8
        d /= n
        thresh = np.median(X[tr] @ d)
        preds = ((X[te] @ d) > thresh).astype(int)
        real = float((preds == y[te]).mean())
        y_s = rng.permutation(y)
        pos_s = X[tr][y_s[tr] == 1].mean(axis=0)
        neg_s = X[tr][y_s[tr] == 0].mean(axis=0)
        ds = pos_s - neg_s
        ds /= (np.linalg.norm(ds) + 1e-8)
        thresh_s = np.median(X[tr] @ ds)
        preds_s = ((X[te] @ ds) > thresh_s).astype(int)
        shuf = float((preds_s == y_s[te]).mean())
        return real, shuf

    rng = np.random.RandomState(7)
    results = {}
    for L, path in layers.items():
        p = Path(path)
        hs_path = p / f"pre_slice_L{L:02d}.pt"
        mask_path = p / f"pre_slice_image_mask_L{L:02d}.pt"
        act_path = p / "actions.pt"
        state_path = p / "states.pt"
        task_path = p / "task_indices.pt"
        if not all(x.exists() for x in [hs_path, mask_path, act_path, state_path, task_path]):
            print(f"[e6b-L{L}] missing files in {path} — skip")
            continue
        teacher_hs = torch.load(hs_path, map_location="cpu", weights_only=False)
        teacher_mask = torch.load(mask_path, map_location="cpu", weights_only=False)
        actions = torch.load(act_path, map_location="cpu", weights_only=False)
        states = torch.load(state_path, map_location="cpu", weights_only=False)
        task_idx = torch.load(task_path, map_location="cpu", weights_only=False)
        N = min(teacher_hs.shape[0], 1000)
        teacher_hs = teacher_hs[:N]
        teacher_mask = teacher_mask[:N]
        actions = actions[:N].float()
        states = states[:N].float()
        task_idx = task_idx[:N]

        pooled = []
        for i in range(N):
            m = teacher_mask[i].bool()
            hs = teacher_hs[i].float()
            pooled.append((hs[m].mean(dim=0) if m.sum() > 0 else hs.mean(dim=0)))
        X = torch.stack(pooled, dim=0).numpy()

        # 5 attributes
        a0 = actions[:, 0].numpy()  # [N, 7]
        a_last = actions[:, -1].numpy()
        st = states.numpy()  # [N, 8]
        ti = task_idx.numpy()

        attrs = {
            "gripper_open": (a0[:, 6] < 0).astype(int),
            "gripper_closing": ((a0[:, 6] < 0) & (a_last[:, 6] >= 0)).astype(int),
            "eef_z_high": (st[:, 2] > np.median(st[:, 2])).astype(int),
            "translation_high": (np.linalg.norm(a0[:, :3], axis=1)
                                 > np.median(np.linalg.norm(a0[:, :3], axis=1))).astype(int),
            "task_lt5": (ti < 5).astype(int),  # LIBERO-Spatial task half-split (binary proxy)
        }

        perm = rng.permutation(N)
        sp = int(0.8 * N)
        tr, te = perm[:sp], perm[sp:]

        layer_res = {}
        for name, y in attrs.items():
            pos_rate = float(y.mean())
            if pos_rate < 0.05 or pos_rate > 0.95:
                layer_res[name] = {"skipped": f"degenerate balance {pos_rate:.3f}"}
                print(f"[e6b-L{L}] {name}: SKIP (balance={pos_rate:.3f})")
                continue
            real, shuf = arditi(X, y, tr, te, rng)
            gap = real - shuf
            layer_res[name] = {"real_acc": real, "shuf_acc": shuf, "gap": gap,
                               "pos_rate": pos_rate, "decodable": gap > 0.20}
            print(f"[e6b-L{L}] {name}: real={real:.4f} shuf={shuf:.4f} gap={gap:+.4f} "
                  f"{'DECODABLE' if gap > 0.20 else 'weak'}")
        results[f"L{L}"] = layer_res

    # Roll-up: per layer, count decodable attributes
    summary = {}
    for L_key, lr in results.items():
        decodable = sum(1 for v in lr.values() if isinstance(v, dict) and v.get("decodable"))
        summary[L_key] = {"decodable_count": decodable, "of": len(lr)}
    print(f"[e6b] SUMMARY: {summary}")
    return {"per_layer": results, "summary": summary}


@app.local_entrypoint()
def probe_e6b():
    import json
    print(json.dumps(probe_e6b_attributes.remote(), indent=2))


# [E5] V19-P5 per-dim audit on LoRA-trained V1 best_ckpt. Diagnose why val=0.085 → sim=0%.
@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 15)
def probe_e5_lora_action_range(n_frames: int = 10) -> dict:
    import numpy as np
    from src.vla.distill.policy import SmolVLADistillPolicy
    from src.vla.distill.data import DistillDataset

    vol_cache.reload()
    vol_results.reload()
    ds = DistillDataset(CACHE_DIR_2CAM, slice_layer=29, n_limit=n_frames)
    frames = [ds[i] for i in range(n_frames)]
    pol = SmolVLADistillPolicy(
        checkpoint_path=f"{RESULTS_ROOT_2CAM}_lora/V1/best_ckpt.pt",
        use_ckpt_stats=False,
    )
    per_frame = []
    for fr in frames:
        img = (fr["image"].numpy() * 255).astype(np.uint8).transpose(1, 2, 0)
        wrist = (fr["wrist_image"].numpy() * 255).astype(np.uint8).transpose(1, 2, 0) if "wrist_image" in fr else None
        chunk = pol.predict_chunk(img, state=fr["state"].numpy(),
                                   instruction=fr["instruction"], wrist_uint8=wrist)
        per_frame.append(chunk)
    arr = np.stack(per_frame, axis=0)[..., :7]  # [n, chunk, 7]
    cache_actions = np.stack([fr["action"].numpy() for fr in frames], axis=0)
    out = {
        "lora_mean": arr.mean(axis=(0, 1)).tolist(),
        "lora_std": arr.std(axis=(0, 1)).tolist(),
        "cache_mean": cache_actions.mean(axis=(0, 1)).tolist(),
        "cache_std": cache_actions.std(axis=(0, 1)).tolist(),
    }
    for i in range(7):
        m, s = out["lora_mean"][i], out["lora_std"][i]
        mc, sc = out["cache_mean"][i], out["cache_std"][i]
        ratio = s / max(sc, 1e-6)
        flag = "⚠" if ratio < 0.5 else " "
        print(f"[e5] {flag} d{i}: lora={m:+.3f}±{s:.3f} cache={mc:+.3f}±{sc:.3f} ratio={ratio:.2f}")
    return out


@app.local_entrypoint()
def probe_e5():
    import json
    print(json.dumps(probe_e5_lora_action_range.remote(), indent=2))


# [E6] Logit-lens proxy for substrate content. Project Gemma 4 L29 hs through lm_head.
@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 30)
def probe_e6_logit_lens(n_frames: int = 20, top_k: int = 10, layer: int = 29) -> dict:
    """Logit-lens: project layer hs through Gemma 4 lm_head, aggregate top-k token labels."""
    import numpy as np
    import torch
    import collections
    from pathlib import Path
    from src.vla.distill.data import DistillDataset

    vol_cache.reload()
    # Pick cache based on layer
    if layer == 29:
        ds = DistillDataset(CACHE_DIR_2CAM, slice_layer=29, n_limit=n_frames)
    else:
        # Use multilayer cache (no images.pt, load tensors directly)
        path = Path(f"/vol/cache/libero_multilayer_1k_L{layer}")
        teacher_hs = torch.load(path / f"pre_slice_L{layer:02d}.pt", map_location="cpu", weights_only=False)
        teacher_mask = torch.load(path / f"pre_slice_image_mask_L{layer:02d}.pt", map_location="cpu", weights_only=False)
        class _Tmp:
            pass
        ds = _Tmp()
        ds.teacher_hs = teacher_hs[:n_frames]
        ds.teacher_img_mask = teacher_mask[:n_frames]

    # Load Gemma 4 lm_head + tokenizer
    from transformers import AutoModel, AutoTokenizer
    print("[e6] loading Gemma 4 tokenizer + model")
    tok = AutoTokenizer.from_pretrained("/vol/weights")
    model = AutoModel.from_pretrained("/vol/weights", torch_dtype=torch.bfloat16, device_map="cuda")

    # Get the language model head — typically tied to embedding
    text_model = model.language_model
    embed_weight = text_model.embed_tokens.weight  # [vocab, D=5376]
    print(f"[e6] embed shape={tuple(embed_weight.shape)}")

    token_counts = collections.Counter()
    samples = []
    for i in range(n_frames):
        teacher_hs = ds.teacher_hs[i].float().to("cuda")  # [max_T, 5376]
        mask = ds.teacher_img_mask[i].bool().to("cuda")
        img_hs = teacher_hs[mask]  # [n_img_tokens, 5376]
        if img_hs.numel() == 0:
            continue
        # Sample 5 random image positions for this frame
        idxs = torch.randperm(img_hs.shape[0])[:5]
        for j in idxs:
            v = img_hs[j].to(torch.bfloat16)
            logits = v @ embed_weight.T  # [vocab]
            top = logits.topk(top_k).indices.cpu().tolist()
            decoded = [tok.decode([t]).strip() for t in top]
            samples.append({"frame": i, "pos": int(j), "tokens": decoded})
            for d in decoded:
                token_counts[d] += 1

    # Categorize top-50 most-common tokens
    most_common = token_counts.most_common(50)
    print(f"[e6] top-50 most-common decoded tokens:")
    for tok_str, cnt in most_common:
        print(f"  {cnt:4d}  {tok_str!r}")

    return {
        "total_samples": len(samples),
        "n_frames": n_frames,
        "top_50_tokens": [(tok_str, cnt) for tok_str, cnt in most_common],
        "first_5_samples": samples[:5],
    }


@app.local_entrypoint()
def probe_e6(layer: int = 29):
    import json
    print(json.dumps(probe_e6_logit_lens.remote(layer=layer), indent=2)[:8000])


# [E5b-diag] Inspect SmolVLA forward to determine if action targets are normalized internally.
@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 10)
def probe_smolvla_normalize() -> dict:
    """Build SmolVLA, inspect Normalize/Unnormalize modules and forward path."""
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    print("[norm-probe] loading smolvla_libero")
    policy = SmolVLAPolicy.from_pretrained("HuggingFaceVLA/smolvla_libero")
    # List named modules that look like Normalize/Unnormalize
    norm_modules = []
    for name, mod in policy.named_modules():
        mn = type(mod).__name__
        if "Normalize" in mn or "normalize" in name.lower():
            norm_modules.append((name, mn))
            print(f"[norm-probe] {name} : {mn}")
    # Check internal buffers for stats
    stats_attrs = {}
    for name, buf in policy.named_buffers():
        if "norm" in name.lower() or "mean" in name.lower() or "std" in name.lower():
            stats_attrs[name] = {"shape": list(buf.shape), "vals": buf.flatten()[:8].tolist()}
            print(f"[norm-probe] buffer {name}: shape={list(buf.shape)} first8={buf.flatten()[:8].tolist()}")
    return {"norm_modules": norm_modules, "stats_buffers": list(stats_attrs.keys())[:30]}


@app.local_entrypoint()
def diag_norm():
    import json
    print(json.dumps(probe_smolvla_normalize.remote(), indent=2)[:5000])


@app.local_entrypoint()
def eval_2cam_cka_weight_sweep(episodes_per_task: int = 5):
    weights = [0.05, 0.1, 0.2]
    handles = [eval_2cam_cka_weight_remote.spawn(distill_weight=w, episodes_per_task=episodes_per_task) for w in weights]
    results = [h.get() for h in handles]
    for r, w in zip(results, weights):
        agg = r.get("aggregate", {})
        print(f"[eval-cka-w{w}] V2: {agg.get('successes', '?')}/{agg.get('trials', '?')}")
    return results


# [R60] V35 fix: learnable teacher_proj. Re-test V2 distillation with proper signal.
@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 60 * 6)
def train_2cam_v35fix_remote(
    arm: str, n_steps: int = 20000, shuffle_teacher: bool = False,
) -> dict:
    vol_cache.reload()
    from src.vla.distill.trainer import train as _train
    suffix = "_shuffle" if shuffle_teacher else ""
    return _train(
        arm=arm,
        cache_dir=CACHE_DIR_2CAM,
        out_dir=f"{RESULTS_ROOT_2CAM}_v35fix{suffix}",
        n_steps=n_steps,
        batch_size=32,
        lr=5e-5,
        weight_decay=0.01,
        warmup_steps=500,
        distill_weight=0.5,
        val_size=500,
        val_every=2000,
        ckpt_every=2000,
        seed=7,
        student_checkpoint="lerobot/smolvla_base",
        freeze_vlm=False,
        distill_learnable=True,
        shuffle_teacher=shuffle_teacher,
    )


@app.local_entrypoint()
def train_2cam_v35fix_both(n_steps: int = 20000):
    """V1 vs V2 with [V35] fix (learnable teacher_proj)."""
    handles = [train_2cam_v35fix_remote.spawn(arm="V1", n_steps=n_steps),
               train_2cam_v35fix_remote.spawn(arm="V2", n_steps=n_steps)]
    results = [h.get() for h in handles]
    print(f"[v35fix] V1 done. best={results[0]['best']}")
    print(f"[v35fix] V2 done. best={results[1]['best']}")
    return results


@app.local_entrypoint()
def train_2cam_shuffle_both(n_steps: int = 20000):
    """V19-P6 shuffle-test: V2 with shuffled teacher_hs. If distill loss still
    converges to ~0, signal is trivial. If loss stays high, signal is real."""
    handles = [train_2cam_v35fix_remote.spawn(arm="V1", n_steps=n_steps, shuffle_teacher=True),
               train_2cam_v35fix_remote.spawn(arm="V2", n_steps=n_steps, shuffle_teacher=True)]
    results = [h.get() for h in handles]
    print(f"[v35fix-shuffle] V1 done. best={results[0]['best']}")
    print(f"[v35fix-shuffle] V2 done. best={results[1]['best']}")
    return results


@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 60 * 3)
def eval_2cam_v35fix_remote(arm: str, episodes_per_task: int = 5, shuffle: bool = False) -> dict:
    from src.vla.distill.policy import SmolVLADistillPolicy
    from src.vla.eval_libero import run_libero_eval

    suffix = "_shuffle" if shuffle else ""
    ckpt = f"{RESULTS_ROOT_2CAM}_v35fix{suffix}/{arm}/best_ckpt.pt"
    print(f"[eval-v35fix] {arm} shuffle={shuffle}")
    pol = SmolVLADistillPolicy(checkpoint_path=ckpt, use_ckpt_stats=True)
    return run_libero_eval(
        policy=pol, task_suite_name="libero_spatial",
        num_episodes_per_task=episodes_per_task,
        out_dir=f"{RESULTS_ROOT_2CAM}_v35fix{suffix}/{arm}/sim_eval",
    )


@app.local_entrypoint()
def eval_2cam_v35fix_both(episodes_per_task: int = 5):
    handles = [eval_2cam_v35fix_remote.spawn(arm="V1", episodes_per_task=episodes_per_task),
               eval_2cam_v35fix_remote.spawn(arm="V2", episodes_per_task=episodes_per_task)]
    results = [h.get() for h in handles]
    for r, name in zip(results, ("V1-v35fix", "V2-v35fix")):
        agg = r.get("aggregate", {})
        print(f"[eval-v35fix] {name}: {agg.get('successes', '?')}/{agg.get('trials', '?')}")
    return results


@app.local_entrypoint()
def eval_2cam_base_both(episodes_per_task: int = 5):
    handles = [eval_2cam_base_remote.spawn(arm="V1", episodes_per_task=episodes_per_task),
               eval_2cam_base_remote.spawn(arm="V2", episodes_per_task=episodes_per_task)]
    results = [h.get() for h in handles]
    for r, name in zip(results, ("V1-base", "V2-base")):
        agg = r.get("aggregate", {})
        print(f"[eval-2cam-base] {name}: {agg.get('successes', '?')}/{agg.get('trials', '?')}")
    return results


@app.local_entrypoint()
def eval_2cam_midlr_both(episodes_per_task: int = 5):
    handles = [eval_2cam_midlr_remote.spawn(arm="V1", episodes_per_task=episodes_per_task),
               eval_2cam_midlr_remote.spawn(arm="V2", episodes_per_task=episodes_per_task)]
    results = [h.get() for h in handles]
    for r, name in zip(results, ("V1-midlr", "V2-midlr")):
        agg = r.get("aggregate", {})
        print(f"[eval-midlr] {name}: {agg.get('successes', '?')}/{agg.get('trials', '?')}")
    return results


# [R53] Tiny-LR fine-tune. lr=5e-7 (40× lower than [R51C/F]). Tests if minimal
# perturbation can preserve smolvla_libero baseline while learning anything.
@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 60 * 4)
def train_2cam_tinylr_remote(arm: str, n_steps: int = 4000) -> dict:
    vol_cache.reload()
    from src.vla.distill.trainer import train as _train
    return _train(
        arm=arm,
        cache_dir=CACHE_DIR_2CAM,
        out_dir=f"{RESULTS_ROOT_2CAM}_tinylr",
        n_steps=n_steps,
        batch_size=32,
        lr=5e-7,
        weight_decay=0.0,
        warmup_steps=200,
        distill_weight=0.5,
        val_size=500,
        val_every=500,
        ckpt_every=1000,
        seed=7,
        student_checkpoint="HuggingFaceVLA/smolvla_libero",
        freeze_vlm=False,
    )


# [R57] Train with smolvla_libero's BAKED dataset_stats (no override). Tests
# if stats consistency at train+eval preserves baseline.
@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 60 * 4)
def train_2cam_bakedstats_remote(arm: str, n_steps: int = 8000) -> dict:
    vol_cache.reload()
    from src.vla.distill.trainer import train as _train
    return _train(
        arm=arm,
        cache_dir=CACHE_DIR_2CAM,
        out_dir=f"{RESULTS_ROOT_2CAM}_bakedstats",
        n_steps=n_steps,
        batch_size=32,
        lr=2e-5,
        weight_decay=0.01,
        warmup_steps=500,
        distill_weight=0.5,
        val_size=500,
        val_every=1000,
        ckpt_every=2000,
        seed=7,
        student_checkpoint="HuggingFaceVLA/smolvla_libero",
        freeze_vlm=False,
        freeze_stats=True,
    )


@app.local_entrypoint()
def train_2cam_bakedstats_both(n_steps: int = 8000):
    handles = [train_2cam_bakedstats_remote.spawn(arm="V1", n_steps=n_steps),
               train_2cam_bakedstats_remote.spawn(arm="V2", n_steps=n_steps)]
    results = [h.get() for h in handles]
    print(f"[2cam-bakedstats] V1 done. best={results[0]['best']}")
    print(f"[2cam-bakedstats] V2 done. best={results[1]['best']}")
    return results


@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 60 * 3)
def eval_2cam_bakedstats_remote(arm: str, episodes_per_task: int = 5) -> dict:
    from src.vla.distill.policy import SmolVLADistillPolicy
    from src.vla.eval_libero import run_libero_eval

    ckpt = f"{RESULTS_ROOT_2CAM}_bakedstats/{arm}/best_ckpt.pt"
    print(f"[eval-2cam-bakedstats] {arm} use_ckpt_stats=False (use pretrained baked)")
    pol = SmolVLADistillPolicy(checkpoint_path=ckpt, use_ckpt_stats=False)
    return run_libero_eval(
        policy=pol, task_suite_name="libero_spatial",
        num_episodes_per_task=episodes_per_task,
        out_dir=f"{RESULTS_ROOT_2CAM}_bakedstats/{arm}/sim_eval",
    )


@app.local_entrypoint()
def eval_2cam_bakedstats_both(episodes_per_task: int = 5):
    handles = [eval_2cam_bakedstats_remote.spawn(arm="V1", episodes_per_task=episodes_per_task),
               eval_2cam_bakedstats_remote.spawn(arm="V2", episodes_per_task=episodes_per_task)]
    results = [h.get() for h in handles]
    for r, name in zip(results, ("V1-bs", "V2-bs")):
        agg = r.get("aggregate", {})
        print(f"[eval-bakedstats] {name}: {agg.get('successes', '?')}/{agg.get('trials', '?')}")
    return results


@app.local_entrypoint()
def train_2cam_tinylr_both(n_steps: int = 4000):
    handles = [train_2cam_tinylr_remote.spawn(arm="V1", n_steps=n_steps),
               train_2cam_tinylr_remote.spawn(arm="V2", n_steps=n_steps)]
    results = [h.get() for h in handles]
    print(f"[2cam-tinylr] V1 done. best={results[0]['best']}")
    print(f"[2cam-tinylr] V2 done. best={results[1]['best']}")
    return results


@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 60 * 3)
def eval_2cam_tinylr_remote(arm: str, episodes_per_task: int = 5) -> dict:
    from src.vla.distill.policy import SmolVLADistillPolicy
    from src.vla.eval_libero import run_libero_eval

    ckpt = f"{RESULTS_ROOT_2CAM}_tinylr/{arm}/best_ckpt.pt"
    print(f"[eval-2cam-tinylr] {arm}")
    pol = SmolVLADistillPolicy(checkpoint_path=ckpt, use_ckpt_stats=True)
    return run_libero_eval(
        policy=pol, task_suite_name="libero_spatial",
        num_episodes_per_task=episodes_per_task,
        out_dir=f"{RESULTS_ROOT_2CAM}_tinylr/{arm}/sim_eval",
    )


# [R55] Eval intermediate V1''' checkpoints to see if perturbation is monotonic
# 60% → 0% over training. Tests: does ANY fine-tune step preserve baseline?
@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 60 * 3)
def eval_intermediate_remote(step: int, episodes_per_task: int = 3) -> dict:
    from src.vla.distill.policy import SmolVLADistillPolicy
    from src.vla.eval_libero import run_libero_eval

    ckpt = f"{RESULTS_ROOT_2CAM}/V1/step_{step:05d}.pt"
    print(f"[eval-intermediate] step={step} ckpt={ckpt}")
    pol = SmolVLADistillPolicy(checkpoint_path=ckpt, use_ckpt_stats=True)
    return run_libero_eval(
        policy=pol, task_suite_name="libero_spatial",
        num_episodes_per_task=episodes_per_task,
        out_dir=f"{RESULTS_ROOT_2CAM}/V1/sim_eval_step_{step:05d}",
    )


@app.local_entrypoint()
def eval_intermediate(step: int = 2000, episodes_per_task: int = 3):
    print(eval_intermediate_remote.remote(step=step, episodes_per_task=episodes_per_task))


@app.local_entrypoint()
def eval_2cam_tinylr_both(episodes_per_task: int = 5):
    handles = [eval_2cam_tinylr_remote.spawn(arm="V1", episodes_per_task=episodes_per_task),
               eval_2cam_tinylr_remote.spawn(arm="V2", episodes_per_task=episodes_per_task)]
    results = [h.get() for h in handles]
    for r, name in zip(results, ("V1-tinylr", "V2-tinylr")):
        agg = r.get("aggregate", {})
        print(f"[eval-2cam-tinylr] {name}: {agg.get('successes', '?')}/{agg.get('trials', '?')}")
    return results


@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 60 * 3)
def eval_2cam_freeze_remote(arm: str, episodes_per_task: int = 5) -> dict:
    from src.vla.distill.policy import SmolVLADistillPolicy
    from src.vla.eval_libero import run_libero_eval

    ckpt = f"{RESULTS_ROOT_2CAM}_freeze/{arm}/best_ckpt.pt"
    print(f"[eval-2cam-freeze] {arm} use_ckpt_stats=True")
    pol = SmolVLADistillPolicy(checkpoint_path=ckpt, use_ckpt_stats=True)
    return run_libero_eval(
        policy=pol, task_suite_name="libero_spatial",
        num_episodes_per_task=episodes_per_task,
        out_dir=f"{RESULTS_ROOT_2CAM}_freeze/{arm}/sim_eval",
    )


@app.local_entrypoint()
def eval_2cam_freeze_both(episodes_per_task: int = 5):
    handles = [eval_2cam_freeze_remote.spawn(arm="V1", episodes_per_task=episodes_per_task),
               eval_2cam_freeze_remote.spawn(arm="V2", episodes_per_task=episodes_per_task)]
    results = [h.get() for h in handles]
    for r, name in zip(results, ("V1'''''", "V2'''''")):
        agg = r.get("aggregate", {})
        print(f"[eval-2cam-freeze] {name}: {agg.get('successes', '?')}/{agg.get('trials', '?')}")
    return results


@app.local_entrypoint()
def eval_2cam_both(episodes_per_task: int = 5):
    handles = [eval_2cam_remote.spawn(arm="V1", episodes_per_task=episodes_per_task),
               eval_2cam_remote.spawn(arm="V2", episodes_per_task=episodes_per_task)]
    results = [h.get() for h in handles]
    for r, name in zip(results, ("V1'''", "V2'''")):
        agg = r.get("aggregate", {})
        print(f"[eval-2cam] {name}: {agg.get('successes', '?')}/{agg.get('trials', '?')}")
    return results


# [R51A] Cheap diagnostic: compare per-dim action outputs of V1'' / V2'' / raw
# smolvla_libero on the same cached LIBERO frame. If V1''/V2'' deviate from raw
# on gripper specifically → gripper collapse. If deviation everywhere → broad
# weight damage. Cost <$1.
@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 10)
def diag_libero_refine_action_outputs(n_frames: int = 5) -> dict:
    import numpy as np
    import torch
    from src.vla.distill.policy import SmolVLADistillPolicy
    from src.vla.distill.data import DistillDataset

    vol_cache.reload()
    vol_results.reload()
    ds = DistillDataset(CACHE_DIR_FULL, slice_layer=29, n_limit=n_frames)
    frames = [ds[i] for i in range(n_frames)]
    print(f"[diag-r51a] loaded {len(frames)} frames")

    policies = {}
    for arm in ("V1", "V2"):
        ckpt = f"{RESULTS_ROOT_LIBERO}/{arm}/best_ckpt.pt"
        policies[f"{arm}''"] = SmolVLADistillPolicy(
            checkpoint_path=ckpt, use_ckpt_stats=False, force_single_cam=True,
        )
    policies["raw"] = SmolVLADistillPolicy(
        checkpoint_path="/vol/results/sanity_h1h2/raw_smolvla_libero_with_our_stats.pt",
        use_ckpt_stats=False, force_single_cam=True,
    )

    result = {}
    for name, pol in policies.items():
        per_frame = []
        for i, fr in enumerate(frames):
            img = (fr["image"].numpy() * 255).astype(np.uint8).transpose(1, 2, 0)
            state = fr["state"].numpy()
            chunk = pol.predict_chunk(img, state=state, instruction=fr["instruction"])
            per_frame.append(chunk)
        arr = np.stack(per_frame, axis=0)  # [n_frames, chunk, 7]
        result[name] = {
            "min_per_dim": arr.min(axis=(0, 1)).tolist(),
            "max_per_dim": arr.max(axis=(0, 1)).tolist(),
            "mean_per_dim": arr.mean(axis=(0, 1)).tolist(),
            "std_per_dim": arr.std(axis=(0, 1)).tolist(),
        }
        m = result[name]["mean_per_dim"]
        s = result[name]["std_per_dim"]
        print(f"[diag-r51a] {name:5s}: "
              + " | ".join(f"d{i}={m[i]:+.3f}±{s[i]:.3f}" for i in range(7)))

    # Cached training distribution for comparison
    all_actions = []
    for fr in frames:
        all_actions.append(fr["action"].numpy())
    a = np.stack(all_actions, axis=0)
    m = a.mean(axis=(0, 1))
    s = a.std(axis=(0, 1))
    print(f"[diag-r51a] CACHE: "
          + " | ".join(f"d{i}={m[i]:+.3f}±{s[i]:.3f}" for i in range(7)))
    result["cache_target"] = {"mean_per_dim": m.tolist(), "std_per_dim": s.tolist()}
    return result


@app.local_entrypoint()
def diag_r51a(n_frames: int = 5):
    import json
    out = diag_libero_refine_action_outputs.remote(n_frames=n_frames)
    print(json.dumps(out, indent=2))


# [R51D] Action-range probe for 2-cam V1'''/V2''' to diagnose why sim=0% despite low val_loss.
@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 10)
def diag_2cam_action_outputs(n_frames: int = 5) -> dict:
    import numpy as np
    from src.vla.distill.policy import SmolVLADistillPolicy
    from src.vla.distill.data import DistillDataset

    vol_cache.reload()
    vol_results.reload()
    ds = DistillDataset(CACHE_DIR_2CAM, slice_layer=29, n_limit=n_frames)
    frames = [ds[i] for i in range(n_frames)]
    print(f"[diag-2cam] loaded {n_frames} frames (with wrist)")

    policies = {}
    for arm in ("V1", "V2"):
        ckpt = f"{RESULTS_ROOT_2CAM}/{arm}/best_ckpt.pt"
        policies[f"{arm}'''"] = SmolVLADistillPolicy(
            checkpoint_path=ckpt, use_ckpt_stats=True,
        )

    result = {}
    for name, pol in policies.items():
        per_frame = []
        for fr in frames:
            img = (fr["image"].numpy() * 255).astype(np.uint8).transpose(1, 2, 0)
            wrist = (fr["wrist_image"].numpy() * 255).astype(np.uint8).transpose(1, 2, 0)
            chunk = pol.predict_chunk(img, state=fr["state"].numpy(),
                                       instruction=fr["instruction"], wrist_uint8=wrist)
            per_frame.append(chunk)
        arr = np.stack(per_frame, axis=0)
        # Use first 7 dims (LIBERO action space)
        a7 = arr[..., :7]
        result[name] = {
            "mean_per_dim": a7.mean(axis=(0, 1)).tolist(),
            "std_per_dim":  a7.std(axis=(0, 1)).tolist(),
        }
        m = result[name]["mean_per_dim"]; s = result[name]["std_per_dim"]
        print(f"[diag-2cam] {name}: " + " | ".join(
            f"d{i}={m[i]:+.3f}±{s[i]:.3f}" for i in range(7)))

    all_actions = np.stack([fr["action"].numpy() for fr in frames], axis=0)
    m = all_actions.mean(axis=(0, 1)); s = all_actions.std(axis=(0, 1))
    print(f"[diag-2cam] CACHE: " + " | ".join(
        f"d{i}={m[i]:+.3f}±{s[i]:.3f}" for i in range(7)))
    result["cache_target"] = {"mean_per_dim": m.tolist(), "std_per_dim": s.tolist()}
    return result


@app.local_entrypoint()
def diag_r51d(n_frames: int = 5):
    import json
    print(json.dumps(diag_2cam_action_outputs.remote(n_frames=n_frames), indent=2))


# [R51F-pre] List parameter names containing 'action' / 'expert' to find what to freeze.
@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 10)
def list_action_params() -> dict:
    from src.vla.distill.student import SmolVLAStudent
    s = SmolVLAStudent("HuggingFaceVLA/smolvla_libero")
    names = []
    for name, p in s.policy.named_parameters():
        if any(k in name for k in ("action", "expert", "proj")):
            names.append({"name": name, "shape": list(p.shape), "numel": p.numel()})
            print(f"[list-action] {name}: shape={list(p.shape)} numel={p.numel()}")
    return {"matches": names, "count": len(names)}


@app.local_entrypoint()
def list_action():
    import json
    print(json.dumps(list_action_params.remote(), indent=2)[:5000])


# [R51B] Eval V1''/V2'' with use_ckpt_stats=True (matches their training) +
# force_single_cam=True. Tests if stats-source mismatch alone explained [R49] 0%.
@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 60 * 3)
def eval_libero_refine_ckptstats_remote(
    arm: str, episodes_per_task: int = 5,
) -> dict:
    from src.vla.distill.policy import SmolVLADistillPolicy
    from src.vla.eval_libero import run_libero_eval

    ckpt_path = f"{RESULTS_ROOT_LIBERO}/{arm}/best_ckpt.pt"
    print(f"[eval-ckptstats] {arm} use_ckpt_stats=True force_single_cam=True")
    pol = SmolVLADistillPolicy(
        checkpoint_path=ckpt_path, use_ckpt_stats=True, force_single_cam=True,
    )
    return run_libero_eval(
        policy=pol,
        task_suite_name="libero_spatial",
        num_episodes_per_task=episodes_per_task,
        out_dir=f"{RESULTS_ROOT_LIBERO}/{arm}/sim_eval_ckptstats",
    )


@app.local_entrypoint()
def eval_libero_refine_ckptstats_both(episodes_per_task: int = 5):
    handles = [eval_libero_refine_ckptstats_remote.spawn(arm="V1", episodes_per_task=episodes_per_task),
               eval_libero_refine_ckptstats_remote.spawn(arm="V2", episodes_per_task=episodes_per_task)]
    results = [h.get() for h in handles]
    for r, name in zip(results, ("V1''", "V2''")):
        agg = r.get("aggregate", {})
        print(f"[eval-ckptstats] {name}: {agg.get('successes', '?')}/{agg.get('trials', '?')}")
    return results


@app.local_entrypoint()
def eval_libero_refine_fixed_both(episodes_per_task: int = 5):
    handles = [eval_libero_refine_fixed_remote.spawn(arm="V1", episodes_per_task=episodes_per_task),
               eval_libero_refine_fixed_remote.spawn(arm="V2", episodes_per_task=episodes_per_task)]
    results = [h.get() for h in handles]
    for r, name in zip(results, ("V1''", "V2''")):
        agg = r.get("aggregate", {})
        succ = agg.get("successes", "?")
        tot  = agg.get("trials", "?")
        print(f"[eval-fixed] {name}: {succ}/{tot}")
    return results


@app.local_entrypoint()
def eval_libero_refine_both(checkpoint: str = "best_ckpt.pt", episodes_per_task: int = 10):
    handles = [eval_libero_refine_remote.spawn(arm="V1", checkpoint=checkpoint,
                                               episodes_per_task=episodes_per_task),
               eval_libero_refine_remote.spawn(arm="V2", checkpoint=checkpoint,
                                               episodes_per_task=episodes_per_task)]
    results = [h.get() for h in handles]
    for r, name in zip(results, ("V1''", "V2''")):
        succ = r.get("aggregate", {}).get("successes", "?")
        tot  = r.get("aggregate", {}).get("trials", "?")
        print(f"[eval-libero-refine] {name}: {succ}/{tot}")
    return results


# ============================================================================
# Pre-flight #4: random-policy sanity for run_libero_eval
# ============================================================================

@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 60)
def eval_random_remote(num_tasks: int = 1, episodes_per_task: int = 3) -> dict:
    """Smoke run_libero_eval with a random-action policy. Expect ~0% success."""
    import numpy as np
    from src.vla.eval_libero import run_libero_eval
    from src.vla.policies.base import VLAPolicy

    class RandomPolicy(VLAPolicy):
        slice_start = -1
        slice_end = -1
        action_horizon = 10
        action_dim = 7

        def predict_chunk(self, image_uint8, state=None, instruction=None):
            return np.random.uniform(-1, 1, size=(10, 7)).astype(np.float32)

    pol = RandomPolicy()
    # Patch task suite to limit to num_tasks
    import libero.libero.benchmark as bm
    real_get_dict = bm.get_benchmark_dict
    suite_dict = real_get_dict()

    class LimitedSuite:
        def __init__(self, base):
            self._base = base
            self.n_tasks = min(num_tasks, base.n_tasks)
        def get_task(self, i):
            return self._base.get_task(i)
        def get_task_init_states(self, i):
            return self._base.get_task_init_states(i)

    base_suite = suite_dict["libero_spatial"]()
    limited = LimitedSuite(base_suite)
    suite_dict["libero_spatial"] = lambda: limited
    bm.get_benchmark_dict = lambda: suite_dict

    return run_libero_eval(
        policy=pol,
        task_suite_name="libero_spatial",
        num_episodes_per_task=episodes_per_task,
        out_dir=f"{RESULTS_ROOT}/smoke/random_eval",
    )


@app.local_entrypoint()
def eval_random():
    print(eval_random_remote.remote())


# ============================================================================
# Sim eval of a trained checkpoint
# ============================================================================

@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 60 * 3)
def eval_checkpoint_remote(
    arm: str,
    checkpoint: str = "best_ckpt.pt",
    episodes_per_task: int = 10,
) -> dict:
    """Sim-eval V1 or V2 checkpoint on LIBERO-Spatial (10 tasks × N episodes)."""
    from src.vla.distill.policy import SmolVLADistillPolicy
    from src.vla.eval_libero import run_libero_eval

    ckpt_path = f"{RESULTS_ROOT}/{arm}/{checkpoint}"
    print(f"[eval] {arm} ckpt={ckpt_path}")
    pol = SmolVLADistillPolicy(checkpoint_path=ckpt_path)
    return run_libero_eval(
        policy=pol,
        task_suite_name="libero_spatial",
        num_episodes_per_task=episodes_per_task,
        out_dir=f"{RESULTS_ROOT}/{arm}/sim_eval",
    )


@app.local_entrypoint()
def run_eval(arm: str = "V1", checkpoint: str = "best_ckpt.pt", episodes_per_task: int = 10):
    print(eval_checkpoint_remote.remote(
        arm=arm, checkpoint=checkpoint, episodes_per_task=episodes_per_task,
    ))


@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 10)
def diag_v1_action_range() -> dict:
    """[R48 diag] Load V1' ckpt, run predict_chunk on one LIBERO frame,
    print action ranges. Diagnose if normalize/unnormalize misaligned."""
    import torch, numpy as np
    from src.vla.distill.policy import SmolVLADistillPolicy

    vol_results.reload()
    ckpt = f"{RESULTS_ROOT_FULL}/V1/best_ckpt.pt"
    print(f"[diag] loading {ckpt}")
    pol = SmolVLADistillPolicy(checkpoint_path=ckpt)

    # Use first cached LIBERO image + state + instruction.
    vol_cache.reload()
    img = torch.load(f"{CACHE_DIR_FULL}/images.pt", map_location="cpu", weights_only=False)[0].numpy()
    s   = torch.load(f"{CACHE_DIR_FULL}/states.pt", map_location="cpu", weights_only=False)[0].numpy()
    ti  = int(torch.load(f"{CACHE_DIR_FULL}/task_indices.pt", map_location="cpu", weights_only=False)[0].item())

    from libero.libero import benchmark
    bench = benchmark.get_benchmark_dict()["libero_spatial"]()
    instr = bench.get_task(ti).language

    print(f"[diag] image shape={img.shape} dtype={img.dtype}")
    print(f"[diag] state={s}")
    print(f"[diag] instruction={instr!r}")

    # Run with postprocessor (full path)
    chunk_post = pol.predict_chunk(img, state=s, instruction=instr)
    print(f"[diag] with postprocessor: shape={chunk_post.shape}")
    print(f"[diag]   min={chunk_post.min(axis=0).tolist()}")
    print(f"[diag]   max={chunk_post.max(axis=0).tolist()}")
    print(f"[diag]   mean={chunk_post.mean(axis=0).tolist()}")
    print(f"[diag]   gripper col[-1] all={chunk_post[:,-1].tolist()}")

    # Bypass postprocessor for comparison
    img_t = torch.from_numpy(img.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to("cuda")
    sb = np.zeros(pol.s_dim, dtype=np.float32); sb[:min(len(s), pol.s_dim)] = s[:pol.s_dim]
    state_t = torch.from_numpy(sb).unsqueeze(0).to("cuda")
    lang_ids, lang_mask = pol.student.tokenize_tasks([instr], "cuda")
    batch = {"observation.state": state_t, "task": [instr],
             "observation.language.tokens": lang_ids,
             "observation.language.attention_mask": lang_mask}
    for k in ("observation.images.camera1","observation.images.camera2","observation.images.camera3"):
        batch[k] = img_t
    batch_pp = pol.preprocessor(batch)
    raw_chunk = pol.student.get_action_chunk(batch_pp).detach().cpu().numpy()[0]
    print(f"[diag] raw (no postprocessor): shape={raw_chunk.shape}")
    print(f"[diag]   min={raw_chunk.min(axis=0).tolist()}")
    print(f"[diag]   max={raw_chunk.max(axis=0).tolist()}")
    print(f"[diag]   mean={raw_chunk.mean(axis=0).tolist()}")

    # Cached action stats (target)
    actions = torch.load(f"{CACHE_DIR_FULL}/actions.pt", map_location="cpu", weights_only=False)
    a_flat = actions.float().reshape(-1, actions.shape[-1])
    print(f"[diag] cached actions stats (target distribution):")
    print(f"  min={a_flat.min(axis=0).values.tolist()}")
    print(f"  max={a_flat.max(axis=0).values.tolist()}")
    print(f"  mean={a_flat.mean(axis=0).tolist()}")
    print(f"  std={a_flat.std(axis=0).tolist()}")

    return {"ok": True,
            "post_min": chunk_post.min(axis=0).tolist(),
            "post_max": chunk_post.max(axis=0).tolist(),
            "raw_min": raw_chunk.min(axis=0).tolist(),
            "raw_max": raw_chunk.max(axis=0).tolist()}


@app.local_entrypoint()
def diag_v1():
    print(diag_v1_action_range.remote())


@app.local_entrypoint()
def eval_both(checkpoint: str = "best_ckpt.pt", episodes_per_task: int = 10):
    """Fanout: V1 and V2 sim eval in parallel."""
    handles = [
        eval_checkpoint_remote.spawn(
            arm="V1", checkpoint=checkpoint, episodes_per_task=episodes_per_task),
        eval_checkpoint_remote.spawn(
            arm="V2", checkpoint=checkpoint, episodes_per_task=episodes_per_task),
    ]
    results = [h.get() for h in handles]
    for arm, r in zip(["V1", "V2"], results):
        print(f"[eval] {arm} aggregate={r['total_success_rate']:.2%} "
              f"({r['total_successes']}/{r['total_trials']})")
    return results


# ============================================================================
# Final deliverable: pre-registered decision
# ============================================================================

@app.function(volumes=VOLUMES, timeout=60 * 5)
def write_decision_remote() -> dict:
    """Compare V1 vs V2 sim eval and emit pre-registered decision."""
    import json
    import math
    from pathlib import Path

    def binomial_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
        """Wilson interval."""
        if n == 0:
            return 0.0, 0.0
        p = k / n
        denom = 1.0 + z * z / n
        center = (p + z * z / (2 * n)) / denom
        half = (z / denom) * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
        return max(center - half, 0.0), min(center + half, 1.0)

    out_root = Path(RESULTS_ROOT)
    arms = {}
    for arm in ("V1", "V2"):
        eval_file = out_root / arm / "sim_eval" / "libero_libero_spatial_eval.json"
        train_metrics = out_root / arm / "metrics.json"
        if not eval_file.exists():
            print(f"[decision] missing {eval_file}")
            arms[arm] = None
            continue
        e = json.loads(eval_file.read_text())
        sr = e["total_success_rate"]
        s = e["total_successes"]
        n = e["total_trials"]
        lo, hi = binomial_ci(s, n)
        t = json.loads(train_metrics.read_text()) if train_metrics.exists() else {}
        arms[arm] = {
            "success_rate":  sr,
            "successes":     s,
            "trials":        n,
            "ci_95":         [lo, hi],
            "per_task":      e.get("per_task", {}),
            "best_val_loss": t.get("best", {}).get("val_action_loss"),
            "best_val_step": t.get("best", {}).get("step"),
            "elapsed_seconds": t.get("elapsed_seconds"),
        }

    decision = "incomplete"
    note = ""
    if arms.get("V1") and arms.get("V2"):
        v1 = arms["V1"]["success_rate"]
        v2 = arms["V2"]["success_rate"]
        delta = v2 - v1
        if arms["V1"]["successes"] == 0 and arms["V2"]["successes"] == 0:
            decision = "inconclusive_architecture_broken"
            note = "Both arms 0% — [R44] failure mode reproduced; architecture floor"
        elif delta >= 0.10:
            decision = "PASS_distillation_works"
            note = f"V2 - V1 = +{delta*100:.1f}pp ≥ 10pp threshold"
        elif abs(delta) <= 0.05:
            decision = "FAIL_no_signal"
            note = f"|V2 - V1| = {abs(delta)*100:.1f}pp ≤ 5pp — pivot"
        elif delta <= -0.05:
            decision = "FAIL_distill_hurts"
            note = f"V1 - V2 = +{-delta*100:.1f}pp ≥ 5pp — distillation actively hurts"
        else:
            decision = "marginal"
            note = f"V2 - V1 = +{delta*100:.1f}pp (between 5 and 10 pp)"

    summary = {
        "arms": arms,
        "decision": decision,
        "note": note,
    }
    out = out_root / "quick_validation_decision.json"
    out.write_text(json.dumps(summary, indent=2))
    print(f"[decision] {decision}: {note}")
    print(f"[decision] V1: {arms.get('V1')}")
    print(f"[decision] V2: {arms.get('V2')}")
    print(f"[decision] wrote {out}")
    return summary


@app.local_entrypoint()
def decide():
    print(write_decision_remote.remote())


# ============================================================================
# [R45] action-trace diagnostic — load eval JSON and inspect actions
# ============================================================================

@app.function(volumes=VOLUMES, timeout=60 * 5)
def inspect_traces_remote(arm: str = "V1") -> dict:
    """Load saved eval JSON and dump action statistics per trial.

    Tells us whether actions are in valid range, varied, constant, or NaN.
    Distinguishes 'training broken' (garbage actions) from 'eval broken'
    (sensible actions that env doesn't credit).
    """
    import json
    from pathlib import Path

    eval_path = Path(RESULTS_ROOT) / arm / "sim_eval" / "libero_libero_spatial_eval.json"
    if not eval_path.exists():
        return {"missing": str(eval_path)}
    data = json.loads(eval_path.read_text())
    traces = data["trial_traces"]
    print(f"[traces] {arm} n_trials={len(traces)} aggregate={data['total_success_rate']:.2%}")

    # Per-trial summary table
    print(f"[traces] {'task':>4} {'ep':>3} {'steps':>5} "
          f"{'a_min':>34} {'a_max':>34} {'a_std':>34} {'a_mean':>34}")
    summary = {"per_task": {}, "global": {}}
    for tr in traces[:30]:
        stats = tr.get("action_stats", {})
        a_min = stats.get("min", [])
        a_max = stats.get("max", [])
        a_std = stats.get("std", [])
        a_mean = stats.get("mean", [])
        print(f"[traces] {tr['task_id']:>4d} {tr['episode']:>3d} {tr['steps']:>5d} "
              f"min={[f'{x:.2f}' for x in a_min]} "
              f"max={[f'{x:.2f}' for x in a_max]} "
              f"std={[f'{x:.2f}' for x in a_std]} "
              f"mean={[f'{x:.2f}' for x in a_mean]}")

    # Global stats: are any actions saturating, are stds zero, gripper signed?
    import numpy as np
    all_mins, all_maxs, all_stds, all_means = [], [], [], []
    for tr in traces:
        s = tr.get("action_stats", {})
        if s.get("n_steps", 0) > 0:
            all_mins.append(s["min"])
            all_maxs.append(s["max"])
            all_stds.append(s["std"])
            all_means.append(s["mean"])
    if all_mins:
        mins = np.array(all_mins).min(axis=0)
        maxs = np.array(all_maxs).max(axis=0)
        means_avg = np.array(all_means).mean(axis=0)
        stds_avg = np.array(all_stds).mean(axis=0)
        print(f"[traces] GLOBAL across {len(all_mins)} non-empty trials:")
        print(f"[traces]   per-dim min : {mins.tolist()}")
        print(f"[traces]   per-dim max : {maxs.tolist()}")
        print(f"[traces]   per-dim mean: {means_avg.tolist()}")
        print(f"[traces]   per-dim std : {stds_avg.tolist()}")
        # Gripper (dim 6 if 7-dim, last one)
        if mins.shape[0] >= 7:
            print(f"[traces]   gripper dim={mins.shape[0]-1}: "
                  f"min={mins[-1]:.3f} max={maxs[-1]:.3f} "
                  f"mean={means_avg[-1]:.3f} std={stds_avg[-1]:.3f}")
        summary["global"] = {
            "min": mins.tolist(), "max": maxs.tolist(),
            "mean": means_avg.tolist(), "std": stds_avg.tolist(),
        }
    return summary


@app.local_entrypoint()
def inspect_traces(arm: str = "V1"):
    print(inspect_traces_remote.remote(arm=arm))


# ============================================================================
# Image orientation diagnostic
# ============================================================================

@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 10)
def compare_image_orientations() -> dict:
    """Compare a training-cache image vs an env-rendered image.

    Training images: from /vol/cache/libero_v1_proper/images.pt (HF dataset).
    Env images: render LIBERO with the standard eval pipeline preprocessing.
    Dump pixel signatures and 4-corner pixel values; if env is 180° rotated
    relative to training, we know the policy sees flipped images at eval.
    """
    import numpy as np
    import torch

    # Load one training image (from cache)
    train_imgs = torch.load(
        f"{CACHE_DIR}/images.pt", map_location="cpu", weights_only=False,
    )
    train_img = train_imgs[0].numpy()  # [256, 256, 3] uint8
    print(f"[orient] train shape={train_img.shape} dtype={train_img.dtype}")
    print(f"[orient] train corners:")
    print(f"  TL = {train_img[0,0].tolist()}     TR = {train_img[0,-1].tolist()}")
    print(f"  BL = {train_img[-1,0].tolist()}    BR = {train_img[-1,-1].tolist()}")
    print(f"[orient] train mean={train_img.mean():.1f} std={train_img.std():.1f}")
    # Row gradient: is sky/table top-or-bottom?
    print(f"[orient] train rowmean row0={train_img[0].mean():.1f}, "
          f"row128={train_img[128].mean():.1f}, "
          f"row255={train_img[255].mean():.1f}")

    # Now render an env image
    import torch as _t
    import functools
    _o = _t.load
    _t.load = functools.partial(_o, weights_only=False)
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    bdict = benchmark.get_benchmark_dict()["libero_spatial"]()
    bddl_root = get_libero_path("bddl_files")
    from pathlib import Path
    task = bdict.get_task(0)
    bddl_file = str(Path(bddl_root) / task.problem_folder / task.bddl_file)
    init_states = bdict.get_task_init_states(0)
    env = OffScreenRenderEnv(
        bddl_file_name=bddl_file, camera_heights=256, camera_widths=256,
    )
    env.seed(7)
    env.reset()
    obs = env.set_init_state(init_states[0])
    settle = np.array([0.0,]*6 + [-1.0], dtype=np.float32)
    for _ in range(10):
        obs, _, _, _ = env.step(settle)
    raw_env_img = obs["agentview_image"]  # [256, 256, 3] uint8, NOT rotated
    eval_img = raw_env_img[::-1, ::-1].copy()  # AS USED IN eval_libero.py
    env.close()

    print(f"[orient] env raw shape={raw_env_img.shape} dtype={raw_env_img.dtype}")
    print(f"[orient] env raw corners:")
    print(f"  TL = {raw_env_img[0,0].tolist()}     TR = {raw_env_img[0,-1].tolist()}")
    print(f"  BL = {raw_env_img[-1,0].tolist()}    BR = {raw_env_img[-1,-1].tolist()}")
    print(f"[orient] env raw rowmean row0={raw_env_img[0].mean():.1f}, "
          f"row128={raw_env_img[128].mean():.1f}, "
          f"row255={raw_env_img[255].mean():.1f}")

    print(f"[orient] env [::-1,::-1] (as eval feeds policy) corners:")
    print(f"  TL = {eval_img[0,0].tolist()}     TR = {eval_img[0,-1].tolist()}")
    print(f"  BL = {eval_img[-1,0].tolist()}    BR = {eval_img[-1,-1].tolist()}")
    print(f"[orient] eval rowmean row0={eval_img[0].mean():.1f}, "
          f"row128={eval_img[128].mean():.1f}, "
          f"row255={eval_img[255].mean():.1f}")

    # Diagnosis: which env-orientation more closely matches train?
    # Compute L1 dist between row means
    train_rowmeans = train_img.reshape(256, -1).mean(axis=1)
    raw_rowmeans = raw_env_img.reshape(256, -1).mean(axis=1)
    rot_rowmeans = eval_img.reshape(256, -1).mean(axis=1)
    d_raw_train = float(np.abs(raw_rowmeans - train_rowmeans).mean())
    d_rot_train = float(np.abs(rot_rowmeans - train_rowmeans).mean())
    print(f"[orient] L1(raw_env - train) row-mean = {d_raw_train:.2f}")
    print(f"[orient] L1(rot_env - train) row-mean = {d_rot_train:.2f}")
    print(f"[orient] verdict: train looks more like "
          f"{'raw env (NO rotation)' if d_raw_train < d_rot_train else 'rotated env (WITH 180° rotation)'}")

    return {
        "d_raw_vs_train": d_raw_train,
        "d_rot_vs_train": d_rot_train,
        "verdict": "raw" if d_raw_train < d_rot_train else "rotated",
    }


@app.local_entrypoint()
def compare_orient():
    print(compare_image_orientations.remote())


# ============================================================================
# State convention diagnostic
# ============================================================================

@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 10)
def compare_states() -> dict:
    """Compare a state from cache (HF dataset) vs a freshly-extracted env state."""
    import functools
    from pathlib import Path

    import numpy as np
    import torch
    states_cache = torch.load(
        f"{CACHE_DIR}/states.pt", map_location="cpu", weights_only=False,
    )
    task_idx_cache = torch.load(
        f"{CACHE_DIR}/task_indices.pt", map_location="cpu", weights_only=False,
    )
    # First chunk belongs to some task; print
    print(f"[state] cache state[0]: {states_cache[0].tolist()}")
    print(f"[state] cache state[0].shape = {tuple(states_cache[0].shape)}")
    print(f"[state] cache task[0]={int(task_idx_cache[0])}")

    # Per-dim stats across whole cache
    s = states_cache.float()
    print(f"[state] cache per-dim mean = {s.mean(dim=0).tolist()}")
    print(f"[state] cache per-dim std  = {s.std(dim=0).tolist()}")
    print(f"[state] cache per-dim min  = {s.min(dim=0).values.tolist()}")
    print(f"[state] cache per-dim max  = {s.max(dim=0).values.tolist()}")

    # Env-state extraction (same as eval_libero._extract_state)
    _o = torch.load
    torch.load = functools.partial(_o, weights_only=False)
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from src.vla.eval_libero import _extract_state

    bdict = benchmark.get_benchmark_dict()["libero_spatial"]()
    bddl_root = get_libero_path("bddl_files")
    task = bdict.get_task(0)
    bddl_file = str(Path(bddl_root) / task.problem_folder / task.bddl_file)
    init_states = bdict.get_task_init_states(0)
    env = OffScreenRenderEnv(
        bddl_file_name=bddl_file, camera_heights=256, camera_widths=256,
    )
    env.seed(7)
    env.reset()
    obs = env.set_init_state(init_states[0])
    settle = np.array([0.0,]*6 + [-1.0], dtype=np.float32)
    for _ in range(10):
        obs, _, _, _ = env.step(settle)
    env_state = _extract_state(obs)
    print(f"[state] env _extract_state: {env_state.tolist()}")
    print(f"[state] env state shape: {env_state.shape}")
    print(f"[state] obs keys: {list(obs.keys())[:20]}")
    print(f"[state] obs.robot0_eef_pos = {obs.get('robot0_eef_pos')}")
    print(f"[state] obs.robot0_eef_quat = {obs.get('robot0_eef_quat')}")
    print(f"[state] obs.robot0_gripper_qpos = {obs.get('robot0_gripper_qpos')}")
    if "robot0_joint_pos" in obs:
        print(f"[state] obs.robot0_joint_pos = {obs.get('robot0_joint_pos')}")
    if "robot0_joint_pos_cos" in obs:
        print(f"[state] obs.robot0_joint_pos_cos = {obs.get('robot0_joint_pos_cos')}")
    env.close()

    return {
        "cache_mean": s.mean(dim=0).tolist(),
        "cache_std": s.std(dim=0).tolist(),
        "env_state": env_state.tolist(),
    }


@app.local_entrypoint()
def compare_state():
    print(compare_states.remote())


# ============================================================================
# [R46] Pipeline validation: published SmolVLA-LIBERO checkpoint
# ============================================================================

@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 60 * 2)
def eval_published_smolvla_libero_remote(
    repo_id: str = "HuggingFaceVLA/smolvla_libero",
    episodes_per_task: int = 10,
) -> dict:
    """Plug a published LIBERO-finetuned SmolVLA into a multi-camera eval loop.

    Differences from run_libero_eval:
      - Uses TWO LIBERO cameras (agentview = .image, eye_in_hand = .image2),
        not a duplicated single-camera feed.
      - Auto-discovers VISUAL keys from policy.config.input_features.

    Pre-registered question: can OUR pipeline register a working policy?
    Decision criteria:
      - ≥40% sim       → pipeline works, our training is the bug
      - 0% sim         → pipeline broken, must fix before any extraction work
      - in-between     → partial issue, debug specific component
    """
    import functools
    import json
    import time
    from collections import deque
    from pathlib import Path

    import numpy as np
    import torch
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from src.vla.eval_libero import MAX_STEPS, _extract_state

    print(f"[pub] loading {repo_id}")
    policy = SmolVLAPolicy.from_pretrained(repo_id)
    policy.eval()
    policy.to("cuda")
    cfg = policy.config
    chunk = int(cfg.chunk_size)
    print(f"[pub] config: chunk_size={chunk} n_action_steps={cfg.n_action_steps} "
          f"max_action_dim={cfg.max_action_dim} max_state_dim={cfg.max_state_dim}")
    print(f"[pub] action_feature={cfg.action_feature} "
          f"robot_state_feature={cfg.robot_state_feature}")
    print(f"[pub] input_features keys: {list(cfg.input_features.keys())}")
    tok = policy.model.vlm_with_expert.processor.tokenizer
    tok_max = int(getattr(cfg, "tokenizer_max_length", 48))

    a_dim = int(cfg.action_feature.shape[0])
    s_dim = int(cfg.robot_state_feature.shape[0])
    img_keys = [k for k, v in cfg.input_features.items()
                if v.type.name == "VISUAL"]
    print(f"[pub] camera_keys={img_keys} action_dim={a_dim} state_dim={s_dim}")

    @torch.no_grad()
    def predict_chunk(agent_img: np.ndarray, wrist_img: np.ndarray,
                      state: np.ndarray, instruction: str) -> np.ndarray:
        def to_chw(x):
            t = torch.from_numpy(x.astype(np.float32) / 255.0).permute(2, 0, 1)
            return t.unsqueeze(0).to("cuda")
        agent_t = to_chw(agent_img)
        wrist_t = to_chw(wrist_img)
        s = np.zeros(int(cfg.max_state_dim), dtype=np.float32)
        s[:min(len(state), s_dim)] = state[:s_dim]
        state_t = torch.from_numpy(s).unsqueeze(0).to("cuda")
        toks = tok([instruction], padding="max_length", max_length=tok_max,
                   truncation=True, return_tensors="pt")
        batch = {
            "observation.state": state_t,
            "observation.language.tokens": toks["input_ids"].to("cuda"),
            "observation.language.attention_mask": toks["attention_mask"].to("cuda").bool(),
            "task": [instruction],
        }
        # Assign cameras: first key gets agentview, second key gets wrist.
        # If more than 2 keys, duplicate agentview into the rest (unlikely).
        if len(img_keys) >= 1:
            batch[img_keys[0]] = agent_t
        if len(img_keys) >= 2:
            batch[img_keys[1]] = wrist_t
        for k in img_keys[2:]:
            batch[k] = agent_t
        actions = policy._get_action_chunk(batch)
        return actions[0].detach().cpu().numpy().astype(np.float32)

    # Patch torch.load for LIBERO init_states pickle
    _o = torch.load
    torch.load = functools.partial(_o, weights_only=False)
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    bench = benchmark.get_benchmark_dict()["libero_spatial"]()
    n_tasks = bench.n_tasks
    max_steps = MAX_STEPS["libero_spatial"]
    bddl_root = Path(get_libero_path("bddl_files"))
    settle_action = np.array([0.0]*6 + [-1.0], dtype=np.float32)

    out_dir = Path(f"{RESULTS_ROOT}/pub_smolvla_libero")
    out_dir.mkdir(parents=True, exist_ok=True)

    per_task = {}
    total_success = 0
    total_trials = 0
    trial_traces = []
    t_start = time.time()
    print(f"[pub-eval] suite=libero_spatial tasks={n_tasks} "
          f"episodes_per_task={episodes_per_task} max_steps={max_steps}")

    for task_id in range(n_tasks):
        task = bench.get_task(task_id)
        bddl_file = str(bddl_root / task.problem_folder / task.bddl_file)
        init_states = bench.get_task_init_states(task_id)
        n_eps = min(episodes_per_task, len(init_states))
        env = OffScreenRenderEnv(bddl_file_name=bddl_file,
                                 camera_heights=256, camera_widths=256)
        env.seed(7)
        task_success = 0
        for ep in range(n_eps):
            env.reset()
            obs = env.set_init_state(init_states[ep])
            for _ in range(10):
                obs, _, _, _ = env.step(settle_action)
            action_plan = deque()
            success = False
            success_step = None
            executed = []
            for step in range(max_steps):
                if not action_plan:
                    agent_img = obs["agentview_image"][::-1, ::-1].copy()
                    wrist_img = obs["robot0_eye_in_hand_image"][::-1, ::-1].copy()
                    state = _extract_state(obs)
                    chunk_a = predict_chunk(agent_img, wrist_img, state, task.language)
                    for a in chunk_a[:5]:
                        action_plan.append(a)
                a = action_plan.popleft()
                obs, reward, done, info = env.step(a)
                executed.append(np.asarray(a, dtype=np.float32))
                if reward > 0.0:
                    success = True
                    success_step = step
                    break
                if done:
                    break
            task_success += int(success)
            acts = np.stack(executed, axis=0) if executed else np.zeros((0, 7))
            trial_traces.append({
                "task_id": task_id, "episode": ep, "success": int(success),
                "steps": step + 1, "success_step": success_step,
                "action_stats": {
                    "min": acts.min(axis=0).tolist() if len(acts) else [],
                    "max": acts.max(axis=0).tolist() if len(acts) else [],
                    "mean": acts.mean(axis=0).tolist() if len(acts) else [],
                    "std": acts.std(axis=0).tolist() if len(acts) else [],
                    "n_steps": int(len(acts)),
                },
            })
        env.close()
        per_task[task.language] = {
            "task_id": task_id, "n_episodes": n_eps,
            "successes": task_success, "success_rate": task_success / n_eps,
        }
        total_success += task_success
        total_trials += n_eps
        elapsed = time.time() - t_start
        print(f"[pub-eval] task {task_id+1}/{n_tasks} '{task.language[:50]}' "
              f"{task_success}/{n_eps} = {task_success/n_eps:.2%} "
              f"(elapsed {elapsed:.0f}s)")

    result = {
        "repo_id": repo_id,
        "task_suite": "libero_spatial",
        "total_success_rate": total_success / max(total_trials, 1),
        "total_successes": total_success,
        "total_trials": total_trials,
        "per_task": per_task,
        "trial_traces": trial_traces,
        "elapsed_seconds": time.time() - t_start,
    }
    (out_dir / "libero_libero_spatial_eval.json").write_text(json.dumps(result, indent=2))
    print(f"[pub-eval] AGGREGATE {total_success}/{total_trials} = "
          f"{total_success/max(total_trials,1):.2%}")
    return result


@app.local_entrypoint()
def eval_published(
    repo_id: str = "HuggingFaceVLA/smolvla_libero",
    episodes_per_task: int = 10,
):
    print(eval_published_smolvla_libero_remote.remote(
        repo_id=repo_id, episodes_per_task=episodes_per_task,
    ))


# ============================================================================
# Inspect published ckpt's dataset_stats (normalization buffers)
# ============================================================================

@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 10)
def inspect_pub_stats_remote(repo_id: str = "HuggingFaceVLA/smolvla_libero") -> dict:
    """Hunt for normalization stats on a published ckpt.

    SmolVLAPolicy itself has no Normalize layer per lerobot main, but
    from_pretrained may attach dataset_stats. Find them and report.
    """
    import json

    import torch
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    policy = SmolVLAPolicy.from_pretrained(repo_id)

    # Check policy attributes for stats
    stats_attrs = [a for a in dir(policy) if "stats" in a.lower() or "norm" in a.lower()]
    print(f"[stats] policy attrs matching stats/norm: {stats_attrs}")
    for a in stats_attrs:
        try:
            v = getattr(policy, a)
            if callable(v) or v is None:
                continue
            print(f"[stats] policy.{a}: type={type(v).__name__}")
            if isinstance(v, dict):
                print(f"  keys: {list(v.keys())}")
                for k, sub in v.items():
                    if isinstance(sub, dict):
                        print(f"  [{k}] subkeys: {list(sub.keys())}")
                        for sk, sv in sub.items():
                            if torch.is_tensor(sv):
                                print(f"    {sk}: shape={tuple(sv.shape)} "
                                      f"vals={sv.flatten()[:8].tolist()}")
        except Exception as e:
            print(f"  err {a}: {e}")

    # Check policy.model
    model_attrs = [a for a in dir(policy.model)
                   if "stats" in a.lower() or "norm" in a.lower()]
    print(f"[stats] policy.model attrs matching: {model_attrs}")
    for a in model_attrs:
        try:
            v = getattr(policy.model, a)
            if callable(v) or v is None:
                continue
            print(f"[stats] policy.model.{a}: type={type(v).__name__}")
        except Exception:
            pass

    # Check buffers for Normalize-like layers
    print(f"[stats] all top-level submodules:")
    for name, mod in policy.named_children():
        print(f"  {name}: {type(mod).__name__}")
    print(f"[stats] all buffers (first 30):")
    for i, (name, buf) in enumerate(policy.named_buffers()):
        if i >= 30:
            break
        print(f"  {name}: shape={tuple(buf.shape)} dtype={buf.dtype}")

    # Try the standard lerobot from_pretrained loader path with dataset_stats kwarg
    # if it exists in the repo
    from huggingface_hub import hf_hub_download
    try:
        stats_path = hf_hub_download(repo_id, "dataset_stats.safetensors")
        print(f"[stats] downloaded dataset_stats.safetensors from {repo_id}")
        from safetensors.torch import load_file
        stats = load_file(stats_path)
        for k, v in stats.items():
            print(f"  {k}: shape={tuple(v.shape)} vals={v.flatten()[:8].tolist()}")
        return {"has_stats_safetensors": True, "stats_keys": list(stats.keys())}
    except Exception as e:
        print(f"[stats] no dataset_stats.safetensors: {e}")

    return {"has_stats_safetensors": False}


@app.local_entrypoint()
def inspect_pub_stats(repo_id: str = "HuggingFaceVLA/smolvla_libero"):
    print(inspect_pub_stats_remote.remote(repo_id=repo_id))


# ============================================================================
# [R47] Pipeline positive-control: any published LIBERO VLA, via lerobot's
# make_pre_post_processors (the proper normalize/unnormalize path).
# ============================================================================

def _load_policy(repo_id: str, policy_type: str):
    """Load a lerobot VLA policy by family. Returns (policy, postprocessor).

    Uses make_pre_post_processors so action outputs are properly unnormalized
    — addresses the missing-normalize issue surfaced in [R46].
    """
    from lerobot.policies import make_pre_post_processors
    if policy_type == "smolvla":
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy as P
    elif policy_type == "pi05":
        from lerobot.policies.pi05 import PI05Policy as P
    elif policy_type == "pi0":
        from lerobot.policies.pi0 import PI0Policy as P
    else:
        raise ValueError(f"unknown policy_type {policy_type!r}")
    policy = P.from_pretrained(repo_id)
    pre, post = make_pre_post_processors(policy.config, pretrained_path=repo_id)
    return policy, pre, post


@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 60 * 2)
def eval_pub_normalized_remote(
    repo_id: str,
    policy_type: str = "smolvla",   # "smolvla" | "pi05" | "pi0"
    episodes_per_task: int = 3,
) -> dict:
    """Eval a published VLA through lerobot's normalize/unnormalize pipeline.

    Differences from eval_published_smolvla_libero_remote:
      - Uses make_pre_post_processors to apply normalize on inputs and
        unnormalize on outputs (the missing step that made [R46] pub eval
        produce out-of-distribution actions).
      - Generic over policy_type so we can test pi05 (different team) and
        smolvla (with shim) through the same code path.
    """
    import functools
    import json
    import time
    from collections import deque
    from pathlib import Path

    import numpy as np
    import torch

    from src.vla.eval_libero import MAX_STEPS, _extract_state

    print(f"[pub-norm] loading {repo_id} as {policy_type}")
    policy, preprocessor, postprocessor = _load_policy(repo_id, policy_type)
    policy.eval()
    policy.to("cuda")
    cfg = policy.config
    chunk = int(cfg.chunk_size)
    a_dim = int(cfg.action_feature.shape[0])
    s_dim = int(cfg.robot_state_feature.shape[0])
    img_keys = [k for k, v in cfg.input_features.items()
                if v.type.name == "VISUAL"]
    print(f"[pub-norm] chunk={chunk} action_dim={a_dim} state_dim={s_dim}")
    print(f"[pub-norm] camera_keys={img_keys}")

    tok = None
    tok_max = int(getattr(cfg, "tokenizer_max_length", 48))
    if hasattr(policy.model, "vlm_with_expert"):
        tok = policy.model.vlm_with_expert.processor.tokenizer

    @torch.no_grad()
    def predict_chunk(agent_img, wrist_img, state, instruction):
        def to_chw(x):
            t = torch.from_numpy(x.astype(np.float32) / 255.0).permute(2, 0, 1)
            return t.unsqueeze(0).to("cuda")
        agent_t = to_chw(agent_img)
        wrist_t = to_chw(wrist_img)
        # State must match cfg.robot_state_feature.shape[0] (= s_dim) so the
        # normalize buffer aligns. Slice/pad to s_dim (NOT max_state_dim).
        s = np.zeros(s_dim, dtype=np.float32)
        s[:min(len(state), s_dim)] = state[:s_dim]
        state_t = torch.from_numpy(s).unsqueeze(0).to("cuda")
        batch = {
            "observation.state": state_t,
            "task": [instruction],
        }
        if tok is not None:
            toks = tok([instruction], padding="max_length", max_length=tok_max,
                       truncation=True, return_tensors="pt")
            batch["observation.language.tokens"] = toks["input_ids"].to("cuda")
            batch["observation.language.attention_mask"] = toks["attention_mask"].to("cuda").bool()
        if len(img_keys) >= 1:
            batch[img_keys[0]] = agent_t
        if len(img_keys) >= 2:
            batch[img_keys[1]] = wrist_t
        for k in img_keys[2:]:
            batch[k] = agent_t
        # Apply normalize pipeline
        batch = preprocessor(batch)
        # Get raw chunk — API name varies across families.
        chunk_fn = getattr(policy, "predict_action_chunk", None) \
                   or getattr(policy, "_get_action_chunk")
        actions = chunk_fn(batch)
        # Apply unnormalize pipeline
        actions = postprocessor(actions)
        return actions[0].detach().cpu().numpy().astype(np.float32)

    # LIBERO setup
    _o = torch.load
    torch.load = functools.partial(_o, weights_only=False)
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    bench = benchmark.get_benchmark_dict()["libero_spatial"]()
    n_tasks = bench.n_tasks
    max_steps = MAX_STEPS["libero_spatial"]
    bddl_root = Path(get_libero_path("bddl_files"))
    settle_action = np.array([0.0] * 6 + [-1.0], dtype=np.float32)

    safe_id = repo_id.replace("/", "_")
    out_dir = Path(f"{RESULTS_ROOT}/pub_norm_{safe_id}")
    out_dir.mkdir(parents=True, exist_ok=True)

    per_task = {}
    total_success = 0
    total_trials = 0
    trial_traces = []
    t_start = time.time()
    print(f"[pub-norm-eval] suite=libero_spatial tasks={n_tasks} "
          f"episodes_per_task={episodes_per_task} max_steps={max_steps}")

    for task_id in range(n_tasks):
        task = bench.get_task(task_id)
        bddl_file = str(bddl_root / task.problem_folder / task.bddl_file)
        init_states = bench.get_task_init_states(task_id)
        n_eps = min(episodes_per_task, len(init_states))
        env = OffScreenRenderEnv(bddl_file_name=bddl_file,
                                 camera_heights=256, camera_widths=256)
        env.seed(7)
        task_success = 0
        for ep in range(n_eps):
            env.reset()
            obs = env.set_init_state(init_states[ep])
            for _ in range(10):
                obs, _, _, _ = env.step(settle_action)
            plan = deque()
            success = False
            success_step = None
            executed = []
            for step in range(max_steps):
                if not plan:
                    agent_img = obs["agentview_image"][::-1, ::-1].copy()
                    wrist_img = obs["robot0_eye_in_hand_image"][::-1, ::-1].copy()
                    state = _extract_state(obs)
                    chunk_a = predict_chunk(agent_img, wrist_img, state, task.language)
                    for a in chunk_a[:5]:
                        plan.append(a)
                a = plan.popleft()
                obs, reward, done, info = env.step(a)
                executed.append(np.asarray(a, dtype=np.float32))
                if reward > 0.0:
                    success = True
                    success_step = step
                    break
                if done:
                    break
            task_success += int(success)
            acts = np.stack(executed, axis=0) if executed else np.zeros((0, 7))
            trial_traces.append({
                "task_id": task_id, "episode": ep, "success": int(success),
                "steps": step + 1, "success_step": success_step,
                "action_stats": {
                    "min": acts.min(axis=0).tolist() if len(acts) else [],
                    "max": acts.max(axis=0).tolist() if len(acts) else [],
                    "mean": acts.mean(axis=0).tolist() if len(acts) else [],
                    "std": acts.std(axis=0).tolist() if len(acts) else [],
                    "n_steps": int(len(acts)),
                },
            })
        env.close()
        per_task[task.language] = {
            "task_id": task_id, "n_episodes": n_eps,
            "successes": task_success, "success_rate": task_success / n_eps,
        }
        total_success += task_success
        total_trials += n_eps
        elapsed = time.time() - t_start
        print(f"[pub-norm-eval] task {task_id+1}/{n_tasks} '{task.language[:50]}' "
              f"{task_success}/{n_eps} = {task_success/n_eps:.2%} "
              f"(elapsed {elapsed:.0f}s)")

    result = {
        "repo_id": repo_id, "policy_type": policy_type,
        "task_suite": "libero_spatial",
        "total_success_rate": total_success / max(total_trials, 1),
        "total_successes": total_success,
        "total_trials": total_trials,
        "per_task": per_task,
        "trial_traces": trial_traces,
        "elapsed_seconds": time.time() - t_start,
    }
    (out_dir / "libero_libero_spatial_eval.json").write_text(json.dumps(result, indent=2))
    print(f"[pub-norm-eval] AGGREGATE {total_success}/{total_trials} = "
          f"{total_success/max(total_trials,1):.2%}")
    return result


@app.local_entrypoint()
def eval_pub_normalized(
    repo_id: str = "HuggingFaceVLA/smolvla_libero",
    policy_type: str = "smolvla",
    episodes_per_task: int = 3,
):
    print(eval_pub_normalized_remote.remote(
        repo_id=repo_id, policy_type=policy_type,
        episodes_per_task=episodes_per_task,
    ))
