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

from infra.image_base import add_local_repo

APP_NAME = "ntm-vla-distill"


def distill_image() -> modal.Image:
    """Python 3.12 (lerobot main needs >=3.12) + torch 2.6 + LIBERO + lerobot."""
    return (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install(
            "git",
            "libegl1", "libgles2", "libglvnd0", "libgl1",
            "libosmesa6", "libglfw3",
            "libglib2.0-0", "libsm6", "libxext6", "libxrender1", "libgomp1",
        )
        .pip_install(
            "torch==2.6.0",
            "torchvision==0.21.0",
            "transformers>=4.46,<6",
            "accelerate>=1.10,<2",
            "safetensors>=0.5,<1",
            "numpy<2",
            "Pillow",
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
            # lerobot[smolvla] needs Python >=3.12; we provide that.
            # Use --no-deps to keep our torch 2.6 pin (lerobot wants 2.7+).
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
RESULTS_ROOT = "/vol/results/quick_validation"

hf_secret = modal.Secret.from_name("hf-token")
app = modal.App(APP_NAME, image=image, secrets=[hf_secret])


# ============================================================================
# Pre-flight #1: SmolVLA load + architecture probe
# ============================================================================

@app.function(gpu="H100", volumes=VOLUMES, timeout=60 * 20)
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

@app.function(gpu="H100", volumes=VOLUMES, timeout=60 * 5)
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

@app.function(gpu="H100", volumes=VOLUMES, timeout=60 * 60)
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

@app.function(gpu="H100", volumes=VOLUMES, timeout=60 * 60 * 6)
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
# Pre-flight #4: random-policy sanity for run_libero_eval
# ============================================================================

@app.function(gpu="H100", volumes=VOLUMES, timeout=60 * 60)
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

@app.function(gpu="H100", volumes=VOLUMES, timeout=60 * 60 * 3)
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
