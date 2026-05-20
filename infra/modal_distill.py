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
RESULTS_ROOT = "/vol/results/quick_validation"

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
