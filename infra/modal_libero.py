# GPU policy: only B200 / H200. Never H100, A100, L40S, or lower tier.
# Per project agreement — most powerful Modal GPU only.
"""Modal app for LIBERO sim-rollout eval of Gemma-substrate VLA policies.

Separate from infra/modal_vla.py because the image is heavier (MuJoCo+LIBERO
adds ~10 GB of system + Python deps). Splitting keeps cache/train iterations fast.

Image deps:
  - apt: libegl1 libgles2 libglvnd0 libgl1 libosmesa6 libglfw3 (EGL headless)
  - env: MUJOCO_GL=egl (must be on image, not function — silent fallback otherwise)
  - pip: torch + transformers (for Gemma), lerobot[libero] (MuJoCo, robosuite, libero)

Volumes:
  gemma-4-31b           read  - weights
  ntm-vla-results       read  - trained checkpoints
  ntm-vla-libero-assets rw    - BDDL task assets (~10 GB on first run, then cached)
  ntm-vla-results       rw    - eval JSON outputs

GPU: H200 (needs to fit Gemma 4 31B vision tower + slice in VRAM during eval;
LIBERO env runs on the same container, headless EGL).

Usage:
    modal run -m infra.modal_libero::eval \\
        --checkpoint /vol/results/p_baseline/best_checkpoint.pt \\
        --slice-start 30 --slice-end 35

    modal run -m infra.modal_libero::eval_matrix \\
        --strategies "30-35,24-29" \\
        --episodes-per-task 50

See `research/2026-05-18_research_decisions.md` [V21], [V22], [V23], [D13].
"""
from __future__ import annotations

import modal

from infra.image_base import vla_image_base, add_local_repo

APP_NAME = "ntm-vla-libero"

# Eval pipeline image. Layered on the shared base:
#   1. apt: EGL stack (headless MuJoCo) + OpenCV system libs + git
#   2. env: MUJOCO_GL=egl set on image (must NOT be set at function-entry —
#      MuJoCo decides backend on first import; runtime env doesn't help)
#   3. pip: LIBERO transitive deps that --no-deps below skips
#   4. run_commands: clone LIBERO + editable install + bake config (so
#      LIBERO's interactive first-import prompt doesn't EOFError at runtime)
#
# numpy<2 because robosuite==1.4.1 doesn't support numpy 2.x.
image = add_local_repo(
    vla_image_base(numpy_constraint="<2")
    .apt_install(
        "git",                                       # for git clone LIBERO
        "libegl1", "libgles2", "libglvnd0", "libgl1",
        "libosmesa6", "libglfw3",
        # OpenCV (cv2) runtime deps for headless robosuite
        "libglib2.0-0", "libsm6", "libxext6", "libxrender1", "libgomp1",
    )
    .env({
        "MUJOCO_GL": "egl",
        "PYOPENGL_PLATFORM": "egl",
        "NVIDIA_DRIVER_CAPABILITIES": "compute,graphics,utility,video",
    })
    .pip_install(
        "imageio",
        "mujoco>=3.1.6",
        "robosuite==1.4.1",        # LIBERO uses 1.4.x APIs (single_arm_env);
                                    # 1.5 reorganized envs and breaks LIBERO
        "gymnasium",
        "gym",                     # LIBERO uses old OpenAI gym, not gymnasium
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
        "peft>=0.10",              # LoRA wrappers for S5 + S4 strategies
        "datasets",                # streaming LIBERO HF dataset for S4 train
        # FAST+ tokenizer (physical-intelligence/fast on HF) chain:
        # scipy (DCT, already above) + sentencepiece + protobuf + tiktoken
        # (HF's FastTokenizer needs one of {sentencepiece, tiktoken} for
        # the slow→fast conversion step; sentencepiece alone wasn't enough
        # in the earlier attempt, so include both).
        "sentencepiece",
        "protobuf",
        "tiktoken",
    )
    .run_commands(
        "git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git /opt/libero",
        "cd /opt/libero && pip install --no-deps -e .",
        "echo 'N' | python -c 'import libero.libero' || true",
    )
)

vol_gemma = modal.Volume.from_name("gemma-4-31b", create_if_missing=False)
vol_results = modal.Volume.from_name("ntm-vla-results", create_if_missing=True)
vol_libero = modal.Volume.from_name("ntm-vla-libero-assets", create_if_missing=True)
vol_cache = modal.Volume.from_name("ntm-vla-cache", create_if_missing=True)

VOLUMES = {
    "/vol/weights":       vol_gemma,
    "/vol/results":       vol_results,
    "/vol/libero_assets": vol_libero,
    "/vol/cache":         vol_cache,    # vision tokens cache for S5+ training
}
GEMMA = "/vol/weights"
RESULTS = "/vol/results"

hf_secret = modal.Secret.from_name("hf-token")
app = modal.App(APP_NAME, image=image, secrets=[hf_secret])


# ---------- Functions ----------

@app.function(volumes=VOLUMES, timeout=60 * 10)
def schema_probe() -> dict:
    """Print Gemma 4 multimodal schema (vision marker token, input layout).

    Needed to implement schema-correct language conditioning that doesn't
    break training per [R25] [V27]. Cheap CPU probe.
    """
    from src.vla.schema import probe_gemma_schema
    return probe_gemma_schema(GEMMA)


@app.function(volumes=VOLUMES, timeout=60 * 10)
def schema_probe_chat() -> dict:
    """Probe Gemma 4 multimodal schema via apply_chat_template — the path
    that ACTUALLY expands image tokens. Previous probe_gemma_schema fed
    raw text + images and got vision_positions_count=0 (no expansion).
    """
    import numpy as np
    import torch
    from PIL import Image
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(GEMMA)
    tok = getattr(processor, "tokenizer", processor)
    print(f"[chat] processor type: {type(processor).__name__}")

    # Find image marker(s)
    image_ids = {}
    for name in ("<image_soft_token>", "<image>", "<|image|>",
                 "<start_of_image>", "<end_of_image>", "<image_pad>"):
        tid = tok.convert_tokens_to_ids(name)
        if tid is not None and tid != tok.unk_token_id:
            image_ids[name] = tid
    print(f"[chat] image-related token ids: {image_ids}")

    dummy = Image.fromarray(np.full((224, 224, 3), 128, dtype=np.uint8))
    messages = [
        {"role": "user", "content": [
            {"type": "image", "image": dummy},
            {"type": "text", "text": "pick up the bowl"},
        ]}
    ]
    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    print(f"[chat] output keys: {list(inputs.keys())}")
    for k, v in inputs.items():
        if torch.is_tensor(v):
            print(f"[chat]   {k}: shape={tuple(v.shape)} dtype={v.dtype}")
    ids = inputs["input_ids"][0]
    print(f"[chat] input_ids len={ids.numel()}")
    # Decode rendered template
    decoded = tok.decode(ids.tolist())
    print(f"[chat] decoded (first 400 chars):\n{decoded[:400]}")
    print(f"[chat] decoded (last 200 chars):\n{decoded[-200:]}")
    # Count each image-related token
    counts = {}
    for name, tid in image_ids.items():
        c = (ids == tid).sum().item()
        counts[name] = int(c)
    print(f"[chat] image-token counts in input_ids: {counts}")
    # mm_token_type_ids analysis
    if "mm_token_type_ids" in inputs:
        mmt = inputs["mm_token_type_ids"][0]
        uniques = torch.unique(mmt, return_counts=True)
        print(f"[chat] mm_token_type_ids unique: "
              f"vals={uniques[0].tolist()} counts={uniques[1].tolist()}")
    return {
        "input_ids_len": int(ids.numel()),
        "image_token_counts": counts,
        "image_ids": image_ids,
    }


@app.local_entrypoint()
def schema_chat():
    """Probe schema via chat template (the path that actually expands images)."""
    print(schema_probe_chat.remote())


@app.function(volumes=VOLUMES, timeout=60 * 10)
def schema_probe_deep() -> dict:
    """Deeper schema probe: inspect mm_token_type_ids semantics + image_position_ids
    semantics + vocab around the image tokens. Gemma 4 processor returns a
    SHORT input_ids (text-only) plus a SEPARATE image stream (pixel_values).
    Need to understand HOW fusion happens so we can build the right pre-slice
    cache feed.
    """
    import numpy as np
    import torch
    from PIL import Image
    from transformers import AutoProcessor, AutoConfig

    cfg = AutoConfig.from_pretrained(GEMMA)
    print(f"[deep] config type: {type(cfg).__name__}")
    print(f"[deep] config keys: {sorted([k for k in dir(cfg) if not k.startswith('_')])[:30]}")
    for attr in ("vision_config", "text_config", "image_token_index",
                 "image_token_id", "vision_token_id", "boi_token_index",
                 "eoi_token_index", "image_seq_length",
                 "mm_tokens_per_image", "image_size", "patch_size"):
        if hasattr(cfg, attr):
            v = getattr(cfg, attr)
            if hasattr(v, "__dict__"):
                print(f"[deep] cfg.{attr}: <{type(v).__name__}>")
            else:
                print(f"[deep] cfg.{attr} = {v}")

    processor = AutoProcessor.from_pretrained(GEMMA)
    tok = getattr(processor, "tokenizer", processor)
    print(f"[deep] processor: {type(processor).__name__}, tokenizer: {type(tok).__name__}")

    # All special tokens
    print(f"[deep] special tokens: {tok.special_tokens_map}")
    print(f"[deep] additional_special_tokens: {tok.additional_special_tokens[:20] if hasattr(tok, 'additional_special_tokens') else 'n/a'}")

    # Just run processor and inspect ALL outputs in detail
    dummy = Image.fromarray(np.full((224, 224, 3), 128, dtype=np.uint8))
    inputs = processor(text="pick up the bowl", images=[dummy], return_tensors="pt")
    print(f"[deep] processor outputs:")
    for k, v in inputs.items():
        if torch.is_tensor(v):
            print(f"[deep]   {k}: shape={tuple(v.shape)} dtype={v.dtype}")
            if v.numel() < 30:
                print(f"[deep]     values: {v.tolist()}")
    ids = inputs["input_ids"][0]
    print(f"[deep] decoded text: {tok.decode(ids.tolist())!r}")
    if "mm_token_type_ids" in inputs:
        mmt = inputs["mm_token_type_ids"][0]
        print(f"[deep] mm_token_type_ids per-position: {mmt.tolist()}")
    if "image_position_ids" in inputs:
        ipi = inputs["image_position_ids"][0]
        print(f"[deep] image_position_ids first/last few: "
              f"first={ipi[:3].tolist()} last={ipi[-3:].tolist()} "
              f"shape={tuple(ipi.shape)}")

    # Examine the processor's image_processor for grid info
    if hasattr(processor, "image_processor"):
        ip = processor.image_processor
        print(f"[deep] image_processor: {type(ip).__name__}")
        for attr in ("size", "patch_size", "image_seq_length", "do_pan_and_scan",
                     "do_normalize", "image_mean", "do_resize"):
            if hasattr(ip, attr):
                print(f"[deep]   ip.{attr} = {getattr(ip, attr)}")
    return {"ok": True}


@app.local_entrypoint()
def schema_deep():
    """Deep schema probe — get the fusion semantics."""
    print(schema_probe_deep.remote())


@app.function(volumes=VOLUMES, timeout=60 * 10)
def schema_probe_boi() -> dict:
    """Test if including the BOI marker in text triggers image-token expansion.
    Gemma 4: boi='<|image>', eoi='<image|>', soft='<|image|>'×280."""
    import numpy as np
    import torch
    from PIL import Image
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(GEMMA)
    tok = getattr(processor, "tokenizer", processor)
    boi = "<|image>"
    eoi = "<image|>"
    soft = "<|image|>"
    soft_id = tok.convert_tokens_to_ids(soft)
    boi_id = tok.convert_tokens_to_ids(boi)
    eoi_id = tok.convert_tokens_to_ids(eoi)
    print(f"[boi] tokens: boi={boi_id} eoi={eoi_id} soft={soft_id}")

    dummy = Image.fromarray(np.full((224, 224, 3), 128, dtype=np.uint8))
    for label, txt in [
        ("just_boi",       f"{boi}pick up the bowl"),
        ("boi_eoi_pair",   f"{boi}{eoi} pick up the bowl"),
        ("soft_in_text",   f"{soft}pick up the bowl"),
        ("template_full",  f"{boi}{soft * 280}{eoi} pick up the bowl"),
    ]:
        print(f"\n[boi] === case: {label!r} | text={txt[:40]!r}{'...' if len(txt)>40 else ''}")
        try:
            inputs = processor(text=txt, images=[dummy], return_tensors="pt")
        except Exception as e:
            print(f"[boi]   ERROR: {type(e).__name__}: {e}")
            continue
        ids = inputs["input_ids"][0]
        print(f"[boi]   input_ids len={ids.numel()}")
        print(f"[boi]   counts: soft={(ids==soft_id).sum().item()} "
              f"boi={(ids==boi_id).sum().item()} eoi={(ids==eoi_id).sum().item()}")
        if "mm_token_type_ids" in inputs:
            mmt = inputs["mm_token_type_ids"][0]
            uniques = torch.unique(mmt, return_counts=True)
            print(f"[boi]   mm_token_type_ids vals={uniques[0].tolist()} "
                  f"counts={uniques[1].tolist()}")
        if ids.numel() < 50:
            print(f"[boi]   decoded: {tok.decode(ids.tolist())!r}")
        else:
            print(f"[boi]   decoded[:30]: {tok.decode(ids[:30].tolist())!r}")
            print(f"[boi]   decoded[-30:]: {tok.decode(ids[-30:].tolist())!r}")
    return {"ok": True}


@app.local_entrypoint()
def schema_boi():
    print(schema_probe_boi.remote())


@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 15)
def schema_fwd_proper(slice_start: int = 30) -> dict:
    """Forward pass with PROPER multimodal schema (soft token in text → 256
    soft expansion). Tests whether the 'bool has no attribute all' bug was
    from the bare-text schema and whether we get sensible hidden_states.
    """
    import traceback as tb_mod, sys
    import numpy as np
    import torch
    from PIL import Image
    from transformers import AutoModel, AutoProcessor

    processor = AutoProcessor.from_pretrained(GEMMA)
    model = AutoModel.from_pretrained(GEMMA, torch_dtype=torch.bfloat16, device_map="cuda")
    print(f"[fwd] model loaded, type={type(model).__name__}")
    if hasattr(model, "language_model"):
        print(f"[fwd] language_model.layers: n={len(model.language_model.layers)}")

    dummy = Image.fromarray(np.full((224, 224, 3), 128, dtype=np.uint8))
    txt = "<|image|>pick up the black bowl on the cookie box"
    inputs = processor(text=txt, images=[dummy], return_tensors="pt")
    print(f"[fwd] proper schema input_ids len={inputs['input_ids'].shape[1]}")
    for k, v in inputs.items():
        if torch.is_tensor(v):
            print(f"[fwd]   {k}: {tuple(v.shape)} {v.dtype}")
    moved = {}
    for k, v in inputs.items():
        if torch.is_tensor(v):
            moved[k] = v.to("cuda")
            if k == "pixel_values":
                moved[k] = moved[k].to(torch.bfloat16)

    try:
        with torch.no_grad():
            out = model(**moved, output_hidden_states=True)
        print(f"[fwd] SUCCESS, out type={type(out).__name__}")
        if hasattr(out, "hidden_states") and out.hidden_states is not None:
            hs = out.hidden_states
            print(f"[fwd] hidden_states len={len(hs)}")
            for i in (0, 1, slice_start - 1, slice_start, slice_start + 1, len(hs) - 1):
                if 0 <= i < len(hs):
                    h = hs[i]
                    print(f"[fwd]   hs[{i}]: shape={tuple(h.shape)} "
                          f"mean={h.float().mean().item():.4f} "
                          f"std={h.float().std().item():.4f}")
            target = hs[slice_start - 1]
            return {
                "ok": True,
                "n_layers": len(hs),
                "seq_len": int(target.shape[1]),
                "hidden_dim": int(target.shape[-1]),
            }
        else:
            print(f"[fwd] no hidden_states. dir(out): "
                  f"{[k for k in dir(out) if not k.startswith('_')]}")
            return {"ok": False, "reason": "no hidden_states"}
    except Exception as e:
        print(f"[fwd] FAILED: {type(e).__name__}: {e}")
        print(tb_mod.format_exc())
        sys.stdout.flush()
        return {"ok": False, "error": str(e)}


@app.local_entrypoint()
def fwd_proper(slice_start: int = 30):
    print(schema_fwd_proper.remote(slice_start=slice_start))


@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 60 * 2)
def cache_proper_remote(
    slice_start: int = 30,
    num_chunks: int = 2000,
    action_horizon: int = 10,
    out_subdir: str = "libero_v1_proper",
) -> dict:
    """Modal entrypoint for proper-schema cache. Cf. cache_libero_proper_schema_features."""
    from src.vla.caching import cache_libero_proper_schema_features
    out_dir = f"/vol/cache/{out_subdir}"
    return cache_libero_proper_schema_features(
        model_dir=GEMMA,
        out_dir=out_dir,
        slice_start=slice_start,
        num_chunks=num_chunks,
        action_horizon=action_horizon,
    )


@app.local_entrypoint()
def cache_proper(slice_start: int = 30, num_chunks: int = 2000,
                 action_horizon: int = 10,
                 out_subdir: str = "libero_v1_proper"):
    """Cache hs[L_a-1] under proper Gemma 4 multimodal schema."""
    print(cache_proper_remote.remote(
        slice_start=slice_start,
        num_chunks=num_chunks,
        action_horizon=action_horizon,
        out_subdir=out_subdir,
    ))


@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 60 * 3)
def train_proper_remote(
    cache_subdir: str,
    out_name: str,
    slice_start: int = 30,
    slice_end: int = 35,
    pool_mode: str = "image",
    action_horizon: int = 8,
    head_hidden: int = 1024,
    batch_size: int = 8,
    epochs: int = 150,
    lr: float = 3e-4,
    seed: int = 42,
) -> dict:
    """Train probe on proper-schema cache."""
    from src.vla.train_proper import train_proper
    cache_dir = f"/vol/cache/{cache_subdir}"
    out_path = f"/vol/results/proper/{out_name}.json"
    return train_proper(
        cache_dir=cache_dir, out_path=out_path,
        slice_start=slice_start, slice_end=slice_end,
        pool_mode=pool_mode, action_horizon=action_horizon,
        head_hidden=head_hidden, batch_size=batch_size,
        epochs=epochs, lr=lr, seed=seed, model_dir=GEMMA,
    )


@app.local_entrypoint()
def train_proper_one(
    cache_subdir: str = "libero_v1_proper_smoke",
    out_name: str = "proper_L30-35_mean_image_s42",
    slice_start: int = 30,
    slice_end: int = 35,
    pool_mode: str = "image",
    action_horizon: int = 8,
    head_hidden: int = 1024,
    batch_size: int = 8,
    epochs: int = 150,
    lr: float = 3e-4,
    seed: int = 42,
):
    print(train_proper_remote.remote(
        cache_subdir=cache_subdir, out_name=out_name,
        slice_start=slice_start, slice_end=slice_end,
        pool_mode=pool_mode, action_horizon=action_horizon,
        head_hidden=head_hidden, batch_size=batch_size,
        epochs=epochs, lr=lr, seed=seed,
    ))


@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 60 * 4)
def eval_proper_remote(
    checkpoint_path: str,
    slice_start: int,
    slice_end: int,
    pool_mode: str = "image",
    action_horizon: int = 8,
    task_suite: str = "libero_spatial",
    episodes_per_task: int = 5,
    replan_steps: int = 5,
    out_name: str | None = None,
) -> dict:
    from src.vla.policies import ProperSchemaPolicy
    from src.vla.eval_libero import run_libero_eval

    if out_name is None:
        out_name = (
            f"proper_L{slice_start:02d}_{slice_end:02d}_pool-{pool_mode}_"
            f"{task_suite}_ep{episodes_per_task}.json"
        )
    out_dir = f"{RESULTS}/libero_eval"

    policy = ProperSchemaPolicy(
        checkpoint_path=checkpoint_path,
        model_dir=GEMMA,
        slice_start=slice_start, slice_end=slice_end,
        pool_mode=pool_mode, action_horizon=action_horizon,
    )
    result = run_libero_eval(
        policy=policy, task_suite_name=task_suite,
        num_episodes_per_task=episodes_per_task,
        replan_steps=replan_steps, out_dir=out_dir,
    )
    from pathlib import Path
    import json
    target = Path(out_dir) / out_name
    target.write_text(json.dumps(result, indent=2))
    vol_results.commit()
    print(f"[eval/proper] wrote {target} success={result['total_success_rate']:.2%}")
    return {
        "out_path": str(target),
        "total_success_rate": result["total_success_rate"],
        "total_successes": result["total_successes"],
        "total_trials": result["total_trials"],
    }


@app.local_entrypoint()
def eval_proper(
    checkpoint_path: str = "/vol/results/proper/proper_L30-35_pool-image_s42_checkpoint.pt",
    slice_start: int = 30, slice_end: int = 35,
    pool_mode: str = "image",
    action_horizon: int = 8,
    episodes_per_task: int = 5,
):
    print(eval_proper_remote.remote(
        checkpoint_path=checkpoint_path,
        slice_start=slice_start, slice_end=slice_end,
        pool_mode=pool_mode, action_horizon=action_horizon,
        episodes_per_task=episodes_per_task,
    ))


@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 10)
def proper_policy_smoke(
    checkpoint_path: str = "/vol/results/proper/proper_L30-35_pool-image_s42_checkpoint.pt",
    slice_start: int = 30, slice_end: int = 35,
    pool_mode: str = "image",
) -> dict:
    """Standalone: instantiate ProperSchemaPolicy + call predict_chunk on a
    fake image once. Verifies the policy + checkpoint chain works without the
    LIBERO env/eval-loop noise."""
    import numpy as np
    import time
    from src.vla.policies import ProperSchemaPolicy

    print(f"[smoke] loading policy")
    t0 = time.time()
    policy = ProperSchemaPolicy(
        checkpoint_path=checkpoint_path,
        model_dir=GEMMA,
        slice_start=slice_start, slice_end=slice_end,
        pool_mode=pool_mode, action_horizon=8,
    )
    print(f"[smoke] policy ready in {time.time()-t0:.1f}s")
    img = (np.random.rand(256, 256, 3) * 255).astype(np.uint8)
    state = np.zeros(8, dtype=np.float32)
    instr = "pick up the black bowl on the cookie box"
    t0 = time.time()
    chunk = policy.predict_chunk(img, state=state, instruction=instr)
    dt = time.time() - t0
    print(f"[smoke] predict_chunk: shape={chunk.shape} dtype={chunk.dtype} "
          f"min={chunk.min():.3f} max={chunk.max():.3f} mean={chunk.mean():.3f}")
    print(f"[smoke] predict_chunk dt={dt:.2f}s")
    # 3 more to test cache warmup
    times = []
    for _ in range(3):
        t0 = time.time()
        _ = policy.predict_chunk(img, state=state, instruction=instr)
        times.append(time.time() - t0)
    print(f"[smoke] subsequent predicts: {[f'{t:.2f}s' for t in times]}")
    return {"ok": True, "first_dt": dt, "subsequent": times,
            "chunk_min": float(chunk.min()), "chunk_max": float(chunk.max())}


@app.local_entrypoint()
def smoke_proper():
    print(proper_policy_smoke.remote())


@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 30)
def schema_forward_probe(slice_start: int = 30) -> dict:
    """Run Gemma 4 forward on (text, image) and inspect hidden_states[L_a]."""
    from src.vla.schema import probe_gemma_forward_shapes
    return probe_gemma_forward_shapes(GEMMA, slice_start=slice_start)


@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 10)
def gemma_fwd_traceback() -> dict:
    """Capture full traceback for the recurring 'bool object has no attribute all'
    error when calling model.forward(**inputs). Not silencing — just printing
    the trace before Modal truncates output (per fail-loud principle).
    """
    import traceback as tb_mod
    import sys
    import torch
    from transformers import AutoModel, AutoProcessor
    from PIL import Image
    import numpy as np

    processor = AutoProcessor.from_pretrained(GEMMA)
    model = AutoModel.from_pretrained(GEMMA, torch_dtype=torch.bfloat16, device_map="cuda")
    dummy = Image.fromarray(np.full((224, 224, 3), 128, dtype=np.uint8))
    inputs = processor(text="pick up the bowl", images=[dummy], return_tensors="pt")
    print(f"[fwd-debug] processor output keys: {list(inputs.keys())}")
    for k, v in inputs.items():
        if torch.is_tensor(v):
            print(f"  {k}: shape={tuple(v.shape)} dtype={v.dtype}")
    moved = {}
    rename = {"image_position_ids": "pixel_position_ids"}
    for k, v in inputs.items():
        if not torch.is_tensor(v):
            continue
        tk = rename.get(k, k)
        moved[tk] = v.to("cuda")
        if tk == "pixel_values":
            moved[tk] = moved[tk].to(torch.bfloat16)
    try:
        out = model(**moved)
        print(f"[fwd-debug] SUCCESS! output type: {type(out).__name__}")
        if hasattr(out, "last_hidden_state"):
            print(f"  last_hidden_state: {tuple(out.last_hidden_state.shape)}")
        return {"status": "ok"}
    except Exception:
        tb_str = tb_mod.format_exc()
        print(f"[fwd-debug] FULL TRACEBACK:\n{tb_str}")
        sys.stdout.flush()
        raise


@app.local_entrypoint()
def gemma_fwd_dbg():
    """Print full traceback for the Gemma 4 fwd bug."""
    print(gemma_fwd_traceback.remote())


@app.local_entrypoint()
def schema():
    """Pre-flight: print Gemma 4 multimodal schema."""
    print(schema_probe.remote())


@app.local_entrypoint()
def schema_fwd(slice_start: int = 30):
    """Inspect full-Gemma fwd output shapes for the pre-slice cache design."""
    print(schema_forward_probe.remote(slice_start=slice_start))


@app.function(volumes=VOLUMES, timeout=60 * 10)
def fast_tokenizer_probe() -> dict:
    """Verify FAST+ HF tokenizer loads + roundtrips. CPU function, cheap.

    Pre-flight before committing to FAST+ CE training: ensures
    sentencepiece + protobuf + HF download chain works in this image.
    """
    from src.vla.action_losses import probe_fast_tokenizer
    result = probe_fast_tokenizer()
    print(f"[fast-probe] {result}")
    return result


@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 60 * 6)
def train_s4_remote(
    lora_layers: str = "54,55,56,57,58,59",
    lora_rank: int = 16,
    lora_alpha: float = 32.0,
    head_hidden: int = 1024,
    num_chunks: int = 2000,
    action_horizon: int = 10,
    batch_size: int = 4,
    epochs: int = 30,
    lr: float = 5e-5,
    weight_decay: float = 0.01,
    seed: int = 42,
    task_suite: str = "libero_spatial",
    out_name: str | None = None,
) -> str:
    """S4 ceiling reference: full Gemma + LoRA on late layers + lang."""
    from src.vla.train_s4 import train_s4
    layers = [int(x) for x in lora_layers.split(",")]
    if out_name is None:
        layer_tag = f"L{min(layers):02d}_{max(layers):02d}"
        out_name = (
            f"S4_full_{layer_tag}_r{lora_rank}_h{head_hidden}"
            f"_e{epochs}_b{batch_size}_s{seed}.json"
        )
    out_path = f"{RESULTS}/s4_train/{out_name}"
    train_s4(
        out_path=out_path, model_dir=GEMMA, task_suite_name=task_suite,
        num_chunks=num_chunks, action_horizon=action_horizon,
        lora_layers=layers, lora_rank=lora_rank, lora_alpha=lora_alpha,
        head_hidden=head_hidden,
        batch_size=batch_size, epochs=epochs, lr=lr,
        weight_decay=weight_decay, seed=seed,
    )
    vol_results.commit()
    return out_path


@app.local_entrypoint()
def train_s4(
    lora_layers: str = "54,55,56,57,58,59",
    lora_rank: int = 16,
    head_hidden: int = 1024,
    epochs: int = 30,
    batch_size: int = 4,
    lr: float = 5e-5,
    seed: int = 42,
):
    """S4 ceiling reference. Heavy: ~3-5h on H200, ~$15-25."""
    print(train_s4_remote.remote(
        lora_layers=lora_layers, lora_rank=lora_rank,
        head_hidden=head_hidden, epochs=epochs, batch_size=batch_size,
        lr=lr, seed=seed,
    ))


@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 60 * 4)
def train_pareto_remote(
    slice_start: int,
    slice_end: int,
    dataset: str = "libero_v1",
    task_suite: str = "libero_spatial",
    use_lora: bool = True,
    lora_rank: int = 16,
    lora_alpha: float = 32.0,
    use_language: bool = True,
    pool_kind: str = "attention",
    loss_kind: str = "mse",
    head_hidden: int = 1024,
    num_queries: int = 8,
    batch_size: int = 16,
    epochs: int = 200,
    lr: float = 1e-3,
    weight_decay: float = 0.01,
    seed: int = 42,
    out_name: str | None = None,
) -> str:
    """Canonical Pareto-curve training entry for any strategy."""
    from src.vla.train_pareto import train_pareto
    if out_name is None:
        tag = (
            f"L{slice_start:02d}_{slice_end:02d}"
            f"_{'LoRA' if use_lora else 'frozen'}"
            f"_{'lang' if use_language else 'noLang'}"
            f"_{pool_kind}_{loss_kind}"
            f"_h{head_hidden}_q{num_queries}_e{epochs}_s{seed}"
        )
        out_name = f"{tag}.json"
    cache_dir = f"/vol/cache/{dataset}"
    out_path = f"{RESULTS}/pareto/{out_name}"
    train_pareto(
        cache_dir=cache_dir, out_path=out_path, model_dir=GEMMA,
        slice_start=slice_start, slice_end=slice_end,
        task_suite_name=task_suite,
        use_lora=use_lora, lora_rank=lora_rank, lora_alpha=lora_alpha,
        use_language=use_language,
        pool_kind=pool_kind, loss_kind=loss_kind,
        head_hidden=head_hidden, num_queries=num_queries,
        batch_size=batch_size, epochs=epochs, lr=lr,
        weight_decay=weight_decay, seed=seed,
    )
    vol_results.commit()
    return out_path


@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 60 * 3)
def train_s5_remote(
    slice_start: int,
    slice_end: int,
    dataset: str = "libero_v1",
    task_suite: str = "libero_spatial",
    lora_rank: int = 16,
    lora_alpha: float = 32.0,
    head_hidden: int = 1024,
    num_queries: int = 8,
    batch_size: int = 16,
    epochs: int = 200,
    lr: float = 1e-3,
    weight_decay: float = 0.01,
    seed: int = 42,
    use_lora: bool = True,
    use_language: bool = True,
    out_name: str | None = None,
) -> str:
    """S5 train (or its ablations). Disabling lora+language → S1+G1 control."""
    from src.vla.train_s5 import train_s5
    if out_name is None:
        tag = f"S5_L{slice_start:02d}_{slice_end:02d}"
        if not use_lora:
            tag += "_noLoRA"
        if not use_language:
            tag += "_noLang"
        out_name = (
            f"{tag}_r{lora_rank}_q{num_queries}_h{head_hidden}"
            f"_e{epochs}_s{seed}.json"
        )
    cache_dir = f"/vol/cache/{dataset}"
    out_path = f"{RESULTS}/s5_train/{out_name}"
    train_s5(
        cache_dir=cache_dir, out_path=out_path,
        slice_start=slice_start, slice_end=slice_end,
        model_dir=GEMMA, task_suite_name=task_suite,
        lora_rank=lora_rank, lora_alpha=lora_alpha,
        head_hidden=head_hidden, num_queries=num_queries,
        batch_size=batch_size, epochs=epochs, lr=lr,
        weight_decay=weight_decay, seed=seed,
        use_lora=use_lora, use_language=use_language,
    )
    vol_results.commit()
    return out_path


@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 60 * 4)
def eval_composite(
    checkpoint_path: str,
    task_suite: str = "libero_spatial",
    episodes_per_task: int = 2,
    replan_steps: int = 5,
    out_name: str | None = None,
) -> dict:
    """Sim eval for new-format checkpoints (train_pareto output).

    Auto-detects substrate + pool + loss + LoRA + language config from
    ckpt['config']. Uses CompositeHeadPolicy to load + run.
    """
    from src.vla.policies import CompositeHeadPolicy
    from src.vla.eval_libero import run_libero_eval
    from pathlib import Path
    import json
    out_dir = f"{RESULTS}/libero_eval"
    if out_name is None:
        stem = Path(checkpoint_path).stem.replace("_checkpoint", "")
        out_name = f"{stem}_eval_{task_suite}_ep{episodes_per_task}.json"
    policy = CompositeHeadPolicy(
        checkpoint_path=checkpoint_path, model_dir=GEMMA,
    )
    result = run_libero_eval(
        policy=policy,
        task_suite_name=task_suite,
        num_episodes_per_task=episodes_per_task,
        replan_steps=replan_steps,
        out_dir=out_dir,
    )
    target = Path(out_dir) / out_name
    target.write_text(json.dumps(result, indent=2))
    vol_results.commit()
    return {
        "out_path": str(target),
        "total_success_rate": result["total_success_rate"],
        "total_trials": result["total_trials"],
    }


@app.local_entrypoint()
def eval_new(
    checkpoint: str,
    task_suite: str = "libero_spatial",
    episodes_per_task: int = 2,
    replan_steps: int = 5,
):
    """Sim eval for new train_pareto checkpoints."""
    r = eval_composite.remote(
        checkpoint_path=checkpoint, task_suite=task_suite,
        episodes_per_task=episodes_per_task, replan_steps=replan_steps,
    )
    print(r)


@app.function(gpu=["B200", "H200"], volumes=VOLUMES, timeout=60 * 60 * 4)
def eval_policy(
    checkpoint_path: str,
    slice_start: int,
    slice_end: int,
    task_suite: str = "libero_spatial",
    episodes_per_task: int = 50,
    replan_steps: int = 5,
    out_name: str | None = None,
) -> dict:
    """Run LIBERO sim eval for one policy checkpoint."""
    from src.vla.eval_libero import FrozenGemmaPolicy, run_libero_eval

    if out_name is None:
        out_name = (
            f"L{slice_start:02d}_{slice_end:02d}_{task_suite}_"
            f"ep{episodes_per_task}_rp{replan_steps}.json"
        )
    out_dir = f"{RESULTS}/libero_eval"

    policy = FrozenGemmaPolicy(
        checkpoint_path=checkpoint_path,
        model_dir=GEMMA,
        slice_start=slice_start, slice_end=slice_end,
    )
    result = run_libero_eval(
        policy=policy,
        task_suite_name=task_suite,
        num_episodes_per_task=episodes_per_task,
        replan_steps=replan_steps,
        out_dir=out_dir,
    )
    # Override out_name (run_libero_eval picks default)
    from pathlib import Path
    import json
    target = Path(out_dir) / out_name
    target.write_text(json.dumps(result, indent=2))
    vol_results.commit()
    print(f"[eval] wrote {target}")
    return {
        "out_path": str(target),
        "total_success_rate": result["total_success_rate"],
        "total_trials": result["total_trials"],
    }


# ---------- Entrypoints ----------

@app.local_entrypoint()
def train_pareto(
    slice_start: int = 30,
    slice_end: int = 35,
    task_suite: str = "libero_spatial",
    use_lora: bool = False,
    lora_rank: int = 16,
    use_language: bool = False,
    pool_kind: str = "attention",
    loss_kind: str = "mse",
    head_hidden: int = 1024,
    num_queries: int = 8,
    batch_size: int = 16,
    epochs: int = 150,
    lr: float = 1e-3,
    weight_decay: float = 0.01,
    seed: int = 42,
):
    """One Pareto-curve point. Defaults to frozen-slice + attention-pool + MSE."""
    r = train_pareto_remote.remote(
        slice_start=slice_start, slice_end=slice_end,
        task_suite=task_suite,
        use_lora=use_lora, lora_rank=lora_rank,
        use_language=use_language,
        pool_kind=pool_kind, loss_kind=loss_kind,
        head_hidden=head_hidden, num_queries=num_queries,
        batch_size=batch_size, epochs=epochs,
        lr=lr, weight_decay=weight_decay, seed=seed,
    )
    print(r)


@app.local_entrypoint()
def train_pareto_matrix(
    slice_start: int = 30,
    slice_end: int = 35,
    losses: str = "mse,flow_matching,diffusion",
    seeds: str = "42",
    use_lora: bool = False,
    use_language: bool = False,
    pool_kind: str = "attention",
    head_hidden: int = 1024,
    num_queries: int = 8,
    batch_size: int = 16,
    epochs: int = 150,
    lr: float = 1e-3,
):
    """Fan out substrate × loss × seed in parallel.

    `--seeds 42,1337,2026` runs 3 seeds per loss; without multi-seed a
    single failure of a "stuck at baseline" run is indistinguishable from
    init-sensitivity bad luck.
    """
    loss_list = [s.strip() for s in losses.split(",") if s.strip()]
    seed_list = [int(s.strip()) for s in seeds.split(",") if s.strip()]
    calls = []
    for lk in loss_list:
        for seed in seed_list:
            call = train_pareto_remote.spawn(
                slice_start=slice_start, slice_end=slice_end,
                use_lora=use_lora, use_language=use_language,
                pool_kind=pool_kind, loss_kind=lk,
                head_hidden=head_hidden, num_queries=num_queries,
                batch_size=batch_size, epochs=epochs,
                lr=lr, seed=seed,
            )
            calls.append((lk, seed, call))
            print(f"[pareto-matrix] spawned loss={lk} seed={seed}: {call.object_id}")
    # Don't let one failure mask the others — collect every result independently.
    for lk, seed, call in calls:
        try:
            r = call.get()
            print(f"[pareto-matrix] {lk} seed={seed} done: {r}")
        except Exception as exc:
            print(f"[pareto-matrix] {lk} seed={seed} FAILED: {exc}")


@app.local_entrypoint()
def fast_probe():
    """Pre-flight: verify FAST+ tokenizer loads + roundtrips action chunks."""
    r = fast_tokenizer_probe.remote()
    print(r)


@app.local_entrypoint()
def train_s5(
    slice_start: int = 30,
    slice_end: int = 35,
    task_suite: str = "libero_spatial",
    lora_rank: int = 16,
    lora_alpha: float = 32.0,
    head_hidden: int = 1024,
    num_queries: int = 8,
    batch_size: int = 16,
    epochs: int = 200,
    lr: float = 1e-3,
    weight_decay: float = 0.01,
    seed: int = 42,
    use_lora: bool = True,
    use_language: bool = True,
):
    """S5: LoRA-on-slice + instruction + spatial head (toggle for ablations)."""
    r = train_s5_remote.remote(
        slice_start=slice_start, slice_end=slice_end,
        task_suite=task_suite,
        lora_rank=lora_rank, lora_alpha=lora_alpha,
        head_hidden=head_hidden, num_queries=num_queries,
        batch_size=batch_size, epochs=epochs,
        lr=lr, weight_decay=weight_decay, seed=seed,
        use_lora=use_lora, use_language=use_language,
    )
    print(r)


@app.local_entrypoint()
def eval(
    checkpoint: str = f"{RESULTS}/p_baseline/best_checkpoint.pt",
    slice_start: int = 30,
    slice_end: int = 35,
    task_suite: str = "libero_spatial",
    episodes_per_task: int = 50,
    replan_steps: int = 5,
):
    """First Pareto point: L30-L35 P-Baseline on LIBERO-Spatial."""
    r = eval_policy.remote(
        checkpoint_path=checkpoint,
        slice_start=slice_start, slice_end=slice_end,
        task_suite=task_suite,
        episodes_per_task=episodes_per_task,
        replan_steps=replan_steps,
    )
    print(r)


@app.local_entrypoint()
def eval_matrix(
    strategies: str,
    task_suite: str = "libero_spatial",
    episodes_per_task: int = 50,
    replan_steps: int = 5,
):
    """Fan out: --strategies "30-35:/vol/results/.../ckpt.pt,24-29:/vol/.../ckpt.pt"

    Each spec is "start-end:checkpoint_path".
    """
    specs = []
    for s in strategies.split(","):
        slc, ckpt = s.split(":")
        a, b = slc.split("-")
        specs.append((int(a), int(b), ckpt))

    calls = []
    for a, b, ckpt in specs:
        call = eval_policy.spawn(
            checkpoint_path=ckpt,
            slice_start=a, slice_end=b,
            task_suite=task_suite,
            episodes_per_task=episodes_per_task,
            replan_steps=replan_steps,
        )
        calls.append((a, b, call))
        print(f"[eval_matrix] spawned L{a:02d}-L{b:02d}: {call.object_id}")
    for a, b, call in calls:
        r = call.get()
        print(f"[eval_matrix] L{a:02d}-L{b:02d} done: {r}")
