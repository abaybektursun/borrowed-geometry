"""Modal vision-feature caching pipeline.

Pre-computes expensive vision encoder outputs (vision tower + projector)
ONCE on LIBERO chunks; stores to Modal volume. Subsequent probe / training
runs load from cache → skip Gemma 4 31B load, skip vision tower forward.

Cache layout on volume `ntm-vla-cache`:

    libero_v1/
      metadata.json
        - num_chunks, action_horizon, dataset, vision_dim, hidden_dim
      vision_tokens.pt    [N, T_vis, 5376] bf16   (post embed_vision projector)
      actions.pt          [N, H, 7] float32       (full action chunk)
      states.pt           [N, state_dim] float32  (proprioceptive)
      task_indices.pt     [N] int32
      episode_indices.pt  [N] int32

Subsequent slice probes:
    load vision_tokens.pt → forward through GemmaSlice → train MLP
    No Gemma weights loaded for non-slice paths. Saves ~30s per probe.

For per-slice pooled-feature cache (optional further speedup):
    libero_v1/pooled/L{start}_{end}.pt   [N, 5376] float32
    train MLP only — no slice forward at all.

This separates one-time expensive work from cheap iterative work.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch


def cache_libero_vision_features(
    model_dir: str,
    out_dir: str,
    num_chunks: int = 2000,
    action_horizon: int = 10,
    batch_size: int = 32,
    device: str = "cuda",
) -> dict:
    """One-time pre-compute: LIBERO chunks → vision tower → projector → cache.

    Heavy: loads Gemma 4 31B, streams LIBERO, runs vision tower over 2000 imgs.
    Run ONCE per (num_chunks, action_horizon) combo.

    Returns: metadata dict (also written to {out_dir}/metadata.json)
    """
    from transformers import AutoModel, AutoProcessor
    from src.vla.probes.p_action_predict import load_libero_chunks

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    print(f"[cache] streaming {num_chunks} LIBERO chunks (H={action_horizon})")
    chunks = load_libero_chunks(num_chunks=num_chunks, action_horizon=action_horizon)
    if not chunks:
        raise RuntimeError("No LIBERO chunks loaded")

    # Save action / state / task / episode indices (cheap, ~MB)
    import numpy as np
    actions = np.stack([c["action_chunk"] for c in chunks], axis=0).astype(np.float32)
    states_list = []
    for c in chunks:
        s = c.get("state")
        if s is None:
            states_list.append(np.zeros(8, dtype=np.float32))
        else:
            states_list.append(np.array(s, dtype=np.float32))
    states = np.stack(states_list, axis=0)
    task_indices = np.array([c.get("task_index", -1) for c in chunks], dtype=np.int32)
    episode_indices = np.array([c.get("episode_index", -1) for c in chunks], dtype=np.int32)

    torch.save(torch.from_numpy(actions), out / "actions.pt")
    torch.save(torch.from_numpy(states), out / "states.pt")
    torch.save(torch.from_numpy(task_indices), out / "task_indices.pt")
    torch.save(torch.from_numpy(episode_indices), out / "episode_indices.pt")
    print(f"[cache] saved actions/states/task/episode metadata")

    # Load Gemma vision tower + projector
    print(f"[cache] loading Gemma 4 vision tower + embed_vision projector")
    processor = AutoProcessor.from_pretrained(model_dir)
    full_model = AutoModel.from_pretrained(
        model_dir, torch_dtype=torch.bfloat16, device_map=device,
    )
    vision_tower = full_model.vision_tower
    mm_projector = full_model.embed_vision
    if hasattr(full_model, "language_model"):
        del full_model.language_model
    torch.cuda.empty_cache()

    # Pre-process images in batches
    image_processor = getattr(processor, "image_processor", processor)
    pil_images = [c["image"] for c in chunks]
    img_inputs = image_processor(images=pil_images, return_tensors="pt")

    rename = {"image_position_ids": "pixel_position_ids"}
    keep = {"pixel_values", "pixel_position_ids"}
    moved = {}
    for k, v in img_inputs.items():
        if not torch.is_tensor(v):
            continue
        tk = rename.get(k, k)
        if tk not in keep:
            continue
        moved[tk] = v
    B = moved["pixel_values"].shape[0]

    # Batch vision tower + projector forward
    vision_token_batches = []
    with torch.no_grad():
        for i in range(0, B, batch_size):
            j = min(i + batch_size, B)
            mb = {}
            for k, v in moved.items():
                slc = v[i:j]
                if k == "pixel_values":
                    mb[k] = slc.to(device).to(torch.bfloat16)
                else:
                    mb[k] = slc.to(device)
            vis = vision_tower(**mb)
            vis_t = vis.last_hidden_state if hasattr(vis, "last_hidden_state") else (
                vis[0] if isinstance(vis, tuple) else vis)
            projected = mm_projector(vis_t)
            mb_B = mb["pixel_values"].shape[0]
            if projected.dim() == 2:
                T_per_image = projected.shape[0] // mb_B
                projected = projected.view(mb_B, T_per_image, -1)
            vision_token_batches.append(projected.cpu())
            del vis, vis_t, projected
            torch.cuda.empty_cache()
            print(f"[cache] vision batch {j}/{B}")

    vision_tokens = torch.cat(vision_token_batches, dim=0)
    print(f"[cache] vision_tokens shape: {tuple(vision_tokens.shape)} dtype={vision_tokens.dtype}")

    # Save vision tokens (the BIG file, ~5-6 GB)
    torch.save(vision_tokens, out / "vision_tokens.pt")
    print(f"[cache] saved vision_tokens.pt")

    # Metadata
    metadata = {
        "num_chunks": int(B),
        "action_horizon": action_horizon,
        "dataset": "lerobot/libero_spatial_image",
        "vision_token_shape": list(vision_tokens.shape),
        "hidden_dim": int(vision_tokens.shape[-1]),
        "num_tokens_per_image": int(vision_tokens.shape[1]),
        "action_dim": 7,
        "model_dir": model_dir,
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2))
    print(f"[cache] metadata: {metadata}")

    del vision_tower, mm_projector, full_model
    torch.cuda.empty_cache()
    return metadata


def audit_libero_actions(num_chunks: int = 500, action_horizon: int = 10) -> dict:
    """Print + return action distribution stats from raw LIBERO stream.

    Verifies whether `lerobot/libero_spatial_image` provides actions already in
    a normalized space (e.g. [-1, 1] or zero-mean unit-var) or in raw joint /
    eef space. Required to know whether the policy must apply an inverse
    transform before env.step() at rollout time. See [V20] G2 + M3.
    """
    from src.vla.probes.p_action_predict import load_libero_chunks
    import numpy as np

    chunks = load_libero_chunks(num_chunks=num_chunks, action_horizon=action_horizon)
    if not chunks:
        raise RuntimeError("No LIBERO chunks loaded")

    actions = np.stack([c["action_chunk"] for c in chunks], axis=0)  # [N, H, 7]
    flat = actions.reshape(-1, actions.shape[-1])                    # [N*H, 7]
    states_list = []
    for c in chunks:
        s = c.get("state")
        if s is None:
            continue
        states_list.append(np.array(s))
    states = np.stack(states_list, axis=0) if states_list else None

    a_min = flat.min(axis=0).tolist()
    a_max = flat.max(axis=0).tolist()
    a_mean = flat.mean(axis=0).tolist()
    a_std = flat.std(axis=0).tolist()
    print(f"[audit] N_chunks={len(chunks)} action_horizon={action_horizon}")
    print(f"[audit] action shape: {actions.shape}  flat: {flat.shape}")
    print(f"[audit] action.min  (per dim): {a_min}")
    print(f"[audit] action.max  (per dim): {a_max}")
    print(f"[audit] action.mean (per dim): {a_mean}")
    print(f"[audit] action.std  (per dim): {a_std}")
    if states is not None:
        print(f"[audit] state shape: {states.shape}")
        print(f"[audit] state.min:  {states.min(axis=0).tolist()}")
        print(f"[audit] state.max:  {states.max(axis=0).tolist()}")
        print(f"[audit] state.mean: {states.mean(axis=0).tolist()}")

    in_unit_box = all(abs(v) <= 1.001 for v in a_min + a_max)
    print(f"[audit] actions appear normalized to [-1,1]? {in_unit_box}")

    return {
        "num_chunks": len(chunks),
        "action_horizon": action_horizon,
        "action_shape": list(actions.shape),
        "action_min": a_min,
        "action_max": a_max,
        "action_mean": a_mean,
        "action_std": a_std,
        "in_unit_box": in_unit_box,
        "state_shape": list(states.shape) if states is not None else None,
    }


def load_libero_cache(cache_dir: str) -> dict:
    """Load pre-cached LIBERO vision tokens + targets.

    Returns dict with: vision_tokens, actions, states, task_indices, episode_indices, metadata
    """
    out = Path(cache_dir)
    metadata = json.loads((out / "metadata.json").read_text())
    return {
        "metadata": metadata,
        "vision_tokens": torch.load(out / "vision_tokens.pt"),
        "actions": torch.load(out / "actions.pt"),
        "states": torch.load(out / "states.pt"),
        "task_indices": torch.load(out / "task_indices.pt"),
        "episode_indices": torch.load(out / "episode_indices.pt"),
    }


def cache_libero_proper_schema_features(
    model_dir: str,
    out_dir: str,
    slice_start: int,
    num_chunks: int = 2000,
    action_horizon: int = 10,
    task_suite_name: str = "libero_spatial",
    device: str = "cuda",
) -> dict:
    """Cache hs[L_a-1] under PROPER Gemma 4 multimodal schema.

    Per [V32]: include literal `<|image|>` in text → processor expands to
    BOI + 256 soft + EOI + text. Then full Gemma 4 forward → hs[L_a-1] is
    the schema-correct pre-slice cache feed.

    For each (instruction, frame):
        text = f"<|image|>{instruction}"
        run full Gemma 4 forward with output_hidden_states=True
        save hs[slice_start - 1] of shape [T, hidden_dim] to padded tensor

    Storage: ~3 MB/chunk × N_chunks. For 2000 chunks = 6 GB.
    Cost: ~0.5s/chunk × 2000 = 17 min on H200.
    """
    import numpy as np
    from transformers import AutoModel, AutoProcessor
    from src.vla.probes.p_action_predict import load_libero_chunks
    from libero.libero import benchmark as libero_benchmark

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    print(f"[proper] streaming {num_chunks} LIBERO chunks (H={action_horizon})")
    chunks = load_libero_chunks(num_chunks=num_chunks, action_horizon=action_horizon)
    if not chunks:
        raise RuntimeError("No LIBERO chunks loaded")
    N = len(chunks)
    print(f"[proper] loaded {N} chunks")

    # Save action / state / task / episode metadata
    actions = np.stack([c["action_chunk"] for c in chunks], axis=0).astype(np.float32)
    states_list = []
    for c in chunks:
        s = c.get("state")
        states_list.append(np.array(s if s is not None else np.zeros(8), dtype=np.float32))
    states = np.stack(states_list, axis=0)
    task_indices = np.array([c.get("task_index", -1) for c in chunks], dtype=np.int32)
    episode_indices = np.array([c.get("episode_index", -1) for c in chunks], dtype=np.int32)
    torch.save(torch.from_numpy(actions), out / "actions.pt")
    torch.save(torch.from_numpy(states), out / "states.pt")
    torch.save(torch.from_numpy(task_indices), out / "task_indices.pt")
    torch.save(torch.from_numpy(episode_indices), out / "episode_indices.pt")

    # LIBERO benchmark → instruction strings
    benchmark_dict = libero_benchmark.get_benchmark_dict()
    suite = benchmark_dict[task_suite_name]()
    task_instructions = {i: suite.get_task(i).language for i in range(suite.n_tasks)}
    print(f"[proper] {len(task_instructions)} task instructions:")
    for i, t in task_instructions.items():
        print(f"  task {i}: {t!r}")

    # Load Gemma 4 full model
    print(f"[proper] loading Gemma 4 full model")
    processor = AutoProcessor.from_pretrained(model_dir)
    full_model = AutoModel.from_pretrained(
        model_dir, torch_dtype=torch.bfloat16, device_map=device,
    )
    full_model.eval()

    # Forward per chunk. Variable T per instruction; pad after collection.
    pre_slice_list = []
    t0 = time.time()
    for idx, c in enumerate(chunks):
        ti = c.get("task_index", -1)
        instr = task_instructions.get(ti, "")
        text = f"<|image|>{instr}"
        inputs = processor(text=text, images=[c["image"]], return_tensors="pt")
        moved = {}
        for k, v in inputs.items():
            if torch.is_tensor(v):
                moved[k] = v.to(device)
                if k == "pixel_values":
                    moved[k] = moved[k].to(torch.bfloat16)
        with torch.no_grad():
            outp = full_model(**moved, output_hidden_states=True)
        hs = outp.hidden_states[slice_start - 1]  # [1, T, H]
        pre_slice_list.append(hs[0].cpu().to(torch.bfloat16))
        if idx % 100 == 0 or idx == N - 1:
            dt = time.time() - t0
            rate = (idx + 1) / max(dt, 1e-6)
            eta = (N - idx - 1) / max(rate, 1e-6)
            print(f"[proper] {idx + 1}/{N} T={hs.shape[1]} "
                  f"rate={rate:.2f}/s eta={eta:.0f}s")

    max_T = max(t.shape[0] for t in pre_slice_list)
    H = pre_slice_list[0].shape[-1]
    print(f"[proper] padding to max_T={max_T}, hidden_dim={H}")
    padded = torch.zeros(N, max_T, H, dtype=torch.bfloat16)
    masks = torch.zeros(N, max_T, dtype=torch.bool)
    text_only_masks = torch.zeros(N, max_T, dtype=torch.bool)  # text positions only
    image_only_masks = torch.zeros(N, max_T, dtype=torch.bool)  # 256 vision soft positions

    # Re-process for masks (text vs image positions). soft_id=258880, boi=255999, eoi=258882
    soft_id = 258880
    tok = getattr(processor, "tokenizer", processor)
    for i, t in enumerate(pre_slice_list):
        T = t.shape[0]
        padded[i, :T] = t
        masks[i, :T] = True
        ti = chunks[i].get("task_index", -1)
        instr = task_instructions.get(ti, "")
        text = f"<|image|>{instr}"
        ids = processor(text=text, images=[chunks[i]["image"]], return_tensors="pt")["input_ids"][0]
        is_image = ids == soft_id
        text_only_masks[i, :T] = ~is_image
        image_only_masks[i, :T] = is_image

    torch.save(padded, out / f"pre_slice_L{slice_start - 1:02d}.pt")
    torch.save(masks, out / f"pre_slice_mask_L{slice_start - 1:02d}.pt")
    torch.save(text_only_masks, out / f"pre_slice_text_mask_L{slice_start - 1:02d}.pt")
    torch.save(image_only_masks, out / f"pre_slice_image_mask_L{slice_start - 1:02d}.pt")
    print(f"[proper] saved pre_slice tensors to {out}")

    metadata = {
        "num_chunks": N,
        "action_horizon": action_horizon,
        "slice_start": slice_start,
        "pre_slice_layer": slice_start - 1,
        "max_T": max_T,
        "hidden_dim": H,
        "dataset": "lerobot/libero_spatial_image",
        "task_suite": task_suite_name,
        "schema": "proper_with_image_marker",
        "image_token_id": soft_id,
    }
    (out / "metadata_proper.json").write_text(json.dumps(metadata, indent=2))
    print(f"[proper] metadata: {metadata}")
    return metadata


def cache_slice_pooled_features(
    cache_dir: str,
    out_dir: str,
    slice_start: int,
    slice_end: int,
    model_dir: str,
    device: str = "cuda",
    batch_size: int = 16,
) -> str:
    """For a specific slice, compute pooled features once and cache.

    Per-slice cache: load vision_tokens.pt → forward through GemmaSlice
    → mean-pool → save [N, 5376] tensor. Subsequent MLP-only training
    skips the slice forward entirely.
    """
    from src.backbone import GemmaSlice

    cache = load_libero_cache(cache_dir)
    vision_tokens = cache["vision_tokens"]  # [N, T_vis, hidden_dim]
    N = vision_tokens.size(0)

    print(f"[cache_slice] L{slice_start}-L{slice_end} on {N} samples")
    gemma = GemmaSlice(start=slice_start, end=slice_end, model_dir=model_dir).to(device)
    pooled_batches = []
    with torch.no_grad():
        for i in range(0, N, batch_size):
            j = min(i + batch_size, N)
            x = vision_tokens[i:j].to(device).to(torch.bfloat16)
            h = gemma(x)
            pooled = h.float().mean(dim=1).cpu()
            pooled_batches.append(pooled)
            del x, h
            torch.cuda.empty_cache()
            if i % (batch_size * 10) == 0:
                print(f"[cache_slice] {j}/{N}")
    pooled = torch.cat(pooled_batches, dim=0)
    print(f"[cache_slice] pooled shape: {tuple(pooled.shape)}")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fname = f"L{slice_start:02d}_{slice_end:02d}.pt"
    torch.save(pooled, out / fname)
    print(f"[cache_slice] saved {out / fname}")
    del gemma
    torch.cuda.empty_cache()
    return str(out / fname)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["vision", "slice"])
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--num-chunks", type=int, default=2000)
    ap.add_argument("--action-horizon", type=int, default=10)
    ap.add_argument("--slice-start", type=int, default=30)
    ap.add_argument("--slice-end", type=int, default=35)
    ap.add_argument("--cache-dir", default=None, help="for slice mode")
    args = ap.parse_args()

    if args.mode == "vision":
        cache_libero_vision_features(
            model_dir=args.model_dir,
            out_dir=args.out_dir,
            num_chunks=args.num_chunks,
            action_horizon=args.action_horizon,
        )
    elif args.mode == "slice":
        cache_slice_pooled_features(
            cache_dir=args.cache_dir or args.out_dir,
            out_dir=args.out_dir + "/pooled",
            slice_start=args.slice_start,
            slice_end=args.slice_end,
            model_dir=args.model_dir,
        )


if __name__ == "__main__":
    main()
