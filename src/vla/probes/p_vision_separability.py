"""P2.1 — Vision-input separability across candidate slices.

Tests whether the L30-L35 text-derived winner survives when input modality
shifts from robot text to LIBERO RGB vision tokens.

Method:
  1. Stream LIBERO images from HF `lerobot/libero_spatial_image`
  2. Push through Gemma 4 native vision tower → vision tokens [B, T_vis, hidden_dim]
  3. Push vision tokens through candidate slice (frozen)
  4. Mean-pool slice's output → one vector per image
  5. Measure separability:
     - cross-image variance (any-image discrimination)
     - cross-task variance (LIBERO task discrimination)

For each candidate slice (L24-L29, L30-L35, L42-L47), compute these metrics
on the same image set. Higher variance = substrate produces more
distinguishable representations for vision input.

If L30-L35 wins on vision separability AS WELL AS text separability (P1.1b),
substrate choice is well-validated across modalities.
If L30-L35 doesn't win on vision, text-probe finding was modality-specific.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import torch


def load_libero_images(num_images: int, image_size: int = 256) -> list[dict]:
    """Stream LIBERO images from HuggingFace, diversifying across tasks.

    LIBERO-Spatial has 10 tasks. We want ~num_images/10 per task to
    ensure cross-task separability is meaningful.

    Returns list of {image: PIL.Image, task_index: int, episode: int}
    """
    from datasets import load_dataset
    from PIL import Image
    import io

    ds = load_dataset(
        "lerobot/libero_spatial_image",
        split="train",
        streaming=True,
    )

    target_per_task = max(num_images // 10, 3)  # aim for diverse coverage
    max_scan = num_images * 100  # cap to avoid infinite stream

    by_task: dict[int, list[dict]] = {}
    n_scanned = 0
    for sample in ds:
        n_scanned += 1
        if n_scanned > max_scan:
            break

        img = sample.get("observation.images.image")
        if isinstance(img, dict) and "bytes" in img:
            img = Image.open(io.BytesIO(img["bytes"]))
        task_idx = sample.get("task_index", -1)

        if task_idx not in by_task:
            by_task[task_idx] = []
        # Only keep first N frames per episode (avoid one episode dominating)
        if len(by_task[task_idx]) < target_per_task:
            by_task[task_idx].append({
                "image": img,
                "task_index": task_idx,
                "episode_index": sample.get("episode_index", -1),
            })

        # Stop once every task hit target (and we have enough tasks)
        if len(by_task) >= 10 and all(len(v) >= target_per_task for v in by_task.values()):
            break

    # Flatten and truncate to num_images
    out = []
    for task_idx in sorted(by_task.keys()):
        out.extend(by_task[task_idx])
    out = out[:num_images]
    print(f"[p_vision] diversified sample: {len(out)} images across {len(by_task)} tasks "
          f"(scanned {n_scanned} samples)")
    return out


def preprocess_images_for_gemma(images: list, processor) -> dict:
    """Run Gemma 4 image processor on PIL images.

    Gemma 4 AutoProcessor expects multimodal (text+image). For vision-only
    probing, use the image_processor sub-component directly.

    Returns dict with pixel_values + pixel_position_ids (+ any other fields
    Gemma4VisionModel.forward requires).
    """
    image_processor = getattr(processor, "image_processor", processor)
    inputs = image_processor(images=[s["image"] for s in images], return_tensors="pt")
    print(f"[p_vision] image_processor outputs: {sorted(inputs.keys())}")
    return dict(inputs)


def get_vision_tokens(image_inputs: dict, vision_tower, mm_projector, device: str) -> torch.Tensor:
    """Push images through Gemma 4 vision tower + multimodal projector → tokens [B, T_vis, 5376].

    Vision tower outputs (N_total, D_vis=1152). Multimodal projector upscales to
    language hidden dim (5376). Reshape to (B, T_per_image, 5376) for slice forward.
    """
    rename = {"image_position_ids": "pixel_position_ids"}
    keep_keys = {"pixel_values", "pixel_position_ids"}
    moved = {}
    for k, v in image_inputs.items():
        if not torch.is_tensor(v):
            continue
        target_key = rename.get(k, k)
        if target_key not in keep_keys:
            continue
        if target_key == "pixel_values":
            moved[target_key] = v.to(device).to(torch.bfloat16)
        else:
            moved[target_key] = v.to(device)
    print(f"[p_vision] vision_tower call args: {sorted(moved.keys())}")
    B = moved["pixel_values"].shape[0]

    with torch.no_grad():
        vis_out = vision_tower(**moved)
        # Extract tensor from output
        if hasattr(vis_out, "last_hidden_state"):
            vis_t = vis_out.last_hidden_state
        elif isinstance(vis_out, tuple):
            vis_t = vis_out[0]
        else:
            vis_t = vis_out
        print(f"[p_vision] vision_tower output shape: {tuple(vis_t.shape)} dtype={vis_t.dtype}")

        # Upscale to language hidden_dim via multimodal projector
        projected = mm_projector(vis_t)
        print(f"[p_vision] post-projector shape: {tuple(projected.shape)}")

    # Reshape to (B, T_per_image, lm_hidden) if currently flat
    if projected.dim() == 2:
        T_per_image = projected.shape[0] // B
        projected = projected.view(B, T_per_image, -1)
        print(f"[p_vision] reshaped to: {tuple(projected.shape)}")
    elif projected.dim() == 3 and projected.shape[0] != B:
        # Already (N_total, T, D) flatten + reshape
        projected = projected.reshape(B, -1, projected.shape[-1])
        print(f"[p_vision] reshaped to: {tuple(projected.shape)}")

    return projected


def probe_single_slice(
    model_dir: str,
    start: int,
    end: int,
    vision_tokens: torch.Tensor,
    task_indices: list[int],
    device: str,
) -> dict:
    """Push pre-computed vision tokens through a candidate slice; measure separability.

    Args:
      vision_tokens: [N_images, T_vis, hidden_dim] precomputed Gemma vision tower output
      task_indices: per-image task_index list
    """
    from src.backbone import GemmaSlice

    gemma = GemmaSlice(start=start, end=end, model_dir=model_dir).to(device)

    pooled_per_image = []
    with torch.no_grad():
        for i in range(vision_tokens.size(0)):
            x = vision_tokens[i : i + 1].to(device)  # [1, T_vis, hidden_dim]
            h = gemma(x)  # [1, T_vis, hidden_dim]
            pooled = h.float().mean(dim=1).squeeze(0).cpu()  # [hidden_dim]
            pooled_per_image.append(pooled)

    stacked = torch.stack(pooled_per_image, dim=0)  # [N, hidden_dim]
    cross_image_var = stacked.var(dim=0).mean().item()

    # Cross-task variance: group by task, measure inter-task variance / intra-task variance
    import numpy as np
    arr = stacked.numpy()
    ti = np.array(task_indices)
    unique_tasks = sorted(set(ti.tolist()))
    if len(unique_tasks) > 1:
        per_task_means = np.stack([arr[ti == t].mean(axis=0) for t in unique_tasks])
        inter_task_var = per_task_means.var(axis=0).mean().item()
        # Intra-task variance averaged across tasks
        intra_task_vars = [arr[ti == t].var(axis=0).mean().item() for t in unique_tasks]
        intra_task_var = sum(intra_task_vars) / len(intra_task_vars)
        ratio = inter_task_var / (intra_task_var + 1e-8)
    else:
        inter_task_var = float("nan")
        intra_task_var = float("nan")
        ratio = float("nan")

    return {
        "start": start,
        "end": end,
        "num_images": int(vision_tokens.size(0)),
        "num_tasks": len(unique_tasks),
        "cross_image_var": cross_image_var,
        "inter_task_var": inter_task_var,
        "intra_task_var": intra_task_var,
        "task_separability_ratio": ratio,
    }


def run(
    model_dir: str,
    out_path: str,
    candidate_slices: list[tuple[int, int]] | None = None,
    num_images: int = 50,
    device: str = "cuda",
) -> None:
    """Run P2.1 across candidate slices.

    candidate_slices: list of (start, end) tuples. Default: [(24,29), (30,35), (42,47)]
    num_images: how many LIBERO images to sample
    """
    if candidate_slices is None:
        candidate_slices = [(24, 29), (30, 35), (42, 47)]

    print(f"[p_vision] streaming {num_images} LIBERO images from HF")
    samples = load_libero_images(num_images=num_images)
    task_indices = [s["task_index"] for s in samples]
    print(f"[p_vision] loaded {len(samples)} images, "
          f"{len(set(task_indices))} unique tasks")

    print(f"[p_vision] loading Gemma 4 vision tower + projector + processor")
    from transformers import AutoModel, AutoProcessor
    processor = AutoProcessor.from_pretrained(model_dir)
    full_model = AutoModel.from_pretrained(
        model_dir,
        torch_dtype=torch.bfloat16,
        device_map=device,
    )
    print(f"[p_vision] full_model attrs: {sorted([a for a in dir(full_model) if not a.startswith('_')])[:40]}")
    vision_tower = full_model.vision_tower
    # Find the multimodal projector (name varies)
    mm_projector = None
    for cand in ["multi_modal_projector", "mm_projector", "multimodal_projector",
                 "embed_vision", "vision_projector"]:
        if hasattr(full_model, cand):
            mm_projector = getattr(full_model, cand)
            print(f"[p_vision] using projector: {cand}")
            break
    if mm_projector is None:
        # Some models nest it inside language_model
        lm = getattr(full_model, "language_model", None)
        if lm is not None:
            for cand in ["multi_modal_projector", "mm_projector"]:
                if hasattr(lm, cand):
                    mm_projector = getattr(lm, cand)
                    print(f"[p_vision] using projector (nested in language_model): {cand}")
                    break
    if mm_projector is None:
        raise RuntimeError(
            f"Could not find multimodal projector. full_model dir: "
            f"{[a for a in dir(full_model) if 'proj' in a.lower() or 'vision' in a.lower() or 'multi' in a.lower()]}"
        )

    # Free language model — we use GemmaSlice for that
    if hasattr(full_model, "language_model"):
        del full_model.language_model
    torch.cuda.empty_cache()

    print(f"[p_vision] preprocessing + encoding images")
    image_inputs = preprocess_images_for_gemma(samples, processor)
    vision_tokens = get_vision_tokens(image_inputs, vision_tower, mm_projector, device).cpu()
    print(f"[p_vision] vision_tokens shape: {tuple(vision_tokens.shape)}")

    # Free vision tower
    del vision_tower
    torch.cuda.empty_cache()

    results = {
        "model_dir": model_dir,
        "num_images": len(samples),
        "num_tasks": len(set(task_indices)),
        "candidate_slices": [list(s) for s in candidate_slices],
        "slices": [],
    }
    for start, end in candidate_slices:
        print(f"[p_vision] probing L{start}-L{end}")
        result = probe_single_slice(
            model_dir=model_dir,
            start=start,
            end=end,
            vision_tokens=vision_tokens,
            task_indices=task_indices,
            device=device,
        )
        print(f"[p_vision]   cross_image_var={result['cross_image_var']:.4f}  "
              f"task_sep_ratio={result['task_separability_ratio']:.4f}")
        results["slices"].append(result)
        torch.cuda.empty_cache()

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"[p_vision] wrote {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--num-images", type=int, default=50)
    ap.add_argument("--slices", default="24-29,30-35,42-47",
                    help="Comma-separated list of slice ranges")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    candidate_slices = []
    for chunk in args.slices.split(","):
        s, e = chunk.split("-")
        candidate_slices.append((int(s), int(e)))

    run(args.model_dir, args.out, candidate_slices, args.num_images, args.device)


if __name__ == "__main__":
    main()
