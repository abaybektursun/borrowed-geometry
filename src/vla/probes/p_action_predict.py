"""P2.2 — Linear action prediction probe (HIGHEST-LEVERAGE Phase 2 probe).

Direct VLA proxy: train a single linear layer per candidate slice to
predict next FAST+ action token from substrate's pooled output. Compare
prediction accuracy across slices. The slice with best linear-probe
accuracy is the strongest candidate for P-Baseline.

Method:
  1. Load LIBERO observations + actions (from HF lerobot/libero_spatial_image)
  2. Encode actions via FAST+ tokenizer (physical-intelligence/fast)
  3. Push observations through Gemma 4 vision tower → slice (frozen)
  4. Mean-pool slice output → train one linear layer per slice
  5. Compare next-action-token prediction accuracy

This is the closest possible test of "will VLA training succeed?" without
doing actual VLA training. ActDistill-inspired pattern (per-layer action
probes) applied for substrate selection.

SKELETON — pending P2.1 success + LIBERO data engineering validation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn


def load_libero_samples_with_actions(num_samples: int) -> list[dict]:
    """Stream LIBERO observations + actions, diversified across tasks.

    Returns list of {image, state, action, task_index, episode_index}
    - image: PIL.Image (256x256 RGB)
    - state: list/array (8-dim proprio: eef xyz + axis-angle + 2 gripper qpos)
    - action: list/array (7-dim: 6-DoF EE delta + 1 gripper, [-1, 1])
    - task_index: int (0..9 for LIBERO-Spatial)
    - episode_index: int

    LIBERO-Spatial has 10 tasks. Diversify ~num_samples/10 per task.
    """
    from datasets import load_dataset
    from PIL import Image
    import io

    ds = load_dataset(
        "lerobot/libero_spatial_image",
        split="train",
        streaming=True,
    )

    target_per_task = max(num_samples // 10, 5)
    max_scan = num_samples * 100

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

        # Skip samples missing action (e.g., last frame of episode)
        action = sample.get("action")
        if action is None:
            continue

        if task_idx not in by_task:
            by_task[task_idx] = []
        if len(by_task[task_idx]) < target_per_task:
            by_task[task_idx].append({
                "image": img,
                "state": sample.get("observation.state"),
                "action": action,
                "task_index": task_idx,
                "episode_index": sample.get("episode_index", -1),
            })

        if len(by_task) >= 10 and all(len(v) >= target_per_task for v in by_task.values()):
            break

    out = []
    for t in sorted(by_task.keys()):
        out.extend(by_task[t])
    out = out[:num_samples]
    print(f"[p_action] diversified sample: {len(out)} samples across {len(by_task)} tasks "
          f"(scanned {n_scanned})")
    return out


def load_libero_chunks(num_chunks: int, action_horizon: int = 10) -> list[dict]:
    """Stream LIBERO and build (image_t, action_chunk_{t..t+H-1}, task_id) samples.

    Per agent research:
      action_horizon=10 is the FAST+ canonical setting for LIBERO (openpi
      pi0_fast_libero config). Shorter chunks compress poorly (DCT
      degenerates).

    Streams the dataset, groups by episode_index, and slices each episode
    into windows of size action_horizon. Returns up to num_chunks windows
    diversified across the 10 LIBERO-Spatial tasks.
    """
    from datasets import load_dataset
    from PIL import Image
    import io
    import numpy as np

    ds = load_dataset(
        "lerobot/libero_spatial_image",
        split="train",
        streaming=True,
    )
    # Buffer per-episode
    buf: dict[int, list] = {}
    by_task_chunks: dict[int, list[dict]] = {}
    target_per_task = max(num_chunks // 10, 4)

    n_scanned = 0
    max_scan = num_chunks * 200  # large enough to find diversity

    def flush_episode(episode_idx, frames):
        """Convert an episode's frames into action chunks."""
        nonlocal by_task_chunks
        # Need at least action_horizon+1 frames to make a valid chunk
        if len(frames) < action_horizon + 1:
            return
        # Pick one chunk per episode (avoid one episode dominating)
        # Random start index in [0, len(frames) - action_horizon - 1]
        max_start = len(frames) - action_horizon - 1
        if max_start <= 0:
            return
        # Use start=0 for determinism — first H actions of episode
        start = 0
        actions = np.array([frames[start + k].get("action", [0.0]*7) for k in range(action_horizon)],
                           dtype=np.float32)
        task_idx = frames[start].get("task_index", -1)
        if task_idx not in by_task_chunks:
            by_task_chunks[task_idx] = []
        if len(by_task_chunks[task_idx]) < target_per_task:
            img = frames[start].get("observation.images.image")
            if isinstance(img, dict) and "bytes" in img:
                img = Image.open(io.BytesIO(img["bytes"]))
            by_task_chunks[task_idx].append({
                "image": img,
                "state": frames[start].get("observation.state"),
                "action_chunk": actions,  # [H, 7]
                "task_index": task_idx,
                "episode_index": episode_idx,
            })

    last_ep = None
    for sample in ds:
        n_scanned += 1
        if n_scanned > max_scan:
            break
        ep = sample.get("episode_index", -1)
        if last_ep is not None and ep != last_ep:
            # Episode boundary — flush previous
            flush_episode(last_ep, buf.get(last_ep, []))
            buf[last_ep] = []  # clear to save memory
        buf.setdefault(ep, []).append(sample)
        last_ep = ep
        # Check if we have enough
        if len(by_task_chunks) >= 10 and all(len(v) >= target_per_task for v in by_task_chunks.values()):
            break
    # Flush final episode
    if last_ep is not None:
        flush_episode(last_ep, buf.get(last_ep, []))

    out = []
    for t in sorted(by_task_chunks.keys()):
        out.extend(by_task_chunks[t])
    out = out[:num_chunks]
    print(f"[p_action] {len(out)} action chunks across {len(by_task_chunks)} tasks (scanned {n_scanned})")
    return out


def tokenize_chunks_fast(chunks: list[dict]) -> list[int]:
    """FAST+ tokenize action chunks; return target = FIRST BPE token of each chunk.

    Per agent research: first token is the most stable single-label target
    for a fixed-output linear probe. Variable-length tokenizer outputs make
    multi-token targets messy.
    """
    from transformers import AutoProcessor
    import numpy as np

    tok = AutoProcessor.from_pretrained("physical-intelligence/fast", trust_remote_code=True)
    # Stack action chunks into single batch: [N, H, 7]
    arr = np.stack([c["action_chunk"] for c in chunks], axis=0).astype(np.float32)
    print(f"[p_action] tokenizing actions, shape={arr.shape}")
    tokens = tok(arr)  # list of N variable-length int lists
    first_tokens = [seq[0] if len(seq) > 0 else 0 for seq in tokens]
    print(f"[p_action] first-token distribution: min={min(first_tokens)} max={max(first_tokens)} "
          f"unique={len(set(first_tokens))}")
    return first_tokens


def train_linear_probe(
    pooled: torch.Tensor,   # [N, hidden_dim]
    targets: torch.Tensor,  # [N] int (first-token-of-chunk)
    vocab_size: int,
    epochs: int = 10,
    lr: float = 1e-3,
    device: str = "cuda",
) -> dict:
    """Train a single linear layer (hidden_dim → vocab_size) and report accuracy.

    Quick optimization: use AdamW with closed-form-ish convergence; doesn't
    need many epochs since it's just a linear classifier over fixed features.
    """
    pooled = pooled.to(device).float()
    targets = targets.to(device).long()
    N, H = pooled.shape

    probe = nn.Linear(H, vocab_size).to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=1e-2)
    loss_fn = nn.CrossEntropyLoss()

    # Train/val split (80/20)
    perm = torch.randperm(N)
    split = int(0.8 * N)
    tr_idx, va_idx = perm[:split], perm[split:]

    for epoch in range(epochs):
        probe.train()
        logits = probe(pooled[tr_idx])
        loss = loss_fn(logits, targets[tr_idx])
        opt.zero_grad()
        loss.backward()
        opt.step()

    probe.eval()
    with torch.no_grad():
        val_logits = probe(pooled[va_idx])
        val_preds = val_logits.argmax(dim=-1)
        val_acc = (val_preds == targets[va_idx]).float().mean().item()
        # Top-5 accuracy (more forgiving)
        top5 = val_logits.topk(5, dim=-1).indices
        val_top5 = (top5 == targets[va_idx].unsqueeze(-1)).any(dim=-1).float().mean().item()

    return {
        "val_top1_accuracy": val_acc,
        "val_top5_accuracy": val_top5,
        "num_train": split,
        "num_val": N - split,
        "vocab_size": vocab_size,
    }


def probe_single_slice(
    model_dir: str,
    start: int,
    end: int,
    vision_tokens: torch.Tensor,        # [N, T_vis, hidden_dim]
    target_tokens: torch.Tensor,        # [N] int — first FAST+ token of action chunk
    vocab_size: int,
    device: str,
) -> dict:
    """Linear-probe action prediction for one slice."""
    from src.backbone import GemmaSlice

    gemma = GemmaSlice(start=start, end=end, model_dir=model_dir).to(device)

    pooled_features = []
    with torch.no_grad():
        for i in range(vision_tokens.size(0)):
            x = vision_tokens[i : i + 1].to(device)
            h = gemma(x)
            pooled = h.float().mean(dim=1).squeeze(0).cpu()
            pooled_features.append(pooled)

    pooled = torch.stack(pooled_features, dim=0)
    metrics = train_linear_probe(pooled, target_tokens, vocab_size, device=device)
    metrics["start"] = start
    metrics["end"] = end
    return metrics


def run(
    model_dir: str,
    out_path: str,
    candidate_slices: list[tuple[int, int]] | None = None,
    num_chunks: int = 80,
    action_horizon: int = 10,
    device: str = "cuda",
) -> None:
    """Run P2.2 linear action prediction across candidate slices.

    For each slice: push LIBERO images through Gemma vision tower + projector
    + slice → mean-pool → train linear layer to predict first FAST+ action
    token. Compare val accuracy across slices.
    """
    import json as json_mod
    from transformers import AutoModel, AutoProcessor

    if candidate_slices is None:
        candidate_slices = [(24, 29), (30, 35), (36, 41), (37, 41), (42, 47)]

    chunks = load_libero_chunks(num_chunks=num_chunks, action_horizon=action_horizon)
    if not chunks:
        raise RuntimeError("No LIBERO chunks loaded")

    target_list = tokenize_chunks_fast(chunks)
    targets = torch.tensor(target_list, dtype=torch.long)
    vocab_size = 1024
    print(f"[p_action] vocab_size={vocab_size}, n_samples={len(targets)}")

    print(f"[p_action] loading Gemma 4 vision tower + projector")
    processor = AutoProcessor.from_pretrained(model_dir)
    full_model = AutoModel.from_pretrained(
        model_dir,
        torch_dtype=torch.bfloat16,
        device_map=device,
    )
    vision_tower = full_model.vision_tower
    mm_projector = getattr(full_model, "embed_vision", None)
    if mm_projector is None:
        raise RuntimeError("Gemma 4 `embed_vision` projector not found on full_model")
    if hasattr(full_model, "language_model"):
        del full_model.language_model
    torch.cuda.empty_cache()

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
        if tk == "pixel_values":
            moved[tk] = v.to(device).to(torch.bfloat16)
        else:
            moved[tk] = v.to(device)
    B = moved["pixel_values"].shape[0]
    with torch.no_grad():
        vis = vision_tower(**moved)
        vis_t = vis.last_hidden_state if hasattr(vis, "last_hidden_state") else (
            vis[0] if isinstance(vis, tuple) else vis)
        projected = mm_projector(vis_t)
    if projected.dim() == 2:
        T_per_image = projected.shape[0] // B
        projected = projected.view(B, T_per_image, -1)
    print(f"[p_action] vision tokens shape: {tuple(projected.shape)}")

    vision_tokens_cpu = projected.cpu()
    del vision_tower, mm_projector, full_model
    torch.cuda.empty_cache()

    results = {
        "model_dir": model_dir,
        "n_samples": len(chunks),
        "action_horizon": action_horizon,
        "vocab_size": vocab_size,
        "candidate_slices": [list(s) for s in candidate_slices],
        "slices": [],
    }
    for start, end in candidate_slices:
        print(f"[p_action] probing L{start}-L{end}")
        try:
            metrics = probe_single_slice(
                model_dir=model_dir,
                start=start, end=end,
                vision_tokens=vision_tokens_cpu,
                target_tokens=targets,
                vocab_size=vocab_size,
                device=device,
            )
            print(f"[p_action]   val_top1={metrics['val_top1_accuracy']:.4f} "
                  f"val_top5={metrics['val_top5_accuracy']:.4f}")
            results["slices"].append(metrics)
        except Exception as e:
            print(f"[p_action] L{start}-L{end} FAILED: {e}")
            results["slices"].append({"start": start, "end": end, "error": str(e)})
        torch.cuda.empty_cache()

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json_mod.dumps(results, indent=2))
    print(f"[p_action] wrote {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--num-chunks", type=int, default=80)
    ap.add_argument("--action-horizon", type=int, default=10)
    ap.add_argument("--slices", default="24-29,30-35,36-41,37-41,42-47",
                    help="Comma-separated slice ranges")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    candidate_slices = []
    for chunk in args.slices.split(","):
        s, e = chunk.split("-")
        candidate_slices.append((int(s), int(e)))

    run(args.model_dir, args.out, candidate_slices, args.num_chunks,
        args.action_horizon, args.device)


if __name__ == "__main__":
    main()
