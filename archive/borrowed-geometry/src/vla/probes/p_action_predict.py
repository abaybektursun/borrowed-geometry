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


def load_libero_chunks(
    num_chunks: int,
    action_horizon: int = 10,
    dataset_name: str = "lerobot/libero_spatial_image",
) -> list[dict]:
    """Stream LIBERO and build (image_t, action_chunk_{t..t+H-1}, task_id) samples.

    Per agent research:
      action_horizon=10 is the FAST+ canonical setting for LIBERO (openpi
      pi0_fast_libero config). Shorter chunks compress poorly (DCT
      degenerates).

    Streams the dataset, groups by episode_index, and slices each episode
    into windows of size action_horizon. Returns up to num_chunks windows
    diversified across the 10 LIBERO-Spatial tasks.

    dataset_name selects the LIBERO suite (lerobot/libero_{spatial,object,goal,10}_image).
    """
    from datasets import load_dataset
    from PIL import Image
    import io
    import numpy as np

    ds = load_dataset(
        dataset_name,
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
        """Convert an episode's frames into action chunks.

        Take MULTIPLE chunks per episode at different start positions
        (stride = action_horizon // 2 for moderate overlap). Caps at
        target_per_task across all episodes.
        """
        nonlocal by_task_chunks
        if len(frames) < action_horizon + 1:
            return
        max_start = len(frames) - action_horizon - 1
        if max_start <= 0:
            return
        task_idx = frames[0].get("task_index", -1)
        if task_idx not in by_task_chunks:
            by_task_chunks[task_idx] = []

        # Stride: half action_horizon → 2 chunks per episode of length H
        # An episode of 150 frames yields ~28 non-overlapping H=10 chunks
        # With stride=5: ~28 chunks. Plenty.
        stride = max(action_horizon // 2, 1)
        for start in range(0, max_start, stride):
            if len(by_task_chunks[task_idx]) >= target_per_task:
                break
            actions = np.array(
                [frames[start + k].get("action", [0.0] * 7) for k in range(action_horizon)],
                dtype=np.float32,
            )
            img = frames[start].get("observation.images.image")
            if isinstance(img, dict) and "bytes" in img:
                img = Image.open(io.BytesIO(img["bytes"]))
            wrist = frames[start].get("observation.images.wrist_image")
            if isinstance(wrist, dict) and "bytes" in wrist:
                wrist = Image.open(io.BytesIO(wrist["bytes"]))
            by_task_chunks[task_idx].append({
                "image": img,
                "wrist_image": wrist,
                "state": frames[start].get("observation.state"),
                "action_chunk": actions,
                "task_index": task_idx,
                "episode_index": episode_idx,
                "start_idx": start,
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
    """FAST+ tokenize — NOT USED in current probe (FAST+ HF integration broken).

    Pivoted to raw action regression in extract_action_targets_regression below.
    Kept for future use if FAST+ HF release stabilizes.
    """
    raise NotImplementedError("FAST+ HF integration broken — using regression target instead")


def extract_action_targets_regression(chunks: list[dict], full_chunk: bool = False) -> torch.Tensor:
    """Extract action regression target.

    full_chunk=False: first action only (7-dim).
    full_chunk=True: full chunk flattened (H × 7 = 70-dim for H=10).

    Full chunk tests whether substrate has signal for the WHOLE action
    sequence, not just immediate next step — closer to real VLA prediction.
    """
    import numpy as np
    if full_chunk:
        targets = np.stack([c["action_chunk"].flatten() for c in chunks], axis=0)
    else:
        targets = np.stack([c["action_chunk"][0] for c in chunks], axis=0)
    print(f"[p_action] regression targets shape: {targets.shape}, "
          f"range: [{targets.min():.3f}, {targets.max():.3f}]")
    return torch.tensor(targets, dtype=torch.float32)


def train_linear_probe_regression(
    pooled: torch.Tensor,   # [N, hidden_dim]
    targets: torch.Tensor,  # [N, action_dim] float (first-action-of-chunk OR full-chunk-flat)
    action_dim: int = None,  # auto from targets shape
    epochs: int = 100,
    lr: float = 1e-3,
    weight_decay: float = 1.0,  # STRONG regularization — hidden_dim=5376 huge vs N
    hidden_dims: list[int] = None,  # if non-empty, build MLP probe
    device: str = "cuda",
    seed: int = 42,  # fixed split for cross-slice comparison
    log_curves: bool = False,  # if True, return train/val loss curves
) -> dict:
    """Train a regularized linear probe (hidden_dim → action_dim) with MSE loss.

    Reports val MSE + per-dim R² across slices. Higher R² = substrate has
    more action-relevant signal. Also reports BASELINE MSE (predicting mean)
    for proper comparison.
    """
    pooled = pooled.to(device).float()
    targets = targets.to(device).float()
    N, H = pooled.shape
    if action_dim is None:
        action_dim = targets.shape[-1]

    # Build probe: linear or MLP
    if hidden_dims:
        layers = []
        in_dim = H
        for hd in hidden_dims:
            layers.append(nn.Linear(in_dim, hd))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(p=0.1))
            in_dim = hd
        layers.append(nn.Linear(in_dim, action_dim))
        probe = nn.Sequential(*layers).to(device)
    else:
        probe = nn.Linear(H, action_dim).to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()

    # Fixed seed → same split across slices for apples-to-apples comparison
    gen = torch.Generator().manual_seed(seed)
    perm = torch.randperm(N, generator=gen)
    split = int(0.8 * N)
    tr_idx, va_idx = perm[:split], perm[split:]

    train_curve, val_curve = [], []
    log_every = max(epochs // 20, 1)
    for epoch in range(epochs):
        probe.train()
        preds = probe(pooled[tr_idx])
        loss = loss_fn(preds, targets[tr_idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if log_curves and epoch % log_every == 0:
            with torch.no_grad():
                probe.eval()
                vp = probe(pooled[va_idx])
                val_loss = ((vp - targets[va_idx]) ** 2).mean().item()
                train_curve.append(loss.item())
                val_curve.append(val_loss)

    probe.eval()
    with torch.no_grad():
        val_preds = probe(pooled[va_idx])
        val_target = targets[va_idx]
        val_mse = ((val_preds - val_target) ** 2).mean().item()
        # Baseline MSE: predict TRAIN mean for val
        train_mean = targets[tr_idx].mean(dim=0, keepdim=True)
        baseline_mse = ((train_mean - val_target) ** 2).mean().item()
        # R² per dim using TRAIN mean (not val mean) as baseline → can be negative if overfit
        ss_res = ((val_target - val_preds) ** 2).sum(dim=0)
        ss_tot = ((val_target - train_mean) ** 2).sum(dim=0) + 1e-8
        r2_per_dim = (1 - ss_res / ss_tot).cpu().tolist()
        r2_mean = sum(r2_per_dim) / len(r2_per_dim)
        # Win fraction: how much MSE improvement vs baseline
        mse_improvement = (baseline_mse - val_mse) / baseline_mse

    result = {
        "val_mse": val_mse,
        "baseline_mse": baseline_mse,
        "mse_improvement_vs_baseline": mse_improvement,
        "val_r2_mean": r2_mean,
        "val_r2_per_dim": r2_per_dim,
        "num_train": split,
        "num_val": N - split,
        "action_dim": action_dim,
        "weight_decay": weight_decay,
        "epochs": epochs,
        "hidden_dims": hidden_dims or [],
    }
    if log_curves:
        result["train_curve"] = train_curve
        result["val_curve"] = val_curve
    return result


def probe_single_slice(
    model_dir: str,
    start: int,
    end: int,
    vision_tokens: torch.Tensor,        # [N, T_vis, hidden_dim]
    targets: torch.Tensor,              # [N, 7] float — first action of chunk
    device: str,
    batch_size: int = 16,
    hidden_dims: list[int] = None,
    epochs: int = 100,
    log_curves: bool = False,
) -> dict:
    """Linear or MLP probe for action regression. Batched forward."""
    from src.backbone import GemmaSlice

    gemma = GemmaSlice(start=start, end=end, model_dir=model_dir).to(device)
    N = vision_tokens.size(0)

    pooled_features = []
    with torch.no_grad():
        for i in range(0, N, batch_size):
            j = min(i + batch_size, N)
            x = vision_tokens[i:j].to(device)  # [b, T_vis, H]
            h = gemma(x)                        # [b, T_vis, H]
            pooled = h.float().mean(dim=1).cpu()  # [b, H]
            pooled_features.append(pooled)
            del x, h
            torch.cuda.empty_cache()

    pooled = torch.cat(pooled_features, dim=0)
    metrics = train_linear_probe_regression(
        pooled, targets, device=device,
        hidden_dims=hidden_dims, epochs=epochs, log_curves=log_curves,
    )
    metrics["start"] = start
    metrics["end"] = end
    return metrics


def run(
    model_dir: str,
    out_path: str,
    candidate_slices: list[tuple[int, int]] | None = None,
    num_chunks: int = 80,
    action_horizon: int = 10,
    full_chunk: bool = False,
    hidden_dims: list[int] = None,
    epochs: int = 100,
    log_curves: bool = False,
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

    # Regression target — first action (7-dim) or full chunk (H×7 dim)
    targets = extract_action_targets_regression(chunks, full_chunk=full_chunk)
    print(f"[p_action] regression target shape: {targets.shape}, n_samples={targets.shape[0]}, "
          f"full_chunk={full_chunk}")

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
        moved[tk] = v
    B = moved["pixel_values"].shape[0]

    # Batch through vision tower — N=500 attempts 166GiB OOM. Process in mini-batches.
    VIS_BATCH = 32
    vision_tokens_chunks = []
    with torch.no_grad():
        for i in range(0, B, VIS_BATCH):
            j = min(i + VIS_BATCH, B)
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
            vision_tokens_chunks.append(projected.cpu())
            del vis, vis_t, projected
            torch.cuda.empty_cache()
            print(f"[p_action] vision batch {j}/{B} done")

    vision_tokens_cpu = torch.cat(vision_tokens_chunks, dim=0)
    print(f"[p_action] vision tokens shape: {tuple(vision_tokens_cpu.shape)}")
    del vision_tower, mm_projector, full_model
    torch.cuda.empty_cache()

    results = {
        "model_dir": model_dir,
        "n_samples": len(chunks),
        "action_horizon": action_horizon,
        "target_mode": "regression",
        "action_dim": 7,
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
                targets=targets,
                device=device,
                hidden_dims=hidden_dims,
                epochs=epochs,
                log_curves=log_curves,
            )
            print(f"[p_action]   val_mse={metrics['val_mse']:.4f} "
                  f"improve={metrics.get('mse_improvement_vs_baseline', 0)*100:.2f}% "
                  f"hidden_dims={hidden_dims}")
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
