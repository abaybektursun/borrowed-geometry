"""P-Baseline trainer — proper batched SGD training loop on L30-L35 substrate.

Differences from p_action_predict probe machinery:
  - Mini-batch SGD (not full-batch)
  - Multi-epoch iteration with shuffling
  - Save best-val checkpoint to volume
  - Log curves at finer granularity
  - Reuses LIBERO loader + vision encoding from p_action_predict

Substrate: L30-L35 (final decision after Phase 2+3 multi-run validation).
Note: L36-L41 was original plan but failed 67% of MLP training attempts.

Architecture:
  Vision tower → embed_vision projector → frozen L30-L35 slice → mean-pool
    → MLP(5376 → 1024 → action_dim) trainable
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn


def encode_vision_features(
    chunks: list,
    model_dir: str,
    slice_start: int = 30,
    slice_end: int = 35,
    device: str = "cuda",
    batch_size: int = 32,
) -> torch.Tensor:
    """Forward LIBERO images through vision tower + projector + slice.

    Returns pooled features [N, hidden_dim] for MLP training.
    Reuses pipeline from p_action_predict but isolates to a function.
    """
    from transformers import AutoModel, AutoProcessor
    from src.backbone import GemmaSlice

    print(f"[train] encoding {len(chunks)} chunks through L{slice_start}-L{slice_end}")

    processor = AutoProcessor.from_pretrained(model_dir)
    image_processor = getattr(processor, "image_processor", processor)
    pil_images = [c["image"] for c in chunks]
    img_inputs = image_processor(images=pil_images, return_tensors="pt")

    # Load vision tower + projector
    full_model = AutoModel.from_pretrained(
        model_dir, torch_dtype=torch.bfloat16, device_map=device,
    )
    vision_tower = full_model.vision_tower
    mm_projector = full_model.embed_vision
    if hasattr(full_model, "language_model"):
        del full_model.language_model
    torch.cuda.empty_cache()

    # Vision encoding in batches (avoid OOM)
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

    vision_tokens = torch.cat(vision_token_batches, dim=0)
    print(f"[train] vision tokens: {tuple(vision_tokens.shape)}")
    del vision_tower, mm_projector, full_model
    torch.cuda.empty_cache()

    # Now forward through L30-L35 slice
    gemma = GemmaSlice(start=slice_start, end=slice_end, model_dir=model_dir).to(device)
    pooled_features = []
    N = vision_tokens.size(0)
    with torch.no_grad():
        for i in range(0, N, 16):
            j = min(i + 16, N)
            x = vision_tokens[i:j].to(device)
            h = gemma(x)
            pooled = h.float().mean(dim=1).cpu()
            pooled_features.append(pooled)
            del x, h
            torch.cuda.empty_cache()
    pooled = torch.cat(pooled_features, dim=0)
    print(f"[train] pooled features: {tuple(pooled.shape)}")
    del gemma
    torch.cuda.empty_cache()
    return pooled


def train_p_baseline(
    pooled: torch.Tensor,        # [N, 5376]
    targets: torch.Tensor,       # [N, action_dim] full chunk flat
    out_dir: str,
    batch_size: int = 32,
    epochs: int = 100,
    lr: float = 1e-3,
    weight_decay: float = 1.0,
    hidden_dim: int = 1024,
    device: str = "cuda",
    seed: int = 42,
    save_every: int = 10,
) -> dict:
    """Proper batched-SGD training loop with checkpoint saving.

    Returns dict with train/val curves + best metrics + checkpoint path.
    """
    pooled = pooled.to(device).float()
    targets = targets.to(device).float()
    N, H = pooled.shape
    action_dim = targets.shape[-1]

    gen = torch.Generator().manual_seed(seed)
    perm = torch.randperm(N, generator=gen)
    split = int(0.8 * N)
    tr_idx, va_idx = perm[:split], perm[split:]

    # Build MLP — hidden_dim → ReLU → Dropout → action_dim
    probe = nn.Sequential(
        nn.Linear(H, hidden_dim),
        nn.ReLU(),
        nn.Dropout(p=0.1),
        nn.Linear(hidden_dim, action_dim),
    ).to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()

    train_curve, val_curve = [], []
    best_val_mse = float("inf")
    best_epoch = -1
    best_state = None

    train_mean = targets[tr_idx].mean(dim=0, keepdim=True)
    baseline_mse = ((train_mean - targets[va_idx]) ** 2).mean().item()
    print(f"[train] N_train={len(tr_idx)}, N_val={len(va_idx)}, "
          f"batch={batch_size}, baseline_val_mse={baseline_mse:.4f}")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    n_batches = (len(tr_idx) + batch_size - 1) // batch_size
    t0 = time.time()
    for epoch in range(epochs):
        # Shuffle train indices each epoch
        ep_gen = torch.Generator().manual_seed(seed + epoch)
        shuffled = tr_idx[torch.randperm(len(tr_idx), generator=ep_gen)]
        probe.train()
        epoch_loss = 0.0
        for bi in range(n_batches):
            bs, be = bi * batch_size, min((bi + 1) * batch_size, len(tr_idx))
            batch_idx = shuffled[bs:be]
            preds = probe(pooled[batch_idx])
            loss = loss_fn(preds, targets[batch_idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            epoch_loss += loss.item() * (be - bs)
        epoch_loss /= len(tr_idx)

        # Val each epoch
        probe.eval()
        with torch.no_grad():
            val_preds = probe(pooled[va_idx])
            val_mse = ((val_preds - targets[va_idx]) ** 2).mean().item()

        train_curve.append(epoch_loss)
        val_curve.append(val_mse)

        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_epoch = epoch
            # Save state dict (CPU to avoid GPU memory bloat)
            best_state = {k: v.detach().cpu().clone() for k, v in probe.state_dict().items()}

        if epoch % save_every == 0 or epoch == epochs - 1:
            elapsed = time.time() - t0
            print(f"[train] epoch {epoch:4d}/{epochs} train_mse={epoch_loss:.4f} "
                  f"val_mse={val_mse:.4f} best={best_val_mse:.4f}@{best_epoch} "
                  f"elapsed={elapsed:.0f}s")

    # Save best checkpoint
    ckpt_path = out / "best_checkpoint.pt"
    torch.save({
        "state_dict": best_state,
        "best_val_mse": best_val_mse,
        "best_epoch": best_epoch,
        "config": {
            "hidden_dim": hidden_dim,
            "action_dim": action_dim,
            "batch_size": batch_size,
            "epochs": epochs,
            "lr": lr,
            "weight_decay": weight_decay,
            "seed": seed,
        },
    }, ckpt_path)
    print(f"[train] best checkpoint saved: {ckpt_path}")

    mse_improvement = (baseline_mse - best_val_mse) / baseline_mse
    return {
        "best_val_mse": best_val_mse,
        "best_epoch": best_epoch,
        "baseline_mse": baseline_mse,
        "mse_improvement_vs_baseline": mse_improvement,
        "train_curve": train_curve,
        "val_curve": val_curve,
        "checkpoint_path": str(ckpt_path),
        "n_train": len(tr_idx),
        "n_val": len(va_idx),
        "epochs": epochs,
    }


def run(
    model_dir: str,
    out_path: str,
    slice_start: int = 30,
    slice_end: int = 35,
    num_chunks: int = 2000,
    action_horizon: int = 10,
    batch_size: int = 32,
    epochs: int = 200,
    lr: float = 1e-3,
    weight_decay: float = 1.0,
    hidden_dim: int = 1024,
    device: str = "cuda",
) -> None:
    """Run P-Baseline training.

    1. Stream LIBERO chunks
    2. Encode through vision tower + projector + slice
    3. Train MLP head with batched SGD
    4. Save best checkpoint
    5. Write metrics JSON
    """
    from src.vla.probes.p_action_predict import (
        load_libero_chunks, extract_action_targets_regression,
    )

    chunks = load_libero_chunks(num_chunks=num_chunks, action_horizon=action_horizon)
    if not chunks:
        raise RuntimeError("No LIBERO chunks loaded")
    targets = extract_action_targets_regression(chunks, full_chunk=True)
    pooled = encode_vision_features(
        chunks, model_dir, slice_start=slice_start, slice_end=slice_end, device=device,
    )

    ckpt_dir = str(Path(out_path).parent)
    result = train_p_baseline(
        pooled, targets, ckpt_dir,
        batch_size=batch_size, epochs=epochs, lr=lr,
        weight_decay=weight_decay, hidden_dim=hidden_dim, device=device,
    )
    result["slice"] = [slice_start, slice_end]
    result["num_chunks"] = len(chunks)
    result["action_horizon"] = action_horizon

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(result, indent=2))
    print(f"[train] result JSON: {out_path}")
    print(f"[train] best val_mse: {result['best_val_mse']:.4f} @ epoch {result['best_epoch']}")
    print(f"[train] improvement vs baseline: {result['mse_improvement_vs_baseline']*100:.2f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--slice-start", type=int, default=30)
    ap.add_argument("--slice-end", type=int, default=35)
    ap.add_argument("--num-chunks", type=int, default=2000)
    ap.add_argument("--action-horizon", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1.0)
    ap.add_argument("--hidden-dim", type=int, default=1024)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    run(
        model_dir=args.model_dir,
        out_path=args.out,
        slice_start=args.slice_start,
        slice_end=args.slice_end,
        num_chunks=args.num_chunks,
        action_horizon=args.action_horizon,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        hidden_dim=args.hidden_dim,
        device=args.device,
    )


if __name__ == "__main__":
    main()
