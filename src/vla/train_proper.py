"""Proper-schema probe trainer.

Loads pre-slice hidden states cached by cache_libero_proper_schema_features
([V32], [D15]) → runs through GemmaSlice L_a..L_b → mean-pool over chosen
positions → MSEHead → predict (H, action_dim) action chunk.

Pool modes:
    image: pool over the 256 image-soft positions only (closest to old MeanPool baseline)
    all:   pool over all valid positions (text + image, ignores padding)
    text:  pool over text positions only (control — should perform worst if image is the signal)

Saves:
    {out_path}.json                metrics + config
    {out_path stem}_checkpoint.pt  pool + head state dict + config
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from src.vla.action_losses.mse import MSEHead


def _load_proper_cache(cache_dir: Path, slice_start: int) -> dict:
    pre_slice_layer = slice_start - 1
    actions = torch.load(cache_dir / "actions.pt", weights_only=True)
    task_indices = torch.load(cache_dir / "task_indices.pt", weights_only=True)
    episode_indices = torch.load(cache_dir / "episode_indices.pt", weights_only=True)
    pre_slice = torch.load(cache_dir / f"pre_slice_L{pre_slice_layer:02d}.pt", weights_only=True)
    mask_all = torch.load(cache_dir / f"pre_slice_mask_L{pre_slice_layer:02d}.pt", weights_only=True)
    mask_text = torch.load(cache_dir / f"pre_slice_text_mask_L{pre_slice_layer:02d}.pt", weights_only=True)
    mask_image = torch.load(cache_dir / f"pre_slice_image_mask_L{pre_slice_layer:02d}.pt", weights_only=True)
    return {
        "pre_slice": pre_slice,            # [N, T_max, H] bf16
        "mask_all": mask_all,              # [N, T_max] bool
        "mask_text": mask_text,
        "mask_image": mask_image,
        "actions": actions,                # [N, H_horizon, 7]
        "task_indices": task_indices,
        "episode_indices": episode_indices,
    }


def _pool(features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean-pool features over positions where mask is True. features: [B, T, H], mask: [B, T] bool."""
    m = mask.to(features.dtype).unsqueeze(-1)  # [B, T, 1]
    summed = (features * m).sum(dim=1)
    count = m.sum(dim=1).clamp_min(1e-6)
    return summed / count


def train_proper(
    cache_dir: str,
    out_path: str,
    slice_start: int = 30,
    slice_end: int = 35,
    pool_mode: str = "image",
    action_horizon: int = 8,
    action_dim: int = 7,
    head_hidden: int = 1024,
    batch_size: int = 8,
    epochs: int = 150,
    lr: float = 3e-4,
    seed: int = 42,
    val_frac: float = 0.1,
    model_dir: str = "/vol/weights",
    device: str = "cuda",
) -> dict:
    from src.backbone import GemmaSlice

    torch.manual_seed(seed)
    np.random.seed(seed)

    cache_dir_p = Path(cache_dir)
    out_path_p = Path(out_path)
    out_path_p.parent.mkdir(parents=True, exist_ok=True)
    print(f"[train_proper] cache={cache_dir_p} out={out_path_p}")
    print(f"[train_proper] slice=L{slice_start}-{slice_end} pool={pool_mode} "
          f"H={action_horizon} hh={head_hidden} bs={batch_size} epochs={epochs}")

    cache = _load_proper_cache(cache_dir_p, slice_start)
    pre_slice = cache["pre_slice"]
    if pool_mode == "image":
        pool_mask = cache["mask_image"]
    elif pool_mode == "all":
        pool_mask = cache["mask_all"]
    elif pool_mode == "text":
        pool_mask = cache["mask_text"]
    else:
        raise ValueError(f"unknown pool_mode: {pool_mode}")
    actions = cache["actions"][:, :action_horizon].float()  # [N, H, 7]

    N = pre_slice.shape[0]
    H_dim = pre_slice.shape[-1]
    perm = torch.randperm(N, generator=torch.Generator().manual_seed(seed))
    n_val = max(1, int(N * val_frac))
    val_idx = perm[:n_val]
    train_idx = perm[n_val:]
    print(f"[train_proper] N={N}  train={len(train_idx)} val={len(val_idx)}  H_dim={H_dim}")

    slice_model = GemmaSlice(start=slice_start, end=slice_end, model_dir=model_dir).to(device)
    for p in slice_model.parameters():
        p.requires_grad = False
    slice_model.eval()
    head = MSEHead(
        feature_dim=H_dim,
        action_horizon=action_horizon,
        action_dim=action_dim,
        hidden_dim=head_hidden,
    ).to(device)

    optim = torch.optim.AdamW(head.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    def baseline_mse() -> float:
        train_actions = actions[train_idx].numpy()
        val_actions = actions[val_idx].numpy()
        mean_act = train_actions.mean(axis=0, keepdims=True)
        return float(((val_actions - mean_act) ** 2).mean())

    baseline = baseline_mse()
    print(f"[train_proper] mean-action baseline val MSE: {baseline:.4f}")

    def forward_batch(indices: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = pre_slice[indices].to(device).to(torch.bfloat16)         # [B, T, H_dim]
        mask = pool_mask[indices].to(device)                          # [B, T]
        with torch.no_grad():
            sliced = slice_model(x)                                   # [B, T, H_dim]
        pooled = _pool(sliced.float(), mask)                          # [B, H_dim]
        return pooled, actions[indices].to(device)

    history = []
    best_val = float("inf")
    best_epoch = 0
    best_state = None
    t0 = time.time()
    for ep in range(1, epochs + 1):
        head.train()
        perm_tr = train_idx[torch.randperm(len(train_idx))]
        tr_losses = []
        for i in range(0, len(perm_tr), batch_size):
            idx = perm_tr[i:i + batch_size]
            pooled, target = forward_batch(idx)
            pred = head.forward(pooled).view(target.shape)
            loss = loss_fn(pred, target)
            optim.zero_grad()
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0).item()
            optim.step()
            tr_losses.append(loss.item())
        tr_mse = float(np.mean(tr_losses))

        head.eval()
        val_losses = []
        with torch.no_grad():
            for i in range(0, len(val_idx), batch_size):
                idx = val_idx[i:i + batch_size]
                pooled, target = forward_batch(idx)
                pred = head.forward(pooled).view(target.shape)
                val_losses.append(((pred - target) ** 2).mean().item())
        val_mse = float(np.mean(val_losses))
        improvement = (baseline - val_mse) / max(baseline, 1e-6)
        history.append({"epoch": ep, "train_mse": tr_mse, "val_mse": val_mse,
                        "improvement": improvement, "grad_norm": grad_norm})
        if val_mse < best_val:
            best_val = val_mse
            best_epoch = ep
            best_state = {k: v.detach().clone().cpu() for k, v in head.state_dict().items()}
        if ep == 1 or ep % 25 == 0 or ep == epochs:
            print(f"[ep {ep:3d}] tr={tr_mse:.4f} val={val_mse:.4f} "
                  f"imp={improvement*100:+.2f}% grad={grad_norm:.3f} "
                  f"best_ep={best_epoch} best_val={best_val:.4f}")

    dt = time.time() - t0
    print(f"[train_proper] done in {dt:.0f}s. best val_mse={best_val:.4f} "
          f"({(baseline-best_val)/baseline*100:+.2f}% over baseline) at ep {best_epoch}")

    ckpt_path = out_path_p.with_name(out_path_p.stem + "_checkpoint.pt")
    torch.save({
        "head_state": best_state,
        "config": {
            "slice_start": slice_start, "slice_end": slice_end,
            "pool_mode": pool_mode, "head_hidden": head_hidden,
            "action_horizon": action_horizon, "action_dim": action_dim,
            "hidden_dim": H_dim,
        },
    }, ckpt_path)

    result = {
        "best_val_mse": best_val,
        "best_epoch": best_epoch,
        "baseline_mse": baseline,
        "mse_improvement_vs_baseline": (baseline - best_val) / baseline,
        "history": history,
        "config": {
            "cache_dir": str(cache_dir_p), "slice_start": slice_start, "slice_end": slice_end,
            "pool_mode": pool_mode, "action_horizon": action_horizon, "head_hidden": head_hidden,
            "batch_size": batch_size, "epochs": epochs, "lr": lr, "seed": seed,
        },
        "checkpoint_path": str(ckpt_path),
        "runtime_seconds": dt,
    }
    out_path_p.write_text(json.dumps(result, indent=2))
    print(f"[train_proper] saved {out_path_p}")
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out-path", required=True)
    ap.add_argument("--slice-start", type=int, default=30)
    ap.add_argument("--slice-end", type=int, default=35)
    ap.add_argument("--pool-mode", default="image", choices=["image", "all", "text"])
    ap.add_argument("--action-horizon", type=int, default=8)
    ap.add_argument("--head-hidden", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model-dir", default="/vol/weights")
    args = ap.parse_args()
    train_proper(
        cache_dir=args.cache_dir, out_path=args.out_path,
        slice_start=args.slice_start, slice_end=args.slice_end,
        pool_mode=args.pool_mode, action_horizon=args.action_horizon,
        head_hidden=args.head_hidden, batch_size=args.batch_size,
        epochs=args.epochs, lr=args.lr, seed=args.seed,
        model_dir=args.model_dir,
    )
