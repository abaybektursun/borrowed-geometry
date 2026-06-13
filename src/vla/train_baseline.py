"""P-Baseline trainer — MLP head on cached substrate features.

Cache-driven: takes pre-computed pooled features from
    /vol/cache/{dataset}/pooled/L{a:02d}_{b:02d}.pt
and the cached action targets from
    /vol/cache/{dataset}/actions.pt
Does NOT load Gemma weights, NOT run vision tower. Pure MLP training.

If the per-slice pooled cache is missing, calls
src.vla.caching.cache_slice_pooled_features() to build it. The vision-token
prerequisite (vision_tokens.pt) must already exist — produced by
src.vla.caching.cache_libero_vision_features().

Architecture:
    pooled [N, 5376]  →  MLP(5376 → hidden_dim → action_dim)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn


def train_p_baseline(
    pooled: torch.Tensor,        # [N, hidden_dim]
    targets: torch.Tensor,       # [N, action_dim]
    out_dir: str,
    batch_size: int = 32,
    epochs: int = 500,
    lr: float = 1e-3,
    weight_decay: float = 1.0,
    hidden_dim: int = 1024,
    device: str = "cuda",
    seed: int = 42,
    log_every: int = 10,
    checkpoint_name: str = "best_checkpoint.pt",
) -> dict:
    """Batched-SGD MLP training. Saves best-val checkpoint. Returns metrics."""
    pooled = pooled.to(device).float()
    targets = targets.to(device).float()
    N, D = pooled.shape
    action_dim = targets.shape[-1]

    gen = torch.Generator().manual_seed(seed)
    perm = torch.randperm(N, generator=gen)
    split = int(0.8 * N)
    tr_idx, va_idx = perm[:split], perm[split:]

    probe = nn.Sequential(
        nn.Linear(D, hidden_dim),
        nn.ReLU(),
        nn.Dropout(p=0.1),
        nn.Linear(hidden_dim, action_dim),
    ).to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()

    train_mean = targets[tr_idx].mean(dim=0, keepdim=True)
    baseline_mse = ((train_mean - targets[va_idx]) ** 2).mean().item()
    print(f"[train] N_train={len(tr_idx)} N_val={len(va_idx)} D={D} "
          f"action_dim={action_dim} baseline_val_mse={baseline_mse:.4f}")

    train_curve, val_curve = [], []
    per_dim_val_curve = []      # [epochs, action_dim] — diagnose hard dims
    grad_norm_curve = []        # per epoch
    epoch_time_curve = []       # wall-clock per epoch
    best_val_mse = float("inf")
    best_epoch = -1
    best_state = None

    n_batches = (len(tr_idx) + batch_size - 1) // batch_size
    t0 = time.time()
    for epoch in range(epochs):
        t_ep = time.time()
        ep_gen = torch.Generator().manual_seed(seed + epoch)
        shuffled = tr_idx[torch.randperm(len(tr_idx), generator=ep_gen)]
        probe.train()
        epoch_loss = 0.0
        epoch_grad_sq = 0.0
        for bi in range(n_batches):
            bs, be = bi * batch_size, min((bi + 1) * batch_size, len(tr_idx))
            batch_idx = shuffled[bs:be]
            preds = probe(pooled[batch_idx])
            loss = loss_fn(preds, targets[batch_idx])
            opt.zero_grad()
            loss.backward()
            # Pre-step grad norm for diagnostics
            with torch.no_grad():
                gn_sq = sum(
                    (p.grad.detach() ** 2).sum().item()
                    for p in probe.parameters() if p.grad is not None
                )
                epoch_grad_sq += gn_sq
            opt.step()
            epoch_loss += loss.item() * (be - bs)
        epoch_loss /= len(tr_idx)
        epoch_grad_norm = (epoch_grad_sq / max(n_batches, 1)) ** 0.5

        probe.eval()
        with torch.no_grad():
            val_preds = probe(pooled[va_idx])
            val_resid = (val_preds - targets[va_idx]) ** 2  # [N_val, action_dim]
            val_mse = val_resid.mean().item()
            per_dim_val = val_resid.mean(dim=0).cpu().tolist()

        train_curve.append(epoch_loss)
        val_curve.append(val_mse)
        per_dim_val_curve.append(per_dim_val)
        grad_norm_curve.append(epoch_grad_norm)
        epoch_time_curve.append(time.time() - t_ep)
        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone()
                          for k, v in probe.state_dict().items()}

        if epoch % log_every == 0 or epoch == epochs - 1:
            elapsed = time.time() - t0
            print(f"[train] epoch {epoch:4d}/{epochs} "
                  f"train_mse={epoch_loss:.4f} val_mse={val_mse:.4f} "
                  f"best={best_val_mse:.4f}@{best_epoch} "
                  f"grad_norm={epoch_grad_norm:.3f} "
                  f"elapsed={elapsed:.0f}s")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ckpt_path = out / checkpoint_name
    torch.save({
        "state_dict": best_state,
        "best_val_mse": best_val_mse,
        "best_epoch": best_epoch,
        "config": {
            "hidden_dim": hidden_dim, "action_dim": action_dim,
            "batch_size": batch_size, "epochs": epochs,
            "lr": lr, "weight_decay": weight_decay, "seed": seed,
        },
    }, ckpt_path)
    print(f"[train] best checkpoint: {ckpt_path}")

    mse_improvement = (baseline_mse - best_val_mse) / baseline_mse
    n_trainable = sum(p.numel() for p in probe.parameters() if p.requires_grad)
    return {
        "best_val_mse": best_val_mse,
        "best_epoch": best_epoch,
        "baseline_mse": baseline_mse,
        "mse_improvement_vs_baseline": mse_improvement,
        "train_curve": train_curve,
        "val_curve": val_curve,
        "per_dim_val_curve": per_dim_val_curve,
        "grad_norm_curve": grad_norm_curve,
        "epoch_time_seconds": epoch_time_curve,
        "checkpoint_path": str(ckpt_path),
        "n_train": len(tr_idx),
        "n_val": len(va_idx),
        "epochs": epochs,
        "n_trainable_params": n_trainable,
        "hyperparameters": {
            "batch_size": batch_size,
            "lr": lr,
            "weight_decay": weight_decay,
            "hidden_dim": hidden_dim,
            "seed": seed,
        },
    }


def train_from_cache(
    cache_dir: str,
    out_path: str,
    slice_start: int,
    slice_end: int,
    hidden_dim: int = 1024,
    epochs: int = 500,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 1.0,
    seed: int = 42,
    device: str = "cuda",
) -> None:
    """Load cached pooled features + targets, train, write metrics JSON.

    Auto-builds the per-slice pooled cache if missing (requires
    vision_tokens.pt to already exist in cache_dir).
    """
    from src.vla.caching import cache_slice_pooled_features

    pooled_path = (Path(cache_dir) / "pooled"
                   / f"L{slice_start:02d}_{slice_end:02d}.pt")
    if not pooled_path.exists():
        print(f"[train] pooled cache miss → building {pooled_path}")
        # model_dir read from the vision cache metadata so we stay consistent
        meta_path = Path(cache_dir) / "metadata.json"
        if not meta_path.exists():
            raise RuntimeError(
                f"No vision cache at {cache_dir}. "
                f"Run cache_vision first (infra.modal_vla::cache).")
        meta = json.loads(meta_path.read_text())
        cache_slice_pooled_features(
            cache_dir=cache_dir,
            out_dir=str(pooled_path.parent),
            slice_start=slice_start, slice_end=slice_end,
            model_dir=meta["model_dir"],
            device=device,
        )

    print(f"[train] loading pooled {pooled_path}")
    pooled = torch.load(pooled_path)  # [N, 5376]
    actions = torch.load(Path(cache_dir) / "actions.pt")  # [N, H, 7]
    targets = actions.flatten(start_dim=1)  # [N, H*7] full-chunk target

    out_dir = str(Path(out_path).parent)
    # Checkpoint shares stem with the metrics JSON so parallel trainings
    # (e.g. train_matrix across multiple substrates) don't collide.
    checkpoint_name = Path(out_path).stem + "_checkpoint.pt"
    metrics = train_p_baseline(
        pooled=pooled, targets=targets, out_dir=out_dir,
        batch_size=batch_size, epochs=epochs, lr=lr,
        weight_decay=weight_decay, hidden_dim=hidden_dim,
        device=device, seed=seed,
        checkpoint_name=checkpoint_name,
    )
    metrics["slice"] = [slice_start, slice_end]
    metrics["cache_dir"] = cache_dir
    metrics["pooled_path"] = str(pooled_path)
    metrics["n_total"] = int(pooled.shape[0])
    metrics["action_dim"] = int(targets.shape[-1])

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(metrics, indent=2))
    print(f"[train] metrics: {out_path}")
    print(f"[train] best val_mse={metrics['best_val_mse']:.4f} "
          f"@ epoch {metrics['best_epoch']}; "
          f"improvement {metrics['mse_improvement_vs_baseline']*100:.2f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--slice-start", type=int, required=True)
    ap.add_argument("--slice-end", type=int, required=True)
    ap.add_argument("--hidden-dim", type=int, default=1024)
    ap.add_argument("--epochs", type=int, default=500)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    train_from_cache(
        cache_dir=args.cache_dir, out_path=args.out,
        slice_start=args.slice_start, slice_end=args.slice_end,
        hidden_dim=args.hidden_dim, epochs=args.epochs,
        batch_size=args.batch_size, lr=args.lr,
        weight_decay=args.weight_decay, seed=args.seed, device=args.device,
    )


if __name__ == "__main__":
    main()
