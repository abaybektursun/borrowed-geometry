"""V1/V2 distillation fine-tune of SmolVLA on LIBERO-Spatial.

V1: BC loss (SmolVLA's native flow-matching) only.
V2: BC loss + 0.5 * Procrustes residual vs Gemma 4 L29 attention-pooled.

Per goal spec — identical hyperparams, identical data, identical init,
identical step count. Only difference: distill loss on/off.

Cache layout per src/vla/distill/data.py.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from src.vla.distill.data import (
    DistillDataset, collate_distill, compute_libero_dataset_stats,
)
from src.vla.distill.loss import DistillLoss
from src.vla.distill.pool import AttentionPool
from src.vla.distill.student import SmolVLAStudent


CAMERA_KEYS = (
    "observation.images.camera1",
    "observation.images.camera2",
    "observation.images.camera3",
)


def build_smolvla_batch(
    sample: dict,
    student: SmolVLAStudent,
    device: str,
    chunk_size: int,
    max_action_dim: int,
    max_state_dim: int,
) -> dict:
    """Convert DistillDataset batch to SmolVLA's batch format.

    Pre-flight #1 confirmed required keys:
      observation.images.{camera1,2,3}     [B, 3, 256, 256]
      observation.state                    [B, max_state_dim]
      action                               [B, chunk_size, max_action_dim]
      observation.language.tokens          [B, tokenizer_max_length]
      observation.language.attention_mask  [B, tokenizer_max_length]
      action_is_pad                        [B, chunk_size] bool
      task                                 [str] * B   (kept for select_action)
    LIBERO has 1 camera — duplicate to all 3 slots.
    """
    B, A_h, A_d = sample["action"].shape
    pad_action_d = max(max_action_dim - A_d, 0)
    if pad_action_d > 0:
        action = torch.cat(
            [sample["action"], torch.zeros(B, A_h, pad_action_d)], dim=-1,
        )
    else:
        action = sample["action"][..., :max_action_dim]
    if A_h < chunk_size:
        pad_h = torch.zeros(B, chunk_size - A_h, action.shape[-1])
        action = torch.cat([action, pad_h], dim=1)
    elif A_h > chunk_size:
        action = action[:, :chunk_size]

    S = sample["state"].shape[-1]
    pad_state_d = max(max_state_dim - S, 0)
    if pad_state_d > 0:
        state = torch.cat(
            [sample["state"], torch.zeros(B, pad_state_d)], dim=-1,
        )
    else:
        state = sample["state"][..., :max_state_dim]

    lang_ids, lang_mask = student.tokenize_tasks(sample["instruction"], device)

    img = sample["image"].to(device)
    batch = {
        "observation.state": state.to(device),
        "action": action.to(device),
        "observation.language.tokens":         lang_ids,
        "observation.language.attention_mask": lang_mask,
        "task": sample["instruction"],
        "action_is_pad": torch.zeros(B, chunk_size, dtype=torch.bool, device=device),
    }
    for k in CAMERA_KEYS:
        batch[k] = img
    return batch


def train(
    arm: str,                       # "V1" or "V2"
    cache_dir: str,
    out_dir: str,
    n_steps: int = 5000,
    batch_size: int = 32,
    lr: float = 5e-5,
    weight_decay: float = 0.01,
    warmup_steps: int = 200,
    distill_weight: float = 0.5,
    pool_queries: int = 4,
    pool_heads: int = 8,
    val_size: int = 200,
    val_every: int = 500,
    ckpt_every: int = 500,
    chunk_size: int = 10,            # match existing cache
    n_limit: int | None = None,
    device: str = "cuda",
    seed: int = 7,
):
    """Train V1 or V2 arm. Writes:
        {out_dir}/{arm}/best_ckpt.pt
        {out_dir}/{arm}/final_ckpt.pt
        {out_dir}/{arm}/metrics.json
    """
    assert arm in ("V1", "V2")
    out = Path(out_dir) / arm
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)

    print(f"[{arm}] loading dataset from {cache_dir}")
    ds = DistillDataset(cache_dir, slice_layer=29, n_limit=n_limit)
    N = len(ds)
    val_idx = list(range(N - val_size, N))
    train_idx = list(range(0, N - val_size))
    train_ds = Subset(ds, train_idx)
    val_ds = Subset(ds, val_idx)
    print(f"[{arm}] N={N} train={len(train_ds)} val={len(val_ds)}")

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        collate_fn=collate_distill, num_workers=2, pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        collate_fn=collate_distill, num_workers=1, pin_memory=True,
    )

    print(f"[{arm}] computing LIBERO dataset_stats")
    stats = compute_libero_dataset_stats(cache_dir)
    print(f"[{arm}] action mean={stats['action']['mean'].tolist()}")
    print(f"[{arm}] action std={stats['action']['std'].tolist()}")

    print(f"[{arm}] building SmolVLAStudent")
    student = SmolVLAStudent(
        "lerobot/smolvla_base", dataset_stats=stats,
        action_dim=7, state_dim=8,
    ).to(device)
    # Override chunk to match cache. Linear projections aren't chunk-dependent.
    student.policy.config.chunk_size = chunk_size
    student.policy.config.n_action_steps = chunk_size
    # SmolVLA detects features at __init__; chunk attr is read at forward.

    # Probe expert hidden size by a no-op forward? Use property.
    expert_h = student.expert_hidden_size
    cfg = student.policy.config
    max_action_dim = int(cfg.max_action_dim)
    max_state_dim = int(cfg.max_state_dim)
    print(f"[{arm}] expert_hidden={expert_h} "
          f"max_action_dim={max_action_dim} max_state_dim={max_state_dim}")

    student_pool = AttentionPool(
        embed_dim=expert_h, n_queries=pool_queries, n_heads=pool_heads,
    ).to(device)
    teacher_hidden_dim = int(ds.teacher_hs.shape[-1])  # 5376
    teacher_pool = AttentionPool(
        embed_dim=teacher_hidden_dim, n_queries=pool_queries, n_heads=pool_heads,
    ).to(device)
    distill = DistillLoss(
        teacher_pooled_dim=teacher_hidden_dim * pool_queries,
        student_pooled_dim=expert_h * pool_queries,
    ).to(device)

    # Optimizer
    train_params = list(student.parameters()) + list(student_pool.parameters())
    if arm == "V2":
        train_params += list(teacher_pool.parameters()) + list(distill.parameters())
    optim = torch.optim.AdamW(
        [p for p in train_params if p.requires_grad],
        lr=lr, weight_decay=weight_decay,
    )

    def lr_at(step):
        if step < warmup_steps:
            return lr * (step + 1) / warmup_steps
        return lr

    # Train loop
    metrics = {
        "arm": arm,
        "config": {
            "n_steps": n_steps, "batch_size": batch_size, "lr": lr,
            "weight_decay": weight_decay, "warmup_steps": warmup_steps,
            "distill_weight": distill_weight, "pool_queries": pool_queries,
            "val_size": val_size, "chunk_size": chunk_size, "seed": seed,
        },
        "train": [],   # list of {step, action_loss, distill_loss, total_loss}
        "val":   [],   # list of {step, val_action_loss}
        "best": {"step": -1, "val_action_loss": float("inf")},
        "t_start": time.time(),
    }

    print(f"[{arm}] training {n_steps} steps")
    step = 0
    train_iter = iter(train_loader)
    while step < n_steps:
        try:
            sample = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            sample = next(train_iter)

        for g in optim.param_groups:
            g["lr"] = lr_at(step)
        batch = build_smolvla_batch(
            sample, student, device, chunk_size, max_action_dim, max_state_dim,
        )
        action_loss, _ld, suffix_out = student(batch)

        if arm == "V2":
            s_pool = student_pool(suffix_out)
            teacher_hs = sample["teacher_hs"].to(device).to(torch.float32)
            teacher_mask = sample["teacher_img_mask"].to(device)
            t_pool = teacher_pool(teacher_hs, mask=teacher_mask)
            d_loss = distill(s_pool, t_pool)
            total = action_loss + distill_weight * d_loss
        else:
            d_loss = torch.tensor(0.0, device=device)
            total = action_loss

        optim.zero_grad(set_to_none=True)
        total.backward()
        optim.step()

        if step % 50 == 0 or step == n_steps - 1:
            metrics["train"].append({
                "step": step,
                "action_loss": float(action_loss.detach()),
                "distill_loss": float(d_loss.detach()),
                "total_loss": float(total.detach()),
                "lr": lr_at(step),
            })
            elapsed = time.time() - metrics["t_start"]
            print(f"[{arm}] step={step}/{n_steps} "
                  f"action={action_loss.item():.4f} "
                  f"distill={d_loss.item():.4f} "
                  f"total={total.item():.4f} "
                  f"lr={lr_at(step):.2e} t={elapsed:.0f}s")

        if (step + 1) % val_every == 0 or step == n_steps - 1:
            student.eval()
            val_losses = []
            with torch.no_grad():
                for vs in val_loader:
                    vb = build_smolvla_batch(
                        vs, student, device, chunk_size,
                        max_action_dim, max_state_dim,
                    )
                    vl, _, _ = student(vb)
                    val_losses.append(vl.item())
            student.train()
            val_loss = sum(val_losses) / max(len(val_losses), 1)
            metrics["val"].append({"step": step, "val_action_loss": val_loss})
            print(f"[{arm}] val@{step}: action_loss={val_loss:.4f}")
            if val_loss < metrics["best"]["val_action_loss"]:
                metrics["best"] = {"step": step, "val_action_loss": val_loss}
                torch.save({
                    "step": step,
                    "policy": student.policy.state_dict(),
                    "student_pool": student_pool.state_dict(),
                    "teacher_pool": teacher_pool.state_dict() if arm == "V2" else None,
                    "distill": distill.state_dict() if arm == "V2" else None,
                    "config": metrics["config"],
                    "dataset_stats": stats,
                    "val_action_loss": val_loss,
                }, out / "best_ckpt.pt")
                print(f"[{arm}] best ckpt @ step {step} val={val_loss:.4f}")

        if (step + 1) % ckpt_every == 0:
            torch.save({
                "step": step,
                "policy": student.policy.state_dict(),
                "student_pool": student_pool.state_dict(),
                "teacher_pool": teacher_pool.state_dict() if arm == "V2" else None,
                "distill": distill.state_dict() if arm == "V2" else None,
                "config": metrics["config"],
                "dataset_stats": stats,
            }, out / f"step_{step + 1:05d}.pt")

        step += 1

    # Save final
    torch.save({
        "step": step - 1,
        "policy": student.policy.state_dict(),
        "student_pool": student_pool.state_dict(),
        "teacher_pool": teacher_pool.state_dict() if arm == "V2" else None,
        "distill": distill.state_dict() if arm == "V2" else None,
        "config": metrics["config"],
        "dataset_stats": stats,
    }, out / "final_ckpt.pt")

    metrics["t_end"] = time.time()
    metrics["elapsed_seconds"] = metrics["t_end"] - metrics["t_start"]
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"[{arm}] done. elapsed={metrics['elapsed_seconds']:.0f}s "
          f"best_val_step={metrics['best']['step']} "
          f"best_val_loss={metrics['best']['val_action_loss']:.4f}")
    return metrics
