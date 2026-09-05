"""S4: Full Gemma 4 31B + LoRA on late layers + MLP head.

This is the CEILING REFERENCE for the extraction Pareto curve. Unlike S1-S3
which extract a slice, S4 uses the FULL Gemma 4 31B forward — bypassing all
the schema/AttentionPool/extraction issues. Tests whether ANY Gemma 4-based
VLA at our compute scale can drive LIBERO above 0% sim.

Architecture:
    image, instruction → processor → input_ids + pixel_values + image_position_ids
    → model.forward (full 60 layers + vision_tower + embed_vision, all FROZEN
      except LoRA on late attention layers)
    → last_hidden_state [B, T, 5376]
    → mean-pool over T (we know language is washed by mean-pool but that's
      not the question here — we want to confirm UPPER bound)
    → MLP head → action chunk

If S4 hits 90%+ sim → frugal slice extraction (S1) is leaving usable signal
on the table and we should work backwards. If S4 also at 0% → Gemma 4 at our
scale (2000 samples, batch 4-8, 50 epochs) is not enough for LIBERO.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from src.vla.lora import LoRALinear


def apply_lora_to_full_model_layers(
    language_model,
    layer_indices: list[int],
    rank: int = 16,
    alpha: float = 32.0,
    target_projections: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj"),
) -> int:
    """Wrap q/k/v/o projections in specified language_model.layers[i] with LoRA."""
    n_trainable = 0
    for i in layer_indices:
        layer = language_model.layers[i]
        attn = layer.self_attn
        for name in target_projections:
            if not hasattr(attn, name):
                continue
            orig = getattr(attn, name)
            if not isinstance(orig, nn.Linear):
                continue
            device = orig.weight.device
            wrapped = LoRALinear(orig, rank=rank, alpha=alpha).to(device)
            setattr(attn, name, wrapped)
            n_trainable += sum(
                p.numel() for p in wrapped.parameters() if p.requires_grad
            )
    return n_trainable


def train_s4(
    out_path: str,
    model_dir: str,
    task_suite_name: str = "libero_spatial",
    num_chunks: int = 2000,
    action_horizon: int = 10,
    lora_layers: list[int] | None = None,
    lora_rank: int = 16,
    lora_alpha: float = 32.0,
    head_hidden: int = 1024,
    batch_size: int = 4,
    epochs: int = 30,
    lr: float = 5e-5,
    weight_decay: float = 0.01,
    seed: int = 42,
    log_every: int = 1,
    device: str = "cuda",
) -> None:
    """S4 training: full Gemma + LoRA on late layers + MLP head + MSE."""
    from transformers import AutoModel, AutoProcessor
    from libero.libero import benchmark as libero_benchmark
    from PIL import Image
    from src.vla.probes.p_action_predict import load_libero_chunks

    if lora_layers is None:
        # Last 6 layers (matches the S1 substrate width — fair comparison
        # in trainable-params footprint between S1 and S4)
        lora_layers = list(range(54, 60))

    # ------------- Data -------------
    print(f"[s4] streaming {num_chunks} LIBERO chunks (H={action_horizon})")
    chunks = load_libero_chunks(num_chunks=num_chunks, action_horizon=action_horizon)
    if not chunks:
        raise RuntimeError("No LIBERO chunks loaded")

    actions = np.stack([c["action_chunk"] for c in chunks], axis=0).astype(np.float32)
    targets_flat = torch.from_numpy(actions).reshape(len(chunks), -1).to(device)
    N = len(chunks)
    H_act = actions.shape[1]
    action_dim = actions.shape[2]
    print(f"[s4] N={N} H_act={H_act} action_dim={action_dim} "
          f"targets shape {targets_flat.shape}")

    # Task instructions
    suite = libero_benchmark.get_benchmark_dict()[task_suite_name]()
    task_instructions = {
        i: suite.get_task(i).language for i in range(suite.n_tasks)
    }
    for i, t in task_instructions.items():
        print(f"[s4]   task {i}: {t}")

    # ------------- Model + LoRA -------------
    print(f"[s4] loading Gemma 4 (full) + processor")
    processor = AutoProcessor.from_pretrained(model_dir)
    model = AutoModel.from_pretrained(
        model_dir, torch_dtype=torch.bfloat16, device_map=device,
    )
    for p in model.parameters():
        p.requires_grad_(False)

    n_lora = apply_lora_to_full_model_layers(
        model.language_model, layer_indices=lora_layers,
        rank=lora_rank, alpha=lora_alpha,
    )
    print(f"[s4] LoRA on layers {lora_layers} → {n_lora:,} trainable params")

    # Sniff hidden dim
    hidden_dim = model.language_model.config.hidden_size
    head = nn.Sequential(
        nn.Linear(hidden_dim, head_hidden),
        nn.ReLU(),
        nn.Dropout(p=0.1),
        nn.Linear(head_hidden, H_act * action_dim),
    ).to(device)
    n_head = sum(p.numel() for p in head.parameters())
    print(f"[s4] head trainable: {n_head:,}; total {n_lora + n_head:,}")

    trainable_params = [p for p in model.parameters() if p.requires_grad] + \
                       list(head.parameters())
    opt = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)

    # ------------- Pre-process images + instructions per-sample -------------
    # Pre-tokenize text-only inputs per task (lang is fixed per task_index).
    # Each batch we still need to call processor with the per-sample image,
    # but we cache the input_ids template + attention_mask per task to skip
    # tokenization in the inner loop.
    rename = {"image_position_ids": "pixel_position_ids"}

    # ------------- Train/val split -------------
    gen = torch.Generator().manual_seed(seed)
    perm = torch.randperm(N, generator=gen)
    split = int(0.8 * N)
    tr_idx = perm[:split].tolist()
    va_idx = perm[split:].tolist()
    train_mean = targets_flat[torch.tensor(tr_idx, device=device)].mean(dim=0, keepdim=True)
    baseline_mse = ((train_mean - targets_flat[torch.tensor(va_idx, device=device)]) ** 2).mean().item()
    print(f"[s4] N_train={len(tr_idx)} N_val={len(va_idx)} "
          f"baseline_val_mse={baseline_mse:.4f}")

    train_loss_curve, val_mse_curve = [], []
    grad_norm_curve, epoch_time_curve = [], []
    best_val_mse = float("inf")
    best_epoch = -1
    best_state = None

    n_batches = (len(tr_idx) + batch_size - 1) // batch_size

    def _batch_forward(indices, training=True):
        """Forward batch of sample indices through full Gemma + head. Returns pred [B, H*action_dim]."""
        instructions = [task_instructions.get(chunks[i].get("task_index", 0), "")
                        for i in indices]
        # Gemma 4 processor expects images as a nested list [[img], [img], ...]
        # — one inner list per text, since each text can have multiple images.
        images = [[chunks[i]["image"]] for i in indices]
        # Tokenize batch (variable length, will be padded)
        inputs = processor(
            text=instructions, images=images,
            return_tensors="pt", padding=True,
        )
        moved = {}
        for k, v in inputs.items():
            if not torch.is_tensor(v):
                continue
            tk = rename.get(k, k)
            moved[tk] = v.to(device)
            if tk == "pixel_values":
                moved[tk] = moved[tk].to(torch.bfloat16)

        ctx = torch.no_grad() if not training else torch.enable_grad()
        with ctx:
            out = model(**moved)
            last_h = out.last_hidden_state                 # [B, T, hidden]
            pooled = last_h.float().mean(dim=1)            # [B, hidden]
            pred = head(pooled)                             # [B, H*action_dim]
        return pred

    t0 = time.time()
    for epoch in range(epochs):
        t_ep = time.time()
        ep_gen = torch.Generator().manual_seed(seed + epoch)
        shuffled = [tr_idx[i] for i in torch.randperm(len(tr_idx), generator=ep_gen).tolist()]
        model.train()
        head.train()
        epoch_loss = 0.0
        epoch_grad_sq = 0.0

        for bi in range(n_batches):
            bs, be = bi * batch_size, min((bi + 1) * batch_size, len(tr_idx))
            batch_indices = shuffled[bs:be]
            tgt = targets_flat[torch.tensor(batch_indices, device=device)]
            pred = _batch_forward(batch_indices, training=True)
            loss = nn.functional.mse_loss(pred, tgt)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            with torch.no_grad():
                gn_sq = sum(
                    (p.grad.detach() ** 2).sum().item()
                    for p in trainable_params if p.grad is not None
                )
                epoch_grad_sq += gn_sq
            opt.step()
            epoch_loss += loss.item() * (be - bs)
        epoch_loss /= len(tr_idx)
        epoch_grad_norm = (epoch_grad_sq / max(n_batches, 1)) ** 0.5

        # Validation
        model.eval()
        head.eval()
        val_preds = []
        for bi in range(0, len(va_idx), batch_size):
            batch_indices = va_idx[bi:bi + batch_size]
            pred = _batch_forward(batch_indices, training=False)
            val_preds.append(pred.detach())
        val_preds_all = torch.cat(val_preds, dim=0)
        val_targets = targets_flat[torch.tensor(va_idx, device=device)]
        val_mse = ((val_preds_all - val_targets) ** 2).mean().item()

        train_loss_curve.append(epoch_loss)
        val_mse_curve.append(val_mse)
        grad_norm_curve.append(epoch_grad_norm)
        epoch_time_curve.append(time.time() - t_ep)

        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_epoch = epoch
            best_state = {
                "model." + k: v.detach().cpu().clone()
                for k, v in model.named_parameters() if v.requires_grad
            }
            best_state.update({
                "head." + k: v.detach().cpu().clone()
                for k, v in head.named_parameters()
            })

        elapsed = time.time() - t0
        if epoch % log_every == 0 or epoch == epochs - 1:
            print(f"[s4] epoch {epoch:3d}/{epochs} "
                  f"train_mse={epoch_loss:.4f} val_mse={val_mse:.4f} "
                  f"best={best_val_mse:.4f}@{best_epoch} "
                  f"grad_norm={epoch_grad_norm:.3f} elapsed={elapsed:.0f}s")

    # Save
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    ckpt_path = out.with_name(out.stem + "_checkpoint.pt")
    config = {
        "strategy": "S4_full_gemma_lora_lang",
        "lora_layers": lora_layers,
        "lora_rank": lora_rank,
        "lora_alpha": lora_alpha,
        "head_hidden": head_hidden,
        "action_horizon": H_act,
        "action_dim": action_dim,
        "hidden_dim": hidden_dim,
        "task_suite": task_suite_name,
        "model_dir": model_dir,
        "num_chunks": num_chunks,
    }
    torch.save({
        "trainable_state_dict": best_state,
        "config": config,
        "best_val_mse": best_val_mse,
        "best_epoch": best_epoch,
    }, ckpt_path)
    print(f"[s4] best checkpoint: {ckpt_path}")

    mse_improvement = (baseline_mse - best_val_mse) / baseline_mse
    result = {
        "strategy_tag": "S4_full_gemma_lora_lang",
        "config": config,
        "best_val_mse": best_val_mse,
        "best_epoch": best_epoch,
        "baseline_mse": baseline_mse,
        "mse_improvement_vs_baseline": mse_improvement,
        "train_loss_curve": train_loss_curve,
        "val_mse_curve": val_mse_curve,
        "grad_norm_curve": grad_norm_curve,
        "epoch_time_seconds": epoch_time_curve,
        "checkpoint_path": str(ckpt_path),
        "n_train": len(tr_idx),
        "n_val": len(va_idx),
        "epochs": epochs,
        "n_lora_params": n_lora,
        "n_head_params": n_head,
        "n_trainable_params": n_lora + n_head,
        "hyperparameters": {
            "batch_size": batch_size, "lr": lr,
            "weight_decay": weight_decay, "seed": seed,
        },
        "task_instructions": task_instructions,
    }
    out.write_text(json.dumps(result, indent=2))
    print(f"[s4] metrics: {out}")
    print(f"[s4] best val_mse={best_val_mse:.4f} @ ep {best_epoch}; "
          f"improvement {mse_improvement * 100:.2f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--task-suite", default="libero_spatial")
    ap.add_argument("--num-chunks", type=int, default=2000)
    ap.add_argument("--action-horizon", type=int, default=10)
    ap.add_argument("--lora-layers", default="54,55,56,57,58,59")
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--lora-alpha", type=float, default=32.0)
    ap.add_argument("--head-hidden", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    lora_layers = [int(x) for x in args.lora_layers.split(",")]
    train_s4(
        out_path=args.out, model_dir=args.model_dir,
        task_suite_name=args.task_suite,
        num_chunks=args.num_chunks, action_horizon=args.action_horizon,
        lora_layers=lora_layers,
        lora_rank=args.lora_rank, lora_alpha=args.lora_alpha,
        head_hidden=args.head_hidden,
        batch_size=args.batch_size, epochs=args.epochs,
        lr=args.lr, weight_decay=args.weight_decay, seed=args.seed,
    )


if __name__ == "__main__":
    main()
