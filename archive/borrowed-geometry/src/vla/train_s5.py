"""S5 trainer: LoRA-on-slice + instruction conditioning + attention-pool head.

Reuses cached `vision_tokens.pt` + `actions.pt` + `task_indices.pt` from the
modal_vla cache pipeline. Adds the LIBERO benchmark API to map task_index →
instruction string (so we don't have to re-cache features with text).

Training-only forward (no rollouts here — sim eval is `eval_libero.py`).

Trainable params:
    LoRA adapters on slice q/k/v/o projections (~4M for L30-L35 @ rank=16)
    Attention-pool head + MLP (~30M for hidden_mid=1024, queries=8)
    Total ~34M trainable; frozen Gemma 4 31B base stays frozen.

Saves:
    {out_path stem}_checkpoint.pt   — trainable state dict + config
    {out_path}                       — metrics JSON (curves, hyperparams, params count)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn

from src.vla.heads import AttentionPoolMLP
from src.vla.language import encode_instruction
from src.vla.lora import apply_lora_to_slice


def _build_lang_cache(processor, full_model, task_instructions: dict, device: str,
                      max_length: int = 48) -> dict:
    """task_idx → (embeds [T_l, H], mask [T_l]). Pre-encoded once."""
    cache = {}
    for ti, txt in task_instructions.items():
        embeds, mask = encode_instruction(
            processor, full_model, txt or "", device, max_length=max_length,
        )
        cache[int(ti)] = (embeds[0].detach(), mask[0].detach())
    return cache


def _gather_batch_lang(
    task_indices_batch: torch.Tensor,
    lang_cache: dict,
    fallback_idx: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build [B, T_l, H] embeds + [B, T_l] mask from per-task cache."""
    embeds_list, masks_list = [], []
    for ti in task_indices_batch.tolist():
        if ti not in lang_cache:
            ti = fallback_idx
        e, m = lang_cache[ti]
        embeds_list.append(e)
        masks_list.append(m)
    return torch.stack(embeds_list, dim=0), torch.stack(masks_list, dim=0)


def train_s5(
    cache_dir: str,
    out_path: str,
    slice_start: int,
    slice_end: int,
    model_dir: str,
    task_suite_name: str = "libero_spatial",
    lora_rank: int = 16,
    lora_alpha: float = 32.0,
    head_hidden: int = 1024,
    num_queries: int = 8,
    batch_size: int = 16,
    epochs: int = 200,
    lr: float = 1e-3,
    weight_decay: float = 0.01,
    seed: int = 42,
    log_every: int = 5,
    device: str = "cuda",
    use_lora: bool = True,
    use_language: bool = True,
) -> None:
    """`use_lora=False`, `use_language=False` → reduces to S1+G1 ablation
    (frozen slice + attention-pool head, image only) for isolating which
    of LoRA / language / spatial-head is the load-bearing change vs S1."""
    from transformers import AutoModel, AutoProcessor
    from src.backbone import GemmaSlice
    from libero.libero import benchmark as libero_benchmark

    cache = Path(cache_dir)
    print(f"[s5] loading cached features from {cache_dir}")
    vision_tokens = torch.load(cache / "vision_tokens.pt")        # [N, T_v, H]
    actions = torch.load(cache / "actions.pt").float()            # [N, H_act, action_dim]
    task_indices = torch.load(cache / "task_indices.pt").long()   # [N]
    N, T_v, hidden_dim = vision_tokens.shape
    H_act = actions.shape[1]
    action_dim = actions.shape[2]
    targets = actions.reshape(N, H_act * action_dim).to(device)   # [N, H*7]
    print(f"[s5] N={N} T_v={T_v} hidden_dim={hidden_dim} H_act={H_act} "
          f"action_dim={action_dim}")

    # LIBERO benchmark → instruction strings per task_index
    print(f"[s5] loading LIBERO {task_suite_name} benchmark for task instructions")
    benchmark_dict = libero_benchmark.get_benchmark_dict()
    suite = benchmark_dict[task_suite_name]()
    task_instructions = {
        i: suite.get_task(i).language for i in range(suite.n_tasks)
    }
    print(f"[s5] {len(task_instructions)} task instructions:")
    for i, t in task_instructions.items():
        print(f"  task {i}: {t}")

    # Gemma loaders for vision + lang frontend (we already have cached vision_tokens
    # for actual training, but need language_model for instruction embedding).
    print(f"[s5] loading Gemma processor + language_model (for instruction embed)")
    processor = AutoProcessor.from_pretrained(model_dir)
    full_model = AutoModel.from_pretrained(
        model_dir, torch_dtype=torch.bfloat16, device_map=device,
    )
    # Drop vision tower — we have cached vision tokens.
    if hasattr(full_model, "vision_tower"):
        del full_model.vision_tower
    if hasattr(full_model, "embed_vision"):
        del full_model.embed_vision
    torch.cuda.empty_cache()

    if use_language:
        lang_cache = _build_lang_cache(processor, full_model, task_instructions, device)
        T_l = next(iter(lang_cache.values()))[0].shape[0]
        fallback_task = next(iter(lang_cache.keys()))
        print(f"[s5] lang cache built; T_l={T_l}")
    else:
        lang_cache = None
        T_l = 0
        fallback_task = None
        print(f"[s5] language disabled — vision-only forward")
    # Free language_model after building cache — embeddings already computed.
    if hasattr(full_model, "language_model"):
        del full_model.language_model
    del full_model
    torch.cuda.empty_cache()

    # Build GemmaSlice + optionally LoRA
    print(f"[s5] building GemmaSlice L{slice_start}-L{slice_end} (use_lora={use_lora})")
    gemma = GemmaSlice(start=slice_start, end=slice_end, model_dir=model_dir).to(device)
    if use_lora:
        n_lora = apply_lora_to_slice(gemma, rank=lora_rank, alpha=lora_alpha)
        print(f"[s5] LoRA trainable params: {n_lora:,}")
    else:
        n_lora = 0
        print(f"[s5] LoRA disabled — slice fully frozen")

    # Head
    head = AttentionPoolMLP(
        hidden_in=hidden_dim, hidden_mid=head_hidden,
        action_dim_total=H_act * action_dim,
        num_queries=num_queries,
    ).to(device)
    n_head = sum(p.numel() for p in head.parameters() if p.requires_grad)
    print(f"[s5] head trainable params: {n_head:,}")
    n_trainable = n_lora + n_head
    print(f"[s5] TOTAL trainable params: {n_trainable:,} "
          f"({n_trainable / 1e6:.2f}M)")

    trainable_params = [p for p in gemma.parameters() if p.requires_grad] + \
                       list(head.parameters())
    opt = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()

    # Train/val split — same seed as p_baseline for comparable curves
    gen = torch.Generator().manual_seed(seed)
    perm = torch.randperm(N, generator=gen)
    split = int(0.8 * N)
    tr_idx, va_idx = perm[:split], perm[split:]

    train_mean = targets[tr_idx].mean(dim=0, keepdim=True)
    baseline_mse = ((train_mean - targets[va_idx]) ** 2).mean().item()
    print(f"[s5] N_train={len(tr_idx)} N_val={len(va_idx)} "
          f"baseline_val_mse={baseline_mse:.4f}")

    train_curve, val_curve = [], []
    per_dim_val_curve = []
    grad_norm_curve = []
    epoch_time_curve = []
    best_val_mse = float("inf")
    best_epoch = -1
    best_state = None

    n_batches = (len(tr_idx) + batch_size - 1) // batch_size
    t0 = time.time()
    for epoch in range(epochs):
        t_ep = time.time()
        ep_gen = torch.Generator().manual_seed(seed + epoch)
        shuffled = tr_idx[torch.randperm(len(tr_idx), generator=ep_gen)]
        gemma.train()
        head.train()
        epoch_loss = 0.0
        epoch_grad_sq = 0.0
        for bi in range(n_batches):
            bs, be = bi * batch_size, min((bi + 1) * batch_size, len(tr_idx))
            batch_idx = shuffled[bs:be]
            B = be - bs

            vis = vision_tokens[batch_idx].to(device)             # [B, T_v, H] bf16
            tis = task_indices[batch_idx]
            if use_language:
                lang_embeds, lang_mask = _gather_batch_lang(
                    tis, lang_cache, fallback_task,
                )
                combined = torch.cat([lang_embeds, vis], dim=1)   # [B, T_l+T_v, H]
                kpm = torch.zeros(B, T_l + T_v, dtype=torch.bool, device=device)
                kpm[:, :T_l] = (lang_mask == 0)
            else:
                combined = vis                                    # [B, T_v, H]
                kpm = None
            out = gemma(combined)
            preds = head(out, key_padding_mask=kpm)               # [B, H*7]
            tgt = targets[batch_idx]
            loss = loss_fn(preds, tgt)

            opt.zero_grad()
            loss.backward()
            # Gradient clipping — protects against the rare gradient-explosion
            # event we saw at epoch 120 in the first S5 run.
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            with torch.no_grad():
                gn_sq = sum(
                    (p.grad.detach() ** 2).sum().item()
                    for p in trainable_params if p.grad is not None
                )
                epoch_grad_sq += gn_sq
            opt.step()
            epoch_loss += loss.item() * B
        epoch_loss /= len(tr_idx)
        epoch_grad_norm = (epoch_grad_sq / max(n_batches, 1)) ** 0.5

        # Val pass — same batched forward
        gemma.eval()
        head.eval()
        with torch.no_grad():
            all_preds = []
            for bi in range(0, len(va_idx), batch_size):
                vb = va_idx[bi:bi + batch_size]
                vis = vision_tokens[vb].to(device)
                tis = task_indices[vb]
                B = vb.shape[0]
                if use_language:
                    lang_embeds, lang_mask = _gather_batch_lang(
                        tis, lang_cache, fallback_task,
                    )
                    combined = torch.cat([lang_embeds, vis], dim=1)
                    kpm = torch.zeros(B, T_l + T_v, dtype=torch.bool, device=device)
                    kpm[:, :T_l] = (lang_mask == 0)
                else:
                    combined = vis
                    kpm = None
                out = gemma(combined)
                preds = head(out, key_padding_mask=kpm)
                all_preds.append(preds)
            val_preds = torch.cat(all_preds, dim=0)
            val_resid = (val_preds - targets[va_idx]) ** 2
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
            best_state = {
                "slice." + k: v.detach().cpu().clone()
                for k, v in gemma.named_parameters()
                if v.requires_grad
            }
            best_state.update({
                "head." + k: v.detach().cpu().clone()
                for k, v in head.named_parameters()
            })

        if epoch % log_every == 0 or epoch == epochs - 1:
            elapsed = time.time() - t0
            print(f"[s5] epoch {epoch:4d}/{epochs} "
                  f"train_mse={epoch_loss:.4f} val_mse={val_mse:.4f} "
                  f"best={best_val_mse:.4f}@{best_epoch} "
                  f"grad_norm={epoch_grad_norm:.3f} "
                  f"elapsed={elapsed:.0f}s")

    # Save checkpoint
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    ckpt_path = out.with_name(out.stem + "_checkpoint.pt")
    config = {
        "slice": [slice_start, slice_end],
        "lora_rank": lora_rank,
        "lora_alpha": lora_alpha,
        "head_hidden": head_hidden,
        "num_queries": num_queries,
        "action_horizon": H_act,
        "action_dim": action_dim,
        "max_lang_length": T_l,
        "hidden_dim": hidden_dim,
        "task_suite": task_suite_name,
    }
    torch.save({
        "trainable_state_dict": best_state,
        "config": config,
        "best_val_mse": best_val_mse,
        "best_epoch": best_epoch,
    }, ckpt_path)
    print(f"[s5] best checkpoint: {ckpt_path}")

    mse_improvement = (baseline_mse - best_val_mse) / baseline_mse
    result = {
        "strategy": "S5_lora_lang_spatial",
        "slice": [slice_start, slice_end],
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
        "n_lora_params": n_lora,
        "n_head_params": n_head,
        "hyperparameters": {
            "batch_size": batch_size, "lr": lr,
            "weight_decay": weight_decay, "seed": seed,
            "lora_rank": lora_rank, "lora_alpha": lora_alpha,
            "head_hidden": head_hidden, "num_queries": num_queries,
        },
        "config": config,
        "task_instructions": task_instructions,
    }
    out.write_text(json.dumps(result, indent=2))
    print(f"[s5] metrics: {out}")
    print(f"[s5] best val_mse={best_val_mse:.4f} @ epoch {best_epoch}; "
          f"improvement {mse_improvement * 100:.2f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--slice-start", type=int, required=True)
    ap.add_argument("--slice-end", type=int, required=True)
    ap.add_argument("--task-suite", default="libero_spatial")
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--lora-alpha", type=float, default=32.0)
    ap.add_argument("--head-hidden", type=int, default=1024)
    ap.add_argument("--num-queries", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    train_s5(
        cache_dir=args.cache_dir, out_path=args.out, model_dir=args.model_dir,
        slice_start=args.slice_start, slice_end=args.slice_end,
        task_suite_name=args.task_suite,
        lora_rank=args.lora_rank, lora_alpha=args.lora_alpha,
        head_hidden=args.head_hidden, num_queries=args.num_queries,
        batch_size=args.batch_size, epochs=args.epochs,
        lr=args.lr, weight_decay=args.weight_decay, seed=args.seed,
    )


if __name__ == "__main__":
    main()
