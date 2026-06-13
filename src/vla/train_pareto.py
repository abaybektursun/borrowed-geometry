"""Pareto-curve trainer — canonical entry for all extraction × loss strategies.

Replaces the loss-bound train_s5.py with a multi-axis trainer:

    Substrate axis:    use_lora, lora_rank, [future: full FT, multi-tap, etc]
    Language axis:     use_language (concat instruction tokens before slice)
    Pool axis:         pool_kind ∈ {mean, attention}
    Loss axis:         loss_kind ∈ {mse, flow_matching, diffusion, fast_tokens}

All combinations train through the same loop, with uniform val metric
(sampled-action MSE) so per-strategy results are directly comparable.

Reuses cached `vision_tokens.pt` + `actions.pt` + `task_indices.pt`. Uses
LIBERO benchmark API for instruction strings.

Saves:
    {out_path}.json                 metrics (curves, hyperparams, params, config)
    {out_path stem}_checkpoint.pt   trainable state dict + config
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from src.vla.heads import AttentionPool, MeanPool
from src.vla.action_losses import (
    MSEHead, FlowMatchingHead, DiffusionHead, FASTTokenHead,
)
from src.vla.action_losses.composite import CompositeHead
from src.vla.language import encode_instruction
from src.vla.lora import apply_lora_to_slice


# ---------------- Helpers ----------------

def _build_lang_cache(processor, full_model, task_instructions: dict, device: str,
                      max_length: int = 48) -> dict:
    cache = {}
    for ti, txt in task_instructions.items():
        embeds, mask = encode_instruction(
            processor, full_model, txt or "", device, max_length=max_length,
        )
        cache[int(ti)] = (embeds[0].detach(), mask[0].detach())
    return cache


def _gather_batch_lang(
    task_indices_batch: torch.Tensor, lang_cache: dict, fallback_idx: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    embeds_list, masks_list = [], []
    for ti in task_indices_batch.tolist():
        if ti not in lang_cache:
            ti = fallback_idx
        e, m = lang_cache[ti]
        embeds_list.append(e)
        masks_list.append(m)
    return torch.stack(embeds_list, dim=0), torch.stack(masks_list, dim=0)


def _build_pool(pool_kind: str, hidden_in: int, hidden_mid: int,
                num_queries: int, device: str) -> nn.Module:
    if pool_kind == "mean":
        return MeanPool(hidden_in=hidden_in).to(device)
    elif pool_kind == "attention":
        return AttentionPool(
            hidden_in=hidden_in, hidden_mid=hidden_mid, num_queries=num_queries,
        ).to(device)
    raise ValueError(f"unknown pool_kind: {pool_kind}")


def _build_loss_head(
    loss_kind: str, feature_dim: int, action_horizon: int, action_dim: int,
    head_hidden: int, fast_tokenizer=None, device: str = "cuda",
) -> nn.Module:
    if loss_kind == "mse":
        return MSEHead(
            feature_dim=feature_dim, action_horizon=action_horizon,
            action_dim=action_dim, hidden_dim=head_hidden,
        ).to(device)
    elif loss_kind == "flow_matching":
        return FlowMatchingHead(
            feature_dim=feature_dim, action_horizon=action_horizon,
            action_dim=action_dim, hidden_dim=head_hidden,
        ).to(device)
    elif loss_kind == "diffusion":
        return DiffusionHead(
            feature_dim=feature_dim, action_horizon=action_horizon,
            action_dim=action_dim, hidden_dim=head_hidden,
        ).to(device)
    elif loss_kind == "fast_tokens":
        if fast_tokenizer is None:
            raise ValueError("loss_kind=fast_tokens requires fast_tokenizer")
        return FASTTokenHead(
            feature_dim=feature_dim, action_horizon=action_horizon,
            action_dim=action_dim,
            vocab_size=fast_tokenizer.vocab_size,
            max_tokens=fast_tokenizer.max_length,
            hidden_dim=head_hidden,
            tokenizer=fast_tokenizer,
        ).to(device)
    raise ValueError(f"unknown loss_kind: {loss_kind}")


# ---------------- Main training entry ----------------

def train_pareto(
    cache_dir: str,
    out_path: str,
    slice_start: int,
    slice_end: int,
    model_dir: str,
    task_suite_name: str = "libero_spatial",
    use_lora: bool = True,
    lora_rank: int = 16,
    lora_alpha: float = 32.0,
    use_language: bool = True,
    pool_kind: str = "attention",
    loss_kind: str = "mse",
    head_hidden: int = 1024,
    num_queries: int = 8,
    batch_size: int = 16,
    epochs: int = 200,
    lr: float = 1e-3,
    weight_decay: float = 0.01,
    seed: int = 42,
    log_every: int = 5,
    device: str = "cuda",
    sample_steps: int = 10,
) -> None:
    """Train one Pareto-curve point — see module docstring for axes."""
    from transformers import AutoModel, AutoProcessor
    from src.backbone import GemmaSlice
    from libero.libero import benchmark as libero_benchmark

    # ------------- Data -------------
    cache = Path(cache_dir)
    print(f"[pareto] loading cached features from {cache_dir}")
    vision_tokens = torch.load(cache / "vision_tokens.pt")        # [N, T_v, H]
    actions = torch.load(cache / "actions.pt").float()            # [N, H_act, action_dim]
    task_indices = torch.load(cache / "task_indices.pt").long()
    N, T_v, hidden_dim = vision_tokens.shape
    H_act = actions.shape[1]
    action_dim = actions.shape[2]
    targets_flat = actions.reshape(N, H_act * action_dim).to(device)
    print(f"[pareto] N={N} T_v={T_v} hidden_dim={hidden_dim} H_act={H_act} "
          f"action_dim={action_dim} | use_lora={use_lora} use_language={use_language} "
          f"pool={pool_kind} loss={loss_kind}")

    # ------------- Instruction cache (only if use_language) -------------
    print(f"[pareto] loading LIBERO {task_suite_name} for task instructions")
    suite = libero_benchmark.get_benchmark_dict()[task_suite_name]()
    task_instructions = {
        i: suite.get_task(i).language for i in range(suite.n_tasks)
    }
    print(f"[pareto] {len(task_instructions)} tasks:")
    for i, t in task_instructions.items():
        print(f"  task {i}: {t}")

    processor = AutoProcessor.from_pretrained(model_dir)
    full_model = AutoModel.from_pretrained(
        model_dir, torch_dtype=torch.bfloat16, device_map=device,
    )
    if hasattr(full_model, "vision_tower"):
        del full_model.vision_tower
    if hasattr(full_model, "embed_vision"):
        del full_model.embed_vision
    torch.cuda.empty_cache()

    if use_language:
        lang_cache = _build_lang_cache(processor, full_model, task_instructions, device)
        T_l = next(iter(lang_cache.values()))[0].shape[0]
        fallback_task = next(iter(lang_cache.keys()))
        print(f"[pareto] lang cache built; T_l={T_l}")
    else:
        lang_cache, T_l, fallback_task = None, 0, None
        print(f"[pareto] language disabled — vision-only forward")

    if hasattr(full_model, "language_model"):
        del full_model.language_model
    del full_model
    torch.cuda.empty_cache()

    # ------------- FAST+ tokenize (only if loss_kind="fast_tokens") -------------
    fast_tokenizer = None
    target_ids = target_mask = None
    if loss_kind == "fast_tokens":
        from src.vla.action_losses import FASTTokenizer
        fast_tokenizer = FASTTokenizer(max_length=32)
        print(f"[pareto] FAST+ tokenizing {N} chunks (one-time)")
        target_ids, target_mask = fast_tokenizer.encode(actions.cpu().numpy())
        target_ids = target_ids.to(device)
        target_mask = target_mask.to(device)
        print(f"[pareto] target_ids shape: {tuple(target_ids.shape)} "
              f"valid_tokens/chunk: mean={target_mask.sum(dim=1).float().mean():.1f}")

    # ------------- Substrate (GemmaSlice + optional LoRA) -------------
    print(f"[pareto] building GemmaSlice L{slice_start}-L{slice_end}")
    gemma = GemmaSlice(start=slice_start, end=slice_end, model_dir=model_dir).to(device)
    if use_lora:
        n_lora = apply_lora_to_slice(gemma, rank=lora_rank, alpha=lora_alpha)
        print(f"[pareto] LoRA trainable: {n_lora:,}")
    else:
        n_lora = 0
        print(f"[pareto] LoRA disabled — slice fully frozen")

    # ------------- Pool + Loss head -------------
    pool = _build_pool(pool_kind, hidden_in=hidden_dim, hidden_mid=head_hidden,
                       num_queries=num_queries, device=device)
    feature_dim = pool.feature_dim
    print(f"[pareto] pool={pool_kind} → feature_dim={feature_dim}")
    loss_head = _build_loss_head(
        loss_kind=loss_kind, feature_dim=feature_dim,
        action_horizon=H_act, action_dim=action_dim, head_hidden=head_hidden,
        fast_tokenizer=fast_tokenizer, device=device,
    )
    head = CompositeHead(pool=pool, loss_head=loss_head).to(device)
    n_head = sum(p.numel() for p in head.parameters() if p.requires_grad)
    n_trainable = n_lora + n_head
    print(f"[pareto] head trainable: {n_head:,} | TOTAL: {n_trainable:,} "
          f"({n_trainable / 1e6:.2f}M)")

    trainable_params = (
        [p for p in gemma.parameters() if p.requires_grad]
        + list(head.parameters())
    )
    opt = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)

    # ------------- Train/val split -------------
    gen = torch.Generator().manual_seed(seed)
    perm = torch.randperm(N, generator=gen)
    split = int(0.8 * N)
    tr_idx, va_idx = perm[:split], perm[split:]
    train_mean = targets_flat[tr_idx].mean(dim=0, keepdim=True)
    baseline_mse = ((train_mean - targets_flat[va_idx]) ** 2).mean().item()
    print(f"[pareto] N_train={len(tr_idx)} N_val={len(va_idx)} "
          f"baseline_val_mse={baseline_mse:.4f}")

    # ------------- Logging buffers -------------
    train_loss_curve, val_mse_curve = [], []
    per_dim_val_curve, grad_norm_curve, epoch_time_curve = [], [], []
    best_val_mse = float("inf")
    best_epoch = -1
    best_state: dict | None = None

    n_batches = (len(tr_idx) + batch_size - 1) // batch_size
    t0 = time.time()

    def _forward_slice(batch_idx_tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Vision + (optional) lang → slice forward → (slice_out [B, T, H], kpm)."""
        vis = vision_tokens[batch_idx_tensor].to(device)
        B = vis.size(0)
        if use_language:
            tis = task_indices[batch_idx_tensor]
            lang_embeds, lang_mask = _gather_batch_lang(tis, lang_cache, fallback_task)
            combined = torch.cat([lang_embeds, vis], dim=1)
            kpm = torch.zeros(B, T_l + T_v, dtype=torch.bool, device=device)
            kpm[:, :T_l] = (lang_mask == 0)
        else:
            combined = vis
            kpm = None
        out = gemma(combined)
        return out, kpm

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
            slice_out, kpm = _forward_slice(batch_idx)

            if loss_kind == "fast_tokens":
                loss = head.training_loss(
                    slice_out=slice_out, key_padding_mask=kpm,
                    target_ids=target_ids[batch_idx],
                    target_mask=target_mask[batch_idx],
                )
            else:
                loss = head.training_loss(
                    slice_out=slice_out, key_padding_mask=kpm,
                    target=targets_flat[batch_idx],
                )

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
            epoch_loss += loss.item() * B
        epoch_loss /= len(tr_idx)
        epoch_grad_norm = (epoch_grad_sq / max(n_batches, 1)) ** 0.5

        # ---- Validation: universal sampled-action MSE ----
        gemma.eval()
        head.eval()
        with torch.no_grad():
            all_preds_flat = []
            for bi in range(0, len(va_idx), batch_size):
                vb = va_idx[bi:bi + batch_size]
                slice_out, kpm = _forward_slice(vb)
                B = vb.shape[0]
                if loss_kind == "fast_tokens":
                    sampled_ids = head.sample(slice_out=slice_out, key_padding_mask=kpm)
                    actions_pred = fast_tokenizer.decode(sampled_ids, H_act, action_dim)
                    preds_flat = torch.from_numpy(actions_pred).to(device).float().reshape(B, -1)
                elif loss_kind == "mse":
                    actions_pred = head.sample(slice_out=slice_out, key_padding_mask=kpm)
                    preds_flat = actions_pred.reshape(B, -1)
                else:
                    actions_pred = head.sample(
                        slice_out=slice_out, key_padding_mask=kpm,
                        num_steps=sample_steps,
                    )
                    preds_flat = actions_pred.reshape(B, -1)
                all_preds_flat.append(preds_flat)
            val_preds = torch.cat(all_preds_flat, dim=0)
            val_resid = (val_preds - targets_flat[va_idx]) ** 2
            val_mse = val_resid.mean().item()
            per_dim_val = val_resid.mean(dim=0).cpu().tolist()

        train_loss_curve.append(epoch_loss)
        val_mse_curve.append(val_mse)
        per_dim_val_curve.append(per_dim_val)
        grad_norm_curve.append(epoch_grad_norm)
        epoch_time_curve.append(time.time() - t_ep)

        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_epoch = epoch
            best_state = {
                "slice." + k: v.detach().cpu().clone()
                for k, v in gemma.named_parameters() if v.requires_grad
            }
            best_state.update({
                "head." + k: v.detach().cpu().clone()
                for k, v in head.named_parameters()
            })

        if epoch % log_every == 0 or epoch == epochs - 1:
            elapsed = time.time() - t0
            print(f"[pareto] epoch {epoch:4d}/{epochs} "
                  f"train_loss={epoch_loss:.4f} val_mse={val_mse:.4f} "
                  f"best={best_val_mse:.4f}@{best_epoch} "
                  f"grad_norm={epoch_grad_norm:.3f} "
                  f"elapsed={elapsed:.0f}s")

    # ---- Save ----
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    ckpt_path = out.with_name(out.stem + "_checkpoint.pt")
    config = {
        "slice": [slice_start, slice_end],
        "use_lora": use_lora,
        "lora_rank": lora_rank if use_lora else 0,
        "lora_alpha": lora_alpha if use_lora else 0.0,
        "use_language": use_language,
        "pool_kind": pool_kind,
        "loss_kind": loss_kind,
        "head_hidden": head_hidden,
        "num_queries": num_queries,
        "action_horizon": H_act,
        "action_dim": action_dim,
        "max_lang_length": T_l,
        "hidden_dim": hidden_dim,
        "task_suite": task_suite_name,
        "sample_steps": sample_steps,
    }
    torch.save({
        "trainable_state_dict": best_state,
        "config": config,
        "best_val_mse": best_val_mse,
        "best_epoch": best_epoch,
    }, ckpt_path)
    print(f"[pareto] best checkpoint: {ckpt_path}")

    mse_improvement = (baseline_mse - best_val_mse) / baseline_mse
    result = {
        "strategy_tag": (
            f"L{slice_start:02d}_{slice_end:02d}"
            f"_{'LoRA' if use_lora else 'frozen'}"
            f"_{'lang' if use_language else 'noLang'}"
            f"_{pool_kind}_{loss_kind}"
        ),
        "config": config,
        "best_val_mse": best_val_mse,
        "best_epoch": best_epoch,
        "baseline_mse": baseline_mse,
        "mse_improvement_vs_baseline": mse_improvement,
        "train_loss_curve": train_loss_curve,
        "val_mse_curve": val_mse_curve,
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
        },
        "task_instructions": task_instructions,
    }
    out.write_text(json.dumps(result, indent=2))
    print(f"[pareto] metrics: {out}")
    print(f"[pareto] strategy {result['strategy_tag']} "
          f"best val_mse={best_val_mse:.4f} @ epoch {best_epoch}; "
          f"improvement {mse_improvement * 100:.2f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--slice-start", type=int, required=True)
    ap.add_argument("--slice-end", type=int, required=True)
    ap.add_argument("--task-suite", default="libero_spatial")
    ap.add_argument("--use-lora", action="store_true")
    ap.add_argument("--no-use-lora", dest="use_lora", action="store_false")
    ap.set_defaults(use_lora=True)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--lora-alpha", type=float, default=32.0)
    ap.add_argument("--use-language", action="store_true")
    ap.add_argument("--no-use-language", dest="use_language", action="store_false")
    ap.set_defaults(use_language=True)
    ap.add_argument("--pool-kind", choices=["mean", "attention"], default="attention")
    ap.add_argument("--loss-kind",
                    choices=["mse", "flow_matching", "diffusion", "fast_tokens"],
                    default="mse")
    ap.add_argument("--head-hidden", type=int, default=1024)
    ap.add_argument("--num-queries", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sample-steps", type=int, default=10)
    args = ap.parse_args()
    train_pareto(
        cache_dir=args.cache_dir, out_path=args.out, model_dir=args.model_dir,
        slice_start=args.slice_start, slice_end=args.slice_end,
        task_suite_name=args.task_suite,
        use_lora=args.use_lora, lora_rank=args.lora_rank, lora_alpha=args.lora_alpha,
        use_language=args.use_language,
        pool_kind=args.pool_kind, loss_kind=args.loss_kind,
        head_hidden=args.head_hidden, num_queries=args.num_queries,
        batch_size=args.batch_size, epochs=args.epochs,
        lr=args.lr, weight_decay=args.weight_decay, seed=args.seed,
        sample_steps=args.sample_steps,
    )


if __name__ == "__main__":
    main()
