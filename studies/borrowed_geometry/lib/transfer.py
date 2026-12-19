"""Dead-simple frozen transfer model & fp32 cosine training/eval loop.

Architecture:
    input [B, T, in_dim]
      -> Linear(in_dim, H)               (trainable, fp32)
      -> [optional InputStatsMatcher]    (off by default; opt-in ablation only)
      -> Backbone                        (FrozenHFSlice or RoPETransformer)
      -> Linear(H, out_dim)              (trainable, fp32)

Supports:
  - Online length-OOD training (``finite_train_size=None``)
  - Fixed-length low-data sample-efficiency training (``finite_train_size=N``)
  - Ruoss-style randomized monotonic position IDs (``rand_pos_max > 0``) to
    give ``MT-RoPE`` zero RoPE phase-extrapolation disadvantage at OOD lengths.
"""
from __future__ import annotations

import hashlib
import math
import time
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .tasks import TaskBatch


def derive_seed(tag: str) -> int:
    """Domain-separated 63-bit deterministic seed (eliminates train/eval seed collisions)."""
    return int.from_bytes(hashlib.sha256(tag.encode()).digest()[:8], "little", signed=False) % (2**63 - 1)


def sample_pair_preserving_positions(
    batch_size: int,
    seq_len: int,
    max_pos: int,
    gen: torch.Generator,
    blocks: list[list[int]] | None = None,
) -> Tensor:
    """Sample monotonic [B, T] position_ids spanning [0, max_pos] while keeping
    each contiguous block's internal relative offsets fixed at +1 (Ruoss et al., ACL 2023).

    Pass task-specific ``blocks`` (e.g. ``task.position_blocks(length)``) so every
    (key, value) pair and query->readout tail stays consecutive (+1), while gaps between
    blocks are randomly stretched across ``[0, max_pos]``.
    """
    if max_pos < seq_len:
        raise ValueError(f"max_pos ({max_pos}) must be >= seq_len ({seq_len})")
    if blocks is None:
        # Default fallback: [0], [1,2], [3,4], ..., [T-1]
        blocks = [[0]]
        t = 1
        while t + 1 < seq_len:
            blocks.append([t, t + 1])
            t += 2
        if t < seq_len:
            blocks.append([t])
    else:
        flat = [tok for blk in blocks for tok in blk]
        if flat != list(range(seq_len)):
            raise ValueError(f"blocks must partition range({seq_len}), got {len(flat)} indices")

    slack = max_pos - seq_len
    n_gaps = len(blocks)  # gap before each block
    pos = torch.zeros(batch_size, seq_len, dtype=torch.long)
    for b in range(batch_size):
        # Sample n_gaps non-negative integers summing to <= slack via sorted cutpoints.
        cuts = torch.randint(0, slack + 1, (n_gaps,), generator=gen).sort().values
        extra = torch.empty(n_gaps, dtype=torch.long)
        extra[0] = cuts[0]
        if n_gaps > 1:
            extra[1:] = cuts[1:] - cuts[:-1]
        cur = 0
        for bi, blk in enumerate(blocks):
            cur += int(extra[bi].item())
            for tok in blk:
                pos[b, tok] = cur
                cur += 1
    return pos


class LinearTransferModel(nn.Module):
    """Minimal linear-interface wrapper around any sequence backbone."""

    def __init__(
        self,
        backbone: nn.Module,
        input_dim: int,
        output_dim: int,
        stats_matcher: nn.Module | None = None,
        init_seed: int | None = None,
    ):
        super().__init__()
        self.backbone = backbone
        self.hidden_dim = int(backbone.hidden_dim)
        self.stats_matcher = stats_matcher
        if init_seed is not None:
            torch.manual_seed(init_seed)
        self.input_enc = nn.Linear(input_dim, self.hidden_dim)
        self.decoder = nn.Linear(self.hidden_dim, output_dim)

    def trainable_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def frozen_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if not p.requires_grad)

    def forward(
        self,
        batch: TaskBatch,
        position_ids: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, float]]:
        x = batch.inputs.float()
        y = batch.targets.float()
        mask = batch.mask.float()

        h = self.input_enc(x)
        if self.stats_matcher is not None:
            h = self.stats_matcher(h)
        h = self.backbone(h, position_ids=position_ids).float()
        logits = self.decoder(h).float()

        loss_per_bit = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
        loss_per_pos = loss_per_bit.mean(dim=-1)
        denom = mask.sum().clamp_min(1.0)
        loss = (loss_per_pos * mask).sum() / denom

        with torch.no_grad():
            pred = (torch.sigmoid(logits) > 0.5).float()
            bit_err = ((pred != y).float().mean(dim=-1) * mask).sum() / denom

        return loss, {"loss": float(loss.item()), "bit_err": float(bit_err.item())}


@dataclass
class TrainConfig:
    seed: int = 42
    total_steps: int = 15000
    batch_size: int = 64
    lr: float = 3e-4
    min_lr_ratio: float = 0.05
    warmup_steps: int = 500
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    train_min_len: int = 2
    train_max_len: int = 8
    eval_lengths: tuple[int, ...] = (4, 8, 12, 20, 30, 60)
    eval_every: int = 1000
    eval_samples_per_length: int = 512
    eval_batch_size: int = 64
    log_every: int = 500
    rand_pos_max: int = 0          # >0 enables Ruoss pair-preserving random position IDs during train
    finite_train_size: int | None = None  # if set, sample a fixed pool of N sequences (low-data mode)


@torch.no_grad()
def evaluate_lengths(
    model: LinearTransferModel,
    task: Any,
    lengths: tuple[int, ...] | list[int],
    batch_size: int,
    samples_per_length: int,
    device: torch.device | str,
    eval_tag: str = "heldout_v1",
) -> dict[str, float]:
    """Deterministic per-length bit-error evaluation across domain-separated held-out seeds."""
    was_training = model.training
    model.eval()
    out: dict[str, float] = {}
    try:
        for length in lengths:
            n_batches = max(1, math.ceil(samples_per_length / batch_size))
            total_err = 0.0
            total_n = 0
            for bi in range(n_batches):
                cur_bs = min(batch_size, samples_per_length - bi * batch_size)
                if cur_bs <= 0:
                    break
                batch = task.sample(
                    batch_size=cur_bs,
                    length=length,
                    seed=derive_seed(f"eval::{eval_tag}::{length}::{bi}"),
                )
                batch = TaskBatch(
                    inputs=batch.inputs.to(device),
                    targets=batch.targets.to(device),
                    mask=batch.mask.to(device),
                    length=batch.length,
                )
                loss, m = model(batch)
                if not torch.isfinite(loss):
                    raise RuntimeError(
                        f"Non-finite eval loss at length={length}, batch={bi}: {loss.item()}"
                    )
                total_err += m["bit_err"] * cur_bs
                total_n += cur_bs
            out[str(length)] = total_err / max(total_n, 1)
    finally:
        if was_training:
            model.train()
    return out


def _cosine_lr(step: int, cfg: TrainConfig) -> float:
    if cfg.warmup_steps > 0 and step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    progress = (step - cfg.warmup_steps) / max(1, cfg.total_steps - cfg.warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return cfg.lr * (cfg.min_lr_ratio + (1.0 - cfg.min_lr_ratio) * cosine)


def train_transfer(
    model: LinearTransferModel,
    task: Any,
    cfg: TrainConfig,
    device: torch.device | str,
    verbose: bool = True,
) -> dict[str, Any]:
    """Train with AdamW + cosine LR in fp32; fail loud on NaN/Inf.

    Note: callers should pass ``init_seed=cfg.seed`` when constructing
    ``LinearTransferModel`` for deterministic linear-interface initialization.
    """
    model = model.to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise RuntimeError("LinearTransferModel has zero trainable parameters")

    opt = torch.optim.AdamW(trainable, lr=cfg.lr, weight_decay=cfg.weight_decay)
    len_gen = torch.Generator(device="cpu").manual_seed(derive_seed(f"len::{cfg.seed}"))
    pos_gen = torch.Generator(device="cpu").manual_seed(derive_seed(f"pos::{cfg.seed}"))

    # Optional fixed finite training pool (for zero-OOD low-data sample-efficiency sweeps).
    finite_pool: TaskBatch | None = None
    pool_gen = torch.Generator(device="cpu").manual_seed(derive_seed(f"pool::{cfg.seed}"))
    if cfg.finite_train_size is not None:
        if cfg.train_min_len != cfg.train_max_len:
            raise ValueError("finite_train_size mode requires train_min_len == train_max_len")
        finite_pool = task.sample(
            batch_size=cfg.finite_train_size,
            length=cfg.train_min_len,
            seed=derive_seed(f"finite_pool::{cfg.seed}::{cfg.train_min_len}::{cfg.finite_train_size}"),
        )

    train_log: list[dict[str, float]] = []
    eval_log: list[dict[str, Any]] = []
    best_by_len: dict[str, dict[str, float]] = {}
    t0 = time.time()

    model.train()
    for step in range(cfg.total_steps):
        cur_lr = _cosine_lr(step, cfg)
        for group in opt.param_groups:
            group["lr"] = cur_lr

        if finite_pool is not None:
            idx = torch.randint(0, cfg.finite_train_size, (cfg.batch_size,), generator=pool_gen)
            batch = TaskBatch(
                inputs=finite_pool.inputs[idx].to(device),
                targets=finite_pool.targets[idx].to(device),
                mask=finite_pool.mask[idx].to(device),
                length=finite_pool.length,
            )
        else:
            length = int(
                torch.randint(cfg.train_min_len, cfg.train_max_len + 1, (1,), generator=len_gen).item()
            )
            batch = task.sample(
                batch_size=cfg.batch_size,
                length=length,
                seed=derive_seed(f"train::{cfg.seed}::{step}"),
            )
            batch = TaskBatch(
                inputs=batch.inputs.to(device),
                targets=batch.targets.to(device),
                mask=batch.mask.to(device),
                length=batch.length,
            )

        pos_ids: Tensor | None = None
        if cfg.rand_pos_max > 0:
            blocks = task.position_blocks(batch.length) if hasattr(task, "position_blocks") else None
            pos_ids = sample_pair_preserving_positions(
                batch_size=batch.inputs.shape[0],
                seq_len=batch.inputs.shape[1],
                max_pos=cfg.rand_pos_max,
                gen=pos_gen,
                blocks=blocks,
            ).to(device)

        opt.zero_grad(set_to_none=True)
        loss, metrics = model(batch, position_ids=pos_ids)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at step {step}: {loss.item()}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, cfg.grad_clip)
        opt.step()

        if (step + 1) % cfg.log_every == 0 or step == 0:
            train_log.append(
                {
                    "step": step + 1,
                    "loss": metrics["loss"],
                    "bit_err": metrics["bit_err"],
                    "lr": cur_lr,
                    "elapsed_s": round(time.time() - t0, 2),
                }
            )

        if (step + 1) % cfg.eval_every == 0 or step == cfg.total_steps - 1:
            errs = evaluate_lengths(
                model=model,
                task=task,
                lengths=cfg.eval_lengths,
                batch_size=cfg.eval_batch_size,
                samples_per_length=cfg.eval_samples_per_length,
                device=device,
            )
            eval_log.append(
                {"step": step + 1, "per_length_err": errs, "elapsed_s": round(time.time() - t0, 2)}
            )
            for k, v in errs.items():
                if k not in best_by_len or v < best_by_len[k]["bit_err"]:
                    best_by_len[k] = {"bit_err": v, "step": step + 1}
            if verbose:
                err_str = " ".join(f"L{k}={v:.4f}" for k, v in errs.items())
                print(
                    f"[step {step+1:5d}/{cfg.total_steps}] lr={cur_lr:.2e} "
                    f"loss={metrics['loss']:.4f} | {err_str}",
                    flush=True,
                )

    bayes_floors = {str(L): task.bayes_bit_error_floor(L) for L in cfg.eval_lengths}
    return {
        "config": asdict(cfg),
        "trainable_params": model.trainable_param_count(),
        "frozen_params": model.frozen_param_count(),
        "bayes_bit_error_floor": bayes_floors,
        "final_eval": eval_log[-1]["per_length_err"] if eval_log else {},
        "best_eval": best_by_len,
        "train_log": train_log,
        "eval_log": eval_log,
        "total_wall_s": round(time.time() - t0, 2),
    }
