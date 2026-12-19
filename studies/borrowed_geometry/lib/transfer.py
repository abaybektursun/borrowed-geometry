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

import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .tasks import TaskBatch, derive_seed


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
    # Sample n_gaps sorted cutpoints in [0, slack] per batch item; cuts[b, bi] equals
    # the cumulative extra gap before block bi (telescoping sum of inter-block gaps).
    cuts = torch.randint(0, slack + 1, (batch_size, n_gaps), generator=gen).sort(dim=-1).values
    block_lens = torch.tensor([len(blk) for blk in blocks], dtype=torch.long)
    block_ids = torch.repeat_interleave(torch.arange(n_gaps, dtype=torch.long), block_lens)
    return cuts[:, block_ids] + torch.arange(seq_len, dtype=torch.long).unsqueeze(0)


def _mezzadri_orthonormal(rows: int, cols: int, seed: int) -> Tensor:
    """Sample a deterministic ``[rows, cols]`` (``rows >= cols``) fp32 matrix with
    Haar-uniform orthonormal columns (``Q.T @ Q == I``) via Mezzadri-corrected QR in fp64.
    """
    if rows < cols or cols < 1:
        raise ValueError(f"Expected rows >= cols >= 1, got ({rows}, {cols})")
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    g = torch.randn((rows, cols), generator=gen, dtype=torch.float64)
    q, r = torch.linalg.qr(g, mode="reduced")
    diag_r = torch.diagonal(r)
    sign = torch.where(diag_r >= 0.0, torch.ones_like(diag_r), -torch.ones_like(diag_r))
    q = q * sign.unsqueeze(0)
    return q.to(dtype=torch.float32).contiguous()


class LinearTransferModel(nn.Module):
    """Minimal linear-interface wrapper around any sequence backbone.

    When ``proj_dim`` is provided (``0 < proj_dim < H``), sandwiches the backbone
    between two frozen deterministic Mezzadri-QR orthonormal projections
    (``proj_in: [proj_dim, H]`` and ``proj_out: [H, proj_dim]``) so trainable
    adapter capacity is matched across backbones of different hidden sizes ``H``.
    """

    def __init__(
        self,
        backbone: nn.Module,
        input_dim: int,
        output_dim: int,
        stats_matcher: nn.Module | None = None,
        init_seed: int | None = None,
        loss_kind: str = "bce",
        proj_dim: int | None = None,
        proj_seed: int = 12345,
    ):
        super().__init__()
        if loss_kind not in ("bce", "mse"):
            raise ValueError(f"Unknown loss_kind: {loss_kind!r}; expected 'bce' or 'mse'")
        self.backbone = backbone
        self.hidden_dim = int(backbone.hidden_dim)
        self.stats_matcher = stats_matcher
        self.loss_kind = loss_kind
        self.proj_dim = int(proj_dim) if proj_dim is not None else None
        self.proj_seed = int(proj_seed)

        if self.proj_dim is not None:
            if not (0 < self.proj_dim < self.hidden_dim):
                raise ValueError(
                    f"Expected 0 < proj_dim < hidden_dim ({self.hidden_dim}), got proj_dim={self.proj_dim}"
                )
            q_in = _mezzadri_orthonormal(
                self.hidden_dim,
                self.proj_dim,
                derive_seed(f"proj_in::{self.proj_seed}::{self.proj_dim}::{self.hidden_dim}"),
            )
            q_out = _mezzadri_orthonormal(
                self.hidden_dim,
                self.proj_dim,
                derive_seed(f"proj_out::{self.proj_seed}::{self.proj_dim}::{self.hidden_dim}"),
            )
            self.register_buffer("proj_in", q_in.T.contiguous())
            self.register_buffer("proj_out", q_out.contiguous())
            adapter_dim = self.proj_dim
        else:
            self.register_buffer("proj_in", None)
            self.register_buffer("proj_out", None)
            adapter_dim = self.hidden_dim

        if init_seed is not None:
            torch.manual_seed(init_seed)
        self.input_enc = nn.Linear(input_dim, adapter_dim)
        self.decoder = nn.Linear(adapter_dim, output_dim)

    def trainable_state_dict(self) -> dict[str, Tensor]:
        return {k: v.detach().cpu() for k, v in self.named_parameters() if v.requires_grad}

    def load_trainable_state_dict(self, state_dict: dict[str, Tensor]) -> None:
        expected = {k for k, v in self.named_parameters() if v.requires_grad}
        missing, unexpected = self.load_state_dict(state_dict, strict=False)
        if unexpected:
            raise RuntimeError(f"Unexpected keys in trainable_state_dict: {unexpected}")
        missing_trainable = sorted(expected & set(missing))
        if missing_trainable:
            raise RuntimeError(f"Missing trainable keys in trainable_state_dict: {missing_trainable}")

    def trainable_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def frozen_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if not p.requires_grad)

    def forward(
        self,
        batch: TaskBatch,
        position_ids: Tensor | None = None,
        return_per_pos: bool = False,
    ) -> tuple[Tensor, dict[str, Any]]:
        x = batch.inputs.float()
        y = batch.targets.float()
        mask = batch.mask.float()

        h = self.input_enc(x).float()
        if self.proj_in is not None:
            h = h @ self.proj_in.float()
        if self.stats_matcher is not None:
            h = self.stats_matcher(h)
        h = self.backbone(h, position_ids=position_ids).float()
        if self.proj_out is not None:
            h = h @ self.proj_out.float()
        preds = self.decoder(h).float()

        if self.loss_kind == "bce":
            loss_per_bit = F.binary_cross_entropy_with_logits(preds, y, reduction="none")
            loss_per_pos = loss_per_bit.mean(dim=-1)
            denom = mask.sum().clamp_min(1.0)
            loss = (loss_per_pos * mask).sum() / denom

            with torch.no_grad():
                pred_bits = (torch.sigmoid(preds) > 0.5).float()
                bit_err = ((pred_bits != y).float().mean(dim=-1) * mask).sum() / denom

            return loss, {"loss": float(loss.item()), "bit_err": float(bit_err.item())}

        # loss_kind == "mse" (fp32 masked MSE + second-half context metric)
        mse_per_pos = F.mse_loss(preds, y, reduction="none").mean(dim=-1)  # [B, T]
        mask_bool = mask > 0
        mask_f = mask_bool.float()
        denom = mask_f.sum().clamp_min(1.0)
        loss = (mse_per_pos * mask_f).sum() / denom

        with torch.no_grad():
            counts = mask_bool.sum(dim=-1)
            if counts.numel() > 0 and (counts == counts[0]).all() and int(counts[0].item()) > 0:
                n_masked = int(counts[0].item())
                masked_mse = mse_per_pos[mask_bool].view(x.shape[0], n_masked)
                per_pos_mse = masked_mse.mean(dim=0)  # [n_masked]
                mse_second_half = float(per_pos_mse[n_masked // 2 :].mean().item())
            else:
                sh_vals = []
                for b in range(x.shape[0]):
                    row = mse_per_pos[b][mask_bool[b]]
                    if row.numel() > 0:
                        sh_vals.append(row[row.numel() // 2 :].mean())
                mse_second_half = float(torch.stack(sh_vals).mean().item()) if sh_vals else 0.0
                per_pos_mse = mse_per_pos.mean(dim=0)

        metrics: dict[str, Any] = {
            "loss": float(loss.item()),
            "mse": float(loss.item()),
            "mse_second_half": mse_second_half,
        }
        if return_per_pos:
            metrics["mse_by_pos"] = per_pos_mse
        return loss, metrics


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
    loss_kind: str = "bce"
    save_checkpoint_path: str | None = None


@torch.no_grad()
def evaluate_lengths(
    model: LinearTransferModel,
    task: Any,
    lengths: tuple[int, ...] | list[int],
    batch_size: int,
    samples_per_length: int,
    device: torch.device | str,
    eval_tag: str = "heldout_v1",
    return_details: bool = False,
) -> dict[str, float] | tuple[dict[str, float], dict[str, dict[str, Any]]]:
    """Deterministic per-length evaluation across domain-separated held-out seeds.

    - For ``loss_kind == "bce"``: returns ``dict[str, float]`` of per-length bit error.
      If ``task`` is a ``JointMultiHopTask`` (has ``hop2_prob``), evaluates both
      ``force_hop=1`` (``"1hop_L{k}"``) and ``force_hop=2`` (``"2hop_L{k}"``).
    - For ``loss_kind == "mse"``: returns ``dict[str, float]`` of ``mse_second_half``
      (and when ``return_details=True``, also returns per-length ``mse_all``,
      ``mse_second_half``, and ``mse_by_pos``).
    """
    was_training = model.training
    model.eval()
    out: dict[str, float] = {}
    details: dict[str, dict[str, Any]] = {}
    is_joint_multihop = hasattr(task, "hop2_prob")
    is_mse = model.loss_kind == "mse"

    def _eval_one(length: int, key: str, force_hop: int | None = None) -> None:
        n_batches = max(1, math.ceil(samples_per_length / batch_size))
        total_primary = 0.0
        total_all = 0.0
        per_pos_sum: Tensor | None = None
        total_n = 0

        for bi in range(n_batches):
            cur_bs = min(batch_size, samples_per_length - bi * batch_size)
            if cur_bs <= 0:
                break
            seed = derive_seed(f"eval::{eval_tag}::{length}::{bi}")
            if force_hop is not None:
                batch = task.sample(batch_size=cur_bs, length=length, seed=seed, force_hop=force_hop)
            else:
                batch = task.sample(batch_size=cur_bs, length=length, seed=seed)
            batch = TaskBatch(
                inputs=batch.inputs.to(device),
                targets=batch.targets.to(device),
                mask=batch.mask.to(device),
                length=batch.length,
            )
            loss, m = model(batch, return_per_pos=(is_mse and return_details))
            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite eval loss at length={length} ({key}), batch={bi}: {loss.item()}"
                )
            if is_mse:
                total_primary += m["mse_second_half"] * cur_bs
                total_all += m["mse"] * cur_bs
                if return_details:
                    pos_vec = m["mse_by_pos"].detach().cpu().double() * cur_bs
                    per_pos_sum = pos_vec if per_pos_sum is None else per_pos_sum + pos_vec
            else:
                total_primary += m["bit_err"] * cur_bs
            total_n += cur_bs

        denom = max(total_n, 1)
        out[key] = total_primary / denom
        if is_mse and return_details:
            details[key] = {
                "mse_all": total_all / denom,
                "mse_second_half": total_primary / denom,
                "mse_by_pos": (per_pos_sum / denom).tolist() if per_pos_sum is not None else [],
            }

    try:
        for length in lengths:
            if is_joint_multihop:
                _eval_one(length, f"1hop_L{length}", force_hop=1)
                _eval_one(length, f"2hop_L{length}", force_hop=2)
            else:
                _eval_one(length, str(length), force_hop=None)
    finally:
        if was_training:
            model.train()

    if return_details:
        return out, details
    return out


def _cosine_lr(step: int, cfg: TrainConfig) -> float:
    if cfg.warmup_steps > 0 and step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    progress = (step - cfg.warmup_steps) / max(1, cfg.total_steps - cfg.warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return cfg.lr * (cfg.min_lr_ratio + (1.0 - cfg.min_lr_ratio) * cosine)


def _save_trainable_checkpoint(
    path: str | Path,
    model: LinearTransferModel,
    cfg: TrainConfig,
    final_eval: dict[str, float],
) -> None:
    ckpt_path = Path(path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    trainable_state = model.trainable_state_dict()
    stats_matcher_buffers = (
        {k: v.detach().cpu() for k, v in model.stats_matcher.named_buffers()}
        if model.stats_matcher is not None
        else {}
    )
    payload = {
        "trainable_state_dict": trainable_state,
        "stats_matcher_buffers": stats_matcher_buffers,
        "proj_dim": model.proj_dim,
        "proj_seed": model.proj_seed,
        "config": asdict(cfg),
        "final_eval": final_eval,
    }
    tmp_path = ckpt_path.with_suffix(ckpt_path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, ckpt_path)


def train_transfer(
    model: LinearTransferModel,
    task: Any,
    cfg: TrainConfig,
    device: torch.device | str,
    verbose: bool = True,
    eval_task: Any | None = None,
) -> dict[str, Any]:
    """Train with AdamW + cosine LR in fp32; fail loud on NaN/Inf.

    Note: callers should pass ``init_seed=cfg.seed`` when constructing
    ``LinearTransferModel`` for deterministic linear-interface initialization.
    """
    if model.loss_kind != cfg.loss_kind:
        raise ValueError(
            f"Mismatched loss_kind between model ({model.loss_kind!r}) and TrainConfig ({cfg.loss_kind!r})"
        )
    eval_src = eval_task if eval_task is not None else task
    is_mse = cfg.loss_kind == "mse"
    primary_key = "mse_second_half" if is_mse else "bit_err"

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
    final_eval_details: dict[str, dict[str, Any]] = {}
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
            if is_mse:
                train_log.append(
                    {
                        "step": step + 1,
                        "loss": metrics["loss"],
                        "mse": metrics["mse"],
                        "mse_second_half": metrics["mse_second_half"],
                        "lr": cur_lr,
                        "elapsed_s": round(time.time() - t0, 2),
                    }
                )
            else:
                train_log.append(
                    {
                        "step": step + 1,
                        "loss": metrics["loss"],
                        "bit_err": metrics["bit_err"],
                        "lr": cur_lr,
                        "elapsed_s": round(time.time() - t0, 2),
                    }
                )

        is_final = step == cfg.total_steps - 1
        if (step + 1) % cfg.eval_every == 0 or is_final:
            want_details = is_mse and is_final
            eval_res = evaluate_lengths(
                model=model,
                task=eval_src,
                lengths=cfg.eval_lengths,
                batch_size=cfg.eval_batch_size,
                samples_per_length=cfg.eval_samples_per_length,
                device=device,
                return_details=want_details,
            )
            if want_details:
                errs, final_eval_details = eval_res  # type: ignore[misc]
            else:
                errs = eval_res  # type: ignore[assignment]
            eval_log.append(
                {"step": step + 1, "per_length_err": errs, "elapsed_s": round(time.time() - t0, 2)}
            )
            for k, v in errs.items():
                if k not in best_by_len or v < best_by_len[k][primary_key]:
                    best_by_len[k] = {primary_key: v, "step": step + 1}
            if verbose:
                err_str = " ".join(
                    f"L{k}={v:.4f}" if k.isdigit() else f"{k}={v:.4f}" for k, v in errs.items()
                )
                print(
                    f"[step {step+1:5d}/{cfg.total_steps}] lr={cur_lr:.2e} "
                    f"loss={metrics['loss']:.4f} | {err_str}",
                    flush=True,
                )

    final_eval = eval_log[-1]["per_length_err"] if eval_log else {}
    if cfg.save_checkpoint_path is not None:
        _save_trainable_checkpoint(cfg.save_checkpoint_path, model, cfg, final_eval)

    bayes_floors = (
        {str(L): eval_src.bayes_bit_error_floor(L) for L in cfg.eval_lengths}
        if hasattr(eval_src, "bayes_bit_error_floor")
        else {}
    )
    result: dict[str, Any] = {
        "config": asdict(cfg),
        "trainable_params": model.trainable_param_count(),
        "frozen_params": model.frozen_param_count(),
        "bayes_bit_error_floor": bayes_floors,
        "final_eval": final_eval,
        "best_eval": best_by_len,
        "train_log": train_log,
        "eval_log": eval_log,
        "total_wall_s": round(time.time() - t0, 2),
    }
    if final_eval_details:
        result["eval_details"] = final_eval_details
    return result
