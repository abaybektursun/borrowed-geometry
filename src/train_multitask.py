"""Multi-task training: 4 tasks share one frozen Gemma backbone + interface.

Tests whether pretrained geometry is a shared computational library
(one interface suffices for diverse tasks) or task-decomposable subspaces
(each task independently carves its own slice).

Tasks: copy, assoc_recall, ca_rule90, addition
Shared: input_enc, stats_matcher, backbone, adapter, NTM, decoder
Per-task: task_id embedding (4 x 32-dim)

CLI: python -m src.train_multitask --config configs/MT_A5_s42.yaml [--dry-run] [--device cuda]
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from .adapter import FiLMAdapter
from .backbone import GemmaSlice, InputStatsMatcher, LSTMBackbone
from .model import Model
from .task import (
    AssociativeRecallTask,
    BinaryAdditionTask,
    CellularAutomatonTask,
    CopyTask,
    TaskBatch,
)
from .train import lr_at

MAX_INPUT_DIM = 11   # max(10, 11, 10, 4)
MAX_OUTPUT_DIM = 8   # max(8, 8, 8, 1)
TASK_EMB_DIM = 32
UNIFIED_INPUT_DIM = MAX_INPUT_DIM + TASK_EMB_DIM  # 43

TASK_SPECS = [
    {
        "name": "copy",
        "task": CopyTask(),
        "input_dim": 10,
        "output_dim": 8,
        "output_mask": None,
        "train_length_min": 1,
        "train_length_max": 20,
        "eval_lengths": [10, 20, 30, 40, 60, 80, 100, 120],
    },
    {
        "name": "assoc_recall",
        "task": AssociativeRecallTask(),
        "input_dim": 11,
        "output_dim": 8,
        "output_mask": None,
        "train_length_min": 2,
        "train_length_max": 8,
        "eval_lengths": [4, 8, 12, 16, 20, 30],
    },
    {
        "name": "ca_rule90",
        "task": CellularAutomatonTask(rule=90, steps=1),
        "input_dim": 10,
        "output_dim": 8,
        "output_mask": None,
        "train_length_min": 3,
        "train_length_max": 20,
        "eval_lengths": [10, 20, 30, 40, 60],
    },
    {
        "name": "addition",
        "task": BinaryAdditionTask(),
        "input_dim": 4,
        "output_dim": 1,
        "output_mask": torch.tensor([1.0, 0, 0, 0, 0, 0, 0, 0]),
        "train_length_min": 1,
        "train_length_max": 20,
        "eval_lengths": [10, 20, 30, 40, 60, 120],
    },
]


def build_multitask_model(cfg: dict) -> Model:
    """Construct model with unified multi-task I/O dimensions."""
    bb_cfg = cfg["backbone"]
    bb_type = bb_cfg["type"]
    if bb_type == "gemma":
        backbone = GemmaSlice(
            start=bb_cfg["start"],
            end=bb_cfg["end"],
            model_dir=bb_cfg["model_dir"],
        )
        hidden_dim = backbone.hidden_dim
    elif bb_type == "lstm":
        hidden_dim = bb_cfg["hidden_dim"]
        backbone = LSTMBackbone(hidden_dim=hidden_dim)
    else:
        raise NotImplementedError(f"multi-task backbone {bb_type!r}")

    stats_matcher = None
    if cfg["stats_matcher"]["use"]:
        stats = torch.load(cfg["stats_matcher"]["path"], weights_only=False)
        stats_matcher = InputStatsMatcher(stats["mean_ref"], stats["std_ref"])

    adapter = None
    if cfg["adapter"]["use"]:
        adapter = FiLMAdapter(
            dim=hidden_dim,
            bottleneck=cfg["adapter"]["bottleneck"],
            cond_dim=cfg["adapter"]["cond_dim"],
        )

    ntm_cfg = cfg.get("ntm", {})
    decoder_cfg = cfg.get("decoder", {})

    return Model(
        backbone=backbone,
        hidden_dim=hidden_dim,
        ntm_N=ntm_cfg.get("N", 128),
        ntm_M=ntm_cfg.get("M", 20),
        task_input_dim=UNIFIED_INPUT_DIM,
        task_output_dim=MAX_OUTPUT_DIM,
        stats_matcher=stats_matcher,
        adapter=adapter,
        decoder_hidden_dim=decoder_cfg.get("hidden_dim", 0),
    )


def pad_batch(batch: TaskBatch, spec: dict, task_emb_vec: torch.Tensor) -> TaskBatch:
    """Pad I/O to unified dims and concat task embedding."""
    B, T, in_dim = batch.inputs.shape
    device = batch.inputs.device

    # Pad input to MAX_INPUT_DIM
    if in_dim < MAX_INPUT_DIM:
        inputs = F.pad(batch.inputs, (0, MAX_INPUT_DIM - in_dim))
    else:
        inputs = batch.inputs

    # Concat task embedding: [B, T, 32]
    emb = task_emb_vec.to(device).unsqueeze(0).unsqueeze(0).expand(B, T, -1)
    inputs = torch.cat([inputs, emb], dim=-1)  # [B, T, 43]

    # Pad output targets to MAX_OUTPUT_DIM
    out_dim = batch.targets.shape[-1]
    if out_dim < MAX_OUTPUT_DIM:
        targets = F.pad(batch.targets, (0, MAX_OUTPUT_DIM - out_dim))
    else:
        targets = batch.targets

    return TaskBatch(inputs=inputs, targets=targets, mask=batch.mask, length=batch.length)


def _to_device(batch: TaskBatch, device: str) -> TaskBatch:
    return TaskBatch(
        inputs=batch.inputs.to(device),
        targets=batch.targets.to(device),
        mask=batch.mask.to(device),
        length=batch.length,
    )


@torch.no_grad()
def evaluate_multitask(
    model: Model,
    task_emb: nn.Embedding,
    batch_size: int,
    samples_per_length: int,
    device: str,
    seed_base: int,
) -> dict[str, dict[int, float]]:
    """Per-task evaluation at each task's OOD lengths."""
    model.eval()
    results = {}
    for task_idx, spec in enumerate(TASK_SPECS):
        task = spec["task"]
        out_mask = spec["output_mask"]
        if out_mask is not None:
            out_mask = out_mask.to(device)
        task_results = {}
        emb_vec = task_emb.weight[task_idx].detach()

        for L in spec["eval_lengths"]:
            n_batches = max(1, samples_per_length // batch_size)
            errs = []
            for b in range(n_batches):
                batch = task.sample(
                    batch_size=batch_size, length=L,
                    seed=seed_base * 100003 + L * 1009 + b,
                )
                batch = pad_batch(batch, spec, emb_vec)
                batch = _to_device(batch, device)
                _, m = model(batch, output_mask=out_mask)
                errs.append(m["bit_err"])
            task_results[L] = sum(errs) / len(errs)
        results[spec["name"]] = task_results
    model.train()
    return results


def train(cfg: dict, dry_run: bool, device: str) -> None:
    seed = cfg["seed"]
    torch.manual_seed(seed)
    random.seed(seed)

    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    model = build_multitask_model(cfg).to(device)
    task_emb = nn.Embedding(len(TASK_SPECS), TASK_EMB_DIM).to(device)
    nn.init.normal_(task_emb.weight, std=0.02)

    n_model = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_emb = task_emb.weight.numel()
    print(f"[MT_A5/{seed}] model trainable: {n_model:,}  task_emb: {n_emb:,}  total: {n_model + n_emb:,}  device={device}")

    train_cfg = cfg["train"]
    total_steps = 50 if dry_run else train_cfg["total_steps"]
    eval_every = 25 if dry_run else train_cfg["eval_every"]
    log_every = 10 if dry_run else train_cfg["log_every"]
    eval_samples = 64 if dry_run else train_cfg["eval_samples_per_length"]
    eval_bs = 32 if dry_run else train_cfg["eval_batch_size"]
    batch_size = 4 if dry_run else train_cfg["batch_size"]

    all_params = list(model.parameters()) + [task_emb.weight]
    opt = torch.optim.AdamW(
        [p for p in all_params if p.requires_grad],
        lr=train_cfg["lr"],
        weight_decay=train_cfg["weight_decay"],
    )

    metrics: dict = {"config": cfg, "train": [], "eval": []}
    metrics_path = out_dir / "metrics.json"

    # Resume from checkpoint if available
    start_step = 0
    last_pt = out_dir / "last.pt"
    if not dry_run and last_pt.exists():
        ckpt = torch.load(last_pt, weights_only=False, map_location=device)
        for n, p in model.named_parameters():
            if p.requires_grad and n in ckpt["trainable"]:
                p.data.copy_(ckpt["trainable"][n].to(device))
        if "task_emb.weight" in ckpt["trainable"]:
            task_emb.weight.data.copy_(ckpt["trainable"]["task_emb.weight"].to(device))
        start_step = ckpt["step"] + 1
        # Load existing metrics
        if metrics_path.exists():
            with open(metrics_path) as f:
                metrics = json.load(f)
        print(f"[MT_A5/{seed}] resumed from step {ckpt['step']}")

    rng = random.Random(seed + start_step)
    t_start = time.time()

    lr_schedule = train_cfg.get("lr_schedule", "flat")
    lr_decay_start = int(train_cfg.get("lr_decay_start_step", 0))
    lr_min = float(train_cfg.get("lr_min", 0.0))

    for step in range(start_step, total_steps):
        lr = lr_at(
            step, train_cfg["lr"], train_cfg["warmup_steps"],
            total_steps=total_steps, decay_start=lr_decay_start,
            lr_min=lr_min, schedule=lr_schedule,
        )
        for g in opt.param_groups:
            g["lr"] = lr

        # Pick random task
        task_idx = rng.randint(0, len(TASK_SPECS) - 1)
        spec = TASK_SPECS[task_idx]
        task = spec["task"]

        Lmin = spec["train_length_min"]
        Lmax = 5 if dry_run else spec["train_length_max"]
        L = rng.randint(Lmin, Lmax)

        batch = task.sample(batch_size=batch_size, length=L, seed=seed * 1000003 + step)
        batch = pad_batch(batch, spec, task_emb.weight[task_idx])
        batch = _to_device(batch, device)

        out_mask = spec["output_mask"]
        if out_mask is not None:
            out_mask = out_mask.to(device)

        loss, m = model(batch, output_mask=out_mask)
        if not torch.isfinite(loss):
            print(f"WARNING: non-finite loss at step {step} (task={spec['name']}, L={L}), skipping")
            opt.zero_grad()
            continue

        opt.zero_grad()
        loss.backward()

        # Skip step if gradients are non-finite
        grad_ok = all(
            torch.isfinite(p.grad).all()
            for p in all_params if p.requires_grad and p.grad is not None
        )
        if not grad_ok:
            print(f"WARNING: non-finite grad at step {step} (task={spec['name']}, L={L}), skipping")
            opt.zero_grad()
            continue

        gnorm = torch.nn.utils.clip_grad_norm_(
            [p for p in all_params if p.requires_grad],
            train_cfg["grad_clip"],
        ).item()
        opt.step()

        if step % log_every == 0:
            dt = time.time() - t_start
            print(
                f"step {step:6d}  task={spec['name']:12s}  L={L:3d}  "
                f"loss={m['loss']:.4f}  bit_err={m['bit_err']:.4f}  "
                f"gnorm={gnorm:.2f}  lr={lr:.2e}  {dt:.1f}s"
            )
            metrics["train"].append({
                "step": step, "task": spec["name"], "length": L,
                "loss": m["loss"], "bit_err": m["bit_err"],
                "gnorm": gnorm, "lr": lr,
            })

        if step > 0 and (step % eval_every == 0 or step == total_steps - 1):
            eval_out = evaluate_multitask(
                model, task_emb,
                batch_size=eval_bs,
                samples_per_length=eval_samples,
                device=device, seed_base=seed,
            )
            # Print per-task results
            for tname, tresults in eval_out.items():
                summary = "  ".join(f"L{l}={e:.4f}" for l, e in tresults.items())
                print(f"  eval step {step} [{tname}]: {summary}")

            # Serialize: convert int keys to str for JSON
            eval_entry = {"step": step}
            for tname, tresults in eval_out.items():
                eval_entry[tname] = {str(l): e for l, e in tresults.items()}
            metrics["eval"].append(eval_entry)

            with open(metrics_path, "w") as f:
                json.dump(metrics, f, indent=2)

            # Periodic checkpoint
            if not dry_run:
                trainable = {
                    n: p.detach().cpu()
                    for n, p in model.named_parameters() if p.requires_grad
                }
                trainable["task_emb.weight"] = task_emb.weight.detach().cpu()
                torch.save({"trainable": trainable, "step": step}, out_dir / "last.pt")

    # Final save
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    if not dry_run:
        trainable = {
            n: p.detach().cpu()
            for n, p in model.named_parameters() if p.requires_grad
        }
        trainable["task_emb.weight"] = task_emb.weight.detach().cpu()
        ckpt_path = out_dir / "checkpoint.pt"
        torch.save({"trainable": trainable, "config": cfg, "step": total_steps}, ckpt_path)
        print(f"wrote {ckpt_path}")

    print(f"wrote {metrics_path}  ({len(metrics['train'])} train, {len(metrics['eval'])} eval)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    train(cfg, dry_run=args.dry_run, device=args.device)


if __name__ == "__main__":
    main()
