"""Training entry point.

CLI: python -m src.train --config configs/A0.yaml [--dry-run] [--device cpu|cuda]

Writes {out_dir}/metrics.json and {out_dir}/checkpoint.pt.
Logs train loss every `log_every`, runs per-length eval every `eval_every`.
"""
import argparse
import json
import math
import random
import time
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn as nn
import yaml
from torch import Tensor

from .adapter import FiLMAdapter
from .backbone import (
    ESNBackbone,
    GemmaSlice,
    IdentityBackbone,
    InputStatsMatcher,
    LSTMBackbone,
    MixedLayerBackbone,
    MultiTapGemmaSlice,
    RandomSlice,
)
from .model import Model
from .task import (
    AssociativeRecallTask,
    BinaryAdditionTask,
    CellularAutomatonTask,
    CopyTask,
    DyckCompletionTask,
    GameOfLifeTask,
    LorenzTask,
    MackeyGlassTask,
    NARMA10Task,
    RepeatCopyTask,
    SokobanBCTask,
)

TASKS: dict[str, type] = {
    "copy": CopyTask,
    "repeat_copy": RepeatCopyTask,
    "assoc_recall": AssociativeRecallTask,
    "ca_rule90": CellularAutomatonTask,
}


def build_task(cfg: dict):
    task_cfg = cfg.get("task", {})
    name = task_cfg.get("name", "copy")
    if name.startswith("ca_rule"):
        rule = task_cfg.get("rule", 90)
        steps = task_cfg.get("steps", 1)
        return CellularAutomatonTask(rule=rule, steps=steps)
    if name == "addition":
        return BinaryAdditionTask()
    if name == "game_of_life":
        density = task_cfg.get("density", 0.5)
        steps = task_cfg.get("steps", 1)
        encoding = task_cfg.get("encoding", "raster")
        return GameOfLifeTask(density=density, steps=steps, encoding=encoding)
    if name == "dyck":
        k = task_cfg.get("k", 2)
        p_close = task_cfg.get("p_close", 0.3)
        return DyckCompletionTask(k=k, p_close=p_close)
    if name == "narma10":
        return NARMA10Task()
    if name == "mackey_glass":
        tau = task_cfg.get("tau", 17)
        return MackeyGlassTask(tau=tau)
    if name == "lorenz":
        return LorenzTask()
    if name == "minigrid_bc":
        from .task import MiniGridBCTask
        return MiniGridBCTask(
            data_path=task_cfg.get("data_path", "data/minigrid_demos.pt"),
            split=task_cfg.get("split", "train"),
        )
    if name not in TASKS:
        raise NotImplementedError(f"task {name!r}")
    return TASKS[name]()


def build_model(cfg: dict) -> Model:
    task = build_task(cfg)
    bb_cfg = cfg["backbone"]
    bb_type = bb_cfg["type"]
    backbone_out_dim = 0  # 0 = same as hidden_dim (default)
    if bb_type == "lstm":
        backbone = LSTMBackbone(hidden_dim=bb_cfg["hidden_dim"])
        hidden_dim = bb_cfg["hidden_dim"]
    elif bb_type == "identity":
        hidden_dim = bb_cfg["hidden_dim"]
        backbone = IdentityBackbone(hidden_dim=hidden_dim)
    elif bb_type == "gemma":
        gemma = GemmaSlice(
            start=bb_cfg["start"],
            end=bb_cfg["end"],
            model_dir=bb_cfg["model_dir"],
        )
        tap_positions = bb_cfg.get("tap_positions", None)
        if tap_positions:
            backbone = MultiTapGemmaSlice(gemma, tap_positions)
            hidden_dim = gemma.hidden_dim          # input dim for input_enc/stats
            backbone_out_dim = backbone.hidden_dim  # output dim for decoder
        else:
            backbone = gemma
            hidden_dim = backbone.hidden_dim
            backbone_out_dim = 0
    elif bb_type == "random_gemma":
        backbone = RandomSlice(
            start=bb_cfg["start"],
            end=bb_cfg["end"],
            model_dir=bb_cfg["model_dir"],
        )
        hidden_dim = backbone.hidden_dim
    elif bb_type == "mini_transformer":
        from .backbone import MiniTransformerBackbone
        hidden_dim = bb_cfg["hidden_dim"]
        backbone = MiniTransformerBackbone(
            hidden_dim=hidden_dim,
            num_layers=bb_cfg.get("num_layers", 2),
            nhead=bb_cfg.get("nhead", 8),
            dim_feedforward=bb_cfg.get("dim_feedforward", 2048),
        )
    elif bb_type == "frozen_random_transformer":
        from .backbone import FrozenRandomTransformer
        hidden_dim = bb_cfg["hidden_dim"]
        backbone = FrozenRandomTransformer(
            hidden_dim=hidden_dim,
            num_layers=bb_cfg["num_layers"],
            nhead=bb_cfg["nhead"],
            dim_feedforward=bb_cfg["dim_feedforward"],
            init_std=bb_cfg.get("init_std", 0.02),
            init_seed=bb_cfg.get("init_seed", cfg["seed"]),
        )
    elif bb_type == "dinov2":
        from .backbone import DINOv2Slice
        backbone = DINOv2Slice(
            start=bb_cfg.get("start", 4),
            end=bb_cfg.get("end", 9),
            model_name=bb_cfg.get("model_name", "facebook/dinov2-base"),
            causal=bb_cfg.get("causal", True),
        )
        hidden_dim = backbone.hidden_dim
    elif bb_type == "random_dinov2":
        from .backbone import RandomDINOv2Slice
        backbone = RandomDINOv2Slice(
            start=bb_cfg.get("start", 4),
            end=bb_cfg.get("end", 9),
            model_name=bb_cfg.get("model_name", "facebook/dinov2-base"),
            causal=bb_cfg.get("causal", True),
        )
        hidden_dim = backbone.hidden_dim
    elif bb_type == "mixed_layer":
        backbone = MixedLayerBackbone(
            layer_indices=bb_cfg["layer_indices"],
            stats_paths=bb_cfg["stats_paths"],
            model_dir=bb_cfg["model_dir"],
        )
        hidden_dim = backbone.hidden_dim
    elif bb_type == "recurrent_depth":
        from .models.recurrent_depth import RecurrentDepthGemmaSlice
        gemma = GemmaSlice(
            start=bb_cfg["start"],
            end=bb_cfg["end"],
            model_dir=bb_cfg["model_dir"],
        )
        backbone = RecurrentDepthGemmaSlice(
            gemma_slice=gemma,
            num_cycles=bb_cfg["num_cycles"],
        )
        hidden_dim = backbone.hidden_dim
    elif bb_type == "esn":
        backbone = ESNBackbone(
            hidden_dim=bb_cfg.get("hidden_dim", 5376),
            spectral_radius=bb_cfg.get("spectral_radius", 0.95),
            input_scale=bb_cfg.get("input_scale", 0.1),
            sparsity=bb_cfg.get("sparsity", 0.95),
            seed=cfg["seed"],
        )
        hidden_dim = backbone.hidden_dim
    elif bb_type == "per_head_router":
        from .per_head_extractor import PerHeadRouter
        backbone = PerHeadRouter(
            start=bb_cfg["start"],
            end=bb_cfg["end"],
            model_dir=bb_cfg["model_dir"],
        )
        hidden_dim = backbone.hidden_dim
    elif bb_type == "kvcache":
        from .models.kvcache_memory import KVCacheMemoryModel
        gemma = GemmaSlice(
            start=bb_cfg["start"],
            end=bb_cfg["end"],
            model_dir=bb_cfg["model_dir"],
        )
        stats_matcher = None
        if cfg["stats_matcher"]["use"]:
            stats = torch.load(cfg["stats_matcher"]["path"], weights_only=False)
            stats_matcher = InputStatsMatcher(stats["mean_ref"], stats["std_ref"])
        return KVCacheMemoryModel(
            backbone=gemma,
            hidden_dim=gemma.hidden_dim,
            task_input_dim=task.input_dim,
            task_output_dim=task.output_dim,
            stats_matcher=stats_matcher,
            variant=bb_cfg.get("variant", "v1"),
            loss_type=cfg.get("loss_type", "bce"),
        )
    elif bb_type == "lime":
        from .lime_router import LIMeRouter
        backbone = LIMeRouter(
            start=bb_cfg["start"],
            end=bb_cfg["end"],
            model_dir=bb_cfg["model_dir"],
            n_query_heads=bb_cfg.get("n_query_heads", 8),
            d_model=bb_cfg.get("d_model", 256),
        )
        hidden_dim = backbone.hidden_dim
    elif bb_type == "attn_gcn":
        from .attn_gcn import AttnGCN
        backbone = AttnGCN(
            start=bb_cfg["start"],
            end=bb_cfg["end"],
            model_dir=bb_cfg["model_dir"],
            d_gcn=bb_cfg.get("d_gcn", 128),
            n_gcn_layers=bb_cfg.get("n_gcn_layers", 2),
        )
        hidden_dim = backbone.hidden_dim
    else:
        raise NotImplementedError(f"backbone type {bb_type!r}")

    stats_matcher = None
    if cfg["stats_matcher"]["use"]:
        stats = torch.load(cfg["stats_matcher"]["path"], weights_only=False)
        stats_matcher = InputStatsMatcher(stats["mean_ref"], stats["std_ref"])

    use_ntm = cfg.get("ntm", {}).get("use", True)

    adapter = None
    if use_ntm and cfg["adapter"]["use"]:
        adapter = FiLMAdapter(
            dim=hidden_dim,
            bottleneck=cfg["adapter"]["bottleneck"],
            cond_dim=cfg["adapter"]["cond_dim"],
        )

    ntm_cfg = cfg.get("ntm", {})
    gru_cfg = cfg.get("gru_decoder", {})
    decoder_cfg = cfg.get("decoder", {})

    post_adapter = None
    pa_cfg = cfg.get("post_adapter", {})
    if pa_cfg.get("use", False):
        from .adapter import TransformerAdapter
        post_adapter = TransformerAdapter(
            input_dim=hidden_dim,
            adapter_dim=pa_cfg["adapter_dim"],
            num_layers=pa_cfg["num_layers"],
            nhead=pa_cfg["nhead"],
            dim_feedforward=pa_cfg.get("dim_feedforward", 4 * pa_cfg["adapter_dim"]),
        )

    return Model(
        backbone=backbone,
        hidden_dim=hidden_dim,
        ntm_N=ntm_cfg.get("N", 128),
        ntm_M=ntm_cfg.get("M", 20),
        task_input_dim=task.input_dim,
        task_output_dim=task.output_dim,
        stats_matcher=stats_matcher,
        adapter=adapter,
        freeze_read_head=ntm_cfg.get("freeze_read_head", False),
        freeze_write_head=ntm_cfg.get("freeze_write_head", False),
        use_ntm=use_ntm,
        gru_hidden_dim=gru_cfg.get("hidden_dim", 0),
        decoder_hidden_dim=decoder_cfg.get("hidden_dim", 0),
        post_adapter=post_adapter,
        loss_type=cfg.get("loss_type", "bce"),
        backbone_out_dim=backbone_out_dim,
    )


def lr_at(
    step: int,
    base: float,
    warmup: int,
    total_steps: int = 0,
    decay_start: int = 0,
    lr_min: float = 0.0,
    schedule: str = "flat",
) -> float:
    """Linear warmup then optional cosine decay.

    warmup: steps for linear ramp 0 → base
    schedule: "flat" (default, back-compat) or "cosine_decay"
    decay_start: step at which cosine decay begins (must be >= warmup)
    lr_min: floor the cosine decays to, reached exactly at step total_steps-1
    total_steps: total number of training steps; last iterated step is
        total_steps-1 (train loop is ``for step in range(total_steps)``)
    """
    # 1) Warmup phase
    if warmup > 0 and step + 1 < warmup:
        return base * (step + 1) / warmup

    # 2) Plateau phase
    if schedule == "flat" or total_steps <= 0 or step < decay_start:
        return base

    # 3) Cosine decay: progress=0 at decay_start, progress=1 at total_steps-1.
    # The denominator must be (total_steps - 1 - decay_start) — not
    # (total_steps - decay_start) — because the train loop's last step is
    # total_steps-1, so otherwise progress never reaches 1 and lr never
    # reaches lr_min on the final step.
    denom = max(1, (total_steps - 1) - decay_start)
    progress = min(1.0, max(0.0, (step - decay_start) / denom))
    return lr_min + 0.5 * (base - lr_min) * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def evaluate(
    model: Model, task: CopyTask, lengths: list[int],
    batch_size: int, samples_per_length: int, device: str, seed_base: int,
) -> tuple[dict[int, float], dict[int, dict[str, float]]]:
    """Returns (per-length mean bit_err, per-length stats dict).

    The mean dict is unchanged for backward compatibility with metrics.json
    consumers (analyze.py etc). The stats dict adds {mean, std, p10, p50,
    p90, n_batches} per length so we can distinguish "consistent 15% bit
    err" from "50% perfect + 50% random" (audit recommendation #5)."""
    model.eval()
    out: dict[int, float] = {}
    stats: dict[int, dict[str, float]] = {}
    for L in lengths:
        n_batches = max(1, samples_per_length // batch_size)
        per_batch: list[float] = []
        for b in range(n_batches):
            batch = task.sample(
                batch_size=batch_size, length=L,
                seed=seed_base * 100003 + L * 1009 + b,
            )
            batch = _to_device(batch, device)
            _, m = model(batch)
            per_batch.append(float(m["bit_err"]))
        per_batch_t = torch.tensor(per_batch)
        out[L] = float(per_batch_t.mean().item())
        stats[L] = {
            "mean": out[L],
            "std": float(per_batch_t.std(unbiased=False).item()),
            "min": float(per_batch_t.min().item()),
            "max": float(per_batch_t.max().item()),
            "p10": float(per_batch_t.quantile(0.1).item()),
            "p50": float(per_batch_t.quantile(0.5).item()),
            "p90": float(per_batch_t.quantile(0.9).item()),
            "n_batches": int(n_batches),
        }
    model.train()
    return out, stats


def _to_device(batch, device: str):
    from .task import TaskBatch
    return TaskBatch(
        inputs=batch.inputs.to(device),
        targets=batch.targets.to(device),
        mask=batch.mask.to(device),
        length=batch.length,
    )


def train(cfg: dict, dry_run: bool, device: str) -> None:
    seed = cfg["seed"]
    torch.manual_seed(seed)
    random.seed(seed)

    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    model = build_model(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[{cfg['ablation']}/{seed}] trainable params: {n_params:,}  device={device}")

    train_cfg = cfg["train"]
    total_steps = 50 if dry_run else train_cfg["total_steps"]
    eval_every = 25 if dry_run else train_cfg["eval_every"]
    log_every = 10 if dry_run else train_cfg["log_every"]
    eval_lengths = [5] if dry_run else train_cfg["eval_lengths"]
    eval_samples = 64 if dry_run else train_cfg["eval_samples_per_length"]
    eval_bs = 32 if dry_run else train_cfg["eval_batch_size"]
    batch_size = 4 if dry_run else train_cfg["batch_size"]
    Lmin = train_cfg["train_length_min"]
    Lmax = 5 if dry_run else train_cfg["train_length_max"]
    if dry_run:
        Lmin = min(Lmin, Lmax)

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg["lr"],
        weight_decay=train_cfg["weight_decay"],
    )

    task = build_task(cfg)
    metrics: dict = {"config": cfg, "train": [], "eval": []}
    metrics_path = out_dir / "metrics.json"

    # Optional instrumentation — gated on cfg["instrument"]["enabled"].
    # Default off: existing runs unaffected.
    inst = None
    if cfg.get("instrument", {}).get("enabled", False):
        from .instrument import Instrumenter
        inst = Instrumenter(model, out_dir, cfg, device, task)
        print(f"[{cfg['ablation']}/{seed}] instrumentation enabled → {out_dir}/instr.jsonl")

    rng = random.Random(seed)
    t_start = time.time()

    lr_schedule = train_cfg.get("lr_schedule", "flat")
    if lr_schedule not in {"flat", "cosine_decay"}:
        raise ValueError(
            f"unknown lr_schedule {lr_schedule!r}; "
            f"expected 'flat' or 'cosine_decay'"
        )
    lr_decay_start = int(train_cfg.get("lr_decay_start_step", 0))
    lr_min = float(train_cfg.get("lr_min", 0.0))

    for step in range(total_steps):
        # lr warmup + optional cosine decay in the final tail
        lr = lr_at(
            step,
            train_cfg["lr"],
            train_cfg["warmup_steps"],
            total_steps=total_steps,
            decay_start=lr_decay_start,
            lr_min=lr_min,
            schedule=lr_schedule,
        )
        for g in opt.param_groups:
            g["lr"] = lr

        L = rng.randint(Lmin, Lmax)
        batch = task.sample(batch_size=batch_size, length=L, seed=seed * 1000003 + step)
        batch = _to_device(batch, device)

        loss, m = model(batch)
        if not torch.isfinite(loss).all():
            raise RuntimeError(
                f"non-finite loss at step {step}: {m['loss']}. "
                f"A5/A2 NaN'd here before gamma clamp was added."
            )
        opt.zero_grad()
        loss.backward()
        if inst is not None:
            # Note: instrument.on_backward computes a *pre-clip* gnorm (sum
            # of per-module norms²). The clip_grad_norm_ call below returns
            # the same (unclipped) total norm but is what gets stored in
            # metrics.json train rows. The two values agree on non-spike
            # steps and diverge at spike events — instr.jsonl carries the
            # pre-clip number, metrics.json carries the (also pre-clip but
            # clipped-applied) value.
            if inst.on_backward(model, batch, step, m["loss"], opt):
                # non-finite gradient — skip this optimiser step entirely
                continue
        gnorm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), train_cfg["grad_clip"]
        ).item()
        opt.step()
        if inst is not None:
            inst.on_step(step)

        if step % log_every == 0:
            dt = time.time() - t_start
            print(
                f"step {step:6d}  L={L:3d}  loss={m['loss']:.4f}  "
                f"bit_err={m['bit_err']:.4f}  gnorm={gnorm:.2f}  "
                f"lr={lr:.2e}  {dt:.1f}s"
            )
            metrics["train"].append({
                "step": step, "length": L, "loss": m["loss"],
                "bit_err": m["bit_err"], "gnorm": gnorm, "lr": lr,
            })

        if step > 0 and (step % eval_every == 0 or step == total_steps - 1):
            eval_out, eval_stats = evaluate(
                model, task, eval_lengths,
                batch_size=eval_bs, samples_per_length=eval_samples,
                device=device, seed_base=seed,
            )
            print(f"  eval step {step}: " + "  ".join(
                f"L{L}={e:.4f}" for L, e in eval_out.items()
            ))
            eval_entry: dict = {
                "step": step,
                "per_length_err": eval_out,
                "per_length_stats": eval_stats,
            }
            # Log α weights if using MixedLayerBackbone
            if hasattr(model.backbone, "get_alpha_info"):
                alpha_info = model.backbone.get_alpha_info()
                eval_entry["alpha"] = alpha_info
                w_str = "  ".join(
                    f"{k}={v:.3f}" for k, v in alpha_info["alpha_weights"].items()
                )
                print(f"  alpha: {w_str}  H={alpha_info['alpha_entropy']:.3f}")
            # Log per-head gate weights if using PerHeadRouter
            if hasattr(model.backbone, "get_gate_info"):
                gate_info = model.backbone.get_gate_info()
                eval_entry["gate"] = gate_info
                top_str = "  ".join(
                    f"{h['head']}={h['weight']:.4f}"
                    for h in gate_info["top_10_heads"][:5]
                )
                print(f"  gates top-5: {top_str}  H={gate_info['gate_entropy']:.3f}")
            # Log LIMe router weights
            if hasattr(model.backbone, "get_router_info"):
                router_info = model.backbone.get_router_info()
                eval_entry["router"] = router_info
                avg_str = "  ".join(
                    f"{k}={v:.3f}" for k, v in router_info["avg_layer_weights"].items()
                )
                print(f"  router avg: {avg_str}  H={router_info['avg_router_entropy']:.3f}")
            metrics["eval"].append(eval_entry)
            with open(metrics_path, "w") as f:
                json.dump(metrics, f, indent=2)
            if inst is not None:
                inst.on_eval(model, step, eval_out)
            # Periodic checkpoint — save trainable state only (frozen backbone
            # is reloaded from its source). Cheap insurance against crashes.
            if not dry_run:
                ckpt = {
                    "trainable": {
                        n: p.detach().cpu()
                        for n, p in model.named_parameters() if p.requires_grad
                    },
                    "step": step,
                }
                torch.save(ckpt, out_dir / "last.pt")

    # final metrics + checkpoint
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    if inst is not None:
        inst.on_end()

    if not dry_run:
        ckpt_path = out_dir / "checkpoint.pt"
        # Save trainable params only — frozen backbone is reloaded from its
        # source on demand. Keeps per-A5 checkpoint at ~24MB instead of ~5.8GB.
        torch.save({
            "trainable": {
                n: p.detach().cpu()
                for n, p in model.named_parameters() if p.requires_grad
            },
            "config": cfg,
            "step": total_steps,
        }, ckpt_path)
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
