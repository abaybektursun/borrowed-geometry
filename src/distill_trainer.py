"""Distillation trainer for geometry-portability experiment.

Pipeline per step (DS-* conditions):

    student path:
        batch → input_enc_s → StudentTransformer → decoder_s  → task_loss_s
    teacher path (A7-like, trained jointly):
        batch → input_enc_t → stats_matcher → GemmaSlice(L24-29) → decoder_t
               → task_loss_t
    aux loss:
        align student_final_hint (student layer L4) to teacher h_L29 (final
        Gemma layer), via MSE+projection / CKA / Procrustes.

    loss = λ_task_s * task_loss_s + λ_task_t * task_loss_t + λ_aux * aux_loss

For BS (baseline-student) condition, only the student path is used.

At inference time ONLY the student path is used — that's the whole point.

Config keys:
    ablation: tag
    seed: int
    condition: one of BS, DS-MSE, DS-CKA, DS-PROC
    task: as in existing train.py
    student: {hidden_dim, n_layers, n_heads, mlp_dim, decoder_hidden_dim}
    teacher: {start, end, model_dir, stats_path}  (only for DS-*)
    aux: {hint_pairs: [[student_layer, teacher_layer_pos], ...], lambda_max: 1.0}
    schedule: {warmup: 5000, joint_end: 35000, finetune_end: 50000,
               lambda_aux_warmup: 1.0, lambda_aux_joint: 1.0,
               lambda_aux_finetune: 0.1}
    train: batch_size, lr, ... as existing
    out_dir
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
import yaml
from torch import Tensor

from .backbone import GemmaSlice, InputStatsMatcher
from .distill_losses import (
    cka_loss, layer_norm_rows, mse_projection, procrustes_residual,
)
from .student_transformer import DistillModel
from .task import TaskBatch
from .train import build_task, evaluate, lr_at, _to_device


# ----------------------------------------------------------------------
# Teacher: task → input_enc_t → stats_matcher → GemmaSlice → h_L29 → decoder_t

class TeacherModel(nn.Module):
    """A7-like teacher: trainable input_enc + stats_matcher + decoder around
    a frozen GemmaSlice. Provides h_L29 as the hint activation.
    """

    def __init__(
        self,
        task_input_dim: int,
        task_output_dim: int,
        start: int,
        end: int,
        model_dir: str,
        stats_path: str | None,
        loss_type: str = "bce",
    ):
        super().__init__()
        self.gemma = GemmaSlice(start=start, end=end, model_dir=model_dir)
        H = self.gemma.hidden_dim
        self.hidden_dim = H
        self.n_layers = len(self.gemma.layer_idxs)
        self.loss_type = loss_type

        self.input_enc = nn.Linear(task_input_dim, H)
        if stats_path is not None:
            stats = torch.load(stats_path, weights_only=False)
            self.stats_matcher = InputStatsMatcher(stats["mean_ref"], stats["std_ref"])
        else:
            self.stats_matcher = None
        self.decoder = nn.Linear(H, task_output_dim)

    def forward_with_hints(self, batch: TaskBatch) -> tuple[Tensor, dict, list[Tensor]]:
        """Run teacher forward, return task loss + per-gemma-layer hidden
        states (each [B, T, 5376])."""
        import torch.nn.functional as F
        x = batch.inputs
        enc = self.input_enc(x)
        if self.stats_matcher is not None:
            enc = self.stats_matcher(enc)
        # GemmaSlice returns intermediate per-layer outputs when requested
        per_layer = self.gemma(enc, return_intermediates=True)  # list of [B, T, H] bf16
        h_final = per_layer[-1].float()
        logits = self.decoder(h_final)

        y = batch.targets
        mask = batch.mask
        n = mask.sum().clamp_min(1.0)
        if self.loss_type == "ce":
            target_class = y.argmax(dim=-1)
            loss_per = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                target_class.reshape(-1), reduction="none",
            ).reshape(logits.shape[0], logits.shape[1])
            loss = (loss_per * mask).sum() / n
            with torch.no_grad():
                bit_err = 1.0 - ((logits.argmax(-1) == target_class).float() * mask).sum() / n
        else:
            loss_unreduced = F.binary_cross_entropy_with_logits(
                logits, y, reduction="none"
            )
            loss_per = loss_unreduced.mean(-1)
            loss = (loss_per * mask).sum() / n
            with torch.no_grad():
                pred = (torch.sigmoid(logits) > 0.5).float()
                err = (pred != y).float()
                bit_err = (err * mask.unsqueeze(-1)).sum() / (n * float(y.shape[-1]))

        return loss, {
            "loss_t": loss.item(),
            "bit_err_t": float(bit_err.item()),
        }, [h.float() for h in per_layer]


# ----------------------------------------------------------------------
# Aux loss wiring

class AuxLossHead(nn.Module):
    """Wraps the condition-specific aux loss for a single hint pair.

    DS-MSE: trainable projection 256 → 5376.
    DS-CKA / DS-PROC: fixed random Gaussian projection 5376 → 256 for teacher.
    """

    def __init__(
        self,
        condition: str,
        student_dim: int,
        teacher_dim: int,
        rand_proj_seed: int = 0,
    ):
        super().__init__()
        self.condition = condition
        self.student_dim = student_dim
        self.teacher_dim = teacher_dim

        if condition == "DS-MSE":
            self.proj = nn.Linear(student_dim, teacher_dim)
        elif condition in ("DS-CKA", "DS-PROC"):
            # Fixed random Gaussian projection for dim alignment (JL).
            # Scaled so ||P x|| ≈ ||x|| for N(0,1) inputs.
            g = torch.Generator().manual_seed(rand_proj_seed)
            P = torch.randn(
                teacher_dim, student_dim, generator=g
            ) * (student_dim ** -0.5)
            # P_rand: [teacher_dim, student_dim]. Use as t @ P_rand → [N, student_dim].
            self.register_buffer("P_rand", P)
        elif condition == "BS":
            pass
        else:
            raise ValueError(f"unknown condition {condition}")

    def forward(self, student_h: Tensor, teacher_h: Tensor) -> Tensor:
        # Both inputs [B, T, D]. Apply per-row LN for scale control.
        s = layer_norm_rows(student_h)
        t = layer_norm_rows(teacher_h)
        if self.condition == "DS-MSE":
            return mse_projection(s, t, self.proj)
        if self.condition == "DS-CKA":
            # Project teacher down to student dim via fixed random Gaussian.
            t_proj = t @ self.P_rand  # [B, T, student_dim]
            t_proj = layer_norm_rows(t_proj)
            return cka_loss(s, t_proj, unbiased=True)
        if self.condition == "DS-PROC":
            t_proj = t @ self.P_rand
            t_proj = layer_norm_rows(t_proj)
            return procrustes_residual(s, t_proj)
        raise RuntimeError(f"aux not defined for {self.condition}")


# ----------------------------------------------------------------------
# Schedule

def schedule(step: int, sched: dict) -> tuple[float, float, float]:
    """Return (λ_task_student, λ_task_teacher, λ_aux) for the given step.

    - warmup (0..warmup_end): student task off, teacher task on, aux on.
    - joint (warmup_end..joint_end): all three active.
    - fine-tune (joint_end..finetune_end): aux down-weighted, teacher task
      held (still useful signal).
    """
    w = sched["warmup"]
    j = sched["joint_end"]
    if step < w:
        return 0.0, 1.0, sched["lambda_aux_warmup"]
    if step < j:
        return 1.0, 1.0, sched["lambda_aux_joint"]
    return 1.0, 1.0, sched["lambda_aux_finetune"]


# ----------------------------------------------------------------------
# Training entry

def build_student(task, cfg: dict, task_output_dim: int) -> DistillModel:
    s_cfg = cfg["student"]
    loss_type = cfg.get("loss_type", "bce")
    return DistillModel(
        hidden_dim=s_cfg["hidden_dim"],
        n_layers=s_cfg["n_layers"],
        n_heads=s_cfg["n_heads"],
        mlp_dim=s_cfg["mlp_dim"],
        task_input_dim=task.input_dim,
        task_output_dim=task_output_dim,
        loss_type=loss_type,
        decoder_hidden_dim=s_cfg.get("decoder_hidden_dim", 0),
    )


def _best_checkpoint_update(
    best: dict[int, dict], eval_out: dict[int, float], step: int,
    trainable_state: dict[str, Tensor],
) -> None:
    """For each eval length, track the (step, bit_err, state_snapshot) with
    the lowest bit_err seen so far."""
    for L, err in eval_out.items():
        if L not in best or err < best[L]["bit_err"]:
            best[L] = {
                "step": step,
                "bit_err": err,
                # Store a CPU copy keyed by name — cheap (~5M float32 = 20MB).
                "state": {k: v.detach().cpu().clone() for k, v in trainable_state.items()},
            }


def train(cfg: dict, device: str, dry_run: bool = False) -> None:
    seed = cfg["seed"]
    torch.manual_seed(seed)
    random.seed(seed)

    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    condition = cfg["condition"]
    task = build_task(cfg)

    # Student
    student = build_student(task, cfg, task.output_dim).to(device)

    # Teacher (only for DS-*)
    teacher: TeacherModel | None = None
    aux_head: AuxLossHead | None = None
    if condition != "BS":
        t_cfg = cfg["teacher"]
        teacher = TeacherModel(
            task_input_dim=task.input_dim,
            task_output_dim=task.output_dim,
            start=t_cfg["start"],
            end=t_cfg["end"],
            model_dir=t_cfg["model_dir"],
            stats_path=t_cfg.get("stats_path"),
            loss_type=cfg.get("loss_type", "bce"),
        ).to(device)
        aux_head = AuxLossHead(
            condition=condition,
            student_dim=student.hidden_dim,
            teacher_dim=teacher.hidden_dim,
            rand_proj_seed=cfg.get("aux", {}).get("rand_proj_seed", seed),
        ).to(device)

    # Trainable param count (student + teacher-trainable + aux-trainable)
    n_student = sum(p.numel() for p in student.parameters() if p.requires_grad)
    n_teacher = sum(p.numel() for p in teacher.parameters() if p.requires_grad) if teacher else 0
    n_aux = sum(p.numel() for p in aux_head.parameters() if p.requires_grad) if aux_head else 0
    print(
        f"[{cfg['ablation']}/{seed}] condition={condition}  "
        f"student={n_student:,}  teacher_trainable={n_teacher:,}  "
        f"aux={n_aux:,}  device={device}"
    )

    # Optimisers: one AdamW over all trainable params.
    params = list(student.parameters())
    if teacher is not None:
        params += [p for p in teacher.parameters() if p.requires_grad]
    if aux_head is not None:
        params += list(aux_head.parameters())
    train_cfg = cfg["train"]
    opt = torch.optim.AdamW(
        params, lr=train_cfg["lr"], weight_decay=train_cfg["weight_decay"],
    )

    total_steps = 50 if dry_run else train_cfg["total_steps"]
    eval_every = 25 if dry_run else train_cfg["eval_every"]
    log_every = 10 if dry_run else train_cfg["log_every"]
    eval_lengths = [5] if dry_run else train_cfg["eval_lengths"]
    eval_samples = 64 if dry_run else train_cfg["eval_samples_per_length"]
    eval_bs = 32 if dry_run else train_cfg["eval_batch_size"]
    batch_size = 4 if dry_run else train_cfg["batch_size"]
    Lmin = train_cfg["train_length_min"]
    Lmax = 5 if dry_run else train_cfg["train_length_max"]

    sched = cfg.get("schedule", {
        "warmup": 5000, "joint_end": 35000,
        "lambda_aux_warmup": 1.0, "lambda_aux_joint": 1.0,
        "lambda_aux_finetune": 0.1,
    })

    hint_pairs = cfg.get("aux", {}).get("hint_pairs", [[3, -1]])  # default: student L4 (idx 3) ↔ teacher final
    # teacher layer indexed 0..n_teacher_layers-1 within the slice; -1 = final.

    metrics: dict = {"config": cfg, "train": [], "eval": []}
    metrics_path = out_dir / "metrics.json"
    # Per-length best checkpoint tracker — for PR #20 best-checkpoint discipline.
    best_per_length: dict[int, dict] = {}

    rng = random.Random(seed)
    t0 = time.time()

    for step in range(total_steps):
        lr = lr_at(
            step, train_cfg["lr"], train_cfg["warmup_steps"],
            total_steps=total_steps,
        )
        for g in opt.param_groups:
            g["lr"] = lr

        L = rng.randint(Lmin, Lmax)
        batch = task.sample(batch_size=batch_size, length=L, seed=seed * 1000003 + step)
        batch = _to_device(batch, device)

        # Student forward (always)
        loss_s, metrics_s, hints_s = student.forward_with_hints(batch)

        if condition == "BS":
            loss_t_val = 0.0
            loss_aux_val = 0.0
            bit_err_t = float("nan")
            total_loss = loss_s
            lam_s, lam_t, lam_aux = 1.0, 0.0, 0.0
        else:
            lam_s, lam_t, lam_aux = schedule(step, sched)
            loss_t, metrics_t, hints_t = teacher.forward_with_hints(batch)
            bit_err_t = metrics_t["bit_err_t"]

            # Aggregate aux across all hint pairs.
            aux_total = torch.zeros((), device=device)
            n_pairs = len(hint_pairs)
            for s_idx, t_idx in hint_pairs:
                s_h = hints_s[s_idx]
                t_h = hints_t[t_idx]
                aux_total = aux_total + aux_head(s_h, t_h)
            aux_total = aux_total / max(1, n_pairs)
            loss_aux_val = float(aux_total.item())
            loss_t_val = float(loss_t.item())

            total_loss = lam_s * loss_s + lam_t * loss_t + lam_aux * aux_total

        opt.zero_grad()
        total_loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(params, train_cfg["grad_clip"]).item()
        opt.step()

        if step % log_every == 0:
            dt = time.time() - t0
            print(
                f"step {step:6d}  L={L:3d}  loss={total_loss.item():.4f}  "
                f"s_loss={metrics_s['loss']:.4f} s_err={metrics_s['bit_err']:.4f}  "
                f"t_loss={loss_t_val:.4f} t_err={bit_err_t:.4f}  "
                f"aux={loss_aux_val:.4f}  "
                f"(λs={lam_s:.1f},λt={lam_t:.1f},λa={lam_aux:.2f})  "
                f"gnorm={gnorm:.2f}  lr={lr:.2e}  {dt:.1f}s"
            )
            metrics["train"].append({
                "step": step, "length": L,
                "loss": total_loss.item(),
                "loss_s": metrics_s["loss"], "bit_err_s": metrics_s["bit_err"],
                "loss_t": loss_t_val, "bit_err_t": bit_err_t,
                "loss_aux": loss_aux_val,
                "lam_s": lam_s, "lam_t": lam_t, "lam_aux": lam_aux,
                "gnorm": gnorm, "lr": lr,
            })

        if step > 0 and (step % eval_every == 0 or step == total_steps - 1):
            # Student-only eval (inference path).
            eval_out, eval_stats = evaluate(
                student, task, eval_lengths,
                batch_size=eval_bs, samples_per_length=eval_samples,
                device=device, seed_base=seed,
            )
            print(f"  eval step {step}: " + "  ".join(
                f"L{L_}={e:.4f}" for L_, e in eval_out.items()
            ))
            metrics["eval"].append({
                "step": step,
                "per_length_err": eval_out,
                "per_length_stats": eval_stats,
            })
            # Best-checkpoint tracking (student weights only, inference path).
            trainable_state = {
                n: p for n, p in student.named_parameters() if p.requires_grad
            }
            _best_checkpoint_update(best_per_length, eval_out, step, trainable_state)

            with open(metrics_path, "w") as f:
                json.dump(metrics, f, indent=2)

            if not dry_run:
                # Latest-trainable checkpoint (student + teacher trainable + aux)
                ckpt = {
                    "student": {
                        n: p.detach().cpu()
                        for n, p in student.named_parameters() if p.requires_grad
                    },
                    "step": step,
                }
                if teacher is not None:
                    ckpt["teacher_trainable"] = {
                        n: p.detach().cpu()
                        for n, p in teacher.named_parameters() if p.requires_grad
                    }
                if aux_head is not None:
                    ckpt["aux"] = {
                        n: p.detach().cpu()
                        for n, p in aux_head.named_parameters() if p.requires_grad
                    }
                torch.save(ckpt, out_dir / "last.pt")

    # Save per-length best checkpoints — one file to avoid clutter.
    best_serialised = {
        int(L): {"step": v["step"], "bit_err": v["bit_err"], "state": v["state"]}
        for L, v in best_per_length.items()
    }
    torch.save(best_serialised, out_dir / "best_per_length.pt")

    # Final metrics
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(
        f"wrote {metrics_path}  "
        f"best_per_length: "
        + ", ".join(
            f"L{L}={v['bit_err']:.4f}@{v['step']}"
            for L, v in sorted(best_per_length.items())
        )
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    train(cfg, device=args.device, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
