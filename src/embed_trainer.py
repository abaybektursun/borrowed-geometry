"""Distill-embed trainer — contrastive (student + teacher) + per-layer aux loss.

Adapts distill_trainer.py to text-embedding retrieval. Per step:

  batch = {q_ids, q_mask, p_ids, p_mask, n_ids, n_mask}    # n_ids [B*K, T_n]

  student pass:
      s_q, s_hints_q = student.forward_with_hints(q_ids, q_mask)
      s_p,           = student.forward(p_ids, p_mask)             (for InfoNCE)
      s_n,           = student.forward(n_ids, n_mask)

  teacher pass (DS-* conditions only):
      t_q, t_hints_q = teacher.encode_with_hints(q_ids, q_mask)
      t_p            = teacher.encode(p_ids, p_mask)
      t_n            = teacher.encode(n_ids, n_mask)

  loss = λ_c · InfoNCE(s_q, s_p, s_n, τ=0.02)
       + λ_t · InfoNCE(t_q, t_p, t_n, τ=0.02)
       + λ_a · (1/n_pairs) · Σ_l PROC(s_hints_q[s_l], P_rand @ t_hints_q[t_l])

At inference ONLY the student is used (emb = student.forward(ids, mask)).
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
import yaml
from torch import Tensor
from torch.utils.data import DataLoader

from .backbone import GemmaSlice, InputStatsMatcher
from .contrastive_data import EmbedDataset, collate_embed
from .distill_losses import (
    layer_norm_rows, mse_projection, procrustes_residual,
)
from .embed_student import EmbedStudent, param_counts
from .infonce import infonce_symmetric


# ----------------------------------------------------------------------
# Teacher

class EmbedTeacher(nn.Module):
    """A7-style: trainable input stack + frozen Gemma slice + mean-pool + proj.

    Replaces the discrete-task input_enc of distill_trainer with a token
    embedding (shared factored embed matching student width) + trainable
    projection up to 5376. Keeps teacher "co-trained" — same confound as PR #30.
    """

    def __init__(
        self,
        vocab_size: int,
        start: int, end: int,
        model_dir: str,
        stats_path: str | None,
        out_dim: int = 768,
        max_len: int = 256,
    ):
        super().__init__()
        self.gemma = GemmaSlice(start=start, end=end, model_dir=model_dir)
        H = self.gemma.hidden_dim  # 5376 for Gemma 4 31B
        self.hidden_dim = H
        self.n_layers = len(self.gemma.layer_idxs)
        self.max_len = max_len

        # Teacher token embedding (trainable, 256k × 5376 would be 1.4B — too big).
        # Use the same factored trick as student but bottleneck up to 5376.
        self.tok_embed_low = nn.Embedding(vocab_size, 64)
        self.tok_embed_up = nn.Linear(64, H, bias=False)
        nn.init.normal_(self.tok_embed_low.weight, std=0.02)
        nn.init.normal_(self.tok_embed_up.weight, std=0.02)
        self.pos_embed = nn.Embedding(max_len, H)
        nn.init.normal_(self.pos_embed.weight, std=0.02)
        self.embed_ln = nn.LayerNorm(H)

        if stats_path is not None:
            stats = torch.load(stats_path, weights_only=False)
            self.stats_matcher = InputStatsMatcher(stats["mean_ref"], stats["std_ref"])
        else:
            self.stats_matcher = None

        self.out_proj = nn.Linear(H, out_dim)

    def _embed(self, ids: Tensor) -> Tensor:
        B, T = ids.shape
        if T > self.max_len:
            raise ValueError(f"teacher input len {T} > max_len {self.max_len}")
        pos_ids = torch.arange(T, device=ids.device)
        h = self.tok_embed_up(self.tok_embed_low(ids)) + self.pos_embed(pos_ids)
        return self.embed_ln(h)

    def _mean_pool(self, h: Tensor, attn_mask: Tensor) -> Tensor:
        m = attn_mask.unsqueeze(-1).to(h.dtype)
        return (h * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)

    def _run_gemma(self, ids: Tensor, attn_mask: Tensor) -> list[Tensor]:
        """Run Gemma slice, return per-layer hidden (float) list."""
        x = self._embed(ids)
        if self.stats_matcher is not None:
            x = self.stats_matcher(x)
        # GemmaSlice supports intermediate outputs; attention mask handling
        # inside GemmaSlice is causal, but teacher fwd processes variable-len
        # sequences and we rely on mean-pool over valid positions, so causal
        # doesn't affect the pooled embedding at rank-0 — it just biases which
        # positions see what. This is a deliberate simplification; aux loss
        # aligns per-token hidden regardless of causality.
        per_layer = self.gemma(x, return_intermediates=True)
        return [h.float() for h in per_layer]

    def encode(self, ids: Tensor, attn_mask: Tensor) -> Tensor:
        """Pooled embedding, no hints. Used for p/n legs."""
        per_layer = self._run_gemma(ids, attn_mask)
        pooled = self._mean_pool(per_layer[-1], attn_mask)
        return self.out_proj(pooled)

    def encode_with_hints(
        self, ids: Tensor, attn_mask: Tensor,
    ) -> tuple[Tensor, list[Tensor]]:
        """(pooled_emb, per_gemma_layer_hidden). Used for query leg only."""
        per_layer = self._run_gemma(ids, attn_mask)
        pooled = self._mean_pool(per_layer[-1], attn_mask)
        return self.out_proj(pooled), per_layer


# ----------------------------------------------------------------------
# Aux head (same construction as distill_trainer.py)

class AuxHead(nn.Module):
    def __init__(
        self, condition: str, student_dim: int, teacher_dim: int,
        rand_proj_seed: int = 0, n_hint_pairs: int = 4,
    ):
        super().__init__()
        self.condition = condition
        self.student_dim = student_dim
        self.teacher_dim = teacher_dim

        if condition == "DS-MSE":
            # One projection per hint pair — matches PR #30 convention.
            self.projs = nn.ModuleList(
                nn.Linear(student_dim, teacher_dim) for _ in range(n_hint_pairs)
            )
        elif condition == "DS-PROC":
            g = torch.Generator().manual_seed(rand_proj_seed)
            P = torch.randn(
                teacher_dim, student_dim, generator=g
            ) * (student_dim ** -0.5)
            self.register_buffer("P_rand", P)
        elif condition == "BS":
            pass
        else:
            raise ValueError(f"unknown condition {condition}")

    def aux_for_pair(self, student_h: Tensor, teacher_h: Tensor, pair_idx: int) -> Tensor:
        s = layer_norm_rows(student_h)
        t = layer_norm_rows(teacher_h)
        if self.condition == "DS-MSE":
            return mse_projection(s, t, self.projs[pair_idx])
        if self.condition == "DS-PROC":
            t_proj = t @ self.P_rand  # [B, T, student_dim]
            t_proj = layer_norm_rows(t_proj)
            return procrustes_residual(s, t_proj)
        raise RuntimeError(f"aux undefined for {self.condition}")


# ----------------------------------------------------------------------
# Schedule

def schedule(step: int, sched: dict) -> tuple[float, float, float]:
    w = sched["warmup"]
    j = sched["joint_end"]
    if step < w:
        return 0.0, 1.0, sched["lambda_aux_warmup"]
    if step < j:
        return 1.0, 1.0, sched["lambda_aux_joint"]
    return 1.0, 1.0, sched["lambda_aux_finetune"]


# ----------------------------------------------------------------------
# LR

def lr_at(step: int, base_lr: float, warmup_steps: int, total_steps: int) -> float:
    if step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    import math
    frac = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5 * base_lr * (1 + math.cos(math.pi * frac))


# ----------------------------------------------------------------------
# Dev evaluation (cheap online InfoNCE on held-out pairs)

@torch.no_grad()
def dev_infonce(student: EmbedStudent, dev_batch: dict, device: str, tau: float) -> dict:
    student.eval()
    q = student(dev_batch["q_ids"].to(device), dev_batch["q_mask"].to(device))
    p = student(dev_batch["p_ids"].to(device), dev_batch["p_mask"].to(device))
    n = student(dev_batch["n_ids"].to(device), dev_batch["n_mask"].to(device))
    loss, metrics = infonce_symmetric(q, p, n, tau=tau)
    student.train()
    return {"dev_infonce_loss": float(loss.item()), "dev_infonce_acc": metrics["infonce_acc"]}


# ----------------------------------------------------------------------
# Training

def build_student(cfg: dict) -> EmbedStudent:
    s_cfg = cfg["student"]
    return EmbedStudent(
        vocab_size=s_cfg["vocab_size"],
        bottleneck=s_cfg["bottleneck"],
        hidden_dim=s_cfg["hidden_dim"],
        n_layers=s_cfg["n_layers"],
        n_heads=s_cfg["n_heads"],
        mlp_dim=s_cfg["mlp_dim"],
        out_dim=s_cfg["out_dim"],
        max_len=s_cfg["max_len"],
    )


def train(cfg: dict, device: str, dry_run: bool = False) -> None:
    seed = cfg["seed"]
    torch.manual_seed(seed)
    random.seed(seed)

    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    condition = cfg["condition"]
    s_cfg = cfg["student"]
    t_cfg = cfg.get("teacher", {})
    train_cfg = cfg["train"]

    # Dataset
    ds = EmbedDataset(cfg["data"]["train_path"], hard_negs_per_query=train_cfg["hard_negs_per_query"])
    print(f"dataset: {len(ds)} rows from {cfg['data']['train_path']}", flush=True)
    loader = DataLoader(
        ds, batch_size=train_cfg["batch_size"],
        shuffle=True, num_workers=train_cfg.get("num_workers", 2),
        collate_fn=lambda b: collate_embed(b, pad_id=cfg["data"]["pad_id"]),
        drop_last=True, pin_memory=True,
    )
    dev_ds = EmbedDataset(cfg["data"]["dev_path"], hard_negs_per_query=train_cfg["hard_negs_per_query"])
    dev_items = [dev_ds[i] for i in range(min(64, len(dev_ds)))]
    dev_batch = collate_embed(dev_items, pad_id=cfg["data"]["pad_id"])

    # Student (skip build in A7 — Gemma-at-inference baseline, no student needed)
    student: EmbedStudent | None = None
    if condition != "A7":
        student = build_student(cfg).to(device)
        pc = param_counts(student)
        print(f"student params: total={pc['total']:,}  embed={pc['factored_embed']:,}  "
              f"enc={pc['encoder']:,}  proj={pc['out_proj']:,}", flush=True)

    # Teacher (for DS-* and A7)
    teacher: EmbedTeacher | None = None
    aux_head: AuxHead | None = None
    if condition != "BS":
        teacher = EmbedTeacher(
            vocab_size=s_cfg["vocab_size"],
            start=t_cfg["start"], end=t_cfg["end"],
            model_dir=t_cfg["model_dir"],
            stats_path=t_cfg.get("stats_path"),
            out_dim=s_cfg["out_dim"],
            max_len=s_cfg["max_len"],
        ).to(device)
    if condition in ("DS-PROC", "DS-MSE"):
        hint_pairs = cfg["aux"]["hint_pairs"]
        aux_head = AuxHead(
            condition=condition,
            student_dim=student.hidden_dim,
            teacher_dim=teacher.hidden_dim,
            rand_proj_seed=cfg["aux"].get("rand_proj_seed", seed),
            n_hint_pairs=len(hint_pairs),
        ).to(device)
        n_teacher = sum(p.numel() for p in teacher.parameters() if p.requires_grad)
        n_aux = sum(p.numel() for p in aux_head.parameters() if p.requires_grad) if aux_head else 0
        print(f"teacher trainable: {n_teacher:,}  aux: {n_aux:,}", flush=True)

    # Optim
    params = list(student.parameters()) if student is not None else []
    if teacher is not None:
        params += [p for p in teacher.parameters() if p.requires_grad]
    if aux_head is not None:
        params += list(aux_head.parameters())
    opt = torch.optim.AdamW(
        params, lr=train_cfg["lr"], weight_decay=train_cfg["weight_decay"],
    )

    total_steps = 50 if dry_run else train_cfg["total_steps"]
    log_every = 5 if dry_run else train_cfg["log_every"]
    eval_every = 25 if dry_run else train_cfg["dev_eval_every"]
    ckpt_steps = set(train_cfg.get("ckpt_steps", []))

    sched = cfg["schedule"]
    hint_pairs = cfg.get("aux", {}).get("hint_pairs", [])
    tau = train_cfg.get("tau", 0.02)

    metrics: dict = {"config": cfg, "train": [], "dev": [], "ckpts": []}
    metrics_path = out_dir / "metrics.json"

    # Infinite shuffled iterator (loader cycles internally).
    def iter_loader():
        while True:
            for b in loader:
                yield b

    data_iter = iter_loader()

    t0 = time.time()
    for step in range(total_steps):
        lr = lr_at(step, train_cfg["lr"], train_cfg["warmup_steps"], total_steps)
        for g in opt.param_groups:
            g["lr"] = lr

        batch = next(data_iter)
        q_ids = batch["q_ids"].to(device, non_blocking=True)
        q_mask = batch["q_mask"].to(device, non_blocking=True)
        p_ids = batch["p_ids"].to(device, non_blocking=True)
        p_mask = batch["p_mask"].to(device, non_blocking=True)
        n_ids = batch["n_ids"].to(device, non_blocking=True)
        n_mask = batch["n_mask"].to(device, non_blocking=True)

        if condition == "A7":
            # Teacher-only path: Gemma-at-inference baseline
            t_q, _ = teacher.encode_with_hints(q_ids, q_mask)
            t_p = teacher.encode(p_ids, p_mask)
            t_n = teacher.encode(n_ids, n_mask)
            loss_t, m_t = infonce_symmetric(t_q, t_p, t_n, tau=tau)
            lam_c, lam_t, lam_a = 0.0, 1.0, 0.0
            loss_c = torch.zeros((), device=device)
            m_c = {"infonce_acc": float("nan")}
            loss_t_val = float(loss_t.item())
            infonce_t_acc = m_t["infonce_acc"]
            aux_val = 0.0
            total_loss = loss_t
        else:
            # Student forward (BS and DS-*)
            s_q, s_hints_q = student.forward_with_hints(q_ids, q_mask)
            s_p = student(p_ids, p_mask)
            s_n = student(n_ids, n_mask)
            loss_c, m_c = infonce_symmetric(s_q, s_p, s_n, tau=tau)

            if condition == "BS":
                lam_c, lam_t, lam_a = 1.0, 0.0, 0.0
                loss_t_val = 0.0
                aux_val = 0.0
                loss_t = torch.zeros((), device=device)
                total_loss = loss_c
                infonce_t_acc = float("nan")
            else:
                lam_c, lam_t, lam_a = schedule(step, sched)
                t_q, t_hints_q = teacher.encode_with_hints(q_ids, q_mask)
                t_p = teacher.encode(p_ids, p_mask)
                t_n = teacher.encode(n_ids, n_mask)
                loss_t, m_t = infonce_symmetric(t_q, t_p, t_n, tau=tau)
                loss_t_val = float(loss_t.item())
                infonce_t_acc = m_t["infonce_acc"]

                aux_total = torch.zeros((), device=device)
                # Flatten to valid positions only — pad tokens corrupt per-token aux.
                for pair_idx, (s_l, t_l) in enumerate(hint_pairs):
                    s_flat = s_hints_q[s_l][q_mask]  # [N_valid, D_s]
                    t_flat = t_hints_q[t_l][q_mask]  # [N_valid, D_t]
                    aux_total = aux_total + aux_head.aux_for_pair(
                        s_flat, t_flat, pair_idx,
                    )
                aux_total = aux_total / max(1, len(hint_pairs))
                aux_val = float(aux_total.item())
                total_loss = lam_c * loss_c + lam_t * loss_t + lam_a * aux_total

        opt.zero_grad()
        total_loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(params, train_cfg["grad_clip"]).item()
        opt.step()

        if step % log_every == 0:
            dt = time.time() - t0
            sps = (step + 1) / max(dt, 1e-6)
            print(
                f"step {step:6d}  loss={total_loss.item():.4f}  "
                f"c={loss_c.item():.4f}(acc={m_c['infonce_acc']:.2f})  "
                f"t={loss_t_val:.4f}(acc={infonce_t_acc:.2f})  "
                f"aux={aux_val:.4f}  (λc={lam_c:.1f} λt={lam_t:.1f} λa={lam_a:.2f})  "
                f"gnorm={gnorm:.2f}  lr={lr:.2e}  {sps:.2f}step/s  {dt:.0f}s",
                flush=True,
            )
            metrics["train"].append({
                "step": step, "loss": float(total_loss.item()),
                "loss_c": float(loss_c.item()), "infonce_acc_c": m_c["infonce_acc"],
                "loss_t": loss_t_val, "infonce_acc_t": infonce_t_acc,
                "loss_aux": aux_val,
                "lam_c": lam_c, "lam_t": lam_t, "lam_a": lam_a,
                "gnorm": gnorm, "lr": lr, "wall_s": dt,
            })

        if step > 0 and step % eval_every == 0:
            if student is not None:
                dev_m = dev_infonce(student, dev_batch, device, tau)
                print(f"  dev @ {step}: loss={dev_m['dev_infonce_loss']:.4f}  "
                      f"acc={dev_m['dev_infonce_acc']:.3f}", flush=True)
                metrics["dev"].append({"step": step, **dev_m})
            with open(metrics_path, "w") as f:
                json.dump(metrics, f, indent=2)

        if step in ckpt_steps or step == total_steps - 1:
            if student is not None:
                ckpt_path = out_dir / f"student_step{step}.pt"
                torch.save(
                    {n: p.detach().cpu() for n, p in student.state_dict().items()},
                    ckpt_path,
                )
                print(f"  saved {ckpt_path.name}", flush=True)
                metrics["ckpts"].append({"step": step, "type": "student", "path": str(ckpt_path)})
            if condition == "A7" and teacher is not None:
                # For A7, save teacher trainable state (input_enc + stats_matcher + out_proj).
                # Gemma slice is frozen — loaded from disk at eval time.
                t_path = out_dir / f"teacher_step{step}.pt"
                t_state = {
                    n: p.detach().cpu()
                    for n, p in teacher.named_parameters() if p.requires_grad
                }
                torch.save(t_state, t_path)
                print(f"  saved {t_path.name}", flush=True)
                metrics["ckpts"].append({"step": step, "type": "teacher", "path": str(t_path)})

    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"wrote {metrics_path}", flush=True)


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
