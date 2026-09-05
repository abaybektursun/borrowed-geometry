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
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from src.vla.distill.data import (
    DistillDataset, collate_distill, compute_libero_dataset_stats,
)
from src.vla.distill.loss import DistillLoss
from src.vla.distill.mar_preserve import mar_preserve_loss
from src.vla.distill.pool import AttentionPool
from src.vla.distill.student import SmolVLAStudent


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
    # E5b: pass state/action at NATIVE dim, let preprocessor + policy handle padding.
    B, A_h, A_d = sample["action"].shape
    action = sample["action"]  # [B, A_h, action_dim=7] native
    if A_h < chunk_size:
        pad_h = torch.zeros(B, chunk_size - A_h, A_d)
        action = torch.cat([action, pad_h], dim=1)
    elif A_h > chunk_size:
        action = action[:, :chunk_size]
    state = sample["state"]  # [B, s_dim=8] native

    lang_ids, lang_mask = student.tokenize_tasks(sample["instruction"], device)

    img = sample["image"].to(device)
    wrist = sample["wrist_image"].to(device) if "wrist_image" in sample else None
    batch = {
        "observation.state": state.to(device),
        "action": action.to(device),
        "observation.language.tokens":         lang_ids,
        "observation.language.attention_mask": lang_mask,
        "task": sample["instruction"],
        "action_is_pad": torch.zeros(B, chunk_size, dtype=torch.bool, device=device),
    }
    image_keys = list(student.policy.config.image_features.keys())
    for i, k in enumerate(image_keys):
        if i == 1 and wrist is not None:
            batch[k] = wrist
        else:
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
    student_checkpoint: str = "lerobot/smolvla_base",
    freeze_vlm: bool = False,
    freeze_stats: bool = False,
    distill_learnable: bool = True,
    shuffle_teacher: bool = False,
    distill_loss_type: str = "procrustes",
    use_lora: bool = False,
    lora_r: int = 16,
    lora_alpha: int = 32,
    attr_aux: bool = False,
    # [ExpA] MAR manifold-preservation term (MPS-Tuning, clean-room).
    # 0.0 → Arm 1 (bc only, reproduces [E5b]). >0 → Arm 2 (bc + λ·preserve).
    mar_preserve_lambda: float = 0.0,
    # [E9] HF smolvla_libero recipe knobs
    beta1: float = 0.9,
    beta2: float = 0.999,
    grad_clip_norm: float | None = None,
    decay_steps: int | None = None,
    decay_lr: float = 2.5e-6,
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

    print(f"[{arm}] building SmolVLAStudent from {student_checkpoint} freeze_stats={freeze_stats}")
    student = SmolVLAStudent(
        student_checkpoint,
        dataset_stats=None if freeze_stats else stats,
        action_dim=7, state_dim=8,
    ).to(device)
    # Override chunk to match cache. Linear projections aren't chunk-dependent.
    student.policy.config.chunk_size = chunk_size
    student.policy.config.n_action_steps = chunk_size
    # SmolVLA detects features at __init__; chunk attr is read at forward.

    if use_lora:
        # E2 spec: LoRA r=16 alpha=32 on action-expert linear layers only.
        # Freeze VLM entirely.
        from peft import LoraConfig, get_peft_model
        for p in student.policy.parameters():
            p.requires_grad = False
        lora_cfg = LoraConfig(
            r=lora_r, lora_alpha=lora_alpha, lora_dropout=0.0,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj"],
            bias="none",
        )
        student.policy.model.vlm_with_expert.lm_expert = get_peft_model(
            student.policy.model.vlm_with_expert.lm_expert, lora_cfg,
        )
        # Also train the small action heads (input/output projections, state proj)
        for name, mod in student.policy.named_modules():
            if any(t in name for t in ("action_in_proj", "action_out_proj", "state_proj")):
                for p in mod.parameters():
                    p.requires_grad = True
        n_train = sum(p.numel() for p in student.policy.parameters() if p.requires_grad)
        n_frozen = sum(p.numel() for p in student.policy.parameters() if not p.requires_grad)
        print(f"[{arm}] LoRA r={lora_r} α={lora_alpha}: train={n_train/1e6:.2f}M frozen={n_frozen/1e6:.1f}M")

    if freeze_vlm:
        # Freeze VLM (vision_model + text_model); train action expert (lm_expert)
        # + action_in_proj + action_out_proj + state_proj. Preserves baseline
        # vision/language features so smolvla_libero's 63% acts as a floor.
        action_substrs = ("lm_expert", "action_in_proj", "action_out_proj", "state_proj")
        n_frozen = 0
        n_train = 0
        for name, p in student.policy.named_parameters():
            if any(s in name for s in action_substrs):
                p.requires_grad = True
                n_train += p.numel()
            else:
                p.requires_grad = False
                n_frozen += p.numel()
        print(f"[{arm}] freeze_vlm=True: trainable={n_train/1e6:.1f}M frozen={n_frozen/1e6:.1f}M")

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
        learnable=distill_learnable,
        shuffle_teacher=shuffle_teacher,
        loss_type=distill_loss_type,
    ).to(device)
    print(f"[{arm}] distill: type={distill_loss_type} learnable={distill_learnable} "
          f"shuffle_teacher={shuffle_teacher}")

    # [E8] Attribute-aux head: predict eef_z (state[:, 2]) from student pool.
    # Bypasses [V41] Mishra trivality — explicit grounded target, not relational.
    attr_head = None
    if attr_aux:
        attr_head = nn.Linear(expert_h * pool_queries, 1).to(device)
        print(f"[{arm}] attr_aux head built: predict eef_z from s_pool[{expert_h * pool_queries}]")

    # E5b: SmolVLAPolicy has NO internal normalize. Action targets enter raw,
    # rotation dims get 1000× less gradient. Apply lerobot's preprocessor
    # explicitly before policy.forward (mirroring what eval pipeline does).
    from lerobot.policies import make_pre_post_processors
    pp_kw = {"pretrained_path": student_checkpoint} if freeze_stats else {"dataset_stats": stats}
    train_preprocessor, _train_postprocessor = make_pre_post_processors(
        student.policy.config, **pp_kw,
    )
    print(f"[{arm}] training preprocessor created from {pp_kw}")

    # [ExpA] Frozen reference for MAR preserve: a second, untuned copy of the
    # SAME checkpoint (no LoRA). The tuned `student` is this + LoRA; at init the
    # two coincide, so preserve≈0, and grows only as LoRA drifts the geometry.
    frozen_ref = None
    if mar_preserve_lambda > 0.0:
        frozen_ref = SmolVLAStudent(
            student_checkpoint,
            dataset_stats=None if freeze_stats else stats,
            action_dim=7, state_dim=8,
        ).to(device)
        frozen_ref.policy.config.chunk_size = chunk_size
        frozen_ref.policy.config.n_action_steps = chunk_size
        for p in frozen_ref.parameters():
            p.requires_grad = False
        frozen_ref.eval()
        print(f"[{arm}] MAR preserve λ={mar_preserve_lambda}: frozen reference "
              f"= {student_checkpoint} (no LoRA, no grad)")

    # Optimizer
    train_params = list(student.parameters()) + list(student_pool.parameters())
    if arm == "V2":
        train_params += list(teacher_pool.parameters()) + list(distill.parameters())
        if attr_head is not None:
            train_params += list(attr_head.parameters())
    optim = torch.optim.AdamW(
        [p for p in train_params if p.requires_grad],
        lr=lr, weight_decay=weight_decay, betas=(beta1, beta2),
    )

    import math
    def lr_at(step):
        if step < warmup_steps:
            return lr * (step + 1) / warmup_steps
        if decay_steps is None:
            return lr
        p = min(1.0, (step - warmup_steps) / max(1, decay_steps - warmup_steps))
        return decay_lr + 0.5 * (lr - decay_lr) * (1.0 + math.cos(math.pi * p))

    # Train loop
    metrics = {
        "arm": arm,
        "config": {
            "n_steps": n_steps, "batch_size": batch_size, "lr": lr,
            "weight_decay": weight_decay, "warmup_steps": warmup_steps,
            "distill_weight": distill_weight, "pool_queries": pool_queries,
            "val_size": val_size, "chunk_size": chunk_size, "seed": seed,
            "student_checkpoint": student_checkpoint,
            "freeze_vlm": freeze_vlm,
            "freeze_stats": freeze_stats,
            "distill_learnable": distill_learnable,
            "shuffle_teacher": shuffle_teacher,
            "use_lora": use_lora,
            "lora_r": lora_r,
            "lora_alpha": lora_alpha,
            "mar_preserve_lambda": mar_preserve_lambda,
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
        batch = train_preprocessor(batch)
        # Sample flow-matching noise/time externally so Arm 1 (λ=0) and Arm 2
        # (λ>0) run an IDENTICAL BC path — the only difference between arms is
        # the preserve term. For λ>0 the same (noise,time) also drives the
        # frozen reference, so suffix_out drifts only by weights, not by noise.
        B = batch["action"].shape[0]
        noise = student.policy.model.sample_noise(
            (B, chunk_size, max_action_dim), device,
        )
        time_ = student.policy.model.sample_time(B, device)
        action_loss, _ld, suffix_out = student(batch, noise=noise, time=time_)

        preserve_loss = torch.tensor(0.0, device=device)
        if mar_preserve_lambda > 0.0:
            with torch.no_grad():
                _, _, suffix_f = frozen_ref(batch, noise=noise, time=time_)
            # Parameter-free mean pool over the chunk_size action tokens →
            # [B, D] for the global Gram; suffix_out itself is the local Gram.
            preserve_loss, _parts = mar_preserve_loss(
                suffix_f.mean(dim=1), suffix_out.mean(dim=1),
                suffix_f, suffix_out,
            )

        if arm == "V2":
            s_pool = student_pool(suffix_out)
            if attr_head is not None:
                # [E8] Direct attribute supervision: predict eef_z (state[:, 2]) from s_pool
                z_target = sample["state"][:, 2].to(device).to(torch.float32)
                z_pred = attr_head(s_pool).squeeze(-1)
                d_loss = ((z_pred - z_target) ** 2).mean()
            else:
                teacher_hs = sample["teacher_hs"].to(device).to(torch.float32)
                teacher_mask = sample["teacher_img_mask"].to(device)
                t_pool = teacher_pool(teacher_hs, mask=teacher_mask)
                d_loss = distill(s_pool, t_pool)
            total = action_loss + distill_weight * d_loss + mar_preserve_lambda * preserve_loss
        else:
            d_loss = torch.tensor(0.0, device=device)
            total = action_loss + mar_preserve_lambda * preserve_loss

        optim.zero_grad(set_to_none=True)
        total.backward()
        if grad_clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(
                [p for p in train_params if p.requires_grad], max_norm=grad_clip_norm,
            )
        optim.step()

        if step % 50 == 0 or step == n_steps - 1:
            metrics["train"].append({
                "step": step,
                "action_loss": float(action_loss.detach()),
                "distill_loss": float(d_loss.detach()),
                "preserve_loss": float(preserve_loss.detach()),
                "total_loss": float(total.detach()),
                "lr": lr_at(step),
            })
            elapsed = time.time() - metrics["t_start"]
            print(f"[{arm}] step={step}/{n_steps} "
                  f"action={action_loss.item():.4f} "
                  f"distill={d_loss.item():.4f} "
                  f"preserve={preserve_loss.item():.4f} "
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
                    vb = train_preprocessor(vb)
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

    # [ExpA did-it-adapt guard] L2 norm of trainable LoRA weights. If Arm 2
    # hits the gate only because a large λ froze the policy (no-op), this norm
    # collapses toward Arm 1's untrained scale — distinguishes real
    # preservation from "did nothing". Read alongside the preserve_loss/action
    # _loss trajectories in metrics["train"].
    lora_sq = 0.0
    for name, p in student.policy.named_parameters():
        if p.requires_grad and "lora_" in name:
            lora_sq += float(p.detach().float().pow(2).sum())
    metrics["lora_param_l2"] = lora_sq ** 0.5
    print(f"[{arm}] lora_param_l2={metrics['lora_param_l2']:.4f} "
          f"(did-it-adapt guard)")

    metrics["t_end"] = time.time()
    metrics["elapsed_seconds"] = metrics["t_end"] - metrics["t_start"]
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"[{arm}] done. elapsed={metrics['elapsed_seconds']:.0f}s "
          f"best_val_step={metrics['best']['step']} "
          f"best_val_loss={metrics['best']['val_action_loss']:.4f}")
    return metrics


def _build_smolvla_lora(
    student_checkpoint: str, chunk_size: int, lora_r: int, lora_alpha: int,
    with_lora: bool, device: str,
) -> SmolVLAStudent:
    """Build a SmolVLAStudent matching the ExpA training config. with_lora=False
    gives the frozen reference; with_lora=True gives the tuned-shaped student."""
    st = SmolVLAStudent(
        student_checkpoint, dataset_stats=None, action_dim=7, state_dim=8,
    ).to(device)
    st.policy.config.chunk_size = chunk_size
    st.policy.config.n_action_steps = chunk_size
    if with_lora:
        from peft import LoraConfig, get_peft_model
        for p in st.policy.parameters():
            p.requires_grad = False
        lora_cfg = LoraConfig(
            r=lora_r, lora_alpha=lora_alpha, lora_dropout=0.0,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj"],
            bias="none",
        )
        st.policy.model.vlm_with_expert.lm_expert = get_peft_model(
            st.policy.model.vlm_with_expert.lm_expert, lora_cfg,
        )
    for p in st.parameters():
        p.requires_grad = False
    st.eval()
    return st


def mar_shuffle_test(
    cache_dir: str,
    student_checkpoint: str = "HuggingFaceVLA/smolvla_libero",
    batch_size: int = 32,
    chunk_size: int = 10,
    lora_r: int = 16,
    lora_alpha: int = 32,
    device: str = "cuda",
    seed: int = 7,
) -> dict:
    """[V19-P6] shuffle test on the MAR preserve term. No training.

    Runs the tuned-shaped student + a frozen reference on one batch with shared
    flow-matching noise, then compares:
      L_real = preserve(frozen,        tuned)
      L_shuf = preserve(frozen[perm],  tuned)   # break sample correspondence
    PASS if L_shuf >> L_real → the term encodes sample structure (not decorative,
    not the [V35] failure class). FAIL if L_shuf ≈ L_real.
    """
    from torch.utils.data import DataLoader
    from lerobot.policies import make_pre_post_processors
    from src.vla.distill.data import DistillDataset, collate_distill

    torch.manual_seed(seed)
    ds = DistillDataset(cache_dir, slice_layer=29, n_limit=batch_size * 4)
    loader = DataLoader(
        ds, batch_size=batch_size, shuffle=True,
        collate_fn=collate_distill, drop_last=True,
    )
    sample = next(iter(loader))

    tuned = _build_smolvla_lora(
        student_checkpoint, chunk_size, lora_r, lora_alpha, True, device,
    )
    frozen = _build_smolvla_lora(
        student_checkpoint, chunk_size, lora_r, lora_alpha, False, device,
    )

    cfg = tuned.policy.config
    max_action_dim = int(cfg.max_action_dim)
    max_state_dim = int(cfg.max_state_dim)
    preproc, _ = make_pre_post_processors(
        tuned.policy.config, pretrained_path=student_checkpoint,
    )
    batch = build_smolvla_batch(
        sample, tuned, device, chunk_size, max_action_dim, max_state_dim,
    )
    batch = preproc(batch)
    B = batch["action"].shape[0]
    noise = tuned.policy.model.sample_noise(
        (B, chunk_size, max_action_dim), device,
    )
    time_ = tuned.policy.model.sample_time(B, device)
    with torch.no_grad():
        _, _, suffix_t = tuned(batch, noise=noise, time=time_)
        _, _, suffix_f = frozen(batch, noise=noise, time=time_)
        l_real, _ = mar_preserve_loss(
            suffix_f.mean(1), suffix_t.mean(1), suffix_f, suffix_t,
        )
        perm = torch.randperm(B, device=device)
        l_shuf, _ = mar_preserve_loss(
            suffix_f[perm].mean(1), suffix_t.mean(1), suffix_f[perm], suffix_t,
        )
    l_real, l_shuf = float(l_real), float(l_shuf)
    ratio = l_shuf / max(l_real, 1e-9)
    passed = l_shuf > 5.0 * l_real
    print(f"[shuffle-test] L_real={l_real:.6f} L_shuf={l_shuf:.6f} "
          f"ratio={ratio:.2f} PASS={passed}")
    return {"L_real": l_real, "L_shuf": l_shuf, "ratio": ratio, "pass": passed}


def frozen_val(
    cache_dir: str,
    student_checkpoint: str = "HuggingFaceVLA/smolvla_libero",
    val_size: int = 500,
    batch_size: int = 32,
    chunk_size: int = 10,
    device: str = "cuda",
    seed: int = 7,
) -> dict:
    """TRAINING positive control: the FROZEN published model's BC val loss on
    OUR cache val split (last `val_size`), no training, identical preprocessing
    to the arms. Disambiguates the data-wall vs pipeline-bug interpretation:
      frozen_val ≈ trained 0.4877 → 0.4877 is the data floor (data wall holds).
      frozen_val ≪ 0.4877        → our training drags a good model off its
                                    solution → cache/pipeline bug, NOT a wall.
    Also fills the step-0 val the trainer never measured (its first val is @1999).
    """
    from torch.utils.data import DataLoader, Subset
    from lerobot.policies import make_pre_post_processors
    from src.vla.distill.data import DistillDataset, collate_distill

    torch.manual_seed(seed)
    ds = DistillDataset(cache_dir, slice_layer=29)
    N = len(ds)
    val_idx = list(range(N - val_size, N))          # identical to train()'s split
    val_loader = DataLoader(
        Subset(ds, val_idx), batch_size=batch_size, shuffle=False,
        collate_fn=collate_distill, num_workers=1,
    )
    student = SmolVLAStudent(
        student_checkpoint, dataset_stats=None, action_dim=7, state_dim=8,
    ).to(device)
    student.policy.config.chunk_size = chunk_size
    student.policy.config.n_action_steps = chunk_size
    student.eval()
    cfg = student.policy.config
    max_action_dim = int(cfg.max_action_dim)
    max_state_dim = int(cfg.max_state_dim)
    preproc, _ = make_pre_post_processors(
        student.policy.config, pretrained_path=student_checkpoint,
    )
    losses = []
    with torch.no_grad():
        for vs in val_loader:
            vb = build_smolvla_batch(
                vs, student, device, chunk_size, max_action_dim, max_state_dim,
            )
            vb = preproc(vb)
            vl, _, _ = student(vb)
            losses.append(vl.item())
    val = sum(losses) / max(len(losses), 1)
    print(f"[frozen-val] published {student_checkpoint} "
          f"val_action_loss={val:.4f} on {cache_dir} (last {val_size}) "
          f"— compare to trained best 0.4877")
    return {"frozen_val_action_loss": val, "n_val": len(val_idx)}


def perdim_audit(
    ckpt_path: str,
    cache_dir: str,
    n_frames: int = 200,
    device: str = "cuda",
    seed: int = 7,
) -> dict:
    """[V19-P5] per-dim std(predicted action) / std(cache action). Rotation dims
    have tiny cache std; if the tuned policy collapses them the ratio drops <0.3.
    Run on Arm 1 (expect collapse) and Arm 2 (expect preserved) as a mechanism
    check on whether the preserve term acts on the dims that forget."""
    from src.vla.distill.policy import SmolVLADistillPolicy
    from src.vla.distill.data import _load_libero_task_instructions

    torch.manual_seed(seed)
    pol = SmolVLADistillPolicy(checkpoint_path=ckpt_path, use_ckpt_stats=False)

    p = Path(cache_dir)
    imgs = torch.load(p / "images.pt", map_location="cpu", weights_only=False)
    wrist = torch.load(p / "wrist_images.pt", map_location="cpu", weights_only=False)
    states = torch.load(p / "states.pt", map_location="cpu", weights_only=False)
    tis = torch.load(p / "task_indices.pt", map_location="cpu", weights_only=False)
    actions = torch.load(p / "actions.pt", map_location="cpu", weights_only=False)
    instr_map = _load_libero_task_instructions()

    N = imgs.shape[0]
    idxs = torch.randperm(N)[:min(n_frames, N)].tolist()
    preds = []
    for i in idxs:
        chunk = pol.predict_chunk(
            imgs[i].numpy(),
            state=states[i].numpy(),
            instruction=instr_map.get(int(tis[i].item()), ""),
            wrist_uint8=wrist[i].numpy(),
        )  # [chunk_size, 7]
        preds.append(torch.from_numpy(chunk))
    preds = torch.stack(preds).reshape(-1, 7)            # [n*chunk, 7]
    out_std = preds.std(dim=0)
    cache_std = actions.float().reshape(-1, 7).std(dim=0)
    ratio = (out_std / cache_std.clamp_min(1e-9))
    result = {
        "out_std": out_std.tolist(),
        "cache_std": cache_std.tolist(),
        "ratio_per_dim": ratio.tolist(),
        "n_frames": len(idxs),
    }
    print(f"[perdim-audit] ckpt={ckpt_path}")
    print(f"[perdim-audit] out_std={[f'{v:.4f}' for v in out_std.tolist()]}")
    print(f"[perdim-audit] cache_std={[f'{v:.4f}' for v in cache_std.tolist()]}")
    print(f"[perdim-audit] ratio={[f'{v:.2f}' for v in ratio.tolist()]}")
    return result
