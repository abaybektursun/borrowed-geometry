"""P2.2 — Linear action prediction probe (HIGHEST-LEVERAGE Phase 2 probe).

Direct VLA proxy: train a single linear layer per candidate slice to
predict next FAST+ action token from substrate's pooled output. Compare
prediction accuracy across slices. The slice with best linear-probe
accuracy is the strongest candidate for P-Baseline.

Method:
  1. Load LIBERO observations + actions (from HF lerobot/libero_spatial_image)
  2. Encode actions via FAST+ tokenizer (physical-intelligence/fast)
  3. Push observations through Gemma 4 vision tower → slice (frozen)
  4. Mean-pool slice output → train one linear layer per slice
  5. Compare next-action-token prediction accuracy

This is the closest possible test of "will VLA training succeed?" without
doing actual VLA training. ActDistill-inspired pattern (per-layer action
probes) applied for substrate selection.

SKELETON — pending P2.1 success + LIBERO data engineering validation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn


def load_libero_samples_with_actions(num_samples: int) -> list[dict]:
    """Stream LIBERO observations + actions, diversified across tasks.

    Returns list of {image, state, action, task_index, episode_index}
    - image: PIL.Image (256x256 RGB)
    - state: list/array (8-dim proprio: eef xyz + axis-angle + 2 gripper qpos)
    - action: list/array (7-dim: 6-DoF EE delta + 1 gripper, [-1, 1])
    - task_index: int (0..9 for LIBERO-Spatial)
    - episode_index: int

    LIBERO-Spatial has 10 tasks. Diversify ~num_samples/10 per task.
    """
    from datasets import load_dataset
    from PIL import Image
    import io

    ds = load_dataset(
        "lerobot/libero_spatial_image",
        split="train",
        streaming=True,
    )

    target_per_task = max(num_samples // 10, 5)
    max_scan = num_samples * 100

    by_task: dict[int, list[dict]] = {}
    n_scanned = 0
    for sample in ds:
        n_scanned += 1
        if n_scanned > max_scan:
            break

        img = sample.get("observation.images.image")
        if isinstance(img, dict) and "bytes" in img:
            img = Image.open(io.BytesIO(img["bytes"]))
        task_idx = sample.get("task_index", -1)

        # Skip samples missing action (e.g., last frame of episode)
        action = sample.get("action")
        if action is None:
            continue

        if task_idx not in by_task:
            by_task[task_idx] = []
        if len(by_task[task_idx]) < target_per_task:
            by_task[task_idx].append({
                "image": img,
                "state": sample.get("observation.state"),
                "action": action,
                "task_index": task_idx,
                "episode_index": sample.get("episode_index", -1),
            })

        if len(by_task) >= 10 and all(len(v) >= target_per_task for v in by_task.values()):
            break

    out = []
    for t in sorted(by_task.keys()):
        out.extend(by_task[t])
    out = out[:num_samples]
    print(f"[p_action] diversified sample: {len(out)} samples across {len(by_task)} tasks "
          f"(scanned {n_scanned})")
    return out


def tokenize_actions_fast(actions: torch.Tensor, action_dim: int = 7, time_horizon: int = 1) -> list[list[int]]:
    """Run FAST+ on action chunks. For single-step prediction use time_horizon=1.

    Returns list of token id sequences (variable length per chunk).
    """
    from transformers import AutoProcessor
    tok = AutoProcessor.from_pretrained("physical-intelligence/fast", trust_remote_code=True)
    # actions: [B, T, action_dim] in [-1, 1]
    # For single-step prediction we want one token sequence per action chunk
    arr = actions.detach().cpu().numpy()
    tokens = tok(arr)  # list[list[int]]
    return tokens


def train_linear_probe(
    pooled: torch.Tensor,   # [N, hidden_dim]
    targets: torch.Tensor,  # [N] int (first-token-of-chunk)
    vocab_size: int,
    epochs: int = 10,
    lr: float = 1e-3,
    device: str = "cuda",
) -> dict:
    """Train a single linear layer (hidden_dim → vocab_size) and report accuracy.

    Quick optimization: use AdamW with closed-form-ish convergence; doesn't
    need many epochs since it's just a linear classifier over fixed features.
    """
    pooled = pooled.to(device).float()
    targets = targets.to(device).long()
    N, H = pooled.shape

    probe = nn.Linear(H, vocab_size).to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=1e-2)
    loss_fn = nn.CrossEntropyLoss()

    # Train/val split (80/20)
    perm = torch.randperm(N)
    split = int(0.8 * N)
    tr_idx, va_idx = perm[:split], perm[split:]

    for epoch in range(epochs):
        probe.train()
        logits = probe(pooled[tr_idx])
        loss = loss_fn(logits, targets[tr_idx])
        opt.zero_grad()
        loss.backward()
        opt.step()

    probe.eval()
    with torch.no_grad():
        val_logits = probe(pooled[va_idx])
        val_preds = val_logits.argmax(dim=-1)
        val_acc = (val_preds == targets[va_idx]).float().mean().item()
        # Top-5 accuracy (more forgiving)
        top5 = val_logits.topk(5, dim=-1).indices
        val_top5 = (top5 == targets[va_idx].unsqueeze(-1)).any(dim=-1).float().mean().item()

    return {
        "val_top1_accuracy": val_acc,
        "val_top5_accuracy": val_top5,
        "num_train": split,
        "num_val": N - split,
        "vocab_size": vocab_size,
    }


def probe_single_slice(
    model_dir: str,
    start: int,
    end: int,
    vision_tokens: torch.Tensor,        # [N, T_vis, hidden_dim]
    state_tokens: torch.Tensor,         # [N, T_state, hidden_dim]
    target_tokens: torch.Tensor,        # [N] int — first FAST+ token of next action chunk
    vocab_size: int,
    device: str,
) -> dict:
    """Linear-probe action prediction for one slice."""
    from src.backbone import GemmaSlice

    gemma = GemmaSlice(start=start, end=end, model_dir=model_dir).to(device)

    pooled_features = []
    with torch.no_grad():
        for i in range(vision_tokens.size(0)):
            # Concat vision + state tokens
            x = torch.cat([
                vision_tokens[i : i + 1].to(device),
                state_tokens[i : i + 1].to(device),
            ], dim=1)  # [1, T_vis + T_state, hidden_dim]
            h = gemma(x)
            pooled = h.float().mean(dim=1).squeeze(0).cpu()
            pooled_features.append(pooled)

    pooled = torch.stack(pooled_features, dim=0)
    metrics = train_linear_probe(pooled, target_tokens, vocab_size, device=device)
    metrics["start"] = start
    metrics["end"] = end
    return metrics


def run(
    model_dir: str,
    out_path: str,
    candidate_slices: list[tuple[int, int]] | None = None,
    num_samples: int = 500,
    device: str = "cuda",
) -> None:
    """Run P2.2 across candidate slices.

    SKELETON — needs engineering completion of:
      - load_libero_samples_with_actions
      - state tokenization (linear projection of 8-dim proprio to 5376)
      - FAST+ action tokenization (target = first token of next chunk)
    """
    raise NotImplementedError(
        "Engineering pass needed. Outline:\n"
        "  1. Implement load_libero_samples_with_actions (extend p_vision_separability)\n"
        "  2. Encode actions via FAST+ (transformers AutoProcessor)\n"
        "  3. Push vision tokens + state tokens through each slice\n"
        "  4. Train linear probe per slice; compare val accuracy\n"
        "Engineering blocked on FAST+ tokenizer availability + LIBERO action access."
    )


def main():
    raise NotImplementedError("Skeleton — pending engineering pass")


if __name__ == "__main__":
    main()
