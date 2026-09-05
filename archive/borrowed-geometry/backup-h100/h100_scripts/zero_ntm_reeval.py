"""Ablation: re-evaluate a trained checkpoint with the NTM read output
zeroed. Tests whether the NTM read vector is load-bearing at inference
time for trained weights.

Procedure:
  1. Build the same Model from config (same backbone, same adapter, same
     NTM controller — identical construction).
  2. Load best_L30.pt (trainable params only).
  3. Run a MODIFIED forward that replaces the per-step read vector r
     with zeros before it reaches both the decoder AND the next step's
     adapter. The NTM internals (addressing, write, memory state) still
     update as normal — only the READ OUTPUT is zeroed.
  4. Compute per-length bit_err on a fixed eval batch.
  5. Compare to the original best_L30.pt eval at the same sample count.

Usage:
    python -m scripts.zero_ntm_reeval \\
        --config configs/A5_assoc_recall_mem_init_fix_s42.yaml \\
        --ckpt results/A5_assoc_recall_mem_init_fix/42/best_L30.pt \\
        --samples 1024 --device cuda

Interpretation of result:
  - Bit_err UNCHANGED vs best_L30.pt eval → NTM read output literally
    does not contribute to final prediction. Decoder + adapter carry
    everything. NTM is a decorative read-side I/O.
  - Bit_err INCREASES → NTM read output is load-bearing. The
    differentiable port contributes real signal even though its
    capacity (N) is gratuitous.
"""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml

from src.task import TaskBatch
from src.train import build_model


def _to_device(batch, device):
    return TaskBatch(
        inputs=batch.inputs.to(device),
        targets=batch.targets.to(device),
        mask=batch.mask.to(device),
        length=batch.length,
    )


@torch.no_grad()
def forward_zero_r(model, batch: TaskBatch):
    """Same logic as Model.forward but zeroes out the NTM read vector r
    (both at the decoder input AND at the next step's adapter input)."""
    x = batch.inputs
    B, T, _ = x.shape
    device = x.device

    # 1) Input encode
    enc = model.input_enc(x)
    # 2) Stats matcher (optional)
    if model.stats_matcher is not None:
        enc = model.stats_matcher(enc)
    # 3) Backbone
    h_seq = model.backbone(enc).float()

    # 4) Stepwise loop with r zeroed
    ntm_state = model.ntm.init_state(B, device)
    # Force r_prev to zero for the very first step too.
    ntm_state = type(ntm_state)(
        memory=ntm_state.memory,
        w_read=ntm_state.w_read,
        w_write=ntm_state.w_write,
        r_prev=torch.zeros_like(ntm_state.r_prev),
    )

    logits_list = []
    for t in range(T):
        h = h_seq[:, t]
        if model.adapter is not None:
            h = model.adapter(h, ntm_state.r_prev)  # r_prev is zero
        r, ntm_state = model.ntm.step(h, ntm_state)
        # Zero out the read output before it reaches decoder + next-step adapter
        r_zero = torch.zeros_like(r)
        ntm_state = type(ntm_state)(
            memory=ntm_state.memory,
            w_read=ntm_state.w_read,
            w_write=ntm_state.w_write,
            r_prev=r_zero,
        )
        logits_list.append(model.decoder(torch.cat([h, r_zero], dim=-1)))

    logits = torch.stack(logits_list, dim=1)

    y = batch.targets
    mask = batch.mask
    loss_per = F.binary_cross_entropy_with_logits(
        logits, y, reduction="none"
    ).mean(-1)
    n = mask.sum().clamp_min(1.0)
    loss = (loss_per * mask).sum() / n

    with torch.no_grad():
        pred = (torch.sigmoid(logits) > 0.5).float()
        per_pos = ((pred != y).float() * mask.unsqueeze(-1)).mean(-1)
        bit_err = (per_pos * mask).sum() / n

    return loss.item(), bit_err.item()


@torch.no_grad()
def eval_at_length(model, task, L: int, batch_size: int, samples: int,
                   device: str, seed_base: int):
    n_batches = max(1, samples // batch_size)
    errs = []
    for b in range(n_batches):
        batch = task.sample(
            batch_size=batch_size, length=L,
            seed=seed_base * 100003 + L * 1009 + b,
        )
        batch = _to_device(batch, device)
        _, be = forward_zero_r(model, batch)
        errs.append(be)
    t = torch.tensor(errs)
    return float(t.mean().item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--samples", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    print(f"[zero_r_eval] config={args.config} ckpt={args.ckpt} samples={args.samples}")

    model = build_model(cfg)
    ck = torch.load(args.ckpt, weights_only=False, map_location=args.device)
    trainable = ck.get("trainable") or ck.get("model")
    if trainable is None:
        raise RuntimeError(f"unknown checkpoint format: keys={list(ck.keys())}")
    loaded = 0
    for name, p in model.named_parameters():
        if name in trainable:
            with torch.no_grad():
                p.copy_(trainable[name].to(p.device, p.dtype))
            loaded += 1
    total_trainable = sum(1 for p in model.parameters() if p.requires_grad)
    print(f"[zero_r_eval] loaded {loaded}/{total_trainable} trainable parameter tensors")
    if loaded == 0:
        raise RuntimeError("no parameters matched — wrong config for checkpoint?")

    model.to(args.device).eval()

    from src.train import build_task
    task = build_task(cfg)
    lengths = cfg["train"]["eval_lengths"]
    seed_base = int(cfg.get("seed", 42))

    print("\n[zero_r_eval] per-length bit_err (NTM read output zeroed):")
    for L in lengths:
        be = eval_at_length(model, task, L, args.batch_size, args.samples, args.device, seed_base)
        print(f"  L {L:3d}: {be:.4f}")


if __name__ == "__main__":
    main()
