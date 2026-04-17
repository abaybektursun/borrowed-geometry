"""Head ablation: zero one attention head at a time, measure task performance.

Usage:
  python scripts/head_ablation.py \
    --config configs/A7_copy_s42.yaml \
    --checkpoint results/A7_no_ntm/copy/42/checkpoint.pt \
    --device cuda \
    --out results/head_ablation/copy_s42.json

For each (layer_position, head_index) pair in the frozen Gemma slice,
zeros that head's contribution through the o_proj output projection,
runs eval, and records bit_err per length. Also records baseline (no
ablation) for comparison.

Approach: temporarily zero the o_proj weight columns corresponding to
head h. Since o_proj maps [num_heads * head_dim] → [hidden_dim], columns
[h*head_dim : (h+1)*head_dim] carry head h's contribution. Zeroing them
removes that head from the residual stream.
"""
import argparse
import json
import time
from pathlib import Path

import torch
import yaml


def get_head_dim(layer_type: str) -> int:
    """Return head_dim for a given Gemma4 layer type."""
    from src.constants import HEAD_DIM_SLIDING, HEAD_DIM_GLOBAL
    if layer_type == "sliding_attention":
        return HEAD_DIM_SLIDING
    return HEAD_DIM_GLOBAL


def build_model_from_config(cfg: dict, device: str):
    """Build model and load checkpoint."""
    from src.train import build_model, build_task
    model = build_model(cfg).to(device)
    return model, build_task(cfg)


def load_checkpoint(model, ckpt_path: str):
    """Load trainable params from checkpoint."""
    ckpt = torch.load(ckpt_path, weights_only=False, map_location="cpu")
    trainable = ckpt["trainable"]
    # Load only trainable params (strict=False because frozen backbone params missing)
    current = model.state_dict()
    for k, v in trainable.items():
        current[k] = v
    model.load_state_dict(current)
    print(f"Loaded checkpoint from {ckpt_path} (step {ckpt.get('step', '?')})")


@torch.no_grad()
def eval_bit_err(model, task, lengths, batch_size, samples_per_length, device, seed_base):
    """Run eval, return per-length bit_err dict."""
    from src.train import evaluate
    errs, _ = evaluate(model, task, lengths, batch_size, samples_per_length, device, seed_base)
    return {str(k): v for k, v in errs.items()}


def run_ablation(cfg: dict, ckpt_path: str, device: str, out_path: str):
    model, task = build_model_from_config(cfg, device)
    load_checkpoint(model, ckpt_path)
    model.eval()

    # Get eval config
    train_cfg = cfg["train"]
    eval_lengths = train_cfg["eval_lengths"]
    eval_bs = train_cfg["eval_batch_size"]
    eval_samples = train_cfg["eval_samples_per_length"]
    seed = cfg["seed"]

    # Access the Gemma backbone
    backbone = model.backbone
    layer_idxs = backbone.layer_idxs
    layer_types = backbone.layer_types
    num_layers = len(backbone.layers)

    print(f"Backbone: {num_layers} layers, indices {layer_idxs}")
    print(f"Layer types: {layer_types}")
    print(f"Eval lengths: {eval_lengths}")

    # Baseline eval (no ablation)
    print("\n=== Baseline (no ablation) ===")
    t0 = time.time()
    baseline = eval_bit_err(model, task, eval_lengths, eval_bs, eval_samples, device, seed)
    print(f"Baseline: {baseline}  ({time.time()-t0:.1f}s)")

    results = {
        "config": cfg["ablation"],
        "checkpoint": ckpt_path,
        "task": cfg.get("task", {}).get("name", "copy"),
        "seed": seed,
        "eval_lengths": eval_lengths,
        "num_heads": 32,
        "layer_idxs": layer_idxs,
        "layer_types": layer_types,
        "baseline": baseline,
        "ablations": [],
    }

    # Per-head ablation
    for layer_pos in range(num_layers):
        layer = backbone.layers[layer_pos]
        layer_idx = layer_idxs[layer_pos]
        layer_type = layer_types[layer_pos]
        head_dim = get_head_dim(layer_type)
        o_proj = layer.self_attn.o_proj

        print(f"\n=== Layer {layer_idx} ({layer_type}, head_dim={head_dim}) ===")
        print(f"  o_proj weight shape: {o_proj.weight.shape}")

        for h in range(32):
            col_start = h * head_dim
            col_end = (h + 1) * head_dim

            # Save original columns
            saved = o_proj.weight[:, col_start:col_end].clone()

            # Zero head h
            o_proj.weight[:, col_start:col_end].zero_()

            # Eval
            t0 = time.time()
            errs = eval_bit_err(model, task, eval_lengths, eval_bs, eval_samples, device, seed)
            dt = time.time() - t0

            # Restore
            o_proj.weight[:, col_start:col_end].copy_(saved)

            # Compute impact (increase in bit_err vs baseline)
            impact = {}
            for k in errs:
                impact[k] = errs[k] - baseline[k]

            results["ablations"].append({
                "layer_idx": layer_idx,
                "layer_pos": layer_pos,
                "head": h,
                "head_dim": head_dim,
                "bit_err": errs,
                "impact": impact,
            })

            # Print summary
            key_len = str(eval_lengths[2]) if len(eval_lengths) > 2 else str(eval_lengths[0])
            print(f"  head {h:2d}: L{key_len}={errs[key_len]:.4f} "
                  f"(Δ={impact[key_len]:+.4f})  {dt:.1f}s")

    # Save results
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nWrote {out} ({len(results['ablations'])} ablations)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    run_ablation(cfg, args.checkpoint, args.device, args.out)


if __name__ == "__main__":
    main()
