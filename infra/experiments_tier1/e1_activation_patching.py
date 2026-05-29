"""E1 — activation patching: causal test that named heads carry the
predicted token-matching variable on non-language tasks.

Protocol (Wang IOI / Conmy ACDC style):
  1. Build (clean, corrupt) batches that differ in the variable of interest.
  2. Run model on clean → capture head h's W_O input at all positions.
  3. Run model on corrupt; pre-hook on o_proj swaps head h's columns with
     the saved clean values.
  4. Recovery R = P(patched output bit = clean answer bit), over all
     output (B, T_recall, D) bits and pairs.

Decision criteria per (head, task):
  R ≥ 0.7  strong: head causally transfers the matching variable
  R ∈ [0.5, 0.7)  partial
  R ≈ 0.5  null (chance for random binary bits)

Negative-control heads: pick head with similar |Δ| but low TxtCopy ratio.

Usage:
    python -m infra.experiments_tier1.e1_activation_patching \
        --config     configs/A7_no_ntm_copy_s42.yaml \
        --checkpoint results/A7_no_ntm/copy/42/checkpoint.pt \
        --layer 27 --head 28 \
        --n-pairs 200 --length 30 \
        --out results/tier1/e1_copy_L27.28.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import yaml


def get_head_dim(layer_type: str) -> int:
    from src.constants import HEAD_DIM_SLIDING, HEAD_DIM_GLOBAL
    return HEAD_DIM_SLIDING if layer_type == "sliding_attention" else HEAD_DIM_GLOBAL


def load_cfg_from_ckpt(ckpt_path: str, fallback_yaml: str | None = None) -> dict:
    """Read training cfg from ckpt; fall back to YAML if not present."""
    ckpt = torch.load(ckpt_path, weights_only=False, map_location="cpu")
    if "config" in ckpt:
        return ckpt["config"]
    if fallback_yaml:
        return yaml.safe_load(Path(fallback_yaml).read_text())
    raise KeyError(f"no 'config' in {ckpt_path} and no fallback yaml")


def build_model_and_load(cfg, ckpt_path, device):
    from src.train import build_model, build_task
    model = build_model(cfg).to(device)
    ckpt = torch.load(ckpt_path, weights_only=False, map_location="cpu")
    state = model.state_dict()
    for k, v in ckpt["trainable"].items():
        state[k] = v
    model.load_state_dict(state)
    return model, build_task(cfg)


def find_layer_pos(backbone, layer_idx: int) -> int:
    return backbone.layer_idxs.index(layer_idx)


def install_capture_hook(backbone, layer_pos: int, head: int, store: dict):
    """Pre-hook on o_proj: capture head's W_O-input slice [B, T, head_dim]."""
    layer_type = backbone.layer_types[layer_pos]
    head_dim = get_head_dim(layer_type)
    o_proj = backbone.layers[layer_pos].self_attn.o_proj

    def hook(module, args):
        x = args[0]
        store["clean"] = x[..., head * head_dim:(head + 1) * head_dim].detach().clone()
        return None  # don't modify clean run

    return o_proj.register_forward_pre_hook(hook)


def install_patch_hook(backbone, layer_pos: int, head: int, store: dict):
    """Pre-hook on o_proj: replace head's W_O-input slice with stored clean."""
    layer_type = backbone.layer_types[layer_pos]
    head_dim = get_head_dim(layer_type)
    o_proj = backbone.layers[layer_pos].self_attn.o_proj

    def hook(module, args):
        x = args[0].clone()
        x[..., head * head_dim:(head + 1) * head_dim] = store["clean"]
        return (x,) + args[1:]

    return o_proj.register_forward_pre_hook(hook)


def _to_device(batch, device):
    from src.task import TaskBatch
    return TaskBatch(
        inputs=batch.inputs.to(device),
        targets=batch.targets.to(device),
        mask=batch.mask.to(device),
        length=batch.length,
    )


@torch.no_grad()
def run_pair(model, task, length, batch_size, layer_pos, head, device, seed_base):
    """Run one (clean, corrupt) pair; return per-pair bit-match counters.

    Model returns ``(loss, metrics)``. Pass ``return_logits=True`` to receive
    logits in metrics. Logits/targets shape: [B, T, output_dim].
    Mask shape: [B, T] — broadcast to [B, T, output_dim] for bit-counting.
    """
    backbone = model.backbone

    clean_batch = task.sample(batch_size=batch_size, length=length, seed=seed_base)
    clean_batch = _to_device(clean_batch, device)
    corrupt_batch = task.sample(batch_size=batch_size, length=length,
                                seed=seed_base + 99991)
    corrupt_batch = _to_device(corrupt_batch, device)

    # 1. Capture clean's o_proj input slice at (layer_pos, head).
    store = {}
    h_cap = install_capture_hook(backbone, layer_pos, head, store)
    _, _ = model(clean_batch)
    h_cap.remove()

    # 2. Corrupt baseline (no patch).
    _, m_corrupt = model(corrupt_batch, return_logits=True)
    logits_corrupt = m_corrupt["logits"]            # [B, T, D]

    # 3. Corrupt with patched head h.
    h_patch = install_patch_hook(backbone, layer_pos, head, store)
    _, m_patched = model(corrupt_batch, return_logits=True)
    logits_patched = m_patched["logits"]
    h_patch.remove()

    # 4. Bit-level comparison at recall positions.
    pred_corrupt = (torch.sigmoid(logits_corrupt) > 0.5)   # bool [B,T,D]
    pred_patched = (torch.sigmoid(logits_patched) > 0.5)
    clean_tgt    = clean_batch.targets.bool()
    corrupt_tgt  = corrupt_batch.targets.bool()
    mask_b       = corrupt_batch.mask.unsqueeze(-1).bool().expand_as(pred_patched)

    return {
        "n_bits":               int(mask_b.sum().item()),
        "match_clean_target":   int(((pred_patched == clean_tgt)   & mask_b).sum().item()),
        "match_corrupt_target": int(((pred_patched == corrupt_tgt) & mask_b).sum().item()),
        "baseline_corr":        int(((pred_corrupt == corrupt_tgt) & mask_b).sum().item()),
    }


def run(cfg: dict, ckpt_path: str, layer: int, head: int,
        n_pairs: int, length: int, device: str, out_path: str):
    model, task = build_model_and_load(cfg, ckpt_path, device)
    model.eval()
    backbone = model.backbone

    layer_pos = find_layer_pos(backbone, layer)
    print(f"Patching L{layer}.{head} (layer_pos={layer_pos}) on {n_pairs} pairs, "
          f"length={length}")

    seed = cfg["seed"]
    train_cfg = cfg["train"]
    bs = train_cfg.get("eval_batch_size", 32)

    agg = {"n_bits": 0, "match_clean_target": 0,
           "match_corrupt_target": 0, "baseline_corr": 0}

    n_batches = max(1, n_pairs // bs)
    t0 = time.time()
    for b in range(n_batches):
        seed_b = seed * 100003 + b * 17
        r = run_pair(model, task, length, bs, layer_pos, head, device, seed_b)
        for k in agg:
            agg[k] += r[k]
        if b % 5 == 0:
            n = max(1, agg["n_bits"])
            print(f"  batch {b+1}/{n_batches}  "
                  f"R_clean={agg['match_clean_target']/n:.3f}  "
                  f"R_corrupt={agg['match_corrupt_target']/n:.3f}  "
                  f"baseline={agg['baseline_corr']/n:.3f}")

    n = max(1, agg["n_bits"])
    R_clean   = agg["match_clean_target"]   / n
    R_corrupt = agg["match_corrupt_target"] / n
    baseline  = agg["baseline_corr"]        / n

    results = {
        "task":           cfg.get("task", {}).get("name", "copy"),
        "checkpoint":     ckpt_path,
        "layer":          layer,
        "head":           head,
        "layer_pos":      layer_pos,
        "n_pairs":        bs * n_batches,
        "length":         length,
        "n_bits":         agg["n_bits"],
        "R_clean":        R_clean,
        "R_corrupt":      R_corrupt,
        "baseline_corr":  baseline,
        "wall_s":         time.time() - t0,
    }

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"\nFinal R_clean={R_clean:.4f}  R_corrupt={R_corrupt:.4f}  baseline={baseline:.4f}")
    print(f"Wrote {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config",     default=None,
                    help="Optional fallback yaml. By default cfg is read from ckpt.")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--layer",      type=int, required=True, help="Gemma layer idx (24-29)")
    ap.add_argument("--head",       type=int, required=True, help="Head idx 0-31")
    ap.add_argument("--n-pairs",    type=int, default=200)
    ap.add_argument("--length",     type=int, default=30)
    ap.add_argument("--device",     default="cuda")
    ap.add_argument("--out",        required=True)
    args = ap.parse_args()

    cfg = load_cfg_from_ckpt(args.checkpoint, args.config)
    run(cfg, args.checkpoint, args.layer, args.head, args.n_pairs,
        args.length, args.device, args.out)


if __name__ == "__main__":
    main()
