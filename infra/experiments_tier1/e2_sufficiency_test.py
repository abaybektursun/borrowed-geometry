"""E2 — sufficiency test (mask all-but-named heads).

Necessity (ablation Δ > 0) ≠ sufficiency. This experiment masks ALL heads
in L24-L29 except the §4.3 named set {L26.28, L27.28, L27.2, L27.3} and
measures per-bit error per task.

Mask modes:
  full           — no mask (baseline)
  named_only     — keep 4 named, zero remaining 188
  named_inverse  — zero 4 named, keep 188 (reverse — should match full if
                   named-only is the dominant pathway)
  random4_only   — keep 4 random non-named, zero rest (control: must be
                   strictly worse than named_only)
  zero_all       — zero all 192 heads (floor)

Mechanism: zero W_O[:, h*head_dim:(h+1)*head_dim] for each masked head.
Same primitive as scripts/head_ablation.py.

Usage:
    python -m infra.experiments_tier1.e2_sufficiency_test \
        --config   configs/A7_no_ntm_copy_s42.yaml \
        --checkpoint results/A7_no_ntm/copy/42/checkpoint.pt \
        --mode     named_only \
        --out      results/tier1/e2_copy_named_only.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import yaml

# Same as e3 (kept here so this file is self-contained).
NAMED4 = [(27, 28), (26, 28), (27, 2), (27, 3)]


def get_head_dim(layer_type: str) -> int:
    from src.constants import HEAD_DIM_SLIDING, HEAD_DIM_GLOBAL
    return HEAD_DIM_SLIDING if layer_type == "sliding_attention" else HEAD_DIM_GLOBAL


def load_cfg_from_ckpt(ckpt_path: str, fallback_yaml: str | None = None) -> dict:
    ckpt = torch.load(ckpt_path, weights_only=False, map_location="cpu")
    if "config" in ckpt:
        return ckpt["config"]
    if fallback_yaml:
        return yaml.safe_load(Path(fallback_yaml).read_text())
    raise KeyError(f"no 'config' in {ckpt_path} and no fallback yaml")


def build_model_and_load(cfg: dict, ckpt_path: str, device: str):
    from src.train import build_model, build_task
    model = build_model(cfg).to(device)
    ckpt = torch.load(ckpt_path, weights_only=False, map_location="cpu")
    state = model.state_dict()
    for k, v in ckpt["trainable"].items():
        state[k] = v
    model.load_state_dict(state)
    return model, build_task(cfg)


def heads_to_zero(mode: str, named: list[tuple], layer_idxs: list[int],
                  rng_seed: int = 42) -> set:
    """Returns set of (layer_idx, head_idx) to zero out.

    `named` is the set of (layer_idx, head_idx) tuples to KEEP for named_only;
    or to KILL for named_inverse.
    """
    import random
    all_heads = {(L, h) for L in layer_idxs for h in range(32)}
    named_set = set(named)

    if mode == "full":
        return set()
    if mode == "named_only":
        return all_heads - named_set
    if mode == "named_inverse":
        return named_set
    if mode == "random4_only":
        rng = random.Random(rng_seed)
        non_named = list(all_heads - named_set)
        keep = set(rng.sample(non_named, 4))
        return all_heads - keep
    if mode == "random4_inverse":
        # Reviewer Q3: zero 4 RANDOM non-named heads, keep 188.
        # Compare drop magnitude to named_inverse to test whether named-set
        # ablation impact is statistically distinguishable from random-4.
        rng = random.Random(rng_seed)
        non_named = list(all_heads - named_set)
        return set(rng.sample(non_named, 4))
    if mode == "zero_all":
        return all_heads
    raise ValueError(f"unknown mode: {mode}")


def apply_mask(backbone, kill_set: set):
    """Zero W_O columns for each (layer_idx, head) in kill_set.

    Returns a list of (layer_pos, head, saved_tensor) so caller can restore.
    """
    saved = []
    for layer_pos in range(len(backbone.layers)):
        layer_idx = backbone.layer_idxs[layer_pos]
        layer_type = backbone.layer_types[layer_pos]
        head_dim = get_head_dim(layer_type)
        o_proj = backbone.layers[layer_pos].self_attn.o_proj
        for h in range(32):
            if (layer_idx, h) in kill_set:
                col_a, col_b = h * head_dim, (h + 1) * head_dim
                saved.append((layer_pos, h, o_proj.weight[:, col_a:col_b].clone()))
                o_proj.weight[:, col_a:col_b].zero_()
    return saved


def restore_mask(backbone, saved: list):
    for layer_pos, h, t in saved:
        layer_type = backbone.layer_types[layer_pos]
        head_dim = get_head_dim(layer_type)
        o_proj = backbone.layers[layer_pos].self_attn.o_proj
        col_a, col_b = h * head_dim, (h + 1) * head_dim
        o_proj.weight[:, col_a:col_b].copy_(t)


@torch.no_grad()
def eval_with_mask(model, task, lengths, batch_size, samples_per_length,
                   device, seed_base, kill_set: set):
    backbone = model.backbone
    saved = apply_mask(backbone, kill_set)
    from src.train import evaluate
    errs, _ = evaluate(model, task, lengths, batch_size, samples_per_length,
                       device, seed_base)
    restore_mask(backbone, saved)
    return {str(k): v for k, v in errs.items()}


def run(cfg: dict, ckpt_path: str, mode: str, named: list[tuple],
        device: str, out_path: str, n_random_trials: int = 5):
    model, task = build_model_and_load(cfg, ckpt_path, device)
    model.eval()

    backbone = model.backbone
    layer_idxs = backbone.layer_idxs
    train_cfg = cfg["train"]
    eval_lengths = train_cfg["eval_lengths"]
    eval_bs = train_cfg["eval_batch_size"]
    eval_samples = train_cfg["eval_samples_per_length"]
    seed = cfg["seed"]

    print(f"Mode: {mode}  Layer idxs: {layer_idxs}  Named: {named}")

    results = {
        "mode": mode,
        "named": named,
        "layer_idxs": layer_idxs,
        "checkpoint": ckpt_path,
        "task": cfg.get("task", {}).get("name", "copy"),
        "seed": seed,
        "eval_lengths": eval_lengths,
        "trials": [],
    }

    if mode in ("random4_only", "random4_inverse"):
        # Average over n_random_trials for stable estimate.
        for trial_seed in range(42, 42 + n_random_trials):
            kill = heads_to_zero(mode, named, layer_idxs, rng_seed=trial_seed)
            t0 = time.time()
            errs = eval_with_mask(model, task, eval_lengths, eval_bs, eval_samples,
                                  device, seed, kill)
            results["trials"].append({
                "trial_seed": trial_seed,
                "kept_count": len({(L, h) for L in layer_idxs for h in range(32)}) - len(kill),
                "killed_count": len(kill),
                "bit_err": errs, "wall_s": time.time() - t0,
            })
            print(f"  trial seed={trial_seed}: kill={len(kill)} errs={errs}")
    else:
        kill = heads_to_zero(mode, named, layer_idxs)
        t0 = time.time()
        errs = eval_with_mask(model, task, eval_lengths, eval_bs, eval_samples,
                              device, seed, kill)
        results["trials"].append({
            "kept_count": len({(L, h) for L in layer_idxs for h in range(32)}) - len(kill),
            "killed_count": len(kill),
            "bit_err": errs, "wall_s": time.time() - t0,
        })
        print(f"  {mode}: kill={len(kill)} heads, errs={errs}")

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"Wrote {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config",     default=None,
                    help="Optional fallback yaml. By default cfg is read from ckpt.")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--mode",       required=True,
                    choices=["full", "named_only", "named_inverse",
                             "random4_only", "zero_all"])
    ap.add_argument("--device",     default="cuda")
    ap.add_argument("--out",        required=True)
    ap.add_argument("--named", nargs="+", default=None,
                    help="(L,h) tuples like 27,28 26,28 27,2 27,3 (default §4.3)")
    ap.add_argument("--n-random-trials", type=int, default=5)
    args = ap.parse_args()

    if args.named:
        named = [tuple(int(x) for x in s.split(",")) for s in args.named]
    else:
        named = NAMED4

    cfg = load_cfg_from_ckpt(args.checkpoint, args.config)
    run(cfg, args.checkpoint, args.mode, named, args.device, args.out,
        args.n_random_trials)


if __name__ == "__main__":
    main()
