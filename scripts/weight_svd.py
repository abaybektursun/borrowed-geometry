"""Weight SVD analysis: decompose frozen attention weight matrices, test low-rank approximations.

Usage:
  python scripts/weight_svd.py \
    --config configs/A7_copy_s42.yaml \
    --checkpoint results/A7_no_ntm/copy/42/checkpoint.pt \
    --device cuda \
    --out results/weight_svd/copy_s42.json

For each layer in the frozen Gemma slice, decomposes Q, K, V, O projection
matrices via SVD. Records singular value spectra. Then tests low-rank
approximations (replacing full weight with rank-k truncated SVD) and
measures task performance at each rank.

This reveals the effective dimensionality of the frozen computation:
if rank-16 preserves 95% of performance, only 16 directions matter.
"""
import argparse
import json
import time
from pathlib import Path

import torch
import yaml


def build_model_from_config(cfg: dict, device: str):
    from src.train import build_model, build_task
    model = build_model(cfg).to(device)
    return model, build_task(cfg)


def load_checkpoint(model, ckpt_path: str):
    ckpt = torch.load(ckpt_path, weights_only=False, map_location="cpu")
    trainable = ckpt["trainable"]
    current = model.state_dict()
    for k, v in trainable.items():
        current[k] = v
    model.load_state_dict(current)
    print(f"Loaded checkpoint from {ckpt_path} (step {ckpt.get('step', '?')})")


@torch.no_grad()
def eval_bit_err(model, task, lengths, batch_size, samples_per_length, device, seed_base):
    from src.train import evaluate
    errs, _ = evaluate(model, task, lengths, batch_size, samples_per_length, device, seed_base)
    return {str(k): v for k, v in errs.items()}


def _effective_rank(spectrum, threshold=0.9):
    """Find smallest k where top-k singular values capture `threshold` of total energy."""
    total = sum(s * s for s in spectrum)
    cumsum = 0.0
    for i, s in enumerate(spectrum):
        cumsum += s * s
        if cumsum / total >= threshold:
            return i + 1
    return len(spectrum)


def get_projection_matrices(layer):
    """Extract Q, K, V, O weight matrices from a Gemma4TextDecoderLayer.
    Gemma4 full_attention layers have v_proj=None (k_eq_v), so skip V."""
    attn = layer.self_attn
    matrices = {
        "q_proj": attn.q_proj.weight.data.float(),
        "k_proj": attn.k_proj.weight.data.float(),
        "o_proj": attn.o_proj.weight.data.float(),
    }
    if attn.v_proj is not None:
        matrices["v_proj"] = attn.v_proj.weight.data.float()
    return matrices


def svd_spectrum(W):
    """Compute singular values of weight matrix W."""
    U, S, Vh = torch.linalg.svd(W, full_matrices=False)
    return S.cpu().tolist()


def low_rank_replace(layer, proj_name, rank, device):
    """Replace a projection matrix with its rank-k SVD approximation.
    Returns the original weight for later restoration."""
    attn = layer.self_attn
    proj = getattr(attn, proj_name)
    W = proj.weight.data.float()
    original = W.clone()

    U, S, Vh = torch.linalg.svd(W, full_matrices=False)
    # Truncate to rank k
    U_k = U[:, :rank]
    S_k = S[:rank]
    Vh_k = Vh[:rank, :]
    W_approx = (U_k * S_k.unsqueeze(0)) @ Vh_k

    proj.weight.data.copy_(W_approx.to(proj.weight.dtype))
    return original


def restore_weight(layer, proj_name, original):
    """Restore original weight after low-rank experiment."""
    attn = layer.self_attn
    proj = getattr(attn, proj_name)
    proj.weight.data.copy_(original.to(proj.weight.dtype))


def run_svd_analysis(cfg: dict, ckpt_path: str, device: str, out_path: str):
    model, task = build_model_from_config(cfg, device)
    load_checkpoint(model, ckpt_path)
    model.eval()

    train_cfg = cfg["train"]
    eval_lengths = train_cfg["eval_lengths"]
    eval_bs = train_cfg["eval_batch_size"]
    eval_samples = train_cfg["eval_samples_per_length"]
    seed = cfg["seed"]

    backbone = model.backbone
    layer_idxs = backbone.layer_idxs
    num_layers = len(backbone.layers)

    # Baseline
    print("=== Baseline ===")
    t0 = time.time()
    baseline = eval_bit_err(model, task, eval_lengths, eval_bs, eval_samples, device, seed)
    print(f"Baseline: {baseline}  ({time.time()-t0:.1f}s)")

    results = {
        "config": cfg["ablation"],
        "checkpoint": ckpt_path,
        "task": cfg.get("task", {}).get("name", "copy"),
        "seed": seed,
        "eval_lengths": eval_lengths,
        "layer_idxs": layer_idxs,
        "baseline": baseline,
        "spectra": {},
        "low_rank": [],
    }

    # Phase 1: Record SVD spectra for all projection matrices
    print("\n=== SVD Spectra ===")
    proj_names = ["q_proj", "k_proj", "v_proj", "o_proj"]
    for layer_pos in range(num_layers):
        layer = backbone.layers[layer_pos]
        layer_idx = layer_idxs[layer_pos]
        matrices = get_projection_matrices(layer)
        results["spectra"][str(layer_idx)] = {}
        for name, W in matrices.items():
            spectrum = svd_spectrum(W)
            results["spectra"][str(layer_idx)][name] = {
                "shape": list(W.shape),
                "singular_values": spectrum,
                "rank": len(spectrum),
                "effective_rank_90": _effective_rank(spectrum, 0.9),
            }
            print(f"  L{layer_idx} {name}: shape={list(W.shape)}, "
                  f"S[0]={spectrum[0]:.4f}, S[-1]={spectrum[-1]:.6f}, "
                  f"ratio={spectrum[0]/spectrum[-1]:.0f}x")

    # Phase 2: Low-rank approximation experiments
    ranks_to_test = [1, 2, 4, 8, 16, 32, 64, 128, 256]
    print("\n=== Low-Rank Approximation ===")

    # Test o_proj only (most interpretable — directly controls head mixing)
    for layer_pos in range(num_layers):
        layer = backbone.layers[layer_pos]
        layer_idx = layer_idxs[layer_pos]

        for rank in ranks_to_test:
            # Check if rank exceeds matrix dimensions
            W = layer.self_attn.o_proj.weight.data
            max_rank = min(W.shape)
            if rank > max_rank:
                continue

            original = low_rank_replace(layer, "o_proj", rank, device)
            t0 = time.time()
            errs = eval_bit_err(model, task, eval_lengths, eval_bs, eval_samples, device, seed)
            dt = time.time() - t0
            restore_weight(layer, "o_proj", original)

            impact = {k: errs[k] - baseline[k] for k in errs}
            results["low_rank"].append({
                "layer_idx": layer_idx,
                "proj": "o_proj",
                "rank": rank,
                "bit_err": errs,
                "impact": impact,
            })

            key_len = str(eval_lengths[2]) if len(eval_lengths) > 2 else str(eval_lengths[0])
            print(f"  L{layer_idx} o_proj rank={rank:4d}: "
                  f"L{key_len}={errs[key_len]:.4f} (Δ={impact[key_len]:+.4f})  {dt:.1f}s")

    # Save
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nWrote {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    run_svd_analysis(cfg, args.checkpoint, args.device, args.out)


if __name__ == "__main__":
    main()
