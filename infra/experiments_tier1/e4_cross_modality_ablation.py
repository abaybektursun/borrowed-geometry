"""E4 — cross-modality head ablation: validates §8 prediction P1.

Two task families:
  cube_iql   — OGBench cube-double-play-task1, GemmaIQL agent (single layer L26)
  walker_dt  — D4RL Walker2d-medium-v2, Gemma Decision Transformer (L24-29)

For each task, zero one head's W_O slot in the frozen Gemma slice and measure
performance (success rate / normalized score). Compare to baseline (no
ablation) and negative-control heads.

Predictions:
  cube_iql + zero L26.28 → collapse predicted (L26 recruited + L26.28 named)
  walker_dt + zero L26.28 → null predicted (Walker2d recruits L24 outside named triple)

Usage:
    python -m infra.experiments_tier1.e4_cross_modality_ablation \
        --task     walker_dt \
        --ckpt     /vol/data/runs/walker2d-medium-v2/s42/best.pt \
        --kill     27,28 \
        --n-eps    30 \
        --out      results/tier1/e4_walker_L27.28.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch


# §4.3 named cross-measurement heads (paper-level table).
NAMED4 = [(27, 28), (26, 28), (27, 2), (27, 3)]


def build_head_mask(layer_idxs: list[int], heads_per_layer: int = 32,
                    kill: list[tuple[int, int]] | None = None) -> np.ndarray:
    """[num_layers * heads_per_layer] bool: True = keep, False = kill."""
    mask = np.ones(len(layer_idxs) * heads_per_layer, dtype=bool)
    if not kill:
        return mask
    for layer_idx, h in kill:
        if layer_idx not in layer_idxs:
            raise ValueError(f"layer {layer_idx} not in slice {layer_idxs}")
        layer_pos = layer_idxs.index(layer_idx)
        mask[layer_pos * heads_per_layer + h] = False
    return mask


def install_head_mask_hooks_perlayer(gemma_slice, head_mask_global: np.ndarray):
    """Per-layer-aware version of `src.ablation_eval.install_head_mask_hooks`.

    src.ablation_eval reads head_dim from the FIRST layer only and applies the
    same gate to every layer. This breaks on Gemma slices that mix sliding
    (head_dim=256) and global/full (head_dim=512) attention layers — e.g.
    L25-L29 has L29 global, L25-L28 sliding. The misshaped gate triggers a
    runtime tensor-shape mismatch on the global layer.

    Here each layer gets a gate computed from ITS OWN o_proj.in_features.
    """
    import torch

    handles = []
    layers = gemma_slice.layers
    n_layers = len(layers)
    heads_per_layer = 32  # Gemma 4: num_attention_heads constant across layers

    if head_mask_global.shape != (n_layers * heads_per_layer,):
        raise ValueError(
            f"head_mask_global shape {head_mask_global.shape} != "
            f"({n_layers * heads_per_layer},)"
        )

    for layer_pos, layer in enumerate(layers):
        o_proj = layer.self_attn.o_proj
        in_features = o_proj.in_features
        if in_features % heads_per_layer != 0:
            raise ValueError(
                f"layer {layer_pos}: o_proj.in_features {in_features} "
                f"not divisible by {heads_per_layer}"
            )
        head_dim = in_features // heads_per_layer

        per_layer_keep = head_mask_global[
            layer_pos * heads_per_layer : (layer_pos + 1) * heads_per_layer
        ]
        gate = np.repeat(per_layer_keep.astype(np.float32), head_dim)
        gate_tensor = torch.from_numpy(gate)

        def _hook(_mod, args, _gate=gate_tensor):
            x = args[0]
            g = _gate.to(device=x.device, dtype=x.dtype)
            return (x * g,) + args[1:]

        handles.append(o_proj.register_forward_pre_hook(_hook))

    return handles


# ---------- Walker2d Decision Transformer ----------

def run_walker_dt(ckpt_path: str, kill_heads: list[tuple[int, int]],
                  n_episodes: int, device: str) -> dict:
    """Walker2d D4RL DT eval with optional head-mask ablation.

    cfg structure (per configs/GemmaDT_walker2d_medium_s42.yaml):
        env.name      = "walker2d"             (env base)
        env.dataset   = "walker2d-medium-v2"   (D4RL dataset name)
        data_dir      = "data/d4rl"            (HDF5 dir)
        target_return = 5000
    """
    from infra.experiments_tier1.e4_cross_modality_ablation import install_head_mask_hooks_perlayer as install_head_mask_hooks
    from src.train_d4rl import evaluate_online, TARGET_RETURNS
    from src.models.gemma_decision_transformer import GemmaDecisionTransformer
    from src.tasks.d4rl_dataset import D4RLTrajectoryDataset, download_d4rl_dataset

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]

    # Resolve dataset path the same way train_d4rl does.
    data_dir = cfg.get("data_dir", "data/d4rl")
    data_path = download_d4rl_dataset(cfg["env"]["dataset"], data_dir)

    dataset = D4RLTrajectoryDataset(
        data_path=data_path,
        context_length=cfg.get("context_length", 20),
    )

    model = GemmaDecisionTransformer(
        state_dim=dataset.state_dim,
        action_dim=dataset.action_dim,
        context_length=cfg.get("context_length", 20),
        gemma_start=cfg["backbone"]["start"],
        gemma_end=cfg["backbone"]["end"],
        model_dir=cfg["backbone"]["model_dir"],
        stats_path=cfg["stats_matcher"]["path"],
    ).to(device)

    own = dict(model.named_parameters())
    for name, tensor in ckpt["trainable"].items():
        own[name].data.copy_(tensor.to(device))

    layer_idxs = list(range(cfg["backbone"]["start"], cfg["backbone"]["end"] + 1))
    mask = build_head_mask(layer_idxs, kill=kill_heads)
    handles = install_head_mask_hooks(model.gemma, mask) if kill_heads else []

    env_base      = cfg["env"]["name"].lower()             # already env base
    target_return = float(cfg.get("target_return", TARGET_RETURNS[env_base]))
    max_ep_len    = int(cfg.get("max_ep_len", 1000))

    raw = evaluate_online(
        model=model,
        env_name=env_base,
        target_return=target_return,
        state_mean=dataset.state_mean,
        state_std=dataset.state_std,
        num_episodes=n_episodes,
        device=device,
        context_length=cfg.get("context_length", 20),
        max_ep_len=max_ep_len,
    )

    for h in handles:
        h.remove()

    return {
        "mean_return":   raw["mean_return"],
        "norm_score":    raw["mean_normalized"],
        "n_episodes":    n_episodes,
        "kill_heads":    list(kill_heads),
        "raw_returns":   raw["all_returns"],
    }


# ---------- OGBench cube-task1 IQL ----------

def run_cube_iql(ckpt_path: str, kill_heads: list[tuple[int, int]],
                 n_episodes: int, device: str) -> dict:
    """OGBench cube-double-play-task1 IQL eval with head-mask ablation."""
    from infra.experiments_tier1.e4_cross_modality_ablation import install_head_mask_hooks_perlayer as install_head_mask_hooks
    from src.train_iql_ogbench import evaluate_iql
    from src.agents.gemma_iql import GemmaIQL, IQLConfig
    from src.tasks.ogbench_iql_dataset import OGBenchIQLDataset

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]

    # Build dataset for env handle + state/goal stats.
    dataset = OGBenchIQLDataset(cfg["env"]["dataset"])

    iql_cfg = IQLConfig(
        expectile=cfg["train"].get("expectile", 0.9),
        discount=cfg["train"].get("discount", 0.99),
        tau=cfg["train"].get("tau", 0.005),
        alpha=cfg["train"].get("awr_alpha", 3.0),
        randomize_gemma=cfg["train"].get("randomize_gemma", False),
    )
    agent = GemmaIQL(
        state_dim=dataset.state_dim,
        action_dim=dataset.action_dim,
        goal_dim=dataset.goal_dim,
        cfg=iql_cfg,
        gemma_start=cfg["backbone"]["start"],
        gemma_end=cfg["backbone"]["end"],
        model_dir=cfg["backbone"]["model_dir"],
        stats_path=cfg["stats_matcher"]["path"],
    ).to(device)

    own = dict(agent.named_parameters())
    for name, tensor in ckpt["trainable"].items():
        own[name].data.copy_(tensor.to(device))

    layer_idxs = list(range(cfg["backbone"]["start"], cfg["backbone"]["end"] + 1))
    mask = build_head_mask(layer_idxs, kill=kill_heads)
    # GemmaIQL holds the slice as `agent.shared_gemma`.
    handles = install_head_mask_hooks(agent.shared_gemma, mask) if kill_heads else []

    result = evaluate_iql(
        agent, dataset.env,
        dataset.state_mean, dataset.state_std,
        dataset.goal_mean, dataset.goal_std, dataset.goal,
        num_episodes=n_episodes,
        max_ep_len=cfg.get("max_ep_len", 1000),
        device=device,
    )

    for h in handles:
        h.remove()

    return {
        "success_rate":   result["success_rate"],     # percent (0-100)
        "success_std":    result["success_std"],
        "mean_return":    result["mean_return"],
        "n_episodes":     n_episodes,
        "kill_heads":     list(kill_heads),
        "all_successes":  result["all_successes"],
    }


# ---------- dispatch ----------

def run(task: str, ckpt_path: str, kill_heads: list[tuple[int, int]],
        n_episodes: int, device: str, out_path: str):
    t0 = time.time()
    if task == "walker_dt":
        res = run_walker_dt(ckpt_path, kill_heads, n_episodes, device)
    elif task == "cube_iql":
        res = run_cube_iql(ckpt_path, kill_heads, n_episodes, device)
    else:
        raise ValueError(f"unknown task {task}")
    res["task"] = task
    res["checkpoint"] = ckpt_path
    res["wall_s"] = time.time() - t0

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2, default=float))
    print(json.dumps(res, indent=2, default=float))
    print(f"Wrote {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task",   required=True, choices=["walker_dt", "cube_iql"])
    ap.add_argument("--ckpt",   required=True)
    ap.add_argument("--kill",   nargs="*", default=[],
                    help="(L,h) tuples like 27,28 26,28; empty = baseline.")
    ap.add_argument("--n-eps",  type=int, default=30)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out",    required=True)
    args = ap.parse_args()

    kill = [tuple(int(x) for x in s.split(",")) for s in args.kill]
    run(args.task, args.ckpt, kill, args.n_eps, args.device, args.out)


if __name__ == "__main__":
    main()
