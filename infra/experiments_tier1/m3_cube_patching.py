"""M3 — variable-specific patching on cube_iql.

Tests whether L26.28's activation carries policy-decision information across
two cube_iql trajectories. Standard activation patching protocol:

  1. Sample N (s_clean, s_corrupt) state pairs (different observations).
  2. Run agent.pi forward on each → action mean μ_clean, μ_corrupt.
  3. Run agent.pi forward on s_corrupt with L26.28's W_O input slice
     replaced by the value captured during the s_clean forward.
  4. Get patched action mean μ_patched.
  5. Recovery R = mean cosine similarity (μ_patched, μ_clean)
                  / max(cos_sim(μ_patched, μ_clean) + cos_sim(μ_patched, μ_corrupt))

  R near 0.5 → patching has no effect on policy.
  R near 1.0 → patching transfers the policy decision (head carries decision).

Repeat for negative-control head L26.5 to get the matched baseline.

Usage on Modal: see launch_m3.py.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F


def install_capture_hook(o_proj, head: int, head_dim: int, store: dict):
    def hook(module, args):
        x = args[0]
        store["clean"] = x[..., head * head_dim:(head + 1) * head_dim].detach().clone()
        return None
    return o_proj.register_forward_pre_hook(hook)


def install_patch_hook(o_proj, head: int, head_dim: int, store: dict):
    def hook(module, args):
        x = args[0].clone()
        slot = x[..., head * head_dim:(head + 1) * head_dim]
        if store["clean"].shape != slot.shape:
            # Crop or pad — align on first batch & time dim.
            B = min(store["clean"].shape[0], slot.shape[0])
            T = min(store["clean"].shape[1], slot.shape[1])
            slot[:B, :T] = store["clean"][:B, :T]
        else:
            x[..., head * head_dim:(head + 1) * head_dim] = store["clean"]
        return (x,) + args[1:]
    return o_proj.register_forward_pre_hook(hook)


@torch.no_grad()
def run_patching(ckpt_path: str, n_pairs: int, head: int,
                 device: str = "cuda") -> dict:
    """Returns recovery statistics for one head."""
    from src.agents.gemma_iql import GemmaIQL, IQLConfig
    from src.tasks.ogbench_iql_dataset import OGBenchIQLDataset

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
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
    agent.eval()

    layer = agent.shared_gemma.layers[0]
    o_proj = layer.self_attn.o_proj
    head_dim = o_proj.in_features // 32

    # Sample states from dataset.
    import numpy as np
    rng = np.random.default_rng(42)
    n_states = 2 * n_pairs
    idxs = rng.choice(len(dataset), size=n_states, replace=False)
    obs_norm = (dataset.observations[idxs] - dataset.state_mean) / dataset.state_std
    states = torch.from_numpy(obs_norm.astype(np.float32)).to(device)
    g_norm = (dataset.goal - dataset.goal_mean) / dataset.goal_std
    goals = torch.from_numpy(g_norm.astype(np.float32)).to(device).unsqueeze(0).expand(n_states, -1)

    s_clean   = states[:n_pairs]
    s_corrupt = states[n_pairs:]
    g_clean   = goals[:n_pairs]
    g_corrupt = goals[n_pairs:]

    # 1. Run pi on clean states, capture L26.28 activation.
    store = {}
    h_cap = install_capture_hook(o_proj, head, head_dim, store)
    pi_clean   = agent.pi(s_clean, g_clean)
    h_cap.remove()
    mu_clean = pi_clean.base_dist.loc if hasattr(pi_clean, "base_dist") else pi_clean.loc

    # 2. Run pi on corrupt states (no patch).
    pi_corrupt = agent.pi(s_corrupt, g_corrupt)
    mu_corrupt = pi_corrupt.base_dist.loc if hasattr(pi_corrupt, "base_dist") else pi_corrupt.loc

    # 3. Run pi on corrupt states WITH patched L26.28 activation.
    h_patch = install_patch_hook(o_proj, head, head_dim, store)
    pi_patched = agent.pi(s_corrupt, g_corrupt)
    h_patch.remove()
    mu_patched = pi_patched.base_dist.loc if hasattr(pi_patched, "base_dist") else pi_patched.loc

    # 4. Cosine similarity per pair, then average.
    cos_pc = F.cosine_similarity(mu_patched, mu_clean,   dim=-1).mean().item()
    cos_pc_corr = F.cosine_similarity(mu_patched, mu_corrupt, dim=-1).mean().item()
    cos_clean_corr = F.cosine_similarity(mu_clean,  mu_corrupt, dim=-1).mean().item()

    # Recovery score: how much closer to clean than to corrupt.
    # 1.0 = full transfer (patched matches clean), 0.5 = no effect.
    # Normalized: R = sim(p,c)/(sim(p,c)+sim(p,co)) when both positive.
    R = cos_pc / (cos_pc + cos_pc_corr) if (cos_pc + cos_pc_corr) > 0 else 0.5

    # L2 distance recoveries (more robust than cosine for mean policy).
    d_clean   = (mu_patched - mu_clean).norm(dim=-1).mean().item()
    d_corrupt = (mu_patched - mu_corrupt).norm(dim=-1).mean().item()
    R_l2 = d_corrupt / (d_clean + d_corrupt) if (d_clean + d_corrupt) > 0 else 0.5

    return {
        "head": head,
        "n_pairs": n_pairs,
        "cos_patched_clean":   cos_pc,
        "cos_patched_corrupt": cos_pc_corr,
        "cos_clean_corrupt":   cos_clean_corr,
        "R_cos":               R,
        "d_patched_clean":     d_clean,
        "d_patched_corrupt":   d_corrupt,
        "R_l2":                R_l2,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt",    required=True)
    ap.add_argument("--head",    type=int, required=True)
    ap.add_argument("--n-pairs", type=int, default=200)
    ap.add_argument("--out",     required=True)
    args = ap.parse_args()
    t0 = time.time()
    out = run_patching(args.ckpt, args.n_pairs, args.head, "cuda")
    out["wall_s"] = time.time() - t0
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
