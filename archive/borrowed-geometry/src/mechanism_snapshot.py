"""End-of-training mechanism snapshot — captures one calibration batch
through the trained model with both activations (per layer) and attention
weights (per layer × head) preserved.

This is the ONE expensive-but-once capture: ~5-10 MB per Phase-1 run.
Skip on Phase 2 (the parent Phase-1 already has it; ES doesn't add info).

Used downstream for §3 mechanism analysis: head-attribution scoring,
SVD on hidden states, text-probe similarity.

See research/2026-04-27_naming_convention.md §2:
    runs/{run_id}/mechanism_snapshot.npz
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .models.gemma_decision_transformer import GemmaDecisionTransformer
from .tasks.ogbench_dataset import OGBenchTrajectoryDataset


@torch.no_grad()
def capture_mechanism_snapshot(
    model: GemmaDecisionTransformer,
    dataset: OGBenchTrajectoryDataset,
    *,
    out_path: Path,
    run_id: str,
    batch_size: int = 8,
    device: str = "cuda",
) -> None:
    """One forward pass with eager attention; persist activations + attention.

    File layout (all bf16-quantizable but kept fp32 for convenience):
      activations[layer, B, T, H]  fp32   per-layer hidden states
      attention[layer, B, heads, T, T]  fp32   per-layer self-attn weights
      ids[B]   int     dataset window indices used (reproducibility)
      run_id   str
    """
    model.eval()

    # Sample a fixed-seed batch from the dataset.
    rng = np.random.default_rng(0)
    indices = rng.choice(len(dataset), size=batch_size, replace=False)
    batch = [dataset[int(i)] for i in indices]

    states = torch.stack([b["states"] for b in batch]).to(device)         # [B, K, S]
    actions = torch.stack([b["actions"] for b in batch]).to(device)        # [B, K, A]
    rtg = torch.stack([b["returns_to_go"] for b in batch]).to(device)      # [B, K, 1]

    # Build the same interleaved input the DT computes internally — but we
    # need to capture per-layer outputs from the slice. We replicate the
    # interleaving here, then call ``model.gemma.forward(... return_intermediates=True)``
    # via a temporary monkey-patch (already supported in GemmaSlice.forward).
    B, K = states.shape[:2]
    H = model.gemma.hidden_dim

    r_tokens = model.r_embed(rtg)
    s_tokens = model.s_embed(states)
    a_tokens = model.a_embed(actions)
    tokens = torch.stack([r_tokens, s_tokens, a_tokens], dim=2).reshape(B, 3 * K, H)
    pos = torch.arange(3 * K, device=device)
    tokens = tokens + model.pos_embed(pos)
    tokens = model.embed_ln(tokens)
    tokens = model.stats_matcher(tokens)

    # Per-layer activations.
    intermediates = model.gemma.forward(tokens.float(), return_intermediates=True)
    activations = torch.stack(intermediates, dim=0).float().cpu().numpy()  # [L, B, T, H]

    # Per-layer attention weights via the existing eager-attention path.
    attn_dict = model.gemma.forward_with_attention(tokens.float())
    layer_idxs = sorted(attn_dict.keys())
    attention = np.stack(
        [attn_dict[i].float().cpu().numpy() for i in layer_idxs],
        axis=0,
    )  # [L, B, heads, T, T]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        run_id=run_id,
        layer_idxs=np.asarray(layer_idxs, dtype=np.int32),
        activations=activations,
        attention=attention,
        sample_indices=np.asarray(indices, dtype=np.int64),
        batch_size=int(batch_size),
        context_length=int(K),
        hidden_dim=int(H),
    )
    model.train()
