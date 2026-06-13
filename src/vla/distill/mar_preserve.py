"""Clean-room MAR (manifold-aligned regularization) preserve loss.

Reimplements the Gram-matrix preservation term from MPS-Tuning
(Chen et al., "Preserve and Sculpt", arXiv:2508.12877) from the published
equations only — NOT vendored from their GPL-3.0 code. The method (matching
L2-normalized Gram matrices) is not copyrightable; this is our own code.

Anchors a tuned policy's representation geometry to a frozen reference:
  global Gram [N, N]   — sample-to-sample cosine structure (pooled feature)
  local  Gram [N, M, M] — token-to-token cosine structure within each sample

GW grounding (paper Thm 1): the Gram-L1 is an upper bound on the p-order
Gromov-Wasserstein distance between the frozen and tuned manifolds, so
minimizing it bounds geometric distortion.

L1 with reduction="mean" gives exactly the spec normalizations:
  global mean over N*N   = (1/N^2) * sum_ij |S_ij - S'_ij|
  local  mean over N*M*M = (1/N) * (1/M^2) * sum_i sum_kl |Sin - Sin'|
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def gram_global(z: torch.Tensor) -> torch.Tensor:
    """z: [N, d] pooled feature -> [N, N] cosine-Gram."""
    z = F.normalize(z, dim=-1)
    return z @ z.transpose(0, 1)


def gram_local(tok: torch.Tensor) -> torch.Tensor:
    """tok: [N, M, d] token features -> [N, M, M] per-sample cosine-Gram."""
    tok = F.normalize(tok, dim=-1)
    return torch.matmul(tok, tok.transpose(1, 2))


def mar_preserve_loss(
    pooled_frozen: torch.Tensor,
    pooled_tuned: torch.Tensor,
    tok_frozen: torch.Tensor,
    tok_tuned: torch.Tensor,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """Returns (L_global + L_local, (L_global, L_local)). Frozen tensors carry
    no grad; the gradient flows through the tuned tensors only."""
    l_global = F.l1_loss(gram_global(pooled_frozen), gram_global(pooled_tuned))
    l_local = F.l1_loss(gram_local(tok_frozen), gram_local(tok_tuned))
    return l_global + l_local, (l_global.detach(), l_local.detach())
