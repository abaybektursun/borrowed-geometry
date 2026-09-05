"""Embedding teachers: frozen Gemma + different input/output wiring per condition.

Two teacher variants for Distill-Embed, chosen by `mode` flag:

- mode="ds": for DS-PROC / DS-MSE. Trainable factored input-encoder → frozen
  GemmaSlice → return per-layer hidden states for aux loss. No trainable
  output head (teacher never produces an InfoNCE-target embedding here;
  aux loss uses per-layer hiddens directly). Input-encoder runs under
  gradient so it can be supervised by *student*'s aux backprop — but to
  avoid the basin-collapse pathology (teacher drifting to trivialise the
  student's aux match), we wrap the teacher forward in ``torch.no_grad()``
  from the caller side. Teacher hidden states are therefore *fixed targets*
  per step (derived from current teacher weights, but not gradient sinks).
  Combined with the teacher starting frozen (params set ``requires_grad=False``
  below), teacher never updates in DS mode.

- mode="a7": for the A7-Gemma baseline. Gemma's own pretrained embed_tokens
  (frozen, loaded from the 31B checkpoint) → frozen GemmaSlice → mean_pool
  → trainable 5376→out_dim linear head. The linear head is the only
  trainable piece; InfoNCE gradient flows only into it. Memory-safe
  because Gemma forward can run under ``torch.no_grad()``.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn
from torch import Tensor

from .backbone import GemmaSlice


def _load_gemma_embed_tokens(model_dir: str) -> nn.Embedding:
    """Load Gemma 4 31B's `model.language_model.embed_tokens.weight` frozen.

    Returns an `nn.Embedding` with the pretrained matrix, `requires_grad=False`
    and `bf16` to bound memory (~2.8 GiB for 262k × 5376).
    """
    from safetensors.torch import load_file

    idx_path = Path(model_dir) / "model.safetensors.index.json"
    wmap: dict[str, str] = json.loads(idx_path.read_text())["weight_map"]
    target_key = "model.language_model.embed_tokens.weight"
    if target_key not in wmap:
        raise KeyError(f"{target_key} not in weight map; keys sample={list(wmap.keys())[:5]}")
    shard = wmap[target_key]
    full = load_file(str(Path(model_dir) / shard))
    W = full[target_key]  # [vocab, hidden]
    V, H = W.shape
    emb = nn.Embedding(V, H)
    with torch.no_grad():
        emb.weight.copy_(W)
    emb.weight.data = emb.weight.data.to(torch.bfloat16)
    emb.weight.requires_grad_(False)
    return emb


class EmbedTeacher(nn.Module):
    """Frozen-Gemma text teacher for DS-* aux loss and A7-Gemma inference."""

    def __init__(
        self,
        mode: str,  # "ds" or "a7"
        vocab_size: int,
        start: int, end: int,
        model_dir: str,
        stats_path: str | None = None,
        out_dim: int = 768,
        max_len: int = 128,
        bottleneck: int = 64,
    ):
        super().__init__()
        assert mode in ("ds", "a7"), mode
        self.mode = mode
        self.gemma = GemmaSlice(start=start, end=end, model_dir=model_dir)
        H = self.gemma.hidden_dim
        self.hidden_dim = H
        self.n_layers = len(self.gemma.layer_idxs)
        self.max_len = max_len

        # Both modes use Gemma's pretrained embed_tokens (frozen, bf16).
        # For DS this produces semantically meaningful per-layer hidden states
        # as fixed aux targets; for A7 it provides the natural inference path.
        self.tok_embed = _load_gemma_embed_tokens(model_dir)
        self.stats_matcher = None

        if mode == "ds":
            self.out_proj = None
            # Freeze everything in DS mode — teacher is a fixed aux target.
            for p in self.parameters():
                p.requires_grad_(False)
        elif mode == "a7":
            self.out_proj = nn.Linear(H, out_dim)

    def _embed(self, ids: Tensor) -> Tensor:
        B, T = ids.shape
        if T > self.max_len:
            raise ValueError(f"teacher input len {T} > max_len {self.max_len}")
        return self.tok_embed(ids).float()

    def _mean_pool(self, h: Tensor, attn_mask: Tensor) -> Tensor:
        m = attn_mask.unsqueeze(-1).to(h.dtype)
        return (h * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)

    def _run_gemma(self, ids: Tensor, attn_mask: Tensor) -> list[Tensor]:
        x = self._embed(ids)
        if self.stats_matcher is not None:
            x = self.stats_matcher(x)
        per_layer = self.gemma(x, return_intermediates=True)
        return [h.float() for h in per_layer]

    # ---- public API ----

    @torch.no_grad()
    def hints_only(self, ids: Tensor, attn_mask: Tensor) -> list[Tensor]:
        """DS mode: return per-layer hidden states as fixed aux targets."""
        assert self.mode == "ds"
        return self._run_gemma(ids, attn_mask)

    def encode(self, ids: Tensor, attn_mask: Tensor) -> Tensor:
        """A7 mode: pooled embedding for InfoNCE. Gemma runs no_grad; only
        out_proj learns."""
        assert self.mode == "a7"
        with torch.no_grad():
            per_layer = self._run_gemma(ids, attn_mask)
            pooled = self._mean_pool(per_layer[-1], attn_mask)
        return self.out_proj(pooled)
