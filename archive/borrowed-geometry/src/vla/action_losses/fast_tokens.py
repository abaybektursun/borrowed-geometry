"""FAST+ discrete action tokenizer + parallel CE head.

Pi's FAST+ tokenizer (`physical-intelligence/fast` on HF) compresses an action
chunk into a short sequence of discrete tokens via DCT + BPE. Pi's π0-FAST
trains autoregressively on these tokens; for the floor we use a simpler
parallel head — predict all T_max token positions in one shot.

Two modules in this file:
    FASTTokenizer    — thin wrapper over the HF AutoProcessor. Handles
                       per-chunk encode/decode + padding to T_max.
    FASTTokenHead    — features → [T_max, vocab] logits. CE loss per position;
                       sample = argmax / temperature sampling per position.

For autoregressive AR (π0-FAST recipe) — add a small transformer body that
conditions on previously emitted tokens. Not in this file; the parallel
variant is the baseline.
"""
from __future__ import annotations

from typing import Iterable

import numpy as np
import torch
import torch.nn as nn


class FASTTokenizer:
    """HF AutoProcessor wrapper for physical-intelligence/fast.

    Lazy-loads on first use so importing this module costs nothing if FAST+
    is not the chosen loss. Caches encoded sequences so we don't re-tokenize
    every epoch — encoding involves an SVD-style DCT and is not free.
    """

    HF_MODEL_ID = "physical-intelligence/fast"

    def __init__(self, max_length: int = 32):
        from transformers import AutoProcessor
        self.processor = AutoProcessor.from_pretrained(
            self.HF_MODEL_ID, trust_remote_code=True,
        )
        self.tokenizer = getattr(self.processor, "tokenizer", self.processor)
        self.max_length = max_length
        self.pad_id = self.tokenizer.pad_token_id
        if self.pad_id is None:
            # Some tokenizers leave pad unset — fall back to eos
            self.pad_id = self.tokenizer.eos_token_id
        self.vocab_size = len(self.tokenizer)
        print(f"[fast] tokenizer loaded vocab={self.vocab_size} max_len={max_length}")

    def encode(self, action_chunks: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        """[N, H, 7] action chunks → ([N, T_max] token_ids, [N, T_max] mask).

        Pad to T_max with pad_id. Returns ids + valid mask (True = real token).
        """
        N = action_chunks.shape[0]
        all_ids = torch.full((N, self.max_length), self.pad_id, dtype=torch.long)
        masks = torch.zeros((N, self.max_length), dtype=torch.bool)
        # HF FAST+ processor expects a list of [H, action_dim] arrays.
        encoded = self.processor(action_chunks.tolist())
        # `encoded` is a list-of-lists of ints (one per chunk).
        for i, ids in enumerate(encoded):
            T = min(len(ids), self.max_length)
            all_ids[i, :T] = torch.tensor(ids[:T], dtype=torch.long)
            masks[i, :T] = True
        return all_ids, masks

    def decode(self, token_ids: torch.Tensor, action_horizon: int,
               action_dim: int = 7) -> np.ndarray:
        """[N, T_max] ids → [N, H, action_dim] action chunks. Pad ids ignored."""
        ids_list = []
        for row in token_ids.cpu().tolist():
            # Strip pad tokens.
            stripped = [t for t in row if t != self.pad_id]
            ids_list.append(stripped)
        decoded = self.processor.decode(
            ids_list, time_horizon=action_horizon, action_dim=action_dim,
        )
        return np.asarray(decoded, dtype=np.float32)


class FASTTokenHead(nn.Module):
    """Single-shot CE head over FAST+ token sequence (parallel, NOT AR).

    features [B, F] → MLP → [B, T_max * vocab] → reshape → [B, T_max, vocab].
    Per-position CE with token-padding mask. Decoder uses argmax (greedy).

    Param count at vocab=2048, T_max=32, hidden=1024:
        Linear(F → hidden)         feature_dim * 1024
        Linear(hidden → T_max·V)   1024 * 32 * 2048 = 67M
    Most cost is in the output projection. For lower-budget variants reduce
    T_max or use a tied projection.
    """

    def __init__(
        self,
        feature_dim: int,
        action_horizon: int,
        action_dim: int = 7,
        vocab_size: int = 2048,
        max_tokens: int = 32,
        hidden_dim: int = 1024,
        tokenizer: FASTTokenizer | None = None,
    ):
        super().__init__()
        self.action_horizon = action_horizon
        self.action_dim = action_dim
        self.vocab_size = vocab_size
        self.max_tokens = max_tokens
        self.tokenizer = tokenizer
        self.body = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.out_proj = nn.Linear(hidden_dim, max_tokens * vocab_size)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """[B, F] → [B, T_max, vocab]"""
        B = features.size(0)
        h = self.body(features)
        flat = self.out_proj(h)
        return flat.view(B, self.max_tokens, self.vocab_size)

    def training_loss(
        self,
        features: torch.Tensor,    # [B, F]
        target_ids: torch.Tensor,  # [B, T_max] long
        target_mask: torch.Tensor, # [B, T_max] bool, True = valid token
    ) -> torch.Tensor:
        logits = self.forward(features)                        # [B, T_max, V]
        loss = nn.functional.cross_entropy(
            logits.permute(0, 2, 1),                            # [B, V, T_max]
            target_ids,
            reduction="none",
        )                                                       # [B, T_max]
        # Mask padding positions
        mask = target_mask.float()
        return (loss * mask).sum() / mask.sum().clamp(min=1.0)

    @torch.no_grad()
    def sample(self, features: torch.Tensor) -> torch.Tensor:
        """[B, F] → [B, T_max] greedy token ids. Caller decodes via tokenizer."""
        logits = self.forward(features)
        return logits.argmax(dim=-1)


def probe_fast_tokenizer() -> dict:
    """Smoke check: load FAST+ tokenizer, encode/decode a dummy chunk.

    Run from a Modal function before committing to FAST+ training. Returns
    a dict with vocab size + a roundtrip example.
    """
    tok = FASTTokenizer(max_length=32)
    rng = np.random.default_rng(0)
    chunk = rng.uniform(-0.5, 0.5, size=(2, 10, 7)).astype(np.float32)
    ids, mask = tok.encode(chunk)
    decoded = tok.decode(ids, action_horizon=10, action_dim=7)
    return {
        "vocab_size": tok.vocab_size,
        "max_length": tok.max_length,
        "encoded_shape": list(ids.shape),
        "valid_token_counts": mask.sum(dim=1).tolist(),
        "decoded_shape": list(decoded.shape),
        "roundtrip_l2_per_chunk": ((decoded - chunk) ** 2).mean(axis=(1, 2)).tolist(),
    }
