"""50M-param bi-directional text encoder with factored embedding and hint outputs.

Architecture (Distill-Embed, exp/distill-embed):

    token_ids [B, T]
        -> factored_embed  (256k -> 64 -> 384)
        -> 6x pre-LN TransformerEncoderLayer (bidirectional, attn_mask-aware)
        -> mean-pool (attention-mask weighted) over T
        -> linear 384 -> 768  (public embedding dim)

Per-layer hidden states are exposed via ``forward_with_hints`` for the aux
distillation loss that aligns with Gemma L24..L29.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor


class FactoredEmbedding(nn.Module):
    """vocab → bottleneck → hidden. Keeps trainable params small at 256k vocab.

    E = E_low @ E_up, where E_low is [V, r] and E_up is [r, D]. A token lookup
    becomes lookup(E_low) then matmul by E_up. Param count: V*r + r*D.
    """

    def __init__(self, vocab_size: int, bottleneck: int, hidden_dim: int):
        super().__init__()
        self.vocab_size = vocab_size
        self.bottleneck = bottleneck
        self.hidden_dim = hidden_dim
        self.embed_low = nn.Embedding(vocab_size, bottleneck)
        self.embed_up = nn.Linear(bottleneck, hidden_dim, bias=False)
        # Kaiming init — factored layer depth = 1 post-lookup.
        nn.init.normal_(self.embed_low.weight, std=0.02)
        nn.init.normal_(self.embed_up.weight, std=0.02)

    def forward(self, token_ids: Tensor) -> Tensor:
        # [B, T] -> [B, T, r] -> [B, T, D]
        return self.embed_up(self.embed_low(token_ids))


class EmbedStudent(nn.Module):
    """6L pre-LN bi-directional transformer + mean-pool + linear proj.

    Args:
        vocab_size: tokenizer vocabulary size (256000 for Gemma 4).
        bottleneck: factored-embed inner rank (64).
        hidden_dim: model width (384).
        n_layers: encoder depth (6).
        n_heads: attention heads (6, head_dim=64).
        mlp_dim: FFN inner dim (1536).
        out_dim: public embedding dim (768).
        max_len: positional embedding length (256).
    """

    def __init__(
        self,
        vocab_size: int = 256000,
        bottleneck: int = 64,
        hidden_dim: int = 384,
        n_layers: int = 6,
        n_heads: int = 6,
        mlp_dim: int = 1536,
        out_dim: int = 768,
        max_len: int = 256,
    ):
        super().__init__()
        assert hidden_dim % n_heads == 0
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.out_dim = out_dim
        self.max_len = max_len

        self.embed = FactoredEmbedding(vocab_size, bottleneck, hidden_dim)
        # Learned positional embeddings (simple, matches BGE / GTE small).
        self.pos_embed = nn.Embedding(max_len, hidden_dim)
        nn.init.normal_(self.pos_embed.weight, std=0.02)
        self.embed_ln = nn.LayerNorm(hidden_dim)

        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=n_heads,
                dim_feedforward=mlp_dim,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=True,  # pre-LN
            )
            for _ in range(n_layers)
        )
        self.final_norm = nn.LayerNorm(hidden_dim)

        self.out_proj = nn.Linear(hidden_dim, out_dim)

    def _embed_tokens(self, token_ids: Tensor) -> Tensor:
        B, T = token_ids.shape
        if T > self.max_len:
            raise ValueError(f"input len {T} > max_len {self.max_len}")
        pos_ids = torch.arange(T, device=token_ids.device)
        return self.embed_ln(self.embed(token_ids) + self.pos_embed(pos_ids))

    def _encode(
        self, token_ids: Tensor, attn_mask: Tensor,
    ) -> tuple[Tensor, list[Tensor]]:
        """Run encoder, return (final_hidden [B,T,H], per_layer_hidden).

        ``attn_mask``: [B, T] bool, True at valid tokens, False at pad.
        Converted to key_padding_mask where True = pad (nn convention).
        """
        h = self._embed_tokens(token_ids)
        # nn.TransformerEncoderLayer expects src_key_padding_mask True=ignore.
        kpm = ~attn_mask  # [B, T]
        per_layer: list[Tensor] = []
        for layer in self.layers:
            h = layer(h, src_key_padding_mask=kpm)
            per_layer.append(h)
        return self.final_norm(h), per_layer

    def mean_pool(self, hidden: Tensor, attn_mask: Tensor) -> Tensor:
        """[B, T, H] × [B, T] bool -> [B, H]. Mask-weighted mean."""
        m = attn_mask.unsqueeze(-1).to(hidden.dtype)  # [B, T, 1]
        s = (hidden * m).sum(dim=1)
        n = m.sum(dim=1).clamp_min(1.0)
        return s / n

    def forward(self, token_ids: Tensor, attn_mask: Tensor) -> Tensor:
        """Return pooled embedding [B, out_dim]."""
        final, _ = self._encode(token_ids, attn_mask)
        pooled = self.mean_pool(final, attn_mask)
        return self.out_proj(pooled)

    def forward_with_hints(
        self, token_ids: Tensor, attn_mask: Tensor,
    ) -> tuple[Tensor, list[Tensor]]:
        """Return (pooled_embedding [B, out_dim], per_layer [B, T, H] list).

        per_layer[i] is the output of encoder layer i (pre-final-norm). Aux
        loss consumes these directly against Gemma per-layer activations.
        """
        final, per_layer = self._encode(token_ids, attn_mask)
        pooled = self.mean_pool(final, attn_mask)
        return self.out_proj(pooled), per_layer


def param_counts(model: EmbedStudent) -> dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    embed = sum(p.numel() for p in model.embed.parameters())
    pos = sum(p.numel() for p in model.pos_embed.parameters())
    enc = sum(p.numel() for layer in model.layers for p in layer.parameters())
    out = sum(p.numel() for p in model.out_proj.parameters())
    return {
        "total": total, "factored_embed": embed, "pos_embed": pos,
        "encoder": enc, "out_proj": out,
    }


if __name__ == "__main__":
    torch.manual_seed(0)
    m = EmbedStudent()
    pc = param_counts(m)
    print(f"param counts: {pc}")
    print(f"total trainable: {pc['total']:,}  (target ~50M)")

    B, T = 4, 32
    tok = torch.randint(0, 256000, (B, T))
    mask = torch.ones(B, T, dtype=torch.bool)
    mask[0, 20:] = False  # ragged example

    emb, hints = m.forward_with_hints(tok, mask)
    assert emb.shape == (B, 768), f"emb shape {emb.shape}"
    assert len(hints) == 6, f"num hints {len(hints)}"
    for i, h in enumerate(hints):
        assert h.shape == (B, T, 384), f"hint[{i}] shape {h.shape}"
    print(f"forward OK  emb={tuple(emb.shape)}  hints=6 × {tuple(hints[0].shape)}")

    # Gradient flow through embedding -> encoder -> pool -> proj.
    loss = emb.pow(2).mean()
    loss.backward()
    for n, p in m.named_parameters():
        assert p.grad is not None, f"{n} missing grad"
    print("gradient flow: OK")
