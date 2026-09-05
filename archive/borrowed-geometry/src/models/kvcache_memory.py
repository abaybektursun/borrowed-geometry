"""KV-Cache Memory: cross-attention against frozen Gemma K/V projections.

Replaces the NTM with a cross-attention read against K/V produced by
frozen Gemma attention layers.  Tests whether the substrate already
includes a usable content-addressable memory module.

Forward path (fully parallel — no stepwise loop):
  input_enc → stats_matcher → GemmaSlice(return_intermediates=True)
  → extract frozen K/V from sliding-attention layers
  → Q-project backbone output → causal cross-attention against K/V
  → decoder([h, read_vector]) → logits

Three variants:
  V1  layer-pooled K/V (mean across 5 sliding layers)
  V2  all 5 layers' K/V concatenated (5× memory slots)
  V3  V2 + per-layer learnable log-temperature
"""
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from ..task import TaskBatch


class KVCacheMemoryModel(nn.Module):
    def __init__(
        self,
        backbone: nn.Module,
        hidden_dim: int,
        task_input_dim: int,
        task_output_dim: int,
        stats_matcher: nn.Module | None = None,
        variant: str = "v1",
        loss_type: str = "bce",
    ):
        super().__init__()
        self.backbone = backbone
        self.stats_matcher = stats_matcher
        self.hidden_dim = hidden_dim
        self.variant = variant
        self.loss_type = loss_type

        # Sliding-attention KV geometry (Gemma 4 31B L24-28)
        self.kv_head_dim = 256
        self.num_kv_heads = 16

        # Which layers in the slice are sliding attention
        self.sliding_indices = [
            i for i, lt in enumerate(backbone.layer_types)
            if lt == "sliding_attention"
        ]
        self.n_sliding = len(self.sliding_indices)

        self.input_enc = nn.Linear(task_input_dim, hidden_dim)

        # Q projector: backbone output (hidden_dim) → kv_head_dim
        self.q_proj = nn.Linear(hidden_dim, self.kv_head_dim)

        # Decoder: [h_t ∥ r_t] → output
        self.decoder = nn.Linear(hidden_dim + self.kv_head_dim, task_output_dim)

        # V3: per-layer learnable log-temperature
        if variant == "v3":
            self.log_temp = nn.Parameter(torch.zeros(self.n_sliding))

    # ------------------------------------------------------------------
    def _extract_kv(
        self, intermediates: list[Tensor], enc_cast: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Extract K/V from sliding-attention layers using frozen projections.

        Args:
            intermediates: list of layer outputs [B, T, H] in backbone dtype
            enc_cast: encoder output cast to backbone dtype (input to first layer)

        Returns (K, V) in fp32, shaped per variant:
            V1: [B, T, 256]
            V2/V3: [B, n_sliding*T, 256]
        """
        B, T = intermediates[0].shape[:2]

        # Reconstruct per-layer inputs
        # layer 0 input = enc_cast; layer i input = intermediates[i-1]
        layer_inputs = [enc_cast]
        for i in range(len(intermediates) - 1):
            layer_inputs.append(intermediates[i])

        keys, vals = [], []
        for idx in self.sliding_indices:
            h_in = layer_inputs[idx]
            attn = self.backbone.layers[idx].self_attn

            k = attn.k_proj(h_in)                              # [B, T, 16*256]
            k = k.view(B, T, self.num_kv_heads, self.kv_head_dim)
            k = attn.k_norm(k)
            k = k.mean(dim=2)                                  # [B, T, 256]

            v = attn.v_proj(h_in)
            v = v.view(B, T, self.num_kv_heads, self.kv_head_dim)
            v = attn.v_norm(v)
            v = v.mean(dim=2)

            keys.append(k)
            vals.append(v)

        if self.variant == "v1":
            K = torch.stack(keys).mean(0)                      # [B, T, 256]
            V = torch.stack(vals).mean(0)
        else:  # v2, v3
            K = torch.cat(keys, dim=1)                         # [B, nS*T, 256]
            V = torch.cat(vals, dim=1)

        return K.float(), V.float()

    # ------------------------------------------------------------------
    def _causal_mask_v1(self, T: int, device: torch.device) -> Tensor:
        """Standard upper-triangular causal mask [T, T]."""
        return torch.triu(torch.ones(T, T, device=device), diagonal=1).bool()

    def _causal_mask_v2(self, T: int, device: torch.device) -> Tensor:
        """Causal mask for V2/V3: [T, n_sliding*T].

        Query at position t can attend to slot s if (s % T) <= t.
        """
        slot_pos = torch.arange(self.n_sliding * T, device=device) % T
        query_pos = torch.arange(T, device=device)
        return slot_pos.unsqueeze(0) > query_pos.unsqueeze(1)  # [T, nS*T]

    # ------------------------------------------------------------------
    def forward(
        self,
        batch: TaskBatch,
        *,
        collect_traces: bool = False,
        output_mask: Tensor | None = None,
        return_logits: bool = False,
    ) -> tuple[Tensor, dict[str, Any]]:
        x = batch.inputs
        y = batch.targets
        mask = batch.mask
        B, T, _ = x.shape
        device = x.device

        # 1) Encode
        enc = self.input_enc(x)
        if self.stats_matcher is not None:
            enc = self.stats_matcher(enc)

        # 2) Backbone with intermediates
        enc_cast = enc.to(self.backbone.target_dtype)
        intermediates = self.backbone(enc, return_intermediates=True)
        h_seq = intermediates[-1].float()                      # [B, T, H]

        # 3) Extract frozen K/V (no gradient — treat as fixed lookup table)
        with torch.no_grad():
            K, V = self._extract_kv(intermediates, enc_cast)

        # 4) Cross-attention read
        Q = self.q_proj(h_seq)                                 # [B, T, 256]
        scale = self.kv_head_dim ** 0.5

        attn_logits = torch.bmm(Q, K.transpose(1, 2)) / scale # [B, T, S]

        # V3: per-layer temperature
        if self.variant == "v3":
            temps = torch.exp(self.log_temp)                   # [n_sliding]
            temp_vec = temps.repeat_interleave(T)              # [nS*T]
            attn_logits = attn_logits / temp_vec.unsqueeze(0).unsqueeze(0)

        # Causal mask
        if self.variant == "v1":
            cmask = self._causal_mask_v1(T, device)
        else:
            cmask = self._causal_mask_v2(T, device)
        attn_logits.masked_fill_(cmask.unsqueeze(0), float("-inf"))

        attn_weights = F.softmax(attn_logits, dim=-1)
        r = torch.bmm(attn_weights, V)                        # [B, T, 256]

        # 5) Decoder
        logits = self.decoder(torch.cat([h_seq, r], dim=-1))

        # 6) Loss (BCE — all 4 target tasks use binary output)
        n = mask.sum().clamp_min(1.0)
        loss_unreduced = F.binary_cross_entropy_with_logits(
            logits, y, reduction="none",
        )
        if output_mask is not None:
            n_ch = output_mask.sum().clamp_min(1.0)
            loss_per = (loss_unreduced * output_mask).sum(-1) / n_ch
        else:
            n_ch = float(y.shape[-1])
            loss_per = loss_unreduced.mean(-1)
        loss = (loss_per * mask).sum() / n

        with torch.no_grad():
            pred = (torch.sigmoid(logits) > 0.5).float()
            err = (pred != y).float()
            if output_mask is not None:
                err = err * output_mask
            bit_err = (err * mask.unsqueeze(-1)).sum() / (n * n_ch)

        metrics: dict[str, Any] = {
            "loss": loss.item(),
            "bit_err": bit_err.item(),
        }
        if return_logits:
            metrics["logits"] = logits.detach()

        return loss, metrics
