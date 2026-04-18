"""Per-head sparse routing backbone for frozen GemmaSlice.

Hooks into each attention layer's o_proj to capture pre-o_proj per-head
outputs, applies learnable per-head gates, then routes through the frozen
o_proj. This gives the decoder direct access to individual attention heads
rather than the aggregated residual stream.

Architecture:
    input → GemmaSlice forward (normal, frozen) → captured pre-o_proj at each layer
    → gate[192] × pre_o_proj → o_proj per layer → sum → output [B, T, 5376]

For Gemma 4 31B L24-29:
    L24-28 (sliding): 32 heads × 256 head_dim, o_proj [5376, 8192]
    L29 (full): 32 heads × 512 global_head_dim, o_proj [5376, 16384]
    Total: 192 heads
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor

from .backbone import GemmaSlice


class PerHeadRouter(nn.Module):
    """Frozen GemmaSlice with learnable per-head output routing.

    Runs the normal GemmaSlice forward (for correct inter-layer residual
    computation), but hooks each layer's self_attn.o_proj to capture the
    pre-projection per-head activations. Learnable gate weights scale each
    head's contribution before applying the frozen o_proj, producing a
    gated sum across all 192 heads.

    Only the 192 gate logits are trainable; GemmaSlice stays frozen.
    """

    def __init__(
        self,
        start: int = 24,
        end: int = 29,
        model_dir: str = "/home/ubuntu/models/gemma-4-31B",
        dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.gemma = GemmaSlice(start, end, model_dir, dtype)
        self.hidden_dim = self.gemma.hidden_dim

        # Read per-layer head config from the loaded layers
        self.num_heads = self.gemma.cfg.num_attention_heads  # 32
        n_layers = len(self.gemma.layer_idxs)

        # Total heads across all layers
        total_heads = self.num_heads * n_layers  # 192
        self.total_heads = total_heads

        # Learnable gate logits — init zeros → softmax = uniform 1/192
        self.gate_logits = nn.Parameter(torch.zeros(total_heads))

    def forward(self, x: Tensor) -> Tensor:
        B, T, H = x.shape
        n_layers = len(self.gemma.layers)
        num_heads = self.num_heads

        # Gate weights via softmax
        gate_weights = torch.softmax(self.gate_logits, dim=0)  # [192]

        # Capture pre-o_proj activations at each layer via hooks
        captured: list[Tensor | None] = [None] * n_layers

        def make_hook(layer_pos: int):
            def hook(module, args):
                # args[0] = input to o_proj: [B, T, num_heads * head_dim_l]
                captured[layer_pos] = args[0]
            return hook

        handles = []
        for i, layer in enumerate(self.gemma.layers):
            h = layer.self_attn.o_proj.register_forward_pre_hook(make_hook(i))
            handles.append(h)

        # Run normal GemmaSlice forward (frozen, sequential through layers)
        # We discard the output — we use captured pre-o_proj instead
        _ = self.gemma(x)

        # Remove hooks immediately
        for h in handles:
            h.remove()

        # Accumulate gated per-head outputs through o_proj
        output = torch.zeros(B, T, H, device=x.device, dtype=torch.float32)

        for i, layer in enumerate(self.gemma.layers):
            pre_o = captured[i]  # [B, T, num_heads * head_dim_l]
            head_dim_l = pre_o.shape[-1] // num_heads

            # Reshape to per-head: [B, T, num_heads, head_dim_l]
            pre_o = pre_o.view(B, T, num_heads, head_dim_l)

            # Apply per-head gate weights for this layer
            g = gate_weights[i * num_heads : (i + 1) * num_heads]  # [32]
            pre_o_gated = pre_o * g.view(1, 1, num_heads, 1)

            # Reshape back and apply frozen o_proj
            pre_o_gated = pre_o_gated.reshape(B, T, num_heads * head_dim_l)
            # o_proj is frozen Linear — apply manually for correct dtype
            o_proj_w = layer.self_attn.o_proj.weight  # [5376, num_heads*head_dim_l]
            out_l = torch.matmul(pre_o_gated.float(), o_proj_w.float().T)
            output = output + out_l

        return output

    def get_gate_info(self) -> dict:
        """Return gate weights and top heads per layer for logging."""
        with torch.no_grad():
            w = torch.softmax(self.gate_logits, dim=0)
            n_layers = len(self.gemma.layers)
            num_heads = self.num_heads
            info = {
                "gate_weights": {},
                "top_10_heads": [],
            }
            for i, layer_idx in enumerate(self.gemma.layer_idxs):
                for h in range(num_heads):
                    flat_idx = i * num_heads + h
                    info["gate_weights"][f"L{layer_idx}.{h}"] = w[flat_idx].item()

            # Top 10 by weight
            topk = torch.topk(w, min(10, len(w)))
            for idx, val in zip(topk.indices.tolist(), topk.values.tolist()):
                layer_pos = idx // num_heads
                head_idx = idx % num_heads
                abs_layer = self.gemma.layer_idxs[layer_pos]
                info["top_10_heads"].append({
                    "head": f"L{abs_layer}.{head_idx}",
                    "weight": val,
                })

            # Entropy
            entropy = -(w * torch.log(w + 1e-10)).sum().item()
            max_entropy = torch.log(torch.tensor(float(len(w)))).item()
            info["gate_entropy"] = entropy
            info["gate_max_entropy"] = max_entropy

            return info
