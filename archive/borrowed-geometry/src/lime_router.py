"""LIMe (Layer-Integrated Memory) backbone.

Cross-attention over frozen Gemma L24-29 K/V buffers with learned per-head
layer routing. Tests whether hierarchical state information is scattered
across intermediate layers but lost in the residual stream extraction.

Architecture:
    1. GemmaSlice forward runs normally (frozen)
    2. Hooks capture post-projection K/V at each layer
    3. Per-layer K/V projected to common dimension
    4. Trainable Q heads attend over layer-routed K/V via cross-attention
    5. Output → linear decoder

K/V shapes vary by layer type:
    L24-28 (sliding): K,V = [B, 16, T, 256]  (16 KV heads)
    L29 (global):     K,V = [B, 4, T, 512]   (4 KV heads, K=V)

We project all KV heads to a common dimension before routing.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .backbone import GemmaSlice


class LIMeRouter(nn.Module):
    """Frozen GemmaSlice with cross-attention over layer-routed K/V buffers.

    Captures K and V from each frozen layer's attention, projects to a
    common dimension, applies learned per-head layer routing, then
    cross-attends with trainable queries.
    """

    def __init__(
        self,
        start: int = 24,
        end: int = 29,
        model_dir: str = "/home/ubuntu/models/gemma-4-31B",
        dtype: torch.dtype = torch.bfloat16,
        n_query_heads: int = 8,
        d_model: int = 256,
    ):
        super().__init__()
        self.gemma = GemmaSlice(start, end, model_dir, dtype)
        self.hidden_dim = self.gemma.hidden_dim  # 5376 (input dim for input_enc)
        self.n_layers = len(self.gemma.layer_idxs)
        self.n_query_heads = n_query_heads
        self.d_model = d_model
        self.d_head = d_model // n_query_heads

        # Per-layer KV projection to common dimension d_head
        # Sliding layers: 16 KV heads × 256 head_dim → project each to d_head
        # Global layers: 4 KV heads × 512 head_dim → project each to d_head
        cfg = self.gemma.cfg
        self.kv_projectors = nn.ModuleList()
        self.layer_n_kv_heads = []
        self.layer_head_dims = []

        for i, layer_idx in enumerate(self.gemma.layer_idxs):
            lt = cfg.layer_types[layer_idx]
            if lt == "full_attention":
                n_kv = cfg.num_global_key_value_heads  # 4
                hd = cfg.global_head_dim  # 512
            else:
                n_kv = cfg.num_key_value_heads  # 16
                hd = cfg.head_dim  # 256

            self.layer_n_kv_heads.append(n_kv)
            self.layer_head_dims.append(hd)
            # Project from native head_dim to d_head (shared across KV heads in layer)
            self.kv_projectors.append(nn.Linear(hd, self.d_head, bias=False))

        # Learned layer router: [n_query_heads, n_layers]
        # Each query head learns which layers to attend to
        self.router_logits = nn.Parameter(torch.zeros(n_query_heads, self.n_layers))

        # Q projection: from backbone hidden (via input_enc) to query space
        self.q_proj = nn.Linear(self.hidden_dim, n_query_heads * self.d_head, bias=False)

        # Output projection: from cross-attention output back to hidden_dim
        self.out_proj = nn.Linear(n_query_heads * self.d_head, self.hidden_dim, bias=False)

        # Init out_proj near zero for residual-friendly start
        nn.init.zeros_(self.out_proj.weight)

    def forward(self, x: Tensor) -> Tensor:
        B, T, H = x.shape
        n_layers = self.n_layers
        n_qh = self.n_query_heads
        d_h = self.d_head

        # Capture K/V at each layer via hooks on k_proj and v_proj outputs
        captured_k: list[Tensor | None] = [None] * n_layers
        captured_v: list[Tensor | None] = [None] * n_layers

        def make_kv_hook(layer_pos: int):
            n_kv = self.layer_n_kv_heads[layer_pos]
            hd = self.layer_head_dims[layer_pos]

            def hook(module, args, output):
                # output from self_attn forward = (attn_output, attn_weights)
                # We need K/V from inside — hook on k_proj output instead
                pass
            return hook

        # Hook on k_proj and v_proj output to capture projected K/V
        handles = []
        k_captures: list[Tensor | None] = [None] * n_layers
        v_captures: list[Tensor | None] = [None] * n_layers

        def make_proj_hook(layer_pos: int, is_key: bool):
            def hook(module, args, output):
                # output = [B, T, n_kv_heads * head_dim]
                if is_key:
                    k_captures[layer_pos] = output
                else:
                    v_captures[layer_pos] = output
            return hook

        for i, layer in enumerate(self.gemma.layers):
            attn = layer.self_attn
            handles.append(attn.k_proj.register_forward_hook(make_proj_hook(i, True)))
            # For global layers with attention_k_eq_v, v_proj is None
            if attn.v_proj is not None:
                handles.append(attn.v_proj.register_forward_hook(make_proj_hook(i, False)))
            else:
                # V = K for this layer (attention_k_eq_v)
                v_captures[i] = "USE_K"

        # Run frozen GemmaSlice forward (we discard output, use captured K/V)
        _ = self.gemma(x)

        # Remove hooks
        for h in handles:
            h.remove()

        # Process captured K/V: reshape and project to common dimension
        # Then compute layer-routed cross-attention
        router_weights = torch.softmax(self.router_logits, dim=-1)  # [n_qh, n_layers]

        # Build Q from input
        Q = self.q_proj(x.float())  # [B, T, n_qh * d_h]
        Q = Q.view(B, T, n_qh, d_h).transpose(1, 2)  # [B, n_qh, T, d_h]

        # For each layer, project K/V and accumulate weighted contributions
        K_routed = torch.zeros(B, n_qh, T, d_h, device=x.device, dtype=torch.float32)
        V_routed = torch.zeros(B, n_qh, T, d_h, device=x.device, dtype=torch.float32)

        for i in range(n_layers):
            n_kv = self.layer_n_kv_heads[i]
            hd = self.layer_head_dims[i]

            # Get K for this layer
            k_raw = k_captures[i].float()  # [B, T, n_kv * hd]
            k_raw = k_raw.view(B, T, n_kv, hd)  # [B, T, n_kv, hd]

            # Get V for this layer
            if v_captures[i] is None or (isinstance(v_captures[i], str) and v_captures[i] == "USE_K"):
                v_raw = k_raw  # K=V for global layers
            else:
                v_raw = v_captures[i].float().view(B, T, n_kv, hd)

            # Project each KV head to d_head, then average across KV heads
            # This reduces [B, T, n_kv, hd] → [B, T, d_h]
            proj = self.kv_projectors[i]  # Linear(hd → d_h)
            k_proj = proj(k_raw)  # [B, T, n_kv, d_h]
            v_proj = proj(v_raw)  # [B, T, n_kv, d_h]

            # Average across KV heads to get single K/V per layer
            k_avg = k_proj.mean(dim=2)  # [B, T, d_h]
            v_avg = v_proj.mean(dim=2)  # [B, T, d_h]

            # Transpose to [B, 1, T, d_h] for broadcasting with router weights
            k_avg = k_avg.unsqueeze(1)  # [B, 1, T, d_h]
            v_avg = v_avg.unsqueeze(1)  # [B, 1, T, d_h]

            # Router weight for this layer per query head: [n_qh, 1]
            w = router_weights[:, i].view(1, n_qh, 1, 1)  # broadcast

            K_routed = K_routed + w * k_avg
            V_routed = V_routed + w * v_avg

        # Cross-attention: Q attends over routed K/V
        # Q: [B, n_qh, T, d_h], K_routed: [B, n_qh, T, d_h]
        scale = 1.0 / math.sqrt(d_h)
        attn_scores = torch.matmul(Q, K_routed.transpose(-2, -1)) * scale  # [B, n_qh, T, T]

        # Causal mask
        causal = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        attn_scores.masked_fill_(causal.unsqueeze(0).unsqueeze(0), float('-inf'))

        attn_probs = F.softmax(attn_scores, dim=-1)
        attn_out = torch.matmul(attn_probs, V_routed)  # [B, n_qh, T, d_h]

        # Reshape and project output
        attn_out = attn_out.transpose(1, 2).reshape(B, T, n_qh * d_h)  # [B, T, n_qh*d_h]
        output = self.out_proj(attn_out)  # [B, T, hidden_dim]

        return output

    def get_router_info(self) -> dict:
        """Return router weights per query head for logging."""
        with torch.no_grad():
            w = torch.softmax(self.router_logits, dim=-1)  # [n_qh, n_layers]
            info = {
                "router_weights": {},
                "per_head_top_layer": [],
            }
            for h in range(self.n_query_heads):
                for i, layer_idx in enumerate(self.gemma.layer_idxs):
                    key = "H" + str(h) + "_L" + str(layer_idx)
                    info["router_weights"][key] = w[h, i].item()
                top_layer_idx = w[h].argmax().item()
                abs_layer = self.gemma.layer_idxs[top_layer_idx]
                info["per_head_top_layer"].append({
                    "head": h,
                    "top_layer": "L" + str(abs_layer),
                    "weight": w[h, top_layer_idx].item(),
                })

            # Average router weights across heads
            avg_w = w.mean(dim=0)
            info["avg_layer_weights"] = {
                "L" + str(idx): avg_w[i].item()
                for i, idx in enumerate(self.gemma.layer_idxs)
            }

            # Router entropy (per head, averaged)
            entropy_per_head = -(w * torch.log(w + 1e-10)).sum(dim=-1)
            info["avg_router_entropy"] = entropy_per_head.mean().item()
            info["max_router_entropy"] = math.log(self.n_layers)

            return info
