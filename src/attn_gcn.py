"""AttnGCN backbone — GCN over frozen attention adjacency patterns.

Runs GemmaSlice in eager attention mode to capture post-softmax attention
weights A_{l,h} ∈ R^{T×T} for each (layer, head). Treats these as directed
weighted adjacency matrices on T nodes. Learnable per-head gates combine
them into a single adjacency, which feeds a 2-layer GCN. Tests whether
frozen attention patterns encode 2D spatial structure (GoL hypothesis).

Architecture:
    input → GemmaSlice (eager) → attention weights [B, 32, T, T] × 6 layers
    → gate-weighted combined adjacency [B, T, T]
    → GCN(node_features, adjacency) → output [B, T, hidden_dim]
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .backbone import GemmaSlice


class AttnGCN(nn.Module):
    """GCN readout over frozen Gemma attention adjacency patterns.

    Captures all 192 attention weight matrices (32 heads × 6 layers),
    combines via learned per-head softmax gates, then runs a small GCN
    whose adjacency IS the combined attention pattern.
    """

    def __init__(
        self,
        start: int = 24,
        end: int = 29,
        model_dir: str = "/home/ubuntu/models/gemma-4-31B",
        dtype: torch.dtype = torch.bfloat16,
        d_gcn: int = 128,
        n_gcn_layers: int = 2,
    ):
        super().__init__()
        self.gemma = GemmaSlice(start, end, model_dir, dtype)
        self.hidden_dim = self.gemma.hidden_dim  # 5376
        self.d_gcn = d_gcn
        self.n_gcn_layers = n_gcn_layers

        n_layers = len(self.gemma.layer_idxs)
        num_heads = self.gemma.cfg.num_attention_heads  # 32
        self.num_heads = num_heads
        self.total_heads = num_heads * n_layers  # 192

        # Per-head gate logits
        self.gate_logits = nn.Parameter(torch.zeros(self.total_heads))

        # Project node features from hidden_dim to d_gcn
        self.node_proj = nn.Linear(self.hidden_dim, d_gcn)

        # GCN layers: neighbor transform + self transform
        self.gcn_neighbor = nn.ModuleList([
            nn.Linear(d_gcn, d_gcn, bias=False) for _ in range(n_gcn_layers)
        ])
        self.gcn_self = nn.ModuleList([
            nn.Linear(d_gcn, d_gcn) for _ in range(n_gcn_layers)
        ])

        # Output projection back to hidden_dim
        self.out_proj = nn.Linear(d_gcn, self.hidden_dim)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def _capture_attention(self, x: Tensor) -> list[Tensor]:
        """Run GemmaSlice in eager mode, capture attention weights.

        Returns list of [B, num_heads, T, T] tensors, one per layer.
        Weights stay in computation graph (no detach) so gradients
        flow to input_enc.
        """
        B, T, H = x.shape
        h = x.to(self.gemma.target_dtype)

        position_ids = torch.arange(T, device=x.device).unsqueeze(0).expand(B, -1)
        pos_emb_by_type = {
            lt: self.gemma.rotary(h, position_ids, lt)
            for lt in self.gemma.unique_layer_types
        }
        mask = torch.zeros(B, 1, T, T, device=x.device, dtype=self.gemma.target_dtype)
        mask.masked_fill_(
            torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1),
            float("-inf"),
        )

        captured: list[Tensor] = []

        def make_hook(idx: int):
            def hook(_mod, _inp, out):
                if isinstance(out, tuple) and len(out) >= 2 and out[1] is not None:
                    captured.append(out[1])  # NO detach — keep in graph
            return hook

        # Switch to eager attention
        saved = self.gemma.cfg._attn_implementation
        handles = []
        for i, layer in enumerate(self.gemma.layers):
            self.gemma.cfg._attn_implementation = "eager"
            layer.self_attn.config._attn_implementation = "eager"
            handles.append(layer.self_attn.register_forward_hook(make_hook(i)))

        shared_kv_states: dict = {}
        for layer, lt in zip(self.gemma.layers, self.gemma.layer_types):
            h = layer(
                hidden_states=h,
                position_embeddings=pos_emb_by_type[lt],
                attention_mask=mask,
                position_ids=position_ids,
                past_key_values=None,
                shared_kv_states=shared_kv_states,
            )

        # Restore and clean up
        for handle in handles:
            handle.remove()
        self.gemma.cfg._attn_implementation = saved
        for layer in self.gemma.layers:
            layer.self_attn.config._attn_implementation = saved

        return captured

    def forward(self, x: Tensor) -> Tensor:
        B, T, H = x.shape

        # 1. Capture attention weights (eager mode)
        attn_list = self._capture_attention(x)  # list of [B, 32, T, T]

        # 2. Combine into weighted adjacency
        gates = torch.softmax(self.gate_logits, dim=0)  # [192]
        A_combined = torch.zeros(B, T, T, device=x.device, dtype=torch.float32)

        offset = 0
        for attn in attn_list:
            # attn: [B, num_heads, T, T]
            nh = attn.shape[1]
            g = gates[offset:offset + nh].view(1, nh, 1, 1)
            A_combined = A_combined + (attn.float() * g).sum(dim=1)  # [B, T, T]
            offset += nh

        # 3. Node features
        node_feats = self.node_proj(x.float())  # [B, T, d_gcn]

        # 4. GCN layers
        h = node_feats
        for neighbor_w, self_w in zip(self.gcn_neighbor, self.gcn_self):
            # Message passing: aggregate neighbors via attention adjacency
            msg = torch.bmm(A_combined, h)  # [B, T, d_gcn]
            h = F.relu(neighbor_w(msg) + self_w(h))

        # 5. Project to hidden_dim
        return self.out_proj(h)

    def get_gate_info(self) -> dict:
        """Return gate weights and top heads for logging."""
        with torch.no_grad():
            w = torch.softmax(self.gate_logits, dim=0)
            num_heads = self.num_heads
            info = {
                "gate_weights": {},
                "top_10_heads": [],
            }
            for i, layer_idx in enumerate(self.gemma.layer_idxs):
                for h in range(num_heads):
                    flat_idx = i * num_heads + h
                    info["gate_weights"][f"L{layer_idx}.{h}"] = w[flat_idx].item()

            topk = torch.topk(w, min(10, len(w)))
            for idx, val in zip(topk.indices.tolist(), topk.values.tolist()):
                layer_pos = idx // num_heads
                head_idx = idx % num_heads
                abs_layer = self.gemma.layer_idxs[layer_pos]
                info["top_10_heads"].append({
                    "head": f"L{abs_layer}.{head_idx}",
                    "weight": val,
                })

            entropy = -(w * torch.log(w + 1e-10)).sum().item()
            info["gate_entropy"] = entropy
            info["gate_max_entropy"] = float(torch.log(torch.tensor(float(len(w)))).item())
            return info
