"""A tiny decoder in plain torch with the module names of OLMo 3, Qwen 3 and Gemma 3 (self_attn with q/k/v/o_proj, mlp with gate/up/down_proj and
act_fn, and each family's norms in its own places), so the library's selfchecks and dry runs need no transformers and no weights. Its forward takes
input_ids and returns an object with .logits, as transformers' causal models do; attention is eager and returns its weights.
Replaces the per-study stand-ins mechanics._Toy and the transformers-built tiny models of neuron_off_dryrun.tiny_model where a real config is not needed.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


class _Norm(nn.Module):
    def __init__(self, d, gemma):
        super().__init__()
        self.weight, self.variance_epsilon, self.gemma = nn.Parameter(torch.randn(d) * 0.1 + (0.0 if gemma else 1.0)), 1e-6, gemma

    def forward(self, x):
        y = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
        return (y * ((1 + self.weight) if self.gemma else self.weight)).to(x.dtype)


class _Attn(nn.Module):
    def __init__(self, d, H):
        super().__init__()
        self.H, self.D = H, d // H
        self.q_proj, self.k_proj, self.v_proj, self.o_proj = (nn.Linear(d, d, bias=False) for _ in range(4))

    def forward(self, h):
        B, S, _ = h.shape
        q, k, v = (p(h).view(B, S, self.H, self.D).transpose(1, 2) for p in (self.q_proj, self.k_proj, self.v_proj))
        w = (q @ k.transpose(-1, -2) / math.sqrt(self.D)).masked_fill(torch.ones(S, S, dtype=torch.bool).triu(1), float("-inf")).softmax(-1)
        return self.o_proj((w @ v).transpose(1, 2).reshape(B, S, -1)), w


class _MLP(nn.Module):
    def __init__(self, d, W, act):
        super().__init__()
        self.gate_proj, self.up_proj, self.down_proj = nn.Linear(d, W, bias=False), nn.Linear(d, W, bias=False), nn.Linear(W, d, bias=False)
        self.act_fn = act

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class _Layer(nn.Module):
    def __init__(self, arch, d, W, H):
        super().__init__()
        g = arch == "gemma3"
        self.self_attn, self.mlp = _Attn(d, H), _MLP(d, W, nn.GELU(approximate="tanh") if g else nn.SiLU())
        names = {"olmo3": ("post_attention_layernorm", "post_feedforward_layernorm"), "qwen3": ("input_layernorm", "post_attention_layernorm"),
                 "gemma3": ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm")}[arch]
        for n in names:
            setattr(self, n, _Norm(d, g))
        self.arch = arch

    def forward(self, h):
        if self.arch == "olmo3":
            h = h + self.post_attention_layernorm(self.self_attn(h)[0])
            return h + self.post_feedforward_layernorm(self.mlp(h))
        if self.arch == "qwen3":
            h = h + self.self_attn(self.input_layernorm(h))[0]
            return h + self.mlp(self.post_attention_layernorm(h))
        h = h + self.post_attention_layernorm(self.self_attn(self.input_layernorm(h))[0])
        return h + self.post_feedforward_layernorm(self.mlp(self.pre_feedforward_layernorm(h)))


class _Config:
    def __init__(self, arch, n_layers, d):
        self.model_type, self.num_hidden_layers, self.hidden_size = arch, n_layers, d

    def get_text_config(self):
        return self


class _Tower(nn.Module):
    def __init__(self, arch, V, d, W, H, n_layers):
        super().__init__()
        self.embed_tokens, self.layers, self.norm = nn.Embedding(V, d), nn.ModuleList(_Layer(arch, d, W, H) for _ in range(n_layers)), _Norm(d, False)

    def forward(self, x):
        h = self.embed_tokens(x)
        for layer in self.layers:
            h = layer(h)
        return self.norm(h)


class ToyModel(nn.Module):
    def __init__(self, arch, V=97, d=32, W=48, H=4, n_layers=4):
        super().__init__()
        self.config, tower = _Config(arch, n_layers, d), _Tower(arch, V, d, W, H, n_layers)
        if arch == "gemma3":
            self.model = nn.Module()
            self.model.language_model = tower
        else:
            self.model = tower
        self.tower, self.lm_head = [tower], nn.Linear(d, V, bias=False)

    def forward(self, input_ids, attention_mask=None, use_cache=False, logits_to_keep=0):
        h = self.tower[0](input_ids)
        return type("Out", (), {"logits": self.lm_head(h if logits_to_keep == 0 else h[:, -logits_to_keep:])})()


def toy_model(arch: str, seed: int = 0, **kw) -> ToyModel:
    torch.manual_seed(seed)
    return ToyModel(arch, **kw).eval().requires_grad_(False)
