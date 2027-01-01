"""GQA-safe signed per-head W_O and RoPE-commuting W_Q multiplicative adapters (MirrorFlip).

Design invariants:
  1. Never mutates shared GQA k_proj or v_proj weights (0 bytes touched on K/V).
  2. Supports real-valued signed scales s in R (allowing full-rank sign inversion -v -> +v
     with zero saddle barrier at s = 0, unlike additive low-rank LoRA r << d_h or non-negative IA^3).
  3. RoPE-commuting W_Q scaling constrains paired rotary coordinates identically
     (S_Q = diag(s_0..s_{m-1}, s_0..s_{m-1}) for half-split NeoX RoPE, or interleaved pairs for GPT-J),
     guaranteeing ||S_Q R_theta - R_theta S_Q|| == 0 exactly.
  4. Folds statically into W_O (and optionally W_Q) via ``merge_and_unload()`` with exact numerical
     parity (<1e-5 in fp32) and 0.0% inference latency / VRAM overhead.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
from torch import Tensor


@dataclass(frozen=True)
class MirrorFlipConfig:
    """Configuration for GQA-safe signed multiplicative head adapters."""

    target_heads: dict[int, list[int]]  # layer_idx -> list of head indices to adapt
    adapt_wo: bool = True
    adapt_wq: bool = False
    mode: str = "scalar"  # "scalar" (1 param/head) | "diagonal" (d_h params on W_O, d_h/2 paired on W_Q)
    non_negative: bool = False  # True -> exact IA^3-style non-negative ablation control (s >= 0)
    rope_layout: str = "neox"  # "neox" (half-split) | "gptj" (interleaved)
    init_scale: float = 1.0


def _expand_rope_commuting_diag(s_pairs: Tensor, head_dim: int, layout: str = "neox") -> Tensor:
    """Expand ``[..., d_h//2]`` frequency-pair scales into ``[..., d_h]`` commuting strictly with RoPE."""
    half = head_dim // 2
    if s_pairs.shape[-1] != half:
        raise ValueError(f"Expected last dim {half}, got {s_pairs.shape[-1]}")
    if layout == "neox":
        return torch.cat([s_pairs, s_pairs], dim=-1)
    if layout == "gptj":
        return torch.repeat_interleave(s_pairs, 2, dim=-1)
    raise ValueError(f"Unsupported rope_layout={layout!r}")


def _resolve_attn_and_dims(layer: nn.Module, config: Any | None = None) -> tuple[nn.Module, nn.Linear, nn.Linear, int, int]:
    attn = getattr(layer, "self_attn", None) or getattr(layer, "attention", None) or getattr(layer, "attn", None)
    if attn is None:
        raise ValueError(f"Could not resolve attention module on {type(layer).__name__}")
    o_proj = getattr(attn, "o_proj", None) or getattr(attn, "out_proj", None) or getattr(attn, "dense", None)
    q_proj = getattr(attn, "q_proj", None)
    if o_proj is None or q_proj is None:
        raise ValueError(f"MirrorFlip requires separate q_proj and o_proj (GQA-safe); got {type(attn).__name__}")
    cfg = config or getattr(attn, "config", None)
    n_heads = int(
        getattr(attn, "num_heads", None)
        or getattr(cfg, "num_attention_heads", None)
        or getattr(cfg, "n_head", 0)
    )
    if n_heads <= 0:
        raise ValueError(f"Could not resolve num_heads on {type(attn).__name__}")
    head_dim = int(getattr(attn, "head_dim", 0) or (o_proj.in_features // n_heads))
    return attn, q_proj, o_proj, n_heads, head_dim


class MirrorFlipAdapter(nn.Module):
    """Attachable GQA-safe signed multiplicative adapter on W_O (and RoPE-commuting W_Q)."""

    def __init__(
        self,
        layers: Sequence[nn.Module],
        cfg: MirrorFlipConfig,
        model_config: Any | None = None,
    ) -> None:
        super().__init__()
        if cfg.mode not in ("scalar", "diagonal"):
            raise ValueError(f"Unsupported mode={cfg.mode!r}")
        self.cfg = cfg
        self._layers = list(layers)
        self._handles: list[Any] = []
        self._meta: dict[int, tuple[nn.Linear, nn.Linear, int, int, list[int]]] = {}
        self.wo_scales = nn.ParameterDict()
        self.wq_scales = nn.ParameterDict()

        for li, heads in sorted(cfg.target_heads.items()):
            if not heads:
                continue
            lyr = self._layers[int(li)]
            _, q_proj, o_proj, n_h, hd = _resolve_attn_and_dims(lyr, model_config)
            h_sorted = sorted({int(h) for h in heads})
            for h in h_sorted:
                if not (0 <= h < n_h):
                    raise ValueError(f"Head index {h} out of range [0, {n_h}) at layer {li}")
            self._meta[int(li)] = (q_proj, o_proj, n_h, hd, h_sorted)
            key = f"L{int(li)}"
            dev = o_proj.weight.device
            if cfg.adapt_wo:
                shape = (len(h_sorted), 1) if cfg.mode == "scalar" else (len(h_sorted), hd)
                self.wo_scales[key] = nn.Parameter(
                    torch.full(shape, float(cfg.init_scale), dtype=torch.float32, device=dev)
                )
            if cfg.adapt_wq:
                shape_q = (len(h_sorted), 1) if cfg.mode == "scalar" else (len(h_sorted), hd // 2)
                self.wq_scales[key] = nn.Parameter(
                    torch.full(shape_q, float(cfg.init_scale), dtype=torch.float32, device=dev)
                )

    def _effective_scale(self, raw: Tensor) -> Tensor:
        return torch.clamp(raw, min=0.0) if self.cfg.non_negative else raw

    def _full_wo_vec(self, li: int) -> Tensor:
        _, _, n_h, hd, h_sorted = self._meta[li]
        raw = self._effective_scale(self.wo_scales[f"L{li}"])
        full = torch.ones((n_h, hd), dtype=raw.dtype, device=raw.device)
        idx = torch.tensor(h_sorted, dtype=torch.long, device=raw.device)
        vals = raw.expand(len(h_sorted), hd) if self.cfg.mode == "scalar" else raw
        return full.index_copy(0, idx, vals)

    def _full_wq_vec(self, li: int) -> Tensor:
        _, _, n_h, hd, h_sorted = self._meta[li]
        raw = self._effective_scale(self.wq_scales[f"L{li}"])
        full = torch.ones((n_h, hd), dtype=raw.dtype, device=raw.device)
        idx = torch.tensor(h_sorted, dtype=torch.long, device=raw.device)
        vals = (
            raw.expand(len(h_sorted), hd)
            if self.cfg.mode == "scalar"
            else _expand_rope_commuting_diag(raw, hd, self.cfg.rope_layout)
        )
        return full.index_copy(0, idx, vals)

    def attach(self) -> "MirrorFlipAdapter":
        """Register forward hooks for gradient-based training or live evaluation."""
        self.detach()
        for li, (q_proj, o_proj, n_h, hd, _) in self._meta.items():
            if self.cfg.adapt_wo:
                def _make_wo_pre(layer_i: int, nh: int, head_d: int):
                    def _pre(_mod: nn.Module, args: tuple[Any, ...]) -> tuple[Any, ...]:
                        x = args[0]
                        s = self._full_wo_vec(layer_i).to(device=x.device, dtype=torch.float32)
                        B, T, D = x.shape
                        xf = (x.float().reshape(B, T, nh, head_d) * s.view(1, 1, nh, head_d)).reshape(B, T, D)
                        return (xf.to(dtype=x.dtype), *args[1:])
                    return _pre
                self._handles.append(o_proj.register_forward_pre_hook(_make_wo_pre(li, n_h, hd)))

            if self.cfg.adapt_wq:
                def _make_wq_post(layer_i: int, nh: int, head_d: int):
                    def _post(_mod: nn.Module, _inp: tuple[Any, ...], out: Tensor) -> Tensor:
                        s = self._full_wq_vec(layer_i).to(device=out.device, dtype=torch.float32)
                        B, T, D = out.shape
                        of = (out.float().reshape(B, T, nh, head_d) * s.view(1, 1, nh, head_d)).reshape(B, T, D)
                        return of.to(dtype=out.dtype)
                    return _post
                self._handles.append(q_proj.register_forward_hook(_make_wq_post(li, n_h, hd)))
        return self

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    @torch.no_grad()
    def merge_and_unload(self) -> None:
        """Fold learned scales permanently into o_proj (columns) & q_proj (rows) with 0% latency overhead.

        Strictly leaves k_proj and v_proj untouched (0 bytes modified).
        """
        self.detach()
        for li, (q_proj, o_proj, n_h, hd, _) in self._meta.items():
            if self.cfg.adapt_wo:
                s = self._full_wo_vec(li).reshape(n_h * hd).to(device=o_proj.weight.device, dtype=torch.float32)
                w_new = o_proj.weight.data.float() * s.unsqueeze(0)
                o_proj.weight.data.copy_(w_new.to(dtype=o_proj.weight.dtype))
            if self.cfg.adapt_wq:
                sq = self._full_wq_vec(li).reshape(n_h * hd).to(device=q_proj.weight.device, dtype=torch.float32)
                wq_new = q_proj.weight.data.float() * sq.unsqueeze(1)
                q_proj.weight.data.copy_(wq_new.to(dtype=q_proj.weight.dtype))
                if q_proj.bias is not None:
                    bq_new = q_proj.bias.data.float() * sq
                    q_proj.bias.data.copy_(bq_new.to(dtype=q_proj.bias.dtype))
