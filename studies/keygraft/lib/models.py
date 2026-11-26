"""Unified model inspection, architecture resolution, planted-rotation twin, and sanity checks.

Supports:
  - LlamaForCausalLM
  - Qwen2ForCausalLM, Qwen3ForCausalLM, Qwen3MoeForCausalLM
  - Olmo3ForCausalLM, OlmoeForCausalLM
  - Gemma2ForCausalLM
  - Synthetic / unit-test transformer models

All gauge-rotation math runs strictly in fp32 and casts cleanly back to the model dtype.
Post-norm sites (Gemma-2, OLMo-3) are detected automatically and flagged loudly.
"""

from __future__ import annotations

import copy
import hashlib
import math
import time
import warnings
from dataclasses import dataclass, field
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def _sha256_seed(*parts: Any) -> int:
    if not parts:
        raise ValueError("_sha256_seed requires at least one part")
    h = hashlib.sha256()
    for part in parts:
        enc = str(part).encode("utf-8")
        h.update(f"{len(enc)}:".encode("ascii"))
        h.update(enc)
        h.update(b"|")
    return int.from_bytes(h.digest()[:4], "big") & 0x7FFFFFFF


def _is_dense_mlp(mod: Any) -> bool:
    return (
        isinstance(mod, nn.Module)
        and hasattr(mod, "gate_proj")
        and hasattr(mod, "up_proj")
        and hasattr(mod, "down_proj")
        and hasattr(mod, "act_fn")
        and isinstance(mod.down_proj, nn.Linear)
    )


def _is_fused_3d_moe_experts(mod: Any) -> bool:
    return (
        isinstance(mod, nn.Module)
        and hasattr(mod, "gate_up_proj")
        and hasattr(mod, "down_proj")
        and hasattr(mod, "act_fn")
        and isinstance(mod.gate_up_proj, nn.Parameter)
        and isinstance(mod.down_proj, nn.Parameter)
        and mod.gate_up_proj.ndim == 3
        and mod.down_proj.ndim == 3
    )


def _is_modulelist_moe_experts(mod: Any) -> bool:
    return (
        isinstance(mod, nn.ModuleList)
        and len(mod) > 0
        and _is_dense_mlp(mod[0])
    )


def _is_unit_offset_norm(norm: nn.Module | None) -> bool:
    """Detect Gemma/Gemma2/Gemma3 RMSNorm where scale is (1.0 + weight).

    Gemma4RMSNorm and Gemma3nRMSNorm use raw `weight` (not 1 + weight).
    """
    if norm is None:
        return False
    explicit = getattr(norm, "_is_unit_offset_rmsnorm", None)
    if explicit is not None:
        return bool(explicit)
    cls_name = type(norm).__name__.lower()
    if "rmsnorm" in cls_name:
        if "gemma4" in cls_name or "gemma3n" in cls_name:
            return False
        if "gemma" in cls_name:
            return True
    return False


def get_rmsnorm_eps(norm: nn.Module) -> float:
    for attr in ("variance_epsilon", "eps", "epsilon"):
        val = getattr(norm, attr, None)
        if val is not None:
            return float(val)
    return 1e-6


def set_rmsnorm_eps(norm: nn.Module, new_eps: float) -> None:
    for attr in ("variance_epsilon", "eps", "epsilon"):
        if hasattr(norm, attr):
            setattr(norm, attr, float(new_eps))
            return
    raise AttributeError(f"Norm module {type(norm).__name__} has no eps/variance_epsilon attribute")


def get_effective_rmsnorm_weight_fp32(norm: nn.Module) -> tuple[torch.Tensor, float, bool]:
    """Return (effective_gamma_fp32, eps, is_unit_offset) for an RMSNorm module."""
    if not hasattr(norm, "weight") or norm.weight is None:
        raise ValueError(f"Norm module {type(norm).__name__} has no weight parameter")
    w = norm.weight.detach().float()
    unit_offset = _is_unit_offset_norm(norm)
    eff_w = (1.0 + w) if unit_offset else w.clone()
    eps = get_rmsnorm_eps(norm)
    return eff_w, eps, unit_offset


def apply_rmsnorm_fp32(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Exact fp32 RMSNorm: x * rsqrt(mean(x^2) + eps) * weight."""
    x_fp32 = x.float()
    w_fp32 = weight.float().to(device=x_fp32.device)
    inv_rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    return x_fp32 * inv_rms * w_fp32


def infer_activation_name(act_fn: Any) -> str:
    """Resolve canonical activation name ('silu', 'gelu_tanh', 'gelu', 'relu')."""
    if act_fn is None:
        return "silu"
    cls_name = type(act_fn).__name__.lower()
    if "silu" in cls_name or "swish" in cls_name:
        return "silu"
    if (
        "pytorchgelutanh" in cls_name
        or "gelutanh" in cls_name
        or "newgelu" in cls_name
        or "fastgelu" in cls_name
    ):
        return "gelu_tanh"
    if "gelu" in cls_name:
        approx = getattr(act_fn, "approximate", "none")
        return "gelu_tanh" if approx == "tanh" else "gelu"
    if "relu" in cls_name:
        return "relu"
    fn_name = getattr(act_fn, "__name__", "").lower()
    if "silu" in fn_name:
        return "silu"
    if "gelu" in fn_name:
        return "gelu_tanh" if "tanh" in fn_name else "gelu"
    if "relu" in fn_name:
        return "relu"
    return "silu"


def apply_activation_fp32(x: torch.Tensor, act_name: str) -> torch.Tensor:
    x_fp32 = x.float()
    if act_name == "silu":
        return F.silu(x_fp32)
    if act_name == "gelu_tanh":
        return F.gelu(x_fp32, approximate="tanh")
    if act_name == "gelu":
        return F.gelu(x_fp32, approximate="none")
    if act_name == "relu":
        return F.relu(x_fp32)
    raise ValueError(f"Unsupported activation name: '{act_name}'")


@dataclass
class LayerSpec:
    """Resolved architectural specification for a single decoder layer."""

    layer_idx: int
    layer: nn.Module
    kind: str  # "dense" | "moe" | "moe_shared" | "parallel_dense_moe"
    d_model: int
    d_act: int  # dense intermediate dim (or d_exp for pure MoE)
    self_attn: nn.Module | None
    mlp_block: nn.Module
    dense_mlp: nn.Module | None = None
    experts: nn.Module | None = None
    experts_format: str = "none"  # "none" | "fused_3d" | "module_list"
    router: nn.Module | None = None
    shared_expert: nn.Module | None = None
    d_dense: int | None = None
    num_experts: int | None = None
    top_k: int | None = None
    d_exp: int | None = None
    norm_topk_prob: bool = False
    pre_attn_norm: nn.Module | None = None
    post_attn_norm: nn.Module | None = None
    pre_mlp_norm: nn.Module | None = None
    post_ffn_norm: nn.Module | None = None
    post_ffn_norm_2: nn.Module | None = None
    has_post_attn_norm: bool = False
    has_post_ffn_norm: bool = False
    norm_regime: str = "pre_norm"  # "pre_norm" | "hybrid_pre_post_norm" | "post_norm"
    act_name: str = "silu"

    @property
    def is_moe(self) -> bool:
        return self.kind in ("moe", "moe_shared", "parallel_dense_moe")


def _locate_backbone_and_layers(model: nn.Module) -> tuple[nn.Module, nn.ModuleList]:
    candidates = [
        ("model", "language_model"),
        ("language_model",),
        ("model",),
        (),
    ]
    for path in candidates:
        cur: Any = model
        ok = True
        for attr in path:
            if hasattr(cur, attr) and getattr(cur, attr) is not None:
                cur = getattr(cur, attr)
            else:
                ok = False
                break
        if ok and hasattr(cur, "layers"):
            layers = getattr(cur, "layers")
            if isinstance(layers, (nn.ModuleList, list, tuple)) and len(layers) > 0:
                return cur, layers  # type: ignore[return-value]
    raise ValueError(
        f"Could not locate transformer layers on {type(model).__name__}. "
        "Checked model.language_model.layers, language_model.layers, model.layers, layers."
    )


def _resolve_layer_norms(layer: nn.Module) -> dict[str, Any]:
    """Detect pre-norm vs Gemma-2 hybrid pre+post-norm vs OLMo-3 post-norm sites.

    Standard HuggingFace pre-norm (Llama, Qwen2, Qwen3, Qwen3Moe, OLMoE):
      - input_layernorm -> pre_attn_norm
      - post_attention_layernorm -> pre_mlp_norm (NOT a post-attn residual norm!)
      - has_post_attn_norm = False, has_post_ffn_norm = False

    Gemma-2 hybrid pre+post-norm:
      - input_layernorm -> pre_attn_norm
      - post_attention_layernorm -> TRUE post_attn_norm (applied to attn output before residual add)
      - pre_feedforward_layernorm -> pre_mlp_norm
      - post_feedforward_layernorm -> TRUE post_ffn_norm (applied to MLP output before residual add)
      - has_post_attn_norm = True, has_post_ffn_norm = True

    OLMo-2 / OLMo-3 post-norm:
      - No input_layernorm / pre_feedforward_layernorm
      - post_attention_layernorm -> TRUE post_attn_norm
      - post_feedforward_layernorm -> TRUE post_ffn_norm
      - has_post_attn_norm = True, has_post_ffn_norm = True
    """
    input_ln = getattr(layer, "input_layernorm", None)
    post_attn_ln = getattr(layer, "post_attention_layernorm", None)
    pre_ffn_ln = getattr(layer, "pre_feedforward_layernorm", None)
    post_ffn_ln = getattr(layer, "post_feedforward_layernorm", None)
    post_ffn_ln_1 = getattr(layer, "post_feedforward_layernorm_1", None)
    post_ffn_ln_2 = getattr(layer, "post_feedforward_layernorm_2", None)

    has_explicit_post_ffn = (
        post_ffn_ln is not None or post_ffn_ln_1 is not None or post_ffn_ln_2 is not None
    )

    if has_explicit_post_ffn:
        eff_post_ffn = post_ffn_ln if post_ffn_ln is not None else post_ffn_ln_1
        has_pre_norms = (input_ln is not None) or (pre_ffn_ln is not None)
        regime = "hybrid_pre_post_norm" if has_pre_norms else "post_norm"
        return {
            "pre_attn_norm": input_ln,
            "post_attn_norm": post_attn_ln,
            "pre_mlp_norm": pre_ffn_ln,
            "post_ffn_norm": eff_post_ffn,
            "post_ffn_norm_2": post_ffn_ln_2,
            "has_post_attn_norm": post_attn_ln is not None,
            "has_post_ffn_norm": True,
            "norm_regime": regime,
        }

    # Standard pre-norm (Llama, Qwen2, Qwen3, Qwen3Moe, OLMoE, synthetic)
    return {
        "pre_attn_norm": input_ln,
        "post_attn_norm": None,
        "pre_mlp_norm": post_attn_ln,
        "post_ffn_norm": None,
        "post_ffn_norm_2": None,
        "has_post_attn_norm": False,
        "has_post_ffn_norm": False,
        "norm_regime": "pre_norm",
    }


def _infer_moe_top_k(mlp_mod: nn.Module, model: nn.Module) -> int:
    for obj in (mlp_mod, getattr(model, "config", None)):
        if obj is None:
            continue
        for attr in ("top_k", "top_k_experts", "num_experts_per_tok", "num_selected_experts"):
            val = getattr(obj, attr, None)
            if val is not None:
                return int(val)
    return 8


def _infer_norm_topk_prob(mlp_mod: nn.Module, model: nn.Module) -> bool:
    for obj in (mlp_mod, getattr(model, "config", None)):
        if obj is None:
            continue
        val = getattr(obj, "norm_topk_prob", None)
        if val is not None:
            return bool(val)
    return False


def _resolve_router(mlp_mod: nn.Module, layer: nn.Module) -> nn.Module | None:
    for owner in (mlp_mod, layer):
        for attr in ("gate", "router"):
            mod = getattr(owner, attr, None)
            if isinstance(mod, nn.Module):
                return mod
    return None


@dataclass
class ModelAdapter:
    """Unified adapter over supported causal LM architectures."""

    model: nn.Module
    arch: str
    backbone: nn.Module
    embed_tokens: nn.Module | None
    final_norm: nn.Module | None
    lm_head: nn.Module | None
    layers: list[LayerSpec]
    d_model: int
    vocab_size: int
    is_moe: bool
    has_post_ffn_norm: bool
    has_post_attn_norm: bool
    norm_warnings: list[str] = field(default_factory=list)
    tied_embeddings: bool = False

    @property
    def n_layers(self) -> int:
        return len(self.layers)

    def get_layer(self, layer_idx: int) -> LayerSpec:
        if layer_idx < 0:
            layer_idx = self.n_layers + layer_idx
        if not (0 <= layer_idx < self.n_layers):
            raise IndexError(f"layer_idx {layer_idx} out of range [0, {self.n_layers})")
        return self.layers[layer_idx]

    def extract_dense_mlp_weights_fp32(self, layer_idx: int) -> dict[str, Any]:
        """Extract frozen fp32 MLP + pre-MLP norm weights for donor graft export."""
        spec = self.get_layer(layer_idx)
        if spec.dense_mlp is None:
            raise ValueError(
                f"Layer {layer_idx} ({spec.kind}) has no dense_mlp for dense weight extraction"
            )
        mlp = spec.dense_mlp
        w_gate = mlp.gate_proj.weight.detach().float()
        w_up = mlp.up_proj.weight.detach().float()
        w_down = mlp.down_proj.weight.detach().float()

        if spec.pre_mlp_norm is not None:
            norm_w, norm_eps, _ = get_effective_rmsnorm_weight_fp32(spec.pre_mlp_norm)
        else:
            norm_w = torch.ones(spec.d_model, dtype=torch.float32)
            norm_eps = 1e-6

        post_ffn_w = None
        post_ffn_eps = None
        if spec.post_ffn_norm is not None:
            post_ffn_w, post_ffn_eps, _ = get_effective_rmsnorm_weight_fp32(spec.post_ffn_norm)

        return {
            "l_A": int(layer_idx),
            "d_model_A": int(spec.d_model),
            "d_act_A": int(w_gate.shape[0]),
            "W_gate": w_gate,
            "W_up": w_up,
            "W_down": w_down,
            "norm_weight": norm_w,
            "norm_eps": float(norm_eps),
            "act_name": spec.act_name,
            "has_post_ffn_norm": bool(spec.has_post_ffn_norm),
            "post_ffn_norm_weight": post_ffn_w,
            "post_ffn_norm_eps": post_ffn_eps,
        }

    def summary(self) -> dict[str, Any]:
        return {
            "arch": self.arch,
            "n_layers": self.n_layers,
            "d_model": self.d_model,
            "vocab_size": self.vocab_size,
            "is_moe": self.is_moe,
            "has_post_ffn_norm": self.has_post_ffn_norm,
            "has_post_attn_norm": self.has_post_attn_norm,
            "tied_embeddings": self.tied_embeddings,
            "layer_kinds": sorted({l.kind for l in self.layers}),
            "norm_regimes": sorted({l.norm_regime for l in self.layers}),
            "norm_warnings": list(self.norm_warnings),
        }


def inspect_model(model: nn.Module, warn_on_post_norm: bool = True) -> ModelAdapter:
    """Resolve model backbone, layers, MLP/MoE/router modules, and post-norm sites."""
    backbone, raw_layers = _locate_backbone_and_layers(model)
    arch = type(model).__name__

    embed_tokens = getattr(backbone, "embed_tokens", None)
    if embed_tokens is None:
        embed_tokens = getattr(model, "embed_tokens", None)
    final_norm = getattr(backbone, "norm", None)
    if final_norm is None:
        final_norm = getattr(backbone, "final_layernorm", None)
    lm_head = getattr(model, "lm_head", None)

    specs: list[LayerSpec] = []
    for idx, layer in enumerate(raw_layers):
        norms = _resolve_layer_norms(layer)
        self_attn = getattr(layer, "self_attn", None)

        has_parallel_moe = (
            getattr(layer, "enable_moe_block", False)
            and hasattr(layer, "mlp")
            and _is_dense_mlp(layer.mlp)
            and hasattr(layer, "experts")
            and _is_fused_3d_moe_experts(layer.experts)
        )
        if has_parallel_moe:
            dense_mlp = layer.mlp
            experts = layer.experts
            d_model = int(dense_mlp.down_proj.out_features)
            d_dense = int(dense_mlp.down_proj.in_features)
            num_experts = int(experts.down_proj.shape[0])
            d_exp = int(experts.down_proj.shape[2])
            specs.append(
                LayerSpec(
                    layer_idx=idx,
                    layer=layer,
                    kind="parallel_dense_moe",
                    d_model=d_model,
                    d_act=d_dense,
                    self_attn=self_attn,
                    mlp_block=dense_mlp,
                    dense_mlp=dense_mlp,
                    experts=experts,
                    experts_format="fused_3d",
                    router=_resolve_router(dense_mlp, layer),
                    d_dense=d_dense,
                    num_experts=num_experts,
                    top_k=_infer_moe_top_k(layer, model),
                    d_exp=d_exp,
                    norm_topk_prob=_infer_norm_topk_prob(layer, model),
                    act_name=infer_activation_name(dense_mlp.act_fn),
                    **norms,
                )
            )
            continue

        mlp_mod = getattr(layer, "mlp", None)
        if mlp_mod is None:
            raise ValueError(f"Layer {idx} of {arch} has no 'mlp' attribute")

        if hasattr(mlp_mod, "experts") and (
            _is_fused_3d_moe_experts(mlp_mod.experts)
            or _is_modulelist_moe_experts(mlp_mod.experts)
        ):
            experts = mlp_mod.experts
            if _is_fused_3d_moe_experts(experts):
                experts_format = "fused_3d"
                num_experts = int(experts.down_proj.shape[0])
                d_model = int(experts.down_proj.shape[1])
                d_exp = int(experts.down_proj.shape[2])
                act_name = infer_activation_name(experts.act_fn)
            else:
                experts_format = "module_list"
                num_experts = len(experts)
                d_model = int(experts[0].down_proj.out_features)
                d_exp = int(experts[0].down_proj.in_features)
                act_name = infer_activation_name(experts[0].act_fn)

            shared = getattr(mlp_mod, "shared_expert", None)
            if shared is not None and _is_dense_mlp(shared):
                kind = "moe_shared"
                d_dense = int(shared.down_proj.in_features)
            else:
                kind = "moe"
                shared = None
                d_dense = None

            specs.append(
                LayerSpec(
                    layer_idx=idx,
                    layer=layer,
                    kind=kind,
                    d_model=d_model,
                    d_act=d_exp,
                    self_attn=self_attn,
                    mlp_block=mlp_mod,
                    dense_mlp=None,
                    experts=experts,
                    experts_format=experts_format,
                    router=_resolve_router(mlp_mod, layer),
                    shared_expert=shared,
                    d_dense=d_dense,
                    num_experts=num_experts,
                    top_k=_infer_moe_top_k(mlp_mod, model),
                    d_exp=d_exp,
                    norm_topk_prob=_infer_norm_topk_prob(mlp_mod, model),
                    act_name=act_name,
                    **norms,
                )
            )
        elif _is_dense_mlp(mlp_mod):
            d_model = int(mlp_mod.down_proj.out_features)
            d_dense = int(mlp_mod.down_proj.in_features)
            specs.append(
                LayerSpec(
                    layer_idx=idx,
                    layer=layer,
                    kind="dense",
                    d_model=d_model,
                    d_act=d_dense,
                    self_attn=self_attn,
                    mlp_block=mlp_mod,
                    dense_mlp=mlp_mod,
                    d_dense=d_dense,
                    act_name=infer_activation_name(mlp_mod.act_fn),
                    **norms,
                )
            )
        else:
            raise ValueError(
                f"Layer {idx} mlp ({type(mlp_mod).__name__}) of {arch} is neither a recognized "
                "dense MLP nor a recognized MoE block."
            )

    d_model = specs[0].d_model
    if embed_tokens is not None and hasattr(embed_tokens, "weight"):
        vocab_size = int(embed_tokens.weight.shape[0])
    elif lm_head is not None and hasattr(lm_head, "weight"):
        vocab_size = int(lm_head.weight.shape[0])
    else:
        vocab_size = int(getattr(getattr(model, "config", None), "vocab_size", 0))

    tied_embeddings = False
    if (
        embed_tokens is not None
        and lm_head is not None
        and hasattr(embed_tokens, "weight")
        and hasattr(lm_head, "weight")
    ):
        tied_embeddings = embed_tokens.weight.data_ptr() == lm_head.weight.data_ptr()

    has_post_ffn_norm = any(s.has_post_ffn_norm for s in specs)
    has_post_attn_norm = any(s.has_post_attn_norm for s in specs)
    is_moe = any(s.is_moe for s in specs)

    norm_warnings: list[str] = []
    if has_post_ffn_norm:
        post_ffn_layers = [s.layer_idx for s in specs if s.has_post_ffn_norm]
        msg = (
            f"[KEYGRAFT POST-NORM ALERT] {arch} has post_feedforward_layernorm on "
            f"{len(post_ffn_layers)}/{len(specs)} layers (regimes={sorted({s.norm_regime for s in specs})}). "
            "MLP writes pass through radial post-FFN RMSNorm before residual addition; "
            "graft hooks must attach AFTER post_feedforward_layernorm."
        )
        norm_warnings.append(msg)
        if warn_on_post_norm:
            warnings.warn(msg, UserWarning, stacklevel=2)
    if has_post_attn_norm:
        post_attn_layers = [s.layer_idx for s in specs if s.has_post_attn_norm]
        msg = (
            f"[KEYGRAFT POST-NORM ALERT] {arch} has post-attention RMSNorm on "
            f"{len(post_attn_layers)}/{len(specs)} layers (applied to attention output before residual add)."
        )
        norm_warnings.append(msg)
        if warn_on_post_norm:
            warnings.warn(msg, UserWarning, stacklevel=2)

    return ModelAdapter(
        model=model,
        arch=arch,
        backbone=backbone,
        embed_tokens=embed_tokens,
        final_norm=final_norm,
        lm_head=lm_head,
        layers=specs,
        d_model=d_model,
        vocab_size=vocab_size,
        is_moe=is_moe,
        has_post_ffn_norm=has_post_ffn_norm,
        has_post_attn_norm=has_post_attn_norm,
        norm_warnings=norm_warnings,
        tied_embeddings=tied_embeddings,
    )


def sample_haar_orthogonal(
    d_out: int,
    d_in: int | None = None,
    seed: int | str | Sequence[Any] = 0,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Sample an exact Haar-random orthogonal or semi-orthogonal matrix in fp32.

    If d_in is None or d_in == d_out: returns Q in O(d_out) (Q^T Q = Q Q^T = I).
    If d_out > d_in: returns semi-orthogonal Q of shape [d_out, d_in] with Q^T Q = I_{d_in}.
    If d_out < d_in: returns semi-orthogonal Q of shape [d_out, d_in] with Q Q^T = I_{d_out}.
    """
    if d_in is None:
        d_in = d_out
    if d_out < 1 or d_in < 1:
        raise ValueError(f"Dimensions must be >= 1, got d_out={d_out}, d_in={d_in}")

    seed_parts = tuple(seed) if isinstance(seed, (list, tuple)) else (seed,)
    seed_int = _sha256_seed("sample_haar_orthogonal", d_out, d_in, *seed_parts)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed_int)

    if d_out >= d_in:
        g = torch.randn((d_out, d_in), generator=gen, dtype=torch.float32)
        q, r = torch.linalg.qr(g, mode="reduced")
        diag_sign = torch.sign(torch.diag(r))
        diag_sign = torch.where(diag_sign == 0.0, torch.ones_like(diag_sign), diag_sign)
        q = q * diag_sign.unsqueeze(0)
    else:
        g = torch.randn((d_in, d_out), generator=gen, dtype=torch.float32)
        q_t, r = torch.linalg.qr(g, mode="reduced")
        diag_sign = torch.sign(torch.diag(r))
        diag_sign = torch.where(diag_sign == 0.0, torch.ones_like(diag_sign), diag_sign)
        q = (q_t * diag_sign.unsqueeze(0)).transpose(0, 1).contiguous()

    return q.to(device=device)


def _validate_and_resolve_q_semi(
    Q: torch.Tensor,
    d_A: int,
    pad_extra_dim: int,
    tol: float = 1e-4,
) -> torch.Tensor:
    """Resolve Q to an exact fp32 semi-orthogonal matrix Q_semi of shape [d_A + pad_extra_dim, d_A]."""
    if pad_extra_dim < 0:
        raise ValueError(f"pad_extra_dim must be >= 0, got {pad_extra_dim}")
    d_B = d_A + int(pad_extra_dim)
    q_fp32 = Q.detach().float().cpu()
    if q_fp32.ndim != 2:
        raise ValueError(f"Q must be a 2D tensor, got shape {tuple(q_fp32.shape)}")

    if pad_extra_dim == 0:
        if q_fp32.shape != (d_A, d_A):
            raise ValueError(f"Expected Q shape ({d_A}, {d_A}), got {tuple(q_fp32.shape)}")
        q_semi = q_fp32
    else:
        if q_fp32.shape == (d_B, d_A):
            q_semi = q_fp32
        elif q_fp32.shape == (d_B, d_B):
            gram_full = q_fp32.T @ q_fp32
            err_full = float(
                torch.linalg.norm(gram_full - torch.eye(d_B, dtype=torch.float32)) / math.sqrt(d_B)
            )
            if err_full >= tol:
                raise ValueError(f"Provided square Q of shape {(d_B, d_B)} is not orthogonal (err={err_full:.3e})")
            q_semi = q_fp32[:, :d_A].contiguous()
        elif q_fp32.shape == (d_A, d_A):
            q_semi = torch.zeros((d_B, d_A), dtype=torch.float32)
            q_semi[:d_A, :] = q_fp32
        else:
            raise ValueError(
                f"For d_A={d_A}, pad_extra_dim={pad_extra_dim} (d_B={d_B}), Q must have shape "
                f"({d_B}, {d_A}), ({d_B}, {d_B}), or ({d_A}, {d_A}); got {tuple(q_fp32.shape)}"
            )

    gram = q_semi.T @ q_semi
    err = float(torch.linalg.norm(gram - torch.eye(d_A, dtype=torch.float32)) / math.sqrt(d_A))
    if not math.isfinite(err) or err >= tol:
        raise ValueError(f"Q_semi is not column-orthonormal (||Q^T Q - I||_F/sqrt(d_A) = {err:.3e} >= {tol})")
    return q_semi


def _replace_linear_weight(
    linear: nn.Linear,
    new_weight_fp32: torch.Tensor,
    new_bias_fp32: torch.Tensor | None = None,
    keep_fp32: bool = False,
) -> None:
    target_dtype = torch.float32 if keep_fp32 else linear.weight.dtype
    orig_device = linear.weight.device
    linear.out_features = int(new_weight_fp32.shape[0])
    linear.in_features = int(new_weight_fp32.shape[1])
    linear.weight = nn.Parameter(
        new_weight_fp32.to(device=orig_device, dtype=target_dtype),
        requires_grad=linear.weight.requires_grad,
    )
    if linear.bias is not None:
        if new_bias_fp32 is None:
            new_bias_fp32 = linear.bias.detach().float()
        linear.bias = nn.Parameter(
            new_bias_fp32.to(device=orig_device, dtype=target_dtype),
            requires_grad=linear.bias.requires_grad,
        )


def _set_norm_to_ones(
    norm: nn.Module,
    d_B: int,
    rms_eps_scale: float,
    keep_fp32: bool = False,
) -> None:
    target_dtype = torch.float32 if keep_fp32 else norm.weight.dtype
    orig_device = norm.weight.device
    unit_offset = _is_unit_offset_norm(norm)
    target_val = 0.0 if unit_offset else 1.0
    norm.weight = nn.Parameter(
        torch.full((d_B,), target_val, device=orig_device, dtype=target_dtype),
        requires_grad=norm.weight.requires_grad,
    )
    if rms_eps_scale != 1.0:
        old_eps = get_rmsnorm_eps(norm)
        set_rmsnorm_eps(norm, old_eps * rms_eps_scale)


def build_planted_rotated_twin(
    model: nn.Module,
    Q: torch.Tensor,
    pad_extra_dim: int = 0,
    keep_fp32: bool = False,
) -> nn.Module:
    """Construct an exact gauge-rotated twin B_twin = Q * A for G0_PLANTED.

    For every pre-norm RMSNorm + residual write:
      - E_twin = E @ Q_semi^T                        ([V, d_B])
      - W_in_twin = sqrt(d_A/d_B) * W_in @ diag(gamma) @ Q_semi^T, gamma_twin = 1_{d_B}
      - W_out_twin = Q_semi @ W_out                  (and b_out_twin = Q_semi @ b_out)
      - W_U_twin = sqrt(d_A/d_B) * W_U @ diag(gamma_final) @ Q_semi^T, gamma_final_twin = 1_{d_B}
      - eps_twin = (d_A / d_B) * eps_A so RMS_{d_B}(Q_semi x) = sqrt(d_A/d_B) * RMS_{d_A}(x) exactly!

    All rotation algebra runs strictly in fp32. By default (`keep_fp32=False`) weights cast back to
    the source model's dtype; pass `keep_fp32=True` for exact <1e-4 G0_PLANTED parity checks on bf16
    models (converting twin parameters to fp32). Unties embed_tokens and lm_head cleanly before rotating.
    """
    src_adapter = inspect_model(model, warn_on_post_norm=False)
    if src_adapter.has_post_ffn_norm or src_adapter.has_post_attn_norm:
        raise NotImplementedError(
            f"build_planted_rotated_twin requires a standard pre-norm model without post-norm sites; "
            f"{src_adapter.arch} has has_post_ffn_norm={src_adapter.has_post_ffn_norm}, "
            f"has_post_attn_norm={src_adapter.has_post_attn_norm}."
        )

    d_A = src_adapter.d_model
    d_B = d_A + int(pad_extra_dim)
    q_semi = _validate_and_resolve_q_semi(Q, d_A=d_A, pad_extra_dim=pad_extra_dim)  # [d_B, d_A] fp32 CPU
    rms_eps_scale = float(d_A) / float(d_B)
    in_scale = math.sqrt(rms_eps_scale)

    twin = copy.deepcopy(model)
    if keep_fp32:
        twin = twin.float()
    adapter = inspect_model(twin, warn_on_post_norm=False)

    # Untie lm_head from embed_tokens BEFORE rotating either tensor.
    if adapter.embed_tokens is None or adapter.lm_head is None:
        raise ValueError("Model must have both embed_tokens and lm_head for build_planted_rotated_twin")
    if adapter.tied_embeddings:
        adapter.lm_head.weight = nn.Parameter(
            adapter.lm_head.weight.detach().clone(),
            requires_grad=adapter.lm_head.weight.requires_grad,
        )
        if hasattr(twin, "config") and hasattr(twin.config, "tie_word_embeddings"):
            twin.config.tie_word_embeddings = False

    with torch.no_grad():
        # 1. Rotate token embeddings: E_twin = E @ Q_semi^T -> [V, d_B]
        emb_w = adapter.embed_tokens.weight
        emb_dev = emb_w.device
        emb_dtype = torch.float32 if keep_fp32 else emb_w.dtype
        q_dev = q_semi.to(device=emb_dev)
        new_emb = emb_w.detach().float() @ q_dev.transpose(0, 1)
        adapter.embed_tokens.embedding_dim = d_B
        adapter.embed_tokens.weight = nn.Parameter(
            new_emb.to(device=emb_dev, dtype=emb_dtype),
            requires_grad=emb_w.requires_grad,
        )

        # 2. Rotate each decoder layer
        for spec in adapter.layers:
            # --- Attention block ---
            if spec.self_attn is None:
                raise ValueError(f"Layer {spec.layer_idx} has no self_attn module")

            if spec.pre_attn_norm is not None:
                gamma_attn, _, _ = get_effective_rmsnorm_weight_fp32(spec.pre_attn_norm)
                _set_norm_to_ones(
                    spec.pre_attn_norm, d_B=d_B, rms_eps_scale=rms_eps_scale, keep_fp32=keep_fp32
                )
            else:
                gamma_attn = torch.ones(d_A, dtype=torch.float32)

            # Absorb gamma_attn into q_proj, k_proj, v_proj: W_in <- in_scale * W_in @ diag(gamma) @ Q^T
            for proj_name in ("q_proj", "k_proj", "v_proj"):
                proj = getattr(spec.self_attn, proj_name, None)
                if proj is None:
                    raise ValueError(f"Layer {spec.layer_idx}.self_attn missing {proj_name}")
                dev = proj.weight.device
                q_d = q_semi.to(device=dev)
                g_d = gamma_attn.to(device=dev)
                w_fp32 = proj.weight.detach().float()
                w_new = (in_scale * (w_fp32 * g_d.unsqueeze(0))) @ q_d.transpose(0, 1)
                _replace_linear_weight(proj, w_new, keep_fp32=keep_fp32)

            # Left-rotate attention output projection: W_o <- Q @ W_o, b_o <- Q @ b_o
            o_proj = getattr(spec.self_attn, "o_proj", None)
            if o_proj is None:
                raise ValueError(f"Layer {spec.layer_idx}.self_attn missing o_proj")
            dev = o_proj.weight.device
            q_d = q_semi.to(device=dev)
            w_o_new = q_d @ o_proj.weight.detach().float()
            b_o_new = (q_d @ o_proj.bias.detach().float()) if o_proj.bias is not None else None
            _replace_linear_weight(o_proj, w_o_new, b_o_new, keep_fp32=keep_fp32)

            # --- MLP / MoE block ---
            if spec.pre_mlp_norm is not None:
                gamma_mlp, _, _ = get_effective_rmsnorm_weight_fp32(spec.pre_mlp_norm)
                _set_norm_to_ones(
                    spec.pre_mlp_norm, d_B=d_B, rms_eps_scale=rms_eps_scale, keep_fp32=keep_fp32
                )
            else:
                gamma_mlp = torch.ones(d_A, dtype=torch.float32)

            if spec.dense_mlp is not None:
                for proj_name in ("gate_proj", "up_proj"):
                    proj = getattr(spec.dense_mlp, proj_name)
                    dev = proj.weight.device
                    q_d = q_semi.to(device=dev)
                    g_d = gamma_mlp.to(device=dev)
                    w_fp32 = proj.weight.detach().float()
                    w_new = (in_scale * (w_fp32 * g_d.unsqueeze(0))) @ q_d.transpose(0, 1)
                    _replace_linear_weight(proj, w_new, keep_fp32=keep_fp32)

                down_proj = spec.dense_mlp.down_proj
                dev = down_proj.weight.device
                q_d = q_semi.to(device=dev)
                w_down_new = q_d @ down_proj.weight.detach().float()
                b_down_new = (
                    (q_d @ down_proj.bias.detach().float()) if down_proj.bias is not None else None
                )
                _replace_linear_weight(down_proj, w_down_new, b_down_new, keep_fp32=keep_fp32)

            if spec.experts is not None:
                if spec.router is None:
                    raise NotImplementedError(
                        f"build_planted_rotated_twin: MoE layer {spec.layer_idx} has no resolvable router"
                    )
                if not isinstance(spec.router, nn.Linear):
                    raise NotImplementedError(
                        f"build_planted_rotated_twin does not support non-Linear MoE router "
                        f"{type(spec.router).__name__} at layer {spec.layer_idx}"
                    )
                dev = spec.router.weight.device
                q_d = q_semi.to(device=dev)
                g_d = gamma_mlp.to(device=dev)
                w_r_new = (
                    in_scale * (spec.router.weight.detach().float() * g_d.unsqueeze(0))
                ) @ q_d.transpose(0, 1)
                _replace_linear_weight(spec.router, w_r_new, keep_fp32=keep_fp32)

                if spec.experts_format == "fused_3d":
                    dev = spec.experts.gate_up_proj.device
                    dt_gu = torch.float32 if keep_fp32 else spec.experts.gate_up_proj.dtype
                    dt_dn = torch.float32 if keep_fp32 else spec.experts.down_proj.dtype
                    q_d = q_semi.to(device=dev)
                    g_d = gamma_mlp.to(device=dev)
                    gu_fp32 = spec.experts.gate_up_proj.detach().float()  # [E, 2*d_exp, d_A]
                    gu_new = torch.matmul(
                        in_scale * (gu_fp32 * g_d.view(1, 1, d_A)), q_d.transpose(0, 1)
                    )
                    spec.experts.gate_up_proj = nn.Parameter(
                        gu_new.to(device=dev, dtype=dt_gu),
                        requires_grad=spec.experts.gate_up_proj.requires_grad,
                    )
                    dn_fp32 = spec.experts.down_proj.detach().float()  # [E, d_A, d_exp]
                    dn_new = torch.matmul(q_d.unsqueeze(0), dn_fp32)  # [E, d_B, d_exp]
                    spec.experts.down_proj = nn.Parameter(
                        dn_new.to(device=dev, dtype=dt_dn),
                        requires_grad=spec.experts.down_proj.requires_grad,
                    )
                elif spec.experts_format == "module_list":
                    for exp_mod in spec.experts:  # type: ignore[union-attr]
                        for proj_name in ("gate_proj", "up_proj"):
                            proj = getattr(exp_mod, proj_name)
                            dev = proj.weight.device
                            q_d = q_semi.to(device=dev)
                            g_d = gamma_mlp.to(device=dev)
                            w_new = (
                                in_scale * (proj.weight.detach().float() * g_d.unsqueeze(0))
                            ) @ q_d.transpose(0, 1)
                            _replace_linear_weight(proj, w_new, keep_fp32=keep_fp32)
                        dp = exp_mod.down_proj
                        dev = dp.weight.device
                        q_d = q_semi.to(device=dev)
                        _replace_linear_weight(
                            dp,
                            q_d @ dp.weight.detach().float(),
                            (q_d @ dp.bias.detach().float()) if dp.bias is not None else None,
                            keep_fp32=keep_fp32,
                        )

            if spec.shared_expert is not None:
                for proj_name in ("gate_proj", "up_proj"):
                    proj = getattr(spec.shared_expert, proj_name)
                    dev = proj.weight.device
                    q_d = q_semi.to(device=dev)
                    g_d = gamma_mlp.to(device=dev)
                    w_new = (
                        in_scale * (proj.weight.detach().float() * g_d.unsqueeze(0))
                    ) @ q_d.transpose(0, 1)
                    _replace_linear_weight(proj, w_new, keep_fp32=keep_fp32)
                dp = spec.shared_expert.down_proj
                dev = dp.weight.device
                q_d = q_semi.to(device=dev)
                _replace_linear_weight(
                    dp,
                    q_d @ dp.weight.detach().float(),
                    (q_d @ dp.bias.detach().float()) if dp.bias is not None else None,
                    keep_fp32=keep_fp32,
                )

        # 3. Final norm & lm_head: W_U_twin = in_scale * W_U @ diag(gamma_final) @ Q^T
        if adapter.final_norm is not None:
            gamma_final, _, _ = get_effective_rmsnorm_weight_fp32(adapter.final_norm)
            _set_norm_to_ones(
                adapter.final_norm, d_B=d_B, rms_eps_scale=rms_eps_scale, keep_fp32=keep_fp32
            )
        else:
            gamma_final = torch.ones(d_A, dtype=torch.float32)

        dev = adapter.lm_head.weight.device
        q_d = q_semi.to(device=dev)
        g_f = gamma_final.to(device=dev)
        w_u_new = (
            in_scale * (adapter.lm_head.weight.detach().float() * g_f.unsqueeze(0))
        ) @ q_d.transpose(0, 1)
        _replace_linear_weight(adapter.lm_head, w_u_new, keep_fp32=keep_fp32)

    if hasattr(twin, "config") and hasattr(twin.config, "hidden_size"):
        twin.config.hidden_size = d_B

    # Attach exact metadata for verification / G0_PLANTED tests.
    twin._planted_Q_semi = q_semi  # [d_B, d_A] fp32 CPU
    twin._planted_meta = {
        "d_A": d_A,
        "d_B": d_B,
        "pad_extra_dim": int(pad_extra_dim),
        "rms_eps_scale": rms_eps_scale,
        "in_scale": in_scale,
        "keep_fp32": bool(keep_fp32),
    }
    return twin


DEFAULT_SANITY_PROMPTS: tuple[tuple[str, str], ...] = (
    ("The capital of France is", " Paris"),
    ("The chemical symbol for gold is", " Au"),
)


@torch.no_grad()
def run_startup_sanity(
    model: nn.Module,
    tokenizer: Any,
    device: torch.device | str = "cpu",
    prompts: Sequence[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """Fast (~2s) startup verification: lm_head tying, BOS behavior, and factual logit sanity."""
    t0 = time.perf_counter()
    adapter = inspect_model(model, warn_on_post_norm=True)
    target_device = torch.device(device)
    sanity_warnings: list[str] = list(adapter.norm_warnings)

    # Check embed / lm_head finiteness & tying
    lm_head_finite = True
    if adapter.lm_head is not None and hasattr(adapter.lm_head, "weight"):
        lm_head_finite = bool(torch.isfinite(adapter.lm_head.weight).all().item())
        if not lm_head_finite:
            sanity_warnings.append("lm_head.weight contains NaN or Inf!")

    # BOS behavior check
    bos_id = getattr(tokenizer, "bos_token_id", None)
    bos_token = getattr(tokenizer, "bos_token", None)
    sample_text = "The capital of France is"
    ids_special = tokenizer.encode(sample_text, add_special_tokens=True)
    ids_raw = tokenizer.encode(sample_text, add_special_tokens=False)
    prepends_bos = (
        len(ids_special) > len(ids_raw)
        and bos_id is not None
        and len(ids_special) > 0
        and int(ids_special[0]) == int(bos_id)
    )
    bos_info = {
        "bos_token_id": int(bos_id) if bos_id is not None else None,
        "bos_token": bos_token,
        "prepends_bos_with_special_tokens": bool(prepends_bos),
        "n_tokens_special": len(ids_special),
        "n_tokens_raw": len(ids_raw),
    }

    # Sample factual logit sanity
    test_prompts = list(prompts) if prompts is not None else list(DEFAULT_SANITY_PROMPTS)
    factual_checks: list[dict[str, Any]] = []
    all_logits_finite = True
    was_training = model.training
    model.eval()
    try:
        for prompt_str, expected_str in test_prompts:
            enc = tokenizer.encode(prompt_str, add_special_tokens=True)
            input_ids = torch.tensor([enc], dtype=torch.long, device=target_device)
            out = model(input_ids=input_ids)
            logits = out.logits if hasattr(out, "logits") else out[0]
            last_logits = logits[0, -1].float()
            finite = bool(torch.isfinite(last_logits).all().item())
            all_logits_finite = all_logits_finite and finite

            probs = F.softmax(last_logits, dim=-1)
            top_vals, top_ids = torch.topk(probs, k=min(5, probs.numel()))
            top5 = []
            for p_val, tid in zip(top_vals.tolist(), top_ids.tolist()):
                tok_str = tokenizer.decode([tid]) if hasattr(tokenizer, "decode") else str(tid)
                top5.append({"token_id": int(tid), "token": tok_str, "prob": float(p_val)})

            exp_ids = tokenizer.encode(expected_str, add_special_tokens=False)
            exp_tok_id = int(exp_ids[0]) if exp_ids else None
            exp_prob = float(probs[exp_tok_id].item()) if (exp_tok_id is not None and exp_tok_id < probs.numel()) else None
            exp_rank = (
                int((last_logits > last_logits[exp_tok_id]).sum().item()) + 1
                if (exp_tok_id is not None and exp_tok_id < last_logits.numel())
                else None
            )
            factual_checks.append(
                {
                    "prompt": prompt_str,
                    "expected": expected_str,
                    "expected_first_token_id": exp_tok_id,
                    "expected_prob": exp_prob,
                    "expected_rank": exp_rank,
                    "logits_finite": finite,
                    "top5": top5,
                }
            )
    finally:
        if was_training:
            model.train()

    if not all_logits_finite:
        sanity_warnings.append("Non-finite logits detected during startup sanity check!")

    elapsed = time.perf_counter() - t0
    passed = lm_head_finite and all_logits_finite
    return {
        "passed": passed,
        "arch": adapter.arch,
        "d_model": adapter.d_model,
        "n_layers": adapter.n_layers,
        "vocab_size": adapter.vocab_size,
        "is_moe": adapter.is_moe,
        "tied_embeddings": adapter.tied_embeddings,
        "has_post_ffn_norm": adapter.has_post_ffn_norm,
        "has_post_attn_norm": adapter.has_post_attn_norm,
        "bos_info": bos_info,
        "factual_checks": factual_checks,
        "warnings": sanity_warnings,
        "elapsed_sec": float(elapsed),
    }
