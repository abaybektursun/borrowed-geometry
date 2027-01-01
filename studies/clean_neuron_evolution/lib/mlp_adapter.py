"""Unified fp32 MLP adapter for OLMo-3, OLMo-2, OLMo-1, Qwen2/2.5, Llama-3 (SwiGLU)
and Pythia/GPT-NeoX (biased GELU).

All weight extractions, LayerNorm/RMSNorm folds, IO captures, Gate-0 parity checks,
and marked-token-only ablations run strictly in fp32 (or fp64 for orthogonal basis
generation). Fails loud on unsupported layouts or parity violations.
"""
from __future__ import annotations

import math
from typing import Dict, Literal, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .schema import (
    ArchKind,
    MLPWeightsFP32,
    ModelFamily,
)

TokenPositions = Union[
    None,
    Sequence[int],
    torch.Tensor,
    np.ndarray,
    Tuple[Sequence[int], Sequence[int]],
]


def _detect_gelu_approx(act_module: nn.Module, config=None) -> Literal["none", "tanh"]:
    """Detect whether a GELU activation module uses exact erf ('none') or 'tanh'."""
    approx = getattr(act_module, "approximate", None)
    if approx in ("none", "tanh"):
        return approx
    cls_name = type(act_module).__name__.lower()
    if "new" in cls_name or "fast" in cls_name or "tanh" in cls_name:
        return "tanh"
    if config is not None:
        hidden_act = str(getattr(config, "hidden_act", "")).lower()
        if hidden_act in ("gelu_new", "gelu_fast", "gelu_pytorch_tanh"):
            return "tanh"
    return "none"


def _rms_norm_unit(x: torch.Tensor, eps: float) -> torch.Tensor:
    """Return x / sqrt(mean(x^2) + eps) strictly in fp32."""
    x32 = x.to(torch.float32)
    inv_rms = torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    return x32 * inv_rms


def _layer_norm_unit(x: torch.Tensor, eps: float) -> torch.Tensor:
    """Return (x - mean(x)) / sqrt(var(x, unbiased=False) + eps) strictly in fp32."""
    x32 = x.to(torch.float32)
    mean = x32.mean(dim=-1, keepdim=True)
    var = (x32 - mean).pow(2).mean(dim=-1, keepdim=True)
    return (x32 - mean) * torch.rsqrt(var + float(eps))


def _norm_eps(norm_module: nn.Module) -> float:
    for attr in ("eps", "variance_epsilon"):
        val = getattr(norm_module, attr, None)
        if val is not None:
            return float(val)
    if "olmolayernorm" in type(norm_module).__name__.lower():
        return 1e-5
    raise AttributeError(f"Norm module {type(norm_module).__name__} has neither eps nor variance_epsilon")


def _is_rms_norm(norm_module: nn.Module) -> bool:
    """Distinguish RMSNorm from LayerNorm (including non-parametric OlmoLayerNorm)."""
    cls_name = type(norm_module).__name__.lower()
    if "rms" in cls_name:
        return True
    if isinstance(norm_module, nn.LayerNorm) or "layernorm" in cls_name or "layer_norm" in cls_name:
        return False
    return getattr(norm_module, "bias", None) is None and not hasattr(norm_module, "normalized_shape")


def _detect_olmo_family(layers: Sequence[nn.Module], model_type: str) -> Literal["olmo3", "olmo2", "olmo1"]:
    """Auto-detect Post-Norm OLMo-2/3 (has post_feedforward_layernorm) vs Pre-LN OLMo-1."""
    if not layers:
        raise ValueError("Model has zero decoder layers")
    layer0 = layers[0]
    has_post_ff = hasattr(layer0, "post_feedforward_layernorm")
    has_post_attn = hasattr(layer0, "post_attention_layernorm")
    if has_post_ff:
        if model_type in ("olmo3", "olmo2"):
            return model_type  # type: ignore[return-value]
        return "olmo2" if model_type in ("olmo", "olmo1") else "olmo3"
    if has_post_attn:
        return "olmo1"
    if model_type in ("olmo3", "olmo2", "olmo1"):
        return model_type  # type: ignore[return-value]
    return "olmo3"


def _parse_token_positions(
    token_positions: TokenPositions,
    batch_size: int,
    seq_len: int,
    device: torch.device,
):
    """Normalize token_positions into a canonical indexing spec.

    Supported formats:
      - None: all positions -> ("all", None)
      - Tuple (batch_idx, seq_idx): explicit (b, t) pairs -> ("pairs", (b_t, s_t))
      - 2D bool tensor/array [B, T]: boolean mask -> ("mask", mask_t)
      - 2D int tensor/array [N, 2]: explicit (b, t) pairs -> ("pairs", (b_t, s_t))
      - 1D int sequence/tensor/array [K]: sequence positions applied to every batch item -> ("seq_1d", pos_t)
    """
    if token_positions is None:
        return ("all", None)

    if isinstance(token_positions, tuple) and len(token_positions) == 2:
        b_idx = torch.as_tensor(token_positions[0], dtype=torch.long, device=device)
        s_idx = torch.as_tensor(token_positions[1], dtype=torch.long, device=device)
        if b_idx.ndim != 1 or s_idx.ndim != 1 or b_idx.shape != s_idx.shape:
            raise ValueError(f"Pair token_positions must have matching 1D shapes, got {b_idx.shape} and {s_idx.shape}")
        return ("pairs", (b_idx, s_idx))

    if isinstance(token_positions, torch.Tensor):
        t = token_positions.to(device=device)
    else:
        arr = np.asarray(token_positions)
        if arr.dtype == np.bool_:
            t = torch.as_tensor(arr, dtype=torch.bool, device=device)
        else:
            t = torch.as_tensor(arr, dtype=torch.long, device=device)

    if t.dtype == torch.bool:
        if t.shape != (batch_size, seq_len):
            raise ValueError(f"Boolean token_positions mask must have shape {(batch_size, seq_len)}, got {tuple(t.shape)}")
        return ("mask", t)

    t = t.to(dtype=torch.long)
    if t.ndim == 1:
        return ("seq_1d", t)
    if t.ndim == 2 and t.shape[1] == 2:
        return ("pairs", (t[:, 0], t[:, 1]))
    raise ValueError(f"Unsupported token_positions shape {tuple(t.shape)}")


def _index_positions(tensor: torch.Tensor, spec) -> torch.Tensor:
    kind, val = spec
    if kind == "all":
        return tensor
    if kind == "seq_1d":
        return tensor[:, val, :]
    if kind == "pairs":
        b_idx, s_idx = val
        return tensor[b_idx, s_idx, :]
    if kind == "mask":
        return tensor[val]
    raise ValueError(f"Unknown position spec kind: {kind}")


def make_random_rotation_basis(
    d_mlp: int, seed: int, n_rows: Optional[int] = None
) -> np.ndarray:
    """Generate Haar-uniform orthonormal rows in O(d_mlp) in fp64 via QR.

    Uses Mezzadri (2007) diagonal sign correction. When ``n_rows`` is given
    (``n_rows < d_mlp``), computes a thin QR of a ``(d_mlp, n_rows)`` Gaussian
    matrix and returns ``Q.T`` of shape ``(n_rows, d_mlp)`` — identically
    distributed to the first ``n_rows`` rows of a full Haar-uniform orthogonal
    matrix by Stiefel manifold invariance, in O(d_mlp * n_rows^2) time.
    """
    if d_mlp <= 0:
        raise ValueError(f"d_mlp must be positive, got {d_mlp}")
    k = d_mlp if n_rows is None else int(n_rows)
    if k <= 0 or k > d_mlp:
        raise ValueError(f"n_rows must be in [1, {d_mlp}], got {k}")
    rng = np.random.default_rng(int(seed))
    g = rng.standard_normal((d_mlp, k), dtype=np.float64)
    q, r = np.linalg.qr(g, mode="reduced")
    diag = np.diag(r)
    signs = np.where(diag >= 0.0, 1.0, -1.0)
    q = q * signs[None, :]
    if n_rows is not None:
        return np.ascontiguousarray(q.T, dtype=np.float64)
    return np.ascontiguousarray(q, dtype=np.float64)


SupportedModelFamily = Union[ModelFamily, Literal["olmo1", "qwen2", "llama"]]
_SWIGLU_FAMILIES = ("olmo3", "olmo2", "olmo1", "qwen2", "llama")
_PRE_LN_POST_ATTN_FAMILIES = ("gpt_neox", "olmo1", "qwen2", "llama")


class MLPAdapter:
    """Unified fp32 MLP adapter for OLMo-1/2/3, Qwen2/2.5, Llama-3 (SwiGLU), and GPT-NeoX/Pythia (biased GELU)."""

    def __init__(
        self,
        model: nn.Module,
        model_family: SupportedModelFamily,
        layers: Sequence[nn.Module],
        gelu_approx: Literal["none", "tanh"] = "none",
    ) -> None:
        self.model = model
        self.model_family: SupportedModelFamily = model_family
        self.layers = list(layers)
        self.n_layers = len(self.layers)
        if self.n_layers == 0:
            raise ValueError("Model has zero decoder layers")

        if model_family in _SWIGLU_FAMILIES:
            self.arch: ArchKind = "swiglu"
            self.gelu_approx: Literal["none", "tanh"] = "none"
            self._validate_swiglu_layers()
            w_down = self.layers[0].mlp.down_proj.weight
            self.d_model = int(w_down.shape[0])
            self.d_mlp = int(w_down.shape[1])
        elif model_family == "gpt_neox":
            self.arch = "gelu_bias"
            self.gelu_approx = gelu_approx
            self._validate_gpt_neox_layers()
            w_in = self.layers[0].mlp.dense_h_to_4h.weight
            self.d_mlp = int(w_in.shape[0])
            self.d_model = int(w_in.shape[1])
        else:
            raise ValueError(f"Unsupported model_family: {model_family}")

    def _validate_swiglu_layers(self) -> None:
        for i, layer in enumerate(self.layers):
            if self.model_family in ("qwen2", "llama"):
                if not hasattr(layer, "post_attention_layernorm"):
                    raise AttributeError(
                        f"Layer {i} ({self.model_family}) missing .post_attention_layernorm"
                    )
            if not hasattr(layer, "mlp"):
                raise AttributeError(f"Layer {i} missing .mlp")
            mlp = layer.mlp
            for attr in ("gate_proj", "up_proj", "down_proj", "act_fn"):
                if not hasattr(mlp, attr):
                    raise AttributeError(f"Layer {i}.mlp missing .{attr}")
            for proj in ("gate_proj", "up_proj", "down_proj"):
                if getattr(getattr(mlp, proj), "bias", None) is not None:
                    raise ValueError(f"Layer {i}.mlp.{proj} unexpectedly has a bias")

    def _validate_gpt_neox_layers(self) -> None:
        for i, layer in enumerate(self.layers):
            if not hasattr(layer, "post_attention_layernorm"):
                raise AttributeError(f"Layer {i} missing .post_attention_layernorm")
            if not hasattr(layer, "mlp"):
                raise AttributeError(f"Layer {i} missing .mlp")
            mlp = layer.mlp
            for attr in ("dense_h_to_4h", "dense_4h_to_h", "act"):
                if not hasattr(mlp, attr):
                    raise AttributeError(f"Layer {i}.mlp missing .{attr}")

    @classmethod
    def from_model(cls, model: nn.Module) -> "MLPAdapter":
        """Auto-detect model architecture (olmo3, olmo2, olmo1, qwen2, llama, gpt_neox) and construct adapter."""
        config = getattr(model, "config", None)
        model_type = str(getattr(config, "model_type", "")).lower() if config is not None else ""

        if model_type in ("olmo3", "olmo2", "olmo1", "olmo"):
            tower = getattr(model, "model", model)
            layers = list(tower.layers)
            family = _detect_olmo_family(layers, model_type)
            return cls(model=model, model_family=family, layers=layers)

        if model_type in ("qwen2", "llama"):
            tower = getattr(model, "model", model)
            layers = list(tower.layers)
            return cls(model=model, model_family=model_type, layers=layers)  # type: ignore[arg-type]

        if model_type == "gpt_neox":
            tower = getattr(model, "gpt_neox", model)
            layers = list(tower.layers)
            gelu_approx = _detect_gelu_approx(layers[0].mlp.act, config=config)
            return cls(model=model, model_family="gpt_neox", layers=layers, gelu_approx=gelu_approx)

        # Structural fallback when config.model_type is absent
        if hasattr(model, "gpt_neox") and hasattr(model.gpt_neox, "layers"):
            layers = list(model.gpt_neox.layers)
            gelu_approx = _detect_gelu_approx(layers[0].mlp.act, config=config)
            return cls(model=model, model_family="gpt_neox", layers=layers, gelu_approx=gelu_approx)

        tower = getattr(model, "model", model)
        if hasattr(tower, "layers") and len(tower.layers) > 0:
            layers = list(tower.layers)
            mlp0 = getattr(layers[0], "mlp", None)
            if mlp0 is not None and hasattr(mlp0, "gate_proj") and hasattr(mlp0, "up_proj"):
                family = _detect_olmo_family(layers, model_type)
                return cls(model=model, model_family=family, layers=layers)
            if mlp0 is not None and hasattr(mlp0, "dense_h_to_4h"):
                gelu_approx = _detect_gelu_approx(mlp0.act, config=config)
                return cls(model=model, model_family="gpt_neox", layers=layers, gelu_approx=gelu_approx)

        raise ValueError(f"Unable to auto-detect supported architecture (model_type={model_type!r})")

    def _pre_mlp_norm(self, layer: int) -> Optional[nn.Module]:
        """Return the pre-MLP norm module if one exists (None for post-norm OLMo-2/3)."""
        layer_mod = self.layers[layer]
        if self.model_family in _PRE_LN_POST_ATTN_FAMILIES:
            return getattr(layer_mod, "post_attention_layernorm", None)
        return getattr(layer_mod, "pre_feedforward_layernorm", None)

    def _post_mlp_norm(self, layer: int) -> Optional[nn.Module]:
        """Return post_feedforward_layernorm on Post-Norm OLMo-2/3, else None."""
        return getattr(self.layers[layer], "post_feedforward_layernorm", None)

    def _down_proj_module(self, layer: int) -> nn.Module:
        mlp = self.layers[layer].mlp
        return mlp.down_proj if self.arch == "swiglu" else mlp.dense_4h_to_h

    def extract_neuron_weights_fp32(
        self,
        layer: int,
        neuron: int,
        fold_pre_ln: bool = True,
    ) -> MLPWeightsFP32:
        """Extract single-neuron MLP input weights strictly in fp32.

        - For gpt_neox with fold_pre_ln=True: folds post_attention_layernorm (gamma, beta)
          into (w_in, b_in) so the matching input h_in is unit-RMS centered h_hat.
        - For olmo2/olmo3 (post-norm, no pre-MLP norm): extracts exact (w_g, w_u) in fp32.
          If a pre-MLP RMSNorm is present and fold_pre_ln=True, folds its gain into (w_g, w_u).
        """
        if not (0 <= layer < self.n_layers):
            raise IndexError(f"Layer {layer} out of range [0, {self.n_layers})")
        if not (0 <= neuron < self.d_mlp):
            raise IndexError(f"Neuron {neuron} out of range [0, {self.d_mlp})")

        mlp = self.layers[layer].mlp

        if self.arch == "gelu_bias":
            w = mlp.dense_h_to_4h.weight[neuron].detach().to(torch.float32)
            b = (
                mlp.dense_h_to_4h.bias[neuron].detach().to(torch.float32)
                if mlp.dense_h_to_4h.bias is not None
                else torch.tensor(0.0, dtype=torch.float32, device=w.device)
            )
            if fold_pre_ln:
                ln = self._pre_mlp_norm(layer)
                assert ln is not None
                gamma = ln.weight.detach().to(torch.float32)
                beta = (
                    ln.bias.detach().to(torch.float32)
                    if getattr(ln, "bias", None) is not None
                    else torch.zeros_like(gamma)
                )
                w_eff = w * gamma
                b_eff = float((b + torch.dot(w, beta)).item())
            else:
                w_eff = w
                b_eff = float(b.item())
            return MLPWeightsFP32(
                arch="gelu_bias",
                w_in=w_eff.cpu().numpy().astype(np.float32, copy=True),
                b_in=b_eff,
            )

        # SwiGLU (olmo1 / olmo2 / olmo3)
        w_g = mlp.gate_proj.weight[neuron].detach().to(torch.float32)
        w_u = mlp.up_proj.weight[neuron].detach().to(torch.float32)
        pre_norm = self._pre_mlp_norm(layer)
        if fold_pre_ln and pre_norm is not None:
            gamma = getattr(pre_norm, "weight", None)
            if gamma is not None:
                gamma32 = gamma.detach().to(torch.float32)
                w_g = w_g * gamma32
                w_u = w_u * gamma32
            beta = getattr(pre_norm, "bias", None)
            if beta is not None and float(beta.detach().abs().max().item()) > 0.0:
                raise ValueError(
                    f"SwiGLU pre-MLP norm at layer {layer} has non-zero bias; "
                    "cannot fold bias into bias-free SwiGLU weights (use fold_pre_ln=False)."
                )
        return MLPWeightsFP32(
            arch="swiglu",
            w_g=w_g.cpu().numpy().astype(np.float32, copy=True),
            w_u=w_u.cpu().numpy().astype(np.float32, copy=True),
        )

    def extract_write_vector_fp32(
        self,
        layer: int,
        neuron: int,
    ) -> np.ndarray:
        """Extract single-neuron MLP write vector W_down[:, j] in fp32.

        On Post-Norm OLMo-2/3, includes post_feedforward_layernorm diagonal scaling
        weight so the vector reflects the exact effective residual-stream write direction
        and norm (Factor 2 of BPR_kl and exact OLMo upstream attribution).
        """
        if not (0 <= layer < self.n_layers):
            raise IndexError(f"Layer {layer} out of range [0, {self.n_layers})")
        if not (0 <= neuron < self.d_mlp):
            raise IndexError(f"Neuron {neuron} out of range [0, {self.d_mlp})")
        w_down = self._down_proj_module(layer).weight.detach().to(torch.float32)
        w_out = w_down[:, neuron]
        post_norm = self._post_mlp_norm(layer)
        if post_norm is not None and getattr(post_norm, "weight", None) is not None:
            w_out = w_out * post_norm.weight.detach().to(torch.float32)
        return w_out.cpu().numpy().astype(np.float32, copy=True)

    def extract_rotated_write_vector_fp32(
        self,
        layer: int,
        rot_row: Union[np.ndarray, torch.Tensor, Sequence[float]],
    ) -> np.ndarray:
        """Extract rotated virtual neuron write vector W_down @ r in fp32.

        On Post-Norm OLMo-2/3, includes post_feedforward_layernorm diagonal scaling weight.
        """
        if not (0 <= layer < self.n_layers):
            raise IndexError(f"Layer {layer} out of range [0, {self.n_layers})")
        w_down = self._down_proj_module(layer).weight.detach().to(torch.float32)
        r = torch.as_tensor(rot_row, dtype=torch.float32, device=w_down.device)
        if r.ndim != 1 or r.shape[0] != self.d_mlp:
            raise ValueError(f"rot_row must be 1D of length {self.d_mlp}, got shape {tuple(r.shape)}")
        w_out = torch.matmul(w_down, r)
        post_norm = self._post_mlp_norm(layer)
        if post_norm is not None and getattr(post_norm, "weight", None) is not None:
            w_out = w_out * post_norm.weight.detach().to(torch.float32)
        return w_out.cpu().numpy().astype(np.float32, copy=True)

    def _extract_layer_weights_fp32_torch(
        self,
        layer: int,
        fold_pre_ln: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """Vectorized full-layer weight extraction in fp32 (for fast Gate-0 parity)."""
        mlp = self.layers[layer].mlp
        if self.arch == "gelu_bias":
            W = mlp.dense_h_to_4h.weight.detach().to(torch.float32)  # [d_mlp, d_model]
            b = (
                mlp.dense_h_to_4h.bias.detach().to(torch.float32)
                if mlp.dense_h_to_4h.bias is not None
                else torch.zeros(self.d_mlp, dtype=torch.float32, device=W.device)
            )
            if fold_pre_ln:
                ln = self._pre_mlp_norm(layer)
                assert ln is not None
                gamma = ln.weight.detach().to(torch.float32)
                beta = (
                    ln.bias.detach().to(torch.float32)
                    if getattr(ln, "bias", None) is not None
                    else torch.zeros_like(gamma)
                )
                W_eff = W * gamma.unsqueeze(0)
                b_eff = b + torch.matmul(W, beta)
                return {"W_in": W_eff, "b_in": b_eff}
            return {"W_in": W, "b_in": b}

        W_g = mlp.gate_proj.weight.detach().to(torch.float32)
        W_u = mlp.up_proj.weight.detach().to(torch.float32)
        pre_norm = self._pre_mlp_norm(layer)
        if fold_pre_ln and pre_norm is not None:
            gamma = getattr(pre_norm, "weight", None)
            if gamma is not None:
                gamma32 = gamma.detach().to(torch.float32)
                W_g = W_g * gamma32.unsqueeze(0)
                W_u = W_u * gamma32.unsqueeze(0)
            beta = getattr(pre_norm, "bias", None)
            if beta is not None and float(beta.detach().abs().max().item()) > 0.0:
                raise ValueError(
                    f"SwiGLU pre-MLP norm at layer {layer} has non-zero bias; "
                    "cannot fold bias into bias-free SwiGLU weights (use fold_pre_ln=False)."
                )
        return {"W_g": W_g, "W_u": W_u}

    @torch.inference_mode()
    def capture_mlp_io_fp32(
        self,
        input_ids: torch.Tensor,
        layers: Sequence[int],
        token_positions: TokenPositions = None,
        fold_pre_ln: bool = True,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Dict[int, Dict[str, torch.Tensor]]:
        """Capture exact fp32 MLP inputs h_in and post-nonlinearity activations a.

        h_in matches extract_neuron_weights_fp32(fold_pre_ln=fold_pre_ln):
          - gpt_neox + fold_pre_ln=True: unit-RMS centered input to post_attention_layernorm
          - gpt_neox + fold_pre_ln=False: input to mlp (output of post_attention_layernorm)
          - olmo2/olmo3: exact input to mlp (raw residual stream h_L)
        a is the exact post-nonlinearity tensor entering down_proj / dense_4h_to_h.
        """
        if input_ids.ndim != 2:
            raise ValueError(f"input_ids must be 2D [B, T], got shape {tuple(input_ids.shape)}")
        batch_size, seq_len = input_ids.shape
        pos_spec = _parse_token_positions(token_positions, batch_size, seq_len, input_ids.device)

        req_layers = sorted(set(int(l) for l in layers))
        for l in req_layers:
            if not (0 <= l < self.n_layers):
                raise IndexError(f"Layer {l} out of range [0, {self.n_layers})")

        captured: Dict[int, Dict[str, torch.Tensor]] = {l: {} for l in req_layers}
        handles = []

        try:
            for l in req_layers:
                layer_mod = self.layers[l]
                pre_norm = self._pre_mlp_norm(l)

                if fold_pre_ln and pre_norm is not None:
                    eps = _norm_eps(pre_norm)
                    if not _is_rms_norm(pre_norm):
                        def _make_ln_pre_hook(lyr: int, ln_eps: float):
                            def _hook(_mod, args):
                                x = _index_positions(args[0], pos_spec)
                                captured[lyr]["h_in"] = _layer_norm_unit(x, ln_eps).detach().clone()
                            return _hook
                        handles.append(pre_norm.register_forward_pre_hook(_make_ln_pre_hook(l, eps)))
                    else:
                        def _make_rms_pre_hook(lyr: int, rms_eps: float):
                            def _hook(_mod, args):
                                x = _index_positions(args[0], pos_spec)
                                captured[lyr]["h_in"] = _rms_norm_unit(x, rms_eps).detach().clone()
                            return _hook
                        handles.append(pre_norm.register_forward_pre_hook(_make_rms_pre_hook(l, eps)))
                else:
                    def _make_mlp_pre_hook(lyr: int):
                        def _hook(_mod, args):
                            x = _index_positions(args[0], pos_spec)
                            captured[lyr]["h_in"] = x.to(torch.float32).detach().clone()
                        return _hook
                    handles.append(layer_mod.mlp.register_forward_pre_hook(_make_mlp_pre_hook(l)))

                def _make_down_pre_hook(lyr: int):
                    def _hook(_mod, args):
                        a = _index_positions(args[0], pos_spec)
                        captured[lyr]["a"] = a.to(torch.float32).detach().clone()
                    return _hook

                handles.append(self._down_proj_module(l).register_forward_pre_hook(_make_down_pre_hook(l)))

            kwargs = {}
            if attention_mask is not None:
                kwargs["attention_mask"] = attention_mask
            self.model(input_ids=input_ids, **kwargs)
        finally:
            for h in handles:
                h.remove()

        for l in req_layers:
            if "h_in" not in captured[l] or "a" not in captured[l]:
                raise RuntimeError(f"Capture hooks did not fire for layer {l}")
        return captured

    @torch.inference_mode()
    def gate0_parity_check(
        self,
        input_ids: torch.Tensor,
        layers: Sequence[int],
        fold_pre_ln: bool = True,
        tol: float = 1e-2,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, float]:
        """Recompute a from (W, h_in) in fp32 and assert relative error <= tol."""
        io = self.capture_mlp_io_fp32(
            input_ids=input_ids,
            layers=layers,
            token_positions=None,
            fold_pre_ln=fold_pre_ln,
            attention_mask=attention_mask,
        )
        errors: Dict[str, float] = {}
        max_rel_err = 0.0

        for l in sorted(set(int(x) for x in layers)):
            h_in = io[l]["h_in"].to(torch.float32)
            a_model = io[l]["a"].to(torch.float32)
            weights = self._extract_layer_weights_fp32_torch(l, fold_pre_ln=fold_pre_ln)

            if self.arch == "gelu_bias":
                z = torch.matmul(h_in, weights["W_in"].t()) + weights["b_in"]
                a_recomp = F.gelu(z, approximate=self.gelu_approx)
            else:
                g = torch.matmul(h_in, weights["W_g"].t())
                u = torch.matmul(h_in, weights["W_u"].t())
                a_recomp = F.silu(g) * u

            if not (
                torch.isfinite(h_in).all()
                and torch.isfinite(a_model).all()
                and torch.isfinite(a_recomp).all()
            ):
                raise AssertionError(
                    f"Gate-0 parity check FAILED: non-finite values at layer {l} "
                    f"(h_in_finite={bool(torch.isfinite(h_in).all().item())}, "
                    f"a_model_finite={bool(torch.isfinite(a_model).all().item())}, "
                    f"a_recomp_finite={bool(torch.isfinite(a_recomp).all().item())})"
                )

            denom = float(a_model.abs().max().item()) + 1e-8
            rel_err = float((a_recomp - a_model).abs().max().item()) / denom
            if not math.isfinite(rel_err):
                raise AssertionError(
                    f"Gate-0 parity check FAILED: non-finite rel_err={rel_err!r} at layer {l}"
                )
            errors[f"layer_{l}"] = rel_err
            if rel_err > max_rel_err:
                max_rel_err = rel_err

        errors["max_rel_err"] = max_rel_err
        if (not math.isfinite(max_rel_err)) or (max_rel_err > tol):
            raise AssertionError(
                f"Gate-0 parity check FAILED: max_rel_err={max_rel_err:.6e} > tol={tol:.6e} ({errors})"
            )
        return errors

    @torch.inference_mode()
    def ablate_marked_tokens_fp32(
        self,
        input_ids: torch.Tensor,
        layer: int,
        neuron_indices: Sequence[int],
        token_positions: TokenPositions,
        mode: Literal["zero", "mean"] = "zero",
        mean_vals: Optional[Union[torch.Tensor, np.ndarray, Sequence[float], float]] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Ablate selected neurons STRICTLY at marked token_positions, returning fp32 logits.

        All unmarked token positions and all unselected neurons remain bit-exact untouched.
        """
        if not (0 <= layer < self.n_layers):
            raise IndexError(f"Layer {layer} out of range [0, {self.n_layers})")
        if mode not in ("zero", "mean"):
            raise ValueError(f"Unsupported ablation mode: {mode!r} (expected 'zero' or 'mean')")
        if mode == "mean" and mean_vals is None:
            raise ValueError("mean_vals must be provided when mode='mean'")
        if token_positions is None:
            raise ValueError("token_positions must be explicitly specified for marked-token ablation")

        batch_size, seq_len = input_ids.shape
        pos_spec = _parse_token_positions(token_positions, batch_size, seq_len, input_ids.device)
        n_idx = torch.as_tensor(list(neuron_indices), dtype=torch.long, device=input_ids.device)
        if n_idx.ndim != 1 or n_idx.numel() == 0:
            raise ValueError("neuron_indices must be a non-empty 1D sequence of ints")

        down_mod = self._down_proj_module(layer)

        def _ablate_hook(_mod, args):
            a = args[0]
            a_mod = a.clone()
            if mode == "zero":
                replacement = torch.zeros(n_idx.numel(), dtype=a_mod.dtype, device=a_mod.device)
            else:
                mv = torch.as_tensor(mean_vals, dtype=torch.float32, device=a_mod.device)
                if mv.ndim == 0:
                    replacement = mv.expand(n_idx.numel()).to(dtype=a_mod.dtype)
                elif mv.ndim == 1 and mv.numel() == n_idx.numel():
                    replacement = mv.to(dtype=a_mod.dtype)
                else:
                    raise ValueError(
                        f"mean_vals must be scalar or length {n_idx.numel()}, got shape {tuple(mv.shape)}"
                    )

            kind, val = pos_spec
            if kind == "seq_1d":
                # Broadcast [K_neurons] across [B, len(val), K_neurons]
                for p in val.tolist():
                    a_mod[:, p, n_idx] = replacement
            elif kind == "pairs":
                b_idx, s_idx = val
                a_mod[b_idx.unsqueeze(1), s_idx.unsqueeze(1), n_idx.unsqueeze(0)] = replacement.unsqueeze(0)
            elif kind == "mask":
                b_idx, s_idx = torch.nonzero(val, as_tuple=True)
                if b_idx.numel() > 0:
                    a_mod[b_idx.unsqueeze(1), s_idx.unsqueeze(1), n_idx.unsqueeze(0)] = replacement.unsqueeze(0)
            else:
                raise ValueError(f"Unsupported position spec kind for ablation: {kind}")

            return (a_mod,) + args[1:]

        handle = down_mod.register_forward_pre_hook(_ablate_hook)
        try:
            kwargs = {}
            if attention_mask is not None:
                kwargs["attention_mask"] = attention_mask
            out = self.model(input_ids=input_ids, **kwargs)
        finally:
            handle.remove()

        logits = out.logits if hasattr(out, "logits") else out
        return logits.to(torch.float32)

    @torch.inference_mode()
    def ablate_matched_norm_direction_fp32(
        self,
        input_ids: torch.Tensor,
        layer: int,
        out_dir_unit: Union[np.ndarray, torch.Tensor, Sequence[float]],
        token_positions: TokenPositions,
        eps: float,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Inject -eps * out_dir_unit into the MLP residual contribution strictly at marked tokens.

        Guarantees a residual-stream perturbation of exact L2 norm |eps| along -out_dir_unit
        (hooking post_feedforward_layernorm output on Post-Norm OLMo-2/3 and mlp output on
        Pre-LN OLMo-1 / GPT-NeoX), leaving all unmarked token positions bit-exact untouched.
        Enables Factor 3 (Matched-Norm Circuit Alignment) of BPR_kl.
        """
        if not (0 <= layer < self.n_layers):
            raise IndexError(f"Layer {layer} out of range [0, {self.n_layers})")
        if token_positions is None:
            raise ValueError("token_positions must be explicitly specified for matched-norm ablation")

        batch_size, seq_len = input_ids.shape
        pos_spec = _parse_token_positions(token_positions, batch_size, seq_len, input_ids.device)

        u = torch.as_tensor(out_dir_unit, dtype=torch.float32, device=input_ids.device)
        if u.ndim != 1 or u.shape[0] != self.d_model:
            raise ValueError(f"out_dir_unit must be 1D of length {self.d_model}, got shape {tuple(u.shape)}")
        u_norm = float(torch.linalg.norm(u).item())
        if u_norm <= 1e-12:
            raise ValueError("out_dir_unit must have non-zero L2 norm")
        delta_fp32 = (-float(eps)) * (u / u_norm)

        # Hook the module whose output is added directly into the residual stream
        target_mod = self._post_mlp_norm(layer)
        if target_mod is None:
            target_mod = self.layers[layer].mlp

        def _inject_hook(_mod, _inp, out):
            is_tuple = isinstance(out, tuple)
            y = out[0] if is_tuple else out
            y_mod = y.clone()
            delta = delta_fp32.to(dtype=y_mod.dtype, device=y_mod.device)

            kind, val = pos_spec
            if kind == "seq_1d":
                for p in val.tolist():
                    y_mod[:, p, :] = y_mod[:, p, :] + delta
            elif kind == "pairs":
                b_idx, s_idx = val
                y_mod[b_idx, s_idx, :] = y_mod[b_idx, s_idx, :] + delta
            elif kind == "mask":
                b_idx, s_idx = torch.nonzero(val, as_tuple=True)
                if b_idx.numel() > 0:
                    y_mod[b_idx, s_idx, :] = y_mod[b_idx, s_idx, :] + delta
            else:
                raise ValueError(f"Unsupported position spec kind for matched-norm ablation: {kind}")

            if is_tuple:
                return (y_mod,) + out[1:]
            return y_mod

        handle = target_mod.register_forward_hook(_inject_hook)
        try:
            kwargs = {}
            if attention_mask is not None:
                kwargs["attention_mask"] = attention_mask
            out = self.model(input_ids=input_ids, **kwargs)
        finally:
            handle.remove()

        logits = out.logits if hasattr(out, "logits") else out
        return logits.to(torch.float32)
