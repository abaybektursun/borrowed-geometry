"""Unified fp32 intervention, capture, restoration, and parallel weight-graft hooks for KEYGRAFT.

Implements:
  1. Exact Q_{2Pi} orthogonal basis transform (reproducing SCALEREGIME's 2-pass permuted
     signed orthonormal DCT-II in pure PyTorch fp32).
  2. ResidualCaptureHook & ResidualKeySwapHook (Phase 0/1 Plato's Key residual stream swap).
  3. RecipientAnatomyCaptureHook & RecipientNeuronRestoreHook (Phase 1 E1.1/E1.2/E1.4 dense &
     MoE capture with untouched orig_forward passthrough + energy-matched causal restoration).
  4. ParallelDonorGraft & MultiLayerGraftSchedule (Phase 2 zero-gradient weight-level graft
     supporting all pre-registered arms, all_pos=True default, SCALEREGIME svd_matched_rank_share
     fix, iso-energy write matching, and multi-layer M=1/4/6 cascades).

All residual, alignment, orthogonal-transform, SVD, and energy-matching math runs strictly in fp32.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .models import (
    LayerSpec,
    ModelAdapter,
    apply_activation_fp32,
    apply_rmsnorm_fp32,
    inspect_model,
)


# ---------------------------------------------------------------------------
# Deterministic SHA-256 seeding & Exact Q_{2Pi} Orthogonal Transform (fp32)
# ---------------------------------------------------------------------------


def sha256_seed(*parts: Any) -> int:
    """Derive a deterministic 31-bit non-negative integer seed using length-prefixed SHA-256."""
    if not parts:
        raise ValueError("sha256_seed requires at least one part")
    hasher = hashlib.sha256()
    for part in parts:
        encoded = str(part).encode("utf-8")
        hasher.update(f"{len(encoded)}:".encode("ascii"))
        hasher.update(encoded)
        hasher.update(b"|")
    return int.from_bytes(hasher.digest()[:4], "big") & 0x7FFFFFFF


def dct2_ortho(
    x: torch.Tensor,
    cos_phase: torch.Tensor | None = None,
    sin_phase: torch.Tensor | None = None,
    scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact orthonormal DCT-II along dim=-1 in fp32 using torch.fft.rfft."""
    x_fp32 = x.float()
    n = x_fp32.shape[-1]
    if n < 1:
        raise ValueError(f"DCT dimension must be >= 1, got {n}")
    if n == 1:
        return x_fp32

    v = torch.cat([x_fp32[..., 0::2], x_fp32[..., 1::2].flip(-1)], dim=-1)
    vr = torch.fft.rfft(v, dim=-1)
    if n % 2 == 0:
        v_tail = vr[..., 1:-1].flip(-1).conj()
    else:
        v_tail = vr[..., 1:].flip(-1).conj()
    v_full = torch.cat([vr, v_tail], dim=-1)

    if cos_phase is None or sin_phase is None or scale is None:
        k = torch.arange(n, device=x_fp32.device, dtype=torch.float32)
        angle = (-math.pi / (2.0 * n)) * k
        cos_phase = torch.cos(angle)
        sin_phase = torch.sin(angle)
        scale = torch.full((n,), math.sqrt(2.0 / n), device=x_fp32.device, dtype=torch.float32)
        scale[0] = math.sqrt(1.0 / n)

    y = v_full.real * cos_phase - v_full.imag * sin_phase
    return y * scale


def idct2_ortho(
    y: torch.Tensor,
    cos_inv: torch.Tensor | None = None,
    sin_inv: torch.Tensor | None = None,
    scale_fwd: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact orthonormal IDCT-II (= DCT-III, norm='ortho') along dim=-1 in fp32."""
    y_fp32 = y.float()
    n = y_fp32.shape[-1]
    if n < 1:
        raise ValueError(f"IDCT dimension must be >= 1, got {n}")
    if n == 1:
        return y_fp32

    m = n // 2 + 1
    n_even = (n + 1) // 2

    if cos_inv is None or sin_inv is None or scale_fwd is None:
        k = torch.arange(m, device=y_fp32.device, dtype=torch.float32)
        angle = (math.pi / (2.0 * n)) * k
        cos_inv = torch.cos(angle)
        sin_inv = torch.sin(angle)
        scale_fwd = torch.full((m,), math.sqrt(n / 2.0), device=y_fp32.device, dtype=torch.float32)
        scale_fwd[0] = math.sqrt(float(n))

    y_fwd = y_fp32[..., :m] * scale_fwd
    zeros_first = torch.zeros_like(y_fp32[..., :1])
    y_rev = torch.cat([zeros_first, y_fp32[..., n_even:].flip(-1)], dim=-1) * math.sqrt(n / 2.0)

    re = y_fwd * cos_inv + y_rev * sin_inv
    im = y_fwd * sin_inv - y_rev * cos_inv
    z = torch.complex(re, im)

    v = torch.fft.irfft(z, n=n, dim=-1)
    x = torch.empty_like(v)
    x[..., 0::2] = v[..., :n_even]
    x[..., 1::2] = v[..., n_even:].flip(-1)
    return x


class FastOrthogonalTransform:
    """Exact 2-pass permuted signed orthonormal DCT-II in fp32 (Q_{2Pi} = D3 C Pi D2 C D1)."""

    def __init__(
        self,
        d: int,
        seed: int | str | Sequence[Any],
        device: torch.device | str = "cpu",
    ) -> None:
        if d < 1:
            raise ValueError(f"Dimension d must be >= 1, got {d}")
        self.d = int(d)
        self.seed_parts = tuple(seed) if isinstance(seed, (list, tuple)) else (seed,)
        self.seed_int = sha256_seed("FastOrthogonalTransform", self.d, *self.seed_parts)
        self.device = torch.device(device)

        gen = torch.Generator(device="cpu")
        gen.manual_seed(self.seed_int)

        def _rademacher() -> torch.Tensor:
            bits = torch.randint(0, 2, (self.d,), generator=gen, dtype=torch.int64)
            return bits.to(torch.float32).mul_(2.0).sub_(1.0)

        self.d1 = _rademacher().to(self.device)
        self.d2 = _rademacher().to(self.device)
        self.d3 = _rademacher().to(self.device)

        perm = torch.randperm(self.d, generator=gen, dtype=torch.int64)
        inv_perm = torch.empty_like(perm)
        inv_perm[perm] = torch.arange(self.d, dtype=torch.int64)
        self.perm = perm.to(self.device)
        self.inv_perm = inv_perm.to(self.device)

        self._init_dct_buffers(self.device)

    def _init_dct_buffers(self, device: torch.device) -> None:
        n = self.d
        k_full = torch.arange(n, device=device, dtype=torch.float32)
        angle_fwd = (-math.pi / (2.0 * n)) * k_full
        self._cos_fwd = torch.cos(angle_fwd)
        self._sin_fwd = torch.sin(angle_fwd)
        scale_fwd = torch.full((n,), math.sqrt(2.0 / n), device=device, dtype=torch.float32)
        scale_fwd[0] = math.sqrt(1.0 / n)
        self._scale_fwd = scale_fwd

        m = n // 2 + 1
        k_half = torch.arange(m, device=device, dtype=torch.float32)
        angle_inv = (math.pi / (2.0 * n)) * k_half
        self._cos_inv = torch.cos(angle_inv)
        self._sin_inv = torch.sin(angle_inv)
        scale_inv = torch.full((m,), math.sqrt(n / 2.0), device=device, dtype=torch.float32)
        scale_inv[0] = math.sqrt(float(n))
        self._scale_inv = scale_inv

    def to(self, device: torch.device | str) -> "FastOrthogonalTransform":
        target = torch.device(device)
        if target == self.device:
            return self
        self.device = target
        for attr in (
            "d1",
            "d2",
            "d3",
            "perm",
            "inv_perm",
            "_cos_fwd",
            "_sin_fwd",
            "_scale_fwd",
            "_cos_inv",
            "_sin_inv",
            "_scale_inv",
        ):
            setattr(self, attr, getattr(self, attr).to(target))
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.d:
            raise ValueError(f"Expected last dim {self.d}, got {x.shape[-1]}")
        if x.device != self.device:
            self.to(x.device)
        z = x.float() * self.d1
        z = dct2_ortho(z, self._cos_fwd, self._sin_fwd, self._scale_fwd)
        z = z * self.d2
        z = z.index_select(-1, self.perm)
        z = dct2_ortho(z, self._cos_fwd, self._sin_fwd, self._scale_fwd)
        return z * self.d3

    def inverse(self, y: torch.Tensor) -> torch.Tensor:
        if y.shape[-1] != self.d:
            raise ValueError(f"Expected last dim {self.d}, got {y.shape[-1]}")
        if y.device != self.device:
            self.to(y.device)
        z = y.float() * self.d3
        z = idct2_ortho(z, self._cos_inv, self._sin_inv, self._scale_inv)
        z = z.index_select(-1, self.inv_perm)
        z = z * self.d2
        z = idct2_ortho(z, self._cos_inv, self._sin_inv, self._scale_inv)
        return z * self.d1


def make_q2pi_transform(
    layer_idx: int,
    d_act: int,
    seed: int = 0,
    tag: str = "keygraft_q2pi",
    device: torch.device | str = "cpu",
) -> FastOrthogonalTransform:
    """Canonical Q_{2Pi} factory shared across attrib.py and hooks.py."""
    return FastOrthogonalTransform(d=d_act, seed=(tag, int(layer_idx), int(d_act), int(seed)), device=device)


def verify_orthogonality(
    transform: FastOrthogonalTransform,
    tol: float = 1e-5,
    seed: int = 0,
    n_probes: int = 16,
    raise_on_fail: bool = True,
) -> dict[str, float | bool]:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(sha256_seed("verify_orthogonality", transform.d, seed))
    x = torch.randn((n_probes, transform.d), generator=gen, dtype=torch.float32).to(transform.device)
    with torch.no_grad():
        y = transform.forward(x)
        x_rec = transform.inverse(y)
        y_rec = transform.forward(transform.inverse(x))
        x_norm = torch.linalg.norm(x).clamp_min(1e-30)
        rt_err = float((torch.linalg.norm(x_rec - x) / x_norm).item())
        inv_err = float((torch.linalg.norm(y_rec - x) / x_norm).item())
        rn_x = torch.linalg.norm(x, dim=-1).clamp_min(1e-30)
        rn_y = torch.linalg.norm(y, dim=-1)
        norm_err = float(((rn_y - rn_x).abs() / rn_x).max().item())
        gram_x = x @ x.T
        gram_y = y @ y.T
        gram_err = float(
            (torch.linalg.norm(gram_y - gram_x) / torch.linalg.norm(gram_x).clamp_min(1e-30)).item()
        )
    max_err = max(rt_err, inv_err, norm_err, gram_err)
    passed = math.isfinite(max_err) and max_err < tol
    res = {
        "roundtrip_rel_err": rt_err,
        "inv_fwd_rel_err": inv_err,
        "norm_rel_err": norm_err,
        "gram_rel_err": gram_err,
        "max_rel_err": max_err,
        "tol": float(tol),
        "passed": passed,
    }
    if raise_on_fail and not passed:
        raise AssertionError(f"Q_2Pi orthogonality verification failed: {res}")
    return res


def _ensure_adapter(model_or_adapter: nn.Module | ModelAdapter) -> ModelAdapter:
    if isinstance(model_or_adapter, ModelAdapter):
        return model_or_adapter
    return inspect_model(model_or_adapter, warn_on_post_norm=False)


def _normalize_positions(
    positions: int | Sequence[int] | torch.Tensor,
    batch_size: int,
    seq_len: int,
    device: torch.device,
) -> torch.Tensor:
    """Normalize token position spec into a LongTensor of shape [B] or [B, P]."""
    if isinstance(positions, int):
        p = positions if positions >= 0 else seq_len + positions
        pos = torch.full((batch_size,), p, dtype=torch.long, device=device)
    elif isinstance(positions, torch.Tensor):
        pos = positions.to(device=device, dtype=torch.long)
        if pos.ndim == 0:
            pos = pos.view(1).expand(batch_size)
        elif pos.ndim == 1 and pos.shape[0] != batch_size:
            if batch_size == 1:
                pos = pos.unsqueeze(0)
            else:
                raise ValueError(
                    f"1D positions length {pos.shape[0]} does not match batch_size {batch_size}"
                )
    else:
        pos = torch.tensor(list(positions), dtype=torch.long, device=device)
        if pos.ndim == 1 and pos.shape[0] != batch_size:
            if batch_size == 1:
                pos = pos.unsqueeze(0)
            else:
                raise ValueError(
                    f"positions length {pos.shape[0]} does not match batch_size {batch_size}"
                )
    pos = torch.where(pos < 0, pos + seq_len, pos)
    if ((pos < 0) | (pos >= seq_len)).any():
        raise IndexError(f"Positions out of bounds for seq_len={seq_len}: {pos.tolist()}")
    return pos


# ---------------------------------------------------------------------------
# 1. Residual Stream Capture & Plato's Key Residual Key-Swap Hook (Phase 0/1)
# ---------------------------------------------------------------------------


_SITE_ALIASES: dict[str, str] = {
    "layer_input": "layer_input",
    "h_in": "layer_input",
    "pre_mlp": "pre_mlp",
    "h_mid": "pre_mlp",
    "layer_output": "layer_output",
    "h_out": "layer_output",
}


class ResidualCaptureHook:
    """Capture fp32 residual-stream states at selected layers and sites.

    Supported sites (and canonical aliases):
      - 'layer_input' / 'h_in':   hidden_states entering decoder layer l
      - 'pre_mlp'     / 'h_mid':  raw residual stream before pre-MLP norm (weight-graft read site)
      - 'layer_output'/ 'h_out':  hidden_states exiting decoder layer l (Plato's Key site)

    Note: `DEFAULT_SITE = "pre_mlp"` (raw `h_mid` before pre-MLP norm, matching Phase 2 weight
    grafting). Pass `site="layer_output"` (`"h_out"`) or `site="layer_input"` (`"h_in"`) explicitly
    when capturing Plato's Key residual states.
    """

    DEFAULT_SITE: str = "pre_mlp"

    def __init__(
        self,
        model: nn.Module | ModelAdapter,
        layers: Sequence[int],
        site: str = DEFAULT_SITE,
        positions: int | Sequence[int] | torch.Tensor | None = None,
        to_cpu: bool = True,
        kv_cache_safe: bool = True,
    ) -> None:
        if site not in _SITE_ALIASES:
            raise ValueError(
                f"Unsupported site '{site}'. Expected one of {sorted(_SITE_ALIASES.keys())}"
            )
        self.adapter = _ensure_adapter(model)
        self.layers = [int(l) for l in layers]
        self.site = _SITE_ALIASES[site]
        self.positions = positions
        self.to_cpu = bool(to_cpu)
        self.kv_cache_safe = bool(kv_cache_safe)
        self.captured: dict[int, torch.Tensor] = {}
        self._prefill_seen: dict[int, bool] = {}
        self._handles: list[Any] = []

    def set_positions(self, positions: int | Sequence[int] | torch.Tensor | None) -> None:
        self.positions = positions

    def clear(self) -> None:
        self.captured.clear()
        self._prefill_seen.clear()

    def _record(self, layer_idx: int, hs: torch.Tensor) -> None:
        if hs.ndim == 3:
            seq_len = int(hs.shape[1])
            if self.kv_cache_safe and seq_len == 1 and self._prefill_seen.get(layer_idx, False):
                return
            if seq_len > 1:
                self._prefill_seen[layer_idx] = True
            elif seq_len == 1 and not self._prefill_seen.get(layer_idx, False):
                self._prefill_seen[layer_idx] = True

        x = hs.detach().float()
        if self.positions is not None and x.ndim == 3:
            b_sz, seq_len, _ = x.shape
            pos = _normalize_positions(self.positions, b_sz, seq_len, x.device)
            b_idx = torch.arange(b_sz, device=x.device)
            if pos.ndim == 1:
                x = x[b_idx, pos]  # [B, d]
            else:
                x = x[b_idx.unsqueeze(1), pos]  # [B, P, d]
        if self.to_cpu:
            x = x.cpu()
        self.captured[layer_idx] = x

    def attach(self) -> "ResidualCaptureHook":
        if self._handles:
            raise RuntimeError("ResidualCaptureHook already attached")
        for l_idx in self.layers:
            spec = self.adapter.get_layer(l_idx)
            if self.site == "layer_input":
                def _pre(mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any], li: int = l_idx) -> None:
                    hs = args[0] if args else kwargs.get("hidden_states")
                    if isinstance(hs, torch.Tensor):
                        self._record(li, hs)
                self._handles.append(spec.layer.register_forward_pre_hook(_pre, with_kwargs=True))
            elif self.site == "pre_mlp":
                target_mod = spec.pre_mlp_norm if spec.pre_mlp_norm is not None else spec.mlp_block
                def _pre_mlp(mod: nn.Module, args: tuple[Any, ...], li: int = l_idx) -> None:
                    if args and isinstance(args[0], torch.Tensor):
                        self._record(li, args[0])
                self._handles.append(target_mod.register_forward_pre_hook(_pre_mlp))
            else:  # layer_output
                def _post(mod: nn.Module, inp: Any, out: Any, li: int = l_idx) -> None:
                    hs = out[0] if isinstance(out, tuple) else out
                    if isinstance(hs, torch.Tensor):
                        self._record(li, hs)
                self._handles.append(spec.layer.register_forward_hook(_post))
        return self

    def remove(self) -> None:
        for h in reversed(self._handles):
            h.remove()
        self._handles.clear()

    def __enter__(self) -> "ResidualCaptureHook":
        return self.attach()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.remove()


class ResidualKeySwapHook:
    """Phase 0/1 Plato's Key residual-stream key-swap hook.

    Replaces the recipient hidden state at layer `l_B` at `[batch_idx, subj_last_pos]`
    (when `all_pos=False`) or across all positions (when `all_pos=True`) with `z_hat_B`.
    KV-cache safe during `model.generate()`: only patches on prompt prefill, never
    corrupts `seq_len == 1` autoregressive decode steps.

    Note: `DEFAULT_SITE = "layer_input"` (`"h_in"`, entering decoder layer `l_B`, equivalent to
    exiting layer `l_B - 1`). Pass `site="layer_output"` (`"h_out"`) to swap exiting layer `l_B`.
    """

    DEFAULT_SITE: str = "layer_input"

    def __init__(
        self,
        model: nn.Module | ModelAdapter,
        layer_idx: int,
        z_hat_B: torch.Tensor,
        positions: int | Sequence[int] | torch.Tensor | None = None,
        all_pos: bool = False,
        site: str = DEFAULT_SITE,
        kv_cache_safe: bool = True,
    ) -> None:
        canonical = _SITE_ALIASES.get(site, site)
        if canonical not in ("layer_input", "layer_output"):
            raise ValueError(
                f"ResidualKeySwapHook site must be 'layer_input'/'h_in' or 'layer_output'/'h_out', got '{site}'"
            )
        if not all_pos and positions is None:
            raise ValueError("ResidualKeySwapHook requires `positions` when all_pos=False")
        self.adapter = _ensure_adapter(model)
        self.layer_idx = int(layer_idx)
        self.z_hat_B = z_hat_B.detach().float()
        self.positions = positions
        self.all_pos = bool(all_pos)
        self.site = canonical
        self.kv_cache_safe = bool(kv_cache_safe)
        self._prefill_applied: bool = False
        self._handle: Any = None

    def reset(self) -> None:
        """Reset KV-cache prefill tracker before a new prompt / generate() call."""
        self._prefill_applied = False

    def _max_nonneg_pos(self) -> int:
        if self.positions is None:
            return -1
        if isinstance(self.positions, int):
            return self.positions if self.positions >= 0 else -1
        if isinstance(self.positions, torch.Tensor):
            vals = self.positions.detach().cpu().reshape(-1).tolist()
        else:
            vals = [int(p) for p in self.positions]
        nonneg = [v for v in vals if v >= 0]
        return max(nonneg) if nonneg else -1

    def _apply_swap(self, hs: torch.Tensor) -> torch.Tensor:
        if hs.ndim != 3:
            raise ValueError(f"Expected 3D hidden_states [B, T, d], got shape {tuple(hs.shape)}")
        b_sz, seq_len, d_b = hs.shape
        out_dtype = hs.dtype

        if self.kv_cache_safe:
            if seq_len == 1 and self._prefill_applied:
                return hs
            if not self.all_pos:
                max_p = self._max_nonneg_pos()
                if max_p >= 0 and seq_len <= max_p:
                    return hs

        z = self.z_hat_B.to(device=hs.device, dtype=torch.float32)

        if self.all_pos:
            if z.ndim == 2 and z.shape == (seq_len, d_b):
                z = z.unsqueeze(0).expand(b_sz, -1, -1)
            elif z.ndim == 1 and z.shape == (d_b,):
                z = z.view(1, 1, d_b).expand(b_sz, seq_len, d_b)
            if z.shape != (b_sz, seq_len, d_b):
                raise ValueError(
                    f"all_pos=True z_hat_B shape {tuple(z.shape)} incompatible with {(b_sz, seq_len, d_b)}"
                )
            self._prefill_applied = True
            return z.to(out_dtype)

        # Subject-only (or specific token position) swap
        assert self.positions is not None
        pos = _normalize_positions(self.positions, b_sz, seq_len, hs.device)
        hs_mod = hs.float().clone()
        b_idx = torch.arange(b_sz, device=hs.device)

        if pos.ndim == 1:
            if z.ndim == 1:
                if z.shape[0] != d_b:
                    raise ValueError(f"z_hat_B dim {z.shape[0]} != d_B {d_b}")
                z_ins = z.unsqueeze(0).expand(b_sz, d_b)
            elif z.ndim == 2 and z.shape == (b_sz, d_b):
                z_ins = z
            else:
                raise ValueError(f"z_hat_B shape {tuple(z.shape)} incompatible with [B={b_sz}, d_B={d_b}]")
            hs_mod[b_idx, pos] = z_ins
        else:
            # pos: [B, P], z: [B, P, d_b] or [P, d_b]
            p_cnt = pos.shape[1]
            if z.ndim == 2 and z.shape == (p_cnt, d_b):
                z_ins = z.unsqueeze(0).expand(b_sz, p_cnt, d_b)
            elif z.ndim == 3 and z.shape == (b_sz, p_cnt, d_b):
                z_ins = z
            else:
                raise ValueError(
                    f"z_hat_B shape {tuple(z.shape)} incompatible with [B={b_sz}, P={p_cnt}, d_B={d_b}]"
                )
            hs_mod[b_idx.unsqueeze(1), pos] = z_ins

        self._prefill_applied = True
        return hs_mod.to(out_dtype)

    def attach(self) -> "ResidualKeySwapHook":
        if self._handle is not None:
            raise RuntimeError("ResidualKeySwapHook already attached")
        self.reset()
        spec = self.adapter.get_layer(self.layer_idx)
        if self.site == "layer_input":
            def _pre(mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
                if args and isinstance(args[0], torch.Tensor):
                    new_hs = self._apply_swap(args[0])
                    return (new_hs, *args[1:]), kwargs
                if "hidden_states" in kwargs and isinstance(kwargs["hidden_states"], torch.Tensor):
                    new_kwargs = dict(kwargs)
                    new_kwargs["hidden_states"] = self._apply_swap(kwargs["hidden_states"])
                    return args, new_kwargs
                return args, kwargs
            self._handle = spec.layer.register_forward_pre_hook(_pre, with_kwargs=True)
        else:
            def _post(mod: nn.Module, inp: Any, out: Any) -> Any:
                if isinstance(out, tuple):
                    return (self._apply_swap(out[0]), *out[1:])
                return self._apply_swap(out)
            self._handle = spec.layer.register_forward_hook(_post)
        return self

    def remove(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None

    def __enter__(self) -> "ResidualKeySwapHook":
        return self.attach()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.remove()


# ---------------------------------------------------------------------------
# 2. Phase 1 Recipient Neuron & MoE Router Capture + Causal Restoration (E1.1-E1.4)
# ---------------------------------------------------------------------------


class RecipientAnatomyCaptureHook:
    """Capture recipient MLP post-gating activations and MoE router decisions in fp32.

    CRITICAL INVARIANT: Never modifies model outputs or monkey-patches MoE forward —
    passes through untouched orig_forward with bit-exact parity.
    """

    def __init__(
        self,
        model: nn.Module | ModelAdapter,
        layers: Sequence[int],
        positions: int | Sequence[int] | torch.Tensor | None = None,
        capture_moe_expert_acts: bool = True,
        to_cpu: bool = True,
    ) -> None:
        self.adapter = _ensure_adapter(model)
        self.layers = [int(l) for l in layers]
        self.positions = positions
        self.capture_moe_expert_acts = bool(capture_moe_expert_acts)
        self.to_cpu = bool(to_cpu)

        # Populated per forward pass:
        #   dense_acts[l]:  fp32 Tensor [B, d_act] or [B, P, d_act] or [B, T, d_act]
        #   moe_router[l]:  dict with router_logits, router_probs, top_k_index, top_k_weights
        #   moe_acts[l]:    fp32 Tensor [B, K, d_exp] or [B, P, K, d_exp] (weighted by top_k_weights)
        self.dense_acts: dict[int, torch.Tensor] = {}
        self.moe_router: dict[int, dict[str, torch.Tensor]] = {}
        self.moe_acts: dict[int, torch.Tensor] = {}

        self._handles: list[Any] = []
        self._batch_shape: tuple[int, int] | None = None  # (B, T) sniffed from layer input
        self._last_mlp_in: dict[int, torch.Tensor] = {}

    def set_positions(self, positions: int | Sequence[int] | torch.Tensor | None) -> None:
        self.positions = positions

    def clear(self) -> None:
        self.dense_acts.clear()
        self.moe_router.clear()
        self.moe_acts.clear()
        self._last_mlp_in.clear()

    def _slice_by_positions(self, tensor_3d: torch.Tensor) -> torch.Tensor:
        """Slice [B, T, ...] at self.positions -> [B, ...] or [B, P, ...]."""
        if self.positions is None:
            return tensor_3d
        b_sz, seq_len = tensor_3d.shape[0], tensor_3d.shape[1]
        pos = _normalize_positions(self.positions, b_sz, seq_len, tensor_3d.device)
        b_idx = torch.arange(b_sz, device=tensor_3d.device)
        if pos.ndim == 1:
            return tensor_3d[b_idx, pos]
        return tensor_3d[b_idx.unsqueeze(1), pos]

    def _flat_indices_for_positions(self, b_sz: int, seq_len: int, device: torch.device) -> tuple[torch.Tensor, tuple[int, ...]]:
        """Return (flat_token_indices, output_prefix_shape) for flattened [B*T, ...] tensors."""
        if self.positions is None:
            return torch.arange(b_sz * seq_len, device=device, dtype=torch.long), (b_sz, seq_len)
        pos = _normalize_positions(self.positions, b_sz, seq_len, device)
        b_idx = torch.arange(b_sz, device=device, dtype=torch.long)
        if pos.ndim == 1:
            return b_idx * seq_len + pos, (b_sz,)
        return (b_idx.unsqueeze(1) * seq_len + pos).reshape(-1), (b_sz, pos.shape[1])

    def _maybe_cpu(self, t: torch.Tensor) -> torch.Tensor:
        return t.detach().cpu() if self.to_cpu else t.detach()

    def attach(self) -> "RecipientAnatomyCaptureHook":
        if self._handles:
            raise RuntimeError("RecipientAnatomyCaptureHook already attached")

        # Sniff (B, T) from the first layer in the model.
        first_layer = self.adapter.get_layer(0).layer

        def _sniff_bt(mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            hs = args[0] if args else kwargs.get("hidden_states")
            if isinstance(hs, torch.Tensor) and hs.ndim == 3:
                self._batch_shape = (int(hs.shape[0]), int(hs.shape[1]))

        self._handles.append(first_layer.register_forward_pre_hook(_sniff_bt, with_kwargs=True))

        for l_idx in self.layers:
            spec = self.adapter.get_layer(l_idx)

            # Dense MLP capture: pre-hook on down_proj captures exact a_B = act_fn(gate) * up!
            if spec.dense_mlp is not None:
                def _dense_pre(mod: nn.Module, args: tuple[Any, ...], li: int = l_idx) -> None:
                    a = args[0].detach().float()
                    if a.ndim == 2 and self._batch_shape is not None:
                        b_sz, seq_len = self._batch_shape
                        if a.shape[0] == b_sz * seq_len:
                            a = a.view(b_sz, seq_len, -1)
                    if a.ndim == 3:
                        a = self._slice_by_positions(a)
                    self.dense_acts[li] = self._maybe_cpu(a)

                self._handles.append(spec.dense_mlp.down_proj.register_forward_pre_hook(_dense_pre))

            # MoE router + within-expert capture (untouched orig_forward!)
            if spec.is_moe:
                if spec.router is not None:
                    def _router_post(
                        mod: nn.Module,
                        inp: tuple[Any, ...],
                        out: Any,
                        li: int = l_idx,
                        sp: LayerSpec = spec,
                    ) -> None:
                        # Handle both logit-returning routers (Qwen3Moe/OLMoE: Tensor[N, E])
                        # and Gemma4TextRouter-style tuple outputs returning probabilities +
                        # (top_k_weights, top_k_index) directly!
                        tuple_topk_w: torch.Tensor | None = None
                        tuple_topk_idx: torch.Tensor | None = None
                        if isinstance(out, tuple):
                            raw_first = out[0]
                            if (
                                len(out) >= 3
                                and isinstance(out[1], torch.Tensor)
                                and isinstance(out[2], torch.Tensor)
                                and out[2].dtype in (torch.int32, torch.int64)
                            ):
                                tuple_topk_w = out[1].detach().float()
                                tuple_topk_idx = out[2].detach().long()
                            elif (
                                len(out) >= 3
                                and isinstance(out[1], torch.Tensor)
                                and isinstance(out[2], torch.Tensor)
                                and out[1].dtype in (torch.int32, torch.int64)
                            ):
                                tuple_topk_idx = out[1].detach().long()
                                tuple_topk_w = out[2].detach().float()
                        else:
                            raw_first = out

                        raw_fp32 = raw_first.detach().float()
                        if raw_fp32.ndim == 2 and self._batch_shape is not None:
                            b_sz, seq_len = self._batch_shape
                            if raw_fp32.shape[0] == b_sz * seq_len:
                                raw_fp32 = raw_fp32.view(b_sz, seq_len, -1)
                        elif raw_fp32.ndim == 2:
                            raw_fp32 = raw_fp32.unsqueeze(0)

                        raw_sel = self._slice_by_positions(raw_fp32)
                        # Detect probability simplex (e.g. Gemma4TextRouter) vs raw logits so we
                        # never double-softmax already-normalized router probabilities!
                        router_cls = type(mod).__name__.lower()
                        looks_like_probs = (
                            bool((raw_sel >= -1e-5).all().item())
                            and bool(((raw_sel.sum(dim=-1) - 1.0).abs().max().item()) < 1e-3)
                        )
                        is_already_probs = ("gemma4" in router_cls and looks_like_probs) or (
                            isinstance(out, tuple) and tuple_topk_idx is not None and looks_like_probs
                        )
                        if is_already_probs:
                            probs_sel = raw_sel.clamp_min(0.0)
                            logits_sel = torch.log(probs_sel.clamp_min(1e-30))
                        else:
                            logits_sel = raw_sel
                            probs_sel = F.softmax(logits_sel, dim=-1)

                        if tuple_topk_idx is not None and tuple_topk_w is not None:
                            if tuple_topk_idx.ndim == 2 and self._batch_shape is not None:
                                b_sz, seq_len = self._batch_shape
                                if tuple_topk_idx.shape[0] == b_sz * seq_len:
                                    tuple_topk_idx = tuple_topk_idx.view(b_sz, seq_len, -1)
                                    tuple_topk_w = tuple_topk_w.view(b_sz, seq_len, -1)
                            elif tuple_topk_idx.ndim == 2:
                                tuple_topk_idx = tuple_topk_idx.unsqueeze(0)
                                tuple_topk_w = tuple_topk_w.unsqueeze(0)
                            topk_idx = self._slice_by_positions(tuple_topk_idx)
                            topk_w = self._slice_by_positions(tuple_topk_w)
                        else:
                            k_top = sp.top_k or 8
                            topk_w, topk_idx = torch.topk(
                                probs_sel, k=min(k_top, probs_sel.shape[-1]), dim=-1
                            )
                            if sp.norm_topk_prob:
                                topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-30)
                        self.moe_router[li] = {
                            "router_logits": self._maybe_cpu(logits_sel),
                            "router_probs": self._maybe_cpu(probs_sel),
                            "top_k_index": self._maybe_cpu(topk_idx),
                            "top_k_weights": self._maybe_cpu(topk_w),
                        }
                        # Also handle ModuleList experts without altering forward
                        if (
                            self.capture_moe_expert_acts
                            and sp.experts_format == "module_list"
                            and inp
                            and isinstance(inp[0], torch.Tensor)
                        ):
                            self._capture_modulelist_moe_acts(li, sp, inp[0].detach(), topk_idx, topk_w)

                    self._handles.append(spec.router.register_forward_hook(_router_post))

                if self.capture_moe_expert_acts and spec.experts_format == "fused_3d" and spec.experts is not None:
                    def _fused_experts_pre(
                        mod: nn.Module,
                        args: tuple[Any, ...],
                        li: int = l_idx,
                        sp: LayerSpec = spec,
                    ) -> None:
                        if len(args) < 3:
                            return
                        hidden_states, top_k_index, top_k_weights = args[0], args[1], args[2]
                        n_tok = int(hidden_states.shape[0])
                        if self._batch_shape is not None and self._batch_shape[0] * self._batch_shape[1] == n_tok:
                            b_sz, seq_len = self._batch_shape
                        else:
                            b_sz, seq_len = 1, n_tok

                        flat_idx, prefix_shape = self._flat_indices_for_positions(
                            b_sz, seq_len, hidden_states.device
                        )
                        h_sel = hidden_states.index_select(0, flat_idx).detach().float()  # [M, d_model]
                        tk_idx_sel = top_k_index.index_select(0, flat_idx).detach()  # [M, K]
                        tk_w_sel = top_k_weights.index_select(0, flat_idx).detach().float()  # [M, K]

                        m_tok, k_top = tk_idx_sel.shape
                        d_exp = int(mod.down_proj.shape[2])
                        acts_out = torch.empty((m_tok, k_top, d_exp), device=h_sel.device, dtype=torch.float32)

                        # Compute expert post-gating activations ONLY on the tracked M rows!
                        unique_e = torch.unique(tk_idx_sel).tolist()
                        for e in unique_e:
                            mask = tk_idx_sel == e
                            tok_rows, slot_cols = torch.nonzero(mask, as_tuple=True)
                            gu_w = mod.gate_up_proj[e].detach().float()
                            gate, up = F.linear(h_sel[tok_rows], gu_w).chunk(2, dim=-1)
                            a_e = apply_activation_fp32(gate, sp.act_name) * up
                            acts_out[tok_rows, slot_cols] = a_e * tk_w_sel[tok_rows, slot_cols].unsqueeze(-1)

                        self.moe_acts[li] = self._maybe_cpu(acts_out.view(*prefix_shape, k_top, d_exp))
                        # Also update exact top_k_index / top_k_weights from experts call
                        if li not in self.moe_router:
                            self.moe_router[li] = {}
                        self.moe_router[li]["top_k_index"] = self._maybe_cpu(
                            tk_idx_sel.view(*prefix_shape, k_top)
                        )
                        self.moe_router[li]["top_k_weights"] = self._maybe_cpu(
                            tk_w_sel.view(*prefix_shape, k_top)
                        )

                    self._handles.append(spec.experts.register_forward_pre_hook(_fused_experts_pre))

        return self

    def _capture_modulelist_moe_acts(
        self,
        layer_idx: int,
        spec: LayerSpec,
        mlp_in: torch.Tensor,
        topk_idx_sel: torch.Tensor,
        topk_w_sel: torch.Tensor,
    ) -> None:
        h = mlp_in.float()
        if h.ndim == 2 and self._batch_shape is not None:
            b_sz, seq_len = self._batch_shape
            if h.shape[0] == b_sz * seq_len:
                h = h.view(b_sz, seq_len, -1)
        elif h.ndim == 2:
            h = h.unsqueeze(0)
        h_sel = self._slice_by_positions(h)  # [*prefix, d_model]
        prefix = h_sel.shape[:-1]
        h_flat = h_sel.reshape(-1, h_sel.shape[-1])
        tk_idx_flat = topk_idx_sel.reshape(-1, topk_idx_sel.shape[-1])
        tk_w_flat = topk_w_sel.reshape(-1, topk_w_sel.shape[-1])
        m_tok, k_top = tk_idx_flat.shape
        d_exp = spec.d_exp or 0
        acts_out = torch.empty((m_tok, k_top, d_exp), device=h_flat.device, dtype=torch.float32)
        experts = spec.experts
        assert experts is not None
        for e in torch.unique(tk_idx_flat).tolist():
            mask = tk_idx_flat == e
            tok_rows, slot_cols = torch.nonzero(mask, as_tuple=True)
            exp_mod = experts[int(e)]  # type: ignore[index]
            gate = F.linear(h_flat[tok_rows], exp_mod.gate_proj.weight.detach().float())
            up = F.linear(h_flat[tok_rows], exp_mod.up_proj.weight.detach().float())
            a_e = apply_activation_fp32(gate, spec.act_name) * up
            acts_out[tok_rows, slot_cols] = a_e * tk_w_flat[tok_rows, slot_cols].unsqueeze(-1)
        self.moe_acts[layer_idx] = self._maybe_cpu(acts_out.view(*prefix, k_top, d_exp))

    def remove(self) -> None:
        for h in reversed(self._handles):
            h.remove()
        self._handles.clear()

    def __enter__(self) -> "RecipientAnatomyCaptureHook":
        return self.attach()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.remove()


VALID_RESTORE_MODES = frozenset(
    {"restore_native_k", "restore_rot_q2pi_k", "restore_random_k", "restore_no_key_k"}
)


class RecipientNeuronRestoreHook:
    """Phase 1 E1.4 causal missing-neuron restoration hook (energy-matched on ||delta_a||_2^2).

    At each layer `l` in `target_acts_by_layer` and tracked token position `positions`:
      - `restore_native_k` / `restore_no_key_k`:
            delta_a = mask_{S_native} * (a_target - a_curr)
      - `restore_rot_q2pi_k`:
            d_rot = Q_{2Pi}(a_target - a_curr), keep top-k coordinates in Q_{2Pi} basis,
            delta_a_raw = Q_{2Pi}^T(M_{S_rot} d_rot), rescaled to exact ||delta_a_native||_2!
      - `restore_random_k`:
            select k deterministic SHA256-seeded random neurons, take deficit on those k neurons,
            rescaled to exact ||delta_a_native||_2!
    """

    def __init__(
        self,
        model: nn.Module | ModelAdapter,
        mode: str,
        target_acts_by_layer: dict[int, torch.Tensor],
        positions: int | Sequence[int] | torch.Tensor,
        k: int,
        native_indices_by_layer: dict[int, torch.Tensor] | None = None,
        rot_indices_by_layer: dict[int, torch.Tensor] | None = None,
        target_energy_by_layer: dict[int, torch.Tensor] | None = None,
        seed: int = 0,
        fact_ids: Sequence[str | int] | None = None,
    ) -> None:
        if mode not in VALID_RESTORE_MODES:
            raise ValueError(f"Unknown restore mode '{mode}'. Expected one of {sorted(VALID_RESTORE_MODES)}")
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}")
        self.adapter = _ensure_adapter(model)
        self.mode = mode
        self.target_acts_by_layer = {int(l): t.detach().float() for l, t in target_acts_by_layer.items()}
        self.positions = positions
        self.k = int(k)
        self.native_indices_by_layer = (
            {int(l): idx.detach().long() for l, idx in native_indices_by_layer.items()}
            if native_indices_by_layer is not None
            else {}
        )
        self.rot_indices_by_layer = (
            {int(l): idx.detach().long() for l, idx in rot_indices_by_layer.items()}
            if rot_indices_by_layer is not None
            else {}
        )
        self.target_energy_by_layer = (
            {int(l): e.detach().float() for l, e in target_energy_by_layer.items()}
            if target_energy_by_layer is not None
            else {}
        )
        self.seed = int(seed)
        self.fact_ids = list(fact_ids) if fact_ids is not None else None
        self.recorded_energy_by_layer: dict[int, torch.Tensor] = {}
        self._transforms: dict[tuple[int, int], FastOrthogonalTransform] = {}
        self._handles: list[Any] = []
        self._batch_shape: tuple[int, int] | None = None

    def _get_q2pi(self, layer_idx: int, d_act: int, device: torch.device) -> FastOrthogonalTransform:
        key = (layer_idx, d_act)
        tr = self._transforms.get(key)
        if tr is None:
            tr = make_q2pi_transform(layer_idx=layer_idx, d_act=d_act, seed=self.seed, device=device)
            self._transforms[key] = tr
        else:
            tr.to(device)
        return tr

    def _compute_delta(self, layer_idx: int, a_curr: torch.Tensor) -> torch.Tensor:
        """Compute fp32 restoration delta for selected rows a_curr: [B, d_act]."""
        b_sz, d_act = a_curr.shape
        device = a_curr.device
        a_tgt = self.target_acts_by_layer[layer_idx].to(device=device, dtype=torch.float32)
        if a_tgt.ndim == 1:
            a_tgt = a_tgt.unsqueeze(0).expand(b_sz, d_act)
        if a_tgt.shape != (b_sz, d_act):
            raise ValueError(
                f"Layer {layer_idx} target_acts shape {tuple(a_tgt.shape)} != current {tuple(a_curr.shape)}"
            )

        deficit = a_tgt - a_curr  # [B, d_act]
        k_eff = min(self.k, d_act)

        # Compute reference native delta (always needed for native mode OR exact energy matching!)
        if layer_idx in self.native_indices_by_layer:
            nat_idx = self.native_indices_by_layer[layer_idx].to(device=device, dtype=torch.long)
            if nat_idx.ndim == 1:
                nat_idx = nat_idx[:k_eff].unsqueeze(0).expand(b_sz, -1)
            else:
                nat_idx = nat_idx[:, :k_eff]
        else:
            _, nat_idx = torch.topk(deficit.abs(), k=k_eff, dim=-1, largest=True, sorted=False)

        delta_native = torch.zeros_like(deficit)
        delta_native.scatter_(-1, nat_idx, deficit.gather(-1, nat_idx))
        native_energy = (delta_native ** 2).sum(dim=-1)  # [B]

        if layer_idx in self.target_energy_by_layer:
            tgt_e = self.target_energy_by_layer[layer_idx].to(device=device, dtype=torch.float32)
            if tgt_e.ndim == 0:
                tgt_e = tgt_e.expand(b_sz)
        else:
            tgt_e = native_energy

        if self.mode in ("restore_native_k", "restore_no_key_k"):
            self.recorded_energy_by_layer[layer_idx] = native_energy.detach().cpu()
            return delta_native

        if self.mode == "restore_rot_q2pi_k":
            tr = self._get_q2pi(layer_idx, d_act, device)
            d_rot = tr.forward(deficit)
            if layer_idx in self.rot_indices_by_layer:
                r_idx = self.rot_indices_by_layer[layer_idx].to(device=device, dtype=torch.long)
                if r_idx.ndim == 1:
                    r_idx = r_idx[:k_eff].unsqueeze(0).expand(b_sz, -1)
                else:
                    r_idx = r_idx[:, :k_eff]
            else:
                _, r_idx = torch.topk(d_rot.abs(), k=k_eff, dim=-1, largest=True, sorted=False)
            d_rot_masked = torch.zeros_like(d_rot)
            d_rot_masked.scatter_(-1, r_idx, d_rot.gather(-1, r_idx))
            delta_raw = tr.inverse(d_rot_masked)
        elif self.mode == "restore_random_k":
            if self.fact_ids is not None:
                if len(self.fact_ids) != b_sz:
                    raise ValueError(
                        f"fact_ids length {len(self.fact_ids)} != batch size {b_sz}"
                    )
                rand_rows = []
                fb_rows = []
                for b_i, fid in enumerate(self.fact_ids):
                    gen_b = torch.Generator(device="cpu")
                    gen_b.manual_seed(
                        sha256_seed("restore_random_k", layer_idx, d_act, k_eff, self.seed, fid)
                    )
                    rand_rows.append(torch.rand((d_act,), generator=gen_b, dtype=torch.float32))
                    fb_rows.append(torch.randn((k_eff,), generator=gen_b, dtype=torch.float32))
                rand_scores = torch.stack(rand_rows, dim=0).to(device)
                fb_randn = torch.stack(fb_rows, dim=0).to(device)
            else:
                gen = torch.Generator(device="cpu")
                gen.manual_seed(sha256_seed("restore_random_k", layer_idx, d_act, k_eff, self.seed))
                rand_scores = torch.rand((b_sz, d_act), generator=gen, dtype=torch.float32).to(device)
                fb_randn = torch.randn((b_sz, k_eff), generator=gen, dtype=torch.float32).to(device)
            _, rand_idx = torch.topk(rand_scores, k=k_eff, dim=-1, largest=True, sorted=False)
            delta_raw = torch.zeros_like(deficit)
            delta_raw.scatter_(-1, rand_idx, deficit.gather(-1, rand_idx))
            # If random subset has near-zero deficit on a row, use random signed unit vector on those k coords
            raw_e = (delta_raw ** 2).sum(dim=-1)
            zero_rows = raw_e < 1e-24
            if zero_rows.any():
                fallback_signs = torch.sign(fb_randn)
                fallback_signs = torch.where(fallback_signs == 0.0, torch.ones_like(fallback_signs), fallback_signs)
                fb = torch.zeros_like(deficit)
                fb.scatter_(-1, rand_idx, fallback_signs)
                delta_raw = torch.where(zero_rows.unsqueeze(-1), fb, delta_raw)
        else:
            raise ValueError(f"Unhandled restore mode: {self.mode}")

        # Exact energy matching on ||delta_a||_2^2 (never clamped <= 1.0; safe floor 1e-8)
        raw_norm = torch.linalg.norm(delta_raw, dim=-1)  # [B]
        tgt_norm = torch.sqrt(tgt_e.clamp_min(0.0))
        scale = torch.where(
            raw_norm > 1e-8,
            tgt_norm / raw_norm.clamp_min(1e-8),
            torch.zeros_like(raw_norm),
        )
        delta_matched = delta_raw * scale.unsqueeze(-1)
        self.recorded_energy_by_layer[layer_idx] = (delta_matched ** 2).sum(dim=-1).detach().cpu()
        return delta_matched

    def reset(self) -> None:
        self._prefill_done_layers: set[int] = set()

    def attach(self) -> "RecipientNeuronRestoreHook":
        if self._handles:
            raise RuntimeError("RecipientNeuronRestoreHook already attached")
        self.reset()

        first_layer = self.adapter.get_layer(0).layer

        def _sniff_bt(mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            hs = args[0] if args else kwargs.get("hidden_states")
            if isinstance(hs, torch.Tensor) and hs.ndim == 3:
                self._batch_shape = (int(hs.shape[0]), int(hs.shape[1]))

        self._handles.append(first_layer.register_forward_pre_hook(_sniff_bt, with_kwargs=True))

        for l_idx in sorted(self.target_acts_by_layer.keys()):
            spec = self.adapter.get_layer(l_idx)
            if spec.dense_mlp is None:
                raise NotImplementedError(
                    f"RecipientNeuronRestoreHook layer {l_idx} is '{spec.kind}'; dense MLP restoration supported."
                )

            def _down_pre(mod: nn.Module, args: tuple[Any, ...], li: int = l_idx) -> tuple[Any, ...]:
                a_in = args[0]
                orig_shape = a_in.shape
                orig_dtype = a_in.dtype
                if a_in.ndim == 2 and self._batch_shape is not None:
                    b_sz, seq_len = self._batch_shape
                elif a_in.ndim == 3:
                    b_sz, seq_len = int(a_in.shape[0]), int(a_in.shape[1])
                else:
                    raise ValueError(f"Unexpected down_proj input shape: {tuple(orig_shape)}")

                # KV-cache generate() guard: never patch seq_len == 1 decode steps after prefill!
                if seq_len == 1 and li in self._prefill_done_layers:
                    return args

                a_fp32 = a_in.float().clone()
                a_3d = a_fp32.view(b_sz, seq_len, -1)
                pos = _normalize_positions(self.positions, b_sz, seq_len, a_3d.device)
                if pos.ndim != 1:
                    raise ValueError("RecipientNeuronRestoreHook expects 1 position per batch element")
                b_idx = torch.arange(b_sz, device=a_3d.device)
                a_curr = a_3d[b_idx, pos]  # [B, d_act]
                delta = self._compute_delta(li, a_curr)
                a_3d[b_idx, pos] = a_curr + delta
                self._prefill_done_layers.add(li)
                return (a_3d.reshape(orig_shape).to(orig_dtype), *args[1:])

            self._handles.append(spec.dense_mlp.down_proj.register_forward_pre_hook(_down_pre))

        return self

    def remove(self) -> None:
        for h in reversed(self._handles):
            h.remove()
        self._handles.clear()

    def __enter__(self) -> "RecipientNeuronRestoreHook":
        return self.attach()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.remove()


# ---------------------------------------------------------------------------
# 3. Phase 2 Parallel Weight-Level Graft Module & Multi-Layer Cascade Hook
# ---------------------------------------------------------------------------


VALID_GRAFT_ARMS = frozenset(
    {
        "native_topk_jlens",
        "native_topk_act",
        "rot_hidden_q2pi",
        "svd_matched_rank_share",
        "svd_matched_k",
        "full_mlp_graft_add",
        "full_mlp_graft_replace",
        "random_k_neurons",
        "wrong_subject_same_rel",
        "shuffled_R",
        "random_orth_R",
    }
)


def match_write_energy_to_target_norm(
    delta_x: torch.Tensor,
    target_norm: torch.Tensor | float,
    eps: float = 1e-8,
    max_scale: float | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Scale delta_x per token in fp32 so ||delta_x_scaled||_2 matches target_norm.

    NEVER clamps the realized scaling factor to <= 1.0 (avoiding the SCALEREGIME random-control
    under-scaling bug). Tokens with ||delta_x||_2 <= eps are left at zero safely.

    Decode-step semantics (`generate()`):
      When `delta_x` has shape `[B, T_cur, d_B]` and `target_norm` has shape `[B, T_ref]`:
        - Exact match on prompt prefill tokens `[0..T_ref-1]`.
        - On KV-cached decode steps (`T_cur == 1`), uses the final prompt token norm `target_norm[:, -1:]`.
        - On uncached growing decode steps (`T_cur > T_ref`), uses `target_norm[:, :T_ref]` on
          prompt positions and repeats `target_norm[:, -1:]` on generated positions `[T_ref..T_cur-1]`.

    Args:
        delta_x: Tensor of shape [..., d_B] in fp32 (or cast to fp32).
        target_norm: Reference ||Delta_x_B||_2 tensor of shape [...] (broadcastable to delta_x.shape[:-1])
            or scalar float.
        eps: Safe zero-norm floor (default 1e-8) below which tokens are left unscaled.
        max_scale: Optional upper cap on per-token scale factor (None = exact unbounded match).

    Returns:
        (scaled_delta_x_fp32, stats_dict)
    """
    dx = delta_x.float()
    curr_norm = torch.linalg.norm(dx, dim=-1)  # [...]
    if isinstance(target_norm, (int, float)):
        tgt = torch.full_like(curr_norm, float(target_norm))
    else:
        tgt = target_norm.detach().float().to(device=dx.device)
        while tgt.ndim < curr_norm.ndim:
            tgt = tgt.unsqueeze(-1)
        if curr_norm.ndim == 2 and tgt.ndim == 2 and tgt.shape[1] != curr_norm.shape[1]:
            t_cur = int(curr_norm.shape[1])
            t_ref = int(tgt.shape[1])
            if t_cur == 1:
                # KV-cached decode step: match final prompt token's write norm
                tgt = tgt[:, -1:]
            elif t_cur > t_ref:
                # Uncached growing decode step: exact on prefill [0..T_ref-1], final-token norm on decode
                pad = tgt[:, -1:].expand(tgt.shape[0], t_cur - t_ref)
                tgt = torch.cat([tgt, pad], dim=1)
            else:
                tgt = tgt[:, :t_cur]
        tgt = tgt.expand_as(curr_norm)

    valid = curr_norm > float(eps)
    scale = torch.where(valid, tgt.clamp_min(0.0) / curr_norm.clamp_min(float(eps)), torch.zeros_like(curr_norm))
    if max_scale is not None:
        scale = scale.clamp_max(float(max_scale))

    scaled = dx * scale.unsqueeze(-1)
    out_norm = torch.linalg.norm(scaled, dim=-1)
    n_tot = int(curr_norm.numel())
    n_zero = int((~valid).sum().item())
    stats = {
        "n_tokens": float(n_tot),
        "n_zero_norm_tokens": float(n_zero),
        "mean_raw_norm": float(curr_norm.mean().item()) if n_tot > 0 else 0.0,
        "mean_target_norm": float(tgt.mean().item()) if n_tot > 0 else 0.0,
        "mean_matched_norm": float(out_norm.mean().item()) if n_tot > 0 else 0.0,
        "mean_scale": float(scale[valid].mean().item()) if n_tot > n_zero else 0.0,
    }
    return scaled, stats


def compute_svd_rank_share_k(
    k: int,
    d_act_A: int,
    d_model_A: int,
    singular_values: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Compute SCALEREGIME-corrected rank-share SVD budget and effective-rank diagnostics.

    k_svd = max(1, floor((k / d_act_A) * r)), where r = min(d_model_A, d_act_A).
    """
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if d_act_A < 1 or d_model_A < 1:
        raise ValueError(f"Invalid dims d_act_A={d_act_A}, d_model_A={d_model_A}")
    r = min(int(d_model_A), int(d_act_A))
    neuron_share = float(k) / float(d_act_A)
    k_svd_share = max(1, min(r, int(math.floor(neuron_share * r))))

    r_eff: float | None = None
    k_svd_eff: int | None = None
    if singular_values is not None:
        s2 = singular_values.detach().float().pow(2)
        total = s2.sum().clamp_min(1e-30)
        p = (s2 / total).clamp_min(1e-30)
        entropy = -(p * torch.log(p)).sum()
        r_eff = float(torch.exp(entropy).item())
        k_svd_eff = max(1, min(r, int(math.floor(neuron_share * r_eff))))

    return {
        "k": int(k),
        "k_svd": int(k_svd_share),
        "r": int(r),
        "d_act_A": int(d_act_A),
        "d_model_A": int(d_model_A),
        "rank_share": float(k_svd_share) / float(r),
        "neuron_share": float(neuron_share),
        "r_eff": r_eff,
        "k_svd_eff": k_svd_eff,
    }


@dataclass
class DonorSlice:
    """Exported frozen donor MLP layer slice + Procrustes alignment map."""

    l_A: int
    norm_weight: torch.Tensor  # [d_model_A] fp32
    norm_eps: float
    W_gate: torch.Tensor  # [d_rows, d_model_A]
    W_up: torch.Tensor  # [d_rows, d_model_A]
    W_down: torch.Tensor  # [d_model_A, d_rows]
    R: torch.Tensor  # [d_model_B, d_model_A]
    mu_A: torch.Tensor  # [d_model_A]
    mu_B: torch.Tensor  # [d_model_B]
    s_pull: float
    s_push: float
    a_null_mean: torch.Tensor | None = None  # [d_rows]
    act_name: str = "silu"
    d_act_A_full: int | None = None  # original full d_act_A if W_gate/W_up/W_down are pre-sliced
    neuron_indices: torch.Tensor | None = None  # original donor indices of rows in W_gate/W_up/W_down
    post_ffn_norm_weight: torch.Tensor | None = None
    post_ffn_norm_eps: float | None = None

    @property
    def is_full_width(self) -> bool:
        """True iff this slice holds the full un-sliced donor MLP hidden dimension in canonical order."""
        d_rows = int(self.W_down.shape[1])
        if self.d_act_A_full is not None and d_rows != int(self.d_act_A_full):
            return False
        if self.neuron_indices is not None:
            ni = self.neuron_indices.detach().long().cpu().reshape(-1)
            if ni.numel() != d_rows:
                return False
            expected = torch.arange(d_rows, dtype=torch.long)
            if not bool(torch.equal(ni, expected)):
                return False
        return True


def _map_global_indices_to_local(sl: DonorSlice, req_indices: torch.Tensor) -> torch.Tensor:
    """Map global donor neuron IDs through `sl.neuron_indices` when present.

    Raises ValueError loudly if any requested global neuron ID is absent from `sl.neuron_indices`.
    """
    req = req_indices.detach().long().cpu().reshape(-1)
    d_rows = int(sl.W_down.shape[1])
    if sl.neuron_indices is None:
        if req.numel() > 0 and (int(req.min().item()) < 0 or int(req.max().item()) >= d_rows):
            raise IndexError(f"selected_indices out of bounds [0, {d_rows})")
        return req

    stored = sl.neuron_indices.detach().long().cpu().reshape(-1)
    if stored.numel() != d_rows:
        raise ValueError(
            f"DonorSlice.neuron_indices length {stored.numel()} != weight rows {d_rows}"
        )
    # Fast path if stored is sorted strictly increasing (true for export_donor_graft_bundle)
    if stored.numel() <= 1 or bool((stored[1:] > stored[:-1]).all().item()):
        pos = torch.searchsorted(stored, req)
        in_range = (pos >= 0) & (pos < stored.numel())
        clamped = pos.clamp(0, max(stored.numel() - 1, 0))
        valid = in_range & (stored[clamped] == req)
        if not bool(valid.all().item()):
            missing = req[~valid].tolist()[:10]
            raise ValueError(
                f"Requested global donor neuron IDs {missing} are absent from compact "
                f"DonorSlice.neuron_indices (layer l_A={sl.l_A}, n_stored={stored.numel()})."
            )
        return pos

    # General unsorted fallback
    lookup = {int(gid): i for i, gid in enumerate(stored.tolist())}
    local: list[int] = []
    missing_list: list[int] = []
    for gid in req.tolist():
        if gid not in lookup:
            missing_list.append(gid)
        else:
            local.append(lookup[gid])
    if missing_list:
        raise ValueError(
            f"Requested global donor neuron IDs {missing_list[:10]} are absent from "
            f"DonorSlice.neuron_indices (layer l_A={sl.l_A}, n_stored={stored.numel()})."
        )
    return torch.tensor(local, dtype=torch.long)


class ParallelDonorGraft(nn.Module):
    """Standalone fp32 parallel weight-level donor MLP graft mounted at recipient layer l_B.

    Runs at ALL token positions (`all_pos=True`) by default with zero donor forward pass at
    inference. Supports every pre-registered Phase 2 arm:
      - native_topk_jlens, native_topk_act, random_k_neurons, wrong_subject_same_rel,
        shuffled_R, random_orth_R (sparse k-neuron weight surgery)
      - rot_hidden_q2pi (top-k in exact Q_{2Pi}-rotated donor hidden basis)
      - svd_matched_rank_share (CRITICAL FIX: k_svd = max(1, floor((k / d_act_A) * r)))
      - svd_matched_k (secondary SVD mode: k_svd = min(k, r))
      - full_mlp_graft_add (with alpha scalar) & full_mlp_graft_replace
    """

    def __init__(
        self,
        donor_slice: DonorSlice | dict[str, Any],
        arm: str = "native_topk_jlens",
        k: int | None = None,
        selected_indices: Sequence[int] | torch.Tensor | None = None,
        alpha: float = 1.0,
        scale: float | None = None,
        all_pos: bool = True,
        pos_gated: bool | None = None,
        delta_centered: bool = False,
        orth_seed: int = 0,
        svd_selection: str = "static_jlens",
        svd_space: str = "donor",
        svd_cache: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        iso_energy_target_norm: torch.Tensor | float | None = None,
        record_write_norms: bool = False,
        kv_cache_safe: bool = True,
    ) -> None:
        super().__init__()
        if arm not in VALID_GRAFT_ARMS:
            raise ValueError(f"Unknown graft arm '{arm}'. Expected one of {sorted(VALID_GRAFT_ARMS)}")
        svd_sel_aliases = {
            "jlens": "static_jlens",
            "static_jlens": "static_jlens",
            "top_sigma": "static_top_sigma",
            "static_top_sigma": "static_top_sigma",
            "per_token_topk": "per_token_topk",
        }
        if svd_selection not in svd_sel_aliases:
            raise ValueError(
                f"svd_selection must be one of {sorted(svd_sel_aliases.keys())}, got '{svd_selection}'"
            )
        if svd_space not in ("donor", "recipient"):
            raise ValueError(f"svd_space must be 'donor' or 'recipient', got '{svd_space}'")
        if pos_gated is not None:
            all_pos = not bool(pos_gated)
        if scale is not None:
            alpha = float(scale)

        sl = donor_slice if isinstance(donor_slice, DonorSlice) else DonorSlice(**donor_slice)
        self.l_A = int(sl.l_A)
        self.arm = arm
        self.alpha = float(alpha)
        self.all_pos = bool(all_pos)
        self.pos_gated = not self.all_pos
        self.delta_centered = bool(delta_centered)
        self.orth_seed = int(orth_seed)
        self.svd_selection = svd_sel_aliases[svd_selection]
        self.svd_space = svd_space
        self.act_name = sl.act_name
        self.norm_eps = float(sl.norm_eps)
        self.s_pull = float(sl.s_pull)
        self.s_push = float(sl.s_push)
        self.is_replace_mode = arm == "full_mlp_graft_replace"
        self.record_write_norms = bool(record_write_norms)
        self.kv_cache_safe = bool(kv_cache_safe)
        self._prefill_applied: bool = False

        # Register alignment buffers in fp32
        R_fp32 = sl.R.detach().float()
        mu_A_fp32 = sl.mu_A.detach().float()
        mu_B_fp32 = sl.mu_B.detach().float()
        norm_w_fp32 = sl.norm_weight.detach().float()

        self.d_model_B = int(R_fp32.shape[0])
        self.d_model_A = int(R_fp32.shape[1])
        if mu_A_fp32.shape != (self.d_model_A,):
            raise ValueError(f"mu_A shape {tuple(mu_A_fp32.shape)} != ({self.d_model_A},)")
        if mu_B_fp32.shape != (self.d_model_B,):
            raise ValueError(f"mu_B shape {tuple(mu_B_fp32.shape)} != ({self.d_model_B},)")
        if norm_w_fp32.shape != (self.d_model_A,):
            raise ValueError(f"norm_weight shape {tuple(norm_w_fp32.shape)} != ({self.d_model_A},)")

        self.register_buffer("R", R_fp32)
        self.register_buffer("mu_A", mu_A_fp32)
        self.register_buffer("mu_B", mu_B_fp32)
        self.register_buffer("norm_weight", norm_w_fp32)

        w_gate_full = sl.W_gate.detach().float()
        w_up_full = sl.W_up.detach().float()
        w_down_full = sl.W_down.detach().float()
        d_rows = int(w_gate_full.shape[0])
        self.d_act_A_full = int(sl.d_act_A_full) if sl.d_act_A_full is not None else d_rows

        # Gemma donor post_ffn_norm safety: NEVER pass sparse m_S alone through RMSNorm!
        # Always divide by full-output RMS denominator: gamma_post * m_S / rms(m_full).
        if sl.post_ffn_norm_weight is not None:
            if d_rows != self.d_act_A_full:
                raise ValueError(
                    "Grafting from a donor with post_feedforward_layernorm requires full donor MLP "
                    "weights to compute exact full-output RMS denominator rms(m_full); never pass a "
                    "pre-sliced sparse subset through post_feedforward_layernorm alone."
                )
            self.register_buffer("post_ffn_norm_weight", sl.post_ffn_norm_weight.detach().float())
            self.post_ffn_norm_eps = float(sl.post_ffn_norm_eps or 1e-6)
            self.register_buffer("W_gate_full_for_rms", w_gate_full.contiguous())
            self.register_buffer("W_up_full_for_rms", w_up_full.contiguous())
            self.register_buffer("W_down_full_for_rms", w_down_full.contiguous())
        else:
            self.post_ffn_norm_weight = None
            self.post_ffn_norm_eps = None
            self.W_gate_full_for_rms = None
            self.W_up_full_for_rms = None
            self.W_down_full_for_rms = None

        a_null_full = sl.a_null_mean.detach().float() if sl.a_null_mean is not None else None
        if a_null_full is not None and a_null_full.shape != (d_rows,):
            raise ValueError(f"a_null_mean shape {tuple(a_null_full.shape)} != ({d_rows},)")

        # Runtime state for pos_gated diagnostic, iso-energy matching, and logging
        self._target_positions: int | Sequence[int] | torch.Tensor | None = None
        self._iso_energy_target_norm: torch.Tensor | float | None = iso_energy_target_norm
        self.last_write_norms: torch.Tensor | None = None
        self.last_energy_match_stats: dict[str, float] | None = None
        self.svd_meta: dict[str, Any] | None = None
        self._q2pi: FastOrthogonalTransform | None = None

        # Resolve per-arm weight representation in fp32
        sparse_arms = {
            "native_topk_jlens",
            "native_topk_act",
            "random_k_neurons",
            "wrong_subject_same_rel",
            "shuffled_R",
            "random_orth_R",
        }
        # Shared alignment + donor-norm overhead carried at runtime:
        # R [d_B, d_A] + mu_A [d_A] + norm_weight [d_A] + mu_B [d_B]
        align_runtime_params = int(
            self.d_model_A * self.d_model_B + 2 * self.d_model_A + self.d_model_B
        )
        if arm in sparse_arms:
            if selected_indices is not None:
                raw_req = (
                    selected_indices.detach().long().reshape(-1)
                    if isinstance(selected_indices, torch.Tensor)
                    else torch.tensor(list(selected_indices), dtype=torch.long)
                )
                if k is not None:
                    raw_req = raw_req[: int(k)]
                if raw_req.numel() == 0:
                    raise ValueError(f"Arm '{arm}' received empty selected_indices")
                # CRITICAL (#7): ALWAYS map global donor neuron IDs through sl.neuron_indices!
                idx = _map_global_indices_to_local(sl, raw_req)
                global_idx = raw_req.detach().long().cpu()
            elif k is not None and int(k) < d_rows:
                idx = torch.arange(int(k), dtype=torch.long)
                global_idx = (
                    sl.neuron_indices.detach().long().cpu().index_select(0, idx)
                    if sl.neuron_indices is not None
                    else idx
                )
            else:
                idx = torch.arange(d_rows, dtype=torch.long)
                global_idx = (
                    sl.neuron_indices.detach().long().cpu()
                    if sl.neuron_indices is not None
                    else idx
                )

            if idx.numel() == 0:
                raise ValueError(f"Arm '{arm}' received empty selected_indices")

            work_dev = w_gate_full.device
            idx_dev = idx.to(device=work_dev)
            R_dev = R_fp32.to(device=work_dev)
            self.k_active = int(idx.numel())
            self.register_buffer("selected_idx", idx_dev)
            self.register_buffer("selected_global_idx", global_idx.to(device=work_dev))
            self.register_buffer("W_gate", w_gate_full.index_select(0, idx_dev).contiguous())
            self.register_buffer("W_up", w_up_full.to(device=work_dev).index_select(0, idx_dev).contiguous())
            w_down_sub = w_down_full.to(device=work_dev).index_select(1, idx_dev).contiguous()  # [d_A, k]
            self.register_buffer("W_down_donor", w_down_sub)
            w_down_tilde = (self.s_push * (R_dev @ w_down_sub)).contiguous()
            self.register_buffer("W_down_tilde", w_down_tilde)
            if a_null_full is not None:
                self.register_buffer("a_null_sub", a_null_full.to(device=work_dev).index_select(0, idx_dev).contiguous())
            else:
                self.a_null_sub = None
            self.graft_neuron_param_count = int(3 * self.k_active * self.d_model_B)
            self.total_runtime_param_count = int(
                2 * self.k_active * self.d_model_A
                + self.k_active * self.d_model_B
                + align_runtime_params
            )
            self.graft_param_count = self.graft_neuron_param_count

        elif arm in ("full_mlp_graft_add", "full_mlp_graft_replace"):
            work_dev = w_gate_full.device
            R_dev = R_fp32.to(device=work_dev)
            w_down_dev = w_down_full.to(device=work_dev)
            self.k_active = d_rows
            self.register_buffer("W_gate", w_gate_full.contiguous())
            self.register_buffer("W_up", w_up_full.to(device=work_dev).contiguous())
            self.register_buffer("W_down_donor", w_down_dev.contiguous())
            w_down_tilde = (self.s_push * (R_dev @ w_down_dev)).contiguous()
            self.register_buffer("W_down_tilde", w_down_tilde)
            if a_null_full is not None:
                self.register_buffer("a_null_sub", a_null_full.to(device=work_dev).contiguous())
            else:
                self.a_null_sub = None
            self.graft_neuron_param_count = int(3 * d_rows * self.d_model_B)
            self.total_runtime_param_count = int(
                2 * d_rows * self.d_model_A
                + d_rows * self.d_model_B
                + align_runtime_params
            )
            self.graft_param_count = self.graft_neuron_param_count

        elif arm == "rot_hidden_q2pi":
            # CRITICAL (#8): rot_hidden_q2pi requires full un-sliced donor MLP width!
            if not sl.is_full_width:
                raise ValueError(
                    f"Arm 'rot_hidden_q2pi' requires a full-width DonorSlice (got d_rows={d_rows}, "
                    f"d_act_A_full={self.d_act_A_full}, has_neuron_indices={sl.neuron_indices is not None}). "
                    "Re-export donor bundle with include_full_weights=True."
                )
            if selected_indices is None:
                raise ValueError("rot_hidden_q2pi requires selected_indices (top-k in Q_{2Pi} basis)")
            idx = (
                selected_indices.detach().long().reshape(-1)
                if isinstance(selected_indices, torch.Tensor)
                else torch.tensor(list(selected_indices), dtype=torch.long)
            )
            if k is not None:
                idx = idx[: int(k)]
            if idx.numel() == 0:
                raise ValueError("rot_hidden_q2pi received empty selected_indices")
            if int(idx.max().item()) >= d_rows or int(idx.min().item()) < 0:
                raise IndexError(f"rot_hidden_q2pi indices out of bounds [0, {d_rows})")

            work_dev = w_gate_full.device
            R_dev = R_fp32.to(device=work_dev)
            w_down_dev = w_down_full.to(device=work_dev)
            self.k_active = int(idx.numel())
            self.register_buffer("rot_selected_idx", idx.to(device=work_dev))
            self.register_buffer("W_gate", w_gate_full.contiguous())
            self.register_buffer("W_up", w_up_full.to(device=work_dev).contiguous())
            self.register_buffer("W_down_donor", w_down_dev.contiguous())
            w_down_tilde = (self.s_push * (R_dev @ w_down_dev)).contiguous()
            self.register_buffer("W_down_tilde", w_down_tilde)
            if a_null_full is not None:
                self.register_buffer("a_null_sub", a_null_full.to(device=work_dev).contiguous())
            else:
                self.a_null_sub = None
            self._q2pi = make_q2pi_transform(
                layer_idx=self.l_A, d_act=d_rows, seed=self.orth_seed, device=w_gate_full.device
            )
            self.graft_neuron_param_count = int(
                2 * d_rows * self.d_model_B + self.k_active * self.d_model_B
            )
            self.total_runtime_param_count = int(
                2 * d_rows * self.d_model_A
                + d_rows * self.d_model_B
                + align_runtime_params
            )
            self.graft_param_count = self.graft_neuron_param_count

        elif arm in ("svd_matched_rank_share", "svd_matched_k"):
            # CRITICAL (#8): SVD arms require full un-sliced donor MLP width!
            if not sl.is_full_width:
                raise ValueError(
                    f"Arm '{arm}' requires a full-width DonorSlice (got d_rows={d_rows}, "
                    f"d_act_A_full={self.d_act_A_full}, has_neuron_indices={sl.neuron_indices is not None}). "
                    "Re-export donor bundle with include_full_weights=True."
                )
            if k is None:
                raise ValueError(f"Arm '{arm}' requires explicit budget `k`")
            r_donor = min(self.d_model_A, d_rows)
            r_recipient = min(self.d_model_B, self.d_model_A, d_rows)

            if svd_cache is not None:
                u_w, s_w, vh_w = (t.detach().float() for t in svd_cache)
                r = min(int(s_w.shape[0]), r_recipient if self.svd_space == "recipient" else r_donor)
                u_w, s_w, vh_w = u_w[:, :r], s_w[:r], vh_w[:r, :]
            elif self.svd_space == "recipient":
                # Recipient-space SVD: s_push * R @ W_down_A = U_B @ diag(S_B) @ Vh_B.
                # True algebraic rank is bounded by r_recipient = min(d_B, d_A, d_rows)
                # (truncate numerical-zero singular values when d_B > d_A!).
                w_recip = self.s_push * (R_fp32.to(device=w_down_full.device) @ w_down_full)  # [d_B, d_rows]
                u_w, s_w, vh_w = torch.linalg.svd(w_recip, full_matrices=False)
                r = r_recipient
                u_w, s_w, vh_w = u_w[:, :r], s_w[:r], vh_w[:r, :]
            else:
                # Donor-space SVD: W_down_A = U_A @ diag(S_A) @ Vh_A
                u_w, s_w, vh_w = torch.linalg.svd(w_down_full, full_matrices=False)
                r = r_donor
                u_w, s_w, vh_w = u_w[:, :r], s_w[:r], vh_w[:r, :]

            share_info = compute_svd_rank_share_k(
                k=int(k),
                d_act_A=self.d_act_A_full,
                d_model_A=r,
                singular_values=s_w,
            )
            if arm == "svd_matched_rank_share":
                k_svd = int(share_info["k_svd"])
                svd_mode = "rank_share"
            else:
                k_svd = min(int(k), r)
                svd_mode = "matched_k"

            self.k_active = int(k_svd)
            self.register_buffer("W_gate", w_gate_full.contiguous())
            self.register_buffer("W_up", w_up_full.contiguous())

            if self.svd_selection == "per_token_topk":
                # Dynamic per-token top-k_svd by |c_q(t) * sigma_q|
                self.register_buffer("Vh_all", vh_w.contiguous())  # [r, d_rows]
                self.register_buffer("S_all", s_w.contiguous())  # [r]
                if self.svd_space == "recipient":
                    u_scaled = (u_w * s_w.unsqueeze(0)).contiguous()  # [d_B, r]
                else:
                    u_scaled = (self.s_push * (R_fp32 @ (u_w * s_w.unsqueeze(0)))).contiguous()
                self.register_buffer("W_down_svd_all", u_scaled)
                self.svd_selected_idx = None
                self.Vh_sub = None
                self.W_down_tilde = None
                self.W_down_donor = None
                svd_runtime_proj = int(r * d_rows + r * self.d_model_B + r)
            else:
                # CRITICAL (#9): never silently fall back from static_jlens to static_top_sigma!
                if self.svd_selection == "static_jlens":
                    if selected_indices is None:
                        raise ValueError(
                            f"Arm '{arm}' with svd_selection='static_jlens' requires explicit "
                            "`selected_indices` (from donor J-lens SVD attribution). "
                            "Pass svd_selection='static_top_sigma' explicitly for top singular values."
                        )
                    s_idx = (
                        selected_indices.detach().long().reshape(-1)
                        if isinstance(selected_indices, torch.Tensor)
                        else torch.tensor(list(selected_indices), dtype=torch.long)
                    )
                    s_idx = s_idx[:k_svd]
                else:
                    s_idx = torch.arange(k_svd, dtype=torch.long)

                if s_idx.numel() == 0:
                    raise ValueError(f"Arm '{arm}' resolved empty singular component set")
                if int(s_idx.max().item()) >= r or int(s_idx.min().item()) < 0:
                    raise IndexError(f"SVD indices out of bounds [0, {r})")

                work_dev = vh_w.device
                s_idx_dev = s_idx.to(device=work_dev)
                self.k_active = int(s_idx.numel())
                self.register_buffer("svd_selected_idx", s_idx_dev)
                vh_sub = vh_w.index_select(0, s_idx_dev).contiguous()  # [k_svd, d_rows]
                u_s_sub = u_w.to(device=work_dev).index_select(1, s_idx_dev) * s_w.to(device=work_dev).index_select(0, s_idx_dev).unsqueeze(0)
                if self.svd_space == "recipient":
                    w_down_svd_tilde = u_s_sub.contiguous()  # [d_B, k_svd] already includes s_push * R
                    self.W_down_donor = None
                else:
                    self.register_buffer("W_down_donor", u_s_sub.contiguous())  # [d_A, k_svd]
                    w_down_svd_tilde = (self.s_push * (R_fp32 @ u_s_sub)).contiguous()  # [d_B, k_svd]
                self.register_buffer("Vh_sub", vh_sub)
                self.register_buffer("W_down_tilde", w_down_svd_tilde)
                svd_runtime_proj = int(self.k_active * (d_rows + self.d_model_B))

            self.svd_meta = {
                "k": int(k),
                "k_svd": int(self.k_active),
                "r": int(r),
                "r_donor": int(r_donor),
                "r_recipient": int(r_recipient),
                "rank_share": float(self.k_active) / float(r),
                "neuron_share": float(share_info["neuron_share"]),
                "r_eff": share_info["r_eff"],
                "k_svd_eff": share_info["k_svd_eff"],
                "svd_mode": svd_mode,
                "svd_space": self.svd_space,
                "svd_selection": self.svd_selection,
                "exceeds_quarter_r": bool(self.k_active > (r // 4)),
            }

            if a_null_full is not None:
                self.register_buffer("a_null_sub", a_null_full.contiguous())
            else:
                self.a_null_sub = None
            self.graft_neuron_param_count = int(
                2 * d_rows * self.d_model_B + self.k_active * (d_rows + self.d_model_B)
            )
            self.total_runtime_param_count = int(
                2 * d_rows * self.d_model_A + svd_runtime_proj + align_runtime_params
            )
            self.graft_param_count = self.graft_neuron_param_count
        else:
            raise ValueError(f"Unhandled graft arm: {arm}")

    def reset(self) -> None:
        self._prefill_applied = False

    def set_target_positions(self, positions: int | Sequence[int] | torch.Tensor | None) -> None:
        """Set token positions for pos_gated diagnostic (used only when all_pos=False)."""
        self._target_positions = positions
        self._prefill_applied = False

    def set_iso_energy_target_norm(self, target_norm: torch.Tensor | float | None) -> None:
        self._iso_energy_target_norm = target_norm

    def _apply_donor_post_ffn_norm_with_full_rms(
        self,
        m_sparse_donor: torch.Tensor,
        u_A: torch.Tensor,
    ) -> torch.Tensor:
        """Exact Gemma donor post-FFN norm: gamma_post * m_S / rms(m_full), then s_push * R."""
        assert self.post_ffn_norm_weight is not None and self.post_ffn_norm_eps is not None
        assert self.W_gate_full_for_rms is not None and self.W_up_full_for_rms is not None
        assert self.W_down_full_for_rms is not None
        g_full = F.linear(u_A, self.W_gate_full_for_rms)
        up_full = F.linear(u_A, self.W_up_full_for_rms)
        a_full = apply_activation_fp32(g_full, self.act_name) * up_full
        m_full = F.linear(a_full, self.W_down_full_for_rms)
        inv_rms_full = torch.rsqrt(m_full.pow(2).mean(dim=-1, keepdim=True) + self.post_ffn_norm_eps)
        m_normed = m_sparse_donor * inv_rms_full * self.post_ffn_norm_weight
        return self.s_push * F.linear(m_normed, self.R)

    def forward(self, x_B: torch.Tensor) -> torch.Tensor:
        """Compute fp32 residual-stream graft write Delta_x_B(x_B) of shape [..., d_B]."""
        x_fp32 = x_B.float()
        dev = x_fp32.device
        if self.R.device != dev:
            self.to(dev)

        # KV-cache generate() guard for pos_gated (all_pos=False): skip decode steps cleanly!
        if (not self.all_pos) and self.kv_cache_safe and x_fp32.ndim == 3:
            seq_len = int(x_fp32.shape[1])
            if seq_len == 1 and self._prefill_applied:
                zeros = torch.zeros_like(x_fp32)
                if self.record_write_norms:
                    self.last_write_norms = torch.zeros(x_fp32.shape[:-1], dtype=torch.float32)
                return zeros

        # 1. Pull back recipient residual stream to donor space: x_hat_A = mu_A + s_pull * R^T (x_B - mu_B)
        x_hat_A = self.mu_A + self.s_pull * F.linear(x_fp32 - self.mu_B, self.R.transpose(0, 1))

        # 2. Donor's exact frozen pre-MLP RMSNorm in fp32
        u_A = apply_rmsnorm_fp32(x_hat_A, self.norm_weight, self.norm_eps)

        # 3. Donor SwiGLU / GeGLU activation in fp32
        gate = F.linear(u_A, self.W_gate)
        up = F.linear(u_A, self.W_up)
        a = apply_activation_fp32(gate, self.act_name) * up

        if self.delta_centered and self.a_null_sub is not None:
            a = a - self.a_null_sub

        # 4. Arm-specific write projection into recipient space
        use_donor_post_norm = self.post_ffn_norm_weight is not None
        if self.arm == "rot_hidden_q2pi":
            assert self._q2pi is not None
            self._q2pi.to(dev)
            z = self._q2pi.forward(a)
            z_masked = torch.zeros_like(z)
            idx_exp = self.rot_selected_idx.view(*([1] * (z.ndim - 1)), -1).expand(
                *z.shape[:-1], self.rot_selected_idx.shape[0]
            )
            z_masked.scatter_(-1, idx_exp, z.gather(-1, idx_exp))
            a_eff = self._q2pi.inverse(z_masked)
            if use_donor_post_norm:
                delta_x = self._apply_donor_post_ffn_norm_with_full_rms(
                    F.linear(a_eff, self.W_down_donor), u_A
                )
            else:
                delta_x = F.linear(a_eff, self.W_down_tilde)
        elif self.arm in ("svd_matched_rank_share", "svd_matched_k"):
            if self.svd_selection == "per_token_topk":
                c_all = F.linear(a, self.Vh_all)  # [..., r]
                scores = (c_all * self.S_all).abs()
                _, top_idx = torch.topk(scores, k=self.k_active, dim=-1, largest=True, sorted=False)
                c_masked = torch.zeros_like(c_all)
                c_masked.scatter_(-1, top_idx, c_all.gather(-1, top_idx))
                delta_x = F.linear(c_masked, self.W_down_svd_all)
            else:
                c = F.linear(a, self.Vh_sub)  # [..., k_svd]
                if use_donor_post_norm and self.W_down_donor is not None:
                    delta_x = self._apply_donor_post_ffn_norm_with_full_rms(
                        F.linear(c, self.W_down_donor), u_A
                    )
                else:
                    delta_x = F.linear(c, self.W_down_tilde)
        else:
            if use_donor_post_norm:
                delta_x = self._apply_donor_post_ffn_norm_with_full_rms(
                    F.linear(a, self.W_down_donor), u_A
                )
            else:
                delta_x = F.linear(a, self.W_down_tilde)

        # 5. Optional pos_gated diagnostic (all_pos=True is primary!)
        if not self.all_pos:
            if self._target_positions is None:
                raise RuntimeError("ParallelDonorGraft with all_pos=False requires set_target_positions()")
            if delta_x.ndim != 3:
                raise ValueError(f"pos_gated mode requires 3D tensor [B, T, d_B], got {tuple(delta_x.shape)}")
            b_sz, seq_len, _ = delta_x.shape
            pos = _normalize_positions(self._target_positions, b_sz, seq_len, dev)
            mask = torch.zeros((b_sz, seq_len), device=dev, dtype=torch.bool)
            b_idx = torch.arange(b_sz, device=dev)
            if pos.ndim == 1:
                mask[b_idx, pos] = True
            else:
                mask[b_idx.unsqueeze(1), pos] = True
            delta_x = torch.where(mask.unsqueeze(-1), delta_x, torch.zeros_like(delta_x))
            self._prefill_applied = True

        # 6. Optional iso-energy write matching (unclamped per-token realized ||Delta_B(t)||_2)
        if self._iso_energy_target_norm is not None:
            delta_x, self.last_energy_match_stats = match_write_energy_to_target_norm(
                delta_x, self._iso_energy_target_norm
            )
        else:
            self.last_energy_match_stats = None

        # CRITICAL (#6): Apply alpha AFTER iso-energy matching so alpha is never silently
        # cancelled by per-token norm rescaling!
        if self.alpha != 1.0:
            delta_x = delta_x * self.alpha

        if self.record_write_norms:
            self.last_write_norms = torch.linalg.norm(delta_x, dim=-1).detach().cpu()

        return delta_x

    def diagnostics(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "l_A": self.l_A,
            "arm": self.arm,
            "k_active": self.k_active,
            "d_act_A_full": self.d_act_A_full,
            "d_model_A": self.d_model_A,
            "d_model_B": self.d_model_B,
            "alpha": self.alpha,
            "all_pos": self.all_pos,
            "delta_centered": self.delta_centered,
            "is_replace_mode": self.is_replace_mode,
            "graft_param_count": self.graft_param_count,
            "graft_neuron_param_count": self.graft_neuron_param_count,
            "total_runtime_param_count": self.total_runtime_param_count,
            "s_pull": self.s_pull,
            "s_push": self.s_push,
        }
        if self.svd_meta is not None:
            out["svd_meta"] = dict(self.svd_meta)
        if self.last_write_norms is not None:
            out["mean_write_norm"] = float(self.last_write_norms.mean().item())
            out["max_write_norm"] = float(self.last_write_norms.max().item())
        if self.last_energy_match_stats is not None:
            out["energy_match_stats"] = dict(self.last_energy_match_stats)
        return out


class MultiLayerGraftSchedule:
    """Mount 1 or more ParallelDonorGraft modules into recipient layers (M=1, 4, 6 cascades).

    At each paired recipient layer l_B:
      1. Captures recipient's LIVE pre-MLP residual stream x_B^{(l_B)} (including all upstream grafts).
      2. Computes Delta_x_B^{(l_B)}(x_B^{(l_B)}) in fp32 across ALL token positions (all_pos=True).
      3. Adds Delta_x_B to recipient's MLP contribution (or replaces it for full_mlp_graft_replace),
         attaching AFTER post_feedforward_layernorm if present (Gemma-2 / OLMo-3 safety!).
    """

    def __init__(
        self,
        model: nn.Module | ModelAdapter,
        grafts: Sequence[tuple[int, ParallelDonorGraft]] | dict[int, ParallelDonorGraft],
        strict_compute_zero: bool = False,
    ) -> None:
        self.adapter = _ensure_adapter(model)
        self.strict_compute_zero = bool(strict_compute_zero)
        pairs = list(grafts.items()) if isinstance(grafts, dict) else list(grafts)
        if not pairs:
            raise ValueError("MultiLayerGraftSchedule requires at least one (l_B, graft) entry")
        # Sort monotonically by recipient layer index and forbid duplicates.
        pairs.sort(key=lambda kv: int(kv[0]))
        seen: set[int] = set()
        self.grafts: list[tuple[int, ParallelDonorGraft]] = []
        for l_b, graft in pairs:
            l_b_int = int(l_b)
            if l_b_int in seen:
                raise ValueError(f"Duplicate recipient layer {l_b_int} in MultiLayerGraftSchedule")
            seen.add(l_b_int)
            spec = self.adapter.get_layer(l_b_int)
            if graft.d_model_B != spec.d_model:
                raise ValueError(
                    f"Graft d_model_B={graft.d_model_B} != recipient layer {l_b_int} d_model={spec.d_model}"
                )
            self.grafts.append((l_b_int, graft))

        self._handles: list[Any] = []
        self._live_x_pre_mlp: dict[int, torch.Tensor] = {}

    def set_target_positions(self, positions: int | Sequence[int] | torch.Tensor | None) -> None:
        for _, g in self.grafts:
            g.set_target_positions(positions)

    def set_record_write_norms(self, enabled: bool) -> None:
        for _, g in self.grafts:
            g.record_write_norms = bool(enabled)

    def set_iso_energy_targets(self, targets_by_layer: dict[int, torch.Tensor | float] | None) -> None:
        for l_b, g in self.grafts:
            if targets_by_layer is None:
                g.set_iso_energy_target_norm(None)
            elif l_b in targets_by_layer:
                g.set_iso_energy_target_norm(targets_by_layer[l_b])
            else:
                raise KeyError(f"Missing iso-energy target norm for recipient layer {l_b}")

    def get_recorded_write_norms(self) -> dict[int, torch.Tensor]:
        out: dict[int, torch.Tensor] = {}
        for l_b, g in self.grafts:
            if g.last_write_norms is not None:
                out[l_b] = g.last_write_norms.clone()
        return out

    def reset(self) -> None:
        self._live_x_pre_mlp.clear()
        for _, g in self.grafts:
            g.reset()

    def attach(self) -> "MultiLayerGraftSchedule":
        if self._handles:
            raise RuntimeError("MultiLayerGraftSchedule already attached")
        self.reset()

        for l_b, graft in self.grafts:
            spec = self.adapter.get_layer(l_b)

            # Hook 1: capture RAW live pre-MLP residual stream h_mid_B via pre-hook on pre-MLP norm
            # (Llama/Qwen: post_attention_layernorm; Gemma-2/4: pre_feedforward_layernorm; OLMo-3: mlp_block)
            pre_capture_mod = spec.pre_mlp_norm if spec.pre_mlp_norm is not None else spec.mlp_block

            def _capture_pre_mlp(mod: nn.Module, args: tuple[Any, ...], li: int = l_b) -> None:
                if not args or not isinstance(args[0], torch.Tensor):
                    raise RuntimeError(f"Failed to capture pre-MLP residual stream at layer {li}")
                self._live_x_pre_mlp[li] = args[0]

            self._handles.append(pre_capture_mod.register_forward_pre_hook(_capture_pre_mlp))

            # Hook 2: inject Delta_x_B at decoder-layer output (strictly AFTER any recipient
            # post_feedforward_layernorm, works identically for dense, MoE, Gemma-2/4, OLMo-3!).
            # Identity parity invariant: when alpha == 0.0 (additive mode), return `out` untouched!
            def _inject_layer_out(
                mod: nn.Module,
                inp: Any,
                out: Any,
                li: int = l_b,
                gr: ParallelDonorGraft = graft,
            ) -> Any:
                if li not in self._live_x_pre_mlp:
                    raise RuntimeError(f"Pre-MLP residual stream h_mid_B missing at layer {li}")
                x_mid_live = self._live_x_pre_mlp.pop(li)

                # Exact bit-for-bit identity hook parity when scale/alpha == 0.0 in additive mode
                # (unless strict_compute_zero=True, which executes the full arithmetic path so
                # invalid/NaN alignment maps R are surfaced during identity diagnostics!).
                if (not self.strict_compute_zero) and (not gr.is_replace_mode) and gr.alpha == 0.0:
                    if gr.record_write_norms:
                        gr.last_write_norms = torch.zeros(x_mid_live.shape[:-1], dtype=torch.float32)
                    return out

                delta_x = gr(x_mid_live)  # fp32 [..., d_B]

                if isinstance(out, tuple):
                    base_out = out[0]
                    if gr.is_replace_mode:
                        # Replace recipient MLP output: h_out = h_mid + Delta_x_B
                        new_out = (x_mid_live.float() + delta_x).to(base_out.dtype)
                    else:
                        # Additive residual graft: h_out = (h_mid + MLP_B(h_mid)) + Delta_x_B
                        new_out = (base_out.float() + delta_x).to(base_out.dtype)
                    return (new_out, *out[1:])

                if gr.is_replace_mode:
                    return (x_mid_live.float() + delta_x).to(out.dtype)
                return (out.float() + delta_x).to(out.dtype)

            self._handles.append(spec.layer.register_forward_hook(_inject_layer_out))

        return self

    def remove(self) -> None:
        for h in reversed(self._handles):
            h.remove()
        self._handles.clear()
        self._live_x_pre_mlp.clear()

    def __enter__(self) -> "MultiLayerGraftSchedule":
        return self.attach()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.remove()

    def get_diagnostics(self) -> dict[str, Any]:
        per_layer = {str(l_b): g.diagnostics() for l_b, g in self.grafts}
        return {
            "n_grafted_layers": len(self.grafts),
            "recipient_layers": [l_b for l_b, _ in self.grafts],
            "total_graft_params": int(sum(g.graft_param_count for _, g in self.grafts)),
            "total_graft_neuron_params": int(
                sum(g.graft_neuron_param_count for _, g in self.grafts)
            ),
            "total_runtime_params": int(
                sum(g.total_runtime_param_count for _, g in self.grafts)
            ),
            "strict_compute_zero": self.strict_compute_zero,
            "per_layer": per_layer,
        }
