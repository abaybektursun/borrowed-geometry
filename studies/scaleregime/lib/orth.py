"""Fast and exact orthogonal transforms in pure PyTorch fp32.

Implements:
  - Pure-PyTorch orthonormal DCT-II and IDCT-II (norm='ortho') using torch.fft.rfft / irfft
    (zero scipy dependency; full speed on CPU and CUDA for any integer dimension d >= 1).
  - FastOrthogonalTransform: exact 2-pass permuted signed orthonormal DCT-II
        Q_{2Pi}(x)   = D3 * DCT(Pi(D2 * DCT(D1 * x)))
        Q_{2Pi}^T(y) = D1 * IDCT(D2 * Pi_inv(IDCT(D3 * y)))
  - ExactHaarTransform: exact Haar-random orthogonal matrix via QR decomposition
    with sign-corrected diagonal (Mezzadri 2007) in fp32.
  - verify_orthogonality: asserts round-trip, norm, and inner-product preservation < tol.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from .stats import sha256_seed


def _normalize_seed_parts(seed: int | str | Sequence[Any]) -> tuple[Any, ...]:
    if isinstance(seed, (list, tuple)):
        if len(seed) == 0:
            raise ValueError("seed sequence must be non-empty")
        return tuple(seed)
    return (seed,)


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

    # Makhoul's even/odd-reversed permutation: v = [x_0, x_2, ..., x_{odd_last}, ..., x_1]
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
    """Exact orthonormal IDCT-II (= DCT-III, norm='ortho') along dim=-1 in fp32 using irfft."""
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
    # y_rev[k] = y[n - k] for k = 1..m-1, and 0 at k = 0.
    zeros_first = torch.zeros_like(y_fp32[..., :1])
    y_rev = torch.cat([zeros_first, y_fp32[..., n_even:].flip(-1)], dim=-1) * math.sqrt(n / 2.0)

    # Complex Z_k = (y_fwd_k - i * y_rev_k) * (cos_inv_k + i * sin_inv_k)
    re = y_fwd * cos_inv + y_rev * sin_inv
    im = y_fwd * sin_inv - y_rev * cos_inv
    z = torch.complex(re, im)

    v = torch.fft.irfft(z, n=n, dim=-1)
    x = torch.empty_like(v)
    x[..., 0::2] = v[..., :n_even]
    x[..., 1::2] = v[..., n_even:].flip(-1)
    return x


class FastOrthogonalTransform:
    """Exact 2-pass permuted signed orthonormal DCT-II in pure PyTorch fp32.

    Q_{2Pi}(x)   = D3 * DCT(Pi(D2 * DCT(D1 * x)))
    Q_{2Pi}^T(y) = D1 * IDCT(D2 * Pi_inv(IDCT(D3 * y)))
    """

    def __init__(
        self,
        d: int,
        seed: int | str | Sequence[Any],
        device: torch.device | str = "cpu",
    ) -> None:
        if d < 1:
            raise ValueError(f"Dimension d must be >= 1, got {d}")
        self.d = int(d)
        self.seed_parts = _normalize_seed_parts(seed)
        self.seed_int = sha256_seed("FastOrthogonalTransform", self.d, *self.seed_parts)
        self.device = torch.device(device)

        # Generate on CPU for cross-device bit-reproducibility, then move to device.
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
        self.d1 = self.d1.to(target)
        self.d2 = self.d2.to(target)
        self.d3 = self.d3.to(target)
        self.perm = self.perm.to(target)
        self.inv_perm = self.inv_perm.to(target)
        self._cos_fwd = self._cos_fwd.to(target)
        self._sin_fwd = self._sin_fwd.to(target)
        self._scale_fwd = self._scale_fwd.to(target)
        self._cos_inv = self._cos_inv.to(target)
        self._sin_inv = self._sin_inv.to(target)
        self._scale_inv = self._scale_inv.to(target)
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


class ExactHaarTransform:
    """Exact Haar-random orthogonal matrix via QR with sign-corrected diagonal in fp32.

    Optionally accepts perturb_eps > 0 (Q + perturb_eps * I) strictly for G_ORTHO
    failing-input verification.
    """

    def __init__(
        self,
        d: int,
        seed: int | str | Sequence[Any],
        device: torch.device | str = "cpu",
        perturb_eps: float = 0.0,
    ) -> None:
        if d < 1:
            raise ValueError(f"Dimension d must be >= 1, got {d}")
        self.d = int(d)
        self.seed_parts = _normalize_seed_parts(seed)
        self.seed_int = sha256_seed("ExactHaarTransform", self.d, *self.seed_parts)
        self.device = torch.device(device)
        self.perturb_eps = float(perturb_eps)

        # Deterministic CPU QR decomposition in fp32, then move to target device.
        gen = torch.Generator(device="cpu")
        gen.manual_seed(self.seed_int)
        g = torch.randn((self.d, self.d), generator=gen, dtype=torch.float32)
        q, r = torch.linalg.qr(g)
        diag_sign = torch.sign(torch.diag(r))
        diag_sign = torch.where(diag_sign == 0.0, torch.ones_like(diag_sign), diag_sign)
        q = q * diag_sign.unsqueeze(0)
        if self.perturb_eps != 0.0:
            q = q + self.perturb_eps * torch.eye(self.d, dtype=torch.float32)
        self.q = q.to(self.device)

    def to(self, device: torch.device | str) -> "ExactHaarTransform":
        target = torch.device(device)
        if target == self.device:
            return self
        self.device = target
        self.q = self.q.to(target)
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.d:
            raise ValueError(f"Expected last dim {self.d}, got {x.shape[-1]}")
        if x.device != self.device:
            self.to(x.device)
        return F.linear(x.float(), self.q)

    def inverse(self, y: torch.Tensor) -> torch.Tensor:
        if y.shape[-1] != self.d:
            raise ValueError(f"Expected last dim {self.d}, got {y.shape[-1]}")
        if y.device != self.device:
            self.to(y.device)
        return F.linear(y.float(), self.q.transpose(0, 1))


def verify_orthogonality(
    transform: FastOrthogonalTransform | ExactHaarTransform,
    d: int,
    device: torch.device | str = "cpu",
    tol: float = 1e-5,
    seed: int = 0,
    n_probes: int = 16,
    raise_on_fail: bool = True,
) -> dict[str, float | bool]:
    """Verify orthogonality of transform in fp32: round-trip, norm, and Gram preservation."""
    if d < 1:
        raise ValueError(f"Dimension d must be >= 1, got {d}")
    target = torch.device(device)
    transform.to(target)

    gen = torch.Generator(device="cpu")
    gen.manual_seed(sha256_seed("verify_orthogonality", d, seed))
    x = torch.randn((n_probes, d), generator=gen, dtype=torch.float32).to(target)

    with torch.no_grad():
        y = transform.forward(x)
        x_rec = transform.inverse(y)
        y_from_inv = transform.forward(transform.inverse(x))

        x_norm_f = torch.linalg.norm(x).clamp_min(1e-30)
        roundtrip_rel_err = float((torch.linalg.norm(x_rec - x) / x_norm_f).item())
        inv_fwd_rel_err = float((torch.linalg.norm(y_from_inv - x) / x_norm_f).item())

        row_norms_x = torch.linalg.norm(x, dim=-1).clamp_min(1e-30)
        row_norms_y = torch.linalg.norm(y, dim=-1)
        norm_rel_err = float(((row_norms_y - row_norms_x).abs() / row_norms_x).max().item())

        gram_x = x @ x.transpose(0, 1)
        gram_y = y @ y.transpose(0, 1)
        gram_rel_err = float(
            (torch.linalg.norm(gram_y - gram_x) / torch.linalg.norm(gram_x).clamp_min(1e-30)).item()
        )

    max_err = max(roundtrip_rel_err, inv_fwd_rel_err, norm_rel_err, gram_rel_err)
    passed = math.isfinite(max_err) and (max_err < tol)
    result: dict[str, float | bool] = {
        "roundtrip_rel_err": roundtrip_rel_err,
        "inv_fwd_rel_err": inv_fwd_rel_err,
        "norm_rel_err": norm_rel_err,
        "gram_rel_err": gram_rel_err,
        "max_rel_err": max_err,
        "tol": float(tol),
        "passed": passed,
    }
    if raise_on_fail and not passed:
        raise AssertionError(
            f"Orthogonality check failed (tol={tol}): {result}"
        )
    return result
