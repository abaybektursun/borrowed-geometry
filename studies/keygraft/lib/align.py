"""Closed-form fp32 Procrustes alignment, semi-orthogonal scaling, controls, and Q_{2Pi} transforms.

Implements SPEC.md §1.1 & §1.3 strictly in fp32 (CPU or CUDA):
  - fit_procrustes(Z_A, Z_B): thin SVD of Z_B_c^T Z_A_c = U S V^T, R = U V^T in R^{d_B x d_A},
    exact Plato's Key global scale s_pk = ||Z_B_c||_F / ||Z_A_c||_F, and exact semi-orthogonal
    spread-matched scales s_pull = ||Z_A_c||_F / ||Z_B_c @ R||_F, s_push = ||Z_B_c||_F / ||Z_A_c @ R.T||_F.
  - map_key(z_A, map_obj, mode="pk"|"push") and pull_resid(x_B, map_obj, mode="pull"|"pk_inv").
  - Controls: fit_shuffled_procrustes, make_random_orth_map (exact Haar on Stiefel/O(d)),
    fit_pca_procrustes (k-PC subspace Procrustes), fit_ridge_map (closed-form SVD ridge).
  - Re-exports FastOrthogonalTransform (Q_{2Pi}), ExactHaarTransform, and verify_orthogonality
    from studies/scaleregime/lib/orth.py with a self-contained fallback for standalone tarballs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .stats import sha256_seed

# Re-export exact orthogonal transforms from SCALEREGIME when available, with an
# identical standalone pure-PyTorch fp32 fallback so isolated tarballs run cleanly.
try:
    from studies.scaleregime.lib.orth import (
        ExactHaarTransform,
        FastOrthogonalTransform,
        verify_orthogonality,
    )
except ImportError:

    def _normalize_seed_parts(seed: int | str | Sequence[Any]) -> tuple[Any, ...]:
        if isinstance(seed, (list, tuple)):
            if len(seed) == 0:
                raise ValueError("seed sequence must be non-empty")
            return tuple(seed)
        return (seed,)

    def _dct2_ortho(
        x: torch.Tensor,
        cos_phase: torch.Tensor | None = None,
        sin_phase: torch.Tensor | None = None,
        scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x_fp32 = x.float()
        n = x_fp32.shape[-1]
        if n < 1:
            raise ValueError(f"DCT dimension must be >= 1, got {n}")
        if n == 1:
            return x_fp32
        v = torch.cat([x_fp32[..., 0::2], x_fp32[..., 1::2].flip(-1)], dim=-1)
        vr = torch.fft.rfft(v, dim=-1)
        v_tail = vr[..., 1:-1].flip(-1).conj() if (n % 2 == 0) else vr[..., 1:].flip(-1).conj()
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

    def _idct2_ortho(
        y: torch.Tensor,
        cos_inv: torch.Tensor | None = None,
        sin_inv: torch.Tensor | None = None,
        scale_fwd: torch.Tensor | None = None,
    ) -> torch.Tensor:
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
        v = torch.fft.irfft(torch.complex(re, im), n=n, dim=-1)
        x = torch.empty_like(v)
        x[..., 0::2] = v[..., :n_even]
        x[..., 1::2] = v[..., n_even:].flip(-1)
        return x

    class FastOrthogonalTransform:  # type: ignore[no-redef]
        """Exact 2-pass permuted signed orthonormal DCT-II in pure PyTorch fp32."""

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
            z = _dct2_ortho(z, self._cos_fwd, self._sin_fwd, self._scale_fwd)
            z = z * self.d2
            z = z.index_select(-1, self.perm)
            z = _dct2_ortho(z, self._cos_fwd, self._sin_fwd, self._scale_fwd)
            return z * self.d3

        def inverse(self, y: torch.Tensor) -> torch.Tensor:
            if y.shape[-1] != self.d:
                raise ValueError(f"Expected last dim {self.d}, got {y.shape[-1]}")
            if y.device != self.device:
                self.to(y.device)
            z = y.float() * self.d3
            z = _idct2_ortho(z, self._cos_inv, self._sin_inv, self._scale_inv)
            z = z.index_select(-1, self.inv_perm)
            z = z * self.d2
            z = _idct2_ortho(z, self._cos_inv, self._sin_inv, self._scale_inv)
            return z * self.d1

    class ExactHaarTransform:  # type: ignore[no-redef]
        """Exact Haar-random orthogonal matrix via QR with sign-corrected diagonal in fp32."""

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

    def verify_orthogonality(  # type: ignore[no-redef]
        transform: FastOrthogonalTransform | ExactHaarTransform,
        d: int,
        device: torch.device | str = "cpu",
        tol: float = 1e-5,
        seed: int = 0,
        n_probes: int = 16,
        raise_on_fail: bool = True,
    ) -> dict[str, float | bool]:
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
            raise AssertionError(f"Orthogonality check failed (tol={tol}): {result}")
        return result


def _svd_compute_device(device: torch.device) -> torch.device:
    """Return a float64-capable device (MPS lacks fp64, so fall back to CPU for SVD only)."""
    return torch.device("cpu") if device.type == "mps" else device


def _as_fp64_2d(
    z: torch.Tensor | np.ndarray,
    name: str,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.device]:
    """Validate 2D finite input and return (fp64_tensor_on_svd_dev, target_output_device)."""
    if isinstance(z, np.ndarray):
        t = torch.from_numpy(z)
    elif isinstance(z, torch.Tensor):
        t = z.detach()
    else:
        raise TypeError(f"{name} must be a torch.Tensor or np.ndarray, got {type(z)}")
    if t.ndim != 2:
        raise ValueError(f"{name} must be 2D [N, d], got shape {tuple(t.shape)}")
    if t.shape[0] < 2 or t.shape[1] < 1:
        raise ValueError(f"{name} must have N >= 2 and d >= 1, got shape {tuple(t.shape)}")
    out_dev = torch.device(device) if device is not None else t.device
    svd_dev = _svd_compute_device(out_dev)
    t64 = t.to(device=svd_dev, dtype=torch.float64)
    if not bool(torch.isfinite(t64).all().item()):
        raise ValueError(f"{name} contains NaN or Inf")
    return t64, out_dev


def _semi_orth_error(R: torch.Tensor) -> float:
    """Return ||R R^T - I||_F / sqrt(d_B) if d_B <= d_A else ||R^T R - I||_F / sqrt(d_A)."""
    d_b, d_a = R.shape
    dt = R.dtype
    if d_b <= d_a:
        gram = R @ R.transpose(0, 1)
        eye = torch.eye(d_b, device=R.device, dtype=dt)
        return float((torch.linalg.norm(gram - eye) / math.sqrt(float(d_b))).item())
    gram = R.transpose(0, 1) @ R
    eye = torch.eye(d_a, device=R.device, dtype=dt)
    return float((torch.linalg.norm(gram - eye) / math.sqrt(float(d_a))).item())


@dataclass
class ProcrustesMap:
    """Container for a residual-stream alignment map from donor A (d_A) to recipient B (d_B)."""

    R: torch.Tensor  # [d_B, d_A], fp32
    mu_A: torch.Tensor  # [d_A], fp32
    mu_B: torch.Tensor  # [d_B], fp32
    s_pk: float
    s_pull: float
    s_push: float
    d_A: int
    d_B: int
    n_train: int
    rank: int
    kind: str = "procrustes"
    R_pull: torch.Tensor | None = None  # Optional explicit reverse linear map [d_A, d_B] (ridge)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def device(self) -> torch.device:
        return self.R.device

    def to(self, device: torch.device | str) -> "ProcrustesMap":
        target = torch.device(device)
        return ProcrustesMap(
            R=self.R.to(device=target, dtype=torch.float32),
            mu_A=self.mu_A.to(device=target, dtype=torch.float32),
            mu_B=self.mu_B.to(device=target, dtype=torch.float32),
            s_pk=self.s_pk,
            s_pull=self.s_pull,
            s_push=self.s_push,
            d_A=self.d_A,
            d_B=self.d_B,
            n_train=self.n_train,
            rank=self.rank,
            kind=self.kind,
            R_pull=None if self.R_pull is None else self.R_pull.to(device=target, dtype=torch.float32),
            metadata=dict(self.metadata),
        )

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "R": self.R.detach().cpu().to(torch.float32),
            "mu_A": self.mu_A.detach().cpu().to(torch.float32),
            "mu_B": self.mu_B.detach().cpu().to(torch.float32),
            "s_pk": float(self.s_pk),
            "s_pull": float(self.s_pull),
            "s_push": float(self.s_push),
            "d_A": int(self.d_A),
            "d_B": int(self.d_B),
            "n_train": int(self.n_train),
            "rank": int(self.rank),
            "kind": str(self.kind),
            "R_pull": None if self.R_pull is None else self.R_pull.detach().cpu().to(torch.float32),
            "metadata": dict(self.metadata),
        }
        torch.save(payload, target)
        return target

    @classmethod
    def load(cls, path: str | Path, device: torch.device | str = "cpu") -> "ProcrustesMap":
        target = torch.device(device)
        payload = torch.load(Path(path), map_location=target, weights_only=False)
        r_pull = payload.get("R_pull", None)
        return cls(
            R=payload["R"].to(device=target, dtype=torch.float32),
            mu_A=payload["mu_A"].to(device=target, dtype=torch.float32),
            mu_B=payload["mu_B"].to(device=target, dtype=torch.float32),
            s_pk=float(payload["s_pk"]),
            s_pull=float(payload["s_pull"]),
            s_push=float(payload["s_push"]),
            d_A=int(payload["d_A"]),
            d_B=int(payload["d_B"]),
            n_train=int(payload["n_train"]),
            rank=int(payload["rank"]),
            kind=str(payload.get("kind", "procrustes")),
            R_pull=None if r_pull is None else r_pull.to(device=target, dtype=torch.float32),
            metadata=dict(payload.get("metadata", {})),
        )


def fit_procrustes(
    Z_A: torch.Tensor | np.ndarray,
    Z_B: torch.Tensor | np.ndarray,
    device: torch.device | str | None = None,
    *,
    truncate_to_sample_rank: bool = False,
) -> ProcrustesMap:
    """Closed-form orthogonal/semi-orthogonal Procrustes map from Z_A [N, d_A] to Z_B [N, d_B].

    Centering, cross-covariance M = Z_B_c^T @ Z_A_c, and thin SVD are computed strictly in
    float64 (preventing ill-conditioning under 100-1000x LLM massive-activation spread),
    then R, mu_A, mu_B are stored in float32 on the target device.

    Computes:
      mu_A, mu_B
      M = Z_B_c^T @ Z_A_c = U S V^T (fp64 thin SVD)
      R = U @ V^T in R^{d_B x d_A} (or truncated to min(d_A, d_B, N-1) if truncate_to_sample_rank=True)
      s_pk   = ||Z_B_c||_F / ||Z_A_c||_F
      s_pull = ||Z_A_c||_F / ||Z_B_c @ R||_F
      s_push = ||Z_B_c||_F / ||Z_A_c @ R.T||_F
    """
    with torch.no_grad():
        za64, out_dev = _as_fp64_2d(Z_A, "Z_A", device=device)
        zb64, _ = _as_fp64_2d(Z_B, "Z_B", device=out_dev)
        if za64.shape[0] != zb64.shape[0]:
            raise ValueError(
                f"Z_A and Z_B must have equal row count N, got {za64.shape[0]} vs {zb64.shape[0]}"
            )

        n, d_a = int(za64.shape[0]), int(za64.shape[1])
        d_b = int(zb64.shape[1])

        mu_a64 = za64.mean(dim=0)
        mu_b64 = zb64.mean(dim=0)
        za_c64 = za64 - mu_a64
        zb_c64 = zb64 - mu_b64

        norm_a = float(torch.linalg.norm(za_c64).item())
        norm_b = float(torch.linalg.norm(zb_c64).item())
        if norm_a <= 1e-12 or norm_b <= 1e-12:
            raise ValueError(
                f"Degenerate centered activations in fit_procrustes: ||Z_A_c||_F={norm_a}, ||Z_B_c||_F={norm_b}"
            )

        d_min = min(d_a, d_b)
        eff_rank = min(d_a, d_b, n - 1)
        is_sample_rank_deficient = (n - 1) < d_min
        did_truncate = bool(truncate_to_sample_rank and is_sample_rank_deficient)

        if did_truncate and n < d_min:
            # Exact thin-QR compressed fp64 SVD (Golub & Van Loan): cross_cov = Q_B (R_B R_A^T) Q_A^T.
            # Mathematically exact with zero condition-number squaring, avoiding d_B x d_A cuSOLVER SVD.
            qa64, ra64 = torch.linalg.qr(za_c64.transpose(0, 1), mode="reduced")  # [d_A, n], [n, n]
            qb64, rb64 = torch.linalg.qr(zb_c64.transpose(0, 1), mode="reduced")  # [d_B, n], [n, n]
            core64 = rb64 @ ra64.transpose(0, 1)  # [n, n]
            um64, s64, vhm64 = torch.linalg.svd(core64, full_matrices=False)
            u64 = qb64 @ um64  # [d_B, n]
            vh64 = vhm64 @ qa64.transpose(0, 1)  # [n, d_A]
        else:
            cross_cov64 = zb_c64.transpose(0, 1) @ za_c64  # [d_B, d_A], fp64
            used_eigh = False
            if out_dev.type == "cuda" and d_min >= 512:
                # Exact fp64 symmetric eigh + QR polish (~12x faster than cuSOLVER gesvd on torch 2.15+cu132).
                if d_a <= d_b:
                    gram = cross_cov64.transpose(0, 1) @ cross_cov64
                    evals, evecs = torch.linalg.eigh(gram)
                    evals = evals.flip(0)
                    V64 = evecs.flip(1)
                    s_cand = evals.clamp_min(0.0).sqrt()
                    if s_cand.numel() > 0 and float(s_cand[-1].item()) > 1e-6 * float(s_cand[0].item()):
                        s64 = s_cand
                        u_raw = (cross_cov64 @ V64) / s64.clamp_min(1e-30)
                        u64, r_tri = torch.linalg.qr(u_raw, mode="reduced")
                        signs = torch.sign(torch.diag(r_tri))
                        signs[signs == 0] = 1.0
                        u64 = u64 * signs.unsqueeze(0)
                        vh64 = V64.transpose(0, 1)
                        used_eigh = True
                else:
                    gram = cross_cov64 @ cross_cov64.transpose(0, 1)
                    evals, evecs = torch.linalg.eigh(gram)
                    evals = evals.flip(0)
                    U64 = evecs.flip(1)
                    s_cand = evals.clamp_min(0.0).sqrt()
                    if s_cand.numel() > 0 and float(s_cand[-1].item()) > 1e-6 * float(s_cand[0].item()):
                        s64 = s_cand
                        vh_raw = (U64.transpose(0, 1) @ cross_cov64) / s64.clamp_min(1e-30).unsqueeze(1)
                        v_tmp, r_tri = torch.linalg.qr(vh_raw.transpose(0, 1), mode="reduced")
                        signs = torch.sign(torch.diag(r_tri))
                        signs[signs == 0] = 1.0
                        vh64 = (v_tmp * signs.unsqueeze(0)).transpose(0, 1)
                        u64 = U64
                        used_eigh = True
            if not used_eigh:
                u64, s64, vh64 = torch.linalg.svd(cross_cov64, full_matrices=False)

        # Note: No determinant reflection correction — Plato's Key permits reflections (O(d)).
        if did_truncate:
            R64 = u64[:, :eff_rank] @ vh64[:eff_rank, :]  # [d_B, d_A], partial isometry of rank eff_rank
            expected_trace = float(eff_rank)
        else:
            R64 = u64 @ vh64  # [d_B, d_A], full semi-orthogonal of rank d_min
            expected_trace = float(d_min)

        trace_rtr64 = float((R64 * R64).sum().item())
        if abs(trace_rtr64 - expected_trace) >= 1e-3:
            raise AssertionError(
                f"Semi-orthogonality trace invariant failed: tr(R^T R)={trace_rtr64:.6f} vs {expected_trace:.1f}"
            )

        s_pk = norm_b / norm_a
        pull_proj64 = zb_c64 @ R64
        push_proj64 = za_c64 @ R64.transpose(0, 1)
        pull_norm = float(torch.linalg.norm(pull_proj64).item())
        push_norm = float(torch.linalg.norm(push_proj64).item())
        if pull_norm <= 1e-12 or push_norm <= 1e-12:
            raise ValueError(
                f"Degenerate projected norm in fit_procrustes: pull={pull_norm}, push={push_norm}"
            )
        s_pull = norm_a / pull_norm
        s_push = norm_b / push_norm
        rho_push = push_norm / norm_a  # ||R Z_A_c||_F / ||Z_A_c||_F
        rho_pull = pull_norm / norm_b  # ||R^T Z_B_c||_F / ||Z_B_c||_F

        pred_pk64 = s_pk * push_proj64
        pred_push64 = s_push * push_proj64
        err_fwd = float(torch.linalg.norm(zb_c64 - pred_pk64).item())
        rel_err_pk = err_fwd / norm_b
        rel_err_push = float((torch.linalg.norm(zb_c64 - pred_push64) / norm_b).item())

        transpose_margin: float | None = None
        if d_a == d_b and not did_truncate:
            pred_pk_transposed64 = s_pk * (za_c64 @ R64)
            err_transposed = float(torch.linalg.norm(zb_c64 - pred_pk_transposed64).item())
            transpose_margin = err_transposed - err_fwd
            if err_fwd > err_transposed + 1e-6 * norm_b:
                raise AssertionError(
                    f"Procrustes transpose check failed: ||Z_B_c - s R Z_A_c||_F={err_fwd:.6f} "
                    f"> ||Z_B_c - s R^T Z_A_c||_F={err_transposed:.6f}"
                )

        cos_vals64 = F.cosine_similarity(pred_pk64, zb_c64, dim=-1)
        train_cos_mean = float(cos_vals64.mean().item())

        eps_fp64 = float(torch.finfo(torch.float64).eps)
        sv_tol = max(d_a, d_b) * eps_fp64 * float(s64[0].item()) if s64.numel() > 0 else 0.0
        numerical_rank = int((s64 > sv_tol).sum().item())

        semi_orth_err_fp64 = _semi_orth_error(R64) if not did_truncate else float("nan")
        R_fp32 = R64.to(device=out_dev, dtype=torch.float32).contiguous()
        mu_a_fp32 = mu_a64.to(device=out_dev, dtype=torch.float32).contiguous()
        mu_b_fp32 = mu_b64.to(device=out_dev, dtype=torch.float32).contiguous()
        semi_orth_err_fp32 = _semi_orth_error(R_fp32) if not did_truncate else float("nan")

        return ProcrustesMap(
            R=R_fp32,
            mu_A=mu_a_fp32,
            mu_B=mu_b_fp32,
            s_pk=float(s_pk),
            s_pull=float(s_pull),
            s_push=float(s_push),
            d_A=d_a,
            d_B=d_b,
            n_train=n,
            rank=eff_rank,
            kind="procrustes",
            metadata={
                "svd_dtype": "float64",
                "semi_orth_err": semi_orth_err_fp32,
                "semi_orth_err_fp64": semi_orth_err_fp64,
                "trace_RtR": trace_rtr64,
                "effective_rank": eff_rank,
                "numerical_rank": numerical_rank,
                "is_sample_rank_deficient": is_sample_rank_deficient,
                "truncated_to_sample_rank": did_truncate,
                "rho_push": float(rho_push),
                "rho_pull": float(rho_pull),
                "transpose_margin": transpose_margin,
                "train_rel_err_pk": rel_err_pk,
                "train_rel_err_push": rel_err_push,
                "train_cos_mean": train_cos_mean,
                "norm_A_c": norm_a,
                "norm_B_c": norm_b,
                "sv_top8": [float(v) for v in s64[:8].detach().cpu().tolist()],
            },
        )


def map_key(
    z_A: torch.Tensor,
    map_obj: ProcrustesMap,
    mode: Literal["pk", "push"] = "pk",
) -> torch.Tensor:
    """Forward map donor residual key z_A [..., d_A] -> recipient space [..., d_B] in fp32."""
    if z_A.shape[-1] != map_obj.d_A:
        raise ValueError(f"Expected z_A last dim {map_obj.d_A}, got {z_A.shape[-1]}")
    if mode == "pk":
        scale = map_obj.s_pk
    elif mode == "push":
        scale = map_obj.s_push
    else:
        raise ValueError(f"Unsupported map_key mode '{mode}'; expected 'pk' or 'push'")

    dev = z_A.device
    mu_a = map_obj.mu_A.to(device=dev, dtype=torch.float32)
    mu_b = map_obj.mu_B.to(device=dev, dtype=torch.float32)
    R = map_obj.R.to(device=dev, dtype=torch.float32)

    centered = z_A.to(dtype=torch.float32) - mu_a
    # F.linear(x, R) computes x @ R^T, matching R (z_A - mu_A) in column notation.
    return mu_b + scale * F.linear(centered, R)


def pull_resid(
    x_B: torch.Tensor,
    map_obj: ProcrustesMap,
    mode: Literal["pull", "pk_inv"] = "pull",
) -> torch.Tensor:
    """Reverse pullback of recipient residual state x_B [..., d_B] -> donor space [..., d_A] in fp32."""
    if x_B.shape[-1] != map_obj.d_B:
        raise ValueError(f"Expected x_B last dim {map_obj.d_B}, got {x_B.shape[-1]}")

    dev = x_B.device
    mu_a = map_obj.mu_A.to(device=dev, dtype=torch.float32)
    mu_b = map_obj.mu_B.to(device=dev, dtype=torch.float32)
    centered = x_B.to(dtype=torch.float32) - mu_b

    if mode == "pull":
        if map_obj.R_pull is not None:
            r_pull = map_obj.R_pull.to(device=dev, dtype=torch.float32)
            return mu_a + map_obj.s_pull * F.linear(centered, r_pull)
        R = map_obj.R.to(device=dev, dtype=torch.float32)
        return mu_a + map_obj.s_pull * (centered @ R)
    if mode == "pk_inv":
        if map_obj.R_pull is not None or map_obj.kind == "ridge":
            raise ValueError(
                "pull_resid(..., mode='pk_inv') is only defined for orthogonal/semi-orthogonal "
                "Procrustes maps, not ridge maps; use mode='pull' (which applies exact reverse R_pull)"
            )
        if map_obj.s_pk == 0.0:
            raise ValueError("Cannot invert s_pk == 0.0")
        R = map_obj.R.to(device=dev, dtype=torch.float32)
        return mu_a + (1.0 / map_obj.s_pk) * (centered @ R)
    raise ValueError(f"Unsupported pull_resid mode '{mode}'; expected 'pull' or 'pk_inv'")


def fit_shuffled_procrustes(
    Z_A: torch.Tensor | np.ndarray,
    Z_B: torch.Tensor | np.ndarray,
    seed: int | str = 0,
    device: torch.device | str | None = None,
) -> ProcrustesMap:
    """Control: Procrustes fit after randomly permuting (Z_A, Z_B) pairing."""
    with torch.no_grad():
        za64, out_dev = _as_fp64_2d(Z_A, "Z_A", device=device)
        zb64, _ = _as_fp64_2d(Z_B, "Z_B", device=out_dev)
        if za64.shape[0] != zb64.shape[0]:
            raise ValueError(
                f"Z_A and Z_B must have equal row count N, got {za64.shape[0]} vs {zb64.shape[0]}"
            )

        n = int(za64.shape[0])
        seed_int = sha256_seed("fit_shuffled_procrustes", seed, n)
        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed_int)
        perm = torch.randperm(n, generator=gen, dtype=torch.int64)
        if n >= 2 and bool(torch.equal(perm, torch.arange(n, dtype=torch.int64))):
            perm = torch.roll(perm, shifts=1)
        perm = perm.to(device=zb64.device)

        m = fit_procrustes(za64, zb64.index_select(0, perm), device=out_dev)
        m.kind = "shuffled_procrustes"
        m.metadata["seed"] = seed
        m.metadata["seed_int"] = seed_int
        return m


def make_random_orth_map(
    map_obj: ProcrustesMap,
    seed: int | str = 0,
    Z_A: torch.Tensor | np.ndarray | None = None,
    Z_B: torch.Tensor | np.ndarray | None = None,
) -> ProcrustesMap:
    """Control: exact Haar-random orthogonal/semi-orthogonal R in R^{d_B x d_A}.

    When Z_A and Z_B are provided (recommended whenever d_A != d_B), recomputes exact
    SPEC.md §1.1 spread-matched scales s_pull = ||Z_A_c||_F / ||Z_B_c @ R_rand||_F and
    s_push = ||Z_B_c||_F / ||Z_A_c @ R_rand.T||_F for R_rand in float64.
    When Z_A/Z_B are omitted, preserves map_obj's scales and logs isotropic expectation factors.
    """
    with torch.no_grad():
        d_b, d_a = int(map_obj.d_B), int(map_obj.d_A)
        d_max = max(d_a, d_b)
        d_min = min(d_a, d_b)

        seed_int = sha256_seed("make_random_orth_map", d_b, d_a, seed)
        # Deterministic CPU Mezzadri QR on Stiefel manifold in float64, then cast to fp32 on map_obj.device.
        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed_int)
        g64 = torch.randn((d_max, d_min), generator=gen, dtype=torch.float64)
        q64, r_qr64 = torch.linalg.qr(g64, mode="reduced")
        diag_sign = torch.sign(torch.diag(r_qr64))
        diag_sign = torch.where(diag_sign == 0.0, torch.ones_like(diag_sign), diag_sign)
        q64 = q64 * diag_sign.unsqueeze(0)  # [d_max, d_min], exact Haar on Stiefel(d_min, d_max)

        r_rand64 = q64 if d_b >= d_a else q64.transpose(0, 1).contiguous()
        trace_rtr = float((r_rand64 * r_rand64).sum().item())
        if abs(trace_rtr - float(d_min)) >= 1e-3:
            raise AssertionError(
                f"Random Haar semi-orth trace invariant failed: tr(R^T R)={trace_rtr:.6f} vs {d_min}"
            )

        s_pk = float(map_obj.s_pk)
        s_pull = float(map_obj.s_pull)
        s_push = float(map_obj.s_push)
        meta: dict[str, Any] = {
            "seed": seed,
            "seed_int": seed_int,
            "semi_orth_err_fp64": _semi_orth_error(r_rand64),
            "trace_RtR": trace_rtr,
            "source_kind": map_obj.kind,
        }

        if (Z_A is not None) != (Z_B is not None):
            raise ValueError("Pass both Z_A and Z_B (or neither) to make_random_orth_map")

        if Z_A is not None and Z_B is not None:
            za64, _ = _as_fp64_2d(Z_A, "Z_A", device="cpu")
            zb64, _ = _as_fp64_2d(Z_B, "Z_B", device="cpu")
            if za64.shape[0] != zb64.shape[0]:
                raise ValueError(f"Z_A and Z_B row counts differ: {za64.shape[0]} vs {zb64.shape[0]}")
            if za64.shape[1] != d_a or zb64.shape[1] != d_b:
                raise ValueError(
                    f"Z_A/Z_B dims ({za64.shape[1]}, {zb64.shape[1]}) != map dims ({d_a}, {d_b})"
                )
            mu_a64 = map_obj.mu_A.detach().cpu().to(torch.float64)
            mu_b64 = map_obj.mu_B.detach().cpu().to(torch.float64)
            za_c64 = za64 - mu_a64
            zb_c64 = zb64 - mu_b64
            norm_a = float(torch.linalg.norm(za_c64).item())
            norm_b = float(torch.linalg.norm(zb_c64).item())
            pull_norm = float(torch.linalg.norm(zb_c64 @ r_rand64).item())
            push_norm = float(torch.linalg.norm(za_c64 @ r_rand64.transpose(0, 1)).item())
            if pull_norm <= 1e-12 or push_norm <= 1e-12:
                raise ValueError(
                    f"Degenerate projected norm for random_orth: pull={pull_norm}, push={push_norm}"
                )
            s_pull = norm_a / pull_norm
            s_push = norm_b / push_norm
            meta["scales_recomputed_for_r_rand"] = True
            meta["rho_push"] = float(push_norm / norm_a)
            meta["rho_pull"] = float(pull_norm / norm_b)
        else:
            meta["scales_recomputed_for_r_rand"] = False
            if d_a != d_b:
                iso_factor = math.sqrt(float(d_max) / float(d_min))
                meta["isotropic_expected_s_pull"] = (
                    (1.0 / s_pk) * iso_factor if d_b > d_a else (1.0 / s_pk)
                )
                meta["isotropic_expected_s_push"] = (
                    s_pk * iso_factor if d_a > d_b else s_pk
                )
                meta["rectangular_scale_note"] = (
                    "Z_A/Z_B not supplied for d_A != d_B; kept map_obj s_pull/s_push. "
                    "Pass Z_A, Z_B to match exact empirical spread on R_rand."
                )

        r_rand = r_rand64.to(device=map_obj.device, dtype=torch.float32).contiguous()
        meta["semi_orth_err"] = _semi_orth_error(r_rand)

        return ProcrustesMap(
            R=r_rand,
            mu_A=map_obj.mu_A.clone(),
            mu_B=map_obj.mu_B.clone(),
            s_pk=s_pk,
            s_pull=s_pull,
            s_push=s_push,
            d_A=d_a,
            d_B=d_b,
            n_train=int(map_obj.n_train),
            rank=int(map_obj.rank),
            kind="random_orth",
            R_pull=None,
            metadata=meta,
        )


def fit_pca_procrustes(
    Z_A: torch.Tensor | np.ndarray,
    Z_B: torch.Tensor | np.ndarray,
    n_components: int = 256,
    device: torch.device | str | None = None,
) -> ProcrustesMap:
    """Procrustes fit restricted to top-k principal subspaces of Z_A and Z_B (fp64 SVD)."""
    if n_components < 1:
        raise ValueError(f"n_components must be >= 1, got {n_components}")
    with torch.no_grad():
        za64, out_dev = _as_fp64_2d(Z_A, "Z_A", device=device)
        zb64, _ = _as_fp64_2d(Z_B, "Z_B", device=out_dev)
        if za64.shape[0] != zb64.shape[0]:
            raise ValueError(
                f"Z_A and Z_B must have equal row count N, got {za64.shape[0]} vs {zb64.shape[0]}"
            )

        n, d_a = int(za64.shape[0]), int(za64.shape[1])
        d_b = int(zb64.shape[1])
        k = min(int(n_components), n - 1, d_a, d_b)
        if k < 1:
            raise ValueError(f"Effective PCA rank k={k} < 1 for shape ({n}, {d_a}) -> ({n}, {d_b})")

        mu_a64 = za64.mean(dim=0)
        mu_b64 = zb64.mean(dim=0)
        za_c64 = za64 - mu_a64
        zb_c64 = zb64 - mu_b64

        norm_a = float(torch.linalg.norm(za_c64).item())
        norm_b = float(torch.linalg.norm(zb_c64).item())
        if norm_a <= 1e-12 or norm_b <= 1e-12:
            raise ValueError("Degenerate centered activations in fit_pca_procrustes")

        _, sa64, vha64 = torch.linalg.svd(za_c64, full_matrices=False)
        _, sb64, vhb64 = torch.linalg.svd(zb_c64, full_matrices=False)
        p_a64 = vha64[:k, :].transpose(0, 1).contiguous()  # [d_A, k]
        p_b64 = vhb64[:k, :].transpose(0, 1).contiguous()  # [d_B, k]

        c_a64 = za_c64 @ p_a64  # [N, k]
        c_b64 = zb_c64 @ p_b64  # [N, k]

        u_k, s_k, vh_k = torch.linalg.svd(c_b64.transpose(0, 1) @ c_a64, full_matrices=False)
        r_k = u_k @ vh_k  # [k, k]
        R_pca64 = (p_b64 @ r_k) @ p_a64.transpose(0, 1)  # [d_B, d_A]

        s_pk = norm_b / norm_a
        pull_norm = float(torch.linalg.norm(zb_c64 @ R_pca64).item())
        push_norm = float(torch.linalg.norm(za_c64 @ R_pca64.transpose(0, 1)).item())
        if pull_norm <= 1e-12 or push_norm <= 1e-12:
            raise ValueError("Degenerate projected norm in fit_pca_procrustes")
        s_pull = norm_a / pull_norm
        s_push = norm_b / push_norm

        var_exp_a = float(((sa64[:k] ** 2).sum() / (sa64 ** 2).sum().clamp_min(1e-30)).item())
        var_exp_b = float(((sb64[:k] ** 2).sum() / (sb64 ** 2).sum().clamp_min(1e-30)).item())

        return ProcrustesMap(
            R=R_pca64.to(device=out_dev, dtype=torch.float32).contiguous(),
            mu_A=mu_a64.to(device=out_dev, dtype=torch.float32).contiguous(),
            mu_B=mu_b64.to(device=out_dev, dtype=torch.float32).contiguous(),
            s_pk=float(s_pk),
            s_pull=float(s_pull),
            s_push=float(s_push),
            d_A=d_a,
            d_B=d_b,
            n_train=n,
            rank=k,
            kind="pca_procrustes",
            metadata={
                "svd_dtype": "float64",
                "n_components_requested": int(n_components),
                "n_components_used": k,
                "var_explained_A": var_exp_a,
                "var_explained_B": var_exp_b,
                "s_pk_pc": float((torch.linalg.norm(c_b64) / torch.linalg.norm(c_a64).clamp_min(1e-30)).item()),
                "sv_top8": [float(v) for v in s_k[:8].detach().cpu().tolist()],
            },
        )


def fit_ridge_map(
    Z_A: torch.Tensor | np.ndarray,
    Z_B: torch.Tensor | np.ndarray,
    lam: float = 1.0,
    device: torch.device | str | None = None,
) -> ProcrustesMap:
    """Closed-form fp64-SVD L2-regularized linear ridge map (both forward A->B and reverse B->A)."""
    if not math.isfinite(lam) or lam < 0.0:
        raise ValueError(f"lam must be finite and >= 0, got {lam}")
    with torch.no_grad():
        za64, out_dev = _as_fp64_2d(Z_A, "Z_A", device=device)
        zb64, _ = _as_fp64_2d(Z_B, "Z_B", device=out_dev)
        if za64.shape[0] != zb64.shape[0]:
            raise ValueError(
                f"Z_A and Z_B must have equal row count N, got {za64.shape[0]} vs {zb64.shape[0]}"
            )

        n, d_a = int(za64.shape[0]), int(za64.shape[1])
        d_b = int(zb64.shape[1])

        mu_a64 = za64.mean(dim=0)
        mu_b64 = zb64.mean(dim=0)
        za_c64 = za64 - mu_a64
        zb_c64 = zb64 - mu_b64

        norm_a = float(torch.linalg.norm(za_c64).item())
        norm_b = float(torch.linalg.norm(zb_c64).item())
        if norm_a <= 1e-12 or norm_b <= 1e-12:
            raise ValueError("Degenerate centered activations in fit_ridge_map")

        u_a, s_a, vh_a = torch.linalg.svd(za_c64, full_matrices=False)
        denom_a = (s_a * s_a) + float(lam)
        filt_a = torch.where(denom_a > 0.0, s_a / denom_a.clamp_min(1e-30), torch.zeros_like(s_a))
        w_fwd64 = ((u_a.transpose(0, 1) @ zb_c64).transpose(0, 1) * filt_a.unsqueeze(0)) @ vh_a  # [d_B, d_A]

        u_b, s_b, vh_b = torch.linalg.svd(zb_c64, full_matrices=False)
        denom_b = (s_b * s_b) + float(lam)
        filt_b = torch.where(denom_b > 0.0, s_b / denom_b.clamp_min(1e-30), torch.zeros_like(s_b))
        w_pull64 = ((u_b.transpose(0, 1) @ za_c64).transpose(0, 1) * filt_b.unsqueeze(0)) @ vh_b  # [d_A, d_B]

        pred_b64 = za_c64 @ w_fwd64.transpose(0, 1)
        rel_err = float((torch.linalg.norm(pred_b64 - zb_c64) / norm_b).item())

        return ProcrustesMap(
            R=w_fwd64.to(device=out_dev, dtype=torch.float32).contiguous(),
            mu_A=mu_a64.to(device=out_dev, dtype=torch.float32).contiguous(),
            mu_B=mu_b64.to(device=out_dev, dtype=torch.float32).contiguous(),
            s_pk=1.0,
            s_pull=1.0,
            s_push=1.0,
            d_A=d_a,
            d_B=d_b,
            n_train=n,
            rank=min(d_a, d_b, n - 1),
            kind="ridge",
            R_pull=w_pull64.to(device=out_dev, dtype=torch.float32).contiguous(),
            metadata={
                "svd_dtype": "float64",
                "ridge_lam": float(lam),
                "train_rel_err": rel_err,
                "norm_A_c": norm_a,
                "norm_B_c": norm_b,
            },
        )


def compute_out_of_span_energy(
    Z_test: torch.Tensor | np.ndarray,
    Z_train: torch.Tensor | np.ndarray,
    mu_train: torch.Tensor | None = None,
    rtol: float = 1e-5,
    device: torch.device | str | None = None,
) -> dict[str, float | int]:
    """Compute fraction of centered test-key energy lying orthogonal to the training span in fp64."""
    with torch.no_grad():
        z_tr64, out_dev = _as_fp64_2d(Z_train, "Z_train", device=device)
        z_te64, _ = _as_fp64_2d(Z_test, "Z_test", device=out_dev)
        if z_tr64.shape[1] != z_te64.shape[1]:
            raise ValueError(
                f"Feature dim mismatch between Z_train ({z_tr64.shape[1]}) and Z_test ({z_te64.shape[1]})"
            )

        mu64 = (
            z_tr64.mean(dim=0)
            if mu_train is None
            else mu_train.to(device=z_tr64.device, dtype=torch.float64)
        )
        z_tr_c = z_tr64 - mu64
        z_te_c = z_te64 - mu64

        _, s, vh = torch.linalg.svd(z_tr_c, full_matrices=False)
        tol = float(rtol) * float(s[0].item()) if s.numel() > 0 else 0.0
        rank = int((s > tol).sum().item())
        basis = vh[:rank, :]  # [rank, d], orthonormal rows

        proj = (z_te_c @ basis.transpose(0, 1)) @ basis
        resid = z_te_c - proj
        total_energy = float((z_te_c * z_te_c).sum().item())
        out_energy = float((resid * resid).sum().item())
        out_frac = out_energy / max(total_energy, 1e-30)

        per_row_total = (z_te_c * z_te_c).sum(dim=-1).clamp_min(1e-30)
        per_row_out = (resid * resid).sum(dim=-1) / per_row_total
        return {
            "out_of_span_energy_frac": float(out_frac),
            "mean_row_out_of_span_frac": float(per_row_out.mean().item()),
            "max_row_out_of_span_frac": float(per_row_out.max().item()),
            "train_span_rank": rank,
            "ambient_dim": int(z_tr64.shape[1]),
        }


def multi_layer_gauge_drift(
    map1: ProcrustesMap,
    map2: ProcrustesMap,
) -> dict[str, float]:
    """Measure inter-layer gauge drift between two Procrustes maps (map1 -> map2).

    Returns:
      - s_ratio: map1.s_pk / map2.s_pk
      - s_pull_push_product: map2.s_pull * map1.s_push (cascade transition scalar)
      - orth_drift: ||R2^T R1 - I_{d_A}||_F / sqrt(min(d_A, d_B)) when d_B >= d_A,
                    else ||R2 R1^T - I_{d_B}||_F / sqrt(min(d_A, d_B))
      - r2t_r1_eye_drift: literal ||R2^T R1 - I_{d_A}||_F / sqrt(min(d_A, d_B))
      - frobenius_drift: ||R1 - R2||_F / sqrt(min(d_A, d_B))
      - mean_cos_transition: tr(R2^T R1) / min(d_A, d_B)
    """
    if map1.d_A != map2.d_A or map1.d_B != map2.d_B:
        raise ValueError(
            f"Incompatible map shapes for gauge drift: ({map1.d_B}, {map1.d_A}) vs ({map2.d_B}, {map2.d_A})"
        )
    if map2.s_pk == 0.0:
        raise ValueError("map2.s_pk must be non-zero")

    with torch.no_grad():
        r1 = map1.R.to(dtype=torch.float32)
        r2 = map2.R.to(device=r1.device, dtype=torch.float32)
        d_a, d_b = int(map1.d_A), int(map1.d_B)
        d_min = min(d_a, d_b)
        denom = math.sqrt(float(d_min))

        r2t_r1 = r2.transpose(0, 1) @ r1  # [d_A, d_A]
        eye_a = torch.eye(d_a, device=r1.device, dtype=torch.float32)
        r2t_r1_eye_drift = float((torch.linalg.norm(r2t_r1 - eye_a) / denom).item())

        if d_b >= d_a:
            orth_drift = r2t_r1_eye_drift
        else:
            r2_r1t = r2 @ r1.transpose(0, 1)  # [d_B, d_B]
            eye_b = torch.eye(d_b, device=r1.device, dtype=torch.float32)
            orth_drift = float((torch.linalg.norm(r2_r1t - eye_b) / denom).item())

        frob_drift = float((torch.linalg.norm(r1 - r2) / denom).item())
        mean_cos = float((torch.trace(r2t_r1) / float(d_min)).item())

        return {
            "s_ratio": float(map1.s_pk / map2.s_pk),
            "s_pull_push_product": float(map2.s_pull * map1.s_push),
            "orth_drift": orth_drift,
            "r2t_r1_eye_drift": r2t_r1_eye_drift,
            "frobenius_drift": frob_drift,
            "mean_cos_transition": mean_cos,
        }

