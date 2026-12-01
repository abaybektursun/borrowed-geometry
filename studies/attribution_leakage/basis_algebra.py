"""Exact fp32/fp64 basis algebra, rank-1 Woodbury LinearizedPostFFNBasis, and U1BasisContext.

Key features:
  1. `LinearizedPostFFNBasis`:
     Exact `fp64` rank-1 Woodbury Gram construction for `V_i = J_RMS(m_i) @ W_down_unit`:
       - Precomputes `G_0 = W_down_unit @ W_down_unit^T` (`[d, d]`) ONCE in `fp64` (chunked over `D`).
       - Per item `i`, constructs `G_i = V_i @ V_i^T` in `O(d^2)` in `fp64` with ZERO `[d, D]`
         materialization (saving `1.88 GB` per item at `D = 131k`), solves `(G_i + lam I) u_i = dx_i`
         in `fp64`, and computes `c_i = V_i^T u_i` via exact RMSNorm VJP + matvec.
  2. `U1BasisContext`:
     Unified basis container supporting GPU-resident AND CPU-staged chunked decoding/projection
     for large-width SAEs/transcoders, `Q_{2Pi}` (`O(D)`), `Q_resid` (`O(d)`), nonlinear
     `post_ffn_lift_fn`, and `LinearizedPostFFNBasis`.
  3. Re-exports / clean chunked implementations of `solve_min_norm_dict_coords`,
     `materialize_orthogonal_matrix`, `sample_matched_pure_noise_delta_c`,
     `rmsnorm_jvp_fp32`, and `rmsnorm_vjp_fp32`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import torch

from studies.keygraft.lib.hooks import (
    FastOrthogonalTransform,
    match_write_energy_to_target_norm,
)
from studies.wave3_frontier.run_plato_basis_v2 import (
    materialize_orthogonal_matrix,
    rmsnorm_jvp_fp32,
    rmsnorm_vjp_fp32,
    sample_matched_pure_noise_delta_c,
)


def _rmsnorm_vjp_fp64(
    m: torch.Tensor,  # [..., d] fp64
    gamma: torch.Tensor,  # [d] fp64
    eps: float,
    cotangent: torch.Tensor,  # [..., d] fp64
) -> torch.Tensor:
    """Exact fp64 reverse VJP `J_RMSNorm(m)^T @ cotangent`."""
    d = float(m.shape[-1])
    r2 = m.pow(2).mean(dim=-1, keepdim=True) + float(eps)
    inv_r = torch.rsqrt(r2)
    gu = gamma * cotangent
    proj_coeff = (m * gu).sum(dim=-1, keepdim=True) / (d * r2)
    return inv_r * (gu - proj_coeff * m)


def _resolve_fp64_device(device: torch.device) -> torch.device:
    """MPS lacks float64 support; route fp64 linear algebra to CPU when device is MPS."""
    return torch.device("cpu") if device.type == "mps" else device


@torch.no_grad()
def _compute_gram_fp64_chunked(
    W: torch.Tensor,  # [d, D]
    solve_dev: torch.device,
    *,
    dict_chunk_size: int = 16384,
) -> torch.Tensor:
    """Compute exact `W @ W^T` `[d, d]` in fp64 without allocating a full `[d, D]` fp64 copy."""
    d, D = int(W.shape[0]), int(W.shape[1])
    gram = torch.zeros((d, d), device=solve_dev, dtype=torch.float64)
    cs = max(1, int(dict_chunk_size))
    for j0 in range(0, D, cs):
        j1 = min(D, j0 + cs)
        wb = W[:, j0:j1].detach().to(device=solve_dev, dtype=torch.float64)
        gram.addmm_(wb, wb.transpose(0, 1))
    return gram


@torch.no_grad()
def _matmul_g_by_W_chunked(
    G: torch.Tensor,  # [..., d] fp32 on compute_dev
    W: torch.Tensor,  # [d, D] fp32 on W.device (may be CPU-staged)
    *,
    dict_chunk_size: int = 32768,
) -> torch.Tensor:
    """Compute `G @ W` `[..., D]` in fp32, streaming columns if `W` is CPU-staged."""
    dev = G.device
    if W.device == dev:
        return torch.matmul(G.float(), W.float())
    D = int(W.shape[1])
    out = torch.empty((*G.shape[:-1], D), device=dev, dtype=torch.float32)
    cs = max(1, int(dict_chunk_size))
    g_f = G.float()
    for j0 in range(0, D, cs):
        j1 = min(D, j0 + cs)
        wb = W[:, j0:j1].to(device=dev, dtype=torch.float32)
        out[..., j0:j1] = torch.matmul(g_f, wb)
    return out


@torch.no_grad()
def _matmul_c_by_WT_chunked(
    C: torch.Tensor,  # [..., D] fp32 on compute_dev
    W: torch.Tensor,  # [d, D] fp32 on W.device (may be CPU-staged)
    *,
    dict_chunk_size: int = 32768,
) -> torch.Tensor:
    """Compute `C @ W^T` `[..., d]` in fp32, streaming columns if `W` is CPU-staged."""
    dev = C.device
    if W.device == dev:
        return torch.matmul(C.float(), W.float().transpose(0, 1))
    d, D = int(W.shape[0]), int(W.shape[1])
    out = torch.zeros((*C.shape[:-1], d), device=dev, dtype=torch.float32)
    cs = max(1, int(dict_chunk_size))
    c_f = C.float()
    for j0 in range(0, D, cs):
        j1 = min(D, j0 + cs)
        wb = W[:, j0:j1].to(device=dev, dtype=torch.float32)
        out = out + torch.matmul(c_f[..., j0:j1], wb.transpose(0, 1))
    return out


@torch.no_grad()
def solve_min_norm_dict_coords(
    W_unit: torch.Tensor,  # [d, D]
    dx_target: torch.Tensor,  # [N, d]
    *,
    is_orthonormal: bool = False,
    ridge_rel: float = 1e-8,
    dict_chunk_size: int = 16384,
) -> torch.Tensor:
    """Compute exact minimum-L2-norm coordinates `dc = W_unit^+ @ dx_target` in fp64 (zero ker(W) leakage).

    Uses chunked fp64 Gram accumulation (`G = sum_b W_b W_b^T`) so even `D = 131k` uses <300 MB.
    """
    if W_unit.ndim != 2:
        raise ValueError(f"Expected 2D W_unit [d, D], got {tuple(W_unit.shape)}")
    d_m, D = int(W_unit.shape[0]), int(W_unit.shape[1])
    dx = dx_target.detach().float()
    if dx.ndim != 2 or dx.shape[1] != d_m:
        raise ValueError(f"Expected dx_target [N, {d_m}], got {tuple(dx.shape)}")
    out_dev = W_unit.device

    if is_orthonormal:
        return _matmul_g_by_W_chunked(
            dx.to(device=out_dev), W_unit, dict_chunk_size=dict_chunk_size
        )

    solve_dev = _resolve_fp64_device(out_dev)
    gram = _compute_gram_fp64_chunked(W_unit, solve_dev, dict_chunk_size=dict_chunk_size)
    ridge = float(ridge_rel) * float(torch.diag(gram).mean().clamp_min(1e-12).item())
    eye = torch.eye(d_m, device=solve_dev, dtype=torch.float64)
    rhs = dx.to(device=solve_dev, dtype=torch.float64).transpose(0, 1)  # [d, N]
    z = torch.linalg.solve(gram + ridge * eye, rhs)  # [d, N] fp64

    # Compute dc = z^T @ W_unit chunked in fp64 -> cast to fp32
    n_items = int(dx.shape[0])
    dc = torch.empty((n_items, D), device=out_dev, dtype=torch.float32)
    z_t = z.transpose(0, 1)  # [N, d] fp64
    cs = max(1, int(dict_chunk_size))
    for j0 in range(0, D, cs):
        j1 = min(D, j0 + cs)
        wb = W_unit[:, j0:j1].detach().to(device=solve_dev, dtype=torch.float64)
        dc[:, j0:j1] = (z_t @ wb).to(device=out_dev, dtype=torch.float32)
    return dc


class LinearizedPostFFNBasis:
    """Memory-efficient exact per-item local Jacobian basis `V_i = J_RMS(m_i) @ W_down_unit`.

    Exact fp64 rank-1 Woodbury Gram construction:
      Since `J_RMS(m_i) = (1 / r_i) * diag(gamma) * (I - c_i * m_i m_i^T)` where
      `r_i^2 = mean(m_i^2) + eps` and `c_i = 1 / (d * r_i^2)`:
        `V_i V_i^T = (1 / r_i^2) * diag(gamma) * P_i G_0 P_i * diag(gamma)`,
      where `G_0 = W_down_unit @ W_down_unit^T` (`[d, d]`) is precomputed ONCE in `fp64`!
      `solve_min_norm_coords` forms `G_i` per item in `O(d^2)` in `fp64` with ZERO `[d, D]`
      materialization, solves `(G_i + ridge * I) u_i = target_dy_i`, and computes
      `c_i = V_i^T u_i = W_down_unit^T (J_RMS(m_i)^T u_i)` via exact RMSNorm VJP + matvec.

    Optionally supports `normalize_columns=True` (`V_hat_i = V_i @ diag(1 / nu_i)`) via
    chunked fp64 Gram accumulation (also zero full `[d, D]` materialization).
    """

    def __init__(
        self,
        W_down_unit: torch.Tensor,  # [d, D]
        m_pert_raw: torch.Tensor,  # [N, d]
        gamma_post: torch.Tensor,  # [d]
        eps_post: float,
        *,
        ridge_rel: float = 1e-6,
        normalize_columns: bool = False,
        device: torch.device | str | None = None,
        dict_chunk_size: int = 16384,
    ) -> None:
        if W_down_unit.ndim != 2:
            raise ValueError(f"Expected 2D W_down_unit [d, D], got {tuple(W_down_unit.shape)}")
        dev = torch.device(device) if device is not None else W_down_unit.device
        self.device = dev
        self.dict_chunk_size = max(1, int(dict_chunk_size))
        self.normalize_columns = bool(normalize_columns)
        self.ridge_rel = float(ridge_rel)

        # Keep W_down on its storage device if caller explicitly staged it on CPU while device is GPU
        self.W_down = (
            W_down_unit.detach().to(device=dev, dtype=torch.float32)
            if device is not None
            else W_down_unit.detach().float()
        )
        self.m_pert_raw = m_pert_raw.detach().to(device=dev, dtype=torch.float32)  # [N, d]
        self.gamma = gamma_post.detach().to(device=dev, dtype=torch.float32)  # [d]
        self.eps = float(eps_post)
        self.d_model = int(self.W_down.shape[0])
        self.d_basis = int(self.W_down.shape[1])
        self.n_items = int(self.m_pert_raw.shape[0])

        if self.m_pert_raw.shape[1] != self.d_model or self.gamma.shape != (self.d_model,):
            raise ValueError(
                f"Dimension mismatch: W_down={tuple(self.W_down.shape)}, "
                f"m_pert_raw={tuple(self.m_pert_raw.shape)}, gamma={tuple(self.gamma.shape)}"
            )

        # Precompute shared G_0 = W_down @ W_down^T ONCE in fp64 (chunked over D)
        self._solve_dev = _resolve_fp64_device(dev)
        self._G0_fp64: torch.Tensor = _compute_gram_fp64_chunked(
            self.W_down, self._solve_dev, dict_chunk_size=self.dict_chunk_size
        )

        # Optional per-item column norms nu[i, j] = ||J_i W_down[:, j]||_2 (computed only if requested)
        self.nu: torch.Tensor | None = None
        if self.normalize_columns:
            self.nu = self._compute_column_norms()

    @torch.no_grad()
    def _compute_column_norms(self) -> torch.Tensor:
        """Compute exact per-item column norms `nu[i, j] = ||J_RMS(m_i) w_j||_2` chunked over D."""
        d_f = float(self.d_model)
        r2 = self.m_pert_raw.pow(2).mean(dim=-1, keepdim=True) + self.eps  # [N, 1]
        inv_r = torch.rsqrt(r2)  # [N, 1]
        p = (self.gamma.unsqueeze(0) * self.m_pert_raw) / (d_f * r2)  # [N, d]
        alpha = p.pow(2).sum(dim=-1, keepdim=True)  # [N, 1]

        nu = torch.empty((self.n_items, self.d_basis), device=self.device, dtype=torch.float32)
        cs = self.dict_chunk_size
        for j0 in range(0, self.d_basis, cs):
            j1 = min(self.d_basis, j0 + cs)
            wb = self.W_down[:, j0:j1].to(device=self.device, dtype=torch.float32)  # [d, B_D]
            ab = self.gamma.unsqueeze(1) * wb
            a_sq = ab.pow(2).sum(dim=0)  # [B_D]
            qb = self.m_pert_raw @ wb  # [N, B_D]
            bb = p @ ab  # [N, B_D]
            nu_sq = (a_sq.unsqueeze(0) - 2.0 * bb * qb + alpha * qb.pow(2)).clamp_min(1e-24) * inv_r.pow(2)
            nu[:, j0:j1] = torch.sqrt(nu_sq).clamp_min(1e-12)
        return nu

    def _select_m_and_nu(
        self, item_indices: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if item_indices is None:
            return self.m_pert_raw, self.nu
        idx = item_indices.to(device=self.device, dtype=torch.long)
        m_sub = self.m_pert_raw.index_select(0, idx)
        nu_sub = self.nu.index_select(0, idx) if self.nu is not None else None
        return m_sub, nu_sub

    @torch.no_grad()
    def decode_coords(
        self,
        c: torch.Tensor,
        item_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute `dy_i = V_i @ c_i = J_RMS(m_i) @ (W_down @ c_scaled_i)` in fp32."""
        c_f = c.to(device=self.device, dtype=torch.float32)
        m_sub, nu_sub = self._select_m_and_nu(item_indices)
        c_scaled = (c_f / nu_sub) if nu_sub is not None else c_f
        dm = _matmul_c_by_WT_chunked(c_scaled, self.W_down, dict_chunk_size=self.dict_chunk_size)
        return rmsnorm_jvp_fp32(m_sub, self.gamma, self.eps, dm)

    @torch.no_grad()
    def project_grad(
        self,
        grad_out: torch.Tensor,
        item_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute `u[i, j] = grad_out[i] . V_i[:, j]` in fp32."""
        g_f = grad_out.to(device=self.device, dtype=torch.float32)
        m_sub, nu_sub = self._select_m_and_nu(item_indices)
        g_raw = rmsnorm_vjp_fp32(m_sub, self.gamma, self.eps, g_f)  # [B, d]
        proj = _matmul_g_by_W_chunked(g_raw, self.W_down, dict_chunk_size=self.dict_chunk_size)
        return (proj / nu_sub) if nu_sub is not None else proj

    @torch.no_grad()
    def project_jacobian(
        self,
        J_out: torch.Tensor,
        item_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute `M[i, m, j] = J_out[i, m] . V_i[:, j]` of shape `[B, M, D]` in fp32."""
        j_f = J_out.to(device=self.device, dtype=torch.float32)  # [B, M, d]
        m_sub, nu_sub = self._select_m_and_nu(item_indices)
        m_exp = m_sub.unsqueeze(1).expand_as(j_f)
        j_raw = rmsnorm_vjp_fp32(m_exp, self.gamma, self.eps, j_f)  # [B, M, d]
        proj = _matmul_g_by_W_chunked(j_raw, self.W_down, dict_chunk_size=self.dict_chunk_size)
        return (proj / nu_sub.unsqueeze(1)) if nu_sub is not None else proj

    @torch.no_grad()
    def compute_item_gram_fp64(self, item_idx: int) -> torch.Tensor:
        """Form exact `G_i = V_i @ V_i^T` `[d, d]` in fp64 in O(d^2) without `[d, D]` materialization."""
        if self.normalize_columns:
            assert self.nu is not None
            return self._compute_normalized_item_gram_fp64(item_idx)

        d_f = float(self.d_model)
        m_i = self.m_pert_raw[item_idx].to(device=self._solve_dev, dtype=torch.float64)  # [d]
        g_64 = self.gamma.to(device=self._solve_dev, dtype=torch.float64)  # [d]
        r2 = float(m_i.pow(2).mean().item()) + self.eps
        c_i = 1.0 / (d_f * r2)

        # P_i G_0 P_i = G_0 - c_i (v m^T + m v^T) + c_i^2 (m^T v) m m^T, where v = G_0 m
        v = self._G0_fp64 @ m_i  # [d]
        alpha = float(torch.dot(m_i, v).item())
        p_g0_p = (
            self._G0_fp64
            - c_i * (v.unsqueeze(1) * m_i.unsqueeze(0) + m_i.unsqueeze(1) * v.unsqueeze(0))
            + (c_i * c_i * alpha) * (m_i.unsqueeze(1) * m_i.unsqueeze(0))
        )
        return (g_64.unsqueeze(1) * p_g0_p * g_64.unsqueeze(0)) / r2

    @torch.no_grad()
    def _compute_normalized_item_gram_fp64(self, item_idx: int) -> torch.Tensor:
        """Chunked fp64 Gram `V_hat_i @ V_hat_i^T` when `normalize_columns=True` (zero `[d, D]` alloc)."""
        assert self.nu is not None
        d_m = self.d_model
        d_f = float(d_m)
        m_i = self.m_pert_raw[item_idx].to(device=self._solve_dev, dtype=torch.float64)
        g_64 = self.gamma.to(device=self._solve_dev, dtype=torch.float64)
        nu_i = self.nu[item_idx].to(device=self._solve_dev, dtype=torch.float64)
        r2 = float(m_i.pow(2).mean().item()) + self.eps
        inv_r = 1.0 / (r2 ** 0.5)
        c_i = 1.0 / (d_f * r2)
        p_i = (g_64 * m_i) * c_i  # [d]

        gram = torch.zeros((d_m, d_m), device=self._solve_dev, dtype=torch.float64)
        cs = min(4096, self.dict_chunk_size)
        for j0 in range(0, self.d_basis, cs):
            j1 = min(self.d_basis, j0 + cs)
            wb = self.W_down[:, j0:j1].detach().to(device=self._solve_dev, dtype=torch.float64)
            ab = g_64.unsqueeze(1) * wb
            qb = m_i @ wb  # [B_D]
            vb = (ab - p_i.unsqueeze(1) * qb.unsqueeze(0)) * (inv_r / nu_i[j0:j1].unsqueeze(0))
            gram.addmm_(vb, vb.transpose(0, 1))
        return gram

    @torch.no_grad()
    def solve_min_norm_coords(
        self,
        target_dy: torch.Tensor,  # [N, d]
        *,
        ridge_rel: float | None = None,
    ) -> torch.Tensor:
        """Solve exact minimum-L2-norm `c_i = V_i^+ @ target_dy[i]` in fp64 (O(d^2) per item!)."""
        dy_64 = target_dy.detach().to(device=self._solve_dev, dtype=torch.float64)
        if dy_64.ndim != 2 or dy_64.shape != (self.n_items, self.d_model):
            raise ValueError(
                f"Expected target_dy shape {(self.n_items, self.d_model)}, got {tuple(dy_64.shape)}"
            )

        r_rel = self.ridge_rel if ridge_rel is None else float(ridge_rel)
        eye_d = torch.eye(self.d_model, device=self._solve_dev, dtype=torch.float64)
        m_64 = self.m_pert_raw.to(device=self._solve_dev, dtype=torch.float64)
        g_64 = self.gamma.to(device=self._solve_dev, dtype=torch.float64)

        g_raw_all = torch.empty((self.n_items, self.d_model), device=self._solve_dev, dtype=torch.float64)
        for i in range(self.n_items):
            gram_i = self.compute_item_gram_fp64(i)
            ridge = r_rel * float(torch.diag(gram_i).mean().clamp_min(1e-12).item())
            u_i = torch.linalg.solve(gram_i + ridge * eye_d, dy_64[i].unsqueeze(-1)).squeeze(-1)  # [d]
            g_raw_all[i] = _rmsnorm_vjp_fp64(m_64[i], g_64, self.eps, u_i)

        # Compute c = g_raw_all @ W_down chunked in fp64 -> cast to fp32 on self.device
        out = torch.empty((self.n_items, self.d_basis), device=self.device, dtype=torch.float32)
        cs = self.dict_chunk_size
        for j0 in range(0, self.d_basis, cs):
            j1 = min(self.d_basis, j0 + cs)
            wb = self.W_down[:, j0:j1].detach().to(device=self._solve_dev, dtype=torch.float64)
            c_blk = (g_raw_all @ wb).to(device=self.device, dtype=torch.float32)
            if self.normalize_columns and self.nu is not None:
                c_blk = c_blk / self.nu[:, j0:j1]
            out[:, j0:j1] = c_blk
        return out


@torch.no_grad()
def _select_topk_indices_and_vals(
    scores: torch.Tensor,  # [B, D]
    values: torch.Tensor,  # [B, D]
    k: int,
    *,
    per_item_k_cap: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return `(idx [B, k_eff], sel_vals [B, k_eff], eff_nnz [B])`."""
    d_b = int(scores.shape[1])
    k_eff = max(1, min(int(k), d_b))
    _, idx = torch.topk(
        scores,
        k=k_eff,
        dim=-1,
        largest=True,
        sorted=(per_item_k_cap is not None),
    )
    sel_vals = values.gather(-1, idx)
    if per_item_k_cap is not None:
        cap = per_item_k_cap.to(device=scores.device, dtype=torch.long).unsqueeze(-1)
        ranks = torch.arange(k_eff, device=scores.device, dtype=torch.long).unsqueeze(0)
        sel_vals = torch.where(ranks < cap, sel_vals, torch.zeros_like(sel_vals))
    eff_nnz = (sel_vals.abs() > 1e-12).float().sum(dim=-1)
    return idx, sel_vals, eff_nnz


@dataclass
class U1BasisContext:
    """Unified basis context supporting GPU-resident and CPU-staged chunked decoding for U1.

    Fields:
      - `name`: human-readable basis identifier (e.g. `"llama_sae_8x"`, `"mlp_neurons"`).
      - `W_unit`: `[d, D]` fp32 unit-column dictionary (may live on GPU OR CPU for large `D`;
        may be `None` when `lin_post_basis` is provided).
      - `delta_c`: `[N, D]` fp32 native coordinate deltas.
      - `delta_c_qresid`: `[N, D]` fp32 min-norm coordinate deltas in `Q_resid @ W_unit`.
      - `Q_2pi_transform`: exact `O(D)` `FastOrthogonalTransform`.
      - `Q_resid_mat`: `[d, d]` fp32 exact orthogonal matrix in `O(d)`.
      - `post_ffn_lift_fn`: optional nonlinear lift `dm_raw -> PostFFN(m_pert + dm_raw) - PostFFN(m_pert)`.
      - `lin_post_basis`: optional `LinearizedPostFFNBasis` for linearized post-FFN evaluation.
    """

    name: str
    W_unit: torch.Tensor | None
    delta_c: torch.Tensor
    delta_c_qresid: torch.Tensor
    Q_2pi_transform: FastOrthogonalTransform
    Q_resid_mat: torch.Tensor
    post_ffn_lift_fn: Callable[[torch.Tensor], torch.Tensor] | None = None
    lin_post_basis: LinearizedPostFFNBasis | None = None
    chunk_size: int = 16
    dict_chunk_size: int = 32768
    compute_device: torch.device | str | None = None

    def __post_init__(self) -> None:
        if self.W_unit is None and self.lin_post_basis is None:
            raise ValueError("U1BasisContext requires at least one of W_unit or lin_post_basis")
        if self.W_unit is not None and self.W_unit.ndim != 2:
            raise ValueError(f"Expected 2D W_unit [d, D], got {tuple(self.W_unit.shape)}")
        if self.delta_c.ndim != 2 or self.delta_c_qresid.ndim != 2:
            raise ValueError(
                f"Expected 2D delta_c and delta_c_qresid, got {tuple(self.delta_c.shape)} and "
                f"{tuple(self.delta_c_qresid.shape)}"
            )
        if self.delta_c.shape != self.delta_c_qresid.shape:
            raise ValueError(
                f"delta_c shape {tuple(self.delta_c.shape)} != delta_c_qresid shape {tuple(self.delta_c_qresid.shape)}"
            )
        if self.Q_resid_mat.shape != (self.d_model, self.d_model):
            raise ValueError(
                f"Q_resid_mat shape {tuple(self.Q_resid_mat.shape)} != ({self.d_model}, {self.d_model})"
            )
        if self.Q_2pi_transform.d != self.d_basis:
            raise ValueError(
                f"Q_2pi_transform.d={self.Q_2pi_transform.d} != d_basis={self.d_basis}"
            )

    @property
    def d_model(self) -> int:
        if self.lin_post_basis is not None:
            return self.lin_post_basis.d_model
        assert self.W_unit is not None
        return int(self.W_unit.shape[0])

    @property
    def d_basis(self) -> int:
        if self.lin_post_basis is not None:
            return self.lin_post_basis.d_basis
        assert self.W_unit is not None
        return int(self.W_unit.shape[1])

    @property
    def n_items(self) -> int:
        return int(self.delta_c.shape[0])

    @property
    def device(self) -> torch.device:
        if self.compute_device is not None:
            return torch.device(self.compute_device)
        return self.Q_resid_mat.device

    @torch.no_grad()
    def decode_coords(
        self,
        c: torch.Tensor,
        item_indices: torch.Tensor | None = None,
        *,
        apply_qresid_out: bool = False,
    ) -> torch.Tensor:
        """Decode dense or sparse coords `c [B, D]` into basis write space `[B, d]` (fp32)."""
        dev = self.device
        c_f = c.to(device=dev, dtype=torch.float32)
        if self.lin_post_basis is not None:
            dx = self.lin_post_basis.decode_coords(c_f, item_indices=item_indices).to(device=dev)
        else:
            assert self.W_unit is not None
            dx = _matmul_c_by_WT_chunked(c_f, self.W_unit, dict_chunk_size=self.dict_chunk_size)
        if apply_qresid_out:
            q_res = self.Q_resid_mat.to(device=dev, dtype=torch.float32)
            dx = dx @ q_res.transpose(0, 1)
        return dx

    @torch.no_grad()
    def _decode_sparse_indices(
        self,
        idx: torch.Tensor,  # [B, k] long on dev
        vals: torch.Tensor,  # [B, k] fp32 on dev
        *,
        apply_qresid_out: bool = False,
    ) -> torch.Tensor:
        """Fast sparse decode `sum_r vals[b, r] * W_unit[:, idx[b, r]]` avoiding full `[B, D]` matmul."""
        assert self.W_unit is not None
        dev = self.device
        b_sz, k_eff = int(idx.shape[0]), int(idx.shape[1])
        flat_idx = idx.reshape(-1)
        if self.W_unit.device == dev:
            w_sel = self.W_unit.float().index_select(1, flat_idx)  # [d, B*k]
        else:
            # CPU-staged dictionary: gather ONLY the B*k needed columns before transfer to GPU!
            w_sel = self.W_unit.index_select(1, flat_idx.cpu()).to(device=dev, dtype=torch.float32)
        # [d, B*k] -> [B, k, d]
        w_sel = w_sel.transpose(0, 1).view(b_sz, k_eff, self.d_model)
        dx = torch.einsum("bk,bkd->bd", vals.float(), w_sel)
        if apply_qresid_out:
            q_res = self.Q_resid_mat.to(device=dev, dtype=torch.float32)
            dx = dx @ q_res.transpose(0, 1)
        return dx

    @torch.no_grad()
    def project_grad(
        self,
        g: torch.Tensor,
        item_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Project gradient `g [B, d]` onto dictionary atoms -> `[B, D]` fp32."""
        dev = self.device
        g_f = g.to(device=dev, dtype=torch.float32)
        if self.lin_post_basis is not None:
            return self.lin_post_basis.project_grad(g_f, item_indices=item_indices).to(device=dev)
        assert self.W_unit is not None
        return _matmul_g_by_W_chunked(g_f, self.W_unit, dict_chunk_size=self.dict_chunk_size)

    @torch.no_grad()
    def project_jacobian(
        self,
        jac: torch.Tensor,
        item_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Project Jacobian `jac [B, M, d]` onto dictionary atoms -> `[B, M, D]` fp32."""
        dev = self.device
        j_f = jac.to(device=dev, dtype=torch.float32)
        if self.lin_post_basis is not None:
            return self.lin_post_basis.project_jacobian(j_f, item_indices=item_indices).to(device=dev)
        assert self.W_unit is not None
        return _matmul_g_by_W_chunked(j_f, self.W_unit, dict_chunk_size=self.dict_chunk_size)

    @torch.no_grad()
    def apply_lift(self, dx_basis_space: torch.Tensor) -> torch.Tensor:
        """Apply optional nonlinear `post_ffn_lift_fn` (no-op if None)."""
        if self.post_ffn_lift_fn is None:
            return dx_basis_space
        return self.post_ffn_lift_fn(dx_basis_space)

    @torch.no_grad()
    def reconstruct_sparse_delta(
        self,
        scores: torch.Tensor,  # [B, D]
        values: torch.Tensor,  # [B, D]
        k: int,
        *,
        apply_q2pi: bool = False,
        apply_qresid_out: bool = False,
        norm_match_target: torch.Tensor | None = None,
        per_item_k_cap: torch.Tensor | None = None,
        item_indices: torch.Tensor | None = None,
        apply_lift: bool = True,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Reconstruct top-k sparse residual delta in exact fp32 with full norm-mismatch logging.

        Args:
            scores: Selection scores `[B, D]` (already in `Q_{2Pi}` space if `apply_q2pi=True`).
            values: Coordinate values `[B, D]` (already in `Q_{2Pi}` space if `apply_q2pi=True`).
            k: Number of selected atoms per item.
            apply_q2pi: If True, invert sparse top-k coordinates via `Q_2pi_transform.inverse`
                before decoding through `W_unit` / `lin_post_basis`.
            apply_qresid_out: If True, map decoded vector via `Q_resid_mat` (`W_tilde = Q_resid @ W`).
            norm_match_target: Optional `[B]` target basis-space write norms for exact energy matching.
            per_item_k_cap: Optional `[B]` integer tensor capping selected atoms per item.
            item_indices: Optional `[B]` global item indices (needed when `lin_post_basis` is set
                and `B < N`).
            apply_lift: If True (default), apply `post_ffn_lift_fn` after norm matching.

        Returns:
            `(dx_out [B, d_model] fp32, stats_dict)` with `max_norm_mismatch`, `mean_raw_norm`,
            `mean_matched_norm`, `mean_scale`, `eff_nnz`, `basis_write_norms`, etc.
        """
        if scores.shape != values.shape or scores.ndim != 2 or scores.shape[1] != self.d_basis:
            raise ValueError(
                f"Expected scores & values of shape [B, {self.d_basis}], got "
                f"{tuple(scores.shape)} and {tuple(values.shape)}"
            )

        dev = self.device
        b_sz = int(scores.shape[0])
        k_eff = max(1, min(int(k), self.d_basis))
        cs = max(1, int(self.chunk_size))

        dx_basis = torch.empty((b_sz, self.d_model), device=dev, dtype=torch.float32)
        eff_nnz_all = torch.empty((b_sz,), device=dev, dtype=torch.float32)
        tot_nnz_all = torch.empty((b_sz,), device=dev, dtype=torch.float32)

        if apply_q2pi:
            self.Q_2pi_transform.to(dev)

        use_fast_sparse = (
            (not apply_q2pi)
            and (self.lin_post_basis is None)
            and (self.W_unit is not None)
            and (k_eff <= min(2048, max(1, self.d_basis // 4)))
        )

        for s0 in range(0, b_sz, cs):
            s1 = min(b_sz, s0 + cs)
            sc_c = scores[s0:s1].to(device=dev, dtype=torch.float32)
            val_c = values[s0:s1].to(device=dev, dtype=torch.float32)
            cap_c = per_item_k_cap[s0:s1].to(device=dev) if per_item_k_cap is not None else None
            idx_items_c = (
                item_indices[s0:s1].to(device=dev, dtype=torch.long)
                if item_indices is not None
                else (
                    torch.arange(s0, s1, device=dev, dtype=torch.long)
                    if b_sz == self.n_items
                    else None
                )
            )

            tot_nnz_all[s0:s1] = (val_c.abs() > 1e-12).float().sum(dim=-1)
            idx_k, sel_vals, eff_nnz = _select_topk_indices_and_vals(
                sc_c, val_c, k_eff, per_item_k_cap=cap_c
            )
            eff_nnz_all[s0:s1] = eff_nnz

            if use_fast_sparse:
                dx_basis[s0:s1] = self._decode_sparse_indices(
                    idx_k, sel_vals, apply_qresid_out=apply_qresid_out
                )
            else:
                c_sparse = torch.zeros_like(val_c)
                c_sparse.scatter_(-1, idx_k, sel_vals)
                if apply_q2pi:
                    c_dec = self.Q_2pi_transform.inverse(c_sparse)
                else:
                    c_dec = c_sparse
                dx_basis[s0:s1] = self.decode_coords(
                    c_dec,
                    item_indices=idx_items_c,
                    apply_qresid_out=apply_qresid_out,
                )

        raw_norm = torch.linalg.norm(dx_basis, dim=-1)  # [B]
        n_zero_write = int((raw_norm <= 1e-8).sum().item())

        if norm_match_target is not None:
            tgt = norm_match_target.detach().to(device=dev, dtype=torch.float32)
            dx_final_basis, m_stats = match_write_energy_to_target_norm(dx_basis, tgt)
            matched_norm = torch.linalg.norm(dx_final_basis, dim=-1)
            valid = (raw_norm > 1e-8) & (tgt > 1e-8)
            max_mm = (
                float((matched_norm[valid] - tgt[valid]).abs().max().item())
                if bool(valid.any().item())
                else 0.0
            )
            mean_raw = float(m_stats["mean_raw_norm"])
            mean_matched = float(m_stats["mean_matched_norm"])
            mean_scale = float(m_stats["mean_scale"])
        else:
            dx_final_basis = dx_basis
            matched_norm = raw_norm
            max_mm = 0.0
            mean_raw = float(raw_norm.mean().item())
            mean_matched = mean_raw
            mean_scale = 1.0

        dx_out = self.apply_lift(dx_final_basis) if apply_lift else dx_final_basis
        post_norm = torch.linalg.norm(dx_out, dim=-1)

        stats: dict[str, Any] = {
            "k_eff": int(k_eff),
            "mean_raw_norm": mean_raw,
            "mean_matched_norm": mean_matched,
            "mean_post_norm_write_norm": float(post_norm.mean().item()),
            "mean_scale": mean_scale,
            "max_norm_mismatch": max_mm,
            "max_q2pi_norm_mismatch": max_mm if apply_q2pi else 0.0,
            "n_zero_write_items": n_zero_write,
            "mean_effective_nonzero_delta_c": float(eff_nnz_all.mean().item()),
            "mean_total_nonzero_delta_c": float(tot_nnz_all.mean().item()),
            "frac_items_k_saturated": float((float(k_eff) >= tot_nnz_all).float().mean().item()),
            "basis_write_norms": raw_norm.detach().cpu(),
            "eff_nnz_per_item": eff_nnz_all.detach().cpu(),
        }
        return dx_out.cpu(), stats


__all__ = [
    "LinearizedPostFFNBasis",
    "U1BasisContext",
    "materialize_orthogonal_matrix",
    "rmsnorm_jvp_fp32",
    "rmsnorm_vjp_fp32",
    "sample_matched_pure_noise_delta_c",
    "solve_min_norm_dict_coords",
]
