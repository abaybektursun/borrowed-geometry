"""Forced-J++ Gene Workspace Lens, Covariance-Pooled J-Decode, Oblique J-Space Patching,
and Multi-Output J-MRS + Anti-Product-Code / RBF-HSIC Losses for `google/cellgemma-e4b`.

Implements all core linear-algebra and training primitives in `fp32` / `fp64`, routing `fp64`
SVDs through `studies.keygraft.lib.v4_utils.resolve_linalg_device("auto")` so 1:64 workstation
GPUs (Colab G4 Blackwell / L4) run `fp64` linear algebra on CPU without stalling on CUDA.
"""

from __future__ import annotations

import contextlib
import math
from typing import Callable, Iterator, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from studies.keygraft.lib.v4_utils import resolve_linalg_device


@contextlib.contextmanager
def sdpa_math_context() -> Iterator[None]:
    """Force PyTorch SDPA `MATH` kernel so 2nd-order attention autograd (`create_graph=True`) succeeds."""
    from torch.nn.attention import SDPBackend, sdpa_kernel

    with sdpa_kernel([SDPBackend.MATH]):
        yield


def cellgemma_positivity_bound(
    raw_delta: torch.Tensor,
    x_base: torch.Tensor,
    eps: float = 1e-6,
    *,
    add_eps: bool = True,
) -> torch.Tensor:
    """NaN-free exact parity with official `spaces/google/cellgemma/engine.py:331-338`.

    Eliminates two traps:
      1. Official `engine.py` uses `ctrl - eps` in the unused branch for `x >= 0`, which causes
         `0/0` NaN gradients when `ctrl == eps`. We use strictly positive `denom = base + eps`.
      2. Clamps `neg_raw <= 0.0` before `expm1`, avoiding `+inf` overflow and 2nd-order NaNs on
         positive `raw_delta`.
    Guarantees `x_base + delta_res > 0` strictly (when `add_eps=True`) and C1 smoothness
    (`dy/d(raw) == 1.0` from both `0-` and `0+`).
    """
    raw_f = raw_delta.float()
    base_f = x_base.float().clamp_min(0.0)
    denom = base_f + float(eps)
    neg_raw = torch.minimum(raw_f, torch.zeros_like(raw_f))
    ratio = torch.clamp(neg_raw / denom, min=-88.0, max=0.0)
    neg_branch = denom * torch.expm1(ratio)
    out = torch.where(raw_f > 0.0, raw_f, neg_branch)
    return (out + float(eps)) if add_eps else out


def oblique_jspace_patch(
    h: torch.Tensor,
    atoms: torch.Tensor,
    target_coords: torch.Tensor,
    *,
    alpha: float = 1.0,
    ridge: float = 0.0,
    rcond: float = 1e-5,
    max_rel_step: float | None = None,
    preserve_norm: bool = False,
    strict_rank: bool = False,
) -> torch.Tensor:
    """Exact (or Tikhonov-regularized, norm-preserving) oblique J-space coordinate patching.

    Given `h` (`[..., d]`), atom matrix `atoms` (`V`, `[d, K]`), and target coordinates `c*`
    (`[..., K]`), computes `c = V^+ h` and `h_patched = h + alpha * V (c* - c)`.
    Routes `fp64` pseudoinverse via `resolve_linalg_device("auto")` so 1:64 workstation GPUs
    never stall on CUDA `fp64` SVD.
    """
    if atoms.ndim != 2:
        raise ValueError(f"Expected 2D atoms [d, K], got shape={tuple(atoms.shape)}")
    d, k = atoms.shape
    if h.shape[-1] != d or target_coords.shape[-1] != k:
        raise ValueError(
            f"Dimension mismatch: h={tuple(h.shape)}, atoms={tuple(atoms.shape)}, "
            f"target_coords={tuple(target_coords.shape)}"
        )

    orig_dtype = h.dtype
    orig_device = h.device
    linalg_dev = resolve_linalg_device("auto" if orig_device.type == "cuda" else orig_device)

    v_64 = atoms.to(device=linalg_dev, dtype=torch.float64)
    if ridge > 0.0:
        gram = v_64.T @ v_64 + float(ridge) * torch.eye(k, device=linalg_dev, dtype=torch.float64)
        v_pinv = torch.linalg.solve(gram, v_64.T)  # [K, d]
    else:
        if strict_rank:
            sv = torch.linalg.svdvals(v_64)
            if sv.numel() == 0 or float(sv[-1].item()) <= float(rcond) * float(sv[0].item()):
                raise ValueError(f"Rank-deficient atom matrix (min/max sv={sv[-1].item():.3e}/{sv[0].item():.3e})")
        v_pinv = torch.linalg.pinv(v_64, rcond=rcond)  # [K, d]

    h_64 = h.to(device=linalg_dev, dtype=torch.float64)
    c_star = target_coords.to(device=linalg_dev, dtype=torch.float64)

    c_cur = torch.matmul(h_64, v_pinv.T)  # [..., K]
    step = torch.matmul(float(alpha) * (c_star - c_cur), v_64.T)  # [..., d]

    if max_rel_step is not None:
        h_norm = torch.linalg.norm(h_64, dim=-1, keepdim=True).clamp_min(1e-12)
        s_norm = torch.linalg.norm(step, dim=-1, keepdim=True).clamp_min(1e-12)
        scale = torch.clamp((float(max_rel_step) * h_norm) / s_norm, max=1.0)
        step = step * scale

    h_patched = h_64 + step
    if preserve_norm:
        h_norm = torch.linalg.norm(h_64, dim=-1, keepdim=True)
        p_norm = torch.linalg.norm(h_patched, dim=-1, keepdim=True).clamp_min(1e-12)
        h_patched = h_patched * (h_norm / p_norm)

    return h_patched.to(device=orig_device, dtype=orig_dtype)


def condense_expert_jacobians_linearized(
    expert_transports: torch.Tensor,
    w_unembed_genes: torch.Tensor,
    final_norm_weight: torch.Tensor | None,
    positive_gene_indices: torch.Tensor,
    *,
    top_k: int = 50,
    steps: int = 200,
    lr: float = 0.05,
    temperature: float = 0.1,
) -> torch.Tensor:
    """RMSNorm-linearized signed condensation of `E` k-means expert Jacobians (J++ Lens, Oct 2026).

    Supports both single-positive `[P]` and multi-positive `[P, M]` gene indices (e.g. top-M DEGs
    within one sign branch). Safe inside `torch.no_grad()`, handles `final_norm_weight=None` when
    transports are already post-RMSNorm, and evaluates loss strictly after the final optimizer step.
    """
    device = expert_transports.device
    P, E, d = expert_transports.shape
    G = w_unembed_genes.shape[0]
    if P == 0 or E == 0:
        raise ValueError(f"Empty expert_transports shape={tuple(expert_transports.shape)}")
    if G < 2:
        raise ValueError(f"Need G >= 2 genes to rank, got G={G}")
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")

    with torch.no_grad():
        wu_f = w_unembed_genes.detach().float().to(device)
        t_f = expert_transports.detach().float()
        if final_norm_weight is not None:
            g_f = final_norm_weight.detach().float().to(device)
            t_f = t_f * g_f.view(1, 1, d)
        cached_logits = torch.einsum("ped,gd->peg", t_f, wu_f)  # [P, E, G]

    k_eff = min(max(int(top_k), 1), G - 1)
    pos_idx = positive_gene_indices.to(device=device, dtype=torch.long)
    if pos_idx.ndim == 1:
        pos_idx = pos_idx.unsqueeze(-1)  # [P, 1]
    if pos_idx.shape[0] != P:
        raise ValueError(f"positive_gene_indices batch {pos_idx.shape[0]} != P={P}")

    def _eval_loss(w_unit: torch.Tensor) -> torch.Tensor:
        logits_p = torch.einsum("e,peg->pg", w_unit, cached_logits)  # [P, G]
        pos_scores = torch.gather(logits_p, dim=-1, index=pos_idx)  # [P, M]
        kth_vals, _ = torch.topk(logits_p, k=k_eff, dim=-1)
        kth_threshold = kth_vals[:, -1:].detach()
        spread = logits_p.std(dim=-1, keepdim=True).clamp_min(1e-4)
        margin = (pos_scores - kth_threshold) / spread
        return F.softplus(-margin / float(temperature)).mean() - 0.05 * margin.mean()

    best_loss = float("inf")
    best_w = torch.full((E,), 1.0 / math.sqrt(E), device=device, dtype=torch.float32)

    starts: list[torch.Tensor] = [torch.full((E,), 1.0 / math.sqrt(E), device=device)]
    for e_idx in range(min(E, 8)):
        e_vec = torch.zeros((E,), device=device)
        e_vec[e_idx] = 1.0
        starts.append(e_vec)

    with torch.enable_grad():
        for init_w in starts:
            w_param = nn.Parameter(init_w.clone())
            opt = torch.optim.Adam([w_param], lr=float(lr))
            for _ in range(int(steps)):
                opt.zero_grad()
                w_unit = F.normalize(w_param, p=2, dim=0)
                loss = _eval_loss(w_unit)
                loss.backward()
                opt.step()
                # Re-project onto unit sphere to prevent radial norm drift shrinking effective LR
                with torch.no_grad():
                    w_param.copy_(F.normalize(w_param, p=2, dim=0))

            with torch.no_grad():
                w_final = F.normalize(w_param.detach(), p=2, dim=0)
                final_loss = float(_eval_loss(w_final).item())
                if final_loss < best_loss:
                    best_loss = final_loss
                    best_w = w_final

    return best_w


class CovariancePooledJDecode(nn.Module):
    """Zero-autoregression continuous expression decoder using global-layer Forced-J++ readouts
    and centered correlation-normalized Covariance Sequence Pooling (Dooms et al., Apr 2026).

    Computes all internal pooling and FiLM math in `fp32` (automatically matching module param
    dtype) to prevent `bf16` matmul mismatch crashes, supports masked variable-length `Source:`
    sequences, and allows freezing `cov_proj` to a PCA basis to avoid donor memorization.
    """

    def __init__(
        self,
        *,
        d_model: int,
        n_global_layers: int = 7,
        cov_rank: int = 16,
        hidden_dim: int = 64,
        freeze_cov_proj: bool = False,
        add_eps: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_global_layers = int(n_global_layers)
        self.cov_rank = int(cov_rank)
        self.add_eps = bool(add_eps)
        # Per-gene features: raw [L*2], z-scored across genes [L*2], log1p(x_base) [1]
        self.gene_in_dim = int(n_global_layers) * 4 + 1

        self.cov_proj = nn.Linear(self.d_model, self.cov_rank, bias=False)
        if freeze_cov_proj:
            self.cov_proj.weight.requires_grad_(False)

        tri_dim = (self.cov_rank * (self.cov_rank + 1)) // 2
        self.register_buffer("_tri_rows", torch.triu_indices(self.cov_rank, self.cov_rank)[0], persistent=False)
        self.register_buffer("_tri_cols", torch.triu_indices(self.cov_rank, self.cov_rank)[1], persistent=False)

        # Context: [unit_mu (r), corr_tri (r*(r+1)/2), log_mu_norm (1), log_trace (1)]
        ctx_dim = self.cov_rank + tri_dim + 2
        self.film_net = nn.Sequential(
            nn.Linear(ctx_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim * 2),
        )
        self.gene_encoder = nn.Sequential(
            nn.Linear(self.gene_in_dim, hidden_dim),
            nn.GELU(),
        )
        self.gene_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def pool_source_covariance(
        self,
        source_hidden: torch.Tensor,
        source_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute scale-normalized centered covariance summary `[B, r + r*(r+1)/2 + 2]`."""
        B, T, _ = source_hidden.shape
        param_dtype = self.cov_proj.weight.dtype
        if T == 0:
            ctx_dim = self.cov_rank + (self.cov_rank * (self.cov_rank + 1)) // 2 + 2
            return torch.zeros((B, ctx_dim), device=source_hidden.device, dtype=param_dtype)

        z = self.cov_proj(source_hidden.to(dtype=param_dtype)).float()  # [B, T, r] in fp32
        if source_mask is not None:
            m = source_mask.float().to(device=z.device).unsqueeze(-1)  # [B, T, 1]
            denom = m.sum(dim=1).clamp_min(1.0)  # [B, 1]
            mu = (z * m).sum(dim=1) / denom
            zc = (z - mu.unsqueeze(1)) * m
            sigma = torch.einsum("bti,btj->bij", zc, zc) / denom.unsqueeze(-1)
        else:
            mu = z.mean(dim=1)
            zc = z - mu.unsqueeze(1)
            sigma = torch.einsum("bti,btj->bij", zc, zc) / float(T)

        mu_norm = torch.linalg.norm(mu, dim=-1, keepdim=True).clamp_min(1e-6)
        unit_mu = mu / mu_norm
        diag = torch.diagonal(sigma, dim1=-2, dim2=-1).clamp_min(1e-6)
        inv_std = torch.rsqrt(diag)
        corr = sigma * inv_std.unsqueeze(-1) * inv_std.unsqueeze(-2)
        tri = corr[:, self._tri_rows, self._tri_cols]
        log_mu = torch.log(mu_norm)
        log_tr = torch.log(diag.sum(dim=-1, keepdim=True).clamp_min(1e-6))
        return torch.cat([unit_mu, tri, log_mu, log_tr], dim=-1).to(dtype=param_dtype)

    def forward(
        self,
        spectral_readout: torch.Tensor,
        source_hidden: torch.Tensor,
        x_base: torch.Tensor,
        *,
        source_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, G, L_glob, two = spectral_readout.shape
        if L_glob != self.n_global_layers or two != 2:
            raise ValueError(
                f"Expected spectral_readout shape [B, G, {self.n_global_layers}, 2], got {tuple(spectral_readout.shape)}"
            )
        if source_hidden.shape[0] != B or x_base.shape != (B, G):
            raise ValueError(
                f"Batch/gene shape mismatch: spectral={tuple(spectral_readout.shape)}, "
                f"source={tuple(source_hidden.shape)}, x_base={tuple(x_base.shape)}"
            )

        param_dtype = self.gene_encoder[0].weight.dtype
        ctx = self.pool_source_covariance(source_hidden, source_mask=source_mask)
        gamma, beta = self.film_net(ctx).chunk(2, dim=-1)

        flat_raw = spectral_readout.float().reshape(B, G, L_glob * 2)
        mean_g = flat_raw.mean(dim=1, keepdim=True)
        std_g = flat_raw.std(dim=1, keepdim=True, correction=0).clamp_min(1e-5)
        flat_z = (flat_raw - mean_g) / std_g
        log_base = torch.log1p(x_base.float().clamp_min(0.0)).unsqueeze(-1)
        gene_in = torch.cat([flat_raw, flat_z, log_base], dim=-1).to(dtype=param_dtype)

        h_gene = self.gene_encoder(gene_in)
        h_mod = h_gene * (1.0 + gamma.unsqueeze(1)) + beta.unsqueeze(1)
        raw_delta = self.gene_head(h_mod).squeeze(-1)
        return cellgemma_positivity_bound(raw_delta, x_base, add_eps=self.add_eps)


def jmrs_jacobian_reliance_loss(
    gene_logits: torch.Tensor,
    h_layer: torch.Tensor,
    nuisance_basis: torch.Tensor,
    *,
    n_rademacher: int = 4,
    token_indices: Sequence[int] | None = None,
    seed: int | None = None,
) -> torch.Tensor:
    """Multi-Output Gene-Jacobian Reliance Shaping penalty (`J-MRS`, extending Goodfire arXiv:2611.07071).

    IMPORTANT: Wrap the forward pass producing `(gene_logits, h_layer)` in `sdpa_math_context()`
    so 2nd-order attention backward (`create_graph=True`) works on Gemma 4 without SDPA Flash errors.
    Sums over selected `token_indices` (avoiding 1/T dilution across `Source:` tokens) and averages
    over batch dimension `B`.
    """
    if int(n_rademacher) < 1:
        raise ValueError(f"n_rademacher must be >= 1, got {n_rademacher}")
    if not h_layer.requires_grad:
        raise ValueError("h_layer must have requires_grad=True for J-MRS Jacobian differentiation")

    v_nuis = nuisance_basis.float().to(gene_logits.device)  # [d, r]
    gen = torch.Generator(device="cpu").manual_seed(int(seed)) if seed is not None else None
    total = torch.zeros((), device=gene_logits.device, dtype=torch.float32)

    for _ in range(int(n_rademacher)):
        if gen is not None:
            eps = (
                torch.randint(0, 2, gene_logits.shape, generator=gen, dtype=torch.int8)
                .to(device=gene_logits.device, dtype=torch.float32)
                .mul_(2.0)
                .sub_(1.0)
            )
        else:
            eps = torch.randint(
                0, 2, gene_logits.shape, device=gene_logits.device, dtype=torch.int8
            ).float().mul_(2.0).sub_(1.0)
        scalar = (gene_logits.float() * eps).sum()
        # create_graph=True requires retain_graph=True so outer loss.backward() can traverse 2nd-order nodes
        grad_h = torch.autograd.grad(
            scalar,
            h_layer,
            create_graph=True,
            retain_graph=True,
        )[0].float()

        if grad_h.ndim == 3:
            if token_indices is not None:
                idx_t = torch.as_tensor(list(token_indices), device=grad_h.device, dtype=torch.long)
                grad_sel = grad_h.index_select(dim=1, index=idx_t)
            else:
                grad_sel = grad_h
            proj = torch.matmul(grad_sel, v_nuis)  # [B, T_sel, r]
            # Sum over selected tokens and nuisance dims; average over batch
            total = total + proj.pow(2).sum(dim=(-1, -2)).mean()
        else:
            proj = torch.matmul(grad_h, v_nuis)  # [B, r]
            total = total + proj.pow(2).sum(dim=-1).mean()

    return total / float(int(n_rademacher))


def anti_product_code_cov_loss(
    h_layer23: torch.Tensor,
    nuisance_labels: torch.Tensor,
    proj_basis: torch.Tensor,
) -> torch.Tensor:
    """Truncated second-moment cross-covariance penalty `||Cov(tri(z z^T), y_norm)||_2^2`.

    Uses upper-triangular elements (no off-diagonal double-counting), consistent `correction=0`
    population scaling, and returns differentiable `0.0` cleanly on `N < 2` or constant `y`.
    Pair with `rbf_hsic_loss` to also close pure-odd and skew-symmetric rotation product codes.
    """
    h_f = h_layer23.float()
    if h_f.ndim != 2:
        raise ValueError(f"Expected 2D [N, d] h_layer23, got shape={tuple(h_f.shape)}")
    n = int(h_f.shape[0])
    y = nuisance_labels.float().to(h_f.device).view(-1)
    if y.shape[0] != n:
        raise ValueError(f"Batch mismatch: h={n} vs y={y.shape[0]}")
    if n < 2:
        return (h_f * 0.0).sum()

    y_c = y - y.mean()
    y_std = y_c.std(correction=0)
    if float(y_std.detach().item()) < 1e-6:
        return (h_f * 0.0).sum()

    u_f = proj_basis.float().to(h_f.device)  # [d, r]
    r = int(u_f.shape[1])
    z = torch.matmul(h_f, u_f)
    z = z - z.mean(dim=0, keepdim=True)
    tri_r, tri_c = torch.triu_indices(r, r, device=h_f.device)
    q = z[:, tri_r] * z[:, tri_c]  # [N, r*(r+1)/2]
    q_c = q - q.mean(dim=0, keepdim=True)
    y_norm = y_c / y_std
    cov_vec = torch.matmul(y_norm, q_c) / float(n)
    return cov_vec.pow(2).sum()


def rbf_hsic_loss(
    h_layer23: torch.Tensor,
    nuisance_labels: torch.Tensor,
    proj_basis: torch.Tensor,
    *,
    sigma_scale: float = 1.0,
) -> torch.Tensor:
    """Biased RBF-HSIC independence penalty between `U^T h_23` and `nuisance_labels`.

    Unlike raw second-moment covariance, RBF-HSIC detects pure-odd product codes (`h = y * x_c`),
    skew-symmetric conditional rotations (`h = x_c + y B x_c`, `B^T = -B`), and higher-order
    nonlinear encodings inside `col(U)`.
    """
    h_f = h_layer23.float()
    if h_f.ndim != 2:
        raise ValueError(f"Expected 2D [N, d] h_layer23, got shape={tuple(h_f.shape)}")
    n = int(h_f.shape[0])
    y = nuisance_labels.float().to(h_f.device).view(-1, 1)
    if y.shape[0] != n:
        raise ValueError(f"Batch mismatch: h={n} vs y={y.shape[0]}")
    if n < 4:
        return (h_f * 0.0).sum()

    u_f = proj_basis.float().to(h_f.device)
    z = torch.matmul(h_f, u_f)
    z = z - z.mean(dim=0, keepdim=True)

    d2_z = torch.cdist(z, z, p=2).pow(2)
    with torch.no_grad():
        med_z = d2_z.detach().median().clamp_min(1e-4)
    k_z = torch.exp(-d2_z / (2.0 * float(sigma_scale) * med_z))

    y_std = y.std(correction=0)
    if float(y_std.detach().item()) < 1e-6:
        return (h_f * 0.0).sum()
    y_n = (y - y.mean()) / y_std
    d2_y = torch.cdist(y_n, y_n, p=2).pow(2)
    k_y = torch.exp(-0.5 * d2_y)

    # Double-center K_z and K_y in O(N^2) without forming H matrix
    kz_c = k_z - k_z.mean(dim=0, keepdim=True) - k_z.mean(dim=1, keepdim=True) + k_z.mean()
    ky_c = k_y - k_y.mean(dim=0, keepdim=True) - k_y.mean(dim=1, keepdim=True) + k_y.mean()
    return (kz_c * ky_c).sum() / float((n - 1) ** 2)


def compute_counterfactual_epistasis(
    g0: torch.Tensor,
    g_a: torch.Tensor,
    g_b: torch.Tensor,
    g_ab: torch.Tensor,
    u0: torch.Tensor,
    u_a: torch.Tensor,
    u_b: torch.Tensor,
    u_ab: torch.Tensor,
    *,
    act_fn: Callable[[torch.Tensor], torch.Tensor] = lambda x: F.gelu(x, approximate="tanh"),
    downstream_sens: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Exact 4-prompt finite-difference bilinear + gate-threshold epistasis decomposition.

    Given pre-activation gate inputs `(g0, g_a, g_b, g_ab)` and up-projection (or PLE forcing)
    inputs `(u0, u_a, u_b, u_ab)` across `(PBS, A, B, A+B)` sharing identical `Source:`:
      - `delta_int`: exact algebraic non-additive hidden interaction `m_AB - m_A - m_B + m_0`
      - `e_cross`: bilinear cross-gated term `Delta_A phi(g) * Delta_B u + Delta_B phi(g) * Delta_A u`
      - `e_gate`: non-additive activation threshold term `(phi(g0+dA+dB) - phi(gA) - phi(gB) + phi(g0)) * u_AB`
      - `synergy_attrib`: `downstream_sens * (e_cross + e_gate)` using unscaled `d^{PLE-RelP} z / d m_n`.
    """
    a0 = act_fn(g0.float())
    aa = act_fn(g_a.float())
    ab = act_fn(g_b.float())
    aab = act_fn(g_ab.float())

    u0_f, ua_f, ub_f, uab_f = u0.float(), u_a.float(), u_b.float(), u_ab.float()
    da_a = aa - a0
    db_a = ab - a0
    da_u = ua_f - u0_f
    db_u = ub_f - u0_f

    m0 = a0 * u0_f
    ma = aa * ua_f
    mb = ab * ub_f
    mab = aab * uab_f
    delta_int = mab - ma - mb + m0

    e_cross = da_a * db_u + db_a * da_u
    g_add = g0.float() + (g_a.float() - g0.float()) + (g_b.float() - g0.float())
    e_gate = (act_fn(g_add) - aa - ab + a0) * uab_f

    res = {
        "delta_int": delta_int,
        "e_cross": e_cross,
        "e_gate": e_gate,
    }
    if downstream_sens is not None:
        res["synergy_attrib"] = downstream_sens.float() * (e_cross + e_gate)
    return res


def ostrow_coherence_factors(
    jacobians_c_tau: torch.Tensor,
    v_dir: torch.Tensor,
) -> dict[str, float]:
    """Compute Ostrow et al. (`arXiv:2610.31955` Eqs. 10–11) exact telescoping factorization:
        ||J_H v||_2 == rho_c(v) * rho_tau(v) * a(v).
    """
    k_f = jacobians_c_tau.detach().float()
    v = F.normalize(v_dir.detach().float().to(device=k_f.device).view(-1), p=2, dim=0)
    kv = torch.einsum("choi,i->cho", k_f, v)  # [C, H, d_out]
    g_c = kv.mean(dim=1)  # [C, d_out]
    j_h_v = g_c.mean(dim=0)  # [d_out]

    a_val = float(torch.linalg.norm(kv, dim=-1).mean().item())
    mean_gc_norm = float(torch.linalg.norm(g_c, dim=-1).mean().item())
    jh_norm = float(torch.linalg.norm(j_h_v).item())

    rho_tau = (mean_gc_norm / a_val) if a_val > 0.0 else 0.0
    rho_c = (jh_norm / mean_gc_norm) if mean_gc_norm > 0.0 else 0.0
    return {
        "a_depth_amp": a_val,
        "rho_tau_lag": rho_tau,
        "rho_c_context": rho_c,
        "product": a_val * rho_tau * rho_c,
        "exact_jh_v_norm": jh_norm,
    }


def select_global_layer_indices(layer_types: Sequence[str]) -> list[int]:
    return [idx for idx, lt in enumerate(layer_types) if lt == "full_attention"]


__all__ = [
    "CovariancePooledJDecode",
    "anti_product_code_cov_loss",
    "cellgemma_positivity_bound",
    "compute_counterfactual_epistasis",
    "condense_expert_jacobians_linearized",
    "jmrs_jacobian_reliance_loss",
    "oblique_jspace_patch",
    "ostrow_coherence_factors",
    "rbf_hsic_loss",
    "sdpa_math_context",
    "select_global_layer_indices",
]
