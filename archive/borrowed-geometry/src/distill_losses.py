"""Auxiliary distillation losses aligning student activations to teacher.

Three variants, all taking two [N, D_s] / [N, D_t] tensors of N=B*T tokens:

* ``mse_projection(student_h, teacher_h, proj)`` — project student to teacher
  dim via a trainable ``proj`` Linear and compute mean squared error.
* ``linear_cka(X, Y)`` — 1 - centered-kernel-alignment, unbiased HSIC
  estimator (Song 2012, eq. 4). Coord- and scale-invariant.
* ``procrustes_residual(student_h, teacher_h)`` — solve orthogonal R in
  O(D) minimising ||student·R - teacher||_F, differentiable through SVD.

Inputs are flattened to 2-D (N=B*T). Both operands should already be
LayerNorm'd to control scale mismatch; helpers :func:`flatten_tokens` and
:func:`layer_norm_rows` are provided for convenience. Teacher is usually
projected via a fixed random Gaussian to match student dim before CKA or
Procrustes; that projection lives in the trainer, not here.
"""
from __future__ import annotations

import torch
from torch import Tensor


def flatten_tokens(x: Tensor) -> Tensor:
    """[B, T, D] -> [B*T, D]."""
    if x.dim() == 3:
        B, T, D = x.shape
        return x.reshape(B * T, D)
    assert x.dim() == 2, f"expected 2D or 3D, got {x.shape}"
    return x


def layer_norm_rows(x: Tensor, eps: float = 1e-6) -> Tensor:
    """Per-row (per-token) normalisation: mean 0, std 1 along last dim."""
    mean = x.mean(dim=-1, keepdim=True)
    std = x.std(dim=-1, keepdim=True).clamp_min(eps)
    return (x - mean) / std


def mse_projection(
    student_h: Tensor, teacher_h: Tensor, proj: torch.nn.Linear,
) -> Tensor:
    """||proj(student_h) - teacher_h||^2 / d_t.

    student_h: [B, T, D_s] or [N, D_s]
    teacher_h: [B, T, D_t] or [N, D_t]
    proj:      Linear(D_s -> D_t)

    Both operands are LayerNorm'd along the last dim before the MSE.
    """
    s = flatten_tokens(student_h)
    t = flatten_tokens(teacher_h)
    s_proj = proj(s)
    s_n = layer_norm_rows(s_proj)
    t_n = layer_norm_rows(t)
    return (s_n - t_n).pow(2).mean()


def _center_gram(K: Tensor) -> Tensor:
    N = K.shape[0]
    H = torch.eye(N, device=K.device, dtype=K.dtype) - torch.full(
        (N, N), 1.0 / N, device=K.device, dtype=K.dtype
    )
    return H @ K @ H


def hsic_biased(K: Tensor, L: Tensor) -> Tensor:
    """Biased HSIC (Gretton et al 2005). K, L are [N, N] Gram matrices."""
    Kc = _center_gram(K)
    return (Kc * L).sum() / (K.shape[0] - 1) ** 2


def hsic_unbiased(K: Tensor, L: Tensor) -> Tensor:
    """Unbiased HSIC estimator (Song 2012, eq. 4). K, L are [N, N] Gram.

    Recommended when N is small relative to feature dim (as with
    hidden_dim 256 / 5376 and batch*T << hidden_dim).
    """
    N = K.shape[0]
    # Zero the diagonals
    K_ = K.clone()
    L_ = L.clone()
    K_.fill_diagonal_(0.0)
    L_.fill_diagonal_(0.0)

    # tr(K_ L_)
    trKL = (K_ * L_).sum()
    sumK = K_.sum()
    sumL = L_.sum()
    # (1^T K_ 1)(1^T L_ 1) / ((N-1)(N-2))
    term1 = sumK * sumL / ((N - 1) * (N - 2))
    # 2 / (N-2) * 1^T K_ L_ 1
    term2 = 2.0 / (N - 2) * (K_ @ L_).sum()
    hsic = (trKL + term1 - term2) / (N * (N - 3))
    return hsic


def linear_cka(
    X: Tensor, Y: Tensor, unbiased: bool = True,
) -> Tensor:
    """Linear CKA between feature matrices X, Y.

    X: [B, T, D_x] or [N, D_x]
    Y: [B, T, D_y] or [N, D_y]
    Returns: scalar in [0, 1]. Higher = more aligned.

    CKA(X, Y) = HSIC(XX^T, YY^T) / sqrt(HSIC(XX^T, XX^T) * HSIC(YY^T, YY^T))
    """
    X = flatten_tokens(X)
    Y = flatten_tokens(Y)
    Kx = X @ X.T
    Ky = Y @ Y.T
    hsic_fn = hsic_unbiased if unbiased else hsic_biased
    num = hsic_fn(Kx, Ky)
    denom = torch.sqrt(
        hsic_fn(Kx, Kx).clamp_min(1e-12)
        * hsic_fn(Ky, Ky).clamp_min(1e-12)
    )
    return num / denom.clamp_min(1e-12)


def cka_loss(X: Tensor, Y: Tensor, unbiased: bool = True) -> Tensor:
    """1 - CKA, clamped to be non-negative for optimisation stability."""
    return (1.0 - linear_cka(X, Y, unbiased=unbiased)).clamp_min(0.0)


def procrustes_residual(student_h: Tensor, teacher_h: Tensor) -> Tensor:
    """Orthogonal Procrustes residual.

    Finds R ∈ O(D) minimising ||S @ R - T||_F via SVD of T^T S. Returns
    the residual Frobenius norm averaged over tokens.

    student_h, teacher_h: [B, T, D] or [N, D] — same dim D required.
    Gradient flows through the SVD (torch.linalg.svd is differentiable).
    """
    S = flatten_tokens(student_h).contiguous()
    T = flatten_tokens(teacher_h).contiguous()
    assert S.shape[1] == T.shape[1], (
        f"Procrustes needs matching dim, got {S.shape} vs {T.shape}"
    )

    # M = T^T S  -> SVD -> U, Σ, V^T -> R = V U^T  (orthogonal alignment).
    # Run the SVD in fp64 because well-trained students drive M close to a
    # rank-deficient matrix (s_err=0 ⇒ S ~ T up to an orthogonal rotation),
    # and cusolver's default driver fails to converge on such inputs at fp32.
    # Cast back to the original dtype for the rest of the computation.
    M = T.T @ S  # [D, D]
    M_hp = M.to(torch.float64)
    U_hp, _, Vh_hp = torch.linalg.svd(M_hp, full_matrices=False)
    R = (Vh_hp.T @ U_hp.T).to(M.dtype)

    aligned = S @ R
    residual = (aligned - T).pow(2).mean()
    return residual


def sliced_gw_proper(
    student_h: Tensor, teacher_h: Tensor, n_slices: int = 32, seed: int = 0,
) -> Tensor:
    """[E7c] Proper sliced Gromov-Wasserstein via random 1D projections + sort.
    Fully fp32. Restored from [E7] after bf16 bug; used in shuffle-test audit.

    For each random unit direction (separate v_s ∈ R^Ds, v_t ∈ R^Dt):
      1. Project both batches to 1D.
      2. Pairwise |Δ| distance matrices.
      3. Sort along j-axis → rank-profile per sample.
      4. MSE between sorted profiles, averaged across slices.
    """
    student_h = student_h.to(torch.float32)
    teacher_h = teacher_h.to(torch.float32)
    assert student_h.dim() == 2 and teacher_h.dim() == 2
    B, Ds = student_h.shape
    _, Dt = teacher_h.shape
    g = torch.Generator(device=student_h.device).manual_seed(seed)
    v_s = torch.randn(Ds, n_slices, generator=g, device=student_h.device, dtype=torch.float32)
    v_s = v_s / (v_s.norm(dim=0, keepdim=True) + 1e-8)
    v_t = torch.randn(Dt, n_slices, generator=g, device=teacher_h.device, dtype=torch.float32)
    v_t = v_t / (v_t.norm(dim=0, keepdim=True) + 1e-8)
    proj_s = student_h @ v_s
    proj_t = teacher_h @ v_t
    d_s = (proj_s.unsqueeze(0) - proj_s.unsqueeze(1)).abs()
    d_t = (proj_t.unsqueeze(0) - proj_t.unsqueeze(1)).abs()
    d_s_sorted, _ = d_s.sort(dim=1)
    d_t_sorted, _ = d_t.sort(dim=1)
    return ((d_s_sorted - d_t_sorted) ** 2).mean()


def sliced_gw(student_h: Tensor, teacher_h: Tensor, **kwargs) -> Tensor:
    """Distance-matching loss (relational, basis-agnostic, [V41] Mishra-immune).

    With paired batches (same i in both), the simplest faithful relational
    objective is element-wise match of normalized pairwise-distance matrices:
        L = mean_{i,j} (D_s[i,j]/||D_s|| - D_t[i,j]/||D_t||)^2
    Mean-normalization preserves ratios, kills scale mismatch between
    different-dim spaces. Identical to "distance-rank distillation" /
    "Hinton's hint at the geometry."

    Name kept as `sliced_gw` for API stability with DistillLoss; kwargs absorbed.
    """
    student_h = student_h.to(torch.float32)
    teacher_h = teacher_h.to(torch.float32)
    assert student_h.dim() == 2 and teacher_h.dim() == 2
    assert student_h.shape[0] == teacher_h.shape[0]
    d_s = torch.cdist(student_h, student_h, p=2)  # [B, B]
    d_t = torch.cdist(teacher_h, teacher_h, p=2)
    d_s = d_s / (d_s.mean() + 1e-8)
    d_t = d_t / (d_t.mean() + 1e-8)
    return ((d_s - d_t) ** 2).mean()


if __name__ == "__main__":
    # Unit tests
    torch.manual_seed(0)

    # Identity: same tensor → loss near 0
    X = torch.randn(256, 128)
    cka_id = linear_cka(X, X, unbiased=True)
    print(f"CKA(X,X) unbiased = {cka_id.item():.4f}  (expect ≈ 1)")
    assert cka_id.item() > 0.99, "CKA(X,X) should be ~1"

    loss_id = cka_loss(X, X, unbiased=True)
    print(f"cka_loss(X,X) = {loss_id.item():.6f}  (expect ≈ 0)")
    assert loss_id.item() < 0.01, "cka_loss(X,X) should be ~0"

    # Orthogonal transform: linear CKA is invariant
    torch.manual_seed(1)
    Q, _ = torch.linalg.qr(torch.randn(128, 128))
    Y = X @ Q
    cka_orth = linear_cka(X, Y, unbiased=True)
    print(f"CKA(X, XQ) = {cka_orth.item():.4f}  (expect ≈ 1 — CKA ortho-invariant)")
    assert cka_orth.item() > 0.99, "CKA is orthogonal-invariant"

    # Random unrelated
    Z = torch.randn(256, 128)
    cka_rand = linear_cka(X, Z, unbiased=True)
    print(f"CKA(X, random) = {cka_rand.item():.4f}  (expect small)")
    assert cka_rand.item() < 0.2, "CKA with random should be small"

    # Procrustes: identity case → residual 0
    S = torch.randn(512, 64)
    res_id = procrustes_residual(S, S)
    print(f"procrustes(S, S) = {res_id.item():.6f}  (expect ≈ 0)")
    assert res_id.item() < 1e-4, "Procrustes identity should be ~0"

    # Procrustes: orthogonal transform → residual 0
    Q, _ = torch.linalg.qr(torch.randn(64, 64))
    T_ortho = S @ Q
    res_orth = procrustes_residual(S, T_ortho)
    print(f"procrustes(S, SQ) = {res_orth.item():.6f}  (expect ≈ 0)")
    assert res_orth.item() < 1e-4, "Procrustes should solve orthogonal case"

    # MSE: identity → 0, random → > 0
    proj = torch.nn.Linear(64, 64)
    with torch.no_grad():
        proj.weight.copy_(torch.eye(64))
        proj.bias.zero_()
    S = torch.randn(128, 64)
    mse_id = mse_projection(S, S, proj)
    print(f"mse_projection(X, X, I) = {mse_id.item():.6f}  (expect ≈ 0 after LN)")
    # Different dims projection
    proj2 = torch.nn.Linear(64, 128)
    T2 = torch.randn(128, 128)
    mse_rand = mse_projection(S, T2, proj2)
    print(f"mse_projection random = {mse_rand.item():.4f}  (expect > 0)")
    assert mse_rand.item() > 0.1

    # Gradient flow
    S = torch.randn(64, 32, requires_grad=True)
    T_ = torch.randn(64, 32)
    (cka_loss(S, T_) + procrustes_residual(S, T_)).backward()
    assert S.grad is not None and S.grad.abs().sum() > 0
    print("gradient flow: OK")

    print("\nALL TESTS PASS")
