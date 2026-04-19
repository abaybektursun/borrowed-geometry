"""Tests for distillation loss library and student model."""
import torch
import pytest

from src.distill_losses import (
    cka_loss, hsic_biased, hsic_unbiased, linear_cka, mse_projection,
    procrustes_residual, layer_norm_rows,
)
from src.student_transformer import DistillModel, StudentTransformer
from src.task import CopyTask


def test_cka_identity():
    torch.manual_seed(0)
    X = torch.randn(128, 64)
    assert cka_loss(X, X, unbiased=True).item() < 0.01
    assert cka_loss(X, X, unbiased=False).item() < 0.01


def test_cka_orthogonal_invariance():
    torch.manual_seed(1)
    X = torch.randn(256, 128)
    Q, _ = torch.linalg.qr(torch.randn(128, 128))
    Y = X @ Q
    # CKA is orthogonal-invariant: same feature info, rotated coordinates.
    assert linear_cka(X, Y, unbiased=True).item() > 0.99


def test_cka_random_small():
    torch.manual_seed(2)
    X = torch.randn(256, 128)
    Z = torch.randn(256, 128)
    # Independent random matrices ⇒ near-zero CKA.
    assert abs(linear_cka(X, Z, unbiased=True).item()) < 0.1


def test_procrustes_identity():
    torch.manual_seed(3)
    S = torch.randn(512, 64)
    assert procrustes_residual(S, S).item() < 1e-4


def test_procrustes_orthogonal_solved():
    torch.manual_seed(4)
    S = torch.randn(512, 64)
    Q, _ = torch.linalg.qr(torch.randn(64, 64))
    T = S @ Q
    # Perfect orthogonal alignment exists → residual ≈ 0 after Procrustes.
    assert procrustes_residual(S, T).item() < 1e-4


def test_mse_projection_zero_when_aligned():
    torch.manual_seed(5)
    proj = torch.nn.Linear(64, 64)
    with torch.no_grad():
        proj.weight.copy_(torch.eye(64))
        proj.bias.zero_()
    X = torch.randn(128, 64)
    # Both get LN'd → same normalised tensor → MSE 0.
    assert mse_projection(X, X, proj).item() < 1e-6


def test_gradient_flow():
    torch.manual_seed(6)
    S = torch.randn(64, 32, requires_grad=True)
    T = torch.randn(64, 32)
    (cka_loss(S, T) + procrustes_residual(S, T)).backward()
    assert S.grad is not None
    assert S.grad.abs().sum() > 0


def test_layer_norm_rows():
    torch.manual_seed(7)
    X = torch.randn(10, 32) * 3.0 + 5.0  # non-zero mean and large std
    Y = layer_norm_rows(X)
    assert torch.allclose(Y.mean(-1), torch.zeros(10), atol=1e-5)
    assert torch.allclose(Y.std(-1), torch.ones(10), atol=1e-3)


def test_student_model_forward_and_hints():
    torch.manual_seed(0)
    m = DistillModel(
        hidden_dim=128, n_layers=3, n_heads=4, mlp_dim=256,
        task_input_dim=10, task_output_dim=8,
    )
    batch = CopyTask().sample(batch_size=4, length=5, seed=0)
    loss, metrics, hints = m.forward_with_hints(batch)
    assert len(hints) == 3
    assert all(h.shape == (4, 12, 128) for h in hints)
    loss.backward()
    for n, p in m.named_parameters():
        assert p.grad is not None, f"{n} has no grad"


def test_student_5M_param_budget():
    """4-layer student with hidden=256, mlp=2048 should land ~5M params."""
    m = DistillModel(
        hidden_dim=256, n_layers=4, n_heads=4, mlp_dim=2048,
        task_input_dim=10, task_output_dim=8,
    )
    n = sum(p.numel() for p in m.parameters())
    assert 4_000_000 < n < 6_000_000, f"params={n}"
