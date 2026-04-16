"""Shape and property tests for all backbone variants.

Run: python -m pytest tests/ -v
Requires: torch, pyyaml (no GPU, no Gemma weights).
"""
import torch
import pytest

from src.backbone import (
    LSTMBackbone,
    IdentityBackbone,
    InputStatsMatcher,
    MiniTransformerBackbone,
    FrozenRandomTransformer,
)

B, T, H_SMALL, H_LARGE = 2, 20, 256, 768


class TestLSTMBackbone:
    def test_shape(self):
        bb = LSTMBackbone(hidden_dim=H_SMALL)
        x = torch.randn(B, T, H_SMALL)
        y = bb(x)
        assert y.shape == (B, T, H_SMALL)

    def test_all_trainable(self):
        bb = LSTMBackbone(hidden_dim=H_SMALL)
        assert all(p.requires_grad for p in bb.parameters())


class TestIdentityBackbone:
    def test_shape_with_ln(self):
        bb = IdentityBackbone(hidden_dim=H_SMALL, use_layernorm=True)
        x = torch.randn(B, T, H_SMALL)
        y = bb(x)
        assert y.shape == (B, T, H_SMALL)

    def test_shape_without_ln(self):
        bb = IdentityBackbone(hidden_dim=H_SMALL, use_layernorm=False)
        x = torch.randn(B, T, H_SMALL)
        y = bb(x)
        assert y.shape == (B, T, H_SMALL)
        assert torch.allclose(x, y)


class TestInputStatsMatcher:
    def test_shape(self):
        mean_ref = torch.randn(H_SMALL)
        std_ref = torch.randn(H_SMALL).abs() + 0.01
        sm = InputStatsMatcher(mean_ref, std_ref)
        x = torch.randn(B, T, H_SMALL)
        y = sm(x)
        assert y.shape == (B, T, H_SMALL)

    def test_identity_at_init(self):
        mean_ref = torch.zeros(H_SMALL)
        std_ref = torch.ones(H_SMALL)
        sm = InputStatsMatcher(mean_ref, std_ref)
        x = torch.randn(B, T, H_SMALL)
        y = sm(x)
        x_norm = (x - x.mean(dim=-1, keepdim=True)) / (x.std(dim=-1, keepdim=True) + 1e-6)
        assert torch.allclose(y, x_norm, atol=1e-5)


class TestMiniTransformerBackbone:
    def test_shape(self):
        bb = MiniTransformerBackbone(hidden_dim=H_SMALL, num_layers=2, nhead=8, dim_feedforward=512)
        x = torch.randn(B, T, H_SMALL)
        y = bb(x)
        assert y.shape == (B, T, H_SMALL)

    def test_all_trainable(self):
        bb = MiniTransformerBackbone(hidden_dim=H_SMALL, num_layers=2, nhead=8, dim_feedforward=512)
        assert all(p.requires_grad for p in bb.parameters())

    def test_hidden_dim_mismatch_raises(self):
        bb = MiniTransformerBackbone(hidden_dim=H_SMALL)
        x = torch.randn(B, T, H_SMALL + 1)
        with pytest.raises(AssertionError):
            bb(x)


class TestFrozenRandomTransformer:
    def test_shape(self):
        bb = FrozenRandomTransformer(hidden_dim=H_LARGE, num_layers=2, nhead=12, dim_feedforward=3072, init_seed=42)
        x = torch.randn(B, T, H_LARGE)
        y = bb(x)
        assert y.shape == (B, T, H_LARGE)

    def test_all_frozen(self):
        bb = FrozenRandomTransformer(hidden_dim=H_LARGE, num_layers=2, nhead=12, dim_feedforward=3072, init_seed=42)
        assert not any(p.requires_grad for p in bb.parameters())

    def test_deterministic_from_seed(self):
        a = FrozenRandomTransformer(hidden_dim=H_LARGE, num_layers=2, nhead=12, dim_feedforward=3072, init_seed=42)
        b = FrozenRandomTransformer(hidden_dim=H_LARGE, num_layers=2, nhead=12, dim_feedforward=3072, init_seed=42)
        for pa, pb in zip(a.parameters(), b.parameters()):
            assert torch.equal(pa, pb)

    def test_different_seed_different_weights(self):
        a = FrozenRandomTransformer(hidden_dim=H_LARGE, num_layers=2, nhead=12, dim_feedforward=3072, init_seed=42)
        c = FrozenRandomTransformer(hidden_dim=H_LARGE, num_layers=2, nhead=12, dim_feedforward=3072, init_seed=1337)
        w_a = list(a.parameters())[0]
        w_c = list(c.parameters())[0]
        assert not torch.equal(w_a, w_c)

    def test_residual_scaling(self):
        L = 4
        bb = FrozenRandomTransformer(hidden_dim=H_LARGE, num_layers=L, nhead=12, dim_feedforward=3072, init_seed=0)
        std_in = bb.encoder.layers[0].linear1.weight.std().item()
        std_out = bb.encoder.layers[0].linear2.weight.std().item()
        expected_ratio = (2 * L) ** -0.5
        assert abs(std_out / std_in - expected_ratio) < 0.01

    def test_hidden_dim_mismatch_raises(self):
        bb = FrozenRandomTransformer(hidden_dim=H_LARGE, num_layers=2, nhead=12, dim_feedforward=3072, init_seed=0)
        x = torch.randn(B, T, H_LARGE + 1)
        with pytest.raises(AssertionError):
            bb(x)
