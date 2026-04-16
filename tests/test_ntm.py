"""NTMController property tests: freeze flags, init state shapes, step shapes."""
import torch
import pytest

from src.ntm import NTMController

B, H, N, M = 4, 64, 32, 8


class TestNTMController:
    def test_init_state_shapes(self):
        ntm = NTMController(hidden_dim=H, N=N, M=M)
        state = ntm.init_state(B, device="cpu")
        assert state.memory.shape == (B, N, M)
        assert state.w_read.shape == (B, N)
        assert state.w_write.shape == (B, N)
        assert state.r_prev.shape == (B, M)

    def test_step_shapes(self):
        ntm = NTMController(hidden_dim=H, N=N, M=M)
        state = ntm.init_state(B, device="cpu")
        h = torch.randn(B, H)
        r, new_state = ntm.step(h, state)
        assert r.shape == (B, M)
        assert new_state.memory.shape == (B, N, M)
        assert new_state.w_read.shape == (B, N)
        assert new_state.w_write.shape == (B, N)

    def test_step_with_internals(self):
        ntm = NTMController(hidden_dim=H, N=N, M=M)
        state = ntm.init_state(B, device="cpu")
        h = torch.randn(B, H)
        r, new_state, internals = ntm.step(h, state, return_internals=True)
        assert "w_read" in internals
        assert "w_write" in internals
        assert internals["w_read"].shape == (B, N)

    def test_freeze_read_head(self):
        ntm = NTMController(hidden_dim=H, N=N, M=M, freeze_read_head=True)
        assert not any(p.requires_grad for p in ntm.read_head.parameters())
        assert any(p.requires_grad for p in ntm.write_head.parameters())
        assert ntm.mem_bias.requires_grad
        assert ntm.r_init.requires_grad

    def test_freeze_write_head(self):
        ntm = NTMController(hidden_dim=H, N=N, M=M, freeze_write_head=True)
        assert any(p.requires_grad for p in ntm.read_head.parameters())
        assert not any(p.requires_grad for p in ntm.write_head.parameters())

    def test_freeze_both_heads(self):
        ntm = NTMController(hidden_dim=H, N=N, M=M, freeze_read_head=True, freeze_write_head=True)
        assert not any(p.requires_grad for p in ntm.read_head.parameters())
        assert not any(p.requires_grad for p in ntm.write_head.parameters())
        assert ntm.mem_bias.requires_grad

    def test_default_no_freeze(self):
        ntm = NTMController(hidden_dim=H, N=N, M=M)
        assert any(p.requires_grad for p in ntm.read_head.parameters())
        assert any(p.requires_grad for p in ntm.write_head.parameters())
