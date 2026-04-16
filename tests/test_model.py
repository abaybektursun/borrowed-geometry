"""End-to-end model tests: forward pass shapes, loss finite, freeze flags thread through."""
import torch
import pytest

from src.backbone import LSTMBackbone, MiniTransformerBackbone
from src.model import Model
from src.task import CopyTask


B, T, H = 4, 15, 256


class TestModelForward:
    def setup_method(self):
        self.task = CopyTask()
        self.batch = self.task.sample(batch_size=B, length=5, seed=0)

    def test_lstm_forward(self):
        bb = LSTMBackbone(hidden_dim=H)
        m = Model(backbone=bb, hidden_dim=H)
        loss, info = m(self.batch)
        assert torch.isfinite(loss)
        assert "bit_err" in info
        assert 0.0 <= info["bit_err"] <= 1.0

    def test_mini_transformer_forward(self):
        bb = MiniTransformerBackbone(hidden_dim=H, num_layers=2, nhead=8, dim_feedforward=512)
        m = Model(backbone=bb, hidden_dim=H)
        loss, info = m(self.batch)
        assert torch.isfinite(loss)

    def test_freeze_flags_thread_to_ntm(self):
        bb = LSTMBackbone(hidden_dim=H)
        m = Model(backbone=bb, hidden_dim=H, freeze_read_head=True, freeze_write_head=True)
        assert not any(p.requires_grad for p in m.ntm.read_head.parameters())
        assert not any(p.requires_grad for p in m.ntm.write_head.parameters())
        loss, _ = m(self.batch)
        assert torch.isfinite(loss)

    def test_collect_traces(self):
        bb = LSTMBackbone(hidden_dim=H)
        m = Model(backbone=bb, hidden_dim=H)
        loss, info = m(self.batch, collect_traces=True)
        assert torch.isfinite(loss)
        assert "ntm_trace" in info
