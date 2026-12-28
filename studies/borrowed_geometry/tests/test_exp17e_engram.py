"""Gate-2 CPU unit tests for Exp 17E (DeepSeek Engram Attention Purification)."""
from __future__ import annotations

import json
from pathlib import Path

import torch

from studies.borrowed_geometry.experiments.exp17e_engram_purification import (
    ARCH_VARIANTS,
    DeepSeekEngramLayer,
    EngramMoECompilerLM,
    main,
)
from studies.borrowed_geometry.lib.exp9_compiler import CompilerConfig


def test_engram_layer_strictly_causal_no_future_leak():
    torch.manual_seed(0)
    eng = DeepSeekEngramLayer(32, table_size=127, n_heads_per_order=2, head_dim=8, conv_kernel=4)
    # Give short_conv nonzero weights to test conv causality too
    with torch.no_grad():
        eng.short_conv.weight.normal_(0.0, 0.1)
    h1 = torch.randn(2, 10, 32)
    ids1 = torch.randint(0, 100, (2, 10))
    h2 = h1.clone()
    ids2 = ids1.clone()
    # Perturb ONLY future positions t >= 6
    h2[:, 6:, :] += 5.0
    ids2[:, 6:] = (ids2[:, 6:] + 17) % 100

    y1 = eng(h1, ids1)
    y2 = eng(h2, ids2)
    assert torch.allclose(y1[:, :6, :], y2[:, :6, :], atol=1e-6)
    assert not torch.allclose(y1[:, 6:, :], y2[:, 6:, :], atol=1e-4)


def test_engram_frozen_ctrl_zero_table_grads():
    cfg = CompilerConfig(
        n_layers=4, hidden_size=32, n_heads=4, head_dim=8, ffn_size=64,
        vocab_size=64, max_seq_len=16,
    )
    m_learn = EngramMoECompilerLM(cfg, variant="engram_dense", engram_layer=1, engram_table_size=61, engram_heads_per_order=2, engram_head_dim=8)
    m_ctrl = EngramMoECompilerLM(cfg, variant="engram_frozen_ctrl", engram_layer=1, engram_table_size=61, engram_heads_per_order=2, engram_head_dim=8)
    assert m_learn.engram is not None and m_ctrl.engram is not None
    assert all(t.weight.requires_grad for t in m_learn.engram.tables)
    assert all(not t.weight.requires_grad for t in m_ctrl.engram.tables)
    # Gating & conv projections remain trainable in both
    assert m_ctrl.engram.key_proj.weight.requires_grad
    assert m_ctrl.engram.val_proj.weight.requires_grad


def test_disable_mlps_and_engram_strip_exactness():
    cfg = CompilerConfig(
        n_layers=4, hidden_size=32, n_heads=4, head_dim=8, ffn_size=64,
        vocab_size=64, max_seq_len=16,
    )
    m = EngramMoECompilerLM(cfg, variant="engram_moe", n_experts=4, top_k=2, engram_layer=1, engram_table_size=61, engram_heads_per_order=2, engram_head_dim=8).eval()
    ids = torch.randint(0, 64, (2, 12))
    out_intact = m(ids, disable_mlps=False, disable_engram=False)
    out_eng_only = m(ids, disable_mlps=True, disable_engram=False)
    out_attn_only = m(ids, disable_mlps=True, disable_engram=True)
    assert out_intact.shape == (2, 12, 64)
    assert not torch.allclose(out_intact, out_attn_only, atol=1e-4)
    assert not torch.allclose(out_eng_only, out_attn_only, atol=1e-4)


def test_twin_study_bit_identical_attention_init():
    cfg = CompilerConfig(
        n_layers=4, hidden_size=32, n_heads=4, head_dim=8, ffn_size=64,
        vocab_size=64, max_seq_len=16,
    )
    models = [
        EngramMoECompilerLM(cfg, variant=v, n_experts=4, top_k=2, engram_layer=1, engram_table_size=61, engram_heads_per_order=2, engram_head_dim=8, init_seed=77)
        for v in ARCH_VARIANTS
    ]
    ref = models[0]
    for m in models[1:]:
        assert torch.equal(ref.embed_tokens.weight, m.embed_tokens.weight)
        for l0, l1 in zip(ref.layers, m.layers):
            for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
                assert torch.equal(getattr(l0, attr).weight, getattr(l1, attr).weight)


def test_exp17e_dry_all_5_variants_end_to_end(tmp_path: Path):
    out_dir = tmp_path / "exp17e_dry"
    rc = main([
        "--out-dir", str(out_dir),
        "--data-dir", str(tmp_path / "data"),
        "--seeds", "42",
        "--dry", "--device", "cpu",
    ])
    assert rc == 0
    summary = json.loads((out_dir / "summary.json").read_text())
    assert summary["variants"] == list(ARCH_VARIANTS)
    assert len(summary["runs"]) == 5
    for v in ARCH_VARIANTS:
        assert v in summary["aggregated_final"]
    # Verify engram variants logged Outer BPE Shell Bypass mode
    for v in ("engram_dense", "engram_moe", "engram_frozen_ctrl"):
        assert "attn_plus_engram_zero_mlp_val_loss_mean" in summary["aggregated_final"][v]
    # Verify final checkpoint includes Feynman v2 stitch & RowShuffle
    for r in summary["runs"]:
        fin = r["checkpoints"][-1]
        assert "feynman_v2_stitch_c1a" in fin
        assert "rowshuffle_c1a_l64" in fin
