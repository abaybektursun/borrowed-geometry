"""Gate-2 CPU unit tests for Exp 17D Phase 7b (ALiBi BLOOM + Abs-PE Early-MLP Anatomy)."""
from __future__ import annotations

import json
from pathlib import Path

import torch
from transformers import BloomConfig, BloomModel, GPT2Config, GPT2Model

from studies.borrowed_geometry.experiments.exp17d_colab_hard_science import (
    FrozenBloomAttnSlice,
    _build_partial_mlp_abspos_slice,
    _extract_scaled_native_pe,
    main,
)
from studies.borrowed_geometry.lib.exp17a_physics import compute_phi_platonic_and_beta_eff


def test_bloom_slice_strictly_causal_and_alibi_vs_zero_alibi():
    torch.manual_seed(0)
    bm = BloomModel(BloomConfig(vocab_size=64, hidden_size=32, n_layer=4, n_head=4)).eval()
    phi = compute_phi_platonic_and_beta_eff(bm, l_ref=32)
    assert phi["phi_kcomp"] >= 0.0 and phi["phi_platonic"] >= 0.0

    sl_a = FrozenBloomAttnSlice.from_bloom_model(bm, 0, 3, use_alibi=True)
    sl_z = FrozenBloomAttnSlice.from_bloom_model(bm, 0, 3, use_alibi=False)
    x1 = torch.randn(2, 10, 32)
    x2 = x1.clone()
    x2[:, 6:, :] += 5.0  # future-only perturbation

    y1 = sl_a(x1)
    y2 = sl_a(x2)
    assert torch.allclose(y1[:, :6, :], y2[:, :6, :], atol=1e-5), "ALiBi slice leaked future tokens!"
    assert not torch.allclose(y1[:, 6:, :], y2[:, 6:, :], atol=1e-4)

    yz = sl_z(x1)
    assert not torch.allclose(y1, yz, atol=1e-5), "ALiBi bias had no effect vs zero_alibi!"

    # Verify sub_slice exactness
    low = sl_a.sub_slice(0, 1)
    high = sl_a.sub_slice(2, 3)
    assert torch.allclose(y1, high(low(x1)), atol=1e-5)

    # Verify numerical parity against HF BloomModel.h with residual-preserving zero MLP
    import copy
    from transformers.models.bloom.modeling_bloom import build_alibi_tensor

    bm_ref = copy.deepcopy(bm).eval()

    class _RefZeroMLP(torch.nn.Module):
        def forward(self, h, residual):
            return residual

    for blk in bm_ref.h:
        blk.mlp = _RefZeroMLP()
    with torch.no_grad():
        B, T, _ = x1.shape
        alibi_ref = build_alibi_tensor(torch.ones((B, T), dtype=torch.long), bm_ref.config.n_head, x1.dtype)
        add_mask = torch.triu(torch.full((T, T), float("-inf")), diagonal=1).view(1, 1, T, T)
        h_ref = x1.clone()
        for blk in bm_ref.h:
            h_ref = blk(h_ref, alibi=alibi_ref, attention_mask=add_mask)[0]
    assert torch.allclose(y1, h_ref, atol=1e-5), f"Parity diff: {(y1 - h_ref).abs().max().item()}"


def test_partial_mlp_keeps_exact_early_layers():
    m = GPT2Model(GPT2Config(vocab_size=64, n_embd=32, n_layer=4, n_head=4, n_positions=64)).eval()
    pe, _ = _extract_scaled_native_pe(m, max_len=64)
    bb = _build_partial_mlp_abspos_slice(m, {0, 1}, pe_table=pe, compute_dtype=torch.float32)
    assert sum(p.numel() for p in bb.layers[0].mlp.parameters()) > 0
    assert sum(p.numel() for p in bb.layers[1].mlp.parameters()) > 0
    assert sum(p.numel() for p in bb.layers[2].mlp.parameters()) == 0
    assert sum(p.numel() for p in bb.layers[3].mlp.parameters()) == 0


def test_exp17d_phase7b_alibi_and_early_mlp_dry(tmp_path: Path):
    out_dir = tmp_path / "exp17d_p7b_dry"
    rc = main([
        "--out-dir", str(out_dir),
        "--phases", "alibi_and_early_mlp_anatomy",
        "--dry", "--device", "cpu",
    ])
    assert rc == 0
    res = json.loads((out_dir / "alibi_and_early_mlp_anatomy.json").read_text())
    assert len(res["alibi_models"]) == 1
    assert "alibi" in res["alibi_models"][0] and "zero_alibi_ctrl" in res["alibi_models"][0]
    assert len(res["abspos_early_mlp_tests"]) == 2
    assert "qwen25_1_5b" in res and "feynman_v2_stitch" in res["qwen25_1_5b"]
