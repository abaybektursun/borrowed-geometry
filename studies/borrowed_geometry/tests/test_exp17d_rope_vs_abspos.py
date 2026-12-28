"""Gate-2 CPU unit tests for Exp 17D Phase 7 (RoPE vs Absolute-PE Disentanglement)."""
from __future__ import annotations

import json
from pathlib import Path

import torch
from transformers import GPT2Config, GPT2Model, OPTConfig, OPTModel

from studies.borrowed_geometry.experiments.exp17d_colab_hard_science import (
    NativePEBackboneWrapper,
    _extract_scaled_native_pe,
    main,
)
from studies.borrowed_geometry.lib.backbones import FrozenHFSlice


def test_native_pe_wrapper_subslice_only_injects_at_entry():
    m = GPT2Model(GPT2Config(vocab_size=64, n_embd=32, n_layer=4, n_head=4, n_positions=64)).eval()
    pe, ratio = _extract_scaled_native_pe(m, max_len=64)
    assert pe is not None and pe.shape == (64, 32) and ratio > 0.0
    sl = FrozenHFSlice.from_hf_model(m, 0, 3, zero_mlp=True)
    wrap = NativePEBackboneWrapper(sl, pe, add_pe_at_entry=True)
    low = wrap.sub_slice(0, 1)
    high = wrap.sub_slice(2, 3)
    assert low.add_pe_at_entry is True and low.pos_table is not None
    assert high.add_pe_at_entry is False and high.pos_table is None

    x = torch.randn(2, 12, 32)
    full_y = wrap(x)
    split_y = high(low(x))
    assert torch.allclose(full_y, split_y, atol=1e-5)


def test_opt_native_pe_extraction_and_zero_mlp():
    m = OPTModel(
        OPTConfig(
            vocab_size=64, hidden_size=32, ffn_dim=64,
            num_hidden_layers=4, num_attention_heads=4,
            word_embed_proj_dim=32, max_position_embeddings=64,
        )
    ).eval()
    pe, ratio = _extract_scaled_native_pe(m, max_len=64)
    assert pe is not None and pe.shape == (64, 32) and ratio > 0.0
    sl = FrozenHFSlice.from_hf_model(m, 0, 3, zero_mlp=True)
    assert sum(p.numel() for p in sl.layers[0].fc1.parameters()) == 0
    assert sum(p.numel() for p in sl.layers[0].fc2.parameters()) == 0


def test_exp17d_phase7_rope_vs_abspos_dry_end_to_end(tmp_path: Path):
    out_dir = tmp_path / "exp17d_p7_dry"
    rc = main([
        "--out-dir", str(out_dir),
        "--phases", "rope_vs_abspos_disentanglement",
        "--dry", "--device", "cpu",
    ])
    assert rc == 0
    res = json.loads((out_dir / "rope_vs_abspos_disentanglement.json").read_text())
    rows = {r["tag"]: r for r in res["rows"]}
    assert "gpt2_medium" in rows and "opt_350m" in rows and "pythia_410m" in rows
    for tag in ("gpt2_medium", "opt_350m"):
        assert set(rows[tag]["conditions"].keys()) == {"no_pe", "native_pe", "shuffled_pe"}
        assert "feynman_v2_stitch" in rows[tag]
        assert "c1a_beta_sweep" in rows[tag]["conditions"]["native_pe"]
    assert set(rows["pythia_410m"]["conditions"].keys()) == {"rope"}
    assert "feynman_v2_stitch" in rows["pythia_410m"]
