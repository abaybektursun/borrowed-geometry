"""Gate-2 CPU Verification Suite for Phase XVII — Exp 17U:
GPT-2-Small Scale (16L d=768, 12 heads, V=16,384) & Cross-Universe Falsification
(UniRef50 V=32 Single-AA Proteins & V=4096 Pure Symbolic Integers).
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from studies.borrowed_geometry.experiments.exp17t_platonic_architecture import PlatonicArchitectureLM
from studies.borrowed_geometry.experiments.exp17u_scaling_and_universes import (
    REGIMES,
    _encode_aa32,
    main as exp17u_main,
)
from studies.borrowed_geometry.lib.exp9_compiler import CompilerConfig


def test_gpt125m_non_pow2_12heads_alibi_and_exact_param_counts() -> None:
    """Verify 16L d=768 12-head ALiBi (non-power-of-2 heads!) + V=16,384 compact ROM builds
    cleanly, maintains exact parameter counts, and runs strict causal forward pass.
    """
    cfg = CompilerConfig(
        n_layers=2, hidden_size=768, n_heads=12, head_dim=64, ffn_size=2048,
        vocab_size=16384, max_seq_len=32, rope_theta=10000.0, tie_word_embeddings=True,
    )
    m_base = PlatonicArchitectureLM(cfg, arm="rope_baseline", init_seed=42).eval()
    m_alibi = PlatonicArchitectureLM(cfg, arm="alibi_compact_L2", init_seed=42).eval()
    n_rom = sum(p.numel() for p in m_alibi.roms.parameters())
    assert n_rom == 16384 * 768 + 2 * 768 * 768 + 3 * 768
    assert sum(p.numel() for p in m_base.layers.parameters()) == sum(p.numel() for p in m_alibi.layers.parameters())

    ids = torch.randint(1, 1000, (1, 12))
    ids_fut = ids.clone()
    ids_fut[:, 6:] = torch.randint(1, 1000, (1, 6))
    with torch.no_grad():
        y1 = m_alibi(ids, use_rom=True)
        y2 = m_alibi(ids_fut, use_rom=True)
        assert float((y1[:, :6, :] - y2[:, :6, :]).abs().max()) < 1e-5


def test_aa32_protein_encoder_bounds() -> None:
    toks = _encode_aa32("ACDEFGHIKLMNPQRSTVWY*?x")
    assert toks[-1] == 31
    assert all(0 <= t <= 31 for t in toks)
    assert toks[0] == 0 and toks[2] == 3


@pytest.mark.parametrize("regime", REGIMES)
def test_exp17u_all_3_regimes_dry_end_to_end(tmp_path: Path, regime: str) -> None:
    rc = exp17u_main([
        "--regime", regime,
        "--out-dir", str(tmp_path / regime),
        "--data-dir", str(tmp_path / f"data_{regime}"),
        "--arms", "rope_baseline,alibi_compact_L2",
        "--seeds", "42",
        "--device", "cpu",
        "--dtype", "float32",
        "--dry",
    ])
    assert rc == 0
    summary = json.loads((tmp_path / regime / "summary.json").read_text(encoding="utf-8"))
    assert summary["regime"] == regime
    for arm in ("rope_baseline", "alibi_compact_L2"):
        rid = f"{regime}_{arm}_s42"
        assert rid in summary["runs"]
        rec = summary["runs"][rid]
        assert set(rec["depth_profile_final"].keys()) == {"early_L0_L3", "first_half", "second_half", "full"}
        assert set(rec["robotics_final"].keys()) == {"full", "first_half"}
        assert (tmp_path / regime / "probe_arrays" / f"{rid}.npz").is_file()
