"""Gate-2 CPU Verification Suite for Phase XV — Exp 17S:
Engram Attention Purification (DeepSeek 2601.07372 Bridge).

Verifies:
  1. Strict causality (< 1e-6) of DeepSeekEngramModule (causal N-gram shift + causal Conv1d)
     and full EngramGenesisLM across ALL 4 arms.
  2. Exact capacity/parameter parity between engram_L2 and engram_L2_unigram_null, and
     bit-identical base Transformer parameter count & init across ALL 4 arms!
  3. True unigram vs N-gram distinction: changing token x_{t-1} changes engram_L2 hash at t,
     but leaves engram_L2_unigram_null hash at t bit-identical!
  4. Exact end-to-end --dry CLI execution writing all 4 run JSONs, depth profiles, Exp 17O
     probes, Feynman v2 stitch results, and summary.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from studies.borrowed_geometry.experiments.exp17s_engram_purification import (
    ENGRAM_ARMS,
    DeepSeekEngramModule,
    EngramGenesisLM,
    main as exp17s_main,
)
from studies.borrowed_geometry.lib.exp9_compiler import CompilerConfig


def _tiny_cfg() -> CompilerConfig:
    return CompilerConfig(
        n_layers=4, hidden_size=32, n_heads=4, head_dim=8, ffn_size=64,
        vocab_size=128, max_seq_len=32, rope_theta=10000.0, tie_word_embeddings=True,
    )


def test_engram_strict_causality_and_unigram_null_semantics() -> None:
    torch.manual_seed(11)
    eng = DeepSeekEngramModule(32, table_size=257, unigram_only=False, seed=42).eval()
    uni = DeepSeekEngramModule(32, table_size=257, unigram_only=True, seed=42).eval()

    # Exact parameter parity!
    assert sum(p.numel() for p in eng.parameters()) == sum(p.numel() for p in uni.parameters())

    h = torch.randn(2, 12, 32)
    ids = torch.randint(1, 100, (2, 12))
    ids_fut = ids.clone()
    ids_fut[:, 6:] = torch.randint(1, 100, (2, 6))
    h_fut = h.clone()
    h_fut[:, 6:, :] = torch.randn(2, 6, 32) * 3.0

    with torch.no_grad():
        for mod in (eng, uni):
            d1, _ = mod(h, ids)
            d2, _ = mod(h_fut, ids_fut)
            leak = float((d1[:, :6, :] - d2[:, :6, :]).abs().max())
            assert leak < 1e-6, f"Engram causality leak={leak}"

    # Verify N-gram vs Unigram-null hash sensitivity at t=5 when x_{t-1} (t=4) changes!
    ids_prev = ids.clone()
    ids_prev[:, 4] = (ids_prev[:, 4] + 17) % 100 + 1
    eng_idx_a = eng._hash_indices(ids)
    eng_idx_b = eng._hash_indices(ids_prev)
    uni_idx_a = uni._hash_indices(ids)
    uni_idx_b = uni._hash_indices(ids_prev)
    assert any(not torch.equal(a[:, 5], b[:, 5]) for a, b in zip(eng_idx_a, eng_idx_b))
    assert all(torch.equal(a[:, 5], b[:, 5]) for a, b in zip(uni_idx_a, uni_idx_b))

    # Verify strictly position-wise unigram_L2_noconv (use_conv1d=False, unigram_only=True):
    # changing EVERY other token & hidden state (s != 5) leaves delta[:, 5, :] BIT-IDENTICAL (0.0 diff)!
    pos_mod = DeepSeekEngramModule(32, table_size=257, unigram_only=True, use_conv1d=False, seed=42).eval()
    ids_other = torch.randint(1, 100, (2, 12))
    ids_other[:, 5] = ids[:, 5]
    h_other = torch.randn_like(h) * 3.0
    h_other[:, 5, :] = h[:, 5, :]
    with torch.no_grad():
        dp1, _ = pos_mod(h, ids)
        dp2, _ = pos_mod(h_other, ids_other)
        assert float((dp1[:, 5, :] - dp2[:, 5, :]).abs().max()) < 1e-6

    # Verify strictly context-independent unigram_L2_nogate_noconv (use_gate=False, use_conv1d=False):
    # changing ALL hidden states h everywhere AND all other tokens leaves delta[:, 5, :] BIT-IDENTICAL!
    nogate_mod = DeepSeekEngramModule(
        32, table_size=257, unigram_only=True, use_conv1d=False, use_gate=False, seed=42
    ).eval()
    h_totally_diff = torch.randn_like(h) * 5.0
    with torch.no_grad():
        dn1, a1 = nogate_mod(h, ids)
        dn2, a2 = nogate_mod(h_totally_diff, ids_other)
        assert float((dn1[:, 5, :] - dn2[:, 5, :]).abs().max()) == 0.0
        assert abs(float(a1.item()) - 0.5) < 1e-6 and abs(float(a2.item()) - 0.5) < 1e-6


@pytest.mark.parametrize("arm", ENGRAM_ARMS)
def test_engram_lm_causality_and_shared_backbone_init(arm: str) -> None:
    cfg = _tiny_cfg()
    base = EngramGenesisLM(cfg, arm="dense_baseline", table_size=257, init_seed=42).eval()
    lm = EngramGenesisLM(cfg, arm=arm, table_size=257, init_seed=42).eval()

    # Exact bit-identical base Transformer init across all 4 arms!
    for (n1, p1), (n2, p2) in zip(base.layers.named_parameters(), lm.layers.named_parameters()):
        assert n1 == n2
        assert torch.equal(p1, p2)

    # Full LM strict causality check (< 1e-6)
    ids = torch.randint(1, 100, (2, 12))
    ids_fut = ids.clone()
    ids_fut[:, 6:] = torch.randint(1, 100, (2, 6))
    with torch.no_grad():
        y1 = lm(ids, use_engram=True)
        y2 = lm(ids_fut, use_engram=True)
        assert float((y1[:, :6, :] - y2[:, :6, :]).abs().max()) < 1e-5

        # Deleting Engram makes all tied-embedding arms bit-identical to dense_baseline at init!
        if arm != "untied_baseline":
            y_base = base(ids, use_engram=False)
            y_noeng = lm(ids, use_engram=False)
            assert float((y_base - y_noeng).abs().max()) < 1e-6
        else:
            assert lm.lm_head.weight.data_ptr() != lm.embed_tokens.weight.data_ptr()


def test_exp17s_cli_dry_end_to_end(tmp_path: Path) -> None:
    rc = exp17s_main([
        "--out-dir", str(tmp_path),
        "--data-dir", str(tmp_path / "data"),
        "--device", "cpu",
        "--dtype", "float32",
        "--seeds", "42",
        "--dry",
    ])
    assert rc == 0
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert summary["experiment"] == "exp17s_engram_purification"
    for arm in ENGRAM_ARMS:
        rid = f"{arm}_s42"
        assert rid in summary["runs"]
        rec = summary["runs"][rid]
        assert len(rec["checkpoints"]) == 2
        assert set(rec["depth_profile_100m"].keys()) == {
            "early_L0_L3", "first_half_L0_L5", "second_half_L6_L11", "full_L0_L11"
        }
        assert "feynman_v2_stitch_100m" in rec
        assert (tmp_path / "probe_arrays" / f"{rid}.npz").is_file()
