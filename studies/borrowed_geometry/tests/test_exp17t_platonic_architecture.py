"""Gate-2 CPU Verification Suite for Phase XVI — Exp 17T:
Compact Position-Wise ROM Depth-Placement Law & Unified Platonic-Transformer Synthesis.

Verifies:
  1. CompactPositionWiseROM strict position-wise invariance (0.0 exact diff when all
     other tokens & hidden states s != t are perturbed arbitrarily) and compact param count.
  2. Exact bit-identical base Attention + MLP initialization across ALL 6 arms (RoPE & ALiBi)
     and strict causality (< 1e-5) of PlatonicArchitectureLM across all 6 arms.
  3. Exact zero-ROM parity against baseline at init for both RoPE and ALiBi families.
  4. Full end-to-end --dry CLI execution producing all 6 run JSONs with depth_profile_100m,
     operator_17o_100m, full + half-depth closed-loop robotics_100m, and probe_arrays/*.npz.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from studies.borrowed_geometry.experiments.exp17t_platonic_architecture import (
    PLATONIC_ARMS,
    CompactPositionWiseROM,
    PlatonicArchitectureLM,
    main as exp17t_main,
)
from studies.borrowed_geometry.lib.exp9_compiler import CompilerConfig


def _tiny_cfg() -> CompilerConfig:
    return CompilerConfig(
        n_layers=4, hidden_size=32, n_heads=4, head_dim=8, ffn_size=64,
        vocab_size=128, max_seq_len=32, rope_theta=10000.0, tie_word_embeddings=True,
    )


def test_compact_rom_strict_position_wise_and_param_budget() -> None:
    torch.manual_seed(7)
    rom = CompactPositionWiseROM(vocab_size=4096, hidden_size=512, seed=42).eval()
    n_p = sum(p.numel() for p in rom.parameters())
    # Exact 4096*512 + 2*(512*512) + 3*512 = 2,622,976 params (6.6x smaller than 17.3M DeepSeek tables!)
    assert n_p == 4096 * 512 + 2 * 512 * 512 + 3 * 512

    rom_tiny = CompactPositionWiseROM(vocab_size=128, hidden_size=32, seed=42).eval()
    h = torch.randn(2, 12, 32)
    ids = torch.randint(1, 100, (2, 12))
    h_other = torch.randn_like(h) * 4.0
    h_other[:, 5, :] = h[:, 5, :]
    ids_other = torch.randint(1, 100, (2, 12))
    ids_other[:, 5] = ids[:, 5]
    with torch.no_grad():
        d1, _ = rom_tiny(h, ids)
        d2, _ = rom_tiny(h_other, ids_other)
        assert float((d1[:, 5, :] - d2[:, 5, :]).abs().max()) < 1e-6


@pytest.mark.parametrize("arm", PLATONIC_ARMS)
def test_platonic_lm_causality_and_shared_init(arm: str) -> None:
    cfg = _tiny_cfg()
    base_rope = PlatonicArchitectureLM(cfg, arm="rope_baseline", init_seed=42).eval()
    base_alibi = PlatonicArchitectureLM(cfg, arm="alibi_baseline", init_seed=42).eval()
    lm = PlatonicArchitectureLM(cfg, arm=arm, init_seed=42).eval()

    # Exact bit-identical Attention + MLP block weights across ALL 6 arms (RoPE & ALiBi)!
    for (n1, p1), (n2, p2) in zip(base_rope.layers.named_parameters(), lm.layers.named_parameters()):
        assert n1 == n2
        assert torch.equal(p1, p2)

    ids = torch.randint(1, 100, (2, 12))
    ids_fut = ids.clone()
    ids_fut[:, 6:] = torch.randint(1, 100, (2, 6))
    with torch.no_grad():
        y1 = lm(ids, use_rom=True)
        y2 = lm(ids_fut, use_rom=True)
        assert float((y1[:, :6, :] - y2[:, :6, :]).abs().max()) < 1e-5

        # Deleting ROM matches exact PE baseline at init!
        ref = base_alibi if lm.pe_variant == "alibi" else base_rope
        y_ref = ref(ids, use_rom=False)
        y_norom = lm(ids, use_rom=False)
        assert float((y_ref - y_norom).abs().max()) < 1e-6


def test_exp17t_cli_dry_end_to_end(tmp_path: Path) -> None:
    rc = exp17t_main([
        "--out-dir", str(tmp_path),
        "--data-dir", str(tmp_path / "data"),
        "--device", "cpu",
        "--dtype", "float32",
        "--seeds", "42",
        "--dry",
    ])
    assert rc == 0
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert summary["experiment"] == "exp17t_platonic_architecture"
    for arm in PLATONIC_ARMS:
        rid = f"{arm}_s42"
        assert rid in summary["runs"]
        rec = summary["runs"][rid]
        assert len(rec["checkpoints"]) == 2
        assert set(rec["depth_profile_100m"].keys()) == {
            "early_L0_L3", "first_half_L0_L5", "second_half_L6_L11", "full_L0_L11"
        }
        assert set(rec["robotics_100m"].keys()) == {"full_L0_L11", "first_half_L0_L5"}
        for sk in ("full_L0_L11", "first_half_L0_L5"):
            assert "quad2d" in rec["robotics_100m"][sk]
            assert "arm2link" in rec["robotics_100m"][sk]
        assert (tmp_path / "probe_arrays" / f"{rid}.npz").is_file()
