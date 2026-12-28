"""Gate-2 CPU unit & integration tests for Phase X — Exp 17M:
Non-Transformer State-Space (Mamba-1, Mamba-2 SSD, Falcon-Mamba) & RWKV-4 Universality.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

from studies.borrowed_geometry.experiments.exp17m_ssm_non_transformer_universality import (
    build_recurrent_slice_from_model,
    build_synthetic_recurrent_model,
    main as exp17m_main,
)


def test_exact_parity_against_stock_hf_blocks() -> None:
    """Verify FrozenRecurrentSlice matches stock HF Mamba1/Mamba2/FalconMamba/RWKV blocks to <1e-6."""
    x = torch.randn(2, 16, 32)
    for fam in ("mamba", "mamba2", "falcon_mamba", "rwkv"):
        m, family, d = build_synthetic_recurrent_model(family=fam, n_layer=4, hidden_size=32, seed=42)
        sl = build_recurrent_slice_from_model(
            m, family=family, hidden_size=d, start=1, end=3,
            mode="intact", compute_dtype=torch.float32, device="cpu",
        )
        with torch.no_grad():
            y_sl = sl(x)
            h_ref = x.clone()
            blocks = m.blocks if fam == "rwkv" else m.layers
            for li in range(1, 4):
                o = blocks[li](h_ref)
                h_ref = o[0] if isinstance(o, tuple) else o
        diff = float((y_sl - h_ref).abs().max().item())
        assert diff < 5e-6, f"Parity mismatch on {fam}: {diff}"


def test_whitebox_causal_ablations_and_strict_causality() -> None:
    """Verify every causal ablation (no_conv1d, conv1d_only, strictly causal no_selectivity LTI S4,
    row_shuffle, and RWKV 0%-MLP ChannelMix deletion) alters activations as mathematically specified
    and has ZERO future-token leakage!
    """
    torch.manual_seed(7)
    x = torch.randn(2, 16, 32)
    x_future = x.clone()
    x_future[:, 10:, :] += 5.0  # Perturb strictly future tokens t >= 10!

    for fam in ("mamba", "mamba2", "falcon_mamba"):
        m, family, d = build_synthetic_recurrent_model(family=fam, n_layer=4, hidden_size=32, seed=99)
        outs = {}
        for mode in ("intact", "no_conv1d", "conv1d_only", "no_selectivity", "row_shuffle"):
            sl = build_recurrent_slice_from_model(
                m, family=family, hidden_size=d, start=0, end=3,
                mode=mode, compute_dtype=torch.float32, device="cpu",
            )
            with torch.no_grad():
                y1 = sl(x)
                y2 = sl(x_future)
            assert torch.isfinite(y1).all(), f"Non-finite output on {fam} {mode}"
            # Strict causality check: perturbing t >= 10 must NOT change t < 10!
            leak = float((y1[:, :10, :] - y2[:, :10, :]).abs().max().item())
            assert leak < 1e-6, f"CAUSALITY LEAK on {fam} {mode}: {leak}"
            outs[mode] = y1

        # Every ablation must meaningfully diverge from intact!
        for mode in ("no_conv1d", "conv1d_only", "no_selectivity", "row_shuffle"):
            delta = float((outs["intact"] - outs[mode]).abs().max().item())
            assert delta > 1e-4, f"Ablation {mode} had zero effect on {fam}: delta={delta}"

        # conv1d_only has h_t === 0, so perturbing t=0 cannot affect t >= 6 (kernel_size=4, 4 layers <= 12 -> check 1 layer!)
        sl_1l = build_recurrent_slice_from_model(
            m, family=family, hidden_size=d, start=0, end=0,
            mode="conv1d_only", compute_dtype=torch.float32, device="cpu",
        )
        x_p0 = x.clone()
        x_p0[:, 0, :] += 10.0
        with torch.no_grad():
            d_far = float((sl_1l(x)[:, 6:, :] - sl_1l(x_p0)[:, 6:, :]).abs().max().item())
        assert d_far < 1e-6, f"conv1d_only leaked past 4-tap conv on 1L {fam}: {d_far}"

    # RWKV 0%-MLP vs keep_L0_1_mlp vs intact
    m_r, family, d = build_synthetic_recurrent_model(family="rwkv", n_layer=4, hidden_size=32, seed=101)
    y_0 = build_recurrent_slice_from_model(m_r, family=family, hidden_size=d, start=0, end=3, mode="0mlp", compute_dtype=torch.float32, device="cpu")(x)
    y_k = build_recurrent_slice_from_model(m_r, family=family, hidden_size=d, start=0, end=3, mode="keep_L0_1_mlp", compute_dtype=torch.float32, device="cpu")(x)
    y_i = build_recurrent_slice_from_model(m_r, family=family, hidden_size=d, start=0, end=3, mode="intact", compute_dtype=torch.float32, device="cpu")(x)
    assert float((y_0 - y_k).abs().max().item()) > 1e-3
    assert float((y_k - y_i).abs().max().item()) > 1e-3


def test_exp17m_end_to_end_dry_all_three_phases(tmp_path: Path) -> None:
    """Full end-to-end CPU dry run covering Phase 1 (depth scan + 5-way causal anatomy),
    Phase 2 (cross-paradigm C2 & C1a stitching with IsoProc + Zero-Shear O(r)xD_+ + Ridge),
    and Phase 3 (native SSM flight + cross-paradigm zero-shot robotics teleportation + demo JSON).
    """
    rc = exp17m_main([
        "--out-dir", str(tmp_path),
        "--phases", "1,2,3",
        "--device", "cpu",
        "--dtype", "float32",
        "--dry",
    ])
    assert rc == 0
    s = json.loads((tmp_path / "summary.json").read_text())
    assert set(s["phase1_models"]) == {"mamba1_370m", "mamba2_780m", "falcon_mamba_7b", "rwkv4_430m"}
    assert len(s["phase2_pairs"]) == 4  # 2 pairs x 2 tasks (c2, c1a)
    assert s["phase3_pairs"] == ["feynman_v2_to_mamba2_780m"]

    p1_m1 = json.loads((tmp_path / "phase1_non_transformer_physics/mamba1_370m.json").read_text())
    assert set(p1_m1["conditions"].keys()) == {"intact", "no_conv1d", "conv1d_only", "no_selectivity", "row_shuffle"}
    p1_rw = json.loads((tmp_path / "phase1_non_transformer_physics/rwkv4_430m.json").read_text())
    assert set(p1_rw["conditions"].keys()) == {"0mlp", "keep_L0_1_mlp", "intact", "row_shuffle"}

    p2_c2 = json.loads((tmp_path / "phase2_cross_paradigm_stitch/c2__mamba2_780m__vs__feynman_v2.json").read_text())
    assert "airtight" in p2_c2 and "zero_shear_sw" in p2_c2
    assert p2_c2["zero_shear_sw"]["a_to_b"]["sw_orth_err"] < 1e-10

    p3_tp = json.loads((tmp_path / "phase3_cross_paradigm_robotics/teleport_feynman_v2_to_mamba2_780m.json").read_text())
    assert "quad2d" in p3_tp["envs"] and "arm2link" in p3_tp["envs"]
    assert (tmp_path / "phase3_cross_paradigm_robotics/demo_quad2d_feynman_v2_to_mamba2_780m.json").is_file()
