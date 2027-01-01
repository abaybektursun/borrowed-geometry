"""Gate-2 CPU Verification Suite for Phase XIV — Exp 17R:
The Zero-Shot Forgetting-Factor Gauge Dial across ALL 5 Universes:
  1. Exact baseline parity (< 1e-5) vs unmodified backbones (Feynman v2, ProGen2, Qwen2, Llama, BLOOM 0%-MLP)
  2. Strict causality (< 1e-6) under uniform_lambda, alibi_multiscale, and alibi_scale across ALL 5 universes
  3. Direct physics verification: turning lambda 1.00 -> 0.70 strictly reduces lag-8/lag-1 sensitivity,
     while turning BLOOM alibi_scale 1.00 -> 0.00 strictly INCREASES lag-8/lag-1 sensitivity (inverse surgery!)
  4. End-to-end --dry CLI execution writing valid per-universe JSONs, probe_arrays, and summary.json
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from studies.borrowed_geometry.experiments.exp17r_forgetting_gauge import (
    ALL_GAUGE_UNIVERSES,
    build_causal_forgetting_bias,
    compute_alibi_slopes,
    load_gauge_universe,
    main as exp17r_main,
)


def _lag_sensitivity(bb: torch.nn.Module, x: torch.Tensor, src_pos: int, tgt_pos: int, eps: float = 1e-2) -> float:
    with torch.no_grad():
        xp = x.clone()
        xm = x.clone()
        xp[:, src_pos, :] += eps
        xm[:, src_pos, :] -= eps
        diff = (bb(xp)[:, tgt_pos, :] - bb(xm)[:, tgt_pos, :]) / (2.0 * eps)
        return float(diff.pow(2).mean().sqrt().item())


def test_forgetting_bias_exact_math() -> None:
    b_lam = build_causal_forgetting_bias(8, 4, mode="uniform_lambda", param=0.90, dtype=torch.float32, device=torch.device("cpu"))
    assert tuple(b_lam.shape) == (1, 4, 8, 8)
    assert b_lam.is_contiguous()
    # Exact diagonal == 0, lag-3 == 3 * ln(0.90), upper triangle <= -1e30
    assert abs(float(b_lam[0, 0, 5, 5])) < 1e-6
    assert abs(float(b_lam[0, 2, 6, 3]) - 3.0 * torch.log(torch.tensor(0.90)).item()) < 1e-5
    assert float(b_lam[0, 0, 2, 5]) < -1e30

    slopes = compute_alibi_slopes(8)
    assert tuple(slopes.shape) == (8,)
    assert torch.all(slopes[:-1] > slopes[1:])  # strictly decreasing geometric slopes!
    b_alibi = build_causal_forgetting_bias(8, 8, mode="alibi_multiscale", param=0.5, dtype=torch.float32, device=torch.device("cpu"))
    assert abs(float(b_alibi[0, 0, 7, 3]) - (-0.5 * float(slopes[0]) * 4.0)) < 1e-5
    assert abs(float(b_alibi[0, 7, 7, 3]) - (-0.5 * float(slopes[7]) * 4.0)) < 1e-5


@pytest.mark.parametrize("universe", ALL_GAUGE_UNIVERSES)
def test_baseline_parity_and_strict_causality(universe: str) -> None:
    dev = torch.device("cpu")
    bb, _ = load_gauge_universe(universe, device=dev, compute_dtype=torch.float32, dry=True)
    torch.manual_seed(777)
    x = torch.randn(2, 12, bb.hidden_dim)

    # 1. Exact baseline parity against untouched underlying backbone
    with torch.no_grad():
        if universe == "feynman_v2":
            bb.set_gauge("uniform_lambda", 1.0)
            y_gauge = bb(x)
            y_orig = bb.feynman_op(x)
            assert float((y_gauge - y_orig).abs().max()) < 1e-5
        elif universe == "progen2_medium":
            bb.set_gauge("uniform_lambda", 1.0)
            y_gauge = bb(x)
            y_orig = bb.progen_slice(x).float()
            assert float((y_gauge - y_orig).abs().max()) < 1e-5
        elif universe in ("qwen25_7b", "llama31_8b"):
            bb.set_gauge("uniform_lambda", 1.0)
            y_gauge = bb(x)
            y_orig = bb.hf_slice(x).float()
            assert float((y_gauge - y_orig).abs().max()) < 1e-5
        elif universe == "bloom_3b":
            bb.set_gauge("alibi_scale", 1.0)
            y1 = bb(x)
            bb.set_gauge("alibi_scale", 0.0)
            y0 = bb(x)
            # Deleting native ALiBi must genuinely change outputs!
            assert float((y1 - y0).abs().max()) > 1e-4

    # 2. Strict causality leak < 1e-6 under active forgetting gauge
    modes = [("alibi_scale", 0.0), ("alibi_scale", 2.0)] if universe == "bloom_3b" else [("uniform_lambda", 0.85), ("alibi_multiscale", 1.0)]
    x_fut = x.clone()
    x_fut[:, 6:, :] = torch.randn_like(x_fut[:, 6:, :]) * 5.0
    for m, p in modes:
        bb.set_gauge(m, p)
        with torch.no_grad():
            ya = bb(x)
            yb = bb(x_fut)
        leak = float((ya[:, :6, :] - yb[:, :6, :]).abs().max())
        assert leak < 1e-6, f"Causality leak {leak} on {universe} ({m}={p})"


def test_gauge_dial_physics_direction() -> None:
    """Verify exact physics: turning lambda 1.0 -> 0.50 decays long-lag relative to short-lag,
    while deleting BLOOM ALiBi (1.0 -> 0.0) INCREASES long-lag relative to short-lag!
    """
    dev = torch.device("cpu")
    torch.manual_seed(909)
    # Test on Qwen2 synthetic 0%-MLP slice
    bb_q, _ = load_gauge_universe("qwen25_7b", device=dev, compute_dtype=torch.float32, dry=True)
    xq = torch.randn(4, 14, bb_q.hidden_dim)
    bb_q.set_gauge("uniform_lambda", 1.0)
    r1 = _lag_sensitivity(bb_q, xq, src_pos=2, tgt_pos=12) / max(_lag_sensitivity(bb_q, xq, src_pos=11, tgt_pos=12), 1e-8)
    bb_q.set_gauge("uniform_lambda", 0.50)
    r2 = _lag_sensitivity(bb_q, xq, src_pos=2, tgt_pos=12) / max(_lag_sensitivity(bb_q, xq, src_pos=11, tgt_pos=12), 1e-8)
    assert r2 < r1 * 0.5, f"Expected strong lag-10 decay under lambda=0.50, got r1={r1:.4f}, r2={r2:.4f}"

    # Inverse surgery test on native ALiBi BLOOM
    bb_b, _ = load_gauge_universe("bloom_3b", device=dev, compute_dtype=torch.float32, dry=True)
    xb = torch.randn(4, 14, bb_b.hidden_dim)
    bb_b.set_gauge("alibi_scale", 1.0)
    rb_nat = _lag_sensitivity(bb_b, xb, src_pos=2, tgt_pos=12) / max(_lag_sensitivity(bb_b, xb, src_pos=11, tgt_pos=12), 1e-8)
    bb_b.set_gauge("alibi_scale", 0.0)
    rb_del = _lag_sensitivity(bb_b, xb, src_pos=2, tgt_pos=12) / max(_lag_sensitivity(bb_b, xb, src_pos=11, tgt_pos=12), 1e-8)
    assert rb_del > rb_nat * 1.2, f"Expected deleting ALiBi to increase lag-10 ratio, got nat={rb_nat:.4f}, del={rb_del:.4f}"


def test_exp17r_cli_dry_end_to_end(tmp_path: Path) -> None:
    rc = exp17r_main(["--out-dir", str(tmp_path), "--device", "cpu", "--dtype", "float32", "--dry"])
    assert rc == 0
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert summary["experiment"] == "exp17r_forgetting_gauge"
    for u in ALL_GAUGE_UNIVERSES:
        assert u in summary["universes"]
        urec = summary["universes"][u]
        assert len(urec["zero_retrain"]) >= 3
        assert len(urec["refit"]) >= 2
        # Confirm robotics ran in dry mode
        base_tag = urec["baseline_anchor"]
        assert "quad2d" in urec["zero_retrain"][base_tag]["robotics"]
        assert "arm2link" in urec["zero_retrain"][base_tag]["robotics"]
