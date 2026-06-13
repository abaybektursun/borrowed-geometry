"""SHARP pure-core truth tables (weight-free; prereg dry-run gate)."""
import numpy as np
import pytest

from infra.pg import sharpen as SH


def _mk(n, p, seed):
    rng = np.random.default_rng(seed)
    return (rng.random(n) < p).astype(float)


def test_s_vs_threshold_truth_table():
    n = 4000
    base, floor = _mk(n, 0.41, 0), _mk(n, 0.25, 1)
    high = [_mk(n, 0.38, s) for s in (2, 3, 4)]     # S ≈ 0.81 — clears 0.5
    low = [_mk(n, 0.27, s) for s in (5, 6, 7)]      # S ≈ 0.13 — fails
    th = SH.s_vs_threshold(high, base, floor, thr=0.5, n_boot=400)
    tl = SH.s_vs_threshold(low, base, floor, thr=0.5, n_boot=400)
    assert th["p_one_sided"] < 0.05 and th["point_S"] > 0.6
    assert tl["p_one_sided"] > 0.5 and tl["point_S"] < 0.3


def test_paired_diff_truth_table():
    n = 4000
    base, floor = _mk(n, 0.41, 0), _mk(n, 0.25, 1)
    a = [_mk(n, 0.35, s) for s in (2, 3, 4)]
    b_same = [_mk(n, 0.35, s) for s in (12, 13, 14)]
    b_lower = [_mk(n, 0.28, s) for s in (22, 23, 24)]
    d0 = SH.paired_diff_s(a, b_same, base, floor, n_boot=400)
    d1 = SH.paired_diff_s(a, b_lower, base, floor, n_boot=400)
    assert d0["p_one_sided"] > 0.10 and abs(d0["point_delta"]) < 0.1
    assert d1["p_one_sided"] < 0.05 and d1["point_delta"] > 0.2


def test_gate_bracket_map():
    assert "(64, 128]" in SH.gate_bracket(True, True)
    assert "(128, 256]" in SH.gate_bracket(False, True)
    assert "(256, 512]" in SH.gate_bracket(False, False)
    assert "MONOTONICITY HALT" in SH.gate_bracket(True, False)


def test_pi0_verdict_map():
    assert SH.pi0_verdict(True, True, 0.4).startswith("SLOWER-NOT-TERMINAL")
    assert SH.pi0_verdict(False, True, 0.2).startswith("LEAK-ONLY")
    assert SH.pi0_verdict(True, False, 0.2).startswith("STATIC-SAVINGS")
    assert SH.pi0_verdict(False, False, 0.15).startswith("TERMINAL-CONFIRMED")
    assert SH.pi0_verdict(False, False, 0.3).startswith("INDETERMINATE")


def test_degenerate_denominator_halts():
    n = 200
    base = np.zeros(n)
    floor = np.ones(n)            # den < 0 everywhere → all draws dropped → HALT
    arms = [np.ones(n) * 0.5 for _ in range(2)]
    with pytest.raises(AssertionError):
        SH.s_vs_threshold(arms, base, floor, n_boot=100)
