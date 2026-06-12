"""SAV-B pure-core truth tables (weight-free; prereg 2026-06-12 dry-run gate)."""
import numpy as np
import pytest
import torch

from infra.pg import savb as SBV


def test_wiki_prompts_filter_and_hash():
    lines = ["short", "x" * 250, "  " + "y" * 300 + "  ", "z" * 199] + ["w" * 200] * 70
    out, h = SBV.wiki_prompts(lines, n=64, min_chars=200)
    assert len(out) == 64 and out[0] == "x" * 250 and out[1] == "y" * 300
    out2, h2 = SBV.wiki_prompts(lines, n=64, min_chars=200)
    assert h == h2 and len(h) == 12


def test_subspace_overlap_identity_and_orthogonal():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((500, 64))
    V = SBV.topk_right_basis(X, k=8)
    assert SBV.subspace_overlap(V, V) == pytest.approx(1.0, abs=1e-9)
    # rotate into an orthogonal complement of span(V): overlap ≈ 0
    Q, _ = np.linalg.qr(rng.standard_normal((64, 64)))
    Vc = Q.T[(np.abs(V @ Q.T.T).sum(axis=0)).argsort()[:8]]  # 8 least-aligned directions
    Vc = Vc - (Vc @ V.T) @ V                                  # explicit deflation
    Vc /= np.linalg.norm(Vc, axis=1, keepdims=True)
    assert SBV.subspace_overlap(V, Vc) < 1e-12


def test_overlap_detects_shared_low_rank_structure():
    rng = np.random.default_rng(1)
    basis = rng.standard_normal((4, 32))
    Xa = rng.standard_normal((400, 4)) @ basis + 0.01 * rng.standard_normal((400, 32))
    Xb = rng.standard_normal((400, 4)) @ basis + 0.01 * rng.standard_normal((400, 32))
    Va, Vb = SBV.topk_right_basis(Xa, k=4), SBV.topk_right_basis(Xb, k=4)
    assert SBV.subspace_overlap(Va, Vb) > 0.95
    Xc = rng.standard_normal((400, 32))
    Vc = SBV.topk_right_basis(Xc, k=4)
    assert SBV.subspace_overlap(Va, Vc) < 0.5


def test_l2_and_midpoint():
    a = {"w": torch.ones(3, 3, dtype=torch.bfloat16), "n": torch.ones(3)}
    b = {"w": torch.zeros(3, 3, dtype=torch.bfloat16), "n": torch.zeros(3)}
    assert SBV.l2_to_base(a, b) == pytest.approx(3.0)         # sqrt(9*1) over 2-D only
    mid = SBV.midpoint_decoder(a, b)
    assert mid["w"].dtype == torch.bfloat16
    assert torch.allclose(mid["w"].float(), torch.full((3, 3), 0.5))
    assert torch.allclose(mid["n"].float(), torch.full((3,), 0.5))
    with pytest.raises(AssertionError):
        SBV.l2_to_base({"w": torch.ones(2, 2)}, {"v": torch.ones(2, 2)})


def test_lmc_barrier_sign():
    assert SBV.lmc_barrier(30.0, 50.0, 40.0) == pytest.approx(-15.0)  # valley
    assert SBV.lmc_barrier(45.0, 50.0, 40.0) == pytest.approx(0.0)    # linear-connected


def test_spearman_basics():
    x = np.arange(10.0)
    assert SBV.spearman(x, x) == pytest.approx(1.0)
    assert SBV.spearman(x, -x) == pytest.approx(-1.0)
    r = SBV.boot_spearman(x, x ** 2, n_boot=200, seed=0)
    assert r["rho"] == pytest.approx(1.0)                      # monotone
    assert r["ci95"][0] <= r["rho"] <= r["ci95"][1]


def test_loo_truth_table_signal_vs_noise():
    rng = np.random.default_rng(7)
    n = 13
    xb1, xb2 = rng.standard_normal(n), rng.standard_normal(n)
    xa = rng.standard_normal(n)
    # outcome driven by xa: augmentation must add LOO power, perm p small
    y = 2.0 * xa + 0.1 * rng.standard_normal(n)
    Xb = np.column_stack([xb1, xb2])
    res = SBV.delta_loo_perm(Xb, xa, y, n_perm=300, seed=0)
    assert res["delta"] > 0.3 and res["p_perm"] < 0.05
    # outcome independent of xa: no added power, p large
    y2 = 2.0 * xb1 + 0.1 * rng.standard_normal(n)
    res2 = SBV.delta_loo_perm(Xb, xa, y2, n_perm=300, seed=0)
    assert res2["delta"] < 0.15 and res2["p_perm"] > 0.10


def test_loo_r2_fails_loud_on_tiny_n():
    with pytest.raises(AssertionError):
        SBV.loo_r2(np.ones((4, 3)), np.arange(4.0))
