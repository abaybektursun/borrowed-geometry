"""§14.2 dry-run gate for CO-B1's pure code — weight-free, tiny matrices.

    python3 -m pytest tests/test_copernicus_b1.py -q
"""
import numpy as np
import pytest

from infra.aws_pg.jobs import copernicus_b1 as B


def _basis(n, k, seed):
    return np.linalg.qr(np.random.default_rng(seed).standard_normal((n, k)))[0][:, :k]


def test_agreement_endpoints():
    """Identical avoided subspaces agree perfectly; disjoint-support ones do not agree at all."""
    n = 256
    V = _basis(n, B.K, 1)
    same = B.agreement(V, V)
    assert same["mean_cos2"] == pytest.approx(1.0)
    assert same["top_coord_shared"] == B.K and same["top_coord_jaccard"] == pytest.approx(1.0)
    A = np.zeros((n, B.K)); B_ = np.zeros((n, B.K))
    for c in range(B.K):
        A[c, c] = 1.0
        B_[n - 1 - c, c] = 1.0
    dis = B.agreement(A, B_)
    assert dis["mean_cos2"] == pytest.approx(0.0, abs=1e-12)
    assert dis["top_coord_shared"] == 0


def test_agreement_is_far_above_haar_for_a_shared_block():
    """PLANTED: two subspaces sharing half their directions must land far above the Haar level
    (~k/n), which is what makes the L17 statistic meaningful at all."""
    n = 512
    shared = _basis(n, B.K // 2, 2)
    g = np.concatenate([shared, _basis(n, B.K // 2, 3)], axis=1)
    u = np.concatenate([shared, _basis(n, B.K // 2, 4)], axis=1)
    g = np.linalg.qr(g)[0][:, :B.K]
    u = np.linalg.qr(u)[0][:, :B.K]
    planted = B.agreement(g, u)["mean_cos2"]
    haar = B.agreement(_basis(n, B.K, 5), _basis(n, B.K, 6))["mean_cos2"]
    assert planted > 0.4 and haar < 0.15 and planted > 5 * haar


def test_bottom_subspace_recovers_a_planted_low_energy_block():
    """The avoided subspace is the BOTTOM of the spectrum. A Gram built as c(I − QQᵀ) leaves
    span(Q) at zero energy, so the bottom-k must recover Q — this is exactly the construction the
    positive control uses, and it would be backwards if the plant ADDED energy along Q."""
    n = 256
    Q = _basis(n, B.K, 7)
    G = np.eye(n) - Q @ Q.T          # span(Q) is the zero-energy block
    V = B.bottom_subspace(G)
    assert B.agreement(V, Q)["mean_cos2"] > 0.99


def test_jackknife_constant_is_the_frozen_four():
    assert B.JACKKNIFE_SD == 4.0
    assert B.SUBSAMPLE_SIZES == (4, 8, 12, 18)
    assert B.LAYER == 17 and B.TYPES == ("gate_proj", "up_proj")
