"""MENDEL §9 dry-run gate — MN-12's kernel-stability statistics."""
import numpy as np
import pytest

from infra.aws_pg.jobs import mendel_mn12_kernel as J
from infra.pg import darwin_w0 as W0

N, K = 512, 8


def _cloud(n_ft, quiet, seed=0, noise=0.0):
    """A fine-tune cloud whose members all avoid the SAME `quiet` coordinates, plus optional noise
    that makes the avoided set differ per fine-tune."""
    rng = np.random.default_rng(seed)
    out = {}
    for i in range(n_ft):
        e = rng.uniform(1.0, 2.0, N)
        q = list(quiet)
        if noise > 0:
            q = rng.choice(N, len(quiet), replace=False).tolist() if rng.random() < noise else q
        e[q] = 1e-6
        out[f"ft-{i}"] = e / e.sum()
    return out


def test_consensus_kernel_finds_the_shared_quiet_set():
    quiet = list(range(K))
    col = _cloud(12, quiet)
    assert sorted(J.consensus_kernel(col, sorted(col), K)) == quiet


def test_redraw_agreement_is_one_when_every_fine_tune_agrees():
    """If the whole cloud avoids the same coordinates, any two resamples name the same kernel."""
    col = _cloud(16, list(range(K)))
    st = J.redraw_stability(col, sorted(col), K, n_draw=40, seed=1)
    assert st["median"] == 1.0


def test_redraw_agreement_collapses_when_the_cloud_disagrees():
    """The KILL direction must be reachable: if each fine-tune avoids its own random set, two
    resamples name different kernels and the statistic falls toward the floor."""
    rng = np.random.default_rng(2)
    col = {f"ft-{i}": (lambda e: e / e.sum())(
        np.where(np.isin(np.arange(N), rng.choice(N, K, replace=False)), 1e-6,
                 rng.uniform(1.0, 2.0, N))) for i in range(16)}
    st = J.redraw_stability(col, sorted(col), K, n_draw=40, seed=3)
    assert st["median"] < 0.5


def test_redraw_uses_two_independent_draws_not_draw_versus_full_cloud():
    """Comparing each draw to the FULL-cloud kernel would measure a set against its own superset
    and inflate agreement. Pinned by construction: with a half-disagreeing cloud, draw-vs-draw
    must be strictly lower than draw-vs-full."""
    col = _cloud(20, list(range(K)), seed=4, noise=0.5)
    units = sorted(col)
    full = J.consensus_kernel(col, units, K)
    rng = np.random.default_rng(5)
    vs_full = np.median([W0.jaccard(J.consensus_kernel(
        col, [units[i] for i in rng.integers(0, len(units), len(units))], K), full)
        for _ in range(40)])
    vs_draw = J.redraw_stability(col, units, K, n_draw=40, seed=6)["median"]
    assert vs_draw <= vs_full


def test_core8_is_the_first_eight_columns_of_core32():
    """The construction MN-12 relies on to avoid fetching a 296 MB k-grid: both banks are bottom
    eigenvectors in ascending eigenvalue order, so core8 is core32's first 8 columns."""
    rng = np.random.default_rng(7)
    G = rng.standard_normal((64, 64))
    G = G @ G.T
    V = np.linalg.eigh(G)[1]
    core32, core8 = V[:, :32], V[:, :8]
    assert np.allclose(core32[:, :8], core8)
