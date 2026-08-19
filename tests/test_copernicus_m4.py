"""§14.2 dry-run gate for CO-M4's diffusivity statistic — weight-free, planted vs null.

    python3 -m pytest tests/test_copernicus_m4.py -q
"""
import numpy as np
import pytest

from infra.aws_pg.jobs import copernicus_m4 as M


def test_diffusivity_endpoints():
    """D=1 is a perfectly directed walk; a random walk is near 1/sqrt(T). If these two do not
    separate, the statistic cannot answer item 54's question at all."""
    T, d = 400, 16
    directed = np.tile(np.ones(d) / np.sqrt(d), (T, 1))
    assert M.diffusivity(directed) == pytest.approx(1.0)
    rng = np.random.default_rng(0)
    walk = rng.standard_normal((T, d))
    walk /= np.linalg.norm(walk, axis=1, keepdims=True)
    D = M.diffusivity(walk)
    assert 0.0 < D < 0.25                      # ~1/sqrt(400) = 0.05, comfortably below directed
    assert D < M.diffusivity(directed)


def test_diffusivity_is_scale_free():
    """A uniform rescaling of every step must not move D — otherwise the statistic would read
    learning rate rather than geometry."""
    rng = np.random.default_rng(1)
    V = rng.standard_normal((200, 8))
    assert M.diffusivity(V) == pytest.approx(M.diffusivity(37.0 * V))


def test_diffusivity_refuses_degenerate_input():
    with pytest.raises(AssertionError):
        M.diffusivity(np.zeros((10, 4)))               # zero path length
    with pytest.raises(AssertionError):
        M.diffusivity(np.ones((1, 4)))                 # a single step is not a path


def test_marginal_block_bootstrap_carries_the_documented_upward_bias():
    """This is WHY the scored gate is paired. Resampling blocks with replacement lets one block
    contribute twice and add coherently to the net sum, so for a diffusive series the bootstrap
    distribution sits ABOVE the point estimate. Asserting the bias keeps it from being silently
    'fixed' later into a gate that tilts."""
    rng = np.random.default_rng(2)
    walk = rng.standard_normal((500, 32))
    ci = M.diffusivity_ci(walk, n_boot=200, block=25, seed=3)
    assert ci["n_steps"] == 500 and ci["block"] == 25 and ci["n_blocks"] == 20
    assert ci["bootstrap_median"] > ci["D"]
    assert "CONTEXT only" in ci["construction"]


def test_paired_contrast_is_unbiased_under_the_null():
    """NULL: two independent diffusive series must give a paired contrast whose interval COVERS
    zero — the shared-resample bias cancels. If it did not, the gate would fire on noise."""
    T, d = 500, 32
    rng = np.random.default_rng(6)
    a = rng.standard_normal((T, d))
    b = rng.standard_normal((T, d))
    pc = M.paired_diffusivity_contrast(a, b, n_boot=300, seed=7)
    assert pc["lo"] < 0.0 < pc["hi"], pc


def test_paired_contrast_fires_on_a_planted_diffusive_core():
    """PLANTED: a core that returns on itself while the random reference drifts must give a
    paired interval wholly below zero — the DIFFUSIVE-CORE direction."""
    T, d = 500, 32
    rng = np.random.default_rng(8)
    core = rng.standard_normal((T, d))                 # pure random walk: returns
    ref = rng.standard_normal((T, d)) + 3.0            # strong common drift: directed
    pc = M.paired_diffusivity_contrast(core, ref, n_boot=300, seed=9)
    assert pc["hi"] < 0.0 and pc["D_core"] < pc["D_random"]


def test_paired_contrast_refuses_mismatched_step_counts():
    with pytest.raises(AssertionError):
        M.paired_diffusivity_contrast(np.ones((10, 4)), np.ones((11, 4)))
