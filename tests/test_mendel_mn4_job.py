"""MENDEL §9 dry-run gate — MN-4's scorer, on synthetic vectors with planted answers.

The arm's whole risk is that `refined` looks like an improvement for a reason that is not the
membership law. Both degenerate cases are pinned: an uninformative r must make `refined` IDENTICAL
to the activation address (so the contrast reads exactly zero), and an informative r must make it
strictly better.
"""
import numpy as np
import pytest

from infra.aws_pg.jobs import mendel_mn4_tstar as J
from infra.pg import darwin_w0 as W0

N, K = 512, 32


def test_refined_degenerates_to_activation_when_r_is_uninformative():
    """The load-bearing null. Where r is censored it is constant, and the frozen tie-break (higher
    activation first) must then reproduce the plain activation address EXACTLY — otherwise a
    fully uninformative r would produce a spurious difference from tie ordering alone."""
    rng = np.random.default_rng(0)
    act = rng.random(N)
    r = np.zeros(N)                                    # every coordinate censored at the floor
    assert J.refined_address(act, r, K) == W0.top_k_coords(act, K)


def test_refined_beats_activation_when_r_carries_the_signal():
    """Plant the truth INSIDE the top-2k activation pool but BELOW the top-k, so activation alone
    misses it entirely and only the r ordering can recover it. Three bands: K decoys with the
    highest activation, K truth coordinates just below them, and the rest far below."""
    rng = np.random.default_rng(1)
    act = rng.uniform(0.0, 0.4, N)
    decoys, truth = list(range(K)), list(range(K, 2 * K))
    act[decoys] = rng.uniform(0.95, 1.00, K)           # top-k by activation
    act[truth] = rng.uniform(0.90, 0.94, K)            # in the pool, below the top-k
    r = np.ones(N)
    r[truth] = 0.01                                    # the truth is the low-r set
    plain = W0.top_k_coords(act, K)
    ref = J.refined_address(act, r, K)
    assert W0.jaccard(plain, truth) == 0.0             # energy alone gets none of it
    assert W0.jaccard(ref, truth) == 1.0               # membership recovers it exactly


def test_refined_cannot_reach_outside_the_activation_pool():
    """By construction `refined` is a REFINEMENT of energy, never a replacement. A low-r
    coordinate with no activation must stay unselected — otherwise the contrast would no longer be
    'does membership add to energy' but 'is membership better than energy'."""
    act = np.zeros(N)
    act[: 2 * K] = 1.0
    r = np.ones(N)
    r[400] = 0.0                                        # lowest r in the space, zero activation
    assert 400 not in J.refined_address(act, r, K)


def test_refined_refuses_mismatched_vectors():
    with pytest.raises(AssertionError, match="act .* vs r"):
        J.refined_address(np.zeros(8), np.zeros(9), 2)


def test_refined_returns_exactly_k_distinct_coordinates():
    rng = np.random.default_rng(3)
    out = J.refined_address(rng.random(N), rng.random(N), K)
    assert len(out) == len(set(out)) == K
