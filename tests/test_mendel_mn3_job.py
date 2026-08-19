"""MENDEL §9 dry-run gate — MN-3's probe-target construction and transfer arithmetic."""
import numpy as np
import pytest

from infra.aws_pg.jobs import mendel_mn3_probe_transfer as J
from infra.pg import inherit_core as IC


def test_token_targets_are_model_independent_one_hots():
    """A target derived from any model's own outputs would change between models and make 'the
    same frozen probe' meaningless. These come from the corpus alone."""
    ids = np.array([5, 5, 5, 5, 5, 5, 7, 7, 7, 7, 7, 7, 9, 9, 9, 9, 9, 9])
    Y, keep, top, pad = J.token_targets(ids, ids.size, 3)
    assert pad == 0 and keep.all()
    assert sorted(top) == [5, 7, 9]
    assert Y.shape == (18, 3)
    assert Y.sum() == 18 and set(Y.sum(1)) == {1.0}


def test_token_targets_left_pads_for_the_image_prefix_and_masks_it():
    """PaliGemma prepends image-prefix positions, so there are more activation rows than text
    tokens. The prefix rows must be MASKED OUT, not silently labelled."""
    ids = np.array([1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2])
    Y, keep, top, pad = J.token_targets(ids, 20, 2)
    assert pad == 8
    assert keep.sum() == 12 and not keep[:8].any() and keep[8:].all()
    assert Y[:8].sum() == 0.0


def test_token_targets_refuse_a_target_that_barely_appears():
    ids = np.array([1] * 20 + [2])
    with pytest.raises(AssertionError, match="fewer than 6 times"):
        J.token_targets(ids, ids.size, 2)


def test_token_targets_refuse_more_ids_than_rows():
    with pytest.raises(AssertionError, match="activation rows for"):
        J.token_targets(np.arange(10), 5, 2)


def test_a_frozen_probe_transfers_perfectly_to_an_identical_representation():
    """The transfer arithmetic's identity case: evaluating PG1's probe on PG1's own held-out rows
    must reproduce the base R2 exactly."""
    rng = np.random.default_rng(0)
    Z = rng.standard_normal((300, 16))
    W = rng.standard_normal((16, 4))
    Y = Z @ W + 0.01 * rng.standard_normal((300, 4))
    tr, te = slice(0, 150), slice(150, 300)
    r2_a, _ = IC.ridge_r2(Z[tr], Y[tr], Z[te], Y[te], alpha=1.0)
    r2_b, _ = IC.ridge_r2(Z[tr], Y[tr], Z[te], Y[te], alpha=1.0)
    assert r2_a == pytest.approx(r2_b) and r2_a > 0.9


def test_a_frozen_probe_degrades_on_a_rotated_representation():
    """The transfer must be able to FAIL: read the same tokens through a different basis and the
    frozen probe should lose most of its R2. An instrument that transfers regardless is measuring
    nothing about the subspace."""
    rng = np.random.default_rng(1)
    Z = rng.standard_normal((400, 16))
    W = rng.standard_normal((16, 4))
    Y = Z @ W
    Q = np.linalg.qr(rng.standard_normal((16, 16)))[0]
    tr, te = slice(0, 200), slice(200, 400)
    good, _ = IC.ridge_r2(Z[tr], Y[tr], Z[te], Y[te], alpha=1.0)
    bad, _ = IC.ridge_r2(Z[tr], Y[tr], (Z @ Q)[te], Y[te], alpha=1.0)
    assert good > 0.95 and bad < good - 0.3


def test_the_kill_control_is_the_structured_one():
    """Freeze A9: the spec listed haar as MN-3's kill bar while a structured control sat in the
    same table. Pinned so a future edit cannot quietly revert it."""
    src = J.__doc__
    assert "HIGHWAY-PROJECTION control" in src
    assert "never-haar-alone" in src
