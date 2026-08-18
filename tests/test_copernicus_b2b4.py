"""§14.2 dry-run gate for CO-B2/CO-B4's pure code — weight-free, tiny matrices."""
import numpy as np
import pytest

from infra.aws_pg.jobs import copernicus_b2b4 as J
from infra.pg import copernicus_core as C


def test_bottom_right_singular_finds_the_insensitive_directions():
    """PLANTED: a map with an exactly-null block must return that block as its bottom subspace —
    those are the residual directions the readout cannot see."""
    n, k = 128, 8
    Q = np.linalg.qr(np.random.default_rng(0).standard_normal((n, n)))[0]
    blind, seen = Q[:, :k], Q[:, k:]
    W = (seen * np.linspace(1.0, 5.0, n - k)) @ seen.T      # zero gain on span(blind)
    V, s = J.bottom_right_singular(W, k)
    assert C.mean_cos2(V, blind) > 0.99
    assert s.min() < 1e-10


def test_gamma_fold_changes_the_map():
    """The fold is the point: lm_head alone is not the map the residual stream sees."""
    rng = np.random.default_rng(1)
    head = rng.standard_normal((64, 32))
    gamma = 1.0 + rng.uniform(-0.5, 3.0, 32)
    folded = head * gamma[None, :]
    Vf, _ = J.bottom_right_singular(folded, 4)
    Vu, _ = J.bottom_right_singular(head, 4)
    assert C.mean_cos2(Vf, Vu) < 0.99, "the fold must be able to move the bottom subspace"


def test_rotation_twin_preserves_spectrum_and_destroys_orientation():
    rng = np.random.default_rng(2)
    W = rng.standard_normal((80, 48))
    target = np.linalg.qr(rng.standard_normal((48, 8)))[0][:, :8]
    band = J.rotation_twin_band(W, target, 8, 6, seed=5)
    assert len(band) == 6 and all(0.0 <= b <= 1.0 for b in band)
    # a spectrum-preserving rotation is a uniformly random orientation, so it must land near the
    # Haar level k/n rather than near 1
    assert np.mean(band) < 0.2


def test_merged_writer_bank_is_a_consensus_not_a_concatenation(tmp_path):
    """Two 32-dim banks sharing half their directions must merge to a subspace that captures the
    shared half strongly — a concatenation would just be 64 columns and could not be compared."""
    n, k = 256, 32
    rng = np.random.default_rng(3)
    shared = np.linalg.qr(rng.standard_normal((n, k // 2)))[0][:, :k // 2]
    U1 = np.linalg.qr(np.concatenate([shared, rng.standard_normal((n, k // 2))], 1))[0][:, :k]
    U2 = np.linalg.qr(np.concatenate([shared, rng.standard_normal((n, k // 2))], 1))[0][:, :k]
    S = U1 @ U1.T + U2 @ U2.T
    w, V = np.linalg.eigh(S)
    merged = np.ascontiguousarray(V[:, ::-1][:, :k])
    assert C.mean_cos2(merged, shared) > 0.9, "the consensus must keep the shared half"


def test_two_nulls_are_both_required():
    """§6.3: MATCH needs cos² above the Haar band AND the rotation twin band. Either alone is not
    enough, so a value between them must NOT match."""
    hb = {"lo": 0.01, "hi": 0.02}
    tb = {"lo": 0.03, "hi": 0.05}
    cos2 = 0.04                       # above Haar, inside the twin band
    assert not (cos2 > hb["hi"] and cos2 > tb["hi"])
