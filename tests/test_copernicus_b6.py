"""§14.2 dry-run gate for CO-B6 — weight-free."""
import numpy as np
import pytest

from infra.aws_pg.jobs import copernicus_b6 as J
from infra.pg import copernicus_core as C


def test_self_band_is_a_ceiling_below_one():
    """Two estimates of the SAME shadow do not agree perfectly; the self-band must sit below 1 or
    'unchanged' would be unreachable and the gate could never fire."""
    rng = np.random.default_rng(0)
    W = rng.standard_normal((2000, 64))
    vals, full = J.self_band(W, 8, 6, seed=1)
    assert len(vals) == 6 and full.shape == (64, 8)
    assert all(0.0 <= v <= 1.0 for v in vals)
    assert np.mean(vals) < 1.0


def test_three_way_read_covers_its_middle():
    """GRADED must be reachable: a value between the Haar ceiling and the self-band floor is
    neither unchanged nor changed, and rounding it to either would be the whole failure."""
    sb = {"lo": 0.80, "hi": 0.95}
    hb = {"lo": 0.02, "hi": 0.05}
    for cos2, want in ((0.90, "SUBSTANTIALLY-UNCHANGED"), (0.03, "CHANGED"), (0.40, "GRADED")):
        unchanged = cos2 >= sb["lo"]
        changed = cos2 <= hb["hi"]
        got = ("SUBSTANTIALLY-UNCHANGED" if unchanged else ("CHANGED" if changed else "GRADED"))
        assert got == want, (cos2, got, want)


def test_identical_maps_land_inside_their_own_self_band():
    """PLANTED null: comparing a map to itself must read SUBSTANTIALLY-UNCHANGED."""
    rng = np.random.default_rng(2)
    W = rng.standard_normal((1200, 48))
    vals, full = J.self_band(W, 8, 8, seed=3)
    sb = C.band(vals)
    same, _ = J.bottom_right_singular(W, 8)
    assert C.mean_cos2(same, full) >= sb["lo"]
