"""§14.2 dry-run gate for CO-A1r's NEW code (v0.8 §A1) — weight-free.

    python3 -m pytest tests/test_copernicus_a1r.py -q
"""
import re
import pathlib

import numpy as np

from infra.pg import copernicus_core as C

SRC = pathlib.Path("infra/aws_pg/jobs/copernicus_a1r.py").read_text()
SEED, LAYERS, DRAWS = 1337, 18, 5


def _seeds(expr_mult):
    return {SEED + expr_mult * (r + 1) + L for r in range(DRAWS) for L in range(LAYERS)}


def test_twin_and_reference_seed_schemes_have_zero_collisions():
    """THE DEFECT THE FIRST CO-A1r RUN EXPOSED. A distribution-vs-distribution gate assumes its
    draws are INDEPENDENT. Spacings of 11 and 23 collide across draws (28 of 90 cells), so one
    shared layer-permutation lifts several 'independent' draws together and the twin population
    shifts for a reason that has nothing to do with the model."""
    assert len(_seeds(11)) < DRAWS * LAYERS, "fixture stale: 11 must be the colliding spacing"
    for mult in (10000, 20000, 500, 900):
        assert len(_seeds(mult)) == DRAWS * LAYERS, f"spacing {mult} collides"


def test_a1r_source_uses_non_colliding_twin_spacings():
    """Asserted against the source because the arm table is built inside a GPU main()."""
    assert "10000 * (r + 1) + L" in SRC and "20000 * (r + 1) + L" in SRC
    assert "11 * (r + 1) + L" not in SRC and "23 * (r + 1) + L" not in SRC


def test_permutation_twin_support_is_uniform():
    """The constructions ARE exchangeable per layer — verified empirically, since the first run's
    failure had to be attributed to seeding rather than to the twin construction itself."""
    n, k = 512, 32
    onehot = np.zeros((n, k)); onehot[np.arange(k), np.arange(k)] = 1.0
    counts = np.zeros(n)
    for s in range(2000):
        T, _ = C.coordinate_permutation_twin(onehot, s)
        counts[np.flatnonzero(T.sum(1))] += 1
    exp = 2000 * k / n
    assert abs(counts.mean() - exp) < 1e-9
    assert counts.std() < 0.25 * exp, "support is not uniform — the twin is not exchangeable"


def test_a1r_inherits_rather_than_recalibrates():
    """The amendment is explicit: thresholds come from v0.7 BY HASH and nothing is recalibrated."""
    assert "load_thresholds" in SRC and "--thresholds-sha256" in SRC
    assert "write_thresholds" not in SRC, "CO-A1r must never write its own thresholds"
    assert re.search(r"C2 overlaps the v0\.7", SRC), "the disjointness assert must be present"
