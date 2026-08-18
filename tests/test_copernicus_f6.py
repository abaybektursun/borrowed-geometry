"""§14.2 dry-run gate for CO-F6 — weight-free, no GPU, no network."""
import json
import pathlib

import numpy as np
import pytest

from infra.aws_pg.jobs import copernicus_f6 as J

SRC = pathlib.Path("infra/aws_pg/jobs/copernicus_f6.py").read_text()


def test_feature_definitions_are_imported_from_mc1_not_reimplemented():
    """'M-C1's feature set' must mean the same eleven numbers it meant in M-C1."""
    from infra.aws_pg.jobs import mercator_c1 as C1
    assert J.BANKS is C1.BANKS and J.features is C1.features
    assert len(J.FEAT_NAMES) == len(C1.BANKS) + 3


def test_unit_key_maps_manifest_repos_to_plenum_units():
    assert J.unit_of("google/paligemma-3b-ft-ai2d-224") == "ft-ai2d"
    assert J.unit_of("google/paligemma-3b-ft-refcoco-seg-224") == "ft-refcoco-seg"
    with pytest.raises(AssertionError, match="unexpected repo"):
        J.unit_of("DepositorOP/paligemma_vqav2")     # an M-C1 community repo has no PLENUM unit


def test_targets_are_the_continuous_survival_score_not_the_label():
    """PLENUM's cells carry both a categorical `label` and a continuous `S`. The frozen gate is a
    ΔMAE, which a 3-way label cannot support without an invented encoding."""
    metrics = {"cells": [
        {"unit": "ft-ai2d", "faculty": "vqa", "readout": "forced_choice", "S": 0.9, "label": "retained"},
        {"unit": "ft-ai2d", "faculty": "grounding", "readout": "forced_choice", "S": 0.5},
        {"unit": "ft-ai2d", "faculty": "vqa", "readout": "generation", "S": 0.1},
    ]}
    t = J.survival_targets(metrics)
    assert t == {("ft-ai2d", "vqa"): 0.9}            # grounding and generation are out of scope
    assert "S" in SRC and "label" not in J.FACULTIES


def test_duplicate_plenum_cells_are_refused():
    metrics = {"cells": [
        {"unit": "u", "faculty": "vqa", "readout": "forced_choice", "S": 0.9},
        {"unit": "u", "faculty": "vqa", "readout": "forced_choice", "S": 0.4},
    ]}
    with pytest.raises(AssertionError, match="duplicate PLENUM cell"):
        J.survival_targets(metrics)


def _design(n_units=24, n_fac=3, signal=True, seed=0):
    rng = np.random.default_rng(seed)
    X, y, units = [], [], []
    for u in range(n_units):
        f = rng.normal(size=11)
        for k in range(n_fac):
            X.append(f)
            y.append(float(f[0] * 2.0 + k * 0.1) if signal else float(rng.normal()))
            units.append(f"u{u}")
    return np.array(X), np.array(y), units


def test_folds_hold_out_whole_units():
    """Every row of a unit must leave together, or a model scored on one faculty of a fine-tune
    trained on that fine-tune's other two."""
    X, y, units = _design()
    pred, base = J.loo_ridge_by_unit(X, y, units)
    # the no-model baseline for a held-out unit must never include that unit's own rows
    for u in set(units):
        m = np.array([x == u for x in units])
        assert np.allclose(base[m], base[m][0])       # one training mean for the whole fold
        assert not np.isclose(base[m][0], y.mean())   # and it is not the full-sample mean


def test_loo_refuses_an_underdetermined_roster():
    X, y, units = _design(n_units=6)
    with pytest.raises(AssertionError, match="interpolate rather than generalise"):
        J.loo_ridge_by_unit(X, y, units)


def test_beats_fires_on_real_signal_and_not_on_noise():
    Xs, ys, us = _design(signal=True)
    p, b = J.loo_ridge_by_unit(Xs, ys, us)
    assert J.verdict(J.delta_mae(ys, p, b, us, n=400))[0] == "BEATS"
    Xn, yn, un = _design(signal=False, seed=7)
    p2, b2 = J.loo_ridge_by_unit(Xn, yn, un)
    assert J.verdict(J.delta_mae(yn, p2, b2, un, n=400))[0] in ("REFUTER-FIRED", "WORSE-THAN-MEAN")


def test_worse_than_mean_is_its_own_outcome():
    """A feature set that actively hurts is a different finding from one that adds nothing —
    PLENUM's own law found all three predictors made held-out prediction WORSE."""
    v, ev = J.verdict({"improvement": -0.5, "ci_lo": -0.8, "ci_hi": -0.2})
    assert v == "WORSE-THAN-MEAN"
    assert J.verdict({"improvement": 0.01, "ci_lo": -0.2, "ci_hi": 0.3})[0] == "REFUTER-FIRED"


def test_bootstrap_resamples_units_not_rows():
    """Rows within a unit share one feature vector, so resampling rows would treat three copies of
    one fine-tune as three independent observations."""
    assert "np.flatnonzero(units == uniq[i])" in SRC
    X, y, units = _design()
    p, b = J.loo_ridge_by_unit(X, y, units)
    dm = J.delta_mae(y, p, b, units, n=200)
    assert dm["n_units"] == 24 and dm["n_rows"] == 72


def test_disjoint_roster_is_recorded_in_the_artifact():
    assert "roster_note" in SRC and "EMPTY intersection" in SRC


def test_delta_conversion_matches_m_c1s():
    """load_decoder_matrices returns torch Tensors, not arrays. F6 died on a live g6e calling
    .astype on a Tensor; the conversion must be M-C1's own so `features` sees identical dtype and
    precision to the arm whose feature set this claims to be."""
    import inspect
    from infra.aws_pg.jobs import mercator_c1 as C1
    c1_src = inspect.getsource(C1.main)
    assert ".to(torch.float64) - base_mats[k].to(torch.float64)).numpy()" in c1_src
    assert ".to(torch.float64) - base_mats[k].to(torch.float64)).numpy()" in SRC
    assert ".astype(np.float64) - base_mats" not in SRC
