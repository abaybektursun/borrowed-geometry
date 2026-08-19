"""§14.2 dry-run gate for CO-F5 — weight-free, no GPU, no network."""
import json

import numpy as np
import pytest

from infra.aws_pg.jobs import copernicus_f5 as J


def test_spearman_matches_a_known_case_and_handles_ties():
    assert J.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert J.spearman([1, 2, 3, 4], [40, 30, 20, 10]) == pytest.approx(-1.0)
    # monotone but non-linear: Spearman must see 1.0 where Pearson would not
    assert J.spearman([1, 2, 3, 4], [1, 4, 9, 1000]) == pytest.approx(1.0)
    # ties get average ranks, so a two-valued series is still usable
    assert abs(J.spearman([1, 1, 2, 2], [5, 6, 7, 8])) < 1.0


def test_spearman_refuses_a_constant_series():
    """A constant margin has no ranks to correlate; silently returning 0 would read as 'measured
    no association' when nothing was measured."""
    with pytest.raises(AssertionError, match="constant series"):
        J.spearman([1, 1, 1, 1], [1, 2, 3, 4])


def test_void_branch_fires_when_the_drop_series_is_degenerate():
    """The ceiling branch §6.5 requires: a drop series with no spread cannot rank anything, and a
    Spearman on it would report the order of ‖ΔW‖ against noise."""
    x = [0.2] * 40
    y = sorted(np.random.default_rng(3).uniform(1, 2, 40))
    v, ev = J.verdict({"ci_lo": 0.9, "ci_hi": 1.0}, {"hi": 0.1}, x)
    assert v == "VOID-INSTRUMENT" and "spread" in ev


def test_monotone_fires_only_on_a_real_association():
    rng = np.random.default_rng(4)
    y = rng.uniform(1, 2, 60)
    x = y * 3 + rng.normal(0, 0.01, 60)           # strong, well above the floor
    v, _ = J.verdict(J.bootstrap_ci(x, y, n=400), J.shuffle_band(x, y, n=400), x)
    assert v == "MONOTONE"


def test_refuter_fires_on_an_unpaired_association():
    rng = np.random.default_rng(5)
    x = rng.uniform(0.1, 0.5, 60)
    y = rng.uniform(1, 2, 60)                     # independent of x
    v, _ = J.verdict(J.bootstrap_ci(x, y, n=400), J.shuffle_band(x, y, n=400), x)
    assert v == "REFUTER-FIRED"


def test_shuffle_null_is_centred_at_zero_and_brackets_the_unpaired_case():
    rng = np.random.default_rng(6)
    x, y = rng.uniform(size=50), rng.uniform(size=50)
    b = J.shuffle_band(x, y, n=500)
    assert abs(b["mean"]) < 0.1 and b["lo"] < 0 < b["hi"]


def test_bootstrap_resamples_pairs_not_margins():
    """Resampling the two margins independently would destroy the association and put every CI on
    zero. A perfectly monotone input must bootstrap to a CI at 1."""
    x = list(range(40))
    ci = J.bootstrap_ci(x, x, n=300)
    assert ci["ci_lo"] > 0.99


def test_the_outlier_binding_is_the_massive_activation_set():
    """An earlier draft bound "outlier set" to the spectral sense because that is what a function in
    this repo is named. Item 50's own text settles it: the 0.385/0.260 it cites are W0-1c
    outlier_overlap_jaccard cells. The binding and its power bound both ride in the artifact."""
    import pathlib
    src = pathlib.Path("infra/aws_pg/jobs/copernicus_f5.py").read_text()
    assert '"outlier_binding"' in src and '"power_bound"' in src
    assert "MASSIVE-ACTIVATION" in src
    assert "from infra.pg.gauge_rmt import" not in src, (
        "the spectral instrument must not come back")
    # matched on the IMPORT, not the bare name: the docstring names outlier_subspaces in order to
    # record which binding was wrong and why, and a name-substring test fires on its own history.
    # Third time this exact false positive has cost a red run (see also F9, X1a).


def test_only_genuine_finetunes_of_the_base_are_correlated():
    """gemma-2b is the LM ancestor and pi0-reshell is a re-shelled VLA; neither has a fine-tuning
    ‖ΔW‖ against this base, so neither may enter a correlation against ‖ΔW‖."""
    assert set(J.FT_MODELS) == {"pg1-ft-vqav2", "pg1-ft-refcoco-seg"}
    assert "gemma-2b" not in J.FT_MODELS and "pi0-reshell" not in J.FT_MODELS


def test_atlas_loader_rejects_a_duplicated_cell():
    """One (model, layer, type) must map to one overlap. A silent overwrite would make the drop
    depend on file order."""
    import unittest.mock as m
    line = json.dumps({"statistic": J.STATISTIC, "bank_id": J.BANK, "model_id": "x",
                       "layer": 0, "type": "q_proj", "value": 0.5})
    fake = type("R", (), {"returncode": 0, "stdout": line + "\n" + line, "stderr": ""})()
    with m.patch("subprocess.run", return_value=fake):
        with pytest.raises(AssertionError, match="duplicate cell"):
            J.load_atlas("s3://ignored")
