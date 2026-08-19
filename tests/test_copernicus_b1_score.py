"""§14.2 dry-run gate for the CO-B1 scorer — weight-free, no network."""
import pathlib

import pytest

from infra.aws_pg.jobs import copernicus_b1_score as J

SRC = pathlib.Path("infra/aws_pg/jobs/copernicus_b1_score.py").read_text()


def _art(folds, h1, h2, haar_hi, caught_delta, sd=0.00676, mean=0.19121):
    return {
        "loo": {"folds": [{"held_out": f"r{i}", "mean_cos2": v} for i, v in enumerate(folds)],
                "mean": mean, "sd": sd,
                "carriers": [f"r{i}" for i, v in enumerate(folds)
                             if v < mean - J.JACKKNIFE_SD * sd]},
        "half_split": {"half1": {"mean_cos2": h1}, "half2": {"mean_cos2": h2}},
        "haar_band": {"lo": haar_hi * 0.9, "hi": haar_hi, "n_draws": 12},
        "positive_control": {"planted_repo": "r0",
                             "with_plant": {"mean_cos2": mean + caught_delta},
                             "plant_held_out": {"mean_cos2": mean},
                             "caught": bool(caught_delta > J.JACKKNIFE_SD * sd)},
    }


def test_positive_control_gates_instrument_i():
    """§6.3: the planted carrier 'must be caught by (i)'. A no-carrier reading from a detector that
    cannot catch a plant is not evidence of no contamination."""
    weak = _art([0.19] * 24, 0.088, 0.091, 0.002, caught_delta=0.001)
    i = J.instrument_i(weak)
    assert i["valid"] is False and i["verdict"] == "VOID-INSTRUMENT"
    strong = _art([0.19] * 24, 0.088, 0.091, 0.002, caught_delta=0.05)
    assert J.instrument_i(strong)["verdict"] == "NO-CARRIER"


def test_shortfall_factor_quantifies_how_far_short_the_detector_is():
    a = _art([0.19] * 24, 0.088, 0.091, 0.002, caught_delta=0.001)
    pc = J.instrument_i(a)["positive_control"]
    assert pc["shortfall_factor"] == pytest.approx(J.JACKKNIFE_SD * 0.00676 / 0.001, rel=1e-6)
    assert pc["shortfall_factor"] > 1.0


def test_a_real_carrier_still_fires_contamination():
    folds = [0.19] * 23 + [0.10]                      # one fold far below the floor
    a = _art(folds, 0.088, 0.091, 0.002, caught_delta=0.05)
    i = J.instrument_i(a)
    assert i["verdict"] == "CONTAMINATION" and i["carriers_rederived"] == ["r23"]
    v, _ = J.compose(i, J.instrument_iii(a), True)
    assert v == "REFUTER-FIRED"


def test_carriers_are_rederived_and_checked_against_the_record():
    """Reproducing a stored list by reading it back proves nothing."""
    a = _art([0.19] * 24, 0.088, 0.091, 0.002, caught_delta=0.05)
    i = J.instrument_i(a)
    assert i["agrees_with_record"] is True
    assert "carriers_rederived" in i and "carriers_recorded" in i


def test_half_split_is_scored_against_the_haar_band():
    a = _art([0.19] * 24, 0.088, 0.091, 0.002, caught_delta=0.05)
    iii = J.instrument_iii(a)
    assert iii["verdict"] == "STRUCTURAL"
    assert iii["margin_over_haar_hi"] == pytest.approx(0.088 / 0.002)
    b = _art([0.19] * 24, 0.0019, 0.0021, 0.002, caught_delta=0.05)
    assert J.instrument_iii(b)["verdict"] == "NOT-SEPARATED"


def test_composite_refuses_to_rest_on_an_invalidated_instrument():
    """The job's own verdict line never consults the positive control and would have banked a clean
    REFUTER-DID-NOT-FIRE while its control read False."""
    a = _art([0.19] * 24, 0.088, 0.091, 0.002, caught_delta=0.001)
    v, why = J.compose(J.instrument_i(a), J.instrument_iii(a), True)
    assert v == "REFUTER-DID-NOT-FIRE-ON-(iii)-ALONE"
    assert "VOID by its own positive control" in why
    b = _art([0.19] * 24, 0.088, 0.091, 0.002, caught_delta=0.05)
    v2, _ = J.compose(J.instrument_i(b), J.instrument_iii(b), True)
    assert v2 == "REFUTER-DID-NOT-FIRE"


def test_ambiguous_when_the_half_split_does_not_separate():
    a = _art([0.19] * 24, 0.0019, 0.0021, 0.002, caught_delta=0.001)
    v, _ = J.compose(J.instrument_i(a), J.instrument_iii(a), True)
    assert v == "AMBIGUOUS"


def test_no_partial_subsample_curve_is_recovered_from_the_log():
    assert "partial curve is recovered from the log" in SRC
    assert "SIGKILLed by its" in SRC


def test_the_measurement_job_composes_through_the_same_rule():
    """One composition in the program, not two that can drift. copernicus_b1.py used to compose
    from `carriers` and `structural` alone and would have banked a clean REFUTER-DID-NOT-FIRE off a
    detector its own positive control had invalidated."""
    b1 = pathlib.Path("infra/aws_pg/jobs/copernicus_b1.py").read_text()
    assert "from infra.aws_pg.jobs.copernicus_b1_score import compose" in b1
    assert '"valid": bool(caught)' in b1
    assert "C.REFUTER_DID_NOT_FIRE if structural else C.AMBIGUOUS" not in b1, (
        "the composition that ignores the positive control must not come back")


def test_both_paths_agree_on_the_banked_case():
    """The banked CO-B1 case: no carriers, positive control NOT caught, half-split structural."""
    i = {"verdict": "NO-CARRIER", "valid": False, "positive_control": {"caught": False}}
    iii = {"verdict": "STRUCTURAL"}
    v, _ = J.compose(i, iii, True)
    assert v == "REFUTER-DID-NOT-FIRE-ON-(iii)-ALONE"
