"""MENDEL §9 dry-run gate — MN-16b's horizon machinery, with no GPU and no network.

The arm's second kill clause is a comparison between a predicted horizon and a realized one. If
the two are not the SAME quantity read two ways, the comparison is meaningless, so the identity
rho(T_p) = 1/sqrt(2) is checked directly rather than trusted.
"""
import numpy as np
import pytest

from infra.aws_pg.jobs import mendel_mn16b_horizon as J


def test_the_predicted_horizon_is_exactly_where_the_suppression_reaches_one_over_root_two():
    """The identity that makes predicted and realized the same quantity. If it failed, the job
    would be reading its realized horizon off a different threshold than the law defines."""
    for dose in (2, 4, 10, 100, 10000):
        for beta2 in (0.9, 0.99, 0.999):
            tp = J.predicted_horizon(dose, beta2)
            assert abs(J.predicted_rho(tp, dose, beta2) - 1 / np.sqrt(2)) < 1e-12, (dose, beta2)


def test_the_law_reproduces_the_offline_halfs_banked_horizons():
    """Recomputed here, not transcribed: the offline half banked 109.311 / 218.622 / 457.211 at
    beta2 = 0.99 for D = 4 / 10 / 100."""
    assert abs(J.predicted_horizon(4) - 109.31100260548634) < 1e-9
    assert abs(J.predicted_horizon(10) - 218.62200521097267) < 1e-9
    assert abs(J.predicted_horizon(100) - 457.2105765533885) < 1e-9


def test_a_dose_of_one_has_no_horizon():
    with pytest.raises(AssertionError):
        J.predicted_horizon(1)


def test_realized_horizon_recovers_the_predicted_one_from_a_clean_curve():
    """THE RESOLUTION GATE. Fed the exact suppression curve the law predicts, the readout must
    return the law's own horizon — within the interpolation error, not within the tolerance the
    gate uses, or the gate would be measuring its own readout."""
    for dose in J.DOSES:
        t = np.arange(1200)
        got = J.realized_horizon(J.predicted_rho(t, dose))
        assert got is not None and abs(got - J.predicted_horizon(dose)) < 1.0, (dose, got)


def test_the_mutant_it_must_reject_a_curve_that_never_recovers():
    """The MUTANT. A seed that never decays produces a flat suppression, and the readout must
    return None (censored) rather than the last step it happened to see — a readout that reported
    a number here would report a horizon for any run long enough to end."""
    assert J.realized_horizon(np.full(2000, 0.3)) is None
    # and one that starts already recovered is horizon zero, not censored
    assert J.realized_horizon(np.full(50, 0.99)) == 0.0


def test_the_readout_is_not_fooled_by_a_LINEAR_recovery_that_crosses_at_the_same_place():
    """The law's content is not "rho rises" — it is WHERE it crosses. A linear curve crossing at a
    different step must give a different horizon, or the dose ladder could not distinguish the
    logarithmic law from a linear one, which is the whole reason the offline half demanded a
    ladder spanning a decade."""
    t = np.arange(1200)
    log_h = J.realized_horizon(J.predicted_rho(t, 100))
    lin_h = J.realized_horizon(np.clip(t / 200.0, 0, 1) * 0.9 + 0.05)
    assert abs(log_h - lin_h) > 100, (log_h, lin_h)


def test_no_verdict_token_is_claimable_and_none_is_claimed():
    """Every one of MN-16's frozen verdicts names EWC-lite or replay, so this half cannot produce
    one. A job that quietly emitted a token here would be inventing a branch at scoring time."""
    import pathlib
    from infra.pg import mendel_program as MP
    assert all("REPLAY" in v or "EWC" in v or "BOTH" in v for v in MP.arm("MN-16")["verdicts"])
    src = pathlib.Path(J.__file__).read_text()
    assert "check_verdict" not in src
    assert '"verdict": "BLOCKED-WITH-UNLOCK"' in src
