"""MENDEL §9 dry-run gate — MN-13's arrangement machinery, with no network.

Three things can silently corrupt this arm: reading the banked eigenvalue order with the wrong
convention (core32 is ASCENDING, a curvature bank is not), comparing core32 to a subspace that
lives in a different 2048-dim space, and letting the control vary by hop so a hop difference comes
from the controls rather than from the arrangement.
"""
import numpy as np
import pytest

from infra.aws_pg.jobs import mendel_mn13_arrangement as J
from infra.pg import humboldt_core as H


def _bank(d=64, seed=0):
    rng = np.random.default_rng(seed)
    Q = np.linalg.qr(rng.standard_normal((d, d)))[0]
    return Q, rng


def test_stiff_projector_takes_the_TOP_eigenvalues_whatever_order_they_are_banked_in():
    """core32 is banked ASCENDING (it is the bottom of a Gram) and a curvature bank is not, so the
    order is imposed rather than inherited. Reading one convention with the other's assumption is
    the class of error that produced this program's retracted results."""
    import torch
    d, k = 64, 8
    Q, _ = _bank(d)
    ev = np.arange(1.0, d + 1.0)                       # ascending
    P_asc = J.stiff_projector(torch.from_numpy(Q), torch.from_numpy(ev), k)
    # same bank, eigenpairs presented in the reverse (descending) order
    P_desc = J.stiff_projector(torch.from_numpy(Q[:, ::-1].copy()),
                               torch.from_numpy(ev[::-1].copy()), k)
    assert np.allclose(P_asc, P_desc, atol=1e-12)
    # and it really is the TOP block: the span is the last k columns of the ascending bank
    top = Q[:, -k:]
    assert np.allclose(P_asc, top @ top.T, atol=1e-12)


def test_stiff_projector_is_an_idempotent_rank_k_projector():
    import torch
    d, k = 64, 8
    Q, rng = _bank(d, 1)
    P = J.stiff_projector(torch.from_numpy(Q), torch.from_numpy(rng.random(d)), k)
    assert np.allclose(P @ P, P, atol=1e-10)
    assert np.allclose(P, P.T, atol=1e-12)
    assert abs(np.trace(P) - k) < 1e-9


def test_a_planted_in_sink_arrangement_change_reads_as_in_sink():
    """The instrument's positive control at this arm's own object: an arrangement change confined
    to the sink coordinates must score far above one spread over all of them."""
    d, k = 64, 8
    rng = np.random.default_rng(2)
    U = np.zeros((d, k))
    U[:k, :] = np.eye(k)                                # sink = the first k coordinates
    V, ea = np.eye(d), np.linspace(10.0, 1.0, d)
    ctrl = J.cell_controls(U, V, ea, k, seed=3)
    planted = np.zeros((d, d))
    planted[:k, :k] = rng.standard_normal((k, k))       # change lives entirely in the sink
    spread = rng.standard_normal((d, d))
    assert J.hop_cell(planted, U, ctrl)["sink"] > 0.99
    assert J.hop_cell(spread, U, ctrl)["sink"] < 0.5


def test_cell_controls_impose_the_eigenvalue_order_rather_than_trusting_it():
    """core32 is banked ascending and eigenbanks descending; reading one with the other's
    assumption matches the control to the flattest directions instead of the sharpest."""
    d, k = 48, 6
    rng = np.random.default_rng(7)
    U = np.linalg.qr(rng.standard_normal((d, k)))[0]
    V = np.linalg.qr(rng.standard_normal((d, d)))[0]
    ea = np.linspace(9.0, 1.0, d)
    desc = J.cell_controls(U, V, ea, k, seed=2)
    asc = J.cell_controls(U, V[:, ::-1].copy(), ea[::-1].copy(), k, seed=2)
    assert np.allclose(desc["U_energy"], asc["U_energy"])
    assert abs(desc["e_sink"] - asc["e_sink"]) < 1e-12


def test_controls_do_not_depend_on_the_hop():
    """Two hops scored on the same cell must see the SAME control, or a hop-to-hop difference
    could be the controls moving rather than the arrangement."""
    d, k = 48, 6
    rng = np.random.default_rng(4)
    U = np.linalg.qr(rng.standard_normal((d, k)))[0]
    V = np.linalg.qr(rng.standard_normal((d, d)))[0]
    ea = np.linspace(5.0, 0.5, d)
    a = J.cell_controls(U, V, ea, k, seed=11)
    b = J.cell_controls(U, V, ea, k, seed=11)
    assert np.allclose(a["U_energy"], b["U_energy"])
    assert all(np.allclose(x, y) for x, y in zip(a["haar"], b["haar"]))
    assert a["e_sink"] == b["e_sink"]


def test_o_proj_is_excluded_because_its_input_is_not_the_residual_stream():
    """`H.TYPES_RESID` means 2048-INPUT, not residual-input, and includes o_proj — whose input is
    the concatenated attention-head output. That space is also 2048-dimensional here, so every
    shape assertion would pass while the comparison is between different spaces."""
    assert "o_proj" in H.TYPES_RESID and "o_proj" not in J.TYPES
    assert "down_proj" not in J.TYPES
    assert set(J.TYPES) == {"q_proj", "k_proj", "v_proj", "gate_proj", "up_proj"}


def test_the_blocked_legs_are_named_in_the_job_and_not_silently_dropped():
    """A program that drops its unrun legs reads as a completed one. Both blocked legs must be
    named in the source with WHICH gate blocks them, and the LATLOC leg must not be attributed to
    MN-10 — it is blocked by grain and by the generation firewall."""
    src = __import__("pathlib").Path(J.__file__).read_text()
    assert "repaired_bures_arrangement" in src and "MN-10 NO-VARIANT-PASSES" in src
    assert "latloc_L16_of_26_locus" in src and "NOT by MN-10" in src


def test_k_ladder_keeps_the_primary_at_core32s_width():
    assert J.K_PRIMARY == 32 and J.K_PRIMARY in J.K_LADDER and len(J.K_LADDER) >= 3


def test_the_frozen_rule_is_ONE_SIDED_in_both_mirrored_arms():
    """MN-2's spec rule reads "SINK-COUPLED iff sink fraction EXCEEDS the energy-matched band", and
    the roster says MN-13 mirrors it. Both jobs briefly scored it TWO-sided, which would have
    called SINK-COUPLED on a sink written LESS than the control — a rule the spec does not license
    and no freeze amendment adds. Pinned in the source of both, because the inversion is invisible
    in any output: it changes only which token a number maps to."""
    import pathlib
    from infra.aws_pg.jobs import mendel_ft_family as F
    for mod in (J, F):
        src = pathlib.Path(mod.__file__).read_text()
        assert 'paired["ci_lo"] > 0' in src, f"{mod.__name__} does not require the sink ABOVE"
        assert 'paired["ci_hi"] < 0 and beats' not in src, f"{mod.__name__} still scores two-sided"
        assert "observed_direction" in src, f"{mod.__name__} drops the direction description"
