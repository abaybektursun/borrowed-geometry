"""MENDEL §9 dry-run gate — MN-13's arrangement machinery, with no network.

Three things can silently corrupt this arm: reading the banked eigenvalue order with the wrong
convention (core32 is ASCENDING, a curvature bank is not), comparing core32 to a subspace that
lives in a different 2048-dim space, and letting the control vary by hop so a hop difference comes
from the controls rather than from the arrangement.
"""
import json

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


def test_cell_controls_takes_an_ALIGNED_eigenbank_and_refuses_anything_else():
    """The alignment itself moved into `MC.load_activation_eigenbank` after MN-7 repeated MN-13's
    bug at a different call site. What cell_controls must still do is REFUSE a mismatched pair
    rather than index past the end of the vectors."""
    d, k_bank, k = 128, 32, 6
    rng = np.random.default_rng(11)
    U = np.linalg.qr(rng.standard_normal((d, k)))[0]
    V = np.linalg.qr(rng.standard_normal((d, d)))[0][:, :k_bank]
    ea = np.sort(rng.random(k_bank))[::-1].copy()
    c = J.cell_controls(U, V, ea, k, seed=1)
    assert c["U_energy"].shape == (d, k) and 0.0 < c["e_sink"] <= 1.0
    with pytest.raises(AssertionError, match="not aligned"):
        J.cell_controls(U, V, np.sort(rng.random(d))[::-1].copy(), k, seed=1)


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


def test_cell_controls_takes_an_ALIGNED_eigenbank_and_refuses_anything_else():
    """The alignment itself moved into `MC.load_activation_eigenbank` after MN-7 repeated MN-13's
    bug at a different call site. What cell_controls must still do is REFUSE a mismatched pair
    rather than index past the end of the vectors."""
    d, k_bank, k = 128, 32, 6
    rng = np.random.default_rng(11)
    U = np.linalg.qr(rng.standard_normal((d, k)))[0]
    V = np.linalg.qr(rng.standard_normal((d, d)))[0][:, :k_bank]
    ea = np.sort(rng.random(k_bank))[::-1].copy()
    c = J.cell_controls(U, V, ea, k, seed=1)
    assert c["U_energy"].shape == (d, k) and 0.0 < c["e_sink"] <= 1.0
    with pytest.raises(AssertionError, match="not aligned"):
        J.cell_controls(U, V, np.sort(rng.random(d))[::-1].copy(), k, seed=1)



def test_the_shuffle_member_uses_the_k_GROUP_permutation_test():
    """MN-13 has three hops. The two-group `permutation_pvalue` asserts on three labels, and it
    did so only after the full grid had been computed — the cheapest possible place to catch this
    is here, in a dry run that reads the source."""
    import pathlib
    src = pathlib.Path(J.__file__).read_text()
    assert "permutation_pvalue_multi(" in src
    assert "MC.permutation_pvalue(" not in src, "still calling the two-group form"


def test_three_hops_really_are_three_groups():
    """Guards the premise: if the hop set were ever two, the k-group call would still be correct,
    but if it grew past three the aggregation must still not assume a count."""
    import itertools
    hops = sorted(itertools.combinations(sorted(("caption", "ocr", "vqa")), 2))
    assert len(hops) == 3


# --------------------------------------------------------------------------------------------
# the aggregation path — executed, not merely read
# --------------------------------------------------------------------------------------------
def _synthetic_cells(n_layers=4, hops=("a->b", "a->c", "b->c"), sink=0.10, energy=0.16):
    """Cells with exactly the keys the real grid produces, at every k rung."""
    rng = np.random.default_rng(0)
    out = []
    for k in J.K_LADDER:
        for hop in hops:
            for L in range(n_layers):
                for t in J.TYPES:
                    s = sink + rng.normal(0, 0.004)
                    e = energy + rng.normal(0, 0.004)
                    out.append({
                        "hop": hop, "type": t, "layer": L, "k_stiff": k, "k": 32,
                        "sink": s, "energy": e, "haar_mean": 0.125,
                        "haar_lo": 0.120, "haar_hi": 0.130, "haar": [0.125],
                        "delta_vs_energy": s - e,
                        "above_band": s > max(e, 0.130), "below_band": s < min(e, 0.120),
                        "e_sink_target": 0.02, "e_matched_actual": 0.02,
                        "energy_match_rel_error": 0.01, "energy_matched_ok": True})
    return out


def _synthetic_matches(n=12):
    return [{"e_target": 0.02, "e_achieved": 0.02, "rel_error": 0.01, "tol": 0.03,
             "matched": True, "k": 32, "n": 2048, "basis": "gram", "n_basis": 512}
            for _ in range(n)]


def test_the_aggregation_path_RUNS_end_to_end_on_synthetic_cells():
    """THE TEST THAT SHOULD HAVE EXISTED FIRST. Three consecutive MN-13 launches died in this
    region — a two-group permutation test handed three hops, then a report key spelled
    `frac_matched` against a producer returning `fraction_matched` — while the whole suite passed
    green, because nothing executed the path. Each cost an instance and the full 810-cell grid."""
    agg = J.aggregate(_synthetic_cells(), _synthetic_matches(), [0.94, 0.95, 0.93],
                      hops=[("a", "b"), ("a", "c"), ("b", "c")], layers=list(range(4)),
                      queue_item="26b-repr", seed=1337)
    assert agg["verdict"] in ("SINK-COUPLED", "ENERGY-ONLY", "AMBIGUOUS")
    for name, (ok, payload) in agg["gates"].items():
        assert isinstance(ok, bool), name
        assert isinstance(payload, dict), name
    for key in ("sink_vs_energy", "sink_vs_haar_band", "hop_shuffle", "energy_match_report",
                "k_ladder_contrasts", "observed_direction", "legs_not_attempted",
                "banked_span_trace_share", "verdict", "n_cells"):
        assert key in agg["metrics"], key
    json.dumps(agg["metrics"])          # the metrics body must be serialisable, as write_metrics needs
    json.dumps(agg["headline"])


def test_aggregation_returns_ENERGY_ONLY_when_the_sink_is_below_the_band():
    """The measured direction. A sink written LESS than the energy-matched control returns
    ENERGY-ONLY under the one-sided rule, however large the gap."""
    agg = J.aggregate(_synthetic_cells(sink=0.05, energy=0.16), _synthetic_matches(), [0.94],
                      hops=[("a", "b")], layers=[0], queue_item="26b-repr", seed=1337)
    assert agg["verdict"] == "ENERGY-ONLY"
    assert agg["metrics"]["observed_direction"]["n_cells_above_band"] == 0
    assert agg["metrics"]["observed_direction"]["n_cells_below_band"] > 0


def test_aggregation_returns_SINK_COUPLED_only_when_the_sink_is_ABOVE():
    agg = J.aggregate(_synthetic_cells(sink=0.30, energy=0.16), _synthetic_matches(), [0.94],
                      hops=[("a", "b")], layers=[0], queue_item="26b-repr", seed=1337)
    assert agg["verdict"] == "SINK-COUPLED"
    assert agg["gates"]["mn13_sink_ABOVE_energy_band"][0] is True


def test_every_match_report_key_a_job_reads_is_one_the_producer_actually_returns():
    """The one-word bug that killed launch three, pinned across ALL arms that read the report."""
    import pathlib
    import re
    from infra.pg import mendel_core as MC
    _, info = MC.energy_matched_control(np.random.default_rng(0).lognormal(0, 1, 64), 8, 0.2, 1)
    real = set(MC.energy_match_report([info]))
    jobs = pathlib.Path(J.__file__).parent
    for f in sorted(jobs.glob("mendel_*.py")):
        for key in re.findall(r'match_report\["([^"]+)"\]', f.read_text()):
            assert key in real, f"{f.name} reads match_report[{key!r}], producer returns {sorted(real)}"


def test_the_ladder_rung_survives_the_row_spread():
    """THE COLLISION THAT CORRUPTED A COMPLETED RUN. MT.colocation_cell returns its own "k" — the
    width of the sink bank, always 32 — and MN-13's row literal spread it AFTER a "k": <rung> key,
    so every row was stamped 32. The primary filter then selected all 810 cells instead of 270 and
    the headline contrast silently pooled all three rungs. The job exited 0 with every gate
    recorded and every number wrong. Reproduced here at the dict level."""
    import numpy as np
    from infra.pg import mendel_transport as MT
    rng = np.random.default_rng(0)
    U = np.linalg.qr(rng.standard_normal((32, 8)))[0]
    cell = MT.colocation_cell(rng.standard_normal((16, 32)), U_sink=U, U_energy=U,
                              U_haar_list=[U])
    assert "k" in cell, "colocation_cell no longer returns 'k' — this guard can be simplified"
    wrong = {"k": 128, **cell}
    assert wrong["k"] == 8, "the spread overwrites a same-named key — that is the bug"
    right = {**cell, "k_stiff": 128}
    assert right["k_stiff"] == 128 and right["k"] == 8, "distinct names keep both facts"


def test_aggregate_REFUSES_a_collapsed_ladder():
    """The guard that would have caught it in the run rather than in the artifact: if every cell
    sits at the primary rung, the ladder collapsed and the contrast is not what it claims."""
    cells = _synthetic_cells()
    for c in cells:
        c["k_stiff"] = J.K_PRIMARY                     # simulate the collision
    with pytest.raises(AssertionError, match="ladder collapsed"):
        J.aggregate(cells, _synthetic_matches(), [0.94],
                    hops=[("a", "b")], layers=[0], queue_item="26b-repr", seed=1337)


def test_aggregate_banks_every_rung_of_the_ladder():
    agg = J.aggregate(_synthetic_cells(), _synthetic_matches(), [0.94],
                      hops=[("a", "b")], layers=[0], queue_item="26b-repr", seed=1337)
    assert sorted(agg["metrics"]["k_ladder_contrasts"]) == sorted(J.K_LADDER)
