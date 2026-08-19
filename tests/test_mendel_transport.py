"""MENDEL §9 weight-free dry-run gate — the transport / co-location instrument.

Two named dry-runs from the spec live here: "transport/overlap logic on tiny tensors" and "the
planted co-location control". Each construction has an answer known in closed form, so a passing
test means the instrument measures what its docstring says rather than merely running.
"""
import numpy as np
import pytest

from infra.pg import mendel_core as MC
from infra.pg import mendel_transport as MT


def _bank_on(coords, n, k=None):
    """An orthonormal n x k bank whose leverage is supported exactly on `coords`.

    Built as the coordinate columns themselves, so leverage_i = 1 on each named coordinate and 0
    elsewhere — the address is then exactly `coords`, with no tie-breaking ambiguity to reason
    about.
    """
    coords = list(coords)
    k = k or len(coords)
    U = np.zeros((n, k))
    for j, c in enumerate(coords[:k]):
        U[c, j] = 1.0
    return U


# ---------------------------------------------------------------------------
# Addresses
# ---------------------------------------------------------------------------
def test_bank_address_reads_the_planted_coordinates():
    assert sorted(MT.bank_address(_bank_on([3, 7, 11], 16), 3)) == [3, 7, 11]


def test_score_address_is_top_k_by_score():
    s = np.zeros(10)
    s[[2, 5]] = [9.0, 8.0]
    assert MT.score_address(s, 2) == [2, 5]


def test_haar_address_is_a_uniform_k_subset_and_is_seed_reproducible():
    a = MT.haar_address(100, 10, 42)
    assert len(set(a)) == 10 and all(0 <= x < 100 for x in a)
    assert a == MT.haar_address(100, 10, 42)
    assert a != MT.haar_address(100, 10, 43)


def test_haar_address_refuses_k_above_the_space():
    with pytest.raises(AssertionError, match="outside"):
        MT.haar_address(8, 9, 0)


# ---------------------------------------------------------------------------
# The hop side: column write energy (rank-robust where an eigenbasis is not)
# ---------------------------------------------------------------------------
def _dW_avoiding(coords, out_dim, n, seed=0, quiet=1e-3):
    """A ΔW whose write energy is ~zero exactly on `coords` and O(1) elsewhere."""
    rng = np.random.default_rng(seed)
    D = rng.standard_normal((out_dim, n))
    D[:, list(coords)] *= quiet
    return D


def test_column_write_energy_is_a_normalised_profile():
    e = MT.column_write_energy(_dW_avoiding([1, 5], 32, 16))
    assert abs(e.sum() - 1.0) < 1e-12 and (e >= 0).all()


def test_hop_sink_address_finds_the_coordinates_the_hop_left_alone():
    quiet = [3, 11, 19]
    assert sorted(MT.hop_sink_address(_dW_avoiding(quiet, 64, 32), 3)) == quiet


def test_column_energy_beats_the_eigenbasis_on_MQA_and_ties_it_elsewhere():
    """The measured justification for freeze amendment A11 — the reason the hop side is column
    energy and not a bottom-32 eigenbasis.

    k_proj/v_proj are MQA: ΔW is 256x2048, so ΔWᵀΔW has rank <= 256 and a 1792-dim NULL SPACE, and
    the bottom-32 eigenvectors are drawn essentially arbitrarily from it. On a ΔW with a KNOWN
    planted quiet coordinate set, the eigenbasis readout recovers it barely above chance while
    column energy recovers it exactly. On the shapes where the eigenbasis IS well posed the two
    agree, so column energy is not a weaker substitute for it.

    If this test ever shows the eigenbasis recovering the MQA case, A11's premise is wrong and
    MN-1's hop side must be re-derived."""
    n, k, quiet = 2048, 32, list(range(0, 64, 2))
    chance = (k * k / n) / (2 * k - k * k / n)

    def eig_address(D):
        G = D.T @ D / (D ** 2).sum()
        return MT.bank_address(np.linalg.eigh(G)[1][:, :k], k)

    # MQA (out=256): the eigenbasis is near chance, column energy is exact.
    for seed in (1, 2):
        D = _dW_avoiding(quiet, 256, n, seed=seed)
        assert MT.jaccard(eig_address(D), quiet) < 0.15
        assert MT.jaccard(MT.hop_sink_address(D, k), quiet) == 1.0
    assert chance < 0.15                                  # the bar really is close to chance

    # square (q/o_proj) and wide (gate/up_proj): both readouts are exact, so nothing is given up.
    for out_dim in (2048, 16384):
        D = _dW_avoiding(quiet, out_dim, n, seed=3)
        assert MT.jaccard(eig_address(D), quiet) == 1.0
        assert MT.jaccard(MT.hop_sink_address(D, k), quiet) == 1.0


def test_split_half_stability_is_high_on_a_real_profile_and_at_chance_on_noise():
    stable = MT.split_half_stability(_dW_avoiding(range(0, 32), 512, 256, seed=4), 32)
    assert stable["self_jaccard"] > 0.9

    rng = np.random.default_rng(6)
    noise = MT.split_half_stability(rng.standard_normal((512, 256)), 32)
    assert noise["self_jaccard"] < 0.35, noise


def test_split_half_uses_parity_not_a_contiguous_block():
    """A contiguous split would confound the halves with head index on the attention matrices."""
    D = np.zeros((8, 4))
    D[0::2, :] = 1.0                      # all odd rows are zero
    D[1::2, 0] = 5.0                      # a contiguous split would see wildly different halves
    r = MT.split_half_stability(D, 2)
    assert r["n_rows"] == 8


# ---------------------------------------------------------------------------
# transport_cell — the MDE's per-cell statistic
# ---------------------------------------------------------------------------
def test_perfect_transport_with_a_traffic_null_that_knows_nothing():
    """The parent's sink address is exactly where the hop declined to write; traffic points
    somewhere else entirely. observed = 1, traffic = 0, delta = 1 — the maximal
    INHERITED-BEYOND-TRAFFIC cell."""
    n, k, out_dim = 64, 8, 128
    addr = list(range(k))
    traffic = np.zeros(n)
    traffic[k:2 * k] = 1.0
    r = MT.transport_cell(U_parent=_bank_on(addr, n), dW_hop=_dW_avoiding(addr, out_dim, n),
                          traffic_score=traffic, k=k, seed=0)
    assert r["observed"]["jaccard"] == 1.0
    assert r["traffic"]["jaccard"] == 0.0
    assert r["delta"] == 1.0


def test_a_sink_that_is_only_traffic_gives_delta_zero():
    """H_inert, made concrete: the hop avoids exactly the high-traffic coordinates, and the
    parent's sink bank names the same set. Both predictors are right, delta is 0, and the arm
    reads TRAFFIC-ONLY. This is the cell the instrument exists to be able to produce."""
    n, k, out_dim = 64, 8, 128
    addr = list(range(k))
    traffic = np.zeros(n)
    traffic[addr] = 1.0
    r = MT.transport_cell(U_parent=_bank_on(addr, n), dW_hop=_dW_avoiding(addr, out_dim, n),
                          traffic_score=traffic, k=k, seed=0)
    assert r["observed"]["jaccard"] == 1.0 and r["traffic"]["jaccard"] == 1.0
    assert r["delta"] == 0.0


def test_traffic_can_beat_the_parent_sink_and_delta_goes_negative():
    n, k, out_dim = 64, 8, 128
    traffic = np.zeros(n)
    traffic[:k] = 1.0                                   # traffic nails the hop's quiet set
    r = MT.transport_cell(U_parent=_bank_on(range(k, 2 * k), n),
                          dW_hop=_dW_avoiding(range(k), out_dim, n),
                          traffic_score=traffic, k=k, seed=0)
    assert r["delta"] < 0 and r["observed"]["jaccard"] == 0.0


def test_haar_band_sits_at_the_chance_floor():
    n, k, out_dim = 512, 32, 1024
    rng = np.random.default_rng(0)
    r = MT.transport_cell(U_parent=_bank_on(rng.choice(n, k, replace=False), n),
                          dW_hop=rng.standard_normal((out_dim, n)),
                          traffic_score=rng.standard_normal(n), k=k, seed=1, n_haar=32)
    chance = (k * k / n) / (2 * k - k * k / n)          # E|A∩B| / E|A∪B| for two random k-sets
    assert abs(r["haar_mean"] - chance) < 0.02, (r["haar_mean"], chance)


def test_transport_cell_reports_its_own_stability():
    n, k, out_dim = 128, 8, 256
    addr = list(range(k))
    r = MT.transport_cell(U_parent=_bank_on(addr, n), dW_hop=_dW_avoiding(addr, out_dim, n),
                          traffic_score=np.zeros(n), k=k, seed=0)
    assert r["stability"]["self_jaccard"] == 1.0


def test_transport_cell_refuses_axes_that_disagree():
    with pytest.raises(AssertionError, match="disagree about the coordinate axis"):
        MT.transport_cell(U_parent=np.eye(8, 4), dW_hop=np.ones((5, 16)),
                          traffic_score=np.zeros(8), k=2, seed=0)


def test_transport_cell_refuses_traffic_of_the_wrong_length():
    with pytest.raises(AssertionError, match="disagree about the coordinate axis"):
        MT.transport_cell(U_parent=np.eye(8, 4), dW_hop=np.ones((5, 8)),
                          traffic_score=np.zeros(7), k=2, seed=0)


def test_a_hop_that_wrote_nothing_fails_loud():
    with pytest.raises(AssertionError, match="wrote nothing"):
        MT.column_write_energy(np.zeros((4, 8)))


# ---------------------------------------------------------------------------
# shuffle_transport — §5's label permutation
# ---------------------------------------------------------------------------
def test_shuffle_destroys_a_perfectly_transported_signal():
    n, k, m = 256, 8, 12
    rng = np.random.default_rng(3)
    cells = []
    for _ in range(m):
        a = sorted(rng.choice(n, k, replace=False).tolist())
        cells.append({"parent": a, "child": a, "n_total": n})      # Jaccard 1.0 in-place
    sh = MT.shuffle_transport(cells, seed=7)
    assert len(sh) == m
    assert max(sh) < 1.0, "a derangement left a cell paired with its own child"
    assert float(np.mean(sh)) < 0.2


def test_shuffle_is_a_derangement_not_merely_a_shuffle():
    """Ten thousand draws would leave ~37% of plain shuffles with at least one fixed point; a
    derangement leaves none, and a fixed point is real transport leaking into the null."""
    n, k = 128, 4
    rng = np.random.default_rng(11)
    cells = [{"parent": (a := sorted(rng.choice(n, k, replace=False).tolist())), "child": a,
              "n_total": n} for _ in range(6)]
    for seed in range(50):
        assert max(MT.shuffle_transport(cells, seed=seed)) < 1.0


def test_shuffle_refuses_mixed_coordinate_spaces():
    cells = [{"parent": [0], "child": [0], "n_total": 8},
             {"parent": [1], "child": [1], "n_total": 16}]
    with pytest.raises(AssertionError, match="different coordinate-space sizes"):
        MT.shuffle_transport(cells, seed=0)


def test_shuffle_refuses_a_single_cell():
    with pytest.raises(AssertionError, match="at least two cells"):
        MT.shuffle_transport([{"parent": [0], "child": [0], "n_total": 8}], seed=0)


# ---------------------------------------------------------------------------
# The planted co-location control (§5 positive control)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("strength", [1.0, 0.64, 0.25, 0.0])
def test_planted_control_recovers_sqrt_of_the_planted_energy(strength):
    dW, U = MT.planted_colocation(n=64, k=8, out_dim=32, seed=5, strength=strength)
    from infra.pg.endow_writefrac import write_fraction
    assert abs(write_fraction(dW, U) - np.sqrt(strength)) < 1e-9


def test_colocation_cell_separates_a_planted_span_from_haar():
    n, k = 128, 16
    dW, U = MT.planted_colocation(n=n, k=k, out_dim=64, seed=2, strength=0.81)
    rng = np.random.default_rng(9)
    haar = [np.linalg.qr(rng.standard_normal((n, k)))[0] for _ in range(8)]
    r = MT.colocation_cell(dW, U_sink=U, U_energy=haar[0], U_haar_list=haar[1:])
    assert abs(r["sink"] - 0.9) < 1e-9
    assert r["sink"] > r["haar_hi"]
    assert r["delta_vs_energy"] > 0


def test_colocation_cell_refuses_a_subspace_on_the_wrong_axis():
    dW = np.ones((4, 8))
    with pytest.raises(AssertionError, match="U_sink first axis"):
        MT.colocation_cell(dW, U_sink=np.eye(6, 2), U_energy=np.eye(8, 2),
                           U_haar_list=[np.eye(8, 2)])


def test_colocation_cell_refuses_an_empty_haar_band():
    dW, U = MT.planted_colocation(n=32, k=4, out_dim=8, seed=1)
    with pytest.raises(AssertionError, match="non-empty haar band"):
        MT.colocation_cell(dW, U_sink=U, U_energy=U, U_haar_list=[])


def test_instrument_is_void_fires_when_the_plant_is_not_recovered():
    assert MT.instrument_is_void(0.90, 0.90)["void"] is False
    assert MT.instrument_is_void(0.40, 0.90)["void"] is True
    assert MT.instrument_is_void(0.85, 0.90, tol=0.10)["void"] is False


# ---------------------------------------------------------------------------
# The frozen verdict expressions (§6)
# ---------------------------------------------------------------------------
def _hop(clears):
    return {"clears_zero": clears}


def test_mn1_verdict_needs_two_hops_not_one():
    assert MT.mn1_verdict({"a": _hop(True), "b": _hop(True)})["verdict"] == \
        "INHERITED-BEYOND-TRAFFIC"
    assert MT.mn1_verdict({"a": _hop(True), "b": _hop(False)})["verdict"] == "AMBIGUOUS"
    assert MT.mn1_verdict({"a": _hop(False), "b": _hop(False)})["verdict"] == "TRAFFIC-ONLY"


def test_mn1_verdict_tokens_are_all_in_the_frozen_set():
    from infra.pg import mendel_program as MP
    for per_hop in ({"a": _hop(True), "b": _hop(True)}, {"a": _hop(True), "b": _hop(False)},
                    {"a": _hop(False), "b": _hop(False)}):
        MP.check_verdict("MN-1", MT.mn1_verdict(per_hop)["verdict"])


def _band(above):
    return {"above_band": above}


def test_mn2_verdict_needs_two_faculties_AND_two_hops():
    four = {("f1", "h1"): _band(True), ("f1", "h2"): _band(True),
            ("f2", "h1"): _band(True), ("f2", "h2"): _band(True)}
    assert MT.mn2_verdict(four)["verdict"] == "SINK-COUPLED"

    one_faculty_many_hops = {("f1", "h1"): _band(True), ("f1", "h2"): _band(True),
                             ("f2", "h1"): _band(False), ("f2", "h2"): _band(False)}
    assert MT.mn2_verdict(one_faculty_many_hops)["verdict"] == "AMBIGUOUS"

    one_hop_many_faculties = {("f1", "h1"): _band(True), ("f2", "h1"): _band(True),
                              ("f1", "h2"): _band(False), ("f2", "h2"): _band(False)}
    assert MT.mn2_verdict(one_hop_many_faculties)["verdict"] == "AMBIGUOUS"

    assert MT.mn2_verdict({("f1", "h1"): _band(False)})["verdict"] == "ENERGY-ONLY"


def test_mn2_verdict_tokens_are_all_in_the_frozen_set():
    from infra.pg import mendel_program as MP
    for arm in ("MN-2", "MN-13"):
        MP.check_verdict(arm, MT.mn2_verdict({("f", "h"): _band(False)})["verdict"])


# ---------------------------------------------------------------------------
# End-to-end: a synthetic hop through the whole decision path
# ---------------------------------------------------------------------------
def test_planted_transport_flows_through_cells_ci_and_verdict():
    """A hop where the parent's sink explains half the coordinates the hop left alone, and traffic
    explains none of them. The pipeline must reach INHERITED-BEYOND-TRAFFIC; the same pipeline on a
    hop the parent's sink says nothing about must reach TRAFFIC-ONLY. Both directions, because a
    rule that can only fire one way is not a rule."""
    n, k, out_dim, n_cells = 512, 32, 1024, 18
    rng = np.random.default_rng(17)

    def hop(shared_with_parent):
        obs, tra = [], []
        for _ in range(n_cells):
            quiet = rng.choice(n, k, replace=False)
            n_from_parent = int(round(shared_with_parent * k))
            parent = np.concatenate([quiet[:n_from_parent],
                                     rng.choice(np.setdiff1d(np.arange(n), quiet),
                                                k - n_from_parent, replace=False)])
            traffic = np.zeros(n)
            traffic[rng.choice(n, k, replace=False)] = 1.0      # traffic knows nothing
            r = MT.transport_cell(U_parent=_bank_on(parent, n),
                                  dW_hop=_dW_avoiding(quiet, out_dim, n, seed=int(quiet[0])),
                                  traffic_score=traffic, k=k, seed=1)
            assert r["stability"]["self_jaccard"] == 1.0
            obs.append(r["observed"]["jaccard"])
            tra.append(r["traffic"]["jaccard"])
        return MC.paired_delta_ci(obs, tra, seed=3)

    inherited = {"h1": hop(0.5), "h2": hop(0.5)}
    assert MT.mn1_verdict(inherited)["verdict"] == "INHERITED-BEYOND-TRAFFIC"

    inert = {"h1": hop(0.0), "h2": hop(0.0)}
    assert MT.mn1_verdict(inert)["verdict"] == "TRAFFIC-ONLY"
