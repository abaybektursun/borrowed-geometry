"""MENDEL §9 dry-run gate — MN-6's LoRA machinery, with no network.

The two things that can silently corrupt this arm are the LoRA scaling (a delta computed without
alpha/r is wrong by a repo-dependent constant, which makes the corpus incomparable) and the
energy-matched control (an unmatched control turns an energy statement into a sink statement).
"""
import numpy as np
import pytest

from infra.aws_pg.jobs import mendel_mn6_lora as J


class _FakeModel:
    def __init__(self, mid):
        self.id = mid


class _FakeApi:
    def __init__(self, ids):
        self._ids = ids

    def list_models(self, **kw):
        return [_FakeModel(i) for i in self._ids]


# ---------------------------------------------------------------------------
# The census + owner dedup
# ---------------------------------------------------------------------------
def test_owner_dedup_keeps_one_per_owner_and_records_the_rest():
    """The SmolVLA census had one owner contributing 41 of 331 repos. Without a cap a single
    uploader's near-duplicate runs would carry the verdict."""
    ids = [f"prolific/run{i}" for i in range(41)] + ["alice/a", "bob/b"]
    r = J.census(_FakeApi(ids), limit=100)
    assert r["n_found"] == 43 and r["n_owners"] == 3
    assert sorted(r["kept"]) == ["alice/a", "bob/b", "prolific/run0"]
    assert len(r["rejected"]) == 40


def test_owner_cap_is_configurable_and_reported():
    ids = [f"o/r{i}" for i in range(5)]
    r = J.census(_FakeApi(ids), limit=10, max_per_owner=3)
    assert len(r["kept"]) == 3 and r["max_per_owner"] == 3


# ---------------------------------------------------------------------------
# The energy-matched control
# ---------------------------------------------------------------------------
def test_energy_matched_control_reports_whether_it_hit_its_energy_target():
    """Renamed from `..._hits_its_energy_target`, which asserted a 20% tolerance on a routine
    claiming 3% and so passed while the control was silently unmatched."""
    rng = np.random.default_rng(0)
    act = rng.lognormal(0.0, 1.0, 512)
    Q, m = J.energy_matched(act, 32, 0.25, seed=1)
    assert Q.shape == (512, 32)
    assert np.allclose(Q.T @ Q, np.eye(32), atol=1e-8)
    assert m["matched"] == (m["rel_error"] <= m["tol"]) and m["tol"] == J.E_TOL

def test_energy_matched_control_differs_from_a_plain_haar_subspace():
    """The point of the control: it concentrates on high-energy coordinates, a haar subspace does
    not. This is what makes it a STRUCTURED control rather than a second random one — and it holds
    whether or not the routine hit its tolerance, so it is asserted on the achieved energy."""
    rng = np.random.default_rng(0)
    act = rng.lognormal(0.0, 2.0, 512)
    e2 = act ** 2
    _, m = J.energy_matched(act, 32, 0.30, seed=1)
    Qh = np.linalg.qr(rng.standard_normal((512, 32)))[0]
    e_haar = float((e2[:, None] * Qh ** 2).sum() / e2.sum())
    assert m["e_achieved"] > 3 * e_haar, (m["e_achieved"], e_haar)

def test_a_delta_planted_in_the_sink_reads_above_the_energy_control():
    from infra.pg import mendel_transport as MT
    n, k = 256, 32
    dW, U = MT.planted_colocation(n=n, k=k, out_dim=64, seed=5, strength=0.81)
    rng = np.random.default_rng(6)
    haar = [np.linalg.qr(rng.standard_normal((n, k)))[0] for _ in range(6)]
    c = MT.colocation_cell(dW, U_sink=U, U_energy=haar[0], U_haar_list=haar[1:])
    assert c["sink"] == pytest.approx(0.9)
    assert c["delta_vs_energy"] > 0 and c["sink"] > c["haar_hi"]


def test_a_delta_avoiding_the_sink_reads_below_it():
    """The KILL direction must also be reachable — an arm whose instrument can only report
    'delivers' is not an instrument."""
    from infra.pg import mendel_transport as MT
    n, k = 256, 32
    dW, U = MT.planted_colocation(n=n, k=k, out_dim=64, seed=7, strength=0.0)
    rng = np.random.default_rng(8)
    haar = [np.linalg.qr(rng.standard_normal((n, k)))[0] for _ in range(6)]
    c = MT.colocation_cell(dW, U_sink=U, U_energy=haar[0], U_haar_list=haar[1:])
    assert c["sink"] < 1e-9 and c["delta_vs_energy"] < 0
