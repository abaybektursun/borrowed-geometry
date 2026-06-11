"""Weight-free truth-table tests for SAV-A §6 (sav_verdict.py) — every §1
branch incl. the pre-registered precedence (collapsed-with-qualifier),
instability, indeterminate. <2s, no model/GPU.

    python -m pytest infra/pg/tests/test_sav_verdict.py -q
"""
from __future__ import annotations

import numpy as np
import pytest

from infra.pg import sav_verdict as SV

N = 600
BASE = (np.random.default_rng(1).random(N) < 0.55).astype(float).tolist()
FLOOR = (np.random.default_rng(2).random(N) < 0.25).astype(float).tolist()


def _arr(p, seed):
    return (np.random.default_rng(seed).random(N) < p).astype(float).tolist()


def _ladders(pg1, pi0, pi05, rnd=0.25, seed0=10):
    """Build per-n arrays; p grows mildly with n toward the given 16k level."""
    def ladder(p16, s):
        return {n: _arr(0.25 + (p16 - 0.25) * (i + 1) / 4, s + i)
                for i, n in enumerate(SV.LADDER)}
    return ({"PG1": ladder(pg1, seed0), "pi0": ladder(pi0, seed0 + 10),
             "pi05": ladder(pi05, seed0 + 20)}, ladder(rnd, seed0 + 30))


def _run(pg1, pi0, pi05, dl=0.05, dp=0.05, unstable=()):
    ck, rnd = _ladders(pg1, pi0, pi05)
    sd = SV.savings_draws(ck, rnd, BASE, FLOOR, n_boot=300, seed=3)
    t = SV.family_tests(sd)
    return SV.sav_verdicts(t, delta_level=dl, delta_pair=dp, unstable_tests=unstable), t


def test_auc_log2n_constant_is_identity():
    assert SV._auc_log2n([0.4, 0.4, 0.4, 0.4], SV.LADDER) == pytest.approx(0.4)
    assert SV._auc_log2n([0.0, 1.0], (4000, 16000)) == pytest.approx(0.5)


def test_conserved_branch():
    v, t = _run(0.50, 0.50, 0.50, dp=0.30)
    assert v["VERDICT"].startswith("H_conserved")
    assert all(v["test_results"][x] == "sig" for x in ("T1_sav_PG1", "T2_sav_pi0", "T3_sav_pi05"))


def test_consumed_branch():
    v, t = _run(0.55, 0.42, 0.33, dl=0.02, dp=0.02)
    assert v["VERDICT"] == "H_consumed"
    assert v["points"]["PG1"] > v["points"]["pi0"] > v["points"]["pi05"]


def test_collapsed_with_consumed_qualifier_precedence():
    v, t = _run(0.55, 0.25, 0.25, dl=0.12)
    assert v["VERDICT"].startswith("H_collapsed")
    assert "consumed-to-floor" in v["VERDICT"]          # precedence + qualifier


def test_collapsed_plain_when_pg1_also_flat():
    v, t = _run(0.26, 0.25, 0.25, dl=0.12)
    assert v["VERDICT"].startswith("H_collapsed")
    assert "qualifier" not in v["VERDICT"]


def test_indeterminate_when_nonmonotone():
    v, t = _run(0.40, 0.25, 0.45, dl=0.01, dp=0.01)     # dip then rise: no branch fits
    assert v["VERDICT"] == "indeterminate"


def test_instability_overrides():
    v, t = _run(0.55, 0.42, 0.33, unstable=("T6_droptotal",))
    assert v["VERDICT"] == "non-result (instability)"


def test_family_must_match():
    with pytest.raises(AssertionError):
        SV.sav_verdicts({"T1_sav_PG1": {}}, 0.1, 0.1)


def test_t5_reported_regardless():
    v, t = _run(0.55, 0.42, 0.33, dl=0.02, dp=0.02)
    assert "pi0_vs_pi05_T5" in v and "ci95" in v["pi0_vs_pi05_T5"]


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-q"]))
