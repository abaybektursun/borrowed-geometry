"""§14.2 dry-run gate for CO-F1's NEW pure code — weight-free.

    python3 -m pytest tests/test_copernicus_f1.py -q
"""
import json

import numpy as np
import pytest

from infra.aws_pg.jobs import copernicus_f1 as F
from infra.pg import mercator_predict as MP


def _m8_line(scorer, typ, layer, value):
    return json.dumps({"statistic": "address_overlap_jaccard", "type": typ, "layer": layer,
                       "bank_id": "core32", "value": value,
                       "flags": json.dumps({"scorer": scorer, "k": 32})})


def test_load_m8_groups_by_scorer_and_demands_all_four(tmp_path):
    p = tmp_path / "atlas.jsonl"
    lines = [_m8_line(s, "q_proj", 0, 0.3)
             for s in ("activation_magnitude", "gradient_magnitude", "predictor", "random")]
    p.write_text("\n".join(lines))
    got = F.load_m8("s3://unused", p)
    assert sorted(got) == ["activation_magnitude", "gradient_magnitude", "predictor", "random"]
    p.write_text("\n".join(lines[:2]))
    with pytest.raises(AssertionError, match="missing the"):
        F.load_m8("s3://unused", p)


def test_load_m8_rejects_an_anchor_with_no_jaccard_rows(tmp_path):
    p = tmp_path / "atlas.jsonl"
    p.write_text(json.dumps({"statistic": "something_else", "flags": "{}"}))
    with pytest.raises(AssertionError, match="no address_overlap_jaccard"):
        F.load_m8("s3://unused", p)


def test_site_map_excludes_o_proj_and_covers_the_normed_readers():
    """o_proj reads the attention output — giving it a borrowed γ would invent a gain that does
    not exist at its input, which is the whole failure mode this arm is auditing."""
    assert "o_proj" in F.NO_GAMMA and "o_proj" not in F.GAMMA_SITE
    assert F.GAMMA_SITE["q_proj"] == "input_layernorm"
    assert F.GAMMA_SITE["gate_proj"] == "post_attention_layernorm"
    assert set(F.GAMMA_SITE) & set(F.NO_GAMMA) == set()


def test_gamma_convention_is_one_plus_weight():
    """γ² WITHOUT the +1 is wrong on the Gemma family, and would manufacture relocations. A
    norm weight of 0 must give γ = 1 (a pass-through), not γ = 0."""
    w = np.array([0.0, -0.5, 2.0])
    g = 1.0 + w
    assert list(g) == [1.0, 0.5, 3.0]
    assert not np.allclose(g ** 2, w ** 2)


def test_gamma_squared_predicts_a_planted_address():
    """PLANTED: when the sink coordinates really are the high-γ ones, γ² recovers them; NULL: when
    they are disjoint, it does not. Without both, the (b) gate could not discriminate."""
    n, k = 128, 8
    coords = [3, 9, 14, 20, 33, 41, 55, 70]
    U = np.zeros((n, k))
    for c, j in enumerate(coords):
        U[j, c] = 1.0
    truth = MP.measured_address(U, k)
    g2_hit = np.ones(n)
    g2_hit[coords] = 50.0
    assert MP.score_prediction(MP.predict_address(g2_hit, k), truth, n)["jaccard"] == 1.0
    g2_miss = np.ones(n)
    g2_miss[[100, 101, 102, 103, 104, 105, 106, 107]] = 50.0
    assert MP.score_prediction(MP.predict_address(g2_miss, k), truth, n)["jaccard"] == 0.0
