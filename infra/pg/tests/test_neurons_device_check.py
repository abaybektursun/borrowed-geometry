"""Fixture test for the device check: two synthetic harvest dirs that differ by known amounts."""
import json

import numpy as np
import pytest

from infra.pg import neurons_device_check as DC

POLES = ["L00N0+", "L00N1-", "L01N2+", "L01N0-"]
E = 50


def write_dir(root, a, q999, max_abs, tok, positions, sha="s" * 64):
    (root / "poles").mkdir(parents=True)
    (root / "stats").mkdir()
    (root / "topk").mkdir()
    (root / "manifest.json").write_text(json.dumps({"tokens_sha256": sha, "n_tokens_scored": 1000,
                                                    "branch": "stage1-step1000000", "device_name": root.name}))
    (root / "poles" / "poles.json").write_text(json.dumps(POLES))
    np.savez(root / "poles" / "positions.npz", tok=positions)
    np.savez(root / "poles" / "exemplar_a.npz", a=a, g=a, u=a)
    for lyr in (0, 1):
        np.savez(root / "stats" / f"layer_{lyr:02d}.npz", q999=q999[lyr], max_abs=max_abs[lyr])
        np.savez(root / "topk" / f"layer_{lyr:02d}.npz", tok=tok[lyr])


def fixture_arrays():
    mag = 1 + 0.01 * np.arange(E)                                # |a| 1.00..1.49, median 1.245
    a = np.stack([s * mag for s in (1, -1, 1, -1)]).astype(np.float32)
    q999 = {lyr: np.ones((3, 2), np.float32) for lyr in (0, 1)}
    max_abs = {lyr: np.full((3, 2), 2.0, np.float32) for lyr in (0, 1)}
    q999[0][1, 1] = 1.30                                         # L00N1-: median 1.245 < 1.30, absent on A
    max_abs[1][2, 0] = 4.0                                       # L01N2+: 0.3 * 4.0 = 1.2 <= 1.245, present on A
    tok = {lyr: np.arange(3 * 2 * E).reshape(3, 2, E) + 1000 * lyr for lyr in (0, 1)}
    positions = np.arange(len(POLES) * E).reshape(len(POLES), E) * 7 + 1
    return a, q999, max_abs, tok, positions


def test_known_differences_give_the_expected_flips(tmp_path):
    a, q999, max_abs, tok, pos = fixture_arrays()
    write_dir(tmp_path / "blackwell", a, q999, max_abs, tok, pos)
    b = a.copy()
    b[0] *= 1.1                                                  # L00N0+: stays present (q999 1.0)
    b[1] *= 1.1                                                  # L00N1-: median 1.3695 >= 1.30, percentile flips
    b[3, :5] *= -1                                               # L01N0-: five sign flips, |a| unchanged
    max_abs_b = {k: v.copy() for k, v in max_abs.items()}
    max_abs_b[1][2, 0] = 4.5                                     # L01N2+: 0.3 * 4.5 = 1.35 > 1.245, raw-ratio flips
    tok_b = {k: v.copy() for k, v in tok.items()}
    tok_b[0][0, 0, :6] = 900_000 + np.arange(6)                  # L00N0+: 6 of its top-20 replaced -> overlap 14
    write_dir(tmp_path / "l40s", b, q999, max_abs_b, tok_b, pos)

    r = DC.main(["--a", str(tmp_path / "blackwell"), "--b", str(tmp_path / "l40s"),
                 "--poles", str(write_poles(tmp_path)), "--out", str(tmp_path / "report.json")])
    assert json.loads((tmp_path / "report.json").read_text())["n_poles"] == 4
    assert r["presence"]["percentile"]["flipped"] == ["L00N1-"]
    assert r["presence"]["raw_ratio"]["flipped"] == ["L01N2+"]
    assert r["presence"]["percentile"]["present_A"] == 3 and r["presence"]["percentile"]["present_B"] == 4
    e = r["exemplar_a"]
    assert e["n_entries"] == 200 and e["sign_differs_share"] == pytest.approx(5 / 200)
    assert e["rel_diff"]["median"] == pytest.approx(0.1 / 1.1, rel=1e-5)    # 95 zeros, 100 at 0.1/1.1, 5 at 2
    assert e["rel_diff"]["max"] == pytest.approx(2.0)
    assert r["stats"]["max_abs_rel_diff"]["max"] == pytest.approx(0.5 / 4.5, rel=1e-6)
    assert r["stats"]["q999_rel_diff"]["max"] == 0
    assert r["topk_top20"]["below"] == [{"pole": "L00N0+", "overlap": 14}]
    assert r["topk_top20"]["overlap_median"] == 20 and r["topk_top20"]["share_below_15"] == 0.25


def write_poles(tmp_path):
    p = tmp_path / "grid_poles.json"
    p.write_text(json.dumps(POLES))
    return p


def test_different_exemplar_columns_fail_loudly(tmp_path):
    a, q999, max_abs, tok, pos = fixture_arrays()
    write_dir(tmp_path / "x", a, q999, max_abs, tok, pos)
    write_dir(tmp_path / "y", a, q999, max_abs, tok, pos + 1)
    with pytest.raises(AssertionError, match="positions.npz differs"):
        DC.compare(tmp_path / "x", tmp_path / "y", POLES)
    write_dir(tmp_path / "z", a, q999, max_abs, tok, pos, sha="t" * 64)
    with pytest.raises(AssertionError, match="tokens_sha256 differs"):
        DC.compare(tmp_path / "x", tmp_path / "z", POLES)
