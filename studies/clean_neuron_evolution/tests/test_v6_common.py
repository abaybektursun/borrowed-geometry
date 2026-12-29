"""CPU unit tests for `v6_common.py` — including explicit failure-branch tests for every gate."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from studies.clean_neuron_evolution.v6_physics.v6_common import (
    assert_parity_gate,
    atomic_write_json,
    classify_write_match_gate,
    compute_dependency_fingerprint,
    exact_mcnemar_pvalue,
    generate_haar_orthogonal_fp64_to_fp32,
    is_numeric_equal,
    kl_div_from_logits_fp64,
    load_verified_cache,
    paired_bootstrap_diff,
    parse_gsm8k_completion,
    post_rmsnorm_write_sq_from_6scalars,
    solve_scale_nonmonotone,
    wilson_ci,
)


def test_dependency_fingerprint_and_stale_cache_rejection(tmp_path: Path) -> None:
    dep = tmp_path / "dep.py"
    dep.write_text("x = 1\n", encoding="utf-8")
    fp1 = compute_dependency_fingerprint({"a": 1, "b": 2}, [dep], {"tok": "abc"})
    fp2 = compute_dependency_fingerprint({"b": 2, "a": 1}, [dep], {"tok": "abc"})
    assert fp1["run_fingerprint"] == fp2["run_fingerprint"]

    cache_path = tmp_path / "shard.json"
    atomic_write_json(
        cache_path,
        {
            "run_fingerprint": fp1["run_fingerprint"],
            "run_fingerprint_full": fp1["run_fingerprint_full"],
            "val": 42,
        },
    )
    loaded = load_verified_cache(cache_path, fp1["run_fingerprint"], fp1["run_fingerprint_full"])
    assert loaded is not None and loaded["val"] == 42

    # Mutate dependency file -> fingerprint changes -> cache MUST fail loudly!
    dep.write_text("x = 2\n", encoding="utf-8")
    fp3 = compute_dependency_fingerprint({"a": 1, "b": 2}, [dep], {"tok": "abc"})
    assert fp3["run_fingerprint"] != fp1["run_fingerprint"]
    with pytest.raises(ValueError, match="Stale/mismatched cache"):
        load_verified_cache(cache_path, fp3["run_fingerprint"], fp3["run_fingerprint_full"])

    # With force=True it returns None cleanly
    assert load_verified_cache(cache_path, fp3["run_fingerprint"], force=True) is None


def test_kl_div_fp64_exactness_and_parity_gate_pass_and_fail() -> None:
    torch.manual_seed(0)
    lp = torch.randn(3, 5, 64, dtype=torch.float32) * 3.0
    lq = lp + 0.1 * torch.randn(3, 5, 64, dtype=torch.float32)
    kl_self = kl_div_from_logits_fp64(lp, lp, chunk_size=4)
    assert kl_self.dtype == torch.float64
    assert torch.max(torch.abs(kl_self)).item() == 0.0

    kl_ref = kl_div_from_logits_fp64(lp, lq, chunk_size=100)
    kl_chunked = kl_div_from_logits_fp64(lp, lq, chunk_size=3)
    assert torch.max(torch.abs(kl_ref - kl_chunked)).item() < 1e-15

    # Parity pass
    rep_ok = assert_parity_gate(kl_ref, kl_chunked, lp, lp + 1e-6, label="ok")
    assert rep_ok["passed"] is True

    # Parity fail on KL
    with pytest.raises(AssertionError, match="Parity gate FAILED"):
        assert_parity_gate(kl_ref, kl_ref + 2e-6, lp, lp, label="kl_fail")

    # Parity fail on RMS logit
    with pytest.raises(AssertionError, match="Parity gate FAILED"):
        assert_parity_gate(kl_ref, kl_ref, lp, lp + 2e-5, label="logit_fail")


def test_haar_orthogonal_fp64_and_fp32_checks() -> None:
    q, diag = generate_haar_orthogonal_fp64_to_fp32(64, seed=101, device="cpu")
    assert q.dtype == torch.float32
    assert q.shape == (64, 64)
    assert diag["ortho_err_fp64"] < 1e-12
    assert diag["ortho_err_fp32"] < 1e-5
    # Deterministic across calls
    q2, _ = generate_haar_orthogonal_fp64_to_fp32(64, seed=101, device="cpu")
    assert torch.equal(q, q2)


def test_post_rmsnorm_6scalars_and_nonmonotone_root_contract() -> None:
    rng = np.random.default_rng(7)
    N, D = 16, 32
    y = rng.normal(size=(N, D))
    dy = rng.normal(size=(N, D))
    gamma = rng.uniform(0.5, 2.0, size=(D,))
    eps = 1e-6

    def rmsnorm(x: np.ndarray) -> np.ndarray:
        r = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
        return (x / r) * gamma

    scalars = {
        "yy": np.sum(y * y, axis=-1),
        "yd": np.sum(y * dy, axis=-1),
        "dd": np.sum(dy * dy, axis=-1),
        "uu": np.sum((gamma * y) ** 2, axis=-1),
        "uv": np.sum((gamma * y) * (gamma * dy), axis=-1),
        "vv": np.sum((gamma * dy) ** 2, axis=-1),
    }
    for s in [0.0, 0.35, 1.0, 4.2]:
        direct = np.sum((rmsnorm(y + s * dy) - rmsnorm(y)) ** 2, axis=-1)
        via6 = post_rmsnorm_write_sq_from_6scalars(**scalars, scale=s, d_model=D, eps=eps)
        assert np.max(np.abs(direct - via6)) < 1e-12

    # Nonmonotone curve: f(a) = a / (1 + a^2) peaks at 0.5 for a=1.0
    def nonmono(a: float) -> float:
        return a / (1.0 + a * a)

    # Reachable: MUST find smallest positive root (~0.381966), NOT the larger root (~2.618)
    sol = solve_scale_nonmonotone(nonmono, target=0.33, alpha_max=8.0)
    assert sol["status"] == "matched"
    assert sol["scale"] < 1.0
    assert abs(nonmono(sol["scale"]) - 0.33) < 1e-9

    # Unreachable on grid (target > 0.5): MUST return explicit `no_bracket_in_search`
    sol_fail = solve_scale_nonmonotone(nonmono, target=0.75, alpha_max=8.0)
    assert sol_fail["status"] == "no_bracket_in_search"
    assert sol_fail["bracket"] is None

    # Exact zero
    sol_zero = solve_scale_nonmonotone(nonmono, target=0.0, alpha_max=8.0)
    assert sol_zero["status"] == "exact_zero"
    assert sol_zero["scale"] == 0.0


def test_decision_rules_and_mcnemar_and_write_gate() -> None:
    # Superiority
    rng = np.random.default_rng(1)
    a = rng.normal(5.0, 1.0, size=128)
    b = rng.normal(0.0, 1.0, size=128)
    res_sup = paired_bootstrap_diff(a, b, n_boot=2000, seed=42, equiv_margin=2.0)
    assert res_sup["verdict"] == "a_superior"

    # Equivalence (tight around 0 inside ±2.0)
    c = rng.normal(0.0, 0.2, size=128)
    res_eq = paired_bootstrap_diff(c, np.zeros_like(c), n_boot=2000, seed=42, equiv_margin=2.0)
    assert res_eq["verdict"] == "equivalent"

    # Unresolved (noisy wide CI crossing 0 and extending beyond ±2.0)
    d = rng.normal(0.5, 18.0, size=64)
    res_un = paired_bootstrap_diff(d, np.zeros_like(d), n_boot=2000, seed=42, equiv_margin=2.0)
    assert res_un["verdict"] == "unresolved"

    # Exact McNemar
    assert math.isclose(exact_mcnemar_pvalue(10, 0), 2.0 * (0.5 ** 10), rel_tol=1e-12)
    assert exact_mcnemar_pvalue(0, 0) == 1.0
    lo, hi = wilson_ci(85, 100)
    assert 0.76 < lo < 0.85 < hi < 0.92

    # Write-match gate pass & fail
    assert classify_write_match_gate(0.0498, 0.0500)["valid"] is True
    miss = classify_write_match_gate(0.0530, 0.0500)
    assert miss["valid"] is False
    assert miss["status"] == "write_match_miss_does_not_count"


def test_gsm8k_strict_and_markdown_parser() -> None:
    assert parse_gsm8k_completion("Work...\nAnswer: 42\n")["pred"] == 42.0
    assert parse_gsm8k_completion("Work...\nNo marker 42")["pred"] is None  # NO blind last-number!
    md = parse_gsm8k_completion("Work...\n**Answer:** $1,250\n")
    assert md["pred"] is None  # strict plain rejects markdown
    assert md["pred_markdown_diag"] == 1250.0
    assert is_numeric_equal("10000", 10000.0) is True
    assert is_numeric_equal(10001, 10000) is False
