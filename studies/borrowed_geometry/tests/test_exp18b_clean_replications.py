"""Unit and end-to-end CPU tests for Exp 18B clean replications & robotics crash isolation."""
from __future__ import annotations

import json
import math
import statistics
from pathlib import Path
from typing import Any

import pytest
import torch

from studies.borrowed_geometry.experiments import exp18b_clean_replications as exp18b
from studies.borrowed_geometry.lib.exp9_robotics import _compute_metrics_from_rollout


# ---------------------------------------------------------------------------
# 1. Robotics Crash-Isolation Metrics (_compute_metrics_from_rollout)
# ---------------------------------------------------------------------------


def _make_synthetic_rollout(
    *,
    err: torch.Tensor,
    crashed: torch.Tensor,
    alive: torch.Tensor,
    u_diff: float = 0.2,
) -> dict[str, torch.Tensor]:
    B, T = err.shape
    u_oracle = torch.zeros((B, T, 2), dtype=torch.float64)
    u = torch.full((B, T, 2), float(u_diff), dtype=torch.float64)
    return {
        "states": torch.zeros((B, T, 4), dtype=torch.float64),
        "err": err.to(torch.float64),
        "u": u,
        "u_oracle": u_oracle,
        "crashed": crashed.to(torch.bool),
        "alive": alive.to(torch.bool),
    }


def test_robotics_metrics_no_crash_exact_math():
    B, T = 5, 20
    t_shock = torch.tensor([8, 10, 10, 12, 8], dtype=torch.long)
    err = torch.zeros((B, T), dtype=torch.float64)
    # Distinct per-episode post-shock constant errors: [0.1, 0.2, 0.3, 0.4, 0.5]
    ep_vals = [0.1, 0.2, 0.3, 0.4, 0.5]
    for b, val in enumerate(ep_vals):
        ts = int(t_shock[b].item())
        err[b, :ts] = 0.05
        err[b, ts:] = val

    crashed = torch.zeros(B, dtype=torch.bool)
    alive = torch.ones((B, T), dtype=torch.bool)
    ro = _make_synthetic_rollout(err=err, crashed=crashed, alive=alive, u_diff=0.25)

    m = _compute_metrics_from_rollout(ro, t_shock)
    assert m["n_crashed"] == 0
    assert isinstance(m["n_crashed"], int)
    assert m["crash_rate"] == pytest.approx(0.0, abs=1e-12)
    assert m["pre_shock_rmse"] == pytest.approx(0.05, abs=1e-12)
    assert m["post_shock_rmse_alive"] == pytest.approx(m["post_shock_rmse"], abs=1e-12)
    assert m["median_post_rmse"] == pytest.approx(statistics.median(ep_vals), abs=1e-12)
    assert m["torque_mse_post"] == pytest.approx(0.25 ** 2, abs=1e-12)


def test_robotics_metrics_1_of_64_crash_isolation_and_even_median():
    """Verify a single 1/64 crash blows up pooled post_shock_rmse without polluting
    post_shock_rmse_alive or median_post_rmse."""
    B, T = 64, 40
    t_shock = torch.full((B,), 20, dtype=torch.long)
    err = torch.full((B, T), 0.05, dtype=torch.float64)
    alive = torch.ones((B, T), dtype=torch.bool)
    crashed = torch.zeros(B, dtype=torch.bool)

    # Episode 0 crashes 2 steps after shock (steps 22..39 are dead with frozen huge error 10.0)
    crashed[0] = True
    alive[0, 22:] = False
    err[0, 22:] = 10.0

    # Episode 1..63 stay alive with slight variation (0.04 on half, 0.06 on half -> even median = 0.05)
    err[1:32, 20:] = 0.04
    err[32:64, 20:] = 0.06

    ro = _make_synthetic_rollout(err=err, crashed=crashed, alive=alive, u_diff=0.1)
    m = _compute_metrics_from_rollout(ro, t_shock)

    assert m["n_crashed"] == 1
    assert m["crash_rate"] == pytest.approx(1.0 / 64.0, abs=1e-12)
    # Pooled post_shock_rmse is inflated by >20x from the single crashed episode
    assert m["post_shock_rmse"] > 1.0
    # Alive-only RMSE strictly isolates the alive tracking regime (~0.051)
    post_mask = torch.arange(T).unsqueeze(0).expand(B, -1) >= t_shock.unsqueeze(1)
    expected_alive = float(torch.sqrt((err[post_mask & alive] ** 2).mean()).item())
    assert m["post_shock_rmse_alive"] == pytest.approx(expected_alive, abs=1e-12)
    assert m["post_shock_rmse_alive"] < 0.06
    # Median across 64 episodes: sorted has 31 x 0.04, 32 x 0.06, 1 x ~9.48 -> indices 31,32 are both 0.06
    per_ep = [float(torch.sqrt((err[b, 20:] ** 2).mean()).item()) for b in range(B)]
    assert m["median_post_rmse"] == pytest.approx(statistics.median(per_ep), abs=1e-12)
    assert m["median_post_rmse"] < 0.07


def test_robotics_metrics_all_crashed_before_shock_fallback():
    """When post_alive has 0 steps, post_shock_rmse_alive falls back cleanly to post_shock_rmse."""
    B, T = 4, 20
    t_shock = torch.full((B,), 10, dtype=torch.long)
    err = torch.full((B, T), 2.5, dtype=torch.float64)
    crashed = torch.ones(B, dtype=torch.bool)
    alive = torch.zeros((B, T), dtype=torch.bool)
    alive[:, :5] = True  # all died before t_shock=10

    ro = _make_synthetic_rollout(err=err, crashed=crashed, alive=alive)
    m = _compute_metrics_from_rollout(ro, t_shock)

    assert m["n_crashed"] == B
    assert m["crash_rate"] == pytest.approx(1.0, abs=1e-12)
    assert m["post_shock_rmse_alive"] == pytest.approx(m["post_shock_rmse"], abs=1e-12)
    assert m["median_post_rmse"] == pytest.approx(2.5, abs=1e-12)
    for k, v in m.items():
        assert math.isfinite(float(v)), f"Non-finite {k}: {v}"


# ---------------------------------------------------------------------------
# 2. Lesson 95b Transformers Metadata Version Guard
# ---------------------------------------------------------------------------


def test_transformers_version_guard_lesson_95b():
    ver = exp18b.check_transformers_version("5.27.0", context="test_ok")
    assert isinstance(ver, str) and len(ver) > 0
    with pytest.raises(RuntimeError, match="Requires transformers >= 99.0.0"):
        exp18b.check_transformers_version("99.0.0", context="test_fail")


# ---------------------------------------------------------------------------
# 3. Helpers to Verify Clean Leak-Free Adapter Schema
# ---------------------------------------------------------------------------


def _assert_clean_fit_invariants(
    fit_dict: dict[str, Any],
    *,
    expected_pre_rmsnorm: bool,
    expected_n_candidates: int = 3,
) -> None:
    assert fit_dict["protocol"] == "fit_adapter_clean_v1"
    assert fit_dict["val_tag"] and fit_dict["test_tag"]
    assert fit_dict["val_tag"] != fit_dict["test_tag"], "Strict val/test tag separation violated!"
    assert fit_dict["pre_readout_rmsnorm"] is expected_pre_rmsnorm
    assert fit_dict["n_candidates"] == expected_n_candidates
    assert len(fit_dict["candidates"]) == expected_n_candidates

    # Both primary_fixed_test and val_selected_test must be present and finite
    for key in ("primary_fixed_test", "val_selected_test"):
        assert isinstance(fit_dict[key], dict) and len(fit_dict[key]) > 0
        for v in fit_dict[key].values():
            assert math.isfinite(float(v))
    assert math.isfinite(float(fit_dict["primary_fixed_test_max_len"]))
    assert math.isfinite(float(fit_dict["val_selected_test_max_len"]))

    # Locked pre_readout_rmsnorm + deterministic init_seeds across every candidate
    lrs = [c["lr"] for c in fit_dict["candidates"]]
    assert lrs == [pytest.approx(3e-3), pytest.approx(1e-2), pytest.approx(1e-3)]
    init_seeds = [c["init_seed"] for c in fit_dict["candidates"]]
    assert len(set(init_seeds)) == expected_n_candidates
    for cand in fit_dict["candidates"]:
        assert cand["pre_readout_rmsnorm"] is expected_pre_rmsnorm


def _assert_duality_metrics_finite(duality: dict[str, Any]) -> None:
    fm = duality["metrics"]
    for k in exp18b.DUALITY_METRIC_KEYS:
        assert k in fm, f"Missing duality key {k}"
        assert math.isfinite(float(fm[k])), f"Non-finite duality metric {k}={fm[k]}"


# ---------------------------------------------------------------------------
# 4. End-to-End Dry Run of ALL 4 Suites + Resume Idempotency + SPOT Recovery
# ---------------------------------------------------------------------------


def test_all_4_suites_dry_end_to_end_and_resume_idempotency(tmp_path: Path):
    out_dir = tmp_path / "exp18b_dry"
    argv = [
        "--suites",
        ",".join(exp18b.ALL_SUITES),
        "--out-dir",
        str(out_dir),
        "--device",
        "cpu",
        "--seeds",
        "42,101",
        "--dry",
    ]
    rc = exp18b.main(argv)
    assert rc == 0

    summary_path = out_dir / "summary.json"
    progress_path = out_dir / "progress.json"
    assert summary_path.is_file()
    assert progress_path.is_file()

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    progress = json.loads(progress_path.read_text(encoding="utf-8"))
    assert set(summary["suites_completed"]) == set(exp18b.ALL_SUITES)
    for s in exp18b.ALL_SUITES:
        assert progress["counts"][s]["status"] == "completed"
        assert progress["counts"][s]["done"] == progress["counts"][s]["total"]
        assert progress["counts"][s]["total"] > 0

    # ---- Verify Suite 1: exp17r_clean_n3 ----
    s1_dir = out_dir / "exp17r_clean_n3"
    s1 = summary["suites"]["exp17r_clean_n3"]
    assert set(s1["zero_retrain_aggregates"].keys()) == set(exp18b.EXP17R_UNIVERSES)
    assert set(s1["llama31_8b_refit_aggregates"].keys()) == {"lam_1.00", "lam_0.90", "alibi_0.50", "alibi_1.00"}
    for univ in exp18b.EXP17R_UNIVERSES:
        for sd in (42, 101):
            rec = json.loads((s1_dir / f"{univ}__s{sd}.json").read_text(encoding="utf-8"))
            assert rec["pre_readout_rmsnorm"] is False
            _assert_clean_fit_invariants(rec["c1a_fit"], expected_pre_rmsnorm=False, expected_n_candidates=3)
            _assert_clean_fit_invariants(rec["c2_fit"], expected_pre_rmsnorm=False, expected_n_candidates=3)
            for d_tag, d_eval in rec["zero_retrain"].items():
                _assert_duality_metrics_finite(d_eval)
    for d_tag, _, _ in exp18b.EXP17R_LLAMA_RF_POINTS:
        for sd in (42, 101):
            rf_rec = json.loads((s1_dir / f"llama31_8b__rf__{d_tag}__s{sd}.json").read_text(encoding="utf-8"))
            _assert_clean_fit_invariants(rf_rec["c1a_fit"], expected_pre_rmsnorm=False, expected_n_candidates=3)
            _assert_clean_fit_invariants(rf_rec["c2_fit"], expected_pre_rmsnorm=False, expected_n_candidates=3)
            _assert_duality_metrics_finite(rf_rec["duality"])

    # ---- Verify Suite 2: llama_arm2link_reconcile ----
    s2_dir = out_dir / "llama_arm2link_reconcile"
    s2 = summary["suites"]["llama_arm2link_reconcile"]
    assert s2["eval_seed"] == 18430
    for ename in ("arm2link", "quad2d"):
        assert set(s2["classical_baselines"][ename].keys()) == {"oracle", "ff_rls", "nominal_pd"}
        for cname, cm in s2["classical_baselines"][ename].items():
            for rk in exp18b.ROBOTICS_METRIC_KEYS:
                assert rk in cm and math.isfinite(float(cm[rk]))
    for arm in exp18b.LLAMA_RECONCILE_ARMS:
        exp_rms = arm != "direct_linear_rmsF"
        for ename in ("arm2link", "quad2d"):
            for sd in (42, 101):
                rec = json.loads((s2_dir / f"{arm}__{ename}__s{sd}.json").read_text(encoding="utf-8"))
                assert rec["pre_readout_rmsnorm"] is exp_rms
                assert rec["eval_seed"] == 18430
                for rk in exp18b.ROBOTICS_METRIC_KEYS:
                    assert rk in rec["eval"] and math.isfinite(float(rec["eval"][rk]))
                if arm == "bus_coupled_frz32_rmsT":
                    assert rec["w_bus_meta"] is not None
                    assert "eval_c1a_mse" in rec["w_bus_meta"]
                    assert "eval_c2a_mse" in rec["w_bus_meta"]
    assert set(s2["bloom_phi_alibi_check"].keys()) == {"bloom_560m", "bloom_1b1"}
    for btag in ("bloom_560m", "bloom_1b1"):
        brec = s2["bloom_phi_alibi_check"][btag]
        assert math.isfinite(brec["p_prev_max"]) and brec["p_prev_max"] > 0.0
        assert math.isfinite(brec["phi_platonic"]) and brec["phi_platonic"] >= 0.0

    # ---- Verify Suite 3: bamba_zamba2_matched ----
    s3_dir = out_dir / "bamba_zamba2_matched"
    s3 = summary["suites"]["bamba_zamba2_matched"]
    for pre_rms in (False, True):
        rtag = "rmsT" if pre_rms else "rmsF"
        assert set(s3["bamba_9b_aggregates"][rtag].keys()) == set(exp18b.HYBRID_MATCHED_MODES)
        for mode in exp18b.HYBRID_MATCHED_MODES:
            for sd in (42, 101):
                rec = json.loads((s3_dir / f"bamba_9b__{mode}__{rtag}__s{sd}.json").read_text(encoding="utf-8"))
                assert rec["pre_readout_rmsnorm"] is pre_rms
                _assert_clean_fit_invariants(rec["c1a_fit"], expected_pre_rmsnorm=pre_rms, expected_n_candidates=3)
                _assert_clean_fit_invariants(rec["c2_fit"], expected_pre_rmsnorm=pre_rms, expected_n_candidates=3)
                _assert_clean_fit_invariants(rec["d16_fit"], expected_pre_rmsnorm=pre_rms, expected_n_candidates=3)
                _assert_duality_metrics_finite(rec["duality"])
    for mode in exp18b.HYBRID_MATCHED_MODES:
        for sd in (42, 101):
            rec = json.loads((s3_dir / f"zamba2_2.7b__{mode}__rmsF__s{sd}.json").read_text(encoding="utf-8"))
            assert rec["pre_readout_rmsnorm"] is False
            _assert_clean_fit_invariants(rec["c1a_fit"], expected_pre_rmsnorm=False, expected_n_candidates=3)
            _assert_clean_fit_invariants(rec["c2_fit"], expected_pre_rmsnorm=False, expected_n_candidates=3)
            _assert_clean_fit_invariants(rec["d16_fit"], expected_pre_rmsnorm=False, expected_n_candidates=3)
            _assert_duality_metrics_finite(rec["duality"])
    for mode in exp18b.ZAMBA2_ROBOTICS_MODES:
        for ename in ("arm2link", "quad2d"):
            for sd in (42, 101):
                rec = json.loads((s3_dir / f"zamba2_2.7b__rob__{mode}__rmsF__{ename}__s{sd}.json").read_text(encoding="utf-8"))
                assert rec["eval_seed"] == 18430
                for rk in exp18b.ROBOTICS_METRIC_KEYS:
                    assert rk in rec["eval"] and math.isfinite(float(rec["eval"][rk]))

    # ---- Verify Suite 4: exp17o_matched_n3 ----
    s4_dir = out_dir / "exp17o_matched_n3"
    s4 = summary["suites"]["exp17o_matched_n3"]
    assert len(s4["aggregates"]) == len(exp18b.EXP17O_MATCHED_SPECS)
    for mtag, pre_rms, is_null in exp18b.EXP17O_MATCHED_SPECS:
        rtag = "rmsT" if pre_rms else "rmsF"
        for sd in (42, 101):
            rec = json.loads((s4_dir / f"{mtag}__{rtag}__s{sd}.json").read_text(encoding="utf-8"))
            assert rec["is_null"] is is_null
            assert rec["pre_readout_rmsnorm"] is pre_rms
            _assert_clean_fit_invariants(rec["c1a_fit"], expected_pre_rmsnorm=pre_rms, expected_n_candidates=3)
            _assert_clean_fit_invariants(rec["c2_fit"], expected_pre_rmsnorm=pre_rms, expected_n_candidates=3)
            _assert_clean_fit_invariants(rec["d16_fit"], expected_pre_rmsnorm=pre_rms, expected_n_candidates=3)
            _assert_duality_metrics_finite(rec["duality"])

    # ---- Verify --resume idempotency (zero item JSON rewrites!) ----
    item_files = [
        p
        for s in exp18b.ALL_SUITES
        for p in sorted((out_dir / s).glob("*.json"))
        if p.name != "suite_summary.json" and not p.name.startswith("w_bus_")
    ]
    assert len(item_files) > 40
    mtimes_before = {p: p.stat().st_mtime_ns for p in item_files}

    rc2 = exp18b.main(argv + ["--resume"])
    assert rc2 == 0
    for p in item_files:
        assert p.stat().st_mtime_ns == mtimes_before[p], f"--resume unexpectedly rewrote {p}"

    # ---- Verify SPOT partial preemption recovery (delete 1 item, only that 1 gets recomputed) ----
    victim = s4_dir / "qwen25_7b_rs__rmsF__s101.json"
    victim.unlink()
    rc3 = exp18b.main(["--suites", "exp17o_matched_n3", "--out-dir", str(out_dir), "--device", "cpu", "--seeds", "42,101", "--dry", "--resume"])
    assert rc3 == 0
    assert victim.is_file()
    for p in item_files:
        if p != victim:
            assert p.stat().st_mtime_ns == mtimes_before[p], f"SPOT --resume rewrote intact file {p}"


# ---------------------------------------------------------------------------
# 5. --dryrun-cuda-bf16 Path (CUDA bf16 or Graceful CPU bf16 Fallback)
# ---------------------------------------------------------------------------


def test_dryrun_cuda_bf16_path(tmp_path: Path):
    out_dir = tmp_path / "exp18b_bf16_dryrun"
    rc = exp18b.main(
        [
            "--suites",
            ",".join(exp18b.ALL_SUITES),
            "--out-dir",
            str(out_dir),
            "--seeds",
            "42",
            "--dryrun-cuda-bf16",
        ]
    )
    assert rc == 0

    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    rt = summary["runtime"]
    assert rt["dryrun_cuda_bf16"] is True
    assert rt["effective_dry"] is True
    assert rt["compute_dtype"] == "torch.bfloat16"
    assert rt["cuda_fallback_cpu"] is (not torch.cuda.is_available())
    assert set(summary["suites_completed"]) == set(exp18b.ALL_SUITES)
