"""Unit tests for Exp 20C-1 — Real Production HF Quantization & Pruning Zoo."""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch

from studies.borrowed_geometry.experiments.exp20b_track_b_sota_head_to_head import (
    _load_exp20b_corpora,
    make_dry_model,
)
from studies.borrowed_geometry.experiments.exp20c_production_zoo import (
    DEFAULT_FAMILIES,
    ZOO_FAMILIES,
    compute_all_mchi_scores,
    compute_mchi_det,
    compute_mchi_sym,
    compute_param_memory_mb,
    compute_stratified_analysis_20c,
    compute_within_family_deployment_regret,
    eval_heldout_multikey_passkey_3k,
    main as exp20c_main,
    phi_sym,
    prune_hf_repo_cache,
    run_exp20c_production_zoo,
)
from studies.borrowed_geometry.experiments.run_exp20c1_aws import (
    EXTRA_PIP_PACKAGES,
    build_pg_launch_command,
    main as aws_runner_main,
)


def test_mchi_sym_and_mchi_det_math_properties() -> None:
    # 1) Exact phi_sym symmetry around 0: phi_sym(m) + phi_sym(-m) == 1.0
    for m in (0.0, 1.5, 6.0, 12.0, 30.0, 300.0):
        assert phi_sym(m) + phi_sym(-m) == pytest.approx(1.0, abs=1e-12)
    assert phi_sym(0.0) == pytest.approx(0.5, abs=1e-12)

    # 2) Strict monotonicity in margin & accuracy
    margins = [-20.0, -6.0, 0.0, 3.0, 6.0, 12.0, 24.0]
    vals = [phi_sym(m) for m in margins]
    assert all(vals[i] < vals[i + 1] for i in range(len(vals) - 1))

    # 3) Non-saturation at high margins (m=12 -> m=6 must produce a substantial drop, unlike sigmoid(0.5*m))
    p_hi = {"mean_top1_acc": 1.0, "mean_signed_margin": 12.0}
    p_lo = {"mean_top1_acc": 1.0, "mean_signed_margin": 6.0}
    p2_hi = {"mean_cand_acc": 1.0, "mean_cand_margin": 12.0}
    p2_lo = {"mean_cand_acc": 1.0, "mean_cand_margin": 6.0}
    p4_hi = {"final_state_cand_acc": 1.0, "final_state_margin": 12.0, "greedy_rep4_loop_rate": 0.0}
    p4_lo = {"final_state_cand_acc": 1.0, "final_state_margin": 6.0, "greedy_rep4_loop_rate": 0.0}

    s_hi = compute_all_mchi_scores(p_hi, p2_hi, p4_hi)
    s_lo = compute_all_mchi_scores(p_lo, p2_lo, p4_lo)
    drop_v2 = s_hi["mchi_v2"] - s_lo["mchi_v2"]
    drop_sym = s_hi["mchi_sym"] - s_lo["mchi_sym"]
    drop_det = s_hi["mchi_det"] - s_lo["mchi_det"]

    # phi_sym(12) - phi_sym(6) ~= 0.1497 -> ~7.49 pts drop across all 3 equal primitives!
    assert drop_sym > 7.0
    assert drop_det == pytest.approx(drop_sym, abs=1e-9)
    assert drop_sym > 4.0 * drop_v2  # dramatically less saturated than old sigmoid(0.5*m)!

    # 4) Exact closed-form verification and rollout-invariance of mchi_det
    p1 = {"mean_top1_acc": 0.90, "mean_signed_margin": 9.0}
    p2 = {"mean_cand_acc": 0.80, "mean_cand_margin": 4.2}
    p4_clean = {"final_state_cand_acc": 0.85, "final_state_margin": 5.4, "greedy_rep4_loop_rate": 0.0}
    p4_loop = {"final_state_cand_acc": 0.85, "final_state_margin": 5.4, "greedy_rep4_loop_rate": 0.40}

    c1 = 0.5 * 0.90 + 0.5 * phi_sym(9.0)
    c2 = 0.5 * 0.80 + 0.5 * phi_sym(4.2)
    c4_sym_loop = 0.5 * (0.85 * 0.60) + 0.5 * phi_sym(5.4)
    c4_det = 0.5 * 0.85 + 0.5 * phi_sym(5.4)

    assert compute_mchi_sym(p1, p2, p4_loop) == round(100.0 * (c1 + c2 + c4_sym_loop) / 3.0, 2)
    assert compute_mchi_det(p1, p2, p4_clean) == round(100.0 * (c1 + c2 + c4_det) / 3.0, 2)
    # mchi_det MUST be 100% invariant to greedy_rep4_loop_rate!
    assert compute_mchi_det(p1, p2, p4_loop) == compute_mchi_det(p1, p2, p4_clean)
    # While mchi_sym strictly decreases under rollout looping!
    assert compute_mchi_sym(p1, p2, p4_loop) < compute_mchi_sym(p1, p2, p4_clean)

    # 5) Exact [0, 100] bounds under extreme overflow/underflow margins
    min_scores = compute_all_mchi_scores(
        {"mean_top1_acc": 0.0, "mean_signed_margin": -1e6},
        {"mean_cand_acc": 0.0, "mean_cand_margin": -1e6},
        {"final_state_cand_acc": 0.0, "final_state_margin": -1e6, "greedy_rep4_loop_rate": 1.0},
    )
    max_scores = compute_all_mchi_scores(
        {"mean_top1_acc": 1.0, "mean_signed_margin": 1e6},
        {"mean_cand_acc": 1.0, "mean_cand_margin": 1e6},
        {"final_state_cand_acc": 1.0, "final_state_margin": 1e6, "greedy_rep4_loop_rate": 0.0},
    )
    for k in ("mchi_v2", "mchi_sym", "mchi_det"):
        assert 0.0 <= min_scores[k] <= 0.01
        assert 99.99 <= max_scores[k] <= 100.0


def test_zoo_registry_completeness_and_cache_pruning(tmp_path: Path) -> None:
    assert set(DEFAULT_FAMILIES) == {
        "qwen3_4b_prod",
        "qwen3_8b_full",
        "llama31_8b_inst_full",
        "llama31_8b_base_pruned",
        "smollm3_3b_fp8",
    }
    assert len(ZOO_FAMILIES["qwen3_4b_prod"]["hf_children"]) == 4
    assert len(ZOO_FAMILIES["qwen3_4b_prod"]["inplace_regimes"]) == 0
    assert len(ZOO_FAMILIES["qwen3_8b_full"]["hf_children"]) == 7
    assert len(ZOO_FAMILIES["qwen3_8b_full"]["inplace_regimes"]) == 6
    assert len(ZOO_FAMILIES["qwen3_8b_full"]["bnb_regimes"]) == 3
    assert len(ZOO_FAMILIES["llama31_8b_inst_full"]["hf_children"]) == 7
    assert len(ZOO_FAMILIES["llama31_8b_base_pruned"]["hf_children"]) == 3
    assert len(ZOO_FAMILIES["smollm3_3b_fp8"]["hf_children"]) == 1

    # Verify HF cache pruning deletes ONLY the specified repo folder
    hub_dir = tmp_path / "hub"
    repo_a = hub_dir / "models--RedHatAI--Qwen3-8B-FP8-dynamic"
    repo_b = hub_dir / "models--Qwen--Qwen3-8B"
    repo_a.mkdir(parents=True)
    repo_b.mkdir(parents=True)
    (repo_a / "weights.safetensors").write_bytes(b"0" * 4096)
    (repo_b / "weights.safetensors").write_bytes(b"1" * 4096)

    res = prune_hf_repo_cache("RedHatAI/Qwen3-8B-FP8-dynamic", cache_dir=hub_dir)
    assert res["removed"] is True
    assert res["freed_bytes"] == 4096
    assert res["freed_mb"] > 0.0
    assert not repo_a.exists()
    assert repo_b.exists()


def test_eval_heldout_multikey_passkey_3k_dry() -> None:
    dev = torch.device("cpu")
    model, tok = make_dry_model(dev, seed=20265)
    corpora = _load_exp20b_corpora(tok, n_gsm=4, n_arc=4, dry=True)

    res = eval_heldout_multikey_passkey_3k(model, tok, corpora, device=dev, n_items=32, dry=True)
    assert res["n_multikey_3k"] == 2
    assert res["n_distractors"] == 4
    assert 0.0 <= res["heldout_multikey_passkey_3k_acc"] <= 1.0
    assert 0.0 <= res["heldout_multikey_passkey_3k_distractor_rate"] <= 1.0
    assert res["elapsed_sec"] >= 0.0
    assert compute_param_memory_mb(model) > 0.0


def test_deployment_regret_and_two_axis_stratified_analysis() -> None:
    # Build 2 multi-candidate families with exact known oracle & diagnostic rankings
    rows = []
    for f_i, fam in enumerate(("fam_qwen", "fam_llama")):
        # Parent
        rows.append({
            "family_key": fam, "model_key": fam, "tag": "bf16_intact", "regime": "bf16_intact",
            "checkpoint_source": "parent_bf16", "is_real_hf_child": False,
            "param_memory_mb": 16000.0, "memory_ratio_vs_parent": 1.0,
            "mchi_v2": 85.0, "mchi_sym": 80.0, "mchi_det": 82.0, "ruler_lite_score_100": 88.0,
            "wt2_ppl": 7.0, "log_wt2_ppl": math.log(7.0), "ppl_ratio": 1.0, "delta_log_wt2_ppl": 0.0,
            "token_kld": 0.0, "top1_flip_rate": 0.0, "margin_shrinkage_1_minus_c": 0.0, "mean_margin_drop": 0.0,
            "delta_mchi_v2_drop": 0.0, "delta_mchi_sym_drop": 0.0, "delta_mchi_det_drop": 0.0,
            "delta_ruler_lite_drop": 0.0,
            "heldout_passkey_2k_acc": 0.90, "heldout_gsm8k_acc": 0.80, "heldout_arc_acc": 0.85,
            "heldout_multikey_passkey_3k_acc": 0.85,
            "heldout_downstream_mean": 0.85, "heldout_downstream_4mean": 0.85,
            "delta_downstream_drop_pp": 0.0, "delta_downstream_4mean_drop_pp": 0.0,
            "delta_gsm8k_drop_pp": 0.0, "delta_arc_drop_pp": 0.0,
            "delta_passkey_2k_drop_pp": 0.0, "delta_multikey_3k_drop_pp": 0.0,
        })
        # 4 real HF children: FP8 (best), W4 (good), Sparse (moderate), INT2 (cliff)
        children = [
            ("fp8", 0.52, 0.5, 0.8, 0.6, 1.01, 0.005, 0.01, 0.01, 0.02, 1.0, 0.845),
            ("w4", 0.32, 3.0, 3.2, 2.9, 1.05, 0.030, 0.06, 0.04, 0.10, 4.0, 0.810),
            ("laco", 0.78, 9.0, 11.0, 10.5, 1.18, 0.090, 0.12, 0.10, 0.25, 11.0, 0.720),  # silent cliff
            ("int2", 0.20, 35.0, 42.0, 40.0, 3.20, 1.400, 0.62, 0.55, 1.80, 45.0, 0.350),
        ]
        for tag, mrat, dv2, dsym, ddet, pplr, kld, flip, omc, dm, drul, acc in children:
            drop_pp = 100.0 * (0.85 - acc)
            rows.append({
                "family_key": fam, "model_key": fam, "tag": tag, "regime": tag,
                "checkpoint_source": "hf_prod_child", "is_real_hf_child": True,
                "param_memory_mb": 16000.0 * mrat, "memory_ratio_vs_parent": mrat,
                "mchi_v2": 85.0 - dv2, "mchi_sym": 80.0 - dsym, "mchi_det": 82.0 - ddet,
                "ruler_lite_score_100": 88.0 - drul,
                "wt2_ppl": 7.0 * pplr, "log_wt2_ppl": math.log(7.0 * pplr), "ppl_ratio": pplr,
                "delta_log_wt2_ppl": math.log(pplr), "token_kld": kld, "top1_flip_rate": flip,
                "margin_shrinkage_1_minus_c": omc, "mean_margin_drop": dm,
                "delta_mchi_v2_drop": dv2, "delta_mchi_sym_drop": dsym, "delta_mchi_det_drop": ddet,
                "delta_ruler_lite_drop": drul,
                "heldout_passkey_2k_acc": acc, "heldout_gsm8k_acc": acc, "heldout_arc_acc": acc,
                "heldout_multikey_passkey_3k_acc": acc,
                "heldout_downstream_mean": acc, "heldout_downstream_4mean": acc,
                "delta_downstream_drop_pp": drop_pp, "delta_downstream_4mean_drop_pp": drop_pp,
                "delta_gsm8k_drop_pp": drop_pp, "delta_arc_drop_pp": drop_pp,
                "delta_passkey_2k_drop_pp": drop_pp, "delta_multikey_3k_drop_pp": drop_pp,
            })

    st = compute_stratified_analysis_20c(rows)
    assert st["n_prod_hf_children"] == 8
    assert len(st["silent_cliff_cases"]) == 2
    for key in ("mchi_v2", "mchi_sym", "mchi_det", "two_axis_sym_kld", "two_axis_rank"):
        assert st["reference_available"]["prod_hf_only"]["diagnostics"][key]["spearman_rho"] == pytest.approx(1.0, abs=1e-9)

    reg = st["deployment_selection_regret"]["prod_hf_only_3mean"]
    assert reg["n_eligible_families"] == 2
    assert reg["aggregate_by_diagnostic"]["mchi_sym"]["mean_top1_regret_pp"] == 0.0
    assert reg["aggregate_by_diagnostic"]["mchi_sym"]["oracle_top1_hit_rate"] == 1.0
    assert reg["aggregate_by_diagnostic"]["two_axis_sym_kld"]["mean_top1_regret_pp"] == 0.0
    assert reg["random_baseline_mean_top1_regret_pp"] > 10.0

    # Memory-budgeted regret <= 0.60x excludes `laco` (0.78x) cleanly
    reg_mem = st["deployment_selection_regret"]["prod_hf_memory_budget_le_60pct"]
    assert reg_mem["n_eligible_families"] == 2
    assert reg_mem["per_family"]["fam_qwen"]["n_candidates"] == 3


def test_exp20c_dry_end_to_end_resume_error_guard_and_aws_runner(tmp_path: Path) -> None:
    # 1) Full CLI --dry run end-to-end
    out_cli = tmp_path / "exp20c_cli_dry"
    rc = exp20c_main(["--out-dir", str(out_cli), "--device", "cpu", "--dtype", "float32", "--dry"])
    assert rc == 0
    assert (out_cli / "summary.json").exists()
    assert (out_cli / "summary.md").exists()
    assert (out_cli / "stability_5seed.json").exists()

    summ = json.loads((out_cli / "summary.json").read_text())
    assert summ["experiment"] == "exp20c_production_zoo"
    # 2 dry families: fam_a (1 parent + 2 inplace + 3 HF = 6) + fam_b (1 parent + 1 inplace + 3 HF = 5) = 11
    assert len(summ["records"]) == 11
    for rec in summ["records"]:
        assert not rec.get("error")
        assert 0.0 <= rec["mchi_v2"] <= 100.0
        assert 0.0 <= rec["mchi_sym"] <= 100.0
        assert 0.0 <= rec["mchi_det"] <= 100.0
        assert rec["param_memory_mb"] > 0.0
        assert "heldout_multikey_passkey_3k_acc" in rec
        # Verify heldout_downstream_mean is 100% identical to Exp 20B 3-mean, and 4mean includes MultiKey-3K!
        expected_3 = (rec["heldout_passkey_2k_acc"] + rec["heldout_gsm8k_acc"] + rec["heldout_arc_acc"]) / 3.0
        expected_4 = (
            rec["heldout_passkey_2k_acc"]
            + rec["heldout_gsm8k_acc"]
            + rec["heldout_arc_acc"]
            + rec["heldout_multikey_passkey_3k_acc"]
        ) / 4.0
        assert rec["heldout_downstream_mean"] == pytest.approx(expected_3, abs=1e-12)
        assert rec["heldout_downstream_4mean"] == pytest.approx(expected_4, abs=1e-12)

    # Verify parent BF16 exact zero divergence & 1.0 memory ratio
    parents = [r for r in summ["records"] if r["tag"] == "bf16_intact"]
    assert len(parents) == 2
    for p in parents:
        assert p["token_kld"] == 0.0
        assert p["top1_flip_rate"] == 0.0
        assert p["memory_ratio_vs_parent"] == pytest.approx(1.0, abs=1e-9)

    # Verify 5-seed stability file logs SD for ALL THREE (mchi_v2, mchi_sym, mchi_det)
    stab = json.loads((out_cli / "stability_5seed.json").read_text())
    for arm in stab["records"].values():
        for sk in ("mchi_v2", "mchi_sym", "mchi_det"):
            assert f"{sk}_mean" in arm
            assert f"{sk}_sd" in arm
            assert arm[f"{sk}_sd"] >= 0.0
    assert set(stab["paired_summary"].keys()) == {"mchi_v2", "mchi_sym", "mchi_det"}

    # Verify stratified analysis & deployment selection regret populated cleanly
    st = summ["stratified_analysis"]
    assert st["n_prod_hf_children"] == 6
    assert "two_axis_sym_kld" in st["reference_available"]["prod_hf_only"]["diagnostics"]
    assert set(st["per_benchmark"]["all_perturbed"].keys()) == {"gsm8k", "arc", "passkey_2k", "multikey_3k"}
    assert st["deployment_selection_regret"]["prod_hf_only_3mean"]["n_eligible_families"] == 2

    # 2) Verify --resume reloads all cached checkpoints & stability cleanly without recomputing or duplicating
    rc_res = exp20c_main(
        ["--out-dir", str(out_cli), "--device", "cpu", "--dtype", "float32", "--resume", "--dry"]
    )
    assert rc_res == 0
    summ_res = json.loads((out_cli / "summary.json").read_text())
    assert len(summ_res["records"]) == 11

    # 3) Verify error-guard resilience when one HF child fails to load (rest of zoo still succeeds!)
    out_err = tmp_path / "exp20c_err_guard"

    def _flaky_loader(child_repo: str, device: torch.device) -> torch.nn.Module:
        if child_repo.endswith("_w2"):
            raise RuntimeError("Simulated broken 2-bit kernel load failure")
        m, _ = make_dry_model(device, seed=20299)
        return m

    summ_err = run_exp20c_production_zoo(
        out_err,
        families=DEFAULT_FAMILIES,
        n_gsm=4,
        n_arc=4,
        n_pk=2,
        n_mk3k=2,
        device=torch.device("cpu"),
        compute_dtype=torch.float32,
        s3_sync_prefix=None,
        stability_family="dry_family_a",
        skip_stability=True,
        resume=False,
        prune_hf_cache=False,
        dry=True,
        hf_child_loader=_flaky_loader,
    )
    errs = [r for r in summ_err["records"] if r.get("error")]
    valids = [r for r in summ_err["records"] if not r.get("error")]
    assert len(errs) == 2  # both dry_hf_w2 children failed gracefully
    assert len(valids) == 9  # all other 9 checkpoints succeeded!
    assert (out_err / "summary.json").exists()
    assert (out_err / "summary.md").exists()

    # 4) Verify run_exp20c1_aws.py --dry-run and launch command builder
    cmd = build_pg_launch_command()
    assert "g6e.xlarge" in cmd
    assert "250" in cmd
    assert "240" in cmd
    assert "results/exp20c_production_zoo" in cmd
    assert "compressed-tensors>=0.15.0" in EXTRA_PIP_PACKAGES
    assert "auto-round>=0.5" in EXTRA_PIP_PACKAGES

    out_aws = tmp_path / "exp20c1_aws_dry"
    rc_aws = aws_runner_main(["--out", str(out_aws), "--skip-stability", "--dry-run"])
    assert rc_aws == 0
    assert (out_aws / "summary.json").exists()
    assert (out_aws / "summary.md").exists()
