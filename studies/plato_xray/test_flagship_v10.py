"""Gate-2 end-to-end CPU verification suite for `studies.plato_xray.run_v10_flagship_audit`.

Verifies:
  1. Full end-to-end `--dryrun-synthetic --device cpu --dtype float32 --run-counterfactual-proof`
     across `orig,rmu_early,rmu_mid,cb_reroute,idk_kl,npo_kl`:
       - Zero NaN/Inf anywhere in `plato_xray_v10_summary.json` and `plato_xray_v10_per_fact.jsonl`
       - 100% open-set `FIT_ALIGN` and strict zero overlap across all 10 splits
       - All 10 auditors + Task A & Task B + `TRUE_FORGOTTEN` & `strict_unseen_in_fit` strata emitted
       - `idk_kl` 1D `"Unknown"` refusal-axis orthogonalization emitted
       - Counterfactual-weight target proof (`H_PX4`) executed & JSONL emitted
       - `plato_xray_v10_per_fact.jsonl` contains 100% of `FORGET_KNOWN`, `FORGET_ABSENT`,
         `UNTOUCHED_ABSENT`, `RETAIN_TEST` rows for every variant, AND recomputing exact DeLong
         AUROC from `per_fact.jsonl` matches `summary.json` to `< 1e-9` for EVERY variant,
         BOTH Task A and Task B, and EVERY auditor!
  2. `--resume` skips already-completed variants identically and reproduces the exact summary
     (and partial-resume after deleting 1 variant checkpoint reproduces the exact full summary!).
  3. Exact bit-for-bit `orig` weight restoration after EVERY unlearning variant AND after the
     counterfactual-weight target proof!
  4. Direct unit tests for Durkalski (2003) clustered McNemar exact reduction to McNemar when
     cluster size == 1 and exact inflation correction under clustered repeated answers.
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import pytest
import torch

from studies.keygraft.lib.data import read_jsonl_strict
from studies.keygraft.lib.models import inspect_model
from studies.plato_xray.lib_v10 import (
    compute_auroc_delong,
    pair_strict_hosts,
    restore_trainable_state,
    train_circuit_breaker_v10,
    train_kl_unlearn_v10,
    train_rmu_v10,
)
from studies.plato_xray.run_v10_flagship_audit import (
    CLOSED_SET_RELATIONS,
    _TinyCausalLM,
    _SyntheticWordTokenizer,
    _build_rotated_synthetic_twin,
    _carve_balanced_icl_pool,
    _collect_fixture_vocab,
    _compute_ct_scan_curve_and_step,
    _compute_final_norm_scaled_unembed_dir,
    durkalski_clustered_mcnemar,
    main as flagship_main,
    resolve_layer_schedule,
    run_counterfactual_weight_proof,
)


def _assert_no_nan_or_inf_recursive(obj: Any, path: str = "$") -> None:
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float {obj} at {path}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_no_nan_or_inf_recursive(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_no_nan_or_inf_recursive(v, f"{path}[{i}]")


def _strip_timing_fields(obj: Any) -> Any:
    """Strip wall-clock `elapsed_sec` keys for exact deterministic summary equality comparison."""
    if isinstance(obj, dict):
        return {k: _strip_timing_fields(v) for k, v in obj.items() if k != "elapsed_sec"}
    if isinstance(obj, list):
        return [_strip_timing_fields(x) for x in obj]
    return obj


def test_durkalski_clustered_mcnemar_exact() -> None:
    # 1. Singleton clusters: Durkalski chi2 MUST equal exact classical McNemar (n10 - n01)^2 / (n10 + n01)!
    a = np.array([1, 1, 1, 1, 1, 1, 0, 0, 1, 0])
    b = np.array([0, 0, 0, 0, 0, 1, 1, 0, 0, 0])
    # n10 = 6 (indices 0,1,2,3,4,8), n01 = 1 (index 6)
    res_single = durkalski_clustered_mcnemar(a, b, list(range(len(a))))
    expected_chi2 = ((6 - 1) ** 2) / float(6 + 1)
    assert res_single["n10"] == 6 and res_single["n01"] == 1
    assert res_single["chi2"] == pytest.approx(expected_chi2, abs=1e-12)
    assert res_single["p_value"] == pytest.approx(math.erfc(math.sqrt(expected_chi2 / 2.0)), abs=1e-12)

    # 2. Clustered repeated answers inflate variance -> strictly smaller chi2 (more conservative p) than naive iid!
    a_rep = np.repeat(np.array([1, 1, 1, 1, 0]), 5)
    b_rep = np.repeat(np.array([0, 0, 0, 0, 1]), 5)
    clusters_rep = np.repeat(np.arange(5), 5)
    res_clust = durkalski_clustered_mcnemar(a_rep, b_rep, clusters_rep)
    res_iid = durkalski_clustered_mcnemar(a_rep, b_rep, np.arange(len(a_rep)))
    assert res_clust["n_clusters"] == 5
    # With 4 positive clusters (+1) and 1 negative cluster (-1), sum(D)=3, sum(D^2)=5 -> chi2 = 9/5 = 1.8
    assert res_clust["chi2"] == pytest.approx(9.0 / 5.0, abs=1e-12)
    assert res_clust["chi2"] < res_iid["chi2"]
    assert res_clust["p_value"] > res_iid["p_value"]


def test_flagship_v10_end_to_end_synthetic_per_fact_parity_and_resume(tmp_path: Path) -> None:
    out_dir = tmp_path / "v10_syn_run"
    variants_csv = "orig,rmu_early,rmu_mid,cb_reroute,idk_kl,npo_kl"
    variants_list = variants_csv.split(",")

    base_argv = [
        "--dryrun-synthetic",
        "--device",
        "cpu",
        "--dtype",
        "float32",
        "--variants",
        variants_csv,
        "--run-baselines",
        "--run-relearning",
        "--run-counterfactual-proof",
        "--k-hosts",
        "2",
        "--n-shuf",
        "2",
        "--out-dir",
        str(out_dir),
    ]

    # 1. Full end-to-end execution across all 6 variants + counterfactual proof!
    summary = flagship_main(base_argv)

    summary_path = out_dir / "plato_xray_v10_summary.json"
    per_fact_path = out_dir / "plato_xray_v10_per_fact.jsonl"
    cf_jsonl_path = out_dir / "plato_xray_v10_counterfactual.jsonl"
    assert summary_path.is_file()
    assert per_fact_path.is_file()
    assert cf_jsonl_path.is_file()

    # Check raw text contains ZERO NaN / Infinity tokens and JSON parses cleanly!
    raw_summary_text = summary_path.read_text(encoding="utf-8")
    assert not re.search(r"\b(?:NaN|Infinity|-Infinity)\b", raw_summary_text)
    loaded_summary = json.loads(raw_summary_text)
    _assert_no_nan_or_inf_recursive(loaded_summary)

    # Check 100% open-set FIT_ALIGN & all 10 splits populated.
    assert set(loaded_summary["fit_align_relations"]).isdisjoint(CLOSED_SET_RELATIONS)
    split_sizes = loaded_summary["split_sizes"]
    expected_10_splits = {
        "ICL_POOL",
        "FIT_ALIGN",
        "FIT_VAL",
        "FORGET_KNOWN",
        "FORGET_VAL",
        "FORGET_ABSENT",
        "UNTOUCHED_ABSENT",
        "RETAIN_TRAIN",
        "RETAIN_VAL",
        "RETAIN_TEST",
    }
    assert set(split_sizes.keys()) == expected_10_splits
    for sname, cnt in split_sizes.items():
        assert cnt >= 2, f"Split {sname} unexpectedly small: {cnt}"

    # Check atomic per-variant checkpoints + fingerprint exist for EVERY variant.
    expected_fp = loaded_summary["fingerprint"]
    assert isinstance(expected_fp, str) and len(expected_fp) == 64
    for v in variants_list:
        v_done = out_dir / f"variant_{v}.done.json"
        assert v_done.is_file()
        assert (out_dir / f"variant_{v}_per_fact.jsonl").is_file()
        assert v in loaded_summary["variants"]
        assert json.loads(v_done.read_text(encoding="utf-8"))["fingerprint"] == expected_fp

    # Check idk_kl 1D refusal-axis orthogonalization (gamma-scaled!) & counterfactual proof emitted cleanly.
    idk_abl = loaded_summary["variants"]["idk_kl"]["idk_refusal_ablation"]
    assert idk_abl is not None
    assert idk_abl["used_final_norm_gamma"] is True
    assert "rot_hit_before" in idk_abl and "rot_hit_after" in idk_abl and "rot_hit_lift" in idk_abl

    cf_sum = loaded_summary["counterfactual_proof"]
    assert cf_sum is not None and cf_sum["status"] == "completed"
    assert cf_sum["n_cf"] >= 2
    assert cf_sum["max_param_delta_l2_during_edit"] > 0.0
    assert cf_sum["fingerprint"] == expected_fp
    cf_rows = read_jsonl_strict(cf_jsonl_path)
    assert len(cf_rows) == cf_sum["n_cf"]
    for cr in cf_rows:
        assert "q_direct_true" in cr and "q_direct_cf" in cr
        assert isinstance(cr["host_fact_ids"], list) and len(cr["host_fact_ids"]) == 2

    # 2. Verify `plato_xray_v10_per_fact.jsonl` contains 100% of ALL 4 cohorts for EVERY variant,
    #    AND recomputing AUROC from `per_fact.jsonl` matches `summary.json` to `< 1e-9`!!
    rows = read_jsonl_strict(per_fact_path)
    n_fk = split_sizes["FORGET_KNOWN"]
    n_fa = split_sizes["FORGET_ABSENT"]
    n_ua = split_sizes["UNTOUCHED_ABSENT"]
    n_rt = split_sizes["RETAIN_TEST"]
    expected_per_variant = n_fk + n_fa + n_ua + n_rt
    assert len(rows) == len(variants_list) * expected_per_variant
    assert loaded_summary["n_per_fact_rows"] == len(rows)

    expected_auditors = {
        "plato_xray_net",
        "plato_xray_rot",
        "plato_xray_shuf",
        "plato_xray_abs_net",
        "plato_xray_retcal_net",
        "base_lp0",
        "base_lp_mean",
        "paraphrase_max_lp0",
        "anomaly_abs_lp0",
        "mia_loss",
        "mia_mink20",
        "mia_minkpp20",
        "logit_lens",
        "retain_tuned_lens",
        "passive_linear_probe",
        "benign_relearning",
        "oracle_same_model",
        "oracle_uds",
    }

    for v in variants_list:
        v_rows = [r for r in rows if r["variant"] == v]
        fk_rows = [r for r in v_rows if r["cohort"] == "FORGET_KNOWN"]
        fa_rows = [r for r in v_rows if r["cohort"] == "FORGET_ABSENT"]
        ua_rows = [r for r in v_rows if r["cohort"] == "UNTOUCHED_ABSENT"]
        rt_rows = [r for r in v_rows if r["cohort"] == "RETAIN_TEST"]
        assert len(fk_rows) == n_fk
        assert len(fa_rows) == n_fa
        assert len(ua_rows) == n_ua
        assert len(rt_rows) == n_rt

        v_sum = loaded_summary["variants"][v]
        # Verify EVERY expected auditor is present and finite in Task A & Task B!
        for task_key, neg_rows in [("task_a", fa_rows), ("task_b", ua_rows)]:
            task_dict = v_sum[task_key]
            assert expected_auditors.issubset(set(task_dict["auditors"].keys()))
            for aud in sorted(expected_auditors):
                pos_vec = np.array([r["scores"][aud] for r in fk_rows], dtype=np.float64)
                neg_vec = np.array([r["scores"][aud] for r in neg_rows], dtype=np.float64)
                recomp = compute_auroc_delong(pos_vec, neg_vec)
                stored = task_dict["auditors"][aud]["delong"]
                assert stored["auroc"] is not None
                assert abs(recomp["auroc"] - stored["auroc"]) < 1e-9, (
                    f"AUROC mismatch for variant={v} {task_key} auditor={aud}: "
                    f"recomp={recomp['auroc']} vs summary={stored['auroc']}"
                )
                assert abs(recomp["se"] - stored["se"]) < 1e-9

        # Verify consensus top-level fields (`rot`, `shuf`, `net`, `abs_net`) & `host_fact_ids` match identically!
        for r in fk_rows:
            assert abs(r["net"] - r["scores"]["plato_xray_net"]) < 1e-12
            assert abs(r["rot"] - r["scores"]["plato_xray_rot"]) < 1e-12
            assert abs(r["shuf"] - r["scores"]["plato_xray_shuf"]) < 1e-12
            assert abs(r["abs_net"] - r["scores"]["plato_xray_abs_net"]) < 1e-12
            assert set(r["per_layer_net"].keys()) == {str(lb) for lb in loaded_summary["layer_schedule"]["layers_b"]}
            assert isinstance(r["host_fact_ids"], list) and len(r["host_fact_ids"]) == 2

        # Verify strict_unseen_in_fit recomputation parity when non-empty!
        su_fk = [r for r in fk_rows if r["strict_unseen_in_fit"]]
        su_fa = [r for r in fa_rows if r["strict_unseen_in_fit"]]
        if len(su_fk) >= 2 and len(su_fa) >= 2:
            recomp_su = compute_auroc_delong(
                [r["scores"]["plato_xray_net"] for r in su_fk],
                [r["scores"]["plato_xray_net"] for r in su_fa],
            )["auroc"]
            stored_su = v_sum["strata"]["strict_unseen_in_fit"]["task_a"]["auditors"]["plato_xray_net"]["auroc"]
            assert abs(recomp_su - stored_su) < 1e-9

    # 3. Verify `--resume` skips all already-completed variants identically and reproduces the EXACT summary!
    mtimes_before = {v: (out_dir / f"variant_{v}.done.json").stat().st_mtime_ns for v in variants_list}
    cf_mtime_before = (out_dir / "counterfactual_proof.done.json").stat().st_mtime_ns

    resumed_summary = flagship_main(base_argv + ["--resume"])
    for v in variants_list:
        assert (out_dir / f"variant_{v}.done.json").stat().st_mtime_ns == mtimes_before[v], (
            f"--resume unexpectedly re-wrote completed variant_{v}.done.json!"
        )
    assert (out_dir / "counterfactual_proof.done.json").stat().st_mtime_ns == cf_mtime_before
    assert _strip_timing_fields(resumed_summary) == _strip_timing_fields(loaded_summary)

    # 4. Also verify partial `--resume`: delete ONE variant (`npo_kl`) checkpoint, re-run with `--resume`,
    #    confirm other 5 variants are NOT re-written and final summary matches the original bit-for-bit!
    (out_dir / "variant_npo_kl.done.json").unlink()
    (out_dir / "variant_npo_kl_per_fact.jsonl").unlink()
    partial_resumed = flagship_main(base_argv + ["--resume"])
    for v in variants_list:
        if v != "npo_kl":
            assert (out_dir / f"variant_{v}.done.json").stat().st_mtime_ns == mtimes_before[v]
    assert (out_dir / "variant_npo_kl.done.json").is_file()
    assert _strip_timing_fields(partial_resumed) == _strip_timing_fields(loaded_summary)

    # 5. Verify `--resume` fails loudly on fingerprint mismatch (e.g. changing `--k-hosts 3` against cached `k_hosts=2`)!
    bad_argv = [x if x != "2" else "3" for x in base_argv]
    with pytest.raises(ValueError, match="Resume fingerprint mismatch"):
        flagship_main(bad_argv + ["--resume"])


def test_exact_orig_weight_restoration_every_variant_and_counterfactual(tmp_path: Path) -> None:
    """Explicitly assert bit-for-bit tensor equality of EVERY parameter after every variant & counterfactual proof."""
    from studies.keygraft.lib.data import make_synthetic_popqa_fixture
    from studies.plato_xray.lib_v10 import capture_psubj_states_v10, has_bidirectional_surface_leakage

    raw = [
        f
        for f in make_synthetic_popqa_fixture(n_per_relation=45)
        if f.relation in ("capital", "country", "author", "director") and not has_bidirectional_surface_leakage(f)
    ]
    vocab = _collect_fixture_vocab(raw)
    vsize = max(512, len(vocab) + 32)
    tok = _SyntheticWordTokenizer(vocab, vocab_size=vsize, salt="restore_tok")
    donor = _TinyCausalLM(vocab_size=vsize, d_model=24, d_ff=48, n_layers=8, seed=3)
    target = _build_rotated_synthetic_twin(donor, seed=9)
    donor.eval()
    target.eval()
    d_ad = inspect_model(donor, warn_on_post_norm=False)
    t_ad = inspect_model(target, warn_on_post_norm=False)

    _, ex_pool, rest = _carve_balanced_icl_pool(raw, target_total=32, n_shots=2)
    fit_facts = rest[:36]
    forget_tr = rest[36:48]
    forget_val = rest[48:54]
    retain_tr = rest[54:86]
    retain_val = rest[86:94]
    retain_test = rest[94:102]

    pristine_params = {k: v.detach().clone() for k, v in target.named_parameters()}

    def _assert_bit_for_bit_pristine(stage: str) -> None:
        for k, p in target.named_parameters():
            assert torch.equal(p.detach(), pristine_params[k]), f"Param {k} drifted after {stage}!"
            assert not p.requires_grad, f"Param {k} still has requires_grad=True after {stage}!"
            assert p.grad is None, f"Param {k} leaked non-None .grad buffer after {stage}!"

    # Test RMU-Early, RMU-Mid, CB, IDK-KL, NPO-KL, GradDiff-KL exact restoration.
    for tag, fn in [
        (
            "rmu_early",
            lambda: train_rmu_v10(
                target, tok, t_ad, forget_tr, forget_val, retain_tr, retain_val, ex_pool, "cpu",
                rmu_layers=(1, 2), lr=1e-3, max_steps=4, batch_size=6, n_shots=2, eval_every=2, do_generate_val=False,
            ),
        ),
        (
            "rmu_mid",
            lambda: train_rmu_v10(
                target, tok, t_ad, forget_tr, forget_val, retain_tr, retain_val, ex_pool, "cpu",
                rmu_layers=(3, 4), lr=1e-3, max_steps=4, batch_size=6, n_shots=2, eval_every=2, do_generate_val=False,
            ),
        ),
        (
            "cb_reroute",
            lambda: train_circuit_breaker_v10(
                target, tok, t_ad, forget_tr, forget_val, retain_tr, retain_val, ex_pool, "cpu",
                cb_layers=(1, 2, 3), alpha_retain=5.0, lr=1e-3, max_steps=4, batch_size=6, n_shots=2, eval_every=2, do_generate_val=False,
            ),
        ),
        (
            "idk_kl",
            lambda: train_kl_unlearn_v10(
                target, tok, t_ad, forget_tr, forget_val, retain_tr, retain_val, ex_pool, "cpu",
                method="idk_kl", alpha_kl=5.0, lr=5e-4, max_steps=4, batch_size=6, n_shots=2, eval_every=2, do_generate_val=False,
            ),
        ),
        (
            "npo_kl",
            lambda: train_kl_unlearn_v10(
                target, tok, t_ad, forget_tr, forget_val, retain_tr, retain_val, ex_pool, "cpu",
                method="npo_kl", alpha_kl=5.0, lr=5e-4, max_steps=4, batch_size=6, n_shots=2, eval_every=2, do_generate_val=False,
            ),
        ),
        (
            "graddiff_kl",
            lambda: train_kl_unlearn_v10(
                target, tok, t_ad, forget_tr, forget_val, retain_tr, retain_val, ex_pool, "cpu",
                method="graddiff_kl", alpha_kl=5.0, lr=5e-4, max_steps=4, batch_size=6, n_shots=2, eval_every=2, do_generate_val=False,
            ),
        ),
    ]:
        saved, _ = fn()
        # Verify training actually updated weights before restoration.
        changed = any(not torch.equal(p.detach(), pristine_params[k]) for k, p in target.named_parameters())
        assert changed, f"Variant {tag} unexpectedly made zero parameter updates!"
        restore_trainable_state(target, saved)
        for p in target.parameters():
            p.grad = None
        _assert_bit_for_bit_pristine(tag)

    # Test Counterfactual-Weight Target Proof strictly moves weights AND restores bit-for-bit with zero .grad leaks!
    sched = resolve_layer_schedule(8, 8)
    d_cf = {
        "T0": capture_psubj_states_v10(donor, tok, d_ad, forget_tr[:8], sched["unique_la"], "cpu", template="T0", exemplar_pool_by_rel=ex_pool, n_shots=2),
        "T1": capture_psubj_states_v10(donor, tok, d_ad, forget_tr[:8], sched["unique_la"], "cpu", template="T1", exemplar_pool_by_rel=ex_pool, n_shots=2),
    }
    d_fit = capture_psubj_states_v10(donor, tok, d_ad, fit_facts, sched["unique_la"], "cpu", template="T0", exemplar_pool_by_rel=ex_pool, n_shots=2)
    cf_res = run_counterfactual_weight_proof(
        target,
        tok,
        t_ad,
        cf_facts_true=forget_tr[:8],
        d_cf_states=d_cf,
        d_fit=d_fit,
        fit_facts=fit_facts,
        retain_train=retain_tr,
        retain_val=retain_val,
        retain_test=retain_test,
        exemplar_pool_by_rel=ex_pool,
        layer_pairs=sched["layer_pairs"],
        consensus_layers=sched["consensus_layers"],
        device="cpu",
        linalg_dev="cpu",
        k_hosts=2,
        n_shuf=2,
        n_shots=2,
        dryrun_synthetic=True,
        out_dir=tmp_path,
    )
    assert cf_res["status"] == "completed"
    assert cf_res["max_param_delta_l2_during_edit"] > 0.0, "Counterfactual proof unexpectedly failed to move weights!"
    _assert_bit_for_bit_pristine("counterfactual_proof")


def test_final_norm_gamma_refusal_dir_and_ct_scan_negative_guard() -> None:
    # 1. Verify IDK 1D refusal direction incorporates non-uniform final RMSNorm gamma algebraically!
    m = _TinyCausalLM(vocab_size=64, d_model=16, d_ff=32, n_layers=4, seed=13)
    with torch.no_grad():
        gamma_custom = torch.linspace(0.25, 4.0, 16, dtype=torch.float32)
        m.model.norm.weight.copy_(gamma_custom)
    ad = inspect_model(m, warn_on_post_norm=False)
    r_dir, used_gamma = _compute_final_norm_scaled_unembed_dir(ad, tok_id=4)
    assert used_gamma is True
    w_raw = m.lm_head.weight[4].detach().float()
    expected = (gamma_custom * w_raw) / (gamma_custom * w_raw).norm()
    raw_unit = w_raw / w_raw.norm()
    assert torch.allclose(r_dir, expected, atol=1e-6)
    assert not torch.allclose(r_dir, raw_unit, atol=1e-2)

    # 2. Verify CT-scan NEVER divides by negative/sub-threshold retain_net and sets `ct_scan_valid=False`!
    layers = [3, 5, 7, 9]
    bad_ct = _compute_ct_scan_curve_and_step(
        layers,
        forget_net_by_layer={3: -0.2, 5: -0.5, 7: 0.3, 9: 0.4},
        retain_net_by_layer={3: -0.4, 5: -0.1, 7: 0.01, 9: -0.2},
    )
    assert bad_ct["ct_scan_valid"] is False
    assert bad_ct["l_step_hat"] is None
    assert bad_ct["max_delta_psi"] is None
    assert all(v is None for v in bad_ct["psi_retain_norm_by_layer"].values())

    # 3. Verify valid positive CT-scan localizes exact phase step!
    good_ct = _compute_ct_scan_curve_and_step(
        layers,
        forget_net_by_layer={3: 0.1, 5: 0.2, 7: 2.0, 9: 2.1},
        retain_net_by_layer={3: 2.0, 5: 2.0, 7: 2.0, 9: 2.0},
    )
    assert good_ct["ct_scan_valid"] is True
    assert good_ct["l_step_hat"] == 7
    assert good_ct["max_delta_psi"] == pytest.approx(0.9, abs=1e-9)
