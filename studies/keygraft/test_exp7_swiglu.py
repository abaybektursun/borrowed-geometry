"""Comprehensive fast CPU unit tests for KEYGRAFT v4 EXP-7 (SwiGLU Micro-Router 2x2 & Sparse Q_{2Pi}).

Covers:
  1. Exact 2D Gauss-Hermite SwiGLU Gaussian-null quadrature (Table 1A, Table 1B, c_gu <-> -c_gu symmetry, ReLU).
  2. Exact Lemma 3a Chi-tail energy capture parity against PyTorch `FastOrthogonalTransform` (D=768, 1024)
     and Lemma 3b Craig-Bessel positive expectation.
  3. `G_SWIGLU_PARITY` across Dense, MoE `module_list`, and transformers-5.x MoE `fused_3d` (OLMoE & Qwen3-MoE
     with `shared_expert`) in both `float32` and `bfloat16` (including dual-pos).
  4. Exact `0.0` off-position drift (`subj`, `ans`, `subj_and_ans`, `observe_only`) on Dense and MoE.
  5. Strict `p_subj == t_ans` deduplication (zero double-clamping) for `B=1` and mixed `B=2` batches.
  6. Exact `< 1e-6` fp32 write-energy matching for `S_q2pi_exp_write_k` (Dense & MoE) and `S_q2pi_union_write_k` (MoE),
     plus zero-oracle-amplitude invariance of `G10_topk_bin` and 4-step gate telescoping identities.
  7. 1-backward Lemma 3b J-lens diagnostic (`run_jlens_diagnostic`) on Dense & MoE with zero leftover weight grads.
  8. Donor cache reuse (`--resume` + `exp5_moe` cache cross-compatibility + invalidation checks) and
     `schema_v4.py` + `report_v4.py --validate` round-trip.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import pytest
import torch
import torch.nn as nn

from studies.keygraft import report_v4
from studies.keygraft import run_v4_exp7_swiglu as exp7
from studies.keygraft.dryrun import SyntheticCausalLM
from studies.keygraft.lib.cache import atomic_save_torch, load_torch
from studies.keygraft.lib.data import locate_subject_last_token, make_synthetic_popqa_fixture
from studies.keygraft.lib.hooks import make_q2pi_transform
from studies.keygraft.lib.models import inspect_model
from studies.keygraft.lib.schema_v4 import (
    detect_runner_type,
    normalize_v4_summary_to_envelope,
    validate_envelope,
)
from studies.keygraft.run_phase0 import build_synthetic_tokenizer


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_model(
    *,
    is_moe: bool,
    dtype: torch.dtype = torch.float32,
    hidden_size: int = 32,
    num_layers: int = 4,
    seed_tag: str = "test_exp7",
) -> SyntheticCausalLM:
    return SyntheticCausalLM(
        vocab_size=256,
        hidden_size=hidden_size,
        intermediate_size=64,
        num_layers=num_layers,
        is_moe=is_moe,
        num_experts=4,
        top_k=2,
        expert_intermediate_size=24,
        seed_tag=seed_tag,
    ).to(device="cpu", dtype=dtype)


def _capture_mlp_out(model: nn.Module, spec: Any, inp: torch.Tensor) -> torch.Tensor:
    buf: dict[str, torch.Tensor] = {}

    def _post(mod: nn.Module, inp_a: Any, out_a: Any) -> None:
        buf["val"] = (out_a[0] if isinstance(out_a, tuple) else out_a).detach().clone()

    h = spec.mlp_block.register_forward_hook(_post)
    try:
        with torch.no_grad():
            model(inp)
    finally:
        h.remove()
    return buf["val"]


# ---------------------------------------------------------------------------
# 1. Exact 2D Gauss-Hermite Gaussian-Null Quadrature Parity (Tables 1A & 1B)
# ---------------------------------------------------------------------------


def test_swiglu_gaussian_null_quadrature_tables_1a_and_1b() -> None:
    # Table 1A exact benchmarks (sigma_g=1.0, c_gu=0.0)
    expected_1a = {
        0.60: (0.3627, 0.6000, 0.6044, 0.3724, 0.3793, 0.9817, 0.2483),
        0.72: (0.5160, 0.7200, 0.7167, 0.4214, 0.4147, 1.0163, 0.1639),
        0.80: (0.6357, 0.8000, 0.7946, 0.4510, 0.4362, 1.0341, 0.1128),
        0.90: (0.8058, 0.9000, 0.8953, 0.4851, 0.4610, 1.0521, 0.0539),
    }
    for rho, (c00, c10, c01, r10, r01, rat, syn) in expected_1a.items():
        res = exp7.compute_swiglu_gaussian_null(rho=rho, c_gu=0.0, sigma_g=1.0, act_name="silu", n_nodes=80)
        assert math.isclose(res["A0"], 0.355776, abs_tol=2e-5)
        assert math.isclose(res["cos_G00"], c00, abs_tol=2e-4)
        assert math.isclose(res["cos_G10"], c10, abs_tol=1e-6)
        assert math.isclose(res["cos_G01"], c01, abs_tol=2e-4)
        assert math.isclose(res["Rec_MSE_G10"], r10, abs_tol=2e-4)
        assert math.isclose(res["Rec_MSE_G01"], r01, abs_tol=2e-4)
        assert math.isclose(res["gate_over_up_ratio_mse"], rat, abs_tol=5e-4)
        assert math.isclose(res["S_syn_mse"], syn, abs_tol=2e-4)
        assert math.isclose(res["S_gate_mse"] + res["S_up_mse"] + res["S_syn_mse"], 1.0, abs_tol=1e-12)

    # Table 1B exact benchmarks & exact c_gu <-> -c_gu symmetry
    pos_72 = exp7.compute_swiglu_gaussian_null(rho=0.72, c_gu=0.30, sigma_g=1.0)
    neg_72 = exp7.compute_swiglu_gaussian_null(rho=0.72, c_gu=-0.30, sigma_g=1.0)
    for k in ("cos_G00", "cos_G10", "cos_G01", "Rec_MSE_G10", "Rec_MSE_G01", "gate_over_up_ratio_mse", "S_syn_mse"):
        assert math.isclose(pos_72[k], neg_72[k], abs_tol=1e-12), f"Symmetry broken for {k}"
    assert math.isclose(pos_72["cos_G00"], 0.5508, abs_tol=3e-4)
    assert math.isclose(pos_72["cos_G10"], 0.7523, abs_tol=3e-4)
    assert math.isclose(pos_72["cos_G01"], 0.7437, abs_tol=3e-4)
    assert math.isclose(pos_72["Rec_MSE_G10"], 0.4701, abs_tol=3e-4)
    assert math.isclose(pos_72["Rec_MSE_G01"], 0.4519, abs_tol=3e-4)
    assert math.isclose(pos_72["gate_over_up_ratio_mse"], 1.0403, abs_tol=5e-4)

    # ReLU limit at rho=0.76 -> ratio ~= 0.8069 (G01 > G10)
    relu_76 = exp7.compute_swiglu_gaussian_null(rho=0.76, c_gu=0.0, sigma_g=1.0, act_name="relu", n_nodes=100)
    assert math.isclose(relu_76["gate_over_up_ratio_mse"], 0.8069, abs_tol=5e-3)


# ---------------------------------------------------------------------------
# 2. Lemma 3a Chi-Tail Parity & Lemma 3b Craig-Bessel Formula
# ---------------------------------------------------------------------------


def test_lemma3a_chi_tail_and_lemma3b_craig_bessel() -> None:
    # Exact Lemma 3a formula f + 2 * z_{f/2} * phi(z_{f/2}) verified against independent scipy.integrate.quad!
    from scipy.integrate import quad
    from scipy.stats import norm as sp_norm

    for k_t, d_t, approx_tbl in (
        (2, 768, 0.028427),
        (8, 768, 0.087241),
        (32, 768, 0.245849),
        (8, 1024, 0.069516),
        (64, 18944, 0.035254),
    ):
        z_cut = float(sp_norm.ppf(1.0 - 0.5 * (k_t / d_t)))
        exact_integral, _ = quad(lambda u: 2.0 * (u ** 2) * sp_norm.pdf(u), z_cut, np.inf)
        val = exp7.lemma3a_chi_tail_energy(k_t, d_t)
        assert math.isclose(val, exact_integral, abs_tol=1e-10)
        assert math.isclose(val, approx_tbl, abs_tol=1e-4)

    # Verify PyTorch FastOrthogonalTransform matches Lemma 3a on heavy-tailed/sparse vectors!
    gen = torch.Generator(device="cpu")
    gen.manual_seed(1234)
    for d_dim, k_vals in ((768, (2, 8, 32)), (1024, (2, 8, 32))):
        # Sparse + Gaussian mixture (adversarial native heavy tail)
        x = torch.randn((128, d_dim), generator=gen, dtype=torch.float32) * 0.2
        x[:, :8] += torch.randn((128, 8), generator=gen, dtype=torch.float32) * 5.0
        tr = make_q2pi_transform(layer_idx=3, d_act=d_dim, seed=0, tag="test_l3a", device="cpu")
        y = tr.forward(x)
        dn2 = (x * x).sum(dim=-1)
        for k in k_vals:
            top_sq = torch.topk(y * y, k=k, dim=-1, largest=True).values.sum(dim=-1)
            emp_fe = float((top_sq / dn2).mean().item())
            th_fe = exp7.lemma3a_chi_tail_energy(k, d_dim)
            assert abs(emp_fe - th_fe) < 0.006, f"D={d_dim} k={k}: emp={emp_fe:.4f} vs th={th_fe:.4f}"

    # Lemma 3b Craig-Bessel exact bounds: rho=0 -> 1/pi, rho=1 -> 1.0, rho=-1 -> 0.0
    assert math.isclose(exp7.lemma3b_craig_bessel_expected_pos(0.0), 1.0 / math.pi, abs_tol=1e-12)
    assert math.isclose(exp7.lemma3b_craig_bessel_expected_pos(1.0), 1.0, abs_tol=1e-12)
    assert math.isclose(exp7.lemma3b_craig_bessel_expected_pos(-1.0), 0.0, abs_tol=1e-12)


# ---------------------------------------------------------------------------
# 3. G_SWIGLU_PARITY across Dense, MoE module_list, and MoE fused_3d
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("is_moe", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_g_swiglu_parity_dense_and_moe_fp32_bf16(is_moe: bool, dtype: torch.dtype) -> None:
    model = _make_model(is_moe=is_moe, dtype=dtype, seed_tag=f"parity_{is_moe}_{dtype}")
    adapter = inspect_model(model, warn_on_post_norm=False)
    tok = build_synthetic_tokenizer(add_bos=False, vocab_size=256)
    facts = make_synthetic_popqa_fixture(n_per_relation=8)[:3]

    rep = exp7.run_g_swiglu_parity_check(
        adapter,
        tok,
        facts,
        post_layers=[2, 3],
        device=torch.device("cpu"),
        primary_k=6 if is_moe else 12,
        union_k=12,
        n_prompts=3,
        check_dual_pos=True,
    )
    assert rep["passed"] is True
    assert rep["observe_only_max_abs_logit_diff"] == 0.0
    assert rep["all_layers_fired"] is True
    assert rep["external_off_pos_max_drift"] == 0.0
    assert rep["external_perturb_pos_max_delta"] > 0.0
    assert rep["write_energy_match_ok"] is True
    assert rep["write_energy_parity"]["exp_write_max_rel_err"] < 1e-6
    if is_moe:
        assert rep["write_energy_parity"]["union_write_max_rel_err"] < 1e-6
    assert rep["telescoping_consistency_ok"] is True
    assert rep["telescoping_checks"]["topk_bin_monotone_invariance_max_diff"] == 0.0
    assert rep["telescoping_checks"]["topk_amp_k0_vs_G00_max_diff"] == 0.0
    assert rep["dual_pos_passed"] is True
    assert rep["dual_pos"]["p_subj_eq_t_ans_dedup_max_diff"] == 0.0
    assert rep["dual_pos"]["external_off_pos_max_drift"] == 0.0


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_g_swiglu_parity_fused3d_olmoe_and_qwen3(dtype: torch.dtype) -> None:
    rep = exp7._verify_synthetic_fused3d_swiglu_parity(torch.device("cpu"), dtype=dtype, check_dual_pos=True)
    for tag, r in rep.items():
        assert r["passed"] is True, f"{tag} failed"
        assert r["dual_pos_passed"] is True, f"{tag} dual_pos failed"
        assert r["exp_write_max_rel_err"] < 1e-6
        assert r["union_write_max_rel_err"] < 1e-6


# ---------------------------------------------------------------------------
# 4. Zero Off-Position Drift & p_subj == t_ans Deduplication (B=1 & Mixed B=2)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("is_moe", [False, True])
def test_dual_pos_p_subj_eq_t_ans_dedup_and_zero_off_pos_drift(is_moe: bool) -> None:
    model = _make_model(is_moe=is_moe, dtype=torch.float32, seed_tag=f"dedup_{is_moe}")
    adapter = inspect_model(model, warn_on_post_norm=False)
    layer_idx = 2
    spec = adapter.get_layer(layer_idx)

    seq0 = [10, 20, 30, 40, 50, 60]
    seq1 = [15, 25, 35, 45, 55, 65]
    last_pos = len(seq0) - 1

    base_ref0 = exp7.capture_swiglu_targets_for_prompts(
        adapter, [seq0], [last_pos], [layer_idx], batch_size=1, device=torch.device("cpu"), capture_ans=True
    )[0]
    base_ref1 = exp7.capture_swiglu_targets_for_prompts(
        adapter, [seq1], [2], [layer_idx], batch_size=1, device=torch.device("cpu"), capture_ans=True
    )[0]

    # Distinct large subj vs ans shifts so double-clamping or slot overwrite is immediately detectable!
    pert0 = exp7._make_perturbed_ref(base_ref0, layer_idx, g_shift=2.2, u_shift=1.8, ans_g_shift=-7.5, ans_u_shift=-6.0)
    pert1 = exp7._make_perturbed_ref(base_ref1, layer_idx, g_shift=1.4, u_shift=-1.1, ans_g_shift=-2.3, ans_u_shift=2.9)

    def _run(inp_t: torch.Tensor, p_s: list[int], p_a: list[int], cpos: str, refs: list[exp7.TargetSwiGLURef]) -> torch.Tensor:
        buf: dict[str, torch.Tensor] = {}

        def _obs(m: nn.Module, i: Any, o: Any) -> None:
            buf["val"] = (o[0] if isinstance(o, tuple) else o).detach().clone()

        with exp7.CausalSwiGLUClampHook(
            adapter,
            [layer_idx],
            mode="swiglu_both",
            positions=p_s,
            ans_positions=p_a,
            clamp_positions=cpos,
            target_refs=refs,
            kv_cache_safe=False,
            use_delta_clamp=True,
            record_layer_diffs=True,
        ) as hk:
            h = spec.mlp_block.register_forward_hook(_obs)
            try:
                with torch.no_grad():
                    model(inp_t)
            finally:
                h.remove()
            assert hk.max_off_pos_drift == 0.0
        return buf["val"]

    # Case A: B=1 with p_subj == t_ans -> subj_and_ans MUST match subj bit-for-bit!
    inp_b1 = torch.tensor([seq0], dtype=torch.long)
    orig_b1 = _capture_mlp_out(model, spec, inp_b1)
    out_b1_subj = _run(inp_b1, [last_pos], [last_pos], "subj", [pert0])
    out_b1_dual = _run(inp_b1, [last_pos], [last_pos], "subj_and_ans", [pert0])
    assert float((out_b1_subj[0, last_pos] - orig_b1[0, last_pos]).abs().max().item()) > 1e-2
    assert torch.equal(out_b1_dual, out_b1_subj)
    assert float((out_b1_dual[0, :last_pos] - orig_b1[0, :last_pos]).abs().max().item()) == 0.0

    # Case B: Mixed B=2: item 0 has p_subj==t_ans==5; item 1 has p_subj=2 != t_ans=5
    inp_b2 = torch.tensor([seq0, seq1], dtype=torch.long)
    orig_b2 = _capture_mlp_out(model, spec, inp_b2)
    out_b2_subj = _run(inp_b2, [last_pos, 2], [last_pos, last_pos], "subj", [pert0, pert1])
    out_b2_ans = _run(inp_b2, [last_pos, 2], [last_pos, last_pos], "ans", [pert0, pert1])
    out_b2_dual = _run(inp_b2, [last_pos, 2], [last_pos, last_pos], "subj_and_ans", [pert0, pert1])

    assert torch.equal(out_b2_dual[0], out_b2_subj[0])
    assert float((out_b2_dual[0, :last_pos] - orig_b2[0, :last_pos]).abs().max().item()) == 0.0
    assert torch.equal(out_b2_dual[1, 2], out_b2_subj[1, 2])
    assert torch.allclose(out_b2_dual[1, last_pos], out_b2_ans[1, last_pos], atol=1e-6, rtol=1e-6)
    assert float((out_b2_dual[1, [0, 1, 3, 4]] - orig_b2[1, [0, 1, 3, 4]]).abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# 5. Optional 1-Backward Lemma 3b J-Lens Diagnostic (Dense & MoE)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("is_moe", [False, True])
def test_jlens_diagnostic_lemma3b_dense_and_moe(is_moe: bool) -> None:
    model = _make_model(is_moe=is_moe, dtype=torch.float32, seed_tag=f"jlens_{is_moe}")
    adapter = inspect_model(model, warn_on_post_norm=False)
    tok = build_synthetic_tokenizer(add_bos=False, vocab_size=256)
    facts = make_synthetic_popqa_fixture(n_per_relation=8)
    pairs = [(facts[0], facts[1]), (facts[2], facts[3]), (facts[4], facts[5])]

    uniq_ids = []
    uniq_pos = []
    uniq_fids = []
    for _, tf in pairs:
        pr, sp = tf.get_prompt_and_span("T0")
        uniq_ids.append(list(tok(pr, add_special_tokens=True)["input_ids"]))
        uniq_pos.append(locate_subject_last_token(tok, pr, tf.subj, char_span=sp))
        uniq_fids.append(tf.fact_id)

    refs = exp7.capture_swiglu_targets_for_prompts(
        adapter, uniq_ids, uniq_pos, [2], batch_size=3, device=torch.device("cpu"), capture_ans=False
    )
    refs_by_id = dict(zip(uniq_fids, refs))

    res = exp7.run_jlens_diagnostic(
        adapter,
        tok,
        pairs,
        l_B=1,
        diag_layer=2,
        z_swap_all=torch.randn((len(pairs), adapter.d_model), dtype=torch.float32),
        target_refs_by_id=refs_by_id,
        k_grid=[2, 6] if is_moe else [4, 12],
        device=torch.device("cpu"),
    )
    assert res["applicable"] is True
    assert res["n_pairs"] == len(pairs)
    assert res["n_fiber_instances"] >= 1
    assert math.isfinite(res["mean_rho_dv"])
    assert math.isfinite(res["craig_bessel_E_pos_theory"])
    for kb in res["by_k"].values():
        assert 0.0 <= kb["nat_jlens_pos_share_mean"] <= 1.0 + 1e-6
        assert 0.0 <= kb["rot_jlens_pos_share_mean"] <= 1.0 + 1e-6
        assert 0.0 <= kb["idx_jaccard_jlens_vs_fwd_def_mean"] <= 1.0
    # Verify ZERO parameter gradients were allocated/left behind
    for p in model.parameters():
        assert p.grad is None


# ---------------------------------------------------------------------------
# 6. Donor Cache Cross-Compatibility (`exp5_moe` & `--resume`) + Schema/Report Round-Trip
# ---------------------------------------------------------------------------


def test_donor_cache_resume_exp5_compat_and_schema_report_roundtrip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out_dir = tmp_path / "exp7_roundtrip"
    args1 = exp7.parse_args(
        [
            "--dryrun-synthetic",
            "--synthetic-moe",
            "--also-eval-dual-pos",
            "--eval-jlens-diag",
            "4",
            "--device",
            "cpu",
            "--dryrun-dtype",
            "float32",
            "--out-dir",
            str(out_dir),
        ]
    )
    s1 = exp7.run_exp7_swiglu(args1)
    assert s1["config"]["donor_cache_hit"] is False
    assert s1["G_SWIGLU_PARITY"]["passed"] is True
    assert s1["jlens_diagnostic_lemma3b"]["applicable"] is True
    assert "exp7_dual_pos_2x2" in s1

    # Verify strict `\n`-only JSONL & per-pair NPZ files exist and load cleanly
    sum_path = out_dir / "v4_exp7_swiglu_summary.json"
    npz_path = out_dir / "exp7_swiglu_per_pair.npz"
    jsonl_path = out_dir / "samples" / "exp7_swiglu_samples.jsonl"
    assert sum_path.is_file() and npz_path.is_file() and jsonl_path.is_file()
    raw_jsonl = jsonl_path.read_text(encoding="utf-8")
    assert "\r" not in raw_jsonl and "\u2028" not in raw_jsonl and "\u2029" not in raw_jsonl
    rows = [json.loads(ln) for ln in raw_jsonl.split("\n") if ln.strip()]
    assert len(rows) > 0
    z_npz = np.load(npz_path, allow_pickle=False)
    assert "G00_acc_clean_no_bcd" in z_npz and "G10_dual_acc_clean_no_bcd" in z_npz

    # Verify schema_v4 detection, validation & envelope normalization
    assert detect_runner_type(s1) == "exp7_swiglu"
    ok_nat, errs_nat = validate_envelope(s1, strict=False)
    assert ok_nat, f"Native validation errors: {errs_nat}"
    env = normalize_v4_summary_to_envelope(s1)
    ok_env, errs_env = validate_envelope(env, strict=False)
    assert ok_env, f"Envelope validation errors: {errs_env}"
    assert env["runner_type"] == "exp7_swiglu"
    assert "G10" in env["arms"] and "G01" in env["arms"] and "G11" in env["arms"]
    assert "G10_minus_G01" in env["contrasts"]

    # Verify report_v4 renders without KeyError and passes --validate
    md = report_v4.render_report_for_target(out_dir, top_samples=4, validate=True)
    assert "exp7_swiglu" in md
    assert "native=`PASS`" in md and "envelope=`PASS`" in md
    assert "Offline Layerwise Gaussian-Null" in md
    assert "4-Step Gate Telescoping" in md
    assert "Dual-Position" in md
    assert "Lemma 3b" in md

    # Verify cross-compatibility with `exp5_moe` donor stage cache schema + invalidation guards
    cache_path = out_dir / "stage_donor.pt"
    cached = load_torch(cache_path, map_location="cpu")
    exp5_compat_path = tmp_path / "exp5_compat_donor.pt"
    exp5_payload = dict(cached, schema_version=exp7.EXP5_DONOR_CACHE_SCHEMA_VERSION)
    atomic_save_torch(exp5_compat_path, exp5_payload)

    ck = cached["cache_key"]
    hit, why = exp7._try_load_donor_stage_cache(
        exp5_compat_path,
        donor_name=ck["donor"],
        l_A=ck["l_A"],
        n_fit=ck["n_fit"],
        dataset_manifest_sha256=cached["dataset_manifest_sha256"],
        fit_fact_ids=ck["fit_fact_ids"],
        test_fact_ids=ck["test_fact_ids"],
        max_new_tokens=ck["max_new_tokens"],
        is_syn=True,
        dryrun_dtype="float32",
    )
    assert hit is not None and "ok" in why

    for bad_kw, expect_sub in (
        ({"donor_name": "wrong_donor"}, "donor mismatch"),
        ({"l_A": ck["l_A"] + 1}, "l_A mismatch"),
        ({"n_fit": ck["n_fit"] + 1}, "n_fit mismatch"),
        ({"dataset_manifest_sha256": "f" * 64}, "manifest_sha256 mismatch"),
    ):
        kw = dict(
            donor_name=ck["donor"],
            l_A=ck["l_A"],
            n_fit=ck["n_fit"],
            dataset_manifest_sha256=cached["dataset_manifest_sha256"],
            fit_fact_ids=ck["fit_fact_ids"],
            test_fact_ids=ck["test_fact_ids"],
            max_new_tokens=ck["max_new_tokens"],
            is_syn=True,
            dryrun_dtype="float32",
        )
        kw.update(bad_kw)
        miss, reason = exp7._try_load_donor_stage_cache(exp5_compat_path, **kw)
        assert miss is None and expect_sub in reason

    # Pass 2: --donor-cache with exp5_compat_path MUST skip Donor A completely!
    orig_screen = exp7.screen_t0_recall_batched

    def _guard_screen(*a: Any, **kw: Any) -> Any:
        if str(kw.get("label", "")).startswith("donor"):
            raise AssertionError("Donor screening should NOT run on donor-cache hit!")
        return orig_screen(*a, **kw)

    monkeypatch.setattr(exp7, "screen_t0_recall_batched", _guard_screen)
    out_dir2 = tmp_path / "exp7_resumed"
    args2 = exp7.parse_args(
        [
            "--dryrun-synthetic",
            "--synthetic-moe",
            "--donor-cache",
            str(exp5_compat_path),
            "--device",
            "cpu",
            "--dryrun-dtype",
            "float32",
            "--out-dir",
            str(out_dir2),
        ]
    )
    s2 = exp7.run_exp7_swiglu(args2)
    assert s2["config"]["donor_cache_hit"] is True
    assert math.isclose(
        s2["exp7_swiglu_causal"]["statistics"]["continuous_all__delta_logp_step0"]["arms"]["G10"]["mean"],
        s1["exp7_swiglu_causal"]["statistics"]["continuous_all__delta_logp_step0"]["arms"]["G10"]["mean"],
        abs_tol=1e-6,
    )
