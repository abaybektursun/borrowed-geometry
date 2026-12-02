"""Mandatory Pre-GPU Gate-2 CPU Test Suite for U1 Stage-2 MoE (`studies/attribution_leakage/`).

Covers all four required Stage-2 verification suites:
  1. `test_extract_moe_native_basis_both_layouts`:
     Verifies exact `extract_moe_native_basis_fp32` reconstruction identity
     (`max_rel_err < 1e-5`), unit-norm columns, sparsity bound (`<= K * d_ff`),
     and `w_down_svd` orthonormality on BOTH `module_list` MoE (`SyntheticCausalLM(..., is_moe=True)`)
     AND `fused_3d` Qwen3MoE (`SyntheticQwen3MoeCausalLM` + `nn.Linear`-router `fused_3d` MoE),
     plus fail-loud guard on mismatched outputs.
  2. `test_tiled_gram_qresid_and_phase_b_parity`:
     Verifies `131k`-style multi-tile `compute_tiled_gram_fp64`,
     `solve_tiled_min_norm_coords_fp64` (`Q_resid`), `compute_tiled_empirical_frame_metrics`,
     AND `stage_phase_b_tiled_arms` match brute-force dense matrix math &
     `attribution_selectors.compute_selector_arms` across ALL 8 selectors x ALL 7 variants
     to `< 1e-5`.
  3. `test_theorem1_star_bessel_1M_scale`:
     Verifies exact `Theorem 1*` Bessel-K0 prediction at `d=2048, D=1048576, k=(16, 64, 256)`
     (`0.2629, 0.4514, 0.6802`), plus monotonic overcompleteness scaling across
     `w_down_svd (2,048)` -> `moe_native_neurons (98,304)` -> `moe_sae_1M (1,048,576)`.
  4. `test_stage2_moe_dryrun_parity_and_resume`:
     Runs full `run_u1_stage2_moe.py --dryrun-synthetic --device cpu --dtype float32
     --n-eval 6 --k-grid 4,8` across BOTH `in_dist_cf` and `mib_ioi` and ALL 3 bases ->
     strict `audit_u1_parity.py` (`passed=True, n_errors=0`, WITHOUT `--allow-synthetic`!) ->
     `report_u1.py` (zero KeyError) -> `--resume` (`n_computed_units == 0`).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from studies.keygraft.dryrun import SyntheticCausalLM
from studies.keygraft.lib.hooks import make_q2pi_transform
from studies.keygraft.lib.models import inspect_model

from studies.attribution_leakage import audit_u1_parity, report_u1, run_u1_stage2_moe
from studies.attribution_leakage.attribution_selectors import (
    SUPPORTED_SELECTORS,
    SelectorSignals,
    compute_selector_arms,
)
from studies.attribution_leakage.basis_algebra import (
    U1BasisContext,
    materialize_orthogonal_matrix,
    sample_matched_pure_noise_delta_c,
    solve_min_norm_dict_coords,
)
from studies.attribution_leakage.relp_autograd import verify_relp_euler_conservation
from studies.attribution_leakage.run_u1_stage2_moe import (
    SyntheticQwen3MoeCausalLM,
    compute_tiled_empirical_frame_metrics,
    compute_tiled_gram_fp64,
    extract_moe_native_basis_fp32,
    extract_moe_unit_dictionary_fp32,
    solve_tiled_min_norm_coords_fp64,
    stage_phase_b_tiled_arms,
)
from studies.attribution_leakage.schema import (
    bessel_alpha_k,
    compute_empirical_frame_metrics,
    predict_theorem1_star_cosine,
)
from studies.attribution_leakage.tests.test_u1_gate2 import SyntheticFused3DMoECausalLM


# ===========================================================================
# Test 1: Exact Routed Native MoE Basis on `module_list` AND `fused_3d` MoE
# ===========================================================================


def test_extract_moe_native_basis_both_layouts() -> None:
    d_model = 48
    n_tok = 10
    gen = torch.Generator(device="cpu").manual_seed(20261202)
    h_post_ln2 = torch.randn((n_tok, d_model), generator=gen, dtype=torch.float32)

    models: list[tuple[str, nn.Module, str, int, int, int]] = [
        (
            "module_list_synthetic_causal_lm",
            SyntheticCausalLM(
                vocab_size=96,
                hidden_size=d_model,
                intermediate_size=96,
                num_layers=3,
                num_heads=4,
                is_moe=True,
                num_experts=6,
                top_k=2,
                expert_intermediate_size=24,
                seed_tag="stage2_modlist_test",
            ),
            "module_list",
            6,
            2,
            24,
        ),
        (
            "fused_3d_qwen3_topk_router",
            SyntheticQwen3MoeCausalLM(
                vocab_size=96,
                hidden_size=d_model,
                num_layers=3,
                num_heads=4,
                num_experts=8,
                top_k=3,
                expert_dim=20,
                seed=77,
            ),
            "fused_3d",
            8,
            3,
            20,
        ),
        (
            "fused_3d_linear_router",
            SyntheticFused3DMoECausalLM(
                vocab_size=96,
                hidden_size=d_model,
                num_layers=3,
                num_heads=4,
                num_experts=6,
                top_k=2,
                expert_dim=24,
                seed=99,
            ),
            "fused_3d",
            6,
            2,
            24,
        ),
    ]

    for label, model, exp_fmt, n_exp, top_k, d_ff in models:
        model.eval()
        adapter = inspect_model(model, warn_on_post_norm=False)
        assert adapter.is_moe, f"{label}: inspect_model did not detect MoE"
        assert adapter.get_layer(1).experts_format == exp_fmt

        moe_dict = extract_moe_unit_dictionary_fp32(model, layer_idx=1, out_device="cpu")
        assert moe_dict["experts_format"] == exp_fmt
        assert moe_dict["d_basis"] == n_exp * d_ff
        assert moe_dict["W_moe_unit"].shape == (d_model, n_exp * d_ff)
        assert moe_dict["W_dec_unit"].shape == (n_exp * d_ff, d_model)
        assert moe_dict["max_unit_norm_dev"] < 1e-5, (
            f"{label}: non-unit columns max_dev={moe_dict['max_unit_norm_dev']:.3e}"
        )
        assert moe_dict["svd_orth_err"] < 1e-5, (
            f"{label}: w_down_svd orth_err={moe_dict['svd_orth_err']:.3e}"
        )

        # Direct column-norm verification on W_moe_unit
        col_n = torch.linalg.norm(moe_dict["W_moe_unit"], dim=0)
        assert float((col_n - 1.0).abs().max().item()) < 1e-5

        res = extract_moe_native_basis_fp32(
            model,
            layer_idx=1,
            h_pre_mlp=h_post_ln2,
            moe_dict=moe_dict,
            out_device="cpu",
            max_rel_err_fail=1e-4,
        )
        assert res["max_rel_err"] < 1e-5, (
            f"{label}: reconstruction max_rel_err={res['max_rel_err']:.3e} >= 1e-5"
        )
        assert res["max_nnz"] <= top_k * d_ff, (
            f"{label}: max_nnz={res['max_nnz']} > top_k * d_ff = {top_k * d_ff}"
        )
        assert res["c_native"].shape == (n_tok, n_exp * d_ff)

        # Verify direct dense matmul `c_native @ W_moe_unit.T` matches `moe_out_ref` to < 1e-5!
        direct_recon = res["c_native"] @ res["W_moe_unit"].transpose(0, 1)
        direct_rel_err = float(
            (
                torch.linalg.norm(direct_recon - res["moe_out_ref"], dim=-1)
                / torch.linalg.norm(res["moe_out_ref"], dim=-1).clamp_min(1e-12)
            )
            .max()
            .item()
        )
        assert direct_rel_err < 1e-5, f"{label}: direct matmul rel_err={direct_rel_err:.3e} >= 1e-5"

        # Verify fail-loud guard catches mismatched `expected_moe_out`
        with pytest.raises(AssertionError, match="mismatch"):
            extract_moe_native_basis_fp32(
                model,
                layer_idx=1,
                h_pre_mlp=h_post_ln2,
                expected_moe_out=-res["moe_out_ref"],
                moe_dict=moe_dict,
                out_device="cpu",
            )

        # Verify RelP exact Euler degree-1 conservation on our synthetic Qwen3MoE model too!
        if label == "fused_3d_qwen3_topk_router":
            inp_ids = torch.tensor([[1, 5, 11, 23, 7]], dtype=torch.long)
            euler = verify_relp_euler_conservation(model, inp_ids, target_token_id=9, tol=1e-5)
            assert euler["passed"] is True, f"RelP Euler conservation failed on Qwen3MoE: {euler}"


# ===========================================================================
# Test 2: Tiled Gram `G_W`, Tiled `Q_resid`, Tiled Frame Metrics, & Phase B Parity
# ===========================================================================


def test_tiled_gram_qresid_and_phase_b_parity() -> None:
    d_model = 40
    d_basis = 512
    n_items = 8
    tile_size = 128  # 4 explicit tiles (exact 131k-style multi-tile streaming!)

    gen = torch.Generator(device="cpu").manual_seed(314159)
    # Build anisotropic overcomplete dictionary with exact unit-norm rows
    skew = torch.linspace(0.4, 2.5, d_model, dtype=torch.float32)
    w_raw = torch.randn((d_basis, d_model), generator=gen, dtype=torch.float32) * skew.unsqueeze(0)
    w_dec_unit = F.normalize(w_raw, dim=-1, eps=1e-12).contiguous()  # [D, d]
    w_unit = w_dec_unit.transpose(0, 1).contiguous()  # [d, D]

    # 1. Exact tiled fp64 Gram `G_W` vs brute-force dense `W_unit @ W_unit.T`
    g_w_tiled, mu_w_tiled = compute_tiled_gram_fp64(w_dec_unit, tile_size=tile_size, compute_device="cpu")
    g_w_dense = w_unit.double() @ w_unit.double().transpose(0, 1)
    gram_rel_err = float(
        (torch.linalg.norm(g_w_tiled - g_w_dense) / torch.linalg.norm(g_w_dense).clamp_min(1e-12)).item()
    )
    assert gram_rel_err < 1e-10, f"Tiled G_W mismatch: rel_err={gram_rel_err:.3e}"
    assert float((mu_w_tiled - w_dec_unit.double().mean(dim=0)).abs().max().item()) < 1e-12

    # 2. Exact tiled `Q_resid` min-norm solve vs brute-force `basis_algebra.solve_min_norm_dict_coords`
    q_res_tr = make_q2pi_transform(layer_idx=30, d_act=d_model, seed=11, tag="t2_qres", device="cpu")
    q_res_mat = materialize_orthogonal_matrix(q_res_tr, device="cpu")
    delta_m = torch.randn((n_items, d_model), generator=gen, dtype=torch.float32)
    target_rot = delta_m @ q_res_mat

    dc_qres_tiled, qr_stats = solve_tiled_min_norm_coords_fp64(
        w_dec_unit,
        target_rot,
        G_W_fp64=g_w_tiled,
        ridge_rel=1e-8,
        tile_size=tile_size,
        compute_device="cpu",
    )
    dc_qres_dense = solve_min_norm_dict_coords(
        w_unit, target_rot, is_orthonormal=False, ridge_rel=1e-8, dict_chunk_size=d_basis
    )
    solve_diff = float((dc_qres_tiled - dc_qres_dense).abs().max().item())
    assert solve_diff < 1e-5, f"Tiled Q_resid solve diff vs brute-force: {solve_diff:.3e} >= 1e-5"
    assert qr_stats["max_recon_rel_err"] < 1e-5

    # Verify `(dc_qres @ W_dec_unit) @ Q_resid^T == delta_m` to `< 1e-5`
    recon_delta_m = (dc_qres_tiled @ w_dec_unit) @ q_res_mat.transpose(0, 1)
    recon_err = float(
        (
            torch.linalg.norm(recon_delta_m - delta_m, dim=-1)
            / torch.linalg.norm(delta_m, dim=-1).clamp_min(1e-12)
        )
        .max()
        .item()
    )
    assert recon_err < 1e-5, f"Q_resid roundtrip error={recon_err:.3e} >= 1e-5"

    # 3. Exact tiled `compute_empirical_frame_metrics` vs brute-force `schema.compute_empirical_frame_metrics`
    g_meth = torch.randn((n_items, d_model), generator=gen, dtype=torch.float32)
    g_eval = torch.randn((n_items, d_model), generator=gen, dtype=torch.float32)
    fm_dense = compute_empirical_frame_metrics(w_unit, g_meth, g_eval)
    fm_tiled_stream = compute_tiled_empirical_frame_metrics(
        w_dec_unit, g_w_tiled, g_meth, g_eval, mu_w_fp64=mu_w_tiled, tile_size=tile_size, compute_device="cpu"
    )
    fm_tiled_precomp = compute_tiled_empirical_frame_metrics(
        w_dec_unit,
        g_w_tiled,
        g_meth,
        g_eval,
        mu_w_fp64=mu_w_tiled,
        u_precomputed=g_meth @ w_unit,
        tile_size=tile_size,
        compute_device="cpu",
    )
    for key in (
        "lam_eff",
        "lam_eff_se",
        "rayleigh_lam",
        "cos_sg_grad",
        "cos_sg_grad_se",
        "cos_g_grad",
        "u_kurtosis",
        "u_raw_kurtosis",
    ):
        assert abs(fm_tiled_stream[key] - fm_dense[key]) < 1e-5, (
            f"Stream frame metric {key} mismatch: {fm_tiled_stream[key]} vs {fm_dense[key]}"
        )
        assert abs(fm_tiled_precomp[key] - fm_dense[key]) < 1e-5, (
            f"Precomp frame metric {key} mismatch: {fm_tiled_precomp[key]} vs {fm_dense[key]}"
        )

    # 4. Exact parity of `stage_phase_b_tiled_arms` vs `attribution_selectors.compute_selector_arms`
    #    across ALL 8 selectors x ALL 7 variants!
    # Sparse native delta_c (simulating TopK SAE / routed MoE sparsity so per_item_k_cap is exercised!)
    dc_nat = torch.zeros((n_items, d_basis), dtype=torch.float32)
    for i in range(n_items):
        active = torch.randperm(d_basis, generator=gen)[:12]
        dc_nat[i, active] = torch.randn((12,), generator=gen, dtype=torch.float32)

    pure_noise_dc = sample_matched_pure_noise_delta_c(dc_nat, seed_parts=("stage2_parity_test",))
    q2pi_a = make_q2pi_transform(layer_idx=30, d_act=d_basis, seed=19, tag="t2_q2pi", device="cpu")
    q2pi_b = make_q2pi_transform(layer_idx=30, d_act=d_basis, seed=19, tag="t2_q2pi", device="cpu")

    sigs = SelectorSignals(
        grad_atp=g_meth,
        grad_relp_no_ah=torch.randn((n_items, d_model), generator=gen, dtype=torch.float32),
        grad_relp_ah=torch.randn((n_items, d_model), generator=gen, dtype=torch.float32),
        grad_ig10=torch.randn((n_items, d_model), generator=gen, dtype=torch.float32),
        jac_topm=torch.randn((n_items, 6, d_model), generator=gen, dtype=torch.float32),
        prompt_split_base="atp_signed",
    )
    bctx = U1BasisContext(
        name="parity_dict",
        W_unit=w_unit,
        delta_c=dc_nat,
        delta_c_qresid=dc_qres_tiled,
        Q_2pi_transform=q2pi_a,
        Q_resid_mat=q_res_mat,
        chunk_size=4,
        compute_device="cpu",
    )

    staged = stage_phase_b_tiled_arms(
        basis_name="parity_dict",
        W_dec_unit=w_dec_unit,
        delta_c_native=dc_nat,
        delta_c_qresid=dc_qres_tiled,
        pure_noise_dc=pure_noise_dc,
        G_W_fp64=g_w_tiled,
        mu_w_fp64=mu_w_tiled,
        q_resid_mat_cpu=q_res_mat,
        q2pi=q2pi_b,
        signals=sigs,
        selectors=SUPPORTED_SELECTORS,
        k_grid=[4, 16],
        theorem1_eval_grads={"grad_lp0": g_eval, "grad_z_tilde": g_eval},
        model_name="parity_model",
        layer=30,
        site="mlp_out",
        regime="in_dist_cf",
        tile_size=tile_size,
        chunk_size=4,
        compute_device="cpu",
    )

    for sel in SUPPORTED_SELECTORS:
        for k_v in (4, 16):
            ref_arms = compute_selector_arms(
                bctx,
                sigs,
                sel,
                k=k_v,
                include_nulls=True,
                include_pure_noise=True,
                pure_noise_delta_c=pure_noise_dc,
                match_qresid_k_eff=True,
            )
            tiled_arms = staged["arms_by_sel_k"][(sel, k_v)]
            assert set(tiled_arms.keys()) == set(ref_arms.keys())
            for variant in ref_arms:
                dx_ref = ref_arms[variant][0]
                dx_tiled = tiled_arms[variant][0]
                max_diff = float((dx_ref - dx_tiled).abs().max().item())
                assert max_diff < 1e-5, (
                    f"Phase-B tiled mismatch for ({sel}, k={k_v}, {variant}): max_diff={max_diff:.3e}"
                )


# ===========================================================================
# Test 3: Exact Theorem 1* Bessel-K0 Law at `d=2048, D=1,048,576 (512x)`
# ===========================================================================


def test_theorem1_star_bessel_1M_scale() -> None:
    d_qwen = 2048
    d_sae_1m = 1_048_576  # 2^20 = 512x overcomplete
    d_moe_nat = 98_304  # 128 * 768 = 48x overcomplete

    expected_1m = {
        16: 0.262892,
        64: 0.451385,
        256: 0.680208,
    }

    prev_cos = 0.0
    for k_val, target_cos in expected_1m.items():
        res_1m = predict_theorem1_star_cosine(
            d=d_qwen, D_eff=float(d_sae_1m), k=k_val, cos_sg_grad=1.0
        )
        assert math.isfinite(res_1m["t_k"]) and res_1m["t_k"] > 5.0
        assert abs(res_1m["lam_eff"] - 512.0) < 1e-9
        assert abs(res_1m["sat_coeff"] - (511.0 / 512.0)) < 1e-9
        assert abs(res_1m["pred_cos"] - target_cos) < 1e-4, (
            f"1M Theorem 1* mismatch at k={k_val}: got {res_1m['pred_cos']:.6f}, expected {target_cos:.6f}"
        )
        assert res_1m["pred_cos"] > prev_cos
        prev_cos = res_1m["pred_cos"]

        # Verify strict overcompleteness monotonicity: w_down_svd (2048) < moe_native (98,304) < moe_sae_1M (1.05M)
        res_svd = predict_theorem1_star_cosine(
            d=d_qwen, D_eff=float(d_qwen), k=k_val, cos_sg_grad=1.0
        )
        res_moe = predict_theorem1_star_cosine(
            d=d_qwen, D_eff=float(d_moe_nat), k=k_val, cos_sg_grad=1.0
        )
        assert res_svd["sat_coeff"] == 0.0
        assert abs(res_svd["pred_cos"] - bessel_alpha_k(float(d_qwen), k_val)["alpha_k"]) < 1e-12
        assert 0.0 < res_svd["pred_cos"] < res_moe["pred_cos"] < res_1m["pred_cos"] < 1.0


# ===========================================================================
# Test 4: Full Stage-2 Dry-Run -> Strict Gate-4 Parity Audit -> Report -> Resume
# ===========================================================================


def test_stage2_moe_dryrun_parity_and_resume(tmp_path: Path) -> None:
    args = run_u1_stage2_moe.parse_args(
        [
            "--dryrun-synthetic",
            "--device",
            "cpu",
            "--dtype",
            "float32",
            "--benchmarks",
            "in_dist_cf,mib_ioi",
            "--n-eval",
            "6",
            "--k-grid",
            "4,8",
            "--out-dir",
            str(tmp_path),
        ]
    )
    summary = run_u1_stage2_moe.run_stage2_moe(args)

    summary_path = tmp_path / "summary.json"
    per_item_path = tmp_path / "per_item.jsonl"
    assert summary_path.is_file()
    assert per_item_path.is_file()

    # 1 layer x 2 benchmarks (in_dist_cf, mib_ioi) x 3 bases (moe_sae_1M, moe_native_neurons, w_down_svd) = 6 units
    assert summary["resume_stats"]["n_computed_units"] == 6
    assert summary["resume_stats"]["n_skipped_units"] == 0
    # 6 units x 8 selectors x 2 k x 7 variants = 672 cells
    assert len(summary["cells"]) == 6 * 8 * 2 * 7
    # 6 units x 4 signed selectors x 2 k = 48 Theorem 1* entries
    assert summary["theorem1_star"]["n_entries"] == 6 * 4 * 2

    # Check upfront full_mlp ceiling probe & MoE native reconstruction diagnostics
    assert "by_benchmark" in summary["full_mlp_ceilings"]
    assert "in_dist_cf" in summary["full_mlp_ceilings"]["by_benchmark"]
    assert "mib_ioi" in summary["full_mlp_ceilings"]["by_benchmark"]
    for key, recon in summary["moe_native_reconstruction"].items():
        assert recon["clean_max_rel_err"] < 1e-5, f"{key}: clean_max_rel_err={recon['clean_max_rel_err']}"
        assert recon["pert_max_rel_err"] < 1e-5, f"{key}: pert_max_rel_err={recon['pert_max_rel_err']}"

    # Strict Gate-4 Parity Audit (WITHOUT --allow-synthetic!)
    audit_report = audit_u1_parity.audit_u1_dir(tmp_path, allow_synthetic_accuracy=False)
    assert audit_report["passed"] is True, f"Gate-4 parity failed: {audit_report['errors'][:10]}"
    assert audit_report["n_errors"] == 0
    audit_u1_parity.main(["--results-dir", str(tmp_path)])
    assert (tmp_path / "gate4_u1_parity_report.json").is_file()

    # Zero-KeyError markdown reporter
    out_md = tmp_path / "stage2_moe_report.md"
    report_u1.main(["--results-dir", str(tmp_path), "--out-md", str(out_md)])
    md_text = out_md.read_text(encoding="utf-8")
    assert "moe_sae_1M" in md_text
    assert "moe_native_neurons" in md_text
    assert "w_down_svd" in md_text

    # Atomic `--resume` skips 100% of completed units (`n_computed_units == 0`) & preserves Gate-4 parity
    resume_args = run_u1_stage2_moe.parse_args(
        [
            "--dryrun-synthetic",
            "--device",
            "cpu",
            "--dtype",
            "float32",
            "--benchmarks",
            "in_dist_cf,mib_ioi",
            "--n-eval",
            "6",
            "--k-grid",
            "4,8",
            "--out-dir",
            str(tmp_path),
            "--resume",
        ]
    )
    summary_resumed = run_u1_stage2_moe.run_stage2_moe(resume_args)
    assert summary_resumed["resume_stats"]["n_computed_units"] == 0
    assert summary_resumed["resume_stats"]["n_skipped_units"] == 6
    assert len(summary_resumed["cells"]) == len(summary["cells"])

    audit_report_2 = audit_u1_parity.audit_u1_dir(tmp_path, allow_synthetic_accuracy=False)
    assert audit_report_2["passed"] is True, f"Post-resume Gate-4 parity failed: {audit_report_2['errors'][:10]}"
    assert audit_report_2["n_errors"] == 0
