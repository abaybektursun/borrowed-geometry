"""Mandatory Pre-GPU Gate-2 CPU Test Suite for U1 Stage-1A (`studies/attribution_leakage/`).

Covers:
  1. `test_transcoder_input_hook_and_qresid_parity`:
     - Verifies pre-MLP transcoder encoding (`ln2_norm` vs `ln2_unit_rms` auto-selection),
       strict failure on mismatched hooks when `is_synthetic=False`, encoder deletion after
       offload, and exact output-space `Q_resid` min-norm reconstruction + gradient inner-product
       invariance on BOTH synthetic Llama and synthetic Gemma-2-2B.
  2. `test_gemma2b_layer_selection_auto_swap`:
     - Verifies automatic `L10` swap logic when either `L6` or `L12` has `full_mlp < 0.05`.
  3. `test_stage1a_end_to_end_dryrun_parity_and_resume`:
     - Runs `run_u1_stage1a.py --parts all --dryrun-synthetic --device cpu --dtype float32
       --n-eval 6 --k-grid 4,8` end-to-end.
     - Verifies `audit_u1_parity.py` returns `passed=True, n_errors=0` on BOTH main Stage-1A
       AND `fp32_anchor` (without `--allow-synthetic`!).
     - Verifies `--resume` skips 100% of completed units (`n_computed_units == 0`) across BOTH
       main and `fp32_anchor` while preserving `0`-error Gate-4 parity.
  4. `test_stage1a_cli_defaults_and_aws_job_import`:
     - Verifies required Stage-1A CLI flag defaults and clean import of `infra/aws_pg/jobs/u1_stage1a.py`.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from studies.keygraft.lib.hooks import make_q2pi_transform
from studies.attribution_leakage import audit_u1_parity, run_u1_stage1a
from studies.attribution_leakage.basis_algebra import U1BasisContext
from studies.attribution_leakage.benchmarks import (
    build_facts_and_fit_pool,
    prepare_u1_regime_state,
)
from studies.attribution_leakage.run_u1 import (
    _build_synthetic_model,
    _calibrate_synthetic_lm_head,
    _make_q_resid,
)
from studies.attribution_leakage.sae_transcoders import (
    GemmaScopeJumpReLUSAE,
    LlamaScopeJumpReLUSAE,
    LoadedDictionary,
    build_synthetic_dictionary,
)


# ===========================================================================
# Test 1: Transcoder `ln2_norm` / `ln2_unit_rms` Encoding & Output-Space `Q_resid` Parity
# ===========================================================================


def _build_exact_linear_transcoder(
    x_expected_in: torch.Tensor,  # [N, d]
    y_target: torch.Tensor,  # [N, d]
    *,
    family: str,
    d_sae: int,
    seed: int = 0,
) -> LoadedDictionary:
    """Construct a synthetic transcoder that faithfully reconstructs `y_target` from `x_expected_in`.

    Solves a tiny ridge map `A: R^d -> R^d` (`x_expected_in @ A ≈ y_target`) and embeds its
    positive/negative projections into a low-threshold JumpReLU dictionary so `x_expected_in`
    gives very low FVU (< 0.15) while a rescaled/mismatched input gives high FVU.
    """
    d_model = int(x_expected_in.shape[1])
    xf = x_expected_in.detach().float()
    yf = y_target.detach().float()
    # Ridge map A [d, d]: xf @ A ≈ yf
    gram = xf.transpose(0, 1) @ xf + 1e-2 * torch.eye(d_model)
    A = torch.linalg.solve(gram, xf.transpose(0, 1) @ yf)  # [d, d]

    # Embed exact split ReLU representation: y_hat = ReLU(x @ A) @ I + ReLU(-x @ A) @ (-I)
    # plus extra orthogonalized random features to reach d_sae >= 2 * d_model
    assert d_sae >= 2 * d_model
    gen = torch.Generator(device="cpu").manual_seed(12345 + seed)
    w_enc = torch.zeros((d_model, d_sae), dtype=torch.float32)
    w_dec = torch.zeros((d_sae, d_model), dtype=torch.float32)
    eye = torch.eye(d_model, dtype=torch.float32)

    w_enc[:, :d_model] = A
    w_dec[:d_model, :] = eye
    w_enc[:, d_model : 2 * d_model] = -A
    w_dec[d_model : 2 * d_model, :] = -eye

    n_extra = d_sae - 2 * d_model
    if n_extra > 0:
        w_dec[2 * d_model :, :] = F.normalize(torch.randn((n_extra, d_model), generator=gen), dim=-1)
        # Keep extra features inactive during clean encoding via negative bias
        w_enc[:, 2 * d_model :] = 0.0

    b_enc = torch.zeros((d_sae,), dtype=torch.float32)
    if n_extra > 0:
        b_enc[2 * d_model :] = -10.0
    b_dec = torch.zeros((d_model,), dtype=torch.float32)

    if family.startswith("gemma"):
        thresh = torch.full((d_sae,), 1e-4, dtype=torch.float32)
        obj = GemmaScopeJumpReLUSAE(
            W_enc=w_enc,
            b_enc=b_enc,
            W_dec=w_dec,
            b_dec=b_dec,
            threshold=thresh,
            metadata={"test_exact": True},
        )
    else:
        obj = LlamaScopeJumpReLUSAE(
            encoder_weight=w_enc.transpose(0, 1).contiguous(),
            encoder_bias=b_enc,
            decoder_weight=w_dec.transpose(0, 1).contiguous(),
            decoder_bias=b_dec,
            jump_relu_threshold=1e-4,
            dataset_avg_norm_in=None,
            dataset_avg_norm_out=None,
            apply_decoder_bias_to_pre_encoder=False,
            sparsity_include_decoder_norm=True,
            metadata={"test_exact": True},
        )
    return LoadedDictionary(
        name=f"test_exact_tc_{family}",
        family=family,
        site="mlp_out",
        layer=2,
        d_model=d_model,
        d_sae=d_sae,
        kind="transcoder",
        sae_obj=obj,
    )


def test_transcoder_input_hook_and_qresid_parity() -> None:
    d_model = 48
    d_sae = 192
    n_eval = 6
    c_data = build_facts_and_fit_pool(synthetic=True, n_test_pool=24, n_fit=56, seed=0)

    for family, model_fam, layer in (
        ("llama_scope_transcoder", "llama", 2),
        ("gemma_scope_2b_transcoder", "gemma2", 2),
    ):
        model, tok = _build_synthetic_model(
            model_fam, d_model=d_model, device=torch.device("cpu"), dtype=torch.float32, seed=7, tag=f"tc_{model_fam}"
        )
        # Give pre-MLP RMSNorm a clearly non-unit gain so `ln2_norm` and `ln2_unit_rms` are distinct!
        with torch.no_grad():
            spec_l = model.model.layers[layer]
            norm_mod = (
                spec_l.pre_feedforward_layernorm
                if hasattr(spec_l, "pre_feedforward_layernorm")
                else spec_l.post_attention_layernorm
            )
            gen_w = torch.Generator(device="cpu").manual_seed(999 + layer)
            gain = torch.linspace(0.3, 2.7, d_model) * (1.0 + 0.1 * torch.randn((d_model,), generator=gen_w))
            if model_fam == "gemma2":
                # Gemma-2 RMSNorm uses (1 + weight)
                norm_mod.weight.copy_(gain - 1.0)
            else:
                norm_mod.weight.copy_(gain)

        _calibrate_synthetic_lm_head(model, tok, c_data, seed=0, n_calibrate=10)
        state = prepare_u1_regime_state(
            model,
            tok,
            None,
            None,
            layer_idx=layer,
            donor_layer_idx=None,
            regime="in_dist_cf",
            n_eval=n_eval,
            synthetic=True,
            seed=0,
            batch_size=8,
            c_data=c_data,
        )
        assert state.clean_ln2_norm is not None and state.pert_ln2_norm is not None
        assert state.clean_ln2_unit_rms is not None and state.pert_ln2_unit_rms is not None
        # Confirm ln2_norm and ln2_unit_rms genuinely differ
        assert float((state.clean_ln2_norm - state.clean_ln2_unit_rms).abs().mean().item()) > 0.2

        clean_y = state.clean_m_post if model_fam == "gemma2" else state.clean_m_raw
        pert_y = state.pert_m_post if model_fam == "gemma2" else state.pert_m_raw
        delta_y = clean_y - pert_y
        q_resid_mat, orth_err = _make_q_resid(layer, d_model, seed=0, tag=f"tc_test_{model_fam}", device=torch.device("cpu"))
        assert orth_err < 1e-4

        # 1. Auto-select `ln2_norm` when transcoder was trained on `ln2_norm`
        tc_norm = _build_exact_linear_transcoder(state.clean_ln2_norm, clean_y, family=family, d_sae=d_sae, seed=1)
        w_u, dc, dc_qr, diag_norm = run_u1_stage1a._encode_transcoder_and_offload(
            tc_norm,
            clean_ln2_norm=state.clean_ln2_norm,
            pert_ln2_norm=state.pert_ln2_norm,
            clean_ln2_unit_rms=state.clean_ln2_unit_rms,
            pert_ln2_unit_rms=state.pert_ln2_unit_rms,
            clean_y_target=clean_y,
            pert_y_target=pert_y,
            q_resid_mat=q_resid_mat,
            target_fvu_thresh=0.50,
            is_synthetic=False,
        )
        assert diag_norm["selected_input_hook"] == "ln2_norm"
        assert diag_norm["fvu_ln2_norm"] < diag_norm["fvu_ln2_unit_rms"]
        assert diag_norm["clean_fvu_transcoder"] < 0.15
        assert diag_norm["qresid_min_norm_recon_max_rel_err"] < 1e-4
        # Encoder must be deleted after offload!
        assert tc_norm.sae_obj.W_enc is None

        # 2. Auto-select `ln2_unit_rms` when transcoder was trained on `ln2_unit_rms`
        tc_unit = _build_exact_linear_transcoder(state.clean_ln2_unit_rms, clean_y, family=family, d_sae=d_sae, seed=2)
        _, _, _, diag_unit = run_u1_stage1a._encode_transcoder_and_offload(
            tc_unit,
            clean_ln2_norm=state.clean_ln2_norm,
            pert_ln2_norm=state.pert_ln2_norm,
            clean_ln2_unit_rms=state.clean_ln2_unit_rms,
            pert_ln2_unit_rms=state.pert_ln2_unit_rms,
            clean_y_target=clean_y,
            pert_y_target=pert_y,
            q_resid_mat=q_resid_mat,
            target_fvu_thresh=0.55,
            is_synthetic=False,
        )
        assert diag_unit["selected_input_hook"] == "ln2_unit_rms"
        assert diag_unit["fvu_ln2_unit_rms"] < diag_unit["fvu_ln2_norm"]
        assert diag_unit["clean_fvu_transcoder"] < 0.15

        # 3. Exact output-space Q_resid parity through U1BasisContext!
        bctx = U1BasisContext(
            name=f"tc_{model_fam}",
            W_unit=w_u,
            delta_c=dc,
            delta_c_qresid=dc_qr,
            Q_2pi_transform=make_q2pi_transform(layer_idx=layer, d_act=d_sae, seed=0, tag="tc_q2", device="cpu"),
            Q_resid_mat=q_resid_mat,
            compute_device="cpu",
        )
        y_qr_rec = bctx.decode_coords(dc_qr, apply_qresid_out=True)
        rel_err = float(
            (torch.linalg.norm(y_qr_rec - delta_y, dim=-1) / torch.linalg.norm(delta_y, dim=-1).clamp_min(1e-12))
            .max()
            .item()
        )
        assert rel_err < 1e-4, f"{model_fam}: output-space Q_resid reconstruction rel_err={rel_err:.3e}"

        # Gradient inner product invariance: <(g @ Q) @ W_unit, dc_qr> == <g, delta_y>
        g_test = torch.randn_like(delta_y)
        lhs = (bctx.project_grad(g_test @ q_resid_mat) * dc_qr).sum(dim=-1)
        rhs = (g_test * delta_y).sum(dim=-1)
        assert float((lhs - rhs).abs().max().item()) < 1e-4

        # 4. Random/mismatched transcoder MUST fail loudly when is_synthetic=False!
        tc_bad = build_synthetic_dictionary(
            d_model, d_sae, kind="transcoder", family=family, site="mlp_out", layer=layer, seed=777, device="cpu"
        )
        with pytest.raises(AssertionError, match="mismatch|broken|FVU"):
            run_u1_stage1a._encode_transcoder_and_offload(
                tc_bad,
                clean_ln2_norm=state.clean_ln2_norm,
                pert_ln2_norm=state.pert_ln2_norm,
                clean_ln2_unit_rms=state.clean_ln2_unit_rms,
                pert_ln2_unit_rms=state.pert_ln2_unit_rms,
                clean_y_target=clean_y,
                pert_y_target=pert_y,
                q_resid_mat=q_resid_mat,
                target_fvu_thresh=0.50,
                hard_fail_fvu=0.85,
                is_synthetic=False,
            )


# ===========================================================================
# Test 2: Gemma-2-2B Automatic Layer Selection (`L6` / `L12` -> `L10` Swap)
# ===========================================================================


def test_gemma2b_layer_selection_auto_swap() -> None:
    # Case A: Both primary layers healthy (>= 0.05) -> keep [6, 12]
    sel_ok = run_u1_stage1a._select_gemma2b_active_layers(
        {6: {"full_mlp_dlp0": 0.42}, 10: {"full_mlp_dlp0": 0.55}, 12: {"full_mlp_dlp0": 0.31}},
        primary_layers=(6, 12),
        backup_layer=10,
        min_ceiling=0.05,
    )
    assert sel_ok["selected_layers"] == [6, 12]
    assert sel_ok["swapped"] is False

    # Case B: L6 < 0.05 -> swap in L10 -> [10, 12]
    sel_swap_a = run_u1_stage1a._select_gemma2b_active_layers(
        {6: {"full_mlp_dlp0": 0.02}, 10: {"full_mlp_dlp0": 0.38}, 12: {"full_mlp_dlp0": 0.25}},
        primary_layers=(6, 12),
        backup_layer=10,
        min_ceiling=0.05,
    )
    assert sel_swap_a["selected_layers"] == [10, 12]
    assert sel_swap_a["swapped"] is True

    # Case C: L12 < 0.05 -> swap in L10 -> [6, 10]
    sel_swap_b = run_u1_stage1a._select_gemma2b_active_layers(
        {6: {"full_mlp_dlp0": 0.29}, 10: {"full_mlp_dlp0": 0.44}, 12: {"full_mlp_dlp0": -0.01}},
        primary_layers=(6, 12),
        backup_layer=10,
        min_ceiling=0.05,
    )
    assert sel_swap_b["selected_layers"] == [6, 10]
    assert sel_swap_b["swapped"] is True

    # Case D: Both primary < 0.05 -> pick top 2 among (6, 10, 12)
    sel_both_low = run_u1_stage1a._select_gemma2b_active_layers(
        {6: {"full_mlp_dlp0": 0.01}, 10: {"full_mlp_dlp0": 0.04}, 12: {"full_mlp_dlp0": 0.03}},
        primary_layers=(6, 12),
        backup_layer=10,
        min_ceiling=0.05,
    )
    assert sel_both_low["selected_layers"] == [10, 12]
    assert sel_both_low["swapped"] is True


# ===========================================================================
# Test 3: End-to-End Stage-1A Dryrun + Dual Gate-4 Parity + Resume
# ===========================================================================


def test_stage1a_end_to_end_dryrun_parity_and_resume(tmp_path: Path) -> None:
    args = run_u1_stage1a.parse_args(
        [
            "--parts",
            "all",
            "--dryrun-synthetic",
            "--device",
            "cpu",
            "--dtype",
            "float32",
            "--n-eval",
            "6",
            "--k-grid",
            "4,8",
            "--seed",
            "0",
            "--out-dir",
            str(tmp_path),
        ]
    )
    res = run_u1_stage1a.run_u1_stage1a(args)

    main_summary = res["main"]
    fp32_summary = res["fp32_anchor"]
    assert main_summary is not None
    assert fp32_summary is not None

    # Exact unit counts: 6 Llama (2 at L4 + 4 at L2) + 14 Gemma-2-2B (2 layers * (5 mlp + 2 res)) = 20 main + 2 fp32
    assert res["resume_stats"]["main_computed"] == 20
    assert res["resume_stats"]["main_skipped"] == 0
    assert res["resume_stats"]["fp32_computed"] == 2
    assert res["resume_stats"]["fp32_skipped"] == 0
    assert res["resume_stats"]["n_computed_units"] == 22

    # Output files present
    assert (tmp_path / "summary.json").is_file()
    assert (tmp_path / "per_item.jsonl").is_file()
    assert (tmp_path / "stage1a_digest.md").is_file()
    assert (tmp_path / "fp32_anchor" / "summary.json").is_file()
    assert (tmp_path / "fp32_anchor" / "per_item.jsonl").is_file()

    # Check Gemma-2-2B layer selection & transcoder diagnostics logged cleanly
    g2_sel = main_summary["gemma2b_layer_selection"]
    assert len(g2_sel["selected_layers"]) == 2
    assert len(set(g2_sel["selected_layers"])) == 2
    assert set(g2_sel["probed_ceilings"].keys()) == {"L2", "L3", "L4"}

    units = main_summary["cell_meta"]["units"]
    tc_units = [u for u in units.values() if "transcoder_diagnostics" in u]
    # 3 Llama transcoders (L4 8x, L4 32x, L2 8x) + 2 Gemma-2-2B transcoders (2 active layers) = 5
    assert len(tc_units) == 5
    for u in tc_units:
        td = u["transcoder_diagnostics"]
        assert td["selected_input_hook"] in ("ln2_norm", "ln2_unit_rms")
        assert td["qresid_min_norm_recon_max_rel_err"] < 1e-3
        assert "fvu_ln2_norm" in td and "fvu_ln2_unit_rms" in td

    # Check exact bases & selectors in main summary
    main_cells = main_summary["cells"]
    llama_l4_bases = {c["basis"] for c in main_cells if c["model_family"] == "llama" and c["layer"] == 4}
    llama_l2_bases = {c["basis"] for c in main_cells if c["model_family"] == "llama" and c["layer"] == 2}
    assert llama_l4_bases == {"transcoder_8x", "transcoder_32x"}
    assert llama_l2_bases == {"transcoder_8x", "sae_8x", "swiglu_mlp", "w_down_svd"}

    g2_mlp_bases = {c["basis"] for c in main_cells if c["model_family"] == "gemma2" and c["site"] == "mlp_out"}
    g2_res_bases = {c["basis"] for c in main_cells if c["model_family"] == "gemma2" and c["site"] == "resid_post"}
    g2_mlp_sels = {c["selector"] for c in main_cells if c["model_family"] == "gemma2" and c["site"] == "mlp_out"}
    g2_res_sels = {c["selector"] for c in main_cells if c["model_family"] == "gemma2" and c["site"] == "resid_post"}
    assert g2_mlp_bases == {
        "transcoder_16k",
        "sae_16k",
        "geglu_mlp_exact_prenorm",
        "geglu_mlp_postnorm_lin",
        "w_down_svd",
    }
    assert g2_res_bases == {"sae_16k", "resid_pca_svd"}
    assert g2_mlp_sels == set(run_u1_stage1a.ALL_8_SELECTORS)
    assert g2_res_sels == set(run_u1_stage1a.GEMMA2B_RESID_SELECTORS)

    # Check fp32_anchor summary
    assert fp32_summary["config"]["dtype"] == "float32"
    fp32_bases = {c["basis"] for c in fp32_summary["cells"]}
    fp32_sels = {c["selector"] for c in fp32_summary["cells"]}
    assert fp32_bases == {"sae_8x", "swiglu_mlp"}
    assert fp32_sels == set(run_u1_stage1a.FP32_ANCHOR_SELECTORS)

    # Check Theorem 1* entries populated on BOTH main and fp32_anchor
    assert main_summary["theorem1_star"]["n_entries"] > 0
    assert fp32_summary["theorem1_star"]["n_entries"] == 2 * 4 * 2  # 2 bases * 4 signed sels * 2 k values

    # Check markdown digest content
    digest_txt = (tmp_path / "stage1a_digest.md").read_text(encoding="utf-8")
    assert "## 1. Transcoder Input-Hook & FVU Verification" in digest_txt
    assert "## 2. Gemma-2-2B Layer Ceiling Probe & Active Selection" in digest_txt
    assert "## 4. Pure `fp32` `RelP` / `IG-10` Parity Anchor" in digest_txt

    # Strict Gate-4 parity audit on BOTH main Stage-1A AND fp32_anchor (WITHOUT --allow-synthetic!)
    rep_main = audit_u1_parity.audit_u1_dir(tmp_path, allow_synthetic_accuracy=False)
    assert rep_main["passed"] is True, f"Main Stage-1A Gate-4 failed: {rep_main['errors'][:10]}"
    assert rep_main["n_errors"] == 0

    rep_fp32 = audit_u1_parity.audit_u1_dir(tmp_path / "fp32_anchor", allow_synthetic_accuracy=False)
    assert rep_fp32["passed"] is True, f"fp32_anchor Gate-4 failed: {rep_fp32['errors'][:10]}"
    assert rep_fp32["n_errors"] == 0

    audit_u1_parity.main(["--results-dir", str(tmp_path)])
    audit_u1_parity.main(["--results-dir", str(tmp_path / "fp32_anchor")])
    assert (tmp_path / "gate4_u1_parity_report.json").is_file()
    assert (tmp_path / "fp32_anchor" / "gate4_u1_parity_report.json").is_file()

    # Exact --resume: skips ALL 22 completed units (n_computed == 0) & preserves Gate-4 parity!
    resume_args = run_u1_stage1a.parse_args(
        [
            "--parts",
            "all",
            "--dryrun-synthetic",
            "--device",
            "cpu",
            "--dtype",
            "float32",
            "--n-eval",
            "6",
            "--k-grid",
            "4,8",
            "--seed",
            "0",
            "--out-dir",
            str(tmp_path),
            "--resume",
        ]
    )
    res_resume = run_u1_stage1a.run_u1_stage1a(resume_args)
    assert res_resume["resume_stats"]["n_computed_units"] == 0
    assert res_resume["resume_stats"]["n_skipped_units"] == 22
    assert res_resume["resume_stats"]["main_computed"] == 0
    assert res_resume["resume_stats"]["main_skipped"] == 20
    assert res_resume["resume_stats"]["fp32_computed"] == 0
    assert res_resume["resume_stats"]["fp32_skipped"] == 2
    assert len(res_resume["main"]["cells"]) == len(main_summary["cells"])
    assert len(res_resume["fp32_anchor"]["cells"]) == len(fp32_summary["cells"])

    rep_main_2 = audit_u1_parity.audit_u1_dir(tmp_path, allow_synthetic_accuracy=False)
    assert rep_main_2["passed"] is True and rep_main_2["n_errors"] == 0
    rep_fp32_2 = audit_u1_parity.audit_u1_dir(tmp_path / "fp32_anchor", allow_synthetic_accuracy=False)
    assert rep_fp32_2["passed"] is True and rep_fp32_2["n_errors"] == 0


# ===========================================================================
# Test 4: CLI Flag Defaults & AWS Job Module Import
# ===========================================================================


def test_stage1a_cli_defaults_and_aws_job_import() -> None:
    ns = run_u1_stage1a.parse_args(["--out-dir", "/tmp/stage1a_check"])
    assert ns.out_dir == "/tmp/stage1a_check"
    assert ns.n_eval == 100
    assert ns.k_grid == "16,64,256"
    assert ns.batch_size == 24
    assert ns.grad_batch_size == 8
    assert ns.dtype == "bfloat16"
    assert ns.device == "cuda"
    assert ns.resume is False
    assert ns.dryrun_synthetic is False
    assert ns.seed == 0
    assert ns.parts == "all"

    aws_mod = importlib.import_module("infra.aws_pg.jobs.u1_stage1a")
    assert hasattr(aws_mod, "main") and callable(aws_mod.main)
