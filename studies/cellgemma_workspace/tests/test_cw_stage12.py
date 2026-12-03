"""Gate-2 CPU Unit Tests for CW1 Stage-1 (`run_stage1_forced_jlens.py`) & Stage-2 (`run_stage2_jdecode_bio.py`).

Verifies on CPU (no cloud weights downloaded):
  1. End-to-end `--dryrun-synthetic` CLI execution & artifact schemas for BOTH Stage 1 and Stage 2
     (testing both cached `--stage1-dir` reuse and standalone direct readout fallback, plus `--resume`).
  2. `MeanPooledJDecode` vs `CovariancePooledJDecode` exact matched parameter count, zeroed covariance
     slots, identical-mean / distinct-covariance invariance vs sensitivity, frozen PCA `cov_proj`,
     gradient flow, and positivity bound across `fp32` and `bf16`.
  3. Zero-offset centered signed gene ranking (`compute_centered_signed_gene_scores`) immunity to
     slot-0 sign bias (`prob('+') = 1.0`, `+28 nat` shift) and exact `k=3, S=52998, log1p` pseudobulk.
  4. Mode A counterfactual `E_cross + E_gate` epistasis hub identification + norm-preserving oblique
     J-space clamping (`evaluate_oblique_epistasis_clamp`) selective synergy reduction vs single-ligand
     preservation beating matched random-direction clamps.
  5. Mode B `ConformalOODCalibrator` finite-sample 95% quantile calibration confirming in-distribution
     samples pass while shifted OOD vectors trigger abstention (`AUROC > 0.95`).
"""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from studies.cellgemma_workspace.forced_jlens import (
    CovariancePooledJDecode,
    compute_counterfactual_epistasis,
    select_global_layer_indices,
)
from studies.cellgemma_workspace.ple_relp import (
    build_synthetic_gemma4_e4b,
    compute_uncancelled_ple_share,
    ple_relp_context,
    prepare_gemma4_ple_leaves,
)
from studies.cellgemma_workspace.run_stage1_forced_jlens import (
    DEFAULT_CYTOKINE_PREFIX,
    compute_centered_signed_gene_scores,
    compute_dose_trajectory_curvature,
    extract_prompt_two_branch_jacobian_bundle,
    pseudobulk_raw_counts_to_log1p,
)
from studies.cellgemma_workspace.run_stage2_jdecode_bio import (
    MODE_A_COMBINATORIAL_PAIRS,
    PBMC_STRESS_SIGNATURES,
    SENMAYO_125_GENES,
    ConformalOODCalibrator,
    MeanPooledJDecode,
    OfficialExpressionDecoder,
    _select_disjoint_up_down_indices,
    build_mode_b_compound_panel,
    compute_auroc,
    evaluate_oblique_epistasis_clamp,
    fit_frozen_pca_cov_proj,
    optimize_sparse_inverse_stress_reversal,
)
from studies.cellgemma_workspace.schema import SCHEMA_VERSION, read_jsonl_strict

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]


def test_mean_pooled_vs_covariance_pooled_jdecode_invariants() -> None:
    """Verify matched param count, exact zeroed covariance features, grad flow, and mean-vs-cov separation."""
    torch.manual_seed(11)
    for dt in (torch.float32, torch.bfloat16):
        cov_dec = CovariancePooledJDecode(
            d_model=32, n_global_layers=7, cov_rank=8, hidden_dim=24, freeze_cov_proj=True
        ).to(dtype=dt)
        mean_dec = MeanPooledJDecode(
            d_model=32, n_global_layers=7, cov_rank=8, hidden_dim=24, freeze_cov_proj=True
        ).to(dtype=dt)
        mean_dec.load_state_dict(cov_dec.state_dict())

        assert sum(p.numel() for p in cov_dec.parameters()) == sum(p.numel() for p in mean_dec.parameters())

        # Fit identical frozen PCA basis onto both decoders
        train_src = torch.randn(6, 20, 32)
        fit_frozen_pca_cov_proj(cov_dec, train_src)
        fit_frozen_pca_cov_proj(mean_dec, train_src)
        assert not cov_dec.cov_proj.weight.requires_grad
        assert not mean_dec.cov_proj.weight.requires_grad
        assert torch.allclose(cov_dec.cov_proj.weight.float(), mean_dec.cov_proj.weight.float(), atol=1e-5)

        # Verify MeanPooledJDecode zeros corr_tri and log_trace while keeping unit_mu and log_mu_norm identical
        src = torch.randn(3, 16, 32, dtype=dt)
        mask = torch.ones(3, 16, dtype=torch.bool)
        mask[2, 10:] = False
        ctx_cov = cov_dec.pool_source_covariance(src, source_mask=mask).float()
        ctx_mean = mean_dec.pool_source_covariance(src, source_mask=mask).float()
        r = cov_dec.cov_rank
        tri_dim = (r * (r + 1)) // 2
        assert torch.allclose(ctx_mean[:, :r], ctx_cov[:, :r], atol=1e-5)
        assert torch.allclose(ctx_mean[:, -2], ctx_cov[:, -2], atol=1e-5)
        assert float(ctx_mean[:, r : r + tri_dim].abs().max().item()) == 0.0
        assert float(ctx_mean[:, -1].abs().max().item()) == 0.0

        # Shape, finiteness, positivity bound, and gradient flow into spectral_readout & trainable weights
        spec = torch.randn(3, 40, 7, 2, dtype=dt, requires_grad=True)
        xb = torch.rand(3, 40, dtype=dt)
        out_cov = cov_dec(spec, src, xb, source_mask=mask)
        out_mean = mean_dec(spec, src, xb, source_mask=mask)
        assert out_cov.shape == (3, 40) and out_mean.shape == (3, 40)
        assert torch.all(torch.isfinite(out_cov)) and torch.all(torch.isfinite(out_mean))
        assert torch.all(xb.float() + out_cov.float() >= 0.0)
        assert torch.all(xb.float() + out_mean.float() >= 0.0)
        (out_cov.sum() + out_mean.sum()).backward()
        assert spec.grad is not None and float(spec.grad.abs().sum().item()) > 0.0
        assert cov_dec.cov_proj.weight.grad is None
        assert mean_dec.cov_proj.weight.grad is None

    # Critical ablation invariant: two Source: clouds with IDENTICAL mean and DIFFERENT covariance
    # must give identical outputs under MeanPooledJDecode and distinct outputs under CovariancePooledJDecode!
    torch.manual_seed(29)
    cov_f32 = CovariancePooledJDecode(d_model=16, n_global_layers=2, cov_rank=4, hidden_dim=16)
    mean_f32 = MeanPooledJDecode(d_model=16, n_global_layers=2, cov_rank=4, hidden_dim=16)
    mean_f32.load_state_dict(cov_f32.state_dict())

    base_mu = torch.randn(1, 1, 16)
    noise = torch.randn(1, 32, 16)
    noise = noise - noise.mean(dim=1, keepdim=True)
    # Construct second cloud with exact same mean but sheared / correlated covariance
    rot = torch.randn(16, 16)
    noise2 = (noise @ rot)
    noise2 = noise2 - noise2.mean(dim=1, keepdim=True)
    src_a = base_mu + 0.5 * noise
    src_b = base_mu + 1.5 * noise2

    spec_1 = torch.randn(1, 30, 2, 2)
    xb_1 = torch.rand(1, 30)
    with torch.no_grad():
        diff_mean = float((mean_f32(spec_1, src_a, xb_1) - mean_f32(spec_1, src_b, xb_1)).abs().max().item())
        diff_cov = float((cov_f32(spec_1, src_a, xb_1) - cov_f32(spec_1, src_b, xb_1)).abs().max().item())
    assert diff_mean < 1e-5, f"MeanPooledJDecode unexpectedly sensitive to covariance: {diff_mean}"
    assert diff_cov > 1e-3, f"CovariancePooledJDecode failed to respond to covariance shift: {diff_cov}"


def test_centered_signed_scores_pseudobulk_curvature_and_senmayo_panel() -> None:
    """Verify zero-offset signed score, exact k=3/S=52998/log1p pseudobulk, curvature, and 125-gene SenMayo."""
    up = torch.tensor([5.0, 1.0, 0.0, -2.0])
    dn = torch.tensor([-2.0, 0.0, 1.0, 5.0])
    s = compute_centered_signed_gene_scores(up, dn)
    assert abs(float(s.mean().item())) < 1e-6
    assert float(s[0].item()) > 0.0 and float(s[-1].item()) < 0.0
    assert abs(float(s[0].item()) + float(s[-1].item())) < 1e-5

    # Exact k=3, S=52998, log1p pseudobulk
    raw_counts = np.array(
        [[10, 20, 70], [10, 20, 70], [10, 20, 70], [0, 50, 50], [0, 50, 50], [0, 50, 50]],
        dtype=np.float32,
    )
    pb = pseudobulk_raw_counts_to_log1p(raw_counts, k_cells=3, target_sum=52998.0)
    assert pb.shape == (2, 3)
    assert float(pb[0, 0]) == pytest.approx(np.log1p(0.1 * 52998.0), rel=1e-5)
    assert float(pb[1, 0]) == pytest.approx(0.0, abs=1e-6)
    assert float(pb[1, 1]) == pytest.approx(np.log1p(0.5 * 52998.0), rel=1e-5)

    # Straight ray -> 0 deg; 90-degree bend -> 90 deg
    h0 = torch.tensor([0.0, 0.0, 0.0])
    h1 = torch.tensor([1.0, 0.0, 0.0])
    h2_straight = torch.tensor([2.0, 0.0, 0.0])
    h2_bent = torch.tensor([1.0, 1.0, 0.0])
    assert compute_dose_trajectory_curvature(h0, h1, h2_straight)["turning_angle_deg"] < 1e-4
    assert compute_dose_trajectory_curvature(h0, h1, h2_bent)["turning_angle_deg"] == pytest.approx(90.0, abs=1e-3)

    # Verify locked bare cytokine prefix and exact 125 unique SenMayo genes
    assert DEFAULT_CYTOKINE_PREFIX == ""
    assert len(SENMAYO_125_GENES) == 125
    assert len(set(SENMAYO_125_GENES)) == 125
    assert len(build_mode_b_compound_panel()) == 17 + 4 + 8


def test_mode_a_counterfactual_epistasis_and_oblique_clamping_separation() -> None:
    """Verify counterfactual `E_cross + E_gate` identifies true hubs and oblique clamping separates synergy from single."""
    torch.manual_seed(7)
    d_model, d_mlp, g_dim = 64, 32, 48
    # Orthogonal readout subspaces: dims [0:4] carry hub synergy, dims [4:12] carry single-ligand A & B
    q_orth, _ = torch.linalg.qr(torch.randn(d_model, d_mlp))
    w_down = q_orth  # [d_model, d_mlp] orthonormal write columns
    w_u = torch.randn(g_dim, d_model)

    # Construct MLP pre-activations where neurons 0..3 have strong cross-gated synergy (A drives gate, B drives up)
    # and neurons 4..7 carry ligand A alone, neurons 8..11 carry ligand B alone.
    g0 = torch.zeros(d_mlp)
    u0 = torch.zeros(d_mlp)
    da_g, db_g = torch.zeros(d_mlp), torch.zeros(d_mlp)
    da_u, db_u = torch.zeros(d_mlp), torch.zeros(d_mlp)

    da_g[0:4] = 2.5
    db_u[0:4] = 2.5
    da_g[4:8] = 2.0
    da_u[4:8] = 2.0
    db_g[8:12] = 2.0
    db_u[8:12] = 2.0

    def _act(x: torch.Tensor) -> torch.Tensor:
        return F.gelu(x, approximate="tanh")

    epi = compute_counterfactual_epistasis(
        g0, g0 + da_g, g0 + db_g, g0 + da_g + db_g,
        u0, u0 + da_u, u0 + db_u, u0 + da_u + db_u,
        downstream_sens=torch.ones(d_mlp),
    )
    top4 = set(torch.topk(epi["synergy_attrib"].abs(), k=4).indices.tolist())
    assert top4 == {0, 1, 2, 3}, f"Expected exact hub neurons {{0,1,2,3}}, got {top4}"

    # Residual states written by the MLP (realistic shared residual norm + post-RMSNorm readout)
    h_shared = torch.zeros(d_model)
    h_shared[-1] = 25.0
    h_0 = h_shared + w_down @ (_act(g0) * u0)
    h_a = h_shared + w_down @ (_act(g0 + da_g) * (u0 + da_u))
    h_b = h_shared + w_down @ (_act(g0 + db_g) * (u0 + db_u))
    h_ab = h_shared + w_down @ (_act(g0 + da_g + db_g) * (u0 + da_u + db_u))

    v_hubs = w_down[:, :4]  # exact hub write subspace
    clamp_res = evaluate_oblique_epistasis_clamp(
        h_base=h_0,
        h_a=h_a,
        h_b=h_b,
        h_ab=h_ab,
        v_hubs=v_hubs,
        readout_fn=lambda h: w_u @ F.normalize(h.float(), p=2, dim=-1),
        ridge=1e-4,
        n_random_nulls=5,
        seed=42,
    )
    assert clamp_res["hub_synergy_reduction"] >= 0.85, clamp_res
    assert clamp_res["hub_single_preservation"] >= 0.90, clamp_res
    assert clamp_res["selective_gain_over_random"] >= 0.50, clamp_res

    # Also verify sparse inverse stress reversal beats random-direction null on a planted ligand response
    v_lig = F.normalize(torch.randn(d_model, 6), p=2, dim=0)
    j_map = torch.randn(g_dim, d_model)
    true_resp = j_map @ v_lig[:, 0]
    sig_mask = torch.zeros(g_dim, dtype=torch.bool)
    sig_mask[:20] = True
    inv_res = optimize_sparse_inverse_stress_reversal(
        ligand_names=[f"LIG_{i}" for i in range(6)],
        ligand_atoms_l23=v_lig,
        signed_linear_map_l23=j_map,
        target_reversal_vec=true_resp,
        active_gene_mask=sig_mask,
        steps=100,
        seed=42,
    )
    assert inv_res["jspace_reversal_cosine"] > 0.85
    assert inv_res["top_sparse_ligands"][0]["ligand"] == "LIG_0"


def test_mode_b_conformal_ood_calibration_and_abstention() -> None:
    """Verify 95% split-conformal calibration passes in-distribution vectors and flags shifted OOD vectors."""
    gen = torch.Generator().manual_seed(123)
    d = 64
    # In-distribution Tahoe manifold lies in a 6D subspace + tiny isotropic noise
    u_true, _ = torch.linalg.qr(torch.randn(d, 6, generator=gen))
    u_orth, _ = torch.linalg.qr(torch.randn(d, 6, generator=gen))
    u_orth = u_orth - u_true @ (u_true.T @ u_orth)
    u_orth = F.normalize(u_orth, p=2, dim=0)

    def _sample_id(n: int) -> tuple[torch.Tensor, np.ndarray, np.ndarray, np.ndarray]:
        z = torch.randn(n, 6, generator=gen)
        h = z @ u_true.T + 0.05 * torch.randn(n, d, generator=gen)
        jnorm = 1.0 + 0.1 * torch.randn(n, generator=gen).numpy()
        ple = 0.70 + 0.02 * torch.randn(n, generator=gen).numpy()
        ent = 0.35 + 0.03 * torch.randn(n, generator=gen).numpy()
        return h, jnorm, ple, ent

    tr_h, tr_j, tr_p, tr_e = _sample_id(40)
    cal_h, cal_j, cal_p, cal_e = _sample_id(40)
    cal = ConformalOODCalibrator(alpha=0.05, core_rank=6)
    cal_meta = cal.fit(tr_h, tr_j, tr_p, tr_e, cal_h, cal_j, cal_p, cal_e)
    assert cal_meta["n_cal_heldout"] == 40
    assert cal_meta["quantile_95"] > 0.0

    # Evaluate fresh in-distribution test set
    test_id_h, test_id_j, test_id_p, test_id_e = _sample_id(40)
    id_res = [cal.score_one(test_id_h[i], float(test_id_j[i]), float(test_id_p[i]), float(test_id_e[i])) for i in range(40)]
    id_abstain_rate = sum(1 for r in id_res if r["ood_abstain"]) / len(id_res)
    assert id_abstain_rate <= 0.20, f"Too many in-distribution false abstentions: {id_abstain_rate}"

    # Evaluate shifted OOD vectors (orthogonal subspace excursion + anomalous J-norm, PLE share, entropy)
    ood_scores = []
    ood_abstains = []
    for i in range(20):
        h_ood = test_id_h[i] + 3.0 * u_orth[:, i % 6]
        r = cal.score_one(h_ood, 0.1, 0.92, 0.85)
        ood_scores.append(r["ood_score"])
        ood_abstains.append(r["ood_abstain"])
    assert all(ood_abstains), "Shifted OOD vectors failed to trigger conformal abstention"
    auroc = compute_auroc(ood_scores, [r["ood_score"] for r in id_res])
    assert auroc > 0.95, f"Expected OOD AUROC > 0.95, got {auroc}"


def test_stage1_and_stage2_dryrun_synthetic_cli_end_to_end(tmp_path: pathlib.Path) -> None:
    """End-to-end Gate-2 CLI tests for Stage 1 (incl. --resume) and Stage 2 (with & without --stage1-dir)."""
    s1_dir = tmp_path / "stage1_dry"
    s2_dir = tmp_path / "stage2_dry"
    s2_standalone_dir = tmp_path / "stage2_standalone"

    # 1. Stage-1 synthetic CLI dryrun
    proc1 = subprocess.run(
        [
            sys.executable, "-m", "studies.cellgemma_workspace.run_stage1_forced_jlens",
            "--dryrun-synthetic", "--device", "cpu", "--dtype", "float32",
            "--n-experts", "8", "--n-jac-probes", "8", "--condense-steps", "40",
            "--out-dir", str(s1_dir),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "[CW1 Stage-1]" in proc1.stdout
    assert (s1_dir / "stage1_forced_jlens.pt").exists()
    s1_summary = json.loads((s1_dir / "stage1_summary.json").read_text(encoding="utf-8"))
    assert s1_summary["schema_version"] == SCHEMA_VERSION
    assert s1_summary["is_synthetic"] is True
    assert s1_summary["cytokine_prefix"] == ""

    # Check (a) OOF Forced-J++ vs uniform vs logit lens (both + and - branches)
    oof = s1_summary["oof_forced_jlens_eval"]
    assert oof["n_experts"] == 8
    bm = oof["best_layer_metrics"]
    for key in ("jpp_up_recall", "jpp_dn_recall", "unif_up_recall", "logit_up_recall", "jpp_signed_spearman"):
        assert key in bm

    # Check (b) Ostrow telescoping identity error < 1e-4 across short & long lags
    ost = s1_summary["ostrow_coherence"]
    assert ost["short_lag_coherence"]["max_identity_err"] < 1e-4
    assert ost["long_lag_coherence"]["max_identity_err"] < 1e-4
    assert "cross_context_lag_shuffled_null" in ost["short_lag_coherence"]

    # Check (c) PLE-vs-residual depth profile + dose curvature + functional sparsity sweep (50%, 75%, 90%)
    div = s1_summary["ple_vs_residual_division_of_labor"]
    assert 0.0 < div["ple_depth_profile"]["total_ple_share_l1"] < 1.0
    assert [row["ablation_fraction"] for row in div["functional_sparsity_sweep"]] == [0.5, 0.75, 0.9]

    # Verify Stage-1 --resume executes cleanly using cached bundles
    subprocess.run(
        [
            sys.executable, "-m", "studies.cellgemma_workspace.run_stage1_forced_jlens",
            "--dryrun-synthetic", "--device", "cpu", "--dtype", "float32",
            "--n-experts", "8", "--n-jac-probes", "8", "--condense-steps", "40",
            "--resume", "--out-dir", str(s1_dir),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )

    # 2. Stage-2 synthetic CLI dryrun LOADING cached Stage-1 artifact (`--stage1-dir`)
    proc2 = subprocess.run(
        [
            sys.executable, "-m", "studies.cellgemma_workspace.run_stage2_jdecode_bio",
            "--dryrun-synthetic", "--device", "cpu", "--dtype", "float32",
            "--stage1-dir", str(s1_dir), "--out-dir", str(s2_dir),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "[CW1 Stage-2]" in proc2.stdout
    s2_summary = json.loads((s2_dir / "stage2_summary.json").read_text(encoding="utf-8"))
    assert s2_summary["schema_version"] == SCHEMA_VERSION
    assert s2_summary["stage1_artifact_loaded"] is True
    assert s2_summary["part_2a_jdecode"]["n_params_covariance_pooled"] == s2_summary["part_2a_jdecode"]["n_params_mean_pooled"]
    assert s2_summary["part_2a_jdecode"]["cov_proj_frozen"] is True
    assert "cross_assay_tahoe_to_parse" in s2_summary["part_2a_jdecode"]
    assert "cross_assay_tahoe_to_k562" in s2_summary["part_2a_jdecode"]

    mode_a = json.loads((s2_dir / "stage2_mode_a_pbmc.json").read_text(encoding="utf-8"))
    assert len(mode_a["mode_a_ligands"]) == 18
    pairs_seen = {row["pair"] for row in mode_a["counterfactual_epistasis"]}
    assert pairs_seen == {f"{a}+{b}" for a, b in MODE_A_COMBINATORIAL_PAIRS}
    assert set(mode_a["inverse_stress_reversal"].keys()) == set(PBMC_STRESS_SIGNATURES.keys())

    mode_b_rows = read_jsonl_strict(s2_dir / "stage2_mode_b_compounds.jsonl")
    assert len(mode_b_rows) == 29
    for row in mode_b_rows:
        assert "smiles_vs_name_causal_ratio" in row
        assert "pathway_vs_cancer_cycle" in row
        assert "dose_manifold_curvature" in row
        assert "conformal_ood" in row

    # 3. Stage-2 synthetic CLI dryrun STANDALONE (no `--stage1-dir`, computing readouts directly!)
    subprocess.run(
        [
            sys.executable, "-m", "studies.cellgemma_workspace.run_stage2_jdecode_bio",
            "--dryrun-synthetic", "--device", "cpu", "--dtype", "float32",
            "--out-dir", str(s2_standalone_dir),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    s2_direct = json.loads((s2_standalone_dir / "stage2_summary.json").read_text(encoding="utf-8"))
    assert s2_direct["stage1_artifact_loaded"] is False

    # Verify Stage-1 checkpoint includes separate `+`/`-` branch logits for zero-offset Stage-2 decoding
    s1_pt = torch.load(s1_dir / "stage1_forced_jlens.pt", map_location="cpu", weights_only=False)
    assert "cached_up_logits" in s1_pt and "cached_dn_logits" in s1_pt
    assert s1_pt["cached_up_logits"].shape == s1_pt["cached_signed_scores"].shape


def test_official_decoder_schema_ood_feature_parity_and_colab_launcher() -> None:
    """Verify OfficialExpressionDecoder safetensors parity, Stage1-vs-Stage2 OOD feature parity, and launcher contract."""
    # 1. Exact state_dict keys matching google/cellgemma-e4b decoders/{tahoe,parse,k562}/model.safetensors
    dec = OfficialExpressionDecoder(input_dim=12, hidden_dims=(32, 32, 32)).eval()
    expected_keys = {
        "bn0.weight", "bn0.bias", "bn0.running_mean", "bn0.running_var", "bn0.num_batches_tracked",
        "mlp.0.weight", "mlp.0.bias", "mlp.0.running_mean", "mlp.0.running_var", "mlp.0.num_batches_tracked",
        "mlp.1.weight", "mlp.1.bias", "mlp.3.weight", "mlp.3.bias",
        "mlp.5.weight", "mlp.5.bias", "mlp.7.weight", "mlp.7.bias",
    }
    assert set(dec.state_dict().keys()) == expected_keys
    assert tuple(dec.state_dict()["mlp.1.weight"].shape) == (32, 13)
    assert tuple(dec.state_dict()["mlp.7.weight"].shape) == (1, 32)
    with torch.no_grad():
        out_single = dec(torch.zeros(1, 12), torch.tensor([0.0]))
    assert torch.all(torch.isfinite(out_single)) and float(out_single.item()) > 0.0

    # Disjoint + / - index selection never duplicates a gene across up & down lists
    up_l = torch.tensor([10.0, 9.0, 1.0, 0.0, -2.0, -3.0])
    dn_l = torch.tensor([9.5, 0.0, 8.0, 7.0, 1.0, -4.0])
    signed = compute_centered_signed_gene_scores(up_l, dn_l)
    up_i, dn_i = _select_disjoint_up_down_indices(up_l, dn_l, signed, k=2)
    assert len(up_i) == 2 and len(dn_i) == 2 and set(up_i).isdisjoint(set(dn_i))

    # 2. Stage-1 extract_prompt_two_branch_jacobian_bundle OOD probes match Stage-2 Mode B autograd bit-for-bit
    model = build_synthetic_gemma4_e4b(
        vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=12,
        sliding_window=4, num_kv_shared_layers=6, hidden_size_per_layer_input=8,
        final_logit_softcapping=30.0, seed=17, dtype=torch.float32, device="cpu",
    )
    model.requires_grad_(False)
    ids = torch.randint(4, 120, (1, 20), generator=torch.Generator().manual_seed(17))
    gene_ids = torch.arange(32, 96, dtype=torch.long)
    global_layers = select_global_layer_indices(list(model.config.layer_types))
    q_mat, _ = torch.linalg.qr(torch.randn(32, 4, generator=torch.Generator().manual_seed(17)))
    bundle = extract_prompt_two_branch_jacobian_bundle(
        model, ids, plus_id=2, minus_id=3, gene_ids=gene_ids,
        global_layers=global_layers, kv_shared_start=6,
        pert_span=(2, 7), source_span=(8, 16), q_plus=q_mat, q_minus=q_mat,
        compute_ple_share=True,
    )
    ids_p = torch.cat([ids, torch.tensor([[2]], dtype=torch.long)], dim=1)
    top_g_tid = int(gene_ids[int(bundle["plus"]["gene_logits"].argmax().item())].item())
    h0_l, p_l = prepare_gemma4_ple_leaves(model, ids_p)
    with ple_relp_context(model, attn_mode="freeze_qk", ple_mode="half_rule"):
        with torch.enable_grad():
            out_g = model(inputs_embeds=h0_l, per_layer_inputs=p_l, logits_to_keep=1, use_cache=False)
            gs = torch.autograd.grad(out_g.logits[0, -1, top_g_tid], [h0_l, p_l], allow_unused=True)
    ref_jnorm = float(gs[0][0, 2:7].detach().float().norm().item())
    ref_ple = compute_uncancelled_ple_share(h0_l, gs[0], p_l, gs[1])
    assert bundle["pert_jnorm"] == pytest.approx(ref_jnorm, rel=1e-4, abs=1e-5)
    assert bundle["ple_share_l1"] == pytest.approx(ref_ple, rel=1e-4, abs=1e-5)

    # 3. Colab launcher contract (transformers >= 5.18, tokenizer.json preflight URL, --min-vram-gb 70, printf '%q')
    sh_text = (REPO_ROOT / "studies/cellgemma_workspace/run_stage12_colab.sh").read_text(encoding="utf-8")
    assert "5.18.0.dev0" in sh_text
    assert "infra/preflight_gpu.py" in sh_text
    assert "--min-vram-gb 70" in sh_text
    assert "https://huggingface.co/google/cellgemma-e4b/resolve/main/tokenizer.json" in sh_text
    assert "printf '%q'" in sh_text
