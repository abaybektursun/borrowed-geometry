"""Gate-2 CPU Synthetic-Tensor Unit Tests for CellGemma Forced Workspace (`CW1`).

Runs on REAL mini `Gemma4ForCausalLM` instances (active PLE gates, 5:1 sliding:full attention,
cross-layer KV sharing, tied embeddings, `final_logit_softcapping=30.0`) on CPU so every
mathematical, autograd, dtype, and schema invariant is verified before booting a cloud GPU.
"""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys

import pytest
import torch

from studies.cellgemma_workspace.forced_jlens import (
    CovariancePooledJDecode,
    anti_product_code_cov_loss,
    cellgemma_positivity_bound,
    compute_counterfactual_epistasis,
    condense_expert_jacobians_linearized,
    jmrs_jacobian_reliance_loss,
    oblique_jspace_patch,
    ostrow_coherence_factors,
    rbf_hsic_loss,
    sdpa_math_context,
)
from studies.cellgemma_workspace.personal_profile import (
    DEFAULT_FITNESS_REPO,
    build_personal_profile_manifest,
    classify_compound_name,
)
from studies.cellgemma_workspace.ple_relp import (
    audit_global_funnel_share,
    audit_kv_sharing_boundary,
    build_synthetic_gemma4_e4b,
    ple_relp_context,
    verify_ple_euler_conservation,
)
from studies.cellgemma_workspace.report_cw import format_stage0_report
from studies.cellgemma_workspace.run_stage0_diagnostic import (
    _build_cellgemma_drug_prompt,
    _parse_signed_deg_sequence,
    _spearman_1d,
)
from studies.cellgemma_workspace.schema import atomic_write_json, read_jsonl_strict


@pytest.fixture(scope="module")
def mini_gemma4():
    return build_synthetic_gemma4_e4b(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=12,
        sliding_window=8,
        num_kv_shared_layers=6,
        hidden_size_per_layer_input=16,
        final_logit_softcapping=30.0,
        seed=42,
        dtype=torch.float32,
        device="cpu",
    )


def test_ple_relp_all_modes_euler_and_hook_cleanup(mini_gemma4) -> None:
    """Verify exact joint Euler conservation across active PLE modes, stock failure, and zero hook leaks."""
    gen = torch.Generator().manual_seed(7)
    input_ids = torch.randint(4, 250, (1, 16), generator=gen)
    with torch.no_grad():
        tid = int(mini_gemma4(input_ids=input_ids, logits_to_keep=1, use_cache=False).logits[0, -1].argmax().item())

    for mode in ("half_rule", "residual_only", "forcing_only"):
        rec = verify_ple_euler_conservation(
            mini_gemma4, input_ids, target_token_id=tid, readout_pos=-1,
            ple_mode=mode, attn_mode="freeze_qk", tol=1e-5,
        )
        assert rec.passed, f"ple_mode={mode} failed Euler conservation: {rec}"
        assert rec.fwd_max_diff < 1e-5
        assert rec.rel_err < 1e-5

    rec_half = verify_ple_euler_conservation(
        mini_gemma4, input_ids, target_token_id=tid, readout_pos=-1,
        ple_mode="half_rule", attn_mode="freeze_qk", tol=1e-5,
    )
    assert 0.0 < rec_half.ple_relevance_share_l1 < 1.0

    # Negative control: stock RelP without PLE rules MUST violate Euler conservation
    rec_stock = verify_ple_euler_conservation(
        mini_gemma4, input_ids, target_token_id=tid, readout_pos=-1,
        ple_mode="none", attn_mode="freeze_qk", tol=1e-5,
    )
    assert not rec_stock.passed and rec_stock.rel_err > 1e-2

    # Exception inside ple_relp_context must leave zero hooks on model
    with pytest.raises(RuntimeError, match="intentional"):
        with ple_relp_context(mini_gemma4, attn_mode="freeze_qk", ple_mode="half_rule"):
            raise RuntimeError("intentional")
    leftover = sum(len(m._forward_hooks) + len(m._forward_pre_hooks) for m in mini_gemma4.modules())
    assert leftover == 0


def test_kv_boundary_and_global_funnel_under_both_relp_modes(mini_gemma4) -> None:
    """Verify exact 0 cross-pos Jacobian for KV-shared layers and exact 1.0 global funnel share."""
    gen = torch.Generator().manual_seed(11)
    input_ids = torch.randint(4, 250, (1, 48), generator=gen)

    records = audit_kv_sharing_boundary(
        mini_gemma4, input_ids, source_pos=1, target_pos=47, n_probes=3, seed=0, use_ple_relp=True,
    )
    assert len(records) == 12
    for r in records:
        if r.is_kv_shared:
            assert r.cross_pos_jac_frob == 0.0
            assert r.same_pos_jac_frob > 0.0
    l5 = next(r for r in records if r.layer_idx == 5)
    assert l5.layer_type == "full_attention" and l5.cross_pos_jac_frob > 0.0 and l5.v_write_cross_pos_frob > 0.0

    # Must hold under BOTH use_ple_relp=True AND use_ple_relp=False (k_proj + v_proj detached!)
    for use_relp in (True, False):
        funnel = audit_global_funnel_share(
            mini_gemma4, input_ids, source_pos=(1, 3), target_pos=47, n_probes=3, seed=0,
            use_ple_relp=use_relp, include_ple=True,
        )
        assert funnel["full_cross_frob"] > 0.0
        assert funnel["sliding_only_frob"] == 0.0
        assert funnel["global_funnel_energy_share"] == pytest.approx(1.0, abs=1e-6)


def test_positivity_bound_c1_smooth_nan_free_and_second_order() -> None:
    """Verify NaN-free exact engine.py parity (incl. ctrl==1e-6 trap) and 2nd-order autograd stability."""
    eps = 1e-6
    x_base = torch.tensor([0.0, eps, 0.01, 2.5, 10.0], requires_grad=True)
    raw = torch.tensor([-100.0, 0.5, -5.0, 0.0, 3.0], requires_grad=True)
    out = cellgemma_positivity_bound(raw, x_base, eps=eps, add_eps=True)
    assert torch.all(x_base + out >= 0.0)
    assert float(out[4].item()) == pytest.approx(3.0 + eps, abs=1e-6)

    # First-order + second-order autograd must produce zero NaNs even at ctrl==eps and raw>0
    g_raw, g_xb = torch.autograd.grad(out.sum(), [raw, x_base], create_graph=True)
    assert torch.all(torch.isfinite(g_raw)) and torch.all(torch.isfinite(g_xb))
    assert float(g_raw[1].item()) == pytest.approx(1.0, abs=1e-5)  # exact slope 1.0 at ctrl==eps, raw>0
    g2_raw, g2_xb = torch.autograd.grad((g_raw.sum() + g_xb.sum()), [raw, x_base])
    assert torch.all(torch.isfinite(g2_raw)) and torch.all(torch.isfinite(g2_xb))


def test_oblique_jspace_patch_pin_ridge_norm_and_rank_guard() -> None:
    """Verify exact pin, orthogonal invariance, norm preservation, and strict rank check."""
    torch.manual_seed(0)
    d, k = 64, 6
    atoms = torch.randn(d, k)
    atoms[:, 1] = atoms[:, 0] + 0.3 * torch.randn(d)
    h = torch.randn(4, d)
    c_star = torch.randn(4, k)

    h_patched = oblique_jspace_patch(h, atoms, c_star, alpha=1.0, strict_rank=True)
    v_pinv = torch.linalg.pinv(atoms.double())
    c_rec = (h_patched.double() @ v_pinv.T).float()
    assert torch.allclose(c_rec, c_star, atol=1e-5, rtol=1e-5)

    q_orth, _ = torch.linalg.qr(atoms.double())
    diff = (h_patched - h).double()
    assert float((diff - (diff @ q_orth) @ q_orth.T).abs().max().item()) < 1e-5

    # Norm preservation keeps exact ||h_patched|| == ||h||
    h_normed = oblique_jspace_patch(h, atoms, c_star, alpha=1.0, ridge=1e-3, preserve_norm=True)
    assert torch.allclose(h_normed.norm(dim=-1), h.norm(dim=-1), atol=1e-5)

    # Collinear atoms must raise under strict_rank=True
    bad = atoms.clone()
    bad[:, 1] = bad[:, 0]
    with pytest.raises(ValueError, match="Rank-deficient"):
        oblique_jspace_patch(h, bad, c_star, strict_rank=True)


def test_covariance_pooled_jdecode_fp32_bf16_mask_and_empty_source() -> None:
    """Verify CovariancePooledJDecode handles fp32, bf16, T=0, and padded source_mask cleanly."""
    torch.manual_seed(3)
    for dt in (torch.float32, torch.bfloat16):
        dec = CovariancePooledJDecode(d_model=32, n_global_layers=7, cov_rank=8, hidden_dim=16).to(dtype=dt)
        spec = torch.randn(2, 40, 7, 2, dtype=dt, requires_grad=True)
        src = torch.randn(2, 12, 32, dtype=dt)
        xb = torch.rand(2, 40, dtype=dt)
        mask = torch.ones(2, 12, dtype=torch.bool)
        mask[1, 8:] = False
        out = dec(spec, src, xb, source_mask=mask)
        assert out.shape == (2, 40)
        assert torch.all(torch.isfinite(out))
        assert torch.all(xb.float() + out.float() >= 0.0)
        out.sum().backward()
        assert spec.grad is not None and float(spec.grad.abs().sum().item()) > 0.0

        # T == 0 empty source must not return NaN
        empty_ctx = dec.pool_source_covariance(torch.empty(2, 0, 32, dtype=dt))
        assert torch.all(torch.isfinite(empty_ctx))


def test_jmrs_on_real_mini_gemma4_with_sdpa_math_and_hsic_product_codes(mini_gemma4) -> None:
    """Verify J-MRS 2nd-order backward on real Gemma4 (SDPA MATH) + HSIC catching all Prop. 3–4 blind spots."""
    torch.manual_seed(13)
    # 1. Real mini_gemma4 2nd-order J-MRS backward test inside sdpa_math_context
    layer_mod = mini_gemma4.model.layers[5]
    saved_req = [(p, p.requires_grad) for p in mini_gemma4.parameters()]
    for p, _ in saved_req:
        p.requires_grad_(False)
    layer_mod.mlp.down_proj.weight.requires_grad_(True)
    captured_h: list[torch.Tensor | None] = [None]

    def _cap(mod, inp, out):
        # Ensure h_layer is differentiable even when upstream layers are frozen
        h_node = out if out.requires_grad else out.detach().requires_grad_(True)
        captured_h[0] = h_node
        return h_node

    h_hook = mini_gemma4.model.layers[4].register_forward_hook(_cap)
    try:
        input_ids = torch.randint(4, 250, (1, 12))
        v_nuis, _ = torch.linalg.qr(torch.randn(64, 2))
        with sdpa_math_context():
            out = mini_gemma4(input_ids=input_ids, logits_to_keep=1, use_cache=False)
            logits = out.logits[0, -1, :32]
            assert captured_h[0] is not None
            loss = jmrs_jacobian_reliance_loss(
                logits, captured_h[0], v_nuis, n_rademacher=2, token_indices=[11], seed=0,
            )
            loss.backward()
        assert layer_mod.mlp.down_proj.weight.grad is not None
        assert torch.all(torch.isfinite(layer_mod.mlp.down_proj.weight.grad))
        assert float(layer_mod.mlp.down_proj.weight.grad.abs().sum().item()) > 0.0
    finally:
        h_hook.remove()
        layer_mod.mlp.down_proj.weight.grad = None
        for p, req in saved_req:
            p.requires_grad_(req)

    # 2. Anti-product-code N=1 NaN safety
    assert torch.isfinite(anti_product_code_cov_loss(torch.randn(1, 8), torch.tensor([1.0]), torch.eye(8)))

    # 3. RBF-HSIC catches skew-symmetric conditional rotation where raw 2nd-moment cov is blind!
    n = 512
    x_c = torch.randn(n, 4)
    x_nuis = torch.sign(torch.randn(n))
    x_nuis[x_nuis == 0] = 1.0
    # Skew-symmetric B (B^T = -B): E[z_c (B z_c)^T + (B z_c) z_c^T] = 0!
    b_skew = torch.tensor([[0.0, 1.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], [0.0, 0.0, -1.0, 0.0]])
    h_rot = torch.cat([x_c, (x_nuis.unsqueeze(1) * (x_c @ b_skew))], dim=-1)  # [N, 8]
    hsic_signal = float(rbf_hsic_loss(h_rot, x_nuis, torch.eye(8)).item())
    hsic_null = float(rbf_hsic_loss(h_rot, x_nuis[torch.randperm(n)], torch.eye(8)).item())
    assert hsic_signal > hsic_null * 3.0, f"RBF-HSIC failed on skew-symmetric product code: {hsic_signal} vs {hsic_null}"


def test_counterfactual_epistasis_condense_ostrow_and_spearman_ties() -> None:
    """Verify exact finite-difference epistasis, multi-positive J++ condense, Ostrow, and tie-aware Spearman."""
    torch.manual_seed(5)
    # 1. Exact algebraic identity when g_ab == g0 + dA + dB and u_ab == u0 + dA + dB
    g0, da_g, db_g = torch.randn(16), torch.randn(16), torch.randn(16)
    u0, da_u, db_u = torch.randn(16), torch.randn(16), torch.randn(16)
    epi = compute_counterfactual_epistasis(
        g0, g0 + da_g, g0 + db_g, g0 + da_g + db_g,
        u0, u0 + da_u, u0 + db_u, u0 + da_u + db_u,
        downstream_sens=torch.ones(16),
    )
    assert torch.allclose(epi["delta_int"], epi["e_cross"] + epi["e_gate"], atol=1e-5)

    # 2. Multi-positive J++ condensation inside torch.no_grad()
    P, E, d, G = 48, 4, 16, 40
    wu = torch.nn.functional.normalize(torch.randn(G, d), dim=-1)
    pos = torch.randint(0, G, (P, 3))
    transports = torch.nn.functional.normalize(torch.randn(P, E, d), dim=-1)
    for p in range(P):
        transports[p, 0] = torch.nn.functional.normalize(wu[pos[p]].mean(dim=0), dim=-1)
    with torch.no_grad():
        w_cond = condense_expert_jacobians_linearized(transports, wu, None, pos, top_k=5, steps=120)
    assert float(w_cond.norm().item()) == pytest.approx(1.0, abs=1e-5)
    assert float(w_cond[0].item()) > 0.85

    # 3. Ostrow identity
    jacs = torch.randn(6, 5, 16, 16)
    out = ostrow_coherence_factors(jacs, torch.randn(16))
    assert out["product"] == pytest.approx(out["exact_jh_v_norm"], rel=1e-5, abs=1e-5)

    # 4. Tie-aware Spearman MUST return ~0 on disjoint sparse vectors (not +0.9674!)
    a = torch.zeros(1000)
    b = torch.zeros(1000)
    a[:10] = torch.arange(1, 11, dtype=torch.float32)
    b[500:510] = torch.arange(1, 11, dtype=torch.float32)
    assert abs(_spearman_1d(a, b)) < 0.05
    assert _spearman_1d(torch.zeros(100), torch.arange(100, dtype=torch.float32)) == 0.0


def test_personal_profile_aliases_boundaries_prompt_format_and_deg_parser(tmp_path: pathlib.Path) -> None:
    """Verify spelling aliases, word-boundary safety, official prompt format, and strict JSON allow_nan=False."""
    assert classify_compound_name("Epithalon")[1] == "ood_peptide_abstain"
    assert classify_compound_name("Thymogen")[1] == "ood_peptide_abstain"
    assert classify_compound_name("ModaXL 150mg")[0] == "Modafinil"
    assert classify_compound_name("Moda XL")[0] == "Modafinil"
    assert classify_compound_name("BPC-157 (1/2)")[0] == "BPC-157"
    # Chemical derivative collision guards
    assert classify_compound_name("Nicotinamide Riboside")[1] == "unclassified_other"
    assert classify_compound_name("Dihydroberberine")[1] == "unclassified_other"

    # Official prompt formatting parity check
    prompt = _build_cellgemma_drug_prompt(
        drug_name="Rapamycin", smiles="CCO", concentration="0.5 uM",
        source_sentence="GAPDH ACTB", mean_global_sentence="SERPINE1 GAPDH",
    )
    assert prompt.startswith("<bos><|turn>user\nExamine how the single-cell sample,")
    assert prompt.endswith("\nTarget: <turn|>\n<|turn>model\n")

    # DEG parser
    up, dn, smap = _parse_signed_deg_sequence("+CALR -MDM2 +TNF -CALR", {"CALR", "MDM2", "TNF"})
    assert up == ["CALR", "TNF"] and dn == ["MDM2"] and smap["CALR"] > 0 and smap["MDM2"] < 0

    # Strict allow_nan=False check
    with pytest.raises(ValueError):
        atomic_write_json(tmp_path / "bad.json", {"x": float("nan")})

    synth_repo = tmp_path / "synth_profile"
    (synth_repo / "studies" / "cold_flu_resilience" / "data").mkdir(parents=True)
    (synth_repo / "facts").mkdir(parents=True)
    (synth_repo / "studies" / "cold_flu_resilience" / "data" / "immune_variants.json").write_text(
        json.dumps({"variants": [{"rsid": "rs0000001", "gene": "IL6", "axis": "test", "genotype": "CC", "read": "ref"}]}),
        encoding="utf-8",
    )
    (synth_repo / "facts" / "labs.jsonl").write_text(
        json.dumps({"marker": "Leptin", "value": 5.0, "at": "2026-01-01T00:00:00Z", "source": "synth"}) + "\n",
        encoding="utf-8",
    )
    (synth_repo / "facts" / "doses.jsonl").write_text(
        json.dumps({"compound": "Modafinil", "at": "2026-01-01T00:00:00Z"}) + "\n",
        encoding="utf-8",
    )
    manifest = build_personal_profile_manifest(synth_repo)
    assert len(manifest.immune_variants) == 1
    assert "Leptin" in manifest.latest_key_labs
    assert manifest.mode_a_parse_ligands["IL-6"] == "IL6"
    moda = next(c for c in manifest.mode_b_in_domain_compounds if c.name == "Modafinil")
    assert moda.n_logged_doses == 1


def test_stage0_dryrun_synthetic_cli_and_full_report(tmp_path: pathlib.Path) -> None:
    """End-to-end Gate-2 dryrun CLI + full zero-KeyError report (including shortcut_rows)."""
    out_dir = tmp_path / "stage0_dry"
    repo_root = pathlib.Path(__file__).resolve().parents[3]
    proc = subprocess.run(
        [
            sys.executable, "-m", "studies.cellgemma_workspace.run_stage0_diagnostic",
            "--dryrun-synthetic", "--device", "cpu", "--dtype", "float32", "--out-dir", str(out_dir),
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "verdict=PASS" in proc.stdout
    summary = json.loads((out_dir / "stage0_summary.json").read_text(encoding="utf-8"))
    rows = read_jsonl_strict(out_dir / "stage0_shortcut_rows.jsonl")
    report_text = format_stage0_report(summary, rows)
    assert "Overall Verdict: PASS" in report_text
    assert "Sign-Slot Verification" in report_text
    assert "SYNTH_DRUG_A" in report_text
