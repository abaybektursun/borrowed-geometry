"""Gate-2 local CPU unit test suite for CellGemma Chemistry Benchmark (`CB1`).

Verifies every core mathematical, alignment, CV, and attribution invariant BEFORE booting Colab GPU:
  1. Leak-free 5-fold compound-grouped CV (`make_inchikey_group_folds`) + zero-leakage OOF Ridge,
     Tanimoto k-NN, Mean-Shift, calibrated CellGemma, and nested-CV hybrid ensemble.
  2. Exact SMILES heavy-atom character-span scanning and BPE-to-RDKit atom alignment (conservation of
     token-to-atom attribution sum, explicit multi-atom BPE span tracking, syntax-only token separation).
  3. Optional RDKit tests (run automatically when RDKit is installed on Colab, cleanly skipped locally):
     canonicalization + salt-stripped 14-char InChIKey overlap, 1-to-1 RDKit span verification,
     SMARTS matching, warhead/spectator edits, chiral inversion (`2D ECFP4 Tanimoto == 1.0`),
     length-matched causal ablation pairs, and 2D vector layout export.
  4. Real synthetic mini `Gemma4ForCausalLM` end-to-end `PLE-RelP` Euler conservation (`< 1e-4` fp32),
     stock RelP failure control (`> 1e-2`), KV-shared `v_proj` zero cross-position gradient boundary,
     and strict `allow_nan=False` JSON schema output.
"""

from __future__ import annotations

import importlib.util
import json
import pathlib

import numpy as np
import pytest
import torch

from studies.cellgemma_chembench.data_openproblems import (
    classify_overlap_stratum,
    compute_auroc,
    compute_benchmark_metrics,
    compute_tanimoto_matrix,
    extract_high_tanimoto_pairs,
    make_inchikey_group_folds,
    paired_wilcoxon_and_bootstrap,
    predict_cellgemma_calibrated_oof,
    predict_hybrid_ensemble_oof,
    predict_mean_shift_oof,
    predict_morgan_ridge_oof,
    predict_tanimoto_knn_oof,
    rowwise_pearson,
    rowwise_rmse,
    spearman_1d,
)
from studies.cellgemma_chembench.run_chembench_colab import _run_synthetic_chembench
from studies.cellgemma_chembench.smiles_substructure_map import (
    align_bpe_tokens_to_smiles_atoms,
    scan_smiles_atom_char_spans,
)

HAS_RDKIT = importlib.util.find_spec("rdkit") is not None


def test_inchikey_group_folds_zero_leakage() -> None:
    """Identical 14-char InChIKeys (salts/stereoisomers) must never span multiple folds."""
    keys = [
        "AAAAAAAAAAAAAA",
        "AAAAAAAAAAAAAA",
        "BBBBBBBBBBBBBB",
        "BBBBBBBBBBBBBB",
        "CCCCCCCCCCCCCC",
        "DDDDDDDDDDDDDD",
        "EEEEEEEEEEEEEE",
        "FFFFFFFFFFFFFF",
        "GGGGGGGGGGGGGG",
        "HHHHHHHHHHHHHH",
    ]
    folds = make_inchikey_group_folds(keys, n_splits=5, seed=42)
    assert folds.shape == (len(keys),)
    assert set(folds.tolist()) == {0, 1, 2, 3, 4}
    assert folds[0] == folds[1]
    assert folds[2] == folds[3]


def test_oof_baselines_and_nested_hybrid_no_leakage() -> None:
    """Verify closed-form SVD Ridge, Tanimoto k-NN, calibrated CellGemma, and nested hybrid beat Mean-Shift on signal."""
    rng = np.random.default_rng(123)
    n_comp, n_bits, n_genes = 45, 64, 120
    ik14 = [f"TESTIK{i:08d}" for i in range(n_comp)]
    folds = make_inchikey_group_folds(ik14, n_splits=5, seed=42)

    fp = (rng.random((n_comp, n_bits)) > 0.72).astype(np.float32)
    w_true = rng.standard_normal((n_bits, n_genes)).astype(np.float32) * 0.35
    mu_true = rng.standard_normal((1, n_genes)).astype(np.float32) * 0.5
    y = (mu_true + fp @ w_true + rng.standard_normal((n_comp, n_genes)).astype(np.float32) * 0.25).astype(np.float32)
    # CellGemma zero-shot carries true residual signal plus orthogonal noise
    cg_scores = ((y - mu_true) * 1.4 + rng.standard_normal((n_comp, n_genes)).astype(np.float32) * 0.5).astype(
        np.float32
    )

    p_ms = predict_mean_shift_oof(y, folds)
    p_rg, alphas = predict_morgan_ridge_oof(fp, y, folds)
    p_kn = predict_tanimoto_knn_oof(compute_tanimoto_matrix(fp), y, folds, k=5)
    p_cg = predict_cellgemma_calibrated_oof(cg_scores, y, folds, gene_shrinkage_lambda=25.0)
    p_hy, weights = predict_hybrid_ensemble_oof(cg_scores, fp, y, folds, gene_shrinkage_lambda=25.0)

    assert len(alphas) == 5
    assert len(weights) == 5 and all(0.0 <= w <= 1.0 for w in weights)

    rmse_ms = float(rowwise_rmse(y, p_ms).mean())
    rmse_rg = float(rowwise_rmse(y, p_rg).mean())
    rmse_kn = float(rowwise_rmse(y, p_kn).mean())
    rmse_cg = float(rowwise_rmse(y, p_cg).mean())
    rmse_hy = float(rowwise_rmse(y, p_hy).mean())
    assert rmse_rg < rmse_ms
    assert rmse_kn < rmse_ms
    assert rmse_cg < rmse_ms
    assert rmse_hy <= min(rmse_rg, rmse_cg) + 0.05

    m_cg = compute_benchmark_metrics(y, p_cg, n_boot=200)
    assert m_cg["pearson_delta"]["value"] > 0.70
    assert m_cg["sign_accuracy_top100"]["value"] > 0.75
    assert m_cg["mrrmse"]["lo"] <= m_cg["mrrmse"]["value"] <= m_cg["mrrmse"]["hi"]


def test_overlap_stratification_logic() -> None:
    ref = {
        "tahoe_ik14": {"TAHOE111111111"},
        "sciplex3_ik14": {"SCIPX222222222"},
        "l1000_ik14": {"L1000333333333", "TAHOE111111111"},
    }
    s_t = classify_overlap_stratum("TAHOE111111111", ref)
    s_s = classify_overlap_stratum("SCIPX222222222", ref)
    s_l = classify_overlap_stratum("L1000333333333", ref)
    s_u = classify_overlap_stratum("NOVEL444444444", ref)

    assert s_t["stratum"] == "scrna_cancer_seen_to_pbmc" and s_t["in_tahoe"] and s_t["in_l1000"]
    assert s_s["stratum"] == "scrna_cancer_seen_to_pbmc" and s_s["in_sciplex3"]
    assert s_l["stratum"] == "l1000_only_to_pbmc" and s_l["in_l1000"] and not s_l["in_any_scrna_cancer"]
    assert s_u["stratum"] == "unseen_all_checked" and not s_u["in_any_checked"]


def test_smiles_atom_span_scanner_and_bpe_alignment_conservation() -> None:
    """BPE-to-atom alignment must conserve exact attribution sum and disclose multi-atom BPE spans."""
    # Belinostat-like hydroxamic acid sulfonamide SMILES with bracketed & halogen atoms
    smi = "O=C(NO)/C=C/c1cccc(S(=O)(=O)Nc2ccc(Cl)cc2)c1"
    spans = scan_smiles_atom_char_spans(smi)
    syms = [s["symbol"] for s in spans]
    # Check key heteroatoms & two-letter Cl parsed as 1 atom (not C + l!)
    assert "Cl" in syms
    assert "S" in syms
    assert syms.count("O") == 4
    assert syms.count("N") == 2

    # Construct realistic multi-atom BPE chunks covering the exact SMILES string
    bpe_chunks = [
        ("O=C(", 0, 4, 2.0),
        ("NO)", 4, 7, 5.0),
        ("/C=C/", 7, 12, 1.5),
        ("c1cccc(", 12, 19, 1.0),
        ("S(=O)(=O)", 19, 28, 3.0),
        ("Nc2ccc(", 28, 35, 2.5),
        ("Cl)", 35, 38, 4.0),
        ("cc2)", 38, 42, 0.5),
        ("c1", 42, 44, 0.5),
    ]
    bpe_tokens = [
        {"token": tok, "rel_start": s, "rel_end": e, "relp_l1": val} for tok, s, e, val in bpe_chunks
    ]
    aligned = align_bpe_tokens_to_smiles_atoms(smi, bpe_tokens, verify_rdkit=False)
    assert aligned["n_atoms"] == len(spans)
    assert aligned["n_bpe_tokens"] == len(bpe_chunks)
    # Exact sum conservation: sum(atom_relp_share) == atom_bearing_relp_l1
    assert abs(sum(aligned["atom_relp_share"]) - aligned["atom_bearing_relp_l1"]) < 1e-10
    assert abs(aligned["total_smiles_relp_l1"] - sum(x[3] for x in bpe_chunks)) < 1e-10
    # Multi-atom BPE span disclosure: `c1cccc(` covers 5 carbon atoms
    assert aligned["multi_atom_bpe_token_fraction"] > 0.5
    c_ring_tok = aligned["bpe_tokens"][3]
    assert c_ring_tok["is_multi_atom_bpe"] is True
    assert c_ring_tok["n_covered_atoms"] == 5
    # Verify syntax-only tokens (`(`, `)`) stay separated cleanly
    bpe_with_syntax = [
        {"token": "C", "rel_start": 0, "rel_end": 1, "relp_l1": 3.0},
        {"token": "(=", "rel_start": 1, "rel_end": 3, "relp_l1": 1.0},
        {"token": "O", "rel_start": 3, "rel_end": 4, "relp_l1": 4.0},
        {"token": ")", "rel_start": 4, "rel_end": 5, "relp_l1": 0.5},
        {"token": "N", "rel_start": 5, "rel_end": 6, "relp_l1": 2.0},
    ]
    al_syn = align_bpe_tokens_to_smiles_atoms("C(=O)N", bpe_with_syntax, verify_rdkit=False)
    assert abs(al_syn["syntax_only_relp_l1"] - 1.5) < 1e-10
    assert abs(al_syn["atom_bearing_relp_l1"] - 9.0) < 1e-10


def test_paired_stats_auroc_and_mmp_extraction() -> None:
    a = [0.50, 0.42, 0.61, 0.39, 0.55, 0.48, 0.70, 0.52, 0.44, 0.58]
    b = [0.10, 0.12, 0.14, 0.08, 0.11, 0.09, 0.15, 0.13, 0.11, 0.12]
    st = paired_wilcoxon_and_bootstrap(a, b, n_boot=1000, seed=7)
    assert st["wilcoxon_p"] < 0.01
    assert st["ci_lo"] > 0.25
    assert st["median_ratio"] > 3.5

    assert abs(compute_auroc([0.9, 0.8, 0.7], [0.1, 0.2, 0.3]) - 1.0) < 1e-12
    assert abs(compute_auroc([0.1, 0.2], [0.8, 0.9]) - 0.0) < 1e-12

    rng = np.random.default_rng(9)
    fp = np.zeros((4, 16), dtype=np.float32)
    fp[0, :8] = 1.0
    fp[1, :7] = 1.0
    fp[2, 8:] = 1.0
    fp[3, 9:] = 1.0
    tan = compute_tanimoto_matrix(fp)
    wet = rng.standard_normal((4, 32)).astype(np.float32)
    cg = wet + 0.1 * rng.standard_normal((4, 32)).astype(np.float32)
    comps = [{"sm_name": f"D{i}", "canonical_smiles": "CCO", "moa": "test", "stratum": "u"} for i in range(4)]
    pairs = extract_high_tanimoto_pairs(tan, wet, cg, comps, min_tanimoto=0.5)
    assert len(pairs) == 2
    assert spearman_1d(np.array([1.0, 2.0, 3.0, 4.0]), np.array([1.0, 2.0, 3.0, 4.0])) > 0.999
    assert float(rowwise_pearson(wet, wet).mean()) > 0.999


@pytest.mark.skipif(not HAS_RDKIT, reason="RDKit installed on Colab GPU container, optional on laptop")
def test_rdkit_chemistry_edits_and_2d_export() -> None:
    from studies.cellgemma_chembench.data_openproblems import (
        canonicalize_smiles_and_inchikey,
        compute_morgan_ecfp4_matrix,
        export_mol_2d_graph,
    )
    from studies.cellgemma_chembench.smiles_substructure_map import (
        generate_causal_relp_ablation_pair,
        generate_chiral_inversion_smiles,
        generate_warhead_and_spectator_edits,
        match_smarts_functional_groups,
        verify_spans_against_rdkit,
    )

    belinostat = "O=C(NO)/C=C/c1cccc(S(=O)(=O)Nc2ccccc2)c1"
    c1 = canonicalize_smiles_and_inchikey(belinostat)
    c2 = canonicalize_smiles_and_inchikey(belinostat + ".Cl")
    assert c1["valid"] and c2["valid"]
    assert c1["inchikey14"] == c2["inchikey14"]

    spans = scan_smiles_atom_char_spans(c1["parent_smiles"])
    assert verify_spans_against_rdkit(c1["parent_smiles"], spans)

    wh = generate_warhead_and_spectator_edits(c1["parent_smiles"])
    assert wh is not None and wh["warhead_edit"]["edit_name"] == "hydroxamate_to_methyl_ester"

    chiral_drug = "CC#CCn1c(N2CCC[C@@H](N)C2)nc2c1c(=O)n(Cc1nc(C)c3ccccc3n1)c(=O)n2C"
    ch = generate_chiral_inversion_smiles(chiral_drug)
    assert ch is not None and ch["inverted_smiles"] != ch["parent_smiles"]
    fp_pair = compute_morgan_ecfp4_matrix([ch["parent_smiles"], ch["inverted_smiles"]], use_chirality=False)
    assert abs(float(compute_tanimoto_matrix(fp_pair)[0, 1]) - 1.0) < 1e-6

    atom_scores = np.linspace(0.1, 2.0, len(spans)).tolist()
    grps = match_smarts_functional_groups(c1["parent_smiles"], atom_scores)
    assert any(g["group"] == "hydroxamic_acid" for g in grps)
    abl = generate_causal_relp_ablation_pair(c1["parent_smiles"], atom_scores)
    assert abl is not None and abl["relp_sum_ratio"] > 1.2

    g2d = export_mol_2d_graph(c1["parent_smiles"])
    assert g2d["n_atoms"] == len(spans) and len(g2d["bonds"]) > 0


def test_synthetic_mini_gemma4_chembench_end_to_end(tmp_path: pathlib.Path) -> None:
    """Full synthetic mini-Gemma4 Gate-2 check: Euler < 1e-4, stock RelP broken, KV-shared v_proj == 0."""
    out_dir = tmp_path / "synth_cb1"
    res = _run_synthetic_chembench(
        device="cpu",
        dtype=torch.float32,
        out_dir=out_dir,
        seed=42,
    )
    assert res["overall_verdict"] == "PASS"
    assert res["euler_ple_half_rule"]["passed"] is True
    assert res["euler_ple_half_rule"]["rel_err"] < 1e-4
    assert res["euler_ple_half_rule"]["fwd_max_diff"] < 1e-5
    assert res["euler_stock_no_ple"]["rel_err"] > 1e-2
    assert res["v_proj_shared_max_frob"] <= 1e-6

    saved = json.loads((out_dir / "chembench_summary.json").read_text(encoding="utf-8"))
    assert saved["schema_version"] == "cb1_v1.0"
    assert saved["overall_verdict"] == "PASS"
