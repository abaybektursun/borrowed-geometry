"""Unit tests for Exp 17D Colab Hard-Science Ablation Suite."""
from __future__ import annotations

import json
from pathlib import Path

import torch

from studies.borrowed_geometry.experiments.exp17d_colab_hard_science import (
    MaskControlledBackbone,
    PrefixLinearRegressionTask,
    extract_encoder_canonical_layers,
    main,
)
from studies.borrowed_geometry.lib.exp15a_feynman_procrustes import build_feynman_v2_operator
from studies.borrowed_geometry.lib.exp17a_physics import compute_phi_platonic_and_beta_eff


def test_prefix_linear_regression_zero_leakage():
    task = PrefixLinearRegressionTask(d=4, noise_std=0.1)
    b = task.sample(batch_size=8, length=6, seed=123)
    assert b.inputs.shape == (8, 14, 8)
    assert b.targets.shape == (8, 14, 1)
    assert b.mask.shape == (8, 14)
    # Only the final query position has mask=1
    assert float(b.mask[:, :-1].sum().item()) == 0.0
    assert float(b.mask[:, -1].sum().item()) == 8.0
    # Query label y_q is NOT written into inputs[:, -1, d]
    assert float(b.inputs[:, -1, 4].abs().max().item()) == 0.0


def test_mask_controlled_backbone_feynman_modes():
    fv2 = build_feynman_v2_operator(
        d_model=64, n_heads=8, head_dim=8, n_layers=4, compute_dtype=torch.float32
    )
    x = torch.randn(2, 10, 64)
    outs = {}
    for mm in ("causal", "full_prefix_bidir", "upper_ind_prefix_bidir"):
        w = MaskControlledBackbone(fv2, mask_mode=mm, split_idx=1, upper_loops=2)
        y = w(x)
        assert y.shape == x.shape
        assert torch.isfinite(y).all()
        outs[mm] = y
    # Different attention masks must produce distinct activations
    assert not torch.allclose(outs["causal"], outs["upper_ind_prefix_bidir"], atol=1e-4)
    assert not torch.allclose(outs["full_prefix_bidir"], outs["upper_ind_prefix_bidir"], atol=1e-4)


def test_encoder_canonical_extractor_esm_and_roberta():
    from transformers import EsmConfig, EsmModel, RobertaConfig, RobertaModel

    esm = EsmModel(EsmConfig(
        vocab_size=33, hidden_size=32, num_hidden_layers=3, num_attention_heads=4,
        intermediate_size=64, position_embedding_type="rotary",
    )).eval()
    c_esm = extract_encoder_canonical_layers(esm, arch_tag="esm2")
    r_esm = compute_phi_platonic_and_beta_eff(c_esm)
    assert 0.0 <= r_esm["phi_platonic"] <= 1.0
    assert r_esm["beta_eff"] > 0.0

    rob = RobertaModel(RobertaConfig(
        vocab_size=64, hidden_size=32, num_hidden_layers=3, num_attention_heads=4,
        intermediate_size=64,
    )).eval()
    c_rob = extract_encoder_canonical_layers(rob, arch_tag="roberta")
    r_rob = compute_phi_platonic_and_beta_eff(c_rob)
    assert 0.0 <= r_rob["phi_platonic"] <= 1.0
    assert r_rob["beta_eff"] > 0.0


def test_exp17d_dry_end_to_end(tmp_path: Path):
    out_dir = tmp_path / "exp17d_dry"
    rc = main([
        "--out-dir", str(out_dir),
        "--phases", "mask_ablation", "mlm_and_duality", "proteins_reliability_and_stitch", "oos_phi_generalization", "smollm2_beta_prediction",
        "--dry", "--device", "cpu", "--train-steps", "4", "--batch-size", "4",
    ])
    assert rc == 0
    summary = json.loads((out_dir / "summary.json").read_text())
    assert set(summary["phases"].keys()) == {
        "mask_ablation",
        "mlm_and_duality",
        "proteins_reliability_and_stitch",
        "oos_phi_generalization",
        "smollm2_beta_prediction",
    }
    assert len(summary["phases"]["mask_ablation"]["rows"]) == 25
    assert len(summary["phases"]["mlm_and_duality"]["mlm_trap"]) == 2
    assert len(summary["phases"]["mlm_and_duality"]["proteins_duality_factorial"]) == 10
    p4 = summary["phases"]["proteins_reliability_and_stitch"]
    assert len(p4["proteins_reliability_rows"]) == 7
    assert "cooled_beta8" in p4["feynman_proteins_beta8_stitch"]
    assert set(p4["shuffled_p2_knockouts"].keys()) == {"english_1000M", "feynman_v2"}
    p5 = summary["phases"]["oos_phi_generalization"]
    assert p5["n_models"] == 3
    p6 = summary["phases"]["smollm2_beta_prediction"]
    assert p6["n_cells"] == 7
