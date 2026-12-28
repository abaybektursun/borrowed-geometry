"""Gate-2 CPU unit tests for Exp 17H (Causal Positional Symmetry Genesis Twin Study)."""
from __future__ import annotations

import json
from pathlib import Path

import torch

from studies.borrowed_geometry.experiments.exp17h_positional_symmetry_genesis import (
    PE_VARIANTS,
    FrozenPESlice,
    PositionalSymmetryLM,
    main,
)
from studies.borrowed_geometry.lib.exp9_compiler import CompilerConfig
from studies.borrowed_geometry.lib.exp17a_physics import compute_phi_platonic_and_beta_eff


def test_twin_study_bit_identical_step0_weights_across_all_4_pe_variants():
    cfg = CompilerConfig(
        n_layers=4, hidden_size=32, n_heads=4, head_dim=8, ffn_size=64,
        vocab_size=64, max_seq_len=32, rope_theta=10000.0, tie_word_embeddings=True,
    )
    models = {v: PositionalSymmetryLM(cfg, pe_variant=v, init_seed=42) for v in PE_VARIANTS}
    ref = models["rope"]
    for v in PE_VARIANTS:
        m = models[v]
        assert torch.equal(m.embed_tokens.weight, ref.embed_tokens.weight)
        for l_m, l_r in zip(m.layers, ref.layers):
            for attr in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
                assert torch.equal(getattr(l_m, attr).weight, getattr(l_r, attr).weight), f"Mismatch {v}.{attr}"


def test_strict_causality_pe_interventions_and_subslice_no_double_pe():
    cfg = CompilerConfig(
        n_layers=4, hidden_size=32, n_heads=4, head_dim=8, ffn_size=64,
        vocab_size=64, max_seq_len=32, rope_theta=10000.0, tie_word_embeddings=True,
    )
    torch.manual_seed(0)
    x1 = torch.randn(2, 12, 32)
    x2 = x1.clone()
    x2[:, 7:, :] += 5.0  # future perturbation only

    for v in PE_VARIANTS:
        lm = PositionalSymmetryLM(cfg, pe_variant=v, init_seed=7).eval()
        phi = compute_phi_platonic_and_beta_eff(
            lm, l_ref=32, embed_positions=(lm.pos_emb.weight if lm.pos_emb is not None else None)
        )
        assert phi["phi_kcomp"] >= 0.0 and phi["phi_platonic"] >= 0.0

        sl = FrozenPESlice.from_lm(lm)
        y1 = sl(x1)
        y2 = sl(x2)
        assert torch.allclose(y1[:, :7, :], y2[:, :7, :], atol=1e-5), f"{v} leaked future!"
        assert not torch.allclose(y1[:, 7:, :], y2[:, 7:, :], atol=1e-4)

        low = sl.sub_slice(0, 1)
        high = sl.sub_slice(2, 3)
        assert high.add_pe_at_entry is False
        assert torch.allclose(y1, high(low(x1)), atol=1e-5), f"{v} sub_slice mismatch!"

        if v == "alibi":
            sl_z = FrozenPESlice.from_lm(lm, eval_pe_mode="zero_alibi")
            assert not torch.allclose(y1, sl_z(x1), atol=1e-5), "ALiBi vs zero_alibi identical!"
        if v == "abs_learned":
            sl_no = FrozenPESlice.from_lm(lm, eval_pe_mode="no_pe")
            sl_sh = FrozenPESlice.from_lm(lm, eval_pe_mode="shuffled_pe")
            assert not torch.allclose(y1, sl_no(x1), atol=1e-5)
            assert not torch.allclose(y1, sl_sh(x1), atol=1e-5)


def test_exp17h_dry_end_to_end_with_cross_pe_procrustes(tmp_path: Path):
    out_dir = tmp_path / "exp17h_dry"
    ckpt_dir = tmp_path / "exp17h_ckpts"
    rc = main([
        "--out-dir", str(out_dir),
        "--ckpt-dir", str(ckpt_dir),
        "--data-dir", str(tmp_path / "data"),
        "--seeds", "42",
        "--dry", "--device", "cpu",
    ])
    assert rc == 0
    summary = json.loads((out_dir / "summary.json").read_text())
    assert len(summary["runs"]) == 4
    assert len(summary["cross_pe_matrices"]) == 1
    pairs = summary["cross_pe_matrices"][0]["pairs"]
    assert len(pairs) == 6  # C(4, 2) = 6 cross-PE pairs
    for k in ("rope__vs__alibi", "rope__vs__nope", "alibi__vs__nope", "rope__vs__abs_learned"):
        assert k in pairs
    # Check interventions saved on alibi & abs_learned
    by_v = {r["pe_variant"]: r["checkpoints"][-1] for r in summary["runs"]}
    assert "zero_alibi_ctrl" in by_v["alibi"]["interventions"]
    assert set(by_v["abs_learned"]["interventions"].keys()) >= {"no_pe", "shuffled_pe", "keep_L0_1_mlp", "intact_all_mlp"}
