"""Gate-2 CPU unit tests for Phase XIII — Exp 17Q (From-Scratch Duality Law & Hybrid Genesis)."""
from __future__ import annotations

import json
from pathlib import Path

import torch

from studies.borrowed_geometry.experiments.exp17n_non_transformer_genesis import NonTFConfig
from studies.borrowed_geometry.experiments.exp17q_scratch_duality_genesis import (
    FrozenHybridGenesisSlice,
    ScratchHybridM2RoPELM,
    main as exp17q_main,
)
from studies.borrowed_geometry.lib.exp9_compiler import CompilerConfig


def test_scratch_hybrid_causality_and_surgical_modes() -> None:
    tf_cfg = CompilerConfig(
        n_layers=4, hidden_size=32, n_heads=4, head_dim=8, ffn_size=64,
        vocab_size=64, max_seq_len=32, rope_theta=10000.0, tie_word_embeddings=True,
    )
    ntf_cfg = NonTFConfig(
        vocab_size=64, max_seq_len=32, n_layers=4, hidden_size=32,
        expand=2, n_heads=4, n_groups=2, d_state=8, d_conv=4, chunk_size=16,
    )
    lm = ScratchHybridM2RoPELM(ntf_cfg, tf_cfg, attn_layers=(1, 3), seed=17881)
    # Scale projections so random-init selectivity differences are O(1)
    with torch.no_grad():
        for name, p in lm.named_parameters():
            if any(k in name for k in ("in_proj", "conv1d", "out_proj", "q_proj", "k_proj", "v_proj", "o_proj", "down_proj")):
                p.mul_(8.0)

    sl = FrozenHybridGenesisSlice(lm, mode="hybrid_0mlp", compute_dtype=torch.float32)
    torch.manual_seed(17882)
    x1 = torch.randn(2, 16, 32)
    x2 = x1.clone()
    x2[:, 8:, :] += 4.0 * torch.randn_like(x2[:, 8:, :])

    outs: dict[str, torch.Tensor] = {}
    for mode in ("hybrid_0mlp", "mamba_only_0mlp", "hybrid_no_sel_0mlp", "hybrid_intact"):
        sl.set_mode(mode)
        with torch.no_grad():
            y1 = sl(x1)
            y2 = sl(x2)
        leak = float((y1[:, :8, :] - y2[:, :8, :]).abs().max().item())
        assert leak < 1e-6, f"Hybrid {mode} leaked {leak:.3e} from future tokens!"
        assert torch.isfinite(y1).all()
        outs[mode] = y1

    assert float((outs["hybrid_0mlp"] - outs["mamba_only_0mlp"]).abs().max().item()) > 1e-3
    assert float((outs["hybrid_0mlp"] - outs["hybrid_no_sel_0mlp"]).abs().max().item()) > 1e-3
    assert float((outs["hybrid_0mlp"] - outs["hybrid_intact"]).abs().max().item()) > 1e-3


def test_exp17q_param_count_matching_12L() -> None:
    """Verify full-scale 12L d=512 hybrid twin matches Exp 17H & 17N ~24M param budget."""
    tf_cfg = CompilerConfig(
        n_layers=12, hidden_size=512, n_heads=8, head_dim=64, ffn_size=1365,
        vocab_size=4096, max_seq_len=512, rope_theta=10000.0, tie_word_embeddings=True,
    )
    ntf_cfg = NonTFConfig(
        vocab_size=4096, max_seq_len=512, n_layers=12, hidden_size=512,
        expand=2, n_heads=16, n_groups=4, d_state=64, d_conv=4, chunk_size=64,
    )
    lm = ScratchHybridM2RoPELM(ntf_cfg, tf_cfg, attn_layers=(3, 9), seed=42)
    n_p = sum(p.numel() for p in lm.parameters())
    assert 22_000_000 <= n_p <= 28_000_000, f"Unexpected hybrid param count {n_p}"


def test_exp17q_dry_cli_end_to_end(tmp_path: Path) -> None:
    out_dir = tmp_path / "exp17q_dry"
    rc = exp17q_main([
        "--out-dir", str(out_dir),
        "--data-dir", str(tmp_path / "data"),
        "--ckpt-dir", str(tmp_path / "ckpts"),
        "--seeds", "42",
        "--device", "cpu",
        "--dtype", "float32",
        "--dry",
    ])
    assert rc == 0
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["experiment"] == "exp17q_scratch_duality_genesis"
    # 5 twins -> rope, rope_rs_null, alibi, mamba2_selective, rwkv4_linear_rec, + 4 hybrid modes = 9 conditions!
    assert summary["n_conditions"] == 9
    for expected in (
        "rope_0mlp_s42",
        "rope_rs_null_s42",
        "alibi_0mlp_s42",
        "mamba2_selective_intact_s42",
        "rwkv4_linear_rec_0mlp_s42",
        "hybrid_m2_rope__hybrid_0mlp_s42",
        "hybrid_m2_rope__mamba_only_0mlp_s42",
        "hybrid_m2_rope__hybrid_no_sel_0mlp_s42",
        "hybrid_m2_rope__hybrid_intact_s42",
    ):
        assert expected in summary["models"], f"Missing {expected}"
        assert summary["models"][expected]["jacobian"]["causality_leak_max"] < 1e-5
