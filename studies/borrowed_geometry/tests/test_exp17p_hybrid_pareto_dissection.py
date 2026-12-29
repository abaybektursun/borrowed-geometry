"""Gate-2 CPU unit tests for Phase XII — Exp 17P (Hybrid SSM+Attention Pareto Dissection).

Verifies:
  1. Exact numerical parity (< 2e-5 max_abs_diff!) between FrozenHybridSlice(mode='hybrid_intact')
     and stock HuggingFace model.model(inputs_embeds=x) across ALL 4 Hybrid classes:
     FalconH1, Zamba2, Bamba, GraniteMoeHybrid.
  2. Strict future-token causality leak (< 1e-6) across ALL 4 Hybrid classes and ALL 6 modes
     (including calibrated LTI S4 no_selectivity!).
  3. Non-trivial divergence between surgical interventions (hybrid_0mlp vs mamba_only_0mlp
     vs attn_only_0mlp vs hybrid_no_sel_0mlp vs hybrid_intact).
  4. End-to-end --dry CLI execution including robotics and JSON/NPZ outputs.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from studies.borrowed_geometry.experiments.exp17p_hybrid_pareto_dissection import (
    FrozenHybridSlice,
    VALID_MODES,
    build_synthetic_hybrid_model,
    main as exp17p_main,
)


@pytest.mark.parametrize("family", ["falcon_h1", "zamba2", "bamba", "granitemoehybrid"])
def test_exact_parity_vs_stock_hf_hybrid(family: str) -> None:
    """Our fast 1-chunk SSD FrozenHybridSlice(hybrid_intact) must match stock HF layers to <2e-5."""
    model = build_synthetic_hybrid_model(family, seed=17810)
    base = model.model
    n_layers = len(base.layers)

    torch.manual_seed(17811)
    x = torch.randn(2, 14, 32, dtype=torch.float32)

    # Stock HF model forward (subtracting embedding_multiplier if any so inputs match layer-0 input)
    with torch.no_grad():
        emb_mult = float(getattr(base, "embedding_multiplier", 1.0))
        x_in = x / emb_mult if emb_mult != 1.0 else x
        stock_out = base(inputs_embeds=x_in, use_cache=False).last_hidden_state

        # Apply final norm to our full-depth slice so outputs compare apples-to-apples!
        sl = FrozenHybridSlice(
            model, family=family, start=0, end=n_layers - 1,
            mode="hybrid_intact", compute_dtype=torch.float32, device=torch.device("cpu"),
        )
        slice_h = sl(x)
        final_norm = getattr(base, "final_layernorm", getattr(base, "norm", None))
        if final_norm is not None:
            slice_out = final_norm(slice_h)
        else:
            slice_out = slice_h

    max_diff = float((stock_out - slice_out).abs().max().item())
    assert max_diff < 2e-5, f"{family}: max_abs_diff={max_diff:.3e} >= 2e-5!"


@pytest.mark.parametrize("family", ["falcon_h1", "zamba2", "bamba", "granitemoehybrid"])
def test_strict_causality_all_modes(family: str) -> None:
    """Perturbing future tokens t >= T//2 must have ZERO (<1e-6) effect on outputs t < T//2 in ALL modes."""
    model = build_synthetic_hybrid_model(family, seed=17820)
    # Scale tiny HF 0.02 random init to realistic O(0.2) pretrained mixer magnitudes so selectivity is O(1)
    for name, p in model.named_parameters():
        if any(k in name for k in ("in_proj", "conv1d", "out_proj")):
            p.data.mul_(10.0)
    n_layers = len(model.model.layers)
    sl = FrozenHybridSlice(
        model, family=family, start=0, end=n_layers - 1,
        mode="hybrid_0mlp", compute_dtype=torch.float32, device=torch.device("cpu"),
    )

    torch.manual_seed(17821)
    x1 = torch.randn(2, 16, 32, dtype=torch.float32)
    x2 = x1.clone()
    x2[:, 8:, :] += 5.0 * torch.randn_like(x2[:, 8:, :])

    outs_by_mode: dict[str, torch.Tensor] = {}
    for mode in VALID_MODES:
        sl.set_mode(mode)
        with torch.no_grad():
            y1 = sl(x1)
            y2 = sl(x2)
        leak = float((y1[:, :8, :] - y2[:, :8, :]).abs().max().item())
        assert leak < 1e-6, f"{family}/{mode}: future causality leak={leak:.3e}!"
        assert torch.isfinite(y1).all(), f"{family}/{mode}: non-finite output!"
        outs_by_mode[mode] = y1

    # Surgical interventions must genuinely alter outputs
    assert float((outs_by_mode["hybrid_0mlp"] - outs_by_mode["hybrid_intact"]).abs().max().item()) > 1e-4
    assert float((outs_by_mode["hybrid_0mlp"] - outs_by_mode["mamba_only_0mlp"]).abs().max().item()) > 1e-4
    assert float((outs_by_mode["hybrid_0mlp"] - outs_by_mode["hybrid_no_sel_0mlp"]).abs().max().item()) > 1e-4
    if family == "falcon_h1":
        assert float((outs_by_mode["hybrid_0mlp"] - outs_by_mode["attn_only_0mlp"]).abs().max().item()) > 1e-4
        assert float((outs_by_mode["mamba_only_0mlp"] - outs_by_mode["attn_only_0mlp"]).abs().max().item()) > 1e-4


def test_exp17p_dry_cli_end_to_end(tmp_path: Path) -> None:
    out_dir = tmp_path / "exp17p_dry"
    rc = exp17p_main([
        "--out-dir", str(out_dir),
        "--families", "falcon_h1_3b,zamba2_2.7b,granite4_h_1b,bamba_9b",
        "--device", "cpu",
        "--dtype", "float32",
        "--dry",
    ])
    assert rc == 0
    summary_p = out_dir / "summary.json"
    assert summary_p.is_file()
    summary = json.loads(summary_p.read_text(encoding="utf-8"))
    assert summary["experiment"] == "exp17p_hybrid_pareto_dissection"
    assert summary["n_conditions"] == 16
    assert "falcon_h1_3b__hybrid_0mlp" in summary["models"]
    assert "falcon_h1_3b__attn_only_0mlp" in summary["models"]
    assert "bamba_9b__hybrid_0mlp" in summary["models"]
    rec = summary["models"]["falcon_h1_3b__hybrid_0mlp"]
    assert rec["jacobian"]["causality_leak_max"] < 1e-5
    assert "quad2d" in rec["robotics"] and "arm2link" in rec["robotics"]
    assert (out_dir / "probe_arrays" / "falcon_h1_3b__hybrid_0mlp.npz").is_file()
