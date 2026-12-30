"""Unit tests for Exp 20A — Track A Binary Adversarial Tribunal (KS-4A-Clean + KS-4E)."""
from __future__ import annotations

from pathlib import Path
import torch

from studies.borrowed_geometry.experiments.exp20a_track_a_tribunal import (
    _truncate_map_to_kappa,
    build_shift_random_rope_control,
    main as exp20a_main,
)


def test_exp20a_bounded_kappa_strict():
    # Construct ill-conditioned matrix with kappa = 1e5
    U, _ = torch.linalg.qr(torch.randn(16, 16, dtype=torch.float64))
    V, _ = torch.linalg.qr(torch.randn(16, 16, dtype=torch.float64))
    sv = torch.tensor([10.0, 5.0, 2.0, 1.0, 0.5, 1e-4] + [1e-5] * 10, dtype=torch.float64)
    S = (U * sv.unsqueeze(0)) @ V.T
    mu_s = torch.randn(16)
    mu_d = torch.randn(16)
    S_b, b_b, k_eff, r_kept = _truncate_map_to_kappa(S.float(), mu_s, mu_d, kappa_max=10.0)
    assert k_eff <= 10.0 + 1e-6
    assert r_kept == 4  # 10.0, 5.0, 2.0, 1.0 >= 1.0; 0.5 < 1.0 dropped
    assert S_b.shape == (16, 16) and b_b.shape == (16,)


def test_exp20a_shift_random_control_sharpness():
    from studies.borrowed_geometry.lib.backbones import _build_rope_from_positions

    ctrl = build_shift_random_rope_control(
        d_model=768, n_layers=12, n_heads=12, head_dim=64, split_layer=6,
        rope_theta=10000.0, w_std=0.02, seed=7701, compute_dtype=torch.bfloat16,
    )
    x = torch.randn(2, 64, 768, dtype=torch.bfloat16)
    pos = torch.arange(64).unsqueeze(0).expand(2, -1)
    cos, sin = _build_rope_from_positions(pos, 64, 10000.0)
    _, attn_w = ctrl.layers[0](x, cos, sin, is_causal=True, return_attn_weights=True)
    t_idx = torch.arange(1, 64)
    assert float(attn_w[:, 0, t_idx, t_idx - 1].mean().item()) > 0.99
    assert float(attn_w[:, 1, t_idx, t_idx - 1].mean().item()) > 0.99
    y = ctrl(x.float())
    assert y.shape == (2, 64, 768) and torch.isfinite(y).all()


def test_exp20a_shift_random_control_and_cli_dry(tmp_path: Path):
    ctrl = build_shift_random_rope_control(d_model=64, n_layers=4, n_heads=4, head_dim=16, split_layer=2, seed=7701, compute_dtype=torch.float32)
    x = torch.randn(2, 8, 64)
    y = ctrl(x)
    assert y.shape == (2, 8, 64) and torch.isfinite(y).all()

    rc = exp20a_main(["--out-dir", str(tmp_path / "dry20a"), "--parts", "ks4a_clean,ks4e_shift_ctrl", "--device", "cpu", "--dtype", "float32", "--dry"])
    assert rc == 0
    assert (tmp_path / "dry20a" / "part1_ks4a_clean.json").exists()
    assert (tmp_path / "dry20a" / "part2_ks4e_shift_ctrl.json").exists()
    assert (tmp_path / "dry20a" / "summary.json").exists()
