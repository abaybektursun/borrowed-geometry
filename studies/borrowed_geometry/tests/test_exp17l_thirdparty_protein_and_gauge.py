#!/usr/bin/env python3
"""Gate-2 CPU unit tests for Exp 17L:
  1. Bit-exact parity between ``ProGenAttnOnlyLayer`` and Salesforce ``modeling_progen.py`` mp_num=8 Q/V/K + RoPE math.
  2. Exact orthogonality & anisotropic recovery of Zero-Shear ``O(r) x D_+`` gauge vs Isotropic ``O(d) x R_+`` & Haar null.
  3. Full end-to-end ``--dry`` CLI run across Phases 1, 2, 3 + ``--resume``.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from studies.borrowed_geometry.experiments.exp17l_thirdparty_protein_and_gauge import (
    FrozenProGenAttnSlice,
    ProGenAttnOnlyLayer,
    _progen_apply_rotary,
    _progen_fixed_pos_emb,
    fit_spectral_whitened_orth_gauge,
    main,
    measure_progen_induction_profile,
)
from studies.borrowed_geometry.lib.exp17a_physics import (
    compute_phi_platonic_from_factors,
    extract_wilson_factors_streaming,
)
from studies.borrowed_geometry.lib.exp17c_gauge_teleport import fit_exact_procrustes_gauge


def test_progen_layer_matches_reference_mp8_qvk_rope() -> None:
    torch.manual_seed(1234)
    B, T, E, H, rot = 2, 12, 64, 8, 4
    hd = E // H
    ln_w = torch.randn(E)
    ln_b = torch.randn(E)
    qkv_w = torch.randn(3 * E, E) * 0.1
    out_w = torch.randn(E, E) * 0.1
    x = torch.randn(B, T, E)

    layer = ProGenAttnOnlyLayer(
        layer_idx=0, embed_dim=E, n_head=H, rotary_dim=rot,
        ln_weight=ln_w, ln_bias=ln_b, qkv_weight=qkv_w, out_weight=out_w,
        ln_eps=1e-5, beta=1.0, mp_num=8, compute_dtype=torch.float32,
    )
    sin, cos = _progen_fixed_pos_emb(T, rot, x.device)
    causal = torch.triu(torch.ones((T, T), dtype=torch.bool), diagonal=1)
    y_ours = layer(x, sin, cos, causal)

    # Direct reference following modeling_progen.py lines 165-210 verbatim
    h_ln = F.layer_norm(x, (E,), ln_w, ln_b, eps=1e-5)
    qkv = F.linear(h_ln, qkv_w)
    qkv_split = qkv.reshape(B, T, 8, 3 * E // 8)
    query, value, key = torch.split(qkv_split, E // 8, dim=-1)
    query = query.reshape(B, T, H, hd)
    key = key.reshape(B, T, H, hd)
    value = value.reshape(B, T, H, hd).permute(0, 2, 1, 3)

    k_rot = _progen_apply_rotary(key[:, :, :, :rot], sin, cos)
    q_rot = _progen_apply_rotary(query[:, :, :, :rot], sin, cos)
    key = torch.cat([k_rot, key[:, :, :, rot:]], dim=-1).permute(0, 2, 1, 3)
    query = torch.cat([q_rot, query[:, :, :, rot:]], dim=-1).permute(0, 2, 1, 3)

    scores = (query @ key.transpose(-1, -2)) / math.sqrt(hd)
    scores = scores.masked_fill(causal.view(1, 1, T, T), float("-inf"))
    aw = F.softmax(scores, dim=-1)
    ao = (aw @ value).permute(0, 2, 1, 3).contiguous().view(B, T, E)
    y_ref = x + F.linear(ao, out_w)

    max_diff = float((y_ours - y_ref).abs().max().item())
    assert max_diff < 1e-6, f"ProGen2 mp_num=8 parity mismatch: {max_diff}"

    # Verify CanonicalAttnWeights -> Phi_Platonic & induction profile run cleanly
    sl = FrozenProGenAttnSlice([layer, layer], embed_dim=E, n_head=H, rotary_dim=rot, compute_dtype=torch.float32)
    factors, _ = extract_wilson_factors_streaming(sl.to_canonical_attn_weights(l_ref=32), l_ref=32, seq_len=32)
    phi = compute_phi_platonic_from_factors(factors)
    assert math.isfinite(phi["phi_platonic"]) and 0.0 <= phi["phi_platonic"] <= 1.0
    prof = measure_progen_induction_profile(sl, device=torch.device("cpu"), batch_size=4, half_len=8)
    assert len(prof["ind_by_layer"]) == 2


def test_spectral_whitened_orth_gauge_exact_recovery_and_null_separation() -> None:
    torch.manual_seed(4321)
    N, d_x, d_y, r_true = 400, 48, 64, 16
    # Generate latent unit-normal modes Z in R^{N x r_true}
    Z = torch.randn(N, r_true, dtype=torch.float64)
    # Random orthonormal bases Vx, Vy and STRICTLY ORTHOGONAL Q_true in O(r_true)
    Vx, _ = torch.linalg.qr(torch.randn(d_x, r_true, dtype=torch.float64))
    Vy, _ = torch.linalg.qr(torch.randn(d_y, r_true, dtype=torch.float64))
    Q_true, _ = torch.linalg.qr(torch.randn(r_true, r_true, dtype=torch.float64))

    # Strongly anisotropic spectra (mimicking Feynman v2 flat vs LLM steep residual/induction modes!)
    sx = torch.ones(r_true, dtype=torch.float64)
    sy = torch.logspace(0.0, -1.5, r_true, dtype=torch.float64)  # 31.6x spectral tilt!

    X = (Z * sx[None, :]) @ Vx.T + 0.15
    Y = ((Z @ Q_true) * sy[None, :]) @ Vy.T - 0.25

    iso = fit_exact_procrustes_gauge(X.float(), Y.float(), scale_mode="ols")
    sw = fit_spectral_whitened_orth_gauge(X.float(), Y.float(), rank_cap=32, var_thresh=0.999, reg_rel=1e-4, n_rand_draws=3)

    assert sw["orth_err"] < 1e-11, f"Q* not orthogonal: {sw['orth_err']}"
    assert sw["fit_r2"] > 0.999, f"Expected exact zero-shear O(r)xD_+ recovery, got {sw['fit_r2']}"
    assert sw["fit_r2"] > iso["fit_r2"] + 0.25, f"Expected strong gain over isotropic Procrustes ({iso['fit_r2']} vs {sw['fit_r2']})"
    rand_mean_r2 = sum(d["fit_r2"] for d in sw["rand_draws"]) / len(sw["rand_draws"])
    assert rand_mean_r2 < 0.25, f"Matched-spectrum Haar null should fail, got {rand_mean_r2}"


def test_exp17l_dry_cli_all_phases_and_resume(tmp_path: Path) -> None:
    out_dir = tmp_path / "exp17l_dry"
    rc = main(["--out-dir", str(out_dir), "--dry", "--phases", "1,2,3"])
    assert rc == 0
    s = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert "progen2_small" in s["phase1"]["models"]
    assert "protgpt2_738m" in s["phase1"]["models"]
    assert "progen2_small__vs__feynman_v2" in s["phase2"]["pairs"]
    assert "qwen25_7b_to_progen2_small" in s["phase3"]["pairs"]
    assert "feynman_v2_to_qwen25_7b" in s["phase3"]["pairs"]
    # Verify resume skips cleanly
    rc2 = main(["--out-dir", str(out_dir), "--dry", "--phases", "1,2,3", "--resume"])
    assert rc2 == 0
