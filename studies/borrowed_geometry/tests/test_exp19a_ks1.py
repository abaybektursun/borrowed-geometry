"""Gate-2 CPU unit tests for lib/mirrorflip.py and Exp 19A (KS-1A + KS-1B)."""
from __future__ import annotations

import copy
import math
import subprocess
import sys
from pathlib import Path

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from studies.borrowed_geometry.experiments.exp19a_ks1_anticopy_and_7b_census import (
    build_disjoint_ks1a_controls,
    compute_ov_spectral_purity_neg,
)
from studies.borrowed_geometry.lib.mirrorflip import (
    MirrorFlipAdapter,
    MirrorFlipConfig,
    _expand_rope_commuting_diag,
)


def test_mirrorflip_rope_commutation_and_merge_parity() -> None:
    torch.manual_seed(1901)
    cfg = LlamaConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
    )
    m_hook = LlamaForCausalLM(cfg).eval()
    m_merged = copy.deepcopy(m_hook).eval()

    # Record original k_proj / v_proj bytes to verify 0 bytes modified
    kv_orig = [
        (lyr.self_attn.k_proj.weight.detach().clone(), lyr.self_attn.v_proj.weight.detach().clone())
        for lyr in m_merged.model.layers
    ]

    mf_cfg = MirrorFlipConfig(
        target_heads={0: [1, 3], 1: [0, 2]},
        adapt_wo=True,
        adapt_wq=True,
        mode="diagonal",
        non_negative=False,
        rope_layout="neox",
    )
    ad_hook = MirrorFlipAdapter(m_hook.model.layers, mf_cfg, m_hook.config)
    ad_merged = MirrorFlipAdapter(m_merged.model.layers, mf_cfg, m_merged.config)

    # Set genuine negative & positive scales (testing full sign inversion!)
    with torch.no_grad():
        for k in ad_hook.wo_scales:
            val = torch.randn_like(ad_hook.wo_scales[k]) * 1.5
            ad_hook.wo_scales[k].copy_(val)
            ad_merged.wo_scales[k].copy_(val)
        for k in ad_hook.wq_scales:
            val = torch.randn_like(ad_hook.wq_scales[k]) * 1.5
            ad_hook.wq_scales[k].copy_(val)
            ad_merged.wq_scales[k].copy_(val)

    # Check exact RoPE commutation: ||S_Q R_theta - R_theta S_Q|| == 0
    hd = 8
    s_pairs = torch.tensor([-1.3, 0.7, -0.5, 2.1], dtype=torch.float64)
    s_full = _expand_rope_commuting_diag(s_pairs, hd, "neox")
    S_mat = torch.diag(s_full)
    thetas = torch.tensor([0.1, 0.37, 1.2, 2.5], dtype=torch.float64)
    R = torch.zeros((hd, hd), dtype=torch.float64)
    for i in range(hd // 2):
        c, s = math.cos(thetas[i]), math.sin(thetas[i])
        R[i, i] = c
        R[i, i + hd // 2] = -s
        R[i + hd // 2, i] = s
        R[i + hd // 2, i + hd // 2] = c
    comm_err = float(torch.linalg.norm(S_mat @ R - R @ S_mat).item())
    assert comm_err < 1e-12, f"RoPE commutation violated: {comm_err}"

    ad_hook.attach()
    ad_merged.merge_and_unload()

    # Check 0 bytes modified on k_proj and v_proj
    for li, (k0, v0) in enumerate(kv_orig):
        assert torch.equal(m_merged.model.layers[li].self_attn.k_proj.weight, k0)
        assert torch.equal(m_merged.model.layers[li].self_attn.v_proj.weight, v0)

    # Check exact forward parity between hooked adapter and statically merged weights
    ids = torch.randint(0, 64, (2, 10))
    with torch.no_grad():
        y_hook = m_hook(input_ids=ids).logits
        y_merged = m_merged(input_ids=ids).logits
    diff = float((y_hook - y_merged).abs().max().item())
    assert diff < 1e-5, f"Merge parity failed: max_diff={diff}"

    # Check non_negative=True clamps negative raw params to 0.0 (exact IA^3 ablation)
    nn_cfg = MirrorFlipConfig(target_heads={0: [0]}, adapt_wo=True, adapt_wq=False, mode="scalar", non_negative=True)
    ad_nn = MirrorFlipAdapter(m_hook.model.layers, nn_cfg, m_hook.config)
    with torch.no_grad():
        ad_nn.wo_scales["L0"].fill_(-2.5)
    assert float(ad_nn._effective_scale(ad_nn.wo_scales["L0"]).item()) == 0.0


def test_ov_spectral_purity_exact_qr_vs_dense() -> None:
    torch.manual_seed(1902)
    Wo = torch.randn(48, 8, dtype=torch.float64)
    Wv = torch.randn(8, 48, dtype=torch.float64)
    res = compute_ov_spectral_purity_neg(Wo, Wv)
    M = Wo @ Wv
    S = 0.5 * (M + M.T)
    eigs = torch.linalg.eigvalsh(S)
    pi_neg_exact = float((-eigs.clamp(max=0.0)).sum().item() / eigs.abs().sum().item())
    assert abs(res["ov_neg_purity"] - pi_neg_exact) < 1e-12
    assert abs(res["tr_ov"] - float(torch.trace(M).item())) < 1e-12
    assert abs(res["fro_ov"] - float(torch.linalg.norm(M, ord="fro").item())) < 1e-12


def test_disjoint_ks1a_controls_and_layer_match() -> None:
    # Synthetic 64 surviving heads across 4 layers (spread anti_qk across layers realistically)
    stats = []
    for l in range(4):
        for h in range(16):
            stats.append({
                "layer": l,
                "head": h,
                "tr_qk_nr": -0.5 + 0.08 * h + 0.005 * l,
                "tr_ov_norm": -0.4 + 0.07 * ((h + 3 * l) % 16) + 0.004 * l,
                "ov_neg_purity": 0.7 if h < 4 else 0.3,
                "fro_ov": 1.0 + 0.1 * (h % 10),
                "anti_sum": 0.9 - 0.05 * h,
            })
    ctrl = build_disjoint_ks1a_controls(stats, k=8, m_draws=5, seed=42)
    anti_union = set(ctrl["anti_qk"]) | set(ctrl["anti_ov"])
    assert len(set(ctrl["pos_qk"]) & anti_union) == 0
    assert len(set(ctrl["pos_ov"]) & anti_union) == 0
    assert all(sf == 0 for sf in ctrl["layer_match_shortfalls"])
    for d in ctrl["norm_matched_draws"]:
        assert len(d) == 8 and len(set(d) & anti_union) == 0
    for d in ctrl["layer_matched_draws"]:
        assert len(d) == 8 and len(set(d) & anti_union) == 0
        from collections import Counter
        assert Counter(l for l, _ in d) == Counter(l for l, _ in ctrl["anti_qk"])


def test_exp19a_ks1_dry_run_end_to_end(tmp_path: Path) -> None:
    repo = Path(__file__).resolve().parents[3]
    cmd = [
        sys.executable,
        str(repo / "studies/borrowed_geometry/experiments/exp19a_ks1_anticopy_and_7b_census.py"),
        "--out-dir", str(tmp_path / "ks1_dry"),
        "--parts", "a,b",
        "--device", "cpu",
        "--dry",
    ]
    proc = subprocess.run(cmd, cwd=str(repo), capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"
    assert (tmp_path / "ks1_dry" / "ks1a_pythia_hardened.json").exists()
    assert (tmp_path / "ks1_dry" / "ks1b_intact_7b_census.json").exists()
    assert (tmp_path / "ks1_dry" / "summary.json").exists()
