"""Pure-CPU synthetic unit tests for Phase 3 post-training physics (Laws 4 & 5)."""
from __future__ import annotations

import copy
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from studies.clean_neuron_evolution.lib.mlp_adapter import (
    MLPAdapter,
    make_random_rotation_basis,
)
from studies.clean_neuron_evolution.v5_physics.run_p3_posttraining_physics import (
    LINEAGE_SPECS,
    DynamicZoneDeltaContext,
    QuantileAblationContext,
    analyze_delta_w_spectrum,
    apply_mlp_delta_inplace,
    build_dare_delta,
    build_matched_frobenius_topk_neuron_delta,
    build_top_r_svd_delta,
    compute_angular_radial_velocity,
    compute_etok_stratification,
    compute_fisher_valley_metrics,
    compute_mlp_deltas_fp32,
    compute_neuron_f1_and_quantiles,
    compute_top1pct_jaccard,
    extract_gsm8k_answer,
    extract_mlp_weights_cpu,
    is_gsm8k_correct,
)


# ---------------------------------------------------------------------------
# Synthetic mini OLMo-3 SwiGLU model for CPU hook & transplant tests
# ---------------------------------------------------------------------------

class _TinyRMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


class _TinySwiGLUMLP(nn.Module):
    def __init__(self, d_model: int, d_mlp: int):
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_mlp, bias=False)
        self.up_proj = nn.Linear(d_model, d_mlp, bias=False)
        self.down_proj = nn.Linear(d_mlp, d_model, bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class _TinyOLMo3Layer(nn.Module):
    def __init__(self, d_model: int, d_mlp: int):
        super().__init__()
        self.mlp = _TinySwiGLUMLP(d_model, d_mlp)
        self.post_feedforward_layernorm = _TinyRMSNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.post_feedforward_layernorm(self.mlp(x))


class _TinyOLMo3Model(nn.Module):
    def __init__(self, vocab: int = 64, d_model: int = 24, d_mlp: int = 48, n_layers: int = 2):
        super().__init__()
        self.config = SimpleNamespace(model_type="olmo3")
        self.embed = nn.Embedding(vocab, d_model)
        self.model = SimpleNamespace(layers=nn.ModuleList([_TinyOLMo3Layer(d_model, d_mlp) for _ in range(n_layers)]))
        self.layers = self.model.layers  # keep registered as submodules
        self.lm_head = nn.Linear(d_model, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor):
        h = self.embed(input_ids)
        for layer in self.layers:
            h = layer(h)
        return SimpleNamespace(logits=self.lm_head(h))


# ---------------------------------------------------------------------------
# 1. Law 5: Pi_loc & Spearman(Base F1, ||Delta w_j||^2)
# ---------------------------------------------------------------------------

def test_fisher_valley_pi_loc_regimes():
    rng = np.random.default_rng(0)
    n = 1000
    base_f1 = np.linspace(1.0, 20.0, n)

    # Fisher-valley (inverse-Fisher): high-F1 skeleton pinned, low-F1 bulk plastic
    dw2_valley = 1.0 / (base_f1 ** 1.5)
    m_val = compute_fisher_valley_metrics(base_f1, dw2_valley, top_frac=0.08)
    expected_pi = float(np.mean(dw2_valley[-80:]) / np.mean(dw2_valley[:-80]))
    assert abs(m_val["pi_loc"] - expected_pi) < 1e-9
    assert m_val["pi_loc"] < 0.2
    assert m_val["spearman_f1_dw2"] < -0.99
    assert m_val["n_top"] == 80

    # Peak-localized: top-8% F1 absorbs 10x larger squared updates
    dw2_peak = np.ones(n)
    dw2_peak[base_f1 >= np.quantile(base_f1, 0.92)] = 10.0
    m_peak = compute_fisher_valley_metrics(base_f1, dw2_peak, top_frac=0.08)
    assert abs(m_peak["pi_loc"] - 10.0) < 1e-6
    assert m_peak["spearman_f1_dw2"] > 0.3

    # Uniform control: Pi_loc == 1.0
    dw2_unif = np.full(n, 3.5)
    m_unif = compute_fisher_valley_metrics(base_f1, dw2_unif, top_frac=0.08)
    assert abs(m_unif["pi_loc"] - 1.0) < 1e-9


# ---------------------------------------------------------------------------
# 2. Law 4: R_ang/rad = ||Delta w_hat|| / |Delta ln ||w|||
# ---------------------------------------------------------------------------

def test_angular_radial_velocity_exact_geometry():
    torch.manual_seed(1)
    d_mlp, d_in = 64, 32
    w_a = torch.randn(d_mlp, d_in, dtype=torch.float32)

    # Pure radial scaling by s = 1.5 -> d_ang = 0, d_rad = ln(1.5), R_ang/rad = 0
    s = 1.5
    vel_rad = compute_angular_radial_velocity(w_a, s * w_a)
    assert vel_rad["mean_d_ang"] < 1e-6
    assert abs(vel_rad["mean_d_rad"] - math.log(s)) < 1e-5
    assert vel_rad["r_ang_rad_ratio_of_medians"] < 1e-5

    # Pure rotation by angle theta in 2D plane -> d_rad = 0, d_ang = 2*sin(theta/2)
    theta = 0.25
    rot = torch.eye(d_in, dtype=torch.float32)
    rot[0, 0] = math.cos(theta)
    rot[0, 1] = -math.sin(theta)
    rot[1, 0] = math.sin(theta)
    rot[1, 1] = math.cos(theta)
    # Place all mass in first 2 dims so every neuron rotates by exact theta
    w_plane = torch.zeros(d_mlp, d_in, dtype=torch.float32)
    w_plane[:, :2] = torch.randn(d_mlp, 2)
    w_rot = w_plane @ rot.t()
    vel_ang = compute_angular_radial_velocity(w_plane, w_rot)
    expected_chord = 2.0 * math.sin(theta / 2.0)
    assert abs(vel_ang["mean_d_ang"] - expected_chord) < 1e-5
    assert vel_ang["mean_d_rad"] < 1e-6
    assert vel_ang["r_ang_rad_ratio_of_medians"] > 1e5

    # Mixed rotation + radial scale s=1.2 -> exact ratio 2*sin(theta/2) / ln(1.2)
    s_mix = 1.2
    vel_mix = compute_angular_radial_velocity(w_plane, s_mix * w_rot)
    expected_ratio = expected_chord / math.log(s_mix)
    assert abs(vel_mix["r_ang_rad_ratio_of_medians"] - expected_ratio) < 1e-4


# ---------------------------------------------------------------------------
# 3. Dynamic Zone-1 / Zone-2 Masked Delta W Hook
# ---------------------------------------------------------------------------

def test_dynamic_zone_delta_hook_exact_identities():
    torch.manual_seed(7)
    model_base = _TinyOLMo3Model(vocab=32, d_model=16, d_mlp=32, n_layers=2)
    model_rl = copy.deepcopy(model_base)
    with torch.no_grad():
        for l in range(2):
            model_rl.layers[l].mlp.gate_proj.weight.add_(0.05 * torch.randn_like(model_rl.layers[l].mlp.gate_proj.weight))
            model_rl.layers[l].mlp.up_proj.weight.add_(0.05 * torch.randn_like(model_rl.layers[l].mlp.up_proj.weight))
            model_rl.layers[l].mlp.down_proj.weight.add_(0.05 * torch.randn_like(model_rl.layers[l].mlp.down_proj.weight))

    ad_base = MLPAdapter.from_model(model_base)
    ad_rl = MLPAdapter.from_model(model_rl)
    w_base = extract_mlp_weights_cpu(ad_base, [0, 1], dtype=torch.float32)
    w_rl = extract_mlp_weights_cpu(ad_rl, [0, 1], dtype=torch.float32)
    deltas = compute_mlp_deltas_fp32(w_base, w_rl)

    x_ids = torch.randint(0, 32, (4, 12))
    with torch.inference_mode():
        logits_base = model_base(x_ids).logits
        logits_rl = model_rl(x_ids).logits

    # 3a. zone="full" must exactly match model_rl
    tau_zero = {0: torch.zeros(32), 1: torch.zeros(32)}
    with DynamicZoneDeltaContext(ad_base, deltas, tau_zero, zone="full"):
        with torch.inference_mode():
            logits_full = model_base(x_ids).logits
    assert float((logits_full - logits_rl).abs().max().item()) < 1e-4

    # 3b. tau = +inf => every |a_base| <= tau => Zone 1 is empty (matches base), Zone 2 is full (matches RL)
    tau_inf = {0: torch.full((32,), 1e9), 1: torch.full((32,), 1e9)}
    with DynamicZoneDeltaContext(ad_base, deltas, tau_inf, zone="zone1"):
        with torch.inference_mode():
            logits_z1_empty = model_base(x_ids).logits
    with DynamicZoneDeltaContext(ad_base, deltas, tau_inf, zone="zone2"):
        with torch.inference_mode():
            logits_z2_full = model_base(x_ids).logits
    assert float((logits_z1_empty - logits_base).abs().max().item()) < 1e-5
    assert float((logits_z2_full - logits_rl).abs().max().item()) < 1e-4

    # 3c. Pure Delta W_down on single layer: Zone1 + Zone2 additive decomposition is exact
    deltas_down_only = {
        0: {
            "gate_proj": torch.zeros_like(deltas[0]["gate_proj"]),
            "up_proj": torch.zeros_like(deltas[0]["up_proj"]),
            "down_proj": deltas[0]["down_proj"].clone(),
        }
    }
    io = ad_base.capture_mlp_io_fp32(x_ids, layers=[0])
    a0 = io[0]["a"].reshape(-1, 32)
    tau_med = {0: torch.median(a0.abs(), dim=0).values}

    # Capture MLP output directly on layer 0
    mlp0 = ad_base.layers[0].mlp
    h0 = io[0]["h_in"]
    with torch.inference_mode():
        y_base = mlp0(h0)
        with DynamicZoneDeltaContext(ad_base, deltas_down_only, tau_med, zone="zone1"):
            y_z1 = mlp0(h0)
        with DynamicZoneDeltaContext(ad_base, deltas_down_only, tau_med, zone="zone2"):
            y_z2 = mlp0(h0)
        with DynamicZoneDeltaContext(ad_base, deltas_down_only, tau_med, zone="full"):
            y_full = mlp0(h0)
        with DynamicZoneDeltaContext(ad_base, deltas_down_only, tau_med, zone="random_matched_z2", seed=99):
            y_rand = mlp0(h0)

    # Disjoint partition identity: (y_z1 - y_base) + (y_z2 - y_base) == (y_full - y_base)
    lhs = (y_z1 - y_base) + (y_z2 - y_base)
    rhs = y_full - y_base
    assert float((lhs - rhs).abs().max().item()) < 1e-5

    # Matched-Frobenius random mask control matches ||y_z2 - y_base||_F
    norm_z2 = float(torch.linalg.norm(y_z2 - y_base).item())
    norm_rand = float(torch.linalg.norm(y_rand - y_base).item())
    assert abs(norm_rand - norm_z2) / max(norm_z2, 1e-12) < 1e-5


# ---------------------------------------------------------------------------
# 4. Quantile Ablation Context (native & Haar-rotated, zero & mean)
# ---------------------------------------------------------------------------

def test_quantile_ablation_context_zero_mean_and_rotation():
    torch.manual_seed(11)
    model = _TinyOLMo3Model(vocab=32, d_model=16, d_mlp=32, n_layers=2)
    ad = MLPAdapter.from_model(model)
    x_ids = torch.randint(0, 32, (4, 10))
    with torch.inference_mode():
        logits_clean = model(x_ids).logits

    rot = {0: torch.from_numpy(make_random_rotation_basis(32, seed=123).astype(np.float32))}
    # tau = -1 means NO coordinate is ablated -> both native and Haar-rotated must match clean logits
    tau_neg = {0: torch.full((32,), -1.0)}
    mean_zero = {0: torch.zeros(32)}
    for basis in ("native", "rotated"):
        for mode in ("zero", "mean"):
            with QuantileAblationContext(ad, [0], q=0.922, basis=basis, mode=mode, tau_map=tau_neg, mean_map=mean_zero, rot_map=rot):
                with torch.inference_mode():
                    logits_out = model(x_ids).logits
            assert float((logits_out - logits_clean).abs().max().item()) < 1e-4

    # tau = +1e9 with zero ablation zeros entire MLP output -> logits differ from clean
    tau_big = {0: torch.full((32,), 1e9)}
    with QuantileAblationContext(ad, [0], q=0.922, basis="native", mode="zero", tau_map=tau_big):
        with torch.inference_mode():
            logits_zeroed = model(x_ids).logits
    assert float((logits_zeroed - logits_clean).abs().max().item()) > 1e-3


# ---------------------------------------------------------------------------
# 5. Spectral Delocalization, Top-r SVD vs Top-k Neurons vs DARE 0.1% (1/q)
# ---------------------------------------------------------------------------

def test_spectral_delocalization_svd_topk_and_dare():
    torch.manual_seed(21)
    d_mlp, d_model = 512, 128

    # Delocalized rank-4 matrix (Gaussian singular vectors -> excess kurtosis ~ 0 < 3, eff_rank ~ 4)
    u_raw = torch.randn(d_mlp, 4)
    v_raw = torch.randn(4, d_model)
    dw_deloc = u_raw @ v_raw
    spec_deloc = analyze_delta_w_spectrum(dw_deloc, neuron_axis=0, top_k_sv=4)
    assert 3.0 <= spec_deloc["eff_rank_pr"] <= 4.5
    assert spec_deloc["mean_excess_kurtosis"] < 1.0

    # Neuron-localized rank-1 matrix (single neuron spike -> excess kurtosis ~ d_mlp - 3 >> 3)
    dw_spike = torch.zeros(d_mlp, d_model)
    dw_spike[17, :] = torch.randn(d_model)
    spec_spike = analyze_delta_w_spectrum(dw_spike, neuron_axis=0, top_k_sv=1)
    assert abs(spec_spike["eff_rank_pr"] - 1.0) < 1e-4
    assert spec_spike["mean_excess_kurtosis"] > 100.0

    # Exact rank-4 SVD reconstruction
    dw_svd4 = build_top_r_svd_delta(dw_deloc, rank=4)
    assert float((dw_svd4 - dw_deloc).abs().max().item()) < 1e-4

    # Matched-Frobenius top-k neurons
    dg = torch.randn(d_mlp, d_model)
    du = torch.randn(d_mlp, d_model)
    dd = torch.randn(d_model, d_mlp)
    target_sq = 0.25 * float(dg.pow(2).sum() + du.pow(2).sum() + dd.pow(2).sum())
    tg, tu, td, k_sel = build_matched_frobenius_topk_neuron_delta(dg, du, dd, target_frob_sq=target_sq)
    got_sq = float(tg.pow(2).sum() + tu.pow(2).sum() + td.pow(2).sum())
    assert got_sq >= target_sq
    assert 1 <= k_sel < d_mlp
    # Exactly k_sel non-zero rows in tg
    nonzero_rows = int((tg.abs().sum(dim=1) > 0).sum().item())
    assert nonzero_rows == k_sel

    # DARE 0.1% (1/q) unbiasedness & sparsity check (using q=0.05 across 400 seeds for fast tight Monte Carlo)
    dw_small = torch.randn(32, 32)
    q = 0.05
    acc = torch.zeros_like(dw_small)
    n_trials = 400
    keep_fracs = []
    for s in range(n_trials):
        d = build_dare_delta(dw_small, keep_prob=q, seed=1000 + s)
        acc += d
        keep_fracs.append(float((d != 0).float().mean().item()))
    est = acc / n_trials
    rel_err = float(torch.linalg.norm(est - dw_small) / torch.linalg.norm(dw_small))
    assert rel_err < 0.25
    assert abs(float(np.mean(keep_fracs)) - q) < 0.005

    # Also verify exact q=0.001 runs cleanly on larger tensor
    d_01 = build_dare_delta(dg, keep_prob=0.001, seed=42)
    nonzero_frac = float((d_01 != 0).float().mean().item())
    assert 0.0002 < nonzero_frac < 0.003

    # Verify apply_mlp_delta_inplace restores W_base cleanly without drift
    model = _TinyOLMo3Model(vocab=16, d_model=12, d_mlp=24, n_layers=1)
    ad = MLPAdapter.from_model(model)
    wb = extract_mlp_weights_cpu(ad, [0], dtype=torch.float32)
    fake_delta = {0: {k: torch.ones_like(v) * 0.5 for k, v in wb[0].items()}}
    apply_mlp_delta_inplace(ad, wb, fake_delta)
    assert float((ad.layers[0].mlp.gate_proj.weight.detach() - (wb[0]["gate_proj"] + 0.5)).abs().max()) < 1e-6
    apply_mlp_delta_inplace(ad, wb, None)
    assert float((ad.layers[0].mlp.gate_proj.weight.detach() - wb[0]["gate_proj"]).abs().max()) < 1e-6


# ---------------------------------------------------------------------------
# 6. GSM8K Answer Parser
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "text,expected",
    [
        ("Step 1: 2+2=4. Therefore \\boxed{4}.", 4.0),
        ("We compute \\boxed{\\frac{3}{4}} as the ratio.", 0.75),
        ("Total cost is \\boxed{\\$1,234.50}!", 1234.5),
        ("Let's add 10 + 32 = 42.\n#### 42", 42.0),
        ("#### 1,024", 1024.0),
        ("After subtracting, the final answer is -18.", -18.0),
        ("First attempt \\boxed{10}, wait no, corrected \\boxed{42}", 42.0),
        ("So she has 15 apples left.", 15.0),
    ],
)
def test_gsm8k_answer_parser(text: str, expected: float):
    parsed = extract_gsm8k_answer(text)
    assert parsed is not None
    assert abs(parsed - expected) < 1e-6


def test_gsm8k_correctness_check():
    assert is_gsm8k_correct("Reasoning... \\boxed{1,250}", "Step 1... #### 1250")
    assert is_gsm8k_correct("Final answer: 0.5", "#### 1/2")
    assert not is_gsm8k_correct("Reasoning... \\boxed{1249}", "#### 1250")
    assert not is_gsm8k_correct("No numbers at all here.", "#### 42")


# ---------------------------------------------------------------------------
# 7. E_tok Stratification, F1/Quantiles, Jaccard, and Verified Lineage Specs
# ---------------------------------------------------------------------------

def test_etok_stratification_and_jaccard():
    torch.manual_seed(3)
    n_docs, seq_len, d_mlp = 20, 32, 8
    tok_ids = torch.randint(0, 50, (n_docs, seq_len))
    acts = torch.randn(n_docs, seq_len, d_mlp) * 0.1
    # Neuron 0: pure lexical trigger on token_id == 7
    acts[:, :, 0] += (tok_ids == 7).float() * 5.0
    # Neuron 1: pure contextual trigger (random independent of token_id)
    acts[:, :, 1] = torch.randn(n_docs, seq_len)

    etok = compute_etok_stratification(acts, tok_ids, top_frac=0.02)
    assert etok[0] > 0.85
    assert etok[1] < 0.70

    q_stats = compute_neuron_f1_and_quantiles(acts[:, 1:, :].reshape(-1, d_mlp))
    assert q_stats["f1_top1pct"][0] > q_stats["f1_bot92_2pct"][0]

    idx_a = np.array([[0, 10], [1, 11], [2, 12], [3, 13]])
    idx_b = np.array([[0, 20], [1, 21], [4, 22], [5, 23]])
    jacc = compute_top1pct_jaccard(idx_a, idx_b)
    assert abs(jacc[0] - (2.0 / 6.0)) < 1e-9
    assert abs(jacc[1] - 0.0) < 1e-9


def test_verified_lineage_specs_present():
    assert "olmo3-7b" in LINEAGE_SPECS
    assert "olmo2-7b" in LINEAGE_SPECS
    o3_stages = {s.name: (s.repo_id, s.revision) for s in LINEAGE_SPECS["olmo3-7b"]["stages"]}
    assert o3_stages["stage1"] == ("allenai/Olmo-3-1025-7B", "stage1-step1413814")
    assert o3_stages["stage2"] == ("allenai/Olmo-3-1025-7B", "stage2-step47684")
    assert o3_stages["rl_zero_math"] == ("allenai/Olmo-3.1-7B-RL-Zero-Math", "main")
    o2_stages = {s.name: (s.repo_id, s.revision) for s in LINEAGE_SPECS["olmo2-7b"]["stages"]}
    assert o2_stages["stage1"] == ("allenai/OLMo-2-1124-7B", "stage1-step928646-tokens3896B")
    assert o2_stages["rlvr"] == ("allenai/OLMo-2-1124-7B-Instruct", "main")
