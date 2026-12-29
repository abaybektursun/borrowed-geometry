"""CPU unit tests for V4 P3 Quantile BPR_kl, F1_init, and 92.2% Weak-Activation Ablation."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from studies.clean_neuron_evolution.experiments.run_v4_quantile_bpr import (
    F1_INIT_BINS,
    QUANTILE_BINS,
    compute_f1_trained_vs_init_fp32,
    kl_div_from_logits_fp32,
    make_full_orthogonal_matrix_fp32,
    mask_weakest_native_fp32,
    mask_weakest_rotated_fp32,
    ratio_hierarchical_bootstrap_ci,
    run_layer_wide_ablation_eval,
    sample_quantile_bin_positions,
)
from studies.clean_neuron_evolution.lib.mlp_adapter import MLPAdapter


# ---------------------------------------------------------------------------
# 1. Quantile binning tests
# ---------------------------------------------------------------------------

def test_quantile_binning_ordering_and_disjoint_regimes():
    rng = np.random.default_rng(123)
    # Heavy-tailed positive magnitudes across 100 docs x 60 positions
    abs_act = np.abs(rng.standard_normal((100, 60))) ** 2.5
    bins = sample_quantile_bin_positions(
        abs_act, QUANTILE_BINS, n_samples=16, rng=np.random.default_rng(7), pos_offset=1
    )

    assert set(bins.keys()) == {"top_1pct", "top_7.8pct", "upper_bulk", "lower_bulk", "bot_92.2pct"}
    means = {}
    for name, pairs in bins.items():
        assert pairs.shape == (16, 2)
        assert np.all(pairs[:, 0] >= 0) and np.all(pairs[:, 0] < 100)
        assert np.all(pairs[:, 1] >= 1) and np.all(pairs[:, 1] <= 60)
        vals = abs_act[pairs[:, 0], pairs[:, 1] - 1]
        means[name] = float(np.mean(vals))

    # Strict monotonic ordering across quantile regimes
    assert means["top_1pct"] > means["top_7.8pct"]
    assert means["top_7.8pct"] > means["upper_bulk"]
    assert means["upper_bulk"] > means["lower_bulk"]
    assert means["top_7.8pct"] > means["bot_92.2pct"]

    # Every sampled token in top_7.8pct must be >= every sampled token in bot_92.2pct
    min_top = float(np.min(abs_act[bins["top_7.8pct"][:, 0], bins["top_7.8pct"][:, 1] - 1]))
    max_bot = float(np.max(abs_act[bins["bot_92.2pct"][:, 0], bins["bot_92.2pct"][:, 1] - 1]))
    assert min_top >= max_bot


def test_quantile_binning_handles_heavy_zero_ties():
    rng = np.random.default_rng(99)
    abs_act = np.zeros((64, 50), dtype=np.float32)
    # Only 30% non-zero (70% exact zero ties, like dead/sparse GELU)
    mask = rng.random(abs_act.shape) < 0.30
    abs_act[mask] = np.abs(rng.standard_normal(int(mask.sum()))).astype(np.float32) + 0.1

    bins = sample_quantile_bin_positions(
        abs_act, QUANTILE_BINS, n_samples=16, rng=np.random.default_rng(11), pos_offset=1
    )
    for name, pairs in bins.items():
        assert pairs.shape == (16, 2), f"Bin {name} failed under heavy ties"
    # lower_bulk (0..50%) must be entirely inside the 70% zero region
    lb_vals = abs_act[bins["lower_bulk"][:, 0], bins["lower_bulk"][:, 1] - 1]
    assert np.all(lb_vals == 0.0)
    # top_1pct must be strictly positive
    t1_vals = abs_act[bins["top_1pct"][:, 0], bins["top_1pct"][:, 1] - 1]
    assert np.all(t1_vals > 0.1)


# ---------------------------------------------------------------------------
# 2. F1_trained / F1_init Frobenius matching tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("arch", ["gelu_bias", "swiglu"])
def test_f1_init_frobenius_matching_and_isotropic_null(arch: str):
    torch.manual_seed(0)
    n_tok, d_model, d_mlp = 512, 32, 128
    h_in = torch.randn(n_tok, d_model, dtype=torch.float32)

    if arch == "gelu_bias":
        w_tr = {
            "W_in": torch.randn(d_mlp, d_model, dtype=torch.float32) * 0.25,
            "b_in": torch.zeros(d_mlp, dtype=torch.float32),
        }
    else:
        w_tr = {
            "W_g": torch.randn(d_mlp, d_model, dtype=torch.float32) * 0.25,
            "W_u": torch.randn(d_mlp, d_model, dtype=torch.float32) * 0.25,
        }

    res = compute_f1_trained_vs_init_fp32(
        h_in=h_in,
        arch=arch,
        weights_trained=w_tr,
        bin_specs=F1_INIT_BINS,
        n_dirs=32,
        n_init_seeds=3,
        seed=42,
    )
    # Exact Frobenius norm matching
    assert res["max_frobenius_rel_err"] < 1e-5
    assert set(res["bins"].keys()) == {"top_1pct", "top_7.8pct", "bot_92.2pct"}

    # When trained weights ARE i.i.d. Gaussian, F1_learned_ratio should be close to 1.0
    for b_name, st in res["bins"].items():
        assert np.isfinite(st["F1_trained"]) and st["F1_trained"] > 0.0
        assert np.isfinite(st["F1_init"]) and st["F1_init"] > 0.0
        assert 0.5 < st["F1_learned_ratio"] < 1.8, f"{arch} isotropic null ratio out of range in {b_name}: {st}"


def test_f1_learned_ratio_detects_axis_aligned_sparsity():
    """Planted sparse axis-aligned features in h_in aligned to W_in should yield F1_learned_ratio >> 1."""
    torch.manual_seed(7)
    n_tok, d_model, d_mlp = 1024, 32, 64
    # Sparse axis-aligned inputs: each token activates 1 random coordinate strongly
    h_in = torch.randn(n_tok, d_model, dtype=torch.float32) * 0.1
    spike_cols = torch.randint(0, d_model, (n_tok,))
    h_in[torch.arange(n_tok), spike_cols] += 6.0

    # Trained weights aligned to the sparse input axes (two neurons per axis)
    W_in = torch.zeros(d_mlp, d_model, dtype=torch.float32)
    for j in range(d_mlp):
        W_in[j, j % d_model] = 1.0
    b_in = torch.full((d_mlp,), -1.5, dtype=torch.float32)

    res = compute_f1_trained_vs_init_fp32(
        h_in=h_in,
        arch="gelu_bias",
        weights_trained={"W_in": W_in, "b_in": b_in},
        bin_specs=F1_INIT_BINS,
        n_dirs=64,
        n_init_seeds=3,
        seed=13,
    )
    assert res["max_frobenius_rel_err"] < 1e-5
    assert res["bins"]["top_1pct"]["F1_learned_ratio"] > 2.0
    assert res["bins"]["top_7.8pct"]["F1_learned_ratio"] > 1.5


# ---------------------------------------------------------------------------
# 3. Native vs Rotated 92.2% masking & full orthogonal matrix tests
# ---------------------------------------------------------------------------

def test_full_orthogonal_matrix_and_92_2pct_masking():
    d_mlp = 64
    device = torch.device("cpu")
    R = make_full_orthogonal_matrix_fp32(d_mlp=d_mlp, seed=42, device=device)
    assert R.shape == (d_mlp, d_mlp)
    assert R.dtype == torch.float32

    eye = torch.eye(d_mlp, dtype=torch.float32)
    assert float((R.t() @ R - eye).abs().max().item()) < 1e-4
    assert float((R @ R.t() - eye).abs().max().item()) < 1e-4

    # Construct sparse axis-aligned activations where top 7.8% carry almost all energy
    rng = np.random.default_rng(5)
    a_np = rng.normal(0.0, 0.05, size=(32, 32, d_mlp)).astype(np.float32)
    # Plant 5% strong spikes in native basis
    spike_mask = rng.random(a_np.shape) < 0.05
    a_np[spike_mask] += rng.choice([-1.0, 1.0], size=int(spike_mask.sum())) * 5.0
    a = torch.from_numpy(a_np)

    q_nat = float(np.quantile(np.abs(a_np), 0.922))
    a_rot_np = (a @ R.t()).numpy()
    q_rot = float(np.quantile(np.abs(a_rot_np), 0.922))

    a_nat_masked, frac_nat = mask_weakest_native_fp32(a, q_nat)
    a_rot_masked, frac_rot = mask_weakest_rotated_fp32(a, R, q_rot)

    assert abs(frac_nat - 0.922) < 0.005
    assert abs(frac_rot - 0.922) < 0.005

    # Native 92.2% masking should preserve vastly more L2 signal than rotated 92.2% masking
    err_nat = float(torch.linalg.norm(a - a_nat_masked).item())
    err_rot = float(torch.linalg.norm(a - a_rot_masked).item())
    assert err_nat < err_rot * 0.25


# ---------------------------------------------------------------------------
# 4. Ratio hierarchical bootstrap CI test
# ---------------------------------------------------------------------------

def test_ratio_hierarchical_bootstrap_ci():
    rng = np.random.default_rng(101)
    n_obs = 160
    n_ids = np.repeat(np.arange(10), 16)
    d_ids = np.tile(np.arange(16), 10)
    den = rng.uniform(0.8, 1.2, size=n_obs)
    num = den * 3.0 + rng.normal(0.0, 0.05, size=n_obs)

    lo1, hi1 = ratio_hierarchical_bootstrap_ci(num, n_ids, d_ids, den, n_ids, d_ids, n_boot=300, seed=5)
    lo2, hi2 = ratio_hierarchical_bootstrap_ci(num, n_ids, d_ids, den, n_ids, d_ids, n_boot=300, seed=5)
    pt = float(np.mean(num) / np.mean(den))

    assert lo1 == lo2 and hi1 == hi2
    assert np.isfinite(lo1) and np.isfinite(hi1)
    assert lo1 <= pt <= hi1
    assert 2.5 < lo1 < hi1 < 3.5


# ---------------------------------------------------------------------------
# 5. End-to-end synthetic model test for Measurement C hook mechanics
# ---------------------------------------------------------------------------

class _TinyNeoXMLP(nn.Module):
    def __init__(self, d_model: int, d_mlp: int):
        super().__init__()
        self.dense_h_to_4h = nn.Linear(d_model, d_mlp)
        self.act = nn.GELU(approximate="none")
        self.dense_4h_to_h = nn.Linear(d_mlp, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dense_4h_to_h(self.act(self.dense_h_to_4h(x)))


class _TinyNeoXLayer(nn.Module):
    def __init__(self, d_model: int, d_mlp: int):
        super().__init__()
        self.post_attention_layernorm = nn.LayerNorm(d_model)
        self.mlp = _TinyNeoXMLP(d_model, d_mlp)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.mlp(self.post_attention_layernorm(x))


class _TinyNeoXModel(nn.Module):
    def __init__(self, vocab: int = 32, d_model: int = 16, d_mlp: int = 48, n_layers: int = 2):
        super().__init__()
        self.config = SimpleNamespace(model_type="gpt_neox", hidden_act="gelu")
        self.embed = nn.Embedding(vocab, d_model)
        self.gpt_neox = nn.Module()
        self.gpt_neox.layers = nn.ModuleList([_TinyNeoXLayer(d_model, d_mlp) for _ in range(n_layers)])
        self.lm_head = nn.Linear(d_model, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor):
        x = self.embed(input_ids)
        for layer in self.gpt_neox.layers:
            x = layer(x)
        return SimpleNamespace(logits=self.lm_head(x))


def test_run_layer_wide_ablation_eval_synthetic_model():
    torch.manual_seed(1234)
    model = _TinyNeoXModel(vocab=32, d_model=16, d_mlp=48, n_layers=2).eval()
    adapter = MLPAdapter.from_model(model)
    heldout_ids = np.random.default_rng(7).integers(0, 32, size=(8, 12), dtype=np.int64)

    res = run_layer_wide_ablation_eval(
        adapter=adapter,
        heldout_ids=heldout_ids,
        layers=[0, 1],
        q_levels=[0.50, 0.922, 0.99],
        batch_size=4,
        seed=42,
        device=torch.device("cpu"),
    )

    assert res["n_sequences"] == 8
    assert res["n_pred_tokens"] == 8 * 11
    assert np.isfinite(res["baseline_nll"]) and res["baseline_nll"] > 0.0
    assert set(res["targets"].keys()) == {"layer_0", "layer_1", "all_2_layers"}

    for t_name, t_data in res["targets"].items():
        for q_val in (0.50, 0.922, 0.99):
            q_key = f"q_{q_val:g}"
            st = t_data["by_q"][q_key]
            assert np.isfinite(st["nll_native"]) and np.isfinite(st["nll_rot"])
            assert st["kl_native"] >= 0.0 and st["kl_rot"] >= 0.0
            assert abs(st["actual_frac_zeroed_native"] - q_val) < 0.02
            assert abs(st["actual_frac_zeroed_rot"] - q_val) < 0.02


def test_kl_div_from_logits_fp32_zero_for_identical():
    logits = torch.randn(4, 8, 50, dtype=torch.float32)
    kl = kl_div_from_logits_fp32(logits, logits)
    assert kl.shape == (4, 8)
    assert float(kl.max().item()) < 1e-6
