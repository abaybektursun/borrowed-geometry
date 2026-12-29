"""Pure-CPU unit tests for V5.1 Control C4 (Empirical Diagonal Fisher Check)."""
from __future__ import annotations

import copy
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from studies.clean_neuron_evolution.lib.mlp_adapter import MLPAdapter
from studies.clean_neuron_evolution.v5_physics.run_p3_posttraining_physics import (
    extract_mlp_weights_cpu,
)
from studies.clean_neuron_evolution.v5_physics.v5_1_empirical_fisher_check import (
    compute_activation_stats_fp32,
    compute_empirical_fisher_and_activations_fp32,
    compute_log_log_fit,
    compute_per_neuron_dw2_fp32,
    compute_pi_loc,
    enable_probe_mlp_grads_only,
    summarize_c4_results,
)


# ---------------------------------------------------------------------------
# Tiny 2-layer mock SwiGLU OLMo-3 model for pure-CPU autograd verification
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
    def __init__(self, vocab: int = 48, d_model: int = 16, d_mlp: int = 32, n_layers: int = 2):
        super().__init__()
        self.config = SimpleNamespace(model_type="olmo3")
        self.embed = nn.Embedding(vocab, d_model)
        self.model = SimpleNamespace(
            layers=nn.ModuleList([_TinyOLMo3Layer(d_model, d_mlp) for _ in range(n_layers)])
        )
        self.layers = self.model.layers
        self.lm_head = nn.Linear(d_model, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor):
        h = self.embed(input_ids)
        for layer in self.layers:
            h = layer(h)
        return SimpleNamespace(logits=self.lm_head(h))


# ---------------------------------------------------------------------------
# 1. Exact Per-Neuron Empirical Diagonal Fisher vs torch.autograd.grad
# ---------------------------------------------------------------------------

def test_empirical_fisher_matches_autograd_exact():
    torch.manual_seed(123)
    model = _TinyOLMo3Model(vocab=48, d_model=16, d_mlp=32, n_layers=2)
    adapter = MLPAdapter.from_model(model)
    probe_layers = [0, 1]
    n_seqs, seq_len = 6, 12
    input_ids = torch.randint(0, 48, (n_seqs, seq_len), dtype=torch.long)

    # Verify enable_probe_mlp_grads_only enables ONLY the 3*len(probe_layers) MLP weights
    probe_params = enable_probe_mlp_grads_only(model, adapter, probe_layers=[1])
    assert set(probe_params.keys()) == {1}
    trainable_names = [n for n, p in model.named_parameters() if p.requires_grad]
    assert len(trainable_names) == 3
    assert all("layers.1.mlp." in n for n in trainable_names)

    # Run implementation under test (micro_batch_size=1)
    fisher_by_layer, act_stats_by_layer, loss_meta = compute_empirical_fisher_and_activations_fp32(
        model=model,
        adapter=adapter,
        input_ids=input_ids,
        probe_layers=probe_layers,
        device=torch.device("cpu"),
        micro_batch_size=1,
    )

    assert loss_meta["n_seqs"] == n_seqs
    assert loss_meta["n_micro_batches"] == n_seqs
    assert loss_meta["total_pred_tokens"] == n_seqs * (seq_len - 1)
    # All params must be cleanly frozen after the call
    assert all(not p.requires_grad for p in model.parameters())

    # Reference computation via direct torch.autograd.grad per sequence
    ref_gate = {l: np.zeros(32, dtype=np.float64) for l in probe_layers}
    ref_up = {l: np.zeros(32, dtype=np.float64) for l in probe_layers}
    ref_down = {l: np.zeros(32, dtype=np.float64) for l in probe_layers}

    for p in model.parameters():
        p.requires_grad_(True)

    target_weights = []
    for l in probe_layers:
        mlp = model.layers[l].mlp
        target_weights.extend([mlp.gate_proj.weight, mlp.up_proj.weight, mlp.down_proj.weight])

    for b in range(n_seqs):
        seq = input_ids[b : b + 1]
        out = model(seq)
        logits = out.logits[:, :-1, :].to(torch.float32)
        targets = seq[:, 1:]
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="mean")
        grads = torch.autograd.grad(loss, target_weights, retain_graph=False)
        for idx_l, l in enumerate(probe_layers):
            gg, gu, gd = grads[3 * idx_l : 3 * idx_l + 3]
            ref_gate[l] += gg.detach().to(torch.float32).pow(2).sum(dim=1).numpy().astype(np.float64)
            ref_up[l] += gu.detach().to(torch.float32).pow(2).sum(dim=1).numpy().astype(np.float64)
            ref_down[l] += gd.detach().to(torch.float32).pow(2).sum(dim=0).numpy().astype(np.float64)

    for l in probe_layers:
        ref_g = ref_gate[l] / n_seqs
        ref_u = ref_up[l] / n_seqs
        ref_d = ref_down[l] / n_seqs
        ref_tot = ref_g + ref_u + ref_d

        max_err_g = float(np.max(np.abs(fisher_by_layer[l]["F_jj_gate"] - ref_g)))
        max_err_u = float(np.max(np.abs(fisher_by_layer[l]["F_jj_up"] - ref_u)))
        max_err_d = float(np.max(np.abs(fisher_by_layer[l]["F_jj_down"] - ref_d)))
        max_err_t = float(np.max(np.abs(fisher_by_layer[l]["F_jj_total"] - ref_tot)))

        assert max_err_g < 1e-6
        assert max_err_u < 1e-6
        assert max_err_d < 1e-6
        assert max_err_t < 1e-6

        # Activation stats sanity on exact same sequences
        assert act_stats_by_layer[l]["f1_top1pct"].shape == (32,)
        assert act_stats_by_layer[l]["mean_a2"].shape == (32,)
        assert act_stats_by_layer[l]["kurtosis"].shape == (32,)
        assert np.all(act_stats_by_layer[l]["f1_top1pct"] >= 1.0 - 1e-6)
        assert np.all(act_stats_by_layer[l]["mean_a2"] > 0.0)


# ---------------------------------------------------------------------------
# 2. Spearman, Log-Log Slope, and Pi_loc_fisher vs Pi_loc_f1 Reporting
# ---------------------------------------------------------------------------

def test_spearman_loglog_and_pi_loc_fisher_reporting():
    n = 200
    f1 = np.linspace(1.0, 20.0, n)
    # Exact power-law F_jj = 3.0 * F1^1.5 -> log-log slope = 1.5, Spearman = +1.0
    f_tot = 3.0 * (f1 ** 1.5)
    fit = compute_log_log_fit(f1, f_tot)
    assert abs(fit["slope"] - 1.5) < 1e-9
    assert abs(fit["r2"] - 1.0) < 1e-9
    assert fit["n_valid"] == n

    # Inverse-Fisher update: ||dw_j||^2 = 0.5 * F_jj^(-1.0) -> Pi_loc_fisher << 1, Spearman = -1.0
    dw2_inv = 0.5 * (f_tot ** -1.0)
    pi_inv = compute_pi_loc(f_tot, dw2_inv, top_frac=0.08)
    expected_pi = float(np.mean(dw2_inv[-16:]) / np.mean(dw2_inv[:-16]))
    assert abs(pi_inv["pi_loc"] - expected_pi) < 1e-9
    assert pi_inv["pi_loc"] < 0.2
    assert pi_inv["spearman_rho"] < -0.999
    assert pi_inv["n_top"] == 16

    # Positive-Fisher update: top-8% Fisher gets 5x larger ||dw_j||^2 -> Pi_loc_fisher == 5.0
    dw2_pos = np.ones(n, dtype=np.float64)
    dw2_pos[-16:] = 5.0
    pi_pos = compute_pi_loc(f_tot, dw2_pos, top_frac=0.08)
    assert abs(pi_pos["pi_loc"] - 5.0) < 1e-9

    # End-to-end summarize_c4_results across 2 layers with two transitions
    fisher_by_layer = {}
    act_stats_by_layer = {}
    dw2_by_trans = {"base_to_think_sft": {}, "base_to_rl_zero_math": {}}
    for l in (0, 1):
        scale = 1.0 + 0.5 * l
        fisher_by_layer[l] = {
            "F_jj_gate": 0.3 * scale * f_tot,
            "F_jj_up": 0.3 * scale * f_tot,
            "F_jj_down": 0.4 * scale * f_tot,
            "F_jj_total": scale * f_tot,
        }
        act_stats_by_layer[l] = {
            "f1_top1pct": f1,
            "mean_a2": 0.1 * f1,
            "kurtosis": 2.0 * f1,
            "mean_a": np.zeros(n),
            "std_a": np.sqrt(0.1 * f1),
        }
        dw2_by_trans["base_to_think_sft"][l] = {
            "dw2_gate": 0.3 * dw2_inv,
            "dw2_up": 0.3 * dw2_inv,
            "dw2_down": 0.4 * dw2_inv,
            "dw2_total": dw2_inv,
        }
        dw2_by_trans["base_to_rl_zero_math"][l] = {
            "dw2_gate": 0.3 * dw2_pos,
            "dw2_up": 0.3 * dw2_pos,
            "dw2_down": 0.4 * dw2_pos,
            "dw2_total": dw2_pos,
        }

    summary = summarize_c4_results(fisher_by_layer, act_stats_by_layer, dw2_by_trans, top_frac=0.08)

    # Check per-layer & macro-mean outputs
    assert set(summary["per_layer"].keys()) == {"0", "1"}
    mm = summary["layer_macro_means"]
    assert abs(mm["mean_spearman_F_total_vs_F1_top1"] - 1.0) < 1e-9
    assert abs(mm["mean_loglog_slope_F_total_vs_F1_top1"] - 1.5) < 1e-9

    sft_m = mm["transitions"]["base_to_think_sft"]
    rl_m = mm["transitions"]["base_to_rl_zero_math"]
    assert sft_m["mean_spearman_F_total_vs_dw2_total"] < -0.999
    assert abs(sft_m["mean_loglog_slope_dw2_vs_F_total"] - (-1.0)) < 1e-9
    assert abs(sft_m["mean_pi_loc_fisher"] - expected_pi) < 1e-9
    assert abs(sft_m["mean_pi_loc_f1"] - expected_pi) < 1e-9
    assert abs(rl_m["mean_pi_loc_fisher"] - 5.0) < 1e-9
    assert abs(rl_m["mean_pi_loc_f1"] - 5.0) < 1e-9


def test_per_neuron_dw2_extraction_on_mock_model():
    torch.manual_seed(7)
    base = _TinyOLMo3Model(vocab=32, d_model=12, d_mlp=20, n_layers=2)
    sft = copy.deepcopy(base)
    with torch.no_grad():
        # Perturb neuron j=3 in layer 1 by known exact amounts
        sft.layers[1].mlp.gate_proj.weight[3, :] += 1.0  # +12.0 to ||dw||^2
        sft.layers[1].mlp.up_proj.weight[3, :] += 2.0    # +48.0 to ||dw||^2
        sft.layers[1].mlp.down_proj.weight[:, 3] += 0.5  # +3.0  to ||dw||^2

    w_base = extract_mlp_weights_cpu(MLPAdapter.from_model(base), [0, 1], dtype=torch.float32)
    w_sft = extract_mlp_weights_cpu(MLPAdapter.from_model(sft), [0, 1], dtype=torch.float32)
    dw2 = compute_per_neuron_dw2_fp32(w_base, w_sft)

    assert np.allclose(dw2[0]["dw2_total"], 0.0, atol=1e-12)
    assert abs(dw2[1]["dw2_gate"][3] - 12.0) < 1e-6
    assert abs(dw2[1]["dw2_up"][3] - 48.0) < 1e-6
    assert abs(dw2[1]["dw2_down"][3] - 3.0) < 1e-6
    assert abs(dw2[1]["dw2_total"][3] - 63.0) < 1e-6
    other_mask = np.arange(20) != 3
    assert np.allclose(dw2[1]["dw2_total"][other_mask], 0.0, atol=1e-12)
