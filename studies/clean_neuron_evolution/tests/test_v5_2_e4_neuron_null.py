"""CPU unit tests for V5.2 E4 Part 2 neuron-level Model A / Model B bf16 null add-on."""
from __future__ import annotations

import numpy as np
import torch

from studies.clean_neuron_evolution.v5_physics.v5_2_e4_neuron_null_addon import (
    compute_decile_stratified_neuron_spearman,
    compute_neuron_sq_norms,
    evaluate_neuron_level_with_bf16_nulls,
    generate_neuron_level_bf16_nulls,
)


def test_neuron_level_model_a_null_catches_bf16_ulp_confound_and_deciles_remove_it() -> None:
    """Planted bf16 ULP confound: neurons with smaller |W_base| have larger F_j AND larger
    bf16 rounding updates; Model A captures the spurious correlation while decile stratification removes it."""
    torch.manual_seed(7)
    d_mlp, d_model = 200, 64
    # Construct base weights whose per-neuron scale varies cleanly across neurons
    scales = torch.logspace(-3.0, 0.0, d_mlp).unsqueeze(1)  # [d_mlp, 1]
    w_gate = torch.randn(d_mlp, d_model) * scales
    w_up = torch.randn(d_mlp, d_model) * scales
    w_down = (torch.randn(d_mlp, d_model) * scales).t().contiguous()
    w_base = {
        0: {
            "gate_proj": w_gate.to(torch.bfloat16).to(torch.float32),
            "up_proj": w_up.to(torch.bfloat16).to(torch.float32),
            "down_proj": w_down.to(torch.bfloat16).to(torch.float32),
        }
    }
    # Small global step rounded in bf16 -> pure ULP-absorbed delta (large |W| absorbs updates to 0!)
    eps = 1e-4
    dw_obs = {}
    for p, wb in w_base[0].items():
        step = torch.randn_like(wb) * eps
        wb_after = (wb + step).to(torch.bfloat16).to(torch.float32)
        dw_obs[p] = wb_after - wb
    dw_by_trans = {"planted_ulp": {0: dw_obs}}

    w_norms = {0: compute_neuron_sq_norms(w_base[0])}
    dw_norms = {"planted_ulp": {0: compute_neuron_sq_norms(dw_obs)}}

    nulls = generate_neuron_level_bf16_nulls(
        w_base=w_base,
        dw_by_transition=dw_by_trans,
        probe_layers=[0],
        k_null=4,
        bisect_steps=20,
        seed=42,
        device=torch.device("cpu"),
    )
    assert nulls["planted_ulp"][0]["model_a_dw2_draws"].shape == (4, d_mlp)
    assert nulls["planted_ulp"][0]["model_b_dw2_draws"].shape == (4, d_mlp)

    # Plant F_j strongly anti-correlated with ||W_base,j||^2 (pure ULP confound, zero true signal)
    rng = np.random.default_rng(123)
    f_confounded = 1.0 / (w_norms[0]["total"] + 1e-6) * (1.0 + 0.05 * rng.standard_normal(d_mlp))
    nf = {0: {"F_jj_total": f_confounded}}
    ev = evaluate_neuron_level_with_bf16_nulls(
        neuron_full=nf,
        neuron_a=nf,
        neuron_b=nf,
        w_base_norms=w_norms,
        dw_obs_norms_by_trans=dw_norms,
        null_draws_by_trans=nulls,
        n_deciles=10,
    )
    tr = ev["layer_macro_means"]["planted_ulp"]
    # Both observed and Model A should show strong positive spurious correlation from bf16 ULP!
    assert tr["obs_macro_spearman"] > 0.3
    assert tr["model_a_null_macro_spearman"]["mean"] > 0.3
    assert abs(tr["obs_minus_model_a_macro_spearman"]) < 0.15
    # Decile stratification removes the base-norm confound!
    assert abs(tr["obs_macro_decile_stratified_spearman"]) < 0.25
    assert abs(tr["model_a_null_macro_decile_stratified_spearman"]["mean"]) < 0.25
    # Dual SB reporting keys exist
    assert "SB_of_mean_layer_r_half" in ev["split_half_reliability"]
    assert "mean_of_layer_r_SB" in ev["split_half_reliability"]


def test_decile_stratification_preserves_true_within_norm_signal() -> None:
    rng = np.random.default_rng(9)
    n = 400
    w2 = np.exp(rng.normal(0.0, 1.0, size=n))
    f = rng.lognormal(0.0, 1.0, size=n)
    dw2 = 2.0 * f + 0.1 * rng.normal(0.0, 1.0, size=n)
    res = compute_decile_stratified_neuron_spearman(f, dw2, w2, n_bins=10)
    assert res["n_bins_used"] == 10
    assert res["weighted_mean_rho"] > 0.90
