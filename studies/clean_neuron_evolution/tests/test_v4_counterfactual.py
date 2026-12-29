"""CPU unit tests for V4 P4 counterfactual and Haar-Fisher theorem verification."""
from __future__ import annotations

from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn

from studies.clean_neuron_evolution.experiments.run_v4_converged_counterfactual import (
    TargetNeuronSpec,
    apply_token_mask_for_arm,
    bootstrap_mean_ci,
    compute_auroc,
    compute_token_set_metrics,
    evaluate_model_on_heldout,
    run_continued_pretraining_arm,
    select_frequency_matched_control_tokens,
    summarize_counterfactual_deltas,
)
from studies.clean_neuron_evolution.experiments.verify_haar_fisher_theorem import (
    analytical_haar_fisher_kl,
    run_verification,
)
from studies.clean_neuron_evolution.lib.decomposition import haar_fisher_bpr_prediction


def test_haar_fisher_theorem_verification_cpu() -> None:
    """Analytical Haar-Fisher identity matches Monte Carlo (< 1e-2) and lib function."""
    res = run_verification(
        dims=[32, 64], regimes=["isotropic", "rank1_aligned", "zipfian"], n_draws=40_000, rel_tol=1e-2, seed=0
    )
    assert res["all_pass"], f"Verification failed: {res}"
    assert res["max_rel_err"] < 1e-2

    rng = np.random.default_rng(123)
    a = rng.standard_normal(16)
    g = rng.standard_normal((16, 16))
    M = g @ g.T
    exact = analytical_haar_fisher_kl(a, M)
    lib_val = haar_fisher_bpr_prediction(a, None, M)["e_haar_kl"]
    assert abs(exact - lib_val) <= 1e-12 * max(abs(exact), 1.0)


def test_select_frequency_matched_control_tokens() -> None:
    """Control token set is strictly disjoint from T_A/T_B and frequency-matched within +/-5%."""
    rng = np.random.default_rng(0)
    counts = Counter({i: int(rng.integers(20, 500)) for i in range(500)})
    t_a = [10, 25, 40, 55]
    t_b = [11, 26, 41, 56]
    t_ctrl = select_frequency_matched_control_tokens(counts, t_a_ids=t_a, excluded_ids=t_b, tol_rel=0.05, seed=42)

    assert len(t_ctrl) == len(t_a)
    assert set(t_ctrl).isdisjoint(set(t_a))
    assert set(t_ctrl).isdisjoint(set(t_b))

    ta_sum = sum(counts[t] for t in t_a)
    ctrl_sum = sum(counts[t] for t in t_ctrl)
    assert abs(ctrl_sum - ta_sum) / ta_sum <= 0.05


def test_apply_token_mask_for_arm() -> None:
    """Masking removes target tokens from inputs, sets labels=-100, and preserves shape."""
    x = torch.tensor([[1, 2, 3, 4, 2, 5], [6, 3, 7, 8, 9, 1]], dtype=torch.long)

    # Arm 1: control
    in1, lbl1, frac1 = apply_token_mask_for_arm(x, None, replacement_token_id=0)
    assert torch.equal(in1, x)
    assert torch.equal(lbl1, x)
    assert frac1 == 0.0

    # Arm 2/3: mask {2, 3}
    masked_ids = torch.tensor([2, 3], dtype=torch.long)
    in2, lbl2, frac2 = apply_token_mask_for_arm(x, masked_ids, replacement_token_id=99)
    assert in2.shape == x.shape and lbl2.shape == x.shape
    mask = (x == 2) | (x == 3)
    assert torch.all(in2[mask] == 99)
    assert torch.all(lbl2[mask] == -100)
    assert torch.equal(in2[~mask], x[~mask])
    assert torch.equal(lbl2[~mask], x[~mask])
    assert not torch.any(torch.isin(in2, masked_ids))
    assert pytest.approx(frac2, abs=1e-6) == float(mask.float().mean().item())


def test_compute_auroc_and_token_metrics() -> None:
    """Exact AUROC and peak-z behavior on separated vs constant activations."""
    toks = np.array([1, 2, 3, 4, 5, 1, 2, 3, 4, 5], dtype=np.int64)
    acts = np.array([10.0, 0.0, 0.1, -0.1, 0.2, 12.0, -0.2, 0.0, 0.1, -0.1], dtype=np.float64)
    m = compute_token_set_metrics(acts, toks, [1])
    assert m["auroc"] == pytest.approx(1.0)
    assert m["peak_z"] > 1.5
    assert m["n_pos"] == 2
    assert compute_auroc(np.ones(10), toks == 1) == pytest.approx(0.5)


class _MockNeoXMLP(nn.Module):
    def __init__(self, d_model: int, d_mlp: int):
        super().__init__()
        self.dense_h_to_4h = nn.Linear(d_model, d_mlp, bias=True)
        self.act = nn.GELU(approximate="none")
        self.dense_4h_to_h = nn.Linear(d_mlp, d_model, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dense_4h_to_h(self.act(self.dense_h_to_4h(x)))


class _MockNeoXLayer(nn.Module):
    def __init__(self, d_model: int, d_mlp: int):
        super().__init__()
        self.post_attention_layernorm = nn.LayerNorm(d_model, eps=1e-5)
        self.mlp = _MockNeoXMLP(d_model, d_mlp)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h + self.mlp(self.post_attention_layernorm(h))


class _MockGPTNeoXModel(nn.Module):
    def __init__(self, vocab_size: int = 64, d_model: int = 32, d_mlp: int = 64, n_layers: int = 2):
        super().__init__()
        self.config = SimpleNamespace(model_type="gpt_neox", hidden_act="gelu")
        self.embed_in = nn.Embedding(vocab_size, d_model)
        self.gpt_neox = nn.Module()
        self.gpt_neox.layers = nn.ModuleList([_MockNeoXLayer(d_model, d_mlp) for _ in range(n_layers)])
        self.embed_out = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor, **kwargs) -> SimpleNamespace:
        h = self.embed_in(input_ids)
        for layer in self.gpt_neox.layers:
            h = layer(h)
        return SimpleNamespace(logits=self.embed_out(h))


def test_tiny_gpt_neox_three_arm_counterfactual_cpu() -> None:
    """End-to-end 3-arm continued-pretraining counterfactual on a tiny CPU GPT-NeoX model."""
    torch.manual_seed(0)
    model = _MockGPTNeoXModel(vocab_size=64, d_model=32, d_mlp=64, n_layers=2)
    base_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    rng = np.random.default_rng(42)
    train_seqs = rng.integers(2, 60, size=(16, 16), dtype=np.int64)
    eval_seqs = rng.integers(2, 60, size=(8, 16), dtype=np.int64)
    batch_order = np.arange(16, dtype=np.int64)

    specs = [
        TargetNeuronSpec(
            layer=0,
            neuron=3,
            source="scan",
            k_star=2,
            t_a_ids=[5, 6],
            t_b_ids=[7, 8],
            t_ctrl_ids=[9, 10],
            disc_auroc_a_7k=0.8,
            disc_auroc_b_7k=0.55,
            disc_auroc_b_143k=0.75,
            disc_delta_auroc_b=0.20,
        ),
        TargetNeuronSpec(
            layer=1,
            neuron=11,
            source="scan",
            k_star=2,
            t_a_ids=[12, 13],
            t_b_ids=[14, 15],
            t_ctrl_ids=[16, 17],
            disc_auroc_a_7k=0.82,
            disc_auroc_b_7k=0.52,
            disc_auroc_b_143k=0.70,
            disc_delta_auroc_b=0.18,
        ),
    ]

    device = torch.device("cpu")
    eval_base = evaluate_model_on_heldout(model, eval_seqs, specs, batch_size=4, device=device)
    assert np.isfinite(eval_base["val_loss"])

    arm_evals = {}
    arm_weights = {}
    for arm_name, mask_ids in [
        ("arm1", None),
        ("arm2", [5, 6, 12, 13]),
        ("arm3", [9, 10, 16, 17]),
    ]:
        tlog = run_continued_pretraining_arm(
            model=model,
            base_state_dict=base_sd,
            train_seqs=train_seqs,
            batch_order=batch_order,
            masked_token_ids=mask_ids,
            replacement_token_id=1,
            steps=2,
            batch_size=4,
            grad_accum=2,
            lr=1e-3,
            device=device,
            arm_name=arm_name,
        )
        assert np.isfinite(tlog["final_train_loss"])
        if mask_ids is None:
            assert tlog["mean_masked_fraction"] == 0.0
        else:
            assert tlog["mean_masked_fraction"] > 0.0
        arm_evals[arm_name] = evaluate_model_on_heldout(model, eval_seqs, specs, batch_size=4, device=device)
        arm_weights[arm_name] = model.gpt_neox.layers[0].mlp.dense_h_to_4h.weight.detach().clone()

    # Arms updated from base and diverged from each other
    assert not torch.allclose(arm_weights["arm1"], base_sd["gpt_neox.layers.0.mlp.dense_h_to_4h.weight"])
    assert not torch.allclose(arm_weights["arm1"], arm_weights["arm2"])
    assert not torch.allclose(arm_weights["arm2"], arm_weights["arm3"])

    deltas = summarize_counterfactual_deltas(arm_evals["arm1"], arm_evals["arm2"], arm_evals["arm3"], seed=0)
    ci = deltas["delta_auroc_B_arm2_minus_arm1"]
    assert ci["ci_low"] <= ci["mean"] <= ci["ci_high"]

    # Standalone bootstrap CI sanity check
    b = bootstrap_mean_ci([0.1, 0.2, 0.3, 0.4], n_boot=500, seed=0)
    assert b["ci_low"] <= b["mean"] <= b["ci_high"]
