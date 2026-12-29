"""Pure-CPU unit tests for V5.1 Control C1 (Single-Layer Exact frac_ablated=0.922 Law 1 Check)."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from studies.clean_neuron_evolution.lib.mlp_adapter import MLPAdapter
from studies.clean_neuron_evolution.v5_physics.v5_1_single_layer_law1 import (
    C1_MODEL_SPECS,
    DEFAULT_Q,
    FRAC_DIFF_GATE,
    evaluate_single_layer_law1,
)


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


class _TinyOLMoSwiGLULayer(nn.Module):
    def __init__(self, d_model: int, d_mlp: int):
        super().__init__()
        self.mlp = _TinySwiGLUMLP(d_model, d_mlp)
        self.post_feedforward_layernorm = _TinyRMSNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.post_feedforward_layernorm(self.mlp(x))


class _MockSwiGLUModel(nn.Module):
    def __init__(self, vocab: int = 64, d_model: int = 32, d_mlp: int = 96, n_layers: int = 4):
        super().__init__()
        self.config = SimpleNamespace(model_type="olmo3")
        self.embed = nn.Embedding(vocab, d_model)
        self.model = SimpleNamespace(
            layers=nn.ModuleList([_TinyOLMoSwiGLULayer(d_model, d_mlp) for _ in range(n_layers)])
        )
        self.layers = self.model.layers
        self.lm_head = nn.Linear(d_model, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor):
        h = self.embed(input_ids)
        for layer in self.layers:
            h = layer(h)
        return SimpleNamespace(logits=self.lm_head(h))


def test_c1_model_specs_match_v5_1_plan():
    assert C1_MODEL_SPECS["olmo3-7b"]["model_id"] == "allenai/Olmo-3-1025-7B"
    assert C1_MODEL_SPECS["olmo3-7b"]["checkpoints"] == [
        "stage1-step0",
        "stage1-step4000",
        "stage1-step28000",
        "stage1-step1413814",
    ]
    assert C1_MODEL_SPECS["olmo3-7b"]["layers"] == [4, 12, 20, 28]
    assert C1_MODEL_SPECS["olmo3-7b"]["evict_cache"] is True

    assert C1_MODEL_SPECS["olmo2-1b"]["model_id"] == "allenai/OLMo-2-0425-1B"
    assert C1_MODEL_SPECS["olmo2-1b"]["checkpoints"] == [
        "stage1-step0-tokens0B",
        "stage1-step10000-tokens21B",
        "main",
    ]
    assert C1_MODEL_SPECS["olmo2-1b"]["layers"] == [3, 7, 11, 14]


def test_single_layer_exact_frac_ablated_on_mock_swiglu():
    """Verify single-layer evaluation guarantees |frac_nat - frac_rot| < 0.002 at every layer."""
    torch.manual_seed(1234)
    model = _MockSwiGLUModel(vocab=64, d_model=32, d_mlp=96, n_layers=4)
    model.eval()
    adapter = MLPAdapter.from_model(model)
    assert adapter.arch == "swiglu"

    # Non-multiple batch size (10 seqs with batch_size=4) to verify exact element-weighted frac
    heldout_ids = torch.randint(0, 64, (10, 32), dtype=torch.long)
    layers = [0, 1, 2, 3]

    res = evaluate_single_layer_law1(
        adapter=adapter,
        heldout_ids=heldout_ids,
        layers=layers,
        q=DEFAULT_Q,
        batch_size=4,
        seed=42,
        device=torch.device("cpu"),
    )

    required_layer_keys = {
        "kl_nat_zero",
        "kl_rot_zero",
        "rot_over_nat_zero",
        "kl_nat_mean",
        "kl_rot_mean",
        "rot_over_nat_mean",
        "actual_frac_ablated_nat",
        "actual_frac_ablated_rot",
        "frac_diff",
        "gate_frac_pass",
        "F1_bot922_trained",
    }

    for lyr in layers:
        row = res["layers"][str(lyr)]
        assert required_layer_keys.issubset(row.keys())
        assert abs(row["actual_frac_ablated_nat"] - DEFAULT_Q) < 0.001
        assert abs(row["actual_frac_ablated_rot"] - DEFAULT_Q) < 0.001
        assert abs(row["frac_diff"]) < FRAC_DIFF_GATE
        assert row["gate_frac_pass"] is True
        # Zero and mean ablation use identical |a| < tau masks
        assert abs(row["actual_frac_ablated_nat"] - row["actual_frac_ablated_nat_mean"]) < 1e-6
        assert abs(row["actual_frac_ablated_rot"] - row["actual_frac_ablated_rot_mean"]) < 1e-6
        # Strictly finite positive KL and F1
        assert row["kl_nat_zero"] > 0.0
        assert row["kl_rot_zero"] > 0.0
        assert row["kl_nat_mean"] > 0.0
        assert row["kl_rot_mean"] > 0.0
        assert row["rot_over_nat_zero"] > 0.0
        assert row["rot_over_nat_mean"] > 0.0
        assert row["F1_bot922_trained"] > 0.0

    cm = res["checkpoint_mean"]
    assert cm["n_layers"] == 4
    assert cm["all_layers_gate_frac_pass"] is True
    assert cm["max_abs_frac_diff"] < FRAC_DIFF_GATE
    assert abs(cm["mean_actual_frac_ablated_nat"] - DEFAULT_Q) < 0.001
    assert abs(cm["mean_actual_frac_ablated_rot"] - DEFAULT_Q) < 0.001
    assert cm["mean_F1_bot922_trained"] > 0.0


def test_single_layer_exact_frac_with_subsampled_quantile():
    """Verify |frac_nat - frac_rot| < 0.002 even when hitting the subsampled quantile path."""
    torch.manual_seed(77)
    model = _MockSwiGLUModel(vocab=48, d_model=24, d_mlp=64, n_layers=2)
    model.eval()
    adapter = MLPAdapter.from_model(model)
    heldout_ids = torch.randint(0, 48, (16, 48), dtype=torch.long)

    # Force subsampling path with a tight max_q_samples while still accurate
    res = evaluate_single_layer_law1(
        adapter=adapter,
        heldout_ids=heldout_ids,
        layers=[0, 1],
        q=DEFAULT_Q,
        batch_size=4,
        seed=99,
        device=torch.device("cpu"),
        max_q_samples=40_000,
    )
    for lyr in (0, 1):
        row = res["layers"][str(lyr)]
        assert abs(row["frac_diff"]) < FRAC_DIFF_GATE
        assert row["gate_frac_pass"] is True
