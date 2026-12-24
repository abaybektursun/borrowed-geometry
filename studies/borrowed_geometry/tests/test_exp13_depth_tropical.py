"""Unit & end-to-end smoke tests for Experiment 13 (Depth & Boundaries of Platonic Operators)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import pytest
import torch
import torch.nn as nn

from studies.borrowed_geometry.experiments.exp13_depth_tropical import (
    main as exp13_main,
)
from studies.borrowed_geometry.lib.exp13_depth_tropical import (
    ElasticBilliardsTask,
    LoopedCrystalModel,
    PiecewiseLinearRidgeTask,
    StickSlipFrictionTask,
    evaluate_discontinuity_profile,
    evaluate_free_running_lorenz_lobes,
)
from studies.borrowed_geometry.lib.physics_tasks import HaarLorenz63Task
from studies.borrowed_geometry.lib.tasks import (
    InContextLinearRegressionTask,
    MultiHopRecallTask,
    S5StateTrackingTask,
)
from studies.borrowed_geometry.lib.transfer import LinearTransferModel


class _DummyFrozenBackbone(nn.Module):
    """Minimal causal sequence backbone for fast deterministic CPU unit tests."""

    def __init__(self, hidden_dim: int = 32):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        for p in self.parameters():
            p.requires_grad = False
        self.eval()

    def forward(self, x: torch.Tensor, position_ids: torch.Tensor | None = None) -> torch.Tensor:
        return self.proj(x)


# ---------------------------------------------------------------------------
# 13A: LoopedCrystalModel tests
# ---------------------------------------------------------------------------

def test_looped_crystal_frozen_backbone_and_bridge_budget():
    backbone = _DummyFrozenBackbone(hidden_dim=32)
    # Deliberately mark backbone trainable before wrapping to verify LoopedCrystalModel freezes it
    for p in backbone.parameters():
        p.requires_grad = True
    backbone.train()

    model = LoopedCrystalModel(
        backbone=backbone,
        input_dim=12,
        output_dim=1,
        loss_kind="mse",
        n_loops=4,
        bridge_rank=4,
        init_seed=7,
    )
    assert all(not p.requires_grad for p in model.backbone.parameters())
    assert model.frozen_param_count() == sum(p.numel() for p in backbone.parameters())
    model.train()
    assert not model.backbone.training

    # Verify bridge param count stays < 50K even at Qwen2.5-7B scale (H=3584, r=4, K=8)
    class _LargeSpecBackbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.hidden_dim = 3584

        def forward(self, x, position_ids=None):
            return x

    big_model = LoopedCrystalModel(
        backbone=_LargeSpecBackbone(),
        input_dim=12,
        output_dim=1,
        n_loops=8,
        bridge_rank=4,
    )
    assert big_model.bridge_param_count() < 50_000

    # Verify n_loops == 1 allocates 0 bridge params
    model_k1 = LoopedCrystalModel(
        backbone=_DummyFrozenBackbone(hidden_dim=32),
        input_dim=12,
        output_dim=1,
        n_loops=1,
        bridge_rank=4,
    )
    assert model_k1.bridge_param_count() == 0


def test_looped_crystal_bridge_is_strictly_token_local():
    backbone = _DummyFrozenBackbone(hidden_dim=32)
    model = LoopedCrystalModel(
        backbone=backbone,
        input_dim=12,
        output_dim=1,
        loss_kind="mse",
        n_loops=3,
        bridge_rank=4,
        init_seed=11,
    )
    # Give bridge_v non-zero weights so bridge output is non-trivial
    with torch.no_grad():
        model.bridge_v.normal_(std=0.2)

    torch.manual_seed(123)
    h = torch.randn(2, 11, 32)
    h_pert = h.clone()
    h_pert[:, 5, :] += 10.0  # Perturb ONLY token j = 5

    for step_idx in range(2):
        out_base = model.apply_bridge(h, step_idx)
        out_pert = model.apply_bridge(h_pert, step_idx)

        # Token j=5 MUST change
        assert (out_pert[:, 5, :] - out_base[:, 5, :]).abs().max().item() > 1e-4

        # Every token i != 5 MUST be bit-for-bit identical (zero cross-token mixing)
        for i in range(11):
            if i == 5:
                continue
            diff = (out_pert[:, i, :] - out_base[:, i, :]).abs().max().item()
            assert diff == 0.0, f"Cross-token leakage at token {i} (step {step_idx}): diff={diff}"


@pytest.mark.parametrize(
    "task_cls,loss_kind,kwargs",
    [
        (InContextLinearRegressionTask, "mse", {"d": 8}),
        (MultiHopRecallTask, "bce", {"num_bits": 8}),
        (S5StateTrackingTask, "ce_groups", {"k_items": 5}),
    ],
)
def test_looped_crystal_forward_backward_all_loss_kinds(task_cls, loss_kind, kwargs):
    task = task_cls(**kwargs)
    batch = task.sample(batch_size=3, length=4, seed=99)
    backbone = _DummyFrozenBackbone(hidden_dim=32)
    model = LoopedCrystalModel(
        backbone=backbone,
        input_dim=task.input_dim,
        output_dim=task.output_dim,
        loss_kind=loss_kind,
        n_loops=2,
        bridge_rank=4,
        num_classes=getattr(task, "num_classes", None),
        init_seed=5,
    )
    loss, metrics = model(batch)
    assert torch.isfinite(loss)
    assert "loss" in metrics
    loss.backward()
    # Bridge V and decoder must receive finite non-zero gradients
    assert model.bridge_v is not None and model.bridge_v.grad is not None
    assert torch.isfinite(model.bridge_v.grad).all()
    assert model.decoder.weight.grad is not None
    assert all(p.grad is None for p in model.backbone.parameters())


def test_evaluate_free_running_lorenz_lobes():
    task = HaarLorenz63Task(aux_points=32, pool_size=0)
    backbone = _DummyFrozenBackbone(hidden_dim=32)
    model = LoopedCrystalModel(
        backbone=backbone,
        input_dim=task.input_dim,
        output_dim=task.output_dim,
        loss_kind="mse",
        n_loops=2,
        bridge_rank=4,
        init_seed=17,
    )
    res = evaluate_free_running_lorenz_lobes(
        model=model,
        task=task,
        n_episodes=4,
        context_len=8,
        rollout_steps=16,
        device="cpu",
        seed=13001,
    )
    for key in (
        "mean_pred_lobe_switches",
        "mean_true_lobe_switches",
        "lobe_switch_ratio",
        "bounded_frac",
        "valid_horizon_steps",
        "valid_horizon_lyapunov",
    ):
        assert key in res
        assert isinstance(res[key], float)
        assert torch.isfinite(torch.tensor(res[key]))
    assert 0.0 <= res["bounded_frac"] <= 1.0
    assert 0.0 <= res["valid_horizon_steps"] <= 16.0


# ---------------------------------------------------------------------------
# 13B: Non-Smooth / Tropical Tasks & Discontinuity Profile tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "task,expected_in,expected_out,mask_key",
    [
        (ElasticBilliardsTask(aux_points=64), 7, 2, "is_contact_step"),
        (StickSlipFrictionTask(aux_points=64), 8, 2, "is_sign_flip"),
        (PiecewiseLinearRidgeTask(aux_points=64), 12, 1, "near_kink"),
    ],
)
def test_tropical_tasks_shapes_masks_and_causality(task, expected_in, expected_out, mask_key):
    B, L = 16, 48
    batch, latents = task.sample_with_latents(batch_size=B, length=L, seed=2025)

    assert task.input_dim == expected_in
    assert task.output_dim == expected_out
    assert task.loss_kind == "mse"
    assert batch.inputs.shape == (B, 2 * L + 1, expected_in)
    assert batch.targets.shape == (B, 2 * L + 1, expected_out)
    assert batch.mask.shape == (B, 2 * L + 1)
    assert batch.inputs.dtype == torch.float32
    assert batch.targets.dtype == torch.float32
    assert torch.isfinite(batch.inputs).all()
    assert torch.isfinite(batch.targets).all()

    # Unit-scale sanity check (not exploding or collapsed)
    query_y = batch.targets[:, 1 : 2 * L + 1 : 2, :]
    std_y = float(query_y.std().item())
    assert 0.2 < std_y < 5.0, f"Unexpected target std={std_y} for {task.name}"

    # Strict causality: query tokens must NOT contain target values in feedback slots
    d = task.d
    m = task.m
    query_tokens = batch.inputs[:, 1 : 2 * L + 1 : 2, :]
    assert torch.all(query_tokens[:, :, d : d + m] == 0.0)
    assert torch.all(batch.mask[:, 0] == 0.0)
    assert torch.all(batch.mask[:, 1 : 2 * L + 1 : 2] == 1.0)
    assert torch.all(batch.mask[:, 2 : 2 * L + 2 : 2] == 0.0)

    # Discontinuity mask must be non-empty and not degenerate (both True and False present)
    assert mask_key in latents
    disc = latents[mask_key]
    assert disc.shape == (B, L)
    assert disc.dtype == torch.bool
    n_true = int(disc.sum().item())
    n_total = B * L
    assert 0 < n_true < n_total, f"Degenerate {mask_key}: {n_true}/{n_total}"

    # Determinism check
    batch2 = task.sample(batch_size=B, length=L, seed=2025)
    assert torch.equal(batch.inputs, batch2.inputs)
    assert torch.equal(batch.targets, batch2.targets)


def test_pooled_billiards_and_friction_sampling():
    for task in (
        ElasticBilliardsTask(aux_points=32, pool_size=12, pool_length=24),
        StickSlipFrictionTask(aux_points=32, pool_size=12, pool_length=24),
    ):
        b1 = task.sample(batch_size=6, length=12, seed=77)
        b2 = task.sample(batch_size=6, length=12, seed=77)
        assert b1.inputs.shape == (6, 25, task.input_dim)
        assert b1.targets.shape == (6, 25, task.output_dim)
        assert torch.isfinite(b1.inputs).all()
        assert torch.isfinite(b1.targets).all()
        assert torch.equal(b1.inputs, b2.inputs)
        assert torch.equal(b1.targets, b2.targets)


def test_evaluate_discontinuity_profile_looped_and_linear():
    task = ElasticBilliardsTask(aux_points=64)
    backbone = _DummyFrozenBackbone(hidden_dim=32)

    linear_model = LinearTransferModel(
        backbone=backbone,
        input_dim=task.input_dim,
        output_dim=task.output_dim,
        loss_kind="mse",
        init_seed=3,
    )
    looped_model = LoopedCrystalModel(
        backbone=backbone,
        input_dim=task.input_dim,
        output_dim=task.output_dim,
        loss_kind="mse",
        n_loops=2,
        init_seed=3,
    )

    for model in (linear_model, looped_model):
        prof = evaluate_discontinuity_profile(
            model=model,
            task=task,
            length=32,
            n_episodes=16,
            device="cpu",
            seed=13002,
            batch_size=8,
        )
        assert prof["overall_mse"] > 0.0
        assert prof["discontinuity_mse"] is not None and prof["discontinuity_mse"] > 0.0
        assert prof["smooth_interior_mse"] is not None and prof["smooth_interior_mse"] > 0.0
        assert prof["gibbs_ratio"] is not None and prof["gibbs_ratio"] > 0.0
        assert 0.0 < prof["discontinuity_frac"] < 1.0


# ---------------------------------------------------------------------------
# End-to-End --dry + --resume Smoke Test
# ---------------------------------------------------------------------------

def test_exp13_runner_dry_and_resume_end_to_end(tmp_path: Path):
    out_dir = tmp_path / "exp13_dry"
    rc = exp13_main(
        [
            "--out-dir",
            str(out_dir),
            "--device",
            "cpu",
            "--dtype",
            "float32",
            "--phases",
            "13a",
            "13b",
            "--dry",
        ]
    )
    assert rc == 0

    summary_path = out_dir / "summary.json"
    assert summary_path.is_file()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    # Phase 13A: 3 models * 2 K values (dry) * 4 tasks = 24 JSONs
    assert len(summary["phase13a"]) == 3 * 2 * 4
    # Check Lorenz lobe metrics exist on p2 runs
    p2_entry = summary["phase13a"]["looped_qwen3_30b_attn_only_K2_p2"]
    assert p2_entry["lorenz_lobes"] is not None
    assert "bounded_frac" in p2_entry["lorenz_lobes"]

    # Phase 13B: 5 models * 4 tasks = 20 JSONs
    assert len(summary["phase13b"]) == 5 * 4
    billiards_entry = summary["phase13b"]["tropical_qwen3_30b_attn_only_t1_billiards"]
    assert billiards_entry["discontinuity_profile"]["gibbs_ratio"] is not None

    # Verify --resume skips cleanly without error
    rc2 = exp13_main(
        [
            "--out-dir",
            str(out_dir),
            "--device",
            "cpu",
            "--dtype",
            "float32",
            "--phases",
            "13a",
            "13b",
            "--dry",
            "--resume",
        ]
    )
    assert rc2 == 0
