"""Fast CPU unit tests for Exp 9B closed-loop robotics (CLArm2LinkEnv & CLQuad2DEnv)."""
from __future__ import annotations

import json
import math

import pytest
import torch
import torch.nn as nn

from studies.borrowed_geometry.lib.exp9_robotics import (
    CLArm2LinkEnv,
    CLQuad2DEnv,
    ForgettingFactorRLSController,
    FrozenControllerWrapper,
    NominalPDController,
    OnlineRLSController,
    OracleController,
    evaluate_closed_loop_controller,
    export_demo_trajectories,
    train_closed_loop_dagger,
)
from studies.borrowed_geometry.lib.transfer import LinearTransferModel


class _TinyFrozenBackbone(nn.Module):
    """Tiny 2-layer causal Transformer backbone (H=16, 2L) with strictly frozen weights."""

    def __init__(self, hidden_dim: int = 16, num_layers: int = 2, nhead: int = 2):
        super().__init__()
        self.hidden_dim = hidden_dim
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=nhead,
            dim_feedforward=hidden_dim * 2,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

    def forward(self, h: torch.Tensor, position_ids: torch.Tensor | None = None) -> torch.Tensor:
        T = h.shape[1]
        mask = torch.triu(torch.full((T, T), float("-inf"), device=h.device, dtype=h.dtype), diagonal=1)
        return self.encoder(h, mask=mask)


@pytest.mark.parametrize("env_cls", [CLArm2LinkEnv, CLQuad2DEnv])
def test_env_rk4_deterministic_finite_and_oracle_tracks(env_cls):
    env = env_cls()
    oracle = OracleController()

    m1 = evaluate_closed_loop_controller(oracle, env, n_episodes=16, seed=1234)
    m2 = evaluate_closed_loop_controller(oracle, env, n_episodes=16, seed=1234)

    for k in ("pre_shock_rmse", "post_shock_rmse", "peak_overshoot", "settling_steps", "crash_rate", "torque_mse_post"):
        assert math.isfinite(m1[k]), f"Non-finite {k} on {env.name}: {m1[k]}"
        assert m1[k] == pytest.approx(m2[k], abs=1e-12), f"Non-deterministic {k} on {env.name}"

    assert m1["crash_rate"] == 0.0, f"Oracle crashed on {env.name}: {m1}"
    assert m1["pre_shock_rmse"] < 0.05, f"Oracle pre_shock_rmse too high on {env.name}: {m1}"
    assert m1["post_shock_rmse"] < 0.05, f"Oracle post_shock_rmse too high on {env.name}: {m1}"
    assert m1["torque_mse_post"] == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("env_cls", [CLArm2LinkEnv, CLQuad2DEnv])
def test_nominal_pd_degrades_and_forgetting_rls_beats_pd(env_cls):
    env = env_cls()
    pd_ctrl = NominalPDController()
    rls_stat = OnlineRLSController()
    rls_ff = ForgettingFactorRLSController(lam=0.92)

    m_pd = evaluate_closed_loop_controller(pd_ctrl, env, n_episodes=24, seed=4321)
    m_stat = evaluate_closed_loop_controller(rls_stat, env, n_episodes=24, seed=4321)
    m_ff = evaluate_closed_loop_controller(rls_ff, env, n_episodes=24, seed=4321)

    for metrics in (m_pd, m_stat, m_ff):
        for k, v in metrics.items():
            assert math.isfinite(v), f"Non-finite {k}: {v}"

    # Nominal PD degrades sharply after shock
    assert m_pd["post_shock_rmse"] > 1.5 * m_pd["pre_shock_rmse"], (
        f"Expected NominalPD post-shock degradation on {env.name}, got {m_pd}"
    )

    # Forgetting-factor RLS with covariance reset beats NominalPD post-shock
    assert m_ff["post_shock_rmse"] < m_pd["post_shock_rmse"], (
        f"Expected ForgettingFactorRLS to beat NominalPD on {env.name}: ff={m_ff}, pd={m_pd}"
    )
    assert m_ff["crash_rate"] <= m_pd["crash_rate"]


@pytest.mark.parametrize("env_cls", [CLArm2LinkEnv, CLQuad2DEnv])
def test_dagger_smoke_zero_backbone_grads_and_demo_export(env_cls):
    torch.manual_seed(7)
    env = env_cls()
    backbone = _TinyFrozenBackbone(hidden_dim=16, num_layers=2, nhead=2)
    backbone_before = [p.detach().clone() for p in backbone.parameters()]

    model = LinearTransferModel(
        backbone=backbone,
        input_dim=env.input_dim,
        output_dim=env.output_dim,
        init_seed=7,
        loss_kind="mse",
    )

    result = train_closed_loop_dagger(
        model,
        env,
        device="cpu",
        n_rounds=2,
        init_steps=40,
        dagger_steps=20,
        batch_size=16,
        n_rollout_eps=8,
        lr=3e-3,
        seed=42,
        verbose=False,
    )

    # Verify 0 gradients and zero weight change on strictly frozen backbone
    for p, p0 in zip(model.backbone.parameters(), backbone_before):
        assert not p.requires_grad
        assert p.grad is None
        assert torch.equal(p.detach(), p0)

    # Verify finite loss decrease in warm-start and final DAgger round
    assert math.isfinite(result["initial_loss"])
    assert math.isfinite(result["final_loss"])
    assert len(result["round_losses"]) == 3  # round 0 + 2 DAgger rounds
    r0 = result["round_losses"][0]
    r_last = result["round_losses"][-1]
    assert r0["end_loss"] < r0["start_loss"], (
        f"Expected warm-start loss decrease on {env.name}: {r0['start_loss']} -> {r0['end_loss']}"
    )
    assert r_last["end_loss"] < r_last["start_loss"], (
        f"Expected DAgger round loss decrease on {env.name}: {r_last['start_loss']} -> {r_last['end_loss']}"
    )

    # Evaluate FrozenControllerWrapper
    wrapper = FrozenControllerWrapper(model, env, device="cpu", context_len=32)
    eval_m = evaluate_closed_loop_controller(wrapper, env, n_episodes=8, seed=9901)
    for k in ("pre_shock_rmse", "post_shock_rmse", "peak_overshoot", "settling_steps", "crash_rate", "torque_mse_post"):
        assert k in eval_m and math.isfinite(eval_m[k])

    # Export compact demo trajectories JSON (< 50 KB)
    demo = export_demo_trajectories(
        {
            "nominal_pd": NominalPDController(),
            "rls_ff": ForgettingFactorRLSController(lam=0.92),
            "frozen_llm": wrapper,
            "oracle": OracleController(),
        },
        env,
        seed=9999,
    )
    raw_json = json.dumps(demo, separators=(",", ":"))
    assert len(raw_json.encode("utf-8")) < 50_000, (
        f"Demo JSON too large for {env.name}: {len(raw_json.encode('utf-8'))} bytes"
    )
    assert demo["env_name"] == env.name
    assert demo["T"] == 160
    assert len(demo["episodes"]) == 2
    for ep in demo["episodes"]:
        assert 60 <= ep["t_shock"] <= 90
        for name in ("nominal_pd", "rls_ff", "frozen_llm", "oracle"):
            assert len(ep["controllers"][name]["states"]) == 160
            assert len(ep["controllers"][name]["err"]) == 160
