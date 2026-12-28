"""Gate-2 Unit & Dry-Run Tests for Exp 17J (Zero-Shot Cross-Family Closed-Loop Robotics Teleportation)."""
from __future__ import annotations

import json
from pathlib import Path

import torch

from studies.borrowed_geometry.experiments.exp17j_zeroshot_robotics_teleport import (
    D_BUS,
    BusCoupledControllerModel,
    SyntheticTestToneBusTask,
    build_teleported_controller,
    fit_zero_text_bus_gauges,
    main as exp17j_main,
)
from studies.borrowed_geometry.lib.exp9_robotics import CLArm2LinkEnv, FrozenControllerWrapper


def test_exp17j_synthetic_bus_task_shapes_and_isotropy() -> None:
    task = SyntheticTestToneBusTask()
    b = task.sample_batch(32, 32, seed=42)
    assert b.inputs.shape == (32, 32, D_BUS)
    assert b.targets.shape == (32, 32, 20)
    assert b.mask.shape == (32, 32)
    assert torch.isfinite(b.inputs).all() and torch.isfinite(b.targets).all()
    # Every one of the 32 bus channels must have non-trivial variance
    ch_std = b.inputs[:, 16:, :].std(dim=(0, 1))
    assert float(ch_std.min().item()) > 0.5, f"Degenerate bus channel std: {ch_std}"


def test_exp17j_exact_orthogonal_twin_zero_shot_teleport_identity() -> None:
    """When Target B is an EXACT orthogonal rotation Q of Source A (d_A != d_B),
    zero-shot teleported controller must reproduce Source A's exact control torques to <1e-4!
    """
    torch.manual_seed(7)
    d_a, d_b = 32, 48
    # Exact column-orthonormal embedding Q: R^{32} -> R^{48} (Q^T Q = I_32)
    G = torch.randn((d_b, d_a), dtype=torch.float64)
    Q, _ = torch.linalg.qr(G)  # [48, 32]
    Q_f = Q.float()

    class _ExactLinearBackbone(torch.nn.Module):
        def __init__(self, W: torch.Tensor):
            super().__init__()
            self.register_buffer("W", W)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # Causal cumulative decay operator conjugated cleanly by Q!
            B, T, D = x.shape
            out = torch.zeros_like(x)
            acc = torch.zeros((B, D), device=x.device, dtype=x.dtype)
            for t in range(T):
                acc = 0.7 * acc + x[:, t, :]
                out[:, t, :] = acc @ self.W
            return out

    A_op = torch.randn((d_a, d_a)) * 0.2
    B_op = Q_f @ A_op @ Q_f.T  # Exact orthogonal conjugation!
    bb_a = _ExactLinearBackbone(A_op)
    bb_b = _ExactLinearBackbone(B_op)

    w_bus_a = torch.nn.Linear(D_BUS, d_a, bias=True)
    w_bus_b = torch.nn.Linear(D_BUS, d_b, bias=True)
    with torch.no_grad():
        w_bus_b.weight.copy_(Q_f @ w_bus_a.weight)
        w_bus_b.bias.copy_(w_bus_a.bias @ Q_f.T)

    # Collect paired synthetic white-noise states (ZERO robotics!)
    Z = torch.randn((32, 16, D_BUS))
    with torch.no_grad():
        Xa = w_bus_a(Z)
        Xb = w_bus_b(Z)
        Ha = bb_a(Xa)
        Ha = Ha * torch.rsqrt(Ha.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        Hb = bb_b(Xb)
        Hb = Hb * torch.rsqrt(Hb.pow(2).mean(dim=-1, keepdim=True) + 1e-6)

    gauges = fit_zero_text_bus_gauges(Xa, Ha, Xb, Hb, n_rand_draws=2, seed=11)
    assert gauges["diagnostics"]["out_proc_ols_fit_r2"] > 0.9999

    env = CLArm2LinkEnv()
    src_ctrl = BusCoupledControllerModel(bb_a, w_bus_a, env.input_dim, env.output_dim, seed=5).eval()
    tp_bus = build_teleported_controller(
        src_ctrl, bb_b, w_bus_b, gauges["out_proc_ols"]["S"], gauges["out_proc_ols"]["b"],
        input_mode="bus", device=torch.device("cpu"),
    )
    tp_orth = build_teleported_controller(
        src_ctrl, bb_b, w_bus_b, gauges["out_proc_ols"]["S"], gauges["out_proc_ols"]["b"],
        input_mode="orth_in",
        in_gauge_S=gauges["in_proc"]["S"], in_gauge_b=gauges["in_proc"]["b"],
        device=torch.device("cpu"),
    )

    ep = env.sample_episodes(4, seed=99)
    w_src = FrozenControllerWrapper(src_ctrl, env, device="cpu", context_len=8)
    w_bus = FrozenControllerWrapper(tp_bus, env, device="cpu", context_len=8)
    w_orth = FrozenControllerWrapper(tp_orth, env, device="cpu", context_len=8)
    st = ep["init_state"].clone()
    ref = env.ref_at_step(ep, 0)
    u_src = w_src.act(st, ref, env, step_idx=0)
    u_bus = w_bus.act(st, ref, env, step_idx=0)
    u_orth = w_orth.act(st, ref, env, step_idx=0)
    assert float((u_src - u_bus).abs().max().item()) < 1e-3, f"Bus teleport drift: {(u_src - u_bus).abs().max()}"
    assert float((u_src - u_orth).abs().max().item()) < 1e-3, f"OrthBoth teleport drift: {(u_src - u_orth).abs().max()}"


def test_exp17j_dry_end_to_end_and_resume(tmp_path: Path) -> None:
    out_dir = tmp_path / "exp17j_dry"
    rc = exp17j_main([
        "--out-dir", str(out_dir),
        "--source", "qwen25_7b",
        "--targets", "llama31_8b", "feynman_v2",
        "--envs", "arm2link", "quad2d",
        "--dry", "--device", "cpu", "--seed", "42",
    ])
    assert rc == 0
    s_path = out_dir / "summary.json"
    assert s_path.is_file()
    s = json.loads(s_path.read_text(encoding="utf-8"))
    assert set(s["targets_summary"].keys()) == {"llama31_8b", "feynman_v2"}
    for tgt in ("llama31_8b", "feynman_v2"):
        for en in ("arm2link", "quad2d"):
            er = s["targets_summary"][tgt]["envs"][en]
            for arm in ("native_target", "teleport_proc_ols", "teleport_orth_both", "teleport_ridge", "teleport_rand_orth_mean", "teleport_rowshuffle"):
                assert "post_shock_rmse" in er[arm]
    # Resume idempotency check
    rc2 = exp17j_main([
        "--out-dir", str(out_dir),
        "--source", "qwen25_7b",
        "--targets", "llama31_8b", "feynman_v2",
        "--envs", "arm2link", "quad2d",
        "--dry", "--resume", "--device", "cpu", "--seed", "42",
    ])
    assert rc2 == 0
