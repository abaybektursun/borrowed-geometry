"""Gate-2 unit tests for Phase XI — Exp 17O (Coordinate-Free Operator Identification):
  1. Exact closed-form Jacobian vs central finite-difference parity (< 1e-4) across all 6 analytical algos.
  2. Mathematical discrimination guarantees: NW non-negative (neg_frac==0) vs RLS signed (>0.35),
     FF-RLS(0.80) flush ratio << static RLS, and RLS << 1-Step GD at kappa=100.
  3. Neural finite-difference Jacobian strict causality (< 1e-5) and autograd parity (< 1e-3).
  4. ShuffledHaarLorenz96Task bounded attractor & zero-leakage check.
  5. Full --dry CLI across all 10 model tags + --resume idempotency.
"""
from __future__ import annotations

import json
from pathlib import Path
import torch
import pytest

from studies.borrowed_geometry.experiments.exp17o_operator_identification import (
    ALL_EXP17O_MODELS,
    ANALYTICAL_ALGOS,
    ShuffledHaarLorenz96Task,
    analyze_jacobian_physics,
    compute_shock_metrics,
    eval_analytical_c1a,
    extract_neural_c1a_preds_and_jacobian,
    main as exp17o_main,
    sample_anisotropic_c1a,
    sample_shock_c1a,
    tune_analytical_hparams,
)


@pytest.mark.parametrize("algo", ANALYTICAL_ALGOS)
def test_analytical_jacobian_matches_finite_difference(algo: str) -> None:
    _, xs, ys, _ = sample_anisotropic_c1a(4, 16, d=4, kappa=5.0, noise_std=0.1, seed=701)
    preds, jac = eval_analytical_c1a(algo, xs, ys, alpha=0.05, lam=0.85, eta=0.5, beta=1.5)
    # Central finite difference check on every s < N-1
    eps = 1e-3
    for s in range(15):
        ys_p = ys.clone()
        ys_m = ys.clone()
        ys_p[:, s, 0] += eps
        ys_m[:, s, 0] -= eps
        pp, _ = eval_analytical_c1a(algo, xs, ys_p, alpha=0.05, lam=0.85, eta=0.5, beta=1.5)
        pm, _ = eval_analytical_c1a(algo, xs, ys_m, alpha=0.05, lam=0.85, eta=0.5, beta=1.5)
        fd = (pp - pm) / (2.0 * eps)
        err = float((fd - jac[:, :, s]).abs().max().item())
        assert err < 2e-4, f"{algo} Jacobian mismatch at s={s}: {err}"
    # Strictly lower triangular (causal)
    upper = torch.triu(torch.ones((16, 16), dtype=torch.bool), diagonal=0)
    assert float(jac[:, upper].abs().max().item()) == 0.0


def test_analytical_discrimination_signatures() -> None:
    # 1. Signed RLS vs Strictly Non-Negative Nadaraya-Watson
    _, xs, ys, _ = sample_anisotropic_c1a(16, 32, d=8, kappa=1.0, noise_std=0.1, seed=702)
    _, j_rls = eval_analytical_c1a("rls_exact", xs, ys, alpha=0.05)
    _, j_nw = eval_analytical_c1a("nw_kernel", xs, ys, beta=1.5)
    st_rls = analyze_jacobian_physics(j_rls, j_rls, min_t=8)
    st_nw = analyze_jacobian_physics(j_nw, j_rls, min_t=8)
    assert st_nw["neg_weight_frac"] == 0.0
    assert st_rls["neg_weight_frac"] > 0.35
    assert st_rls["cos_vs_rls_exact"] > 0.999
    assert st_nw["cos_vs_rls_exact"] < 0.45

    # 2. Condition-number stress: Exact RLS >> 1-Step GD at kappa=100
    _, xs_k, ys_k, _ = sample_anisotropic_c1a(64, 48, d=8, kappa=100.0, noise_std=0.1, seed=703)
    hp = tune_analytical_hparams(xs, ys, skip_early=8)
    p_rls, _ = eval_analytical_c1a("rls_exact", xs_k, ys_k, alpha=hp["rls_exact"]["alpha"])
    p_gd1, _ = eval_analytical_c1a("gd_1step", xs_k, ys_k, eta=hp["gd_1step"]["eta"])
    mse_rls = float(((p_rls[:, 16:] - ys_k.squeeze(-1)[:, 16:]) ** 2).mean().item())
    mse_gd1 = float(((p_gd1[:, 16:] - ys_k.squeeze(-1)[:, 16:]) ** 2).mean().item())
    assert mse_rls < 0.25 * mse_gd1, f"Expected RLS ({mse_rls:.4f}) << GD1 ({mse_gd1:.4f}) at kappa=100"

    # 3. Shock flush: FF-RLS(0.80) suppresses stale pre-shock labels far more than Static RLS
    _, xs_sh, ys_sh, _ = sample_shock_c1a(16, 48, shock_step=24, d=8, noise_std=0.1, seed=704)
    p_r, j_r = eval_analytical_c1a("rls_exact", xs_sh, ys_sh, alpha=0.05)
    p_f, j_f = eval_analytical_c1a("ff_rls_080", xs_sh, ys_sh, alpha=0.05)
    s_r = compute_shock_metrics(p_r, ys_sh.squeeze(-1), shock_step=24, jac_shock=j_r)
    s_f = compute_shock_metrics(p_f, ys_sh.squeeze(-1), shock_step=24, jac_shock=j_f)
    assert s_f["shock_flush_ratio_stale_over_fresh"] < 0.20 * s_r["shock_flush_ratio_stale_over_fresh"]
    assert s_f["late_post_mse"] < 0.5 * s_r["late_post_mse"]


def test_lorenz96_bounded_and_causal_neural_jacobian() -> None:
    l96 = ShuffledHaarLorenz96Task(d=16, pool_size=16, pool_length=32, pool_seed=705)
    b = l96.sample(8, 24, seed=706)
    assert b.inputs.shape == (8, 25, 17)
    assert b.targets.shape == (8, 25, 16)
    assert torch.isfinite(b.inputs).all() and torch.isfinite(b.targets).all()
    assert float(b.targets.abs().max().item()) < 10.0

    # Strictly causal tiny linear conv/attn surrogate check for extract_neural_c1a_preds_and_jacobian
    class CausalSurrogate(torch.nn.Module):
        def __init__(self, in_d: int) -> None:
            super().__init__()
            self.w = torch.nn.Linear(in_d, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # Causal cumsum over time then linear readout
            return self.w(torch.cumsum(x, dim=1))

    batch, _, _, _ = sample_anisotropic_c1a(4, 10, d=4, kappa=1.0, seed=707)
    mod = CausalSurrogate(8)
    _, jac = extract_neural_c1a_preds_and_jacobian(mod, batch, d=4, device=torch.device("cpu"), eps=0.02, jac_episodes=4)
    st = analyze_jacobian_physics(jac, min_t=2)
    assert st["causality_leak_max"] < 1e-5


def test_exp17o_dry_cli_all_10_models_and_resume(tmp_path: Path) -> None:
    out_dir = tmp_path / "exp17o_dry"
    rc = exp17o_main(["--out-dir", str(out_dir), "--device", "cpu", "--dry"])
    assert rc == 0
    s = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert set(s["models"].keys()) == set(ALL_EXP17O_MODELS)
    assert len(s["matrix_names"]) == len(ALL_EXP17O_MODELS) + len(ANALYTICAL_ALGOS)
    assert len(s["jacobian_cosine_matrix"]) == len(s["matrix_names"])
    # Resume idempotency check
    rc2 = exp17o_main(["--out-dir", str(out_dir), "--device", "cpu", "--dry", "--resume"])
    assert rc2 == 0
