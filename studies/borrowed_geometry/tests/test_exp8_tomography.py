"""CPU unit tests for Experiment 8 Cross-World SVD Tomography & Sufficient Statistics."""
from __future__ import annotations

import math
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import pytest
import torch
import torch.nn as nn

from studies.borrowed_geometry.lib.backbones import RoPETransformer
from studies.borrowed_geometry.lib.exp8_tomography import (
    _compute_r95_metrics,
    compute_roy_vetterli_erank,
    compute_sufficient_statistics_targets,
    evaluate_truncated_svd_stitch_curve,
    run_sufficient_stats_tomography,
    truncated_svd_map,
)
from studies.borrowed_geometry.lib.physics_tasks import HaarLorenz63Task
from studies.borrowed_geometry.lib.tasks import (
    InContextLDSTask,
    InContextLinearRegressionTask,
    TaskBatch,
)
from studies.borrowed_geometry.lib.transfer import LinearTransferModel


# ---------------------------------------------------------------------------
# 1. truncated_svd_map tests
# ---------------------------------------------------------------------------

def test_truncated_svd_map_full_rank_reconstruction_and_mean_preservation() -> None:
    gen = torch.Generator().manual_seed(123)
    H_dst, H_src = 24, 32
    S = torch.randn(H_dst, H_src, generator=gen, dtype=torch.float64)
    mu_src = torch.randn(H_src, generator=gen, dtype=torch.float64)
    mu_dst = torch.randn(H_dst, generator=gen, dtype=torch.float64)

    # Full rank: exact reconstruction of S and exact mean preservation
    S_full, b_full = truncated_svd_map(S, mu_src, mu_dst, rank=min(H_dst, H_src))
    assert S_full.dtype == torch.float64
    assert torch.allclose(S_full, S, atol=1e-12, rtol=1e-12)
    assert torch.allclose(S_full @ mu_src + b_full, mu_dst, atol=1e-12, rtol=1e-12)

    # Low rank: exact rank <= r and exact mean preservation
    for r in (1, 4, 8, 16):
        S_r, b_r = truncated_svd_map(S, mu_src, mu_dst, rank=r)
        assert S_r.shape == (H_dst, H_src)
        assert b_r.shape == (H_dst,)
        sv = torch.linalg.svdvals(S_r)
        assert torch.allclose(sv[r:], torch.zeros_like(sv[r:]), atol=1e-12)
        assert torch.allclose(S_r @ mu_src + b_r, mu_dst, atol=1e-12, rtol=1e-12)

    # fp32 input preserves fp32 output dtype and mean preservation
    S32 = S.float()
    S_r32, b_r32 = truncated_svd_map(S32, mu_src.float(), mu_dst.float(), rank=6)
    assert S_r32.dtype == torch.float32
    assert b_r32.dtype == torch.float32
    assert torch.allclose(S_r32 @ mu_src.float() + b_r32, mu_dst.float(), atol=1e-5)


def test_truncated_svd_map_invalid_inputs_fail_loud() -> None:
    S = torch.randn(8, 10)
    mu_src = torch.randn(10)
    mu_dst = torch.randn(8)
    with pytest.raises(ValueError):
        truncated_svd_map(S, mu_src, mu_dst, rank=0)
    with pytest.raises(ValueError):
        truncated_svd_map(S, torch.randn(9), mu_dst, rank=4)
    S_nan = S.clone()
    S_nan[0, 0] = float("nan")
    with pytest.raises(ValueError):
        truncated_svd_map(S_nan, mu_src, mu_dst, rank=4)


# ---------------------------------------------------------------------------
# 2. compute_roy_vetterli_erank tests
# ---------------------------------------------------------------------------

def test_compute_roy_vetterli_erank_exact_on_rank_k_projection() -> None:
    gen = torch.Generator().manual_seed(456)
    H = 32
    Q, _ = torch.linalg.qr(torch.randn(H, H, generator=gen, dtype=torch.float64))

    for k in (1, 3, 8, 16, 32):
        # Orthogonal projection matrix of exact rank k has k singular values == 1 and H-k == 0
        P_k = Q[:, :k] @ Q[:, :k].T
        sv = torch.linalg.svdvals(P_k)
        erank = compute_roy_vetterli_erank(sv)
        assert math.isclose(erank, float(k), rel_tol=1e-11, abs_tol=1e-11)

    # Scale invariance: scaling singular values by any c > 0 preserves erank
    sv_raw = torch.tensor([5.0, 2.5, 1.0, 0.25, 0.0, 0.0], dtype=torch.float64)
    assert math.isclose(
        compute_roy_vetterli_erank(sv_raw),
        compute_roy_vetterli_erank(sv_raw * 37.0),
        rel_tol=1e-12,
    )


def test_compute_roy_vetterli_erank_fails_on_degenerate() -> None:
    with pytest.raises(ValueError):
        compute_roy_vetterli_erank(torch.zeros(5))
    with pytest.raises(ValueError):
        compute_roy_vetterli_erank(torch.tensor([1.0, -0.5, 0.2]))


# ---------------------------------------------------------------------------
# 3. compute_sufficient_statistics_targets strict causality & accuracy tests
# ---------------------------------------------------------------------------

def test_sufficient_stats_c1a_shapes_bayes_exact_and_strict_causality() -> None:
    task = InContextLinearRegressionTask(d=8, noise_std=0.1)
    L = 16
    batch = task.sample(batch_size=6, length=L, seed=7001)
    targets = compute_sufficient_statistics_targets("c1a", batch, {"noise_std": 0.1}, length=L)

    T_sel = L - L // 2
    assert set(targets.keys()) == {"query_x", "lag1_pair", "hebbian", "gram_vech", "bayes_w", "bayes_pred"}
    assert targets["query_x"].shape == (6, T_sel, 8)
    assert targets["lag1_pair"].shape == (6, T_sel, 9)
    assert targets["hebbian"].shape == (6, T_sel, 8)
    assert targets["gram_vech"].shape == (6, T_sel, 36)
    assert targets["bayes_w"].shape == (6, T_sel, 8)
    assert targets["bayes_pred"].shape == (6, T_sel, 1)

    # Verify exact manual formula for bayes_w, hebbian, gram_vech, bayes_pred at t = L // 2 + 2
    t_abs = L // 2 + 2
    t_rel = t_abs - L // 2
    xs = batch.inputs[:, 1 : 2 * L + 1 : 2, :8].double()
    ys = batch.inputs[:, 2 : 2 * L + 2 : 2, 8].double()
    x_past = xs[0, :t_abs]  # [t_abs, 8]
    y_past = ys[0, :t_abs]  # [t_abs]
    expected_hebb = (y_past.unsqueeze(-1) * x_past).mean(dim=0)
    expected_gram = (x_past.T @ x_past) / float(t_abs)
    expected_w = torch.linalg.solve(
        x_past.T @ x_past + (0.1 ** 2) * 8.0 * torch.eye(8, dtype=torch.float64),
        (y_past.unsqueeze(-1) * x_past).sum(dim=0),
    )
    expected_pred = torch.dot(xs[0, t_abs], expected_w)

    assert torch.allclose(targets["hebbian"][0, t_rel], expected_hebb, atol=1e-12)
    assert torch.allclose(targets["gram_vech"][0, t_rel].norm(), expected_gram.norm(), atol=1e-12)
    assert torch.allclose(targets["bayes_w"][0, t_rel], expected_w, atol=1e-12)
    assert torch.allclose(targets["bayes_pred"][0, t_rel, 0], expected_pred, atol=1e-12)

    # STRICT CAUSALITY: Perturbing (x_t, y_t) at step t_abs MUST NOT change lag1_pair, hebbian, gram_vech, or bayes_w at step t_abs!
    inp_pert = batch.inputs.clone()
    tgt_pert = batch.targets.clone()
    inp_pert[:, 2 * t_abs + 1, :8] += 100.0
    inp_pert[:, 2 * t_abs + 2, 8] += 100.0
    tgt_pert[:, 2 * t_abs + 1, :] += 100.0
    batch_pert = TaskBatch(inputs=inp_pert, targets=tgt_pert, mask=batch.mask, length=L)
    targets_pert = compute_sufficient_statistics_targets("c1a", batch_pert, {"noise_std": 0.1}, length=L)

    for stat in ("lag1_pair", "hebbian", "gram_vech", "bayes_w"):
        assert torch.equal(targets[stat][:, t_rel], targets_pert[stat][:, t_rel]), f"Causality leak in c1a:{stat}"
    # query_x and bayes_pred at t_abs depend on x_t, so they should change; steps < t_abs must be untouched
    assert not torch.allclose(targets["query_x"][:, t_rel], targets_pert["query_x"][:, t_rel])
    assert torch.equal(targets["query_x"][:, :t_rel], targets_pert["query_x"][:, :t_rel])
    assert torch.equal(targets["bayes_pred"][:, :t_rel], targets_pert["bayes_pred"][:, :t_rel])


def test_sufficient_stats_c2_shapes_and_strict_causality() -> None:
    task = InContextLDSTask(d=6, rho=0.98)
    L = 16
    batch = task.sample(batch_size=5, length=L, seed=7002)
    targets = compute_sufficient_statistics_targets("c2", batch, None, length=L)

    T_sel = L - L // 2
    assert set(targets.keys()) == {"query_x", "lag1_x", "hebbian", "gram_vech"}
    assert targets["query_x"].shape == (5, T_sel, 6)
    assert targets["lag1_x"].shape == (5, T_sel, 6)
    assert targets["hebbian"].shape == (5, T_sel, 36)
    assert targets["gram_vech"].shape == (5, T_sel, 21)

    t_abs = L // 2 + 2
    t_rel = t_abs - L // 2

    # Perturbing x_t (input at step t_abs) must NOT change lag1_x or gram_vech at step t_abs,
    # nor ANY statistic at earlier steps < t_abs.
    inp_pert_t = batch.inputs.clone()
    inp_pert_t[:, t_abs + 1, :6] += 50.0
    batch_pert_t = TaskBatch(inputs=inp_pert_t, targets=batch.targets, mask=batch.mask, length=L)
    targets_pert_t = compute_sufficient_statistics_targets("c2", batch_pert_t, None, length=L)

    assert torch.equal(targets["lag1_x"][:, t_rel], targets_pert_t["lag1_x"][:, t_rel])
    assert torch.equal(targets["gram_vech"][:, t_rel], targets_pert_t["gram_vech"][:, t_rel])
    for stat in targets:
        assert torch.equal(targets[stat][:, :t_rel], targets_pert_t[stat][:, :t_rel])

    # Perturbing future state x_{t+1} (and target at step t_abs) must NOT change ANY stat at step t_abs!
    inp_pert_fut = batch.inputs.clone()
    tgt_pert_fut = batch.targets.clone()
    inp_pert_fut[:, t_abs + 2 :, :6] += 50.0
    tgt_pert_fut[:, t_abs + 1 :, :] += 50.0
    batch_pert_fut = TaskBatch(inputs=inp_pert_fut, targets=tgt_pert_fut, mask=batch.mask, length=L)
    targets_pert_fut = compute_sufficient_statistics_targets("c2", batch_pert_fut, None, length=L)

    for stat in targets:
        assert torch.equal(targets[stat][:, : t_rel + 1], targets_pert_fut[stat][:, : t_rel + 1]), (
            f"Future causality leak in c2:{stat}"
        )


def test_sufficient_stats_p2_shapes_and_strict_causality() -> None:
    task = HaarLorenz63Task(noise_std=0.05)
    L = 16
    batch, latents = task.sample_with_latents(batch_size=4, length=L, seed=7003)
    targets = compute_sufficient_statistics_targets("p2", batch, latents, length=L)

    T_sel = L - L // 2
    assert set(targets.keys()) == {"query_x", "query_quad", "lag1_pair", "hebbian", "gram_vech"}
    assert targets["query_x"].shape == (4, T_sel, 3)
    assert targets["query_quad"].shape == (4, T_sel, 6)
    assert targets["lag1_pair"].shape == (4, T_sel, 6)
    assert targets["hebbian"].shape == (4, T_sel, 9)
    assert targets["gram_vech"].shape == (4, T_sel, 6)

    # STRICT CAUSALITY: Perturbing (x_t, y_t) at step t_abs must NOT change lag1_pair, hebbian, or gram_vech at step t_abs!
    t_abs = L // 2 + 2
    t_rel = t_abs - L // 2
    inp_pert = batch.inputs.clone()
    tgt_pert = batch.targets.clone()
    inp_pert[:, 2 * t_abs + 1, :3] += 75.0
    inp_pert[:, 2 * t_abs + 2, 3:6] += 75.0
    tgt_pert[:, 2 * t_abs + 1, :] += 75.0
    batch_pert = TaskBatch(inputs=inp_pert, targets=tgt_pert, mask=batch.mask, length=L)
    targets_pert = compute_sufficient_statistics_targets("p2", batch_pert, latents, length=L)

    for stat in ("lag1_pair", "hebbian", "gram_vech"):
        assert torch.equal(targets[stat][:, t_rel], targets_pert[stat][:, t_rel]), f"Causality leak in p2:{stat}"
    assert not torch.allclose(targets["query_x"][:, t_rel], targets_pert["query_x"][:, t_rel])
    assert not torch.allclose(targets["query_quad"][:, t_rel], targets_pert["query_quad"][:, t_rel])
    assert torch.equal(targets["query_x"][:, :t_rel], targets_pert["query_x"][:, :t_rel])
    assert torch.equal(targets["query_quad"][:, :t_rel], targets_pert["query_quad"][:, :t_rel])


# ---------------------------------------------------------------------------
# 4. run_sufficient_stats_tomography planted-signal test
# ---------------------------------------------------------------------------

def test_tomography_planted_signal_in_top_r_stitched() -> None:
    gen = torch.Generator().manual_seed(8802)
    H_dst, H_src = 64, 64
    r_sub = 8
    n_episodes = 48
    t_sel = 16
    N = n_episodes * t_sel

    # Construct S with known top-8 left singular vectors U_sig
    Q_full, _ = torch.linalg.qr(torch.randn(H_dst, H_dst, generator=gen, dtype=torch.float64))
    V_full, _ = torch.linalg.qr(torch.randn(H_src, H_src, generator=gen, dtype=torch.float64))
    sigmas = torch.cat([
        torch.linspace(10.0, 5.0, r_sub, dtype=torch.float64),
        torch.linspace(0.5, 0.05, H_dst - r_sub, dtype=torch.float64),
    ])
    S = (Q_full * sigmas.unsqueeze(0)) @ V_full.T

    # Isotropic hidden states Z_dst_mid in R^{H_dst}
    Z_dst_mid = torch.randn(N, H_dst, generator=gen, dtype=torch.float64)
    episode_ids = torch.arange(n_episodes).repeat_interleave(t_sel)

    # Planted signal lives STRICTLY in U[:, :8] (exact coordinates Z @ U[:, :8])
    U_sig = Q_full[:, :r_sub]
    W_plant = torch.randn(r_sub, 4, generator=gen, dtype=torch.float64)
    y_planted = (Z_dst_mid @ U_sig) @ W_plant

    # Also plant an orthogonal signal living STRICTLY in U[:, r_sub:] to test complement sensitivity
    U_orth = Q_full[:, r_sub : r_sub + 4]
    W_orth = torch.randn(4, 3, generator=gen, dtype=torch.float64)
    y_orth = (Z_dst_mid @ U_orth) @ W_orth

    res = run_sufficient_stats_tomography(
        S=S,
        Z_dst_mid=Z_dst_mid,
        episode_ids=episode_ids,
        targets={"planted_in_top8": y_planted, "planted_in_orth": y_orth},
        r_sub=r_sub,
        n_rand_draws=5,
        seed=8802,
    )

    s_top = res["summary"]["planted_in_top8"]
    assert s_top["top_r_stitched"] > 0.999, f"Expected R^2 > 0.999 in top_r_stitched, got {s_top}"
    assert abs(s_top["orth_complement"]) < 0.05, f"Expected R^2 ~ 0 in orth_complement, got {s_top}"
    assert s_top["random_haar_r_mean"] < 0.35, f"Expected much lower R^2 in random_haar_r, got {s_top}"
    assert len(res["subspaces"]["random_haar_r"]["planted_in_top8"]["r2_draws"]) == 5

    # Complement target should show the exact mirror pattern
    s_orth = res["summary"]["planted_in_orth"]
    assert abs(s_orth["top_r_stitched"]) < 0.05
    assert s_orth["orth_complement"] > 0.999


# ---------------------------------------------------------------------------
# 5. evaluate_truncated_svd_stitch_curve end-to-end smoke & r_95 tests
# ---------------------------------------------------------------------------

def test_r95_log_interpolation_exact() -> None:
    ranks = [4, 8, 16, 32]
    ratios = [0.50, 0.90, 1.00, 1.00]
    r95, r95_interp = _compute_r95_metrics(ranks, ratios, threshold=0.95)
    assert r95 == 16
    # Halfway between 0.90 (r=8) and 1.00 (r=16) in log space -> sqrt(8 * 16) = sqrt(128)
    assert r95_interp is not None
    assert math.isclose(r95_interp, math.sqrt(8.0 * 16.0), rel_tol=1e-9)


def test_evaluate_truncated_svd_stitch_curve_end_to_end() -> None:
    torch.manual_seed(42)
    task = InContextLinearRegressionTask(d=4, noise_std=0.1)
    bb_a = RoPETransformer(hidden_dim=16, num_layers=2, n_heads=2, intermediate_dim=32, init_seed=42)
    bb_b = RoPETransformer(hidden_dim=16, num_layers=2, n_heads=2, intermediate_dim=32, init_seed=43)
    model_a = LinearTransferModel(bb_a, input_dim=task.input_dim, output_dim=task.output_dim, loss_kind="mse")
    model_b = LinearTransferModel(bb_b, input_dim=task.input_dim, output_dim=task.output_dim, loss_kind="mse")

    # Identity stitch between model_a and itself has full rank 16 and exact match at rank=16
    S = torch.eye(16, dtype=torch.float32)
    b = torch.zeros(16, dtype=torch.float32)
    mu = torch.zeros(16, dtype=torch.float32)

    res = evaluate_truncated_svd_stitch_curve(
        model_a=model_a,
        model_b=model_a,
        split_a=1,
        split_b=1,
        S=S,
        b=b,
        mu_src=mu,
        mu_dst=mu,
        task=task,
        ranks=(4, 8, 16),
        test_length=8,
        n_test=16,
        batch_size=8,
        device="cpu",
        seed=8801,
    )
    assert math.isclose(res["erank"], 16.0, rel_tol=1e-6)
    assert len(res["top_32_singular_values"]) == 16
    assert res["ranks"] == [4, 8, 16]
    # At rank 16 (full rank) with identity map on model_a -> model_a, stitched MSE == intact_a == full_stitched_mse
    assert math.isclose(res["full_stitched_mse"], res["intact_a"], rel_tol=1e-5, abs_tol=1e-6)
    assert math.isclose(res["by_rank"]["16"]["stitched_mse"], res["full_stitched_mse"], rel_tol=1e-5, abs_tol=1e-6)

    # Also test cross-model call executes cleanly
    S_ab = torch.randn(16, 16) * 0.1
    b_ab = torch.zeros(16)
    res_ab = evaluate_truncated_svd_stitch_curve(
        model_a=model_a,
        model_b=model_b,
        split_a=1,
        split_b=1,
        S=S_ab,
        b=b_ab,
        mu_src=mu,
        mu_dst=mu,
        task=task,
        ranks=(4, 8, 16),
        test_length=8,
        n_test=16,
        batch_size=8,
        device="cpu",
        seed=8801,
    )
    assert len(res_ab["stitched_mse"]) == 3
    assert math.isfinite(res_ab["erank"])
