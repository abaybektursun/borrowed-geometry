#!/usr/bin/env python3
"""Generate 100% real sampled task specimens for Plate XV of visual/index.html.

Runs CPU-only with zero network/HF downloads. Samples 3 deterministic episodes
(seed=42, 43, 44) across all 20 tasks in the borrowed_geometry study and writes
compact JSON to studies/borrowed_geometry/visual/task_specimens.json.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import torch.nn.functional as F

from studies.borrowed_geometry.lib import (
    exp9_robotics,
    exp13_depth_tropical,
    exp15b_coprocessor,
    exp15c_language_vonneumann,
    physics_tasks,
    tasks,
)

STUDY = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "task_specimens.json"
SEEDS = [42, 43, 44]
STICK_SEEDS = [44, 45, 46]


def _causal_online_ridge(xs: torch.Tensor, ys: torch.Tensor, y_clean: torch.Tensor, lam: float = 0.5) -> tuple[list[float], float]:
    """Strictly causal online ridge regression: predict t using ONLY examples 0..t-1 (0.0 at t=0)."""
    X = xs.double()
    y = ys.double()
    yc = y_clean.double()
    L, d = X.shape
    preds = torch.zeros(L, dtype=torch.float64)
    eye = torch.eye(d, dtype=torch.float64) * lam
    for t in range(1, L):
        Xp = X[:t]
        yp = y[:t]
        A = Xp.T @ Xp + eye
        w_hat = torch.linalg.solve(A, Xp.T @ yp)
        preds[t] = X[t] @ w_hat
    mse = float(torch.mean((preds[L // 2 :] - yc[L // 2 :]) ** 2).item())
    return r(preds, 3), r(mse, 3)


def r(val: Any, nd: int = 3) -> Any:
    """Recursively round floats/tensors/ndarrays to compact JSON-safe values."""
    if isinstance(val, (torch.Tensor, np.ndarray)):
        val = val.detach().cpu().tolist() if isinstance(val, torch.Tensor) else val.tolist()
    if isinstance(val, float):
        return round(val, nd)
    if isinstance(val, (int, bool, str)) or val is None:
        return val
    if isinstance(val, (list, tuple)):
        return [r(x, nd) for x in val]
    if isinstance(val, dict):
        return {k: r(v, nd) for k, v in val.items()}
    return float(val)


def _eval_surface_2d(e1: torch.Tensor, e2: torch.Tensor, fn, n: int = 17, span: float = 2.0) -> list[list[float]]:
    """Evaluate exact ground-truth teacher f(s1*e1 + s2*e2) on an n x n grid in [-span, span]^2."""
    grid = torch.linspace(-span, span, n, dtype=e1.dtype)
    s1, s2 = torch.meshgrid(grid, grid, indexing="ij")
    pts = s1.reshape(-1, 1) * e1.unsqueeze(0) + s2.reshape(-1, 1) * e2.unsqueeze(0)
    z = fn(pts).reshape(n, n)
    return r(z, 3)


def _ortho_basis_2d(v1: torch.Tensor, v2: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    e1 = v1 / v1.norm().clamp_min(1e-8)
    if v2 is None:
        v2 = torch.zeros_like(e1)
        v2[1 if abs(float(e1[0])) > 0.5 else 0] = 1.0
    e2 = v2 - (v2 @ e1) * e1
    if e2.norm() < 1e-6:
        e2 = torch.zeros_like(e1)
        e2[int(torch.argmin(e1.abs()))] = 1.0
        e2 = e2 - (e2 @ e1) * e1
    e2 = e2 / e2.norm().clamp_min(1e-8)
    return e1, e2


# ---------- 1. Regression ----------

def sample_c1a(seed: int) -> dict[str, Any]:
    task = tasks.InContextLinearRegressionTask(d=8, noise_std=0.1)
    L = 16
    batch = task.sample(1, L, seed=seed)
    # Reproduce exact w with same generator sequence and verify identity
    gen = torch.Generator().manual_seed(seed)
    xs = torch.randn(1, L, 8, generator=gen)
    w = torch.randn(1, 8, 1, generator=gen) / math.sqrt(8)
    eps = torch.randn(1, L, 1, generator=gen) * 0.1
    y_clean = torch.bmm(xs, w)
    ys = y_clean + eps
    assert torch.allclose(batch.inputs[0, 1 : 2 * L + 1 : 2, :8], xs[0], atol=1e-6)
    assert torch.allclose(batch.targets[0, 1 : 2 * L + 1 : 2, 0], ys[0, :, 0], atol=1e-6)
    w_vec = w[0, :, 0]
    w_norm = float(w_vec.norm().clamp_min(1e-8).item())
    u_w = w_vec / w_norm
    proj = xs[0] @ u_w
    s_lo = min(-2.2, float(proj.min().item()) - 0.25)
    s_hi = max(2.2, float(proj.max().item()) + 0.25)
    y_ridge, ridge_mse = _causal_online_ridge(xs[0], ys[0, :, 0], y_clean[0, :, 0])
    return dict(
        y=r(ys[0, :, 0], 3),
        y_clean=r(y_clean[0, :, 0], 3),
        y_ridge=y_ridge,
        ridge_mse=ridge_mse,
        proj=r(proj, 3),
        line=r([[s_lo, w_norm * s_lo], [s_hi, w_norm * s_hi]], 3),
    )


def sample_c1c(seed: int) -> dict[str, Any]:
    task = tasks.InContextNonlinearRegressionTask(d=4, hidden=16, noise_std=0.1)
    L = 16
    batch = task.sample(1, L, seed=seed)
    gen = torch.Generator().manual_seed(seed)
    w1 = torch.randn(1, 4, 16, generator=gen) / math.sqrt(4)
    b1 = torch.randn(1, 1, 16, generator=gen) * 0.5
    w2 = torch.randn(1, 16, 1, generator=gen) / math.sqrt(16)
    x_ref = torch.randn(1, 256, 4, generator=gen)
    f_ref = torch.bmm(F.relu(torch.bmm(x_ref, w1) + b1), w2)
    mu_ref = f_ref.mean(dim=1, keepdim=True)
    std_ref = f_ref.std(dim=1, keepdim=True, correction=0).clamp_min(1e-4)
    xs = torch.randn(1, L, 4, generator=gen)
    f_x = torch.bmm(F.relu(torch.bmm(xs, w1) + b1), w2)
    eps = torch.randn(1, L, 1, generator=gen) * 0.1
    y_clean = (f_x - mu_ref) / std_ref
    ys = y_clean + eps
    assert torch.allclose(batch.inputs[0, 1 : 2 * L + 1 : 2, :4], xs[0], atol=1e-6)
    assert torch.allclose(batch.targets[0, 1 : 2 * L + 1 : 2, 0], ys[0, :, 0], atol=1e-6)
    # 81-point 1D cut along top singular direction e1 of W1^T
    _, _, vh = torch.linalg.svd(w1[0].T, full_matrices=False)
    e1 = vh[0] / vh[0].norm().clamp_min(1e-8)
    mu0, std0 = float(mu_ref.item()), float(std_ref.item())
    cut_s = torch.linspace(-2.5, 2.5, 81)
    cut_pts = cut_s.unsqueeze(1) * e1.unsqueeze(0)
    cut_y = ((F.relu(cut_pts @ w1[0] + b1[0]) @ w2[0]).squeeze(-1) - mu0) / std0
    y_ridge, ridge_mse = _causal_online_ridge(xs[0], ys[0, :, 0], y_clean[0, :, 0])
    return dict(
        y=r(ys[0, :, 0], 3),
        y_clean=r(y_clean[0, :, 0], 3),
        y_ridge=y_ridge,
        ridge_mse=ridge_mse,
        cut_s=r(cut_s, 3),
        cut_y=r(cut_y, 3),
    )


def sample_l4b(seed: int) -> dict[str, Any]:
    task = tasks.InContextBilinearRegressionTask(d=4, noise_std=0.1)
    L = 16
    batch = task.sample(1, L, seed=seed)
    gen = torch.Generator().manual_seed(seed)
    q = tasks._sample_haar_orthogonal(1, 4, gen)
    u, v = q[:, :, 0], q[:, :, 1]
    xs = torch.randn(1, L, 4, generator=gen)
    eps = torch.randn(1, L, 1, generator=gen) * 0.1
    y_clean = (torch.bmm(xs, u.unsqueeze(-1)) * torch.bmm(xs, v.unsqueeze(-1)))[0, :, 0]
    ys = y_clean + eps[0, :, 0]
    assert torch.allclose(batch.inputs[0, 1 : 2 * L + 1 : 2, :4], xs[0], atol=1e-6)
    assert torch.allclose(batch.targets[0, 1 : 2 * L + 1 : 2, 0], ys, atol=1e-6)
    u0, v0 = u[0], v[0]
    u_proj = xs[0] @ u0
    v_proj = xs[0] @ v0
    span = 2.5
    surf = _eval_surface_2d(u0, v0, lambda pts: (pts @ u0) * (pts @ v0), n=17, span=span)
    y_ridge, ridge_mse = _causal_online_ridge(xs[0], ys, y_clean)
    return dict(
        y=r(ys, 3),
        y_clean=r(y_clean, 3),
        y_ridge=y_ridge,
        ridge_mse=ridge_mse,
        u_proj=r(u_proj, 3),
        v_proj=r(v_proj, 3),
        surf=surf,
        surf_span=span,
    )


def sample_t3_tropical(seed: int) -> dict[str, Any]:
    task = exp13_depth_tropical.PiecewiseLinearRidgeTask(d=8, n_ridges=4)
    L = 16
    batch, lat = task.sample_with_latents(1, L, seed=seed)
    xs = batch.inputs[0, 1 : 2 * L + 1 : 2, :8]     # 16 x 8
    ys = batch.targets[0, 1 : 2 * L + 1 : 2, 0]     # 16
    W = lat["W"][0].float()   # 4 x 8
    kink = lat["near_kink"][0].bool().tolist()
    # Reproduce exact (mu_ref, std_ref) from the episode's auxiliary batch
    gen = torch.Generator().manual_seed(int(seed))
    W_ref = torch.randn(1, task.n_ridges, task.d, generator=gen, dtype=torch.float64) / math.sqrt(float(task.d))
    b_ref = torch.randn(1, 1, task.n_ridges, generator=gen, dtype=torch.float64) * 0.5
    a_ref = torch.randn(1, task.n_ridges, 1, generator=gen, dtype=torch.float64)
    x_aux = torch.randn(1, task.aux_points, task.d, generator=gen, dtype=torch.float64)
    y_aux, _ = task._eval_ridge(x_aux, W_ref, b_ref, a_ref)
    mu_ref = float(y_aux.mean(dim=1).item())
    std_ref = float(y_aux.std(dim=1, correction=0).clamp_min(1e-4).item())
    # Verify identity with lat["y_clean"]
    y_ep_raw, _ = task._eval_ridge(xs.unsqueeze(0).double(), W_ref, b_ref, a_ref)
    assert torch.allclose(((y_ep_raw - mu_ref) / std_ref).float(), lat["y_clean"], atol=1e-4)
    # 81-point 1D cut along top singular direction e1 of W + exact kink positions
    _, _, vh = torch.linalg.svd(W.double(), full_matrices=False)
    e1 = vh[0] / vh[0].norm().clamp_min(1e-8)
    cut_s = torch.linspace(-2.5, 2.5, 81, dtype=torch.float64)
    cut_pts = cut_s.unsqueeze(1) * e1.unsqueeze(0)
    cut_raw, _ = task._eval_ridge(cut_pts.unsqueeze(0), W_ref, b_ref, a_ref)
    cut_y = (cut_raw[0, :, 0] - mu_ref) / std_ref
    # Exact kink roots: w_k · (s * e1) = b_k  =>  s_k = b_k / (w_k · e1)
    cut_kinks: list[list[float]] = []
    for k in range(task.n_ridges):
        denom = float((W_ref[0, k] @ e1).item())
        if abs(denom) > 1e-6:
            sk = float(b_ref[0, 0, k].item()) / denom
            if -2.5 <= sk <= 2.5:
                yk_raw, _ = task._eval_ridge((sk * e1).reshape(1, 1, -1), W_ref, b_ref, a_ref)
                yk = float((yk_raw[0, 0, 0].item() - mu_ref) / std_ref)
                cut_kinks.append([r(sk, 3), r(yk, 3)])
    cut_kinks.sort(key=lambda p: p[0])
    y_clean = lat["y_clean"][0, :, 0]
    y_ridge, ridge_mse = _causal_online_ridge(xs, ys, y_clean)
    return dict(
        y=r(ys, 3),
        y_clean=r(y_clean, 3),
        y_ridge=y_ridge,
        ridge_mse=ridge_mse,
        kink=kink,
        cut_s=r(cut_s, 3),
        cut_y=r(cut_y, 3),
        cut_kinks=cut_kinks,
    )


# ---------- 2. Dynamics ----------

def sample_c2_lds(seed: int) -> dict[str, Any]:
    task = tasks.InContextLDSTask(d=6)
    L = 32
    batch = task.sample(1, L, seed=seed)
    # inputs[0, 1:, :6] are states s_0..s_{L-1}
    states = batch.inputs[0, 1 : L + 1, :6]  # 32 x 6
    return dict(S=r(states, 3))


def sample_l4a_slds(seed: int) -> dict[str, Any]:
    task = tasks.InContextSwitchingLDSTask(d=4)
    L = 32
    batch, lat = task.sample_with_latents(1, L, seed=seed)
    states = batch.inputs[0, 1 : L + 1, :4]  # 32 x 4
    z = lat["z"][0].int().tolist()           # 32 in {0, 1}
    return dict(S=r(states, 3), z=z)


# ---------- 3. Physics & PDE ----------

def sample_p1(seed: int) -> dict[str, Any]:
    task = physics_tasks.PlanarArm2LinkTask()
    L = 24
    batch, lat = task.sample_with_latents(1, L, seed=seed)
    xs = batch.inputs[0, 1 : 2 * L + 1 : 2, :8]
    th1 = torch.atan2(xs[:, 1], xs[:, 0])
    th2 = torch.atan2(xs[:, 3], xs[:, 2])
    tau = lat["y_clean"][0]  # 24 x 2 (normalized inverse torques)
    return dict(
        th1=r(th1, 3),
        th2=r(th2, 3),
        tau1=r(tau[:, 0], 3),
        tau2=r(tau[:, 1], 3),
        s_pick=int(lat["s_pick"][0].item()),
        m_p=r(float(lat["m_p_post"][0].item()), 2),
    )


def sample_p2(seed: int) -> dict[str, Any]:
    task = physics_tasks.HaarLorenz63Task()
    L = 64
    batch, lat = task.sample_with_latents(1, L, seed=seed)
    xs = batch.inputs[0, 1 : 2 * L + 1 : 2, :3]  # Haar-rotated standardized 64 x 3
    Q = lat["Q"][0]                               # 3 x 3 (f64)
    mu = lat["mu_x"][0]                           # 3 (f64)
    sig = lat["sigma_x"][0]                       # scalar (f64)
    # Recover exact physical Lorenz states (x, y, z) = (xs @ Q) * sig + mu
    phys = (xs.double() @ Q) * sig + mu
    # Integrate 5x finer sub-trajectory between each consecutive discrete sample (zero chaotic drift)
    sub_per_obs = int(round(task.dt_obs / task.dt_sim))  # 50
    fine_stride = 10  # 5 fine steps per observation interval
    fine_phys = [phys[0].clone()]
    for i in range(L - 1):
        state = phys[i : i + 1].clone()
        for sub in range(1, sub_per_obs + 1):
            state = physics_tasks._lorenz63_rk4_step(
                state, task.dt_sim, lat["sigma"], lat["beta"], lat["rho"]
            )
            if sub < sub_per_obs and sub % fine_stride == 0:
                fine_phys.append(state[0].clone())
        assert torch.allclose(state[0], phys[i + 1], atol=1e-2)
        fine_phys.append(phys[i + 1].clone())
    fine_phys_t = torch.stack(fine_phys, dim=0)  # (5*(L-1)+1) x 3
    fine_rot_t = ((fine_phys_t - mu) / sig) @ Q.T
    return dict(
        xz=r(phys[:, [0, 2]].float(), 2),            # discrete 64 physical samples
        xz_fine=r(fine_phys_t[:, [0, 2]].float(), 2), # 5x finer butterfly hairline
        rot=r(xs[:, :2], 3),                         # discrete 64 Haar-rotated samples
        rot_fine=r(fine_rot_t[:, :2].float(), 3),    # 5x finer rotated hairline
        rho=r(float(lat["rho"][0].item()), 1),
    )


def sample_p3(seed: int) -> dict[str, Any]:
    task = physics_tasks.DoublePendulumTask()
    L = 48
    _, lat = task.sample_with_latents(1, L, seed=seed)
    th = lat["thetas"][0]  # 48 x 2 (f64)
    l1 = float(lat["l1"][0].item())
    l2 = float(lat["l2"][0].item())
    x2 = l1 * torch.sin(th[:, 0]) + l2 * torch.sin(th[:, 1])
    y2 = -l1 * torch.cos(th[:, 0]) - l2 * torch.cos(th[:, 1])
    # Integrate 5x finer sub-trajectory between the exact discrete samples
    sub_per_obs = int(round(task.dt_obs / task.dt_sim))  # 100
    fine_stride = 20  # 5 fine steps per observation interval
    params = {k: lat[k] for k in ("m1", "m2", "l1", "l2", "g")}
    cur_th = lat["thetas"][:, 0].clone()
    cur_w = lat["dthetas"][:, 0].clone()
    fine_th = [cur_th[0].clone()]
    for step_idx in range(1, (L - 1) * sub_per_obs + 1):
        cur_th, cur_w = physics_tasks._dp_rk4_step(cur_th, cur_w, task.dt_sim, params)
        if step_idx % fine_stride == 0:
            fine_th.append(cur_th[0].clone())
    fine_th_t = torch.stack(fine_th, dim=0)  # (5*(L-1)+1) x 2
    assert torch.allclose(fine_th_t[::5], th, atol=1e-6)
    x2_f = l1 * torch.sin(fine_th_t[:, 0]) + l2 * torch.sin(fine_th_t[:, 1])
    y2_f = -l1 * torch.cos(fine_th_t[:, 0]) - l2 * torch.cos(fine_th_t[:, 1])
    return dict(
        th1=r(th[:, 0].float(), 3),
        th2=r(th[:, 1].float(), 3),
        th1_fine=r(fine_th_t[:, 0].float(), 3),
        th2_fine=r(fine_th_t[:, 1].float(), 3),
        bob=r(torch.stack([x2, y2], dim=-1).float(), 3),
        bob_fine=r(torch.stack([x2_f, y2_f], dim=-1).float(), 3),
        reach=r(l1 + l2, 2),
    )


def sample_ks_pde(seed: int) -> dict[str, Any]:
    N, n_modes, L = 64, 8, 48
    task = exp15b_coprocessor.KuramotoSivashinskyPDETask(N=N, n_modes=n_modes)
    batch = task.sample(1, L, seed=seed)
    modes = batch.inputs[0].numpy()  # 48 x 16
    scale_fft = 2.0 / float(N)
    sub_rec = (modes[:, :n_modes] - 1j * modes[:, n_modes:]) * exp15b_coprocessor.KS_MODE_SCALE / scale_fft
    v_hat = np.zeros((L, N // 2 + 1), dtype=np.complex128)
    v_hat[:, 1 : 1 + n_modes] = sub_rec
    u = np.fft.irfft(v_hat, n=N, axis=-1)  # 48 x 64
    return dict(
        u=r(u, 2),          # 48 x 64 spatio-temporal field
        t_shock=L // 2,
    )


def sample_ecg(ep_idx: int) -> dict[str, Any]:
    rec_id = [100, 101, 102][ep_idx]
    sig = exp15b_coprocessor._generate_synthetic_ecg_record(rec_id, n_samples_90hz=180)  # 180 x 2
    return dict(
        rec=rec_id,
        lead1=r(sig[:, 0], 3),
        lead2=r(sig[:, 1], 3),
        fs=90,
        synthetic=True,
    )


# ---------- 4. Contact ----------

def _billiard_trace_step(
    x: float, v: float, dt: float, W: float, g: float, e: float, t0: float
) -> tuple[float, float, list[list[float]], list[list[float]]]:
    """Advance one dt step, returning (x_end, v_end, fine_tx_pts, exact_impacts)."""
    rem = float(dt)
    t_cur = float(t0)
    eps_t = 1e-12
    pts: list[list[float]] = []
    impacts: list[list[float]] = []

    for _ in range(32):
        if rem <= eps_t:
            break
        if x <= 1e-12 and v <= 1e-9:
            x = 0.0
            v = 0.0
            t_cur += rem
            pts.append([t_cur, 0.0])
            rem = 0.0
            break

        t_floor = float("inf")
        disc_f = v * v + 2.0 * g * max(x, 0.0)
        if disc_f >= 0.0:
            t_cand = (v + math.sqrt(disc_f)) / g
            if t_cand > eps_t and t_cand <= rem + eps_t:
                t_floor = t_cand

        t_ceil = float("inf")
        if v > 0.0:
            disc_c = v * v - 2.0 * g * max(W - x, 0.0)
            if disc_c >= 0.0:
                t_c1 = (v - math.sqrt(disc_c)) / g
                if t_c1 > eps_t and t_c1 <= rem + eps_t:
                    t_ceil = t_c1

        t_hit = min(t_floor, t_ceil)
        if t_hit > rem:
            # Smooth parabolic arc: add midpoint + endpoint
            mid = 0.5 * rem
            xm = min(max(x + v * mid - 0.5 * g * mid * mid, 0.0), W)
            pts.append([t_cur + mid, xm])
            x = min(max(x + v * rem - 0.5 * g * rem * rem, 0.0), W)
            v = v - g * rem
            t_cur += rem
            pts.append([t_cur, x])
            rem = 0.0
            break

        # Advance to exact impact on floor (0) or ceiling (W)
        if t_hit > 0.01:
            mid = 0.5 * t_hit
            xm = min(max(x + v * mid - 0.5 * g * mid * mid, 0.0), W)
            pts.append([t_cur + mid, xm])
        v_imp = v - g * t_hit
        t_cur += t_hit
        if t_floor <= t_ceil:
            x = 0.0
            v = -e * v_imp
            if abs(v) < 1e-4:
                v = 0.0
        else:
            x = W
            v = -e * v_imp
        pts.append([t_cur, x])
        impacts.append([t_cur, x])
        rem -= t_hit

    return x, v, pts, impacts


def sample_billiards(seed: int) -> dict[str, Any]:
    task = exp13_depth_tropical.ElasticBilliardsTask()
    L = 32
    batch, lat = task.sample_with_latents(1, L, seed=seed)
    xs = batch.inputs[0, 1 : 2 * L + 1 : 2, :2]
    xv = xs.float() * lat["sigma_s"][0].float() + lat["mu_s"][0].float()
    W = float(lat["W"][0].item())
    g = float(lat["g"][0].item())
    e = float(lat["e"][0].item())
    dt = float(task.dt)
    cx, cv = float(xv[0, 0].item()), float(xv[0, 1].item())
    tx_fine: list[list[float]] = [[0.0, cx]]
    impacts: list[list[float]] = []
    for step in range(L - 1):
        cx, cv, pts, imps = _billiard_trace_step(cx, cv, dt, W, g, e, step * dt)
        tx_fine.extend(pts)
        impacts.extend(imps)
    return dict(
        xv=r(xv, 3),            # discrete L=32 samples (x, v)
        tx_fine=r(tx_fine, 3),  # exact parabolic x(t) curve touching walls
        impacts=r(impacts, 3),  # exact [t_hit, x_hit] right on x=0 or x=W
        contact=lat["is_contact_step"][0].bool().tolist(),
        dt=r(dt, 3),
        W=r(W, 2),
        e=r(e, 2),
    )


def sample_stick_slip(seed: int) -> dict[str, Any]:
    task = exp13_depth_tropical.StickSlipFrictionTask()
    L = 32
    batch, lat = task.sample_with_latents(1, L, seed=seed)
    xs = batch.inputs[0, 1 : 2 * L + 1 : 2, :3]
    xv = xs[:, :2].float() * lat["sigma_xv"][0].float() + lat["mu_xv"][0].float()
    vel = xv[:, 1]
    stick = (vel.abs() < 0.03).tolist()
    return dict(
        pos=r(xv[:, 0], 3),
        vel=r(vel, 3),
        F=r(xs[:, 2].float(), 3),  # standardized forcing input F(t)
        stick=stick,
        flip=lat["is_sign_flip"][0].bool().tolist(),
        mu=r(float(lat["mu"][0].item()), 2),
    )


# ---------- 5. Robotics ----------

def sample_arm2link_saved() -> list[dict[str, Any]]:
    raw = json.loads((STUDY / "results" / "exp11a" / "robotics" / "arm2link_attn_crystal_trajectories.json").read_text())
    out = []
    for ep in raw["episodes"][:3]:
        out.append(dict(
            ep_idx=ep["ep_idx"],
            t_shock=ep["t_shock"] // 2,
            t_shock_step=ep["t_shock"],
            m_p=r(ep["params_post"]["m_p"], 2),
            nom_err=r(ep["controllers"]["NominalPD"]["err"][::2], 3),
            attn_err=r(ep["controllers"]["qwen3_30b_attn_only"]["err"][::2], 3),
            dt=r(raw["dt_ctrl"] * 2, 3),
        ))
    return out


@torch.no_grad()
def sample_quad2d(seed: int) -> dict[str, Any]:
    env = exp9_robotics.CLQuad2DEnv()
    ep = env.sample_episodes(1, seed=seed)
    t_shock = int(ep["t_shock"][0].item())

    def rollout(ctrl: Any) -> tuple[list[list[float]], list[list[float]]]:
        if hasattr(ctrl, "reset"):
            ctrl.reset(1)
        st = ep["init_state"].clone()
        xz, ref_xz = [], []
        for t in range(env.T):
            ref = env.ref_at_step(ep, t)
            params = env.params_at_step(ep, t)
            if t % 2 == 0:
                xz.append([float(st[0, 0]), float(st[0, 1])])
                ref_xz.append([float(ref["x_des"][0]), float(ref["z_des"][0])])
            u = ctrl.act(st, ref, env, step_idx=t, ep=ep)
            u = env.clamp_control(u, params)
            st = env.step(st, u, ep, t)
        return xz, ref_xz

    nom_xz, ref_xz = rollout(exp9_robotics.NominalPDController())
    ora_xz, _ = rollout(exp9_robotics.OracleController())
    return dict(
        t_shock=t_shock // 2,
        ref=r(ref_xz, 3),
        nom=r(nom_xz, 3),
        ora=r(ora_xz, 3),
    )


@torch.no_grad()
def sample_hopper(seed: int) -> dict[str, Any]:
    env = exp15b_coprocessor.ContactHopperFaultEnv(T=100, t_shock=40)
    ep = env.sample_episodes(1, seed=seed)
    t_shock = int(ep["t_shock"][0].item())

    def rollout(ctrl: Any) -> tuple[list[float], list[float]]:
        if hasattr(ctrl, "reset"):
            ctrl.reset(1)
        st = ep["init_state"].clone()
        zs, zrefs = [], []
        for t in range(env.T):
            ref = env.ref_at_step(ep, t)
            params = env.params_at_step(ep, t)
            zs.append(float(st[0, 1]))
            _, z_des = env.forward_kinematics(ref["q_des"], ep)
            zrefs.append(float(z_des[0]))
            u = ctrl.act(st, ref, env, step_idx=t, ep=ep)
            u = env.clamp_control(u, params)
            st = env.step(st, u, ep, t)
        return zs, zrefs

    nom_z, ref_z = rollout(exp15b_coprocessor.NominalContactController())
    ora_z, _ = rollout(exp15b_coprocessor.OracleContactController())
    return dict(
        t_shock=t_shock,
        dt=r(env.dt_ctrl, 3),
        ref=r(ref_z, 3),
        nom=r(nom_z, 3),
        ora=r(ora_z, 3),
    )


# ---------- 6. Symbolic & Language ----------

def sample_ar(seed: int) -> dict[str, Any]:
    task = tasks.AssociativeRecallTask(num_bits=8, unique_keys=True)
    L = 6
    batch = task.sample(1, L, seed=seed)
    keys = batch.inputs[0, 1 : 1 + 2 * L : 2, :8].int().tolist()
    vals = batch.inputs[0, 2 : 2 + 2 * L : 2, :8].int().tolist()
    q_key = batch.inputs[0, 2 * L + 2, :8].int().tolist()
    target = batch.targets[0, 2 * L + 4, :8].int().tolist()
    q_idx = keys.index(q_key)
    assert vals[q_idx] == target
    return dict(keys=keys, vals=vals, q_key=q_key, target=target, q_idx=q_idx)


def sample_multihop(seed: int) -> dict[str, Any]:
    task = tasks.MultiHopRecallTask(num_bits=8)
    L = 6
    batch = task.sample(1, L, seed=seed)
    ka = batch.inputs[0, 1 : 1 + 2 * L : 2, :8].int().tolist()
    kb = batch.inputs[0, 2 : 2 + 2 * L : 2, :8].int().tolist()
    kb_shuf = batch.inputs[0, 2 * L + 2 : 4 * L + 2 : 2, :8].int().tolist()
    vals = batch.inputs[0, 2 * L + 3 : 4 * L + 3 : 2, :8].int().tolist()
    q_k1 = batch.inputs[0, 4 * L + 3, :8].int().tolist()
    target = batch.targets[0, 4 * L + 3, :8].int().tolist()
    idx1 = ka.index(q_k1)
    mid_k2 = kb[idx1]
    idx2 = kb_shuf.index(mid_k2)
    assert vals[idx2] == target
    return dict(
        k1=ka, k2=kb, k2_shuf=kb_shuf, vals=vals,
        q_k1=q_k1, mid_k2=mid_k2, target=target,
        idx1=idx1, idx2=idx2,
    )


def sample_s5(seed: int) -> dict[str, Any]:
    task = tasks.S5StateTrackingTask(k_items=5)
    L = 8
    _, lat = task.sample_with_latents(1, L, seed=seed)
    h0 = lat["h0"][0].int().tolist()
    states = lat["states"][0].int().tolist()  # 8 x 5
    return dict(h0=h0, states=states)


class _OfflineWordTokenizer:
    """Zero-network BPE-clean word tokenizer for sampling concrete Exp 15C text prompts."""

    def __init__(self, words: list[str]) -> None:
        self.id_to_tok: list[str] = ["<pad>"] + words
        self.tok_to_id: dict[str, int] = {w: i for i, w in enumerate(self.id_to_tok)}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids = []
        for tok in text.replace("\n", " \n ").split(" "):
            if not tok:
                continue
            if tok not in self.tok_to_id:
                self.tok_to_id[tok] = len(self.id_to_tok)
                self.id_to_tok.append(tok)
            ids.append(self.tok_to_id[tok])
        return ids

    def decode(self, ids: list[int]) -> str:
        raw = " ".join(self.id_to_tok[i] for i in ids)
        return raw.replace(" \n ", "\n").replace(" \n", "\n").replace("\n ", "\n")


_BPE_CLEAN_WORDS = [
    "amber", "birch", "cedar", "delta", "ember", "flint", "grove", "heron",
    "ivory", "jasper", "kelp", "larch", "maple", "nexus", "ochre", "prism",
    "quartz", "ridge", "slate", "topaz", "umber", "velvet", "willow", "xenon",
    "yarrow", "zenith", "agate", "basalt", "cobalt", "dusk", "fennel", "garnet",
    "hazel", "indigo", "juniper", "kestrel", "linden", "marrow", "nickel", "osprey",
]


def sample_exp15c(ep_idx: int, seed: int) -> dict[str, Any]:
    tok = _OfflineWordTokenizer(_BPE_CLEAN_WORDS + ["Yes", "No"])
    pool = [(w, tok.tok_to_id[w]) for w in _BPE_CLEAN_WORDS]
    suite = exp15c_language_vonneumann._generate_cpu_tasks_from_pool(
        pool, tok, yes_id=tok.tok_to_id["Yes"], no_id=tok.tok_to_id["No"], n_items=4, seed=seed + 202
    )
    items = {}
    for key in ["assoc_copy", "sub_cipher", "two_hop_syllogism", "in_context_contradiction"]:
        it = suite[key][ep_idx]
        items[key] = dict(
            prompt=tok.decode(it.prefix_ids.tolist()),
            target=tok.id_to_tok[it.target_id],
        )
    rom_q, rom_a = exp15c_language_vonneumann.CURATED_ROM_TRIVIA_50[ep_idx * 3]
    items["von_neumann_rom"] = dict(prompt=rom_q, target=rom_a.strip())
    return items


def main() -> None:
    arm_eps = sample_arm2link_saved()
    specimens = [
        # 1. Regression (4)
        dict(id="c1a", group="regression", code="C1a", title="Linear regression", meta="d=8 · L=16 · y=wᵀx+ε",
             episodes=[sample_c1a(s) for s in SEEDS]),
        dict(id="c1c", group="regression", code="C1c", title="Nonlinear regression", meta="d=4 · L=16 · 16 ReLU hinges",
             episodes=[sample_c1c(s) for s in SEEDS]),
        dict(id="l4b", group="regression", code="L4-B", title="Product of two projections", meta="d=4 · L=16 · y=(uᵀx)(vᵀx)",
             episodes=[sample_l4b(s) for s in SEEDS]),
        dict(id="t3_tropical", group="regression", code="T3", title="Piecewise-linear ridges", meta="d=8 · 4 ridges · L=16",
             episodes=[sample_t3_tropical(s) for s in SEEDS]),
        # 2. Dynamics (2)
        dict(id="c2", group="dynamics", code="C2", title="Linear dynamics", meta="d=6 · ρ=0.98 · L=32",
             episodes=[sample_c2_lds(s) for s in SEEDS]),
        dict(id="l4a", group="dynamics", code="L4-A", title="Switching dynamics", meta="d=4 · 2 regimes · L=32",
             episodes=[sample_l4a_slds(s) for s in SEEDS]),
        # 3. Physics & PDE (5)
        dict(id="p1", group="physics", code="P1", title="2-link planar arm", meta="inv. dynamics · payload shock · L=24",
             episodes=[sample_p1(s) for s in SEEDS]),
        dict(id="p2", group="physics", code="P2", title="Rotated Lorenz-63", meta="chaotic 3D attractor · L=64",
             episodes=[sample_p2(s) for s in SEEDS]),
        dict(id="p3", group="physics", code="P3", title="Double pendulum", meta="chaotic 2-arm · L=48",
             episodes=[sample_p3(s) for s in SEEDS]),
        dict(id="ks_pde", group="physics", code="KS-PDE", title="Kuramoto-Sivashinsky PDE", meta="N=64 · 8 modes · L=48",
             episodes=[sample_ks_pde(s) for s in SEEDS]),
        dict(id="ecg", group="physics", code="ECG", title="Synthetic heartbeat", meta="not real patient data · 90 Hz",
             episodes=[sample_ecg(i) for i in range(3)]),
        # 4. Contact (2)
        dict(id="t1_billiards", group="contact", code="T1", title="Bouncing ball", meta="1D wall impacts · L=32",
             episodes=[sample_billiards(s) for s in SEEDS]),
        dict(id="t2_stick_slip", group="contact", code="T2", title="Stick-slip friction", meta="dry friction · L=32",
             episodes=[sample_stick_slip(s) for s in STICK_SEEDS]),
        # 5. Robotics (3)
        dict(id="cl_arm", group="robotics", code="CL-Arm", title="2-link arm control", meta="MODEL RESULT · Exp 11A",
             episodes=arm_eps),
        dict(id="cl_quad", group="robotics", code="CL-Quad", title="2D quadrotor control", meta="Oracle vs fixed PD · no model",
             episodes=[sample_quad2d(s) for s in SEEDS]),
        dict(id="cl_hopper", group="robotics", code="Hopper", title="Hopping robot fault", meta="Oracle vs fixed PD · z=0 ground",
             episodes=[sample_hopper(s) for s in SEEDS]),
        # 6. Symbolic & Language (4)
        dict(id="ar", group="symbolic", code="AR", title="Key-value lookup", meta="8-bit key→val · L=6",
             episodes=[sample_ar(s) for s in SEEDS]),
        dict(id="multihop", group="symbolic", code="2-Hop", title="Two-hop lookup", meta="8-bit k1→k2→v · L=6",
             episodes=[sample_multihop(s) for s in SEEDS]),
        dict(id="s5", group="symbolic", code="S5", title="Permutation tracking", meta="5-strand braid · L=8",
             episodes=[sample_s5(s) for s in SEEDS]),
        dict(id="exp15c", group="symbolic", code="Exp 15C", title="Rules written as text", meta="4 rule families + 1 stored-fact ROM",
             episodes=[sample_exp15c(i, s) for i, s in enumerate(SEEDS)]),
    ]
    assert len(specimens) == 20
    payload = dict(seeds=SEEDS, groups=[
        ["all", "All (20)"],
        ["regression", "Regression (4)"],
        ["dynamics", "Dynamics (2)"],
        ["physics", "Physics & PDE (5)"],
        ["contact", "Contact (2)"],
        ["robotics", "Robotics (3)"],
        ["symbolic", "Symbolic & Language (4)"],
    ], specimens=specimens)
    text = json.dumps(payload, separators=(",", ":"))
    OUT.write_text(text)
    print(f"wrote {OUT} ({len(text):,} bytes, {len(specimens)} tasks × {len(SEEDS)} episodes)")


if __name__ == "__main__":
    main()
