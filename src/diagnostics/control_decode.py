"""Control-Subspace Decode — same computation or different? (interface-invariant)

Spec: research/2026-05-28_control_subspace_decode_spec.md

The convergence probe found per-seed control subspaces DIVERGE in raw H-coords
(overlap ≈ chance), but that is confounded by the trained interface g_s (each
seed routes the same task into different substrate-input directions). This probe
asks what the 5-dim subspaces encode about the SHARED task-state — interface-
invariant — via CCA between the seeds' control-projections of the SAME states.

FORWARD-ONLY. z_s = H_s @ U_s[:, :5] (the Modal side). Everything here is pure
local linear algebra on saved projections: CCA, matched-rank random chance,
state-shuffle null, named-variable R² profiles, the §1 verdict.

Cube-double obs layout (verified S0.4 against CubeEnv.compute_observation):
  0:6 joint_pos | 6:12 joint_vel | 12:15 gripper_pos | 15:17 gripper_yaw(cos,sin)
  17 gripper_opening | 18 gripper_contact |
  19:22 cube0_pos | 22:26 cube0_quat | 26:28 cube0_yaw | 28:31 cube1_pos
  31:35 cube1_quat | 35:37 cube1_yaw.  goal = full goal-observation, same layout.
"""

from __future__ import annotations

import numpy as np


# ---------- named task variables from the shared raw states (interface-invariant) ----------
def build_named_vars(obs: np.ndarray, goal: np.ndarray) -> dict:
    """obs (N,37) raw cube-double observations; goal (37,) the fixed task goal.
    Returns {name: (N, dim)} task variables (raw components + task-relevant
    derived distances). Used as regression targets v for R²(v | z_s)."""
    def col(a, b): return obs[:, a:b]
    def nrm(x):    return np.linalg.norm(x, axis=1, keepdims=True)
    gx, c0, c1 = col(12, 15), col(19, 22), col(28, 31)
    g0, g1 = goal[19:22][None, :], goal[28:31][None, :]
    return {
        "joint_pos": col(0, 6), "joint_vel": col(6, 12),
        "gripper_pos": gx, "gripper_yaw": col(15, 17),
        "gripper_open": col(17, 18), "gripper_contact": col(18, 19),
        "cube0_pos": c0, "cube0_quat": col(22, 26), "cube0_yaw": col(26, 28),
        "cube1_pos": c1, "cube1_quat": col(31, 35), "cube1_yaw": col(35, 37),
        "d_grip_cube0": nrm(gx - c0), "d_grip_cube1": nrm(gx - c1),
        "d_cube0_goal": nrm(c0 - g0), "d_cube1_goal": nrm(c1 - g1),
        "d_cube0_cube1": nrm(c0 - c1),
    }


# ---------- CCA (interface-invariant cross-seed test) ----------
def cca(A: np.ndarray, B: np.ndarray) -> float:
    """Mean of the k canonical correlations between column spaces of A,B (N×k).
    = mean cosine of principal angles. Self: cca(A,A)=1.0.  (QR→SVD; the z's are
    full-rank projections, so reduced QR gives an orthonormal basis per subspace.)"""
    A = A - A.mean(0); B = B - B.mean(0)
    Qa, _ = np.linalg.qr(A)
    Qb, _ = np.linalg.qr(B)
    s = np.linalg.svd(Qa.T @ Qb, compute_uv=False)
    return float(np.clip(s, 0, 1).mean())


def shuffle_null(A: np.ndarray, B: np.ndarray, seed: int = 0) -> float:
    """cca(A, B[row-permuted]) — destroys state correspondence → ≈ 0."""
    rng = np.random.default_rng(seed)
    return cca(A, B[rng.permutation(len(B))])


# ---------- named-variable decode ----------
def r2(v: np.ndarray, z: np.ndarray, split: float = 0.8) -> float:
    """Held-out R² of (multi-dim) target v from linear readout of z (N×5).
    Fit OLS on the first `split` fraction, score on the rest. Aggregate SS over
    all dims of v → one R². (5 predictors, N≫p, held-out → no inflation.)"""
    n = len(z); k = int(n * split)
    Ztr = np.concatenate([z[:k], np.ones((k, 1))], 1)
    Zte = np.concatenate([z[k:], np.ones((n - k, 1))], 1)
    W, *_ = np.linalg.lstsq(Ztr, v[:k], rcond=None)
    pred = Zte @ W
    ss_res = float(((v[k:] - pred) ** 2).sum())
    ss_tot = float(((v[k:] - v[k:].mean(0)) ** 2).sum())
    return 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0


def r2_profile(varz: dict, z: np.ndarray) -> np.ndarray:
    """R² of every named variable from z → the seed's decode profile."""
    return np.array([r2(varz[k], z) for k in varz])


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman rank correlation (no scipy)."""
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    ra = ra - ra.mean(); rb = rb - rb.mean()
    den = np.sqrt((ra * ra).sum() * (rb * rb).sum())
    return float((ra * rb).sum() / den) if den > 1e-12 else 0.0


# ---------- verdict (§1 pre-registered rule) ----------
def verdict(mean_control_cca, mean_random_cca, shuffle, profile_spearman):
    """§1 rule:
      SHARED   : control_cca ≥ 2×random_cca AND shuffle≈0 AND profile_spearman ≥ 0.5
      DISTINCT : control_cca ≤ 1.3×random_cca
      else     : AMBIGUOUS"""
    ratio = mean_control_cca / mean_random_cca if mean_random_cca > 1e-9 else float("inf")
    if ratio >= 2.0 and abs(shuffle) < 0.1 and profile_spearman >= 0.5:
        return "SHARED_COMPUTATION", ratio
    if ratio <= 1.3:
        return "DISTINCT_COMPUTATION", ratio
    return "AMBIGUOUS", ratio


def _selftest():
    """GATE S2 — CCA identity/shuffle + R² recovery on toy data."""
    rng = np.random.default_rng(0)
    N = 2000
    A = rng.standard_normal((N, 5))
    assert abs(cca(A, A) - 1.0) < 1e-9, cca(A, A)            # self = 1
    # B = rotation of A → same subspace → cca = 1
    Q, _ = np.linalg.qr(rng.standard_normal((5, 5)))
    assert abs(cca(A, A @ Q) - 1.0) < 1e-9, cca(A, A @ Q)
    # independent → cca low ; shuffle of correlated → ≈ 0
    Bi = rng.standard_normal((N, 5))
    assert cca(A, Bi) < 0.2, cca(A, Bi)
    assert shuffle_null(A, A @ Q) < 0.15, shuffle_null(A, A @ Q)
    # R²: v linear in z → R²≈1 ; v independent → R²≈0
    z = rng.standard_normal((N, 5))
    v_lin = z @ rng.standard_normal((5, 3)) + 0.01 * rng.standard_normal((N, 3))
    v_ind = rng.standard_normal((N, 3))
    assert r2(v_lin, z) > 0.99, r2(v_lin, z)
    assert abs(r2(v_ind, z)) < 0.1, r2(v_ind, z)
    v, ratio = verdict(0.6, 0.2, 0.02, 0.8); assert v == "SHARED_COMPUTATION", v
    v, _ = verdict(0.22, 0.2, 0.02, 0.8); assert v == "DISTINCT_COMPUTATION", v
    v, _ = verdict(0.5, 0.2, 0.02, 0.2); assert v == "AMBIGUOUS", v
    print("[selftest] GATE S2 PASS — cca(self)=1, rotation=1, shuffle≈0, R² recovers, verdict logic")


if __name__ == "__main__":
    _selftest()
