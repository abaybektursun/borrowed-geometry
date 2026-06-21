"""Transfer Mechanism — what does pretrained organize that random doesn't?

Spec: research/2026-05-28_transfer_mechanism_spec.md

The decode probe found the shared control subspace decodes joint_velocity — but
that is likely trivial passthrough (any interface routes a *linear* input feature
through any substrate). The borrowed geometry, if real, is a NONLINEAR
computation that linearizes *derived control quantities* (RTG, goal-reaching)
which random substrates can't fake.

Test = double dissociation: forward a shared state set through pretrained / random
/ shuffled substrates (ONE fixed shared input projection P — only the substrate
differs), fit LINEAR probes. If pretrained ≫ random on control quantities but ≈
on trivial input features → VALUE-ORGANIZATION (the +59pt mechanism).

FORWARD-ONLY. Linear ridge probes (the hypothesis is that pretraining LINEARIZES
control structure; a linear probe tests exactly that and dodges the
"nonlinear-probe-fits-anything" confound).

Cube obs layout (verified): 0:6 joint_pos | 6:12 joint_vel | 12:15 gripper_pos |
15:17 gripper_yaw | 17 grip_open | 18 grip_contact | 19:22 cube0_pos | 22:26
cube0_quat | 26:28 cube0_yaw | 28:31 cube1_pos | 31:35 cube1_quat | 35:37 cube1_yaw.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

CONTROL_TARGETS = ["RTG", "steps_to_end", "goal_n_in_place", "goal_dist_sum"]
TRIVIAL_TARGETS = ["joint_vel", "joint_pos", "raw_cube_pos"]


# ---------- return-to-go (replicated from src/mps/hms.py — that module lives on the
#            MPS branch, not this diagnostics tree; same trajectory-segmented math) ----------
def compute_rtg(rewards: np.ndarray, terminals: np.ndarray, gamma: float = 0.99) -> np.ndarray:
    """Discounted return-to-go per transition, reset at trajectory ends."""
    rewards = np.asarray(rewards, dtype=np.float64).reshape(-1)
    terminals = np.asarray(terminals).reshape(-1).astype(bool)
    n = len(rewards)
    rtg = np.zeros(n, dtype=np.float32)
    running = 0.0
    for i in range(n - 1, -1, -1):
        if terminals[i]:
            running = 0.0
        running = rewards[i] + gamma * running
        rtg[i] = running
    return rtg


def steps_to_end(terminals: np.ndarray) -> np.ndarray:
    """Steps from each transition to its trajectory's terminal (0 at terminal)."""
    terminals = np.asarray(terminals).reshape(-1).astype(bool)
    n = len(terminals); out = np.zeros(n, np.float32); run = 0.0
    for i in range(n - 1, -1, -1):
        run = 0.0 if terminals[i] else run + 1.0
        out[i] = run
    return out


# ---------- targets (control quantities require computation; trivial = passthrough) ----------
def build_targets(obs: np.ndarray, goal: np.ndarray, rtg: np.ndarray,
                  steps: np.ndarray, eps: float | None = None) -> tuple[dict, float]:
    """obs (N,37) sampled raw states; goal (37,); rtg/steps (N,) for those states.
    Returns ({name:(N,dim)}, eps). Control = {RTG, steps_to_end, goal_n_in_place
    (nonlinear thresholded), goal_dist_sum}; trivial = {joint_vel, joint_pos,
    raw_cube_pos}."""
    c0, c1 = obs[:, 19:22], obs[:, 28:31]
    g0, g1 = goal[19:22][None], goal[28:31][None]
    d0 = np.linalg.norm(c0 - g0, axis=1)
    d1 = np.linalg.norm(c1 - g1, axis=1)
    if eps is None:
        eps = float(np.median(np.concatenate([d0, d1])))      # balanced threshold
    n_in_place = ((d0 < eps).astype(np.float32) + (d1 < eps).astype(np.float32))
    targets = {
        "RTG": rtg.reshape(-1, 1).astype(np.float32),
        "steps_to_end": steps.reshape(-1, 1).astype(np.float32),
        "goal_n_in_place": n_in_place.reshape(-1, 1),
        "goal_dist_sum": (d0 + d1).reshape(-1, 1).astype(np.float32),
        "joint_vel": obs[:, 6:12].astype(np.float32),
        "joint_pos": obs[:, 0:6].astype(np.float32),
        "raw_cube_pos": np.concatenate([c0, c1], 1).astype(np.float32),
    }
    return targets, eps


# ---------- fixed shared input interface P (frozen, identical across substrates) ----------
class FixedInterface(nn.Module):
    """state,goal → 2 substrate-input tokens via FIXED random projections (seeded;
    NOT tuned to any substrate — Guardrail 4) + the shared InputStatsMatcher
    (re-stamps to Gemma activation stats so frozen attention sees in-dist inputs).
    Pool = MEAN over tokens (not enc_pi's last-token): the residual then guarantees
    input passthrough for ALL substrates — the anchor — robust to random-init's
    near-one-hot attention not routing state→last-token."""

    def __init__(self, state_dim, goal_dim, hidden, mean_ref, std_ref, seed=0):
        super().__init__()
        from src.backbone import InputStatsMatcher
        g = torch.Generator().manual_seed(seed)
        self.register_buffer("Ws", torch.randn(hidden, state_dim, generator=g) * state_dim ** -0.5)
        self.register_buffer("Wg", torch.randn(hidden, goal_dim, generator=g) * goal_dim ** -0.5)
        self.register_buffer("pos", torch.randn(2, hidden, generator=g) * 0.02)
        self.stats = InputStatsMatcher(mean_ref, std_ref)     # γ=1,β=0 (fixed, shared)
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def tokens(self, state, goal):
        ts = state @ self.Ws.T
        tg = goal @ self.Wg.T
        h = torch.stack([ts, tg], dim=1) + self.pos          # (B,2,hidden)
        return self.stats(h)


@torch.no_grad()
def forward_H(substrate, fixed_iface, state, goal):
    """H = mean-pool over tokens of substrate(P(state,goal)).  (B, hidden) fp32."""
    out = substrate(fixed_iface.tokens(state, goal))         # (B,2,hidden)
    return out.mean(dim=1).float()


def shuffle_slice_(substrate, seed=0):
    """In-place per-matrix weight permutation: preserves each tensor's value
    distribution (stats), destroys structure. Cleaner null than random-init."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in substrate.parameters():
            flat = p.reshape(-1)
            flat.copy_(flat[torch.randperm(flat.numel(), generator=g)])
    return substrate


# ---------- linear ridge probe ----------
def ridge_multi(H: np.ndarray, targets: dict, lam: float, split: float = 0.8,
                perm: np.ndarray | None = None) -> dict:
    """Test R² of each target from a ridge linear readout of H. Gram computed once
    (shared across targets). perm (shuffle-null) permutes the target rows."""
    n = len(H); k = int(n * split)
    Htr, Hte = H[:k], H[k:]
    mu = Htr.mean(0)
    Htr = Htr - mu; Hte = Hte - mu
    G = Htr.T @ Htr + lam * np.eye(Htr.shape[1], dtype=H.dtype)
    Gi_HtT = np.linalg.solve(G, Htr.T)                       # (d, ntr); reuse per target
    out = {}
    for name, y in targets.items():
        yy = y[perm] if perm is not None else y
        ytr, yte = yy[:k], yy[k:]
        ym = ytr.mean(0)
        W = Gi_HtT @ (ytr - ym)
        pred = Hte @ W + ym
        ss_res = float(((yte - pred) ** 2).sum())
        ss_tot = float(((yte - yte.mean(0)) ** 2).sum())
        out[name] = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
    return out


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ra = np.argsort(np.argsort(a)).astype(float); rb = np.argsort(np.argsort(b)).astype(float)
    ra -= ra.mean(); rb -= rb.mean()
    den = np.sqrt((ra * ra).sum() * (rb * rb).sum())
    return float((ra * rb).sum() / den) if den > 1e-12 else 0.0


# ---------- verdict (§1 pre-registered rule) ----------
def verdict(R2_pre, R2_rand, var_spearman, gap_big=0.2, gap_triv=0.1):
    """R2_pre/R2_rand: {target: R²}. §1:
      VALUE-ORGANIZATION: ∃ control gap ≥0.2 AND ≥2×random; AND all trivial |gap|<0.1;
                          AND control-quantity R² tracks success (Spearman ≥0.5)
      NULL: all control gaps <0.1
      else: AMBIGUOUS"""
    gaps = {t: R2_pre[t] - R2_rand[t] for t in R2_pre}
    ctrl_big = [t for t in CONTROL_TARGETS
                if gaps[t] >= gap_big and R2_pre[t] >= 2 * max(R2_rand[t], 1e-6)]
    triv_dissoc = all(abs(gaps[t]) < gap_triv for t in TRIVIAL_TARGETS)
    if ctrl_big and triv_dissoc and var_spearman >= 0.5:
        return "VALUE_ORGANIZATION", gaps
    if all(gaps[t] < gap_triv for t in CONTROL_TARGETS):
        return "NULL", gaps
    return "AMBIGUOUS", gaps


def _selftest():
    """GATE S2 — ridge recovers a linear target, shuffle-null ≈ 0, RTG resets."""
    rng = np.random.default_rng(0)
    H = rng.standard_normal((2000, 50)).astype(np.float64)
    W = rng.standard_normal((50, 1))
    y_lin = H @ W + 0.01 * rng.standard_normal((2000, 1))
    y_ind = rng.standard_normal((2000, 1))
    r = ridge_multi(H, {"lin": y_lin, "ind": y_ind}, lam=1.0)
    assert r["lin"] > 0.98 and abs(r["ind"]) < 0.1, r
    perm = rng.permutation(2000)
    rs = ridge_multi(H, {"lin": y_lin}, lam=1.0, perm=perm)
    assert abs(rs["lin"]) < 0.1, rs                          # shuffle-null ≈ 0
    # RTG resets at terminals
    rew = np.array([-1, -1, -1, -1]); term = np.array([0, 1, 0, 1])
    rtg = compute_rtg(rew, term, 0.99)
    assert abs(rtg[1] - (-1.0)) < 1e-6 and abs(rtg[0] - (-1 - 0.99)) < 1e-6, rtg
    assert (steps_to_end(term) == np.array([1, 0, 1, 0])).all()
    v, _ = verdict({"RTG": .6, "steps_to_end": .1, "goal_n_in_place": .1, "goal_dist_sum": .1,
                    "joint_vel": .8, "joint_pos": .8, "raw_cube_pos": .8},
                   {"RTG": .1, "steps_to_end": .1, "goal_n_in_place": .1, "goal_dist_sum": .1,
                    "joint_vel": .8, "joint_pos": .8, "raw_cube_pos": .8}, 0.7)
    assert v == "VALUE_ORGANIZATION", v
    print("[selftest] GATE S2 PASS — ridge recovers linear, shuffle≈0, RTG resets, verdict logic")


if __name__ == "__main__":
    _selftest()
