"""Cross-seed control-subspace convergence — π-Jacobian subspace + algebra.

Spec: research/2026-05-28_control_subspace_convergence_spec.md

Each cube seed shares the SAME frozen substrate `f`; only the trained interface
g_s + readout heads differ. So whatever successful seeds converge on *reading* is
the substrate-given borrowed geometry. We extract each seed's control subspace
`U_s` ⊂ R^d (d=5376 = pooled substrate-output dim) as the top eigenvectors of the
π-readout sensitivity Gram, then measure cross-seed overlap vs chance.

NO TRAINING. The Jacobian is forward+backward to get ∂π(H)/∂H (no .step()).
Validation (modal) is policy rollouts projecting H onto U_s's complement.

H = enc_pi(state,goal) pooled last-token (d=5376, fp32) — exactly what pi_head
consumes. π readout = pi_head(H)[..., :action_dim] (the acting mean).
"""

from __future__ import annotations

import numpy as np
import torch

D_EXPECT = 5376   # substrate output dim (Gemma 4 31B hidden) — fail loud if not


# ---------- extraction (Modal: forward + backward, no optimizer) ----------
def _pi_mean(shell, H: torch.Tensor) -> torch.Tensor:
    """π readout consumed-from-H: action mean. H:(B,d) → (B,action_dim)."""
    out = shell.pi_head(H)
    return out[..., : shell.action_dim]


def jacobian_gram(shell, states, goals, action_dim, dev, chunk=256):
    """G_s = Σ_i J_i^T J_i  where J_i = ∂π(H_i)/∂H_i  (action_dim × d).

    H captured as a leaf (detached from the slice forward) so the gradient is
    w.r.t. the substrate-output activation, not the state. fp32 accumulation.
    """
    n = states.shape[0]
    G = None
    for s in range(0, n, chunk):
        st, go = states[s : s + chunk], goals[s : s + chunk]
        with torch.no_grad():
            H = shell.enc_pi(st, go)                 # (b,d) fp32, slice forward
        H = H.detach().requires_grad_(True)
        mean = _pi_mean(shell, H)                    # (b,action_dim)
        J = torch.stack(
            [torch.autograd.grad(mean[:, j].sum(), H, retain_graph=(j < action_dim - 1))[0]
             for j in range(action_dim)],
            dim=1,
        )                                            # (b,action_dim,d)
        Gb = torch.einsum("bad,bae->de", J, J)       # (d,d)
        G = Gb if G is None else G + Gb
    return G                                          # (d,d) fp32


def subspace_from_gram(G: torch.Tensor, trace_frac=0.90, k_save=1024):
    """eigh(G) → (U top-k_save, eigvals desc, k_s capturing trace_frac, trace).

    k_s = smallest k whose top-k eigenvalues capture trace_frac of trace(G) =
    seed's effective control rank.
    """
    evals, evecs = torch.linalg.eigh(G)              # ascending
    evals = evals.flip(0).clamp_min(0)               # descending, clamp tiny neg
    evecs = evecs.flip(1)                            # cols match evals
    trace = float(evals.sum())
    cum = torch.cumsum(evals, 0) / max(trace, 1e-30)
    k_s = int((cum < trace_frac).sum().item()) + 1
    K = min(k_save, evecs.shape[1])
    U = evecs[:, :K].contiguous()                    # (d,K) orthonormal
    return U, evals, k_s, trace


# ---------- subspace algebra (pure; importable locally, no GPU) ----------
def overlap(U: np.ndarray, V: np.ndarray) -> float:
    """(1/k)·‖U^T V‖_F²  ∈ [0,1] — mean squared principal-angle cosine.
    U,V orthonormal (d×k). Self-overlap = 1.0."""
    k = U.shape[1]
    M = U.T @ V
    return float((M * M).sum() / k)


def chance(k: int, d: int) -> float:
    """Expected overlap of two random k-subspaces of R^d."""
    return k / d


def overlap_matrix(Us, k: int) -> np.ndarray:
    """Pairwise overlap at common rank k for a list of (d,K) subspaces."""
    n = len(Us)
    O = np.eye(n)
    for i in range(n):
        for j in range(i + 1, n):
            o = overlap(Us[i][:, :k], Us[j][:, :k])
            O[i, j] = O[j, i] = o
    return O


def consensus(Us_high, k: int):
    """Average projector P̄ = mean_s U_s U_s^T over HIGH seeds; eig.
    Eigvecs with eigval ≥ 0.7 = directions ALL high seeds read.
    Returns (eigvals desc, eigvecs desc) of the d×d projector."""
    d = Us_high[0].shape[0]
    P = np.zeros((d, d), dtype=np.float32)           # f32: 5376² eig fits a laptop
    for U in Us_high:
        Uk = U[:, :k].astype(np.float32)
        P += Uk @ Uk.T
    P /= len(Us_high)
    evals, evecs = np.linalg.eigh(P)                 # ascending
    return evals[::-1], evecs[:, ::-1]


def consensus_alignment(U_s, cons_vecs, dim, k: int) -> float:
    """Overlap of seed subspace U_s(k) with the consensus subspace (top `dim`
    consensus eigvecs). If dim==0 → 0."""
    if dim == 0:
        return 0.0
    C = cons_vecs[:, :dim]                            # (d,dim) orthonormal
    return overlap(U_s[:, :k], C)


# ---------- validation projection (Modal rollouts) ----------
def project_out_hook(U: torch.Tensor | None):
    """forward_hook on enc_pi: H' = H − (H U) U^T (remove subspace U).
    U=None or k=0 → identity (the 0-dim anchor)."""
    def hook(module, args, output):
        if U is None or U.shape[1] == 0:
            return output
        H = output                                   # (B,d) fp32
        return H - (H @ U) @ U.T
    return hook


def random_orthonormal(d: int, k: int, gen: torch.Generator, dev) -> torch.Tensor:
    """Random orthonormal d×k (matched-rank null subspace)."""
    A = torch.randn(d, k, generator=gen, device=dev, dtype=torch.float32)
    Q, _ = torch.linalg.qr(A)
    return Q[:, :k].contiguous()


# ---------- verdict (pure; §1 decision rule) ----------
def verdict(within_high, high_low, chance_v, consensus_dim):
    """§1 rule, verbatim:
      CONVERGENT: within_high ≥ 10×chance AND ≥ 2×high_low AND consensus_dim ≥ 1
      DIVERGENT : within_high ≤ 2×chance
      else      : AMBIGUOUS"""
    if within_high >= 10 * chance_v and within_high >= 2 * high_low and consensus_dim >= 1:
        return "CONVERGENT"
    if within_high <= 2 * chance_v:
        return "DIVERGENT"
    return "AMBIGUOUS"


def _selftest():
    """GATE S1+S2 — algebra on hand-checkable toy subspaces."""
    rng = np.random.default_rng(0)
    d, k = 200, 5
    # identical subspace → overlap 1.0 ; orthonormal self-check
    A = np.linalg.qr(rng.standard_normal((d, k)))[0][:, :k]
    assert abs(overlap(A, A) - 1.0) < 1e-9, overlap(A, A)
    assert np.allclose(A.T @ A, np.eye(k), atol=1e-9)
    # two random k-subspaces → overlap ≈ chance = k/d
    ovs = []
    for _ in range(200):
        B = np.linalg.qr(rng.standard_normal((d, k)))[0][:, :k]
        C = np.linalg.qr(rng.standard_normal((d, k)))[0][:, :k]
        ovs.append(overlap(B, C))
    m = float(np.mean(ovs))
    assert abs(m - chance(k, d)) < 0.5 * chance(k, d), (m, chance(k, d))
    # verdict logic
    assert verdict(0.5, 0.05, 0.001, 3) == "CONVERGENT"
    assert verdict(0.0015, 0.001, 0.001, 0) == "DIVERGENT"
    assert verdict(0.05, 0.04, 0.001, 1) == "AMBIGUOUS"
    print(f"[selftest] GATE S1/S2 PASS — overlap(self)=1.0, mean_rand={m:.5f} "
          f"≈ chance={chance(k, d):.5f}")


if __name__ == "__main__":
    _selftest()
