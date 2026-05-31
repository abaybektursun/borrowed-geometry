"""W12 — Gain vs Routing decomposition of a weight delta (prereg §3, fp64, instrument-free).

ΔW = W_after − W_before, put in W_before's SVD basis (W_before = U Σ Vᵀ); M = Uᵀ ΔW V.
Orthonormal U,V ⇒ exact energy split  ‖ΔW‖²_F = ‖M‖² + ‖ΔW_⊥‖²:

  gain          = ‖diag(M)‖²       rescale each EXISTING pairing v_i → u_i
  in-span route = ‖offdiag(M)‖²    cross-couple v_j → u_i (i≠j) among EXISTING directions
  out-of-span   = ‖ΔW‖² − ‖M‖²     energy outside W_before's span (intruder dimensions)

Metrics vs the §5 matched-random null (raw fractions are dimension-dominated — a random ΔW is
~1−1/r "routing" for free — so we ALWAYS report enrichment over the null, never the raw fraction):

  E_gain  = (gain / in_span) / (1/r) = (gain / in_span) · r      gain-enrichment over the 1/r null
  C_route = (top-k offdiag energy / offdiag energy)
            / (k(k−1)/(r(r−1)))                                  routing concentration over uniform
  f_perp  = out_of_span / ‖ΔW‖²                                  out-of-span fraction
            (meaningful only when U or V is incomplete — rectangular; ≡0 for square full-rank, §3)

fp64 MANDATE (repo spectral-roundoff trap — modal_b200_ogbench_gotchas): every SVD / projection /
energy sum runs in float64. The gain (diagonal) energy is small vs the total and is exactly where
fp32 roundoff would masquerade as signal; the §9-1c reconstruction-identity assert guards it.

Pure functions, plain JSON-able dicts, no try/except (fail loud). Heavy imports live inside the
functions so this module py_compiles on the control plane without torch installed.
"""
from __future__ import annotations


# Gemma2 decoder weight-matrix projection types (the §2 unit of analysis: 26 layers × 7).
PROJECTION_TYPES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def fine_type(key: str) -> str:
    """Map a decoder state_dict key to its projection type (or 'norm'/'other')."""
    for t in PROJECTION_TYPES:
        if t in key:
            return t
    if "norm" in key:
        return "norm"
    return "other"


def _svd_fp64(w):
    """fp64 thin SVD of a 2-D matrix. Returns U (m×r), s (r), Vh (r×n), V (n×r), r=min(m,n)."""
    import torch
    assert w.ndim == 2, f"gain_routing needs a 2-D matrix, got shape {tuple(w.shape)}"
    U, s, Vh = torch.linalg.svd(w.detach().to(torch.float64), full_matrices=False)
    return U, s, Vh, Vh.transpose(0, 1), s.shape[0]


def decompose(w_before, w_after, top_k=None, degen_rtol=1e-3):
    """Gain/routing/out-of-span energy split of ΔW = w_after − w_before in w_before's SVD basis.

    All math in fp64. Returns a JSON-able dict (energies, fractions, E_gain, optional C_route,
    f_perp, reconstruction residual, degeneracy flag). No null calibration here — that is §5
    (matched_random_delta + the controls job). C_route only when top_k is given.
    """
    import torch

    wb = w_before.detach().to(torch.float64)
    wa = w_after.detach().to(torch.float64)
    assert wb.shape == wa.shape, f"shape mismatch: before {tuple(wb.shape)} after {tuple(wa.shape)}"
    m, n = wb.shape
    dW = wa - wb
    total = (dW ** 2).sum().item()                              # ‖ΔW‖²_F

    U, s, Vh, V, r = _svd_fp64(wb)
    M = U.transpose(0, 1) @ dW @ V                              # r×r, exact (orthonormal U,V)
    gain = (torch.diagonal(M) ** 2).sum().item()
    in_span = (M ** 2).sum().item()                            # = ‖projection of ΔW onto span‖²
    route = in_span - gain                                     # ‖offdiag(M)‖²
    out_of_span = total - in_span

    # §9-1c reconstruction identity: U M Vᵀ must equal the INDEPENDENT in-span projection
    # (U Uᵀ) ΔW (V Vᵀ) to fp64 roundoff. recon_vs_full ≈ 0 only when U,V complete (square full-rank).
    recon = U @ M @ Vh
    dW_par = (U @ U.transpose(0, 1)) @ dW @ (V @ Vh)
    denom = total ** 0.5
    recon_residual = (recon - dW_par).norm().item() / denom if denom > 0 else 0.0
    recon_vs_full = (recon - dW).norm().item() / denom if denom > 0 else 0.0

    e_gain = (gain / in_span) * r if in_span > 0 else float("nan")  # E[gain/in_span|random]=1/r
    f_perp = out_of_span / total if total > 0 else float("nan")

    # degeneracy: near-equal singular values make in-block U,V rotation non-identifiable (fakes
    # routing). Flag adjacent pairs with relative gap < degen_rtol (handled at subspace level, §5).
    s_list = s.tolist()
    smax = s_list[0] if (r and s_list[0] > 0) else 1.0
    n_degenerate_pairs = sum(1 for i in range(r - 1)
                             if (s_list[i] - s_list[i + 1]) / smax < degen_rtol)

    out = {
        "shape": [int(m), int(n)], "rank_r": int(r), "is_square_full_rank": bool(m == n),
        "frob_dW_sq": total, "frob_dW": denom,
        "gain_energy": gain, "route_energy": route,
        "in_span_energy": in_span, "out_of_span_energy": out_of_span,
        "gain_frac": gain / total if total > 0 else float("nan"),
        "route_frac": route / total if total > 0 else float("nan"),
        "in_span_frac": in_span / total if total > 0 else float("nan"),
        "f_perp": f_perp, "E_gain": e_gain,
        "recon_residual": recon_residual, "recon_vs_full": recon_vs_full,
        "n_degenerate_pairs": int(n_degenerate_pairs), "degen_rtol": degen_rtol,
    }

    if top_k is not None and route > 0 and r >= 2:
        k = int(min(top_k, r))
        block = M[:k, :k]
        block_off = (block ** 2).sum().item() - (torch.diagonal(block) ** 2).sum().item()
        uniform = (k * (k - 1)) / (r * (r - 1))
        out["C_route"] = (block_off / route) / uniform if uniform > 0 else float("nan")
        out["C_route_top_k"] = k

    return out


# ===========================================================================
# §5 controls — the matched-random null + the synthetic positive-control planters.
# ===========================================================================

def matched_random_delta(shape, frob_norm, generator, dtype=None):
    """§5 N3 null draw: a Gaussian ΔW matched in SHAPE and Frobenius norm to a real ΔW. Its
    expected raw split is gain ≈ 1/r, routing ≈ 1−1/r — raw 'routing-dominant' is the null by
    dimension-counting. Caller draws ≥30 for the percentile band (the controls job, not here)."""
    import torch
    m, n = shape
    z = torch.randn(m, n, generator=generator, dtype=torch.float64)
    z = z * (frob_norm / z.norm().clamp_min(1e-30))
    return z if dtype is None else z.to(dtype)


def plant_gain(w_before, generator):
    """§5 positive control (a): pure-gain ΔW = U diag(g) Vᵀ → decompose must give gain_frac ≈ 1."""
    import torch
    U, s, Vh, V, r = _svd_fp64(w_before)
    g = torch.randn(r, generator=generator, dtype=torch.float64)
    return U @ torch.diag(g) @ Vh


def plant_routing(w_before, generator):
    """§5 positive control (b): pure-routing ΔW = U R Vᵀ, R off-diagonal only → route_frac ≈ 1."""
    import torch
    U, s, Vh, V, r = _svd_fp64(w_before)
    R = torch.randn(r, r, generator=generator, dtype=torch.float64)
    R.fill_diagonal_(0.0)
    return U @ R @ Vh


def plant_out_of_span(w_before, generator):
    """§5 positive control (c): pure-out-of-span ΔW orthogonal to W_before's span → f_perp ≈ 1.
    Requires a RECTANGULAR w_before (square full-rank ⇒ complete U,V ⇒ no orthogonal complement).
    z − (U Uᵀ) z (V Vᵀ) has Uᵀ(·)V = 0 by construction, so all its energy is out-of-span."""
    import torch
    U, s, Vh, V, r = _svd_fp64(w_before)
    m, n = w_before.shape
    assert m != n, "out-of-span control needs a rectangular matrix (square full-rank ⇒ f_perp≡0)"
    z = torch.randn(m, n, generator=generator, dtype=torch.float64)
    return z - (U @ U.transpose(0, 1)) @ z @ (V @ Vh)
