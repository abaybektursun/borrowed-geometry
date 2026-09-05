"""Destroy-Direction Diagnostic — does the IQL control gradient DESTROY the
borrowed Gemma manifold, or move within geometry-preserving (isometric)
directions?

Spec: research/2026-05-27_destroy_direction_diagnostic_spec.md

THIS IS A MEASUREMENT, NOT TRAINING. One forward + one backward per batch to
obtain gradients, then analyze. No optimizer, no .step(), no training loop.
Fail loud — no try/except, no silent fallbacks.

The spec assumes a single slice-output H. The architecture has THREE slice
taps (enc_v / enc_q / enc_pi), and `total = v_loss + c_loss + a_loss` sends
gradient into each tap independently (cross-terms are no_grad). So
`grad(L_iql, H)` decomposes cleanly per head; we measure all three and report
each (a head-split is itself a finding, not averaged away). The statistic
(`destruction_ratio`, `df`) is unchanged — only applied to the 3 real taps.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor

HEADS = ("v", "q", "pi")


# ---- §2 exact math (pre-registered — DO NOT ALTER) ----
def cos_gram(X: Tensor) -> Tensor:
    """Faithful MPS Gram = cosine similarity (L2-normalize rows first)."""
    Xn = X / X.norm(dim=1, keepdim=True).clamp_min(1e-8)
    return Xn @ Xn.T  # (B, B) pairwise cosine = the manifold


def _destruction(H: Tensor, H2: Tensor) -> float:
    """Relative MANIFOLD change / relative REPRESENTATION change, H -> H2.
    0 = pure isometry, larger = more destructive."""
    dH = (H2 - H).norm() / H.norm()
    G = cos_gram(H)
    dG = (cos_gram(H2) - G).norm() / G.norm()
    return (dG / dH).item()


def destruction_ratio(H: Tensor, g: Tensor, eps: float) -> float:
    """Destruction along a linear step -eps*g."""
    return _destruction(H, H - eps * g)


def _eps_for(H: Tensor, d: Tensor) -> float:
    """Scale-matched tiny step: ||eps*d|| = 1e-3 * ||H||  (per direction)."""
    return 1e-3 * (H.norm() / d.norm()).item()


# ---- gradient capture (reuse the real IQL losses; no reimplementation) ----
def grads_wrt_H(agent, batch: dict) -> dict:
    """Return {head: (H, g)} where H is the slice-output the head consumes and
    g = grad(total IQL loss, H). H and g are detached float32.

    Hooks capture the grad-enabled forward of each encoder. Each encoder is
    also called under no_grad inside other loss terms; those outputs have
    requires_grad=False and are ignored, so exactly one H is captured per head.
    """
    captured: dict[str, Tensor] = {}

    def mk(name):
        def hook(_mod, _inp, out):
            if out.requires_grad:
                if name in captured:
                    raise RuntimeError(f"{name}: captured twice — grad-enabled "
                                       "forward fired more than once")
                captured[name] = out
        return hook

    handles = [
        agent.enc_v.register_forward_hook(mk("v")),
        agent.enc_q.register_forward_hook(mk("q")),
        agent.enc_pi.register_forward_hook(mk("pi")),
    ]
    total = agent.value_loss(batch) + agent.critic_loss(batch) + agent.actor_loss(batch)
    Hs = [captured[h] for h in HEADS]
    gs = torch.autograd.grad(total, Hs)
    for hd in handles:
        hd.remove()
    return {h: (H.detach().float(), g.detach().float()) for h, H, g in zip(HEADS, Hs, gs)}


# ---- the three R's for one (H, g) pair ----
# All destruction math runs in FLOAT64. The spec's fp32 rule was to avoid bf16
# corrupting the Gram; fp64 is uniform higher precision (strictly better, not
# mixed). It matters for the isometric anchor only: an exact rotation preserves
# the Gram, but the fp32 H@Q matmul carries ~1e-6 roundoff which, divided by the
# tiny dH~1e-3 step, floors R_iso at ~1.7e-3 and fails the calibration gate. In
# fp64 R_iso -> ~5e-5 (true isometric invariance). R_real/R_rand are dominated by
# real signal (>>floor) so df is unchanged (verified locally + on B200).
def R_real(H: Tensor, g: Tensor) -> float:
    Hd, gd = H.double(), g.double()
    return destruction_ratio(Hd, gd, _eps_for(Hd, gd))


def make_rotation(H: Tensor, gen: torch.Generator) -> Tensor:
    """EXACT orthogonal Q = expm(-eps*A) in fp64, A antisymmetric (=> expm
    orthogonal), eps scale-matched so H@Q is a ~1e-3 relative step. cos_gram is
    rotation-invariant => cos_gram(H@Q) == cos_gram(H) to fp64 precision. Built
    once, reused — the deterministic isometric correctness anchor."""
    d = H.shape[1]
    Hd = H.double()
    M = torch.randn(d, d, generator=gen, device=H.device, dtype=torch.float64)
    A = M - M.T
    eps = _eps_for(Hd, Hd @ A)
    return torch.linalg.matrix_exp(-eps * A)  # fp64 orthogonal


def R_iso(H: Tensor, Q: Tensor) -> float:
    """Destruction along an EXACT fp64 rotation H@Q — must be ~0 (the anchor)."""
    Hd = H.double()
    return _destruction(Hd, Hd @ Q)


def R_rand(H: Tensor, g: Tensor, gen: torch.Generator, n_draws: int = 8) -> float:
    """Chance-level destruction: random directions rescaled to ||g||, averaged."""
    Hd = H.double()
    gnorm = g.double().norm()
    vals = []
    for _ in range(n_draws):
        gr = torch.randn(Hd.shape, generator=gen, device=Hd.device, dtype=torch.float64)
        gr = gr * (gnorm / gr.norm())
        vals.append(destruction_ratio(Hd, gr, _eps_for(Hd, gr)))
    return float(np.mean(vals))


def eps_stability(H: Tensor, g: Tensor) -> list[float]:
    """R_real at eps ratios {1e-2, 1e-3, 1e-4}; must agree within +-10%."""
    Hd, gd = H.double(), g.double()
    base = Hd.norm() / gd.norm()
    return [destruction_ratio(Hd, gd, float(r * base)) for r in (1e-2, 1e-3, 1e-4)]


# ---- one config: loop N batches, collect per-head raw arrays ----
def run_config(agent, sample_batch_fn, n_batches: int, device: str,
               seed: int, label: str, with_samples: bool) -> dict:
    """Returns raw per-head arrays + (optionally) eps-stability and sample
    grams. NO means-only: every per-batch value is persisted (Guardrail 11)."""
    agent.eval()
    gen = torch.Generator(device=device).manual_seed(seed)
    batch_gen = torch.Generator().manual_seed(seed + 1)  # CPU, for index sampling

    R_re = {h: [] for h in HEADS}
    R_is = {h: [] for h in HEADS}
    R_ra = {h: [] for h in HEADS}

    eps_stab = None
    sample_gram = None
    sample_dgram = None
    Q_iso = None  # exact-rotation anchor, built once from the first v-head H

    for i in range(n_batches):
        batch = sample_batch_fn(batch_gen)
        hg = grads_wrt_H(agent, batch)
        if Q_iso is None:
            Q_iso = make_rotation(hg["v"][0],
                                  torch.Generator(device=device).manual_seed(seed + 7))
        for h in HEADS:
            H, g = hg[h]
            R_re[h].append(R_real(H, g))
            R_is[h].append(R_iso(H, Q_iso))
            R_ra[h].append(R_rand(H, g, gen))

        if i == 0 and with_samples:
            # eps-stability on the v-head of batch 0 (representative).
            H, g = hg["v"]
            eps_stab = eps_stability(H, g)
            # sample grams (v-head), 128x128 subsample, for F6/F7.
            k = min(128, H.shape[0])
            Hk = H[:k]
            G = cos_gram(Hk)
            eps = _eps_for(Hk, g[:k])
            G2 = cos_gram(Hk - eps * g[:k])
            sample_gram = G.detach().cpu().numpy()
            sample_dgram = (G2 - G).abs().detach().cpu().numpy()

    out = {
        "label": label,
        "R_real": {h: np.asarray(R_re[h]) for h in HEADS},
        "R_iso":  {h: np.asarray(R_is[h]) for h in HEADS},
        "R_rand": {h: np.asarray(R_ra[h]) for h in HEADS},
    }
    if with_samples:
        out["eps_stability"] = np.asarray(eps_stab)
        out["sample_gram"] = sample_gram
        out["sample_dgram"] = sample_dgram

    # per-head df + R_iso gate check
    out["df_per_head"] = {
        h: float(out["R_real"][h].mean() / out["R_rand"][h].mean()) for h in HEADS
    }
    out["df"] = float(np.mean(list(out["df_per_head"].values())))
    out["R_iso_gate_pass"] = bool(all(
        out["R_iso"][h].mean() < 0.10 * out["R_rand"][h].mean() for h in HEADS
    ))
    out["means"] = {
        h: {"R_real": float(out["R_real"][h].mean()),
            "R_iso":  float(out["R_iso"][h].mean()),
            "R_rand": float(out["R_rand"][h].mean())}
        for h in HEADS
    }
    return out
