"""Functional Head-Ablation Map — which attention heads of the frozen slice
causally carry OGBench control.

Spec: research/2026-05-27_head_ablation_map_spec.md

FORWARD-ONLY MEASUREMENT. Ablation = zero a head's contribution to the residual
stream IN CONTEXT (its o_proj-input slice) during a forward pass, read the
changed policy. NO optimizer, NO backward, NO training loop. No head transplant
(input-dependence confound). Fail loud.

Ablation mechanism reuses the o_proj pre-hook pattern from
src/per_head_extractor.py: o_proj input is [B, T, n_heads*head_dim]; zeroing the
slice [h*head_dim:(h+1)*head_dim] removes head h's value-output before the
projection, leaving everything else in context.
"""

from __future__ import annotations

import numpy as np
import torch

from .common import make_batch


def _ablate_pre_hook(h_idx, head_dim: int):
    """forward_pre_hook on o_proj that zeros head h's input slice (or all)."""
    def hook(_module, args):
        x = args[0].clone()
        if h_idx == "all":
            x.zero_()
        else:
            x[..., h_idx * head_dim:(h_idx + 1) * head_dim] = 0.0
        return (x,) + tuple(args[1:])
    return hook


# ---- metrics (pure; importable locally for analysis) ----
def participation_ratio(imp: np.ndarray) -> float:
    """PR = (Σ imp)² / Σ imp²  ∈ [1, n_heads]. Low ⇒ peaked, high ⇒ diffuse."""
    s1 = float(imp.sum()); s2 = float((imp ** 2).sum())
    return s1 * s1 / s2 if s2 > 0 else 0.0


def zscores(imp: np.ndarray) -> np.ndarray:
    return (imp - imp.mean()) / (imp.std() + 1e-12)


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman ρ = Pearson on ranks."""
    ra = a.argsort().argsort().astype(float)
    rb = b.argsort().argsort().astype(float)
    ra = (ra - ra.mean()) / (ra.std() + 1e-12)
    rb = (rb - rb.mean()) / (rb.std() + 1e-12)
    return float((ra * rb).mean())


@torch.no_grad()
def head_importance(agent, oproj, n_heads: int, head_dim: int, ds, idx,
                    dev: str, batch_size: int = 1024) -> dict:
    """Per-head forward-only importance + ΔV/ΔQ + norms + GATE-S3 anchors.

    imp_per_state[h, s] = || (π_ablate_h(s) − π_base(s)) / action_std ||_2
    (action_std = per-dim std of dataset actions → scale-free).
    """
    agent.eval()
    astd = torch.from_numpy((ds.actions.std(0) + 1e-6).astype(np.float32)).to(dev)
    chunks = [idx[i:i + batch_size] for i in range(0, len(idx), batch_size)]
    n_states = len(idx)

    # ---- base pass: π, V, Q (cached) + per-head last-token output norms ----
    cap: dict = {}
    def cap_hook(_m, args):
        cap["preo"] = args[0]
    pi_base, V_base, Q_base = [], [], []
    norm_accum = np.zeros(n_heads); norm_n = 0
    for ch in chunks:
        b = make_batch(ds, ch, dev)
        h = oproj.register_forward_pre_hook(cap_hook)
        pi = agent.pi(b["states"], b["goals"]).mean
        h.remove()
        last = cap["preo"][:, -1, :].float().reshape(len(ch), n_heads, head_dim)  # o_proj input is bf16
        norm_accum += last.norm(dim=2).sum(0).cpu().numpy(); norm_n += len(ch)
        pi_base.append(pi)
        V_base.append(agent.value(b["states"], b["goals"]))
        q1, _ = agent.q(b["states"], b["actions"], b["goals"]); Q_base.append(q1)
    head_norms = norm_accum / norm_n

    # ---- no-op anchor: a second base π pass must reproduce π exactly ----
    noop = []
    for bi, ch in enumerate(chunks):
        b = make_batch(ds, ch, dev)
        pi2 = agent.pi(b["states"], b["goals"]).mean
        noop.append((((pi2 - pi_base[bi]) / astd).norm(dim=1)).cpu().numpy())
    noop_imp = float(np.concatenate(noop).mean())

    # ---- per-head in-context ablation ----
    imp_per_state = np.zeros((n_heads, n_states))
    dV = np.zeros(n_heads); dQ = np.zeros(n_heads)
    for hh in range(n_heads):
        handle = oproj.register_forward_pre_hook(_ablate_pre_hook(hh, head_dim))
        off = 0; dv = []; dq = []
        for bi, ch in enumerate(chunks):
            b = make_batch(ds, ch, dev)
            pa = agent.pi(b["states"], b["goals"]).mean
            imp_per_state[hh, off:off + len(ch)] = (((pa - pi_base[bi]) / astd).norm(dim=1)).cpu().numpy()
            off += len(ch)
            dv.append((agent.value(b["states"], b["goals"]) - V_base[bi]).abs().cpu().numpy())
            qa, _ = agent.q(b["states"], b["actions"], b["goals"]); dq.append((qa - Q_base[bi]).abs().cpu().numpy())
        handle.remove()
        dV[hh] = float(np.concatenate(dv).mean()); dQ[hh] = float(np.concatenate(dq).mean())
    imp_mean = imp_per_state.mean(axis=1)

    # ---- ablate-all anchor ----
    handle = oproj.register_forward_pre_hook(_ablate_pre_hook("all", head_dim))
    aa = []
    for bi, ch in enumerate(chunks):
        b = make_batch(ds, ch, dev)
        pa = agent.pi(b["states"], b["goals"]).mean
        aa.append((((pa - pi_base[bi]) / astd).norm(dim=1)).cpu().numpy())
    handle.remove()
    ablate_all_imp = float(np.concatenate(aa).mean())

    # ---- GATE S3 (HARD) ----
    assert noop_imp <= 1e-5, \
        f"GATE S3 FAIL: no-op imp={noop_imp:.2e} > 1e-5 — forward nondeterministic or mis-hooked"
    assert ablate_all_imp > imp_mean.max(), \
        f"GATE S3 FAIL: ablate-all {ablate_all_imp:.4f} not > max single-head {imp_mean.max():.4f}"

    return {"imp_per_state": imp_per_state, "imp_mean": imp_mean,
            "dV": dV, "dQ": dQ, "head_norms": head_norms,
            "noop_imp": noop_imp, "ablate_all_imp": ablate_all_imp}


def _selftest():
    """GATE S2 — PR/z on a hand-computable 2-head toy."""
    imp = np.array([3.0, 1.0])
    # PR = (4)²/(9+1) = 16/10 = 1.6
    assert abs(participation_ratio(imp) - 1.6) < 1e-9, participation_ratio(imp)
    z = zscores(imp)  # mean 2, std 1 → [1, -1]
    assert abs(z[0] - 1.0) < 1e-9 and abs(z[1] + 1.0) < 1e-9, z
    # spearman of identical orders = 1, reversed = -1
    a = np.array([1., 2., 3., 4.])
    assert abs(spearman(a, a) - 1.0) < 1e-9
    assert abs(spearman(a, a[::-1]) + 1.0) < 1e-9
    print("[selftest] GATE S2 PASS — PR/z/spearman match hand-computed")


if __name__ == "__main__":
    _selftest()
