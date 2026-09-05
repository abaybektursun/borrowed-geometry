"""Distributed-Control vs Policy-Fragility — matched-norm random null.

Spec: research/2026-05-28_fragility_null_spec.md

Is cube's diffuse head-importance DISTRIBUTED CONTROL (the head's specific
direction matters) or POLICY FRAGILITY (any matched-magnitude perturbation
crashes success)? Test: a matched-norm RANDOM-direction perturbation at the
residual locus vs removing the actual head.

INFERENCE ONLY — fixed policy rolled with perturbations; no optimizer/backward.
Maximally reuses evaluate_iql (the OGBench rollout harness): installing a
forward hook on the slice's o_proj, then calling evaluate_iql (which resets with
seed=ep*1000) gives automatic per-episode pairing across conditions.

Matched locus = o_proj OUTPUT (where head outputs sum into the residual):
  ablate(h)  : output −= contrib_h        (== fig17 zeroing of head h's slice)
  random(h)  : output += r,  ‖r‖ = scale·‖contrib_h‖, fresh random dir per state
where contrib_h(s) = o_proj applied to head h's input slice only.
"""

from __future__ import annotations

import numpy as np
import torch


def make_perturb(mode: str, h: int, head_dim: int, scale: float, gen: torch.Generator):
    """forward_hook on o_proj. mode ∈ {'ablate','random'}; random fresh per call."""
    def hook(module, args, output):
        x = args[0]                                   # [B,T,n_heads*head_dim]
        sl = slice(h * head_dim, (h + 1) * head_dim)
        W = module.weight                             # [hidden, n_heads*head_dim]
        contrib = x[..., sl].float() @ W[:, sl].float().T   # head h's residual contribution
        if mode == "ablate":
            return output - contrib.to(output.dtype)
        r = torch.randn(contrib.shape, generator=gen, device=contrib.device, dtype=torch.float32)
        r = r / r.norm(dim=-1, keepdim=True).clamp_min(1e-8) * (contrib.norm(dim=-1, keepdim=True) * scale)
        return output + r.to(output.dtype)
    return hook


@torch.no_grad()
def _eval(agent, ds, n, dev):
    from src.train_iql_ogbench import evaluate_iql
    ev = evaluate_iql(agent, ds.env, ds.state_mean, ds.state_std,
                      ds.goal_mean, ds.goal_std, ds.goal,
                      num_episodes=n, max_ep_len=1000, device=dev)
    return np.asarray(ev["all_successes"], dtype=np.float32), float(ev["success_rate"])


def run_fragility(agent, slice_mod, ds, n_heads, n_start, n_draws, dev,
                  heads=None, dose_heads=None, norms=(0, 0.5, 1, 2, 5),
                  gate=None, checkpoint=None) -> dict:
    """Paired (by episode seed) success under intact / ablate(h) / random(h)×draws,
    + dose + anchors. `gate(zero_drop, big_drop, base)` is called BEFORE the head
    sweep (fail fast on a broken harness); `checkpoint(partial_dict)` is called
    after EACH head (persist so a timeout never discards paid rollouts)."""
    agent.eval()
    oproj = slice_mod.layers[0].self_attn.o_proj
    head_dim = oproj.weight.shape[1] // n_heads
    heads = list(range(n_heads)) if heads is None else list(heads)

    intact, base = _eval(agent, ds, n_start, dev)     # [n_start]

    def eval_hook(mode, h, scale, seed):
        gen = torch.Generator(device=dev).manual_seed(seed)
        hk = oproj.register_forward_hook(make_perturb(mode, h, head_dim, scale, gen))
        s, _ = _eval(agent, ds, n_start, dev)
        hk.remove()
        return s

    # ---- anchors FIRST (cheap) → early gate ----
    zero_drop = float((intact - eval_hook("random", heads[0], 0.0, 7)).mean())
    big_drop = float((intact - eval_hook("random", heads[0], 5.0, 8)).mean())
    if gate is not None:
        gate(zero_drop, big_drop, base)

    def pack(done):
        return {
            "heads": done, "base": base, "intact": intact,
            "succ_ablate": np.stack([succ_ablate[h] for h in done]),       # [H,n_start]
            "succ_random": np.stack([succ_random[h] for h in done]),       # [H,n_draws,n_start]
            "drop_ablate": np.array([float((intact - succ_ablate[h]).mean()) for h in done]),
            "drop_random": np.array([float((intact - succ_random[h].mean(0)).mean()) for h in done]),
            "zero_drop": zero_drop, "big_drop": big_drop,
            "dose_heads": list(dose.keys()), "dose": [dose[h] for h in dose], "norms": list(norms),
        }

    # ---- head sweep (persist after each) ----
    succ_ablate, succ_random, dose = {}, {}, {}
    for h in heads:
        succ_ablate[h] = eval_hook("ablate", h, 1.0, 0)                    # deterministic
        succ_random[h] = np.stack([eval_hook("random", h, 1.0, 100 + d) for d in range(n_draws)])
        if checkpoint is not None:
            checkpoint(pack([x for x in heads if x in succ_ablate]))

    # ---- dose-response ----
    if dose_heads:
        for h in dose_heads:
            dose[h] = [0.0 if sc == 0 else float((intact - eval_hook("random", h, sc, 300 + int(sc * 10))).mean())
                       for sc in norms]
    return pack(heads)


# ---- metrics (pure; importable locally) ----
def selectivity(drop_ablate: np.ndarray, drop_random: np.ndarray) -> float:
    mr = float(drop_random.mean())
    return float(drop_ablate.mean() / mr) if abs(mr) > 1e-9 else float("inf")


def paired_diff_p(drop_ablate: np.ndarray, drop_random: np.ndarray) -> float:
    """One-sided paired t-test over heads: is drop_ablate − drop_random > 0?
    Returns p (normal approx; no scipy dep)."""
    import math
    d = drop_ablate - drop_random
    n = len(d)
    sd = d.std(ddof=1)
    if sd < 1e-12:
        return 0.0 if d.mean() > 0 else 1.0
    t = d.mean() / (sd / math.sqrt(n))
    # one-sided normal-approx survival function
    return float(0.5 * math.erfc(t / math.sqrt(2)))


def verdict(drop_ablate: np.ndarray, drop_random: np.ndarray):
    """§1 rule. Edge case (not in spec): mean drop_random ≤ 0 means a matched-norm
    random perturbation does NOT reduce success → the ratio is ill-defined, and
    FRAGILITY (which requires random to hurt ~equally) cannot hold. We classify
    via the paired test instead and flag `degenerate` for human review."""
    sel = selectivity(drop_ablate, drop_random)
    p = paired_diff_p(drop_ablate, drop_random)
    ma, mr = float(drop_ablate.mean()), float(drop_random.mean())
    degenerate = mr <= 0
    if degenerate:
        v = "DISTRIBUTED_CONTROL" if (ma > 0 and p < 0.05) else "AMBIGUOUS"
    elif sel >= 2.0 and p < 0.05:
        v = "DISTRIBUTED_CONTROL"
    elif 0 < sel <= 1.3:
        v = "FRAGILITY"
    else:
        v = "AMBIGUOUS"
    return v, sel, p, degenerate


def _selftest():
    """GATE S2 — selectivity + paired diff on a hand-computable 2-head toy."""
    da = np.array([0.6, 0.4]); dr = np.array([0.2, 0.2])
    assert abs(selectivity(da, dr) - 2.5) < 1e-9, selectivity(da, dr)
    v, sel, p, degen = verdict(da, dr)
    assert abs(sel - 2.5) < 1e-9 and v == "DISTRIBUTED_CONTROL" and not degen
    print(f"[selftest] GATE S2 PASS — selectivity={sel:.2f} p={p:.3f}")


if __name__ == "__main__":
    _selftest()
