"""Horizon-Resolved Control-Importance Map.

Spec: research/2026-05-27_horizon_importance_spec.md

Phase 0 (FREE, local, no GPU): re-analyze existing per-head rankings to resolve
whether cube/L26 control is crystallized (closed-loop) or distributed —
the head-ablation probe used single-step divergence (a weak proxy, ρ=0.36 vs
rollout). Four rankings:
  A  = supervised binary-copy ablation (copy_s42, bit_err@len120)
  B  = single-step policy divergence (head_ablation imp_mean)
  ΔV = |ΔV| under head ablation (head_ablation dV — collected, now analyzed)
  C  = cube rollout-ablation success-drop (m1a / fig17)  ← the closed-loop truth

Phase 1 (paid, conditional on GATE P0) = horizon sweep; added only if triggered.
NO training; Phase 0 is pure numpy.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .head_ablation import participation_ratio, spearman, zscores

NAMED = {26: [28], 27: [28, 2, 3], 28: [2]}


def load_phase0(ha_raw: str, copy_json: str, m1a_dir: str,
                task: str = "cube", layer: int = 26) -> dict:
    """Load the four per-head rankings for (task, layer). C is rollout drop
    = baseline_success − ablated_success (positive = ablation hurts control)."""
    z = np.load(ha_raw, allow_pickle=True)
    ti = list(z["task_labels"]).index(task)
    n_heads = int(z["n_heads"][ti])
    B = z["imp_mean"][ti].astype(float)
    dV = z["dV"][ti].astype(float)
    dQ = z["dQ"][ti].astype(float)

    ab = json.loads(Path(copy_json).read_text())["ablations"]
    a_by_head = {a["head"]: float(a["bit_err"]["120"]) for a in ab if a.get("layer_idx") == layer}
    A = np.array([a_by_head[h] for h in range(n_heads)]) if len(a_by_head) >= n_heads else None

    base_f = Path(m1a_dir) / "baseline.json"
    C = None
    base = None
    if base_f.exists():
        base = json.loads(base_f.read_text())["success_rate"]
        rows = {}
        ok = True
        for h in range(n_heads):
            hf = Path(m1a_dir) / f"L{layer}.{h}.json"
            if not hf.exists():
                ok = False; break
            rows[h] = base - json.loads(hf.read_text())["success_rate"]
        C = np.array([rows[h] for h in range(n_heads)]) if ok else None
    return {"A": A, "B": B, "dV": dV, "dQ": dQ, "C": C, "base": base,
            "n_heads": n_heads, "layer": layer, "task": task}


def run_phase0(ha_raw: str, copy_json: str, m1a_dir: str,
               task: str = "cube", layer: int = 26) -> dict:
    """Compute PR / named-head z / Spearman matrix; apply the §1 Phase-0 rule."""
    d = load_phase0(ha_raw, copy_json, m1a_dir, task, layer)
    n = d["n_heads"]
    named = [h for h in NAMED.get(layer, [])]
    # importance vectors (clip C/ΔV to ≥0 — control-importance is non-negative;
    # a head that *improves* control when removed has zero control-importance).
    vecs = {"A": d["A"], "B": d["B"], "dV": np.clip(d["dV"], 0, None),
            "C": None if d["C"] is None else np.clip(d["C"], 0, None)}

    pr = {k: (participation_ratio(v) if v is not None else None) for k, v in vecs.items()}
    znamed = {}
    for k, v in vecs.items():
        if v is None:
            znamed[k] = None; continue
        zz = zscores(v)
        znamed[k] = {f"L{layer}.{h}": {"z": float(zz[h]),
                                       "rank": int(np.argsort(-v).argsort()[h]) + 1,
                                       "imp": float(v[h])} for h in named}

    # Spearman matrix over {A,B,ΔV,C} (raw vectors, present pairs)
    order = ["A", "B", "dV", "C"]
    raw = {"A": d["A"], "B": d["B"], "dV": d["dV"], "C": d["C"]}
    rho = {}
    for i, a in enumerate(order):
        for b in order[i + 1:]:
            if raw[a] is not None and raw[b] is not None:
                rho[f"{a}_{b}"] = spearman(raw[a], raw[b])

    # ---- GATE P0 (§1 Phase-0 table) ----
    verdict = "AMBIGUOUS"
    dV_proxy = False
    note = []
    if pr["C"] is not None:
        z28_C = znamed["C"].get(f"L{layer}.28", {}).get("z") if layer == 26 else None
        crystallized_C = pr["C"] <= 0.25 * n and (z28_C is not None and z28_C >= 2.0)
        diffuse_C = pr["C"] >= 0.5 * n
        if crystallized_C:
            verdict = "CRYSTALLIZED_CLOSED_LOOP"
        elif diffuse_C:
            verdict = "DISTRIBUTED"
        # ΔV free-proxy check
        if rho.get("dV_C", 0) >= 0.6 and pr["dV"] <= 0.25 * n:
            dV_proxy = True
    else:
        note.append("C (rollout) absent → Phase 1 mandatory for closed-loop answer")

    return {"d": d, "vecs": vecs, "raw": raw, "PR": pr, "z_named": znamed,
            "spearman": rho, "verdict": verdict, "dV_is_valid_proxy": dV_proxy,
            "n_heads": n, "layer": layer, "task": task, "notes": note}


# ============================ Phase 1 (paid, on Modal) ======================
# k-step trajectory divergence under in-context head ablation. Rollouts are
# INFERENCE only (no backward/optimizer). Reuses the fig17 ablation hooks +
# the evaluate_iql rollout pattern. NOT run unless GATE P0 triggers it.

def _rollout_states(agent, env, seed, k_max, ds, dev, install_hooks=None):
    """Deterministic policy rollout from reset(seed); returns states[k_max, dim].
    After episode termination the final state is held (frozen) for later k."""
    import numpy as np
    import torch
    obs, _ = env.reset(seed=seed)
    obs = np.asarray(obs, dtype=np.float32)
    states = np.zeros((k_max, obs.shape[0]), dtype=np.float32)
    g = ((ds.goal - ds.goal_mean) / ds.goal_std).astype(np.float32)
    g_t = torch.from_numpy(g).unsqueeze(0).to(dev)
    handles = install_hooks() if install_hooks else []
    for t in range(k_max):
        s = ((obs - ds.state_mean) / ds.state_std).astype(np.float32)
        s_t = torch.from_numpy(s).unsqueeze(0).to(dev)
        a = agent.sample_action(s_t, g_t, deterministic=True).squeeze(0).cpu().numpy()
        a = np.clip(a, env.action_space.low, env.action_space.high)
        obs, _, term, trunc, _ = env.step(a)
        obs = np.asarray(obs, dtype=np.float32)
        states[t] = obs
        if term or trunc:
            states[t + 1:] = obs
            break
    for h in handles:
        h.remove()
    return states


def phase1_divergence(agent, slice_mod, ds, n_heads, n_starts, k_max, horizons, dev):
    """div[head, start, k] = ||state_ablate − state_base|| / state_scale at each
    horizon, from identical (start, seed). Plus determinism / no-op / ablate-all
    anchors. Reuses install_head_mask_hooks_perlayer (fig17)."""
    import numpy as np
    import torch

    from .head_ablation import _ablate_pre_hook  # same o_proj-slice zeroing as fig17

    agent.eval()
    env = ds.env
    state_scale = (ds.observations.std(0) + 1e-6).astype(np.float32)
    oproj = slice_mod.layers[0].self_attn.o_proj   # single-layer slice (cube L26 / scene L24)
    head_dim = oproj.weight.shape[1] // n_heads
    hi = [k - 1 for k in horizons]  # state index for horizon k

    def masker(kill):
        """kill: int head idx | 'all' | None (no hook = base/no-op)."""
        if kill is None:
            return None
        return lambda: [oproj.register_forward_pre_hook(_ablate_pre_hook(kill, head_dim))]

    @torch.no_grad()
    def roll(seed, install=None):
        return _rollout_states(agent, env, seed, k_max, ds, dev, install)

    # ---- anchors (GATE S3) ----
    b0 = roll(0)
    det = float(np.abs(b0 - roll(0)).max())                       # determinism
    noop = float(np.linalg.norm((roll(0, masker(None))[hi[-1]] - b0[hi[-1]]) / state_scale))
    aa_states = roll(0, masker("all"))
    allabl_curve = np.array([float(np.linalg.norm((aa_states[k] - b0[k]) / state_scale)) for k in hi])

    # ---- main sweep ----
    div = np.zeros((n_heads, n_starts, len(horizons)), dtype=np.float32)
    for i in range(n_starts):
        base = roll(i)
        for h in range(n_heads):
            sh = roll(i, masker(h))
            for ki, k in enumerate(hi):
                div[h, i, ki] = np.linalg.norm((sh[k] - base[k]) / state_scale)
    div_mean = div.mean(axis=1)  # [n_heads, len(horizons)]

    # Anchor at the SHORTEST horizon: in a bounded env state divergence SATURATES
    # by large k (trajectories maximally decorrelate either way), so ablate-all ≈
    # single-head at the ceiling. The "ablate-all >> single" ordering is only
    # meaningful before saturation → check at k=horizons[0]. Gate is evaluated by
    # the caller AFTER persisting (so a fail never discards completed rollouts).
    max_single_k0 = float(div_mean[:, 0].max())
    gate_ok = bool(det <= 1e-5 and noop <= 1e-5 and allabl_curve[0] > max_single_k0)
    gate_msg = (f"det={det:.2e} noop={noop:.2e} ablate_all@k{horizons[0]}={allabl_curve[0]:.3f} "
                f"max_single@k{horizons[0]}={max_single_k0:.3f}")

    return {"div": div, "div_mean": div_mean, "horizons": list(horizons),
            "det": det, "noop": noop, "ablate_all": float(allabl_curve[0]),
            "ablate_all_curve": allabl_curve.tolist(),
            "gate_ok": gate_ok, "gate_msg": gate_msg}


def pr_of_k(div_mean):
    """PR at each horizon over per-head importance. div_mean: [n_heads, n_k]."""
    import numpy as np
    out = []
    for ki in range(div_mean.shape[1]):
        v = div_mean[:, ki]
        out.append(participation_ratio(v))
    return np.array(out)
