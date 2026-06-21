"""Local analysis + figures for the horizon-importance probe (no GPU).

Phase 0 (always): {A,B,ΔV,C} Spearman matrix (F3) + ΔV-vs-rollout (F5) + GATE P0
verdict. Phase 1 (if results_dir/raw.npz present): PR(k) curve (F1), head×horizon
heatmap (F2), ρ(div@k, C) validation (F4), and the §1 Phase-1 verdict.

    python scripts/plot_horizon_importance.py <results_dir> [ha_raw] [ranking_repo]
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.diagnostics.horizon_importance import run_phase0
from src.diagnostics.head_ablation import participation_ratio, spearman

plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 150, "font.size": 9})


def _phase1(z, C, fig):
    """Compute Phase-1 metrics + verdict from raw.npz; draw F1/F2/F4."""
    tasks = [str(t) for t in z["task_labels"]]
    ks = [int(k) for k in z["horizons"]]
    n_heads = int(z["n_heads"][0])
    half = 0.5 * n_heads

    PR = {t: [float(x) for x in z["PR_of_k"][ti]] for ti, t in enumerate(tasks)}
    crossover = {}
    for ti, t in enumerate(tasks):
        below = [ks[ki] for ki in range(len(ks)) if z["PR_of_k"][ti][ki] < half]
        crossover[t] = int(below[0]) if below else None

    # validation: ρ(div@k_max, C) for cube
    rho_kmax = None
    if C is not None and "cube" in tasks:
        ti = tasks.index("cube")
        rho_kmax = spearman(z["div_mean"][ti, :, -1], C)

    # §1 Phase-1 verdict (cube-driven; report scene separately)
    ti = tasks.index("cube") if "cube" in tasks else 0
    pr_curve = z["PR_of_k"][ti]
    decreasing = pr_curve[-1] < pr_curve[0] - 1e-6
    low_at_kmax = pr_curve[-1] <= half
    flat = max(pr_curve) - min(pr_curve) < 0.15 * n_heads
    if decreasing and low_at_kmax and (rho_kmax is not None and rho_kmax >= 0.6):
        verdict = "CRYSTALLIZATION_EMERGES_WITH_HORIZON"
    elif flat or not low_at_kmax:
        verdict = "DISTRIBUTED_ACROSS_HORIZON"
    else:
        verdict = "AMBIGUOUS"

    # ---- F1 PR_vs_horizon (headline) ----
    figg, ax = plt.subplots(figsize=(7, 4.5))
    for t in tasks:
        ax.plot(ks, PR[t], "o-", label=f"{t} (cross@{crossover[t]})")
    ax.axhline(half, ls="--", c="k", label=f"0.5·n_heads={half:.0f}")
    ax.set_xscale("log"); ax.set_xlabel("horizon k"); ax.set_ylabel("PR(k)")
    ax.set_ylim(0, n_heads)
    ax.set_title(f"F1 — does control concentrate as horizon grows?  {verdict}")
    ax.legend()
    figg.tight_layout(); figg.savefig(fig / "PR_vs_horizon.png"); plt.close(figg)

    # ---- F2 head × horizon heatmap (per task) ----
    figg, axes = plt.subplots(1, len(tasks), figsize=(5 * len(tasks), 5), squeeze=False)
    for ax, t in zip(axes[0], tasks):
        ti = tasks.index(t)
        M = z["div_mean"][ti]  # [n_heads, n_k], normalize each column
        Mn = M / (M.max(axis=0, keepdims=True) + 1e-9)
        im = ax.imshow(Mn, aspect="auto", cmap="magma",
                       extent=[0, len(ks), n_heads, 0])
        ax.set_xticks(np.arange(len(ks)) + 0.5); ax.set_xticklabels(ks)
        ax.set_xlabel("horizon k"); ax.set_ylabel("head")
        if t == "cube":
            ax.axhline(28 + 0.5, color="#33ff88", lw=1.2)  # named L26.28
            ax.text(0.1, 28, "L26.28", color="#33ff88", fontsize=8, va="center")
        ax.set_title(f"{t}: per-head importance × horizon (col-norm)")
        figg.colorbar(im, ax=ax)
    figg.suptitle("F2 — which heads concentrate, and when?")
    figg.tight_layout(); figg.savefig(fig / "head_x_horizon.png"); plt.close(figg)

    # ---- F4 validation ρ(div@k, C) vs k (cube) ----
    if C is not None and "cube" in tasks:
        ti = tasks.index("cube")
        rhos = [spearman(z["div_mean"][ti, :, ki], C) for ki in range(len(ks))]
        figg, ax = plt.subplots(figsize=(6, 4.5))
        ax.plot(ks, rhos, "o-"); ax.axhline(0.6, ls="--", c="k", label="0.6 = validated")
        ax.set_xscale("log"); ax.set_xlabel("horizon k")
        ax.set_ylabel("ρ(div@k, C rollout)")
        ax.set_title("F4 — at what horizon does k-step divergence match rollout truth?")
        ax.legend()
        figg.tight_layout(); figg.savefig(fig / "validation_rho_vs_k.png"); plt.close(figg)

    return {"ran": True,
            "PR_of_k": {t: {str(ks[ki]): round(PR[t][ki], 2) for ki in range(len(ks))} for t in tasks},
            "crossover_k": crossover,
            "rho_divkmax_C": (round(rho_kmax, 3) if rho_kmax is not None else None),
            "verdict": verdict, "n_starts": int(z["n_starts"]), "k_max": int(z["k_max"])}


def main(results_dir, ha_raw, ranking_repo):
    d = Path(results_dir); fig = d / "figures"; fig.mkdir(parents=True, exist_ok=True)
    copy_json = f"{ranking_repo}/results/head_ablation/copy_s42.json"
    m1a = f"{ranking_repo}/results/m1a"
    r = run_phase0(ha_raw, copy_json, m1a, task="cube", layer=26)
    n = r["n_heads"]
    raw = r["raw"]

    z28 = lambda k: (r["z_named"][k] or {}).get("L26.28", {}).get("z")
    rank28 = lambda k: (r["z_named"][k] or {}).get("L26.28", {}).get("rank")

    # ---- F3 metric_correlation (Phase-0 headline) ----
    order = ["A", "B", "dV", "C"]
    M = np.full((4, 4), np.nan)
    for i, a in enumerate(order):
        for j, b in enumerate(order):
            if raw[a] is not None and raw[b] is not None:
                M[i, j] = spearman(raw[a], raw[b])
    figg, ax = plt.subplots(figsize=(5.2, 4.6))
    im = ax.imshow(M, cmap="RdBu_r", vmin=-1, vmax=1)
    lab = ["A supervised", "B single-step", "ΔV value", "C rollout"]
    ax.set_xticks(range(4)); ax.set_yticks(range(4))
    ax.set_xticklabels(lab, rotation=30, ha="right"); ax.set_yticklabels(lab)
    for i in range(4):
        for j in range(4):
            if not np.isnan(M[i, j]):
                ax.text(j, i, f"{M[i,j]:.2f}", ha="center", va="center",
                        color="white" if abs(M[i, j]) > 0.5 else "black")
    figg.colorbar(im, label="Spearman ρ")
    ax.set_title(f"F3 — which metrics agree on control?  P0={r['verdict']}")
    figg.tight_layout(); figg.savefig(fig / "metric_correlation.png"); plt.close(figg)

    # ---- F5 dV_vs_rollout ----
    if raw["dV"] is not None and raw["C"] is not None:
        figg, ax = plt.subplots(figsize=(5.5, 5))
        ax.scatter(raw["C"], raw["dV"], s=20, color="#999")
        ax.scatter([raw["C"][28]], [raw["dV"][28]], s=80, color="#cc3311", zorder=5)
        ax.annotate("L26.28", (raw["C"][28], raw["dV"][28]), fontsize=9)
        ax.set_xlabel("C = rollout success-drop (closed-loop truth)")
        ax.set_ylabel("|ΔV| under head ablation")
        ax.set_title(f"F5 — is |ΔV| a free proxy?  ρ={r['spearman'].get('dV_C',0):.3f}  "
                     f"({'YES' if r['dV_is_valid_proxy'] else 'NO'})")
        figg.tight_layout(); figg.savefig(fig / "dV_vs_rollout.png"); plt.close(figg)

    # ---- Phase 1 (if raw.npz present) ----
    phase1 = {"ran": False, "verdict": "n/a (pending)"}
    p1 = d / "raw.npz"
    if p1.exists():
        phase1 = _phase1(np.load(p1, allow_pickle=True), raw["C"], fig)

    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                         capture_output=True, text=True).stdout.strip() or "unknown"
    out = {
        "spec": "research/2026-05-27_horizon_importance_spec.md", "commit": sha,
        "phase0": {
            "PR": {k: (round(v, 3) if v is not None else None) for k, v in r["PR"].items()},
            "PR_frac": {k: (round(v / n, 3) if v is not None else None) for k, v in r["PR"].items()},
            "L26.28_z": {k: (round(z28(k), 3) if z28(k) is not None else None) for k in order},
            "L26.28_rank": {k: rank28(k) for k in order},
            "spearman": {k: round(v, 3) for k, v in r["spearman"].items()},
            "verdict": r["verdict"], "dV_is_valid_proxy": r["dV_is_valid_proxy"],
            "n_heads": n, "baseline_success": r["d"]["base"],
        },
        "phase1": phase1,
        "raw_data": "raw.npz", "figures_dir": "figures/",
        "notes": "Phase 0: C rollout DIFFUSE (PR=%.1f/%d), L26.28 rank %s z %.2f, "
                 "ΔV not a proxy (ρ_dV_C=%.2f), A anti-correlates with control "
                 "(ρ_A_C=%.2f). %s" % (
                     r["PR"]["C"], n, rank28("C"), z28("C") or 0,
                     r["spearman"].get("dV_C", 0), r["spearman"].get("A_C", 0),
                     ("Phase 1: " + phase1["verdict"]) if phase1["ran"] else "Phase 1 pending."),
    }
    (d / "result.json").write_text(json.dumps(out, indent=2))
    print(f"[plot] P0={r['verdict']} P1={phase1['verdict']} "
          f"PR_C={r['PR']['C']:.1f}/{n} → {d/'result.json'}")


if __name__ == "__main__":
    rd = sys.argv[1] if len(sys.argv) > 1 else "results/diagnostics/horizon_importance"
    ha = sys.argv[2] if len(sys.argv) > 2 else "/Users/abaybektursun/projects/ntm-frozen-gemma-headabl/results/diagnostics/head_ablation/raw.npz"
    rr = sys.argv[3] if len(sys.argv) > 3 else "/Users/abaybektursun/projects/ntm-frozen-gemma"
    main(rd, ha, rr)
