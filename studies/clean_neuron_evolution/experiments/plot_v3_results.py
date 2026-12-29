"""Generate V3 publication figures from all 7 persisted disk JSONs."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = ROOT / "figures"
FIG.mkdir(parents=True, exist_ok=True)


def load_json(name: str) -> dict:
    with open(RES / name, "r") as f:
        return json.load(f)


def main() -> None:
    p160 = load_json("v3_pythia160m_summary.json")
    p69 = load_json("v3_pythia6.9b_summary.json")
    o1 = load_json("v3_olmo1-7b_summary.json")
    o2 = load_json("v3_olmo2-7b_summary.json")
    o3 = load_json("v3_olmo3-7b_summary.json")
    exp5 = load_json("exp5_factorial_counterfactual_summary.json")
    toy = load_json("toy_theory_summary.json")

    ms = [p160, p69, o1, o2, o3]
    labels = ["Pythia-160M\nPre-LN GELU", "Pythia-6.9B\nPre-LN GELU", "OLMo-1-7B\nPre-LN SwiGLU", "OLMo-2-7B\nPost-N SwiGLU", "OLMo-3-7B\nPost-N SwiGLU"]
    x = np.arange(len(ms))

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    # ------------------------------------------------------------------
    # Figure 1: 5-Model Refutation of H_RG (d_old, Rare-Tail b, Adaptive K*=1)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.3), dpi=180)
    w = 0.26

    # Panel A: d_old across all 5 models + 14/14 LangGao RG
    d_old = [d["metrics"]["d_old_mean"] for d in ms]
    rg_d = p160["metadata"]["langgao_rg_summary"]["rg_d_old_mean"]
    axes[0].axhline(0.0, color="black", lw=1.0, ls="--")
    axes[0].bar(x, d_old, width=0.52, color="#3b82f6", label="All audited poles")
    axes[0].scatter([0], [rg_d], color="#ef4444", s=70, zorder=5, label="Lang Gao 14/14 RG")
    axes[0].set_ylim(-0.04, 0.07)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8)
    axes[0].set_ylabel(r"Bidirectional Primacy ($d_{\mathrm{old}}$)")
    axes[0].set_title("A. Near-Zero Older-Cluster Primacy (5/5 Models)")
    axes[0].legend(frameon=False, fontsize=8)

    # Panel B: Birth-order b (Bulk vs Rare Top-1% Tail vs Rotated in matched h_perp)
    b_rare = [d["metadata"]["panel_summary"]["rare_tail"]["b_mean"] for d in ms]
    b_bulk = [d["metadata"]["panel_summary"]["bulk_random"]["b_mean"] for d in ms]
    b_rot = [d["metadata"]["panel_summary"]["rotated"]["b_mean"] for d in ms]
    axes[1].axhline(0.5, color="black", lw=1.0, ls="--")
    axes[1].bar(x - w, b_rare, width=w, label="Rare Top-1% Tail", color="#ef4444")
    axes[1].bar(x, b_bulk, width=w, label="Bulk Random", color="#3b82f6")
    axes[1].bar(x + w, b_rot, width=w, label="Rotated (same h_perp)", color="#9ca3af")
    axes[1].set_ylim(0.0, 0.78)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=8)
    axes[1].set_ylabel("Main-Cluster Oldest Fraction (b)")
    axes[1].set_title("B. Rare Tail Never Beats Chance or Rotated Controls")
    axes[1].legend(frameon=False, fontsize=8, loc="upper left")

    # Panel C: Adaptive K*=1 Monosemantic Fraction (Rare vs Bulk vs Rotated)
    k1_rare = [d["metadata"]["panel_summary"]["rare_tail"]["frac_monosemantic_k1"] for d in ms]
    k1_bulk = [d["metadata"]["panel_summary"]["bulk_random"]["frac_monosemantic_k1"] for d in ms]
    k1_rot = [d["metadata"]["panel_summary"]["rotated"]["frac_monosemantic_k1"] for d in ms]
    axes[2].bar(x - w, k1_rare, width=w, label="Rare Top-1% Tail", color="#ef4444")
    axes[2].bar(x, k1_bulk, width=w, label="Bulk Random", color="#3b82f6")
    axes[2].bar(x + w, k1_rot, width=w, label="Rotated (same h_perp)", color="#9ca3af")
    axes[2].set_ylim(0.0, 1.08)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, fontsize=8)
    axes[2].set_ylabel(r"Monosemantic Fraction ($K^* = 1$)")
    axes[2].set_title("C. Matched h_perp Monosemanticity: Real <= Rotated")
    axes[2].legend(frameon=False, fontsize=8, loc="upper left")

    fig.tight_layout()
    fig.savefig(FIG / "v3_fig1_5model_hrg_refutation.png", dpi=180)
    fig.savefig(FIG / "v3_fig1_5model_hrg_refutation.pdf")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 2: 3-Factor BPR_kl Decomposition (F1 Kurtosis vs F2 Norm vs F3 Align)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.4), dpi=180)
    w4 = 0.20
    raw_kl = [d["metrics"]["bpr_kl_raw_imm"] for d in ms]
    f1 = [d["metrics"]["bpr_f1_activation_energy"] for d in ms]
    f2 = [d["metrics"]["bpr_f2_write_norm"] for d in ms]
    f3 = [d["metrics"]["bpr_f3_matched_norm_imm"] for d in ms]

    axes[0].axhline(1.0, color="black", lw=1.0, ls="--")
    axes[0].bar(x - 1.5 * w4, raw_kl, width=w4, label="Raw BPR_kl", color="#10b981")
    axes[0].bar(x - 0.5 * w4, f1, width=w4, label="F1: Peak Energy (Kurtosis)", color="#f59e0b")
    axes[0].bar(x + 0.5 * w4, f2, width=w4, label="F2: Write-Vector Norm", color="#6b7280")
    axes[0].bar(x + 1.5 * w4, f3, width=w4, label="F3: Matched-Norm Align", color="#2563eb")
    axes[0].set_yscale("log")
    axes[0].set_ylim(0.5, 160)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8)
    axes[0].set_ylabel("Ratio (Real / Rotated, log scale)")
    axes[0].set_title("A. 5 Real LLMs: Kurtosis (F1) Dominates BPR_kl")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")

    # Panel B: Controlled 2x2 Factorial (25M) F1 / F2 / F3
    cells = ["pre_ln__gelu", "pre_ln__swiglu", "post_norm__gelu", "post_norm__swiglu"]
    clabels = ["Pre-LN\nGELU", "Pre-LN\nSwiGLU", "Post-Norm\nGELU", "Post-Norm\nSwiGLU"]
    xc = np.arange(len(cells))
    agg = exp5["part_a_factorial"]["aggregate"]["by_cell"]
    c_raw = [agg[c]["bpr_kl"] for c in cells]
    c_f1 = [agg[c]["F1_act_energy"] for c in cells]
    c_f2 = [agg[c]["F2_write_norm"] for c in cells]
    c_f3 = [agg[c]["F3_matched_norm_align"] for c in cells]
    axes[1].axhline(1.0, color="black", lw=1.0, ls="--")
    axes[1].bar(xc - 1.5 * w4, c_raw, width=w4, label="Raw BPR_kl", color="#10b981")
    axes[1].bar(xc - 0.5 * w4, c_f1, width=w4, label="F1: Peak Energy", color="#f59e0b")
    axes[1].bar(xc + 0.5 * w4, c_f2, width=w4, label="F2: Write Norm", color="#6b7280")
    axes[1].bar(xc + 1.5 * w4, c_f3, width=w4, label="F3: Matched-Norm Align", color="#2563eb")
    axes[1].set_ylim(0.0, 8.2)
    axes[1].set_xticks(xc)
    axes[1].set_xticklabels(clabels, fontsize=8.5)
    axes[1].set_ylabel("Ratio (Real / Rotated)")
    axes[1].set_title("B. Controlled 2x2 Factorial (25M, 2 Seeds/Cell)")
    axes[1].legend(frameon=False, fontsize=8, loc="upper left")

    fig.tight_layout()
    fig.savefig(FIG / "v3_fig2_bpr_3factor_law.png", dpi=180)
    fig.savefig(FIG / "v3_fig2_bpr_3factor_law.pdf")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 3: Universal H_ALIGN (5/5 Real LLMs) + Counterfactual Replay
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.3), dpi=180)
    w2 = 0.34

    # Panel A: Grafting G(t0, T) vs G(T, t0) at matched 5% -> 100%
    g12 = [d["metrics"]["G_early_to_final_5pct"] for d in ms]
    g21 = [d["metrics"]["G_final_to_early_5pct"] for d in ms]
    axes[0].axhline(0.5, color="black", lw=1.0, ls="--")
    axes[0].bar(x - w2 / 2, g12, width=w2, label=r"$G(t_0, T)$ (early W, final h)", color="#f97316")
    axes[0].bar(x + w2 / 2, g21, width=w2, label=r"$G(T, t_0)$ (final W, early h)", color="#2563eb")
    axes[0].set_ylim(0.3, 1.05)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8)
    axes[0].set_ylabel("Cross-Checkpoint Grafting AUROC")
    axes[0].set_title(r"A. Universal $G(T, t_0) > G(t_0, T)$ (5/5 Models)")
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")

    # Panel B: Raw vs Angular Shapley Weight Share (5% -> 100%)
    wt_raw = [d["metrics"]["raw_weight_share_5pct"] for d in ms]
    wt_ang = [d["metrics"]["angular_weight_share_5pct"] for d in ms]
    axes[1].axhline(0.5, color="black", lw=1.0, ls="--")
    axes[1].bar(x - w2 / 2, wt_raw, width=w2, label="Raw Shapley weight share", color="#9ca3af")
    axes[1].bar(x + w2 / 2, wt_ang, width=w2, label="Angular Shapley weight share", color="#2563eb")
    axes[1].set_ylim(0.0, 1.02)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=8)
    axes[1].set_ylabel("Weight-Alignment Share")
    axes[1].set_title("B. Angular Shapley Recovers H_ALIGN (5/5)")
    axes[1].legend(frameon=False, fontsize=8, loc="lower right")

    # Panel C: Phase 4 Part B Counterfactual Replay (Pre-LN GELU: Descendant B vs Matched Controls)
    pb = exp5["part_b_counterfactual_replay"]["pre_ln__gelu"]["arms"]
    arms = ["baseline_step_start", "normal", "ancestor_removed", "frozen_neuron_weights"]
    alabels = ["Start\n(step 120)", "Normal\n(step 1200)", "Ancestor A\nRemoved", "Frozen\nW_j"]
    xa = np.arange(len(arms))
    au_b = [pb[a]["auroc_B_mean"] for a in arms]
    au_c = [pb[a]["auroc_ctrl_mean"] for a in arms]
    au_a = [pb[a]["auroc_A_mean"] for a in arms]
    axes[2].bar(xa - w, au_a, width=w, label="Ancestor A", color="#ef4444")
    axes[2].bar(xa, au_b, width=w, label="Descendant B", color="#2563eb")
    axes[2].bar(xa + w, au_c, width=w, label="Matched Controls", color="#9ca3af")
    axes[2].set_ylim(0.4, 1.05)
    axes[2].set_xticks(xa)
    axes[2].set_xticklabels(alabels, fontsize=8.5)
    axes[2].set_ylabel("Held-Out AUROC")
    axes[2].set_title("C. Counterfactual Replay (Pre-LN GELU)")
    axes[2].legend(frameon=False, fontsize=8, loc="lower left")

    fig.tight_layout()
    fig.savefig(FIG / "v3_fig3_universal_h_align_and_toy.png", dpi=180)
    fig.savefig(FIG / "v3_fig3_universal_h_align_and_toy.pdf")
    plt.close(fig)
    print("Saved V3 figures to", FIG)


if __name__ == "__main__":
    main()
