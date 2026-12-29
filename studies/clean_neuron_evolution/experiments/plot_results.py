"""Generate publication-grade summary figures from persisted Stage 1-3 disk JSONs."""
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
    p160 = load_json("exp1_pythia160m_summary.json")
    p69 = load_json("exp4_pythia6.9b_summary.json")
    o2 = load_json("exp4_olmo2-7b_summary.json")
    o3 = load_json("exp2_3b_olmo3_summary.json")

    plt.rcParams.update({
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    # ------------------------------------------------------------------
    # Figure 1: H_RG Refutation (d_old + b_real) & Basis-Privilege Dissociation
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3), dpi=180)
    models = ["Pythia-160M\nPre-LN", "Pythia-6.9B\nPre-LN", "OLMo-2-7B\nPost-Norm", "OLMo-3-7B\nPost-Norm"]
    x = np.arange(len(models))

    # Panel A: Older-cluster primacy d_old (mean & zero)
    d_mean = [
        p160["metrics"]["causal_all_d_old_mean"],
        p69["metrics"]["exp4_d_old_mean"],
        o2["metrics"]["exp4_d_old_mean"],
        o3["metrics"]["exp3b_d_old_mean"],
    ]
    d_zero = [
        p160["metrics"]["causal_all_d_old_zero"],
        p69["metrics"]["exp4_d_old_zero"],
        o2["metrics"]["exp4_d_old_zero"],
        o3["metrics"]["exp3b_d_old_zero"],
    ]
    w = 0.34
    axes[0].axhline(0.0, color="black", lw=1.0, ls="--")
    axes[0].bar(x - w / 2, d_mean, width=w, label="Mean ablation", color="#3b82f6")
    axes[0].bar(x + w / 2, d_zero, width=w, label="Zero ablation", color="#1e3a8a")
    axes[0].set_ylim(-0.05, 0.05)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(models, fontsize=8.5)
    axes[0].set_ylabel("Bidirectional Older-Cluster Primacy ($d_{old}$)")
    axes[0].set_title("A. Zero Older-Cluster Primacy (4/4 Models)")
    axes[0].legend(frameon=False, fontsize=8.5)

    # Panel B: Birth-order b_real vs rotated control
    b_real = [
        p160["metrics"]["real_b_real"],
        p69["metrics"]["exp4_b_real"],
        o2["metrics"]["exp4_b_real"],
        o3["metrics"]["exp3b_b_real"],
    ]
    b_rot = [
        p160["metrics"]["rotated_b_real"],
        p69["metrics"]["exp4_b_rot"],
        o2["metrics"]["exp4_b_rot"],
        o3["metrics"]["exp3b_b_rot"],
    ]
    axes[1].axhline(0.5, color="black", lw=1.0, ls="--", label="Chance (0.50)")
    axes[1].bar(x - w / 2, b_real, width=w, label="Real neurons ($b_{real}$)", color="#ef4444")
    axes[1].bar(x + w / 2, b_rot, width=w, label="Rotated basis ($b_{rot}$)", color="#9ca3af")
    axes[1].set_ylim(0.0, 0.85)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(models, fontsize=8.5)
    axes[1].set_ylabel("Main-Cluster Oldest Fraction ($b$)")
    axes[1].set_title("B. Birth Order Never Beats Rotated Controls")
    axes[1].legend(frameon=False, fontsize=8.5)

    # Panel C: Basis-Privilege Dissociation (7B models, log scale)
    m7 = ["Pythia-6.9B", "OLMo-2-7B", "OLMo-3-7B"]
    x7 = np.arange(len(m7))
    bpr_coh = [
        p69["metrics"]["exp4_basis_privilege_ratio_coherence"],
        o2["metrics"]["exp4_basis_privilege_ratio_coherence"],
        o3["metrics"]["exp3b_basis_privilege_ratio_coherence"],
    ]
    bpr_birth = [
        p69["metrics"]["exp4_basis_privilege_ratio_birth"],
        o2["metrics"]["exp4_basis_privilege_ratio_birth"],
        o3["metrics"]["exp3b_basis_privilege_ratio_birth"],
    ]
    bpr_kl = [
        p69["metrics"]["exp4_basis_privilege_ratio_kl"],
        o2["metrics"]["exp4_basis_privilege_ratio_kl"],
        o3["metrics"]["exp3b_basis_privilege_ratio_kl"],
    ]
    w3 = 0.25
    axes[2].axhline(1.0, color="black", lw=1.0, ls="--")
    axes[2].bar(x7 - w3, bpr_birth, width=w3, label="Birth excess BPR", color="#f59e0b")
    axes[2].bar(x7, bpr_coh, width=w3, label="Coherence BPR", color="#6b7280")
    axes[2].bar(x7 + w3, bpr_kl, width=w3, label="Output KL BPR", color="#10b981")
    axes[2].set_yscale("log")
    axes[2].set_ylim(0.02, 120)
    axes[2].set_xticks(x7)
    axes[2].set_xticklabels(m7, fontsize=9)
    axes[2].set_ylabel("Basis-Privilege Ratio (Real / Rotated, log)")
    axes[2].set_title("C. Basis-Privilege Dissociation (3/3 7B)")
    axes[2].legend(frameon=False, fontsize=8.5, loc="upper left")

    fig.tight_layout()
    fig.savefig(FIG / "fig1_h_rg_refutation_and_bpr.png", dpi=180)
    fig.savefig(FIG / "fig1_h_rg_refutation_and_bpr.pdf")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 2: Architecture Split (Pre-LN GELU H_ALIGN vs Post-Norm SwiGLU)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3), dpi=180)

    # Panel A: Normalized Shapley shares |Δ_wt| / (|Δ_wt|+|Δ_up|)
    d_wt = [
        abs(p160["metrics"]["real_ef_delta_wt_proc"]),
        abs(p69["metrics"]["exp4_proc_delta_weight"]),
        abs(o2["metrics"]["exp4_proc_delta_weight"]),
        abs(o3["metrics"]["exp2_proc_delta_weight"]),
    ]
    d_up = [
        abs(p160["metrics"]["real_ef_delta_up_proc"]),
        abs(p69["metrics"]["exp4_proc_delta_upstream"]),
        abs(o2["metrics"]["exp4_proc_delta_upstream"]),
        abs(o3["metrics"]["exp2_proc_delta_upstream"]),
    ]
    wt_share = [a / (a + b) for a, b in zip(d_wt, d_up)]
    up_share = [b / (a + b) for a, b in zip(d_wt, d_up)]
    axes[0].bar(x, wt_share, width=0.55, label=r"$|\Delta_{\mathrm{weight}}|$ share", color="#2563eb")
    axes[0].bar(x, up_share, width=0.55, bottom=wt_share, label=r"$|\Delta_{\mathrm{upstream}}|$ share", color="#f97316")
    axes[0].set_ylim(0, 1.05)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(models, fontsize=8.5)
    axes[0].set_ylabel("Procrustes Shapley Magnitude Share")
    axes[0].set_title("A. Weight Alignment vs. Upstream Drift")
    axes[0].legend(frameon=False, fontsize=8.5, loc="lower left")

    # Panel B: Procrustes R_frozen
    rf = [
        p160["metrics"]["real_ef_r_frozen_proc"],
        p69["metrics"]["exp4_proc_r_frozen"],
        o2["metrics"]["exp4_proc_r_frozen"],
        o3["metrics"]["exp2_proc_r_frozen"],
    ]
    colors_rf = ["#2563eb", "#2563eb", "#f97316", "#f97316"]
    axes[1].axhline(0.0, color="black", lw=1.0, ls="--")
    axes[1].bar(x, rf, width=0.52, color=colors_rf)
    axes[1].set_ylim(-0.3, 1.08)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(models, fontsize=8.5)
    axes[1].set_ylabel(r"Frozen-Weight Recall $R_{\mathrm{frozen}}$ (Procrustes)")
    axes[1].set_title("B. Clean 2x2 Norm-Regime Split")

    # Panel C: Procrustes Cross-Checkpoint Grafting G(t0, T) vs G(T, t0)
    g12 = [
        p160["metrics"]["real_G_early_final_proc"],
        p69["metrics"]["exp4_graft_12_proc"],
        o2["metrics"]["exp4_graft_12_proc"],
        o3["metrics"]["exp2_graft_12_proc"],
    ]
    g21 = [
        p160["metrics"]["real_G_final_early_proc"],
        p69["metrics"]["exp4_graft_21_proc"],
        o2["metrics"]["exp4_graft_21_proc"],
        o3["metrics"]["exp2_graft_21_proc"],
    ]
    axes[2].axhline(0.5, color="black", lw=1.0, ls="--", label="Chance (0.50)")
    axes[2].bar(x - w / 2, g12, width=w, label=r"$G(t_0, T)$ (early W, final h)", color="#f97316")
    axes[2].bar(x + w / 2, g21, width=w, label=r"$G(T, t_0)$ (final W, early h)", color="#2563eb")
    axes[2].set_ylim(0.25, 0.95)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(models, fontsize=8.5)
    axes[2].set_ylabel("Cross-Checkpoint Grafting AUROC")
    axes[2].set_title(r"C. Pre-LN GELU Shows $G(T, t_0) \gg G(t_0, T)$")
    axes[2].legend(frameon=False, fontsize=8.5, loc="upper right")

    fig.tight_layout()
    fig.savefig(FIG / "fig2_shapley_architecture_split.png", dpi=180)
    fig.savefig(FIG / "fig2_shapley_architecture_split.pdf")
    plt.close(fig)
    print("Saved figures to", FIG)


if __name__ == "__main__":
    main()
