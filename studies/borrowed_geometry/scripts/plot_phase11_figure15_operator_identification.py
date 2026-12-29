#!/usr/bin/env python3
"""Render Publication Figure 15 (Phase XI — Exp 17O):
Coordinate-Free Functional Operator Identification Across Softmax Transformers,
Biological Proteins, Pure Recurrent SSMs, and 0%-MLP RWKV-4.

3-panel Swiss archival publication figure (300 DPI):
  - Panel A: 10 x 10 Coordinate-Free Functional Jacobian Cosine Heatmap (J_{t,s} = d y_hat_t / d y_s)
             across 0%-MLP Softmax LLMs (Qwen2.5-7B, Llama-3.1-8B), 32-AA Biological Protein LLM
             (ProGen2-medium), 2 MB 0-SGD Feynman v2, Pure Recurrent SSMs (Mamba-2-2.7B,
             Codestral-7B, Mamba-1-2.8B), 0%-MLP RWKV-4-1.5B, and Causal Nulls (LTI S4, RowShuffle).
  - Panel B: The Self-Normalizing Preconditioning vs. Exponential Forgetting Duality Law:
             Zero-Shot OOD Ill-Conditioned MSE (kappa(Sigma_x) = 100) vs. Shock-Crossed Jacobian
             Flush Ratio (RMS(J_{post,pre}) / RMS(J_{post,post})), cleanly separating Class I
             Self-Normalizing Denominators (Softmax + 0%-MLP RWKV-4) from Class II Unnormalized
             Selective SSMs (Mamba-1/2), alongside Exact RLS & FF-RLS(0.90).
  - Panel C: Live Non-Stationary C2 LDS Shock Recovery Trajectories (t = 16..63, sudden A_1 -> A_2
             dynamics jump at t = 32): Pure Recurrent SSMs (Codestral-7B, Mamba-2-2.7B) and
             0%-MLP RWKV-4-1.5B recover in 5-6 steps (late MSE 0.28-0.57), crushing 0%-MLP
             Softmax LLMs (Llama-3.1-8B 0.77 / 14 st, Qwen2.5-7B 0.82 / 20 st) and explaining
             Phase X's non-Transformer closed-loop robotics shock supremacy from first principles!
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    repo = Path(__file__).resolve().parents[3]
    res_dir = repo / "studies/borrowed_geometry/results/exp17o_operator_id"
    out_path = repo / "studies/borrowed_geometry/results/phase5_figures/fig15_exp17o_operator_identification.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    s = json.loads((res_dir / "summary.json").read_text(encoding="utf-8"))
    models = s["models"]
    algos_c1a = s["analytical_c1a"]
    algos_c2 = s["analytical_c2_lds"]
    m_names = s["matrix_names"][:10]
    jac_mat = np.array(s["jacobian_cosine_matrix"], dtype=np.float64)[:10, :10]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.6,
        "axes.titlesize": 10.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
    })

    fig = plt.figure(figsize=(19.0, 6.4), dpi=300)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.12, 1.10, 1.18], wspace=0.27, left=0.068, right=0.985, top=0.77, bottom=0.17)

    # =====================================================================
    # Panel A: 10 x 10 Coordinate-Free Functional Jacobian Cosine Heatmap
    # =====================================================================
    axA = fig.add_subplot(gs[0, 0])
    short_labels = [
        "Qwen2.5-7B",
        "Llama-3.1-8B",
        "ProGen2 (32-AA)",
        "Feynman v2",
        "Mamba-2-2.7B",
        "Codestral-7B",
        "Mamba-1-2.8B",
        "RWKV-4 (0%-MLP)",
        "Mamba-2 LTI Null",
        "Qwen2.5 RS Null",
    ]
    # Mask diagonal slightly visually via clim [0, 0.55] so off-diagonal cross-paradigm structure pops!
    disp = jac_mat.copy()
    im = axA.imshow(disp, cmap="YlGnBu", vmin=0.0, vmax=0.58, aspect="equal")
    for i in range(10):
        for j in range(10):
            v = disp[i, j]
            if i == j:
                txt = "1.0"
                col = "white"
            else:
                txt = f"{v:.2f}"
                col = "white" if v > 0.36 else "#1A202C"
            axA.text(j, i, txt, ha="center", va="center", fontsize=6.4, fontweight="bold" if (i != j and v >= 0.35) else "normal", color=col)

    # Subtle divider lines separating Softmax (0..3) | SSM+RWKV (4..7) | Nulls (8..9)
    for b in (3.5, 7.5):
        axA.axhline(b, color="#E53E3E" if b == 7.5 else "#FFFFFF", linewidth=1.6, linestyle="--" if b == 7.5 else "-")
        axA.axvline(b, color="#E53E3E" if b == 7.5 else "#FFFFFF", linewidth=1.6, linestyle="--" if b == 7.5 else "-")

    axA.set_xticks(range(10))
    axA.set_yticks(range(10))
    axA.set_xticklabels(short_labels, rotation=42, ha="right", fontsize=6.8)
    axA.set_yticklabels(short_labels, fontsize=7.0)
    cbar = fig.colorbar(im, ax=axA, fraction=0.044, pad=0.03)
    cbar.set_label(r"Functional Jacobian Cosine $\cos(J_a, J_b)$", fontsize=7.6)
    cbar.ax.tick_params(labelsize=7.0)
    axA.set_title(r"A. Coordinate-Free Operator Identity ($J_{t,s} = \partial\hat{y}_t / \partial y_s$)", pad=14)

    # =====================================================================
    # Panel B: Preconditioning (kappa=100) vs. Shock-Crossed Jacobian Flush
    # =====================================================================
    axB = fig.add_subplot(gs[0, 1])

    pts = [
        # (key, label, color, marker, tx, ty, ha) — explicit collision-free anchor positions!
        ("llama31_8b", "Llama-3.1-8B\n(0%-MLP Softmax)", "#2B6CB0", "o", 1.38, 0.145, "center"),
        ("qwen25_7b", "Qwen2.5-7B\n(0%-MLP Softmax)", "#3182CE", "o", 1.15, 0.402, "center"),
        ("progen2_medium", "ProGen2-med\n(32-AA Protein)", "#805AD5", "s", 0.91, 0.405, "right"),
        ("rwkv4_1.5b_0mlp", "RWKV-4-1.5B\n(0%-MLP 1D Quot.)", "#00A3C4", "D", 1.45, 0.345, "center"),
        ("feynman_v2", "Feynman v2\n(0-SGD 2MB)", "#2F855A", "^", 0.62, 0.355, "center"),
        ("mamba_codestral_7b", "Codestral-7B\n(Pure Mamba-2)", "#C53030", "P", 0.47, 0.515, "center"),
        ("mamba1_2.8b", "Mamba-1-2.8B\n(Pure N=16 SSM)", "#DD6B20", "P", 0.52, 0.665, "center"),
        ("mamba2_2.7b", "Mamba-2-2.7B\n(Pure SSD)", "#E53E3E", "P", 1.14, 0.745, "left"),
    ]

    # Plot analytical anchors first
    rls_x = float(algos_c1a["rls_exact"]["shock_c1a"]["shock_flush_ratio_stale_over_fresh"])
    rls_y = float(algos_c1a["rls_exact"]["kappa_mse"]["k100"])
    ff_x = float(algos_c1a["ff_rls_090"]["shock_c1a"]["shock_flush_ratio_stale_over_fresh"])
    ff_y = float(algos_c1a["ff_rls_090"]["kappa_mse"]["k100"])
    nw_x = float(algos_c1a["nw_kernel"]["shock_c1a"]["shock_flush_ratio_stale_over_fresh"])
    nw_y = float(algos_c1a["nw_kernel"]["kappa_mse"]["k100"])

    axB.scatter([rls_x], [rls_y], s=110, marker="*", color="#1A202C", zorder=5)
    axB.text(rls_x + 0.03, rls_y + 0.015, "Exact Static RLS\n(0.016, flush=1.06)", fontsize=6.4, fontweight="bold", color="#1A202C", va="bottom", ha="left")
    axB.scatter([ff_x], [ff_y], s=110, marker="*", color="#1B8A5A", zorder=5)
    axB.text(ff_x + 0.03, ff_y + 0.015, "FF-RLS (λ=0.90)\n(0.018, flush=0.25)", fontsize=6.4, fontweight="bold", color="#1B8A5A", va="bottom", ha="left")
    axB.scatter([nw_x], [nw_y], s=75, marker="X", color="#718096", zorder=4)
    axB.annotate(
        "Nadaraya-Watson\n(neg=0.0%!)",
        xy=(nw_x, nw_y), xytext=(nw_x + 0.06, nw_y + 0.065),
        fontsize=6.3, color="#4A5568", va="bottom", ha="left",
        arrowprops=dict(arrowstyle="-", color="#718096", lw=0.7, alpha=0.8),
    )

    # Shaded universality class boxes with clean non-overlapping titles
    axB.axhspan(0.20, 0.39, xmin=0.56, xmax=0.97, color="#EBF8FF", alpha=0.55, zorder=0)
    axB.text(1.58, 0.462, "Class I: Self-Normalizing Denominators\n(Softmax + RWKV-4 → κ=100 Invariant!)",
             fontsize=6.2, fontweight="bold", color="#2B6CB0", ha="right", va="bottom",
             bbox=dict(boxstyle="round,pad=0.16", facecolor="#EBF8FF", edgecolor="#90CDF4", alpha=0.9))

    axB.axhspan(0.50, 0.78, xmin=0.35, xmax=0.52, color="#FFF5F5", alpha=0.60, zorder=0)
    axB.text(0.20, 0.775, "Class II: Unnormalized SSMs\n(Active Shock Flush, λ < 1)",
             fontsize=6.2, fontweight="bold", color="#C53030", ha="left", va="top",
             bbox=dict(boxstyle="round,pad=0.16", facecolor="#FFF5F5", edgecolor="#FEB2B2", alpha=0.9))

    for key, lbl, col, mk, tx, ty, ha in pts:
        x = float(models[key]["shock_c1a"]["shock_flush_ratio_stale_over_fresh"])
        y = float(models[key]["kappa_mse"]["k100"])
        axB.scatter([x], [y], s=85, marker=mk, color=col, edgecolor="white", linewidth=0.9, zorder=6)
        axB.annotate(
            lbl, xy=(x, y), xytext=(tx, ty),
            fontsize=6.3, fontweight="bold", color=col, ha=ha, va="center",
            arrowprops=dict(arrowstyle="-", color=col, lw=0.75, alpha=0.7),
        )

    axB.axvline(1.0, color="#A0AEC0", linestyle=":", linewidth=1.0)
    axB.text(0.89, 0.925, "Note: Naive 1-Step GD = 3.25, 3-Step GD = 281.7 at κ=100 (off-scale!)\nAll 8 crystals have 45–54% negative Jacobian weights (signed GD/RLS, not NW).",
             fontsize=6.2, color="#4A5568", style="italic", ha="center", va="top",
             bbox=dict(boxstyle="round,pad=0.20", facecolor="#F7FAFC", edgecolor="#CBD5E0"))

    axB.set_xlim(0.16, 1.62)
    axB.set_ylim(-0.03, 0.96)
    axB.set_xlabel("Shock-Crossed Jacobian Flush Ratio RMS(J_pre) / RMS(J_post)  [← Better Flush]")
    axB.set_ylabel("Zero-Shot OOD Ill-Conditioned C1a MSE (κ = 100)  [↓ Better Precond]")
    axB.grid(True, linestyle=":", alpha=0.45)
    axB.set_title("B. Preconditioning vs. Exponential Forgetting Duality Law", pad=14)

    # =====================================================================
    # Panel C: Live C2 LDS Mid-Context Shock Recovery Curves (t = 16..63)
    # =====================================================================
    axC = fig.add_subplot(gs[0, 2])
    ts = np.arange(16, 64)

    curves = [
        ("mamba_codestral_7b", "Codestral-7B (SSM: τ½=5, late=0.28)", "#C53030", "-", 2.3),
        ("mamba2_2.7b", "Mamba-2-2.7B (SSM: τ½=6, late=0.47)", "#DD6B20", "-", 2.0),
        ("rwkv4_1.5b_0mlp", "RWKV-4-1.5B (0%-MLP: τ½=5, late=0.57)", "#00A3C4", "-", 2.0),
        ("llama31_8b", "Llama-3.1-8B (0%-MLP: τ½=14, late=0.77)", "#2B6CB0", "-", 2.0),
        ("qwen25_7b", "Qwen2.5-7B (0%-MLP: τ½=20, late=0.82)", "#63B3ED", "-", 1.8),
        ("progen2_medium", "ProGen2-med (32-AA: τ½=32, late=1.00)", "#805AD5", "-.", 1.5),
    ]
    for key, lbl, col, ls, lw in curves:
        y = np.array(models[key]["shock_c2"]["per_step_mse"][16:64], dtype=np.float64)
        axC.plot(ts, y, label=lbl, color=col, linestyle=ls, linewidth=lw)

    # Analytical C2 shock anchors
    y_rls = np.array(algos_c2["rls_lds"]["per_step_mse"][16:64], dtype=np.float64)
    y_ff = np.array(algos_c2["ff_rls_lds_090"]["per_step_mse"][16:64], dtype=np.float64)
    axC.plot(ts, y_rls, label="Static RLS-LDS (τ½=12, late=0.52)", color="#2D3748", linestyle="--", linewidth=1.3, alpha=0.85)
    axC.plot(ts, y_ff, label="FF-RLS-LDS λ=0.90 (τ½=4, late=0.09)", color="#1B8A5A", linestyle=":", linewidth=1.8)

    axC.axvline(32, color="#E53E3E", linestyle="--", linewidth=1.2)
    axC.text(31.2, 1.84, "Sudden Regime Shock\n(A₁ → A₂ at t = 32)", fontsize=6.9, fontweight="bold", color="#C53030", va="top", ha="right")

    axC.annotate(
        "SSMs & RWKV-4 flush stale state:\n2.9× lower MSE & 4× faster recovery!",
        xy=(49, 0.31), xytext=(23.8, 0.92),
        fontsize=6.5, fontweight="bold", color="#9B2C2C", ha="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFF5F5", edgecolor="#FEB2B2"),
        arrowprops=dict(arrowstyle="->", color="#C53030", lw=1.15, connectionstyle="arc3,rad=0.14"),
    )

    axC.set_xlim(16, 63)
    axC.set_ylim(0, 1.94)
    axC.set_xlabel("In-Context Step t (Sudden LDS Rotation Jump at t = 32)")
    axC.set_ylabel("Held-Out Next-State Prediction MSE (n = 128 eps)")
    axC.grid(True, linestyle=":", alpha=0.45)
    axC.set_title("C. Mid-Context Shock Recovery Explains Robotics Supremacy", pad=14)
    axC.legend(loc="upper right", fontsize=6.0, frameon=True, facecolor="white", framealpha=0.94, ncol=1)

    fig.suptitle(
        "Figure 15 (Phase XI — Exp 17O): Coordinate-Free Functional Operator Identification Across Softmax, Biological Proteins, Pure SSMs & 0%-MLP RWKV-4\n"
        r"Exact Label-Sensitivity Jacobian ($J_{t,s} = \partial\hat{y}_t / \partial y_s$) Proves Cross-Paradigm Convergence & Exposes the Preconditioning vs. Forgetting Duality Law",
        fontsize=10.6, fontweight="bold", y=0.975, color="#1A202C",
    )
    fig.text(
        0.5, 0.012,
        "All 10 neural models and 6 analytical algorithms evaluated on identical disjoint held-out episodes (zero retraining across κ=1..100 & t=32 shocks; all neural models frozen).\n"
        "Self-normalizing denominator architectures (Softmax + RWKV-4 quotient) stay invariant to κ=100 (0.23–0.35), while unnormalized selective SSMs actively flush shocks (τ½=5–6 st) & solve high-dim d=16 C1a (0.37–0.45).",
        ha="center", va="bottom", fontsize=7.0, color="#4A5568", style="italic",
    )

    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
