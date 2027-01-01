"""Generate Publication Figure 18 (Phase XIV — Exp 17R):
The Zero-Shot Forgetting-Factor Gauge Dial — Continuous Pareto Navigation,
Exact 3-Way Analytical FF-RLS Crossover, Native ALiBi Inverse Surgery, and
Closed-Loop Shock Robotics Across 5 Universes (0-SGD, Proteins, Qwen2.5, Llama-3.1, BLOOM).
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
    p17r = json.loads((repo / "studies/borrowed_geometry/results/exp17r_forgetting_gauge/summary.json").read_text())
    out_path = repo / "studies/borrowed_geometry/results/phase5_figures/fig18_exp17r_forgetting_gauge.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    univs = p17r["universes"]
    algos = p17r["analytical_c1a"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.0,
        "axes.titlesize": 9.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 7.9,
        "xtick.labelsize": 7.2,
        "ytick.labelsize": 7.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig = plt.figure(figsize=(18.0, 5.9), dpi=300)
    axA = fig.add_axes([0.045, 0.145, 0.295, 0.695])
    axB = fig.add_axes([0.395, 0.145, 0.260, 0.695])
    axC = fig.add_axes([0.712, 0.515, 0.270, 0.325])
    axD = fig.add_axes([0.712, 0.115, 0.270, 0.245])

    # =====================================================================
    # Panel A: Continuous Zero-Shot Pareto Navigation + BLOOM Inverse Surgery
    # =====================================================================
    axA.axvline(1.0, color="#A0AEC0", linestyle=":", linewidth=1.1, zorder=1)
    axA.axvspan(0.22, 1.00, color="#FFF5F5", alpha=0.42, zorder=0)
    axA.axvspan(1.00, 1.58, color="#EBF8FF", alpha=0.42, zorder=0)

    # Analytical reference stars
    for akey, lbl, col, dx, dy in [
        ("ff_rls_090", "FF-RLS (λ=0.90)", "#1B8A5A", 0.03, 0.020),
        ("rls_exact", "Exact Static RLS", "#1A202C", 0.03, 0.020),
    ]:
        ax_x = float(algos[akey]["shock_c1a"]["shock_flush_ratio_stale_over_fresh"])
        ax_y = float(algos[akey]["kappa_mse"]["k100"])
        axA.scatter([ax_x], [ax_y], s=105, marker="*", color=col, zorder=6)
        axA.text(ax_x + dx, ax_y + dy, lbl, fontsize=6.1, fontweight="bold", color=col, va="bottom", ha="left")

    lam_tags = ["lam_1.00", "lam_0.97", "lam_0.94", "lam_0.90", "lam_0.85"]
    traj_specs = [
        ("llama31_8b", "Llama-3.1-8B (0%-MLP)", "#2B6CB0", "o"),
        ("qwen25_7b", "Qwen2.5-7B (0%-MLP)", "#0D9488", "s"),
        ("progen2_medium", "ProGen2-med (32-AA Protein)", "#805AD5", "D"),
        ("feynman_v2", "Feynman v2 (0-SGD 2 MB)", "#DD6B20", "^"),
    ]

    for ukey, lbl, col, mk in traj_specs:
        zr = univs[ukey]["zero_retrain"]
        rf = univs[ukey]["refit"]
        xs = [float(zr[t]["shock_c1a"]["shock_flush_ratio_stale_over_fresh"]) for t in lam_tags]
        ys = [float(zr[t]["kappa_mse"]["k100"]) for t in lam_tags]
        axA.plot(xs, ys, color=col, linewidth=1.7, alpha=0.88, zorder=5, label=lbl)
        # Anchor lam=1.00 (large filled) -> lam=0.85 (small)
        sizes = [72, 46, 56, 42, 36]
        axA.scatter(xs, ys, s=sizes, marker=mk, color=col, edgecolor="white", linewidth=0.8, zorder=7)
        # Arrow showing direction right along first segment lam: 1.00 -> 0.97
        axA.annotate(
            "", xy=(xs[1], ys[1]), xytext=(xs[0], ys[0]),
            arrowprops=dict(arrowstyle="-|>", color=col, lw=1.2, alpha=0.85), zorder=6,
        )
        # Also plot RF lam_0.94 Pareto sweet spot as hollow marker!
        if "lam_0.94" in rf:
            rx = float(rf["lam_0.94"]["shock_c1a"]["shock_flush_ratio_stale_over_fresh"])
            ry = float(rf["lam_0.94"]["kappa_mse"]["k100"])
            axA.scatter([rx], [ry], s=64, marker=mk, facecolor="white", edgecolor=col, linewidth=1.5, zorder=8)

    # Native ALiBi BLOOM-3B INVERSE SURGERY trajectory: scale 2.0 -> 1.0 -> 0.5 -> 0.0!
    bzr = univs["bloom_3b"]["zero_retrain"]
    b_tags = ["alibi_scale_2.00", "alibi_scale_1.00", "alibi_scale_0.50", "alibi_scale_0.00"]
    bxs = [float(bzr[t]["shock_c1a"]["shock_flush_ratio_stale_over_fresh"]) for t in b_tags]
    bys = [float(bzr[t]["kappa_mse"]["k100"]) for t in b_tags]
    axA.plot(bxs, bys, color="#C53030", linestyle="--", linewidth=1.6, alpha=0.9, zorder=6, label="BLOOM-3B (−ALiBi Inverse!)")
    axA.scatter(bxs, bys, s=[42, 65, 42, 72], marker="X", color="#C53030", edgecolor="white", linewidth=0.6, zorder=8)
    axA.annotate(
        "BLOOM −ALiBi\n(scale 1→0 → Class I!)",
        xy=(bxs[-1], bys[-1]), xytext=(1.37, 0.85),
        fontsize=5.8, fontweight="bold", color="#C53030", ha="center",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="#FEB2B2", alpha=0.92),
        arrowprops=dict(arrowstyle="->", color="#C53030", lw=1.05, connectionstyle="arc3,rad=0.15"), zorder=9,
    )

    axA.text(0.26, 0.97, "Active Flush (<1.0)", fontsize=6.0, color="#C53030", style="italic", va="top")
    axA.text(1.55, 0.97, "Stale Class I (>1.0)", fontsize=6.0, color="#2B6CB0", style="italic", ha="right", va="top")
    axA.text(
        0.58, 0.18,
        "Pareto sweet spot\n(RF λ=0.94 hollow:\nflat κ=100 + flush<0.85!)",
        fontsize=5.7, fontweight="bold", color="#1A202C", ha="center",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#F0FFF4", edgecolor="#9AE6B4"),
    )

    axA.set_xlim(0.22, 1.58)
    axA.set_ylim(-0.03, 1.03)
    axA.set_xlabel("Shock-Crossed Flush Ratio RMS(J_pre)/RMS(J_post)  [← Better Flush]")
    axA.set_ylabel("Zero-Shot OOD Ill-Conditioned C1a MSE (κ = 100)  [↓ Better]")
    axA.grid(True, linestyle=":", alpha=0.42)
    axA.legend(loc="upper left", bbox_to_anchor=(0.0, 0.90), fontsize=5.65, frameon=True, facecolor="white", framealpha=0.93)
    axA.set_title("A. 1-Line Forgetting Gauge Navigates Entire Pareto Frontier", pad=10)

    # =====================================================================
    # Panel B: Exact 3-Way Analytical Operator Crossover vs. Scalar Dial
    # =====================================================================
    x_idx = np.arange(len(lam_tags))
    x_lbls = ["1.00\n(Static)", "0.97", "0.94", "0.90", "0.85\n(Fast)"]

    for ukey, ls, mk, lw, alpha in [
        ("llama31_8b", "-", "o", 2.0, 0.95),
        ("progen2_medium", "--", "D", 1.6, 0.88),
    ]:
        zr = univs[ukey]["zero_retrain"]
        c_rls = [float(zr[t]["jac_cos_vs_algos"]["rls_exact"]) for t in lam_tags]
        c_f90 = [float(zr[t]["jac_cos_vs_algos"]["ff_rls_090"]) for t in lam_tags]
        c_f80 = [float(zr[t]["jac_cos_vs_algos"]["ff_rls_080"]) for t in lam_tags]
        pfx = "Llama-3.1" if ukey == "llama31_8b" else "ProGen2 (Protein)"
        axB.plot(x_idx, c_rls, color="#1A202C", linestyle=ls, marker=mk, markersize=4.5, linewidth=lw, alpha=alpha, label=f"{pfx} vs Static RLS")
        axB.plot(x_idx, c_f90, color="#1B8A5A", linestyle=ls, marker=mk, markersize=4.5, linewidth=lw, alpha=alpha, label=f"{pfx} vs FF-RLS(0.90)")
        axB.plot(x_idx, c_f80, color="#DD6B20", linestyle=ls, marker=mk, markersize=4.5, linewidth=lw, alpha=alpha, label=f"{pfx} vs FF-RLS(0.80)")

    axB.set_xticks(x_idx)
    axB.set_xticklabels(x_lbls)
    axB.set_ylim(0.18, 0.54)
    axB.set_xlabel("Zero-Shot Attention Logit Forgetting Factor λ_tok  (0 Weights Changed)")
    axB.set_ylabel("Coordinate-Free Jacobian Cosine cos(J_model(λ), J_algo)")
    axB.grid(True, linestyle=":", alpha=0.45)
    axB.legend(loc="lower left", fontsize=5.55, ncol=2, frameon=True, facecolor="white", framealpha=0.95)
    axB.set_title("B. Exact 3-Way Analytical FF-RLS Crossover (Zero Retrain)", pad=10)

    # =====================================================================
    # Panel C (Top Right): C2 Shock Recovery Collapse (Llama-3.1 & BLOOM!)
    # =====================================================================
    t_steps = np.arange(16, 64)
    axC.axvline(32, color="#E53E3E", linestyle="--", linewidth=1.1, alpha=0.85)
    axC.text(30.9, 1.62, "t = 32\nShock", fontsize=5.8, fontweight="bold", color="#C53030", va="top", ha="right")

    lzr = univs["llama31_8b"]["zero_retrain"]
    for dtag, lbl, col, ls, lw in [
        ("lam_1.00", "Llama λ=1.00 (τ½=32)", "#2B6CB0", "-", 1.7),
        ("lam_0.97", "Llama λ=0.97 (τ½=9)", "#0D9488", "-", 1.7),
        ("lam_0.94", "Llama λ=0.94 (τ½=4)", "#1B8A5A", "-", 2.0),
        ("lam_0.90", "Llama λ=0.90 (τ½=3)", "#DD6B20", "-", 1.7),
    ]:
        cv = np.asarray(lzr[dtag]["shock_c2"]["per_step_mse"], dtype=np.float64)[16:64]
        axC.plot(t_steps, cv, label=lbl, color=col, linestyle=ls, linewidth=lw)

    # BLOOM inverse surgery curve
    cv_b0 = np.asarray(bzr["alibi_scale_0.00"]["shock_c2"]["per_step_mse"], dtype=np.float64)[16:64]
    axC.plot(t_steps, cv_b0, label="BLOOM −ALiBi (τ½=32!)", color="#C53030", linestyle=":", linewidth=1.5)

    axC.set_xlim(16, 63)
    axC.set_ylim(0.0, 1.75)
    axC.set_xlabel("Context Step t", fontsize=7.3)
    axC.set_ylabel("C2 Shock MSE  [↓]", fontsize=7.3)
    axC.grid(True, linestyle=":", alpha=0.45)
    axC.legend(loc="upper right", fontsize=5.4, frameon=True, facecolor="white", framealpha=0.93)
    axC.set_title("C. 10.7× Shock Recovery Collapse (Zero-Retrain)", pad=7)

    # =====================================================================
    # Panel D (Bottom Right): Frozen Shock Robotics Impact (arm2link / quad2d)
    # =====================================================================
    bars_data = [
        ("Feynman v2\nquad2d (ZR)", float(univs["feynman_v2"]["zero_retrain"]["lam_1.00"]["robotics"]["quad2d"]["post_shock_rmse"]) * 10.0,
         float(univs["feynman_v2"]["zero_retrain"]["lam_0.85"]["robotics"]["quad2d"]["post_shock_rmse"]) * 10.0, "#DD6B20"),
        ("ProGen2\narm2link (RF)", float(univs["progen2_medium"]["zero_retrain"]["lam_1.00"]["robotics"]["arm2link"]["post_shock_rmse"]),
         float(univs["progen2_medium"]["refit"]["lam_0.90"]["robotics"]["arm2link"]["post_shock_rmse"]), "#805AD5"),
        ("Qwen2.5\narm2link (ZR)", float(univs["qwen25_7b"]["zero_retrain"]["lam_1.00"]["robotics"]["arm2link"]["post_shock_rmse"]),
         float(univs["qwen25_7b"]["zero_retrain"]["lam_0.90"]["robotics"]["arm2link"]["post_shock_rmse"]), "#0D9488"),
        ("BLOOM\narm2link (−ALiBi)", float(univs["bloom_3b"]["zero_retrain"]["alibi_scale_1.00"]["robotics"]["arm2link"]["post_shock_rmse"]),
         float(univs["bloom_3b"]["zero_retrain"]["alibi_scale_0.00"]["robotics"]["arm2link"]["post_shock_rmse"]), "#C53030"),
    ]
    bx = np.arange(len(bars_data))
    w = 0.34
    v0 = [b[1] for b in bars_data]
    v1 = [b[2] for b in bars_data]
    cols = [b[3] for b in bars_data]

    b_base = axD.bar(bx - w / 2, v0, width=w, color="#CBD5E0", edgecolor="#4A5568", linewidth=0.7, label="Baseline Anchor")
    b_dial = axD.bar(bx + w / 2, v1, width=w, color=cols, edgecolor="white", linewidth=0.7, label="After Gauge Dial")
    for bars in (b_base, b_dial):
        for bar in bars:
            h = bar.get_height()
            axD.text(bar.get_x() + bar.get_width() / 2, h + 0.025, f"{h:.2f}", ha="center", va="bottom", fontsize=5.6, fontweight="bold")

    axD.set_xticks(bx)
    axD.set_xticklabels([b[0] for b in bars_data], fontsize=6.1)
    axD.set_ylim(0.0, max(max(v0), max(v1)) * 1.28)
    axD.set_ylabel("Shock RMSE (10×q2d)", fontsize=7.0)
    axD.grid(True, axis="y", linestyle=":", alpha=0.45)
    axD.legend(loc="upper left", fontsize=5.4, frameon=True, facecolor="white", framealpha=0.93)
    axD.set_title("D. Closed-Loop Shock Robotics (64 Shock Episodes)", pad=6)

    fig.suptitle(
        "Phase XIV (Exp 17R): The Zero-Shot Forgetting-Factor Gauge Dial — 1 Line of Logit Math Continuously Transforms Frozen 0%-MLP Transformers Into Analytical FF-RLS",
        fontsize=10.3, fontweight="bold", y=0.975,
    )
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved Publication Figure 18 -> {out_path}")


if __name__ == "__main__":
    main()
