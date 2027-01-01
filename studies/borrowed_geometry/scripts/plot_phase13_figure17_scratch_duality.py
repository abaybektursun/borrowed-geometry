"""Generate Publication Figure 17 (Phase XIII — Exp 17Q):
Confound-Free From-Scratch Genesis of the Preconditioning vs. Forgetting Duality Law,
ALiBi Self-Normalizing Decay, and Hybrid Two-Way Teleportation (100M FineWeb-Edu tokens, n=2 seeds).

Three publication panels:
  A. Confound-Free 100M-Token Duality Phase Diagram (kappa=100 MSE vs. Shock Flush Ratio,
     n=2 seed means +/- range): compares data-identical RoPE, ALiBi, Mamba-2, RWKV-4, and
     Serial Hybrid (10 M2 + 2 RoPE) with within-weights [-Attn] and [-Mamba Sel] teleportation arrows.
  B. Cross-Paradigm Coordinate-Free Jacobian Cosine Matrix (9x9): diagonal shows seed-to-seed
     reproducibility cos(s42, s101); off-diagonal shows cross-paradigm alignment across all twins.
  C. Mid-Stream C2 Dynamics Shock Recovery Curves (t=16..63, shock at t=32, n=2 mean):
     tracks shock flush & exponential recovery across all 5 data-identical architectures.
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
    p17q = json.loads((repo / "studies/borrowed_geometry/results/exp17q_scratch_duality/summary.json").read_text())
    out_path = repo / "studies/borrowed_geometry/results/phase5_figures/fig17_exp17q_scratch_duality_genesis.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    conds = p17q["conditions"]
    algos = p17q["analytical_c1a"]
    lds_algos = p17q["analytical_c2_lds"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.0,
        "axes.titlesize": 9.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.0,
        "xtick.labelsize": 7.2,
        "ytick.labelsize": 7.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig = plt.figure(figsize=(18.0, 5.8), dpi=300)
    axA = fig.add_axes([0.046, 0.145, 0.280, 0.690])
    axB = fig.add_axes([0.402, 0.165, 0.225, 0.670])
    axC = fig.add_axes([0.735, 0.145, 0.248, 0.690])

    # =====================================================================
    # Panel A: Confound-Free 100M-Token Duality Phase Diagram (n=2 seeds)
    # =====================================================================
    axA.axvline(1.0, color="#A0AEC0", linestyle=":", linewidth=1.1, zorder=1)
    axA.axvspan(0.08, 1.00, color="#FFF5F5", alpha=0.45, zorder=0)
    axA.axvspan(1.00, 1.44, color="#EBF8FF", alpha=0.45, zorder=0)

    # Analytical anchors
    for akey, lbl, col, dx, dy in [
        ("ff_rls_090", "FF-RLS (λ=0.90)", "#1B8A5A", 0.03, 0.015),
        ("rls_exact", "Exact Static RLS", "#1A202C", 0.03, 0.015),
    ]:
        ax_x = float(algos[akey]["shock_c1a"]["shock_flush_ratio_stale_over_fresh"])
        ax_y = float(algos[akey]["kappa_mse"]["k100"])
        axA.scatter([ax_x], [ax_y], s=110, marker="*", color=col, zorder=6)
        axA.text(ax_x + dx, ax_y + dy, lbl, fontsize=6.2, fontweight="bold", color=col, va="bottom", ha="left")

    # Plot main 100M twins with n=2 error bars (std across seeds 42, 101)
    twin_specs = [
        ("rope_0mlp", "RoPE\n(0%-MLP)", "#2B6CB0", "o", (0.04, 0.08), "left"),
        ("alibi_0mlp", "ALiBi\n(0%-MLP)", "#0D9488", "D", (-0.08, -0.14), "center"),
        ("mamba2_selective_intact", "Mamba-2\n(Pure SSM)", "#DD6B20", "P", (-0.10, 0.14), "right"),
        ("rwkv4_linear_rec_0mlp", "RWKV-4 (0%-MLP)\n(1D state fails C1a)", "#00A3C4", "^", (-0.12, -0.12), "right"),
        ("hybrid_m2_rope__hybrid_0mlp", "Hybrid 10M2+2RoPE\n(0%-MLP)", "#6B46C1", "s", (0.02, -0.16), "center"),
    ]

    for key, lbl, col, mk, (dx, dy), ha in twin_specs:
        c = conds[key]
        x, ex = c["flush_ratio"]["mean"], c["flush_ratio"]["std"]
        y, ey = c["k100"]["mean"], c["k100"]["std"]
        axA.errorbar(
            [x], [y], xerr=[ex], yerr=[ey],
            fmt=mk, color=col, ecolor=col, elinewidth=1.0, capsize=2.5,
            markersize=7.5, markeredgecolor="white", markeredgewidth=0.9, zorder=8,
        )
        axA.annotate(
            lbl, xy=(x, y), xytext=(x + dx, y + dy),
            fontsize=6.3, fontweight="bold", color=col, ha=ha, va="center",
            arrowprops=dict(arrowstyle="-", color=col, lw=0.75, alpha=0.8),
            zorder=9,
        )

    # Direct RoPE -> ALiBi causal arrow (same architecture, only exponential distance bias!)
    xr, yr = conds["rope_0mlp"]["flush_ratio"]["mean"], conds["rope_0mlp"]["k100"]["mean"]
    xa, ya = conds["alibi_0mlp"]["flush_ratio"]["mean"], conds["alibi_0mlp"]["k100"]["mean"]
    axA.annotate(
        "", xy=(xa, ya), xytext=(xr, yr),
        arrowprops=dict(arrowstyle="-|>", color="#0D9488", lw=1.35, linestyle="-", connectionstyle="arc3,rad=0.22", alpha=0.85),
        zorder=7,
    )

    # Hybrid surgical within-weights teleportation arrows: [-Attn] & [-Mamba Sel]
    xh, yh = conds["hybrid_m2_rope__hybrid_0mlp"]["flush_ratio"]["mean"], conds["hybrid_m2_rope__hybrid_0mlp"]["k100"]["mean"]
    xm, ym = conds["hybrid_m2_rope__mamba_only_0mlp"]["flush_ratio"]["mean"], conds["hybrid_m2_rope__mamba_only_0mlp"]["k100"]["mean"]
    xn, yn = conds["hybrid_m2_rope__hybrid_no_sel_0mlp"]["flush_ratio"]["mean"], conds["hybrid_m2_rope__hybrid_no_sel_0mlp"]["k100"]["mean"]

    axA.scatter([xm], [ym], s=52, marker="s", facecolor="white", edgecolor="#6B46C1", linewidth=1.35, zorder=7)
    axA.annotate(
        "", xy=(xm, ym), xytext=(xh, yh),
        arrowprops=dict(arrowstyle="-|>", color="#6B46C1", lw=1.2, linestyle="--", connectionstyle="arc3,rad=-0.22"),
        zorder=6,
    )
    axA.text(xm + 0.03, ym + 0.065, "Hybrid −Attn\n(→ Class II)", fontsize=5.8, fontweight="bold", color="#6B46C1", ha="left", va="bottom")

    axA.scatter([xn], [yn], s=58, marker="X", color="#6B46C1", edgecolor="white", linewidth=0.6, zorder=7)
    axA.annotate(
        "", xy=(xn, yn), xytext=(xh, yh),
        arrowprops=dict(arrowstyle="-|>", color="#6B46C1", lw=1.2, linestyle="-", connectionstyle="arc3,rad=0.22"),
        zorder=6,
    )
    axA.text(xn + 0.03, yn + 0.055, "Hybrid −Sel\n(→ Class I)", fontsize=5.8, fontweight="bold", color="#6B46C1", ha="left", va="bottom")

    axA.text(0.11, 1.21, "Active Shock Flush (<1.0)", fontsize=6.0, color="#C53030", style="italic", va="top")
    axA.text(1.41, 1.21, "Stale Retention (>1.0)", fontsize=6.0, color="#2B6CB0", style="italic", ha="right", va="top")

    axA.set_xlim(0.08, 1.44)
    axA.set_ylim(-0.04, 1.25)
    axA.set_xlabel("Shock-Crossed Flush Ratio RMS(J_pre)/RMS(J_post)  [← Better Flush]")
    axA.set_ylabel("Zero-Shot OOD Ill-Conditioned C1a MSE (κ = 100)  [↓ Better]")
    axA.grid(True, linestyle=":", alpha=0.45)
    axA.set_title("A. Confound-Free 100M-Token Duality Phase Diagram (n=2)", pad=10)

    # =====================================================================
    # Panel B: 9x9 Cross-Paradigm Coordinate-Free Jacobian Cosine Heatmap
    # =====================================================================
    mat = np.asarray(p17q["jacobian_cosine_matrix_9x9"], dtype=np.float64)
    short_labels = [
        "RoPE (0%-MLP)",
        "ALiBi (0%-MLP)",
        "Mamba-2 (Pure)",
        "RWKV-4 (0%-MLP)",
        "Hybrid (0%-MLP)",
        "Hybrid −Attn",
        "Hybrid −Sel",
        "Hybrid (Intact)",
        "RowShuffle Null",
    ]
    im = axB.imshow(mat, cmap="RdBu_r", vmin=-0.10, vmax=0.80, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            txt_col = "white" if (v > 0.52 or v < -0.02) else "#1A202C"
            fw = "bold" if i == j else "normal"
            axB.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=5.8, color=txt_col, fontweight=fw)

    axB.set_xticks(np.arange(len(short_labels)))
    axB.set_yticks(np.arange(len(short_labels)))
    axB.set_xticklabels(short_labels, rotation=40, ha="right", fontsize=6.4)
    axB.set_yticklabels(short_labels, fontsize=6.5)
    axB.set_title("B. Cross-Paradigm Jacobian Cosine (Diag = s42↔s101)", pad=10)
    cax = fig.add_axes([0.633, 0.165, 0.009, 0.670])
    cb = fig.colorbar(im, cax=cax)
    cb.ax.tick_params(labelsize=6.4)
    cb.set_label("Coordinate-Free Jacobian Cosine", fontsize=6.9, labelpad=4)

    # =====================================================================
    # Panel C: C2 Mid-Stream Dynamics Shock Recovery Curves (t=16..63)
    # =====================================================================
    t_steps = np.arange(16, 64)
    axC.axvline(32, color="#E53E3E", linestyle="--", linewidth=1.15, alpha=0.85, zorder=2)
    axC.text(32.6, 1.72, "t = 32\nRegime Shock", fontsize=6.2, fontweight="bold", color="#C53030", va="top")

    curve_specs = [
        ("rope_0mlp", "RoPE (0%-MLP)", "#2B6CB0", "-", 1.7),
        ("alibi_0mlp", "ALiBi (0%-MLP)", "#0D9488", "-", 2.0),
        ("mamba2_selective_intact", "Mamba-2 (Pure SSM)", "#DD6B20", "-", 1.9),
        ("rwkv4_linear_rec_0mlp", "RWKV-4 (0%-MLP)", "#00A3C4", "-", 1.7),
        ("hybrid_m2_rope__hybrid_0mlp", "Hybrid (0%-MLP)", "#6B46C1", "-", 2.0),
        ("hybrid_m2_rope__hybrid_no_sel_0mlp", "Hybrid −Mamba Sel", "#6B46C1", "--", 1.35),
    ]
    for key, lbl, col, ls, lw in curve_specs:
        c = conds[key]
        curve = np.asarray(c["shock_c2_curve_mean"], dtype=np.float64)[16:64]
        hl = c["shock_c2_hl"]["mean"]
        axC.plot(t_steps, curve, label=f"{lbl} (τ½={hl:.1f})", color=col, linestyle=ls, linewidth=lw, alpha=0.92)

    # Analytical FF-RLS reference
    ff_curve = np.asarray(lds_algos["ff_rls_lds_090"]["per_step_mse"], dtype=np.float64)[16:64]
    axC.plot(t_steps, ff_curve, label="FF-RLS λ=0.90 (Analytical)", color="#1B8A5A", linestyle=":", linewidth=1.6, alpha=0.9)

    axC.set_xlim(16, 63)
    axC.set_ylim(0.0, 1.85)
    axC.set_xlabel("Context Step t  (Regime Reversal Shock at t = 32)")
    axC.set_ylabel("C2 Linear Dynamical System Held-Out MSE  [↓ Better]")
    axC.grid(True, linestyle=":", alpha=0.45)
    axC.legend(loc="upper right", fontsize=5.8, frameon=True, facecolor="white", framealpha=0.94)
    axC.set_title("C. C2 Dynamics Shock Recovery (100M Identical Corpus)", pad=10)

    fig.suptitle(
        "Phase XIII (Exp 17Q): Confound-Free From-Scratch Genesis of the Preconditioning vs. Forgetting Duality Law (100M FineWeb-Edu, n=2 Seeds)",
        fontsize=10.6, fontweight="bold", y=0.975,
    )
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved Publication Figure 17 -> {out_path}")


if __name__ == "__main__":
    main()
