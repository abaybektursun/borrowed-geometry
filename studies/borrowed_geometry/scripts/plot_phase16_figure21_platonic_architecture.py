"""Generate Publication Figure 21 (Phase XVI — Exp 17T):
Iso-Parameter Compact Position-Wise ROM Depth-Placement Law & Unified
Platonic-Transformer Synthesis (ALiBi + Compact L2 ROM) with Live
Full-Depth (12L) & Half-Depth (6L) Closed-Loop Shock Robotics (n=2 Seeds: 42, 101).

Three publication panels:
  A. Depth-Placement & Synthesis Matrix (6 arms x 4 bare 0%-MLP slices: L0..L3,
     L0..L5, L6..L11, L0..L11 C1a MSE) annotated with 100M LM PPL & -L0..2 MLP offload.
  B. Preconditioning (kappa=100) vs. Active Shock Forgetting (flush ratio) Pareto
     Frontier across all 6 data-identical 100M architectures.
  C. Live 64-Episode Closed-Loop Shock Robotics (quad2d & arm2link post-shock RMSE):
     Full 12L (L0..L11) vs. Half-Depth 6L (L0..L5) bare 0%-MLP crystals.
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
    p17t = json.loads(
        (repo / "studies/borrowed_geometry/results/exp17t_platonic_architecture/summary.json").read_text()
    )
    out_path = repo / "studies/borrowed_geometry/results/phase5_figures/fig21_exp17t_platonic_architecture.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    arms = p17t["arms"]
    arm_meta = [
        ("rope_baseline", "RoPE Baseline (39.9M)", "#2B6CB0", "o"),
        ("rope_compact_L1", "RoPE + Compact L1 (+2.6M)", "#3182CE", "^"),
        ("rope_compact_L2", "RoPE + Compact L2 (+2.6M)", "#0D9488", "D"),
        ("rope_compact_L6", "RoPE + Compact L6 (+2.6M)", "#DD6B20", "s"),
        ("alibi_baseline", "ALiBi Baseline (39.9M)", "#6B46C1", "v"),
        ("alibi_compact_L2", "ALiBi + Compact L2 (+2.6M)", "#047857", "*"),
    ]
    present = [m for m in arm_meta if m[0] in arms]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.0,
        "axes.titlesize": 9.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 7.9,
        "xtick.labelsize": 7.1,
        "ytick.labelsize": 7.1,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig = plt.figure(figsize=(18.6, 6.0), dpi=300)
    axA = fig.add_axes([0.140, 0.145, 0.255, 0.690])
    axB = fig.add_axes([0.455, 0.145, 0.225, 0.690])
    axC = fig.add_axes([0.735, 0.145, 0.250, 0.690])

    # =====================================================================
    # Panel A: 6-Arm Depth-Placement & Synthesis Matrix (Bare 0%-MLP C1a)
    # =====================================================================
    slices = [
        ("early_L0_L3", "Early\nL0..L3"),
        ("first_half_L0_L5", "1st Half\nL0..L5"),
        ("second_half_L6_L11", "2nd Half\nL6..L11"),
        ("full_L0_L11", "Full\nL0..L11"),
    ]
    mat = np.zeros((len(present), len(slices)), dtype=np.float64)
    mat_std = np.zeros_like(mat)
    ylabels = []
    for ri, (akey, lbl, col, _) in enumerate(present):
        a = arms[akey]
        dp = a["depth_profile_100m"]
        t = a["trajectory"][-1]
        ylabels.append(f"{lbl}\n[PPL {t['intact_ppl']['mean']:.2f} | −L0..2: {t['no_early_mlp_ppl']['mean']:.0f}]")
        for ci, (skey, _) in enumerate(slices):
            mat[ri, ci] = dp[skey]["c1a_l64"]["mean"]
            mat_std[ri, ci] = dp[skey]["c1a_l64"]["std"]

    im = axA.imshow(mat, cmap="RdYlGn_r", vmin=0.14, vmax=0.98, aspect="auto")
    for ri in range(len(present)):
        for ci in range(len(slices)):
            v, s = mat[ri, ci], mat_std[ri, ci]
            txt_col = "white" if (v < 0.30 or v > 0.88) else "#1A202C"
            txt = f"{v:.2f}\n±{s:.2f}" if s >= 0.005 else f"{v:.2f}"
            axA.text(ci, ri, txt, ha="center", va="center", fontsize=6.5, fontweight="bold", color=txt_col)

    axA.set_xticks(range(len(slices)))
    axA.set_xticklabels([s[1] for s in slices], fontsize=7.0, fontweight="bold")
    axA.set_yticks(range(len(present)))
    axA.set_yticklabels(ylabels, fontsize=6.3, fontweight="bold")
    for tick, (_, _, col, _) in zip(axA.get_yticklabels(), present):
        tick.set_color(col)
    axA.set_title("A. Compact +2.6M ROM Depth-Placement Law (C1a ↓)", pad=10)
    cbar = fig.colorbar(im, ax=axA, fraction=0.046, pad=0.03)
    cbar.ax.tick_params(labelsize=6.5)
    cbar.set_label("C1a MSE [↓ Alive]", fontsize=6.8)

    # =====================================================================
    # Panel B: Preconditioning (kappa=100) vs. Active Shock Forgetting (flush)
    # =====================================================================
    axB.axvline(1.0, color="#718096", linestyle="--", linewidth=1.0, alpha=0.8)
    axB.text(0.98, 0.96, "← Active Forgetting\n(flush < 1.0)", transform=axB.get_xaxis_transform(),
             ha="right", va="top", fontsize=5.8, color="#047857", style="italic")
    axB.text(1.02, 0.96, "Stale Memory →\n(flush > 1.0)", transform=axB.get_xaxis_transform(),
             ha="left", va="top", fontsize=5.8, color="#9B2C2C", style="italic")

    for akey, lbl, col, mk in present:
        op = arms[akey]["operator_17o_100m"]
        fx, fxs = op["flush_ratio"]["mean"], op["flush_ratio"]["std"]
        ky, kys = op["k100"]["mean"], op["k100"]["std"]
        ms = 11.0 if akey == "alibi_compact_L2" else 7.2
        axB.errorbar(
            fx, ky, xerr=fxs, yerr=kys, fmt=mk, color=col, markersize=ms,
            capsize=2.5, elinewidth=1.1, markeredgecolor="white", markeredgewidth=0.7,
            label=lbl.split(" (")[0], zorder=5 if akey == "alibi_compact_L2" else 4,
        )

    axB.set_xlabel("Shock Flush Ratio (Stale / Fresh)  [↓ Active Forgetting]")
    axB.set_ylabel("Anisotropic Preconditioning κ=100 MSE  [↓ Better]")
    axB.set_xlim(0.83, 1.21)
    axB.set_ylim(0.24, 0.475)
    axB.grid(True, linestyle=":", alpha=0.45)
    axB.legend(loc="lower left", fontsize=5.5, frameon=True, facecolor="white", framealpha=0.95)
    axB.set_title("B. Preconditioning vs. Forgetting Pareto Frontier", pad=10)

    # =====================================================================
    # Panel C: Live 64-Episode Shock Robotics — Full 12L vs. Half-Depth 6L
    # =====================================================================
    short_names = {
        "rope_baseline": "RoPE\nBase",
        "rope_compact_L1": "RoPE\n+L1",
        "rope_compact_L2": "RoPE\n+L2",
        "rope_compact_L6": "RoPE\n+L6",
        "alibi_baseline": "ALiBi\nBase",
        "alibi_compact_L2": "ALiBi\n+L2",
    }
    x_c = np.arange(len(present))
    w_c = 0.30

    q12 = [arms[m[0]]["robotics_100m"]["full_L0_L11"]["quad2d"]["post_shock_rmse"]["mean"] for m in present]
    q6 = [arms[m[0]]["robotics_100m"]["first_half_L0_L5"]["quad2d"]["post_shock_rmse"]["mean"] for m in present]
    a12 = [arms[m[0]]["robotics_100m"]["full_L0_L11"]["arm2link"]["post_shock_rmse"]["mean"] for m in present]
    a6 = [arms[m[0]]["robotics_100m"]["first_half_L0_L5"]["arm2link"]["post_shock_rmse"]["mean"] for m in present]

    # Plot arm2link (main high-contrast nonlinear shock robotics benchmark) + quad2d summary note
    b1 = axC.bar(x_c - w_c * 0.56, a12, width=w_c, color="#2B6CB0", edgecolor="white", label="arm2link — Full 12L (0%-MLP)")
    b2 = axC.bar(x_c + w_c * 0.56, a6, width=w_c, color="#0D9488", edgecolor="white", label="arm2link — Half 6L L0..L5 (0%-MLP)")
    axC.axhline(0.1090, color="#047857", linestyle="-.", linewidth=1.0, label="Analytical FF-RLS (0.109)")

    for bar, mv in zip(b1, a12):
        axC.text(bar.get_x() + bar.get_width() / 2.0, min(mv + 0.022, 1.55), f"{mv:.2f}",
                 ha="center", va="bottom", fontsize=5.6, fontweight="bold", color="#1E4E8C")
    for bar, mv in zip(b2, a6):
        axC.text(bar.get_x() + bar.get_width() / 2.0, min(mv + 0.022, 1.55), f"{mv:.2f}",
                 ha="center", va="bottom", fontsize=5.6, fontweight="bold", color="#0F766E")
    axC.text(
        0.50, 0.80, "All 6 arms fly quad2d at 0.034–0.037 m\n(0% crash!) on both 12L & Half-Depth 6L",
        transform=axC.transAxes, ha="center", va="top", fontsize=5.2, style="italic", color="#0F766E",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#E6FFFA", edgecolor="#81E6D9"),
    )

    axC.set_xticks(x_c)
    axC.set_xticklabels([short_names[m[0]] for m in present], fontsize=6.7, fontweight="bold")
    axC.set_ylim(0.0, max(max(a12 + a6) * 1.22, 0.95))
    axC.set_ylabel("Closed-Loop arm2link Post-Shock RMSE  [↓ Better]")
    axC.grid(True, axis="y", linestyle=":", alpha=0.45)
    axC.legend(loc="upper right", fontsize=5.4, frameon=True, facecolor="white", framealpha=0.95)
    axC.set_title("C. Live 64-Ep Shock Robotics: Full 12L vs. Half-Depth 6L", pad=10)

    fig.suptitle(
        "Phase XVI (Exp 17T, 6 Arms x n=2): Compact +2.62M Position-Wise ROM Depth-Placement Law & Unified ALiBi + L2-ROM Platonic-Transformer With Live 6L/12L Shock Robotics",
        fontsize=9.6, fontweight="bold", y=0.975,
    )
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved Publication Figure 21 -> {out_path}")


if __name__ == "__main__":
    main()
