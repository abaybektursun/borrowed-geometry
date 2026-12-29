"""Generate Publication Figure 16 (Phase XII — Exp 17P):
Breaking the Preconditioning vs. Forgetting Pareto Frontier —
Causal Surgical Dissection of Parallel & Serial Hybrid SSM+Attention Models.

Three publication panels:
  A. Pareto Frontier Breakthrough & Two-Way Causal Teleportation Phase Diagram
     (kappa=100 MSE vs. Shock-Crossed Flush Ratio): plots Phase XI Class I & II
     pure paradigms in background + all 4 0%-MLP Hybrid architectures with
     explicit within-weights surgical intervention arrows ([-Attn] -> Class II,
     [-Mamba Sel] -> Class I).
  B. Within-Weights Causal Division of Labor: Super-Additive High-Dim C1a (d=16)
     Capacity Across All 4 Hybrid Families vs. Pure Softmax Failure Line.
  C. All-Time Frozen Closed-Loop Robotics Leaderboard (quad2d & arm2link,
     64 Shock Episodes): 0%-MLP Hybrid SSM+Attention Crystals Shatter Every
     Pure Paradigm & Classical FF-RLS.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np


def main() -> None:
    repo = Path(__file__).resolve().parents[3]
    p17o = json.loads((repo / "studies/borrowed_geometry/results/exp17o_operator_id/summary.json").read_text())
    p17p = json.loads((repo / "studies/borrowed_geometry/results/exp17p_hybrid_pareto/summary.json").read_text())
    out_path = repo / "studies/borrowed_geometry/results/phase5_figures/fig16_exp17p_hybrid_pareto_dissection.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    m17o = p17o["models"]
    m17p = p17p["models"]
    z_ctrl = p17p.get("zamba2_matched_pre_rms_false_ctrl", {})
    algos = p17o["analytical_c1a"]

    def get_rec(key: str) -> dict:
        # Use 100%-matched pre_rmsnorm=False quartet for Zamba2-2.7B ablation comparisons!
        if key.startswith("zamba2_2.7b__") and key in z_ctrl:
            return z_ctrl[key]
        return m17p[key]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.0,
        "axes.titlesize": 9.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.0,
        "xtick.labelsize": 7.3,
        "ytick.labelsize": 7.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig = plt.figure(figsize=(17.6, 5.8), dpi=300)
    # Explicit manual panel axes give Panel C's y-labels a wide collision-free gutter!
    axA = fig.add_axes([0.046, 0.145, 0.295, 0.685])
    axB = fig.add_axes([0.395, 0.145, 0.245, 0.685])
    axC = fig.add_axes([0.768, 0.145, 0.220, 0.685])

    # =====================================================================
    # Panel A: Pareto Breakthrough & Two-Way Causal Teleportation Arrows
    # =====================================================================
    # Background shaded Class I & Class II regions
    axA.axhspan(0.20, 0.39, xmin=0.56, xmax=0.97, color="#EBF8FF", alpha=0.50, zorder=0)
    axA.axhspan(0.50, 0.78, xmin=0.33, xmax=0.54, color="#FFF5F5", alpha=0.55, zorder=0)
    axA.axvline(1.0, color="#A0AEC0", linestyle=":", linewidth=1.0, zorder=1)

    # Plot Phase XI pure paradigms as soft faded anchors
    pure_class1 = [
        ("llama31_8b", "Llama-3.1"),
        ("qwen25_7b", "Qwen2.5"),
        ("progen2_medium", "ProGen2"),
        ("rwkv4_1.5b_0mlp", "RWKV-4"),
    ]
    pure_class2 = [
        ("mamba_codestral_7b", "Codestral"),
        ("mamba1_2.8b", "Mamba-1"),
        ("mamba2_2.7b", "Mamba-2"),
    ]
    for k, lbl in pure_class1:
        x = float(m17o[k]["shock_c1a"]["shock_flush_ratio_stale_over_fresh"])
        y = float(m17o[k]["kappa_mse"]["k100"])
        axA.scatter([x], [y], s=42, marker="o", color="#90CDF4", edgecolor="#3182CE", alpha=0.72, zorder=2)
    axA.text(1.58, 0.135, "Pure Class I\n(Softmax + RWKV-4)", fontsize=6.1, color="#2B6CB0", ha="right", va="bottom", style="italic")

    for k, lbl in pure_class2:
        x = float(m17o[k]["shock_c1a"]["shock_flush_ratio_stale_over_fresh"])
        y = float(m17o[k]["kappa_mse"]["k100"])
        axA.scatter([x], [y], s=46, marker="P", color="#FEB2B2", edgecolor="#C53030", alpha=0.75, zorder=2)
    axA.text(0.21, 0.745, "Pure Class II\n(Mamba-1/2, Codestral)", fontsize=6.0, color="#C53030", ha="left", va="top", style="italic")

    # Analytical anchors
    for akey, lbl, col, dy in [
        ("ff_rls_090", "FF-RLS (λ=0.90)", "#1B8A5A", 0.02),
        ("rls_exact", "Exact Static RLS", "#1A202C", 0.02),
    ]:
        x = float(algos[akey]["shock_c1a"]["shock_flush_ratio_stale_over_fresh"])
        y = float(algos[akey]["kappa_mse"]["k100"])
        axA.scatter([x], [y], s=105, marker="*", color=col, zorder=5)
        axA.text(x + 0.03, y + dy, lbl, fontsize=6.2, fontweight="bold", color=col, va="bottom", ha="left")

    # Helper for (flush, k100) using matched Zamba2 pre_rms=False controls
    def xy17p(key: str) -> tuple[float, float]:
        rec = get_rec(key)
        return (
            float(rec["shock_c1a"]["shock_flush_ratio_stale_over_fresh"]),
            float(rec["kappa_mse"]["k100"]),
        )

    # Plot the 4 Hybrid Families + Explicit Causal Teleportation Arrows!
    hybrids = [
        ("zamba2_2.7b", "Zamba2-2.7B\n(matched rms=F)", "#6B46C1", "s", (0.64, 0.210), "center", True),
        ("granite4_h_1b", "Granite-4-H-1B\n(0%-MLP Hybrid)", "#0D9488", "D", (1.46, 0.425), "center", True),
        ("falcon_h1_3b", "Falcon-H1-3B\n(0%-MLP Parallel)", "#D97706", "^", (0.50, 0.455), "center", False),
        ("bamba_9b", "Bamba-9B-v2\n(0%-MLP Sparse)", "#BE123C", "v", (0.66, 0.855), "left", True),
    ]

    # Also plot Zamba2-2.7B 1200-step 0%-MLP Pareto record (flush=1.038, k100=0.131) as a hollow star anchor!
    zx_best = float(m17p["zamba2_2.7b__hybrid_0mlp"]["shock_c1a"]["shock_flush_ratio_stale_over_fresh"])
    zy_best = float(m17p["zamba2_2.7b__hybrid_0mlp"]["kappa_mse"]["k100"])
    axA.scatter([zx_best], [zy_best], s=115, marker="*", color="#6B46C1", edgecolor="white", linewidth=0.9, zorder=8)
    axA.annotate(
        "Zamba2-2.7B (1200st)\nκ=100=0.131, C1a=0.073!",
        xy=(zx_best, zy_best), xytext=(0.64, 0.115),
        fontsize=5.9, fontweight="bold", color="#553C9A", ha="center", va="center",
        arrowprops=dict(arrowstyle="-", color="#6B46C1", lw=0.75, alpha=0.8),
        zorder=9,
    )

    for fam, lbl, col, mk, (tx, ty), ha, has_nosel in hybrids:
        xh, yh = xy17p(f"{fam}__hybrid_0mlp")
        xm, ym = xy17p(f"{fam}__mamba_only_0mlp")

        # Main Hybrid 0%-MLP point (bold marker)
        axA.scatter([xh], [yh], s=95, marker=mk, color=col, edgecolor="white", linewidth=1.1, zorder=8)
        axA.annotate(
            lbl, xy=(xh, yh), xytext=(tx, ty),
            fontsize=6.2, fontweight="bold", color=col, ha=ha, va="center",
            arrowprops=dict(arrowstyle="-", color=col, lw=0.8, alpha=0.75),
            zorder=9,
        )

        # [-Attn] Mamba-only point + dashed arrow
        axA.scatter([xm], [ym], s=48, marker=mk, facecolor="white", edgecolor=col, linewidth=1.3, zorder=6)
        if abs(xm - xh) + abs(ym - yh) > 0.05:
            rad = -0.25 if fam == "zamba2_2.7b" else (0.25 if fam == "granite4_h_1b" else -0.2)
            axA.annotate(
                "", xy=(xm, ym), xytext=(xh, yh),
                arrowprops=dict(arrowstyle="-|>", color=col, lw=1.25, linestyle="--", connectionstyle=f"arc3,rad={rad}", alpha=0.85),
                zorder=5,
            )

        # [-Mamba Sel] Attention-selective-only point + solid arrow
        if has_nosel:
            xn, yn = xy17p(f"{fam}__hybrid_no_sel_0mlp")
            axA.scatter([xn], [yn], s=48, marker="X", color=col, edgecolor="white", linewidth=0.6, zorder=7)
            rad2 = 0.22 if fam == "zamba2_2.7b" else (-0.25 if fam == "granite4_h_1b" else 0.18)
            axA.annotate(
                "", xy=(xn, yn), xytext=(xh, yh),
                arrowprops=dict(arrowstyle="-|>", color=col, lw=1.25, linestyle="-", connectionstyle=f"arc3,rad={rad2}", alpha=0.80),
                zorder=5,
            )

    # Compact arrow legend inside Panel A
    axA.text(
        0.90, 0.985,
        "Filled = 0%-MLP Hybrid   |   Hollow + dashed arrow = −Attention (→ Class II)\n"
        "× + solid arrow = −Mamba Selectivity (→ Class I flat κ=100, stale flush!)",
        fontsize=5.75, color="#2D3748", ha="center", va="top",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#F7FAFC", edgecolor="#CBD5E0"),
    )

    # Callout labels for key teleported endpoints
    axA.text(0.92, 0.618, "Falcon −Attn\n(κ100 +82%!)", fontsize=5.5, color="#D97706", ha="left", va="bottom", fontweight="bold")
    axA.text(1.27, 0.245, "Zamba2 −Mamba Sel\n(flat κ100, flush=1.32!)", fontsize=5.4, color="#6B46C1", ha="center", va="top", fontweight="bold")
    axA.text(1.25, 0.505, "−Mamba Sel\n(Bamba → Class I!)", fontsize=5.5, color="#BE123C", ha="center", va="bottom", fontweight="bold")
    axA.text(0.75, 0.355, "Granite\n−Attn", fontsize=5.5, color="#0D9488", ha="right", va="center", fontweight="bold")

    axA.set_xlim(0.18, 1.62)
    axA.set_ylim(-0.03, 1.01)
    axA.set_xlabel("Shock-Crossed Flush Ratio RMS(J_pre) / RMS(J_post)  [← Better Flush]")
    axA.set_ylabel("Zero-Shot OOD Ill-Conditioned C1a MSE (κ = 100)  [↓ Better Precond]")
    axA.grid(True, linestyle=":", alpha=0.42)
    axA.set_title("A. Pareto Breakthrough & Two-Way Causal Teleportation", pad=12)

    # =====================================================================
    # Panel B: Super-Additive High-Dim C1a (d=16) Capacity Dissection
    # =====================================================================
    fams_b = [
        ("zamba2_2.7b", "Zamba2-2.7B\n(3 Attn+14 M2)"),
        ("granite4_h_1b", "Granite-4-H\n(2 Attn+12 M2)"),
        ("bamba_9b", "Bamba-9B-v2\n(2 Attn+10 M2)"),
        ("falcon_h1_3b", "Falcon-H1-3B\n(8 M2 || Attn)"),
    ]
    x_pos = np.arange(len(fams_b))
    w = 0.25

    v_hyb = [float(get_rec(f"{f}__hybrid_0mlp")["dim_scaling_c1a"]["d16"]["eval_l64"]) for f, _ in fams_b]
    v_mam = [float(get_rec(f"{f}__mamba_only_0mlp")["dim_scaling_c1a"]["d16"]["eval_l64"]) for f, _ in fams_b]
    v_nos = [float(get_rec(f"{f}__hybrid_no_sel_0mlp")["dim_scaling_c1a"]["d16"]["eval_l64"]) for f, _ in fams_b]

    b1 = axB.bar(x_pos - w, v_hyb, width=w, color="#5A3E9E", edgecolor="white", label="0%-MLP Hybrid (BOTH)")
    b2 = axB.bar(x_pos, v_mam, width=w, color="#DD6B20", edgecolor="white", label="−Attention (Mamba-2 Only)")
    b3 = axB.bar(x_pos + w, v_nos, width=w, color="#4299E1", edgecolor="white", label="−Mamba Selectivity (Attn Only)")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            axB.text(
                bar.get_x() + bar.get_width() / 2.0, h + 0.018, f"{h:.2f}",
                ha="center", va="bottom", fontsize=6.0, fontweight="bold", color="#1A202C",
            )

    axB.axhline(1.00, color="#E53E3E", linestyle="--", linewidth=1.15, zorder=1)
    axB.text(2.15, 1.028, "Pure Softmax LLMs fail (0.99–1.03)", fontsize=5.8, fontweight="bold", color="#C53030", ha="center", va="bottom",
             bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.88))

    axB.annotate(
        "Super-additive synergy:\nNeither branch alone\nsolves d=16!",
        xy=(1 - w, v_hyb[1] + 0.08), xytext=(1.96, 0.72),
        fontsize=5.7, fontweight="bold", color="#0D9488", ha="center",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#E6FFFA", edgecolor="#81E6D9"),
        arrowprops=dict(arrowstyle="->", color="#0D9488", lw=1.05, connectionstyle="arc3,rad=0.16"),
    )

    axB.set_xticks(x_pos)
    axB.set_xticklabels([lbl for _, lbl in fams_b], fontsize=6.6)
    axB.set_ylim(0.0, 1.32)
    axB.set_ylabel("High-Dim C1a (d = 16, L = 64) Held-Out MSE  [↓ Better]")
    axB.grid(True, axis="y", linestyle=":", alpha=0.45)
    axB.legend(loc="upper left", fontsize=6.0, frameon=True, facecolor="white", framealpha=0.95)
    axB.set_title("B. Division of Labor on High-Dim Capacity (d = 16)", pad=12)

    # =====================================================================
    # Panel C: All-Time Frozen Closed-Loop Robotics Leaderboard (quad2d & arm2link)
    # =====================================================================
    rob_rows = [
        ("Zamba2-2.7B (0%-MLP Hybrid)", float(m17p["zamba2_2.7b__hybrid_0mlp"]["robotics"]["quad2d"]["post_shock_rmse"]), float(m17p["zamba2_2.7b__hybrid_0mlp"]["robotics"]["arm2link"]["post_shock_rmse"]), "#6B46C1"),
        ("Granite-4-H-1B (0%-MLP Hybrid)", float(m17p["granite4_h_1b__hybrid_0mlp"]["robotics"]["quad2d"]["post_shock_rmse"]), float(m17p["granite4_h_1b__hybrid_0mlp"]["robotics"]["arm2link"]["post_shock_rmse"]), "#0D9488"),
        ("RWKV-4-430M (0%-MLP 1D Rec.)", 0.0707, 0.1614, "#00A3C4"),
        ("Mamba-2-2.7B (Pure SSM)", 0.0737, 0.2551, "#DD6B20"),
        ("Falcon-H1-3B (0%-MLP Parallel)", float(m17p["falcon_h1_3b__hybrid_0mlp"]["robotics"]["quad2d"]["post_shock_rmse"]), float(m17p["falcon_h1_3b__hybrid_0mlp"]["robotics"]["arm2link"]["post_shock_rmse"]), "#D97706"),
        ("ProGen2-med (32-AA Protein)", 0.0472, 0.3049, "#805AD5"),
        ("Mamba-Codestral-7B (Pure SSM)", 0.0893, 0.3464, "#C53030"),
        ("Qwen2.5-7B (0%-MLP Softmax)", 0.0821, 0.4210, "#3182CE"),
        ("Qwen3-30B-A3B (0%-MLP MoE)", 0.0846, 0.5110, "#2B6CB0"),
    ]
    rob_rows = list(reversed(rob_rows))
    y_pos = np.arange(len(rob_rows))

    arm_vals = [r[2] for r in rob_rows]
    quad_vals = [r[1] for r in rob_rows]
    cols = [r[3] for r in rob_rows]
    names_c = [r[0] for r in rob_rows]

    bars_c = axC.barh(y_pos, arm_vals, height=0.62, color=cols, alpha=0.88, edgecolor="white", linewidth=0.7)
    for idx, (bar, qv, av) in enumerate(zip(bars_c, quad_vals, arm_vals)):
        is_top = idx >= len(rob_rows) - 2
        fw = "bold" if is_top else "normal"
        axC.text(
            av + 0.014, bar.get_y() + bar.get_height() / 2.0,
            f"arm={av:.3f} | quad={qv:.4f}m",
            va="center", ha="left", fontsize=6.15, fontweight=fw, color="#1A202C" if is_top else "#4A5568",
        )

    # Highlight top 2 Hybrid world records
    axC.axhspan(len(rob_rows) - 2.5, len(rob_rows) - 0.5, color="#F3E8FF", alpha=0.45, zorder=0)
    axC.text(
        0.92, len(rob_rows) - 0.9,
        "NEW ALL-TIME RECORDS\n5× sharper arm2link vs Qwen2.5\n& beats FF-RLS (0.0513 m)!",
        fontsize=5.9, fontweight="bold", color="#553C9A", ha="right", va="top",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#FAF5FF", edgecolor="#D6BCFA"),
    )

    axC.set_yticks(y_pos)
    axC.set_yticklabels(names_c, fontsize=6.7)
    axC.set_xlim(0.0, 0.94)
    axC.set_xlabel("Frozen Native arm2link Post-Shock RMSE  [↓ Better; 0% Crash]")
    axC.grid(True, axis="x", linestyle=":", alpha=0.45)
    axC.set_title("C. All-Time Frozen Robotics Records Across All 5 Paradigms", pad=12)

    fig.suptitle(
        "Figure 16 (Phase XII — Exp 17P): Breaking the Preconditioning vs. Forgetting Pareto Frontier in Hybrid SSM+Attention Models\n"
        "Surgical Within-Weights Dissection Across 4 Independent Hybrids (Falcon-H1-3B, Zamba2-2.7B, Granite-4-H-1B, Bamba-9B-v2) Proves Two-Way Class Teleportation",
        fontsize=10.3, fontweight="bold", y=0.972, color="#1A202C",
    )
    fig.text(
        0.5, 0.012,
        "All 16 surgical conditions evaluated on bit-identical Exp 17O episodes (zero retraining across κ=1..100 & t=32 shocks; all backbones frozen; 0% MLPs unless noted).\n"
        "Removing ONLY Attention teleports Hybrids LEFT/UP into Class II (SSM active flush); freezing ONLY Mamba-2 Selectivity teleports them RIGHT into Class I (flat κ=100, stale memory).",
        ha="center", va="bottom", fontsize=6.9, color="#4A5568", style="italic",
    )

    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
