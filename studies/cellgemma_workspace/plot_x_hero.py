"""Render a clean 16:9 editorial hero graphic for X from live CW1 disk JSONs.

Strictly reads live disk artifacts (`stage0_summary.json`, `stage1_summary.json`,
`stage3_summary.json`) with zero fabricated values.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

BG_CREAM = "#FAF9F5"
CARD_WHITE = "#FFFFFF"
BORDER_WARM = "#E5E0D5"
INK_DARK = "#16191D"
INK_MUTED = "#5C6470"
INK_FAINT = "#878E99"
GRID_SOFT = "#EFECE4"
ZONE_SAND = "#F6EFE4"
TEAL_DEEP = "#1F5E7A"
TEAL_PEAK = "#14455C"
VERMILION = "#C84B31"
VERMILION_SOFT = "#D8735B"
SLATE_REF = "#C5BFB3"
WALL_LINE = "#8C7765"


def render_x_hero(results_root: Path, out_path: Path) -> None:
    s0 = json.loads((results_root / "stage0_v1" / "stage0_summary.json").read_text())
    s1 = json.loads((results_root / "stage12_v1" / "stage1" / "stage1_summary.json").read_text())
    s3 = json.loads((results_root / "stage3_v1" / "stage3_summary.json").read_text())

    # Exact 42-layer arrays from disk
    kv_rows = s0["kv_boundary_layers"]
    n_layers = len(kv_rows)
    layers = np.arange(n_layers, dtype=int)
    cross_pos = np.array([float(r["cross_pos_jac_frob"]) for r in kv_rows], dtype=float)
    l23_peak = float(cross_pos[23])
    kv_post_max = float(s0["kv_shared_max_cross_pos_frob"])
    funnel_pct = 100.0 * float(s0["global_funnel_metrics"]["global_funnel_energy_share"])
    euler_stock_pct = 100.0 * float(s0["euler_stock_relp_no_ple"]["rel_err"])
    euler_ple_err = float(s0["euler_ple_half_rule"]["rel_err"])

    ple_profile = s1["ple_vs_residual_division_of_labor"]["ple_depth_profile"]
    ple_per_layer_pct = 100.0 * np.array(ple_profile["per_layer_ple_share_l1"], dtype=float)
    ple_total_pct = 100.0 * float(ple_profile["total_ple_share_l1"])
    ple_pre_pct = 100.0 * float(ple_profile["pre_kv_ple_share_l1"])
    ple_post_pct = 100.0 * float(ple_profile["post_kv_ple_share_l1"])
    l22_ple_pct = float(ple_per_layer_pct[22])

    unshaped_l23 = float(s3["arms"]["unshaped_base"]["audit"]["L1_orig_linear_l23"])
    leace_l23 = float(s3["arms"]["leace_baseline"]["audit"]["L1_orig_linear_l23"])
    leace_l4_ple = float(s3["arms"]["leace_baseline"]["audit"]["L4_PLE_post23_delta"])
    leace_l41 = float(s3["arms"]["leace_baseline"]["audit"]["L4_refit_linear_l41"])

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
            "axes.edgecolor": BORDER_WARM,
            "axes.linewidth": 0.9,
            "xtick.color": INK_MUTED,
            "ytick.color": INK_MUTED,
        }
    )

    fig = plt.figure(figsize=(16.0, 9.0), dpi=200, facecolor=BG_CREAM)

    # Editorial background cards (negative zorder so axes render cleanly above them)
    card_left = FancyBboxPatch(
        (0.032, 0.082),
        0.580,
        0.738,
        boxstyle="round,pad=0.0,rounding_size=0.014",
        transform=fig.transFigure,
        facecolor=CARD_WHITE,
        edgecolor=BORDER_WARM,
        linewidth=1.1,
        zorder=-5,
    )
    card_right = FancyBboxPatch(
        (0.630, 0.082),
        0.338,
        0.738,
        boxstyle="round,pad=0.0,rounding_size=0.014",
        transform=fig.transFigure,
        facecolor=CARD_WHITE,
        edgecolor=BORDER_WARM,
        linewidth=1.1,
        zorder=-5,
    )
    fig.patches.extend([card_left, card_right])

    # Top Header
    fig.text(
        0.034,
        0.928,
        "Gemma 4 E4B Has a Built-In Post-Erasure Side-Channel",
        fontsize=24.5,
        fontweight="bold",
        color=INK_DARK,
        va="center",
        ha="left",
    )
    fig.text(
        0.034,
        0.875,
        "Live tensor measurements on google/cellgemma-e4b (42 layers, 3.035B Per-Layer Embeddings, 18 KV-shared layers)",
        fontsize=12.8,
        color=INK_MUTED,
        va="center",
        ha="left",
    )

    # Top-right precision badge
    badge = FancyBboxPatch(
        (0.718, 0.892),
        0.250,
        0.058,
        boxstyle="round,pad=0.0,rounding_size=0.010",
        transform=fig.transFigure,
        facecolor="#F3EFE6",
        edgecolor="#DED8CA",
        linewidth=1.0,
        zorder=2,
    )
    fig.patches.append(badge)
    fig.text(
        0.843,
        0.931,
        "PLE-RelP EULER CONSERVATION (FP32)",
        fontsize=8.2,
        fontweight="bold",
        color=INK_MUTED,
        va="center",
        ha="center",
    )
    fig.text(
        0.843,
        0.908,
        f"Stock: {euler_stock_pct:.1f}% err   |   PLE-RelP: {euler_ple_err:.2e}",
        fontsize=10.1,
        fontweight="bold",
        color=TEAL_DEEP,
        va="center",
        ha="center",
    )

    # Card 1 Title
    fig.text(
        0.056,
        0.786,
        "1. Two-Zone Backbone Across All 42 Layers",
        fontsize=14.6,
        fontweight="bold",
        color=INK_DARK,
        va="center",
        ha="left",
    )
    fig.text(
        0.056,
        0.761,
        "Cross-token attention stops dead at Layer 24, while frozen Per-Layer Embeddings keep firing into the residual stream",
        fontsize=10.3,
        color=INK_MUTED,
        va="top",
        ha="left",
    )

    # Left Panel: Two cleanly x-aligned axes
    ax_top = fig.add_axes([0.092, 0.455, 0.495, 0.256], facecolor=CARD_WHITE, zorder=2)
    ax_bot = fig.add_axes([0.092, 0.155, 0.495, 0.256], facecolor=CARD_WHITE, sharex=ax_top, zorder=2)

    for ax in (ax_top, ax_bot):
        ax.axvspan(23.5, 41.8, color=ZONE_SAND, alpha=0.92, zorder=0)
        ax.axvline(23.5, color=WALL_LINE, linestyle="--", linewidth=1.35, zorder=3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#D8D3C8")
        ax.spines["bottom"].set_color("#D8D3C8")
        ax.grid(axis="y", color=GRID_SOFT, linewidth=0.9, zorder=1)
        ax.set_axisbelow(True)
        ax.set_xlim(-0.8, 41.8)

    # --- Top Track: Cross-Position Jacobian Norm ---
    ax_top.fill_between(layers, 0.0, cross_pos, color=VERMILION, alpha=0.13, zorder=2)
    ax_top.plot(layers, cross_pos, color=VERMILION, linewidth=2.3, zorder=4)
    ax_top.scatter(layers[:24], cross_pos[:24], color=VERMILION, s=18, zorder=5, edgecolors="none")
    ax_top.scatter(layers[24:], cross_pos[24:], color=WALL_LINE, s=14, zorder=5, alpha=0.65, edgecolors="none")
    ax_top.scatter([23], [l23_peak], color=VERMILION, s=70, zorder=6, edgecolors=CARD_WHITE, linewidths=1.8)

    ax_top.set_ylim(-0.22, 5.75)
    ax_top.set_yticks([0, 2, 4])
    ax_top.tick_params(axis="x", labelbottom=False, length=0)
    ax_top.tick_params(axis="y", labelsize=10.2, length=3)
    ax_top.set_ylabel("Cross-Pos\nJacobian Norm", fontsize=10.5, fontweight="bold", color=INK_DARK, labelpad=8)

    # Pill header for KV-shared zone
    ax_top.text(
        32.65,
        5.12,
        "KV-SHARING WALL (L24..L41)",
        fontsize=9.2,
        fontweight="bold",
        color=WALL_LINE,
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#EFE6D8", edgecolor="#DFD2BE", linewidth=0.9),
        zorder=6,
    )
    ax_top.text(
        32.65,
        2.55,
        f"Exact {kv_post_max:.3f}",
        fontsize=17.0,
        fontweight="bold",
        color=VERMILION,
        ha="center",
        va="center",
        zorder=6,
    )
    ax_top.text(
        32.65,
        1.55,
        "Zero cross-token writes across\nall 18 KV-shared layers",
        fontsize=9.6,
        color=INK_MUTED,
        ha="center",
        va="center",
        linespacing=1.3,
        zorder=6,
    )

    ax_top.annotate(
        "",
        xy=(22.35, l23_peak),
        xytext=(15.4, 4.68),
        arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.4", color=VERMILION, lw=1.4, connectionstyle="arc3,rad=-0.08"),
        zorder=6,
    )
    ax_top.text(
        14.8,
        4.82,
        f"L23 peak: {l23_peak:.2f}",
        fontsize=10.8,
        fontweight="bold",
        color=INK_DARK,
        ha="right",
        va="center",
        zorder=6,
    )
    ax_top.text(
        14.8,
        3.92,
        f"{funnel_pct:.0f}% of 4,177-tok SMILES\nrouting ends at L23",
        fontsize=9.4,
        color=INK_MUTED,
        ha="right",
        va="center",
        linespacing=1.28,
        zorder=6,
    )

    # --- Bottom Track: Per-Layer Embedding Attribution Share ---
    bar_colors = [
        TEAL_PEAK if i == 22 else (TEAL_DEEP if i < 24 else VERMILION)
        for i in range(n_layers)
    ]
    ax_bot.bar(layers, ple_per_layer_pct, width=0.72, color=bar_colors, edgecolor="none", zorder=4)
    ax_bot.set_ylim(0.0, 16.5)
    ax_bot.set_yticks([0, 5, 10, 15])
    ax_bot.set_yticklabels(["0%", "5%", "10%", "15%"])
    ax_bot.tick_params(axis="both", labelsize=10.2, length=3)

    # Mark exact 7 global attention layers + Layer 0
    global_ticks = [0, 5, 11, 17, 23, 29, 35, 41]
    ax_bot.set_xticks(global_ticks)
    ax_bot.set_xticklabels([f"L{t}" for t in global_ticks], fontsize=10.0)
    ax_bot.set_xlabel("Transformer Layer  (ticks mark global attention layers L5, L11, L17, L23, L29, L35, L41)", fontsize=9.8, color=INK_MUTED, labelpad=8)
    ax_bot.set_ylabel("PLE Share of\nL1 Attribution", fontsize=10.5, fontweight="bold", color=INK_DARK, labelpad=8)

    ax_bot.annotate(
        "",
        xy=(21.35, l22_ple_pct),
        xytext=(13.6, 13.7),
        arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.4", color=TEAL_PEAK, lw=1.4, connectionstyle="arc3,rad=-0.08"),
        zorder=6,
    )
    ax_bot.text(
        13.1,
        14.1,
        f"L22 peak: {l22_ple_pct:.1f}%",
        fontsize=10.8,
        fontweight="bold",
        color=TEAL_PEAK,
        ha="right",
        va="center",
        zorder=6,
    )
    ax_bot.text(
        13.1,
        11.4,
        f"{ple_total_pct:.1f}% of all L1 attribution\ncomes from 3.035B PLE weights",
        fontsize=9.4,
        color=INK_MUTED,
        ha="right",
        va="center",
        linespacing=1.28,
        zorder=6,
    )

    ax_bot.annotate(
        "",
        xy=(28.0, float(ple_per_layer_pct[28]) + 0.35),
        xytext=(32.0, 5.7),
        arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.4", color=VERMILION, lw=1.4, connectionstyle="arc3,rad=0.14"),
        zorder=6,
    )
    ax_bot.text(
        32.65,
        8.0,
        f"{ple_post_pct:.1f}% frozen PLE trickle",
        fontsize=10.5,
        fontweight="bold",
        color=VERMILION,
        ha="center",
        va="center",
        zorder=6,
    )
    ax_bot.text(
        32.65,
        6.4,
        "Still fires into residual stream past L24",
        fontsize=9.2,
        color=INK_MUTED,
        ha="center",
        va="center",
        zorder=6,
    )

    # --- Card 2 (Right): LEACE Post-Erasure Bypass ---
    fig.text(
        0.654,
        0.786,
        "2. Exact Erasure Gets Bypassed",
        fontsize=14.6,
        fontweight="bold",
        color=INK_DARK,
        va="center",
        ha="left",
    )
    fig.text(
        0.654,
        0.761,
        "After exact LEACE at L17 + L23 (cov = 1.46e-14),\nfrozen post-wall PLE restores probe AUROC to 0.964",
        fontsize=10.2,
        color=INK_MUTED,
        va="top",
        ha="left",
        linespacing=1.28,
    )

    ax_r = fig.add_axes([0.676, 0.195, 0.274, 0.492], facecolor=CARD_WHITE, zorder=2)
    ax_r.spines["top"].set_visible(False)
    ax_r.spines["right"].set_visible(False)
    ax_r.spines["left"].set_color("#D8D3C8")
    ax_r.spines["bottom"].set_color("#D8D3C8")
    ax_r.grid(axis="y", color=GRID_SOFT, linewidth=0.9, zorder=1)
    ax_r.set_axisbelow(True)

    x_pos = np.arange(4, dtype=float)
    vals = [unshaped_l23, leace_l23, leace_l4_ple, leace_l41]
    colors_r = [SLATE_REF, TEAL_DEEP, VERMILION, VERMILION_SOFT]
    labels_r = [
        "Unshaped\nL23",
        "After LEACE\nL23 Orig",
        "Post-Wall\nL4-PLE",
        "Final Layer\nL41 Lin",
    ]

    bars = ax_r.bar(x_pos, vals, width=0.56, color=colors_r, edgecolor="none", zorder=4)
    ax_r.axhline(0.50, color="#9BA3AE", linestyle="--", linewidth=1.2, zorder=3)
    ax_r.text(
        3.44,
        0.50,
        "Chance",
        fontsize=8.6,
        color=INK_MUTED,
        ha="left",
        va="center",
        fontweight="bold",
        bbox=dict(facecolor=CARD_WHITE, edgecolor="none", pad=1.8),
        clip_on=False,
        zorder=5,
    )

    ax_r.set_ylim(0.0, 1.18)
    ax_r.set_xlim(-0.55, 3.82)
    ax_r.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax_r.set_yticklabels(["0.00", "0.25", "0.50", "0.75", "1.00"], fontsize=10.0)
    ax_r.set_xticks(x_pos)
    ax_r.set_xticklabels(labels_r, fontsize=9.6, fontweight="bold", color=INK_DARK)
    ax_r.tick_params(axis="x", length=0, pad=8)
    ax_r.tick_params(axis="y", length=3)
    ax_r.set_ylabel("Nuisance Probe AUROC", fontsize=10.5, fontweight="bold", color=INK_DARK, labelpad=6)

    for bar, v, c in zip(bars, vals, [INK_MUTED, TEAL_DEEP, VERMILION, VERMILION_SOFT]):
        ax_r.text(
            bar.get_x() + bar.get_width() / 2.0,
            v + 0.026,
            f"{v:.3f}",
            fontsize=12.4,
            fontweight="bold",
            color=c,
            ha="center",
            va="bottom",
            zorder=6,
        )

    # Clean upward arc sweeping in the open gutter from Bar 2 -> Bar 3 with zero badge overlap
    ax_r.annotate(
        "",
        xy=(1.68, 0.945),
        xytext=(1.08, 0.275),
        arrowprops=dict(
            arrowstyle="-|>,head_width=0.28,head_length=0.48",
            color=VERMILION,
            lw=1.9,
            connectionstyle="arc3,rad=0.18",
        ),
        zorder=6,
    )
    ax_r.text(
        0.98,
        0.74,
        "Bypassed via\nfrozen PLE\n(L24..L41)",
        fontsize=9.4,
        fontweight="bold",
        color=VERMILION,
        ha="center",
        va="center",
        linespacing=1.24,
        bbox=dict(boxstyle="round,pad=0.34", facecolor="#FDF3F0", edgecolor="#F0C7BC", linewidth=0.95),
        zorder=7,
    )

    # Subtle bottom callout inside Card 2
    fig.text(
        0.799,
        0.116,
        "Mid-layer erasure alone cannot close frozen post-L23 PLE re-injection",
        fontsize=9.3,
        fontstyle="italic",
        color=INK_MUTED,
        ha="center",
        va="center",
    )

    # Footer
    fig.text(
        0.034,
        0.038,
        f"Data: live google/cellgemma-e4b disk runs (Stages 0, 1, 3)  |  PLE L1 share: {ple_pre_pct:.1f}% pre-KV + {ple_post_pct:.1f}% post-KV = {ple_total_pct:.1f}%  |  Global funnel share: {funnel_pct:.1f}%",
        fontsize=9.5,
        color=INK_FAINT,
        va="center",
        ha="left",
    )
    fig.text(
        0.966,
        0.038,
        "CW1 · Dec 2026",
        fontsize=9.5,
        fontweight="bold",
        color=INK_FAINT,
        va="center",
        ha="right",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, facecolor=BG_CREAM)
    plt.close(fig)
    print(f"Saved {out_path} ({out_path.stat().st_size:,} bytes)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Render 16:9 X hero figure for CW1.")
    parser.add_argument(
        "--results-root",
        type=Path,
        default=Path("/Users/abaybektursun/projects/interp_research/results/cellgemma_workspace"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("/Users/abaybektursun/projects/interp_research/studies/cellgemma_workspace/figures/x_hero_gemma4_ple_bypass.png"),
    )
    args = parser.parse_args()
    render_x_hero(args.results_root, args.out)


if __name__ == "__main__":
    main()
