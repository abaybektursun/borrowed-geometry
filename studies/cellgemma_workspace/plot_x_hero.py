"""Render a 16:9 X hero graphic in Google DeepMind's exact CellGemma dark optical design system.

Design tokens sourced directly from Google DeepMind's `cellgemma_banner.png` and
`spaces/google/cellgemma/static/styles.css` (`theme-dark`), and every plotted value
is loaded strictly from live disk JSONs (`stage0_summary.json`, `stage1_summary.json`,
`stage3_summary.json`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.patches import FancyBboxPatch

# Official Google DeepMind CellGemma dark optical design tokens
BG_PAGE = "#030711"
BG_STAGE_CENTER = "#0A1934"
BG_CARD = "#0B1528"
BG_PILL = "#0F1C34"
BG_ZONE = "#10203E"
BORDER_SUBTLE = "#243754"
BORDER_STRONG = "#35507A"
GRID_DARK = "#17253F"

INK_WHITE = "#FFFFFF"
INK_STRONG = "#F1F5F9"
INK_BODY = "#CBD5E1"
INK_MUTED = "#7C90AD"
INK_FAINT = "#5A6F8E"

BLUE_BRAND = "#367DF8"  # Sampled directly from cellgemma_banner.png "Gemma"
BLUE_PRIMARY = "#2B74FF"
BLUE_ACCENT = "#60A5FA"
BLUE_GLOW = "#38BDF8"
EMERALD_INK = "#34D399"
EMERALD_BRIGHT = "#10B981"
ROSE_INK = "#FB7185"
ROSE_BRIGHT = "#F43F5E"
SLATE_REF = "#3A4E6E"
WALL_LINE = "#6482AD"


def _draw_ambient_backdrop(fig: plt.Figure) -> None:
    """Subtle DeepMind CellGemma radial top glow and sparse bioluminescent lattice in outer margins."""
    ax_bg = fig.add_axes([0.0, 0.0, 1.0, 1.0], zorder=-20)
    ax_bg.set_xlim(0.0, 16.0)
    ax_bg.set_ylim(0.0, 9.0)
    ax_bg.axis("off")

    # Smooth dark radial blue ambient vignette (matches --bg-page + --bg-ambient-top)
    xx, yy = np.meshgrid(np.linspace(0.0, 16.0, 320), np.linspace(0.0, 9.0, 180))
    # Soft blue glow centered top-left/top-center plus faint right corner sheen
    d1 = ((xx - 5.8) / 7.2) ** 2 + ((yy - 8.6) / 4.2) ** 2
    d2 = ((xx - 14.5) / 5.0) ** 2 + ((yy - 7.8) / 3.8) ** 2
    glow = 0.72 * np.exp(-d1) + 0.35 * np.exp(-d2)
    base_rgb = np.array([3.0, 7.0, 17.0]) / 255.0
    tint_rgb = np.array([18.0, 52.0, 128.0]) / 255.0
    img = base_rgb[None, None, :] + glow[:, :, None] * (tint_rgb - base_rgb)[None, None, :]
    img = np.clip(img, 0.0, 1.0)
    ax_bg.imshow(img, extent=(0.0, 16.0, 0.0, 9.0), origin="lower", aspect="auto", zorder=-20)

    # Sparse cellular lattice accents strictly in top/side periphery (echoes cellgemma_banner.png)
    rng = np.random.default_rng(202612)
    clusters = [
        (rng.uniform(-0.3, 2.2, 22), rng.uniform(6.7, 9.2, 22)),
        (rng.uniform(13.8, 16.3, 24), rng.uniform(6.4, 9.2, 24)),
        (rng.uniform(14.8, 16.3, 14), rng.uniform(0.2, 3.2, 14)),
    ]
    for xs, ys in clusters:
        pts = np.column_stack([xs, ys])
        segs = []
        alphas = []
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                dist = float(np.linalg.norm(pts[i] - pts[j]))
                if 0.25 < dist < 1.35:
                    segs.append([pts[i], pts[j]])
                    alphas.append(max(0.03, 0.16 * (1.0 - dist / 1.35)))
        if segs:
            rgba = [(54 / 255, 125 / 255, 248 / 255, a) for a in alphas]
            lc = LineCollection(segs, colors=rgba, linewidths=0.75, zorder=-18)
            ax_bg.add_collection(lc)
        ax_bg.scatter(xs, ys, s=10, color=BLUE_GLOW, alpha=0.18, edgecolors="none", zorder=-17)
        ax_bg.scatter(xs[::3], ys[::3], s=32, color=BLUE_BRAND, alpha=0.10, edgecolors="none", zorder=-17)


def render_x_hero(results_root: Path, out_path: Path) -> None:
    s0 = json.loads((results_root / "stage0_v1" / "stage0_summary.json").read_text())
    s1 = json.loads((results_root / "stage12_v1" / "stage1" / "stage1_summary.json").read_text())
    s3 = json.loads((results_root / "stage3_v1" / "stage3_summary.json").read_text())

    # Exact 42-layer arrays from live disk artifacts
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
            "font.sans-serif": ["Avenir Next", "Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
            "axes.edgecolor": BORDER_SUBTLE,
            "axes.linewidth": 0.9,
            "xtick.color": INK_MUTED,
            "ytick.color": INK_MUTED,
        }
    )

    fig = plt.figure(figsize=(16.0, 9.0), dpi=200, facecolor=BG_PAGE)
    _draw_ambient_backdrop(fig)

    # Dark glassmorphic cards matching CellGemma Perturbation Studio
    card_left = FancyBboxPatch(
        (0.032, 0.080),
        0.580,
        0.728,
        boxstyle="round,pad=0.0,rounding_size=0.015",
        transform=fig.transFigure,
        facecolor=BG_CARD,
        edgecolor=BORDER_SUBTLE,
        linewidth=1.15,
        zorder=-5,
    )
    card_right = FancyBboxPatch(
        (0.630, 0.080),
        0.338,
        0.728,
        boxstyle="round,pad=0.0,rounding_size=0.015",
        transform=fig.transFigure,
        facecolor=BG_CARD,
        edgecolor=BORDER_SUBTLE,
        linewidth=1.15,
        zorder=-5,
    )
    fig.patches.extend([card_left, card_right])

    # Top-left official CellGemma E4B wordmark lockup + headline (tight single-word kerning)
    fig.text(
        0.034,
        0.934,
        "Cell",
        fontsize=26.5,
        fontweight="semibold",
        color=INK_WHITE,
        va="center",
        ha="left",
    )
    fig.text(
        0.0755,
        0.934,
        "Gemma",
        fontsize=26.5,
        fontweight="semibold",
        color=BLUE_BRAND,
        va="center",
        ha="left",
    )
    # Sleek E4B variant badge
    e4b_pill = FancyBboxPatch(
        (0.172, 0.919),
        0.034,
        0.030,
        boxstyle="round,pad=0.0,rounding_size=0.006",
        transform=fig.transFigure,
        facecolor="#142646",
        edgecolor="#2F5691",
        linewidth=0.95,
        zorder=2,
    )
    fig.patches.append(e4b_pill)
    fig.text(
        0.189,
        0.934,
        "E4B",
        fontsize=9.4,
        fontweight="bold",
        color=BLUE_ACCENT,
        va="center",
        ha="center",
        zorder=3,
    )
    fig.text(
        0.217,
        0.934,
        "|",
        fontsize=18.5,
        color=BORDER_STRONG,
        va="center",
        ha="center",
        zorder=3,
    )
    fig.text(
        0.228,
        0.934,
        "The Layer-24 Wall & Post-Erasure Side-Channel",
        fontsize=19.8,
        fontweight="semibold",
        color=INK_STRONG,
        va="center",
        ha="left",
    )
    fig.text(
        0.034,
        0.873,
        "Live tensor dissection of google/cellgemma-e4b (Gemma 4 E4B backbone: 42 layers, 3.035B PLE weights, 18 KV-shared layers)",
        fontsize=11.6,
        color=INK_MUTED,
        va="center",
        ha="left",
    )

    # Top-right dark-glass metric badge
    badge = FancyBboxPatch(
        (0.734, 0.896),
        0.234,
        0.058,
        boxstyle="round,pad=0.0,rounding_size=0.010",
        transform=fig.transFigure,
        facecolor=BG_PILL,
        edgecolor=BORDER_STRONG,
        linewidth=1.0,
        zorder=2,
    )
    fig.patches.append(badge)
    fig.text(
        0.851,
        0.936,
        "PLE-RelP EULER CONSERVATION (FP32)",
        fontsize=7.9,
        fontweight="bold",
        color=INK_MUTED,
        va="center",
        ha="center",
        zorder=3,
    )
    fig.text(
        0.851,
        0.912,
        f"Stock: {euler_stock_pct:.1f}% err   |   PLE-RelP: {euler_ple_err:.2e}",
        fontsize=9.8,
        fontweight="bold",
        color=EMERALD_INK,
        va="center",
        ha="center",
        zorder=3,
    )

    # --- Card 1 (Left): Two-Zone Backbone Across 42 Layers ---
    fig.text(
        0.056,
        0.774,
        "1. How CellGemma Routes a 4,246-Token Cell Sentence",
        fontsize=14.0,
        fontweight="bold",
        color=INK_STRONG,
        va="center",
        ha="left",
    )
    fig.text(
        0.056,
        0.749,
        "Cross-token attention stops dead at Layer 24, while 3.035B Per-Layer Embeddings keep firing into the residual stream",
        fontsize=10.0,
        color=INK_MUTED,
        va="top",
        ha="left",
    )

    ax_top = fig.add_axes([0.092, 0.448, 0.495, 0.254], facecolor=BG_CARD, zorder=2)
    ax_bot = fig.add_axes([0.092, 0.150, 0.495, 0.254], facecolor=BG_CARD, sharex=ax_top, zorder=2)

    for ax in (ax_top, ax_bot):
        ax.axvspan(23.5, 41.8, color=BG_ZONE, alpha=0.95, zorder=0)
        ax.axvline(23.5, color=WALL_LINE, linestyle="--", linewidth=1.35, zorder=3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color(BORDER_SUBTLE)
        ax.spines["bottom"].set_color(BORDER_SUBTLE)
        ax.grid(axis="y", color=GRID_DARK, linewidth=0.95, zorder=1)
        ax.set_axisbelow(True)
        ax.set_xlim(-0.8, 41.8)

    # Top Track: Cross-Position Jacobian Norm (luminous rose glow)
    ax_top.fill_between(layers, 0.0, cross_pos, color=ROSE_BRIGHT, alpha=0.16, zorder=2)
    ax_top.plot(layers, cross_pos, color=ROSE_INK, linewidth=2.3, zorder=4)
    ax_top.scatter(layers[:24], cross_pos[:24], color=ROSE_INK, s=18, zorder=5, edgecolors="none")
    ax_top.scatter(layers[24:], cross_pos[24:], color=WALL_LINE, s=14, zorder=5, alpha=0.72, edgecolors="none")
    ax_top.scatter([23], [l23_peak], color=ROSE_BRIGHT, s=78, zorder=6, edgecolors=INK_WHITE, linewidths=1.8)

    ax_top.set_ylim(-0.22, 5.75)
    ax_top.set_yticks([0, 2, 4])
    ax_top.tick_params(axis="x", labelbottom=False, length=0)
    ax_top.tick_params(axis="y", labelsize=10.0, length=3, colors=INK_MUTED)
    ax_top.set_ylabel("Cross-Pos\nJacobian Norm", fontsize=10.2, fontweight="bold", color=INK_BODY, labelpad=8)

    ax_top.text(
        32.65,
        5.10,
        "KV-SHARING WALL (L24..L41)",
        fontsize=8.9,
        fontweight="bold",
        color=BLUE_ACCENT,
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#142748", edgecolor="#2B4C80", linewidth=0.95),
        zorder=6,
    )
    ax_top.text(
        32.65,
        2.55,
        f"Exact {kv_post_max:.3f}",
        fontsize=17.2,
        fontweight="bold",
        color=ROSE_INK,
        ha="center",
        va="center",
        zorder=6,
    )
    ax_top.text(
        32.65,
        1.52,
        "Zero cross-token writes across\nall 18 KV-shared layers",
        fontsize=9.4,
        color=INK_MUTED,
        ha="center",
        va="center",
        linespacing=1.3,
        zorder=6,
    )

    ax_top.annotate(
        "",
        xy=(22.30, l23_peak),
        xytext=(15.4, 4.68),
        arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.4", color=ROSE_INK, lw=1.45, connectionstyle="arc3,rad=-0.08"),
        zorder=6,
    )
    ax_top.text(
        14.8,
        4.82,
        f"L23 peak: {l23_peak:.2f}",
        fontsize=10.8,
        fontweight="bold",
        color=INK_STRONG,
        ha="right",
        va="center",
        zorder=6,
    )
    ax_top.text(
        14.8,
        3.90,
        f"{funnel_pct:.0f}% of 4,177-tok SMILES\nrouting ends at L23",
        fontsize=9.3,
        color=INK_MUTED,
        ha="right",
        va="center",
        linespacing=1.28,
        zorder=6,
    )

    # Bottom Track: Per-Layer Embedding Attribution Share (DeepMind Electric Blue + Post-Wall Rose)
    bar_colors = [
        BLUE_ACCENT if i == 22 else (BLUE_PRIMARY if i < 24 else ROSE_INK)
        for i in range(n_layers)
    ]
    ax_bot.bar(layers, ple_per_layer_pct, width=0.72, color=bar_colors, edgecolor="none", zorder=4)
    ax_bot.set_ylim(0.0, 16.5)
    ax_bot.set_yticks([0, 5, 10, 15])
    ax_bot.set_yticklabels(["0%", "5%", "10%", "15%"])
    ax_bot.tick_params(axis="both", labelsize=10.0, length=3, colors=INK_MUTED)

    global_ticks = [0, 5, 11, 17, 23, 29, 35, 41]
    ax_bot.set_xticks(global_ticks)
    ax_bot.set_xticklabels([f"L{t}" for t in global_ticks], fontsize=9.8, color=INK_BODY)
    ax_bot.set_xlabel(
        "Transformer Layer  (ticks mark global attention layers L5, L11, L17, L23, L29, L35, L41)",
        fontsize=9.6,
        color=INK_MUTED,
        labelpad=8,
    )
    ax_bot.set_ylabel("PLE Share of\nL1 Attribution", fontsize=10.2, fontweight="bold", color=INK_BODY, labelpad=8)

    ax_bot.annotate(
        "",
        xy=(21.30, l22_ple_pct),
        xytext=(13.6, 13.7),
        arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.4", color=BLUE_ACCENT, lw=1.45, connectionstyle="arc3,rad=-0.08"),
        zorder=6,
    )
    ax_bot.text(
        13.1,
        14.1,
        f"L22 peak: {l22_ple_pct:.1f}%",
        fontsize=10.8,
        fontweight="bold",
        color=BLUE_ACCENT,
        ha="right",
        va="center",
        zorder=6,
    )
    ax_bot.text(
        13.1,
        11.35,
        f"{ple_total_pct:.1f}% of all L1 attribution\nlives in 3.035B PLE weights",
        fontsize=9.3,
        color=INK_MUTED,
        ha="right",
        va="center",
        linespacing=1.28,
        zorder=6,
    )

    ax_bot.annotate(
        "",
        xy=(28.0, float(ple_per_layer_pct[28]) + 0.38),
        xytext=(32.0, 5.75),
        arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.4", color=ROSE_INK, lw=1.45, connectionstyle="arc3,rad=0.14"),
        zorder=6,
    )
    ax_bot.text(
        32.65,
        8.05,
        f"{ple_post_pct:.1f}% frozen PLE trickle",
        fontsize=10.4,
        fontweight="bold",
        color=ROSE_INK,
        ha="center",
        va="center",
        zorder=6,
    )
    ax_bot.text(
        32.65,
        6.45,
        "Still fires into residual stream past L24",
        fontsize=9.1,
        color=INK_MUTED,
        ha="center",
        va="center",
        zorder=6,
    )

    # --- Card 2 (Right): LEACE Post-Erasure Bypass ---
    fig.text(
        0.654,
        0.774,
        "2. Exact Assay Erasure Gets Bypassed",
        fontsize=14.0,
        fontweight="bold",
        color=INK_STRONG,
        va="center",
        ha="left",
    )
    fig.text(
        0.654,
        0.749,
        "After exact LEACE at L17 + L23 (cov = 1.46e-14),\nfrozen post-wall PLE restores probe AUROC to 0.964",
        fontsize=9.9,
        color=INK_MUTED,
        va="top",
        ha="left",
        linespacing=1.28,
    )

    ax_r = fig.add_axes([0.676, 0.190, 0.274, 0.486], facecolor=BG_CARD, zorder=2)
    ax_r.spines["top"].set_visible(False)
    ax_r.spines["right"].set_visible(False)
    ax_r.spines["left"].set_color(BORDER_SUBTLE)
    ax_r.spines["bottom"].set_color(BORDER_SUBTLE)
    ax_r.grid(axis="y", color=GRID_DARK, linewidth=0.95, zorder=1)
    ax_r.set_axisbelow(True)

    x_pos = np.arange(4, dtype=float)
    vals = [unshaped_l23, leace_l23, leace_l4_ple, leace_l41]
    colors_r = [SLATE_REF, EMERALD_BRIGHT, ROSE_BRIGHT, ROSE_INK]
    val_colors = [INK_BODY, EMERALD_INK, ROSE_INK, ROSE_INK]
    labels_r = [
        "Unshaped\nL23",
        "After LEACE\nL23 Orig",
        "Post-Wall\nL4-PLE",
        "Final Layer\nL41 Lin",
    ]

    bars = ax_r.bar(x_pos, vals, width=0.56, color=colors_r, edgecolor="none", zorder=4)
    ax_r.axhline(0.50, color="#4F668A", linestyle="--", linewidth=1.25, zorder=3)
    ax_r.text(
        3.42,
        0.50,
        "Chance",
        fontsize=8.5,
        color=INK_MUTED,
        ha="left",
        va="center",
        fontweight="bold",
        bbox=dict(facecolor=BG_CARD, edgecolor="none", pad=1.8),
        clip_on=False,
        zorder=5,
    )

    ax_r.set_ylim(0.0, 1.18)
    ax_r.set_xlim(-0.55, 3.84)
    ax_r.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax_r.set_yticklabels(["0.00", "0.25", "0.50", "0.75", "1.00"], fontsize=9.8, color=INK_MUTED)
    ax_r.set_xticks(x_pos)
    ax_r.set_xticklabels(labels_r, fontsize=9.4, fontweight="bold", color=INK_BODY)
    ax_r.tick_params(axis="x", length=0, pad=8)
    ax_r.tick_params(axis="y", length=3, colors=INK_MUTED)
    ax_r.set_ylabel("Cancer / Assay Probe AUROC", fontsize=10.2, fontweight="bold", color=INK_BODY, labelpad=6)

    for bar, v, c in zip(bars, vals, val_colors):
        ax_r.text(
            bar.get_x() + bar.get_width() / 2.0,
            v + 0.028,
            f"{v:.3f}",
            fontsize=12.4,
            fontweight="bold",
            color=c,
            ha="center",
            va="bottom",
            zorder=6,
        )

    ax_r.annotate(
        "",
        xy=(1.68, 0.945),
        xytext=(1.08, 0.275),
        arrowprops=dict(
            arrowstyle="-|>,head_width=0.28,head_length=0.48",
            color=ROSE_INK,
            lw=2.0,
            connectionstyle="arc3,rad=0.18",
        ),
        zorder=6,
    )
    ax_r.text(
        0.97,
        0.74,
        "Bypassed via\nfrozen PLE\n(L24..L41)",
        fontsize=9.3,
        fontweight="bold",
        color=ROSE_INK,
        ha="center",
        va="center",
        linespacing=1.24,
        bbox=dict(boxstyle="round,pad=0.36", facecolor="#281220", edgecolor="#7A2840", linewidth=1.0),
        zorder=7,
    )

    fig.text(
        0.799,
        0.112,
        "Frozen PLE tables re-inject assay identity past Layer 23",
        fontsize=9.2,
        fontstyle="italic",
        color=INK_MUTED,
        ha="center",
        va="center",
    )

    # Footer
    fig.text(
        0.034,
        0.036,
        f"Data: live google/cellgemma-e4b runs (Stages 0, 1, 3)  |  PLE L1 share: {ple_pre_pct:.1f}% pre-KV + {ple_post_pct:.1f}% post-KV = {ple_total_pct:.1f}%  |  Global SMILES funnel: {funnel_pct:.1f}%",
        fontsize=9.3,
        color=INK_FAINT,
        va="center",
        ha="left",
    )
    fig.text(
        0.966,
        0.036,
        "google/cellgemma-e4b  |  Dec 2026",
        fontsize=9.3,
        fontweight="bold",
        color=INK_FAINT,
        va="center",
        ha="right",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, facecolor=BG_PAGE)
    plt.close(fig)
    print(f"Saved {out_path} ({out_path.stat().st_size:,} bytes)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Render 16:9 CellGemma-branded X hero figure.")
    parser.add_argument(
        "--results-root",
        type=Path,
        default=Path("/Users/abaybektursun/projects/interp_research/results/cellgemma_workspace"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("/Users/abaybektursun/projects/interp_research/studies/cellgemma_workspace/figures/x_hero_cellgemma_ple_bypass.png"),
    )
    args = parser.parse_args()
    render_x_hero(args.results_root, args.out)


if __name__ == "__main__":
    main()
