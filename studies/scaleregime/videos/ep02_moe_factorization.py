#!/usr/bin/env python3
"""SCALEREGIME Episode 2: Scale vs. Routing — Inside the MoE Factorization.

Renders 1080p@30fps beat-synced video `ep02_moe_factorization.mp4` and
6-frame QA contact sheet `contact_ep02.png` using `engine.py`.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np

from engine import (
    AMBER,
    BG,
    BG_CARD,
    BG_PANEL,
    BORDER,
    CYAN,
    DIM,
    GRID,
    MINT,
    MUTED,
    ROSE,
    TEXT,
    VIOLET,
    WHITE,
    Scene,
    clamp01,
    draw_card,
    draw_glow_arrow,
    draw_glow_line,
    lerp,
    render_episode,
    subprogress,
)


# ---------------------------------------------------------------------------
# Shared Stage Chrome & Drawing Helpers
# ---------------------------------------------------------------------------

STAGE_RECT = (0.0, 0.13, 1.0, 0.76)  # Strict safe vertical area [0.13, 0.89]


def make_stage(fig: plt.Figure) -> plt.Axes:
    """Create clipped safe-zone stage axes [0, 1] x [0, 1] inside figure y in [0.13, 0.89]."""
    ax = fig.add_axes(list(STAGE_RECT), facecolor="none")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Subtle 3Blue1Brown structural coordinate grid
    for gx in np.linspace(0.05, 0.95, 19):
        ax.plot([gx, gx], [0.02, 0.98], color=GRID, lw=0.6, alpha=0.22, zorder=0)
    for gy in np.linspace(0.05, 0.95, 11):
        ax.plot([0.03, 0.97], [gy, gy], color=GRID, lw=0.6, alpha=0.22, zorder=0)
    return ax


def draw_header(ax: plt.Axes, title: str, subtitle: str, u: float) -> None:
    alpha = subprogress(u, 0.0, 0.15)
    ax.text(
        0.50, 0.950, title,
        color=TEXT, fontsize=17.0, fontweight="bold",
        ha="center", va="center", alpha=alpha, zorder=10,
    )
    ax.text(
        0.50, 0.896, subtitle,
        color=MUTED, fontsize=11.5,
        ha="center", va="center", alpha=alpha, zorder=10,
    )


def draw_pill(
    ax: plt.Axes,
    xc: float,
    yc: float,
    w: float,
    h: float,
    text: str,
    fg: str,
    fc: str,
    ec: str,
    fontsize: float = 10.5,
    bold: bool = True,
    alpha: float = 1.0,
    zorder: int = 8,
) -> None:
    if alpha <= 0.01:
        return
    draw_card(
        ax, xc - w / 2.0, yc - h / 2.0, w, h,
        fc=fc, ec=ec, lw=1.1, alpha=0.95 * alpha, radius=0.010, zorder=zorder - 1,
    )
    ax.text(
        xc, yc, text,
        color=fg, fontsize=fontsize, fontweight=("bold" if bold else "normal"),
        ha="center", va="center", alpha=alpha, zorder=zorder,
    )


def style_chart_axes(ax: plt.Axes) -> None:
    ax.set_facecolor(BG_PANEL)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(BORDER)
    ax.spines["bottom"].set_color(BORDER)
    ax.tick_params(colors=MUTED, labelsize=10.5, length=3.5)
    ax.grid(axis="y", color=GRID, linestyle="--", linewidth=0.8, alpha=0.55, zorder=0)


# ---------------------------------------------------------------------------
# Scene 1 — The MoE Sparsity Mystery
# ---------------------------------------------------------------------------

def render_scene1(fig: plt.Figure, u: float, _gu: float) -> None:
    stage = make_stage(fig)
    draw_header(
        stage,
        "The MoE Sparsity Mystery: 90% Native Neuron Pruning",
        "Active-width-matched (6,144 dims) & total-parameter-matched (~30B) Qwen3 controls",
        u,
    )

    cards = [
        {
            "x0": 0.035,
            "badge": "ACTIVE-MATCHED DENSE",
            "name": "Qwen3-1.7B",
            "dims1": "d = 2,048   ·   6,144 active",
            "dims2": "6,144 total neurons  (dense MLP)",
            "accent": CYAN,
            "loss_val": 33.4,
            "loss_str": "+33.4%",
            "loss_color": ROSE,
            "is_moe": False,
            "rows": 6,
            "cols": 16,
            "t_in": 0.00,
        },
        {
            "x0": 0.3575,
            "badge": "16× SPARSE MoE  (TOP-8 / 128)",
            "name": "Qwen3-30B-A3B",
            "dims1": "d = 2,048   ·   6,144 active",
            "dims2": "98,304 total neurons  (16× pool)",
            "accent": AMBER,
            "loss_val": 8.3,
            "loss_str": "+8.3%",
            "loss_color": MINT,
            "is_moe": True,
            "rows": 8,
            "cols": 16,
            "t_in": 0.05,
        },
        {
            "x0": 0.680,
            "badge": "TOTAL-MATCHED DENSE",
            "name": "Qwen3-32B",
            "dims1": "d = 5,120   ·   25,600 active",
            "dims2": "25,600 total neurons  (wide dense)",
            "accent": CYAN,
            "loss_val": 29.1,
            "loss_str": "+29.1%",
            "loss_color": ROSE,
            "is_moe": False,
            "rows": 8,
            "cols": 24,
            "t_in": 0.10,
        },
    ]

    rng = np.random.default_rng(42)
    prune_p = subprogress(u, 0.14, 0.50)
    bar_p = subprogress(u, 0.18, 0.58)

    card_w = 0.285
    card_y = 0.195
    card_h = 0.635

    for idx, c in enumerate(cards):
        ca = subprogress(u, c["t_in"], c["t_in"] + 0.18)
        if ca <= 0.01:
            continue
        x0 = c["x0"]
        xc = x0 + card_w / 2.0
        ec = c["accent"] if idx == 1 else BORDER
        lw = 1.9 if idx == 1 else 1.2
        draw_card(stage, x0, card_y, card_w, card_h, fc=BG_CARD, ec=ec, lw=lw, alpha=0.95 * ca, zorder=2)

        # Badge & model title
        draw_pill(
            stage, xc, card_y + card_h - 0.050, card_w - 0.045, 0.046,
            c["badge"], c["accent"], "#0E1728", c["accent"],
            fontsize=9.2, alpha=ca, zorder=5,
        )
        stage.text(
            xc, card_y + card_h - 0.105, c["name"],
            color=TEXT, fontsize=16.5, fontweight="bold", ha="center", va="center", alpha=ca, zorder=6,
        )
        stage.text(
            xc, card_y + card_h - 0.155, c["dims1"],
            color=c["accent"], fontsize=10.8, fontweight="bold", ha="center", va="center", alpha=ca, zorder=6,
        )
        stage.text(
            xc, card_y + card_h - 0.192, c["dims2"],
            color=MUTED, fontsize=9.8, ha="center", va="center", alpha=ca, zorder=6,
        )

        # Mini architecture cell grid (y in [0.425, 0.595])
        gx0 = x0 + 0.025
        gw = card_w - 0.050
        gy0 = card_y + 0.235
        gh = 0.155
        draw_card(stage, gx0, gy0, gw, gh, fc=BG_PANEL, ec="#1F2D44", lw=0.9, alpha=0.95 * ca, radius=0.008, zorder=3)

        rows, cols = c["rows"], c["cols"]
        pad_x, pad_y = 0.009, 0.010
        cell_w = (gw - 2 * pad_x) / cols
        cell_h = (gh - 2 * pad_y) / rows
        scores = rng.uniform(0.0, 1.0, size=(rows, cols))

        if c["is_moe"]:
            # Pick 8 active experts out of 128 cells
            active_cells = {(1, 3), (2, 10), (3, 5), (4, 13), (5, 2), (5, 8), (6, 11), (2, 1)}
            for r in range(rows):
                for col in range(cols):
                    rx = gx0 + pad_x + col * cell_w + cell_w * 0.12
                    ry = gy0 + pad_y + r * cell_h + cell_h * 0.12
                    rw = cell_w * 0.76
                    rh = cell_h * 0.76
                    if (r, col) in active_cells:
                        # Highlight active expert, then prune inside it visually
                        col_fill = AMBER if prune_p < 0.5 else (MINT if (r + col) % 2 == 0 else AMBER)
                        a_cell = ca * lerp(0.95, 0.70, prune_p)
                        stage.add_patch(Rectangle((rx, ry), rw, rh, facecolor=col_fill, edgecolor=WHITE, lw=0.45, alpha=a_cell, zorder=4))
                    else:
                        stage.add_patch(Rectangle((rx, ry), rw, rh, facecolor="#1A263D", edgecolor="none", alpha=0.65 * ca, zorder=4))
        else:
            for r in range(rows):
                for col in range(cols):
                    rx = gx0 + pad_x + col * cell_w + cell_w * 0.12
                    ry = gy0 + pad_y + r * cell_h + cell_h * 0.12
                    rw = cell_w * 0.76
                    rh = cell_h * 0.76
                    kept = scores[r, col] >= 0.90
                    col_fill = CYAN if kept else lerp(0.75, 0.10, prune_p)
                    if kept:
                        stage.add_patch(Rectangle((rx, ry), rw, rh, facecolor=CYAN, edgecolor="none", alpha=0.95 * ca, zorder=4))
                    else:
                        stage.add_patch(Rectangle((rx, ry), rw, rh, facecolor=CYAN, edgecolor="none", alpha=ca * col_fill * 0.65, zorder=4))

        # Loss readout & vertical meter (y in [0.215, 0.395])
        meter_x = x0 + 0.036
        meter_w = 0.068
        meter_y = card_y + 0.035
        meter_h = 0.165
        draw_card(stage, meter_x, meter_y, meter_w, meter_h, fc="#0B111C", ec="#24344D", lw=1.0, alpha=ca, radius=0.006, zorder=3)
        fill_frac = (c["loss_val"] / 40.0) * bar_p
        if fill_frac > 0.005:
            draw_card(
                stage, meter_x + 0.004, meter_y + 0.004,
                meter_w - 0.008, max(0.012, (meter_h - 0.008) * fill_frac),
                fc=c["loss_color"], ec="none", lw=0.0, alpha=0.92 * ca, radius=0.004, zorder=4,
            )

        shown_val = c["loss_val"] * bar_p
        stage.text(
            x0 + 0.195, meter_y + 0.105, f"+{shown_val:.1f}%",
            color=c["loss_color"], fontsize=23.5, fontweight="bold",
            ha="center", va="center", alpha=ca, zorder=6,
        )
        stage.text(
            x0 + 0.195, meter_y + 0.045, "NLL loss @ 90%",
            color=MUTED, fontsize=10.2, ha="center", va="center", alpha=ca, zorder=6,
        )

    # Bottom takeaway strip + arrows from dense controls to MoE
    bot_a = subprogress(u, 0.60, 0.88)
    if bot_a > 0.01:
        draw_card(
            stage, 0.08, 0.030, 0.84, 0.105,
            fc="#111A2B", ec=AMBER, lw=1.5, alpha=0.96 * bot_a, radius=0.012, zorder=5,
        )
        stage.text(
            0.50, 0.095,
            "Qwen3-30B-A3B loses 72–75% less NLL than matched dense MLPs",
            color=TEXT, fontsize=14.2, fontweight="bold", ha="center", va="center", alpha=bot_a, zorder=6,
        )
        stage.text(
            0.50, 0.053,
            "-75% vs. active-matched 1.7B (+33.4%)     ·     -72% vs. total-matched 32B (+29.1%)     ·     Why?",
            color=AMBER, fontsize=11.0, fontweight="bold", ha="center", va="center", alpha=bot_a, zorder=6,
        )
        draw_glow_arrow(stage, 0.1775, 0.192, 0.30, 0.138, ROSE, lw=2.2, alpha=bot_a * 0.85, zorder=7)
        draw_glow_arrow(stage, 0.8225, 0.192, 0.70, 0.138, ROSE, lw=2.2, alpha=bot_a * 0.85, zorder=7)


# ---------------------------------------------------------------------------
# Scene 2 — Two Competing Mechanisms
# ---------------------------------------------------------------------------

def render_scene2(fig: plt.Figure, u: float, _gu: float) -> None:
    stage = make_stage(fig)
    draw_header(
        stage,
        "Inside an MoE Layer (K = 8 Active Experts): Two Competing Hypotheses",
        "Does routing purify individual neurons — or concentrate gate energy across experts?",
        u,
    )

    hyp_a_alpha = subprogress(u, 0.00, 0.16)
    hyp_b_alpha = subprogress(u, 0.24, 0.44)
    pred_alpha = subprogress(u, 0.54, 0.80)

    # Panel A (Left): Within-Expert Cleanliness
    if hyp_a_alpha > 0.01:
        x0, y0, w, h = 0.035, 0.045, 0.430, 0.790
        xc = x0 + w / 2.0
        draw_card(stage, x0, y0, w, h, fc=BG_CARD, ec=CYAN, lw=1.6, alpha=0.95 * hyp_a_alpha, zorder=2)
        draw_pill(stage, xc, 0.785, 0.19, 0.044, "HYPOTHESIS A", CYAN, "#0B1626", CYAN, fontsize=10.0, alpha=hyp_a_alpha)
        stage.text(xc, 0.728, "Within-Expert Cleanliness", color=TEXT, fontsize=15.5, fontweight="bold", ha="center", va="center", alpha=hyp_a_alpha, zorder=5)
        stage.text(xc, 0.678, "Routing makes each expert's internal neurons sharper & cleaner", color=MUTED, fontsize=10.5, ha="center", va="center", alpha=hyp_a_alpha, zorder=5)

        # Column headers
        stage.text(x0 + 0.072, 0.618, r"Gate $g_k$", color=CYAN, fontsize=10.2, fontweight="bold", ha="center", va="center", alpha=hyp_a_alpha, zorder=5)
        stage.text(x0 + 0.275, 0.618, "Neurons inside expert (sparse spikes)", color=MINT, fontsize=9.8, fontweight="bold", ha="center", va="center", alpha=hyp_a_alpha, zorder=5)

        gate_vals_a = [0.64, 0.58, 0.62, 0.55, 0.60, 0.54, 0.59, 0.56]
        spike_cols = [3, 11, 7, 14, 2, 9, 5, 12]
        bars_p = subprogress(u, 0.05, 0.38)

        for k in range(8):
            ry = 0.560 - k * 0.048
            stage.text(x0 + 0.024, ry + 0.016, f"e{k+1}", color=MUTED, fontsize=9.2, ha="center", va="center", alpha=hyp_a_alpha, zorder=5)
            # Gate weight bar
            draw_card(stage, x0 + 0.042, ry + 0.004, 0.068, 0.026, fc="#0B111C", ec="#21314A", lw=0.8, alpha=hyp_a_alpha, radius=0.004, zorder=3)
            draw_card(stage, x0 + 0.044, ry + 0.006, 0.064 * gate_vals_a[k] * bars_p, 0.022, fc=CYAN, ec="none", alpha=0.88 * hyp_a_alpha, radius=0.003, zorder=4)

            # Expert internal neuron box: 16 slots, 1-2 bright spikes, others near zero
            bx0 = x0 + 0.130
            bw = 0.275
            draw_card(stage, bx0, ry, bw, 0.034, fc=BG_PANEL, ec="#243550", lw=0.9, alpha=hyp_a_alpha, radius=0.004, zorder=3)
            slot_w = (bw - 0.010) / 16.0
            for s_i in range(16):
                is_spike = (s_i == spike_cols[k]) or (s_i == (spike_cols[k] + 6) % 16 and k % 2 == 0)
                val_h = (0.026 if is_spike else 0.005) * bars_p
                col_s = MINT if is_spike else DIM
                a_s = (0.95 if is_spike else 0.35) * hyp_a_alpha
                stage.add_patch(Rectangle(
                    (bx0 + 0.005 + s_i * slot_w + 0.001, ry + 0.004),
                    slot_w - 0.002, val_h,
                    facecolor=col_s, edgecolor="none", alpha=a_s, zorder=4,
                ))

        # Prediction box
        draw_pill(
            stage, xc, 0.125, w - 0.06, 0.092,
            "Predicts:  High BPR_within\n(each expert beats a dense MLP)",
            MINT, "#0B1D1B", MINT, fontsize=11.0, alpha=0.35 + 0.65 * pred_alpha,
        )

    # Center VS badge
    vs_a = subprogress(u, 0.26, 0.45)
    if vs_a > 0.01:
        draw_pill(stage, 0.500, 0.455, 0.048, 0.062, "VS", TEXT, "#162238", AMBER, fontsize=12.5, alpha=vs_a, zorder=12)

    # Panel B (Right): Inter-Expert Router Skew
    if hyp_b_alpha > 0.01:
        x0, y0, w, h = 0.535, 0.045, 0.430, 0.790
        xc = x0 + w / 2.0
        draw_card(stage, x0, y0, w, h, fc=BG_CARD, ec=AMBER, lw=1.6, alpha=0.95 * hyp_b_alpha, zorder=2)
        draw_pill(stage, xc, 0.785, 0.19, 0.044, "HYPOTHESIS B", AMBER, "#1E160B", AMBER, fontsize=10.0, alpha=hyp_b_alpha)
        stage.text(xc, 0.728, "Inter-Expert Router Skew", color=TEXT, fontsize=15.5, fontweight="bold", ha="center", va="center", alpha=hyp_b_alpha, zorder=5)
        stage.text(xc, 0.678, "Router gates skew energy onto few experts; internals stay dense", color=MUTED, fontsize=10.5, ha="center", va="center", alpha=hyp_b_alpha, zorder=5)

        stage.text(x0 + 0.072, 0.618, r"Gate $g_k$", color=AMBER, fontsize=10.2, fontweight="bold", ha="center", va="center", alpha=hyp_b_alpha, zorder=5)
        stage.text(x0 + 0.275, 0.618, "Neurons inside expert (dense & superposed)", color=AMBER, fontsize=9.8, fontweight="bold", ha="center", va="center", alpha=hyp_b_alpha, zorder=5)

        gate_vals_b = [0.96, 0.68, 0.44, 0.28, 0.18, 0.12, 0.08, 0.05]
        rng = np.random.default_rng(7)
        bars_pb = subprogress(u, 0.28, 0.62)

        for k in range(8):
            ry = 0.560 - k * 0.048
            g = gate_vals_b[k]
            stage.text(x0 + 0.024, ry + 0.016, f"e{k+1}", color=(AMBER if k < 2 else MUTED), fontsize=9.2, fontweight=("bold" if k < 2 else "normal"), ha="center", va="center", alpha=hyp_b_alpha, zorder=5)
            draw_card(stage, x0 + 0.042, ry + 0.004, 0.068, 0.026, fc="#0B111C", ec="#3A2D1A", lw=0.8, alpha=hyp_b_alpha, radius=0.004, zorder=3)
            draw_card(stage, x0 + 0.044, ry + 0.006, 0.064 * g * bars_pb, 0.022, fc=AMBER, ec="none", alpha=(0.95 if k < 3 else 0.60) * hyp_b_alpha, radius=0.003, zorder=4)

            # Expert internal box: dense noisy activations scaled by gate g
            bx0 = x0 + 0.130
            bw = 0.275
            ec_box = AMBER if k < 2 else "#243550"
            draw_card(stage, bx0, ry, bw, 0.034, fc=BG_PANEL, ec=ec_box, lw=(1.2 if k < 2 else 0.8), alpha=hyp_b_alpha, radius=0.004, zorder=3)
            slot_w = (bw - 0.010) / 16.0
            noise = rng.uniform(0.45, 0.95, size=16)
            for s_i in range(16):
                val_h = 0.025 * (0.28 + 0.72 * g) * noise[s_i] * bars_pb
                col_s = AMBER if k < 2 else (CYAN if k < 5 else DIM)
                a_s = (0.85 if k < 2 else (0.55 if k < 5 else 0.35)) * hyp_b_alpha
                stage.add_patch(Rectangle(
                    (bx0 + 0.005 + s_i * slot_w + 0.001, ry + 0.004),
                    slot_w - 0.002, val_h,
                    facecolor=col_s, edgecolor="none", alpha=a_s, zorder=4,
                ))

        draw_pill(
            stage, xc, 0.125, w - 0.06, 0.092,
            "Predicts:  High BPR_inter  &  Flat BPR_within\n(gain comes from coarse routing skew)",
            AMBER, "#22180D", AMBER, fontsize=11.0, alpha=0.35 + 0.65 * pred_alpha,
        )


# ---------------------------------------------------------------------------
# Scene 3 — Exact Algebraic Factorization (Q_within vs Q_across)
# ---------------------------------------------------------------------------

def _draw_expert_blocks_spectrum(
    ax: plt.Axes,
    x0: float,
    y0: float,
    w: float,
    h: float,
    block_energies: list[float],
    internal_mode: str,
    accent: str,
    alpha: float,
    rng: np.random.Generator,
) -> None:
    """Draw K=8 contiguous expert blocks showing outer block skew & internal neuron profile."""
    draw_card(ax, x0, y0, w, h, fc=BG_PANEL, ec="#243550", lw=1.0, alpha=alpha, radius=0.008, zorder=3)
    k_blocks = 8
    pad_x = 0.008
    usable_w = w - 2 * pad_x
    gap = 0.0035
    bw = (usable_w - (k_blocks - 1) * gap) / k_blocks

    for k in range(k_blocks):
        bx = x0 + pad_x + k * (bw + gap)
        e_scale = block_energies[k]
        bh = (h - 0.022) * e_scale

        # Outer block envelope (shows inter-expert energy skew)
        env_ec = accent if (internal_mode != "across" and k < 3) else BORDER
        ax.add_patch(Rectangle(
            (bx, y0 + 0.010), bw, bh,
            facecolor="#101A2C", edgecolor=env_ec, lw=1.1, alpha=0.95 * alpha, zorder=4,
        ))

        # 5 internal bars per expert block
        n_bars = 5
        bar_w = (bw - 0.003) / n_bars
        for j in range(n_bars):
            if internal_mode == "native":
                frac = 0.92 if j == (k * 2 + 1) % n_bars else rng.uniform(0.18, 0.45)
                col = CYAN if frac > 0.7 else "#527196"
            elif internal_mode == "within":
                frac = rng.uniform(0.58, 0.85)
                col = CYAN if k < 3 else "#5E7B9C"
            else:  # across
                frac = rng.uniform(0.62, 0.86)
                col = ROSE
            bar_h = max(0.005, (bh - 0.004) * frac)
            ax.add_patch(Rectangle(
                (bx + 0.0015 + j * bar_w, y0 + 0.011),
                bar_w * 0.82, bar_h,
                facecolor=col, edgecolor="none", alpha=0.88 * alpha, zorder=5,
            ))


def render_scene3(fig: plt.Figure, u: float, _gu: float) -> None:
    stage = make_stage(fig)
    draw_header(
        stage,
        "Exact Algebraic Factorization via Orthogonal Rotations",
        r"Active state $\tilde{h} = [g_1 h^{(1)}, \dots, g_8 h^{(8)}] \in \mathbb{R}^{K \cdot d_{\mathrm{exp}}}$ across $K = 8$ active expert blocks",
        u,
    )

    s1_a = subprogress(u, 0.00, 0.14)
    s2_a = subprogress(u, 0.16, 0.38)
    s3_a = subprogress(u, 0.40, 0.64)
    eq_a = subprogress(u, 0.56, 0.84)

    skewed = [0.98, 0.72, 0.52, 0.36, 0.25, 0.18, 0.14, 0.11]
    uniform = [0.41] * 8
    rng = np.random.default_rng(19)

    panels = [
        {
            "x0": 0.035, "alpha": s1_a, "title": "1. Native Active Blocks",
            "mat_label": r"$I$  (Unrotated)", "mode": "native",
            "energies": skewed, "accent": CYAN,
            "pill": "Skewed blocks + native neurons", "pill_col": CYAN, "pill_bg": "#0B1626",
        },
        {
            "x0": 0.365, "alpha": s2_a, "title": r"2. Block-Diagonal $Q_{\mathrm{within}}$",
            "mat_label": r"$\mathrm{diag}(Q_1, \dots, Q_8)$", "mode": "within",
            "energies": skewed, "accent": MINT,
            "pill": "Preserves expert norms!", "pill_col": MINT, "pill_bg": "#0B1E1B",
        },
        {
            "x0": 0.695, "alpha": s3_a, "title": r"3. Global Mixing $Q_{\mathrm{across}}$",
            "mat_label": r"$Q_{\mathrm{across}} \in O(K \cdot d_{\mathrm{exp}})$", "mode": "across",
            "energies": uniform, "accent": ROSE,
            "pill": "Smears energy across experts!", "pill_col": ROSE, "pill_bg": "#240F17",
        },
    ]

    pw = 0.270
    py = 0.355
    ph = 0.485

    for p in panels:
        a = p["alpha"]
        if a <= 0.01:
            continue
        x0 = p["x0"]
        xc = x0 + pw / 2.0
        draw_card(stage, x0, py, pw, ph, fc=BG_CARD, ec=p["accent"], lw=1.4, alpha=0.95 * a, zorder=2)
        stage.text(xc, py + ph - 0.035, p["title"], color=TEXT, fontsize=13.0, fontweight="bold", ha="center", va="center", alpha=a, zorder=6)

        # 8x8 block matrix visualization
        mx0 = xc - 0.068
        my0 = py + ph - 0.235
        msize = 0.136
        draw_card(stage, mx0, my0, msize, msize, fc="#090F1A", ec="#22324B", lw=0.9, alpha=a, radius=0.004, zorder=3)
        cell = (msize - 0.008) / 8.0
        for r in range(8):
            for c_i in range(8):
                cx = mx0 + 0.004 + c_i * cell + 0.001
                cy = my0 + msize - 0.004 - (r + 1) * cell + 0.001
                cs = cell - 0.002
                if p["mode"] == "native":
                    if r == c_i:
                        # Crisp diagonal line for Identity I
                        stage.plot([cx + cs * 0.12, cx + cs * 0.88], [cy + cs * 0.88, cy + cs * 0.12],
                                   color=CYAN, lw=2.0, alpha=0.95 * a, zorder=4)
                elif p["mode"] == "within":
                    if r == c_i:
                        # Distinct 3x3 textured orthogonal block inside each diagonal cell
                        stage.add_patch(Rectangle((cx, cy), cs, cs, facecolor="#0B2239", edgecolor=MINT, lw=0.75, alpha=0.95 * a, zorder=4))
                        sub_s = cs / 3.0
                        for sr in range(3):
                            for sc_i in range(3):
                                v = rng.uniform(0.35, 0.95)
                                sub_col = CYAN if (sr + sc_i + r) % 2 == 0 else MINT
                                stage.add_patch(Rectangle(
                                    (cx + sc_i * sub_s + 0.0005, cy + sr * sub_s + 0.0005),
                                    sub_s - 0.001, sub_s - 0.001,
                                    facecolor=sub_col, edgecolor="none", alpha=v * a, zorder=5,
                                ))
                    else:
                        stage.add_patch(Rectangle((cx, cy), cs, cs, facecolor="#0E1625", alpha=0.55 * a, zorder=4))
                else:
                    val = rng.uniform(0.35, 0.90)
                    col_m = AMBER if (r + c_i) % 2 == 0 else ROSE
                    stage.add_patch(Rectangle((cx, cy), cs, cs, facecolor=col_m, alpha=val * 0.85 * a, zorder=4))

        stage.text(xc, my0 - 0.025, p["mat_label"], color=p["accent"], fontsize=10.5, fontweight="bold", ha="center", va="center", alpha=a, zorder=6)

        # 8-block vector profile below matrix
        _draw_expert_blocks_spectrum(
            stage, x0 + 0.018, py + 0.065, pw - 0.036, 0.128,
            p["energies"], p["mode"], p["accent"], a, rng,
        )
        draw_pill(
            stage, xc, py + 0.032, pw - 0.036, 0.042,
            p["pill"], p["pill_col"], p["pill_bg"], p["pill_col"],
            fontsize=9.8, alpha=a, zorder=7,
        )

    # Arrows between stages
    if s2_a > 0.05:
        draw_glow_arrow(stage, 0.312, 0.60, 0.358, 0.60, MINT, lw=2.5, alpha=s2_a, zorder=8)
    if s3_a > 0.05:
        draw_glow_arrow(stage, 0.642, 0.60, 0.688, 0.60, ROSE, lw=2.5, alpha=s3_a, zorder=8)

    # Bottom exact factorization card
    if eq_a > 0.01:
        draw_card(stage, 0.055, 0.032, 0.890, 0.285, fc="#0D1627", ec=AMBER, lw=1.7, alpha=0.97 * eq_a, radius=0.014, zorder=4)
        stage.text(
            0.50, 0.275,
            "EXACT ALGEBRAIC FACTORIZATION",
            color=AMBER, fontsize=10.8, fontweight="bold", ha="center", va="center", alpha=eq_a, zorder=6,
        )
        stage.text(
            0.50, 0.188,
            r"$\mathrm{BPR}_{\mathrm{across}} \;=\; \mathrm{BPR}_{\mathrm{within}} \;\times\; \mathrm{BPR}_{\mathrm{inter}}, \qquad\quad \mathrm{BPR}_{\mathrm{inter}} \;=\; \frac{\Delta\mathrm{NLL}_{\mathrm{across}}}{\Delta\mathrm{NLL}_{\mathrm{within}}}$",
            color=TEXT, fontsize=18.5, ha="center", va="center", alpha=eq_a, zorder=6,
        )
        stage.text(
            0.50, 0.078,
            r"$\mathrm{BPR}_{\mathrm{within}} = \frac{\Delta\mathrm{NLL}_{\mathrm{within}}}{\Delta\mathrm{NLL}_{\mathrm{nat}}}$  (within-expert neurons)        ·        $\mathrm{BPR}_{\mathrm{inter}}$  (inter-expert router skew)",
            color=MUTED, fontsize=11.5, ha="center", va="center", alpha=eq_a, zorder=6,
        )


# ---------------------------------------------------------------------------
# Scene 4 — The Empirical Surprise
# ---------------------------------------------------------------------------

def render_scene4(fig: plt.Figure, u: float, _gu: float) -> None:
    stage = make_stage(fig)
    draw_header(
        stage,
        "The Empirical Surprise: MoE Experts Are Dense Inside & Skewed Across",
        "Measured at 90% pruning across the E / K routing ratio ladder (1× dense to 32× sparse MoE)",
        u,
    )

    # Left Card framing the grouped bar chart
    draw_card(stage, 0.035, 0.045, 0.605, 0.795, fc=BG_CARD, ec=BORDER, lw=1.3, alpha=0.95, zorder=2)

    # Right Side Insight Cards (drawn on stage before sub-axes)
    c1_a = subprogress(u, 0.08, 0.36)
    if c1_a > 0.01:
        draw_card(stage, 0.662, 0.458, 0.303, 0.382, fc=BG_CARD, ec=CYAN, lw=1.6, alpha=0.95 * c1_a, zorder=2)
        draw_pill(stage, 0.8135, 0.800, 0.245, 0.042, "WITHIN-EXPERT PRIVILEGE", CYAN, "#0B1626", CYAN, fontsize=9.6, alpha=c1_a)
        stage.text(0.8135, 0.732, "2–4× LOWER on MoEs", color=CYAN, fontsize=16.5, fontweight="bold", ha="center", va="center", alpha=c1_a, zorder=5)
        rows_txt = [
            ("OLMoE (8×):", "3.06"),
            ("Qwen3-30B-A3B (16×):", "3.22"),
            ("Qwen3.6-35B (32×):", "2.71"),
            ("vs. Dense 1.7B:", "6.61"),
            ("vs. Dense 14B:", "10.74"),
        ]
        for i, (lbl, val) in enumerate(rows_txt):
            yy = 0.668 - i * 0.038
            col_l = TEXT if i >= 3 else MUTED
            col_v = ROSE if i >= 3 else CYAN
            stage.text(0.685, yy, lbl, color=col_l, fontsize=10.2, ha="left", va="center", alpha=c1_a, zorder=5)
            stage.text(0.942, yy, val, color=col_v, fontsize=10.8, fontweight="bold", ha="right", va="center", alpha=c1_a, zorder=5)
        draw_pill(stage, 0.8135, 0.490, 0.255, 0.040, "Experts stay internally dense", MUTED, "#0E1728", BORDER, fontsize=9.8, bold=False, alpha=c1_a)

    c2_a = subprogress(u, 0.38, 0.68)
    if c2_a > 0.01:
        draw_card(stage, 0.662, 0.045, 0.303, 0.382, fc=BG_CARD, ec=AMBER, lw=1.6, alpha=0.95 * c2_a, zorder=2)
        draw_pill(stage, 0.8135, 0.387, 0.245, 0.042, "INTER-EXPERT ROUTER SKEW", AMBER, "#1F160A", AMBER, fontsize=9.6, alpha=c2_a)
        stage.text(0.8135, 0.318, r"Climbs in Lockstep with $E/K$", color=AMBER, fontsize=15.0, fontweight="bold", ha="center", va="center", alpha=c2_a, zorder=5)
        stage.text(0.8135, 0.236, r"$1.00\times \to 1.65\times \to 2.28\times \to 4.09\times$", color=TEXT, fontsize=12.6, fontweight="bold", ha="center", va="center", alpha=c2_a, zorder=5)
        stage.text(0.8135, 0.184, "1× (1.7B)     8× (OLMoE)     16× (30B)     32× (35B)", color=MUTED, fontsize=9.0, ha="center", va="center", alpha=c2_a, zorder=5)
        draw_pill(stage, 0.8135, 0.095, 0.255, 0.048, "Routing creates the BPR boost", AMBER, "#22180D", AMBER, fontsize=10.0, alpha=c2_a)

    # Grouped bar chart axes inside left card (fig coords safely inside [0.13, 0.89])
    ax = fig.add_axes([0.088, 0.220, 0.530, 0.475])
    style_chart_axes(ax)

    labels = [
        "Qwen3-1.7B\n(Dense 1×)",
        "OLMoE\n(MoE 8×)",
        "Qwen3-30B-A3B\n(MoE 16×)",
        "Qwen3.6-35B\n(MoE 32×)",
    ]
    within_vals = np.array([6.61, 3.06, 3.22, 2.71])
    inter_vals = np.array([1.00, 1.65, 2.28, 4.09])
    across_vals = np.array([6.61, 5.05, 7.35, 11.07])

    pw = subprogress(u, 0.00, 0.32)
    pi = subprogress(u, 0.28, 0.62)
    pa = subprogress(u, 0.50, 0.80)

    x = np.arange(4, dtype=float)
    bw = 0.25

    ax.axhline(1.0, color=MUTED, ls="--", lw=1.2, alpha=0.75, label="Null (1.0)", zorder=1)

    b_w = ax.bar(x - bw, within_vals * pw, width=bw * 0.90, color=CYAN, alpha=0.92, label=r"$\mathrm{BPR}_{\mathrm{within}}$", zorder=3)
    b_i = ax.bar(x, inter_vals * pi, width=bw * 0.90, color=AMBER, alpha=0.95, label=r"$\mathrm{BPR}_{\mathrm{inter}}$", zorder=3)
    b_a = ax.bar(x + bw, across_vals * pa, width=bw * 0.90, color=VIOLET, alpha=0.88, label=r"$\mathrm{BPR}_{\mathrm{across}}$", zorder=3)

    if pw > 0.15:
        for rect, val in zip(b_w, within_vals):
            ax.text(rect.get_x() + rect.get_width() / 2.0, rect.get_height() + 0.20, f"{val:.2f}", color=CYAN, fontsize=9.3, fontweight="bold", ha="center", va="bottom", alpha=pw, zorder=7)
    if pi > 0.15:
        if pi > 0.30:
            draw_glow_line(ax, x, inter_vals * pi, AMBER, lw=2.0, alpha=0.82 * pi, zorder=4, ls="-")
            ax.scatter(x, inter_vals * pi, color=WHITE, edgecolor=AMBER, s=34, linewidths=1.5, alpha=pi, zorder=5)
        for rect, val in zip(b_i, inter_vals):
            ax.text(
                rect.get_x() + rect.get_width() / 2.0, rect.get_height() + 0.38,
                f"{val:.2f}×", color=AMBER, fontsize=9.3, fontweight="bold",
                ha="center", va="bottom", alpha=pi, zorder=8,
                bbox=dict(boxstyle="round,pad=0.10", fc=BG_PANEL, ec="none", alpha=0.86 * pi),
            )
    if pa > 0.15:
        for rect, val in zip(b_a, across_vals):
            ax.text(rect.get_x() + rect.get_width() / 2.0, rect.get_height() + 0.20, f"{val:.2f}", color=VIOLET, fontsize=9.3, fontweight="bold", ha="center", va="bottom", alpha=pa, zorder=7)

    # Dense 14B reference line near top
    ref_a = subprogress(u, 0.18, 0.48)
    if ref_a > 0.05:
        ax.axhline(10.74, color=ROSE, ls=":", lw=1.3, alpha=0.75 * ref_a, zorder=1)
        ax.text(-0.46, 11.02, "Dense Qwen3-14B BPR_within = 10.74", color=ROSE, fontsize=9.2, fontweight="bold", ha="left", va="bottom", alpha=ref_a)

    ax.set_ylim(0.0, 12.8)
    ax.set_xlim(-0.55, 3.55)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10.0, fontweight="bold", color=TEXT)
    ax.set_ylabel("Basis Privilege Ratio (p = 0.90)", color=TEXT, fontsize=11.0, fontweight="bold")
    ax.legend(
        bbox_to_anchor=(0.50, 1.02), loc="lower center",
        frameon=True, facecolor=BG_PANEL, edgecolor=BORDER, fontsize=9.6, ncol=4,
    )


# ---------------------------------------------------------------------------
# Scene 5 — The Shared-Expert Confound & Takeaway
# ---------------------------------------------------------------------------

def render_scene5(fig: plt.Figure, u: float, _gu: float) -> None:
    stage = make_stage(fig)
    draw_header(
        stage,
        "The Shared-Expert Confound & Core Mechanism",
        "Qwen3.6-35B-A3B: Routed Experts Only (R) vs. Full MLP Including 512-dim Shared Dense Expert (R + S)",
        u,
    )

    left_a = subprogress(u, 0.02, 0.25)
    bars_p = subprogress(u, 0.12, 0.56)
    right_a = subprogress(u, 0.36, 0.85)

    # Left panel card
    draw_card(stage, 0.035, 0.045, 0.490, 0.795, fc=BG_CARD, ec=BORDER, lw=1.4, alpha=0.95 * max(0.3, left_a), zorder=2)

    # Top schematic comparison inside Left Card
    stage.text(0.280, 0.805, "Qwen3.6-35B-A3B Architecture Control", color=TEXT, fontsize=13.0, fontweight="bold", ha="center", va="center", alpha=left_a, zorder=5)
    draw_pill(stage, 0.152, 0.735, 0.195, 0.062, "Routed Only (R)\n8 / 256 routed (512d)", MINT, "#0B1D1B", MINT, fontsize=9.5, alpha=left_a)
    stage.text(0.280, 0.735, "vs.", color=MUTED, fontsize=10.5, fontweight="bold", ha="center", va="center", alpha=left_a, zorder=5)
    draw_pill(stage, 0.408, 0.735, 0.198, 0.062, "Full MLP (R + Shared)\n+ 512d dense expert", ROSE, "#240F17", ROSE, fontsize=9.5, alpha=left_a)

    # Sub-titles above charts cleanly on stage
    stage.text(0.192, 0.652, "Masked Loss (Rel ΔNLL)", color=TEXT, fontsize=11.0, fontweight="bold", ha="center", va="center", alpha=left_a, zorder=5)
    stage.text(0.422, 0.652, r"$\mathrm{BPR}_{\mathrm{within}}$ (90%)", color=TEXT, fontsize=11.0, fontweight="bold", ha="center", va="center", alpha=left_a, zorder=5)

    # Sub-chart A: Masked Loss (%) at 90% and 92.2%
    ax_loss = fig.add_axes([0.085, 0.220, 0.210, 0.360])
    style_chart_axes(ax_loss)
    xp = np.array([0.0, 1.0])
    w_bar = 0.34
    r_loss = np.array([3.64, 4.72])
    rs_loss = np.array([7.39, 9.77])

    b_r = ax_loss.bar(xp - w_bar / 2, r_loss * bars_p, width=w_bar * 0.90, color=MINT, alpha=0.92, label="Routed (R)", zorder=3)
    b_rs = ax_loss.bar(xp + w_bar / 2, rs_loss * bars_p, width=w_bar * 0.90, color=ROSE, alpha=0.92, label="Full (R+S)", zorder=3)
    if bars_p > 0.25:
        for rect, val in zip(b_r, r_loss):
            ax_loss.text(rect.get_x() + rect.get_width() / 2.0, rect.get_height() + 0.28, f"{val:.1f}%", color=MINT, fontsize=9.4, fontweight="bold", ha="center", va="bottom", alpha=bars_p)
        for rect, val in zip(b_rs, rs_loss):
            ax_loss.text(rect.get_x() + rect.get_width() / 2.0, rect.get_height() + 0.28, f"{val:.1f}%", color=ROSE, fontsize=9.4, fontweight="bold", ha="center", va="bottom", alpha=bars_p)
        ax_loss.text(0.08, 10.6, "2× higher loss", color=ROSE, fontsize=9.5, fontweight="bold", ha="center", va="center", alpha=bars_p, bbox=dict(boxstyle="round,pad=0.25", fc="#240F17", ec=ROSE, lw=0.9))

    ax_loss.set_ylim(0, 12.2)
    ax_loss.set_xlim(-0.55, 1.55)
    ax_loss.set_xticks(xp)
    ax_loss.set_xticklabels(["p = 90%", "p = 92.2%"], fontsize=10.0, fontweight="bold", color=TEXT)
    ax_loss.legend(bbox_to_anchor=(0.50, 1.01), loc="lower center", frameon=True, facecolor=BG_PANEL, edgecolor=BORDER, fontsize=8.6, ncol=2)

    # Sub-chart B: Within-Expert BPR_within
    ax_bpr = fig.add_axes([0.348, 0.220, 0.148, 0.360])
    style_chart_axes(ax_bpr)
    xb = np.array([0.0, 1.0])
    bpr_vals = np.array([2.71, 8.89])
    b_cols = [CYAN, ROSE]
    bars_b = ax_bpr.bar(xb, bpr_vals * bars_p, width=0.52, color=b_cols, alpha=0.92, zorder=3)
    if bars_p > 0.25:
        for rect, val, col in zip(bars_b, bpr_vals, b_cols):
            ax_bpr.text(rect.get_x() + rect.get_width() / 2.0, rect.get_height() + 0.25, f"{val:.2f}", color=col, fontsize=10.5, fontweight="bold", ha="center", va="bottom", alpha=bars_p)
        if bars_p > 0.55:
            draw_glow_arrow(ax_bpr, 0.12, 3.7, 0.84, 8.3, ROSE, lw=2.0, head_scale=12.0, alpha=bars_p, zorder=6)
            ax_bpr.text(0.28, 6.7, "3.3×", color=ROSE, fontsize=10.5, fontweight="bold", ha="center", va="center", alpha=bars_p)

    ax_bpr.set_ylim(0, 10.6)
    ax_bpr.set_xlim(-0.55, 1.55)
    ax_bpr.set_xticks(xb)
    ax_bpr.set_xticklabels(["Routed\n(R)", "Full\n(R+S)"], fontsize=9.8, fontweight="bold", color=TEXT)

    # Right Panel: Synthesis & Final Takeaway
    if right_a > 0.01:
        rx0, ry0, rw, rh = 0.545, 0.045, 0.420, 0.795
        rxc = rx0 + rw / 2.0
        draw_card(stage, rx0, ry0, rw, rh, fc=BG_CARD, ec=CYAN, lw=1.6, alpha=0.96 * right_a, zorder=2)

        draw_pill(stage, rxc, 0.785, 0.21, 0.042, "THE MECHANISM", CYAN, "#0B1626", CYAN, fontsize=10.0, alpha=right_a)
        stage.text(rxc, 0.722, "Why MoEs Tolerate 90%+ Sparsity", color=TEXT, fontsize=15.0, fontweight="bold", ha="center", va="center", alpha=right_a, zorder=5)

        pillars = [
            (
                0.605, AMBER,
                "1. Coarse Router Skew Drives Savings",
                r"Gate skew across E/K experts cuts loss 72–75%" + "\n" + r"and drives $\mathrm{BPR}_{\mathrm{inter}}$: $1.00\times \to 4.09\times$.",
            ),
            (
                0.455, CYAN,
                "2. Individual Experts Stay Dense Inside",
                "Within-expert BPR_within is 2–4× lower (2.71–3.22)\nthan active-matched dense MLPs (6.61–10.74).",
            ),
            (
                0.305, ROSE,
                "3. Shared Dense Expert = Dense Scaffold",
                "Adding a single 512d shared expert doubles loss\nand jumps BPR_within from 2.71 to 8.89.",
            ),
        ]

        for idx_p, (py_c, col, head, body) in enumerate(pillars):
            pa = subprogress(u, 0.42 + idx_p * 0.10, 0.68 + idx_p * 0.10)
            if pa <= 0.01:
                continue
            draw_card(stage, rx0 + 0.025, py_c - 0.055, rw - 0.050, 0.115, fc=BG_PANEL, ec=BORDER, lw=1.0, alpha=0.95 * pa, radius=0.010, zorder=3)
            draw_card(stage, rx0 + 0.025, py_c - 0.055, 0.008, 0.115, fc=col, ec="none", alpha=0.95 * pa, radius=0.003, zorder=4)
            stage.text(rx0 + 0.048, py_c + 0.030, head, color=col, fontsize=11.8, fontweight="bold", ha="left", va="center", alpha=pa, zorder=6)
            stage.text(rx0 + 0.048, py_c - 0.020, body, color=MUTED, fontsize=10.0, ha="left", va="center", linespacing=1.35, alpha=pa, zorder=6)

        take_a = subprogress(u, 0.72, 0.94)
        if take_a > 0.01:
            draw_card(stage, rx0 + 0.025, 0.072, rw - 0.050, 0.125, fc="#0B1F1C", ec=MINT, lw=1.7, alpha=0.98 * take_a, radius=0.012, zorder=5)
            stage.text(
                rxc, 0.155,
                "MoEs achieve extreme sparsity through coarse routing,",
                color=TEXT, fontsize=11.6, fontweight="bold", ha="center", va="center", alpha=take_a, zorder=6,
            )
            stage.text(
                rxc, 0.108,
                "while keeping individual experts internally dense.",
                color=MINT, fontsize=12.4, fontweight="bold", ha="center", va="center", alpha=take_a, zorder=6,
            )


# ---------------------------------------------------------------------------
# Episode Assembly & Render Entrypoint
# ---------------------------------------------------------------------------

def build_scenes() -> list[Scene]:
    return [
        Scene(
            name="The MoE Sparsity Mystery",
            narration=(
                "At ninety percent pruning, Qwen-3 30B-A3B loses just 8.3 percent: "
                "72 to 75 percent less than active-matched 1.7B or total-matched 32B. Why?"
            ),
            caption="Matched at 90% pruning: MoE loses 72–75% less NLL than active- or total-matched dense MLPs.",
            render_fn=render_scene1,
            pad_after=0.50,
        ),
        Scene(
            name="Two Competing Mechanisms",
            narration=(
                "With eight active experts, routing could either sharpen neurons inside each expert, "
                "or simply skew energy across experts while experts stay dense."
            ),
            caption="Hypothesis A (Within-Expert Cleanliness) vs. Hypothesis B (Inter-Expert Router Skew across K = 8 experts).",
            render_fn=render_scene2,
            pad_after=0.50,
        ),
        Scene(
            name="Exact Algebraic Factorization",
            narration=(
                "Block-diagonal rotations scramble within each expert while preserving expert norms. "
                "A global rotation mixes across experts, factoring total privilege into within and inter-expert terms."
            ),
            caption="Block-diagonal Q_within preserves expert energy skew; global Q_across destroys both — yielding an exact product.",
            render_fn=render_scene3,
            pad_after=0.50,
        ),
        Scene(
            name="The Empirical Surprise",
            narration=(
                "Surprisingly, within-expert privilege is two to four times lower on MoEs than on dense models. "
                "Meanwhile, inter-expert privilege climbs with sparsity: 1.0, 1.65, 2.28, 4.09."
            ),
            caption="MoE experts stay dense inside (2–4× lower BPR_within); BPR_inter scales strictly with E/K (1.00 to 4.09×).",
            render_fn=render_scene4,
            pad_after=0.50,
        ),
        Scene(
            name="Shared-Expert Confound & Takeaway",
            narration=(
                "Adding Qwen 3.6's shared expert doubles loss and jumps within-expert privilege to 8.89. "
                "MoEs gain sparsity via coarse routing, while experts stay internally dense."
            ),
            caption="MoEs achieve extreme sparsity through coarse inter-expert routing — while keeping individual experts dense.",
            render_fn=render_scene5,
            pad_after=0.65,
        ),
    ]


def main() -> None:
    vid_dir = Path(__file__).resolve().parent
    out_mp4 = vid_dir / "ep02_moe_factorization.mp4"
    contact_png = vid_dir / "contact_ep02.png"

    meta = render_episode(
        out_mp4=out_mp4,
        ep_tag="EP 02",
        ep_title="SCALE VS. ROUTING  ·  Inside the MoE Factorization",
        scenes=build_scenes(),
        contact_sheet_png=contact_png,
    )
    print(meta)


if __name__ == "__main__":
    main()
