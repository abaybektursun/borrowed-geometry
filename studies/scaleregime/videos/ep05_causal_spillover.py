"""SCALEREGIME Episode 5: Sparsity vs. Modularity — Residual-Stream Geometry & Causal Spillover.

Renders a 1080p @ 30fps beat-synced motion-graphics explainer video + 6-frame QA contact sheet:
  - Output MP4: studies/scaleregime/videos/ep05_causal_spillover.mp4
  - Contact sheet: studies/scaleregime/videos/contact_ep05.png
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse, Polygon, Rectangle

# Ensure sibling import of engine.py works regardless of CWD
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from engine import (  # noqa: E402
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
    Scene,
    clamp01,
    draw_card,
    draw_glow_arrow,
    draw_glow_line,
    lerp,
    render_episode,
    subprogress,
)

EP_TAG = "EP 05 · C5/I3"
EP_TITLE = "SPARSITY VS. MODULARITY — Residual-Stream Geometry & Spillover"
UI_FONT = "DejaVu Sans"

# Exact verified empirical measurements from SCALEREGIME (14 model/branch pairs)
# (label, group, bpr_bulk, s_off, d_model, offset_xy, ha, va)
SCATTER_DATA = [
    ("Qwen3-0.6B", "qwen_dense", 3.60, 0.0132, 1024, (-10, 11), "right", "bottom"),
    ("Qwen3-1.7B", "qwen_dense", 5.88, 0.0168, 2048, (8, 11), "left", "bottom"),
    ("Qwen3-4B", "qwen_dense", 5.05, 0.0131, 2560, (10, 10), "left", "bottom"),
    ("Qwen3-4B-Base", "qwen_dense", 4.50, 0.0041, 2560, (10, -10), "left", "top"),
    ("Qwen3-8B", "qwen_dense", 6.45, 0.0045, 4096, (8, 10), "left", "bottom"),
    ("Qwen3-14B", "qwen_dense", 8.22, 0.0057, 5120, (-6, 12), "center", "bottom"),
    ("Qwen3-32B", "qwen_dense", 3.78, 0.0023, 5120, (-12, -8), "right", "top"),
    ("Qwen3-30B-A3B", "moe", 1.96, 0.0056, 2048, (-10, -10), "right", "top"),
    ("OLMoE-1B-7B", "moe", 2.15, 0.0148, 2048, (-10, 10), "right", "bottom"),
    ("Gemma4-E2B", "gemma_dense", 4.54, 0.0127, 1536, (-12, -10), "right", "top"),
    ("Gemma4-E4B", "gemma_dense", 7.15, 0.0264, 2560, (8, 10), "left", "bottom"),
    ("Gemma4-31B", "gemma_dense", 2.72, 0.0316, 5376, (10, 10), "left", "bottom"),
    ("Gemma4-26B Dense", "gemma_26b_dense", 1.25, 0.1120, 2816, (12, 0), "left", "center"),
    ("Gemma4-26B MoE", "gemma_26b_moe", -0.81, 0.0391, 2816, (12, 6), "left", "bottom"),
]


def _make_stage(fig: plt.Figure) -> plt.Axes:
    """Create a full-frame coordinate axes constrained cleanly to the safe stage [0.13, 0.89]."""
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor="none")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")
    for gx in np.linspace(0.08, 0.92, 13):
        ax.plot([gx, gx], [0.135, 0.885], color=GRID, lw=0.45, alpha=0.25, zorder=0)
    for gy in np.linspace(0.16, 0.86, 8):
        ax.plot([0.04, 0.96], [gy, gy], color=GRID, lw=0.45, alpha=0.25, zorder=0)
    return ax


def _stage_title(
    ax: plt.Axes,
    title: str,
    subtitle: str = "",
    badge: str = "",
    badge_color: str = CYAN,
    alpha: float = 1.0,
) -> None:
    """Draw scene headline strictly inside y in [0.835, 0.885]."""
    if alpha <= 0.01:
        return
    ax.text(
        0.042, 0.872, title, color=TEXT, fontsize=17.0, fontweight="bold",
        family=UI_FONT, ha="left", va="center", alpha=alpha, zorder=8,
    )
    if subtitle:
        ax.text(
            0.042, 0.842, subtitle, color=MUTED, fontsize=10.6,
            family=UI_FONT, ha="left", va="center", alpha=alpha, zorder=8,
        )
    if badge:
        bw = 0.0085 * len(badge) + 0.042
        bx = 0.958 - bw
        draw_card(ax, bx, 0.845, bw, 0.036, fc=BG_CARD, ec=badge_color, lw=1.2,
                  alpha=0.92 * alpha, radius=0.010, zorder=8)
        ax.text(
            bx + bw / 2.0, 0.863, badge, color=badge_color, fontsize=9.8,
            fontweight="bold", family=UI_FONT, ha="center", va="center", alpha=alpha, zorder=9,
        )


def _draw_circle_node(
    ax: plt.Axes,
    cx: float,
    cy: float,
    r: float,
    color: str,
    alpha: float = 1.0,
    glow: float = 0.0,
    filled: bool = True,
    zorder: int = 6,
) -> None:
    """Draw a crisp node circle (compensated for 16:9 aspect ratio) with optional bloom."""
    if alpha <= 0.01:
        return
    rx = r * (9.0 / 16.0)
    ry = r
    if glow > 0.01:
        for mult, am in ((2.5, 0.14), (1.7, 0.25)):
            ax.add_patch(
                Ellipse(
                    (cx, cy), 2 * rx * mult, 2 * ry * mult,
                    facecolor=color, edgecolor="none",
                    alpha=alpha * glow * am, zorder=zorder - 1,
                )
            )
    fc = color if filled else BG_PANEL
    ax.add_patch(
        Ellipse(
            (cx, cy), 2 * rx, 2 * ry, facecolor=fc, edgecolor=color,
            linewidth=1.7, alpha=alpha, zorder=zorder,
        )
    )


def _bezier(p0: tuple[float, float], p1: tuple[float, float], bend: float = 0.0, n: int = 32) -> tuple[np.ndarray, np.ndarray]:
    t = np.linspace(0.0, 1.0, n)
    mx = 0.5 * (p0[0] + p1[0])
    my = 0.5 * (p0[1] + p1[1]) + bend
    x = (1 - t) ** 2 * p0[0] + 2 * (1 - t) * t * mx + t ** 2 * p1[0]
    y = (1 - t) ** 2 * p0[1] + 2 * (1 - t) * t * my + t ** 2 * p1[1]
    return x, y


# ---------------------------------------------------------------------------
# Scene 1: Does Activation Sparsity Mean Clean Circuits?
# ---------------------------------------------------------------------------

def render_scene_1(fig: plt.Figure, u: float, _gu: float) -> None:
    ax = _make_stage(fig)
    a_head = subprogress(u, 0.0, 0.14)
    _stage_title(
        ax,
        "Does Activation Sparsity Mean Clean Circuits?",
        "Even when only 10% of MLP neurons fire per token, every layer shares one residual stream",
        badge="10% Active · 90% Silent",
        badge_color=AMBER,
        alpha=a_head,
    )

    # --- Left Panel: Static Firing Sparsity ---
    a_left = subprogress(u, 0.04, 0.26)
    draw_card(ax, 0.042, 0.16, 0.315, 0.65, fc=BG_PANEL, ec=BORDER, lw=1.3, alpha=0.95 * a_left, radius=0.014)
    ax.text(0.200, 0.778, "STATIC FIRING SPARSITY", color=CYAN, fontsize=11.0, fontweight="bold",
            family=UI_FONT, ha="center", va="center", alpha=a_left, zorder=5)
    ax.text(0.200, 0.742, "Per-token MLP neuron activity", color=MUTED, fontsize=9.5,
            family=UI_FONT, ha="center", va="center", alpha=a_left, zorder=5)

    active_a = {(1, 2), (2, 5), (4, 1), (5, 4)}
    active_b = {(2, 2), (4, 6), (6, 3)}
    pulse = 0.5 + 0.5 * math.sin(2 * math.pi * (u * 2.0))
    for r in range(7):
        for c in range(8):
            nx = 0.080 + c * 0.034
            ny = 0.680 - r * 0.056
            if (r, c) in active_a:
                col, glow, filled = CYAN, 0.8 + 0.4 * pulse, True
            elif (r, c) in active_b:
                col, glow, filled = VIOLET, 0.8 + 0.4 * pulse, True
            else:
                col, glow, filled = DIM, 0.0, False
            _draw_circle_node(ax, nx, ny, 0.012, col, alpha=a_left * (0.95 if filled else 0.42),
                              glow=glow, filled=filled, zorder=6)

    draw_card(ax, 0.062, 0.185, 0.275, 0.095, fc=BG_CARD, ec=CYAN, lw=1.0, alpha=0.90 * a_left, radius=0.010, zorder=5)
    ax.text(0.200, 0.246, "~10% Neurons Fire · High Static BPR", color=TEXT, fontsize=9.8, fontweight="bold",
            family=UI_FONT, ha="center", va="center", alpha=a_left, zorder=6)
    ax.text(0.200, 0.208, "Looks clean and sparse on a single token", color=MUTED, fontsize=8.9,
            family=UI_FONT, ha="center", va="center", alpha=a_left, zorder=6)

    # --- Center Highway: Shared Residual Stream ---
    a_mid = subprogress(u, 0.16, 0.44)
    draw_card(ax, 0.415, 0.16, 0.170, 0.65, fc="#0C1728", ec=AMBER, lw=1.5, alpha=0.95 * a_mid, radius=0.016)
    ax.text(0.500, 0.778, "SHARED STREAM", color=AMBER, fontsize=11.0, fontweight="bold",
            family=UI_FONT, ha="center", va="center", alpha=a_mid, zorder=5)
    ax.text(0.500, 0.742, r"$x \in \mathbb{R}^{d_{\mathrm{model}}}$", color=TEXT, fontsize=11.2,
            ha="center", va="center", alpha=a_mid, zorder=5)

    ax.add_patch(Rectangle((0.468, 0.235), 0.064, 0.465, facecolor="#162238", edgecolor=AMBER,
                           lw=1.3, alpha=0.85 * a_mid, zorder=4))
    for lx in np.linspace(0.476, 0.524, 5):
        ax.plot([lx, lx], [0.245, 0.690], color=CYAN, lw=1.0, alpha=0.28 * a_mid, zorder=5)

    draw_card(ax, 0.422, 0.455, 0.156, 0.056, fc=BG_CARD, ec=MINT, lw=1.2, alpha=0.95 * a_mid, radius=0.010, zorder=7)
    ax.text(0.500, 0.483, "RMSNorm  x / ||x||", color=MINT, fontsize=8.8, fontweight="bold",
            family=UI_FONT, ha="center", va="center", alpha=a_mid, zorder=8)

    for wy, col in ((0.62, CYAN), (0.50, CYAN), (0.37, VIOLET)):
        draw_glow_arrow(ax, 0.358, wy, 0.462, wy, col, lw=2.0, head_scale=12.0, alpha=0.85 * a_mid, zorder=6)
    ax.text(0.386, 0.665, r"$W_{\mathrm{down}}$", color=CYAN, fontsize=9.8, fontweight="bold", ha="center", alpha=a_mid)

    a_read = subprogress(u, 0.32, 0.60)
    draw_glow_arrow(ax, 0.538, 0.61, 0.640, 0.635, CYAN, lw=2.3, head_scale=13.0, alpha=0.92 * a_read, zorder=6)
    a_leak = subprogress(u, 0.46, 0.78)
    draw_glow_arrow(ax, 0.538, 0.43, 0.640, 0.375, ROSE, lw=2.5, head_scale=13.5, alpha=0.95 * a_leak, zorder=6)
    ax.text(0.612, 0.665, "Read", color=MUTED, fontsize=9.3, family=UI_FONT, ha="center", alpha=a_read)

    if a_leak > 0.05:
        p_wave = clamp01((u - 0.45) / 0.45)
        wave_y = lerp(0.62, 0.34, p_wave)
        _draw_circle_node(ax, 0.500, wave_y, 0.022, ROSE, alpha=0.70 * math.sin(math.pi * p_wave),
                          glow=1.0, filled=False, zorder=8)

    # --- Right Panel: The Causal Modularity Question ---
    a_right = subprogress(u, 0.24, 0.52)
    draw_card(ax, 0.643, 0.16, 0.315, 0.65, fc=BG_PANEL, ec=BORDER, lw=1.3, alpha=0.95 * a_right, radius=0.014)
    ax.text(0.800, 0.778, "CAUSAL MODULARITY TEST", color=TEXT, fontsize=11.0, fontweight="bold",
            family=UI_FONT, ha="center", va="center", alpha=a_right, zorder=5)
    ax.text(0.800, 0.742, "Intervene on circuit A → check circuit B", color=MUTED, fontsize=9.2,
            family=UI_FONT, ha="center", va="center", alpha=a_right, zorder=5)

    # Circuit A box
    draw_card(ax, 0.665, 0.530, 0.271, 0.172, fc=BG_CARD, ec=CYAN, lw=1.5, alpha=0.95 * a_right, radius=0.012, zorder=5)
    _draw_circle_node(ax, 0.708, 0.648, 0.022, CYAN, alpha=a_right, glow=0.8, filled=True, zorder=6)
    ax.text(0.708, 0.648, "A", color=BG, fontsize=12.0, fontweight="bold", family=UI_FONT, ha="center", va="center", alpha=a_right, zorder=7)
    ax.text(0.748, 0.658, "Target Circuit A", color=CYAN, fontsize=10.8, fontweight="bold", family=UI_FONT, ha="left", va="center", alpha=a_right, zorder=6)
    ax.text(0.748, 0.622, "Mean-ablate A's drivers", color=MUTED, fontsize=9.2, family=UI_FONT, ha="left", va="center", alpha=a_right, zorder=6)
    ax.text(0.912, 0.588, "Intended drop", color=CYAN, fontsize=8.6, family=UI_FONT, ha="right", va="center", alpha=a_right, zorder=7)
    ax.add_patch(Rectangle((0.688, 0.550), 0.225, 0.022, facecolor="#18243A", edgecolor="none", alpha=a_right, zorder=6))
    ax.add_patch(Rectangle((0.688, 0.550), 0.180 * subprogress(u, 0.38, 0.70), 0.022, facecolor=CYAN, edgecolor="none", alpha=0.92 * a_right, zorder=7))

    # Circuit B box
    draw_card(ax, 0.665, 0.295, 0.271, 0.190, fc=BG_CARD, ec=ROSE if a_leak > 0.2 else VIOLET,
              lw=1.6, alpha=0.95 * a_right, radius=0.012, zorder=5)
    _draw_circle_node(ax, 0.708, 0.430, 0.022, VIOLET, alpha=a_right, glow=0.7, filled=True, zorder=6)
    ax.text(0.708, 0.430, "B", color=BG, fontsize=12.0, fontweight="bold", family=UI_FONT, ha="center", va="center", alpha=a_right, zorder=7)
    ax.text(0.748, 0.440, "Unrelated Circuit B", color=VIOLET, fontsize=10.8, fontweight="bold", family=UI_FONT, ha="left", va="center", alpha=a_right, zorder=6)
    ax.text(0.748, 0.404, "Disjoint contexts (cos < 0.15)", color=MUTED, fontsize=8.9, family=UI_FONT, ha="left", va="center", alpha=a_right, zorder=6)
    ax.text(0.800, 0.362, "Does B stay untouched — or leak?", color=ROSE, fontsize=9.3, fontweight="bold",
            family=UI_FONT, ha="center", va="center", alpha=0.55 + 0.45 * a_leak, zorder=7)
    ax.add_patch(Rectangle((0.688, 0.314), 0.225, 0.024, facecolor="#18243A", edgecolor="none", alpha=a_right, zorder=6))
    leak_w = 0.085 * subprogress(u, 0.52, 0.84)
    ax.add_patch(Rectangle((0.688, 0.314), leak_w, 0.024, facecolor=ROSE, edgecolor="none", alpha=0.92 * a_leak, zorder=7))

    # Bottom takeaway strip
    a_bot = subprogress(u, 0.62, 0.88)
    draw_card(ax, 0.665, 0.185, 0.271, 0.078, fc="#191326", ec=ROSE, lw=1.1, alpha=0.94 * a_bot, radius=0.010, zorder=5)
    ax.text(0.800, 0.236, "Sparsity counts who fires.", color=TEXT, fontsize=9.5, fontweight="bold",
            family=UI_FONT, ha="center", va="center", alpha=a_bot, zorder=6)
    ax.text(0.800, 0.203, "Modularity tests who interferes.", color=ROSE, fontsize=9.5, fontweight="bold",
            family=UI_FONT, ha="center", va="center", alpha=a_bot, zorder=6)


# ---------------------------------------------------------------------------
# Scene 2: Measuring Off-Target Causal Spillover
# ---------------------------------------------------------------------------

def render_scene_2(fig: plt.Figure, u: float, _gu: float) -> None:
    ax = _make_stage(fig)
    a_head = subprogress(u, 0.0, 0.12)
    _stage_title(
        ax,
        "Measuring Off-Target Causal Spillover",
        "Trace grad × act back to A's top-32 upstream drivers, mean-ablate, and compare to a ±10% matched control",
        badge="Disjoint Pairs · cos < 0.15",
        badge_color=VIOLET,
        alpha=a_head,
    )

    draw_card(ax, 0.042, 0.155, 0.615, 0.660, fc=BG_PANEL, ec=BORDER, lw=1.3, alpha=0.95, radius=0.014)

    cols = [
        (0.115, "Layer 0", "Upstream MLP"),
        (0.265, "Layers 1..l-1", "Top-32 Drivers"),
        (0.425, "Residual Stream", "Shared x + RMSNorm"),
        (0.568, "Target Layer l", "Disjoint Targets"),
    ]
    for cx, t1, t2 in cols:
        ax.text(cx, 0.790, t1, color=TEXT, fontsize=10.2, fontweight="bold", family=UI_FONT, ha="center", va="center", zorder=6)
        ax.text(cx, 0.760, t2, color=MUTED, fontsize=8.5, family=UI_FONT, ha="center", va="center", zorder=6)

    ax.add_patch(Rectangle((0.402, 0.205), 0.046, 0.485, facecolor="#142034", edgecolor=AMBER, lw=1.3, alpha=0.9, zorder=3))
    draw_card(ax, 0.376, 0.435, 0.098, 0.046, fc=BG_CARD, ec=MINT, lw=1.1, alpha=0.95, radius=0.008, zorder=7)
    ax.text(0.425, 0.458, "RMSNorm", color=MINT, fontsize=8.5, fontweight="bold", family=UI_FONT, ha="center", va="center", zorder=8)

    l0_y = [0.64, 0.54, 0.44, 0.34, 0.25]
    l1_y = [0.65, 0.56, 0.47, 0.38, 0.30, 0.22]
    driver_l0 = {0, 1}
    driver_l1 = {0, 1, 2}
    ctrl_l0 = {3}
    ctrl_l1 = {4, 5}

    a_targ = subprogress(u, 0.03, 0.22)
    a_grad = subprogress(u, 0.16, 0.45)
    a_ablate = subprogress(u, 0.42, 0.66)
    a_wave = subprogress(u, 0.48, 0.82)

    targets_y = [0.62, 0.52, 0.41, 0.30, 0.22]
    for idx, ty in enumerate(targets_y):
        if idx == 0:
            _draw_circle_node(ax, 0.568, ty, 0.023, CYAN, alpha=a_targ, glow=1.0, filled=True, zorder=8)
            ax.text(0.568, ty, "A", color=BG, fontsize=12.0, fontweight="bold", family=UI_FONT, ha="center", va="center", alpha=a_targ, zorder=9)
            ax.text(0.600, ty + 0.015, "Target A", color=CYAN, fontsize=9.2, fontweight="bold", family=UI_FONT, ha="left", va="center", alpha=a_targ, zorder=8)
            ax.text(0.600, ty - 0.015, "F_own", color=CYAN, fontsize=8.8, family=UI_FONT, ha="left", va="center", alpha=a_wave, zorder=8)
        elif idx == 3:
            _draw_circle_node(ax, 0.568, ty, 0.023, VIOLET, alpha=a_targ, glow=0.9, filled=True, zorder=8)
            ax.text(0.568, ty, "B", color=BG, fontsize=12.0, fontweight="bold", family=UI_FONT, ha="center", va="center", alpha=a_targ, zorder=9)
            ax.text(0.600, ty + 0.015, "Target B", color=VIOLET, fontsize=9.2, fontweight="bold", family=UI_FONT, ha="left", va="center", alpha=a_targ, zorder=8)
            ax.text(0.600, ty - 0.015, "S_off leak", color=ROSE, fontsize=8.8, fontweight="bold", family=UI_FONT, ha="left", va="center", alpha=a_wave, zorder=8)
        else:
            _draw_circle_node(ax, 0.568, ty, 0.010, DIM, alpha=0.45, filled=False, zorder=5)

    ax.plot([0.568, 0.568], [0.34, 0.58], color=MUTED, ls=":", lw=1.0, alpha=0.6 * a_targ, zorder=4)

    for i1 in driver_l1:
        y1 = l1_y[i1]
        bx, by = _bezier((0.543, 0.62), (0.282, y1), bend=0.042)
        k_end = max(2, int(len(bx) * a_grad))
        draw_glow_line(ax, bx[:k_end], by[:k_end], CYAN, lw=1.8, alpha=0.68 * a_grad, ls="--", zorder=5)
    for i0 in driver_l0:
        y0 = l0_y[i0]
        bx, by = _bezier((0.250, l1_y[i0]), (0.130, y0), bend=0.028)
        k_end = max(2, int(len(bx) * a_grad))
        draw_glow_line(ax, bx[:k_end], by[:k_end], CYAN, lw=1.6, alpha=0.65 * a_grad, ls="--", zorder=5)

    if a_grad > 0.1:
        draw_card(ax, 0.348, 0.692, 0.168, 0.032, fc=BG_PANEL, ec=CYAN, lw=0.8, alpha=0.92 * a_grad, radius=0.007, zorder=8)
        ax.text(0.432, 0.708, "grad × act attribution", color=CYAN, fontsize=8.8, fontweight="bold",
                family=UI_FONT, ha="center", va="center", alpha=a_grad, zorder=9)

    for idx, y0 in enumerate(l0_y):
        if idx in driver_l0:
            _draw_circle_node(ax, 0.115, y0, 0.015, CYAN, alpha=0.95, glow=0.7 * a_grad, filled=True, zorder=6)
        elif idx in ctrl_l0:
            _draw_circle_node(ax, 0.115, y0, 0.015, MINT, alpha=0.95, glow=0.5 * a_grad, filled=True, zorder=6)
        else:
            _draw_circle_node(ax, 0.115, y0, 0.010, DIM, alpha=0.45, filled=False, zorder=5)

    for idx, y1 in enumerate(l1_y):
        if idx in driver_l1:
            _draw_circle_node(ax, 0.265, y1, 0.016, CYAN, alpha=0.95, glow=0.8 * a_grad, filled=True, zorder=6)
            if a_ablate > 0.1:
                dx = 0.0105 * a_ablate
                ax.plot([0.265 - dx, 0.265 + dx], [y1 - dx * 1.4, y1 + dx * 1.4], color=ROSE, lw=2.2, alpha=a_ablate, zorder=9)
                ax.plot([0.265 - dx, 0.265 + dx], [y1 + dx * 1.4, y1 - dx * 1.4], color=ROSE, lw=2.2, alpha=a_ablate, zorder=9)
        elif idx in ctrl_l1:
            _draw_circle_node(ax, 0.265, y1, 0.015, MINT, alpha=0.95, glow=0.5 * a_grad, filled=True, zorder=6)
        else:
            _draw_circle_node(ax, 0.265, y1, 0.010, DIM, alpha=0.45, filled=False, zorder=5)

    draw_card(ax, 0.062, 0.168, 0.252, 0.036, fc=BG_CARD, ec=MINT, lw=1.0, alpha=0.92 * a_grad, radius=0.008, zorder=7)
    ax.text(0.188, 0.186, "Green: Matched Random (±10%)", color=MINT, fontsize=8.4, fontweight="bold",
            family=UI_FONT, ha="center", va="center", alpha=a_grad, zorder=8)

    if a_ablate > 0.05:
        draw_card(ax, 0.145, 0.692, 0.186, 0.032, fc="#23121C", ec=ROSE, lw=1.1, alpha=0.94 * a_ablate, radius=0.007, zorder=8)
        ax.text(0.238, 0.708, "Mean-Ablate Top-32 Drivers", color=ROSE, fontsize=8.4, fontweight="bold",
                family=UI_FONT, ha="center", va="center", alpha=a_ablate, zorder=9)

    if a_wave > 0.02:
        for i1 in driver_l1:
            draw_glow_arrow(ax, 0.283, l1_y[i1], 0.398, lerp(l1_y[i1], 0.55, 0.5),
                            CYAN, lw=1.8, head_scale=11.0, alpha=0.85 * a_wave, zorder=6)
        draw_glow_arrow(ax, 0.452, 0.575, 0.542, 0.615, CYAN, lw=3.0, head_scale=14.5, alpha=0.96 * a_wave, zorder=7)
        draw_glow_arrow(ax, 0.452, 0.422, 0.542, 0.312, ROSE, lw=2.5, head_scale=13.5, alpha=0.96 * a_wave, zorder=7)
        ring_p = clamp01((u - 0.52) / 0.36)
        if ring_p > 0.0:
            _draw_circle_node(ax, 0.568, 0.30, 0.023 + 0.026 * ring_p, ROSE,
                              alpha=0.85 * (1.0 - ring_p), glow=0.8, filled=False, zorder=9)

    # --- Right Panel: Readout Bars & Formula Card ---
    a_bars = subprogress(u, 0.52, 0.85)
    draw_card(ax, 0.678, 0.465, 0.280, 0.350, fc=BG_PANEL, ec=BORDER, lw=1.3, alpha=0.96 * a_bars, radius=0.014)
    ax.text(0.818, 0.782, "INTERVENTION RESPONSE", color=TEXT, fontsize=10.8, fontweight="bold",
            family=UI_FONT, ha="center", va="center", alpha=a_bars, zorder=6)
    ax.text(0.818, 0.748, "Fractional activation drop on target", color=MUTED, fontsize=8.8,
            family=UI_FONT, ha="center", va="center", alpha=a_bars, zorder=6)

    bar_specs = [
        ("F_own (own drivers)", "Large drop", 0.205, CYAN, 0.682),
        ("F_cross (B's drivers)", "Spillover", 0.072, ROSE, 0.592),
        ("F_rand (±10% null)", "Baseline", 0.026, MINT, 0.502),
    ]
    for lbl, tag, bw_max, col, by in bar_specs:
        ax.text(0.698, by + 0.032, lbl, color=col, fontsize=8.8, fontweight="bold",
                family=UI_FONT, ha="left", va="center", alpha=a_bars, zorder=6)
        ax.text(0.936, by + 0.032, tag, color=MUTED, fontsize=8.0,
                family=UI_FONT, ha="right", va="center", alpha=a_bars, zorder=6)
        ax.add_patch(Rectangle((0.698, by - 0.008), 0.238, 0.022, facecolor="#18243A", edgecolor="none", alpha=a_bars, zorder=5))
        ax.add_patch(Rectangle((0.698, by - 0.008), bw_max * a_bars, 0.022, facecolor=col, edgecolor="none", alpha=0.92 * a_bars, zorder=6))

    a_eq = subprogress(u, 0.64, 0.90)
    draw_card(ax, 0.678, 0.155, 0.280, 0.285, fc=BG_CARD, ec=ROSE, lw=1.3, alpha=0.96 * a_eq, radius=0.014)
    ax.text(0.818, 0.405, "CAUSAL ISOLATION METRICS", color=ROSE, fontsize=10.5, fontweight="bold",
            family=UI_FONT, ha="center", va="center", alpha=a_eq, zorder=6)

    ax.text(0.818, 0.342, r"$S_{\mathrm{off}} \;=\; \frac{F_{\mathrm{cross}}}{\max(F_{\mathrm{own}},\, 0.05)}$",
            color=TEXT, fontsize=14.0, ha="center", va="center", alpha=a_eq, zorder=6)
    ax.text(0.818, 0.282, r"$\Delta S_{\mathrm{off}} \;=\; F_{\mathrm{cross}} - F_{\mathrm{rand}}$",
            color=AMBER, fontsize=13.0, ha="center", va="center", alpha=a_eq, zorder=6)

    ax.plot([0.702, 0.934], [0.244, 0.244], color=BORDER, lw=1.0, alpha=a_eq, zorder=5)
    ax.text(0.818, 0.214, "Matched control constrains BOTH:", color=MUTED, fontsize=8.6,
            family=UI_FONT, ha="center", va="center", alpha=a_eq, zorder=6)
    ax.text(0.818, 0.184, r"$\sum |\bar{a}_u|$  and  $\sum |\bar{a}_u| \cdot \|W_{\mathrm{down}}[:,u]\|_2$  (±10%)",
            color=MINT, fontsize=8.2, fontweight="bold", family=UI_FONT, ha="center", va="center", alpha=a_eq, zorder=6)


# ---------------------------------------------------------------------------
# Scene 3: Static Privilege Decouples From Causal Isolation
# ---------------------------------------------------------------------------

def render_scene_3(fig: plt.Figure, u: float, _gu: float) -> None:
    ax = _make_stage(fig)
    a_head = subprogress(u, 0.0, 0.12)
    _stage_title(
        ax,
        "Static Basis Privilege Decouples From Causal Isolation",
        "Across 14 models in Qwen3, OLMoE, and Gemma 4, higher BPR_bulk does NOT predict cleaner causal isolation",
        badge="ρ = -0.11 to +0.37 (Null)",
        badge_color=ROSE,
        alpha=a_head,
    )

    pax = fig.add_axes([0.088, 0.205, 0.585, 0.600], facecolor=BG_PANEL)
    pax.set_xlim(-1.6, 9.2)
    pax.set_yscale("symlog", linthresh=0.02, linscale=1.0)
    pax.set_ylim(-0.004, 0.20)
    pax.set_yticks([0.0, 0.01, 0.02, 0.04, 0.08, 0.16])
    pax.set_yticklabels(["0.00", "0.01", "0.02", "0.04", "0.08", "0.16"], fontsize=9.2, color=MUTED)
    pax.set_xticks([-1, 0, 2, 4, 6, 8])
    pax.set_xticklabels(["-1", "0", "2", "4", "6", "8"], fontsize=9.2, color=MUTED)
    pax.grid(True, which="major", color=GRID, lw=0.7, alpha=0.65, zorder=0)
    for sp in ("top", "right"):
        pax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        pax.spines[sp].set_color(BORDER)
        pax.spines[sp].set_linewidth(1.2)

    pax.set_xlabel(
        r"Static Basis Privilege: $\mathrm{BPR}_{\mathrm{bulk}}(0.90;\, 16)$   (higher = more native-axis privilege $\rightarrow$)",
        fontsize=10.2, color=TEXT, labelpad=7,
    )
    pax.set_ylabel(r"Causal Spillover $S_{\mathrm{off}}$  (lower = cleaner)", fontsize=10.2, color=TEXT, labelpad=7)

    pax.axhline(0.0, color=MINT, ls="--", lw=1.2, alpha=0.65, zorder=1)
    pax.text(9.05, 0.0011, "Zero spillover", color=MINT, fontsize=8.2, family=UI_FONT, ha="right", va="bottom", alpha=0.8)

    # Naive expectation curve placed in clean upper-right gap
    gx = np.linspace(0.6, 8.6, 50)
    gy = 0.095 * np.exp(-0.33 * (gx - 0.6))
    a_naive = 0.55 * (1.0 - 0.62 * subprogress(u, 0.35, 0.72))
    pax.plot(gx, gy, color=MUTED, ls=":", lw=1.8, alpha=a_naive, zorder=1)
    pax.text(4.3, 0.044, "Naive expectation:\nhigher BPR → lower S_off", color=MUTED,
             fontsize=8.2, family=UI_FONT, ha="left", va="bottom", alpha=a_naive, zorder=1)

    group_style = {
        "qwen_dense": ("o", CYAN, 7.8),
        "moe": ("D", AMBER, 7.6),
        "gemma_dense": ("s", MINT, 7.5),
        "gemma_26b_dense": ("s", ROSE, 8.2),
        "gemma_26b_moe": ("D", VIOLET, 8.2),
    }
    group_timing = {
        "qwen_dense": (0.08, 0.34),
        "moe": (0.28, 0.48),
        "gemma_dense": (0.42, 0.62),
        "gemma_26b_dense": (0.56, 0.74),
        "gemma_26b_moe": (0.56, 0.74),
    }

    for lbl, grp, bpr, soff, _dm, off_xy, ha, va in SCATTER_DATA:
        t0, t1 = group_timing[grp]
        a_pt = subprogress(u, t0, t1)
        if a_pt <= 0.02:
            continue
        mk, col, ms = group_style[grp]
        pax.plot([bpr], [soff], marker=mk, markersize=ms * 1.85, color=col,
                 alpha=0.18 * a_pt, markeredgewidth=0, zorder=3)
        pax.plot([bpr], [soff], marker=mk, markersize=ms * (0.6 + 0.4 * a_pt),
                 color=col, markeredgecolor=BG, markeredgewidth=1.0, alpha=0.95 * a_pt, zorder=4)
        pax.annotate(
            lbl,
            xy=(bpr, soff),
            xytext=off_xy,
            textcoords="offset points",
            ha=ha,
            va=va,
            fontsize=8.0,
            fontfamily=UI_FONT,
            fontweight="bold" if "26B" in lbl or "32B" in lbl or "E4B" in lbl else "normal",
            color=col,
            alpha=0.95 * a_pt,
            arrowprops={"arrowstyle": "-", "color": col, "lw": 0.65, "alpha": 0.55 * a_pt},
            zorder=5,
        )

    # --- Right Sidebar Cards ---
    a_side = subprogress(u, 0.16, 0.42)
    draw_card(ax, 0.695, 0.488, 0.265, 0.324, fc=BG_PANEL, ec=BORDER, lw=1.3, alpha=0.96 * a_side, radius=0.014)
    ax.text(0.828, 0.785, "SPEARMAN COUPLING", color=TEXT, fontsize=10.6, fontweight="bold",
            family=UI_FONT, ha="center", va="center", alpha=a_side, zorder=6)
    ax.text(0.828, 0.752, r"$\rho(\mathrm{BPR}_{\mathrm{bulk}},\, -S_{\mathrm{off}})$",
            color=MUTED, fontsize=10.0, ha="center", va="center", alpha=a_side, zorder=6)

    leg_items = [
        ("Qwen3 Dense (7)", CYAN, "o"),
        ("MoE 30B-A3B / OLMoE (2)", AMBER, "D"),
        ("Gemma 4 Dense (3)", MINT, "s"),
        ("Gemma4-26B Dense (1)", ROSE, "s"),
        ("Gemma4-26B MoE (1)", VIOLET, "D"),
    ]
    for idx, (txt, col, mk) in enumerate(leg_items):
        ly = 0.715 - idx * 0.026
        ax.plot([0.716], [ly], marker=mk, markersize=5.8, color=col, alpha=a_side, zorder=6)
        ax.text(0.733, ly, txt, color=TEXT, fontsize=8.4, family=UI_FONT, ha="left", va="center", alpha=a_side, zorder=6)

    ax.plot([0.712, 0.942], [0.588, 0.588], color=BORDER, lw=1.0, alpha=a_side, zorder=5)

    a_rho = subprogress(u, 0.54, 0.82)
    rho_rows = [
        ("7 Qwen3 PASS:", "ρ = -0.11  (p = 0.82)", CYAN),
        ("11 Validated:", "ρ = +0.30  (p = 0.37)", MINT),
        ("All 14 Points:", "ρ = +0.37  (p = 0.19)", ROSE),
    ]
    for idx, (k_txt, v_txt, col) in enumerate(rho_rows):
        ry = 0.562 - idx * 0.025
        ax.text(0.714, ry, k_txt, color=MUTED, fontsize=8.4, family=UI_FONT, ha="left", va="center", alpha=a_rho, zorder=6)
        ax.text(0.942, ry, v_txt, color=col, fontsize=8.5, fontweight="bold", family=UI_FONT, ha="right", va="center", alpha=a_rho, zorder=6)

    a_verd = subprogress(u, 0.62, 0.86)
    draw_card(ax, 0.695, 0.308, 0.265, 0.160, fc="#1D1220", ec=ROSE, lw=1.4, alpha=0.96 * a_verd, radius=0.014)
    ax.text(0.828, 0.436, "NO COUPLING (ρ ≪ 0.70)", color=ROSE, fontsize=10.6, fontweight="bold",
            family=UI_FONT, ha="center", va="center", alpha=a_verd, zorder=6)
    ax.text(0.828, 0.388, "Higher static basis privilege", color=TEXT, fontsize=9.4,
            family=UI_FONT, ha="center", va="center", alpha=a_verd, zorder=6)
    ax.text(0.828, 0.358, "does NOT guarantee clean", color=TEXT, fontsize=9.4,
            family=UI_FONT, ha="center", va="center", alpha=a_verd, zorder=6)
    ax.text(0.828, 0.328, "causal isolation.", color=ROSE, fontsize=9.8, fontweight="bold",
            family=UI_FONT, ha="center", va="center", alpha=a_verd, zorder=6)

    draw_card(ax, 0.695, 0.155, 0.265, 0.135, fc=BG_CARD, ec=CYAN, lw=1.1, alpha=0.94 * a_verd, radius=0.014)
    ax.text(0.828, 0.262, "STARK PARADOX", color=CYAN, fontsize=9.5, fontweight="bold",
            family=UI_FONT, ha="center", va="center", alpha=a_verd, zorder=6)
    ax.text(0.828, 0.224, "Gemma4-E4B: BPR = 7.15 → S_off = 2.64%", color=MINT, fontsize=8.3,
            family=UI_FONT, ha="center", va="center", alpha=a_verd, zorder=6)
    ax.text(0.828, 0.186, "Qwen3-32B:  BPR = 3.78 → S_off = 0.23%", color=CYAN, fontsize=8.3, fontweight="bold",
            family=UI_FONT, ha="center", va="center", alpha=a_verd, zorder=6)


# ---------------------------------------------------------------------------
# Scene 4: Two-Factor Law (Part 1: Residual-Stream Width d_model)
# ---------------------------------------------------------------------------

def render_scene_4(fig: plt.Figure, u: float, _gu: float) -> None:
    ax = _make_stage(fig)
    a_head = subprogress(u, 0.0, 0.12)
    _stage_title(
        ax,
        "Two-Factor Geometric Law (Part 1): Residual Width",
        "Wider residual streams concentrate random features toward orthogonality (~ 1 / √d_model)",
        badge="7.5× Dense Spillover Drop",
        badge_color=CYAN,
        alpha=a_head,
    )

    a_hw = subprogress(u, 0.04, 0.22)
    expand_u = subprogress(u, 0.12, 0.56)
    d_cur = int(round(lerp(2048.0, 5120.0, expand_u)))
    inv_sqrt_d = 1.0 / math.sqrt(d_cur)

    draw_card(ax, 0.042, 0.505, 0.525, 0.310, fc=BG_PANEL, ec=BORDER, lw=1.3, alpha=0.95 * a_hw, radius=0.014)
    ax.text(0.064, 0.782, "EXPANDING RESIDUAL HIGHWAY", color=CYAN, fontsize=10.6, fontweight="bold",
            family=UI_FONT, ha="left", va="center", alpha=a_hw, zorder=6)

    pill_col = ROSE if expand_u < 0.35 else (AMBER if expand_u < 0.75 else MINT)
    draw_card(ax, 0.382, 0.760, 0.165, 0.042, fc=BG_CARD, ec=pill_col, lw=1.2, alpha=0.95 * a_hw, radius=0.010, zorder=7)
    ax.text(0.464, 0.781, f"d_model = {d_cur:,}", color=pill_col, fontsize=10.2, fontweight="bold",
            family=UI_FONT, ha="center", va="center", alpha=a_hw, zorder=8)

    tube_h = lerp(0.072, 0.170, expand_u)
    tube_yc = 0.642
    tube_y0 = tube_yc - tube_h / 2.0
    ax.add_patch(Rectangle((0.068, tube_y0), 0.472, tube_h, facecolor="#0B1628", edgecolor=pill_col,
                           lw=1.6, alpha=0.92 * a_hw, zorder=4))

    n_lanes = 9
    for idx in range(n_lanes):
        frac = (idx + 0.5) / n_lanes - 0.5
        ly = tube_yc + frac * (tube_h * 0.82)
        col = CYAN if idx in (1, 3) else (VIOLET if idx in (5, 7) else MUTED)
        lw = 2.1 if col in (CYAN, VIOLET) else 0.9
        al = (0.90 if col in (CYAN, VIOLET) else 0.32) * a_hw
        ax.plot([0.082, 0.526], [ly, ly], color=col, lw=lw, alpha=al, zorder=5)

    overlap_glow = 1.0 - 0.85 * expand_u
    if overlap_glow > 0.05:
        for gx in (0.19, 0.31, 0.43):
            _draw_circle_node(ax, gx, tube_yc, 0.026 * overlap_glow + 0.010, ROSE,
                              alpha=0.42 * overlap_glow * a_hw, glow=0.9, filled=True, zorder=6)

    ax.text(
        0.304, 0.526,
        "d = 2,048: crowded overlap   →   d = 5,120: near-orthogonal lanes",
        color=MUTED, fontsize=8.8, family=UI_FONT, ha="center", va="center", alpha=a_hw, zorder=6,
    )

    # --- Top Right: Orthogonality Cone & 1/sqrt(d) Scaling ---
    a_cone = subprogress(u, 0.16, 0.42)
    draw_card(ax, 0.588, 0.505, 0.370, 0.310, fc=BG_PANEL, ec=BORDER, lw=1.3, alpha=0.95 * a_cone, radius=0.014)
    ax.text(0.773, 0.782, "CONCENTRATION TO ORTHOGONALITY", color=TEXT, fontsize=10.5, fontweight="bold",
            family=UI_FONT, ha="center", va="center", alpha=a_cone, zorder=6)

    ox, oy = 0.675, 0.625
    rx, ry = 0.058, 0.058 * (16.0 / 9.0)
    ax.add_patch(Ellipse((ox, oy), 2 * rx, 2 * ry, facecolor=BG_CARD, edgecolor=BORDER, lw=1.2, alpha=a_cone, zorder=4))
    draw_glow_arrow(ax, ox, oy, ox + rx * 0.90, oy, CYAN, lw=2.2, head_scale=11.0, alpha=a_cone, zorder=6)
    ax.text(ox + rx * 0.96, oy - 0.020, r"$w_A$", color=CYAN, fontsize=9.8, fontweight="bold", ha="center", alpha=a_cone, zorder=7)

    half_angle_deg = lerp(26.0, 9.0, expand_u)
    ang_rad = math.radians(half_angle_deg)
    cone_pts = [
        (ox, oy),
        (ox - rx * 0.92 * math.sin(ang_rad), oy + ry * 0.92 * math.cos(ang_rad)),
        (ox + rx * 0.92 * math.sin(ang_rad), oy + ry * 0.92 * math.cos(ang_rad)),
    ]
    ax.add_patch(Polygon(cone_pts, closed=True, facecolor=pill_col, edgecolor=pill_col, lw=0.8, alpha=0.24 * a_cone, zorder=4))
    draw_glow_arrow(ax, ox, oy, ox, oy + ry * 0.90, VIOLET, lw=2.2, head_scale=11.0, alpha=a_cone, zorder=6)
    ax.text(ox + 0.016, oy + ry * 0.92, r"$r_B$", color=VIOLET, fontsize=9.8, fontweight="bold", ha="left", alpha=a_cone, zorder=7)

    ax.text(0.855, 0.700, r"$|\langle w_A, r_B \rangle| \sim \frac{1}{\sqrt{d_{\mathrm{model}}}}$",
            color=TEXT, fontsize=13.2, ha="center", va="center", alpha=a_cone, zorder=6)
    ax.text(0.855, 0.625, f"Typ. overlap: {inv_sqrt_d:.4f}", color=pill_col, fontsize=9.8, fontweight="bold",
            family=UI_FONT, ha="center", va="center", alpha=a_cone, zorder=6)
    ax.text(0.855, 0.562, "RMSNorm radial coupling\nalso drops 11.5× across scale",
            color=MINT, fontsize=8.8, family=UI_FONT, ha="center", va="center", alpha=a_cone, zorder=6)

    # --- Bottom Half: 3-Model Empirical Inversion ---
    models = [
        {
            "name": "Qwen3-1.7B",
            "sub": "Dense · d = 2,048",
            "soff": 1.68,
            "prune": 33.4,
            "col": ROSE,
            "tag": "Narrow Dense Baseline",
            "x": 0.042,
        },
        {
            "name": "Qwen3-30B-A3B",
            "sub": "MoE 16× · d = 2,048",
            "soff": 0.56,
            "prune": 8.3,
            "col": AMBER,
            "tag": "3.5× lower pruning loss\nyet 2.5× MORE spillover!",
            "x": 0.354,
        },
        {
            "name": "Qwen3-32B",
            "sub": "Dense · d = 5,120",
            "soff": 0.23,
            "prune": 29.1,
            "col": MINT,
            "tag": "7.5× lower spillover than 1.7B",
            "x": 0.666,
        },
    ]

    for idx, m in enumerate(models):
        a_card = subprogress(u, 0.16 + idx * 0.06, 0.36 + idx * 0.06)
        a_bar = subprogress(u, 0.32 + idx * 0.07, 0.62 + idx * 0.07)
        mx = m["x"]
        draw_card(ax, mx, 0.155, 0.292, 0.320, fc=BG_PANEL, ec=m["col"], lw=1.4, alpha=0.96 * a_card, radius=0.014)
        ax.text(mx + 0.020, 0.440, m["name"], color=m["col"], fontsize=12.0, fontweight="bold",
                family=UI_FONT, ha="left", va="center", alpha=a_card, zorder=6)
        ax.text(mx + 0.272, 0.440, m["sub"], color=MUTED, fontsize=8.9,
                family=UI_FONT, ha="right", va="center", alpha=a_card, zorder=6)

        ax.text(mx + 0.020, 0.388, "Causal Spillover S_off", color=TEXT, fontsize=9.1,
                family=UI_FONT, ha="left", va="center", alpha=a_card, zorder=6)
        ax.text(mx + 0.272, 0.388, f"{m['soff']:.2f}%", color=m["col"], fontsize=11.0, fontweight="bold",
                family=UI_FONT, ha="right", va="center", alpha=a_card, zorder=6)
        ax.add_patch(Rectangle((mx + 0.020, 0.346), 0.252, 0.024, facecolor="#18243A", edgecolor="none", alpha=a_card, zorder=5))
        bw1 = 0.252 * (m["soff"] / 1.80) * a_bar
        ax.add_patch(Rectangle((mx + 0.020, 0.346), bw1, 0.024, facecolor=m["col"], edgecolor="none", alpha=0.95 * a_card, zorder=6))

        ax.text(mx + 0.020, 0.302, "90% Pruning Loss (RelΔNLL)", color=MUTED, fontsize=8.7,
                family=UI_FONT, ha="left", va="center", alpha=a_card, zorder=6)
        ax.text(mx + 0.272, 0.302, f"{m['prune']:.1f}%", color=CYAN if m["prune"] < 15 else MUTED,
                fontsize=9.8, fontweight="bold", family=UI_FONT, ha="right", va="center", alpha=a_card, zorder=6)
        ax.add_patch(Rectangle((mx + 0.020, 0.262), 0.252, 0.020, facecolor="#18243A", edgecolor="none", alpha=a_card, zorder=5))
        bw2 = 0.252 * (m["prune"] / 36.0) * a_bar
        ax.add_patch(Rectangle((mx + 0.020, 0.262), bw2, 0.020,
                               facecolor=CYAN if m["prune"] < 15 else DIM, edgecolor="none", alpha=0.85 * a_card, zorder=6))

        draw_card(ax, mx + 0.018, 0.172, 0.256, 0.068, fc=BG_CARD, ec=BORDER, lw=0.9, alpha=0.92 * a_card, radius=0.008, zorder=5)
        ax.text(mx + 0.146, 0.206, m["tag"], color=m["col"] if idx > 0 else TEXT, fontsize=8.4,
                fontweight="bold", family=UI_FONT, ha="center", va="center", alpha=a_card, zorder=6)


# ---------------------------------------------------------------------------
# Scene 5: Two-Factor Law (Part 2: Conditional Routing) & Series Synthesis
# ---------------------------------------------------------------------------

def render_scene_5(fig: plt.Figure, u: float, _gu: float) -> None:
    ax = _make_stage(fig)
    a_head = subprogress(u, 0.0, 0.12)
    _stage_title(
        ax,
        "Part 2: Routing at Fixed Width & Series Synthesis",
        "Inside Gemma-4-26B-A4B, parallel Dense & MoE share d=2,816 — routing cuts S_off 2.86×",
        badge="2.86× Cleaner at Fixed Width",
        badge_color=MINT,
        alpha=a_head,
    )

    # --- Top Left: Parallel Branches in Gemma-4-26B-A4B-it (d=2816) ---
    a_arch = subprogress(u, 0.04, 0.30)
    draw_card(ax, 0.042, 0.455, 0.465, 0.360, fc=BG_PANEL, ec=BORDER, lw=1.3, alpha=0.96 * a_arch, radius=0.014)
    ax.text(0.274, 0.785, "GEMMA-4-26B-A4B · PARALLEL SAME-STREAM LAYER", color=VIOLET, fontsize=10.0, fontweight="bold",
            family=UI_FONT, ha="center", va="center", alpha=a_arch, zorder=6)

    draw_card(ax, 0.062, 0.575, 0.092, 0.115, fc=BG_CARD, ec=CYAN, lw=1.2, alpha=0.95 * a_arch, radius=0.010, zorder=6)
    ax.text(0.108, 0.648, "Input x", color=TEXT, fontsize=9.5, fontweight="bold", family=UI_FONT, ha="center", va="center", alpha=a_arch, zorder=7)
    ax.text(0.108, 0.608, "d = 2,816", color=CYAN, fontsize=9.0, fontweight="bold", family=UI_FONT, ha="center", va="center", alpha=a_arch, zorder=7)

    draw_card(ax, 0.205, 0.655, 0.155, 0.095, fc="#1D1322", ec=ROSE, lw=1.4, alpha=0.95 * a_arch, radius=0.010, zorder=6)
    ax.text(0.282, 0.718, "Parallel Dense", color=ROSE, fontsize=9.6, fontweight="bold", family=UI_FONT, ha="center", va="center", alpha=a_arch, zorder=7)
    ax.text(0.282, 0.680, "2,112 active neurons", color=MUTED, fontsize=8.4, family=UI_FONT, ha="center", va="center", alpha=a_arch, zorder=7)

    draw_card(ax, 0.205, 0.515, 0.155, 0.105, fc="#10221C", ec=MINT, lw=1.4, alpha=0.95 * a_arch, radius=0.010, zorder=6)
    ax.text(0.282, 0.586, "Parallel MoE", color=MINT, fontsize=9.6, fontweight="bold", family=UI_FONT, ha="center", va="center", alpha=a_arch, zorder=7)
    ax.text(0.282, 0.548, "128 × 704  (Top-8 routed)", color=AMBER, fontsize=8.4, fontweight="bold", family=UI_FONT, ha="center", va="center", alpha=a_arch, zorder=7)

    draw_card(ax, 0.402, 0.560, 0.088, 0.145, fc="#0C1728", ec=AMBER, lw=1.4, alpha=0.95 * a_arch, radius=0.010, zorder=6)
    ax.text(0.446, 0.654, "Shared", color=TEXT, fontsize=9.1, fontweight="bold", family=UI_FONT, ha="center", va="center", alpha=a_arch, zorder=7)
    ax.text(0.446, 0.622, "Stream", color=TEXT, fontsize=9.1, fontweight="bold", family=UI_FONT, ha="center", va="center", alpha=a_arch, zorder=7)
    ax.text(0.446, 0.584, "d=2,816", color=AMBER, fontsize=8.8, fontweight="bold", family=UI_FONT, ha="center", va="center", alpha=a_arch, zorder=7)

    draw_glow_arrow(ax, 0.156, 0.655, 0.202, 0.700, ROSE, lw=2.0, head_scale=11.0, alpha=0.85 * a_arch, zorder=6)
    draw_glow_arrow(ax, 0.156, 0.605, 0.202, 0.568, MINT, lw=2.0, head_scale=11.0, alpha=0.85 * a_arch, zorder=6)
    draw_glow_arrow(ax, 0.362, 0.700, 0.400, 0.655, ROSE, lw=2.2, head_scale=11.0, alpha=0.90 * a_arch, zorder=6)
    draw_glow_arrow(ax, 0.362, 0.568, 0.400, 0.608, MINT, lw=2.2, head_scale=11.0, alpha=0.90 * a_arch, zorder=6)

    ax.text(0.274, 0.478, "Same tokens · Same 30 layers · Same post-FFN norm & residual width",
            color=MUTED, fontsize=8.4, family=UI_FONT, ha="center", va="center", alpha=a_arch, zorder=6)

    # --- Top Right: Fixed-Width Spillover Comparison Bars ---
    a_cmp = subprogress(u, 0.18, 0.46)
    draw_card(ax, 0.525, 0.455, 0.433, 0.360, fc=BG_PANEL, ec=BORDER, lw=1.3, alpha=0.96 * a_cmp, radius=0.014)
    ax.text(0.741, 0.785, "CONDITIONAL ROUTING CUTS SPILLOVER 2.86×", color=MINT, fontsize=10.0, fontweight="bold",
            family=UI_FONT, ha="center", va="center", alpha=a_cmp, zorder=6)

    ax.text(0.548, 0.735, "Total Spillover S_off", color=TEXT, fontsize=9.4, fontweight="bold", family=UI_FONT, ha="left", va="center", alpha=a_cmp, zorder=6)
    ax.text(0.548, 0.695, "Dense (2,112)", color=ROSE, fontsize=8.9, fontweight="bold", family=UI_FONT, ha="left", va="center", alpha=a_cmp, zorder=6)
    ax.add_patch(Rectangle((0.665, 0.682), 0.205, 0.025, facecolor="#18243A", edgecolor="none", alpha=a_cmp, zorder=5))
    ax.add_patch(Rectangle((0.665, 0.682), 0.195 * a_cmp, 0.025, facecolor=ROSE, edgecolor="none", alpha=0.95 * a_cmp, zorder=6))
    ax.text(0.942, 0.695, "11.20%", color=ROSE, fontsize=10.2, fontweight="bold", family=UI_FONT, ha="right", va="center", alpha=a_cmp, zorder=6)

    ax.text(0.548, 0.648, "MoE (Top-8)", color=MINT, fontsize=8.9, fontweight="bold", family=UI_FONT, ha="left", va="center", alpha=a_cmp, zorder=6)
    ax.add_patch(Rectangle((0.665, 0.635), 0.205, 0.025, facecolor="#18243A", edgecolor="none", alpha=a_cmp, zorder=5))
    ax.add_patch(Rectangle((0.665, 0.635), 0.195 * (3.91 / 11.20) * a_cmp, 0.025, facecolor=MINT, edgecolor="none", alpha=0.95 * a_cmp, zorder=6))
    ax.text(0.942, 0.648, "3.91%", color=MINT, fontsize=10.2, fontweight="bold", family=UI_FONT, ha="right", va="center", alpha=a_cmp, zorder=6)

    ax.plot([0.548, 0.938], [0.608, 0.608], color=BORDER, lw=0.9, alpha=a_cmp, zorder=5)

    ax.text(0.548, 0.578, "Excess Over Matched Random Null (ΔS_off)", color=TEXT, fontsize=9.1, fontweight="bold", family=UI_FONT, ha="left", va="center", alpha=a_cmp, zorder=6)
    ax.text(0.548, 0.540, "Dense excess", color=ROSE, fontsize=8.7, family=UI_FONT, ha="left", va="center", alpha=a_cmp, zorder=6)
    ax.add_patch(Rectangle((0.665, 0.528), 0.205, 0.022, facecolor="#18243A", edgecolor="none", alpha=a_cmp, zorder=5))
    ax.add_patch(Rectangle((0.665, 0.528), 0.190 * a_cmp, 0.022, facecolor=ROSE, edgecolor="none", alpha=0.85 * a_cmp, zorder=6))
    ax.text(0.942, 0.540, "+2.60%", color=ROSE, fontsize=9.5, fontweight="bold", family=UI_FONT, ha="right", va="center", alpha=a_cmp, zorder=6)

    ax.text(0.548, 0.496, "MoE excess", color=MINT, fontsize=8.7, family=UI_FONT, ha="left", va="center", alpha=a_cmp, zorder=6)
    ax.add_patch(Rectangle((0.665, 0.484), 0.205, 0.022, facecolor="#18243A", edgecolor="none", alpha=a_cmp, zorder=5))
    ax.add_patch(Rectangle((0.665, 0.484), 0.190 * (0.98 / 2.60) * a_cmp, 0.022, facecolor=MINT, edgecolor="none", alpha=0.90 * a_cmp, zorder=6))
    ax.text(0.942, 0.496, "+0.98%", color=MINT, fontsize=9.5, fontweight="bold", family=UI_FONT, ha="right", va="center", alpha=a_cmp, zorder=6)

    # --- Bottom Half: Sleek 4-Pill Series Synthesis Card ---
    a_syn_hdr = subprogress(u, 0.34, 0.48)
    ax.text(0.500, 0.420, "SERIES SYNTHESIS · FOUR GEOMETRIC LAWS OF SCALE", color=MUTED,
            fontsize=9.8, fontweight="bold", family=UI_FONT, ha="center", va="center", alpha=a_syn_hdr, zorder=6)

    pills = [
        ("01 · NATIVE AXES MATTER", "BPR_bulk > 1.5× on 14/15 models", "Native probes win 12/12", CYAN),
        ("02 · MOES ROUTE BY EXPERT", "Inter-expert skew: 1.00 → 4.09×", "Within-expert BPR 2–4× lower", AMBER),
        ("03 · DEEP DENSE FLIPS TO SVD", "Qwen3-32B SVD/Nat = 0.11×", "Gemma4-31B: -0.29× vs MoE 1.77×", MINT),
        ("04 · WIDTH + ROUTING ISOLATE", "Width d cuts S_off 7.5×", "Routing at fixed d cuts 2.86×", VIOLET),
    ]
    pw = 0.218
    gap = 0.0153
    x0 = 0.042
    for idx, (ptitle, line1, line2, col) in enumerate(pills):
        a_p = subprogress(u, 0.36 + idx * 0.055, 0.52 + idx * 0.055)
        px = x0 + idx * (pw + gap)
        draw_card(ax, px, 0.155, pw, 0.238, fc=BG_CARD, ec=col, lw=1.5, alpha=0.96 * a_p, radius=0.014, zorder=6)
        ax.add_patch(Rectangle((px + 0.016, 0.378), pw - 0.032, 0.006, facecolor=col, edgecolor="none", alpha=0.95 * a_p, zorder=7))
        ax.text(px + pw / 2.0, 0.340, ptitle, color=col, fontsize=8.8, fontweight="bold",
                family=UI_FONT, ha="center", va="center", alpha=a_p, zorder=7)
        ax.plot([px + 0.018, px + pw - 0.018], [0.305, 0.305], color=BORDER, lw=0.8, alpha=a_p, zorder=7)
        ax.text(px + pw / 2.0, 0.258, line1, color=TEXT, fontsize=8.5, fontweight="bold",
                family=UI_FONT, ha="center", va="center", alpha=a_p, zorder=7)
        ax.text(px + pw / 2.0, 0.205, line2, color=MUTED, fontsize=8.1,
                family=UI_FONT, ha="center", va="center", alpha=a_p, zorder=7)


# ---------------------------------------------------------------------------
# Episode Build & Render
# ---------------------------------------------------------------------------

SCENES = [
    Scene(
        name="Sparsity ≠ Modularity",
        narration=(
            "Even when ninety percent of neurons stay silent, every layer shares one residual stream "
            "of width d model. When you ablate circuit A, does unrelated circuit B stay untouched?"
        ),
        caption="Static firing sparsity ≠ causal modularity: every layer writes into one shared d_model residual stream.",
        render_fn=render_scene_1,
        pad_after=0.50,
    ),
    Scene(
        name="Measuring Spillover",
        narration=(
            "Pick two unrelated neurons A and B. Trace gradient times activation back to A's top thirty-two drivers, "
            "mean-ablate them, and measure desired drop versus spillover into B against a matched random control."
        ),
        caption="Mean-ablate top-32 grad×act upstream drivers; compare spillover S_off to a ±10% energy & write-norm control.",
        render_fn=render_scene_2,
        pad_after=0.50,
    ),
    Scene(
        name="Decoupling",
        narration=(
            "Across fourteen models in Qwen3, OLMoE, and Gemma 4, static privilege decouples from causal isolation: "
            "Spearman rho stays flat from minus zero point one to plus zero point four."
        ),
        caption="Static BPR_bulk decouples from causal isolation across 14 models (Spearman ρ = -0.11 to +0.37).",
        render_fn=render_scene_3,
        pad_after=0.50,
    ),
    Scene(
        name="Width Law",
        narration=(
            "What governs isolation? First, residual width d model. Doubling width shrinks random feature overlap "
            "as one over root d. Dense spillover drops seven-fold, while narrow 30B-A3B still leaks more than 32B."
        ),
        caption="Factor 1 — Residual width d_model: dense spillover drops 7.5× (1.68% to 0.23%); narrow 30B-A3B leaks 2.5× more than 32B.",
        render_fn=render_scene_4,
        pad_after=0.45,
    ),
    Scene(
        name="Routing & Synthesis",
        narration=(
            "Second, conditional routing helps at fixed width. Inside Gemma 4 26B, dense and MoE share one stream, "
            "yet routing cuts spillover nearly three-fold. Native axes, routing, deep SVD, and stream geometry explain scale."
        ),
        caption="Factor 2 — Conditional routing at fixed d=2,816 cuts spillover 2.86× (11.20% to 3.91%), completing the series.",
        render_fn=render_scene_5,
        pad_after=0.60,
    ),
]


def main() -> None:
    out_mp4 = _THIS_DIR / "ep05_causal_spillover.mp4"
    contact_png = _THIS_DIR / "contact_ep05.png"
    stats = render_episode(
        out_mp4=out_mp4,
        ep_tag=EP_TAG,
        ep_title=EP_TITLE,
        scenes=SCENES,
        contact_sheet_png=contact_png,
    )
    print(stats)


if __name__ == "__main__":
    main()
